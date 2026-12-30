//! Critical-region exploration graph shared across single-threaded (`ExplorationCtx`) and
//! multi-threaded (`mt.rs`) backends.
//!
//! # Architectural Boundary
//! Orchestrates the per-cell lifecycle from frontier pop to region export and neighbor expansion:
//! 1. Reuses cached `KktSystem`s (`StackEntry::cached_sys` or the 64-slot `pop_cache`) or compact
//!    `CachedTier1Dual` payloads (`StackEntry::cached_dual`), rebuilding from scratch only on miss,
//! 2. Centers lower-bound witness balls once via `solve_cheb_lp_sys` before audit and `minrep`,
//! 3. Certifies full-ball KKT accuracy (`<= 1e-9`) via `polish_region_for_export_with_slack`,
//! 4. Extracts minimal facet H-representations (`compute_minrep_recenter_batch_unit_ws`) seeded with
//!    inline `StackEntry::first_hint`,
//! 5. Emits symmetry-orbit or zero-allocation in-place regions (with a zero-`sqrt` uniform-scale
//!    unnormalization fast path) and expands adjacent active sets.
//!
//! # Primary Types & Entry Points
//! - [`ExplorationCtx`], [`GraphBackend`], & [`StackEntry`]: Frontier queues, backend abstraction, and slim cell metadata.
//! - [`process_popped_entry`] & [`classify_cheb_result`]: Unified cell expansion pipeline and certified 3-way classifier.

use std::alloc::{alloc, dealloc, handle_alloc_error, Layout};
use std::cell::UnsafeCell;
use std::collections::VecDeque;
use std::fmt;
use std::mem::MaybeUninit;
use std::ops::{Deref, DerefMut};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use empqp_core::cheb_lp::PackedChebBasis;
use empqp_core::cpu::fmadd;
use empqp_core::eft::{two_prod, two_sum};
use empqp_core::linalg::neumaier_dot;
use empqp_core::lp::{CenterVec, ChebLpResult, ChebStatus};
use empqp_core::problem::NormalizedProblem;
use empqp_core::types::{
    ActiveSetKey, ProblemClass, RegionFlags, RegionSink, RegionView, ResourceLimits,
    SolveDiagnostics, SolveStatus,
};
use empqp_online::{OnlineSolver, OnlineStatus, OnlineWorkspace};

use crate::graph_expand::expand_neighbors_generic;
pub(crate) use crate::graph_expand::{
    classify_candidate_with_cover, classify_candidate_with_cover_rcut,
};
use crate::kkt::{
    polish_region_for_export, polish_region_for_export_with_slack,
    rebuild_kkt_for_expand_with_cached, solve_cheb_lp_sys_warm, CachedTier1Dual, KktEvalResult,
    KktSystem, KktWorkspace, PolishExportOutcome, RowKind,
};
use crate::kkt_lazy::{evaluate_candidate, CandidateEval};
use crate::kkt_polish::{
    min_slack_and_max_err_on_sys, min_slack_and_max_err_on_sys_into, sys_rows_are_unit,
};
use crate::kkt_rank1::{
    screen_inactive_add_for_parent_into, InactiveAddScreenCode, SmallDrops, SmallV,
};
use crate::kkt_tier2::build_tier2_system_only_ws;
use crate::minrep::{
    compute_minrep_recenter_batch_unit_ws, EntryFacetHint, FacetBatch, MinrepWorkspace,
};
use crate::prof::{
    mr_prof_start, mr_prof_stop, MinrepSubBucket, PhaseBucket, PhaseProfiler, PruneCounter,
};
use crate::psd::{
    certify_psd_region_for_export, evaluate_psd_active_set, extract_canonical_psd_keys_from_online,
};
use crate::symmetry::SymmetryGroup;
use crate::visited::{CellState, LocalVisited, VisitedEntry};

/// Eager or thread-safe lazy `OnlineSolver` reference (`0 ns` startup when unconstrained seed succeeds).
#[derive(Copy, Clone)]
pub enum OnlineRef<'a, 'raw> {
    Eager(&'a OnlineSolver),
    Lazy {
        prob: &'a NormalizedProblem<'raw>,
        cell: &'a OnceLock<Result<OnlineSolver, String>>,
    },
}

impl<'a, 'raw> OnlineRef<'a, 'raw> {
    #[inline]
    pub fn get(self) -> Result<&'a OnlineSolver, SolveStatus> {
        match self {
            Self::Eager(s) => Ok(s),
            Self::Lazy { prob, cell } => cell
                .get_or_init(|| OnlineSolver::from_normalized(prob).map_err(|e| format!("{e:?}")))
                .as_ref()
                .map_err(|_| SolveStatus::InvalidInput),
        }
    }
}

/// Exact certified-only 3-way (+ keep-biased `Region`) classification of an evaluated Chebyshev ball LP.
#[inline]
pub fn classify_cheb_result(cheb: &ChebLpResult, r_cut: f64) -> CellState {
    if cheb.status == ChebStatus::Infeasible || cheb.r_upper_64 < 0.0 {
        CellState::Infeas
    } else if cheb.r_lower_64 > 0.0 && cheb.r_upper_64 < r_cut {
        CellState::Thin
    } else if cheb.r_lower_64 <= 0.0 && cheb.r_upper_64 < r_cut {
        CellState::ZeroOrSubEps
    } else {
        CellState::Region
    }
}

/// Inline threshold for [`FrontierCenter`] (covers `p <= 8` with 0 heap allocations).
pub const FRONTIER_CENTER_INLINE: usize = 8;

/// Compact parameter-center storage for frontier [`WarmPayload`] items (`72 B` inline for `p <= 8`;
/// exact-sized `Box<[f64]>` for `p > 8`).
#[derive(Clone, Debug)]
pub enum FrontierCenter {
    Inline {
        len: u8,
        data: [f64; FRONTIER_CENTER_INLINE],
    },
    Heap {
        data: Box<[f64]>,
    },
}

const _: () = assert!(std::mem::size_of::<FrontierCenter>() == 72);

impl FrontierCenter {
    #[inline(always)]
    pub const fn empty() -> Self {
        Self::Inline {
            len: 0,
            data: [0.0f64; FRONTIER_CENTER_INLINE],
        }
    }

    #[inline]
    pub fn from_slice(src: &[f64]) -> Self {
        if src.len() <= FRONTIER_CENTER_INLINE {
            let mut data = [0.0f64; FRONTIER_CENTER_INLINE];
            data[..src.len()].copy_from_slice(src);
            Self::Inline {
                len: src.len() as u8,
                data,
            }
        } else {
            Self::Heap {
                data: src.to_vec().into_boxed_slice(),
            }
        }
    }

    #[inline]
    pub fn overwrite_from_slice(&mut self, src: &[f64]) {
        if src.len() <= FRONTIER_CENTER_INLINE {
            match self {
                Self::Inline { len, data } => {
                    *len = src.len() as u8;
                    data[..src.len()].copy_from_slice(src);
                }
                Self::Heap { .. } => {
                    *self = Self::from_slice(src);
                }
            }
        } else {
            match self {
                Self::Heap { data } if data.len() == src.len() => {
                    data.copy_from_slice(src);
                }
                _ => {
                    *self = Self::Heap {
                        data: src.to_vec().into_boxed_slice(),
                    };
                }
            }
        }
    }

    #[inline]
    pub fn to_center_vec(&self) -> CenterVec {
        CenterVec::from_slice(self.as_slice())
    }

    #[inline(always)]
    pub fn as_slice(&self) -> &[f64] {
        match self {
            Self::Inline { len, data, .. } => &data[..(*len as usize)],
            Self::Heap { data, .. } => data,
        }
    }

    #[inline(always)]
    pub fn heap_bytes(&self) -> usize {
        match self {
            Self::Inline { .. } => 0,
            Self::Heap { data, .. } => data.len().saturating_mul(std::mem::size_of::<f64>()),
        }
    }
}

impl std::ops::Deref for FrontierCenter {
    type Target = [f64];

    #[inline(always)]
    fn deref(&self) -> &[f64] {
        self.as_slice()
    }
}

#[inline]
fn f32_next_up(x: f32) -> f32 {
    if x.is_nan() || x == f32::INFINITY {
        return x;
    }
    if x == 0.0 {
        return f32::from_bits(1);
    }
    let bits = x.to_bits();
    if x > 0.0 {
        f32::from_bits(bits + 1)
    } else {
        f32::from_bits(bits - 1)
    }
}

/// Conservatively convert an `f64` residual to `f32` rounding toward `+inf` so the stored residual
/// never underestimates the original `f64` value.
#[inline]
pub(crate) fn f64_to_f32_round_up(val: f64) -> f32 {
    if val.is_nan() {
        return f32::NAN;
    }
    if val == 0.0 {
        return 0.0;
    }
    let v = val as f32;
    if v == f32::NEG_INFINITY && val.is_finite() {
        return -f32::MAX;
    }
    if v.is_infinite() {
        return v;
    }
    if (v as f64) < val {
        f32_next_up(v)
    } else {
        v
    }
}

const ENTRY_FLAG_RADIUS_LB: u8 = 1 << 0;
const ENTRY_FLAG_USED_MGS_QR: u8 = 1 << 1;
const ENTRY_FLAG_USED_TIER2: u8 = 1 << 2;
const ENTRY_FLAG_USED_NULLSPACE: u8 = 1 << 3;
const ENTRY_FLAG_USED_EFT_IR: u8 = 1 << 4;
const ENTRY_FLAG_WELL_CONDITIONED: u8 = 1 << 5;
const ENTRY_FLAG_IS_THIN: u8 = 1 << 6;
const ENTRY_FLAG_AMBIGUOUS_RAD_KEPT: u8 = 1 << 7;

/// Bulk-page allocated warm payload (`112 B`) attached to a `56 B` [`StackEntry`] while below
/// frontier memory hard watermarks. Evicted in one step via [`StackEntry::evict_warm`] under
/// memory pressure.
#[derive(Clone, Debug)]
pub(crate) struct WarmPayload {
    pub center: FrontierCenter,
    pub radius: f64,
    pub r_lower_gap_f32: f32,
    pub first_hint: Option<Box<EntryFacetHint>>,
    pub cached_sys: Option<Box<KktSystem>>,
    pub cached_dual: Option<Box<CachedTier1Dual>>,
}

const _: () = assert!(std::mem::size_of::<WarmPayload>() == 112);

impl WarmPayload {
    #[inline]
    pub(crate) fn compute_r_lower_gap_f32(radius: f64, r_lower_64: f64) -> f32 {
        if !radius.is_finite() || !r_lower_64.is_finite() {
            f32::INFINITY
        } else if r_lower_64 >= radius {
            0.0
        } else {
            let mut gap = f64_to_f32_round_up(radius - r_lower_64);
            if gap.is_finite() && (radius - (gap as f64)) > r_lower_64 {
                gap = f32_next_up(gap);
            }
            gap
        }
    }

    #[inline]
    pub(crate) fn from_parts(
        center: &[f64],
        radius: f64,
        r_lower_gap_f32: f32,
        first_hint: Option<Box<EntryFacetHint>>,
        cached_sys: Option<Box<KktSystem>>,
        cached_dual: Option<Box<CachedTier1Dual>>,
    ) -> Self {
        Self {
            center: FrontierCenter::from_slice(center),
            radius,
            r_lower_gap_f32,
            first_hint,
            cached_sys,
            cached_dual,
        }
    }

    #[inline(always)]
    pub(crate) fn r_lower_64(&self) -> f64 {
        if self.r_lower_gap_f32 == 0.0 {
            self.radius
        } else {
            self.radius - (self.r_lower_gap_f32 as f64)
        }
    }

    #[inline]
    pub(crate) fn heap_bytes(&self) -> usize {
        let mut b = self.center.heap_bytes();
        if let Some(ref h) = self.first_hint {
            b = b
                .saturating_add(std::mem::size_of::<EntryFacetHint>())
                .saturating_add(h.anchor.heap_bytes());
        }
        if let Some(ref sys) = self.cached_sys {
            b = b
                .saturating_add(std::mem::size_of::<KktSystem>())
                .saturating_add(sys.heap_bytes());
        }
        if let Some(ref dual) = self.cached_dual {
            b = b
                .saturating_add(std::mem::size_of::<CachedTier1Dual>())
                .saturating_add(dual.heap_bytes());
        }
        b
    }
}

pub(crate) const WARM_PAGE_CAP_NORMAL: u16 = 256;
pub(crate) const WARM_PAGE_CAP_COLD: u16 = 16;
pub(crate) const WARM_PAGE_CAP_TIGHT: u16 = 16;
pub(crate) const WARM_PAGE_TIGHT_MEM_LIMIT: usize = 32 * 1024 * 1024;
pub(crate) const WARM_PAGE_HEADER_BYTES: usize = std::mem::size_of::<WarmPageHeader>();
pub(crate) const WARM_SLOT_BYTES: usize = std::mem::size_of::<WarmSlot>();

/// 64-byte cache-line-isolated header so concurrent `WarmHandle::drop` atomic decrements on `live`
/// never false-share the cache line of `WarmSlot[0]`. Also holds an optional shared live-page byte
/// tracker updated once per page alloc/dealloc (`~1/256` atomic rate) to capture pinned slab RAM.
#[repr(C, align(64))]
struct WarmPageHeader {
    live: AtomicU32,
    cap: u16,
    _pad: u16,
    tracker: Option<Arc<AtomicUsize>>,
}

#[repr(C)]
struct WarmSlot {
    page: NonNull<WarmPageHeader>,
    payload: UnsafeCell<MaybeUninit<WarmPayload>>,
}

/// Owned niche-optimized `8 B` handle to a single pre-charged slot inside a bulk [`WarmPageHeader`]
/// allocation (`0` atomics on bump-alloc, `1` atomic `fetch_sub` on drop, lock-free across steals).
pub(crate) struct WarmHandle {
    slot: NonNull<WarmSlot>,
}

const _: () = assert!(std::mem::size_of::<WarmPageHeader>() == 64);
const _: () = assert!(std::mem::align_of::<WarmPageHeader>() == 64);
const _: () = assert!(std::mem::size_of::<WarmSlot>() == 120);
const _: () = assert!(std::mem::align_of::<WarmSlot>() == 8);
const _: () = assert!(std::mem::size_of::<WarmHandle>() == 8);
const _: () = assert!(std::mem::size_of::<Option<WarmHandle>>() == 8);
const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<WarmPayload>();
};

// SAFETY: `WarmHandle` uniquely owns its initialized `WarmPayload` slot (`WarmPayload: Send + Sync`)
// and shares only the immutable `cap` and atomic `live` counter in `WarmPageHeader`.
unsafe impl Send for WarmHandle {}
unsafe impl Sync for WarmHandle {}

#[inline(always)]
fn warm_page_layout(cap: u16) -> Layout {
    let size = WARM_PAGE_HEADER_BYTES + (cap as usize) * WARM_SLOT_BYTES;
    Layout::from_size_align(size, 64).expect("valid WarmPage layout")
}

#[cold]
#[inline(never)]
fn alloc_warm_page(cap: u16, tracker: Option<Arc<AtomicUsize>>) -> NonNull<WarmPageHeader> {
    debug_assert!(cap >= 1);
    let layout = warm_page_layout(cap);
    // SAFETY: `layout` has non-zero size (`64 + cap * 120`) and alignment `64`.
    let raw = unsafe { alloc(layout) };
    if raw.is_null() {
        handle_alloc_error(layout);
    }
    if let Some(ref tr) = tracker {
        tr.fetch_add(layout.size(), Ordering::Relaxed);
    }
    let hdr = raw as *mut WarmPageHeader;
    // SAFETY: `raw` is freshly allocated and 64-byte aligned; writing via raw pointer preserves
    // full allocation provenance across both header and all `cap` trailing `WarmSlot`s.
    unsafe {
        hdr.write(WarmPageHeader {
            live: AtomicU32::new(cap as u32),
            cap,
            _pad: 0,
            tracker,
        });
        NonNull::new_unchecked(hdr)
    }
}

#[inline(always)]
unsafe fn warm_slot_ptr(page: NonNull<WarmPageHeader>, idx: u16) -> NonNull<WarmSlot> {
    let base = page.as_ptr() as *mut u8;
    let slot = base.add(WARM_PAGE_HEADER_BYTES + (idx as usize) * WARM_SLOT_BYTES) as *mut WarmSlot;
    NonNull::new_unchecked(slot)
}

#[cold]
#[inline(never)]
unsafe fn dealloc_warm_page(page: NonNull<WarmPageHeader>, cap: u16) {
    let layout = warm_page_layout(cap);
    // Exclusive ownership after final `AcqRel` release: take `tracker` once and release bytes.
    let tracker = core::ptr::addr_of!((*page.as_ptr()).tracker).read();
    if let Some(tr) = tracker {
        tr.fetch_sub(layout.size(), Ordering::Relaxed);
    }
    dealloc(page.as_ptr() as *mut u8, layout);
}

#[inline]
unsafe fn release_warm_page_credits(page: NonNull<WarmPageHeader>, credits: u32) {
    debug_assert!(credits > 0);
    // Read immutable `cap` BEFORE decrementing `live` so a peer cannot deallocate the page first.
    let cap = core::ptr::addr_of!((*page.as_ptr()).cap).read();
    let live_ptr = core::ptr::addr_of!((*page.as_ptr()).live);
    let prev = (*live_ptr).fetch_sub(credits, Ordering::AcqRel);
    debug_assert!(prev >= credits);
    if prev == credits {
        dealloc_warm_page(page, cap);
    }
}

impl WarmHandle {
    #[inline]
    pub(crate) fn from_single(payload: WarmPayload) -> Self {
        let page = alloc_warm_page(1, None);
        // SAFETY: `page` was allocated with `cap = 1`, `live = 1`; slot 0 is uninitialized and
        // exclusively owned by the returned handle.
        unsafe {
            let slot = warm_slot_ptr(page, 0);
            slot.as_ptr().write(WarmSlot {
                page,
                payload: UnsafeCell::new(MaybeUninit::new(payload)),
            });
            Self { slot }
        }
    }

    #[inline(always)]
    pub(crate) fn as_ref(&self) -> &WarmPayload {
        // SAFETY: `self` uniquely owns its initialized slot; raw `addr_of!` avoids retagging `slot.page`.
        unsafe {
            let cell = core::ptr::addr_of!((*self.slot.as_ptr()).payload);
            (*(*cell).get()).assume_init_ref()
        }
    }

    #[inline(always)]
    pub(crate) fn as_mut(&mut self) -> &mut WarmPayload {
        // SAFETY: `&mut self` grants exclusive access to the initialized payload without touching `slot.page`.
        unsafe {
            let cell = core::ptr::addr_of!((*self.slot.as_ptr()).payload);
            (*(*cell).get()).assume_init_mut()
        }
    }
}

impl Deref for WarmHandle {
    type Target = WarmPayload;
    #[inline(always)]
    fn deref(&self) -> &WarmPayload {
        self.as_ref()
    }
}

impl DerefMut for WarmHandle {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut WarmPayload {
        self.as_mut()
    }
}

impl Clone for WarmHandle {
    #[inline]
    fn clone(&self) -> Self {
        Self::from_single(self.as_ref().clone())
    }
}

impl fmt::Debug for WarmHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self.as_ref(), f)
    }
}

impl Drop for WarmHandle {
    #[inline]
    fn drop(&mut self) {
        struct ReleaseGuard(NonNull<WarmPageHeader>);
        impl Drop for ReleaseGuard {
            #[inline]
            fn drop(&mut self) {
                // SAFETY: each `WarmHandle` holds exactly 1 pre-charged credit on `self.0`.
                unsafe { release_warm_page_credits(self.0, 1) };
            }
        }
        // SAFETY: `self.slot` points to an initialized `WarmSlot` exclusively owned by `self`.
        // `ReleaseGuard` guarantees the page credit is released even if `WarmPayload::drop` panics.
        unsafe {
            let page = core::ptr::addr_of!((*self.slot.as_ptr()).page).read();
            let _guard = ReleaseGuard(page);
            let cell = core::ptr::addr_of!((*self.slot.as_ptr()).payload);
            core::ptr::drop_in_place((*(*cell).get()).as_mut_ptr());
        }
    }
}

/// Worker-local lock-free bump allocator dispensing pre-charged [`WarmHandle`] slots (`0` atomics
/// per allocation, `0` atomics on full-page seal, and immediate release of unused tail on partial seal).
pub(crate) struct WarmPageWriter {
    page: Option<NonNull<WarmPageHeader>>,
    next: u16,
    cap: u16,
    tracker: Option<Arc<AtomicUsize>>,
}

// SAFETY: `WarmPageWriter` exclusively owns unissued slots `next..cap` and their pre-charged credits.
unsafe impl Send for WarmPageWriter {}
// SAFETY: `&WarmPageWriter` only reads plain `u16`/discriminant metadata and never dereferences `page`.
unsafe impl Sync for WarmPageWriter {}

impl WarmPageWriter {
    #[inline]
    pub(crate) fn new(cap: u16) -> Self {
        Self {
            page: None,
            next: 0,
            cap: cap.max(1),
            tracker: None,
        }
    }

    #[inline]
    pub(crate) fn new_with_tracker(cap: u16, tracker: Option<Arc<AtomicUsize>>) -> Self {
        Self {
            page: None,
            next: 0,
            cap: cap.max(1),
            tracker,
        }
    }

    #[inline]
    pub(crate) fn attach_tracker(&mut self, tracker: Option<Arc<AtomicUsize>>) {
        self.seal();
        self.tracker = tracker;
    }

    #[inline]
    pub(crate) fn tracker_cloned(&self) -> Option<Arc<AtomicUsize>> {
        self.tracker.clone()
    }

    #[inline(always)]
    pub(crate) fn has_tracker(&self) -> bool {
        self.tracker.is_some()
    }

    #[inline]
    pub(crate) fn cap_for_mem_limit(max_memory_bytes: Option<usize>) -> u16 {
        match max_memory_bytes {
            Some(lim) if lim < WARM_PAGE_TIGHT_MEM_LIMIT => WARM_PAGE_CAP_TIGHT,
            _ => WARM_PAGE_CAP_NORMAL,
        }
    }

    #[inline(always)]
    pub(crate) fn cap(&self) -> u16 {
        self.cap
    }

    #[inline]
    pub(crate) fn set_cap(&mut self, cap: u16) {
        let cap = cap.max(1);
        if self.cap != cap {
            self.seal();
            self.cap = cap;
        }
    }

    #[inline]
    pub(crate) fn alloc(&mut self, payload: WarmPayload) -> WarmHandle {
        let page = match self.page {
            Some(p) => p,
            None => {
                let p = alloc_warm_page(self.cap, self.tracker.clone());
                self.page = Some(p);
                self.next = 0;
                p
            }
        };
        let idx = self.next;
        self.next = idx + 1;
        // SAFETY: `idx < self.cap`, slot `idx` is uninitialized and exclusively owned by `self`,
        // and transferring 1 pre-charged credit from `self` to `WarmHandle` needs 0 atomics.
        let handle = unsafe {
            let slot = warm_slot_ptr(page, idx);
            slot.as_ptr().write(WarmSlot {
                page,
                payload: UnsafeCell::new(MaybeUninit::new(payload)),
            });
            WarmHandle { slot }
        };
        if self.next == self.cap {
            // Full page seal: `unused == 0`, so `0` atomics!
            self.page = None;
            self.next = 0;
        }
        handle
    }

    #[inline]
    pub(crate) fn seal(&mut self) {
        if let Some(page) = self.page.take() {
            let unused = (self.cap - self.next) as u32;
            self.next = 0;
            if unused > 0 {
                // SAFETY: `self` owns exactly `unused` unissued pre-charged credits on `page`.
                unsafe { release_warm_page_credits(page, unused) };
            }
        }
    }

    #[inline(always)]
    pub(crate) fn unissued_bytes(&self) -> usize {
        if self.page.is_some() {
            WARM_PAGE_HEADER_BYTES + ((self.cap - self.next) as usize) * WARM_SLOT_BYTES
        } else {
            0
        }
    }
}

impl Drop for WarmPageWriter {
    #[inline]
    fn drop(&mut self) {
        self.seal();
    }
}

/// Lightweight unboxed child descriptor avoiding `Box<WarmPayload>` allocation until
/// `enqueue_child` confirms the frontier is below hard memory watermarks.
#[derive(Debug)]
pub(crate) struct PendingEntry {
    pub key: ActiveSetKey,
    pub center: CenterVec,
    pub radius: f64,
    pub r_lower_64: f64,
    max_kkt_residual_f32: f32,
    flags: u8,
    pub cached_sys: Option<Box<KktSystem>>,
    pub cached_dual: Option<Box<CachedTier1Dual>>,
}

impl PendingEntry {
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        key: ActiveSetKey,
        center: CenterVec,
        radius: f64,
        r_lower_64: f64,
        is_radius_lower_bound: bool,
        used_mgs_qr: bool,
        used_tier2: bool,
        used_nullspace: bool,
        used_eft_ir: bool,
        is_thin: bool,
        max_kkt_residual: f64,
        cached_sys: Option<Box<KktSystem>>,
        cached_dual: Option<Box<CachedTier1Dual>>,
        r_cut: f64,
    ) -> Self {
        let mut flags = StackEntry::encode_flags(
            is_radius_lower_bound,
            used_mgs_qr,
            used_tier2,
            used_nullspace,
            used_eft_ir,
        );
        if is_thin {
            flags |= ENTRY_FLAG_IS_THIN;
        }
        let gap = WarmPayload::compute_r_lower_gap_f32(radius, r_lower_64);
        let r_lo_eff = if gap == 0.0 {
            radius
        } else {
            radius - (gap as f64)
        };
        if !used_tier2 && r_lo_eff >= 10.0 * r_cut {
            flags |= ENTRY_FLAG_WELL_CONDITIONED;
        }
        Self {
            key,
            center,
            radius,
            r_lower_64,
            max_kkt_residual_f32: f64_to_f32_round_up(max_kkt_residual),
            flags,
            cached_sys,
            cached_dual,
        }
    }

    #[inline(always)]
    pub(crate) fn with_ambiguous_radius_kept(mut self, kept: bool) -> Self {
        if kept {
            self.flags |= ENTRY_FLAG_AMBIGUOUS_RAD_KEPT;
        }
        self
    }

    #[inline(always)]
    pub(crate) fn used_tier2(&self) -> bool {
        (self.flags & ENTRY_FLAG_USED_TIER2) != 0
    }

    #[cfg(test)]
    #[inline(always)]
    pub(crate) fn center(&self) -> Option<&[f64]> {
        Some(&self.center)
    }

    #[cfg(test)]
    #[inline(always)]
    pub(crate) fn radius(&self) -> Option<f64> {
        Some(self.radius)
    }

    #[cfg(test)]
    #[inline(always)]
    pub(crate) fn r_lower_64(&self) -> f64 {
        let gap = WarmPayload::compute_r_lower_gap_f32(self.radius, self.r_lower_64);
        if gap == 0.0 {
            self.radius
        } else {
            self.radius - (gap as f64)
        }
    }

    #[cfg(test)]
    #[inline(always)]
    pub(crate) fn used_mgs_qr(&self) -> bool {
        (self.flags & ENTRY_FLAG_USED_MGS_QR) != 0
    }

    #[cfg(test)]
    #[inline(always)]
    pub(crate) fn used_nullspace(&self) -> bool {
        (self.flags & ENTRY_FLAG_USED_NULLSPACE) != 0
    }

    #[cfg(test)]
    #[inline(always)]
    pub(crate) fn used_eft_ir(&self) -> bool {
        (self.flags & ENTRY_FLAG_USED_EFT_IR) != 0
    }

    /// Convert into a `56 B` [`StackEntry`] under `budget`, boxing `WarmPayload` ONLY when `!budget.hit_hard`.
    #[inline]
    pub(crate) fn into_stack_entry(
        mut self,
        first_hint: Option<EntryFacetHint>,
        budget: EnqueueBudget,
        kkt_ws: &mut KktWorkspace,
    ) -> (StackEntry, usize) {
        if budget.hit_hard {
            if !budget.tight_mem_cap {
                if let Some(sys) = self.cached_sys.take() {
                    kkt_ws.recycle_boxed_sys(sys);
                }
                if let Some(dual) = self.cached_dual.take() {
                    kkt_ws.recycle_dual(dual);
                }
                kkt_ws.promote_last_lp_to_pop_cache(&self.key, true);
            } else {
                kkt_ws.cache.last_lp = None;
            }
            let mut entry = StackEntry {
                key: self.key,
                warm: None,
                max_kkt_residual_f32: self.max_kkt_residual_f32,
                flags: self.flags,
                heap_bytes_u24: [0xFF; 3],
            };
            let eb = entry.refresh_heap_bytes_cache();
            return (entry, eb);
        }
        let cached_sys = match self.cached_sys.take() {
            Some(sys) if budget.can_inline_sys => Some(sys),
            Some(sys) => {
                kkt_ws.recycle_boxed_sys(sys);
                None
            }
            None if budget.can_inline_sys => kkt_ws
                .take_last_lp_sys(&self.key)
                .map(|sys| kkt_ws.box_sys(sys)),
            None => {
                kkt_ws.promote_last_lp_to_pop_cache(&self.key, true);
                None
            }
        };
        let cached_dual = match self.cached_dual.take() {
            Some(dual) if budget.can_inline_dual => Some(dual),
            Some(dual) => {
                kkt_ws.recycle_dual(dual);
                None
            }
            None => None,
        };
        let hint = if budget.can_inline_hint {
            first_hint.map(|h| kkt_ws.box_hint(h))
        } else {
            None
        };
        let is_fast = (self.flags & ENTRY_FLAG_WELL_CONDITIONED) != 0;
        let warm = kkt_ws.box_warm(
            &self.center,
            self.radius,
            self.r_lower_64,
            hint,
            cached_sys,
            cached_dual,
            is_fast,
        );
        let mut entry = StackEntry {
            key: self.key,
            warm: Some(warm),
            max_kkt_residual_f32: self.max_kkt_residual_f32,
            flags: self.flags,
            heap_bytes_u24: [0xFF; 3],
        };
        let eb = entry.refresh_heap_bytes_cache();
        (entry, eb)
    }
}

/// Compact `56 B` frontier skeleton (`40 B` key + `8 B` niche-optimized `Option<Box<WarmPayload>>`
/// + `4 B` conservative residual + `1 B` flags + `3 B` pad).
///
/// - When `warm` is `Some`, pop reuses center/radius/hints/KKT caches with zero extra LPs.
/// - Under hard memory watermarks, `warm` is evicted to `None` in one step (`evict_warm()`),
///   shrinking queued frontier entries to bare `56 B` while preserving all tier flags for
///   exact `rebuild_kkt_for_expand_with_cached` + `need_recheb = true` reconstruction on pop.
const HEAP_BYTES_U24_SENTINEL: usize = 0xFF_FF_FF;

#[derive(Clone, Debug)]
pub struct StackEntry {
    pub key: ActiveSetKey,
    pub(crate) warm: Option<WarmHandle>,
    pub(crate) max_kkt_residual_f32: f32,
    pub(crate) flags: u8,
    pub(crate) heap_bytes_u24: [u8; 3],
}

const _: () = assert!(std::mem::size_of::<StackEntry>() == 56);

/// Frontier enqueue budget decisions shared across 1T, MT, and domain-decomp backends.
#[derive(Copy, Clone, Debug)]
pub(crate) struct EnqueueBudget {
    pub tight_mem_cap: bool,
    pub hit_hard: bool,
    pub can_inline_sys: bool,
    pub can_inline_dual: bool,
    pub can_inline_hint: bool,
}

impl StackEntry {
    #[inline]
    pub(crate) fn encode_flags(
        is_radius_lower_bound: bool,
        used_mgs_qr: bool,
        used_tier2: bool,
        used_nullspace: bool,
        used_eft_ir: bool,
    ) -> u8 {
        let mut flags = 0u8;
        if is_radius_lower_bound {
            flags |= ENTRY_FLAG_RADIUS_LB;
        }
        if used_mgs_qr {
            flags |= ENTRY_FLAG_USED_MGS_QR;
        }
        if used_tier2 {
            flags |= ENTRY_FLAG_USED_TIER2;
        }
        if used_nullspace {
            flags |= ENTRY_FLAG_USED_NULLSPACE;
        }
        if used_eft_ir {
            flags |= ENTRY_FLAG_USED_EFT_IR;
        }
        flags
    }

    #[inline(always)]
    pub fn center(&self) -> Option<&FrontierCenter> {
        self.warm.as_ref().map(|w| &w.center)
    }

    #[inline(always)]
    pub fn radius(&self) -> Option<f64> {
        self.warm.as_ref().map(|w| w.radius)
    }

    #[inline(always)]
    pub fn r_lower_64(&self) -> f64 {
        self.warm.as_ref().map_or(0.0, |w| w.r_lower_64())
    }

    #[inline(always)]
    pub fn is_radius_lower_bound(&self) -> bool {
        (self.flags & ENTRY_FLAG_RADIUS_LB) != 0
    }

    #[inline(always)]
    pub fn used_mgs_qr(&self) -> bool {
        (self.flags & ENTRY_FLAG_USED_MGS_QR) != 0
    }

    #[inline(always)]
    pub fn used_tier2(&self) -> bool {
        (self.flags & ENTRY_FLAG_USED_TIER2) != 0
    }

    #[inline(always)]
    pub fn used_nullspace(&self) -> bool {
        (self.flags & ENTRY_FLAG_USED_NULLSPACE) != 0
    }

    #[inline(always)]
    pub fn used_eft_ir(&self) -> bool {
        (self.flags & ENTRY_FLAG_USED_EFT_IR) != 0
    }

    #[inline(always)]
    pub fn is_thin(&self) -> bool {
        (self.flags & ENTRY_FLAG_IS_THIN) != 0
    }

    #[inline(always)]
    pub fn is_ambiguous_radius_kept(&self) -> bool {
        (self.flags & ENTRY_FLAG_AMBIGUOUS_RAD_KEPT) != 0
    }

    #[inline(always)]
    pub fn max_kkt_residual(&self) -> f64 {
        self.max_kkt_residual_f32 as f64
    }

    #[inline(always)]
    pub(crate) fn latch_well_conditioned(&mut self, r_cut: f64) {
        if self.is_fast_well_conditioned(r_cut) {
            self.flags |= ENTRY_FLAG_WELL_CONDITIONED;
        } else {
            self.flags &= !ENTRY_FLAG_WELL_CONDITIONED;
        }
    }

    /// Hard eviction: release the entire `WarmPayload` in one step (returns freed warm heap bytes)
    /// while refreshing `heap_bytes_u24` so any `ActiveSetKey::Dyn` backing allocation remains accounted.
    #[inline]
    pub(crate) fn evict_warm(&mut self) -> usize {
        let freed = if let Some(w) = self.warm.take() {
            WARM_SLOT_BYTES.saturating_add(w.heap_bytes())
        } else {
            0
        };
        let _ = self.refresh_heap_bytes_cache();
        freed
    }

    #[inline]
    pub fn heap_bytes(&self) -> usize {
        let warm_b = match self.warm {
            Some(ref w) => WARM_SLOT_BYTES.saturating_add(w.heap_bytes()),
            None => 0,
        };
        let key_b = match self.key {
            ActiveSetKey::Dyn(ref ws) if !ws.is_empty() => {
                ws.len().saturating_mul(8).saturating_add(16)
            }
            _ => 0,
        };
        warm_b.saturating_add(key_b)
    }

    /// Compute and cache exact `heap_bytes()` in the 3 padding bytes of [`StackEntry`] so deque
    /// pops and steals never dereference `self.warm` while holding a mutex lock.
    #[inline]
    pub(crate) fn refresh_heap_bytes_cache(&mut self) -> usize {
        let b = self.heap_bytes();
        self.heap_bytes_u24 = if b < HEAP_BYTES_U24_SENTINEL {
            [b as u8, (b >> 8) as u8, (b >> 16) as u8]
        } else {
            [0xFF; 3]
        };
        b
    }

    /// Zero-dereference read of cached `heap_bytes()` (falls back to `self.heap_bytes()` only if
    /// uncached or `>= 16 MiB`).
    #[inline(always)]
    pub(crate) fn heap_bytes_cached(&self) -> usize {
        let v = (self.heap_bytes_u24[0] as usize)
            | ((self.heap_bytes_u24[1] as usize) << 8)
            | ((self.heap_bytes_u24[2] as usize) << 16);
        let out = if v == HEAP_BYTES_U24_SENTINEL {
            self.heap_bytes()
        } else {
            v
        };
        debug_assert_eq!(out, self.heap_bytes());
        out
    }

    #[inline]
    pub fn is_fast_well_conditioned(&self, r_cut: f64) -> bool {
        if self.used_tier2() {
            return false;
        }
        match self.warm {
            Some(ref w) => w.r_lower_64() >= 10.0 * r_cut,
            None => (self.flags & ENTRY_FLAG_WELL_CONDITIONED) != 0,
        }
    }

    #[inline(always)]
    pub(crate) fn is_fast_well_conditioned_flag(&self) -> bool {
        (self.flags & ENTRY_FLAG_WELL_CONDITIONED) != 0
    }
}

/// Reusable scratch buffers for zero-allocation symmetry-orbit region preparation.
#[derive(Default)]
pub(crate) struct OrbitScratch {
    pub f_z_rot: Vec<f64>,
    pub g_z_rot: Vec<f64>,
    pub norm_rot: Vec<f64>,
}

impl OrbitScratch {
    #[inline]
    pub fn memory_bytes(&self) -> usize {
        (self.f_z_rot.capacity() + self.g_z_rot.capacity() + self.norm_rot.capacity())
            .saturating_mul(std::mem::size_of::<f64>())
    }

    #[inline]
    pub fn clear_and_shrink(&mut self) {
        self.f_z_rot.clear();
        self.f_z_rot.shrink_to_fit();
        self.g_z_rot.clear();
        self.g_z_rot.shrink_to_fit();
        self.norm_rot.clear();
        self.norm_rot.shrink_to_fit();
    }
}

/// Borrowed prepared payload for a single symmetry-orbit member (zero heap allocations).
pub(crate) struct OrbitMemberPayload<'a> {
    pub perm_m: Option<&'a [usize]>,
    pub a_norm: &'a [f64],
    pub b_norm: &'a [f64],
    pub center: &'a [f64],
    pub radius: f64,
    pub f_z_red: &'a [f64],
    pub g_z_red: &'a [f64],
    pub flags: RegionFlags,
    pub ambiguous_radius_kept: bool,
    pub ws_mem_bytes: usize,
}

/// Owned, thread-transferable region payload produced by `prepare_orbit_regions` (shared by 1T & MT).
#[derive(Default)]
pub(crate) struct PreparedRegion {
    pub active_orig_u32: Vec<u32>,
    pub n_facets: usize,
    pub a_norm: Vec<f64>,
    pub b_norm: Vec<f64>,
    pub a_orig: Vec<f64>,
    pub b_orig: Vec<f64>,
    pub center_norm: Vec<f64>,
    pub center_orig: Vec<f64>,
    pub radius: f64,
    pub f_z: Option<Vec<f64>>,
    pub g_z: Option<Vec<f64>>,
    pub flags: RegionFlags,
    pub ambiguous_radius_kept: bool,
}

impl PreparedRegion {
    #[inline]
    pub fn estimated_bytes(&self) -> usize {
        let mut b = std::mem::size_of::<Self>()
            .saturating_add(self.active_orig_u32.capacity() * 4)
            .saturating_add(
                (self.a_norm.capacity()
                    + self.b_norm.capacity()
                    + self.a_orig.capacity()
                    + self.b_orig.capacity()
                    + self.center_norm.capacity()
                    + self.center_orig.capacity())
                    * 8,
            );
        if let Some(ref fz) = self.f_z {
            b = b.saturating_add(fz.capacity() * 8);
        }
        if let Some(ref gz) = self.g_z {
            b = b.saturating_add(gz.capacity() * 8);
        }
        b
    }

    #[inline]
    pub fn as_view(&self, region_idx: usize) -> RegionView<'_> {
        RegionView {
            region_idx,
            active_set: &self.active_orig_u32,
            n_facets: self.n_facets,
            a_norm: &self.a_norm,
            b_norm: &self.b_norm,
            a_orig: &self.a_orig,
            b_orig: &self.b_orig,
            cheb_center_norm: &self.center_norm,
            cheb_center_orig: &self.center_orig,
            cheb_radius_norm: self.radius,
            f_z: self.f_z.as_deref(),
            g_z: self.g_z.as_deref(),
            flags: self.flags,
        }
    }
}

#[derive(Copy, Clone)]
pub(crate) struct GraphParams<'a, 'raw> {
    pub prob: &'a NormalizedProblem<'raw>,
    pub online: OnlineRef<'a, 'raw>,
    pub sym: Option<&'a SymmetryGroup>,
    pub r_cut: f64,
    pub compute_primal_laws: bool,
    pub is_psd_or_lp: bool,
    pub deadline: Option<Instant>,
}

pub(crate) struct BackendScratch<'w> {
    pub kkt_ws: &'w mut KktWorkspace,
    pub minrep_ws: &'w mut MinrepWorkspace,
    pub online_ws: &'w mut OnlineWorkspace,
    pub diag: &'w mut SolveDiagnostics,
    pub prof: &'w mut PhaseProfiler,
    pub idx_buf: &'w mut Vec<usize>,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum ClaimOutcome {
    Claimed,
    Existing(VisitedEntry),
    PrunedLicq,
    PrunedClause,
}

pub(crate) trait GraphBackend<'a, 'raw: 'a> {
    fn params(&self) -> GraphParams<'a, 'raw>;
    fn orig_to_ineq(&self) -> &[usize];
    fn scratch(&mut self) -> BackendScratch<'_>;
    #[inline]
    fn screen_inactive_add_into(
        &mut self,
        cur_key: &ActiveSetKey,
        add_c: usize,
        out: &mut SmallDrops,
        out_v: Option<&mut SmallV>,
    ) -> InactiveAddScreenCode {
        let params = self.params();
        if params.is_psd_or_lp {
            out.clear();
            if let Some(sv) = out_v {
                sv.valid = false;
            }
            InactiveAddScreenCode::None
        } else {
            let sc = self.scratch();
            screen_inactive_add_for_parent_into(params.prob, sc.kkt_ws, cur_key, add_c, out, out_v)
        }
    }
    fn is_stop_requested(&self) -> bool;
    fn check_periodic_limits(&mut self) -> Result<(), SolveStatus>;
    #[inline(always)]
    fn is_high_mem_pressure(&self) -> bool {
        false
    }
    #[inline(always)]
    fn visited_is_local_small64(&self) -> bool {
        false
    }
    #[inline(always)]
    fn visited_prefetch_hash(&self, _hash: u64) {}
    #[inline(always)]
    fn visited_has_l1(&self) -> bool {
        false
    }
    #[inline(always)]
    fn visited_get_l1(&self, _key: &ActiveSetKey, _hash: u64) -> Option<VisitedEntry> {
        None
    }
    fn visited_get_raw(&self, key: &ActiveSetKey, hash: u64) -> Option<VisitedEntry>;
    fn visited_get_raw_dyn(&self, words: &[u64], hash: u64) -> Option<VisitedEntry>;
    fn visited_claim_unless_licq(
        &mut self,
        key: &ActiveSetKey,
        hash: u64,
        skip_write_licq: bool,
        skip_write_clause: bool,
    ) -> Result<ClaimOutcome, SolveStatus>;
    fn visited_finish(&mut self, key: ActiveSetKey, hash: u64, state: CellState);
    fn enqueue_child(&mut self, entry: PendingEntry, first_hint: Option<EntryFacetHint>);
    fn emit_prepared_regions(&mut self, batch: Vec<PreparedRegion>) -> Result<(), SolveStatus>;

    /// Returns `true` iff this backend is running inside a clipped `domain_decomp` leaf box
    /// (`leaf_box.has_any_artificial_cut()`), where a region touching an artificial cut is NEVER
    /// exported from `leaf_prob` and is instead re-evaluated & certified on `base_prob`.
    #[inline]
    fn is_clipped_leaf(&self) -> bool {
        false
    }

    /// Cold-path emission for a region whose export ball polish failed on a clipped `leaf_prob`
    /// sub-box; `domain_decomp` backends ALWAYS route this through full-domain `base_prob`
    /// canonical evaluation & certification (`emit_slow_cross_cut`), failing closed if `base_prob`
    /// itself fails. Non-decomp backends fail closed immediately.
    fn emit_clipped_deferred_region(
        &mut self,
        _sys: &KktSystem,
        _facets: &FacetBatch,
        reason: String,
    ) -> Result<(), SolveStatus> {
        Err(SolveStatus::NumericalError { reason })
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_and_emit_regions(
        &mut self,
        sys: &KktSystem,
        center: &[f64],
        radius: f64,
        r_lower_64: f64,
        is_radius_lower_bound: bool,
        facets: &FacetBatch,
    ) -> Result<(), SolveStatus> {
        let params = self.params();
        let batch = {
            let sc = self.scratch();
            let t_law = sc.prof.start();
            let res = prepare_orbit_regions(
                params.prob,
                params.sym,
                params.compute_primal_laws,
                sys,
                center,
                radius,
                r_lower_64,
                is_radius_lower_bound,
                params.r_cut,
                facets,
                params.deadline,
                sc.kkt_ws,
                sc.idx_buf,
            );
            sc.prof.stop(PhaseBucket::ExpLaw, t_law);
            res?
        };
        self.emit_prepared_regions(batch)
    }
}

/// Single-threaded graph exploration state with dual-queue well-conditioned-first FIFO.
pub struct ExplorationCtx<'a, 'raw> {
    pub prob: &'a NormalizedProblem<'raw>,
    pub online: OnlineRef<'a, 'raw>,
    pub online_ws: OnlineWorkspace,
    pub kkt_ws: KktWorkspace,
    pub minrep_ws: MinrepWorkspace,
    pub visited: LocalVisited,
    pub fast_q: VecDeque<StackEntry>,
    pub cold_q: VecDeque<StackEntry>,
    pub(crate) frontier_heap_bytes: usize,
    pub(crate) warm_page_tracker: Arc<AtomicUsize>,
    pub r_cut: f64,
    pub compute_primal_laws: bool,
    pub is_psd_or_lp: bool,
    pub limits: &'a ResourceLimits,
    pub start_time: Instant,
    pub deadline: Option<Instant>,
    pub diag: SolveDiagnostics,
    pub prof: PhaseProfiler,
    pub sym: Option<&'a SymmetryGroup>,
    pub(crate) orig_to_ineq: Vec<usize>,
    pub(crate) base_overhead_bytes: usize,
    pub(crate) idx_buf: Vec<usize>,
    pub(crate) export_buf: PreparedRegion,
    pub(crate) orbit_scratch: OrbitScratch,
    pub(crate) k_box_attempted: bool,
    pub(crate) pops_done: usize,
    pub(crate) limit_time_tick: u32,
    pub(crate) limit_mem_tick: u32,
    pub(crate) last_mem_used: usize,
}

pub(crate) struct LocalBackend<'b, 'a, 'raw> {
    pub ctx: &'b mut ExplorationCtx<'a, 'raw>,
    pub sink: &'b mut dyn RegionSink,
}

impl<'b, 'a, 'raw: 'a> GraphBackend<'a, 'raw> for LocalBackend<'b, 'a, 'raw> {
    #[inline]
    fn params(&self) -> GraphParams<'a, 'raw> {
        GraphParams {
            prob: self.ctx.prob,
            online: self.ctx.online,
            sym: self.ctx.sym,
            r_cut: self.ctx.r_cut,
            compute_primal_laws: self.ctx.compute_primal_laws,
            is_psd_or_lp: self.ctx.is_psd_or_lp,
            deadline: self.ctx.deadline,
        }
    }

    #[inline]
    fn orig_to_ineq(&self) -> &[usize] {
        &self.ctx.orig_to_ineq
    }

    #[inline]
    fn scratch(&mut self) -> BackendScratch<'_> {
        BackendScratch {
            kkt_ws: &mut self.ctx.kkt_ws,
            minrep_ws: &mut self.ctx.minrep_ws,
            online_ws: &mut self.ctx.online_ws,
            diag: &mut self.ctx.diag,
            prof: &mut self.ctx.prof,
            idx_buf: &mut self.ctx.idx_buf,
        }
    }

    #[inline]
    fn is_stop_requested(&self) -> bool {
        false
    }

    #[inline]
    fn check_periodic_limits(&mut self) -> Result<(), SolveStatus> {
        let extra = if self.ctx.limits.max_memory_bytes.is_some() {
            self.sink.current_bytes()
        } else {
            0
        };
        self.ctx.check_limits(extra)
    }

    #[inline(always)]
    fn is_high_mem_pressure(&self) -> bool {
        self.ctx
            .limits
            .max_memory_bytes
            .is_some_and(|lim| crate::steal_pool::is_high_mem_pressure(self.ctx.last_mem_used, lim))
    }
    #[inline(always)]
    fn visited_is_local_small64(&self) -> bool {
        self.ctx.visited.is_small64()
    }

    #[inline(always)]
    fn visited_prefetch_hash(&self, hash: u64) {
        self.ctx.visited.prefetch_hash(hash);
    }

    #[inline]
    fn visited_get_raw(&self, key: &ActiveSetKey, hash: u64) -> Option<VisitedEntry> {
        self.ctx.visited.get_raw_with_hash(key, hash)
    }

    #[inline]
    fn visited_get_raw_dyn(&self, words: &[u64], hash: u64) -> Option<VisitedEntry> {
        self.ctx.visited.get_raw_dyn_words_with_hash(words, hash)
    }

    #[inline]
    fn visited_claim_unless_licq(
        &mut self,
        key: &ActiveSetKey,
        hash: u64,
        skip_write_licq: bool,
        skip_write_clause: bool,
    ) -> Result<ClaimOutcome, SolveStatus> {
        match self.ctx.visited.get_raw_with_hash(key, hash) {
            Some(ve) => Ok(ClaimOutcome::Existing(ve)),
            None => {
                if skip_write_licq && !key.is_empty() && self.ctx.kkt_ws.cache.is_licq_superset(key)
                {
                    return Ok(ClaimOutcome::PrunedLicq);
                }
                if skip_write_clause && self.ctx.kkt_ws.cache.clause_cache.is_cand_infeasible(key) {
                    return Ok(ClaimOutcome::PrunedClause);
                }
                Ok(ClaimOutcome::Claimed)
            }
        }
    }

    #[inline]
    fn visited_finish(&mut self, key: ActiveSetKey, hash: u64, state: CellState) {
        self.ctx
            .visited
            .insert_if_absent_with_hash(key, hash, state);
    }

    #[inline]
    fn enqueue_child(&mut self, entry: PendingEntry, first_hint: Option<EntryFacetHint>) {
        self.ctx.push_pending_with_hint(entry, first_hint);
    }

    fn emit_prepared_regions(&mut self, batch: Vec<PreparedRegion>) -> Result<(), SolveStatus> {
        let track_mem = self.ctx.limits.max_memory_bytes.is_some();
        for prep in &batch {
            let extra = if track_mem {
                self.sink
                    .current_bytes()
                    .saturating_add(self.sink.extra_bytes_per_region(
                        self.ctx.prob.n_orig,
                        self.ctx.prob.p_orig,
                        prep.n_facets,
                    ))
            } else {
                0
            };
            self.ctx.check_limits(extra)?;
            let view = prep.as_view(self.ctx.diag.n_regions);
            let t_emit = self.ctx.prof.start();
            self.sink.on_region(&view)?;
            self.ctx.prof.stop(PhaseBucket::ExpEmit, t_emit);
            self.ctx.diag.n_regions += 1;
            if prep.ambiguous_radius_kept {
                self.ctx.diag.n_ambiguous_radius_kept += 1;
            }
        }
        Ok(())
    }

    fn prepare_and_emit_regions(
        &mut self,
        sys: &KktSystem,
        center: &[f64],
        radius: f64,
        r_lower_64: f64,
        is_radius_lower_bound: bool,
        facets: &FacetBatch,
    ) -> Result<(), SolveStatus> {
        if let Some(sym) = self.ctx.sym {
            let prob = self.ctx.prob;
            let n_facets = facets.len();
            if self.ctx.limits.max_memory_bytes.is_some() {
                let extra =
                    self.sink
                        .current_bytes()
                        .saturating_add(self.sink.extra_bytes_per_region(
                            prob.n_orig,
                            prob.p_orig,
                            n_facets,
                        ));
                self.ctx.check_limits(extra)?;
            }
            let compute_primal_laws = self.ctx.compute_primal_laws;
            let r_cut = self.ctx.r_cut;
            let deadline = self.ctx.deadline;
            let limits = self.ctx.limits;
            let base_overhead = self.ctx.base_overhead_bytes;
            let shared_precomp = self.ctx.kkt_ws.shared_precomp_bytes();
            let track_mem = limits.max_memory_bytes.is_some();
            let t_law = self.ctx.prof.start();
            let ctx = &mut *self.ctx;
            let sink = &mut *self.sink;
            let res = for_each_prepared_orbit_member(
                prob,
                Some(sym),
                compute_primal_laws,
                sys,
                center,
                radius,
                r_lower_64,
                is_radius_lower_bound,
                r_cut,
                facets,
                deadline,
                limits.max_memory_bytes.is_some(),
                &mut ctx.kkt_ws,
                &mut ctx.idx_buf,
                &mut ctx.orbit_scratch,
                |member| {
                    if let Some(max_r) = limits.max_regions {
                        if ctx.diag.n_regions >= max_r {
                            return Err(SolveStatus::RegionLimitReached);
                        }
                    }
                    if let Some(dl) = deadline {
                        let tick = ctx.limit_time_tick;
                        ctx.limit_time_tick = tick.wrapping_add(1);
                        if (tick & 31) == 0 && Instant::now() >= dl {
                            return Err(SolveStatus::TimeLimitReached);
                        }
                    }
                    if let Some(max_mem) = limits.max_memory_bytes {
                        let extra = if track_mem {
                            sink.current_bytes()
                                .saturating_add(sink.extra_bytes_per_region(
                                    prob.n_orig,
                                    prob.p_orig,
                                    n_facets,
                                ))
                        } else {
                            0
                        };
                        let used = base_overhead
                            .saturating_add(shared_precomp)
                            .saturating_add(member.ws_mem_bytes)
                            .saturating_add(ctx.minrep_ws.memory_bytes())
                            .saturating_add(ctx.visited.memory_bytes())
                            .saturating_add(ctx.export_buf.estimated_bytes())
                            .saturating_add(
                                (ctx.fast_q.capacity() + ctx.cold_q.capacity())
                                    .saturating_mul(std::mem::size_of::<StackEntry>()),
                            )
                            .saturating_add(
                                ctx.frontier_heap_bytes
                                    .max(ctx.warm_page_tracker.load(Ordering::Relaxed)),
                            )
                            .saturating_add(extra);
                        ctx.last_mem_used = used;
                        if used > max_mem {
                            for e in ctx.fast_q.iter_mut().chain(ctx.cold_q.iter_mut()) {
                                e.latch_well_conditioned(r_cut);
                                let freed = e.evict_warm();
                                ctx.frontier_heap_bytes =
                                    ctx.frontier_heap_bytes.saturating_sub(freed);
                            }
                            let used2 = base_overhead
                                .saturating_add(shared_precomp)
                                .saturating_add(member.ws_mem_bytes)
                                .saturating_add(ctx.minrep_ws.memory_bytes())
                                .saturating_add(ctx.visited.memory_bytes())
                                .saturating_add(ctx.export_buf.estimated_bytes())
                                .saturating_add(
                                    (ctx.fast_q.capacity() + ctx.cold_q.capacity())
                                        .saturating_mul(std::mem::size_of::<StackEntry>()),
                                )
                                .saturating_add(
                                    ctx.frontier_heap_bytes
                                        .max(ctx.warm_page_tracker.load(Ordering::Relaxed)),
                                )
                                .saturating_add(extra);
                            ctx.last_mem_used = used2;
                            if used2 > max_mem {
                                return Err(SolveStatus::MemoryLimitReached);
                            }
                        }
                    }
                    fill_prepared_region_in_place(
                        &mut ctx.export_buf,
                        prob,
                        compute_primal_laws,
                        &sys.active_ineq,
                        member.perm_m,
                        member.a_norm,
                        member.b_norm,
                        member.center,
                        member.radius,
                        member.f_z_red,
                        member.g_z_red,
                        member.flags,
                    );
                    if !prob.is_zero_theta_center {
                        audit_exported_hrep_quantization(
                            prob,
                            &ctx.export_buf.a_norm,
                            &ctx.export_buf.b_norm,
                            &ctx.export_buf.a_orig,
                            &ctx.export_buf.b_orig,
                            member.radius,
                            r_cut,
                        )?;
                    }
                    let view = ctx.export_buf.as_view(ctx.diag.n_regions);
                    let t_emit = ctx.prof.start();
                    sink.on_region(&view)?;
                    ctx.prof.stop(PhaseBucket::ExpEmit, t_emit);
                    ctx.diag.n_regions += 1;
                    if member.ambiguous_radius_kept {
                        ctx.diag.n_ambiguous_radius_kept += 1;
                    }
                    Ok(())
                },
            );
            ctx.prof.stop(PhaseBucket::ExpLaw, t_law);
            return res;
        }

        let prob = self.ctx.prob;
        let n_facets = facets.len();
        let extra = if self.ctx.limits.max_memory_bytes.is_some() {
            self.sink
                .current_bytes()
                .saturating_add(self.sink.extra_bytes_per_region(
                    prob.n_orig,
                    prob.p_orig,
                    n_facets,
                ))
        } else {
            0
        };
        self.ctx.check_limits(extra)?;

        let t_law = self.ctx.prof.start();
        let mut flags = RegionFlags::empty();
        if sys.used_qr_protection {
            flags.insert(RegionFlags::USED_QR_PROTECTION);
        }
        if sys.is_degen_dual {
            flags.insert(RegionFlags::IS_DEGENERATE_DUAL);
        }
        if sys.is_degen_primal {
            flags.insert(RegionFlags::IS_DEGENERATE_PRIMAL);
        }
        if is_radius_lower_bound {
            flags.insert(RegionFlags::IS_RADIUS_LOWER_BOUND);
        }

        let buf = &mut self.ctx.export_buf;
        fill_sorted_active_orig_u32(
            &mut buf.active_orig_u32,
            &sys.active_ineq,
            &prob.ineq_orig_indices,
            None,
        );

        let p_orig = prob.p_orig;
        let p_eff = prob.p_eff;
        let n_orig = prob.n_orig;
        let a_norm_slice = &facets.normals[..n_facets * p_eff];
        let b_norm_slice = &facets.rhs[..n_facets];
        let uniform_full_p = prob.is_uniform_theta_scale && p_eff == p_orig;
        let identity_theta =
            uniform_full_p && prob.is_zero_theta_center && prob.uniform_theta_scale == 1.0;
        let (a_orig_slice, b_orig_slice): (&[f64], &[f64]) = if uniform_full_p {
            if identity_theta {
                (a_norm_slice, b_norm_slice)
            } else if prob.is_zero_theta_center {
                let scale = prob.uniform_theta_scale;
                buf.b_orig.clear();
                buf.b_orig.reserve(n_facets);
                for &bn in b_norm_slice {
                    buf.b_orig.push(bn * scale);
                }
                (a_norm_slice, &buf.b_orig)
            } else {
                unnormalize_facets_to_orig(
                    prob,
                    a_norm_slice,
                    b_norm_slice,
                    n_facets,
                    &mut buf.a_orig,
                    &mut buf.b_orig,
                );
                audit_exported_hrep_quantization(
                    prob,
                    a_norm_slice,
                    b_norm_slice,
                    &buf.a_orig,
                    &buf.b_orig,
                    radius,
                    self.ctx.r_cut,
                )?;
                (&buf.a_orig, &buf.b_orig)
            }
        } else {
            unnormalize_facets_to_orig(
                prob,
                a_norm_slice,
                b_norm_slice,
                n_facets,
                &mut buf.a_orig,
                &mut buf.b_orig,
            );
            if !prob.is_zero_theta_center {
                audit_exported_hrep_quantization(
                    prob,
                    a_norm_slice,
                    b_norm_slice,
                    &buf.a_orig,
                    &buf.b_orig,
                    radius,
                    self.ctx.r_cut,
                )?;
            }
            (&buf.a_orig, &buf.b_orig)
        };

        let center_orig_slice: &[f64] = if identity_theta {
            center
        } else {
            buf.center_orig.resize(p_orig, 0.0);
            prob.theta_norm_to_orig(center, &mut buf.center_orig);
            &buf.center_orig
        };
        let identity_primal_law = prob.rank_eq == 0 && identity_theta;
        if self.ctx.compute_primal_laws && !identity_primal_law {
            let f_o = buf.f_z.get_or_insert_with(Vec::new);
            let g_o = buf.g_z.get_or_insert_with(Vec::new);
            f_o.resize(n_orig * p_orig, 0.0);
            g_o.resize(n_orig, 0.0);
            prob.law_red_to_orig(&sys.f_z_red, &sys.g_z_red, f_o, g_o);
        }
        self.ctx.prof.stop(PhaseBucket::ExpLaw, t_law);

        let view = RegionView {
            region_idx: self.ctx.diag.n_regions,
            active_set: &buf.active_orig_u32,
            n_facets,
            a_norm: a_norm_slice,
            b_norm: b_norm_slice,
            a_orig: a_orig_slice,
            b_orig: b_orig_slice,
            cheb_center_norm: center,
            cheb_center_orig: center_orig_slice,
            cheb_radius_norm: radius,
            f_z: if self.ctx.compute_primal_laws {
                if identity_primal_law {
                    Some(&sys.f_z_red)
                } else {
                    buf.f_z.as_deref()
                }
            } else {
                None
            },
            g_z: if self.ctx.compute_primal_laws {
                if identity_primal_law {
                    Some(&sys.g_z_red)
                } else {
                    buf.g_z.as_deref()
                }
            } else {
                None
            },
            flags,
        };
        let t_emit = self.ctx.prof.start();
        self.sink.on_region(&view)?;
        self.ctx.prof.stop(PhaseBucket::ExpEmit, t_emit);
        self.ctx.diag.n_regions += 1;
        if sys.ambiguous_radius_kept {
            self.ctx.diag.n_ambiguous_radius_kept += 1;
        }
        Ok(())
    }
}

#[inline]
pub(crate) fn canonicalize_key_only(
    sym: Option<&SymmetryGroup>,
    key: &ActiveSetKey,
) -> ActiveSetKey {
    if let Some(s) = sym {
        if s.is_canonical(key) {
            key.clone()
        } else {
            s.canonicalize(key).0
        }
    } else {
        key.clone()
    }
}

pub(crate) fn key_from_tight_at_raw(
    prob: &NormalizedProblem<'_>,
    z: &[f64],
    theta_orig: &[f64],
) -> ActiveSetKey {
    let n = prob.raw.n;
    let p = prob.raw.p;
    let mut key = ActiveSetKey::empty(prob.m_ineq);
    for (ii, &orig_r) in prob.ineq_orig_indices.iter().enumerate() {
        let a_row = &prob.raw.a[orig_r * n..(orig_r + 1) * n];
        let a_nrm = a_row.iter().map(|v| v * v).sum::<f64>().sqrt();
        if a_nrm <= 0.0 {
            continue;
        }
        let az = neumaier_dot(a_row, z);
        let rhs = prob.raw.b[orig_r]
            + neumaier_dot(&prob.raw.b_th[orig_r * p..(orig_r + 1) * p], theta_orig);
        if (rhs - az) / a_nrm <= 1e-8 * (1.0 + (rhs / a_nrm).abs()) {
            key = key.with_inserted(ii);
        }
    }
    key
}

/// Build the `raw` inequality index -> presolved `prob.m_ineq` index lookup table, resolving
/// deduplicated original rows to their surviving equivalent representative when still present.
pub(crate) fn build_orig_to_ineq(
    prob: &NormalizedProblem<'_>,
    dedup_aliases: &[(usize, usize)],
) -> Vec<usize> {
    let mut orig_to_ineq = vec![usize::MAX; prob.raw.m];
    for (ii, &orig_r) in prob.ineq_orig_indices.iter().enumerate() {
        orig_to_ineq[orig_r] = ii;
    }
    for &(orig_dropped, orig_rep) in dedup_aliases {
        if orig_dropped < orig_to_ineq.len()
            && orig_rep < orig_to_ineq.len()
            && orig_to_ineq[orig_dropped] == usize::MAX
        {
            let rep_ii = orig_to_ineq[orig_rep];
            if rep_ii != usize::MAX {
                orig_to_ineq[orig_dropped] = rep_ii;
            }
        }
    }
    orig_to_ineq
}

pub(crate) fn key_from_orig_active_map(
    orig_to_ineq: &[usize],
    m_ineq: usize,
    orig_active: &[usize],
) -> ActiveSetKey {
    let mut key = ActiveSetKey::empty(m_ineq);
    for &orig_i in orig_active {
        if orig_i < orig_to_ineq.len() {
            let ii = orig_to_ineq[orig_i];
            if ii != usize::MAX {
                key = key.with_inserted(ii);
            }
        }
    }
    key
}

#[inline]
pub(crate) fn fill_sorted_active_orig_u32(
    out: &mut Vec<u32>,
    active_ineq: &[usize],
    ineq_orig_indices: &[usize],
    perm_m: Option<&[usize]>,
) {
    out.clear();
    out.reserve(active_ineq.len());
    let mut prev = 0u32;
    let mut sorted = true;
    if let Some(pm) = perm_m {
        for &ii in active_ineq {
            let v = ineq_orig_indices[pm[ii]] as u32;
            sorted &= v >= prev;
            prev = v;
            out.push(v);
        }
    } else {
        for &ii in active_ineq {
            let v = ineq_orig_indices[ii] as u32;
            sorted &= v >= prev;
            prev = v;
            out.push(v);
        }
    }
    if !sorted {
        let n = out.len();
        if n <= 16 {
            for i in 1..n {
                let key = out[i];
                let mut j = i;
                while j > 0 && out[j - 1] > key {
                    out[j] = out[j - 1];
                    j -= 1;
                }
                out[j] = key;
            }
        } else {
            out.sort_unstable();
        }
    }
}

#[inline]
fn exact_single_axis_norm_facet(f_norm: &[f64]) -> Option<(usize, f64)> {
    let mut axis = None;
    for (j, &v) in f_norm.iter().enumerate() {
        if v != 0.0 {
            if axis.is_some() {
                return None;
            }
            axis = Some((j, v));
        }
    }
    axis
}

/// Export an original-space `DomainPoly` facet directly from `(raw.ath, raw.bth)` when
/// `(f_norm, bn)` matches one of the `raw.k_th` domain polytope rows, avoiding catastrophic
/// `theta_center` subtract-then-add cancellation on eccentric boxes (`|c| / s >> 1`).
#[cold]
#[inline(never)]
fn try_exact_domain_poly_orig_facet(
    prob: &NormalizedProblem<'_>,
    f_norm: &[f64],
    bn: f64,
    row_o: &mut [f64],
) -> Option<f64> {
    let raw = prob.raw;
    let k_raw = raw.k_th;
    let p_orig = prob.p_orig;
    let p_eff = prob.p_eff;
    let k_norm_raw = prob.k_th_norm.min(k_raw);
    if k_norm_raw == 0 || prob.a_th_norm.len() < k_norm_raw * p_eff {
        return None;
    }
    let tol_a = 4.0 * f64::EPSILON;
    let tol_b = 4.0 * f64::EPSILON * (1.0 + bn.abs());
    let mut matched_norm_c = None;
    for c in 0..k_norm_raw {
        if (bn - prob.b_th_norm[c]).abs() > tol_b {
            continue;
        }
        let a_ref = &prob.a_th_norm[c * p_eff..(c + 1) * p_eff];
        if a_ref
            .iter()
            .zip(f_norm.iter())
            .all(|(&x, &y)| (x - y).abs() <= tol_a)
        {
            matched_norm_c = Some(c);
            break;
        }
    }
    let target_norm_c = matched_norm_c?;

    // Map `target_norm_c` back to its exact `raw_c in 0..k_raw`, mirroring `NormalizedProblem::from_raw`
    // skip conditions (all-zero raw row or all-zero free-parameter slope).
    let mut norm_c = 0usize;
    let mut matched_raw_c = None;
    for raw_c in 0..k_raw {
        let b_raw = raw.bth[raw_c];
        let mut row_nonfinite = !b_raw.is_finite();
        let mut any_nonzero_raw = b_raw != 0.0;
        for j in 0..p_orig {
            let a_jc = raw.ath[j * k_raw + raw_c];
            if !a_jc.is_finite() {
                row_nonfinite = true;
            } else if a_jc != 0.0 {
                any_nonzero_raw = true;
                if !prob.theta_center[j].is_finite() {
                    row_nonfinite = true;
                }
            }
        }
        if !row_nonfinite {
            if !any_nonzero_raw {
                continue;
            }
            let has_free_slope = prob.free_param_indices.iter().any(|&orig_j| {
                raw.ath[orig_j * k_raw + raw_c] != 0.0 && prob.theta_scale[orig_j] != 0.0
            });
            if !has_free_slope {
                continue;
            }
        }
        if norm_c == target_norm_c {
            if !row_nonfinite {
                matched_raw_c = Some(raw_c);
            }
            break;
        }
        norm_c += 1;
    }
    let raw_c = matched_raw_c?;

    row_o.fill(0.0);
    if p_eff == p_orig {
        for j in 0..p_orig {
            row_o[j] = raw.ath[j * k_raw + raw_c];
        }
        let nrm = crate::kkt_precomp::overflow_safe_l2(row_o);
        if !(nrm > 0.0 && nrm.is_finite()) {
            return None;
        }
        let rhs_o = raw.bth[raw_c] / nrm;
        if !rhs_o.is_finite() {
            return None;
        }
        for v in row_o.iter_mut() {
            let q = *v / nrm;
            if !q.is_finite() {
                return None;
            }
            *v = q;
        }
        Some(rhs_o)
    } else {
        for &orig_j in &prob.free_param_indices {
            row_o[orig_j] = raw.ath[orig_j * k_raw + raw_c];
        }
        let nrm = crate::kkt_precomp::overflow_safe_l2(row_o);
        if !(nrm > 0.0 && nrm.is_finite()) {
            return None;
        }
        let (mut s_hi, mut s_lo) = (raw.bth[raw_c], 0.0f64);
        for j in 0..p_orig {
            if prob.theta_scale[j] == 0.0 {
                let (p_hi, p_lo) = two_prod(-raw.ath[j * k_raw + raw_c], prob.theta_center[j]);
                let (sn, q) = two_sum(s_hi, p_hi);
                s_hi = sn;
                s_lo += q + p_lo;
            }
        }
        let rhs_o = (s_hi + s_lo) / nrm;
        if !rhs_o.is_finite() {
            return None;
        }
        for &orig_j in &prob.free_param_indices {
            let q = row_o[orig_j] / nrm;
            if !q.is_finite() {
                return None;
            }
            row_o[orig_j] = q;
        }
        Some(rhs_o)
    }
}

#[cold]
#[inline(never)]
fn unnormalize_facets_to_orig_non_centered(
    prob: &NormalizedProblem<'_>,
    a_norm_slice: &[f64],
    b_norm_slice: &[f64],
    n_facets: usize,
    a_orig: &mut Vec<f64>,
    b_orig: &mut Vec<f64>,
) {
    let p_orig = prob.p_orig;
    let p_eff = prob.p_eff;
    b_orig.clear();
    b_orig.reserve(n_facets);

    if prob.is_uniform_theta_scale {
        let scale = prob.uniform_theta_scale;
        if p_eff == p_orig {
            a_orig.clear();
            a_orig.extend_from_slice(&a_norm_slice[..n_facets * p_eff]);
            for fi in 0..n_facets {
                let f_norm = &a_norm_slice[fi * p_eff..(fi + 1) * p_eff];
                let bn = b_norm_slice[fi];
                if let Some((j, val)) = exact_single_axis_norm_facet(f_norm) {
                    let sgn = val.signum();
                    let row_o = &mut a_orig[fi * p_orig..(fi + 1) * p_orig];
                    row_o[j] = sgn;
                    if bn == 1.0 && val.abs() == 1.0 {
                        b_orig.push(if sgn > 0.0 {
                            prob.raw.thmax[j]
                        } else {
                            -prob.raw.thmin[j]
                        });
                    } else {
                        let (p_hi, p_lo) = two_prod(bn / val.abs(), scale);
                        let (s_hi, s_lo) = two_sum(sgn * prob.theta_center[j], p_hi);
                        b_orig.push(s_hi + (s_lo + p_lo));
                    }
                    continue;
                }
                if prob.raw.k_th > 0 {
                    let row_o = &mut a_orig[fi * p_orig..(fi + 1) * p_orig];
                    if let Some(rhs_poly) =
                        try_exact_domain_poly_orig_facet(prob, f_norm, bn, row_o)
                    {
                        b_orig.push(rhs_poly);
                        continue;
                    }
                    row_o.copy_from_slice(f_norm);
                }
                let (mut s_hi, mut s_lo) = two_prod(bn, scale);
                for j in 0..p_eff {
                    let (p_hi, p_lo) = two_prod(f_norm[j], prob.theta_center[j]);
                    let (sn, q) = two_sum(s_hi, p_hi);
                    s_hi = sn;
                    s_lo += q + p_lo;
                }
                b_orig.push(s_hi + s_lo);
            }
        } else {
            a_orig.resize(n_facets * p_orig, 0.0);
            a_orig.fill(0.0);
            for fi in 0..n_facets {
                let f_norm = &a_norm_slice[fi * p_eff..(fi + 1) * p_eff];
                let row_o = &mut a_orig[fi * p_orig..(fi + 1) * p_orig];
                let bn = b_norm_slice[fi];
                if let Some((fj, val)) = exact_single_axis_norm_facet(f_norm) {
                    let orig_j = prob.free_param_indices[fj];
                    let sgn = val.signum();
                    row_o[orig_j] = sgn;
                    if bn == 1.0 && val.abs() == 1.0 {
                        b_orig.push(if sgn > 0.0 {
                            prob.raw.thmax[orig_j]
                        } else {
                            -prob.raw.thmin[orig_j]
                        });
                    } else {
                        let (p_hi, p_lo) = two_prod(bn / val.abs(), scale);
                        let (s_hi, s_lo) = two_sum(sgn * prob.theta_center[orig_j], p_hi);
                        b_orig.push(s_hi + (s_lo + p_lo));
                    }
                    continue;
                }
                if prob.raw.k_th > 0 {
                    if let Some(rhs_poly) =
                        try_exact_domain_poly_orig_facet(prob, f_norm, bn, row_o)
                    {
                        b_orig.push(rhs_poly);
                        continue;
                    }
                    row_o.fill(0.0);
                }
                let (mut s_hi, mut s_lo) = two_prod(bn, scale);
                for (fj, &orig_j) in prob.free_param_indices.iter().enumerate() {
                    let a_fj = f_norm[fj];
                    row_o[orig_j] = a_fj;
                    let (p_hi, p_lo) = two_prod(a_fj, prob.theta_center[orig_j]);
                    let (sn, q) = two_sum(s_hi, p_hi);
                    s_hi = sn;
                    s_lo += q + p_lo;
                }
                b_orig.push(s_hi + s_lo);
            }
        }
        return;
    }

    a_orig.resize(n_facets * p_orig, 0.0);
    if p_eff != p_orig {
        a_orig.fill(0.0);
    }
    let mut inv_stack = [0.0f64; 32];
    let mut inv_heap = Vec::new();
    let mut all_inv_finite = true;
    let inv_scale: &[f64] = if p_eff <= 32 {
        for (fj, &orig_j) in prob.free_param_indices.iter().enumerate() {
            let inv = 1.0 / prob.theta_scale[orig_j];
            all_inv_finite &= inv.is_finite();
            inv_stack[fj] = inv;
        }
        &inv_stack[..p_eff]
    } else {
        inv_heap.reserve(p_eff);
        for &orig_j in &prob.free_param_indices {
            let inv = 1.0 / prob.theta_scale[orig_j];
            all_inv_finite &= inv.is_finite();
            inv_heap.push(inv);
        }
        &inv_heap[..]
    };
    for fi in 0..n_facets {
        let f_norm = &a_norm_slice[fi * p_eff..(fi + 1) * p_eff];
        let row_o = &mut a_orig[fi * p_orig..(fi + 1) * p_orig];
        let bn = b_norm_slice[fi];
        if let Some((fj, val)) = exact_single_axis_norm_facet(f_norm) {
            row_o.fill(0.0);
            let orig_j = prob.free_param_indices[fj];
            let sgn = val.signum();
            row_o[orig_j] = sgn;
            if bn == 1.0 && val.abs() == 1.0 {
                b_orig.push(if sgn > 0.0 {
                    prob.raw.thmax[orig_j]
                } else {
                    -prob.raw.thmin[orig_j]
                });
            } else {
                let (p_hi, p_lo) = two_prod(bn / val.abs(), prob.theta_scale[orig_j]);
                let (s_hi, s_lo) = two_sum(sgn * prob.theta_center[orig_j], p_hi);
                b_orig.push(s_hi + (s_lo + p_lo));
            }
            continue;
        }
        if prob.raw.k_th > 0 {
            if let Some(rhs_poly) = try_exact_domain_poly_orig_facet(prob, f_norm, bn, row_o) {
                b_orig.push(rhs_poly);
                continue;
            }
            if p_eff != p_orig {
                row_o.fill(0.0);
            }
        }
        for (fj, &orig_j) in prob.free_param_indices.iter().enumerate() {
            let coeff = if all_inv_finite {
                f_norm[fj] * inv_scale[fj]
            } else {
                f_norm[fj] / prob.theta_scale[orig_j]
            };
            row_o[orig_j] = coeff;
        }
        let nrm_o = crate::kkt_precomp::overflow_safe_l2(row_o);
        let inv = if nrm_o > 0.0 && nrm_o.is_finite() {
            1.0 / nrm_o
        } else {
            1.0
        };
        let (mut s_hi, mut s_lo) = if nrm_o > 0.0 && nrm_o.is_finite() {
            if inv.is_finite() {
                for v in row_o.iter_mut() {
                    *v *= inv;
                }
                two_prod(bn, inv)
            } else {
                for v in row_o.iter_mut() {
                    *v /= nrm_o;
                }
                (bn / nrm_o, 0.0)
            }
        } else {
            (bn, 0.0)
        };
        for &orig_j in &prob.free_param_indices {
            let (p_hi, p_lo) = two_prod(row_o[orig_j], prob.theta_center[orig_j]);
            let (sn, q) = two_sum(s_hi, p_hi);
            s_hi = sn;
            s_lo += q + p_lo;
        }
        b_orig.push(s_hi + s_lo);
    }
}

/// Fail-closed audit detecting catastrophic IEEE-754 `f64` shift quantization when exporting
/// non-centered original-coordinate halfspaces `(a_orig, b_orig)` on extreme shifted narrow boxes
/// (e.g. `[1e6, 1e6 + 1e-6]` where `|theta_center| / theta_scale ~ 2e12` and `ulp(1e6) >> 1e-12`).
///
/// Zero overhead on centered or moderately shifted domains (`max_shift_ratio <= 1e7`).
/// Exact box facets (`bn == 1.0`, mapped verbatim to `thmax`/`-thmin`) round-trip with `0.0`
/// shift and pass; non-representable interior cuts that corrupt geometry fail closed instead of
/// emitting `SOLVED` partitions that fail `empqp-verify` with `HrepMismatch`.
#[cold]
#[inline(never)]
pub(crate) fn audit_exported_hrep_quantization(
    prob: &NormalizedProblem<'_>,
    a_norm: &[f64],
    b_norm: &[f64],
    a_orig: &[f64],
    b_orig: &[f64],
    radius: f64,
    r_cut: f64,
) -> Result<(), SolveStatus> {
    if prob.is_zero_theta_center || prob.p_eff == 0 || b_norm.is_empty() {
        return Ok(());
    }
    let mut max_shift_ratio = 0.0f64;
    for &oj in &prob.free_param_indices {
        let sc = prob.theta_scale[oj].abs();
        if !(sc > 0.0 && sc.is_finite()) {
            return Err(SolveStatus::NumericalError {
                reason: format!("non-finite/zero theta_scale on free param {oj}"),
            });
        }
        let ratio = (prob.theta_center[oj] / sc).abs();
        if ratio.is_nan() || ratio > max_shift_ratio {
            max_shift_ratio = ratio;
        }
    }
    if max_shift_ratio.is_finite() && max_shift_ratio <= 1e7 {
        return Ok(());
    }
    let p_orig = prob.p_orig;
    let p_eff = prob.p_eff;
    let n_facets = b_norm.len();
    let shift_tol = (5e-7 * (1.0 + radius.abs())).min(0.25 * radius.max(r_cut));
    let mut a_rt_stack = [0.0f64; 32];
    let mut a_rt_heap = Vec::new();
    let a_rt_buf: &mut [f64] = if p_eff <= 32 {
        &mut a_rt_stack[..p_eff]
    } else {
        a_rt_heap.resize(p_eff, 0.0);
        &mut a_rt_heap[..]
    };
    for fi in 0..n_facets {
        let row_o = &a_orig[fi * p_orig..(fi + 1) * p_orig];
        let row_n = &a_norm[fi * p_eff..(fi + 1) * p_eff];
        let bo = b_orig[fi];
        let bn = b_norm[fi];
        if !bo.is_finite() || !bn.is_finite() {
            return Err(SolveStatus::NumericalError {
                reason: format!(
                    "exported original-coordinate facet {fi} is non-finite (shift_ratio={max_shift_ratio:.3e})"
                ),
            });
        }
        for (fj, &oj) in prob.free_param_indices.iter().enumerate() {
            a_rt_buf[fj] = row_o[oj] * prob.theta_scale[oj];
        }
        let nrm_rt = crate::kkt_precomp::overflow_safe_l2(a_rt_buf);
        let nrm_n = crate::kkt_precomp::overflow_safe_l2(row_n);
        if !(nrm_rt > 0.0 && nrm_rt.is_finite() && nrm_n > 0.0 && nrm_n.is_finite()) {
            return Err(SolveStatus::NumericalError {
                reason: format!(
                    "exported original-coordinate facet {fi} degenerated under shift_ratio={max_shift_ratio:.3e}"
                ),
            });
        }
        let (mut s_hi, mut s_lo) = (bo, 0.0f64);
        for j in 0..p_orig {
            let aij = row_o[j];
            if aij != 0.0 {
                let (p_hi, p_lo) = two_prod(-aij, prob.theta_center[j]);
                let (sn, q) = two_sum(s_hi, p_hi);
                s_hi = sn;
                s_lo += q + p_lo;
            }
        }
        let b_rt_unit = (s_hi + s_lo) / nrm_rt;
        let bn_unit = bn / nrm_n;
        let delta = (b_rt_unit - bn_unit).abs();
        if !delta.is_finite() || delta > shift_tol {
            return Err(SolveStatus::NumericalError {
                reason: format!(
                    "exported f64 H-rep facet {fi} suffers catastrophic shift quantization (|b_rt - b_norm|={delta:.3e} > tol={shift_tol:.3e}, shift_ratio={max_shift_ratio:.3e})"
                ),
            });
        }
    }
    Ok(())
}

#[inline]
fn unnormalize_facets_to_orig(
    prob: &NormalizedProblem<'_>,
    a_norm_slice: &[f64],
    b_norm_slice: &[f64],
    n_facets: usize,
    a_orig: &mut Vec<f64>,
    b_orig: &mut Vec<f64>,
) {
    if !prob.is_zero_theta_center {
        unnormalize_facets_to_orig_non_centered(
            prob,
            a_norm_slice,
            b_norm_slice,
            n_facets,
            a_orig,
            b_orig,
        );
        return;
    }
    let p_orig = prob.p_orig;
    let p_eff = prob.p_eff;
    b_orig.clear();
    b_orig.reserve(n_facets);

    if prob.is_uniform_theta_scale {
        let scale = prob.uniform_theta_scale;
        if p_eff == p_orig {
            a_orig.clear();
            a_orig.extend_from_slice(&a_norm_slice[..n_facets * p_eff]);
            for &bn in &b_norm_slice[..n_facets] {
                b_orig.push(bn * scale);
            }
        } else {
            a_orig.resize(n_facets * p_orig, 0.0);
            a_orig.fill(0.0);
            for fi in 0..n_facets {
                let f_norm = &a_norm_slice[fi * p_eff..(fi + 1) * p_eff];
                let row_o = &mut a_orig[fi * p_orig..(fi + 1) * p_orig];
                for (fj, &orig_j) in prob.free_param_indices.iter().enumerate() {
                    row_o[orig_j] = f_norm[fj];
                }
                b_orig.push(b_norm_slice[fi] * scale);
            }
        }
        return;
    }

    if p_eff == p_orig {
        a_orig.resize(n_facets * p_orig, 0.0);
        let mut inv_stack = [0.0f64; 32];
        let mut inv_heap = Vec::new();
        let mut all_inv_finite = true;
        let inv_scale: &[f64] = if p_orig <= 32 {
            for j in 0..p_orig {
                let inv = 1.0 / prob.theta_scale[j];
                all_inv_finite &= inv.is_finite();
                inv_stack[j] = inv;
            }
            &inv_stack[..p_orig]
        } else {
            inv_heap.reserve(p_orig);
            for j in 0..p_orig {
                let inv = 1.0 / prob.theta_scale[j];
                all_inv_finite &= inv.is_finite();
                inv_heap.push(inv);
            }
            &inv_heap[..]
        };
        for fi in 0..n_facets {
            let f_norm = &a_norm_slice[fi * p_orig..(fi + 1) * p_orig];
            let row_o = &mut a_orig[fi * p_orig..(fi + 1) * p_orig];
            let (mut rhs_o, mut nrm2_o) = (b_norm_slice[fi], 0.0f64);
            if all_inv_finite {
                for j in 0..p_orig {
                    let coeff = f_norm[j] * inv_scale[j];
                    row_o[j] = coeff;
                    nrm2_o = fmadd(coeff, coeff, nrm2_o);
                }
            } else {
                for j in 0..p_orig {
                    let coeff = f_norm[j] / prob.theta_scale[j];
                    row_o[j] = coeff;
                    nrm2_o = fmadd(coeff, coeff, nrm2_o);
                }
            }
            let nrm_o = nrm2_o.sqrt();
            if nrm_o > 0.0 && nrm_o.is_finite() {
                let inv = 1.0 / nrm_o;
                for v in row_o.iter_mut() {
                    *v *= inv;
                }
                rhs_o *= inv;
            }
            b_orig.push(rhs_o);
        }
        return;
    }

    a_orig.resize(n_facets * p_orig, 0.0);
    a_orig.fill(0.0);
    let mut inv_stack = [0.0f64; 32];
    let mut inv_heap = Vec::new();
    let mut all_inv_finite = true;
    let inv_scale: &[f64] = if p_eff <= 32 {
        for (fj, &orig_j) in prob.free_param_indices.iter().enumerate() {
            let inv = 1.0 / prob.theta_scale[orig_j];
            all_inv_finite &= inv.is_finite();
            inv_stack[fj] = inv;
        }
        &inv_stack[..p_eff]
    } else {
        inv_heap.reserve(p_eff);
        for &orig_j in &prob.free_param_indices {
            let inv = 1.0 / prob.theta_scale[orig_j];
            all_inv_finite &= inv.is_finite();
            inv_heap.push(inv);
        }
        &inv_heap[..]
    };
    for fi in 0..n_facets {
        let f_norm = &a_norm_slice[fi * p_eff..(fi + 1) * p_eff];
        let row_o = &mut a_orig[fi * p_orig..(fi + 1) * p_orig];
        let mut nrm2_o = 0.0f64;
        for (fj, &orig_j) in prob.free_param_indices.iter().enumerate() {
            let coeff = if all_inv_finite {
                f_norm[fj] * inv_scale[fj]
            } else {
                f_norm[fj] / prob.theta_scale[orig_j]
            };
            row_o[orig_j] = coeff;
            nrm2_o = fmadd(coeff, coeff, nrm2_o);
        }
        let nrm_o = nrm2_o.sqrt();
        let inv = if nrm_o > 0.0 && nrm_o.is_finite() {
            1.0 / nrm_o
        } else {
            1.0
        };
        if inv != 1.0 {
            for v in row_o.iter_mut() {
                *v *= inv;
            }
        }
        b_orig.push(b_norm_slice[fi] * inv);
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn fill_prepared_region_in_place(
    prep: &mut PreparedRegion,
    prob: &NormalizedProblem<'_>,
    compute_primal_laws: bool,
    active_ineq: &[usize],
    perm_m: Option<&[usize]>,
    a_norm_slice: &[f64],
    b_norm_slice: &[f64],
    center: &[f64],
    radius: f64,
    f_z_red: &[f64],
    g_z_red: &[f64],
    flags: RegionFlags,
) {
    let p_orig = prob.p_orig;
    let p_eff = prob.p_eff;
    let n_orig = prob.n_orig;
    let n_facets = b_norm_slice.len();

    fill_sorted_active_orig_u32(
        &mut prep.active_orig_u32,
        active_ineq,
        &prob.ineq_orig_indices,
        perm_m,
    );

    prep.n_facets = n_facets;
    prep.a_norm.clear();
    prep.a_norm
        .extend_from_slice(&a_norm_slice[..n_facets * p_eff]);
    prep.b_norm.clear();
    prep.b_norm.extend_from_slice(b_norm_slice);

    unnormalize_facets_to_orig(
        prob,
        a_norm_slice,
        b_norm_slice,
        n_facets,
        &mut prep.a_orig,
        &mut prep.b_orig,
    );

    prep.center_norm.clear();
    prep.center_norm.extend_from_slice(center);
    prep.center_orig.resize(p_orig, 0.0);
    prob.theta_norm_to_orig(center, &mut prep.center_orig);
    prep.radius = radius;
    prep.flags = flags;

    if compute_primal_laws {
        let f_o = prep.f_z.get_or_insert_with(Vec::new);
        let g_o = prep.g_z.get_or_insert_with(Vec::new);
        f_o.resize(n_orig * p_orig, 0.0);
        g_o.resize(n_orig, 0.0);
        prob.law_red_to_orig(f_z_red, g_z_red, f_o, g_o);
    } else {
        prep.f_z = None;
        prep.g_z = None;
    }
}

/// Zero-allocation orbit iterator producing each symmetry-transformed region in reusable scratch
/// buffers (`orbit_scratch`) and passing borrowed slices to `on_member`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn for_each_prepared_orbit_member(
    prob: &NormalizedProblem<'_>,
    sym: Option<&SymmetryGroup>,
    compute_primal_laws: bool,
    sys: &KktSystem,
    center: &[f64],
    radius: f64,
    r_lower_64: f64,
    is_radius_lower_bound: bool,
    r_cut: f64,
    facets: &FacetBatch,
    deadline: Option<Instant>,
    track_ws_mem: bool,
    kkt_ws: &mut KktWorkspace,
    idx_buf: &mut Vec<usize>,
    orbit: &mut OrbitScratch,
    mut on_member: impl FnMut(OrbitMemberPayload<'_>) -> Result<(), SolveStatus>,
) -> Result<(), SolveStatus> {
    let mut base_flags = RegionFlags::empty();
    if sys.used_qr_protection {
        base_flags.insert(RegionFlags::USED_QR_PROTECTION);
    }
    if sys.is_degen_dual {
        base_flags.insert(RegionFlags::IS_DEGENERATE_DUAL);
    }
    if sys.is_degen_primal {
        base_flags.insert(RegionFlags::IS_DEGENERATE_PRIMAL);
    }
    if is_radius_lower_bound {
        base_flags.insert(RegionFlags::IS_RADIUS_LOWER_BOUND);
    }

    let p_eff = prob.p_eff;
    let n_red = prob.n_red;
    let n_facets = facets.len();
    let b_norm_slice = &facets.rhs[..n_facets];
    if let Some(sym) = sym {
        orbit.norm_rot.resize(n_facets * p_eff, 0.0);
        if compute_primal_laws {
            orbit.f_z_rot.resize(n_red * p_eff, 0.0);
            orbit.g_z_rot.resize(n_red, 0.0);
        }
        let cond_h_eff = if prob.cond_h.is_finite() {
            prob.cond_h.max(1.0)
        } else {
            f64::INFINITY
        };
        let mut orbit_err: Option<SolveStatus> = None;

        sym.for_each_orbit_member(&sys.key, |g, img_key| {
            if orbit_err.is_some() {
                return;
            }
            for fi in 0..n_facets {
                g.apply_theta(
                    facets.normal(fi),
                    &mut orbit.norm_rot[fi * p_eff..(fi + 1) * p_eff],
                );
            }
            let mut center_rot = CenterVec::zeros(p_eff);
            g.apply_theta(center, &mut center_rot);
            let mut img_rad = radius;
            let mut img_rl = r_lower_64;
            let mut img_lb = is_radius_lower_bound;

            let mut img_flags = base_flags;
            let mut img_ambig_kept = sys.ambiguous_radius_kept;
            if compute_primal_laws {
                let mut rebuilt_exact = false;
                let need_orbit_repolish = !g.max_rel_err.is_finite()
                    || (g.max_rel_err > 0.0
                        && (!(g.max_rel_err * cond_h_eff <= 2e-11)
                            || sys.used_qr_protection
                            || sys.used_eft_ir
                            || prob.raw.n_eq > 0));
                if need_orbit_repolish {
                    img_key.write_usize_indices(idx_buf);
                    kkt_ws.tier1.active_idx.clear();
                    kkt_ws.tier1.active_idx.extend_from_slice(idx_buf);
                    if let Some(mut img_sys) =
                        build_tier2_system_only_ws(prob, &img_key, sys.used_nullspace, kkt_ws)
                    {
                        match polish_region_for_export(
                            prob,
                            &mut img_sys,
                            &mut center_rot,
                            &mut img_rad,
                            &mut img_rl,
                            &mut img_lb,
                            r_cut,
                            kkt_ws,
                        ) {
                            Ok(PolishExportOutcome::KeepRegion(_)) => {
                                if img_sys.used_qr_protection {
                                    img_flags.insert(RegionFlags::USED_QR_PROTECTION);
                                }
                                img_ambig_kept |= img_sys.ambiguous_radius_kept;
                                orbit.f_z_rot.copy_from_slice(&img_sys.f_z_red);
                                orbit.g_z_rot.copy_from_slice(&img_sys.g_z_red);
                                rebuilt_exact = true;
                            }
                            Ok(PolishExportOutcome::DemoteThin | PolishExportOutcome::Prune) => {
                                return;
                            }
                            Err(reason) => {
                                orbit_err =
                                    Some(if deadline.is_some_and(|dl| Instant::now() >= dl) {
                                        SolveStatus::TimeLimitReached
                                    } else {
                                        SolveStatus::NumericalError { reason }
                                    });
                                return;
                            }
                        }
                    }
                }
                if !rebuilt_exact {
                    g.apply_red_law(
                        &sys.f_z_red,
                        &sys.g_z_red,
                        &mut orbit.f_z_rot,
                        &mut orbit.g_z_rot,
                    );
                }
            }

            let ws_mem_bytes = if track_ws_mem {
                kkt_ws.memory_bytes().saturating_add(orbit.memory_bytes())
            } else {
                0
            };
            let payload = OrbitMemberPayload {
                perm_m: Some(&g.perm_m),
                a_norm: &orbit.norm_rot[..n_facets * p_eff],
                b_norm: b_norm_slice,
                center: &center_rot,
                radius: img_rad,
                f_z_red: &orbit.f_z_rot,
                g_z_red: &orbit.g_z_rot,
                flags: img_flags,
                ambiguous_radius_kept: img_ambig_kept,
                ws_mem_bytes,
            };
            if let Err(st) = on_member(payload) {
                orbit_err = Some(st);
            }
        });
        if let Some(err) = orbit_err {
            return Err(err);
        }
        return Ok(());
    }

    let ws_mem_bytes = if track_ws_mem {
        kkt_ws.memory_bytes().saturating_add(orbit.memory_bytes())
    } else {
        0
    };
    on_member(OrbitMemberPayload {
        perm_m: None,
        a_norm: &facets.normals[..n_facets * p_eff],
        b_norm: b_norm_slice,
        center,
        radius,
        f_z_red: &sys.f_z_red,
        g_z_red: &sys.g_z_red,
        flags: base_flags,
        ambiguous_radius_kept: sys.ambiguous_radius_kept,
        ws_mem_bytes,
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn prepare_orbit_regions(
    prob: &NormalizedProblem<'_>,
    sym: Option<&SymmetryGroup>,
    compute_primal_laws: bool,
    sys: &KktSystem,
    center: &[f64],
    radius: f64,
    r_lower_64: f64,
    is_radius_lower_bound: bool,
    r_cut: f64,
    facets: &FacetBatch,
    deadline: Option<Instant>,
    kkt_ws: &mut KktWorkspace,
    idx_buf: &mut Vec<usize>,
) -> Result<Vec<PreparedRegion>, SolveStatus> {
    let mut out = Vec::with_capacity(sym.map_or(1, SymmetryGroup::order));
    let mut orbit = OrbitScratch::default();
    for_each_prepared_orbit_member(
        prob,
        sym,
        compute_primal_laws,
        sys,
        center,
        radius,
        r_lower_64,
        is_radius_lower_bound,
        r_cut,
        facets,
        deadline,
        false,
        kkt_ws,
        idx_buf,
        &mut orbit,
        |member| {
            let mut prep = PreparedRegion::default();
            fill_prepared_region_in_place(
                &mut prep,
                prob,
                compute_primal_laws,
                &sys.active_ineq,
                member.perm_m,
                member.a_norm,
                member.b_norm,
                member.center,
                member.radius,
                member.f_z_red,
                member.g_z_red,
                member.flags,
            );
            if !prob.is_zero_theta_center {
                audit_exported_hrep_quantization(
                    prob,
                    &prep.a_norm,
                    &prep.b_norm,
                    &prep.a_orig,
                    &prep.b_orig,
                    member.radius,
                    r_cut,
                )?;
            }
            prep.ambiguous_radius_kept = member.ambiguous_radius_kept;
            out.push(prep);
            Ok(())
        },
    )?;
    Ok(out)
}

/// Cold-path domain-connectivity recovery when a cell previously admitted as `CellState::Region`
/// is pruned during export polishing (`PolishExportOutcome::Prune`): accounts the event, probes
/// any 1-bit flip implicated by `last_const_infeas_kind`, and re-solves at `center` via the online
/// QP solver so a degenerate twin or adjacent optimal active set is never silently dropped.
#[cold]
#[inline(never)]
fn rescue_pruned_export_cell<'a, 'raw: 'a, B: GraphBackend<'a, 'raw>>(
    backend: &mut B,
    cur_key: &ActiveSetKey,
    center: &[f64],
) -> Result<(), SolveStatus> {
    let params = backend.params();
    let infeas_kind = {
        let sc = backend.scratch();
        sc.diag.n_thin_traversed += 1;
        sc.kkt_ws.tier2.last_const_infeas_kind
    };
    if let Some(rk) = infeas_kind {
        match rk {
            RowKind::Dual(d_u32) => {
                let d = d_u32 as usize;
                if d < params.prob.m_ineq && cur_key.contains(d) {
                    let _ = classify_candidate_with_cover(
                        backend,
                        cur_key.with_removed(d),
                        None,
                        None,
                        None,
                    )?;
                }
            }
            RowKind::Inactive(j_u32) => {
                let j = j_u32 as usize;
                if j < params.prob.m_ineq && !cur_key.contains(j) {
                    let _ = classify_candidate_with_cover(
                        backend,
                        cur_key.with_inserted(j),
                        None,
                        None,
                        None,
                    )?;
                }
            }
            RowKind::DomainPoly(_) | RowKind::DomainBox(_, _) => {}
        }
    }
    let p = params.prob.p_eff;
    if p > 0 && center.len() == p && center.iter().all(|v| v.is_finite()) {
        let online = params.online.get()?;
        let sol = {
            let sc = backend.scratch();
            let rws = &mut sc.kkt_ws.rescue;
            rws.theta_norm_buf.resize(p, 0.0);
            for j in 0..p {
                rws.theta_norm_buf[j] = center[j].clamp(-1.0, 1.0);
            }
            rws.theta_orig_buf.resize(params.prob.p_orig, 0.0);
            params
                .prob
                .theta_norm_to_orig(&rws.theta_norm_buf, &mut rws.theta_orig_buf);
            sc.online_ws.set_deadline(params.deadline);
            online.solve_at_warm(&rws.theta_orig_buf, None, sc.online_ws)
        };
        if sol.status == OnlineStatus::Optimal {
            let alt_key = key_from_orig_active_map(
                backend.orig_to_ineq(),
                params.prob.m_ineq,
                &sol.active_set,
            );
            if &alt_key != cur_key {
                let _ = classify_candidate_with_cover(backend, alt_key, None, None, None)?;
            }
        } else if sol.status == OnlineStatus::NumericalError
            && params.deadline.is_some_and(|dl| Instant::now() >= dl)
        {
            return Err(SolveStatus::TimeLimitReached);
        }
    }
    Ok(())
}

/// Process a single popped `StackEntry`:
/// 1) Pop-cache reuse or KKT rebuild, 2) Chebyshev ball centering & `polish_region_for_export`
///    before `minrep`, 3) zero-alloc `FacetBatch` `minrep`, 4) orbit export, 5) neighbor expansion.
pub(crate) fn process_popped_entry<'a, 'raw: 'a, B: GraphBackend<'a, 'raw>>(
    backend: &mut B,
    mut entry: StackEntry,
) -> Result<(), SolveStatus> {
    {
        let sc = backend.scratch();
        sc.minrep_ws.entry_facet_hints.clear();
        if let Some(ref mut w) = entry.warm {
            if let Some(fh) = w.first_hint.take() {
                sc.minrep_ws
                    .entry_facet_hints
                    .push(sc.kkt_ws.unbox_hint(fh));
            }
        }
    }

    let mut cur_state = if entry.is_thin() {
        CellState::Thin
    } else {
        CellState::Region
    };
    #[cfg(debug_assertions)]
    {
        let key_hash = crate::visited::hash_active_set_key(&entry.key);
        let vis_state = backend
            .visited_get_raw(&entry.key, key_hash)
            .map_or(CellState::Unvisited, VisitedEntry::state);
        debug_assert_eq!(vis_state, cur_state);
    }

    let params = backend.params();
    if !params.is_psd_or_lp {
        backend.scratch().kkt_ws.sync_from_shared_clauses();
    }
    let t_exp = backend.scratch().prof.start();
    let (inline_sys, inline_dual, warm_ball) = if let Some(mut w) = entry.warm.take() {
        let sc = backend.scratch();
        let w_mut = w.as_mut();
        let isys = w_mut.cached_sys.take().map(|b| sc.kkt_ws.unbox_sys(b));
        let idual = w_mut.cached_dual.take();
        let ball = (
            w_mut.center.to_center_vec(),
            w_mut.radius,
            w_mut.r_lower_64(),
        );
        drop(w);
        (isys, idual, Some(ball))
    } else {
        (None, None, None)
    };
    let rebuilt = if params.is_psd_or_lp {
        let sc = backend.scratch();
        if let Some(dual) = inline_dual {
            sc.kkt_ws.recycle_dual(dual);
        }
        inline_sys
    } else {
        let sc = backend.scratch();
        rebuild_kkt_for_expand_with_cached(
            params.prob,
            &entry.key,
            entry.used_mgs_qr(),
            entry.used_tier2(),
            entry.used_nullspace(),
            entry.used_eft_ir(),
            cur_state == CellState::Region,
            params.r_cut,
            inline_sys,
            inline_dual,
            sc.kkt_ws,
        )
    };

    let mut force_recheb = false;
    let (mut sys, mut center, mut radius, mut r_lower_64, mut is_rad_lb, max_kkt_res) =
        if let Some(mut sys) = rebuilt {
            sys.ambiguous_radius_kept |= entry.is_ambiguous_radius_kept();
            if let Some((c, r, r_lo)) = warm_ball {
                (
                    sys,
                    c,
                    r,
                    r_lo,
                    entry.is_radius_lower_bound(),
                    entry.max_kkt_residual(),
                )
            } else {
                force_recheb = true;
                (
                    sys,
                    CenterVec::zeros(params.prob.p_eff),
                    0.0,
                    0.0,
                    true,
                    entry.max_kkt_residual(),
                )
            }
        } else {
            let eval_res = {
                let sc = backend.scratch();
                if params.is_psd_or_lp {
                    CandidateEval::Full(evaluate_psd_active_set(
                        params.prob,
                        &entry.key,
                        params.r_cut,
                        sc.kkt_ws,
                        sc.prof,
                    ))
                } else {
                    evaluate_candidate(
                        params.prob,
                        &entry.key,
                        params.r_cut,
                        None,
                        sc.kkt_ws,
                        sc.prof,
                    )
                }
            };
            match eval_res {
                CandidateEval::Full(KktEvalResult::Evaluated {
                    sys,
                    cheb,
                    max_kkt_residual,
                }) => (
                    sys,
                    cheb.center,
                    cheb.radius,
                    cheb.r_lower_64,
                    cheb.r_lower_64 < params.r_cut
                        || !cheb.r_upper_64.is_finite()
                        || (cheb.r_upper_64 - cheb.radius) > 5e-7 * (1.0 + cheb.radius.abs()),
                    max_kkt_residual,
                ),
                CandidateEval::StructuralLicq
                | CandidateEval::Full(KktEvalResult::StructuralLicq)
                | CandidateEval::Fast { .. } => {
                    let sc = backend.scratch();
                    sc.prof.stop(PhaseBucket::ExpKkt, t_exp);
                    sc.minrep_ws.entry_facet_hints.clear();
                    return Ok(());
                }
                CandidateEval::Full(KktEvalResult::NumericalError(reason)) => {
                    let sc = backend.scratch();
                    sc.prof.stop(PhaseBucket::ExpKkt, t_exp);
                    sc.minrep_ws.entry_facet_hints.clear();
                    if params.deadline.is_some_and(|dl| Instant::now() >= dl) {
                        return Err(SolveStatus::TimeLimitReached);
                    }
                    return Err(SolveStatus::NumericalError { reason });
                }
            }
        };
    // Center lower-bound witness balls whenever nominal slack is near `r_cut` or `< 2e-7`
    // so neither Tier-2 QR polish (`sl - err < r_cut`) nor scalar `minrep_f64` is triggered by an off-center witness.
    let all_unit = sys_rows_are_unit(params.prob);
    let mut known_slack_err = None::<(f64, f64)>;
    let mut need_recheb = false;
    if sys.p_eff > 0 && sys.q_rows > 0 {
        if force_recheb {
            need_recheb = true;
            backend.scratch().minrep_ws.raw_slacks_64.clear();
        } else {
            let (s_min, max_err) = min_slack_and_max_err_on_sys_into(
                all_unit,
                &sys,
                &center,
                &mut backend.scratch().minrep_ws.raw_slacks_64,
            );
            let keep_case_a_ball = sys.used_qr_protection
                && sys.used_eft_ir
                && s_min.is_finite()
                && s_min >= params.r_cut;
            need_recheb = if keep_case_a_ball {
                false
            } else if is_rad_lb {
                !s_min.is_finite() || s_min < params.r_cut * 2.0
            } else {
                !s_min.is_finite()
                    || (cur_state == CellState::Region && s_min < params.r_cut)
                    || (radius - s_min).abs() > 5e-7 * (1.0 + s_min.abs())
            };
            if !need_recheb {
                if s_min < radius {
                    if s_min < radius - 1e-8 * (1.0 + s_min.abs()) {
                        is_rad_lb = true;
                    }
                    radius = s_min;
                    r_lower_64 = r_lower_64.min(s_min);
                }
                known_slack_err = Some((s_min, max_err));
            }
        }
    } else {
        backend.scratch().minrep_ws.raw_slacks_64.clear();
    }
    {
        let sc = backend.scratch();
        sc.prof.stop(PhaseBucket::ExpKkt, t_exp);
        if max_kkt_res > sc.diag.max_kkt_residual {
            sc.diag.max_kkt_residual = max_kkt_res;
        }
    }
    if need_recheb {
        backend.scratch().minrep_ws.raw_slacks_64.clear();
        let cheb = {
            let sc = backend.scratch();
            let t_lp = sc.prof.start();
            let c = solve_cheb_lp_sys_warm(
                sc.kkt_ws,
                &mut sys,
                params.prob.n_red > 0
                    && (params.prob.k_th_norm == 0 || params.prob.a_th_norm_is_unit),
                params.r_cut,
            );
            sc.prof.stop(PhaseBucket::ChkLp, t_lp);
            c
        };
        match cheb.status {
            ChebStatus::NumericalError | ChebStatus::AmbiguousConstantRow { .. } => {
                let sc = backend.scratch();
                sc.minrep_ws.entry_facet_hints.clear();
                sc.kkt_ws.recycle_sys(sys);
                if params.deadline.is_some_and(|dl| Instant::now() >= dl) {
                    return Err(SolveStatus::TimeLimitReached);
                }
                return Err(SolveStatus::NumericalError {
                    reason: format!("re-centering Chebyshev LP failed ({:?})", cheb.status),
                });
            }
            ChebStatus::Infeasible => {
                let sc = backend.scratch();
                sc.minrep_ws.entry_facet_hints.clear();
                sc.kkt_ws.recycle_sys(sys);
                if cur_state == CellState::Region
                    && center.len() == params.prob.p_eff
                    && center.iter().all(|v| v.is_finite())
                {
                    return rescue_pruned_export_cell(backend, &entry.key, &center);
                }
                return Ok(());
            }
            ChebStatus::Optimal if cheb.r_upper_64 <= 0.0 => {
                let sc = backend.scratch();
                sc.minrep_ws.entry_facet_hints.clear();
                sc.kkt_ws.recycle_sys(sys);
                if cur_state == CellState::Region
                    && center.len() == params.prob.p_eff
                    && center.iter().all(|v| v.is_finite())
                {
                    return rescue_pruned_export_cell(backend, &entry.key, &center);
                }
                return Ok(());
            }
            ChebStatus::Optimal => {}
        }
        let new_st = classify_cheb_result(&cheb, params.r_cut);
        if !new_st.is_expandable() {
            let sc = backend.scratch();
            sc.minrep_ws.entry_facet_hints.clear();
            sc.kkt_ws.recycle_sys(sys);
            if cur_state == CellState::Region
                && center.len() == params.prob.p_eff
                && center.iter().all(|v| v.is_finite())
            {
                return rescue_pruned_export_cell(backend, &entry.key, &center);
            }
            return Ok(());
        }
        if cur_state == CellState::Region && new_st != CellState::Region {
            cur_state = new_st;
        }
        center = cheb.center;
        radius = cheb.radius;
        r_lower_64 = cheb.r_lower_64;
        is_rad_lb = cheb.r_lower_64 < params.r_cut
            || !cheb.r_upper_64.is_finite()
            || (cheb.r_upper_64 - cheb.radius) > 5e-7 * (1.0 + cheb.radius.abs());
        let t_sl = backend.scratch().prof.start();
        known_slack_err = Some(min_slack_and_max_err_on_sys(all_unit, &sys, &center));
        backend.scratch().prof.stop(PhaseBucket::ExpKkt, t_sl);
    }

    let defer_pre_minrep_polish = cur_state == CellState::Region
        && !params.is_psd_or_lp
        && params.prob.n_red > 0
        && params.prob.l_h.is_some()
        && params.prob.raw.n_eq == params.prob.rank_eq
        && !(params.prob.cond_h > 1e9 && params.prob.cond_h.is_finite())
        && (!backend.scratch().kkt_ws.strict_radius_cut || r_lower_64 >= params.r_cut)
        && !sys.used_qr_protection
        && !sys.used_eft_ir
        && !sys.used_nullspace
        && !sys.is_degen_dual
        && !sys.is_degen_primal
        && !sys.is_mgs_qr()
        && sys.tier1_gram_amp.is_finite()
        && sys.tier1_gram_amp <= 1e-6
        && sys.tier1_inv_r_fro.is_finite()
        && sys.tier1_inv_r_fro <= 1e3
        && all_unit
        && radius.is_finite()
        && r_lower_64.is_finite()
        && radius >= params.r_cut
        && known_slack_err.is_some_and(|(s_min, max_err)| {
            s_min.is_finite()
                && max_err.is_finite()
                && s_min >= radius.max(r_lower_64)
                && s_min - max_err >= params.r_cut
                && max_err <= 1e-4
        })
        && {
            let pre = &*backend.scratch().kkt_ws.pre;
            let k_act = sys.active_ineq.len();
            let whiten_ok = pre.h_diag_safe
                || (!pre.h_red_is_diag
                    && pre.whiten_err.valid
                    && pre.whiten_err.eps_h < 0.05
                    && (k_act == 0
                        || (k_act as f64).sqrt()
                            * pre.whiten_err.eps_au_max
                            * sys.tier1_inv_r_fro
                            < 0.04));
            let eq_ok = params.prob.raw.n_eq == 0
                || pre.eq.as_ref().is_some_and(|eq| {
                    eq.valid
                        && eq.eq_qr_rcond >= 1e-10
                        && eq.eq_pinv_fro.is_finite()
                        && eq.r_eq_inv_op_ub.is_finite()
                        && eq.z_subspace_amp.is_finite()
                        && eq.z_orth_err < 0.5
                });
            whiten_ok && eq_ok
        };

    let mut polished_pre_minrep = false;
    let mut ran_pre_minrep_polish = false;
    let mut clipped_polish_err: Option<String> = None;
    if cur_state == CellState::Region && !defer_pre_minrep_polish {
        ran_pre_minrep_polish = true;
        let is_clipped_leaf = backend.is_clipped_leaf();
        let sc = backend.scratch();
        sc.minrep_ws.raw_slacks_64.clear();
        let t_law = sc.prof.start();
        let pol = if params.is_psd_or_lp {
            certify_psd_region_for_export(
                params.prob,
                &mut sys,
                &mut center,
                &mut radius,
                &mut r_lower_64,
                &mut is_rad_lb,
                params.r_cut,
                sc.kkt_ws,
            )
        } else {
            polish_region_for_export_with_slack(
                params.prob,
                &mut sys,
                &mut center,
                &mut radius,
                &mut r_lower_64,
                &mut is_rad_lb,
                params.r_cut,
                known_slack_err,
                sc.kkt_ws,
            )
        };
        sc.prof.stop(PhaseBucket::ExpLaw, t_law);
        match pol {
            Ok(PolishExportOutcome::KeepRegion(res_v)) => {
                if res_v > sc.diag.max_kkt_residual {
                    sc.diag.max_kkt_residual = res_v;
                }
                polished_pre_minrep = true;
            }
            Ok(PolishExportOutcome::DemoteThin) => cur_state = CellState::Thin,
            Ok(PolishExportOutcome::Prune) => {
                sc.minrep_ws.entry_facet_hints.clear();
                sc.kkt_ws.recycle_sys(sys);
                return rescue_pruned_export_cell(backend, &entry.key, &center);
            }
            Err(reason) => {
                if params.deadline.is_some_and(|dl| Instant::now() >= dl) {
                    sc.minrep_ws.entry_facet_hints.clear();
                    sc.kkt_ws.recycle_sys(sys);
                    return Err(SolveStatus::TimeLimitReached);
                }
                let can_defer = !params.is_psd_or_lp
                    && is_clipped_leaf
                    && center.len() == params.prob.p_eff
                    && center.iter().all(|v| v.is_finite())
                    && sys.a_rows[..sys.q_rows * sys.p_eff]
                        .iter()
                        .all(|v| v.is_finite())
                    && sys.b_rhs[..sys.q_rows].iter().all(|v| v.is_finite());
                if can_defer {
                    clipped_polish_err = Some(reason);
                } else {
                    sc.minrep_ws.entry_facet_hints.clear();
                    sc.kkt_ws.recycle_sys(sys);
                    return Err(SolveStatus::NumericalError { reason });
                }
            }
        }
    }

    let mut r_c = r_lower_64.max(radius).max(1e-13);
    let force_f64 = false;
    let (improved_center, any_pre_red) = {
        let sc = backend.scratch();
        let t_mr = sc.prof.start();
        if sys.is_degen_primal || sys.is_degen_dual || params.is_psd_or_lp {
            for eh in &mut sc.minrep_ws.entry_facet_hints {
                eh.exact_1bit_flip = false;
            }
        }
        let use_unit_prop = !params.is_psd_or_lp
            && params.prob.n_red > 0
            && !sys.used_qr_protection
            && !sys.used_eft_ir
            && !sys.is_degen_dual
            && !sys.is_degen_primal
            && sys.row_raw_grad_norm.len() == sys.q_rows
            && sc.kkt_ws.cache.clause_cache.is_unit_prop_enabled()
            && sc.kkt_ws.cache.clause_cache.len() > 0;
        let mut any_pre_red = false;
        if use_unit_prop {
            let t_scr = mr_prof_start();
            let m_ineq = params.prob.m_ineq;
            if sc.kkt_ws.tier1.mu_s_lo_buf.len() < m_ineq {
                sc.kkt_ws.tier1.mu_s_lo_buf.resize(m_ineq, 0.0);
                sc.kkt_ws.tier1.lam_s_lo_buf.resize(m_ineq, 0.0);
            }
            if sc.kkt_ws.cache.clause_cache.screen_implied_redundant(
                &sys.key,
                &mut sc.kkt_ws.tier1.mu_s_lo_buf[..m_ineq],
                &mut sc.kkt_ws.tier1.lam_s_lo_buf[..m_ineq],
            ) {
                sc.kkt_ws.cache.pre_red_buf.resize(sys.q_rows, false);
                let mut n_pre_red = 0u64;
                for r in 0..sys.q_rows {
                    let s_lo = match sys.row_kinds[r] {
                        RowKind::Inactive(j) if (j as usize) < m_ineq => {
                            sc.kkt_ws.tier1.mu_s_lo_buf[j as usize] as f64
                        }
                        RowKind::Dual(k) if (k as usize) < m_ineq => {
                            sc.kkt_ws.tier1.lam_s_lo_buf[k as usize] as f64
                        }
                        _ => 0.0,
                    };
                    let gn = sys.row_raw_grad_norm[r];
                    let err_r = sys.row_err_norm[r];
                    let is_red = s_lo > 0.0
                        && gn > 1e-14
                        && err_r.is_finite()
                        && s_lo > gn * (1e-5 + 2.0 * err_r.max(0.0) + 1e-7);
                    sc.kkt_ws.cache.pre_red_buf[r] = is_red;
                    if is_red {
                        n_pre_red += 1;
                    }
                }
                if n_pre_red > 0 {
                    any_pre_red = true;
                    sc.prof.add_counter(PruneCounter::FarkasMuKill, n_pre_red);
                }
            }
            mr_prof_stop(MinrepSubBucket::Screen, t_scr);
        }
        let pre_red_opt = if any_pre_red {
            Some(&sc.kkt_ws.cache.pre_red_buf[..sys.q_rows])
        } else {
            None
        };
        sc.minrep_ws.cheb_warm_basis = sys.warm_basis();
        let raw_slacks_buf = std::mem::take(&mut sc.minrep_ws.raw_slacks_64);
        let pre_slacks_opt = if !need_recheb
            && !ran_pre_minrep_polish
            && !polished_pre_minrep
            && all_unit
            && raw_slacks_buf.len() == sys.q_rows
        {
            Some(&raw_slacks_buf[..sys.q_rows])
        } else {
            None
        };
        let ic = compute_minrep_recenter_batch_unit_ws(
            sc.minrep_ws,
            &sys.a_rows,
            &sys.b_rhs,
            &sys.row_kinds,
            sys.q_rows,
            sys.p_eff,
            &center,
            r_c,
            force_f64,
            is_rad_lb,
            params.prob.n_red > 0 && (params.prob.k_th_norm == 0 || params.prob.a_th_norm_is_unit),
            Some(&sys.row_err_norm),
            pre_red_opt,
            pre_slacks_opt,
            params.deadline,
        );
        sc.minrep_ws.raw_slacks_64 = raw_slacks_buf;
        sc.prof.stop(PhaseBucket::ExpMinrep, t_mr);
        (ic, any_pre_red)
    };
    if backend.scratch().minrep_ws.timed_out {
        let sc = backend.scratch();
        sc.minrep_ws.final_vtx.clear();
        sc.minrep_ws.cheb_warm_basis = PackedChebBasis::empty();
        sc.kkt_ws.recycle_sys(sys);
        return Err(SolveStatus::TimeLimitReached);
    }
    let moved_center = if let Some((new_c, new_r)) = improved_center {
        center = CenterVec::from_vec(new_c);
        radius = new_r;
        r_lower_64 = new_r;
        r_c = new_r.max(1e-13);
        is_rad_lb = false;
        true
    } else {
        false
    };
    if cur_state == CellState::Region
        && clipped_polish_err.is_none()
        && (moved_center || !polished_pre_minrep)
    {
        let is_clipped_leaf = backend.is_clipped_leaf();
        let sc = backend.scratch();
        let t_law = sc.prof.start();
        let post_slack_err = if !moved_center {
            known_slack_err
        } else if sys.p_eff == 1
            && all_unit
            && !any_pre_red
            && !sys.used_qr_protection
            && radius.is_finite()
            && radius > 0.0
        {
            if let Some((_, max_err)) = known_slack_err {
                if max_err.is_finite() {
                    r_lower_64 = (radius - max_err).min(radius);
                } else {
                    r_lower_64 = f64::NEG_INFINITY;
                }
            }
            known_slack_err.map(|(_, max_err)| (radius, max_err))
        } else {
            let (s_min2, max_err2) = min_slack_and_max_err_on_sys(all_unit, &sys, &center);
            if s_min2.is_finite() && s_min2 > 0.0 && s_min2 < radius {
                radius = s_min2;
            }
            r_lower_64 = if s_min2.is_finite() && max_err2.is_finite() {
                (s_min2 - max_err2).min(radius)
            } else {
                f64::NEG_INFINITY
            };
            Some((s_min2, max_err2))
        };
        let pre_pol_state = (
            sys.is_mgs_qr(),
            sys.used_qr_protection,
            sys.used_eft_ir,
            sys.q_rows,
            sys.halfspace_gen,
        );
        let post = if params.is_psd_or_lp {
            certify_psd_region_for_export(
                params.prob,
                &mut sys,
                &mut center,
                &mut radius,
                &mut r_lower_64,
                &mut is_rad_lb,
                params.r_cut,
                sc.kkt_ws,
            )
        } else {
            polish_region_for_export_with_slack(
                params.prob,
                &mut sys,
                &mut center,
                &mut radius,
                &mut r_lower_64,
                &mut is_rad_lb,
                params.r_cut,
                post_slack_err,
                sc.kkt_ws,
            )
        };
        sc.prof.stop(PhaseBucket::ExpLaw, t_law);
        let sys_upgraded = (
            sys.is_mgs_qr(),
            sys.used_qr_protection,
            sys.used_eft_ir,
            sys.q_rows,
            sys.halfspace_gen,
        ) != pre_pol_state;
        match post {
            Ok(PolishExportOutcome::KeepRegion(res_v)) => {
                if res_v > sc.diag.max_kkt_residual {
                    sc.diag.max_kkt_residual = res_v;
                }
                r_c = radius.max(r_lower_64).max(1e-13);
            }
            Ok(PolishExportOutcome::DemoteThin) => {
                cur_state = CellState::Thin;
                r_c = radius.max(r_lower_64).max(1e-13);
            }
            Ok(PolishExportOutcome::Prune) => {
                sc.minrep_ws.final_vtx.clear();
                sc.minrep_ws.cheb_warm_basis = PackedChebBasis::empty();
                sc.kkt_ws.recycle_sys(sys);
                return rescue_pruned_export_cell(backend, &entry.key, &center);
            }
            Err(reason) => {
                if params.deadline.is_some_and(|dl| Instant::now() >= dl) {
                    sc.minrep_ws.final_vtx.clear();
                    sc.minrep_ws.cheb_warm_basis = PackedChebBasis::empty();
                    sc.kkt_ws.recycle_sys(sys);
                    return Err(SolveStatus::TimeLimitReached);
                }
                let can_defer = !params.is_psd_or_lp
                    && is_clipped_leaf
                    && center.len() == params.prob.p_eff
                    && center.iter().all(|v| v.is_finite())
                    && sys.a_rows[..sys.q_rows * sys.p_eff]
                        .iter()
                        .all(|v| v.is_finite())
                    && sys.b_rhs[..sys.q_rows].iter().all(|v| v.is_finite());
                if can_defer {
                    clipped_polish_err = Some(reason);
                } else {
                    sc.minrep_ws.final_vtx.clear();
                    sc.minrep_ws.cheb_warm_basis = PackedChebBasis::empty();
                    sc.kkt_ws.recycle_sys(sys);
                    return Err(SolveStatus::NumericalError { reason });
                }
            }
        }
        if sys_upgraded && clipped_polish_err.is_none() {
            let t_mr2 = sc.prof.start();
            sc.minrep_ws.entry_facet_hints.clear();
            sc.minrep_ws.cheb_warm_basis = sys.warm_basis();
            let allow_recenter_after_upgrade = is_rad_lb && cur_state != CellState::Region;
            let re_mr = compute_minrep_recenter_batch_unit_ws(
                sc.minrep_ws,
                &sys.a_rows,
                &sys.b_rhs,
                &sys.row_kinds,
                sys.q_rows,
                sys.p_eff,
                &center,
                r_c,
                force_f64,
                allow_recenter_after_upgrade,
                !params.is_psd_or_lp
                    && params.prob.n_red > 0
                    && (params.prob.k_th_norm == 0 || params.prob.a_th_norm_is_unit),
                Some(&sys.row_err_norm),
                None,
                None,
                params.deadline,
            );
            // Only apply re-minrep recentering for non-Region (e.g. DemoteThin); for an already-
            // polished Region, preserve the certified `(center, radius, r_lower_64, is_rad_lb)`.
            if cur_state != CellState::Region {
                if let Some((new_c, new_r)) = re_mr {
                    center = CenterVec::from_vec(new_c);
                    radius = new_r;
                    r_lower_64 = new_r;
                    r_c = new_r.max(1e-13);
                    is_rad_lb = false;
                }
            }
            sc.prof.stop(PhaseBucket::ExpMinrep, t_mr2);
            if sc.minrep_ws.timed_out {
                sc.minrep_ws.final_vtx.clear();
                sc.minrep_ws.cheb_warm_basis = PackedChebBasis::empty();
                sc.kkt_ws.recycle_sys(sys);
                return Err(SolveStatus::TimeLimitReached);
            }
        }
    }

    let facets_batch = std::mem::take(&mut backend.scratch().minrep_ws.batch);
    let step_res = if cur_state == CellState::Region {
        let emit_res = if let Some(reason) = clipped_polish_err {
            backend.emit_clipped_deferred_region(&sys, &facets_batch, reason)
        } else {
            backend.prepare_and_emit_regions(
                &sys,
                &center,
                radius,
                r_lower_64,
                is_rad_lb,
                &facets_batch,
            )
        };
        emit_res.and_then(|()| {
            let t_nbr = backend.scratch().prof.start();
            let res = expand_neighbors_generic(
                backend,
                &entry.key,
                &sys,
                &center,
                r_c,
                true,
                &facets_batch,
            );
            backend
                .scratch()
                .prof
                .stop(PhaseBucket::ExpNeighbors, t_nbr);
            res
        })
    } else {
        let t_thin = {
            let sc = backend.scratch();
            sc.diag.n_thin_traversed += 1;
            sc.prof.start()
        };
        let res = expand_neighbors_generic(
            backend,
            &entry.key,
            &sys,
            &center,
            r_c,
            false,
            &facets_batch,
        );
        backend.scratch().prof.stop(PhaseBucket::ThinTrav, t_thin);
        res
    };
    let sc = backend.scratch();
    sc.minrep_ws.batch = facets_batch;
    sc.minrep_ws.final_vtx.clear();
    sc.minrep_ws.cheb_warm_basis = PackedChebBasis::empty();
    sc.kkt_ws.warm.clear_parent_basis();
    if sys.used_qr_protection
        || sys.used_eft_ir
        || sys.is_degen_primal
        || sys.is_degen_dual
        || params.is_psd_or_lp
    {
        sc.kkt_ws.stash_cover_sys(params.prob, sys);
    } else {
        sc.kkt_ws.recycle_sys(sys);
    }
    step_res
}

impl<'a, 'raw> ExplorationCtx<'a, 'raw> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        prob: &'a NormalizedProblem<'raw>,
        online: &'a OnlineSolver,
        r_cut: f64,
        compute_primal_laws: bool,
        limits: &'a ResourceLimits,
        start_time: Instant,
        base_overhead_bytes: usize,
        sym: Option<&'a SymmetryGroup>,
    ) -> Self {
        Self::new_with_online_ref(
            prob,
            OnlineRef::Eager(online),
            r_cut,
            compute_primal_laws,
            limits,
            start_time,
            base_overhead_bytes,
            sym,
            &[],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_lazy(
        prob: &'a NormalizedProblem<'raw>,
        online_cell: &'a OnceLock<Result<OnlineSolver, String>>,
        r_cut: f64,
        compute_primal_laws: bool,
        limits: &'a ResourceLimits,
        start_time: Instant,
        base_overhead_bytes: usize,
        sym: Option<&'a SymmetryGroup>,
    ) -> Self {
        Self::new_lazy_with_aliases(
            prob,
            online_cell,
            r_cut,
            compute_primal_laws,
            limits,
            start_time,
            base_overhead_bytes,
            sym,
            &[],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_lazy_with_aliases(
        prob: &'a NormalizedProblem<'raw>,
        online_cell: &'a OnceLock<Result<OnlineSolver, String>>,
        r_cut: f64,
        compute_primal_laws: bool,
        limits: &'a ResourceLimits,
        start_time: Instant,
        base_overhead_bytes: usize,
        sym: Option<&'a SymmetryGroup>,
        dedup_aliases: &[(usize, usize)],
    ) -> Self {
        Self::new_with_online_ref(
            prob,
            OnlineRef::Lazy {
                prob,
                cell: online_cell,
            },
            r_cut,
            compute_primal_laws,
            limits,
            start_time,
            base_overhead_bytes,
            sym,
            dedup_aliases,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn new_with_online_ref(
        prob: &'a NormalizedProblem<'raw>,
        online: OnlineRef<'a, 'raw>,
        r_cut: f64,
        compute_primal_laws: bool,
        limits: &'a ResourceLimits,
        start_time: Instant,
        base_overhead_bytes: usize,
        sym: Option<&'a SymmetryGroup>,
        dedup_aliases: &[(usize, usize)],
    ) -> Self {
        let orig_to_ineq = build_orig_to_ineq(prob, dedup_aliases);
        let is_psd_or_lp = matches!(
            prob.class,
            ProblemClass::PositiveSemidefiniteQp | ProblemClass::LinearProgram
        );
        let deadline = limits.max_time_secs.and_then(|s| {
            Duration::try_from_secs_f64(s.max(0.0))
                .ok()
                .and_then(|d| start_time.checked_add(d))
        });
        let mut online_ws = OnlineWorkspace::default();
        online_ws.set_deadline(deadline);
        let mut minrep_ws = MinrepWorkspace::new();
        minrep_ws.k_box = None;

        let warm_page_tracker = Arc::new(AtomicUsize::new(0));
        let mut kkt_ws = KktWorkspace::new(prob);
        kkt_ws.set_warm_page_cap_for_mem_limit(limits.max_memory_bytes);
        kkt_ws.attach_warm_page_tracker(Some(Arc::clone(&warm_page_tracker)));

        Self {
            prob,
            online,
            online_ws,
            kkt_ws,
            minrep_ws,
            visited: LocalVisited::for_m_ineq(prob.m_ineq),
            fast_q: VecDeque::with_capacity(prob.m_ineq.clamp(4, 64)),
            cold_q: VecDeque::with_capacity(prob.m_ineq.clamp(2, 16)),
            frontier_heap_bytes: 0,
            warm_page_tracker,
            r_cut,
            compute_primal_laws,
            is_psd_or_lp,
            limits,
            start_time,
            deadline,
            diag: SolveDiagnostics::default(),
            prof: PhaseProfiler::new(),
            sym,
            orig_to_ineq,
            base_overhead_bytes,
            idx_buf: Vec::new(),
            export_buf: PreparedRegion::default(),
            orbit_scratch: OrbitScratch::default(),
            k_box_attempted: prob.p_eff < 3,
            pops_done: 0,
            limit_time_tick: 0,
            limit_mem_tick: 0,
            last_mem_used: 0,
        }
    }

    #[inline]
    pub fn frontier_len(&self) -> usize {
        self.fast_q.len() + self.cold_q.len()
    }

    #[inline]
    pub fn frontier_is_empty(&self) -> bool {
        self.fast_q.is_empty() && self.cold_q.is_empty()
    }

    #[inline]
    fn compute_enqueue_budget(&self, used_tier2: bool) -> EnqueueBudget {
        const FRONTIER_SYS_BUDGET_BYTES: usize = 512 * 1024 * 1024;
        const FRONTIER_TIER1_SOFT_BUDGET_BYTES: usize = 256 * 1024 * 1024;

        let q_len = self.fast_q.len() + self.cold_q.len();
        if let Some(lim) = self
            .limits
            .max_memory_bytes
            .filter(|&l| l >= crate::steal_pool::LARGE_MEM_WARM_THRESH_BYTES)
        {
            let hard_budget = FRONTIER_SYS_BUDGET_BYTES.min(lim / 2);
            let soft_budget = FRONTIER_TIER1_SOFT_BUDGET_BYTES.min(hard_budget - hard_budget / 4);
            let entry_budget = if used_tier2 { hard_budget } else { soft_budget };
            let warm_hard = (lim / 4).max(FRONTIER_SYS_BUDGET_BYTES.min(lim / 3));
            let eff_frontier_b = self
                .frontier_heap_bytes
                .max(self.warm_page_tracker.load(Ordering::Relaxed));
            let high_pressure = crate::steal_pool::is_high_mem_pressure(self.last_mem_used, lim);
            let hit_hard = high_pressure
                || eff_frontier_b >= warm_hard
                || eff_frontier_b.saturating_mul(3) >= lim;
            return EnqueueBudget {
                tight_mem_cap: false,
                hit_hard,
                can_inline_sys: !hit_hard && self.frontier_heap_bytes < entry_budget,
                can_inline_dual: !hit_hard && self.frontier_heap_bytes < soft_budget,
                can_inline_hint: q_len < 32_768 && self.frontier_heap_bytes < hard_budget,
            };
        }
        let tight_mem_cap = self
            .limits
            .max_memory_bytes
            .is_some_and(|lim| lim < 256 * 1024);
        let hard_budget = self
            .limits
            .max_memory_bytes
            .map_or(FRONTIER_SYS_BUDGET_BYTES, |lim| {
                FRONTIER_SYS_BUDGET_BYTES.min(lim / 2)
            });
        let soft_budget = FRONTIER_TIER1_SOFT_BUDGET_BYTES.min(hard_budget - hard_budget / 4);
        let hit_hard = if self.limits.max_memory_bytes.is_some() {
            tight_mem_cap || self.frontier_heap_bytes >= hard_budget
        } else {
            self.frontier_heap_bytes >= hard_budget && q_len >= 524_288
        };
        let entry_budget = if used_tier2 { hard_budget } else { soft_budget };
        EnqueueBudget {
            tight_mem_cap,
            hit_hard,
            can_inline_sys: !hit_hard && self.frontier_heap_bytes < entry_budget,
            can_inline_dual: !hit_hard && self.frontier_heap_bytes < soft_budget,
            can_inline_hint: q_len < 32_768,
        }
    }

    #[inline]
    fn push_prepared(&mut self, entry: StackEntry, eb: usize) {
        self.frontier_heap_bytes = self.frontier_heap_bytes.saturating_add(eb);
        debug_assert_eq!(
            entry.is_fast_well_conditioned_flag(),
            entry.is_fast_well_conditioned(self.r_cut)
        );
        if entry.is_fast_well_conditioned_flag() {
            self.fast_q.push_back(entry);
        } else {
            self.cold_q.push_back(entry);
        }
    }

    #[inline]
    pub(crate) fn push_pending_with_hint(
        &mut self,
        pending: PendingEntry,
        first_hint: Option<EntryFacetHint>,
    ) {
        let budget = self.compute_enqueue_budget(pending.used_tier2());
        let (entry, eb) = pending.into_stack_entry(first_hint, budget, &mut self.kkt_ws);
        self.push_prepared(entry, eb);
    }

    #[inline]
    pub fn pop_next(&mut self) -> Option<StackEntry> {
        let entry = self.fast_q.pop_front().or_else(|| self.cold_q.pop_front());
        if let Some(ref e) = entry {
            self.frontier_heap_bytes = self
                .frontier_heap_bytes
                .saturating_sub(e.heap_bytes_cached());
        }
        entry
    }

    #[inline]
    pub fn scratch_memory_bytes(&self) -> usize {
        self.base_overhead_bytes
            .saturating_add(self.kkt_ws.shared_precomp_bytes())
            .saturating_add(self.kkt_ws.memory_bytes())
            .saturating_add(self.minrep_ws.memory_bytes())
            .saturating_add(self.visited.memory_bytes())
            .saturating_add(self.export_buf.estimated_bytes())
            .saturating_add(self.orbit_scratch.memory_bytes())
    }

    pub fn key_from_tight_at(&self, z: &[f64], theta_orig: &[f64]) -> ActiveSetKey {
        key_from_tight_at_raw(self.prob, z, theta_orig)
    }

    pub fn key_from_orig_active(&self, orig_active: &[usize]) -> ActiveSetKey {
        key_from_orig_active_map(&self.orig_to_ineq, self.prob.m_ineq, orig_active)
    }

    #[cold]
    #[inline(never)]
    fn evict_optional_caches(&mut self) {
        self.kkt_ws.evict_optional_caches();
        self.export_buf = PreparedRegion::default();
        self.orbit_scratch.clear_and_shrink();
        let r_cut = self.r_cut;
        for e in self.fast_q.iter_mut().chain(self.cold_q.iter_mut()) {
            e.latch_well_conditioned(r_cut);
            let drop_b = e.evict_warm();
            self.frontier_heap_bytes = self.frontier_heap_bytes.saturating_sub(drop_b);
        }
    }

    pub fn check_limits(&mut self, extra_bytes: usize) -> Result<(), SolveStatus> {
        if let Some(max_reg) = self.limits.max_regions {
            if self.diag.n_regions >= max_reg {
                return Err(SolveStatus::RegionLimitReached);
            }
        }
        if let Some(dl) = self.deadline {
            let tick = self.limit_time_tick;
            self.limit_time_tick = tick.wrapping_add(1);
            if (tick & 31) == 0 && Instant::now() >= dl {
                return Err(SolveStatus::TimeLimitReached);
            }
        }
        if let Some(max_mem) = self.limits.max_memory_bytes {
            let tick = self.limit_mem_tick;
            self.limit_mem_tick = tick.wrapping_add(1);
            let need_check = max_mem < 2 * 1024 * 1024
                || self.last_mem_used >= max_mem / 2
                || extra_bytes >= max_mem / 2
                || (tick & 15) == 0;
            if need_check {
                let q_cap = self
                    .fast_q
                    .capacity()
                    .saturating_add(self.cold_q.capacity());
                let q_bytes = q_cap.saturating_mul(std::mem::size_of::<StackEntry>());
                let eff_frontier_b = self
                    .frontier_heap_bytes
                    .max(self.warm_page_tracker.load(Ordering::Relaxed));
                let used = self
                    .scratch_memory_bytes()
                    .saturating_add(q_bytes)
                    .saturating_add(eff_frontier_b)
                    .saturating_add(extra_bytes);
                self.last_mem_used = used;
                if used > max_mem {
                    self.evict_optional_caches();
                    crate::steal_pool::trim_allocator_after_evict();
                    let eff_after = self
                        .frontier_heap_bytes
                        .max(self.warm_page_tracker.load(Ordering::Relaxed));
                    let used_after = self
                        .scratch_memory_bytes()
                        .saturating_add(q_bytes)
                        .saturating_add(eff_after)
                        .saturating_add(extra_bytes);
                    self.last_mem_used = used_after;
                    if used_after > max_mem {
                        return Err(SolveStatus::MemoryLimitReached);
                    }
                }
            }
        }
        Ok(())
    }

    pub fn classify_seed_key(&mut self, key: ActiveSetKey) -> Result<CellState, SolveStatus> {
        struct SeedNoopSink;
        impl RegionSink for SeedNoopSink {
            fn on_region(&mut self, _view: &RegionView<'_>) -> Result<(), SolveStatus> {
                Ok(())
            }
        }
        let mut noop = SeedNoopSink;
        let mut backend = LocalBackend {
            ctx: self,
            sink: &mut noop,
        };
        let st = classify_candidate_with_cover(&mut backend, key, None, None, None)?.0;
        if !st.is_expandable() && backend.ctx.is_psd_or_lp {
            let extra_keys = extract_canonical_psd_keys_from_online(
                backend.ctx.prob,
                &backend.ctx.orig_to_ineq,
                &backend.ctx.online_ws,
                &backend.ctx.kkt_ws,
                None,
            );
            for ck in extra_keys {
                let st2 = classify_candidate_with_cover(&mut backend, ck, None, None, None)?.0;
                if st2.is_expandable() {
                    return Ok(st2);
                }
            }
        }
        Ok(st)
    }

    pub fn run_exploration_until(
        &mut self,
        sink: &mut dyn RegionSink,
        max_pops: Option<usize>,
        min_frontier_to_escalate: usize,
    ) -> Result<bool, SolveStatus> {
        let mut pops = 0usize;
        let warmup_start = max_pops.map(|_| Instant::now());
        let progress_enabled =
            sink.live_max_l2().is_some() || std::env::var_os("EMPQP_PROGRESS").is_some();
        let mut last_progress_elapsed = self.start_time.elapsed();
        let k_box_thresh = 4usize
            .saturating_mul(self.prob.p_eff)
            .saturating_mul(self.prob.n_orig.saturating_add(self.prob.p_eff))
            .max(96);
        while let Some(entry) = self.pop_next() {
            let extra = if self.limits.max_memory_bytes.is_some() {
                sink.current_bytes()
            } else {
                0
            };
            self.check_limits(extra)?;
            pops += 1;
            self.pops_done += 1;
            if !self.k_box_attempted
                && self.prob.p_eff >= 3
                && self.pops_done >= k_box_thresh
                && self.frontier_len() >= 16
            {
                self.minrep_ws.k_box = crate::presolve::compute_certified_k_box_with_deadline(
                    self.prob,
                    self.deadline,
                );
                self.k_box_attempted = true;
            }
            {
                let mut backend = LocalBackend { ctx: self, sink };
                process_popped_entry(&mut backend, entry)?;
            }
            if (pops & 1023) == 0 && progress_enabled {
                let elapsed = self.start_time.elapsed();
                if elapsed.saturating_sub(last_progress_elapsed) >= Duration::from_secs(15) {
                    if let Some(l2) = sink.live_max_l2() {
                        eprintln!(
                            "  [progress] n_cr={} max_L2={:.6e} elapsed={:.1}s",
                            self.diag.n_regions,
                            l2,
                            elapsed.as_secs_f64(),
                        );
                    } else {
                        eprintln!(
                            "  [progress] n_cr={} elapsed={:.1}s",
                            self.diag.n_regions,
                            elapsed.as_secs_f64(),
                        );
                    }
                    last_progress_elapsed = elapsed;
                }
            }
            if let Some(lim) = max_pops {
                let flen = self.frontier_len();
                if (pops >= lim && flen >= 8)
                    || (pops >= 4 && flen >= min_frontier_to_escalate)
                    || (flen >= 4
                        && warmup_start
                            .is_some_and(|t0| t0.elapsed() >= std::time::Duration::from_millis(5)))
                {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }
}
