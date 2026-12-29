//! Shared work-stealing deque pool, memory-watermark accounting, and L1-accelerated `SharedVisited`
//! helpers used by both full-domain MT (`mt.rs`) and cooperative coarse-leaf `domain_decomp.rs`.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicIsize, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use empqp_core::types::{ActiveSetKey, SolveStatus};

use crate::farkas_clause::SharedClauseHub;
use crate::graph::{ClaimOutcome, EnqueueBudget, StackEntry};
use crate::kkt::KktWorkspace;
use crate::visited::{CellState, LocalVisitedL1, SharedVisited, VisitedEntry};

pub(crate) const WORKER_FRONTIER_CACHE_CAP_BYTES: usize = 64 * 1024 * 1024;
pub(crate) const LARGE_MEM_WARM_THRESH_BYTES: usize = 512 * 1024 * 1024;
pub(crate) const CHILD_FLUSH_BATCH: usize = 16;
const DEQUE_SHRINK_CAP: usize = 8192;

/// Cache-line-isolated wrapper preventing false sharing across hot shared atomics and pools.
#[repr(align(64))]
pub(crate) struct CachePadded<T>(pub(crate) T);

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
pub(crate) fn detect_linux_avail_ram_bytes() -> Option<usize> {
    let content = std::fs::read_to_string("/proc/meminfo").ok()?;
    let mut mem_total: Option<usize> = None;
    for line in content.lines() {
        let parse_kb = |rest: &str| {
            rest.split_whitespace()
                .next()
                .and_then(|s| s.parse::<u64>().ok())
                .and_then(|kb| usize::try_from(kb.saturating_mul(1024)).ok())
        };
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            if let Some(bytes) = parse_kb(rest) {
                return Some(bytes);
            }
        } else if mem_total.is_none() {
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                mem_total = parse_kb(rest);
            }
        }
    }
    mem_total
}

pub(crate) fn compute_global_frontier_hard(
    n_threads: usize,
    cap_bytes: Option<usize>,
    cap_divisor: usize,
    use_linux_ram_cap: bool,
) -> usize {
    let per_thread_sum = n_threads.saturating_mul(WORKER_FRONTIER_CACHE_CAP_BYTES);
    if let Some(lim) = cap_bytes {
        return per_thread_sum.min(lim / cap_divisor.max(1));
    }
    #[cfg(target_pointer_width = "64")]
    {
        let hard = per_thread_sum.min(4usize * 1024 * 1024 * 1024);
        #[cfg(target_os = "linux")]
        let hard = if use_linux_ram_cap {
            detect_linux_avail_ram_bytes().map_or(hard, |avail_ram| hard.min(avail_ram / 4))
        } else {
            hard
        };
        #[cfg(not(target_os = "linux"))]
        let _ = use_linux_ram_cap;
        hard
    }
    #[cfg(not(target_pointer_width = "64"))]
    {
        let _ = use_linux_ram_cap;
        per_thread_sum.min(256 * 1024 * 1024)
    }
}

/// Compute `(local_frontier_cap_only, track_dq_total, ws_delta_thresh, dq_delta_thresh, mem_drift_ub)`.
pub(crate) fn compute_mem_tracking_thresholds(
    n_threads: usize,
    global_frontier_hard: usize,
    max_memory_bytes: Option<usize>,
) -> (bool, bool, usize, usize, usize) {
    let per_thread_sum = n_threads.saturating_mul(WORKER_FRONTIER_CACHE_CAP_BYTES);
    let local_cap_only = per_thread_sum <= global_frontier_hard
        && max_memory_bytes.is_none_or(|lim| global_frontier_hard.saturating_mul(3) < lim);
    let track_dq_total = max_memory_bytes.is_some() || !local_cap_only;
    let (ws_thr, dq_thr, drift) = if let Some(max_mem) = max_memory_bytes {
        let thr = (max_mem / n_threads.saturating_mul(32)).clamp(256, 1024 * 1024);
        (thr, thr, n_threads.saturating_mul(thr.saturating_mul(2)))
    } else if !local_cap_only {
        let thr =
            (global_frontier_hard / n_threads.saturating_mul(16)).clamp(4 * 1024, 1024 * 1024);
        (usize::MAX, thr, 0)
    } else {
        (usize::MAX, usize::MAX, 0)
    };
    (local_cap_only, track_dq_total, ws_thr, dq_thr, drift)
}

#[inline]
pub(crate) fn steal_victim_at_step(
    worker_id: usize,
    steal_cursor: usize,
    step: usize,
    n_workers: usize,
) -> Option<usize> {
    let v = (steal_cursor + step) % n_workers;
    (v != worker_id).then_some(v)
}

#[inline]
pub(crate) fn initial_steal_cursor(worker_id: usize, n_workers: usize) -> usize {
    let stride = [7, 5, 3]
        .into_iter()
        .find(|&s| !n_workers.is_multiple_of(s))
        .unwrap_or(1);
    (worker_id.wrapping_mul(stride).wrapping_add(1)) % n_workers
}

#[inline]
pub(crate) fn atomic_saturating_sub(counter: &AtomicUsize, delta: usize) {
    if delta == 0 {
        return;
    }
    let mut cur = counter.load(Ordering::Relaxed);
    while let Err(actual) = counter.compare_exchange_weak(
        cur,
        cur.saturating_sub(delta),
        Ordering::Relaxed,
        Ordering::Relaxed,
    ) {
        cur = actual;
    }
}

#[inline(always)]
pub(crate) fn atomic_apply_delta(counter: &AtomicIsize, old: usize, new: usize) {
    if new != old {
        counter.fetch_add((new as isize).wrapping_sub(old as isize), Ordering::Relaxed);
    }
}

#[inline(always)]
pub(crate) fn load_nonneg_isize(counter: &AtomicIsize) -> usize {
    let v = counter.load(Ordering::Relaxed);
    if v > 0 {
        v as usize
    } else {
        0
    }
}

#[inline]
pub(crate) fn trim_allocator_after_evict() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        extern "C" {
            fn malloc_trim(pad: usize) -> i32;
        }
        // SAFETY: `malloc_trim(0)` is a standard thread-safe glibc function that returns unused
        // heap arena pages (`< 128 KiB` chunks such as evicted `WarmPage`s) back to the OS.
        unsafe {
            let _ = malloc_trim(0);
        }
    }
}

#[inline]
pub(crate) fn evict_entry_optional_caches(entry: &mut StackEntry, r_cut: f64) -> usize {
    entry.latch_well_conditioned(r_cut);
    entry.evict_warm()
}

#[inline]
fn shrink_if_sparse(q: &mut VecDeque<StackEntry>) {
    if q.capacity() > DEQUE_SHRINK_CAP && q.len() * 4 < q.capacity() {
        q.shrink_to_fit();
    }
}

#[inline]
pub(crate) fn compute_warm_global_hard(n_threads: usize, cap_basis: usize) -> usize {
    let floor = n_threads
        .saturating_mul(WORKER_FRONTIER_CACHE_CAP_BYTES)
        .min(cap_basis / 3);
    (cap_basis / 4).max(floor)
}

#[inline(always)]
pub(crate) fn is_high_mem_pressure(estimated_bytes: usize, cap_basis: usize) -> bool {
    cap_basis > 0 && estimated_bytes >= (((cap_basis as u128).saturating_mul(65)) / 100) as usize
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_mt_enqueue_budget(
    used_tier2: bool,
    worker_q_b: usize,
    worker_q_len: usize,
    worker_hard: usize,
    cached_global_frontier_b: usize,
    pending_children_heap_bytes: usize,
    global_hard: usize,
    warm_global_hard: usize,
    high_mem_pressure: bool,
    local_frontier_cap_only: bool,
    max_memory_bytes: Option<usize>,
    unbounded_len_gate: Option<usize>,
) -> EnqueueBudget {
    let worker_soft = worker_hard - worker_hard / 4;
    let worker_cap = if used_tier2 { worker_hard } else { worker_soft };
    if let Some(lim) = max_memory_bytes.filter(|&l| l >= LARGE_MEM_WARM_THRESH_BYTES) {
        let global_q_b = cached_global_frontier_b.saturating_add(pending_children_heap_bytes);
        let global_soft = global_hard - global_hard / 4;
        let global_cap = if used_tier2 { global_hard } else { global_soft };
        let mem_headroom = global_q_b.saturating_mul(3) < lim;
        let hit_hard = high_mem_pressure || global_q_b >= warm_global_hard || !mem_headroom;
        return EnqueueBudget {
            tight_mem_cap: false,
            hit_hard,
            can_inline_sys: !hit_hard
                && worker_q_b < worker_cap
                && (local_frontier_cap_only || global_q_b < global_cap),
            can_inline_dual: !hit_hard
                && worker_q_b < worker_soft
                && (local_frontier_cap_only || global_q_b < global_soft),
            can_inline_hint: worker_q_len < 16_384 && worker_q_b < worker_hard,
        };
    }
    let has_mem_cap = max_memory_bytes.is_some();
    let (tight_mem_cap, hit_hard, can_inline_sys, can_inline_dual) = if local_frontier_cap_only {
        let hard = if has_mem_cap {
            worker_q_b >= worker_hard
        } else {
            worker_q_b >= worker_hard && unbounded_len_gate.is_none_or(|g| worker_q_len >= g)
        };
        (
            false,
            hard,
            !hard && worker_q_b < worker_cap,
            !hard && worker_q_b < worker_soft,
        )
    } else {
        let tight = max_memory_bytes.is_some_and(|lim| lim < 512 * 1024);
        let global_q_b = cached_global_frontier_b.saturating_add(pending_children_heap_bytes);
        let global_soft = global_hard - global_hard / 4;
        let global_cap = if used_tier2 { global_hard } else { global_soft };
        let mem_headroom = max_memory_bytes.is_none_or(|lim| global_q_b.saturating_mul(3) < lim);
        let hard = match (has_mem_cap, unbounded_len_gate) {
            (false, Some(gate)) => {
                (worker_q_b >= worker_hard || global_q_b >= global_hard) && worker_q_len >= gate
            }
            _ => tight || worker_q_b >= worker_hard || global_q_b >= global_hard || !mem_headroom,
        };
        (
            tight,
            hard,
            !hard && worker_q_b < worker_cap && global_q_b < global_cap,
            !hard && worker_q_b < worker_soft && global_q_b < global_soft,
        )
    };
    EnqueueBudget {
        tight_mem_cap,
        hit_hard,
        can_inline_sys,
        can_inline_dual,
        can_inline_hint: worker_q_len < 16_384,
    }
}

#[inline]
pub(crate) fn flush_pending_clauses_to_hub(
    kkt_ws: &mut KktWorkspace,
    shared_clauses: Option<&Arc<SharedClauseHub>>,
) {
    if let Some(hub) = shared_clauses {
        if !kkt_ws.cache.clause_cache.pending_publish_is_empty() {
            kkt_ws.cache.clause_cache.flush_pending_publish(hub);
        }
    }
}

struct WorkerQueueInner {
    fast_q: VecDeque<StackEntry>,
    cold_q: VecDeque<StackEntry>,
    entries_heap_bytes: usize,
    reported_heap_bytes: usize,
}

#[repr(align(64))]
struct WorkerDeque {
    len: AtomicUsize,
    fast_len: AtomicUsize,
    heap_bytes: AtomicUsize,
    cap_slots: AtomicUsize,
    deque: CachePadded<Mutex<WorkerQueueInner>>,
}

impl WorkerDeque {
    #[inline(always)]
    fn store_lens(&self, fast_len: usize, total_len: usize) {
        self.fast_len.store(fast_len, Ordering::Release);
        self.len.store(total_len, Ordering::Release);
    }
}

struct WakeState {
    active_workers: usize,
    done: bool,
}

/// Phase-1 result from [`StealPool::try_pop_fast_or_local`] enabling callers to run idle
/// flushes with `&mut self` before [`StealPool::try_steal_any_or_sleep`].
pub(crate) enum PopAttempt {
    Entry(StackEntry),
    NeedIdleFlush,
    Stopped,
}

/// Shared multi-worker dual-queue (`fast_q` / `cold_q`) work-stealing pool with exact Dekker
/// SeqCst sleep/termination protocol and memory-watermark tracking.
pub(crate) struct StealPool {
    deques: Box<[WorkerDeque]>,
    total_frontier_heap_bytes: CachePadded<AtomicIsize>,
    total_frontier_slots: CachePadded<AtomicIsize>,
    sleeping_workers: CachePadded<AtomicUsize>,
    wake_mu: Mutex<WakeState>,
    wake_cv: Condvar,
    pub(crate) stop_flag: CachePadded<AtomicBool>,
    evict_in_progress: CachePadded<AtomicBool>,
    abort_status: Mutex<Option<SolveStatus>>,
    pub(crate) global_frontier_hard: usize,
    pub(crate) local_frontier_cap_only: bool,
    track_mem: bool,
    track_dq_total: bool,
    dq_delta_thresh: usize,
}

impl StealPool {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_queues(
        fast_q: VecDeque<StackEntry>,
        cold_q: VecDeque<StackEntry>,
        n_threads: usize,
        init_fast_cap: usize,
        global_frontier_hard: usize,
        local_frontier_cap_only: bool,
        track_mem: bool,
        track_dq_total: bool,
        dq_delta_thresh: usize,
    ) -> (Self, usize) {
        let mut raw_fast: Vec<VecDeque<StackEntry>> = (0..n_threads)
            .map(|_| VecDeque::with_capacity(init_fast_cap))
            .collect();
        let mut raw_cold: Vec<VecDeque<StackEntry>> =
            (0..n_threads).map(|_| VecDeque::new()).collect();
        let mut raw_queue_bytes = vec![0usize; n_threads];
        let mut initial_frontier_bytes = 0usize;
        let fast_init_len = fast_q.len();
        for (i, mut e) in fast_q.into_iter().enumerate() {
            let eb = e.refresh_heap_bytes_cache();
            raw_queue_bytes[i % n_threads] = raw_queue_bytes[i % n_threads].saturating_add(eb);
            initial_frontier_bytes = initial_frontier_bytes.saturating_add(eb);
            raw_fast[i % n_threads].push_back(e);
        }
        for (i, mut e) in cold_q.into_iter().enumerate() {
            let w_idx = (fast_init_len + i) % n_threads;
            let eb = e.refresh_heap_bytes_cache();
            raw_queue_bytes[w_idx] = raw_queue_bytes[w_idx].saturating_add(eb);
            initial_frontier_bytes = initial_frontier_bytes.saturating_add(eb);
            raw_cold[w_idx].push_back(e);
        }
        let mut initial_frontier_slots = 0usize;
        let deques: Box<[WorkerDeque]> = raw_fast
            .into_iter()
            .zip(raw_cold)
            .zip(raw_queue_bytes)
            .map(|((fq, cq), hb)| {
                let (init_fast, init_cap) = (fq.len(), fq.capacity().saturating_add(cq.capacity()));
                initial_frontier_slots = initial_frontier_slots.saturating_add(init_cap);
                WorkerDeque {
                    len: AtomicUsize::new(init_fast + cq.len()),
                    fast_len: AtomicUsize::new(init_fast),
                    heap_bytes: AtomicUsize::new(hb),
                    cap_slots: AtomicUsize::new(init_cap),
                    deque: CachePadded(Mutex::new(WorkerQueueInner {
                        fast_q: fq,
                        cold_q: cq,
                        entries_heap_bytes: hb,
                        reported_heap_bytes: hb,
                    })),
                }
            })
            .collect::<Vec<_>>()
            .into_boxed_slice();
        (
            Self {
                deques,
                total_frontier_heap_bytes: CachePadded(AtomicIsize::new(
                    initial_frontier_bytes as isize,
                )),
                total_frontier_slots: CachePadded(AtomicIsize::new(
                    initial_frontier_slots as isize,
                )),
                sleeping_workers: CachePadded(AtomicUsize::new(0)),
                wake_mu: Mutex::new(WakeState {
                    active_workers: n_threads,
                    done: false,
                }),
                wake_cv: Condvar::new(),
                stop_flag: CachePadded(AtomicBool::new(false)),
                evict_in_progress: CachePadded(AtomicBool::new(false)),
                abort_status: Mutex::new(None),
                global_frontier_hard,
                local_frontier_cap_only,
                track_mem,
                track_dq_total,
                dq_delta_thresh,
            },
            initial_frontier_bytes,
        )
    }

    #[inline(always)]
    pub(crate) fn tracks_dq_total(&self) -> bool {
        self.track_dq_total
    }

    #[inline(always)]
    pub(crate) fn is_stopped(&self) -> bool {
        self.stop_flag.0.load(Ordering::Acquire)
    }

    pub(crate) fn stop_and_wake_all(&self) {
        self.stop_flag.0.store(true, Ordering::Release);
        self.wake_mu.lock().unwrap().done = true;
        self.wake_cv.notify_all();
    }

    pub(crate) fn record_abort(&self, status: SolveStatus) {
        {
            let mut g = self.abort_status.lock().unwrap();
            if g.is_none() {
                *g = Some(status);
            }
        }
        self.stop_and_wake_all();
    }

    #[inline]
    pub(crate) fn clone_abort_status(&self) -> Option<SolveStatus> {
        self.abort_status.lock().unwrap().clone()
    }

    #[inline]
    pub(crate) fn into_abort_status(self) -> Option<SolveStatus> {
        self.abort_status.into_inner().unwrap()
    }

    #[inline(always)]
    pub(crate) fn worker_heap_bytes(&self, worker_id: usize) -> usize {
        self.deques[worker_id].heap_bytes.load(Ordering::Relaxed)
    }

    #[inline(always)]
    pub(crate) fn worker_len(&self, worker_id: usize) -> usize {
        self.deques[worker_id].len.load(Ordering::Relaxed)
    }

    #[inline(always)]
    pub(crate) fn has_sleeping_workers(&self) -> bool {
        self.sleeping_workers.0.load(Ordering::Relaxed) > 0
    }

    #[inline(always)]
    fn sync_deque_metrics_locked(&self, wq: &WorkerDeque, q: &mut WorkerQueueInner, force: bool) {
        let new_hb = q.entries_heap_bytes;
        wq.heap_bytes.store(new_hb, Ordering::Relaxed);
        if self.track_dq_total {
            let prev_hb = q.reported_heap_bytes;
            if force
                || new_hb.abs_diff(prev_hb) >= self.dq_delta_thresh
                || (new_hb == 0 && prev_hb > 0)
            {
                atomic_apply_delta(&self.total_frontier_heap_bytes.0, prev_hb, new_hb);
                q.reported_heap_bytes = new_hb;
            }
        }
        let new_cap = q.fast_q.capacity().saturating_add(q.cold_q.capacity());
        let old_cap = wq.cap_slots.load(Ordering::Relaxed);
        if new_cap != old_cap {
            wq.cap_slots.store(new_cap, Ordering::Relaxed);
            if self.track_mem {
                atomic_apply_delta(&self.total_frontier_slots.0, old_cap, new_cap);
            }
        }
    }

    #[inline]
    pub(crate) fn total_frontier_len(&self) -> usize {
        self.deques.iter().fold(0usize, |acc, dq| {
            acc.saturating_add(dq.len.load(Ordering::Relaxed))
        })
    }

    #[inline]
    pub(crate) fn sum_deque_heap_bytes(&self) -> usize {
        if self.track_dq_total {
            load_nonneg_isize(&self.total_frontier_heap_bytes.0)
        } else {
            self.deques.iter().fold(0usize, |acc, dq| {
                acc.saturating_add(dq.heap_bytes.load(Ordering::Relaxed))
            })
        }
    }

    #[inline]
    pub(crate) fn fast_frontier_bytes(&self) -> (usize, usize) {
        (
            load_nonneg_isize(&self.total_frontier_slots.0)
                .saturating_mul(std::mem::size_of::<StackEntry>()),
            load_nonneg_isize(&self.total_frontier_heap_bytes.0),
        )
    }

    #[inline]
    pub(crate) fn exact_frontier_bytes(&self) -> (usize, usize) {
        let (mut q_slots, mut frontier_heap) = (0usize, 0usize);
        for dq in self.deques.iter() {
            q_slots = q_slots.saturating_add(dq.cap_slots.load(Ordering::Relaxed));
            frontier_heap = frontier_heap.saturating_add(dq.heap_bytes.load(Ordering::Relaxed));
        }
        (
            q_slots.saturating_mul(std::mem::size_of::<StackEntry>()),
            frontier_heap,
        )
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn evict_all_deques(&self, r_cut: f64) {
        if self.is_stopped()
            || self
                .evict_in_progress
                .0
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Relaxed)
                .is_err()
        {
            return;
        }
        struct EvictGuard<'a>(&'a AtomicBool);
        impl Drop for EvictGuard<'_> {
            fn drop(&mut self) {
                self.0.store(false, Ordering::Release);
            }
        }
        let _guard = EvictGuard(&self.evict_in_progress.0);
        let mut total_freed = 0usize;
        for wq in self.deques.iter() {
            if self.is_stopped() {
                return;
            }
            if let Ok(mut guard) = wq.deque.0.lock() {
                let inner = &mut *guard;
                let mut freed_q = 0usize;
                let mut stopped_mid = false;
                for (idx, entry) in inner
                    .fast_q
                    .iter_mut()
                    .chain(inner.cold_q.iter_mut())
                    .enumerate()
                {
                    if (idx & 4095) == 0 && self.is_stopped() {
                        stopped_mid = true;
                        break;
                    }
                    freed_q = freed_q.saturating_add(evict_entry_optional_caches(entry, r_cut));
                }
                total_freed = total_freed.saturating_add(freed_q);
                inner.entries_heap_bytes = inner.entries_heap_bytes.saturating_sub(freed_q);
                self.sync_deque_metrics_locked(wq, inner, true);
                if stopped_mid {
                    return;
                }
            }
        }
        if total_freed > 0 && !self.is_stopped() {
            trim_allocator_after_evict();
        }
    }

    pub(crate) fn clear_worker_deque_on_stop(&self, worker_id: usize) {
        let wq = &self.deques[worker_id];
        let (old_fast, old_cold) = {
            let mut guard = wq.deque.0.lock().unwrap();
            let old_fast = std::mem::take(&mut guard.fast_q);
            let old_cold = std::mem::take(&mut guard.cold_q);
            guard.entries_heap_bytes = 0;
            self.sync_deque_metrics_locked(wq, &mut guard, true);
            wq.store_lens(0, 0);
            (old_fast, old_cold)
        };
        // Drop both deque buffers and any remaining `WarmHandle`s outside the lock in parallel.
        drop(old_fast);
        drop(old_cold);
    }

    #[inline]
    fn notify_sleepers_after_publish(&self, pushed_count: usize) {
        std::sync::atomic::fence(Ordering::SeqCst);
        let sleeping = self.sleeping_workers.0.load(Ordering::Relaxed);
        if sleeping > 0 {
            let _g = self.wake_mu.lock().unwrap();
            if pushed_count >= sleeping {
                self.wake_cv.notify_all();
            } else {
                for _ in 0..pushed_count {
                    self.wake_cv.notify_one();
                }
            }
        }
    }

    pub(crate) fn flush_worker_pending(
        &self,
        worker_id: usize,
        pending: &mut Vec<StackEntry>,
        moved_b: usize,
        r_cut: f64,
    ) -> Option<usize> {
        let count = pending.len();
        if count == 0 {
            return None;
        }
        {
            let wq = &self.deques[worker_id];
            let mut q = wq.deque.0.lock().unwrap();
            for entry in pending.drain(..) {
                debug_assert_eq!(
                    entry.is_fast_well_conditioned_flag(),
                    entry.is_fast_well_conditioned(r_cut)
                );
                if entry.is_fast_well_conditioned_flag() {
                    q.fast_q.push_back(entry);
                } else {
                    q.cold_q.push_back(entry);
                }
            }
            q.entries_heap_bytes = q.entries_heap_bytes.saturating_add(moved_b);
            self.sync_deque_metrics_locked(wq, &mut q, false);
            let fl = q.fast_q.len();
            wq.store_lens(fl, fl + q.cold_q.len());
        }
        self.notify_sleepers_after_publish(count);
        self.track_dq_total.then(|| self.sum_deque_heap_bytes())
    }

    #[inline(never)]
    fn push_stolen_local(
        &self,
        worker_id: usize,
        stolen: Vec<StackEntry>,
        stolen_bytes: usize,
        to_fast: bool,
    ) {
        let pushed_count = stolen.len();
        if pushed_count == 0 {
            return;
        }
        {
            let wq = &self.deques[worker_id];
            let mut q = wq.deque.0.lock().unwrap();
            if to_fast {
                q.fast_q.extend(stolen);
            } else {
                q.cold_q.extend(stolen);
            }
            q.entries_heap_bytes = q.entries_heap_bytes.saturating_add(stolen_bytes);
            self.sync_deque_metrics_locked(wq, &mut q, false);
            let fl = q.fast_q.len();
            wq.store_lens(fl, fl + q.cold_q.len());
        }
        self.notify_sleepers_after_publish(pushed_count);
    }

    #[inline(never)]
    fn steal_half_locked(
        &self,
        v: usize,
        guard: &mut WorkerQueueInner,
        fast_only: bool,
    ) -> Option<(StackEntry, Vec<StackEntry>, usize, bool)> {
        let (from_fast, q) = if !guard.fast_q.is_empty() {
            (true, &mut guard.fast_q)
        } else if !fast_only && !guard.cold_q.is_empty() {
            (false, &mut guard.cold_q)
        } else {
            let dq = &self.deques[v];
            let fl = guard.fast_q.len();
            dq.store_lens(fl, fl + guard.cold_q.len());
            return None;
        };
        let first = q.pop_front().unwrap();
        let first_b = first.heap_bytes_cached();
        let extra_n = (q.len() / 2).min(31);
        let mut stolen = Vec::with_capacity(extra_n);
        let mut rest_b = 0usize;
        for _ in 0..extra_n {
            if let Some(e) = q.pop_front() {
                rest_b = rest_b.saturating_add(e.heap_bytes_cached());
                stolen.push(e);
            }
        }
        guard.entries_heap_bytes = guard
            .entries_heap_bytes
            .saturating_sub(first_b.saturating_add(rest_b));
        shrink_if_sparse(&mut guard.fast_q);
        shrink_if_sparse(&mut guard.cold_q);
        let dq = &self.deques[v];
        self.sync_deque_metrics_locked(dq, guard, false);
        let fl = guard.fast_q.len();
        dq.store_lens(fl, fl + guard.cold_q.len());
        Some((first, stolen, rest_b, from_fast))
    }

    #[inline(never)]
    fn try_steal_pass(
        &self,
        worker_id: usize,
        steal_cursor: &mut usize,
        fast_only: bool,
        blocking: bool,
    ) -> (Option<StackEntry>, bool) {
        let n = self.deques.len();
        let mut any_contended = false;
        for step in 0..n {
            let Some(v) = steal_victim_at_step(worker_id, *steal_cursor, step, n) else {
                continue;
            };
            let vq = &self.deques[v];
            let has_work = if fast_only {
                vq.fast_len.load(Ordering::Acquire) > 0
            } else {
                vq.len.load(Ordering::Acquire) > 0
            };
            if !has_work {
                continue;
            }
            let stolen = if blocking {
                self.steal_half_locked(v, &mut vq.deque.0.lock().unwrap(), fast_only)
            } else {
                match vq.deque.0.try_lock() {
                    Ok(mut g) => self.steal_half_locked(v, &mut g, fast_only),
                    Err(std::sync::TryLockError::WouldBlock) => {
                        any_contended = true;
                        None
                    }
                    Err(std::sync::TryLockError::Poisoned(p)) => {
                        self.steal_half_locked(v, &mut p.into_inner(), fast_only)
                    }
                }
            };
            if let Some((first, rest, rest_b, from_fast)) = stolen {
                self.push_stolen_local(worker_id, rest, rest_b, from_fast);
                *steal_cursor = (v + 1) % n;
                return (Some(first), any_contended);
            }
        }
        (None, any_contended)
    }

    #[inline]
    fn try_steal(
        &self,
        worker_id: usize,
        steal_cursor: &mut usize,
        fast_only: bool,
    ) -> Option<StackEntry> {
        let (stolen, contended) = self.try_steal_pass(worker_id, steal_cursor, fast_only, false);
        if stolen.is_none() && contended {
            self.try_steal_pass(worker_id, steal_cursor, fast_only, true)
                .0
        } else {
            stolen
        }
    }

    #[inline]
    fn pop_local(&self, wq: &WorkerDeque, allow_cold: bool) -> Option<StackEntry> {
        let mut guard = wq.deque.0.lock().unwrap();
        let entry = if allow_cold {
            guard
                .fast_q
                .pop_front()
                .or_else(|| guard.cold_q.pop_front())
        } else {
            guard.fast_q.pop_front()
        };
        if let Some(entry) = entry {
            guard.entries_heap_bytes = guard
                .entries_heap_bytes
                .saturating_sub(entry.heap_bytes_cached());
            shrink_if_sparse(&mut guard.fast_q);
            if allow_cold {
                shrink_if_sparse(&mut guard.cold_q);
            }
            self.sync_deque_metrics_locked(wq, &mut guard, false);
            let fl = guard.fast_q.len();
            wq.store_lens(fl, fl + guard.cold_q.len());
            Some(entry)
        } else {
            let cl = guard.cold_q.len();
            if cl == 0 {
                guard.entries_heap_bytes = 0;
            }
            self.sync_deque_metrics_locked(wq, &mut guard, false);
            wq.store_lens(0, cl);
            None
        }
    }

    /// Steps 1-3 of work-stealing pop: local `fast_q` -> steal `fast_q` -> local `cold_q`.
    pub(crate) fn try_pop_fast_or_local(
        &self,
        worker_id: usize,
        steal_cursor: &mut usize,
        local_pops: &mut u32,
        deadline: Option<Instant>,
    ) -> PopAttempt {
        if self.is_stopped() {
            return PopAttempt::Stopped;
        }
        let time_exceeded = || deadline.is_some_and(|dl| Instant::now() >= dl);
        let mut tick_pop = || -> bool {
            let pops = *local_pops;
            *local_pops = pops.wrapping_add(1);
            if (pops & 31) == 0 && time_exceeded() {
                self.record_abort(SolveStatus::TimeLimitReached);
                return false;
            }
            true
        };
        let wq = &self.deques[worker_id];
        if wq.fast_len.load(Ordering::Acquire) > 0 {
            if !tick_pop() {
                return PopAttempt::Stopped;
            }
            if let Some(entry) = self.pop_local(wq, false) {
                return PopAttempt::Entry(entry);
            }
        }
        if let Some(entry) = self.try_steal(worker_id, steal_cursor, true) {
            return if tick_pop() {
                PopAttempt::Entry(entry)
            } else {
                PopAttempt::Stopped
            };
        }
        if wq.len.load(Ordering::Acquire) > 0 {
            if !tick_pop() {
                return PopAttempt::Stopped;
            }
            if let Some(entry) = self.pop_local(wq, true) {
                return PopAttempt::Entry(entry);
            }
        }
        if time_exceeded() {
            self.record_abort(SolveStatus::TimeLimitReached);
            return PopAttempt::Stopped;
        }
        PopAttempt::NeedIdleFlush
    }

    /// Steps 4-5 of work-stealing pop: steal any queue -> Dekker-safe SeqCst sleep/termination.
    /// Returns `Some(Some(entry))` on steal, `Some(None)` to retry loop, `None` when terminated.
    pub(crate) fn try_steal_any_or_sleep(
        &self,
        worker_id: usize,
        steal_cursor: &mut usize,
    ) -> Option<Option<StackEntry>> {
        if let Some(entry) = self.try_steal(worker_id, steal_cursor, false) {
            return Some(Some(entry));
        }
        let mut wake = self.wake_mu.lock().unwrap();
        if wake.done || self.is_stopped() {
            return None;
        }
        wake.active_workers -= 1;
        self.sleeping_workers.0.fetch_add(1, Ordering::Release);
        std::sync::atomic::fence(Ordering::SeqCst);

        let any_q = self
            .deques
            .iter()
            .any(|dq| dq.len.load(Ordering::Acquire) > 0);
        if !any_q && wake.active_workers == 0 {
            wake.done = true;
            self.sleeping_workers.0.fetch_sub(1, Ordering::Relaxed);
            self.wake_cv.notify_all();
            return None;
        }
        if any_q {
            wake.active_workers += 1;
            self.sleeping_workers.0.fetch_sub(1, Ordering::Relaxed);
            return Some(None);
        }
        let (mut wake2, _) = self
            .wake_cv
            .wait_timeout(wake, Duration::from_micros(100))
            .unwrap();
        self.sleeping_workers.0.fetch_sub(1, Ordering::Relaxed);
        if wake2.done || self.is_stopped() {
            return None;
        }
        wake2.active_workers += 1;
        Some(None)
    }
}

/// Worker-local L1-accelerated read against `SharedVisited` (populates L1 on finalized hits).
#[inline]
pub(crate) fn get_shared_visited_with_l1(
    visited: &SharedVisited,
    l1: &LocalVisitedL1,
    key: &ActiveSetKey,
    hash: u64,
) -> Option<VisitedEntry> {
    if let Some(ve) = l1.get(key, hash) {
        return Some(ve);
    }
    let res = visited.get_raw_with_hash(key, hash);
    if let Some(ve) = res {
        l1.insert_finalized(key, hash, ve);
    }
    res
}

/// Unified L1-accelerated single-lock `SharedVisited` probe-and-claim with zero-write LICQ and
/// Farkas-clause pruning on miss (0 clause/LICQ scans on revisits, 0 bytes written on prune).
#[allow(clippy::too_many_arguments)]
pub(crate) fn claim_shared_visited_unless_licq(
    visited: &SharedVisited,
    l1: &LocalVisitedL1,
    pool: &StealPool,
    kkt_ws: &mut KktWorkspace,
    key: &ActiveSetKey,
    hash: u64,
    skip_write_licq: bool,
    skip_write_clause: bool,
    deadline: Option<Instant>,
    is_budget_hit: bool,
) -> Result<ClaimOutcome, SolveStatus> {
    if let Some(ve) = l1.get(key, hash) {
        return Ok(ClaimOutcome::Existing(ve));
    }
    // Check certified Farkas clauses OUTSIDE the `SharedVisited` shard mutex so shard locks never
    // hold up to 128-clause watch-list scans. Certified clauses are permanently `Infeas`, so
    // caching `CellState::Infeas` in worker-local L1 avoids repeated clause scans on revisits.
    if skip_write_clause {
        kkt_ws.sync_from_shared_clauses();
        if kkt_ws.cache.clause_cache.is_cand_infeasible(key) {
            l1.insert_finalized(key, hash, VisitedEntry(CellState::Infeas as u8));
            return Ok(ClaimOutcome::PrunedClause);
        }
    }
    let check_licq = skip_write_licq && !key.is_empty();
    if check_licq {
        kkt_ws.sync_from_shared_licq();
    }
    let cache = &kkt_ws.cache;
    match visited
        .try_claim_unless_dead_with_hash(key, hash, || check_licq && cache.is_licq_superset(key))
    {
        ClaimOutcome::Claimed => Ok(ClaimOutcome::Claimed),
        ClaimOutcome::PrunedLicq => Ok(ClaimOutcome::PrunedLicq),
        ClaimOutcome::PrunedClause => Ok(ClaimOutcome::PrunedClause),
        ClaimOutcome::Existing(ve) if ve.state() == CellState::Pending => {
            let ve_final =
                visited.wait_if_pending_raw_with_hash(key, hash, &pool.stop_flag.0, deadline);
            if ve_final.state() == CellState::Unvisited {
                let time_exceeded = deadline.is_some_and(|dl| Instant::now() >= dl);
                if is_budget_hit && !time_exceeded {
                    return Err(SolveStatus::TimeLimitReached);
                }
                if pool.is_stopped() {
                    return Err(pool
                        .clone_abort_status()
                        .unwrap_or(SolveStatus::TimeLimitReached));
                }
                if time_exceeded {
                    pool.record_abort(SolveStatus::TimeLimitReached);
                }
                return Err(SolveStatus::TimeLimitReached);
            }
            l1.insert_finalized(key, hash, ve_final);
            Ok(ClaimOutcome::Existing(ve_final))
        }
        ClaimOutcome::Existing(ve) => {
            l1.insert_finalized(key, hash, ve);
            Ok(ClaimOutcome::Existing(ve))
        }
    }
}
