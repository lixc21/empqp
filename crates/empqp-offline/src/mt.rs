//! Multi-threaded work-stealing explicit critical-region exploration.
//!
//! # Architectural Boundary
//! Escalates single-threaded graph exploration (`ExplorationCtx`) into `N >= 2` worker threads
//! sharing `graph.rs` and `graph_expand.rs` via [`GraphBackend`]. Combines a dynamically sharded
//! (`64..=4096`) [`SharedVisited`] table, lock-free [`SharedLicqCircuits`] and non-blocking
//! [`SharedClauseHub`] cross-worker pruning, cache-line-isolated per-worker [`WorkerDeque`] steal
//! queues with a SeqCst Dekker `100 us` `Condvar` sleep/termination protocol, dynamic RAM-aware
//! frontier `cached_sys`/`cached_dual` budgets, inline `first_hint` preservation across work steals,
//! and per-worker lock-free `RegionBatchBuf` recycling between workers and the main-thread `RegionSink`.
//!
//! # Primary Entry Point
//! - [`run_exploration_mt`]: Spawns scoped workers, drains prepared region batches into `sink`,
//!   enforces resource/time limits with optional-cache eviction, and aggregates diagnostics and telemetry.

use std::sync::atomic::{AtomicIsize, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};

use empqp_core::problem::NormalizedProblem;
use empqp_core::types::{
    ActiveSetKey, RegionFlags, RegionSink, ResourceLimits, SolveDiagnostics, SolveStatus,
};
use empqp_online::OnlineWorkspace;

use crate::farkas_clause::SharedClauseHub;
use crate::graph::{
    fill_prepared_region_in_place, for_each_prepared_orbit_member, process_popped_entry,
    BackendScratch, ClaimOutcome, ExplorationCtx, GraphBackend, GraphParams, OnlineRef,
    OrbitScratch, PendingEntry, PreparedRegion, StackEntry,
};
use crate::kkt::{KktSystem, KktWorkspace};
use crate::kkt_mgs_qr::{SharedLicqCircuits, MAX_COMPACT_LICQ_M};
use crate::minrep::{EntryFacetHint, FacetBatch, MinrepWorkspace};
use crate::prof::{PhaseBucket, PhaseProfiler, PhaseStats};
use crate::steal_pool::{
    atomic_apply_delta, atomic_saturating_sub, claim_shared_visited_unless_licq,
    compute_global_frontier_hard, compute_mem_tracking_thresholds, compute_mt_enqueue_budget,
    compute_warm_global_hard, evict_entry_optional_caches, flush_pending_clauses_to_hub,
    get_shared_visited_with_l1, initial_steal_cursor as init_cursor, is_high_mem_pressure,
    load_nonneg_isize, CachePadded, PopAttempt, StealPool, CHILD_FLUSH_BATCH,
    WORKER_FRONTIER_CACHE_CAP_BYTES,
};
#[cfg(test)]
pub(crate) use crate::steal_pool::{initial_steal_cursor, steal_victim_at_step};
use crate::symmetry::SymmetryGroup;
use crate::visited::{CellState, LocalVisitedL1, SharedVisited, VisitedEntry};

const OUT_BATCH_REGIONS: usize = 64;
const MAX_RECYCLED_BATCHES_PER_WORKER: usize = 4;

struct RegionBatchBuf {
    owner_id: usize,
    slots: Vec<PreparedRegion>,
    used: usize,
    cap_bytes: usize,
}

impl RegionBatchBuf {
    fn with_slot_capacity(owner_id: usize, cap: usize) -> Self {
        Self {
            owner_id,
            slots: Vec::with_capacity(cap),
            used: 0,
            cap_bytes: cap * std::mem::size_of::<PreparedRegion>(),
        }
    }

    #[inline]
    fn current_bytes(&self) -> usize {
        let used_b: usize = self.slots.iter().map(PreparedRegion::estimated_bytes).sum();
        let spare_b =
            (self.slots.capacity() - self.slots.len()) * std::mem::size_of::<PreparedRegion>();
        used_b.saturating_add(spare_b)
    }

    #[inline]
    fn push_slot_in_place(&mut self, track_mem: bool, fill: impl FnOnce(&mut PreparedRegion)) {
        let idx = self.used;
        let old_slot_b = if idx == self.slots.len() {
            let old_cap = self.slots.capacity();
            self.slots.push(PreparedRegion::default());
            if track_mem {
                let new_cap = self.slots.capacity();
                let slot_sz = std::mem::size_of::<PreparedRegion>();
                if new_cap > old_cap {
                    self.cap_bytes = self
                        .cap_bytes
                        .saturating_add((new_cap - old_cap).saturating_mul(slot_sz));
                }
            }
            std::mem::size_of::<PreparedRegion>()
        } else if track_mem {
            self.slots[idx].estimated_bytes()
        } else {
            0
        };
        fill(&mut self.slots[idx]);
        if track_mem {
            let new_slot_b = self.slots[idx].estimated_bytes();
            self.cap_bytes = self
                .cap_bytes
                .saturating_sub(old_slot_b)
                .saturating_add(new_slot_b);
            debug_assert_eq!(self.cap_bytes, self.current_bytes());
        }
        self.used = idx + 1;
    }

    #[inline]
    fn push_owned(&mut self, track_mem: bool, prep: PreparedRegion) {
        self.push_slot_in_place(track_mem, |slot| *slot = prep);
    }
}

struct WorkerRecyclePool {
    pool: Mutex<Vec<RegionBatchBuf>>,
    bytes: AtomicUsize,
}

struct MtShared<'a, 'raw> {
    prob: &'a NormalizedProblem<'raw>,
    online: OnlineRef<'a, 'raw>,
    sym: Option<&'a SymmetryGroup>,
    orig_to_ineq: Vec<usize>,
    r_cut: f64,
    compute_primal_laws: bool,
    is_psd_or_lp: bool,
    limits: &'a ResourceLimits,
    deadline: Option<Instant>,
    base_overhead_bytes: usize,
    warm_global_hard: usize,
    ws_delta_thresh: usize,
    mem_drift_ub: usize,
    worker_ws_bytes: Box<[CachePadded<AtomicUsize>]>,
    total_worker_ws_bytes: CachePadded<AtomicIsize>,
    visited: SharedVisited,
    shared_clauses: Option<Arc<SharedClauseHub>>,
    pool: StealPool,
    warm_page_tracker: Arc<AtomicUsize>,
    buffered_region_bytes: CachePadded<AtomicUsize>,
    worker_recycled: Box<[CachePadded<WorkerRecyclePool>]>,
    total_recycled_bytes: CachePadded<AtomicIsize>,
    sink_bytes: CachePadded<AtomicUsize>,
}

impl<'a, 'raw> MtShared<'a, 'raw> {
    fn record_abort(&self, status: SolveStatus) {
        self.pool.record_abort(status);
    }

    #[inline]
    fn time_exceeded(&self) -> bool {
        self.deadline.is_some_and(|dl| Instant::now() >= dl)
    }

    #[inline]
    fn estimated_memory_bytes_fast(&self, extra_sink: usize) -> usize {
        let (q_bytes, frontier_heap) = self.pool.fast_frontier_bytes();
        let eff_frontier = frontier_heap.max(self.warm_page_tracker.load(Ordering::Relaxed));
        let ws_sum = load_nonneg_isize(&self.total_worker_ws_bytes.0);
        let recycled_sum = load_nonneg_isize(&self.total_recycled_bytes.0);
        self.base_overhead_bytes
            .saturating_add(ws_sum)
            .saturating_add(self.visited.estimated_bytes())
            .saturating_add(self.shared_clauses.as_ref().map_or(0, |h| h.heap_bytes()))
            .saturating_add(q_bytes)
            .saturating_add(eff_frontier)
            .saturating_add(self.buffered_region_bytes.0.load(Ordering::Relaxed))
            .saturating_add(recycled_sum)
            .saturating_add(extra_sink)
    }

    #[inline]
    fn estimated_memory_bytes(&self, extra_sink: usize) -> usize {
        let (q_bytes, frontier_heap) = self.pool.exact_frontier_bytes();
        let eff_frontier = frontier_heap.max(self.warm_page_tracker.load(Ordering::Relaxed));
        let ws_sum: usize = self.worker_ws_bytes.iter().fold(0usize, |acc, a| {
            acc.saturating_add(a.0.load(Ordering::Relaxed))
        });
        let recycled_sum: usize = self.worker_recycled.iter().fold(0usize, |acc, r| {
            acc.saturating_add(r.0.bytes.load(Ordering::Relaxed))
        });
        self.base_overhead_bytes
            .saturating_add(ws_sum)
            .saturating_add(self.visited.estimated_bytes())
            .saturating_add(self.shared_clauses.as_ref().map_or(0, |h| h.heap_bytes()))
            .saturating_add(q_bytes)
            .saturating_add(eff_frontier)
            .saturating_add(self.buffered_region_bytes.0.load(Ordering::Relaxed))
            .saturating_add(recycled_sum)
            .saturating_add(extra_sink)
    }

    #[inline]
    fn memory_exceeded_worker(&self) -> bool {
        if let Some(max_mem) = self.limits.max_memory_bytes {
            let used = self.estimated_memory_bytes(self.sink_bytes.0.load(Ordering::Relaxed));
            return used > max_mem;
        }
        false
    }

    #[inline]
    fn return_recycled_batch(&self, mut batch: RegionBatchBuf) {
        batch.used = 0;
        if self
            .limits
            .max_memory_bytes
            .is_some_and(|lim| lim < 2 * 1024 * 1024)
        {
            return;
        }
        let track_mem = self.limits.max_memory_bytes.is_some();
        let owner = batch.owner_id;
        if track_mem {
            debug_assert_eq!(batch.cap_bytes, batch.current_bytes());
        }
        let b_cap = batch.cap_bytes;
        if let Some(slot) = self.worker_recycled.get(owner) {
            let rp = &slot.0;
            if let Ok(mut pool) = rp.pool.lock() {
                if pool.len() < MAX_RECYCLED_BATCHES_PER_WORKER {
                    pool.push(batch);
                    if track_mem {
                        let old_b = rp.bytes.load(Ordering::Relaxed);
                        let new_b = old_b.saturating_add(b_cap);
                        rp.bytes.store(new_b, Ordering::Relaxed);
                        atomic_apply_delta(&self.total_recycled_bytes.0, old_b, new_b);
                    }
                }
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn evict_shared_optional_caches(&self) {
        let track_mem = self.limits.max_memory_bytes.is_some();
        for slot in self.worker_recycled.iter() {
            let rp = &slot.0;
            if let Ok(mut pool) = rp.pool.lock() {
                pool.clear();
                pool.shrink_to_fit();
                let old_b = rp.bytes.swap(0, Ordering::Relaxed);
                if track_mem {
                    atomic_apply_delta(&self.total_recycled_bytes.0, old_b, 0);
                }
            }
        }
        self.pool.evict_all_deques(self.r_cut);
    }
}

struct WorkerPanicGuard<'s, 'a, 'raw> {
    shared: &'s MtShared<'a, 'raw>,
    armed: bool,
}

impl<'s, 'a, 'raw> Drop for WorkerPanicGuard<'s, 'a, 'raw> {
    fn drop(&mut self) {
        if self.armed {
            self.shared.record_abort(SolveStatus::NumericalError {
                reason: "MT worker panicked unexpectedly".to_string(),
            });
        }
    }
}

struct MainPanicGuard<'s, 'a, 'raw> {
    shared: &'s MtShared<'a, 'raw>,
    armed: bool,
}

impl<'s, 'a, 'raw> Drop for MainPanicGuard<'s, 'a, 'raw> {
    fn drop(&mut self) {
        if self.armed {
            self.shared.record_abort(SolveStatus::NumericalError {
                reason: "MT main thread panicked unexpectedly".to_string(),
            });
        }
    }
}

struct MtWorker<'s, 'a, 'raw> {
    worker_id: usize,
    steal_cursor: usize,
    shared: &'s MtShared<'a, 'raw>,
    kkt_ws: KktWorkspace,
    minrep_ws: MinrepWorkspace,
    online_ws: OnlineWorkspace,
    visited_l1: LocalVisitedL1,
    diag: SolveDiagnostics,
    prof: PhaseProfiler,
    idx_buf: Vec<usize>,
    orbit_scratch: OrbitScratch,
    pending_children: Vec<StackEntry>,
    pending_children_heap_bytes: usize,
    cached_global_frontier_b: usize,
    cached_high_mem_pressure: bool,
    local_recycled: Vec<RegionBatchBuf>,
    out_batch: RegionBatchBuf,
    tx: mpsc::SyncSender<RegionBatchBuf>,
    local_pops: u32,
    last_reported_ws_bytes: usize,
    last_reported_out_batch_bytes: usize,
}

impl<'s, 'a, 'raw> GraphBackend<'a, 'raw> for MtWorker<'s, 'a, 'raw> {
    #[inline]
    fn params(&self) -> GraphParams<'a, 'raw> {
        GraphParams {
            prob: self.shared.prob,
            online: self.shared.online,
            sym: self.shared.sym,
            r_cut: self.shared.r_cut,
            compute_primal_laws: self.shared.compute_primal_laws,
            is_psd_or_lp: self.shared.is_psd_or_lp,
            deadline: self.shared.deadline,
        }
    }

    #[inline]
    fn orig_to_ineq(&self) -> &[usize] {
        &self.shared.orig_to_ineq
    }

    #[inline]
    fn scratch(&mut self) -> BackendScratch<'_> {
        BackendScratch {
            kkt_ws: &mut self.kkt_ws,
            minrep_ws: &mut self.minrep_ws,
            online_ws: &mut self.online_ws,
            diag: &mut self.diag,
            prof: &mut self.prof,
            idx_buf: &mut self.idx_buf,
        }
    }

    #[inline]
    fn is_stop_requested(&self) -> bool {
        self.shared.pool.is_stopped()
    }

    #[inline]
    fn check_periodic_limits(&mut self) -> Result<(), SolveStatus> {
        if self.shared.time_exceeded() {
            self.shared.record_abort(SolveStatus::TimeLimitReached);
            return Err(SolveStatus::TimeLimitReached);
        }
        if let Some(max_mem) = self.shared.limits.max_memory_bytes {
            let sink_b = self.shared.sink_bytes.0.load(Ordering::Relaxed);
            let fast_est = self.shared.estimated_memory_bytes_fast(sink_b);
            self.cached_high_mem_pressure = is_high_mem_pressure(fast_est, max_mem);
            let fast_ub = fast_est.saturating_add(self.shared.mem_drift_ub);
            if fast_ub <= max_mem {
                self.sync_worker_ws_bytes(false);
            } else {
                self.sync_worker_ws_bytes(true);
                if self.shared.memory_exceeded_worker() {
                    self.evict_local_and_shared_caches();
                    if self.shared.memory_exceeded_worker() {
                        self.shared.record_abort(SolveStatus::MemoryLimitReached);
                        return Err(SolveStatus::MemoryLimitReached);
                    }
                }
            }
        }
        Ok(())
    }

    #[inline(always)]
    fn is_high_mem_pressure(&self) -> bool {
        self.cached_high_mem_pressure
    }

    #[inline(always)]
    fn visited_has_l1(&self) -> bool {
        self.visited_l1.is_enabled()
    }

    #[inline(always)]
    fn visited_get_l1(&self, key: &ActiveSetKey, hash: u64) -> Option<VisitedEntry> {
        self.visited_l1.get(key, hash)
    }

    #[inline]
    fn visited_get_raw(&self, key: &ActiveSetKey, hash: u64) -> Option<VisitedEntry> {
        get_shared_visited_with_l1(&self.shared.visited, &self.visited_l1, key, hash)
    }

    #[inline]
    fn visited_get_raw_dyn(&self, words: &[u64], hash: u64) -> Option<VisitedEntry> {
        self.shared.visited.get_raw_dyn_words_with_hash(words, hash)
    }

    fn visited_claim_unless_licq(
        &mut self,
        key: &ActiveSetKey,
        hash: u64,
        skip_write_licq: bool,
        skip_write_clause: bool,
    ) -> Result<ClaimOutcome, SolveStatus> {
        claim_shared_visited_unless_licq(
            &self.shared.visited,
            &self.visited_l1,
            &self.shared.pool,
            &mut self.kkt_ws,
            key,
            hash,
            skip_write_licq,
            skip_write_clause,
            self.shared.deadline,
            false,
        )
    }

    #[inline]
    fn visited_finish(&mut self, key: ActiveSetKey, hash: u64, state: CellState) {
        self.visited_l1
            .insert_finalized(&key, hash, VisitedEntry(state as u8));
        self.shared.visited.finalize_with_hash(key, hash, state);
    }

    #[inline]
    fn enqueue_child(&mut self, pending: PendingEntry, first_hint: Option<EntryFacetHint>) {
        let worker_q_b = self
            .shared
            .pool
            .worker_heap_bytes(self.worker_id)
            .saturating_add(self.pending_children_heap_bytes);
        let worker_q_len = self
            .shared
            .pool
            .worker_len(self.worker_id)
            .saturating_add(self.pending_children.len());
        let budget = compute_mt_enqueue_budget(
            pending.used_tier2(),
            worker_q_b,
            worker_q_len,
            WORKER_FRONTIER_CACHE_CAP_BYTES,
            self.cached_global_frontier_b,
            self.pending_children_heap_bytes,
            self.shared.pool.global_frontier_hard,
            self.shared.warm_global_hard,
            self.cached_high_mem_pressure,
            self.shared.pool.local_frontier_cap_only,
            self.shared.limits.max_memory_bytes,
            Some(262_144),
        );
        let (entry, eb) = pending.into_stack_entry(first_hint, budget, &mut self.kkt_ws);
        if eb > 0 {
            self.pending_children_heap_bytes = self.pending_children_heap_bytes.saturating_add(eb);
        }
        self.pending_children.push(entry);
        let p_len = self.pending_children.len();
        if p_len >= CHILD_FLUSH_BATCH || (p_len >= 2 && self.shared.pool.has_sleeping_workers()) {
            self.flush_pending_children();
        }
    }

    fn emit_prepared_regions(&mut self, batch: Vec<PreparedRegion>) -> Result<(), SolveStatus> {
        let track_mem = self.shared.limits.max_memory_bytes.is_some();
        for prep in batch {
            self.out_batch.push_owned(track_mem, prep);
            if self.out_batch.used >= OUT_BATCH_REGIONS {
                if !self.flush_out_buf() {
                    return Err(SolveStatus::RegionLimitReached);
                }
            } else if track_mem
                && self
                    .out_batch
                    .cap_bytes
                    .abs_diff(self.last_reported_out_batch_bytes)
                    >= self.shared.ws_delta_thresh
            {
                self.sync_worker_ws_bytes(false);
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
        let shared = self.shared;
        let track_mem = shared.limits.max_memory_bytes.is_some();
        if shared.sym.is_some() {
            let t_law = self.prof.start();
            let (mut flushed_abort, mut flushed_any) = (false, false);
            let (out_batch, local_recycled, tx, worker_id) = (
                &mut self.out_batch,
                &mut self.local_recycled,
                &self.tx,
                self.worker_id,
            );
            let res = for_each_prepared_orbit_member(
                shared.prob,
                shared.sym,
                shared.compute_primal_laws,
                sys,
                center,
                radius,
                r_lower_64,
                is_radius_lower_bound,
                shared.r_cut,
                facets,
                shared.deadline,
                false,
                &mut self.kkt_ws,
                &mut self.idx_buf,
                &mut self.orbit_scratch,
                |member| {
                    let mut quant_res = Ok(());
                    out_batch.push_slot_in_place(track_mem, |slot| {
                        fill_prepared_region_in_place(
                            slot,
                            shared.prob,
                            shared.compute_primal_laws,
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
                        if !shared.prob.is_zero_theta_center {
                            quant_res = crate::graph::audit_exported_hrep_quantization(
                                shared.prob,
                                &slot.a_norm,
                                &slot.b_norm,
                                &slot.a_orig,
                                &slot.b_orig,
                                member.radius,
                                shared.r_cut,
                            );
                        }
                        slot.ambiguous_radius_kept = member.ambiguous_radius_kept;
                    });
                    quant_res?;
                    if out_batch.used >= OUT_BATCH_REGIONS {
                        flushed_any = true;
                        if !send_out_batch(shared, worker_id, out_batch, local_recycled, tx) {
                            flushed_abort = true;
                            return Err(SolveStatus::RegionLimitReached);
                        }
                    }
                    Ok(())
                },
            );
            self.prof.stop(PhaseBucket::ExpLaw, t_law);
            if track_mem
                && !flushed_abort
                && (flushed_any
                    || self
                        .out_batch
                        .cap_bytes
                        .abs_diff(self.last_reported_out_batch_bytes)
                        >= shared.ws_delta_thresh)
            {
                self.sync_worker_ws_bytes(flushed_any);
            }
            return res;
        }

        let t_law = self.prof.start();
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
        let n_facets = facets.len();
        let p_eff = shared.prob.p_eff;
        let mut quant_res = Ok(());
        self.out_batch.push_slot_in_place(track_mem, |slot| {
            fill_prepared_region_in_place(
                slot,
                shared.prob,
                shared.compute_primal_laws,
                &sys.active_ineq,
                None,
                &facets.normals[..n_facets * p_eff],
                &facets.rhs[..n_facets],
                center,
                radius,
                &sys.f_z_red,
                &sys.g_z_red,
                flags,
            );
            if !shared.prob.is_zero_theta_center {
                quant_res = crate::graph::audit_exported_hrep_quantization(
                    shared.prob,
                    &slot.a_norm,
                    &slot.b_norm,
                    &slot.a_orig,
                    &slot.b_orig,
                    radius,
                    shared.r_cut,
                );
            }
            slot.ambiguous_radius_kept = sys.ambiguous_radius_kept;
        });
        self.prof.stop(PhaseBucket::ExpLaw, t_law);
        quant_res?;

        if self.out_batch.used >= OUT_BATCH_REGIONS {
            if !self.flush_out_buf() {
                return Err(SolveStatus::RegionLimitReached);
            }
        } else if track_mem
            && self
                .out_batch
                .cap_bytes
                .abs_diff(self.last_reported_out_batch_bytes)
                >= shared.ws_delta_thresh
        {
            self.sync_worker_ws_bytes(false);
        }
        Ok(())
    }
}

fn send_out_batch(
    shared: &MtShared<'_, '_>,
    worker_id: usize,
    out_batch: &mut RegionBatchBuf,
    local_recycled: &mut Vec<RegionBatchBuf>,
    tx: &mpsc::SyncSender<RegionBatchBuf>,
) -> bool {
    let track_mem = shared.limits.max_memory_bytes.is_some();
    let next_buf = take_recycled_batch_from(shared, worker_id, local_recycled);
    let send_buf = std::mem::replace(out_batch, next_buf);
    let send_b = if track_mem {
        debug_assert_eq!(send_buf.cap_bytes, send_buf.current_bytes());
        let b = send_buf.cap_bytes;
        shared
            .buffered_region_bytes
            .0
            .fetch_add(b, Ordering::Relaxed);
        b
    } else {
        0
    };
    if tx.send(send_buf).is_err() {
        if track_mem {
            atomic_saturating_sub(&shared.buffered_region_bytes.0, send_b);
        }
        return false;
    }
    true
}

fn take_recycled_batch_from(
    shared: &MtShared<'_, '_>,
    worker_id: usize,
    local_recycled: &mut Vec<RegionBatchBuf>,
) -> RegionBatchBuf {
    let track_mem = shared.limits.max_memory_bytes.is_some();
    if let Some(mut b) = local_recycled.pop() {
        b.used = 0;
        return b;
    }
    let rp = &shared.worker_recycled[worker_id].0;
    if track_mem {
        let popped = if let Ok(mut pool) = rp.pool.lock() {
            if let Some(mut b) = pool.pop() {
                let old_b = rp.bytes.load(Ordering::Relaxed);
                let rem_bytes = old_b.saturating_sub(b.cap_bytes);
                rp.bytes.store(rem_bytes, Ordering::Relaxed);
                atomic_apply_delta(&shared.total_recycled_bytes.0, old_b, rem_bytes);
                b.used = 0;
                Some(b)
            } else {
                let old_b = rp.bytes.swap(0, Ordering::Relaxed);
                atomic_apply_delta(&shared.total_recycled_bytes.0, old_b, 0);
                None
            }
        } else {
            None
        };
        if let Some(b) = popped {
            return b;
        }
    } else {
        if let Ok(mut pool) = rp.pool.lock() {
            if !pool.is_empty() {
                local_recycled.append(&mut *pool);
            }
        }
        if let Some(mut b) = local_recycled.pop() {
            b.used = 0;
            return b;
        }
    }
    RegionBatchBuf::with_slot_capacity(worker_id, OUT_BATCH_REGIONS)
}

impl<'s, 'a, 'raw> MtWorker<'s, 'a, 'raw> {
    #[inline]
    fn sync_worker_ws_bytes(&mut self, force: bool) {
        let local_rec_b: usize = self
            .local_recycled
            .iter()
            .fold(0usize, |acc, b| acc.saturating_add(b.cap_bytes));
        let ws_b = self
            .kkt_ws
            .memory_bytes()
            .saturating_add(self.minrep_ws.memory_bytes())
            .saturating_add(self.visited_l1.memory_bytes())
            .saturating_add(self.orbit_scratch.memory_bytes())
            .saturating_add(self.pending_children_heap_bytes)
            .saturating_add(local_rec_b)
            .saturating_add(self.out_batch.cap_bytes);
        let prev = self.last_reported_ws_bytes;
        if force || ws_b.abs_diff(prev) >= self.shared.ws_delta_thresh {
            self.shared.worker_ws_bytes[self.worker_id]
                .0
                .store(ws_b, Ordering::Relaxed);
            atomic_apply_delta(&self.shared.total_worker_ws_bytes.0, prev, ws_b);
            self.last_reported_ws_bytes = ws_b;
            self.last_reported_out_batch_bytes = self.out_batch.cap_bytes;
        }
    }

    #[cold]
    #[inline(never)]
    fn evict_local_and_shared_caches(&mut self) {
        self.kkt_ws.evict_optional_caches();
        self.visited_l1.evict();
        self.orbit_scratch.clear_and_shrink();
        self.local_recycled.clear();
        self.local_recycled.shrink_to_fit();
        if self.out_batch.used == 0 {
            self.out_batch.slots.clear();
            self.out_batch.slots.shrink_to_fit();
            self.out_batch.cap_bytes = 0;
        }
        let mut freed_local = 0usize;
        for entry in &mut self.pending_children {
            freed_local =
                freed_local.saturating_add(evict_entry_optional_caches(entry, self.shared.r_cut));
        }
        if freed_local > 0 {
            self.pending_children_heap_bytes =
                self.pending_children_heap_bytes.saturating_sub(freed_local);
        }
        self.shared.evict_shared_optional_caches();
        if self.shared.pool.tracks_dq_total() {
            self.cached_global_frontier_b = self
                .shared
                .pool
                .sum_deque_heap_bytes()
                .max(self.shared.warm_page_tracker.load(Ordering::Relaxed));
        }
        self.sync_worker_ws_bytes(true);
        if let Some(max_mem) = self.shared.limits.max_memory_bytes {
            let sink_b = self.shared.sink_bytes.0.load(Ordering::Relaxed);
            self.cached_high_mem_pressure =
                is_high_mem_pressure(self.shared.estimated_memory_bytes_fast(sink_b), max_mem);
        }
    }

    #[inline]
    fn flush_pending_clauses(&mut self) {
        flush_pending_clauses_to_hub(&mut self.kkt_ws, self.shared.shared_clauses.as_ref());
    }

    fn flush_pending_children(&mut self) {
        self.flush_pending_clauses();
        let moved_b = std::mem::replace(&mut self.pending_children_heap_bytes, 0);
        if let Some(new_global) = self.shared.pool.flush_worker_pending(
            self.worker_id,
            &mut self.pending_children,
            moved_b,
            self.shared.r_cut,
        ) {
            self.cached_global_frontier_b =
                new_global.max(self.shared.warm_page_tracker.load(Ordering::Relaxed));
            if let Some(max_mem) = self.shared.limits.max_memory_bytes {
                let sink_b = self.shared.sink_bytes.0.load(Ordering::Relaxed);
                self.cached_high_mem_pressure =
                    is_high_mem_pressure(self.shared.estimated_memory_bytes_fast(sink_b), max_mem);
            }
        }
    }

    /// Send buffered `PreparedRegion`s to the main thread; returns `false` if channel closed.
    fn flush_out_buf(&mut self) -> bool {
        if self.out_batch.used == 0 {
            return true;
        }
        let ok = send_out_batch(
            self.shared,
            self.worker_id,
            &mut self.out_batch,
            &mut self.local_recycled,
            &self.tx,
        );
        if ok && self.shared.limits.max_memory_bytes.is_some() {
            self.sync_worker_ws_bytes(false);
        }
        ok
    }

    fn pop_or_steal(&mut self) -> Option<StackEntry> {
        debug_assert!(self.pending_children.is_empty());
        loop {
            match self.shared.pool.try_pop_fast_or_local(
                self.worker_id,
                &mut self.steal_cursor,
                &mut self.local_pops,
                self.shared.deadline,
            ) {
                PopAttempt::Entry(e) => return Some(e),
                PopAttempt::Stopped => return None,
                PopAttempt::NeedIdleFlush => {}
            }
            self.flush_pending_clauses();
            if !self.flush_out_buf() {
                if !self.shared.pool.is_stopped() {
                    self.shared.record_abort(SolveStatus::RegionLimitReached);
                }
                return None;
            }
            match self
                .shared
                .pool
                .try_steal_any_or_sleep(self.worker_id, &mut self.steal_cursor)
            {
                Some(Some(e)) => return Some(e),
                Some(None) => continue,
                None => return None,
            }
        }
    }

    fn run(mut self) -> (SolveDiagnostics, PhaseStats) {
        let t_solve = self.prof.start_solve();
        while let Some(entry) = self.pop_or_steal() {
            let res = process_popped_entry(&mut self, entry);
            if let Err(st) = res {
                if !self.shared.pool.is_stopped() {
                    self.shared.record_abort(st);
                }
                self.pending_children.clear();
                self.pending_children_heap_bytes = 0;
                break;
            }
            if self.shared.pool.is_stopped() {
                self.pending_children.clear();
                self.pending_children_heap_bytes = 0;
                break;
            }
            self.flush_pending_children();
        }
        if self.shared.pool.is_stopped() {
            // Parallel per-worker frontier teardown on stop/abort to avoid serial cross-arena drop
            // tail on the main thread while keeping `total_frontier_*` counters exact.
            self.kkt_ws.seal_warm_pages();
            self.pending_children.clear();
            self.pending_children_heap_bytes = 0;
            self.shared.pool.clear_worker_deque_on_stop(self.worker_id);
        }
        self.flush_pending_clauses();
        let _ = self.flush_out_buf();
        self.prof.stop_solve(t_solve);
        self.diag.n_lp_calls += self.kkt_ws.cheb_scratch.n_lp_calls;
        self.diag.n_ambiguous_radius_thin += self.kkt_ws.n_ambiguous_radius_thin;
        (self.diag, self.prof.stats())
    }
}

/// Run multi-threaded work-stealing exploration after lazy `1T -> MT` escalation.
/// Returns `(run_result, merged_diag, merged_pstats, shared_visited_bytes)`.
pub(crate) fn run_exploration_mt(
    mut ctx: ExplorationCtx<'_, '_>,
    n_threads: usize,
    sink: &mut dyn RegionSink,
) -> (Result<(), SolveStatus>, SolveDiagnostics, PhaseStats, usize) {
    let n_threads = n_threads.max(2);
    let init_frontier_len = ctx.frontier_len();
    let prob = ctx.prob;
    let limits = ctx.limits;
    let deadline = ctx.deadline;
    let base_overhead_bytes = ctx.base_overhead_bytes;
    let init_out_batch_bytes =
        OUT_BATCH_REGIONS.saturating_mul(std::mem::size_of::<PreparedRegion>());
    let init_per_worker_ws = ctx
        .kkt_ws
        .memory_bytes()
        .saturating_add(ctx.minrep_ws.memory_bytes())
        .saturating_add(init_out_batch_bytes);
    let worker_ws_bytes: Box<[CachePadded<AtomicUsize>]> = (0..n_threads)
        .map(|_| CachePadded(AtomicUsize::new(init_per_worker_ws)))
        .collect::<Vec<_>>()
        .into_boxed_slice();
    let mut total_diag = ctx.diag;
    let mut total_pstats = ctx.prof.stats();

    let shared_visited =
        SharedVisited::from_local_for_threads(ctx.visited, n_threads, limits.max_memory_bytes);
    let global_frontier_hard =
        compute_global_frontier_hard(n_threads, limits.max_memory_bytes, 2, true);
    let warm_global_hard = limits.max_memory_bytes.map_or(global_frontier_hard, |lim| {
        compute_warm_global_hard(n_threads, lim)
    });
    let (local_frontier_cap_only, track_dq_total, ws_delta_thresh, dq_delta_thresh, mem_drift_ub) =
        compute_mem_tracking_thresholds(n_threads, global_frontier_hard, limits.max_memory_bytes);
    let track_mem = limits.max_memory_bytes.is_some();
    let (pool, initial_frontier_bytes) = StealPool::from_queues(
        ctx.fast_q,
        ctx.cold_q,
        n_threads,
        32,
        global_frontier_hard,
        local_frontier_cap_only,
        track_mem,
        track_dq_total,
        dq_delta_thresh,
    );

    let mut w0_kkt = ctx.kkt_ws;
    let shared_precomp_bytes = w0_kkt.shared_precomp_bytes();
    let base_overhead_bytes = base_overhead_bytes.saturating_add(shared_precomp_bytes);
    if (1..=MAX_COMPACT_LICQ_M).contains(&prob.m_ineq) {
        let shared_licq = Arc::new(SharedLicqCircuits::from_seed(
            prob.m_ineq,
            &w0_kkt.cache.licq_circuits64,
            &w0_kkt.cache.licq_circuits_compact,
        ));
        let seed_len = shared_licq.len_hint();
        w0_kkt.attach_shared_licq(shared_licq, seed_len);
    }
    let shared_clauses = if w0_kkt.cache.clause_cache.is_enabled() {
        let hub = Arc::new(SharedClauseHub::from_local(&w0_kkt.cache.clause_cache));
        let seed_clause_len = hub.len_hint();
        w0_kkt.attach_shared_clauses(Arc::clone(&hub), seed_clause_len);
        Some(hub)
    } else {
        None
    };
    let warm_page_tracker = ctx.warm_page_tracker;
    w0_kkt.set_warm_page_cap_for_mem_limit(limits.max_memory_bytes);
    w0_kkt.attach_warm_page_tracker(Some(Arc::clone(&warm_page_tracker)));
    let worker_kkt_template = w0_kkt.clone_for_worker();
    let worker_recycled: Box<[CachePadded<WorkerRecyclePool>]> = (0..n_threads)
        .map(|_| {
            CachePadded(WorkerRecyclePool {
                pool: Mutex::new(Vec::with_capacity(MAX_RECYCLED_BATCHES_PER_WORKER)),
                bytes: AtomicUsize::new(0),
            })
        })
        .collect::<Vec<_>>()
        .into_boxed_slice();
    let initial_worker_ws_sum = n_threads.saturating_mul(init_per_worker_ws);

    let shared = MtShared {
        prob,
        online: ctx.online,
        sym: ctx.sym,
        orig_to_ineq: ctx.orig_to_ineq,
        r_cut: ctx.r_cut,
        compute_primal_laws: ctx.compute_primal_laws,
        is_psd_or_lp: ctx.is_psd_or_lp,
        limits,
        deadline,
        base_overhead_bytes,
        warm_global_hard,
        ws_delta_thresh,
        mem_drift_ub,
        worker_ws_bytes,
        total_worker_ws_bytes: CachePadded(AtomicIsize::new(initial_worker_ws_sum as isize)),
        visited: shared_visited,
        shared_clauses,
        pool,
        warm_page_tracker,
        buffered_region_bytes: CachePadded(AtomicUsize::new(0)),
        worker_recycled,
        total_recycled_bytes: CachePadded(AtomicIsize::new(0)),
        sink_bytes: CachePadded(AtomicUsize::new(if track_mem {
            sink.current_bytes()
        } else {
            0
        })),
    };

    let chan_cap = if limits
        .max_memory_bytes
        .is_some_and(|lim| lim <= 16 * 1024 * 1024)
    {
        n_threads.saturating_mul(2).min(32)
    } else {
        n_threads.saturating_mul(6).max(16)
    };
    let (tx, rx) = mpsc::sync_channel::<RegionBatchBuf>(chan_cap);
    let mut main_prof = PhaseProfiler::new();
    let mut main_err: Option<SolveStatus> = None;

    if !ctx.k_box_attempted && prob.p_eff >= 3 && init_frontier_len >= 16 {
        ctx.minrep_ws.k_box =
            crate::presolve::compute_certified_k_box_with_deadline(prob, deadline);
        ctx.k_box_attempted = true;
    }
    let k_box = ctx.minrep_ws.k_box;
    let mut w0_kkt_opt = Some(w0_kkt);
    let mut w0_mr_opt = Some(ctx.minrep_ws);
    let mut w0_on_opt = Some(ctx.online_ws);

    let worker_results: Vec<(SolveDiagnostics, PhaseStats)> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(n_threads);
        for worker_id in 0..n_threads {
            let tx_w = tx.clone();
            let shared_ref = &shared;
            let mut kkt_ws = w0_kkt_opt
                .take()
                .unwrap_or_else(|| worker_kkt_template.clone_for_worker());
            kkt_ws.cheb_scratch.set_deadline(shared_ref.deadline);
            let mut minrep_ws = w0_mr_opt.take().unwrap_or_default();
            minrep_ws.k_box = k_box;
            let mut online_ws = w0_on_opt.take().unwrap_or_default();
            online_ws.set_deadline(shared_ref.deadline);

            handles.push(
                std::thread::Builder::new()
                    .stack_size(8 * 1024 * 1024)
                    .spawn_scoped(scope, move || {
                        let mut panic_guard = WorkerPanicGuard {
                            shared: shared_ref,
                            armed: true,
                        };
                        let mut worker = MtWorker {
                            worker_id,
                            steal_cursor: init_cursor(worker_id, n_threads),
                            shared: shared_ref,
                            kkt_ws,
                            minrep_ws,
                            online_ws,
                            visited_l1: LocalVisitedL1::for_m_ineq(
                                shared_ref.prob.m_ineq,
                                shared_ref.limits.max_memory_bytes,
                                n_threads,
                            ),
                            diag: SolveDiagnostics::default(),
                            prof: PhaseProfiler::new(),
                            idx_buf: Vec::with_capacity(shared_ref.prob.n_red.max(8)),
                            orbit_scratch: OrbitScratch::default(),
                            pending_children: Vec::with_capacity(CHILD_FLUSH_BATCH),
                            pending_children_heap_bytes: 0,
                            cached_global_frontier_b: initial_frontier_bytes
                                .max(shared_ref.warm_page_tracker.load(Ordering::Relaxed)),
                            cached_high_mem_pressure: false,
                            local_recycled: Vec::with_capacity(MAX_RECYCLED_BATCHES_PER_WORKER),
                            out_batch: RegionBatchBuf::with_slot_capacity(
                                worker_id,
                                OUT_BATCH_REGIONS,
                            ),
                            tx: tx_w,
                            local_pops: 0,
                            last_reported_ws_bytes: init_per_worker_ws,
                            last_reported_out_batch_bytes: init_out_batch_bytes,
                        };
                        if let Some(max_mem) = shared_ref.limits.max_memory_bytes {
                            worker.sync_worker_ws_bytes(true);
                            let sink_b = shared_ref.sink_bytes.0.load(Ordering::Relaxed);
                            worker.cached_high_mem_pressure = is_high_mem_pressure(
                                shared_ref.estimated_memory_bytes_fast(sink_b),
                                max_mem,
                            );
                        }
                        let res = worker.run();
                        panic_guard.armed = false;
                        res
                    })
                    .expect("spawn empqp worker thread"),
            );
        }
        drop(tx);

        // If `sink.on_region` panics while draining, drop `rx` first (unblocking any worker in
        // `tx.send`) and then drop `main_panic_guard` (setting `stop_flag` + `wake.done` and
        // waking all sleeping workers) so `std::thread::scope` joins cleanly without deadlocking.
        let mut main_panic_guard = MainPanicGuard {
            shared: &shared,
            armed: true,
        };
        let rx = rx;
        let mt_start = Instant::now();
        let mut last_progress_elapsed = Duration::ZERO;
        let progress_enabled =
            sink.live_max_l2().is_some() || std::env::var_os("EMPQP_PROGRESS").is_some();
        let mut drained_batches = 0usize;

        loop {
            if shared.pool.is_stopped() {
                break;
            }
            if shared.time_exceeded() {
                main_err = Some(SolveStatus::TimeLimitReached);
                shared.record_abort(SolveStatus::TimeLimitReached);
                break;
            }
            let batch = if deadline.is_some() {
                match rx.recv_timeout(Duration::from_millis(10)) {
                    Ok(b) => b,
                    Err(mpsc::RecvTimeoutError::Timeout) => continue,
                    Err(mpsc::RecvTimeoutError::Disconnected) => break,
                }
            } else {
                match rx.recv() {
                    Ok(b) => b,
                    Err(mpsc::RecvError) => break,
                }
            };
            let batch_cap_bytes = batch.cap_bytes;
            if shared.pool.is_stopped() {
                if track_mem {
                    atomic_saturating_sub(&shared.buffered_region_bytes.0, batch_cap_bytes);
                }
                break;
            }
            if shared.time_exceeded() {
                if track_mem {
                    atomic_saturating_sub(&shared.buffered_region_bytes.0, batch_cap_bytes);
                }
                main_err = Some(SolveStatus::TimeLimitReached);
                shared.record_abort(SolveStatus::TimeLimitReached);
                break;
            }

            let mut stop_now = false;
            let need_exact_mem_per_region = if let Some(max_mem) = limits.max_memory_bytes {
                let cur_sink = sink.current_bytes();
                shared.sink_bytes.0.store(cur_sink, Ordering::Relaxed);
                let batch_extra = batch.slots[..batch.used]
                    .iter()
                    .fold(cur_sink, |acc, prep| {
                        acc.saturating_add(sink.extra_bytes_per_region(
                            prob.n_orig,
                            prob.p_orig,
                            prep.n_facets,
                        ))
                    });
                shared
                    .estimated_memory_bytes_fast(batch_extra)
                    .saturating_add(shared.mem_drift_ub)
                    > max_mem
            } else {
                false
            };
            for prep in &batch.slots[..batch.used] {
                if let Some(max_reg) = limits.max_regions {
                    if total_diag.n_regions >= max_reg {
                        main_err = Some(SolveStatus::RegionLimitReached);
                        shared.record_abort(SolveStatus::RegionLimitReached);
                        stop_now = true;
                        break;
                    }
                }
                if need_exact_mem_per_region {
                    if let Some(max_mem) = limits.max_memory_bytes {
                        let cur_sink = sink.current_bytes();
                        shared.sink_bytes.0.store(cur_sink, Ordering::Relaxed);
                        let extra = cur_sink.saturating_add(sink.extra_bytes_per_region(
                            prob.n_orig,
                            prob.p_orig,
                            prep.n_facets,
                        ));
                        if shared.estimated_memory_bytes(extra) > max_mem {
                            shared.evict_shared_optional_caches();
                            if shared.estimated_memory_bytes(extra) > max_mem {
                                main_err = Some(SolveStatus::MemoryLimitReached);
                                shared.record_abort(SolveStatus::MemoryLimitReached);
                                stop_now = true;
                                break;
                            }
                        }
                    }
                }

                let view = prep.as_view(total_diag.n_regions);
                let t_emit = main_prof.start();
                let emit_res = sink.on_region(&view);
                main_prof.stop(PhaseBucket::ExpEmit, t_emit);
                match emit_res {
                    Ok(()) => {
                        total_diag.n_regions += 1;
                        if prep.ambiguous_radius_kept {
                            total_diag.n_ambiguous_radius_kept += 1;
                        }
                    }
                    Err(st) => {
                        main_err = Some(st.clone());
                        shared.record_abort(st);
                        stop_now = true;
                        break;
                    }
                }
            }
            if track_mem {
                shared
                    .sink_bytes
                    .0
                    .store(sink.current_bytes(), Ordering::Relaxed);
                atomic_saturating_sub(&shared.buffered_region_bytes.0, batch_cap_bytes);
            }
            if stop_now {
                break;
            }
            drained_batches = drained_batches.wrapping_add(1);
            if progress_enabled && (drained_batches & 15) == 0 {
                let elapsed = mt_start.elapsed();
                if elapsed.saturating_sub(last_progress_elapsed) >= Duration::from_secs(15) {
                    if let Some(l2) = sink.live_max_l2() {
                        eprintln!(
                            "  [progress] n_cr={} max_L2={:.6e} elapsed={:.1}s",
                            total_diag.n_regions,
                            l2,
                            elapsed.as_secs_f64(),
                        );
                    } else {
                        eprintln!(
                            "  [progress] n_cr={} elapsed={:.1}s",
                            total_diag.n_regions,
                            elapsed.as_secs_f64(),
                        );
                    }
                    last_progress_elapsed = elapsed;
                }
            }
            shared.return_recycled_batch(batch);
        }
        drop(rx);
        main_panic_guard.armed = false;

        handles
            .into_iter()
            .map(|h| h.join().expect("empqp-offline MT worker panicked"))
            .collect()
    });

    for (w_diag, w_pstats) in worker_results {
        total_diag.n_candidates_checked += w_diag.n_candidates_checked;
        total_diag.n_lp_calls += w_diag.n_lp_calls;
        total_diag.n_licq += w_diag.n_licq;
        total_diag.n_zero_vol_skipped += w_diag.n_zero_vol_skipped;
        total_diag.n_thin_traversed += w_diag.n_thin_traversed;
        total_diag.n_ambiguous_radius_kept += w_diag.n_ambiguous_radius_kept;
        total_diag.n_ambiguous_radius_thin += w_diag.n_ambiguous_radius_thin;
        total_diag.n_ray_rescues += w_diag.n_ray_rescues;
        total_diag.n_ray_probes += w_diag.n_ray_probes;
        total_diag.inward_probes += w_diag.inward_probes;
        total_diag.n_qr_protected += w_diag.n_qr_protected;
        total_diag.n_eft_ir_calls += w_diag.n_eft_ir_calls;
        total_diag.facet_anchor_lp_fallbacks += w_diag.facet_anchor_lp_fallbacks;
        if w_diag.max_kkt_residual > total_diag.max_kkt_residual {
            total_diag.max_kkt_residual = w_diag.max_kkt_residual;
        }
        total_pstats.merge(&w_pstats);
    }
    let mut main_pstats = main_prof.stats();
    main_pstats.total_solve_cycles = main_pstats.total_cycles();
    total_pstats.merge(&main_pstats);

    let visited_bytes = shared.visited.estimated_bytes();
    let final_err = main_err.or_else(|| shared.pool.into_abort_status());
    let run_res = match final_err {
        Some(st) => Err(st),
        None => Ok(()),
    };
    (run_res, total_diag, total_pstats, visited_bytes)
}
