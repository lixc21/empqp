//! Density-adaptive cooperative coarse-leaf domain decomposition for true `O(1)`-memory
//! explicit mpQP / mpLP enumeration over arbitrarily large critical-region partitions.
//!
//! # Mathematical Architecture (Four Pillars + Cooperative Coarse-Leaf MT)
//! 1. **Inflated Exploration Box + Half-Open Ownership Box (`min_w = 200 * r_cut`)**:
//!    Each leaf owns a disjoint axis-aligned box `B_j = prod_d [lb[d], ub[d]]` with NaN-safe
//!    half-open semantics `[lb[d], ub[d])` on interior upper cuts (`ub[d] < 1.0`) and closed
//!    `[lb[d], 1.0]` at `+1.0`. Exploration runs inside the inflated box `B_j^+` expanded by
//!    `eps_pad = min(2 * r_cut, 0.1 * min_d (ub[d] - lb[d]))` (clamped to `[-1, 1]`). Enforcing
//!    `w >= 200 * r_cut` before any 10/90-clamped split guarantees `w_child >= 20 * r_cut` and
//!    `eps_pad == 2 * r_cut` unconditionally across all descendants.
//! 2. **Zero-Overhead Strict-Interior Fast Path + Bit-Deterministic Cross-Cut Slow Path +
//!    Transactional Primal-Degenerate Dedup**:
//!    - *Fast path*: Non-degenerate, unescalated Tier-1 regions with no artificial cut of `B_j^+`
//!      in `minrep(R_A cap B_j^+)` and certified strict interior clearance (`Zero-LP` or 4-pass
//!      sound `f64` FBBT) emit directly with zero canonical LP overhead.
//!    - *Slow path*: Cross-cut / near-cut / QR-protected regions evaluate path-independent
//!      `theta_canon(A)` (`allow_rank1 = false`, fresh `gen = 0`, cold basis, Tier-1 `row_err <= 1e-6`
//!      or MGS/Tier-2). Non-degenerate regions are owned uniquely by `B_j.contains_half_open(&theta_arb)`.
//!      Cross-cut primal-degenerate bases (`is_degen_primal`) use a commit-time transactional dedup
//!      set `degen_emitted` (zero bytes / zero lookups on non-degenerate problems), preventing
//!      multi-triangulation True Gaps across 4+ sided degenerate cones while guaranteeing zero
//!      duplicate active sets and exact `CountOnlySink == FullExplicitSink` parity.
//! 3. **`Z_2` Axis-Flip Symmetry Compatibility**:
//!    For order-2 axis-flip symmetry (`perm_th[d0] == d0 && sign_th[d0] == -1`), the root box is
//!    restricted to `theta[d0] >= 0` (`sym = None` inside leaves), emitting `{R_A}` for
//!    self-symmetric / `theta[d0] == 0` ties and `{R_A, g(R_A)}` for strictly positive orbits.
//! 4. **Cooperative Multi-Threaded Coarse-Leaf Execution + Damped 2-Way Median KD Split**:
//!    When `n_threads >= 2`, a persistent scoped worker pool collaborates on ONE coarse leaf at a
//!    time (sharing the full coarse-leaf `SharedVisited` memory budget `~0.55 * max_mem` across all
//!    threads, with `root_budget == leaf_budget`). Small/medium problems finish at `depth = 0` with
//!    `1.00x` zero duplication and full multi-core throughput; huge 8D/10D problems roll back
//!    transactionally on hitting budget/memory cap and perform damped 2-way median KD splits
//!    (avoiding 8-way slab explosions and keeping tree depth shallow).

use std::collections::{HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicIsize, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::time::{Duration, Instant};

use empqp_core::cheb_lp::PackedChebBasis;
use empqp_core::cpu::fmadd;
use empqp_core::linalg::neumaier_dot;
use empqp_core::lp::{
    solve_chebyshev_ball_lp_with_cert_deadline, CenterVec, ChebStatus, DualSimplexLp, LpStatus,
};
use empqp_core::problem::NormalizedProblem;
use empqp_core::types::{
    ActiveSetKey, LipschitzSummary, OutputMap, ProblemClass, RegionFlags, RegionSink,
    ResourceLimits, SolveDiagnostics, SolveStatus,
};
use empqp_online::{OnlineStatus, OnlineWorkspace};

use crate::engine::{
    estimate_primal_scale_hint, find_feasible_seed_theta, pow2_z_exp_for_box,
    push_scaled_joint_ineq_rows, solve_joint_feasibility_cheb_ball_adaptive,
};
use crate::farkas_clause::SharedClauseHub;
use crate::graph::{
    classify_candidate_with_cover, classify_cheb_result, fill_prepared_region_in_place,
    for_each_prepared_orbit_member, key_from_orig_active_map, key_from_tight_at_raw,
    process_popped_entry, BackendScratch, ClaimOutcome, EnqueueBudget, GraphBackend, GraphParams,
    OnlineRef, OrbitScratch, PendingEntry, PreparedRegion, StackEntry,
};
use crate::kkt::{
    evaluate_canonical_full_domain, polish_region_for_export, ChebWarmCache, KktEvalResult,
    KktSystem, KktWorkspace, PolishExportOutcome, RowKind,
};
use crate::kkt_mgs_qr::{SharedLicqCircuits, MAX_COMPACT_LICQ_M};
use crate::minrep::{
    compute_minrep_recenter_batch_unit_ws, EntryFacetHint, FacetBatch, MinrepWorkspace,
};
use crate::presolve::{compute_certified_k_box_with_deadline, TightParamBox};
use crate::prof::{PhaseBucket, PhaseProfiler, PhaseStats};
use crate::ray_rescue::{compute_dual_scale_orig, extract_caratheodory_licq_keys};
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
use crate::steal_pool::detect_linux_avail_ram_bytes;
use crate::steal_pool::{
    atomic_apply_delta, claim_shared_visited_unless_licq, compute_global_frontier_hard,
    compute_mem_tracking_thresholds, compute_mt_enqueue_budget, compute_warm_global_hard,
    evict_entry_optional_caches, flush_pending_clauses_to_hub, get_shared_visited_with_l1,
    initial_steal_cursor, is_high_mem_pressure, load_nonneg_isize, CachePadded, PopAttempt,
    StealPool, CHILD_FLUSH_BATCH, LARGE_MEM_WARM_THRESH_BYTES, WORKER_FRONTIER_CACHE_CAP_BYTES,
};
use crate::symmetry::SymmetryGroup;
use crate::visited::{
    hash_active_set_key, CellState, LocalVisited, LocalVisitedL1, SharedVisited, VisitedEntry,
};

const MAX_SPLIT_SAMPLES: usize = 4096;
const MIN_OWNED_REGIONS_TO_SPLIT: usize = 2;
const MAX_DECOMP_DEPTH: u16 = 60;
const LEAF_FRONTIER_HARD_BYTES: usize = 16 * 1024 * 1024;
const CANON_CACHE_SHARDS: usize = 64;
const CANON_FLAG_IS_REGION: u8 = 1 << 0;
const CANON_FLAG_DEGEN: u8 = 1 << 1;
const CANON_FLAG_USED_QR: u8 = 1 << 2;
const CANON_FLAG_POLISHED: u8 = 1 << 3;
const CANON_FLAG_AMBIGUOUS_RAD_KEPT: u8 = 1 << 4;

struct CanonCacheEntry {
    rep_key: ActiveSetKey,
    theta_rep: CenterVec,
    radius: f64,
    max_kkt: f64,
    k_active: u32,
    flags: u8,
}

/// Strictly bounded, sharded direct-mapped cross-leaf cache of deterministic full-domain
/// canonical evaluations (`rep_key -> (theta_rep, metadata)`).
///
/// Allocated lazily ONLY after the first box split (`depth >= 1`) and strictly bounded by
/// `<= min(16 MiB, max_mem / 16)` (disabled under `< 2 MiB` caps). Every hit verifies exact
/// `ActiveSetKey` equality, eliminating redundant `evaluate_canonical_full_domain` KKT/LP solves
/// across adjacent sibling leaves with bit-exact deterministic equivalence.
struct SharedCanonCache {
    shards: Box<[Mutex<Box<[Option<CanonCacheEntry>]>>]>,
    slots_mask: usize,
    est_bytes: usize,
}

impl SharedCanonCache {
    /// Allocate a strictly bounded cache when memory is not ultra-tight (`max_memory_bytes > 64 MiB`
    /// or unbounded `--decomp-budget`), eliminating redundant cross-leaf canonical LPs
    /// without crowding `SharedVisited` under 32–64 MiB caps.
    fn new(
        m_ineq: usize,
        p_eff: usize,
        max_memory_bytes: Option<usize>,
        headroom_bytes: Option<usize>,
    ) -> Option<Self> {
        if max_memory_bytes.is_some_and(|m| m <= 64 * 1024 * 1024) {
            return None;
        }
        let budget_b = match headroom_bytes {
            Some(h) if h < 1024 * 1024 => return None,
            Some(h) => (h / 16).min(8 * 1024 * 1024),
            None => 8 * 1024 * 1024,
        };
        let dyn_key_b = if m_ineq > 256 {
            ((m_ineq + 63) >> 6) * 8 + 16
        } else {
            0
        };
        let dyn_th_b = if p_eff > 12 { p_eff * 8 + 16 } else { 0 };
        let slot_b = std::mem::size_of::<Option<CanonCacheEntry>>() + dyn_key_b + dyn_th_b;
        let target_per_shard = budget_b / (CANON_CACHE_SHARDS * slot_b.max(1));
        if target_per_shard < 8 {
            return None;
        }
        let mut per_shard = 8usize;
        while per_shard * 2 <= target_per_shard && per_shard < 4096 {
            per_shard *= 2;
        }
        let est_bytes = CANON_CACHE_SHARDS * per_shard * slot_b;
        let shards = (0..CANON_CACHE_SHARDS)
            .map(|_| {
                Mutex::new(
                    (0..per_shard)
                        .map(|_| None)
                        .collect::<Vec<_>>()
                        .into_boxed_slice(),
                )
            })
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Some(Self {
            shards,
            slots_mask: per_shard - 1,
            est_bytes,
        })
    }

    #[inline]
    fn get(&self, rep_key: &ActiveSetKey) -> Option<(CenterVec, f64, f64, u32, u8)> {
        let h = hash_active_set_key(rep_key);
        let shard_idx = (h as usize) & (CANON_CACHE_SHARDS - 1);
        let slot_idx = ((h >> 16) as usize) & self.slots_mask;
        let guard = self.shards[shard_idx]
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let entry = guard[slot_idx].as_ref()?;
        if entry.rep_key == *rep_key {
            Some((
                entry.theta_rep.clone(),
                entry.radius,
                entry.max_kkt,
                entry.k_active,
                entry.flags,
            ))
        } else {
            None
        }
    }

    #[inline]
    fn put(&self, entry: CanonCacheEntry) {
        let h = hash_active_set_key(&entry.rep_key);
        let shard_idx = (h as usize) & (CANON_CACHE_SHARDS - 1);
        let slot_idx = ((h >> 16) as usize) & self.slots_mask;
        let mut guard = self.shards[shard_idx]
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        // Never downgrade an already-polished entry for the same key.
        if let Some(ref cur) = guard[slot_idx] {
            if cur.rep_key == entry.rep_key
                && (cur.flags & CANON_FLAG_POLISHED) != 0
                && (entry.flags & CANON_FLAG_POLISHED) == 0
            {
                return;
            }
        }
        guard[slot_idx] = Some(entry);
    }
}

/// Detect whether `sym` is a `Z_2` axis-flip symmetry OR contains a verified `Z_2` signed-perm
/// axis-flip involution (`g^2 = id`, `perm_th[d0] == d0 && sign_th[d0] == -1`).
/// Higher-order groups (`|G| > 2`) run with FULL `|G|` symmetry at `depth = 0` and fall back
/// smoothly to their `Z_2` involution subgroup if a budget/memory cap forces box splitting.
#[inline]
pub fn find_z2_axis_flip_dim(sym: &SymmetryGroup) -> Option<usize> {
    sym.extract_z2_axis_flip_subgroup().map(|(_, d0)| d0)
}

/// Tiered per-visited-entry byte estimate matching `SharedVisited` / `LocalVisited` storage tiers:
/// - `m <= 64`: `Bucket64` (`9.14 B/slot` -> `32 B/entry`)
/// - `64 < m <= 128`: inline `Small128` (`18 B/slot` -> `48 B/entry`)
/// - `128 < m <= 256`: inline zero-heap `Small256` (`34 B/slot` -> `80 B/entry`, covering post-grow `77.7 B`)
/// - `m > 256`: `SmallK16`/`SmallK32`/`General(KeyDyn)` (`+16 B` malloc header + heap `Box<[u64]>` -> `128 B/entry`)
#[inline]
pub fn est_visited_entry_bytes(m_ineq: usize) -> usize {
    if m_ineq <= 64 {
        32
    } else if m_ineq <= 128 {
        48
    } else if m_ineq <= 256 {
        80
    } else {
        128
    }
}

/// Coarse-leaf memory ceiling tuned to sharded vs unsharded rehash headroom:
/// - Cooperative MT (`n_threads >= 2`) + O(1) streaming sink (`count_only || lipschitz_only`)
///   uses a 4096-shard `SharedVisited` (`< 0.025%` per-shard rehash spike): `80%` for
///   `m_ineq <= 256` and `75%` for `m_ineq > 256`.
/// - 1T unsharded `LocalVisited` (up to 3x rehash spike) or non-streaming full/boundary sinks keep `55%`.
#[inline]
pub fn compute_leaf_mem_cap(
    max_memory_bytes: usize,
    streaming_o1: bool,
    n_threads: usize,
    m_ineq: usize,
) -> usize {
    let pct: u128 = if streaming_o1 && n_threads >= 2 {
        if m_ineq <= 256 {
            80
        } else {
            75
        }
    } else {
        55
    };
    (((max_memory_bytes as u128).saturating_mul(pct)) / 100).max(1) as usize
}

/// Conservative warmed per-worker workspace footprint in cooperative MT coarse-leaf mode
/// (`leaf_kkt_ws + canon_kkt_ws + leaf_minrep_ws + canon_minrep_ws + scratch`).
#[inline]
fn est_warm_worker_ws_bytes(
    base_prob: &NormalizedProblem<'_>,
    template_kkt: &KktWorkspace,
) -> usize {
    let q = base_prob
        .m_ineq
        .saturating_add(base_prob.k_th_norm)
        .saturating_add(2usize.saturating_mul(base_prob.p_eff));
    let n = base_prob.n_red.max(1);
    let p = base_prob.p_eff.max(1);
    let cold_pair = template_kkt.memory_bytes().saturating_mul(2);
    let warm_bufs = q
        .saturating_mul(p.saturating_add(2))
        .saturating_mul(96)
        .saturating_add(n.saturating_mul(n.saturating_add(p)).saturating_mul(64))
        .saturating_add(192 * 1024);
    cold_pair.saturating_add(warm_bufs)
}

/// Adaptively cap cooperative MT worker count when `max_memory_bytes` is tight so fixed
/// per-worker workspace overhead stays at most half of `leaf_mem_cap`, leaving ample dynamic
/// headroom for `SharedVisited` + frontier splits without prematurely hitting `MemoryLimitReached`.
/// For large budgets (e.g. `>= 16 MiB` / multi-GB), returns `requested_threads` unchanged,
/// preserving full 75%/80% cooperative MT throughput.
#[inline]
pub(crate) fn compute_effective_decomp_threads(
    requested_threads: usize,
    max_memory_bytes: Option<usize>,
    streaming_o1: bool,
    m_ineq: usize,
    shared_precomp_bytes: usize,
    est_per_worker_bytes: usize,
) -> usize {
    let mut eff = requested_threads.max(1);
    let Some(max_mem) = max_memory_bytes.filter(|&m| m > 0) else {
        return eff;
    };
    while eff > 1 {
        let cap = compute_leaf_mem_cap(max_mem, streaming_o1, eff, m_ineq);
        let fixed_ws =
            shared_precomp_bytes.saturating_add(eff.saturating_mul(est_per_worker_bytes));
        if fixed_ws.saturating_mul(2) <= cap {
            break;
        }
        eff -= 1;
    }
    eff
}

/// Default single coarse-leaf visited budget (shared cooperatively across all `n_threads`).
///
/// In auto `--max-mem` mode (`max_memory_bytes = Some(lim > 0)`), returns `usize::MAX` so splits
/// are purely memory-driven against live `leaf_mem_cap` accounting (eliminating premature static
/// entry-count splits). Explicit `--decomp-budget > 0` bypasses this helper untouched.
pub fn compute_auto_decomp_budget(m_ineq: usize, max_memory_bytes: Option<usize>) -> usize {
    if max_memory_bytes.is_some_and(|m| m > 0) {
        return usize::MAX;
    }
    let mem_cap = {
        #[cfg(target_pointer_width = "64")]
        {
            const FOUR_GIB: usize = 4usize * 1024 * 1024 * 1024;
            #[cfg(target_os = "linux")]
            {
                detect_linux_avail_ram_bytes()
                    .map_or(FOUR_GIB, |avail| (avail / 2).max(64 * 1024 * 1024))
            }
            #[cfg(not(target_os = "linux"))]
            {
                FOUR_GIB
            }
        }
        #[cfg(not(target_pointer_width = "64"))]
        {
            512 * 1024 * 1024
        }
    };
    let entry_b = est_visited_entry_bytes(m_ineq).max(1);
    (mem_cap / entry_b).max(1_024)
}

/// Disjoint half-open ownership box `B_j = prod_d [lb[d], ub[d]]` in normalized `[-1, 1]^{p_eff}`.
#[derive(Clone, Debug)]
pub(crate) struct LeafBox {
    pub lb: Box<[f64]>,
    pub ub: Box<[f64]>,
    pub depth: u16,
}

impl LeafBox {
    pub(crate) fn root(p_eff: usize, z2_flip_dim: Option<usize>) -> Self {
        let mut lb = vec![-1.0f64; p_eff];
        let ub = vec![1.0f64; p_eff];
        if let Some(d0) = z2_flip_dim {
            if d0 < p_eff {
                lb[d0] = 0.0;
            }
        }
        Self {
            lb: lb.into_boxed_slice(),
            ub: ub.into_boxed_slice(),
            depth: 0,
        }
    }

    #[inline]
    pub(crate) fn p(&self) -> usize {
        self.lb.len()
    }

    #[inline]
    pub(crate) fn has_any_artificial_cut(&self) -> bool {
        (0..self.p()).any(|d| self.lb[d] > -1.0 || self.ub[d] < 1.0)
    }

    /// Strict NaN-safe half-open ownership predicate: `[lb[d], ub[d])` for interior upper cuts
    /// `ub[d] < 1.0`, closed `[lb[d], 1.0]` at `+1.0`. Guarantees exact pairwise-disjoint partition.
    #[inline]
    pub(crate) fn contains_half_open(&self, theta: &[f64]) -> bool {
        let p = self.p();
        debug_assert_eq!(theta.len(), p);
        for d in 0..p {
            let v = theta[d];
            if !(v >= self.lb[d]) {
                return false;
            }
            if self.ub[d] < 1.0 {
                if !(v < self.ub[d]) {
                    return false;
                }
            } else if !(v <= self.ub[d]) {
                return false;
            }
        }
        true
    }

    /// Leaf-box inflation radius: `eps_pad = min(2 * r_cut, 0.1 * min_d (ub[d] - lb[d]))`.
    #[inline]
    pub(crate) fn eps_pad(&self, r_cut: f64) -> f64 {
        let mut min_w = f64::INFINITY;
        for d in 0..self.p() {
            let w = (self.ub[d] - self.lb[d]).max(0.0);
            if w < min_w {
                min_w = w;
            }
        }
        (2.0 * r_cut).min(0.1 * min_w)
    }

    /// Compute inflated exploration bounds `B_j^+` clamped to `[-1, 1]^p`.
    pub(crate) fn inflated_bounds(&self, r_cut: f64) -> (Vec<f64>, Vec<f64>) {
        let eps = self.eps_pad(r_cut);
        let p = self.p();
        let mut lb_pad = Vec::with_capacity(p);
        let mut ub_pad = Vec::with_capacity(p);
        for d in 0..p {
            let l = if self.lb[d] > -1.0 {
                (self.lb[d] - eps).max(-1.0)
            } else {
                -1.0
            };
            let u = if self.ub[d] < 1.0 {
                (self.ub[d] + eps).min(1.0)
            } else {
                1.0
            };
            lb_pad.push(l);
            ub_pad.push(u);
        }
        (lb_pad, ub_pad)
    }

    /// True if at least one coordinate has width `>= 200 * r_cut`, guaranteeing even a worst-case
    /// 10/90 median split leaves `w_child >= 20 * r_cut => 0.1 * w_child >= 2 * r_cut == eps_pad`.
    #[inline]
    pub(crate) fn can_split(&self, r_cut: f64) -> bool {
        if self.depth >= MAX_DECOMP_DEPTH {
            return false;
        }
        let min_w = 200.0 * r_cut;
        (0..self.p()).any(|d| self.ub[d] - self.lb[d] >= min_w)
    }

    /// Apply inflated exploration box `B_j^+` onto `leaf_prob` by resetting its domain polytope
    /// back to `base_k_th_norm` and appending exact unit-normal axis cuts.
    pub(crate) fn apply_to_prob(
        &self,
        base_prob: &NormalizedProblem<'_>,
        leaf_prob: &mut NormalizedProblem<'_>,
        r_cut: f64,
    ) -> (Vec<f64>, Vec<f64>) {
        let p = base_prob.p_eff;
        let base_k = base_prob.k_th_norm;
        leaf_prob.a_th_norm.truncate(base_k * p);
        leaf_prob.b_th_norm.truncate(base_k);
        leaf_prob.b_th_norm_err.truncate(base_k);

        let (lb_pad, ub_pad) = self.inflated_bounds(r_cut);
        for d in 0..p {
            if lb_pad[d] > -1.0 {
                for j in 0..p {
                    leaf_prob.a_th_norm.push(if j == d { -1.0 } else { 0.0 });
                }
                leaf_prob.b_th_norm.push(-lb_pad[d]);
                leaf_prob.b_th_norm_err.push(0.0);
            }
            if ub_pad[d] < 1.0 {
                for j in 0..p {
                    leaf_prob.a_th_norm.push(if j == d { 1.0 } else { 0.0 });
                }
                leaf_prob.b_th_norm.push(ub_pad[d]);
                leaf_prob.b_th_norm_err.push(0.0);
            }
        }
        leaf_prob.k_th_norm = leaf_prob.b_th_norm.len();
        leaf_prob.a_th_norm_is_unit = if base_k == 0 {
            true
        } else {
            base_prob.a_th_norm_is_unit
        };
        leaf_prob.bump_instance_id();
        (lb_pad, ub_pad)
    }

    /// Build a zero-LP certified `TightParamBox` for `minrep` inside `B_j^+` (intersected with
    /// optional `base_k_box`), accelerating redundancy elimination in sub-boxes.
    pub(crate) fn build_tight_k_box(
        lb_pad: &[f64],
        ub_pad: &[f64],
        base_k_box: Option<&TightParamBox>,
    ) -> Option<TightParamBox> {
        let p = lb_pad.len();
        if !(1..=32).contains(&p) {
            return None;
        }
        let mut lb = [-1.0f64; 32];
        let mut ub = [1.0f64; 32];
        let mut far_box = [false; 64];
        let mut any_tight = false;

        if let Some(bk) = base_k_box {
            if bk.p == p {
                lb[..p].copy_from_slice(&bk.lb[..p]);
                ub[..p].copy_from_slice(&bk.ub[..p]);
                far_box[..2 * p].copy_from_slice(&bk.far_box[..2 * p]);
                any_tight = bk.any_tight;
            }
        }
        for d in 0..p {
            let l_safe = (lb_pad[d] - 1e-7).max(-1.0);
            let u_safe = (ub_pad[d] + 1e-7).min(1.0);
            if l_safe > lb[d] {
                lb[d] = l_safe;
            }
            if u_safe < ub[d] {
                ub[d] = u_safe;
            }
            if ub_pad[d] < 1.0 - 1e-5 {
                far_box[2 * d] = true;
                any_tight = true;
            }
            if lb_pad[d] > -1.0 + 1e-5 {
                far_box[2 * d + 1] = true;
                any_tight = true;
            }
            if lb[d] > -1.0 + 1e-7 || ub[d] < 1.0 - 1e-7 {
                any_tight = true;
            }
            if lb[d] > ub[d] {
                return None;
            }
        }
        any_tight.then_some(TightParamBox {
            p,
            lb,
            ub,
            far_box,
            any_tight,
        })
    }
}

/// Compact DFS task queued when a coarse leaf splits (`< 200 B` for typical `p <= 8`).
struct LeafTask {
    leaf_box: LeafBox,
    seed_key: Option<ActiveSetKey>,
    allow_split: bool,
    budget: usize,
}

#[derive(Clone)]
struct CenterSample {
    center: CenterVec,
    key: ActiveSetKey,
}

/// Constant-memory transactional leaf accumulator for `CountOnlySink`.
#[derive(Clone, Debug)]
struct LeafCountAcc {
    n_regions: usize,
    total_halfspaces: usize,
    total_active: usize,
    min_radius_norm: f64,
    max_radius_norm: f64,
    n_qr_protected: usize,
    n_ambiguous_radius_kept: usize,
}

impl Default for LeafCountAcc {
    fn default() -> Self {
        Self {
            n_regions: 0,
            total_halfspaces: 0,
            total_active: 0,
            min_radius_norm: f64::INFINITY,
            max_radius_norm: 0.0,
            n_qr_protected: 0,
            n_ambiguous_radius_kept: 0,
        }
    }
}

impl LeafCountAcc {
    #[inline]
    fn add_regions(
        &mut self,
        mult: usize,
        n_facets: usize,
        k_active: usize,
        radius_norm: f64,
        used_qr: bool,
        ambiguous_radius_kept: bool,
    ) {
        self.n_regions += mult;
        self.total_halfspaces += mult.saturating_mul(n_facets);
        self.total_active += mult.saturating_mul(k_active);
        if radius_norm < self.min_radius_norm {
            self.min_radius_norm = radius_norm;
        }
        if radius_norm > self.max_radius_norm {
            self.max_radius_norm = radius_norm;
        }
        if used_qr {
            self.n_qr_protected += mult;
        }
        if ambiguous_radius_kept {
            self.n_ambiguous_radius_kept += mult;
        }
    }

    #[inline]
    fn merge_from(&mut self, other: &LeafCountAcc) {
        if other.n_regions == 0 {
            return;
        }
        self.n_regions += other.n_regions;
        self.total_halfspaces += other.total_halfspaces;
        self.total_active += other.total_active;
        if other.min_radius_norm < self.min_radius_norm {
            self.min_radius_norm = other.min_radius_norm;
        }
        if other.max_radius_norm > self.max_radius_norm {
            self.max_radius_norm = other.max_radius_norm;
        }
        self.n_qr_protected += other.n_qr_protected;
        self.n_ambiguous_radius_kept += other.n_ambiguous_radius_kept;
    }
}

/// Constant-memory transactional leaf accumulator for `LipschitzSink` (`O(p + m)` heap total).
#[derive(Clone, Debug, Default)]
struct LeafLipschitzAcc {
    n_regions: usize,
    n_ambiguous_radius_kept: usize,
    max_spectral_norm: f64,
    max_frobenius_norm: f64,
    max_l1_norm: f64,
    max_linf_norm: f64,
    worst_region_idx: Option<usize>,
    worst_cheb_center_orig: Vec<f64>,
    worst_active_set: Vec<u32>,
}

impl LeafLipschitzAcc {
    #[inline]
    fn record_norms_needs_witness(
        &mut self,
        mult: usize,
        spec: f64,
        fro: f64,
        l1: f64,
        linf: f64,
        ambiguous_radius_kept: bool,
    ) -> bool {
        if mult == 0 {
            return false;
        }
        let base_idx = self.n_regions;
        self.n_regions = self.n_regions.saturating_add(mult);
        if ambiguous_radius_kept {
            self.n_ambiguous_radius_kept = self.n_ambiguous_radius_kept.saturating_add(mult);
        }
        self.max_frobenius_norm = crate::sinks::max_propagate_nan(self.max_frobenius_norm, fro);
        self.max_l1_norm = crate::sinks::max_propagate_nan(self.max_l1_norm, l1);
        self.max_linf_norm = crate::sinks::max_propagate_nan(self.max_linf_norm, linf);
        let strictly_better = spec.is_nan() || spec > self.max_spectral_norm;
        let tie_fills =
            !strictly_better && self.worst_region_idx.is_none() && spec >= self.max_spectral_norm;
        if strictly_better || tie_fills {
            self.max_spectral_norm = crate::sinks::max_propagate_nan(self.max_spectral_norm, spec);
            self.worst_region_idx = Some(base_idx);
            true
        } else {
            false
        }
    }

    #[inline]
    fn set_worst_witness(&mut self, center_orig: &[f64], active_set: &[u32]) {
        self.worst_cheb_center_orig.clear();
        self.worst_cheb_center_orig.extend_from_slice(center_orig);
        self.worst_active_set.clear();
        self.worst_active_set.extend_from_slice(active_set);
    }

    #[inline]
    fn merge_from(&mut self, other: &LeafLipschitzAcc) {
        if other.n_regions == 0 {
            return;
        }
        let prev_n = self.n_regions;
        self.n_regions = self.n_regions.saturating_add(other.n_regions);
        self.n_ambiguous_radius_kept = self
            .n_ambiguous_radius_kept
            .saturating_add(other.n_ambiguous_radius_kept);
        self.max_frobenius_norm =
            crate::sinks::max_propagate_nan(self.max_frobenius_norm, other.max_frobenius_norm);
        self.max_l1_norm = crate::sinks::max_propagate_nan(self.max_l1_norm, other.max_l1_norm);
        self.max_linf_norm =
            crate::sinks::max_propagate_nan(self.max_linf_norm, other.max_linf_norm);
        let strictly_better =
            other.max_spectral_norm.is_nan() || other.max_spectral_norm > self.max_spectral_norm;
        let exact_tie = !strictly_better
            && !self.max_spectral_norm.is_nan()
            && other.max_spectral_norm == self.max_spectral_norm;
        let tie_wins = exact_tie
            && (self.worst_region_idx.is_none()
                || (self.worst_cheb_center_orig.is_empty()
                    && !other.worst_cheb_center_orig.is_empty())
                || (!other.worst_cheb_center_orig.is_empty()
                    && other.worst_active_set < self.worst_active_set));
        if strictly_better || tie_wins {
            self.max_spectral_norm =
                crate::sinks::max_propagate_nan(self.max_spectral_norm, other.max_spectral_norm);
            self.worst_region_idx = other.worst_region_idx.map(|i| prev_n.saturating_add(i));
            self.worst_cheb_center_orig.clear();
            self.worst_cheb_center_orig
                .extend_from_slice(&other.worst_cheb_center_orig);
            self.worst_active_set.clear();
            self.worst_active_set
                .extend_from_slice(&other.worst_active_set);
        }
    }

    #[inline]
    fn to_summary(&self) -> LipschitzSummary {
        LipschitzSummary {
            n_regions: self.n_regions,
            max_spectral_norm: self.max_spectral_norm,
            max_frobenius_norm: self.max_frobenius_norm,
            max_l1_norm: self.max_l1_norm,
            max_linf_norm: self.max_linf_norm,
            worst_region_idx: self.worst_region_idx,
            worst_cheb_center_orig: self.worst_cheb_center_orig.clone(),
            worst_active_set: self.worst_active_set.clone(),
        }
    }
}

/// Reusable scratch buffers for zero-allocation O(1)-memory streaming Lipschitz evaluation.
#[derive(Default)]
struct LipschitzScratch {
    f_z_orig: Vec<f64>,
    g_z_orig: Vec<f64>,
    proj_buf: Vec<f64>,
    center_orig: Vec<f64>,
    active_u32: Vec<u32>,
}

impl LipschitzScratch {
    #[inline]
    fn memory_bytes(&self) -> usize {
        (self.f_z_orig.capacity()
            + self.g_z_orig.capacity()
            + self.proj_buf.capacity()
            + self.center_orig.capacity())
            * std::mem::size_of::<f64>()
            + self.active_u32.capacity() * std::mem::size_of::<u32>()
    }

    #[inline]
    fn clear_and_shrink(&mut self) {
        self.f_z_orig = Vec::new();
        self.g_z_orig = Vec::new();
        self.proj_buf = Vec::new();
        self.center_orig = Vec::new();
        self.active_u32 = Vec::new();
    }
}

#[inline]
fn merge_degen_lipschitz(dst: &mut LeafLipschitzAcc, degen_commits: &[LeafDegenCommit]) {
    for dc in degen_commits {
        if let LeafDegenPayload::Lipschitz(ref da) = dc.payload {
            dst.merge_from(da);
        }
    }
}

#[inline]
fn observe_leaf_lipschitz(
    sink: &mut dyn RegionSink,
    acc: &LeafLipschitzAcc,
    degen_commits: &[LeafDegenCommit],
) {
    let mut merged = acc.clone();
    merge_degen_lipschitz(&mut merged, degen_commits);
    if merged.n_regions > 0 {
        let summary = merged.to_summary();
        sink.observe_lipschitz_bound_ex(&summary);
    }
}

#[inline]
fn box_rounded_widths(leaf_box: &LeafBox) -> Vec<f64> {
    (0..leaf_box.p())
        .map(|d| ((leaf_box.ub[d] - leaf_box.lb[d]) * 1000.0).round() / 1000.0)
        .collect()
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn log_split_progress(
    trace_enabled: bool,
    sink: &dyn RegionSink,
    split_num: usize,
    depth: u16,
    visited: usize,
    owned: usize,
    n_cr: usize,
    elapsed_s: f64,
    levels: usize,
    leaf_box: &LeafBox,
) {
    let live_l2 = sink.live_max_l2();
    if !trace_enabled && live_l2.is_none() {
        return;
    }
    let widths = box_rounded_widths(leaf_box);
    if let Some(l2) = live_l2 {
        eprintln!(
            "  [split #{split_num}] depth={depth} visited={visited} owned={owned} n_cr={n_cr} max_L2={l2:.6e} elapsed={elapsed_s:.1}s levels={levels} widths={widths:?}"
        );
    } else {
        eprintln!(
            "  [split #{split_num}] depth={depth} visited={visited} owned={owned} n_cr={n_cr} elapsed={elapsed_s:.1}s levels={levels} widths={widths:?}"
        );
    }
}

#[inline]
fn maybe_log_commit_progress(
    progress_enabled: bool,
    sink: &dyn RegionSink,
    leaves_committed: usize,
    n_cr: usize,
    decomp_start: Instant,
    last_progress: &mut Instant,
) {
    if !progress_enabled {
        return;
    }
    if last_progress.elapsed() >= Duration::from_secs(15) {
        if let Some(l2) = sink.live_max_l2() {
            eprintln!(
                "  [progress] leaves={leaves_committed} n_cr={n_cr} max_L2={l2:.6e} elapsed={:.1}s",
                decomp_start.elapsed().as_secs_f64()
            );
        } else {
            eprintln!(
                "  [progress] leaves={leaves_committed} n_cr={n_cr} elapsed={:.1}s",
                decomp_start.elapsed().as_secs_f64()
            );
        }
        *last_progress = Instant::now();
    }
}

enum LeafDegenPayload {
    Count {
        mult: usize,
        n_facets: usize,
        k_active: usize,
        radius: f64,
        used_qr: bool,
        ambiguous_radius_kept: bool,
    },
    Lipschitz(LeafLipschitzAcc),
    Regions(Vec<PreparedRegion>),
}

struct LeafDegenCommit {
    canon_key: ActiveSetKey,
    payload: LeafDegenPayload,
}

struct LeafCommit {
    count: LeafCountAcc,
    lipschitz: LeafLipschitzAcc,
    regions: Vec<PreparedRegion>,
    degen_commits: Vec<LeafDegenCommit>,
    count_only: bool,
    lipschitz_only: bool,
}

impl std::fmt::Debug for LeafCommit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LeafCommit")
            .field("count_only", &self.count_only)
            .field("lipschitz_only", &self.lipschitz_only)
            .field("n_count", &self.count.n_regions)
            .field("n_lipschitz", &self.lipschitz.n_regions)
            .field("n_regions", &self.regions.len())
            .field("n_degen", &self.degen_commits.len())
            .finish()
    }
}

/// Returns `true` iff splitting on memory pressure can productively shrink leaf dynamic memory
/// rather than thrashing against fixed workspace overhead or high-dimensional boundary halos.
#[inline]
fn can_split_on_mem_pressure(
    allow_split: bool,
    vlen: usize,
    owned_num: usize,
    region_cells: usize,
    dyn_bytes: usize,
    max_mem: usize,
    p_eff: usize,
) -> bool {
    if !allow_split || vlen < 64 || owned_num < MIN_OWNED_REGIONS_TO_SPLIT {
        return false;
    }
    if dyn_bytes.saturating_mul(4) < max_mem {
        return false;
    }
    let min_owned_pct = if p_eff >= 5 { 12usize } else { 8usize };
    let denom = region_cells.max(1);
    owned_num.saturating_mul(100) >= denom.saturating_mul(min_owned_pct)
}

/// Damped split-gating & fanout policy shared identically by 1T and cooperative MT coarse-leaf runs.
///
/// Caps multi-axis fanout at 2 levels (`<= 4` children) to prevent high-dimensional orthant
/// over-splitting while still accelerating dense interior descents under both budget and memory caps.
#[inline]
#[allow(clippy::too_many_arguments)]
fn evaluate_split_decision(
    allow_split: bool,
    vlen: usize,
    split_budget: usize,
    owned_num: usize,
    region_cells: usize,
    frontier_len: usize,
    p_eff: usize,
    mem_hit: bool,
) -> Option<usize> {
    if !allow_split {
        return None;
    }
    let denom = region_cells.max(1);
    let (high_pct, med_fan_pct, healthy_pct, mod_pct) = if p_eff >= 7 {
        (55usize, 35usize, 30usize, 12usize)
    } else if p_eff >= 5 {
        (65usize, 35usize, 32usize, 16usize)
    } else {
        (75usize, 45usize, 40usize, 20usize)
    };
    if mem_hit && vlen >= 64 && owned_num >= 2 {
        let levels = if owned_num >= 2_000
            && frontier_len >= 1_024
            && owned_num.saturating_mul(100) >= denom.saturating_mul(high_pct)
        {
            2
        } else {
            1
        };
        return Some(levels);
    }
    if vlen < split_budget {
        return None;
    }
    if owned_num >= MIN_OWNED_REGIONS_TO_SPLIT
        && owned_num.saturating_mul(100) >= denom.saturating_mul(healthy_pct)
    {
        let levels = if owned_num >= 2_000
            && frontier_len >= 1_024
            && owned_num.saturating_mul(100) >= denom.saturating_mul(high_pct)
        {
            3
        } else if (owned_num >= 500
            && frontier_len >= 256
            && owned_num.saturating_mul(100) >= denom.saturating_mul(med_fan_pct))
            || (split_budget <= 10_000
                && p_eff <= 6
                && owned_num >= 8
                && owned_num.saturating_mul(100) >= denom.saturating_mul(60))
        {
            2
        } else {
            1
        };
        return Some(levels);
    }
    let mid_cap = split_budget
        .saturating_add(split_budget / 2)
        .max(split_budget.saturating_add(1));
    if owned_num >= MIN_OWNED_REGIONS_TO_SPLIT
        && owned_num.saturating_mul(100) >= denom.saturating_mul(mod_pct)
        && vlen >= mid_cap
    {
        return Some(1);
    }
    let hard_cap = if split_budget >= 10_000 {
        split_budget.saturating_mul(2)
    } else {
        split_budget.saturating_mul(8).max(2_500)
    };
    (vlen >= hard_cap).then_some(1)
}

/// Sound Pillar-2 strict-interior check (`0` LPs):
/// 1. Returns `true` immediately when `leaf_box` has no artificial cuts (single root box).
/// 2. Routes any primal-degenerate region (`sys.is_degen_primal`) in a cut leaf to the slow path
///    so transactional cross-leaf dedup (`degen_emitted`) prevents multi-basis True Gaps.
/// 3. Rejects if any artificial cut row (`RowKind::DomainPoly(c)` with `c >= base_k_th_norm`)
///    appears in `facets.kinds` or `facets.copy_kinds`.
/// 4. Applies Zero-LP convex redundancy fast-path ONLY for unescalated Tier-1 systems
///    (`!used_qr_protection && !used_eft_ir && !is_mgs_qr()`), eliminating Tier-2 vs Tier-1 drift.
/// 5. Falls back to up to 4 passes of sound full-domain `f64` FBBT requiring `> 1e-9` clearance.
#[allow(clippy::too_many_arguments)]
pub(crate) fn is_strictly_interior_certified(
    sys: &KktSystem,
    facets: &FacetBatch,
    center: &[f64],
    r_lower_64: f64,
    r_cut: f64,
    minrep_timed_out: bool,
    base_k_th_norm: usize,
    leaf_box: &LeafBox,
    p: usize,
) -> bool {
    if !leaf_box.has_any_artificial_cut() {
        return true;
    }
    if sys.is_degen_primal {
        return false;
    }
    let n_f = facets.len();
    if minrep_timed_out || n_f == 0 || p == 0 || center.len() < p {
        return false;
    }
    let sys_row_err = &sys.row_err_norm;
    let is_artificial =
        |rk: RowKind| matches!(rk, RowKind::DomainPoly(c) if (c as usize) >= base_k_th_norm);
    let mut max_facet_err = 0.0f64;
    for fi in 0..n_f {
        if is_artificial(facets.kinds[fi]) {
            return false;
        }
        for &ck in facets.copy_kinds(fi) {
            if is_artificial(ck) {
                return false;
            }
        }
        let orig_r = facets.orig_rows[fi];
        let err_r = sys_row_err.get(orig_r).copied().unwrap_or(f64::INFINITY);
        if err_r > max_facet_err {
            max_facet_err = err_r;
        }
    }

    // Zero-LP Convex Redundancy Fast-Path Theorem (strictly gated on unescalated Tier-1).
    let eps_pad = leaf_box.eps_pad(r_cut);
    let tier1_clean = !sys.used_qr_protection && !sys.used_eft_ir && !sys.is_mgs_qr();
    if tier1_clean
        && max_facet_err.is_finite()
        && max_facet_err <= 1e-6
        && r_lower_64.is_finite()
        && r_lower_64 > eps_pad + 1e-5 + 10.0 * max_facet_err
    {
        let mut center_clear = true;
        for d in 0..p {
            if leaf_box.lb[d] > -1.0 && !(center[d] > leaf_box.lb[d] + 1e-6) {
                center_clear = false;
                break;
            }
            if leaf_box.ub[d] < 1.0 && !(center[d] < leaf_box.ub[d] - 1e-6) {
                center_clear = false;
                break;
            }
        }
        if center_clear {
            return true;
        }
    }

    let mut lo_stack = [-1.0 - 1e-12; 64];
    let mut hi_stack = [1.0 + 1e-12; 64];
    let mut tmin_stack = [0.0f64; 64];
    let mut lo_heap = Vec::new();
    let mut hi_heap = Vec::new();
    let mut tmin_heap = Vec::new();
    let (lo, hi, t_min): (&mut [f64], &mut [f64], &mut [f64]) = if p <= 64 {
        (&mut lo_stack[..p], &mut hi_stack[..p], &mut tmin_stack[..p])
    } else {
        lo_heap.resize(p, -1.0 - 1e-12);
        hi_heap.resize(p, 1.0 + 1e-12);
        tmin_heap.resize(p, 0.0);
        (&mut lo_heap, &mut hi_heap, &mut tmin_heap)
    };

    let all_clear = |lo: &[f64], hi: &[f64]| -> bool {
        for d in 0..p {
            if leaf_box.lb[d] > -1.0 && !(lo[d] > leaf_box.lb[d] + 1e-9) {
                return false;
            }
            if leaf_box.ub[d] < 1.0 && !(hi[d] < leaf_box.ub[d] - 1e-9) {
                return false;
            }
        }
        true
    };

    let gamma = ((p + 8) as f64) * f64::EPSILON;
    let n_rows = n_f.min(256);
    for _pass in 0..4 {
        let mut changed = false;
        for fi in 0..n_rows {
            let b_r = facets.rhs[fi];
            let orig_r = facets.orig_rows[fi];
            let err_r = sys_row_err.get(orig_r).copied().unwrap_or(f64::INFINITY);
            if !b_r.is_finite() || !err_r.is_finite() {
                continue;
            }
            let err_pos = err_r.max(0.0) + 1e-12;
            let b_eff = b_r + err_pos;
            let row = facets.normal(fi);
            let mut min_all = 0.0f64;
            let mut abs_all = 0.0f64;
            for j in 0..p {
                let aj = row[j];
                let tj = if aj >= 0.0 { aj * lo[j] } else { aj * hi[j] };
                t_min[j] = tj;
                min_all += tj;
                abs_all += tj.abs();
            }
            if !min_all.is_finite() || !abs_all.is_finite() {
                continue;
            }
            let rhs_err = gamma * (abs_all + b_r.abs() + err_pos + 1.0);
            for k in 0..p {
                let ak = row[k];
                let abs_ak = ak.abs();
                if abs_ak <= 1e-12 {
                    continue;
                }
                let rhs_k = b_eff - (min_all - t_min[k]);
                if ak > 0.0 {
                    let raw_ub = (rhs_k + rhs_err) / ak;
                    let new_hi = raw_ub + 4.0 * f64::EPSILON * (raw_ub.abs() + 1.0);
                    if new_hi.is_finite() && new_hi < hi[k] {
                        if new_hi < lo[k] {
                            return false;
                        }
                        hi[k] = new_hi;
                        changed = true;
                    }
                } else {
                    let raw_lb = (rhs_k + rhs_err) / ak;
                    let new_lo = raw_lb - 4.0 * f64::EPSILON * (raw_lb.abs() + 1.0);
                    if new_lo.is_finite() && new_lo > lo[k] {
                        if new_lo > hi[k] {
                            return false;
                        }
                        lo[k] = new_lo;
                        changed = true;
                    }
                }
            }
        }
        if all_clear(lo, hi) {
            return true;
        }
        if !changed {
            break;
        }
    }
    all_clear(lo, hi)
}

/// Energy- and variance-guided `1..=3`-level KD split of `leaf_box`.
///
/// - Restricts candidate axes to `w >= max(0.20 * max_w, 200 * r_cut)` (`slab_floor`) to avoid
///   sliver slabs while guaranteeing children remain well above `r_cut`.
/// - Scores splittable axes by `(energy + 1e-12 * max_e) * w * max(std, 0.05 * w)` (falling back
///   to sample variance or `w^2` / widest axis when energy or samples are unavailable).
/// - Splits at the sample median clamped to `[lo + 0.1*w, hi - 0.1*w]` when `pts.len() >= 4` and
///   sample variance exceeds `1e-18`, otherwise bisects at `0.5 * (lo + hi)`.
fn split_box_median(
    leaf_box: &LeafBox,
    samples: Vec<CenterSample>,
    axis_energy: &[f64],
    r_cut: f64,
    leaf_budget: usize,
    max_levels: usize,
) -> Vec<LeafTask> {
    let p = leaf_box.p();
    let min_w = 200.0 * r_cut;
    let mut current: Vec<(LeafBox, Vec<CenterSample>)> = vec![(leaf_box.clone(), samples)];
    let n_levels = max_levels.clamp(1, 3);

    for level in 0..n_levels {
        let mut next = Vec::with_capacity(current.len() * 2);
        for (bx, pts) in current {
            if bx.depth >= MAX_DECOMP_DEPTH || (level > 0 && pts.len() < 4) {
                next.push((bx, pts));
                continue;
            }
            let max_w = (0..p).map(|d| bx.ub[d] - bx.lb[d]).fold(0.0f64, f64::max);
            let slab_floor = (0.20 * max_w).max(min_w);
            let max_e = (0..p)
                .filter(|&d| bx.ub[d] - bx.lb[d] >= slab_floor)
                .filter_map(|d| axis_energy.get(d).copied().filter(|e| e.is_finite()))
                .fold(0.0f64, f64::max);
            let use_energy = max_e > 1e-18;

            let mut best_d: Option<usize> = None;
            let mut best_score = -1.0f64;
            let mut best_var = 0.0f64;
            let mut widest_d: Option<usize> = None;
            let mut widest_w = 0.0f64;
            for d in 0..p {
                let w = bx.ub[d] - bx.lb[d];
                if w < slab_floor {
                    continue;
                }
                if w > widest_w {
                    widest_w = w;
                    widest_d = Some(d);
                }
                let var = if pts.len() >= 4 {
                    let n_f = pts.len() as f64;
                    let mean = pts.iter().map(|s| s.center[d]).sum::<f64>() / n_f;
                    let v = pts.iter().fold(0.0f64, |acc, s| {
                        let diff = s.center[d] - mean;
                        fmadd(diff, diff, acc)
                    }) / n_f;
                    if v.is_finite() {
                        v
                    } else {
                        0.0
                    }
                } else {
                    0.0
                };
                let score = if use_energy {
                    let e = axis_energy.get(d).copied().unwrap_or(0.0).max(0.0);
                    let eff_spread = if pts.len() >= 4 {
                        var.sqrt().max(0.05 * w)
                    } else {
                        w
                    };
                    (e + 1e-12 * max_e) * w * eff_spread
                } else if pts.len() >= 4 {
                    var
                } else {
                    w * w
                };
                if score.is_finite() && score > best_score {
                    best_score = score;
                    best_d = Some(d);
                    best_var = var;
                }
            }

            let Some(d) = (if best_score > 1e-18 { best_d } else { widest_d }) else {
                next.push((bx, pts));
                continue;
            };

            let (lo, hi) = (bx.lb[d], bx.ub[d]);
            let w = hi - lo;
            let mid = 0.5 * lo + 0.5 * hi;
            let split_c = if pts.len() >= 4 && best_var > 1e-18 {
                let mut vals: Vec<f64> = pts.iter().map(|s| s.center[d]).collect();
                let mid_idx = vals.len() / 2;
                let (_, med_ref, _) = vals.select_nth_unstable_by(mid_idx, |a, b| a.total_cmp(b));
                let med = *med_ref;
                if med.is_finite() {
                    med.clamp(lo + 0.1 * w, hi - 0.1 * w)
                } else {
                    mid
                }
            } else {
                mid
            };

            if !(split_c > lo && split_c < hi) {
                next.push((bx, pts));
                continue;
            }

            let mut left_box = bx.clone();
            left_box.ub[d] = split_c;
            left_box.depth = bx.depth.saturating_add(1);

            let mut right_box = bx;
            right_box.lb[d] = split_c;
            right_box.depth = left_box.depth;

            let (mut left_pts, mut right_pts) = (Vec::new(), Vec::new());
            for s in pts {
                if s.center[d] < split_c {
                    left_pts.push(s);
                } else {
                    right_pts.push(s);
                }
            }
            if left_pts.len() >= right_pts.len() {
                next.push((left_box, left_pts));
                next.push((right_box, right_pts));
            } else {
                next.push((right_box, right_pts));
                next.push((left_box, left_pts));
            }
        }
        current = next;
    }

    let did_split = current.len() > 1;
    current
        .into_iter()
        .map(|(bx, pts)| {
            let seed_key = pts
                .iter()
                .min_by(|a, b| {
                    let dist2 = |s: &CenterSample| -> f64 {
                        (0..p).fold(0.0f64, |acc, d| {
                            let diff = s.center[d] - (0.5 * bx.lb[d] + 0.5 * bx.ub[d]);
                            fmadd(diff, diff, acc)
                        })
                    };
                    dist2(a).total_cmp(&dist2(b))
                })
                .map(|s| s.key.clone());
            LeafTask {
                allow_split: did_split && bx.can_split(r_cut),
                leaf_box: bx,
                seed_key,
                budget: leaf_budget,
            }
        })
        .collect()
}

/// Worker-local reusable workspaces shared across sequential coarse leaves.
struct LeafWorkerState<'a, 'raw> {
    leaf_prob: NormalizedProblem<'raw>,
    leaf_kkt_ws: KktWorkspace,
    leaf_minrep_ws: MinrepWorkspace,
    canon_kkt_ws: KktWorkspace,
    canon_minrep_ws: MinrepWorkspace,
    online_ws: OnlineWorkspace,
    visited_l1: LocalVisitedL1,
    idx_buf: Vec<usize>,
    canon_idx_buf: Vec<usize>,
    orbit_scratch: OrbitScratch,
    lip_scratch: LipschitzScratch,
    diag: SolveDiagnostics,
    prof: PhaseProfiler,
    _marker: std::marker::PhantomData<&'a ()>,
}

impl<'a, 'raw> LeafWorkerState<'a, 'raw> {
    fn new(
        base_prob: &NormalizedProblem<'raw>,
        template_kkt: &KktWorkspace,
        base_k_box: Option<&TightParamBox>,
        deadline: Option<Instant>,
    ) -> Self {
        let mut leaf_kkt_ws = template_kkt.clone_for_worker();
        leaf_kkt_ws.warm =
            ChebWarmCache::with_bounds(base_prob.m_ineq, base_prob.k_th_norm + 2 * base_prob.p_eff);
        leaf_kkt_ws.cheb_scratch.set_deadline(deadline);

        let mut canon_kkt_ws = template_kkt.clone_for_worker();
        canon_kkt_ws.cheb_scratch.set_deadline(deadline);

        let mut canon_minrep_ws = MinrepWorkspace::new();
        canon_minrep_ws.k_box = base_k_box.cloned();

        let mut online_ws = OnlineWorkspace::default();
        online_ws.set_deadline(deadline);

        Self {
            leaf_prob: base_prob.clone(),
            leaf_kkt_ws,
            leaf_minrep_ws: MinrepWorkspace::new(),
            canon_kkt_ws,
            canon_minrep_ws,
            online_ws,
            visited_l1: LocalVisitedL1::Disabled,
            idx_buf: Vec::new(),
            canon_idx_buf: Vec::new(),
            orbit_scratch: OrbitScratch::default(),
            lip_scratch: LipschitzScratch::default(),
            diag: SolveDiagnostics::default(),
            prof: PhaseProfiler::new(),
            _marker: std::marker::PhantomData,
        }
    }

    fn reset_for_new_leaf(&mut self, leaf_k_box: Option<TightParamBox>) {
        // CRITICAL SAFETY: NEVER share or retain L1 visited entries across distinct leaves.
        self.visited_l1.clear();
        self.leaf_kkt_ws.tier1.lazy.clear_rows();
        self.leaf_kkt_ws.cache.last_lp = None;
        self.leaf_kkt_ws.cache.pop_cache.clear();
        self.leaf_kkt_ws.cache.pop_cache_tags.clear();
        self.leaf_kkt_ws.cache.pop_cache_cursor = 0;
        self.leaf_kkt_ws.clear_cover_cache();
        self.leaf_kkt_ws.rescue.clear_caches();
        // NOTE: Both `licq_circuits` and `clause_cache` are 100% domain-cut-independent
        // (`farkas_clause.rs` rejects any proof referencing `RowKind::DomainPoly`), so retaining
        // them across sequential leaves is mathematically exact and eliminates per-leaf re-learning.
        self.leaf_kkt_ws.parent_cache.invalidate();
        self.leaf_kkt_ws.warm.clear_parent_basis();
        self.leaf_kkt_ws.warm.clear_same_key_retry_basis();
        self.leaf_kkt_ws.warm.last_infeas_basis.clear();
        self.leaf_kkt_ws.warm.sibling_infeas_basis.clear();
        self.leaf_minrep_ws.k_box = leaf_k_box;
        self.leaf_minrep_ws.entry_facet_hints.clear();
        self.leaf_minrep_ws.final_vtx.clear();
        self.leaf_minrep_ws.cheb_warm_basis = PackedChebBasis::empty();
        self.leaf_minrep_ws.timed_out = false;
    }

    #[inline]
    fn memory_bytes(&self) -> usize {
        self.leaf_kkt_ws
            .memory_bytes()
            .saturating_add(self.leaf_minrep_ws.memory_bytes())
            .saturating_add(self.canon_kkt_ws.memory_bytes())
            .saturating_add(self.canon_minrep_ws.memory_bytes())
            .saturating_add(self.visited_l1.memory_bytes())
            .saturating_add(self.orbit_scratch.memory_bytes())
            .saturating_add(self.lip_scratch.memory_bytes())
    }
}

/// Shared read-only leaf emission environment passed by `LeafBackend` and `CoarseLeafWorker`.
#[derive(Copy, Clone)]
struct LeafEmitEnv<'a, 'raw> {
    base_prob: &'a NormalizedProblem<'raw>,
    z2_sym: Option<(&'a SymmetryGroup, usize)>,
    full_sym: Option<&'a SymmetryGroup>,
    canon_cache: Option<&'a SharedCanonCache>,
    leaf_box: &'a LeafBox,
    r_cut: f64,
    compute_primal_laws: bool,
    is_psd_or_lp: bool,
    count_only: bool,
    lipschitz_only: bool,
    lip_output_map: Option<&'a OutputMap>,
    lip_row_indices: Option<&'a [usize]>,
    deadline: Option<Instant>,
}

impl<'a, 'raw> LeafEmitEnv<'a, 'raw> {
    #[inline]
    fn numeric_err(&self, reason: String) -> SolveStatus {
        if self.deadline.is_some_and(|dl| Instant::now() >= dl) {
            SolveStatus::TimeLimitReached
        } else {
            SolveStatus::NumericalError { reason }
        }
    }

    #[inline]
    fn polish_canon(
        &self,
        sys: &mut KktSystem,
        center: &mut CenterVec,
        rad: &mut f64,
        rl: &mut f64,
        is_lb: &mut bool,
        kkt_ws: &mut KktWorkspace,
        diag: &mut SolveDiagnostics,
    ) -> Result<Option<f64>, SolveStatus> {
        match polish_region_for_export(
            self.base_prob,
            sys,
            center,
            rad,
            rl,
            is_lb,
            self.r_cut,
            kkt_ws,
        ) {
            Ok(PolishExportOutcome::KeepRegion(res_v)) => {
                if res_v > diag.max_kkt_residual {
                    diag.max_kkt_residual = res_v;
                }
                Ok(Some(res_v))
            }
            Ok(PolishExportOutcome::DemoteThin | PolishExportOutcome::Prune) => Ok(None),
            Err(reason) => Err(self.numeric_err(reason)),
        }
    }

    #[inline]
    fn run_canon_minrep(
        &self,
        sys: &KktSystem,
        center: &[f64],
        r_c: f64,
        is_lb: bool,
        unit_rows: bool,
        mr_ws: &mut MinrepWorkspace,
    ) -> Result<Option<(Vec<f64>, f64)>, SolveStatus> {
        mr_ws.entry_facet_hints.clear();
        mr_ws.cheb_warm_basis = sys.warm_basis();
        let imp = compute_minrep_recenter_batch_unit_ws(
            mr_ws,
            &sys.a_rows,
            &sys.b_rhs,
            &sys.row_kinds,
            sys.q_rows,
            sys.p_eff,
            center,
            r_c,
            false,
            is_lb,
            unit_rows,
            Some(&sys.row_err_norm),
            None,
            None,
            self.deadline,
        );
        if mr_ws.timed_out {
            mr_ws.final_vtx.clear();
            mr_ws.cheb_warm_basis = PackedChebBasis::empty();
            return Err(SolveStatus::TimeLimitReached);
        }
        Ok(imp)
    }
}

/// Constant-memory O(1) Lipschitz norm evaluation across a region and its symmetry orbit,
/// avoiding `PreparedRegion` / `a_orig` / `b_orig` / `f_z` retention completely.
#[allow(clippy::too_many_arguments)]
fn accumulate_lipschitz_orbit_common(
    env: LeafEmitEnv<'_, '_>,
    emit_sym: Option<&SymmetryGroup>,
    sys: &KktSystem,
    center: &[f64],
    radius: f64,
    r_lower_64: f64,
    is_radius_lower_bound: bool,
    canon_kkt_ws: &mut KktWorkspace,
    canon_idx_buf: &mut Vec<usize>,
    orbit_scratch: &mut OrbitScratch,
    lip_scratch: &mut LipschitzScratch,
    acc: &mut LeafLipschitzAcc,
) -> Result<(), SolveStatus> {
    let prob = env.base_prob;
    if !env.compute_primal_laws {
        let mult = emit_sym.map_or(1, |s| s.orbit_size(&sys.key));
        acc.n_regions = acc.n_regions.saturating_add(mult);
        if sys.ambiguous_radius_kept {
            acc.n_ambiguous_radius_kept = acc.n_ambiguous_radius_kept.saturating_add(mult);
        }
        return Ok(());
    }

    let identity_primal_law = prob.rank_eq == 0
        && prob.is_uniform_theta_scale
        && prob.p_eff == prob.p_orig
        && prob.is_zero_theta_center
        && prob.uniform_theta_scale == 1.0;

    let record_member = |f_z_red: &[f64],
                         g_z_red: &[f64],
                         center_norm: &[f64],
                         perm_m: Option<&[usize]>,
                         mult: usize,
                         ambig_kept: bool,
                         lip_sc: &mut LipschitzScratch,
                         out_acc: &mut LeafLipschitzAcc| {
        let fz_orig: &[f64] = if identity_primal_law {
            f_z_red
        } else {
            lip_sc.f_z_orig.resize(prob.n_orig * prob.p_orig, 0.0);
            lip_sc.g_z_orig.resize(prob.n_orig, 0.0);
            prob.law_red_to_orig(f_z_red, g_z_red, &mut lip_sc.f_z_orig, &mut lip_sc.g_z_orig);
            &lip_sc.f_z_orig
        };
        let (spec, fro, l1, linf) = crate::sinks::LipschitzSink::matrix_norms_with_filter_ws(
            fz_orig,
            prob.n_orig,
            prob.p_orig,
            env.lip_output_map,
            env.lip_row_indices,
            &mut lip_sc.proj_buf,
        );
        if out_acc.record_norms_needs_witness(mult, spec, fro, l1, linf, ambig_kept) {
            lip_sc.center_orig.resize(prob.p_orig, 0.0);
            prob.theta_norm_to_orig(center_norm, &mut lip_sc.center_orig);
            crate::graph::fill_sorted_active_orig_u32(
                &mut lip_sc.active_u32,
                &sys.active_ineq,
                &prob.ineq_orig_indices,
                perm_m,
            );
            out_acc.set_worst_witness(&lip_sc.center_orig, &lip_sc.active_u32);
        }
    };

    if let Some(sym) = emit_sym {
        let orbit_norms_invariant = env.lip_output_map.is_none()
            && env.lip_row_indices.is_none()
            && prob.rank_eq == 0
            && prob.is_uniform_theta_scale
            && !sys.used_qr_protection
            && !sys.used_eft_ir
            && sym
                .elements
                .iter()
                .all(|g| g.max_rel_err == 0.0 && g.is_signed_perm());
        if orbit_norms_invariant {
            let mult = sym.orbit_size(&sys.key);
            record_member(
                &sys.f_z_red,
                &sys.g_z_red,
                center,
                None,
                mult,
                sys.ambiguous_radius_kept,
                lip_scratch,
                acc,
            );
            return Ok(());
        }

        let p_eff = prob.p_eff;
        let n_red = prob.n_red;
        orbit_scratch.f_z_rot.resize(n_red * p_eff, 0.0);
        orbit_scratch.g_z_rot.resize(n_red, 0.0);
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
            let mut center_rot = CenterVec::zeros(p_eff);
            g.apply_theta(center, &mut center_rot);
            let mut img_rad = radius;
            let mut img_rl = r_lower_64;
            let mut img_lb = is_radius_lower_bound;
            let mut img_ambig_kept = sys.ambiguous_radius_kept;

            let mut rebuilt_exact = false;
            let need_orbit_repolish = !g.max_rel_err.is_finite()
                || (g.max_rel_err > 0.0
                    && (!(g.max_rel_err * cond_h_eff <= 2e-11)
                        || sys.used_qr_protection
                        || sys.used_eft_ir
                        || prob.raw.n_eq > 0));
            if need_orbit_repolish {
                img_key.write_usize_indices(canon_idx_buf);
                canon_kkt_ws.tier1.active_idx.clear();
                canon_kkt_ws
                    .tier1
                    .active_idx
                    .extend_from_slice(canon_idx_buf);
                if let Some(mut img_sys) = crate::kkt_tier2::build_tier2_system_only_ws(
                    prob,
                    &img_key,
                    sys.used_nullspace,
                    canon_kkt_ws,
                ) {
                    let pol_res = polish_region_for_export(
                        prob,
                        &mut img_sys,
                        &mut center_rot,
                        &mut img_rad,
                        &mut img_rl,
                        &mut img_lb,
                        env.r_cut,
                        canon_kkt_ws,
                    );
                    match pol_res {
                        Ok(PolishExportOutcome::KeepRegion(_)) => {
                            img_ambig_kept |= img_sys.ambiguous_radius_kept;
                            orbit_scratch.f_z_rot.copy_from_slice(&img_sys.f_z_red);
                            orbit_scratch.g_z_rot.copy_from_slice(&img_sys.g_z_red);
                            canon_kkt_ws.recycle_sys(img_sys);
                            rebuilt_exact = true;
                        }
                        Ok(PolishExportOutcome::DemoteThin | PolishExportOutcome::Prune) => {
                            canon_kkt_ws.recycle_sys(img_sys);
                            return;
                        }
                        Err(reason) => {
                            canon_kkt_ws.recycle_sys(img_sys);
                            orbit_err = Some(env.numeric_err(reason));
                            return;
                        }
                    }
                }
            }
            if !rebuilt_exact {
                g.apply_red_law(
                    &sys.f_z_red,
                    &sys.g_z_red,
                    &mut orbit_scratch.f_z_rot,
                    &mut orbit_scratch.g_z_rot,
                );
            }
            record_member(
                &orbit_scratch.f_z_rot,
                &orbit_scratch.g_z_rot,
                &center_rot,
                Some(&g.perm_m),
                1,
                img_ambig_kept,
                lip_scratch,
                acc,
            );
        });
        if let Some(err) = orbit_err {
            return Err(err);
        }
        return Ok(());
    }

    record_member(
        &sys.f_z_red,
        &sys.g_z_red,
        center,
        None,
        1,
        sys.ambiguous_radius_kept,
        lip_scratch,
        acc,
    );
    Ok(())
}

/// Shared cross-cut slow-path canonical emission logic (`LeafBackend` and `CoarseLeafWorker`).
#[allow(clippy::too_many_arguments)]
fn emit_slow_cross_cut_common(
    env: LeafEmitEnv<'_, '_>,
    cur_key: &ActiveSetKey,
    sub_n_facets: usize,
    sub_is_degen_primal: bool,
    canon_kkt_ws: &mut KktWorkspace,
    canon_minrep_ws: &mut MinrepWorkspace,
    canon_idx_buf: &mut Vec<usize>,
    orbit_scratch: &mut OrbitScratch,
    lip_scratch: &mut LipschitzScratch,
    diag: &mut SolveDiagnostics,
    prof: &mut PhaseProfiler,
    mut on_owned_sample: impl FnMut(&[f64], &ActiveSetKey) -> bool,
    is_degen_already_emitted: impl Fn(&ActiveSetKey) -> bool,
    local_degen_seen: &mut HashSet<ActiveSetKey>,
    leaf_count: &mut LeafCountAcc,
    leaf_lipschitz: &mut LeafLipschitzAcc,
    leaf_regions: &mut Vec<PreparedRegion>,
    degen_commits: &mut Vec<LeafDegenCommit>,
) -> Result<usize, SolveStatus> {
    let p_eff = env.base_prob.p_eff;
    let (rep_key, is_self_sym, need_apply_g) = if let Some((sym, _)) = env.z2_sym {
        let g_key = sym.elements[1].apply_key(cur_key);
        if g_key == *cur_key {
            (cur_key.clone(), true, false)
        } else if g_key < *cur_key {
            (g_key, false, true)
        } else {
            (cur_key.clone(), false, false)
        }
    } else {
        (cur_key.clone(), false, false)
    };

    let map_theta_arb = |theta_rep: &[f64]| -> CenterVec {
        let mut out = CenterVec::zeros(p_eff);
        if let Some((sym, d0)) = env.z2_sym {
            let g = &sym.elements[1];
            if need_apply_g {
                g.apply_theta(theta_rep, &mut out);
            } else {
                out.copy_from_slice(theta_rep);
            }
            if is_self_sym && out[d0] < 0.0 {
                let mut flipped = CenterVec::zeros(p_eff);
                g.apply_theta(&out, &mut flipped);
                out = flipped;
            }
        } else {
            out.copy_from_slice(theta_rep);
        }
        for v in out.iter_mut() {
            *v = v.clamp(-1.0, 1.0);
        }
        out
    };

    // Fast path via bounded cross-leaf canonical cache (eliminates redundant full-domain KKT/LP
    // evaluations when adjacent sibling leaves visit the same cross-cut region).
    if let Some(cache) = env.canon_cache {
        if let Some((theta_rep, rad_c, kkt_c, k_act_c, flags_c)) = cache.get(&rep_key) {
            if (flags_c & CANON_FLAG_IS_REGION) == 0 {
                return Ok(0);
            }
            let theta_arb = map_theta_arb(&theta_rep);
            // Ownership class (`is_degen_primal`) MUST depend only on the canonical full-domain
            // representative (`flags_c & CANON_FLAG_DEGEN`), never leaf-dependent `sub_is_degen_primal`,
            // so sibling leaves cannot disagree between `degen_commits` and half-open ownership.
            let _ = sub_is_degen_primal;
            let is_degen_primal =
                (flags_c & CANON_FLAG_DEGEN) != 0 && env.leaf_box.has_any_artificial_cut();
            let owned_here = env.leaf_box.contains_half_open(&theta_arb);
            if !is_degen_primal && !owned_here {
                return Ok(0);
            }
            let emit_both = env
                .z2_sym
                .is_some_and(|(_, d0)| !is_self_sym && theta_arb[d0] > 0.0);
            if !is_degen_primal
                && owned_here
                && env.count_only
                && (flags_c & CANON_FLAG_POLISHED) != 0
                && (!need_apply_g || emit_both)
            {
                if on_owned_sample(&theta_arb, cur_key) {
                    return Ok(0);
                }
                if kkt_c > diag.max_kkt_residual {
                    diag.max_kkt_residual = kkt_c;
                }
                let mult = if emit_both { 2 } else { 1 };
                leaf_count.add_regions(
                    mult,
                    sub_n_facets,
                    k_act_c as usize,
                    rad_c,
                    (flags_c & CANON_FLAG_USED_QR) != 0,
                    (flags_c & CANON_FLAG_AMBIGUOUS_RAD_KEPT) != 0,
                );
                return Ok(0);
            }
        }
    }

    let (sys_rep, cheb_rep, kkt_rep) = match evaluate_canonical_full_domain(
        env.base_prob,
        &rep_key,
        env.r_cut,
        canon_kkt_ws,
        prof,
    ) {
        KktEvalResult::Evaluated {
            sys,
            cheb,
            max_kkt_residual,
        } => (sys, cheb, max_kkt_residual),
        KktEvalResult::StructuralLicq => {
            if let Some(cache) = env.canon_cache {
                cache.put(CanonCacheEntry {
                    rep_key,
                    theta_rep: CenterVec::zeros(0),
                    radius: 0.0,
                    max_kkt: 0.0,
                    k_active: 0,
                    flags: 0,
                });
            }
            return Ok(0);
        }
        KktEvalResult::NumericalError(reason) => return Err(env.numeric_err(reason)),
    };

    if classify_cheb_result(&cheb_rep, env.r_cut) != CellState::Region {
        if let Some(cache) = env.canon_cache {
            cache.put(CanonCacheEntry {
                rep_key,
                theta_rep: CenterVec::zeros(0),
                radius: 0.0,
                max_kkt: 0.0,
                k_active: 0,
                flags: 0,
            });
        }
        canon_kkt_ws.recycle_sys(sys_rep);
        return Ok(0);
    }

    let theta_rep_cached = cheb_rep.center.clone();
    let rep_is_degen = sys_rep.is_degen_primal;
    let theta_arb = map_theta_arb(&theta_rep_cached);

    let is_degen_primal = rep_is_degen && env.leaf_box.has_any_artificial_cut();
    let owned_here = env.leaf_box.contains_half_open(&theta_arb);

    if !is_degen_primal {
        if !owned_here {
            if let Some(cache) = env.canon_cache {
                cache.put(CanonCacheEntry {
                    rep_key,
                    theta_rep: theta_rep_cached,
                    radius: cheb_rep.radius,
                    max_kkt: kkt_rep,
                    k_active: sys_rep.active_ineq.len() as u32,
                    flags: CANON_FLAG_IS_REGION
                        | if rep_is_degen { CANON_FLAG_DEGEN } else { 0 }
                        | if sys_rep.used_qr_protection {
                            CANON_FLAG_USED_QR
                        } else {
                            0
                        }
                        | if sys_rep.ambiguous_radius_kept {
                            CANON_FLAG_AMBIGUOUS_RAD_KEPT
                        } else {
                            0
                        },
                });
            }
            canon_kkt_ws.recycle_sys(sys_rep);
            return Ok(0);
        }
        if on_owned_sample(&theta_arb, cur_key) {
            canon_kkt_ws.recycle_sys(sys_rep);
            return Ok(0);
        }
    } else if (owned_here && on_owned_sample(&theta_arb, cur_key))
        || is_degen_already_emitted(&rep_key)
        || !local_degen_seen.insert(rep_key.clone())
    {
        canon_kkt_ws.recycle_sys(sys_rep);
        return Ok(0);
    }

    let emit_both = if is_degen_primal {
        env.z2_sym.is_some() && !is_self_sym
    } else {
        env.z2_sym
            .is_some_and(|(_, d0)| !is_self_sym && theta_arb[d0] > 0.0)
    };
    let is_lb_fn = |r: f64, rl: f64, ru: f64| {
        rl < env.r_cut || !ru.is_finite() || (ru - r) > 5e-7 * (1.0 + r.abs())
    };
    let used_rep_sys = is_degen_primal || emit_both || !need_apply_g;
    let (
        mut sys_full,
        mut center_full,
        mut rad_full,
        mut rl_full,
        mut is_lb_full,
        kkt_full,
        emit_sym,
    ) = if used_rep_sys {
        (
            sys_rep,
            cheb_rep.center,
            cheb_rep.radius,
            cheb_rep.r_lower_64,
            is_lb_fn(cheb_rep.radius, cheb_rep.r_lower_64, cheb_rep.r_upper_64),
            kkt_rep,
            if emit_both {
                env.z2_sym.map(|(s, _)| s)
            } else {
                None
            },
        )
    } else {
        canon_kkt_ws.recycle_sys(sys_rep);
        match evaluate_canonical_full_domain(env.base_prob, cur_key, env.r_cut, canon_kkt_ws, prof)
        {
            KktEvalResult::Evaluated {
                sys,
                cheb,
                max_kkt_residual,
            } => {
                if classify_cheb_result(&cheb, env.r_cut) != CellState::Region {
                    canon_kkt_ws.recycle_sys(sys);
                    return Ok(0);
                }
                (
                    sys,
                    cheb.center,
                    cheb.radius,
                    cheb.r_lower_64,
                    is_lb_fn(cheb.radius, cheb.r_lower_64, cheb.r_upper_64),
                    max_kkt_residual,
                    None,
                )
            }
            KktEvalResult::StructuralLicq => return Ok(0),
            KktEvalResult::NumericalError(reason) => return Err(env.numeric_err(reason)),
        }
    };

    if kkt_full > diag.max_kkt_residual {
        diag.max_kkt_residual = kkt_full;
    }

    let t_pol = prof.start();
    let keep = env.polish_canon(
        &mut sys_full,
        &mut center_full,
        &mut rad_full,
        &mut rl_full,
        &mut is_lb_full,
        canon_kkt_ws,
        diag,
    );
    prof.stop(PhaseBucket::ExpLaw, t_pol);
    match keep {
        Ok(Some(pol_res_v)) => {
            if used_rep_sys {
                if let Some(cache) = env.canon_cache {
                    cache.put(CanonCacheEntry {
                        rep_key: rep_key.clone(),
                        theta_rep: theta_rep_cached,
                        radius: rad_full,
                        max_kkt: kkt_full.max(pol_res_v),
                        k_active: sys_full.active_ineq.len() as u32,
                        flags: CANON_FLAG_IS_REGION
                            | CANON_FLAG_POLISHED
                            | if rep_is_degen || sys_full.is_degen_primal {
                                CANON_FLAG_DEGEN
                            } else {
                                0
                            }
                            | if sys_full.used_qr_protection {
                                CANON_FLAG_USED_QR
                            } else {
                                0
                            }
                            | if sys_full.ambiguous_radius_kept {
                                CANON_FLAG_AMBIGUOUS_RAD_KEPT
                            } else {
                                0
                            },
                    });
                }
            }
        }
        Ok(None) => {
            if used_rep_sys {
                if let Some(cache) = env.canon_cache {
                    cache.put(CanonCacheEntry {
                        rep_key,
                        theta_rep: CenterVec::zeros(0),
                        radius: 0.0,
                        max_kkt: 0.0,
                        k_active: 0,
                        flags: CANON_FLAG_POLISHED,
                    });
                }
            }
            canon_kkt_ws.recycle_sys(sys_full);
            return Ok(0);
        }
        Err(st) => {
            canon_kkt_ws.recycle_sys(sys_full);
            return Err(st);
        }
    }

    if env.count_only {
        let mult = if emit_sym.is_some() { 2 } else { 1 };
        if is_degen_primal {
            degen_commits.push(LeafDegenCommit {
                canon_key: rep_key,
                payload: LeafDegenPayload::Count {
                    mult,
                    n_facets: sub_n_facets,
                    k_active: sys_full.active_ineq.len(),
                    radius: rad_full,
                    used_qr: sys_full.used_qr_protection,
                    ambiguous_radius_kept: sys_full.ambiguous_radius_kept,
                },
            });
        } else {
            leaf_count.add_regions(
                mult,
                sub_n_facets,
                sys_full.active_ineq.len(),
                rad_full,
                sys_full.used_qr_protection,
                sys_full.ambiguous_radius_kept,
            );
        }
        canon_kkt_ws.recycle_sys(sys_full);
        return Ok(0);
    }

    if env.lipschitz_only {
        let t_law = prof.start();
        if is_degen_primal {
            let mut degen_acc = LeafLipschitzAcc::default();
            let res = accumulate_lipschitz_orbit_common(
                env,
                emit_sym,
                &sys_full,
                &center_full,
                rad_full,
                rl_full,
                is_lb_full,
                canon_kkt_ws,
                canon_idx_buf,
                orbit_scratch,
                lip_scratch,
                &mut degen_acc,
            );
            prof.stop(PhaseBucket::ExpLaw, t_law);
            canon_kkt_ws.recycle_sys(sys_full);
            res?;
            if degen_acc.n_regions > 0 {
                degen_commits.push(LeafDegenCommit {
                    canon_key: rep_key,
                    payload: LeafDegenPayload::Lipschitz(degen_acc),
                });
            }
        } else {
            let res = accumulate_lipschitz_orbit_common(
                env,
                emit_sym,
                &sys_full,
                &center_full,
                rad_full,
                rl_full,
                is_lb_full,
                canon_kkt_ws,
                canon_idx_buf,
                orbit_scratch,
                lip_scratch,
                leaf_lipschitz,
            );
            prof.stop(PhaseBucket::ExpLaw, t_law);
            canon_kkt_ws.recycle_sys(sys_full);
            res?;
        }
        return Ok(0);
    }

    let unit_rows = !env.is_psd_or_lp
        && env.base_prob.n_red > 0
        && (env.base_prob.k_th_norm == 0 || env.base_prob.a_th_norm_is_unit);
    let t_mr = prof.start();
    let imp_res = env.run_canon_minrep(
        &sys_full,
        &center_full,
        rl_full.max(rad_full).max(1e-13),
        is_lb_full,
        unit_rows,
        canon_minrep_ws,
    );
    prof.stop(PhaseBucket::ExpMinrep, t_mr);
    let improved = match imp_res {
        Ok(v) => v,
        Err(st) => {
            canon_kkt_ws.recycle_sys(sys_full);
            return Err(st);
        }
    };
    if let Some((new_c, new_r)) = improved {
        center_full = CenterVec::from_vec(new_c);
        rad_full = new_r;
        rl_full = new_r;
        is_lb_full = false;
        let pre_state = (
            sys_full.is_mgs_qr(),
            sys_full.used_qr_protection,
            sys_full.used_eft_ir,
            sys_full.q_rows,
            sys_full.halfspace_gen,
        );
        match env.polish_canon(
            &mut sys_full,
            &mut center_full,
            &mut rad_full,
            &mut rl_full,
            &mut is_lb_full,
            canon_kkt_ws,
            diag,
        ) {
            Ok(Some(_)) => {
                let upgraded = (
                    sys_full.is_mgs_qr(),
                    sys_full.used_qr_protection,
                    sys_full.used_eft_ir,
                    sys_full.q_rows,
                    sys_full.halfspace_gen,
                ) != pre_state;
                if upgraded {
                    if let Err(st) = env.run_canon_minrep(
                        &sys_full,
                        &center_full,
                        rad_full.max(rl_full).max(1e-13),
                        false,
                        unit_rows,
                        canon_minrep_ws,
                    ) {
                        canon_kkt_ws.recycle_sys(sys_full);
                        return Err(st);
                    }
                }
            }
            Ok(None) => {
                canon_minrep_ws.final_vtx.clear();
                canon_minrep_ws.cheb_warm_basis = PackedChebBasis::empty();
                canon_kkt_ws.recycle_sys(sys_full);
                return Ok(0);
            }
            Err(st) => {
                canon_minrep_ws.final_vtx.clear();
                canon_minrep_ws.cheb_warm_basis = PackedChebBasis::empty();
                canon_kkt_ws.recycle_sys(sys_full);
                return Err(st);
            }
        }
    }

    let full_facets = std::mem::take(&mut canon_minrep_ws.batch);
    let mut degen_regs: Vec<PreparedRegion> = Vec::new();
    let mut added_bytes = 0usize;
    let t_law = prof.start();
    let emit_res = for_each_prepared_orbit_member(
        env.base_prob,
        emit_sym,
        env.compute_primal_laws,
        &sys_full,
        &center_full,
        rad_full,
        rl_full,
        is_lb_full,
        env.r_cut,
        &full_facets,
        env.deadline,
        false,
        canon_kkt_ws,
        canon_idx_buf,
        orbit_scratch,
        |member| {
            let mut prep = PreparedRegion::default();
            fill_prepared_region_in_place(
                &mut prep,
                env.base_prob,
                env.compute_primal_laws,
                &sys_full.active_ineq,
                member.perm_m,
                member.a_norm,
                member.b_norm,
                member.center,
                member.radius,
                member.f_z_red,
                member.g_z_red,
                member.flags,
            );
            if !env.base_prob.is_zero_theta_center {
                crate::graph::audit_exported_hrep_quantization(
                    env.base_prob,
                    &prep.a_norm,
                    &prep.b_norm,
                    &prep.a_orig,
                    &prep.b_orig,
                    member.radius,
                    env.r_cut,
                )?;
            }
            prep.ambiguous_radius_kept = member.ambiguous_radius_kept;
            added_bytes = added_bytes.saturating_add(prep.estimated_bytes());
            if is_degen_primal {
                degen_regs.push(prep);
            } else {
                leaf_regions.push(prep);
            }
            Ok(())
        },
    );
    prof.stop(PhaseBucket::ExpLaw, t_law);
    canon_minrep_ws.batch = full_facets;
    canon_minrep_ws.final_vtx.clear();
    canon_minrep_ws.cheb_warm_basis = PackedChebBasis::empty();
    canon_kkt_ws.recycle_sys(sys_full);
    emit_res?;
    if is_degen_primal && !degen_regs.is_empty() {
        degen_commits.push(LeafDegenCommit {
            canon_key: rep_key,
            payload: LeafDegenPayload::Regions(degen_regs),
        });
    }
    Ok(added_bytes)
}

/// Deterministic Knuth reservoir sampler for split-median centers (shared by 1T & MT leaves).
#[inline]
fn push_reservoir_sample(
    samples: &mut Vec<CenterSample>,
    sample_seen: &mut usize,
    sample_cap: usize,
    owned_point: &[f64],
    key: &ActiveSetKey,
) {
    let idx = *sample_seen;
    *sample_seen = idx.wrapping_add(1);
    if samples.len() < sample_cap {
        samples.push(CenterSample {
            center: CenterVec::from_slice(owned_point),
            key: key.clone(),
        });
    } else {
        let slot = ((idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize % (idx + 1);
        if slot < sample_cap {
            samples[slot] = CenterSample {
                center: CenterVec::from_slice(owned_point),
                key: key.clone(),
            };
        }
    }
}

/// Accumulate squared facet normal components along original constraints for split-axis selection.
#[inline]
fn accumulate_axis_energy(
    facets: &FacetBatch,
    base_k: usize,
    p_eff: usize,
    axis_energy: &mut [f64],
) {
    for fi in 0..facets.len() {
        match facets.kinds[fi] {
            RowKind::DomainBox(_, _) => continue,
            RowKind::DomainPoly(c) if (c as usize) >= base_k => continue,
            _ => {}
        }
        let row = facets.normal(fi);
        for d in 0..p_eff {
            let ad = row[d];
            axis_energy[d] = fmadd(ad, ad, axis_energy[d]);
        }
    }
}

/// Shared `emit_prepared_regions` buffer/counter update returning newly added region heap bytes.
#[inline]
#[allow(clippy::too_many_arguments)]
fn emit_prepared_regions_common(
    count_only: bool,
    lipschitz_only: bool,
    n_orig: usize,
    p_orig: usize,
    lip_output_map: Option<&OutputMap>,
    lip_row_indices: Option<&[usize]>,
    lip_scratch: &mut LipschitzScratch,
    batch: Vec<PreparedRegion>,
    leaf_count: &mut LeafCountAcc,
    leaf_lipschitz: &mut LeafLipschitzAcc,
    leaf_regions: &mut Vec<PreparedRegion>,
) -> usize {
    if count_only {
        for prep in &batch {
            leaf_count.add_regions(
                1,
                prep.n_facets,
                prep.active_orig_u32.len(),
                prep.radius,
                prep.flags.contains(RegionFlags::USED_QR_PROTECTION),
                prep.ambiguous_radius_kept,
            );
        }
        0
    } else if lipschitz_only {
        for prep in &batch {
            if let Some(ref fz) = prep.f_z {
                let (spec, fro, l1, linf) =
                    crate::sinks::LipschitzSink::matrix_norms_with_filter_ws(
                        fz,
                        n_orig,
                        p_orig,
                        lip_output_map,
                        lip_row_indices,
                        &mut lip_scratch.proj_buf,
                    );
                if leaf_lipschitz.record_norms_needs_witness(
                    1,
                    spec,
                    fro,
                    l1,
                    linf,
                    prep.ambiguous_radius_kept,
                ) {
                    leaf_lipschitz.set_worst_witness(&prep.center_orig, &prep.active_orig_u32);
                }
            } else {
                leaf_lipschitz.n_regions = leaf_lipschitz.n_regions.saturating_add(1);
                if prep.ambiguous_radius_kept {
                    leaf_lipschitz.n_ambiguous_radius_kept =
                        leaf_lipschitz.n_ambiguous_radius_kept.saturating_add(1);
                }
            }
        }
        0
    } else {
        let mut added = 0usize;
        for prep in &batch {
            added = added.saturating_add(prep.estimated_bytes());
        }
        leaf_regions.extend(batch);
        added
    }
}

/// Shared strict-interior fast-path emission returning newly added region heap bytes.
#[allow(clippy::too_many_arguments)]
fn emit_fast_interior_common(
    env: LeafEmitEnv<'_, '_>,
    sys: &KktSystem,
    center: &[f64],
    radius: f64,
    r_lower_64: f64,
    is_radius_lower_bound: bool,
    facets: &FacetBatch,
    canon_kkt_ws: &mut KktWorkspace,
    canon_idx_buf: &mut Vec<usize>,
    orbit_scratch: &mut OrbitScratch,
    lip_scratch: &mut LipschitzScratch,
    prof: &mut PhaseProfiler,
    leaf_count: &mut LeafCountAcc,
    leaf_lipschitz: &mut LeafLipschitzAcc,
    leaf_regions: &mut Vec<PreparedRegion>,
) -> Result<usize, SolveStatus> {
    let emit_sym = env.full_sym.or_else(|| env.z2_sym.map(|(s, _)| s));
    if env.count_only {
        let mult = if let Some(fs) = env.full_sym {
            fs.orbit_size(&sys.key)
        } else if env.z2_sym.is_some() {
            2
        } else {
            1
        };
        leaf_count.add_regions(
            mult,
            facets.len(),
            sys.active_ineq.len(),
            radius,
            sys.used_qr_protection,
            sys.ambiguous_radius_kept,
        );
        return Ok(0);
    }
    if env.lipschitz_only {
        let t_law = prof.start();
        let res = accumulate_lipschitz_orbit_common(
            env,
            emit_sym,
            sys,
            center,
            radius,
            r_lower_64,
            is_radius_lower_bound,
            canon_kkt_ws,
            canon_idx_buf,
            orbit_scratch,
            lip_scratch,
            leaf_lipschitz,
        );
        prof.stop(PhaseBucket::ExpLaw, t_law);
        res?;
        return Ok(0);
    }
    let t_law = prof.start();
    let mut added_bytes = 0usize;
    let res = for_each_prepared_orbit_member(
        env.base_prob,
        emit_sym,
        env.compute_primal_laws,
        sys,
        center,
        radius,
        r_lower_64,
        is_radius_lower_bound,
        env.r_cut,
        facets,
        env.deadline,
        false,
        canon_kkt_ws,
        canon_idx_buf,
        orbit_scratch,
        |member| {
            let mut prep = PreparedRegion::default();
            fill_prepared_region_in_place(
                &mut prep,
                env.base_prob,
                env.compute_primal_laws,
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
            if !env.base_prob.is_zero_theta_center {
                crate::graph::audit_exported_hrep_quantization(
                    env.base_prob,
                    &prep.a_norm,
                    &prep.b_norm,
                    &prep.a_orig,
                    &prep.b_orig,
                    member.radius,
                    env.r_cut,
                )?;
            }
            prep.ambiguous_radius_kept = member.ambiguous_radius_kept;
            added_bytes = added_bytes.saturating_add(prep.estimated_bytes());
            leaf_regions.push(prep);
            Ok(())
        },
    );
    prof.stop(PhaseBucket::ExpLaw, t_law);
    res?;
    Ok(added_bytes)
}

/// Per-leaf single-threaded [`GraphBackend`] running inside `B_j^+` with transactional buffering,
/// memory-limit accounting, primal-degenerate commit staging, and damped budget cut-off.
struct LeafBackend<'w, 'a, 'raw> {
    base_prob: &'a NormalizedProblem<'raw>,
    leaf_prob: &'w NormalizedProblem<'raw>,
    online: OnlineRef<'a, 'raw>,
    z2_sym: Option<(&'a SymmetryGroup, usize)>,
    full_sym: Option<&'a SymmetryGroup>,
    canon_cache: Option<&'w SharedCanonCache>,
    orig_to_ineq: &'a [usize],
    r_cut: f64,
    compute_primal_laws: bool,
    is_psd_or_lp: bool,
    count_only: bool,
    lipschitz_only: bool,
    lip_output_map: Option<&'a OutputMap>,
    lip_row_indices: Option<&'a [usize]>,
    deadline: Option<Instant>,
    stop_flag: &'w AtomicBool,
    degen_committed: &'w HashSet<ActiveSetKey>,

    max_memory_bytes: Option<usize>,
    leaf_mem_cap: Option<usize>,
    sink_bytes_committed: usize,
    base_overhead_bytes: usize,
    leaf_regions_bytes: usize,

    leaf_box: &'w LeafBox,
    split_budget: usize,
    allow_split: bool,
    budget_hit: bool,
    mem_split: bool,
    cached_high_mem_pressure: bool,
    cap_evict_last_vlen: usize,

    visited: LocalVisited,
    fast_q: VecDeque<StackEntry>,
    cold_q: VecDeque<StackEntry>,
    frontier_heap_bytes: usize,
    warm_page_tracker: Arc<AtomicUsize>,
    samples: Vec<CenterSample>,
    sample_seen: usize,

    leaf_count: LeafCountAcc,
    leaf_lipschitz: LeafLipschitzAcc,
    leaf_regions: Vec<PreparedRegion>,
    degen_commits: Vec<LeafDegenCommit>,
    local_degen_seen: HashSet<ActiveSetKey>,
    n_region_cells: usize,
    n_owned_cells: usize,
    split_levels: usize,
    axis_energy: Vec<f64>,
    time_tick: u32,

    kkt_ws: &'w mut KktWorkspace,
    minrep_ws: &'w mut MinrepWorkspace,
    canon_kkt_ws: &'w mut KktWorkspace,
    canon_minrep_ws: &'w mut MinrepWorkspace,
    online_ws: &'w mut OnlineWorkspace,
    idx_buf: &'w mut Vec<usize>,
    canon_idx_buf: &'w mut Vec<usize>,
    orbit_scratch: &'w mut OrbitScratch,
    lip_scratch: &'w mut LipschitzScratch,
    diag: &'w mut SolveDiagnostics,
    prof: &'w mut PhaseProfiler,
}

#[inline]
fn degen_set_bytes(set: &HashSet<ActiveSetKey>, m_ineq: usize) -> usize {
    let cap = set.capacity();
    if cap == 0 {
        return 0;
    }
    let dyn_bytes = if m_ineq > 256 {
        set.len().saturating_mul(
            ((m_ineq + 63) >> 6)
                .saturating_mul(std::mem::size_of::<u64>())
                .saturating_add(16),
        )
    } else {
        0
    };
    cap.saturating_mul(std::mem::size_of::<ActiveSetKey>() + 8)
        .saturating_add(dyn_bytes)
}

impl<'w, 'a: 'w, 'raw: 'a> LeafBackend<'w, 'a, 'raw> {
    #[inline]
    fn shared_overhead_bytes(&self) -> usize {
        self.base_overhead_bytes
    }

    #[inline]
    fn estimated_leaf_dynamic_bytes(&self) -> usize {
        let q_slots = self
            .fast_q
            .capacity()
            .saturating_add(self.cold_q.capacity());
        let q_bytes = q_slots.saturating_mul(std::mem::size_of::<StackEntry>());
        let eff_frontier = self
            .frontier_heap_bytes
            .max(self.warm_page_tracker.load(Ordering::Relaxed));
        self.visited
            .memory_bytes()
            .saturating_add(q_bytes)
            .saturating_add(eff_frontier)
            .saturating_add(self.leaf_regions_bytes)
            .saturating_add(degen_set_bytes(
                &self.local_degen_seen,
                self.base_prob.m_ineq,
            ))
    }

    #[inline]
    fn estimated_leaf_mem_bytes(&self) -> usize {
        self.sink_bytes_committed
            .saturating_add(self.shared_overhead_bytes())
            .saturating_add(self.kkt_ws.memory_bytes())
            .saturating_add(self.minrep_ws.memory_bytes())
            .saturating_add(self.canon_kkt_ws.memory_bytes())
            .saturating_add(self.canon_minrep_ws.memory_bytes())
            .saturating_add(self.orbit_scratch.memory_bytes())
            .saturating_add(self.lip_scratch.memory_bytes())
            .saturating_add(self.estimated_leaf_dynamic_bytes())
    }

    #[cold]
    #[inline(never)]
    fn evict_optional_caches(&mut self) {
        self.kkt_ws.evict_optional_caches();
        self.canon_kkt_ws.evict_optional_caches();
        self.orbit_scratch.clear_and_shrink();
        self.lip_scratch.clear_and_shrink();
        let mut freed = 0usize;
        for entry in self.fast_q.iter_mut().chain(self.cold_q.iter_mut()) {
            freed = freed.saturating_add(evict_entry_optional_caches(entry, self.r_cut));
        }
        self.frontier_heap_bytes = self.frontier_heap_bytes.saturating_sub(freed);
    }

    #[inline]
    fn check_leaf_mem_cap_with_evict(&mut self, cap: usize, vlen: usize) -> bool {
        let est = self.estimated_leaf_mem_bytes();
        self.cached_high_mem_pressure = is_high_mem_pressure(est, cap);
        if est < cap {
            return false;
        }
        let cooldown = (vlen / 16).clamp(256, 8_192);
        if self.cap_evict_last_vlen == 0
            || vlen.saturating_sub(self.cap_evict_last_vlen) >= cooldown
        {
            self.evict_optional_caches();
            self.cap_evict_last_vlen = vlen.max(1);
            let est_after = self.estimated_leaf_mem_bytes();
            self.cached_high_mem_pressure = is_high_mem_pressure(est_after, cap);
            est_after >= cap
        } else {
            true
        }
    }

    #[inline]
    fn mem_cap_allows_split(&mut self, vlen: usize) -> bool {
        let Some(cap) = self.leaf_mem_cap else {
            return false;
        };
        let max_mem = self.max_memory_bytes.unwrap_or(cap);
        if !self.allow_split || vlen < 64 || self.n_owned_cells < MIN_OWNED_REGIONS_TO_SPLIT {
            return false;
        }
        if !self.check_leaf_mem_cap_with_evict(cap, vlen) {
            return false;
        }
        can_split_on_mem_pressure(
            self.allow_split,
            vlen,
            self.n_owned_cells,
            self.n_region_cells,
            self.estimated_leaf_dynamic_bytes(),
            max_mem,
            self.base_prob.p_eff,
        )
    }

    #[inline]
    fn check_non_count_mem_hard(&mut self) -> Result<(), SolveStatus> {
        let Some(max_mem) = self.max_memory_bytes else {
            return Ok(());
        };
        if !self.count_only && !self.lipschitz_only {
            let committed_plus_leaf = self
                .sink_bytes_committed
                .saturating_add(self.leaf_regions_bytes)
                .saturating_add(self.base_overhead_bytes);
            if committed_plus_leaf > max_mem {
                return Err(SolveStatus::MemoryLimitReached);
            }
        }
        let vlen = self.visited.len();
        if self.mem_cap_allows_split(vlen) {
            if let Some(levels) = evaluate_split_decision(
                self.allow_split,
                vlen,
                self.split_budget,
                self.n_owned_cells,
                self.n_region_cells,
                self.fast_q.len().saturating_add(self.cold_q.len()),
                self.base_prob.p_eff,
                true,
            ) {
                self.budget_hit = true;
                self.mem_split = true;
                self.split_levels = levels;
                return Ok(());
            }
        }
        let est = self.estimated_leaf_mem_bytes();
        let cap_basis = self.leaf_mem_cap.unwrap_or(max_mem);
        self.cached_high_mem_pressure = is_high_mem_pressure(est, cap_basis);
        if est > max_mem {
            self.evict_optional_caches();
            let est2 = self.estimated_leaf_mem_bytes();
            self.cached_high_mem_pressure = is_high_mem_pressure(est2, cap_basis);
            if est2 > max_mem {
                let vlen2 = self.visited.len();
                let dyn_bytes = self.estimated_leaf_dynamic_bytes();
                if can_split_on_mem_pressure(
                    self.allow_split,
                    vlen2,
                    self.n_owned_cells,
                    self.n_region_cells,
                    dyn_bytes,
                    max_mem,
                    self.base_prob.p_eff,
                ) {
                    self.budget_hit = true;
                    self.mem_split = true;
                    self.split_levels = 1;
                    return Ok(());
                }
                return Err(SolveStatus::MemoryLimitReached);
            }
        }
        Ok(())
    }

    #[inline]
    fn record_owned_sample(&mut self, owned_point: &[f64], key: &ActiveSetKey) {
        self.n_owned_cells += 1;
        if !self.allow_split || owned_point.len() != self.leaf_box.p() {
            return;
        }
        push_reservoir_sample(
            &mut self.samples,
            &mut self.sample_seen,
            MAX_SPLIT_SAMPLES,
            owned_point,
            key,
        );
        self.maybe_trigger_budget_split();
    }

    #[inline]
    fn maybe_trigger_budget_split(&mut self) {
        if !self.allow_split || self.budget_hit {
            return;
        }
        let vlen = self.visited.len();
        let mem_hit = self.mem_cap_allows_split(vlen);
        if let Some(levels) = evaluate_split_decision(
            self.allow_split,
            vlen,
            self.split_budget,
            self.n_owned_cells,
            self.n_region_cells,
            self.fast_q.len().saturating_add(self.cold_q.len()),
            self.base_prob.p_eff,
            mem_hit,
        ) {
            self.budget_hit = true;
            self.mem_split = mem_hit;
            self.split_levels = levels;
        }
    }

    #[inline]
    fn pop_next(&mut self) -> Option<StackEntry> {
        let entry = self.fast_q.pop_front().or_else(|| self.cold_q.pop_front());
        if let Some(ref e) = entry {
            self.frontier_heap_bytes = self
                .frontier_heap_bytes
                .saturating_sub(e.heap_bytes_cached());
        }
        entry
    }

    #[inline]
    fn emit_env(&self) -> LeafEmitEnv<'w, 'raw> {
        LeafEmitEnv {
            base_prob: self.base_prob,
            z2_sym: self.z2_sym,
            full_sym: self.full_sym,
            canon_cache: self.canon_cache,
            leaf_box: self.leaf_box,
            r_cut: self.r_cut,
            compute_primal_laws: self.compute_primal_laws,
            is_psd_or_lp: self.is_psd_or_lp,
            count_only: self.count_only,
            lipschitz_only: self.lipschitz_only,
            lip_output_map: self.lip_output_map,
            lip_row_indices: self.lip_row_indices,
            deadline: self.deadline,
        }
    }

    fn emit_fast_interior(
        &mut self,
        sys: &KktSystem,
        center: &[f64],
        radius: f64,
        r_lower_64: f64,
        is_radius_lower_bound: bool,
        facets: &FacetBatch,
    ) -> Result<(), SolveStatus> {
        self.record_owned_sample(center, &sys.key);
        if self.budget_hit {
            return Ok(());
        }
        let env = self.emit_env();
        let added = emit_fast_interior_common(
            env,
            sys,
            center,
            radius,
            r_lower_64,
            is_radius_lower_bound,
            facets,
            self.canon_kkt_ws,
            self.canon_idx_buf,
            self.orbit_scratch,
            self.lip_scratch,
            self.prof,
            &mut self.leaf_count,
            &mut self.leaf_lipschitz,
            &mut self.leaf_regions,
        )?;
        if added > 0 {
            self.leaf_regions_bytes = self.leaf_regions_bytes.saturating_add(added);
            self.check_non_count_mem_hard()?;
        }
        Ok(())
    }

    fn emit_slow_cross_cut(
        &mut self,
        cur_key: &ActiveSetKey,
        sub_n_facets: usize,
        sub_is_degen_primal: bool,
    ) -> Result<(), SolveStatus> {
        let env = self.emit_env();
        let degen_committed = self.degen_committed;
        let (allow_split, split_budget, vlen, n_reg, flen) = (
            self.allow_split,
            self.split_budget,
            self.visited.len(),
            self.n_region_cells,
            self.fast_q.len().saturating_add(self.cold_q.len()),
        );
        let mem_hit = self.mem_cap_allows_split(vlen);
        let (samples, sample_seen, n_owned, budget_hit, mem_split, split_levels) = (
            &mut self.samples,
            &mut self.sample_seen,
            &mut self.n_owned_cells,
            &mut self.budget_hit,
            &mut self.mem_split,
            &mut self.split_levels,
        );
        let added = emit_slow_cross_cut_common(
            env,
            cur_key,
            sub_n_facets,
            sub_is_degen_primal,
            self.canon_kkt_ws,
            self.canon_minrep_ws,
            self.canon_idx_buf,
            self.orbit_scratch,
            self.lip_scratch,
            self.diag,
            self.prof,
            |pt, key| {
                *n_owned += 1;
                if allow_split && pt.len() == env.leaf_box.p() {
                    push_reservoir_sample(samples, sample_seen, MAX_SPLIT_SAMPLES, pt, key);
                }
                if allow_split && !*budget_hit {
                    if let Some(lv) = evaluate_split_decision(
                        allow_split,
                        vlen,
                        split_budget,
                        *n_owned,
                        n_reg,
                        flen,
                        env.base_prob.p_eff,
                        mem_hit,
                    ) {
                        *budget_hit = true;
                        *mem_split = mem_hit;
                        *split_levels = lv;
                    }
                }
                *budget_hit
            },
            |rep_k| !degen_committed.is_empty() && degen_committed.contains(rep_k),
            &mut self.local_degen_seen,
            &mut self.leaf_count,
            &mut self.leaf_lipschitz,
            &mut self.leaf_regions,
            &mut self.degen_commits,
        )?;
        if added > 0 {
            self.leaf_regions_bytes = self.leaf_regions_bytes.saturating_add(added);
            self.check_non_count_mem_hard()?;
        }
        Ok(())
    }
}

impl<'w, 'a, 'raw: 'a> GraphBackend<'w, 'raw> for LeafBackend<'w, 'a, 'raw>
where
    'a: 'w,
    'raw: 'w,
{
    #[inline]
    fn params(&self) -> GraphParams<'w, 'raw> {
        GraphParams {
            prob: self.leaf_prob,
            online: self.online,
            sym: self.full_sym,
            r_cut: self.r_cut,
            compute_primal_laws: self.compute_primal_laws,
            is_psd_or_lp: self.is_psd_or_lp,
            deadline: self.deadline,
        }
    }

    #[inline]
    fn orig_to_ineq(&self) -> &[usize] {
        self.orig_to_ineq
    }

    #[inline]
    fn scratch(&mut self) -> BackendScratch<'_> {
        BackendScratch {
            kkt_ws: self.kkt_ws,
            minrep_ws: self.minrep_ws,
            online_ws: self.online_ws,
            diag: self.diag,
            prof: self.prof,
            idx_buf: self.idx_buf,
        }
    }

    #[inline]
    fn is_stop_requested(&self) -> bool {
        self.budget_hit || self.stop_flag.load(Ordering::Acquire)
    }

    #[inline(always)]
    fn is_high_mem_pressure(&self) -> bool {
        self.cached_high_mem_pressure
    }

    #[inline]
    fn check_periodic_limits(&mut self) -> Result<(), SolveStatus> {
        if self.stop_flag.load(Ordering::Acquire) {
            return Err(SolveStatus::TimeLimitReached);
        }
        let tick = self.time_tick;
        self.time_tick = tick.wrapping_add(1);
        if (tick & 31) == 0 {
            if let Some(dl) = self.deadline {
                if Instant::now() >= dl {
                    return Err(SolveStatus::TimeLimitReached);
                }
            }
            if self.max_memory_bytes.is_some() {
                self.check_non_count_mem_hard()?;
            }
        }
        Ok(())
    }

    #[inline(always)]
    fn visited_is_local_small64(&self) -> bool {
        self.visited.is_small64()
    }

    #[inline(always)]
    fn visited_prefetch_hash(&self, hash: u64) {
        self.visited.prefetch_hash(hash);
    }

    #[inline]
    fn visited_get_raw(&self, key: &ActiveSetKey, hash: u64) -> Option<VisitedEntry> {
        self.visited.get_raw_with_hash(key, hash)
    }

    #[inline]
    fn visited_get_raw_dyn(&self, words: &[u64], hash: u64) -> Option<VisitedEntry> {
        self.visited.get_raw_dyn_words_with_hash(words, hash)
    }

    #[inline]
    fn visited_claim_unless_licq(
        &mut self,
        key: &ActiveSetKey,
        hash: u64,
        skip_write_licq: bool,
        skip_write_clause: bool,
    ) -> Result<ClaimOutcome, SolveStatus> {
        match self.visited.get_raw_with_hash(key, hash) {
            Some(ve) => Ok(ClaimOutcome::Existing(ve)),
            None => {
                if skip_write_licq && !key.is_empty() {
                    self.kkt_ws.sync_from_shared_licq();
                    if self.kkt_ws.cache.is_licq_superset(key) {
                        return Ok(ClaimOutcome::PrunedLicq);
                    }
                }
                if skip_write_clause {
                    self.kkt_ws.sync_from_shared_clauses();
                    if self.kkt_ws.cache.clause_cache.is_cand_infeasible(key) {
                        return Ok(ClaimOutcome::PrunedClause);
                    }
                }
                Ok(ClaimOutcome::Claimed)
            }
        }
    }

    #[inline]
    fn visited_finish(&mut self, key: ActiveSetKey, hash: u64, state: CellState) {
        self.visited.insert_if_absent_with_hash(key, hash, state);
        self.maybe_trigger_budget_split();
    }

    #[inline]
    fn enqueue_child(&mut self, pending: PendingEntry, first_hint: Option<EntryFacetHint>) {
        let frontier_hard = self.leaf_mem_cap.map_or(LEAF_FRONTIER_HARD_BYTES, |cap| {
            LEAF_FRONTIER_HARD_BYTES.min(cap / 4)
        });
        let frontier_soft = frontier_hard - frontier_hard / 4;
        let entry_budget = if pending.used_tier2() {
            frontier_hard
        } else {
            frontier_soft
        };
        let q_len = self.fast_q.len() + self.cold_q.len();
        let budget = if let Some(lim) = self
            .max_memory_bytes
            .filter(|&l| l >= LARGE_MEM_WARM_THRESH_BYTES)
        {
            let cap_basis = self.leaf_mem_cap.unwrap_or(lim);
            let warm_hard = (cap_basis / 4).max(LEAF_FRONTIER_HARD_BYTES.min(cap_basis / 3));
            let high_pressure = is_high_mem_pressure(self.estimated_leaf_mem_bytes(), cap_basis);
            let hit_hard = high_pressure
                || self.frontier_heap_bytes >= warm_hard
                || self.frontier_heap_bytes.saturating_mul(3) >= lim;
            EnqueueBudget {
                tight_mem_cap: false,
                hit_hard,
                can_inline_sys: !hit_hard && self.frontier_heap_bytes < entry_budget,
                can_inline_dual: !hit_hard && self.frontier_heap_bytes < frontier_soft,
                can_inline_hint: q_len < 16_384 && self.frontier_heap_bytes < frontier_hard,
            }
        } else {
            let tight_mem = self.max_memory_bytes.is_some_and(|lim| lim < 512 * 1024);
            let hit_hard = tight_mem || self.frontier_heap_bytes >= frontier_hard;
            EnqueueBudget {
                tight_mem_cap: tight_mem,
                hit_hard,
                can_inline_sys: !hit_hard && self.frontier_heap_bytes < entry_budget,
                can_inline_dual: !hit_hard && self.frontier_heap_bytes < frontier_soft,
                can_inline_hint: q_len < 16_384,
            }
        };
        let (entry, eb) = pending.into_stack_entry(first_hint, budget, self.kkt_ws);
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

    fn emit_prepared_regions(&mut self, batch: Vec<PreparedRegion>) -> Result<(), SolveStatus> {
        let added = emit_prepared_regions_common(
            self.count_only,
            self.lipschitz_only,
            self.base_prob.n_orig,
            self.base_prob.p_orig,
            self.lip_output_map,
            self.lip_row_indices,
            self.lip_scratch,
            batch,
            &mut self.leaf_count,
            &mut self.leaf_lipschitz,
            &mut self.leaf_regions,
        );
        if added > 0 {
            self.leaf_regions_bytes = self.leaf_regions_bytes.saturating_add(added);
            self.check_non_count_mem_hard()?;
        }
        Ok(())
    }

    #[inline]
    fn is_clipped_leaf(&self) -> bool {
        self.leaf_box.has_any_artificial_cut()
    }

    fn emit_clipped_deferred_region(
        &mut self,
        sys: &KktSystem,
        facets: &FacetBatch,
        reason: String,
    ) -> Result<(), SolveStatus> {
        if !self.leaf_box.has_any_artificial_cut() {
            return Err(SolveStatus::NumericalError { reason });
        }
        if self.budget_hit {
            return Ok(());
        }
        self.n_region_cells += 1;
        let p_eff = self.base_prob.p_eff;
        if self.allow_split {
            accumulate_axis_energy(
                facets,
                self.base_prob.k_th_norm,
                p_eff,
                &mut self.axis_energy,
            );
        }
        self.emit_slow_cross_cut(&sys.key, facets.len(), sys.is_degen_primal)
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
        if self.budget_hit {
            return Ok(());
        }
        self.n_region_cells += 1;
        let p_eff = self.base_prob.p_eff;
        if self.allow_split {
            accumulate_axis_energy(
                facets,
                self.base_prob.k_th_norm,
                p_eff,
                &mut self.axis_energy,
            );
        }
        if is_strictly_interior_certified(
            sys,
            facets,
            center,
            r_lower_64,
            self.r_cut,
            self.minrep_ws.timed_out,
            self.base_prob.k_th_norm,
            self.leaf_box,
            p_eff,
        ) {
            self.emit_fast_interior(
                sys,
                center,
                radius,
                r_lower_64,
                is_radius_lower_bound,
                facets,
            )
        } else {
            self.emit_slow_cross_cut(&sys.key, facets.len(), sys.is_degen_primal)
        }
    }
}

/// 2-pass Modified Gram-Schmidt projection of `work` orthogonal to `basis`, returning `||work||_2`.
#[inline]
fn mgs_orth_project(basis: &[Vec<f64>], work: &mut [f64]) -> f64 {
    for _ in 0..2 {
        for q in basis {
            let dot = neumaier_dot(q, work);
            for (w, &qv) in work.iter_mut().zip(q.iter()) {
                *w = fmadd(-dot, qv, *w);
            }
        }
    }
    neumaier_dot(work, work).sqrt()
}

enum DirProbe {
    WidthOk(Vec<f64>, Vec<f64>),
    ThinOrEmpty,
    NeedEscalate,
    Undecided,
}

/// Probe `min/max dir^T theta` over the joint projection `(lp_a, lp_b)` with box-free certification.
#[allow(clippy::too_many_arguments)]
fn probe_dir_minmax_lp(
    d: usize,
    n_red: usize,
    p_eff: usize,
    dir: &[f64],
    lp_a: &[f64],
    lp_b: &[f64],
    box_row_start: usize,
    box_row_end: usize,
    box_scaled: f64,
    width_tol: f64,
    deadline: Option<Instant>,
    c: &mut [f64],
) -> Result<DirProbe, SolveStatus> {
    let is_box_active = |y: &[f64]| -> bool {
        y.get(box_row_start..box_row_end)
            .is_some_and(|ys| ys.iter().any(|&v| v > 1e-15 || v * box_scaled > 1e-12))
    };
    let mut lo_pair: Option<(f64, Vec<f64>, bool)> = None;
    let mut hi_pair: Option<(f64, Vec<f64>, bool)> = None;
    for (is_max, sgn) in [(false, 1.0f64), (true, -1.0f64)] {
        if deadline.is_some_and(|dl| Instant::now() >= dl) {
            return Err(SolveStatus::TimeLimitReached);
        }
        c.fill(0.0);
        for t in 0..p_eff {
            c[n_red + t] = sgn * dir[t];
        }
        let mut lp = DualSimplexLp::new(d, c, lp_a, lp_b);
        lp.set_deadline(deadline);
        let cert = lp.solve();
        match cert.status {
            LpStatus::Optimal => {
                let th = cert.x[n_red..n_red + p_eff].to_vec();
                let val = neumaier_dot(dir, &th);
                let ba = is_box_active(&cert.y);
                if is_max {
                    hi_pair = Some((val, th, ba));
                } else {
                    lo_pair = Some((val, th, ba));
                }
            }
            LpStatus::Infeasible => {
                return Ok(if is_box_active(&cert.y) {
                    DirProbe::NeedEscalate
                } else {
                    DirProbe::ThinOrEmpty
                });
            }
            LpStatus::IterationLimit if deadline.is_some_and(|dl| Instant::now() >= dl) => {
                return Err(SolveStatus::TimeLimitReached);
            }
            _ => {}
        }
    }
    let (Some((lo_u, th_lo, ba_lo)), Some((hi_u, th_hi, ba_hi))) = (lo_pair, hi_pair) else {
        return Ok(DirProbe::Undecided);
    };
    if hi_u - lo_u < width_tol {
        Ok(if ba_lo || ba_hi {
            DirProbe::NeedEscalate
        } else {
            DirProbe::ThinOrEmpty
        })
    } else {
        Ok(DirProbe::WidthOk(th_lo, th_hi))
    }
}

/// Rare fallback LP probe: computes coordinate-wise and oblique-normal min/max of `theta` over
/// the feasible projection `K_feas cap B_j^+` (`A z - B_th theta <= b, theta in K_norm cap B_j^+,
/// ||z||_inf <= z_box`) using exponent-domain row scaling and an adaptive `z_box` ladder up to
/// `MAX_Z_BOX = 1e100`.
///
/// Returns:
/// - `Ok(None)` ONLY when certified infeasible or narrower than `2 * r_cut` along some direction
///   without relying on the artificial `|z| <= z_box` bounds (box-free dual certificate);
/// - `Ok(Some(witnesses))` with feasible boundary witness points (or an empty witness list when
///   fail-closed because artificial `z_box` bounds remain active at `MAX_Z_BOX`).
pub(crate) fn probe_leaf_feasible_projection(
    prob: &NormalizedProblem<'_>,
    r_cut: f64,
    z_box: f64,
    deadline: Option<Instant>,
) -> Result<Option<Vec<Vec<f64>>>, SolveStatus> {
    const MAX_Z_BOX: f64 = 1e100;
    let (n_red, p_eff) = (prob.n_red, prob.p_eff);
    let d = n_red + p_eff;
    let width_tol = 2.0 * r_cut - 1e-12;
    let mut cur_z_box = z_box
        .max((estimate_primal_scale_hint(prob) * 1e3).min(MAX_Z_BOX))
        .min(MAX_Z_BOX);

    loop {
        let z_exp = pow2_z_exp_for_box(cur_z_box);
        let z_scale = f64::from_bits(((1023 + z_exp) as u64) << 52);
        let box_scaled = cur_z_box / z_scale;

        let n_rows = prob.m_ineq + prob.k_th_norm + 2 * p_eff + 2 * n_red;
        let mut lp_a = Vec::with_capacity(n_rows * d);
        let mut lp_b = Vec::with_capacity(n_rows);

        if !push_scaled_joint_ineq_rows(prob, z_exp, false, &mut lp_a, &mut lp_b) {
            return Ok(Some(Vec::new()));
        }
        for c_idx in 0..prob.k_th_norm {
            let row = &prob.a_th_norm[c_idx * p_eff..(c_idx + 1) * p_eff];
            lp_a.resize(lp_a.len() + n_red, 0.0);
            lp_a.extend_from_slice(row);
            lp_b.push(prob.b_th_norm[c_idx]);
        }
        for t in 0..p_eff {
            for sgn in [1.0f64, -1.0f64] {
                for col in 0..d {
                    lp_a.push(if col == n_red + t { sgn } else { 0.0 });
                }
                lp_b.push(1.0);
            }
        }
        let box_row_start = lp_b.len();
        for j in 0..n_red {
            for sgn in [1.0f64, -1.0f64] {
                for col in 0..d {
                    lp_a.push(if col == j { sgn } else { 0.0 });
                }
                lp_b.push(box_scaled);
            }
        }
        let box_row_end = lp_b.len();

        let mut need_escalate = false;
        let mut witnesses: Vec<Vec<f64>> = Vec::with_capacity(2 * p_eff);
        let mut c = vec![0.0f64; d];
        let mut axis_dir = vec![0.0f64; p_eff];
        for dim in 0..p_eff {
            axis_dir.fill(0.0);
            axis_dir[dim] = 1.0;
            match probe_dir_minmax_lp(
                d,
                n_red,
                p_eff,
                &axis_dir,
                &lp_a,
                &lp_b,
                box_row_start,
                box_row_end,
                box_scaled,
                width_tol,
                deadline,
                &mut c,
            )? {
                DirProbe::WidthOk(th_lo, th_hi) => {
                    witnesses.push(th_lo);
                    witnesses.push(th_hi);
                }
                DirProbe::ThinOrEmpty => return Ok(None),
                DirProbe::NeedEscalate => {
                    need_escalate = true;
                    break;
                }
                DirProbe::Undecided => {}
            }
        }
        if !need_escalate && p_eff > 1 && witnesses.len() >= 2 {
            // Oblique thin-slice & affine-rank check via pivoted 2-pass Modified Gram-Schmidt
            // plus orthogonal-complement LP width probes on the exact projection `(lp_a, lp_b)`.
            let mut i_best = 0usize;
            let mut best_d2 = -1.0f64;
            for i in 0..witnesses.len() {
                for j in (i + 1)..witnesses.len() {
                    let d2 = (0..p_eff).fold(0.0f64, |acc, t| {
                        let diff = witnesses[j][t] - witnesses[i][t];
                        fmadd(diff, diff, acc)
                    });
                    if d2 > best_d2 {
                        best_d2 = d2;
                        i_best = i;
                    }
                }
            }
            let w0 = witnesses[i_best].clone();
            let mut basis: Vec<Vec<f64>> = Vec::with_capacity(p_eff);
            let mut work = vec![0.0f64; p_eff];
            let mut best_vec = vec![0.0f64; p_eff];

            while basis.len() < p_eff {
                let mut max_norm = 0.0f64;
                for w in &witnesses {
                    for t in 0..p_eff {
                        work[t] = w[t] - w0[t];
                    }
                    let nrm = mgs_orth_project(&basis, &mut work);
                    if nrm > max_norm {
                        max_norm = nrm;
                        best_vec.copy_from_slice(&work);
                    }
                }
                if max_norm <= 1e-15 {
                    break;
                }
                let inv = 1.0 / max_norm;
                for v in &mut best_vec {
                    *v *= inv;
                }
                let (mut lo_w, mut hi_w) = (f64::INFINITY, f64::NEG_INFINITY);
                for w in &witnesses {
                    let proj = neumaier_dot(&best_vec, w);
                    lo_w = lo_w.min(proj);
                    hi_w = hi_w.max(proj);
                }
                if hi_w - lo_w < width_tol {
                    break;
                }
                basis.push(best_vec.clone());
            }

            while basis.len() < p_eff {
                let mut max_norm = 0.0f64;
                for ej in 0..p_eff {
                    work.fill(0.0);
                    work[ej] = 1.0;
                    let nrm = mgs_orth_project(&basis, &mut work);
                    if nrm > max_norm {
                        max_norm = nrm;
                        best_vec.copy_from_slice(&work);
                    }
                }
                if max_norm <= 1e-15 {
                    break;
                }
                let inv = 1.0 / max_norm;
                for v in &mut best_vec {
                    *v *= inv;
                }
                match probe_dir_minmax_lp(
                    d,
                    n_red,
                    p_eff,
                    &best_vec,
                    &lp_a,
                    &lp_b,
                    box_row_start,
                    box_row_end,
                    box_scaled,
                    width_tol,
                    deadline,
                    &mut c,
                )? {
                    DirProbe::WidthOk(th_lo, th_hi) => {
                        for t in 0..p_eff {
                            work[t] = th_hi[t] - th_lo[t];
                        }
                        witnesses.push(th_lo);
                        witnesses.push(th_hi);
                        let nrm = mgs_orth_project(&basis, &mut work);
                        if nrm > 1e-15 {
                            let inv_n = 1.0 / nrm;
                            for v in &mut work {
                                *v *= inv_n;
                            }
                            basis.push(work.clone());
                        } else {
                            basis.push(best_vec.clone());
                        }
                    }
                    DirProbe::ThinOrEmpty => return Ok(None),
                    DirProbe::NeedEscalate => {
                        need_escalate = true;
                        break;
                    }
                    DirProbe::Undecided => break,
                }
            }
        }
        if need_escalate {
            if cur_z_box < MAX_Z_BOX {
                let next_box = (cur_z_box * 1e6).min(MAX_Z_BOX);
                if next_box > cur_z_box {
                    cur_z_box = next_box;
                    continue;
                }
            }
            return Ok(Some(Vec::new()));
        }
        return Ok(Some(witnesses));
    }
}

/// Deterministic unit direction generator for multi-direction inscribed-ball rescue sampling.
fn deterministic_unit_dir(seed_idx: usize, p: usize, out: &mut [f64]) {
    let mut state = ((seed_idx as u64).wrapping_add(1)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let mut norm2 = 0.0f64;
    for d in 0..p {
        state ^= state >> 30;
        state = state.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        state ^= state >> 27;
        state = state.wrapping_mul(0x94D0_49BB_1331_11EB);
        state ^= state >> 31;
        // Map top 53 bits uniformly into [-1.0, 1.0].
        let u = ((state >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
        let v = 2.0 * u - 1.0;
        out[d] = v;
        norm2 = fmadd(v, v, norm2);
    }
    let norm = norm2.sqrt();
    if norm > 1e-15 {
        let inv = 1.0 / norm;
        for v in out.iter_mut() {
            *v *= inv;
        }
    } else if p > 0 {
        out.fill(0.0);
        out[seed_idx % p] = 1.0;
    }
}

/// Seed `LeafBackend` inside `B_j^+`:
/// 1. Try handed-down `seed_key` from parent split (`0` LPs / `0` `OnlineSolver` calls).
/// 2. Try unconstrained `theta = 0` fast-path if `0 in B_j^+` and `w_const >= 0`.
/// 3. Solve `B_j^+ cap K_norm` Chebyshev LP (`r_upper_64 < r_cut` => provably empty leaf).
/// 4. Find feasible seed via `find_feasible_seed_theta` + box-clamped axial perturbations.
/// 5. Rare fallback: certify projection span via `probe_leaf_feasible_projection` and run
///    deterministic multi-direction sampling inside the `solve_joint_feasibility_cheb_ball_adaptive` inscribed
///    ball + projection centroid; fail-closed (`Err(SolveStatus::NumericalError)`) if a certified
///    non-thin feasible leaf still cannot be seeded (never silently swallows a feasible leaf).
fn seed_leaf_box<'w, 'a, 'raw>(
    backend: &mut LeafBackend<'w, 'a, 'raw>,
    lb_pad: &[f64],
    ub_pad: &[f64],
    hint_seed_key: Option<ActiveSetKey>,
) -> Result<(), SolveStatus>
where
    'a: 'w,
    'raw: 'a + 'w,
{
    let prob = backend.leaf_prob;
    let p_eff = prob.p_eff;
    let r_cut = backend.r_cut;

    let prefer_center_seed =
        backend.split_budget >= 10_000 && backend.leaf_box.has_any_artificial_cut();

    if !prefer_center_seed {
        if let Some(sk) = hint_seed_key.as_ref() {
            let (st, _) = classify_candidate_with_cover(backend, sk.clone(), None, None, None)?;
            if st.is_expandable() || backend.budget_hit {
                return Ok(());
            }
        }
    }

    if !prefer_center_seed
        && prob.class == ProblemClass::StrictConvexQp
        && prob.b_th_norm.iter().all(|&b| b >= 0.0)
        && prob
            .w_const
            .as_deref()
            .is_some_and(|wc| wc.iter().all(|&w| w >= 0.0))
    {
        let (st, _) = classify_candidate_with_cover(
            backend,
            ActiveSetKey::empty(prob.m_ineq),
            None,
            None,
            None,
        )?;
        if st.is_expandable() || backend.budget_hit {
            return Ok(());
        }
    }

    if backend.deadline.is_some_and(|dl| Instant::now() >= dl) {
        return Err(SolveStatus::TimeLimitReached);
    }

    let is_uncut_root = backend.leaf_box.depth == 0 && !backend.leaf_box.has_any_artificial_cut();
    let mut root_k_thin = false;

    // Domain polytope `K_norm cap B_j^+` Chebyshev ball (0 LPs when `base_prob.k_th_norm == 0`).
    let (k_center, k_rad) = if backend.base_prob.k_th_norm == 0 {
        let mut c = Vec::with_capacity(p_eff);
        let mut min_half = f64::INFINITY;
        for d in 0..p_eff {
            let half = 0.5 * (ub_pad[d] - lb_pad[d]);
            if half < min_half {
                min_half = half;
            }
            c.push(0.5 * lb_pad[d] + 0.5 * ub_pad[d]);
        }
        if min_half < r_cut {
            return Ok(());
        }
        (c, min_half.max(0.0))
    } else if prob.k_th_norm == 0 {
        (vec![0.0f64; p_eff], 1.0f64)
    } else {
        let k_cheb = solve_chebyshev_ball_lp_with_cert_deadline(
            &prob.a_th_norm,
            &prob.b_th_norm,
            Some(&prob.b_th_norm_err),
            prob.k_th_norm,
            p_eff,
            true,
            None,
            None,
            backend.deadline,
        );
        if k_cheb.status == ChebStatus::Infeasible || k_cheb.r_upper_64 < 0.0 {
            return if is_uncut_root {
                Err(SolveStatus::EmptyParameterDomain)
            } else {
                Ok(())
            };
        }
        if k_cheb.status != ChebStatus::Optimal {
            if backend.deadline.is_some_and(|dl| Instant::now() >= dl) {
                return Err(SolveStatus::TimeLimitReached);
            }
            return Err(SolveStatus::NumericalError {
                reason: "leaf domain Chebyshev LP failed".to_string(),
            });
        }
        if k_cheb.r_upper_64 < r_cut {
            if is_uncut_root {
                // On the uncut root, still probe `OnlineSolver` at `k_center` before accepting
                // a zero-measure `Solved(0)` so infeasible/unbounded/ill-conditioned roots
                // report the exact same terminal status as monolithic seeding.
                root_k_thin = true;
            } else {
                return Ok(());
            }
        }
        (k_cheb.center.into_vec(), k_cheb.radius.max(0.0))
    };

    let online = backend.online.get()?;
    let seed_theta = match find_feasible_seed_theta(
        prob,
        online,
        &k_center,
        backend.online_ws,
        backend.deadline,
    )? {
        Some(th) => th,
        None => {
            return if is_uncut_root {
                Err(SolveStatus::Infeasible)
            } else {
                Ok(())
            };
        }
    };

    let saw_numerical_error = std::cell::Cell::new(false);
    let mut theta_orig = vec![0.0f64; prob.p_orig];
    let mut try_point = |b: &mut LeafBackend<'w, 'a, 'raw>,
                         th_norm: &[f64]|
     -> Result<bool, SolveStatus> {
        if b.budget_hit {
            return Ok(true);
        }
        if b.deadline.is_some_and(|dl| Instant::now() >= dl) {
            return Err(SolveStatus::TimeLimitReached);
        }
        for d in 0..p_eff {
            let v = th_norm[d];
            if !(v >= lb_pad[d] - 1e-12 && v <= ub_pad[d] + 1e-12) {
                return Ok(false);
            }
        }
        for c in 0..prob.k_th_norm {
            let row = &prob.a_th_norm[c * p_eff..(c + 1) * p_eff];
            if neumaier_dot(row, th_norm) > prob.b_th_norm[c] + 1e-11 {
                return Ok(false);
            }
        }
        prob.theta_norm_to_orig(th_norm, &mut theta_orig);
        b.online_ws.set_deadline(b.deadline);
        let sol = online.solve_at_into(&theta_orig, b.online_ws);
        match sol.status {
            OnlineStatus::Unbounded => Err(SolveStatus::Unbounded),
            OnlineStatus::NonConvex => Err(SolveStatus::NonConvex),
            OnlineStatus::Infeasible => Ok(false),
            OnlineStatus::NumericalError => {
                if b.deadline.is_some_and(|dl| Instant::now() >= dl) {
                    return Err(SolveStatus::TimeLimitReached);
                }
                saw_numerical_error.set(true);
                let (st, _) = classify_candidate_with_cover(
                    b,
                    ActiveSetKey::empty(prob.m_ineq),
                    None,
                    None,
                    None,
                )?;
                Ok(st.is_expandable() || !b.fast_q.is_empty() || !b.cold_q.is_empty())
            }
            OnlineStatus::Optimal => {
                let key = key_from_orig_active_map(b.orig_to_ineq, prob.m_ineq, &sol.active_set);
                let (st, _) = classify_candidate_with_cover(b, key.clone(), None, None, None)?;
                if st.is_expandable() || b.budget_hit {
                    return Ok(true);
                }
                let tight_key = key_from_tight_at_raw(prob, &sol.z, &theta_orig);
                if tight_key != key {
                    let (st2, _) =
                        classify_candidate_with_cover(b, tight_key.clone(), None, None, None)?;
                    if st2.is_expandable() || b.budget_hit {
                        return Ok(true);
                    }
                }
                let s_d = compute_dual_scale_orig(prob.raw, &theta_orig);
                let lam_tol = 1e-10 * s_d;
                let strict_orig: Vec<usize> = sol
                    .active_set
                    .iter()
                    .copied()
                    .filter(|&orig_i| sol.lambda[orig_i] > lam_tol)
                    .collect();
                if strict_orig.len() < sol.active_set.len() {
                    let skey = key_from_orig_active_map(b.orig_to_ineq, prob.m_ineq, &strict_orig);
                    let (st3, _) = classify_candidate_with_cover(b, skey, None, None, None)?;
                    if st3.is_expandable() || b.budget_hit {
                        return Ok(true);
                    }
                }
                for cand_key in extract_caratheodory_licq_keys(
                    prob,
                    b.orig_to_ineq,
                    &sol.active_set,
                    &sol.lambda,
                    &tight_key,
                    s_d,
                ) {
                    if cand_key != key {
                        let (st_c, _) =
                            classify_candidate_with_cover(b, cand_key, None, None, None)?;
                        if st_c.is_expandable() || b.budget_hit {
                            return Ok(true);
                        }
                    }
                }
                let (st4, _) = classify_candidate_with_cover(
                    b,
                    ActiveSetKey::empty(prob.m_ineq),
                    None,
                    None,
                    None,
                )?;
                Ok(st4.is_expandable() || b.budget_hit)
            }
        }
    };

    if try_point(backend, &seed_theta)? {
        return Ok(());
    }
    if root_k_thin {
        if saw_numerical_error.get() {
            return Err(SolveStatus::NumericalError {
                reason:
                    "seeding failed: OnlineSolver reported NumericalError with 0 seeded regions"
                        .to_string(),
            });
        }
        return Ok(());
    }
    if prefer_center_seed {
        if let Some(sk) = hint_seed_key {
            let (st, _) = classify_candidate_with_cover(backend, sk, None, None, None)?;
            if st.is_expandable() || backend.budget_hit {
                return Ok(());
            }
        }
    }

    let mut min_w = f64::INFINITY;
    for d in 0..p_eff {
        min_w = min_w.min((ub_pad[d] - lb_pad[d]).max(0.0));
    }
    let prop_step = (0.1 * min_w).max(r_cut);
    let mut pt = seed_theta.clone();
    for &step in &[
        r_cut,
        (10.0 * r_cut).min(1e-4),
        prop_step,
        1e-3,
        1e-2,
        1e-1,
        0.35,
    ] {
        let d_step = step.max(r_cut);
        for dim in 0..p_eff {
            for sign in [1.0f64, -1.0f64] {
                pt.copy_from_slice(&seed_theta);
                pt[dim] = fmadd(sign, d_step, pt[dim]).clamp(lb_pad[dim], ub_pad[dim]);
                if try_point(backend, &pt)? {
                    return Ok(());
                }
            }
        }
        for sign in [1.0f64, -1.0f64] {
            for j in 0..p_eff {
                let s = if j % 2 == 0 { sign } else { -sign };
                pt[j] = fmadd(s, d_step, seed_theta[j]).clamp(lb_pad[j], ub_pad[j]);
            }
            if try_point(backend, &pt)? {
                return Ok(());
            }
        }
    }

    // Rare fallback: certify whether `K_feas cap B_j^+` is provably empty / thinner than
    // `2 * r_cut` along some coordinate; otherwise sample deterministically inside the inscribed
    // ball from `solve_joint_feasibility_cheb_ball_adaptive` and around the strict-interior centroid, and
    // fail-closed (`NumericalError`) if all samples still fail.
    let witnesses = match probe_leaf_feasible_projection(prob, r_cut, 1e12, backend.deadline)? {
        Some(w) => w,
        None if !saw_numerical_error.get() => return Ok(()),
        None => Vec::new(),
    };

    let mut anchors: Vec<(Vec<f64>, f64)> = Vec::new();
    if !witnesses.is_empty() {
        let mut bar = vec![0.0f64; p_eff];
        let inv_w = 1.0 / (witnesses.len() as f64);
        for w in &witnesses {
            for d in 0..p_eff {
                bar[d] = fmadd(w[d], inv_w, bar[d]);
            }
        }
        if try_point(backend, &bar)? {
            return Ok(());
        }
        for w in &witnesses {
            for d in 0..p_eff {
                pt[d] = (0.5 * bar[d] + 0.5 * w[d]).clamp(lb_pad[d], ub_pad[d]);
            }
            if try_point(backend, &pt)? {
                return Ok(());
            }
        }
        anchors.push((bar, (0.25 * min_w).max(10.0 * r_cut)));
    }

    if let Some((LpStatus::Optimal, th_ball, r_ball)) =
        solve_joint_feasibility_cheb_ball_adaptive(prob, backend.deadline)
    {
        if try_point(backend, &th_ball)? {
            return Ok(());
        }
        let r_eff = r_ball.max(k_rad).min(0.5 * min_w).max(10.0 * r_cut);
        anchors.push((th_ball, r_eff));
    }
    if anchors.is_empty() {
        anchors.push((seed_theta.clone(), (0.25 * min_w).max(10.0 * r_cut)));
    }

    let mut dir = vec![0.0f64; p_eff];
    for (anchor, r_eff) in &anchors {
        for dir_idx in 0..32 {
            deterministic_unit_dir(dir_idx, p_eff, &mut dir);
            for &frac in &[0.15_f64, 0.35_f64, 0.65_f64, 0.90_f64] {
                let rad = (frac * r_eff).max(r_cut);
                for d in 0..p_eff {
                    pt[d] = fmadd(dir[d], rad, anchor[d]).clamp(lb_pad[d], ub_pad[d]);
                }
                if try_point(backend, &pt)? {
                    return Ok(());
                }
            }
        }
    }

    Err(SolveStatus::NumericalError {
        reason: "domain_decomp seed_leaf_box failed to seed a certified feasible leaf".to_string(),
    })
}

enum LeafOutcome {
    Committed {
        commit: LeafCommit,
        visited_count: usize,
        owned_count: usize,
    },
    Split {
        children: Vec<LeafTask>,
        visited_count: usize,
        owned_count: usize,
        mem_split: bool,
        split_levels: usize,
        leaf_box: LeafBox,
        split_lipschitz: LeafLipschitzAcc,
    },
}

struct Leaf1tPhaseOut {
    err: Option<SolveStatus>,
    budget_hit: bool,
    mem_split: bool,
    split_levels: usize,
    axis_energy: Vec<f64>,
    samples: Vec<CenterSample>,
    leaf_count: LeafCountAcc,
    leaf_lipschitz: LeafLipschitzAcc,
    leaf_regions: Vec<PreparedRegion>,
    leaf_regions_bytes: usize,
    degen_commits: Vec<LeafDegenCommit>,
    visited: LocalVisited,
    fast_q: VecDeque<StackEntry>,
    cold_q: VecDeque<StackEntry>,
    warm_page_tracker: Arc<AtomicUsize>,
    n_region_cells: usize,
    n_owned_cells: usize,
    leaf_k_box: Option<TightParamBox>,
}

/// Shared 1T leaf seeding + exploration phase (runs full leaf when `max_pops == None`, or
/// bounded Phase-1 warmup before cooperative MT escalation when `max_pops == Some(k)`).
#[allow(clippy::too_many_arguments)]
fn run_leaf_1t_phase<'a, 'raw: 'a>(
    base_prob: &'a NormalizedProblem<'raw>,
    online: OnlineRef<'a, 'raw>,
    z2_sym: Option<(&'a SymmetryGroup, usize)>,
    full_sym: Option<&'a SymmetryGroup>,
    canon_cache: Option<&SharedCanonCache>,
    orig_to_ineq: &'a [usize],
    base_k_box: Option<&TightParamBox>,
    r_cut: f64,
    compute_primal_laws: bool,
    is_psd_or_lp: bool,
    count_only: bool,
    lipschitz_only: bool,
    lip_output_map: Option<&'a OutputMap>,
    lip_row_indices: Option<&'a [usize]>,
    max_memory_bytes: Option<usize>,
    leaf_mem_cap: Option<usize>,
    sink_bytes_committed: usize,
    base_overhead_bytes: usize,
    deadline: Option<Instant>,
    stop_flag: &AtomicBool,
    degen_committed: &HashSet<ActiveSetKey>,
    task: &LeafTask,
    seed_key: Option<ActiveSetKey>,
    max_pops: Option<usize>,
    min_frontier_to_stop: Option<usize>,
    ws: &mut LeafWorkerState<'a, 'raw>,
) -> Leaf1tPhaseOut {
    let (lb_pad, ub_pad) = task
        .leaf_box
        .apply_to_prob(base_prob, &mut ws.leaf_prob, r_cut);
    let leaf_k_box = LeafBox::build_tight_k_box(&lb_pad, &ub_pad, base_k_box);
    ws.reset_for_new_leaf(leaf_k_box);
    let warm_page_tracker = Arc::new(AtomicUsize::new(0));
    ws.leaf_kkt_ws
        .attach_warm_page_tracker(Some(Arc::clone(&warm_page_tracker)));

    let mut backend = LeafBackend {
        base_prob,
        leaf_prob: &ws.leaf_prob,
        online,
        z2_sym,
        full_sym,
        canon_cache,
        orig_to_ineq,
        r_cut,
        compute_primal_laws,
        is_psd_or_lp,
        count_only,
        lipschitz_only,
        lip_output_map,
        lip_row_indices,
        deadline,
        stop_flag,
        degen_committed,
        max_memory_bytes,
        leaf_mem_cap,
        sink_bytes_committed,
        base_overhead_bytes,
        leaf_regions_bytes: 0,
        leaf_box: &task.leaf_box,
        split_budget: task.budget,
        allow_split: task.allow_split,
        budget_hit: false,
        mem_split: false,
        cached_high_mem_pressure: false,
        cap_evict_last_vlen: 0,
        visited: LocalVisited::for_m_ineq(base_prob.m_ineq),
        fast_q: VecDeque::with_capacity(base_prob.m_ineq.clamp(4, 64)),
        cold_q: VecDeque::with_capacity(base_prob.m_ineq.clamp(2, 16)),
        frontier_heap_bytes: 0,
        warm_page_tracker: Arc::clone(&warm_page_tracker),
        samples: Vec::new(),
        sample_seen: 0,
        leaf_count: LeafCountAcc::default(),
        leaf_lipschitz: LeafLipschitzAcc::default(),
        leaf_regions: Vec::new(),
        degen_commits: Vec::new(),
        local_degen_seen: HashSet::new(),
        n_region_cells: 0,
        n_owned_cells: 0,
        split_levels: 1,
        axis_energy: vec![0.0; base_prob.p_eff],
        time_tick: 0,
        kkt_ws: &mut ws.leaf_kkt_ws,
        minrep_ws: &mut ws.leaf_minrep_ws,
        canon_kkt_ws: &mut ws.canon_kkt_ws,
        canon_minrep_ws: &mut ws.canon_minrep_ws,
        online_ws: &mut ws.online_ws,
        idx_buf: &mut ws.idx_buf,
        canon_idx_buf: &mut ws.canon_idx_buf,
        orbit_scratch: &mut ws.orbit_scratch,
        lip_scratch: &mut ws.lip_scratch,
        diag: &mut ws.diag,
        prof: &mut ws.prof,
    };

    let is_budget_abort = |st: &SolveStatus, budget_hit: bool| -> bool {
        budget_hit
            && *st == SolveStatus::TimeLimitReached
            && !stop_flag.load(Ordering::Acquire)
            && !deadline.is_some_and(|dl| Instant::now() >= dl)
    };
    let mut err: Option<SolveStatus> = None;
    if let Err(st) = seed_leaf_box(&mut backend, &lb_pad, &ub_pad, seed_key) {
        if !is_budget_abort(&st, backend.budget_hit) {
            err = Some(st);
        }
    }
    let mut pops = 0usize;
    while err.is_none()
        && !backend.budget_hit
        && !stop_flag.load(Ordering::Acquire)
        && max_pops.is_none_or(|lim| pops < lim)
        && min_frontier_to_stop
            .is_none_or(|fmin| (backend.fast_q.len() + backend.cold_q.len()) < fmin)
    {
        let Some(entry) = backend.pop_next() else {
            break;
        };
        if let Err(st) = backend.check_periodic_limits() {
            err = Some(st);
            break;
        }
        if let Err(st) = process_popped_entry(&mut backend, entry) {
            if !is_budget_abort(&st, backend.budget_hit) {
                err = Some(st);
            }
            break;
        }
        pops += 1;
    }

    backend.kkt_ws.attach_warm_page_tracker(None);

    Leaf1tPhaseOut {
        err,
        budget_hit: backend.budget_hit,
        mem_split: backend.mem_split,
        split_levels: backend.split_levels,
        axis_energy: backend.axis_energy,
        samples: backend.samples,
        leaf_count: backend.leaf_count,
        leaf_lipschitz: backend.leaf_lipschitz,
        leaf_regions: backend.leaf_regions,
        leaf_regions_bytes: backend.leaf_regions_bytes,
        degen_commits: backend.degen_commits,
        visited: backend.visited,
        fast_q: backend.fast_q,
        cold_q: backend.cold_q,
        warm_page_tracker,
        n_region_cells: backend.n_region_cells,
        n_owned_cells: backend.n_owned_cells,
        leaf_k_box,
    }
}

/// Expand `depth = 0` full-`|G|` canonical samples across the full symmetry orbit into the
/// `Z_2` half-box `theta[d0] >= 0` so fallback splits receive an unbiased symmetric sample set.
fn fold_samples_to_z2_half(
    samples: Vec<CenterSample>,
    full_sym: &SymmetryGroup,
    d0: usize,
) -> Vec<CenterSample> {
    let mut out = Vec::with_capacity(samples.len().min(MAX_SPLIT_SAMPLES));
    let mut seen = 0usize;
    for s in samples {
        let p = s.center.len();
        for g in &full_sym.elements {
            let mut mapped = CenterVec::zeros(p);
            g.apply_theta(&s.center, &mut mapped);
            if mapped.get(d0).is_some_and(|&v| v >= 0.0) {
                let key = g.apply_key(&s.key);
                push_reservoir_sample(&mut out, &mut seen, MAX_SPLIT_SAMPLES, &mapped, &key);
            }
        }
    }
    out
}

/// Execute one leaf strictly single-threaded (`n_threads == 1`, or unit-test helper).
#[allow(clippy::too_many_arguments)]
fn execute_leaf<'a, 'raw: 'a>(
    base_prob: &'a NormalizedProblem<'raw>,
    online: OnlineRef<'a, 'raw>,
    z2_sym: Option<(&'a SymmetryGroup, usize)>,
    full_sym: Option<&'a SymmetryGroup>,
    canon_cache: Option<&SharedCanonCache>,
    orig_to_ineq: &'a [usize],
    base_k_box: Option<&TightParamBox>,
    r_cut: f64,
    compute_primal_laws: bool,
    is_psd_or_lp: bool,
    count_only: bool,
    lipschitz_only: bool,
    lip_output_map: Option<&'a OutputMap>,
    lip_row_indices: Option<&'a [usize]>,
    max_memory_bytes: Option<usize>,
    leaf_mem_cap: Option<usize>,
    sink_bytes_committed: usize,
    base_overhead_bytes: usize,
    deadline: Option<Instant>,
    stop_flag: &AtomicBool,
    degen_committed: &HashSet<ActiveSetKey>,
    leaf_budget_for_children: usize,
    mut task: LeafTask,
    ws: &mut LeafWorkerState<'a, 'raw>,
) -> Result<LeafOutcome, (SolveStatus, Option<LeafCommit>, Option<LeafLipschitzAcc>)> {
    if stop_flag.load(Ordering::Acquire) {
        return Err((SolveStatus::TimeLimitReached, None, None));
    }
    if deadline.is_some_and(|dl| Instant::now() >= dl) {
        return Err((SolveStatus::TimeLimitReached, None, None));
    }
    let is_depth0 = task.leaf_box.depth == 0;
    let seed_key = task.seed_key.take();
    let out = run_leaf_1t_phase(
        base_prob,
        online,
        z2_sym,
        full_sym,
        canon_cache,
        orig_to_ineq,
        base_k_box,
        r_cut,
        compute_primal_laws,
        is_psd_or_lp,
        count_only,
        lipschitz_only,
        lip_output_map,
        lip_row_indices,
        max_memory_bytes,
        leaf_mem_cap,
        sink_bytes_committed,
        base_overhead_bytes,
        deadline,
        stop_flag,
        degen_committed,
        &task,
        seed_key,
        None,
        None,
        ws,
    );
    let visited_count = out.visited.len();
    drop(out.visited);
    drop(out.fast_q);
    drop(out.cold_q);

    if let Some(st) = out.err {
        let mut partial_lip = if lipschitz_only {
            let mut acc = out.leaf_lipschitz.clone();
            merge_degen_lipschitz(&mut acc, &out.degen_commits);
            (acc.n_regions > 0).then_some(acc)
        } else {
            None
        };
        let partial = if is_depth0 && st == SolveStatus::TimeLimitReached {
            partial_lip = None;
            Some(LeafCommit {
                count: out.leaf_count,
                lipschitz: out.leaf_lipschitz,
                regions: out.leaf_regions,
                degen_commits: out.degen_commits,
                count_only,
                lipschitz_only,
            })
        } else {
            None
        };
        return Err((st, partial, partial_lip));
    }
    if stop_flag.load(Ordering::Acquire) {
        let partial_lip = if lipschitz_only {
            let mut acc = out.leaf_lipschitz;
            merge_degen_lipschitz(&mut acc, &out.degen_commits);
            (acc.n_regions > 0).then_some(acc)
        } else {
            None
        };
        return Err((SolveStatus::TimeLimitReached, None, partial_lip));
    }

    if out.budget_hit {
        let mut split_lipschitz = out.leaf_lipschitz;
        if lipschitz_only {
            merge_degen_lipschitz(&mut split_lipschitz, &out.degen_commits);
        }
        drop(out.leaf_regions);
        drop(out.degen_commits);
        let (split_box, split_samples) = if let Some(fs) = full_sym {
            if let Some((_, d0)) = z2_sym {
                (
                    LeafBox::root(base_prob.p_eff, Some(d0)),
                    fold_samples_to_z2_half(out.samples, fs, d0),
                )
            } else {
                (task.leaf_box.clone(), out.samples)
            }
        } else {
            (task.leaf_box.clone(), out.samples)
        };
        let children = split_box_median(
            &split_box,
            split_samples,
            &out.axis_energy,
            r_cut,
            leaf_budget_for_children,
            out.split_levels,
        );
        return Ok(LeafOutcome::Split {
            children,
            visited_count,
            owned_count: out.n_owned_cells,
            mem_split: out.mem_split,
            split_levels: out.split_levels,
            leaf_box: task.leaf_box,
            split_lipschitz,
        });
    }

    Ok(LeafOutcome::Committed {
        commit: LeafCommit {
            count: out.leaf_count,
            lipschitz: out.leaf_lipschitz,
            regions: out.leaf_regions,
            degen_commits: out.degen_commits,
            count_only,
            lipschitz_only,
        },
        visited_count,
        owned_count: out.n_owned_cells,
    })
}

// =================================================================================================
// Cooperative Multi-Threaded Coarse-Leaf Engine (`n_threads >= 2`)
// =================================================================================================

struct WorkerRoundOutput {
    leaf_count: LeafCountAcc,
    leaf_lipschitz: LeafLipschitzAcc,
    leaf_regions: Vec<PreparedRegion>,
    degen_commits: Vec<LeafDegenCommit>,
    samples: Vec<CenterSample>,
    axis_energy: Vec<f64>,
    owned_count: usize,
}

struct CoarseLeafState<'raw> {
    leaf_prob: NormalizedProblem<'raw>,
    leaf_box: LeafBox,
    use_full_sym: bool,
    canon_cache: Option<Arc<SharedCanonCache>>,
    leaf_k_box: Option<TightParamBox>,
    split_budget: usize,
    allow_split: bool,
    sink_bytes_committed: usize,
    ws_delta_thresh: usize,
    mem_drift_ub: usize,

    visited: SharedVisited,
    pool: StealPool,
    warm_page_tracker: Arc<AtomicUsize>,

    worker_ws_bytes: Box<[CachePadded<AtomicUsize>]>,
    total_worker_ws_bytes: CachePadded<AtomicIsize>,
    leaf_regions_bytes: CachePadded<AtomicUsize>,

    visited_count: CachePadded<AtomicUsize>,
    region_count: CachePadded<AtomicUsize>,
    owned_count: CachePadded<AtomicUsize>,
    budget_hit: CachePadded<AtomicBool>,
    mem_split: AtomicBool,
    split_levels: AtomicUsize,
    cap_evict_last_vlen: Mutex<usize>,

    outputs: Box<[Mutex<Option<WorkerRoundOutput>>]>,
}

impl<'raw> CoarseLeafState<'raw> {
    fn record_abort(&self, st: SolveStatus) {
        self.pool.record_abort(st);
    }

    fn trigger_budget_split(&self, levels: usize, mem_driven: bool) {
        if self
            .budget_hit
            .0
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            self.mem_split.store(mem_driven, Ordering::Release);
            self.split_levels.store(levels, Ordering::Release);
            self.pool.stop_and_wake_all();
        }
    }

    #[inline]
    fn estimated_memory_bytes_fast(&self, base_overhead_bytes: usize) -> usize {
        let (q_bytes, frontier_heap) = self.pool.fast_frontier_bytes();
        let eff_frontier = frontier_heap.max(self.warm_page_tracker.load(Ordering::Relaxed));
        let ws_sum = load_nonneg_isize(&self.total_worker_ws_bytes.0);
        self.sink_bytes_committed
            .saturating_add(base_overhead_bytes)
            .saturating_add(ws_sum)
            .saturating_add(self.visited.estimated_bytes())
            .saturating_add(q_bytes)
            .saturating_add(eff_frontier)
            .saturating_add(self.leaf_regions_bytes.0.load(Ordering::Relaxed))
    }

    #[inline]
    fn estimated_leaf_dynamic_bytes_exact(&self) -> usize {
        let (q_bytes, frontier_heap) = self.pool.exact_frontier_bytes();
        let eff_frontier = frontier_heap.max(self.warm_page_tracker.load(Ordering::Relaxed));
        self.visited
            .estimated_bytes()
            .saturating_add(q_bytes)
            .saturating_add(eff_frontier)
            .saturating_add(self.leaf_regions_bytes.0.load(Ordering::Relaxed))
    }

    #[inline]
    fn estimated_memory_bytes_exact(&self, base_overhead_bytes: usize) -> usize {
        let ws_sum: usize = self.worker_ws_bytes.iter().fold(0usize, |acc, a| {
            acc.saturating_add(a.0.load(Ordering::Relaxed))
        });
        self.sink_bytes_committed
            .saturating_add(base_overhead_bytes)
            .saturating_add(ws_sum)
            .saturating_add(self.estimated_leaf_dynamic_bytes_exact())
    }
}

struct RoundDispatch<'raw> {
    round_id: u64,
    shutdown: bool,
    active_leaf: Option<Arc<CoarseLeafState<'raw>>>,
    finished_workers: usize,
}

struct PoolShared<'a, 'raw> {
    base_prob: &'a NormalizedProblem<'raw>,
    online: OnlineRef<'a, 'raw>,
    z2_sym: Option<(&'a SymmetryGroup, usize)>,
    full_sym: Option<&'a SymmetryGroup>,
    orig_to_ineq: Vec<usize>,
    base_k_box: Option<TightParamBox>,
    r_cut: f64,
    compute_primal_laws: bool,
    is_psd_or_lp: bool,
    count_only: bool,
    lipschitz_only: bool,
    lip_output_map: Option<OutputMap>,
    lip_row_indices: Option<Vec<usize>>,
    max_memory_bytes: Option<usize>,
    leaf_mem_cap: Option<usize>,
    warm_global_hard: usize,
    base_overhead_bytes: usize,
    canon_cache_bytes: AtomicUsize,
    deadline: Option<Instant>,
    n_threads: usize,
    shared_licq: Option<Arc<SharedLicqCircuits>>,
    shared_clauses: Option<Arc<SharedClauseHub>>,
    has_degen: CachePadded<AtomicBool>,
    degen_emitted: RwLock<HashSet<ActiveSetKey>>,
    degen_emitted_bytes: AtomicUsize,
    round_mu: Mutex<RoundDispatch<'raw>>,
    dispatch_cv: Condvar,
    done_cv: Condvar,
    pool_abort: Mutex<Option<SolveStatus>>,
}

impl<'a, 'raw> PoolShared<'a, 'raw> {
    fn signal_pool_panic(&self, msg: &str) {
        {
            let mut a = self.pool_abort.lock().unwrap_or_else(|e| e.into_inner());
            if a.is_none() {
                *a = Some(SolveStatus::NumericalError {
                    reason: msg.to_string(),
                });
            }
        }
        let active_opt = {
            let mut r = self.round_mu.lock().unwrap_or_else(|e| e.into_inner());
            r.shutdown = true;
            r.active_leaf.clone()
        };
        if let Some(leaf) = active_opt {
            leaf.record_abort(SolveStatus::NumericalError {
                reason: msg.to_string(),
            });
        }
        self.dispatch_cv.notify_all();
        self.done_cv.notify_all();
    }

    #[inline]
    fn time_exceeded(&self) -> bool {
        self.deadline.is_some_and(|dl| Instant::now() >= dl)
    }

    #[inline]
    fn shared_overhead_bytes(&self) -> usize {
        let lip_om_b = self.lip_output_map.as_ref().map_or(0, |om| {
            om.c.capacity()
                .saturating_add(om.d.capacity())
                .saturating_mul(std::mem::size_of::<f64>())
        });
        let lip_rows_b = self.lip_row_indices.as_ref().map_or(0, |r| {
            r.capacity().saturating_mul(std::mem::size_of::<usize>())
        });
        self.base_overhead_bytes
            .saturating_add(self.canon_cache_bytes.load(Ordering::Relaxed))
            .saturating_add(self.degen_emitted_bytes.load(Ordering::Relaxed))
            .saturating_add(lip_om_b)
            .saturating_add(lip_rows_b)
    }
}

struct PoolPanicGuard<'s, 'a, 'raw> {
    pool: &'s PoolShared<'a, 'raw>,
    msg: &'static str,
    armed: bool,
}

impl<'s, 'a, 'raw> Drop for PoolPanicGuard<'s, 'a, 'raw> {
    fn drop(&mut self) {
        if self.armed {
            self.pool.signal_pool_panic(self.msg);
        }
    }
}

struct CoarseLeafWorker<'s, 'a, 'raw> {
    worker_id: usize,
    steal_cursor: usize,
    pool: &'s PoolShared<'a, 'raw>,
    leaf: &'s CoarseLeafState<'raw>,
    ws: &'s mut LeafWorkerState<'a, 'raw>,

    pending_children: Vec<StackEntry>,
    pending_children_heap_bytes: usize,
    cached_global_frontier_b: usize,
    cached_high_mem_pressure: bool,
    local_pops: u32,
    last_reported_ws_bytes: usize,

    local_visited_delta: usize,
    local_region_delta: usize,
    local_owned_delta: usize,
    batch_flush_mask: usize,
    sample_cap: usize,
    sample_seen: usize,
    samples: Vec<CenterSample>,
    axis_energy: Vec<f64>,
    leaf_count: LeafCountAcc,
    leaf_lipschitz: LeafLipschitzAcc,
    leaf_regions: Vec<PreparedRegion>,
    degen_commits: Vec<LeafDegenCommit>,
    local_degen_seen: HashSet<ActiveSetKey>,
    owned_total_worker: usize,
}

impl<'s, 'a, 'raw: 'a> CoarseLeafWorker<'s, 'a, 'raw> {
    #[inline]
    fn sync_worker_ws_bytes(&mut self, force: bool) {
        if self.pool.max_memory_bytes.is_none() {
            return;
        }
        let ws_b = self
            .ws
            .memory_bytes()
            .saturating_add(self.pending_children_heap_bytes)
            .saturating_add(degen_set_bytes(
                &self.local_degen_seen,
                self.pool.base_prob.m_ineq,
            ));
        let prev = self.last_reported_ws_bytes;
        if force || ws_b.abs_diff(prev) >= self.leaf.ws_delta_thresh {
            self.leaf.worker_ws_bytes[self.worker_id]
                .0
                .store(ws_b, Ordering::Relaxed);
            atomic_apply_delta(&self.leaf.total_worker_ws_bytes.0, prev, ws_b);
            self.last_reported_ws_bytes = ws_b;
        }
    }

    #[cold]
    #[inline(never)]
    fn evict_local_and_shared_caches(&mut self) {
        self.ws.leaf_kkt_ws.evict_optional_caches();
        self.ws.canon_kkt_ws.evict_optional_caches();
        self.ws.visited_l1.evict();
        self.ws.orbit_scratch.clear_and_shrink();
        self.ws.lip_scratch.clear_and_shrink();
        let mut freed_local = 0usize;
        for entry in &mut self.pending_children {
            freed_local =
                freed_local.saturating_add(evict_entry_optional_caches(entry, self.pool.r_cut));
        }
        if freed_local > 0 {
            self.pending_children_heap_bytes =
                self.pending_children_heap_bytes.saturating_sub(freed_local);
        }
        self.leaf.pool.evict_all_deques(self.pool.r_cut);
        if self.leaf.pool.tracks_dq_total() {
            self.cached_global_frontier_b = self
                .leaf
                .pool
                .sum_deque_heap_bytes()
                .max(self.leaf.warm_page_tracker.load(Ordering::Relaxed));
        }
        self.sync_worker_ws_bytes(true);
        if let Some(cap) = self.pool.leaf_mem_cap.or(self.pool.max_memory_bytes) {
            let est = self
                .leaf
                .estimated_memory_bytes_fast(self.pool.shared_overhead_bytes());
            self.cached_high_mem_pressure = is_high_mem_pressure(est, cap);
        }
    }

    #[cold]
    #[inline(never)]
    fn check_leaf_mem_cap_with_evict(&mut self, cap: usize, vlen: usize) -> bool {
        if self.leaf.budget_hit.0.load(Ordering::Acquire) || self.leaf.pool.is_stopped() {
            return false;
        }
        self.sync_worker_ws_bytes(true);
        let exact = self
            .leaf
            .estimated_memory_bytes_exact(self.pool.shared_overhead_bytes());
        if exact < cap {
            self.cached_high_mem_pressure = is_high_mem_pressure(exact, cap);
            return false;
        }
        let mut last_ev = self
            .leaf
            .cap_evict_last_vlen
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if self.leaf.budget_hit.0.load(Ordering::Acquire) || self.leaf.pool.is_stopped() {
            return false;
        }
        let exact_now = self
            .leaf
            .estimated_memory_bytes_exact(self.pool.shared_overhead_bytes());
        if exact_now < cap {
            self.cached_high_mem_pressure = is_high_mem_pressure(exact_now, cap);
            return false;
        }
        let cooldown = (vlen / 16).clamp(256, 8_192);
        if *last_ev == 0 || vlen.saturating_sub(*last_ev) >= cooldown {
            self.evict_local_and_shared_caches();
            *last_ev = vlen.max(1);
            let exact_after = self
                .leaf
                .estimated_memory_bytes_exact(self.pool.shared_overhead_bytes());
            self.cached_high_mem_pressure = is_high_mem_pressure(exact_after, cap);
            exact_after >= cap
        } else {
            true
        }
    }

    #[inline]
    fn flush_counters_and_check_split(&mut self, force: bool) {
        let do_flush = force
            || self.local_visited_delta >= self.batch_flush_mask
            || self.local_owned_delta >= 8
            || self.local_region_delta >= 8;
        if !do_flush {
            return;
        }
        let vlen = if self.local_visited_delta > 0 {
            let d = std::mem::replace(&mut self.local_visited_delta, 0);
            self.leaf
                .visited_count
                .0
                .fetch_add(d, Ordering::Relaxed)
                .saturating_add(d)
        } else {
            self.leaf.visited_count.0.load(Ordering::Relaxed)
        };
        let owned = if self.local_owned_delta > 0 {
            let d = std::mem::replace(&mut self.local_owned_delta, 0);
            self.leaf
                .owned_count
                .0
                .fetch_add(d, Ordering::Relaxed)
                .saturating_add(d)
        } else {
            self.leaf.owned_count.0.load(Ordering::Relaxed)
        };
        let reg_cells = if self.local_region_delta > 0 {
            let d = std::mem::replace(&mut self.local_region_delta, 0);
            self.leaf
                .region_count
                .0
                .fetch_add(d, Ordering::Relaxed)
                .saturating_add(d)
        } else {
            self.leaf.region_count.0.load(Ordering::Relaxed)
        };
        if !self.leaf.allow_split
            || self.leaf.budget_hit.0.load(Ordering::Relaxed)
            || self.leaf.pool.is_stopped()
        {
            return;
        }
        let mem_hit = self.pool.leaf_mem_cap.is_some_and(|cap| {
            let est_fast = self
                .leaf
                .estimated_memory_bytes_fast(self.pool.shared_overhead_bytes());
            self.cached_high_mem_pressure = is_high_mem_pressure(est_fast, cap);
            let max_mem = self.pool.max_memory_bytes.unwrap_or(cap);
            est_fast >= cap
                && vlen >= 64
                && owned >= MIN_OWNED_REGIONS_TO_SPLIT
                && self.check_leaf_mem_cap_with_evict(cap, vlen)
                && can_split_on_mem_pressure(
                    self.leaf.allow_split,
                    vlen,
                    owned,
                    reg_cells,
                    self.leaf.estimated_leaf_dynamic_bytes_exact(),
                    max_mem,
                    self.pool.base_prob.p_eff,
                )
        });
        let flen = self
            .leaf
            .pool
            .total_frontier_len()
            .saturating_add(self.pending_children.len());
        if let Some(levels) = evaluate_split_decision(
            self.leaf.allow_split,
            vlen,
            self.leaf.split_budget,
            owned,
            reg_cells,
            flen,
            self.pool.base_prob.p_eff,
            mem_hit,
        ) {
            self.leaf.trigger_budget_split(levels, mem_hit);
        }
    }

    #[inline]
    fn check_non_count_mem_hard(&mut self) -> Result<(), SolveStatus> {
        let Some(max_mem) = self.pool.max_memory_bytes else {
            return Ok(());
        };
        let overhead = self.pool.shared_overhead_bytes();
        if !self.pool.count_only && !self.pool.lipschitz_only {
            let committed_plus_leaf = self
                .leaf
                .sink_bytes_committed
                .saturating_add(self.leaf.leaf_regions_bytes.0.load(Ordering::Relaxed))
                .saturating_add(self.pool.base_overhead_bytes)
                .saturating_add(self.pool.degen_emitted_bytes.load(Ordering::Relaxed));
            if committed_plus_leaf > max_mem {
                self.leaf.record_abort(SolveStatus::MemoryLimitReached);
                return Err(SolveStatus::MemoryLimitReached);
            }
        }
        let fast_est = self.leaf.estimated_memory_bytes_fast(overhead);
        let fast_ub = fast_est.saturating_add(self.leaf.mem_drift_ub);
        let cap_basis = self.pool.leaf_mem_cap.unwrap_or(max_mem);
        self.cached_high_mem_pressure = is_high_mem_pressure(fast_est, cap_basis);
        if let Some(cap) = self.pool.leaf_mem_cap {
            if fast_ub >= cap
                && self.leaf.allow_split
                && !self.leaf.budget_hit.0.load(Ordering::Relaxed)
            {
                let vlen = self
                    .leaf
                    .visited_count
                    .0
                    .load(Ordering::Relaxed)
                    .saturating_add(self.local_visited_delta);
                let owned = self
                    .leaf
                    .owned_count
                    .0
                    .load(Ordering::Relaxed)
                    .saturating_add(self.local_owned_delta);
                let reg_cells = self
                    .leaf
                    .region_count
                    .0
                    .load(Ordering::Relaxed)
                    .saturating_add(self.local_region_delta);
                if vlen >= 64
                    && owned >= MIN_OWNED_REGIONS_TO_SPLIT
                    && self.check_leaf_mem_cap_with_evict(cap, vlen)
                    && can_split_on_mem_pressure(
                        self.leaf.allow_split,
                        vlen,
                        owned,
                        reg_cells,
                        self.leaf.estimated_leaf_dynamic_bytes_exact(),
                        max_mem,
                        self.pool.base_prob.p_eff,
                    )
                {
                    self.leaf.trigger_budget_split(1, true);
                    return Ok(());
                }
            }
        }
        if fast_ub <= max_mem {
            self.sync_worker_ws_bytes(false);
        } else {
            self.sync_worker_ws_bytes(true);
            let exact = self
                .leaf
                .estimated_memory_bytes_exact(self.pool.shared_overhead_bytes());
            if exact > max_mem {
                self.evict_local_and_shared_caches();
                let exact2 = self
                    .leaf
                    .estimated_memory_bytes_exact(self.pool.shared_overhead_bytes());
                if exact2 > max_mem {
                    let vlen = self
                        .leaf
                        .visited_count
                        .0
                        .load(Ordering::Relaxed)
                        .saturating_add(self.local_visited_delta);
                    let owned = self
                        .leaf
                        .owned_count
                        .0
                        .load(Ordering::Relaxed)
                        .saturating_add(self.local_owned_delta);
                    let reg_cells = self
                        .leaf
                        .region_count
                        .0
                        .load(Ordering::Relaxed)
                        .saturating_add(self.local_region_delta);
                    let dyn_bytes = self.leaf.estimated_leaf_dynamic_bytes_exact();
                    if can_split_on_mem_pressure(
                        self.leaf.allow_split,
                        vlen,
                        owned,
                        reg_cells,
                        dyn_bytes,
                        max_mem,
                        self.pool.base_prob.p_eff,
                    ) {
                        self.leaf.trigger_budget_split(1, true);
                        return Ok(());
                    }
                    self.leaf.record_abort(SolveStatus::MemoryLimitReached);
                    return Err(SolveStatus::MemoryLimitReached);
                }
            }
        }
        Ok(())
    }

    #[inline]
    fn record_owned_sample(&mut self, owned_point: &[f64], key: &ActiveSetKey) -> bool {
        self.owned_total_worker += 1;
        self.local_owned_delta += 1;
        if self.leaf.allow_split && owned_point.len() == self.leaf.leaf_box.p() {
            push_reservoir_sample(
                &mut self.samples,
                &mut self.sample_seen,
                self.sample_cap,
                owned_point,
                key,
            );
        }
        self.flush_counters_and_check_split(self.leaf.split_budget < 256);
        self.leaf.budget_hit.0.load(Ordering::Acquire)
    }

    #[inline]
    fn flush_pending_clauses(&mut self) {
        flush_pending_clauses_to_hub(&mut self.ws.leaf_kkt_ws, self.pool.shared_clauses.as_ref());
    }

    fn flush_pending_children(&mut self) {
        self.flush_pending_clauses();
        let moved_b = std::mem::replace(&mut self.pending_children_heap_bytes, 0);
        if let Some(new_global) = self.leaf.pool.flush_worker_pending(
            self.worker_id,
            &mut self.pending_children,
            moved_b,
            self.pool.r_cut,
        ) {
            self.cached_global_frontier_b =
                new_global.max(self.leaf.warm_page_tracker.load(Ordering::Relaxed));
            if let Some(cap) = self.pool.leaf_mem_cap.or(self.pool.max_memory_bytes) {
                let est = self
                    .leaf
                    .estimated_memory_bytes_fast(self.pool.shared_overhead_bytes());
                self.cached_high_mem_pressure = is_high_mem_pressure(est, cap);
            }
        }
    }

    fn pop_or_steal(&mut self) -> Option<StackEntry> {
        debug_assert!(self.pending_children.is_empty());
        loop {
            match self.leaf.pool.try_pop_fast_or_local(
                self.worker_id,
                &mut self.steal_cursor,
                &mut self.local_pops,
                self.pool.deadline,
            ) {
                PopAttempt::Entry(e) => return Some(e),
                PopAttempt::Stopped => return None,
                PopAttempt::NeedIdleFlush => {}
            }
            self.flush_pending_clauses();
            self.flush_counters_and_check_split(true);
            if self.leaf.pool.is_stopped() {
                return None;
            }
            match self
                .leaf
                .pool
                .try_steal_any_or_sleep(self.worker_id, &mut self.steal_cursor)
            {
                Some(Some(e)) => return Some(e),
                Some(None) => continue,
                None => return None,
            }
        }
    }

    #[inline]
    fn emit_env(&self) -> LeafEmitEnv<'s, 'raw> {
        LeafEmitEnv {
            base_prob: self.pool.base_prob,
            z2_sym: self.pool.z2_sym,
            full_sym: if self.leaf.use_full_sym {
                self.pool.full_sym
            } else {
                None
            },
            canon_cache: self.leaf.canon_cache.as_deref(),
            leaf_box: &self.leaf.leaf_box,
            r_cut: self.pool.r_cut,
            compute_primal_laws: self.pool.compute_primal_laws,
            is_psd_or_lp: self.pool.is_psd_or_lp,
            count_only: self.pool.count_only,
            lipschitz_only: self.pool.lipschitz_only,
            lip_output_map: self.pool.lip_output_map.as_ref(),
            lip_row_indices: self.pool.lip_row_indices.as_deref(),
            deadline: self.pool.deadline,
        }
    }

    fn emit_fast_interior(
        &mut self,
        sys: &KktSystem,
        center: &[f64],
        radius: f64,
        r_lower_64: f64,
        is_radius_lower_bound: bool,
        facets: &FacetBatch,
    ) -> Result<(), SolveStatus> {
        if self.record_owned_sample(center, &sys.key) {
            return Ok(());
        }
        let added = emit_fast_interior_common(
            self.emit_env(),
            sys,
            center,
            radius,
            r_lower_64,
            is_radius_lower_bound,
            facets,
            &mut self.ws.canon_kkt_ws,
            &mut self.ws.canon_idx_buf,
            &mut self.ws.orbit_scratch,
            &mut self.ws.lip_scratch,
            &mut self.ws.prof,
            &mut self.leaf_count,
            &mut self.leaf_lipschitz,
            &mut self.leaf_regions,
        )?;
        if added > 0 {
            self.leaf
                .leaf_regions_bytes
                .0
                .fetch_add(added, Ordering::Relaxed);
            self.check_non_count_mem_hard()?;
        }
        Ok(())
    }

    fn emit_slow_cross_cut(
        &mut self,
        cur_key: &ActiveSetKey,
        sub_n_facets: usize,
        sub_is_degen_primal: bool,
    ) -> Result<(), SolveStatus> {
        let env = self.emit_env();
        let (pool, leaf, sample_cap) = (self.pool, self.leaf, self.sample_cap);
        let (samples, sample_seen, owned_tot, local_owned) = (
            &mut self.samples,
            &mut self.sample_seen,
            &mut self.owned_total_worker,
            &mut self.local_owned_delta,
        );
        let added = emit_slow_cross_cut_common(
            env,
            cur_key,
            sub_n_facets,
            sub_is_degen_primal,
            &mut self.ws.canon_kkt_ws,
            &mut self.ws.canon_minrep_ws,
            &mut self.ws.canon_idx_buf,
            &mut self.ws.orbit_scratch,
            &mut self.ws.lip_scratch,
            &mut self.ws.diag,
            &mut self.ws.prof,
            |pt, key| {
                *owned_tot += 1;
                *local_owned += 1;
                if leaf.allow_split && pt.len() == leaf.leaf_box.p() {
                    push_reservoir_sample(samples, sample_seen, sample_cap, pt, key);
                }
                if leaf.allow_split
                    && !leaf.budget_hit.0.load(Ordering::Relaxed)
                    && (*local_owned >= 8 || leaf.split_budget < 256)
                {
                    let d = std::mem::replace(local_owned, 0);
                    let owned = leaf
                        .owned_count
                        .0
                        .fetch_add(d, Ordering::Relaxed)
                        .saturating_add(d);
                    if let Some(lv) = evaluate_split_decision(
                        leaf.allow_split,
                        leaf.visited_count.0.load(Ordering::Relaxed),
                        leaf.split_budget,
                        owned,
                        leaf.region_count.0.load(Ordering::Relaxed),
                        leaf.pool.total_frontier_len(),
                        pool.base_prob.p_eff,
                        false,
                    ) {
                        leaf.trigger_budget_split(lv, false);
                    }
                }
                leaf.budget_hit.0.load(Ordering::Acquire)
            },
            |rep_k| {
                pool.has_degen.0.load(Ordering::Acquire)
                    && pool
                        .degen_emitted
                        .read()
                        .unwrap_or_else(|e| e.into_inner())
                        .contains(rep_k)
            },
            &mut self.local_degen_seen,
            &mut self.leaf_count,
            &mut self.leaf_lipschitz,
            &mut self.leaf_regions,
            &mut self.degen_commits,
        )?;
        if added > 0 {
            self.leaf
                .leaf_regions_bytes
                .0
                .fetch_add(added, Ordering::Relaxed);
        }
        if added > 0 || self.pool.leaf_mem_cap.is_some() {
            self.check_non_count_mem_hard()?;
        }
        Ok(())
    }

    fn run(mut self) -> WorkerRoundOutput {
        while let Some(entry) = self.pop_or_steal() {
            let res = process_popped_entry(&mut self, entry);
            if let Err(st) = res {
                let is_clean_budget_abort = st == SolveStatus::TimeLimitReached
                    && self.leaf.budget_hit.0.load(Ordering::Acquire)
                    && !self.pool.time_exceeded();
                if !is_clean_budget_abort {
                    let is_real_err =
                        st != SolveStatus::TimeLimitReached || self.pool.time_exceeded();
                    if is_real_err || !self.leaf.pool.is_stopped() {
                        self.leaf.record_abort(st);
                    }
                }
                self.pending_children.clear();
                self.pending_children_heap_bytes = 0;
                break;
            }
            if self.leaf.pool.is_stopped() {
                self.pending_children.clear();
                self.pending_children_heap_bytes = 0;
                break;
            }
            self.flush_pending_children();
        }
        self.flush_counters_and_check_split(true);
        if self.leaf.pool.is_stopped() {
            // Parallel per-worker frontier + WarmPage teardown on split/abort.
            self.ws.leaf_kkt_ws.seal_warm_pages();
            self.pending_children.clear();
            self.pending_children_heap_bytes = 0;
            self.leaf.pool.clear_worker_deque_on_stop(self.worker_id);
        }
        self.flush_pending_clauses();
        WorkerRoundOutput {
            leaf_count: self.leaf_count,
            leaf_lipschitz: self.leaf_lipschitz,
            leaf_regions: self.leaf_regions,
            degen_commits: self.degen_commits,
            samples: self.samples,
            axis_energy: self.axis_energy,
            owned_count: self.owned_total_worker,
        }
    }
}

impl<'s, 'a, 'raw: 'a> GraphBackend<'s, 'raw> for CoarseLeafWorker<'s, 'a, 'raw>
where
    'a: 's,
    'raw: 's,
{
    #[inline]
    fn params(&self) -> GraphParams<'s, 'raw> {
        GraphParams {
            prob: &self.leaf.leaf_prob,
            online: self.pool.online,
            sym: if self.leaf.use_full_sym {
                self.pool.full_sym
            } else {
                None
            },
            r_cut: self.pool.r_cut,
            compute_primal_laws: self.pool.compute_primal_laws,
            is_psd_or_lp: self.pool.is_psd_or_lp,
            deadline: self.pool.deadline,
        }
    }

    #[inline]
    fn orig_to_ineq(&self) -> &[usize] {
        &self.pool.orig_to_ineq
    }

    #[inline]
    fn scratch(&mut self) -> BackendScratch<'_> {
        BackendScratch {
            kkt_ws: &mut self.ws.leaf_kkt_ws,
            minrep_ws: &mut self.ws.leaf_minrep_ws,
            online_ws: &mut self.ws.online_ws,
            diag: &mut self.ws.diag,
            prof: &mut self.ws.prof,
            idx_buf: &mut self.ws.idx_buf,
        }
    }

    #[inline]
    fn is_stop_requested(&self) -> bool {
        self.leaf.pool.is_stopped()
    }

    #[inline(always)]
    fn is_high_mem_pressure(&self) -> bool {
        self.cached_high_mem_pressure
    }

    #[inline]
    fn check_periodic_limits(&mut self) -> Result<(), SolveStatus> {
        if self.pool.time_exceeded() {
            self.leaf.record_abort(SolveStatus::TimeLimitReached);
            return Err(SolveStatus::TimeLimitReached);
        }
        if self.leaf.pool.is_stopped() {
            return Err(SolveStatus::TimeLimitReached);
        }
        if self.pool.max_memory_bytes.is_some() {
            self.check_non_count_mem_hard()?;
        }
        Ok(())
    }

    #[inline(always)]
    fn visited_has_l1(&self) -> bool {
        self.ws.visited_l1.is_enabled()
    }

    #[inline(always)]
    fn visited_get_l1(&self, key: &ActiveSetKey, hash: u64) -> Option<VisitedEntry> {
        self.ws.visited_l1.get(key, hash)
    }

    #[inline]
    fn visited_get_raw(&self, key: &ActiveSetKey, hash: u64) -> Option<VisitedEntry> {
        get_shared_visited_with_l1(&self.leaf.visited, &self.ws.visited_l1, key, hash)
    }

    #[inline]
    fn visited_get_raw_dyn(&self, words: &[u64], hash: u64) -> Option<VisitedEntry> {
        self.leaf.visited.get_raw_dyn_words_with_hash(words, hash)
    }

    fn visited_claim_unless_licq(
        &mut self,
        key: &ActiveSetKey,
        hash: u64,
        skip_write_licq: bool,
        skip_write_clause: bool,
    ) -> Result<ClaimOutcome, SolveStatus> {
        claim_shared_visited_unless_licq(
            &self.leaf.visited,
            &self.ws.visited_l1,
            &self.leaf.pool,
            &mut self.ws.leaf_kkt_ws,
            key,
            hash,
            skip_write_licq,
            skip_write_clause,
            self.pool.deadline,
            self.leaf.budget_hit.0.load(Ordering::Acquire),
        )
    }

    #[inline]
    fn visited_finish(&mut self, key: ActiveSetKey, hash: u64, state: CellState) {
        self.ws
            .visited_l1
            .insert_finalized(&key, hash, VisitedEntry(state as u8));
        self.leaf.visited.finalize_with_hash(key, hash, state);
        self.local_visited_delta += 1;
        self.flush_counters_and_check_split(false);
    }

    #[inline]
    fn enqueue_child(&mut self, pending: PendingEntry, first_hint: Option<EntryFacetHint>) {
        let worker_q_b = self
            .leaf
            .pool
            .worker_heap_bytes(self.worker_id)
            .saturating_add(self.pending_children_heap_bytes);
        let worker_q_len = self
            .leaf
            .pool
            .worker_len(self.worker_id)
            .saturating_add(self.pending_children.len());
        let worker_hard = self
            .pool
            .leaf_mem_cap
            .map_or(WORKER_FRONTIER_CACHE_CAP_BYTES, |cap| {
                WORKER_FRONTIER_CACHE_CAP_BYTES
                    .min(cap / (self.pool.n_threads.saturating_mul(4)).max(1))
            });
        let budget = compute_mt_enqueue_budget(
            pending.used_tier2(),
            worker_q_b,
            worker_q_len,
            worker_hard,
            self.cached_global_frontier_b,
            self.pending_children_heap_bytes,
            self.leaf.pool.global_frontier_hard,
            self.pool.warm_global_hard,
            self.cached_high_mem_pressure,
            self.leaf.pool.local_frontier_cap_only,
            self.pool.max_memory_bytes,
            None,
        );
        let (entry, eb) = pending.into_stack_entry(first_hint, budget, &mut self.ws.leaf_kkt_ws);
        if eb > 0 {
            self.pending_children_heap_bytes = self.pending_children_heap_bytes.saturating_add(eb);
        }
        self.pending_children.push(entry);
        let p_len = self.pending_children.len();
        if p_len >= CHILD_FLUSH_BATCH || (p_len >= 2 && self.leaf.pool.has_sleeping_workers()) {
            self.flush_pending_children();
        }
    }

    fn emit_prepared_regions(&mut self, batch: Vec<PreparedRegion>) -> Result<(), SolveStatus> {
        let added = emit_prepared_regions_common(
            self.pool.count_only,
            self.pool.lipschitz_only,
            self.pool.base_prob.n_orig,
            self.pool.base_prob.p_orig,
            self.pool.lip_output_map.as_ref(),
            self.pool.lip_row_indices.as_deref(),
            &mut self.ws.lip_scratch,
            batch,
            &mut self.leaf_count,
            &mut self.leaf_lipschitz,
            &mut self.leaf_regions,
        );
        if added > 0 {
            self.leaf
                .leaf_regions_bytes
                .0
                .fetch_add(added, Ordering::Relaxed);
            self.check_non_count_mem_hard()?;
        }
        Ok(())
    }

    #[inline]
    fn is_clipped_leaf(&self) -> bool {
        self.leaf.leaf_box.has_any_artificial_cut()
    }

    fn emit_clipped_deferred_region(
        &mut self,
        sys: &KktSystem,
        facets: &FacetBatch,
        reason: String,
    ) -> Result<(), SolveStatus> {
        if !self.leaf.leaf_box.has_any_artificial_cut() {
            return Err(SolveStatus::NumericalError { reason });
        }
        if self.leaf.pool.is_stopped() {
            return Ok(());
        }
        self.local_region_delta += 1;
        let p_eff = self.pool.base_prob.p_eff;
        if self.leaf.allow_split {
            accumulate_axis_energy(
                facets,
                self.pool.base_prob.k_th_norm,
                p_eff,
                &mut self.axis_energy,
            );
        }
        self.emit_slow_cross_cut(&sys.key, facets.len(), sys.is_degen_primal)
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
        if self.leaf.pool.is_stopped() {
            return Ok(());
        }
        self.local_region_delta += 1;
        let p_eff = self.pool.base_prob.p_eff;
        if self.leaf.allow_split {
            accumulate_axis_energy(
                facets,
                self.pool.base_prob.k_th_norm,
                p_eff,
                &mut self.axis_energy,
            );
        }
        if is_strictly_interior_certified(
            sys,
            facets,
            center,
            r_lower_64,
            self.pool.r_cut,
            self.ws.leaf_minrep_ws.timed_out,
            self.pool.base_prob.k_th_norm,
            &self.leaf.leaf_box,
            p_eff,
        ) {
            self.emit_fast_interior(
                sys,
                center,
                radius,
                r_lower_64,
                is_radius_lower_bound,
                facets,
            )
        } else {
            self.emit_slow_cross_cut(&sys.key, facets.len(), sys.is_degen_primal)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn commit_to_sink(
    commit: LeafCommit,
    sink: &mut dyn RegionSink,
    limits: &ResourceLimits,
    prob: &NormalizedProblem<'_>,
    degen_emitted: &mut HashSet<ActiveSetKey>,
    mut newly_emitted: Option<&mut Vec<ActiveSetKey>>,
    total_diag: &mut SolveDiagnostics,
    prof: &mut PhaseProfiler,
) -> Result<(), SolveStatus> {
    if commit.count_only {
        let mut acc = commit.count;
        for dc in commit.degen_commits {
            if !degen_emitted.contains(&dc.canon_key) {
                if let Some(out) = newly_emitted.as_deref_mut() {
                    out.push(dc.canon_key.clone());
                }
                degen_emitted.insert(dc.canon_key);
                if let LeafDegenPayload::Count {
                    mult,
                    n_facets,
                    k_active,
                    radius,
                    used_qr,
                    ambiguous_radius_kept,
                } = dc.payload
                {
                    acc.add_regions(
                        mult,
                        n_facets,
                        k_active,
                        radius,
                        used_qr,
                        ambiguous_radius_kept,
                    );
                }
            }
        }
        if acc.n_regions == 0 {
            return Ok(());
        }
        if let Some(max_r) = limits.max_regions {
            if total_diag.n_regions.saturating_add(acc.n_regions) > max_r {
                let allow = max_r.saturating_sub(total_diag.n_regions);
                if allow > 0 {
                    if !sink.accept_count_summary(
                        allow,
                        acc.total_halfspaces,
                        acc.total_active,
                        acc.min_radius_norm,
                        acc.max_radius_norm,
                        acc.n_qr_protected.min(allow),
                    ) {
                        return Err(SolveStatus::NumericalError {
                            reason:
                                "count-only RegionSink declined accept_count_summary during commit"
                                    .to_string(),
                        });
                    }
                    total_diag.n_regions += allow;
                    total_diag.n_ambiguous_radius_kept += acc.n_ambiguous_radius_kept.min(allow);
                }
                return Err(SolveStatus::RegionLimitReached);
            }
        }
        let t_emit = prof.start();
        let ok = sink.accept_count_summary(
            acc.n_regions,
            acc.total_halfspaces,
            acc.total_active,
            acc.min_radius_norm,
            acc.max_radius_norm,
            acc.n_qr_protected,
        );
        prof.stop(PhaseBucket::ExpEmit, t_emit);
        if !ok {
            return Err(SolveStatus::NumericalError {
                reason: "count-only RegionSink declined accept_count_summary during commit"
                    .to_string(),
            });
        }
        total_diag.n_regions += acc.n_regions;
        total_diag.n_ambiguous_radius_kept += acc.n_ambiguous_radius_kept;
        return Ok(());
    }

    if commit.lipschitz_only {
        let mut acc = commit.lipschitz;
        for dc in commit.degen_commits {
            if !degen_emitted.contains(&dc.canon_key) {
                if let Some(out) = newly_emitted.as_deref_mut() {
                    out.push(dc.canon_key.clone());
                }
                degen_emitted.insert(dc.canon_key);
                if let LeafDegenPayload::Lipschitz(da) = dc.payload {
                    acc.merge_from(&da);
                }
            }
        }
        if acc.n_regions == 0 {
            return Ok(());
        }
        if let Some(max_r) = limits.max_regions {
            if total_diag.n_regions.saturating_add(acc.n_regions) > max_r {
                let allow = max_r.saturating_sub(total_diag.n_regions);
                let mut summary = acc.to_summary();
                if allow > 0 {
                    summary.n_regions = allow;
                    summary.worst_region_idx = summary.worst_region_idx.filter(|&i| i < allow);
                    if !sink.accept_lipschitz_summary_ex(&summary) {
                        return Err(SolveStatus::NumericalError {
                            reason:
                                "lipschitz-only RegionSink declined accept_lipschitz_summary_ex during commit"
                                    .to_string(),
                        });
                    }
                    total_diag.n_regions += allow;
                    total_diag.n_ambiguous_radius_kept += acc.n_ambiguous_radius_kept.min(allow);
                } else {
                    sink.observe_lipschitz_bound_ex(&summary);
                }
                return Err(SolveStatus::RegionLimitReached);
            }
        }
        let summary = acc.to_summary();
        let t_emit = prof.start();
        let ok = sink.accept_lipschitz_summary_ex(&summary);
        prof.stop(PhaseBucket::ExpEmit, t_emit);
        if !ok {
            return Err(SolveStatus::NumericalError {
                reason:
                    "lipschitz-only RegionSink declined accept_lipschitz_summary_ex during commit"
                        .to_string(),
            });
        }
        total_diag.n_regions += acc.n_regions;
        total_diag.n_ambiguous_radius_kept += acc.n_ambiguous_radius_kept;
        return Ok(());
    }

    let mut emit_one = |prep: &PreparedRegion| -> Result<(), SolveStatus> {
        if let Some(max_r) = limits.max_regions {
            if total_diag.n_regions >= max_r {
                return Err(SolveStatus::RegionLimitReached);
            }
        }
        if let Some(max_mem) = limits.max_memory_bytes {
            let extra = sink
                .current_bytes()
                .saturating_add(sink.extra_bytes_per_region(
                    prob.n_orig,
                    prob.p_orig,
                    prep.n_facets,
                ));
            if extra > max_mem {
                return Err(SolveStatus::MemoryLimitReached);
            }
        }
        let view = prep.as_view(total_diag.n_regions);
        let t_emit = prof.start();
        sink.on_region(&view)?;
        prof.stop(PhaseBucket::ExpEmit, t_emit);
        total_diag.n_regions += 1;
        if prep.ambiguous_radius_kept {
            total_diag.n_ambiguous_radius_kept += 1;
        }
        Ok(())
    };

    for prep in &commit.regions {
        emit_one(prep)?;
    }
    for dc in commit.degen_commits {
        if !degen_emitted.contains(&dc.canon_key) {
            if let Some(out) = newly_emitted.as_deref_mut() {
                out.push(dc.canon_key.clone());
            }
            degen_emitted.insert(dc.canon_key);
            if let LeafDegenPayload::Regions(regs) = dc.payload {
                for prep in &regs {
                    emit_one(prep)?;
                }
            }
        }
    }
    Ok(())
}

fn merge_diag(dst: &mut SolveDiagnostics, src: &SolveDiagnostics) {
    dst.n_candidates_checked += src.n_candidates_checked;
    dst.n_lp_calls += src.n_lp_calls;
    dst.n_licq += src.n_licq;
    dst.n_zero_vol_skipped += src.n_zero_vol_skipped;
    dst.n_thin_traversed += src.n_thin_traversed;
    dst.n_ambiguous_radius_kept += src.n_ambiguous_radius_kept;
    dst.n_ambiguous_radius_thin += src.n_ambiguous_radius_thin;
    dst.n_ray_rescues += src.n_ray_rescues;
    dst.n_ray_probes += src.n_ray_probes;
    dst.inward_probes += src.inward_probes;
    dst.n_qr_protected += src.n_qr_protected;
    dst.n_eft_ir_calls += src.n_eft_ir_calls;
    dst.facet_anchor_lp_fallbacks += src.facet_anchor_lp_fallbacks;
    if src.max_kkt_residual > dst.max_kkt_residual {
        dst.max_kkt_residual = src.max_kkt_residual;
    }
}

/// Top-level density-adaptive cooperative coarse-leaf domain decomposition driver.
///
/// Returns `(run_result, merged_diag, merged_pstats, scratch_bytes)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_domain_decomp(
    base_prob: &NormalizedProblem<'_>,
    online: OnlineRef<'_, '_>,
    z2_sym: Option<(&SymmetryGroup, usize)>,
    dedup_aliases: &[(usize, usize)],
    r_cut: f64,
    strict_radius_cut: bool,
    compute_primal_laws: bool,
    limits: &ResourceLimits,
    deadline: Option<Instant>,
    n_threads: usize,
    root_budget: usize,
    leaf_budget: usize,
    sink: &mut dyn RegionSink,
) -> (Result<(), SolveStatus>, SolveDiagnostics, PhaseStats, usize) {
    let n_threads = n_threads.max(1);
    let root_budget = root_budget.max(1);
    let leaf_budget = leaf_budget.max(1);
    // Only engage bulk O(1) streaming mode when the sink advertises both `is_*_only` and
    // read-only `supports_*_summary`; custom sinks overriding only `is_*_only() -> true`
    // safely materialize and receive every region via `on_region` without spurious probe calls.
    let count_only = sink.is_count_only() && sink.supports_count_summary();
    let lipschitz_only =
        !count_only && sink.is_lipschitz_only() && sink.supports_lipschitz_summary();
    let streaming_o1 = count_only || lipschitz_only;
    let lip_output_map = if lipschitz_only {
        sink.lipschitz_output_map().cloned()
    } else {
        None
    };
    let lip_row_indices = if lipschitz_only {
        sink.lipschitz_row_indices().map(|r| r.to_vec())
    } else {
        None
    };
    let max_memory_bytes = limits.max_memory_bytes.filter(|&m| m > 0);
    let trace_enabled = std::env::var_os("EMPQP_DECOMP_TRACE").is_some();
    let progress_enabled =
        sink.live_max_l2().is_some() || std::env::var_os("EMPQP_PROGRESS").is_some();
    let decomp_start = Instant::now();
    let mut last_progress = decomp_start;
    let is_psd_or_lp = matches!(
        base_prob.class,
        ProblemClass::PositiveSemidefiniteQp | ProblemClass::LinearProgram
    );

    let orig_to_ineq = crate::graph::build_orig_to_ineq(base_prob, dedup_aliases);

    let base_k_box = if base_prob.k_th_norm > 0 && base_prob.p_eff >= 3 {
        compute_certified_k_box_with_deadline(base_prob, deadline)
    } else {
        None
    };

    let mut template_kkt = KktWorkspace::new(base_prob);
    template_kkt.set_strict_radius_cut(strict_radius_cut);
    template_kkt.set_warm_page_cap_for_mem_limit(max_memory_bytes);
    let shared_precomp_bytes = template_kkt.shared_precomp_bytes();
    let per_worker_warm_est = est_warm_worker_ws_bytes(base_prob, &template_kkt);
    let n_threads = compute_effective_decomp_threads(
        n_threads,
        max_memory_bytes,
        streaming_o1,
        base_prob.m_ineq,
        shared_precomp_bytes,
        per_worker_warm_est,
    );
    let leaf_mem_cap = max_memory_bytes
        .map(|m| compute_leaf_mem_cap(m, streaming_o1, n_threads, base_prob.m_ineq));
    // Any symmetry group (`|G| >= 2`) with a verified `Z_2` axis-flip involution runs at full
    // `|G|` on the uncut `depth = 0` root (zero premature cut-plane clipping or marginal-sliver
    // jitter), and falls back smoothly to its `Z_2` half-box only if a split is triggered.
    let (z2_sub_owned, full_sym_root): (Option<(SymmetryGroup, usize)>, Option<&SymmetryGroup>) =
        match z2_sym {
            Some((sym, _)) if sym.order() > 2 => (sym.extract_z2_axis_flip_subgroup(), Some(sym)),
            Some((sym, _)) => (None, Some(sym)),
            None => (None, None),
        };
    let active_z2_sym: Option<(&SymmetryGroup, usize)> = match (&z2_sub_owned, z2_sym) {
        (Some((sub, d0)), _) => Some((sub, *d0)),
        (None, pair) => pair,
    };
    let root_box = if full_sym_root.is_some() {
        LeafBox::root(base_prob.p_eff, None)
    } else {
        LeafBox::root(base_prob.p_eff, active_z2_sym.map(|(_, d0)| d0))
    };
    let root_task = LeafTask {
        allow_split: root_box.can_split(r_cut),
        leaf_box: root_box,
        seed_key: None,
        budget: root_budget,
    };

    #[derive(Default)]
    struct DecompTraceStats {
        max_depth: u16,
        leaves_committed: usize,
        leaves_split: usize,
        leaves_mem_split: usize,
        visited_all: usize,
        visited_committed: usize,
        owned_committed: usize,
    }

    impl DecompTraceStats {
        #[inline]
        fn record_commit(&mut self, visited: usize, owned: usize) {
            self.leaves_committed += 1;
            self.visited_all = self.visited_all.saturating_add(visited);
            self.visited_committed = self.visited_committed.saturating_add(visited);
            self.owned_committed = self.owned_committed.saturating_add(owned);
        }

        #[inline]
        fn record_split(&mut self, visited: usize, mem_split: bool) {
            self.leaves_split += 1;
            if mem_split {
                self.leaves_mem_split += 1;
            }
            self.visited_all = self.visited_all.saturating_add(visited);
        }

        #[inline]
        fn is_mem_split_thrashing(
            &self,
            consec_zero_owned: usize,
            consec_no_commit: usize,
        ) -> bool {
            consec_zero_owned >= 16
                || consec_no_commit >= 28
                || (self.leaves_committed >= 16
                    && self.leaves_mem_split >= 16
                    && self.visited_committed > 20usize.saturating_mul(self.owned_committed.max(1)))
                || (self.leaves_committed >= 16
                    && self.leaves_mem_split >= 24
                    && self.visited_all > 30usize.saturating_mul(self.owned_committed.max(1)))
        }

        fn log_if(
            &self,
            enabled: bool,
            threads: usize,
            n_regions: usize,
            res: &Result<(), SolveStatus>,
        ) {
            if !enabled {
                return;
            }
            let denom = n_regions.max(self.owned_committed).max(1) as f64;
            eprintln!(
            "[decomp_trace] threads={} max_depth={} leaves_committed={} leaves_split={} visited_all={} visited_committed={} owned={} dup_all={:.3} dup_committed={:.3} n_cr={} status={:?}",
            threads,
            self.max_depth,
            self.leaves_committed,
            self.leaves_split,
            self.visited_all,
            self.visited_committed,
            self.owned_committed,
            (self.visited_all as f64) / denom,
            (self.visited_committed as f64) / denom,
            n_regions,
            res,
        );
        }
    }

    fn attach_leaf_shared_caches(
        ws: &mut KktWorkspace,
        licq: Option<&Arc<SharedLicqCircuits>>,
        init_licq_len: usize,
        clauses: Option<&Arc<SharedClauseHub>>,
        init_clause_len: usize,
    ) {
        if let Some(s) = licq {
            ws.attach_shared_licq(Arc::clone(s), init_licq_len);
        }
        if let Some(s) = clauses {
            ws.attach_shared_clauses(Arc::clone(s), init_clause_len);
        }
    }

    let mut trace = DecompTraceStats::default();

    // Single-threaded direct DFS stack (zero thread spawn overhead).
    if n_threads == 1 {
        let stop_flag = AtomicBool::new(false);
        let mut ws = LeafWorkerState::new(base_prob, &template_kkt, base_k_box.as_ref(), deadline);
        let mut total_diag = SolveDiagnostics::default();
        let mut degen_emitted: HashSet<ActiveSetKey> = HashSet::new();
        let mut canon_cache: Option<SharedCanonCache> = None;
        let mut stack: Vec<LeafTask> = vec![root_task];
        let mut run_res = Ok(());
        let mut consec_zero_owned_mem_splits = 0usize;
        let mut consec_mem_splits_no_commit = 0usize;
        let t_solve = ws.prof.start_solve();

        while let Some(task) = stack.pop() {
            trace.max_depth = trace.max_depth.max(task.leaf_box.depth);
            let use_full_sym = task.leaf_box.depth == 0
                && !task.leaf_box.has_any_artificial_cut()
                && full_sym_root.is_some();
            if task.leaf_box.depth > 0 && canon_cache.is_none() {
                let headroom = leaf_mem_cap.map(|cap| {
                    cap.saturating_sub(shared_precomp_bytes.saturating_add(ws.memory_bytes()))
                });
                canon_cache = SharedCanonCache::new(
                    base_prob.m_ineq,
                    base_prob.p_eff,
                    max_memory_bytes,
                    headroom,
                );
            }
            let cache_b = canon_cache.as_ref().map_or(0, |c| c.est_bytes);
            let sink_b = if max_memory_bytes.is_some() {
                sink.current_bytes()
            } else {
                0
            };
            match execute_leaf(
                base_prob,
                online,
                active_z2_sym,
                if use_full_sym { full_sym_root } else { None },
                if task.leaf_box.depth > 0 {
                    canon_cache.as_ref()
                } else {
                    None
                },
                &orig_to_ineq,
                base_k_box.as_ref(),
                r_cut,
                compute_primal_laws,
                is_psd_or_lp,
                count_only,
                lipschitz_only,
                lip_output_map.as_ref(),
                lip_row_indices.as_deref(),
                max_memory_bytes,
                leaf_mem_cap,
                sink_b,
                shared_precomp_bytes
                    .saturating_add(cache_b)
                    .saturating_add(degen_set_bytes(&degen_emitted, base_prob.m_ineq)),
                deadline,
                &stop_flag,
                &degen_emitted,
                leaf_budget,
                task,
                &mut ws,
            ) {
                Ok(LeafOutcome::Split {
                    children,
                    visited_count,
                    owned_count,
                    mem_split,
                    split_levels,
                    leaf_box,
                    split_lipschitz,
                }) => {
                    if lipschitz_only && split_lipschitz.n_regions > 0 {
                        let summary = split_lipschitz.to_summary();
                        sink.observe_lipschitz_bound_ex(&summary);
                    }
                    trace.record_split(visited_count, mem_split);
                    log_split_progress(
                        trace_enabled,
                        sink,
                        trace.leaves_split,
                        leaf_box.depth,
                        visited_count,
                        owned_count,
                        total_diag.n_regions,
                        decomp_start.elapsed().as_secs_f64(),
                        split_levels,
                        &leaf_box,
                    );
                    if max_memory_bytes.is_some() && mem_split {
                        consec_mem_splits_no_commit += 1;
                        if owned_count == 0 {
                            consec_zero_owned_mem_splits += 1;
                        } else {
                            consec_zero_owned_mem_splits = 0;
                        }
                        if trace.is_mem_split_thrashing(
                            consec_zero_owned_mem_splits,
                            consec_mem_splits_no_commit,
                        ) {
                            run_res = Err(SolveStatus::MemoryLimitReached);
                            break;
                        }
                    } else {
                        consec_zero_owned_mem_splits = 0;
                    }
                    stack.extend(children);
                }
                Ok(LeafOutcome::Committed {
                    commit,
                    visited_count,
                    owned_count,
                }) => {
                    consec_zero_owned_mem_splits = 0;
                    consec_mem_splits_no_commit = 0;
                    trace.record_commit(visited_count, owned_count);
                    if let Err(st) = commit_to_sink(
                        commit,
                        sink,
                        limits,
                        base_prob,
                        &mut degen_emitted,
                        None,
                        &mut total_diag,
                        &mut ws.prof,
                    ) {
                        run_res = Err(st);
                        break;
                    }
                    maybe_log_commit_progress(
                        progress_enabled,
                        sink,
                        trace.leaves_committed,
                        total_diag.n_regions,
                        decomp_start,
                        &mut last_progress,
                    );
                }
                Err((st, partial_opt, partial_lip_opt)) => {
                    if let Some(partial) = partial_opt {
                        let _ = commit_to_sink(
                            partial,
                            sink,
                            limits,
                            base_prob,
                            &mut degen_emitted,
                            None,
                            &mut total_diag,
                            &mut ws.prof,
                        );
                    } else if let Some(lip) = partial_lip_opt {
                        if lipschitz_only && lip.n_regions > 0 {
                            let summary = lip.to_summary();
                            sink.observe_lipschitz_bound_ex(&summary);
                        }
                    }
                    run_res = Err(st);
                    break;
                }
            }
        }

        ws.prof.stop_solve(t_solve);
        ws.diag.n_lp_calls +=
            ws.leaf_kkt_ws.cheb_scratch.n_lp_calls + ws.canon_kkt_ws.cheb_scratch.n_lp_calls;
        ws.diag.n_ambiguous_radius_thin +=
            ws.leaf_kkt_ws.n_ambiguous_radius_thin + ws.canon_kkt_ws.n_ambiguous_radius_thin;
        merge_diag(&mut total_diag, &ws.diag);
        let scratch = shared_precomp_bytes
            .saturating_add(degen_set_bytes(&degen_emitted, base_prob.m_ineq))
            .saturating_add(ws.leaf_kkt_ws.memory_bytes())
            .saturating_add(ws.canon_kkt_ws.memory_bytes());
        trace.log_if(trace_enabled, 1, total_diag.n_regions, &run_res);
        return (run_res, total_diag, ws.prof.stats(), scratch);
    }

    // Cooperative Multi-Threaded Coarse-Leaf Engine (`n_threads >= 2`):
    // Persistent scoped worker pool collaborates on ONE coarse leaf at a time so all threads share
    // the full coarse-leaf memory cap (`~0.55 * max_mem`) from the start.
    let persistent_licq = if (1..=MAX_COMPACT_LICQ_M).contains(&base_prob.m_ineq) {
        Some(Arc::new(SharedLicqCircuits::from_seed(
            base_prob.m_ineq,
            &template_kkt.cache.licq_circuits64,
            &template_kkt.cache.licq_circuits_compact,
        )))
    } else {
        None
    };
    let persistent_clauses = if template_kkt.cache.clause_cache.is_enabled() {
        Some(Arc::new(SharedClauseHub::from_local(
            &template_kkt.cache.clause_cache,
        )))
    } else {
        None
    };

    let warm_global_hard = leaf_mem_cap.or(max_memory_bytes).map_or(
        n_threads.saturating_mul(WORKER_FRONTIER_CACHE_CAP_BYTES),
        |cap| compute_warm_global_hard(n_threads, cap),
    );

    let pool = PoolShared {
        base_prob,
        online,
        z2_sym: active_z2_sym,
        full_sym: full_sym_root,
        orig_to_ineq,
        base_k_box,
        r_cut,
        compute_primal_laws,
        is_psd_or_lp,
        count_only,
        lipschitz_only,
        lip_output_map,
        lip_row_indices,
        max_memory_bytes,
        leaf_mem_cap,
        warm_global_hard,
        base_overhead_bytes: shared_precomp_bytes,
        canon_cache_bytes: AtomicUsize::new(0),
        deadline,
        n_threads,
        shared_licq: persistent_licq,
        shared_clauses: persistent_clauses,
        has_degen: CachePadded(AtomicBool::new(false)),
        degen_emitted: RwLock::new(HashSet::new()),
        degen_emitted_bytes: AtomicUsize::new(0),
        round_mu: Mutex::new(RoundDispatch {
            round_id: 0,
            shutdown: false,
            active_leaf: None,
            finished_workers: 0,
        }),
        dispatch_cv: Condvar::new(),
        done_cv: Condvar::new(),
        pool_abort: Mutex::new(None),
    };

    let mut total_diag = SolveDiagnostics::default();
    let mut total_pstats = PhaseStats::default();
    let init_licq_len = pool.shared_licq.as_ref().map_or(0, |s| s.len_hint());
    let init_clause_len = pool.shared_clauses.as_ref().map_or(0, |s| s.len_hint());
    let mut main_ws =
        LeafWorkerState::new(base_prob, &template_kkt, pool.base_k_box.as_ref(), deadline);
    attach_leaf_shared_caches(
        &mut main_ws.leaf_kkt_ws,
        pool.shared_licq.as_ref(),
        init_licq_len,
        pool.shared_clauses.as_ref(),
        init_clause_len,
    );
    let mut main_err: Option<SolveStatus> = None;

    let worker_results: Vec<(SolveDiagnostics, PhaseStats)> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(n_threads);
        for worker_id in 0..n_threads {
            let pool_ref = &pool;
            let tpl_ref = &template_kkt;
            handles.push(
                std::thread::Builder::new()
                    .stack_size(8 * 1024 * 1024)
                    .spawn_scoped(scope, move || {
                        let mut panic_guard = PoolPanicGuard {
                            pool: pool_ref,
                            msg: "domain_decomp cooperative worker panicked unexpectedly",
                            armed: true,
                        };
                        let mut ws = LeafWorkerState::new(
                            pool_ref.base_prob,
                            tpl_ref,
                            pool_ref.base_k_box.as_ref(),
                            pool_ref.deadline,
                        );
                        attach_leaf_shared_caches(
                            &mut ws.leaf_kkt_ws,
                            pool_ref.shared_licq.as_ref(),
                            init_licq_len,
                            pool_ref.shared_clauses.as_ref(),
                            init_clause_len,
                        );
                        ws.visited_l1 = LocalVisitedL1::for_m_ineq(
                            pool_ref.base_prob.m_ineq,
                            pool_ref.max_memory_bytes,
                            pool_ref.n_threads,
                        );
                        let mut steal_cursor = initial_steal_cursor(worker_id, pool_ref.n_threads);
                        let t_solve = ws.prof.start_solve();
                        let mut last_round = 0u64;

                        loop {
                            let (cur_round, leaf_arc) = {
                                let mut r =
                                    pool_ref.round_mu.lock().unwrap_or_else(|e| e.into_inner());
                                loop {
                                    if r.shutdown {
                                        break (0u64, None);
                                    }
                                    if r.round_id > last_round {
                                        if let Some(ref arc) = r.active_leaf {
                                            break (r.round_id, Some(Arc::clone(arc)));
                                        }
                                    }
                                    r = pool_ref
                                        .dispatch_cv
                                        .wait(r)
                                        .unwrap_or_else(|e| e.into_inner());
                                }
                            };
                            let Some(leaf_arc) = leaf_arc else {
                                break;
                            };
                            last_round = cur_round;

                            ws.reset_for_new_leaf(leaf_arc.leaf_k_box);
                            ws.leaf_kkt_ws.attach_warm_page_tracker(Some(Arc::clone(
                                &leaf_arc.warm_page_tracker,
                            )));

                            let batch_flush_mask = if leaf_arc.split_budget < 256 { 1 } else { 16 };
                            let sample_cap = (MAX_SPLIT_SAMPLES / pool_ref.n_threads)
                                .clamp(128, MAX_SPLIT_SAMPLES);

                            let mut worker = CoarseLeafWorker {
                                worker_id,
                                steal_cursor,
                                pool: pool_ref,
                                leaf: &leaf_arc,
                                ws: &mut ws,
                                pending_children: Vec::with_capacity(CHILD_FLUSH_BATCH),
                                pending_children_heap_bytes: 0,
                                cached_global_frontier_b: leaf_arc
                                    .pool
                                    .sum_deque_heap_bytes()
                                    .max(leaf_arc.warm_page_tracker.load(Ordering::Relaxed)),
                                cached_high_mem_pressure: pool_ref
                                    .leaf_mem_cap
                                    .or(pool_ref.max_memory_bytes)
                                    .is_some_and(|cap| {
                                        is_high_mem_pressure(
                                            leaf_arc.estimated_memory_bytes_fast(
                                                pool_ref.shared_overhead_bytes(),
                                            ),
                                            cap,
                                        )
                                    }),
                                local_pops: 0,
                                last_reported_ws_bytes: leaf_arc.worker_ws_bytes[worker_id]
                                    .0
                                    .load(Ordering::Relaxed),
                                local_visited_delta: 0,
                                local_region_delta: 0,
                                local_owned_delta: 0,
                                batch_flush_mask,
                                sample_cap,
                                sample_seen: 0,
                                samples: Vec::new(),
                                axis_energy: vec![0.0; pool_ref.base_prob.p_eff],
                                leaf_count: LeafCountAcc::default(),
                                leaf_lipschitz: LeafLipschitzAcc::default(),
                                leaf_regions: Vec::new(),
                                degen_commits: Vec::new(),
                                local_degen_seen: HashSet::new(),
                                owned_total_worker: 0,
                            };
                            if pool_ref.max_memory_bytes.is_some() {
                                worker.sync_worker_ws_bytes(true);
                            }
                            let out = worker.run();
                            ws.leaf_kkt_ws.attach_warm_page_tracker(None);
                            steal_cursor = (steal_cursor + 1) % pool_ref.n_threads;

                            // Sync any newly discovered global LICQ circuits / Farkas clauses.

                            {
                                let mut slot = leaf_arc.outputs[worker_id]
                                    .lock()
                                    .unwrap_or_else(|e| e.into_inner());
                                *slot = Some(out);
                            }
                            drop(leaf_arc);

                            let mut r = pool_ref.round_mu.lock().unwrap_or_else(|e| e.into_inner());
                            r.finished_workers += 1;
                            if r.finished_workers == pool_ref.n_threads {
                                pool_ref.done_cv.notify_one();
                            }
                        }

                        ws.prof.stop_solve(t_solve);
                        ws.diag.n_lp_calls += ws.leaf_kkt_ws.cheb_scratch.n_lp_calls
                            + ws.canon_kkt_ws.cheb_scratch.n_lp_calls;
                        ws.diag.n_ambiguous_radius_thin += ws.leaf_kkt_ws.n_ambiguous_radius_thin
                            + ws.canon_kkt_ws.n_ambiguous_radius_thin;
                        panic_guard.armed = false;
                        (ws.diag, ws.prof.stats())
                    })
                    .expect("spawn empqp domain_decomp worker"),
            );
        }

        let mut main_guard = PoolPanicGuard {
            pool: &pool,
            msg: "domain_decomp main coordinator panicked unexpectedly",
            armed: true,
        };
        let t_main_solve = main_ws.prof.start_solve();
        let stop_never = AtomicBool::new(false);
        let mut stack: Vec<LeafTask> = vec![root_task];
        let mut degen_main: HashSet<ActiveSetKey> = HashSet::new();
        let mut new_degen_buf: Vec<ActiveSetKey> = Vec::new();
        let mut canon_cache: Option<Arc<SharedCanonCache>> = None;
        let init_per_worker_ws = template_kkt.memory_bytes().saturating_mul(2);
        let mut consec_zero_owned_mem_splits = 0usize;
        let mut consec_mem_splits_no_commit = 0usize;

        while let Some(mut task) = stack.pop() {
            if pool.time_exceeded() {
                main_err = Some(SolveStatus::TimeLimitReached);
                break;
            }
            trace.max_depth = trace.max_depth.max(task.leaf_box.depth);
            let is_depth0 = task.leaf_box.depth == 0;
            let use_full_sym =
                is_depth0 && !task.leaf_box.has_any_artificial_cut() && full_sym_root.is_some();
            if !is_depth0 && canon_cache.is_none() {
                let headroom = leaf_mem_cap.map(|cap| {
                    cap.saturating_sub(
                        shared_precomp_bytes
                            .saturating_add(init_per_worker_ws.saturating_mul(n_threads)),
                    )
                });
                if let Some(c) = SharedCanonCache::new(
                    base_prob.m_ineq,
                    base_prob.p_eff,
                    max_memory_bytes,
                    headroom,
                ) {
                    pool.canon_cache_bytes.store(c.est_bytes, Ordering::Relaxed);
                    canon_cache = Some(Arc::new(c));
                }
            }
            let sink_b = if max_memory_bytes.is_some() {
                sink.current_bytes()
            } else {
                0
            };

            // Phase 1: Main-thread 1T seed + tiny warmup (filters empty/tiny leaves with 0 wakeups).
            let warmup_max_pops = (task.budget / 4).min(24);
            let min_frontier_to_escalate = n_threads.clamp(4, 32);
            let seed_key = task.seed_key.take();
            let w_out = run_leaf_1t_phase(
                base_prob,
                online,
                active_z2_sym,
                if use_full_sym { full_sym_root } else { None },
                if is_depth0 {
                    None
                } else {
                    canon_cache.as_deref()
                },
                &pool.orig_to_ineq,
                pool.base_k_box.as_ref(),
                r_cut,
                compute_primal_laws,
                is_psd_or_lp,
                count_only,
                lipschitz_only,
                pool.lip_output_map.as_ref(),
                pool.lip_row_indices.as_deref(),
                max_memory_bytes,
                leaf_mem_cap,
                sink_b,
                pool.shared_overhead_bytes(),
                deadline,
                &stop_never,
                &degen_main,
                &task,
                seed_key,
                Some(warmup_max_pops),
                Some(min_frontier_to_escalate),
                &mut main_ws,
            );
            let mut commit_and_publish =
                |commit: LeafCommit, publish: bool| -> Result<(), SolveStatus> {
                    new_degen_buf.clear();
                    commit_to_sink(
                        commit,
                        sink,
                        limits,
                        base_prob,
                        &mut degen_main,
                        publish.then_some(&mut new_degen_buf),
                        &mut total_diag,
                        &mut main_ws.prof,
                    )?;
                    if publish && !new_degen_buf.is_empty() {
                        let mut g = pool
                            .degen_emitted
                            .write()
                            .unwrap_or_else(|e| e.into_inner());
                        g.extend(new_degen_buf.drain(..));
                        pool.degen_emitted_bytes.store(
                            degen_set_bytes(&degen_main, base_prob.m_ineq)
                                .saturating_add(degen_set_bytes(&g, base_prob.m_ineq)),
                            Ordering::Relaxed,
                        );
                        pool.has_degen.0.store(true, Ordering::Release);
                    }
                    Ok(())
                };

            if let Some(st) = w_out.err {
                if is_depth0 && st == SolveStatus::TimeLimitReached {
                    let _ = commit_and_publish(
                        LeafCommit {
                            count: w_out.leaf_count,
                            lipschitz: w_out.leaf_lipschitz,
                            regions: w_out.leaf_regions,
                            degen_commits: w_out.degen_commits,
                            count_only,
                            lipschitz_only,
                        },
                        false,
                    );
                } else if lipschitz_only {
                    observe_leaf_lipschitz(sink, &w_out.leaf_lipschitz, &w_out.degen_commits);
                }
                main_err = Some(st);
                break;
            }

            if w_out.budget_hit {
                if lipschitz_only {
                    observe_leaf_lipschitz(sink, &w_out.leaf_lipschitz, &w_out.degen_commits);
                }
                let vlen = w_out.visited.len();
                let owned_w = w_out.n_owned_cells;
                drop((
                    w_out.visited,
                    w_out.fast_q,
                    w_out.cold_q,
                    w_out.leaf_regions,
                    w_out.degen_commits,
                ));
                trace.record_split(vlen, w_out.mem_split);
                log_split_progress(
                    trace_enabled,
                    sink,
                    trace.leaves_split,
                    task.leaf_box.depth,
                    vlen,
                    owned_w,
                    total_diag.n_regions,
                    decomp_start.elapsed().as_secs_f64(),
                    w_out.split_levels,
                    &task.leaf_box,
                );
                if max_memory_bytes.is_some() && w_out.mem_split {
                    consec_mem_splits_no_commit += 1;
                    if owned_w == 0 {
                        consec_zero_owned_mem_splits += 1;
                    } else {
                        consec_zero_owned_mem_splits = 0;
                    }
                    if trace.is_mem_split_thrashing(
                        consec_zero_owned_mem_splits,
                        consec_mem_splits_no_commit,
                    ) {
                        main_err = Some(SolveStatus::MemoryLimitReached);
                        break;
                    }
                } else {
                    consec_zero_owned_mem_splits = 0;
                }
                let (split_box, split_samples) =
                    if let Some(fs) = use_full_sym.then_some(full_sym_root).flatten() {
                        if let Some((_, d0)) = active_z2_sym {
                            (
                                LeafBox::root(base_prob.p_eff, Some(d0)),
                                fold_samples_to_z2_half(w_out.samples, fs, d0),
                            )
                        } else {
                            (task.leaf_box.clone(), w_out.samples)
                        }
                    } else {
                        (task.leaf_box.clone(), w_out.samples)
                    };
                stack.extend(split_box_median(
                    &split_box,
                    split_samples,
                    &w_out.axis_energy,
                    r_cut,
                    leaf_budget,
                    w_out.split_levels,
                ));
                continue;
            }

            if w_out.fast_q.is_empty() && w_out.cold_q.is_empty() {
                consec_zero_owned_mem_splits = 0;
                consec_mem_splits_no_commit = 0;
                let vlen = w_out.visited.len();
                drop(w_out.visited);
                trace.record_commit(vlen, w_out.n_owned_cells);
                let commit = LeafCommit {
                    count: w_out.leaf_count,
                    lipschitz: w_out.leaf_lipschitz,
                    regions: w_out.leaf_regions,
                    degen_commits: w_out.degen_commits,
                    count_only,
                    lipschitz_only,
                };
                if let Err(st) = commit_and_publish(commit, true) {
                    main_err = Some(st);
                    break;
                }
                maybe_log_commit_progress(
                    progress_enabled,
                    sink,
                    trace.leaves_committed,
                    total_diag.n_regions,
                    decomp_start,
                    &mut last_progress,
                );
                continue;
            }

            // Phase 2: Escalate this coarse leaf cooperatively across all `n_threads` workers.
            let init_visited_len = w_out.visited.len();
            let shared_visited = SharedVisited::from_local_for_leaf(
                w_out.visited,
                n_threads,
                task.budget,
                leaf_mem_cap,
            );
            flush_pending_clauses_to_hub(&mut main_ws.leaf_kkt_ws, pool.shared_clauses.as_ref());

            let global_frontier_hard =
                compute_global_frontier_hard(n_threads, leaf_mem_cap, 4, false);
            let (
                local_frontier_cap_only,
                track_dq_total,
                ws_delta_thresh,
                dq_delta_thresh,
                mem_drift_ub,
            ) = compute_mem_tracking_thresholds(n_threads, global_frontier_hard, max_memory_bytes);
            let (steal_pool, _) = StealPool::from_queues(
                w_out.fast_q,
                w_out.cold_q,
                n_threads,
                16,
                global_frontier_hard,
                local_frontier_cap_only,
                max_memory_bytes.is_some(),
                track_dq_total,
                dq_delta_thresh,
            );
            let worker_ws_bytes = (0..n_threads)
                .map(|_| CachePadded(AtomicUsize::new(init_per_worker_ws)))
                .collect::<Vec<_>>()
                .into_boxed_slice();
            let outputs = (0..n_threads)
                .map(|_| Mutex::new(None))
                .collect::<Vec<_>>()
                .into_boxed_slice();

            let leaf_state = Arc::new(CoarseLeafState {
                leaf_prob: main_ws.leaf_prob.clone(),
                leaf_box: task.leaf_box.clone(),
                use_full_sym,
                canon_cache: if is_depth0 { None } else { canon_cache.clone() },
                leaf_k_box: w_out.leaf_k_box,
                split_budget: task.budget,
                allow_split: task.allow_split,
                sink_bytes_committed: sink_b,
                ws_delta_thresh,
                mem_drift_ub,
                visited: shared_visited,
                pool: steal_pool,
                warm_page_tracker: w_out.warm_page_tracker,
                worker_ws_bytes,
                total_worker_ws_bytes: CachePadded(AtomicIsize::new(
                    n_threads.saturating_mul(init_per_worker_ws) as isize,
                )),
                leaf_regions_bytes: CachePadded(AtomicUsize::new(w_out.leaf_regions_bytes)),
                visited_count: CachePadded(AtomicUsize::new(init_visited_len)),
                region_count: CachePadded(AtomicUsize::new(w_out.n_region_cells)),
                owned_count: CachePadded(AtomicUsize::new(w_out.n_owned_cells)),
                budget_hit: CachePadded(AtomicBool::new(false)),
                mem_split: AtomicBool::new(false),
                split_levels: AtomicUsize::new(1),
                cap_evict_last_vlen: Mutex::new(0),
                outputs,
            });

            {
                let mut r = pool.round_mu.lock().unwrap_or_else(|e| e.into_inner());
                r.active_leaf = Some(Arc::clone(&leaf_state));
                r.finished_workers = 0;
                r.round_id = r.round_id.wrapping_add(1);
                pool.dispatch_cv.notify_all();
                while r.finished_workers < n_threads && !r.shutdown {
                    r = pool.done_cv.wait(r).unwrap_or_else(|e| e.into_inner());
                }
                r.active_leaf = None;
            }

            let leaf_visited_count = leaf_state.visited.total_entries();
            let leaf_budget_hit = leaf_state.budget_hit.0.load(Ordering::Acquire);
            let leaf_mem_split = leaf_state.mem_split.load(Ordering::Acquire);
            let leaf_split_levels = leaf_state.split_levels.load(Ordering::Acquire);
            let leaf_abort = leaf_state.pool.clone_abort_status();
            let pool_abort = pool
                .pool_abort
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            let round_outs: Vec<WorkerRoundOutput> = leaf_state
                .outputs
                .iter()
                .filter_map(|slot| slot.lock().unwrap_or_else(|e| e.into_inner()).take())
                .collect();
            drop(leaf_state);

            if let Some(st) = pool_abort.or(leaf_abort) {
                trace.visited_all = trace.visited_all.saturating_add(leaf_visited_count);
                if is_depth0 && st == SolveStatus::TimeLimitReached {
                    let (mut c, mut lip, mut regs, mut deg) = (
                        w_out.leaf_count,
                        w_out.leaf_lipschitz,
                        w_out.leaf_regions,
                        w_out.degen_commits,
                    );
                    for o in round_outs {
                        c.merge_from(&o.leaf_count);
                        lip.merge_from(&o.leaf_lipschitz);
                        regs.extend(o.leaf_regions);
                        deg.extend(o.degen_commits);
                    }
                    let _ = commit_and_publish(
                        LeafCommit {
                            count: c,
                            lipschitz: lip,
                            regions: regs,
                            degen_commits: deg,
                            count_only,
                            lipschitz_only,
                        },
                        false,
                    );
                } else if lipschitz_only {
                    let mut merged_lip = w_out.leaf_lipschitz;
                    merge_degen_lipschitz(&mut merged_lip, &w_out.degen_commits);
                    for o in round_outs {
                        merged_lip.merge_from(&o.leaf_lipschitz);
                        merge_degen_lipschitz(&mut merged_lip, &o.degen_commits);
                    }
                    if merged_lip.n_regions > 0 {
                        let summary = merged_lip.to_summary();
                        sink.observe_lipschitz_bound_ex(&summary);
                    }
                }
                main_err = Some(st);
                break;
            }

            if leaf_budget_hit {
                let mut merged_lip = w_out.leaf_lipschitz;
                if lipschitz_only {
                    merge_degen_lipschitz(&mut merged_lip, &w_out.degen_commits);
                }
                drop((w_out.leaf_regions, w_out.degen_commits));
                let (mut merged_samples, mut merged_energy, mut owned_tot) =
                    (w_out.samples, w_out.axis_energy, w_out.n_owned_cells);
                for o in round_outs {
                    if lipschitz_only {
                        merged_lip.merge_from(&o.leaf_lipschitz);
                        merge_degen_lipschitz(&mut merged_lip, &o.degen_commits);
                    }
                    owned_tot = owned_tot.saturating_add(o.owned_count);
                    if merged_samples.len() < MAX_SPLIT_SAMPLES {
                        let rem = MAX_SPLIT_SAMPLES - merged_samples.len();
                        merged_samples.extend(o.samples.into_iter().take(rem));
                    }
                    for d in 0..base_prob.p_eff {
                        merged_energy[d] += o.axis_energy[d];
                    }
                }
                if lipschitz_only && merged_lip.n_regions > 0 {
                    let summary = merged_lip.to_summary();
                    sink.observe_lipschitz_bound_ex(&summary);
                }
                trace.record_split(leaf_visited_count, leaf_mem_split);
                log_split_progress(
                    trace_enabled,
                    sink,
                    trace.leaves_split,
                    task.leaf_box.depth,
                    leaf_visited_count,
                    owned_tot,
                    total_diag.n_regions,
                    decomp_start.elapsed().as_secs_f64(),
                    leaf_split_levels,
                    &task.leaf_box,
                );
                if max_memory_bytes.is_some() && leaf_mem_split {
                    consec_mem_splits_no_commit += 1;
                    if owned_tot == 0 {
                        consec_zero_owned_mem_splits += 1;
                    } else {
                        consec_zero_owned_mem_splits = 0;
                    }
                    if trace.is_mem_split_thrashing(
                        consec_zero_owned_mem_splits,
                        consec_mem_splits_no_commit,
                    ) {
                        main_err = Some(SolveStatus::MemoryLimitReached);
                        break;
                    }
                } else {
                    consec_zero_owned_mem_splits = 0;
                }
                let (split_box, split_samples) =
                    if let Some(fs) = use_full_sym.then_some(full_sym_root).flatten() {
                        if let Some((_, d0)) = active_z2_sym {
                            (
                                LeafBox::root(base_prob.p_eff, Some(d0)),
                                fold_samples_to_z2_half(merged_samples, fs, d0),
                            )
                        } else {
                            (task.leaf_box.clone(), merged_samples)
                        }
                    } else {
                        (task.leaf_box.clone(), merged_samples)
                    };
                stack.extend(split_box_median(
                    &split_box,
                    split_samples,
                    &merged_energy,
                    r_cut,
                    leaf_budget,
                    leaf_split_levels,
                ));
                continue;
            }

            let (
                mut merged_count,
                mut merged_lip,
                mut merged_regions,
                mut merged_degen,
                mut leaf_owned,
            ) = (
                w_out.leaf_count,
                w_out.leaf_lipschitz,
                w_out.leaf_regions,
                w_out.degen_commits,
                w_out.n_owned_cells,
            );
            for o in round_outs {
                merged_count.merge_from(&o.leaf_count);
                merged_lip.merge_from(&o.leaf_lipschitz);
                merged_regions.extend(o.leaf_regions);
                merged_degen.extend(o.degen_commits);
                leaf_owned = leaf_owned.saturating_add(o.owned_count);
            }
            consec_zero_owned_mem_splits = 0;
            consec_mem_splits_no_commit = 0;
            trace.record_commit(leaf_visited_count, leaf_owned);
            let commit = LeafCommit {
                count: merged_count,
                lipschitz: merged_lip,
                regions: merged_regions,
                degen_commits: merged_degen,
                count_only,
                lipschitz_only,
            };
            if let Err(st) = commit_and_publish(commit, true) {
                main_err = Some(st);
                break;
            }
            maybe_log_commit_progress(
                progress_enabled,
                sink,
                trace.leaves_committed,
                total_diag.n_regions,
                decomp_start,
                &mut last_progress,
            );
        }

        // Clean shutdown of persistent worker pool.
        {
            let mut r = pool.round_mu.lock().unwrap_or_else(|e| e.into_inner());
            r.shutdown = true;
            r.active_leaf = None;
            pool.dispatch_cv.notify_all();
        }
        main_ws.prof.stop_solve(t_main_solve);
        main_ws.diag.n_lp_calls += main_ws.leaf_kkt_ws.cheb_scratch.n_lp_calls
            + main_ws.canon_kkt_ws.cheb_scratch.n_lp_calls;
        main_ws.diag.n_ambiguous_radius_thin += main_ws.leaf_kkt_ws.n_ambiguous_radius_thin
            + main_ws.canon_kkt_ws.n_ambiguous_radius_thin;
        main_guard.armed = false;

        let mut out = Vec::with_capacity(handles.len());
        for h in handles {
            if let Ok(res) = h.join() {
                out.push(res);
            } else {
                let mut ab = pool.pool_abort.lock().unwrap_or_else(|e| e.into_inner());
                if ab.is_none() {
                    *ab = Some(SolveStatus::NumericalError {
                        reason: "domain_decomp cooperative worker panicked".to_string(),
                    });
                }
            }
        }
        out
    });

    merge_diag(&mut total_diag, &main_ws.diag);
    total_pstats.merge(&main_ws.prof.stats());
    for (w_diag, w_pstats) in worker_results {
        merge_diag(&mut total_diag, &w_diag);
        total_pstats.merge(&w_pstats);
    }

    let run_res = match main_err.or_else(|| {
        pool.pool_abort
            .into_inner()
            .unwrap_or_else(|e| e.into_inner())
    }) {
        Some(st) => Err(st),
        None => Ok(()),
    };
    trace.log_if(trace_enabled, n_threads, total_diag.n_regions, &run_res);
    let scratch = shared_precomp_bytes
        .saturating_add(template_kkt.memory_bytes().saturating_mul(n_threads * 2));
    (run_res, total_diag, total_pstats, scratch)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{solve_with_settings, solve_with_sink};
    use crate::sinks::CountOnlySink;
    use empqp_core::types::{ExplicitSolution, MpqpRaw, SolveSettings, R_MIN};
    use std::collections::{BTreeMap, BTreeSet};
    use std::sync::OnceLock;

    fn active_set_multiset(sol: &ExplicitSolution) -> BTreeMap<Vec<u32>, usize> {
        let mut map = BTreeMap::new();
        for r in 0..sol.n_regions {
            let mut act = sol.region_active_set(r).to_vec();
            act.sort_unstable();
            *map.entry(act).or_insert(0) += 1;
        }
        map
    }

    fn assert_exact_parity_and_verify(
        label: &str,
        raw: &MpqpRaw,
        mono: &ExplicitSolution,
        decomp: &ExplicitSolution,
        count_n: usize,
    ) {
        assert_eq!(decomp.status, SolveStatus::Solved, "{label}: decomp status");
        assert_eq!(
            decomp.diagnostics.inward_probes, 0,
            "{label}: inward_probes must be 0"
        );
        assert!(
            decomp.diagnostics.max_kkt_residual <= 1e-9,
            "{label}: max_kkt={:e} > 1e-9",
            decomp.diagnostics.max_kkt_residual
        );
        assert_eq!(
            decomp.n_regions, mono.n_regions,
            "{label}: n_regions mismatch (decomp={} vs mono={})",
            decomp.n_regions, mono.n_regions
        );
        assert_eq!(
            count_n, mono.n_regions,
            "{label}: CountOnlySink mismatch (count={count_n} vs mono={})",
            mono.n_regions
        );
        let m_mono = active_set_multiset(mono);
        let m_dec = active_set_multiset(decomp);
        for (k, &cnt) in &m_dec {
            assert_eq!(
                cnt, 1,
                "{label}: duplicate active set emitted: {k:?} x{cnt}"
            );
        }
        assert_eq!(
            m_dec, m_mono,
            "{label}: active-set multiset diverged from monolithic"
        );
        let rep = empqp_verify::verify_solution(raw, decomp);
        assert!(
            rep.passed && rep.true_gaps == 0 && rep.overlap_errors == 0 && rep.kkt_failures == 0,
            "{label}: empqp-verify failed: gaps={} ovlp={} kkt={} reasons={:?}",
            rep.true_gaps,
            rep.overlap_errors,
            rep.kkt_failures,
            rep.fail_reasons
        );
    }

    fn assert_degen_verify_and_count_parity(
        label: &str,
        raw: &MpqpRaw,
        decomp: &ExplicitSolution,
        count_n: usize,
    ) {
        assert_eq!(decomp.status, SolveStatus::Solved, "{label}: decomp status");
        assert_eq!(
            decomp.diagnostics.inward_probes, 0,
            "{label}: inward_probes must be 0"
        );
        assert!(
            decomp.diagnostics.max_kkt_residual <= 1e-9,
            "{label}: max_kkt={:e} > 1e-9",
            decomp.diagnostics.max_kkt_residual
        );
        assert_eq!(
            count_n, decomp.n_regions,
            "{label}: CountOnlySink mismatch (count={count_n} vs full={})",
            decomp.n_regions
        );
        let m_dec = active_set_multiset(decomp);
        for (k, &cnt) in &m_dec {
            assert_eq!(
                cnt, 1,
                "{label}: duplicate active set emitted: {k:?} x{cnt}"
            );
        }
        let rep = empqp_verify::verify_solution(raw, decomp);
        assert!(
            rep.passed && rep.true_gaps == 0 && rep.overlap_errors == 0 && rep.kkt_failures == 0,
            "{label}: empqp-verify failed: gaps={} ovlp={} kkt={} reasons={:?}",
            rep.true_gaps,
            rep.overlap_errors,
            rep.kkt_failures,
            rep.fail_reasons
        );
    }

    fn run_explicit_leaf_partition(
        raw: &MpqpRaw,
        boxes: &[LeafBox],
        r_cut: f64,
        z2_sym: Option<(&SymmetryGroup, usize)>,
    ) -> (Vec<Vec<u32>>, usize) {
        let (sol, count_total) =
            run_explicit_leaf_partition_solution_with(raw, boxes, r_cut, z2_sym);
        let all_acts = (0..sol.n_regions)
            .map(|r| {
                let mut a = sol.region_active_set(r).to_vec();
                a.sort_unstable();
                a
            })
            .collect();
        (all_acts, count_total)
    }

    fn run_explicit_leaf_partition_solution(
        raw: &MpqpRaw,
        boxes: &[LeafBox],
        r_cut: f64,
    ) -> (ExplicitSolution, usize) {
        run_explicit_leaf_partition_solution_with(raw, boxes, r_cut, None)
    }

    fn run_explicit_leaf_partition_solution_with(
        raw: &MpqpRaw,
        boxes: &[LeafBox],
        r_cut: f64,
        z2_sym: Option<(&SymmetryGroup, usize)>,
    ) -> (ExplicitSolution, usize) {
        let prob = NormalizedProblem::from_raw(raw).unwrap();
        let online_cell = OnceLock::new();
        let online_ref = OnlineRef::Lazy {
            prob: &prob,
            cell: &online_cell,
        };
        let mut orig_to_ineq = vec![usize::MAX; prob.raw.m];
        for (ii, &orig_r) in prob.ineq_orig_indices.iter().enumerate() {
            orig_to_ineq[orig_r] = ii;
        }
        let template_kkt = KktWorkspace::new(&prob);
        let stop_flag = AtomicBool::new(false);
        let mut ws_full = LeafWorkerState::new(&prob, &template_kkt, None, None);
        let mut ws_cnt = LeafWorkerState::new(&prob, &template_kkt, None, None);
        let mut degen_full: HashSet<ActiveSetKey> = HashSet::new();
        let mut degen_cnt: HashSet<ActiveSetKey> = HashSet::new();
        let mut sink_full = crate::sinks::FullExplicitSink::new(raw.n, raw.m, raw.p, true, None);
        let mut sink_cnt = CountOnlySink::new();
        let limits = ResourceLimits::default();
        let mut diag_full = SolveDiagnostics::default();
        let mut diag_cnt = SolveDiagnostics::default();

        for bx in boxes {
            let task_f = LeafTask {
                leaf_box: bx.clone(),
                seed_key: None,
                allow_split: false,
                budget: usize::MAX,
            };
            match execute_leaf(
                &prob,
                online_ref,
                z2_sym,
                None,
                None,
                &orig_to_ineq,
                None,
                r_cut,
                true,
                false,
                false,
                false,
                None,
                None,
                None,
                None,
                0,
                0,
                None,
                &stop_flag,
                &degen_full,
                usize::MAX,
                task_f,
                &mut ws_full,
            )
            .expect("leaf full solve failed")
            {
                LeafOutcome::Committed { commit, .. } => {
                    commit_to_sink(
                        commit,
                        &mut sink_full,
                        &limits,
                        &prob,
                        &mut degen_full,
                        None,
                        &mut diag_full,
                        &mut ws_full.prof,
                    )
                    .expect("commit full failed");
                }
                _ => panic!("unexpected leaf outcome"),
            }

            let task_c = LeafTask {
                leaf_box: bx.clone(),
                seed_key: None,
                allow_split: false,
                budget: usize::MAX,
            };
            match execute_leaf(
                &prob,
                online_ref,
                z2_sym,
                None,
                None,
                &orig_to_ineq,
                None,
                r_cut,
                false,
                false,
                true,
                false,
                None,
                None,
                None,
                None,
                0,
                0,
                None,
                &stop_flag,
                &degen_cnt,
                usize::MAX,
                task_c,
                &mut ws_cnt,
            )
            .expect("leaf count solve failed")
            {
                LeafOutcome::Committed { commit, .. } => {
                    commit_to_sink(
                        commit,
                        &mut sink_cnt,
                        &limits,
                        &prob,
                        &mut degen_cnt,
                        None,
                        &mut diag_cnt,
                        &mut ws_cnt.prof,
                    )
                    .expect("commit count failed");
                }
                _ => panic!("unexpected count leaf outcome"),
            }
        }
        merge_diag(&mut diag_full, &ws_full.diag);
        let sol = sink_full.into_solution(
            SolveStatus::Solved,
            prob.class,
            r_cut,
            prob.theta_center.clone(),
            prob.theta_scale.clone(),
            None,
            diag_full,
        );
        (sol, sink_cnt.n_regions)
    }

    /// Domain-decomp Test 1 (thin-region preservation): Thin region `r_full = 1.1e-7` sliced dead-center in 1D AND sliced
    /// at its exact 3D corner `(cx, cy, cz)` across all 8 octants (asymmetric so `sym = None`).
    #[test]
    fn test_decomp_thin_region_center_and_3d_corner_cut() {
        let r_thin = 1.1e-7_f64;
        let shift = [0.0_f64, 0.2_f64, -0.3_f64];
        let mut a = vec![0.0; 6 * 3];
        let mut b = vec![0.0; 6];
        for d in 0..3 {
            a[(2 * d) * 3 + d] = 1.0;
            b[2 * d] = shift[d] + r_thin;
            a[(2 * d + 1) * 3 + d] = -1.0;
            b[2 * d + 1] = -shift[d] + r_thin;
        }
        let raw = MpqpRaw {
            n: 3,
            m: 6,
            p: 3,
            k_th: 0,
            n_eq: 0,
            flags: 0,
            h: vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            f: vec![0.0; 3],
            f_th: vec![-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0],
            a,
            b,
            b_th: vec![0.0; 6 * 3],
            thmin: vec![-1.0; 3],
            thmax: vec![1.0; 3],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: Vec::new(),
            meta_json: String::new(),
        };

        let mono = solve_with_settings(&raw, &SolveSettings::with_min_radius(R_MIN));
        assert_eq!(mono.status, SolveStatus::Solved);
        assert_eq!(mono.n_regions, 27);
        let mono_set = active_set_multiset(&mono);
        assert_eq!(mono_set.get(&vec![]), Some(&1));

        let boxes_1d = vec![
            LeafBox {
                lb: vec![-1.0, -1.0, -1.0].into_boxed_slice(),
                ub: vec![shift[0], 1.0, 1.0].into_boxed_slice(),
                depth: 1,
            },
            LeafBox {
                lb: vec![shift[0], -1.0, -1.0].into_boxed_slice(),
                ub: vec![1.0, 1.0, 1.0].into_boxed_slice(),
                depth: 1,
            },
        ];
        let (acts_1d, cnt_1d) = run_explicit_leaf_partition(&raw, &boxes_1d, R_MIN, None);
        assert_eq!(acts_1d.len(), 27);
        assert_eq!(cnt_1d, 27);
        let set_1d: BTreeSet<Vec<u32>> = acts_1d.into_iter().collect();
        assert_eq!(set_1d.len(), 27);
        assert!(set_1d.contains(&vec![]));

        let mut boxes_8 = Vec::with_capacity(8);
        for mask in 0..8usize {
            let mut lb = vec![-1.0; 3];
            let mut ub = vec![1.0; 3];
            for d in 0..3 {
                if (mask & (1 << d)) == 0 {
                    ub[d] = shift[d];
                } else {
                    lb[d] = shift[d];
                }
            }
            boxes_8.push(LeafBox {
                lb: lb.into_boxed_slice(),
                ub: ub.into_boxed_slice(),
                depth: 3,
            });
        }
        let (acts_8, cnt_8) = run_explicit_leaf_partition(&raw, &boxes_8, R_MIN, None);
        assert_eq!(acts_8.len(), 27);
        assert_eq!(cnt_8, 27);
        let set_8: BTreeSet<Vec<u32>> = acts_8.into_iter().collect();
        assert_eq!(set_8.len(), 27);
        assert!(set_8.contains(&vec![]));
    }

    /// Domain-decomp Test 2 (minimum box-width guard): `w = 40 * r_cut` must refuse splitting, while
    /// `w = 200 * r_cut` under maximally skewed 10/90 median samples guarantees every child keeps
    /// `w_child >= 20 * r_cut` and `eps_pad == 2 * r_cut >= r_cut` with 0 missed thin regions.
    #[test]
    fn test_min_w_200_rcut_skewed_10_90_split_and_thin_region() {
        let r_cut = R_MIN;
        // (a) Box with width `40 * r_cut` must not be splittable.
        let narrow = LeafBox {
            lb: vec![0.0, 0.0].into_boxed_slice(),
            ub: vec![40.0 * r_cut, 40.0 * r_cut].into_boxed_slice(),
            depth: 1,
        };
        assert!(
            !narrow.can_split(r_cut),
            "40*r_cut box must not split under 10/90 clamp"
        );
        assert!((narrow.eps_pad(r_cut) - 2.0 * r_cut).abs() <= 1e-18);

        let skewed_narrow_samples: Vec<CenterSample> = (0..16)
            .map(|i| CenterSample {
                center: CenterVec::from_slice(&[
                    0.01 * 40.0 * r_cut + (i as f64) * 1e-12,
                    0.5 * 40.0 * r_cut,
                ]),
                key: ActiveSetKey::U64(i as u64),
            })
            .collect();
        let no_split = split_box_median(&narrow, skewed_narrow_samples, &[1.0, 0.0], r_cut, 100, 1);
        assert_eq!(no_split.len(), 1, "40*r_cut box must remain unsplit");
        assert!(!no_split[0].allow_split);

        // (b) Box with width `200 * r_cut` + extreme 10/90 skewed samples MUST preserve
        // `w_child >= 20 * r_cut` and `eps_pad == 2 * r_cut` in both children.
        let w200 = 200.0 * r_cut;
        let box200 = LeafBox {
            lb: vec![0.0, -1.0].into_boxed_slice(),
            ub: vec![w200, 1.0].into_boxed_slice(),
            depth: 1,
        };
        assert!(box200.can_split(r_cut));
        let skewed_200_samples: Vec<CenterSample> = (0..32)
            .map(|i| {
                // 90% clustered at `lb + 0.01 * w`, 10% at `ub - 0.01 * w` -> forces exact 10% clamp.
                let x = if i < 28 {
                    0.01 * w200 + (i as f64) * 1e-11
                } else {
                    0.99 * w200 - (i as f64) * 1e-11
                };
                CenterSample {
                    center: CenterVec::from_slice(&[x, 0.0]),
                    key: ActiveSetKey::U64(i as u64),
                }
            })
            .collect();
        let children = split_box_median(&box200, skewed_200_samples, &[10.0, 0.0], r_cut, 100, 1);
        assert_eq!(children.len(), 2);
        for c in &children {
            let cw = c.leaf_box.ub[0] - c.leaf_box.lb[0];
            assert!(
                cw >= 20.0 * r_cut - 1e-18,
                "10/90 child width {cw:e} must be >= 20*r_cut"
            );
            let ep = c.leaf_box.eps_pad(r_cut);
            assert!(
                (ep - 2.0 * r_cut).abs() <= 1e-18,
                "eps_pad={ep:e} must remain exact 2*r_cut"
            );
        }

        // (c) End-to-end thin cross-cut region `r_full = 1.1 * r_cut` straddling the exact 10/90
        // cut plane inside a `200 * r_cut` strip (`[-1, 0], [0, 20*r_cut], [20*r_cut, 200*r_cut], [200*r_cut, 1]`).
        let cut_x = 20.0 * r_cut;
        let r_thin = 1.1 * r_cut;
        let raw = MpqpRaw {
            n: 2,
            m: 4,
            p: 2,
            k_th: 0,
            n_eq: 0,
            flags: 0,
            h: vec![1.0, 0.0, 0.0, 1.0],
            f: vec![0.0, 0.0],
            f_th: vec![-1.0, 0.0, 0.0, -1.0],
            a: vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
            b: vec![cut_x + r_thin, -cut_x + r_thin, 0.2 + r_thin, -0.2 + r_thin],
            b_th: vec![0.0; 4 * 2],
            thmin: vec![-1.0, -1.0],
            thmax: vec![1.0, 1.0],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: Vec::new(),
            meta_json: String::new(),
        };
        let mono = solve_with_settings(&raw, &SolveSettings::with_min_radius(r_cut));
        assert_eq!(mono.status, SolveStatus::Solved);
        assert_eq!(mono.n_regions, 9);

        let boxes = vec![
            LeafBox {
                lb: vec![-1.0, -1.0].into_boxed_slice(),
                ub: vec![0.0, 1.0].into_boxed_slice(),
                depth: 2,
            },
            LeafBox {
                lb: vec![0.0, -1.0].into_boxed_slice(),
                ub: vec![cut_x, 1.0].into_boxed_slice(),
                depth: 3,
            },
            LeafBox {
                lb: vec![cut_x, -1.0].into_boxed_slice(),
                ub: vec![w200, 1.0].into_boxed_slice(),
                depth: 3,
            },
            LeafBox {
                lb: vec![w200, -1.0].into_boxed_slice(),
                ub: vec![1.0, 1.0].into_boxed_slice(),
                depth: 2,
            },
        ];
        for bx in &boxes {
            assert!(
                bx.eps_pad(r_cut) >= 2.0 * r_cut - 1e-18,
                "every leaf must retain eps_pad >= 2*r_cut"
            );
        }
        let (sol, cnt) = run_explicit_leaf_partition_solution(&raw, &boxes, r_cut);
        assert_exact_parity_and_verify("p0_1_skewed_10_90_thin", &raw, &mono, &sol, cnt);

        // NaN-safe check on `contains_half_open`.
        assert!(!box200.contains_half_open(&[f64::NAN, 0.0]));
        assert!(!box200.contains_half_open(&[0.5 * w200, f64::NAN]));
    }

    /// Domain-decomp Test 3 (primal degeneracy): 4-sided square pyramid AND 5-sided pentagonal pyramid primal
    /// degeneracy straddling cut plane `x = 0`, verifying 0 True Gaps, 0 Overlaps, 0 KKT failures,
    /// 0 duplicate active sets, and exact `CountOnlySink == FullExplicitSink` across 1T/4T.
    #[test]
    fn test_primal_degenerate_4_and_5_sided_pyramids_cross_cut() {
        // (A) Primal-degenerate 4-sided square pyramid: n=3, m=4, p=3
        // a_0=(-1,1,-1), a_1=(1,1,-1), a_2=(1,-1,-1), a_3=(-1,-1,-1), b=0.
        // Slightly asymmetric SPD H + tiny f breaks symmetry (`sym = None`) while keeping the
        // 4-constraint primal-degenerate apex z=0 centered across the cut plane x=0.
        let raw_4pyr = MpqpRaw {
            n: 3,
            m: 4,
            p: 3,
            k_th: 0,
            n_eq: 0,
            flags: 0,
            h: vec![1.0, 0.05, -0.02, 0.05, 1.15, 0.03, -0.02, 0.03, 1.25],
            f: vec![0.01, -0.02, 0.0],
            f_th: vec![-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0],
            a: vec![
                -1.0, 1.0, -1.0, // a_0
                1.0, 1.0, -1.0, // a_1
                1.0, -1.0, -1.0, // a_2
                -1.0, -1.0, -1.0, // a_3
            ],
            b: vec![0.0; 4],
            b_th: vec![0.0; 4 * 3],
            thmin: vec![-1.0; 3],
            thmax: vec![1.0; 3],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: Vec::new(),
            meta_json: String::new(),
        };

        // Explicit forced cut plane `x = 0` slicing directly through the 4-sided degenerate cone.
        let boxes_x0 = vec![
            LeafBox {
                lb: vec![-1.0, -1.0, -1.0].into_boxed_slice(),
                ub: vec![0.0, 1.0, 1.0].into_boxed_slice(),
                depth: 1,
            },
            LeafBox {
                lb: vec![0.0, -1.0, -1.0].into_boxed_slice(),
                ub: vec![1.0, 1.0, 1.0].into_boxed_slice(),
                depth: 1,
            },
        ];
        let (sol_4_x0, cnt_4_x0) =
            run_explicit_leaf_partition_solution(&raw_4pyr, &boxes_x0, R_MIN);
        assert_degen_verify_and_count_parity("4pyr_cut_x0", &raw_4pyr, &sol_4_x0, cnt_4_x0);

        for (budget, threads) in [(1usize, 1usize), (2, 1), (4, 1), (2, 4), (4, 4)] {
            let mut s = SolveSettings::with_min_radius(R_MIN);
            s.threads = threads;
            s.decomp_budget = budget;
            let dec = solve_with_settings(&raw_4pyr, &s);
            let mut cs = CountOnlySink::new();
            let (st_c, _, _) = solve_with_sink(&raw_4pyr, &s, &mut cs);
            assert_eq!(st_c, SolveStatus::Solved);
            assert_degen_verify_and_count_parity(
                &format!("4pyr_b{budget}_t{threads}"),
                &raw_4pyr,
                &dec,
                cs.n_regions,
            );
        }

        // (B) 5-sided pentagonal pyramid: n=3, m=5, p=3 with 5 rays around z = -1 meeting at z = 0.
        let mut a5 = Vec::with_capacity(5 * 3);
        for k in 0..5 {
            let ang = 0.13 + (k as f64) * (2.0 * std::f64::consts::PI / 5.0);
            a5.push(ang.cos());
            a5.push(ang.sin());
            a5.push(-1.0);
        }
        let raw_5pyr = MpqpRaw {
            n: 3,
            m: 5,
            p: 3,
            k_th: 0,
            n_eq: 0,
            flags: 0,
            h: vec![1.0, -0.04, 0.02, -0.04, 1.2, -0.03, 0.02, -0.03, 1.3],
            f: vec![-0.015, 0.01, 0.0],
            f_th: vec![-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0],
            a: a5,
            b: vec![0.0; 5],
            b_th: vec![0.0; 5 * 3],
            thmin: vec![-1.0; 3],
            thmax: vec![1.0; 3],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: Vec::new(),
            meta_json: String::new(),
        };

        let (sol_5_x0, cnt_5_x0) =
            run_explicit_leaf_partition_solution(&raw_5pyr, &boxes_x0, R_MIN);
        assert_degen_verify_and_count_parity("5pyr_cut_x0", &raw_5pyr, &sol_5_x0, cnt_5_x0);

        for (budget, threads) in [(2usize, 1usize), (5, 1), (2, 4), (5, 4)] {
            let mut s = SolveSettings::with_min_radius(R_MIN);
            s.threads = threads;
            s.decomp_budget = budget;
            let dec = solve_with_settings(&raw_5pyr, &s);
            let mut cs = CountOnlySink::new();
            let (st_c, _, _) = solve_with_sink(&raw_5pyr, &s, &mut cs);
            assert_eq!(st_c, SolveStatus::Solved);
            assert_degen_verify_and_count_parity(
                &format!("5pyr_b{budget}_t{threads}"),
                &raw_5pyr,
                &dec,
                cs.n_regions,
            );
        }
    }

    /// Domain-decomp Test 4 (cut-plane boundary): Forced cut plane landing bit-exact on `theta_canon(A)` and 4-quadrant
    /// corner meeting bit-exact at `(theta_canon[0], theta_canon[1])`.
    #[test]
    fn test_decomp_cut_bit_exact_on_canonical_center() {
        let raw = MpqpRaw {
            n: 2,
            m: 6,
            p: 2,
            k_th: 0,
            n_eq: 0,
            flags: 0,
            h: vec![2.0, 0.3, 0.3, 1.5],
            f: vec![0.1, -0.15],
            f_th: vec![-1.0, 0.2, 0.1, -1.0],
            a: vec![
                1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0, 1.0, 1.0, -1.0, 0.5,
            ],
            b: vec![0.35, 0.45, 0.40, 0.50, 0.55, 0.60],
            b_th: vec![0.0; 6 * 2],
            thmin: vec![-1.0, -1.0],
            thmax: vec![1.0, 1.0],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: Vec::new(),
            meta_json: String::new(),
        };

        let mono = solve_with_settings(&raw, &SolveSettings::with_min_radius(R_MIN));
        assert_eq!(mono.status, SolveStatus::Solved);

        let prob = NormalizedProblem::from_raw(&raw).unwrap();
        let mut ws = KktWorkspace::new(&prob);
        let mut prof = PhaseProfiler::new();
        let key0 = ActiveSetKey::empty(prob.m_ineq);
        let c_exact = match evaluate_canonical_full_domain(&prob, &key0, R_MIN, &mut ws, &mut prof)
        {
            KktEvalResult::Evaluated { cheb, .. } => cheb.center,
            other => panic!("unexpected canonical eval: {other:?}"),
        };
        assert!(c_exact[0] > -0.9 && c_exact[0] < 0.9);
        assert!(c_exact[1] > -0.9 && c_exact[1] < 0.9);

        let b_left = LeafBox {
            lb: vec![-1.0, -1.0].into_boxed_slice(),
            ub: vec![c_exact[0], 1.0].into_boxed_slice(),
            depth: 1,
        };
        let b_right = LeafBox {
            lb: vec![c_exact[0], -1.0].into_boxed_slice(),
            ub: vec![1.0, 1.0].into_boxed_slice(),
            depth: 1,
        };
        assert!(!b_left.contains_half_open(&c_exact));
        assert!(b_right.contains_half_open(&c_exact));
        let (acts_1d, cnt_1d) = run_explicit_leaf_partition(&raw, &[b_left, b_right], R_MIN, None);
        assert_eq!(acts_1d.len(), mono.n_regions);
        assert_eq!(cnt_1d, mono.n_regions);
        let set_1d: BTreeSet<Vec<u32>> = acts_1d.into_iter().collect();
        assert_eq!(set_1d.len(), mono.n_regions);

        let quads = vec![
            LeafBox {
                lb: vec![-1.0, -1.0].into_boxed_slice(),
                ub: vec![c_exact[0], c_exact[1]].into_boxed_slice(),
                depth: 2,
            },
            LeafBox {
                lb: vec![c_exact[0], -1.0].into_boxed_slice(),
                ub: vec![1.0, c_exact[1]].into_boxed_slice(),
                depth: 2,
            },
            LeafBox {
                lb: vec![-1.0, c_exact[1]].into_boxed_slice(),
                ub: vec![c_exact[0], 1.0].into_boxed_slice(),
                depth: 2,
            },
            LeafBox {
                lb: vec![c_exact[0], c_exact[1]].into_boxed_slice(),
                ub: vec![1.0, 1.0].into_boxed_slice(),
                depth: 2,
            },
        ];
        assert_eq!(
            quads
                .iter()
                .filter(|q| q.contains_half_open(&c_exact))
                .count(),
            1
        );
        let (acts_2d, cnt_2d) = run_explicit_leaf_partition(&raw, &quads, R_MIN, None);
        assert_eq!(acts_2d.len(), mono.n_regions);
        assert_eq!(cnt_2d, mono.n_regions);
        let set_2d: BTreeSet<Vec<u32>> = acts_2d.into_iter().collect();
        assert_eq!(set_2d.len(), mono.n_regions);
    }

    /// Domain-decomp Test 5 (symmetry parity): `Z_2` point-symmetric mpQP (`order == 2`) with cooperative 4T
    /// coarse-leaf decomposition and `CountOnlySink` parity.
    #[test]
    fn test_decomp_z2_origin_symmetric_and_plane_tie() {
        let raw = MpqpRaw {
            n: 3,
            m: 10,
            p: 3,
            k_th: 0,
            n_eq: 0,
            flags: 0,
            h: vec![1.0, 0.0, 0.0, 0.0, 2.3, 0.0, 0.0, 0.0, 4.7],
            f: vec![0.0; 3],
            f_th: vec![-1.0, 0.0, 0.0, 0.0, -2.3, 0.0, 0.0, 0.0, -4.7],
            a: vec![
                1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0,
                0.0, -1.0, 1.0, 2.0, 0.0, -1.0, -2.0, 0.0, 0.0, 1.0, -3.0, 0.0, -1.0, 3.0,
            ],
            b: vec![0.25, 0.25, 0.35, 0.35, 0.45, 0.45, 0.60, 0.60, 0.70, 0.70],
            b_th: vec![0.0; 10 * 3],
            thmin: vec![-1.0; 3],
            thmax: vec![1.0; 3],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: Vec::new(),
            meta_json: String::new(),
        };

        let prob = NormalizedProblem::from_raw(&raw).unwrap();
        let sym = SymmetryGroup::detect(&prob).expect("must detect Z_2 point symmetry");
        assert_eq!(sym.order(), 2);
        assert_eq!(find_z2_axis_flip_dim(&sym), Some(0));

        let mono = solve_with_settings(&raw, &SolveSettings::with_min_radius(R_MIN));
        assert_eq!(mono.status, SolveStatus::Solved);
        assert!(mono.n_regions >= 27);

        for (budget, threads) in [(2usize, 1usize), (5, 1), (5, 4), (12, 4)] {
            let mut s = SolveSettings::with_min_radius(R_MIN);
            s.threads = threads;
            s.decomp_budget = budget;
            let dec = solve_with_settings(&raw, &s);
            let mut cs = CountOnlySink::new();
            let (st_c, _, _) = solve_with_sink(&raw, &s, &mut cs);
            assert_eq!(st_c, SolveStatus::Solved);
            assert_exact_parity_and_verify(
                &format!("z2_b{budget}_t{threads}"),
                &raw,
                &mono,
                &dec,
                cs.n_regions,
            );
        }
    }

    /// Memory-budget invariant: non-`CountOnlySink` under `--decomp-budget` strictly enforces
    /// `--max-mem`, and `warm == None` cold eviction preserves exact parity.
    #[test]
    fn test_warm_pool_and_cold_eviction_equivalence() {
        let raw = MpqpRaw {
            n: 3,
            m: 8,
            p: 3,
            k_th: 0,
            n_eq: 0,
            flags: 0,
            h: vec![2.0, 0.4, -0.2, 0.4, 1.8, 0.3, -0.2, 0.3, 2.5],
            f: vec![0.1, -0.2, 0.05],
            f_th: vec![-1.0, 0.2, 0.0, 0.1, -1.0, 0.3, 0.0, -0.2, -1.0],
            a: vec![
                1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0,
                0.0, -1.0, 1.0, 1.0, 1.0, -1.0, 0.5, -1.0,
            ],
            b: vec![0.4, 0.45, 0.35, 0.5, 0.38, 0.42, 0.65, 0.60],
            b_th: vec![0.0; 8 * 3],
            thmin: vec![-1.0; 3],
            thmax: vec![1.0; 3],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: Vec::new(),
            meta_json: String::new(),
        };

        let ref_sol = solve_with_settings(&raw, &SolveSettings::with_min_radius(R_MIN));
        assert_eq!(ref_sol.status, SolveStatus::Solved);

        let mut tight = SolveSettings::with_min_radius(R_MIN);
        tight.limits.max_memory_bytes = Some(200 * 1024);
        let mut cs_tight = CountOnlySink::new();
        let (st_tight, _, diag_tight) = solve_with_sink(&raw, &tight, &mut cs_tight);
        assert_eq!(st_tight, SolveStatus::Solved);
        assert_eq!(cs_tight.n_regions, ref_sol.n_regions);
        assert!(diag_tight.max_kkt_residual <= 1e-9);
        assert_eq!(diag_tight.inward_probes, 0);

        let mut tight_full = SolveSettings::with_min_radius(R_MIN);
        tight_full.limits.max_memory_bytes = Some(220 * 1024);
        let sol_tight = solve_with_settings(&raw, &tight_full);
        assert_eq!(sol_tight.status, SolveStatus::Solved);
        assert_exact_parity_and_verify(
            "part_a_cold_warm_none",
            &raw,
            &ref_sol,
            &sol_tight,
            cs_tight.n_regions,
        );

        // Non-CountOnlySink with `--decomp-budget` and ultra-tight `--max-mem` MUST
        // stop cleanly with `MemoryLimitReached` (never silently piercing `--max-mem`).
        for threads in [1usize, 4usize] {
            let mut oom_s = SolveSettings::with_min_radius(R_MIN);
            oom_s.threads = threads;
            oom_s.decomp_budget = 25;
            oom_s.limits.max_memory_bytes = Some(8 * 1024);
            let oom_sol = solve_with_settings(&raw, &oom_s);
            assert_eq!(
                oom_sol.status,
                SolveStatus::MemoryLimitReached,
                "threads={threads}: FullExplicitSink under 8 KiB cap must return MemoryLimitReached"
            );
        }

        // Cooperative 4T coarse-leaf parity (depth=0 auto under 64 MiB + forced split).
        for (budget, max_mem) in [(0usize, Some(64 * 1024 * 1024)), (10, None), (25, None)] {
            let mut s = SolveSettings::with_min_radius(R_MIN);
            s.threads = 4;
            s.decomp_budget = budget;
            s.limits.max_memory_bytes = max_mem;
            let mut cs = CountOnlySink::new();
            let (st_c, _, diag_c) = solve_with_sink(&raw, &s, &mut cs);
            assert_eq!(st_c, SolveStatus::Solved);
            assert_eq!(cs.n_regions, ref_sol.n_regions);
            assert!(diag_c.max_kkt_residual <= 1e-9);
            assert_eq!(diag_c.inward_probes, 0);
            if budget > 0 {
                let dec = solve_with_settings(&raw, &s);
                assert_exact_parity_and_verify(
                    &format!("coop4t_b{budget}"),
                    &raw,
                    &ref_sol,
                    &dec,
                    cs.n_regions,
                );
            }
        }
    }

    /// Domain-decomp Test 7 (oblique thin strip): 2D oblique thin strip `0 <= theta_0 - theta_1 <= 1e-14`
    /// encoded strictly in `A z - B_th theta <= b` (`k_th_norm == 0`) crossing sub-box `[0, 1]^2`
    /// (axial projection width `1.0 >> 2 * r_cut`, normal width `1e-14 / sqrt(2) << r_cut`) MUST
    /// NOT trigger a false-positive `NumericalError`, while a full-dimensional oblique band under
    /// forced splitting maintains exact zero-missed-region parity.
    #[test]
    fn test_oblique_thin_strip_no_false_numerical_error_and_forced_split_parity() {
        let make_oblique_band = |band_w: f64, with_extra_cuts: bool| -> MpqpRaw {
            // 3-row positive cone combinations (no opposite rows, zero presolve elimination):
            //   z0 <= theta_0, z1 <= -theta_1, -z0 - z1 <= 0   <=>  theta_0 - theta_1 >= 0
            //   z2 <= -theta_0 + band_w, z3 <= theta_1, -z2 - z3 <= 0  <=>  theta_0 - theta_1 <= band_w
            let mut a = vec![
                1.0, 0.0, 0.0, 0.0, // z0 <= theta_0
                0.0, 1.0, 0.0, 0.0, // z1 <= -theta_1
                -1.0, -1.0, 0.0, 0.0, // -z0 - z1 <= 0
                0.0, 0.0, 1.0, 0.0, // z2 <= -theta_0 + band_w
                0.0, 0.0, 0.0, 1.0, // z3 <= theta_1
                0.0, 0.0, -1.0, -1.0, // -z2 - z3 <= 0
            ];
            let mut b = vec![0.0, 0.0, 0.0, band_w, 0.0, 0.0];
            let mut b_th = vec![
                1.0, 0.0, // theta_0
                0.0, -1.0, // -theta_1
                0.0, 0.0, // 0
                -1.0, 0.0, // -theta_0
                0.0, 1.0, // theta_1
                0.0, 0.0, // 0
            ];
            let mut m = 6usize;
            if with_extra_cuts {
                let extra_a: [[f64; 4]; 4] = [
                    [1.0, 0.0, 0.0, 0.0],
                    [-1.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, -1.0, 0.0],
                ];
                let extra_b = [0.25, 0.25, 0.2, 0.2];
                for k in 0..4 {
                    a.extend_from_slice(&extra_a[k]);
                    b.push(extra_b[k]);
                    b_th.extend_from_slice(&[0.0, 0.0]);
                    m += 1;
                }
            }
            MpqpRaw {
                n: 4,
                m,
                p: 2,
                k_th: 0,
                n_eq: 0,
                flags: 0,
                h: vec![
                    2.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 2.0,
                ],
                f: vec![0.0; 4],
                f_th: vec![-1.0, 0.2, 0.3, -1.0, -0.5, 0.4, 0.2, -0.6],
                a,
                b,
                b_th,
                thmin: vec![-1.0, -1.0],
                thmax: vec![1.0, 1.0],
                ath: Vec::new(),
                bth: Vec::new(),
                eq: Vec::new(),
                meta_json: String::new(),
            }
        };

        // Part 1: Pure oblique thin strip `0 <= theta_0 - theta_1 <= 1e-14` across sub-box `[0, 1]^2`.
        let thin_raw = make_oblique_band(1e-14, false);
        let thin_prob = NormalizedProblem::from_raw(&thin_raw).unwrap();
        assert_eq!(
            thin_prob.k_th_norm, 0,
            "oblique strip must remain in A z - B_th theta <= b, not K_norm"
        );

        let sub_box = LeafBox {
            lb: vec![0.0, 0.0].into_boxed_slice(),
            ub: vec![1.0, 1.0].into_boxed_slice(),
            depth: 2,
        };
        let mut leaf_prob = thin_prob.clone();
        let (_lb_pad, _ub_pad) = sub_box.apply_to_prob(&thin_prob, &mut leaf_prob, R_MIN);

        // Projection probe MUST certify thinness along the oblique normal `(1, -1)/sqrt(2)`.
        assert!(
            probe_leaf_feasible_projection(&leaf_prob, R_MIN, 1e12, None)
                .expect("probe must not error")
                .is_none(),
            "oblique thin strip on [0,1]^2 must be certified thin (Ok(None))"
        );

        // Direct `execute_leaf` on sub-box `[0, 1]^2` MUST commit 0 regions cleanly (no NumericalError).
        let online_cell = OnceLock::new();
        let online_ref = OnlineRef::Lazy {
            prob: &thin_prob,
            cell: &online_cell,
        };
        let mut orig_to_ineq = vec![usize::MAX; thin_prob.raw.m];
        for (ii, &orig_r) in thin_prob.ineq_orig_indices.iter().enumerate() {
            orig_to_ineq[orig_r] = ii;
        }
        let template_kkt = KktWorkspace::new(&thin_prob);
        let mut ws = LeafWorkerState::new(&thin_prob, &template_kkt, None, None);
        let stop_flag = AtomicBool::new(false);
        let degen_seen = HashSet::new();
        let task = LeafTask {
            leaf_box: sub_box,
            seed_key: None,
            allow_split: true,
            budget: 8,
        };
        match execute_leaf(
            &thin_prob,
            online_ref,
            None,
            None,
            None,
            &orig_to_ineq,
            None,
            R_MIN,
            true,
            false,
            false,
            false,
            None,
            None,
            None,
            None,
            0,
            0,
            None,
            &stop_flag,
            &degen_seen,
            usize::MAX,
            task,
            &mut ws,
        ) {
            Ok(LeafOutcome::Committed { commit, .. }) => {
                assert_eq!(commit.count.n_regions, 0);
                assert!(commit.regions.is_empty());
            }
            Ok(LeafOutcome::Split { .. }) => panic!("oblique thin leaf must not split"),
            Err((st, _, _)) => panic!("false-positive abort on oblique thin strip: {st:?}"),
        }

        // Full solve on `[-1, 1]^2` under monolithic and forced-decomp modes MUST return Solved(0).
        for (budget, threads) in [(0usize, 1usize), (1, 1), (4, 4)] {
            let mut s = SolveSettings::with_min_radius(R_MIN);
            s.decomp_budget = budget;
            s.threads = threads;
            let sol = solve_with_settings(&thin_raw, &s);
            assert_eq!(
                sol.status,
                SolveStatus::Solved,
                "budget={budget} threads={threads}: oblique thin strip must not fail"
            );
            assert_eq!(sol.n_regions, 0);
        }

        // Part 2: Full-dimensional oblique band `0 <= theta_0 - theta_1 <= 0.45` under forced
        // splitting MUST preserve exact zero-missed-region parity against monolithic solve.
        let wide_raw = make_oblique_band(0.45, true);
        let wide_prob = NormalizedProblem::from_raw(&wide_raw).unwrap();
        let wide_w = probe_leaf_feasible_projection(&wide_prob, R_MIN, 1e12, None)
            .expect("wide probe must not error")
            .expect("full-dimensional oblique band must NOT be dropped");
        assert!(wide_w.len() >= 3);

        let mono = solve_with_settings(&wide_raw, &SolveSettings::with_min_radius(R_MIN));
        assert_eq!(mono.status, SolveStatus::Solved);
        assert!(
            mono.n_regions >= 6,
            "expected multi-region oblique band, got {}",
            mono.n_regions
        );
        for (budget, threads) in [(2usize, 1usize), (4, 1), (2, 4), (4, 4)] {
            let mut s = SolveSettings::with_min_radius(R_MIN);
            s.decomp_budget = budget;
            s.threads = threads;
            let dec = solve_with_settings(&wide_raw, &s);
            let mut cs = CountOnlySink::new();
            let (st_c, _, _) = solve_with_sink(&wide_raw, &s, &mut cs);
            assert_eq!(st_c, SolveStatus::Solved);
            assert_exact_parity_and_verify(
                &format!("oblique_band_b{budget}_t{threads}"),
                &wide_raw,
                &mono,
                &dec,
                cs.n_regions,
            );
        }
    }

    /// Warm frontier memory-budget & coarse-leaf decoupling unit verification:
    /// - Decoupled Tier-1 heavy cache drop vs Tier-2 `WarmPayload` preservation under `--max-mem >= 512 MiB`
    ///   and strict preservation of tight `--max-mem < 512 MiB` enforcement.
    /// - `compute_auto_decomp_budget` returns `usize::MAX` in auto `--max-mem` mode while preserving
    ///   explicit `--decomp-budget > 0`.
    /// - `compute_leaf_mem_cap` returns `80% / 75% / 55%` across sharded-count vs unsharded/full modes.
    /// - Evict-before-split preserves exact parity under memory-driven splits (1T and 4T).
    #[test]
    fn test_warm_budget_leaf_cap_auto_budget_and_evict_before_split() {
        let gib = 1024usize * 1024 * 1024;
        let mib = 1024usize * 1024;

        // 1) compute_leaf_mem_cap: 80% (MT count m<=256), 75% (MT count m>256), 55% (1T or non-count).
        assert_eq!(compute_leaf_mem_cap(100 * gib, true, 32, 128), 80 * gib);
        assert_eq!(compute_leaf_mem_cap(100 * gib, true, 2, 256), 80 * gib);
        assert_eq!(compute_leaf_mem_cap(100 * gib, true, 32, 257), 75 * gib);
        assert_eq!(compute_leaf_mem_cap(100 * gib, true, 1, 128), 55 * gib);
        assert_eq!(compute_leaf_mem_cap(100 * gib, false, 32, 128), 55 * gib);
        assert_eq!(compute_leaf_mem_cap(100 * gib, false, 32, 400), 55 * gib);

        // 2) compute_auto_decomp_budget: purely memory-driven (usize::MAX) under auto --max-mem.
        assert_eq!(compute_auto_decomp_budget(128, Some(96 * gib)), usize::MAX);
        assert_eq!(compute_auto_decomp_budget(400, Some(64 * mib)), usize::MAX);
        assert!(compute_auto_decomp_budget(128, None) < usize::MAX);

        // 3) Decoupled Tier-1 vs Tier-2 warm frontier budget under 96 GiB vs 64 MiB.
        let lim_96g = 96 * gib;
        let cap_96g = compute_leaf_mem_cap(lim_96g, true, 32, 200); // 76.8 GiB
        let warm_hard_96g = compute_warm_global_hard(32, cap_96g);
        assert_eq!(warm_hard_96g, cap_96g / 4);
        assert!(warm_hard_96g > 18 * gib);

        // Past 64 MiB/worker (say 128 MiB/worker, 4 GiB global) under 96 GiB:
        // Tier-1 heavy caches + hints drop, while WarmPayload (hit_hard == false) stays intact.
        let b_mid = compute_mt_enqueue_budget(
            false,
            128 * mib,
            2_000,
            WORKER_FRONTIER_CACHE_CAP_BYTES,
            4 * gib,
            0,
            2 * gib,
            warm_hard_96g,
            false,
            true,
            Some(lim_96g),
            None,
        );
        assert!(
            !b_mid.hit_hard,
            "96 GiB must keep WarmPayload past 64 MiB/worker"
        );
        assert!(!b_mid.can_inline_sys);
        assert!(!b_mid.can_inline_dual);
        assert!(
            !b_mid.can_inline_hint,
            "first_hint must drop past 64 MiB/worker"
        );

        // Under real memory pressure (>= 65% cap_basis) OR global >= warm_global_hard -> hit_hard = true.
        assert!(is_high_mem_pressure((cap_96g * 66) / 100, cap_96g));
        assert!(!is_high_mem_pressure((cap_96g * 64) / 100, cap_96g));
        let b_press = compute_mt_enqueue_budget(
            true,
            10 * mib,
            100,
            WORKER_FRONTIER_CACHE_CAP_BYTES,
            512 * mib,
            0,
            2 * gib,
            warm_hard_96g,
            true,
            true,
            Some(lim_96g),
            None,
        );
        assert!(
            b_press.hit_hard,
            "real >= 65% memory pressure must strip WarmPayload"
        );
        let b_glob = compute_mt_enqueue_budget(
            true,
            128 * mib,
            2_000,
            WORKER_FRONTIER_CACHE_CAP_BYTES,
            warm_hard_96g,
            0,
            2 * gib,
            warm_hard_96g,
            false,
            true,
            Some(lim_96g),
            None,
        );
        assert!(
            b_glob.hit_hard,
            "global >= warm_global_hard must strip WarmPayload"
        );

        // Tight --max-mem 64 MiB (< 512 MiB) preserves strict hit_hard at worker_hard.
        let lim_64m = 64 * mib;
        let b_tight = compute_mt_enqueue_budget(
            false,
            WORKER_FRONTIER_CACHE_CAP_BYTES,
            1_000,
            WORKER_FRONTIER_CACHE_CAP_BYTES,
            WORKER_FRONTIER_CACHE_CAP_BYTES,
            0,
            16 * mib,
            compute_warm_global_hard(4, 35 * mib),
            false,
            false,
            Some(lim_64m),
            None,
        );
        assert!(
            b_tight.hit_hard,
            "tight < 512 MiB cap must enforce strict hit_hard"
        );

        // 4) Evict-before-split & auto vs explicit budget exact parity on a multi-region mpQP (1T & 4T).
        let raw = MpqpRaw {
            n: 3,
            m: 10,
            p: 3,
            k_th: 0,
            n_eq: 0,
            flags: 0,
            h: vec![2.0, 0.3, -0.1, 0.3, 1.7, 0.2, -0.1, 0.2, 2.3],
            f: vec![0.05, -0.1, 0.08],
            f_th: vec![-1.0, 0.2, 0.0, 0.1, -1.0, 0.25, -0.1, -0.15, -1.0],
            a: vec![
                1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0,
                0.0, -1.0, 1.0, 1.0, 0.5, -1.0, 0.5, -1.0, 0.5, -1.0, 1.0, -0.5, -1.0, -0.5,
            ],
            b: vec![0.35, 0.40, 0.32, 0.44, 0.36, 0.42, 0.55, 0.52, 0.58, 0.50],
            b_th: vec![0.0; 10 * 3],
            thmin: vec![-1.0; 3],
            thmax: vec![1.0; 3],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: Vec::new(),
            meta_json: String::new(),
        };
        let mono = solve_with_settings(&raw, &SolveSettings::with_min_radius(R_MIN));
        assert_eq!(mono.status, SolveStatus::Solved);
        assert!(mono.n_regions >= 20);

        // Tight auto --max-mem forces evict-before-split + memory-driven split with exact parity.
        for (threads, mem_cap) in [(1usize, 512 * 1024usize), (4, 2 * mib), (4, 64 * mib)] {
            let mut s = SolveSettings::with_min_radius(R_MIN);
            s.threads = threads;
            s.decomp_budget = 0; // auto memory-driven
            s.limits.max_memory_bytes = Some(mem_cap);
            let mut cs = CountOnlySink::new();
            let (st_c, _, diag_c) = solve_with_sink(&raw, &s, &mut cs);
            assert_eq!(st_c, SolveStatus::Solved, "t={threads} cap={mem_cap}");
            assert_eq!(cs.n_regions, mono.n_regions, "t={threads} cap={mem_cap}");
            assert_eq!(diag_c.inward_probes, 0);
            assert!(diag_c.max_kkt_residual <= 1e-9);
        }
    }

    #[test]
    fn probe_leaf_projection_escalates_z_box_on_oblique_large_solution_and_extreme_ratio() {
        // 1. Oblique dyadic wedge `z_0 - z_1 <= 0`, `-z_0 + (1 - 2^-16) z_1 <= -2^28` =>
        //    `z_0, z_1 >= 2^44 (~1.76e13)` while row-wise `|b_i|/||a_i|| ~ 2.68e8` (`hint_box ~ 2.68e11 < 1e12`).
        //    Starting at `z_box = 1e12` must detect `box_active`, escalate past 1e12, and retain the leaf.
        let eps_wedge = f64::from_bits(((1023 - 16) as u64) << 52);
        let rhs_wedge = -f64::from_bits(((1023 + 28) as u64) << 52);
        let h_diag = f64::from_bits(((1023 - 42) as u64) << 52);
        let raw_oblique = MpqpRaw {
            n: 2,
            m: 2,
            p: 1,
            k_th: 0,
            n_eq: 0,
            flags: 0,
            h: vec![h_diag, 0.0, 0.0, h_diag],
            f: vec![0.0, 0.0],
            f_th: vec![-1.0, 0.0],
            a: vec![1.0, -1.0, -1.0, 1.0 - eps_wedge],
            b: vec![0.0, rhs_wedge],
            b_th: vec![0.0, 0.0],
            thmin: vec![-1.0],
            thmax: vec![1.0],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: Vec::new(),
            meta_json: String::new(),
        };
        let prob_oblique = NormalizedProblem::from_raw(&raw_oblique).expect("normalize oblique");
        let witnesses = probe_leaf_feasible_projection(&prob_oblique, R_MIN, 1e12, None)
            .expect("probe must not error")
            .expect("oblique ||z||~1e13 feasible leaf must not be discarded");
        assert!(!witnesses.is_empty());

        // 2. Extreme RHS/coefficient ratio `1e-200 * z <= 1e150` must not overflow or drop leaf.
        let raw_ratio = MpqpRaw {
            n: 1,
            m: 3,
            p: 1,
            k_th: 0,
            n_eq: 0,
            flags: 0,
            h: vec![2.0],
            f: vec![0.0],
            f_th: vec![-2.0],
            a: vec![1e-200, 1.0, -1.0],
            b: vec![1e150, 0.5, 0.5],
            b_th: vec![0.0, 0.0, 0.0],
            thmin: vec![-1.0],
            thmax: vec![1.0],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: Vec::new(),
            meta_json: String::new(),
        };
        let prob_ratio = NormalizedProblem::from_raw(&raw_ratio).expect("normalize ratio");
        let w_ratio = probe_leaf_feasible_projection(&prob_ratio, R_MIN, 1e12, None)
            .expect("ratio probe must not error")
            .expect("extreme ratio feasible leaf must not be discarded");
        assert!(!w_ratio.is_empty());
    }

    #[test]
    fn test_high_order_sym_depth0_and_z2_split_fallback_parity_1t_and_4t() {
        // Hyperoctahedral B_3-symmetric 3D mpQP (order 48) with Z_2 axis-flip involution:
        // tests BOTH depth=0 full-|G| execution AND forced decomp-budget fallback to Z_2
        // across 1T/4T, asserting FullExplicitSink == CountOnlySink == mono + empqp-verify PASS.
        let raw = MpqpRaw {
            n: 3,
            m: 10,
            p: 3,
            k_th: 0,
            n_eq: 0,
            flags: 0,
            h: vec![2.0, 0.3, 0.3, 0.3, 2.0, 0.3, 0.3, 0.3, 2.0],
            f: vec![0.0; 3],
            f_th: vec![-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0],
            a: vec![
                1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0,
                0.0, -1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0, -1.0, 1.0,
            ],
            b: vec![0.35, 0.35, 0.35, 0.35, 0.35, 0.35, 0.65, 0.65, 0.65, 0.65],
            b_th: vec![0.0; 10 * 3],
            thmin: vec![-1.0; 3],
            thmax: vec![1.0; 3],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: Vec::new(),
            meta_json: String::new(),
        };
        let prob = NormalizedProblem::from_raw(&raw).expect("normalize octahedral symmetric mpQP");
        let sym = SymmetryGroup::detect(&prob).expect("must detect higher-order symmetry");
        assert!(sym.order() >= 4, "expected |G| >= 4, got {}", sym.order());
        assert!(find_z2_axis_flip_dim(&sym).is_some());

        let mono = solve_with_settings(&raw, &SolveSettings::with_min_radius(R_MIN));
        assert_eq!(mono.status, SolveStatus::Solved);
        assert!(mono.n_regions >= 27);

        for (budget, threads) in [(1000usize, 1usize), (3, 1), (1000, 4), (3, 4)] {
            let mut s = SolveSettings::with_min_radius(R_MIN);
            s.threads = threads;
            s.decomp_budget = budget;
            let dec = solve_with_settings(&raw, &s);
            let mut cs = CountOnlySink::new();
            let (st_c, _, _) = solve_with_sink(&raw, &s, &mut cs);
            assert_eq!(st_c, SolveStatus::Solved);
            assert_exact_parity_and_verify(
                &format!("high_sym_b{budget}_t{threads}"),
                &raw,
                &mono,
                &dec,
                cs.n_regions,
            );
        }
    }

    #[test]
    fn test_isotropic_anti_slab_split_avoids_seed_ball_sliver() {
        // Anisotropic box with axis 0 already narrow (`w=0.25 < 0.20*2.0`) and axis 1 wide (`w=2.0`):
        // anti-slab guard must skip narrow axis 0 even with 100x higher energy, splitting wide axis 1
        // cleanly at its 10/90-clamped sample median while keeping axis 0 intact.
        let bx = LeafBox {
            lb: vec![0.0, -1.0].into_boxed_slice(),
            ub: vec![0.25, 1.0].into_boxed_slice(),
            depth: 2,
        };
        let samples: Vec<CenterSample> = (0..32)
            .map(|i| CenterSample {
                center: CenterVec::from_slice(&[0.125, -0.5 + (i as f64) * (1.0 / 31.0)]),
                key: ActiveSetKey::U64(i as u64),
            })
            .collect();
        let mut children = split_box_median(&bx, samples, &[100.0, 1.0], R_MIN, 1000, 1);
        assert_eq!(children.len(), 2);
        children.sort_by(|a, b| a.leaf_box.lb[1].total_cmp(&b.leaf_box.lb[1]));
        assert!((children[0].leaf_box.ub[0] - 0.25).abs() < 1e-12);
        assert!((children[1].leaf_box.ub[0] - 0.25).abs() < 1e-12);
        assert!((children[0].leaf_box.lb[1] - (-1.0)).abs() < 1e-12);
        assert!(children[0].leaf_box.ub[1] > -0.1 && children[0].leaf_box.ub[1] < 0.1);
        assert!((children[1].leaf_box.lb[1] - children[0].leaf_box.ub[1]).abs() < 1e-12);
        assert!((children[1].leaf_box.ub[1] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn test_zero_median_depth1_leaf_reuse_never_leaks_rescue_or_cover_caches() {
        // Regression: symmetric 2D mpQP split at depth 1 across `theta_0 = 0`
        // produces left (`a_th_norm=[+1,0], b=[+eps]`) and right (`a_th_norm=[-1,0], b=[+eps]`)
        // leaves with identical `b_th_norm` and `theta_center/scale`. Verify `instance_id` and
        // `reset_for_new_leaf` isolate `outer_cuts`, `probe_regions`, and `cover_cache`, and that
        // full domain-decomp matches direct solve with zero uncovered gaps via `empqp-verify`.
        let raw = MpqpRaw {
            n: 2,
            m: 4,
            p: 2,
            k_th: 0,
            n_eq: 0,
            flags: 1,
            h: vec![1.0, 0.0, 0.0, 1.0],
            f: vec![0.0, 0.0],
            f_th: vec![-1.0, 0.0, 0.0, -1.0],
            a: vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
            b: vec![0.3, 0.3, 0.3, 0.3],
            b_th: vec![0.0; 8],
            thmin: vec![-1.0, -1.0],
            thmax: vec![1.0, 1.0],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: Vec::new(),
            meta_json: String::new(),
        };
        let base_prob = NormalizedProblem::from_raw(&raw).unwrap();
        let mut left_prob = base_prob.clone();
        let mut right_prob = base_prob.clone();
        let left_box = LeafBox {
            lb: vec![-1.0, -1.0].into_boxed_slice(),
            ub: vec![0.0, 1.0].into_boxed_slice(),
            depth: 1,
        };
        let right_box = LeafBox {
            lb: vec![0.0, -1.0].into_boxed_slice(),
            ub: vec![1.0, 1.0].into_boxed_slice(),
            depth: 1,
        };
        left_box.apply_to_prob(&base_prob, &mut left_prob, R_MIN);
        right_box.apply_to_prob(&base_prob, &mut right_prob, R_MIN);
        assert_ne!(
            left_prob.instance_id, right_prob.instance_id,
            "opposite-sign zero-median leaves MUST have distinct instance_id"
        );

        // Even WITHOUT calling `reset_for_new_leaf`, reusing the same `KktWorkspace` across
        // `left_prob` -> `right_prob` must NEVER hit stale `cover_cache` or `outer_cuts`.
        let mut ws = KktWorkspace::new(&base_prob);
        let key = ActiveSetKey::U64(1);
        let sys_left = crate::kkt_cover::rebuild_kkt_for_cover(&left_prob, &key, &mut ws).unwrap();
        ws.stash_cover_sys(&left_prob, sys_left);
        ws.rescue.push_outer_cut(&left_prob, &[1.0, 0.0], 0.0, 0.0);
        assert!(ws.peek_cover_sys(&left_prob, &key).is_some());
        assert_eq!(ws.rescue.outer_cuts.len(), 1);
        assert!(
            ws.peek_cover_sys(&right_prob, &key).is_none(),
            "right leaf must NEVER hit left leaf cover_cache"
        );
        ws.rescue.sync_outer_cuts(&right_prob);
        assert!(
            ws.rescue.outer_cuts.is_empty(),
            "right leaf must invalidate left leaf outer_cuts"
        );

        // End-to-end forced split (budget=2) across zero median: exact parity + 5-stage verify.
        let mono = solve_with_settings(&raw, &SolveSettings::with_min_radius(R_MIN));
        assert_eq!(mono.status, SolveStatus::Solved);
        assert_eq!(mono.n_regions, 9);
        let mut s = SolveSettings::with_min_radius(R_MIN);
        s.decomp_budget = 2;
        s.threads = 1;
        let dec = solve_with_settings(&raw, &s);
        let mut cs = CountOnlySink::new();
        let (st_c, _, _) = solve_with_sink(&raw, &s, &mut cs);
        assert_eq!(st_c, SolveStatus::Solved);
        assert_exact_parity_and_verify("zero_median_depth1", &raw, &mono, &dec, cs.n_regions);
    }
}
