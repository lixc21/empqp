//! Unified explicit point-location index for `empqp`.
//!
//! # Architecture Overview
//! `empqp_online::index` consolidates all pure-deterministic explicit search primitives into one
//! organic, zero-external-dependency module tree directly consumed by:
//! - [`crate::evaluator::ExplicitEvaluator`] (high-level exact evaluator with fallback & EFT106),
//! - [`crate::hybrid::HybridEvaluator`] (Top-K explicit + online active-set hybrid),
//! - `empqp-codegen-c` (freestanding zero-heap C99 `TondelOhdd` / `KdopBvh` codegen), and
//! - `empqp-cuda` (GPU Pareto-Slim / heterogeneous multi-stream acceleration).
//!
//! ## Submodules
//! - [`preprocess`]: 106-bit EFT affine centering, exact LP-AABBs, canonical facet dedup,
//!   equality-eliminated Schur KKT core, offline saddle law audit/polish, and Farkas isolation.
//! - [`kdop_bvh`]: Antipodal spherical `k-means++` `k-DOP` bounds + `1.00x` zero-duplication
//!   8-way SAH BVH (`I16` and parent-relative `U8Cw`).
//! - [`tondel_ohdd`]: Next-gen zero-backtracking Tøndel BST / OHDD (`SAH_BAL` / `SAH_BETA`,
//!   Zobrist DAG, `12 B` [`DictNode12`] global plane dictionary, `vEB/B4` layout, `eps_frag`).
//! - [`leaf_store`]: Two-tier [`ParetoHotAtlas`] (L3-Hot `f32` + Warm-Hot `i16+f32` + `Rank-1`),
//!   [`ColdHrepI8`] (`8 B/facet` sound screener), and [`Rank1LawForest`].
//! - [`supernode`]: `128 B` `vEB/B4` 8-way oblique [`SuperNode8I16`] / `f32` Tier-1 router with
//!   0-byte closest-split neighbor flips and `12-way AMAC` batch evaluation.
//! - `simd_index`: Strictly isolated `unsafe` runtime-dispatched SIMD kernels (`AVX2`, `NEON`,
//!   `Scalar` via `EMPQP_FORCE_SCALAR=1`, zero PE/ELF `fma` imports). Every other submodule enforces
//!   `#![deny(unsafe_code)]`.

#![deny(unsafe_code)]

pub mod kdop_bvh;
pub mod leaf_store;
pub mod preprocess;
pub mod supernode;
pub mod tondel_ohdd;
pub mod wcet_cert;

#[allow(unsafe_code)]
pub(crate) mod simd_index;

pub use wcet_cert::CertifiedStaticWcet;

use empqp_core::cpu::{fmadd, CpuTier};
use empqp_core::types::{ExplicitSolution, MpqpRaw};

use crate::evaluator::{resolve_parallel_batch_plan, run_scoped_batch, EvalPrecision};
use crate::evaluator_simd;
use crate::index::kdop_bvh::{
    BvhLeafFilter, BvhQuant, KdopBounds, KdopBvh, KdopBvhConfig, KdopDirectionSelector,
};
use crate::index::leaf_store::{
    cold_i8_err_a, ColdHrepI8, ExactColdHrepF64, HotLawMode, ParetoHotAtlas, Rank1LawForest,
    EXACT_IMMED_EPS,
};
use crate::index::preprocess::{
    CanonicalPartition, CenteredHalfspaces, CompactActiveSets, PreprocessedPartition, RawLawAudit,
    SchurQpCore,
};
use crate::index::supernode::{
    generate_offline_probes_qhat, SuperLayout, SuperQuant, SuperTree, SuperTreeConfig,
};
use crate::index::tondel_ohdd::{
    OhddLayoutOrder, OhddPlanePrecision, OhddSplitObjective, TondelOhdd, TondelOhddConfig,
};

/// Maximum borderline (`sc == 2`) hot-extra slots captured per Tier-1 SuperTree leaf when
/// `ExactColdHrepF64` is enabled (shared between `mod.rs`, `simd_index.rs`, and `wcet_cert.rs`).
pub(crate) const TIER1_HOT_BDY_CAP: usize = 16;

/// Per-query lazily-initialized KKT verification state shared across Tier-1 -> Tier-2
/// transitions: resets `ws.kkt_cache` at most once per query, skips `compute_ru` whenever
/// `!qp.well_conditioned_ru && k > 0`, and carries forward the best `(best_kkt, best_reg)`
/// fallback candidate across tiers.
#[derive(Copy, Clone, Debug)]
pub(crate) struct QueryVerifyState {
    pub kkt_cache_ready: bool,
    pub ru_ready: bool,
    pub viol_loose: [u64; 2],
    pub viol_strict: [u64; 2],
    pub best_kkt: f64,
    pub best_reg: u32,
}

impl QueryVerifyState {
    #[inline]
    pub const fn new() -> Self {
        Self {
            kkt_cache_ready: false,
            ru_ready: false,
            viol_loose: [u64::MAX; 2],
            viol_strict: [0u64; 2],
            best_kkt: f64::INFINITY,
            best_reg: u32::MAX,
        }
    }
}

/// Reusable O(1)-reset generation-stamped open-addressed `u32` set (512 slots, 75% fail-open)
/// used for Tier-1 deduplication and cross-tier rejection skipping (`MaxSpeed`).
///
/// Stored on [`IndexWorkspace`] with mode-gated allocation: empty (`0 B` heap, `0` touched) under
/// `ParetoSlim` / `UltraSlim`, and pre-allocated once by [`ExactSearchIndex::make_workspace`]
/// under `MaxSpeed` so queries incur zero heap allocation, zero stack probe, and zero `memset`.
///
/// Soundness: silently fails open once load reaches 75% (never drops a valid region) and never
/// stores unverified deferred candidates or `ColdHrepI8`-skipped regions.
#[derive(Clone, Debug, Default)]
pub(crate) struct T1RejectedSet {
    slots: Vec<(u32, u32)>,
    epoch: u32,
    used: usize,
}

impl T1RejectedSet {
    #[cfg(test)]
    #[inline]
    pub(crate) fn is_allocated(&self) -> bool {
        !self.slots.is_empty()
    }

    #[inline]
    pub fn ensure_allocated(&mut self) {
        if self.slots.len() != 512 {
            self.slots.clear();
            self.slots.resize(512, (0, 0));
            self.epoch = 1;
            self.used = 0;
        }
    }

    #[inline]
    pub fn reset(&mut self) {
        self.used = 0;
        if self.slots.len() != 512 {
            self.slots.clear();
            self.slots.resize(512, (0, 0));
            self.epoch = 1;
            return;
        }
        let next = self.epoch.wrapping_add(1);
        if next == 0 {
            self.slots.fill((0, 0));
            self.epoch = 1;
        } else {
            self.epoch = next;
        }
    }

    /// Insert `cid`; returns `true` iff `cid` was not already present (failing open at 75% load).
    #[inline(always)]
    pub fn insert_new(&mut self, cid: u32) -> bool {
        if self.used >= 384 || cid == u32::MAX {
            return true;
        }
        let Ok(slots): Result<&mut [(u32, u32); 512], _> = self.slots.as_mut_slice().try_into()
        else {
            return true;
        };
        let ep = self.epoch;
        let mut h = ((cid.wrapping_mul(0x9E37_79B1u32)) >> 23) as usize;
        for _ in 0..512 {
            let slot = slots[h];
            if slot.0 != ep {
                slots[h] = (ep, cid);
                self.used += 1;
                return true;
            }
            if slot.1 == cid {
                return false;
            }
            h = (h + 1) & 511;
        }
        true
    }

    #[inline(always)]
    pub fn insert(&mut self, cid: u32) {
        let _ = self.insert_new(cid);
    }

    #[inline(always)]
    pub fn contains(&self, cid: u32) -> bool {
        if self.used == 0 || cid == u32::MAX {
            return false;
        }
        let Ok(slots): Result<&[(u32, u32); 512], _> = self.slots.as_slice().try_into() else {
            return false;
        };
        let ep = self.epoch;
        let mut h = ((cid.wrapping_mul(0x9E37_79B1u32)) >> 23) as usize;
        for _ in 0..512 {
            let slot = slots[h];
            if slot.0 != ep {
                return false;
            }
            if slot.1 == cid {
                return true;
            }
            h = (h + 1) & 511;
        }
        false
    }
}

/// Deduplicating push into a per-leaf borderline (`sc == 2`) hot-extra stack buffer.
#[inline(always)]
pub(crate) fn t1_hot_bdy_push(hot_bdy: &mut [u32; TIER1_HOT_BDY_CAP], n_bdy: &mut usize, cid: u32) {
    let cur = *n_bdy;
    if cur >= TIER1_HOT_BDY_CAP {
        return;
    }
    for &prev in &hot_bdy[..cur] {
        if prev == cid {
            return;
        }
    }
    hot_bdy[cur] = cid;
    *n_bdy = cur + 1;
}

/// Operating profile for [`ExactSearchIndex`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum IndexMode {
    /// Default Pareto-optimal profile: L3-locked `SuperTree` + two-tier [`ParetoHotAtlas`] +
    /// `8 B/facet` [`ColdHrepI8`] + `16-DOP` `I16` [`KdopBvh`] + exact [`SchurQpCore`] guard.
    /// Balances compact memory usage with low-latency exact KKT certification.
    #[default]
    ParetoSlim,
    /// Low-WCET + high-speed profile: Sliver-Balanced `SuperTree` (Chebyshev-center
    /// injection) + L3-locked [`ParetoHotAtlas`] + [`ColdHrepI8`] + canonical-plane-deduplicated
    /// [`ExactColdHrepF64`] (`EXACT_IMMED_EPS` deferral) + scale-adaptive `32/64-DOP` `I16` [`KdopBvh`]
    /// (`order_mode = 2`) + cached AVX2 [`SchurQpCore`].
    MaxSpeed,
    /// Zero-backtracking embedded/WCET profile: [`TondelOhdd`] (`SAH_BAL` + Zobrist DAG
    /// + `12 B` [`DictNode12`] + `vEB` layout + `eps_frag`) + compact active-set / hot-atlas leaves.
    TondelOhdd,
    /// Ultra-compact memory-first profile: small L3 [`ParetoHotAtlas`] + `8–16 B/CR` active-set-only
    /// cold regions + `U8Cw` [`KdopBvh`].
    UltraSlim,
}

/// Complete build configuration for [`ExactSearchIndex`].
#[derive(Clone, Debug)]
pub struct IndexBuildConfig {
    pub mode: IndexMode,
    /// Optional override for `k-DOP` direction count (`0` => auto-selected by mode & scale).
    pub kdop_k: usize,
    /// Optional override for BVH quantization (`None` => auto-selected by mode).
    pub bvh_quant: Option<BvhQuant>,
    /// Optional override for BVH leaf filter (`None` => auto-selected by mode).
    pub bvh_leaf_filter: Option<BvhLeafFilter>,
    /// Optional override for BVH leaf size (`0` => auto: `16` for `nr >= 65536`, else `8`).
    pub bvh_leaf_size: usize,
    /// Optional override for total hot atlas capacity (`None` => auto-scaled by mode & `(nr, n, p)`).
    pub hot_k: Option<usize>,
    /// Optional override for L3-Hot capacity (`None` => auto: `6144` or `8192`).
    pub hot_l3_k: Option<usize>,
    /// Optional override for offline distillation probe count (`0` => auto: skips `SuperTree`
    /// for `nr <= 512` in `ParetoSlim`/`UltraSlim` and `nr <= 256` in `MaxSpeed`; setting a
    /// positive count `> 0` forces `SuperTree` construction for any `nr > 1` outside `TondelOhdd`).
    pub n_offline_probes: usize,
    /// Maximum facets per cold region encoded into [`ColdHrepI8`] (`0` => all, up to 120).
    pub cold_i8_max_facets: usize,
    /// Internal `I16` BVH child ordering mode (`0` = abs pen, `1` = `min_rel`, `2` = `min_rel + mean_rel`).
    pub bvh_order_mode: u8,
    /// Maximum BVH subtree region count eligible for per-node local tight slabs (`0` => disabled).
    pub bvh_local_slab_max_count: usize,
    /// Number of per-node local tight slab directions (`0..=2`; `0` => disabled, strict `0 B`).
    pub bvh_local_slab_dirs: usize,
    /// Enable canonical-plane-deduplicated [`ExactColdHrepF64`] Stage-2 pre-KKT filter.
    pub exact_cold_hrep: bool,
    /// Sliver Chebyshev-radius threshold for [`ExactColdHrepF64`] (`f64::INFINITY` => all regions).
    pub exact_cold_r_thresh: f64,
    /// Also cover `HotAtlas` regions in [`ExactColdHrepF64`] to seal `sc == 2` borderline slots.
    pub exact_cold_cover_hot: bool,
    /// Minimum Chebyshev-center probe count per region injected into `SuperTree` training (`0` => off).
    pub supertree_cheb_reps: usize,
    /// Optional override for `SuperTree` max binary depth (`0` => auto by mode & scale).
    pub supertree_max_depth: usize,
    /// Optional override for `SuperTree` min leaf points (`0` => auto by mode & scale).
    pub supertree_min_leaf: usize,
    /// SuperTree neighbor flip count (`0..=6`, default `5`).
    pub neighbor_flips: usize,
    /// Primary leaf hot/cold extra scan caps.
    pub s0_hot_extra_cap: usize,
    pub s0_cold_extra_cap: usize,
    pub nbr_hot_extra_cap: usize,
    pub nbr_cold_extra_cap: usize,
    /// Tøndel-OHDD config (used when `mode == IndexMode::TondelOhdd`).
    pub ohdd: TondelOhddConfig,
    /// Halfspace tolerance used for bounding-volume padding and exact-Hrep fallback.
    pub tol: f64,
    /// Force retention of full centered `f64` H-rep & raw primal laws (auto-enabled when `raw` is `None`).
    pub retain_exact_hrep: bool,
    /// Worker thread count (`0` => auto).
    pub threads: usize,
}

impl Default for IndexBuildConfig {
    fn default() -> Self {
        Self::for_mode(IndexMode::ParetoSlim)
    }
}

impl IndexBuildConfig {
    /// Construct tuned defaults for a specific [`IndexMode`].
    pub fn for_mode(mode: IndexMode) -> Self {
        let ohdd = TondelOhddConfig {
            objective: OhddSplitObjective::SahBal,
            layout: OhddLayoutOrder::Veb,
            plane_precision: OhddPlanePrecision::F64,
            ..TondelOhddConfig::default()
        };
        let is_max = mode == IndexMode::MaxSpeed;
        Self {
            mode,
            kdop_k: 0,
            bvh_quant: None,
            bvh_leaf_filter: None,
            bvh_leaf_size: 0,
            hot_k: None,
            hot_l3_k: None,
            n_offline_probes: 0,
            cold_i8_max_facets: 8,
            bvh_order_mode: 2,
            bvh_local_slab_max_count: if is_max { 16_384 } else { 0 },
            bvh_local_slab_dirs: if is_max { 2 } else { 0 },
            exact_cold_hrep: is_max,
            exact_cold_r_thresh: f64::INFINITY,
            exact_cold_cover_hot: true,
            supertree_cheb_reps: if is_max { 1 } else { 0 },
            supertree_max_depth: 0,
            supertree_min_leaf: 0,
            neighbor_flips: usize::MAX,
            s0_hot_extra_cap: 64,
            s0_cold_extra_cap: 64,
            nbr_hot_extra_cap: if is_max { 24 } else { 8 },
            nbr_cold_extra_cap: if is_max { 24 } else { 8 },
            ohdd,
            tol: 1e-8,
            retain_exact_hrep: false,
            threads: 0,
        }
    }
}

/// Exact runtime memory breakdown of an [`ExactSearchIndex`].
#[derive(Clone, Debug, Default)]
pub struct IndexMemoryReport {
    pub super_tree_bytes: usize,
    pub hot_hrep_bytes: usize,
    pub hot_law_bytes: usize,
    /// Combined cold pre-filter bytes (`ColdHrepI8` + [`ExactColdHrepF64`]).
    pub cold_hrep_i8_bytes: usize,
    /// Sub-breakdown of [`ExactColdHrepF64`] bytes (already included in `cold_hrep_i8_bytes`).
    pub exact_cold_hrep_bytes: usize,
    pub full_hrep_bytes: usize,
    pub rank1_forest_bytes: usize,
    pub bvh_bytes: usize,
    pub ohdd_bytes: usize,
    pub active_sets_bytes: usize,
    pub qp_core_bytes: usize,
    pub exact_hrep_fallback_bytes: usize,
    pub total_bytes: usize,
    pub bytes_per_region: f64,
}

/// Static worst-case execution time & structural envelope (directly consumable by `empqp-codegen-c`).
#[derive(Clone, Debug, Default)]
pub struct StaticWcetBounds {
    pub mode: IndexMode,
    pub n_regions: usize,
    pub p: usize,
    pub n: usize,
    pub m: usize,
    pub super_tree_max_depth: usize,
    pub bvh_max_depth: usize,
    pub bvh_leaf_size: usize,
    pub ohdd_max_depth: usize,
    pub ohdd_max_leaf_size: usize,
    pub ohdd_worst_case_dot_flops: usize,
    pub max_active_set_size: usize,
    pub hot_regions: usize,
    pub l3_hot_regions: usize,
    pub cold_regions: usize,
}

/// Outcome of a single [`ExactSearchIndex`] evaluation.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum IndexHitTier {
    /// Hit inside Tier-1 primary/extra hot atlas.
    Tier1Hot,
    /// Hit inside Tier-1 cold leaf or neighbor-flip verification.
    Tier1ColdOrNeighbor,
    /// Hit inside Tier-2 `k-DOP` BVH.
    Tier2Bvh,
    /// Hit inside `TondelOhdd` zero-backtrack decision diagram.
    TondelOhdd,
    /// Point did not certify in any stored critical region (out of domain or unmapped).
    Miss,
}

/// Result returned by [`ExactSearchIndex::eval_into`] / [`ExactSearchIndex::eval_single`].
#[derive(Clone, Debug)]
pub struct EvalResult {
    pub region_idx: Option<usize>,
    pub tier: IndexHitTier,
}

impl EvalResult {
    #[inline]
    pub const fn hit(region_idx: usize, tier: IndexHitTier) -> Self {
        Self {
            region_idx: Some(region_idx),
            tier,
        }
    }

    #[inline]
    pub const fn miss() -> Self {
        Self {
            region_idx: None,
            tier: IndexHitTier::Miss,
        }
    }
}

/// Reusable allocation-free scratch workspace for single & batched [`ExactSearchIndex`] queries.
#[derive(Clone, Debug, Default)]
pub struct IndexWorkspace {
    pub(crate) q_hat: Vec<f64>,
    pub(crate) q_f32: Vec<f32>,
    pub(crate) ru: Vec<f64>,
    pub(crate) ru_f: Vec<f32>,
    pub(crate) act: Vec<u32>,
    pub(crate) best_z: Vec<f64>,
    pub(crate) dq_scaled: Vec<f32>,
    pub(crate) kkt_cache: preprocess::QueryKktCache,
    pub(crate) t1_seen: T1RejectedSet,
    pub(crate) t1_rejected: T1RejectedSet,
}

impl IndexWorkspace {
    pub fn new(n: usize, m: usize, p: usize) -> Self {
        let mut ws = Self::default();
        ws.ensure_dims(n, m, p);
        ws
    }

    #[inline]
    pub fn ensure_dims(&mut self, n: usize, m: usize, p: usize) {
        self.ensure_dims_for_index(n, m, p, true);
    }

    /// Size workspace buffers for an [`ExactSearchIndex`]. When `need_schur` is `false`
    /// (`qp_core.is_none()`), Schur-only scratch (`ru`, `ru_f`, `act`, `best_z`) is left
    /// unallocated so standalone tables with large metadata `m`/`n` never over-allocate.
    #[inline]
    pub(crate) fn ensure_dims_for_index(&mut self, n: usize, m: usize, p: usize, need_schur: bool) {
        if !need_schur {
            if self.q_hat.len() == p && self.q_f32.len() == p && self.dq_scaled.len() == p {
                return;
            }
            self.ensure_dims_cold(0, 0, p, false);
            return;
        }
        let m_pad = (m.saturating_add(7) & !7).max(8);
        if self.q_hat.len() == p
            && self.q_f32.len() == p
            && self.dq_scaled.len() == p
            && self.ru.len() >= m_pad
            && self.ru_f.len() >= m_pad
            && self.act.len() >= m.max(32)
            && self.best_z.len() >= n
        {
            return;
        }
        self.ensure_dims_cold(n, m, p, true);
    }

    #[cold]
    #[inline(never)]
    fn ensure_dims_cold(&mut self, n: usize, m: usize, p: usize, need_schur: bool) {
        if self.q_hat.len() != p {
            self.q_hat.resize(p, 0.0);
        }
        if self.q_f32.len() != p {
            self.q_f32.resize(p, 0.0);
        }
        if self.dq_scaled.len() != p {
            self.dq_scaled.resize(p, 0.0);
        }
        if !need_schur {
            return;
        }
        let m_pad = (m.saturating_add(7) & !7).max(8);
        if self.ru.len() < m_pad {
            self.ru.resize(m_pad, 0.0);
        }
        if self.ru_f.len() < m_pad {
            self.ru_f.resize(m_pad, 0.0);
        }
        let act_cap = m.max(32);
        if self.act.len() < act_cap {
            self.act.resize(act_cap, 0);
        }
        if self.best_z.len() < n {
            self.best_z.resize(n, 0.0);
        }
    }
}

/// Compact affine domain metadata retained at runtime (`< 1 KiB`).
#[derive(Clone, Debug)]
pub struct AffineDomainMeta {
    pub n: usize,
    pub m: usize,
    pub p: usize,
    pub n_regions: usize,
    pub theta_center: Vec<f64>,
    pub theta_scale: Vec<f64>,
    pub scale_eff: Vec<f64>,
    pub inv_scale: Vec<f64>,
    pub dom_lo: Vec<f64>,
    pub dom_hi: Vec<f64>,
    pub dom_lo_pad: Vec<f64>,
    pub dom_hi_pad: Vec<f64>,
    pub dom_norm_lo: Vec<f64>,
    pub dom_norm_hi: Vec<f64>,
    pub ath_rows: Vec<f64>,
    pub bth_vals: Vec<f64>,
    pub ath_inv_norm_box: Vec<f64>,
}

impl AffineDomainMeta {
    fn from_centered(c: &CenteredHalfspaces, tol: f64) -> Self {
        let tol_pos = tol.max(0.0);
        let mut dom_lo_pad = Vec::with_capacity(c.p);
        let mut dom_hi_pad = Vec::with_capacity(c.p);
        for j in 0..c.p {
            let pad = tol_pos * c.scale_eff[j];
            dom_lo_pad.push(c.dom_lo[j] - pad);
            dom_hi_pad.push(c.dom_hi[j] + pad);
        }
        Self {
            n: c.n,
            m: c.m,
            p: c.p,
            n_regions: c.n_regions,
            theta_center: c.theta_center.clone(),
            theta_scale: c.theta_scale.clone(),
            scale_eff: c.scale_eff.clone(),
            inv_scale: c.inv_scale.clone(),
            dom_lo: c.dom_lo.clone(),
            dom_hi: c.dom_hi.clone(),
            dom_lo_pad,
            dom_hi_pad,
            dom_norm_lo: c.dom_norm_lo.clone(),
            dom_norm_hi: c.dom_norm_hi.clone(),
            ath_rows: c.ath_rows.clone(),
            bth_vals: c.bth_vals.clone(),
            ath_inv_norm_box: c.ath_inv_norm_box.clone(),
        }
    }

    /// Sound parameter-domain containment check (`[dom_lo, dom_hi]` and `A_th theta <= b_th`).
    #[inline]
    pub fn is_in_domain(&self, theta: &[f64], tol: f64) -> bool {
        let p = self.p;
        if theta.len() < p {
            return false;
        }
        let tol_pos = tol.max(0.0);
        for j in 0..p {
            let v = theta[j];
            let pad = tol_pos * self.scale_eff[j];
            if !(v >= self.dom_lo[j] - pad && v <= self.dom_hi[j] + pad) {
                return false;
            }
        }
        for (i, &bv) in self.bth_vals.iter().enumerate() {
            let row = &self.ath_rows[i * p..(i + 1) * p];
            let mut acc = -bv;
            for j in 0..p {
                acc = fmadd(row[j], theta[j], acc);
            }
            let inv = self.ath_inv_norm_box[i];
            let sc = if inv > 0.0 {
                acc * inv
            } else if acc.is_nan() || acc > 0.0 {
                f64::INFINITY
            } else {
                0.0
            };
            if !(sc <= tol_pos) {
                return false;
            }
        }
        true
    }

    /// Map `theta[..p]` to normalized `q_hat[..p]` and `q_f32[..p]`, failing closed if ANY
    /// component of `theta`, `q_hat`, or `q_f32` is non-finite (`±Inf` / `NaN`).
    #[inline]
    pub fn to_q_hat(&self, theta: &[f64], out_q_hat: &mut [f64], out_q_f32: &mut [f32]) -> bool {
        let p = self.p;
        for j in 0..p {
            let v = theta[j];
            if !v.is_finite() {
                return false;
            }
            let qh = (v - self.theta_center[j]) * self.inv_scale[j];
            let qf = qh as f32;
            if !(qh.is_finite() && qf.is_finite()) {
                return false;
            }
            out_q_hat[j] = qh;
            out_q_f32[j] = qf;
        }
        true
    }
}

/// Optional exact centered `f64` H-rep & raw primal laws retained ONLY when `qp_core` is `None`
/// or explicitly requested via [`IndexBuildConfig::retain_exact_hrep`].
#[derive(Clone, Debug)]
pub struct ExactHrepFallback {
    pub hs_offsets: Vec<u64>,
    pub a_hat: Vec<f64>,
    pub b_hat: Vec<f64>,
    pub inv_row_norm_box: Vec<f64>,
    pub f_z: Vec<f64>,
    pub g_z: Vec<f64>,
    pub allow_empty_region: bool,
}

impl ExactHrepFallback {
    fn from_centered_and_sol(
        c: &CenteredHalfspaces,
        sol: &ExplicitSolution,
        audit: &RawLawAudit,
    ) -> Self {
        let (n, p, nr) = (sol.n, sol.p, sol.n_regions);
        let mut f_z = sol.f_z.clone();
        let mut g_z = sol.g_z.clone();
        if sol.has_primal_laws() && !audit.polished_fg.is_empty() {
            let np = n * p;
            for (&r_u32, buf) in &audit.polished_fg {
                let r = r_u32 as usize;
                if r < nr {
                    f_z[r * np..(r + 1) * np].copy_from_slice(&buf[..np]);
                    g_z[r * n..(r + 1) * n].copy_from_slice(&buf[np..np + n]);
                }
            }
        }
        Self {
            hs_offsets: c.hs_offsets.clone(),
            a_hat: c.a_hat.clone(),
            b_hat: c.b_hat.clone(),
            inv_row_norm_box: c.inv_row_norm_box.clone(),
            f_z,
            g_z,
            allow_empty_region: sol.m == 0
                || (sol.n_regions == 1
                    && sol.theta_scale.len() == sol.p
                    && sol.theta_scale.iter().all(|&s| s == 0.0)),
        }
    }

    pub fn memory_bytes(&self) -> usize {
        self.hs_offsets.len() * 8
            + (self.a_hat.len()
                + self.b_hat.len()
                + self.inv_row_norm_box.len()
                + self.f_z.len()
                + self.g_z.len())
                * 8
    }

    #[inline]
    pub fn region_max_violation(&self, p: usize, r: usize, q_hat: &[f64]) -> f64 {
        let h0 = self.hs_offsets[r] as usize;
        let h1 = self.hs_offsets[r + 1] as usize;
        if h0 == h1 {
            if self.allow_empty_region
                && q_hat.len() >= p
                && q_hat[..p].iter().all(|v| v.is_finite())
            {
                return 0.0;
            }
            return f64::INFINITY;
        }
        let mut max_v = f64::NEG_INFINITY;
        for h in h0..h1 {
            let row = &self.a_hat[h * p..(h + 1) * p];
            let mut acc = -self.b_hat[h];
            for j in 0..p {
                acc = fmadd(row[j], q_hat[j], acc);
            }
            if !acc.is_finite() {
                return f64::INFINITY;
            }
            if acc > max_v {
                max_v = acc;
            }
        }
        max_v
    }

    /// Evaluate raw/polished primal law for region `r`, returning `false` when laws are absent
    /// (preventing lawless mpLP/PSD-QP tables from returning unwritten `Hit`s).
    #[inline]
    pub fn eval_law(
        &self,
        n: usize,
        p: usize,
        r: usize,
        theta: &[f64],
        z_out: &mut [f64],
        precision: EvalPrecision,
        tier: CpuTier,
    ) -> bool {
        let tier = CpuTier::clamp_to_native(tier, CpuTier::active());
        let np = n * p;
        if self.f_z.len() < (r + 1) * np || self.g_z.len() < (r + 1) * n {
            return false;
        }
        let f_r = &self.f_z[r * np..(r + 1) * np];
        let g_r = &self.g_z[r * n..(r + 1) * n];
        evaluator_simd::eval_primal_law_simd(f_r, g_r, theta, n, p, z_out, precision, tier);
        true
    }
}

/// Unified pure-deterministic explicit search index (Single Source of Truth).
#[derive(Clone, Debug)]
pub struct ExactSearchIndex {
    mode: IndexMode,
    pub(crate) domain: AffineDomainMeta,
    pub(crate) tol: f64,
    neighbor_flips: usize,
    pub(crate) s0_hot_extra_cap: usize,
    s0_cold_extra_cap: usize,
    nbr_hot_extra_cap: usize,
    nbr_cold_extra_cap: usize,

    pub(crate) super_tree: Option<SuperTree>,
    pub(crate) hot: ParetoHotAtlas,
    pub(crate) cold_i8: ColdHrepI8,
    pub(crate) exact_cold_f64: ExactColdHrepF64,
    pub(crate) bvh: Option<KdopBvh>,
    ohdd: Option<TondelOhdd>,
    active_sets: CompactActiveSets,
    qp_core: Option<SchurQpCore>,
    exact_hrep: Option<ExactHrepFallback>,
    audit_is_bad: Vec<bool>,
    audit_n_bad: usize,
    audit_n_polished: usize,
}

impl ExactSearchIndex {
    /// Build an [`ExactSearchIndex`] from an [`ExplicitSolution`] and optional [`MpqpRaw`].
    pub fn build(
        sol: &ExplicitSolution,
        raw: Option<&MpqpRaw>,
        cfg: &IndexBuildConfig,
    ) -> Result<Self, String> {
        let prep = PreprocessedPartition::build(
            sol,
            raw,
            cfg.tol.max(1e-9),
            cfg.mode == IndexMode::TondelOhdd,
            cfg.threads,
        )?;
        Self::build_from_preprocessed(sol, &prep, cfg)
    }

    /// Build an [`ExactSearchIndex`] reusing a precomputed [`PreprocessedPartition`] (zero duplicate
    /// centering / AABB / audit work in `ExplicitEvaluator`).
    pub fn build_from_preprocessed(
        sol: &ExplicitSolution,
        prep: &PreprocessedPartition,
        cfg: &IndexBuildConfig,
    ) -> Result<Self, String> {
        let (n, _m, p, nr) = (sol.n, sol.m, sol.p, sol.n_regions);
        let centered = &prep.centered;
        let aabb = &prep.aabb;
        let qp_core = prep.qp_core.clone();
        let active_sets = prep.active_sets.clone();
        let audit = &prep.audit;
        if nr > 0 && !sol.has_primal_laws() && qp_core.is_none() {
            return Err(
                "cannot build ExactSearchIndex without primal laws (f_z/g_z) or a strictly convex MpqpRaw problem"
                    .to_string(),
            );
        }
        let domain = AffineDomainMeta::from_centered(centered, cfg.tol);

        let retain_exact = cfg.retain_exact_hrep || qp_core.is_none();
        let exact_hrep = if retain_exact {
            Some(ExactHrepFallback::from_centered_and_sol(
                centered, sol, audit,
            ))
        } else {
            None
        };

        // Decide whether Tier-1 `SuperTree` offline probe distillation is active.
        // Small/medium partitions (`<= 512` for `ParetoSlim`/`UltraSlim`, `<= 256` for `MaxSpeed`)
        // are served directly by the 2-level 8-way `KdopBvh` + `ParetoHotAtlas` unless the caller
        // explicitly requests probes (`cfg.n_offline_probes > 0` with `nr > 1`).
        let supertree_auto_min_nr = match cfg.mode {
            IndexMode::ParetoSlim | IndexMode::UltraSlim => 512,
            IndexMode::MaxSpeed => 256,
            IndexMode::TondelOhdd => usize::MAX,
        };
        let use_supertree = cfg.mode != IndexMode::TondelOhdd
            && (nr > supertree_auto_min_nr || (cfg.n_offline_probes > 0 && nr > 1));

        // Resolve mode-dependent k-DOP BVH settings (strictly decoupled from `use_supertree` and
        // `cfg.n_offline_probes` so oblique / rotated high-dimensional partitions in `nr = 65..512`
        // retain tight `AntipodalKmeans` k-DOP pruning and WCET bounds while pure axis-aligned
        // partitions automatically collapse to `AxesOnly` inside `select_kdop_directions`).
        let auto_kdop_small_med = |nr: usize, p: usize| -> (usize, KdopDirectionSelector) {
            if nr <= 64 {
                (p, KdopDirectionSelector::AxesOnly)
            } else if nr <= 256 {
                (
                    (p + 4).max(p.saturating_mul(2)).clamp(8, 16).max(p),
                    KdopDirectionSelector::AntipodalKmeans,
                )
            } else if nr <= 512 {
                (
                    (p + 6).max(p.saturating_mul(2)).clamp(12, 16).max(p),
                    KdopDirectionSelector::AntipodalKmeans,
                )
            } else {
                (16.max(p), KdopDirectionSelector::AntipodalKmeans)
            }
        };
        let (k_dirs, selector, qmode, leaf_filter, leaf_size) = match cfg.mode {
            IndexMode::ParetoSlim => {
                let (k_d, sel) = if cfg.kdop_k > 0 {
                    let s = if cfg.kdop_k > p {
                        KdopDirectionSelector::AntipodalKmeans
                    } else {
                        KdopDirectionSelector::AxesOnly
                    };
                    (cfg.kdop_k, s)
                } else {
                    auto_kdop_small_med(nr, p)
                };
                let qm = cfg.bvh_quant.unwrap_or(BvhQuant::I16);
                let lf = cfg.bvh_leaf_filter.unwrap_or(BvhLeafFilter::I16Global);
                let ls = if cfg.bvh_leaf_size > 0 {
                    cfg.bvh_leaf_size
                } else if nr >= 65_536 {
                    16
                } else {
                    8
                };
                (k_d, sel, qm, lf, ls)
            }
            IndexMode::MaxSpeed => {
                let (k_d, sel) = if cfg.kdop_k > 0 {
                    let s = if cfg.kdop_k > p {
                        KdopDirectionSelector::AntipodalKmeans
                    } else {
                        KdopDirectionSelector::AxesOnly
                    };
                    (cfg.kdop_k, s)
                } else if nr <= 10_000 {
                    auto_kdop_small_med(nr, p)
                } else {
                    let auto_k = if nr <= 100_000 {
                        32
                    } else if nr <= 600_000 {
                        64
                    } else {
                        32
                    };
                    (auto_k.max(p), KdopDirectionSelector::AntipodalKmeans)
                };
                let qm = cfg.bvh_quant.unwrap_or(BvhQuant::I16);
                let lf = cfg.bvh_leaf_filter.unwrap_or(BvhLeafFilter::I16Global);
                let ls = if cfg.bvh_leaf_size > 0 {
                    cfg.bvh_leaf_size
                } else if nr <= 10_000 {
                    8
                } else if nr <= 100_000 {
                    16
                } else if nr <= 600_000 {
                    32
                } else {
                    16
                };
                (k_d, sel, qm, lf, ls)
            }
            IndexMode::UltraSlim => {
                let (k_d, sel) = if cfg.kdop_k > 0 {
                    let s = if cfg.kdop_k > p {
                        KdopDirectionSelector::AntipodalKmeans
                    } else {
                        KdopDirectionSelector::AxesOnly
                    };
                    (cfg.kdop_k, s)
                } else {
                    auto_kdop_small_med(nr, p)
                };
                let qm = cfg.bvh_quant.unwrap_or(BvhQuant::U8Cw);
                let lf = cfg.bvh_leaf_filter.unwrap_or(BvhLeafFilter::U8Local);
                let ls = if cfg.bvh_leaf_size > 0 {
                    cfg.bvh_leaf_size
                } else {
                    16
                };
                (k_d, sel, qm, lf, ls)
            }
            IndexMode::TondelOhdd => (
                p,
                KdopDirectionSelector::AxesOnly,
                BvhQuant::I16,
                BvhLeafFilter::I16Global,
                8,
            ),
        };
        let kb = KdopBounds::build(centered, aabb, k_dirs, selector, cfg.tol, cfg.threads);
        let bvh_cfg = KdopBvhConfig {
            k_dirs: kb.k,
            direction_selector: selector,
            leaf_size,
            qmode,
            leaf_filter,
            leaf_k: 0,
            order_penetration: true,
            order_mode: cfg.bvh_order_mode,
            tol_pad: cfg.tol.max(1e-9),
            threads: cfg.threads,
            local_slab_max_count: cfg.bvh_local_slab_max_count,
            local_slab_dirs: cfg.bvh_local_slab_dirs,
            ..KdopBvhConfig::default()
        };
        let bvh_opt: Option<KdopBvh> =
            Some(KdopBvh::build_with_centered(&kb, Some(centered), &bvh_cfg));

        // Optional Tøndel-OHDD build (`dedup_tol = 1e-11 << eps_frag` guarantees 0 missed tilted facets).
        let ohdd_opt: Option<TondelOhdd> = if cfg.mode == IndexMode::TondelOhdd {
            let canon = CanonicalPartition::build(centered, 1e-11);
            let mut ocfg = cfg.ohdd;
            if ocfg.threads == 0 {
                ocfg.threads = cfg.threads;
            }
            Some(TondelOhdd::build(centered, aabb, &canon, None, &ocfg))
        } else {
            None
        };

        // Deterministic offline domain probe generation & labeling for SuperTree & HotAtlas.
        let (probe_qhat, probe_regs) = if use_supertree {
            let bvh_ref = bvh_opt.as_ref().expect("BVH built before SuperTree");
            let (want_probes, stage1_n) = if cfg.n_offline_probes > 0 {
                let w = cfg.n_offline_probes;
                (w, if w > 262_144 { 131_072 } else { w })
            } else if nr <= 2_000 {
                // Smoothly scale probes across medium tables (`257..=2_000`) with single-pass
                // parallel labeling (zero throwaway Stage-2 bootstrap overhead).
                let w = nr.saturating_mul(24).clamp(8_192, 48_000);
                (w, w)
            } else if nr <= 4_096 {
                // Smoothly ramp from 48k at `nr = 2_000` to 250k at `nr = 4_096` (single pass
                // below 262_144 so no Stage-2 bootstrap cliff appears at intermediate sizes).
                let w = 48_000 + ((nr - 2_000).saturating_mul(202_000)) / 2_096;
                (w, w)
            } else if nr <= 10_000 {
                // Smoothly ramp from 250k at `nr = 4_096` to 1M at `nr = 10_000`.
                let w = 250_000 + ((nr - 4_096).saturating_mul(750_000)) / 5_904;
                (w, if w > 262_144 { 131_072 } else { w })
            } else if nr <= 100_000 {
                (3_000_000, 131_072)
            } else if nr <= 600_000 {
                (14_000_000, 250_000)
            } else {
                (16_000_000, 250_000)
            };

            let raw_qhat = generate_offline_probes_qhat(centered, stage1_n, 0x517C_C1B7_2722_0A95);
            let n_gen = raw_qhat.len() / p;
            let labeled = label_offline_probes_parallel(
                centered,
                bvh_ref,
                None,
                &raw_qhat,
                n_gen,
                cfg.tol.max(1e-7),
                cfg.threads,
            );
            let mut kept_qhat = Vec::with_capacity(want_probes.min(n_gen * 2) * p);
            let mut kept_regs = Vec::with_capacity(want_probes.min(n_gen * 2));
            for (i, &r) in labeled.iter().enumerate() {
                if r != u32::MAX {
                    kept_qhat.extend_from_slice(&raw_qhat[i * p..(i + 1) * p]);
                    kept_regs.push(r);
                }
            }

            // Stage-2 zero-leakage bootstrap in bounded 2M-probe chunks (only when `want_probes`
            // is large enough to amortize building `boot_st`: `>= 2 * stage1_n` and `> 196_608`).
            if want_probes > stage1_n
                && want_probes >= stage1_n.saturating_mul(2)
                && want_probes > 196_608
                && kept_regs.len() >= 1024
            {
                let empty_slots = vec![u32::MAX; nr];
                let boot_cfg = SuperTreeConfig {
                    qmode: if p <= 7 {
                        SuperQuant::I16
                    } else {
                        SuperQuant::F32
                    },
                    layout: SuperLayout::VebHybrid,
                    max_bin_depth: if nr <= 2_000 {
                        12
                    } else if nr <= 10_000 {
                        15
                    } else {
                        18
                    },
                    min_leaf_pts: 32,
                    sample_sc: 128,
                    enable_cheb_buckets: false,
                    threads: cfg.threads,
                };
                let boot_st = SuperTree::build(
                    centered,
                    &bvh_ref.directions,
                    bvh_ref.k,
                    &empty_slots,
                    &kept_qhat,
                    &kept_regs,
                    &boot_cfg,
                );
                let feas_rate = (kept_regs.len() as f64 / n_gen.max(1) as f64).max(0.05);
                let need_init = want_probes.saturating_sub(kept_regs.len());
                let max_s2_total = ((need_init as f64 / feas_rate) as usize)
                    .min(want_probes.saturating_mul(4))
                    .min(60_000_000);
                kept_qhat.reserve(need_init * p);
                kept_regs.reserve(need_init);
                let mut s2_done = 0usize;
                let mut chunk_idx = 0u64;
                while kept_regs.len() < want_probes && s2_done < max_s2_total {
                    let rem_need = want_probes - kept_regs.len();
                    let est = ((rem_need as f64 / feas_rate).ceil() as usize).max(4096);
                    let batch_n = est.min(2_000_000).min(max_s2_total - s2_done);
                    let seed =
                        0xCAFE_BABE_1234_5678u64 ^ chunk_idx.wrapping_mul(0x9E37_79B9_7F4A_7C15u64);
                    let s2_qhat = generate_offline_probes_qhat(centered, batch_n, seed);
                    let n_s2_gen = s2_qhat.len() / p;
                    if n_s2_gen == 0 {
                        break;
                    }
                    let s2_lbl = label_offline_probes_parallel(
                        centered,
                        bvh_ref,
                        Some(&boot_st),
                        &s2_qhat,
                        n_s2_gen,
                        cfg.tol.max(1e-7),
                        cfg.threads,
                    );
                    for (i, &r) in s2_lbl.iter().enumerate() {
                        if r != u32::MAX {
                            kept_qhat.extend_from_slice(&s2_qhat[i * p..(i + 1) * p]);
                            kept_regs.push(r);
                            if kept_regs.len() >= want_probes {
                                break;
                            }
                        }
                    }
                    s2_done += n_s2_gen;
                    chunk_idx += 1;
                }
            }
            (kept_qhat, kept_regs)
        } else {
            (Vec::new(), Vec::new())
        };

        // Resolve ParetoHotAtlas capacity and law mode cleanly from (mode, nr, n, p).
        let n_pad = (n + 3) & !3;
        let (k_hot, k_l3, law_mode) = match cfg.mode {
            IndexMode::ParetoSlim | IndexMode::MaxSpeed => {
                let kh = cfg.hot_k.unwrap_or_else(|| {
                    if nr <= 10_000 {
                        nr
                    } else if nr <= 100_000 {
                        8_192.min(nr)
                    } else if nr <= 600_000 {
                        32_768.min(nr)
                    } else {
                        131_072.min(nr)
                    }
                });
                let kl = cfg.hot_l3_k.unwrap_or_else(|| {
                    if nr <= 10_000 {
                        kh
                    } else if nr <= 100_000 {
                        kh.min(4_096)
                    } else if nr <= 600_000 {
                        kh.min(6_144)
                    } else {
                        kh.min(8_192)
                    }
                });
                let full_bytes = kh
                    .saturating_mul(p + 1)
                    .saturating_mul(n_pad)
                    .saturating_mul(8);
                let lmode = if full_bytes <= 24 * 1024 * 1024 {
                    HotLawMode::FullF64
                } else {
                    HotLawMode::HybridRank1 {
                        force_root_top_k: 8_192,
                        d_max: 2,
                    }
                };
                (kh, kl, lmode)
            }
            IndexMode::UltraSlim => {
                let kh = cfg.hot_k.unwrap_or_else(|| nr.min(4_096));
                let kl = cfg.hot_l3_k.unwrap_or_else(|| kh.min(4_096));
                (kh, kl, HotLawMode::FullF64)
            }
            IndexMode::TondelOhdd => {
                let kh = cfg.hot_k.unwrap_or_else(|| nr.min(32_768));
                let kl = cfg.hot_l3_k.unwrap_or_else(|| kh.min(8_192));
                (kh, kl, HotLawMode::FullF64)
            }
        };

        let hot = ParetoHotAtlas::build(
            sol,
            centered,
            audit,
            &probe_regs,
            k_hot,
            k_l3,
            law_mode,
            cfg.tol,
            cfg.threads,
        );

        let enable_cold_i8 = matches!(cfg.mode, IndexMode::ParetoSlim | IndexMode::MaxSpeed)
            && bvh_opt.is_some()
            && hot.k_hot < nr;
        let bvh_perm: &[u32] = bvh_opt
            .as_ref()
            .map(|b| b.leaf_orig_reg.as_slice())
            .unwrap_or(&[]);
        let cold_i8 = ColdHrepI8::build(
            centered,
            &hot,
            bvh_perm,
            enable_cold_i8,
            cfg.cold_i8_max_facets,
            cfg.tol,
            cfg.threads,
        );

        let exact_r_thresh = if cfg.exact_cold_hrep {
            cfg.exact_cold_r_thresh
        } else {
            0.0
        };
        let exact_cold_f64 = ExactColdHrepF64::build_with_order(
            centered,
            &hot,
            bvh_perm,
            exact_r_thresh,
            cfg.exact_cold_cover_hot,
            cfg.tol,
        );

        let super_tree = if use_supertree && !probe_regs.is_empty() {
            let bvh_ref = bvh_opt.as_ref().expect("BVH built");
            let (auto_depth, auto_min_leaf, sample_sc) = if cfg.mode == IndexMode::MaxSpeed {
                if nr <= 512 {
                    (9, 24, 128)
                } else if nr <= 2_000 {
                    (12, 32, 192)
                } else if nr <= 10_000 {
                    (15, 32, 512)
                } else if nr <= 100_000 {
                    (20, 24, 512)
                } else if nr <= 600_000 {
                    (22, 24, 128)
                } else {
                    (23, 24, 128)
                }
            } else if nr <= 512 {
                (9, 24, 128)
            } else if nr <= 2_000 {
                (12, 32, 192)
            } else if nr <= 10_000 {
                (15, 32, 512)
            } else if nr <= 100_000 {
                (18, 48, 512)
            } else if nr <= 600_000 {
                (18, 64, 128)
            } else {
                (21, 24, 128)
            };
            let max_bin_depth = if cfg.supertree_max_depth > 0 {
                cfg.supertree_max_depth
            } else {
                auto_depth
            };
            let min_leaf_pts = if cfg.supertree_min_leaf > 0 {
                cfg.supertree_min_leaf
            } else {
                auto_min_leaf
            };
            let st_cfg = SuperTreeConfig {
                qmode: if p <= 7 {
                    SuperQuant::I16
                } else {
                    SuperQuant::F32
                },
                layout: SuperLayout::VebHybrid,
                max_bin_depth,
                min_leaf_pts,
                sample_sc,
                enable_cheb_buckets: true,
                threads: cfg.threads,
            };
            if cfg.supertree_cheb_reps > 0 {
                let mut reg_hits = vec![0u32; nr];
                for &r in &probe_regs {
                    if (r as usize) < nr {
                        reg_hits[r as usize] = reg_hits[r as usize].saturating_add(1);
                    }
                }
                let mut extra_n = 0usize;
                for &hits in &reg_hits {
                    let h = hits as usize;
                    if h < cfg.supertree_cheb_reps {
                        extra_n = extra_n.saturating_add(cfg.supertree_cheb_reps - h);
                    }
                }
                let extra_q = extra_n.checked_mul(p).unwrap_or(0);
                let mut st_qhat = Vec::with_capacity(probe_qhat.len().saturating_add(extra_q));
                let mut st_regs = Vec::with_capacity(probe_regs.len().saturating_add(extra_n));
                st_qhat.extend_from_slice(&probe_qhat);
                st_regs.extend_from_slice(&probe_regs);
                for (r, &hits) in reg_hits.iter().enumerate() {
                    let h = hits as usize;
                    if h < cfg.supertree_cheb_reps {
                        let cr = &centered.norm_cheb_centers[r * p..(r + 1) * p];
                        if cr.iter().all(|v| v.is_finite()) {
                            let rep = cfg.supertree_cheb_reps - h;
                            for _ in 0..rep {
                                st_qhat.extend_from_slice(cr);
                                st_regs.push(r as u32);
                            }
                        }
                    }
                }
                Some(SuperTree::build(
                    centered,
                    &bvh_ref.directions,
                    bvh_ref.k,
                    &hot.orig_to_slot,
                    &st_qhat,
                    &st_regs,
                    &st_cfg,
                ))
            } else {
                Some(SuperTree::build(
                    centered,
                    &bvh_ref.directions,
                    bvh_ref.k,
                    &hot.orig_to_slot,
                    &probe_qhat,
                    &probe_regs,
                    &st_cfg,
                ))
            }
        } else {
            None
        };

        let eff_neighbor_flips = if cfg.neighbor_flips == usize::MAX {
            if nr <= 512 {
                2
            } else if nr <= 100_000 {
                3
            } else if nr <= 600_000 {
                5
            } else {
                4
            }
        } else {
            cfg.neighbor_flips.min(6)
        };

        Ok(Self {
            mode: cfg.mode,
            domain,
            tol: cfg.tol.max(0.0),
            neighbor_flips: eff_neighbor_flips,
            s0_hot_extra_cap: cfg.s0_hot_extra_cap,
            s0_cold_extra_cap: cfg.s0_cold_extra_cap,
            nbr_hot_extra_cap: cfg.nbr_hot_extra_cap,
            nbr_cold_extra_cap: cfg.nbr_cold_extra_cap,
            super_tree,
            hot,
            cold_i8,
            exact_cold_f64,
            bvh: bvh_opt,
            ohdd: ohdd_opt,
            active_sets,
            qp_core,
            exact_hrep,
            audit_is_bad: audit.is_bad.clone(),
            audit_n_bad: audit.n_bad,
            audit_n_polished: audit.n_polished_ok,
        })
    }

    // -----------------------------------------------------------------------
    // Read-Only Public Views (Consumed by empqp-codegen-c & empqp-cuda)
    // -----------------------------------------------------------------------

    #[inline]
    pub fn mode(&self) -> IndexMode {
        self.mode
    }
    #[inline]
    pub fn tol(&self) -> f64 {
        self.tol
    }
    #[inline]
    pub fn scan_caps(&self) -> (usize, usize, usize, usize, usize) {
        (
            self.neighbor_flips,
            self.s0_hot_extra_cap,
            self.s0_cold_extra_cap,
            self.nbr_hot_extra_cap,
            self.nbr_cold_extra_cap,
        )
    }
    #[inline]
    pub fn domain(&self) -> &AffineDomainMeta {
        &self.domain
    }
    #[inline]
    pub fn super_tree(&self) -> Option<&SuperTree> {
        self.super_tree.as_ref()
    }
    #[inline]
    pub fn hot_atlas(&self) -> &ParetoHotAtlas {
        &self.hot
    }
    #[inline]
    pub fn cold_hrep_i8(&self) -> &ColdHrepI8 {
        &self.cold_i8
    }
    #[inline]
    pub fn exact_cold_hrep_f64(&self) -> &ExactColdHrepF64 {
        &self.exact_cold_f64
    }
    #[inline]
    pub fn kdop_bvh(&self) -> Option<&KdopBvh> {
        self.bvh.as_ref()
    }
    #[inline]
    pub fn tondel_ohdd(&self) -> Option<&TondelOhdd> {
        self.ohdd.as_ref()
    }
    #[inline]
    pub fn active_sets(&self) -> &CompactActiveSets {
        &self.active_sets
    }
    #[inline]
    pub fn qp_core(&self) -> Option<&SchurQpCore> {
        self.qp_core.as_ref()
    }
    #[inline]
    pub fn exact_hrep(&self) -> Option<&ExactHrepFallback> {
        self.exact_hrep.as_ref()
    }
    #[inline]
    pub fn audit_is_bad(&self) -> &[bool] {
        &self.audit_is_bad
    }
    #[inline]
    pub fn audit_summary(&self) -> (usize, usize) {
        (self.audit_n_polished, self.audit_n_bad)
    }

    /// Evaluate the saddle-polished law for region `r` using 106-bit EFT summation (for large-offset
    /// parameter frames so `ExplicitEvaluator` never overwrites polished laws with unpolished raw laws).
    pub fn eval_region_eft106(
        &self,
        r: usize,
        theta: &[f64],
        z_out: &mut [f64],
        ws: &mut IndexWorkspace,
        tier: CpuTier,
    ) -> bool {
        let tier = CpuTier::clamp_to_native(tier, CpuTier::active());
        if r >= self.domain.n_regions {
            return false;
        }
        let hs = self.hot.orig_to_slot[r];
        if hs != u32::MAX {
            self.hot.eval_law_eft106(hs as usize, theta, z_out);
            return true;
        }
        if let Some(eh) = self.exact_hrep.as_ref() {
            if eh.eval_law(
                self.domain.n,
                self.domain.p,
                r,
                theta,
                z_out,
                EvalPrecision::ExactEft106,
                tier,
            ) {
                return true;
            }
        }
        if let Some(qp) = self.qp_core.as_ref() {
            ws.ensure_dims_for_index(qp.n, qp.m, self.domain.p, true);
            let mut vl = [0u64; 2];
            let mut vs = [0u64; 2];
            qp.compute_ru(theta, &mut ws.ru, None, &mut vl, &mut vs, tier);
            let k = self.active_sets.decode(r, &mut ws.act);
            return qp.verify_active_set_candidate(
                theta,
                &ws.ru,
                None,
                &ws.act[..k],
                z_out,
                false,
                None,
                None,
                None,
                r as u32,
                tier,
            );
        }
        false
    }

    /// Exact runtime memory report (bytes across all retained tiers).
    pub fn memory_report(&self) -> IndexMemoryReport {
        let super_tree_bytes = self.super_tree.as_ref().map_or(0, SuperTree::memory_bytes);
        let hot_hrep_bytes = self.hot.hrep_bytes();
        let hot_law_bytes = self.hot.law_bytes();
        let exact_cold_hrep_bytes = self.exact_cold_f64.memory_bytes();
        let cold_hrep_i8_bytes = self.cold_i8.memory_bytes() + exact_cold_hrep_bytes;
        let full_hrep_bytes = 0;
        let rank1_forest_bytes = self
            .hot
            .rank1
            .as_ref()
            .map_or(0, Rank1LawForest::memory_bytes);
        let bvh_bytes = self.bvh.as_ref().map_or(0, KdopBvh::memory_bytes);
        let ohdd_bytes = self.ohdd.as_ref().map_or(0, TondelOhdd::memory_bytes);
        let active_sets_bytes = self.active_sets.memory_bytes();
        let qp_core_bytes = self.qp_core.as_ref().map_or(0, SchurQpCore::memory_bytes);
        let exact_hrep_fallback_bytes = self
            .exact_hrep
            .as_ref()
            .map_or(0, ExactHrepFallback::memory_bytes);
        let total_bytes = super_tree_bytes
            + hot_hrep_bytes
            + hot_law_bytes
            + cold_hrep_i8_bytes
            + bvh_bytes
            + ohdd_bytes
            + active_sets_bytes
            + qp_core_bytes
            + exact_hrep_fallback_bytes;
        let bytes_per_region = if self.domain.n_regions > 0 {
            total_bytes as f64 / self.domain.n_regions as f64
        } else {
            0.0
        };
        IndexMemoryReport {
            super_tree_bytes,
            hot_hrep_bytes,
            hot_law_bytes,
            cold_hrep_i8_bytes,
            exact_cold_hrep_bytes,
            full_hrep_bytes,
            rank1_forest_bytes,
            bvh_bytes,
            ohdd_bytes,
            active_sets_bytes,
            qp_core_bytes,
            exact_hrep_fallback_bytes,
            total_bytes,
            bytes_per_region,
        }
    }

    /// Static worst-case execution time bounds across all active search structures.
    pub fn wcet_bounds(&self) -> StaticWcetBounds {
        let nr = self.domain.n_regions;
        let (ohdd_max_depth, ohdd_max_leaf_size, ohdd_worst_case_dot_flops) =
            self.ohdd.as_ref().map_or((0, 0, 0), |o| {
                (
                    o.stats.max_depth,
                    o.stats.max_leaf_size,
                    o.stats.worst_case_dot_flops,
                )
            });
        StaticWcetBounds {
            mode: self.mode,
            n_regions: nr,
            p: self.domain.p,
            n: self.domain.n,
            m: self.domain.m,
            super_tree_max_depth: self.super_tree.as_ref().map_or(0, |s| s.max_super_depth),
            bvh_max_depth: self.bvh.as_ref().map_or(0, |b| b.max_depth),
            bvh_leaf_size: self.bvh.as_ref().map_or(0, |b| b.leaf_size),
            ohdd_max_depth,
            ohdd_max_leaf_size,
            ohdd_worst_case_dot_flops,
            max_active_set_size: self.active_sets.max_k,
            hot_regions: self.hot.k_hot,
            l3_hot_regions: self.hot.k_l3,
            cold_regions: nr.saturating_sub(self.hot.k_hot),
        }
    }

    /// Certify mathematically sound universal static WCET upper bounds ($\forall \theta \in \Theta$)
    /// via deterministic best-first spatial Branch-and-Bound with up to `max_splits` bisections.
    pub fn certify_static_wcet(&self, max_splits: usize) -> CertifiedStaticWcet {
        wcet_cert::certify_static_wcet(self, max_splits)
    }

    // -----------------------------------------------------------------------
    // Single-Query & Batched 12-Way AMAC Evaluation
    // -----------------------------------------------------------------------

    /// Size an [`IndexWorkspace`] strictly to what this index actually uses (`ru`/`ru_f`/`act`/
    /// `best_z` are allocated ONLY when `qp_core.is_some()` and `n_regions > 0`).
    #[inline]
    pub(crate) fn ensure_workspace_dims(&self, ws: &mut IndexWorkspace) {
        if self.domain.n_regions == 0 {
            return;
        }
        if let Some(qp) = self.qp_core.as_ref() {
            ws.ensure_dims_for_index(qp.n, qp.m, self.domain.p, true);
        } else {
            ws.ensure_dims_for_index(0, 0, self.domain.p, false);
        }
    }

    /// Allocate a reusable workspace sized for this index.
    pub fn make_workspace(&self) -> IndexWorkspace {
        let mut ws = IndexWorkspace::default();
        self.ensure_workspace_dims(&mut ws);
        if self.exact_cold_f64.enabled && self.super_tree.is_some() {
            ws.t1_seen.ensure_allocated();
            ws.t1_rejected.ensure_allocated();
        }
        ws
    }

    /// Evaluate a single parameter query `theta[..p]` writing `z_out[..n]` using auto-detected [`CpuTier`].
    #[inline]
    pub fn eval_into(
        &self,
        theta: &[f64],
        z_out: &mut [f64],
        ws: &mut IndexWorkspace,
    ) -> EvalResult {
        self.eval_into_with_tier(theta, z_out, ws, CpuTier::active())
    }

    /// Convenience single-query wrapper returning `(EvalResult, Vec<f64>)`.
    pub fn eval_single(&self, theta: &[f64]) -> (EvalResult, Vec<f64>) {
        if self.domain.n_regions == 0 || self.domain.n == 0 || self.domain.p == 0 {
            return (EvalResult::miss(), Vec::new());
        }
        let mut z = vec![0.0f64; self.domain.n];
        let mut ws = self.make_workspace();
        let res = self.eval_into(theta, &mut z, &mut ws);
        (res, z)
    }

    /// Evaluate a single query using an explicit [`CpuTier`] (enables bit-exact AVX2 vs Scalar tests).
    pub fn eval_into_with_tier(
        &self,
        theta: &[f64],
        z_out: &mut [f64],
        ws: &mut IndexWorkspace,
        tier: CpuTier,
    ) -> EvalResult {
        let tier = CpuTier::clamp_to_native(tier, CpuTier::active());
        let (n, p) = (self.domain.n, self.domain.p);
        if self.domain.n_regions == 0 || n == 0 || p == 0 || theta.len() < p || z_out.len() < n {
            if n > 0 && z_out.len() >= n {
                z_out[..n].fill(0.0);
            }
            return EvalResult::miss();
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if tier >= CpuTier::Avx2Fma
            && CpuTier::active() >= CpuTier::Avx2Fma
            && p <= 16
            && self.mode != IndexMode::TondelOhdd
            && self.super_tree.is_some()
        {
            let res = simd_index::eval_single_fast_avx2_entry(self, theta, z_out, ws, tier);
            if res.region_idx.is_none() {
                z_out[..n].fill(0.0);
            }
            return res;
        }

        if !self.domain.is_in_domain(theta, self.tol) {
            z_out[..n].fill(0.0);
            return EvalResult::miss();
        }
        self.ensure_workspace_dims(ws);
        if !self.domain.to_q_hat(theta, &mut ws.q_hat, &mut ws.q_f32) {
            z_out[..n].fill(0.0);
            return EvalResult::miss();
        }

        let res = if self.mode == IndexMode::TondelOhdd {
            self.eval_tondel_ohdd(theta, z_out, ws, tier)
        } else if let Some(st) = self.super_tree.as_ref() {
            let q_i16 = if st.use_i16 {
                simd_index::prep_super_q_i16(&ws.q_hat, tier)
            } else {
                [0i16; 8]
            };
            let leaf_id = st.route_q(&q_i16, &ws.q_f32, tier);
            self.eval_from_super_leaf(leaf_id, theta, &q_i16, z_out, ws, tier)
        } else {
            self.query_tier2_bvh(theta, z_out, ws, tier)
        };
        if res.region_idx.is_none() {
            z_out[..n].fill(0.0);
        }
        res
    }

    /// High-throughput `12-way AMAC` batched evaluation hiding L3/DRAM latency across 12 in-flight
    /// queries (falls back seamlessly to `eval_into_with_tier` for `TondelOhdd`, small tables, or `p > 16`).
    pub fn eval_batch_amac(&self, thetas: &[f64], z_all: &mut [f64], reg_out: Option<&mut [u32]>) {
        self.eval_batch_amac_with_tier(thetas, z_all, reg_out, CpuTier::active());
    }

    /// `12-way AMAC` batched evaluation with explicit [`CpuTier`].
    pub fn eval_batch_amac_with_tier(
        &self,
        thetas: &[f64],
        z_all: &mut [f64],
        mut reg_out: Option<&mut [u32]>,
        tier: CpuTier,
    ) {
        let tier = CpuTier::clamp_to_native(tier, CpuTier::active());
        let (n, p) = (self.domain.n, self.domain.p);
        if p == 0 || n == 0 {
            return;
        }
        let n_queries = thetas.len() / p;
        if self.domain.n_regions == 0 {
            if let Some(ro) = reg_out.as_deref_mut() {
                let len = n_queries.min(ro.len());
                ro[..len].fill(u32::MAX);
            }
            z_all.fill(0.0);
            return;
        }
        assert!(z_all.len() >= n_queries * n, "z_all too short");
        if let Some(ro) = reg_out.as_deref() {
            assert!(ro.len() >= n_queries, "reg_out too short");
        }

        let mut ws = self.make_workspace();
        let Some(st) = self.super_tree.as_ref() else {
            for q in 0..n_queries {
                let res = self.eval_into_with_tier(
                    &thetas[q * p..(q + 1) * p],
                    &mut z_all[q * n..(q + 1) * n],
                    &mut ws,
                    tier,
                );
                if let Some(ro) = reg_out.as_deref_mut() {
                    ro[q] = res.region_idx.map_or(u32::MAX, |r| r as u32);
                }
            }
            return;
        };

        if p > 16 || n_queries < 12 || self.mode == IndexMode::TondelOhdd {
            for q in 0..n_queries {
                let res = self.eval_into_with_tier(
                    &thetas[q * p..(q + 1) * p],
                    &mut z_all[q * n..(q + 1) * n],
                    &mut ws,
                    tier,
                );
                if let Some(ro) = reg_out.as_deref_mut() {
                    ro[q] = res.region_idx.map_or(u32::MAX, |r| r as u32);
                }
            }
            return;
        }

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if tier >= CpuTier::Avx2Fma
            && CpuTier::active() >= CpuTier::Avx2Fma
            && n_queries <= u32::MAX as usize
        {
            simd_index::eval_batch_amac12_avx2_entry(
                self,
                &thetas[..n_queries * p],
                z_all,
                reg_out,
                &mut ws,
                tier,
            );
            return;
        }

        const W: usize = 12;
        #[derive(Copy, Clone, PartialEq, Eq)]
        enum Stage {
            Empty,
            Node,
            Leaf,
            Eval,
        }
        #[derive(Copy, Clone)]
        struct Slot {
            q_idx: usize,
            id: u32,
            stage: Stage,
            valid: bool,
            q_hat: [f64; 16],
            q_f32: [f32; 16],
            q_i16: [i16; 8],
        }
        impl Default for Slot {
            fn default() -> Self {
                Self {
                    q_idx: 0,
                    id: u32::MAX,
                    stage: Stage::Empty,
                    valid: false,
                    q_hat: [0.0; 16],
                    q_f32: [0.0; 16],
                    q_i16: [0; 8],
                }
            }
        }

        let mut slots = [Slot::default(); W];
        let mut next_i = 0usize;
        let mut active = 0usize;

        let load_slot = |s: &mut Slot, next_i: &mut usize, active: &mut usize| {
            if *next_i >= n_queries {
                s.stage = Stage::Empty;
                return;
            }
            let q = *next_i;
            *next_i += 1;
            *active += 1;
            s.q_idx = q;
            let th = &thetas[q * p..(q + 1) * p];
            let valid = self.domain.is_in_domain(th, self.tol)
                && self
                    .domain
                    .to_q_hat(th, &mut s.q_hat[..p], &mut s.q_f32[..p]);
            s.valid = valid;
            if !valid {
                s.id = u32::MAX;
                s.stage = Stage::Eval;
                return;
            }
            if st.use_i16 {
                s.q_i16 = simd_index::prep_super_q_i16(&s.q_hat[..p], tier);
            }
            if st.root == u32::MAX {
                s.id = u32::MAX;
                s.stage = Stage::Eval;
            } else if (st.root & 0x8000_0000u32) != 0 {
                s.id = st.root & 0x7FFF_FFFFu32;
                s.stage = Stage::Leaf;
                st.prefetch_leaf(s.id as usize, tier);
            } else {
                s.id = st.root;
                s.stage = Stage::Node;
                st.prefetch_node(s.id as usize, tier);
            }
        };

        for s in &mut slots {
            load_slot(s, &mut next_i, &mut active);
        }

        while active > 0 {
            for s in &mut slots {
                match s.stage {
                    Stage::Empty => {}
                    Stage::Node => {
                        let (is_leaf, nxt) =
                            st.step_node(s.id as usize, &s.q_i16, &s.q_f32[..p], tier);
                        s.id = nxt;
                        if is_leaf {
                            s.stage = Stage::Leaf;
                            st.prefetch_leaf(nxt as usize, tier);
                        } else {
                            st.prefetch_node(nxt as usize, tier);
                        }
                    }
                    Stage::Leaf => {
                        let cands = &st.leaves8[s.id as usize].cand;
                        let c0 = cands[0];
                        if c0 != u32::MAX && (c0 & 0x8000_0000u32) == 0 {
                            self.hot.prefetch_hrep(c0 as usize, tier);
                            self.hot.prefetch_law(c0 as usize, tier);
                            let c1 = cands[1];
                            if c1 != u32::MAX && (c1 & 0x8000_0000u32) == 0 {
                                self.hot.prefetch_hrep(c1 as usize, tier);
                            }
                        }
                        s.stage = Stage::Eval;
                    }
                    Stage::Eval => {
                        let q = s.q_idx;
                        let res = if s.valid {
                            ws.q_hat[..p].copy_from_slice(&s.q_hat[..p]);
                            ws.q_f32[..p].copy_from_slice(&s.q_f32[..p]);
                            self.eval_from_super_leaf(
                                s.id,
                                &thetas[q * p..(q + 1) * p],
                                &s.q_i16,
                                &mut z_all[q * n..(q + 1) * n],
                                &mut ws,
                                tier,
                            )
                        } else {
                            EvalResult::miss()
                        };
                        if res.region_idx.is_none() {
                            z_all[q * n..(q + 1) * n].fill(0.0);
                        }
                        if let Some(ro) = reg_out.as_deref_mut() {
                            ro[q] = res.region_idx.map_or(u32::MAX, |r| r as u32);
                        }
                        active -= 1;
                        load_slot(s, &mut next_i, &mut active);
                    }
                }
            }
        }
    }

    /// Parallel multi-thread `12-way AMAC` batched evaluation via `std::thread::scope`.
    pub fn eval_batch_parallel(
        &self,
        thetas: &[f64],
        z_all: &mut [f64],
        reg_out: Option<&mut [u32]>,
        threads: usize,
    ) {
        let (n, p) = (self.domain.n, self.domain.p);
        if p == 0 || n == 0 {
            return;
        }
        let n_queries = thetas.len() / p;
        let (n_threads, chunk_q) = resolve_parallel_batch_plan(n_queries, threads);
        if n_threads <= 1 || n_queries < 256 {
            self.eval_batch_amac(thetas, z_all, reg_out);
            return;
        }
        let tier = CpuTier::active();
        let mut tasks = Vec::with_capacity(n_threads);
        let mut rem_z = z_all;
        let mut rem_r = reg_out;
        let mut q0 = 0usize;
        while q0 < n_queries {
            let take = chunk_q.min(n_queries - q0);
            let th_slice = &thetas[q0 * p..(q0 + take) * p];
            let (zh, zt) = rem_z.split_at_mut(take * n);
            let rh = match rem_r {
                Some(r_slice) => {
                    let (a, b) = r_slice.split_at_mut(take);
                    rem_r = Some(b);
                    Some(a)
                }
                None => None,
            };
            tasks.push((th_slice, zh, rh));
            rem_z = zt;
            q0 += take;
        }
        run_scoped_batch(tasks, |(th_s, z_s, r_s)| {
            self.eval_batch_amac_with_tier(th_s, z_s, r_s, tier);
        });
    }

    // -----------------------------------------------------------------------
    // Internal Verification & Tier Routing
    // -----------------------------------------------------------------------

    /// Check primary hot slots of `leaf_id`, returning `(hit_region, borderline_mask)` so cold scan
    /// NEVER re-screens provably-outside (`sc == 0`) hot slots!
    #[inline]
    fn check_leaf_primary_hot(
        &self,
        st: &SuperTree,
        leaf_id: usize,
        theta: &[f64],
        q_hat: &[f64],
        q_f32: &[f32],
        z_out: &mut [f64],
        tier: CpuTier,
    ) -> (Option<usize>, u8) {
        let cands = &st.leaves8[leaf_id].cand;
        let mut bmask = 0u8;
        for c in 0..8 {
            let e = cands[c];
            if e == u32::MAX || (e & 0x8000_0000u32) != 0 {
                break;
            }
            let slot = e as usize;
            if c == 0 {
                self.hot.prefetch_law(slot, tier);
            }
            if c + 1 < 8 {
                let e1 = cands[c + 1];
                if e1 != u32::MAX && (e1 & 0x8000_0000u32) == 0 {
                    self.hot.prefetch_hrep(e1 as usize, tier);
                }
            }
            let sc = self.hot.screen_hrep_3state(slot, q_hat, q_f32, tier);
            if sc == 1 {
                self.hot.eval_law(slot, theta, z_out, tier);
                return (Some(self.hot.orig_reg[slot] as usize), 0);
            }
            if sc == 2 {
                bmask |= 1u8 << c;
            }
        }
        (None, bmask)
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn check_leaf_hot_extras(
        &self,
        st: &SuperTree,
        leaf_id: usize,
        cap: usize,
        theta: &[f64],
        q_hat: &[f64],
        q_f32: &[f32],
        z_out: &mut [f64],
        mut hot_bdy: Option<(&mut [u32; TIER1_HOT_BDY_CAP], &mut usize)>,
        tier: CpuTier,
    ) -> Option<usize> {
        if st.leaf_extra_off.is_empty() || cap == 0 {
            return None;
        }
        let ex0 = st.leaf_extra_off[leaf_id] as usize;
        let hend = st.leaf_hot_end[leaf_id] as usize;
        let lim = hend.min(ex0.saturating_add(cap));
        let exr = &st.leaf_extra_regs;
        for ei in ex0..lim {
            if ei + 1 < lim {
                let nm = self.cold_i8.reg_meta[exr[ei + 1] as usize];
                if (nm & 0x8000_0000u32) != 0 {
                    self.hot.prefetch_hrep((nm & 0x7FFF_FFFFu32) as usize, tier);
                }
            }
            let cid = exr[ei] as usize;
            let hslot = (self.cold_i8.reg_meta[cid] & 0x7FFF_FFFFu32) as usize;
            if let Some((bdy, n_bdy)) = hot_bdy.as_mut() {
                let sc = self.hot.screen_hrep_3state(hslot, q_hat, q_f32, tier);
                if sc == 1 {
                    self.hot.eval_law(hslot, theta, z_out, tier);
                    return Some(cid);
                }
                if sc == 2 {
                    t1_hot_bdy_push(bdy, n_bdy, cid as u32);
                }
            } else if self.hot.check_hrep_strict(hslot, q_hat, q_f32, tier) {
                self.hot.eval_law(hslot, theta, z_out, tier);
                return Some(cid);
            }
        }
        None
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(crate) fn verify_exact_candidate(
        &self,
        r: usize,
        theta: &[f64],
        z_out: &mut [f64],
        ws: &mut IndexWorkspace,
        qstate: &mut QueryVerifyState,
        best_kkt: Option<&mut f64>,
        best_reg: Option<&mut u32>,
        use_f32_pf: bool,
        tier: CpuTier,
    ) -> bool {
        if let Some(qp) = self.qp_core.as_ref() {
            if !qstate.kkt_cache_ready {
                ws.kkt_cache.reset();
                qstate.kkt_cache_ready = true;
            }
            let k = if qp.well_conditioned_ru {
                if !qstate.ru_ready {
                    qp.compute_ru(
                        theta,
                        &mut ws.ru,
                        Some(&mut ws.ru_f),
                        &mut qstate.viol_loose,
                        &mut qstate.viol_strict,
                        tier,
                    );
                    qstate.ru_ready = true;
                }
                if !self
                    .active_sets
                    .pass_viol_bitmask(r, &qstate.viol_loose, &qstate.viol_strict)
                {
                    return false;
                }
                self.active_sets.decode(r, &mut ws.act)
            } else {
                // Ill-conditioned Schur core (`!well_conditioned_ru`): `k > 0` jumps directly to
                // `fast_saddle_verify` without reading `ws.ru`, so only compute `ru` when `k == 0`.
                let k = self.active_sets.decode(r, &mut ws.act);
                if k == 0 && !qstate.ru_ready {
                    qp.compute_ru(
                        theta,
                        &mut ws.ru,
                        Some(&mut ws.ru_f),
                        &mut qstate.viol_loose,
                        &mut qstate.viol_strict,
                        tier,
                    );
                    qstate.ru_ready = true;
                }
                k
            };
            let banach_hint = self.active_sets.banach_hint(r);
            let lu_banach_tier = self.active_sets.lu_banach_tier(r);
            return qp.verify_active_set_candidate_cached_with_tier(
                theta,
                &ws.ru,
                Some(&ws.ru_f),
                &ws.act[..k],
                z_out,
                use_f32_pf,
                best_kkt,
                Some(&mut ws.best_z),
                best_reg,
                r as u32,
                tier,
                &mut ws.kkt_cache,
                banach_hint,
                lu_banach_tier,
            );
        }
        if let Some(eh) = self.exact_hrep.as_ref() {
            let max_v = eh.region_max_violation(self.domain.p, r, &ws.q_hat);
            if max_v <= 0.0 {
                return eh.eval_law(
                    self.domain.n,
                    self.domain.p,
                    r,
                    theta,
                    z_out,
                    EvalPrecision::Fast53,
                    tier,
                );
            }
            if max_v <= self.tol && self.tol > 0.0 && self.tol.is_finite() {
                let (bk, br) = match (best_kkt, best_reg) {
                    (Some(k), Some(reg)) => (k, reg),
                    _ => (&mut qstate.best_kkt, &mut qstate.best_reg),
                };
                // Encode `0 < max_v <= self.tol` strictly monotonically into
                // `(0, 0.5 * INDEX_KKT_CERT_TOL]` so deferred boundary exits across
                // Tier-1, Tier-2 BVH, and Tondel-OHDD select the minimum-violation
                // candidate only when no strictly interior region (`max_v <= 0.0`) exists.
                let score = (max_v / self.tol) * (0.5 * preprocess::INDEX_KKT_CERT_TOL);
                if score < *bk || (score == *bk && (r as u32) < *br) {
                    let n = self.domain.n;
                    let p = self.domain.p;
                    let has_law = r
                        .checked_add(1)
                        .and_then(|r1| n.checked_mul(p).and_then(|np| r1.checked_mul(np)))
                        .is_some_and(|need_f| eh.f_z.len() >= need_f)
                        && r.checked_add(1)
                            .and_then(|r1| r1.checked_mul(n))
                            .is_some_and(|need_g| eh.g_z.len() >= need_g);
                    if has_law {
                        if ws.best_z.len() < n {
                            ws.best_z.resize(n, 0.0);
                        }
                        if eh.eval_law(
                            n,
                            p,
                            r,
                            theta,
                            &mut ws.best_z[..n],
                            EvalPrecision::Fast53,
                            tier,
                        ) {
                            *bk = score;
                            *br = r as u32;
                        }
                    }
                }
            }
        }
        false
    }

    fn eval_from_super_leaf(
        &self,
        leaf_id: u32,
        theta: &[f64],
        q_i16: &[i16; 8],
        z_out: &mut [f64],
        ws: &mut IndexWorkspace,
        tier: CpuTier,
    ) -> EvalResult {
        let st = self.super_tree.as_ref().expect("SuperTree present");
        let mut s0_bmask = 0u8;
        let mut s0_hot_bdy = [0u32; TIER1_HOT_BDY_CAP];
        let mut s0_n_bdy = 0usize;
        if leaf_id != u32::MAX {
            let (hit, bm) = self.check_leaf_primary_hot(
                st,
                leaf_id as usize,
                theta,
                &ws.q_hat,
                &ws.q_f32,
                z_out,
                tier,
            );
            if let Some(r) = hit {
                return EvalResult::hit(r, IndexHitTier::Tier1Hot);
            }
            s0_bmask = bm;
            let bdy_opt = if self.exact_cold_f64.enabled {
                Some((&mut s0_hot_bdy, &mut s0_n_bdy))
            } else {
                None
            };
            if let Some(r) = self.check_leaf_hot_extras(
                st,
                leaf_id as usize,
                self.s0_hot_extra_cap,
                theta,
                &ws.q_hat,
                &ws.q_f32,
                z_out,
                bdy_opt,
                tier,
            ) {
                return EvalResult::hit(r, IndexHitTier::Tier1Hot);
            }
        }
        self.eval_super_leaf_cold_path(
            leaf_id,
            s0_bmask,
            &s0_hot_bdy[..s0_n_bdy],
            theta,
            q_i16,
            z_out,
            ws,
            tier,
        )
    }

    /// Stage-2 batch exact `f64` H-rep MLP prefetch + ascending-`em` exact verification for a single
    /// Tier-1 SuperTree leaf's surviving cold/borderline candidates (scalar mirror of AVX2 path).
    #[allow(clippy::too_many_arguments)]
    fn flush_tier1_exact_surv_scalar(
        &self,
        surv_reg: &[u32],
        has_bvh: bool,
        theta: &[f64],
        q_l1_f64: f64,
        z_out: &mut [f64],
        ws: &mut IndexWorkspace,
        qstate: &mut QueryVerifyState,
        t1_defer_reg: &mut [u32; 32],
        t1_defer_viol: &mut [f64; 32],
        t1_n_defer: &mut usize,
        tier: CpuTier,
    ) -> Option<usize> {
        let nsurv = surv_reg.len();
        if nsurv == 0 {
            return None;
        }
        let p = self.domain.p;
        let exact = &self.exact_cold_f64;
        if nsurv > 1 {
            let mut surv_off = [0u32; 96];
            let mut surv_cnt = [0u16; 96];
            let ex_rcnt_len = exact.reg_cnt.len();
            let ex_roff_len = exact.reg_off.len();
            let ex_fids_len = exact.facet_ids.len();
            let ex_planes_len = exact.planes.len();
            let ex_stride = p + 1;
            for k in 0..nsurv {
                let r = surv_reg[k] as usize;
                if r < ex_rcnt_len && r < ex_roff_len {
                    let cnt = exact.reg_cnt[r];
                    let off = exact.reg_off[r];
                    surv_cnt[k] = cnt;
                    surv_off[k] = off;
                    if cnt > 0 && (off as usize) < ex_fids_len {
                        simd_index::prefetch_t0(&exact.facet_ids, off as usize, tier);
                    }
                }
            }
            for k in 0..nsurv {
                let cnt = surv_cnt[k] as usize;
                if cnt > 0 {
                    let off = surv_off[k] as usize;
                    if off < ex_fids_len {
                        let pid0 = (exact.facet_ids[off] & 0x7FFF_FFFFu32) as usize;
                        let p_off0 = pid0.saturating_mul(ex_stride);
                        if p_off0 < ex_planes_len {
                            simd_index::prefetch_t0(&exact.planes, p_off0, tier);
                        }
                    }
                    if cnt > 1 && off.saturating_add(1) < ex_fids_len {
                        let pid1 = (exact.facet_ids[off + 1] & 0x7FFF_FFFFu32) as usize;
                        let p_off1 = pid1.saturating_mul(ex_stride);
                        if p_off1 < ex_planes_len {
                            simd_index::prefetch_t0(&exact.planes, p_off1, tier);
                        }
                    }
                }
            }
        }

        let mut immed_reg = [0u32; 96];
        let mut immed_key = [0.0f64; 96];
        let mut n_immed = 0usize;
        for &r_u32 in surv_reg {
            let r = r_u32 as usize;
            let em = exact.margin_region(r, &ws.q_hat[..p], q_l1_f64);
            if em == f64::INFINITY {
                ws.t1_rejected.insert(r_u32);
                continue;
            }
            if em > EXACT_IMMED_EPS {
                if *t1_n_defer < 32 {
                    t1_defer_reg[*t1_n_defer] = r_u32;
                    t1_defer_viol[*t1_n_defer] = em;
                    *t1_n_defer += 1;
                    continue;
                }
                if has_bvh {
                    let mut worst_i = 0usize;
                    let mut worst_v = t1_defer_viol[0];
                    for di in 1..32 {
                        let dv = t1_defer_viol[di];
                        if dv > worst_v {
                            worst_v = dv;
                            worst_i = di;
                        }
                    }
                    if em < worst_v {
                        t1_defer_reg[worst_i] = r_u32;
                        t1_defer_viol[worst_i] = em;
                    }
                    continue;
                }
            }
            let sort_key = if em == f64::NEG_INFINITY {
                EXACT_IMMED_EPS
            } else if em.is_nan() {
                f64::MAX
            } else {
                em
            };
            immed_reg[n_immed] = r_u32;
            immed_key[n_immed] = sort_key;
            n_immed += 1;
        }
        for i in 1..n_immed {
            let vr = immed_reg[i];
            let vk = immed_key[i];
            let mut j = i;
            while j > 0 && immed_key[j - 1] > vk {
                immed_reg[j] = immed_reg[j - 1];
                immed_key[j] = immed_key[j - 1];
                j -= 1;
            }
            immed_reg[j] = vr;
            immed_key[j] = vk;
        }
        let mut best_kkt = qstate.best_kkt;
        let mut best_reg = qstate.best_reg;
        for &r_u32 in &immed_reg[..n_immed] {
            let r = r_u32 as usize;
            if self.verify_exact_candidate(
                r,
                theta,
                z_out,
                ws,
                qstate,
                Some(&mut best_kkt),
                Some(&mut best_reg),
                true,
                tier,
            ) {
                return Some(r);
            }
            ws.t1_rejected.insert(r_u32);
        }
        qstate.best_kkt = best_kkt;
        qstate.best_reg = best_reg;
        None
    }

    /// Two-stage MLP cold + borderline-hot scan for a single Tier-1 SuperTree leaf when
    /// `exact_cold_f64.enabled` is `true` (scalar mirror of AVX2 path).
    #[allow(clippy::too_many_arguments)]
    fn scan_leaf_cold_exact_scalar(
        &self,
        st: &SuperTree,
        lid: usize,
        bmask: u8,
        cold_cap: usize,
        hot_bdy: &[u32],
        has_bvh: bool,
        theta: &[f64],
        q_l1_f64: f64,
        z_out: &mut [f64],
        ws: &mut IndexWorkspace,
        qstate: &mut QueryVerifyState,
        t1_defer_reg: &mut [u32; 32],
        t1_defer_viol: &mut [f64; 32],
        t1_n_defer: &mut usize,
        tier: CpuTier,
    ) -> Option<usize> {
        const SURV_CAP: usize = 96;
        let exact = &self.exact_cold_f64;
        let ex_rcnt_len = exact.reg_cnt.len();
        let ex_roff_len = exact.reg_off.len();
        let mut surv_reg = [0u32; SURV_CAP];
        let mut nsurv = 0usize;

        let cands = &st.leaves8[lid].cand;
        for (c, &e) in cands.iter().enumerate() {
            if e == u32::MAX {
                break;
            }
            let (cid, screen_cold) = if (e & 0x8000_0000u32) != 0 {
                ((e & 0x7FFF_FFFFu32) as usize, true)
            } else if (bmask & (1u8 << c)) != 0 {
                (self.hot.orig_reg[e as usize] as usize, false)
            } else {
                continue;
            };
            if !ws.t1_seen.insert_new(cid as u32) {
                continue;
            }
            if screen_cold {
                let mval = self.cold_i8.reg_meta[cid];
                if (mval & 0x8000_0000u32) == 0
                    && self.cold_i8.enabled
                    && !self.cold_i8.pass_single(cid, mval, &ws.q_hat, tier)
                {
                    continue;
                }
            }
            surv_reg[nsurv] = cid as u32;
            nsurv += 1;
            if cid < ex_rcnt_len && cid < ex_roff_len {
                simd_index::prefetch_t0(&exact.reg_cnt, cid, tier);
                simd_index::prefetch_t0(&exact.reg_off, cid, tier);
            }
        }

        for &cid_u32 in hot_bdy {
            if !ws.t1_seen.insert_new(cid_u32) {
                continue;
            }
            let cid = cid_u32 as usize;
            surv_reg[nsurv] = cid_u32;
            nsurv += 1;
            if cid < ex_rcnt_len && cid < ex_roff_len {
                simd_index::prefetch_t0(&exact.reg_cnt, cid, tier);
                simd_index::prefetch_t0(&exact.reg_off, cid, tier);
            }
        }

        if !st.leaf_extra_off.is_empty() && cold_cap > 0 {
            let c0 = st.leaf_hot_end[lid] as usize;
            let c1 = st.leaf_extra_off[lid + 1] as usize;
            let lim = c1.min(c0.saturating_add(cold_cap));
            let exr = &st.leaf_extra_regs;
            let cold_enabled = self.cold_i8.enabled;
            let chunk_len = self.cold_i8.reg_chunk_u16.len();
            if c0 < lim {
                for &pc_u32 in &exr[c0..lim.min(c0.saturating_add(4))] {
                    let pc = pc_u32 as usize;
                    simd_index::prefetch_t0(&self.cold_i8.reg_meta, pc, tier);
                    if cold_enabled && pc < chunk_len {
                        simd_index::prefetch_t0(&self.cold_i8.reg_chunk_u16, pc, tier);
                    }
                }
            }
            for ei in c0..lim {
                if ei + 4 < lim {
                    let pc = exr[ei + 4] as usize;
                    simd_index::prefetch_t0(&self.cold_i8.reg_meta, pc, tier);
                    if cold_enabled && pc < chunk_len {
                        simd_index::prefetch_t0(&self.cold_i8.reg_chunk_u16, pc, tier);
                    }
                }
                if ei + 2 < lim && cold_enabled {
                    let nc = exr[ei + 2] as usize;
                    self.cold_i8
                        .prefetch_cold_block_only(self.cold_i8.reg_meta[nc], tier);
                }
                let cid_u32 = exr[ei];
                if !ws.t1_seen.insert_new(cid_u32) {
                    continue;
                }
                let cid = cid_u32 as usize;
                if cold_enabled {
                    let mval = self.cold_i8.reg_meta[cid];
                    if (mval & 0x8000_0000u32) == 0
                        && !self.cold_i8.pass_single(cid, mval, &ws.q_hat, tier)
                    {
                        continue;
                    }
                }
                surv_reg[nsurv] = cid_u32;
                nsurv += 1;
                if cid < ex_rcnt_len && cid < ex_roff_len {
                    simd_index::prefetch_t0(&exact.reg_cnt, cid, tier);
                    simd_index::prefetch_t0(&exact.reg_off, cid, tier);
                }
                if nsurv == SURV_CAP {
                    if let Some(hit) = self.flush_tier1_exact_surv_scalar(
                        &surv_reg[..nsurv],
                        has_bvh,
                        theta,
                        q_l1_f64,
                        z_out,
                        ws,
                        qstate,
                        t1_defer_reg,
                        t1_defer_viol,
                        t1_n_defer,
                        tier,
                    ) {
                        return Some(hit);
                    }
                    nsurv = 0;
                }
            }
        }

        self.flush_tier1_exact_surv_scalar(
            &surv_reg[..nsurv],
            has_bvh,
            theta,
            q_l1_f64,
            z_out,
            ws,
            qstate,
            t1_defer_reg,
            t1_defer_viol,
            t1_n_defer,
            tier,
        )
    }

    /// Outlined `MaxSpeed` (`exact_cold_f64.enabled`) scalar cold-miss path so `ParetoSlim` /
    /// `UltraSlim` cold calls keep a compact stack frame with zero `T1RejectedSet` / `seen` overhead.
    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn eval_super_leaf_cold_path_exact(
        &self,
        leaf_id: u32,
        s0_bmask: u8,
        s0_hot_bdy: &[u32],
        theta: &[f64],
        q_i16: &[i16; 8],
        z_out: &mut [f64],
        ws: &mut IndexWorkspace,
        tier: CpuTier,
    ) -> EvalResult {
        let st = self.super_tree.as_ref().expect("SuperTree present");
        let has_bvh = self
            .bvh
            .as_ref()
            .is_some_and(|b| b.root != kdop_bvh::EMPTY_CHILD);
        let mut qstate = QueryVerifyState::new();
        let q_l1_f64: f64 = ws.q_hat[..self.domain.p].iter().map(|v| v.abs()).sum();
        ws.t1_seen.reset();
        ws.t1_rejected.reset();
        let mut t1_defer_reg = [0u32; 32];
        let mut t1_defer_viol = [0.0f64; 32];
        let mut t1_n_defer = 0usize;

        // Step 1 (`MaxSpeed`): scan primary leaf `s0` cold + borderline hot FIRST so `s0`
        // cold hits skip `find_neighbor_leaves` and all neighbor hot scans completely.
        if leaf_id != u32::MAX {
            if let Some(r) = self.scan_leaf_cold_exact_scalar(
                st,
                leaf_id as usize,
                s0_bmask,
                self.s0_cold_extra_cap,
                s0_hot_bdy,
                has_bvh,
                theta,
                q_l1_f64,
                z_out,
                ws,
                &mut qstate,
                &mut t1_defer_reg,
                &mut t1_defer_viol,
                &mut t1_n_defer,
                tier,
            ) {
                return EvalResult::hit(r, IndexHitTier::Tier1ColdOrNeighbor);
            }
        }

        // Step 2: interleaved per-neighbor `hot -> cold` scan with immediate early exit.
        let mut nbr_lids = [u32::MAX; 8];
        let nn = if self.neighbor_flips > 0 && leaf_id != u32::MAX {
            st.find_neighbor_leaves(
                leaf_id,
                q_i16,
                &ws.q_f32,
                self.neighbor_flips,
                &mut nbr_lids,
                tier,
            )
        } else {
            0
        };

        let mut nl_hot_bdy = [0u32; TIER1_HOT_BDY_CAP];
        for &nl_u32 in &nbr_lids[..nn] {
            let nl = nl_u32 as usize;
            let (hit, bm) =
                self.check_leaf_primary_hot(st, nl, theta, &ws.q_hat, &ws.q_f32, z_out, tier);
            if let Some(r) = hit {
                return EvalResult::hit(r, IndexHitTier::Tier1ColdOrNeighbor);
            }
            let mut nl_n_bdy = 0usize;
            if let Some(r) = self.check_leaf_hot_extras(
                st,
                nl,
                self.nbr_hot_extra_cap,
                theta,
                &ws.q_hat,
                &ws.q_f32,
                z_out,
                Some((&mut nl_hot_bdy, &mut nl_n_bdy)),
                tier,
            ) {
                return EvalResult::hit(r, IndexHitTier::Tier1ColdOrNeighbor);
            }
            if let Some(r) = self.scan_leaf_cold_exact_scalar(
                st,
                nl,
                bm,
                self.nbr_cold_extra_cap,
                &nl_hot_bdy[..nl_n_bdy],
                has_bvh,
                theta,
                q_l1_f64,
                z_out,
                ws,
                &mut qstate,
                &mut t1_defer_reg,
                &mut t1_defer_viol,
                &mut t1_n_defer,
                tier,
            ) {
                return EvalResult::hit(r, IndexHitTier::Tier1ColdOrNeighbor);
            }
        }

        // Step 3: after all `s0` + neighbor strict-interior scans miss, verify tightest
        // deferred borderline candidates (up to 8 when BVH is present; all otherwise) in
        // ascending-`em` order BEFORE entering Tier-2 BVH (0 WCET increase).
        if t1_n_defer > 0 {
            for i in 1..t1_n_defer {
                let vr = t1_defer_reg[i];
                let vv = t1_defer_viol[i];
                let mut j = i;
                while j > 0 && t1_defer_viol[j - 1] > vv {
                    t1_defer_reg[j] = t1_defer_reg[j - 1];
                    t1_defer_viol[j] = t1_defer_viol[j - 1];
                    j -= 1;
                }
                t1_defer_reg[j] = vr;
                t1_defer_viol[j] = vv;
            }
            let defer_lim = if has_bvh {
                t1_n_defer.min(8)
            } else {
                t1_n_defer
            };
            let mut best_kkt = qstate.best_kkt;
            let mut best_reg = qstate.best_reg;
            for &r_u32 in &t1_defer_reg[..defer_lim] {
                let r = r_u32 as usize;
                if self.verify_exact_candidate(
                    r,
                    theta,
                    z_out,
                    ws,
                    &mut qstate,
                    Some(&mut best_kkt),
                    Some(&mut best_reg),
                    true,
                    tier,
                ) {
                    return EvalResult::hit(r, IndexHitTier::Tier1ColdOrNeighbor);
                }
                ws.t1_rejected.insert(r_u32);
            }
            qstate.best_kkt = best_kkt;
            qstate.best_reg = best_reg;
        }
        if has_bvh {
            return self.query_tier2_bvh_with_state(theta, z_out, ws, &mut qstate, true, tier);
        }
        if qstate.best_reg != u32::MAX && qstate.best_kkt <= preprocess::INDEX_KKT_CERT_TOL {
            z_out[..self.domain.n].copy_from_slice(&ws.best_z[..self.domain.n]);
            return EvalResult::hit(qstate.best_reg as usize, IndexHitTier::Tier1ColdOrNeighbor);
        }
        EvalResult::miss()
    }

    /// Cold miss continuation after primary leaf Tier-1 hot miss (scalar reference path).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn eval_super_leaf_cold_path(
        &self,
        leaf_id: u32,
        s0_bmask: u8,
        s0_hot_bdy: &[u32],
        theta: &[f64],
        q_i16: &[i16; 8],
        z_out: &mut [f64],
        ws: &mut IndexWorkspace,
        tier: CpuTier,
    ) -> EvalResult {
        if self.exact_cold_f64.enabled {
            return self.eval_super_leaf_cold_path_exact(
                leaf_id, s0_bmask, s0_hot_bdy, theta, q_i16, z_out, ws, tier,
            );
        }

        let st = self.super_tree.as_ref().expect("SuperTree present");
        let mut qstate = QueryVerifyState::new();

        // `!exact_cold_f64.enabled` (`ParetoSlim` / `UltraSlim`): preserve exact original order
        // (all neighbor hots before cold scans) while forwarding `qstate` into Tier-2 BVH.
        let mut nbr_lids = [u32::MAX; 8];
        let mut nbr_bmasks = [0u8; 8];
        let nn = if self.neighbor_flips > 0 && leaf_id != u32::MAX {
            st.find_neighbor_leaves(
                leaf_id,
                q_i16,
                &ws.q_f32,
                self.neighbor_flips,
                &mut nbr_lids,
                tier,
            )
        } else {
            0
        };

        for ni in 0..nn {
            let nl = nbr_lids[ni] as usize;
            let (hit, bm) =
                self.check_leaf_primary_hot(st, nl, theta, &ws.q_hat, &ws.q_f32, z_out, tier);
            if let Some(r) = hit {
                return EvalResult::hit(r, IndexHitTier::Tier1ColdOrNeighbor);
            }
            nbr_bmasks[ni] = bm;
            if let Some(r) = self.check_leaf_hot_extras(
                st,
                nl,
                self.nbr_hot_extra_cap,
                theta,
                &ws.q_hat,
                &ws.q_f32,
                z_out,
                None,
                tier,
            ) {
                return EvalResult::hit(r, IndexHitTier::Tier1ColdOrNeighbor);
            }
        }

        let mut test_cold_cid = |cid: usize, screen_cold: bool, ws: &mut IndexWorkspace| -> bool {
            if screen_cold {
                let mval = self.cold_i8.reg_meta[cid];
                if (mval & 0x8000_0000u32) == 0
                    && self.cold_i8.enabled
                    && !self.cold_i8.pass_single(cid, mval, &ws.q_hat, tier)
                {
                    return false;
                }
            }
            self.verify_exact_candidate(cid, theta, z_out, ws, &mut qstate, None, None, true, tier)
        };

        let mut scan_leaf_cold = |lid: usize,
                                  bmask: u8,
                                  cold_cap: usize,
                                  ws: &mut IndexWorkspace|
         -> Option<usize> {
            let cands = &st.leaves8[lid].cand;
            for (c, &e) in cands.iter().enumerate() {
                if e == u32::MAX {
                    break;
                }
                if (e & 0x8000_0000u32) != 0 {
                    let cid = (e & 0x7FFF_FFFFu32) as usize;
                    if test_cold_cid(cid, true, ws) {
                        return Some(cid);
                    }
                } else if (bmask & (1u8 << c)) != 0 {
                    let cid = self.hot.orig_reg[e as usize] as usize;
                    if test_cold_cid(cid, false, ws) {
                        return Some(cid);
                    }
                }
            }
            if !st.leaf_extra_off.is_empty() && cold_cap > 0 {
                let c0 = st.leaf_hot_end[lid] as usize;
                let c1 = st.leaf_extra_off[lid + 1] as usize;
                let lim = c1.min(c0.saturating_add(cold_cap));
                let exr = &st.leaf_extra_regs;
                for ei in c0..lim {
                    if ei + 2 < lim {
                        simd_index::prefetch_t0(&self.cold_i8.reg_meta, exr[ei + 2] as usize, tier);
                    }
                    if ei + 1 < lim {
                        let nc = exr[ei + 1] as usize;
                        self.cold_i8
                            .prefetch_cold(nc, self.cold_i8.reg_meta[nc], tier);
                    }
                    let cid = exr[ei] as usize;
                    if test_cold_cid(cid, true, ws) {
                        return Some(cid);
                    }
                }
            }
            None
        };

        if leaf_id != u32::MAX {
            if let Some(r) = scan_leaf_cold(leaf_id as usize, s0_bmask, self.s0_cold_extra_cap, ws)
            {
                return EvalResult::hit(r, IndexHitTier::Tier1ColdOrNeighbor);
            }
        }
        for ni in 0..nn {
            if let Some(r) = scan_leaf_cold(
                nbr_lids[ni] as usize,
                nbr_bmasks[ni],
                self.nbr_cold_extra_cap,
                ws,
            ) {
                return EvalResult::hit(r, IndexHitTier::Tier1ColdOrNeighbor);
            }
        }

        self.query_tier2_bvh_with_state(theta, z_out, ws, &mut qstate, false, tier)
    }

    fn query_tier2_bvh(
        &self,
        theta: &[f64],
        z_out: &mut [f64],
        ws: &mut IndexWorkspace,
        tier: CpuTier,
    ) -> EvalResult {
        let mut qstate = QueryVerifyState::new();
        self.query_tier2_bvh_with_state(theta, z_out, ws, &mut qstate, false, tier)
    }

    fn query_tier2_bvh_with_state(
        &self,
        theta: &[f64],
        z_out: &mut [f64],
        ws: &mut IndexWorkspace,
        qstate: &mut QueryVerifyState,
        use_t1_rejected: bool,
        tier: CpuTier,
    ) -> EvalResult {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if tier >= CpuTier::Avx2Fma && CpuTier::active() >= CpuTier::Avx2Fma {
            return simd_index::query_tier2_bvh_avx2_entry_with_state(
                self,
                theta,
                z_out,
                ws,
                qstate,
                use_t1_rejected,
                tier,
            );
        }
        self.query_tier2_bvh_scalar_fallback_with_state(
            theta,
            z_out,
            ws,
            qstate,
            use_t1_rejected,
            tier,
        )
    }

    pub(crate) fn query_tier2_bvh_scalar_fallback_with_state(
        &self,
        theta: &[f64],
        z_out: &mut [f64],
        ws: &mut IndexWorkspace,
        qstate: &mut QueryVerifyState,
        use_t1_rejected: bool,
        tier: CpuTier,
    ) -> EvalResult {
        let Some(bvh) = self.bvh.as_ref() else {
            if qstate.best_reg != u32::MAX && qstate.best_kkt <= preprocess::INDEX_KKT_CERT_TOL {
                z_out[..self.domain.n].copy_from_slice(&ws.best_z[..self.domain.n]);
                return EvalResult::hit(
                    qstate.best_reg as usize,
                    IndexHitTier::Tier1ColdOrNeighbor,
                );
            }
            return EvalResult::miss();
        };
        let p = self.domain.p;
        let mut best_kkt = qstate.best_kkt;
        let mut best_reg = qstate.best_reg;
        let mut q_hat_stack = [0.0f64; 64];
        let mut q_hat_heap = Vec::new();
        let q_hat_slice: &[f64] = if p <= 64 {
            q_hat_stack[..p].copy_from_slice(&ws.q_hat[..p]);
            &q_hat_stack[..p]
        } else {
            q_hat_heap.extend_from_slice(&ws.q_hat[..p]);
            &q_hat_heap[..p]
        };
        let mut q_l1 = 0.0f32;
        let mut q_l1_f64 = 0.0f64;
        for j in 0..p {
            q_l1 += ws.q_f32[j].abs();
            q_l1_f64 += q_hat_slice[j].abs();
        }
        if !q_l1.is_finite() || !q_l1_f64.is_finite() {
            if best_reg != u32::MAX && best_kkt <= preprocess::INDEX_KKT_CERT_TOL {
                z_out[..self.domain.n].copy_from_slice(&ws.best_z[..self.domain.n]);
                return EvalResult::hit(best_reg as usize, IndexHitTier::Tier2Bvh);
            }
            return EvalResult::miss();
        }

        let mut defer_reg = [0u32; 64];
        let mut defer_viol = [0.0f64; 64];
        let mut n_defer = 0usize;
        let mut leaves_scanned = 0usize;
        let mut t2_rej = [0u32; 64];
        let mut t2_n_rej = 0usize;

        let hit = bvh.visit_leaves(q_hat_slice, tier, |regs, lis| {
            leaves_scanned += 1;
            let mut cached_cid = u32::MAX;
            let mut err_a = 0.0f32;
            let npass = regs.len();

            for i in 0..npass {
                let r_u32 = regs[i];
                if use_t1_rejected {
                    if ws.t1_rejected.contains(r_u32) {
                        continue;
                    }
                } else if t2_n_rej > 0 && t2_rej[..t2_n_rej].contains(&r_u32) {
                    continue;
                }
                let r = r_u32 as usize;
                if i + 2 < npass {
                    simd_index::prefetch_t0(&self.cold_i8.reg_meta, regs[i + 2] as usize, tier);
                }
                if i + 1 < npass {
                    let nr_id = regs[i + 1] as usize;
                    let nm = self.cold_i8.reg_meta[nr_id];
                    if (nm & 0x8000_0000u32) != 0 {
                        self.hot.prefetch_hrep((nm & 0x7FFF_FFFFu32) as usize, tier);
                    } else {
                        self.cold_i8.prefetch_cold_block_only(nm, tier);
                    }
                }

                let mval = self.cold_i8.reg_meta[r];
                let mut cold_mv = -1.0f32;
                if (mval & 0x8000_0000u32) != 0 {
                    let hslot = (mval & 0x7FFF_FFFFu32) as usize;
                    let sc = self
                        .hot
                        .screen_hrep_3state(hslot, &ws.q_hat, &ws.q_f32, tier);
                    if sc == 1 {
                        self.hot.eval_law(hslot, theta, z_out, tier);
                        return Some(r);
                    }
                    if sc == 0 {
                        continue;
                    }
                } else if self.cold_i8.enabled {
                    let cid = lis[i] >> self.cold_i8.chunk_shift;
                    if cid != cached_cid {
                        cached_cid = cid;
                        let cc =
                            &self.cold_i8.chunk_centers[cid as usize * p..(cid as usize + 1) * p];
                        let inv127 = 1.0f32 / 127.0f32;
                        let mut dq_l1 = 0.0f32;
                        for j in 0..p {
                            let d = (ws.q_hat[j] as f32) - cc[j];
                            dq_l1 += d.abs();
                            ws.dq_scaled[j] = d * inv127;
                        }
                        err_a = cold_i8_err_a(p, dq_l1, q_l1, self.cold_i8.tol);
                    }
                    cold_mv = self
                        .cold_i8
                        .margin_with_dq(mval, &ws.dq_scaled[..p], err_a, tier);
                    if !(cold_mv < f32::INFINITY) {
                        continue;
                    }
                }
                if self.exact_cold_f64.enabled {
                    let em = self.exact_cold_f64.margin_region(r, q_hat_slice, q_l1_f64);
                    if em == f64::INFINITY {
                        continue;
                    }
                    if em > EXACT_IMMED_EPS && n_defer < 64 {
                        defer_reg[n_defer] = r_u32;
                        defer_viol[n_defer] = em;
                        n_defer += 1;
                        continue;
                    }
                    if em == f64::NEG_INFINITY && cold_mv > 0.0 && n_defer < 64 {
                        defer_reg[n_defer] = r_u32;
                        defer_viol[n_defer] = (cold_mv as f64) + 1.0;
                        n_defer += 1;
                        continue;
                    }
                } else if cold_mv > 0.0 && n_defer < 64 {
                    defer_reg[n_defer] = r_u32;
                    defer_viol[n_defer] = (cold_mv as f64) + 1.0;
                    n_defer += 1;
                    continue;
                }

                if self.verify_exact_candidate(
                    r,
                    theta,
                    z_out,
                    ws,
                    qstate,
                    Some(&mut best_kkt),
                    Some(&mut best_reg),
                    true,
                    tier,
                ) {
                    return Some(r);
                }
            }

            // Progressive borderline early verification every 16 visited non-empty leaves.
            if n_defer > 0 && leaves_scanned.is_multiple_of(16) {
                for i in 1..n_defer {
                    let vr = defer_reg[i];
                    let vv = defer_viol[i];
                    let mut j = i;
                    while j > 0 && defer_viol[j - 1] > vv {
                        defer_reg[j] = defer_reg[j - 1];
                        defer_viol[j] = defer_viol[j - 1];
                        j -= 1;
                    }
                    defer_reg[j] = vr;
                    defer_viol[j] = vv;
                }
                for &r_u32 in &defer_reg[..n_defer] {
                    let r = r_u32 as usize;
                    if self.verify_exact_candidate(
                        r,
                        theta,
                        z_out,
                        ws,
                        qstate,
                        Some(&mut best_kkt),
                        Some(&mut best_reg),
                        true,
                        tier,
                    ) {
                        return Some(r);
                    }
                    if use_t1_rejected {
                        ws.t1_rejected.insert(r_u32);
                    } else if t2_n_rej < t2_rej.len() {
                        t2_rej[t2_n_rej] = r_u32;
                        t2_n_rej += 1;
                    }
                }
                n_defer = 0;
            }
            None
        });

        if let Some(r) = hit {
            return EvalResult::hit(r, IndexHitTier::Tier2Bvh);
        }
        if n_defer > 0 {
            for i in 1..n_defer {
                let vr = defer_reg[i];
                let vv = defer_viol[i];
                let mut j = i;
                while j > 0 && defer_viol[j - 1] > vv {
                    defer_reg[j] = defer_reg[j - 1];
                    defer_viol[j] = defer_viol[j - 1];
                    j -= 1;
                }
                defer_reg[j] = vr;
                defer_viol[j] = vv;
            }
            for &r_u32 in &defer_reg[..n_defer] {
                let r = r_u32 as usize;
                if self.verify_exact_candidate(
                    r,
                    theta,
                    z_out,
                    ws,
                    qstate,
                    Some(&mut best_kkt),
                    Some(&mut best_reg),
                    true,
                    tier,
                ) {
                    return EvalResult::hit(r, IndexHitTier::Tier2Bvh);
                }
            }
        }
        qstate.best_kkt = best_kkt;
        qstate.best_reg = best_reg;
        if best_reg != u32::MAX && best_kkt <= preprocess::INDEX_KKT_CERT_TOL {
            z_out[..self.domain.n].copy_from_slice(&ws.best_z[..self.domain.n]);
            return EvalResult::hit(best_reg as usize, IndexHitTier::Tier2Bvh);
        }
        EvalResult::miss()
    }

    fn eval_tondel_ohdd(
        &self,
        theta: &[f64],
        z_out: &mut [f64],
        ws: &mut IndexWorkspace,
        tier: CpuTier,
    ) -> EvalResult {
        let Some(ohdd) = self.ohdd.as_ref() else {
            return self.query_tier2_bvh(theta, z_out, ws, tier);
        };
        let p = self.domain.p;
        let mut q_hat_stack = [0.0f64; 64];
        let mut q_hat_heap = Vec::new();
        let q_hat_slice: &[f64] = if p <= 64 {
            q_hat_stack[..p].copy_from_slice(&ws.q_hat[..p]);
            &q_hat_stack[..p]
        } else {
            q_hat_heap.extend_from_slice(&ws.q_hat[..p]);
            &q_hat_heap[..p]
        };
        let mut qstate = QueryVerifyState::new();
        let mut best_kkt = f64::INFINITY;
        let mut best_reg = u32::MAX;

        let hit = ohdd.visit_leaves(q_hat_slice, None, |regs| {
            for &r_u32 in regs {
                let r = r_u32 as usize;
                let hs = self.hot.orig_to_slot[r];
                if hs != u32::MAX {
                    let sc = self
                        .hot
                        .screen_hrep_3state(hs as usize, &ws.q_hat, &ws.q_f32, tier);
                    if sc == 1 {
                        self.hot.eval_law(hs as usize, theta, z_out, tier);
                        return Some(r);
                    }
                    if sc == 0 {
                        continue;
                    }
                }
                if self.verify_exact_candidate(
                    r,
                    theta,
                    z_out,
                    ws,
                    &mut qstate,
                    Some(&mut best_kkt),
                    Some(&mut best_reg),
                    true,
                    tier,
                ) {
                    return Some(r);
                }
            }
            None
        });

        if let Some(r) = hit {
            return EvalResult::hit(r, IndexHitTier::TondelOhdd);
        }
        if best_reg != u32::MAX && best_kkt <= preprocess::INDEX_KKT_CERT_TOL {
            if self.qp_core.is_some() || self.bvh.is_none() {
                z_out[..self.domain.n].copy_from_slice(&ws.best_z[..self.domain.n]);
                return EvalResult::hit(best_reg as usize, IndexHitTier::TondelOhdd);
            }
            qstate.best_kkt = best_kkt;
            qstate.best_reg = best_reg;
        }
        if self.bvh.is_some() {
            return self.query_tier2_bvh_with_state(theta, z_out, ws, &mut qstate, false, tier);
        }
        EvalResult::miss()
    }
}

/// Fast parallel offline probe labeling using optional bootstrap `SuperTree` + `KdopBvh`
/// + exact centered halfspace test.
fn label_offline_probes_parallel(
    centered: &CenteredHalfspaces,
    bvh: &KdopBvh,
    boot_st: Option<&SuperTree>,
    probe_qhat: &[f64],
    n_probes: usize,
    tol: f64,
    threads: usize,
) -> Vec<u32> {
    let p = centered.p;
    let tier = CpuTier::active();
    let mut labels = vec![u32::MAX; n_probes];

    let check_reg_exact = |r: usize, qh: &[f64], best_v: f64| -> Option<f64> {
        let (a_r, b_r) = centered.region_norm_halfspaces(r);
        if b_r.is_empty() {
            return None;
        }
        let mut max_v = f64::NEG_INFINITY;
        for h in 0..b_r.len() {
            let row = &a_r[h * p..(h + 1) * p];
            let mut acc = -b_r[h];
            for j in 0..p {
                acc = fmadd(row[j], qh[j], acc);
            }
            if acc > max_v {
                max_v = acc;
            }
            if max_v > best_v {
                return None;
            }
        }
        Some(max_v)
    };

    let label_one = |qh: &[f64], q_f32: &mut [f32]| -> u32 {
        for j in 0..p {
            q_f32[j] = qh[j] as f32;
        }
        if let Some(st) = boot_st {
            let q_i16 = if st.use_i16 {
                simd_index::prep_super_q_i16(qh, tier)
            } else {
                [0i16; 8]
            };
            let lid = st.route_q(&q_i16, q_f32, tier);
            if lid != u32::MAX {
                let cands = &st.leaves8[lid as usize].cand;
                for &e in cands {
                    if e == u32::MAX {
                        break;
                    }
                    let r_u32 = e & 0x7FFF_FFFFu32;
                    if let Some(mv) = check_reg_exact(r_u32 as usize, qh, -1e-7) {
                        if mv <= -1e-7 {
                            return r_u32;
                        }
                    }
                }
                if !st.leaf_extra_off.is_empty() {
                    let s0 = st.leaf_extra_off[lid as usize] as usize;
                    let s1 = (st.leaf_extra_off[lid as usize + 1] as usize).min(s0 + 16);
                    for &r_u32 in &st.leaf_extra_regs[s0..s1] {
                        if let Some(mv) = check_reg_exact(r_u32 as usize, qh, -1e-7) {
                            if mv <= -1e-7 {
                                return r_u32;
                            }
                        }
                    }
                }
            }
        }
        let mut best_r = u32::MAX;
        let mut best_v = tol;
        let hit = bvh.visit_leaves(qh, tier, |regs, _| {
            for &r_u32 in regs {
                if let Some(max_v) = check_reg_exact(r_u32 as usize, qh, best_v) {
                    if max_v <= -1e-7 {
                        return Some(r_u32);
                    }
                    if max_v <= best_v {
                        best_v = max_v;
                        best_r = r_u32;
                    }
                }
            }
            None
        });
        hit.unwrap_or(best_r)
    };

    let (n_threads, chunk_q) = resolve_parallel_batch_plan(n_probes, threads);
    if n_threads <= 1 || n_probes < 1024 {
        let mut q_f32 = vec![0.0f32; p];
        for i in 0..n_probes {
            labels[i] = label_one(&probe_qhat[i * p..(i + 1) * p], &mut q_f32);
        }
    } else {
        let mut tasks = Vec::with_capacity(n_threads);
        let mut rem = labels.as_mut_slice();
        let mut i0 = 0usize;
        while i0 < n_probes {
            let take = chunk_q.min(n_probes - i0);
            let (hd, tl) = rem.split_at_mut(take);
            tasks.push((i0, hd));
            rem = tl;
            i0 += take;
        }
        run_scoped_batch(tasks, |(base, dst)| {
            let mut q_f32 = vec![0.0f32; p];
            for (local, slot) in dst.iter_mut().enumerate() {
                let idx = base + local;
                *slot = label_one(&probe_qhat[idx * p..(idx + 1) * p], &mut q_f32);
            }
        });
    }
    labels
}

#[cfg(test)]
mod tests {
    use super::*;
    use empqp_core::linalg::verify_kkt_orig;
    use empqp_core::types::{ProblemClass, RegionFlags, SolveDiagnostics, SolveStatus};

    /// Construct a clean strictly convex 2D box-constrained QP with 9 analytical critical regions:
    /// `min 0.5 ||z - theta||^2  s.t.  -0.4 <= z_0 <= 0.4, -0.4 <= z_1 <= 0.4`, `theta in [-1, 1]^2`.
    fn make_box_qp_9cr() -> (MpqpRaw, ExplicitSolution) {
        let n = 2usize;
        let m = 4usize;
        let p = 2usize;
        // 0.5 z^T I z + (-I theta)^T z, A z <= b (z0<=0.4, -z0<=0.4, z1<=0.4, -z1<=0.4)
        let raw = MpqpRaw {
            n,
            m,
            p,
            k_th: 0,
            n_eq: 0,
            flags: 0,
            h: vec![1.0, 0.0, 0.0, 1.0],
            f: vec![0.0, 0.0],
            f_th: vec![-1.0, 0.0, 0.0, -1.0],
            a: vec![
                1.0, 0.0, // c0: z0 <= 0.4
                -1.0, 0.0, // c1: -z0 <= 0.4
                0.0, 1.0, // c2: z1 <= 0.4
                0.0, -1.0, // c3: -z1 <= 0.4
            ],
            b: vec![0.4, 0.4, 0.4, 0.4],
            b_th: vec![0.0; m * p],
            thmin: vec![-1.0, -1.0],
            thmax: vec![1.0, 1.0],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: Vec::new(),
            meta_json: String::new(),
        };

        let intervals = [(-1.0, -0.4), (-0.4, 0.4), (0.4, 1.0)];
        let mut hs_offsets = vec![0u64];
        let mut a_reg = Vec::new();
        let mut b_reg = Vec::new();
        let mut cheb_centers = Vec::new();
        let mut cheb_radii = Vec::new();
        let mut active_offsets = vec![0u64];
        let mut active_indices = Vec::new();
        let mut f_z = Vec::new();
        let mut g_z = Vec::new();
        let mut region_flags = Vec::new();

        for (ix, &(lx, hx)) in intervals.iter().enumerate() {
            let lx_f: f64 = lx;
            for (iy, &(ly, hy)) in intervals.iter().enumerate() {
                // Box halfspaces: x <= hx, -x <= -lx, y <= hy, -y <= -ly
                a_reg.extend_from_slice(&[1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0]);
                b_reg.extend_from_slice(&[hx, -lx, hy, -ly]);
                hs_offsets.push(b_reg.len() as u64);

                cheb_centers.push(0.5 * (lx + hx));
                cheb_centers.push(0.5 * (ly + hy));
                cheb_radii.push(0.5 * (hx - lx_f).min(hy - ly));

                if ix == 0 {
                    active_indices.push(1u32); // -z0 <= 0.4
                } else if ix == 2 {
                    active_indices.push(0u32); // z0 <= 0.4
                }
                if iy == 0 {
                    active_indices.push(3u32); // -z1 <= 0.4
                } else if iy == 2 {
                    active_indices.push(2u32); // z1 <= 0.4
                }
                active_offsets.push(active_indices.len() as u64);

                let (fx, gx) = match ix {
                    0 => (0.0, -0.4),
                    1 => (1.0, 0.0),
                    _ => (0.0, 0.4),
                };
                let (fy, gy) = match iy {
                    0 => (0.0, -0.4),
                    1 => (1.0, 0.0),
                    _ => (0.0, 0.4),
                };
                f_z.extend_from_slice(&[fx, 0.0, 0.0, fy]);
                g_z.extend_from_slice(&[gx, gy]);
                region_flags.push(RegionFlags::empty().bits());
            }
        }

        let sol = ExplicitSolution {
            status: SolveStatus::Solved,
            problem_class: ProblemClass::StrictConvexQp,
            n,
            m,
            p,
            min_norm_radius: 1e-7,
            theta_center: vec![0.0, 0.0],
            theta_scale: vec![1.0, 1.0],
            n_regions: 9,
            region_halfspace_offsets: hs_offsets,
            a_reg,
            b_reg,
            cheb_centers,
            cheb_radii_norm: cheb_radii,
            region_flags,
            active_offsets,
            active_indices,
            f_z,
            g_z,
            aux: None,
            diagnostics: SolveDiagnostics::default(),
        };
        (raw, sol)
    }

    #[test]
    fn test_all_four_index_modes_exact_kkt_and_simd_scalar_parity() {
        let (raw, sol) = make_box_qp_9cr();
        let mut queries = Vec::new();
        for ix in 0..17 {
            for iy in 0..17 {
                let x = -0.95 + 1.90 * (ix as f64) / 16.0;
                let y = -0.95 + 1.90 * (iy as f64) / 16.0;
                queries.push(x);
                queries.push(y);
            }
        }
        let nq = queries.len() / 2;

        for mode in [
            IndexMode::ParetoSlim,
            IndexMode::MaxSpeed,
            IndexMode::TondelOhdd,
            IndexMode::UltraSlim,
        ] {
            let mut cfg = IndexBuildConfig::for_mode(mode);
            cfg.threads = 1;
            let idx = ExactSearchIndex::build(&sol, Some(&raw), &cfg).expect("build index");
            let mut ws = idx.make_workspace();
            let mut z_def = vec![0.0f64; 2];
            let mut z_sca = vec![0.0f64; 2];
            let def_tier = CpuTier::active();

            for q in 0..nq {
                let th = &queries[q * 2..(q + 1) * 2];
                let r_def = idx.eval_into_with_tier(th, &mut z_def, &mut ws, def_tier);
                let r_sca = idx.eval_into_with_tier(th, &mut z_sca, &mut ws, CpuTier::Scalar);
                assert!(r_def.region_idx.is_some(), "mode={mode:?} missed q={th:?}");
                assert!(
                    r_sca.region_idx.is_some(),
                    "mode={mode:?} scalar missed q={th:?}"
                );

                let z_exp = [th[0].clamp(-0.4, 0.4), th[1].clamp(-0.4, 0.4)];
                assert!(
                    (z_def[0] - z_exp[0]).abs() < 1e-11 && (z_def[1] - z_exp[1]).abs() < 1e-11,
                    "mode={mode:?} wrong z={z_def:?} vs {z_exp:?} at {th:?}"
                );
                assert!(
                    (z_def[0] - z_sca[0]).abs() < 1e-12 && (z_def[1] - z_sca[1]).abs() < 1e-12,
                    "mode={mode:?} AVX2/Scalar drift: {z_def:?} vs {z_sca:?}"
                );

                // Verify exact KKT against raw QP.
                let mut lam = [0.0f64; 4];
                if th[0] > 0.4 {
                    lam[0] = th[0] - 0.4;
                } else if th[0] < -0.4 {
                    lam[1] = -0.4 - th[0];
                }
                if th[1] > 0.4 {
                    lam[2] = th[1] - 0.4;
                } else if th[1] < -0.4 {
                    lam[3] = -0.4 - th[1];
                }
                let kr = verify_kkt_orig(&raw, th, &z_def, &lam);
                assert!(
                    kr.max_scaled <= 1e-10,
                    "mode={mode:?} kkt={}",
                    kr.max_scaled
                );
            }

            // Verify 12-way AMAC batch parity!
            let mut z_batch = vec![0.0f64; nq * 2];
            let mut reg_batch = vec![u32::MAX; nq];
            idx.eval_batch_amac(&queries, &mut z_batch, Some(&mut reg_batch));
            for q in 0..nq {
                let th = &queries[q * 2..(q + 1) * 2];
                let z_exp = [th[0].clamp(-0.4, 0.4), th[1].clamp(-0.4, 0.4)];
                assert_ne!(reg_batch[q], u32::MAX, "AMAC missed q={q} in mode={mode:?}");
                assert!(
                    (z_batch[q * 2] - z_exp[0]).abs() < 1e-11
                        && (z_batch[q * 2 + 1] - z_exp[1]).abs() < 1e-11
                );
            }

            let rep = idx.memory_report();
            assert!(rep.total_bytes > 0);
            let wcet = idx.wcet_bounds();
            assert_eq!(wcet.n_regions, 9);
        }
    }

    #[test]
    fn test_pareto_slim_supertree_and_cold_i8_on_100_regions_grid() {
        // 10x10 = 100 regions (> 64 triggers SuperTree + ParetoHotAtlas + ColdHrepI8 + 12-way AMAC!)
        let p = 2usize;
        let n = 2usize;
        let grid = 10usize;
        let nr = grid * grid;
        let mut hs_offsets = vec![0u64];
        let mut a_reg = Vec::new();
        let mut b_reg = Vec::new();
        let mut cheb_centers = Vec::new();
        let mut cheb_radii = Vec::new();
        let mut active_offsets = vec![0u64];
        let mut f_z = Vec::new();
        let mut g_z = Vec::new();
        let mut region_flags = Vec::new();

        for ix in 0..grid {
            let lx = -1.0 + 2.0 * (ix as f64) / (grid as f64);
            let hx = -1.0 + 2.0 * ((ix + 1) as f64) / (grid as f64);
            for iy in 0..grid {
                let ly = -1.0 + 2.0 * (iy as f64) / (grid as f64);
                let hy = -1.0 + 2.0 * ((iy + 1) as f64) / (grid as f64);
                a_reg.extend_from_slice(&[1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0]);
                b_reg.extend_from_slice(&[hx, -lx, hy, -ly]);
                hs_offsets.push(b_reg.len() as u64);
                cheb_centers.push(0.5 * (lx + hx));
                cheb_centers.push(0.5 * (ly + hy));
                cheb_radii.push(0.5 * (hx - lx));
                active_offsets.push(0u64);
                // Distinct law encoding (ix, iy)
                f_z.extend_from_slice(&[1.0, 0.0, 0.0, 1.0]);
                g_z.extend_from_slice(&[ix as f64, iy as f64]);
                region_flags.push(RegionFlags::empty().bits());
            }
        }
        let sol = ExplicitSolution {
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
            region_flags,
            active_offsets,
            active_indices: Vec::new(),
            f_z,
            g_z,
            aux: None,
            diagnostics: SolveDiagnostics::default(),
        };

        let mut cfg = IndexBuildConfig::for_mode(IndexMode::ParetoSlim);
        cfg.hot_k = Some(30); // Force 70 cold regions into ColdHrepI8!
        cfg.hot_l3_k = Some(12); // Force 18 warm-hot regions into Warm-Hot i16+f32!
        cfg.n_offline_probes = 4096;
        cfg.threads = 2;

        let idx = ExactSearchIndex::build(&sol, None, &cfg).expect("build 100-cr index");
        assert!(idx.super_tree().is_some());
        assert_eq!(idx.hot_atlas().k_hot, 30);
        assert_eq!(idx.hot_atlas().k_l3, 12);
        assert!(idx.cold_hrep_i8().enabled);

        let mut thetas = Vec::with_capacity(nr * 2);
        for ix in 0..grid {
            let cx = -1.0 + 2.0 * (ix as f64 + 0.5) / (grid as f64);
            for iy in 0..grid {
                let cy = -1.0 + 2.0 * (iy as f64 + 0.5) / (grid as f64);
                thetas.push(cx);
                thetas.push(cy);
            }
        }
        let mut z_amac = vec![0.0f64; nr * 2];
        let mut r_amac = vec![u32::MAX; nr];
        idx.eval_batch_amac(&thetas, &mut z_amac, Some(&mut r_amac));

        let mut z_sca = vec![0.0f64; nr * 2];
        let mut r_sca = vec![u32::MAX; nr];
        idx.eval_batch_amac_with_tier(&thetas, &mut z_sca, Some(&mut r_sca), CpuTier::Scalar);

        for r in 0..nr {
            assert_eq!(r_amac[r] as usize, r, "AMAC wrong region at center {r}");
            assert_eq!(
                r_sca[r] as usize, r,
                "Scalar AMAC wrong region at center {r}"
            );
            assert!((z_amac[r * 2] - z_sca[r * 2]).abs() < 1e-12);
            assert!((z_amac[r * 2 + 1] - z_sca[r * 2 + 1]).abs() < 1e-12);
        }
    }

    #[test]
    fn test_ill_conditioned_poisoned_law_audit_polish_and_vertex_k_eq_n_guard() {
        // Construct an ill-conditioned 2D QP (cond(H) = 1e6) where a raw stored law is corrupted
        // by 1e-3, plus test k == n corner active sets where vertex LU + EFT-IR saddle guard fires!
        let (mut raw, mut sol) = make_box_qp_9cr();
        // Scale H = diag(1e6, 1.0), F_th = diag(-1e6, -1.0) so unconstrained solution is still z = theta!
        raw.h = vec![1.0e6, 0.0, 0.0, 1.0];
        raw.f_th = vec![-1.0e6, 0.0, 0.0, -1.0];
        // Poison region 4 (interior) law by 1e-3 so RawLawAudit MUST detect & polish it!
        sol.g_z[4 * 2] += 1.0e-3;
        // Also poison corner region 0 (active set {1, 3}, k == n == 2) by 5e-3!
        sol.g_z[0] -= 5.0e-3;

        let mut cfg = IndexBuildConfig::for_mode(IndexMode::ParetoSlim);
        cfg.hot_k = Some(4); // Force some regions hot, some cold (vertex LU / saddle path!)
        cfg.threads = 1;
        let idx = ExactSearchIndex::build(&sol, Some(&raw), &cfg).expect("build ill-cond index");
        let (n_pol, n_bad) = idx.audit_summary();
        assert!(
            n_pol >= 2 || n_bad > 0,
            "expected RawLawAudit to rescue poisoned laws (pol={n_pol}, bad={n_bad})"
        );

        let test_pts = [
            [0.0, 0.0],   // region 4 (poisoned interior)
            [-0.8, -0.8], // region 0 (poisoned k == n vertex)
            [0.8, 0.8],   // region 8 (k == n vertex)
            [0.4, -0.4],  // exact corner boundary!
            [-0.4, 0.0],  // facet boundary
        ];
        let mut ws = idx.make_workspace();
        let mut z = [0.0f64; 2];
        for th in test_pts {
            let res = idx.eval_into(&th, &mut z, &mut ws);
            assert!(res.region_idx.is_some(), "missed ill-cond pt {th:?}");
            let z_exp = [th[0].clamp(-0.4, 0.4), th[1].clamp(-0.4, 0.4)];
            assert!(
                (z[0] - z_exp[0]).abs() <= 1e-10 && (z[1] - z_exp[1]).abs() <= 1e-10,
                "poisoned law leaked at {th:?}: got {z:?}, expected {z_exp:?}"
            );
        }
    }

    #[test]
    fn test_equality_constrained_schur_core_n_eq_gt_0() {
        // min 0.5 (z0^2 + z1^2 + z2^2) - theta0*z0 - theta1*z1
        // s.t. z0 + z1 + z2 == 0 (equality row 0), z0 <= 0.3 (row 1), -z0 <= 0.3 (row 2).
        // Eliminating z2 = -(z0 + z1): objective = z0^2 + z0*z1 + z1^2 - th0*z0 - th1*z1.
        // KKT: 2 z0 + z1 = th0, z0 + 2 z1 = th1 => z0* = (2 th0 - th1)/3, z1* = (2 th1 - th0)/3, z2* = -(th0+th1)/3.
        let raw = MpqpRaw {
            n: 3,
            m: 3,
            p: 2,
            k_th: 0,
            n_eq: 1,
            flags: 0,
            h: vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            f: vec![0.0; 3],
            f_th: vec![-1.0, 0.0, 0.0, -1.0, 0.0, 0.0],
            a: vec![
                1.0, 1.0, 1.0, // eq 0: z0 + z1 + z2 = 0
                1.0, 0.0, 0.0, // ineq 1: z0 <= 0.3
                -1.0, 0.0, 0.0, // ineq 2: -z0 <= 0.3
            ],
            b: vec![0.0, 0.3, 0.3],
            b_th: vec![0.0; 6],
            thmin: vec![-1.0, -1.0],
            thmax: vec![1.0, 1.0],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: vec![0],
            meta_json: String::new(),
        };
        // 3 regions partitioned by 2*th0 - th1 <= 0.9 and -(2*th0 - th1) <= 0.9
        let a_reg = vec![
            // R0 (unconstrained): 2 th0 - th1 <= 0.9, -2 th0 + th1 <= 0.9
            2.0, -1.0, -2.0, 1.0, // R1 (row 1 active, z0 = 0.3): -2 th0 + th1 <= -0.9
            -2.0, 1.0, // R2 (row 2 active, z0 = -0.3): 2 th0 - th1 <= -0.9
            2.0, -1.0,
        ];
        let b_reg = vec![0.9, 0.9, -0.9, -0.9];
        let sol = ExplicitSolution {
            status: SolveStatus::Solved,
            problem_class: ProblemClass::StrictConvexQp,
            n: 3,
            m: 3,
            p: 2,
            min_norm_radius: 1e-7,
            theta_center: vec![0.0, 0.0],
            theta_scale: vec![1.0, 1.0],
            n_regions: 3,
            region_halfspace_offsets: vec![0, 2, 3, 4],
            a_reg,
            b_reg,
            cheb_centers: vec![0.0, 0.0, 0.8, -0.5, -0.8, 0.5],
            cheb_radii_norm: vec![0.4, 0.2, 0.2],
            region_flags: vec![0; 3],
            active_offsets: vec![0, 1, 3, 5],
            active_indices: vec![0, 0, 1, 0, 2],
            f_z: Vec::new(), // Test active-set-only Schur solve with zero stored primal laws!
            g_z: Vec::new(),
            aux: None,
            diagnostics: SolveDiagnostics::default(),
        };

        for mode in [
            IndexMode::ParetoSlim,
            IndexMode::TondelOhdd,
            IndexMode::UltraSlim,
        ] {
            let mut cfg = IndexBuildConfig::for_mode(mode);
            cfg.threads = 1;
            let idx = ExactSearchIndex::build(&sol, Some(&raw), &cfg).expect("build eq index");
            assert!(idx.qp_core().is_some());
            assert_eq!(idx.qp_core().unwrap().n_eq, 1);

            let mut ws = idx.make_workspace();
            let mut z = [0.0f64; 3];
            for th in [[0.1, -0.2], [0.9, -0.6], [-0.9, 0.6]] {
                let res = idx.eval_into(&th, &mut z, &mut ws);
                assert!(res.region_idx.is_some(), "eq mode={mode:?} missed {th:?}");
                // Equality z0 + z1 + z2 == 0 and |z0| <= 0.3
                assert!((z[0] + z[1] + z[2]).abs() <= 1e-11);
                assert!(z[0].abs() <= 0.3 + 1e-11);
            }
        }
    }

    #[test]
    fn test_high_dim_p10_generic_f32_supertree_u8cw_and_ohdd_quantized() {
        // p = 10 (> 7 forces generic f32 SuperTree path + U8Cw BVH + F32/I16 TondelOhdd eps_frag!)
        let p = 10usize;
        let n = 2usize;
        let nr = 128usize; // 128 hyper-octant cells over coordinates 0..7!
        let mut hs_offsets = vec![0u64];
        let mut a_reg = Vec::new();
        let mut b_reg = Vec::new();
        let mut cheb_centers = Vec::new();
        let mut cheb_radii = Vec::new();
        let mut active_offsets = vec![0u64];
        let mut f_z = Vec::new();
        let mut g_z = Vec::new();

        for r in 0..nr {
            let mut c = [0.0f64; 10];
            for j in 0..7 {
                let pos = ((r >> j) & 1) != 0;
                // Two halfspaces per split axis + box bound
                let mut row1 = [0.0f64; 10];
                let mut row2 = [0.0f64; 10];
                if pos {
                    row1[j] = -1.0; // -x_j <= 0
                    row2[j] = 1.0; // x_j <= 1
                    c[j] = 0.5;
                } else {
                    row1[j] = 1.0; // x_j <= 0
                    row2[j] = -1.0; // -x_j <= 1
                    c[j] = -0.5;
                }
                a_reg.extend_from_slice(&row1);
                b_reg.push(0.0);
                a_reg.extend_from_slice(&row2);
                b_reg.push(1.0);
            }
            hs_offsets.push(b_reg.len() as u64);
            cheb_centers.extend_from_slice(&c);
            cheb_radii.push(0.5);
            active_offsets.push(0u64);
            f_z.extend_from_slice(&vec![0.0; n * p]);
            g_z.extend_from_slice(&[r as f64, (r as f64) * 2.0]);
        }

        let sol = ExplicitSolution {
            status: SolveStatus::Solved,
            problem_class: ProblemClass::StrictConvexQp,
            n,
            m: 0,
            p,
            min_norm_radius: 1e-7,
            theta_center: vec![0.0; p],
            theta_scale: vec![1.0; p],
            n_regions: nr,
            region_halfspace_offsets: hs_offsets,
            a_reg,
            b_reg,
            cheb_centers,
            cheb_radii_norm: cheb_radii,
            region_flags: vec![0; nr],
            active_offsets,
            active_indices: Vec::new(),
            f_z,
            g_z,
            aux: None,
            diagnostics: SolveDiagnostics::default(),
        };

        // 1. UltraSlim (U8Cw + U8Local + generic f32 SuperTree)
        let mut cfg_u = IndexBuildConfig::for_mode(IndexMode::UltraSlim);
        cfg_u.n_offline_probes = 4096;
        cfg_u.threads = 2;
        let idx_u = ExactSearchIndex::build(&sol, None, &cfg_u).expect("build p=10 UltraSlim");
        assert!(!idx_u.super_tree().unwrap().use_i16);

        // 2. TondelOhdd with I16 planes + eps_frag dual-branch guard + BlockedB4 layout
        let mut cfg_o = IndexBuildConfig::for_mode(IndexMode::TondelOhdd);
        cfg_o.ohdd.plane_precision = OhddPlanePrecision::I16;
        cfg_o.ohdd.layout = OhddLayoutOrder::BlockedB4;
        cfg_o.ohdd.objective = OhddSplitObjective::SahBeta;
        cfg_o.threads = 2;
        let idx_o = ExactSearchIndex::build(&sol, None, &cfg_o).expect("build p=10 TondelOhdd I16");
        assert!(idx_o.tondel_ohdd().is_some());

        let mut ws_u = idx_u.make_workspace();
        let mut ws_o = idx_o.make_workspace();
        let mut z_u = [0.0f64; 2];
        let mut z_o = [0.0f64; 2];
        for r in (0..nr).step_by(3) {
            let th = &sol.cheb_centers[r * p..(r + 1) * p];
            let ru = idx_u.eval_into(th, &mut z_u, &mut ws_u);
            let ro = idx_o.eval_into(th, &mut z_o, &mut ws_o);
            assert_eq!(ru.region_idx, Some(r));
            assert_eq!(ro.region_idx, Some(r));
            assert!((z_u[0] - r as f64).abs() < 1e-12);
            assert!((z_o[0] - r as f64).abs() < 1e-12);
        }
    }

    #[test]
    fn test_explicit_evaluator_from_table_and_with_config_all_modes() {
        use crate::evaluator::ExplicitEvaluator;
        use crate::solver::OnlineSolver;
        use empqp_core::types::{EvalStatus, FallbackPolicy};

        let (raw, sol) = make_box_qp_9cr();
        let online = OnlineSolver::from_raw(&raw).expect("online solver");
        let eval_ft = ExplicitEvaluator::from_table(sol.clone(), Some(online.clone()));
        assert!(eval_ft.memory_report().total_bytes > 0);
        assert_eq!(eval_ft.wcet_bounds().n_regions, 9);

        let r0 = eval_ft.evaluate(&[0.7, -0.7]);
        assert_eq!(r0.status, EvalStatus::HitExplicit);
        assert!((r0.z[0] - 0.4).abs() < 1e-12 && (r0.z[1] + 0.4).abs() < 1e-12);

        for mode in [
            IndexMode::ParetoSlim,
            IndexMode::MaxSpeed,
            IndexMode::TondelOhdd,
            IndexMode::UltraSlim,
        ] {
            let cfg = IndexBuildConfig::for_mode(mode);
            let ev = ExplicitEvaluator::with_config(
                sol.clone(),
                FallbackPolicy::AllowOnlineFallback,
                Some(online.clone()),
                1e-7,
                0.0,
                cfg,
            );
            let res = ev.evaluate(&[-0.25, 0.65]);
            assert_eq!(res.status, EvalStatus::HitExplicit);
            assert!((res.z[0] + 0.25).abs() < 1e-12 && (res.z[1] - 0.4).abs() < 1e-12);
        }
    }

    fn make_grid_solution_nr(grid: usize) -> ExplicitSolution {
        let p = 2usize;
        let n = 2usize;
        let nr = grid * grid;
        let mut hs_offsets = vec![0u64];
        let mut a_reg = Vec::new();
        let mut b_reg = Vec::new();
        let mut cheb_centers = Vec::new();
        let mut cheb_radii = Vec::new();
        let mut active_offsets = vec![0u64];
        let mut f_z = Vec::new();
        let mut g_z = Vec::new();
        for ix in 0..grid {
            let lx = -1.0 + 2.0 * (ix as f64) / (grid as f64);
            let hx = -1.0 + 2.0 * ((ix + 1) as f64) / (grid as f64);
            for iy in 0..grid {
                let ly = -1.0 + 2.0 * (iy as f64) / (grid as f64);
                let hy = -1.0 + 2.0 * ((iy + 1) as f64) / (grid as f64);
                a_reg.extend_from_slice(&[1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0]);
                b_reg.extend_from_slice(&[hx, -lx, hy, -ly]);
                hs_offsets.push(b_reg.len() as u64);
                cheb_centers.push(0.5 * (lx + hx));
                cheb_centers.push(0.5 * (ly + hy));
                cheb_radii.push(0.5 * (hx - lx));
                active_offsets.push(0u64);
                f_z.extend_from_slice(&[1.0, 0.0, 0.0, 1.0]);
                g_z.extend_from_slice(&[ix as f64, iy as f64]);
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
            active_offsets,
            active_indices: Vec::new(),
            f_z,
            g_z,
            aux: None,
            diagnostics: SolveDiagnostics::default(),
        }
    }

    #[test]
    fn test_finite_huge_ood_and_poly_domain_fail_closed() {
        use crate::evaluator::ExplicitEvaluator;
        use crate::solver::OnlineSolver;
        use empqp_core::types::{EvalStatus, FallbackPolicy};

        let (mut raw, sol) = make_box_qp_9cr();
        // Add polyhedral domain cut x0 + x1 <= 1.2 (so [0.8, 0.8] violates A_th even though inside box!).
        raw.k_th = 1;
        raw.ath = vec![1.0, 1.0];
        raw.bth = vec![1.2];
        let ood_pts = [
            [1.0e40, 1.0e40],  // q_f32 == +Inf -> 0 * Inf = NaN
            [-1.0e40, 1.0e40], // mixed ±Inf
            [100.0, 100.0],    // finite moderate OOD
            [0.8, 0.8],        // violates polyhedral A_th cut
            [f64::NAN, 0.0],   // NaN
        ];
        for mode in [
            IndexMode::ParetoSlim,
            IndexMode::MaxSpeed,
            IndexMode::TondelOhdd,
            IndexMode::UltraSlim,
        ] {
            let mut cfg = IndexBuildConfig::for_mode(mode);
            cfg.threads = 1;
            let idx = ExactSearchIndex::build(&sol, Some(&raw), &cfg).expect("build idx");
            let mut ws = idx.make_workspace();
            let mut z = [0.0f64; 2];
            for tier in [CpuTier::active(), CpuTier::Scalar] {
                for &th in &ood_pts {
                    let res = idx.eval_into_with_tier(&th, &mut z, &mut ws, tier);
                    assert_eq!(
                        res.region_idx, None,
                        "mode={mode:?} tier={tier:?} accepted OOD pt {th:?}"
                    );
                }
            }
            let online = OnlineSolver::from_raw(&raw).expect("online");
            let ev = ExplicitEvaluator::with_config(
                sol.clone(),
                FallbackPolicy::ExplicitOnly,
                Some(online),
                1e-7,
                0.0,
                cfg,
            );
            for &th in &ood_pts {
                let res = ev.evaluate(&th);
                assert_eq!(
                    res.status,
                    EvalStatus::OutOfDomain,
                    "ExplicitEvaluator mode={mode:?} accepted OOD {th:?}"
                );
            }
        }

        // Also verify 100-region SuperTree + AMAC-12 fails closed on [1e40, 1e40]!
        let sol100 = make_grid_solution_nr(10);
        let mut cfg100 = IndexBuildConfig::for_mode(IndexMode::ParetoSlim);
        cfg100.n_offline_probes = 2048;
        cfg100.threads = 1;
        let idx100 = ExactSearchIndex::build(&sol100, None, &cfg100).expect("build 100");
        let mut ws100 = idx100.make_workspace();
        let mut z100 = [0.0f64; 2];
        for tier in [CpuTier::active(), CpuTier::Scalar] {
            assert_eq!(
                idx100
                    .eval_into_with_tier(&[1e40, 1e40], &mut z100, &mut ws100, tier)
                    .region_idx,
                None
            );
            let thetas = [1e40f64; 24];
            let mut z_all = [0.0f64; 24];
            let mut regs = [0u32; 12];
            idx100.eval_batch_amac_with_tier(&thetas, &mut z_all, Some(&mut regs), tier);
            assert!(regs.iter().all(|&r| r == u32::MAX));
        }
    }

    #[test]
    fn test_kdop_bvh_narrow_slab_soundness_i16_and_u8() {
        // Exact narrow-slab counterexamples: p = 6, diagonal d = [1/sqrt(6); 6], narrow spans 1e-3..1e-6!
        let p = 6usize;
        let inv_s6 = 1.0 / (6.0f64).sqrt();
        let mut dirs = vec![0.0f64; (p + 1) * p];
        for j in 0..p {
            dirs[j * p + j] = 1.0;
            dirs[p * p + j] = inv_s6;
        }
        let k = p + 1;
        for &(span, qmode, leaf_filter) in &[
            (1e-3, BvhQuant::I16, BvhLeafFilter::I16Global),
            (1e-4, BvhQuant::I16, BvhLeafFilter::I16Global),
            (1e-5, BvhQuant::U8Cw, BvhLeafFilter::U8Local),
            (1e-6, BvhQuant::U8Cw, BvhLeafFilter::U8Local),
        ] {
            // Two adjacent child slabs splitting [0.5, 0.5 + span] at midpoint along d.
            let lo0 = 0.5;
            let mid = 0.5 + 0.5 * span;
            let hi1 = 0.5 + span;
            let mut lo = vec![-1.0f64; 2 * k];
            let mut hi = vec![1.0f64; 2 * k];
            lo[p] = lo0;
            hi[p] = mid;
            lo[k + p] = mid;
            hi[k + p] = hi1;
            let kb = KdopBounds {
                p,
                k,
                n_regions: 2,
                directions: dirs.clone(),
                lo,
                hi,
                max_q_l1: 6.0,
            };
            let cfg = KdopBvhConfig {
                k_dirs: k,
                direction_selector: KdopDirectionSelector::AntipodalKmeans,
                leaf_size: 1,
                qmode,
                leaf_filter,
                leaf_k: 0,
                order_penetration: true,
                order_mode: 2,
                tol_pad: 1e-9,
                threads: 1,
                ..KdopBvhConfig::default()
            };
            let bvh = KdopBvh::build(&kb, &cfg);
            let test_y = [
                (lo0 + 1e-10, 0u32),
                (mid - 1e-10, 0u32),
                (mid + 1e-10, 1u32),
                (hi1 - 1e-10, 1u32),
            ];
            for tier in [CpuTier::active(), CpuTier::Scalar] {
                for &(y_val, want_r) in &test_y {
                    // q_hat = y_val * d has d^T q_hat == y_val exactly!
                    let q_hat = [y_val * inv_s6; 6];
                    let mut seen = Vec::new();
                    bvh.visit_leaves(&q_hat, tier, |regs, _| {
                        seen.extend_from_slice(regs);
                        None::<()>
                    });
                    assert!(
                        seen.contains(&want_r),
                        "KdopBvh false negative! span={span} qmode={qmode:?} lf={leaf_filter:?} tier={tier:?} y={y_val} want={want_r} seen={seen:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_all_isolated_boundary_arbitration() {
        use crate::evaluator::ExplicitEvaluator;
        use crate::solver::OnlineSolver;
        use empqp_core::types::{EvalStatus, FallbackPolicy};

        // Two adjacent non-overlapping isolated regions R0=[-1,0] (z=0.5, obj=0.125) and
        // R1=[0,1] (z=0.0, obj=0.0) under min 0.5 z^2. Both are certified isolated (`all_isolated=true`).
        let raw = MpqpRaw {
            n: 1,
            m: 2,
            p: 1,
            k_th: 0,
            n_eq: 0,
            flags: 0,
            h: vec![1.0],
            f: vec![0.0],
            f_th: vec![0.0],
            a: vec![1.0, -1.0],
            b: vec![1.0, 1.0],
            b_th: vec![0.0, 0.0],
            thmin: vec![-1.0],
            thmax: vec![1.0],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: Vec::new(),
            meta_json: String::new(),
        };
        let sol = ExplicitSolution {
            status: SolveStatus::Solved,
            problem_class: ProblemClass::StrictConvexQp,
            n: 1,
            m: 2,
            p: 1,
            min_norm_radius: 1e-7,
            theta_center: vec![0.0],
            theta_scale: vec![1.0],
            n_regions: 2,
            region_halfspace_offsets: vec![0, 2, 4],
            a_reg: vec![-1.0, 1.0, -1.0, 1.0], // R0: -x <= 1, x <= 0; R1: -x <= 0, x <= 1
            b_reg: vec![1.0, 0.0, 0.0, 1.0],
            cheb_centers: vec![-0.5, 0.5],
            cheb_radii_norm: vec![0.5, 0.5],
            region_flags: vec![0, 0],
            active_offsets: vec![0, 0, 0],
            active_indices: Vec::new(),
            f_z: vec![0.0, 0.0],
            g_z: vec![0.5, 0.0], // R0 has higher obj 0.125, R1 has lower obj 0.0!
            aux: None,
            diagnostics: SolveDiagnostics::default(),
        };
        let online = OnlineSolver::from_raw(&raw).expect("online");
        let ev = ExplicitEvaluator::with_config(
            sol,
            FallbackPolicy::ExplicitOnly,
            Some(online),
            1e-7,
            0.0,
            IndexBuildConfig::for_mode(IndexMode::ParetoSlim),
        );
        assert!(ev.region_isolated().iter().all(|&v| v));
        // Both at exact boundary theta=0.0 and inside R1 at +5e-8 (< tol of R0), arbitration MUST pick R1!
        for &th in &[0.0, 5.0e-8] {
            let res = ev.evaluate(&[th]);
            assert_eq!(res.status, EvalStatus::HitExplicit);
            assert_eq!(
                res.region_idx,
                Some(1),
                "all_isolated broke boundary arbitration at theta={th}"
            );
            assert!(res.z[0].abs() < 1e-12);
        }
    }

    #[test]
    fn test_explicit_evaluator_tondel_ohdd_nr_100() {
        use crate::evaluator::ExplicitEvaluator;
        use empqp_core::types::{EvalStatus, FallbackPolicy};

        let sol = make_grid_solution_nr(10); // nr = 100 in [65, 8192]!
        let mut cfg = IndexBuildConfig::for_mode(IndexMode::TondelOhdd);
        cfg.threads = 1;
        let ev = ExplicitEvaluator::with_config(
            sol.clone(),
            FallbackPolicy::ExplicitOnly,
            None,
            1e-7,
            0.0,
            cfg,
        );
        for r in 0..sol.n_regions {
            let th = &sol.cheb_centers[r * 2..(r + 1) * 2];
            let res = ev.evaluate(th);
            assert_eq!(
                res.status,
                EvalStatus::HitExplicit,
                "TondelOhdd missed region {r} on nr=100"
            );
            assert_eq!(res.region_idx, Some(r));
        }
    }

    #[test]
    fn test_tondel_ohdd_tilted_facet_i16_overflow_and_dag() {
        // (a) Tilted facet R0: x0 <= 0 vs R1: x0 + 9e-9 x1 <= 9e-9, queried at [+1.5e-8, -1.0].
        let sol_tilt = ExplicitSolution {
            status: SolveStatus::Solved,
            problem_class: ProblemClass::StrictConvexQp,
            n: 1,
            m: 0,
            p: 2,
            min_norm_radius: 1e-7,
            theta_center: vec![0.0, 0.0],
            theta_scale: vec![1.0, 1.0],
            n_regions: 2,
            region_halfspace_offsets: vec![0, 4, 8],
            a_reg: vec![
                1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0, // R0: [-1, 0] x [-1, 1]
                1.0, 9e-9, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0, // R1: tilted facet
            ],
            b_reg: vec![0.0, 1.0, 1.0, 1.0, 9e-9, 1.0, 1.0, 1.0],
            cheb_centers: vec![-0.5, 0.0, -0.5, 0.0],
            cheb_radii_norm: vec![0.5, 0.5],
            region_flags: vec![0, 0],
            active_offsets: vec![0, 0, 0],
            active_indices: Vec::new(),
            f_z: vec![0.0, 0.0, 0.0, 0.0],
            g_z: vec![1.0, 2.0],
            aux: None,
            diagnostics: SolveDiagnostics::default(),
        };
        let mut cfg = IndexBuildConfig::for_mode(IndexMode::TondelOhdd);
        cfg.ohdd.max_leaf = 1;
        cfg.threads = 1;
        let idx = ExactSearchIndex::build(&sol_tilt, None, &cfg).expect("build tilted ohdd");
        let mut ws = idx.make_workspace();
        let mut z = [0.0f64; 1];
        // Strictly inside R1 (1.5e-8 + 9e-9*(-1) - 9e-9 = -3e-9 < 0) and outside R0 (+1.5e-8 > tol=1e-8).
        let res = idx.eval_into(&[1.5e-8, -1.0], &mut z, &mut ws);
        assert_eq!(res.region_idx, Some(1), "tilted facet missed R1!");

        // (b) I16 plane precision with |b| >= 8.0 auto-downgrades cleanly & |q_hat| > 1.98 falls back to F64.
        let mut sol_bigb = make_grid_solution_nr(4);
        for v in &mut sol_bigb.b_reg {
            *v += 20.0;
        }
        let centered = CenteredHalfspaces::build(&sol_bigb, None, 1).expect("centered");
        let aabb = preprocess::RegionAabbBounds::build(&centered, 1e-8, true, 1);
        let canon = CanonicalPartition::build(&centered, 1e-11);
        let ocfg = TondelOhddConfig {
            plane_precision: OhddPlanePrecision::I16,
            max_leaf: 2,
            threads: 1,
            ..TondelOhddConfig::default()
        };
        let ohdd = TondelOhdd::build(&centered, &aabb, &canon, None, &ocfg);
        if ohdd.stats.n_used_planes > 0 {
            let max_b = ohdd
                .planes_b_f64
                .iter()
                .fold(0.0f64, |acc, &v| acc.max(v.abs()));
            if max_b >= 7.5 {
                assert_ne!(ohdd.plane_precision, OhddPlanePrecision::I16);
            }
        }
        // Query |q_hat| = 2.5 (> 1.98) must NOT panic or clamp erroneously.
        assert!(ohdd.primary_leaf(&[2.5, 2.5]).is_some());

        // (c) Zobrist DAG enabled on 100-region grid -> 100% hit rate & WCET halfspaces populated!
        let sol100 = make_grid_solution_nr(10);
        let mut cfg_dag = IndexBuildConfig::for_mode(IndexMode::TondelOhdd);
        cfg_dag.ohdd.enable_ohdd_dag = true;
        cfg_dag.threads = 1;
        let idx_dag = ExactSearchIndex::build(&sol100, None, &cfg_dag).expect("build dag");
        assert!(idx_dag.tondel_ohdd().unwrap().stats.max_leaf_halfspaces > 0);
        let mut ws_d = idx_dag.make_workspace();
        let mut z_d = [0.0f64; 2];
        for r in 0..sol100.n_regions {
            let th = &sol100.cheb_centers[r * 2..(r + 1) * 2];
            assert_eq!(
                idx_dag.eval_into(th, &mut z_d, &mut ws_d).region_idx,
                Some(r)
            );
        }
    }

    #[test]
    fn test_dynamic_margins_p64_and_high_tol_and_cold_i8_sat() {
        // (a) p = 64 outside point +5e-6 MUST NOT return 1 (strictly inside) in L3-Hot!
        let p = 64usize;
        let inv_s = 1.0 / (p as f64).sqrt();
        let mut a_reg = vec![inv_s; p];
        let b_reg = vec![1.0f64];
        let sol64 = ExplicitSolution {
            status: SolveStatus::Solved,
            problem_class: ProblemClass::StrictConvexQp,
            n: 1,
            m: 0,
            p,
            min_norm_radius: 1e-7,
            theta_center: vec![0.0; p],
            theta_scale: vec![1.0; p],
            n_regions: 1,
            region_halfspace_offsets: vec![0, 1],
            a_reg: core::mem::take(&mut a_reg),
            b_reg,
            cheb_centers: vec![0.0; p],
            cheb_radii_norm: vec![1.0],
            region_flags: vec![0],
            active_offsets: vec![0, 0],
            active_indices: Vec::new(),
            f_z: vec![0.0; p],
            g_z: vec![1.0],
            aux: None,
            diagnostics: SolveDiagnostics::default(),
        };
        let centered = CenteredHalfspaces::build(&sol64, None, 1).expect("centered64");
        let audit = RawLawAudit::run(&sol64, None, 2e-11, 1);
        let hot = ParetoHotAtlas::build(
            &sol64,
            &centered,
            &audit,
            &[],
            1,
            1,
            HotLawMode::FullF64,
            1e-8,
            1,
        );
        // Point with exact violation +5e-6 (> 0, outside!)
        let q_out = vec![(1.0 + 5e-6) * inv_s; p];
        let q_out_f32: Vec<f32> = q_out.iter().map(|&v| v as f32).collect();
        for tier in [CpuTier::active(), CpuTier::Scalar] {
            let sc = hot.screen_hrep_3state(0, &q_out, &q_out_f32, tier);
            assert_ne!(
                sc, 1,
                "p=64 L3-Hot falsely certified outside +5e-6 point as strictly inside!"
            );
        }

        // (b) High tol = 1e-5: boundary point at +5e-6 <= tol MUST pass ColdHrepI8 and L3-Hot!
        let hot_hi = ParetoHotAtlas::build(
            &sol64,
            &centered,
            &audit,
            &[],
            1,
            1,
            HotLawMode::FullF64,
            1e-5,
            1,
        );
        let cold_hi = ColdHrepI8::build(
            &centered,
            &ParetoHotAtlas::empty(1, p, 1, 1e-5),
            &[0],
            true,
            8,
            1e-5,
            1,
        );
        for tier in [CpuTier::active(), CpuTier::Scalar] {
            assert_ne!(hot_hi.screen_hrep_3state(0, &q_out, &q_out_f32, tier), 0);
            assert!(cold_hi.pass_single(0, cold_hi.reg_meta[0], &q_out, tier));
        }

        // (c) ColdHrepI8 with |b_rel| > 65000 disables cold H-rep safely (reg_meta[0] == 0).
        let mut sol_sat = sol64.clone();
        sol_sat.b_reg[0] = 100_000.0;
        let c_sat = CenteredHalfspaces::build(&sol_sat, None, 1).expect("c_sat");
        let cold_sat = ColdHrepI8::build(
            &c_sat,
            &ParetoHotAtlas::empty(1, p, 1, 1e-8),
            &[0],
            true,
            8,
            1e-8,
            1,
        );
        assert_eq!(
            cold_sat.reg_meta[0], 0,
            "saturated |b_rel|>65000 must disable ColdHrepI8"
        );
    }

    #[test]
    fn test_set_tol_tighten_box_rank1_dmax_and_lawless() {
        use crate::evaluator::ExplicitEvaluator;
        use crate::index::preprocess::CanonicalPlane;
        use crate::index::tondel_ohdd::tighten_box_by_cut;
        use crate::solver::OnlineSolver;
        use empqp_core::types::FallbackPolicy;

        // tighten_box_by_cut infeasible cut preserves lb <= ub; abort filters out-of-range subset.
        let mut lb = [0.0, 0.0];
        let mut ub = [1.0, 1.0];
        let pl = CanonicalPlane {
            a: vec![1.0, 0.0],
            b: -10.0, // x0 <= -10 is infeasible with [0, 1]
            freq_neg: 1,
            freq_pos: 1,
        };
        tighten_box_by_cut(2, &mut lb, &mut ub, &pl, -1);
        assert!(lb[0] <= ub[0] && lb[1] <= ub[1]);

        let sol9 = make_box_qp_9cr().1;
        let c9 = CenteredHalfspaces::build(&sol9, None, 1).expect("c9");
        let a9 = preprocess::RegionAabbBounds::build(&c9, 1e-8, false, 1);
        let cn9 = CanonicalPartition::build(&c9, 1e-11);
        let ocfg = TondelOhddConfig {
            max_nodes: 1, // force abort!
            max_leaf: 1,
            threads: 1,
            ..TondelOhddConfig::default()
        };
        let ohdd_abort = TondelOhdd::build(&c9, &a9, &cn9, Some(&[0, 1, 999_999]), &ocfg);
        assert!(ohdd_abort.stats.aborted);
        assert_eq!(ohdd_abort.leaf_regions.len(), 2);

        // Rank1LawForest::build_subset clamps d_max > 16 safely.
        let audit9 = RawLawAudit::run(&sol9, None, 2e-11, 1);
        let slots: Vec<u32> = (0..9).collect();
        let r1 = Rank1LawForest::build_subset(&sol9, &audit9, &slots, 1, 32, 10.0, 1e-13);
        assert!(r1.actual_max_depth <= leaf_store::MAX_RANK1_DEPTH);

        // Lawless solution without a strictly convex MpqpRaw (`raw = None`) MUST be rejected at
        // build time; with `raw = Some(&raw)` (`qp_core.is_some()`), exact Schur/saddle evaluation
        // succeeds and OOD misses zero `z_out`.
        let (raw, sol) = make_box_qp_9cr();
        let mut sol_lawless = sol9.clone();
        sol_lawless.f_z.clear();
        sol_lawless.g_z.clear();
        assert!(
            ExactSearchIndex::build(&sol_lawless, None, &IndexBuildConfig::default()).is_err(),
            "lawless index with raw = None must be rejected at build time"
        );
        let idx_ll_raw =
            ExactSearchIndex::build(&sol_lawless, Some(&raw), &IndexBuildConfig::default())
                .expect("lawless index with strict-convex raw must build via SchurQpCore");
        let mut ws = idx_ll_raw.make_workspace();
        let mut z = [123.0f64; 2];
        let res_hit = idx_ll_raw.eval_into(&[0.0, 0.0], &mut z, &mut ws);
        assert!(res_hit.region_idx.is_some());
        assert!(z[0].abs() < 1e-12 && z[1].abs() < 1e-12);
        let mut z_ood = [123.0f64; 2];
        let res_ood = idx_ll_raw.eval_into(&[9.0, 9.0], &mut z_ood, &mut ws);
        assert_eq!(res_ood.region_idx, None);
        assert_eq!(z_ood, [0.0, 0.0]);

        // set_tolerance updates index.tol() cleanly.
        let online = OnlineSolver::from_raw(&raw).expect("online");
        let mut ev = ExplicitEvaluator::with_config(
            sol,
            FallbackPolicy::ExplicitOnly,
            Some(online),
            1e-8,
            0.0,
            IndexBuildConfig::default(),
        );
        ev.set_tolerance(1e-4);
        assert!((ev.evaluate(&[1.0 + 5e-5, 0.0]).z[0] - 0.4).abs() < 1e-12);
    }

    /// Helper: construct an `nr`-region 2D box-strip partition in `[-1, 1]^2` (`p = 2, n = 1`).
    fn make_strip_partition_2d(nr: usize) -> ExplicitSolution {
        let mut hs_offsets = vec![0u64];
        let mut a_reg = Vec::new();
        let mut b_reg = Vec::new();
        let mut cheb_centers = Vec::new();
        let mut cheb_radii = Vec::new();
        let mut active_offsets = vec![0u64];
        let mut f_z = Vec::new();
        let mut g_z = Vec::new();
        let mut region_flags = Vec::new();
        let dx = 2.0 / (nr as f64);
        for r in 0..nr {
            let x0 = -1.0 + (r as f64) * dx;
            let x1 = -1.0 + ((r + 1) as f64) * dx;
            a_reg.extend_from_slice(&[1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0]);
            b_reg.extend_from_slice(&[x1, -x0, 1.0, 1.0]);
            hs_offsets.push(b_reg.len() as u64);
            cheb_centers.extend_from_slice(&[0.5 * (x0 + x1), 0.0]);
            cheb_radii.push((0.5 * dx).min(1.0));
            active_offsets.push(0);
            f_z.extend_from_slice(&[0.0, 0.0]);
            g_z.push((r + 1) as f64);
            region_flags.push(RegionFlags::empty().bits());
        }
        ExplicitSolution {
            status: SolveStatus::Solved,
            problem_class: ProblemClass::StrictConvexQp,
            n: 1,
            m: 0,
            p: 2,
            min_norm_radius: 1e-7,
            theta_center: vec![0.0, 0.0],
            theta_scale: vec![1.0, 1.0],
            n_regions: nr,
            region_halfspace_offsets: hs_offsets,
            a_reg,
            b_reg,
            cheb_centers,
            cheb_radii_norm: cheb_radii,
            region_flags,
            active_offsets,
            active_indices: Vec::new(),
            f_z,
            g_z,
            aux: None,
            diagnostics: SolveDiagnostics::default(),
        }
    }

    #[test]
    fn test_bvh_small_leaf_and_avx2_entry_preconditions() {
        // Tiny 2-region BVH under BOTH U8Local (UltraSlim) and I16Global (MaxSpeed)
        // ensures leaf prefetch never computes OOB ptr::add(+64 / +128) past slice end.
        let sol2 = make_strip_partition_2d(2);
        for mode in [IndexMode::UltraSlim, IndexMode::MaxSpeed] {
            let cfg = IndexBuildConfig {
                mode,
                threads: 1,
                ..IndexBuildConfig::default()
            };
            let idx = ExactSearchIndex::build(&sol2, None, &cfg).expect("build 2cr");
            let mut ws = idx.make_workspace();
            let mut z = [0.0f64; 1];
            for tier in [CpuTier::active(), CpuTier::Scalar] {
                let r0 = idx.eval_into_with_tier(&[-0.5, 0.0], &mut z, &mut ws, tier);
                assert_eq!(r0.region_idx, Some(0));
                assert!((z[0] - 1.0).abs() < 1e-12);
                let r1 = idx.eval_into_with_tier(&[0.5, 0.0], &mut z, &mut ws, tier);
                assert_eq!(r1.region_idx, Some(1));
                assert!((z[0] - 2.0).abs() < 1e-12);
            }
        }

        // Safe `pub(crate)` AVX2 entry wrappers MUST enforce `tier >= Avx2Fma`,
        // `CpuTier::active() >= Avx2Fma`, and all slice/workspace preconditions before `unsafe`.
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            let sol72 = make_strip_partition_2d(72);
            let cfg = IndexBuildConfig {
                mode: IndexMode::ParetoSlim,
                n_offline_probes: 1024,
                threads: 1,
                ..IndexBuildConfig::default()
            };
            let idx = ExactSearchIndex::build(&sol72, None, &cfg).expect("build 72cr");
            assert!(idx.super_tree.is_some());

            // Passing `CpuTier::Scalar` MUST panic unconditionally (both AVX2 & FORCE_SCALAR).
            let mut ws = idx.make_workspace();
            let mut z = [0.0f64; 1];
            assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = simd_index::eval_single_fast_avx2_entry(
                    &idx,
                    &[0.0, 0.0],
                    &mut z,
                    &mut ws,
                    CpuTier::Scalar,
                );
            }))
            .is_err());
            let mut z_batch = [0.0f64; 12];
            assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                simd_index::eval_batch_amac12_avx2_entry(
                    &idx,
                    &[0.0; 24],
                    &mut z_batch,
                    None,
                    &mut ws,
                    CpuTier::Scalar,
                );
            }))
            .is_err());
            assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = simd_index::query_tier2_bvh_avx2_entry(
                    &idx,
                    &[0.0, 0.0],
                    &mut z,
                    &mut ws,
                    CpuTier::Scalar,
                );
            }))
            .is_err());

            if CpuTier::active() >= CpuTier::Avx2Fma {
                // Short `theta`, short `z_out`, non-multiple `thetas`, short `ws.q_f32` MUST panic.
                assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let _ = simd_index::eval_single_fast_avx2_entry(
                        &idx,
                        &[0.0],
                        &mut z,
                        &mut ws,
                        CpuTier::Avx2Fma,
                    );
                }))
                .is_err());
                assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let mut empty_z = [];
                    let _ = simd_index::eval_single_fast_avx2_entry(
                        &idx,
                        &[0.0, 0.0],
                        &mut empty_z,
                        &mut ws,
                        CpuTier::Avx2Fma,
                    );
                }))
                .is_err());
                assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    simd_index::eval_batch_amac12_avx2_entry(
                        &idx,
                        &[0.0; 3],
                        &mut z_batch,
                        None,
                        &mut ws,
                        CpuTier::Avx2Fma,
                    );
                }))
                .is_err());
                let mut bad_ws = idx.make_workspace();
                bad_ws.q_f32.clear();
                assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let _ = simd_index::query_tier2_bvh_avx2_entry(
                        &idx,
                        &[0.0, 0.0],
                        &mut z,
                        &mut bad_ws,
                        CpuTier::Avx2Fma,
                    );
                }))
                .is_err());
            } else {
                // Under `EMPQP_FORCE_SCALAR=1`, passing `CpuTier::Avx2Fma` MUST panic!
                assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let _ = simd_index::eval_single_fast_avx2_entry(
                        &idx,
                        &[0.0, 0.0],
                        &mut z,
                        &mut ws,
                        CpuTier::Avx2Fma,
                    );
                }))
                .is_err());
                assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    simd_index::eval_batch_amac12_avx2_entry(
                        &idx,
                        &[0.0; 24],
                        &mut z_batch,
                        None,
                        &mut ws,
                        CpuTier::Avx2Fma,
                    );
                }))
                .is_err());
                assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let _ = simd_index::query_tier2_bvh_avx2_entry(
                        &idx,
                        &[0.0, 0.0],
                        &mut z,
                        &mut ws,
                        CpuTier::Avx2Fma,
                    );
                }))
                .is_err());
            }
        }
    }

    #[test]
    fn test_tondel_ohdd_auto_eps_p20_q198_and_f32() {
        use crate::index::tondel_ohdd::{OhddPlanePrecision, OHDD_I16_SCALE};

        // p = 20 two-region partition covering [-1.98, 1.98]^20, split by oblique unit hyperplane
        // `a^T q = 0` passing right through `q_hat = [1.98; 20]` (|b| = 0 < 7.5 => stays I16!).
        let p = 20usize;
        let inv_sqrt_p = 1.0 / (p as f64).sqrt();
        let a_split: Vec<f64> = (0..p)
            .map(|j| if j % 2 == 0 { inv_sqrt_p } else { -inv_sqrt_p })
            .collect();
        let mut hs_offsets = vec![0u64];
        let mut a_reg = Vec::new();
        let mut b_reg = Vec::new();
        let mut cheb_centers = Vec::new();
        let mut cheb_radii = Vec::new();
        for side in 0..2 {
            // Box [-1.98, 1.98]^20
            for j in 0..p {
                let mut row_pos = vec![0.0; p];
                row_pos[j] = 1.0;
                a_reg.extend_from_slice(&row_pos);
                b_reg.push(1.98);
                let mut row_neg = vec![0.0; p];
                row_neg[j] = -1.0;
                a_reg.extend_from_slice(&row_neg);
                b_reg.push(1.98);
            }
            if side == 0 {
                a_reg.extend_from_slice(&a_split);
                b_reg.push(0.0);
                for &aj in &a_split {
                    cheb_centers.push(-0.5 * aj);
                }
            } else {
                for &aj in &a_split {
                    a_reg.push(-aj);
                }
                b_reg.push(0.0);
                for &aj in &a_split {
                    cheb_centers.push(0.5 * aj);
                }
            }
            hs_offsets.push(b_reg.len() as u64);
            cheb_radii.push(0.25);
        }
        let sol = ExplicitSolution {
            status: SolveStatus::Solved,
            problem_class: ProblemClass::StrictConvexQp,
            n: 1,
            m: 0,
            p,
            min_norm_radius: 1e-7,
            theta_center: vec![0.0; p],
            theta_scale: vec![1.0; p],
            n_regions: 2,
            region_halfspace_offsets: hs_offsets,
            a_reg,
            b_reg,
            cheb_centers,
            cheb_radii_norm: cheb_radii,
            region_flags: vec![RegionFlags::empty().bits(); 2],
            active_offsets: vec![0, 0, 0],
            active_indices: Vec::new(),
            f_z: vec![0.0; 2 * p],
            g_z: vec![1.0, 2.0],
            aux: None,
            diagnostics: SolveDiagnostics::default(),
        };
        let raw_wide = MpqpRaw {
            n: 1,
            m: 0,
            p,
            k_th: 0,
            n_eq: 0,
            flags: 0,
            h: vec![1.0],
            f: vec![0.0],
            f_th: vec![0.0; p],
            a: Vec::new(),
            b: Vec::new(),
            b_th: Vec::new(),
            thmin: vec![-1.98; p],
            thmax: vec![1.98; p],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: Vec::new(),
            meta_json: String::new(),
        };
        let centered = CenteredHalfspaces::build(&sol, Some(&raw_wide), 1).expect("centered p=20");
        let aabb = preprocess::RegionAabbBounds::build(&centered, 1e-8, false, 1);
        let canon = CanonicalPartition::build(&centered, 1e-11);

        let q198 = [1.98f64; 20];
        let q_l1 = 1.98 * (p as f64); // 39.6
        let worst_i16_err = (0.5 * q_l1 + 0.5 * (p as f64).sqrt()) / OHDD_I16_SCALE
            + (0.25 * (p as f64) + 0.5) / (OHDD_I16_SCALE * OHDD_I16_SCALE);

        let cfg_i16 = TondelOhddConfig {
            plane_precision: OhddPlanePrecision::I16,
            max_leaf: 1,
            threads: 1,
            ..TondelOhddConfig::default()
        };
        let ohdd_i16 = TondelOhdd::build(&centered, &aabb, &canon, None, &cfg_i16);
        assert_eq!(ohdd_i16.plane_precision, OhddPlanePrecision::I16);
        assert!(
            ohdd_i16.eps_frag > worst_i16_err,
            "I16 auto_eps {} must strictly cover p=20 q=[1.98;20] worst-case error {}",
            ohdd_i16.eps_frag,
            worst_i16_err
        );

        // Verify q_hat = [1.98; 20] visits BOTH adjacent regions (and slight +/- perturbations find their true region).
        let mut seen_at_boundary = Vec::new();
        ohdd_i16.visit_leaves(&q198, None, |regs| {
            seen_at_boundary.extend_from_slice(regs);
            None::<()>
        });
        assert!(
            seen_at_boundary.contains(&0) && seen_at_boundary.contains(&1),
            "I16 OHDD must visit both regions at boundary q=[1.98;20], got {:?}",
            seen_at_boundary
        );

        let mut q_r0 = q198;
        let mut q_r1 = q198;
        for j in 0..p {
            // Keep all components <= 1.98 while stepping strictly onto each side of `a^T q = 0`.
            if a_split[j] > 0.0 {
                q_r0[j] -= 1e-4;
            } else {
                q_r1[j] -= 1e-4;
            }
        }
        let mut found0 = false;
        ohdd_i16.visit_leaves(&q_r0, None, |regs| {
            if regs.contains(&0) {
                found0 = true;
                Some(())
            } else {
                None
            }
        });
        let mut found1 = false;
        ohdd_i16.visit_leaves(&q_r1, None, |regs| {
            if regs.contains(&1) {
                found1 = true;
                Some(())
            } else {
                None
            }
        });
        assert!(found0 && found1, "I16 OHDD missed region near q=[1.98;20]");

        // Also verify narrow-AABB (`[-1, 1]^20`, `max_q_l1 = 20`) still safely falls back to f64
        // when queried with `q_hat = [1.98; 20]` (`q_l1 = 39.6 > max_q_l1`).
        let centered_unit = CenteredHalfspaces::build(&sol, None, 1).expect("centered unit p=20");
        let aabb_unit = preprocess::RegionAabbBounds::build(&centered_unit, 1e-8, false, 1);
        let canon_unit = CanonicalPartition::build(&centered_unit, 1e-11);
        let ohdd_unit = TondelOhdd::build(&centered_unit, &aabb_unit, &canon_unit, None, &cfg_i16);
        let mut seen_unit = Vec::new();
        ohdd_unit.visit_leaves(&q198, None, |regs| {
            seen_unit.extend_from_slice(regs);
            None::<()>
        });
        assert!(
            seen_unit.contains(&0) && seen_unit.contains(&1),
            "I16 OHDD force_f64 guard must cover q=[1.98;20] beyond max_q_l1, got {:?}",
            seen_unit
        );

        // Verify F32 auto_eps also strictly covers `((p + 4) * 1.2e-7 * (1 + max_q_l1))`.
        let cfg_f32 = TondelOhddConfig {
            plane_precision: OhddPlanePrecision::F32,
            max_leaf: 1,
            threads: 1,
            ..TondelOhddConfig::default()
        };
        let ohdd_f32 = TondelOhdd::build(&centered, &aabb, &canon, None, &cfg_f32);
        let min_f32_err = ((p as f64) + 4.0) * 1.2e-7 * (1.0 + q_l1);
        assert!(
            ohdd_f32.eps_frag >= min_f32_err,
            "F32 auto_eps {} < required {}",
            ohdd_f32.eps_frag,
            min_f32_err
        );
    }

    #[test]
    fn test_explicit_evaluator_ohdd_bvh_fallback() {
        use crate::evaluator::ExplicitEvaluator;
        use crate::index::tondel_ohdd::OhddPlanePrecision;
        use empqp_core::types::{EvalStatus, FallbackPolicy};

        // 2-region table (nr = 2 <= 8192) split at x = 0.000015; at theta = [0.000020, 0.0],
        // I16 quantization rounds x to 0 < 0.000015 so primary OHDD leaf is ONLY {R0}.
        // With max_dual_branches = 0 (simulating OHDD dual-branch truncation) and
        // FallbackPolicy::ExplicitOnly, ONLY the sound BVH fallback recovers R1!
        let c = 0.000015f64;
        let sol = ExplicitSolution {
            status: SolveStatus::Solved,
            problem_class: ProblemClass::StrictConvexQp,
            n: 1,
            m: 0,
            p: 2,
            min_norm_radius: 1e-7,
            theta_center: vec![0.0, 0.0],
            theta_scale: vec![1.0, 1.0],
            n_regions: 2,
            region_halfspace_offsets: vec![0, 4, 8],
            a_reg: vec![
                1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0, // R0: [-1, c] x [-1, 1]
                1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0, // R1: [c, 1] x [-1, 1]
            ],
            b_reg: vec![c, 1.0, 1.0, 1.0, 1.0, -c, 1.0, 1.0],
            cheb_centers: vec![-0.5, 0.0, 0.5, 0.0],
            cheb_radii_norm: vec![0.49, 0.49],
            region_flags: vec![RegionFlags::empty().bits(); 2],
            active_offsets: vec![0, 0, 0],
            active_indices: Vec::new(),
            f_z: vec![0.0, 0.0, 0.0, 0.0],
            g_z: vec![1.0, 2.0],
            aux: None,
            diagnostics: SolveDiagnostics::default(),
        };

        let mut cfg = IndexBuildConfig {
            mode: IndexMode::TondelOhdd,
            tol: 1e-8,
            threads: 1,
            ..IndexBuildConfig::default()
        };
        cfg.ohdd.plane_precision = OhddPlanePrecision::I16;
        cfg.ohdd.max_leaf = 1;
        cfg.ohdd.max_dual_branches = 0;
        cfg.ohdd.threads = 1;

        let q_test = [0.000020f64, 0.0];
        // Confirm OHDD alone returns non-empty wrong leaf `{0}` at q_test.
        let idx = ExactSearchIndex::build(&sol, None, &cfg).expect("build ohdd idx");
        let ohdd = idx.tondel_ohdd().expect("ohdd built");
        let mut ohdd_cands = Vec::new();
        ohdd.visit_leaves(&q_test, None, |regs| {
            ohdd_cands.extend_from_slice(regs);
            None::<()>
        });
        assert_eq!(
            ohdd_cands,
            vec![0u32],
            "test setup must force OHDD to return non-empty wrong leaf [0]"
        );

        let ev =
            ExplicitEvaluator::with_config(sol, FallbackPolicy::ExplicitOnly, None, 1e-8, 0.0, cfg);
        let res = ev.evaluate(&q_test);
        assert_eq!(
            res.status,
            EvalStatus::HitExplicit,
            "ExplicitEvaluator BVH fallback must rescue OHDD miss/truncation"
        );
        assert_eq!(res.region_idx, Some(1));
        assert!((res.z[0] - 2.0).abs() < 1e-12);
    }

    #[test]
    fn test_tol_clamp_and_zero_normal_ath_parity() {
        // 72-region table so SuperTree IS active (exercising `prep_query_domain_inline_avx2`
        // on AVX2 AND `is_in_domain` on Scalar).
        let sol72 = make_strip_partition_2d(72);
        let base_raw = MpqpRaw {
            n: 1,
            m: 0,
            p: 2,
            k_th: 1,
            n_eq: 0,
            flags: 0,
            h: vec![1.0],
            f: vec![0.0],
            f_th: vec![0.0, 0.0],
            a: Vec::new(),
            b: Vec::new(),
            b_th: Vec::new(),
            thmin: vec![-1.0, -1.0],
            thmax: vec![1.0, 1.0],
            ath: vec![0.0, 0.0], // degenerate zero-normal row!
            bth: vec![-1.0],     // 0 <= -1 (infeasible!)
            eq: Vec::new(),
            meta_json: String::new(),
        };

        let cfg = IndexBuildConfig {
            mode: IndexMode::ParetoSlim,
            tol: -1.0, // negative tol must clamp to 0.0!
            n_offline_probes: 512,
            threads: 1,
            ..IndexBuildConfig::default()
        };

        let idx_infeas = ExactSearchIndex::build(&sol72, Some(&base_raw), &cfg).expect("infeas");
        assert_eq!(idx_infeas.tol(), 0.0);
        assert!(!idx_infeas
            .domain()
            .is_in_domain(&[0.0, 0.0], idx_infeas.tol()));
        let mut ws = idx_infeas.make_workspace();
        let mut z = [0.0f64; 1];
        for tier in [CpuTier::active(), CpuTier::Scalar] {
            let res = idx_infeas.eval_into_with_tier(&[0.0, 0.0], &mut z, &mut ws, tier);
            assert_eq!(
                res.region_idx, None,
                "zero-normal infeasible A_th row must fail closed on tier {tier}"
            );
        }

        // Feasible zero-normal row `0 <= 0` with negative `cfg.tol = -1.0` clamped to `0.0`:
        // BOTH AVX2 and Scalar must accept `[0.0, 0.0]` identically!
        let mut feas_raw = base_raw;
        feas_raw.bth = vec![0.0];
        let idx_feas = ExactSearchIndex::build(&sol72, Some(&feas_raw), &cfg).expect("feas");
        assert_eq!(idx_feas.tol(), 0.0);
        assert!(idx_feas.domain().is_in_domain(&[0.0, 0.0], idx_feas.tol()));
        let mut ws2 = idx_feas.make_workspace();
        let mut z_act = [0.0f64; 1];
        let mut z_sca = [0.0f64; 1];
        let r_act =
            idx_feas.eval_into_with_tier(&[0.0, 0.0], &mut z_act, &mut ws2, CpuTier::active());
        let r_sca =
            idx_feas.eval_into_with_tier(&[0.0, 0.0], &mut z_sca, &mut ws2, CpuTier::Scalar);
        assert!(r_act.region_idx.is_some());
        assert_eq!(r_act.region_idx, r_sca.region_idx);
        assert_eq!(z_act, z_sca);
    }

    #[test]
    fn test_index_tier_clamped_against_active() {
        // Explicit callers passing `CpuTier::Avx2Fma` / `Avx512` / `Neon` MUST clamp safely
        // against `CpuTier::active()` under BOTH default AVX2 and `EMPQP_FORCE_SCALAR=1`!
        let (raw9, sol9) = make_box_qp_9cr();
        let mut cfg9 = IndexBuildConfig::for_mode(IndexMode::ParetoSlim);
        cfg9.retain_exact_hrep = true;
        cfg9.threads = 1;
        let idx9 = ExactSearchIndex::build(&sol9, Some(&raw9), &cfg9).expect("build 9cr");

        let sol72 = make_strip_partition_2d(72);
        let mut cfg72 = IndexBuildConfig::for_mode(IndexMode::ParetoSlim);
        cfg72.hot_k = Some(32); // keep cold regions active to exercise ColdHrepI8 too
        cfg72.retain_exact_hrep = true;
        cfg72.n_offline_probes = 1024;
        cfg72.threads = 1;
        let idx72 = ExactSearchIndex::build(&sol72, None, &cfg72).expect("build 72cr");

        let tiers = [
            CpuTier::Scalar,
            CpuTier::Neon,
            CpuTier::Avx2Fma,
            CpuTier::Avx512,
        ];

        // 1. `ExactSearchIndex::{eval_into_with_tier, eval_batch_amac_with_tier, eval_region_eft106}`
        //    + `ExactHrepFallback::eval_law` + `SchurQpCore::compute_ru`
        let q9 = [0.15f64, -0.25];
        let mut ws9 = idx9.make_workspace();
        let mut z9_ref = [0.0f64; 2];
        let r9_ref = idx9.eval_into_with_tier(&q9, &mut z9_ref, &mut ws9, CpuTier::Scalar);
        assert!(r9_ref.region_idx.is_some());
        let reg9 = r9_ref.region_idx.unwrap();

        for tier in tiers {
            let mut z = [0.0f64; 2];
            let res = idx9.eval_into_with_tier(&q9, &mut z, &mut ws9, tier);
            assert_eq!(res.region_idx, Some(reg9));
            for i in 0..2 {
                assert!((z[i] - z9_ref[i]).abs() < 1e-12);
            }

            let mut z_eft = [0.0f64; 2];
            assert!(idx9.eval_region_eft106(reg9, &q9, &mut z_eft, &mut ws9, tier));
            for i in 0..2 {
                assert!((z_eft[i] - z9_ref[i]).abs() < 1e-12);
            }

            let eh = idx9.exact_hrep().expect("exact_hrep retained");
            let mut z_eh = [0.0f64; 2];
            assert!(eh.eval_law(
                2,
                2,
                reg9,
                &q9,
                &mut z_eh,
                EvalPrecision::AdaptiveEft106,
                tier
            ));
            for i in 0..2 {
                assert!((z_eh[i] - z9_ref[i]).abs() < 1e-12);
            }

            let qp = idx9.qp_core().expect("qp_core present");
            let mut ru = vec![0.0f64; 8];
            let mut vl = [0u64; 2];
            let mut vs = [0u64; 2];
            qp.compute_ru(&q9, &mut ru, None, &mut vl, &mut vs, tier);
        }

        // 2. SuperTree + HotAtlas + ColdHrepI8 + KdopBvh + batch AMAC with explicit `Avx2Fma`
        let mut thetas = Vec::with_capacity(16 * 2);
        for i in 0..16 {
            let x = -0.95 + 1.90 * (i as f64) / 15.0;
            thetas.push(x);
            thetas.push(0.0);
        }
        let mut z_sca = vec![0.0f64; 16];
        let mut r_sca = vec![u32::MAX; 16];
        idx72.eval_batch_amac_with_tier(&thetas, &mut z_sca, Some(&mut r_sca), CpuTier::Scalar);
        assert!(r_sca.iter().all(|&r| r < 72));

        let mut ws72 = idx72.make_workspace();
        for tier in tiers {
            let mut z_b = vec![0.0f64; 16];
            let mut r_b = vec![u32::MAX; 16];
            idx72.eval_batch_amac_with_tier(&thetas, &mut z_b, Some(&mut r_b), tier);
            assert_eq!(r_b, r_sca);
            for i in 0..16 {
                assert!((z_b[i] - z_sca[i]).abs() < 1e-12);
            }

            let mut z1 = [0.0f64; 1];
            let r1 = idx72.eval_into_with_tier(&[0.25, 0.0], &mut z1, &mut ws72, tier);
            assert!(r1.region_idx.is_some());
            let reg1 = r1.region_idx.unwrap();
            let mut z1_eft = [0.0f64; 1];
            assert!(idx72.eval_region_eft106(reg1, &[0.25, 0.0], &mut z1_eft, &mut ws72, tier));
            assert!((z1_eft[0] - z1[0]).abs() < 1e-12);

            let q_hat = [0.25f64, 0.0];
            let q_f32 = [0.25f32, 0.0];
            let q_i16 = simd_index::prep_super_q_i16(&q_hat, tier);
            let st = idx72.super_tree().expect("super_tree built");
            let lid = st.route_q(&q_i16, &q_f32, tier);
            assert_ne!(lid, u32::MAX);

            let bvh = idx72.kdop_bvh().expect("bvh built");
            let mut visited = 0usize;
            bvh.visit_leaves(&q_hat, tier, |regs, _lis| {
                visited += regs.len();
                None::<()>
            });
            assert!(visited > 0);

            let _ = idx72
                .hot_atlas()
                .screen_hrep_3state(0, &q_hat, &q_f32, tier);
            idx72.hot_atlas().eval_law(0, &[0.25, 0.0], &mut z1, tier);
            let mval = idx72.cold_hrep_i8().reg_meta[reg1];
            if (mval & 0x8000_0000u32) == 0 {
                let _ = idx72.cold_hrep_i8().pass_single(reg1, mval, &q_hat, tier);
            }
        }

        // 3. `nr = 520 > 512` exercises the actual 12-way AMAC pipeline (`eval_batch_amac_with_tier`)
        //    under BOTH AVX2 and `EMPQP_FORCE_SCALAR=1` even when caller passes `CpuTier::Avx2Fma`.
        let sol520 = make_strip_partition_2d(520);
        let mut cfg520 = IndexBuildConfig::for_mode(IndexMode::ParetoSlim);
        cfg520.n_offline_probes = 1024;
        cfg520.threads = 1;
        let idx520 = ExactSearchIndex::build(&sol520, None, &cfg520).expect("build 520cr");
        let mut z520_sca = vec![0.0f64; 16];
        let mut r520_sca = vec![u32::MAX; 16];
        idx520.eval_batch_amac_with_tier(
            &thetas,
            &mut z520_sca,
            Some(&mut r520_sca),
            CpuTier::Scalar,
        );
        assert!(r520_sca.iter().all(|&r| r < 520));
        for tier in tiers {
            let mut z_b = vec![0.0f64; 16];
            let mut r_b = vec![u32::MAX; 16];
            idx520.eval_batch_amac_with_tier(&thetas, &mut z_b, Some(&mut r_b), tier);
            assert_eq!(r_b, r520_sca);
            for i in 0..16 {
                assert!((z_b[i] - z520_sca[i]).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn test_tondel_ohdd_nr65_zero_dual_branches_keeps_bvh_fallback() {
        use crate::evaluator::ExplicitEvaluator;
        use crate::index::tondel_ohdd::OhddPlanePrecision;
        use empqp_core::types::{EvalStatus, FallbackPolicy};

        // Build an `nr = 65` (> 64) 2D strip partition spanning [-1, 1] x [-1, 1] with a boundary
        // placed at `x = 0.000015` between strip 32 and strip 33 so `I16` quantization rounds
        // `q_test = [0.000020, 0.0]` onto the left side of that split.
        let nr = 65usize;
        let c = 0.000015f64;
        let mut edges = Vec::with_capacity(nr + 1);
        for i in 0..=32 {
            edges.push(-1.0 + (1.0 + c) * (i as f64) / 32.0);
        }
        for i in 1..=33 {
            edges.push(c + (1.0 - c) * (i as f64) / 33.0);
        }
        assert_eq!(edges.len(), nr + 1);
        assert!((edges[32] - c).abs() < 1e-15);

        let mut hs_offsets = vec![0u64];
        let mut a_reg = Vec::new();
        let mut b_reg = Vec::new();
        let mut cheb_centers = Vec::new();
        let mut cheb_radii = Vec::new();
        let mut g_z = Vec::new();
        for r in 0..nr {
            let lo = edges[r];
            let hi = edges[r + 1];
            a_reg.extend_from_slice(&[1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0]);
            b_reg.extend_from_slice(&[hi, -lo, 1.0, 1.0]);
            hs_offsets.push(b_reg.len() as u64);
            cheb_centers.push(0.5 * (lo + hi));
            cheb_centers.push(0.0);
            cheb_radii.push(0.5 * (hi - lo));
            g_z.push((r + 1) as f64);
        }
        let sol = ExplicitSolution {
            status: SolveStatus::Solved,
            problem_class: ProblemClass::StrictConvexQp,
            n: 1,
            m: 0,
            p: 2,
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
            active_offsets: vec![0; nr + 1],
            active_indices: Vec::new(),
            f_z: vec![0.0; nr * 2],
            g_z,
            aux: None,
            diagnostics: SolveDiagnostics::default(),
        };

        // 1. `F64` TondelOhdd with `nr = 65, max_dual_branches = 0` MUST still retain `kdop_bvh()`.
        let mut cfg_f64 = IndexBuildConfig::for_mode(IndexMode::TondelOhdd);
        cfg_f64.ohdd.plane_precision = OhddPlanePrecision::F64;
        cfg_f64.ohdd.max_dual_branches = 0;
        cfg_f64.ohdd.max_leaf = 1;
        cfg_f64.threads = 1;
        let idx_f64 = ExactSearchIndex::build(&sol, None, &cfg_f64).expect("build nr=65 f64 ohdd");
        assert!(
            idx_f64.kdop_bvh().is_some(),
            "TondelOhdd (nr=65, max_dual_branches=0, F64) must retain lightweight BVH fallback"
        );

        // 2. `I16` TondelOhdd with `nr = 65, max_dual_branches = 0` MUST retain `kdop_bvh()`
        //    and rescue quantized miss `q_test = [0.000020, 0.0]` in BOTH `ExactSearchIndex`
        //    and `ExplicitEvaluator(FallbackPolicy::ExplicitOnly)`.
        let mut cfg_i16 = IndexBuildConfig::for_mode(IndexMode::TondelOhdd);
        cfg_i16.ohdd.plane_precision = OhddPlanePrecision::I16;
        cfg_i16.ohdd.max_dual_branches = 0;
        cfg_i16.ohdd.max_leaf = 1;
        cfg_i16.threads = 1;
        let idx_i16 = ExactSearchIndex::build(&sol, None, &cfg_i16).expect("build nr=65 i16 ohdd");
        assert!(
            idx_i16.kdop_bvh().is_some(),
            "TondelOhdd (nr=65, max_dual_branches=0, I16) must retain lightweight BVH fallback"
        );

        let q_test = [0.000020f64, 0.0]; // strictly inside region 32 ([c, edges[33]])
        let mut ws = idx_i16.make_workspace();
        let mut z = [0.0f64; 1];
        for tier in [CpuTier::Avx2Fma, CpuTier::Scalar] {
            let res = idx_i16.eval_into_with_tier(&q_test, &mut z, &mut ws, tier);
            assert_eq!(res.region_idx, Some(32));
            assert!((z[0] - 33.0).abs() < 1e-12);
        }

        let ev = ExplicitEvaluator::with_config(
            sol.clone(),
            FallbackPolicy::ExplicitOnly,
            None,
            1e-8,
            0.0,
            cfg_i16,
        );
        let ev_res = ev.evaluate(&q_test);
        assert_eq!(ev_res.status, EvalStatus::HitExplicit);
        assert_eq!(ev_res.region_idx, Some(32));
        assert!((ev_res.z[0] - 33.0).abs() < 1e-12);

        // Verify all 65 region centers evaluate exactly via both `idx_f64` and `ev`.
        for r in 0..nr {
            let th = [sol.cheb_centers[2 * r], sol.cheb_centers[2 * r + 1]];
            let r_idx = idx_f64.eval_into(&th, &mut z, &mut ws);
            assert_eq!(r_idx.region_idx, Some(r));
            assert!((z[0] - (r + 1) as f64).abs() < 1e-12);
            let r_ev = ev.evaluate(&th);
            assert_eq!(r_ev.status, EvalStatus::HitExplicit);
            assert_eq!(r_ev.region_idx, Some(r));
            assert!((r_ev.z[0] - (r + 1) as f64).abs() < 1e-12);
        }
    }

    #[test]
    fn test_wcet_exact_cold_hrep_f64_dedup_margin_and_nan() {
        // 1. Test canonical plane deduplication + opposing facet sign flip on 2D grid (p = 2).
        let sol2 = make_grid_solution_nr(4); // 16 adjacent squares sharing internal walls
        let centered2 = CenteredHalfspaces::build(&sol2, None, 1).expect("centered2");
        let audit2 = RawLawAudit::run(&sol2, None, 1e-8, 1);
        let hot2 = ParetoHotAtlas::build(
            &sol2,
            &centered2,
            &audit2,
            &[],
            0,
            0,
            HotLawMode::FullF64,
            1e-8,
            1,
        );
        let exact2 = ExactColdHrepF64::build(&centered2, &hot2, f64::INFINITY, true, 1e-8);
        assert!(exact2.enabled);
        let total_facets2 = centered2.b_hat.len();
        // 4x4 grid has 64 facets across 16 cells, but only 10 unique grid lines (5 vertical + 5 horizontal)!
        assert!(
            exact2.num_planes() < total_facets2 / 3,
            "expected strong canonical dedup: planes={} vs total_facets={}",
            exact2.num_planes(),
            total_facets2
        );
        assert!(exact2.memory_bytes() > 0);

        for r in 0..sol2.n_regions {
            let cr = &centered2.norm_cheb_centers[r * 2..(r + 1) * 2];
            let ql1: f64 = cr.iter().map(|v| v.abs()).sum();
            let m_in = exact2.margin_region(r, cr, ql1);
            assert!(
                m_in < 0.0,
                "cheb center must be strictly interior (got {m_in})"
            );
            assert!(exact2.pass_region(r, cr, ql1));
            // Adjacent cell must be provably rejected (`INFINITY`).
            let other = (r + 1) % sol2.n_regions;
            assert_eq!(exact2.margin_region(other, cr, ql1), f64::INFINITY);
            assert!(!exact2.pass_region(other, cr, ql1));
        }

        // Borderline margins: drift <= EXACT_IMMED_EPS vs deferred (EXACT_IMMED_EPS, tol_eff] vs outside.
        // Region 0 is [-1.0, -0.5] x [-1.0, -0.5] in normalized space (since domain is [-1, 1]^2).
        let q_drift = [-0.5 + 1.0e-11, -0.75];
        let m_drift = exact2.margin_region(0, &q_drift, q_drift[0].abs() + q_drift[1].abs());
        assert!(
            m_drift > 0.0 && m_drift <= EXACT_IMMED_EPS,
            "tiny drift must stay <= EXACT_IMMED_EPS: {m_drift:e}"
        );
        let q_defer = [-0.5 + 5.0e-9, -0.75];
        let m_defer = exact2.margin_region(0, &q_defer, q_defer[0].abs() + q_defer[1].abs());
        assert!(
            m_defer > EXACT_IMMED_EPS && m_defer < f64::INFINITY,
            "borderline neighbor must fall in (EXACT_IMMED_EPS, tol_eff]: {m_defer:e}"
        );
        let q_out = [-0.5 + 1.0e-6, -0.75];
        assert_eq!(
            exact2.margin_region(0, &q_out, q_out[0].abs() + q_out[1].abs()),
            f64::INFINITY
        );

        // Fail-closed on NaN, Inf, negative q_l1, and short slice.
        assert_eq!(
            exact2.margin_region(0, &[f64::NAN, 0.0], 1.0),
            f64::INFINITY
        );
        assert_eq!(
            exact2.margin_region(0, &[f64::INFINITY, 0.0], 1.0),
            f64::INFINITY
        );
        assert_eq!(
            exact2.margin_region(0, &[-0.75, -0.75], f64::NAN),
            f64::INFINITY
        );
        assert_eq!(
            exact2.margin_region(0, &[-0.75, -0.75], f64::INFINITY),
            f64::INFINITY
        );
        assert_eq!(
            exact2.margin_region(0, &[-0.75, -0.75], -1.0),
            f64::INFINITY
        );
        assert_eq!(exact2.margin_region(0, &[-0.75], 1.0), f64::INFINITY);

        // 2. Test specialized unrolled `p == 6` path (interior, outside, NaN, Inf).
        let p6 = 6usize;
        let mut a6 = Vec::new();
        let mut b6 = Vec::new();
        let mut hs_off6 = vec![0u64];
        let mut cc6 = Vec::new();
        let mut cr6 = Vec::new();
        let mut fz6 = Vec::new();
        let mut gz6 = Vec::new();
        for r in 0..2usize {
            let (lo0, hi0) = if r == 0 { (-1.0, 0.0) } else { (0.0, 1.0) };
            for d in 0..p6 {
                let (lo, hi) = if d == 0 { (lo0, hi0) } else { (-1.0, 1.0) };
                let mut row_hi = vec![0.0; p6];
                row_hi[d] = 1.0;
                a6.extend_from_slice(&row_hi);
                b6.push(hi);
                let mut row_lo = vec![0.0; p6];
                row_lo[d] = -1.0;
                a6.extend_from_slice(&row_lo);
                b6.push(-lo);
            }
            hs_off6.push(b6.len() as u64);
            cc6.extend_from_slice(&[0.5 * (lo0 + hi0), 0.0, 0.0, 0.0, 0.0, 0.0]);
            cr6.push(0.5);
            fz6.extend_from_slice(&[0.0; 6]);
            gz6.push((r + 1) as f64);
        }
        let sol6 = ExplicitSolution {
            status: SolveStatus::Solved,
            problem_class: ProblemClass::StrictConvexQp,
            n: 1,
            m: 0,
            p: p6,
            min_norm_radius: 1e-7,
            theta_center: vec![0.0; p6],
            theta_scale: vec![1.0; p6],
            n_regions: 2,
            region_halfspace_offsets: hs_off6,
            a_reg: a6,
            b_reg: b6,
            cheb_centers: cc6,
            cheb_radii_norm: cr6,
            region_flags: vec![RegionFlags::empty().bits(); 2],
            active_offsets: vec![0, 0, 0],
            active_indices: Vec::new(),
            f_z: fz6,
            g_z: gz6,
            aux: None,
            diagnostics: SolveDiagnostics::default(),
        };
        let centered6 = CenteredHalfspaces::build(&sol6, None, 1).expect("centered6");
        let audit6 = RawLawAudit::run(&sol6, None, 1e-8, 1);
        let hot6 = ParetoHotAtlas::build(
            &sol6,
            &centered6,
            &audit6,
            &[],
            0,
            0,
            HotLawMode::FullF64,
            1e-8,
            1,
        );
        let exact6 = ExactColdHrepF64::build(&centered6, &hot6, f64::INFINITY, true, 1e-8);
        assert!(exact6.enabled);
        // 24 total facets across 2 6D boxes share 11 walls + 1 opposing wall = 13 unique planes!
        assert_eq!(exact6.num_planes(), 13);
        let q6_in0 = [-0.5f64, 0.1, -0.2, 0.3, -0.4, 0.25];
        let q6_l1: f64 = q6_in0.iter().map(|v| v.abs()).sum();
        assert!(exact6.margin_region(0, &q6_in0, q6_l1) < 0.0);
        assert_eq!(exact6.margin_region(1, &q6_in0, q6_l1), f64::INFINITY);
        assert_eq!(
            exact6.margin_region(0, &[f64::NAN, 0.0, 0.0, 0.0, 0.0, 0.0], 1.0),
            f64::INFINITY
        );
        assert_eq!(
            exact6.margin_region(0, &[0.0, f64::INFINITY, 0.0, 0.0, 0.0, 0.0], 1.0),
            f64::INFINITY
        );
    }

    #[test]
    fn test_wcet_maxspeed_exact_immed_eps_and_supertree_cheb_reps() {
        // 1. Verify clean 2-profile split defaults on IndexBuildConfig.
        let cfg_ps = IndexBuildConfig::for_mode(IndexMode::ParetoSlim);
        assert_eq!(cfg_ps.bvh_order_mode, 2);
        assert_eq!(cfg_ps.bvh_local_slab_max_count, 0);
        assert_eq!(cfg_ps.bvh_local_slab_dirs, 0);
        assert!(!cfg_ps.exact_cold_hrep);
        assert_eq!(cfg_ps.supertree_cheb_reps, 0);
        assert_eq!(cfg_ps.nbr_hot_extra_cap, 8);
        assert_eq!(cfg_ps.nbr_cold_extra_cap, 8);

        let cfg_ms = IndexBuildConfig::for_mode(IndexMode::MaxSpeed);
        assert_eq!(cfg_ms.bvh_order_mode, 2);
        assert_eq!(cfg_ms.bvh_local_slab_max_count, 16_384);
        assert_eq!(cfg_ms.bvh_local_slab_dirs, 2);
        assert!(cfg_ms.exact_cold_hrep);
        assert!(cfg_ms.exact_cold_cover_hot);
        assert_eq!(cfg_ms.supertree_cheb_reps, 1);
        assert_eq!(cfg_ms.s0_cold_extra_cap, 64);
        assert_eq!(cfg_ms.nbr_hot_extra_cap, 24);
        assert_eq!(cfg_ms.nbr_cold_extra_cap, 24);

        for other_mode in [IndexMode::UltraSlim, IndexMode::TondelOhdd] {
            let cfg_o = IndexBuildConfig::for_mode(other_mode);
            assert_eq!(cfg_o.bvh_local_slab_max_count, 0);
            assert_eq!(cfg_o.bvh_local_slab_dirs, 0);
        }

        // 2. Build a 100-region partition containing 20 ultra-thin `1e-5` slivers (that receive
        //    zero uniform probes) alongside 80 normal cells, exercising `supertree_cheb_reps = 1`,
        //    `ExactColdHrepF64` (`cover_hot = true`), `EXACT_IMMED_EPS` deferral, and `order_mode = 2`.
        let p = 2usize;
        let n = 2usize;
        let mut x_edges = Vec::new();
        // 20 thin slivers of width 1e-5 clustered near x = 0, plus 80 wide intervals.
        for i in 0..40usize {
            x_edges.push(-1.0 + 0.9999 * (i as f64) / 40.0);
        }
        for i in 0..20usize {
            x_edges.push(-0.0001 + (i as f64) * 1.0e-5);
        }
        for i in 0..=40usize {
            x_edges.push(0.0001 + 0.9999 * (i as f64) / 40.0);
        }
        let nr = x_edges.len() - 1;
        assert_eq!(nr, 100);
        let mut hs_offsets = vec![0u64];
        let mut a_reg = Vec::new();
        let mut b_reg = Vec::new();
        let mut cheb_centers = Vec::new();
        let mut cheb_radii = Vec::new();
        let mut active_offsets = vec![0u64];
        let mut f_z = Vec::new();
        let mut g_z = Vec::new();
        for r in 0..nr {
            let (lx, hx) = (x_edges[r], x_edges[r + 1]);
            a_reg.extend_from_slice(&[1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0]);
            b_reg.extend_from_slice(&[hx, -lx, 1.0, 1.0]);
            hs_offsets.push(b_reg.len() as u64);
            cheb_centers.extend_from_slice(&[0.5 * (lx + hx), 0.0]);
            cheb_radii.push((0.5 * (hx - lx)).min(1.0));
            active_offsets.push(0u64);
            f_z.extend_from_slice(&[1.0, 0.0, 0.0, 1.0]);
            g_z.extend_from_slice(&[(r + 1) as f64, -(r as f64)]);
        }
        let sol = ExplicitSolution {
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
            active_offsets,
            active_indices: Vec::new(),
            f_z,
            g_z,
            aux: None,
            diagnostics: SolveDiagnostics::default(),
        };

        let mut cfg_m = IndexBuildConfig::for_mode(IndexMode::MaxSpeed);
        cfg_m.hot_k = Some(30); // Force 70 regions into ColdHrepI8 + ExactColdHrepF64
        cfg_m.n_offline_probes = 4_096;
        cfg_m.threads = 1;
        let idx_m = ExactSearchIndex::build(&sol, None, &cfg_m).expect("build MaxSpeed sliver idx");
        assert!(idx_m.super_tree().is_some());
        assert!(idx_m.exact_cold_hrep_f64().enabled);
        assert_eq!(idx_m.kdop_bvh().unwrap().order_mode, 2);

        let mem_m = idx_m.memory_report();
        assert!(mem_m.exact_cold_hrep_bytes > 0);
        assert_eq!(
            mem_m.cold_hrep_i8_bytes,
            idx_m.cold_hrep_i8().memory_bytes() + mem_m.exact_cold_hrep_bytes
        );

        let mut cfg_p = IndexBuildConfig::for_mode(IndexMode::ParetoSlim);
        cfg_p.hot_k = Some(30);
        cfg_p.n_offline_probes = 4_096;
        cfg_p.threads = 1;
        let idx_p =
            ExactSearchIndex::build(&sol, None, &cfg_p).expect("build ParetoSlim sliver idx");
        assert!(!idx_p.exact_cold_hrep_f64().enabled);
        assert_eq!(idx_p.memory_report().exact_cold_hrep_bytes, 0);
        assert_eq!(idx_p.kdop_bvh().unwrap().order_mode, 2);
        assert!(!idx_p.kdop_bvh().unwrap().has_local_slabs());
        assert!(idx_p.kdop_bvh().unwrap().local_slabs.is_empty());

        // Query every sliver center, near-facet boundary point (`+1e-9` deferral test), and normal cell
        // across BOTH `CpuTier::active()`, `CpuTier::Scalar`, and `eval_batch_amac`!
        let mut queries = Vec::new();
        for r in 0..nr {
            let lx = x_edges[r];
            let hx = x_edges[r + 1];
            let cx = 0.5 * (lx + hx);
            queries.push(([cx, 0.123], r, false));
            // Point inside region `r` within `2e-9` of its right boundary (triggers EXACT_IMMED_EPS
            // deferral on neighbor `r + 1` while `r` is strictly interior!).
            if hx - lx > 1e-8 {
                queries.push(([hx - 2.0e-9, -0.25], r, true));
            }
        }
        let mut ws = idx_m.make_workspace();
        let mut z_a = [0.0f64; 2];
        let mut z_s = [0.0f64; 2];
        let mut batch_th = Vec::with_capacity(queries.len() * 2);
        for &(th, want_r, near_right_bdy) in &queries {
            batch_th.extend_from_slice(&th);
            let ra = idx_m.eval_into_with_tier(&th, &mut z_a, &mut ws, CpuTier::active());
            let rs = idx_m.eval_into_with_tier(&th, &mut z_s, &mut ws, CpuTier::Scalar);
            assert_eq!(
                ra.region_idx,
                Some(want_r),
                "MaxSpeed active must pick strictly interior r={want_r} (EXACT_IMMED_EPS deferral)"
            );
            assert_eq!(
                rs.region_idx,
                Some(want_r),
                "MaxSpeed scalar must pick strictly interior r={want_r} (EXACT_IMMED_EPS deferral)"
            );
            assert!((z_a[0] - z_s[0]).abs() < 1e-12 && (z_a[1] - z_s[1]).abs() < 1e-12);

            let rp = idx_p.eval_into_with_tier(&th, &mut z_s, &mut ws, CpuTier::active());
            if near_right_bdy && want_r + 1 < nr {
                // Without ExactColdHrepF64 deferral, `2e-9 <= tol=1e-8` permits adjacent `want_r + 1`.
                assert!(
                    rp.region_idx == Some(want_r) || rp.region_idx == Some(want_r + 1),
                    "ParetoSlim boundary unexpected region: {:?} (want {want_r} or {})",
                    rp.region_idx,
                    want_r + 1
                );
            } else {
                assert_eq!(
                    rp.region_idx,
                    Some(want_r),
                    "ParetoSlim active miss on center r={want_r}"
                );
            }
        }
        let mut z_amac = vec![0.0f64; queries.len() * 2];
        let mut r_amac = vec![u32::MAX; queries.len()];
        idx_m.eval_batch_amac(&batch_th, &mut z_amac, Some(&mut r_amac));
        for (i, &(_, want_r, _)) in queries.iter().enumerate() {
            assert_eq!(r_amac[i], want_r as u32, "AMAC mismatch on query {i}");
        }

        // 3. Also test real MpqpRaw + SchurQpCore cached KKT (`QueryKktCache`, Higham fast KKT,
        //    `fast_saddle_verify_vertex_cached`, `fast_saddle_verify_general_cached`) under MaxSpeed!
        let (raw9, sol9) = make_box_qp_9cr();
        let mut cfg9 = IndexBuildConfig::for_mode(IndexMode::MaxSpeed);
        cfg9.hot_k = Some(2); // Force 7 regions through Cold + ExactColdHrepF64 + cached Schur KKT
        cfg9.threads = 1;
        let idx9 = ExactSearchIndex::build(&sol9, Some(&raw9), &cfg9).expect("build MaxSpeed 9cr");
        assert!(idx9.exact_cold_hrep_f64().enabled);
        let mut ws9 = idx9.make_workspace();
        for &(t0, t1) in &[
            (0.0, 0.0),
            (0.9, 0.9),
            (-0.9, 0.9),
            (0.4 + 1e-9, -0.4 - 1e-9),
            (-0.85, -0.85),
        ] {
            let th = [t0, t1];
            let mut za = [0.0; 2];
            let mut zs = [0.0; 2];
            let ra = idx9.eval_into_with_tier(&th, &mut za, &mut ws9, CpuTier::active());
            let rs = idx9.eval_into_with_tier(&th, &mut zs, &mut ws9, CpuTier::Scalar);
            assert!(ra.region_idx.is_some());
            assert!(rs.region_idx.is_some());
            let want = [t0.clamp(-0.4, 0.4), t1.clamp(-0.4, 0.4)];
            assert!((za[0] - want[0]).abs() < 1e-10 && (za[1] - want[1]).abs() < 1e-10);
            assert!((zs[0] - want[0]).abs() < 1e-10 && (zs[1] - want[1]).abs() < 1e-10);
        }
    }
}
