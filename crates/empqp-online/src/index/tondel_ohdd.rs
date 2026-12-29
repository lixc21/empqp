//! Next-generation zero-backtracking Tøndel BST / Oblique Hyperplane Decision Diagram (OHDD).
//!
//! # Architectural Boundary
//! Single Source of Truth for exact hyperplane-splitting binary decision trees & DAGs consumed by:
//! - [`crate::index::ExactSearchIndex`] (`IndexMode::TondelOhdd`),
//! - [`crate::hybrid::HybridEvaluator`] (Top-K Stage-1 exact hyperplane tree),
//! - `empqp-codegen-c` (freestanding zero-heap C99 `DictNode12` + `vEB/B4` plane-dictionary emission).
//!
//! Features:
//! - `#![forbid(unsafe_code)]`;
//! - Sound 4-stage classification (`Canonical Facet ID -> Tilted-Facet Interval Bound + Clipped
//!   AABB -> Chebyshev Ball / Extreme Vertices -> Certified StackDualSimplex64 LP`);
//! - `Tondel`, `SahRaw`, `SahBal`, `SahBeta`, and `ZeroSplit` split objectives;
//! - Sound 128-bit Zobrist subset DAG memoization (`enable_ohdd_dag`);
//! - `12 B` [`DictNode12`] global plane dictionary in `Dfs`, `Bfs`, `BlockedB4`, or recursive `Veb`
//!   cache-oblivious layout with BFS-ordered hot planes (`F64`, `F32`, or `I16`);
//! - Calibrated `eps_frag` bounded dual-branch guard for `0` misses on quantized boundaries;
//! - Exact static [`OhddWcetStats`] bounds.

#![forbid(unsafe_code)]

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;

use empqp_core::cpu::fmadd;

use crate::index::preprocess::{
    lp_certified_max_support, CanonicalPartition, CanonicalPlane, CenteredHalfspaces,
    RegionAabbBounds, SupportLpScratch,
};

/// Bit 31 set on a child handle indicates an index into [`TondelOhdd::leaves`].
pub const OHDD_LEAF_BIT: u32 = 0x8000_0000u32;
/// Mask extracting the 31-bit node or leaf index.
pub const OHDD_IDX_MASK: u32 = 0x7FFF_FFFFu32;
/// Scale factor `2^14` for `I16` quantized oblique hyperplanes (`a_q * q_q <= b_q` without `i32` overflow).
pub const OHDD_I16_SCALE: f64 = 16_384.0;

/// Split scoring objective for [`TondelOhdd`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum OhddSplitObjective {
    /// Classical Tøndel min-max depth: `min max(|L|, |R|)`.
    Tondel,
    /// Balance-guarded SAH (`min(nL_only, nR_only) >= bal_frac * |S|`).
    SahBal,
    /// Exact tree-size branching exponent `beta(pL, pR) + beta_eta * max(pL, pR)`.
    SahBeta,
}

/// Memory ordering of internal [`DictNode12`] nodes.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum OhddLayoutOrder {
    /// 4-level 15-node mini-trees packed contiguously.
    BlockedB4,
    /// Recursive cache-oblivious van Emde Boas (`vEB`) layout.
    Veb,
}

/// Numerical storage format for the global plane dictionary.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum OhddPlanePrecision {
    /// Full IEEE-754 `f64` planes (`(p + 1) * 8` B/plane).
    F64,
    /// Centered `f32` planes (`(p + 1) * 4` B/plane, guarded by `eps_frag`).
    F32,
    /// Centered `i16` normals + `i32` RHS (`2*p + 4` B/plane, guarded by `eps_frag`).
    I16,
}

/// Ultra-compact `12 B` internal OHDD/BST node (`5.33` nodes per 64B cache line).
///
/// `left` and `right` have [`OHDD_LEAF_BIT`] set if pointing into [`TondelOhdd::leaves`],
/// otherwise they index directly into [`TondelOhdd::nodes`].
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct DictNode12 {
    pub plane_id: u32,
    pub left: u32,
    pub right: u32,
}

/// Leaf span `[off .. off + cnt]` inside [`TondelOhdd::leaf_regions`].
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct OhddLeafSpan {
    pub off: u32,
    pub cnt: u32,
}

/// Exact static worst-case execution time & structural summary for [`TondelOhdd`].
#[derive(Clone, Debug, Default)]
pub struct OhddWcetStats {
    pub n_internal: usize,
    pub n_leaves: usize,
    pub n_used_planes: usize,
    pub max_depth: usize,
    pub avg_leaf_depth: f64,
    pub max_leaf_size: usize,
    pub mean_leaf_size: f64,
    pub total_leaf_region_refs: usize,
    pub dup_factor: f64,
    pub dag_internal_merges: u64,
    pub dag_leaf_merges: u64,
    pub aborted: bool,
    /// Worst-case root-to-leaf dot-product FLOPs (`max_depth * 2 * p`, single path).
    pub worst_case_dot_flops: usize,
    /// Worst-case total H-rep halfspaces tested inside any single leaf (static C99 WCET bound).
    pub max_leaf_halfspaces: usize,
    /// Worst-case total dot-product FLOPs `(max_depth + max_leaf_halfspaces) * 2 * p`.
    pub worst_case_total_dot_flops: usize,
}

/// Build & query configuration for [`TondelOhdd`].
#[derive(Copy, Clone, Debug)]
pub struct TondelOhddConfig {
    pub objective: OhddSplitObjective,
    pub layout: OhddLayoutOrder,
    pub plane_precision: OhddPlanePrecision,
    pub sah_lambda: f64,
    pub bal_frac: f64,
    pub beta_eta: f64,
    pub max_leaf: usize,
    pub max_depth: usize,
    pub max_nodes: usize,
    /// Enable sound 128-bit Zobrist subset DAG memoization.
    pub enable_ohdd_dag: bool,
    /// Include coordinate-axis median fallback planes (guarantees progress even without shared facets).
    pub allow_axis_medians: bool,
    pub max_cand_planes: usize,
    pub refine_topk_lp: usize,
    pub sample_cap: usize,
    pub class_eps: f64,
    /// Dual-branch fragment guard (`<= 0.0` => auto-calibrated from `plane_precision` and `p`).
    pub eps_frag: f64,
    /// Maximum alternate dual-branch leaves visited per query (`0` => strict single-path zero-backtrack).
    pub max_dual_branches: usize,
    /// Conservative negative classification margin for strict zero-backtrack soundness (`0.0` => disabled).
    ///
    /// When `> 0.0`, Stage-1 canonical facet shortcut is skipped and a region is assigned strictly
    /// Left only if `max (a^T x - b) <= -margin` (or strictly Right only if
    /// `min (a^T x - b) >= +margin`), ensuring zero feasible/`tol` drops even with zero backtracking.
    pub conservative_margin: f64,
    /// When `true`, pad region halfspaces in Stage-1c and Stage-4 LP by `hs_tol_pad + fl_err_h`
    /// so `tol`-feasible (`EMPQP_CG_THIN`) points on acute slivers are never misclassified.
    pub pad_region_halfspaces: bool,
    /// Additive normalized boundary tolerance `tol` used when `pad_region_halfspaces == true`.
    pub hs_tol_pad: f64,
    /// Minimum additive pad applied to ancestor `path_cuts` in `tighten_box_by_cut` and Stage-4 LP
    /// (`<= 0.0` => default `1e-7`/`1e-8` unless `pad_region_halfspaces` or `conservative_margin > 0.0`).
    pub path_cut_pad: f64,
    /// Quantize candidate split planes (including synthetic axis-medians) to IEEE-754 `f32` BEFORE
    /// classifying regions, eliminating post-hoc `F32` quantization drift.
    pub quantize_planes_f32: bool,
    /// Worker thread count (`0` => auto).
    pub threads: usize,
}

impl Default for TondelOhddConfig {
    fn default() -> Self {
        Self {
            objective: OhddSplitObjective::SahBal,
            layout: OhddLayoutOrder::Veb,
            plane_precision: OhddPlanePrecision::F64,
            sah_lambda: 2.0,
            bal_frac: 0.10,
            beta_eta: 0.15,
            max_leaf: 8,
            max_depth: 0,
            max_nodes: 2_000_000,
            enable_ohdd_dag: false,
            allow_axis_medians: true,
            max_cand_planes: 48,
            refine_topk_lp: 6,
            sample_cap: 128,
            class_eps: 1e-6,
            eps_frag: 0.0,
            max_dual_branches: 16,
            conservative_margin: 0.0,
            pad_region_halfspaces: false,
            hs_tol_pad: 0.0,
            path_cut_pad: 0.0,
            quantize_planes_f32: false,
            threads: 0,
        }
    }
}

/// Next-generation zero-backtracking Tøndel-OHDD with `12 B` nodes and BFS-ordered plane dictionary.
#[derive(Clone, Debug)]
pub struct TondelOhdd {
    pub p: usize,
    pub plane_precision: OhddPlanePrecision,
    pub layout: OhddLayoutOrder,
    /// Calibrated dual-branch guard tolerance in centered `q_hat` units.
    pub eps_frag: f64,
    pub max_dual_branches: usize,
    /// Maximum region-AABB `||q_hat||_1` observed during build (quantized paths fall back to `f64` beyond this).
    pub(crate) max_q_l1: f64,
    /// Root handle (`0` if internal nodes exist, `OHDD_LEAF_BIT | 0` for single-leaf, `u32::MAX` if empty).
    pub root: u32,
    /// Internal nodes in chosen memory order (`Dfs` / `Bfs` / `BlockedB4` / `Veb`), `12 B` each.
    pub nodes: Vec<DictNode12>,
    /// Leaf spans indexing [`Self::leaf_regions`].
    pub leaves: Vec<OhddLeafSpan>,
    /// Region indices inside leaves (sorted by descending Chebyshev radius within each leaf).
    pub leaf_regions: Vec<u32>,
    /// Global plane dictionary in BFS-use order: `f64` normals `[n_planes * p]` and RHS `[n_planes]`.
    pub planes_a_f64: Vec<f64>,
    pub planes_b_f64: Vec<f64>,
    /// Optional `f32` plane dictionary `[n_planes * p]` and `[n_planes]`.
    pub planes_a_f32: Vec<f32>,
    pub planes_b_f32: Vec<f32>,
    /// Optional `i16` plane dictionary (`scale = 16384`): normals `[n_planes * p]` and `b_q [n_planes]`.
    pub planes_i16_a: Vec<i16>,
    pub planes_i16_bq: Vec<i32>,
    /// Exact static WCET & structural metrics.
    pub stats: OhddWcetStats,
}

// ---------------------------------------------------------------------------
// 1. Provably Sound Tilted-Facet Interval Bound & 4-Stage Classifier
// ---------------------------------------------------------------------------

/// Provably sound `O(p)` interval test checking whether any facet `row^T x <= b_h` of a region
/// together with its AABB `[lo, hi]` mathematically guarantees:
/// - `u^T x <= beta + eps_tol` for all `x` in the region (`Some(-1)` = Left-only), OR
/// - `u^T x >= beta - eps_tol` for all `x` in the region (`Some(1)` = Right-only).
///
/// Specifically hardened against small angular tilts (`alpha ~ 4e-6 rad`): computes the exact
/// worst-case interval deviation `max_{x in [lo, hi]} (u - row)^T x` (or `min (u + row)^T x`)
/// rather than trusting a bare cosine threshold!
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn facet_direct_side_interval(
    p: usize,
    a_r: &[f64],
    b_r: &[f64],
    lo: &[f64],
    hi: &[f64],
    u: &[f64],
    beta: f64,
    eps_tol: f64,
) -> Option<i8> {
    let k = b_r.len();
    for h in 0..k {
        let bh = b_r[h];
        if !bh.is_finite() {
            continue;
        }
        let row = &a_r[h * p..(h + 1) * p];
        let mut dot = 0.0f64;
        for j in 0..p {
            dot = fmadd(row[j], u[j], dot);
        }
        if dot > 0.99 {
            let mut max_diff = 0.0f64;
            for j in 0..p {
                let d = u[j] - row[j];
                max_diff = fmadd(d, if d >= 0.0 { hi[j] } else { lo[j] }, max_diff);
            }
            let pad = 1e-13 * (1.0 + bh.abs() + max_diff.abs());
            if max_diff.is_finite() && bh + max_diff + pad <= beta + eps_tol {
                return Some(-1);
            }
        } else if dot < -0.99 {
            let mut min_sum = 0.0f64;
            for j in 0..p {
                let s = u[j] + row[j];
                min_sum = fmadd(s, if s >= 0.0 { lo[j] } else { hi[j] }, min_sum);
            }
            let pad = 1e-13 * (1.0 + bh.abs() + min_sum.abs());
            if min_sum.is_finite() && -bh + min_sum - pad >= beta - eps_tol {
                return Some(1);
            }
        }
    }
    None
}

/// Exact fail-safe classification of region `r` against normalized plane `u^T q_hat = beta`.
///
/// Returns `-1` (Left-only: `u^T q_hat <= beta + eps_tol`), `+1` (Right-only: `u^T q_hat >= beta - eps_tol`),
/// or `0` (straddles / conservatively assigned to both sides).
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub fn classify_region_against_plane(
    centered: &CenteredHalfspaces,
    aabb: &RegionAabbBounds,
    r: usize,
    u: &[f64],
    beta: f64,
    eps_tol: f64,
    sc: &mut SupportLpScratch,
) -> i8 {
    let p = centered.p;
    let lo = &aabb.lo[r * p..(r + 1) * p];
    let hi = &aabb.hi[r * p..(r + 1) * p];
    let mut mn = 0.0f64;
    let mut mx = 0.0f64;
    for j in 0..p {
        let uj = u[j];
        if uj >= 0.0 {
            mn = fmadd(uj, lo[j], mn);
            mx = fmadd(uj, hi[j], mx);
        } else {
            mn = fmadd(uj, hi[j], mn);
            mx = fmadd(uj, lo[j], mx);
        }
    }
    if mx <= beta + eps_tol {
        return -1;
    }
    if mn >= beta - eps_tol {
        return 1;
    }

    let (a_r, b_r) = centered.region_norm_halfspaces(r);
    if b_r.is_empty() {
        return 0;
    }
    if let Some(side) = facet_direct_side_interval(p, a_r, b_r, lo, hi, u, beta, eps_tol) {
        return side;
    }

    let c_r = &centered.norm_cheb_centers[r * p..(r + 1) * p];
    let cheb_r = centered.norm_cheb_radii[r];
    let mut dc = -beta;
    for j in 0..p {
        dc = fmadd(u[j], c_r[j], dc);
    }
    if dc.abs() < cheb_r - eps_tol {
        return 0;
    }

    // Extreme-vertex quick crossing check (if available).
    if aabb.extreme_verts.len() == centered.n_regions * 2 * p * p {
        let ev_base = r * 2 * p * p;
        let mut min_dv = dc;
        let mut max_dv = dc;
        for v in 0..(2 * p) {
            let vp = &aabb.extreme_verts[ev_base + v * p..ev_base + (v + 1) * p];
            let mut dv = -beta;
            for j in 0..p {
                dv = fmadd(u[j], vp[j] as f64, dv);
            }
            if dv < min_dv {
                min_dv = dv;
            }
            if dv > max_dv {
                max_dv = dv;
            }
        }
        if min_dv < -1e-5 && max_dv > 1e-5 {
            return 0;
        }
    }

    // Stage 4: weak-duality-certified directional LP.
    if dc < -1e-7 {
        let ub = lp_certified_max_support(sc, p, a_r, b_r, lo, hi, u, 1e-8, None, false, None);
        if ub <= beta + eps_tol {
            return -1;
        }
        return 0;
    }
    if dc > 1e-7 {
        let mut neg_u = vec![0.0f64; p];
        for j in 0..p {
            neg_u[j] = -u[j];
        }
        let ub_neg =
            lp_certified_max_support(sc, p, a_r, b_r, lo, hi, &neg_u, 1e-8, None, false, None);
        if -ub_neg >= beta - eps_tol {
            return 1;
        }
        return 0;
    }
    0
}

// ---------------------------------------------------------------------------
// 2. Internal OHDD Builder Helpers (Zobrist Memo, Split Scoring, Clipped Reg)
// ---------------------------------------------------------------------------

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15u64);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9u64);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EBu64);
    x ^ (x >> 31)
}

#[derive(Copy, Clone)]
struct PathCut {
    plane_idx: u32,
    sign: i8, // -1: a^T x <= b, +1: a^T x >= b
}

#[derive(Clone)]
struct ClippedReg {
    r: u32,
    clipped: bool,
    x_int: Vec<f64>,
    lb: Vec<f64>,
    ub: Vec<f64>,
}

pub(crate) fn tighten_box_by_cut(
    p: usize,
    lb: &mut [f64],
    ub: &mut [f64],
    pl: &CanonicalPlane,
    sign: i8,
) {
    tighten_box_by_cut_padded(p, lb, ub, pl, sign, 1e-7, false);
}

fn tighten_box_by_cut_padded(
    p: usize,
    lb: &mut [f64],
    ub: &mut [f64],
    pl: &CanonicalPlane,
    sign: i8,
    cut_pad: f64,
    outward_round: bool,
) {
    let mult = if sign < 0 { 1.0 } else { -1.0 };
    let rhs_b = mult * pl.b + cut_pad;
    let mut min_sum = 0.0f64;
    let mut abs_sum = rhs_b.abs();
    for j in 0..p {
        let aj = mult * pl.a[j];
        min_sum = fmadd(aj, if aj >= 0.0 { lb[j] } else { ub[j] }, min_sum);
        if outward_round {
            abs_sum = fmadd(aj.abs(), lb[j].abs().max(ub[j].abs()), abs_sum);
        }
    }
    if !min_sum.is_finite() {
        return;
    }
    for j in 0..p {
        let aj = mult * pl.a[j];
        if aj.abs() < 1e-9 {
            continue;
        }
        let term = if aj >= 0.0 { aj * lb[j] } else { aj * ub[j] };
        let rem = rhs_b - (min_sum - term);
        let cand = rem / aj;
        if !cand.is_finite() {
            continue;
        }
        let pad = if outward_round {
            (1e-11 * (abs_sum + min_sum.abs()) / aj.abs()).max(1e-11 * (1.0 + cand.abs()))
        } else {
            0.0
        };
        if aj > 0.0 {
            // Preserve lb[j] <= ub[j] invariant even if a cut is numerically infeasible.
            ub[j] = ub[j].min(cand + pad).max(lb[j]);
        } else {
            lb[j] = lb[j].max(cand - pad).min(ub[j]);
        }
    }
}

fn solve_branch_exponent(p_l: f64, p_r: f64) -> f64 {
    if p_l + p_r <= 1.0 + 1e-12 {
        return 1.0;
    }
    let l_l = p_l.max(1e-9).ln();
    let l_r = p_r.max(1e-9).ln();
    let mut b = 1.25f64;
    for _ in 0..7 {
        let a1 = (b * l_l).exp();
        let a2 = (b * l_r).exp();
        let f = a1 + a2 - 1.0;
        let df = a1 * l_l + a2 * l_r;
        if df.abs() < 1e-12 {
            break;
        }
        b -= f / df;
        if b < 1.0 {
            b = 1.0;
        }
        if b > 20.0 {
            b = 20.0;
            break;
        }
    }
    b
}

#[inline]
fn score_split(cfg: &TondelOhddConfig, n_l_only: u32, n_r_only: u32, n_both: u32) -> f64 {
    if n_l_only == 0 || n_r_only == 0 {
        return 1e30;
    }
    let n_l = n_l_only + n_both;
    let n_r = n_r_only + n_both;
    let n_s = n_l_only + n_r_only + n_both;
    let mx = n_l.max(n_r) as f64;
    let elim = n_l_only.min(n_r_only) as f64;
    let bal_ok = n_s <= 20 || elim >= cfg.bal_frac * (n_s as f64);

    match cfg.objective {
        OhddSplitObjective::Tondel => mx + 1e-6 * (n_both as f64),
        OhddSplitObjective::SahBal => {
            let base = (n_both as f64) * cfg.sah_lambda + mx;
            if bal_ok {
                base
            } else {
                1e9 + base
            }
        }
        OhddSplitObjective::SahBeta => {
            let p_l = (n_l as f64) / (n_s as f64);
            let p_r = (n_r as f64) / (n_s as f64);
            let beta = solve_branch_exponent(p_l, p_r);
            let base = beta + cfg.beta_eta * p_l.max(p_r);
            if bal_ok {
                base
            } else {
                100.0 + base
            }
        }
    }
}

#[derive(Copy, Clone, Hash, PartialEq, Eq)]
struct ZobristKey {
    h1: u64,
    h2: u64,
    len: u32,
}

struct MemoEntry {
    node_id: u32,
    pool_off: usize,
    len: u32,
}

struct MemoShard {
    map: HashMap<ZobristKey, Vec<MemoEntry>>,
    pool: Vec<u32>,
}

struct ShardedMemo {
    shards: Vec<Mutex<MemoShard>>,
}

impl ShardedMemo {
    const N_SHARDS: usize = 64;

    fn new() -> Self {
        let mut shards = Vec::with_capacity(Self::N_SHARDS);
        for _ in 0..Self::N_SHARDS {
            shards.push(Mutex::new(MemoShard {
                map: HashMap::new(),
                pool: Vec::new(),
            }));
        }
        Self { shards }
    }

    fn lookup(&self, key: ZobristKey, ids: &[u32]) -> Option<u32> {
        let sh_idx = (key.h1 as usize) & (Self::N_SHARDS - 1);
        let guard = self.shards[sh_idx]
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(entries) = guard.map.get(&key) {
            for ent in entries {
                if ent.len == key.len
                    && &guard.pool[ent.pool_off..ent.pool_off + ent.len as usize] == ids
                {
                    return Some(ent.node_id);
                }
            }
        }
        None
    }

    fn insert_or_get(&self, key: ZobristKey, ids: &[u32], node_id: u32) -> u32 {
        let sh_idx = (key.h1 as usize) & (Self::N_SHARDS - 1);
        let mut guard = self.shards[sh_idx]
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(entries) = guard.map.get(&key) {
            for ent in entries {
                if ent.len == key.len
                    && &guard.pool[ent.pool_off..ent.pool_off + ent.len as usize] == ids
                {
                    return ent.node_id;
                }
            }
        }
        let pool_off = guard.pool.len();
        guard.pool.extend_from_slice(ids);
        guard.map.entry(key).or_default().push(MemoEntry {
            node_id,
            pool_off,
            len: key.len,
        });
        node_id
    }
}

#[derive(Copy, Clone)]
struct RawOhddNode {
    plane_idx: u32, // u32::MAX if leaf
    left: u32,      // internal: left child; leaf: offset in leaf_regions
    right: u32,     // internal: right child; leaf: count
}

struct RawTreeStore {
    nodes: Vec<RawOhddNode>,
    leaf_regions: Vec<u32>,
    /// Extra non-canonical planes (e.g. axis medians) appended beyond `canon.planes.len()`.
    extra_planes: Vec<CanonicalPlane>,
}

struct BuildShared<'a> {
    centered: &'a CenteredHalfspaces,
    aabb: &'a RegionAabbBounds,
    canon: &'a CanonicalPartition,
    cfg: TondelOhddConfig,
    dom_max_abs: Vec<f64>,
    z1: Vec<u64>,
    z2: Vec<u64>,
    store: Mutex<RawTreeStore>,
    memo: ShardedMemo,
    nodes_created: AtomicUsize,
    aborted: AtomicBool,
    dag_int_merges: AtomicU64,
    dag_leaf_merges: AtomicU64,
}

impl BuildShared<'_> {
    #[inline]
    fn target_eps(&self) -> f64 {
        if self.cfg.quantize_planes_f32 {
            f32::EPSILON as f64
        } else {
            f64::EPSILON
        }
    }

    #[inline]
    fn plane_mag(&self, a: &[f64], b: f64) -> f64 {
        let mut mag = b.abs();
        for (j, &aj) in a.iter().enumerate() {
            mag = fmadd(aj.abs(), self.dom_max_abs[j], mag);
        }
        mag
    }

    #[inline]
    fn plane_fl_err(&self, a: &[f64], b: f64) -> f64 {
        let p = self.centered.p;
        let mag = self.plane_mag(a, b);
        ((p + 4) as f64) * 2.0 * self.target_eps() * (1.0 + mag)
    }

    #[inline]
    fn hs_pad(&self, a: &[f64], b: f64) -> f64 {
        if !self.cfg.pad_region_halfspaces {
            return 0.0;
        }
        let p = self.centered.p;
        let mag = self.plane_mag(a, b);
        self.cfg.hs_tol_pad + ((p + 4) as f64) * 4.0 * self.target_eps() * (1.0 + mag)
    }

    #[inline]
    fn lp_safety(&self) -> f64 {
        if self.cfg.quantize_planes_f32 {
            1.0e-6
        } else {
            1.0e-11
        }
    }

    #[inline]
    fn conservative_margin_for(&self, pl: &CanonicalPlane) -> f64 {
        if self.cfg.conservative_margin <= 0.0 {
            return 0.0;
        }
        self.cfg
            .conservative_margin
            .max(self.plane_fl_err(&pl.a, pl.b) + self.lp_safety())
    }

    #[inline]
    fn cut_pad_for(&self, pl: &CanonicalPlane) -> f64 {
        if self.cfg.path_cut_pad > 0.0
            || self.cfg.conservative_margin > 0.0
            || self.cfg.pad_region_halfspaces
        {
            self.cfg
                .path_cut_pad
                .max(self.cfg.conservative_margin)
                .max(self.plane_fl_err(&pl.a, pl.b) + self.lp_safety())
        } else {
            1.0e-8
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn facet_direct_side_interval_padded(
    shared: &BuildShared<'_>,
    a_r: &[f64],
    b_r: &[f64],
    lo: &[f64],
    hi: &[f64],
    u: &[f64],
    beta: f64,
    signed_eps: f64,
) -> Option<i8> {
    let p = shared.centered.p;
    let k = b_r.len();
    for h in 0..k {
        let bh_raw = b_r[h];
        if !bh_raw.is_finite() {
            continue;
        }
        let row = &a_r[h * p..(h + 1) * p];
        let bh = bh_raw + shared.hs_pad(row, bh_raw);
        let mut dot = 0.0f64;
        for j in 0..p {
            dot = fmadd(row[j], u[j], dot);
        }
        if dot > 0.99 {
            let mut max_diff = 0.0f64;
            for j in 0..p {
                let d = u[j] - row[j];
                max_diff = fmadd(d, if d >= 0.0 { hi[j] } else { lo[j] }, max_diff);
            }
            let pad = 1e-13 * (1.0 + bh.abs() + max_diff.abs());
            if max_diff.is_finite() && bh + max_diff + pad <= beta + signed_eps {
                return Some(-1);
            }
        } else if dot < -0.99 {
            let mut min_sum = 0.0f64;
            for j in 0..p {
                let s = u[j] + row[j];
                min_sum = fmadd(s, if s >= 0.0 { lo[j] } else { hi[j] }, min_sum);
            }
            let pad = 1e-13 * (1.0 + bh.abs() + min_sum.abs());
            if min_sum.is_finite() && -bh + min_sum - pad >= beta - signed_eps {
                return Some(1);
            }
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn classify_clipped_4stage(
    shared: &BuildShared<'_>,
    cr: &ClippedReg,
    path_cuts: &[PathCut],
    extra_planes_snapshot: &[CanonicalPlane],
    plane_idx_if_canon: Option<u32>,
    pl: &CanonicalPlane,
    allow_lp: bool,
    use_path_cuts_in_lp: bool,
    x_l_out: Option<&mut [f64]>,
    x_r_out: Option<&mut [f64]>,
    sc: &mut SupportLpScratch,
) -> i8 {
    let p = shared.centered.p;
    let r = cr.r as usize;
    let conservative = shared.cfg.conservative_margin > 0.0;
    let signed_eps = if conservative {
        -shared.conservative_margin_for(pl)
    } else {
        shared.cfg.class_eps
    };
    let box_pad = if shared.cfg.pad_region_halfspaces || conservative {
        1.0e-12 * (1.0 + shared.plane_mag(&pl.a, pl.b))
    } else {
        0.0
    };

    // Stage 1: O(1) Canonical Facet Identity (disabled in strict conservative zero-backtrack mode
    // because facet-touching regions straddle `[-margin, +margin]` and must appear in both children).
    if !conservative {
        if let Some(pid) = plane_idx_if_canon {
            let f0 = shared.canon.facet_offsets[r] as usize;
            let f1 = shared.canon.facet_offsets[r + 1] as usize;
            for fref in &shared.canon.region_facets[f0..f1] {
                if fref.plane_id == pid {
                    return fref.sign;
                }
            }
        }
    }

    // Stage 1b: Clipped-AABB exact support test.
    let mut m_box = -pl.b;
    let mut max_box = -pl.b;
    for j in 0..p {
        let aj = pl.a[j];
        if aj >= 0.0 {
            m_box = fmadd(aj, cr.lb[j], m_box);
            max_box = fmadd(aj, cr.ub[j], max_box);
        } else {
            m_box = fmadd(aj, cr.ub[j], m_box);
            max_box = fmadd(aj, cr.lb[j], max_box);
        }
    }
    if max_box + box_pad <= signed_eps {
        return -1;
    }
    if m_box - box_pad >= -signed_eps {
        return 1;
    }

    // Stage 1c: Provably sound tilted-facet interval bound.
    let (a_r, b_r) = shared.centered.region_norm_halfspaces(r);
    if !b_r.is_empty() {
        let side_opt = if shared.cfg.pad_region_halfspaces || conservative {
            facet_direct_side_interval_padded(
                shared, a_r, b_r, &cr.lb, &cr.ub, &pl.a, pl.b, signed_eps,
            )
        } else {
            facet_direct_side_interval(p, a_r, b_r, &cr.lb, &cr.ub, &pl.a, pl.b, signed_eps)
        };
        if let Some(side) = side_opt {
            return side;
        }
    }

    let mut dc = -pl.b;
    for j in 0..p {
        dc = fmadd(pl.a[j], cr.x_int[j], dc);
    }

    // Stage 2: Unclipped Chebyshev ball + extreme vertices strict crossing test.
    if !cr.clipped {
        let cheb_r = shared.centered.norm_cheb_radii[r];
        if dc.abs() < cheb_r - signed_eps {
            if let (Some(xl), Some(xr)) = (x_l_out, x_r_out) {
                let rad_rem = 0.5 * (cheb_r - dc.abs()).max(0.0);
                for j in 0..p {
                    let on_pl = cr.x_int[j] - dc * pl.a[j];
                    xl[j] = on_pl - rad_rem * pl.a[j];
                    xr[j] = on_pl + rad_rem * pl.a[j];
                }
            }
            return 0;
        }
        if shared.aabb.extreme_verts.len() == shared.centered.n_regions * 2 * p * p {
            let ev_base = r * 2 * p * p;
            let mut min_dv = dc;
            let mut max_dv = dc;
            let mut v_neg = None;
            let mut v_pos = None;
            for v in 0..(2 * p) {
                let vp = &shared.aabb.extreme_verts[ev_base + v * p..ev_base + (v + 1) * p];
                let mut dv = -pl.b;
                for j in 0..p {
                    dv = fmadd(pl.a[j], vp[j] as f64, dv);
                }
                if dv < min_dv {
                    min_dv = dv;
                    v_neg = Some(v);
                }
                if dv > max_dv {
                    max_dv = dv;
                    v_pos = Some(v);
                }
            }
            if min_dv < -1e-5 && max_dv > 1e-5 {
                if let (Some(xl), Some(xr)) = (x_l_out, x_r_out) {
                    if dc < -1e-5 {
                        xl.copy_from_slice(&cr.x_int);
                    } else if let Some(vn) = v_neg {
                        let vp =
                            &shared.aabb.extreme_verts[ev_base + vn * p..ev_base + (vn + 1) * p];
                        let t_mid = 0.5 * (dc / (dc - min_dv) + 1.0);
                        for j in 0..p {
                            xl[j] = cr.x_int[j] + t_mid * (vp[j] as f64 - cr.x_int[j]);
                        }
                    } else {
                        xl.copy_from_slice(&cr.x_int);
                    }

                    if dc > 1e-5 {
                        xr.copy_from_slice(&cr.x_int);
                    } else if let Some(vp_i) = v_pos {
                        let vp = &shared.aabb.extreme_verts
                            [ev_base + vp_i * p..ev_base + (vp_i + 1) * p];
                        let t_mid = 0.5 * ((-dc) / (max_dv - dc) + 1.0);
                        for j in 0..p {
                            xr[j] = cr.x_int[j] + t_mid * (vp[j] as f64 - cr.x_int[j]);
                        }
                    } else {
                        xr.copy_from_slice(&cr.x_int);
                    }
                }
                return 0;
            }
        }
    }

    if !allow_lp {
        if let (Some(xl), Some(xr)) = (x_l_out, x_r_out) {
            xl.copy_from_slice(&cr.x_int);
            xr.copy_from_slice(&cr.x_int);
        }
        return 0;
    }

    // Stage 4: Certified directional LP on P_r (optionally intersected with active path_cuts).
    let mut a_loc: Vec<f64> = Vec::with_capacity((b_r.len() + path_cuts.len()) * p);
    let mut b_loc: Vec<f64> = Vec::with_capacity(b_r.len() + path_cuts.len());
    a_loc.extend_from_slice(a_r);
    if shared.cfg.pad_region_halfspaces {
        for h in 0..b_r.len() {
            let row = &a_r[h * p..(h + 1) * p];
            b_loc.push(b_r[h] + shared.hs_pad(row, b_r[h]));
        }
    } else {
        b_loc.extend_from_slice(b_r);
    }

    let n_canon = shared.canon.planes.len();
    if use_path_cuts_in_lp && cr.clipped {
        for pc in path_cuts {
            let cpl = if (pc.plane_idx as usize) < n_canon {
                &shared.canon.planes[pc.plane_idx as usize]
            } else {
                &extra_planes_snapshot[pc.plane_idx as usize - n_canon]
            };
            let mult = if pc.sign < 0 { 1.0 } else { -1.0 };
            let cut_pad_c = shared.cut_pad_for(cpl);
            let mut mx_cut = -mult * cpl.b;
            for j in 0..p {
                let aj = mult * cpl.a[j];
                mx_cut = fmadd(aj, if aj >= 0.0 { cr.ub[j] } else { cr.lb[j] }, mx_cut);
            }
            if mx_cut <= cut_pad_c.max(1e-7) {
                continue;
            }
            for j in 0..p {
                a_loc.push(mult * cpl.a[j]);
            }
            b_loc.push(mult * cpl.b + cut_pad_c);
        }
    }

    let lp_tol = if shared.cfg.pad_region_halfspaces {
        0.0
    } else {
        1e-8
    };
    let mut x_ext = vec![0.0f64; p];
    x_ext.copy_from_slice(&cr.x_int);
    if dc <= 0.0 {
        let vmax = lp_certified_max_support(
            sc,
            p,
            &a_loc,
            &b_loc,
            &cr.lb,
            &cr.ub,
            &pl.a,
            lp_tol,
            None,
            false,
            Some(&mut x_ext),
        );
        if vmax <= pl.b + signed_eps {
            return -1;
        }
        if let (Some(xl), Some(xr)) = (x_l_out, x_r_out) {
            xl.copy_from_slice(&cr.x_int);
            let mut de = -pl.b;
            for j in 0..p {
                de = fmadd(pl.a[j], x_ext[j], de);
            }
            if de > 1e-7 && dc < -1e-7 {
                let t_mid = 0.5 * ((-dc) / (de - dc) + 1.0);
                for j in 0..p {
                    xr[j] = cr.x_int[j] + t_mid * (x_ext[j] - cr.x_int[j]);
                }
            } else {
                xr.copy_from_slice(&x_ext);
            }
        }
        0
    } else {
        let mut neg_a = vec![0.0f64; p];
        for j in 0..p {
            neg_a[j] = -pl.a[j];
        }
        let vmax_neg = lp_certified_max_support(
            sc,
            p,
            &a_loc,
            &b_loc,
            &cr.lb,
            &cr.ub,
            &neg_a,
            lp_tol,
            None,
            false,
            Some(&mut x_ext),
        );
        if -vmax_neg >= pl.b - signed_eps {
            return 1;
        }
        if let (Some(xl), Some(xr)) = (x_l_out, x_r_out) {
            xr.copy_from_slice(&cr.x_int);
            let mut de = -pl.b;
            for j in 0..p {
                de = fmadd(pl.a[j], x_ext[j], de);
            }
            if de < -1e-7 && dc > 1e-7 {
                let t_mid = 0.5 * (dc / (dc - de) + 1.0);
                for j in 0..p {
                    xl[j] = cr.x_int[j] + t_mid * (x_ext[j] - cr.x_int[j]);
                }
            } else {
                xl.copy_from_slice(&x_ext);
            }
        }
        0
    }
}

enum SplitCandidate {
    Canonical(u32),
    Synthetic(CanonicalPlane),
}

fn select_split_candidates(
    shared: &BuildShared<'_>,
    regs: &[ClippedReg],
    seed: u64,
) -> Vec<SplitCandidate> {
    let n_s = regs.len();
    let max_cand = shared.cfg.max_cand_planes;
    let mut pids: Vec<u32> = Vec::with_capacity(max_cand * 2);

    if n_s <= 32 {
        for cr in regs {
            let r = cr.r as usize;
            let f0 = shared.canon.facet_offsets[r] as usize;
            let f1 = shared.canon.facet_offsets[r + 1] as usize;
            for fref in &shared.canon.region_facets[f0..f1] {
                let pl = &shared.canon.planes[fref.plane_id as usize];
                if pl.freq_neg > 0 && pl.freq_pos > 0 {
                    pids.push(fref.plane_id);
                }
            }
        }
        pids.sort_unstable();
        pids.dedup();
        if pids.len() > max_cand * 2 {
            let st = (pids.len() / (max_cand * 2)).max(1);
            pids = pids.into_iter().step_by(st).collect();
        }
    } else {
        let fstep = (n_s / 256).max(1);
        let mut counts: HashMap<u32, u64> = HashMap::with_capacity(512);
        let mut idx = 0usize;
        while idx < n_s {
            let r = regs[idx].r as usize;
            let f0 = shared.canon.facet_offsets[r] as usize;
            let f1 = shared.canon.facet_offsets[r + 1] as usize;
            for fref in &shared.canon.region_facets[f0..f1] {
                let inc = if fref.sign < 0 { 1u64 } else { 1u64 << 32 };
                *counts.entry(fref.plane_id).or_insert(0) += inc;
            }
            idx += fstep;
        }
        let mut ranked: Vec<(u32, u64)> = Vec::with_capacity(counts.len());
        for (pid, packed) in counts {
            let pl = &shared.canon.planes[pid as usize];
            if pl.freq_neg == 0 || pl.freq_pos == 0 {
                continue;
            }
            let cneg = (packed & 0xFFFF_FFFF) as u32;
            let cpos = (packed >> 32) as u32;
            let key = ((cneg.min(cpos) as u64) << 32) | ((cneg + cpos) as u64);
            ranked.push((pid, key));
        }
        let take_freq = ranked.len().min(max_cand / 2);
        if take_freq > 0 {
            ranked.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            for &(pid, _) in &ranked[..take_freq] {
                pids.push(pid);
            }
        }
        let mut rng = splitmix64(seed ^ (n_s as u64));
        for _ in 0..(max_cand * 3) {
            if pids.len() >= max_cand {
                break;
            }
            rng = splitmix64(rng);
            let r = regs[(rng as usize) % n_s].r as usize;
            let f0 = shared.canon.facet_offsets[r] as usize;
            let f1 = shared.canon.facet_offsets[r + 1] as usize;
            let nf = f1 - f0;
            if nf == 0 {
                continue;
            }
            let pid = shared.canon.region_facets[f0 + (((rng >> 32) as usize) % nf)].plane_id;
            let pl = &shared.canon.planes[pid as usize];
            if pl.freq_neg > 0 && pl.freq_pos > 0 {
                pids.push(pid);
            }
        }
        pids.sort_unstable();
        pids.dedup();
    }

    let mut out: Vec<SplitCandidate> = pids.into_iter().map(SplitCandidate::Canonical).collect();

    // Optional coordinate-axis median fallback planes (guarantees splits even on disjoint/no-shared-facet sets).
    if shared.cfg.allow_axis_medians {
        let p = shared.centered.p;
        let mut vals = Vec::with_capacity(n_s.min(256));
        let step = (n_s / 256).max(1);
        for j in 0..p {
            vals.clear();
            let mut idx = 0usize;
            while idx < n_s {
                vals.push(regs[idx].x_int[j]);
                idx += step;
            }
            if vals.len() < 2 {
                continue;
            }
            let mid = vals.len() / 2;
            vals.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
            let med = if shared.cfg.quantize_planes_f32 {
                let m32 = vals[mid] as f32;
                if !m32.is_finite() {
                    continue;
                }
                if m32 == 0.0_f32 {
                    0.0
                } else {
                    m32 as f64
                }
            } else {
                vals[mid]
            };
            let mut a = vec![0.0f64; p];
            a[j] = 1.0;
            out.push(SplitCandidate::Synthetic(CanonicalPlane {
                a,
                b: med,
                freq_neg: 1,
                freq_pos: 1,
            }));
        }
    }
    out
}

fn build_ohdd_rec(
    shared: &BuildShared<'_>,
    regs: Vec<ClippedReg>,
    path_cuts: Vec<PathCut>,
    depth: usize,
    path_seed: u64,
    par_budget: usize,
) -> u32 {
    let n_s = regs.len();
    let nc = shared.nodes_created.load(Ordering::Relaxed);
    if nc >= shared.cfg.max_nodes {
        shared.aborted.store(true, Ordering::Relaxed);
    }
    if shared.aborted.load(Ordering::Relaxed) {
        return 0;
    }

    // Sound 128-bit Zobrist subset DAG memoization:
    // Because `use_path_cuts_in_lp = !enable_ohdd_dag`, any subtree depends ONLY on the region ID set!
    let do_memo = shared.cfg.enable_ohdd_dag && n_s <= 4096;
    let mut s_ids: Vec<u32> = Vec::new();
    let mut zkey = ZobristKey {
        h1: 0,
        h2: 0,
        len: n_s as u32,
    };
    if do_memo {
        s_ids.reserve(n_s);
        let mut h1 = 0u64;
        let mut h2 = 0u64;
        for cr in &regs {
            let r = cr.r;
            s_ids.push(r);
            h1 ^= shared.z1[r as usize];
            h2 ^= shared.z2[r as usize];
        }
        zkey = ZobristKey {
            h1,
            h2,
            len: n_s as u32,
        };
        if let Some(existing) = shared.memo.lookup(zkey, &s_ids) {
            if n_s <= shared.cfg.max_leaf || depth >= shared.cfg.max_depth {
                shared.dag_leaf_merges.fetch_add(1, Ordering::Relaxed);
            } else {
                shared.dag_int_merges.fetch_add(1, Ordering::Relaxed);
            }
            return existing;
        }
    }

    let emit_leaf = |regs_slice: &[ClippedReg]| -> u32 {
        let nid = {
            let mut guard = shared.store.lock().unwrap_or_else(|e| e.into_inner());
            let loff = guard.leaf_regions.len() as u32;
            for cr in regs_slice {
                guard.leaf_regions.push(cr.r);
            }
            let id = guard.nodes.len() as u32;
            guard.nodes.push(RawOhddNode {
                plane_idx: u32::MAX,
                left: loff,
                right: regs_slice.len() as u32,
            });
            id
        };
        shared.nodes_created.fetch_add(1, Ordering::Relaxed);
        if do_memo {
            return shared.memo.insert_or_get(zkey, &s_ids, nid);
        }
        nid
    };

    if n_s <= shared.cfg.max_leaf || depth >= shared.cfg.max_depth {
        return emit_leaf(&regs);
    }

    let use_path_cuts = !shared.cfg.enable_ohdd_dag;
    let extra_snap: Vec<CanonicalPlane> = if use_path_cuts && !path_cuts.is_empty() {
        let guard = shared.store.lock().unwrap_or_else(|e| e.into_inner());
        guard.extra_planes.clone()
    } else {
        Vec::new()
    };

    let cands = select_split_candidates(shared, &regs, path_seed);
    if cands.is_empty() {
        return emit_leaf(&regs);
    }

    let p = shared.centered.p;
    let mut sc = SupportLpScratch::new(p);
    let step = if n_s > shared.cfg.sample_cap {
        n_s / shared.cfg.sample_cap
    } else {
        1
    };

    // Pass 1: 0-LP fast screen across candidates.
    let mut pass1: Vec<(usize, f64)> = Vec::with_capacity(cands.len());
    for (ci, cand) in cands.iter().enumerate() {
        let (pid_opt, pl) = match cand {
            SplitCandidate::Canonical(pid) => (Some(*pid), &shared.canon.planes[*pid as usize]),
            SplitCandidate::Synthetic(pl) => (None, pl),
        };
        let (mut n_l, mut n_r, mut n_b) = (0u32, 0u32, 0u32);
        let mut idx = 0usize;
        while idx < n_s {
            let cls = classify_clipped_4stage(
                shared,
                &regs[idx],
                &path_cuts,
                &extra_snap,
                pid_opt,
                pl,
                false,
                use_path_cuts,
                None,
                None,
                &mut sc,
            );
            if cls < 0 {
                n_l += 1;
            } else if cls > 0 {
                n_r += 1;
            } else {
                n_b += 1;
            }
            idx += step;
        }
        let score = score_split(&shared.cfg, n_l, n_r, n_b);
        if score < 1e29 {
            pass1.push((ci, score));
        }
    }

    let mut chosen_ci: Option<usize> = None;
    if !pass1.is_empty() {
        pass1.sort_unstable_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        let topk = pass1.len().min(shared.cfg.refine_topk_lp.max(1));
        let mut best_sc = f64::INFINITY;
        for &(ci, _) in &pass1[..topk] {
            let (pid_opt, pl) = match &cands[ci] {
                SplitCandidate::Canonical(pid) => (Some(*pid), &shared.canon.planes[*pid as usize]),
                SplitCandidate::Synthetic(pl) => (None, pl),
            };
            let (mut n_l, mut n_r, mut n_b) = (0u32, 0u32, 0u32);
            let mut idx = 0usize;
            while idx < n_s {
                let cls = classify_clipped_4stage(
                    shared,
                    &regs[idx],
                    &path_cuts,
                    &extra_snap,
                    pid_opt,
                    pl,
                    true,
                    use_path_cuts,
                    None,
                    None,
                    &mut sc,
                );
                if cls < 0 {
                    n_l += 1;
                } else if cls > 0 {
                    n_r += 1;
                } else {
                    n_b += 1;
                }
                idx += step;
            }
            let score = score_split(&shared.cfg, n_l, n_r, n_b);
            if score < best_sc {
                best_sc = score;
                chosen_ci = Some(ci);
            }
        }
    } else {
        let mut best_sc = f64::INFINITY;
        let max_fb = (shared.cfg.refine_topk_lp * 2).max(4);
        let mut tried_fb = 0usize;
        for (ci, cand) in cands.iter().enumerate() {
            if tried_fb >= max_fb {
                break;
            }
            let (pid_opt, pl) = match cand {
                SplitCandidate::Canonical(pid) => (Some(*pid), &shared.canon.planes[*pid as usize]),
                SplitCandidate::Synthetic(pl) => (None, pl),
            };
            let (mut hn, mut hp) = (false, false);
            let mut idx = 0usize;
            while idx < n_s {
                let mut dc = -pl.b;
                for j in 0..p {
                    dc = fmadd(pl.a[j], regs[idx].x_int[j], dc);
                }
                if dc <= 0.0 {
                    hn = true;
                } else {
                    hp = true;
                }
                if hn && hp {
                    break;
                }
                idx += step;
            }
            if !(hn && hp) {
                continue;
            }
            tried_fb += 1;
            let (mut n_l, mut n_r, mut n_b) = (0u32, 0u32, 0u32);
            let mut idx = 0usize;
            while idx < n_s {
                let cls = classify_clipped_4stage(
                    shared,
                    &regs[idx],
                    &path_cuts,
                    &extra_snap,
                    pid_opt,
                    pl,
                    true,
                    use_path_cuts,
                    None,
                    None,
                    &mut sc,
                );
                if cls < 0 {
                    n_l += 1;
                } else if cls > 0 {
                    n_r += 1;
                } else {
                    n_b += 1;
                }
                idx += step;
            }
            let score = score_split(&shared.cfg, n_l, n_r, n_b);
            if score < best_sc {
                best_sc = score;
                chosen_ci = Some(ci);
            }
        }
    }

    let Some(best_ci) = chosen_ci else {
        return emit_leaf(&regs);
    };

    let (best_plane_idx, pid_if_canon, best_pl): (u32, Option<u32>, CanonicalPlane) =
        match &cands[best_ci] {
            SplitCandidate::Canonical(pid) => {
                (*pid, Some(*pid), shared.canon.planes[*pid as usize].clone())
            }
            SplitCandidate::Synthetic(pl) => {
                let mut guard = shared.store.lock().unwrap_or_else(|e| e.into_inner());
                let idx = (shared.canon.planes.len() + guard.extra_planes.len()) as u32;
                guard.extra_planes.push(pl.clone());
                (idx, None, pl.clone())
            }
        };

    // Partition regions into Left & Right with sound 4-stage classification.
    let mut left_regs: Vec<ClippedReg> = Vec::with_capacity((n_s * 3) / 4 + 4);
    let mut right_regs: Vec<ClippedReg> = Vec::with_capacity((n_s * 3) / 4 + 4);
    let mut xl = vec![0.0f64; p];
    let mut xr = vec![0.0f64; p];

    for cr in &regs {
        let cls = classify_clipped_4stage(
            shared,
            cr,
            &path_cuts,
            &extra_snap,
            pid_if_canon,
            &best_pl,
            true,
            use_path_cuts,
            Some(&mut xl),
            Some(&mut xr),
            &mut sc,
        );
        if cls < 0 {
            left_regs.push(cr.clone());
        } else if cls > 0 {
            right_regs.push(cr.clone());
        } else {
            let mut cl = cr.clone();
            let mut cr_r = cr.clone();
            if use_path_cuts {
                let use_padded_cut = shared.cfg.path_cut_pad > 0.0
                    || shared.cfg.conservative_margin > 0.0
                    || shared.cfg.pad_region_halfspaces;
                cl.clipped = true;
                cl.x_int.copy_from_slice(&xl);
                cr_r.clipped = true;
                cr_r.x_int.copy_from_slice(&xr);
                if use_padded_cut {
                    let cpad = shared.cut_pad_for(&best_pl);
                    tighten_box_by_cut_padded(p, &mut cl.lb, &mut cl.ub, &best_pl, -1, cpad, true);
                    tighten_box_by_cut_padded(
                        p,
                        &mut cr_r.lb,
                        &mut cr_r.ub,
                        &best_pl,
                        1,
                        cpad,
                        true,
                    );
                } else {
                    tighten_box_by_cut(p, &mut cl.lb, &mut cl.ub, &best_pl, -1);
                    tighten_box_by_cut(p, &mut cr_r.lb, &mut cr_r.ub, &best_pl, 1);
                }
            }
            left_regs.push(cl);
            right_regs.push(cr_r);
        }
    }

    // Abort split if degenerate (no reduction on either side).
    if left_regs.is_empty()
        || right_regs.is_empty()
        || left_regs.len() >= n_s
        || right_regs.len() >= n_s
    {
        return emit_leaf(&regs);
    }

    let mut l_cuts = path_cuts.clone();
    let mut r_cuts = path_cuts;
    if use_path_cuts {
        l_cuts.push(PathCut {
            plane_idx: best_plane_idx,
            sign: -1,
        });
        r_cuts.push(PathCut {
            plane_idx: best_plane_idx,
            sign: 1,
        });
    }

    let l_seed = splitmix64(path_seed ^ 0xA1B2_C3D4_E5F6_0123u64);
    let r_seed = splitmix64(path_seed ^ 0x9988_7766_5544_3322u64);

    let (left_id, right_id) = if par_budget > 1 && n_s >= 256 {
        let half_l = par_budget / 2;
        let half_r = par_budget - half_l;
        std::thread::scope(|scope| {
            let h_l = scope.spawn(move || {
                build_ohdd_rec(shared, left_regs, l_cuts, depth + 1, l_seed, half_l)
            });
            let rid = build_ohdd_rec(shared, right_regs, r_cuts, depth + 1, r_seed, half_r);
            let lid = h_l.join().unwrap_or(0);
            (lid, rid)
        })
    } else {
        let lid = build_ohdd_rec(shared, left_regs, l_cuts, depth + 1, l_seed, 1);
        let rid = build_ohdd_rec(shared, right_regs, r_cuts, depth + 1, r_seed, 1);
        (lid, rid)
    };

    if shared.aborted.load(Ordering::Relaxed) {
        return 0;
    }

    let nid = {
        let mut guard = shared.store.lock().unwrap_or_else(|e| e.into_inner());
        let id = guard.nodes.len() as u32;
        guard.nodes.push(RawOhddNode {
            plane_idx: best_plane_idx,
            left: left_id,
            right: right_id,
        });
        id
    };
    shared.nodes_created.fetch_add(1, Ordering::Relaxed);
    if do_memo {
        return shared.memo.insert_or_get(zkey, &s_ids, nid);
    }
    nid
}

// ---------------------------------------------------------------------------
// 3. Layout Ordering (DFS / BFS / B4 / Recursive vEB) + Plane Dictionary
// ---------------------------------------------------------------------------

impl TondelOhdd {
    /// Build a zero-backtracking Tøndel-OHDD over all regions (or a specified `region_subset`).
    pub fn build(
        centered: &CenteredHalfspaces,
        aabb: &RegionAabbBounds,
        canon: &CanonicalPartition,
        region_subset: Option<&[u32]>,
        cfg: &TondelOhddConfig,
    ) -> Self {
        let p = centered.p;
        let mut max_q_l1 = 1.0f64;
        for r in 0..centered.n_regions {
            let mut l1 = 0.0f64;
            for j in 0..p {
                let lo = aabb.lo[r * p + j];
                let hi = aabb.hi[r * p + j];
                if lo.is_finite() && hi.is_finite() {
                    l1 += lo.abs().max(hi.abs());
                }
            }
            if l1.is_finite() && l1 > max_q_l1 {
                max_q_l1 = l1;
            }
        }
        // Sound dedup dominance: eps_frag MUST strictly exceed canonical-plane deduplication error.
        let min_dedup_eps = canon.dedup_tol * (2.0 + 2.0 * max_q_l1) + 1e-11;
        let auto_eps = |prec: OhddPlanePrecision| -> f64 {
            match prec {
                OhddPlanePrecision::F64 => 1e-9_f64.max(min_dedup_eps),
                OhddPlanePrecision::F32 => (((p as f64) + 4.0) * 1.2e-7 * (1.0 + max_q_l1))
                    .max(2.5e-5 * (p as f64).sqrt())
                    .max(min_dedup_eps),
                OhddPlanePrecision::I16 => ((0.55 * max_q_l1.min(2.0 * p as f64)
                    + 0.55 * (p as f64).sqrt())
                    / OHDD_I16_SCALE
                    + 1e-4)
                    .max(min_dedup_eps),
            }
        };
        let mut eps_frag = if cfg.eps_frag > 0.0 {
            cfg.eps_frag.max(min_dedup_eps)
        } else {
            auto_eps(cfg.plane_precision)
        };

        let mut init_regs: Vec<ClippedReg> = match region_subset {
            Some(sub) => sub
                .iter()
                .filter_map(|&r_u32| {
                    let r = r_u32 as usize;
                    if r >= centered.n_regions {
                        return None;
                    }
                    Some(ClippedReg {
                        r: r_u32,
                        clipped: false,
                        x_int: centered.norm_cheb_centers[r * p..(r + 1) * p].to_vec(),
                        lb: aabb.lo[r * p..(r + 1) * p].to_vec(),
                        ub: aabb.hi[r * p..(r + 1) * p].to_vec(),
                    })
                })
                .collect(),
            None => (0..centered.n_regions)
                .map(|r| ClippedReg {
                    r: r as u32,
                    clipped: false,
                    x_int: centered.norm_cheb_centers[r * p..(r + 1) * p].to_vec(),
                    lb: aabb.lo[r * p..(r + 1) * p].to_vec(),
                    ub: aabb.hi[r * p..(r + 1) * p].to_vec(),
                })
                .collect(),
        };
        init_regs.sort_unstable_by_key(|c| c.r);
        let n_input_regs = init_regs.len();

        if n_input_regs == 0 {
            return Self {
                p,
                plane_precision: cfg.plane_precision,
                layout: cfg.layout,
                eps_frag,
                max_dual_branches: cfg.max_dual_branches,
                max_q_l1,
                root: u32::MAX,
                nodes: Vec::new(),
                leaves: Vec::new(),
                leaf_regions: Vec::new(),
                planes_a_f64: Vec::new(),
                planes_b_f64: Vec::new(),
                planes_a_f32: Vec::new(),
                planes_b_f32: Vec::new(),
                planes_i16_a: Vec::new(),
                planes_i16_bq: Vec::new(),
                stats: OhddWcetStats::default(),
            };
        }

        let nr_all = centered.n_regions;
        let mut z1 = vec![0u64; nr_all];
        let mut z2 = vec![0u64; nr_all];
        for r in 0..nr_all {
            z1[r] = splitmix64(
                (r as u64)
                    .wrapping_mul(2)
                    .wrapping_add(0x1234_5678_9ABC_DEF0),
            );
            z2[r] = splitmix64(
                (r as u64)
                    .wrapping_mul(2)
                    .wrapping_add(0xFEDC_BA98_7654_3211),
            );
        }

        let threads = if cfg.threads == 0 {
            std::thread::available_parallelism()
                .map(|v| v.get())
                .unwrap_or(1)
                .min(24)
        } else {
            cfg.threads.min(32)
        };

        let mut eff_cfg = *cfg;
        if eff_cfg.max_depth == 0 {
            let log2_n = (n_input_regs.max(2) as f64).log2().ceil() as usize;
            eff_cfg.max_depth = if n_input_regs <= 512 {
                (log2_n + 8).clamp(8, 22)
            } else {
                (log2_n + 1).clamp(10, 18)
            };
        }
        if p > empqp_core::lp_stack::STACK_LP_MAX_D {
            // High-dimensional oblique polytopes benefit strongly from path-cut clipping in Stage-4 LP.
            eff_cfg.enable_ohdd_dag = false;
        }

        let mut dom_max_abs: Vec<f64> = (0..p)
            .map(|j| {
                let lo = centered.dom_norm_lo.get(j).copied().unwrap_or(-1.0);
                let hi = centered.dom_norm_hi.get(j).copied().unwrap_or(1.0);
                let d = lo.abs().max(hi.abs());
                if d.is_finite() {
                    d
                } else {
                    1.0
                }
            })
            .collect();
        for r in 0..centered.n_regions {
            for j in 0..p {
                let lo = aabb.lo[r * p + j];
                let hi = aabb.hi[r * p + j];
                if lo.is_finite() && lo.abs() > dom_max_abs[j] {
                    dom_max_abs[j] = lo.abs();
                }
                if hi.is_finite() && hi.abs() > dom_max_abs[j] {
                    dom_max_abs[j] = hi.abs();
                }
            }
        }

        let shared = BuildShared {
            centered,
            aabb,
            canon,
            cfg: eff_cfg,
            dom_max_abs,
            z1,
            z2,
            store: Mutex::new(RawTreeStore {
                nodes: Vec::with_capacity((n_input_regs * 2).min(cfg.max_nodes)),
                leaf_regions: Vec::with_capacity((n_input_regs * 2).min(cfg.max_nodes * 2)),
                extra_planes: Vec::new(),
            }),
            memo: ShardedMemo::new(),
            nodes_created: AtomicUsize::new(0),
            aborted: AtomicBool::new(false),
            dag_int_merges: AtomicU64::new(0),
            dag_leaf_merges: AtomicU64::new(0),
        };

        let raw_root = build_ohdd_rec(
            &shared,
            init_regs,
            Vec::new(),
            0,
            0xCAFE_BABE_1234_5678,
            threads,
        );
        let aborted = shared.aborted.load(Ordering::Relaxed);
        let dag_int_merges = shared.dag_int_merges.load(Ordering::Relaxed);
        let dag_leaf_merges = shared.dag_leaf_merges.load(Ordering::Relaxed);
        let store = shared.store.into_inner().unwrap_or_else(|e| e.into_inner());

        // If build hit max_nodes abort, fall back to a sound single leaf containing all valid input regions.
        if aborted || store.nodes.is_empty() {
            let mut leaf_regions: Vec<u32> = match region_subset {
                Some(sub) => sub
                    .iter()
                    .copied()
                    .filter(|&r| (r as usize) < nr_all)
                    .collect(),
                None => (0..nr_all as u32).collect(),
            };
            leaf_regions.sort_unstable_by(|&a, &b| {
                centered.norm_cheb_radii[b as usize]
                    .total_cmp(&centered.norm_cheb_radii[a as usize])
                    .then_with(|| a.cmp(&b))
            });
            let cnt = leaf_regions.len() as u32;
            let max_leaf_halfspaces: usize = leaf_regions
                .iter()
                .map(|&r| {
                    let ri = r as usize;
                    (centered.hs_offsets[ri + 1] - centered.hs_offsets[ri]) as usize
                })
                .sum();
            let leaves = vec![OhddLeafSpan { off: 0, cnt }];
            let stats = OhddWcetStats {
                n_internal: 0,
                n_leaves: 1,
                n_used_planes: 0,
                max_depth: 0,
                avg_leaf_depth: 0.0,
                max_leaf_size: cnt as usize,
                mean_leaf_size: cnt as f64,
                total_leaf_region_refs: cnt as usize,
                dup_factor: 1.0,
                dag_internal_merges: dag_int_merges,
                dag_leaf_merges,
                aborted: true,
                worst_case_dot_flops: 0,
                max_leaf_halfspaces,
                worst_case_total_dot_flops: max_leaf_halfspaces.saturating_mul(2 * p),
            };
            return Self {
                p,
                plane_precision: cfg.plane_precision,
                layout: cfg.layout,
                eps_frag,
                max_dual_branches: cfg.max_dual_branches,
                max_q_l1,
                root: OHDD_LEAF_BIT,
                nodes: Vec::new(),
                leaves,
                leaf_regions,
                planes_a_f64: Vec::new(),
                planes_b_f64: Vec::new(),
                planes_a_f32: Vec::new(),
                planes_b_f32: Vec::new(),
                planes_i16_a: Vec::new(),
                planes_i16_bq: Vec::new(),
                stats,
            };
        }

        let n_raw = store.nodes.len();
        let raw_nodes = &store.nodes;
        let is_int = |u: u32| -> bool { raw_nodes[u as usize].plane_idx != u32::MAX };

        // 1. Collect reachable leaves & sort each leaf's regions by descending Chebyshev radius.
        let mut reachable = vec![false; n_raw];
        {
            let mut stk = vec![raw_root];
            while let Some(u) = stk.pop() {
                if reachable[u as usize] {
                    continue;
                }
                reachable[u as usize] = true;
                let nd = raw_nodes[u as usize];
                if nd.plane_idx != u32::MAX {
                    stk.push(nd.right);
                    stk.push(nd.left);
                }
            }
        }

        let mut old_to_leaf = vec![u32::MAX; n_raw];
        let mut leaves: Vec<OhddLeafSpan> = Vec::new();
        let mut leaf_regions: Vec<u32> = Vec::new();
        let mut max_leaf_size = 0usize;
        let mut max_leaf_halfspaces = 0usize;
        for u in 0..n_raw {
            if !reachable[u] || raw_nodes[u].plane_idx != u32::MAX {
                continue;
            }
            let nd = raw_nodes[u];
            let s0 = nd.left as usize;
            let cnt = nd.right as usize;
            let new_off = leaf_regions.len() as u32;
            leaf_regions.extend_from_slice(&store.leaf_regions[s0..s0 + cnt]);
            let mut hs_sum = 0usize;
            for &r in &leaf_regions[new_off as usize..new_off as usize + cnt] {
                let ri = r as usize;
                hs_sum += (centered.hs_offsets[ri + 1] - centered.hs_offsets[ri]) as usize;
            }
            if hs_sum > max_leaf_halfspaces {
                max_leaf_halfspaces = hs_sum;
            }
            if cnt > 1 {
                leaf_regions[new_off as usize..new_off as usize + cnt].sort_unstable_by(
                    |&a, &b| {
                        centered.norm_cheb_radii[b as usize]
                            .total_cmp(&centered.norm_cheb_radii[a as usize])
                            .then_with(|| a.cmp(&b))
                    },
                );
            }
            if cnt > max_leaf_size {
                max_leaf_size = cnt;
            }
            old_to_leaf[u] = leaves.len() as u32;
            leaves.push(OhddLeafSpan {
                off: new_off,
                cnt: cnt as u32,
            });
        }

        // Single-leaf degenerate tree.
        if !is_int(raw_root) {
            let l_idx = old_to_leaf[raw_root as usize];
            let cnt = leaves[l_idx as usize].cnt as usize;
            let stats = OhddWcetStats {
                n_internal: 0,
                n_leaves: leaves.len(),
                n_used_planes: 0,
                max_depth: 0,
                avg_leaf_depth: 0.0,
                max_leaf_size,
                mean_leaf_size: cnt as f64,
                total_leaf_region_refs: leaf_regions.len(),
                dup_factor: (leaf_regions.len() as f64) / (n_input_regs.max(1) as f64),
                dag_internal_merges: dag_int_merges,
                dag_leaf_merges,
                aborted: false,
                worst_case_dot_flops: 0,
                max_leaf_halfspaces,
                worst_case_total_dot_flops: max_leaf_halfspaces.saturating_mul(2 * p),
            };
            return Self {
                p,
                plane_precision: cfg.plane_precision,
                layout: cfg.layout,
                eps_frag,
                max_dual_branches: cfg.max_dual_branches,
                max_q_l1,
                root: OHDD_LEAF_BIT | l_idx,
                nodes: Vec::new(),
                leaves,
                leaf_regions,
                planes_a_f64: Vec::new(),
                planes_b_f64: Vec::new(),
                planes_a_f32: Vec::new(),
                planes_b_f32: Vec::new(),
                planes_i16_a: Vec::new(),
                planes_i16_bq: Vec::new(),
                stats,
            };
        }

        // 2. Compute exact post-order height of every reachable node (iterative, no stack overflow).
        let mut height = vec![0usize; n_raw];
        {
            let mut vis = vec![0u8; n_raw];
            let mut stk: Vec<(u32, u8)> = Vec::with_capacity(n_raw.min(4096));
            stk.push((raw_root, 0));
            while let Some((u, st)) = stk.pop() {
                let ui = u as usize;
                if st == 0 {
                    if vis[ui] != 0 {
                        continue;
                    }
                    vis[ui] = 1;
                    let nd = raw_nodes[ui];
                    if nd.plane_idx == u32::MAX {
                        height[ui] = 0;
                        vis[ui] = 2;
                    } else {
                        stk.push((u, 1));
                        if vis[nd.right as usize] == 0 {
                            stk.push((nd.right, 0));
                        }
                        if vis[nd.left as usize] == 0 {
                            stk.push((nd.left, 0));
                        }
                    }
                } else {
                    let nd = raw_nodes[ui];
                    height[ui] = 1 + height[nd.left as usize].max(height[nd.right as usize]);
                    vis[ui] = 2;
                }
            }
        }
        let max_depth = height[raw_root as usize];

        // Compute average leaf depth via bounded BFS over reachable nodes.
        let mut min_depth = vec![u32::MAX; n_raw];
        {
            let mut q = VecDeque::new();
            min_depth[raw_root as usize] = 0;
            q.push_back(raw_root);
            while let Some(u) = q.pop_front() {
                let nd = raw_nodes[u as usize];
                if nd.plane_idx == u32::MAX {
                    continue;
                }
                let ndep = min_depth[u as usize] + 1;
                if min_depth[nd.left as usize] == u32::MAX {
                    min_depth[nd.left as usize] = ndep;
                    q.push_back(nd.left);
                }
                if min_depth[nd.right as usize] == u32::MAX {
                    min_depth[nd.right as usize] = ndep;
                    q.push_back(nd.right);
                }
            }
        }
        let mut depth_sum = 0u64;
        let mut leaf_cnt_seen = 0u64;
        for u in 0..n_raw {
            if reachable[u] && raw_nodes[u].plane_idx == u32::MAX && min_depth[u] != u32::MAX {
                depth_sum += min_depth[u] as u64;
                leaf_cnt_seen += 1;
            }
        }
        let avg_leaf_depth = if leaf_cnt_seen > 0 {
            depth_sum as f64 / leaf_cnt_seen as f64
        } else {
            0.0
        };

        // 3. Emit reachable internal nodes in the requested cache layout order.
        let mut emit_seq: Vec<u32> = Vec::with_capacity(n_raw);
        let mut emitted = vec![false; n_raw];

        match cfg.layout {
            OhddLayoutOrder::BlockedB4 => {
                let mut block_roots = VecDeque::new();
                let mut queued = vec![false; n_raw];
                queued[raw_root as usize] = true;
                block_roots.push_back(raw_root);
                while let Some(br) = block_roots.pop_front() {
                    if !is_int(br) || emitted[br as usize] {
                        continue;
                    }
                    let mut loc_q = [(0u32, 0usize); 32];
                    let mut qh = 0usize;
                    let mut qt = 0usize;
                    emitted[br as usize] = true;
                    loc_q[qt] = (br, 0);
                    qt += 1;
                    while qh < qt {
                        let (u, rd) = loc_q[qh];
                        qh += 1;
                        emit_seq.push(u);
                        let nd = raw_nodes[u as usize];
                        for v in [nd.left, nd.right] {
                            if !is_int(v) || emitted[v as usize] {
                                continue;
                            }
                            if rd + 1 < 4 && qt < 32 {
                                emitted[v as usize] = true;
                                loc_q[qt] = (v, rd + 1);
                                qt += 1;
                            } else if !queued[v as usize] {
                                queued[v as usize] = true;
                                block_roots.push_back(v);
                            }
                        }
                    }
                }
            }
            OhddLayoutOrder::Veb => {
                fn collect_frontier(
                    cur: u32,
                    d: usize,
                    h_top: usize,
                    raw_nodes: &[RawOhddNode],
                    emitted: &[bool],
                    frontier: &mut Vec<u32>,
                ) {
                    if raw_nodes[cur as usize].plane_idx == u32::MAX || emitted[cur as usize] {
                        return;
                    }
                    if d == h_top {
                        frontier.push(cur);
                        return;
                    }
                    let nd = raw_nodes[cur as usize];
                    collect_frontier(nd.left, d + 1, h_top, raw_nodes, emitted, frontier);
                    collect_frontier(nd.right, d + 1, h_top, raw_nodes, emitted, frontier);
                }

                fn emit_veb(
                    u: u32,
                    h: usize,
                    raw_nodes: &[RawOhddNode],
                    height: &[usize],
                    emitted: &mut [bool],
                    emit_seq: &mut Vec<u32>,
                ) {
                    if raw_nodes[u as usize].plane_idx == u32::MAX || emitted[u as usize] {
                        return;
                    }
                    if h <= 1 {
                        emitted[u as usize] = true;
                        emit_seq.push(u);
                        return;
                    }
                    let h_top = h / 2;
                    let h_bot = h - h_top;
                    let mut frontier = Vec::new();
                    collect_frontier(u, 0, h_top, raw_nodes, emitted, &mut frontier);
                    emit_veb(u, h_top, raw_nodes, height, emitted, emit_seq);
                    for fnode in frontier {
                        if !emitted[fnode as usize] {
                            emit_veb(
                                fnode,
                                h_bot.min(height[fnode as usize]),
                                raw_nodes,
                                height,
                                emitted,
                                emit_seq,
                            );
                        }
                    }
                }

                emit_veb(
                    raw_root,
                    height[raw_root as usize],
                    raw_nodes,
                    &height,
                    &mut emitted,
                    &mut emit_seq,
                );
                for u in 0..n_raw {
                    if reachable[u] && is_int(u as u32) && !emitted[u] {
                        emitted[u] = true;
                        emit_seq.push(u as u32);
                    }
                }
            }
        }

        let mut old_to_int = vec![u32::MAX; n_raw];
        for (new_idx, &old_u) in emit_seq.iter().enumerate() {
            old_to_int[old_u as usize] = new_idx as u32;
        }

        // 4. Reorder used planes in BFS depth order (shallowest/hottest planes sit in L1d!).
        let n_canon = canon.planes.len();
        let total_raw_planes = n_canon + store.extra_planes.len();
        let mut plane_remap = vec![u32::MAX; total_raw_planes];
        let mut planes_a_f64: Vec<f64> = Vec::new();
        let mut planes_b_f64: Vec<f64> = Vec::new();
        {
            let mut vis = vec![false; n_raw];
            let mut q = VecDeque::new();
            vis[raw_root as usize] = true;
            q.push_back(raw_root);
            while let Some(u) = q.pop_front() {
                let nd = raw_nodes[u as usize];
                if nd.plane_idx == u32::MAX {
                    continue;
                }
                let p_raw = nd.plane_idx as usize;
                if plane_remap[p_raw] == u32::MAX {
                    let new_pid = planes_b_f64.len() as u32;
                    plane_remap[p_raw] = new_pid;
                    let pl = if p_raw < n_canon {
                        &canon.planes[p_raw]
                    } else {
                        &store.extra_planes[p_raw - n_canon]
                    };
                    planes_a_f64.extend_from_slice(&pl.a);
                    planes_b_f64.push(pl.b);
                }
                if !vis[nd.left as usize] {
                    vis[nd.left as usize] = true;
                    q.push_back(nd.left);
                }
                if !vis[nd.right as usize] {
                    vis[nd.right as usize] = true;
                    q.push_back(nd.right);
                }
            }
        }

        let n_used_planes = planes_b_f64.len();
        let mut planes_a_f32 = Vec::new();
        let mut planes_b_f32 = Vec::new();
        let mut planes_i16_a = Vec::new();
        let mut planes_i16_bq = Vec::new();

        // Guard I16 RHS saturation (|b| >= 7.5 overflows i32 at scale 16384^2) and F32 overflow.
        let max_abs_b = planes_b_f64.iter().fold(0.0f64, |acc, &v| {
            if v.is_finite() {
                acc.max(v.abs())
            } else {
                f64::INFINITY
            }
        });
        let actual_precision = match cfg.plane_precision {
            OhddPlanePrecision::I16 if max_abs_b >= 7.5 => {
                if max_abs_b < 1e30 {
                    OhddPlanePrecision::F32
                } else {
                    OhddPlanePrecision::F64
                }
            }
            OhddPlanePrecision::F32 if max_abs_b >= 1e30 => OhddPlanePrecision::F64,
            other => other,
        };
        if actual_precision != cfg.plane_precision && cfg.eps_frag <= 0.0 {
            eps_frag = auto_eps(actual_precision);
        }

        match actual_precision {
            OhddPlanePrecision::F64 => {}
            OhddPlanePrecision::F32 => {
                planes_a_f32 = planes_a_f64.iter().map(|&v| v as f32).collect();
                planes_b_f32 = planes_b_f64.iter().map(|&v| v as f32).collect();
            }
            OhddPlanePrecision::I16 => {
                planes_i16_a.reserve(n_used_planes * p);
                planes_i16_bq.reserve(n_used_planes);
                for pid in 0..n_used_planes {
                    let row = &planes_a_f64[pid * p..(pid + 1) * p];
                    for &aj in row {
                        let q = (aj * OHDD_I16_SCALE).round().clamp(-32_767.0, 32_767.0) as i16;
                        planes_i16_a.push(q);
                    }
                    let bq = (planes_b_f64[pid] * (OHDD_I16_SCALE * OHDD_I16_SCALE))
                        .round()
                        .clamp((i32::MIN + 1) as f64, (i32::MAX - 1) as f64)
                        as i32;
                    planes_i16_bq.push(bq);
                }
            }
        }

        // 5. Materialize final 12 B DictNode12 array!
        let mut nodes = Vec::with_capacity(emit_seq.len());
        for &old_u in &emit_seq {
            let nd = raw_nodes[old_u as usize];
            let left = if is_int(nd.left) {
                old_to_int[nd.left as usize]
            } else {
                OHDD_LEAF_BIT | old_to_leaf[nd.left as usize]
            };
            let right = if is_int(nd.right) {
                old_to_int[nd.right as usize]
            } else {
                OHDD_LEAF_BIT | old_to_leaf[nd.right as usize]
            };
            nodes.push(DictNode12 {
                plane_id: plane_remap[nd.plane_idx as usize],
                left,
                right,
            });
        }

        let n_leaves = leaves.len();
        let total_refs = leaf_regions.len();
        let stats = OhddWcetStats {
            n_internal: nodes.len(),
            n_leaves,
            n_used_planes,
            max_depth,
            avg_leaf_depth,
            max_leaf_size,
            mean_leaf_size: if n_leaves > 0 {
                total_refs as f64 / n_leaves as f64
            } else {
                0.0
            },
            total_leaf_region_refs: total_refs,
            dup_factor: (total_refs as f64) / (n_input_regs.max(1) as f64),
            dag_internal_merges: dag_int_merges,
            dag_leaf_merges,
            aborted: false,
            worst_case_dot_flops: max_depth.saturating_mul(2 * p),
            max_leaf_halfspaces,
            worst_case_total_dot_flops: max_depth
                .saturating_add(max_leaf_halfspaces)
                .saturating_mul(2 * p),
        };

        Self {
            p,
            plane_precision: actual_precision,
            layout: cfg.layout,
            eps_frag,
            max_dual_branches: cfg.max_dual_branches,
            max_q_l1,
            root: 0,
            nodes,
            leaves,
            leaf_regions,
            planes_a_f64,
            planes_b_f64,
            planes_a_f32,
            planes_b_f32,
            planes_i16_a,
            planes_i16_bq,
            stats,
        }
    }

    /// Total heap footprint in bytes (`DictNode12` + leaf spans + leaf regions + plane dictionary).
    pub fn memory_bytes(&self) -> usize {
        let dict_bytes = match self.plane_precision {
            OhddPlanePrecision::F64 => (self.planes_a_f64.len() + self.planes_b_f64.len()) * 8,
            OhddPlanePrecision::F32 => (self.planes_a_f32.len() + self.planes_b_f32.len()) * 4,
            OhddPlanePrecision::I16 => self.planes_i16_a.len() * 2 + self.planes_i16_bq.len() * 4,
        };
        self.nodes.len() * core::mem::size_of::<DictNode12>()
            + self.leaves.len() * core::mem::size_of::<OhddLeafSpan>()
            + self.leaf_regions.len() * 4
            + dict_bytes
    }

    #[inline]
    fn eval_plane_signed(
        &self,
        pid: usize,
        q_hat: &[f64],
        q_f32: &[f32],
        q_i16: &[i16],
        force_f64: bool,
    ) -> f64 {
        let p = self.p;
        if force_f64 {
            let row = &self.planes_a_f64[pid * p..(pid + 1) * p];
            let mut acc = -self.planes_b_f64[pid];
            for j in 0..p {
                acc = fmadd(row[j], q_hat[j], acc);
            }
            return acc;
        }
        match self.plane_precision {
            OhddPlanePrecision::F64 => {
                let row = &self.planes_a_f64[pid * p..(pid + 1) * p];
                let mut acc = -self.planes_b_f64[pid];
                for j in 0..p {
                    acc = fmadd(row[j], q_hat[j], acc);
                }
                acc
            }
            OhddPlanePrecision::F32 => {
                let row = &self.planes_a_f32[pid * p..(pid + 1) * p];
                let mut acc = -self.planes_b_f32[pid];
                for j in 0..p {
                    acc = empqp_core::cpu::fmadd_f32(row[j], q_f32[j], acc);
                }
                acc as f64
            }
            OhddPlanePrecision::I16 => {
                let row = &self.planes_i16_a[pid * p..(pid + 1) * p];
                let mut acc = -(self.planes_i16_bq[pid] as i64);
                for j in 0..p {
                    acc += (row[j] as i64) * (q_i16[j] as i64);
                }
                (acc as f64) * (1.0 / (OHDD_I16_SCALE * OHDD_I16_SCALE))
            }
        }
    }

    /// Strict zero-backtracking root-to-leaf walk returning the primary leaf's region slice.
    #[inline]
    pub fn primary_leaf(&self, q_hat: &[f64]) -> Option<&[u32]> {
        if self.root == u32::MAX || q_hat.len() < self.p {
            return None;
        }
        let p = self.p;
        let mut q_l1 = 0.0f64;
        let mut max_abs = 0.0f64;
        for &v in &q_hat[..p] {
            if !v.is_finite() {
                return None;
            }
            let av = v.abs();
            q_l1 += av;
            if av > max_abs {
                max_abs = av;
            }
        }
        let q_l1_lim = self.max_q_l1 * (1.0 + 1e-12);
        let force_f64 = match self.plane_precision {
            OhddPlanePrecision::I16 => max_abs > 1.98 || q_l1 > q_l1_lim,
            OhddPlanePrecision::F32 => max_abs > 1e30 || q_l1 > q_l1_lim,
            OhddPlanePrecision::F64 => false,
        };
        let mut q_f32_stack = [0.0f32; 32];
        let q_f32_dyn;
        let q_f32: &[f32] = if !force_f64 && self.plane_precision == OhddPlanePrecision::F32 {
            if p <= 32 {
                for j in 0..p {
                    q_f32_stack[j] = q_hat[j] as f32;
                }
                &q_f32_stack[..p]
            } else {
                q_f32_dyn = q_hat[..p].iter().map(|&v| v as f32).collect::<Vec<f32>>();
                &q_f32_dyn
            }
        } else {
            &[]
        };
        let mut q_i16_stack = [0i16; 32];
        let q_i16_dyn;
        let q_i16: &[i16] = if !force_f64 && self.plane_precision == OhddPlanePrecision::I16 {
            if p <= 32 {
                for j in 0..p {
                    q_i16_stack[j] = (q_hat[j].clamp(-1.99, 1.99) * OHDD_I16_SCALE).round() as i16;
                }
                &q_i16_stack[..p]
            } else {
                q_i16_dyn = q_hat[..p]
                    .iter()
                    .map(|&v| (v.clamp(-1.99, 1.99) * OHDD_I16_SCALE).round() as i16)
                    .collect::<Vec<i16>>();
                &q_i16_dyn
            }
        } else {
            &[]
        };

        let mut cur = self.root;
        while (cur & OHDD_LEAF_BIT) == 0 {
            let nd = self.nodes[cur as usize];
            let s = self.eval_plane_signed(nd.plane_id as usize, q_hat, q_f32, q_i16, force_f64);
            cur = if s <= 0.0 { nd.left } else { nd.right };
        }
        let spn = self.leaves[(cur & OHDD_IDX_MASK) as usize];
        Some(&self.leaf_regions[spn.off as usize..(spn.off + spn.cnt) as usize])
    }

    /// Zero-allocation OHDD leaf traversal with calibrated `eps_frag` dual-branch guard.
    ///
    /// Always visits the primary root-to-leaf path FIRST; if `on_leaf` returns `None`, deterministically
    /// explores alternate branches recorded where `|a^T q_hat - b| <= eps_frag` (bounded by
    /// `max_dual_branches`). Stops immediately when `on_leaf` returns `Some(T)`.
    pub fn visit_leaves<T, F>(
        &self,
        q_hat: &[f64],
        eps_frag_override: Option<f64>,
        mut on_leaf: F,
    ) -> Option<T>
    where
        F: FnMut(&[u32]) -> Option<T>,
    {
        if self.root == u32::MAX || q_hat.len() < self.p {
            return None;
        }
        let p = self.p;
        let mut q_l1 = 0.0f64;
        let mut max_abs = 0.0f64;
        for &v in &q_hat[..p] {
            if !v.is_finite() {
                return None;
            }
            let av = v.abs();
            q_l1 += av;
            if av > max_abs {
                max_abs = av;
            }
        }
        let eps = eps_frag_override.unwrap_or(self.eps_frag);
        let max_alt = self.max_dual_branches;
        let q_l1_lim = self.max_q_l1 * (1.0 + 1e-12);
        let force_f64 = match self.plane_precision {
            OhddPlanePrecision::I16 => max_abs > 1.98 || q_l1 > q_l1_lim,
            OhddPlanePrecision::F32 => max_abs > 1e30 || q_l1 > q_l1_lim,
            OhddPlanePrecision::F64 => false,
        };

        let mut q_f32_stack = [0.0f32; 32];
        let q_f32_dyn;
        let q_f32: &[f32] = if !force_f64 && self.plane_precision == OhddPlanePrecision::F32 {
            if p <= 32 {
                for j in 0..p {
                    q_f32_stack[j] = q_hat[j] as f32;
                }
                &q_f32_stack[..p]
            } else {
                q_f32_dyn = q_hat[..p].iter().map(|&v| v as f32).collect::<Vec<f32>>();
                &q_f32_dyn
            }
        } else {
            &[]
        };
        let mut q_i16_stack = [0i16; 32];
        let q_i16_dyn;
        let q_i16: &[i16] = if !force_f64 && self.plane_precision == OhddPlanePrecision::I16 {
            if p <= 32 {
                for j in 0..p {
                    q_i16_stack[j] = (q_hat[j].clamp(-1.99, 1.99) * OHDD_I16_SCALE).round() as i16;
                }
                &q_i16_stack[..p]
            } else {
                q_i16_dyn = q_hat[..p]
                    .iter()
                    .map(|&v| (v.clamp(-1.99, 1.99) * OHDD_I16_SCALE).round() as i16)
                    .collect::<Vec<i16>>();
                &q_i16_dyn
            }
        } else {
            &[]
        };

        let mut stack = [0u32; 64];
        let mut sp = 0usize;
        let mut spill: Vec<u32> = Vec::new();
        stack[sp] = self.root;
        sp += 1;

        let mut leaves_visited = 0usize;
        let leaf_limit = 1 + max_alt;
        let mut visited_leaf_ids = [u32::MAX; 32];
        let mut n_vis_ids = 0usize;
        let mut visited_spill: Vec<u32> = Vec::new();

        while (sp > 0 || !spill.is_empty()) && leaves_visited < leaf_limit {
            let mut cur = if let Some(sv) = spill.pop() {
                sv
            } else {
                sp -= 1;
                stack[sp]
            };
            while (cur & OHDD_LEAF_BIT) == 0 {
                let nd = self.nodes[cur as usize];
                let s =
                    self.eval_plane_signed(nd.plane_id as usize, q_hat, q_f32, q_i16, force_f64);
                let (primary, alt) = if s <= 0.0 {
                    (nd.left, nd.right)
                } else {
                    (nd.right, nd.left)
                };
                if eps > 0.0 && max_alt > 0 && s.abs() <= eps {
                    if sp < stack.len() && spill.is_empty() {
                        stack[sp] = alt;
                        sp += 1;
                    } else {
                        spill.push(alt);
                    }
                }
                cur = primary;
            }
            let lid = cur & OHDD_IDX_MASK;
            if visited_leaf_ids[..n_vis_ids].contains(&lid) || visited_spill.contains(&lid) {
                continue;
            }
            if n_vis_ids < visited_leaf_ids.len() {
                visited_leaf_ids[n_vis_ids] = lid;
                n_vis_ids += 1;
            } else {
                visited_spill.push(lid);
            }
            leaves_visited += 1;
            let spn = self.leaves[lid as usize];
            let regs = &self.leaf_regions[spn.off as usize..(spn.off + spn.cnt) as usize];
            if let Some(hit) = on_leaf(regs) {
                return Some(hit);
            }
        }
        None
    }
}
