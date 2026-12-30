//! Exact weak-duality-certified `k-DOP` bounds and `1.00x` zero-duplication 8-way SAH BVH.
//!
//! # Architectural Boundary
//! Single Source of Truth for bounding-volume construction and traversal across `empqp-online`
//! (`ExactSearchIndex`, `ExplicitEvaluator`), `empqp-codegen-c`, and `empqp-cuda`.
//! - `#![forbid(unsafe_code)]`: all SIMD projection/quantization/box-test hot paths delegate to
//!   [`crate::index::simd_index`].
//! - Reuses [`crate::index::preprocess::lp_certified_max_support`] (`empqp-core` LP solvers) —
//!   zero copy-pasted LP solvers.
//! - Operates in affine-centered `q_hat` coordinates so `f32`/`i16`/`u8` quantization has zero
//!   catastrophic cancellation even when `||theta_center|| ~ 1e8` or scales are anisotropic.

#![forbid(unsafe_code)]

use empqp_core::cpu::{fmadd, CpuTier, HugeVec};
use empqp_core::eft::{f64_to_f32_down, f64_to_f32_up};
use empqp_core::lp_stack::{STACK_LP32_MAX_M, STACK_LP_MAX_D};

use crate::evaluator::{resolve_parallel_batch_plan, run_scoped_batch};
use crate::index::preprocess::{
    lp_certified_max_support, CenteredHalfspaces, RegionAabbBounds, SupportLpScratch,
};
use crate::index::simd_index;

/// Maximum supported `k-DOP` direction count (`K <= 64`).
pub const MAX_KDOP_K: usize = 64;
/// Fixed BVH internal branching factor (`8`-way wide SAH BVH).
pub const BVH_FANOUT: usize = 8;
/// Sentinel handle indicating an unused child slot or empty tree.
pub const EMPTY_CHILD: u32 = u32::MAX;
/// Maximum parameter dimension supported by per-node local tight slabs (`p <= 32`).
pub const LOCAL_SLAB_MAX_P: usize = 32;

/// Padded dimension count (`p` rounded up to a multiple of `2`) for packed local tight slab `v_f32`.
#[inline]
pub const fn local_slab_p_pad2(p: usize) -> usize {
    (p + 1) & !1
}

/// Byte offset of `base: f64` inside one packed local tight slab record (`8`-byte aligned).
#[inline]
pub const fn local_slab_base_offset(p: usize) -> usize {
    local_slab_p_pad2(p) * 4
}

/// Byte offset of `c_lo_rel: [f32; 8]` inside one packed local tight slab record (`8`-byte aligned).
#[inline]
pub const fn local_slab_lo_offset(p: usize) -> usize {
    local_slab_base_offset(p) + 8
}

/// Byte offset of `c_hi_rel: [f32; 8]` inside one packed local tight slab record (`8`-byte aligned).
#[inline]
pub const fn local_slab_hi_offset(p: usize) -> usize {
    local_slab_lo_offset(p) + 32
}

/// Total byte stride of one packed local tight slab record (`8`-byte aligned; `96 B` for `p = 6`).
#[inline]
pub const fn local_slab_stride_bytes(p: usize) -> usize {
    local_slab_hi_offset(p) + 32
}

/// Direction-selection strategy for `k-DOP` polytope envelopes.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum KdopDirectionSelector {
    /// Coordinate axes only (`K = min(p, 64)` — reuses exact LP-AABBs with zero extra LPs).
    AxesOnly,
    /// Coordinate axes `0..p` plus antipodal spherical `k-means++` over normalized facet normals.
    AntipodalKmeans,
}

/// Internal node quantization mode for [`KdopBvh`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum BvhQuant {
    /// Global 16-bit integer quantization (`i16`, ultra-fast `AVX2` `subs_epi16`).
    I16,
    /// Parent-relative 8-bit quantization (`u8`, 2x smaller RAM for large 32-DOP partitions).
    U8Cw,
}

/// Per-region leaf bounding-volume filter inside [`KdopBvh`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum BvhLeafFilter {
    /// No per-item leaf filter (visit every region in the leaf).
    None,
    /// Global 16-bit integer `k-DOP` box per leaf item.
    I16Global,
    /// Leaf-local 8-bit integer `k-DOP` box per leaf item (50% leaf RAM).
    U8Local,
}

/// Build configuration for [`KdopBvh`].
#[derive(Copy, Clone, Debug)]
pub struct KdopBvhConfig {
    /// Number of `k-DOP` directions (`p <= k <= 64`; clamped to `[min(p, 64), 64]`).
    pub k_dirs: usize,
    /// Direction selection strategy.
    pub direction_selector: KdopDirectionSelector,
    /// Maximum regions per leaf (`1..=64`).
    pub leaf_size: usize,
    /// Internal node quantization mode.
    pub qmode: BvhQuant,
    /// Leaf item filter mode.
    pub leaf_filter: BvhLeafFilter,
    /// Number of directions stored per leaf item (`0` => same as `k_dirs`).
    pub leaf_k: usize,
    /// Order visited children/items by deepest penetration first (LIFO stack).
    pub order_penetration: bool,
    /// Internal `I16` BVH child ordering mode: `0` = abs penetration, `1` = `min_rel`,
    /// `2` = `min_rel + mean_rel` (default `2`, tie-broken relative penetration via `_mm256_rcp_ps`).
    pub order_mode: u8,
    /// Halfspace tolerance padding used when certifying `k-DOP` support bounds.
    pub tol_pad: f64,
    /// Worker thread count (`0` => auto).
    pub threads: usize,
    /// Maximum subtree region count eligible for per-node local tight slabs (`0` => disabled).
    pub local_slab_max_count: usize,
    /// Number of per-node local tight slab directions (`0..=2`; `0` => disabled, `0 B` overhead).
    pub local_slab_dirs: usize,
    /// Adaptive gating threshold on expected child survival ratio `J(v)` (default `0.75`).
    pub local_slab_gain_thresh: f64,
}

impl Default for KdopBvhConfig {
    fn default() -> Self {
        Self {
            k_dirs: 16,
            direction_selector: KdopDirectionSelector::AntipodalKmeans,
            leaf_size: 8,
            qmode: BvhQuant::I16,
            leaf_filter: BvhLeafFilter::I16Global,
            leaf_k: 0,
            order_penetration: true,
            order_mode: 2,
            tol_pad: 1e-8,
            threads: 0,
            local_slab_max_count: 0,
            local_slab_dirs: 0,
            local_slab_gain_thresh: 0.75,
        }
    }
}

/// Metadata for one `U8Local` BVH leaf (`leaf_orig_reg[start..start+count]`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct LeafMeta {
    pub start: u32,
    pub count: u32,
    /// Offset into [`KdopBvh::leaf_plo_pinv`] (`2 * leaf_kp` floats per leaf).
    pub plo_off: u32,
}

#[inline]
pub const fn is_leaf_handle(h: u32) -> bool {
    (h & 0x8000_0000u32) != 0
}

#[inline]
pub const fn encode_leaf_direct(start: u32, count: u32) -> u32 {
    assert!(
        start < (1u32 << 25),
        "KdopBvh::encode_leaf_direct start overflow (>= 2^25)"
    );
    assert!(
        count >= 1 && count <= 64,
        "KdopBvh::encode_leaf_direct count out of 1..=64"
    );
    0x8000_0000u32 | ((count - 1) << 25) | start
}

#[inline]
pub const fn leaf_start_direct(h: u32) -> u32 {
    h & 0x01FF_FFFFu32
}

#[inline]
pub const fn leaf_count_direct(h: u32) -> u32 {
    ((h >> 25) & 0x3Fu32) + 1
}

#[inline]
pub const fn encode_leaf_id(leaf_id: u32) -> u32 {
    0x8000_0000u32 | (leaf_id & 0x7FFF_FFFFu32)
}

#[inline]
pub const fn decode_leaf_id(h: u32) -> u32 {
    h & 0x7FFF_FFFFu32
}

/// Pack `(prio, handle)` into a `u64` key for the global 4-ary Max-Heap.
///
/// - When `use_best_first` (`order_penetration && qmode == I16 && order_mode == 2`), `pen`
///   already encodes `pen_rel + tight_bonus`; adding `8192` for leaf handles ensures tight
///   leaves are evaluated before further internal expansions while preserving high-`pen_rel`
///   dominance for true interior points.
/// - Otherwise, `seq` (incremented once per expanded internal node) preserves exact
///   penetration-ordered LIFO DFS inside the same 4-ary heap structure.
#[inline(always)]
pub(crate) fn pack_bvh_heap_key(ch_h: u32, pen: i32, use_best_first: bool, seq: u32) -> u64 {
    let prio: u32 = if use_best_first {
        let base = pen.max(0) as u32;
        let leaf_bonus = if is_leaf_handle(ch_h) { 8_192u32 } else { 0u32 };
        base.saturating_add(leaf_bonus)
    } else {
        let p_u = pen.clamp(0, 65_535) as u32;
        let s_hi = seq.min(65_535);
        (s_hi << 16) | p_u
    };
    ((prio as u64) << 32) | (ch_h as u64)
}

#[inline(always)]
fn sift_up_4ary(a: &mut [u64], mut i: usize) {
    let val = a[i];
    while i > 0 {
        let p = (i - 1) >> 2;
        let pv = a[p];
        if val <= pv {
            break;
        }
        a[i] = pv;
        i = p;
    }
    a[i] = val;
}

#[inline(always)]
fn sift_down_4ary(a: &mut [u64], mut i: usize) {
    let n = a.len();
    let val = a[i];
    loop {
        let c = (i << 2) + 1;
        if c >= n {
            break;
        }
        let mut best_c = c;
        let mut best_v = a[c];
        if c + 3 < n {
            let v1 = a[c + 1];
            if v1 > best_v {
                best_v = v1;
                best_c = c + 1;
            }
            let v2 = a[c + 2];
            if v2 > best_v {
                best_v = v2;
                best_c = c + 2;
            }
            let v3 = a[c + 3];
            if v3 > best_v {
                best_v = v3;
                best_c = c + 3;
            }
        } else {
            let mut k = c + 1;
            while k < n {
                let vk = a[k];
                if vk > best_v {
                    best_v = vk;
                    best_c = k;
                }
                k += 1;
            }
        }
        if val >= best_v {
            break;
        }
        a[i] = best_v;
        i = best_c;
    }
    a[i] = val;
}

/// Zero-allocation stack 4-ary Max-Heap (`512` entries) with seamless `Vec<u64>` spill on overflow.
pub(crate) struct BvhMaxHeap512 {
    buf: [u64; 512],
    len: usize,
    spill: Vec<u64>,
    spilled: bool,
}

impl BvhMaxHeap512 {
    #[inline]
    pub(crate) fn new() -> Self {
        Self {
            buf: [0u64; 512],
            len: 0,
            spill: Vec::new(),
            spilled: false,
        }
    }

    #[inline]
    pub(crate) fn peek(&self) -> Option<u64> {
        if !self.spilled {
            if self.len > 0 {
                Some(self.buf[0])
            } else {
                None
            }
        } else {
            self.spill.first().copied()
        }
    }

    #[inline]
    pub(crate) fn push(&mut self, key: u64) {
        if !self.spilled {
            if self.len < 512 {
                let i = self.len;
                self.buf[i] = key;
                self.len = i + 1;
                sift_up_4ary(&mut self.buf[..self.len], i);
                return;
            }
            self.spill.reserve(1024);
            self.spill.extend_from_slice(&self.buf);
            self.spill.push(key);
            let last = self.spill.len() - 1;
            sift_up_4ary(&mut self.spill, last);
            self.spilled = true;
            self.len = 0;
        } else {
            self.spill.push(key);
            let last = self.spill.len() - 1;
            sift_up_4ary(&mut self.spill, last);
        }
    }

    #[inline]
    pub(crate) fn pop(&mut self) -> Option<u64> {
        if !self.spilled {
            if self.len == 0 {
                return None;
            }
            let top = self.buf[0];
            self.len -= 1;
            if self.len > 0 {
                self.buf[0] = self.buf[self.len];
                sift_down_4ary(&mut self.buf[..self.len], 0);
            }
            Some(top)
        } else {
            if self.spill.is_empty() {
                return None;
            }
            let top = self.spill[0];
            let last = self.spill.pop()?;
            if !self.spill.is_empty() {
                self.spill[0] = last;
                sift_down_4ary(&mut self.spill, 0);
            }
            Some(top)
        }
    }
}

#[inline]
const fn pad_kdop_k(k: usize) -> usize {
    if k <= 8 {
        8
    } else {
        (k + 15) & !15
    }
}

// ---------------------------------------------------------------------------
// 1. Antipodal Spherical k-means++ Direction Selection & Exact Certified k-DOP
// ---------------------------------------------------------------------------

/// Select `k_eff` unit directions `[k_eff * p]` in centered `q_hat` space.
///
/// The first `min(p, k_eff)` directions are always the coordinate axes `e_j`, allowing exact
/// reuse of [`RegionAabbBounds`] with zero redundant LP solves.
pub fn select_kdop_directions(
    centered: &CenteredHalfspaces,
    k_want: usize,
    selector: KdopDirectionSelector,
) -> (usize, Vec<f64>) {
    let p = centered.p;
    let k_min = p.clamp(1, MAX_KDOP_K);
    let k_eff = match selector {
        KdopDirectionSelector::AxesOnly => k_min,
        KdopDirectionSelector::AntipodalKmeans => {
            if p <= 1 {
                k_min
            } else {
                k_want.clamp(k_min, MAX_KDOP_K)
            }
        }
    };

    let mut dirs = vec![0.0f64; k_eff * p];
    let n_axes = p.min(k_eff);
    for j in 0..n_axes {
        dirs[j * p + j] = 1.0;
    }
    if k_eff <= n_axes {
        return (k_eff, dirs);
    }

    // Collect deterministic subsample of unit facet normals in q_hat space.
    let nh = centered.b_hat.len();
    let stride = (nh / 32_768).max(1);
    let mut pool: Vec<f64> = Vec::with_capacity((nh / stride).min(32_768) * p);
    let mut tmp = vec![0.0f64; p];

    let mut h = 0usize;
    while h < nh {
        if centered.inv_row_norm_box[h] > 0.0 {
            let row = &centered.a_hat[h * p..(h + 1) * p];
            let mut n2 = 0.0f64;
            let mut finite = true;
            for j in 0..p {
                let v = row[j];
                if !v.is_finite() {
                    finite = false;
                    break;
                }
                n2 = fmadd(v, v, n2);
            }
            if finite && n2 > 1e-24 {
                let inv = 1.0 / n2.sqrt();
                for j in 0..p {
                    tmp[j] = row[j] * inv;
                }
                // Skip near-axis normals already represented by e_0..e_{p-1}.
                let mut near_axis = false;
                for j in 0..n_axes {
                    if tmp[j].abs() > 0.992 {
                        near_axis = true;
                        break;
                    }
                }
                if !near_axis {
                    pool.extend_from_slice(&tmp);
                }
            }
        }
        h += stride;
    }

    let n_pool = pool.len() / p;
    if n_pool == 0 {
        // Every facet in the partition is already axis-aligned: extra random unit directions
        // cannot tighten box bounds, so return the coordinate axes with zero extra LP solves.
        dirs.truncate(n_axes * p);
        return (n_axes, dirs);
    }
    let mut filled = n_axes;

    {
        // Deduplicate down to at most 4096 well-spread representatives for fast greedy seeding.
        let mut seed_pool: Vec<f64> = Vec::with_capacity(n_pool.min(4096) * p);
        let pool_step = (n_pool / 4096).max(1);
        let mut idx = 0usize;
        while idx < n_pool {
            seed_pool.extend_from_slice(&pool[idx * p..(idx + 1) * p]);
            idx += pool_step;
        }
        let n_seed = seed_pool.len() / p;

        // Deterministic antipodal farthest-point seeding (k-means++ deterministic mode).
        let mut max_abs_dot = vec![0.0f64; n_seed];
        for i in 0..n_seed {
            let v = &seed_pool[i * p..(i + 1) * p];
            let mut best = 0.0f64;
            for k in 0..filled {
                let dk = &dirs[k * p..(k + 1) * p];
                let mut dot = 0.0f64;
                for j in 0..p {
                    dot = fmadd(v[j], dk[j], dot);
                }
                let ad = dot.abs();
                if ad > best {
                    best = ad;
                }
            }
            max_abs_dot[i] = best;
        }

        while filled < k_eff {
            let mut best_i = None;
            let mut best_mc = 0.999f64;
            for (i, &mc) in max_abs_dot.iter().enumerate() {
                if mc < best_mc {
                    best_mc = mc;
                    best_i = Some(i);
                }
            }
            let Some(bi) = best_i else {
                break;
            };
            let chosen = &seed_pool[bi * p..(bi + 1) * p];
            dirs[filled * p..(filled + 1) * p].copy_from_slice(chosen);
            for (i, mc) in max_abs_dot.iter_mut().enumerate() {
                let v = &seed_pool[i * p..(i + 1) * p];
                let mut dot = 0.0f64;
                for j in 0..p {
                    dot = fmadd(v[j], chosen[j], dot);
                }
                let ad = dot.abs();
                if ad > *mc {
                    *mc = ad;
                }
            }
            filled += 1;
        }

        // 6 Lloyd iterations of antipodal spherical k-means keeping axes [0..n_axes] fixed.
        let n_learned = filled.saturating_sub(n_axes);
        if n_learned > 0 && n_pool >= n_learned {
            let mut sums = vec![0.0f64; filled * p];
            let mut counts = vec![0usize; filled];
            for _iter in 0..6 {
                sums.fill(0.0);
                counts.fill(0);
                for i in 0..n_pool {
                    let v = &pool[i * p..(i + 1) * p];
                    let mut best_k = 0usize;
                    let mut best_dot = -1.0f64;
                    let mut best_sign = 1.0f64;
                    for k in 0..filled {
                        let dk = &dirs[k * p..(k + 1) * p];
                        let mut dot = 0.0f64;
                        for j in 0..p {
                            dot = fmadd(v[j], dk[j], dot);
                        }
                        let ad = dot.abs();
                        if ad > best_dot {
                            best_dot = ad;
                            best_k = k;
                            best_sign = if dot >= 0.0 { 1.0 } else { -1.0 };
                        }
                    }
                    if best_k >= n_axes {
                        counts[best_k] += 1;
                        let dst = &mut sums[best_k * p..(best_k + 1) * p];
                        for j in 0..p {
                            dst[j] = fmadd(best_sign, v[j], dst[j]);
                        }
                    }
                }
                for k in n_axes..filled {
                    if counts[k] == 0 {
                        continue;
                    }
                    let src = &sums[k * p..(k + 1) * p];
                    let mut n2 = 0.0f64;
                    for &sv in src {
                        n2 = fmadd(sv, sv, n2);
                    }
                    if n2 > 1e-24 {
                        let inv = 1.0 / n2.sqrt();
                        let dst = &mut dirs[k * p..(k + 1) * p];
                        for j in 0..p {
                            dst[j] = src[j] * inv;
                        }
                    }
                }
            }
        }
    }

    // Deterministically pad any remaining directions (e.g. pure box domains) with unit vectors.
    let mut rng = 0x1234_5678_9ABC_DEF1u64;
    while filled < k_eff {
        let mut n2 = 0.0f64;
        for j in 0..p {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            let u = (((rng.wrapping_mul(0x2545_F491_4F6C_DD1Du64)) >> 11) as f64)
                * (1.0 / 9_007_199_254_740_992.0)
                - 0.5;
            tmp[j] = u;
            n2 = fmadd(u, u, n2);
        }
        let inv = 1.0 / n2.max(1e-18).sqrt();
        for j in 0..p {
            dirs[filled * p + j] = tmp[j] * inv;
        }
        filled += 1;
    }

    (k_eff, dirs)
}

/// Exact weak-duality-certified `k-DOP` interval bounds `[lo, hi]` in centered `q_hat` space.
#[derive(Clone, Debug)]
pub struct KdopBounds {
    pub p: usize,
    pub k: usize,
    pub n_regions: usize,
    /// Unit directions `[k * p]` in `q_hat` coordinates.
    pub directions: Vec<f64>,
    /// Certified lower bounds `[n_regions * k]`: `min_{q in R_r} d_m^T q_hat`.
    pub lo: Vec<f64>,
    /// Certified upper bounds `[n_regions * k]`: `max_{q in R_r} d_m^T q_hat`.
    pub hi: Vec<f64>,
    /// Upper bound on `||q_hat||_1` across all region AABBs (used for sound `f64` dot error margins).
    pub max_q_l1: f64,
}

impl KdopBounds {
    /// Compute parallel weak-duality-certified `k-DOP` bounds for every critical region.
    ///
    /// Directions `0..min(p, k)` reuse `aabb` directly with zero extra LP calls.
    pub fn build(
        centered: &CenteredHalfspaces,
        aabb: &RegionAabbBounds,
        k_want: usize,
        selector: KdopDirectionSelector,
        tol_pad: f64,
        threads: usize,
    ) -> Self {
        let p = centered.p;
        let nr = centered.n_regions;
        let (k, directions) = select_kdop_directions(centered, k_want, selector);
        let mut lo = vec![0.0f64; nr * k];
        let mut hi = vec![0.0f64; nr * k];
        if nr == 0 {
            return Self {
                p,
                k,
                n_regions: 0,
                directions,
                lo,
                hi,
                max_q_l1: 1.0,
            };
        }

        let mut max_q_l1 = 1.0f64;
        for r in 0..nr {
            let mut l1 = 0.0f64;
            for j in 0..p {
                let al = aabb.lo[r * p + j];
                let ah = aabb.hi[r * p + j];
                if al.is_finite() && ah.is_finite() {
                    l1 += al.abs().max(ah.abs());
                }
            }
            if l1.is_finite() && l1 > max_q_l1 {
                max_q_l1 = l1;
            }
        }

        let n_axes = p.min(k);
        let tol_eff = tol_pad.max(1e-9);
        let dirs_ref = &directions;

        let compute_one = |r: usize,
                           dst_lo: &mut [f64],
                           dst_hi: &mut [f64],
                           sc: &mut SupportLpScratch,
                           neg_dir: &mut [f64]| {
            let aabb_lo = &aabb.lo[r * p..(r + 1) * p];
            let aabb_hi = &aabb.hi[r * p..(r + 1) * p];
            dst_lo[..n_axes].copy_from_slice(&aabb_lo[..n_axes]);
            dst_hi[..n_axes].copy_from_slice(&aabb_hi[..n_axes]);
            if k <= n_axes {
                return;
            }

            let (a_r, b_r) = centered.region_norm_halfspaces(r);
            let h0 = centered.hs_offsets[r] as usize;
            let h1 = centered.hs_offsets[r + 1] as usize;
            let valid_rows = !b_r.is_empty()
                && centered.inv_row_norm_box[h0..h1]
                    .iter()
                    .all(|&v| v > 0.0 && v.is_finite())
                && a_r.iter().all(|v| v.is_finite())
                && b_r.iter().all(|v| v.is_finite());

            let mut preloaded = false;
            if valid_rows && p <= STACK_LP_MAX_D {
                let m_lp = b_r.len() + 2 * p;
                sc.lp_a.clear();
                sc.lp_b.clear();
                sc.lp_a.reserve(m_lp * p);
                sc.lp_b.reserve(m_lp);
                sc.lp_a.extend_from_slice(a_r);
                for &bv in b_r {
                    sc.lp_b.push(bv + tol_eff);
                }
                for j in 0..p {
                    let off1 = sc.lp_a.len();
                    sc.lp_a.resize(off1 + p, 0.0);
                    sc.lp_a[off1 + j] = 1.0;
                    sc.lp_b.push(aabb_hi[j]);
                    let off2 = sc.lp_a.len();
                    sc.lp_a.resize(off2 + p, 0.0);
                    sc.lp_a[off2 + j] = -1.0;
                    sc.lp_b.push(-aabb_lo[j]);
                }
                if m_lp <= STACK_LP32_MAX_M {
                    sc.sim32.load_dir_problem(&sc.lp_a, &sc.lp_b, m_lp, p);
                }
                preloaded = true;
            }

            for d in n_axes..k {
                let dir = &dirs_ref[d * p..(d + 1) * p];
                let mut box_lo = 0.0f64;
                let mut box_hi = 0.0f64;
                for j in 0..p {
                    let dj = dir[j];
                    if dj >= 0.0 {
                        box_lo = fmadd(dj, aabb_lo[j], box_lo);
                        box_hi = fmadd(dj, aabb_hi[j], box_hi);
                    } else {
                        box_lo = fmadd(dj, aabb_hi[j], box_lo);
                        box_hi = fmadd(dj, aabb_lo[j], box_hi);
                    }
                }
                if valid_rows {
                    let ub = lp_certified_max_support(
                        sc, p, a_r, b_r, aabb_lo, aabb_hi, dir, tol_eff, None, preloaded, None,
                    );
                    for j in 0..p {
                        neg_dir[j] = -dir[j];
                    }
                    let ub_neg = lp_certified_max_support(
                        sc, p, a_r, b_r, aabb_lo, aabb_hi, neg_dir, tol_eff, None, preloaded, None,
                    );
                    let lb = -ub_neg;
                    let pad = 16.0 * f64::EPSILON * (1.0 + box_lo.abs().max(box_hi.abs())) + 1e-12;
                    let lo_v = lb.max(box_lo).min(box_hi) - pad;
                    let hi_v = ub.min(box_hi).max(lo_v) + pad;
                    dst_lo[d] = lo_v;
                    dst_hi[d] = hi_v;
                } else {
                    let pad = 16.0 * f64::EPSILON * (1.0 + box_lo.abs().max(box_hi.abs())) + 1e-12;
                    dst_lo[d] = box_lo - pad;
                    dst_hi[d] = box_hi + pad;
                }
            }
        };

        let (n_threads, chunk_r) = resolve_parallel_batch_plan(nr, threads);
        if n_threads <= 1 || nr < 256 || k <= n_axes {
            let mut sc = SupportLpScratch::new(p);
            let mut neg_dir = vec![0.0f64; p];
            for r in 0..nr {
                compute_one(
                    r,
                    &mut lo[r * k..(r + 1) * k],
                    &mut hi[r * k..(r + 1) * k],
                    &mut sc,
                    &mut neg_dir,
                );
            }
        } else {
            let mut chunks = Vec::with_capacity(n_threads);
            let mut rem_lo = lo.as_mut_slice();
            let mut rem_hi = hi.as_mut_slice();
            let mut r_off = 0usize;
            while !rem_lo.is_empty() {
                let take = chunk_r.min(rem_lo.len() / k);
                let (lh, lt) = rem_lo.split_at_mut(take * k);
                let (hh, ht) = rem_hi.split_at_mut(take * k);
                chunks.push((r_off, lh, hh));
                r_off += take;
                rem_lo = lt;
                rem_hi = ht;
            }
            run_scoped_batch(chunks, |(base, dst_lo, dst_hi)| {
                let mut sc = SupportLpScratch::new(p);
                let mut neg_dir = vec![0.0f64; p];
                let count = dst_lo.len() / k;
                for local in 0..count {
                    compute_one(
                        base + local,
                        &mut dst_lo[local * k..(local + 1) * k],
                        &mut dst_hi[local * k..(local + 1) * k],
                        &mut sc,
                        &mut neg_dir,
                    );
                }
            });
        }

        Self {
            p,
            k,
            n_regions: nr,
            directions,
            lo,
            hi,
            max_q_l1,
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Zero-Duplication 8-Way SAH k-DOP BVH
// ---------------------------------------------------------------------------

/// `1.00x` zero-duplication 8-way SAH `k-DOP` BVH with quantized `i16` or parent-relative `u8_cw`
/// nodes and penetration-ordered LIFO traversal.
///
/// All arrays are read-only public views directly consumable by `empqp-cuda` and `empqp-codegen-c`.
#[derive(Clone, Debug)]
pub struct KdopBvh {
    pub p: usize,
    pub k: usize,
    pub kp: usize,
    pub leaf_k: usize,
    pub leaf_kp: usize,
    pub leaf_size: usize,
    pub qmode: BvhQuant,
    pub leaf_filter: BvhLeafFilter,
    pub order_penetration: bool,
    pub order_mode: u8,
    pub root: u32,
    pub n_nodes: usize,
    pub max_depth: usize,
    /// Unit directions `[k * p]` in `q_hat` space.
    pub directions: Vec<f64>,
    /// Global `k-DOP` interval extents & `i16` quantization affine scales (`[k]`).
    pub global_lo: Vec<f64>,
    pub global_hi: Vec<f64>,
    pub q_scale: Vec<f64>,
    pub q_off: Vec<f64>,
    /// Transposed `f64` root projection matrix (`[p * kp]`) and padded global `i16` scale (`[kp]`).
    pub d_t_f64: Vec<f64>,
    pub global_lo_pad: Vec<f64>,
    pub q_scale_pad: Vec<f64>,
    /// Single contiguous packed internal-node buffer (`n_nodes * node_stride_bytes`, 64B aligned).
    ///
    /// Layout per node `u`:
    /// - `I16`: `[children: [u32; 8] (32B), i16_bounds (32 * kp B)]`, stride `32 + 32 * kp`.
    /// - `U8Cw`: `[children: [u32; 8] (32B), plo: [f32; kp], pinv: [f32; kp], u8_bounds (16 * kp B)]`,
    ///   stride `32 + 24 * kp`.
    pub node_buf: HugeVec<u8>,
    pub node_stride_bytes: usize,
    /// Per-leaf metadata (populated when `leaf_filter == U8Local`).
    pub leaf_meta: HugeVec<LeafMeta>,
    /// Per-leaf `(plo[leaf_kp], pinv[leaf_kp])` (populated when `leaf_filter == U8Local`).
    pub leaf_plo_pinv: HugeVec<f32>,
    /// Per-item global `i16` leaf filter (`[nr * 2 * leaf_kp]`).
    pub leaf_i16_bounds: HugeVec<i16>,
    /// Per-item leaf-local `u8` leaf filter (`[nr * 2 * leaf_kp]`).
    pub leaf_u8_bounds: HugeVec<u8>,
    /// Leaf item index -> original region index (`[nr]`, strict `1.00x` permutation).
    pub leaf_orig_reg: HugeVec<u32>,
    /// Number of local tight slab directions stored per installed internal node (`0..=2`; `0` => disabled).
    pub local_slab_dirs: usize,
    /// Byte stride of one packed local tight slab (`((p + 1) & !1) * 4 + 72`; `96 B` for `p = 6`).
    pub local_slab_stride_bytes: usize,
    /// Internal node index -> packed slab slot (`u32::MAX` if uninstalled; empty when disabled).
    pub local_slab_node_idx: HugeVec<u32>,
    /// Contiguous packed local tight slabs (`n_installed * local_slab_dirs * local_slab_stride_bytes`;
    /// empty when disabled).
    ///
    /// Layout per slab (`8`-byte aligned):
    /// `[v_f32: [f32; p_pad2], base: f64, c_lo_rel: [f32; 8], c_hi_rel: [f32; 8]]`.
    pub local_slabs: HugeVec<u8>,
}

#[derive(Clone)]
struct BinNode {
    left: i32,
    right: i32,
    start: u32,
    count: u32,
    lo: [f32; MAX_KDOP_K],
    hi: [f32; MAX_KDOP_K],
    cost: f32,
}

impl Default for BinNode {
    fn default() -> Self {
        Self {
            left: -1,
            right: -1,
            start: 0,
            count: 0,
            lo: [f32::MAX; MAX_KDOP_K],
            hi: [-f32::MAX; MAX_KDOP_K],
            cost: 0.0,
        }
    }
}

struct MNodeTemp {
    child_handles: [u32; BVH_FANOUT],
    n_children: usize,
    perm_start: u32,
    perm_count: u32,
    child_start: [u32; BVH_FANOUT],
    child_count: [u32; BVH_FANOUT],
    p_lo: [f64; MAX_KDOP_K],
    p_hi: [f64; MAX_KDOP_K],
    c_lo: [[f64; MAX_KDOP_K]; BVH_FANOUT],
    c_hi: [[f64; MAX_KDOP_K]; BVH_FANOUT],
}

impl Default for MNodeTemp {
    fn default() -> Self {
        Self {
            child_handles: [EMPTY_CHILD; BVH_FANOUT],
            n_children: 0,
            perm_start: 0,
            perm_count: 0,
            child_start: [0; BVH_FANOUT],
            child_count: [0; BVH_FANOUT],
            p_lo: [0.0; MAX_KDOP_K],
            p_hi: [0.0; MAX_KDOP_K],
            c_lo: [[0.0; MAX_KDOP_K]; BVH_FANOUT],
            c_hi: [[0.0; MAX_KDOP_K]; BVH_FANOUT],
        }
    }
}

#[inline]
fn eval_kdop_rel_vol(lo: &[f32], hi: &[f32], p_w: &[f32], k: usize, p: usize) -> f32 {
    let mut lsum = 0.0f64;
    for d in 0..k {
        let r = ((hi[d] - lo[d]).max(1e-7f32) as f64) / (p_w[d] as f64);
        lsum += r.max(1e-9).ln();
    }
    (lsum * (p as f64 / k as f64)).exp() as f32
}

#[inline]
fn compute_box_f32(
    perm: &[u32],
    r_lo: &[f32],
    r_hi: &[f32],
    k: usize,
    out_lo: &mut [f32; MAX_KDOP_K],
    out_hi: &mut [f32; MAX_KDOP_K],
) {
    for d in 0..k {
        out_lo[d] = f32::MAX;
        out_hi[d] = -f32::MAX;
    }
    for &r in perm {
        let base = (r as usize) * k;
        let rl = &r_lo[base..base + k];
        let rh = &r_hi[base..base + k];
        for d in 0..k {
            if rl[d] < out_lo[d] {
                out_lo[d] = rl[d];
            }
            if rh[d] > out_hi[d] {
                out_hi[d] = rh[d];
            }
        }
    }
}

#[inline]
fn compute_box_f64(
    perm: &[u32],
    kb: &KdopBounds,
    out_lo: &mut [f64; MAX_KDOP_K],
    out_hi: &mut [f64; MAX_KDOP_K],
) {
    let k = kb.k;
    for d in 0..k {
        out_lo[d] = f64::INFINITY;
        out_hi[d] = f64::NEG_INFINITY;
    }
    for &r in perm {
        let base = (r as usize) * k;
        let rl = &kb.lo[base..base + k];
        let rh = &kb.hi[base..base + k];
        for d in 0..k {
            if rl[d] < out_lo[d] {
                out_lo[d] = rl[d];
            }
            if rh[d] > out_hi[d] {
                out_hi[d] = rh[d];
            }
        }
    }
}

fn partition_sah_cell(
    perm: &mut [u32],
    r_lo: &[f32],
    r_hi: &[f32],
    r_mid: &[f32],
    k: usize,
    p: usize,
    n_lo: &[f32; MAX_KDOP_K],
    n_hi: &[f32; MAX_KDOP_K],
) -> usize {
    const NBINS: usize = 16;
    let cnt = perm.len();
    let mut p_w = [1e-7f32; MAX_KDOP_K];
    let mut c_lo = [f32::MAX; MAX_KDOP_K];
    let mut c_hi = [-f32::MAX; MAX_KDOP_K];
    for d in 0..k {
        p_w[d] = (n_hi[d] - n_lo[d]).max(1e-7f32);
    }
    for &r in perm.iter() {
        let rm = &r_mid[(r as usize) * k..(r as usize) * k + k];
        for d in 0..k {
            if rm[d] < c_lo[d] {
                c_lo[d] = rm[d];
            }
            if rm[d] > c_hi[d] {
                c_hi[d] = rm[d];
            }
        }
    }

    let stride_s = if cnt > 16_384 { cnt / 16_384 } else { 1 };
    let mut best_dir: i32 = -1;
    let mut best_bin: i32 = -1;
    let mut best_cost = f32::MAX;

    let mut bin_cnt = [0u32; NBINS];
    let mut bin_lo = [[f32::MAX; MAX_KDOP_K]; NBINS];
    let mut bin_hi = [[-f32::MAX; MAX_KDOP_K]; NBINS];
    let mut pref_cnt = [0u32; NBINS];
    let mut pref_lo = [[f32::MAX; MAX_KDOP_K]; NBINS];
    let mut pref_hi = [[-f32::MAX; MAX_KDOP_K]; NBINS];

    for axis in 0..k {
        let span = c_hi[axis] - c_lo[axis];
        if span < 1e-7f32 {
            continue;
        }
        bin_cnt.fill(0);
        for b in 0..NBINS {
            for d in 0..k {
                bin_lo[b][d] = f32::MAX;
                bin_hi[b][d] = -f32::MAX;
            }
        }
        let scale = (NBINS as f32) / span;
        let mut idx = 0usize;
        while idx < cnt {
            let r = perm[idx] as usize;
            let b = (((r_mid[r * k + axis] - c_lo[axis]) * scale) as i32)
                .clamp(0, (NBINS - 1) as i32) as usize;
            bin_cnt[b] += 1;
            let rl = &r_lo[r * k..r * k + k];
            let rh = &r_hi[r * k..r * k + k];
            for d in 0..k {
                if rl[d] < bin_lo[b][d] {
                    bin_lo[b][d] = rl[d];
                }
                if rh[d] > bin_hi[b][d] {
                    bin_hi[b][d] = rh[d];
                }
            }
            idx += stride_s;
        }

        let mut cur_lo = [f32::MAX; MAX_KDOP_K];
        let mut cur_hi = [-f32::MAX; MAX_KDOP_K];
        let mut cur_cnt = 0u32;
        for b in 0..(NBINS - 1) {
            if bin_cnt[b] > 0 {
                cur_cnt += bin_cnt[b];
                for d in 0..k {
                    if bin_lo[b][d] < cur_lo[d] {
                        cur_lo[d] = bin_lo[b][d];
                    }
                    if bin_hi[b][d] > cur_hi[d] {
                        cur_hi[d] = bin_hi[b][d];
                    }
                }
            }
            pref_cnt[b] = cur_cnt;
            pref_lo[b][..k].copy_from_slice(&cur_lo[..k]);
            pref_hi[b][..k].copy_from_slice(&cur_hi[..k]);
        }

        cur_lo[..k].fill(f32::MAX);
        cur_hi[..k].fill(-f32::MAX);
        cur_cnt = 0;
        let mut ax_best_c = f32::MAX;
        let mut ax_best_b = -1i32;
        for b in (1..NBINS).rev() {
            if bin_cnt[b] > 0 {
                cur_cnt += bin_cnt[b];
                for d in 0..k {
                    if bin_lo[b][d] < cur_lo[d] {
                        cur_lo[d] = bin_lo[b][d];
                    }
                    if bin_hi[b][d] > cur_hi[d] {
                        cur_hi[d] = bin_hi[b][d];
                    }
                }
            }
            let lcnt = pref_cnt[b - 1];
            if lcnt == 0 || cur_cnt == 0 {
                continue;
            }
            let lcost =
                eval_kdop_rel_vol(&pref_lo[b - 1], &pref_hi[b - 1], &p_w, k, p) * (lcnt as f32);
            let rcost = eval_kdop_rel_vol(&cur_lo, &cur_hi, &p_w, k, p) * (cur_cnt as f32);
            let tot = lcost + rcost;
            if tot < ax_best_c {
                ax_best_c = tot;
                ax_best_b = b as i32;
            }
        }
        if ax_best_c < best_cost {
            best_cost = ax_best_c;
            best_dir = axis as i32;
            best_bin = ax_best_b;
        }
    }

    let mut mid = cnt / 2;
    if best_dir >= 0 {
        let bd = best_dir as usize;
        let split_val = c_lo[bd] + ((best_bin as f32) / (NBINS as f32)) * (c_hi[bd] - c_lo[bd]);
        let mut i = 0usize;
        let mut j = cnt;
        while i < j {
            let r = perm[i] as usize;
            if r_mid[r * k + bd] < split_val {
                i += 1;
            } else {
                j -= 1;
                perm.swap(i, j);
            }
        }
        mid = i;
    }

    if mid == 0 || mid == cnt {
        let mut wd = 0usize;
        for d in 1..k {
            if p_w[d] > p_w[wd] {
                wd = d;
            }
        }
        mid = cnt / 2;
        perm.select_nth_unstable_by(mid, |&a, &b| {
            r_mid[(a as usize) * k + wd].total_cmp(&r_mid[(b as usize) * k + wd])
        });
    }
    mid
}

#[allow(clippy::too_many_arguments)]
fn build_bin_sub(
    bnodes: &mut Vec<BinNode>,
    perm: &mut [u32],
    global_start: u32,
    r_lo: &[f32],
    r_hi: &[f32],
    r_mid: &[f32],
    k: usize,
    p: usize,
    leaf_size: usize,
) -> i32 {
    let id = bnodes.len() as i32;
    let cnt = perm.len();
    let mut nd = BinNode {
        left: -1,
        right: -1,
        start: global_start,
        count: cnt as u32,
        lo: [f32::MAX; MAX_KDOP_K],
        hi: [-f32::MAX; MAX_KDOP_K],
        cost: 0.0,
    };
    compute_box_f32(perm, r_lo, r_hi, k, &mut nd.lo, &mut nd.hi);
    let mut lsum = 0.0f64;
    for d in 0..k {
        lsum += ((nd.hi[d] - nd.lo[d]).max(1e-7f32) as f64).ln();
    }
    nd.cost = (lsum * (p as f64 / k as f64)).exp() as f32 * (cnt as f32);
    let n_lo = nd.lo;
    let n_hi = nd.hi;
    bnodes.push(nd);

    if cnt <= leaf_size {
        return id;
    }
    let mid = partition_sah_cell(perm, r_lo, r_hi, r_mid, k, p, &n_lo, &n_hi);
    let (left_slice, right_slice) = perm.split_at_mut(mid);
    let lid = build_bin_sub(
        bnodes,
        left_slice,
        global_start,
        r_lo,
        r_hi,
        r_mid,
        k,
        p,
        leaf_size,
    );
    let rid = build_bin_sub(
        bnodes,
        right_slice,
        global_start + mid as u32,
        r_lo,
        r_hi,
        r_mid,
        k,
        p,
        leaf_size,
    );
    bnodes[id as usize].left = lid;
    bnodes[id as usize].right = rid;
    id
}

#[inline]
fn read_f32_ne(bytes: &[u8], off: usize) -> f32 {
    f32::from_ne_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

#[inline]
fn read_f64_ne(bytes: &[u8], off: usize) -> f64 {
    f64::from_ne_bytes([
        bytes[off],
        bytes[off + 1],
        bytes[off + 2],
        bytes[off + 3],
        bytes[off + 4],
        bytes[off + 5],
        bytes[off + 6],
        bytes[off + 7],
    ])
}

#[inline]
fn write_f32_ne(bytes: &mut [u8], off: usize, v: f32) {
    bytes[off..off + 4].copy_from_slice(&v.to_ne_bytes());
}

#[inline]
fn write_f64_ne(bytes: &mut [u8], off: usize, v: f64) {
    bytes[off..off + 8].copy_from_slice(&v.to_ne_bytes());
}

/// Normalize `raw[..p]` in `f64`, orient deterministically, quantize to `f32`, re-normalize in
/// `f64`, and re-quantize to finite non-zero `f32` (`0 ULP` parity between LP cert and runtime).
fn canonicalize_local_dir(raw: &[f64], p: usize) -> Option<[f32; LOCAL_SLAB_MAX_P]> {
    let mut n2 = 0.0f64;
    for j in 0..p {
        let x = raw[j];
        if !x.is_finite() {
            return None;
        }
        n2 = fmadd(x, x, n2);
    }
    if !(n2 > 1e-24 && n2.is_finite()) {
        return None;
    }
    let inv = 1.0 / n2.sqrt();
    let mut sign = 1.0f64;
    for j in 0..p {
        let vj = raw[j] * inv;
        if vj.abs() > 1e-6 {
            if vj < 0.0 {
                sign = -1.0;
            }
            break;
        }
    }
    let mut v1 = [0.0f32; LOCAL_SLAB_MAX_P];
    let mut n2_q = 0.0f64;
    for j in 0..p {
        let f = (raw[j] * inv * sign) as f32;
        if !f.is_finite() {
            return None;
        }
        v1[j] = f;
        let fd = f as f64;
        n2_q = fmadd(fd, fd, n2_q);
    }
    if !(n2_q > 1e-24 && n2_q.is_finite()) {
        return None;
    }
    let inv_q = 1.0 / n2_q.sqrt();
    let mut out = [0.0f32; LOCAL_SLAB_MAX_P];
    let mut n2_final = 0.0f64;
    for j in 0..p {
        let f = ((v1[j] as f64) * inv_q) as f32;
        if !f.is_finite() {
            return None;
        }
        let f_norm = if f == 0.0 { 0.0f32 } else { f };
        out[j] = f_norm;
        let fd = f_norm as f64;
        n2_final = fmadd(fd, fd, n2_final);
    }
    if n2_final > 1e-12 && n2_final.is_finite() {
        Some(out)
    } else {
        None
    }
}

#[inline]
fn dir_abs_dot_f32(a: &[f32; LOCAL_SLAB_MAX_P], b: &[f32; LOCAL_SLAB_MAX_P], p: usize) -> f64 {
    let mut dot = 0.0f64;
    for j in 0..p {
        dot = fmadd(a[j] as f64, b[j] as f64, dot);
    }
    dot.abs()
}

fn push_unique_dir(
    pool: &mut Vec<[f32; LOCAL_SLAB_MAX_P]>,
    cand: [f32; LOCAL_SLAB_MAX_P],
    p: usize,
    cos_thresh: f64,
    max_len: usize,
) -> bool {
    if pool.len() >= max_len {
        return false;
    }
    for existing in pool.iter() {
        if dir_abs_dot_f32(existing, &cand, p) > cos_thresh {
            return false;
        }
    }
    pool.push(cand);
    true
}

/// Classical cyclic symmetric Jacobi eigensolver on a `p x p` symmetric matrix `a` (`p <= 32`).
/// On return, `a[q * p + q]` holds eigenvalue `q` and column `q` of `v` (`v[k * p + q]`) holds
/// the corresponding unit eigenvector.
fn jacobi_sym_eig(a: &mut [f64], v: &mut [f64], p: usize) {
    v[..p * p].fill(0.0);
    for i in 0..p {
        v[i * p + i] = 1.0;
    }
    if p <= 1 {
        return;
    }
    let mut max_diag = 0.0f64;
    for i in 0..p {
        let d = a[i * p + i].abs();
        if !d.is_finite() {
            return;
        }
        if d > max_diag {
            max_diag = d;
        }
    }
    for _sweep in 0..24 {
        let mut max_off = 0.0f64;
        for i in 0..p {
            for j in (i + 1)..p {
                let g = a[i * p + j].abs();
                if !g.is_finite() {
                    return;
                }
                if g > max_off {
                    max_off = g;
                }
            }
        }
        if max_off <= 1e-14 * (max_diag + 1e-30) {
            break;
        }
        for i in 0..p {
            for j in (i + 1)..p {
                let g = a[i * p + j];
                let scale = a[i * p + i].abs() + a[j * p + j].abs() + 1e-30;
                if g.abs() <= 1e-15 * scale {
                    continue;
                }
                let tau = (a[j * p + j] - a[i * p + i]) / (2.0 * g);
                if !tau.is_finite() {
                    continue;
                }
                let abs_tau = tau.abs();
                let t = if abs_tau > 1e150 {
                    0.5 / tau
                } else {
                    let root = (1.0 + tau * tau).sqrt();
                    if tau >= 0.0 {
                        1.0 / (tau + root)
                    } else {
                        -1.0 / (-tau + root)
                    }
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                if !(c.is_finite() && s.is_finite()) {
                    continue;
                }
                a[i * p + i] -= t * g;
                a[j * p + j] += t * g;
                a[i * p + j] = 0.0;
                a[j * p + i] = 0.0;
                for k in 0..p {
                    if k != i && k != j {
                        let aki = a[k * p + i];
                        let akj = a[k * p + j];
                        let nki = c * aki - s * akj;
                        let nkj = s * aki + c * akj;
                        a[k * p + i] = nki;
                        a[i * p + k] = nki;
                        a[k * p + j] = nkj;
                        a[j * p + k] = nkj;
                    }
                }
                for k in 0..p {
                    let vki = v[k * p + i];
                    let vkj = v[k * p + j];
                    v[k * p + i] = c * vki - s * vkj;
                    v[k * p + j] = s * vki + c * vkj;
                }
            }
        }
    }
}

struct LocalSlabSelectScratch {
    cov: Vec<f64>,
    eigvecs: Vec<f64>,
    facet_pool: Vec<[f32; LOCAL_SLAB_MAX_P]>,
    cand_dirs: Vec<[f32; LOCAL_SLAB_MAX_P]>,
    cand_scores: Vec<f64>,
    ray_entries: Vec<(usize, usize, usize)>,
    ray_slacks: Vec<f64>,
}

impl LocalSlabSelectScratch {
    fn new(p: usize) -> Self {
        Self {
            cov: vec![0.0; p * p],
            eigvecs: vec![0.0; p * p],
            facet_pool: Vec::with_capacity(24),
            cand_dirs: Vec::with_capacity(32),
            cand_scores: Vec::with_capacity(32),
            ray_entries: Vec::with_capacity(BVH_FANOUT * 4),
            ray_slacks: Vec::with_capacity(BVH_FANOUT * 4 * 16),
        }
    }
}

/// Select `0`, `1`, or `2` quantized unit directions for eligible internal node `mn` using
/// 0-LP expected survival ratio scoring (`PCA v_min` + local tight facets + child centroid diffs)
/// with ray-shot chord width correction and global `i16`/`u8` quantization-floor awareness.
#[allow(clippy::too_many_arguments)]
fn select_node_local_dirs(
    mn: &MNodeTemp,
    perm: &[u32],
    kb: &KdopBounds,
    centered: &CenteredHalfspaces,
    q_scale: &[f64],
    qmode: BvhQuant,
    use_kb_axes: bool,
    s_want: usize,
    gain_thresh: f64,
    sc: &mut LocalSlabSelectScratch,
) -> Option<([f32; LOCAL_SLAB_MAX_P], Option<[f32; LOCAL_SLAB_MAX_P]>)> {
    let p = kb.p;
    let k = kb.k;
    let nc = mn.n_children;
    let st = mn.perm_start as usize;
    let cnt = mn.perm_count as usize;
    if nc < 2 || cnt < 2 || st + cnt > perm.len() {
        return None;
    }

    sc.facet_pool.clear();
    sc.cand_dirs.clear();
    sc.cand_scores.clear();
    sc.ray_entries.clear();
    sc.ray_slacks.clear();

    // (a) Minimum-variance PCA normal(s) over Chebyshev centers in R_u.
    let mut mean = [0.0f64; LOCAL_SLAB_MAX_P];
    let n_pca = cnt.min(2048);
    let mut n_valid_pca = 0usize;
    for si in 0..n_pca {
        let idx = if n_pca == cnt { si } else { (si * cnt) / n_pca };
        let r = perm[st + idx] as usize;
        let cr = &centered.norm_cheb_centers[r * p..(r + 1) * p];
        if cr.iter().all(|v| v.is_finite()) {
            for j in 0..p {
                mean[j] += cr[j];
            }
            n_valid_pca += 1;
        }
    }
    if n_valid_pca >= 2 {
        let inv_n = 1.0 / (n_valid_pca as f64);
        for j in 0..p {
            mean[j] *= inv_n;
        }
        sc.cov.fill(0.0);
        let mut d_buf = [0.0f64; LOCAL_SLAB_MAX_P];
        for si in 0..n_pca {
            let idx = if n_pca == cnt { si } else { (si * cnt) / n_pca };
            let r = perm[st + idx] as usize;
            let cr = &centered.norm_cheb_centers[r * p..(r + 1) * p];
            if cr.iter().all(|v| v.is_finite()) {
                for j in 0..p {
                    d_buf[j] = cr[j] - mean[j];
                }
                for a in 0..p {
                    let da = d_buf[a];
                    for b in a..p {
                        sc.cov[a * p + b] = fmadd(da, d_buf[b], sc.cov[a * p + b]);
                    }
                }
            }
        }
        for a in 0..p {
            for b in a..p {
                let val = sc.cov[a * p + b] * inv_n;
                sc.cov[a * p + b] = val;
                sc.cov[b * p + a] = val;
            }
        }
        jacobi_sym_eig(&mut sc.cov, &mut sc.eigvecs, p);
        let mut eig_order = [0usize; LOCAL_SLAB_MAX_P];
        for q in 0..p {
            eig_order[q] = q;
        }
        eig_order[..p].sort_by(|&qa, &qb| {
            sc.cov[qa * p + qa]
                .total_cmp(&sc.cov[qb * p + qb])
                .then_with(|| qa.cmp(&qb))
        });
        let n_take_pca = if p >= 3 { 2 } else { 1 };
        let mut col = [0.0f64; LOCAL_SLAB_MAX_P];
        for &q in &eig_order[..n_take_pca] {
            for j in 0..p {
                col[j] = sc.eigvecs[j * p + q];
            }
            if let Some(dir) = canonicalize_local_dir(&col, p) {
                push_unique_dir(&mut sc.cand_dirs, dir, p, 0.97, 32);
            }
        }
    }

    // (b) Local tight facet normals: sample up to 32 regions uniformly, take 2 tightest facets
    //     per region (preferring non-collinear 2nd facet), deduplicate at |dot| > 0.97 (max 24).
    let n_fsamp = cnt.min(32);
    for si in 0..n_fsamp {
        let idx = if n_fsamp == cnt {
            si
        } else {
            (si * cnt) / n_fsamp
        };
        let r = perm[st + idx] as usize;
        let cr = &centered.norm_cheb_centers[r * p..(r + 1) * p];
        if !cr.iter().all(|v| v.is_finite()) {
            continue;
        }
        let (a_r, b_r) = centered.region_norm_halfspaces(r);
        let h0 = centered.hs_offsets[r] as usize;
        let nh = b_r.len();
        if nh == 0 {
            continue;
        }
        let mut best0_h = usize::MAX;
        let mut best0_sl = f64::INFINITY;
        for h in 0..nh {
            if !(centered.inv_row_norm_box[h0 + h] > 0.0 && b_r[h].is_finite()) {
                continue;
            }
            let row = &a_r[h * p..(h + 1) * p];
            let mut dot = 0.0f64;
            let mut fin = true;
            for j in 0..p {
                if !row[j].is_finite() {
                    fin = false;
                    break;
                }
                dot = fmadd(row[j], cr[j], dot);
            }
            if !fin {
                continue;
            }
            let sl = b_r[h] - dot;
            if sl.is_finite() && sl < best0_sl {
                best0_sl = sl;
                best0_h = h;
            }
        }
        if best0_h == usize::MAX {
            continue;
        }
        let row0 = &a_r[best0_h * p..(best0_h + 1) * p];
        if let Some(d0) = canonicalize_local_dir(row0, p) {
            push_unique_dir(&mut sc.facet_pool, d0, p, 0.97, 24);
        }
        let mut best1_h = usize::MAX;
        let mut best1_sl = f64::INFINITY;
        let mut best1_any_h = usize::MAX;
        let mut best1_any_sl = f64::INFINITY;
        for h in 0..nh {
            if h == best0_h || !(centered.inv_row_norm_box[h0 + h] > 0.0 && b_r[h].is_finite()) {
                continue;
            }
            let row = &a_r[h * p..(h + 1) * p];
            let mut dot = 0.0f64;
            let mut cos0 = 0.0f64;
            let mut fin = true;
            for j in 0..p {
                if !row[j].is_finite() {
                    fin = false;
                    break;
                }
                dot = fmadd(row[j], cr[j], dot);
                cos0 = fmadd(row[j], row0[j], cos0);
            }
            if !fin {
                continue;
            }
            let sl = b_r[h] - dot;
            if !sl.is_finite() {
                continue;
            }
            if sl < best1_any_sl {
                best1_any_sl = sl;
                best1_any_h = h;
            }
            if cos0.abs() <= 0.97 && sl < best1_sl {
                best1_sl = sl;
                best1_h = h;
            }
        }
        let pick1 = if best1_h != usize::MAX {
            best1_h
        } else {
            best1_any_h
        };
        if pick1 != usize::MAX {
            let row1 = &a_r[pick1 * p..(pick1 + 1) * p];
            if let Some(d1) = canonicalize_local_dir(row1, p) {
                push_unique_dir(&mut sc.facet_pool, d1, p, 0.97, 24);
            }
        }
    }
    for i in 0..sc.facet_pool.len() {
        let d = sc.facet_pool[i];
        push_unique_dir(&mut sc.cand_dirs, d, p, 0.97, 32);
    }

    // (c) Child centroid difference vectors: top 4 widest pairs across n_children <= 8.
    let mut child_mean = [[0.0f64; LOCAL_SLAB_MAX_P]; BVH_FANOUT];
    let mut child_valid = [false; BVH_FANOUT];
    for c in 0..nc {
        let cst = mn.child_start[c] as usize;
        let ccnt = mn.child_count[c] as usize;
        let ns = ccnt.min(512);
        let mut nv = 0usize;
        for si in 0..ns {
            let idx = if ns == ccnt { si } else { (si * ccnt) / ns };
            let r = perm[cst + idx] as usize;
            let cr = &centered.norm_cheb_centers[r * p..(r + 1) * p];
            if cr.iter().all(|v| v.is_finite()) {
                for j in 0..p {
                    child_mean[c][j] += cr[j];
                }
                nv += 1;
            }
        }
        if nv > 0 {
            let inv = 1.0 / (nv as f64);
            for j in 0..p {
                child_mean[c][j] *= inv;
            }
            child_valid[c] = true;
        }
    }
    let mut pairs = [(0.0f64, 0usize, 0usize); 28];
    let mut n_pairs = 0usize;
    for c1 in 0..nc {
        if !child_valid[c1] {
            continue;
        }
        for c2 in (c1 + 1)..nc {
            if !child_valid[c2] {
                continue;
            }
            let mut d2 = 0.0f64;
            for j in 0..p {
                let df = child_mean[c2][j] - child_mean[c1][j];
                d2 = fmadd(df, df, d2);
            }
            if d2 > 1e-24 && d2.is_finite() {
                pairs[n_pairs] = (d2, c1, c2);
                n_pairs += 1;
            }
        }
    }
    pairs[..n_pairs].sort_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    let mut diff_buf = [0.0f64; LOCAL_SLAB_MAX_P];
    for &(_, c1, c2) in &pairs[..n_pairs.min(4)] {
        for j in 0..p {
            diff_buf[j] = child_mean[c2][j] - child_mean[c1][j];
        }
        if let Some(d) = canonicalize_local_dir(&diff_buf, p) {
            push_unique_dir(&mut sc.cand_dirs, d, p, 0.97, 32);
        }
    }

    if sc.cand_dirs.is_empty() {
        return None;
    }

    // Precompute per-child ray-shoot slacks on up to 4 regions per child (exposes long needle
    // axes with 0 LPs so inscribed Chebyshev balls never underestimate longitudinal width).
    for c in 0..nc {
        let cst = mn.child_start[c] as usize;
        let ccnt = mn.child_count[c] as usize;
        let n_ray = ccnt.min(4);
        for ri in 0..n_ray {
            let idx = if n_ray == ccnt {
                ri
            } else {
                (ri * ccnt) / n_ray
            };
            let r = perm[cst + idx] as usize;
            let cr = &centered.norm_cheb_centers[r * p..(r + 1) * p];
            if !cr.iter().all(|v| v.is_finite()) {
                continue;
            }
            let (a_r, b_r) = centered.region_norm_halfspaces(r);
            let h0 = centered.hs_offsets[r] as usize;
            let nh = b_r.len();
            if nh == 0 {
                continue;
            }
            let sl_start = sc.ray_slacks.len();
            let mut ok = true;
            for h in 0..nh {
                if !(centered.inv_row_norm_box[h0 + h] > 0.0 && b_r[h].is_finite()) {
                    sc.ray_slacks.push(f64::NAN);
                    continue;
                }
                let row = &a_r[h * p..(h + 1) * p];
                let mut dot = 0.0f64;
                for j in 0..p {
                    dot = fmadd(row[j], cr[j], dot);
                }
                let sl = b_r[h] - dot;
                if !sl.is_finite() || sl < -1e-4 {
                    ok = false;
                    break;
                }
                sc.ray_slacks.push(sl.max(0.0));
            }
            if ok {
                sc.ray_entries.push((c, r, sl_start));
            } else {
                sc.ray_slacks.truncate(sl_start);
            }
        }
    }

    let mut q_floor = [0.0f64; MAX_KDOP_K];
    for m in 0..k {
        q_floor[m] = match qmode {
            BvhQuant::I16 => {
                if q_scale[m] > 0.0 && q_scale[m].is_finite() {
                    3.0 / q_scale[m]
                } else {
                    0.0
                }
            }
            BvhQuant::U8Cw => 3.0 * (mn.p_hi[m] - mn.p_lo[m]).max(0.0) / 252.0,
        };
    }

    // Score each candidate direction by expected child survival ratio J(v).
    sc.cand_scores.resize(sc.cand_dirs.len(), f64::INFINITY);
    let mut v = [0.0f64; LOCAL_SLAB_MAX_P];
    let mut v_dot_d = [0.0f64; MAX_KDOP_K];

    for (ci, vf) in sc.cand_dirs.iter().enumerate() {
        for j in 0..p {
            v[j] = vf[j] as f64;
        }
        let mut w_aabb_p = 0.0f64;
        if use_kb_axes {
            for j in 0..p {
                w_aabb_p = fmadd(v[j].abs(), (mn.p_hi[j] - mn.p_lo[j]).max(0.0), w_aabb_p);
            }
        } else {
            for j in 0..p {
                let span = (centered.dom_norm_hi[j] - centered.dom_norm_lo[j]).max(0.0);
                w_aabb_p = fmadd(v[j].abs(), span, w_aabb_p);
            }
        }
        let mut max_qf_proj = 0.0f64;
        for m in 0..k {
            let dm = &kb.directions[m * p..(m + 1) * p];
            let mut dp = 0.0f64;
            for j in 0..p {
                dp = fmadd(v[j], dm[j], dp);
            }
            v_dot_d[m] = dp;
            let qf = dp.abs() * q_floor[m];
            if qf > max_qf_proj {
                max_qf_proj = qf;
            }
        }
        let w_eff_parent = w_aabb_p.max(max_qf_proj);
        if !(w_eff_parent > 1e-15 && w_eff_parent.is_finite()) {
            continue;
        }

        // Estimate child intervals via Chebyshev balls + ray-shoot chords.
        let mut est_lo = [f64::INFINITY; BVH_FANOUT];
        let mut est_hi = [f64::NEG_INFINITY; BVH_FANOUT];
        for c in 0..nc {
            let cst = mn.child_start[c] as usize;
            let ccnt = mn.child_count[c] as usize;
            let nb = ccnt.min(256);
            for si in 0..nb {
                let idx = if nb == ccnt { si } else { (si * ccnt) / nb };
                let r = perm[cst + idx] as usize;
                let cr = &centered.norm_cheb_centers[r * p..(r + 1) * p];
                let mut dot = 0.0f64;
                let mut fin = true;
                for j in 0..p {
                    if !cr[j].is_finite() {
                        fin = false;
                        break;
                    }
                    dot = fmadd(v[j], cr[j], dot);
                }
                if !fin || !dot.is_finite() {
                    continue;
                }
                let rad_raw = centered.norm_cheb_radii[r];
                let rad = if rad_raw.is_finite() && rad_raw > 0.0 {
                    rad_raw
                } else {
                    0.0
                };
                if dot - rad < est_lo[c] {
                    est_lo[c] = dot - rad;
                }
                if dot + rad > est_hi[c] {
                    est_hi[c] = dot + rad;
                }
            }
        }
        for &(c, r, sl_start) in &sc.ray_entries {
            let cr = &centered.norm_cheb_centers[r * p..(r + 1) * p];
            let mut dot_c = 0.0f64;
            for j in 0..p {
                dot_c = fmadd(v[j], cr[j], dot_c);
            }
            if !dot_c.is_finite() {
                continue;
            }
            let mut t_lo = f64::NEG_INFINITY;
            let mut t_hi = f64::INFINITY;
            for j in 0..p {
                let (bl, bh) = if use_kb_axes {
                    (kb.lo[r * k + j], kb.hi[r * k + j])
                } else {
                    (centered.dom_norm_lo[j], centered.dom_norm_hi[j])
                };
                if !(bl.is_finite() && bh.is_finite() && bl <= bh) {
                    continue;
                }
                let vj = v[j];
                if vj > 1e-12 {
                    t_hi = t_hi.min(((bh - cr[j]) / vj).max(0.0));
                    t_lo = t_lo.max(((bl - cr[j]) / vj).min(0.0));
                } else if vj < -1e-12 {
                    t_hi = t_hi.min(((bl - cr[j]) / vj).max(0.0));
                    t_lo = t_lo.max(((bh - cr[j]) / vj).min(0.0));
                }
            }
            let (a_r, b_r) = centered.region_norm_halfspaces(r);
            for h in 0..b_r.len() {
                let sl = sc.ray_slacks[sl_start + h];
                if sl.is_nan() {
                    continue;
                }
                let row = &a_r[h * p..(h + 1) * p];
                let mut av = 0.0f64;
                for j in 0..p {
                    av = fmadd(row[j], v[j], av);
                }
                if av > 1e-12 {
                    t_hi = t_hi.min(sl / av);
                } else if av < -1e-12 {
                    t_lo = t_lo.max(sl / av);
                }
            }
            if t_lo.is_finite() && t_hi.is_finite() && t_lo <= t_hi {
                let r_lo = dot_c + t_lo;
                let r_hi = dot_c + t_hi;
                if r_lo < est_lo[c] {
                    est_lo[c] = r_lo;
                }
                if r_hi > est_hi[c] {
                    est_hi[c] = r_hi;
                }
            }
        }

        let mut sum_ratio = 0.0f64;
        for c in 0..nc {
            let w_c = if est_lo[c].is_finite() && est_hi[c].is_finite() && est_hi[c] >= est_lo[c] {
                est_hi[c] - est_lo[c]
            } else {
                w_eff_parent
            };
            let w_child_glob = if use_kb_axes {
                let mut best_g = w_eff_parent;
                for m in 0..k {
                    let dm = &kb.directions[m * p..(m + 1) * p];
                    let alpha = v_dot_d[m];
                    let cw_m = (mn.c_hi[c][m] - mn.c_lo[c][m]).max(q_floor[m]);
                    let mut s_cm = alpha.abs() * cw_m;
                    for j in 0..p {
                        let vp_j = (v[j] - alpha * dm[j]).abs();
                        if vp_j > 0.0 {
                            let cw_j = (mn.c_hi[c][j] - mn.c_lo[c][j]).max(q_floor[j]);
                            s_cm = fmadd(vp_j, cw_j, s_cm);
                        }
                    }
                    if s_cm < best_g {
                        best_g = s_cm;
                    }
                }
                best_g
            } else {
                w_eff_parent
            };
            let denom = w_eff_parent.min(w_child_glob);
            let ratio = if denom > 1e-15 && denom.is_finite() {
                (w_c / denom).clamp(0.0, 1.0)
            } else {
                1.0
            };
            sum_ratio += ratio;
        }
        sc.cand_scores[ci] = sum_ratio / (nc as f64);
    }

    let mut best0 = usize::MAX;
    let mut best0_j = f64::INFINITY;
    for (ci, &jv) in sc.cand_scores.iter().enumerate() {
        if jv < best0_j {
            best0_j = jv;
            best0 = ci;
        }
    }
    if best0 == usize::MAX || !(best0_j <= gain_thresh) {
        return None;
    }
    let v0 = sc.cand_dirs[best0];
    let v1 = if s_want >= 2 {
        let mut best1 = usize::MAX;
        let mut best1_j = f64::INFINITY;
        for (ci, &jv) in sc.cand_scores.iter().enumerate() {
            if ci == best0 || !(jv <= 0.80) {
                continue;
            }
            if dir_abs_dot_f32(&sc.cand_dirs[ci], &v0, p) < 0.85 && jv < best1_j {
                best1_j = jv;
                best1 = ci;
            }
        }
        if best1 != usize::MAX {
            Some(sc.cand_dirs[best1])
        } else {
            None
        }
    } else {
        None
    };
    Some((v0, v1))
}

struct ActiveLocalSlab {
    node_idx: u32,
    node_slot: u32,
    dir_idx: u8,
    v_f32: [f32; LOCAL_SLAB_MAX_P],
}

/// Build per-node local tight slabs (`S in {1, 2}`) with region-inverted parallel weak-duality LP
/// certification and exact outward-rounded `f64 -> f32` encoding.
#[allow(clippy::too_many_arguments)]
fn build_local_tight_slabs(
    mnodes: &[MNodeTemp],
    perm: &[u32],
    kb: &KdopBounds,
    centered: &CenteredHalfspaces,
    q_scale: &[f64],
    cfg: &KdopBvhConfig,
) -> (usize, HugeVec<u32>, HugeVec<u8>) {
    let p = kb.p;
    let k = kb.k;
    let nr = kb.n_regions;
    let n_nodes = mnodes.len();
    let s_want = cfg.local_slab_dirs.min(2);
    let gain_thresh = if cfg.local_slab_gain_thresh.is_finite() {
        cfg.local_slab_gain_thresh
    } else {
        0.75
    };
    if s_want == 0
        || cfg.local_slab_max_count == 0
        || !(2..=LOCAL_SLAB_MAX_P).contains(&p)
        || n_nodes == 0
        || nr == 0
        || centered.p != p
        || centered.n_regions != nr
        || centered.norm_cheb_centers.len() < nr * p
        || centered.norm_cheb_radii.len() < nr
    {
        return (0, HugeVec::new(), HugeVec::new());
    }

    // Verify whether kb.directions[0..p] are the exact standard coordinate axes e_0..e_{p-1}.
    let use_kb_axes = k >= p
        && (0..p).all(|i| {
            (0..p).all(|j| {
                let v = kb.directions[i * p + j];
                if i == j {
                    v == 1.0
                } else {
                    v == 0.0
                }
            })
        });

    // Step 1: Parallel deterministic per-node direction selection (0 LPs).
    let mut node_dirs: Vec<Option<([f32; LOCAL_SLAB_MAX_P], Option<[f32; LOCAL_SLAB_MAX_P]>)>> =
        vec![None; n_nodes];
    let max_cnt = cfg.local_slab_max_count;
    let (n_threads, chunk_n) = resolve_parallel_batch_plan(n_nodes, cfg.threads);
    if n_threads <= 1 || n_nodes < 256 {
        let mut sc = LocalSlabSelectScratch::new(p);
        for u in 0..n_nodes {
            let mn = &mnodes[u];
            if (mn.perm_count as usize) <= max_cnt && mn.n_children >= 2 {
                node_dirs[u] = select_node_local_dirs(
                    mn,
                    perm,
                    kb,
                    centered,
                    q_scale,
                    cfg.qmode,
                    use_kb_axes,
                    s_want,
                    gain_thresh,
                    &mut sc,
                );
            }
        }
    } else {
        let mut chunks = Vec::with_capacity(n_threads);
        let mut rem = node_dirs.as_mut_slice();
        let mut u0 = 0usize;
        while !rem.is_empty() {
            let take = chunk_n.min(rem.len());
            let (hd, tl) = rem.split_at_mut(take);
            chunks.push((u0, hd));
            u0 += take;
            rem = tl;
        }
        run_scoped_batch(chunks, |(base_u, dst)| {
            let mut sc = LocalSlabSelectScratch::new(p);
            for (local, slot) in dst.iter_mut().enumerate() {
                let mn = &mnodes[base_u + local];
                if (mn.perm_count as usize) <= max_cnt && mn.n_children >= 2 {
                    *slot = select_node_local_dirs(
                        mn,
                        perm,
                        kb,
                        centered,
                        q_scale,
                        cfg.qmode,
                        use_kb_axes,
                        s_want,
                        gain_thresh,
                        &mut sc,
                    );
                }
            }
        });
    }

    // Collect installed nodes and active slab descriptors deterministically.
    let mut node_idx_vec = vec![u32::MAX; n_nodes];
    let mut active_slabs: Vec<ActiveLocalSlab> = Vec::new();
    let mut n_installed = 0usize;
    for (u, dirs_opt) in node_dirs.into_iter().enumerate() {
        let Some((v0, v1_opt)) = dirs_opt else {
            continue;
        };
        let slot = n_installed as u32;
        node_idx_vec[u] = slot;
        n_installed += 1;
        active_slabs.push(ActiveLocalSlab {
            node_idx: u as u32,
            node_slot: slot,
            dir_idx: 0,
            v_f32: v0,
        });
        if s_want >= 2 {
            if let Some(v1) = v1_opt {
                active_slabs.push(ActiveLocalSlab {
                    node_idx: u as u32,
                    node_slot: slot,
                    dir_idx: 1,
                    v_f32: v1,
                });
            }
        }
    }
    if n_installed == 0 {
        return (0, HugeVec::new(), HugeVec::new());
    }

    // Step 2: Build compact CSR region-inverted task list: region r -> [(slab_id, child_c)].
    let mut reg_deg = vec![0usize; nr];
    for slab in &active_slabs {
        let mn = &mnodes[slab.node_idx as usize];
        for c in 0..mn.n_children {
            let cst = mn.child_start[c] as usize;
            let ccnt = mn.child_count[c] as usize;
            for &r_u32 in &perm[cst..cst + ccnt] {
                reg_deg[r_u32 as usize] += 1;
            }
        }
    }
    let mut reg_off = Vec::with_capacity(nr + 1);
    let mut total_tasks = 0usize;
    reg_off.push(0usize);
    for &deg in &reg_deg {
        total_tasks += deg;
        reg_off.push(total_tasks);
    }
    let mut cursor = reg_off[..nr].to_vec();
    let mut tasks = vec![0u64; total_tasks];
    for (slab_id, slab) in active_slabs.iter().enumerate() {
        let mn = &mnodes[slab.node_idx as usize];
        for c in 0..mn.n_children {
            let cst = mn.child_start[c] as usize;
            let ccnt = mn.child_count[c] as usize;
            let key = ((slab_id as u64) << 3) | (c as u64);
            for &r_u32 in &perm[cst..cst + ccnt] {
                let r = r_u32 as usize;
                tasks[cursor[r]] = key;
                cursor[r] += 1;
            }
        }
    }

    // Step 3: Parallel region-inverted weak-duality LP certification (1 sim32 load per region!).
    let tol_eff = cfg.tol_pad.max(1e-9);
    let mut task_lo = vec![f64::NEG_INFINITY; total_tasks];
    let mut task_hi = vec![f64::INFINITY; total_tasks];
    let mut task_box_abs = vec![f64::INFINITY; total_tasks];
    let active_slabs_ref = &active_slabs;
    let tasks_ref = &tasks;

    let certify_region = |r: usize,
                          r_tasks: &[u64],
                          dst_lo: &mut [f64],
                          dst_hi: &mut [f64],
                          dst_abs: &mut [f64],
                          sc: &mut SupportLpScratch,
                          pos_dir: &mut [f64],
                          neg_dir: &mut [f64],
                          aabb_lo: &mut [f64],
                          aabb_hi: &mut [f64]| {
        let mut box_ok = true;
        for j in 0..p {
            let (bl, bh) = if use_kb_axes {
                (kb.lo[r * k + j], kb.hi[r * k + j])
            } else {
                (
                    centered.dom_norm_lo[j] - tol_eff,
                    centered.dom_norm_hi[j] + tol_eff,
                )
            };
            if !(bl.is_finite() && bh.is_finite() && bl <= bh) {
                box_ok = false;
                break;
            }
            aabb_lo[j] = bl;
            aabb_hi[j] = bh;
        }
        if !box_ok {
            dst_lo.fill(f64::NEG_INFINITY);
            dst_hi.fill(f64::INFINITY);
            dst_abs.fill(f64::INFINITY);
            return;
        }

        let (a_r, b_r) = centered.region_norm_halfspaces(r);
        let h0 = centered.hs_offsets[r] as usize;
        let h1 = centered.hs_offsets[r + 1] as usize;
        let valid_rows = !b_r.is_empty()
            && centered.inv_row_norm_box[h0..h1]
                .iter()
                .all(|&v| v > 0.0 && v.is_finite())
            && a_r.iter().all(|v| v.is_finite())
            && b_r.iter().all(|v| v.is_finite());

        let mut preloaded = false;
        if valid_rows && p <= STACK_LP_MAX_D {
            let m_lp = b_r.len() + 2 * p;
            sc.lp_a.clear();
            sc.lp_b.clear();
            sc.lp_a.reserve(m_lp * p);
            sc.lp_b.reserve(m_lp);
            sc.lp_a.extend_from_slice(a_r);
            for &bv in b_r {
                sc.lp_b.push(bv + tol_eff);
            }
            for j in 0..p {
                let off1 = sc.lp_a.len();
                sc.lp_a.resize(off1 + p, 0.0);
                sc.lp_a[off1 + j] = 1.0;
                sc.lp_b.push(aabb_hi[j]);
                let off2 = sc.lp_a.len();
                sc.lp_a.resize(off2 + p, 0.0);
                sc.lp_a[off2 + j] = -1.0;
                sc.lp_b.push(-aabb_lo[j]);
            }
            if m_lp <= STACK_LP32_MAX_M {
                sc.sim32.load_dir_problem(&sc.lp_a, &sc.lp_b, m_lp, p);
            }
            preloaded = true;
        }

        for ti in 0..r_tasks.len() {
            let slab_id = (r_tasks[ti] >> 3) as usize;
            let vf = &active_slabs_ref[slab_id].v_f32;

            // Reuse exact bit-identical ancestor direction already certified on this region.
            let mut reused = false;
            let scan_lim = ti.min(64);
            for prev in 0..scan_lim {
                let prev_id = (r_tasks[prev] >> 3) as usize;
                let pvf = &active_slabs_ref[prev_id].v_f32;
                let mut same = true;
                for j in 0..p {
                    if vf[j].to_bits() != pvf[j].to_bits() {
                        same = false;
                        break;
                    }
                }
                if same {
                    dst_lo[ti] = dst_lo[prev];
                    dst_hi[ti] = dst_hi[prev];
                    dst_abs[ti] = dst_abs[prev];
                    reused = true;
                    break;
                }
            }
            if reused {
                continue;
            }

            let mut box_lo = 0.0f64;
            let mut box_hi = 0.0f64;
            let mut box_abs = 0.0f64;
            for j in 0..p {
                let vj = vf[j] as f64;
                pos_dir[j] = vj;
                neg_dir[j] = -vj;
                box_abs = fmadd(vj.abs(), aabb_lo[j].abs().max(aabb_hi[j].abs()), box_abs);
                if vj >= 0.0 {
                    box_lo = fmadd(vj, aabb_lo[j], box_lo);
                    box_hi = fmadd(vj, aabb_hi[j], box_hi);
                } else {
                    box_lo = fmadd(vj, aabb_hi[j], box_lo);
                    box_hi = fmadd(vj, aabb_lo[j], box_hi);
                }
            }
            let box_pad = ((2 * p + 16) as f64) * f64::EPSILON * (1.0 + box_abs);
            let box_lo_safe = box_lo - box_pad;
            let box_hi_safe = box_hi + box_pad;
            if !(box_abs.is_finite()
                && box_lo_safe.is_finite()
                && box_hi_safe.is_finite()
                && box_lo_safe <= box_hi_safe)
            {
                dst_lo[ti] = f64::NEG_INFINITY;
                dst_hi[ti] = f64::INFINITY;
                dst_abs[ti] = f64::INFINITY;
                continue;
            }
            dst_abs[ti] = box_abs;

            if valid_rows {
                let ub = lp_certified_max_support(
                    sc, p, a_r, b_r, aabb_lo, aabb_hi, pos_dir, tol_eff, None, preloaded, None,
                );
                let ub_neg = lp_certified_max_support(
                    sc, p, a_r, b_r, aabb_lo, aabb_hi, neg_dir, tol_eff, None, preloaded, None,
                );
                let lb = -ub_neg;
                let lo_v = if lb.is_finite() {
                    lb.max(box_lo_safe)
                } else {
                    box_lo_safe
                };
                let hi_v = if ub.is_finite() {
                    ub.min(box_hi_safe)
                } else {
                    box_hi_safe
                };
                if lo_v.is_finite() && hi_v.is_finite() && lo_v <= hi_v {
                    // Absorb any 1-2 ULP aabb_ub rounding from lp_certified_max_support.
                    dst_lo[ti] = lo_v - box_pad;
                    dst_hi[ti] = hi_v + box_pad;
                } else {
                    dst_lo[ti] = box_lo_safe;
                    dst_hi[ti] = box_hi_safe;
                }
            } else {
                dst_lo[ti] = box_lo_safe;
                dst_hi[ti] = box_hi_safe;
            }
        }
    };

    let (lp_threads, _) = resolve_parallel_batch_plan(nr, cfg.threads);
    if lp_threads <= 1 || nr < 256 || total_tasks < 512 {
        let mut sc = SupportLpScratch::new(p);
        let mut pos_dir = [0.0f64; LOCAL_SLAB_MAX_P];
        let mut neg_dir = [0.0f64; LOCAL_SLAB_MAX_P];
        let mut aabb_lo = [0.0f64; LOCAL_SLAB_MAX_P];
        let mut aabb_hi = [0.0f64; LOCAL_SLAB_MAX_P];
        for r in 0..nr {
            let t0 = reg_off[r];
            let t1 = reg_off[r + 1];
            if t0 == t1 {
                continue;
            }
            certify_region(
                r,
                &tasks_ref[t0..t1],
                &mut task_lo[t0..t1],
                &mut task_hi[t0..t1],
                &mut task_box_abs[t0..t1],
                &mut sc,
                &mut pos_dir[..p],
                &mut neg_dir[..p],
                &mut aabb_lo[..p],
                &mut aabb_hi[..p],
            );
        }
    } else {
        let target_t = total_tasks.div_ceil(lp_threads).max(1);
        let mut chunks = Vec::with_capacity(lp_threads + 1);
        let mut rem_lo = task_lo.as_mut_slice();
        let mut rem_hi = task_hi.as_mut_slice();
        let mut rem_abs = task_box_abs.as_mut_slice();
        let mut r0 = 0usize;
        while r0 < nr {
            let mut r1 = r0 + 1;
            let base_t = reg_off[r0];
            while r1 < nr && (reg_off[r1] - base_t) < target_t {
                r1 += 1;
            }
            let take_t = reg_off[r1] - base_t;
            let (lh, lt) = rem_lo.split_at_mut(take_t);
            let (hh, ht) = rem_hi.split_at_mut(take_t);
            let (ah, at) = rem_abs.split_at_mut(take_t);
            if take_t > 0 {
                chunks.push((r0, r1, base_t, lh, hh, ah));
            }
            rem_lo = lt;
            rem_hi = ht;
            rem_abs = at;
            r0 = r1;
        }
        let reg_off_ref = &reg_off;
        run_scoped_batch(
            chunks,
            |(r_start, r_end, base_t, dst_lo, dst_hi, dst_abs)| {
                let mut sc = SupportLpScratch::new(p);
                let mut pos_dir = [0.0f64; LOCAL_SLAB_MAX_P];
                let mut neg_dir = [0.0f64; LOCAL_SLAB_MAX_P];
                let mut aabb_lo = [0.0f64; LOCAL_SLAB_MAX_P];
                let mut aabb_hi = [0.0f64; LOCAL_SLAB_MAX_P];
                for r in r_start..r_end {
                    let t0 = reg_off_ref[r];
                    let t1 = reg_off_ref[r + 1];
                    if t0 == t1 {
                        continue;
                    }
                    let l0 = t0 - base_t;
                    let l1 = t1 - base_t;
                    certify_region(
                        r,
                        &tasks_ref[t0..t1],
                        &mut dst_lo[l0..l1],
                        &mut dst_hi[l0..l1],
                        &mut dst_abs[l0..l1],
                        &mut sc,
                        &mut pos_dir[..p],
                        &mut neg_dir[..p],
                        &mut aabb_lo[..p],
                        &mut aabb_hi[..p],
                    );
                }
            },
        );
    }

    // Step 4: Deterministic merge into per-(slab_id, child_c) raw [L_c_raw, U_c_raw] and max box_abs.
    let n_active = active_slabs.len();
    let mut slab_lo = vec![f64::INFINITY; n_active * BVH_FANOUT];
    let mut slab_hi = vec![f64::NEG_INFINITY; n_active * BVH_FANOUT];
    let mut slab_max_abs = vec![0.0f64; n_active * BVH_FANOUT];
    let mut slab_bad = vec![false; n_active * BVH_FANOUT];
    for ti in 0..total_tasks {
        let key = tasks[ti];
        let idx = ((key >> 3) as usize) * BVH_FANOUT + ((key & 7) as usize);
        let lv = task_lo[ti];
        let hv = task_hi[ti];
        let av = task_box_abs[ti];
        if !(lv.is_finite() && hv.is_finite() && lv <= hv && av.is_finite()) {
            slab_bad[idx] = true;
            slab_max_abs[idx] = f64::INFINITY;
        } else if !slab_bad[idx] {
            if lv < slab_lo[idx] {
                slab_lo[idx] = lv;
            }
            if hv > slab_hi[idx] {
                slab_hi[idx] = hv;
            }
            if av > slab_max_abs[idx] {
                slab_max_abs[idx] = av;
            }
        }
    }

    // Step 5: Exact outward-rounded encoding into contiguous packed HugeVec<u8>.
    let stride = local_slab_stride_bytes(p);
    let base_off = local_slab_base_offset(p);
    let lo_off = local_slab_lo_offset(p);
    let hi_off = local_slab_hi_offset(p);
    let mut local_slabs = HugeVec::zeroed(n_installed * s_want * stride);

    // Pre-initialize all slab slots as fail-open (`v = 0, base = 0.0, lo = -inf, hi = +inf`) so
    // any uninstalled 2nd direction (`S == 2` with only `v0`) is guaranteed never to prune.
    for slot in 0..n_installed {
        for s in 0..s_want {
            let off = (slot * s_want + s) * stride;
            let sb = &mut local_slabs[off..off + stride];
            write_f64_ne(sb, base_off, 0.0);
            for c in 0..BVH_FANOUT {
                write_f32_ne(sb, lo_off + c * 4, f32::NEG_INFINITY);
                write_f32_ne(sb, hi_off + c * 4, f32::INFINITY);
            }
        }
    }

    for (slab_id, slab) in active_slabs.iter().enumerate() {
        let mn = &mnodes[slab.node_idx as usize];
        let nc = mn.n_children;
        let off = ((slab.node_slot as usize) * s_want + (slab.dir_idx as usize)) * stride;
        let sb = &mut local_slabs[off..off + stride];

        // Compute finite parent midpoint `base = 0.5 * (min_c L_c_raw + max_c U_c_raw)`.
        let mut min_l = f64::INFINITY;
        let mut max_u = f64::NEG_INFINITY;
        let mut any_valid = false;
        for c in 0..nc {
            let idx = slab_id * BVH_FANOUT + c;
            if !slab_bad[idx]
                && slab_lo[idx].is_finite()
                && slab_hi[idx].is_finite()
                && slab_lo[idx] <= slab_hi[idx]
            {
                if slab_lo[idx] < min_l {
                    min_l = slab_lo[idx];
                }
                if slab_hi[idx] > max_u {
                    max_u = slab_hi[idx];
                }
                any_valid = true;
            }
        }
        let base = if any_valid {
            0.5 * min_l + 0.5 * max_u
        } else {
            f64::NAN
        };
        if !base.is_finite() {
            // Fail-open for all valid children; reject non-existent empty child slots.
            write_f64_ne(sb, base_off, 0.0);
            for c in 0..BVH_FANOUT {
                if c < nc {
                    write_f32_ne(sb, lo_off + c * 4, f32::NEG_INFINITY);
                    write_f32_ne(sb, hi_off + c * 4, f32::INFINITY);
                } else {
                    write_f32_ne(sb, lo_off + c * 4, f32::INFINITY);
                    write_f32_ne(sb, hi_off + c * 4, f32::NEG_INFINITY);
                }
            }
            continue;
        }

        let mut v_inf = 0.0f64;
        for j in 0..p {
            let vj = slab.v_f32[j];
            write_f32_ne(sb, j * 4, vj);
            let av = (vj as f64).abs();
            if av > v_inf {
                v_inf = av;
            }
        }
        // Padding lane (when p is odd) stays 0.0f32 from HugeVec::zeroed.
        write_f64_ne(sb, base_off, base);

        for c in 0..BVH_FANOUT {
            if c >= nc {
                write_f32_ne(sb, lo_off + c * 4, f32::INFINITY);
                write_f32_ne(sb, hi_off + c * 4, f32::NEG_INFINITY);
                continue;
            }
            let idx = slab_id * BVH_FANOUT + c;
            let l_raw = slab_lo[idx];
            let u_raw = slab_hi[idx];
            let max_abs_c = slab_max_abs[idx];
            if slab_bad[idx]
                || !max_abs_c.is_finite()
                || !(l_raw.is_finite() && u_raw.is_finite() && l_raw <= u_raw)
            {
                write_f32_ne(sb, lo_off + c * 4, f32::NEG_INFINITY);
                write_f32_ne(sb, hi_off + c * 4, f32::INFINITY);
                continue;
            }
            let q_bound = if kb.max_q_l1.is_finite() {
                max_abs_c.max(kb.max_q_l1.max(0.0) * v_inf)
            } else {
                max_abs_c
            };
            let eps_dot_c = ((2 * p + 4) as f64) * f64::EPSILON * (2.0 * q_bound + 2.0);
            let eps_c =
                eps_dot_c + 4.0 * f64::EPSILON * (1.0 + l_raw.abs() + u_raw.abs() + base.abs());
            if q_bound.is_finite() && eps_c.is_finite() {
                let l_f32 = f64_to_f32_down((l_raw - base) - eps_c);
                let u_f32 = f64_to_f32_up((u_raw - base) + eps_c);
                if !l_f32.is_nan() && !u_f32.is_nan() && l_f32 <= u_f32 {
                    write_f32_ne(sb, lo_off + c * 4, l_f32);
                    write_f32_ne(sb, hi_off + c * 4, u_f32);
                } else {
                    write_f32_ne(sb, lo_off + c * 4, f32::NEG_INFINITY);
                    write_f32_ne(sb, hi_off + c * 4, f32::INFINITY);
                }
            } else {
                write_f32_ne(sb, lo_off + c * 4, f32::NEG_INFINITY);
                write_f32_ne(sb, hi_off + c * 4, f32::INFINITY);
            }
        }
    }

    (s_want, HugeVec::from_vec(node_idx_vec), local_slabs)
}

impl KdopBvh {
    /// Build a `1.00x` zero-duplication 8-way SAH `k-DOP` BVH directly from precomputed [`KdopBounds`].
    pub fn build(kb: &KdopBounds, cfg: &KdopBvhConfig) -> Self {
        Self::build_with_centered(kb, None, cfg)
    }

    /// Build a `1.00x` zero-duplication 8-way SAH `k-DOP` BVH with optional per-node local tight
    /// slabs certified via weak-duality LPs against `centered`.
    ///
    /// When `centered` is `None` or `cfg.local_slab_dirs == 0 || cfg.local_slab_max_count == 0`,
    /// local slabs are skipped with strict `0 B` overhead.
    pub fn build_with_centered(
        kb: &KdopBounds,
        centered: Option<&CenteredHalfspaces>,
        cfg: &KdopBvhConfig,
    ) -> Self {
        let p = kb.p;
        let k = kb.k;
        let kp = pad_kdop_k(k);
        let leaf_k = if cfg.leaf_k > 0 && cfg.leaf_k < k {
            cfg.leaf_k
        } else {
            k
        };
        let leaf_kp = pad_kdop_k(leaf_k);
        let leaf_size = cfg.leaf_size.clamp(1, 64);
        let nr = kb.n_regions;

        let node_stride_bytes = match cfg.qmode {
            BvhQuant::I16 => 32 + BVH_FANOUT * 2 * kp * 2,
            BvhQuant::U8Cw => 32 + 2 * kp * 4 + BVH_FANOUT * 2 * kp,
        };
        let slab_stride_bytes = local_slab_stride_bytes(p);

        if nr == 0 {
            return Self {
                p,
                k,
                kp,
                leaf_k,
                leaf_kp,
                leaf_size,
                qmode: cfg.qmode,
                leaf_filter: cfg.leaf_filter,
                order_penetration: cfg.order_penetration,
                order_mode: cfg.order_mode,
                root: EMPTY_CHILD,
                n_nodes: 0,
                max_depth: 0,
                directions: kb.directions.clone(),
                global_lo: vec![0.0; k],
                global_hi: vec![0.0; k],
                q_scale: vec![1.0; k],
                q_off: vec![0.0; k],
                d_t_f64: vec![0.0; p * kp],
                global_lo_pad: vec![0.0; kp],
                q_scale_pad: vec![0.0; kp],
                node_buf: HugeVec::new(),
                node_stride_bytes,
                leaf_meta: HugeVec::new(),
                leaf_plo_pinv: HugeVec::new(),
                leaf_i16_bounds: HugeVec::new(),
                leaf_u8_bounds: HugeVec::new(),
                leaf_orig_reg: HugeVec::new(),
                local_slab_dirs: 0,
                local_slab_stride_bytes: slab_stride_bytes,
                local_slab_node_idx: HugeVec::new(),
                local_slabs: HugeVec::new(),
            };
        }

        // Conservative upper bound on f64 dot-product rounding error for d_m^T q_hat.
        let err_y64 = ((p as f64) + 2.0) * f64::EPSILON * (1.0 + kb.max_q_l1);

        // Global bounds and affine i16 quantization parameters in q_hat space.
        let mut global_lo = vec![0.0f64; k];
        let mut global_hi = vec![0.0f64; k];
        let mut q_scale = vec![0.0f64; k];
        let mut q_off = vec![0.0f64; k];
        let mut global_lo_pad = vec![0.0f64; kp];
        let mut q_scale_pad = vec![0.0f64; kp];
        for d in 0..k {
            let mut mn = f64::INFINITY;
            let mut mx = f64::NEG_INFINITY;
            for r in 0..nr {
                let lv = kb.lo[r * k + d];
                let hv = kb.hi[r * k + d];
                if lv < mn {
                    mn = lv;
                }
                if hv > mx {
                    mx = hv;
                }
            }
            if !(mn.is_finite() && mx.is_finite()) {
                mn = -2.0;
                mx = 2.0;
            }
            let span = (mx - mn).max(1e-6);
            let pad = (1e-3 * span)
                .max(4.0 * cfg.tol_pad)
                .max(16.0 * err_y64)
                .max(1e-4);
            global_lo[d] = mn - pad;
            global_hi[d] = mx + pad;
            q_scale[d] = 65_000.0 / (global_hi[d] - global_lo[d]);
            q_off[d] = -32_500.0 - global_lo[d] * q_scale[d];
            global_lo_pad[d] = global_lo[d];
            q_scale_pad[d] = q_scale[d];
        }

        let mut d_t_f64 = vec![0.0f64; p * kp];
        for d in 0..k {
            for u in 0..p {
                d_t_f64[u * kp + d] = kb.directions[d * p + u];
            }
        }

        // Convert region bounds to f32 for fast SAH binning.
        let mut r_lo = vec![0.0f32; nr * k];
        let mut r_hi = vec![0.0f32; nr * k];
        let mut r_mid = vec![0.0f32; nr * k];
        for r in 0..nr {
            let base = r * k;
            for d in 0..k {
                let lv = kb.lo[base + d] as f32;
                let hv = kb.hi[base + d] as f32;
                r_lo[base + d] = lv;
                r_hi[base + d] = hv;
                r_mid[base + d] = 0.5 * (lv + hv);
            }
        }

        let mut perm: Vec<u32> = (0..nr as u32).collect();
        let (n_threads, _) = resolve_parallel_batch_plan(nr, cfg.threads);

        // Phase 1: Binary SAH BVH (parallel top-5 split + parallel subtrees for large tables).
        let mut bnodes: Vec<BinNode> = Vec::with_capacity(nr / (leaf_size / 2).max(1) + 32);
        let broot: i32 = if n_threads > 1 && nr >= 16_384 {
            struct SubJob {
                parent_id: usize,
                is_right: bool,
                start: usize,
                count: usize,
            }
            let mut jobs: Vec<SubJob> = Vec::with_capacity(64);
            #[allow(clippy::too_many_arguments)]
            fn build_top(
                bnodes: &mut Vec<BinNode>,
                jobs: &mut Vec<SubJob>,
                perm: &mut [u32],
                global_start: usize,
                depth: usize,
                r_lo: &[f32],
                r_hi: &[f32],
                r_mid: &[f32],
                k: usize,
                p: usize,
                leaf_size: usize,
            ) -> i32 {
                let id = bnodes.len();
                let cnt = perm.len();
                let mut nd = BinNode {
                    left: -1,
                    right: -1,
                    start: global_start as u32,
                    count: cnt as u32,
                    lo: [f32::MAX; MAX_KDOP_K],
                    hi: [-f32::MAX; MAX_KDOP_K],
                    cost: 0.0,
                };
                compute_box_f32(perm, r_lo, r_hi, k, &mut nd.lo, &mut nd.hi);
                let mut lsum = 0.0f64;
                for d in 0..k {
                    lsum += ((nd.hi[d] - nd.lo[d]).max(1e-7f32) as f64).ln();
                }
                nd.cost = (lsum * (p as f64 / k as f64)).exp() as f32 * (cnt as f32);
                let n_lo = nd.lo;
                let n_hi = nd.hi;
                bnodes.push(nd);
                if cnt <= leaf_size {
                    return id as i32;
                }
                let mid = partition_sah_cell(perm, r_lo, r_hi, r_mid, k, p, &n_lo, &n_hi);
                if depth + 1 >= 5 {
                    jobs.push(SubJob {
                        parent_id: id,
                        is_right: false,
                        start: global_start,
                        count: mid,
                    });
                    jobs.push(SubJob {
                        parent_id: id,
                        is_right: true,
                        start: global_start + mid,
                        count: cnt - mid,
                    });
                } else {
                    let (left_s, right_s) = perm.split_at_mut(mid);
                    let lid = build_top(
                        bnodes,
                        jobs,
                        left_s,
                        global_start,
                        depth + 1,
                        r_lo,
                        r_hi,
                        r_mid,
                        k,
                        p,
                        leaf_size,
                    );
                    let rid = build_top(
                        bnodes,
                        jobs,
                        right_s,
                        global_start + mid,
                        depth + 1,
                        r_lo,
                        r_hi,
                        r_mid,
                        k,
                        p,
                        leaf_size,
                    );
                    bnodes[id].left = lid;
                    bnodes[id].right = rid;
                }
                id as i32
            }

            let root_id = build_top(
                &mut bnodes,
                &mut jobs,
                &mut perm,
                0,
                0,
                &r_lo,
                &r_hi,
                &r_mid,
                k,
                p,
                leaf_size,
            );

            // Split perm into disjoint mutable slices matching jobs (sorted by start).
            jobs.sort_unstable_by_key(|j| j.start);
            let mut sub_vecs: Vec<Vec<BinNode>> = jobs
                .iter()
                .map(|j| Vec::with_capacity(j.count / (leaf_size / 2).max(1) + 16))
                .collect();

            let mut job_slices: Vec<(usize, &mut [u32], &mut Vec<BinNode>)> =
                Vec::with_capacity(jobs.len());
            let mut rem_perm = perm.as_mut_slice();
            let mut cur_pos = 0usize;
            for (job, svec) in jobs.iter().zip(sub_vecs.iter_mut()) {
                let skip = job.start - cur_pos;
                let (_, after_skip) = rem_perm.split_at_mut(skip);
                let (slice, tail) = after_skip.split_at_mut(job.count);
                job_slices.push((job.start, slice, svec));
                rem_perm = tail;
                cur_pos = job.start + job.count;
            }

            run_scoped_batch(job_slices, |(start, slice, svec)| {
                build_bin_sub(
                    svec,
                    slice,
                    start as u32,
                    &r_lo,
                    &r_hi,
                    &r_mid,
                    k,
                    p,
                    leaf_size,
                );
            });

            for (job, mut svec) in jobs.into_iter().zip(sub_vecs) {
                let off_i = bnodes.len() as i32;
                if job.is_right {
                    bnodes[job.parent_id].right = off_i;
                } else {
                    bnodes[job.parent_id].left = off_i;
                }
                for nd in &mut svec {
                    if nd.left >= 0 {
                        nd.left += off_i;
                    }
                    if nd.right >= 0 {
                        nd.right += off_i;
                    }
                }
                bnodes.extend(svec);
            }
            root_id
        } else {
            build_bin_sub(
                &mut bnodes,
                &mut perm,
                0,
                &r_lo,
                &r_hi,
                &r_mid,
                k,
                p,
                leaf_size,
            )
        };

        // Phase 2: Collapse binary SAH tree into 8-way wide BVH + leaf filters.
        let use_u8_leaf = cfg.leaf_filter == BvhLeafFilter::U8Local;
        let mut mnodes: Vec<MNodeTemp> = Vec::with_capacity(bnodes.len() / 4 + 8);
        let mut leaf_meta: Vec<LeafMeta> = Vec::new();
        let mut leaf_plo_pinv: Vec<f32> = Vec::new();
        let mut leaf_u8_bounds: Vec<u8> = if use_u8_leaf {
            vec![0u8; nr * 2 * leaf_kp]
        } else {
            Vec::new()
        };
        let mut max_depth = 0usize;

        let quant_u8_lo = |v: f64, plo_d: f32, pinv_d: f32| -> u8 {
            if !plo_d.is_finite() || !pinv_d.is_finite() {
                return 0;
            }
            let p_f64 = pinv_d as f64;
            let err_u = err_y64 * p_f64 + 1e-2;
            let raw = (v - plo_d as f64) * p_f64 - err_u;
            let il = if raw.is_finite() {
                raw.floor().clamp(-2.0, 257.0) as i32 - 1
            } else {
                0
            };
            il.clamp(0, 255) as u8
        };
        let quant_u8_hi = |v: f64, plo_d: f32, pinv_d: f32| -> u8 {
            if !plo_d.is_finite() || !pinv_d.is_finite() {
                return 255;
            }
            let p_f64 = pinv_d as f64;
            let err_u = err_y64 * p_f64 + 1e-2;
            let raw = (v - plo_d as f64) * p_f64 + err_u;
            let ih = if raw.is_finite() {
                raw.ceil().clamp(-2.0, 257.0) as i32 + 1
            } else {
                255
            };
            ih.clamp(0, 255) as u8
        };

        #[allow(clippy::too_many_arguments)]
        fn collapse(
            b_id: usize,
            depth: usize,
            bnodes: &[BinNode],
            perm: &[u32],
            kb: &KdopBounds,
            leaf_k: usize,
            leaf_kp: usize,
            use_u8_leaf: bool,
            err_y64: f64,
            mnodes: &mut Vec<MNodeTemp>,
            leaf_meta: &mut Vec<LeafMeta>,
            leaf_plo_pinv: &mut Vec<f32>,
            leaf_u8_bounds: &mut [u8],
            max_depth: &mut usize,
        ) -> u32 {
            if depth > *max_depth {
                *max_depth = depth;
            }
            let bnd = &bnodes[b_id];
            if bnd.left < 0 {
                let st = bnd.start as usize;
                let cnt = bnd.count as usize;
                if !use_u8_leaf {
                    return encode_leaf_direct(bnd.start, bnd.count);
                }
                let lid = leaf_meta.len() as u32;
                let plo_off = leaf_plo_pinv.len() as u32;
                leaf_meta.push(LeafMeta {
                    start: bnd.start,
                    count: bnd.count,
                    plo_off,
                });
                let mut llo = [0.0f64; MAX_KDOP_K];
                let mut lhi = [0.0f64; MAX_KDOP_K];
                compute_box_f64(&perm[st..st + cnt], kb, &mut llo, &mut lhi);
                leaf_plo_pinv.resize(plo_off as usize + 2 * leaf_kp, 0.0f32);
                let (plo, pinv) = leaf_plo_pinv[plo_off as usize..plo_off as usize + 2 * leaf_kp]
                    .split_at_mut(leaf_kp);
                for d in 0..leaf_k {
                    let span = (lhi[d] - llo[d]).max(1e-12);
                    let pad = (1e-4 * span).max(4.0 * err_y64).max(1e-12);
                    let p_lo = f64_to_f32_down(llo[d] - pad);
                    if p_lo.is_finite() {
                        let denom = ((lhi[d] + pad) - p_lo as f64).max(1e-12);
                        let p_inv = (252.0 / denom).min((f32::MAX as f64) * 0.25) as f32;
                        plo[d] = p_lo;
                        pinv[d] = if p_inv.is_finite() { p_inv } else { 0.0 };
                    } else {
                        plo[d] = 0.0;
                        pinv[d] = 0.0;
                    }
                }
                let k = kb.k;
                let q_lo = |v: f64, plo_d: f32, pinv_d: f32| -> u8 {
                    let p_f64 = pinv_d as f64;
                    let err_u = err_y64 * p_f64 + 1e-2;
                    let raw = (v - plo_d as f64) * p_f64 - err_u;
                    let il = if raw.is_finite() {
                        raw.floor().clamp(-2.0, 257.0) as i32 - 1
                    } else {
                        0
                    };
                    il.clamp(0, 255) as u8
                };
                let q_hi = |v: f64, plo_d: f32, pinv_d: f32| -> u8 {
                    let p_f64 = pinv_d as f64;
                    let err_u = err_y64 * p_f64 + 1e-2;
                    let raw = (v - plo_d as f64) * p_f64 + err_u;
                    let ih = if raw.is_finite() {
                        raw.ceil().clamp(-2.0, 257.0) as i32 + 1
                    } else {
                        255
                    };
                    ih.clamp(0, 255) as u8
                };
                for li in st..(st + cnt) {
                    let r = perm[li] as usize;
                    let dst = &mut leaf_u8_bounds[li * 2 * leaf_kp..(li + 1) * 2 * leaf_kp];
                    if leaf_kp == 8 {
                        for d in 0..8 {
                            if d < leaf_k && pinv[d] > 0.0 {
                                dst[d] = q_lo(kb.lo[r * k + d], plo[d], pinv[d]);
                                dst[8 + d] = q_hi(kb.hi[r * k + d], plo[d], pinv[d]);
                            } else {
                                dst[d] = 0;
                                dst[8 + d] = 255;
                            }
                        }
                    } else {
                        for blk in (0..leaf_kp).step_by(16) {
                            let base = blk * 2;
                            for t in 0..16 {
                                let d = blk + t;
                                if d < leaf_k && pinv[d] > 0.0 {
                                    dst[base + t] = q_lo(kb.lo[r * k + d], plo[d], pinv[d]);
                                    dst[base + 16 + t] = q_hi(kb.hi[r * k + d], plo[d], pinv[d]);
                                } else {
                                    dst[base + t] = 0;
                                    dst[base + 16 + t] = 255;
                                }
                            }
                        }
                    }
                }
                return encode_leaf_id(lid);
            }

            let mut ch = [0usize; BVH_FANOUT];
            let mut nc = 2usize;
            ch[0] = bnd.left as usize;
            ch[1] = bnd.right as usize;
            while nc < BVH_FANOUT {
                let mut best_i = None;
                let mut best_c = -1.0f32;
                for (i, &cid) in ch[..nc].iter().enumerate() {
                    if bnodes[cid].left >= 0 && bnodes[cid].cost > best_c {
                        best_c = bnodes[cid].cost;
                        best_i = Some(i);
                    }
                }
                let Some(bi) = best_i else {
                    break;
                };
                let sid = ch[bi];
                ch[bi] = bnodes[sid].left as usize;
                ch[nc] = bnodes[sid].right as usize;
                nc += 1;
            }

            let my_id = mnodes.len();
            let mut mn = MNodeTemp {
                n_children: nc,
                perm_start: bnd.start,
                perm_count: bnd.count,
                ..MNodeTemp::default()
            };
            let st_p = bnd.start as usize;
            let cnt_p = bnd.count as usize;
            compute_box_f64(&perm[st_p..st_p + cnt_p], kb, &mut mn.p_lo, &mut mn.p_hi);
            for c in 0..nc {
                let sc = bnodes[ch[c]].start as usize;
                let cc = bnodes[ch[c]].count as usize;
                mn.child_start[c] = bnodes[ch[c]].start;
                mn.child_count[c] = bnodes[ch[c]].count;
                compute_box_f64(&perm[sc..sc + cc], kb, &mut mn.c_lo[c], &mut mn.c_hi[c]);
            }
            mnodes.push(mn);

            for c in 0..nc {
                let h = collapse(
                    ch[c],
                    depth + 1,
                    bnodes,
                    perm,
                    kb,
                    leaf_k,
                    leaf_kp,
                    use_u8_leaf,
                    err_y64,
                    mnodes,
                    leaf_meta,
                    leaf_plo_pinv,
                    leaf_u8_bounds,
                    max_depth,
                );
                mnodes[my_id].child_handles[c] = h;
            }
            my_id as u32
        }

        let root = collapse(
            broot as usize,
            0,
            &bnodes,
            &perm,
            kb,
            leaf_k,
            leaf_kp,
            use_u8_leaf,
            err_y64,
            &mut mnodes,
            &mut leaf_meta,
            &mut leaf_plo_pinv,
            &mut leaf_u8_bounds,
            &mut max_depth,
        );

        let quant_i16_lo = |d: usize, v: f64| -> i16 {
            let err_q = err_y64 * q_scale[d] + 1e-2;
            let raw = ((v - global_lo[d]) * q_scale[d] - 32_500.0) - err_q;
            let q = if raw.is_finite() {
                raw.floor().clamp(-32_767.0, 32_767.0) as i32 - 1
            } else {
                -32_767
            };
            q.clamp(-32_767, 32_767) as i16
        };
        let quant_i16_hi = |d: usize, v: f64| -> i16 {
            let err_q = err_y64 * q_scale[d] + 1e-2;
            let raw = ((v - global_lo[d]) * q_scale[d] - 32_500.0) + err_q;
            let q = if raw.is_finite() {
                raw.ceil().clamp(-32_767.0, 32_767.0) as i32 + 1
            } else {
                32_767
            };
            q.clamp(-32_767, 32_767) as i16
        };

        // Materialize quantized internal nodes in ONE contiguous packed buffer (hugepage-backed).
        let n_nodes = mnodes.len();
        let mut node_buf = HugeVec::zeroed(n_nodes * node_stride_bytes);

        match cfg.qmode {
            BvhQuant::I16 => {
                for (u, mn) in mnodes.iter().enumerate() {
                    let nb = &mut node_buf[u * node_stride_bytes..(u + 1) * node_stride_bytes];
                    for c in 0..BVH_FANOUT {
                        nb[c * 4..(c + 1) * 4].copy_from_slice(&mn.child_handles[c].to_ne_bytes());
                    }
                    let b_bytes = &mut nb[32..];
                    let put_i16 = |buf: &mut [u8], idx: usize, val: i16| {
                        buf[idx * 2..(idx + 1) * 2].copy_from_slice(&val.to_ne_bytes());
                    };
                    if kp == 8 {
                        for c in 0..BVH_FANOUT {
                            let off = c * 16;
                            if c < mn.n_children {
                                for d in 0..8 {
                                    let lo_v = if d < k {
                                        quant_i16_lo(d, mn.c_lo[c][d])
                                    } else {
                                        -32_767
                                    };
                                    let hi_v = if d < k {
                                        quant_i16_hi(d, mn.c_hi[c][d])
                                    } else {
                                        32_767
                                    };
                                    put_i16(b_bytes, off + d, lo_v);
                                    put_i16(b_bytes, off + 8 + d, hi_v);
                                }
                            } else {
                                for d in 0..8 {
                                    put_i16(b_bytes, off + d, 32_767);
                                    put_i16(b_bytes, off + 8 + d, -32_767);
                                }
                            }
                        }
                    } else {
                        let nch = kp >> 4;
                        for ch in 0..nch {
                            let ch_base = ch * BVH_FANOUT * 32;
                            for c in 0..BVH_FANOUT {
                                let off = ch_base + c * 32;
                                if c < mn.n_children {
                                    for t in 0..16 {
                                        let d = ch * 16 + t;
                                        let lo_v = if d < k {
                                            quant_i16_lo(d, mn.c_lo[c][d])
                                        } else {
                                            -32_767
                                        };
                                        let hi_v = if d < k {
                                            quant_i16_hi(d, mn.c_hi[c][d])
                                        } else {
                                            32_767
                                        };
                                        put_i16(b_bytes, off + t, lo_v);
                                        put_i16(b_bytes, off + 16 + t, hi_v);
                                    }
                                } else {
                                    for t in 0..16 {
                                        put_i16(b_bytes, off + t, 32_767);
                                        put_i16(b_bytes, off + 16 + t, -32_767);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            BvhQuant::U8Cw => {
                let mut plo = [0.0f32; MAX_KDOP_K];
                let mut pinv = [0.0f32; MAX_KDOP_K];
                for (u, mn) in mnodes.iter().enumerate() {
                    let nb = &mut node_buf[u * node_stride_bytes..(u + 1) * node_stride_bytes];
                    for c in 0..BVH_FANOUT {
                        nb[c * 4..(c + 1) * 4].copy_from_slice(&mn.child_handles[c].to_ne_bytes());
                    }
                    plo[..kp].fill(0.0);
                    pinv[..kp].fill(0.0);
                    for d in 0..k {
                        let span = (mn.p_hi[d] - mn.p_lo[d]).max(1e-12);
                        let pad = (1e-4 * span).max(4.0 * err_y64).max(1e-12);
                        let p_lo = f64_to_f32_down(mn.p_lo[d] - pad);
                        if p_lo.is_finite() {
                            let denom = ((mn.p_hi[d] + pad) - p_lo as f64).max(1e-12);
                            let p_inv = (252.0 / denom).min((f32::MAX as f64) * 0.25) as f32;
                            plo[d] = p_lo;
                            pinv[d] = if p_inv.is_finite() { p_inv } else { 0.0 };
                        }
                    }
                    let plo_off_b = 32;
                    let pinv_off_b = 32 + 4 * kp;
                    for d in 0..kp {
                        nb[plo_off_b + d * 4..plo_off_b + (d + 1) * 4]
                            .copy_from_slice(&plo[d].to_ne_bytes());
                        nb[pinv_off_b + d * 4..pinv_off_b + (d + 1) * 4]
                            .copy_from_slice(&pinv[d].to_ne_bytes());
                    }
                    let dst = &mut nb[32 + 8 * kp..];
                    if kp == 8 {
                        for c in 0..BVH_FANOUT {
                            let off = c * 16;
                            if c < mn.n_children {
                                for d in 0..8 {
                                    if d < k && pinv[d] > 0.0 {
                                        dst[off + d] = quant_u8_lo(mn.c_lo[c][d], plo[d], pinv[d]);
                                        dst[off + 8 + d] =
                                            quant_u8_hi(mn.c_hi[c][d], plo[d], pinv[d]);
                                    } else {
                                        dst[off + d] = 0;
                                        dst[off + 8 + d] = 255;
                                    }
                                }
                            } else {
                                for d in 0..8 {
                                    dst[off + d] = 255;
                                    dst[off + 8 + d] = 0;
                                }
                            }
                        }
                    } else {
                        let nch = kp >> 4;
                        for ch in 0..nch {
                            let ch_base = ch * BVH_FANOUT * 32;
                            for c in 0..BVH_FANOUT {
                                let off = ch_base + c * 32;
                                if c < mn.n_children {
                                    for t in 0..16 {
                                        let d = ch * 16 + t;
                                        if d < k && pinv[d] > 0.0 {
                                            dst[off + t] =
                                                quant_u8_lo(mn.c_lo[c][d], plo[d], pinv[d]);
                                            dst[off + 16 + t] =
                                                quant_u8_hi(mn.c_hi[c][d], plo[d], pinv[d]);
                                        } else {
                                            dst[off + t] = 0;
                                            dst[off + 16 + t] = 255;
                                        }
                                    }
                                } else {
                                    for t in 0..16 {
                                        dst[off + t] = 255;
                                        dst[off + 16 + t] = 0;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Materialize global i16 leaf filter if requested.
        let mut leaf_i16_bounds = if cfg.leaf_filter == BvhLeafFilter::I16Global {
            HugeVec::zeroed(nr * 2 * leaf_kp)
        } else {
            HugeVec::new()
        };
        if cfg.leaf_filter == BvhLeafFilter::I16Global {
            for (li, &r_u32) in perm.iter().enumerate() {
                let r = r_u32 as usize;
                let dst = &mut leaf_i16_bounds[li * 2 * leaf_kp..(li + 1) * 2 * leaf_kp];
                if leaf_kp == 8 {
                    for d in 0..8 {
                        dst[d] = if d < leaf_k {
                            quant_i16_lo(d, kb.lo[r * k + d])
                        } else {
                            -32_767
                        };
                        dst[8 + d] = if d < leaf_k {
                            quant_i16_hi(d, kb.hi[r * k + d])
                        } else {
                            32_767
                        };
                    }
                } else {
                    for blk in (0..leaf_kp).step_by(16) {
                        let base = blk * 2;
                        for t in 0..16 {
                            let d = blk + t;
                            dst[base + t] = if d < leaf_k {
                                quant_i16_lo(d, kb.lo[r * k + d])
                            } else {
                                -32_767
                            };
                            dst[base + 16 + t] = if d < leaf_k {
                                quant_i16_hi(d, kb.hi[r * k + d])
                            } else {
                                32_767
                            };
                        }
                    }
                }
            }
        }

        // Optional per-node local tight slabs (strict 0 B when disabled or centered is None).
        let (local_slab_dirs, local_slab_node_idx, local_slabs) = if let Some(ch) =
            centered.filter(|_| {
                cfg.local_slab_max_count > 0
                    && cfg.local_slab_dirs > 0
                    && (2..=LOCAL_SLAB_MAX_P).contains(&p)
            }) {
            build_local_tight_slabs(&mnodes, &perm, kb, ch, &q_scale, cfg)
        } else {
            (0, HugeVec::new(), HugeVec::new())
        };

        Self {
            p,
            k,
            kp,
            leaf_k,
            leaf_kp,
            leaf_size,
            qmode: cfg.qmode,
            leaf_filter: cfg.leaf_filter,
            order_penetration: cfg.order_penetration,
            order_mode: cfg.order_mode,
            root,
            n_nodes,
            max_depth,
            directions: kb.directions.clone(),
            global_lo,
            global_hi,
            q_scale,
            q_off,
            d_t_f64,
            global_lo_pad,
            q_scale_pad,
            node_buf,
            node_stride_bytes,
            leaf_meta: HugeVec::from_vec(leaf_meta),
            leaf_plo_pinv: HugeVec::from_vec(leaf_plo_pinv),
            leaf_i16_bounds,
            leaf_u8_bounds: HugeVec::from_vec(leaf_u8_bounds),
            leaf_orig_reg: HugeVec::from_vec(perm),
            local_slab_dirs,
            local_slab_stride_bytes: slab_stride_bytes,
            local_slab_node_idx,
            local_slabs,
        }
    }

    /// Decode child handles of internal node `u` (safe helper for exporters and tests).
    #[inline]
    pub fn node_children(&self, u: usize) -> [u32; BVH_FANOUT] {
        let nb = &self.node_buf[u * self.node_stride_bytes..u * self.node_stride_bytes + 32];
        let mut out = [EMPTY_CHILD; BVH_FANOUT];
        for c in 0..BVH_FANOUT {
            out[c] = u32::from_ne_bytes([nb[c * 4], nb[c * 4 + 1], nb[c * 4 + 2], nb[c * 4 + 3]]);
        }
        out
    }

    /// Shared local tight slab layout helpers for `simd_index` & `wcet_cert`.
    #[inline]
    pub const fn local_slab_p_pad2(&self) -> usize {
        local_slab_p_pad2(self.p)
    }

    #[inline]
    pub const fn local_slab_base_offset(&self) -> usize {
        local_slab_base_offset(self.p)
    }

    #[inline]
    pub const fn local_slab_lo_offset(&self) -> usize {
        local_slab_lo_offset(self.p)
    }

    #[inline]
    pub const fn local_slab_hi_offset(&self) -> usize {
        local_slab_hi_offset(self.p)
    }

    /// Returns `true` iff at least one internal node carries packed local tight slabs.
    #[inline]
    pub fn has_local_slabs(&self) -> bool {
        self.local_slab_dirs > 0
            && !self.local_slab_node_idx.is_empty()
            && !self.local_slabs.is_empty()
    }

    /// Zero-copy slice of all `local_slab_dirs` packed slabs for internal node `node_idx`,
    /// or `None` when disabled or uninstalled on `node_idx`.
    ///
    /// Returned byte length is `self.local_slab_dirs * self.local_slab_stride_bytes`.
    #[inline]
    pub fn local_slab_slice(&self, node_idx: usize) -> Option<&[u8]> {
        if self.local_slab_dirs == 0 || node_idx >= self.local_slab_node_idx.len() {
            return None;
        }
        let slot = self.local_slab_node_idx[node_idx];
        if slot == u32::MAX {
            return None;
        }
        let node_bytes = self
            .local_slab_dirs
            .checked_mul(self.local_slab_stride_bytes)?;
        let start = (slot as usize).checked_mul(node_bytes)?;
        let end = start.checked_add(node_bytes)?;
        self.local_slabs.get(start..end)
    }

    /// Evaluate per-node local tight slabs on internal node `node_idx` in scalar `f64`/`f32`,
    /// returning an 8-bit surviving child mask (`bit c == 1` iff child `c` passes all slabs).
    ///
    /// Strictly fail-open on disabled/uninstalled slabs, short `q_hat`, or non-finite `dy`.
    #[inline]
    pub fn test_local_slabs_scalar(&self, node_idx: usize, q_hat: &[f64]) -> u8 {
        let Some(slabs) = self.local_slab_slice(node_idx) else {
            return 0xFF;
        };
        let p = self.p;
        if q_hat.len() < p {
            return 0xFF;
        }
        let stride = self.local_slab_stride_bytes;
        let base_off = local_slab_base_offset(p);
        let lo_off = local_slab_lo_offset(p);
        let hi_off = local_slab_hi_offset(p);
        let mut mask = 0xFFu8;

        for s in 0..self.local_slab_dirs {
            let sb = &slabs[s * stride..(s + 1) * stride];
            let mut dot = 0.0f64;
            for j in 0..p {
                let vj = read_f32_ne(sb, j * 4) as f64;
                dot = fmadd(vj, q_hat[j], dot);
            }
            let base = read_f64_ne(sb, base_off);
            let dy = (dot - base) as f32;
            if !dy.is_finite() {
                continue;
            }
            for c in 0..BVH_FANOUT {
                if (mask & (1u8 << c)) == 0 {
                    continue;
                }
                let lo = read_f32_ne(sb, lo_off + c * 4);
                let hi = read_f32_ne(sb, hi_off + c * 4);
                if dy < lo || dy > hi {
                    mask &= !(1u8 << c);
                }
            }
            if mask == 0 {
                return 0;
            }
        }
        mask
    }

    /// Sound outward-rounded interval evaluation of per-node local tight slabs on internal node
    /// `node_idx` over normalized box `[box_lo, box_hi]`.
    ///
    /// Guaranteed to monotonically dominate [`Self::test_local_slabs_scalar`] (and its AVX2
    /// counterpart) for every `q_hat in [box_lo, box_hi]`. Strictly fail-open on non-finite inputs.
    pub fn eval_local_slabs_box(&self, node_idx: usize, box_lo: &[f64], box_hi: &[f64]) -> u8 {
        let Some(slabs) = self.local_slab_slice(node_idx) else {
            return 0xFF;
        };
        let p = self.p;
        if box_lo.len() < p || box_hi.len() < p {
            return 0xFF;
        }
        for j in 0..p {
            if !(box_lo[j].is_finite() && box_hi[j].is_finite() && box_lo[j] <= box_hi[j]) {
                return 0xFF;
            }
        }
        let stride = self.local_slab_stride_bytes;
        let base_off = local_slab_base_offset(p);
        let lo_off = local_slab_lo_offset(p);
        let hi_off = local_slab_hi_offset(p);
        let err_coeff = ((2 * p + 8) as f64) * f64::EPSILON;
        let mut mask = 0xFFu8;

        for s in 0..self.local_slab_dirs {
            let sb = &slabs[s * stride..(s + 1) * stride];
            let base = read_f64_ne(sb, base_off);
            if !base.is_finite() {
                continue;
            }
            let mut y_lo = 0.0f64;
            let mut y_hi = 0.0f64;
            let mut mag = 0.0f64;
            let mut ok_v = true;
            for j in 0..p {
                let vj = read_f32_ne(sb, j * 4) as f64;
                if !vj.is_finite() {
                    ok_v = false;
                    break;
                }
                let a = vj * box_lo[j];
                let b = vj * box_hi[j];
                y_lo += a.min(b);
                y_hi += a.max(b);
                mag += vj.abs() * box_lo[j].abs().max(box_hi[j].abs());
            }
            if !ok_v || !(y_lo.is_finite() && y_hi.is_finite() && mag.is_finite()) {
                continue;
            }
            let err_proj = err_coeff * (1.0 + mag);
            let sub_pad = 4.0 * f64::EPSILON * (1.0 + y_lo.abs() + y_hi.abs() + base.abs());
            let tot_err = err_proj + sub_pad;
            if !tot_err.is_finite() {
                continue;
            }
            let dy_lo_64 = (y_lo - base) - tot_err;
            let dy_hi_64 = (y_hi - base) + tot_err;
            if !(dy_lo_64.is_finite() && dy_hi_64.is_finite()) {
                continue;
            }
            let dy_lo_f32 = f64_to_f32_down(dy_lo_64);
            let dy_hi_f32 = f64_to_f32_up(dy_hi_64);
            if !(dy_lo_f32.is_finite() && dy_hi_f32.is_finite()) {
                continue;
            }

            for c in 0..BVH_FANOUT {
                if (mask & (1u8 << c)) == 0 {
                    continue;
                }
                let c_lo = read_f32_ne(sb, lo_off + c * 4);
                let c_hi = read_f32_ne(sb, hi_off + c * 4);
                if dy_hi_f32 < c_lo || dy_lo_f32 > c_hi {
                    mask &= !(1u8 << c);
                }
            }
            if mask == 0 {
                return 0;
            }
        }
        mask
    }

    /// Total heap memory footprint of the BVH in bytes (excluding active sets).
    pub fn memory_bytes(&self) -> usize {
        self.directions.len() * 8
            + (self.global_lo.len() + self.global_hi.len() + self.q_scale.len() + self.q_off.len())
                * 8
            + (self.d_t_f64.len() + self.global_lo_pad.len() + self.q_scale_pad.len()) * 8
            + self.node_buf.len()
            + self.leaf_meta.len() * core::mem::size_of::<LeafMeta>()
            + self.leaf_plo_pinv.len() * 4
            + self.leaf_i16_bounds.len() * 2
            + self.leaf_u8_bounds.len()
            + self.leaf_orig_reg.len() * 4
            + self.local_slab_node_idx.len() * 4
            + self.local_slabs.len()
    }

    /// Project normalized `q_hat[..p]` in `f64` into `y64[..kp]` and (if needed) `qy[..kp]` once at root.
    #[inline]
    pub fn root_project(
        &self,
        q_hat: &[f64],
        y64: &mut [f64; MAX_KDOP_K],
        qy: &mut [i16; MAX_KDOP_K],
        tier: CpuTier,
    ) {
        simd_index::kdop_root_project_f64(q_hat, &self.d_t_f64, self.kp, &mut y64[..self.kp], tier);
        let need_i16 = self.qmode == BvhQuant::I16 || self.leaf_filter == BvhLeafFilter::I16Global;
        if need_i16 {
            simd_index::kdop_quantize_y64_i16(
                &y64[..self.kp],
                &self.global_lo_pad,
                &self.q_scale_pad,
                self.kp,
                &mut qy[..self.kp],
                tier,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn test_node_raw_masked(
        &self,
        u: usize,
        y64: &[f64; MAX_KDOP_K],
        qy: &[i16; MAX_KDOP_K],
        slab_mask: u8,
        out_ch: &mut [u32; BVH_FANOUT],
        out_pen: &mut [i32; BVH_FANOUT],
        tier: CpuTier,
    ) -> usize {
        if slab_mask == 0 {
            return 0;
        }
        let compute_pen = self.order_penetration;
        let kp = self.kp;
        let nb = &self.node_buf[u * self.node_stride_bytes..(u + 1) * self.node_stride_bytes];

        match self.qmode {
            BvhQuant::I16 => simd_index::kdop_test_node_i16_packed_masked(
                nb,
                &qy[..kp],
                kp,
                compute_pen,
                self.order_mode,
                slab_mask,
                out_ch,
                out_pen,
                tier,
            ),
            BvhQuant::U8Cw => simd_index::kdop_test_node_u8_packed_masked(
                nb,
                &y64[..kp],
                kp,
                compute_pen,
                slab_mask,
                out_ch,
                out_pen,
                tier,
            ),
        }
    }

    #[inline]
    fn test_node_raw(
        &self,
        u: usize,
        y64: &[f64; MAX_KDOP_K],
        qy: &[i16; MAX_KDOP_K],
        out_ch: &mut [u32; BVH_FANOUT],
        out_pen: &mut [i32; BVH_FANOUT],
        tier: CpuTier,
    ) -> usize {
        self.test_node_raw_masked(u, y64, qy, 0xFF, out_ch, out_pen, tier)
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn test_node_raw_with_qhat(
        &self,
        u: usize,
        q_hat: &[f64],
        y64: &[f64; MAX_KDOP_K],
        qy: &[i16; MAX_KDOP_K],
        out_ch: &mut [u32; BVH_FANOUT],
        out_pen: &mut [i32; BVH_FANOUT],
        tier: CpuTier,
    ) -> usize {
        let slab_mask = if self.has_local_slabs() {
            let m = simd_index::kdop_test_local_slabs(self, u, q_hat, tier);
            if m == 0 {
                return 0;
            }
            m
        } else {
            0xFF
        };
        self.test_node_raw_masked(u, y64, qy, slab_mask, out_ch, out_pen, tier)
    }

    /// Test all children of internal node `u` using per-node local tight slabs (when installed)
    /// intersected with global `k-DOP` bounds, returning surviving child handles sorted by
    /// ascending penetration (so pushing onto a LIFO stack pops deepest-penetration child FIRST).
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn test_node_with_qhat(
        &self,
        u: usize,
        q_hat: &[f64],
        y64: &[f64; MAX_KDOP_K],
        qy: &[i16; MAX_KDOP_K],
        out_ch: &mut [u32; BVH_FANOUT],
        out_pen: &mut [i32; BVH_FANOUT],
        tier: CpuTier,
    ) -> usize {
        let nhit = self.test_node_raw_with_qhat(u, q_hat, y64, qy, out_ch, out_pen, tier);

        // Ascending sort by penetration => last pushed onto LIFO stack is popped FIRST (deepest!).
        if self.order_penetration && nhit > 1 {
            for i in 1..nhit {
                let c = out_ch[i];
                let pv = out_pen[i];
                let mut j = i;
                while j > 0 && out_pen[j - 1] > pv {
                    out_ch[j] = out_ch[j - 1];
                    out_pen[j] = out_pen[j - 1];
                    j -= 1;
                }
                out_ch[j] = c;
                out_pen[j] = pv;
            }
        }
        nhit
    }

    /// Test all children of internal node `u`, returning surviving child handles sorted by
    /// ascending penetration (so pushing onto a LIFO stack pops deepest-penetration child FIRST).
    ///
    /// Note: this method only tests global `k-DOP` bounds and does **not** perform per-node local
    /// tight slab filtering; callers with local slabs enabled must call
    /// [`Self::test_node_with_qhat`] instead.
    #[inline]
    pub fn test_node(
        &self,
        u: usize,
        y64: &[f64; MAX_KDOP_K],
        qy: &[i16; MAX_KDOP_K],
        out_ch: &mut [u32; BVH_FANOUT],
        out_pen: &mut [i32; BVH_FANOUT],
        tier: CpuTier,
    ) -> usize {
        let nhit = self.test_node_raw(u, y64, qy, out_ch, out_pen, tier);

        // Ascending sort by penetration => last pushed onto LIFO stack is popped FIRST (deepest!).
        if self.order_penetration && nhit > 1 {
            for i in 1..nhit {
                let c = out_ch[i];
                let pv = out_pen[i];
                let mut j = i;
                while j > 0 && out_pen[j - 1] > pv {
                    out_ch[j] = out_ch[j - 1];
                    out_pen[j] = out_pen[j - 1];
                    j -= 1;
                }
                out_ch[j] = c;
                out_pen[j] = pv;
            }
        }
        nhit
    }

    /// Filter all items in a visited leaf handle `h`, writing `(orig_reg, leaf_item_idx)` ordered
    /// by descending penetration into `out_reg` and `out_li`, returning the surviving count.
    #[inline]
    pub fn filter_leaf(
        &self,
        h: u32,
        y64: &[f64; MAX_KDOP_K],
        qy: &[i16; MAX_KDOP_K],
        out_reg: &mut [u32; 64],
        out_li: &mut [u32; 64],
        tier: CpuTier,
    ) -> usize {
        let mut out_pen = [0i32; 64];
        let compute_pen = self.order_penetration;
        let lkp = self.leaf_kp;

        let npass = match self.leaf_filter {
            BvhLeafFilter::U8Local => {
                let lm = self.leaf_meta[decode_leaf_id(h) as usize];
                let st = lm.start as usize;
                let cnt = lm.count as usize;
                let pp = &self.leaf_plo_pinv[lm.plo_off as usize..lm.plo_off as usize + 2 * lkp];
                let (plo, pinv) = pp.split_at(lkp);
                simd_index::kdop_filter_leaf_u8(
                    &self.leaf_u8_bounds,
                    &self.leaf_orig_reg,
                    plo,
                    pinv,
                    st,
                    cnt,
                    &y64[..lkp],
                    lkp,
                    compute_pen,
                    out_reg,
                    out_li,
                    &mut out_pen,
                    tier,
                )
            }
            BvhLeafFilter::I16Global => {
                let st = leaf_start_direct(h) as usize;
                let cnt = leaf_count_direct(h) as usize;
                simd_index::kdop_filter_leaf_i16(
                    &self.leaf_i16_bounds,
                    &self.leaf_orig_reg,
                    st,
                    cnt,
                    &qy[..lkp],
                    lkp,
                    compute_pen,
                    out_reg,
                    out_li,
                    &mut out_pen,
                    tier,
                )
            }
            BvhLeafFilter::None => {
                let st = leaf_start_direct(h) as usize;
                let cnt = leaf_count_direct(h) as usize;
                for i in 0..cnt {
                    out_reg[i] = self.leaf_orig_reg[st + i];
                    out_li[i] = (st + i) as u32;
                }
                cnt
            }
        };

        // Descending sort by penetration => deepest interior candidate tested FIRST.
        if compute_pen && npass > 1 && self.leaf_filter != BvhLeafFilter::None {
            for i in 1..npass {
                let rv = out_reg[i];
                let lv = out_li[i];
                let pv = out_pen[i];
                let mut j = i;
                while j > 0 && out_pen[j - 1] < pv {
                    out_reg[j] = out_reg[j - 1];
                    out_li[j] = out_li[j - 1];
                    out_pen[j] = out_pen[j - 1];
                    j -= 1;
                }
                out_reg[j] = rv;
                out_li[j] = lv;
                out_pen[j] = pv;
            }
        }
        npass
    }

    /// Traverse the BVH using a global Best-First 4-ary Max-Heap (`I16` `order_mode = 2`) or
    /// penetration-ordered LIFO DFS, invoking `on_leaf(&regs[..n], &lis[..n])` for each non-empty
    /// filtered leaf. Stops early when `on_leaf` returns `Some(T)`.
    pub fn visit_leaves<T, F>(&self, q_hat: &[f64], tier: CpuTier, mut on_leaf: F) -> Option<T>
    where
        F: FnMut(&[u32], &[u32]) -> Option<T>,
    {
        if self.root == EMPTY_CHILD || q_hat.len() < self.p {
            return None;
        }
        if q_hat[..self.p].iter().any(|v| !v.is_finite()) {
            return None;
        }

        let mut y64 = [0.0f64; MAX_KDOP_K];
        let mut qy = [0i16; MAX_KDOP_K];
        self.root_project(&q_hat[..self.p], &mut y64, &mut qy, tier);

        let use_best_first =
            self.order_penetration && self.qmode == BvhQuant::I16 && self.order_mode == 2;
        let has_local_slabs = self.has_local_slabs();
        let mut heap = BvhMaxHeap512::new();
        heap.push(self.root as u64);
        let mut seq = 0u32;

        let mut hit_ch = [0u32; BVH_FANOUT];
        let mut hit_pen = [0i32; BVH_FANOUT];
        let mut pass_reg = [0u32; 64];
        let mut pass_li = [0u32; 64];

        while let Some(u_key) = heap.pop() {
            let u = u_key as u32;

            // Prefetch new heap top while processing current node/leaf.
            if let Some(nxt_key) = heap.peek() {
                let nxt = nxt_key as u32;
                if is_leaf_handle(nxt) {
                    match self.leaf_filter {
                        BvhLeafFilter::U8Local => {
                            let lm = self.leaf_meta[decode_leaf_id(nxt) as usize];
                            simd_index::prefetch_t0(&self.leaf_plo_pinv, lm.plo_off as usize, tier);
                            simd_index::prefetch_lines_t0(
                                &self.leaf_u8_bounds,
                                (lm.start as usize) * 2 * self.leaf_kp,
                                2,
                                tier,
                            );
                        }
                        BvhLeafFilter::I16Global => {
                            let st = leaf_start_direct(nxt) as usize;
                            simd_index::prefetch_lines_t0(
                                &self.leaf_i16_bounds,
                                st * 2 * self.leaf_kp,
                                4,
                                tier,
                            );
                        }
                        BvhLeafFilter::None => {}
                    }
                } else {
                    let nu = nxt as usize;
                    let nlines = (self.node_stride_bytes + 63) >> 6;
                    simd_index::prefetch_lines_t0(
                        &self.node_buf,
                        nu * self.node_stride_bytes,
                        nlines.min(6),
                        tier,
                    );
                }
            }

            if is_leaf_handle(u) {
                let npass = self.filter_leaf(u, &y64, &qy, &mut pass_reg, &mut pass_li, tier);
                if npass > 0 {
                    if let Some(hit) = on_leaf(&pass_reg[..npass], &pass_li[..npass]) {
                        return Some(hit);
                    }
                }
                continue;
            }

            let nhit = if has_local_slabs {
                self.test_node_raw_with_qhat(
                    u as usize,
                    &q_hat[..self.p],
                    &y64,
                    &qy,
                    &mut hit_ch,
                    &mut hit_pen,
                    tier,
                )
            } else {
                self.test_node_raw(u as usize, &y64, &qy, &mut hit_ch, &mut hit_pen, tier)
            };
            seq = seq.saturating_add(1);
            for i in 0..nhit {
                heap.push(pack_bvh_heap_key(
                    hit_ch[i],
                    hit_pen[i],
                    use_best_first,
                    seq,
                ));
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bvh_max_heap_4ary_ordering_and_spill_over_512() {
        let mut heap = BvhMaxHeap512::new();
        assert_eq!(heap.peek(), None);
        assert_eq!(heap.pop(), None);

        // 1. Pre-spill phase: push 300 keys, pop 100, verify monotonic descending order.
        let mut seed = 0xD1B5_4A32_D192_ED03u64;
        let mut next_key = || -> u64 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let prio = ((seed >> 40) & 0xFFFFF) as u32;
            let handle = ((seed >> 8) as u32) & 0x7FFF_FFFF;
            ((prio as u64) << 32) | (handle as u64)
        };

        let mut expected: Vec<u64> = Vec::with_capacity(1400);
        for _ in 0..300 {
            let k = next_key();
            heap.push(k);
            expected.push(k);
        }
        assert!(!heap.spilled);
        expected.sort_unstable();
        for _ in 0..100 {
            let want = expected.pop().unwrap();
            assert_eq!(heap.peek(), Some(want));
            assert_eq!(heap.pop(), Some(want));
        }

        // 2. Cross the 512 stack boundary (200 remaining + 1000 new = 1200 > 512 -> Vec spill!).
        for _ in 0..1000 {
            let k = next_key();
            heap.push(k);
            expected.push(k);
        }
        assert!(heap.spilled);
        expected.sort_unstable();
        let mut prev = u64::MAX;
        while let Some(want) = expected.pop() {
            assert_eq!(heap.peek(), Some(want));
            let got = heap.pop().expect("heap must not underflow");
            assert_eq!(got, want);
            assert!(got <= prev);
            prev = got;
        }
        assert_eq!(heap.peek(), None);
        assert_eq!(heap.pop(), None);
    }

    #[test]
    fn test_best_first_tightness_prefers_slender_cone_and_matches_complete_traversal() {
        // Construct 64 regions in 2D: 32 wide bloated overlapping boxes around origin `[0, 0]`
        // and 32 tight slender needle boxes clustered near `[0, 0]`, all containing `[0, 0]` on
        // a shared corner/boundary so `min_rel == 0`.
        let p = 2usize;
        let k = 8usize;
        let nr = 64usize;
        let mut dirs = vec![0.0f64; k * p];
        for m in 0..k {
            let ang = (m as f64) * core::f64::consts::PI / (k as f64);
            dirs[m * p] = ang.cos();
            dirs[m * p + 1] = ang.sin();
        }
        let mut lo = vec![0.0f64; nr * k];
        let mut hi = vec![0.0f64; nr * k];
        for r in 0..nr {
            let is_slender = r >= 32;
            let width = if is_slender { 0.002 } else { 0.90 };
            let shift = ((r % 32) as f64) * 1.0e-5;
            for m in 0..k {
                // Anchor direction 0 at 0.0 (corner tie!) and tighten remaining directions by width.
                if m == 0 {
                    lo[r * k + m] = 0.0;
                    hi[r * k + m] = width;
                } else {
                    lo[r * k + m] = -0.5 * width + shift;
                    hi[r * k + m] = 0.5 * width + shift;
                }
            }
        }
        let kb = KdopBounds {
            p,
            k,
            n_regions: nr,
            directions: dirs,
            lo,
            hi,
            max_q_l1: 2.0,
        };
        let cfg_bf = KdopBvhConfig {
            k_dirs: k,
            direction_selector: KdopDirectionSelector::AntipodalKmeans,
            leaf_size: 4,
            qmode: BvhQuant::I16,
            leaf_filter: BvhLeafFilter::I16Global,
            leaf_k: 0,
            order_penetration: true,
            order_mode: 2,
            tol_pad: 1e-9,
            threads: 1,
            ..KdopBvhConfig::default()
        };
        let mut cfg_dfs = cfg_bf;
        cfg_dfs.order_mode = 0;

        let bvh_bf = KdopBvh::build(&kb, &cfg_bf);
        let bvh_dfs = KdopBvh::build(&kb, &cfg_dfs);

        let q0 = [0.0f64, 0.0];
        for tier in [CpuTier::Scalar, CpuTier::active()] {
            let mut visited_bf = Vec::new();
            bvh_bf.visit_leaves(&q0, tier, |regs, _| {
                visited_bf.extend_from_slice(regs);
                None::<()>
            });
            let mut visited_dfs = Vec::new();
            bvh_dfs.visit_leaves(&q0, tier, |regs, _| {
                visited_dfs.extend_from_slice(regs);
                None::<()>
            });

            // Best-First must visit a slender needle region (`r >= 32`) BEFORE bloated boxes!
            assert!(
                !visited_bf.is_empty() && visited_bf[0] >= 32,
                "tier={tier:?} Best-First should prioritize tight slender cone first, got first={:?}",
                visited_bf.first()
            );

            // Both traversals must visit the exact same complete set of intersecting regions.
            visited_bf.sort_unstable();
            visited_dfs.sort_unstable();
            assert_eq!(visited_bf, visited_dfs);
            assert_eq!(visited_bf.len(), nr);
        }
    }

    #[test]
    fn test_local_tight_slabs_6d_tilted_needles_zero_fn_pruning_and_box_dominance() {
        use empqp_core::types::{
            ExplicitSolution, ProblemClass, RegionFlags, SolveDiagnostics, SolveStatus,
        };

        // Construct 64 disjoint 6D needles tilted 30 degrees in planes (0,1), (2,3), (4,5) with
        // 1e-4 transverse spacing and 0.80 longitudinal span, deliberately bypassing global axes.
        let p = 6usize;
        let gx = 8usize;
        let gy = 8usize;
        let nr = gx * gy;
        let ang = core::f64::consts::FRAC_PI_6; // 30 degrees
        let ca = ang.cos();
        let sa = ang.sin();
        let basis: [[f64; 6]; 6] = [
            [ca, sa, 0.0, 0.0, 0.0, 0.0],  // u0: long spine 1
            [-sa, ca, 0.0, 0.0, 0.0, 0.0], // u1: thin transverse 1 (spacing 1e-4)
            [0.0, 0.0, ca, sa, 0.0, 0.0],  // u2: long spine 2
            [0.0, 0.0, -sa, ca, 0.0, 0.0], // u3: thin transverse 2 (spacing 1e-4)
            [0.0, 0.0, 0.0, 0.0, ca, sa],  // u4: long spine 3
            [0.0, 0.0, 0.0, 0.0, -sa, ca], // u5: medium transverse 3
        ];

        let spacing = 1.0e-4f64;
        let thick = 8.0e-5f64;
        let half_t = 0.5 * thick;
        let half_l0 = 0.40f64;
        let half_l2 = 0.40f64;
        let half_l4 = 0.30f64;
        let half_l5 = 0.30f64;

        let mut hs_offsets = vec![0u64];
        let mut a_reg = Vec::with_capacity(nr * 12 * p);
        let mut b_reg = Vec::with_capacity(nr * 12);
        let mut cheb_centers = Vec::with_capacity(nr * p);
        let mut cheb_radii = Vec::with_capacity(nr);
        let mut active_offsets = vec![0u64];

        for ix in 0..gx {
            let lo1 = (ix as f64) * spacing;
            let hi1 = lo1 + thick;
            let mid1 = 0.5 * (lo1 + hi1);
            for iy in 0..gy {
                let lo3 = (iy as f64) * spacing;
                let hi3 = lo3 + thick;
                let mid3 = 0.5 * (lo3 + hi3);
                let bounds = [
                    (-half_l0, half_l0),
                    (lo1, hi1),
                    (-half_l2, half_l2),
                    (lo3, hi3),
                    (-half_l4, half_l4),
                    (-half_l5, half_l5),
                ];
                for d in 0..6 {
                    let u = &basis[d];
                    // +u^T q <= hi
                    a_reg.extend_from_slice(u);
                    b_reg.push(bounds[d].1);
                    // -u^T q <= -lo
                    for &uj in u {
                        a_reg.push(-uj);
                    }
                    b_reg.push(-bounds[d].0);
                }
                hs_offsets.push(b_reg.len() as u64);
                let mut c = [0.0f64; 6];
                for j in 0..6 {
                    c[j] = mid1 * basis[1][j] + mid3 * basis[3][j];
                }
                cheb_centers.extend_from_slice(&c);
                cheb_radii.push(half_t);
                active_offsets.push(0u64);
            }
        }

        let sol = ExplicitSolution {
            status: SolveStatus::Solved,
            problem_class: ProblemClass::StrictConvexQp,
            n: 1,
            m: 1,
            p,
            min_norm_radius: 1e-7,
            theta_center: vec![0.0; p],
            theta_scale: vec![1.0; p],
            n_regions: nr,
            region_halfspace_offsets: hs_offsets,
            a_reg,
            b_reg,
            cheb_centers: cheb_centers.clone(),
            cheb_radii_norm: cheb_radii,
            region_flags: vec![RegionFlags::empty().bits(); nr],
            active_offsets,
            active_indices: Vec::new(),
            f_z: vec![0.0; nr * p],
            g_z: vec![0.0; nr],
            aux: None,
            diagnostics: SolveDiagnostics::default(),
        };

        let centered = CenteredHalfspaces::build(&sol, None, 1).expect("centered 6D needles");
        let aabb = RegionAabbBounds::build(&centered, 1e-9, false, 1);
        let kb = KdopBounds::build(
            &centered,
            &aabb,
            p,
            KdopDirectionSelector::AxesOnly,
            1e-9,
            1,
        );

        // (d) Default config must have strictly 0 B local-slab overhead.
        let cfg_def = KdopBvhConfig::default();
        assert_eq!(cfg_def.local_slab_dirs, 0);
        assert_eq!(cfg_def.local_slab_max_count, 0);
        let bvh_def = KdopBvh::build(&kb, &cfg_def);
        assert_eq!(bvh_def.local_slab_dirs, 0);
        assert!(bvh_def.local_slab_node_idx.is_empty());
        assert!(bvh_def.local_slabs.is_empty());
        assert!(bvh_def.local_slab_slice(0).is_none());

        let cfg_base = KdopBvhConfig {
            k_dirs: p,
            direction_selector: KdopDirectionSelector::AxesOnly,
            leaf_size: 2,
            qmode: BvhQuant::I16,
            leaf_filter: BvhLeafFilter::I16Global,
            leaf_k: 0,
            order_penetration: true,
            order_mode: 2,
            tol_pad: 1e-9,
            threads: 1,
            ..KdopBvhConfig::default()
        };
        let cfg_slab = KdopBvhConfig {
            local_slab_max_count: 4096,
            local_slab_dirs: 2,
            local_slab_gain_thresh: 0.75,
            ..cfg_base
        };

        let bvh_base = KdopBvh::build_with_centered(&kb, Some(&centered), &cfg_base);
        let bvh_slab = KdopBvh::build_with_centered(&kb, Some(&centered), &cfg_slab);
        assert!(bvh_base.local_slab_node_idx.is_empty() && bvh_base.local_slabs.is_empty());
        assert_eq!(bvh_slab.local_slab_dirs, 2);
        assert_eq!(bvh_slab.local_slab_stride_bytes, 96);
        assert_eq!(bvh_slab.local_slab_p_pad2(), 6);
        assert_eq!(bvh_slab.local_slab_base_offset(), 24);
        assert_eq!(bvh_slab.local_slab_lo_offset(), 32);
        assert_eq!(bvh_slab.local_slab_hi_offset(), 64);
        assert!(bvh_slab.has_local_slabs());
        assert!(bvh_slab.memory_bytes() > bvh_base.memory_bytes());

        // Helper counting visited internal nodes & leaves via full traversal.
        let count_visited = |bvh: &KdopBvh, q: &[f64], tier: CpuTier| -> (usize, usize) {
            let mut y64 = [0.0f64; MAX_KDOP_K];
            let mut qy = [0i16; MAX_KDOP_K];
            bvh.root_project(q, &mut y64, &mut qy, tier);
            let mut stk = vec![bvh.root];
            let mut ch = [0u32; BVH_FANOUT];
            let mut pen = [0i32; BVH_FANOUT];
            let mut nodes = 0usize;
            let mut leaves = 0usize;
            while let Some(u) = stk.pop() {
                if is_leaf_handle(u) {
                    leaves += 1;
                } else {
                    nodes += 1;
                    let nh =
                        bvh.test_node_with_qhat(u as usize, q, &y64, &qy, &mut ch, &mut pen, tier);
                    for &h in &ch[..nh] {
                        stk.push(h);
                    }
                }
            }
            (nodes, leaves)
        };

        // (a) 100% recall (0 false negatives) on interior, near-wall, and exact corner points
        //     of EVERY needle, AND (b) strong node/leaf pruning vs local_slab_dirs = 0.
        let mut base_nodes_tot = 0usize;
        let mut base_leaves_tot = 0usize;
        let mut slab_nodes_tot = 0usize;
        let mut slab_leaves_tot = 0usize;

        for r in 0..nr {
            let ix = r / gy;
            let iy = r % gy;
            let lo1 = (ix as f64) * spacing;
            let hi1 = lo1 + thick;
            let mid1 = 0.5 * (lo1 + hi1);
            let lo3 = (iy as f64) * spacing;
            let hi3 = lo3 + thick;
            let mid3 = 0.5 * (lo3 + hi3);

            let local_pts: [[f64; 6]; 5] = [
                [0.0, mid1, 0.0, mid3, 0.0, 0.0],
                [0.39, lo1 + 1e-9, -0.39, hi3 - 1e-9, 0.28, -0.28],
                [-0.39, hi1 - 1e-9, 0.39, lo3 + 1e-9, -0.28, 0.28],
                [half_l0, lo1, -half_l2, hi3, half_l4, -half_l5],
                [-half_l0, hi1, half_l2, lo3, -half_l4, half_l5],
            ];

            for (pi, coords) in local_pts.iter().enumerate() {
                let mut q = [0.0f64; 6];
                for d in 0..6 {
                    for j in 0..6 {
                        q[j] = fmadd(coords[d], basis[d][j], q[j]);
                    }
                }
                for tier in [CpuTier::Scalar, CpuTier::active()] {
                    let mut hit = false;
                    bvh_slab.visit_leaves(&q, tier, |regs, _| {
                        if regs.contains(&(r as u32)) {
                            hit = true;
                            return Some(());
                        }
                        None
                    });
                    assert!(
                        hit,
                        "FALSE NEGATIVE in local tight slabs! r={r} pt_idx={pi} tier={tier:?}"
                    );
                }
                if pi == 0 {
                    let (bn, bl) = count_visited(&bvh_base, &q, CpuTier::Scalar);
                    let (sn, sl) = count_visited(&bvh_slab, &q, CpuTier::Scalar);
                    base_nodes_tot += bn;
                    base_leaves_tot += bl;
                    slab_nodes_tot += sn;
                    slab_leaves_tot += sl;
                }
            }
        }

        assert!(
            slab_leaves_tot * 4 < base_leaves_tot,
            "local tight slabs should cut visited leaves by >4x on 6D tilted needles: slab={slab_leaves_tot} vs base={base_leaves_tot}"
        );
        assert!(
            slab_nodes_tot < base_nodes_tot,
            "local tight slabs should cut visited internal nodes: slab={slab_nodes_tot} vs base={base_nodes_tot}"
        );

        // (c) Monotone dominance: for any box [box_lo, box_hi] and any point q in the box,
        //     every child passing test_local_slabs_scalar MUST pass eval_local_slabs_box.
        let mut rng = 0xA5A5_5A5A_F0F0_0F0Fu64;
        let mut next_u01 = || -> f64 {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((rng >> 11) as f64) * (1.0 / 9_007_199_254_740_992.0)
        };
        let mut any_box_pruned = false;
        let half_widths = [2.0e-6f64, 5.0e-5, 5.0e-4, 2.0e-2];
        for (bi, &hw) in half_widths.iter().enumerate() {
            for sample_r in (0..nr).step_by(9) {
                let c0 = &cheb_centers[sample_r * p..(sample_r + 1) * p];
                let mut box_lo = [0.0f64; 6];
                let mut box_hi = [0.0f64; 6];
                for j in 0..p {
                    let jitter = (next_u01() - 0.5) * spacing;
                    box_lo[j] = c0[j] + jitter - hw;
                    box_hi[j] = c0[j] + jitter + hw;
                }
                for u in 0..bvh_slab.n_nodes {
                    let bmask = bvh_slab.eval_local_slabs_box(u, &box_lo, &box_hi);
                    if bmask != 0xFF {
                        any_box_pruned = true;
                    }
                    // Test corners (extremes) + midpoint + random interior samples.
                    for s_i in 0..16 {
                        let mut q = [0.0f64; 6];
                        for j in 0..p {
                            let t = if s_i == 0 {
                                0.0
                            } else if s_i == 1 {
                                1.0
                            } else if s_i == 2 {
                                0.5
                            } else if s_i < 8 {
                                if ((s_i >> (j % 3)) & 1) != 0 {
                                    1.0
                                } else {
                                    0.0
                                }
                            } else {
                                next_u01()
                            };
                            q[j] = box_lo[j] + t * (box_hi[j] - box_lo[j]);
                        }
                        let pmask = bvh_slab.test_local_slabs_scalar(u, &q);
                        assert_eq!(
                            pmask & !bmask,
                            0,
                            "eval_local_slabs_box failed dominance! bi={bi} u={u} pmask={pmask:#010b} bmask={bmask:#010b}"
                        );
                    }
                }
            }
        }
        assert!(
            any_box_pruned,
            "eval_local_slabs_box should actively prune children on tight boxes"
        );

        // Non-finite fail-open invariants for both point and box evaluators.
        let nan_q = [f64::NAN; 6];
        let inf_q = [f64::INFINITY; 6];
        assert_eq!(bvh_slab.test_local_slabs_scalar(0, &nan_q), 0xFF);
        assert_eq!(bvh_slab.test_local_slabs_scalar(0, &inf_q), 0xFF);
        assert_eq!(bvh_slab.eval_local_slabs_box(0, &nan_q, &nan_q), 0xFF);
        assert_eq!(
            bvh_slab.eval_local_slabs_box(0, &[1.0; 6], &[-1.0; 6]),
            0xFF
        );
    }
}
