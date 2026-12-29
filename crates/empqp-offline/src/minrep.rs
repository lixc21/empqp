//! Minimal H-representation (`minrep`) facet extraction for polyhedral critical regions.
//!
//! # Architectural Boundary
//! Reduces a redundant polyhedral system `{ theta in R^p : A theta <= b }` with strictly interior
//! ball `(theta_c, r_c)` to its minimal defining facet set while preserving degenerate active/inactive
//! constraint multiplicities (`copy_kinds`), domain-boundary flags, and strict outward facet witnesses.
//!
//! # Primary Types
//! - [`MinimalFacet`] and [`MinrepResult`]: Owned facet representation for standalone callers and tests.
//! - [`FacetBatch`] and [`EntryFacetHint`]: Zero-allocation CSR facet batch and parent-to-child entry-facet
//!   witness anchor hints.
//! - [`MinrepWorkspace`]: Thread-reusable workspace holding 64-byte-aligned `f64`/`f32` Structure-of-Arrays
//!   halfspace buffers (`hs64`, `hs32`, `inv_s32`, `inv_s64`), optional certified global parameter bounds (`k_box`),
//!   hash deduplication tables, and Simplex scratch arrays.
//! - [`RowState`]: Per-row classification state paired with a compact bitmask (`undec_poly_bits`)
//!   over undecided polyhedral rows scanned directly against `hs32`.
//!
//! # Key Entry Functions & Data Flow
//! - [`compute_minrep_recenter_batch_ws`] (plus crate-internal unit-normal fast path
//!   `compute_minrep_recenter_batch_unit_ws` and standalone wrappers [`compute_minrep`],
//!   [`compute_minrep_f64`], and [`compute_minrep_ws`]):
//!   1. Collinear deduplication & certified `KBox` screening: `O(q * p)` 512-bucket normal-hash deduplication,
//!      `far_box` dead-wall pruning, zero-copy unit-row fast path, `O(1)` hint-index lookup for multi-hint
//!      cells, and tight `[cert_lb, cert_ub]` AABB domination screening.
//!   2. Exact 1D interval solver (`p == 1`) or centered slack evaluation + `HalfspaceSoA<f64>` load (`p >= 2`).
//!   3. Dispatches `p == 2` (`min_s_64 >= 1e-10`) to exact monotone-chain polar hull (`minrep_p2`),
//!      `2 <= p <= 32` on AVX2+FMA (`min_s_64 >= 1e-14` with normal-range radial scaling) to Tile-of-8
//!      SIMD Clarkson + pointer-hoisted `f64` cone certification (`minrep_f32` / `minrep_avx2`),
//!      and non-AVX2, forced-scalar, ultra-thin, or `p > 32` regions to warm-basis `f64` Clarkson (`minrep_f64`).

use std::cell::RefCell;
use std::time::Instant;

use empqp_core::cheb_lp::PackedChebBasis;
use empqp_core::cpu::{fmadd, AlignedVec};
use empqp_core::linalg::{neumaier_dot, neumaier_dot_with_err};
use empqp_core::lp::{ChebStatus, DualSimplexLp};
use empqp_core::lp_f32::{solve_chebyshev_ball_lp_fast, ChebLpScratch};
use empqp_core::simd::{align_up, HalfspaceSoA, LANE_ALIGN};

use crate::kkt::RowKind;
#[cfg(target_arch = "x86_64")]
use crate::minrep_avx2::dedup_box_slack_avx2_dispatch;
#[cfg(target_arch = "x86_64")]
use crate::minrep_f32::run_minrep_f32_ws;
use crate::minrep_f64::run_minrep_clarkson_f64_ws;
use crate::minrep_p2::run_minrep_p2_polar_ws;
use crate::presolve::TightParamBox;
use crate::prof::{mr_prof_start, mr_prof_stop, MinrepSubBucket};

/// Maximum parameter dimension handled by the Tile-of-8 `f32` Clarkson engine (`T in 1..=4`).
pub(crate) const MAX_P_F32: usize = 32;

/// Maximum row count handled by `u16`-indexed `ClarksonVtx32` bases (`m + 2*P < u16::MAX`).
#[cfg(target_arch = "x86_64")]
pub(crate) const MAX_M_F32: usize = 60_000;

pub(crate) const HASH_BUCKETS: usize = 512;

/// Single irredundant facet of a critical region in original normalized coordinates.
#[derive(Clone, Debug)]
pub struct MinimalFacet {
    pub orig_row: usize,
    pub kind: RowKind,
    pub copy_kinds: Vec<RowKind>,
    pub touches_domain_boundary: bool,
    pub normal: Vec<f64>,
    pub rhs: f64,
    pub witness: Option<Vec<f64>>,
}

/// Owned minimal H-representation output returned by standalone `compute_minrep*` helpers.
#[derive(Clone, Debug)]
pub struct MinrepResult {
    pub facets: Vec<MinimalFacet>,
    pub lp_calls: usize,
}

/// Flat CSR batch of minimal facets, unit normals, outward witnesses, and coincident copy kinds.
#[derive(Clone, Debug, Default)]
pub struct FacetBatch {
    pub p: usize,
    pub n_facets: usize,
    pub lp_calls: usize,
    pub orig_rows: Vec<usize>,
    pub kinds: Vec<RowKind>,
    pub touches_dom: Vec<bool>,
    pub normals: Vec<f64>,
    pub rhs: Vec<f64>,
    pub has_witness: Vec<u8>,
    pub witnesses: Vec<f64>,
    pub copy_offsets: Vec<u32>,
    pub copy_kinds: Vec<RowKind>,
}

impl FacetBatch {
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.n_facets
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.n_facets == 0
    }

    #[inline]
    pub fn normal(&self, i: usize) -> &[f64] {
        &self.normals[i * self.p..(i + 1) * self.p]
    }

    #[inline]
    pub fn witness(&self, i: usize) -> Option<&[f64]> {
        if self.has_witness[i] != 0 {
            Some(&self.witnesses[i * self.p..(i + 1) * self.p])
        } else {
            None
        }
    }

    #[inline]
    pub fn copy_kinds(&self, i: usize) -> &[RowKind] {
        let start = self.copy_offsets[i] as usize;
        let end = self.copy_offsets[i + 1] as usize;
        &self.copy_kinds[start..end]
    }

    pub fn clear(&mut self, p: usize) {
        self.p = p;
        self.n_facets = 0;
        self.lp_calls = 0;
        self.orig_rows.clear();
        self.kinds.clear();
        self.touches_dom.clear();
        self.normals.clear();
        self.rhs.clear();
        self.has_witness.clear();
        self.witnesses.clear();
        self.copy_offsets.clear();
        self.copy_offsets.push(0);
        self.copy_kinds.clear();
    }

    pub fn to_minrep_result(&self) -> MinrepResult {
        let facets = (0..self.n_facets)
            .map(|i| MinimalFacet {
                orig_row: self.orig_rows[i],
                kind: self.kinds[i],
                copy_kinds: self.copy_kinds(i).to_vec(),
                touches_domain_boundary: self.touches_dom[i],
                normal: self.normal(i).to_vec(),
                rhs: self.rhs[i],
                witness: self.witness(i).map(|w| w.to_vec()),
            })
            .collect();
        MinrepResult {
            facets,
            lp_calls: self.lp_calls,
        }
    }

    pub fn from_facets(facets: &[MinimalFacet], p: usize) -> Self {
        let mut b = Self::new();
        b.clear(p);
        b.n_facets = facets.len();
        for f in facets {
            b.orig_rows.push(f.orig_row);
            b.kinds.push(f.kind);
            b.touches_dom.push(f.touches_domain_boundary);
            b.normals.extend_from_slice(&f.normal);
            b.rhs.push(f.rhs);
            if let Some(ref w) = f.witness {
                b.has_witness.push(1);
                b.witnesses.extend_from_slice(w);
            } else {
                b.has_witness.push(0);
                b.witnesses.resize(b.witnesses.len() + p, 0.0);
            }
            b.copy_kinds.extend_from_slice(&f.copy_kinds);
            b.copy_offsets.push(b.copy_kinds.len() as u32);
        }
        b
    }

    pub fn capacity_bytes(&self) -> usize {
        let f64_bytes =
            (self.normals.capacity() + self.rhs.capacity() + self.witnesses.capacity()) * 8;
        let idx_bytes = self.orig_rows.capacity() * std::mem::size_of::<usize>()
            + self.copy_offsets.capacity() * 4;
        let kind_bytes =
            (self.kinds.capacity() + self.copy_kinds.capacity()) * std::mem::size_of::<RowKind>();
        let flag_bytes = self.touches_dom.capacity() + self.has_witness.capacity();
        f64_bytes + idx_bytes + kind_bytes + flag_bytes
    }
}

/// Classification state of each deduplicated candidate halfspace during `minrep`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum RowState {
    Unknown,
    Kept,
    Redundant,
}

/// Dual polar point `(a_i / s_i)` used by the exact 2D monotone-chain hull in `minrep_p2`.
#[derive(Copy, Clone, Debug, Default)]
pub(crate) struct Pt2 {
    pub x: f64,
    pub y: f64,
    pub idx: usize,
}

/// Compact parent-facet anchor vector: 8 inline `f64`s (72 bytes, zero allocation for `p <= 8`),
/// spilling to `Box<[f64]>` only for `p > 8`.
#[derive(Clone, Debug)]
pub(crate) enum AnchorVec {
    Inline { len: u8, buf: [f64; 8] },
    Heap(Box<[f64]>),
}

const _: () = assert!(std::mem::size_of::<AnchorVec>() == 72);

impl AnchorVec {
    #[inline(always)]
    pub const fn new() -> Self {
        Self::Inline {
            len: 0,
            buf: [0.0; 8],
        }
    }

    #[inline(always)]
    pub fn zeros(n: usize) -> Self {
        if n <= 8 {
            Self::Inline {
                len: n as u8,
                buf: [0.0; 8],
            }
        } else {
            Self::Heap(vec![0.0; n].into_boxed_slice())
        }
    }

    #[cfg(test)]
    #[inline]
    pub fn from_slice(src: &[f64]) -> Self {
        if src.len() <= 8 {
            let mut buf = [0.0; 8];
            buf[..src.len()].copy_from_slice(src);
            Self::Inline {
                len: src.len() as u8,
                buf,
            }
        } else {
            Self::Heap(src.to_vec().into_boxed_slice())
        }
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        match self {
            Self::Inline { len, .. } => *len as usize,
            Self::Heap(v) => v.len(),
        }
    }

    #[inline(always)]
    pub fn as_slice(&self) -> &[f64] {
        match self {
            Self::Inline { len, buf } => &buf[..(*len as usize)],
            Self::Heap(v) => v,
        }
    }

    #[inline(always)]
    pub fn as_mut_slice(&mut self) -> &mut [f64] {
        match self {
            Self::Inline { len, buf } => &mut buf[..(*len as usize)],
            Self::Heap(v) => v,
        }
    }

    #[inline(always)]
    pub fn heap_bytes(&self) -> usize {
        match self {
            Self::Inline { .. } => 0,
            Self::Heap(v) => v.len() * std::mem::size_of::<f64>(),
        }
    }
}

/// Flipped entry-facet hint carrying an optional relative-interior parent facet anchor (any `p`).
#[derive(Clone, Debug)]
pub(crate) struct EntryFacetHint {
    pub kind: RowKind,
    pub anchor: AnchorVec,
    pub exact_1bit_flip: bool,
}

/// Maximum number of Simplex vertices exported from `clarkson_f32_avx2` for facet-vertex dual-cone dominance.
pub(crate) const FINAL_VTX_CAP: usize = 8;

/// Maximum parameter dimension stored inline in [`FinalVtxPool`] (zero heap alloc for `p <= 8`).
pub(crate) const FINAL_VTX_MAX_P_INLINE: usize = 8;

/// Zero-allocation exported Simplex vertex pool from `clarkson_f32_avx2` for exact `f64`
/// facet-vertex dual-cone ratio dominance pruning in `kkt_rank1`.
#[derive(Clone, Debug)]
pub(crate) struct FinalVtxPool {
    pub len: u8,
    pub p: u8,
    pub has_unit_box: bool,
    pub m_poly: usize,
    pub unit_cert_bnd: f64,
    pub basis: [[u16; MAX_P_F32]; FINAL_VTX_CAP],
    pub x_theta: [[f32; MAX_P_F32]; FINAL_VTX_CAP],
    pub bt_inline: [[[f32; FINAL_VTX_MAX_P_INLINE]; FINAL_VTX_MAX_P_INLINE]; FINAL_VTX_CAP],
    pub bt_wide: Vec<f32>,
    pub cert_lb: [f64; MAX_P_F32],
    pub cert_ub: [f64; MAX_P_F32],
}

impl Default for FinalVtxPool {
    fn default() -> Self {
        Self {
            len: 0,
            p: 0,
            has_unit_box: false,
            m_poly: 0,
            unit_cert_bnd: 1.0,
            basis: [[0u16; MAX_P_F32]; FINAL_VTX_CAP],
            x_theta: [[0.0f32; MAX_P_F32]; FINAL_VTX_CAP],
            bt_inline: [[[0.0f32; FINAL_VTX_MAX_P_INLINE]; FINAL_VTX_MAX_P_INLINE]; FINAL_VTX_CAP],
            bt_wide: Vec::new(),
            cert_lb: [-1.0f64; MAX_P_F32],
            cert_ub: [1.0f64; MAX_P_F32],
        }
    }
}

impl FinalVtxPool {
    #[inline(always)]
    pub(crate) fn clear(&mut self) {
        self.len = 0;
        self.p = 0;
        self.m_poly = 0;
        self.has_unit_box = false;
    }

    #[inline(always)]
    pub(crate) fn memory_bytes(&self) -> usize {
        self.bt_wide.capacity() * std::mem::size_of::<f32>()
    }

    /// Return `(B^{-1})_{j, k}` for exported vertex slot `s` (variable-major layout matching `ClarksonVtx32::bt`).
    #[inline(always)]
    pub(crate) fn bt(&self, s: usize, j: usize, k: usize) -> f32 {
        let p = self.p as usize;
        if p <= FINAL_VTX_MAX_P_INLINE {
            self.bt_inline[s][j][k]
        } else {
            self.bt_wide[(s * p + j) * p + k]
        }
    }
}

/// Reusable zero-allocation workspace for minimal H-representation extraction.
#[derive(Clone, Debug, Default)]
pub struct MinrepWorkspace {
    pub batch: FacetBatch,
    pub(crate) k_box: Option<TightParamBox>,
    pub(crate) cheb_warm_basis: PackedChebBasis,
    pub(crate) final_vtx: FinalVtxPool,
    pub(crate) entry_facet_hints: Vec<EntryFacetHint>,
    pub(crate) hint_entries: Vec<(usize, u32, u16, bool)>,
    pub(crate) hint_anchors_flat: Vec<f64>,
    pub(crate) hint_dual_to_m: Vec<u16>,
    pub(crate) hint_inact_to_m: Vec<u16>,
    pub(crate) a_flat: Vec<f64>,
    pub(crate) b_flat: Vec<f64>,
    pub(crate) row_err_flat: Vec<f64>,
    pub(crate) a_l1_flat: Vec<f64>,
    pub(crate) orig_rows: Vec<usize>,
    pub(crate) kinds: Vec<RowKind>,
    pub(crate) touches_dom: Vec<bool>,
    pub(crate) dom_box_side: Vec<u8>,
    pub(crate) copy_nodes: Vec<(RowKind, u32)>,
    pub(crate) copy_head: Vec<u32>,
    pub(crate) copy_tail: Vec<u32>,
    pub(crate) hash_buckets: Vec<u32>,
    pub(crate) hash_next: Vec<u32>,
    pub(crate) box_seen: Vec<u8>,
    pub(crate) row_tmp: Vec<f64>,
    pub(crate) cur_theta: Vec<f64>,
    pub(crate) slacks_64: Vec<f64>,
    pub(crate) raw_slacks_64: Vec<f64>,
    pub(crate) slacks_try: Vec<f64>,
    pub(crate) order: Vec<usize>,
    pub(crate) hs64: HalfspaceSoA<f64>,
    pub(crate) hs32: HalfspaceSoA<f32>,
    pub(crate) hs32_ready: bool,
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    pub(crate) dedup_any_dom_poly: bool,
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    pub(crate) dedup_max_b_abs: f64,
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    pub(crate) dedup_max_row_err: f64,
    pub(crate) dedup_stats_ready: bool,
    pub(crate) inv_s64: AlignedVec<f64>,
    pub(crate) inv_s32: AlignedVec<f32>,
    pub(crate) kept_cols32: Vec<f32>,
    pub(crate) kept_b32: Vec<f32>,
    pub(crate) kept_sl_buf: AlignedVec<f32>,
    pub(crate) kept_ad_buf: AlignedVec<f32>,
    pub(crate) cone_dense_a32: Vec<f32>,
    pub(crate) cone_dense_b32: Vec<f32>,
    pub(crate) cone_dense_rows: Vec<u32>,
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    pub(crate) cone_dense_stride: usize,
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    pub(crate) cone_dense_len: usize,
    pub(crate) undec_poly_bits: Vec<u64>,
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    pub(crate) n_undec: usize,
    pub(crate) state: Vec<RowState>,
    pub(crate) skip_mask: Vec<u8>,
    pub(crate) deferred: Vec<u8>,
    pub(crate) kept: Vec<usize>,
    pub(crate) max_box_err: f64,
    pub(crate) witness_flat: Vec<f64>,
    pub(crate) has_witness: Vec<u8>,
    pub(crate) p2_pts: Vec<Pt2>,
    pub(crate) p2_orig_pts: Vec<Pt2>,
    pub(crate) p2_lower: Vec<Pt2>,
    pub(crate) p2_upper: Vec<Pt2>,
    pub(crate) p2_edge_dets: Vec<f64>,
    pub(crate) f64_idx_buf: Vec<usize>,
    pub(crate) f64_mat_buf: Vec<f64>,
    pub(crate) cheb_scratch: ChebLpScratch,
    pub(crate) fallback_lp64: Option<Box<DualSimplexLp>>,
    pub(crate) lp64_a: Vec<f64>,
    pub(crate) lp64_b: Vec<f64>,
    pub(crate) lp64_row_map: Vec<usize>,
    pub(crate) lp64_y: Vec<f64>,
    pub(crate) timed_out: bool,
}

impl MinrepWorkspace {
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn memory_bytes(&self) -> usize {
        let f64_c = self.a_flat.capacity()
            + self.b_flat.capacity()
            + self.row_err_flat.capacity()
            + self.a_l1_flat.capacity()
            + self.hint_anchors_flat.capacity()
            + self.row_tmp.capacity()
            + self.cur_theta.capacity()
            + self.slacks_64.capacity()
            + self.raw_slacks_64.capacity()
            + self.slacks_try.capacity()
            + self.undec_poly_bits.capacity()
            + self.witness_flat.capacity()
            + self.p2_edge_dets.capacity()
            + self.f64_mat_buf.capacity()
            + self.lp64_a.capacity()
            + self.lp64_b.capacity()
            + self.lp64_y.capacity()
            + self.hs64.a_cols.capacity()
            + self.hs64.b.capacity()
            + self.hs64.norm_inv.capacity()
            + self.inv_s64.capacity();
        let usz_c = self.orig_rows.capacity()
            + self.order.capacity()
            + self.kept.capacity()
            + self.f64_idx_buf.capacity()
            + self.lp64_row_map.capacity();
        let u32_c = self.copy_head.capacity()
            + self.copy_tail.capacity()
            + self.hash_buckets.capacity()
            + self.hash_next.capacity()
            + self.hs64.src_idx.capacity()
            + self.hs32.src_idx.capacity()
            + self.cone_dense_rows.capacity();
        let u8_c = self.box_seen.capacity()
            + self.skip_mask.capacity()
            + self.deferred.capacity()
            + self.has_witness.capacity()
            + self.touches_dom.capacity()
            + self.dom_box_side.capacity()
            + self.hs64.active_mask.capacity()
            + self.hs32.active_mask.capacity();
        let f32_c = self.hs32.a_cols.capacity()
            + self.hs32.b.capacity()
            + self.hs32.norm_inv.capacity()
            + self.inv_s32.capacity()
            + self.kept_cols32.capacity()
            + self.kept_b32.capacity()
            + self.kept_sl_buf.capacity()
            + self.kept_ad_buf.capacity()
            + self.cone_dense_a32.capacity()
            + self.cone_dense_b32.capacity();
        let u16_c = self.hint_dual_to_m.capacity() + self.hint_inact_to_m.capacity();
        let p2_c = self.p2_pts.capacity()
            + self.p2_orig_pts.capacity()
            + self.p2_lower.capacity()
            + self.p2_upper.capacity();
        self.batch.capacity_bytes()
            + f64_c * 8
            + usz_c * std::mem::size_of::<usize>()
            + (u32_c + f32_c) * 4
            + u16_c * 2
            + u8_c
            + p2_c * std::mem::size_of::<Pt2>()
            + self.kinds.capacity() * std::mem::size_of::<RowKind>()
            + self.entry_facet_hints.capacity() * std::mem::size_of::<EntryFacetHint>()
            + self
                .entry_facet_hints
                .iter()
                .map(|h| h.anchor.heap_bytes())
                .sum::<usize>()
            + self.hint_entries.capacity() * std::mem::size_of::<(usize, u32, u16, bool)>()
            + self.copy_nodes.capacity() * std::mem::size_of::<(RowKind, u32)>()
            + self.state.capacity() * std::mem::size_of::<RowState>()
            + self.final_vtx.memory_bytes()
    }

    #[inline]
    fn row_matches_kind(&self, row_idx: usize, target: RowKind) -> bool {
        if self.kinds[row_idx] == target {
            return true;
        }
        let mut cur = self.copy_head[row_idx];
        while cur != u32::MAX {
            let (ck, next) = self.copy_nodes[cur as usize];
            if ck == target {
                return true;
            }
            cur = next;
        }
        false
    }

    #[inline]
    fn push_copy_kind(&mut self, row_idx: usize, kind: RowKind) {
        let node = self.copy_nodes.len() as u32;
        self.copy_nodes.push((kind, u32::MAX));
        if self.copy_head[row_idx] == u32::MAX {
            self.copy_head[row_idx] = node;
        } else {
            let tail = self.copy_tail[row_idx] as usize;
            self.copy_nodes[tail].1 = node;
        }
        self.copy_tail[row_idx] = node;
    }

    #[inline]
    fn append_copy_kinds_into(&self, row_idx: usize, dst: &mut Vec<RowKind>) {
        let mut cur = self.copy_head[row_idx];
        while cur != u32::MAX {
            let (k, next) = self.copy_nodes[cur as usize];
            dst.push(k);
            cur = next;
        }
    }
}

thread_local! {
    static TLS_MINREP_WS: RefCell<MinrepWorkspace> = RefCell::new(MinrepWorkspace::new());
}

#[allow(clippy::too_many_arguments)]
pub fn compute_minrep(
    a_rows: &[f64],
    b_rhs: &[f64],
    row_kinds: &[RowKind],
    q: usize,
    p: usize,
    theta_c: &[f64],
    r_c: f64,
    force_f64: bool,
) -> MinrepResult {
    TLS_MINREP_WS.with(|cell| match cell.try_borrow_mut() {
        Ok(mut ws) => compute_minrep_ws(
            &mut ws, a_rows, b_rhs, row_kinds, q, p, theta_c, r_c, force_f64, None, None,
        ),
        Err(_) => compute_minrep_ws(
            &mut MinrepWorkspace::new(),
            a_rows,
            b_rhs,
            row_kinds,
            q,
            p,
            theta_c,
            r_c,
            force_f64,
            None,
            None,
        ),
    })
}

pub fn compute_minrep_f64(
    a_rows: &[f64],
    b_rhs: &[f64],
    row_kinds: &[RowKind],
    q: usize,
    p: usize,
    theta_c: &[f64],
    r_c: f64,
) -> MinrepResult {
    compute_minrep(a_rows, b_rhs, row_kinds, q, p, theta_c, r_c, true)
}

#[allow(clippy::too_many_arguments)]
pub fn compute_minrep_ws(
    ws: &mut MinrepWorkspace,
    a_rows: &[f64],
    b_rhs: &[f64],
    row_kinds: &[RowKind],
    q: usize,
    p: usize,
    theta_c: &[f64],
    r_c: f64,
    force_f64: bool,
    row_err_norm: Option<&[f64]>,
    deadline: Option<Instant>,
) -> MinrepResult {
    let _ = compute_minrep_recenter_batch_ws(
        ws,
        a_rows,
        b_rhs,
        row_kinds,
        q,
        p,
        theta_c,
        r_c,
        force_f64,
        false,
        row_err_norm,
        deadline,
    );
    ws.batch.to_minrep_result()
}

#[allow(clippy::too_many_arguments)]
pub fn compute_minrep_recenter_batch_ws(
    ws: &mut MinrepWorkspace,
    a_rows: &[f64],
    b_rhs: &[f64],
    row_kinds: &[RowKind],
    q: usize,
    p: usize,
    theta_c: &[f64],
    r_c: f64,
    force_f64: bool,
    is_radius_lower_bound: bool,
    row_err_norm: Option<&[f64]>,
    deadline: Option<Instant>,
) -> Option<(Vec<f64>, f64)> {
    compute_minrep_recenter_batch_unit_ws(
        ws,
        a_rows,
        b_rhs,
        row_kinds,
        q,
        p,
        theta_c,
        r_c,
        force_f64,
        is_radius_lower_bound,
        false,
        row_err_norm,
        None,
        None,
        deadline,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_minrep_recenter_batch_unit_ws(
    ws: &mut MinrepWorkspace,
    a_rows: &[f64],
    b_rhs: &[f64],
    row_kinds: &[RowKind],
    q: usize,
    p: usize,
    theta_c: &[f64],
    r_c: f64,
    force_f64: bool,
    is_radius_lower_bound: bool,
    rows_are_unit: bool,
    row_err_norm: Option<&[f64]>,
    pre_red: Option<&[bool]>,
    pre_slacks: Option<&[f64]>,
    deadline: Option<Instant>,
) -> Option<(Vec<f64>, f64)> {
    assert_eq!(a_rows.len(), q * p);
    assert_eq!(b_rhs.len(), q);
    assert_eq!(row_kinds.len(), q);
    assert_eq!(theta_c.len(), p);
    if let Some(errs) = row_err_norm {
        assert_eq!(errs.len(), q);
    }
    if let Some(pr) = pre_red {
        assert_eq!(pr.len(), q);
    }
    if let Some(ps) = pre_slacks {
        assert_eq!(ps.len(), q);
    }

    ws.timed_out = false;
    ws.final_vtx.clear();
    let mut entry_hints = std::mem::take(&mut ws.entry_facet_hints);
    ws.hint_entries.clear();
    ws.hint_anchors_flat.clear();
    ws.hs32_ready = false;
    ws.dedup_stats_ready = false;
    ws.batch.clear(p);
    if p == 0 || q == 0 {
        entry_hints.clear();
        ws.entry_facet_hints = entry_hints;
        ws.cheb_warm_basis = PackedChebBasis::empty();
        return None;
    }

    let t_dedup = mr_prof_start();
    #[cfg(target_arch = "x86_64")]
    let (m, has_unit_box, mut min_s_64, mut max_s_64, slacks_ready) = if rows_are_unit
        && (3..=MAX_P_F32).contains(&p)
        && empqp_core::cpu::CpuTier::active() >= empqp_core::cpu::CpuTier::Avx2Fma
    {
        let (mf, hub, mins, maxs) = dedup_box_slack_avx2_dispatch(
            ws,
            a_rows,
            b_rhs,
            row_kinds,
            row_err_norm,
            pre_red,
            pre_slacks,
            theta_c,
            q,
            p,
            r_c,
        );
        (mf, hub, mins, maxs, true)
    } else {
        ws.hs32_ready = false;
        ws.dedup_stats_ready = false;
        let (mf, hub) = dedup_collinear_and_tighten_box(
            ws,
            a_rows,
            b_rhs,
            row_kinds,
            row_err_norm,
            pre_red,
            q,
            p,
            r_c,
            rows_are_unit,
        );
        (mf, hub, f64::INFINITY, 0.0f64, false)
    };
    #[cfg(not(target_arch = "x86_64"))]
    let (m, has_unit_box, mut min_s_64, mut max_s_64, slacks_ready) = {
        ws.hs32_ready = false;
        ws.dedup_stats_ready = false;
        let (mf, hub) = dedup_collinear_and_tighten_box(
            ws,
            a_rows,
            b_rhs,
            row_kinds,
            row_err_norm,
            pre_red,
            q,
            p,
            r_c,
            rows_are_unit,
        );
        (mf, hub, f64::INFINITY, 0.0f64, false)
    };
    if m == 0 {
        entry_hints.clear();
        ws.entry_facet_hints = entry_hints;
        ws.cheb_warm_basis = PackedChebBasis::empty();
        return None;
    }
    if p == 1 {
        entry_hints.clear();
        ws.entry_facet_hints = entry_hints;
        ws.cheb_warm_basis = PackedChebBasis::empty();
        return minrep_1d_batch_ws(ws, m);
    }

    if !entry_hints.is_empty() {
        let push_hint = |hint_entries: &mut Vec<(usize, u32, u16, bool)>,
                         hint_anchors_flat: &mut Vec<f64>,
                         copy_head: &[u32],
                         kinds: &[RowKind],
                         r: usize,
                         eh: &EntryFacetHint| {
            let exact_ok = eh.exact_1bit_flip && copy_head[r] == u32::MAX && kinds[r] == eh.kind;
            let alen_usz = eh.anchor.len();
            let alen = if alen_usz <= u16::MAX as usize {
                alen_usz as u16
            } else {
                0
            };
            if let Some(existing) = hint_entries.iter_mut().find(|e| e.0 == r) {
                if existing.2 == 0 && alen > 0 {
                    let off = hint_anchors_flat.len() as u32;
                    hint_anchors_flat.extend_from_slice(eh.anchor.as_slice());
                    existing.1 = off;
                    existing.2 = alen;
                    existing.3 = exact_ok;
                } else if !existing.3 && exact_ok && alen > 0 {
                    if existing.2 == alen {
                        let start = existing.1 as usize;
                        hint_anchors_flat[start..start + alen_usz]
                            .copy_from_slice(eh.anchor.as_slice());
                    } else {
                        let off = hint_anchors_flat.len() as u32;
                        hint_anchors_flat.extend_from_slice(eh.anchor.as_slice());
                        existing.1 = off;
                        existing.2 = alen;
                    }
                    existing.3 = true;
                }
            } else if alen > 0 {
                let off = hint_anchors_flat.len() as u32;
                hint_anchors_flat.extend_from_slice(eh.anchor.as_slice());
                hint_entries.push((r, off, alen, exact_ok));
            } else {
                hint_entries.push((r, 0, 0, exact_ok));
            }
        };
        if entry_hints.len() >= 4 && m <= u16::MAX as usize {
            #[cold]
            #[inline(never)]
            fn grow_u16_map(buf: &mut Vec<u16>, idx: usize) {
                let new_len = (idx + 1).next_power_of_two().max(128);
                buf.resize(new_len, u16::MAX);
            }
            if ws.hint_dual_to_m.len() < 128 {
                ws.hint_dual_to_m.resize(128, u16::MAX);
            }
            if ws.hint_inact_to_m.len() < 128 {
                ws.hint_inact_to_m.resize(128, u16::MAX);
            }
            let mut max_dual = 0usize;
            let mut max_inact = 0usize;
            {
                let dual_to_m = &mut ws.hint_dual_to_m;
                let inact_to_m = &mut ws.hint_inact_to_m;
                let mut record_kind = |k: RowKind, r_u16: u16| match k {
                    RowKind::Dual(idx) => {
                        let i = idx as usize;
                        if i >= dual_to_m.len() {
                            grow_u16_map(dual_to_m, i);
                        }
                        if dual_to_m[i] == u16::MAX {
                            dual_to_m[i] = r_u16;
                            if i + 1 > max_dual {
                                max_dual = i + 1;
                            }
                        }
                    }
                    RowKind::Inactive(idx) => {
                        let i = idx as usize;
                        if i >= inact_to_m.len() {
                            grow_u16_map(inact_to_m, i);
                        }
                        if inact_to_m[i] == u16::MAX {
                            inact_to_m[i] = r_u16;
                            if i + 1 > max_inact {
                                max_inact = i + 1;
                            }
                        }
                    }
                    _ => {}
                };
                for r in 0..m {
                    let r_u16 = r as u16;
                    record_kind(ws.kinds[r], r_u16);
                    let mut cur = ws.copy_head[r];
                    while cur != u32::MAX {
                        let (ck, next) = ws.copy_nodes[cur as usize];
                        record_kind(ck, r_u16);
                        cur = next;
                    }
                }
            }
            for eh in &entry_hints {
                let found = match eh.kind {
                    RowKind::Dual(idx) => {
                        let i = idx as usize;
                        if i < ws.hint_dual_to_m.len() {
                            let v = ws.hint_dual_to_m[i];
                            (v != u16::MAX).then_some(v as usize)
                        } else {
                            None
                        }
                    }
                    RowKind::Inactive(idx) => {
                        let i = idx as usize;
                        if i < ws.hint_inact_to_m.len() {
                            let v = ws.hint_inact_to_m[i];
                            (v != u16::MAX).then_some(v as usize)
                        } else {
                            None
                        }
                    }
                    _ => (0..m).find(|&r| ws.row_matches_kind(r, eh.kind)),
                };
                if let Some(r) = found {
                    push_hint(
                        &mut ws.hint_entries,
                        &mut ws.hint_anchors_flat,
                        &ws.copy_head,
                        &ws.kinds,
                        r,
                        eh,
                    );
                }
            }
            ws.hint_dual_to_m[..max_dual].fill(u16::MAX);
            ws.hint_inact_to_m[..max_inact].fill(u16::MAX);
        } else {
            for eh in &entry_hints {
                if let Some(r) = (0..m).find(|&r| ws.row_matches_kind(r, eh.kind)) {
                    push_hint(
                        &mut ws.hint_entries,
                        &mut ws.hint_anchors_flat,
                        &ws.copy_head,
                        &ws.kinds,
                        r,
                        eh,
                    );
                }
            }
        }
    }
    entry_hints.clear();
    ws.entry_facet_hints = entry_hints;

    ws.cur_theta.clear();
    ws.cur_theta.extend_from_slice(theta_c);
    let mut improved_center = None;
    let mut r_eff = r_c;

    if !slacks_ready {
        if ws.slacks_64.len() < m {
            ws.slacks_64.resize(m, 0.0);
        }
        for i in 0..m {
            let row = &ws.a_flat[i * p..(i + 1) * p];
            let bi = ws.b_flat[i];
            let mut dot = 0.0f64;
            for j in 0..p {
                dot = fmadd(row[j], ws.cur_theta[j], dot);
            }
            let mut s = bi - dot;
            if s.abs() <= 1e-9 * (bi.abs() + 1.0) {
                s = bi - neumaier_dot(row, &ws.cur_theta);
            }
            if !s.is_finite() {
                min_s_64 = f64::NEG_INFINITY;
                break;
            }
            min_s_64 = min_s_64.min(s);
            max_s_64 = max_s_64.max(s);
            ws.slacks_64[i] = s;
        }
    }

    if (3..=MAX_P_F32).contains(&p)
        && !force_f64
        && is_radius_lower_bound
        && min_s_64 > 0.0
        && min_s_64 < 1e-10
    {
        let cheb = solve_chebyshev_ball_lp_fast(
            &mut ws.cheb_scratch,
            &ws.a_flat,
            &ws.b_flat,
            Some(&ws.row_err_flat),
            m,
            p,
            false,
            0.0,
        );
        if cheb.status == ChebStatus::Optimal && cheb.r_lower_64 > min_s_64 * 1.05 {
            if ws.slacks_try.len() < m {
                ws.slacks_try.resize(m, 0.0);
            }
            let mut min_c = f64::INFINITY;
            let mut max_c = 0.0f64;
            for k in 0..m {
                let ak = &ws.a_flat[k * p..(k + 1) * p];
                let bk = ws.b_flat[k];
                let (dot, err) = neumaier_dot_with_err(ak, &cheb.center);
                let s_lo = bk - dot - err - 4e-16 * (bk.abs() + dot.abs());
                if !s_lo.is_finite() {
                    min_c = f64::NEG_INFINITY;
                    break;
                }
                ws.slacks_try[k] = s_lo;
                min_c = min_c.min(s_lo);
                max_c = max_c.max(s_lo);
            }
            if min_c.is_finite() && min_c > min_s_64 && min_c >= r_c {
                ws.cur_theta.copy_from_slice(&cheb.center);
                ws.slacks_64[..m].copy_from_slice(&ws.slacks_try[..m]);
                min_s_64 = min_c;
                max_s_64 = max_c;
                r_eff = min_s_64;
                ws.cheb_warm_basis = PackedChebBasis::empty();
                improved_center = Some((ws.cur_theta.clone(), min_s_64));
            }
        }
    }

    let cur_theta_inf = ws.cur_theta.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
    let outer_box_bound = 2.0_f64.max(cur_theta_inf + 1.0).max(if has_unit_box {
        2.0 + 5.0 * ws.max_box_err.max(0.0)
    } else {
        2.0
    });
    if !slacks_ready {
        ws.state.resize(m, RowState::Unknown);
        ws.state[..m].fill(RowState::Unknown);
    }
    ws.skip_mask.resize(m, 0);
    ws.skip_mask[..m].fill(0);
    ws.deferred.resize(m, 0);
    ws.deferred[..m].fill(0);
    ws.kept.clear();
    if ws.witness_flat.len() < m * p {
        ws.witness_flat.resize(m * p, 0.0);
    }
    ws.has_witness.resize(m, 0);
    ws.has_witness[..m].fill(0);
    mr_prof_stop(MinrepSubBucket::Dedup, t_dedup);

    if !force_f64
        && p == 2
        && min_s_64 >= 1e-10
        && run_minrep_p2_polar_ws(ws, m, outer_box_bound, r_eff)
    {
        ws.cheb_warm_basis = PackedChebBasis::empty();
        return improved_center;
    }

    #[cfg(not(target_arch = "x86_64"))]
    let _ = max_s_64;

    #[cfg(target_arch = "x86_64")]
    let f32_scale_ok = if min_s_64 >= 1e-4 {
        max_s_64 < 1e30 && (outer_box_bound + cur_theta_inf) < 1e30
    } else if min_s_64 >= 1e-14 {
        let sx = 1.0 / min_s_64;
        sx.is_finite() && max_s_64 * sx < 1e30 && (outer_box_bound + cur_theta_inf) * sx < 1e30
    } else {
        false
    };

    #[cfg(target_arch = "x86_64")]
    if !force_f64
        && (3..=MAX_P_F32).contains(&p)
        && f32_scale_ok
        && m <= MAX_M_F32
        && empqp_core::cpu::CpuTier::active() >= empqp_core::cpu::CpuTier::Avx2Fma
    {
        run_minrep_f32_ws(
            ws,
            m,
            p,
            outer_box_bound,
            has_unit_box,
            min_s_64,
            r_eff,
            deadline,
        );
        ws.cheb_warm_basis = PackedChebBasis::empty();
        return improved_center;
    }

    ws.order.clear();
    ws.order.extend(0..m);
    let mut dst_pos = 0usize;
    for &(r_hint, _, _, _) in &ws.hint_entries {
        if r_hint >= m || dst_pos >= m {
            continue;
        }
        if let Some(rel) = ws.order[dst_pos..m].iter().position(|&r| r == r_hint) {
            ws.order.swap(dst_pos, dst_pos + rel);
            dst_pos += 1;
        }
    }
    if m > dst_pos + 1 {
        let sl = &ws.slacks_64;
        let dside = &ws.dom_box_side;
        ws.order[dst_pos..m].sort_unstable_by(|&a, &b| {
            (dside[a] != u8::MAX)
                .cmp(&(dside[b] != u8::MAX))
                .then_with(|| sl[a].total_cmp(&sl[b]))
        });
    }

    populate_hs64_centered(ws, m, p);
    run_minrep_clarkson_f64_ws(
        ws,
        m,
        p,
        min_s_64,
        outer_box_bound,
        has_unit_box,
        r_eff,
        deadline,
    );
    ws.cheb_warm_basis = PackedChebBasis::empty();
    improved_center
}

#[inline]
pub(crate) fn populate_hs64_centered(ws: &mut MinrepWorkspace, m: usize, p: usize) {
    let q_pad = align_up(m, LANE_ALIGN);
    ws.hs64.prepare_warm(m, p);
    ws.hs64.q = m;
    ws.hs64.q_pad = q_pad;
    ws.hs64.p = p;
    let mut i = 0usize;
    while i + 4 <= m {
        let r0 = &ws.a_flat[i * p..(i + 1) * p];
        let r1 = &ws.a_flat[(i + 1) * p..(i + 2) * p];
        let r2 = &ws.a_flat[(i + 2) * p..(i + 3) * p];
        let r3 = &ws.a_flat[(i + 3) * p..(i + 4) * p];
        for j in 0..p {
            let dst = &mut ws.hs64.a_cols[j * q_pad + i..j * q_pad + i + 4];
            dst[0] = r0[j];
            dst[1] = r1[j];
            dst[2] = r2[j];
            dst[3] = r3[j];
        }
        for l in 0..4 {
            let idx = i + l;
            let s = ws.slacks_64[idx];
            ws.hs64.b[idx] = if s.is_finite() { s } else { 0.0 };
            ws.hs64.norm_inv[idx] = 1.0;
            ws.hs64.src_idx[idx] = idx as u32;
            ws.hs64.active_mask[idx] = u8::from(ws.state[idx] != RowState::Redundant);
        }
        i += 4;
    }
    while i < m {
        let row = &ws.a_flat[i * p..(i + 1) * p];
        for j in 0..p {
            ws.hs64.a_cols[j * q_pad + i] = row[j];
        }
        let s = ws.slacks_64[i];
        ws.hs64.b[i] = if s.is_finite() { s } else { 0.0 };
        ws.hs64.norm_inv[i] = 1.0;
        ws.hs64.src_idx[i] = i as u32;
        ws.hs64.active_mask[i] = u8::from(ws.state[i] != RowState::Redundant);
        i += 1;
    }
    ws.hs64.seal_tail();
}

#[allow(clippy::approx_constant)]
pub(crate) const HASH_WEIGHTS: [f64; 32] = [
    1.37, 2.71, 3.14, 0.73, 1.91, 2.23, 0.57, 1.61, 2.43, 0.89, 3.37, 1.19, 2.83, 0.67, 3.71, 1.53,
    2.17, 0.97, 3.63, 1.29, 2.93, 0.43, 3.83, 1.79, 2.31, 0.61, 3.47, 1.07, 2.63, 0.83, 3.33, 1.49,
];

#[inline(always)]
fn hash_bin_from_q(qb: i64) -> usize {
    let h = (qb as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    ((h ^ (h >> 32)) as usize) & (HASH_BUCKETS - 1)
}

#[inline(always)]
pub(crate) fn hash_probes_from_sig(sig: f64) -> ([usize; 2], usize) {
    let sc = sig * 1024.0 + 1048576.0;
    let q_bin = sc as i64;
    let frac = sc - (q_bin as f64);
    let b0 = hash_bin_from_q(q_bin);
    if frac < 0.01 {
        ([b0, hash_bin_from_q(q_bin - 1)], 2)
    } else if frac > 0.99 {
        ([b0, hash_bin_from_q(q_bin + 1)], 2)
    } else {
        ([b0, 0], 1)
    }
}

#[inline]
fn hash_unit_normal_probes(a: &[f64]) -> ([usize; 2], usize) {
    let mut sig = 0.0f64;
    for (j, &v) in a.iter().enumerate() {
        sig = fmadd(v, HASH_WEIGHTS[j & 31], sig);
    }
    hash_probes_from_sig(sig)
}

#[allow(clippy::too_many_arguments)]
fn dedup_collinear_and_tighten_box(
    ws: &mut MinrepWorkspace,
    a_rows: &[f64],
    b_rhs: &[f64],
    row_kinds: &[RowKind],
    row_err_norm: Option<&[f64]>,
    pre_red: Option<&[bool]>,
    q: usize,
    p: usize,
    r_c: f64,
    rows_are_unit: bool,
) -> (usize, bool) {
    ws.box_seen.resize(p, 0);
    ws.box_seen[..p].fill(0);
    let mut max_box_err = 0.0f64;
    let mut max_tilt = 0.0f64;
    for (i, &k) in row_kinds.iter().enumerate() {
        if let RowKind::DomainBox(dim_u16, sgn) = k {
            let dim = dim_u16 as usize;
            let row = &a_rows[i * p..(i + 1) * p];
            let sgn_f = sgn as f64;
            if dim < p
                && (row[dim] - sgn_f).abs() <= 1e-12
                && b_rhs[i] <= 1.0 + 1e-12
                && row
                    .iter()
                    .enumerate()
                    .all(|(j, &v)| j == dim || v.abs() <= 1e-12)
            {
                ws.box_seen[dim] |= if sgn > 0 { 1 } else { 2 };
                let mut tilt = (1.0 - sgn_f * row[dim]).max(0.0);
                for (j, &v) in row.iter().enumerate() {
                    if j != dim {
                        tilt += v.abs();
                    }
                }
                if !tilt.is_finite() || tilt > max_tilt {
                    max_tilt = tilt;
                }
                let err_i = row_err_norm.map_or(0.0, |errs| {
                    if errs[i].is_finite() && errs[i] > 0.0 {
                        errs[i]
                    } else {
                        0.0
                    }
                });
                let total_box_err = err_i + (b_rhs[i] - 1.0).max(0.0);
                if total_box_err > max_box_err {
                    max_box_err = total_box_err;
                }
            }
        }
    }

    let mut has_unit_box = p >= 1 && ws.box_seen[..p].iter().all(|&bits| bits == 3);
    if has_unit_box && max_tilt > 0.0 {
        if !max_tilt.is_finite() || max_tilt >= 0.5 {
            has_unit_box = false;
        } else {
            max_box_err = (max_box_err + max_tilt) / (1.0 - max_tilt)
                + 4.0 * f64::EPSILON * (1.0 + max_box_err);
            if !max_box_err.is_finite() {
                has_unit_box = false;
                max_box_err = 0.0;
            }
        }
    }
    let dom_box_b = if has_unit_box { 1.0 } else { 2.0 };
    let copy_tol = (1e-3 * r_c.max(0.0)).min(1e-10);

    ws.a_flat.clear();
    ws.b_flat.clear();
    ws.row_err_flat.clear();
    ws.a_l1_flat.clear();
    ws.orig_rows.clear();
    ws.kinds.clear();
    ws.touches_dom.clear();
    ws.copy_nodes.clear();
    ws.copy_head.clear();
    ws.copy_tail.clear();
    ws.hash_next.clear();
    ws.state.clear();
    if ws.hash_buckets.len() != HASH_BUCKETS {
        ws.hash_buckets.resize(HASH_BUCKETS, u32::MAX);
    }
    ws.order.clear();
    let mut any_marked_red = false;
    let unit_tol = if rows_are_unit { 1e-12 } else { 4e-15 };
    let mut norm_buf: Vec<f64> = Vec::new();
    let has_k_box = ws.k_box.as_ref().is_some_and(|kb| {
        kb.p == p && p <= kb.lb.len() && p <= kb.ub.len() && 2 * p <= kb.far_box.len()
    });

    for i in 0..q {
        if let Some(pr) = pre_red {
            if pr[i] && !row_kinds[i].is_domain_boundary() {
                continue;
            }
        }
        let row = &a_rows[i * p..(i + 1) * p];
        if let RowKind::DomainBox(dim_u16, sgn) = row_kinds[i] {
            let dim = dim_u16 as usize;
            if dim < p
                && b_rhs[i] >= 1.0 - 1e-12
                && ws.k_box.as_ref().is_some_and(|kb| {
                    kb.p == p
                        && p <= kb.lb.len()
                        && p <= kb.ub.len()
                        && 2 * p <= kb.far_box.len()
                        && kb.far_box[2 * dim + usize::from(sgn < 0)]
                })
                && (row[dim] - (sgn as f64)).abs() <= 1e-12
                && row
                    .iter()
                    .enumerate()
                    .all(|(j, &v)| j == dim || v.abs() <= 1e-12)
            {
                continue;
            }
        }
        let mut nrm2 = 0.0f64;
        let mut a_inf = 0.0f64;
        let mut raw_l1 = 0.0f64;
        for &v in row {
            nrm2 = fmadd(v, v, nrm2);
            let av = v.abs();
            a_inf = a_inf.max(av);
            raw_l1 += av;
        }
        let is_unit = (nrm2 - 1.0).abs() <= unit_tol;
        let (b_hat, a_l1, a_hat_inf) = if is_unit {
            (b_rhs[i], raw_l1, a_inf)
        } else {
            let nrm = nrm2.sqrt();
            if nrm <= 1e-12 * a_inf.max(b_rhs[i].abs()).max(1.0) || !nrm.is_finite() {
                continue;
            }
            let inv = 1.0 / nrm;
            let mut l1 = 0.0f64;
            let mut h_inf = 0.0f64;
            norm_buf.clear();
            norm_buf.reserve(p);
            for &rv in row {
                let vj = rv * inv;
                norm_buf.push(vj);
                let av = vj.abs();
                l1 += av;
                h_inf = h_inf.max(av);
            }
            (b_rhs[i] * inv, l1, h_inf)
        };
        if !b_hat.is_finite() {
            continue;
        }
        let unit_row: &[f64] = if is_unit { row } else { &norm_buf[..p] };
        let err_i = row_err_norm.map_or(0.0, |e| {
            if e[i].is_finite() && e[i] > 0.0 {
                e[i]
            } else {
                0.0
            }
        });
        let kind = row_kinds[i];
        if has_unit_box && p >= 2 && !kind.is_domain_boundary() {
            let ub_box = if has_k_box {
                let kb = ws.k_box.as_ref().expect("k_box checked");
                let mut s = 0.0f64;
                for j in 0..p {
                    let aj = unit_row[j];
                    s += (aj * kb.ub[j]).max(aj * kb.lb[j]);
                }
                s
            } else {
                a_l1
            };
            let err_guard =
                err_i + a_l1.max(1.0) * max_box_err + 8.0e-16 * (a_l1 + b_hat.abs() + 1.0);
            let axis_pad = if a_hat_inf >= 1.0 - 1e-12 {
                copy_tol
            } else {
                0.0
            };
            if ub_box + axis_pad + err_guard <= b_hat {
                continue;
            }
        }
        let (probes, n_pr) = hash_unit_normal_probes(unit_row);
        let bkt = probes[0];
        let mut merged = false;

        let check_existing = |ws: &mut MinrepWorkspace, ex: usize, marked_red: &mut bool| -> bool {
            if ws.state[ex] == RowState::Redundant {
                return false;
            }
            let a_ex = &ws.a_flat[ex * p..(ex + 1) * p];
            if (a_ex[0] - unit_row[0]).abs() > 1e-12 {
                return false;
            }
            let mut di = 0.0f64;
            let mut d_l1 = 0.0f64;
            for j in 0..p {
                let d = (a_ex[j] - unit_row[j]).abs();
                di = di.max(d);
                d_l1 += d;
            }
            if di > 1e-12 || (p > 64 && neumaier_dot(a_ex, unit_row) < 1.0 - 1e-14) {
                return false;
            }
            let b_ex = ws.b_flat[ex];
            let err_ex = ws.row_err_flat[ex];
            let db = b_hat - b_ex;
            let row_err_sum = err_ex + err_i;
            if db.abs() <= copy_tol + row_err_sum {
                if kind.is_domain_boundary() {
                    ws.touches_dom[ex] = true;
                }
                ws.row_err_flat[ex] = err_ex.max(err_i);
                if db < 0.0 {
                    let prev_kind = ws.kinds[ex];
                    ws.push_copy_kind(ex, prev_kind);
                    ws.orig_rows[ex] = i;
                    ws.kinds[ex] = kind;
                    ws.a_flat[ex * p..(ex + 1) * p].copy_from_slice(unit_row);
                    ws.b_flat[ex] = b_hat;
                    ws.a_l1_flat[ex] = a_l1;
                } else {
                    ws.push_copy_kind(ex, kind);
                }
                return true;
            }
            let err_guard =
                row_err_sum + 8.0e-16 * (b_ex.abs() + b_hat.abs() + dom_box_b * d_l1 + 1.0);
            if db > 0.0 && b_ex + dom_box_b * d_l1 + err_guard <= b_hat {
                return true;
            }
            if db <= 0.0 && b_hat + dom_box_b * d_l1 + err_guard <= b_ex {
                ws.state[ex] = RowState::Redundant;
                *marked_red = true;
            }
            false
        };

        'probe: for &pb in &probes[..n_pr] {
            let mut cur_idx = ws.hash_buckets[pb];
            while cur_idx != u32::MAX {
                let ex = cur_idx as usize;
                let next_idx = ws.hash_next[ex];
                if check_existing(ws, ex, &mut any_marked_red) {
                    merged = true;
                    break 'probe;
                }
                cur_idx = next_idx;
            }
        }

        if !merged {
            let new_idx = ws.b_flat.len();
            ws.a_flat.extend_from_slice(unit_row);
            ws.b_flat.push(b_hat);
            ws.row_err_flat.push(err_i);
            ws.a_l1_flat.push(a_l1);
            ws.orig_rows.push(i);
            ws.kinds.push(kind);
            ws.touches_dom.push(kind.is_domain_boundary());
            ws.copy_head.push(u32::MAX);
            ws.copy_tail.push(u32::MAX);
            ws.state.push(RowState::Unknown);
            let prev_head = ws.hash_buckets[bkt];
            if prev_head == u32::MAX {
                ws.order.push(bkt);
            }
            ws.hash_next.push(prev_head);
            ws.hash_buckets[bkt] = new_idx as u32;
        }
    }

    for &bkt in &ws.order {
        ws.hash_buckets[bkt] = u32::MAX;
    }

    let m_dedup = ws.b_flat.len();
    ws.max_box_err = max_box_err;
    let m_final = if !any_marked_red {
        m_dedup
    } else {
        let mut dst = 0usize;
        for src in 0..m_dedup {
            if ws.state[src] == RowState::Redundant {
                continue;
            }
            if dst != src {
                ws.a_flat.copy_within(src * p..(src + 1) * p, dst * p);
                ws.b_flat[dst] = ws.b_flat[src];
                ws.row_err_flat[dst] = ws.row_err_flat[src];
                ws.a_l1_flat[dst] = ws.a_l1_flat[src];
                ws.orig_rows[dst] = ws.orig_rows[src];
                ws.kinds[dst] = ws.kinds[src];
                ws.touches_dom[dst] = ws.touches_dom[src];
                ws.copy_head[dst] = ws.copy_head[src];
                ws.copy_tail[dst] = ws.copy_tail[src];
            }
            dst += 1;
        }

        ws.a_flat.truncate(dst * p);
        ws.b_flat.truncate(dst);
        ws.row_err_flat.truncate(dst);
        ws.a_l1_flat.truncate(dst);
        ws.orig_rows.truncate(dst);
        ws.kinds.truncate(dst);
        ws.touches_dom.truncate(dst);
        ws.copy_head.truncate(dst);
        ws.copy_tail.truncate(dst);
        ws.state.truncate(dst);
        dst
    };

    ws.dom_box_side.resize(m_final, u8::MAX);
    ws.dom_box_side[..m_final].fill(u8::MAX);
    if has_unit_box && p <= MAX_P_F32 {
        let mut claimed_sides = 0u64;
        for r in 0..m_final {
            if !ws.touches_dom[r] {
                continue;
            }
            if let Some((dim, sgn)) =
                find_dom_box_kind(ws.kinds[r], ws.copy_head[r], &ws.copy_nodes)
            {
                let side = 2 * dim + usize::from(sgn < 0);
                if dim < p
                    && side < 2 * p
                    && (claimed_sides & (1u64 << side)) == 0
                    && ws.b_flat[r] >= 1.0 - 1e-9
                    && ws.b_flat[r] <= 1.0 + 1e-12
                    && (ws.a_flat[r * p + dim] - (sgn as f64)).abs() <= 1e-12
                    && ws.a_l1_flat[r] <= 1.0 + 1e-12
                {
                    claimed_sides |= 1u64 << side;
                    ws.dom_box_side[r] = side as u8;
                }
            }
        }
    }

    (m_final, has_unit_box)
}

/// Locate a canonical `RowKind::DomainBox(dim, sgn)` in either a row's primary kind or its merged copy list.
#[inline(always)]
pub(crate) fn find_dom_box_kind(
    primary: RowKind,
    copy_head: u32,
    copy_nodes: &[(RowKind, u32)],
) -> Option<(usize, i8)> {
    if let RowKind::DomainBox(dim_u16, sgn) = primary {
        return Some((dim_u16 as usize, sgn));
    }
    let mut cur = copy_head;
    while cur != u32::MAX {
        let (ck, next) = copy_nodes[cur as usize];
        if let RowKind::DomainBox(dim_u16, sgn) = ck {
            return Some((dim_u16 as usize, sgn));
        }
        cur = next;
    }
    None
}

fn minrep_1d_batch_ws(ws: &mut MinrepWorkspace, m: usize) -> Option<(Vec<f64>, f64)> {
    let mut best_pos: Option<usize> = None;
    let mut best_neg: Option<usize> = None;
    for idx in 0..m {
        let a0 = ws.a_flat[idx];
        let b = ws.b_flat[idx];
        if a0 > 0.0 && best_pos.is_none_or(|prev| b < ws.b_flat[prev]) {
            best_pos = Some(idx);
        } else if a0 < 0.0 && best_neg.is_none_or(|prev| b < ws.b_flat[prev]) {
            best_neg = Some(idx);
        }
    }
    let u_val = best_pos.map_or(1.0, |i| ws.b_flat[i]);
    let l_val = best_neg.map_or(-1.0, |i| -ws.b_flat[i]);
    let push = (0.5 * (u_val - l_val).max(1e-9)).clamp(1e-9, 1e-2);
    ws.batch.clear(1);
    for (opt, wit) in [(best_neg, l_val - push), (best_pos, u_val + push)] {
        if let Some(i) = opt {
            ws.batch.orig_rows.push(ws.orig_rows[i]);
            ws.batch.kinds.push(ws.kinds[i]);
            ws.batch.touches_dom.push(ws.touches_dom[i]);
            ws.batch.normals.push(ws.a_flat[i]);
            ws.batch.rhs.push(ws.b_flat[i]);
            ws.batch.has_witness.push(1);
            ws.batch.witnesses.push(wit);
            let mut ck = std::mem::take(&mut ws.batch.copy_kinds);
            ws.append_copy_kinds_into(i, &mut ck);
            let end = ck.len() as u32;
            ws.batch.copy_kinds = ck;
            ws.batch.copy_offsets.push(end);
            ws.batch.n_facets += 1;
        }
    }
    if best_pos.is_some()
        && best_neg.is_some()
        && u_val > l_val
        && u_val.is_finite()
        && l_val.is_finite()
    {
        let c_mid = 0.5 * (u_val + l_val);
        let r_mid = (u_val - c_mid).min(c_mid - l_val);
        if c_mid.is_finite() && r_mid > 0.0 {
            return Some((vec![c_mid], r_mid));
        }
    }
    None
}

pub(crate) fn fill_batch_from_kept(ws: &mut MinrepWorkspace, p: usize, lp_calls: usize) {
    let n = ws.kept.len();
    let orig_rows = &ws.orig_rows;
    if n <= 24 {
        for i in 1..n {
            let key = ws.kept[i];
            let ok = orig_rows[key];
            let mut j = i;
            while j > 0 && orig_rows[ws.kept[j - 1]] > ok {
                ws.kept[j] = ws.kept[j - 1];
                j -= 1;
            }
            ws.kept[j] = key;
        }
        #[cfg(debug_assertions)]
        for i in 1..n {
            debug_assert_ne!(ws.kept[i - 1], ws.kept[i]);
        }
    } else {
        ws.kept.sort_unstable_by_key(|&idx| orig_rows[idx]);
        ws.kept.dedup();
    }
    let n_kept = ws.kept.len();
    let mut batch = std::mem::take(&mut ws.batch);
    batch.clear(p);
    batch.lp_calls = lp_calls;
    batch.n_facets = n_kept;
    batch.orig_rows.reserve(n_kept);
    batch.kinds.reserve(n_kept);
    batch.touches_dom.reserve(n_kept);
    batch.rhs.reserve(n_kept);
    batch.has_witness.reserve(n_kept);
    batch.copy_offsets.reserve(n_kept);
    batch.normals.reserve(n_kept * p);
    batch.witnesses.reserve(n_kept * p);
    // SAFETY: `normals` and `witnesses` were cleared and reserved to `>= n_kept * p`;
    // every `idx` in `ws.kept` satisfies `idx < m`, so `idx * p + p <= a_flat.len(), witness_flat.len()`.
    unsafe {
        let nrm_dst = batch.normals.as_mut_ptr();
        let wit_dst = batch.witnesses.as_mut_ptr();
        let a_src = ws.a_flat.as_ptr();
        let w_src = ws.witness_flat.as_ptr();
        for (fi, &idx) in ws.kept.iter().enumerate() {
            batch.orig_rows.push(ws.orig_rows[idx]);
            batch.kinds.push(ws.kinds[idx]);
            batch.touches_dom.push(ws.touches_dom[idx]);
            core::ptr::copy_nonoverlapping(a_src.add(idx * p), nrm_dst.add(fi * p), p);
            batch.rhs.push(ws.b_flat[idx]);
            let hw = ws.has_witness[idx];
            batch.has_witness.push(hw);
            if hw != 0 {
                core::ptr::copy_nonoverlapping(w_src.add(idx * p), wit_dst.add(fi * p), p);
            } else {
                core::ptr::write_bytes(wit_dst.add(fi * p), 0, p);
            }
            ws.append_copy_kinds_into(idx, &mut batch.copy_kinds);
            batch.copy_offsets.push(batch.copy_kinds.len() as u32);
        }
        batch.normals.set_len(n_kept * p);
        batch.witnesses.set_len(n_kept * p);
    }
    ws.batch = batch;
}

#[inline(always)]
pub(crate) fn check_witness_row_scalar(
    row: &[f64],
    b: f64,
    theta_w: &[f64],
    higham_g: f64,
    p_th_inf: f64,
    want_gt: bool,
) -> bool {
    let mut dot = 0.0f64;
    for j in 0..theta_w.len() {
        dot = fmadd(row[j], theta_w[j], dot);
    }
    let s = if want_gt { 1.0 } else { -1.0 };
    let fm = higham_g * (p_th_inf + dot.abs()) + 4.0e-16 * (dot.abs() + b.abs()) + 1e-300;
    let diff = s * (dot - b);
    if diff > fm {
        return true;
    }
    if diff <= -fm {
        return false;
    }
    let (dt, et) = neumaier_dot_with_err(row, theta_w);
    s * (dt - b) > et + 4.0e-16 * (dt.abs() + b.abs())
}

pub(crate) fn verify_strict_witness_ws(
    a_flat: &[f64],
    b_flat: &[f64],
    state: &[RowState],
    m: usize,
    p: usize,
    target: usize,
    theta_w: &[f64],
) -> bool {
    let p_th_inf = (p as f64) * theta_w.iter().fold(0.0f64, |a, &v| a.max(v.abs()));
    let higham_g = ((p + 3) as f64) * (0.5 * f64::EPSILON);
    if !check_witness_row_scalar(
        &a_flat[target * p..(target + 1) * p],
        b_flat[target],
        theta_w,
        higham_g,
        p_th_inf,
        true,
    ) {
        return false;
    }
    for k in 0..m {
        if k == target || state[k] == RowState::Redundant {
            continue;
        }
        if !check_witness_row_scalar(
            &a_flat[k * p..(k + 1) * p],
            b_flat[k],
            theta_w,
            higham_g,
            p_th_inf,
            false,
        ) {
            return false;
        }
    }
    true
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn certify_dual_ub_basis(
    basis_rows: &[usize],
    a_flat: &[f64],
    b_flat: &[f64],
    row_err_flat: &[f64],
    m: usize,
    p: usize,
    box_rhs: Option<(&[f64], &[f64])>,
    b_dom: f64,
    cand: usize,
    y: &[f64],
) -> Option<f64> {
    let k_len = basis_rows.len();
    if y.len() < k_len {
        return None;
    }
    const STACK_P: usize = 64;
    let mut e_s = [0.0f64; STACK_P];
    let mut ga_s = [0.0f64; STACK_P];
    let mut e_h;
    let mut ga_h;
    let (e, g_abs): (&mut [f64], &mut [f64]) = if p <= STACK_P {
        (&mut e_s[..p], &mut ga_s[..p])
    } else {
        e_h = vec![0.0; p];
        ga_h = vec![0.0; p];
        (&mut e_h, &mut ga_h)
    };
    e.copy_from_slice(&a_flat[cand * p..(cand + 1) * p]);
    for j in 0..p {
        g_abs[j] = e[j].abs();
    }
    let mut sum_yb = 0.0f64;
    let mut abs_yb = 0.0f64;
    let mut err_sum = row_err_flat[cand].max(0.0);
    for i in 0..k_len {
        let yi = y[i];
        if !yi.is_finite() {
            return None;
        }
        if yi <= 0.0 {
            continue;
        }
        let r = basis_rows[i];
        let br = if r < m {
            err_sum = fmadd(yi, row_err_flat[r].max(0.0), err_sum);
            b_flat[r]
        } else if let Some((bp, bn)) = box_rhs {
            let dim = (r - m) / 2;
            if (r - m).is_multiple_of(2) {
                bp[dim]
            } else {
                bn[dim]
            }
        } else {
            b_dom
        };
        sum_yb = fmadd(yi, br, sum_yb);
        abs_yb = fmadd(yi, br.abs(), abs_yb);
        if r < m {
            let row = &a_flat[r * p..(r + 1) * p];
            for j in 0..p {
                e[j] = fmadd(-yi, row[j], e[j]);
                g_abs[j] = fmadd(yi, row[j].abs(), g_abs[j]);
            }
        } else {
            let dim = (r - m) / 2;
            let sgn = if (r - m).is_multiple_of(2) { 1.0 } else { -1.0 };
            e[dim] = fmadd(-yi, sgn, e[dim]);
            g_abs[dim] += yi;
        }
    }
    let b_cand = b_flat[cand];
    let mut e_l1 = 0.0f64;
    let mut g_abs_sum = 0.0f64;
    for j in 0..p {
        e_l1 += e[j].abs();
        g_abs_sum += g_abs[j];
    }
    let gamma = ((k_len + 6) as f64) * f64::EPSILON;
    let eps =
        gamma * (sum_yb.abs() + abs_yb + b_cand.abs() + b_dom * (e_l1 + g_abs_sum) + err_sum + 1.0);
    let ub = (sum_yb - b_cand) + b_dom * e_l1 + err_sum + eps;
    ub.is_finite().then_some(ub)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn accept_hit_with_f64_witness_flat(
    a_flat: &[f64],
    b_flat: &[f64],
    slacks_64: &[f64],
    m: usize,
    p: usize,
    cur_theta: &[f64],
    dir_64: &[f64],
    f: usize,
    t2_lb: f64,
    r_eff: f64,
    state: &mut [RowState],
    kept: &mut Vec<usize>,
    witness_flat: &mut [f64],
    has_witness: &mut [u8],
) -> bool {
    if state[f] != RowState::Unknown {
        return false;
    }
    let (ad_f, ad_err) = neumaier_dot_with_err(&a_flat[f * p..(f + 1) * p], dir_64);
    if ad_f <= ad_err + 1e-13 {
        return false;
    }
    let t1 = slacks_64[f] / ad_f;
    if !t1.is_finite() || t1 <= 0.0 {
        return false;
    }
    let dt = if t2_lb.is_finite() {
        if t2_lb - t1 <= 1e-9 * t1.max(r_eff) {
            return false;
        }
        (0.5 * (t2_lb - t1)).min(0.5 * r_eff + 1e-4)
    } else {
        (0.5 * r_eff).clamp(1e-7, 1e-2)
    };
    let t_w = t1 + dt;
    let mut tw_s = [0.0f64; 64];
    let mut tw_h = Vec::new();
    let theta_w: &mut [f64] = if p <= 64 {
        &mut tw_s[..p]
    } else {
        tw_h.resize(p, 0.0);
        &mut tw_h
    };
    for j in 0..p {
        theta_w[j] = fmadd(t_w, dir_64[j], cur_theta[j]);
    }
    if verify_strict_witness_ws(a_flat, b_flat, state, m, p, f, theta_w) {
        state[f] = RowState::Kept;
        kept.push(f);
        witness_flat[f * p..(f + 1) * p].copy_from_slice(theta_w);
        has_witness[f] = 1;
        true
    } else {
        false
    }
}

/// Exact 2-pass `f64` Feasibility-Based Bound Tightening (FBBT) over `[-unit_cert_bnd, +unit_cert_bnd]^p`
/// using kept polyhedral rows `kept_poly[..256]`, followed by strict `< 0.0` dot-product certification
/// on the actual `a_flat[r]` of each undecided domain-box wall (handles up to `1e-12` off-axis tilt).
///
/// Returns bitmask of undecided `dom_box_side` indices (`0..2*p`) strictly proven redundant.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn fbbt_dom_box_f64(
    a_flat: &[f64],
    b_flat: &[f64],
    row_err_flat: &[f64],
    kept_poly: &[usize],
    undec_dom_rows: &[[u16; 2]],
    undec_dom_mask: u64,
    unit_cert_bnd: f64,
    m: usize,
    p: usize,
) -> u64 {
    fbbt_dom_box_f64_with_l1(
        a_flat,
        b_flat,
        row_err_flat,
        None,
        kept_poly,
        undec_dom_rows,
        undec_dom_mask,
        unit_cert_bnd,
        m,
        p,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn fbbt_dom_box_f64_with_l1(
    a_flat: &[f64],
    b_flat: &[f64],
    row_err_flat: &[f64],
    a_l1_flat: Option<&[f64]>,
    kept_poly: &[usize],
    undec_dom_rows: &[[u16; 2]],
    undec_dom_mask: u64,
    unit_cert_bnd: f64,
    m: usize,
    p: usize,
) -> u64 {
    if p == 0
        || p > MAX_P_F32
        || undec_dom_mask == 0
        || kept_poly.is_empty()
        || !unit_cert_bnd.is_finite()
        || unit_cert_bnd <= 0.0
        || undec_dom_rows.len() < p
    {
        return 0;
    }

    let n_rows = kept_poly.len().min(256);
    let mut max_span = 2.0 * unit_cert_bnd;
    // Fast O(n_kept) pass-0 screen using precomputed `||a_r||_1`: on symmetric `[-B, B]^p`,
    // `min_all = -B * ||a_r||_1`, so if `b_eff + B * ||a_r||_1 >= 2B` for every row, no bound can tighten.
    if let Some(a_l1) = a_l1_flat {
        let mut any_cand = false;
        for &r in &kept_poly[..n_rows] {
            if r < m {
                let b_r = b_flat[r];
                let err_r = row_err_flat[r];
                let l1_r = a_l1[r];
                if b_r.is_finite()
                    && err_r.is_finite()
                    && l1_r.is_finite()
                    && b_r + err_r.max(0.0) + unit_cert_bnd * l1_r < max_span
                {
                    any_cand = true;
                    break;
                }
            }
        }
        if !any_cand {
            return 0;
        }
    }

    let mut lo = [-unit_cert_bnd; MAX_P_F32];
    let mut hi = [unit_cert_bnd; MAX_P_F32];
    let mut t_min = [0.0f64; MAX_P_F32];
    let gamma = ((p + 8) as f64) * f64::EPSILON;
    let mut any_tightened = false;

    for _pass in 0..2 {
        let mut changed = false;
        for &r in &kept_poly[..n_rows] {
            if r >= m {
                continue;
            }
            let b_r = b_flat[r];
            let err_r = row_err_flat[r];
            if !b_r.is_finite() || !err_r.is_finite() {
                continue;
            }
            let err_pos = err_r.max(0.0);
            let b_eff = b_r + err_pos;
            if !any_tightened {
                if let Some(a_l1) = a_l1_flat {
                    let l1_r = a_l1[r];
                    if !l1_r.is_finite() || b_eff + unit_cert_bnd * l1_r >= max_span {
                        continue;
                    }
                }
            }
            let row = &a_flat[r * p..(r + 1) * p];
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
            let slack_box = (b_eff - min_all) + rhs_err;
            // Unit-normalized `|a_k| <= 1.0` => if `slack_box >= max_span`, no coordinate can tighten.
            if !slack_box.is_finite() || slack_box >= max_span {
                continue;
            }
            for k in 0..p {
                let ak = row[k];
                let abs_ak = ak.abs();
                if abs_ak <= 1e-12 || abs_ak * (hi[k] - lo[k]) <= slack_box {
                    continue;
                }
                let rhs_k = b_eff - (min_all - t_min[k]);
                if ak > 0.0 {
                    let raw_ub = (rhs_k + rhs_err) / ak;
                    let new_hi = raw_ub + 4.0 * f64::EPSILON * (raw_ub.abs() + 1.0);
                    if new_hi.is_finite() && new_hi < hi[k] {
                        if new_hi < lo[k] {
                            return 0;
                        }
                        hi[k] = new_hi;
                        changed = true;
                        any_tightened = true;
                    }
                } else {
                    let raw_lb = (rhs_k + rhs_err) / ak;
                    let new_lo = raw_lb - 4.0 * f64::EPSILON * (raw_lb.abs() + 1.0);
                    if new_lo.is_finite() && new_lo > lo[k] {
                        if new_lo > hi[k] {
                            return 0;
                        }
                        lo[k] = new_lo;
                        changed = true;
                        any_tightened = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
        max_span = 0.0;
        for j in 0..p {
            let sp = hi[j] - lo[j];
            if sp > max_span {
                max_span = sp;
            }
        }
    }
    if !any_tightened {
        return 0;
    }

    let mut killed_mask = 0u64;
    let mut rem = undec_dom_mask;
    while rem != 0 {
        let side = rem.trailing_zeros() as usize;
        rem &= rem - 1;
        let dim = side >> 1;
        if dim >= p {
            continue;
        }
        let cand = undec_dom_rows[dim][side & 1] as usize;
        if cand >= m {
            continue;
        }
        let b_c = b_flat[cand];
        let err_c = row_err_flat[cand];
        if !b_c.is_finite() || !err_c.is_finite() {
            continue;
        }
        let err_pos = err_c.max(0.0);
        let a_c = &a_flat[cand * p..(cand + 1) * p];
        let mut ub_dot = 0.0f64;
        let mut abs_dot = 0.0f64;
        for j in 0..p {
            let aj = a_c[j];
            let tj = if aj >= 0.0 { aj * hi[j] } else { aj * lo[j] };
            ub_dot += tj;
            abs_dot += tj.abs();
        }
        let margin = gamma * (abs_dot + b_c.abs() + err_pos + 1.0) + err_pos;
        let diff = (ub_dot + margin) - b_c;
        if diff.is_finite() && diff < 0.0 {
            killed_mask |= 1u64 << side;
        }
    }
    killed_mask
}
