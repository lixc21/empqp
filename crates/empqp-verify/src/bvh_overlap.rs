//! Three-way interval-splitting `k`-DOP BVH, spatial-ordered H-rep arena, LPT Dual-Tree traversal,
//! and 5-layer zero-trust pairwise region overlap auditor.
//!
//! # Architectural Boundary
//! Certifies that no two critical regions in a convex [`ExplicitSolution`] overlap with
//! full-dimensional intersection radius exceeding `r_thresh = max(1e-7, 1e-5 * min(r1, r2))` on
//! `free_dims`, while offering `O(log N)` zero-allocation point-location queries
//! (`OverlapBvh::query_point`) shared with [`crate::gap_audit`].
//!
//! # Zero-Trust Invariants
//! - Never uses `active_set` or Stage 3 KKT to skip overlap checks; all separation certificates are
//!   derived strictly from independent normalized H-rep geometry.
//! - Every outer bound (`f32` outward-rounded node/region slabs, 3-way `(S_-, S_+)` split gap
//!   `<= 2.01e-8 < 1e-7`, 2-row antiparallel/optimal-`lambda` Farkas bounds, conservative Point-FBBT
//!   and temporary-copy Center-FBBT, unperturbed dual Simplex certification, compact `f32` LP)
//!   preserves the one-sided conservative outer-enclosure invariant (zero false negatives).
//! - Any suspected overlap is verified on the complete unpruned H-rep before recording an error.

use std::cmp::Ordering as CmpOrdering;
use std::collections::{BinaryHeap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use empqp_core::cpu::fmadd;
#[cfg(target_arch = "x86_64")]
use empqp_core::cpu::CpuTier;
pub(crate) use empqp_core::eft::{f64_to_f32_down, f64_to_f32_up};
use empqp_core::lp::{
    solve_chebyshev_ball_lp, ChebStatus, DualSimplexLp, StackDualSimplex64, StackLpOutcome,
    STACK_LP_MAX_D,
};
use empqp_core::lp_f32::{solve_chebyshev_ball_lp_fast_opts, ChebLpScratch};
use empqp_core::lp_stack::{DualSimplex32Out, STACK_LP32_MAX_D};
use empqp_core::types::{ExplicitSolution, MpqpRaw};

use crate::cheb_lp32::{FastChebSimplex32, FAST_LP32_MAX_M};
use crate::geometry::{
    normalized_law_diff, normalized_law_diff_with_scale, proj_dir_coord, NormalizedRegion,
    RawNormDomain,
};
use crate::slab_cert::{
    select_dominant_slab_dirs, solve_small_linear_f64, tighten_region_aabb_certified,
    tighten_region_with_slabs, SlabTightenScratch, MAX_AXIS_D, MAX_EXT_D,
};
use crate::structural::eval_law_eft;
use crate::types::{merge_accs_into_report, LocalVerifyAcc, VerifyConfig, VerifyReport};

/// Half-margin for 3-way interval splitting (`S_- = {hi <= b + SPLIT_EPS}`, `S_+ = {lo >= b - SPLIT_EPS}`).
/// Any `(S_-, S_+)` pair has slab intersection width `<= 4e-8`, so ball radius `<= 2.01e-8 < 1e-7 <= r_thresh`.
const SPLIT_EPS: f64 = 2.0e-8;
const MAX_THREE_WAY_DEPTH: usize = 48;
const _: () = assert!(1 + 2 * MAX_THREE_WAY_DEPTH + 32 <= 256);
const LEAF_MAX_REGIONS: usize = 8;
const DOM_ROW_BIT: u32 = 0x8000_0000;

#[inline]
fn adaptive_k_max(pf: usize) -> usize {
    let target = if pf <= 4 {
        20
    } else if pf <= 6 {
        38
    } else if pf <= 11 {
        44
    } else {
        40
    };
    MAX_EXT_D.saturating_sub(pf).min(target)
}

fn collect_reg_radii(regions: &[NormalizedRegion]) -> Vec<f64> {
    regions
        .iter()
        .map(|reg| {
            if reg.cheb_lp.status == ChebStatus::Optimal {
                let r = reg.cheb_lp.r_lower_64;
                if r.is_finite() && r > 0.0 {
                    r
                } else {
                    0.0
                }
            } else {
                0.0
            }
        })
        .collect()
}

/// Compact 32-byte BVH node supporting 3-way disjoint interval splits `(S_-, S_+, S_0)` and 2-way fallback.
struct OverlapBvhNode {
    min_r: f64,
    left: u32,
    right: u32,
    mid: u32,
    leaf_start: u32,
    leaf_end: u32,
    split_d: u8,
    disjoint_lr: bool,
}

impl OverlapBvhNode {
    #[inline]
    fn is_leaf(&self) -> bool {
        self.left == u32::MAX
    }

    #[inline]
    fn count(&self) -> usize {
        (self.leaf_end - self.leaf_start) as usize
    }
}

/// Three-way interval-splitting flat `k`-DOP BVH with outward-rounded `f32` node bounds and exact `f64` leaf bounds.
pub(crate) struct OverlapBvh {
    free_dims: Vec<usize>,
    slab_dirs: Vec<[f64; MAX_EXT_D]>,
    d_ext: usize,
    use_free_proj: bool,
    reg_lo: Vec<f64>,
    reg_hi: Vec<f64>,
    nodes: Vec<OverlapBvhNode>,
    node_lo_f32: Vec<f32>,
    node_hi_f32: Vec<f32>,
    order: Vec<usize>,
}

impl OverlapBvh {
    pub(crate) fn build(dom: &RawNormDomain, regions: &[NormalizedRegion]) -> Self {
        let (nr, p, p_free) = (regions.len(), dom.p, dom.free_dims.len());
        let use_free_proj = p_free >= 1;
        let d_ext = if use_free_proj { p_free } else { p.max(1) };
        let (mut reg_lo, mut reg_hi) = (vec![0.0f64; nr * d_ext], vec![0.0f64; nr * d_ext]);
        for (r, reg) in regions.iter().enumerate() {
            let base = r * d_ext;
            if use_free_proj {
                for (k, &fj) in dom.free_dims.iter().enumerate() {
                    reg_lo[base + k] = reg.aabb_lo[fj];
                    reg_hi[base + k] = reg.aabb_hi[fj];
                }
            } else if p > 0 {
                reg_lo[base..base + p].copy_from_slice(&reg.aabb_lo);
                reg_hi[base..base + p].copy_from_slice(&reg.aabb_hi);
            }
        }
        let reg_r = collect_reg_radii(regions);
        Self::from_ext_bounds(
            dom,
            regions,
            Vec::new(),
            d_ext,
            use_free_proj,
            reg_lo,
            reg_hi,
            &reg_r,
            1,
        )
        .0
    }

    pub(crate) fn build_with_certified_slabs(
        dom: &RawNormDomain,
        regions: &mut [NormalizedRegion],
        lp_tightened: &mut [bool],
        deadline: Option<Instant>,
        lp_fb: &mut DualSimplexLp,
    ) -> Self {
        let (nr, p_free) = (regions.len(), dom.free_dims.len());
        if !(2..=MAX_AXIS_D).contains(&p_free) || nr == 0 {
            for (ri, reg_m) in regions.iter_mut().enumerate() {
                if !lp_tightened[ri] {
                    lp_tightened[ri] = true;
                    tighten_region_aabb_certified(dom, reg_m, deadline, lp_fb);
                }
                if (ri & 63) == 0 && deadline.is_some_and(|dl| Instant::now() >= dl) {
                    break;
                }
            }
            return Self::build(dom, regions);
        }
        let k_max = adaptive_k_max(p_free);
        let slab_dirs = select_dominant_slab_dirs(dom, regions, k_max);
        let (d_ext, mut scratch) = (p_free + slab_dirs.len(), SlabTightenScratch::default());
        let (mut reg_lo, mut reg_hi) = (vec![0.0f64; nr * d_ext], vec![0.0f64; nr * d_ext]);
        let mut timed_out = false;
        for (ri, reg_m) in regions.iter_mut().enumerate() {
            if !timed_out && (ri & 63) == 0 && deadline.is_some_and(|dl| Instant::now() >= dl) {
                timed_out = true;
            }
            let do_lp = !timed_out;
            if do_lp {
                lp_tightened[ri] = true;
            }
            tighten_region_with_slabs(
                dom,
                reg_m,
                &slab_dirs,
                do_lp,
                deadline,
                lp_fb,
                &mut scratch,
                &mut reg_lo[ri * d_ext..(ri + 1) * d_ext],
                &mut reg_hi[ri * d_ext..(ri + 1) * d_ext],
            );
        }
        let reg_r = collect_reg_radii(regions);
        Self::from_ext_bounds(
            dom, regions, slab_dirs, d_ext, true, reg_lo, reg_hi, &reg_r, 1,
        )
        .0
    }

    pub(crate) fn build_with_certified_slabs_par(
        dom: &RawNormDomain,
        regions: &mut [NormalizedRegion],
        lp_tightened: &mut [bool],
        eff_threads: usize,
        deadline: Option<Instant>,
    ) -> (Self, bool) {
        let (nr, p_free) = (regions.len(), dom.free_dims.len());
        if eff_threads <= 1 || nr < 64 {
            let mut lp_fb = DualSimplexLp::empty();
            return (
                Self::build_with_certified_slabs(dom, regions, lp_tightened, deadline, &mut lp_fb),
                false,
            );
        }
        let chunk = (nr / (eff_threads * 4)).clamp(16, 512);
        if !(2..=MAX_AXIS_D).contains(&p_free) {
            let mut worker_panicked = false;
            if p_free > 0 {
                let work_items: VecDeque<(&mut [NormalizedRegion], &mut [bool])> = regions
                    .chunks_mut(chunk)
                    .zip(lp_tightened.chunks_mut(chunk))
                    .collect();
                let n_workers = eff_threads.min(work_items.len()).max(1);
                let queue = Mutex::new(work_items);
                let timed_out = AtomicBool::new(false);
                let queue_ref = &queue;
                let timed_out_ref = &timed_out;
                worker_panicked = std::thread::scope(|scope| {
                    let run_worker = || {
                        let mut lp_fb = DualSimplexLp::empty();
                        loop {
                            if timed_out_ref.load(Ordering::Relaxed) {
                                break;
                            }
                            let item = {
                                let mut q = queue_ref
                                    .lock()
                                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                                q.pop_front()
                            };
                            let Some((reg_c, tight_c)) = item else {
                                break;
                            };
                            for (local_i, reg_m) in reg_c.iter_mut().enumerate() {
                                if (local_i & 63) == 0 {
                                    if timed_out_ref.load(Ordering::Relaxed) {
                                        break;
                                    }
                                    if deadline.is_some_and(|dl| Instant::now() >= dl) {
                                        timed_out_ref.store(true, Ordering::Relaxed);
                                        break;
                                    }
                                }
                                if !tight_c[local_i] {
                                    tight_c[local_i] = true;
                                    tighten_region_aabb_certified(dom, reg_m, deadline, &mut lp_fb);
                                }
                            }
                        }
                    };
                    let mut handles = Vec::with_capacity(n_workers);
                    for _ in 0..n_workers {
                        if let Ok(h) = std::thread::Builder::new()
                            .stack_size(8 * 1024 * 1024)
                            .spawn_scoped(scope, run_worker)
                        {
                            handles.push(h);
                        }
                    }
                    if handles.is_empty() {
                        run_worker();
                    }
                    let mut panicked = false;
                    for h in handles {
                        if h.join().is_err() {
                            panicked = true;
                        }
                    }
                    panicked
                });
            }
            return (Self::build(dom, regions), worker_panicked);
        }

        let k_max = adaptive_k_max(p_free);
        let slab_dirs = select_dominant_slab_dirs(dom, regions, k_max);
        let d_ext = p_free + slab_dirs.len();
        let (mut reg_lo, mut reg_hi) = (vec![0.0f64; nr * d_ext], vec![0.0f64; nr * d_ext]);
        let worker_panicked = {
            let work_items: VecDeque<(
                &mut [NormalizedRegion],
                &mut [bool],
                &mut [f64],
                &mut [f64],
            )> = regions
                .chunks_mut(chunk)
                .zip(lp_tightened.chunks_mut(chunk))
                .zip(reg_lo.chunks_mut(chunk * d_ext))
                .zip(reg_hi.chunks_mut(chunk * d_ext))
                .map(|(((rc, tc), loc), hic)| (rc, tc, loc, hic))
                .collect();
            let n_workers = eff_threads.min(work_items.len()).max(1);
            let queue = Mutex::new(work_items);
            let timed_out = AtomicBool::new(false);
            let slab_dirs_ref = &slab_dirs;
            let queue_ref = &queue;
            let timed_out_ref = &timed_out;
            std::thread::scope(|scope| {
                let run_worker = || {
                    let mut lp_fb = DualSimplexLp::empty();
                    let mut scratch = SlabTightenScratch::default();
                    loop {
                        let item = {
                            let mut q = queue_ref
                                .lock()
                                .unwrap_or_else(|poisoned| poisoned.into_inner());
                            q.pop_front()
                        };
                        let Some((reg_c, tight_c, lo_c, hi_c)) = item else {
                            break;
                        };
                        for (local_i, reg_m) in reg_c.iter_mut().enumerate() {
                            let is_to = if (local_i & 63) == 0 {
                                if timed_out_ref.load(Ordering::Relaxed) {
                                    true
                                } else if deadline.is_some_and(|dl| Instant::now() >= dl) {
                                    timed_out_ref.store(true, Ordering::Relaxed);
                                    true
                                } else {
                                    false
                                }
                            } else {
                                timed_out_ref.load(Ordering::Relaxed)
                            };
                            let do_lp = !is_to;
                            if do_lp {
                                tight_c[local_i] = true;
                            }
                            tighten_region_with_slabs(
                                dom,
                                reg_m,
                                slab_dirs_ref,
                                do_lp,
                                deadline,
                                &mut lp_fb,
                                &mut scratch,
                                &mut lo_c[local_i * d_ext..(local_i + 1) * d_ext],
                                &mut hi_c[local_i * d_ext..(local_i + 1) * d_ext],
                            );
                        }
                    }
                };
                let mut handles = Vec::with_capacity(n_workers);
                for _ in 0..n_workers {
                    if let Ok(h) = std::thread::Builder::new()
                        .stack_size(8 * 1024 * 1024)
                        .spawn_scoped(scope, run_worker)
                    {
                        handles.push(h);
                    }
                }
                if handles.is_empty() {
                    run_worker();
                }
                let mut panicked = false;
                for h in handles {
                    if h.join().is_err() {
                        panicked = true;
                    }
                }
                panicked
            })
        };

        let reg_r = collect_reg_radii(regions);
        let (bvh, bvh_panicked) = Self::from_ext_bounds(
            dom,
            regions,
            slab_dirs,
            d_ext,
            true,
            reg_lo,
            reg_hi,
            &reg_r,
            eff_threads,
        );
        (bvh, worker_panicked || bvh_panicked)
    }

    #[allow(clippy::too_many_arguments)]
    fn from_ext_bounds(
        dom: &RawNormDomain,
        regions: &[NormalizedRegion],
        slab_dirs: Vec<[f64; MAX_EXT_D]>,
        d_ext: usize,
        use_free_proj: bool,
        reg_lo: Vec<f64>,
        reg_hi: Vec<f64>,
        reg_r: &[f64],
        eff_threads: usize,
    ) -> (Self, bool) {
        let nr = regions.len();
        let mut order: Vec<usize> = (0..nr).collect();
        let est = (nr / 4).max(8) * 3;
        let (mut nodes, mut node_lo_f32, mut node_hi_f32) = (
            Vec::with_capacity(est),
            Vec::with_capacity(est * d_ext),
            Vec::with_capacity(est * d_ext),
        );
        let mut panicked = false;
        if nr > 0 {
            if eff_threads > 1 && nr >= 8192 {
                panicked = build_overlap_bvh_par(
                    &mut nodes,
                    &mut node_lo_f32,
                    &mut node_hi_f32,
                    &mut order,
                    &reg_lo,
                    &reg_hi,
                    reg_r,
                    d_ext,
                    eff_threads,
                );
            } else {
                let (mut cur_lo, mut cur_hi) = (vec![0.0f64; d_ext], vec![0.0f64; d_ext]);
                let (mut hi_buf, mut lo_buf) = (Vec::with_capacity(128), Vec::with_capacity(128));
                let mut no_pending = Vec::new();
                build_overlap_bvh(
                    &mut nodes,
                    &mut node_lo_f32,
                    &mut node_hi_f32,
                    &mut order,
                    0,
                    &reg_lo,
                    &reg_hi,
                    reg_r,
                    d_ext,
                    0,
                    &mut cur_lo,
                    &mut cur_hi,
                    &mut hi_buf,
                    &mut lo_buf,
                    0,
                    &mut no_pending,
                );
            }
        }
        (
            Self {
                free_dims: dom.free_dims.clone(),
                slab_dirs,
                d_ext,
                use_free_proj,
                reg_lo,
                reg_hi,
                nodes,
                node_lo_f32,
                node_hi_f32,
                order,
            },
            panicked,
        )
    }

    #[inline]
    #[cfg(test)]
    pub(crate) fn num_slab_dirs(&self) -> usize {
        self.slab_dirs.len()
    }

    #[inline]
    #[cfg(test)]
    pub(crate) fn has_three_way_nodes(&self) -> bool {
        self.nodes.iter().any(|n| n.disjoint_lr)
    }

    /// Shared $O(\log N)$ point-location visitor over 3-way `(left, right, mid)` nodes using
    /// outward-rounded `f32` internal bounds (AVX2/scalar) and exact `f64` leaf slab bounds.
    /// Stops immediately when `on_hit(ri)` returns `true`.
    #[inline]
    fn visit_point_hits<F>(&self, theta_norm: &[f64], slack_tol: f64, mut on_hit: F)
    where
        F: FnMut(usize) -> bool,
    {
        if self.nodes.is_empty() {
            return;
        }
        let (d_ext, slack_ext) = (self.d_ext, slack_tol * 1.001 + 1e-11);
        let mut pt_stack = [0.0f64; MAX_EXT_D];
        let pt_heap: Vec<f64>;
        let pt: &[f64] = if self.use_free_proj {
            let pf = self.free_dims.len();
            if d_ext <= MAX_EXT_D {
                for (k, &fj) in self.free_dims.iter().enumerate() {
                    pt_stack[k] = theta_norm[fj];
                }
                for (m, v) in self.slab_dirs.iter().enumerate() {
                    pt_stack[pf + m] = (0..pf).fold(0.0f64, |s, k| fmadd(v[k], pt_stack[k], s));
                }
                &pt_stack[..d_ext]
            } else {
                debug_assert!(self.slab_dirs.is_empty() && d_ext == pf);
                pt_heap = self.free_dims.iter().map(|&fj| theta_norm[fj]).collect();
                &pt_heap[..d_ext]
            }
        } else if !theta_norm.is_empty() {
            theta_norm
        } else {
            &pt_stack[..1]
        };
        let mut pt_lo32 = [0.0f32; MAX_EXT_D];
        let mut pt_hi32 = [0.0f32; MAX_EXT_D];
        let use_f32_pt = d_ext <= MAX_EXT_D;
        if use_f32_pt {
            for (d, &pd) in pt.iter().enumerate() {
                pt_lo32[d] = f64_to_f32_down(pd - slack_ext);
                pt_hi32[d] = f64_to_f32_up(pd + slack_ext);
            }
        }

        let (mut stack, mut sp) = ([0usize; 256], 1usize);
        while sp > 0 {
            sp -= 1;
            let ni = stack[sp];
            let (node, base) = (&self.nodes[ni], ni * d_ext);
            let inside = if use_f32_pt {
                point_in_node_f32(
                    &pt_lo32[..d_ext],
                    &pt_hi32[..d_ext],
                    &self.node_lo_f32[base..base + d_ext],
                    &self.node_hi_f32[base..base + d_ext],
                )
            } else {
                let mut ok = true;
                for (d, &pd) in pt.iter().enumerate() {
                    let lo = (self.node_lo_f32[base + d] as f64) - slack_ext;
                    let hi = (self.node_hi_f32[base + d] as f64) + slack_ext;
                    if pd < lo || pd > hi {
                        ok = false;
                        break;
                    }
                }
                ok
            };
            if !inside {
                continue;
            }
            if node.is_leaf() {
                for &ri in &self.order[node.leaf_start as usize..node.leaf_end as usize] {
                    let rb = ri * d_ext;
                    let mut r_in = true;
                    for (d, &pd) in pt.iter().enumerate() {
                        if pd < self.reg_lo[rb + d] - slack_ext
                            || pd > self.reg_hi[rb + d] + slack_ext
                        {
                            r_in = false;
                            break;
                        }
                    }
                    if r_in && on_hit(ri) {
                        return;
                    }
                }
            } else {
                let need = if node.mid != u32::MAX { 3 } else { 2 };
                debug_assert!(sp + need <= stack.len());
                if sp + need <= stack.len() {
                    if node.mid != u32::MAX {
                        stack[sp] = node.mid as usize;
                        sp += 1;
                    }
                    stack[sp] = node.right as usize;
                    stack[sp + 1] = node.left as usize;
                    sp += 2;
                }
            }
        }
    }

    /// Zero-allocation $O(\log N)$ point query collecting all region indices whose certified slab box contains `theta_norm`.
    pub(crate) fn query_point(&self, theta_norm: &[f64], slack_tol: f64, out: &mut Vec<usize>) {
        out.clear();
        self.visit_point_hits(theta_norm, slack_tol, |ri| {
            out.push(ri);
            false
        });
    }

    /// Early-exit $O(\log N)$ coverage query returning immediately on the first region whose exact
    /// H-rep (or inscribed ball) contains `theta_norm` within `tol`, avoiding full-tree enumeration.
    pub(crate) fn find_covering_region(
        &self,
        regions: &[NormalizedRegion],
        theta_norm: &[f64],
        tol: f64,
        prefer_other_than: Option<usize>,
    ) -> Option<usize> {
        let mut found: Option<usize> = None;
        let mut fallback_self: Option<usize> = None;
        self.visit_point_hits(theta_norm, tol, |ri| {
            let reg = &regions[ri];
            let r_lo = reg.cheb_lp.r_lower_64;
            let covered = (r_lo > 0.0 && {
                let d2 =
                    theta_norm
                        .iter()
                        .zip(reg.cheb_lp.center.iter())
                        .fold(0.0f64, |s, (&x, &y)| {
                            let d = x - y;
                            fmadd(d, d, s)
                        });
                d2 <= (r_lo + tol) * (r_lo + tol)
            }) || reg.contains_point_within(theta_norm, tol);
            if !covered {
                return false;
            }
            if prefer_other_than == Some(ri) {
                fallback_self = Some(ri);
                false
            } else {
                found = Some(ri);
                true
            }
        });
        found.or(fallback_self)
    }

    #[inline]
    fn pair_passes_slabs(&self, r1: usize, r2: usize, min_diam: f64) -> bool {
        let d = self.d_ext;
        slabs_overlap_f64(
            &self.reg_lo[r1 * d..(r1 + 1) * d],
            &self.reg_hi[r1 * d..(r1 + 1) * d],
            &self.reg_lo[r2 * d..(r2 + 1) * d],
            &self.reg_hi[r2 * d..(r2 + 1) * d],
            min_diam,
        )
    }
}

#[inline]
fn slabs_overlap_f64(lo1: &[f64], hi1: &[f64], lo2: &[f64], hi2: &[f64], min_diam: f64) -> bool {
    for d in 0..lo1.len() {
        if hi2[d] - lo1[d] <= min_diam || hi1[d] - lo2[d] <= min_diam {
            return false;
        }
    }
    true
}

#[inline]
fn point_in_node_f32(pt_lo: &[f32], pt_hi: &[f32], n_lo: &[f32], n_hi: &[f32]) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if pt_lo.len() >= 8 && CpuTier::active() >= CpuTier::Avx2Fma {
            return unsafe { point_in_node_f32_avx2(pt_lo, pt_hi, n_lo, n_hi) };
        }
    }
    for d in 0..pt_lo.len() {
        if n_hi[d] < pt_lo[d] || n_lo[d] > pt_hi[d] {
            return false;
        }
    }
    true
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn point_in_node_f32_avx2(pt_lo: &[f32], pt_hi: &[f32], n_lo: &[f32], n_hi: &[f32]) -> bool {
    use std::arch::x86_64::*;
    let len = pt_lo.len();
    debug_assert_eq!(pt_hi.len(), len);
    debug_assert_eq!(n_lo.len(), len);
    debug_assert_eq!(n_hi.len(), len);
    let mut d = 0usize;
    let (pl, ph, nl, nh) = (pt_lo.as_ptr(), pt_hi.as_ptr(), n_lo.as_ptr(), n_hi.as_ptr());
    while d + 8 <= len {
        let vlo = _mm256_loadu_ps(pl.add(d));
        let vhi = _mm256_loadu_ps(ph.add(d));
        let bn_lo = _mm256_loadu_ps(nl.add(d));
        let bn_hi = _mm256_loadu_ps(nh.add(d));
        let out_hi = _mm256_cmp_ps::<_CMP_LT_OQ>(bn_hi, vlo);
        let out_lo = _mm256_cmp_ps::<_CMP_GT_OQ>(bn_lo, vhi);
        if _mm256_movemask_ps(_mm256_or_ps(out_hi, out_lo)) != 0 {
            return false;
        }
        d += 8;
    }
    while d < len {
        if *nh.add(d) < *pl.add(d) || *nl.add(d) > *ph.add(d) {
            return false;
        }
        d += 1;
    }
    true
}

/// Conservative `f32` outer-box overlap test with dual AVX2 / exact `f64`-promoted scalar paths.
///
/// By IEEE-754 binary32 correct rounding (`|fl32(a - b) - (a - b)| <= 2^-24 |a - b| + 2^-149`),
/// comparing `fl32(hi2 - lo1) <= thresh32` with `thresh32 = f64_to_f32_down(min_diam_safe*(1 - 1e-6) - 1e-13)`
/// strictly implies `(hi2 as f64) - (lo1 as f64) <= min_diam_safe` (zero false negatives; ordered
/// `_CMP_LE_OQ` returns false on `NaN`).
#[inline]
fn slabs_overlap_f32(
    lo1: &[f32],
    hi1: &[f32],
    lo2: &[f32],
    hi2: &[f32],
    min_diam_safe: f64,
    first_d: usize,
) -> bool {
    let d_ext = lo1.len();
    if first_d < d_ext
        && ((hi2[first_d] as f64) - (lo1[first_d] as f64) <= min_diam_safe
            || (hi1[first_d] as f64) - (lo2[first_d] as f64) <= min_diam_safe)
    {
        return false;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if d_ext >= 8 && CpuTier::active() >= CpuTier::Avx2Fma {
            let thresh32 = f64_to_f32_down((min_diam_safe * (1.0 - 1e-6) - 1e-13).max(0.0));
            return unsafe { slabs_overlap_f32_avx2(lo1, hi1, lo2, hi2, thresh32, min_diam_safe) };
        }
    }
    for d in 0..d_ext {
        if d == first_d {
            continue;
        }
        if (hi2[d] as f64) - (lo1[d] as f64) <= min_diam_safe
            || (hi1[d] as f64) - (lo2[d] as f64) <= min_diam_safe
        {
            return false;
        }
    }
    true
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn slabs_overlap_f32_avx2(
    lo1: &[f32],
    hi1: &[f32],
    lo2: &[f32],
    hi2: &[f32],
    thresh32: f32,
    min_diam_safe: f64,
) -> bool {
    use std::arch::x86_64::*;
    let d_ext = lo1.len();
    debug_assert_eq!(hi1.len(), d_ext);
    debug_assert_eq!(lo2.len(), d_ext);
    debug_assert_eq!(hi2.len(), d_ext);
    let tv = _mm256_set1_ps(thresh32);
    let (p_lo1, p_hi1, p_lo2, p_hi2) = (lo1.as_ptr(), hi1.as_ptr(), lo2.as_ptr(), hi2.as_ptr());
    let mut d = 0usize;
    while d + 8 <= d_ext {
        let l1 = _mm256_loadu_ps(p_lo1.add(d));
        let h1 = _mm256_loadu_ps(p_hi1.add(d));
        let l2 = _mm256_loadu_ps(p_lo2.add(d));
        let h2 = _mm256_loadu_ps(p_hi2.add(d));
        let c1 = _mm256_cmp_ps::<_CMP_LE_OQ>(_mm256_sub_ps(h2, l1), tv);
        let c2 = _mm256_cmp_ps::<_CMP_LE_OQ>(_mm256_sub_ps(h1, l2), tv);
        if _mm256_movemask_ps(_mm256_or_ps(c1, c2)) != 0 {
            return false;
        }
        d += 8;
    }
    while d < d_ext {
        if (*p_hi2.add(d) as f64) - (*p_lo1.add(d) as f64) <= min_diam_safe
            || (*p_hi1.add(d) as f64) - (*p_lo2.add(d) as f64) <= min_diam_safe
        {
            return false;
        }
        d += 1;
    }
    true
}

#[inline]
fn min_diam_safe_for_radii(r1_min: f64, r2_min: f64) -> f64 {
    let min_r = r1_min.min(r2_min).max(0.0);
    let min_diam = 2.0 * 1e-7_f64.max(1e-5 * min_r);
    (min_diam * (1.0 - 1e-12) - 1e-14).max(0.0)
}

struct BvhSubTask<'a> {
    parent: usize,
    slot: u8,
    offset: usize,
    slice: &'a mut [usize],
    depth: usize,
}

#[allow(clippy::too_many_arguments)]
fn build_overlap_bvh<'a>(
    nodes: &mut Vec<OverlapBvhNode>,
    node_lo_f32: &mut Vec<f32>,
    node_hi_f32: &mut Vec<f32>,
    order: &'a mut [usize],
    offset: usize,
    reg_lo: &[f64],
    reg_hi: &[f64],
    reg_r: &[f64],
    d_ext: usize,
    depth: usize,
    cur_lo: &mut [f64],
    cur_hi: &mut [f64],
    hi_buf: &mut Vec<f64>,
    lo_buf: &mut Vec<f64>,
    stop_size: usize,
    pending: &mut Vec<BvhSubTask<'a>>,
) -> usize {
    let node_idx = nodes.len();
    let m = order.len();
    cur_lo[..d_ext].fill(f64::INFINITY);
    cur_hi[..d_ext].fill(f64::NEG_INFINITY);
    let mut min_r = f64::INFINITY;
    for &r in order.iter() {
        min_r = min_r.min(reg_r[r]);
        let rb = r * d_ext;
        for d in 0..d_ext {
            let rl = reg_lo[rb + d];
            let rh = reg_hi[rb + d];
            if rl < cur_lo[d] || rl.is_nan() {
                cur_lo[d] = rl;
            }
            if rh > cur_hi[d] || rh.is_nan() {
                cur_hi[d] = rh;
            }
        }
    }
    if !min_r.is_finite() {
        min_r = 0.0;
    }
    for d in 0..d_ext {
        node_lo_f32.push(f64_to_f32_down(cur_lo[d]));
        node_hi_f32.push(f64_to_f32_up(cur_hi[d]));
    }

    if m <= LEAF_MAX_REGIONS {
        nodes.push(OverlapBvhNode {
            min_r,
            left: u32::MAX,
            right: u32::MAX,
            mid: u32::MAX,
            leaf_start: offset as u32,
            leaf_end: (offset + m) as u32,
            split_d: 0,
            disjoint_lr: false,
        });
        return node_idx;
    }

    let stride = (m / 128).max(1);
    let n_sample = m.div_ceil(stride);

    // Exact-endpoint 3-way interval sweep `(S_-, S_+, S_0)` maximizing eliminated pairs `n_- * n_+`.
    if depth < MAX_THREE_WAY_DEPTH {
        let (mut best_score, mut best_d, mut best_b) = (0u64, 0usize, 0.0f64);
        for d in 0..d_ext {
            let span = cur_hi[d] - cur_lo[d];
            if !span.is_finite() || span <= 1e-12 {
                continue;
            }
            hi_buf.clear();
            lo_buf.clear();
            for idx in (0..m).step_by(stride) {
                let rb = order[idx] * d_ext + d;
                let (rlo, rhi) = (reg_lo[rb], reg_hi[rb]);
                if rhi.is_finite() {
                    hi_buf.push(rhi);
                }
                if rlo.is_finite() {
                    lo_buf.push(rlo);
                }
            }
            if hi_buf.is_empty() || lo_buf.is_empty() {
                continue;
            }
            hi_buf.sort_unstable_by(f64::total_cmp);
            lo_buf.sort_unstable_by(f64::total_cmp);
            let (nh, nl) = (hi_buf.len(), lo_buf.len());
            let (mut p_hi, mut p_lo, mut i) = (0usize, 0usize, 0usize);
            while i < nh {
                let b = hi_buf[i];
                let hi_lim = b + SPLIT_EPS;
                let lo_lim = b - SPLIT_EPS;
                while p_hi < nh && hi_buf[p_hi] <= hi_lim {
                    p_hi += 1;
                }
                while p_lo < nl && lo_buf[p_lo] < lo_lim {
                    p_lo += 1;
                }
                let nm = p_hi as u64;
                let np = ((nl - p_lo) as u64).min((n_sample as u64).saturating_sub(nm));
                let score = nm * np;
                if score > best_score {
                    best_score = score;
                    best_d = d;
                    best_b = if p_lo < nl && lo_buf[p_lo] > b {
                        0.5 * (b + lo_buf[p_lo])
                    } else {
                        b
                    };
                }
                i += 1;
                while i < nh && hi_buf[i] <= b + 1e-12 {
                    i += 1;
                }
            }
        }

        if (best_score as f64) >= 0.02 * (n_sample as f64) * (n_sample as f64) {
            let hi_cut = best_b + SPLIT_EPS;
            let lo_cut = best_b - SPLIT_EPS;
            let mut n_minus = 0usize;
            for i in 0..m {
                if reg_hi[order[i] * d_ext + best_d] <= hi_cut {
                    order.swap(n_minus, i);
                    n_minus += 1;
                }
            }
            let mut n_plus = 0usize;
            for i in n_minus..m {
                if reg_lo[order[i] * d_ext + best_d] >= lo_cut {
                    order.swap(n_minus + n_plus, i);
                    n_plus += 1;
                }
            }
            if n_minus > 0
                && n_plus > 0
                && (n_minus + n_plus) * 5 >= m * 2
                && (n_minus as f64) * (n_plus as f64) >= 0.02 * (m as f64) * (m as f64)
            {
                nodes.push(OverlapBvhNode {
                    min_r,
                    left: u32::MAX,
                    right: u32::MAX,
                    mid: u32::MAX,
                    leaf_start: offset as u32,
                    leaf_end: (offset + m) as u32,
                    split_d: best_d.min(255) as u8,
                    disjoint_lr: true,
                });
                let (s_left, rest) = order.split_at_mut(n_minus);
                let (s_right, s_mid) = rest.split_at_mut(n_plus);
                let defer = |len: usize| {
                    stop_size > 0 && len > LEAF_MAX_REGIONS && (len <= stop_size || depth + 1 >= 5)
                };
                if defer(s_left.len()) {
                    pending.push(BvhSubTask {
                        parent: node_idx,
                        slot: 0,
                        offset,
                        slice: s_left,
                        depth: depth + 1,
                    });
                } else {
                    let id = build_overlap_bvh(
                        nodes,
                        node_lo_f32,
                        node_hi_f32,
                        s_left,
                        offset,
                        reg_lo,
                        reg_hi,
                        reg_r,
                        d_ext,
                        depth + 1,
                        cur_lo,
                        cur_hi,
                        hi_buf,
                        lo_buf,
                        stop_size,
                        pending,
                    );
                    nodes[node_idx].left = id as u32;
                }
                if defer(s_right.len()) {
                    pending.push(BvhSubTask {
                        parent: node_idx,
                        slot: 1,
                        offset: offset + n_minus,
                        slice: s_right,
                        depth: depth + 1,
                    });
                } else {
                    let id = build_overlap_bvh(
                        nodes,
                        node_lo_f32,
                        node_hi_f32,
                        s_right,
                        offset + n_minus,
                        reg_lo,
                        reg_hi,
                        reg_r,
                        d_ext,
                        depth + 1,
                        cur_lo,
                        cur_hi,
                        hi_buf,
                        lo_buf,
                        stop_size,
                        pending,
                    );
                    nodes[node_idx].right = id as u32;
                }
                if !s_mid.is_empty() {
                    if defer(s_mid.len()) {
                        pending.push(BvhSubTask {
                            parent: node_idx,
                            slot: 2,
                            offset: offset + n_minus + n_plus,
                            slice: s_mid,
                            depth: depth + 1,
                        });
                    } else {
                        let id = build_overlap_bvh(
                            nodes,
                            node_lo_f32,
                            node_hi_f32,
                            s_mid,
                            offset + n_minus + n_plus,
                            reg_lo,
                            reg_hi,
                            reg_r,
                            d_ext,
                            depth + 1,
                            cur_lo,
                            cur_hi,
                            hi_buf,
                            lo_buf,
                            stop_size,
                            pending,
                        );
                        nodes[node_idx].mid = id as u32;
                    }
                }
                return node_idx;
            }
        }
    }

    // 2-way fallback split: maximize normalized separation ratio `(cmax - cmin) / (mean_width + 1e-9)`.
    let (mut split_d, mut best_ratio) = (0usize, -1.0f64);
    let inv_n = 1.0 / (n_sample as f64);
    for d in 0..d_ext {
        let (mut cmin, mut cmax, mut sum_w) = (f64::INFINITY, f64::NEG_INFINITY, 0.0f64);
        for idx in (0..m).step_by(stride) {
            let rb = order[idx] * d_ext + d;
            let (rl, rh) = (reg_lo[rb], reg_hi[rb]);
            let mid_v = 0.5 * (rl + rh);
            cmin = cmin.min(mid_v);
            cmax = cmax.max(mid_v);
            sum_w += (rh - rl).max(0.0);
        }
        let ratio = (cmax - cmin) / (sum_w * inv_n + 1e-9);
        if ratio.is_finite() && ratio > best_ratio {
            best_ratio = ratio;
            split_d = d;
        }
    }
    let mid_idx = m / 2;
    order.select_nth_unstable_by(mid_idx, |&a, &b| {
        let ma = 0.5 * (reg_lo[a * d_ext + split_d] + reg_hi[a * d_ext + split_d]);
        let mb = 0.5 * (reg_lo[b * d_ext + split_d] + reg_hi[b * d_ext + split_d]);
        ma.total_cmp(&mb).then_with(|| a.cmp(&b))
    });
    nodes.push(OverlapBvhNode {
        min_r,
        left: u32::MAX,
        right: u32::MAX,
        mid: u32::MAX,
        leaf_start: offset as u32,
        leaf_end: (offset + m) as u32,
        split_d: split_d.min(255) as u8,
        disjoint_lr: false,
    });
    let (left_s, right_s) = order.split_at_mut(mid_idx);
    let defer = |len: usize| {
        stop_size > 0 && len > LEAF_MAX_REGIONS && (len <= stop_size || depth + 1 >= 5)
    };
    if defer(left_s.len()) {
        pending.push(BvhSubTask {
            parent: node_idx,
            slot: 0,
            offset,
            slice: left_s,
            depth: depth + 1,
        });
    } else {
        let id = build_overlap_bvh(
            nodes,
            node_lo_f32,
            node_hi_f32,
            left_s,
            offset,
            reg_lo,
            reg_hi,
            reg_r,
            d_ext,
            depth + 1,
            cur_lo,
            cur_hi,
            hi_buf,
            lo_buf,
            stop_size,
            pending,
        );
        nodes[node_idx].left = id as u32;
    }
    if defer(right_s.len()) {
        pending.push(BvhSubTask {
            parent: node_idx,
            slot: 1,
            offset: offset + mid_idx,
            slice: right_s,
            depth: depth + 1,
        });
    } else {
        let id = build_overlap_bvh(
            nodes,
            node_lo_f32,
            node_hi_f32,
            right_s,
            offset + mid_idx,
            reg_lo,
            reg_hi,
            reg_r,
            d_ext,
            depth + 1,
            cur_lo,
            cur_hi,
            hi_buf,
            lo_buf,
            stop_size,
            pending,
        );
        nodes[node_idx].right = id as u32;
    }
    node_idx
}

/// Deterministic parallel BVH construction: uses thread-independent `stop_size = (nr / 64).max(1024)`
/// so tree topology is independent of `eff_threads`, and returns `true` (fail-closed) if any worker
/// panics or fails to produce its subtree.
#[allow(clippy::too_many_arguments)]
fn build_overlap_bvh_par(
    nodes: &mut Vec<OverlapBvhNode>,
    node_lo_f32: &mut Vec<f32>,
    node_hi_f32: &mut Vec<f32>,
    order: &mut [usize],
    reg_lo: &[f64],
    reg_hi: &[f64],
    reg_r: &[f64],
    d_ext: usize,
    eff_threads: usize,
) -> bool {
    let nr = order.len();
    let stop_size = (nr / 64).max(1024);
    let (mut cur_lo, mut cur_hi) = (vec![0.0f64; d_ext], vec![0.0f64; d_ext]);
    let (mut hi_buf, mut lo_buf) = (Vec::with_capacity(128), Vec::with_capacity(128));
    let mut pending: Vec<BvhSubTask<'_>> = Vec::with_capacity(64);
    build_overlap_bvh(
        nodes,
        node_lo_f32,
        node_hi_f32,
        order,
        0,
        reg_lo,
        reg_hi,
        reg_r,
        d_ext,
        0,
        &mut cur_lo,
        &mut cur_hi,
        &mut hi_buf,
        &mut lo_buf,
        stop_size,
        &mut pending,
    );
    let n_sub = pending.len();
    if n_sub == 0 {
        return false;
    }
    struct BuiltSub {
        parent: usize,
        slot: u8,
        nodes: Vec<OverlapBvhNode>,
        lo_f32: Vec<f32>,
        hi_f32: Vec<f32>,
    }
    let queue: Mutex<VecDeque<(usize, BvhSubTask<'_>)>> =
        Mutex::new(pending.into_iter().enumerate().collect());
    let results: Vec<Mutex<Option<BuiltSub>>> = (0..n_sub).map(|_| Mutex::new(None)).collect();
    let n_workers = eff_threads.min(n_sub).max(1);
    let (q_ref, res_ref) = (&queue, &results);
    let mut panicked = std::thread::scope(|scope| {
        let run_worker = || {
            let (mut w_lo, mut w_hi) = (vec![0.0f64; d_ext], vec![0.0f64; d_ext]);
            let (mut w_hb, mut w_lb) = (Vec::with_capacity(128), Vec::with_capacity(128));
            let mut no_pending = Vec::new();
            loop {
                let item = q_ref.lock().unwrap_or_else(|p| p.into_inner()).pop_front();
                let Some((tid, task)) = item else {
                    break;
                };
                let est = (task.slice.len() / 4).max(4) * 3;
                let (mut sn, mut slo, mut shi) = (
                    Vec::with_capacity(est),
                    Vec::with_capacity(est * d_ext),
                    Vec::with_capacity(est * d_ext),
                );
                build_overlap_bvh(
                    &mut sn,
                    &mut slo,
                    &mut shi,
                    task.slice,
                    task.offset,
                    reg_lo,
                    reg_hi,
                    reg_r,
                    d_ext,
                    task.depth,
                    &mut w_lo,
                    &mut w_hi,
                    &mut w_hb,
                    &mut w_lb,
                    0,
                    &mut no_pending,
                );
                *res_ref[tid].lock().unwrap_or_else(|p| p.into_inner()) = Some(BuiltSub {
                    parent: task.parent,
                    slot: task.slot,
                    nodes: sn,
                    lo_f32: slo,
                    hi_f32: shi,
                });
            }
        };
        let mut handles = Vec::with_capacity(n_workers);
        for _ in 0..n_workers {
            if let Ok(h) = std::thread::Builder::new()
                .stack_size(8 * 1024 * 1024)
                .spawn_scoped(scope, run_worker)
            {
                handles.push(h);
            }
        }
        if handles.is_empty() {
            run_worker();
        }
        let mut any_panic = false;
        for h in handles {
            if h.join().is_err() {
                any_panic = true;
            }
        }
        any_panic
    });
    for slot_m in results {
        let Some(mut sub) = slot_m.into_inner().unwrap_or_else(|p| p.into_inner()) else {
            panicked = true;
            continue;
        };
        let base = nodes.len() as u32;
        for nd in &mut sub.nodes {
            if nd.left != u32::MAX {
                nd.left += base;
            }
            if nd.right != u32::MAX {
                nd.right += base;
            }
            if nd.mid != u32::MAX {
                nd.mid += base;
            }
        }
        nodes.extend(sub.nodes);
        node_lo_f32.extend(sub.lo_f32);
        node_hi_f32.extend(sub.hi_f32);
        match sub.slot {
            0 => nodes[sub.parent].left = base,
            1 => nodes[sub.parent].right = base,
            _ => nodes[sub.parent].mid = base,
        }
    }
    panicked
}

#[derive(Copy, Clone)]
struct RegionHotMeta {
    orig_id: u32,
    row_start: u32,
    row_len: u32,
    r_lower_64: f64,
    optimal: bool,
}

/// Read-only flat spatial-ordered arena packed along `bvh.order` for zero-indirection leaf auditing.
struct OverlapHrepArena {
    pf: usize,
    d_ext: usize,
    stride: usize,
    meta: Vec<RegionHotMeta>,
    rows_ab: Vec<f64>,
    rows_ab_f32: Vec<f32>,
    proj_f32: Vec<f32>,
    ord_lo_f32: Vec<f32>,
    ord_hi_f32: Vec<f32>,
    centers_f32: Vec<f32>,
    dom_rows_ab: Vec<f64>,
    dom_rows_ab_f32: Vec<f32>,
    proj_win_f32: f32,
}

impl OverlapHrepArena {
    #[inline]
    fn get_row_f64(&self, id: u32) -> &[f64] {
        let stride = self.stride;
        if (id & DOM_ROW_BIT) == 0 {
            let off = (id as usize) * stride;
            &self.rows_ab[off..off + stride]
        } else {
            let off = ((id & !DOM_ROW_BIT) as usize) * stride;
            &self.dom_rows_ab[off..off + stride]
        }
    }

    fn build(
        dom: &RawNormDomain,
        regions: &[NormalizedRegion],
        bvh: &OverlapBvh,
        eff_threads: usize,
    ) -> (Self, bool) {
        let (nr, p, pf, d_ext) = (regions.len(), dom.p, dom.free_dims.len(), bvh.d_ext);
        let stride = pf + 1;
        let is_redundant_axis_row = |u_full: &[f64], bv: f64, lo_r: &[f64], hi_r: &[f64]| -> bool {
            let mut nz_k = usize::MAX;
            let mut nz_v = 0.0f64;
            for (k, &fj) in dom.free_dims.iter().enumerate() {
                let v = u_full[fj];
                if v != 0.0 {
                    if nz_k == usize::MAX {
                        nz_k = k;
                        nz_v = v;
                    } else {
                        return false;
                    }
                }
            }
            if nz_k == usize::MAX {
                return false;
            }
            // Check strict containment using outward-rounded `f32` box bounds so stripping is
            // 100% sound even after `f64 -> f32` rounding in `ord_lo_f32`/`ord_hi_f32`!
            if nz_v > 0.0 {
                nz_v * (f64_to_f32_up(hi_r[nz_k]) as f64) <= bv
            } else {
                nz_v * (f64_to_f32_down(lo_r[nz_k]) as f64) <= bv
            }
        };
        let mut meta = Vec::with_capacity(nr);
        let mut total_rows = 0usize;
        for &orig_r in &bvh.order {
            let reg = &regions[orig_r];
            let lo_r = &bvh.reg_lo[orig_r * d_ext..orig_r * d_ext + pf];
            let hi_r = &bvh.reg_hi[orig_r * d_ext..orig_r * d_ext + pf];
            let mut rlen = 0usize;
            for &(_, row_i) in &reg.sorted_pos_proj {
                let u = &reg.unit_a[row_i * p..(row_i + 1) * p];
                if !is_redundant_axis_row(u, reg.unit_b[row_i], lo_r, hi_r) {
                    rlen += 1;
                }
            }
            let optimal = reg.cheb_lp.status == ChebStatus::Optimal;
            let rl = if optimal && reg.cheb_lp.r_lower_64.is_finite() {
                reg.cheb_lp.r_lower_64.max(0.0)
            } else {
                0.0
            };
            meta.push(RegionHotMeta {
                orig_id: orig_r as u32,
                row_start: total_rows as u32,
                row_len: rlen as u32,
                r_lower_64: rl,
                optimal,
            });
            total_rows += rlen;
        }

        let mut rows_ab = vec![0.0f64; total_rows * stride];
        let mut rows_ab_f32 = vec![0.0f32; total_rows * stride];
        let mut proj_f32 = vec![0.0f32; total_rows];
        let mut ord_lo_f32 = vec![0.0f32; nr * d_ext];
        let mut ord_hi_f32 = vec![0.0f32; nr * d_ext];
        let mut centers_f32 = vec![0.0f32; nr * pf];

        let pack_slice = |meta_s: &[RegionHotMeta],
                          row_base_off: usize,
                          rows_s: &mut [f64],
                          rows32_s: &mut [f32],
                          proj_s: &mut [f32],
                          lo_s: &mut [f32],
                          hi_s: &mut [f32],
                          ctr_s: &mut [f32]| {
            for (local_ord, m) in meta_s.iter().enumerate() {
                let orig_r = m.orig_id as usize;
                let reg = &regions[orig_r];
                let src_b = orig_r * d_ext;
                let lo_r = &bvh.reg_lo[src_b..src_b + pf];
                let hi_r = &bvh.reg_hi[src_b..src_b + pf];
                let rstart = (m.row_start as usize) - row_base_off;
                let mut k_row = 0usize;
                for &(pr, row_i) in &reg.sorted_pos_proj {
                    let u = &reg.unit_a[row_i * p..(row_i + 1) * p];
                    let bv = reg.unit_b[row_i];
                    if is_redundant_axis_row(u, bv, lo_r, hi_r) {
                        continue;
                    }
                    let dst = (rstart + k_row) * stride;
                    for (k, &fj) in dom.free_dims.iter().enumerate() {
                        let v = u[fj];
                        rows_s[dst + k] = v;
                        rows32_s[dst + k] = v as f32;
                    }
                    rows_s[dst + pf] = bv;
                    rows32_s[dst + pf] = bv as f32;
                    proj_s[rstart + k_row] = pr as f32;
                    k_row += 1;
                }
                debug_assert_eq!(k_row, m.row_len as usize);
                let dst_b = local_ord * d_ext;
                for d in 0..d_ext {
                    lo_s[dst_b + d] = f64_to_f32_down(bvh.reg_lo[src_b + d]);
                    hi_s[dst_b + d] = f64_to_f32_up(bvh.reg_hi[src_b + d]);
                }
                let ctr_dst = local_ord * pf;
                for (k, &fj) in dom.free_dims.iter().enumerate() {
                    ctr_s[ctr_dst + k] = if fj < reg.cheb_lp.center.len() {
                        reg.cheb_lp.center[fj] as f32
                    } else {
                        0.0
                    };
                }
            }
        };

        let arena_panicked = if eff_threads <= 1 || nr < 2048 {
            pack_slice(
                &meta,
                0,
                &mut rows_ab,
                &mut rows_ab_f32,
                &mut proj_f32,
                &mut ord_lo_f32,
                &mut ord_hi_f32,
                &mut centers_f32,
            );
            false
        } else {
            let n_chunks = eff_threads.min(nr / 512).max(1);
            let chunk_ord = nr.div_ceil(n_chunks);
            let mut rem_meta: &[RegionHotMeta] = &meta;
            let mut rem_rows: &mut [f64] = &mut rows_ab;
            let mut rem_rows32: &mut [f32] = &mut rows_ab_f32;
            let mut rem_proj: &mut [f32] = &mut proj_f32;
            let mut rem_lo: &mut [f32] = &mut ord_lo_f32;
            let mut rem_hi: &mut [f32] = &mut ord_hi_f32;
            let mut rem_ctr: &mut [f32] = &mut centers_f32;
            let mut cur_row_off = 0usize;
            let mut jobs = Vec::with_capacity(n_chunks);
            while !rem_meta.is_empty() {
                let take = chunk_ord.min(rem_meta.len());
                let (m_head, m_tail) = rem_meta.split_at(take);
                let next_row_off = if let Some(first_tail) = m_tail.first() {
                    first_tail.row_start as usize
                } else {
                    total_rows
                };
                let take_rows = next_row_off - cur_row_off;
                let (r_head, r_tail) = rem_rows.split_at_mut(take_rows * stride);
                let (r32_head, r32_tail) = rem_rows32.split_at_mut(take_rows * stride);
                let (p_head, p_tail) = rem_proj.split_at_mut(take_rows);
                let (lo_head, lo_tail) = rem_lo.split_at_mut(take * d_ext);
                let (hi_head, hi_tail) = rem_hi.split_at_mut(take * d_ext);
                let (ctr_head, ctr_tail) = rem_ctr.split_at_mut(take * pf);
                jobs.push((
                    m_head,
                    cur_row_off,
                    r_head,
                    r32_head,
                    p_head,
                    lo_head,
                    hi_head,
                    ctr_head,
                ));
                rem_meta = m_tail;
                rem_rows = r_tail;
                rem_rows32 = r32_tail;
                rem_proj = p_tail;
                rem_lo = lo_tail;
                rem_hi = hi_tail;
                rem_ctr = ctr_tail;
                cur_row_off = next_row_off;
            }
            let job_queue = Mutex::new(VecDeque::from(jobs));
            let job_queue_ref = &job_queue;
            let n_arena_workers = eff_threads.max(1);
            std::thread::scope(|scope| {
                let run_worker = || loop {
                    let item = {
                        let mut q = job_queue_ref
                            .lock()
                            .unwrap_or_else(|poisoned| poisoned.into_inner());
                        q.pop_front()
                    };
                    let Some((m_s, row_off, r_s, r32_s, p_s, lo_s, hi_s, ctr_s)) = item else {
                        break;
                    };
                    pack_slice(m_s, row_off, r_s, r32_s, p_s, lo_s, hi_s, ctr_s);
                };
                let mut handles = Vec::with_capacity(n_arena_workers);
                for _ in 0..n_arena_workers {
                    if let Ok(h) = std::thread::Builder::new()
                        .stack_size(8 * 1024 * 1024)
                        .spawn_scoped(scope, run_worker)
                    {
                        handles.push(h);
                    }
                }
                if handles.is_empty() {
                    run_worker();
                }
                let mut panicked = false;
                for h in handles {
                    if h.join().is_err() {
                        panicked = true;
                    }
                }
                panicked
            })
        };

        let mut dom_rows_ab = Vec::with_capacity(dom.n_ath * stride);
        let mut dom_rows_ab_f32 = Vec::with_capacity(dom.n_ath * stride);
        for i in 0..dom.n_ath {
            let (row, inv) = (&dom.ath_norm[i * p..(i + 1) * p], 1.0 / dom.ath_norms[i]);
            for &fj in &dom.free_dims {
                let v = row[fj] * inv;
                dom_rows_ab.push(v);
                dom_rows_ab_f32.push(v as f32);
            }
            let bv = dom.bth_norm[i] * inv;
            dom_rows_ab.push(bv);
            dom_rows_ab_f32.push(bv as f32);
        }

        let g_n2 = dom.free_dims.iter().fold(0.0f64, |acc, &fj| {
            let g = proj_dir_coord(fj);
            fmadd(g, g, acc)
        });
        // Tight window targeting exact antiparallel shared facets `u1 · u2 <= -0.99995`.
        let proj_win_f32 = (0.00005_f64.sqrt() * g_n2.sqrt() + 5e-5) as f32;

        (
            Self {
                pf,
                d_ext,
                stride,
                meta,
                rows_ab,
                rows_ab_f32,
                proj_f32,
                ord_lo_f32,
                ord_hi_f32,
                centers_f32,
                dom_rows_ab,
                dom_rows_ab_f32,
                proj_win_f32,
            },
            arena_panicked,
        )
    }
}

/// Layer 1a (`O(q1 + q2)`): Zero-indirection two-pointer antiparallel facet dual certificate
/// over contiguous ascending `proj_f32` slices, screened in `f32` before exact `f64` certification.
fn separated_by_antiparallel_arena(
    arena: &OverlapHrepArena,
    ord1: usize,
    ord2: usize,
    lo: &[f64],
    hi: &[f64],
    r_thresh: f64,
) -> bool {
    let (pf, stride) = (arena.pf, arena.stride);
    let (m1, m2) = (arena.meta[ord1], arena.meta[ord2]);
    let (s1, len1) = (m1.row_start as usize, m1.row_len as usize);
    let (s2, len2) = (m2.row_start as usize, m2.row_len as usize);
    if len1 == 0 || len2 == 0 {
        return false;
    }
    let p1 = &arena.proj_f32[s1..s1 + len1];
    let p2 = &arena.proj_f32[s2..s2 + len2];
    let win = arena.proj_win_f32;
    if p1[0] + p2[len2 - 1] < -win || p1[len1 - 1] + p2[0] > win {
        return false;
    }
    let b_sum_lim = 2.0 * (r_thresh as f32) + 0.04;

    let mut j_end = len2;
    for (i1, &pr1) in p1.iter().enumerate() {
        let target = -pr1;
        let hi_lim = target + win;
        let lo_lim = target - win;
        while j_end > 0 && p2[j_end - 1] > hi_lim {
            j_end -= 1;
        }
        let r1_off = (s1 + i1) * stride;
        let b1_32 = arena.rows_ab_f32[r1_off + pf];
        let u1_32 = &arena.rows_ab_f32[r1_off..r1_off + pf];
        let mut j = j_end;
        while j > 0 && p2[j - 1] >= lo_lim {
            j -= 1;
            let r2_off = (s2 + j) * stride;
            if b1_32 + arena.rows_ab_f32[r2_off + pf] > b_sum_lim {
                continue;
            }
            let u2_32 = &arena.rows_ab_f32[r2_off..r2_off + pf];
            let mut dot32 = 0.0f32;
            for k in 0..pf {
                dot32 += u1_32[k] * u2_32[k];
            }
            if dot32 > -0.999 {
                continue;
            }
            let u1 = &arena.rows_ab[r1_off..r1_off + pf];
            let u2 = &arena.rows_ab[r2_off..r2_off + pf];
            let dot = (0..pf).fold(0.0f64, |acc, k| fmadd(u1[k], u2[k], acc));
            if dot > -0.999 {
                continue;
            }
            let b1 = arena.rows_ab[r1_off + pf];
            let b2 = arena.rows_ab[r2_off + pf];
            let (mut max_res, mut abs_box) = (0.0f64, 0.0f64);
            for k in 0..pf {
                let ng = -0.5 * (u1[k] + u2[k]);
                max_res += (ng * lo[k]).max(ng * hi[k]);
                abs_box += (u1[k].abs() + u2[k].abs()) * lo[k].abs().max(hi[k].abs());
            }
            let gam = ((pf + 6) as f64) * 2.0e-16;
            let eps = gam * (1.0 + b1.abs() + b2.abs() + abs_box + r_thresh)
                + 5.0e-15 * (1.0 + b1.abs() + b2.abs() + (pf as f64));
            if 0.5 * (b1 + b2) + max_res + eps <= r_thresh {
                return true;
            }
        }
    }
    false
}

/// Evaluate exact convex-combination Farkas certificate `phi(lam) <= r_thresh` for `lam in [0, 1]`
/// with `w(lam) = lam * u1 + (1 - lam) * u2` and rigorous IEEE-754 rounding bound.
#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_lambda_farkas(
    u1: &[f64],
    b1: f64,
    u2: &[f64],
    b2: f64,
    lo: &[f64],
    hi: &[f64],
    r_thresh: f64,
    lam: f64,
) -> bool {
    if !(0.0..=1.0).contains(&lam) {
        return false;
    }
    let pf = u1.len();
    let oml = 1.0 - lam;
    let b_comb = lam * b1 + oml * b2;
    let (mut sum_res, mut abs_u_box) = (0.0f64, 0.0f64);
    for k in 0..pf {
        let wk = fmadd(lam, u1[k], oml * u2[k]);
        let ng = -wk;
        sum_res += (ng * lo[k]).max(ng * hi[k]);
        abs_u_box += (lam * u1[k].abs() + oml * u2[k].abs()) * lo[k].abs().max(hi[k].abs());
    }
    let gam = ((pf + 6) as f64) * 2.0e-16;
    let eps_round = gam * (1.0 + b1.abs() + b2.abs() + abs_u_box + r_thresh)
        + 5.0e-15 * (1.0 + b1.abs() + b2.abs() + (pf as f64));
    let val = b_comb + sum_res + eps_round;
    val.is_finite() && val <= r_thresh
}

/// Optimal-`lambda in [0, 1]` 2-facet Farkas separator: checks `0.5`, box-weighted `lambda_ls`,
/// and all `<= pf` sign-flip breakpoints `u2[k] / (u2[k] - u1[k]) in (0, 1)` where the 1D convex
/// piecewise-linear function `phi(lambda)` attains its exact global minimum.
#[allow(clippy::too_many_arguments)]
fn separated_by_opt_lambda(
    u1: &[f64],
    b1: f64,
    u2: &[f64],
    b2: f64,
    lo: &[f64],
    hi: &[f64],
    half: &[f64],
    r_thresh: f64,
) -> bool {
    if eval_lambda_farkas(u1, b1, u2, b2, lo, hi, r_thresh, 0.5) {
        return true;
    }
    let pf = u1.len();
    let (mut num_ls, mut den_ls) = (0.0f64, 0.0f64);
    for k in 0..pf {
        let diff = u1[k] - u2[k];
        let h2 = half[k] * half[k];
        num_ls = fmadd(-u2[k] * diff, h2, num_ls);
        den_ls = fmadd(diff * diff, h2, den_ls);
    }
    if den_ls > 1e-24 {
        let lam_ls = (num_ls / den_ls).clamp(0.0, 1.0);
        if (lam_ls - 0.5).abs() > 1e-4
            && eval_lambda_farkas(u1, b1, u2, b2, lo, hi, r_thresh, lam_ls)
        {
            return true;
        }
    }
    for k in 0..pf {
        let denom = u2[k] - u1[k];
        if denom.abs() <= 1e-14 {
            continue;
        }
        let lam_k = u2[k] / denom;
        if lam_k > 0.0 && lam_k < 1.0 && eval_lambda_farkas(u1, b1, u2, b2, lo, hi, r_thresh, lam_k)
        {
            return true;
        }
    }
    false
}

/// Apply one conservative Point-FBBT row update to `[lo, hi]` with strict outward rounding guard.
/// Returns `Ok(Some(delta))` if row remains active (`delta` = max bound shrink),
/// `Ok(None)` if row is certified redundant on `[lo, hi]`, or `Err(())` if certified separated!
#[inline]
fn point_fbbt_row(
    u: &[f64],
    b: f64,
    pf: usize,
    r_thresh: f64,
    lo: &mut [f64],
    hi: &mut [f64],
) -> Result<Option<f64>, ()> {
    let (mut min_act, mut max_act, mut abs_sum) = (0.0f64, 0.0f64, 0.0f64);
    for k in 0..pf {
        let ak = u[k];
        let (p1, p2) = (ak * lo[k], ak * hi[k]);
        min_act += p1.min(p2);
        max_act += p1.max(p2);
        abs_sum += ak.abs() * lo[k].abs().max(hi[k].abs());
    }
    let err_act = ((pf + 4) as f64) * 2.5e-16 * (1.0 + b.abs() + abs_sum) + 1e-13 * (1.0 + b.abs());
    if min_act > b - r_thresh + err_act + 1e-12 * (1.0 + b.abs() + r_thresh) {
        return Err(());
    }
    if max_act <= b - err_act - 1e-12 * (1.0 + b.abs()) {
        return Ok(None);
    }
    let mut best_delta = 0.0f64;
    for j in 0..pf {
        let aj = u[j];
        if aj.abs() <= 1e-7 {
            continue;
        }
        let contrib = if aj > 0.0 { aj * lo[j] } else { aj * hi[j] };
        let rest_min = min_act - contrib;
        let rest_err = err_act + 5.0e-16 * (min_act.abs() + contrib.abs() + b.abs());
        let bound = (b - rest_min) / aj;
        let delta = (rest_err / aj.abs()) + 1e-12 * (1.0 + bound.abs());
        if !bound.is_finite() || !delta.is_finite() {
            continue;
        }
        if aj > 0.0 {
            let new_hi = bound + delta;
            if new_hi < hi[j] {
                let d_shrink = hi[j] - new_hi;
                hi[j] = new_hi;
                if 0.5 * (hi[j] - lo[j]) <= r_thresh - 1e-11 {
                    return Err(());
                }
                best_delta = best_delta.max(d_shrink);
            }
        } else {
            let new_lo = bound - delta;
            if new_lo > lo[j] {
                let d_shrink = new_lo - lo[j];
                lo[j] = new_lo;
                if 0.5 * (hi[j] - lo[j]) <= r_thresh - 1e-11 {
                    return Err(());
                }
                best_delta = best_delta.max(d_shrink);
            }
        }
    }
    Ok(Some(best_delta))
}

/// Apply one conservative Center-FBBT row update on temporary center box `[lc, hc]` for
/// `u^T c <= b - r_thresh + eps_c`. Returns `Err(())` if no ball center of radius `> r_thresh` can exist.
#[inline]
fn center_fbbt_row(
    u: &[f64],
    b: f64,
    pf: usize,
    r_thresh: f64,
    lc: &mut [f64],
    hc: &mut [f64],
) -> Result<f64, ()> {
    let b_c = b - r_thresh + 1e-12 * (1.0 + b.abs() + r_thresh);
    let (mut min_act, mut abs_sum) = (0.0f64, 0.0f64);
    for k in 0..pf {
        let ak = u[k];
        let (p1, p2) = (ak * lc[k], ak * hc[k]);
        min_act += p1.min(p2);
        abs_sum += ak.abs() * lc[k].abs().max(hc[k].abs());
    }
    let err_act =
        ((pf + 4) as f64) * 2.5e-16 * (1.0 + b_c.abs() + abs_sum) + 1e-13 * (1.0 + b_c.abs());
    if min_act > b_c + err_act {
        return Err(());
    }
    let mut best_delta = 0.0f64;
    for j in 0..pf {
        let aj = u[j];
        if aj.abs() <= 1e-7 {
            continue;
        }
        let contrib = if aj > 0.0 { aj * lc[j] } else { aj * hc[j] };
        let rest_min = min_act - contrib;
        let rest_err = err_act + 5.0e-16 * (min_act.abs() + contrib.abs() + b_c.abs());
        let bound = (b_c - rest_min) / aj;
        let delta = (rest_err / aj.abs()) + 1e-12 * (1.0 + bound.abs());
        if !bound.is_finite() || !delta.is_finite() {
            continue;
        }
        if aj > 0.0 {
            let new_hc = bound + delta;
            if new_hc < hc[j] {
                let d_shrink = hc[j] - new_hc;
                hc[j] = new_hc;
                if lc[j] > hc[j] {
                    return Err(());
                }
                best_delta = best_delta.max(d_shrink);
            }
        } else {
            let new_lc = bound - delta;
            if new_lc > lc[j] {
                let d_shrink = new_lc - lc[j];
                lc[j] = new_lc;
                if lc[j] > hc[j] {
                    return Err(());
                }
                best_delta = best_delta.max(d_shrink);
            }
        }
    }
    Ok(best_delta)
}

/// Shared zero-trust weak-duality basis certifier (`HAS_F32_ERR = false` for exact `f64` rows,
/// `HAS_F32_ERR = true` for L1-hot `f32`-source rows accounting for `|v_64 - v_32| <= 7e-8 * |v_32|`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn certify_cheb_basis_core<const HAS_F32_ERR: bool, FGetY, FGetB, FGetA>(
    n_active: usize,
    pf: usize,
    box_lo: &[f64],
    box_hi: &[f64],
    r_thresh: f64,
    bas: &[usize],
    get_y: FGetY,
    get_b: FGetB,
    get_a: FGetA,
) -> bool
where
    FGetY: Fn(usize) -> f64,
    FGetB: Fn(usize) -> f64,
    FGetA: Fn(usize, usize) -> f64,
{
    let d = pf + 1;
    let m_lp = n_active + 2 * pf;
    let mut sum_y = 0.0f64;
    let mut y_pos = [0.0f64; STACK_LP_MAX_D];
    for s in 0..d {
        let v = get_y(s);
        if !v.is_finite() {
            return false;
        }
        let vp = v.max(0.0);
        y_pos[s] = vp;
        sum_y += vp;
    }
    if !sum_y.is_finite() || sum_y <= 1e-12 {
        return false;
    }
    let (mut g, mut g_abs, mut ub, mut ub_abs) =
        ([0.0f64; MAX_AXIS_D], [0.0f64; MAX_AXIS_D], 0.0f64, 0.0f64);
    let mut conv_err_b = 0.0f64;
    let mut conv_err_a = [0.0f64; MAX_AXIS_D];
    for s in 0..d {
        let w = y_pos[s] / sum_y;
        if w == 0.0 {
            continue;
        }
        let ri = bas[s];
        if ri >= m_lp {
            return false;
        }
        if ri < n_active {
            let wb = w * get_b(ri);
            ub += wb;
            ub_abs += wb.abs();
            if HAS_F32_ERR {
                conv_err_b += wb.abs();
            }
            for k in 0..pf {
                let t = w * get_a(ri, k);
                g[k] += t;
                g_abs[k] += t.abs();
                if HAS_F32_ERR {
                    conv_err_a[k] += t.abs();
                }
            }
        } else {
            let bi = ri - n_active;
            let k = bi >> 1;
            let (sgn, bnd) = if (bi & 1) != 0 {
                (-1.0f64, -box_lo[k])
            } else {
                (1.0f64, box_hi[k])
            };
            let wb = w * bnd;
            ub += wb;
            ub_abs += wb.abs();
            let t = w * sgn;
            g[k] += t;
            g_abs[k] += t.abs();
        }
    }
    let eps_f32: f64 = 7.0e-8;
    let gam = ((2 * d + 6) as f64) * 1.5e-16;
    let base_tol = if HAS_F32_ERR { 1e-12 } else { 1e-13 };
    let mut num = ub + gam * ub_abs + base_tol * (1.0 + ub_abs + r_thresh);
    if HAS_F32_ERR {
        num += eps_f32 * conv_err_b;
    }
    for k in 0..pf {
        let (lk, hk) = (box_lo[k], box_hi[k]);
        let mk = lk.abs().max(hk.abs());
        let src_err = if HAS_F32_ERR {
            eps_f32 * conv_err_a[k]
        } else {
            0.0
        };
        num += (-g[k] * lk).max(-g[k] * hk)
            + (src_err + gam * (g_abs[k] + g[k].abs()) + 5.0e-16 * g[k].abs()) * mk;
    }
    let rc = num / (1.0 - gam);
    rc.is_finite() && rc <= r_thresh
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn certify_cheb_basis_ids_f64(
    arena: &OverlapHrepArena,
    active_ids: &[u32],
    n_active: usize,
    pf: usize,
    box_lo: &[f64],
    box_hi: &[f64],
    r_thresh: f64,
    bas: &[usize],
    raw_y: &[f64],
) -> bool {
    certify_cheb_basis_core::<false, _, _, _>(
        n_active,
        pf,
        box_lo,
        box_hi,
        r_thresh,
        bas,
        |s| raw_y[s],
        |ri| arena.get_row_f64(active_ids[ri])[pf],
        |ri, k| arena.get_row_f64(active_ids[ri])[k],
    )
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn certify_cheb_basis_l1_f32(
    lp32: &FastChebSimplex32,
    n_active: usize,
    pf: usize,
    box_lo: &[f64],
    box_hi: &[f64],
    r_thresh: f64,
    raw_y: &[f32],
) -> bool {
    certify_cheb_basis_core::<true, _, _, _>(
        n_active,
        pf,
        box_lo,
        box_hi,
        r_thresh,
        &lp32.basis[..pf + 1],
        |s| raw_y[s] as f64,
        |ri| lp32.b_col.0[ri] as f64,
        |ri, k| lp32.a_cols[k].0[ri] as f64,
    )
}

/// Layer 4a fast path: Zero-perturbation AVX2/scalar `f32` Dual Simplex (`m_lp <= 128`) on
/// preloaded `lp32.a_cols`/`b_col`, backed by L1-hot `f32`-source exact-bounded weak-duality
/// certification first, then exact `f64` basis certification + `f64` basis polish, with automatic
/// continuation if an early stop near `r_thresh` has not yet certified.
#[allow(clippy::too_many_arguments)]
fn separated_by_fast_lp32_preloaded(
    arena: &OverlapHrepArena,
    active_ids: &[u32],
    n_active: usize,
    pf: usize,
    box_lo: &[f64],
    box_hi: &[f64],
    r_thresh: f64,
    lp32: &mut FastChebSimplex32,
) -> bool {
    let d = pf + 1;
    if pf == 0 || d > STACK_LP32_MAX_D || n_active > FAST_LP32_MAX_M || n_active == 0 {
        return false;
    }
    let try_certify = |lp32: &FastChebSimplex32| -> bool {
        if lp32.x[pf] <= (r_thresh as f32) - 2.0e-6
            && (certify_cheb_basis_l1_f32(
                lp32,
                n_active,
                pf,
                box_lo,
                box_hi,
                r_thresh,
                &lp32.bt_var[pf].0[..d],
            ) || certify_cheb_basis_l1_f32(
                lp32,
                n_active,
                pf,
                box_lo,
                box_hi,
                r_thresh,
                &lp32.y_b.0[..d],
            ))
        {
            return true;
        }
        let bas = &lp32.basis[..d];
        let mut y_try = [0.0f64; STACK_LP_MAX_D];
        for s in 0..d {
            y_try[s] = lp32.bt_var[pf].0[s] as f64;
        }
        if certify_cheb_basis_ids_f64(
            arena,
            active_ids,
            n_active,
            pf,
            box_lo,
            box_hi,
            r_thresh,
            bas,
            &y_try[..d],
        ) {
            return true;
        }
        for s in 0..d {
            y_try[s] = lp32.y_b.0[s] as f64;
        }
        if certify_cheb_basis_ids_f64(
            arena,
            active_ids,
            n_active,
            pf,
            box_lo,
            box_hi,
            r_thresh,
            bas,
            &y_try[..d],
        ) {
            return true;
        }
        if lp32.x[pf] <= (r_thresh as f32) + 1e-4 {
            let mut mat = [0.0f64; STACK_LP32_MAX_D * STACK_LP32_MAX_D];
            let mut rhs = [0.0f64; STACK_LP32_MAX_D];
            rhs[pf] = 1.0;
            for s in 0..d {
                let ri = bas[s];
                if ri < n_active {
                    let row = arena.get_row_f64(active_ids[ri]);
                    for j in 0..pf {
                        mat[j * d + s] = row[j];
                    }
                } else {
                    let bi = ri - n_active;
                    let k = bi >> 1;
                    mat[k * d + s] = if (bi & 1) != 0 { -1.0 } else { 1.0 };
                }
                mat[pf * d + s] = 1.0;
            }
            if solve_small_linear_f64(&mut mat, &mut rhs, d, &mut y_try[..d])
                && certify_cheb_basis_ids_f64(
                    arena,
                    active_ids,
                    n_active,
                    pf,
                    box_lo,
                    box_hi,
                    r_thresh,
                    bas,
                    &y_try[..d],
                )
            {
                return true;
            }
        }
        false
    };

    let r_stop_1 = if r_thresh > 1e-5 {
        (r_thresh as f32) - 4e-6
    } else {
        (r_thresh as f32) * 0.5
    };
    let max_it = (4 * pf).max(48);
    let out = lp32.solve_cheb_box_preloaded_f32(n_active, pf, box_lo, box_hi, r_stop_1, max_it);
    if matches!(out, DualSimplex32Out::Failed) {
        return false;
    }
    if try_certify(lp32) {
        return true;
    }
    if matches!(out, DualSimplex32Out::EarlyStop) {
        let r_stop_2 = ((r_thresh as f32) - 5e-5).min(-1e-4);
        if !matches!(lp32.continue_phase2(r_stop_2, 24), DualSimplex32Out::Failed)
            && try_certify(lp32)
        {
            return true;
        }
    }
    false
}

/// Layer 4a `f64` fallback: Compact zero-alloc stack Dual Simplex on surviving active rows + box `[lo, hi]`.
/// Reuses [`certify_cheb_basis_ids_f64`] on unperturbed dual `inv_b[s * d + pf]` first, then `lp.y_b()`.
#[allow(clippy::too_many_arguments)]
fn separated_by_stack_cheb_active(
    arena: &OverlapHrepArena,
    active_ids: &[u32],
    n_active: usize,
    pf: usize,
    box_lo: &[f64],
    box_hi: &[f64],
    r_thresh: f64,
    lp_a: &mut Vec<f64>,
    lp_b: &mut Vec<f64>,
    stack_lp: &mut StackDualSimplex64,
) -> bool {
    if pf == 0 || pf > MAX_AXIS_D || n_active == 0 {
        return false;
    }
    let d = pf + 1;
    lp_a.clear();
    lp_b.clear();
    for &id in &active_ids[..n_active] {
        let row = arena.get_row_f64(id);
        lp_a.extend_from_slice(&row[..pf]);
        lp_a.push(1.0);
        lp_b.push(row[pf]);
    }
    let box_base = n_active;
    let (mut k0, mut min_w) = (0usize, f64::INFINITY);
    for k in 0..pf {
        let w = box_hi[k] - box_lo[k];
        if w < min_w {
            min_w = w;
            k0 = k;
        }
        for &(sgn, bnd) in &[(1.0f64, box_hi[k]), (-1.0, -box_lo[k])] {
            for col in 0..pf {
                lp_a.push(if col == k { sgn } else { 0.0 });
            }
            lp_a.push(1.0);
            lp_b.push(bnd);
        }
    }
    let m_lp = lp_b.len();
    stack_lp.init_cheb_box(pf, box_base, k0, lp_b);

    let certify_now = |lp: &StackDualSimplex64| -> bool {
        let inv_b = lp.inv_b();
        let bas = lp.basis();
        let mut y_unp = [0.0f64; STACK_LP_MAX_D];
        for s in 0..d {
            y_unp[s] = inv_b[s * d + pf];
        }
        certify_cheb_basis_ids_f64(
            arena,
            active_ids,
            n_active,
            pf,
            box_lo,
            box_hi,
            r_thresh,
            bas,
            &y_unp[..d],
        ) || certify_cheb_basis_ids_f64(
            arena,
            active_ids,
            n_active,
            pf,
            box_lo,
            box_hi,
            r_thresh,
            bas,
            lp.y_b(),
        )
    };

    let max_iters = (4 * pf).max(56);
    match stack_lp.run_phase2(lp_a, lp_b, m_lp, max_iters, |s| {
        s.x()[pf] <= r_thresh - 1e-8 && certify_now(s)
    }) {
        StackLpOutcome::EarlyStopped => true,
        StackLpOutcome::DualUnbounded => false,
        StackLpOutcome::Optimal | StackLpOutcome::MaxIters => certify_now(stack_lp),
    }
}

/// Scan `n_rows` contiguous unitized halfspaces (`stride = pf + 1`) against the intersection box
/// `[mid - half, mid + half]`. Returns `true` if a single row certifies separation; otherwise
/// appends non-redundant rows to `active_ids` and preloads them into `lp32` up to `lp32_row_cap`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn scan_box_rows_layer1b(
    rows32: &[f32],
    rows64: &[f64],
    n_rows: usize,
    id_base: u32,
    pf: usize,
    mid: &[f64],
    half: &[f64],
    mid32: &[f32],
    half32: &[f32],
    r_thresh: f64,
    r_thresh_32: f32,
    lp32_row_cap: usize,
    active_ids: &mut Vec<u32>,
    lp32: &mut FastChebSimplex32,
    mut best_opp: Option<(&mut f32, &mut u32)>,
) -> bool {
    let stride = pf + 1;
    for i in 0..n_rows {
        let off = i * stride;
        let r32 = &rows32[off..off + stride];
        let b32 = r32[pf];
        let (mut dot, mut rad) = (0.0f32, 0.0f32);
        for k in 0..pf {
            let uk = r32[k];
            dot += uk * mid32[k];
            rad += uk.abs() * half32[k];
        }
        if dot - rad > b32 - r_thresh_32 - 1e-4 {
            let r64 = &rows64[off..off + stride];
            let b64 = r64[pf];
            let (mut d64, mut rad64) = (0.0f64, 0.0f64);
            for k in 0..pf {
                let uk = r64[k];
                d64 = fmadd(uk, mid[k], d64);
                rad64 = fmadd(uk.abs(), half[k], rad64);
            }
            let err_row = ((pf + 4) as f64) * 2.5e-16 * (d64.abs() + rad64)
                + 1e-12 * (1.0 + b64.abs() + rad64 + r_thresh);
            if d64 - rad64 > b64 - r_thresh + err_row {
                return true;
            }
        }
        if dot + rad <= b32 - 1e-5 * (1.0 + b32.abs() + rad) {
            continue;
        }
        let rid = id_base + (i as u32);
        let pos = active_ids.len();
        if pos < lp32_row_cap {
            for k in 0..pf {
                lp32.a_cols[k].0[pos] = r32[k];
            }
            lp32.b_col.0[pos] = b32;
        }
        active_ids.push(rid);
        if let Some((best_v, best_id)) = best_opp.as_mut() {
            let viol = dot - b32;
            if viol > **best_v {
                **best_v = viol;
                **best_id = rid;
            }
        }
    }
    false
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum OverlapPairStep {
    Continue,
    RebuildTriggered,
    TimedOut,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum DualTreeTask {
    SelfNode(usize),
    PairNodes(usize, usize),
}

#[derive(Copy, Clone, Eq, PartialEq)]
struct ScoredTask {
    cost: u64,
    seq: usize,
    task: DualTreeTask,
}

impl Ord for ScoredTask {
    fn cmp(&self, other: &Self) -> CmpOrdering {
        self.cost
            .cmp(&other.cost)
            .then_with(|| other.seq.cmp(&self.seq))
    }
}

impl PartialOrd for ScoredTask {
    fn partial_cmp(&self, other: &Self) -> Option<CmpOrdering> {
        Some(self.cmp(other))
    }
}

struct OverlapWorkerScratch {
    cheb_scratch: ChebLpScratch,
    z1: Vec<f64>,
    z2: Vec<f64>,
    c_full: Vec<f64>,
    int_lo_dyn: Vec<f64>,
    int_hi_dyn: Vec<f64>,
    active_ids: Vec<u32>,
    sub_ids: Vec<u32>,
    sub_scored: Vec<(f32, u32)>,
    u_int_free: Vec<f64>,
    b_int_unit: Vec<f64>,
    s2_lp_a: Vec<f64>,
    s2_lp_b: Vec<f64>,
    s2_stack_lp: StackDualSimplex64,
    lp32: Box<FastChebSimplex32>,
    task_stack: Vec<DualTreeTask>,
}

impl OverlapWorkerScratch {
    fn new(n: usize, p: usize, pf: usize) -> Self {
        Self {
            cheb_scratch: ChebLpScratch::new(),
            z1: vec![0.0f64; n],
            z2: vec![0.0f64; n],
            c_full: vec![0.0f64; p],
            int_lo_dyn: vec![0.0f64; pf],
            int_hi_dyn: vec![0.0f64; pf],
            active_ids: Vec::with_capacity(64),
            sub_ids: Vec::with_capacity(FAST_LP32_MAX_M),
            sub_scored: Vec::with_capacity(64),
            u_int_free: Vec::with_capacity(64 * pf.max(1)),
            b_int_unit: Vec::with_capacity(64),
            s2_lp_a: Vec::with_capacity(512),
            s2_lp_b: Vec::with_capacity(64),
            s2_stack_lp: StackDualSimplex64::new(),
            lp32: FastChebSimplex32::new_boxed(),
            task_stack: Vec::with_capacity(256),
        }
    }
}

/// Full unpruned H-rep final verification (Layer 4c): ALWAYS runs before counting an `overlap_error`.
#[allow(clippy::too_many_arguments)]
fn verify_overlap_full_unpruned(
    raw: &MpqpRaw,
    sol: &ExplicitSolution,
    dom: &RawNormDomain,
    regions: &[NormalizedRegion],
    config: &VerifyConfig,
    r1: usize,
    r2: usize,
    r_thresh: f64,
    deadline: Option<Instant>,
    timed_out: &AtomicBool,
    remaining_cap: usize,
    ws: &mut OverlapWorkerScratch,
    acc: &mut LocalVerifyAcc,
) -> OverlapPairStep {
    if deadline.is_some_and(|dl| Instant::now() >= dl) {
        timed_out.store(true, Ordering::Relaxed);
        return OverlapPairStep::TimedOut;
    }
    let (p, pf, n) = (dom.p, dom.free_dims.len(), raw.n);
    ws.u_int_free.clear();
    ws.b_int_unit.clear();
    for &ri in &[r1, r2] {
        let reg = &regions[ri];
        for i in 0..reg.q {
            if reg.valid_row[i] {
                let u = &reg.unit_a[i * p..(i + 1) * p];
                for &fj in &dom.free_dims {
                    ws.u_int_free.push(u[fj]);
                }
                ws.b_int_unit.push(reg.unit_b[i]);
            }
        }
    }
    for i in 0..dom.n_ath {
        let (row, inv) = (&dom.ath_norm[i * p..(i + 1) * p], 1.0 / dom.ath_norms[i]);
        for &fj in &dom.free_dims {
            ws.u_int_free.push(row[fj] * inv);
        }
        ws.b_int_unit.push(dom.bth_norm[i] * inv);
    }
    let q_tot = ws.b_int_unit.len();
    let mut res = solve_chebyshev_ball_lp_fast_opts(
        &mut ws.cheb_scratch,
        &ws.u_int_free,
        &ws.b_int_unit,
        None,
        q_tot,
        pf,
        true,
        true,
        true,
        r_thresh,
    );
    if res.status == ChebStatus::Optimal && res.r_upper_64 > r_thresh && res.r_lower_64 <= r_thresh
    {
        res = solve_chebyshev_ball_lp(&ws.u_int_free, &ws.b_int_unit, None, q_tot, pf, true);
    }
    if res.status != ChebStatus::Optimal || res.r_lower_64 <= r_thresh {
        return OverlapPairStep::Continue;
    }

    let mut laws_agree = false;
    if let (Some((f1, g1)), Some((f2, g2))) = (sol.region_law(r1), sol.region_law(r2)) {
        ws.c_full.fill(0.0);
        for (k, &oj) in dom.free_dims.iter().enumerate() {
            if k < res.center.len() {
                ws.c_full[oj] = res.center[k];
            }
        }
        let th_orig = dom.norm_to_orig(&ws.c_full);
        eval_law_eft(f1, g1, n, p, &th_orig, &mut ws.z1);
        eval_law_eft(f2, g2, n, p, &th_orig, &mut ws.z2);
        let (mut pt_diff, mut scale) = (0.0f64, 1.0f64);
        for i in 0..n {
            pt_diff = pt_diff.max((ws.z1[i] - ws.z2[i]).abs());
            scale = scale.max(ws.z1[i].abs()).max(ws.z2[i].abs());
        }
        if pt_diff <= config.overlap_law_tol * scale
            && normalized_law_diff(f1, g1, f2, g2, dom, n) <= config.overlap_law_tol * scale
        {
            laws_agree = true;
        }
    }
    if !laws_agree {
        acc.overlap_errors += 1;
        acc.push_tagged_reason(
            (r1, r2),
            format!(
                "[overlap] regions ({r1}, {r2}) overlap with certified r_norm={:.3e} > thresh={r_thresh:.3e} and distinct laws",
                res.r_lower_64
            ),
            remaining_cap,
        );
    }
    OverlapPairStep::Continue
}

/// 5-layer zero-trust pairwise auditor on canonical pair `(ord1, ord2)` (`r1 < r2`, both Optimal).
#[allow(clippy::too_many_arguments)]
fn audit_overlap_pair_arena(
    raw: &MpqpRaw,
    sol: &ExplicitSolution,
    dom: &RawNormDomain,
    regions: &[NormalizedRegion],
    bvh: &OverlapBvh,
    arena: &OverlapHrepArena,
    config: &VerifyConfig,
    ord1: usize,
    ord2: usize,
    r1: usize,
    r2: usize,
    r_thresh: f64,
    deadline: Option<Instant>,
    allow_rebuild: bool,
    unsep_total: &AtomicUsize,
    need_rebuild: &AtomicBool,
    timed_out: &AtomicBool,
    remaining_cap: usize,
    ws: &mut OverlapWorkerScratch,
    acc: &mut LocalVerifyAcc,
) -> OverlapPairStep {
    let (pf, d_ext, stride, n) = (arena.pf, arena.d_ext, arena.stride, raw.n);
    let min_diam_safe = (2.0 * r_thresh * (1.0 - 1e-12) - 1e-14).max(0.0);

    // Rare high-dimension (`pf > MAX_AXIS_D = 31`) fallback path: exact f64 slabs + Layer 1a + Layer 3 + full H-rep LP.
    debug_assert!(bvh.use_free_proj && bvh.d_ext == pf + bvh.slab_dirs.len());
    if pf > MAX_AXIS_D {
        if !bvh.pair_passes_slabs(r1, r2, min_diam_safe) {
            return OverlapPairStep::Continue;
        }
        for (k, &fj) in dom.free_dims.iter().enumerate() {
            let il = regions[r1].aabb_lo[fj].max(regions[r2].aabb_lo[fj]);
            let ih = regions[r1].aabb_hi[fj].min(regions[r2].aabb_hi[fj]);
            if 0.5 * (ih - il) <= r_thresh - 1e-11 {
                return OverlapPairStep::Continue;
            }
            ws.int_lo_dyn[k] = il;
            ws.int_hi_dyn[k] = ih;
        }
        if separated_by_antiparallel_arena(
            arena,
            ord1,
            ord2,
            &ws.int_lo_dyn,
            &ws.int_hi_dyn,
            r_thresh,
        ) {
            return OverlapPairStep::Continue;
        }
        if let (Some((f1, g1)), Some((f2, g2))) = (sol.region_law(r1), sol.region_law(r2)) {
            let (law_diff, z_center_scale) = normalized_law_diff_with_scale(f1, g1, f2, g2, dom, n);
            if z_center_scale.is_finite() && law_diff <= config.overlap_law_tol * z_center_scale {
                return OverlapPairStep::Continue;
            }
        }
        return verify_overlap_full_unpruned(
            raw,
            sol,
            dom,
            regions,
            config,
            r1,
            r2,
            r_thresh,
            deadline,
            timed_out,
            remaining_cap,
            ws,
            acc,
        );
    }

    // Build conservative intersection coordinate AABB directly from L1-hot `ord_lo_f32 / ord_hi_f32`
    // (`ord_lo_f32 <= reg_lo` & `ord_hi_f32 >= reg_hi` strictly -> zero random cache misses into `bvh.reg_lo`).
    let (mut lo, mut hi) = ([0.0f64; MAX_AXIS_D], [0.0f64; MAX_AXIS_D]);
    let (ob1, ob2) = (ord1 * d_ext, ord2 * d_ext);
    let mut min_box_w = f64::INFINITY;
    for k in 0..pf {
        let il = (arena.ord_lo_f32[ob1 + k] as f64).max(arena.ord_lo_f32[ob2 + k] as f64);
        let ih = (arena.ord_hi_f32[ob1 + k] as f64).min(arena.ord_hi_f32[ob2 + k] as f64);
        let w = ih - il;
        if 0.5 * w <= r_thresh - 1e-11 {
            return OverlapPairStep::Continue;
        }
        lo[k] = il;
        hi[k] = ih;
        min_box_w = min_box_w.min(w);
    }

    // Layer 1a: Contiguous ascending `proj_f32` two-pointer antiparallel facet dual certificate.
    if separated_by_antiparallel_arena(arena, ord1, ord2, &lo[..pf], &hi[..pf], r_thresh) {
        return OverlapPairStep::Continue;
    }

    // Phase 1 -> Phase 2 slab-rebuild trigger for medium oblique problems (`64 <= nr < 1024`).
    if allow_rebuild && pf >= 2 && unsep_total.fetch_add(1, Ordering::Relaxed) + 1 >= 32 {
        need_rebuild.store(true, Ordering::Relaxed);
        return OverlapPairStep::RebuildTriggered;
    }

    // Layer 1b: Single-pass `f32` fused scan with exact `f64` 1-row AABB check, midpoint violation
    // tracking, and ZERO-COPY direct preloading into `ws.lp32.a_cols / b_col` + `ws.active_ids`.
    let (mut mid, mut half) = ([0.0f64; MAX_AXIS_D], [0.0f64; MAX_AXIS_D]);
    let (mut mid32, mut half32) = ([0.0f32; MAX_AXIS_D], [0.0f32; MAX_AXIS_D]);
    for k in 0..pf {
        mid[k] = 0.5 * (lo[k] + hi[k]);
        half[k] = 0.5 * (hi[k] - lo[k]);
        mid32[k] = mid[k] as f32;
        half32[k] = half[k] as f32;
    }

    let can_preload_lp32 = pf < STACK_LP32_MAX_D;
    let lp32_row_cap = if can_preload_lp32 { FAST_LP32_MAX_M } else { 0 };
    ws.active_ids.clear();
    let (mut opp1_v, mut opp1_id) = (-f32::INFINITY, u32::MAX);
    let (mut opp2_v, mut opp2_id) = (-f32::INFINITY, u32::MAX);
    let r_thresh_32 = r_thresh as f32;
    let c1_32 = &arena.centers_f32[ord1 * pf..(ord1 + 1) * pf];
    let c2_32 = &arena.centers_f32[ord2 * pf..(ord2 + 1) * pf];

    let (m1, m2) = (arena.meta[ord1], arena.meta[ord2]);
    let (s1, len1) = (m1.row_start as usize, m1.row_len as usize);
    let (s2, len2) = (m2.row_start as usize, m2.row_len as usize);
    if scan_box_rows_layer1b(
        &arena.rows_ab_f32[s1 * stride..(s1 + len1) * stride],
        &arena.rows_ab[s1 * stride..(s1 + len1) * stride],
        len1,
        m1.row_start,
        pf,
        &mid[..pf],
        &half[..pf],
        &mid32[..pf],
        &half32[..pf],
        r_thresh,
        r_thresh_32,
        lp32_row_cap,
        &mut ws.active_ids,
        &mut ws.lp32,
        Some((&mut opp1_v, &mut opp1_id)),
    ) || scan_box_rows_layer1b(
        &arena.rows_ab_f32[s2 * stride..(s2 + len2) * stride],
        &arena.rows_ab[s2 * stride..(s2 + len2) * stride],
        len2,
        m2.row_start,
        pf,
        &mid[..pf],
        &half[..pf],
        &mid32[..pf],
        &half32[..pf],
        r_thresh,
        r_thresh_32,
        lp32_row_cap,
        &mut ws.active_ids,
        &mut ws.lp32,
        Some((&mut opp2_v, &mut opp2_id)),
    ) || scan_box_rows_layer1b(
        &arena.dom_rows_ab_f32[..dom.n_ath * stride],
        &arena.dom_rows_ab[..dom.n_ath * stride],
        dom.n_ath,
        DOM_ROW_BIT,
        pf,
        &mid[..pf],
        &half[..pf],
        &mid32[..pf],
        &half32[..pf],
        r_thresh,
        r_thresh_32,
        lp32_row_cap,
        &mut ws.active_ids,
        &mut ws.lp32,
        None,
    ) {
        return OverlapPairStep::Continue;
    }

    // Fast 2-facet Farkas check ONLY when midpoint violates at least one top facet.
    if opp1_id != u32::MAX && opp2_id != u32::MAX && (opp1_v > -1e-4 || opp2_v > -1e-4) {
        let do_f64_lam = if min_box_w < 1e-2 || pf <= 4 {
            true
        } else {
            let off1 = (opp1_id as usize) * stride;
            let off2 = (opp2_id as usize) * stride;
            let u1_32 = &arena.rows_ab_f32[off1..off1 + stride];
            let u2_32 = &arena.rows_ab_f32[off2..off2 + stride];
            let mut sum_res = 0.0f32;
            for k in 0..pf {
                let wk = 0.5 * (u1_32[k] + u2_32[k]);
                sum_res += -wk * mid32[k] + wk.abs() * half32[k];
            }
            0.5 * (u1_32[pf] + u2_32[pf]) + sum_res <= r_thresh_32 + 1e-3
        };
        if do_f64_lam {
            let r1_f = arena.get_row_f64(opp1_id);
            let r2_f = arena.get_row_f64(opp2_id);
            let hit = if min_box_w < 1e-2 || pf <= 4 {
                separated_by_opt_lambda(
                    &r1_f[..pf],
                    r1_f[pf],
                    &r2_f[..pf],
                    r2_f[pf],
                    &lo[..pf],
                    &hi[..pf],
                    &half[..pf],
                    r_thresh,
                )
            } else {
                eval_lambda_farkas(
                    &r1_f[..pf],
                    r1_f[pf],
                    &r2_f[..pf],
                    r2_f[pf],
                    &lo[..pf],
                    &hi[..pf],
                    r_thresh,
                    0.5,
                )
            };
            if hit {
                return OverlapPairStep::Continue;
            }
        }
    }

    let mut n_active = ws.active_ids.len();
    // Layer 2 (thin-box sliver/wedge killer + overflow-row compaction): runs on genuinely thin boxes
    // (`min_box_w < 5e-4`) or when `n_active > lp32_row_cap`, crushing `r* = 0` oblique wedges cleanly.
    if (min_box_w < 5e-4 || n_active > lp32_row_cap) && n_active > 0 {
        let mut slab_halfspaces = [[0.0f64; MAX_AXIS_D + 1]; 4];
        let mut n_slab_hs = 0usize;
        if !bvh.slab_dirs.is_empty() {
            let (mut best_m, mut best_w) = ([usize::MAX; 2], [f64::INFINITY; 2]);
            for m in 0..bvh.slab_dirs.len() {
                let d_idx = pf + m;
                let slo = (arena.ord_lo_f32[ob1 + d_idx] as f64)
                    .max(arena.ord_lo_f32[ob2 + d_idx] as f64);
                let shi = (arena.ord_hi_f32[ob1 + d_idx] as f64)
                    .min(arena.ord_hi_f32[ob2 + d_idx] as f64);
                let w = shi - slo;
                if !w.is_finite() {
                    continue;
                }
                if w < best_w[0] {
                    best_w[1] = best_w[0];
                    best_m[1] = best_m[0];
                    best_w[0] = w;
                    best_m[0] = m;
                } else if w < best_w[1] {
                    best_w[1] = w;
                    best_m[1] = m;
                }
            }
            for &m in &best_m {
                if m == usize::MAX {
                    continue;
                }
                let d_idx = pf + m;
                let slo = (arena.ord_lo_f32[ob1 + d_idx] as f64)
                    .max(arena.ord_lo_f32[ob2 + d_idx] as f64);
                let shi = (arena.ord_hi_f32[ob1 + d_idx] as f64)
                    .min(arena.ord_hi_f32[ob2 + d_idx] as f64);
                let v = &bvh.slab_dirs[m][..pf];
                slab_halfspaces[n_slab_hs][..pf].copy_from_slice(v);
                slab_halfspaces[n_slab_hs][pf] = shi;
                n_slab_hs += 1;
                for k in 0..pf {
                    slab_halfspaces[n_slab_hs][k] = -v[k];
                }
                slab_halfspaces[n_slab_hs][pf] = -slo;
                n_slab_hs += 1;
            }
        }
        let mut compacted = false;
        for _round in 0..2 {
            let mut round_delta = 0.0f64;
            for sh in &slab_halfspaces[..n_slab_hs] {
                match point_fbbt_row(&sh[..pf], sh[pf], pf, r_thresh, &mut lo, &mut hi) {
                    Ok(Some(d)) => round_delta = round_delta.max(d),
                    Ok(None) => {}
                    Err(()) => return OverlapPairStep::Continue,
                }
            }
            let mut idx = 0usize;
            while idx < n_active {
                let row = arena.get_row_f64(ws.active_ids[idx]);
                match point_fbbt_row(&row[..pf], row[pf], pf, r_thresh, &mut lo, &mut hi) {
                    Err(()) => return OverlapPairStep::Continue,
                    Ok(None) => {
                        ws.active_ids.swap_remove(idx);
                        n_active -= 1;
                        compacted = true;
                    }
                    Ok(Some(d)) => {
                        round_delta = round_delta.max(d);
                        idx += 1;
                    }
                }
            }
            if round_delta < 1e-6 {
                break;
            }
        }

        // Temporary-copy Center-FBBT (2 rounds) on genuinely thin boxes.
        if n_active > 0 || n_slab_hs > 0 {
            let (mut lc, mut hc) = ([0.0f64; MAX_AXIS_D], [0.0f64; MAX_AXIS_D]);
            let r_pad = (r_thresh - 1e-12).max(0.0);
            for k in 0..pf {
                lc[k] = lo[k] + r_pad;
                hc[k] = hi[k] - r_pad;
                if lc[k] > hc[k] {
                    return OverlapPairStep::Continue;
                }
            }
            for _round in 0..2 {
                let mut round_delta = 0.0f64;
                for sh in &slab_halfspaces[..n_slab_hs] {
                    match center_fbbt_row(&sh[..pf], sh[pf], pf, r_thresh, &mut lc, &mut hc) {
                        Ok(d) => round_delta = round_delta.max(d),
                        Err(()) => return OverlapPairStep::Continue,
                    }
                }
                for idx in 0..n_active {
                    let row = arena.get_row_f64(ws.active_ids[idx]);
                    match center_fbbt_row(&row[..pf], row[pf], pf, r_thresh, &mut lc, &mut hc) {
                        Ok(d) => round_delta = round_delta.max(d),
                        Err(()) => return OverlapPairStep::Continue,
                    }
                }
                if round_delta < 1e-6 {
                    break;
                }
            }
        }
        // If Layer 2 compacted `active_ids`, refresh the preloaded `lp32` columns.
        if compacted && n_active <= lp32_row_cap {
            for (pos, &id) in ws.active_ids.iter().enumerate() {
                let row = arena.get_row_f64(id);
                for k in 0..pf {
                    ws.lp32.a_cols[k].0[pos] = row[k] as f32;
                }
                ws.lp32.b_col.0[pos] = row[pf] as f32;
            }
        }
    }

    // Layer 4a (PRIMARY FAST SEPARATOR — runs BEFORE cold `sol.f_z` reads!):
    // 1) Preloaded AVX2/scalar `f32` Tile-of-8 Dual Simplex + L1-hot / exact `f64` basis certification.
    //    When `n_active > lp32_row_cap`, run a sound Carathéodory subset of the `lp32_row_cap`
    //    strongest facing rows (`P(full) ⊆ P(sub)` => certified `r_cheb(sub) <= r_thresh` proves separation).
    if n_active > 0 && n_active <= lp32_row_cap {
        if separated_by_fast_lp32_preloaded(
            arena,
            &ws.active_ids,
            n_active,
            pf,
            &lo[..pf],
            &hi[..pf],
            r_thresh,
            &mut ws.lp32,
        ) {
            return OverlapPairStep::Continue;
        }
    } else if n_active > lp32_row_cap && lp32_row_cap >= 4 {
        let s1_end = m1.row_start + m1.row_len;
        let s2_end = m2.row_start + m2.row_len;
        ws.sub_scored.clear();
        for &id in &ws.active_ids[..n_active] {
            let (r32, ref_c) = if (id & DOM_ROW_BIT) != 0 {
                let off = ((id & !DOM_ROW_BIT) as usize) * stride;
                (&arena.dom_rows_ab_f32[off..off + stride], &mid32[..pf])
            } else {
                let off = (id as usize) * stride;
                let rc = if id >= m1.row_start && id < s1_end {
                    c2_32
                } else if id >= m2.row_start && id < s2_end {
                    c1_32
                } else {
                    &mid32[..pf]
                };
                (&arena.rows_ab_f32[off..off + stride], rc)
            };
            let mut dot = 0.0f32;
            for k in 0..pf {
                dot += r32[k] * ref_c[k];
            }
            ws.sub_scored.push((dot - r32[pf], id));
        }
        ws.sub_scored.select_nth_unstable_by(lp32_row_cap, |a, b| {
            b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1))
        });
        ws.sub_ids.clear();
        for (pos, &(_, id)) in ws.sub_scored[..lp32_row_cap].iter().enumerate() {
            ws.sub_ids.push(id);
            let r32 = if (id & DOM_ROW_BIT) != 0 {
                let off = ((id & !DOM_ROW_BIT) as usize) * stride;
                &arena.dom_rows_ab_f32[off..off + stride]
            } else {
                let off = (id as usize) * stride;
                &arena.rows_ab_f32[off..off + stride]
            };
            for k in 0..pf {
                ws.lp32.a_cols[k].0[pos] = r32[k];
            }
            ws.lp32.b_col.0[pos] = r32[pf];
        }
        if separated_by_fast_lp32_preloaded(
            arena,
            &ws.sub_ids,
            lp32_row_cap,
            pf,
            &lo[..pf],
            &hi[..pf],
            r_thresh,
            &mut ws.lp32,
        ) {
            return OverlapPairStep::Continue;
        }
    }

    // 2) Exact `f64` slab check + deferred Layer 3 (`normalized_law_diff_with_scale`, ONLY reached on `< 0.5%` pairs!).
    if !bvh.pair_passes_slabs(r1, r2, min_diam_safe) {
        return OverlapPairStep::Continue;
    }
    if let (Some((f1, g1)), Some((f2, g2))) = (sol.region_law(r1), sol.region_law(r2)) {
        let (law_diff, z_center_scale) = normalized_law_diff_with_scale(f1, g1, f2, g2, dom, n);
        if z_center_scale.is_finite() && law_diff <= config.overlap_law_tol * z_center_scale {
            return OverlapPairStep::Continue;
        }
    }

    // 3) `f64` StackDualSimplex64 fallback (for `m_lp > 64` or `f32` degeneracy), then directly to Layer 4c.
    if separated_by_stack_cheb_active(
        arena,
        &ws.active_ids,
        n_active,
        pf,
        &lo[..pf],
        &hi[..pf],
        r_thresh,
        &mut ws.s2_lp_a,
        &mut ws.s2_lp_b,
        &mut ws.s2_stack_lp,
    ) {
        return OverlapPairStep::Continue;
    }

    // Layer 4c: Full unpruned H-rep final verification before counting any `overlap_errors`.
    verify_overlap_full_unpruned(
        raw,
        sol,
        dom,
        regions,
        config,
        r1,
        r2,
        r_thresh,
        deadline,
        timed_out,
        remaining_cap,
        ws,
        acc,
    )
}

#[inline]
fn task_cost(nodes: &[OverlapBvhNode], task: DualTreeTask) -> u64 {
    match task {
        DualTreeTask::SelfNode(u) => {
            let c = nodes[u].count() as u64;
            c.saturating_mul(c.saturating_sub(1)) / 2
        }
        DualTreeTask::PairNodes(u, v) => (nodes[u].count() as u64) * (nodes[v].count() as u64),
    }
}

#[inline]
fn task_is_leaf(nodes: &[OverlapBvhNode], task: DualTreeTask) -> bool {
    match task {
        DualTreeTask::SelfNode(u) => nodes[u].is_leaf(),
        DualTreeTask::PairNodes(u, v) => nodes[u].is_leaf() && nodes[v].is_leaf(),
    }
}

/// Expand top-level Dual-Tree tasks until `~target_tasks` tasks are ready, sorted by LPT (cost descending).
fn build_lpt_dual_tree_tasks(bvh: &OverlapBvh, target_tasks: usize) -> Vec<DualTreeTask> {
    if bvh.nodes.is_empty() {
        return Vec::new();
    }
    if target_tasks <= 1 {
        return vec![DualTreeTask::SelfNode(0)];
    }
    let d_ext = bvh.d_ext;
    let nodes = &bvh.nodes;
    let mut seq = 0usize;
    let mut heap = BinaryHeap::with_capacity(target_tasks * 2);
    let mut finished: Vec<ScoredTask> = Vec::with_capacity(target_tasks);

    let push_if_overlapping =
        |heap: &mut BinaryHeap<ScoredTask>, seq: &mut usize, task: DualTreeTask| {
            if let DualTreeTask::PairNodes(u, v) = task {
                let nu = &nodes[u];
                let nv = &nodes[v];
                let min_diam_safe = min_diam_safe_for_radii(nu.min_r, nv.min_r);
                let first_d = if !nu.is_leaf() {
                    nu.split_d as usize
                } else {
                    nv.split_d as usize
                };
                if !slabs_overlap_f32(
                    &bvh.node_lo_f32[u * d_ext..(u + 1) * d_ext],
                    &bvh.node_hi_f32[u * d_ext..(u + 1) * d_ext],
                    &bvh.node_lo_f32[v * d_ext..(v + 1) * d_ext],
                    &bvh.node_hi_f32[v * d_ext..(v + 1) * d_ext],
                    min_diam_safe,
                    first_d,
                ) {
                    return;
                }
            }
            let cost = task_cost(nodes, task);
            if cost == 0 {
                return;
            }
            *seq += 1;
            heap.push(ScoredTask {
                cost,
                seq: *seq,
                task,
            });
        };

    push_if_overlapping(&mut heap, &mut seq, DualTreeTask::SelfNode(0));
    let max_expansions = target_tasks.saturating_mul(8);
    let mut expansions = 0usize;
    while !heap.is_empty()
        && heap.len() + finished.len() < target_tasks
        && expansions < max_expansions
    {
        let top = heap.pop().unwrap();
        if task_is_leaf(nodes, top.task) {
            finished.push(top);
            continue;
        }
        expansions += 1;
        match top.task {
            DualTreeTask::SelfNode(u) => {
                let nu = &nodes[u];
                let (l, r, mid) = (nu.left as usize, nu.right as usize, nu.mid);
                push_if_overlapping(&mut heap, &mut seq, DualTreeTask::SelfNode(l));
                push_if_overlapping(&mut heap, &mut seq, DualTreeTask::SelfNode(r));
                if !nu.disjoint_lr {
                    push_if_overlapping(&mut heap, &mut seq, DualTreeTask::PairNodes(l, r));
                }
                if mid != u32::MAX {
                    let m = mid as usize;
                    push_if_overlapping(&mut heap, &mut seq, DualTreeTask::SelfNode(m));
                    push_if_overlapping(&mut heap, &mut seq, DualTreeTask::PairNodes(l, m));
                    push_if_overlapping(&mut heap, &mut seq, DualTreeTask::PairNodes(r, m));
                }
            }
            DualTreeTask::PairNodes(u, v) => {
                let (nu, nv) = (&nodes[u], &nodes[v]);
                let split_u = !nu.is_leaf() && (nv.is_leaf() || nu.count() >= nv.count());
                if split_u {
                    push_if_overlapping(
                        &mut heap,
                        &mut seq,
                        DualTreeTask::PairNodes(nu.left as usize, v),
                    );
                    push_if_overlapping(
                        &mut heap,
                        &mut seq,
                        DualTreeTask::PairNodes(nu.right as usize, v),
                    );
                    if nu.mid != u32::MAX {
                        push_if_overlapping(
                            &mut heap,
                            &mut seq,
                            DualTreeTask::PairNodes(nu.mid as usize, v),
                        );
                    }
                } else {
                    push_if_overlapping(
                        &mut heap,
                        &mut seq,
                        DualTreeTask::PairNodes(u, nv.left as usize),
                    );
                    push_if_overlapping(
                        &mut heap,
                        &mut seq,
                        DualTreeTask::PairNodes(u, nv.right as usize),
                    );
                    if nv.mid != u32::MAX {
                        push_if_overlapping(
                            &mut heap,
                            &mut seq,
                            DualTreeTask::PairNodes(u, nv.mid as usize),
                        );
                    }
                }
            }
        }
    }
    finished.extend(heap);
    finished.sort_by(|a, b| b.cost.cmp(&a.cost).then_with(|| a.seq.cmp(&b.seq)));
    finished.into_iter().map(|st| st.task).collect()
}

/// Execute one Dual-Tree task to completion using an iterative explicit stack and L1 leaf blocks (`<= 8x8`).
#[allow(clippy::too_many_arguments)]
fn execute_dual_tree_task(
    root_task: DualTreeTask,
    raw: &MpqpRaw,
    sol: &ExplicitSolution,
    dom: &RawNormDomain,
    regions: &[NormalizedRegion],
    bvh: &OverlapBvh,
    arena: &OverlapHrepArena,
    config: &VerifyConfig,
    deadline: Option<Instant>,
    allow_rebuild: bool,
    unsep_total: &AtomicUsize,
    need_rebuild: &AtomicBool,
    timed_out: &AtomicBool,
    remaining_cap: usize,
    ws: &mut OverlapWorkerScratch,
    acc: &mut LocalVerifyAcc,
) -> bool {
    let nodes = &bvh.nodes;
    let d_ext = bvh.d_ext;
    ws.task_stack.clear();
    ws.task_stack.push(root_task);
    let mut step_counter = 0usize;

    while let Some(task) = ws.task_stack.pop() {
        step_counter += 1;
        if (step_counter & 15) == 0 {
            if timed_out.load(Ordering::Relaxed)
                || (allow_rebuild && need_rebuild.load(Ordering::Relaxed))
            {
                return false;
            }
            if deadline.is_some_and(|dl| Instant::now() >= dl) {
                timed_out.store(true, Ordering::Relaxed);
                return false;
            }
        }
        match task {
            DualTreeTask::SelfNode(u) => {
                let nu = &nodes[u];
                if nu.is_leaf() {
                    let (start, end) = (nu.leaf_start as usize, nu.leaf_end as usize);
                    for a in start..end {
                        let ma = arena.meta[a];
                        if !ma.optimal {
                            continue;
                        }
                        let lo_a = &arena.ord_lo_f32[a * d_ext..(a + 1) * d_ext];
                        let hi_a = &arena.ord_hi_f32[a * d_ext..(a + 1) * d_ext];
                        for b in (a + 1)..end {
                            let mb = arena.meta[b];
                            if !mb.optimal {
                                continue;
                            }
                            let min_r = ma.r_lower_64.min(mb.r_lower_64);
                            let r_thresh = 1e-7_f64.max(1e-5 * min_r);
                            let min_diam_safe = (2.0 * r_thresh * (1.0 - 1e-12) - 1e-14).max(0.0);
                            if !slabs_overlap_f32(
                                lo_a,
                                hi_a,
                                &arena.ord_lo_f32[b * d_ext..(b + 1) * d_ext],
                                &arena.ord_hi_f32[b * d_ext..(b + 1) * d_ext],
                                min_diam_safe,
                                0,
                            ) {
                                continue;
                            }
                            let (ra, rb) = (ma.orig_id as usize, mb.orig_id as usize);
                            let (ord1, ord2, r1, r2) = if ra < rb {
                                (a, b, ra, rb)
                            } else {
                                (b, a, rb, ra)
                            };
                            match audit_overlap_pair_arena(
                                raw,
                                sol,
                                dom,
                                regions,
                                bvh,
                                arena,
                                config,
                                ord1,
                                ord2,
                                r1,
                                r2,
                                r_thresh,
                                deadline,
                                allow_rebuild,
                                unsep_total,
                                need_rebuild,
                                timed_out,
                                remaining_cap,
                                ws,
                                acc,
                            ) {
                                OverlapPairStep::Continue => {}
                                OverlapPairStep::RebuildTriggered | OverlapPairStep::TimedOut => {
                                    return false;
                                }
                            }
                        }
                    }
                } else {
                    let (l, r, mid) = (nu.left as usize, nu.right as usize, nu.mid);
                    if mid != u32::MAX {
                        let m = mid as usize;
                        ws.task_stack.push(DualTreeTask::PairNodes(r, m));
                        ws.task_stack.push(DualTreeTask::PairNodes(l, m));
                        ws.task_stack.push(DualTreeTask::SelfNode(m));
                    }
                    if !nu.disjoint_lr {
                        ws.task_stack.push(DualTreeTask::PairNodes(l, r));
                    }
                    ws.task_stack.push(DualTreeTask::SelfNode(r));
                    ws.task_stack.push(DualTreeTask::SelfNode(l));
                }
            }
            DualTreeTask::PairNodes(u, v) => {
                let (nu, nv) = (&nodes[u], &nodes[v]);
                let min_diam_safe = min_diam_safe_for_radii(nu.min_r, nv.min_r);
                let first_d = if !nu.is_leaf() {
                    nu.split_d as usize
                } else {
                    nv.split_d as usize
                };
                if !slabs_overlap_f32(
                    &bvh.node_lo_f32[u * d_ext..(u + 1) * d_ext],
                    &bvh.node_hi_f32[u * d_ext..(u + 1) * d_ext],
                    &bvh.node_lo_f32[v * d_ext..(v + 1) * d_ext],
                    &bvh.node_hi_f32[v * d_ext..(v + 1) * d_ext],
                    min_diam_safe,
                    first_d,
                ) {
                    continue;
                }
                if nu.is_leaf() && nv.is_leaf() {
                    let (us, ue) = (nu.leaf_start as usize, nu.leaf_end as usize);
                    let (vs, ve) = (nv.leaf_start as usize, nv.leaf_end as usize);
                    for a in us..ue {
                        let ma = arena.meta[a];
                        if !ma.optimal {
                            continue;
                        }
                        let lo_a = &arena.ord_lo_f32[a * d_ext..(a + 1) * d_ext];
                        let hi_a = &arena.ord_hi_f32[a * d_ext..(a + 1) * d_ext];
                        for b in vs..ve {
                            let mb = arena.meta[b];
                            if !mb.optimal {
                                continue;
                            }
                            let min_r = ma.r_lower_64.min(mb.r_lower_64);
                            let r_thresh = 1e-7_f64.max(1e-5 * min_r);
                            let min_diam_pair = (2.0 * r_thresh * (1.0 - 1e-12) - 1e-14).max(0.0);
                            if !slabs_overlap_f32(
                                lo_a,
                                hi_a,
                                &arena.ord_lo_f32[b * d_ext..(b + 1) * d_ext],
                                &arena.ord_hi_f32[b * d_ext..(b + 1) * d_ext],
                                min_diam_pair,
                                first_d,
                            ) {
                                continue;
                            }
                            let (ra, rb) = (ma.orig_id as usize, mb.orig_id as usize);
                            let (ord1, ord2, r1, r2) = if ra < rb {
                                (a, b, ra, rb)
                            } else {
                                (b, a, rb, ra)
                            };
                            match audit_overlap_pair_arena(
                                raw,
                                sol,
                                dom,
                                regions,
                                bvh,
                                arena,
                                config,
                                ord1,
                                ord2,
                                r1,
                                r2,
                                r_thresh,
                                deadline,
                                allow_rebuild,
                                unsep_total,
                                need_rebuild,
                                timed_out,
                                remaining_cap,
                                ws,
                                acc,
                            ) {
                                OverlapPairStep::Continue => {}
                                OverlapPairStep::RebuildTriggered | OverlapPairStep::TimedOut => {
                                    return false;
                                }
                            }
                        }
                    }
                } else {
                    let split_u = !nu.is_leaf() && (nv.is_leaf() || nu.count() >= nv.count());
                    if split_u {
                        if nu.mid != u32::MAX {
                            ws.task_stack
                                .push(DualTreeTask::PairNodes(nu.mid as usize, v));
                        }
                        ws.task_stack
                            .push(DualTreeTask::PairNodes(nu.right as usize, v));
                        ws.task_stack
                            .push(DualTreeTask::PairNodes(nu.left as usize, v));
                    } else {
                        if nv.mid != u32::MAX {
                            ws.task_stack
                                .push(DualTreeTask::PairNodes(u, nv.mid as usize));
                        }
                        ws.task_stack
                            .push(DualTreeTask::PairNodes(u, nv.right as usize));
                        ws.task_stack
                            .push(DualTreeTask::PairNodes(u, nv.left as usize));
                    }
                }
            }
        }
    }
    true
}

/// Unified 1T/MT LPT Dual-Tree overlap scan over `OverlapBvh` + `OverlapHrepArena`.
#[allow(clippy::too_many_arguments)]
fn run_dual_tree_overlap_scan(
    raw: &MpqpRaw,
    sol: &ExplicitSolution,
    dom: &RawNormDomain,
    regions: &[NormalizedRegion],
    bvh: &OverlapBvh,
    config: &VerifyConfig,
    eff_threads: usize,
    deadline: Option<Instant>,
    remaining_cap: usize,
    allow_rebuild: bool,
) -> (Vec<LocalVerifyAcc>, bool, bool, bool) {
    let nr = regions.len();
    let (p, pf, n) = (dom.p, dom.free_dims.len(), raw.n);
    if nr < 2 || bvh.nodes.is_empty() {
        return (Vec::new(), false, false, false);
    }
    if deadline.is_some_and(|dl| Instant::now() >= dl) {
        return (Vec::new(), false, true, false);
    }

    let (arena, arena_panicked) = OverlapHrepArena::build(dom, regions, bvh, eff_threads);
    if arena_panicked {
        return (Vec::new(), false, false, true);
    }
    if deadline.is_some_and(|dl| Instant::now() >= dl) {
        return (Vec::new(), false, true, false);
    }

    let unsep_total = AtomicUsize::new(0);
    let need_rebuild = AtomicBool::new(false);
    let timed_out = AtomicBool::new(false);

    if eff_threads <= 1 || nr < 64 {
        let mut ws = OverlapWorkerScratch::new(n, p, pf);
        let mut acc = LocalVerifyAcc::default();
        execute_dual_tree_task(
            DualTreeTask::SelfNode(0),
            raw,
            sol,
            dom,
            regions,
            bvh,
            &arena,
            config,
            deadline,
            allow_rebuild,
            &unsep_total,
            &need_rebuild,
            &timed_out,
            remaining_cap,
            &mut ws,
            &mut acc,
        );
        return (
            vec![acc],
            need_rebuild.load(Ordering::Relaxed),
            timed_out.load(Ordering::Relaxed),
            false,
        );
    }

    let target_tasks = 64 * eff_threads;
    let tasks = build_lpt_dual_tree_tasks(bvh, target_tasks);
    if tasks.is_empty() {
        return (Vec::new(), false, false, false);
    }

    let n_workers = eff_threads.min(tasks.len()).max(1);
    let next_task = AtomicUsize::new(0);
    let tasks_ref = &tasks;
    let arena_ref = &arena;
    let next_task_ref = &next_task;
    let unsep_ref = &unsep_total;
    let rebuild_ref = &need_rebuild;
    let timed_out_ref = &timed_out;

    let (accs, worker_panicked): (Vec<LocalVerifyAcc>, bool) = std::thread::scope(|scope| {
        let run_worker = || {
            let mut ws = OverlapWorkerScratch::new(n, p, pf);
            let mut acc = LocalVerifyAcc::default();
            loop {
                if timed_out_ref.load(Ordering::Relaxed)
                    || (allow_rebuild && rebuild_ref.load(Ordering::Relaxed))
                {
                    break;
                }
                if deadline.is_some_and(|dl| Instant::now() >= dl) {
                    timed_out_ref.store(true, Ordering::Relaxed);
                    break;
                }
                let ti = next_task_ref.fetch_add(1, Ordering::Relaxed);
                if ti >= tasks_ref.len() {
                    break;
                }
                if !execute_dual_tree_task(
                    tasks_ref[ti],
                    raw,
                    sol,
                    dom,
                    regions,
                    bvh,
                    arena_ref,
                    config,
                    deadline,
                    allow_rebuild,
                    unsep_ref,
                    rebuild_ref,
                    timed_out_ref,
                    remaining_cap,
                    &mut ws,
                    &mut acc,
                ) {
                    break;
                }
            }
            acc
        };
        let mut handles = Vec::with_capacity(n_workers);
        for _ in 0..n_workers {
            if let Ok(h) = std::thread::Builder::new()
                .stack_size(8 * 1024 * 1024)
                .spawn_scoped(scope, run_worker)
            {
                handles.push(h);
            }
        }
        let mut out = Vec::with_capacity(handles.len().max(1));
        let mut panicked = false;
        if handles.is_empty() {
            out.push(run_worker());
        } else {
            for h in handles {
                match h.join() {
                    Ok(acc) => out.push(acc),
                    Err(_) => panicked = true,
                }
            }
        }
        (out, panicked)
    });

    (
        accs,
        need_rebuild.load(Ordering::Relaxed),
        timed_out.load(Ordering::Relaxed),
        worker_panicked,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn audit_strict_convex_overlaps_mut(
    raw: &MpqpRaw,
    sol: &ExplicitSolution,
    dom: &RawNormDomain,
    regions: &mut [NormalizedRegion],
    config: &VerifyConfig,
    eff_threads: usize,
    deadline: Option<Instant>,
    report: &mut VerifyReport,
) -> Option<OverlapBvh> {
    let nr = regions.len();
    if nr < 2 {
        return None;
    }
    let cap = config.max_fail_reasons;
    let pf = dom.free_dims.len();
    if pf == 0 {
        if !dom.empty_domain
            && regions
                .iter()
                .filter(|r| r.cheb_lp.status == ChebStatus::Optimal)
                .count()
                >= 2
        {
            report.overlap_errors += 1;
            report.push_reason(
                "[overlap] OverlappingRegions: >= 2 feasible regions cover the 0D fixed-parameter point"
                    .to_string(),
                cap,
            );
        }
        return None;
    }

    let remaining_cap = cap.saturating_sub(report.fail_reasons.len());

    // Large partitions (`nr >= 1024`, `2 <= pf <= MAX_AXIS_D`): skip Phase 1 AABB spin and go directly
    // to parallel certified k-DOP slab tightening + 3-way Dual-Tree audit.
    if nr >= 1024 && (2..=MAX_AXIS_D).contains(&pf) {
        if deadline.is_some_and(|dl| Instant::now() >= dl) {
            report.unresolved_gaps += 1;
            report.push_reason(
                format!("[timeout] verification max_time_secs reached before overlap slab build ({nr} regions)"),
                cap,
            );
            return None;
        }
        let mut lp_tightened = vec![false; nr];
        let (bvh, slab_panicked) = OverlapBvh::build_with_certified_slabs_par(
            dom,
            regions,
            &mut lp_tightened,
            eff_threads,
            deadline,
        );
        if slab_panicked {
            report.unresolved_gaps += 1;
            report.push_reason(
                "[internal] certified slab BVH build worker terminated unexpectedly".to_string(),
                cap,
            );
            return None;
        }
        if deadline.is_some_and(|dl| Instant::now() >= dl) {
            report.unresolved_gaps += 1;
            report.push_reason(
                "[timeout] verification max_time_secs reached during certified slab BVH build"
                    .to_string(),
                cap,
            );
            return Some(bvh);
        }
        let (accs, _, timed_out, worker_panicked) = run_dual_tree_overlap_scan(
            raw,
            sol,
            dom,
            regions,
            &bvh,
            config,
            eff_threads,
            deadline,
            remaining_cap,
            false,
        );
        merge_accs_into_report(accs, report, cap);
        if worker_panicked {
            report.unresolved_gaps += 1;
            report.push_reason(
                "[internal] overlap audit worker terminated unexpectedly".to_string(),
                cap,
            );
        }
        if timed_out {
            report.unresolved_gaps += 1;
            report.push_reason(
                "[timeout] verification max_time_secs reached during overlap audit".to_string(),
                cap,
            );
        }
        return Some(bvh);
    }

    // Small/medium partitions (`nr < 1024` or `pf == 1` or `pf > MAX_AXIS_D`):
    // Unified 1T/MT Phase 1 Dual-Tree over initial FBBT BVH, upgrading to certified slabs if oblique pairs surge.
    let mut bvh = OverlapBvh::build(dom, regions);
    if deadline.is_some_and(|dl| Instant::now() >= dl) {
        report.unresolved_gaps += 1;
        report.push_reason(
            format!("[timeout] verification max_time_secs reached during overlap audit at 0/{nr}"),
            cap,
        );
        return Some(bvh);
    }
    let allow_rebuild = nr >= 64 && (2..=MAX_AXIS_D).contains(&pf);
    let (phase1_accs, rebuild_triggered, timed_out_p1, panicked_p1) = run_dual_tree_overlap_scan(
        raw,
        sol,
        dom,
        regions,
        &bvh,
        config,
        eff_threads,
        deadline,
        remaining_cap,
        allow_rebuild,
    );
    if panicked_p1 {
        merge_accs_into_report(phase1_accs, report, cap);
        report.unresolved_gaps += 1;
        report.push_reason(
            "[internal] overlap audit worker terminated unexpectedly".to_string(),
            cap,
        );
        return Some(bvh);
    }
    if timed_out_p1 {
        merge_accs_into_report(phase1_accs, report, cap);
        report.unresolved_gaps += 1;
        report.push_reason(
            "[timeout] verification max_time_secs reached during overlap audit".to_string(),
            cap,
        );
        return Some(bvh);
    }
    if !rebuild_triggered {
        merge_accs_into_report(phase1_accs, report, cap);
        return Some(bvh);
    }

    // Phase 2: Discard Phase 1 accumulators (zero double-counting), tighten all certified slabs,
    // rebuild the 3-way k-DOP BVH, and run a complete Dual-Tree scan.
    drop(phase1_accs);
    let mut lp_tightened = vec![false; nr];
    let (rebuilt_bvh, slab_panicked) = OverlapBvh::build_with_certified_slabs_par(
        dom,
        regions,
        &mut lp_tightened,
        eff_threads,
        deadline,
    );
    if slab_panicked {
        report.unresolved_gaps += 1;
        report.push_reason(
            "[internal] certified slab BVH rebuild worker terminated unexpectedly".to_string(),
            cap,
        );
        return None;
    }
    bvh = rebuilt_bvh;
    if deadline.is_some_and(|dl| Instant::now() >= dl) {
        report.unresolved_gaps += 1;
        report.push_reason(
            "[timeout] verification max_time_secs reached during certified slab BVH rebuild"
                .to_string(),
            cap,
        );
        return Some(bvh);
    }
    let (phase2_accs, _, timed_out_p2, panicked_p2) = run_dual_tree_overlap_scan(
        raw,
        sol,
        dom,
        regions,
        &bvh,
        config,
        eff_threads,
        deadline,
        remaining_cap,
        false,
    );
    merge_accs_into_report(phase2_accs, report, cap);
    if panicked_p2 {
        report.unresolved_gaps += 1;
        report.push_reason(
            "[internal] overlap audit worker terminated unexpectedly".to_string(),
            cap,
        );
    }
    if timed_out_p2 {
        report.unresolved_gaps += 1;
        report.push_reason(
            "[timeout] verification max_time_secs reached during overlap audit".to_string(),
            cap,
        );
    }
    Some(bvh)
}
