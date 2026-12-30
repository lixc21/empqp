//! Cache-resident 8-way oblique `SuperNode8` Tier-1 router with `vEB/B4` hybrid layout,
//! 0-byte closest-split neighbor flips, and `12-way AMAC` batch prefetch orchestration.
//!
//! # Architectural Boundary
//! - `#![forbid(unsafe_code)]`: all 4-cycle zero-`vphaddd` AVX2/NEON/scalar node evaluations and
//!   cache prefetches live strictly inside [`crate::index::simd_index`].
//! - Deterministic domain probes: offline distillation probes are deterministically synthesized inside the
//!   parameter domain box using low-discrepancy Halton / SplitMix64 sequences.
//! - Generic for arbitrary `p >= 1`: automatically selects compact `128 B` [`SuperNode8I16`] when
//!   `p <= 7` and `SuperQuant::I16`, and flat generic `f32` SuperNodes for `p > 7` or `SuperQuant::F32`.

#![forbid(unsafe_code)]

use std::collections::{HashMap, VecDeque};

use empqp_core::cpu::{fmadd, fmadd_f32, CpuTier, HugeVec};

use crate::evaluator::{resolve_parallel_batch_plan, run_scoped_batch};
use crate::index::preprocess::CenteredHalfspaces;
use crate::index::simd_index;

/// Exact `128 B` (2 cache lines) 8-way oblique `i16` SuperNode (`p <= 7`).
///
/// Each of the 7 Eytzinger splits stores `[-a_q[0..p-1], 0.., +b_q]` so the dot product with
/// `[q_i16[0..p-1], 0.., 16000]` computes `b - a^T q_hat < 0` in 4 cycles without `vphaddd`.
#[repr(C, align(64))]
#[derive(Copy, Clone, Debug, Default)]
pub struct SuperNode8I16 {
    pub hp: [[i16; 8]; 7],
    pub internal_base: u32,
    pub leaf_base: u32,
    pub child_meta: [u8; 8],
}

const _: () = assert!(core::mem::size_of::<SuperNode8I16>() == 128);

/// Metadata header for one generic-`p` `f32` 8-way SuperNode.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct SuperNodeMeta {
    pub internal_base: u32,
    pub leaf_base: u32,
    pub child_meta: [u8; 8],
}

/// Exact `32 B` primary candidate leaf holding up to 8 candidate handles (`u32::MAX` sentinel).
///
/// After hot-first remapping:
/// - `bit 31 == 0`: hot atlas slot (`cand & 0x7FFF_FFFF`);
/// - `bit 31 == 1` (and `!= u32::MAX`): cold region ID (`cand & 0x7FFF_FFFF`).
#[repr(C, align(32))]
#[derive(Copy, Clone, Debug)]
pub struct SuperLeaf8 {
    pub cand: [u32; 8],
}

const _: () = assert!(core::mem::size_of::<SuperLeaf8>() == 32);

impl Default for SuperLeaf8 {
    fn default() -> Self {
        Self {
            cand: [u32::MAX; 8],
        }
    }
}

/// Quantization mode for [`SuperTree`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SuperQuant {
    /// `128 B` `i16` SuperNodes (used whenever `p <= 7`; auto-falls back to `F32` for `p > 7`).
    I16,
    /// Full `f32` oblique splits (generic `p >= 1`).
    F32,
}

/// Memory ordering of SuperNodes.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SuperLayout {
    /// Top 3 SuperNode levels (`<= 73` nodes = `9.3 KiB` -> L1d) in BFS, deeper subtrees in DFS.
    VebHybrid,
}

/// Build parameters for [`SuperTree`].
#[derive(Copy, Clone, Debug)]
pub struct SuperTreeConfig {
    pub qmode: SuperQuant,
    pub layout: SuperLayout,
    pub max_bin_depth: usize,
    pub min_leaf_pts: usize,
    pub sample_sc: usize,
    pub enable_cheb_buckets: bool,
    pub threads: usize,
}

impl Default for SuperTreeConfig {
    fn default() -> Self {
        Self {
            qmode: SuperQuant::I16,
            layout: SuperLayout::VebHybrid,
            max_bin_depth: 21,
            min_leaf_pts: 48,
            sample_sc: 512,
            enable_cheb_buckets: true,
            threads: 0,
        }
    }
}

/// Deterministic offline domain probe generator.
///
/// Generates `n_probes` uniformly distributed points strictly inside `[dom_norm_lo, dom_norm_hi]`
/// (and respecting optional polyhedral `ath_rows * theta <= bth_vals`) via SplitMix64 + Halton mix.
pub fn generate_offline_probes_qhat(
    centered: &CenteredHalfspaces,
    n_probes: usize,
    seed: u64,
) -> Vec<f64> {
    let p = centered.p;
    let mut out = Vec::with_capacity(n_probes * p);
    if n_probes == 0 || p == 0 {
        return out;
    }

    let has_poly_cuts = !centered.bth_vals.is_empty();
    let mut rng = seed ^ 0x9E37_79B9_7F4A_7C15u64;
    let mut th_buf = vec![0.0f64; p];
    let mut q_buf = vec![0.0f64; p];
    let max_attempts = n_probes.saturating_mul(16).max(1024);
    let mut attempts = 0usize;

    while out.len() < n_probes * p && attempts < max_attempts {
        attempts += 1;
        for j in 0..p {
            rng = rng.wrapping_add(0x9E37_79B9_7F4A_7C15u64);
            let mut z = rng;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9u64);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EBu64);
            z ^= z >> 31;
            let u = ((z >> 11) as f64) * (1.0 / 9_007_199_254_740_992.0);
            let lo = centered.dom_norm_lo[j];
            let hi = centered.dom_norm_hi[j];
            let qh = lo + u * (hi - lo);
            q_buf[j] = qh;
            th_buf[j] = centered.theta_center[j] + qh * centered.scale_eff[j];
        }
        if has_poly_cuts {
            let mut inside = true;
            for (i, &bv) in centered.bth_vals.iter().enumerate() {
                let row = &centered.ath_rows[i * p..(i + 1) * p];
                let mut acc = 0.0f64;
                for j in 0..p {
                    acc = fmadd(row[j], th_buf[j], acc);
                }
                if acc > bv + 1e-9 {
                    inside = false;
                    break;
                }
            }
            if !inside {
                continue;
            }
        }
        out.extend_from_slice(&q_buf);
    }

    // If polyhedral domain rejected too many samples, top up with perturbed Chebyshev centers.
    if out.len() < n_probes * p && centered.n_regions > 0 {
        let mut idx = 0usize;
        while out.len() < n_probes * p {
            let r = idx % centered.n_regions;
            idx += 1;
            out.extend_from_slice(&centered.norm_cheb_centers[r * p..(r + 1) * p]);
        }
    }
    out
}

/// 8-way oblique `SuperTree` router with hot-first leaves and 0-byte closest-split neighbor flips.
#[derive(Clone, Debug)]
pub struct SuperTree {
    pub p: usize,
    pub use_i16: bool,
    /// `u32::MAX` if empty, `0x8000_0000 | leaf_id` if single leaf, else root SuperNode index.
    pub root: u32,
    /// `128 B` `i16` SuperNodes (populated when `use_i16 == true`).
    pub nodes_i16: HugeVec<SuperNode8I16>,
    /// Generic-`p` `f32` SuperNodes packed in ONE contiguous cache stream (`[n_nodes * (p + 1)]`):
    /// entry `nid * (p + 1)` is `b_vec`, entries `+1..+1+p` are `neg_a[0..p]`.
    pub f32_planes: HugeVec<[f32; 8]>,
    pub f32_meta: HugeVec<SuperNodeMeta>,
    /// Primary 8-candidate leaves (`32 B` each), hot-first partitioned!
    pub leaves8: HugeVec<SuperLeaf8>,
    /// Extra leaf candidates CSR offsets (`[n_leaves + 1]`).
    pub leaf_extra_off: HugeVec<u32>,
    /// End offset of hot extra candidates within `leaf_extra_off[lid]..leaf_extra_off[lid+1]` (`[n_leaves]`).
    pub leaf_hot_end: HugeVec<u32>,
    /// Hot-first partitioned extra region IDs (original region IDs).
    pub leaf_extra_regs: HugeVec<u32>,
    pub max_super_depth: usize,
    pub pure_leaves: usize,
}

#[derive(Copy, Clone)]
struct ProbeIdx {
    qi: [i16; 8],
    idx: u32,
    reg: u32,
}

struct SubJob {
    parent_idx: usize,
    is_right: bool,
    start: usize,
    len: usize,
    depth: usize,
}

#[derive(Clone)]
struct DBinNode {
    is_leaf: bool,
    left: i32,
    right: i32,
    a_f32: Vec<f32>,
    b_f32: f32,
    hp_i16: [i16; 8],
    cands: [u32; 8],
}

impl DBinNode {
    fn new_leaf(p: usize) -> Self {
        Self {
            is_leaf: true,
            left: -1,
            right: -1,
            a_f32: vec![0.0f32; p],
            b_f32: 0.0,
            hp_i16: [0i16; 8],
            cands: [u32::MAX; 8],
        }
    }
}

#[derive(Clone)]
struct QHp {
    a: Vec<f32>,
    b: f32,
    hp_i16: [i16; 8],
}

fn quant_hp(a_in: &[f64], b_in: f64, p: usize, i16_mode: bool) -> QHp {
    let mut n2 = 0.0f64;
    for j in 0..p {
        n2 = fmadd(a_in[j], a_in[j], n2);
    }
    let inv = if n2 > 1e-30 { 1.0 / n2.sqrt() } else { 1.0 };
    let mut a = vec![0.0f32; p];
    let mut hp_i16 = [0i16; 8];
    if !i16_mode {
        for j in 0..p {
            a[j] = (a_in[j] * inv) as f32;
        }
        QHp {
            a,
            b: (b_in * inv) as f32,
            hp_i16,
        }
    } else {
        let mut mx = (b_in * inv).abs();
        for j in 0..p {
            mx = mx.max((a_in[j] * inv).abs());
        }
        let sc = if mx > 1e-12 { 16_000.0 / mx } else { 16_000.0 };
        let inv_sc = 1.0 / sc;
        for j in 0..p {
            let aq = (a_in[j] * inv * sc).round().clamp(-16_000.0, 16_000.0) as i32;
            hp_i16[j] = (-aq) as i16;
            a[j] = (aq as f64 * inv_sc) as f32;
        }
        let bq = (b_in * inv * sc).round().clamp(-16_000.0, 16_000.0) as i32;
        hp_i16[7] = bq as i16;
        QHp {
            a,
            b: (bq as f64 * inv_sc) as f32,
            hp_i16,
        }
    }
}

#[inline]
fn eval_hp_pt(hp: &QHp, pt: &ProbeIdx, q_all: &[f32], p: usize, use_i16: bool) -> bool {
    if use_i16 {
        let mut dot = (hp.hp_i16[7] as i32) * 16_000;
        for j in 0..p {
            dot += (hp.hp_i16[j] as i32) * (pt.qi[j] as i32);
        }
        dot < 0
    } else {
        let base = (pt.idx as usize) * p;
        let pq = &q_all[base..base + p];
        let mut d = hp.b;
        for j in 0..p {
            d = fmadd_f32(-hp.a[j], pq[j], d);
        }
        d < 0.0f32
    }
}

fn make_xlog2_table() -> [f64; 513] {
    let mut t = [0.0f64; 513];
    for i in 1..=512 {
        t[i] = (i as f64) * (i as f64).log2();
    }
    t
}

#[allow(clippy::too_many_arguments)]
fn build_dbin_rec(
    bnodes: &mut Vec<DBinNode>,
    mut jobs: Option<&mut Vec<SubJob>>,
    pts: &mut [ProbeIdx],
    q_all: &[f32],
    global_start: usize,
    depth: usize,
    par_depth: usize,
    centered: &CenteredHalfspaces,
    kdop_dirs: &[f64],
    n_kd: usize,
    orig_to_hot: &[u32],
    use_i16: bool,
    cfg: &SuperTreeConfig,
    xlog2: &[f64; 513],
) -> i32 {
    let p = centered.p;
    let my = bnodes.len();
    bnodes.push(DBinNode::new_leaf(p));
    let n_pts = pts.len();
    if n_pts == 0 {
        return my as i32;
    }

    let mut freq: HashMap<u32, u32> = HashMap::with_capacity(n_pts.min(256) * 2);
    for pt in pts.iter() {
        *freq.entry(pt.reg).or_insert(0) += 1;
    }

    let mut cnts: Vec<(u32, u32)> = freq.iter().map(|(&r, &c)| (c, r)).collect();
    cnts.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    let fill_leaf = |node: &mut DBinNode, cnts: &[(u32, u32)]| {
        node.is_leaf = true;
        let nc = cnts.len().min(8);
        for i in 0..nc {
            let r = cnts[i].1;
            let hs = orig_to_hot[r as usize];
            node.cands[i] = if hs != u32::MAX {
                hs
            } else {
                0x8000_0000u32 | r
            };
        }
    };

    if depth >= cfg.max_bin_depth || n_pts <= cfg.min_leaf_pts || cnts.len() <= 1 {
        fill_leaf(&mut bnodes[my], &cnts);
        return my as i32;
    }

    let cap = cfg.sample_sc.min(512);
    let n_sc = n_pts.min(cap);
    if n_sc < 2 {
        fill_leaf(&mut bnodes[my], &cnts);
        return my as i32;
    }
    let mut sidx = [0usize; 512];
    for i in 0..n_sc {
        sidx[i] = i * n_pts / n_sc;
    }

    let mut cands: Vec<QHp> = Vec::with_capacity(240);
    let n_reg_pick = cnts.len().min(12);
    'outer: for &(_, r_u32) in &cnts[..n_reg_pick] {
        let r = r_u32 as usize;
        let h0 = centered.hs_offsets[r] as usize;
        let h1 = centered.hs_offsets[r + 1] as usize;
        for h in h0..h1 {
            cands.push(quant_hp(
                &centered.a_hat[h * p..(h + 1) * p],
                centered.b_hat[h],
                p,
                use_i16,
            ));
            if cands.len() >= 180 {
                break 'outer;
            }
        }
    }

    let mut vals = [0.0f32; 512];
    if cnts.len() > 12 && n_kd > 0 {
        let lim_kd = n_kd.min(16);
        for d in 0..lim_kd {
            let dir = &kdop_dirs[d * p..(d + 1) * p];
            for i in 0..n_sc {
                let base = (pts[sidx[i]].idx as usize) * p;
                let pt_q = &q_all[base..base + p];
                let mut dot = 0.0f32;
                for j in 0..p {
                    dot = fmadd_f32(dir[j] as f32, pt_q[j], dot);
                }
                vals[i] = dot;
            }
            let mid = n_sc / 2;
            vals[..n_sc].select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
            cands.push(quant_hp(dir, vals[mid] as f64, p, use_i16));
        }
    }

    let mut ax = vec![0.0f64; p];
    for j in 0..p {
        for i in 0..n_sc {
            vals[i] = q_all[(pts[sidx[i]].idx as usize) * p + j];
        }
        let mid = n_sc / 2;
        vals[..n_sc].select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
        ax.fill(0.0);
        ax[j] = 1.0;
        cands.push(quant_hp(&ax, vals[mid] as f64, p, use_i16));
    }

    let mut s_lab = [0u32; 512];
    let mut s_cls = [0usize; 512];
    let mut n_cls = 0usize;
    for i in 0..n_sc {
        let r = pts[sidx[i]].reg;
        let mut cid = None;
        for c in 0..n_cls {
            if s_lab[c] == r {
                cid = Some(c);
                break;
            }
        }
        let c = match cid {
            Some(v) => v,
            None => {
                let v = n_cls;
                s_lab[n_cls] = r;
                n_cls += 1;
                v
            }
        };
        s_cls[i] = c;
    }

    let mut best_ci: Option<usize> = None;
    let mut best_score = f64::INFINITY;
    let mut c_l = [0usize; 512];
    let mut c_r = [0usize; 512];
    for (ci, hp) in cands.iter().enumerate() {
        c_l[..n_cls].fill(0);
        c_r[..n_cls].fill(0);
        let (mut n_l, mut n_r) = (0usize, 0usize);
        for i in 0..n_sc {
            if eval_hp_pt(hp, &pts[sidx[i]], q_all, p, use_i16) {
                c_r[s_cls[i]] += 1;
                n_r += 1;
            } else {
                c_l[s_cls[i]] += 1;
                n_l += 1;
            }
        }
        if n_l == 0 || n_r == 0 {
            continue;
        }
        let mut s_l = 0.0f64;
        let mut s_r = 0.0f64;
        for c in 0..n_cls {
            s_l += xlog2[c_l[c]];
            s_r += xlog2[c_r[c]];
        }
        let score = (xlog2[n_l] - s_l) + (xlog2[n_r] - s_r) + 0.015 * (xlog2[n_l] + xlog2[n_r]);
        if score < best_score {
            best_score = score;
            best_ci = Some(ci);
        }
    }

    let Some(bci) = best_ci else {
        fill_leaf(&mut bnodes[my], &cnts);
        return my as i32;
    };
    let best = cands[bci].clone();

    let mut i = 0usize;
    let mut j = n_pts;
    while i < j {
        if !eval_hp_pt(&best, &pts[i], q_all, p, use_i16) {
            i += 1;
        } else {
            j -= 1;
            pts.swap(i, j);
        }
    }
    let mid = i;
    if mid == 0 || mid == n_pts {
        fill_leaf(&mut bnodes[my], &cnts);
        return my as i32;
    }

    bnodes[my].is_leaf = false;
    bnodes[my].a_f32.copy_from_slice(&best.a);
    bnodes[my].b_f32 = best.b;
    bnodes[my].hp_i16 = best.hp_i16;

    if let Some(jvec) = jobs.as_deref_mut() {
        if depth + 1 >= par_depth {
            jvec.push(SubJob {
                parent_idx: my,
                is_right: false,
                start: global_start,
                len: mid,
                depth: depth + 1,
            });
            jvec.push(SubJob {
                parent_idx: my,
                is_right: true,
                start: global_start + mid,
                len: n_pts - mid,
                depth: depth + 1,
            });
            return my as i32;
        }
    }

    let (l_pts, r_pts) = pts.split_at_mut(mid);
    let lid = build_dbin_rec(
        bnodes,
        jobs.as_deref_mut(),
        l_pts,
        q_all,
        global_start,
        depth + 1,
        par_depth,
        centered,
        kdop_dirs,
        n_kd,
        orig_to_hot,
        use_i16,
        cfg,
        xlog2,
    );
    let rid = build_dbin_rec(
        bnodes,
        jobs,
        r_pts,
        q_all,
        global_start + mid,
        depth + 1,
        par_depth,
        centered,
        kdop_dirs,
        n_kd,
        orig_to_hot,
        use_i16,
        cfg,
        xlog2,
    );
    bnodes[my].left = lid;
    bnodes[my].right = rid;
    my as i32
}

impl SuperTree {
    /// Construct an empty disabled [`SuperTree`].
    pub fn empty(p: usize) -> Self {
        Self {
            p,
            use_i16: false,
            root: u32::MAX,
            nodes_i16: HugeVec::new(),
            f32_planes: HugeVec::new(),
            f32_meta: HugeVec::new(),
            leaves8: HugeVec::new(),
            leaf_extra_off: HugeVec::new(),
            leaf_hot_end: HugeVec::new(),
            leaf_extra_regs: HugeVec::new(),
            max_super_depth: 0,
            pure_leaves: 0,
        }
    }

    /// Distill an 8-way oblique `SuperTree` from offline domain probes, collapse into `vEB/B4`
    /// SuperNodes, attach 1.00x Chebyshev-center + probe-straddler buckets, and hot-first partition.
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        centered: &CenteredHalfspaces,
        kdop_dirs: &[f64],
        n_kd: usize,
        orig_to_hot: &[u32],
        probe_qhat: &[f64],
        probe_regs: &[u32],
        cfg: &SuperTreeConfig,
    ) -> Self {
        let p = centered.p;
        let nr = centered.n_regions;
        let np = probe_regs.len();
        if np == 0 || nr == 0 {
            return Self::empty(p);
        }

        let use_i16 = cfg.qmode == SuperQuant::I16 && p <= 7;
        let mut q_all = vec![0.0f32; np * p];
        let mut pts: Vec<ProbeIdx> = Vec::with_capacity(np);
        for i in 0..np {
            let mut qi = [0i16; 8];
            let base = i * p;
            for j in 0..p {
                let qh = probe_qhat[base + j];
                q_all[base + j] = qh as f32;
                if use_i16 {
                    qi[j] = (qh.clamp(-1.0, 1.0) * 16_000.0).round() as i16;
                }
            }
            qi[7] = 16_000;
            pts.push(ProbeIdx {
                qi,
                idx: i as u32,
                reg: probe_regs[i],
            });
        }

        let xlog2 = make_xlog2_table();
        let (n_threads, _) = resolve_parallel_batch_plan(np, cfg.threads);
        let par_depth = if n_threads > 1 && np >= 32_768 {
            4
        } else if n_threads > 1 && np >= 4_096 {
            3
        } else {
            0
        };

        let mut bnodes: Vec<DBinNode> = Vec::with_capacity(np / 8 + 64);
        let root_bin: i32 = if par_depth == 0 {
            build_dbin_rec(
                &mut bnodes,
                None,
                &mut pts,
                &q_all,
                0,
                0,
                0,
                centered,
                kdop_dirs,
                n_kd,
                orig_to_hot,
                use_i16,
                cfg,
                &xlog2,
            )
        } else {
            let mut jobs: Vec<SubJob> = Vec::with_capacity(32);
            let root_id = build_dbin_rec(
                &mut bnodes,
                Some(&mut jobs),
                &mut pts,
                &q_all,
                0,
                0,
                par_depth,
                centered,
                kdop_dirs,
                n_kd,
                orig_to_hot,
                use_i16,
                cfg,
                &xlog2,
            );
            jobs.sort_unstable_by_key(|j| j.start);
            let mut sub_vecs: Vec<Vec<DBinNode>> = jobs
                .iter()
                .map(|j| Vec::with_capacity(j.len / 8 + 16))
                .collect();
            let mut slices: Vec<(usize, &mut [ProbeIdx], &mut Vec<DBinNode>)> =
                Vec::with_capacity(jobs.len());
            let mut rem_pts = pts.as_mut_slice();
            let mut cur_pos = 0usize;
            for (job, svec) in jobs.iter().zip(sub_vecs.iter_mut()) {
                let skip = job.start - cur_pos;
                let (_, after) = rem_pts.split_at_mut(skip);
                let (sl, tail) = after.split_at_mut(job.len);
                slices.push((job.depth, sl, svec));
                rem_pts = tail;
                cur_pos = job.start + job.len;
            }
            let q_all_ref = &q_all;
            run_scoped_batch(slices, |(dep, sl, svec)| {
                build_dbin_rec(
                    svec,
                    None,
                    sl,
                    q_all_ref,
                    0,
                    dep,
                    0,
                    centered,
                    kdop_dirs,
                    n_kd,
                    orig_to_hot,
                    use_i16,
                    cfg,
                    &xlog2,
                );
            });
            for (job, mut svec) in jobs.into_iter().zip(sub_vecs) {
                let off_i = bnodes.len() as i32;
                if job.is_right {
                    bnodes[job.parent_idx].right = off_i;
                } else {
                    bnodes[job.parent_idx].left = off_i;
                }
                for nd in &mut svec {
                    if !nd.is_leaf {
                        if nd.left >= 0 {
                            nd.left += off_i;
                        }
                        if nd.right >= 0 {
                            nd.right += off_i;
                        }
                    }
                }
                bnodes.extend(svec);
            }
            root_id
        };
        drop(pts);
        drop(q_all);

        // Collapse 3 binary levels -> 8-way SuperNode8 in vEB/B4 hybrid layout.
        let mut nodes_i16: Vec<SuperNode8I16> = Vec::new();
        let mut f32_planes: Vec<[f32; 8]> = Vec::new();
        let mut f32_meta: Vec<SuperNodeMeta> = Vec::new();
        let mut leaves8: Vec<SuperLeaf8> = Vec::new();
        let mut pure_leaves = 0usize;
        let mut max_super_depth = 0usize;

        let push_leaf = |eid: i32,
                         bnodes: &[DBinNode],
                         leaves8: &mut Vec<SuperLeaf8>,
                         pure_leaves: &mut usize| {
            let mut lf = SuperLeaf8::default();
            if eid >= 0 {
                // Hot-first partition inside primary 8 candidates!
                let src = &bnodes[eid as usize].cands;
                let mut hot_c = [0u32; 8];
                let mut cold_c = [0u32; 8];
                let (mut nh, mut nc) = (0usize, 0usize);
                for &e in src {
                    if e == u32::MAX {
                        break;
                    }
                    if (e & 0x8000_0000u32) == 0 {
                        hot_c[nh] = e;
                        nh += 1;
                    } else {
                        cold_c[nc] = e;
                        nc += 1;
                    }
                }
                let mut w = 0usize;
                for &v in &hot_c[..nh] {
                    lf.cand[w] = v;
                    w += 1;
                }
                for &v in &cold_c[..nc] {
                    lf.cand[w] = v;
                    w += 1;
                }
            }
            if lf.cand[0] != u32::MAX && lf.cand[1] == u32::MAX {
                *pure_leaves += 1;
            }
            leaves8.push(lf);
        };

        let alloc_sn = |count: usize,
                        use_i16: bool,
                        p: usize,
                        nodes_i16: &mut Vec<SuperNode8I16>,
                        f32_planes: &mut Vec<[f32; 8]>,
                        f32_meta: &mut Vec<SuperNodeMeta>|
         -> u32 {
            if use_i16 {
                let base = nodes_i16.len() as u32;
                nodes_i16.resize(base as usize + count, SuperNode8I16::default());
                base
            } else {
                let base = f32_meta.len() as u32;
                f32_planes.resize((base as usize + count) * (p + 1), [0.0f32; 8]);
                f32_meta.resize(base as usize + count, SuperNodeMeta::default());
                base
            }
        };

        let get_l = |id: i32, bnodes: &[DBinNode]| -> i32 {
            if id >= 0 && !bnodes[id as usize].is_leaf {
                bnodes[id as usize].left
            } else {
                id
            }
        };
        let get_r = |id: i32, bnodes: &[DBinNode]| -> i32 {
            if id >= 0 && !bnodes[id as usize].is_leaf {
                bnodes[id as usize].right
            } else {
                id
            }
        };

        #[allow(clippy::too_many_arguments)]
        let fill_sn = |broot: i32,
                       sn_id: usize,
                       bnodes: &[DBinNode],
                       use_i16: bool,
                       p: usize,
                       nodes_i16: &mut Vec<SuperNode8I16>,
                       f32_planes: &mut Vec<[f32; 8]>,
                       f32_meta: &mut Vec<SuperNodeMeta>,
                       leaves8: &mut Vec<SuperLeaf8>,
                       pure_leaves: &mut usize|
         -> (usize, [i32; 8], u32) {
            let mut mini = [0i32; 7];
            mini[0] = broot;
            mini[1] = get_l(mini[0], bnodes);
            mini[2] = get_r(mini[0], bnodes);
            mini[3] = get_l(mini[1], bnodes);
            mini[4] = get_r(mini[1], bnodes);
            mini[5] = get_l(mini[2], bnodes);
            mini[6] = get_r(mini[2], bnodes);
            let exits = [
                get_l(mini[3], bnodes),
                get_r(mini[3], bnodes),
                get_l(mini[4], bnodes),
                get_r(mini[4], bnodes),
                get_l(mini[5], bnodes),
                get_r(mini[5], bnodes),
                get_l(mini[6], bnodes),
                get_r(mini[6], bnodes),
            ];
            let mut uniq_int = [0i32; 8];
            let mut n_ui = 0usize;
            let mut uniq_lf = [0i32; 8];
            let mut n_ul = 0usize;
            let mut cmeta = [0u8; 8];
            for c in 0..8 {
                let eid = exits[c];
                if eid < 0 || bnodes[eid as usize].is_leaf {
                    let f = uniq_lf[..n_ul]
                        .iter()
                        .position(|&x| x == eid)
                        .unwrap_or_else(|| {
                            let idx = n_ul;
                            uniq_lf[n_ul] = eid;
                            n_ul += 1;
                            idx
                        });
                    cmeta[c] = 0x80u8 | (f as u8);
                } else {
                    let f = uniq_int[..n_ui]
                        .iter()
                        .position(|&x| x == eid)
                        .unwrap_or_else(|| {
                            let idx = n_ui;
                            uniq_int[n_ui] = eid;
                            n_ui += 1;
                            idx
                        });
                    cmeta[c] = f as u8;
                }
            }
            let lf_base = leaves8.len() as u32;
            for &eid in &uniq_lf[..n_ul] {
                push_leaf(eid, bnodes, leaves8, pure_leaves);
            }
            let int_base = if n_ui > 0 {
                alloc_sn(n_ui, use_i16, p, nodes_i16, f32_planes, f32_meta)
            } else {
                0
            };
            if use_i16 {
                let sn = &mut nodes_i16[sn_id];
                for k in 0..7 {
                    if mini[k] >= 0 && !bnodes[mini[k] as usize].is_leaf {
                        sn.hp[k] = bnodes[mini[k] as usize].hp_i16;
                    }
                }
                sn.internal_base = int_base;
                sn.leaf_base = lf_base;
                sn.child_meta = cmeta;
            } else {
                let stride = p + 1;
                let planes = &mut f32_planes[sn_id * stride..(sn_id + 1) * stride];
                for k in 0..7 {
                    if mini[k] >= 0 && !bnodes[mini[k] as usize].is_leaf {
                        let nd = &bnodes[mini[k] as usize];
                        planes[0][k] = nd.b_f32;
                        for j in 0..p {
                            planes[1 + j][k] = -nd.a_f32[j];
                        }
                    }
                }
                f32_meta[sn_id] = SuperNodeMeta {
                    internal_base: int_base,
                    leaf_base: lf_base,
                    child_meta: cmeta,
                };
            }
            (n_ui, uniq_int, int_base)
        };

        let root: u32;
        if bnodes.is_empty() {
            root = u32::MAX;
        } else if bnodes[root_bin as usize].is_leaf {
            let lid = leaves8.len() as u32;
            push_leaf(root_bin, &bnodes, &mut leaves8, &mut pure_leaves);
            root = 0x8000_0000u32 | lid;
        } else {
            root = alloc_sn(
                1,
                use_i16,
                p,
                &mut nodes_i16,
                &mut f32_planes,
                &mut f32_meta,
            );
            let SuperLayout::VebHybrid = cfg.layout;
            let mut q = VecDeque::new();
            let mut dfs_roots: Vec<(i32, usize, usize)> = Vec::new();
            q.push_back((root_bin, root as usize, 1usize));
            while let Some((br, sid, sdep)) = q.pop_front() {
                max_super_depth = max_super_depth.max(sdep);
                let (n_ui, uniq_int, int_base) = fill_sn(
                    br,
                    sid,
                    &bnodes,
                    use_i16,
                    p,
                    &mut nodes_i16,
                    &mut f32_planes,
                    &mut f32_meta,
                    &mut leaves8,
                    &mut pure_leaves,
                );
                for u in 0..n_ui {
                    let child = (uniq_int[u], int_base as usize + u, sdep + 1);
                    if sdep < 3 {
                        q.push_back(child);
                    } else {
                        dfs_roots.push(child);
                    }
                }
            }
            let mut stk: Vec<(i32, usize, usize)> = Vec::new();
            for dr in dfs_roots {
                stk.push(dr);
                while let Some((br, sid, sdep)) = stk.pop() {
                    max_super_depth = max_super_depth.max(sdep);
                    let (n_ui, uniq_int, int_base) = fill_sn(
                        br,
                        sid,
                        &bnodes,
                        use_i16,
                        p,
                        &mut nodes_i16,
                        &mut f32_planes,
                        &mut f32_meta,
                        &mut leaves8,
                        &mut pure_leaves,
                    );
                    for u in (0..n_ui).rev() {
                        stk.push((uniq_int[u], int_base as usize + u, sdep + 1));
                    }
                }
            }
        }

        let mut tree = Self {
            p,
            use_i16,
            root,
            nodes_i16: HugeVec::from_vec(nodes_i16),
            f32_planes: HugeVec::from_vec(f32_planes),
            f32_meta: HugeVec::from_vec(f32_meta),
            leaves8: HugeVec::from_vec(leaves8),
            leaf_extra_off: HugeVec::new(),
            leaf_hot_end: HugeVec::new(),
            leaf_extra_regs: HugeVec::new(),
            max_super_depth,
            pure_leaves,
        };

        // Attach 1.00x Chebyshev-center + probe-straddler buckets, hot-first partitioned!
        let n_leaves = tree.leaves8.len();
        if cfg.enable_cheb_buckets && n_leaves > 0 && tree.root != u32::MAX {
            let tier = CpuTier::active();
            let mut reg_hits = vec![0u32; nr];
            for &r in probe_regs {
                if (r as usize) < nr {
                    reg_hits[r as usize] = reg_hits[r as usize].saturating_add(1);
                }
            }

            let route_one = |qh: &[f64], q_f32_buf: &mut [f32]| -> u32 {
                for j in 0..p {
                    q_f32_buf[j] = qh[j] as f32;
                }
                let q_i16 = if tree.use_i16 {
                    simd_index::prep_super_q_i16(qh, tier)
                } else {
                    [0i16; 8]
                };
                tree.route_q(&q_i16, q_f32_buf, tier)
            };

            let in_primary = |lid: usize, orig_r: u32| -> bool {
                let cands = &tree.leaves8[lid].cand;
                let hs = orig_to_hot[orig_r as usize];
                for &e in cands {
                    if e == u32::MAX {
                        break;
                    }
                    if (e & 0x8000_0000u32) == 0 {
                        if hs != u32::MAX && e == hs {
                            return true;
                        }
                    } else if (e & 0x7FFF_FFFFu32) == orig_r {
                        return true;
                    }
                }
                false
            };

            let mut raw_pl: Vec<Vec<u32>> = vec![Vec::new(); n_leaves];
            let mut q_f32_buf = vec![0.0f32; p];
            for i in 0..np {
                let lid = route_one(&probe_qhat[i * p..(i + 1) * p], &mut q_f32_buf);
                let r = probe_regs[i];
                if (lid as usize) < n_leaves && !in_primary(lid as usize, r) {
                    raw_pl[lid as usize].push(r);
                }
            }

            // Probe straddlers (sorted ascending by region ID `r` per leaf, `cnt > 0`).
            let mut extra_lists: Vec<Vec<(u32, u32)>> = vec![Vec::new(); n_leaves];
            let mut t2_lens = vec![0usize; n_leaves];
            for lid in 0..n_leaves {
                let v = &mut raw_pl[lid];
                if v.is_empty() {
                    continue;
                }
                v.sort_unstable();
                let mut i = 0usize;
                while i < v.len() {
                    let mut j = i + 1;
                    while j < v.len() && v[j] == v[i] {
                        j += 1;
                    }
                    extra_lists[lid].push(((j - i) as u32, v[i]));
                    i = j;
                }
                t2_lens[lid] = extra_lists[lid].len();
            }
            drop(raw_pl);

            // All nr Chebyshev centers (1.00x coverage, `cnt == 0` strictly after straddlers).
            for r in 0..nr {
                let lid = route_one(
                    &centered.norm_cheb_centers[r * p..(r + 1) * p],
                    &mut q_f32_buf,
                );
                let r_u32 = r as u32;
                if (lid as usize) >= n_leaves || in_primary(lid as usize, r_u32) {
                    continue;
                }
                let el = &mut extra_lists[lid as usize];
                let t2_len = t2_lens[lid as usize];
                if el[..t2_len]
                    .binary_search_by_key(&r_u32, |&(_, er)| er)
                    .is_err()
                {
                    el.push((0u32, r_u32));
                }
            }

            let mut leaf_extra_off = Vec::with_capacity(n_leaves + 1);
            let mut leaf_hot_end = Vec::with_capacity(n_leaves);
            let mut tot_ex = 0usize;
            for el in &mut extra_lists {
                if el.len() > 1 {
                    el.sort_unstable_by(|a, b| {
                        b.0.cmp(&a.0)
                            .then_with(|| reg_hits[b.1 as usize].cmp(&reg_hits[a.1 as usize]))
                            .then_with(|| {
                                centered.norm_cheb_radii[b.1 as usize]
                                    .total_cmp(&centered.norm_cheb_radii[a.1 as usize])
                            })
                            .then_with(|| a.1.cmp(&b.1))
                    });
                }
                tot_ex += el.len();
            }

            let mut leaf_extra_regs = Vec::with_capacity(tot_ex);
            for el in &extra_lists {
                let start = leaf_extra_regs.len() as u32;
                leaf_extra_off.push(start);
                // Hot-first partition inside extras!
                for &(_, r) in el {
                    if orig_to_hot[r as usize] != u32::MAX {
                        leaf_extra_regs.push(r);
                    }
                }
                leaf_hot_end.push(leaf_extra_regs.len() as u32);
                for &(_, r) in el {
                    if orig_to_hot[r as usize] == u32::MAX {
                        leaf_extra_regs.push(r);
                    }
                }
            }
            leaf_extra_off.push(leaf_extra_regs.len() as u32);

            tree.leaf_extra_off = HugeVec::from_vec(leaf_extra_off);
            tree.leaf_hot_end = HugeVec::from_vec(leaf_hot_end);
            tree.leaf_extra_regs = HugeVec::from_vec(leaf_extra_regs);
        }

        tree
    }

    pub fn memory_bytes(&self) -> usize {
        self.nodes_i16.len() * core::mem::size_of::<SuperNode8I16>()
            + self.f32_planes.len() * 32
            + self.f32_meta.len() * core::mem::size_of::<SuperNodeMeta>()
            + self.leaves8.len() * core::mem::size_of::<SuperLeaf8>()
            + self.leaf_extra_off.len() * 4
            + self.leaf_hot_end.len() * 4
            + self.leaf_extra_regs.len() * 4
    }

    #[inline]
    pub fn num_nodes(&self) -> usize {
        if self.use_i16 {
            self.nodes_i16.len()
        } else {
            self.f32_meta.len()
        }
    }

    #[inline]
    pub fn prefetch_node(&self, nid: usize, tier: CpuTier) {
        if self.use_i16 {
            simd_index::prefetch_lines_t0(&self.nodes_i16, nid, 2, tier);
        } else {
            let stride = self.p + 1;
            let nlines = ((stride * 32) + 63) >> 6;
            simd_index::prefetch_lines_t0(&self.f32_planes, nid * stride, nlines.min(4), tier);
            simd_index::prefetch_t0(&self.f32_meta, nid, tier);
        }
    }

    #[inline]
    pub fn prefetch_leaf(&self, lid: usize, tier: CpuTier) {
        simd_index::prefetch_t0(&self.leaves8, lid, tier);
    }

    /// Evaluate one SuperNode step (`nid`) returning `(is_leaf, next_id)`.
    #[inline]
    pub fn step_node(
        &self,
        nid: usize,
        q_i16: &[i16; 8],
        q_f32: &[f32],
        tier: CpuTier,
    ) -> (bool, u32) {
        if self.use_i16 {
            let sn = &self.nodes_i16[nid];
            let ch = simd_index::supernode8_i16_eval_child(&sn.hp, q_i16, tier);
            let meta = sn.child_meta[ch];
            if (meta & 0x80u8) != 0 {
                (true, sn.leaf_base + (meta & 0x7Fu8) as u32)
            } else {
                (false, sn.internal_base + meta as u32)
            }
        } else {
            let stride = self.p + 1;
            let base = nid * stride;
            let ch = simd_index::supernode8_f32_eval_child(
                &self.f32_planes[base],
                &self.f32_planes[base + 1..base + stride],
                &q_f32[..self.p],
                tier,
            );
            let m = &self.f32_meta[nid];
            let meta = m.child_meta[ch];
            if (meta & 0x80u8) != 0 {
                (true, m.leaf_base + (meta & 0x7Fu8) as u32)
            } else {
                (false, m.internal_base + meta as u32)
            }
        }
    }

    /// Route query `(q_i16, q_f32)` from root to primary `SuperLeaf8` ID (`u32::MAX` if empty).
    #[inline]
    pub fn route_q(&self, q_i16: &[i16; 8], q_f32: &[f32], tier: CpuTier) -> u32 {
        if self.root == u32::MAX {
            return u32::MAX;
        }
        if (self.root & 0x8000_0000u32) != 0 {
            return self.root & 0x7FFF_FFFFu32;
        }
        let mut cur = self.root as usize;
        loop {
            let (is_leaf, next) = self.step_node(cur, q_i16, q_f32, tier);
            if is_leaf {
                return next;
            }
            cur = next as usize;
        }
    }

    /// 0-byte deterministic closest-split neighbor leaf enumeration (up to `max_flips <= 8`).
    ///
    /// Ranks splits by continuous normal-normalized Euclidean distance in `q_hat` coordinates
    /// (eliminating `i16` per-plane scale distortion & ties), fills up to `max_flips.min(8)`
    /// distinct neighbor leaves within the certified `max_flips * max_super_depth` hop budget,
    /// and probes one diagonal 2-flip corner leaf when the two closest splits both lie within
    /// `2e-3` of the query.
    pub fn find_neighbor_leaves(
        &self,
        primary_leaf: u32,
        q_i16: &[i16; 8],
        q_f32: &[f32],
        max_flips: usize,
        out_lids: &mut [u32; 8],
        tier: CpuTier,
    ) -> usize {
        const CORNER_2FLIP_THRESH: f32 = 2.0e-3;
        let cap = max_flips.min(8);
        if cap == 0 || self.root == u32::MAX || (self.root & 0x8000_0000u32) != 0 {
            return 0;
        }
        #[derive(Copy, Clone, Default)]
        struct SplitRec {
            sn_id: usize,
            sn_depth: usize,
            local_level: u8,
            exit_flipped: usize,
            abs_margin: f32,
        }
        let mut recs = [SplitRec::default(); 48];
        let mut nrec = 0usize;
        let mut cur = self.root as usize;
        let mut cur_depth = 1usize;
        let p = self.p;
        let p_eff = p.min(7);
        let mut q_cont = [0.0f32; 7];
        if self.use_i16 {
            for j in 0..p_eff {
                let qv = q_f32[j];
                q_cont[j] = if qv.is_finite() {
                    qv.clamp(-1.0f32, 1.0f32)
                } else {
                    0.0f32
                };
            }
        }

        let dot_hp_i16 = |sn: &SuperNode8I16, k: usize| -> i32 {
            let mut s = (sn.hp[k][7] as i32) * 16_000;
            for j in 0..p_eff {
                s += (sn.hp[k][j] as i32) * (q_i16[j] as i32);
            }
            s
        };
        let is_active_i16 =
            |sn: &SuperNode8I16, k: usize| -> bool { sn.hp[k].iter().any(|&v| v != 0) };
        let euclid_margin_i16 = |sn: &SuperNode8I16, k: usize| -> f32 {
            let mut dc = sn.hp[k][7] as f32;
            let mut n2 = 0.0f32;
            for j in 0..p_eff {
                let h = sn.hp[k][j] as f32;
                dc = fmadd_f32(h, q_cont[j], dc);
                n2 = fmadd_f32(h, h, n2);
            }
            if dc.is_finite() && n2.is_finite() && n2 > 0.0f32 {
                dc.abs() / n2.sqrt()
            } else {
                f32::MAX
            }
        };

        // Match AVX2 _mm256_movemask_ps sign-bit semantics even for -0.0f32.
        let is_neg_sign = |v: f32| -> usize { usize::from((v.to_bits() & 0x8000_0000u32) != 0) };
        let dot_hp_f32 = |base: usize, k: usize| -> f32 {
            let b_vec = &self.f32_planes[base];
            let na = &self.f32_planes[base + 1..base + p + 1];
            let mut s = b_vec[k];
            for j in 0..p {
                s = fmadd_f32(na[j][k], q_f32[j], s);
            }
            s
        };
        let is_active_f32 = |base: usize, k: usize| -> bool {
            let b_vec = &self.f32_planes[base];
            let na = &self.f32_planes[base + 1..base + p + 1];
            b_vec[k] != 0.0f32 || (0..p).any(|j| na[j][k] != 0.0f32)
        };
        let euclid_margin_f32 = |base: usize, k: usize, d_val: f32| -> f32 {
            if !d_val.is_finite() {
                return f32::MAX;
            }
            // `quant_hp` already unit-normalizes `a_f32` (`||a||_2 == 1`), so zero extra FP ops
            // are needed here (keeps `!use_i16` strictly inside `wcet_cert.rs` route FLOP budget).
            let na = &self.f32_planes[base + 1..base + p + 1];
            if (0..p).any(|j| na[j][k] != 0.0f32) {
                d_val.abs()
            } else {
                f32::MAX
            }
        };

        if self.use_i16 {
            loop {
                let sn = &self.nodes_i16[cur];
                let d0 = dot_hp_i16(sn, 0);
                let c0 = usize::from(d0 < 0);
                let n1 = 1 + c0;
                let d1 = dot_hp_i16(sn, n1);
                let c1 = usize::from(d1 < 0);
                let n2 = 3 + (c0 << 1) + c1;
                let d2 = dot_hp_i16(sn, n2);
                let c2 = usize::from(d2 < 0);

                if is_active_i16(sn, 0) && nrec < 48 {
                    let fc0 = c0 ^ 1;
                    let fn1 = 1 + fc0;
                    let fc1 = usize::from(dot_hp_i16(sn, fn1) < 0);
                    let fn2 = 3 + (fc0 << 1) + fc1;
                    let fc2 = usize::from(dot_hp_i16(sn, fn2) < 0);
                    recs[nrec] = SplitRec {
                        sn_id: cur,
                        sn_depth: cur_depth,
                        local_level: 0,
                        exit_flipped: (fc0 << 2) | (fc1 << 1) | fc2,
                        abs_margin: euclid_margin_i16(sn, 0),
                    };
                    nrec += 1;
                }
                if is_active_i16(sn, n1) && nrec < 48 {
                    let fc1 = c1 ^ 1;
                    let fn2 = 3 + (c0 << 1) + fc1;
                    let fc2 = usize::from(dot_hp_i16(sn, fn2) < 0);
                    recs[nrec] = SplitRec {
                        sn_id: cur,
                        sn_depth: cur_depth,
                        local_level: 1,
                        exit_flipped: (c0 << 2) | (fc1 << 1) | fc2,
                        abs_margin: euclid_margin_i16(sn, n1),
                    };
                    nrec += 1;
                }
                if is_active_i16(sn, n2) && nrec < 48 {
                    let fc2 = c2 ^ 1;
                    recs[nrec] = SplitRec {
                        sn_id: cur,
                        sn_depth: cur_depth,
                        local_level: 2,
                        exit_flipped: (c0 << 2) | (c1 << 1) | fc2,
                        abs_margin: euclid_margin_i16(sn, n2),
                    };
                    nrec += 1;
                }

                let meta = sn.child_meta[(c0 << 2) | (c1 << 1) | c2];
                if (meta & 0x80u8) != 0 {
                    break;
                }
                cur = (sn.internal_base + meta as u32) as usize;
                cur_depth += 1;
            }
        } else {
            let stride = p + 1;
            loop {
                let base = cur * stride;
                let d0 = dot_hp_f32(base, 0);
                let c0 = is_neg_sign(d0);
                let n1 = 1 + c0;
                let d1 = dot_hp_f32(base, n1);
                let c1 = is_neg_sign(d1);
                let n2 = 3 + (c0 << 1) + c1;
                let d2 = dot_hp_f32(base, n2);
                let c2 = is_neg_sign(d2);

                if is_active_f32(base, 0) && nrec < 48 {
                    let fc0 = c0 ^ 1;
                    let fn1 = 1 + fc0;
                    let fc1 = is_neg_sign(dot_hp_f32(base, fn1));
                    let fn2 = 3 + (fc0 << 1) + fc1;
                    let fc2 = is_neg_sign(dot_hp_f32(base, fn2));
                    recs[nrec] = SplitRec {
                        sn_id: cur,
                        sn_depth: cur_depth,
                        local_level: 0,
                        exit_flipped: (fc0 << 2) | (fc1 << 1) | fc2,
                        abs_margin: euclid_margin_f32(base, 0, d0),
                    };
                    nrec += 1;
                }
                if is_active_f32(base, n1) && nrec < 48 {
                    let fc1 = c1 ^ 1;
                    let fn2 = 3 + (c0 << 1) + fc1;
                    let fc2 = is_neg_sign(dot_hp_f32(base, fn2));
                    recs[nrec] = SplitRec {
                        sn_id: cur,
                        sn_depth: cur_depth,
                        local_level: 1,
                        exit_flipped: (c0 << 2) | (fc1 << 1) | fc2,
                        abs_margin: euclid_margin_f32(base, n1, d1),
                    };
                    nrec += 1;
                }
                if is_active_f32(base, n2) && nrec < 48 {
                    let fc2 = c2 ^ 1;
                    recs[nrec] = SplitRec {
                        sn_id: cur,
                        sn_depth: cur_depth,
                        local_level: 2,
                        exit_flipped: (c0 << 2) | (c1 << 1) | fc2,
                        abs_margin: euclid_margin_f32(base, n2, d2),
                    };
                    nrec += 1;
                }

                let m = &self.f32_meta[cur];
                let meta = m.child_meta[(c0 << 2) | (c1 << 1) | c2];
                if (meta & 0x80u8) != 0 {
                    break;
                }
                cur = (m.internal_base + meta as u32) as usize;
                cur_depth += 1;
            }
        }

        if nrec == 0 {
            return 0;
        }

        let consider_inner = |best: &mut Option<SplitRec>, cand: SplitRec| {
            let replace = match best {
                Some(prev) => cand.abs_margin < prev.abs_margin,
                None => true,
            };
            if replace {
                *best = Some(cand);
            }
        };

        let descend_from_rec = |rec: SplitRec,
                                record_inner: bool,
                                hops_used: &mut usize,
                                hop_budget: usize|
         -> (u32, Option<SplitRec>) {
            let (meta, int_base, lf_base) = if self.use_i16 {
                let sn = &self.nodes_i16[rec.sn_id];
                (
                    sn.child_meta[rec.exit_flipped],
                    sn.internal_base,
                    sn.leaf_base,
                )
            } else {
                let m = &self.f32_meta[rec.sn_id];
                (m.child_meta[rec.exit_flipped], m.internal_base, m.leaf_base)
            };
            let is_direct_leaf = (meta & 0x80u8) != 0;
            let max_descent_hops = if is_direct_leaf {
                0
            } else {
                self.max_super_depth.saturating_sub(rec.sn_depth)
            };
            if hops_used.saturating_add(max_descent_hops) > hop_budget {
                return (u32::MAX, None);
            }

            let mut best_inner: Option<SplitRec> = None;
            if record_inner && rec.local_level < 2 {
                let b0 = (rec.exit_flipped >> 2) & 1;
                let b1 = (rec.exit_flipped >> 1) & 1;
                let b2 = rec.exit_flipped & 1;
                if self.use_i16 {
                    let sn = &self.nodes_i16[rec.sn_id];
                    if rec.local_level == 0 {
                        let fn1 = 1 + b0;
                        if is_active_i16(sn, fn1) {
                            let fc1 = b1 ^ 1;
                            let fn2_alt = 3 + (b0 << 1) + fc1;
                            let fc2_alt = usize::from(dot_hp_i16(sn, fn2_alt) < 0);
                            consider_inner(
                                &mut best_inner,
                                SplitRec {
                                    sn_id: rec.sn_id,
                                    sn_depth: rec.sn_depth,
                                    local_level: 1,
                                    exit_flipped: (b0 << 2) | (fc1 << 1) | fc2_alt,
                                    abs_margin: euclid_margin_i16(sn, fn1),
                                },
                            );
                        }
                    }
                    let fn2 = 3 + (b0 << 1) + b1;
                    if is_active_i16(sn, fn2) {
                        consider_inner(
                            &mut best_inner,
                            SplitRec {
                                sn_id: rec.sn_id,
                                sn_depth: rec.sn_depth,
                                local_level: 2,
                                exit_flipped: (b0 << 2) | (b1 << 1) | (b2 ^ 1),
                                abs_margin: euclid_margin_i16(sn, fn2),
                            },
                        );
                    }
                } else {
                    let base = rec.sn_id * (p + 1);
                    if rec.local_level == 0 {
                        let fn1 = 1 + b0;
                        if is_active_f32(base, fn1) {
                            let fc1 = b1 ^ 1;
                            let fn2_alt = 3 + (b0 << 1) + fc1;
                            let fc2_alt = is_neg_sign(dot_hp_f32(base, fn2_alt));
                            let d_fn1 = dot_hp_f32(base, fn1);
                            consider_inner(
                                &mut best_inner,
                                SplitRec {
                                    sn_id: rec.sn_id,
                                    sn_depth: rec.sn_depth,
                                    local_level: 1,
                                    exit_flipped: (b0 << 2) | (fc1 << 1) | fc2_alt,
                                    abs_margin: euclid_margin_f32(base, fn1, d_fn1),
                                },
                            );
                        }
                    }
                    let fn2 = 3 + (b0 << 1) + b1;
                    if is_active_f32(base, fn2) {
                        let d_fn2 = dot_hp_f32(base, fn2);
                        consider_inner(
                            &mut best_inner,
                            SplitRec {
                                sn_id: rec.sn_id,
                                sn_depth: rec.sn_depth,
                                local_level: 2,
                                exit_flipped: (b0 << 2) | (b1 << 1) | (b2 ^ 1),
                                abs_margin: euclid_margin_f32(base, fn2, d_fn2),
                            },
                        );
                    }
                }
            }

            if is_direct_leaf {
                return (lf_base + (meta & 0x7Fu8) as u32, best_inner);
            }

            let mut c2 = (int_base + meta as u32) as usize;
            if !record_inner {
                let lid = loop {
                    *hops_used += 1;
                    let (is_lf, nxt) = self.step_node(c2, q_i16, q_f32, tier);
                    if is_lf {
                        break nxt;
                    }
                    c2 = nxt as usize;
                };
                return (lid, None);
            }

            let mut d2 = rec.sn_depth + 1;
            let lid = if self.use_i16 {
                loop {
                    *hops_used += 1;
                    let sn = &self.nodes_i16[c2];
                    let d0 = dot_hp_i16(sn, 0);
                    let c0 = usize::from(d0 < 0);
                    let n1 = 1 + c0;
                    let d1 = dot_hp_i16(sn, n1);
                    let c1 = usize::from(d1 < 0);
                    let n2 = 3 + (c0 << 1) + c1;
                    let d2_val = dot_hp_i16(sn, n2);
                    let c2_bit = usize::from(d2_val < 0);

                    if is_active_i16(sn, 0) {
                        let fc0 = c0 ^ 1;
                        let fn1 = 1 + fc0;
                        let fc1 = usize::from(dot_hp_i16(sn, fn1) < 0);
                        let fn2 = 3 + (fc0 << 1) + fc1;
                        let fc2 = usize::from(dot_hp_i16(sn, fn2) < 0);
                        consider_inner(
                            &mut best_inner,
                            SplitRec {
                                sn_id: c2,
                                sn_depth: d2,
                                local_level: 0,
                                exit_flipped: (fc0 << 2) | (fc1 << 1) | fc2,
                                abs_margin: euclid_margin_i16(sn, 0),
                            },
                        );
                    }
                    if is_active_i16(sn, n1) {
                        let fc1 = c1 ^ 1;
                        let fn2 = 3 + (c0 << 1) + fc1;
                        let fc2 = usize::from(dot_hp_i16(sn, fn2) < 0);
                        consider_inner(
                            &mut best_inner,
                            SplitRec {
                                sn_id: c2,
                                sn_depth: d2,
                                local_level: 1,
                                exit_flipped: (c0 << 2) | (fc1 << 1) | fc2,
                                abs_margin: euclid_margin_i16(sn, n1),
                            },
                        );
                    }
                    if is_active_i16(sn, n2) {
                        let fc2 = c2_bit ^ 1;
                        consider_inner(
                            &mut best_inner,
                            SplitRec {
                                sn_id: c2,
                                sn_depth: d2,
                                local_level: 2,
                                exit_flipped: (c0 << 2) | (c1 << 1) | fc2,
                                abs_margin: euclid_margin_i16(sn, n2),
                            },
                        );
                    }

                    let m_ch = sn.child_meta[(c0 << 2) | (c1 << 1) | c2_bit];
                    if (m_ch & 0x80u8) != 0 {
                        break sn.leaf_base + (m_ch & 0x7Fu8) as u32;
                    }
                    c2 = (sn.internal_base + m_ch as u32) as usize;
                    d2 += 1;
                }
            } else {
                let stride = p + 1;
                loop {
                    *hops_used += 1;
                    let base = c2 * stride;
                    let d0 = dot_hp_f32(base, 0);
                    let c0 = is_neg_sign(d0);
                    let n1 = 1 + c0;
                    let d1 = dot_hp_f32(base, n1);
                    let c1 = is_neg_sign(d1);
                    let n2 = 3 + (c0 << 1) + c1;
                    let d2_val = dot_hp_f32(base, n2);
                    let c2_bit = is_neg_sign(d2_val);

                    if is_active_f32(base, 0) {
                        let fc0 = c0 ^ 1;
                        let fn1 = 1 + fc0;
                        let fc1 = is_neg_sign(dot_hp_f32(base, fn1));
                        let fn2 = 3 + (fc0 << 1) + fc1;
                        let fc2 = is_neg_sign(dot_hp_f32(base, fn2));
                        consider_inner(
                            &mut best_inner,
                            SplitRec {
                                sn_id: c2,
                                sn_depth: d2,
                                local_level: 0,
                                exit_flipped: (fc0 << 2) | (fc1 << 1) | fc2,
                                abs_margin: euclid_margin_f32(base, 0, d0),
                            },
                        );
                    }
                    if is_active_f32(base, n1) {
                        let fc1 = c1 ^ 1;
                        let fn2 = 3 + (c0 << 1) + fc1;
                        let fc2 = is_neg_sign(dot_hp_f32(base, fn2));
                        consider_inner(
                            &mut best_inner,
                            SplitRec {
                                sn_id: c2,
                                sn_depth: d2,
                                local_level: 1,
                                exit_flipped: (c0 << 2) | (fc1 << 1) | fc2,
                                abs_margin: euclid_margin_f32(base, n1, d1),
                            },
                        );
                    }
                    if is_active_f32(base, n2) {
                        let fc2 = c2_bit ^ 1;
                        consider_inner(
                            &mut best_inner,
                            SplitRec {
                                sn_id: c2,
                                sn_depth: d2,
                                local_level: 2,
                                exit_flipped: (c0 << 2) | (c1 << 1) | fc2,
                                abs_margin: euclid_margin_f32(base, n2, d2_val),
                            },
                        );
                    }

                    let m = &self.f32_meta[c2];
                    let m_ch = m.child_meta[(c0 << 2) | (c1 << 1) | c2_bit];
                    if (m_ch & 0x80u8) != 0 {
                        break m.leaf_base + (m_ch & 0x7Fu8) as u32;
                    }
                    c2 = (m.internal_base + m_ch as u32) as usize;
                    d2 += 1;
                }
            };
            (lid, best_inner)
        };

        // Pre-select the two closest splits to decide whether a diagonal 2-flip corner probe
        // should reserve the final slot within `cap = max_flips.min(8)`.
        for f in 0..nrec.min(2) {
            let mut best_i = f;
            for i in (f + 1)..nrec {
                if recs[i].abs_margin < recs[best_i].abs_margin {
                    best_i = i;
                }
            }
            recs.swap(f, best_i);
        }

        let want_2flip = cap >= 3
            && nrec >= 2
            && recs[0].abs_margin < CORNER_2FLIP_THRESH
            && recs[1].abs_margin < CORNER_2FLIP_THRESH;
        let outer_idx = if want_2flip {
            let r0 = recs[0];
            let r1 = recs[1];
            if (r0.sn_depth, r0.local_level) <= (r1.sn_depth, r1.local_level) {
                0usize
            } else {
                1usize
            }
        } else {
            usize::MAX
        };

        let hop_budget = cap.saturating_mul(self.max_super_depth);
        let mut hops_used = 0usize;
        let mut best_inner: Option<SplitRec> = None;
        let mut did_2flip = false;
        let mut n_out = 0usize;

        let push_unique = |out_lids: &mut [u32; 8], n_out: &mut usize, lid: u32| {
            if lid == u32::MAX || lid == primary_leaf || *n_out >= cap {
                return;
            }
            if !out_lids[..*n_out].contains(&lid) {
                out_lids[*n_out] = lid;
                *n_out += 1;
            }
        };

        for f in 0..nrec {
            if n_out >= cap {
                break;
            }
            if want_2flip && !did_2flip && n_out == cap - 1 && f > outer_idx {
                did_2flip = true;
                if let Some(irec) = best_inner {
                    if irec.abs_margin < CORNER_2FLIP_THRESH {
                        let (c_lid, _) = descend_from_rec(irec, false, &mut hops_used, hop_budget);
                        push_unique(out_lids, &mut n_out, c_lid);
                        if n_out >= cap {
                            break;
                        }
                    }
                }
            }
            if f >= 2 {
                let mut best_i = f;
                for i in (f + 1)..nrec {
                    if recs[i].abs_margin < recs[best_i].abs_margin {
                        best_i = i;
                    }
                }
                recs.swap(f, best_i);
            }
            let rec_inner = want_2flip && f == outer_idx;
            let (nbr_lid, inner_opt) =
                descend_from_rec(recs[f], rec_inner, &mut hops_used, hop_budget);
            if rec_inner {
                best_inner = inner_opt;
            }
            push_unique(out_lids, &mut n_out, nbr_lid);
        }

        if want_2flip && !did_2flip && n_out < cap {
            if let Some(irec) = best_inner {
                if irec.abs_margin < CORNER_2FLIP_THRESH {
                    let (c_lid, _) = descend_from_rec(irec, false, &mut hops_used, hop_budget);
                    push_unique(out_lids, &mut n_out, c_lid);
                }
            }
        }
        n_out
    }
}
