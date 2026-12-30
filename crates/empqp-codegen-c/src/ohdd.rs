//! Zero-backtracking `TondelOhdd` static controller preparation for freestanding C99 emission (`ohdd`).
//!
//! # Architectural Boundary
//! Thin adapter over [`empqp_online::index::tondel_ohdd::TondelOhdd`]
//! and [`empqp_online::index::preprocess::CanonicalPartition`]. Shares one bit-exact sign-canonical
//! plane dictionary between OHDD internal splits and region halfspaces, strips provably path-implied
//! halfspaces from single-region leaves in strict zero-backtrack trees, uses compact `uint16_t`
//! indices whenever counts fit, elides `region_mid` when local cancellation is absent, and populates
//! exact static [`WcetReport`] bounds.

use std::collections::HashMap;

use empqp_core::cpu::fmadd;
use empqp_online::index::preprocess::{CanonicalPartition, CenteredHalfspaces, RegionAabbBounds};
use empqp_online::index::tondel_ohdd::{
    DictNode12, OhddPlanePrecision, TondelOhdd, TondelOhddConfig,
};

use crate::bvh::{
    canonicalize_plane_bits, dot_bound_is_provably_finite, quantize_f32_directed, quantize_scalar,
    HalfspaceStorage,
};
use crate::wcet::{OhddWcetLayout, WcetReport, OHDD_MAX_DEPTH_LIMIT, OHDD_MAX_INDEX_COUNT};
use crate::{CodegenBoundaryPolicy, CodegenError, CodegenOptions, ScalarType};

/// Target-quantized zero-backtracking `TondelOhdd` tables ready for static C99 `.rodata` emission.
#[derive(Clone, Debug)]
pub(crate) struct PreparedOhdd {
    /// Root handle (`0` if internal nodes exist; `leaf_bit | leaf_idx` if single-leaf).
    pub root: u32,
    /// True when internal nodes use compact `6 B` `uint16_t` (`leaf_bit = 0x8000`, `mask = 0x7FFF`).
    pub node_idx_u16: bool,
    /// True when `leaf_offs` fits in `uint16_t` (`leaf_regs.len() <= 65535`).
    pub leaf_off_u16: bool,
    /// True when `leaf_regs` fits in `uint16_t` (`n_regions <= 65535`).
    pub leaf_reg_u16: bool,
    /// Exact longest root-to-leaf path length (`0` for single-leaf tree).
    pub max_depth: usize,
    /// Configured maximum alternate dual-branch leaves (`0` => strict zero-backtrack).
    pub max_dual_branches: usize,
    /// Static outer-loop visit cap (`1 + max_dual_branches` for pure trees; bounded DAG path
    /// count when DAG sharing is enabled so duplicate leaves never starve distinct leaves).
    pub max_visits: usize,
    /// Calibrated boundary guard `eps_frag` quantized to `scalar` (`0.0` when `max_dual_branches == 0`).
    pub eps_frag: f64,
    /// Internal nodes (`plane_id`, `left`, `right`) with `left`/`right` encoded using `self.leaf_bit()`.
    pub nodes: Vec<DictNode12>,
    /// Compact CSR leaf offsets (`[n_leaves + 1]`) into `leaf_regs`.
    pub leaf_offs: Vec<u32>,
    /// Region indices inside leaves (sorted by descending Chebyshev radius).
    pub leaf_regs: Vec<u32>,
    /// Target-quantized per-region AABB midpoints `[n_regions * p]` (empty when elided!).
    pub region_mid: Vec<f64>,
}

impl PreparedOhdd {
    #[inline]
    pub(crate) const fn leaf_bit(&self) -> u32 {
        if self.node_idx_u16 {
            0x8000u32
        } else {
            0x8000_0000u32
        }
    }

    #[inline]
    pub(crate) const fn idx_mask(&self) -> u32 {
        if self.node_idx_u16 {
            0x7FFFu32
        } else {
            0x7FFF_FFFFu32
        }
    }

    #[inline]
    pub(crate) fn emit_region_mid(&self) -> bool {
        !self.region_mid.is_empty()
    }

    /// Build a bit-deterministic, target-quantized `TondelOhdd` + unified deduplicated halfspace
    /// storage + exact static [`WcetReport`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build(
        centered: &CenteredHalfspaces,
        aabb: &RegionAabbBounds,
        orig_hs_offsets: &[u32],
        orig_a_hat: &[f64],
        orig_b_hat: &[f64],
        n_out: usize,
        nh: usize,
        tol: f64,
        emit_region_mid: bool,
        boundary_policy: CodegenBoundaryPolicy,
        extra_domain_bytes: usize,
        extra_clip_bytes: usize,
        opts: &CodegenOptions,
    ) -> Result<(Self, Vec<u32>, HalfspaceStorage, bool, bool, WcetReport), CodegenError> {
        let p = centered.p;
        let nr = centered.n_regions;
        let scalar = opts.scalar;
        let storage_scalar = opts.effective_storage_scalar();

        let mut region_mid = if emit_region_mid {
            Vec::with_capacity(nr * p)
        } else {
            Vec::new()
        };
        if emit_region_mid {
            for r in 0..nr {
                for j in 0..p {
                    let lo = aabb.lo[r * p + j];
                    let hi = aabb.hi[r * p + j];
                    let mid = match storage_scalar {
                        ScalarType::F64 => (0.5_f64 * lo) + (0.5_f64 * hi),
                        ScalarType::F32 => {
                            ((0.5_f32 * (lo as f32)) + (0.5_f32 * (hi as f32))) as f64
                        }
                    };
                    region_mid.push(quantize_scalar(mid, storage_scalar, "region_mid")?);
                }
            }
        }

        let is_f32 = scalar == ScalarType::F32 || storage_scalar == ScalarType::F32;
        let target_eps = if is_f32 {
            f32::EPSILON as f64
        } else {
            f64::EPSILON
        };
        let lp_safety = if is_f32 { 1.0e-6_f64 } else { 1.0e-11_f64 };

        let mut dom_max_abs = vec![0.0_f64; p];
        for j in 0..p {
            let lo = centered.dom_norm_lo.get(j).copied().unwrap_or(-1.0);
            let hi = centered.dom_norm_hi.get(j).copied().unwrap_or(1.0);
            dom_max_abs[j] = lo.abs().max(hi.abs());
        }
        for r in 0..nr {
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
        let dom_l1: f64 = dom_max_abs.iter().sum();
        let dom_linf: f64 = dom_max_abs.iter().copied().fold(0.0_f64, f64::max);

        // Deduplicate region halfspaces with tight `1e-11` tolerance so canonical facets match exact H-rep.
        let canon = CanonicalPartition::build(centered, 1.0e-11);
        let min_dedup_eps = canon.dedup_tol * (1.0 + dom_l1) + 1.0e-11_f64;

        let mut max_hs_mag = 0.0_f64;
        for h in 0..nh {
            let mut mag = centered.b_hat[h].abs();
            for j in 0..p {
                mag = fmadd(centered.a_hat[h * p + j].abs(), dom_max_abs[j], mag);
            }
            if mag.is_finite() && mag > max_hs_mag {
                max_hs_mag = mag;
            }
        }
        let mut pre_max_plane_mag = 2.0 * dom_linf;
        for pl in &canon.planes {
            if pl.freq_neg > 0 && pl.freq_pos > 0 {
                let mut mag = pl.b.abs();
                for j in 0..p {
                    mag = fmadd(pl.a[j].abs(), dom_max_abs[j], mag);
                }
                if mag.is_finite() && mag > pre_max_plane_mag {
                    pre_max_plane_mag = mag;
                }
            }
        }
        let fl_t_hs_err = ((p + 4) as f64) * 2.0 * target_eps * (1.0 + max_hs_mag);
        let pre_fl_plane_err = ((p + 4) as f64) * 2.0 * target_eps * (1.0 + pre_max_plane_mag);

        let mut ocfg = TondelOhddConfig {
            objective: opts.ohdd.objective,
            layout: opts.ohdd.layout,
            plane_precision: match storage_scalar {
                ScalarType::F64 => OhddPlanePrecision::F64,
                ScalarType::F32 => OhddPlanePrecision::F32,
            },
            max_leaf: opts.ohdd.max_leaf,
            max_depth: opts.ohdd.max_depth,
            max_nodes: opts.ohdd.max_nodes,
            enable_ohdd_dag: opts.ohdd.enable_dag,
            allow_axis_medians: true,
            class_eps: 0.0,
            pad_region_halfspaces: true,
            hs_tol_pad: tol,
            quantize_planes_f32: is_f32,
            max_dual_branches: opts.ohdd.max_dual_branches,
            ..TondelOhddConfig::default()
        };
        if opts.ohdd.max_dual_branches == 0 {
            ocfg.conservative_margin = lp_safety;
            ocfg.path_cut_pad = lp_safety;
            ocfg.eps_frag = 0.0;
        } else {
            let pre_eps_floor = tol + fl_t_hs_err + pre_fl_plane_err + min_dedup_eps + lp_safety;
            let pre_eps = pre_eps_floor.max(opts.ohdd.eps_frag);
            ocfg.conservative_margin = 0.0;
            ocfg.path_cut_pad = pre_eps + pre_fl_plane_err + lp_safety;
            ocfg.eps_frag = pre_eps;
        }
        ocfg.threads = 1;

        let ohdd = TondelOhdd::build(centered, aabb, &canon, None, &ocfg);

        if ohdd.root == u32::MAX || ohdd.leaves.is_empty() || ohdd.leaf_regions.is_empty() {
            return Err(CodegenError::InvalidDimensions(
                "OHDD build produced empty root or leaves".into(),
            ));
        }
        if ohdd.nodes.len() >= OHDD_MAX_INDEX_COUNT {
            return Err(CodegenError::InvalidDimensions(format!(
                "ohdd.nodes.len() ({}) exceeds 31-bit index limit ({OHDD_MAX_INDEX_COUNT})",
                ohdd.nodes.len()
            )));
        }
        if ohdd.leaves.len() >= OHDD_MAX_INDEX_COUNT {
            return Err(CodegenError::InvalidDimensions(format!(
                "ohdd.leaves.len() ({}) exceeds 31-bit index limit ({OHDD_MAX_INDEX_COUNT})",
                ohdd.leaves.len()
            )));
        }

        // Pack initial leaves into contiguous CSR (`orig_leaf_offs`, `orig_leaf_regs`).
        let mut orig_leaf_offs = Vec::with_capacity(ohdd.leaves.len() + 1);
        let mut orig_leaf_regs = Vec::with_capacity(ohdd.leaf_regions.len());
        orig_leaf_offs.push(0u32);
        for lf in &ohdd.leaves {
            let s = lf.off as usize;
            let e = s + lf.cnt as usize;
            orig_leaf_regs.extend_from_slice(&ohdd.leaf_regions[s..e]);
            orig_leaf_offs.push(orig_leaf_regs.len() as u32);
        }
        if u32::try_from(orig_leaf_regs.len()).is_err() {
            return Err(CodegenError::InvalidDimensions(format!(
                "ohdd leaf_regs.len() ({}) exceeds uint32_t range",
                orig_leaf_regs.len()
            )));
        }

        let raw_max_depth = ohdd.stats.max_depth;
        if raw_max_depth > OHDD_MAX_DEPTH_LIMIT {
            return Err(CodegenError::OhddDepthExceeded {
                depth: raw_max_depth,
                limit: OHDD_MAX_DEPTH_LIMIT,
            });
        }

        // Quantize OHDD split planes and seed the unified bit-exact plane dictionary.
        let orig_n_ohdd_planes = if ohdd.nodes.is_empty() {
            0
        } else {
            ohdd.planes_b_f64.len()
        };
        if u32::try_from(orig_n_ohdd_planes).is_err() {
            return Err(CodegenError::InvalidDimensions(format!(
                "ohdd n_planes ({orig_n_ohdd_planes}) exceeds uint32_t range"
            )));
        }
        let stride = p + 1;
        let mut unified_planes = Vec::with_capacity(orig_n_ohdd_planes.saturating_add(nh) * stride);
        let mut plane_map: HashMap<Vec<u64>, (u32, bool)> =
            HashMap::with_capacity(orig_n_ohdd_planes.saturating_add(nh));

        let mut actual_max_plane_mag = 0.0_f64;
        let mut plane_quant_err = 0.0_f64;
        let mut a_tmp = vec![0.0_f64; p];
        for pid in 0..orig_n_ohdd_planes {
            let b_raw = ohdd.planes_b_f64[pid];
            let b_q = quantize_scalar(b_raw, storage_scalar, "ohdd_plane_b")?;
            let mut mag = b_q.abs();
            let mut qerr = (b_q - b_raw).abs();
            for j in 0..p {
                let a_raw = ohdd.planes_a_f64[pid * p + j];
                let a_q = quantize_scalar(a_raw, storage_scalar, "ohdd_plane_a")?;
                a_tmp[j] = a_q;
                mag = fmadd(a_q.abs(), dom_max_abs[j], mag);
                qerr = fmadd((a_q - a_raw).abs(), dom_max_abs[j], qerr);
            }
            if !mag.is_finite() {
                return Err(CodegenError::ScalarOverflow {
                    field: "ohdd_plane_b",
                    value: b_raw,
                });
            }
            actual_max_plane_mag = actual_max_plane_mag.max(mag);
            plane_quant_err = plane_quant_err.max(qerr);
            // Store OHDD split plane with original sign so internal traversal needs zero sign flips.
            unified_planes.extend_from_slice(&a_tmp);
            unified_planes.push(b_q);
            let (ckey, p_was_neg, _) = canonicalize_plane_bits(&a_tmp, b_q, storage_scalar);
            plane_map.entry(ckey).or_insert((pid as u32, p_was_neg));
        }
        if opts.ohdd.max_dual_branches == 0 && plane_quant_err > 0.0 {
            return Err(CodegenError::InvalidDimensions(format!(
                "nonzero post-classification plane quantization drift ({plane_quant_err:.3e}) in zero-backtrack OHDD"
            )));
        }

        // Map every region halfspace into the unified plane dictionary (bit-exact with optional sign flip).
        let mut raw_hs_refs = Vec::with_capacity(nh);
        for h in 0..nh {
            let a_row = &orig_a_hat[h * p..(h + 1) * p];
            let b_val = orig_b_hat[h];
            let (ckey, h_was_neg, canon_row) =
                canonicalize_plane_bits(a_row, b_val, storage_scalar);
            let (pid, flipped) = if let Some(&(existing_pid, p_was_neg)) = plane_map.get(&ckey) {
                (existing_pid, h_was_neg ^ p_was_neg)
            } else {
                let new_pid = (unified_planes.len() / stride) as u32;
                unified_planes.extend_from_slice(&canon_row);
                plane_map.insert(ckey, (new_pid, false));
                (new_pid, h_was_neg)
            };
            raw_hs_refs.push(pid | if flipped { 0x8000_0000u32 } else { 0u32 });
        }

        let provably_finite_dots = boundary_policy != CodegenBoundaryPolicy::Extrapolate
            && dot_bound_is_provably_finite(
                &unified_planes,
                unified_planes.len() / stride,
                p,
                &dom_max_abs,
                scalar,
            );

        // Strict zero-backtrack tree (`max_dual == 0 && !enable_dag`): strip halfspaces that are
        // 100% mathematically proved `<= 0` along every root-to-leaf path reaching a single-region leaf.
        let mut emitted_hs_offsets = orig_hs_offsets.to_vec();
        let mut emitted_hs_refs = raw_hs_refs;
        if opts.ohdd.max_dual_branches == 0 && !opts.ohdd.enable_dag && !ohdd.nodes.is_empty() {
            let mut seen_cnt = vec![0usize; nr];
            let mut all_single = vec![false; nr];
            let mut reg_implied: Vec<Vec<(u32, bool)>> = vec![Vec::new(); nr];

            enum DfsAct {
                Enter(u32),
                Pop,
                PushEnter(u32, bool, u32),
            }
            let mut path: Vec<(u32, bool)> = Vec::with_capacity(raw_max_depth + 2);
            let mut st = Vec::with_capacity(raw_max_depth * 3 + 4);
            st.push(DfsAct::Enter(ohdd.root));
            while let Some(act) = st.pop() {
                match act {
                    DfsAct::Pop => {
                        path.pop();
                    }
                    DfsAct::PushEnter(pid, is_right, child) => {
                        path.push((pid, is_right));
                        st.push(DfsAct::Pop);
                        st.push(DfsAct::Enter(child));
                    }
                    DfsAct::Enter(cur) => {
                        if (cur & 0x8000_0000u32) != 0 {
                            let lid = (cur & 0x7FFF_FFFFu32) as usize;
                            let lo = orig_leaf_offs[lid] as usize;
                            let hi = orig_leaf_offs[lid + 1] as usize;
                            let cnt = hi - lo;
                            if cnt == 1 {
                                let r = orig_leaf_regs[lo] as usize;
                                if seen_cnt[r] == 0 {
                                    all_single[r] = true;
                                    reg_implied[r].clone_from(&path);
                                } else if all_single[r] {
                                    reg_implied[r].retain(|x| path.contains(x));
                                }
                                seen_cnt[r] += 1;
                            } else {
                                for &ru in &orig_leaf_regs[lo..hi] {
                                    let r = ru as usize;
                                    all_single[r] = false;
                                    reg_implied[r].clear();
                                    seen_cnt[r] += 1;
                                }
                            }
                        } else {
                            let nd = ohdd.nodes[cur as usize];
                            st.push(DfsAct::PushEnter(nd.plane_id, true, nd.right));
                            st.push(DfsAct::PushEnter(nd.plane_id, false, nd.left));
                        }
                    }
                }
            }

            let mut new_offs = Vec::with_capacity(nr + 1);
            let mut new_refs = Vec::with_capacity(emitted_hs_refs.len());
            new_offs.push(0u32);
            for r in 0..nr {
                let s = orig_hs_offsets[r] as usize;
                let e = orig_hs_offsets[r + 1] as usize;
                if all_single[r] && !reg_implied[r].is_empty() {
                    for &href in &emitted_hs_refs[s..e] {
                        let pid = href & 0x7FFF_FFFFu32;
                        let flipped = (href & 0x8000_0000u32) != 0;
                        if !reg_implied[r].contains(&(pid, flipped)) {
                            new_refs.push(href);
                        }
                    }
                } else {
                    new_refs.extend_from_slice(&emitted_hs_refs[s..e]);
                }
                new_offs.push(new_refs.len() as u32);
            }
            emitted_hs_offsets = new_offs;
            emitted_hs_refs = new_refs;
        }

        // Post-build exact leaf deduplication + bottom-up identical subtree DAG compaction +
        // BFS cache-hot renumbering (100% bit-exact functional equivalence).
        let mut leaf_map: HashMap<&[u32], u32> = HashMap::with_capacity(ohdd.leaves.len());
        let mut leaf_offs = Vec::with_capacity(ohdd.leaves.len() + 1);
        let mut leaf_regs = Vec::with_capacity(orig_leaf_regs.len());
        let mut leaf_remap = vec![0u32; ohdd.leaves.len()];
        leaf_offs.push(0u32);
        for lid in 0..ohdd.leaves.len() {
            let s = orig_leaf_offs[lid] as usize;
            let e = orig_leaf_offs[lid + 1] as usize;
            let slice = &orig_leaf_regs[s..e];
            let new_lid = if let Some(&existing) = leaf_map.get(slice) {
                existing
            } else {
                let id = (leaf_offs.len() - 1) as u32;
                leaf_regs.extend_from_slice(slice);
                leaf_offs.push(leaf_regs.len() as u32);
                leaf_map.insert(slice, id);
                id
            };
            leaf_remap[lid] = new_lid;
        }
        let n_leaves = leaf_offs.len() - 1;
        let post_leaf_merges = ohdd.leaves.len().saturating_sub(n_leaves);

        let mut post_node_merges = 0usize;
        let (dedup_root, dedup_nodes, dedup_first_orig) =
            if !ohdd.nodes.is_empty() && (ohdd.root & 0x8000_0000u32) == 0 {
                let n_orig = ohdd.nodes.len();
                let mut resolved = vec![u32::MAX; n_orig];
                let mut node_map: HashMap<(u32, u32, u32), u32> = HashMap::with_capacity(n_orig);
                let mut out_nodes: Vec<DictNode12> = Vec::with_capacity(n_orig);
                let mut first_orig: Vec<usize> = Vec::with_capacity(n_orig);
                let mut st: Vec<(usize, bool)> = Vec::with_capacity(raw_max_depth * 2 + 4);
                st.push((ohdd.root as usize, false));
                while let Some((u, exit)) = st.pop() {
                    if resolved[u] != u32::MAX {
                        continue;
                    }
                    let nd = ohdd.nodes[u];
                    if !exit {
                        st.push((u, true));
                        for ch in [nd.right, nd.left] {
                            if (ch & 0x8000_0000u32) == 0 {
                                let cu = ch as usize;
                                if resolved[cu] == u32::MAX {
                                    st.push((cu, false));
                                }
                            }
                        }
                    } else {
                        let map_ch = |ch: u32| -> u32 {
                            if (ch & 0x8000_0000u32) != 0 {
                                0x8000_0000u32 | leaf_remap[(ch & 0x7FFF_FFFFu32) as usize]
                            } else {
                                resolved[ch as usize]
                            }
                        };
                        let nl = map_ch(nd.left);
                        let nr_c = map_ch(nd.right);
                        if nl == nr_c && provably_finite_dots {
                            resolved[u] = nl;
                            post_node_merges += 1;
                        } else if let Some(&existing) = node_map.get(&(nd.plane_id, nl, nr_c)) {
                            first_orig[existing as usize] = first_orig[existing as usize].min(u);
                            resolved[u] = existing;
                            post_node_merges += 1;
                        } else {
                            let nid = out_nodes.len() as u32;
                            out_nodes.push(DictNode12 {
                                plane_id: nd.plane_id,
                                left: nl,
                                right: nr_c,
                            });
                            first_orig.push(u);
                            node_map.insert((nd.plane_id, nl, nr_c), nid);
                            resolved[u] = nid;
                        }
                    }
                }
                (resolved[ohdd.root as usize], out_nodes, first_orig)
            } else {
                let lid = (ohdd.root & 0x7FFF_FFFFu32) as usize;
                (0x8000_0000u32 | leaf_remap[lid], Vec::new(), Vec::new())
            };

        // Preserve TondelOhdd's cache-oblivious vEB order (root first, remaining sorted by first
        // original vEB index) and compute exact compacted DAG longest depth & total root-to-leaf
        // paths in a single iterative post-order DP pass.
        let (bfs_root, mut bfs_nodes, max_depth, total_dag_paths) =
            if (dedup_root & 0x8000_0000u32) != 0 {
                (dedup_root, Vec::new(), 0usize, 1usize)
            } else {
                let mut order: Vec<usize> = (0..dedup_nodes.len()).collect();
                let root_u = dedup_root as usize;
                order.sort_unstable_by_key(|&u| (u != root_u, dedup_first_orig[u]));
                let mut new_id = vec![0u32; dedup_nodes.len()];
                for (pos, &u) in order.iter().enumerate() {
                    new_id[u] = pos as u32;
                }
                let mut nodes_out = Vec::with_capacity(order.len());
                for &u in &order {
                    let nd = dedup_nodes[u];
                    let r_ch = |ch: u32| -> u32 {
                        if (ch & 0x8000_0000u32) != 0 {
                            ch
                        } else {
                            new_id[ch as usize]
                        }
                    };
                    nodes_out.push(DictNode12 {
                        plane_id: nd.plane_id,
                        left: r_ch(nd.left),
                        right: r_ch(nd.right),
                    });
                }
                let n_int = nodes_out.len();
                let mut depth_dp = vec![0usize; n_int];
                let mut paths_dp = vec![0usize; n_int];
                let mut state = vec![0u8; n_int];
                let mut st = Vec::with_capacity(raw_max_depth * 2 + 4);
                st.push((0usize, false));
                while let Some((u, exit)) = st.pop() {
                    if !exit {
                        if state[u] != 0 {
                            continue;
                        }
                        state[u] = 1;
                        st.push((u, true));
                        let nd = nodes_out[u];
                        for ch in [nd.left, nd.right] {
                            if (ch & 0x8000_0000u32) == 0 && state[ch as usize] == 0 {
                                st.push((ch as usize, false));
                            }
                        }
                    } else {
                        let nd = nodes_out[u];
                        let (ld, lp) = if (nd.left & 0x8000_0000u32) != 0 {
                            (0usize, 1usize)
                        } else {
                            let li = nd.left as usize;
                            (depth_dp[li], paths_dp[li])
                        };
                        let (rd, rp) = if (nd.right & 0x8000_0000u32) != 0 {
                            (0usize, 1usize)
                        } else {
                            let ri = nd.right as usize;
                            (depth_dp[ri], paths_dp[ri])
                        };
                        depth_dp[u] = 1 + ld.max(rd);
                        paths_dp[u] = lp.saturating_add(rp);
                        state[u] = 2;
                    }
                }
                (0u32, nodes_out, depth_dp[0], paths_dp[0])
            };

        // Compact & order unified plane table: BFS-hot OHDD split planes first, then remaining HS planes.
        let old_total_planes = unified_planes.len() / stride;
        let mut plane_remap = vec![u32::MAX; old_total_planes];
        let mut compact_planes = Vec::with_capacity(unified_planes.len());
        for nd in &bfs_nodes {
            let pid = nd.plane_id as usize;
            if plane_remap[pid] == u32::MAX {
                plane_remap[pid] = (compact_planes.len() / stride) as u32;
                compact_planes.extend_from_slice(&unified_planes[pid * stride..(pid + 1) * stride]);
            }
        }
        let n_ohdd_planes = compact_planes.len() / stride;
        for &href in &emitted_hs_refs {
            let pid = (href & 0x7FFF_FFFFu32) as usize;
            if plane_remap[pid] == u32::MAX {
                plane_remap[pid] = (compact_planes.len() / stride) as u32;
                compact_planes.extend_from_slice(&unified_planes[pid * stride..(pid + 1) * stride]);
            }
        }
        for nd in &mut bfs_nodes {
            nd.plane_id = plane_remap[nd.plane_id as usize];
        }
        for href in &mut emitted_hs_refs {
            let sign = *href & 0x8000_0000u32;
            let pid = (*href & 0x7FFF_FFFFu32) as usize;
            *href = plane_remap[pid] | sign;
        }
        unified_planes = compact_planes;

        let n_total_planes = unified_planes.len() / stride;
        let emitted_hs_count = emitted_hs_refs.len();
        let ref_u16 = n_total_planes <= 32_767;
        let node_idx_u16 = n_ohdd_planes <= 65_535 && bfs_nodes.len() < 32_768 && n_leaves < 32_768;
        let leaf_off_u16 = leaf_regs.len() <= 65_535;
        let leaf_reg_u16 = nr <= 65_535;

        // Decide unified Indexed vs Flat halfspace storage (always Indexed when internal nodes exist
        // so OHDD split planes and halfspaces share ONE plane table with zero duplication).
        let s_bytes = storage_scalar.size_bytes();
        let use_indexed = if !bfs_nodes.is_empty() {
            true
        } else if emitted_hs_count == 0 {
            false
        } else {
            let flat_b = emitted_hs_count
                .saturating_mul(stride)
                .saturating_mul(s_bytes);
            let ref_b = if ref_u16 { 2usize } else { 4usize };
            let idx_b = n_total_planes
                .max(1)
                .saturating_mul(stride)
                .saturating_mul(s_bytes)
                .saturating_add(emitted_hs_count.saturating_mul(ref_b));
            idx_b < flat_b
        };

        let (halfspaces, hs_extra_planes) = if use_indexed {
            if unified_planes.is_empty() {
                unified_planes.resize(stride, 0.0);
            }
            if ref_u16 {
                for href in &mut emitted_hs_refs {
                    let sign16 = (*href & 0x8000_0000u32) >> 16;
                    *href = (*href & 0x7FFFu32) | sign16;
                }
            }
            if emitted_hs_refs.is_empty() {
                emitted_hs_refs.push(0u32);
            }
            let extra = n_total_planes.saturating_sub(n_ohdd_planes);
            (
                HalfspaceStorage::Indexed {
                    planes: unified_planes,
                    hs_refs: emitted_hs_refs,
                    ref_u16,
                },
                extra,
            )
        } else {
            emitted_hs_offsets = orig_hs_offsets.to_vec();
            (
                HalfspaceStorage::Flat {
                    a_hat: orig_a_hat.to_vec(),
                    b_hat: orig_b_hat.to_vec(),
                },
                0,
            )
        };

        // Recompute exact max halfspaces & regions per leaf and `hs_off_u16` from final emitted offsets.
        let hs_off_u16 = emitted_hs_offsets.last().copied().unwrap_or(0) <= 65_535;
        let mut max_leaf_halfspaces = 0usize;
        let mut max_leaf_regions = 0usize;
        for lid in 0..n_leaves {
            let lo = leaf_offs[lid] as usize;
            let hi = leaf_offs[lid + 1] as usize;
            max_leaf_regions = max_leaf_regions.max(hi - lo);
            let mut leaf_hs = 0usize;
            for &ru in &leaf_regs[lo..hi] {
                let r = ru as usize;
                leaf_hs += (emitted_hs_offsets[r + 1] - emitted_hs_offsets[r]) as usize;
            }
            max_leaf_halfspaces = max_leaf_halfspaces.max(leaf_hs);
        }

        // Sound upward-rounded `eps_frag` for bounded dual-branch mode.
        let eps_frag = if opts.ohdd.max_dual_branches > 0 {
            let actual_fl_plane_err =
                ((p + 4) as f64) * 2.0 * target_eps * (1.0 + actual_max_plane_mag);
            let sound_eps_floor = tol
                + ocfg.class_eps
                + fl_t_hs_err
                + actual_fl_plane_err
                + plane_quant_err
                + min_dedup_eps
                + lp_safety;
            let raw_eps = sound_eps_floor.max(opts.ohdd.eps_frag);
            match scalar {
                ScalarType::F64 => {
                    let up = raw_eps * (1.0 + 8.0 * f64::EPSILON);
                    quantize_scalar(up, ScalarType::F64, "ohdd_eps_frag")?
                }
                ScalarType::F32 => quantize_f32_directed(raw_eps, true, "ohdd_eps_frag")?,
            }
        } else {
            0.0
        };

        let dag_merges = (ohdd
            .stats
            .dag_internal_merges
            .saturating_add(ohdd.stats.dag_leaf_merges) as usize)
            .saturating_add(post_leaf_merges)
            .saturating_add(post_node_merges);

        let n_distinct_cap = 1usize.saturating_add(opts.ohdd.max_dual_branches);
        let max_visits = if opts.ohdd.max_dual_branches == 0
            || dag_merges == 0
            || bfs_nodes.is_empty()
            || (bfs_root & 0x8000_0000u32) != 0
        {
            n_distinct_cap
        } else {
            let hard_cap = n_distinct_cap
                .saturating_mul(max_depth.saturating_add(1))
                .saturating_mul(4);
            total_dag_paths.max(n_distinct_cap).min(hard_cap)
        };

        // Re-encode node child handles with compact 15-bit leaf bit when `node_idx_u16 == true`.
        let pack_child = |c: u32| -> u32 {
            if node_idx_u16 && (c & 0x8000_0000u32) != 0 {
                0x8000u32 | (c & 0x7FFF_FFFFu32)
            } else {
                c
            }
        };
        let packed_root = pack_child(bfs_root);
        let packed_nodes: Vec<DictNode12> = bfs_nodes
            .iter()
            .map(|nd| DictNode12 {
                plane_id: nd.plane_id,
                left: pack_child(nd.left),
                right: pack_child(nd.right),
            })
            .collect();

        let wcet = WcetReport::compute_ohdd_with_visits(
            p,
            n_out,
            nr,
            nh,
            packed_nodes.len(),
            n_leaves,
            n_ohdd_planes,
            leaf_regs.len(),
            max_depth,
            max_leaf_regions,
            max_leaf_halfspaces,
            opts.ohdd.max_dual_branches,
            dag_merges,
            Some(max_visits),
            scalar,
            OhddWcetLayout {
                node_idx_u16,
                leaf_off_u16,
                leaf_reg_u16,
                hs_off_u16,
                hs_indexed: use_indexed,
                hs_extra_planes,
                hs_emitted_count: if use_indexed { emitted_hs_count } else { nh },
                hs_ref_u16: ref_u16,
                emit_region_mid,
                provably_finite_dots,
                storage_scalar,
                boundary_policy,
                extra_domain_bytes,
                extra_clip_bytes,
            },
        )?;

        let prepared = Self {
            root: packed_root,
            node_idx_u16,
            leaf_off_u16,
            leaf_reg_u16,
            max_depth,
            max_dual_branches: opts.ohdd.max_dual_branches,
            max_visits,
            eps_frag,
            nodes: packed_nodes,
            leaf_offs,
            leaf_regs,
            region_mid,
        };

        Ok((
            prepared,
            emitted_hs_offsets,
            halfspaces,
            hs_off_u16,
            provably_finite_dots,
            wcet,
        ))
    }
}
