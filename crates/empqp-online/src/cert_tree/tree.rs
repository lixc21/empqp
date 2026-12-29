//! Compact zero-duplication shallow hybrid space-partition tree (`ShallowHybridTree`) supporting
//! both 1-comparison axis-aligned splits and `p`-FMA oblique hyperplane splits.
//!
//! Leaves store a `24 B` [`CertifiedLeaf`] referencing a deduplicated [`PreFactoredLdlt`] entry in
//! [`ShallowHybridTree::factors`], keeping 32k+ certified leaves comfortably L3-cache resident
//! (`< 10 MiB`) while providing zero-backtracking root-to-leaf routing and strict static WCET.

#![forbid(unsafe_code)]

use empqp_core::cpu::fmadd;

use super::ldlt_daqp::PreFactoredLdlt;

/// High-bit child handle tag distinguishing leaf indices (`idx | LEAF_TAG_BIT`) from internal nodes.
pub const LEAF_TAG_BIT: u32 = 1u32 << 31;

/// Compact zero-duplication spatial split node supporting axis-aligned and oblique hyperplanes.
///
/// Routing rule:
/// - `axis >= 0`: axis-aligned split `theta[axis] <= thresh` -> `left`, else `right` (1 compare).
/// - `axis < 0` (`-1`): oblique split `dot(oblique_normals[plane_idx], theta) <= thresh` ->
///   `left`, else `right` (`p` FMAs + 1 compare).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SplitNode {
    pub axis: i16,
    pub plane_idx: u32,
    pub thresh: f64,
    pub left: u32,
    pub right: u32,
}

/// Compact certified leaf metadata referencing a deduplicated [`PreFactoredLdlt`] in
/// [`ShallowHybridTree::factors`] (`24 B`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CertifiedLeaf {
    /// Index into [`ShallowHybridTree::factors`] holding this leaf's pre-factored `LDL^T` seed.
    pub factor_id: u32,
    pub certified: bool,
    pub fast_accept_guaranteed: bool,
    pub includes_traversal_flops: bool,
    pub certified_max_k: u16,
    pub certified_max_iters: u32,
    pub certified_max_flops: u64,
}

/// Zero-backtracking shallow hybrid binary partition tree routing `theta in R^p` to a
/// [`CertifiedLeaf`] backed by a deduplicated [`PreFactoredLdlt`] factor pool.
#[derive(Clone, Debug)]
pub struct ShallowHybridTree {
    pub p: usize,
    pub nodes: Vec<SplitNode>,
    /// Packed oblique hyperplane normals of length `n_oblique * p` (row-major).
    pub oblique_normals: Vec<f64>,
    /// Deduplicated pool of leaf `LDL^T` seed factorizations indexed by [`CertifiedLeaf::factor_id`].
    pub factors: Vec<PreFactoredLdlt>,
    pub leaves: Vec<CertifiedLeaf>,
    pub max_depth: u32,
}

impl ShallowHybridTree {
    /// Zero-backtracking root-to-leaf descent returning the matched leaf index in `0..leaves.len()`.
    #[inline]
    pub fn locate_leaf(&self, th: &[f64]) -> usize {
        if self.nodes.is_empty() {
            return 0;
        }
        let p = self.p;
        let th = &th[..p];

        let mut cur: u32 = 0;
        while (cur & LEAF_TAG_BIT) == 0 {
            let node = &self.nodes[cur as usize];
            let go_left = if node.axis >= 0 {
                th[node.axis as usize] <= node.thresh
            } else {
                let base = (node.plane_idx as usize) * p;
                let normal = &self.oblique_normals[base..base + p];
                let mut dot = 0.0f64;
                for (&nj, &tj) in normal.iter().zip(th.iter()) {
                    dot = fmadd(nj, tj, dot);
                }
                dot <= node.thresh
            };
            cur = if go_left { node.left } else { node.right };
        }
        (cur & !LEAF_TAG_BIT) as usize
    }

    /// Borrow the deduplicated [`PreFactoredLdlt`] seed associated with `leaf_idx`.
    #[inline]
    pub fn leaf_factor(&self, leaf_idx: usize) -> &PreFactoredLdlt {
        &self.factors[self.leaves[leaf_idx].factor_id as usize]
    }

    /// Exact memory footprint in bytes across nodes, oblique planes, deduplicated factors, and
    /// certified leaf descriptors.
    pub fn memory_bytes(&self) -> usize {
        let mut total = std::mem::size_of::<Self>()
            + self.nodes.len() * std::mem::size_of::<SplitNode>()
            + self.oblique_normals.len() * std::mem::size_of::<f64>()
            + self.leaves.len() * std::mem::size_of::<CertifiedLeaf>();
        for pf in &self.factors {
            total += pf.memory_bytes();
        }
        total
    }

    /// Strict worst-case scalar floating-point operations for a single root-to-leaf traversal.
    ///
    /// Axis-aligned nodes contribute `1` op (comparison); oblique nodes contribute `2 * p + 1` ops
    /// (`p` FMAs plus 1 comparison).
    pub fn tree_traversal_flops(&self) -> u64 {
        let n_nodes = self.nodes.len();
        if n_nodes == 0 {
            return 0;
        }
        let oblique_cost = (self.p as u64).saturating_mul(2).saturating_add(1);
        let mut visited = vec![false; n_nodes];
        let mut stack: Vec<(u32, u64)> = Vec::with_capacity((self.max_depth as usize).max(16) + 2);
        stack.push((0u32, 0u64));
        let mut max_path_flops = 0u64;

        while let Some((handle, path_flops)) = stack.pop() {
            if (handle & LEAF_TAG_BIT) != 0 {
                if path_flops > max_path_flops {
                    max_path_flops = path_flops;
                }
            } else {
                let u = handle as usize;
                if u >= n_nodes || visited[u] {
                    continue;
                }
                visited[u] = true;
                let node = &self.nodes[u];
                let step = if node.axis >= 0 { 1u64 } else { oblique_cost };
                let next_flops = path_flops.saturating_add(step);
                stack.push((node.right, next_flops));
                stack.push((node.left, next_flops));
            }
        }
        max_path_flops
    }

    /// Global worst-case certification summary across all leaves:
    /// returns `(all_certified, max_iters, max_total_flops)`.
    ///
    /// Executes a single `O(n_nodes)` top-down explicit-stack traversal `(handle, path_flops)`.
    /// Leaves with [`CertifiedLeaf::includes_traversal_flops`] already include their unique
    /// root-to-leaf traversal FLOPs and are never double-counted; manually constructed leaves with
    /// `includes_traversal_flops == false` add `path_flops`.
    pub fn global_certified_stats(&self) -> (bool, u32, u64) {
        if self.leaves.is_empty() {
            return (false, 0, 0);
        }
        let mut all_certified = true;
        let mut max_iters = 0u32;
        for leaf in &self.leaves {
            if !leaf.certified {
                all_certified = false;
            }
            if leaf.certified_max_iters > max_iters {
                max_iters = leaf.certified_max_iters;
            }
        }

        let n_nodes = self.nodes.len();
        if n_nodes == 0 {
            let max_total_flops = self
                .leaves
                .iter()
                .map(|l| l.certified_max_flops)
                .max()
                .unwrap_or(0);
            return (all_certified, max_iters, max_total_flops);
        }

        let oblique_cost = (self.p as u64).saturating_mul(2).saturating_add(1);
        let mut visited = vec![false; n_nodes];
        let mut stack: Vec<(u32, u64)> = Vec::with_capacity((self.max_depth as usize).max(16) + 2);
        stack.push((0u32, 0u64));
        let mut max_total_flops = 0u64;

        while let Some((handle, path_flops)) = stack.pop() {
            if (handle & LEAF_TAG_BIT) != 0 {
                let lid = (handle & !LEAF_TAG_BIT) as usize;
                if let Some(leaf) = self.leaves.get(lid) {
                    let total = if leaf.includes_traversal_flops {
                        leaf.certified_max_flops
                    } else {
                        path_flops.saturating_add(leaf.certified_max_flops)
                    };
                    if total > max_total_flops {
                        max_total_flops = total;
                    }
                }
            } else {
                let u = handle as usize;
                if u >= n_nodes || visited[u] {
                    continue;
                }
                visited[u] = true;
                let node = &self.nodes[u];
                let step = if node.axis >= 0 { 1u64 } else { oblique_cost };
                let next_flops = path_flops.saturating_add(step);
                stack.push((node.right, next_flops));
                stack.push((node.left, next_flops));
            }
        }
        (all_certified, max_iters, max_total_flops)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_dummy_factor(k: usize) -> PreFactoredLdlt {
        let packed_len = (k * k.saturating_sub(1)) >> 1;
        PreFactoredLdlt {
            act: (0..k as u16).collect(),
            l_packed: vec![0.0; packed_len],
            d_inv: vec![1.0; k],
            min_d: 1.0,
            cond_ratio_lb: 1.0,
            inv_norm_ub: if k == 0 { 0.0 } else { 1.0 },
        }
    }

    fn make_sample_hybrid_tree(all_certified: bool) -> ShallowHybridTree {
        // p = 3 hybrid tree (max_depth = 3) with 5 leaves sharing 3 deduplicated LDL^T factors:
        //   node 0: axis 0 <= 0.0 -> node 1, else node 2
        //   node 1: oblique [1.0, 1.0, 0.0] . th <= 0.5 -> leaf 0, else leaf 1
        //   node 2: axis 2 <= -0.25 -> leaf 2, else node 3
        //   node 3: oblique [0.0, 2.0, -1.0] . th <= 1.0 -> leaf 3, else leaf 4
        let nodes = vec![
            SplitNode {
                axis: 0,
                plane_idx: 0,
                thresh: 0.0,
                left: 1,
                right: 2,
            },
            SplitNode {
                axis: -1,
                plane_idx: 0,
                thresh: 0.5,
                left: LEAF_TAG_BIT,
                right: LEAF_TAG_BIT | 1,
            },
            SplitNode {
                axis: 2,
                plane_idx: 0,
                thresh: -0.25,
                left: LEAF_TAG_BIT | 2,
                right: 3,
            },
            SplitNode {
                axis: -1,
                plane_idx: 1,
                thresh: 1.0,
                left: LEAF_TAG_BIT | 3,
                right: LEAF_TAG_BIT | 4,
            },
        ];
        let oblique_normals = vec![
            1.0, 1.0, 0.0, // plane 0
            0.0, 2.0, -1.0, // plane 1
        ];
        let factors = vec![
            make_dummy_factor(0), // factor 0 (shared by leaves 0, 2)
            make_dummy_factor(2), // factor 1 (shared by leaves 1, 4)
            make_dummy_factor(3), // factor 2 (leaf 3)
        ];
        let leaves = vec![
            CertifiedLeaf {
                factor_id: 0,
                certified: true,
                fast_accept_guaranteed: false,
                includes_traversal_flops: false,
                certified_max_k: 0,
                certified_max_iters: 1,
                certified_max_flops: 120,
            },
            CertifiedLeaf {
                factor_id: 1,
                certified: true,
                fast_accept_guaranteed: false,
                includes_traversal_flops: false,
                certified_max_k: 2,
                certified_max_iters: 3,
                certified_max_flops: 450,
            },
            CertifiedLeaf {
                factor_id: 0,
                certified: all_certified,
                fast_accept_guaranteed: false,
                includes_traversal_flops: false,
                certified_max_k: 1,
                certified_max_iters: 2,
                certified_max_flops: 200,
            },
            CertifiedLeaf {
                factor_id: 2,
                certified: true,
                fast_accept_guaranteed: false,
                includes_traversal_flops: false,
                certified_max_k: 3,
                certified_max_iters: 4,
                certified_max_flops: 600,
            },
            CertifiedLeaf {
                factor_id: 1,
                certified: true,
                fast_accept_guaranteed: false,
                includes_traversal_flops: false,
                certified_max_k: 4,
                certified_max_iters: 2,
                certified_max_flops: 310,
            },
        ];
        ShallowHybridTree {
            p: 3,
            nodes,
            oblique_normals,
            factors,
            leaves,
            max_depth: 3,
        }
    }

    #[test]
    fn test_hybrid_axis_and_oblique_tree_location() {
        let tree = make_sample_hybrid_tree(true);

        // Leaf 0: th[0] <= 0.0 and th[0] + th[1] <= 0.5 (including exact boundary ties).
        assert_eq!(tree.locate_leaf(&[-0.5, 0.2, 10.0]), 0);
        assert_eq!(tree.locate_leaf(&[0.0, 0.5, 0.0]), 0);
        assert_eq!(tree.leaf_factor(0).act.len(), 0);

        // Leaf 1: th[0] <= 0.0 and th[0] + th[1] > 0.5.
        assert_eq!(tree.locate_leaf(&[-0.1, 0.7, -5.0]), 1);
        assert_eq!(tree.leaf_factor(1).act, vec![0, 1]);

        // Leaf 2: th[0] > 0.0 and th[2] <= -0.25 (including exact boundary tie).
        assert_eq!(tree.locate_leaf(&[0.5, 100.0, -0.25]), 2);
        assert_eq!(tree.locate_leaf(&[0.1, -3.0, -1.0]), 2);
        assert_eq!(tree.leaf_factor(2).act.len(), 0);

        // Leaf 3: th[0] > 0.0, th[2] > -0.25, and 2*th[1] - th[2] <= 1.0.
        assert_eq!(tree.locate_leaf(&[0.2, 0.5, 0.0]), 3);
        assert_eq!(tree.locate_leaf(&[1.0, 0.0, 0.0]), 3);
        assert_eq!(tree.leaf_factor(3).act, vec![0, 1, 2]);

        // Leaf 4: th[0] > 0.0, th[2] > -0.25, and 2*th[1] - th[2] > 1.0.
        assert_eq!(tree.locate_leaf(&[0.2, 0.6, 0.0]), 4);
        assert_eq!(tree.locate_leaf(&[0.5, 1.0, 0.5]), 4);
        assert_eq!(tree.leaf_factor(4).act, vec![0, 1]);

        // Worst-case traversal path is root (1) -> node 2 (1) -> node 3 (2*3 + 1 = 7) => 9 FLOPs.
        assert_eq!(tree.tree_traversal_flops(), 9);
    }

    #[test]
    fn test_memory_bytes_and_global_certified_stats() {
        assert_eq!(std::mem::size_of::<CertifiedLeaf>(), 24);
        let tree_cert = make_sample_hybrid_tree(true);
        // Deduplicated factor pool stores only 3 PreFactoredLdlt entries (k = 0, 2, 3), not 5.
        let expected_bytes = std::mem::size_of::<ShallowHybridTree>()
            + 4 * std::mem::size_of::<SplitNode>()
            + 6 * std::mem::size_of::<f64>()
            + 5 * std::mem::size_of::<CertifiedLeaf>()
            + 3 * std::mem::size_of::<PreFactoredLdlt>()
            + (2 + 3) * std::mem::size_of::<u16>()
            + ((1 + 3) + (2 + 3)) * std::mem::size_of::<f64>();
        assert_eq!(tree_cert.memory_bytes(), expected_bytes);

        // Worst path+leaf FLOPs:
        //   leaf 0: (1 + 7) + 120 = 128
        //   leaf 1: (1 + 7) + 450 = 458
        //   leaf 2: (1 + 1) + 200 = 202
        //   leaf 3: (1 + 1 + 7) + 600 = 609  <-- max
        //   leaf 4: (1 + 1 + 7) + 310 = 319
        let (all_cert, max_iters, max_total_flops) = tree_cert.global_certified_stats();
        assert!(all_cert);
        assert_eq!(max_iters, 4);
        assert_eq!(max_total_flops, 609);

        // A single uncertified leaf must flip `all_certified` to false.
        let tree_partial = make_sample_hybrid_tree(false);
        let (all_cert_p, max_iters_p, max_flops_p) = tree_partial.global_certified_stats();
        assert!(!all_cert_p);
        assert_eq!(max_iters_p, 4);
        assert_eq!(max_flops_p, 609);

        // Degenerate single-leaf (depth 0) tree with zero internal nodes.
        let single_leaf_tree = ShallowHybridTree {
            p: 2,
            nodes: Vec::new(),
            oblique_normals: Vec::new(),
            factors: vec![make_dummy_factor(2)],
            leaves: vec![CertifiedLeaf {
                factor_id: 0,
                certified: true,
                fast_accept_guaranteed: false,
                includes_traversal_flops: false,
                certified_max_k: 2,
                certified_max_iters: 0,
                certified_max_flops: 88,
            }],
            max_depth: 0,
        };
        assert_eq!(single_leaf_tree.locate_leaf(&[0.25, -0.75]), 0);
        assert_eq!(single_leaf_tree.leaf_factor(0).act, vec![0, 1]);
        assert_eq!(single_leaf_tree.tree_traversal_flops(), 0);
        assert_eq!(single_leaf_tree.global_certified_stats(), (true, 0, 88));
    }

    #[test]
    fn test_global_certified_stats_no_double_counting_when_traversal_included() {
        let mut tree = make_sample_hybrid_tree(true);
        // Exact root-to-leaf path FLOPs for leaves 0..5: [8, 8, 2, 9, 9].
        let path_flops = [8u64, 8, 2, 9, 9];
        for (leaf, &pf) in tree.leaves.iter_mut().zip(&path_flops) {
            leaf.certified_max_flops += pf;
            leaf.includes_traversal_flops = true;
        }
        // Must return exact 609 (never 609 + 9 = 618!).
        assert_eq!(tree.global_certified_stats(), (true, 4, 609));

        // Mixed leaves (`includes_traversal_flops = true` on leaf 3, `false` on leaf 1):
        tree.leaves[1].certified_max_flops = 610; // without path_flops (8) => total 618
        tree.leaves[1].includes_traversal_flops = false;
        assert_eq!(tree.global_certified_stats(), (true, 4, 618));

        // Single-leaf tree with `includes_traversal_flops = true`.
        let single_leaf_tree = ShallowHybridTree {
            p: 2,
            nodes: Vec::new(),
            oblique_normals: Vec::new(),
            factors: vec![make_dummy_factor(1)],
            leaves: vec![CertifiedLeaf {
                factor_id: 0,
                certified: true,
                fast_accept_guaranteed: true,
                includes_traversal_flops: true,
                certified_max_k: 1,
                certified_max_iters: 0,
                certified_max_flops: 88,
            }],
            max_depth: 0,
        };
        assert_eq!(single_leaf_tree.global_certified_stats(), (true, 0, 88));
    }

    #[test]
    fn test_prefactored_solve_neg_ru_bit_exact_with_stack_ldlt() {
        use super::super::ldlt_daqp::{StackLdltState, CERT_MAX_K};

        let ru = [
            -1.35, 0.72, -0.18, 2.41, -3.11, 0.05, 1.88, -0.94, 4.2, -2.07,
        ];
        let act_sets: &[&[u16]] = &[&[], &[3], &[7, 1], &[9, 2, 5, 0], &[8, 4, 1, 6, 3, 0]];

        for &act in act_sets {
            let k = act.len();
            let packed_len = (k * k.saturating_sub(1)) >> 1;
            let mut l_packed = Vec::with_capacity(packed_len);
            for i in 0..k {
                for j in 0..i {
                    let v = (((i + 1) * 17 + (j + 1) * 31) as f64 * 0.13).sin() * 0.45;
                    l_packed.push(v);
                }
            }
            let d_inv: Vec<f64> = (0..k).map(|i| 0.5 + 0.37 * (i as f64)).collect();
            let pf = PreFactoredLdlt {
                act: act.to_vec(),
                l_packed,
                d_inv,
                min_d: 0.2,
                cond_ratio_lb: 0.1,
                inv_norm_ub: 5.0,
            };

            let mut st = StackLdltState::new();
            st.load_prefactored(&pf);

            let mut lam_pf = [0.0f64; CERT_MAX_K];
            let mut lam_st = [0.0f64; CERT_MAX_K];
            assert!(pf.solve_neg_ru(&ru, &mut lam_pf));
            assert!(st.solve_neg_ru(&ru, &mut lam_st));
            for i in 0..k {
                assert_eq!(
                    lam_pf[i].to_bits(),
                    lam_st[i].to_bits(),
                    "k={k} i={i}: PreFactoredLdlt::solve_neg_ru must be bit-identical to StackLdltState::solve_neg_ru"
                );
            }

            // Fail-closed on short slices or non-finite `ru`.
            if k > 0 {
                let mut short_out = vec![0.0f64; k - 1];
                assert!(!pf.solve_neg_ru(&ru, &mut short_out));
                assert!(!st.solve_neg_ru(&ru, &mut short_out));

                let mut ru_nan = ru;
                ru_nan[act[k - 1] as usize] = f64::NAN;
                assert!(!pf.solve_neg_ru(&ru_nan, &mut lam_pf));
                assert!(!st.solve_neg_ru(&ru_nan, &mut lam_st));
            }
        }
    }

    #[test]
    fn test_out_of_domain_query_zero_trust_defense() {
        use super::super::{CertifiedActiveSetTree, HybridTreeConfig};
        use crate::solver::{OnlineSolver, OnlineStatus};
        use empqp_core::types::MpqpRaw;

        // Strictly convex 2D mpQP with box [-1.0, 1.0]^2 AND polyhedral domain cut th0 + th1 <= 0.8.
        let raw = MpqpRaw {
            n: 2,
            m: 6,
            p: 2,
            k_th: 1,
            n_eq: 0,
            flags: 0,
            h: vec![2.4, 0.35, 0.35, 1.9],
            f: vec![0.05, -0.08],
            f_th: vec![-2.0, 0.25, -0.15, -1.8],
            a: vec![
                1.0, 0.0, // z0 <= 0.5
                -1.0, 0.0, // -z0 <= 0.5
                0.0, 1.0, // z1 <= 0.5
                0.0, -1.0, // -z1 <= 0.5
                1.0, 1.0, // z0 + z1 <= 0.75
                1.0, -1.0, // z0 - z1 <= 0.75
            ],
            b: vec![0.5, 0.5, 0.5, 0.5, 0.75, 0.75],
            b_th: vec![0.0; 12],
            thmin: vec![-1.0, -1.0],
            thmax: vec![1.0, 1.0],
            ath: vec![1.0, 1.0], // th0 + th1 <= 0.8
            bth: vec![0.8],
            eq: Vec::new(),
            meta_json: String::new(),
        };

        let cfg = HybridTreeConfig {
            target_max_iters: 4,
            max_depth: 10,
            max_leaves: 1_024,
            n_threads: 1,
            ..HybridTreeConfig::default()
        };
        let cert_tree = CertifiedActiveSetTree::build(&raw, cfg).expect("build tree");
        assert!(cert_tree.report().all_certified);
        assert!(cert_tree.in_root_domain(&[0.0, 0.0]));
        assert!(cert_tree.in_root_domain(&[0.4, 0.4]));
        assert!(!cert_tree.in_root_domain(&[0.5, 0.5]));
        assert!(!cert_tree.in_root_domain(&[5.0, -4.0]));
        assert!(!cert_tree.in_root_domain(&[f64::NAN, 0.0]));

        let online = OnlineSolver::from_raw(&raw).expect("OnlineSolver");
        let mut ws = cert_tree.make_workspace();
        let mut z = [0.0f64; 2];

        // Finite out-of-domain queries:
        //   - inside box but violating polyhedral cut `th0 + th1 <= 0.8`
        //   - moderately outside box `[-1, 1]^2`
        //   - extreme magnitude outside box (`1e4`, `1e7`, triggering `max_lam >= 1e4` / KKT / fallback)
        let ood_points = [
            [0.95, 0.95],
            [0.5, 0.5],
            [5.0, -4.0],
            [-10.0, 8.0],
            [1.0e4, -1.0e4],
            [1.0e7, 1.0e7],
        ];
        for th in ood_points {
            let (ok, stats) = cert_tree.eval_with_ws(&th, &mut z, &mut ws);
            assert!(ok, "OOD th={th:?} must still succeed cleanly: {stats:?}");
            assert!(
                stats.kkt_res.is_finite() && stats.kkt_res <= 1e-9,
                "OOD th={th:?} kkt_res={:e} > 1e-9",
                stats.kkt_res
            );
            let ref_sol = online.solve_at(&th);
            assert_eq!(ref_sol.status, OnlineStatus::Optimal);
            for i in 0..2 {
                assert!(
                    (z[i] - ref_sol.z[i]).abs() <= 1e-8,
                    "OOD th={th:?} z[{i}] mismatch: got={} ref={}",
                    z[i],
                    ref_sol.z[i]
                );
            }
        }

        // Non-finite out-of-domain inputs must fail closed safely.
        for bad_th in [
            [f64::NAN, 0.0],
            [f64::INFINITY, -0.2],
            [0.1, f64::NEG_INFINITY],
        ] {
            let (ok, stats) = cert_tree.eval_with_ws(&bad_th, &mut z, &mut ws);
            assert!(!ok);
            assert!(stats.used_fallback);
            assert_eq!(stats.kkt_res, f64::INFINITY);
            assert_eq!(z, [0.0, 0.0]);
        }
    }
}
