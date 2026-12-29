//! Offline incremental spatial Branch-and-Bound static WCET certifier for [`ExactSearchIndex`].
//!
//! # Mathematical Guarantee (Zero Runtime Overhead)
//! Produces a [`CertifiedStaticWcet`] certificate proving universal static upper bounds
//! ($\forall \theta \in \Theta_{\text{tol}}$) on:
//! - Tier-1 `SuperTree` hops & candidate scans,
//! - Tier-2 `KdopBvh` internal nodes tested, leaves visited, and per-region `k-DOP` candidates,
//! - Stage-2 `ExactColdHrepF64` survivors (via sound outward-rounded interval halfspace tests),
//! - `TondelOhdd` max depth & max leaf regions, and
//! - Total scalar floating-point operations across every executed stage.
//!
//! Soundness is enforced by:
//! 1. Starting from an outward-rounded root cell $C_0 \supseteq \{q_{\text{hat}}(\theta) : \theta \in \Theta_{\text{tol}}\}$;
//! 2. Pruning sub-cells $C$ ONLY when a polyhedral domain cut $a_i^T \theta \le b_i$ is provably
//!    violated across the entire outward-rounded physical box of $C$;
//! 3. Using monotonically outward-rounded interval arithmetic matching `KdopBvh`'s exact `I16` /
//!    `U8Cw` / `I16Global` / `U8Local` quantization rules and `ExactColdHrepF64`'s exact `tol_eff`
//!    margin so every split $C = C_L \cup C_R$ is strictly monotone and never drops any reachable
//!    node, leaf, or region across either `CpuTier::Scalar` or `CpuTier::Avx2Fma`.

#![forbid(unsafe_code)]

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

use empqp_core::cpu::CpuTier;
use empqp_core::linalg::RowEquilibratedKktSolver;

use crate::evaluator::{resolve_parallel_batch_plan, run_scoped_batch};
use crate::index::kdop_bvh::{
    decode_leaf_id, is_leaf_handle, leaf_count_direct, leaf_start_direct, BvhLeafFilter, BvhQuant,
    KdopBvh, BVH_FANOUT, EMPTY_CHILD, MAX_KDOP_K,
};
use crate::index::leaf_store::ExactColdHrepF64;
use crate::index::preprocess::{
    banach_certify_lu_ir_full, degen_cone_lp_max_iters, lu_cert_bounds, matrix_inf_norm,
    ActiveSetStorage, LU_IR_BANACH_FAST_MAX_ITERS, LU_IR_BANACH_FAST_RHO_MAX,
    LU_IR_BANACH_MAX_ITERS, LU_IR_BANACH_RHO_MAX, LU_IR_CERT_RHO_MAX,
};
use crate::index::simd_index;
use crate::index::{AffineDomainMeta, ExactSearchIndex, IndexMode, TIER1_HOT_BDY_CAP};

/// Strict scalar FP operation count per compensated MAC (`two_prod_scalar` = 17 flops
/// + `two_sum` = 6 flops + 2 error-accumulation flops = 25 scalar FP ops/MAC).
const EFT_MAC_FLOPS: u64 = 25;

/// Mathematically proven static WCET upper-bound certificate ($\forall \theta \in \Theta$)
/// paired with a real witness lower bound from the worst surviving B&B cell $C^*$.
#[derive(Clone, Debug, PartialEq)]
pub struct CertifiedStaticWcet {
    pub mode: IndexMode,
    pub max_splits_budget: usize,
    pub splits_done: usize,
    pub active_cells: usize,

    /// Proven upper bound on Tier-1 `SuperTree` hops (primary route + worst-case neighbor flips).
    pub cert_max_supernode_hops: usize,
    /// Proven upper bound on Tier-1 primary + neighbor hot/cold candidate evaluations.
    pub cert_max_t1_cands: usize,
    /// Proven $\max_{C_i} \#\{u \in \text{BVH} : B_u \cap C_i \neq \emptyset\}$ over complete cover of $\Theta$.
    pub cert_max_bvh_nodes: usize,
    /// Proven $\max_{C_i} \#\{\ell \in \text{leaves} : B_\ell \cap C_i \neq \emptyset\}$.
    pub cert_max_bvh_leaves: usize,
    /// Proven $\max_{C_i} \sum_{\ell \cap C_i \neq \emptyset} |\text{passing regs in } \ell|$.
    pub cert_max_bvh_cands: usize,
    /// Proven $\max_{C_i} \#\{r \in \text{bvh\_cands}(C_i) : R_r^{\text{exact}} \cap C_i \neq \emptyset\}$
    /// when `ExactColdHrepF64` is enabled (otherwise equals [`Self::cert_max_bvh_cands`]).
    pub cert_max_exact_hrep_survivors: usize,
    /// Proven max root-to-leaf path depth of `TondelOhdd` (`0` when OHDD is inactive).
    pub cert_max_ohdd_depth: usize,
    /// Proven max regions in a single `TondelOhdd` leaf (`0` when OHDD is inactive).
    pub cert_max_ohdd_leaf_regions: usize,
    /// Proven upper bound on total scalar FP operations across all executed stages.
    pub cert_max_total_flops: u64,

    /// Center of worst surviving cell $C^*$ in normalized `q_hat` coordinates.
    pub witness_q_hat: Vec<f64>,
    pub witness_bvh_nodes: usize,
    pub witness_bvh_leaves: usize,
    pub witness_bvh_cands: usize,
    pub witness_hrep_survivors: usize,
}

/// Exact full-traversal Tier-2 BVH + `ExactColdHrepF64` point trace (without early-exit hit).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct BvhPointTrace {
    pub bvh_nodes: usize,
    pub bvh_leaves: usize,
    pub bvh_cands: usize,
    pub exact_hrep_survivors: usize,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
struct CellEntry {
    total_flops: u64,
    bvh_nodes: usize,
    bvh_cands: usize,
    cell_id: u64,
    bvh_leaves: usize,
    exact_survivors: usize,
    exact_survivor_flops: u64,
}

impl Ord for CellEntry {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        (
            self.total_flops,
            self.bvh_nodes,
            self.bvh_cands,
            self.cell_id,
        )
            .cmp(&(
                other.total_flops,
                other.bvh_nodes,
                other.bvh_cands,
                other.cell_id,
            ))
    }
}

impl PartialOrd for CellEntry {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Copy, Clone, Debug)]
struct FlopsModel {
    fixed_base_flops: u64,
    flops_per_bvh_node: u64,
    flops_per_bvh_leaf: u64,
    flops_per_bvh_cand_screen: u64,
    flops_per_exact_survivor: u64,
}

/// Exact iterative DP computing `(max_internal_node_evals, has_dag_sharing)` in
/// [`crate::index::tondel_ohdd::TondelOhdd::visit_leaves`] when `eps_frag > 0` and DAG sharing
/// (any reachable internal node or reachable leaf ID with in-degree `> 1`) can cause multiple
/// paths to visit shared internal nodes / duplicate leaves before incrementing `leaves_visited`.
fn ohdd_max_dag_node_evals(ohdd: &crate::index::tondel_ohdd::TondelOhdd) -> (u64, bool) {
    use crate::index::tondel_ohdd::{OHDD_IDX_MASK, OHDD_LEAF_BIT};
    if ohdd.root == u32::MAX || (ohdd.root & OHDD_LEAF_BIT) != 0 {
        return (0, false);
    }
    let n = ohdd.nodes.len();
    let root = ohdd.root as usize;
    if n == 0 || root >= n {
        return (0, false);
    }
    let mut dp = vec![0u64; n];
    let mut state = vec![0u8; n]; // 0 = unvisited, 1 = children queued, 2 = finalized
    let mut node_indeg = vec![0u32; n];
    let mut leaf_indeg = vec![0u32; ohdd.leaves.len()];
    let mut has_dag_sharing = false;
    node_indeg[root] = 1;
    let mut stk = Vec::with_capacity(ohdd.stats.max_depth.saturating_add(16));
    stk.push(root);
    while let Some(u) = stk.pop() {
        if u >= n || state[u] == 2 {
            continue;
        }
        let nd = ohdd.nodes[u];
        if state[u] == 0 {
            state[u] = 1;
            stk.push(u);
            for child in [nd.left, nd.right] {
                if (child & OHDD_LEAF_BIT) == 0 {
                    let c = child as usize;
                    if c < n {
                        node_indeg[c] = node_indeg[c].saturating_add(1);
                        if node_indeg[c] > 1 {
                            has_dag_sharing = true;
                        }
                        if state[c] == 0 {
                            stk.push(c);
                        }
                    }
                } else {
                    let lid = (child & OHDD_IDX_MASK) as usize;
                    if lid < leaf_indeg.len() {
                        leaf_indeg[lid] = leaf_indeg[lid].saturating_add(1);
                        if leaf_indeg[lid] > 1 {
                            has_dag_sharing = true;
                        }
                    } else {
                        has_dag_sharing = true;
                    }
                }
            }
        } else {
            let l_ev = if (nd.left & OHDD_LEAF_BIT) == 0 && (nd.left as usize) < n {
                dp[nd.left as usize]
            } else {
                0
            };
            let r_ev = if (nd.right & OHDD_LEAF_BIT) == 0 && (nd.right as usize) < n {
                dp[nd.right as usize]
            } else {
                0
            };
            dp[u] = 1u64.saturating_add(l_ev).saturating_add(r_ev);
            state[u] = 2;
        }
    }
    (dp[root], has_dag_sharing)
}

/// Temporary offline per-region active-set verifier FLOP certifier (zero persistent RAM).
///
/// For each unique `(ordered_active_set, lu_banach_cert_bit)` pair, verifies:
/// 1. (Tier-0) On BOTH `CpuTier::Scalar` and `CpuTier::active()`, whether the unscaled saddle
///    KKT matrix `K(W_r)` satisfies the dimensionless Higham M-matrix contraction condition
///    `rho_ir <= 1e-4` AND the domain-wide non-overflow bound over `\Theta_tol`.
/// 2. (Tier-0+) When M-matrix fails AND `active_sets.is_lu_banach_certified(r)` is `true`, whether
///    BOTH `CpuTier::Scalar` and `CpuTier::active()` pass offline Banach LU+EFT-IR certification
///    (`rho_ir <= 0.1` via `banach_certify_lu_ir_full`) AND all 6 tight Banach non-overflow bounds
///    (`<= 1e150`). When proven, online 18-step EFT-IR with EFT-RHS re-solve closes finitely and
///    `RowEquilibratedKktSolver` is provably unreachable (`rescue_flops = 0`).
/// 3. (Tier-1) When unscaled LU+EFT-IR is uncertified and `ka <= n`, whether
///    `RowEquilibratedKktSolver::factor` + `solve_with_eft_ir(..., 4)` is universally certified
///    over `\Theta_tol` via `certify_qr_eft_ir_universal(r_max, 1e10)` to close strictly inside
///    Ruiz(16) + Pivoted QR + 4-step EFT-IR with `eq_full_rank_solved == true`, eliminating both
///    50-sweep Jacobi SVD (`452 d^3`) and `verify_primal_degenerate_active_set` cone LP.
///
/// Executes deterministically across chunks via [`run_scoped_batch`] for bit-exact parity with
/// single-threaded certification.
fn certify_active_sets_offline(index: &ExactSearchIndex) -> Vec<u64> {
    certify_active_sets_offline_with_threads(index, 0)
}

fn certify_active_sets_offline_with_threads(index: &ExactSearchIndex, threads: usize) -> Vec<u64> {
    let dom = index.domain();
    let nr = dom.n_regions;
    let p_u = dom.p;
    let n_u = dom.n;
    let p = p_u as u64;
    let n = n_u as u64;
    let flops_per_facet = p.saturating_mul(2).saturating_add(1);
    let law_eval = n.saturating_mul(p).saturating_mul(2).saturating_add(n);

    if nr == 0 {
        return Vec::new();
    }

    let Some(qp) = index.qp_core() else {
        if let Some(eh) = index.exact_hrep() {
            let mut out = Vec::with_capacity(nr);
            for r in 0..nr {
                let nf = eh.hs_offsets[r + 1].saturating_sub(eh.hs_offsets[r]);
                out.push(nf.saturating_mul(flops_per_facet).saturating_add(law_eval));
            }
            return out;
        }
        return vec![law_eval; nr];
    };

    let m_u = qp.m;
    let n_eq_u = qp.n_eq;
    let m = m_u as u64;
    let n_eq = n_eq_u as u64;

    // Outward-rounded domain-wide RHS magnitude upper bound `R_max` over `Theta_tol`.
    let th_abs_max: Vec<f64> = (0..p_u)
        .map(|j| dom.dom_lo_pad[j].abs().max(dom.dom_hi_pad[j].abs()))
        .collect();
    let round_up = 1.0 + ((2 * p_u + 8) as f64) * f64::EPSILON;
    let uf_rhs = ((p_u + 1) as f64) * f64::MIN_POSITIVE;
    let mut r_max = 0.0f64;
    for i in 0..n_u {
        let mut acc = qp.raw.f[i].abs();
        let ft = &qp.raw.f_th[i * p_u..(i + 1) * p_u];
        for j in 0..p_u {
            acc += ft[j].abs() * th_abs_max[j];
        }
        let ub = acc * round_up + uf_rhs;
        r_max = if ub.is_finite() && r_max.is_finite() {
            r_max.max(ub)
        } else {
            f64::INFINITY
        };
    }
    for i in 0..m_u {
        let mut acc = qp.raw.b[i].abs();
        let bt = &qp.raw.b_th[i * p_u..(i + 1) * p_u];
        for j in 0..p_u {
            acc += bt[j].abs() * th_abs_max[j];
        }
        let ub = acc * round_up + uf_rhs;
        r_max = if ub.is_finite() && r_max.is_finite() {
            r_max.max(ub)
        } else {
            f64::INFINITY
        };
    }

    let active_tier = CpuTier::active();
    let active_sets = index.active_sets();
    let max_act_cap = active_sets.max_k.max(1);

    let n2 = n.saturating_mul(n);
    let n3 = n2.saturating_mul(n);
    let vertex_flops_val = (n3.saturating_mul(2) / 3)
        .saturating_add(1)
        .saturating_add(n2.saturating_mul(5 * EFT_MAC_FLOPS + 48))
        .saturating_add(m.saturating_mul(n).saturating_mul(5))
        .saturating_add(m.saturating_mul(4))
        .saturating_add(n.saturating_mul(32))
        .saturating_add(96);

    // Exact original-coordinate 106-bit EFT KKT check (`verify_kkt_orig`):
    // m + n RHS EFT dots (len p), h_inf (n^2), m primal EFT dots (len n),
    // and n stationarity EFT dots (H*z len n + A^T*lam len m).
    let verify_kkt_orig_flops = m
        .saturating_add(n)
        .saturating_mul(p.saturating_mul(EFT_MAC_FLOPS).saturating_add(4))
        .saturating_add(m.saturating_mul(n.saturating_mul(EFT_MAC_FLOPS).saturating_add(8)))
        .saturating_add(
            n.saturating_mul(
                n.saturating_add(m)
                    .saturating_mul(EFT_MAC_FLOPS)
                    .saturating_add(n)
                    .saturating_add(4),
            ),
        )
        .saturating_add(16);

    // Worst-case `RowEquilibratedKktSolver` including 50-sweep Jacobi SVD fallback (`452 d^3`).
    let eq_kkt_solver_flops = |dim: u64| -> u64 {
        let dim2 = dim.saturating_mul(dim);
        let dim3 = dim2.saturating_mul(dim);
        dim3.saturating_mul(452)
            .saturating_add(dim2.saturating_mul(12 * EFT_MAC_FLOPS + 160))
            .saturating_add(dim.saturating_mul(192))
    };

    // Tier-1 certified `RowEquilibratedKktSolver` (strict upper bound on Ruiz(16) + Pivoted QR
    // + 5x `solve_single_step` + 5x 106-bit EFT residual/scaled-residual + `certified_full_rank_cond_ub`
    // including Path B upper-triangular inverse AND Path C 106-bit EFT Banach inverse
    // (`d` x `solve_single_step` = 3 d^3 + 5 d^2, `d^2` x 106-bit `eft_dot` = 25 d^3 + 15 d^2;
    // including 4-ULP window double-pass Path B + Path C upper bound `30.67 d^3 < 31 d^3`),
    // zero Jacobi SVD).
    let eq_qr_eft_ir_cert_flops = |dim: u64| -> u64 {
        let dim2 = dim.saturating_mul(dim);
        let dim3 = dim2.saturating_mul(dim);
        dim3.saturating_mul(31)
            .saturating_add(dim2.saturating_mul(5 * EFT_MAC_FLOPS + 140))
            .saturating_add(dim.saturating_mul(360))
            .saturating_add(160)
    };

    let certify_region = |r: usize,
                          act_buf: &mut [u32],
                          all_w: &mut [usize; 48],
                          kmat: &mut [f64],
                          lu: &mut [f64],
                          piv: &mut [usize; 48]|
     -> u64 {
        let k_u = active_sets.decode(r, act_buf);
        let ka_u = n_eq_u.saturating_add(k_u);
        let d_u = n_u.saturating_add(ka_u);
        let (k, ka, d) = (k_u as u64, ka_u as u64, d_u as u64);
        let banach_tier = active_sets.lu_banach_tier(r);
        let has_bit = banach_tier > 0;
        let banach_rho_limit = if banach_tier == 1 {
            LU_IR_BANACH_FAST_RHO_MAX
        } else {
            LU_IR_BANACH_RHO_MAX
        };

        let mut lu_mmat_certified = false;
        let mut lu_banach_tier0_plus = false;
        let mut tier1_qr_certified = false;

        if d_u <= 48 && m_u <= 256 && n_u <= 64 && r_max.is_finite() && r_max <= 1e140 {
            for e in 0..n_eq_u {
                all_w[e] = qp.raw.eq[e] as usize;
            }
            for i in 0..k_u {
                all_w[n_eq_u + i] = act_buf[i] as usize;
            }
            qp.fill_saddle_kkt(&all_w[..ka_u], &mut kmat[..d_u * d_u]);
            let kmat_inf_norm = matrix_inf_norm(&kmat[..d_u * d_u], d_u);
            let mut eval_lu_tier = |tier: CpuTier| -> (bool, bool) {
                lu[..d_u * d_u].copy_from_slice(&kmat[..d_u * d_u]);
                for (i, slot) in piv[..d_u].iter_mut().enumerate() {
                    *slot = i;
                }
                if !simd_index::pivoted_lu_factor_f64(
                    &mut lu[..d_u * d_u],
                    &mut piv[..d_u],
                    d_u,
                    1e-15,
                    tier,
                ) {
                    return (false, false);
                }
                let b = lu_cert_bounds(&lu[..d_u * d_u], d_u);
                let mmat_ok = if b.rho_ir.is_finite()
                    && b.rho_ir <= LU_IR_CERT_RHO_MAX
                    && b.inv_inf_ub.is_finite()
                    && kmat_inf_norm.is_finite()
                {
                    let ovf_main = b.inv_inf_ub * r_max * (kmat_inf_norm + 1.0);
                    let ovf_l = b.l_inf * b.v_max * r_max;
                    let ovf_u = b.u_inf * b.inv_inf_ub * r_max;
                    ovf_main.is_finite()
                        && ovf_main <= 1e150
                        && ovf_l.is_finite()
                        && ovf_l <= 1e150
                        && ovf_u.is_finite()
                        && ovf_u <= 1e150
                } else {
                    false
                };
                if mmat_ok || !has_bit {
                    return (mmat_ok, false);
                }
                let banach_ok = kmat_inf_norm.is_finite()
                    && banach_certify_lu_ir_full(
                        &kmat[..d_u * d_u],
                        &lu[..d_u * d_u],
                        &piv[..d_u],
                        d_u,
                        banach_rho_limit,
                    )
                    .is_some_and(|c| {
                        if !(c.rho_ir.is_finite() && c.rho_ir <= banach_rho_limit) {
                            return false;
                        }
                        let ovf_1 = c.inv_inf_ub * r_max * (kmat_inf_norm + 1.0);
                        let ovf_2 = c.l_inf_ub * c.l_inv_ub * r_max;
                        let ovf_3 = c.u_inf_ub * c.inv_inf_ub * r_max;
                        let ovf_4 = c.l_inv_ub * r_max;
                        let ovf_5 = c.u_inv_ub * c.l_inv_ub * r_max;
                        let ovf_6 = (kmat_inf_norm * c.inv_inf_ub * r_max + r_max)
                            * c.l_inv_ub
                            * c.u_inv_ub;
                        ovf_1.is_finite()
                            && ovf_1 <= 1e150
                            && ovf_2.is_finite()
                            && ovf_2 <= 1e150
                            && ovf_3.is_finite()
                            && ovf_3 <= 1e150
                            && ovf_4.is_finite()
                            && ovf_4 <= 1e150
                            && ovf_5.is_finite()
                            && ovf_5 <= 1e150
                            && ovf_6.is_finite()
                            && ovf_6 <= 1e150
                    });
                (false, banach_ok)
            };

            let (s_mmat, s_banach) = eval_lu_tier(CpuTier::Scalar);
            if s_mmat || s_banach {
                let (a_mmat, a_banach) = if active_tier == CpuTier::Scalar {
                    (s_mmat, s_banach)
                } else {
                    eval_lu_tier(active_tier)
                };
                lu_mmat_certified = s_mmat && a_mmat;
                lu_banach_tier0_plus =
                    !lu_mmat_certified && has_bit && (s_mmat || s_banach) && (a_mmat || a_banach);
            }

            // Tier-1 static proof: matches `fast_saddle_verify_general_cached` (`ka <= n` + all 4
            // `RowEquilibratedKktSolver` gates) and `linalg.rs` delayed-SVD guard.
            let lu_skip_rescue = lu_mmat_certified || lu_banach_tier0_plus;
            if !lu_skip_rescue && ka_u <= n_u {
                tier1_qr_certified = RowEquilibratedKktSolver::factor(&kmat[..d_u * d_u], d_u)
                    .ok()
                    .is_some_and(|eq_kkt| {
                        eq_kkt.certify_qr_eft_ir_universal(r_max, 1e10).is_some()
                    });
            }
        }
        let lu_skip_rescue = lu_mmat_certified || lu_banach_tier0_plus;

        // (a) Schur prefilter + LDLT + primal screen + primal/eq recovery.
        //     Matches `verify_active_set_candidate_core` (`preprocess::verify`): when
        //     `!qp.well_conditioned_ru && k > 0`, online execution jumps directly to
        //     `fast_saddle_verify_cached`, skipping both `schur_flops` and the 1st Schur KKT check.
        let skip_schur = !qp.well_conditioned_ru && k_u > 0;
        let schur_flops = if skip_schur {
            0
        } else if k == 0 {
            m.saturating_add(8).saturating_mul(8).saturating_add(
                n.saturating_add(n_eq)
                    .saturating_mul(p.saturating_add(1))
                    .saturating_mul(2),
            )
        } else {
            let k2 = k.saturating_mul(k);
            let k3 = k2.saturating_mul(k);
            (k3.saturating_mul(2) / 3)
                .saturating_add(1)
                .saturating_add(k2.saturating_mul(10))
                .saturating_add(
                    m.saturating_add(8)
                        .saturating_mul(k.saturating_mul(10).saturating_add(20)),
                )
                .saturating_add(
                    n.saturating_add(n_eq)
                        .saturating_mul(p.saturating_add(k).saturating_add(1))
                        .saturating_mul(2),
                )
        };

        // (b) Vertex n x n LU + 2-step primal/dual EFT-IR ONLY when `n_eq + k == n && n <= 24`.
        let is_vertex = ka_u == n_u && n_u <= 24;
        let vertex_flops = if is_vertex { vertex_flops_val } else { 0 };

        // (c) `fast_saddle_verify_general_cached`: unscaled `2/3 d^3` LU + Higham M-matrix norm
        //     + initial solve + residual check + EFT-IR (`3` iters standard, `4` iters for fast
        //     Banach Tier-0+ `rho_ir <= 1e-5`, or `18` iters for slow Banach Tier-0+ `<= 0.1`).
        let may_run_banach_ir =
            has_bit && !lu_mmat_certified && d_u <= 48 && m_u <= 256 && n_u <= 64;
        let banach_iters: u64 = if banach_tier == 1 {
            LU_IR_BANACH_FAST_MAX_ITERS as u64
        } else {
            LU_IR_BANACH_MAX_ITERS as u64
        };
        let ir_iters: u64 = if may_run_banach_ir { banach_iters } else { 3 };
        let lin_d_coeff: u64 = if may_run_banach_ir {
            32 + banach_iters * 8
        } else {
            32
        };
        let quad_extra_d2: u64 = if may_run_banach_ir { 16 } else { 14 };
        let d2 = d.saturating_mul(d);
        let d3 = d2.saturating_mul(d);
        let general_flops = (d3.saturating_mul(2) / 3)
            .saturating_add(1)
            .saturating_add(
                d2.saturating_mul(
                    ir_iters
                        .saturating_mul(EFT_MAC_FLOPS + 2)
                        .saturating_add(quad_extra_d2),
                ),
            )
            .saturating_add(d.saturating_mul(lin_d_coeff));

        // (d) Rescue path:
        //     - Tier-0 (`lu_mmat_certified`) / Tier-0+ (`lu_banach_tier0_plus`): 0
        //       (`RowEquilibratedKktSolver` unreachable).
        //     - Tier-1 (`tier1_qr_certified`): `eq_qr_eft_ir_cert_flops(d)` (Ruiz(16) + Pivoted QR
        //       + 4-step EFT-IR + `certified_full_rank_cond_ub`; both 50-sweep Jacobi SVD and
        //       `verify_primal_degenerate_active_set` cone LP are provably unreachable).
        //     - Uncertified: worst-case 50-sweep Jacobi SVD + `verify_primal_degenerate_active_set`
        //       (2-pass MGS, basis LU+IR + secondary `RowEquilibratedKktSolver`, bounded cone
        //       membership `DualSimplexLp`, and up to 2 `verify_kkt_orig` checks).
        let rescue_flops = if lu_skip_rescue {
            0
        } else if tier1_qr_certified {
            eq_qr_eft_ir_cert_flops(d)
        } else {
            let primary_eq_kkt = eq_kkt_solver_flops(d);
            let degen_flops = if k > 0 && n > 0 {
                // 2-pass MGS basis extraction over n_eq equalities + greedy up to n rows over k inequalities.
                let mgs_flops = n_eq
                    .saturating_mul(n_eq)
                    .saturating_mul(n)
                    .saturating_mul(4)
                    .saturating_add(k.saturating_add(1).saturating_mul(n3).saturating_mul(4))
                    .saturating_add(ka.saturating_mul(n2).saturating_mul(4));
                // Basis saddle solve (`d_b = n + min(ka, n)`): pivoted LU+IR + secondary RowEquilibratedKktSolver.
                let d_b = n.saturating_add(ka.min(n));
                let d_b2 = d_b.saturating_mul(d_b);
                let d_b3 = d_b2.saturating_mul(d_b);
                let basis_lu_ir = (d_b3.saturating_mul(2) / 3)
                    .saturating_add(1)
                    .saturating_add(d_b2.saturating_mul(3 * EFT_MAC_FLOPS + 20))
                    .saturating_add(d_b.saturating_mul(32));
                let basis_eq_kkt = eq_kkt_solver_flops(d_b);
                // Gradient `g = -(H z + c_eft)` and basis RHS EFT evals.
                let grad_rhs_flops = n
                    .saturating_add(ka)
                    .saturating_mul(p.saturating_mul(EFT_MAC_FLOPS).saturating_add(4))
                    .saturating_add(n2.saturating_mul(EFT_MAC_FLOPS))
                    .saturating_add(n.saturating_mul(4));
                // Bounded cone-membership DualSimplexLp (`nv = ka + 1`, `n_rows = 2*n + k + 1`):
                // covers up to 7 `run_simplex` passes (`lp_max_guard`), 4 `dual_feas_cleanup`
                // passes (`max_cleanup = (32*nv).max(128)`), 2 `drive_out_artificials` passes,
                // 76 extra basis refactorizations, OR Phase-I + `check_primal_feasible_box`
                // auxiliary LP (`rows = lp_rows + 2*nv + 1`, `vars = nv + 1`), taking `max`.
                let nv_u = ka_u.saturating_add(1);
                let nv = nv_u as u64;
                let lp_rows = n.saturating_mul(2).saturating_add(k).saturating_add(1);
                let lp_max_iters = degen_cone_lp_max_iters(nv_u) as u64;
                let dual_simplex_core_flops =
                    |rows: u64, vars: u64, max_iters: u64| -> (u64, u64) {
                        let v2 = vars.saturating_mul(vars);
                        let v3 = v2.saturating_mul(vars);
                        let lp_guard = max_iters.saturating_mul(2).max(256);
                        let max_cleanup = vars.saturating_mul(32).max(128);
                        let refact_f = v3
                            .saturating_mul(2)
                            .saturating_add(v2.saturating_mul(6 * EFT_MAC_FLOPS + 32))
                            .saturating_add(vars.saturating_mul(32));
                        let drive_art_f = rows
                            .saturating_mul(v3)
                            .saturating_mul(2)
                            .saturating_add(
                                vars.saturating_mul(2)
                                    .saturating_add(1)
                                    .saturating_mul(refact_f),
                            )
                            .saturating_add(v3.saturating_mul(8));
                        let step_f = rows
                            .saturating_mul(vars)
                            .saturating_mul(3)
                            .saturating_mul(EFT_MAC_FLOPS + 6)
                            .saturating_add(refact_f.saturating_mul(2))
                            .saturating_add(v2.saturating_mul(12))
                            .saturating_add(vars.saturating_mul(32));
                        let cleanup_f = rows
                            .saturating_mul(vars)
                            .saturating_mul(6)
                            .saturating_add(refact_f.saturating_mul(2))
                            .saturating_add(v2.saturating_mul(12))
                            .saturating_add(vars.saturating_mul(32));
                        let pass1_f = lp_guard
                            .saturating_mul(step_f)
                            .saturating_add(refact_f.saturating_mul(4));
                        let full_f = lp_guard
                            .saturating_mul(7)
                            .saturating_mul(step_f)
                            .saturating_add(max_cleanup.saturating_mul(4).saturating_mul(cleanup_f))
                            .saturating_add(drive_art_f.saturating_mul(2))
                            .saturating_add(refact_f.saturating_mul(76));
                        (pass1_f, full_f)
                    };
                let (main_pass1, main_full) = dual_simplex_core_flops(lp_rows, nv, lp_max_iters);
                let aux_rows = lp_rows
                    .saturating_add(nv.saturating_mul(2))
                    .saturating_add(1);
                let aux_nv = nv.saturating_add(1);
                let (_, aux_full) = dual_simplex_core_flops(aux_rows, aux_nv, lp_max_iters);
                let cone_lp_flops = main_full.max(main_pass1.saturating_add(aux_full));
                let prim_screen_flops =
                    m.saturating_mul(n.saturating_add(p).saturating_mul(4).saturating_add(8));
                mgs_flops
                    .saturating_add(basis_lu_ir)
                    .saturating_add(basis_eq_kkt)
                    .saturating_add(prim_screen_flops)
                    .saturating_add(grad_rhs_flops)
                    .saturating_add(cone_lp_flops)
                    .saturating_add(verify_kkt_orig_flops.saturating_mul(2))
            } else {
                0
            };
            primary_eq_kkt.saturating_add(degen_flops)
        };

        // (e) Exact KKT checks: (1 Schur unless `skip_schur`) + (2 vertex?) + 2 general
        //     + (1 rescue unless `lu_skip_rescue` — still executed on Tier-1 QR rescue!).
        //     Within cached dimensions (`d <= 48 && ka <= 64 && m <= 256 && n <= 64`), all calls
        //     route through sparse `verify_kkt_fast_then_eft` (including `n_eq > 0`). Outside
        //     cached dimensions, fallback calls `verify_kkt_orig`.
        let schur_kkt_checks: u64 = if skip_schur { 0 } else { 1 };
        let rescue_kkt_checks: u64 = if lu_skip_rescue { 0 } else { 1 };
        let kkt_checks: u64 =
            schur_kkt_checks + if is_vertex { 2 } else { 0 } + 2 + rescue_kkt_checks;
        let kkt_check_flops = m
            .saturating_add(ka)
            .saturating_mul(n.saturating_mul(EFT_MAC_FLOPS + 4).saturating_add(20))
            .saturating_add(
                n.saturating_mul(d.saturating_mul(EFT_MAC_FLOPS + 4).saturating_add(24)),
            );
        let per_kkt_check_flops = if d_u <= 48 && ka_u <= 64 && m_u <= 256 && n_u <= 64 {
            kkt_check_flops
        } else {
            kkt_check_flops.max(verify_kkt_orig_flops)
        };

        schur_flops
            .saturating_add(vertex_flops)
            .saturating_add(general_flops)
            .saturating_add(rescue_flops)
            .saturating_add(per_kkt_check_flops.saturating_mul(kkt_checks))
    };

    // Exact row-order deduplication keyed by `(ordered_active_set, lu_banach_tier)` so
    // million-CR partitions only factor & certify each unique active set ONCE while retaining
    // 100% bit-exact parity across thread counts.
    let mut reg_to_uid = vec![0u32; nr];
    let mut unique_rep_reg: Vec<u32> = Vec::new();
    match &active_sets.storage {
        ActiveSetStorage::Mask64(v) => {
            let mut map: HashMap<(u64, u8), u32> = HashMap::with_capacity(nr.min(4096));
            for r in 0..nr {
                let key = (v[r], active_sets.lu_banach_tier(r));
                let uid = *map.entry(key).or_insert_with(|| {
                    let id = unique_rep_reg.len() as u32;
                    unique_rep_reg.push(r as u32);
                    id
                });
                reg_to_uid[r] = uid;
            }
        }
        ActiveSetStorage::Mask128(v) => {
            let mut map: HashMap<([u64; 2], u8), u32> = HashMap::with_capacity(nr.min(4096));
            for r in 0..nr {
                let key = (v[r], active_sets.lu_banach_tier(r));
                let uid = *map.entry(key).or_insert_with(|| {
                    let id = unique_rep_reg.len() as u32;
                    unique_rep_reg.push(r as u32);
                    id
                });
                reg_to_uid[r] = uid;
            }
        }
        ActiveSetStorage::PackedU8 { offsets, indices } => {
            let mut map: HashMap<(&[u8], u8), u32> = HashMap::with_capacity(nr.min(4096));
            for r in 0..nr {
                let s = offsets[r] as usize;
                let e = offsets[r + 1] as usize;
                let key = (&indices[s..e], active_sets.lu_banach_tier(r));
                let uid = *map.entry(key).or_insert_with(|| {
                    let id = unique_rep_reg.len() as u32;
                    unique_rep_reg.push(r as u32);
                    id
                });
                reg_to_uid[r] = uid;
            }
        }
        ActiveSetStorage::PackedU32 { offsets, indices } => {
            let mut map: HashMap<(&[u32], u8), u32> = HashMap::with_capacity(nr.min(4096));
            for r in 0..nr {
                let s = offsets[r] as usize;
                let e = offsets[r + 1] as usize;
                let key = (&indices[s..e], active_sets.lu_banach_tier(r));
                let uid = *map.entry(key).or_insert_with(|| {
                    let id = unique_rep_reg.len() as u32;
                    unique_rep_reg.push(r as u32);
                    id
                });
                reg_to_uid[r] = uid;
            }
        }
    }

    let n_unique = unique_rep_reg.len();
    let mut unique_flops = vec![0u64; n_unique];
    let (n_threads, chunk_u) = resolve_parallel_batch_plan(n_unique, threads);
    if n_threads <= 1 || n_unique < 32 {
        let mut act_buf = vec![0u32; max_act_cap];
        let mut all_w = [0usize; 48];
        let mut kmat = vec![0.0f64; 48 * 48];
        let mut lu = vec![0.0f64; 48 * 48];
        let mut piv = [0usize; 48];
        for (uid, slot) in unique_flops.iter_mut().enumerate() {
            let rep_r = unique_rep_reg[uid] as usize;
            *slot = certify_region(
                rep_r,
                &mut act_buf,
                &mut all_w,
                &mut kmat,
                &mut lu,
                &mut piv,
            );
        }
    } else {
        let mut tasks = Vec::with_capacity(n_threads);
        let mut rem = unique_flops.as_mut_slice();
        let mut u0 = 0usize;
        while u0 < n_unique {
            let take = chunk_u.min(n_unique - u0);
            let (hd, tl) = rem.split_at_mut(take);
            tasks.push((u0, hd));
            rem = tl;
            u0 += take;
        }
        run_scoped_batch(tasks, |(base, dst)| {
            let mut act_buf = vec![0u32; max_act_cap];
            let mut all_w = [0usize; 48];
            let mut kmat = vec![0.0f64; 48 * 48];
            let mut lu = vec![0.0f64; 48 * 48];
            let mut piv = [0usize; 48];
            for (local, slot) in dst.iter_mut().enumerate() {
                let rep_r = unique_rep_reg[base + local] as usize;
                *slot = certify_region(
                    rep_r,
                    &mut act_buf,
                    &mut all_w,
                    &mut kmat,
                    &mut lu,
                    &mut piv,
                );
            }
        });
    }

    let mut reg_verify_flops = vec![0u64; nr];
    for (r, &uid) in reg_to_uid.iter().enumerate() {
        reg_verify_flops[r] = unique_flops[uid as usize];
    }
    reg_verify_flops
}

impl FlopsModel {
    #[cfg(test)]
    fn from_index(
        index: &ExactSearchIndex,
        cert_max_supernode_hops: usize,
        cert_max_t1_cands: usize,
    ) -> Self {
        let reg_verify_flops = certify_active_sets_offline(index);
        Self::from_index_with_reg_flops(
            index,
            cert_max_supernode_hops,
            cert_max_t1_cands,
            &reg_verify_flops,
        )
    }

    fn from_index_with_reg_flops(
        index: &ExactSearchIndex,
        cert_max_supernode_hops: usize,
        _cert_max_t1_cands: usize,
        reg_verify_flops: &[u64],
    ) -> Self {
        let dom = index.domain();
        let p = dom.p as u64;
        let n = dom.n as u64;
        let m = dom.m as u64;
        let k_th = dom.bth_vals.len() as u64;
        let has_bvh = index.kdop_bvh().is_some_and(|b| b.root != EMPTY_CHILD);

        // 1. Domain validation & affine normalization (`is_in_domain` + `to_q_hat`).
        let flops_dom = p
            .saturating_mul(6)
            .saturating_add(k_th.saturating_mul(p.saturating_mul(2).saturating_add(3)));

        // 2. Maximum facet counts per screening stage.
        let max_hot_facets = compute_max_hot_facets(index) as u64;
        let max_cold_i8_facets = compute_max_cold_i8_facets(index) as u64;
        let max_exact_f64_facets = compute_max_exact_f64_facets(&index.exact_cold_f64) as u64;
        let max_stage1_facets = max_hot_facets.max(max_cold_i8_facets);
        let flops_per_facet = p.saturating_mul(2).saturating_add(1);
        // Borderline HotAtlas 3-state screening may execute both f32 and f64 dot passes.
        let flops_per_stage1_facet = p.saturating_mul(4).saturating_add(4);
        let hot_screen_flops = max_hot_facets.saturating_mul(flops_per_stage1_facet);
        let cold_screen_flops = max_cold_i8_facets.saturating_mul(flops_per_stage1_facet);
        let exact_f64_screen_flops = max_exact_f64_facets.saturating_mul(flops_per_facet);

        // 3. One-time QP cache setup (Tier-1 -> Tier-2 fallthrough can execute up to TWICE).
        let one_time_mult: u64 =
            if has_bvh && (index.super_tree().is_some() || index.tondel_ohdd().is_some()) {
                2
            } else {
                1
            };
        let one_time_qp_flops = if index.qp_core().is_some() {
            let ru_flops = m.saturating_mul(p.saturating_mul(4).saturating_add(6));
            let cache_flops = m
                .saturating_add(n)
                .saturating_mul(p.saturating_mul(4 + EFT_MAC_FLOPS).saturating_add(24));
            ru_flops
                .saturating_add(cache_flops)
                .saturating_mul(one_time_mult)
        } else {
            0u64
        };

        let fallback_verify = if let Some(eh) = index.exact_hrep() {
            let max_eh_facets = compute_max_exact_fallback_facets(eh) as u64;
            let law_eval = n.saturating_mul(p).saturating_mul(2).saturating_add(n);
            max_eh_facets
                .saturating_mul(flops_per_facet)
                .saturating_add(law_eval)
        } else {
            n.saturating_mul(p).saturating_mul(2).saturating_add(n)
        };
        let flops_per_exact_verify = reg_verify_flops
            .iter()
            .copied()
            .max()
            .unwrap_or(fallback_verify);

        // Final HotAtlas primal law evaluation (including optional Rank-1 chain depth).
        let rank1_depth = index
            .hot_atlas()
            .rank1
            .as_ref()
            .map_or(0u64, |r1| r1.actual_max_depth as u64);
        let final_law_flops = rank1_depth.saturating_add(1).saturating_mul(
            n.saturating_mul(p)
                .saturating_mul(2)
                .saturating_add(n.saturating_mul(2)),
        );

        // 4. Tier-1 SuperTree routing + exact per-leaf screening & verification.
        //    When `!exact_cold_f64.enabled`, `leaf_extra_regs[ex0..hend]` ONLY runs
        //    `hot.check_hrep_strict` (never `exact_cold_f64` or `verify_exact_candidate`).
        //    When `exact_cold_f64.enabled`, up to `TIER1_HOT_BDY_CAP` borderline (`sc == 2`)
        //    entries from `leaf_extra_regs[ex0..hend]` also pass through `exact_cold_f64` and
        //    `verify_exact_candidate` (strictly bounded by summing the top-`TIER1_HOT_BDY_CAP`
        //    verify costs among the scanned hot-extra entries).
        let exact_cold_enabled = index.exact_cold_hrep_f64().enabled;
        let flops_t1 = if let Some(st) = index.super_tree() {
            let route = (cert_max_supernode_hops as u64)
                .saturating_mul(7)
                .saturating_mul(flops_per_facet);
            let (nbr_flips, s0_hot_cap, s0_cold_cap, nbr_hot_cap, nbr_cold_cap) = index.scan_caps();
            let max_nn = nbr_flips.min(8) as u64;
            let hot = index.hot_atlas();
            let has_extras = !st.leaf_extra_off.is_empty();
            let mut max_s0_flops = 0u64;
            let mut max_nbr_flops = 0u64;
            let mut top_bdy_vf: Vec<u64> = Vec::new();

            for lid in 0..st.leaves8.len() {
                let mut prim_flops = 0u64;
                for &e in &st.leaves8[lid].cand {
                    if e == u32::MAX {
                        break;
                    }
                    let (screen_f, cid) = if (e & 0x8000_0000u32) != 0 {
                        (cold_screen_flops, (e & 0x7FFF_FFFFu32) as usize)
                    } else {
                        (hot_screen_flops, hot.orig_reg[e as usize] as usize)
                    };
                    let vf = reg_verify_flops
                        .get(cid)
                        .copied()
                        .unwrap_or(flops_per_exact_verify);
                    prim_flops = prim_flops
                        .saturating_add(screen_f)
                        .saturating_add(exact_f64_screen_flops)
                        .saturating_add(vf);
                }

                let (s0_hot_f, nbr_hot_f, s0_cold_f, nbr_cold_f) = if has_extras {
                    let ex0 = st.leaf_extra_off[lid] as usize;
                    let hend = st.leaf_hot_end[lid] as usize;
                    let ex1 = st.leaf_extra_off[lid + 1] as usize;
                    let hot_s0_lim = hend.min(ex0.saturating_add(s0_hot_cap));
                    let hot_nbr_lim = hend.min(ex0.saturating_add(nbr_hot_cap));
                    let mut s0_h =
                        ((hot_s0_lim.saturating_sub(ex0)) as u64).saturating_mul(hot_screen_flops);
                    let mut nbr_h =
                        ((hot_nbr_lim.saturating_sub(ex0)) as u64).saturating_mul(hot_screen_flops);
                    if exact_cold_enabled {
                        for (lim, dst_h) in [(hot_s0_lim, &mut s0_h), (hot_nbr_lim, &mut nbr_h)] {
                            if lim > ex0 {
                                top_bdy_vf.clear();
                                for &cid_u32 in &st.leaf_extra_regs[ex0..lim] {
                                    let vf = reg_verify_flops
                                        .get(cid_u32 as usize)
                                        .copied()
                                        .unwrap_or(flops_per_exact_verify);
                                    top_bdy_vf.push(exact_f64_screen_flops.saturating_add(vf));
                                }
                                let take = top_bdy_vf.len().min(TIER1_HOT_BDY_CAP);
                                if top_bdy_vf.len() > take {
                                    let split = top_bdy_vf.len() - take;
                                    top_bdy_vf.select_nth_unstable(split);
                                    for &cost in &top_bdy_vf[split..] {
                                        *dst_h = dst_h.saturating_add(cost);
                                    }
                                } else {
                                    for &cost in &top_bdy_vf {
                                        *dst_h = dst_h.saturating_add(cost);
                                    }
                                }
                            }
                        }
                    }

                    let cold_s0_lim = ex1.min(hend.saturating_add(s0_cold_cap));
                    let cold_nbr_lim = ex1.min(hend.saturating_add(nbr_cold_cap));
                    let mut s0_c = 0u64;
                    for &cid_u32 in &st.leaf_extra_regs[hend..cold_s0_lim] {
                        let vf = reg_verify_flops
                            .get(cid_u32 as usize)
                            .copied()
                            .unwrap_or(flops_per_exact_verify);
                        s0_c = s0_c
                            .saturating_add(cold_screen_flops)
                            .saturating_add(exact_f64_screen_flops)
                            .saturating_add(vf);
                    }
                    let mut nbr_c = 0u64;
                    for &cid_u32 in &st.leaf_extra_regs[hend..cold_nbr_lim] {
                        let vf = reg_verify_flops
                            .get(cid_u32 as usize)
                            .copied()
                            .unwrap_or(flops_per_exact_verify);
                        nbr_c = nbr_c
                            .saturating_add(cold_screen_flops)
                            .saturating_add(exact_f64_screen_flops)
                            .saturating_add(vf);
                    }
                    (s0_h, nbr_h, s0_c, nbr_c)
                } else {
                    (0, 0, 0, 0)
                };

                max_s0_flops = max_s0_flops.max(
                    prim_flops
                        .saturating_add(s0_hot_f)
                        .saturating_add(s0_cold_f),
                );
                max_nbr_flops = max_nbr_flops.max(
                    prim_flops
                        .saturating_add(nbr_hot_f)
                        .saturating_add(nbr_cold_f),
                );
            }
            route
                .saturating_add(max_s0_flops)
                .saturating_add(max_nn.saturating_mul(max_nbr_flops))
        } else {
            0u64
        };

        // 5. Optional TondelOhdd traversal (including dual-branch budget and DAG duplicate-leaf skips).
        let flops_ohdd = if let Some(ohdd) = index.tondel_ohdd() {
            if ohdd.root == u32::MAX {
                0u64
            } else {
                let setup_flops = p.saturating_mul(4).saturating_add(4);
                let per_node_flops = p.saturating_mul(2).saturating_add(2);
                let dual_active = ohdd.eps_frag > 0.0 && ohdd.max_dual_branches > 0;
                let max_distinct_leaves = if dual_active {
                    ((ohdd.max_dual_branches as u64).saturating_add(1))
                        .min((ohdd.leaves.len() as u64).max(1))
                } else {
                    1u64
                };
                let max_node_evals = if !dual_active {
                    ohdd.stats.max_depth as u64
                } else {
                    let (dag_node_evals, has_dag_sharing) = ohdd_max_dag_node_evals(ohdd);
                    let dag_merges = ohdd
                        .stats
                        .dag_internal_merges
                        .saturating_add(ohdd.stats.dag_leaf_merges);
                    if has_dag_sharing || dag_merges > 0 {
                        // DAG sharing (detected directly via reachable internal/leaf in-degree > 1
                        // or recorded merge stats) can skip duplicate leaves without consuming
                        // `leaf_limit`; exact DAG DP bounds all worst-case internal node evals.
                        dag_node_evals
                    } else {
                        max_distinct_leaves
                            .saturating_mul(ohdd.stats.max_depth as u64)
                            .min(dag_node_evals)
                    }
                };
                let mut max_leaf_flops = 0u64;
                for leaf in &ohdd.leaves {
                    let off = leaf.off as usize;
                    let end = off
                        .saturating_add(leaf.cnt as usize)
                        .min(ohdd.leaf_regions.len());
                    let mut lf = 0u64;
                    for &r_u32 in &ohdd.leaf_regions[off..end] {
                        let vf = reg_verify_flops
                            .get(r_u32 as usize)
                            .copied()
                            .unwrap_or(flops_per_exact_verify);
                        lf = lf.saturating_add(hot_screen_flops).saturating_add(vf);
                    }
                    max_leaf_flops = max_leaf_flops.max(lf);
                }
                let leaf_eval_flops = max_distinct_leaves.saturating_mul(max_leaf_flops);
                setup_flops
                    .saturating_add(max_node_evals.saturating_mul(per_node_flops))
                    .saturating_add(leaf_eval_flops)
            }
        } else {
            0u64
        };

        // 6. Tier-2 KdopBvh root projection + per-node / per-leaf / per-candidate costs.
        let (bvh_root_flops, flops_per_bvh_node, flops_per_bvh_leaf) =
            if let Some(bvh) = index.kdop_bvh() {
                if bvh.root == EMPTY_CHILD {
                    (0u64, 0u64, 0u64)
                } else {
                    let k = bvh.k as u64;
                    let kp = bvh.kp as u64;
                    let lkp = bvh.leaf_kp as u64;
                    let lsz = bvh.leaf_size as u64;
                    let root_f = k
                        .saturating_mul(p.saturating_mul(2).saturating_add(3))
                        .saturating_add(p);
                    let slab_f = if bvh.has_local_slabs() {
                        (bvh.local_slab_dirs as u64)
                            .saturating_mul(p.saturating_mul(2).saturating_add(18))
                    } else {
                        0u64
                    };
                    let node_f = kp
                        .saturating_mul((BVH_FANOUT as u64).saturating_mul(6).saturating_add(3))
                        .saturating_add(slab_f);
                    let leaf_f = lkp.saturating_mul(lsz.saturating_mul(4).saturating_add(3));
                    (root_f, node_f, leaf_f)
                }
            } else {
                (0u64, 0u64, 0u64)
            };

        let flops_per_bvh_cand_screen = max_stage1_facets
            .saturating_mul(flops_per_stage1_facet)
            .saturating_add(p.saturating_mul(4))
            .saturating_add(exact_f64_screen_flops);

        let fixed_base_flops = flops_dom
            .saturating_add(one_time_qp_flops)
            .saturating_add(final_law_flops)
            .saturating_add(flops_t1)
            .saturating_add(flops_ohdd)
            .saturating_add(bvh_root_flops);

        Self {
            fixed_base_flops,
            flops_per_bvh_node,
            flops_per_bvh_leaf,
            flops_per_bvh_cand_screen,
            flops_per_exact_survivor: flops_per_exact_verify,
        }
    }

    #[inline]
    fn eval_with_survivor_flops(
        &self,
        bvh_nodes: usize,
        bvh_leaves: usize,
        bvh_cands: usize,
        exact_survivor_flops: u64,
    ) -> u64 {
        self.fixed_base_flops
            .saturating_add((bvh_nodes as u64).saturating_mul(self.flops_per_bvh_node))
            .saturating_add((bvh_leaves as u64).saturating_mul(self.flops_per_bvh_leaf))
            .saturating_add((bvh_cands as u64).saturating_mul(self.flops_per_bvh_cand_screen))
            .saturating_add(exact_survivor_flops)
    }
}

fn compute_max_hot_facets(index: &ExactSearchIndex) -> usize {
    let hot = index.hot_atlas();
    let mut max_f = 0usize;
    for s in 0..hot.k_l3 {
        let nb = (hot.l3_off_nb[s] & 63) as usize;
        max_f = max_f.max(nb * 8);
    }
    let k_warm = hot.k_hot.saturating_sub(hot.k_l3);
    let p = hot.p;
    for w in 0..k_warm {
        let off = (hot.warm_u32_off[w] as usize) * 16;
        if off + (p + 1) * 4 <= hot.warm_blob.len() {
            let hdr = &hot.warm_blob[off..off + (p + 1) * 4];
            let nb =
                u32::from_le_bytes([hdr[p * 4], hdr[p * 4 + 1], hdr[p * 4 + 2], hdr[p * 4 + 3]])
                    as usize;
            max_f = max_f.max(nb * 8);
        }
    }
    max_f
}

fn compute_max_cold_i8_facets(index: &ExactSearchIndex) -> usize {
    let c8 = index.cold_hrep_i8();
    if !c8.enabled {
        return 0;
    }
    let mut max_f = 0usize;
    for &mval in c8.reg_meta.as_slice() {
        if (mval & 0x8000_0000u32) == 0 {
            let nb8 = (mval & 15u32) as usize;
            max_f = max_f.max(nb8 * 8);
        }
    }
    max_f
}

fn compute_max_exact_f64_facets(exact: &ExactColdHrepF64) -> usize {
    if !exact.enabled {
        return 0;
    }
    let mut max_f = 0usize;
    for &cnt in exact.reg_cnt.as_slice() {
        max_f = max_f.max(cnt as usize);
    }
    max_f
}

fn compute_max_exact_fallback_facets(eh: &crate::index::ExactHrepFallback) -> usize {
    let mut max_f = 0usize;
    for w in eh.hs_offsets.windows(2) {
        let nf = w[1].saturating_sub(w[0]) as usize;
        max_f = max_f.max(nf);
    }
    max_f
}

/// Compute exact worst-case Tier-1 SuperTree hops and candidate count across all leaves.
fn compute_tier1_static_bounds(index: &ExactSearchIndex) -> (usize, usize) {
    let Some(st) = index.super_tree() else {
        return (0, 0);
    };
    let (nbr_flips, s0_hot_cap, s0_cold_cap, nbr_hot_cap, nbr_cold_cap) = index.scan_caps();
    let max_nn = nbr_flips.min(8);
    let hops = if st.max_super_depth == 0 {
        0
    } else if max_nn == 0 {
        st.max_super_depth
    } else {
        // Primary route + primary margin trace inside `find_neighbor_leaves` + `max_nn` descents.
        st.max_super_depth.saturating_mul(2 + max_nn)
    };

    let n_leaves = st.leaves8.len();
    if n_leaves == 0 {
        return (hops, 0);
    }
    let has_extras = !st.leaf_extra_off.is_empty();
    let mut max_s0 = 0usize;
    let mut max_nbr = 0usize;
    for lid in 0..n_leaves {
        let mut n_prim = 0usize;
        for &e in &st.leaves8[lid].cand {
            if e == u32::MAX {
                break;
            }
            n_prim += 1;
        }
        let (n_hot_ex, n_cold_ex) = if has_extras {
            let ex0 = st.leaf_extra_off[lid] as usize;
            let hend = st.leaf_hot_end[lid] as usize;
            let ex1 = st.leaf_extra_off[lid + 1] as usize;
            (hend.saturating_sub(ex0), ex1.saturating_sub(hend))
        } else {
            (0, 0)
        };
        let s0_cnt = n_prim
            .saturating_add(n_hot_ex.min(s0_hot_cap))
            .saturating_add(n_cold_ex.min(s0_cold_cap));
        let nbr_cnt = n_prim
            .saturating_add(n_hot_ex.min(nbr_hot_cap))
            .saturating_add(n_cold_ex.min(nbr_cold_cap));
        max_s0 = max_s0.max(s0_cnt);
        max_nbr = max_nbr.max(nbr_cnt);
    }
    let total_t1_cands = max_s0.saturating_add(max_nn.saturating_mul(max_nbr));
    (hops, total_t1_cands)
}

#[inline]
fn read_u32_ne(bytes: &[u8], off: usize) -> u32 {
    u32::from_ne_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

#[inline]
fn read_i16_ne(bytes: &[u8], off: usize) -> i16 {
    i16::from_ne_bytes([bytes[off], bytes[off + 1]])
}

#[inline]
fn read_f32_ne(bytes: &[u8], off: usize) -> f32 {
    f32::from_ne_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

/// Check whether normalized `q_hat` maps to a physical `theta` accepted by `dom.is_in_domain`.
fn point_in_domain_qhat(dom: &AffineDomainMeta, tol: f64, q_hat: &[f64]) -> bool {
    let p = dom.p;
    if q_hat.len() < p {
        return false;
    }
    let mut th_stack = [0.0f64; 64];
    let mut th_heap = Vec::new();
    let th: &mut [f64] = if p <= 64 {
        &mut th_stack[..p]
    } else {
        th_heap.resize(p, 0.0);
        &mut th_heap
    };
    for j in 0..p {
        let inv_s = dom.inv_scale[j];
        let v = if inv_s == 0.0 {
            if q_hat[j] != 0.0 {
                return false;
            }
            0.5 * (dom.dom_lo[j] + dom.dom_hi[j])
        } else if inv_s > 0.0 && inv_s.is_finite() {
            dom.theta_center[j] + q_hat[j] * dom.scale_eff[j]
        } else {
            return false;
        };
        if !v.is_finite() {
            return false;
        }
        th[j] = v;
    }
    dom.is_in_domain(th, tol)
}

/// Sound outward-rounded polyhedral domain pruning test (`k_th > 0`).
///
/// Returns `true` ONLY when every `theta` mapping into normalized box `[lo, hi]` is mathematically
/// guaranteed to fail `dom.is_in_domain(theta, tol)`.
fn box_is_infeasible_polytope(
    dom: &AffineDomainMeta,
    tol: f64,
    lo: &[f64],
    hi: &[f64],
    th_lo: &mut [f64],
    th_hi: &mut [f64],
) -> bool {
    let k_th = dom.bth_vals.len();
    if k_th == 0 || !tol.is_finite() {
        return false;
    }
    let tol_pos = tol.max(0.0);
    if !tol_pos.is_finite() {
        return false;
    }
    let p = dom.p;
    for j in 0..p {
        let c = dom.theta_center[j];
        let s = dom.scale_eff[j];
        let inv_s = dom.inv_scale[j];
        if !(c.is_finite()
            && s.is_finite()
            && s > 0.0
            && inv_s.is_finite()
            && inv_s >= 0.0
            && lo[j].is_finite()
            && hi[j].is_finite()
            && lo[j] <= hi[j])
        {
            return false;
        }
        if inv_s == 0.0 {
            // Frozen/zero-width dimension: `to_q_hat` maps every `theta[j] in [dom_lo_pad[j], dom_hi_pad[j]]`
            // onto `q_hat[j] == 0.0`. Map boxes containing `0.0` to the full padded physical interval;
            // fail open otherwise.
            if !(lo[j] <= 0.0 && 0.0 <= hi[j]) {
                return false;
            }
            let tl_raw = dom.dom_lo_pad[j].min(dom.dom_lo[j] - tol_pos * s);
            let th_raw = dom.dom_hi_pad[j].max(dom.dom_hi[j] + tol_pos * s);
            if !(tl_raw.is_finite() && th_raw.is_finite() && tl_raw <= th_raw) {
                return false;
            }
            let err_th = 16.0 * f64::EPSILON * (tl_raw.abs().max(th_raw.abs()) + 1.0);
            let tl = tl_raw - err_th;
            let th = th_raw + err_th;
            if !(tl.is_finite() && th.is_finite() && tl <= th) {
                return false;
            }
            th_lo[j] = tl;
            th_hi[j] = th;
        } else {
            let s_rec = 1.0 / inv_s;
            if !(s_rec.is_finite() && s_rec > 0.0) {
                return false;
            }
            let q_mag = lo[j].abs().max(hi[j].abs());
            let s_max = s.max(s_rec);
            let err_th = 16.0 * f64::EPSILON * (c.abs() + s_max * q_mag + 1.0);
            let tl = (c + s * lo[j]).min(c + s_rec * lo[j]) - err_th;
            let th = (c + s * hi[j]).max(c + s_rec * hi[j]) + err_th;
            if !(tl.is_finite() && th.is_finite() && tl <= th) {
                return false;
            }
            th_lo[j] = tl;
            th_hi[j] = th;
        }
    }
    let err_scale = (4.0 * (p as f64) + 16.0) * f64::EPSILON;
    for (i, &bv) in dom.bth_vals.iter().enumerate() {
        if !bv.is_finite() {
            continue;
        }
        let row = &dom.ath_rows[i * p..(i + 1) * p];
        let mut min_dot = -bv;
        let mut mag = bv.abs();
        let mut row_fin = true;
        for j in 0..p {
            let rj = row[j];
            if !rj.is_finite() {
                row_fin = false;
                break;
            }
            let t0 = rj * th_lo[j];
            let t1 = rj * th_hi[j];
            min_dot += t0.min(t1);
            mag += rj.abs() * th_lo[j].abs().max(th_hi[j].abs());
        }
        if !row_fin || !min_dot.is_finite() || !mag.is_finite() {
            continue;
        }
        let min_val_lo = min_dot - err_scale * (1.0 + mag);
        if !min_val_lo.is_finite() {
            continue;
        }
        let inv = dom.ath_inv_norm_box[i];
        if inv > 0.0 && inv.is_finite() {
            if min_val_lo * inv > tol_pos + 1e-12 {
                return true;
            }
        } else if inv == 0.0 && min_val_lo > 1e-12 {
            return true;
        }
    }
    false
}

/// Sound outward-rounded `U8` quantization of `[cell_y_lo, cell_y_hi]` against node/leaf `(plo, pinv)`.
///
/// Returns `false` ONLY when every `q in C` is guaranteed to be rejected by `kdop_quantize_y64_u8`.
#[inline]
fn quant_box_u8(
    cell_y_lo: &[f64],
    cell_y_hi: &[f64],
    plo: &[f32],
    pinv: &[f32],
    len: usize,
    out_lo: &mut [u8],
    out_hi: &mut [u8],
) -> bool {
    for d in 0..len {
        let pi = pinv[d];
        let pl = plo[d];
        if !(pi.is_finite() && pi >= 0.0 && pl.is_finite()) {
            out_lo[d] = 0;
            out_hi[d] = 255;
            continue;
        }
        let f_lo = ((cell_y_lo[d] - pl as f64) as f32) * pi;
        let f_hi = ((cell_y_hi[d] - pl as f64) as f32) * pi;
        if !(f_lo.is_finite() && f_hi.is_finite()) {
            out_lo[d] = 0;
            out_hi[d] = 255;
            continue;
        }
        let f_lo_pad = f_lo - 4.0 * f32::EPSILON * (1.0 + f_lo.abs());
        let f_hi_pad = f_hi + 4.0 * f32::EPSILON * (1.0 + f_hi.abs());
        if f_hi_pad < -0.5f32 || f_lo_pad > 255.5f32 {
            return false;
        }
        out_lo[d] = f_lo_pad.round_ties_even().clamp(0.0f32, 255.0f32) as u8;
        out_hi[d] = f_hi_pad.round_ties_even().clamp(0.0f32, 255.0f32) as u8;
    }
    true
}

/// Sound interval overlap test for an `i16` `k-DOP` leaf/child box `[b_lo, b_hi]` vs cell `[qy_lo, qy_hi]`.
#[inline]
fn kdop_box_intersects_i16(bounds: &[i16], qy_lo: &[i16], qy_hi: &[i16], kp: usize) -> bool {
    if kp == 8 {
        for d in 0..8 {
            if qy_hi[d] < bounds[d] || qy_lo[d] > bounds[8 + d] {
                return false;
            }
        }
        return true;
    }
    let nch = kp >> 4;
    for ch in 0..nch {
        let b_off = ch * 32;
        let q_off = ch * 16;
        for t in 0..16 {
            if qy_hi[q_off + t] < bounds[b_off + t] || qy_lo[q_off + t] > bounds[b_off + 16 + t] {
                return false;
            }
        }
    }
    true
}

/// Sound interval overlap test for a `u8` `k-DOP` leaf/child box `[b_lo, b_hi]` vs cell `[uq_lo, uq_hi]`.
#[inline]
fn kdop_box_intersects_u8(bounds: &[u8], uq_lo: &[u8], uq_hi: &[u8], kp: usize) -> bool {
    if kp == 8 {
        for d in 0..8 {
            if uq_hi[d] < bounds[d] || uq_lo[d] > bounds[8 + d] {
                return false;
            }
        }
        return true;
    }
    let nch = kp >> 4;
    for ch in 0..nch {
        let b_off = ch * 32;
        let q_off = ch * 16;
        for t in 0..16 {
            if uq_hi[q_off + t] < bounds[b_off + t] || uq_lo[q_off + t] > bounds[b_off + 16 + t] {
                return false;
            }
        }
    }
    true
}

/// Fixed global bin count for strictly monotone 1D k-DOP sweep-line piercing bounds (both `I16`
/// shifted by `SWEEP_I16_SHIFT` and `U8` mapped onto the fixed root projection grid).
/// 4,096 bins keep the `diff_cnt`/`diff_surv`/`diff_flops` scratch L2-resident (<= 96 KiB) while
/// maintaining ~0.024% domain resolution, 100% soundness, and strict monotonicity under cell splits.
const SWEEP_BINS: usize = 4096;
const SWEEP_I16_SHIFT: u32 = 4;

#[inline]
fn i16_to_sweep_bin(v: i16) -> usize {
    ((v as i32 + 32_768) as usize) >> SWEEP_I16_SHIFT
}

#[inline]
fn u8_dir_to_sweep_range_pre(
    grid: &RootSweepGrid,
    d: usize,
    bl: u8,
    bh: u8,
    pl64: f64,
    inv_pi64: f64,
    w_lo: usize,
    w_hi: usize,
) -> (usize, usize) {
    if inv_pi64 != 0.0 {
        if let Some((yl, yh)) = u8_box_to_y64_fast(bl, bh, pl64, inv_pi64) {
            let (il, ih) = grid.y_interval_to_bins(d, yl, yh);
            return clamp_to_window(il, ih, w_lo, w_hi);
        }
    }
    (0, w_hi - w_lo)
}

#[inline]
fn u8_dir_to_sweep_range(
    grid: &RootSweepGrid,
    d: usize,
    bl: u8,
    bh: u8,
    pl: f32,
    pi: f32,
    w_lo: usize,
    w_hi: usize,
) -> (usize, usize) {
    let inv_pi64 = if pi.is_finite() && pi > 0.0 && pl.is_finite() {
        1.0 / (pi as f64)
    } else {
        0.0
    };
    u8_dir_to_sweep_range_pre(grid, d, bl, bh, pl as f64, inv_pi64, w_lo, w_hi)
}

/// Fixed root-domain projection grid ensuring 100% sound AND strictly monotone 1D k-DOP sweep-line
/// piercing bounds across arbitrary B&B cell splits `C' \subseteq C`.
struct RootSweepGrid {
    root_y_lo: [f64; MAX_KDOP_K],
    inv_span: [f64; MAX_KDOP_K],
}

impl RootSweepGrid {
    fn from_root(bvh: &KdopBvh, root_lo: &[f64], root_hi: &[f64]) -> Self {
        let mut root_y_lo = [0.0f64; MAX_KDOP_K];
        let mut root_y_hi = [0.0f64; MAX_KDOP_K];
        project_box_kdop(bvh, root_lo, root_hi, &mut root_y_lo, &mut root_y_hi);
        let mut inv_span = [0.0f64; MAX_KDOP_K];
        let max_bin = (SWEEP_BINS - 1) as f64;
        for d in 0..bvh.k {
            let span = root_y_hi[d] - root_y_lo[d];
            if span.is_finite() && span > 0.0 && root_y_lo[d].is_finite() {
                let inv = max_bin / span;
                if inv.is_finite() && inv > 0.0 {
                    inv_span[d] = inv;
                }
            }
        }
        Self {
            root_y_lo,
            inv_span,
        }
    }

    /// Outward-rounded mapping of `y in [a, b]` to fixed global bin range `[bi_lo, bi_hi]`.
    #[inline]
    fn y_interval_to_bins(&self, d: usize, a: f64, b: f64) -> (usize, usize) {
        let inv = self.inv_span[d];
        if inv == 0.0 || !a.is_finite() || !b.is_finite() || a > b {
            return (0, SWEEP_BINS - 1);
        }
        let max_bin = (SWEEP_BINS - 1) as f64;
        let lo_raw = (a - self.root_y_lo[d]) * inv;
        let hi_raw = (b - self.root_y_lo[d]) * inv;
        if !(lo_raw.is_finite() && hi_raw.is_finite()) {
            return (0, SWEEP_BINS - 1);
        }
        let pad_lo = 8.0 * f64::EPSILON * (1.0 + lo_raw.abs());
        let pad_hi = 8.0 * f64::EPSILON * (1.0 + hi_raw.abs());
        let bi_lo = (lo_raw - pad_lo).floor().clamp(0.0, max_bin) as usize;
        let bi_hi = (hi_raw + pad_hi).ceil().clamp(0.0, max_bin) as usize;
        (bi_lo, bi_hi.max(bi_lo))
    }
}

/// Reusable scratch buffers for allocation-free B&B box evaluations and 1D sweep-line piercing.
struct BvhBoxScratch {
    stack: Vec<(u32, u32, u8)>,
    vis_nodes: Vec<(u32, u8)>,
    vis_leaves: Vec<(u32, u8)>,
    leaf_spans: Vec<LeafCandSpan>,
    cands: Vec<(u32, u32)>,
    surv_flags: Vec<u8>,
    diff_cnt: Vec<i64>,
    diff_surv: Vec<i64>,
    diff_flops: Vec<i128>,
}

#[derive(Copy, Clone)]
struct LeafCandSpan {
    leaf_id: u32,
    cand_start: u32,
    cand_end: u32,
    parent_node: u32,
    parent_slot: u8,
}

impl BvhBoxScratch {
    fn new() -> Self {
        Self {
            stack: Vec::with_capacity(256),
            vis_nodes: Vec::with_capacity(256),
            vis_leaves: Vec::with_capacity(256),
            leaf_spans: Vec::with_capacity(256),
            cands: Vec::with_capacity(1024),
            surv_flags: Vec::with_capacity(1024),
            diff_cnt: Vec::new(),
            diff_surv: Vec::new(),
            diff_flops: Vec::new(),
        }
    }
}

/// Outward-rounded k-DOP box projection onto all `bvh.k` directions.
fn project_box_kdop(
    bvh: &KdopBvh,
    lo: &[f64],
    hi: &[f64],
    cell_y_lo: &mut [f64; MAX_KDOP_K],
    cell_y_hi: &mut [f64; MAX_KDOP_K],
) {
    let p = bvh.p;
    let err_coeff = ((2 * p + 8) as f64) * f64::EPSILON;
    for d in 0..bvh.k {
        let dir = &bvh.directions[d * p..(d + 1) * p];
        let mut y_lo = 0.0f64;
        let mut y_hi = 0.0f64;
        let mut mag = 0.0f64;
        for u in 0..p {
            let v = dir[u];
            let a = v * lo[u];
            let b = v * hi[u];
            y_lo += a.min(b);
            y_hi += a.max(b);
            mag += v.abs() * lo[u].abs().max(hi[u].abs());
        }
        let err_proj = err_coeff * (1.0 + mag);
        cell_y_lo[d] = y_lo - err_proj;
        cell_y_hi[d] = y_hi + err_proj;
    }
}

/// Sound outward-rounded inverse of `kdop_quantize_y64_u8` mapping quantized `[b_lo, b_hi]`
/// back to a guaranteed enclosing `y64` interval using precomputed `(pl64, inv_pi64 = 1/pi)`.
#[inline]
fn u8_box_to_y64_fast(b_lo: u8, b_hi: u8, pl64: f64, inv_pi64: f64) -> Option<(f64, f64)> {
    if b_lo > b_hi || !(inv_pi64 > 0.0 && inv_pi64.is_finite() && pl64.is_finite()) {
        return None;
    }
    let eps32 = f32::EPSILON as f64;
    let f_lo = (b_lo as f64) - 0.5;
    let f_hi = (b_hi as f64) + 0.5;
    let f_lo_s = f_lo - 8.0 * eps32 * (1.0 + f_lo.abs());
    let f_hi_s = f_hi + 8.0 * eps32 * (1.0 + f_hi.abs());
    let q_lo = f_lo_s * inv_pi64;
    let q_hi = f_hi_s * inv_pi64;
    let d_lo = q_lo - 8.0 * eps32 * (1.0 + q_lo.abs()) - (f32::MIN_POSITIVE as f64);
    let d_hi = q_hi + 8.0 * eps32 * (1.0 + q_hi.abs()) + (f32::MIN_POSITIVE as f64);
    let y_lo = pl64 + d_lo - 8.0 * f64::EPSILON * (1.0 + pl64.abs() + d_lo.abs());
    let y_hi = pl64 + d_hi + 8.0 * f64::EPSILON * (1.0 + pl64.abs() + d_hi.abs());
    if y_lo.is_finite() && y_hi.is_finite() && y_lo <= y_hi {
        Some((y_lo, y_hi))
    } else {
        None
    }
}

#[inline]
fn kdop_i16_dir_bounds(bounds: &[i16], kp: usize, d: usize) -> (i16, i16) {
    if kp == 8 {
        (bounds[d], bounds[8 + d])
    } else {
        let ch = d >> 4;
        let t = d & 15;
        (bounds[ch * 32 + t], bounds[ch * 32 + 16 + t])
    }
}

#[inline]
fn kdop_u8_dir_bounds(bounds: &[u8], kp: usize, d: usize) -> (u8, u8) {
    if kp == 8 {
        (bounds[d], bounds[8 + d])
    } else {
        let ch = d >> 4;
        let t = d & 15;
        (bounds[ch * 32 + t], bounds[ch * 32 + 16 + t])
    }
}

#[inline]
fn node_child_i16_dir_bounds(bvh: &KdopBvh, parent: u32, slot: u8, d: usize) -> (i16, i16) {
    let nb = &bvh.node_buf
        [(parent as usize) * bvh.node_stride_bytes..(parent as usize + 1) * bvh.node_stride_bytes];
    let b_bytes = &nb[32..];
    let c = slot as usize;
    if bvh.kp == 8 {
        let off = c * 16;
        (
            read_i16_ne(b_bytes, (off + d) * 2),
            read_i16_ne(b_bytes, (off + 8 + d) * 2),
        )
    } else {
        let ch = d >> 4;
        let t = d & 15;
        let base = ch * BVH_FANOUT * 32 + c * 32;
        (
            read_i16_ne(b_bytes, (base + t) * 2),
            read_i16_ne(b_bytes, (base + 16 + t) * 2),
        )
    }
}

#[inline]
fn node_child_u8_dir_bounds(bvh: &KdopBvh, parent: u32, slot: u8, d: usize) -> (u8, u8, f32, f32) {
    let kp = bvh.kp;
    let nb = &bvh.node_buf
        [(parent as usize) * bvh.node_stride_bytes..(parent as usize + 1) * bvh.node_stride_bytes];
    let pl = read_f32_ne(nb, 32 + d * 4);
    let pi = read_f32_ne(nb, 32 + 4 * kp + d * 4);
    let b_bytes = &nb[32 + 8 * kp..];
    let c = slot as usize;
    let (b_lo, b_hi) = if kp == 8 {
        (b_bytes[c * 16 + d], b_bytes[c * 16 + 8 + d])
    } else {
        let ch = d >> 4;
        let t = d & 15;
        let off = ch * BVH_FANOUT * 32 + c * 32;
        (b_bytes[off + t], b_bytes[off + 16 + t])
    };
    (b_lo, b_hi, pl, pi)
}

#[inline]
fn clamp_to_window(lo: usize, hi: usize, w_lo: usize, w_hi: usize) -> (usize, usize) {
    if hi < w_lo || lo > w_hi || lo > hi {
        (0, w_hi - w_lo)
    } else {
        (lo.max(w_lo) - w_lo, hi.min(w_hi) - w_lo)
    }
}

/// Sound outward-rounded interval test for [`ExactColdHrepF64`] region `r` over normalized box `[lo, hi]`.
///
/// Returns `false` ONLY when some facet of region `r` provably exceeds `tol_eff(q)` for ALL `q in [lo, hi]`.
#[inline]
fn exact_hrep_box_passes(
    exact: &ExactColdHrepF64,
    r: usize,
    lo: &[f64],
    hi: &[f64],
    abs_max: &[f64],
    tol_eff_hi: f64,
) -> bool {
    if !exact.enabled || r >= exact.reg_cnt.len() {
        return true;
    }
    let cnt = exact.reg_cnt[r] as usize;
    if cnt == 0 || !tol_eff_hi.is_finite() {
        return true;
    }
    let off = exact.reg_off[r] as usize;
    let p = exact.p;
    let stride = p + 1;
    let fids = &exact.facet_ids[off..off + cnt];
    let pl = exact.planes.as_slice();
    let err_coeff = ((2 * p + 8) as f64) * f64::EPSILON;

    for &enc in fids {
        let pid = (enc & 0x7FFF_FFFFu32) as usize;
        let flipped = (enc & 0x8000_0000u32) != 0;
        let base = pid * stride;
        let row = &pl[base..base + stride];
        let b = row[p];
        let b_eff = if flipped { -b } else { b };
        let mut min_dot = 0.0f64;
        let mut mag = b_eff.abs();
        for j in 0..p {
            let a_j = if flipped { -row[j] } else { row[j] };
            min_dot += if a_j >= 0.0 { a_j * lo[j] } else { a_j * hi[j] };
            mag += a_j.abs() * abs_max[j];
        }
        let err_f = err_coeff * (1.0 + mag);
        let min_viol = (min_dot - b_eff) - err_f;
        if min_viol.is_finite() && err_f.is_finite() && min_viol > tol_eff_hi {
            return false;
        }
    }
    true
}

/// Sound top-down BVH box intersection query over normalized box `[lo, hi]`, tightened via
/// strictly monotone global-grid 1D k-DOP sweep-line piercing across all projection directions.
///
/// Guaranteed to dominate [`trace_bvh_point`] for EVERY `q_hat in [lo, hi]` across BOTH
/// `CpuTier::Scalar` and `CpuTier::Avx2Fma`, and strictly monotone under any cell split `C' \subseteq C`.
#[allow(clippy::too_many_arguments)]
fn eval_bvh_box(
    bvh: &KdopBvh,
    exact_cold: &ExactColdHrepF64,
    reg_verify_flops: &[u64],
    fallback_verify_flops: u64,
    grid: &RootSweepGrid,
    lo: &[f64],
    hi: &[f64],
    box_threads: usize,
    scratch: &mut BvhBoxScratch,
) -> (BvhPointTrace, u64) {
    if bvh.root == EMPTY_CHILD {
        return (BvhPointTrace::default(), 0);
    }
    let p = bvh.p;
    let kp = bvh.kp;
    let lkp = bvh.leaf_kp;

    // 1. Outward-rounded k-DOP box projection onto all k directions.
    let mut cell_y_lo = [0.0f64; MAX_KDOP_K];
    let mut cell_y_hi = [0.0f64; MAX_KDOP_K];
    project_box_kdop(bvh, lo, hi, &mut cell_y_lo, &mut cell_y_hi);

    // 2. Monotone outward-rounded global `i16` quantization (if needed).
    let mut cell_qy_lo = [-32_767i16; MAX_KDOP_K];
    let mut cell_qy_hi = [32_767i16; MAX_KDOP_K];
    let need_i16 = bvh.qmode == BvhQuant::I16 || bvh.leaf_filter == BvhLeafFilter::I16Global;
    if need_i16 {
        for d in 0..kp {
            let r_lo_raw = (cell_y_lo[d] - bvh.global_lo_pad[d]) * bvh.q_scale_pad[d] - 32_500.0;
            let r_hi_raw = (cell_y_hi[d] - bvh.global_lo_pad[d]) * bvh.q_scale_pad[d] - 32_500.0;
            if r_lo_raw.is_finite() && r_hi_raw.is_finite() {
                let err_lo = 16.0 * f64::EPSILON * (32_500.0 + r_lo_raw.abs());
                let err_hi = 16.0 * f64::EPSILON * (32_500.0 + r_hi_raw.abs());
                cell_qy_lo[d] = (r_lo_raw - err_lo)
                    .clamp(-32_767.0, 32_767.0)
                    .round_ties_even() as i16;
                cell_qy_hi[d] = (r_hi_raw + err_hi)
                    .clamp(-32_767.0, 32_767.0)
                    .round_ties_even() as i16;
            }
        }
    }

    // Hoist per-coordinate `abs_max[j]` and `tol_eff_hi` once for the entire box.
    let mut abs_max_stack = [0.0f64; 64];
    let mut abs_max_heap = Vec::new();
    let abs_max: &mut [f64] = if p <= 64 {
        &mut abs_max_stack[..p]
    } else {
        abs_max_heap.resize(p, 0.0);
        &mut abs_max_heap
    };
    let mut q_l1_max = 0.0f64;
    for j in 0..p {
        let am = lo[j].abs().max(hi[j].abs());
        abs_max[j] = am;
        q_l1_max += am;
    }
    let tol_eff_hi = if exact_cold.enabled {
        let q_l1_hi = q_l1_max * (1.0 + ((p + 4) as f64) * (f32::EPSILON as f64));
        exact_cold.tol + 2e-10 * (1.0 + q_l1_hi)
    } else {
        0.0
    };

    scratch.stack.clear();
    scratch.vis_nodes.clear();
    scratch.vis_leaves.clear();
    scratch.leaf_spans.clear();
    scratch.cands.clear();

    let mut plo = [0.0f32; MAX_KDOP_K];
    let mut pinv = [0.0f32; MAX_KDOP_K];
    let mut uq_lo = [0u8; MAX_KDOP_K];
    let mut uq_hi = [255u8; MAX_KDOP_K];
    let has_local_slabs = bvh.has_local_slabs();
    let root_is_leaf = is_leaf_handle(bvh.root);
    let root_node_cnt = usize::from(!root_is_leaf);
    let root_leaf_cnt = usize::from(root_is_leaf);

    // Pass 1: fast top-down BVH box traversal collecting visited nodes, leaves, and k-DOP candidates.
    scratch.stack.push((bvh.root, u32::MAX, 0));
    while let Some((u, parent_node, parent_slot)) = scratch.stack.pop() {
        if is_leaf_handle(u) {
            if parent_node != u32::MAX {
                scratch.vis_leaves.push((parent_node, parent_slot));
            }
            let cand_start = scratch.cands.len() as u32;
            let mut leaf_id = u32::MAX;
            match bvh.leaf_filter {
                BvhLeafFilter::None => {
                    let st = leaf_start_direct(u) as usize;
                    let cnt = leaf_count_direct(u) as usize;
                    for li in st..(st + cnt) {
                        scratch.cands.push((li as u32, bvh.leaf_orig_reg[li]));
                    }
                }
                BvhLeafFilter::I16Global => {
                    let st = leaf_start_direct(u) as usize;
                    let cnt = leaf_count_direct(u) as usize;
                    for li in st..(st + cnt) {
                        let b = &bvh.leaf_i16_bounds[li * 2 * lkp..(li + 1) * 2 * lkp];
                        if kdop_box_intersects_i16(b, &cell_qy_lo[..lkp], &cell_qy_hi[..lkp], lkp) {
                            scratch.cands.push((li as u32, bvh.leaf_orig_reg[li]));
                        }
                    }
                }
                BvhLeafFilter::U8Local => {
                    leaf_id = decode_leaf_id(u);
                    let lm = bvh.leaf_meta[leaf_id as usize];
                    let st = lm.start as usize;
                    let cnt = lm.count as usize;
                    let pp = &bvh.leaf_plo_pinv[lm.plo_off as usize..lm.plo_off as usize + 2 * lkp];
                    let (l_plo, l_pinv) = pp.split_at(lkp);
                    if quant_box_u8(
                        &cell_y_lo[..lkp],
                        &cell_y_hi[..lkp],
                        l_plo,
                        l_pinv,
                        lkp,
                        &mut uq_lo[..lkp],
                        &mut uq_hi[..lkp],
                    ) {
                        for li in st..(st + cnt) {
                            let b = &bvh.leaf_u8_bounds[li * 2 * lkp..(li + 1) * 2 * lkp];
                            if kdop_box_intersects_u8(b, &uq_lo[..lkp], &uq_hi[..lkp], lkp) {
                                scratch.cands.push((li as u32, bvh.leaf_orig_reg[li]));
                            }
                        }
                    }
                }
            }
            let cand_end = scratch.cands.len() as u32;
            if cand_end > cand_start {
                scratch.leaf_spans.push(LeafCandSpan {
                    leaf_id,
                    cand_start,
                    cand_end,
                    parent_node,
                    parent_slot,
                });
            }
            continue;
        }

        if parent_node != u32::MAX {
            scratch.vis_nodes.push((parent_node, parent_slot));
        }
        let slab_mask = if has_local_slabs {
            let m = bvh.eval_local_slabs_box(u as usize, lo, hi);
            if m == 0 {
                continue;
            }
            m
        } else {
            0xFFu8
        };
        let nb = &bvh.node_buf
            [(u as usize) * bvh.node_stride_bytes..(u as usize + 1) * bvh.node_stride_bytes];

        match bvh.qmode {
            BvhQuant::I16 => {
                let b_bytes = &nb[32..];
                if kp == 8 {
                    for c in 0..BVH_FANOUT {
                        let ch_h = read_u32_ne(nb, c * 4);
                        if ch_h == EMPTY_CHILD {
                            break;
                        }
                        if (slab_mask & (1u8 << c)) == 0 {
                            continue;
                        }
                        let off = c * 16;
                        let mut ok = true;
                        for d in 0..8 {
                            let b_lo = read_i16_ne(b_bytes, (off + d) * 2);
                            let b_hi = read_i16_ne(b_bytes, (off + 8 + d) * 2);
                            if cell_qy_hi[d] < b_lo || cell_qy_lo[d] > b_hi {
                                ok = false;
                                break;
                            }
                        }
                        if ok {
                            scratch.stack.push((ch_h, u, c as u8));
                        }
                    }
                } else {
                    let nch = kp >> 4;
                    for c in 0..BVH_FANOUT {
                        let ch_h = read_u32_ne(nb, c * 4);
                        if ch_h == EMPTY_CHILD {
                            break;
                        }
                        if (slab_mask & (1u8 << c)) == 0 {
                            continue;
                        }
                        let mut ok = true;
                        'ch_i16: for ch in 0..nch {
                            let base = ch * BVH_FANOUT * 32 + c * 32;
                            let q_off = ch * 16;
                            for t in 0..16 {
                                let b_lo = read_i16_ne(b_bytes, (base + t) * 2);
                                let b_hi = read_i16_ne(b_bytes, (base + 16 + t) * 2);
                                if cell_qy_hi[q_off + t] < b_lo || cell_qy_lo[q_off + t] > b_hi {
                                    ok = false;
                                    break 'ch_i16;
                                }
                            }
                        }
                        if ok {
                            scratch.stack.push((ch_h, u, c as u8));
                        }
                    }
                }
            }
            BvhQuant::U8Cw => {
                for d in 0..kp {
                    plo[d] = read_f32_ne(nb, 32 + d * 4);
                    pinv[d] = read_f32_ne(nb, 32 + 4 * kp + d * 4);
                }
                if !quant_box_u8(
                    &cell_y_lo[..kp],
                    &cell_y_hi[..kp],
                    &plo[..kp],
                    &pinv[..kp],
                    kp,
                    &mut uq_lo[..kp],
                    &mut uq_hi[..kp],
                ) {
                    continue;
                }
                let b_bytes = &nb[32 + 8 * kp..];
                if kp == 8 {
                    for c in 0..BVH_FANOUT {
                        let ch_h = read_u32_ne(nb, c * 4);
                        if ch_h == EMPTY_CHILD {
                            break;
                        }
                        if (slab_mask & (1u8 << c)) == 0 {
                            continue;
                        }
                        if kdop_box_intersects_u8(
                            &b_bytes[c * 16..(c + 1) * 16],
                            &uq_lo[..8],
                            &uq_hi[..8],
                            8,
                        ) {
                            scratch.stack.push((ch_h, u, c as u8));
                        }
                    }
                } else {
                    let nch = kp >> 4;
                    for c in 0..BVH_FANOUT {
                        let ch_h = read_u32_ne(nb, c * 4);
                        if ch_h == EMPTY_CHILD {
                            break;
                        }
                        if (slab_mask & (1u8 << c)) == 0 {
                            continue;
                        }
                        let mut ok = true;
                        for ch in 0..nch {
                            let off = ch * BVH_FANOUT * 32 + c * 32;
                            if !kdop_box_intersects_u8(
                                &b_bytes[off..off + 32],
                                &uq_lo[ch * 16..(ch + 1) * 16],
                                &uq_hi[ch * 16..(ch + 1) * 16],
                                16,
                            ) {
                                ok = false;
                                break;
                            }
                        }
                        if ok {
                            scratch.stack.push((ch_h, u, c as u8));
                        }
                    }
                }
            }
        }
    }

    let n_cands = scratch.cands.len();

    // Pass 2: deterministic parallel `ExactColdHrepF64` box survival screening.
    scratch.surv_flags.clear();
    scratch.surv_flags.resize(n_cands, 1u8);
    if exact_cold.enabled && n_cands > 0 {
        let abs_max_ro: &[f64] = &abs_max[..p];
        let cands_ro: &[(u32, u32)] = &scratch.cands;
        let (nt, chunk) = resolve_parallel_batch_plan(n_cands, box_threads);
        if nt <= 1 || n_cands < 1024 {
            for (idx, &(_, r_u32)) in cands_ro.iter().enumerate() {
                if !exact_hrep_box_passes(
                    exact_cold,
                    r_u32 as usize,
                    lo,
                    hi,
                    abs_max_ro,
                    tol_eff_hi,
                ) {
                    scratch.surv_flags[idx] = 0;
                }
            }
        } else {
            let mut tasks = Vec::with_capacity(nt);
            let mut rem = scratch.surv_flags.as_mut_slice();
            let mut base = 0usize;
            while base < n_cands {
                let take = chunk.min(n_cands - base);
                let (hd, tl) = rem.split_at_mut(take);
                tasks.push((base, hd));
                rem = tl;
                base += take;
            }
            run_scoped_batch(tasks, |(start, dst)| {
                for (local, slot) in dst.iter_mut().enumerate() {
                    let r = cands_ro[start + local].1 as usize;
                    if !exact_hrep_box_passes(exact_cold, r, lo, hi, abs_max_ro, tol_eff_hi) {
                        *slot = 0;
                    }
                }
            });
        }
    }

    let mut best_nodes = root_node_cnt + scratch.vis_nodes.len();
    let mut best_leaves = root_leaf_cnt + scratch.vis_leaves.len();
    let mut best_cands = n_cands;
    let mut best_surv = 0usize;
    let mut best_flops = 0u64;
    for (idx, &(_, r_u32)) in scratch.cands.iter().enumerate() {
        if scratch.surv_flags[idx] != 0 {
            best_surv += 1;
            let vf = reg_verify_flops
                .get(r_u32 as usize)
                .copied()
                .unwrap_or(fallback_verify_flops);
            best_flops = best_flops.saturating_add(vf);
        }
    }

    // Pass 3a: strictly monotone 1D k-DOP sweep-line piercing bound on `bvh_nodes` and `bvh_leaves`.
    let node_child_range =
        |pn: u32, ps: u8, d: usize, w_lo: usize, w_hi: usize| -> (usize, usize) {
            match bvh.qmode {
                BvhQuant::I16 => {
                    let (bl, bh) = node_child_i16_dir_bounds(bvh, pn, ps, d);
                    clamp_to_window(i16_to_sweep_bin(bl), i16_to_sweep_bin(bh), w_lo, w_hi)
                }
                BvhQuant::U8Cw => {
                    let (bl, bh, pl, pi) = node_child_u8_dir_bounds(bvh, pn, ps, d);
                    u8_dir_to_sweep_range(grid, d, bl, bh, pl, pi, w_lo, w_hi)
                }
            }
        };
    if scratch.vis_nodes.len() > 1 || scratch.vis_leaves.len() > 1 {
        let mut cell_bi_lo = [0usize; MAX_KDOP_K];
        let mut cell_bi_hi = [SWEEP_BINS - 1; MAX_KDOP_K];
        if bvh.qmode == BvhQuant::U8Cw {
            for d in 0..kp {
                let (bl, bh) = grid.y_interval_to_bins(d, cell_y_lo[d], cell_y_hi[d]);
                cell_bi_lo[d] = bl;
                cell_bi_hi[d] = bh;
            }
        }
        for d in 0..kp {
            let (w_lo, w_hi) = match bvh.qmode {
                BvhQuant::I16 => {
                    if cell_qy_lo[d] > cell_qy_hi[d] {
                        continue;
                    }
                    (
                        i16_to_sweep_bin(cell_qy_lo[d]),
                        i16_to_sweep_bin(cell_qy_hi[d]),
                    )
                }
                BvhQuant::U8Cw => (cell_bi_lo[d], cell_bi_hi[d]),
            };
            let span = w_hi - w_lo + 1;
            if scratch.diff_cnt.len() < span + 1 {
                scratch.diff_cnt.resize(span + 1, 0);
            }
            if scratch.diff_surv.len() < span + 1 {
                scratch.diff_surv.resize(span + 1, 0);
            }
            scratch.diff_cnt[..=span].fill(0);
            scratch.diff_surv[..=span].fill(0);

            for &(pn, ps) in &scratch.vis_nodes {
                let (l, r) = node_child_range(pn, ps, d, w_lo, w_hi);
                scratch.diff_cnt[l] += 1;
                scratch.diff_cnt[r + 1] -= 1;
            }
            for &(pn, ps) in &scratch.vis_leaves {
                let (l, r) = node_child_range(pn, ps, d, w_lo, w_hi);
                scratch.diff_surv[l] += 1;
                scratch.diff_surv[r + 1] -= 1;
            }

            let (mut cur_n, mut max_n, mut cur_l, mut max_l) = (0i64, 0i64, 0i64, 0i64);
            for b in 0..span {
                cur_n += scratch.diff_cnt[b];
                max_n = max_n.max(cur_n);
                cur_l += scratch.diff_surv[b];
                max_l = max_l.max(cur_l);
            }
            best_nodes = best_nodes.min(root_node_cnt + max_n.max(0) as usize);
            best_leaves = best_leaves.min(root_leaf_cnt + max_l.max(0) as usize);
        }
    }

    // Pass 3b: strictly monotone 1D k-DOP sweep-line piercing bound on `bvh_cands`,
    // `exact_hrep_survivors`, and `exact_survivor_flops`.
    if n_cands > 1 {
        let sweep_dirs = match bvh.leaf_filter {
            BvhLeafFilter::I16Global | BvhLeafFilter::U8Local => lkp,
            BvhLeafFilter::None => kp,
        };
        let sweep_one_dir = |d: usize,
                             diff_c: &mut Vec<i64>,
                             diff_s: &mut Vec<i64>,
                             diff_f: &mut Vec<i128>|
         -> Option<(usize, usize, u64)> {
            let (w_lo, w_hi) = match bvh.leaf_filter {
                BvhLeafFilter::I16Global | BvhLeafFilter::None
                    if bvh.leaf_filter == BvhLeafFilter::I16Global
                        || bvh.qmode == BvhQuant::I16 =>
                {
                    if cell_qy_lo[d] > cell_qy_hi[d] {
                        return None;
                    }
                    (
                        i16_to_sweep_bin(cell_qy_lo[d]),
                        i16_to_sweep_bin(cell_qy_hi[d]),
                    )
                }
                _ => grid.y_interval_to_bins(d, cell_y_lo[d], cell_y_hi[d]),
            };
            let span = w_hi - w_lo + 1;
            if diff_c.len() < span + 1 {
                diff_c.resize(span + 1, 0);
            }
            if diff_s.len() < span + 1 {
                diff_s.resize(span + 1, 0);
            }
            if diff_f.len() < span + 1 {
                diff_f.resize(span + 1, 0);
            }
            diff_c[..=span].fill(0);
            diff_s[..=span].fill(0);
            diff_f[..=span].fill(0);

            match bvh.leaf_filter {
                BvhLeafFilter::I16Global => {
                    for (idx, &(li_u32, r_u32)) in scratch.cands.iter().enumerate() {
                        let li = li_u32 as usize;
                        let b = &bvh.leaf_i16_bounds[li * 2 * lkp..(li + 1) * 2 * lkp];
                        let (bl, bh) = kdop_i16_dir_bounds(b, lkp, d);
                        let (l, r) =
                            clamp_to_window(i16_to_sweep_bin(bl), i16_to_sweep_bin(bh), w_lo, w_hi);
                        diff_c[l] += 1;
                        diff_c[r + 1] -= 1;
                        if scratch.surv_flags[idx] != 0 {
                            diff_s[l] += 1;
                            diff_s[r + 1] -= 1;
                            let vf = reg_verify_flops
                                .get(r_u32 as usize)
                                .copied()
                                .unwrap_or(fallback_verify_flops)
                                as i128;
                            diff_f[l] += vf;
                            diff_f[r + 1] -= vf;
                        }
                    }
                }
                BvhLeafFilter::U8Local => {
                    for sp in &scratch.leaf_spans {
                        let lm = bvh.leaf_meta[sp.leaf_id as usize];
                        let pl = bvh.leaf_plo_pinv[lm.plo_off as usize + d];
                        let pi = bvh.leaf_plo_pinv[lm.plo_off as usize + lkp + d];
                        let pl64 = pl as f64;
                        let inv_pi64 = if pi.is_finite() && pi > 0.0 && pl.is_finite() {
                            1.0 / (pi as f64)
                        } else {
                            0.0
                        };
                        for idx in (sp.cand_start as usize)..(sp.cand_end as usize) {
                            let (li_u32, r_u32) = scratch.cands[idx];
                            let li = li_u32 as usize;
                            let b = &bvh.leaf_u8_bounds[li * 2 * lkp..(li + 1) * 2 * lkp];
                            let (bl, bh) = kdop_u8_dir_bounds(b, lkp, d);
                            let (l, r) = u8_dir_to_sweep_range_pre(
                                grid, d, bl, bh, pl64, inv_pi64, w_lo, w_hi,
                            );
                            diff_c[l] += 1;
                            diff_c[r + 1] -= 1;
                            if scratch.surv_flags[idx] != 0 {
                                diff_s[l] += 1;
                                diff_s[r + 1] -= 1;
                                let vf = reg_verify_flops
                                    .get(r_u32 as usize)
                                    .copied()
                                    .unwrap_or(fallback_verify_flops)
                                    as i128;
                                diff_f[l] += vf;
                                diff_f[r + 1] -= vf;
                            }
                        }
                    }
                }
                BvhLeafFilter::None => {
                    for sp in &scratch.leaf_spans {
                        let (l, r) = if sp.parent_node == u32::MAX {
                            (0, span - 1)
                        } else {
                            node_child_range(sp.parent_node, sp.parent_slot, d, w_lo, w_hi)
                        };
                        let cnt_span = i64::from(sp.cand_end - sp.cand_start);
                        let mut surv_span = 0i64;
                        let mut flops_span = 0i128;
                        for idx in (sp.cand_start as usize)..(sp.cand_end as usize) {
                            if scratch.surv_flags[idx] != 0 {
                                surv_span += 1;
                                let r_u32 = scratch.cands[idx].1;
                                flops_span += reg_verify_flops
                                    .get(r_u32 as usize)
                                    .copied()
                                    .unwrap_or(fallback_verify_flops)
                                    as i128;
                            }
                        }
                        diff_c[l] += cnt_span;
                        diff_c[r + 1] -= cnt_span;
                        if surv_span > 0 {
                            diff_s[l] += surv_span;
                            diff_s[r + 1] -= surv_span;
                            diff_f[l] += flops_span;
                            diff_f[r + 1] -= flops_span;
                        }
                    }
                }
            }

            let (mut cur_c, mut max_c) = (0i64, 0i64);
            let (mut cur_s, mut max_s) = (0i64, 0i64);
            let (mut cur_f, mut max_f) = (0i128, 0i128);
            for b in 0..span {
                cur_c += diff_c[b];
                max_c = max_c.max(cur_c);
                cur_s += diff_s[b];
                max_s = max_s.max(cur_s);
                cur_f += diff_f[b];
                max_f = max_f.max(cur_f);
            }
            Some((
                max_c.max(0) as usize,
                max_s.max(0) as usize,
                max_f.clamp(0, u64::MAX as i128) as u64,
            ))
        };

        if n_cands >= 4096 && box_threads > 1 && sweep_dirs > 1 {
            let mut dir_out = vec![None; sweep_dirs];
            let nt = box_threads.min(sweep_dirs);
            let chunk = sweep_dirs.div_ceil(nt);
            let mut tasks = Vec::with_capacity(nt);
            let mut rem = dir_out.as_mut_slice();
            let mut d0 = 0usize;
            while d0 < sweep_dirs {
                let take = chunk.min(sweep_dirs - d0);
                let (hd, tl) = rem.split_at_mut(take);
                tasks.push((d0, hd));
                rem = tl;
                d0 += take;
            }
            run_scoped_batch(tasks, |(base_d, dst)| {
                let mut dc = Vec::new();
                let mut ds = Vec::new();
                let mut df = Vec::new();
                for (local, slot) in dst.iter_mut().enumerate() {
                    *slot = sweep_one_dir(base_d + local, &mut dc, &mut ds, &mut df);
                }
            });
            for res in dir_out.into_iter().flatten() {
                best_cands = best_cands.min(res.0);
                best_surv = best_surv.min(res.1);
                best_flops = best_flops.min(res.2);
            }
        } else {
            let mut dc = std::mem::take(&mut scratch.diff_cnt);
            let mut ds = std::mem::take(&mut scratch.diff_surv);
            let mut df = std::mem::take(&mut scratch.diff_flops);
            for d in 0..sweep_dirs {
                if let Some((mc, ms, mf)) = sweep_one_dir(d, &mut dc, &mut ds, &mut df) {
                    best_cands = best_cands.min(mc);
                    best_surv = best_surv.min(ms);
                    best_flops = best_flops.min(mf);
                }
            }
            scratch.diff_cnt = dc;
            scratch.diff_surv = ds;
            scratch.diff_flops = df;
        }
    }

    (
        BvhPointTrace {
            bvh_nodes: best_nodes,
            bvh_leaves: best_leaves,
            bvh_cands: best_cands,
            exact_hrep_survivors: best_surv,
        },
        best_flops,
    )
}

/// Trace exact full-traversal Tier-2 BVH + `ExactColdHrepF64` counts for a single normalized point
/// `q_hat` (using `tier`), without early exit on region hit.
pub fn trace_bvh_point(index: &ExactSearchIndex, q_hat: &[f64], tier: CpuTier) -> BvhPointTrace {
    let mut stack = Vec::with_capacity(128);
    trace_bvh_point_with_stack_flops(index, q_hat, tier, None, 0, &mut stack).0
}

fn trace_bvh_point_with_stack_flops(
    index: &ExactSearchIndex,
    q_hat: &[f64],
    tier: CpuTier,
    reg_verify_flops: Option<&[u64]>,
    fallback_verify_flops: u64,
    stack: &mut Vec<u32>,
) -> (BvhPointTrace, u64) {
    let Some(bvh) = index.kdop_bvh() else {
        return (BvhPointTrace::default(), 0);
    };
    if bvh.root == EMPTY_CHILD || q_hat.len() < bvh.p {
        return (BvhPointTrace::default(), 0);
    }
    if q_hat[..bvh.p].iter().any(|v| !v.is_finite()) {
        return (BvhPointTrace::default(), 0);
    }
    let tier = CpuTier::clamp_to_native(tier, CpuTier::active());

    let mut y64 = [0.0f64; MAX_KDOP_K];
    let mut qy = [0i16; MAX_KDOP_K];
    bvh.root_project(&q_hat[..bvh.p], &mut y64, &mut qy, tier);

    let exact_cold = index.exact_cold_hrep_f64();
    let q_l1: f64 = if exact_cold.enabled {
        q_hat[..bvh.p].iter().map(|v| v.abs()).sum()
    } else {
        0.0
    };

    stack.clear();
    stack.push(bvh.root);
    let mut hit_ch = [0u32; BVH_FANOUT];
    let mut hit_pen = [0i32; BVH_FANOUT];
    let mut pass_reg = [0u32; 64];
    let mut pass_li = [0u32; 64];

    let mut bvh_nodes = 0usize;
    let mut bvh_leaves = 0usize;
    let mut bvh_cands = 0usize;
    let mut exact_hrep_survivors = 0usize;
    let mut exact_survivor_flops = 0u64;

    while let Some(u) = stack.pop() {
        if is_leaf_handle(u) {
            bvh_leaves += 1;
            let npass = bvh.filter_leaf(u, &y64, &qy, &mut pass_reg, &mut pass_li, tier);
            bvh_cands += npass;
            for &r_u32 in &pass_reg[..npass] {
                let r = r_u32 as usize;
                if !exact_cold.enabled || exact_cold.pass_region(r, &q_hat[..bvh.p], q_l1) {
                    exact_hrep_survivors += 1;
                    if let Some(rvf) = reg_verify_flops {
                        exact_survivor_flops = exact_survivor_flops
                            .saturating_add(rvf.get(r).copied().unwrap_or(fallback_verify_flops));
                    }
                }
            }
            continue;
        }
        bvh_nodes += 1;
        let nhit = bvh.test_node_with_qhat(
            u as usize,
            &q_hat[..bvh.p],
            &y64,
            &qy,
            &mut hit_ch,
            &mut hit_pen,
            tier,
        );
        for &ch in &hit_ch[..nhit] {
            stack.push(ch);
        }
    }

    (
        BvhPointTrace {
            bvh_nodes,
            bvh_leaves,
            bvh_cands,
            exact_hrep_survivors,
        },
        exact_survivor_flops,
    )
}

#[inline]
fn box_offsets(cell_id: u64, p: usize) -> (usize, usize) {
    let base = (cell_id as usize) * (2 * p);
    (base, base + p)
}

/// Certify universal static WCET upper bounds ($\forall \theta \in \Theta$) for `index`
/// using deterministic best-first spatial Branch-and-Bound with up to `max_splits` cell bisections.
pub fn certify_static_wcet(index: &ExactSearchIndex, max_splits: usize) -> CertifiedStaticWcet {
    let dom = index.domain();
    let p = dom.p;
    let mode = index.mode();
    let (cert_max_supernode_hops, cert_max_t1_cands) = compute_tier1_static_bounds(index);
    let (cert_max_ohdd_depth, cert_max_ohdd_leaf_regions) = index
        .tondel_ohdd()
        .map_or((0, 0), |o| (o.stats.max_depth, o.stats.max_leaf_size));
    let reg_verify_flops = certify_active_sets_offline(index);
    let flops_model = FlopsModel::from_index_with_reg_flops(
        index,
        cert_max_supernode_hops,
        cert_max_t1_cands,
        &reg_verify_flops,
    );

    if p == 0 {
        return CertifiedStaticWcet {
            mode,
            max_splits_budget: max_splits,
            splits_done: 0,
            active_cells: 0,
            cert_max_supernode_hops,
            cert_max_t1_cands,
            cert_max_bvh_nodes: 0,
            cert_max_bvh_leaves: 0,
            cert_max_bvh_cands: 0,
            cert_max_exact_hrep_survivors: 0,
            cert_max_ohdd_depth,
            cert_max_ohdd_leaf_regions,
            cert_max_total_flops: flops_model.eval_with_survivor_flops(0, 0, 0, 0),
            witness_q_hat: Vec::new(),
            witness_bvh_nodes: 0,
            witness_bvh_leaves: 0,
            witness_bvh_cands: 0,
            witness_hrep_survivors: 0,
        };
    }

    // Build outward-rounded root cell C_0 covering every `q_hat` accepted by `dom.is_in_domain`.
    let tol_pos = index.tol().max(0.0);
    let mut root_lo = vec![0.0f64; p];
    let mut root_hi = vec![0.0f64; p];
    for j in 0..p {
        let lo_from_pad = (dom.dom_lo_pad[j] - dom.theta_center[j]) * dom.inv_scale[j];
        let hi_from_pad = (dom.dom_hi_pad[j] - dom.theta_center[j]) * dom.inv_scale[j];
        let mut q_lo = dom.dom_norm_lo[j] - tol_pos;
        let mut q_hi = dom.dom_norm_hi[j] + tol_pos;
        if lo_from_pad.is_finite() {
            q_lo = q_lo.min(lo_from_pad);
        }
        if hi_from_pad.is_finite() {
            q_hi = q_hi.max(hi_from_pad);
        }
        if !(q_lo.is_finite() && q_hi.is_finite() && q_lo <= q_hi) {
            q_lo = -1.0;
            q_hi = 1.0;
        }
        let pad = 16.0 * f64::EPSILON * (1.0 + q_lo.abs().max(q_hi.abs()));
        root_lo[j] = q_lo - pad;
        root_hi[j] = q_hi + pad;
    }

    let Some(bvh) = index.kdop_bvh().filter(|b| b.root != EMPTY_CHILD) else {
        let witness_q_hat: Vec<f64> = (0..p).map(|j| 0.5 * (root_lo[j] + root_hi[j])).collect();
        return CertifiedStaticWcet {
            mode,
            max_splits_budget: max_splits,
            splits_done: 0,
            active_cells: 1,
            cert_max_supernode_hops,
            cert_max_t1_cands,
            cert_max_bvh_nodes: 0,
            cert_max_bvh_leaves: 0,
            cert_max_bvh_cands: 0,
            cert_max_exact_hrep_survivors: 0,
            cert_max_ohdd_depth,
            cert_max_ohdd_leaf_regions,
            cert_max_total_flops: flops_model.eval_with_survivor_flops(0, 0, 0, 0),
            witness_q_hat,
            witness_bvh_nodes: 0,
            witness_bvh_leaves: 0,
            witness_bvh_cands: 0,
            witness_hrep_survivors: 0,
        };
    };

    let reserve_cells = max_splits.min(65_536).saturating_mul(2).saturating_add(1);
    let mut box_pool: Vec<f64> = Vec::with_capacity(reserve_cells.saturating_mul(2 * p));
    let mut heap: BinaryHeap<CellEntry> = BinaryHeap::with_capacity(max_splits.min(65_536) + 2);
    let mut trace_stack: Vec<u32> = Vec::with_capacity(256);
    let mut box_scratch = BvhBoxScratch::new();
    let sweep_grid = RootSweepGrid::from_root(bvh, &root_lo, &root_hi);
    let box_threads = std::thread::available_parallelism()
        .map_or(1, |c| c.get())
        .min(8);
    let mut th_lo = vec![0.0f64; p];
    let mut th_hi = vec![0.0f64; p];

    let mut next_cell_id = 0u64;
    if !box_is_infeasible_polytope(dom, tol_pos, &root_lo, &root_hi, &mut th_lo, &mut th_hi) {
        let (m0, sflops0) = eval_bvh_box(
            bvh,
            index.exact_cold_hrep_f64(),
            &reg_verify_flops,
            flops_model.flops_per_exact_survivor,
            &sweep_grid,
            &root_lo,
            &root_hi,
            box_threads,
            &mut box_scratch,
        );
        box_pool.extend_from_slice(&root_lo);
        box_pool.extend_from_slice(&root_hi);
        let tf = flops_model.eval_with_survivor_flops(
            m0.bvh_nodes,
            m0.bvh_leaves,
            m0.bvh_cands,
            sflops0,
        );
        heap.push(CellEntry {
            total_flops: tf,
            bvh_nodes: m0.bvh_nodes,
            bvh_cands: m0.bvh_cands,
            cell_id: next_cell_id,
            bvh_leaves: m0.bvh_leaves,
            exact_survivors: m0.exact_hrep_survivors,
            exact_survivor_flops: sflops0,
        });
        next_cell_id += 1;
    }

    let mut splits_done = 0usize;
    let mut parent_lo = vec![0.0f64; p];
    let mut parent_hi = vec![0.0f64; p];
    let mut child_lo = vec![0.0f64; p];
    let mut child_hi = vec![0.0f64; p];
    let mut center_buf = vec![0.0f64; p];

    while splits_done < max_splits {
        let Some(top) = heap.peek().copied() else {
            break;
        };
        let (lo_off, hi_off) = box_offsets(top.cell_id, p);
        let mut best_axis = 0usize;
        let mut best_width = -1.0f64;
        for j in 0..p {
            let w = box_pool[hi_off + j] - box_pool[lo_off + j];
            if w > best_width {
                best_width = w;
                best_axis = j;
            }
        }
        if !(best_width >= 1e-12 && best_width.is_finite()) {
            break;
        }

        // Provable global optimality check: if the feasible center of the worst surviving cell
        // already matches its upper bound on every metric, no further split can tighten it!
        for j in 0..p {
            center_buf[j] = 0.5 * (box_pool[lo_off + j] + box_pool[hi_off + j]);
        }
        if point_in_domain_qhat(dom, tol_pos, &center_buf) {
            let (wt, w_sflops) = trace_bvh_point_with_stack_flops(
                index,
                &center_buf,
                CpuTier::Scalar,
                Some(&reg_verify_flops),
                flops_model.flops_per_exact_survivor,
                &mut trace_stack,
            );
            let w_flops = flops_model.eval_with_survivor_flops(
                wt.bvh_nodes,
                wt.bvh_leaves,
                wt.bvh_cands,
                w_sflops,
            );
            if w_flops >= top.total_flops
                && wt.bvh_nodes >= top.bvh_nodes
                && wt.bvh_leaves >= top.bvh_leaves
                && wt.bvh_cands >= top.bvh_cands
                && wt.exact_hrep_survivors >= top.exact_survivors
                && w_sflops >= top.exact_survivor_flops
            {
                break;
            }
        }

        let _ = heap.pop();
        let mid = 0.5 * (box_pool[lo_off + best_axis] + box_pool[hi_off + best_axis]);
        if !(mid > box_pool[lo_off + best_axis] && mid < box_pool[hi_off + best_axis]) {
            heap.push(top);
            break;
        }

        parent_lo.copy_from_slice(&box_pool[lo_off..lo_off + p]);
        parent_hi.copy_from_slice(&box_pool[hi_off..hi_off + p]);
        splits_done += 1;

        for side in 0..2usize {
            child_lo.copy_from_slice(&parent_lo);
            child_hi.copy_from_slice(&parent_hi);
            if side == 0 {
                child_hi[best_axis] = mid;
            } else {
                child_lo[best_axis] = mid;
            }
            if box_is_infeasible_polytope(
                dom, tol_pos, &child_lo, &child_hi, &mut th_lo, &mut th_hi,
            ) {
                continue;
            }
            let (metrics, sflops) = eval_bvh_box(
                bvh,
                index.exact_cold_hrep_f64(),
                &reg_verify_flops,
                flops_model.flops_per_exact_survivor,
                &sweep_grid,
                &child_lo,
                &child_hi,
                box_threads,
                &mut box_scratch,
            );
            let cid = next_cell_id;
            next_cell_id += 1;
            box_pool.extend_from_slice(&child_lo);
            box_pool.extend_from_slice(&child_hi);
            let tf = flops_model.eval_with_survivor_flops(
                metrics.bvh_nodes,
                metrics.bvh_leaves,
                metrics.bvh_cands,
                sflops,
            );
            heap.push(CellEntry {
                total_flops: tf,
                bvh_nodes: metrics.bvh_nodes,
                bvh_cands: metrics.bvh_cands,
                cell_id: cid,
                bvh_leaves: metrics.bvh_leaves,
                exact_survivors: metrics.exact_hrep_survivors,
                exact_survivor_flops: sflops,
            });
        }
    }

    let active_cells = heap.len();
    if active_cells == 0 {
        let witness_q_hat: Vec<f64> = (0..p).map(|j| 0.5 * (root_lo[j] + root_hi[j])).collect();
        return CertifiedStaticWcet {
            mode,
            max_splits_budget: max_splits,
            splits_done,
            active_cells: 0,
            cert_max_supernode_hops,
            cert_max_t1_cands,
            cert_max_bvh_nodes: 0,
            cert_max_bvh_leaves: 0,
            cert_max_bvh_cands: 0,
            cert_max_exact_hrep_survivors: 0,
            cert_max_ohdd_depth,
            cert_max_ohdd_leaf_regions,
            cert_max_total_flops: flops_model.eval_with_survivor_flops(0, 0, 0, 0),
            witness_q_hat,
            witness_bvh_nodes: 0,
            witness_bvh_leaves: 0,
            witness_bvh_cands: 0,
            witness_hrep_survivors: 0,
        };
    }

    let mut cert_max_bvh_nodes = 0usize;
    let mut cert_max_bvh_leaves = 0usize;
    let mut cert_max_bvh_cands = 0usize;
    let mut cert_max_exact_hrep_survivors = 0usize;
    let mut cert_max_total_flops = 0u64;
    for cell in heap.iter() {
        cert_max_bvh_nodes = cert_max_bvh_nodes.max(cell.bvh_nodes);
        cert_max_bvh_leaves = cert_max_bvh_leaves.max(cell.bvh_leaves);
        cert_max_bvh_cands = cert_max_bvh_cands.max(cell.bvh_cands);
        cert_max_exact_hrep_survivors = cert_max_exact_hrep_survivors.max(cell.exact_survivors);
        cert_max_total_flops = cert_max_total_flops.max(cell.total_flops);
    }

    let worst = *heap.peek().expect("non-empty active cover");
    let (lo_off, hi_off) = box_offsets(worst.cell_id, p);
    let witness_q_hat: Vec<f64> = (0..p)
        .map(|j| 0.5 * (box_pool[lo_off + j] + box_pool[hi_off + j]))
        .collect();
    let (wt, _) = trace_bvh_point_with_stack_flops(
        index,
        &witness_q_hat,
        CpuTier::Scalar,
        None,
        0,
        &mut trace_stack,
    );

    CertifiedStaticWcet {
        mode,
        max_splits_budget: max_splits,
        splits_done,
        active_cells,
        cert_max_supernode_hops,
        cert_max_t1_cands,
        cert_max_bvh_nodes,
        cert_max_bvh_leaves,
        cert_max_bvh_cands,
        cert_max_exact_hrep_survivors,
        cert_max_ohdd_depth,
        cert_max_ohdd_leaf_regions,
        cert_max_total_flops,
        witness_q_hat,
        witness_bvh_nodes: wt.bvh_nodes,
        witness_bvh_leaves: wt.bvh_leaves,
        witness_bvh_cands: wt.bvh_cands,
        witness_hrep_survivors: wt.exact_hrep_survivors,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::preprocess::{banach_certify_lu_ir, PreprocessedPartition, QueryKktCache};
    use crate::index::{IndexBuildConfig, IndexMode};
    use empqp_core::types::{
        ExplicitSolution, MpqpRaw, ProblemClass, RegionFlags, SolveDiagnostics, SolveStatus,
    };

    /// Build a multi-region 2D grid partition (`side x side` regions in `[-1, 1]^2`) with optional
    /// polyhedral domain cuts `ath * theta <= bth`.
    fn make_grid_partition(
        side: usize,
        poly_cuts: Option<(Vec<f64>, Vec<f64>)>,
    ) -> (MpqpRaw, ExplicitSolution) {
        let p = 2usize;
        let n = 2usize;
        let m = 4usize;
        let nr = side * side;
        let (k_th, ath, bth) = match poly_cuts {
            Some((a, b)) => (b.len(), a, b),
            None => (0, Vec::new(), Vec::new()),
        };
        let raw = MpqpRaw {
            n,
            m,
            p,
            k_th,
            n_eq: 0,
            flags: 0,
            h: vec![1.0, 0.0, 0.0, 1.0],
            f: vec![0.0, 0.0],
            f_th: vec![-1.0, 0.0, 0.0, -1.0],
            a: vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
            b: vec![0.5, 0.5, 0.5, 0.5],
            b_th: vec![0.0; m * p],
            thmin: vec![-1.0, -1.0],
            thmax: vec![1.0, 1.0],
            ath,
            bth,
            eq: Vec::new(),
            meta_json: String::new(),
        };

        let mut hs_offsets = vec![0u64];
        let mut a_reg = Vec::new();
        let mut b_reg = Vec::new();
        let mut cheb_centers = Vec::new();
        let mut cheb_radii = Vec::new();
        let mut active_offsets = vec![0u64];
        let mut f_z = Vec::new();
        let mut g_z = Vec::new();
        let step = 2.0 / (side as f64);

        for ix in 0..side {
            let lx = -1.0 + (ix as f64) * step;
            let hx = -1.0 + ((ix + 1) as f64) * step;
            for iy in 0..side {
                let ly = -1.0 + (iy as f64) * step;
                let hy = -1.0 + ((iy + 1) as f64) * step;
                a_reg.extend_from_slice(&[1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0]);
                b_reg.extend_from_slice(&[hx, -lx, hy, -ly]);
                hs_offsets.push(b_reg.len() as u64);
                cheb_centers.extend_from_slice(&[0.5 * (lx + hx), 0.5 * (ly + hy)]);
                cheb_radii.push(0.5 * step);
                active_offsets.push(0u64);
                f_z.extend_from_slice(&[1.0, 0.0, 0.0, 1.0]);
                g_z.extend_from_slice(&[0.0, 0.0]);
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
        (raw, sol)
    }

    /// Build a 3D multi-region partition (`side^3` tilted/overlapping-AABB cells in `[-1, 1]^3`)
    /// with 100+ regions to trigger SuperTree, AntipodalKmeans k-DOP, and multi-level 8-way BVH.
    fn make_3d_partition(side: usize) -> ExplicitSolution {
        let p = 3usize;
        let n = 1usize;
        let nr = side * side * side;
        let mut hs_offsets = vec![0u64];
        let mut a_reg = Vec::new();
        let mut b_reg = Vec::new();
        let mut cheb_centers = Vec::new();
        let mut cheb_radii = Vec::new();
        let mut active_offsets = vec![0u64];
        let mut f_z = Vec::new();
        let mut g_z = Vec::new();
        let step = 2.0 / (side as f64);

        for ix in 0..side {
            let lx = -1.0 + (ix as f64) * step;
            let hx = -1.0 + ((ix + 1) as f64) * step;
            for iy in 0..side {
                let ly = -1.0 + (iy as f64) * step;
                let hy = -1.0 + ((iy + 1) as f64) * step;
                for iz in 0..side {
                    let lz = -1.0 + (iz as f64) * step;
                    let hz = -1.0 + ((iz + 1) as f64) * step;
                    // Axis box + 2 mild oblique chamfer planes so AntipodalKmeans learns non-axis dirs.
                    let cx = 0.5 * (lx + hx);
                    let cy = 0.5 * (ly + hy);
                    let cz = 0.5 * (lz + hz);
                    let r_ob = 0.9 * step;
                    let inv_s2 = core::f64::consts::FRAC_1_SQRT_2;
                    a_reg.extend_from_slice(&[
                        1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0,
                        1.0, 0.0, 0.0, -1.0, inv_s2, inv_s2, 0.0, -inv_s2, -inv_s2, 0.0,
                    ]);
                    b_reg.extend_from_slice(&[
                        hx,
                        -lx,
                        hy,
                        -ly,
                        hz,
                        -lz,
                        inv_s2 * (cx + cy) + r_ob,
                        -inv_s2 * (cx + cy) + r_ob,
                    ]);
                    hs_offsets.push(b_reg.len() as u64);
                    cheb_centers.extend_from_slice(&[cx, cy, cz]);
                    cheb_radii.push(0.4 * step);
                    active_offsets.push(0u64);
                    f_z.extend_from_slice(&[0.0, 0.0, 0.0]);
                    g_z.push(((ix * side + iy) * side + iz + 1) as f64);
                }
            }
        }
        ExplicitSolution {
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
            region_flags: vec![RegionFlags::empty().bits(); nr],
            active_offsets,
            active_indices: Vec::new(),
            f_z,
            g_z,
            aux: None,
            diagnostics: SolveDiagnostics::default(),
        }
    }

    fn assert_universal_domination(
        index: &ExactSearchIndex,
        cert: &CertifiedStaticWcet,
        n_samples: usize,
    ) {
        let dom = index.domain();
        let p = dom.p;
        // Witness itself must satisfy lower_bound <= upper_bound.
        assert!(cert.witness_bvh_nodes <= cert.cert_max_bvh_nodes);
        assert!(cert.witness_bvh_leaves <= cert.cert_max_bvh_leaves);
        assert!(cert.witness_bvh_cands <= cert.cert_max_bvh_cands);
        assert!(cert.witness_hrep_survivors <= cert.cert_max_exact_hrep_survivors);
        assert!(cert.cert_max_exact_hrep_survivors <= cert.cert_max_bvh_cands);

        // Deterministic sample points: vertices + edge midpoints + boundary epsilons + Halton/LCG interior.
        let mut pts: Vec<Vec<f64>> = Vec::with_capacity(n_samples + 128);
        // All 2^p domain corners (for p <= 5).
        if p <= 5 {
            for mask in 0..(1usize << p) {
                let mut q = vec![0.0; p];
                for j in 0..p {
                    q[j] = if (mask & (1 << j)) != 0 {
                        dom.dom_norm_hi[j]
                    } else {
                        dom.dom_norm_lo[j]
                    };
                }
                pts.push(q);
            }
        }
        // Boundary + interior grid intersections & adversarial points.
        let mut rng = 0xD1B5_4A32_D192_ED03u64;
        let mut next_u = || -> f64 {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((rng >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
        };
        for i in 0..n_samples {
            let mut q = vec![0.0; p];
            for j in 0..p {
                let lo = dom.dom_norm_lo[j];
                let hi = dom.dom_norm_hi[j];
                let u = if i % 10 == 0 {
                    // Adversarial snap near shared grid lines (-1, -0.5, 0, 0.5, 1) +/- 1e-9.
                    let snap = ((next_u() * 10.0).floor() / 10.0).clamp(0.0, 1.0);
                    (snap + (next_u() - 0.5) * 1e-8).clamp(0.0, 1.0)
                } else {
                    next_u()
                };
                q[j] = lo + u * (hi - lo);
            }
            pts.push(q);
        }

        let tiers = [CpuTier::Scalar, CpuTier::active()];
        let mut checked = 0usize;
        for q in &pts {
            if !point_in_domain_qhat(dom, index.tol(), q) {
                continue;
            }
            checked += 1;
            for tier in tiers {
                let tr = trace_bvh_point(index, q, tier);
                assert!(
                    tr.bvh_nodes <= cert.cert_max_bvh_nodes,
                    "SOUNDNESS VIOLATION nodes: actual={} > cert={} at q={q:?} tier={tier:?}",
                    tr.bvh_nodes,
                    cert.cert_max_bvh_nodes
                );
                assert!(
                    tr.bvh_leaves <= cert.cert_max_bvh_leaves,
                    "SOUNDNESS VIOLATION leaves: actual={} > cert={} at q={q:?} tier={tier:?}",
                    tr.bvh_leaves,
                    cert.cert_max_bvh_leaves
                );
                assert!(
                    tr.bvh_cands <= cert.cert_max_bvh_cands,
                    "SOUNDNESS VIOLATION cands: actual={} > cert={} at q={q:?} tier={tier:?}",
                    tr.bvh_cands,
                    cert.cert_max_bvh_cands
                );
                assert!(
                    tr.exact_hrep_survivors <= cert.cert_max_exact_hrep_survivors,
                    "SOUNDNESS VIOLATION survivors: actual={} > cert={} at q={q:?} tier={tier:?}",
                    tr.exact_hrep_survivors,
                    cert.cert_max_exact_hrep_survivors
                );
            }
        }
        assert!(checked > 0, "must check at least one in-domain point");
    }

    #[test]
    fn test_wcet_cert_universal_domination_all_modes() {
        let sol3 = make_3d_partition(5); // 125 CRs => triggers SuperTree + 16/32-DOP BVH!
        for mode in [
            IndexMode::ParetoSlim,
            IndexMode::MaxSpeed,
            IndexMode::UltraSlim,
            IndexMode::TondelOhdd,
        ] {
            let mut cfg = IndexBuildConfig::for_mode(mode);
            cfg.hot_k = Some(32);
            cfg.n_offline_probes = 4_096;
            cfg.threads = 1;
            let idx = ExactSearchIndex::build(&sol3, None, &cfg).expect("build index");
            let cert = idx.certify_static_wcet(256);

            assert_eq!(cert.mode, mode);
            assert_eq!(cert.max_splits_budget, 256);
            assert!(cert.active_cells >= 1);
            assert!(cert.cert_max_total_flops > 0);
            if mode == IndexMode::TondelOhdd {
                assert!(cert.cert_max_ohdd_depth > 0);
                assert!(cert.cert_max_ohdd_leaf_regions > 0);
                assert_eq!(cert.cert_max_supernode_hops, 0);
                assert_eq!(cert.cert_max_t1_cands, 0);
            } else {
                assert!(cert.cert_max_supernode_hops > 0);
                assert!(cert.cert_max_t1_cands > 0);
                assert_eq!(cert.cert_max_ohdd_depth, 0);
                assert_eq!(cert.cert_max_ohdd_leaf_regions, 0);
            }
            if !idx.exact_cold_hrep_f64().enabled {
                assert_eq!(cert.cert_max_exact_hrep_survivors, cert.cert_max_bvh_cands);
            }
            assert_universal_domination(&idx, &cert, 10_000);
        }
    }

    #[test]
    fn test_wcet_cert_monotonicity_and_determinism() {
        let sol3 = make_3d_partition(5); // 125 CRs
        let mut cfg = IndexBuildConfig::for_mode(IndexMode::MaxSpeed);
        cfg.hot_k = Some(24);
        cfg.n_offline_probes = 4_096;
        cfg.threads = 1;
        let idx = ExactSearchIndex::build(&sol3, None, &cfg).expect("build MaxSpeed 3D");
        assert!(idx.exact_cold_hrep_f64().enabled);

        let c0 = idx.certify_static_wcet(0);
        let c10 = idx.certify_static_wcet(10);
        let c500 = idx.certify_static_wcet(500);
        let c500_again = idx.certify_static_wcet(500);

        // 100% deterministic bit-exact equality.
        assert_eq!(c500, c500_again);

        // Strict non-increasing monotonicity across every bound: c500 <= c10 <= c0.
        for (tight, loose, lbl) in [(&c10, &c0, "10<=0"), (&c500, &c10, "500<=10")] {
            assert!(
                tight.cert_max_bvh_nodes <= loose.cert_max_bvh_nodes,
                "nodes monotonicity failed ({lbl}): {} > {}",
                tight.cert_max_bvh_nodes,
                loose.cert_max_bvh_nodes
            );
            assert!(
                tight.cert_max_bvh_leaves <= loose.cert_max_bvh_leaves,
                "leaves monotonicity failed ({lbl}): {} > {}",
                tight.cert_max_bvh_leaves,
                loose.cert_max_bvh_leaves
            );
            assert!(
                tight.cert_max_bvh_cands <= loose.cert_max_bvh_cands,
                "cands monotonicity failed ({lbl}): {} > {}",
                tight.cert_max_bvh_cands,
                loose.cert_max_bvh_cands
            );
            assert!(
                tight.cert_max_exact_hrep_survivors <= loose.cert_max_exact_hrep_survivors,
                "survivors monotonicity failed ({lbl}): {} > {}",
                tight.cert_max_exact_hrep_survivors,
                loose.cert_max_exact_hrep_survivors
            );
            assert!(
                tight.cert_max_total_flops <= loose.cert_max_total_flops,
                "flops monotonicity failed ({lbl}): {} > {}",
                tight.cert_max_total_flops,
                loose.cert_max_total_flops
            );
        }
        // Splitting 500x must dramatically tighten root (0-split) bounds!
        assert!(
            c500.cert_max_bvh_cands < c0.cert_max_bvh_cands,
            "expected c500 cands ({}) < root cands ({})",
            c500.cert_max_bvh_cands,
            c0.cert_max_bvh_cands
        );
        assert!(
            c500.cert_max_exact_hrep_survivors < c0.cert_max_exact_hrep_survivors,
            "expected c500 exact survivors ({}) < root ({})",
            c500.cert_max_exact_hrep_survivors,
            c0.cert_max_exact_hrep_survivors
        );
        assert_universal_domination(&idx, &c500, 4_000);
    }

    #[test]
    fn test_wcet_cert_polyhedral_infeasible_corner_pruning() {
        // Construct a 2D 12x12 grid (144 CRs) with a dense cluster of extra overlapping thin slivers
        // strictly inside the upper-right corner `theta_0 + theta_1 > 0.5`, then cut that entire
        // upper-right corner OUT of the feasible parameter domain via `theta_0 + theta_1 <= 0.0`!
        let (mut raw_cut, mut sol) = make_grid_partition(12, Some((vec![1.0, 1.0], vec![0.0])));
        let (raw_box, _) = make_grid_partition(12, None);

        // Inject 40 overlapping regions strictly inside `[0.4, 0.9] x [0.4, 0.9]` (where x + y >= 0.8 > 0.0!).
        for k in 0..40usize {
            let eps = (k as f64) * 1e-3;
            let (lx, hx) = (0.4 + eps, 0.9 - eps);
            let (ly, hy) = (0.4 + eps, 0.9 - eps);
            sol.a_reg
                .extend_from_slice(&[1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0]);
            sol.b_reg.extend_from_slice(&[hx, -lx, hy, -ly]);
            sol.region_halfspace_offsets.push(sol.b_reg.len() as u64);
            sol.cheb_centers.extend_from_slice(&[0.65, 0.65]);
            sol.cheb_radii_norm.push(0.2);
            sol.region_flags.push(RegionFlags::empty().bits());
            sol.active_offsets.push(0u64);
            sol.f_z.extend_from_slice(&[1.0, 0.0, 0.0, 1.0]);
            sol.g_z.extend_from_slice(&[0.0, 0.0]);
            sol.n_regions += 1;
        }
        raw_cut.k_th = 1;

        let mut cfg = IndexBuildConfig::for_mode(IndexMode::MaxSpeed);
        cfg.hot_k = Some(16);
        cfg.n_offline_probes = 4_096;
        cfg.threads = 1;

        let idx_box = ExactSearchIndex::build(&sol, Some(&raw_box), &cfg).expect("build box idx");
        let idx_cut = ExactSearchIndex::build(&sol, Some(&raw_cut), &cfg).expect("build cut idx");
        assert_eq!(idx_box.domain().bth_vals.len(), 0);
        assert_eq!(idx_cut.domain().bth_vals.len(), 1);

        let cert_box = idx_box.certify_static_wcet(400);
        let cert_cut = idx_cut.certify_static_wcet(400);

        // Without polyhedral pruning, the 40-way overlapping hotspot in `[0.4, 0.9]^2` forces >= 40 survivors!
        assert!(
            cert_box.cert_max_exact_hrep_survivors >= 40,
            "box domain must see the 40-region hotspot (got {})",
            cert_box.cert_max_exact_hrep_survivors
        );
        // With `theta_0 + theta_1 <= 0.0` polyhedral pruning, the infeasible corner is soundly pruned!
        assert!(
            cert_cut.cert_max_exact_hrep_survivors < 20,
            "polyhedral cut must soundly prune the infeasible 40-region corner (got {})",
            cert_cut.cert_max_exact_hrep_survivors
        );
        assert!(cert_cut.cert_max_bvh_cands < cert_box.cert_max_bvh_cands);
        assert!(cert_cut.cert_max_total_flops < cert_box.cert_max_total_flops);

        // Soundness check over all feasible points of `idx_cut`!
        assert_universal_domination(&idx_cut, &cert_cut, 5_000);
    }

    #[test]
    fn test_wcet_cert_u8cw_k32_p6_anisotropic_and_single_leaf() {
        // 1. Exercise K=32 (kp=32 multi-chunk) across I16+I16Global, U8Cw+U8Local, and BvhLeafFilter::None!
        let sol3 = make_3d_partition(5); // 125 CRs
        for (qmode, lf) in [
            (BvhQuant::I16, BvhLeafFilter::I16Global),
            (BvhQuant::U8Cw, BvhLeafFilter::U8Local),
            (BvhQuant::I16, BvhLeafFilter::None),
        ] {
            let mut cfg = IndexBuildConfig::for_mode(IndexMode::MaxSpeed);
            cfg.kdop_k = 32;
            cfg.bvh_quant = Some(qmode);
            cfg.bvh_leaf_filter = Some(lf);
            cfg.hot_k = Some(16);
            cfg.n_offline_probes = 2_048;
            cfg.threads = 1;
            let idx = ExactSearchIndex::build(&sol3, None, &cfg).expect("build K=32 idx");
            assert_eq!(idx.kdop_bvh().unwrap().kp, 32);
            let cert = idx.certify_static_wcet(200);
            assert_universal_domination(&idx, &cert, 4_000);
        }

        // 2. Exercise specialized p=6 ExactColdHrepF64 path + single-leaf BVH (nr=8 <= leaf_size=8)
        //    with large anisotropic theta_center / theta_scale and outer +tol boundary points!
        let p = 6usize;
        let nr = 8usize; // 2x2x2 split along dims 0,1,2 -> 8 regions in 6D
        let center = vec![1.0e5, -2.5e4, 10.0, 0.0, 500.0, -3.0];
        let scale = vec![1.0e-2, 1.0e3, 1.0, 1.0e-1, 50.0, 2.0];
        let mut hs_offsets = vec![0u64];
        let mut a_reg = Vec::new();
        let mut b_reg = Vec::new();
        let mut cheb_centers = Vec::new();
        let mut cheb_radii = Vec::new();
        let mut f_z = Vec::new();
        let mut g_z = Vec::new();
        for mask in 0..nr {
            let mut cc = center.clone();
            for j in 0..p {
                let (ql, qh) = if j < 3 {
                    if (mask & (1 << j)) != 0 {
                        (0.0, 1.0)
                    } else {
                        (-1.0, 0.0)
                    }
                } else {
                    (-1.0, 1.0)
                };
                let lo = center[j] + ql * scale[j];
                let hi = center[j] + qh * scale[j];
                cc[j] = 0.5 * (lo + hi);
                let mut r_hi = vec![0.0; p];
                r_hi[j] = 1.0;
                a_reg.extend_from_slice(&r_hi);
                b_reg.push(hi);
                let mut r_lo = vec![0.0; p];
                r_lo[j] = -1.0;
                a_reg.extend_from_slice(&r_lo);
                b_reg.push(-lo);
            }
            hs_offsets.push(b_reg.len() as u64);
            cheb_centers.extend_from_slice(&cc);
            cheb_radii.push(0.5);
            f_z.extend_from_slice(&[0.0; 6]);
            g_z.push((mask + 1) as f64);
        }
        let sol6 = ExplicitSolution {
            status: SolveStatus::Solved,
            problem_class: ProblemClass::StrictConvexQp,
            n: 1,
            m: 0,
            p,
            min_norm_radius: 1e-7,
            theta_center: center,
            theta_scale: scale,
            n_regions: nr,
            region_halfspace_offsets: hs_offsets,
            a_reg,
            b_reg,
            cheb_centers,
            cheb_radii_norm: cheb_radii,
            region_flags: vec![RegionFlags::empty().bits(); nr],
            active_offsets: vec![0u64; nr + 1],
            active_indices: Vec::new(),
            f_z,
            g_z,
            aux: None,
            diagnostics: SolveDiagnostics::default(),
        };
        let mut cfg6 = IndexBuildConfig::for_mode(IndexMode::MaxSpeed);
        cfg6.hot_k = Some(0);
        cfg6.bvh_leaf_size = 8; // forces single-leaf BVH (`is_leaf_handle(root) == true`)
        cfg6.threads = 1;
        let idx6 = ExactSearchIndex::build(&sol6, None, &cfg6).expect("build p=6 single-leaf");
        assert!(is_leaf_handle(idx6.kdop_bvh().unwrap().root));
        assert!(idx6.exact_cold_hrep_f64().enabled);
        let cert6 = idx6.certify_static_wcet(128);
        assert_eq!(cert6.cert_max_bvh_nodes, 0);
        assert_eq!(cert6.cert_max_bvh_leaves, 1);
        assert_universal_domination(&idx6, &cert6, 2_000);

        // Also test an outer `+0.5 * tol` boundary point accepted by `is_in_domain`!
        let dom6 = idx6.domain();
        let mut q_bdy = vec![0.0; p];
        for j in 0..p {
            let th_j = dom6.dom_hi[j] + 0.5 * idx6.tol() * dom6.scale_eff[j];
            q_bdy[j] = (th_j - dom6.theta_center[j]) * dom6.inv_scale[j];
        }
        let tr_bdy = trace_bvh_point(&idx6, &q_bdy, CpuTier::active());
        assert!(tr_bdy.bvh_nodes <= cert6.cert_max_bvh_nodes);
        assert!(tr_bdy.bvh_leaves <= cert6.cert_max_bvh_leaves);
        assert!(tr_bdy.bvh_cands <= cert6.cert_max_bvh_cands);
        assert!(tr_bdy.exact_hrep_survivors <= cert6.cert_max_exact_hrep_survivors);
    }

    #[test]
    fn test_wcet_frozen_dim_polytope_domination() {
        // Frozen p=1 dimension (`thmin = thmax = [5.0]`, `inv_scale = [0.0]`, `scale_eff = [1.0]`)
        // with a polyhedral cut `-theta_0 <= -4.0` (`theta_0 >= 4.0`, strictly feasible at `theta = [5.0]`)
        // and `sol.theta_center = [0.0], sol.theta_scale = [0.0]`.
        // The old `c + s * [lo, hi]` formula mapped `[-1, 1]` to `[-1, 1]`, falsely proving `theta_0 <= 1 < 4`
        // and pruning the entire domain (dropping `q_hat = [0.0]`)!
        let raw = MpqpRaw {
            n: 1,
            m: 2,
            p: 1,
            k_th: 1,
            n_eq: 0,
            flags: 0,
            h: vec![1.0],
            f: vec![0.0],
            f_th: vec![-1.0],
            a: vec![1.0, -1.0],
            b: vec![10.0, 10.0],
            b_th: vec![0.0, 0.0],
            thmin: vec![5.0],
            thmax: vec![5.0],
            ath: vec![-1.0],
            bth: vec![-4.0],
            eq: Vec::new(),
            meta_json: String::new(),
        };
        // Two overlapping regions around theta=5.0 so BVH has real candidates at q_hat=[0.0].
        let sol = ExplicitSolution {
            status: SolveStatus::Solved,
            problem_class: ProblemClass::StrictConvexQp,
            n: 1,
            m: 2,
            p: 1,
            min_norm_radius: 1e-7,
            theta_center: vec![0.0],
            theta_scale: vec![0.0],
            n_regions: 2,
            region_halfspace_offsets: vec![0, 2, 4],
            a_reg: vec![1.0, -1.0, 1.0, -1.0],
            b_reg: vec![6.0, -4.0, 6.0, -4.0],
            cheb_centers: vec![5.0, 5.0],
            cheb_radii_norm: vec![1.0, 1.0],
            region_flags: vec![RegionFlags::empty().bits(); 2],
            active_offsets: vec![0, 0, 0],
            active_indices: Vec::new(),
            f_z: vec![1.0, 1.0],
            g_z: vec![0.0, 0.0],
            aux: None,
            diagnostics: SolveDiagnostics::default(),
        };

        let mut cfg = IndexBuildConfig::for_mode(IndexMode::MaxSpeed);
        cfg.hot_k = Some(0);
        cfg.threads = 1;
        let idx = ExactSearchIndex::build(&sol, Some(&raw), &cfg).expect("build frozen p=1 idx");
        let dom = idx.domain();
        assert_eq!(dom.inv_scale[0], 0.0);
        assert!(dom.is_in_domain(&[5.0], idx.tol()));

        // Direct test: box_is_infeasible_polytope MUST NOT prune any box containing q_hat = [0.0],
        // and MUST fail open on non-finite `tol`.
        let mut th_lo = [0.0f64; 1];
        let mut th_hi = [0.0f64; 1];
        assert!(
            !box_is_infeasible_polytope(dom, idx.tol(), &[-1.0], &[1.0], &mut th_lo, &mut th_hi),
            "must NOT prune root box containing q_hat=0.0 on frozen dim"
        );
        assert!(
            !box_is_infeasible_polytope(dom, idx.tol(), &[-0.5], &[0.0], &mut th_lo, &mut th_hi),
            "must NOT prune half-box containing q_hat=0.0 on frozen dim"
        );
        assert!(
            !box_is_infeasible_polytope(dom, f64::NAN, &[-1.0], &[1.0], &mut th_lo, &mut th_hi),
            "must fail open on NaN tol"
        );
        assert!(
            !box_is_infeasible_polytope(
                dom,
                f64::INFINITY,
                &[-1.0],
                &[1.0],
                &mut th_lo,
                &mut th_hi
            ),
            "must fail open on Inf tol"
        );

        // Full certify_static_wcet MUST keep active cells and strictly dominate q_hat=[0.0]!
        let cert = idx.certify_static_wcet(64);
        assert!(
            cert.active_cells >= 1,
            "frozen feasible domain must not be pruned to 0 active cells"
        );
        let mut q_hat = [0.0f64; 1];
        let mut q_f32 = [0.0f32; 1];
        assert!(dom.to_q_hat(&[5.0], &mut q_hat, &mut q_f32));
        assert_eq!(q_hat[0], 0.0);
        for tier in [CpuTier::Scalar, CpuTier::active()] {
            let tr = trace_bvh_point(&idx, &q_hat, tier);
            assert!(
                tr.bvh_cands >= 1,
                "expected non-empty BVH hits at q_hat=[0.0]"
            );
            assert!(tr.bvh_nodes <= cert.cert_max_bvh_nodes);
            assert!(tr.bvh_leaves <= cert.cert_max_bvh_leaves);
            assert!(tr.bvh_cands <= cert.cert_max_bvh_cands);
            assert!(tr.exact_hrep_survivors <= cert.cert_max_exact_hrep_survivors);
        }
    }

    #[test]
    fn test_wcet_flops_model_strict_upper_bound() {
        // Verify FlopsModel strictly accounts for:
        // 1. 2x one-time QP cache setup on Tier-1 -> Tier-2 fallthrough + EFT/rescue candidate verification;
        // 2. Exact DAG DP bound on TondelOhdd duplicate-leaf skips (diamond DAG of depth 6 => 63 node evals!).
        use crate::index::tondel_ohdd::{
            DictNode12, OhddLayoutOrder, OhddLeafSpan, OhddPlanePrecision, OhddWcetStats,
            TondelOhdd, OHDD_LEAF_BIT,
        };

        // Construct a depth-6 diamond DAG (6 internal nodes, 1 shared leaf) where naive
        // `(1 + max_dual_branches) * depth` with `max_dual_branches = 1` would only count 12 node
        // evals, whereas duplicate-leaf skips actually execute `2^6 - 1 = 63` internal node evals!
        let depth = 6usize;
        let mut nodes = Vec::with_capacity(depth);
        for i in 0..depth {
            let child = if i + 1 < depth {
                (i + 1) as u32
            } else {
                OHDD_LEAF_BIT
            };
            nodes.push(DictNode12 {
                plane_id: 0,
                left: child,
                right: child,
            });
        }
        let diamond = TondelOhdd {
            p: 2,
            plane_precision: OhddPlanePrecision::F64,
            layout: OhddLayoutOrder::Veb,
            eps_frag: 1e-6,
            max_dual_branches: 1,
            max_q_l1: 2.0,
            root: 0,
            nodes,
            leaves: vec![OhddLeafSpan { off: 0, cnt: 1 }],
            leaf_regions: vec![0],
            planes_a_f64: vec![1.0, 0.0],
            planes_b_f64: vec![0.0],
            planes_a_f32: Vec::new(),
            planes_b_f32: Vec::new(),
            planes_i16_a: Vec::new(),
            planes_i16_bq: Vec::new(),
            stats: OhddWcetStats {
                n_internal: depth,
                n_leaves: 1,
                n_used_planes: 1,
                max_depth: depth,
                max_leaf_size: 1,
                dag_internal_merges: (depth - 1) as u64,
                dag_leaf_merges: 1,
                ..OhddWcetStats::default()
            },
        };
        assert_eq!(
            ohdd_max_dag_node_evals(&diamond),
            ((1u64 << depth) - 1, true),
            "diamond DAG DP must count all 2^d - 1 worst-case internal node evals and flag sharing"
        );

        // Even if `dag_*_merges` stats are 0/stale, reachable in-degree > 1 detection
        // MUST flag `has_dag_sharing == true` for BOTH internal sharing and leaf-only sharing,
        // while keeping `has_dag_sharing == false` for pure trees!
        let mut diamond_zero_stats = diamond.clone();
        diamond_zero_stats.stats.dag_internal_merges = 0;
        diamond_zero_stats.stats.dag_leaf_merges = 0;
        assert_eq!(
            ohdd_max_dag_node_evals(&diamond_zero_stats),
            ((1u64 << depth) - 1, true),
            "internal DAG sharing must be detected even when dag_*_merges == 0"
        );

        let leaf_shared_dag = TondelOhdd {
            nodes: vec![
                DictNode12 {
                    plane_id: 0,
                    left: 1,
                    right: 2,
                },
                DictNode12 {
                    plane_id: 0,
                    left: OHDD_LEAF_BIT,
                    right: OHDD_LEAF_BIT | 1,
                },
                DictNode12 {
                    plane_id: 0,
                    left: OHDD_LEAF_BIT | 1,
                    right: OHDD_LEAF_BIT | 2,
                },
            ],
            leaves: vec![
                OhddLeafSpan { off: 0, cnt: 1 },
                OhddLeafSpan { off: 0, cnt: 1 },
                OhddLeafSpan { off: 0, cnt: 1 },
            ],
            stats: OhddWcetStats {
                n_internal: 3,
                n_leaves: 3,
                n_used_planes: 1,
                max_depth: 2,
                max_leaf_size: 1,
                ..OhddWcetStats::default()
            },
            ..diamond_zero_stats.clone()
        };
        assert_eq!(
            ohdd_max_dag_node_evals(&leaf_shared_dag),
            (3, true),
            "reachable leaf in-degree > 1 must flag has_dag_sharing == true"
        );

        let pure_tree = TondelOhdd {
            nodes: vec![
                DictNode12 {
                    plane_id: 0,
                    left: 1,
                    right: 2,
                },
                DictNode12 {
                    plane_id: 0,
                    left: OHDD_LEAF_BIT,
                    right: OHDD_LEAF_BIT | 1,
                },
                DictNode12 {
                    plane_id: 0,
                    left: OHDD_LEAF_BIT | 2,
                    right: OHDD_LEAF_BIT | 3,
                },
            ],
            leaves: vec![
                OhddLeafSpan { off: 0, cnt: 1 },
                OhddLeafSpan { off: 0, cnt: 1 },
                OhddLeafSpan { off: 0, cnt: 1 },
                OhddLeafSpan { off: 0, cnt: 1 },
            ],
            stats: OhddWcetStats {
                n_internal: 3,
                n_leaves: 4,
                n_used_planes: 1,
                max_depth: 2,
                max_leaf_size: 1,
                ..OhddWcetStats::default()
            },
            ..diamond_zero_stats
        };
        assert_eq!(
            ohdd_max_dag_node_evals(&pure_tree),
            (3, false),
            "pure tree with all reachable in-degrees == 1 must return has_dag_sharing == false"
        );

        // Verify QP FlopsModel strictly exceeds 2x one-time QP cache setup (Tier-1 -> Tier-2 fallthrough)
        // AND exhibits sound dual-branch offline LU+EFT-IR certification:
        //   (a) Well-conditioned (rho_ir <= 1e-4) skips RowEquilibratedKktSolver SVD rescue (< 450 d^3);
        //   (b) Ill-conditioned (rho_ir > 1e-4) enters RowEquilibratedKktSolver and retains >= 450 d^3 + 300 d^2.
        let (raw, mut sol) = make_grid_partition(12, None);
        // Populate a non-empty 2-constraint active set on the corner region so `max_k = 2 => d = 4`.
        sol.active_indices = vec![0, 2];
        if let Some(last) = sol.active_offsets.last_mut() {
            *last = 2;
        }
        let mut cfg = IndexBuildConfig::for_mode(IndexMode::MaxSpeed);
        cfg.hot_k = Some(8);
        cfg.n_offline_probes = 2_048;
        cfg.threads = 1;
        let idx = ExactSearchIndex::build(&sol, Some(&raw), &cfg).expect("build QP MaxSpeed idx");
        assert!(idx.super_tree().is_some() && idx.kdop_bvh().is_some() && idx.qp_core().is_some());
        let (hops, t1_cands) = compute_tier1_static_bounds(&idx);
        let fm = FlopsModel::from_index(&idx, hops, t1_cands);
        // m=4, n=2, p=2 => single-pass ru_flops (56) + cache_flops (6*(29*2+24)=492) = 548;
        // 2x fallthrough => >= 1096 in fixed_base_flops alone!
        assert!(
            fm.fixed_base_flops >= 1_096,
            "fixed_base_flops must count 2x one-time QP setup (got {})",
            fm.fixed_base_flops
        );
        let d = (idx.domain().n + idx.qp_core().unwrap().n_eq + idx.active_sets().max_k) as u64;
        assert_eq!(d, 4);
        let svd_lb = 450u64 * d * d * d;
        assert!(
            fm.flops_per_exact_survivor < svd_lb,
            "well-conditioned certified region (d={d}) must skip SVD rescue: got {} >= {svd_lb}",
            fm.flops_per_exact_survivor
        );
        let cert_well = idx.certify_static_wcet(64);
        assert!(cert_well.cert_max_exact_hrep_survivors >= 1);

        // Branch (b): ill-conditioned active set with nearly collinear constraints (rho_ir > 1e-4)
        // must NOT skip RowEquilibratedKktSolver and MUST retain >= 450 d^3 + 300 d^2.
        let mut raw_ill = raw.clone();
        // Make constraint 2 nearly parallel to constraint 0 (`a_0 = [1, 0]`, `a_2 = [1, 1e-13]`):
        // saddle matrix K has kappa_inf ~ 1e26 => rho_ir == inf > 1e-4 (uncertified).
        raw_ill.a[2 * 2] = 1.0;
        raw_ill.a[2 * 2 + 1] = 1e-13;
        let idx_ill =
            ExactSearchIndex::build(&sol, Some(&raw_ill), &cfg).expect("build ill-cond QP idx");
        let (hops_ill, t1_cands_ill) = compute_tier1_static_bounds(&idx_ill);
        let fm_ill = FlopsModel::from_index(&idx_ill, hops_ill, t1_cands_ill);
        let svd_eft_lb = 450u64 * d * d * d + 300u64 * d * d;
        assert!(
            fm_ill.flops_per_exact_survivor >= svd_eft_lb,
            "ill-conditioned active set (rho_ir > 1e-4, d={d}) must retain SVD rescue ({}) >= {svd_eft_lb}",
            fm_ill.flops_per_exact_survivor
        );
        let cert_ill = idx_ill.certify_static_wcet(64);
        assert!(cert_ill.cert_max_exact_hrep_survivors >= 1);
        assert!(
            cert_ill.cert_max_total_flops >= svd_eft_lb,
            "ill-conditioned cert_max_total_flops ({}) must dominate SVD rescue ({svd_eft_lb})",
            cert_ill.cert_max_total_flops
        );
        // Uncertified region with `k > 0` must cover primary + degenerate rescue
        // including exact worst-case cone LP FLOPs (`max(main_full, pass1 + aux_lp)`).
        let dual_svd_lb = 900u64 * d * d * d;
        assert!(
            fm_ill.flops_per_exact_survivor >= dual_svd_lb,
            "uncertified region (k>0, d={d}) must cover primary + degenerate rescue ({}) >= {dual_svd_lb}",
            fm_ill.flops_per_exact_survivor
        );
        // Independently recompute exact cone LP bound for n=2, k=2 => nv=3, lp_rows=7, max_iters=64.
        let lp_bound = |rows: u64, vars: u64, max_iters: u64| -> (u64, u64) {
            let v2 = vars * vars;
            let v3 = v2 * vars;
            let guard = (2 * max_iters).max(256);
            let max_cln = (32 * vars).max(128);
            let refact = 2 * v3 + v2 * (6 * EFT_MAC_FLOPS + 32) + 32 * vars;
            let drive = 2 * rows * v3 + (2 * vars + 1) * refact + 8 * v3;
            let step = 3 * rows * vars * (EFT_MAC_FLOPS + 6) + 2 * refact + 12 * v2 + 32 * vars;
            let cln = 6 * rows * vars + 2 * refact + 12 * v2 + 32 * vars;
            let p1 = guard * step + 4 * refact;
            let full = 7 * guard * step + 4 * max_cln * cln + 2 * drive + 76 * refact;
            (p1, full)
        };
        let (p1_lb, main_lb) = lp_bound(7, 3, 64);
        let (_, aux_lb) = lp_bound(7 + 2 * 3 + 1, 3 + 1, 64);
        let exact_cone_lb = main_lb.max(p1_lb + aux_lb);
        assert!(
            fm_ill.flops_per_exact_survivor >= exact_cone_lb,
            "cone LP WCET bound ({}) must dominate exact Pass1 + aux_lp bound ({exact_cone_lb})",
            fm_ill.flops_per_exact_survivor
        );

        // Large-dimension problem (`m = 260 > 256`) must include `verify_kkt_orig`
        // (including `m * n * EFT_MAC_FLOPS` primal + `n * m * EFT_MAC_FLOPS` stationarity)
        // in `certify_active_sets_offline`.
        let mut raw_large_m = raw.clone();
        let extra_m = 260usize - raw_large_m.m;
        raw_large_m.m = 260;
        for _ in 0..extra_m {
            raw_large_m.a.extend_from_slice(&[1.0, 0.0]);
            raw_large_m.b.push(100.0);
            raw_large_m.b_th.extend_from_slice(&[0.0, 0.0]);
        }
        let mut sol_large_m = sol.clone();
        sol_large_m.m = 260;
        let idx_large = ExactSearchIndex::build(&sol_large_m, Some(&raw_large_m), &cfg)
            .expect("build large-m QP idx");
        let reg_flops_large = certify_active_sets_offline(&idx_large);
        let (m_l, n_l, p_l) = (260u64, 2u64, 2u64);
        let orig_kkt_lb = (m_l + n_l) * (p_l * EFT_MAC_FLOPS + 4)
            + m_l * (n_l * EFT_MAC_FLOPS + 8)
            + n_l * ((n_l + m_l) * EFT_MAC_FLOPS + n_l + 4);
        // Uncertified `k = 0` region has `kkt_checks = 4` (1 Schur + 2 general + 1 rescue).
        assert!(
            reg_flops_large[0] >= 4 * orig_kkt_lb,
            "large-m (m=260) KKT check FLOPs ({}) must dominate 4 * verify_kkt_orig ({})",
            reg_flops_large[0],
            4 * orig_kkt_lb
        );
    }

    #[test]
    fn test_schur_wcet_covers_ldlt_and_primal_screen_slow_path() {
        // Verify offline per-region FLOP budgets cover BOTH f32+f64 LDLT (10*k^2 quadratic work)
        // AND cancellation slow-path abs_sum scans across padded constraint rows (`(m + 8) * (8*k + 16)`).
        let (raw, mut sol) = make_grid_partition(6, None);
        // Assign region 0 `k = 0` and the last region `k = 2` active inequalities.
        sol.active_indices = vec![0, 2];
        if let Some(last) = sol.active_offsets.last_mut() {
            *last = 2;
        }
        let mut cfg = IndexBuildConfig::for_mode(IndexMode::ParetoSlim);
        cfg.threads = 1;
        let idx = ExactSearchIndex::build(&sol, Some(&raw), &cfg).expect("build idx");
        let reg_flops = certify_active_sets_offline(&idx);
        assert_eq!(reg_flops.len(), sol.n_regions);
        let (nu, mu, pu) = (raw.n as u64, raw.m as u64, raw.p as u64);
        for r in 0..sol.n_regions {
            let k = sol.active_offsets[r + 1] - sol.active_offsets[r];
            let expected_schur_lb = if k == 0 {
                (mu + 8) * 8 + nu * (pu + 1) * 2
            } else {
                (2 * k * k * k) / 3
                    + 1
                    + 10 * k * k
                    + (mu + 8) * (8 * k + 16)
                    + nu * (pu + k + 1) * 2
            };
            assert!(
                reg_flops[r] >= expected_schur_lb,
                "region {r} (k={k}) budget {} must cover Schur LDLT + slow-path screen bound {}",
                reg_flops[r],
                expected_schur_lb
            );
        }
    }

    #[test]
    fn test_wcet_tier1_ruiz_cert_tightens_flops_skips_schur_and_parallel_bit_exact() {
        // Construct an `18x18` grid (324 regions >= 256 so parallel chunking runs!) with
        // `n = 14, m = 14, p = 2`, `H = D_H^2` (`D_H = diag(1, 150, 1, ..., 1)` ->
        // `h_cond_ratio = 1 / 22500 < 1e-4 => !qp.well_conditioned_ru`), and lower-triangular
        // all-ones `A_0` scaled by `D_H` (`A = A_0 D_H`, `k = 14 == n`, `d = 28`):
        // - Exact `A_0^{-1}` is bidiagonal (`||A_0^{-1}||_inf = 2`, true `kappa_inf(K_0) <= 102`),
        //   so Tier-1 Ruiz(16) + Pivoted QR + Path B exact upper-triangular inverse certifies it!
        // - Unscaled LU's Schur complement `-A_0 A_0^T` factors as `A_0 * (-A_0^T)` whose Higham
        //   M-matrix bounds satisfy `v_max >= 2^13`, `w_max >= 2^13 => eta_solve > 0.5`, forcing
        //   Tier-0 `lu_cert_bounds` to fail (`rho_ir == inf > 1e-4`)!
        let side = 18usize;
        let nr = side * side;
        let n = 14usize;
        let m = 14usize;
        let p = 2usize;
        let d = 2 * n;

        let mut d_h = vec![1.0f64; n];
        d_h[1] = 150.0;
        let mut h = vec![0.0f64; n * n];
        for i in 0..n {
            h[i * n + i] = d_h[i] * d_h[i];
        }
        let mut a = vec![0.0f64; m * n];
        for i in 0..n {
            for j in 0..=i {
                a[i * n + j] = d_h[j];
            }
        }
        let mut f_th = vec![0.0f64; n * p];
        f_th[0] = -1.0;
        f_th[n * p - 1] = -1.0;
        let raw = MpqpRaw {
            n,
            m,
            p,
            k_th: 0,
            n_eq: 0,
            flags: 0,
            h,
            f: vec![0.0; n],
            f_th,
            a,
            b: vec![1.0; m],
            b_th: vec![0.0; m * p],
            thmin: vec![-1.0, -1.0],
            thmax: vec![1.0, 1.0],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: Vec::new(),
            meta_json: String::new(),
        };

        let (_, mut sol) = make_grid_partition(side, None);
        sol.n = n;
        sol.m = m;
        sol.f_z = vec![0.0; nr * n * p];
        sol.g_z = vec![0.0; nr * n];
        sol.active_indices.clear();
        sol.active_offsets = Vec::with_capacity(nr + 1);
        sol.active_offsets.push(0);
        for _ in 0..nr {
            for c in 0..n {
                sol.active_indices.push(c as u32);
            }
            sol.active_offsets.push(sol.active_indices.len() as u64);
        }

        let mut cfg = IndexBuildConfig::for_mode(IndexMode::MaxSpeed);
        cfg.hot_k = Some(16);
        cfg.n_offline_probes = 2_048;
        cfg.threads = 1;
        let idx = ExactSearchIndex::build(&sol, Some(&raw), &cfg)
            .expect("build n=14 Ruiz-equilibrated Tier-1 QP idx");
        let qp = idx.qp_core().expect("qp_core present");
        assert!(
            !qp.well_conditioned_ru,
            "H with cond=22500 must have !well_conditioned_ru"
        );

        // Verify Tier-0 unscaled LU genuinely FAILS on this saddle matrix while Tier-1 PASSES!
        let all_w: Vec<usize> = (0..n).collect();
        let mut kmat = vec![0.0f64; d * d];
        qp.fill_saddle_kkt(&all_w, &mut kmat);
        let mut lu = kmat.clone();
        let mut piv: Vec<usize> = (0..d).collect();
        let lu_ok = simd_index::pivoted_lu_factor_f64(&mut lu, &mut piv, d, 1e-15, CpuTier::Scalar);
        if lu_ok {
            let b = lu_cert_bounds(&lu, d);
            assert!(
                !(b.rho_ir.is_finite() && b.rho_ir <= LU_IR_CERT_RHO_MAX),
                "test matrix must fail Tier-0 unscaled LU (got rho_ir={:e})",
                b.rho_ir
            );
        }
        let eq_kkt = RowEquilibratedKktSolver::factor(&kmat, d).expect("Ruiz QR factors");
        assert!(
            eq_kkt.certify_qr_eft_ir_universal(10.0, 1e10).is_some(),
            "test matrix must pass Tier-1 certify_qr_eft_ir_universal"
        );

        // 1. Parallel vs single-thread bit-exact equality for `certify_active_sets_offline`.
        let flops_1t = certify_active_sets_offline_with_threads(&idx, 1);
        let flops_4t = certify_active_sets_offline_with_threads(&idx, 4);
        assert_eq!(flops_1t.len(), nr);
        assert_eq!(
            flops_1t, flops_4t,
            "parallel certify_active_sets_offline must be 100% bit-exact with single-threaded"
        );

        // 2. Verify Tier-1 eliminates BOTH 50-sweep Jacobi SVD (`452 d^3 = 9.92M`) AND degenerate
        //    cone LP (`> 1e8` FLOPs), slashing per-region and total WCET FLOPs by >100x even after
        //    strictly budgeting Path C (`+28 d^3`) Banach certification FLOPs!
        let svd_alone_lb = 452u64 * (d as u64).pow(3);
        let max_reg_f = flops_1t.iter().copied().max().unwrap_or(0);
        assert!(
            max_reg_f < svd_alone_lb / 5,
            "Tier-1 certified d={d} region ({max_reg_f}) must be <20% of SVD-alone ({svd_alone_lb})"
        );
        let cert = idx.certify_static_wcet(64);
        assert!(
            cert.cert_max_total_flops < 100_000_000,
            "Tier-1 cert_max_total_flops ({}) must be orders of magnitude below uncertified cone LP",
            cert.cert_max_total_flops
        );
    }

    #[test]
    fn test_banach_certify_lu_ir_tightens_mmat_explosion_and_fails_closed() {
        // 1. `d = 36` (`n = 18`) saddle matrix `K = [I, A_0^T; A_0, 0]` with lower-triangular
        //    all-ones `A_0`: exact `||K^{-1}||_inf = 6.0`, yet partial-pivoted LU factors have
        //    all-ones lower-triangular `L` and all-`-1` upper-triangular `U` on the Schur block,
        //    blowing Higham M-matrix `lu_cert_bounds` up to `rho_ir == +inf`.
        //    `banach_certify_lu_ir` must certify tight `rho_ir <= 1e-10 << LU_IR_CERT_RHO_MAX`
        //    and `inv_inf_ub in [6.0, 7.0]`!
        let n = 18usize;
        let d = 2 * n;
        let mut kmat = vec![0.0f64; d * d];
        for i in 0..n {
            kmat[i * d + i] = 1.0;
            for j in 0..=i {
                kmat[(n + i) * d + j] = 1.0;
                kmat[j * d + (n + i)] = 1.0;
            }
        }
        let mut lu = kmat.clone();
        let mut piv: Vec<usize> = (0..d).collect();
        assert!(simd_index::pivoted_lu_factor_f64(
            &mut lu,
            &mut piv,
            d,
            1e-15,
            CpuTier::Scalar
        ));
        let mmat_b = lu_cert_bounds(&lu, d);
        assert!(
            !(mmat_b.rho_ir.is_finite() && mmat_b.rho_ir <= LU_IR_CERT_RHO_MAX),
            "Higham M-matrix bound must explode on d=36 all-ones saddle (got rho_ir={:e})",
            mmat_b.rho_ir
        );
        let (rho_ir, inv_ub) = banach_certify_lu_ir(&kmat, &lu, &piv, d)
            .expect("banach_certify_lu_ir must certify well-conditioned d=36 saddle");
        assert!(
            rho_ir.is_finite() && rho_ir <= 1e-10 && rho_ir <= LU_IR_CERT_RHO_MAX,
            "unexpected rho_ir={rho_ir:e}"
        );
        assert!(
            (6.0..=7.0).contains(&inv_ub),
            "inv_inf_ub must tightly dominate exact ||K^{{-1}}||_inf = 6.0 (got {inv_ub:e})"
        );

        // 2. Dense `d = 36` SPD saddle (`kappa(H) ~ 250`):
        let mut s_g = vec![0.0f64; n];
        for (i, slot) in s_g.iter_mut().enumerate() {
            *slot = 100.0_f64.powf((i as f64) / (2.0 * ((n - 1) as f64)));
        }
        let mut k_nnls = vec![0.0f64; d * d];
        for i in 0..n {
            for j in 0..n {
                let h0 = 0.35_f64.powi(i.abs_diff(j) as i32) + if i == j { 0.5 } else { 0.0 };
                k_nnls[i * d + j] = s_g[i] * h0 * s_g[j];
            }
            k_nnls[(n + i) * d + i] = -1.0;
            k_nnls[i * d + (n + i)] = -1.0;
            if i > 0 {
                k_nnls[(n + i) * d + (i - 1)] = 0.2;
                k_nnls[(i - 1) * d + (n + i)] = 0.2;
            }
        }
        let mut lu_nnls = k_nnls.clone();
        let mut piv_nnls: Vec<usize> = (0..d).collect();
        assert!(simd_index::pivoted_lu_factor_f64(
            &mut lu_nnls,
            &mut piv_nnls,
            d,
            1e-15,
            CpuTier::Scalar
        ));
        let (rho_nnls, inv_nnls) = banach_certify_lu_ir(&k_nnls, &lu_nnls, &piv_nnls, d)
            .expect("banach_certify_lu_ir must certify dense d=36 SPD saddle");
        assert!(
            rho_nnls.is_finite() && rho_nnls <= LU_IR_CERT_RHO_MAX,
            "unexpected d=36 dense SPD rho_ir={rho_nnls:e}"
        );
        assert!(
            inv_nnls.is_finite() && (1.0..=1e4).contains(&inv_nnls),
            "unexpected d=36 dense SPD inv_inf_ub={inv_nnls:e}"
        );

        // 3. Fail-closed soundness checks: corrupted LU, duplicate/OOB pivot, d > 48, zero pivot,
        //    near-singular matrix, and trivial d = 0.
        assert_eq!(banach_certify_lu_ir(&[], &[], &[], 0), Some((0.0, 0.0)));
        let mut lu_bad = lu.clone();
        lu_bad[0] += 1.0;
        assert!(
            banach_certify_lu_ir(&kmat, &lu_bad, &piv, d).is_none(),
            "corrupted LU factor must fail closed"
        );
        let mut piv_dup = piv.clone();
        piv_dup[1] = piv_dup[0];
        assert!(
            banach_certify_lu_ir(&kmat, &lu, &piv_dup, d).is_none(),
            "duplicate pivot must fail closed"
        );
        let mut piv_oob = piv.clone();
        piv_oob[0] = d;
        assert!(
            banach_certify_lu_ir(&kmat, &lu, &piv_oob, d).is_none(),
            "out-of-bounds pivot must fail closed"
        );
        let mut lu_zero = lu.clone();
        lu_zero[0] = 0.0;
        assert!(
            banach_certify_lu_ir(&kmat, &lu_zero, &piv, d).is_none(),
            "zero pivot must fail closed"
        );
        let z49 = [0.0f64; 49 * 49];
        let p49: Vec<usize> = (0..49).collect();
        assert!(
            banach_certify_lu_ir(&z49, &z49, &p49, 49).is_none(),
            "d > 48 must fail closed"
        );
        let k_sing = [1.0, 1.0, 1.0, 1.0 + 1e-15];
        let mut lu_sing = k_sing;
        let mut piv_sing = [0usize, 1usize];
        if simd_index::pivoted_lu_factor_f64(&mut lu_sing, &mut piv_sing, 2, 1e-16, CpuTier::Scalar)
        {
            assert!(
                banach_certify_lu_ir(&k_sing, &lu_sing, &piv_sing, 2).is_none(),
                "near-singular 2x2 matrix (kappa ~ 1e15) must fail closed"
            );
        }
    }

    /// Build a strictly convex mpQP (`p = 2, n_eq = 0, k < n`) whose saddle KKT matrix
    /// `K = k_scale * [D_H^2, D_H A_0^T; A_0 D_H, 0]` (`A_0` lower-triangular all-ones) explodes
    /// Higham M-matrix `lu_cert_bounds` (`rho_ir > 1e-4`), certifies cleanly via Banach Tier-0+
    /// (`rho_ir <= 0.1`), skips vertex LU (`k != n`), and has exact KKT optimum `(z_star, lam_star)`
    /// at `theta = [0.5, 0.5]` even under optional `b_cancel` RHS cancellation (`b_th = [±b_cancel]`).
    fn make_banach_tier0_plus_fixture(
        n: usize,
        m: usize,
        k: usize,
        dh1: f64,
        k_scale: f64,
        side: usize,
        b_cancel: f64,
    ) -> (MpqpRaw, ExplicitSolution, Vec<f64>, Vec<f64>) {
        let p = 2usize;
        let nr = side * side;
        let mut d_h = vec![1.0f64; n];
        d_h[1] = dh1;
        let mut h = vec![0.0f64; n * n];
        for i in 0..n {
            h[i * n + i] = k_scale * d_h[i] * d_h[i];
        }
        let mut a = vec![0.0f64; m * n];
        for i in 0..m {
            for j in 0..=i.min(n - 1) {
                a[i * n + j] = k_scale * d_h[j];
            }
        }
        let z_off = if b_cancel > 0.0 { 0.004 } else { 1e-6 };
        let z_star: Vec<f64> = (0..n).map(|j| (1.0 + z_off) / d_h[j]).collect();
        let mut lam_star = vec![0.0f64; m];
        for slot in &mut lam_star[..k] {
            *slot = 1.0;
        }
        let mut b = vec![0.0f64; m];
        for i in 0..m {
            let exact_az = k_scale * ((i.min(n - 1) + 1) as f64) * (1.0 + z_off);
            b[i] = if i < k {
                exact_az
            } else {
                exact_az + 100.0 * k_scale.max(1.0)
            };
        }
        let mut b_th = vec![0.0f64; m * p];
        if b_cancel > 0.0 {
            for i in 0..m {
                b_th[i * p] = b_cancel;
                b_th[i * p + 1] = -b_cancel;
            }
        }
        let mut f = vec![0.0f64; n];
        for j in 0..n {
            let mut s = h[j * n + j] * z_star[j];
            for i in j..k {
                s += a[i * n + j] * lam_star[i];
            }
            f[j] = -s;
        }
        let raw = MpqpRaw {
            n,
            m,
            p,
            k_th: 0,
            n_eq: 0,
            flags: 0,
            h,
            f,
            f_th: vec![0.0; n * p],
            a,
            b,
            b_th,
            thmin: vec![-1.0, -1.0],
            thmax: vec![1.0, 1.0],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: Vec::new(),
            meta_json: String::new(),
        };

        let (_, mut sol) = make_grid_partition(side, None);
        sol.n = n;
        sol.m = m;
        sol.f_z = vec![0.0; nr * n * p];
        sol.g_z = vec![0.0; nr * n];
        sol.active_indices.clear();
        sol.active_offsets = Vec::with_capacity(nr + 1);
        sol.active_offsets.push(0);
        for _ in 0..nr {
            for c in 0..k {
                sol.active_indices.push(c as u32);
            }
            sol.active_offsets.push(sol.active_indices.len() as u64);
        }
        (raw, sol, z_star, lam_star)
    }

    #[test]
    fn test_lu_banach_tier0_plus_end_to_end_d36_and_d16() {
        use empqp_core::linalg::verify_kkt_orig;

        // 1. Dense `d = 36` SPD saddle (`n = 19, m = 18, k = 17 => ka != n`, skips vertex LU):
        //    - M-matrix `lu_cert_bounds` explodes (`rho_ir > 1e-4`),
        //    - `populate_lu_banach_cert_bits` sets `+1 bit/CR` automatically,
        //    - online `verify_active_set_candidate_cached_with_hints(..., true)` certifies exact KKT
        //      through 18-iter EFT-IR without rescue, and
        //    - `certify_active_sets_offline_with_threads` recognizes Tier-0+ (`rescue_flops = 0`)
        //      with 100% single/multi-thread bit-exactness and slashes `cert_max_total_flops`.
        let (raw36, sol36, z36, lam36) =
            make_banach_tier0_plus_fixture(19, 18, 17, 200.0, 1.0, 6, 0.0);
        let mut cfg = IndexBuildConfig::for_mode(IndexMode::MaxSpeed);
        cfg.hot_k = Some(0);
        cfg.threads = 1;
        let idx36 =
            ExactSearchIndex::build(&sol36, Some(&raw36), &cfg).expect("build d=36 Tier-0+ idx");
        let qp36 = idx36.qp_core().expect("qp36 present");
        assert!(!qp36.well_conditioned_ru);

        let all_w36: Vec<usize> = (0..17).collect();
        let mut kmat36 = vec![0.0f64; 36 * 36];
        qp36.fill_saddle_kkt(&all_w36, &mut kmat36);
        let mut lu36 = kmat36.clone();
        let mut piv36: Vec<usize> = (0..36).collect();
        assert!(simd_index::pivoted_lu_factor_f64(
            &mut lu36,
            &mut piv36,
            36,
            1e-15,
            CpuTier::Scalar
        ));
        let mmat36 = lu_cert_bounds(&lu36, 36);
        assert!(
            !(mmat36.rho_ir.is_finite() && mmat36.rho_ir <= LU_IR_CERT_RHO_MAX),
            "d=36 fixture must fail M-matrix (got rho_ir={:e})",
            mmat36.rho_ir
        );
        let cert36_lu = banach_certify_lu_ir_full(&kmat36, &lu36, &piv36, 36, LU_IR_BANACH_RHO_MAX)
            .expect("d=36 fixture must pass Banach LU cert");
        assert!(cert36_lu.rho_ir <= LU_IR_BANACH_RHO_MAX);

        assert!(!idx36.active_sets().lu_banach_cert_bits.is_empty());
        for r in 0..sol36.n_regions {
            assert!(
                idx36.active_sets().is_lu_banach_certified(r),
                "region {r} must have lu_banach_cert_bits set"
            );
        }

        let th = [0.5, 0.5];
        let act36: Vec<u32> = (0..17).collect();
        for tier in [CpuTier::Scalar, CpuTier::active()] {
            let mut ru = vec![0.0f64; qp36.m_pad];
            let mut ru_f = vec![0.0f32; qp36.m_pad8];
            let mut vl = [0u64; 2];
            let mut vs = [0u64; 2];
            qp36.compute_ru(&th, &mut ru, Some(&mut ru_f), &mut vl, &mut vs, tier);
            let mut cache = QueryKktCache::default();
            let mut z_out = vec![0.0f64; 19];
            assert!(
                qp36.verify_active_set_candidate_cached_with_hints(
                    &th,
                    &ru,
                    Some(&ru_f),
                    &act36,
                    &mut z_out,
                    false,
                    None,
                    None,
                    None,
                    0,
                    tier,
                    &mut cache,
                    idx36.active_sets().banach_hint(0),
                    true,
                ),
                "d=36 Tier-0+ online verification must certify on tier={tier:?}"
            );
            assert!(verify_kkt_orig(&raw36, &th, &z_out, &lam36).max_scaled <= 1e-9);
            for j in 0..19 {
                assert!(
                    (z_out[j] - z36[j]).abs() <= 1e-10,
                    "d=36 z_out[{j}] mismatch: {} vs {}",
                    z_out[j],
                    z36[j]
                );
            }
        }

        let flops36_1t = certify_active_sets_offline_with_threads(&idx36, 1);
        let flops36_4t = certify_active_sets_offline_with_threads(&idx36, 4);
        assert_eq!(flops36_1t, flops36_4t);
        let tier1_qr_alone_36 = 31u64 * 36 * 36 * 36;
        assert!(
            flops36_1t[0] < tier1_qr_alone_36,
            "d=36 Tier-0+ FLOPs ({}) must eliminate Tier-1 QR rescue ({tier1_qr_alone_36})",
            flops36_1t[0]
        );

        // 2. High-condition `d = 16` saddle (`n = 9, m = 8, k = 7`, `cond(H) = 6.25e6`) with heavy
        //    `b_th = [1e14, -1e14]` RHS cancellation (`ulp(5e13) = 2^-7 = 0.0078125` rounds
        //    `1.004` UP to `1.0078125`, forcing a `+3.8e-3` primal violation on the fast 53-bit
        //    solve so the EFT-RHS re-solve + 18-iter EFT-IR defense MUST execute!).
        let (raw16, sol16, z16, lam16) =
            make_banach_tier0_plus_fixture(9, 8, 7, 2_500.0, 1.0, 4, 1.0e14);
        let idx16 =
            ExactSearchIndex::build(&sol16, Some(&raw16), &cfg).expect("build d=16 Tier-0+ idx");
        let qp16 = idx16.qp_core().expect("qp16 present");
        assert!(!qp16.well_conditioned_ru);
        assert!(!idx16.active_sets().lu_banach_cert_bits.is_empty());
        assert!(idx16.active_sets().is_lu_banach_certified(0));

        let act16: Vec<u32> = (0..7).collect();
        for tier in [CpuTier::Scalar, CpuTier::active()] {
            let mut ru = vec![0.0f64; qp16.m_pad];
            let mut ru_f = vec![0.0f32; qp16.m_pad8];
            let mut vl = [0u64; 2];
            let mut vs = [0u64; 2];
            qp16.compute_ru(&th, &mut ru, Some(&mut ru_f), &mut vl, &mut vs, tier);
            let mut cache = QueryKktCache::default();
            let mut z_out = vec![0.0f64; 9];
            assert!(
                qp16.verify_active_set_candidate_cached_with_hints(
                    &th,
                    &ru,
                    Some(&ru_f),
                    &act16,
                    &mut z_out,
                    false,
                    None,
                    None,
                    None,
                    0,
                    tier,
                    &mut cache,
                    idx16.active_sets().banach_hint(0),
                    true,
                ),
                "d=16 ill-cond Tier-0+ with 1e14 RHS cancellation must certify on tier={tier:?}"
            );
            assert!(
                cache.eft_ready,
                "1e14 cancellation must force EFT-RHS re-solve + 18-iter EFT-IR on tier={tier:?}"
            );
            assert!(verify_kkt_orig(&raw16, &th, &z_out, &lam16).max_scaled <= 1e-9);
            for j in 0..9 {
                assert!(
                    (z_out[j] - z16[j]).abs() <= 1e-10,
                    "d=16 z_out[{j}] mismatch: {} vs {}",
                    z_out[j],
                    z16[j]
                );
            }
        }
        let flops16 = certify_active_sets_offline_with_threads(&idx16, 1);
        assert!(
            flops16[0] < 200_000,
            "d=16 Tier-0+ FLOPs ({}) must avoid rescue",
            flops16[0]
        );
    }

    #[test]
    fn test_lu_banach_tier0_plus_fail_closed_and_zero_bytes_well_cond() {
        let mut cfg = IndexBuildConfig::for_mode(IndexMode::MaxSpeed);
        cfg.hot_k = Some(0);
        cfg.threads = 1;

        // 1. Fail-closed when `active_sets.lu_banach_cert_bits` is cleared: `wcet_cert` MUST NOT
        //    falsely claim Tier-0+ and MUST retain rescue FLOPs (`cert_unset > cert_cert`).
        let (raw36, sol36, _, _) = make_banach_tier0_plus_fixture(19, 18, 17, 200.0, 1.0, 6, 0.0);
        let mut prep =
            PreprocessedPartition::build(&sol36, Some(&raw36), cfg.tol.max(1e-9), false, 1)
                .expect("prep d=36");
        assert!(prep.active_sets.is_lu_banach_certified(0));
        let idx_cert =
            ExactSearchIndex::build_from_preprocessed(&sol36, &prep, &cfg).expect("idx_cert d=36");
        let flops_cert = certify_active_sets_offline_with_threads(&idx_cert, 1);
        let wcet_cert = idx_cert.certify_static_wcet(64);

        prep.active_sets.lu_banach_cert_bits.clear();
        assert!(!prep.active_sets.is_lu_banach_certified(0));
        let idx_unset =
            ExactSearchIndex::build_from_preprocessed(&sol36, &prep, &cfg).expect("idx_unset d=36");
        let flops_unset = certify_active_sets_offline_with_threads(&idx_unset, 1);
        let wcet_unset = idx_unset.certify_static_wcet(64);

        let tier1_qr_alone_36 = 31u64 * 36 * 36 * 36;
        assert!(
            flops_cert[0] < 1_000_000 && flops_unset[0] >= tier1_qr_alone_36,
            "unset bit must fail closed out of Tier-0+: cert={} vs unset={} (tier1_lb={tier1_qr_alone_36})",
            flops_cert[0],
            flops_unset[0]
        );
        assert!(
            wcet_cert.cert_max_total_flops < wcet_unset.cert_max_total_flops,
            "Tier-0+ cert_max_total_flops ({}) must strictly beat unset ({})",
            wcet_cert.cert_max_total_flops,
            wcet_unset.cert_max_total_flops
        );

        // 2. Fail-closed when `r_max <= 1e140` triggers one of the 6 tight Banach non-overflow
        //    bounds `> 1e150` even though `lu_banach_cert_bits` IS set (`k_scale = 1e-8` keeps
        //    `rho_ir` scale-invariant while raising `u_inv_ub ~ 2e8` -> `ovf_6 > 1e153 > 1e150`).
        let (mut raw_ovf, sol_ovf, _, _) =
            make_banach_tier0_plus_fixture(19, 18, 17, 200.0, 1.0e-8, 6, 0.0);
        raw_ovf.b[17] = 5.0e139;
        let idx_ovf = ExactSearchIndex::build(&sol_ovf, Some(&raw_ovf), &cfg)
            .expect("build overflow-guard d=36 idx");
        assert!(
            idx_ovf.active_sets().is_lu_banach_certified(0),
            "scale-invariant rho_ir must still set lu_banach_cert_bits"
        );
        let flops_ovf = certify_active_sets_offline_with_threads(&idx_ovf, 1);
        let svd_lb_36 = 452u64 * 36 * 36 * 36;
        assert!(
            flops_ovf[0] >= svd_lb_36,
            "overflowing 6-term Banach bound (> 1e150) must strictly fall back to rescue: got {} < {svd_lb_36}",
            flops_ovf[0]
        );

        // 3. Well-conditioned small problem must keep `lu_banach_cert_bits` completely empty (`0 B`).
        let (raw_ok, mut sol_ok) = make_grid_partition(6, None);
        sol_ok.active_indices = vec![0, 2];
        if let Some(last) = sol_ok.active_offsets.last_mut() {
            *last = 2;
        }
        let base_bytes =
            crate::index::preprocess::CompactActiveSets::build(&sol_ok, None).memory_bytes();
        let idx_ok = ExactSearchIndex::build(&sol_ok, Some(&raw_ok), &cfg)
            .expect("build well-cond small idx");
        assert!(
            idx_ok.active_sets().lu_banach_cert_bits.is_empty(),
            "well-conditioned M-matrix problem must keep lu_banach_cert_bits empty (0 B)"
        );
        assert_eq!(idx_ok.active_sets().memory_bytes(), base_bytes);
        for r in 0..sol_ok.n_regions {
            assert!(!idx_ok.active_sets().is_lu_banach_certified(r));
        }
    }

    #[test]
    fn test_wcet_two_tier_banach_fast_vs_slow_and_1d_sweep_soundness() {
        use empqp_core::linalg::verify_kkt_orig;

        // 1. Two-tier Banach LU+EFT-IR: `d = 36` (`rho_ir << 1e-5`) must select fast Tier-0+
        //    (`lu_banach_tier == 1`, `lu_banach_slow_bits` empty = 0 B), certify online in <= 4
        //    EFT-IR steps on both Scalar and active tier, and strictly beat slow 18-iter FLOPs.
        let (raw36, sol36, z36, lam36) =
            make_banach_tier0_plus_fixture(19, 18, 17, 200.0, 1.0, 6, 0.0);
        let mut cfg = IndexBuildConfig::for_mode(IndexMode::MaxSpeed);
        cfg.hot_k = Some(0);
        cfg.threads = 1;
        let mut prep =
            PreprocessedPartition::build(&sol36, Some(&raw36), cfg.tol.max(1e-9), false, 1)
                .expect("prep d=36 fast tier");
        assert!(prep.active_sets.lu_banach_slow_bits.is_empty());
        assert_eq!(prep.active_sets.lu_banach_tier(0), 1);

        let idx_fast =
            ExactSearchIndex::build_from_preprocessed(&sol36, &prep, &cfg).expect("idx_fast");
        let qp36 = idx_fast.qp_core().expect("qp36");
        let th = [0.5, 0.5];
        let act36: Vec<u32> = (0..17).collect();
        for tier in [CpuTier::Scalar, CpuTier::active()] {
            let mut ru = vec![0.0f64; qp36.m_pad];
            let mut ru_f = vec![0.0f32; qp36.m_pad8];
            let mut vl = [0u64; 2];
            let mut vs = [0u64; 2];
            qp36.compute_ru(&th, &mut ru, Some(&mut ru_f), &mut vl, &mut vs, tier);
            let mut cache = QueryKktCache::default();
            let mut z_out = vec![0.0f64; 19];
            assert!(
                qp36.verify_active_set_candidate_cached_with_tier(
                    &th,
                    &ru,
                    Some(&ru_f),
                    &act36,
                    &mut z_out,
                    false,
                    None,
                    None,
                    None,
                    0,
                    tier,
                    &mut cache,
                    idx_fast.active_sets().banach_hint(0),
                    1,
                ),
                "fast 4-iter Banach Tier-0+ must certify d=36 on tier={tier:?}"
            );
            assert!(verify_kkt_orig(&raw36, &th, &z_out, &lam36).max_scaled <= 1e-9);
            for j in 0..19 {
                assert!((z_out[j] - z36[j]).abs() <= 1e-10);
            }
        }
        let flops_fast = certify_active_sets_offline_with_threads(&idx_fast, 1);

        // Manually forcing slow bit (`tier == 2`) must charge 18-iter EFT-IR (> 2x higher FLOPs).
        prep.active_sets.lu_banach_slow_bits = prep.active_sets.lu_banach_cert_bits.clone();
        assert_eq!(prep.active_sets.lu_banach_tier(0), 2);
        let idx_slow =
            ExactSearchIndex::build_from_preprocessed(&sol36, &prep, &cfg).expect("idx_slow");
        let flops_slow = certify_active_sets_offline_with_threads(&idx_slow, 1);
        assert!(
            flops_fast[0] * 2 < flops_slow[0],
            "fast 4-iter Tier-0+ ({}) must cut FLOPs >2x vs slow 18-iter ({})",
            flops_fast[0],
            flops_slow[0]
        );

        // 2. 1D k-DOP sweep-line piercing bound: strictly tighter than total regions even at 0 splits,
        //    strictly monotone under splits, bit-exact repeatable, and sound across 1000 points.
        let sol3 = make_3d_partition(6); // 216 regions in [-1, 1]^3
        let mut cfg3 = IndexBuildConfig::for_mode(IndexMode::ParetoSlim);
        cfg3.hot_k = Some(0);
        cfg3.threads = 1;
        let idx3 = ExactSearchIndex::build(&sol3, None, &cfg3).expect("build 3D 216-CR idx");
        let c0 = idx3.certify_static_wcet(0);
        let c16 = idx3.certify_static_wcet(16);
        let c128 = idx3.certify_static_wcet(128);
        let c128_again = idx3.certify_static_wcet(128);
        assert_eq!(c128, c128_again);
        assert!(
            c0.cert_max_bvh_cands < sol3.n_regions,
            "1D k-DOP sweep must strictly tighten root 0-split cands ({} < {})",
            c0.cert_max_bvh_cands,
            sol3.n_regions
        );
        assert!(c128.cert_max_bvh_nodes <= c16.cert_max_bvh_nodes);
        assert!(c16.cert_max_bvh_nodes <= c0.cert_max_bvh_nodes);
        assert!(c128.cert_max_bvh_leaves <= c16.cert_max_bvh_leaves);
        assert!(c16.cert_max_bvh_leaves <= c0.cert_max_bvh_leaves);
        assert!(c128.cert_max_bvh_cands <= c16.cert_max_bvh_cands);
        assert!(c16.cert_max_bvh_cands <= c0.cert_max_bvh_cands);
        assert!(c128.cert_max_exact_hrep_survivors <= c16.cert_max_exact_hrep_survivors);
        assert!(c16.cert_max_exact_hrep_survivors <= c0.cert_max_exact_hrep_survivors);
        assert!(c128.cert_max_total_flops <= c16.cert_max_total_flops);
        assert!(c16.cert_max_total_flops <= c0.cert_max_total_flops);

        let mut seed = 0x5EED_CAFE_1234_9876u64;
        for s in 0..1000usize {
            let mut q = [0.0f64; 3];
            for qj in &mut q {
                seed = seed
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let u = ((seed >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
                *qj = if s < 8 {
                    if (s & 1) == 0 {
                        -1.0
                    } else {
                        1.0
                    }
                } else {
                    -1.0 + 2.0 * u
                };
            }
            if s < 8 {
                q[0] = if (s & 1) == 0 { -1.0 } else { 1.0 };
                q[1] = if (s & 2) == 0 { -1.0 } else { 1.0 };
                q[2] = if (s & 4) == 0 { -1.0 } else { 1.0 };
            }
            for tier in [CpuTier::Scalar, CpuTier::active()] {
                let tr = trace_bvh_point(&idx3, &q, tier);
                assert!(tr.bvh_nodes <= c128.cert_max_bvh_nodes);
                assert!(tr.bvh_leaves <= c128.cert_max_bvh_leaves);
                assert!(tr.bvh_cands <= c128.cert_max_bvh_cands);
                assert!(tr.exact_hrep_survivors <= c128.cert_max_exact_hrep_survivors);
            }
        }
    }
}
