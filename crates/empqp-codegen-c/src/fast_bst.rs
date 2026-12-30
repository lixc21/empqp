//! Ultra-fast law-deduplicated zero-backtracking binary decision DAG (`fast_bst`).
//!
//! # Architectural Boundary
//! Consumes [`empqp_online::index::preprocess`] (`CanonicalPartition`, `CenteredHalfspaces`,
//! `RegionAabbBounds`, `lp_certified_max_support`, `SupportLpScratch`) and
//! [`empqp_online::index::tondel_ohdd::facet_direct_side_interval`] directly — zero duplicated LP
//! solvers. Builds a minimal-depth, bottom-up DAG-folded decision structure over **unique projected
//! affine control laws** with pre-denormalized physical-coordinate (or auto-shifted) hyperplanes,
//! axis-aligned / sparse split classification, constant/saturated leaf detection, and mathematically
//! verified `clip_prune_saturated` equivalence testing.

use std::collections::{HashMap, VecDeque};

use empqp_core::cpu::fmadd;
use empqp_core::eft::{eft_dot, two_sum};
use empqp_core::lp::{DualSimplexLp, LpStatus, StackLpOutcome, STACK_LP_MAX_D};
use empqp_core::types::ExplicitSolution;
use empqp_online::index::preprocess::{
    CanonicalPartition, CanonicalPlane, CenteredHalfspaces, RegionAabbBounds, SupportLpScratch,
};
use empqp_online::index::tondel_ohdd::facet_direct_side_interval;

use crate::bvh::{quantize_scalar, OutputClipBounds};
use crate::wcet::{FastBstWcetLayout, WcetReport};
use crate::{CodegenBoundaryPolicy, CodegenError, CodegenOptions, ScalarType};

/// Hard safety cap on FastBst recursion depth (matches `OHDD_MAX_DEPTH_LIMIT`; Mode A caps C99
/// `if/else` nesting at 16 via `goto`, and Mode B uses a flat `while` loop).
const MAX_FAST_BST_DEPTH: usize = 63;

/// Classification eps for `F64` table storage (1000x above `1e-11` canonical dedup & LP pad so
/// tangent facets never spiral, yet 10x tighter than `DEFAULT_TOL_F64` to preserve thin 4D–10D regions!).
const FAST_BST_CLASS_EPS_F64: f64 = 1.0e-8;

/// Classification eps for `F32` table storage (matches 24-bit mantissa plane quantization noise
/// across `[-1, 1]^p` in high dimensions).
const FAST_BST_CLASS_EPS_F32: f64 = 1.0e-6;

/// Certified per-channel output clip saturation target for a region under `clip_prune_saturated`.
#[derive(Copy, Clone, Debug, PartialEq)]
enum SatBound {
    None,
    /// Entire region satisfies `u_i(theta) <= lo + tol` for finite `clip_min[i] = lo`.
    Min(f64),
    /// Entire region satisfies `u_i(theta) >= hi - tol` for finite `clip_max[i] = hi`.
    Max(f64),
}

/// Compact internal decision DAG node for [`PreparedFastBst`].
///
/// Child handle encoding:
/// - `< n_nodes`: index into [`PreparedFastBst::nodes`]
/// - `>= n_nodes`: leaf `law_id = child - n_nodes` into [`PreparedFastBst::unique_laws`]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct FastBstNode {
    pub plane_id: u32,
    /// Child taken when `a^T x <= b` (`true` branch).
    pub left: u32,
    /// Child taken when `a^T x > b` (`false` branch).
    pub right: u32,
}

/// Pre-denormalized split hyperplane classification for direct inline branch-compiled C99.
#[derive(Clone, Debug)]
pub(crate) enum FastBstPlane {
    /// Single non-zero coordinate:
    /// - `positive == true`: `t[dim] <= thresh` takes `left`
    /// - `positive == false`: `t[dim] >= thresh` takes `left`
    AxisAligned {
        dim: usize,
        positive: bool,
        thresh: f64,
    },
    /// General or sparse hyperplane: `sum_{(j, a_j)} a_j * t[j] <= rhs` takes `left`.
    Sparse { terms: Vec<(usize, f64)>, rhs: f64 },
}

/// Prepared static `FastBst` controller tables ready for Mode A (inline) or Mode B (table) emission.
#[derive(Clone, Debug)]
pub(crate) struct PreparedFastBst {
    pub p: usize,
    pub n_out: usize,
    /// Compute scalar type (`F64` or `F32`).
    pub scalar: ScalarType,
    /// Storage scalar type (`F64` or `F32`, `<= scalar`).
    pub storage_scalar: ScalarType,
    /// Resolved boundary policy (`Extrapolate`, `Strict`, or `ClampDomain`).
    pub boundary_policy: CodegenBoundaryPolicy,
    /// True when emitting direct inline branch-compiled C99 (Mode A); false for table loop (Mode B).
    pub is_inlined: bool,
    /// True when `theta` is shifted by `theta_shift` (`dt = theta - theta_shift`) to prevent
    /// extreme-offset cancellation; false for pure raw physical coordinates (zero runtime overhead!).
    pub use_shift: bool,
    /// Physical coordinate shift `[p]` (all zeros when `use_shift == false`).
    pub theta_shift: Vec<f64>,
    /// True when `nodes` indices (`plane_id`, `left`, `right`) fit in `uint16_t` (`<= 65535`).
    pub node_idx_u16: bool,
    /// True when `law_rep_region` fits in `uint16_t` (`n_regions <= 65535`).
    pub law_rep_u16: bool,
    /// True when `reg_to_law` fits in `uint16_t` (`n_all_laws <= 65535`).
    pub reg_to_law_u16: bool,
    /// Root handle (`0` when `nodes` non-empty; `law_id` when `nodes.is_empty()`).
    pub root: u32,
    /// BFS-ordered internal DAG nodes (`[n_nodes]`).
    pub nodes: Vec<FastBstNode>,
    /// Flat row-major split planes `[n_planes * (p + 1)]` (`[a_0..a_{p-1}, b]`) in `storage_scalar`.
    pub planes_flat: Vec<f64>,
    /// Pre-classified axis-aligned / sparse planes `[n_planes]` for Mode A inline emission.
    pub planes_meta: Vec<FastBstPlane>,
    /// Number of unique active laws reachable by the decision DAG (`0..n_active_laws`).
    pub n_active_laws: usize,
    /// Contiguous row-major projected affine laws `[n_all_laws * n_out * (p + 1)]` (`[f_0..f_{p-1}, g]`).
    pub unique_laws: Vec<f64>,
    /// Per active law representative original `region_id` (largest Chebyshev radius) `[n_active_laws]`.
    pub law_rep_region: Vec<u32>,
    /// Original `region_id -> law_id` (`0..n_all_laws`) `[n_regions]` for O(1) `_eval_region`.
    pub reg_to_law: Vec<u32>,
}

#[derive(Clone)]
struct ClippedReg {
    orig_r: u32,
    active_idx: usize,
    law_id: u32,
    lb: Vec<f64>,
    ub: Vec<f64>,
    x_int: Vec<f64>,
    clipped: bool,
}

#[derive(Copy, Clone)]
struct PathCut {
    plane_idx: u32,
    /// `-1` => `a^T x <= b`, `+1` => `a^T x >= b`.
    sign: i8,
}

enum RawNode {
    Leaf(u32),
    Branch {
        plane_idx: u32,
        left: usize,
        right: usize,
    },
}

impl PreparedFastBst {
    /// Build a complete, validated, target-quantized `FastBst` controller and exact [`WcetReport`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build(
        sol: &ExplicitSolution,
        out_rows: &[usize],
        centered: &CenteredHalfspaces,
        aabb: &RegionAabbBounds,
        c_eff: &[f64],
        s_eff: &[f64],
        inv_s_eff: &[f64],
        boundary_policy: CodegenBoundaryPolicy,
        output_clip: Option<&OutputClipBounds>,
        extra_clip_bytes: usize,
        opts: &CodegenOptions,
    ) -> Result<(Self, WcetReport), CodegenError> {
        let p = sol.p;
        let n_full = sol.n;
        let n_out = out_rows.len();
        let nr = sol.n_regions;
        let nh = sol.b_reg.len();
        let scalar = opts.scalar;
        let storage_scalar = opts.effective_storage_scalar();
        let stride = p + 1;
        let np = n_full * p;

        // 1. Decide whether raw physical coordinates are well-conditioned or whether an exact
        //    translation `dt = theta - c_eff` is needed to prevent catastrophic cancellation.
        let any_nonzero_center = c_eff.iter().any(|&c| c != 0.0);
        let cond_thresh = if storage_scalar == ScalarType::F32 || scalar == ScalarType::F32 {
            16.0_f64
        } else {
            1024.0_f64
        };
        let mut use_shift = false;
        if any_nonzero_center {
            'check_shift: for r in 0..nr {
                let fz_base = r * np;
                let gz_base = r * n_full;
                for &orig_row in out_rows {
                    let fz_row = &sol.f_z[fz_base + orig_row * p..fz_base + (orig_row + 1) * p];
                    let gz_val = sol.g_z[gz_base + orig_row];
                    if !gz_val.is_finite() || fz_row.iter().any(|v| !v.is_finite()) {
                        return Err(CodegenError::NonFiniteValue {
                            field: "primal_law",
                            index: r * n_full + orig_row,
                        });
                    }
                    let (h1, l1) = eft_dot(fz_row, c_eff);
                    let (s1, e1) = two_sum(gz_val, h1);
                    let g_c = if s1.is_finite() && (e1 + l1).is_finite() {
                        s1 + (e1 + l1)
                    } else {
                        gz_val + h1
                    };
                    if quantize_scalar(gz_val, storage_scalar, "g_hat").is_err()
                        && quantize_scalar(g_c, storage_scalar, "g_hat").is_ok()
                    {
                        use_shift = true;
                        break 'check_shift;
                    }
                    let mut amp_phys = gz_val.abs();
                    let mut amp_cen = g_c.abs();
                    for j in 0..p {
                        let fj = fz_row[j].abs();
                        amp_phys = fmadd(fj, c_eff[j].abs() + s_eff[j], amp_phys);
                        amp_cen = fmadd(fj, s_eff[j], amp_cen);
                    }
                    if amp_phys > cond_thresh * amp_cen.max(1.0e-30) {
                        use_shift = true;
                        break 'check_shift;
                    }
                }
            }
            if !use_shift {
                // Also check whether halfspace shift `a_phys . c_eff` causes severe cancellation.
                let mut a_phys_tmp = vec![0.0_f64; p];
                for h in 0..nh {
                    if centered.inv_row_norm_box[h] <= 0.0 {
                        continue;
                    }
                    let a_hat = &centered.a_hat[h * p..(h + 1) * p];
                    let b_hat = centered.b_hat[h];
                    let mut amp_cen = b_hat.abs();
                    for j in 0..p {
                        a_phys_tmp[j] = a_hat[j] * inv_s_eff[j];
                        amp_cen = fmadd(a_hat[j].abs(), 1.0, amp_cen);
                    }
                    let (dot_hi, dot_lo) = eft_dot(&a_phys_tmp, c_eff);
                    let (s1, e1) = two_sum(b_hat, dot_hi);
                    let b_phys = s1 + (e1 + dot_lo);
                    let mut amp_phys = b_phys.abs();
                    for j in 0..p {
                        amp_phys = fmadd(a_phys_tmp[j].abs(), c_eff[j].abs() + s_eff[j], amp_phys);
                    }
                    if !b_phys.is_finite() || amp_phys > cond_thresh * amp_cen.max(1.0e-30) {
                        use_shift = true;
                        break;
                    }
                }
            }
        }
        let theta_shift: Vec<f64> = if use_shift {
            c_eff.to_vec()
        } else {
            vec![0.0_f64; p]
        };

        // 2. Extract projected physical (or shifted) laws AND scale-invariant normalized centered
        //    laws `(f_hat = F * s_eff, g_center = g + F . c_eff)` for all `nr` original regions,
        //    validate finiteness & storage quantization, and identify clip-saturated regions
        //    (both constant laws touching finite clip bounds AND non-constant laws whose entire
        //    LP range on the region lies beyond a finite tightened clip bound!).
        let law_len = n_out * stride;
        let mut reg_laws_norm = Vec::with_capacity(nr * law_len);
        let mut reg_laws_q = Vec::with_capacity(nr * law_len);
        let mut reg_can_prune = vec![false; nr];
        let mut reg_sat_bounds = vec![SatBound::None; nr * n_out];
        let mut sat_sc = if opts.clip_prune_saturated && output_clip.is_some() {
            Some(SupportLpScratch::new(p))
        } else {
            None
        };
        let mut neg_fhat = vec![0.0_f64; p];

        for r in 0..nr {
            let fz_base = r * np;
            let gz_base = r * n_full;
            let r_lo = &aabb.lo[r * p..(r + 1) * p];
            let r_hi = &aabb.hi[r * p..(r + 1) * p];
            let (a_r, b_r) = centered.region_norm_halfspaces(r);
            let mut all_ch_saturated = opts.clip_prune_saturated && output_clip.is_some();
            for (oi, &orig_row) in out_rows.iter().enumerate() {
                let fz_row = &sol.f_z[fz_base + orig_row * p..fz_base + (orig_row + 1) * p];
                let gz_val = sol.g_z[gz_base + orig_row];
                if !gz_val.is_finite() || fz_row.iter().any(|v| !v.is_finite()) {
                    return Err(CodegenError::NonFiniteValue {
                        field: "primal_law",
                        index: r * n_full + orig_row,
                    });
                }
                let (h1, l1) = eft_dot(fz_row, c_eff);
                let (s1, e1) = two_sum(gz_val, h1);
                let g_center = if s1.is_finite() && (e1 + l1).is_finite() {
                    s1 + (e1 + l1)
                } else {
                    gz_val + h1
                };
                let g_eff = if use_shift { g_center } else { gz_val };

                // Normalized centered law for scale-invariant deduplication & saturation check:
                // sup_{||q_hat||_inf <= 1} |u1(theta) - u2(theta)| = sum_j |df_hat_j| + |dg_center|.
                let f_hat_start = reg_laws_norm.len();
                let mut mn_box = g_center;
                let mut mx_box = g_center;
                let mut row_scale = g_eff.abs();
                for j in 0..p {
                    let f_hat_j = fz_row[j] * s_eff[j];
                    reg_laws_norm.push(f_hat_j);
                    if f_hat_j >= 0.0 {
                        mn_box = fmadd(f_hat_j, r_lo[j], mn_box);
                        mx_box = fmadd(f_hat_j, r_hi[j], mx_box);
                    } else {
                        mn_box = fmadd(f_hat_j, r_hi[j], mn_box);
                        mx_box = fmadd(f_hat_j, r_lo[j], mx_box);
                    }
                    let span_j = if use_shift {
                        s_eff[j]
                    } else {
                        c_eff[j].abs() + s_eff[j]
                    };
                    row_scale = fmadd(fz_row[j].abs(), span_j, row_scale);
                }
                reg_laws_norm.push(g_center);

                if all_ch_saturated {
                    if let Some(cb) = output_clip {
                        let f_hat_slice = &reg_laws_norm[f_hat_start..f_hat_start + p];
                        let mut sat = SatBound::None;
                        // Fast O(p) AABB bound check (subsumes constant laws with 0 LPs!).
                        if let Some(hi) = cb.max[oi] {
                            let hit_tol = (opts.effective_tol() * 10.0 + opts.law_dedup_tol)
                                * hi.abs().max(1.0);
                            if mn_box >= hi - hit_tol {
                                sat = SatBound::Max(hi);
                            }
                        }
                        if sat == SatBound::None {
                            if let Some(lo) = cb.min[oi] {
                                let hit_tol = (opts.effective_tol() * 10.0 + opts.law_dedup_tol)
                                    * lo.abs().max(1.0);
                                if mx_box <= lo + hit_tol {
                                    sat = SatBound::Min(lo);
                                }
                            }
                        }
                        // Exact LP range check if AABB overlaps the clip bound (`mx_box >= hi` or `mn_box <= lo`).
                        if sat == SatBound::None {
                            if let Some(ref mut sc_sat) = sat_sc {
                                if let Some(hi) = cb.max[oi] {
                                    let hit_tol = (opts.effective_tol() * 10.0
                                        + opts.law_dedup_tol)
                                        * hi.abs().max(1.0);
                                    if mx_box >= hi - hit_tol {
                                        for j in 0..p {
                                            neg_fhat[j] = -f_hat_slice[j];
                                        }
                                        if let SupportResult::Bounded(max_neg) =
                                            fast_bst_max_support(
                                                sc_sat, p, a_r, b_r, r_lo, r_hi, &neg_fhat, None,
                                            )
                                        {
                                            let min_val = g_center - max_neg;
                                            if min_val.is_finite() && min_val >= hi - hit_tol {
                                                sat = SatBound::Max(hi);
                                            }
                                        }
                                    }
                                }
                                if sat == SatBound::None {
                                    if let Some(lo) = cb.min[oi] {
                                        let hit_tol = (opts.effective_tol() * 10.0
                                            + opts.law_dedup_tol)
                                            * lo.abs().max(1.0);
                                        if mn_box <= lo + hit_tol {
                                            if let SupportResult::Bounded(max_pos) =
                                                fast_bst_max_support(
                                                    sc_sat,
                                                    p,
                                                    a_r,
                                                    b_r,
                                                    r_lo,
                                                    r_hi,
                                                    f_hat_slice,
                                                    None,
                                                )
                                            {
                                                let max_val = g_center + max_pos;
                                                if max_val.is_finite() && max_val <= lo + hit_tol {
                                                    sat = SatBound::Min(lo);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        if sat == SatBound::None {
                            all_ch_saturated = false;
                        } else {
                            reg_sat_bounds[r * n_out + oi] = sat;
                        }
                    }
                }

                let snap_thresh = 1.0e-14 * row_scale;
                for j in 0..p {
                    let span_j = if use_shift {
                        s_eff[j]
                    } else {
                        c_eff[j].abs() + s_eff[j]
                    };
                    let fj_clean = if snap_thresh > 0.0 && fz_row[j].abs() * span_j < snap_thresh {
                        0.0
                    } else {
                        fz_row[j]
                    };
                    // Validate Jacobian fits in compute scalar and table fits in storage scalar.
                    let _ = quantize_scalar(fj_clean, scalar, "f_z")?;
                    reg_laws_q.push(quantize_scalar(fj_clean, storage_scalar, "f_hat")?);
                }
                let g_clean = if snap_thresh > 0.0 && g_eff.abs() < snap_thresh {
                    0.0
                } else {
                    g_eff
                };
                let _ = quantize_scalar(g_clean, scalar, "g_z")?;
                reg_laws_q.push(quantize_scalar(g_clean, storage_scalar, "g_hat")?);
            }
            reg_can_prune[r] = all_ch_saturated;
        }

        // 3. Determine active region set (applying `clip_prune_saturated` if requested).
        //    Only regions where EVERY output channel is constant (in normalized coordinates) AND
        //    touches a finite clip bound are pruning candidates; unclipped sides are preserved.
        let (active_regions, pruned_regions): (Vec<usize>, Vec<usize>) = if opts
            .clip_prune_saturated
        {
            let mut act = Vec::with_capacity(nr);
            let mut pru = Vec::new();
            for r in 0..nr {
                if reg_can_prune[r] {
                    pru.push(r);
                } else {
                    act.push(r);
                }
            }
            if act.is_empty() {
                // Check if all regions share a single constant law; otherwise cannot prune all.
                let first = &reg_laws_norm[0..law_len];
                let all_same = (1..nr).all(|r| {
                    let row = &reg_laws_norm[r * law_len..(r + 1) * law_len];
                    laws_match_normalized(first, row, n_out, p, opts.law_dedup_tol)
                });
                if all_same {
                    ((0..nr).collect(), Vec::new())
                } else {
                    return Err(CodegenError::InvalidOption(
                            "clip_prune_saturated: all regions are constant/saturated with distinct laws; no unsaturated regions remain to extrapolate from".into(),
                        ));
                }
            } else {
                (act, pru)
            }
        } else {
            ((0..nr).collect(), Vec::new())
        };
        let pruned_saturated = pruned_regions.len();

        // 4. Deduplicate projected laws within `opts.law_dedup_tol` in scale-invariant normalized
        //    center coordinates (preferring largest Chebyshev radius as canonical representative).
        let (mut unique_laws_q, mut law_rep_region, mut active_reg_to_law, mut reg_to_law) =
            deduplicate_laws(
                &active_regions,
                &pruned_regions,
                nr,
                n_out,
                p,
                &reg_laws_norm,
                &reg_laws_q,
                &sol.cheb_radii_norm,
                opts.law_dedup_tol,
            );
        let n_active_laws_init = law_rep_region.len();

        // 5. Build canonical partition with tight `1e-11` dedup tolerance (matching `TondelOhdd`:
        //    prevents `p * dedup_tol` facet drift from creating fake boundary slivers in 4D–10D!)
        //    and optimal unique-law binary decision DAG.
        //    When storing planes in F32, pre-quantize canonical planes (both `a` and `b`, even
        //    when `!use_shift && any_nonzero_center`) BEFORE classification!
        let mut canon = CanonicalPartition::build(centered, 1.0e-11);
        if storage_scalar == ScalarType::F32 {
            for pl in &mut canon.planes {
                quantize_plane_for_f32(pl, c_eff, s_eff, inv_s_eff, use_shift);
            }
        }
        let (
            raw_root,
            raw_nodes,
            extra_planes,
            mut used_active_laws_count,
            dag_merges,
            bfs_nodes,
            used_plane_indices,
        ) = if n_active_laws_init <= 1 {
            (
                0u32,
                Vec::new(),
                Vec::new(),
                1usize,
                0usize,
                Vec::new(),
                Vec::new(),
            )
        } else {
            build_and_fold_dag(
                centered,
                aabb,
                &canon,
                &active_regions,
                &active_reg_to_law,
                n_active_laws_init,
                &sol.cheb_radii_norm,
                c_eff,
                s_eff,
                inv_s_eff,
                use_shift,
                storage_scalar,
                opts.fast_bst_max_nodes,
            )?
        };
        let _ = (&raw_nodes, &mut used_active_laws_count);

        // Compact active laws if any active law was unreachable after degenerate overlap folding
        // (preserving pruned laws at the tail for `_eval_region`).
        let (final_root, final_nodes, n_active_laws, n_all_laws) = compact_active_laws(
            raw_root,
            bfs_nodes,
            n_active_laws_init,
            law_len,
            &mut unique_laws_q,
            &mut law_rep_region,
            &mut reg_to_law,
        );
        // Keep active_reg_to_law silence-free.
        let _ = &mut active_reg_to_law;

        // 6. Pre-denormalize surviving split hyperplanes into physical (or shifted) coordinates via
        //    106-bit EFT, snap relative near-zeros, and classify AxisAligned vs Sparse.
        let n_nodes = final_nodes.len();
        let n_planes = used_plane_indices.len();
        let mut planes_flat = Vec::with_capacity(n_planes * stride);
        let mut planes_meta = Vec::with_capacity(n_planes);

        for &pid_raw in &used_plane_indices {
            let pl = if (pid_raw as usize) < canon.planes.len() {
                &canon.planes[pid_raw as usize]
            } else {
                &extra_planes[pid_raw as usize - canon.planes.len()]
            };
            let (flat_row, meta) = denormalize_plane_eft(
                &pl.a,
                pl.b,
                c_eff,
                s_eff,
                inv_s_eff,
                use_shift,
                storage_scalar,
            )?;
            planes_flat.extend_from_slice(&flat_row);
            planes_meta.push(meta);
        }

        // 7. Compute exact DAG depth and choose Mode A (inline) vs Mode B (table-driven).
        let max_depth = compute_dag_depth(final_root, &final_nodes);
        let is_inlined = opts.inline_node_limit > 0 && p <= 16 && n_nodes <= opts.inline_node_limit;

        let max_child_val = n_nodes.saturating_add(n_active_laws);
        let node_idx_u16 = n_planes <= 65_535 && max_child_val <= 65_535;
        let law_rep_u16 = nr <= 65_535;
        let reg_to_law_u16 = n_all_laws <= 65_535;

        // 8. Compute exact worst-case FLOPs along the DAG.
        let worst_case_flops = compute_fast_bst_wcet_flops(
            final_root,
            &final_nodes,
            &planes_meta,
            &unique_laws_q,
            p,
            n_out,
            n_active_laws,
            max_depth,
            is_inlined,
            use_shift,
        );

        let n_domain_vecs = match boundary_policy {
            CodegenBoundaryPolicy::Extrapolate => usize::from(use_shift),
            CodegenBoundaryPolicy::ClampDomain => 2 + usize::from(use_shift),
            CodegenBoundaryPolicy::Strict => {
                unreachable!("FastBst + Strict must be rejected in CodegenOptions::validate")
            }
            CodegenBoundaryPolicy::Auto => unreachable!("boundary_policy must be resolved"),
        };
        let stack_work_vec = !is_inlined
            && p > 8
            && (use_shift || boundary_policy == CodegenBoundaryPolicy::ClampDomain);
        let inlined_code_bytes_est = if is_inlined {
            estimate_inlined_fast_bst_flash_bytes(
                &final_nodes,
                &planes_meta,
                &unique_laws_q,
                p,
                n_out,
                n_active_laws,
                scalar,
            )
        } else {
            0
        };

        let wcet = WcetReport::compute_fast_bst(
            p,
            n_out,
            nr,
            nh,
            n_nodes,
            n_planes,
            max_depth,
            dag_merges,
            worst_case_flops,
            scalar,
            FastBstWcetLayout {
                is_inlined,
                node_idx_u16,
                law_rep_u16,
                reg_to_law_u16,
                storage_scalar,
                n_domain_vecs,
                n_all_laws,
                n_active_laws,
                pruned_saturated,
                extra_clip_bytes,
                stack_work_vec,
                inlined_code_bytes_est,
            },
        )?;

        let prepared = Self {
            p,
            n_out,
            scalar,
            storage_scalar,
            boundary_policy,
            is_inlined,
            use_shift,
            theta_shift,
            node_idx_u16,
            law_rep_u16,
            reg_to_law_u16,
            root: final_root,
            nodes: final_nodes,
            planes_flat,
            planes_meta,
            n_active_laws,
            unique_laws: unique_laws_q,
            law_rep_region,
            reg_to_law,
        };

        // 9. Mandatory LP polyhedral coverage equivalence proof when `clip_prune_saturated == true`.
        if opts.clip_prune_saturated && pruned_saturated > 0 {
            verify_clip_prune_equivalence_lp(
                &prepared,
                centered,
                aabb,
                &pruned_regions,
                &reg_sat_bounds,
                &reg_laws_norm,
                c_eff,
                s_eff,
                output_clip,
                opts.effective_tol(),
                opts.law_dedup_tol,
            )?;
        }

        Ok((prepared, wcet))
    }

    /// Pure-Rust mirror of the emitted C99 `FastBst` evaluation (matching target compute & storage
    /// scalar precision, shift, inline/table split evaluation, and output clipping).
    #[cfg(test)]
    pub(crate) fn eval_point(
        &self,
        theta: &[f64],
        dom_lo: &[f64],
        dom_hi: &[f64],
        clip: Option<&OutputClipBounds>,
    ) -> (u32, Vec<f64>) {
        let p = self.p;
        let is_f32 = self.scalar == ScalarType::F32;
        let q = |x: f64| -> f64 {
            if is_f32 {
                (x as f32) as f64
            } else {
                x
            }
        };

        let mut t = vec![0.0_f64; p];
        for j in 0..p {
            let mut tj = q(theta[j]);
            if self.boundary_policy == CodegenBoundaryPolicy::ClampDomain {
                let lo = q(dom_lo[j]);
                let hi = q(dom_hi[j]);
                if tj < lo {
                    tj = lo;
                } else if tj > hi {
                    tj = hi;
                }
            }
            if self.use_shift {
                tj = q(tj - q(self.theta_shift[j]));
            }
            t[j] = tj;
        }

        let n_nodes = self.nodes.len() as u32;
        let mut cur = self.root;
        while cur < n_nodes {
            let nd = self.nodes[cur as usize];
            let pid = nd.plane_id as usize;
            let go_left = if self.is_inlined {
                match &self.planes_meta[pid] {
                    FastBstPlane::AxisAligned {
                        dim,
                        positive,
                        thresh,
                    } => {
                        let th = q(*thresh);
                        if *positive {
                            t[*dim] <= th
                        } else {
                            t[*dim] >= th
                        }
                    }
                    FastBstPlane::Sparse { terms, rhs } => {
                        let mut acc = 0.0_f64;
                        for &(j, aj) in terms {
                            acc = q(acc + q(q(aj) * t[j]));
                        }
                        acc <= q(*rhs)
                    }
                }
            } else {
                let pl = &self.planes_flat[pid * (p + 1)..(pid + 1) * (p + 1)];
                let mut dot = 0.0_f64;
                for j in 0..p {
                    dot = q(dot + q(q(pl[j]) * t[j]));
                }
                dot <= q(pl[p])
            };
            cur = if go_left { nd.left } else { nd.right };
        }
        let law_id = cur - n_nodes;
        let mut z = vec![0.0_f64; self.n_out];
        let stride = p + 1;
        let base = (law_id as usize) * self.n_out * stride;
        for i in 0..self.n_out {
            let row = &self.unique_laws[base + i * stride..base + (i + 1) * stride];
            let mut acc = q(row[p]);
            for j in 0..p {
                if row[j] != 0.0 {
                    acc = q(acc + q(q(row[j]) * t[j]));
                }
            }
            if let Some(cb) = clip {
                if let Some(lo) = cb.min[i] {
                    let lo_q = q(lo);
                    if acc < lo_q {
                        acc = lo_q;
                    }
                }
                if let Some(hi) = cb.max[i] {
                    let hi_q = q(hi);
                    if acc > hi_q {
                        acc = hi_q;
                    }
                }
            }
            z[i] = acc;
        }
        (law_id, z)
    }
}

/// Pre-quantize a canonical/synthetic hyperplane `(a, b)` in normalized `q_hat` space so its
/// emitted `f32` physical (or shifted) coefficients match what C99 evaluates at runtime.
fn quantize_plane_for_f32(
    pl: &mut CanonicalPlane,
    c_eff: &[f64],
    s_eff: &[f64],
    inv_s_eff: &[f64],
    use_shift: bool,
) {
    let p = pl.a.len();
    let mut a_phys = vec![0.0_f64; p];
    let mut max_scaled = 0.0_f64;
    for j in 0..p {
        let aj = pl.a[j] * inv_s_eff[j];
        a_phys[j] = aj;
        max_scaled = max_scaled.max((aj * s_eff[j]).abs());
    }
    let snap = 1.0e-13 * max_scaled;
    let mut max_a_abs = 0.0_f64;
    for j in 0..p {
        if max_scaled > 0.0 && (a_phys[j] * s_eff[j]).abs() < snap {
            a_phys[j] = 0.0;
        } else {
            max_a_abs = max_a_abs.max(a_phys[j].abs());
        }
    }
    if !(max_a_abs > 0.0 && max_a_abs.is_finite()) {
        return;
    }
    let b_phys = if use_shift {
        pl.b
    } else {
        let (dot_hi, dot_lo) = eft_dot(&a_phys, c_eff);
        let (s1, e1) = two_sum(pl.b, dot_hi);
        if s1.is_finite() && (e1 + dot_lo).is_finite() {
            s1 + (e1 + dot_lo)
        } else {
            pl.b + dot_hi
        }
    };
    if !b_phys.is_finite() {
        return;
    }
    let inv_m = 1.0 / max_a_abs;
    let mut a_q_phys = vec![0.0_f64; p];
    for j in 0..p {
        let a_f32 = (a_phys[j] * inv_m) as f32;
        if !a_f32.is_finite() {
            return;
        }
        a_q_phys[j] = (a_f32 as f64) * max_a_abs;
    }
    let b_f32 = (b_phys * inv_m) as f32;
    if !b_f32.is_finite() {
        return;
    }
    let b_q_phys = (b_f32 as f64) * max_a_abs;
    let b_hat_q = if use_shift {
        b_q_phys
    } else {
        let (dot_hi, dot_lo) = eft_dot(&a_q_phys, c_eff);
        let (s1, e1) = two_sum(b_q_phys, -dot_hi);
        if s1.is_finite() && (e1 - dot_lo).is_finite() {
            s1 + (e1 - dot_lo)
        } else {
            b_q_phys - dot_hi
        }
    };
    if !b_hat_q.is_finite() {
        return;
    }
    for j in 0..p {
        pl.a[j] = a_q_phys[j] * s_eff[j];
    }
    pl.b = b_hat_q;
}

/// Exact scale-invariant normalized law comparison:
/// guarantees `sup_{||q_hat||_inf <= 1} |u1_i(theta) - u2_i(theta)| = sum_j |df_hat_ij| + |dg_center_i| <= tol`.
#[inline]
fn laws_match_normalized(a: &[f64], b: &[f64], n_out: usize, p: usize, tol: f64) -> bool {
    let stride = p + 1;
    for oi in 0..n_out {
        let base = oi * stride;
        let mut diff = (a[base + p] - b[base + p]).abs();
        for j in 0..p {
            diff += (a[base + j] - b[base + j]).abs();
        }
        if !diff.is_finite() || diff > tol {
            return false;
        }
    }
    true
}

/// Exact weak-duality upper bound for `StackDualSimplex64` (`max dir^T x  s.t.  lp_a x <= lp_b`).
#[allow(clippy::too_many_arguments)]
fn certified_dual_upper_bound(
    p: usize,
    dir: &[f64],
    basis: &[usize],
    y: &[f64],
    lp_a: &[f64],
    lp_b: &[f64],
    box_lo: &[f64],
    box_hi: &[f64],
) -> Option<f64> {
    let mut ub = 0.0_f64;
    let mut at_y = [0.0_f64; STACK_LP_MAX_D];
    for s in 0..p {
        let ys = y[s];
        if !ys.is_finite() || ys < -1.0e-12 {
            return None;
        }
        let ys_pos = ys.max(0.0);
        let row_idx = basis[s];
        ub = fmadd(ys_pos, lp_b[row_idx], ub);
        let row = &lp_a[row_idx * p..(row_idx + 1) * p];
        for j in 0..p {
            at_y[j] = fmadd(ys_pos, row[j], at_y[j]);
        }
    }
    for j in 0..p {
        let rj = dir[j] - at_y[j];
        let (lo_j, hi_j) = if box_lo[j] <= box_hi[j] {
            (box_lo[j], box_hi[j])
        } else {
            (box_hi[j], box_lo[j])
        };
        ub = fmadd(rj, if rj >= 0.0 { hi_j } else { lo_j }, ub);
    }
    ub.is_finite().then_some(ub)
}

#[derive(Copy, Clone, Debug, PartialEq)]
enum SupportResult {
    /// Polytope is certifiably empty (LP infeasible).
    Infeasible,
    /// Certified finite upper bound on `max dir^T x` over the polytope.
    Bounded(f64),
    /// Numerical fallback AABB bound when LP could not certify either optimality or infeasibility.
    Fallback(f64),
}

/// Exact directional LP `max dir^T x  s.t.  a_loc x <= b_loc, box_lo <= x <= box_hi` with
/// explicit `Infeasible` detection (never misclassifying empty polytopes as `aabb_ub`!).
#[allow(clippy::too_many_arguments)]
fn fast_bst_max_support(
    sc: &mut SupportLpScratch,
    p: usize,
    a_loc: &[f64],
    b_loc: &[f64],
    box_lo: &[f64],
    box_hi: &[f64],
    dir: &[f64],
    mut out_x: Option<&mut [f64]>,
) -> SupportResult {
    let mut aabb_ub = 0.0_f64;
    for j in 0..p {
        if box_lo[j] > box_hi[j] + 1.0e-9 {
            return SupportResult::Infeasible;
        }
        let (lo_j, hi_j) = if box_lo[j] <= box_hi[j] {
            (box_lo[j], box_hi[j])
        } else {
            (box_hi[j], box_lo[j])
        };
        let dj = dir[j];
        aabb_ub = fmadd(dj, if dj >= 0.0 { hi_j } else { lo_j }, aabb_ub);
    }
    let k = b_loc.len();
    if k == 0 || p == 0 {
        if let Some(ref mut x_dst) = out_x {
            for j in 0..p {
                x_dst[j] = if dir[j] >= 0.0 {
                    box_hi[j].max(box_lo[j])
                } else {
                    box_lo[j].min(box_hi[j])
                };
            }
        }
        return SupportResult::Bounded(aabb_ub);
    }

    let safe_clamp = |v: f64, lo: f64, hi: f64| -> f64 {
        if lo <= hi {
            v.clamp(lo, hi)
        } else {
            0.5 * (lo + hi)
        }
    };

    if p <= STACK_LP_MAX_D {
        let m_lp = k + 2 * p;
        sc.lp_a.clear();
        sc.lp_b.clear();
        sc.lp_a.reserve(m_lp * p);
        sc.lp_b.reserve(m_lp);
        sc.lp_a.extend_from_slice(a_loc);
        sc.lp_b.extend_from_slice(b_loc);
        for j in 0..p {
            let (lo_j, hi_j) = if box_lo[j] <= box_hi[j] {
                (box_lo[j], box_hi[j])
            } else {
                (box_hi[j], box_lo[j])
            };
            let off1 = sc.lp_a.len();
            sc.lp_a.resize(off1 + p, 0.0);
            sc.lp_a[off1 + j] = 1.0;
            sc.lp_b.push(hi_j);

            let off2 = sc.lp_a.len();
            sc.lp_a.resize(off2 + p, 0.0);
            sc.lp_a[off2 + j] = -1.0;
            sc.lp_b.push(-lo_j);
        }

        sc.sim64.init_dir_box(p, k, dir, &sc.lp_b);
        let st = sc.sim64.run_phase2(&sc.lp_a, &sc.lp_b, m_lp, 96, |_| false);
        if st == StackLpOutcome::Optimal
            && sc
                .sim64
                .extract_basis_dual_for_dir(dir, 1.0e-10, &mut sc.y_buf[..p])
        {
            if let Some(ub) = certified_dual_upper_bound(
                p,
                dir,
                sc.sim64.basis(),
                &sc.y_buf[..p],
                &sc.lp_a,
                &sc.lp_b,
                box_lo,
                box_hi,
            ) {
                if let Some(ref mut x_dst) = out_x {
                    let x = sc.sim64.x();
                    for j in 0..p {
                        x_dst[j] = safe_clamp(x[j], box_lo[j], box_hi[j]);
                    }
                }
                return SupportResult::Bounded(ub.min(aabb_ub));
            }
        }
        // Any non-optimal outcome (including `DualUnbounded` = primal infeasible!) falls through
        // to exact two-phase `DualSimplexLp` to obtain a certified `Infeasible` or `Optimal`.
    }

    sc.c_buf.resize(p, 0.0);
    for j in 0..p {
        sc.c_buf[j] = -dir[j];
    }
    let mut lo_clean = vec![0.0_f64; p];
    let mut hi_clean = vec![0.0_f64; p];
    for j in 0..p {
        if box_lo[j] <= box_hi[j] {
            lo_clean[j] = box_lo[j];
            hi_clean[j] = box_hi[j];
        } else {
            let m = 0.5 * (box_lo[j] + box_hi[j]);
            lo_clean[j] = m;
            hi_clean[j] = m;
        }
    }
    sc.lp_fallback
        .reset_with_box_bounds_in_place(p, &sc.c_buf, a_loc, b_loc, &lo_clean, &hi_clean);
    let cert = sc.lp_fallback.solve();
    match cert.status {
        LpStatus::Infeasible => SupportResult::Infeasible,
        LpStatus::Optimal if cert.objective.is_finite() => {
            if let Some(ref mut x_dst) = out_x {
                if cert.x.len() == p {
                    for j in 0..p {
                        x_dst[j] = safe_clamp(cert.x[j], lo_clean[j], hi_clean[j]);
                    }
                }
            }
            let slack = 1.0e-11 * (1.0 + cert.objective.abs());
            SupportResult::Bounded((-cert.objective + slack).min(aabb_ub))
        }
        _ => SupportResult::Fallback(aabb_ub),
    }
}

/// Certified LP polyhedral coverage equivalence proof for `clip_prune_saturated`:
/// pushes every pruned region `R_sat` down the final emitted decision DAG, intersecting with each
/// split hyperplane, and proves via exact `DualSimplexLp` on every non-empty leaf intersection
/// `Q = R_sat ∩ Leaf(L_k)` and every output channel `i` that `clip(L_k(theta)) == g_sat` everywhere
/// in `Q` within relative tolerance `effective_tol * 10 * scale_i.max(1e-12)`.
#[allow(clippy::too_many_arguments)]
fn verify_clip_prune_equivalence_lp(
    fbst: &PreparedFastBst,
    centered: &CenteredHalfspaces,
    aabb: &RegionAabbBounds,
    pruned_regions: &[usize],
    reg_sat_bounds: &[SatBound],
    reg_laws_norm: &[f64],
    c_eff: &[f64],
    s_eff: &[f64],
    output_clip: Option<&OutputClipBounds>,
    eff_tol: f64,
    law_dedup_tol: f64,
) -> Result<(), CodegenError> {
    let p = fbst.p;
    let n_out = fbst.n_out;
    let stride = p + 1;
    let law_len = n_out * stride;
    let n_nodes = fbst.nodes.len();
    let is_f32 = fbst.scalar == ScalarType::F32;
    let q_comp = |x: f64| -> f64 {
        if is_f32 {
            (x as f32) as f64
        } else {
            x
        }
    };
    let delta_c: Vec<f64> = (0..p).map(|j| c_eff[j] - fbst.theta_shift[j]).collect();

    // Pre-convert every emitted C99 split plane into normalized `q_hat` space (`a_q . q <= b_q`).
    let n_planes = fbst.planes_meta.len();
    let mut dag_planes_q: Vec<(Vec<f64>, f64)> = Vec::with_capacity(n_planes);
    for pid in 0..n_planes {
        let mut a_c = vec![0.0_f64; p];
        let b_c: f64;
        if fbst.is_inlined {
            match &fbst.planes_meta[pid] {
                FastBstPlane::AxisAligned {
                    dim,
                    positive,
                    thresh,
                } => {
                    let th = q_comp(*thresh);
                    if *positive {
                        a_c[*dim] = 1.0;
                        b_c = th;
                    } else {
                        a_c[*dim] = -1.0;
                        b_c = -th;
                    }
                }
                FastBstPlane::Sparse { terms, rhs } => {
                    for &(j, aj) in terms {
                        a_c[j] = q_comp(aj);
                    }
                    b_c = q_comp(*rhs);
                }
            }
        } else {
            let pl = &fbst.planes_flat[pid * stride..(pid + 1) * stride];
            for j in 0..p {
                a_c[j] = q_comp(pl[j]);
            }
            b_c = q_comp(pl[p]);
        }
        let mut a_q = vec![0.0_f64; p];
        let mut norm2 = 0.0_f64;
        for j in 0..p {
            let v = a_c[j] * s_eff[j];
            a_q[j] = v;
            norm2 = fmadd(v, v, norm2);
        }
        let (dh, dl) = eft_dot(&a_c, &delta_c);
        let (s1, e1) = two_sum(b_c, -dh);
        let b_q_raw = if s1.is_finite() && (e1 - dl).is_finite() {
            s1 + (e1 - dl)
        } else {
            b_c - dh
        };
        let norm = norm2.sqrt();
        if norm > 0.0 && norm.is_finite() {
            let inv = 1.0 / norm;
            for v in &mut a_q {
                *v *= inv;
            }
            dag_planes_q.push((a_q, b_q_raw * inv));
        } else {
            dag_planes_q.push((a_q, b_q_raw));
        }
    }

    // Pre-convert every active emitted unique law into normalized `q_hat` space (`f_q . q + g_q`).
    let mut active_laws_q: Vec<f64> = Vec::with_capacity(fbst.n_active_laws * law_len);
    let mut f_c_buf = vec![0.0_f64; p];
    for lid in 0..fbst.n_active_laws {
        let base = lid * law_len;
        for oi in 0..n_out {
            let row = &fbst.unique_laws[base + oi * stride..base + (oi + 1) * stride];
            for j in 0..p {
                f_c_buf[j] = q_comp(row[j]);
                active_laws_q.push(f_c_buf[j] * s_eff[j]);
            }
            let g_c = q_comp(row[p]);
            let (dh, dl) = eft_dot(&f_c_buf, &delta_c);
            let (s1, e1) = two_sum(g_c, dh);
            let g_q = if s1.is_finite() && (e1 + dl).is_finite() {
                s1 + (e1 + dl)
            } else {
                g_c + dh
            };
            active_laws_q.push(g_q);
        }
    }

    let mut sc = SupportLpScratch::new(p);
    let mut neg_dir = vec![0.0_f64; p];
    let mut c_obj = vec![0.0_f64; p];
    const MAX_LEAF_CHECKS_PER_REGION: usize = 4096;

    for &r in pruned_regions {
        let (a_r, b_r) = centered.region_norm_halfspaces(r);
        let init_lb = aabb.lo[r * p..(r + 1) * p].to_vec();
        let init_ub = aabb.hi[r * p..(r + 1) * p].to_vec();
        let mut init_a = Vec::with_capacity((b_r.len() + 32) * p);
        let mut init_b = Vec::with_capacity(b_r.len() + 32);
        init_a.extend_from_slice(a_r);
        init_b.extend_from_slice(b_r);

        // Iterative DAG descent carrying the exact intersected polytope `Q = R_sat ∩ cuts`.
        let mut work: Vec<(u32, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>)> =
            vec![(fbst.root, init_a, init_b, init_lb, init_ub)];
        let mut leaf_checks = 0usize;

        while let Some((node, a_cur, b_cur, lb_cur, ub_cur)) = work.pop() {
            if (node as usize) < n_nodes {
                let nd = fbst.nodes[node as usize];
                let (ref a_q, b_q) = dag_planes_q[nd.plane_id as usize];

                // Quick interval filter before invoking LP.
                let mut mn_box = 0.0_f64;
                let mut mx_box = 0.0_f64;
                for j in 0..p {
                    let aj = a_q[j];
                    if aj >= 0.0 {
                        mn_box = fmadd(aj, lb_cur[j], mn_box);
                        mx_box = fmadd(aj, ub_cur[j], mx_box);
                    } else {
                        mn_box = fmadd(aj, ub_cur[j], mn_box);
                        mx_box = fmadd(aj, lb_cur[j], mx_box);
                    }
                }
                if mx_box <= b_q + 1.0e-10 {
                    // Entire polytope lies on Left (`<= b_q`).
                    work.push((nd.left, a_cur, b_cur, lb_cur, ub_cur));
                    continue;
                }
                if mn_box > b_q + 1.0e-9 {
                    // Entire polytope lies strictly on Right (`> b_q`).
                    work.push((nd.right, a_cur, b_cur, lb_cur, ub_cur));
                    continue;
                }

                // Exact LP support checks on `Q` for Left (`min <= b_q + 1e-10`) and Right (`max > b_q + 1e-9`).
                let max_res =
                    fast_bst_max_support(&mut sc, p, &a_cur, &b_cur, &lb_cur, &ub_cur, a_q, None);
                if max_res == SupportResult::Infeasible {
                    continue;
                }
                let max_val = match max_res {
                    SupportResult::Bounded(v) | SupportResult::Fallback(v) => v,
                    SupportResult::Infeasible => unreachable!(),
                };
                for j in 0..p {
                    neg_dir[j] = -a_q[j];
                }
                let min_res = fast_bst_max_support(
                    &mut sc, p, &a_cur, &b_cur, &lb_cur, &ub_cur, &neg_dir, None,
                );
                if min_res == SupportResult::Infeasible {
                    continue;
                }
                let min_val = match min_res {
                    SupportResult::Bounded(v) | SupportResult::Fallback(v) => -v,
                    SupportResult::Infeasible => unreachable!(),
                };

                let go_left = min_val <= b_q + 1.0e-10;
                let go_right = max_val > b_q + 1.0e-9;

                if go_right {
                    let mut lb_r = lb_cur.clone();
                    let mut ub_r = ub_cur.clone();
                    if tighten_box_by_cut(&mut lb_r, &mut ub_r, a_q, b_q, 1) {
                        let mut a_r_next = a_cur.clone();
                        let mut b_r_next = b_cur.clone();
                        for &aj in a_q {
                            a_r_next.push(-aj);
                        }
                        b_r_next.push(-b_q);
                        work.push((nd.right, a_r_next, b_r_next, lb_r, ub_r));
                    }
                }
                if go_left {
                    let mut lb_l = lb_cur;
                    let mut ub_l = ub_cur;
                    if tighten_box_by_cut(&mut lb_l, &mut ub_l, a_q, b_q, -1) {
                        let mut a_l_next = a_cur;
                        let mut b_l_next = b_cur;
                        a_l_next.extend_from_slice(a_q);
                        b_l_next.push(b_q);
                        work.push((nd.left, a_l_next, b_l_next, lb_l, ub_l));
                    }
                }
                continue;
            }

            // Reached leaf `law_id`: prove exact equivalence over the entire polytope `Q` via LP!
            leaf_checks += 1;
            if leaf_checks > MAX_LEAF_CHECKS_PER_REGION {
                return Err(CodegenError::InvalidOption(format!(
                    "clip_prune_saturated LP equivalence proof exceeded {MAX_LEAF_CHECKS_PER_REGION} leaf intersections on region {r}"
                )));
            }
            let law_id = (node as usize) - n_nodes;
            let law_base = law_id * law_len;
            let orig_base = r * law_len;

            for oi in 0..n_out {
                let f_q = &active_laws_q[law_base + oi * stride..law_base + oi * stride + p];
                let g_q = active_laws_q[law_base + oi * stride + p];
                let g_sat = reg_laws_norm[orig_base + oi * stride + p];
                let sat_b = reg_sat_bounds[r * n_out + oi];

                let clip_lo = output_clip.and_then(|cb| cb.min[oi]);
                let clip_hi = output_clip.and_then(|cb| cb.max[oi]);
                let law_amp = g_q.abs() + f_q.iter().map(|v| v.abs()).sum::<f64>();
                let mut scale_i = g_sat.abs().max(law_amp);
                if let Some(lo) = clip_lo {
                    scale_i = scale_i.max(lo.abs());
                }
                if let Some(hi) = clip_hi {
                    scale_i = scale_i.max(hi.abs());
                }
                let rel_tol = (eff_tol * 10.0) * scale_i.max(1.0e-12);
                let hit_tol = (eff_tol * 10.0 + law_dedup_tol) * g_sat.abs().max(1.0);
                let hits_hi = matches!(sat_b, SatBound::Max(_))
                    || clip_hi.is_some_and(|hi| (g_sat - hi).abs() <= hit_tol);
                let hits_lo = matches!(sat_b, SatBound::Min(_))
                    || clip_lo.is_some_and(|lo| (g_sat - lo).abs() <= hit_tol);

                // Exact min_{q in Q} (f_q . q + g_q) via DualSimplexLp (minimizes +f_q . q).
                let solve_min = |sc_lp: &mut SupportLpScratch,
                                 obj: &[f64]|
                 -> Result<Option<f64>, CodegenError> {
                    sc_lp
                        .lp_fallback
                        .reset_with_box_bounds_in_place(p, obj, &a_cur, &b_cur, &lb_cur, &ub_cur);
                    let cert = sc_lp.lp_fallback.solve();
                    match cert.status {
                            LpStatus::Infeasible => Ok(None),
                            LpStatus::Optimal if cert.objective.is_finite() => {
                                Ok(Some(cert.objective))
                            }
                            other => Err(CodegenError::InvalidOption(format!(
                                "clip_prune_saturated LP verification failed to certify optimality on region {r}, output {oi} (LP status: {other:?})"
                            ))),
                        }
                };

                if hits_hi {
                    let hi = clip_hi.unwrap();
                    let Some(min_dot) = solve_min(&mut sc, f_q)? else {
                        // Polytope `Q` is empty -> vacuously equivalent!
                        break;
                    };
                    let min_val = min_dot + g_q;
                    if !min_val.is_finite() || min_val < hi - rel_tol {
                        return Err(CodegenError::InvalidOption(format!(
                            "clip_prune_saturated is not mathematically equivalent on region {r}, output {oi}: extrapolated min {min_val:.6e} < clip_max {hi:.6e} - tol {rel_tol:.3e}"
                        )));
                    }
                } else if hits_lo {
                    let lo = clip_lo.unwrap();
                    for j in 0..p {
                        c_obj[j] = -f_q[j];
                    }
                    let Some(min_neg_dot) = solve_min(&mut sc, &c_obj)? else {
                        break;
                    };
                    let max_val = -min_neg_dot + g_q;
                    if !max_val.is_finite() || max_val > lo + rel_tol {
                        return Err(CodegenError::InvalidOption(format!(
                            "clip_prune_saturated is not mathematically equivalent on region {r}, output {oi}: extrapolated max {max_val:.6e} > clip_min {lo:.6e} + tol {rel_tol:.3e}"
                        )));
                    }
                } else {
                    let Some(min_dot) = solve_min(&mut sc, f_q)? else {
                        break;
                    };
                    for j in 0..p {
                        c_obj[j] = -f_q[j];
                    }
                    let Some(min_neg_dot) = solve_min(&mut sc, &c_obj)? else {
                        break;
                    };
                    let min_val = min_dot + g_q;
                    let max_val = -min_neg_dot + g_q;
                    if !min_val.is_finite()
                        || !max_val.is_finite()
                        || min_val < g_sat - rel_tol
                        || max_val > g_sat + rel_tol
                    {
                        return Err(CodegenError::InvalidOption(format!(
                            "clip_prune_saturated is not mathematically equivalent on region {r}, output {oi}: range [{min_val:.6e}, {max_val:.6e}] deviates from {g_sat:.6e} beyond tol {rel_tol:.3e}"
                        )));
                    }
                }
            }
        }
    }

    Ok(())
}

/// Deduplicate projected laws within `tol` in scale-invariant normalized center coordinates
/// (`sum_j |df_hat_ij| + |dg_center_i| <= tol`), keeping the largest-Chebyshev-radius region
/// as canonical representative for each unique law.
#[allow(clippy::too_many_arguments)]
fn deduplicate_laws(
    active_regions: &[usize],
    pruned_regions: &[usize],
    nr: usize,
    n_out: usize,
    p: usize,
    reg_laws_norm: &[f64],
    reg_laws_q: &[f64],
    cheb_radii: &[f64],
    tol: f64,
) -> (Vec<f64>, Vec<u32>, Vec<u32>, Vec<u32>) {
    let law_len = n_out * (p + 1);
    // Sort active regions by descending Chebyshev radius so best-conditioned regions seed representatives.
    let mut act_order: Vec<usize> = (0..active_regions.len()).collect();
    act_order.sort_by(|&a, &b| {
        let ra = cheb_radii[active_regions[a]];
        let rb = cheb_radii[active_regions[b]];
        rb.partial_cmp(&ra)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| active_regions[a].cmp(&active_regions[b]))
    });

    let mut unique_norm: Vec<f64> = Vec::new();
    let mut unique_q: Vec<f64> = Vec::new();
    let mut law_rep_region: Vec<u32> = Vec::new();
    let mut active_reg_to_law = vec![0u32; active_regions.len()];
    let mut reg_to_law = vec![0u32; nr];

    // Grid-bucket hash on first `min(law_len, 4)` normalized coordinates with `±1` neighbor search;
    // coefficients exceeding safe integer quantization range fall into a dedicated linear list
    // (`large_bucket_ids`) so hashing NEVER degrades or misses nearby large-magnitude laws!
    let qstep = if tol > 0.0 {
        (2.0 * tol).max(1.0e-15)
    } else {
        0.0
    };
    let mut buckets: HashMap<u64, Vec<u32>> = HashMap::new();
    let mut large_bucket_ids: Vec<u32> = Vec::new();
    let key_dims = law_len.min(4);
    const MAX_QUANT_MAG: f64 = 4.0e15;

    let hash_slice = |vals: &[i64]| -> u64 {
        let mut h = 1469598103934665603u64;
        for &v in vals {
            h ^= (v as u64)
                .wrapping_add(0x9E37_79B9_7F4A_7C15)
                .wrapping_add(h << 6)
                .wrapping_add(h >> 2);
        }
        h
    };

    let mut find_or_insert = |r: usize| -> (u32, bool) {
        let cand = &reg_laws_norm[r * law_len..(r + 1) * law_len];
        let n_cur = unique_norm.len() / law_len;
        let cand_is_large = qstep > 0.0
            && (0..key_dims).any(|d| {
                let s = cand[d] / qstep;
                !s.is_finite() || s.abs() >= MAX_QUANT_MAG
            });

        if n_cur <= 64 || cand_is_large {
            for lid in 0..n_cur {
                let rep = &unique_norm[lid * law_len..(lid + 1) * law_len];
                if laws_match_normalized(cand, rep, n_out, p, tol) {
                    return (lid as u32, false);
                }
            }
        } else if qstep == 0.0 {
            let mut key = [0i64; 4];
            for d in 0..key_dims {
                let v = if cand[d] == 0.0 { 0.0 } else { cand[d] };
                key[d] = v.to_bits() as i64;
            }
            if let Some(list) = buckets.get(&hash_slice(&key[..key_dims])) {
                for &lid in list {
                    let rep = &unique_norm[lid as usize * law_len..(lid as usize + 1) * law_len];
                    if laws_match_normalized(cand, rep, n_out, p, tol) {
                        return (lid, false);
                    }
                }
            }
        } else {
            let mut base_q = [0i64; 4];
            for d in 0..key_dims {
                base_q[d] = (cand[d] / qstep).round() as i64;
            }
            let total_probes = 3usize.pow(key_dims as u32);
            let mut probe = [0i64; 4];
            for mut code in 0..total_probes {
                for d in 0..key_dims {
                    let delta = (code % 3) as i64 - 1;
                    code /= 3;
                    probe[d] = base_q[d].saturating_add(delta);
                }
                if let Some(list) = buckets.get(&hash_slice(&probe[..key_dims])) {
                    for &lid in list {
                        let rep =
                            &unique_norm[lid as usize * law_len..(lid as usize + 1) * law_len];
                        if laws_match_normalized(cand, rep, n_out, p, tol) {
                            return (lid, false);
                        }
                    }
                }
            }
            // Also check any overflow-range representatives safely.
            for &lid in &large_bucket_ids {
                let rep = &unique_norm[lid as usize * law_len..(lid as usize + 1) * law_len];
                if laws_match_normalized(cand, rep, n_out, p, tol) {
                    return (lid, false);
                }
            }
        }

        let new_id = n_cur as u32;
        unique_norm.extend_from_slice(cand);
        unique_q.extend_from_slice(&reg_laws_q[r * law_len..(r + 1) * law_len]);
        if cand_is_large {
            large_bucket_ids.push(new_id);
        } else {
            let mut bq = [0i64; 4];
            for d in 0..key_dims {
                if qstep == 0.0 {
                    let v = if cand[d] == 0.0 { 0.0 } else { cand[d] };
                    bq[d] = v.to_bits() as i64;
                } else {
                    bq[d] = (cand[d] / qstep).round() as i64;
                }
            }
            buckets
                .entry(hash_slice(&bq[..key_dims]))
                .or_default()
                .push(new_id);
        }
        (new_id, true)
    };

    for &ai in &act_order {
        let r = active_regions[ai];
        let (lid, is_new) = find_or_insert(r);
        if is_new {
            law_rep_region.push(r as u32);
        }
        active_reg_to_law[ai] = lid;
        reg_to_law[r] = lid;
    }

    // Append deduplicated pruned laws at the tail (`n_active_laws..n_all_laws`) so `_eval_region`
    // stays 100% exact for every original `region_id in 0..nr`.
    for &r in pruned_regions {
        let (lid, _is_new) = find_or_insert(r);
        reg_to_law[r] = lid;
    }

    (unique_q, law_rep_region, active_reg_to_law, reg_to_law)
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum RegionSide {
    /// Clipped polytope `P_r ∩ path_cuts` is certifiably empty (ghost region) — prune immediately!
    Empty,
    /// Lies on `a^T x <= b + eps`.
    Left,
    /// Lies on `a^T x >= b - eps`.
    Right,
    /// Strictly straddles both sides (`min < b - eps` and `max > b + eps`).
    Both,
}

/// Build the local constraint matrix `(a_loc, b_loc)` for `P_r ∩ path_cuts` (with `1e-9` pad on
/// original region facets and `cut_pad` on active path cuts).
#[allow(clippy::too_many_arguments)]
fn build_clipped_constraints(
    centered: &CenteredHalfspaces,
    canon: &CanonicalPartition,
    extra_planes: &[CanonicalPlane],
    cr: &ClippedReg,
    path_cuts: &[PathCut],
    use_path_cuts: bool,
    cut_pad: f64,
) -> (Vec<f64>, Vec<f64>) {
    let p = centered.p;
    let r = cr.orig_r as usize;
    let (a_r, b_r) = centered.region_norm_halfspaces(r);
    let mut a_loc = Vec::with_capacity((b_r.len() + path_cuts.len()) * p);
    let mut b_loc = Vec::with_capacity(b_r.len() + path_cuts.len());
    a_loc.extend_from_slice(a_r);
    for &bv in b_r {
        b_loc.push(bv + 1.0e-11);
    }
    let n_canon = canon.planes.len();
    if use_path_cuts && cr.clipped {
        for pc in path_cuts {
            let cpl = if (pc.plane_idx as usize) < n_canon {
                &canon.planes[pc.plane_idx as usize]
            } else {
                &extra_planes[pc.plane_idx as usize - n_canon]
            };
            let mult = if pc.sign < 0 { 1.0 } else { -1.0 };
            let mut mx_cut = -mult * cpl.b;
            for j in 0..p {
                let aj = mult * cpl.a[j];
                mx_cut = fmadd(aj, if aj >= 0.0 { cr.ub[j] } else { cr.lb[j] }, mx_cut);
            }
            if mx_cut <= cut_pad {
                continue;
            }
            for j in 0..p {
                a_loc.push(mult * cpl.a[j]);
            }
            b_loc.push(mult * cpl.b + cut_pad);
        }
    }
    (a_loc, b_loc)
}

/// Compute the exact Chebyshev radius `r*` of the clipped region `P_r ∩ path_cuts` via a
/// `(p + 1)`-variable LP (`max r  s.t.  a_h^T x + ||a_h||_2 * r <= b_h`), returning `true` iff
/// `r* > min(class_eps, 0.5 * norm_cheb_radii[r])`.
///
/// Using an explicit `max r` Chebyshev LP avoids `c = 0` feasibility-tolerance fuzziness where a
/// zero-volume flat face (`r* = 0`) could slip past `A x <= b - 1e-8` within simplex tolerance.
/// By Zero-Gap Separation Duality, any pair of disjoint regions with `r* > class_eps` is
/// guaranteed separable at `class_eps` (and `2 * class_eps`) by `find_lp_separating_hyperplane`!
fn is_clipped_reg_nonempty(
    centered: &CenteredHalfspaces,
    canon: &CanonicalPartition,
    extra_planes: &[CanonicalPlane],
    cr: &ClippedReg,
    path_cuts: &[PathCut],
    class_eps: f64,
    _sc: &mut SupportLpScratch,
) -> bool {
    if path_cuts.is_empty() {
        return true;
    }
    let p = centered.p;
    let d = p + 1;
    let r = cr.orig_r as usize;
    let (a_r, b_r) = centered.region_norm_halfspaces(r);
    let n_canon = canon.planes.len();
    let thresh = class_eps.min(0.5 * centered.norm_cheb_radii[r].max(0.0));

    let mut a_all = Vec::with_capacity((b_r.len() + path_cuts.len() + 2 * p) * d);
    let mut b_all = Vec::with_capacity(b_r.len() + path_cuts.len() + 2 * p);
    let mut push_row = |row: &[f64], rhs: f64| {
        let mut n2 = 0.0_f64;
        for &v in row {
            n2 = fmadd(v, v, n2);
        }
        let nrm = n2.sqrt();
        if !(nrm > 1.0e-15 && nrm.is_finite() && rhs.is_finite()) {
            return;
        }
        let inv = 1.0 / nrm;
        for &v in row {
            a_all.push(v * inv);
        }
        a_all.push(1.0); // +1.0 * r <= rhs / ||a||_2
        b_all.push(rhs * inv);
    };

    for h in 0..b_r.len() {
        push_row(&a_r[h * p..(h + 1) * p], b_r[h]);
    }
    for pc in path_cuts {
        let cpl = if (pc.plane_idx as usize) < n_canon {
            &canon.planes[pc.plane_idx as usize]
        } else {
            &extra_planes[pc.plane_idx as usize - n_canon]
        };
        let mult = if pc.sign < 0 { 1.0 } else { -1.0 };
        let row: Vec<f64> = cpl.a.iter().map(|&v| mult * v).collect();
        push_row(&row, mult * cpl.b);
    }
    let mut e_row = vec![0.0_f64; p];
    for j in 0..p {
        if cr.lb[j] > cr.ub[j] + 1.0e-9 {
            return false;
        }
        let (lo_j, hi_j) = if cr.lb[j] <= cr.ub[j] {
            (cr.lb[j], cr.ub[j])
        } else {
            let m = 0.5 * (cr.lb[j] + cr.ub[j]);
            (m, m)
        };
        e_row[j] = 1.0;
        push_row(&e_row, hi_j);
        e_row[j] = -1.0;
        push_row(&e_row, -lo_j);
        e_row[j] = 0.0;
    }

    let mut c_obj = vec![0.0_f64; d];
    c_obj[p] = -1.0; // min -r == max r
    let mut lp = DualSimplexLp::new(d, &c_obj, &a_all, &b_all);
    let cert = lp.solve();
    if cert.status != LpStatus::Optimal || !cert.objective.is_finite() {
        return false;
    }
    let r_star = -cert.objective;
    r_star > thresh
}

/// Exact 4-stage classification of a clipped region against normalized hyperplane `pl`
/// with explicit `RegionSide::Empty` detection when `P_r ∩ path_cuts` is LP-infeasible!
#[allow(clippy::too_many_arguments)]
fn classify_clipped_region(
    centered: &CenteredHalfspaces,
    aabb: &RegionAabbBounds,
    canon: &CanonicalPartition,
    extra_planes: &[CanonicalPlane],
    cr: &ClippedReg,
    plane_idx: u32,
    pl: &CanonicalPlane,
    path_cuts: &[PathCut],
    use_path_cuts: bool,
    class_eps: f64,
    sc: &mut SupportLpScratch,
    x_l_out: Option<&mut [f64]>,
    x_r_out: Option<&mut [f64]>,
) -> RegionSide {
    let p = centered.p;
    let r = cr.orig_r as usize;
    let eps = class_eps;

    // Early box emptiness check.
    for j in 0..p {
        if cr.lb[j] > cr.ub[j] + 1.0e-9 {
            return RegionSide::Empty;
        }
    }

    // Stage 0: Canonical facet O(1) lookup (valid for unclipped or feasible clipped regions).
    if (plane_idx as usize) < canon.planes.len() {
        let f0 = canon.facet_offsets[r] as usize;
        let f1 = canon.facet_offsets[r + 1] as usize;
        for fref in &canon.region_facets[f0..f1] {
            if fref.plane_id == plane_idx {
                return if fref.sign < 0 {
                    RegionSide::Left
                } else {
                    RegionSide::Right
                };
            }
        }
    }

    // Stage 1: Clipped-AABB interval bound.
    let mut mn = -pl.b;
    let mut mx = -pl.b;
    for j in 0..p {
        let aj = pl.a[j];
        if aj >= 0.0 {
            mn = fmadd(aj, cr.lb[j], mn);
            mx = fmadd(aj, cr.ub[j], mx);
        } else {
            mn = fmadd(aj, cr.ub[j], mn);
            mx = fmadd(aj, cr.lb[j], mx);
        }
    }
    if mx <= eps && mn >= -eps {
        return if -mn >= mx {
            RegionSide::Left
        } else {
            RegionSide::Right
        };
    }
    if mx <= eps {
        return RegionSide::Left;
    }
    if mn >= -eps {
        return RegionSide::Right;
    }

    // Stage 2: Provably sound tilted-facet interval check.
    let (a_r, b_r) = centered.region_norm_halfspaces(r);
    if !b_r.is_empty() {
        if let Some(side) =
            facet_direct_side_interval(p, a_r, b_r, &cr.lb, &cr.ub, &pl.a, pl.b, eps)
        {
            return if side < 0 {
                RegionSide::Left
            } else {
                RegionSide::Right
            };
        }
    }

    let mut dc = -pl.b;
    for j in 0..p {
        dc = fmadd(pl.a[j], cr.x_int[j], dc);
    }

    // Stage 3: Unclipped Chebyshev ball & extreme vertex strict crossing test.
    if !cr.clipped {
        let cheb_r = centered.norm_cheb_radii[r];
        if dc.abs() < cheb_r - eps {
            if let (Some(xl), Some(xr)) = (x_l_out, x_r_out) {
                let rad_rem = 0.5 * (cheb_r - dc.abs()).max(0.0);
                for j in 0..p {
                    let on_pl = cr.x_int[j] - dc * pl.a[j];
                    xl[j] = on_pl - rad_rem * pl.a[j];
                    xr[j] = on_pl + rad_rem * pl.a[j];
                }
            }
            return RegionSide::Both;
        }
        if aabb.extreme_verts.len() == centered.n_regions * 2 * p * p {
            let ev_base = r * 2 * p * p;
            let mut min_dv = dc;
            let mut max_dv = dc;
            let mut v_neg = None;
            let mut v_pos = None;
            for v in 0..(2 * p) {
                let vp = &aabb.extreme_verts[ev_base + v * p..ev_base + (v + 1) * p];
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
            if min_dv < -1.0e-5 && max_dv > 1.0e-5 {
                if let (Some(xl), Some(xr)) = (x_l_out, x_r_out) {
                    if dc < -1.0e-5 {
                        xl.copy_from_slice(&cr.x_int);
                    } else if let Some(vn) = v_neg {
                        let vp = &aabb.extreme_verts[ev_base + vn * p..ev_base + (vn + 1) * p];
                        let t_mid = 0.5 * (dc / (dc - min_dv) + 1.0);
                        for j in 0..p {
                            xl[j] = cr.x_int[j] + t_mid * (vp[j] as f64 - cr.x_int[j]);
                        }
                    } else {
                        xl.copy_from_slice(&cr.x_int);
                    }
                    if dc > 1.0e-5 {
                        xr.copy_from_slice(&cr.x_int);
                    } else if let Some(vp_i) = v_pos {
                        let vp = &aabb.extreme_verts[ev_base + vp_i * p..ev_base + (vp_i + 1) * p];
                        let t_mid = 0.5 * ((-dc) / (max_dv - dc) + 1.0);
                        for j in 0..p {
                            xr[j] = cr.x_int[j] + t_mid * (vp[j] as f64 - cr.x_int[j]);
                        }
                    } else {
                        xr.copy_from_slice(&cr.x_int);
                    }
                }
                return RegionSide::Both;
            }
        }
    }

    // Stage 4: Certified directional LP on `P_r ∩ path_cuts` with explicit `Empty` detection!
    let (a_loc, b_loc) = build_clipped_constraints(
        centered,
        canon,
        extra_planes,
        cr,
        path_cuts,
        use_path_cuts,
        0.0,
    );

    let mut x_int_feasible = !cr.clipped;
    if cr.clipped {
        x_int_feasible = true;
        for j in 0..p {
            if cr.x_int[j] < cr.lb[j] - 1.0e-11 || cr.x_int[j] > cr.ub[j] + 1.0e-11 {
                x_int_feasible = false;
                break;
            }
        }
        if x_int_feasible {
            for h in 0..b_loc.len() {
                let mut v = -b_loc[h];
                for j in 0..p {
                    v = fmadd(a_loc[h * p + j], cr.x_int[j], v);
                }
                if v > 1.0e-11 {
                    x_int_feasible = false;
                    break;
                }
            }
        }
    }

    let mut x_ext = cr.x_int.clone();
    if dc <= 0.0 {
        let vmax = match fast_bst_max_support(
            sc,
            p,
            &a_loc,
            &b_loc,
            &cr.lb,
            &cr.ub,
            &pl.a,
            Some(&mut x_ext),
        ) {
            SupportResult::Infeasible => return RegionSide::Empty,
            SupportResult::Bounded(v) | SupportResult::Fallback(v) => v,
        };
        if vmax <= pl.b + eps {
            // If `x_int` is NOT strictly `< pl.b - eps`, verify whether the region actually lies
            // wholly on the Right slab `[pl.b, pl.b + eps]` (prevents thin-region side flips!).
            if !(x_int_feasible && dc < -eps) {
                let neg_a: Vec<f64> = pl.a.iter().map(|&v| -v).collect();
                let vmax_neg =
                    match fast_bst_max_support(sc, p, &a_loc, &b_loc, &cr.lb, &cr.ub, &neg_a, None)
                    {
                        SupportResult::Infeasible => return RegionSide::Empty,
                        SupportResult::Bounded(v) | SupportResult::Fallback(v) => v,
                    };
                let vmin = -vmax_neg;
                if vmin >= pl.b - eps {
                    return if (pl.b - vmin) >= (vmax - pl.b) {
                        RegionSide::Left
                    } else {
                        RegionSide::Right
                    };
                }
            }
            return RegionSide::Left;
        }
        let mut x_min = cr.x_int.clone();
        // Skip the opposite-side LP ONLY if `cr.x_int` is a verified feasible point strictly on the
        // Left side (`dc < -eps`); otherwise run the LP so empty/tangent ghosts are NEVER emitted!
        let strict_left_witness = x_int_feasible && dc < -eps;
        if !strict_left_witness {
            let neg_a: Vec<f64> = pl.a.iter().map(|&v| -v).collect();
            let vmax_neg = match fast_bst_max_support(
                sc,
                p,
                &a_loc,
                &b_loc,
                &cr.lb,
                &cr.ub,
                &neg_a,
                Some(&mut x_min),
            ) {
                SupportResult::Infeasible => return RegionSide::Empty,
                SupportResult::Bounded(v) | SupportResult::Fallback(v) => v,
            };
            if -vmax_neg >= pl.b - eps {
                return RegionSide::Right;
            }
        }
        if let (Some(xl), Some(xr)) = (x_l_out, x_r_out) {
            let x_left_base = if strict_left_witness {
                &cr.x_int
            } else {
                &x_min
            };
            let mut d_lb = -pl.b;
            for j in 0..p {
                d_lb = fmadd(pl.a[j], x_left_base[j], d_lb);
            }
            xl.copy_from_slice(x_left_base);
            let mut de = -pl.b;
            for j in 0..p {
                de = fmadd(pl.a[j], x_ext[j], de);
            }
            if de > 1.0e-7 && d_lb < -1.0e-7 {
                let t_mid = 0.5 * ((-d_lb) / (de - d_lb) + 1.0);
                for j in 0..p {
                    xr[j] = x_left_base[j] + t_mid * (x_ext[j] - x_left_base[j]);
                }
            } else {
                xr.copy_from_slice(&x_ext);
            }
        }
        RegionSide::Both
    } else {
        let neg_a: Vec<f64> = pl.a.iter().map(|&v| -v).collect();
        let vmax_neg = match fast_bst_max_support(
            sc,
            p,
            &a_loc,
            &b_loc,
            &cr.lb,
            &cr.ub,
            &neg_a,
            Some(&mut x_ext),
        ) {
            SupportResult::Infeasible => return RegionSide::Empty,
            SupportResult::Bounded(v) | SupportResult::Fallback(v) => v,
        };
        if -vmax_neg >= pl.b - eps {
            let vmin = -vmax_neg;
            // If `x_int` is NOT strictly `> pl.b + eps`, verify whether the region actually lies
            // wholly on the Left slab `[pl.b - eps, pl.b]` (prevents thin-region side flips!).
            if !(x_int_feasible && dc > eps) {
                let vmax = match fast_bst_max_support(
                    sc, p, &a_loc, &b_loc, &cr.lb, &cr.ub, &pl.a, None,
                ) {
                    SupportResult::Infeasible => return RegionSide::Empty,
                    SupportResult::Bounded(v) | SupportResult::Fallback(v) => v,
                };
                if vmax <= pl.b + eps {
                    return if (pl.b - vmin) >= (vmax - pl.b) {
                        RegionSide::Left
                    } else {
                        RegionSide::Right
                    };
                }
            }
            return RegionSide::Right;
        }
        let mut x_max = cr.x_int.clone();
        // Skip the opposite-side LP ONLY if `cr.x_int` is a verified feasible point strictly on the
        // Right side (`dc > eps`); otherwise run the LP so empty/tangent ghosts are NEVER emitted!
        let strict_right_witness = x_int_feasible && dc > eps;
        if !strict_right_witness {
            let vmax = match fast_bst_max_support(
                sc,
                p,
                &a_loc,
                &b_loc,
                &cr.lb,
                &cr.ub,
                &pl.a,
                Some(&mut x_max),
            ) {
                SupportResult::Infeasible => return RegionSide::Empty,
                SupportResult::Bounded(v) | SupportResult::Fallback(v) => v,
            };
            if vmax <= pl.b + eps {
                return RegionSide::Left;
            }
        }
        if let (Some(xl), Some(xr)) = (x_l_out, x_r_out) {
            let x_right_base = if strict_right_witness {
                &cr.x_int
            } else {
                &x_max
            };
            let mut d_rb = -pl.b;
            for j in 0..p {
                d_rb = fmadd(pl.a[j], x_right_base[j], d_rb);
            }
            xr.copy_from_slice(x_right_base);
            let mut de = -pl.b;
            for j in 0..p {
                de = fmadd(pl.a[j], x_ext[j], de);
            }
            if de < -1.0e-7 && d_rb > 1.0e-7 {
                let t_mid = 0.5 * (d_rb / (d_rb - de) + 1.0);
                for j in 0..p {
                    xl[j] = x_right_base[j] + t_mid * (x_ext[j] - x_right_base[j]);
                }
            } else {
                xl.copy_from_slice(&x_ext);
            }
        }
        RegionSide::Both
    }
}

/// Tighten a region's AABB `[lb, ub]` against a new cut `mult * a^T x <= mult * b + pad`.
/// Returns `false` if the tightened AABB becomes certifiably empty.
#[inline]
fn tighten_box_by_cut(lb: &mut [f64], ub: &mut [f64], a: &[f64], b: f64, sign: i8) -> bool {
    let p = a.len();
    let mult = if sign < 0 { 1.0 } else { -1.0 };
    let rhs = mult * b + 1.0e-7;
    let mut min_sum = 0.0_f64;
    for j in 0..p {
        let aj = mult * a[j];
        min_sum = fmadd(aj, if aj >= 0.0 { lb[j] } else { ub[j] }, min_sum);
    }
    if min_sum > rhs + 1.0e-7 {
        return false;
    }
    for j in 0..p {
        let aj = mult * a[j];
        if aj.abs() < 1.0e-12 {
            continue;
        }
        let min_without_j = min_sum - aj * if aj >= 0.0 { lb[j] } else { ub[j] };
        let bound = (rhs - min_without_j) / aj;
        if !bound.is_finite() {
            continue;
        }
        if aj > 0.0 {
            if bound < lb[j] - 1.0e-7 {
                return false;
            }
            if bound < ub[j] {
                ub[j] = bound.max(lb[j]);
            }
        } else {
            if bound > ub[j] + 1.0e-7 {
                return false;
            }
            if bound > lb[j] {
                lb[j] = bound.min(ub[j]);
            }
        }
    }
    true
}

/// Count physical non-zeros of normalized plane `a` (for axis-aligned / sparsity tie-break).
#[inline]
fn plane_nnz_metric(a: &[f64], inv_s_eff: &[f64]) -> usize {
    let mut max_abs = 0.0_f64;
    for j in 0..a.len() {
        let v = (a[j] * inv_s_eff[j]).abs();
        if v > max_abs {
            max_abs = v;
        }
    }
    if max_abs == 0.0 {
        return a.len();
    }
    let thresh = 1.0e-12 * max_abs;
    a.iter()
        .enumerate()
        .filter(|&(j, &aj)| (aj * inv_s_eff[j]).abs() > thresh)
        .count()
}

/// Check if a normalized plane is an outer domain box boundary (`|a_j| ~ 1`, `|b| >= 1 - 1e-6`).
#[inline]
fn is_outer_box_plane(pl: &CanonicalPlane) -> bool {
    let mut nz = 0usize;
    for &aj in &pl.a {
        if aj.abs() > 1.0e-10 {
            nz += 1;
        }
    }
    nz == 1 && pl.b.abs() >= 1.0 - 1.0e-6
}

#[derive(Clone, Debug)]
enum LpSepResult {
    /// Provable separating hyperplane `a^T x <= b` (`Q_A` Left, `Q_B` Right) from strong LP duality,
    /// together with the Chebyshev intersection radius `r_star` (`<= 0` for strict/touching separation,
    /// tiny `> 0` for solver facet jitter).
    Plane(CanonicalPlane, f64),
    /// Certified common interior ball of radius `r > 0` proving genuine geometric overlap!
    CommonInterior(f64),
    /// LP could not certify either separation or common interior (with short diagnostic tag).
    Indeterminate(String),
}

/// Exact `(p + 1)`-variable Chebyshev-intersection LP (`max r  s.t.  P_A(r) ∩ P_B(r)`):
/// 1. First solves on the **unclipped** original polytopes `(R_A, R_B)` (excluding `path_cuts` so
///    thin clipped slivers or shared path cuts can NEVER degenerate the dual into `w = 0` or a
///    redundant path cut!). In any valid partition `R_A` and `R_B` have disjoint interiors, so
///    strong LP duality yields a guaranteed non-zero `w = A_A^T y_A = -A_B^T y_B` separating ALL
///    of `R_A` from ALL of `R_B` (and hence `Q_A ⊆ R_A` from `Q_B ⊆ R_B`).
/// 2. If unclipped `(R_A, R_B)` overlap (`r* > 1e-6`), verifies whether clipped `(Q_A, Q_B)`
///    actually share a common interior ball (returning `CommonInterior(r)`), or otherwise solves
///    the exact `(2p + 1)`-variable L_inf separation LP over `(Q_A, Q_B)`!
#[allow(clippy::too_many_arguments)]
fn find_lp_separating_hyperplane(
    centered: &CenteredHalfspaces,
    aabb: &RegionAabbBounds,
    canon: &CanonicalPartition,
    extra_planes: &[CanonicalPlane],
    cr_a: &ClippedReg,
    cr_b: &ClippedReg,
    path_cuts: &[PathCut],
    class_eps: f64,
) -> LpSepResult {
    let p = centered.p;
    let d = p + 1;
    let n_canon = canon.planes.len();

    let solve_cheb_sep = |include_cuts: bool| -> LpSepResult {
        let push_poly_rows = |cr: &ClippedReg,
                              a_out: &mut Vec<f64>,
                              b_out: &mut Vec<f64>,
                              raw_a_unit: &mut Vec<f64>,
                              raw_b_unit: &mut Vec<f64>| {
            let r = cr.orig_r as usize;
            let (a_r, b_r) = centered.region_norm_halfspaces(r);
            let mut add_norm_row = |row: &[f64], rhs: f64| {
                let mut n2 = 0.0_f64;
                for &v in row {
                    n2 = fmadd(v, v, n2);
                }
                let nrm = n2.sqrt();
                if !(nrm > 1.0e-15 && nrm.is_finite() && rhs.is_finite()) {
                    return;
                }
                let inv = 1.0 / nrm;
                for &v in row {
                    let vn = v * inv;
                    a_out.push(vn);
                    raw_a_unit.push(vn);
                }
                a_out.push(1.0); // coefficient for `r` (unit normal => +1.0 * r <= rhs_unit)
                let bn = rhs * inv;
                b_out.push(bn);
                raw_b_unit.push(bn);
            };
            for h in 0..b_r.len() {
                add_norm_row(&a_r[h * p..(h + 1) * p], b_r[h]);
            }
            if include_cuts && cr.clipped {
                for pc in path_cuts {
                    let cpl = if (pc.plane_idx as usize) < n_canon {
                        &canon.planes[pc.plane_idx as usize]
                    } else {
                        &extra_planes[pc.plane_idx as usize - n_canon]
                    };
                    let mult = if pc.sign < 0 { 1.0 } else { -1.0 };
                    let row: Vec<f64> = cpl.a.iter().map(|&v| mult * v).collect();
                    add_norm_row(&row, mult * cpl.b);
                }
            }
            let (lb_src, ub_src): (&[f64], &[f64]) = if include_cuts {
                (&cr.lb, &cr.ub)
            } else {
                (&aabb.lo[r * p..(r + 1) * p], &aabb.hi[r * p..(r + 1) * p])
            };
            let mut e_row = vec![0.0_f64; p];
            for j in 0..p {
                let (lo_j, hi_j) = if lb_src[j] <= ub_src[j] {
                    (lb_src[j], ub_src[j])
                } else {
                    let m = 0.5 * (lb_src[j] + ub_src[j]);
                    (m, m)
                };
                e_row[j] = 1.0;
                add_norm_row(&e_row, hi_j);
                e_row[j] = -1.0;
                add_norm_row(&e_row, -lo_j);
                e_row[j] = 0.0;
            }
        };

        let mut a_all: Vec<f64> = Vec::new();
        let mut b_all: Vec<f64> = Vec::new();
        let mut a_unit_a: Vec<f64> = Vec::new();
        let mut b_unit_a: Vec<f64> = Vec::new();
        let mut a_unit_b: Vec<f64> = Vec::new();
        let mut b_unit_b: Vec<f64> = Vec::new();

        push_poly_rows(cr_a, &mut a_all, &mut b_all, &mut a_unit_a, &mut b_unit_a);
        let m_a = b_unit_a.len();
        push_poly_rows(cr_b, &mut a_all, &mut b_all, &mut a_unit_b, &mut b_unit_b);
        let m_b = b_unit_b.len();
        if m_a == 0 || m_b == 0 {
            return LpSepResult::Indeterminate(format!("empty_rows({m_a},{m_b})"));
        }

        let mut c_obj = vec![0.0_f64; d];
        c_obj[p] = -1.0; // min -r == max r
        let mut lp = DualSimplexLp::new(d, &c_obj, &a_all, &b_all);
        let cert = lp.solve();
        if cert.status != LpStatus::Optimal || !cert.objective.is_finite() || cert.x.len() != d {
            return LpSepResult::Indeterminate(format!(
                "lp_status({:?},obj={:.3e})",
                cert.status, cert.objective
            ));
        }

        let r_star = -cert.objective;
        let x_star = &cert.x[..p];
        let overlap_thresh = (class_eps * 10.0).max(1.0e-6);
        if r_star > overlap_thresh {
            let check_strict = |au: &[f64], bu: &[f64]| -> bool {
                for i in 0..bu.len() {
                    let mut dot = 0.0_f64;
                    for j in 0..p {
                        dot = fmadd(au[i * p + j], x_star[j], dot);
                    }
                    if dot > bu[i] - 0.25 * r_star {
                        return false;
                    }
                }
                true
            };
            if check_strict(&a_unit_a, &b_unit_a) && check_strict(&a_unit_b, &b_unit_b) {
                return LpSepResult::CommonInterior(r_star);
            }
        }

        // Extract separating normal `w = A_A^T y_A` and dual bounds `alpha = y_A^T b_A`, `beta = -y_B^T b_B`.
        let mut w = vec![0.0_f64; p];
        let mut alpha = 0.0_f64;
        for i in 0..m_a {
            let yi = cert.y[i];
            if yi > 0.0 {
                alpha = fmadd(yi, b_unit_a[i], alpha);
                for j in 0..p {
                    w[j] = fmadd(yi, a_unit_a[i * p + j], w[j]);
                }
            }
        }
        let mut beta = 0.0_f64;
        for k in 0..m_b {
            let yk = cert.y[m_a + k];
            if yk > 0.0 {
                beta = fmadd(-yk, b_unit_b[k], beta);
            }
        }
        let mut n2 = 0.0_f64;
        for &wj in &w {
            n2 = fmadd(wj, wj, n2);
        }
        let wn = n2.sqrt();
        if !(wn > 1.0e-12 && wn.is_finite() && alpha.is_finite() && beta.is_finite()) {
            return LpSepResult::Indeterminate(format!(
                "zero_w(wn={wn:.3e},r={r_star:.3e},a={alpha:.3e},b={beta:.3e})"
            ));
        }
        let inv_w = 1.0 / wn;
        for wj in &mut w {
            *wj *= inv_w;
        }
        let b_mid = 0.5 * (alpha + beta) * inv_w;
        if !b_mid.is_finite() {
            return LpSepResult::Indeterminate("nonfinite_bmid".to_string());
        }
        LpSepResult::Plane(
            CanonicalPlane {
                a: w,
                b: b_mid,
                freq_neg: 1,
                freq_pos: 1,
            },
            r_star,
        )
    };

    // Pass 1: Unclipped original polytopes `(R_A, R_B)` — immune to thin clipped slivers!
    match solve_cheb_sep(false) {
        LpSepResult::Plane(pl, r_star) => return LpSepResult::Plane(pl, r_star),
        LpSepResult::CommonInterior(r_unclipped) => {
            if !cr_a.clipped && !cr_b.clipped {
                return LpSepResult::CommonInterior(r_unclipped);
            }
        }
        LpSepResult::Indeterminate(_) => {}
    }

    // Pass 2: Clipped polytopes `(Q_A, Q_B)` (either certifies true clipped overlap or separates).
    solve_cheb_sep(true)
}

/// Build the unique-law binary decision tree, fold bottom-up into a minimal DAG, renumber in BFS
/// cache-hot order, and prune unused planes.
///
/// Fails closed with [`CodegenError::FastBstSeparationFailed`] if non-empty regions carrying
/// distinct unique laws cannot be completely separated within `MAX_FAST_BST_DEPTH` or `max_nodes`
/// (never silently discarding a control law).
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn build_and_fold_dag(
    centered: &CenteredHalfspaces,
    aabb: &RegionAabbBounds,
    canon: &CanonicalPartition,
    active_regions: &[usize],
    active_reg_to_law: &[u32],
    n_active_laws: usize,
    cheb_radii: &[f64],
    c_eff: &[f64],
    s_eff: &[f64],
    inv_s_eff: &[f64],
    use_shift: bool,
    storage_scalar: ScalarType,
    max_nodes: usize,
) -> Result<
    (
        u32,
        Vec<RawNode>,
        Vec<CanonicalPlane>,
        usize,
        usize,
        Vec<FastBstNode>,
        Vec<u32>,
    ),
    CodegenError,
> {
    let p = centered.p;
    let n_active = active_regions.len();
    let n_canon = canon.planes.len();
    let class_eps = match storage_scalar {
        ScalarType::F64 => FAST_BST_CLASS_EPS_F64,
        ScalarType::F32 => FAST_BST_CLASS_EPS_F32,
    };

    // Count how many active regions touch each canonical plane on each side.
    let mut act_neg = vec![0u32; n_canon];
    let mut act_pos = vec![0u32; n_canon];
    for &r in active_regions {
        let f0 = canon.facet_offsets[r] as usize;
        let f1 = canon.facet_offsets[r + 1] as usize;
        for fref in &canon.region_facets[f0..f1] {
            let pid = fref.plane_id as usize;
            if fref.sign < 0 {
                act_neg[pid] += 1;
            } else {
                act_pos[pid] += 1;
            }
        }
    }

    // Candidate canonical planes: keep ALL non-outer-box facets touching at least one active
    // region (matching PDAQP `tree.jl` L27 — do NOT discard facets with one-sided `freq` caused by
    // slight normal tolerances, infeasible holes, or `clip_prune_saturated`!).
    let mut cand_pids: Vec<u32> = Vec::with_capacity(n_canon);
    let mut pid_to_cand = vec![u32::MAX; n_canon];
    for pid in 0..n_canon {
        let pl = &canon.planes[pid];
        if is_outer_box_plane(pl) {
            continue;
        }
        let touches_active = act_neg[pid] > 0 || act_pos[pid] > 0;
        if touches_active {
            pid_to_cand[pid] = cand_pids.len() as u32;
            cand_pids.push(pid as u32);
        }
    }
    let n_cands = cand_pids.len();
    let cand_nnz: Vec<usize> = cand_pids
        .iter()
        .map(|&pid| plane_nnz_metric(&canon.planes[pid as usize].a, inv_s_eff))
        .collect();

    // Build initial clipped regions.
    let init_regs: Vec<ClippedReg> = active_regions
        .iter()
        .enumerate()
        .map(|(ai, &r)| ClippedReg {
            orig_r: r as u32,
            active_idx: ai,
            law_id: active_reg_to_law[ai],
            lb: aabb.lo[r * p..(r + 1) * p].to_vec(),
            ub: aabb.hi[r * p..(r + 1) * p].to_vec(),
            x_int: centered.norm_cheb_centers[r * p..(r + 1) * p].to_vec(),
            clipped: false,
        })
        .collect();

    // Global bitmask pre-classification for small/medium problems (<= 1024 active regions,
    // <= 4096 planes), matching PDAQP's fast root + exact global bitset candidate scoring!
    let use_preclass = n_active <= 1024 && n_cands <= 4096 && n_cands > 0;
    let n_words = n_active.div_ceil(64);
    let mut pre_left: Vec<u64> = Vec::new();
    let mut pre_right: Vec<u64> = Vec::new();
    let mut sc = SupportLpScratch::new(p);

    if use_preclass {
        pre_left.resize(n_cands * n_words, 0u64);
        pre_right.resize(n_cands * n_words, 0u64);
        for (ci, &pid) in cand_pids.iter().enumerate() {
            let pl = &canon.planes[pid as usize];
            let base = ci * n_words;
            for cr in &init_regs {
                let side = classify_clipped_region(
                    centered,
                    aabb,
                    canon,
                    &[],
                    cr,
                    pid,
                    pl,
                    &[],
                    false,
                    class_eps,
                    &mut sc,
                    None,
                    None,
                );
                let w = cr.active_idx >> 6;
                let bit = 1u64 << (cr.active_idx & 63);
                match side {
                    RegionSide::Left => pre_left[base + w] |= bit,
                    RegionSide::Right => pre_right[base + w] |= bit,
                    RegionSide::Both => {
                        pre_left[base + w] |= bit;
                        pre_right[base + w] |= bit;
                    }
                    RegionSide::Empty => {}
                }
            }
        }
    }

    let mut raw_nodes: Vec<RawNode> = Vec::with_capacity(n_active_laws * 4 + 16);
    let mut extra_planes: Vec<CanonicalPlane> = Vec::new();
    let mut extra_plane_map: HashMap<Vec<u64>, u32> = HashMap::new();
    let mut seen_law_l = vec![0u32; n_active_laws];
    let mut seen_law_r = vec![0u32; n_active_laws];
    let mut stamp = 0u32;
    let mut n_internal_created = 0usize;

    let next_stamp = |sl: &mut [u32], sr: &mut [u32], st: &mut u32| -> u32 {
        *st = st.wrapping_add(1);
        if *st == 0 {
            sl.fill(0);
            sr.fill(0);
            *st = 1;
        }
        *st
    };

    let count_unique_laws =
        |regs: &[ClippedReg], sl: &mut [u32], sr: &mut [u32], st: &mut u32| -> usize {
            let st_u = next_stamp(sl, sr, st);
            let mut cnt = 0usize;
            for cr in regs {
                let l = cr.law_id as usize;
                if sl[l] != st_u {
                    sl[l] = st_u;
                    cnt += 1;
                }
            }
            cnt
        };

    // Used ONLY when an unreachable infeasible-hole branch has ZERO surviving feasible regions
    // (never used to discard a feasible region's control law!).
    let hole_extrap_law = |regs: &[ClippedReg]| -> u32 {
        let mut best_law = regs[0].law_id;
        let mut best_rad = -1.0_f64;
        let mut best_r = u32::MAX;
        for cr in regs {
            let rad = cheb_radii[cr.orig_r as usize];
            if rad > best_rad || (rad == best_rad && cr.orig_r < best_r) {
                best_rad = rad;
                best_r = cr.orig_r;
                best_law = cr.law_id;
            }
        }
        best_law
    };

    // Iterative DFS stack creating `raw_nodes` with root at index 0.
    // Tuple: `(node_slot, regs, path_cuts, depth, already_purged_ghosts)`.
    raw_nodes.push(RawNode::Leaf(0));
    let mut stack: Vec<(usize, Vec<ClippedReg>, Vec<PathCut>, usize, bool)> = Vec::new();
    stack.push((0usize, init_regs, Vec::new(), 0usize, false));

    let mut used_cand_mark = vec![0u32; n_cands.max(1)];
    let mut cand_mark_stamp = 0u32;
    let mut plane_cnt_mark = if use_preclass {
        Vec::new()
    } else {
        vec![0u32; n_canon.max(1)]
    };
    let mut plane_cnts = if use_preclass {
        Vec::new()
    } else {
        vec![(0u32, 0u32); n_canon.max(1)]
    };
    let mut plane_cnt_stamp = 0u32;
    let mut touched_pids: Vec<u32> = Vec::new();
    let mut path_plane_used: Vec<u32> = Vec::new();
    let mut s_mask = vec![0u64; n_words.max(1)];

    while let Some((node_slot, regs, path_cuts, depth, purged)) = stack.pop() {
        let n_cur_laws = count_unique_laws(&regs, &mut seen_law_l, &mut seen_law_r, &mut stamp);
        if n_cur_laws <= 1 {
            raw_nodes[node_slot] = RawNode::Leaf(regs[0].law_id);
            continue;
        }

        if depth >= MAX_FAST_BST_DEPTH {
            // Purge any ghost clipped regions first; if >= 2 feasible laws still coexist, FAIL CLOSED!
            let fallback_hole_law = hole_extrap_law(&regs);
            let surviving: Vec<ClippedReg> = regs
                .into_iter()
                .filter(|cr| {
                    is_clipped_reg_nonempty(
                        centered,
                        canon,
                        &extra_planes,
                        cr,
                        &path_cuts,
                        class_eps,
                        &mut sc,
                    )
                })
                .collect();
            if surviving.is_empty() {
                raw_nodes[node_slot] = RawNode::Leaf(fallback_hole_law);
                continue;
            }
            let n_surv_laws =
                count_unique_laws(&surviving, &mut seen_law_l, &mut seen_law_r, &mut stamp);
            if n_surv_laws <= 1 {
                raw_nodes[node_slot] = RawNode::Leaf(surviving[0].law_id);
                continue;
            }
            return Err(CodegenError::FastBstSeparationFailed(format!(
                "exceeded MAX_FAST_BST_DEPTH ({MAX_FAST_BST_DEPTH}) with {n_surv_laws} inseparable unique laws across {} non-empty regions; use CodegenIndexMode::TondelOhdd or Bvh",
                surviving.len()
            )));
        }

        path_plane_used.clear();
        for pc in &path_cuts {
            path_plane_used.push(pc.plane_idx);
        }

        // Gather candidate planes touching `regs`.
        let mut chosen_plane: Option<(u32, Option<CanonicalPlane>, Vec<RegionSide>)> = None;

        // Score tuple: (primary_cost, secondary_cost, n_split_regs, max_regs, min_unique_laws, nnz, plane_tie).
        // For small partitions (`n_active <= 256`), near-leaf subtrees (`n_cur_laws <= 16`), or
        // deep branches (`depth >= 24`), `primary_cost = max_unique_laws` minimizes worst-case
        // tree depth directly. For shallow large high-D nodes, combine scale-invariant fractions
        // `3 * max_l_frac + both_frac` (both in [0, 1000]) so balanced low-duplication cuts beat
        // both heavy-straddling cuts AND linear peel-off chains!
        // Crucially, when `max_l >= n_cur_laws` (a split does not yet reduce `max_unique_laws`,
        // common under projected `u_indices` where many regions share one saturated law!), rank
        // `secondary_cost` by `nonleaf_work = max(nl_nonleaf, nr_nonleaf) + nl_nonleaf + nr_nonleaf`
        // BEFORE `n_both` so cuts that halve the mixed-law cluster or send huge same-law clusters
        // to an immediate leaf ALWAYS beat O(nr) 1-region peel-off chains!
        type SplitScore = (usize, usize, usize, usize, usize, usize, u32);
        let anti_dup = n_active > 256 && n_cur_laws > 16 && depth < 24;
        let make_score = |nl_laws: usize,
                          nr_laws: usize,
                          nl_regs: usize,
                          nr_regs: usize,
                          n_both: usize,
                          nnz: usize,
                          pid: u32|
         -> SplitScore {
            let max_l = nl_laws.max(nr_laws);
            let min_l = nl_laws.min(nr_laws);
            let max_r = nl_regs.max(nr_regs);
            let primary = if anti_dup {
                let n_reg_tot = (nl_regs + nr_regs).saturating_sub(n_both).max(1);
                let max_l_frac = (max_l * 1000) / n_cur_laws.max(1);
                let both_frac = (n_both * 1000) / n_reg_tot;
                3 * max_l_frac + both_frac
            } else {
                max_l
            };
            let secondary = if max_l >= n_cur_laws {
                let nonleaf_l = if nl_laws > 1 { nl_regs } else { 0 };
                let nonleaf_r = if nr_laws > 1 { nr_regs } else { 0 };
                nonleaf_l.max(nonleaf_r) + nonleaf_l + nonleaf_r
            } else {
                n_both
            };
            (primary, secondary, n_both, max_r, min_l, nnz, pid)
        };
        let mut best_score: SplitScore = (
            usize::MAX,
            usize::MAX,
            usize::MAX,
            usize::MAX,
            usize::MAX,
            usize::MAX,
            u32::MAX,
        );

        let eval_exact_plane = |pid: u32,
                                pl: &CanonicalPlane,
                                nnz: usize,
                                use_cuts: bool,
                                regs: &[ClippedReg],
                                extra_planes: &[CanonicalPlane],
                                path_cuts: &[PathCut],
                                sc: &mut SupportLpScratch,
                                sl: &mut [u32],
                                sr: &mut [u32],
                                st: &mut u32|
         -> Option<(SplitScore, Vec<RegionSide>)> {
            let st_e = next_stamp(sl, sr, st);
            let mut sides = Vec::with_capacity(regs.len());
            let mut nl_regs = 0usize;
            let mut nr_regs = 0usize;
            let mut n_both = 0usize;
            let mut n_nonempty = 0usize;
            let mut nl_laws = 0usize;
            let mut nr_laws = 0usize;
            for cr in regs {
                let side = classify_clipped_region(
                    centered,
                    aabb,
                    canon,
                    extra_planes,
                    cr,
                    pid,
                    pl,
                    path_cuts,
                    use_cuts,
                    class_eps,
                    sc,
                    None,
                    None,
                );
                sides.push(side);
                if side == RegionSide::Empty {
                    continue;
                }
                n_nonempty += 1;
                let lid = cr.law_id as usize;
                if matches!(side, RegionSide::Left | RegionSide::Both) {
                    nl_regs += 1;
                    if sl[lid] != st_e {
                        sl[lid] = st_e;
                        nl_laws += 1;
                    }
                }
                if matches!(side, RegionSide::Right | RegionSide::Both) {
                    nr_regs += 1;
                    if sr[lid] != st_e {
                        sr[lid] = st_e;
                        nr_laws += 1;
                    }
                }
                if side == RegionSide::Both {
                    n_both += 1;
                }
            }
            if nl_regs == 0 || nr_regs == 0 {
                return None;
            }
            let min_r = nl_regs.min(nr_regs);
            if min_r >= n_nonempty {
                return None;
            }
            Some((
                make_score(nl_laws, nr_laws, nl_regs, nr_regs, n_both, nnz, pid),
                sides,
            ))
        };

        if use_preclass {
            s_mask.fill(0);
            for cr in &regs {
                s_mask[cr.active_idx >> 6] |= 1u64 << (cr.active_idx & 63);
            }
            cand_mark_stamp = cand_mark_stamp.wrapping_add(1);
            if cand_mark_stamp == 0 {
                used_cand_mark.fill(0);
                cand_mark_stamp = 1;
            }
            let mut local_cands: Vec<usize> = Vec::new();
            for cr in &regs {
                let r = cr.orig_r as usize;
                let f0 = canon.facet_offsets[r] as usize;
                let f1 = canon.facet_offsets[r + 1] as usize;
                for fref in &canon.region_facets[f0..f1] {
                    let ci_u = pid_to_cand[fref.plane_id as usize];
                    if ci_u != u32::MAX {
                        let ci = ci_u as usize;
                        if used_cand_mark[ci] != cand_mark_stamp
                            && !path_plane_used.contains(&fref.plane_id)
                        {
                            used_cand_mark[ci] = cand_mark_stamp;
                            local_cands.push(ci);
                        }
                    }
                }
            }
            local_cands.sort_unstable();

            // Fast bitset heuristic scoring over ALL touching canonical planes.
            let mut heur_ranked: Vec<(SplitScore, usize)> = Vec::with_capacity(local_cands.len());
            for &ci in &local_cands {
                let base = ci * n_words;
                let st_h = next_stamp(&mut seen_law_l, &mut seen_law_r, &mut stamp);
                let mut nl_regs = 0usize;
                let mut nr_regs = 0usize;
                let mut n_both = 0usize;
                let mut nl_laws = 0usize;
                let mut nr_laws = 0usize;
                for w in 0..n_words {
                    let sw = s_mask[w];
                    if sw == 0 {
                        continue;
                    }
                    let lw = sw & pre_left[base + w];
                    let rw = sw & pre_right[base + w];
                    nl_regs += lw.count_ones() as usize;
                    nr_regs += rw.count_ones() as usize;
                    n_both += (lw & rw).count_ones() as usize;
                    let mut tmp = lw;
                    while tmp != 0 {
                        let bit = tmp.trailing_zeros() as usize;
                        let ai = (w << 6) + bit;
                        let lid = active_reg_to_law[ai] as usize;
                        if seen_law_l[lid] != st_h {
                            seen_law_l[lid] = st_h;
                            nl_laws += 1;
                        }
                        tmp &= tmp - 1;
                    }
                    let mut tmp_r = rw;
                    while tmp_r != 0 {
                        let bit = tmp_r.trailing_zeros() as usize;
                        let ai = (w << 6) + bit;
                        let lid = active_reg_to_law[ai] as usize;
                        if seen_law_r[lid] != st_h {
                            seen_law_r[lid] = st_h;
                            nr_laws += 1;
                        }
                        tmp_r &= tmp_r - 1;
                    }
                }
                if nl_regs == 0 || nr_regs == 0 {
                    continue;
                }
                let min_r = nl_regs.min(nr_regs);
                if depth == 0 && min_r == regs.len() {
                    continue;
                }
                let sc_tuple = make_score(
                    nl_laws,
                    nr_laws,
                    nl_regs,
                    nr_regs,
                    n_both,
                    cand_nnz[ci],
                    cand_pids[ci],
                );
                heur_ranked.push((sc_tuple, ci));
            }
            heur_ranked.sort_unstable_by_key(|x| x.0);

            // Refine top candidates with exact path-cut LP classification when `depth > 0`
            // (at root `depth == 0`, `pre_left`/`pre_right` is ALREADY exact!).
            if !heur_ranked.is_empty() {
                if depth == 0 {
                    let (best_sc, best_ci) = heur_ranked[0];
                    let pid = cand_pids[best_ci];
                    let base = best_ci * n_words;
                    let mut sides = Vec::with_capacity(regs.len());
                    for cr in &regs {
                        let w = cr.active_idx >> 6;
                        let bit = 1u64 << (cr.active_idx & 63);
                        let in_l = (pre_left[base + w] & bit) != 0;
                        let in_r = (pre_right[base + w] & bit) != 0;
                        sides.push(match (in_l, in_r) {
                            (true, false) => RegionSide::Left,
                            (false, true) => RegionSide::Right,
                            (true, true) => RegionSide::Both,
                            (false, false) => RegionSide::Empty,
                        });
                    }
                    best_score = best_sc;
                    chosen_plane = Some((pid, None, sides));
                } else {
                    let refine_cap = if regs.len() <= 16 { 48 } else { 16 };
                    let refine_k = heur_ranked.len().min(refine_cap);
                    for &(_hsc, ci) in &heur_ranked[..refine_k] {
                        let pid = cand_pids[ci];
                        let pl = &canon.planes[pid as usize];
                        if let Some((sc_tuple, sides)) = eval_exact_plane(
                            pid,
                            pl,
                            cand_nnz[ci],
                            true,
                            &regs,
                            &extra_planes,
                            &path_cuts,
                            &mut sc,
                            &mut seen_law_l,
                            &mut seen_law_r,
                            &mut stamp,
                        ) {
                            if sc_tuple < best_score {
                                best_score = sc_tuple;
                                chosen_plane = Some((pid, None, sides));
                                if sc_tuple.0 == 1 && sc_tuple.1 == 0 {
                                    break;
                                }
                            }
                        }
                    }
                    // If top-K heuristic shortlist found no valid split under path cuts, scan the
                    // remaining touching canonical planes before trying synthetic fallbacks.
                    if chosen_plane.is_none() && heur_ranked.len() > refine_k {
                        for &(_hsc, ci) in &heur_ranked[refine_k..] {
                            let pid = cand_pids[ci];
                            let pl = &canon.planes[pid as usize];
                            if let Some((sc_tuple, sides)) = eval_exact_plane(
                                pid,
                                pl,
                                cand_nnz[ci],
                                true,
                                &regs,
                                &extra_planes,
                                &path_cuts,
                                &mut sc,
                                &mut seen_law_l,
                                &mut seen_law_r,
                                &mut stamp,
                            ) {
                                if sc_tuple < best_score {
                                    best_score = sc_tuple;
                                    chosen_plane = Some((pid, None, sides));
                                    if sc_tuple.0 == 1 && sc_tuple.1 == 0 {
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        } else {
            // Large-scale candidate selection: sample top 48 frequent/balanced canonical facets
            // using zero-allocation timestamped scratch arrays.
            plane_cnt_stamp = plane_cnt_stamp.wrapping_add(1);
            if plane_cnt_stamp == 0 {
                plane_cnt_mark.fill(0);
                plane_cnt_stamp = 1;
            }
            touched_pids.clear();
            let fstep = (regs.len() / 256).max(1);
            let mut idx = 0usize;
            while idx < regs.len() {
                let r = regs[idx].orig_r as usize;
                let f0 = canon.facet_offsets[r] as usize;
                let f1 = canon.facet_offsets[r + 1] as usize;
                for fref in &canon.region_facets[f0..f1] {
                    let pid = fref.plane_id;
                    let pid_u = pid as usize;
                    if pid_to_cand[pid_u] != u32::MAX && !path_plane_used.contains(&pid) {
                        if plane_cnt_mark[pid_u] != plane_cnt_stamp {
                            plane_cnt_mark[pid_u] = plane_cnt_stamp;
                            plane_cnts[pid_u] = (0, 0);
                            touched_pids.push(pid);
                        }
                        if fref.sign < 0 {
                            plane_cnts[pid_u].0 += 1;
                        } else {
                            plane_cnts[pid_u].1 += 1;
                        }
                    }
                }
                idx += fstep;
            }
            let mut ranked: Vec<(u32, u32, u32)> = touched_pids
                .iter()
                .map(|&pid| {
                    let (cn, cp) = plane_cnts[pid as usize];
                    (cn.min(cp), cn + cp, pid)
                })
                .collect();
            ranked.sort_unstable_by(|a, b| {
                b.0.cmp(&a.0)
                    .then_with(|| b.1.cmp(&a.1))
                    .then_with(|| a.2.cmp(&b.2))
            });
            let top_k = ranked.len().min(64);

            // Build candidate shortlist: top-48 most balanced frequent facets + up to 16 evenly
            // spaced diverse facets from the rest of `ranked` so parallel clusters don't crowd out
            // orthogonal cutting hyperplanes in 6D–10D!
            let mut short_pids: Vec<u32> = Vec::with_capacity(64);
            let freq_take = ranked.len().min(48);
            for &(_, _, pid) in &ranked[..freq_take] {
                short_pids.push(pid);
            }
            if ranked.len() > freq_take {
                let rem = ranked.len() - freq_take;
                let extra_take = rem.min(16);
                let stride_r = (rem / extra_take).max(1);
                for k_i in 0..extra_take {
                    short_pids.push(ranked[freq_take + (k_i * stride_r) % rem].2);
                }
            }

            // Quick 0-LP screening over shortlist using Stage 0 (canonical facet) + Stage 1 (AABB) +
            // Stage 2 (tilted-facet interval) + Stage 3 (Chebyshev ball) + `x_int` center sign for
            // uncertain boxes, tracking `n_unc` separately so both 6D/8D balance AND low straddling
            // are accurately reflected before LP refinement!
            let qstep = (regs.len() / 256).max(1);
            let mut quick_scores: Vec<(SplitScore, u32)> = Vec::with_capacity(short_pids.len());
            for &pid in &short_pids {
                let pl = &canon.planes[pid as usize];
                let st_q = next_stamp(&mut seen_law_l, &mut seen_law_r, &mut stamp);
                let mut nl_regs = 0usize;
                let mut nr_regs = 0usize;
                let mut n_both = 0usize;
                let mut n_unc = 0usize;
                let mut nl_laws = 0usize;
                let mut nr_laws = 0usize;
                let mut r_idx = 0usize;
                while r_idx < regs.len() {
                    let cr = &regs[r_idx];
                    r_idx += qstep;
                    let r = cr.orig_r as usize;
                    let mut facet_side = 0i8;
                    let f0 = canon.facet_offsets[r] as usize;
                    let f1 = canon.facet_offsets[r + 1] as usize;
                    for fref in &canon.region_facets[f0..f1] {
                        if fref.plane_id == pid {
                            facet_side = fref.sign;
                            break;
                        }
                    }
                    let side = if facet_side != 0 {
                        facet_side
                    } else {
                        let mut mn = -pl.b;
                        let mut mx = -pl.b;
                        for j in 0..p {
                            let aj = pl.a[j];
                            if aj >= 0.0 {
                                mn = fmadd(aj, cr.lb[j], mn);
                                mx = fmadd(aj, cr.ub[j], mx);
                            } else {
                                mn = fmadd(aj, cr.ub[j], mn);
                                mx = fmadd(aj, cr.lb[j], mx);
                            }
                        }
                        if mx <= class_eps && mn >= -class_eps {
                            if -mn >= mx {
                                -1i8
                            } else {
                                1i8
                            }
                        } else if mx <= class_eps {
                            -1i8
                        } else if mn >= -class_eps {
                            1i8
                        } else {
                            let (a_r, b_r) = centered.region_norm_halfspaces(r);
                            if let Some(fs) = facet_direct_side_interval(
                                p, a_r, b_r, &cr.lb, &cr.ub, &pl.a, pl.b, class_eps,
                            ) {
                                fs
                            } else {
                                let mut dc = -pl.b;
                                for j in 0..p {
                                    dc = fmadd(pl.a[j], cr.x_int[j], dc);
                                }
                                if !cr.clipped && dc.abs() < centered.norm_cheb_radii[r] - class_eps
                                {
                                    0i8
                                } else {
                                    n_unc += 1;
                                    if dc <= 0.0 {
                                        -1i8
                                    } else {
                                        1i8
                                    }
                                }
                            }
                        }
                    };
                    let lid = cr.law_id as usize;
                    if side <= 0 {
                        nl_regs += 1;
                        if seen_law_l[lid] != st_q {
                            seen_law_l[lid] = st_q;
                            nl_laws += 1;
                        }
                    }
                    if side >= 0 {
                        nr_regs += 1;
                        if seen_law_r[lid] != st_q {
                            seen_law_r[lid] = st_q;
                            nr_laws += 1;
                        }
                    }
                    if side == 0 {
                        n_both += 1;
                    }
                }
                if nl_regs == 0 || nr_regs == 0 {
                    continue;
                }
                let nnz = plane_nnz_metric(&pl.a, inv_s_eff);
                let both_est = n_both + (n_unc >> 1);
                quick_scores.push((
                    make_score(nl_laws, nr_laws, nl_regs, nr_regs, both_est, nnz, pid),
                    pid,
                ));
            }
            quick_scores.sort_unstable_by_key(|x| x.0);
            let quick_k = quick_scores
                .len()
                .min(if qstep > 1 || regs.len() <= 32 { 8 } else { 6 });
            if qstep > 1 && quick_k > 0 {
                // Score top `quick_k` candidates on the stride sample via exact LP, then evaluate
                // full `regs` ONCE on the winning plane (falling back to runner-ups if needed).
                let mut lp_sampled: Vec<(SplitScore, u32)> = Vec::with_capacity(quick_k);
                for &(_, pid) in &quick_scores[..quick_k] {
                    let pl = &canon.planes[pid as usize];
                    let nnz = plane_nnz_metric(&pl.a, inv_s_eff);
                    let st_s = next_stamp(&mut seen_law_l, &mut seen_law_r, &mut stamp);
                    let mut nl_regs = 0usize;
                    let mut nr_regs = 0usize;
                    let mut n_both = 0usize;
                    let mut n_nonempty = 0usize;
                    let mut nl_laws = 0usize;
                    let mut nr_laws = 0usize;
                    let mut r_idx = 0usize;
                    while r_idx < regs.len() {
                        let cr = &regs[r_idx];
                        r_idx += qstep;
                        let side = classify_clipped_region(
                            centered,
                            aabb,
                            canon,
                            &extra_planes,
                            cr,
                            pid,
                            pl,
                            &path_cuts,
                            depth > 0,
                            class_eps,
                            &mut sc,
                            None,
                            None,
                        );
                        if side == RegionSide::Empty {
                            continue;
                        }
                        n_nonempty += 1;
                        let lid = cr.law_id as usize;
                        if matches!(side, RegionSide::Left | RegionSide::Both) {
                            nl_regs += 1;
                            if seen_law_l[lid] != st_s {
                                seen_law_l[lid] = st_s;
                                nl_laws += 1;
                            }
                        }
                        if matches!(side, RegionSide::Right | RegionSide::Both) {
                            nr_regs += 1;
                            if seen_law_r[lid] != st_s {
                                seen_law_r[lid] = st_s;
                                nr_laws += 1;
                            }
                        }
                        if side == RegionSide::Both {
                            n_both += 1;
                        }
                    }
                    if nl_regs > 0 && nr_regs > 0 && nl_regs.min(nr_regs) < n_nonempty {
                        lp_sampled.push((
                            make_score(nl_laws, nr_laws, nl_regs, nr_regs, n_both, nnz, pid),
                            pid,
                        ));
                    }
                }
                lp_sampled.sort_unstable_by_key(|x| x.0);
                for &(_, pid) in &lp_sampled {
                    let pl = &canon.planes[pid as usize];
                    let nnz = plane_nnz_metric(&pl.a, inv_s_eff);
                    if let Some((sc_tuple, sides)) = eval_exact_plane(
                        pid,
                        pl,
                        nnz,
                        depth > 0,
                        &regs,
                        &extra_planes,
                        &path_cuts,
                        &mut sc,
                        &mut seen_law_l,
                        &mut seen_law_r,
                        &mut stamp,
                    ) {
                        best_score = sc_tuple;
                        chosen_plane = Some((pid, None, sides));
                        break;
                    }
                }
            } else {
                for &(_, pid) in &quick_scores[..quick_k] {
                    let pl = &canon.planes[pid as usize];
                    let nnz = plane_nnz_metric(&pl.a, inv_s_eff);
                    if let Some((sc_tuple, sides)) = eval_exact_plane(
                        pid,
                        pl,
                        nnz,
                        depth > 0,
                        &regs,
                        &extra_planes,
                        &path_cuts,
                        &mut sc,
                        &mut seen_law_l,
                        &mut seen_law_r,
                        &mut stamp,
                    ) {
                        if sc_tuple < best_score {
                            best_score = sc_tuple;
                            chosen_plane = Some((pid, None, sides));
                            if sc_tuple.0 == 1 && sc_tuple.1 == 0 {
                                break;
                            }
                        }
                    }
                }
            }
            if chosen_plane.is_none() && quick_scores.len() > quick_k {
                for &(_, pid) in &quick_scores[quick_k..] {
                    let pl = &canon.planes[pid as usize];
                    let nnz = plane_nnz_metric(&pl.a, inv_s_eff);
                    if let Some((sc_tuple, sides)) = eval_exact_plane(
                        pid,
                        pl,
                        nnz,
                        depth > 0,
                        &regs,
                        &extra_planes,
                        &path_cuts,
                        &mut sc,
                        &mut seen_law_l,
                        &mut seen_law_r,
                        &mut stamp,
                    ) {
                        if sc_tuple < best_score {
                            best_score = sc_tuple;
                            chosen_plane = Some((pid, None, sides));
                            break;
                        }
                    }
                }
            }
            // If none of the shortlist facets separated `regs`, scan ALL remaining touching canonical
            // facets in `ranked[freq_take..]` exhaustively so valid splits are never missed!
            if chosen_plane.is_none() && ranked.len() > freq_take {
                let _ = top_k;
                for &(_, _, pid) in &ranked[freq_take..] {
                    let pl = &canon.planes[pid as usize];
                    let nnz = plane_nnz_metric(&pl.a, inv_s_eff);
                    if let Some((sc_tuple, sides)) = eval_exact_plane(
                        pid,
                        pl,
                        nnz,
                        depth > 0,
                        &regs,
                        &extra_planes,
                        &path_cuts,
                        &mut sc,
                        &mut seen_law_l,
                        &mut seen_law_r,
                        &mut stamp,
                    ) {
                        if sc_tuple < best_score {
                            best_score = sc_tuple;
                            chosen_plane = Some((pid, None, sides));
                            break;
                        }
                    }
                }
            }
        }

        // Fallback when no canonical facet separated `regs`:
        // Step A: Purge any sub-`class_eps` / empty clipped ghost slivers BEFORE synthesizing any
        //         extra hyperplane! Without this, an axis-median fallback can bisect a real region
        //         40+ times in a row (Zeno's paradox) while carrying a dead ghost sliver to depth 63!
        // Step B: Exact LP Separating Hyperplane (Hyperplane Separation Theorem) FIRST — cleanly
        //         separates oblique disjoint pairs in a single cut instead of axis-median halving!
        // Step C: Synthetic axis-median / Chebyshev bisector ONLY if LP separation did not succeed.
        let mut overlap_witness_radius: Option<f64> = None;
        let mut sep_diag = String::new();
        if chosen_plane.is_none() && depth > 0 && !purged {
            let orig_len = regs.len();
            let fallback_hole_law = hole_extrap_law(&regs);
            let surviving: Vec<ClippedReg> = regs
                .iter()
                .filter(|cr| {
                    is_clipped_reg_nonempty(
                        centered,
                        canon,
                        &extra_planes,
                        cr,
                        &path_cuts,
                        class_eps,
                        &mut sc,
                    )
                })
                .cloned()
                .collect();
            if surviving.is_empty() {
                raw_nodes[node_slot] = RawNode::Leaf(fallback_hole_law);
                continue;
            }
            let n_surv_laws =
                count_unique_laws(&surviving, &mut seen_law_l, &mut seen_law_r, &mut stamp);
            if n_surv_laws <= 1 {
                raw_nodes[node_slot] = RawNode::Leaf(surviving[0].law_id);
                continue;
            }
            if surviving.len() < orig_len {
                // Retry canonical facets once with dead ghost slivers removed!
                stack.push((node_slot, surviving, path_cuts, depth, true));
                continue;
            }
        }

        if chosen_plane.is_none() {
            let mut best_a = 0usize;
            for i in 1..regs.len() {
                if cheb_radii[regs[i].orig_r as usize] > cheb_radii[regs[best_a].orig_r as usize] {
                    best_a = i;
                }
            }
            let mut best_b: Option<usize> = None;
            for i in 0..regs.len() {
                if regs[i].law_id != regs[best_a].law_id
                    && best_b.is_none_or(|b| {
                        cheb_radii[regs[i].orig_r as usize] > cheb_radii[regs[b].orig_r as usize]
                    })
                {
                    best_b = Some(i);
                }
            }

            // Step B: Exact LP Separating Hyperplane on distinct-law pairs in `regs`.
            let mut pairs_tried = 0usize;
            'lp_sep: for i in 0..regs.len() {
                let ai = if i == 0 { best_a } else { i };
                for bi in 0..regs.len() {
                    if regs[bi].law_id == regs[ai].law_id {
                        continue;
                    }
                    pairs_tried += 1;
                    match find_lp_separating_hyperplane(
                        centered,
                        aabb,
                        canon,
                        &extra_planes,
                        &regs[ai],
                        &regs[bi],
                        &path_cuts,
                        class_eps,
                    ) {
                        LpSepResult::Plane(mut pl, r_star) => {
                            if storage_scalar == ScalarType::F32 {
                                quantize_plane_for_f32(&mut pl, c_eff, s_eff, inv_s_eff, use_shift);
                            }
                            let nnz = plane_nnz_metric(&pl.a, inv_s_eff);
                            let fake_pid = (n_canon + extra_planes.len()) as u32;
                            let sep_try = eval_exact_plane(
                                fake_pid,
                                &pl,
                                nnz,
                                depth > 0,
                                &regs,
                                &extra_planes,
                                &path_cuts,
                                &mut sc,
                                &mut seen_law_l,
                                &mut seen_law_r,
                                &mut stamp,
                            );
                            if let Some((sc_tuple, sides)) = sep_try {
                                if sc_tuple < best_score {
                                    best_score = sc_tuple;
                                    chosen_plane = Some((fake_pid, Some(pl), sides));
                                    if sc_tuple.0 < n_cur_laws {
                                        break 'lp_sep;
                                    }
                                }
                            } else if r_star <= 1.0e-6 {
                                // Adjacent regions have at most sub-1e-6 solver facet jitter:
                                // retry the LP-certified separating hyperplane at `sep_eps`!
                                let sep_eps = (r_star.max(0.0) * 2.0 + class_eps * 2.0).min(2.0e-6);
                                let mut sides = Vec::with_capacity(regs.len());
                                let mut nl_regs = 0usize;
                                let mut nr_regs = 0usize;
                                let mut n_nonempty = 0usize;
                                for cr in &regs {
                                    let side = classify_clipped_region(
                                        centered,
                                        aabb,
                                        canon,
                                        &extra_planes,
                                        cr,
                                        fake_pid,
                                        &pl,
                                        &path_cuts,
                                        depth > 0,
                                        sep_eps,
                                        &mut sc,
                                        None,
                                        None,
                                    );
                                    sides.push(side);
                                    if side == RegionSide::Empty {
                                        continue;
                                    }
                                    n_nonempty += 1;
                                    if matches!(side, RegionSide::Left | RegionSide::Both) {
                                        nl_regs += 1;
                                    }
                                    if matches!(side, RegionSide::Right | RegionSide::Both) {
                                        nr_regs += 1;
                                    }
                                }
                                if nl_regs > 0 && nr_regs > 0 && nl_regs.min(nr_regs) < n_nonempty {
                                    chosen_plane = Some((fake_pid, Some(pl), sides));
                                    break 'lp_sep;
                                }
                                if sep_diag.is_empty() {
                                    sep_diag = format!(
                                        "plane_rejected(r_star={r_star:.3e},nl={nl_regs},nr={nr_regs},ne={n_nonempty},rA={},rB={})",
                                        regs[ai].orig_r, regs[bi].orig_r
                                    );
                                }
                            } else if sep_diag.is_empty() {
                                sep_diag = format!(
                                    "plane_rstar_gt_1e6(r_star={r_star:.3e},rA={},rB={})",
                                    regs[ai].orig_r, regs[bi].orig_r
                                );
                            }
                        }
                        LpSepResult::CommonInterior(rad) => {
                            overlap_witness_radius =
                                Some(overlap_witness_radius.map_or(rad, |cur| cur.max(rad)));
                        }
                        LpSepResult::Indeterminate(msg) => {
                            if sep_diag.is_empty() {
                                sep_diag = format!(
                                    "indet({msg},rA={},rB={})",
                                    regs[ai].orig_r, regs[bi].orig_r
                                );
                            }
                        }
                    }
                    if pairs_tried >= 8 {
                        break 'lp_sep;
                    }
                }
            }

            // Step C: Synthetic axis-median & Chebyshev bisector fallback if LP separation did not succeed.
            if chosen_plane.is_none() {
                let mut synth_cands: Vec<CanonicalPlane> = Vec::with_capacity(p + 1);
                let mut vals = Vec::with_capacity(regs.len());
                for j in 0..p {
                    vals.clear();
                    for cr in &regs {
                        vals.push(cr.x_int[j]);
                    }
                    vals.sort_by(|a, b| a.total_cmp(b));
                    let mid = vals.len() / 2;
                    let med = 0.5 * (vals[mid - 1] + vals[mid]);
                    if med.is_finite() {
                        let mut a = vec![0.0_f64; p];
                        a[j] = 1.0;
                        synth_cands.push(CanonicalPlane {
                            a,
                            b: med,
                            freq_neg: 1,
                            freq_pos: 1,
                        });
                    }
                }
                if let Some(bi) = best_b {
                    let mut diff = vec![0.0_f64; p];
                    let mut n2 = 0.0_f64;
                    for j in 0..p {
                        let d = regs[bi].x_int[j] - regs[best_a].x_int[j];
                        diff[j] = d;
                        n2 = fmadd(d, d, n2);
                    }
                    if n2 > 1.0e-20 && n2.is_finite() {
                        let inv_n = 1.0 / n2.sqrt();
                        let mut b_bis = 0.0_f64;
                        for j in 0..p {
                            diff[j] *= inv_n;
                            let mid_j = 0.5 * (regs[best_a].x_int[j] + regs[bi].x_int[j]);
                            b_bis = fmadd(diff[j], mid_j, b_bis);
                        }
                        synth_cands.push(CanonicalPlane {
                            a: diff,
                            b: b_bis,
                            freq_neg: 1,
                            freq_pos: 1,
                        });
                    }
                }

                let synth_base_id = (n_canon + extra_planes.len()) as u32;
                for (si, mut pl) in synth_cands.into_iter().enumerate() {
                    if storage_scalar == ScalarType::F32 {
                        quantize_plane_for_f32(&mut pl, c_eff, s_eff, inv_s_eff, use_shift);
                    }
                    let nnz = plane_nnz_metric(&pl.a, inv_s_eff);
                    let fake_pid = synth_base_id + si as u32;
                    if let Some((sc_tuple, sides)) = eval_exact_plane(
                        fake_pid,
                        &pl,
                        nnz,
                        depth > 0,
                        &regs,
                        &extra_planes,
                        &path_cuts,
                        &mut sc,
                        &mut seen_law_l,
                        &mut seen_law_r,
                        &mut stamp,
                    ) {
                        if sc_tuple < best_score {
                            best_score = sc_tuple;
                            chosen_plane = Some((fake_pid, Some(pl), sides));
                        }
                    }
                }
            }
        }

        let Some((raw_pid, synth_opt, sides)) = chosen_plane else {
            let reason = if let Some(ov_r) = overlap_witness_radius {
                format!(
                    "overlapping regions with distinct laws (certified common interior radius {ov_r:.3e})"
                )
            } else if !sep_diag.is_empty() {
                format!("regions could not be separated within numerical tolerance ({sep_diag})")
            } else {
                "regions could not be separated within numerical tolerance (thin or degenerate polytopes)".to_string()
            };
            return Err(CodegenError::FastBstSeparationFailed(format!(
                "no separating hyperplane found at depth {depth} for {n_cur_laws} unique laws across {} non-empty regions ({reason}); use CodegenIndexMode::TondelOhdd or Bvh",
                regs.len()
            )));
        };

        let final_pid = if let Some(pl) = synth_opt {
            // Deduplicate synthetic planes by exact normalized bit pattern so identical splits
            // across sibling branches share one `plane_id` and fold cleanly in the bottom-up DAG!
            let mut key = Vec::with_capacity(p + 1);
            for &v in &pl.a {
                key.push((if v == 0.0 { 0.0 } else { v }).to_bits());
            }
            key.push((if pl.b == 0.0 { 0.0 } else { pl.b }).to_bits());
            if let Some(&existing_id) = extra_plane_map.get(&key) {
                existing_id
            } else {
                let id = (n_canon + extra_planes.len()) as u32;
                extra_planes.push(pl);
                extra_plane_map.insert(key, id);
                id
            }
        } else {
            raw_pid
        };
        let split_pl = if (final_pid as usize) < n_canon {
            canon.planes[final_pid as usize].clone()
        } else {
            extra_planes[final_pid as usize - n_canon].clone()
        };

        // Partition `regs` into `left_regs` and `right_regs`, dropping `Empty` ghost regions,
        // tightening clipped AABBs, and computing valid interior witnesses for straddling regions!
        let mut left_regs: Vec<ClippedReg> = Vec::with_capacity(regs.len());
        let mut right_regs: Vec<ClippedReg> = Vec::with_capacity(regs.len());
        let mut xl_buf = vec![0.0_f64; p];
        let mut xr_buf = vec![0.0_f64; p];
        let fallback_hole_law = hole_extrap_law(&regs);

        for (cr, side) in regs.into_iter().zip(sides) {
            match side {
                RegionSide::Empty => {}
                RegionSide::Left => left_regs.push(cr),
                RegionSide::Right => right_regs.push(cr),
                RegionSide::Both => {
                    // Recompute interior witnesses `xl_buf`, `xr_buf` for straddling region.
                    let recheck = classify_clipped_region(
                        centered,
                        aabb,
                        canon,
                        &extra_planes,
                        &cr,
                        final_pid,
                        &split_pl,
                        &path_cuts,
                        depth > 0,
                        class_eps,
                        &mut sc,
                        Some(&mut xl_buf),
                        Some(&mut xr_buf),
                    );
                    match recheck {
                        RegionSide::Empty => {}
                        RegionSide::Left => left_regs.push(cr),
                        RegionSide::Right => right_regs.push(cr),
                        RegionSide::Both => {
                            let mut cl = cr.clone();
                            if tighten_box_by_cut(
                                &mut cl.lb,
                                &mut cl.ub,
                                &split_pl.a,
                                split_pl.b,
                                -1,
                            ) {
                                cl.x_int.copy_from_slice(&xl_buf);
                                cl.clipped = true;
                                left_regs.push(cl);
                            }
                            let mut cr_r = cr;
                            if tighten_box_by_cut(
                                &mut cr_r.lb,
                                &mut cr_r.ub,
                                &split_pl.a,
                                split_pl.b,
                                1,
                            ) {
                                cr_r.x_int.copy_from_slice(&xr_buf);
                                cr_r.clipped = true;
                                right_regs.push(cr_r);
                            }
                        }
                    }
                }
            }
        }

        if left_regs.is_empty() && right_regs.is_empty() {
            raw_nodes[node_slot] = RawNode::Leaf(fallback_hole_law);
            continue;
        }
        if left_regs.is_empty() || right_regs.is_empty() {
            let survived_left = !left_regs.is_empty();
            let non_empty = if survived_left { left_regs } else { right_regs };
            let n_rem = count_unique_laws(&non_empty, &mut seen_law_l, &mut seen_law_r, &mut stamp);
            if n_rem <= 1 {
                raw_nodes[node_slot] = RawNode::Leaf(non_empty[0].law_id);
                continue;
            }
            // One side became empty after dropping ghost regions; re-process `non_empty` in place
            // at the same slot with the extra cut recorded so we never silently drop a law!
            let mut next_cuts = path_cuts;
            next_cuts.push(PathCut {
                plane_idx: final_pid,
                sign: if survived_left { -1 } else { 1 },
            });
            stack.push((node_slot, non_empty, next_cuts, depth + 1, purged));
            continue;
        }

        if n_internal_created >= max_nodes {
            return Err(CodegenError::FastBstSeparationFailed(format!(
                "FastBst exceeded fast_bst_max_nodes ({max_nodes}) while separating {n_cur_laws} unique laws; increase fast_bst_max_nodes or use CodegenIndexMode::TondelOhdd or Bvh"
            )));
        }
        n_internal_created += 1;

        let left_slot = raw_nodes.len();
        let right_slot = left_slot + 1;
        raw_nodes.push(RawNode::Leaf(0));
        raw_nodes.push(RawNode::Leaf(0));
        raw_nodes[node_slot] = RawNode::Branch {
            plane_idx: final_pid,
            left: left_slot,
            right: right_slot,
        };

        let mut right_cuts = path_cuts.clone();
        right_cuts.push(PathCut {
            plane_idx: final_pid,
            sign: 1,
        });
        let mut left_cuts = path_cuts;
        left_cuts.push(PathCut {
            plane_idx: final_pid,
            sign: -1,
        });

        // Push right first so left is explored first (deterministic DFS).
        stack.push((right_slot, right_regs, right_cuts, depth + 1, false));
        stack.push((left_slot, left_regs, left_cuts, depth + 1, false));
    }

    // Bottom-up DAG folding (`fold_tree`): collapse `left == right` and deduplicate identical subtrees.
    let n_raw = raw_nodes.len();
    // Encoding in `canon_ref`: `>= 0` => internal index in `dedup_nodes`, `< 0` => `-(law_id + 1)`.
    let mut canon_ref = vec![0i64; n_raw];
    let mut dedup_nodes: Vec<(u32, i64, i64)> = Vec::new();
    let mut node_map: HashMap<(u32, i64, i64), i64> = HashMap::new();
    let mut dag_merges = 0usize;

    // Iterative post-order traversal over `raw_nodes`.
    let mut post_st: Vec<(usize, bool)> = vec![(0, false)];
    while let Some((u, exit)) = post_st.pop() {
        match raw_nodes[u] {
            RawNode::Leaf(lid) => {
                canon_ref[u] = -(lid as i64) - 1;
            }
            RawNode::Branch {
                plane_idx,
                left,
                right,
            } => {
                if !exit {
                    post_st.push((u, true));
                    post_st.push((right, false));
                    post_st.push((left, false));
                } else {
                    let l_ref = canon_ref[left];
                    let r_ref = canon_ref[right];
                    if l_ref == r_ref {
                        canon_ref[u] = l_ref;
                        dag_merges += 1;
                    } else if let Some(&existing) = node_map.get(&(plane_idx, l_ref, r_ref)) {
                        canon_ref[u] = existing;
                        dag_merges += 1;
                    } else {
                        let nid = dedup_nodes.len() as i64;
                        dedup_nodes.push((plane_idx, l_ref, r_ref));
                        node_map.insert((plane_idx, l_ref, r_ref), nid);
                        canon_ref[u] = nid;
                    }
                }
            }
        }
    }

    let root_ref = canon_ref[0];
    if root_ref < 0 {
        let root_law = (-root_ref - 1) as u32;
        return Ok((
            root_law,
            raw_nodes,
            extra_planes,
            1,
            dag_merges,
            Vec::new(),
            Vec::new(),
        ));
    }

    // BFS renumbering from root for cache-hot internal node and plane ordering!
    let n_dedup = dedup_nodes.len();
    let mut bfs_id = vec![u32::MAX; n_dedup];
    let mut bfs_order: Vec<usize> = Vec::with_capacity(n_dedup);
    let mut q = VecDeque::new();
    bfs_id[root_ref as usize] = 0;
    bfs_order.push(root_ref as usize);
    q.push_back(root_ref as usize);
    while let Some(u) = q.pop_front() {
        let (_, l, r) = dedup_nodes[u];
        for ch in [l, r] {
            if ch >= 0 {
                let cu = ch as usize;
                if bfs_id[cu] == u32::MAX {
                    bfs_id[cu] = bfs_order.len() as u32;
                    bfs_order.push(cu);
                    q.push_back(cu);
                }
            }
        }
    }

    let n_int = bfs_order.len() as u32;
    let mut used_plane_map: HashMap<u32, u32> = HashMap::new();
    let mut used_plane_indices: Vec<u32> = Vec::new();
    let mut bfs_nodes = Vec::with_capacity(bfs_order.len());

    let map_child = |c: i64| -> u32 {
        if c >= 0 {
            bfs_id[c as usize]
        } else {
            let lid = (-c - 1) as u32;
            n_int + lid
        }
    };

    for &orig_u in &bfs_order {
        let (raw_pid, l, r) = dedup_nodes[orig_u];
        let compact_pid = if let Some(&id) = used_plane_map.get(&raw_pid) {
            id
        } else {
            let id = used_plane_indices.len() as u32;
            used_plane_indices.push(raw_pid);
            used_plane_map.insert(raw_pid, id);
            id
        };
        bfs_nodes.push(FastBstNode {
            plane_id: compact_pid,
            left: map_child(l),
            right: map_child(r),
        });
    }

    Ok((
        0u32,
        raw_nodes,
        extra_planes,
        n_active_laws,
        dag_merges,
        bfs_nodes,
        used_plane_indices,
    ))
}

/// Compact reachable active laws into `0..n_active_laws`, preserving unreachable/pruned laws at
/// `n_active_laws..n_all_laws` so `_eval_region` remains 100% exact for all `region_id in 0..nr`.
fn compact_active_laws(
    raw_root: u32,
    mut nodes: Vec<FastBstNode>,
    n_active_init: usize,
    law_len: usize,
    unique_laws: &mut Vec<f64>,
    law_rep_region: &mut Vec<u32>,
    reg_to_law: &mut [u32],
) -> (u32, Vec<FastBstNode>, usize, usize) {
    let n_total_init = unique_laws.len() / law_len;
    let n_int = nodes.len() as u32;
    let mut reachable = vec![false; n_active_init];

    if nodes.is_empty() {
        reachable[raw_root as usize] = true;
    } else {
        for nd in &nodes {
            if nd.left >= n_int {
                reachable[(nd.left - n_int) as usize] = true;
            }
            if nd.right >= n_int {
                reachable[(nd.right - n_int) as usize] = true;
            }
        }
    }

    if reachable.iter().all(|&b| b) {
        return (raw_root, nodes, n_active_init, n_total_init);
    }

    let mut remap = vec![0u32; n_total_init];
    let mut new_laws = Vec::with_capacity(unique_laws.len());
    let mut new_reps = Vec::with_capacity(n_active_init);

    for old_l in 0..n_active_init {
        if reachable[old_l] {
            let new_l = (new_laws.len() / law_len) as u32;
            remap[old_l] = new_l;
            new_laws.extend_from_slice(&unique_laws[old_l * law_len..(old_l + 1) * law_len]);
            new_reps.push(law_rep_region[old_l]);
        }
    }
    let n_active_final = new_reps.len();

    for old_l in 0..n_active_init {
        if !reachable[old_l] {
            let new_l = (new_laws.len() / law_len) as u32;
            remap[old_l] = new_l;
            new_laws.extend_from_slice(&unique_laws[old_l * law_len..(old_l + 1) * law_len]);
        }
    }
    for old_l in n_active_init..n_total_init {
        let new_l = (new_laws.len() / law_len) as u32;
        remap[old_l] = new_l;
        new_laws.extend_from_slice(&unique_laws[old_l * law_len..(old_l + 1) * law_len]);
    }

    for r_l in reg_to_law.iter_mut() {
        *r_l = remap[*r_l as usize];
    }
    let final_root = if nodes.is_empty() {
        remap[raw_root as usize]
    } else {
        for nd in &mut nodes {
            if nd.left >= n_int {
                nd.left = n_int + remap[(nd.left - n_int) as usize];
            }
            if nd.right >= n_int {
                nd.right = n_int + remap[(nd.right - n_int) as usize];
            }
        }
        0u32
    };

    *unique_laws = new_laws;
    *law_rep_region = new_reps;
    (final_root, nodes, n_active_final, n_total_init)
}

/// Pre-denormalize a split plane `a_hat^T q_hat <= b_hat` into raw physical `theta` (or shifted
/// `theta - c_eff`) coordinates via 106-bit EFT, snap tiny relative entries to exact `0.0`,
/// scale for safe `storage_scalar` representation, and classify as `AxisAligned` vs `Sparse`.
#[allow(clippy::too_many_arguments)]
fn denormalize_plane_eft(
    a_hat: &[f64],
    b_hat: f64,
    c_eff: &[f64],
    s_eff: &[f64],
    inv_s_eff: &[f64],
    use_shift: bool,
    storage_scalar: ScalarType,
) -> Result<(Vec<f64>, FastBstPlane), CodegenError> {
    let p = a_hat.len();
    let mut a_phys = vec![0.0_f64; p];
    let mut max_scaled = 0.0_f64;
    for j in 0..p {
        let aj = a_hat[j] * inv_s_eff[j];
        a_phys[j] = aj;
        max_scaled = max_scaled.max((aj * s_eff[j]).abs());
    }

    // Scale-invariant snapping of near-zero normal components BEFORE computing `b_phys_raw`,
    // preventing residual `a_j * c_eff[j]` offset bias under large coordinate shifts!
    let snap = 1.0e-13 * max_scaled;
    let mut max_a_abs = 0.0_f64;
    for j in 0..p {
        if max_scaled > 0.0 && (a_phys[j] * s_eff[j]).abs() < snap {
            a_phys[j] = 0.0;
        } else {
            max_a_abs = max_a_abs.max(a_phys[j].abs());
        }
    }

    let b_phys_raw = if use_shift {
        b_hat
    } else {
        let (dot_hi, dot_lo) = eft_dot(&a_phys, c_eff);
        let (s1, e1) = two_sum(b_hat, dot_hi);
        if s1.is_finite() && (e1 + dot_lo).is_finite() {
            s1 + (e1 + dot_lo)
        } else {
            b_hat + dot_hi
        }
    };

    // Rescale `(a_phys, b_phys)` by `1 / max_a_abs` so coefficients stay O(1) and never overflow F32.
    let inv_scale = if max_a_abs > 0.0 && max_a_abs.is_finite() {
        1.0 / max_a_abs
    } else {
        1.0
    };
    let mut flat = Vec::with_capacity(p + 1);
    let mut nz_terms: Vec<(usize, f64)> = Vec::new();
    for j in 0..p {
        let v = quantize_scalar(a_phys[j] * inv_scale, storage_scalar, "fast_bst_plane_a")?;
        flat.push(v);
        if v != 0.0 {
            nz_terms.push((j, v));
        }
    }
    let b_q = quantize_scalar(b_phys_raw * inv_scale, storage_scalar, "fast_bst_plane_b")?;
    flat.push(b_q);

    let meta = if nz_terms.len() == 1 {
        let (dim, coeff) = nz_terms[0];
        let thresh_raw = b_phys_raw / a_phys[dim];
        let thresh_q = quantize_scalar(thresh_raw, storage_scalar, "fast_bst_plane_b")?;
        FastBstPlane::AxisAligned {
            dim,
            positive: coeff > 0.0,
            thresh: thresh_q,
        }
    } else {
        FastBstPlane::Sparse {
            terms: nz_terms,
            rhs: b_q,
        }
    };
    Ok((flat, meta))
}

/// Exact longest root-to-leaf path length on the folded DAG via iterative post-order DP.
fn compute_dag_depth(root: u32, nodes: &[FastBstNode]) -> usize {
    let n_int = nodes.len();
    if n_int == 0 || (root as usize) >= n_int {
        return 0;
    }
    let mut depth_dp = vec![0usize; n_int];
    let mut state = vec![0u8; n_int];
    let mut st = vec![(root as usize, false)];
    while let Some((u, exit)) = st.pop() {
        if !exit {
            if state[u] != 0 {
                continue;
            }
            state[u] = 1;
            st.push((u, true));
            let nd = nodes[u];
            for ch in [nd.left, nd.right] {
                if (ch as usize) < n_int && state[ch as usize] == 0 {
                    st.push((ch as usize, false));
                }
            }
        } else {
            let nd = nodes[u];
            let ld = if (nd.left as usize) < n_int {
                depth_dp[nd.left as usize]
            } else {
                0
            };
            let rd = if (nd.right as usize) < n_int {
                depth_dp[nd.right as usize]
            } else {
                0
            };
            depth_dp[u] = 1 + ld.max(rd);
            state[u] = 2;
        }
    }
    depth_dp[root as usize]
}

/// Compute exact sound worst-case arithmetic FLOPs for [`PreparedFastBst`].
#[allow(clippy::too_many_arguments)]
fn compute_fast_bst_wcet_flops(
    root: u32,
    nodes: &[FastBstNode],
    planes_meta: &[FastBstPlane],
    unique_laws: &[f64],
    p: usize,
    n_out: usize,
    n_active_laws: usize,
    max_depth: usize,
    is_inlined: bool,
    use_shift: bool,
) -> usize {
    // Include `<prefix>_eval` input + output finiteness subtractions (`p + n_out`) to match
    // `Bvh`/`TondelOhdd`'s sound `<prefix>_eval` WCET FLOP definition.
    let finite_check_flops = p.saturating_add(n_out);
    let shift_flops = if use_shift { p } else { 0 };
    if !is_inlined {
        let trav = max_depth.saturating_mul((2 * p).saturating_sub(1));
        let law = n_out.saturating_mul(2 * p);
        return finite_check_flops
            .saturating_add(shift_flops)
            .saturating_add(trav)
            .saturating_add(law);
    }

    // Exact path-wise FLOP DP on the inlined DAG (axis splits = 0 FLOPs, constant rows = 0 FLOPs!).
    let stride = p + 1;
    let mut leaf_flops = vec![0usize; n_active_laws];
    for lid in 0..n_active_laws {
        let base = lid * n_out * stride;
        let mut cost = 0usize;
        for i in 0..n_out {
            let row = &unique_laws[base + i * stride..base + (i + 1) * stride];
            let nnz = row[..p].iter().filter(|&&v| v != 0.0).count();
            if nnz > 0 {
                let has_g = row[p] != 0.0;
                // `nnz` multiplies + `(nnz - 1)` adds + `1` add for non-zero `g`.
                cost = cost.saturating_add(2 * nnz - 1 + usize::from(has_g));
            }
        }
        leaf_flops[lid] = cost;
    }

    let n_int = nodes.len();
    if n_int == 0 {
        return finite_check_flops
            .saturating_add(shift_flops)
            .saturating_add(leaf_flops[root as usize]);
    }

    let mut dp = vec![0usize; n_int];
    let mut state = vec![0u8; n_int];
    let mut st = vec![(root as usize, false)];
    while let Some((u, exit)) = st.pop() {
        if !exit {
            if state[u] != 0 {
                continue;
            }
            state[u] = 1;
            st.push((u, true));
            let nd = nodes[u];
            for ch in [nd.left, nd.right] {
                if (ch as usize) < n_int && state[ch as usize] == 0 {
                    st.push((ch as usize, false));
                }
            }
        } else {
            let nd = nodes[u];
            let p_cost = match &planes_meta[nd.plane_id as usize] {
                FastBstPlane::AxisAligned { .. } => 0usize,
                FastBstPlane::Sparse { terms, .. } => (2 * terms.len()).saturating_sub(1),
            };
            let lc = if (nd.left as usize) < n_int {
                dp[nd.left as usize]
            } else {
                leaf_flops[nd.left as usize - n_int]
            };
            let rc = if (nd.right as usize) < n_int {
                dp[nd.right as usize]
            } else {
                leaf_flops[nd.right as usize - n_int]
            };
            dp[u] = p_cost.saturating_add(lc.max(rc));
            state[u] = 2;
        }
    }
    finite_check_flops
        .saturating_add(shift_flops)
        .saturating_add(dp[root as usize])
}

/// Conservative `.text` + `.rodata` literal-pool Flash byte estimate for an inlined `FastBst` DAG
/// (`s_<prefix>_eval_core` + `s_<prefix>_locate_law`), calibrated against GCC `-O2` `size -A`.
fn estimate_inlined_fast_bst_flash_bytes(
    nodes: &[FastBstNode],
    planes_meta: &[FastBstPlane],
    unique_laws: &[f64],
    p: usize,
    n_out: usize,
    n_active_laws: usize,
    scalar: ScalarType,
) -> usize {
    let s = scalar.size_bytes();
    let stride = p + 1;
    // 1. Machine code for internal split branches emitted in BOTH `eval_core` and `locate_law`.
    let mut node_text_bytes = 0usize;
    for nd in nodes {
        let per_fn = match &planes_meta[nd.plane_id as usize] {
            FastBstPlane::AxisAligned { .. } => 16usize,
            FastBstPlane::Sparse { terms, .. } => {
                24usize.saturating_add(terms.len().saturating_mul(18))
            }
        };
        node_text_bytes = node_text_bytes.saturating_add(per_fn.saturating_mul(2));
    }
    // 2. Floating-point constant literal pool for inlined split coefficients and thresholds.
    let mut plane_lit_bytes = 0usize;
    for pl in planes_meta {
        let n_consts = match pl {
            FastBstPlane::AxisAligned { .. } => 1usize,
            FastBstPlane::Sparse { terms, .. } => terms.len().saturating_add(1),
        };
        plane_lit_bytes = plane_lit_bytes.saturating_add(n_consts.saturating_mul(s));
    }
    // 3. Machine code + constant literals for active leaf evaluations emitted in `eval_core`.
    let mut leaf_bytes = 0usize;
    for lid in 0..n_active_laws {
        let base = lid * n_out * stride;
        for i in 0..n_out {
            let row = &unique_laws[base + i * stride..base + (i + 1) * stride];
            let nnz = row[..p].iter().filter(|&&v| v != 0.0).count();
            let has_g = row[p] != 0.0;
            let n_lits = nnz.saturating_add(usize::from(has_g || nnz == 0));
            let code_b = 12usize.saturating_add(nnz.saturating_mul(14));
            leaf_bytes = leaf_bytes
                .saturating_add(code_b)
                .saturating_add(n_lits.saturating_mul(s));
        }
    }
    node_text_bytes
        .saturating_add(plane_lit_bytes)
        .saturating_add(leaf_bytes)
}
