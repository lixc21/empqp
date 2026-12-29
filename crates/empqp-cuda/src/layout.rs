//! Host-side GPU table packing built on the unified [`empqp_online::index::preprocess`] geometry
//! pipeline (`CenteredHalfspaces`, certified weak-duality `RegionAabbBounds`, Farkas isolation)
//! and [`empqp_core::eft`] IEEE-754 directed rounding.
//!
//! Supports both:
//! 1. Oblique Separating-Plane BIH packing ([`PackedCudaTable::from_solution`]) for
//!    `F32` / `F64` / `MixedF32F64` SMEM/L2 kernels; and
//! 2. Zero-duplication [`ExactSearchIndex`] packing ([`PackedCudaTable::from_index`]) feeding
//!    the Pareto-Slim + 4-stream pinned CUDA engine directly.

use empqp_core::cpu::fmadd;
use empqp_core::eft::{eft_affine_eval, f64_to_f32_down, f64_to_f32_up};
use empqp_core::lp::STACK_LP_MAX_D;
use empqp_core::types::ExplicitSolution;
use empqp_online::index::preprocess::{
    certify_region_isolation_farkas, lp_certified_max_support, CenteredHalfspaces,
    RegionAabbBounds, SupportLpScratch,
};
use empqp_online::index::ExactSearchIndex;

use crate::pareto::PackedCudaIndex;

/// Precision mode for GPU explicit table storage and evaluation.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum CudaPrecision {
    /// Pure FP32 storage and evaluation for peak GPU batch throughput.
    F32 = 0,
    /// Pure FP64 storage and evaluation (exact certified `<= 1e-12` parity).
    F64 = 1,
    /// Mixed-precision certified mode: outwardly rounded FP32 BVH + FP32 halfspace screen,
    /// followed by exact FP64 halfspace verification and exact FP64 affine law evaluation.
    MixedF32F64 = 2,
}

impl CudaPrecision {
    #[inline]
    pub fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::F32),
            1 => Some(Self::F64),
            2 => Some(Self::MixedF32F64),
            _ => None,
        }
    }

    /// Default normalized `[-1, 1]^p` membership tolerance matching precision guarantees.
    #[inline]
    pub fn default_tol(self) -> f64 {
        match self {
            Self::F32 => 1.0e-5,
            Self::F64 | Self::MixedF32F64 => 1.0e-7,
        }
    }
}

/// BVH leaf flag stored in bit 31 of `bvh_meta[2 * ni + 1]`.
pub const BVH_LEAF_BIT: u32 = 0x8000_0000;

/// Missing child sentinel for internal BVH nodes (bit 31 == 0, unambiguous vs `BVH_LEAF_BIT`).
pub const BVH_CHILD_NONE: u32 = 0x7FFF_FFFF;

/// Region strict-interior isolation flag stored in bit 31 of `reg_hs_len_iso[r]`.
pub const REG_ISOLATED_BIT: u32 = 0x8000_0000;

/// Sentinel region index when no explicit region matched.
pub const REGION_NONE: u32 = u32::MAX;

/// Maximum BVH depth supported by the fixed-size GPU traversal stack (`kMaxBvhStack`).
pub const MAX_GPU_BVH_DEPTH: u32 = 48;

/// Maximum regions per GPU BVH leaf.
const GPU_LEAF_CAP: usize = 4;

struct RawBvhNode {
    left: u32,
    right: u32,
    leaf_start: u32,
    leaf_end: u32,
    /// For internal nodes (`left != REGION_NONE`): `[w_0..w_{p-1}, l_min, l_max, r_min, r_max]`.
    slab_f64: Vec<f64>,
}

/// Host-packed, BVH-leaf-ordered GPU explicit lookup table ready for device upload.
#[derive(Clone, Debug)]
pub struct PackedCudaTable {
    pub n: u32,
    pub p: u32,
    pub n_regions: u32,
    pub n_bvh_nodes: u32,
    pub n_internal_nodes: u32,
    pub n_halfspaces: u32,
    pub precision: CudaPrecision,
    pub has_primal_laws: bool,
    pub max_bvh_depth: u32,
    pub n_isolated_regions: usize,

    pub tol_f64: f64,
    pub strict_cutoff_f64: f64,
    pub tol_f32: f32,
    pub screen_tol_f32: f32,
    pub strict_cutoff_f32: f32,

    pub theta_center_f64: Vec<f64>,
    pub theta_inv_scale_f64: Vec<f64>,
    pub theta_center_f32: Vec<f32>,
    pub theta_inv_scale_f32: Vec<f32>,

    /// `[n_bvh_nodes * 2]`: internal `[left, right]` (`0..n_internal_nodes`), leaf `[r_start, r_count | BVH_LEAF_BIT]`.
    pub bvh_meta: Vec<u32>,
    /// `[n_regions]`: starting halfspace row index in `halfspaces_*` for BVH-ordered region `r`.
    pub reg_hs_start: Vec<u32>,
    /// `[n_regions]`: `(hs_len) | (if isolated { REG_ISOLATED_BIT } else { 0 })`.
    pub reg_hs_len_iso: Vec<u32>,
    /// `[n_regions]`: original `ExplicitSolution` region index for BVH-ordered region `r`.
    pub reg_orig_id: Vec<u32>,

    /// FP32 payloads (populated for `F32` and `MixedF32F64`).
    pub bvh_bounds_f32: Vec<f32>,
    pub bvh_slabs_f32: Vec<f32>,
    pub reg_bounds_f32: Vec<f32>,
    pub halfspaces_f32: Vec<f32>,
    pub laws_f32: Vec<f32>,

    /// FP64 payloads (populated for `F64` and `MixedF32F64` as required).
    pub bvh_bounds_f64: Vec<f64>,
    pub bvh_slabs_f64: Vec<f64>,
    pub reg_bounds_f64: Vec<f64>,
    pub halfspaces_f64: Vec<f64>,
    pub laws_f64: Vec<f64>,
}

impl PackedCudaTable {
    /// Pack an [`ExactSearchIndex`] directly into a zero-duplication Pareto-Slim host table
    /// ready for [`crate::CudaParetoTable::from_packed_on_device`].
    pub fn from_index(index: &ExactSearchIndex) -> Result<PackedCudaIndex, String> {
        PackedCudaIndex::from_index(index)
    }

    /// Pack an [`ExplicitSolution`] into a normalized, LP-AABB-tightened, oblique-slab BIH GPU layout.
    pub fn from_solution(
        solution: &ExplicitSolution,
        precision: CudaPrecision,
        tol: f64,
    ) -> Result<Self, String> {
        if solution.n == 0 || solution.p == 0 {
            return Err(format!(
                "invalid dimensions n={}, p={}",
                solution.n, solution.p
            ));
        }
        if !tol.is_finite() || tol < 0.0 {
            return Err(format!(
                "tolerance must be finite and non-negative, got {tol}"
            ));
        }

        let n = solution.n;
        let p = solution.p;
        let nr = solution.n_regions;
        let nh = solution.b_reg.len();

        if n > u32::MAX as usize || p > (u32::MAX as usize).saturating_sub(4) {
            return Err(format!("dimensions n={n}, p={p} exceed GPU u32 limits"));
        }
        if nr >= BVH_LEAF_BIT as usize {
            return Err(format!("n_regions={nr} exceeds GPU BVH indexing limit"));
        }
        let expected_offsets = nr
            .checked_add(1)
            .ok_or_else(|| "n_regions + 1 overflow".to_string())?;
        if solution.region_halfspace_offsets.len() != expected_offsets {
            return Err(format!(
                "region_halfspace_offsets len {} != n_regions + 1 ({expected_offsets})",
                solution.region_halfspace_offsets.len()
            ));
        }
        let expected_a_len = nh
            .checked_mul(p)
            .ok_or_else(|| "n_halfspaces * p overflow".to_string())?;
        if solution.a_reg.len() != expected_a_len {
            return Err(format!(
                "a_reg len {} != n_halfspaces * p ({expected_a_len})",
                solution.a_reg.len()
            ));
        }
        let expected_cheb_len = nr
            .checked_mul(p)
            .ok_or_else(|| "n_regions * p overflow".to_string())?;
        if solution.cheb_centers.len() != expected_cheb_len {
            return Err(format!(
                "cheb_centers len {} != n_regions * p ({expected_cheb_len})",
                solution.cheb_centers.len()
            ));
        }

        let mut scale_eff = Vec::with_capacity(p);
        let mut inv_scale = Vec::with_capacity(p);
        for j in 0..p {
            let raw_s = solution.theta_scale.get(j).copied().unwrap_or(1.0);
            if !raw_s.is_finite() || raw_s < 0.0 {
                return Err(format!("invalid theta_scale[{j}]={raw_s}"));
            }
            let s = if raw_s == 0.0 { 1.0 } else { raw_s };
            let inv_s = 1.0 / s;
            if !inv_s.is_finite() || inv_s <= 0.0 {
                return Err(format!(
                    "subnormal theta_scale[{j}]={raw_s} produces non-finite inv_scale"
                ));
            }
            if matches!(precision, CudaPrecision::F32) {
                let s32 = s as f32;
                let inv_s32 = inv_s as f32;
                if !s32.is_finite() || s32 <= 0.0 || !inv_s32.is_finite() || inv_s32 <= 0.0 {
                    return Err(format!(
                        "theta_scale[{j}]={raw_s} underflows/overflows in F32 precision"
                    ));
                }
            }
            scale_eff.push(s);
            inv_scale.push(inv_s);
        }

        let mut center = Vec::with_capacity(p);
        let mut center_eff = Vec::with_capacity(p);
        for j in 0..p {
            let raw_c = solution.theta_center.get(j).copied().unwrap_or(0.0);
            if !raw_c.is_finite() {
                return Err(format!("non-finite theta_center[{j}]={raw_c}"));
            }
            center.push(raw_c);
            if matches!(precision, CudaPrecision::F32) {
                let c32 = raw_c as f32;
                if !c32.is_finite() {
                    return Err(format!("theta_center[{j}]={raw_c} overflows F32"));
                }
                // Align host shift center exactly with the F32 center subtracted on GPU!
                center_eff.push(c32 as f64);
            } else {
                center_eff.push(raw_c);
            }
        }

        // 1. Center & normalize all region halfspaces via shared `CenteredHalfspaces::build_with_frame`,
        //    preserving `empqp-cuda`'s exact F32-aligned `center_eff` shift.
        let hs_stride = p + 1;
        let mut centered_hs = CenteredHalfspaces::build_with_frame(
            solution,
            None,
            Some(&center_eff),
            Some(&scale_eff),
            0,
        )?;
        for r in 0..nr {
            let hs_s = usize::try_from(centered_hs.hs_offsets[r])
                .map_err(|_| format!("halfspace offset overflow for region {r}"))?;
            let hs_e = usize::try_from(centered_hs.hs_offsets[r + 1])
                .map_err(|_| format!("halfspace offset overflow for region {r}"))?;
            if hs_s > hs_e || hs_e > nh {
                return Err(format!(
                    "invalid halfspace offset range [{hs_s}, {hs_e}) for region {r}"
                ));
            }
            if (hs_e - hs_s) >= REG_ISOLATED_BIT as usize {
                return Err(format!(
                    "region {r} halfspace count ({}) exceeds GPU bit-packed limit",
                    hs_e - hs_s
                ));
            }
        }

        // Restore the true original parameter domain [center - scale_eff, center + scale_eff]
        // shifted into the `center_eff` frame BEFORE `RegionAabbBounds::build` so F32-shifted
        // centers never get clamped to [-1, 1] around `center_eff`!
        let mut u_max = 1.0 + tol + 1.0e-6;
        for j in 0..p {
            let eps_dom = 4.0 * f64::EPSILON * (center[j].abs() + scale_eff[j]);
            centered_hs.dom_lo[j] = (center[j] - scale_eff[j]) - eps_dom;
            centered_hs.dom_hi[j] = (center[j] + scale_eff[j]) + eps_dom;
            let dc_u = (center[j] - center_eff[j]) * inv_scale[j];
            let pad = 16.0 * f64::EPSILON * (1.0 + dc_u.abs()) + 1.0e-12;
            let lo_n = (dc_u - 1.0) - pad;
            let hi_n = (dc_u + 1.0) + pad;
            centered_hs.dom_norm_lo[j] = lo_n;
            centered_hs.dom_norm_hi[j] = hi_n;
            let lo_p = lo_n - tol;
            let hi_p = hi_n + tol;
            u_max = u_max.max(lo_p.abs().max(hi_p.abs()) + 1.0e-6);
        }

        // 2. Compute sound certified per-region AABBs via shared `RegionAabbBounds::build`.
        let tol_lp = tol * (1.0 + 4.0 * f64::EPSILON);
        let aabb_pad = RegionAabbBounds::build(&centered_hs, tol_lp, false, 0);
        let u_centers = &centered_hs.norm_cheb_centers;
        let u_reg_lo_pad = &aabb_pad.lo;
        let u_reg_hi_pad = &aabb_pad.hi;

        // 3. Build zero-duplication Oblique Separating-Plane BIH with branch-and-bound LP slabs.
        let mut raw_nodes: Vec<RawBvhNode> = Vec::new();
        let mut bvh_order: Vec<usize> = (0..nr).collect();
        let mut max_bvh_depth = 0u32;

        if nr > 0 {
            raw_nodes.reserve((nr / GPU_LEAF_CAP).max(1) * 2);
            build_oblique_bih_rec(
                &mut raw_nodes,
                &mut bvh_order,
                0,
                &centered_hs,
                u_centers,
                u_reg_lo_pad,
                u_reg_hi_pad,
                tol,
                1,
                &mut max_bvh_depth,
            );
        }

        // 4. Reorder nodes so internal nodes are [0..n_internal) and leaves are [n_internal..n_nodes).
        if max_bvh_depth > MAX_GPU_BVH_DEPTH {
            return Err(format!(
                "BVH depth {max_bvh_depth} exceeds GPU traversal stack limit {MAX_GPU_BVH_DEPTH}"
            ));
        }
        let n_nodes = raw_nodes.len();
        if n_nodes >= BVH_LEAF_BIT as usize {
            return Err(format!(
                "n_bvh_nodes={n_nodes} exceeds GPU BVH indexing limit"
            ));
        }
        let mut old_to_new = vec![0u32; n_nodes];
        let mut internal_old_ids = Vec::new();
        let mut leaf_old_ids = Vec::new();
        for (idx, node) in raw_nodes.iter().enumerate() {
            if node.left != REGION_NONE {
                internal_old_ids.push(idx);
            } else {
                leaf_old_ids.push(idx);
            }
        }
        let n_internal = internal_old_ids.len();
        for (new_id, &old_id) in internal_old_ids.iter().enumerate() {
            old_to_new[old_id] = new_id as u32;
        }
        for (k, &old_id) in leaf_old_ids.iter().enumerate() {
            old_to_new[old_id] = (n_internal + k) as u32;
        }
        debug_assert!(n_nodes == 0 || old_to_new[0] == 0);

        let mut bvh_meta = Vec::with_capacity(n_nodes * 2);
        let slab_stride = p + 4;
        let need_f32_search = matches!(precision, CudaPrecision::F32 | CudaPrecision::MixedF32F64);
        let need_f64_bvh = matches!(precision, CudaPrecision::F64);
        let need_f64_hs = matches!(precision, CudaPrecision::F64 | CudaPrecision::MixedF32F64);
        let has_primal_laws = solution.has_primal_laws();

        let mut bvh_slabs_f64 = if need_f64_bvh {
            Vec::with_capacity(n_internal * slab_stride)
        } else {
            Vec::new()
        };
        let mut bvh_slabs_f32 = if need_f32_search {
            Vec::with_capacity(n_internal * slab_stride)
        } else {
            Vec::new()
        };
        let p_f = p as f64;
        let err32 = (p_f + 6.0) * p_f.sqrt() * u_max * (f32::EPSILON as f64);
        let slab_pad_f32 = (2.0 * err32).max(5.0e-5);
        let slab_pad_f64 = (4.0 * (p_f + 6.0) * p_f.sqrt() * u_max * f64::EPSILON).max(1.0e-12);

        for &old_id in &internal_old_ids {
            let node = &raw_nodes[old_id];
            let new_l = old_to_new[node.left as usize];
            let new_r = if node.right != REGION_NONE {
                old_to_new[node.right as usize]
            } else {
                BVH_CHILD_NONE
            };
            bvh_meta.push(new_l);
            bvh_meta.push(new_r);

            let s = &node.slab_f64;
            if need_f64_bvh {
                bvh_slabs_f64.extend_from_slice(&s[..p]);
                bvh_slabs_f64.push(s[p] - slab_pad_f64);
                bvh_slabs_f64.push(s[p + 1] + slab_pad_f64);
                bvh_slabs_f64.push(s[p + 2] - slab_pad_f64);
                bvh_slabs_f64.push(s[p + 3] + slab_pad_f64);
            }
            if need_f32_search {
                for j in 0..p {
                    bvh_slabs_f32.push(s[j] as f32);
                }
                bvh_slabs_f32.push(f64_to_f32_down(s[p] - slab_pad_f32));
                bvh_slabs_f32.push(f64_to_f32_up(s[p + 1] + slab_pad_f32));
                bvh_slabs_f32.push(f64_to_f32_down(s[p + 2] - slab_pad_f32));
                bvh_slabs_f32.push(f64_to_f32_up(s[p + 3] + slab_pad_f32));
            }
        }
        for &old_id in &leaf_old_ids {
            let node = &raw_nodes[old_id];
            let count = node.leaf_end - node.leaf_start;
            bvh_meta.push(node.leaf_start);
            bvh_meta.push(count | BVH_LEAF_BIT);
        }

        // 5. Certify strict-interior region isolation via shared Farkas LP certifier.
        let eps_buf = 1.0e-6_f64.max(tol * 1.0e-2);
        let iso_report = certify_region_isolation_farkas(
            &centered_hs,
            &aabb_pad,
            tol,
            matches!(precision, CudaPrecision::F32),
            Some(eps_buf),
        );
        let strict_cutoff_f64 = iso_report.strict_cutoff;
        let iso_bits = iso_report.pack_bits();
        let n_isolated_regions = iso_report.n_isolated;

        // 6. Pack BVH-leaf-ordered region AABBs, halfspaces, and shifted primal affine laws.
        let mut reg_orig_id = Vec::with_capacity(nr);
        let mut reg_hs_start = Vec::with_capacity(nr);
        let mut reg_hs_len_iso = Vec::with_capacity(nr);

        let mut reg_bounds_f32 = if need_f32_search {
            Vec::with_capacity(nr * p * 2)
        } else {
            Vec::new()
        };
        let mut reg_bounds_f64 = if need_f64_bvh {
            Vec::with_capacity(nr * p * 2)
        } else {
            Vec::new()
        };

        let total_kept_hs = centered_hs.hs_offsets[nr] as usize;
        let mut halfspaces_f32 = if need_f32_search {
            Vec::with_capacity(total_kept_hs * hs_stride)
        } else {
            Vec::new()
        };
        let mut halfspaces_f64 = if need_f64_hs {
            Vec::with_capacity(total_kept_hs * hs_stride)
        } else {
            Vec::new()
        };

        let law_stride = p + 1;
        let mut laws_f32 = if has_primal_laws && matches!(precision, CudaPrecision::F32) {
            Vec::with_capacity(nr * n * law_stride)
        } else {
            Vec::new()
        };
        let mut laws_f64 = if has_primal_laws && need_f64_hs {
            Vec::with_capacity(nr * n * law_stride)
        } else {
            Vec::new()
        };

        let mut packed_hs_count = 0usize;
        for &orig_r in &bvh_order {
            reg_orig_id.push(orig_r as u32);
            let rbase = orig_r * p;

            for j in 0..p {
                let u_lo = u_reg_lo_pad[rbase + j];
                let u_hi = u_reg_hi_pad[rbase + j];
                let eps64 = 16.0 * f64::EPSILON * (1.0 + u_lo.abs().max(u_hi.abs()));
                let u_lo_64 = u_lo - eps64;
                let u_hi_64 = u_hi + eps64;
                if need_f64_bvh {
                    reg_bounds_f64.push(u_lo_64);
                    reg_bounds_f64.push(u_hi_64);
                }
                if need_f32_search {
                    let pad_lo = (4.0 * (f32::EPSILON as f64) * (1.0 + u_lo_64.abs())).max(1.0e-6);
                    let pad_hi = (4.0 * (f32::EPSILON as f64) * (1.0 + u_hi_64.abs())).max(1.0e-6);
                    reg_bounds_f32.push(f64_to_f32_down(u_lo_64 - pad_lo));
                    reg_bounds_f32.push(f64_to_f32_up(u_hi_64 + pad_hi));
                }
            }

            let hs_s = centered_hs.hs_offsets[orig_r] as usize;
            let hs_e = centered_hs.hs_offsets[orig_r + 1] as usize;
            let r_hs_len = hs_e - hs_s;
            if r_hs_len >= REG_ISOLATED_BIT as usize {
                return Err(format!(
                    "region {orig_r} halfspace count ({r_hs_len}) exceeds GPU bit-packed limit"
                ));
            }
            let next_packed = packed_hs_count
                .checked_add(r_hs_len)
                .ok_or_else(|| "packed halfspace count overflow".to_string())?;
            if next_packed > u32::MAX as usize {
                return Err(format!(
                    "total packed halfspaces ({next_packed}) exceeds u32 GPU offset limit"
                ));
            }
            let cur_len = r_hs_len as u32;
            reg_hs_start.push(packed_hs_count as u32);
            let is_iso = ((iso_bits[orig_r >> 3] >> (orig_r & 7)) & 1) != 0;
            let iso_bit = if is_iso { REG_ISOLATED_BIT } else { 0u32 };
            reg_hs_len_iso.push(cur_len | iso_bit);

            for h in hs_s..hs_e {
                let row = &centered_hs.a_hat[h * p..(h + 1) * p];
                let bh = centered_hs.b_hat[h];
                let inv = centered_hs.inv_row_norm_box[h];
                if inv > 0.0 && bh.is_finite() {
                    if need_f64_hs {
                        halfspaces_f64.extend_from_slice(row);
                        halfspaces_f64.push(bh);
                    }
                    if need_f32_search {
                        halfspaces_f32.extend(row.iter().map(|&v| v as f32));
                        halfspaces_f32.push(bh as f32);
                    }
                } else {
                    let b_deg = if bh.is_finite() && bh >= 0.0 {
                        bh.min(1.0)
                    } else {
                        -1.0e30
                    };
                    if need_f64_hs {
                        halfspaces_f64.resize(halfspaces_f64.len() + p, 0.0);
                        halfspaces_f64.push(b_deg);
                    }
                    if need_f32_search {
                        halfspaces_f32.resize(halfspaces_f32.len() + p, 0.0);
                        halfspaces_f32.push(b_deg as f32);
                    }
                }
            }
            packed_hs_count = next_packed;

            if has_primal_laws {
                let (fz, gz) = solution.region_law(orig_r).expect("has_primal_laws");
                for i in 0..n {
                    let frow = &fz[i * p..(i + 1) * p];
                    let g_norm = eft_affine_eval(gz[i], frow, &center_eff);
                    if matches!(precision, CudaPrecision::F32) {
                        laws_f32.push(g_norm as f32);
                        for j in 0..p {
                            laws_f32.push((frow[j] * scale_eff[j]) as f32);
                        }
                    }
                    if need_f64_hs {
                        laws_f64.push(g_norm);
                        for j in 0..p {
                            laws_f64.push(frow[j] * scale_eff[j]);
                        }
                    }
                }
            }
        }

        // Compute exact bottom-up per-node LP-tightened AABBs in reordered node indices
        // (`raw_nodes` is preorder so reverse pass visits all children before parents).
        let mut bvh_bounds_f32 = if need_f32_search {
            vec![0.0f32; n_nodes * p * 2]
        } else {
            Vec::new()
        };
        let mut bvh_bounds_f64 = if need_f64_bvh {
            vec![0.0f64; n_nodes * p * 2]
        } else {
            Vec::new()
        };

        for old_id in (0..n_nodes).rev() {
            let node = &raw_nodes[old_id];
            let new_id = old_to_new[old_id] as usize;
            let nbase = new_id * p * 2;
            if node.left == REGION_NONE {
                let s = node.leaf_start as usize;
                let e = node.leaf_end as usize;
                if need_f32_search {
                    for j in 0..p {
                        let mut lo = f32::INFINITY;
                        let mut hi = f32::NEG_INFINITY;
                        for r in s..e {
                            let idx = (r * p + j) * 2;
                            lo = lo.min(reg_bounds_f32[idx]);
                            hi = hi.max(reg_bounds_f32[idx + 1]);
                        }
                        bvh_bounds_f32[nbase + j * 2] = lo;
                        bvh_bounds_f32[nbase + j * 2 + 1] = hi;
                    }
                }
                if need_f64_bvh {
                    for j in 0..p {
                        let mut lo = f64::INFINITY;
                        let mut hi = f64::NEG_INFINITY;
                        for r in s..e {
                            let idx = (r * p + j) * 2;
                            lo = lo.min(reg_bounds_f64[idx]);
                            hi = hi.max(reg_bounds_f64[idx + 1]);
                        }
                        bvh_bounds_f64[nbase + j * 2] = lo;
                        bvh_bounds_f64[nbase + j * 2 + 1] = hi;
                    }
                }
            } else {
                let l_new = old_to_new[node.left as usize] as usize;
                let r_new = if node.right != REGION_NONE {
                    old_to_new[node.right as usize] as usize
                } else {
                    l_new
                };
                let lbase = l_new * p * 2;
                let rbase = r_new * p * 2;
                if need_f32_search {
                    for j in 0..p {
                        bvh_bounds_f32[nbase + j * 2] =
                            bvh_bounds_f32[lbase + j * 2].min(bvh_bounds_f32[rbase + j * 2]);
                        bvh_bounds_f32[nbase + j * 2 + 1] = bvh_bounds_f32[lbase + j * 2 + 1]
                            .max(bvh_bounds_f32[rbase + j * 2 + 1]);
                    }
                }
                if need_f64_bvh {
                    for j in 0..p {
                        bvh_bounds_f64[nbase + j * 2] =
                            bvh_bounds_f64[lbase + j * 2].min(bvh_bounds_f64[rbase + j * 2]);
                        bvh_bounds_f64[nbase + j * 2 + 1] = bvh_bounds_f64[lbase + j * 2 + 1]
                            .max(bvh_bounds_f64[rbase + j * 2 + 1]);
                    }
                }
            }
        }

        let tol_f32 = tol as f32;
        let screen_tol_f32 =
            f64_to_f32_up(tol + (2.0 * err32 + 2.0 * (f32::EPSILON as f64) * tol).max(1.0e-4));
        let strict_cutoff_f32 = -tol_f32 - (1.0e-4_f32).max(tol_f32 * 1.0e-2_f32);

        let theta_center_f32: Vec<f32> = center_eff.iter().map(|&v| v as f32).collect();
        let theta_inv_scale_f32: Vec<f32> = inv_scale.iter().map(|&v| v as f32).collect();

        Ok(Self {
            n: n as u32,
            p: p as u32,
            n_regions: nr as u32,
            n_bvh_nodes: n_nodes as u32,
            n_internal_nodes: n_internal as u32,
            n_halfspaces: packed_hs_count as u32,
            precision,
            has_primal_laws,
            max_bvh_depth,
            n_isolated_regions,
            tol_f64: tol,
            strict_cutoff_f64,
            tol_f32,
            screen_tol_f32,
            strict_cutoff_f32,
            theta_center_f64: center,
            theta_inv_scale_f64: inv_scale,
            theta_center_f32,
            theta_inv_scale_f32,
            bvh_meta,
            reg_hs_start,
            reg_hs_len_iso,
            reg_orig_id,
            bvh_bounds_f32,
            bvh_slabs_f32,
            reg_bounds_f32,
            halfspaces_f32,
            laws_f32,
            bvh_bounds_f64,
            bvh_slabs_f64,
            reg_bounds_f64,
            halfspaces_f64,
            laws_f64,
        })
    }
}

#[inline]
fn aabb_proj_range(lo: &[f64], hi: &[f64], w: &[f64]) -> (f64, f64) {
    let mut pmin = 0.0f64;
    let mut pmax = 0.0f64;
    for j in 0..w.len() {
        let wj = w[j];
        if wj >= 0.0 {
            pmin = fmadd(wj, lo[j], pmin);
            pmax = fmadd(wj, hi[j], pmax);
        } else {
            pmin = fmadd(wj, hi[j], pmin);
            pmax = fmadd(wj, lo[j], pmax);
        }
    }
    (pmin, pmax)
}

#[inline]
fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    let mut s = 0.0f64;
    for j in 0..a.len() {
        s = fmadd(a[j], b[j], s);
    }
    s
}

/// Choose the best unit separating normal `w` for `order` (axes + PCA + sampled facet normals).
fn choose_split_normal(
    order: &[usize],
    hs: &CenteredHalfspaces,
    u_centers: &[f64],
    u_lo: &[f64],
    u_hi: &[f64],
) -> (Vec<f64>, bool) {
    let p = hs.p;
    let m = order.len();
    let sample_cap = 256usize;
    let step = (m / sample_cap).max(1);

    let mut cands: Vec<(Vec<f64>, bool)> = Vec::with_capacity(p + 10);

    // 1. All coordinate axes (or top 12 if p > 12)
    let n_axes = p.min(12);
    if p <= 12 {
        for j in 0..p {
            let mut w = vec![0.0f64; p];
            w[j] = 1.0;
            cands.push((w, true));
        }
    } else {
        let mut spans: Vec<(f64, usize)> = (0..p)
            .map(|j| {
                let mut mn = f64::INFINITY;
                let mut mx = f64::NEG_INFINITY;
                let mut idx = 0;
                while idx < m {
                    let v = u_centers[order[idx] * p + j];
                    mn = mn.min(v);
                    mx = mx.max(v);
                    idx += step;
                }
                (mx - mn, j)
            })
            .collect();
        spans.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        for &(_, j) in spans.iter().take(n_axes) {
            let mut w = vec![0.0f64; p];
            w[j] = 1.0;
            cands.push((w, true));
        }
    }

    // 2. PCA dominant spread direction via 6 power iterations on sampled centers.
    let mut mean = vec![0.0f64; p];
    let mut n_samp = 0usize;
    let mut idx = 0usize;
    while idx < m {
        let r = order[idx];
        for j in 0..p {
            mean[j] += u_centers[r * p + j];
        }
        n_samp += 1;
        idx += step;
    }
    if n_samp > 1 {
        let inv_s = 1.0 / (n_samp as f64);
        for v in &mut mean {
            *v *= inv_s;
        }
        let mut pca = vec![0.0f64; p];
        // Seed with axis of maximum variance
        let mut best_var = -1.0f64;
        let mut best_ax = 0usize;
        for j in 0..p {
            let mut var = 0.0f64;
            let mut k = 0usize;
            while k < m {
                let d = u_centers[order[k] * p + j] - mean[j];
                var = fmadd(d, d, var);
                k += step;
            }
            if var > best_var {
                best_var = var;
                best_ax = j;
            }
        }
        pca[best_ax] = 1.0;
        let mut next = vec![0.0f64; p];
        for _ in 0..6 {
            next.fill(0.0);
            let mut k = 0usize;
            while k < m {
                let c = &u_centers[order[k] * p..(order[k] + 1) * p];
                let mut proj = 0.0f64;
                for j in 0..p {
                    proj = fmadd(c[j] - mean[j], pca[j], proj);
                }
                for j in 0..p {
                    next[j] = fmadd(proj, c[j] - mean[j], next[j]);
                }
                k += step;
            }
            let nrm = dot_f64(&next, &next).sqrt();
            if nrm > 1.0e-18 && nrm.is_finite() {
                for j in 0..p {
                    pca[j] = next[j] / nrm;
                }
            } else {
                break;
            }
        }
        let nrm = dot_f64(&pca, &pca).sqrt();
        if nrm > 0.5 && nrm.is_finite() {
            cands.push((pca, false));
        }
    }

    // 3. Sample up to 8 deduplicated actual facet normals from regions in `order`.
    let mut added_facets = 0usize;
    let facet_reg_step = (m / 8).max(1);
    let mut r_pos = 0usize;
    while r_pos < m && added_facets < 8 {
        let r = order[r_pos];
        let hs_s = hs.hs_offsets[r] as usize;
        let hs_e = hs.hs_offsets[r + 1] as usize;
        for h in hs_s..hs_e {
            if added_facets >= 8 {
                break;
            }
            let a = &hs.a_hat[h * p..(h + 1) * p];
            let nrm = dot_f64(a, a).sqrt();
            if !(nrm > 0.5 && nrm.is_finite()) {
                continue;
            }
            let mut dup = false;
            for (cw, _) in &cands {
                if dot_f64(a, cw).abs() > 0.995 {
                    dup = true;
                    break;
                }
            }
            if !dup {
                let mut w = vec![0.0f64; p];
                for j in 0..p {
                    w[j] = a[j] / nrm;
                }
                cands.push((w, false));
                added_facets += 1;
            }
        }
        r_pos += facet_reg_step;
    }

    // Score each candidate direction on the sample using AABB slab overlap & straddle count.
    let mut best_idx = 0usize;
    let mut best_score = f64::INFINITY;
    let mut proj_buf: Vec<(f64, usize)> = Vec::with_capacity(n_samp + 1);

    for (ci, (w, _is_axis)) in cands.iter().enumerate() {
        proj_buf.clear();
        let mut k = 0usize;
        while k < m {
            let r = order[k];
            let pc = dot_f64(w, &u_centers[r * p..(r + 1) * p]);
            proj_buf.push((pc, r));
            k += step;
        }
        if proj_buf.len() < 2 {
            continue;
        }
        let mid = proj_buf.len() / 2;
        proj_buf.select_nth_unstable_by(mid, |a, b| {
            a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal)
        });
        let split_v = proj_buf[mid].0;

        let mut l_min = f64::INFINITY;
        let mut l_max = f64::NEG_INFINITY;
        let mut r_min = f64::INFINITY;
        let mut r_max = f64::NEG_INFINITY;
        let mut straddle = 0usize;

        for (pos, &(_, r)) in proj_buf.iter().enumerate() {
            let (plo, phi) =
                aabb_proj_range(&u_lo[r * p..(r + 1) * p], &u_hi[r * p..(r + 1) * p], w);
            if pos < mid {
                l_min = l_min.min(plo);
                l_max = l_max.max(phi);
                if phi > split_v {
                    straddle += 1;
                }
            } else {
                r_min = r_min.min(plo);
                r_max = r_max.max(phi);
                if plo < split_v {
                    straddle += 1;
                }
            }
        }
        let total_span = (l_max.max(r_max) - l_min.min(r_min)).max(1.0e-12);
        let overlap = (l_max - r_min).max(0.0) / total_span;
        let straddle_frac = (straddle as f64) / (proj_buf.len() as f64);
        let score = overlap + 0.35 * straddle_frac;
        if score < best_score {
            best_score = score;
            best_idx = ci;
        }
    }

    cands.swap_remove(best_idx)
}

/// Branch-and-bound certified LP upper bound for `max_{r in subset} max_{u in R_r(tol)} w^T u`.
#[allow(clippy::too_many_arguments)]
fn compute_slab_upper_bound(
    subset: &[usize],
    w: &[f64],
    is_axis: bool,
    hs: &CenteredHalfspaces,
    u_lo: &[f64],
    u_hi: &[f64],
    tol_lp: f64,
    max_lp_calls: usize,
) -> f64 {
    let p = hs.p;
    if subset.is_empty() {
        return f64::NEG_INFINITY;
    }
    if is_axis || p > STACK_LP_MAX_D {
        let mut mx = f64::NEG_INFINITY;
        for &r in subset {
            let (_, phi) = aabb_proj_range(&u_lo[r * p..(r + 1) * p], &u_hi[r * p..(r + 1) * p], w);
            if phi > mx {
                mx = phi;
            }
        }
        return mx;
    }

    // Collect (aabb_upper, r) sorted descending for branch-and-bound early termination.
    let mut items: Vec<(f64, usize)> = subset
        .iter()
        .map(|&r| {
            let (_, phi) = aabb_proj_range(&u_lo[r * p..(r + 1) * p], &u_hi[r * p..(r + 1) * p], w);
            (phi, r)
        })
        .collect();
    items.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

    let mut sc = SupportLpScratch::new(p);
    let mut cur_max = f64::NEG_INFINITY;

    for (idx, &(aabb_hi, r)) in items.iter().enumerate() {
        if aabb_hi <= cur_max {
            // Sound branch-and-bound termination: all remaining items have aabb_hi <= cur_max.
            return cur_max;
        }
        if idx >= max_lp_calls {
            // Sound cap fallback: remaining items are unconditionally bounded by aabb_hi.
            return cur_max.max(aabb_hi);
        }
        let (a_r, b_r) = hs.region_norm_halfspaces(r);
        let ub = lp_certified_max_support(
            &mut sc,
            p,
            a_r,
            b_r,
            &u_lo[r * p..(r + 1) * p],
            &u_hi[r * p..(r + 1) * p],
            w,
            tol_lp,
            None,
            false,
            None,
        );
        if ub > cur_max {
            cur_max = ub;
        }
    }
    cur_max
}

#[allow(clippy::too_many_arguments)]
fn build_oblique_bih_rec(
    nodes: &mut Vec<RawBvhNode>,
    order: &mut [usize],
    offset: usize,
    hs: &CenteredHalfspaces,
    u_centers: &[f64],
    u_lo: &[f64],
    u_hi: &[f64],
    tol: f64,
    depth: u32,
    max_depth: &mut u32,
) -> u32 {
    if depth > *max_depth {
        *max_depth = depth;
    }
    let node_idx = nodes.len();
    if order.len() <= GPU_LEAF_CAP {
        nodes.push(RawBvhNode {
            left: REGION_NONE,
            right: REGION_NONE,
            leaf_start: offset as u32,
            leaf_end: (offset + order.len()) as u32,
            slab_f64: Vec::new(),
        });
        return node_idx as u32;
    }

    let p = hs.p;
    let (w, is_axis) = choose_split_normal(order, hs, u_centers, u_lo, u_hi);

    let mid = order.len() / 2;
    order.select_nth_unstable_by(mid, |&a, &b| {
        let pa = dot_f64(&w, &u_centers[a * p..(a + 1) * p]);
        let pb = dot_f64(&w, &u_centers[b * p..(b + 1) * p]);
        pa.partial_cmp(&pb)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.cmp(&b))
    });

    let order_len = order.len();
    let (left_slice, right_slice) = order.split_at_mut(mid);
    let tol_lp = tol * (1.0 + 4.0 * f64::EPSILON);
    let neg_w: Vec<f64> = w.iter().map(|&v| -v).collect();
    let inner_lp_cap = if order_len <= 2048 { 256 } else { 128 };
    let outer_lp_cap = 32usize;

    let l_max = compute_slab_upper_bound(
        left_slice,
        &w,
        is_axis,
        hs,
        u_lo,
        u_hi,
        tol_lp,
        inner_lp_cap,
    );
    let l_min = -compute_slab_upper_bound(
        left_slice,
        &neg_w,
        is_axis,
        hs,
        u_lo,
        u_hi,
        tol_lp,
        outer_lp_cap,
    );
    let r_min = -compute_slab_upper_bound(
        right_slice,
        &neg_w,
        is_axis,
        hs,
        u_lo,
        u_hi,
        tol_lp,
        inner_lp_cap,
    );
    let r_max = compute_slab_upper_bound(
        right_slice,
        &w,
        is_axis,
        hs,
        u_lo,
        u_hi,
        tol_lp,
        outer_lp_cap,
    );

    let mut slab_f64 = Vec::with_capacity(p + 4);
    slab_f64.extend_from_slice(&w);
    slab_f64.push(l_min);
    slab_f64.push(l_max);
    slab_f64.push(r_min);
    slab_f64.push(r_max);

    nodes.push(RawBvhNode {
        left: REGION_NONE,
        right: REGION_NONE,
        leaf_start: 0,
        leaf_end: 0,
        slab_f64,
    });

    let left_id = build_oblique_bih_rec(
        nodes,
        left_slice,
        offset,
        hs,
        u_centers,
        u_lo,
        u_hi,
        tol,
        depth + 1,
        max_depth,
    );
    let right_id = build_oblique_bih_rec(
        nodes,
        right_slice,
        offset + mid,
        hs,
        u_centers,
        u_lo,
        u_hi,
        tol,
        depth + 1,
        max_depth,
    );
    nodes[node_idx].left = left_id;
    nodes[node_idx].right = right_id;
    node_idx as u32
}

#[cfg(test)]
mod tests {
    use super::*;
    use empqp_core::types::{ProblemClass, SolveDiagnostics, SolveStatus};

    #[test]
    fn weak_duality_acute_vertex_counterexample_is_sound() {
        // Construct acute 2D wedges with half-angle eps = 1e-12 (dual multipliers y_s ~ 5e11),
        // at both axis-aligned and rotated orientations, plus non-dyadic apex coordinates.
        let lo = [-1.0f64, -1.0f64];
        let hi = [1.0f64, 1.0f64];
        let mut sc = SupportLpScratch::new(2);

        let cases = [
            (1.0e-12f64, 0.0f64, 0.0f64, 0.0f64),
            (1.0e-12f64, 0.1f64, 0.0f64, 0.0f64),
            (1.0e-12f64, 0.3f64, -0.2f64, 0.37f64),
            (1.0e-10f64, -0.7f64, 0.4f64, 1.13f64),
        ];

        for &(eps, ax, ay, rot) in &cases {
            let (sr, cr) = rot.sin_cos();
            // Local frame: ex = (cr, sr), ey = (-sr, cr); apex at (ax, ay), wedge opens along -ey.
            let raw_normals = [
                (cr + eps * (-sr), sr + eps * cr),
                (-cr + eps * (-sr), -sr + eps * cr),
                (sr, -cr),
            ];
            let mut a_hat = Vec::with_capacity(6);
            let mut b_hat = Vec::with_capacity(3);
            for (idx, &(nx, ny)) in raw_normals.iter().enumerate() {
                let norm = nx.hypot(ny);
                let a0 = nx / norm;
                let a1 = ny / norm;
                let rhs = if idx < 2 {
                    a0 * ax + a1 * ay
                } else {
                    a0 * ax + a1 * ay + 0.5
                };
                a_hat.extend_from_slice(&[a0, a1]);
                b_hat.push(rhs);
            }

            let test_dirs = [
                [1.0, 0.0],
                [-1.0, 0.0],
                [0.0, 1.0],
                [0.0, -1.0],
                [-sr, cr],
                [sr, -cr],
                [cr, sr],
                [-cr, -sr],
            ];
            for dir in test_dirs {
                let apex_val = dir[0] * ax + dir[1] * ay;
                let ub = lp_certified_max_support(
                    &mut sc, 2, &a_hat, &b_hat, &lo, &hi, &dir, 1.0e-12, None, false, None,
                );
                assert!(
                    ub >= apex_val,
                    "unsound weak-duality bound for eps={eps:e} apex=({ax},{ay}) rot={rot} dir={dir:?}: ub={ub:e} < apex_val={apex_val:e}"
                );
            }
        }

        // End-to-end PackedCudaTable check on the eps = 1e-12 acute wedge with apex (0.1, 0.0).
        let eps = 1.0e-12f64;
        let ax = 0.1f64;
        let ay = 0.0f64;
        let a_reg = vec![1.0, eps, -1.0, eps, 0.0, -1.0];
        let b_reg = vec![ax + eps * ay, -ax + eps * ay, -ay + 0.5];
        let sol = ExplicitSolution {
            status: SolveStatus::Solved,
            problem_class: ProblemClass::StrictConvexQp,
            n: 1,
            m: 3,
            p: 2,
            min_norm_radius: 1.0e-7,
            theta_center: vec![0.0, 0.0],
            theta_scale: vec![1.0, 1.0],
            n_regions: 1,
            region_halfspace_offsets: vec![0, 3],
            a_reg,
            b_reg,
            cheb_centers: vec![ax, -0.25],
            cheb_radii_norm: vec![1.0e-12],
            region_flags: vec![0],
            active_offsets: vec![0, 0],
            active_indices: Vec::new(),
            f_z: vec![1.0, 2.0],
            g_z: vec![0.5],
            aux: None,
            diagnostics: SolveDiagnostics::default(),
        };
        for prec in [
            CudaPrecision::F64,
            CudaPrecision::MixedF32F64,
            CudaPrecision::F32,
        ] {
            let packed = PackedCudaTable::from_solution(&sol, prec, prec.default_tol())
                .expect("pack acute wedge");
            if !packed.reg_bounds_f64.is_empty() {
                assert!(packed.reg_bounds_f64[0] <= ax && ax <= packed.reg_bounds_f64[1]);
                assert!(packed.reg_bounds_f64[2] <= ay && ay <= packed.reg_bounds_f64[3]);
            }
            if !packed.reg_bounds_f32.is_empty() {
                assert!(
                    (packed.reg_bounds_f32[0] as f64) <= ax
                        && ax <= (packed.reg_bounds_f32[1] as f64)
                );
                assert!(
                    (packed.reg_bounds_f32[2] as f64) <= ay
                        && ay <= (packed.reg_bounds_f32[3] as f64)
                );
            }
        }
    }

    #[test]
    fn f64_to_f32_outward_rounding_handles_overflow_bounds() {
        assert_eq!(f64_to_f32_down(-1.0e40), f32::NEG_INFINITY);
        assert_eq!(f64_to_f32_down(1.0e40), f32::MAX);
        assert_eq!(f64_to_f32_up(1.0e40), f32::INFINITY);
        assert_eq!(f64_to_f32_up(-1.0e40), -f32::MAX);
        for v in [-1.0e38, -1.0, 0.0, 1.0, 1.0e38] {
            assert!((f64_to_f32_down(v) as f64) <= v);
            assert!((f64_to_f32_up(v) as f64) >= v);
        }
    }

    #[test]
    fn f32_shifted_center_domain_not_clamped_to_unit_box() {
        // Regression: theta_center = [1e8 + 3.7] (c32 = 1e8, dc_u = +3.7) and
        // cx = 100000.123456789 (c32 = 100000.125, dc_u = -0.001543211) must NOT clamp
        // RegionAabbBounds to [-1, 1] around `center_eff = c32`.
        for &(cx, scale, probe_x) in &[
            (1.0e8 + 3.7, 1.0, 1.0e8 + 3.7),
            (1.0e8 + 3.7, 5.0, 100_000_008.0),
            (100_000.123_456_789, 1.0, 100_000.123_456_789 - 0.9995),
            (100_000.123_456_789, 0.005, 100_000.123_456_789 - 0.0045),
        ] {
            let lo = cx - scale;
            let hi = cx + scale;
            let sol = ExplicitSolution {
                status: SolveStatus::Solved,
                problem_class: ProblemClass::StrictConvexQp,
                n: 1,
                m: 2,
                p: 1,
                min_norm_radius: 1.0e-7,
                theta_center: vec![cx],
                theta_scale: vec![scale],
                n_regions: 1,
                region_halfspace_offsets: vec![0, 2],
                a_reg: vec![-1.0, 1.0],
                b_reg: vec![-lo, hi],
                cheb_centers: vec![cx],
                cheb_radii_norm: vec![1.0],
                region_flags: vec![0],
                active_offsets: vec![0, 0],
                active_indices: Vec::new(),
                f_z: vec![1.0],
                g_z: vec![-cx],
                aux: None,
                diagnostics: SolveDiagnostics::default(),
            };
            let packed = PackedCudaTable::from_solution(
                &sol,
                CudaPrecision::F32,
                CudaPrecision::F32.default_tol(),
            )
            .expect("pack shifted f32");
            let c32 = (cx as f32) as f64;
            let u_probe = (probe_x - c32) / scale;
            let r_lo = packed.reg_bounds_f32[0] as f64;
            let r_hi = packed.reg_bounds_f32[1] as f64;
            assert!(
                r_lo <= u_probe && u_probe <= r_hi,
                "F32 domain clamp regression for cx={cx}, scale={scale}: u_probe={u_probe} outside [{r_lo}, {r_hi}]"
            );
        }
    }
}
