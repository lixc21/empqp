//! Scale-invariant normalized preprocessing, Binned-SAH static flat-array DFS-preorder BVH,
//! and unified controller table preparation (`bvh`).
//!
//! # Architectural Boundary
//! Consumes the shared preprocessing module directly for geometry, rounding, LP-AABB, and
//! Farkas isolation math — zero duplicated solvers or predicates:
//! - [`empqp_core::eft`] (`f64_to_f32_down`, `f64_to_f32_up`, `eft_dot`, `two_sum`)
//! - [`empqp_online::index::preprocess`] (`exact_pow2_scale`, `CenteredHalfspaces::build_with_frame`,
//!   `fbbt_tighten_norm`, `lp_certified_max_support`, `certify_region_isolation_farkas`)
//! - [`crate::ohdd::PreparedOhdd`] (`empqp_online::index::tondel_ohdd::TondelOhdd`)
//!
//! Emits either a Binned-SAH DFS-preorder flat BVH ([`CodegenIndexMode::Bvh`]) or a zero-backtracking
//! Tøndel-OHDD ([`CodegenIndexMode::TondelOhdd`]) sharing exact power-of-two coordinate scaling
//! (`0 ULP` mantissa rounding) and 106-bit EFT local AABB-midpoint affine law centering.

use std::collections::{HashMap, HashSet};

use empqp_core::cpu::fmadd;
use empqp_core::eft::{eft_dot, f64_to_f32_down, f64_to_f32_up, two_sum};
use empqp_core::types::ExplicitSolution;
use empqp_online::index::preprocess::{
    certify_region_isolation_farkas, exact_pow2_scale, fbbt_tighten_norm, lp_certified_max_support,
    CenteredHalfspaces, RegionAabbBounds, SupportLpScratch,
};

use crate::fast_bst::PreparedFastBst;
use crate::ohdd::PreparedOhdd;
use crate::wcet::{BvhWcetLayout, WcetReport, BVH_STACK_CAP};
use crate::{CodegenBoundaryPolicy, CodegenError, CodegenIndexMode, CodegenOptions, ScalarType};

/// Validated per-output actuator clip bounds (`None` entry => unbounded).
#[derive(Clone, Debug)]
pub(crate) struct OutputClipBounds {
    pub min: Vec<Option<f64>>,
    pub max: Vec<Option<f64>>,
}

/// Compact 8-byte DFS-preorder flat BVH node emitted directly into C99 `.rodata`.
///
/// - Internal node (`count == 0`): left child is `node_idx + 1`, right child is `index`.
/// - Leaf node (`count > 0`): leaf slots live at `index .. index + count`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct FlatBvhNode {
    pub index: u32,
    pub count: u32,
}

/// Prepared static BVH tables (regions packed sequentially in BVH leaf order `pos = 0..nr`).
#[derive(Clone, Debug)]
pub(crate) struct PreparedBvh {
    /// True when BVH nodes, `bvh_order`, and `reg_to_pos` fit in compact `uint16_t` (`<= 65535`).
    pub idx_u16: bool,
    /// DFS-preorder flat BVH nodes (`[n_bvh_nodes]`) and interleaved `[lo_0, hi_0, ...]` bounds (`[n_bvh_nodes * 2 * p]`).
    pub bvh_nodes: Vec<FlatBvhNode>,
    pub bvh_bounds: Vec<f64>,
    /// Leaf slot `pos` -> original `region_id` (`[n_regions]`).
    pub bvh_order: Vec<u32>,
    /// Original `region_id` -> leaf slot `pos` (`[n_regions]`), for O(1) `<prefix>_eval_region`.
    pub reg_to_pos: Vec<u32>,
    /// Interleaved `[lo_0, hi_0, ...]` padded AABBs stored sequentially in BVH leaf order (`[n_regions * 2 * p]`).
    pub leaf_bounds: Vec<f64>,
}

/// Static halfspace storage layout emitted into `.rodata` Flash.
#[derive(Clone, Debug)]
pub(crate) enum HalfspaceStorage {
    /// Bit-exact sign-canonical plane dictionary `[n_planes * (p + 1)]` (row-major `[a_0..a_{p-1}, b]`)
    /// referenced by per-halfspace signed plane indices `hs_refs` (sign bit = `0x8000` if `ref_u16`,
    /// else `0x8000_0000`). In `TondelOhdd` mode this single table also holds OHDD split planes first.
    Indexed {
        planes: Vec<f64>,
        hs_refs: Vec<u32>,
        ref_u16: bool,
    },
    /// Flat per-halfspace arrays (`a_hat[max(nh, 1) * p]`, `b_hat[max(nh, 1)]`) used when `nh == 0`
    /// or when deduplication does not reduce Flash footprint.
    Flat { a_hat: Vec<f64>, b_hat: Vec<f64> },
}

/// Active prepared point-location index tables inside [`PreparedController`].
#[derive(Clone, Debug)]
pub(crate) enum PreparedIndex {
    FastBst(PreparedFastBst),
    Bvh(PreparedBvh),
    TondelOhdd(PreparedOhdd),
}

/// Complete validated and target-quantized static controller tables ready for C99 emission.
///
/// - In [`CodegenIndexMode::FastBst`], `index` holds [`PreparedFastBst`] with pre-denormalized
///   physical-coordinate decision DAG and deduplicated unique laws.
/// - In [`CodegenIndexMode::Bvh`], all per-region tables (`hs_offsets`, halfspaces, `laws`,
///   `region_isolated_bits`) are stored in contiguous BVH leaf order (`pos in 0..n_regions`).
/// - In [`CodegenIndexMode::TondelOhdd`], all per-region tables are stored directly in original
///   region index order (`r in 0..n_regions`) without indirection tables.
#[derive(Clone, Debug)]
pub(crate) struct PreparedController {
    pub p: usize,
    pub n_full: usize,
    pub n_out: usize,
    pub scalar: ScalarType,
    pub storage_scalar: ScalarType,
    pub boundary_policy: CodegenBoundaryPolicy,
    pub tol: f64,
    pub tie_eps: f64,
    pub strict_cutoff: f64,

    /// Exact physical domain box `[dom_lo, dom_hi]` (`[p]`) used by [`CodegenBoundaryPolicy::ClampDomain`].
    pub dom_lo: Vec<f64>,
    pub dom_hi: Vec<f64>,
    /// Physical domain padded bounds `[p]` used to reject out-of-domain / non-finite `theta`.
    pub dom_lo_pad: Vec<f64>,
    pub dom_hi_pad: Vec<f64>,
    /// Exact emitted normalization parameters: `t_hat[j] = (theta[j] - theta_center[j]) * theta_inv_scale[j]`,
    /// where `theta_inv_scale[j]` is an exact power of two (`0 ULP` mantissa rounding).
    pub theta_center: Vec<f64>,
    pub theta_inv_scale: Vec<f64>,

    /// Optional validated output clip bounds (present iff at least one finite bound is configured).
    pub output_clip: Option<OutputClipBounds>,

    /// Backend-specific static search structure (`FastBst`, `Bvh`, or `TondelOhdd`).
    pub index: PreparedIndex,
    /// Packed 1-bit-per-slot provable isolation certificate (`[(n_regions + 7) / 8]`, at least 1 byte).
    pub region_isolated_bits: Vec<u8>,

    /// CSR halfspace offsets (`[n_regions + 1]`).
    pub hs_offsets: Vec<u32>,
    /// True when `hs_offsets` fits in `uint16_t` (`<= 65535`).
    pub hs_off_u16: bool,
    /// Deduplicated or flat normalized halfspace tables.
    pub halfspaces: HalfspaceStorage,
    /// Static mathematical proof that all plane/halfspace dot products and subtractions are finite
    /// for every in-domain `t_hat` (allows branchless traversal without redundant per-dot NaN guards).
    pub provably_finite_dots: bool,

    /// Interleaved affine laws `[n_regions * n_out * (p + 1)]`, where each row is `[f_0..f_{p-1}, g]`.
    pub laws: Vec<f64>,

    /// Exact Flash, Stack, depth, and sound WCET FLOP report.
    pub wcet: WcetReport,
}

impl PreparedController {
    #[cfg(test)]
    pub(crate) fn leaf_bounds(&self) -> &[f64] {
        match &self.index {
            PreparedIndex::Bvh(b) => &b.leaf_bounds,
            PreparedIndex::TondelOhdd(_) | PreparedIndex::FastBst(_) => &[],
        }
    }

    /// Validate `sol` and `opts`, run shared preprocessing (106-bit EFT centering, FBBT +
    /// certified weak-duality LP AABBs, Farkas isolation), build the selected index (`Bvh` or
    /// `TondelOhdd`), center affine laws, and compute exact static [`WcetReport`].
    pub(crate) fn build(
        sol: &ExplicitSolution,
        opts: &CodegenOptions,
    ) -> Result<Self, CodegenError> {
        let p = sol.p;
        let n_full = sol.n;
        let nr = sol.n_regions;
        let nh = sol.b_reg.len();
        let scalar = opts.scalar;
        let storage_scalar = opts.effective_storage_scalar();
        let boundary_policy = opts.effective_boundary_policy();
        let is_f32 = scalar == ScalarType::F32;
        let table_is_f32 = storage_scalar == ScalarType::F32;

        if p == 0 || n_full == 0 {
            return Err(CodegenError::InvalidDimensions(format!(
                "dimensions must be positive (got n={n_full}, p={p})"
            )));
        }
        if u32::try_from(p).is_err() || u32::try_from(n_full).is_err() {
            return Err(CodegenError::InvalidDimensions(format!(
                "dimensions (n={n_full}, p={p}) exceed u32 index range"
            )));
        }
        if nr == 0 {
            return Err(CodegenError::EmptySolution);
        }
        if nr > (u32::MAX as usize / 2) {
            return Err(CodegenError::InvalidDimensions(format!(
                "n_regions={nr} exceeds u32 index range"
            )));
        }
        if nh > (u32::MAX as usize) {
            return Err(CodegenError::InvalidDimensions(format!(
                "n_halfspaces={nh} exceeds u32 index range"
            )));
        }
        if !sol.has_primal_laws() {
            return Err(CodegenError::MissingPrimalLaws);
        }
        if sol.theta_center.len() != p || sol.theta_scale.len() != p {
            return Err(CodegenError::InvalidDimensions(format!(
                "theta_center ({}) / theta_scale ({}) length mismatch with p={p}",
                sol.theta_center.len(),
                sol.theta_scale.len()
            )));
        }
        if sol.region_halfspace_offsets.len() != nr + 1 {
            return Err(CodegenError::InvalidDimensions(format!(
                "region_halfspace_offsets length {} != n_regions + 1 ({})",
                sol.region_halfspace_offsets.len(),
                nr + 1
            )));
        }
        let expected_a = nh
            .checked_mul(p)
            .ok_or_else(|| CodegenError::InvalidDimensions("n_halfspaces * p overflow".into()))?;
        if sol.a_reg.len() != expected_a {
            return Err(CodegenError::InvalidDimensions(format!(
                "a_reg length {} != n_halfspaces * p ({expected_a})",
                sol.a_reg.len()
            )));
        }

        // Validate original CSR halfspace offset monotonicity.
        let mut orig_hs_offsets = Vec::with_capacity(nr + 1);
        if sol.region_halfspace_offsets[0] != 0 {
            return Err(CodegenError::InvalidDimensions(format!(
                "region_halfspace_offsets[0] must be 0 (got {})",
                sol.region_halfspace_offsets[0]
            )));
        }
        orig_hs_offsets.push(0u32);
        for r in 0..nr {
            let s = sol.region_halfspace_offsets[r];
            let e = sol.region_halfspace_offsets[r + 1];
            if e < s || (e as usize) > nh {
                return Err(CodegenError::InvalidDimensions(format!(
                    "invalid halfspace CSR range [{s}, {e}) for region {r} (nh={nh})"
                )));
            }
            orig_hs_offsets.push(e as u32);
        }
        if sol.region_halfspace_offsets[nr] as usize != nh {
            return Err(CodegenError::InvalidDimensions(format!(
                "final region_halfspace_offsets {} != b_reg.len() ({nh})",
                sol.region_halfspace_offsets[nr]
            )));
        }

        // Resolve output row indices (subset or permutation without duplicates).
        let out_rows: Vec<usize> = match opts.output_indices {
            None => (0..n_full).collect(),
            Some(ref idxs) => {
                if idxs.is_empty() {
                    return Err(CodegenError::InvalidOutputIndices(
                        "output_indices must not be empty".into(),
                    ));
                }
                let mut seen = HashSet::with_capacity(idxs.len().min(n_full));
                for &idx in idxs {
                    if idx >= n_full {
                        return Err(CodegenError::InvalidOutputIndices(format!(
                            "output index {idx} out of bounds for n={n_full}"
                        )));
                    }
                    if !seen.insert(idx) {
                        return Err(CodegenError::InvalidOutputIndices(format!(
                            "duplicate output index {idx}"
                        )));
                    }
                }
                idxs.clone()
            }
        };
        let n_out = out_rows.len();
        if u32::try_from(n_out).is_err() {
            return Err(CodegenError::InvalidDimensions(format!(
                "n_out={n_out} exceeds u32 index range"
            )));
        }

        // Validate and quantize optional output clip bounds (`length == n_out`).
        let output_clip = build_output_clip(
            opts.output_clip_min.as_deref(),
            opts.output_clip_max.as_deref(),
            n_out,
            scalar,
        )?;
        let extra_clip_bytes = if output_clip.is_some() && n_out > 16 {
            2usize
                .saturating_mul(n_out)
                .saturating_mul(scalar.size_bytes())
                .saturating_add(2usize.saturating_mul(n_out.div_ceil(8).max(1)))
        } else {
            0
        };
        let extra_domain_bytes = 0usize;

        // Check input finiteness.
        check_all_finite(&sol.theta_center, "theta_center")?;
        check_all_finite(&sol.theta_scale, "theta_scale")?;
        check_all_finite(&sol.a_reg, "a_reg")?;
        check_all_finite(&sol.b_reg, "b_reg")?;

        let raw_tol = opts.effective_tol();
        let tol = quantize_scalar(raw_tol, scalar, "tol")?;
        let tie_eps = match scalar {
            ScalarType::F64 => 1.0e-14_f64,
            ScalarType::F32 => (1.0e-6_f32) as f64,
        };
        let actual_buf_raw = match scalar {
            ScalarType::F64 => 2.0e-6_f64.max(tol * 10.0_f64),
            ScalarType::F32 => 2.0e-3_f64.max(tol * 10.0_f64),
        };
        let strict_cutoff = quantize_scalar(-tol - actual_buf_raw, scalar, "strict_cutoff")?;
        let actual_buf = ((-strict_cutoff) - tol).max(0.0);

        // Build exact power-of-two coordinate scaling (`0 ULP` mantissa rounding on `t_hat` & `f_hat`)
        // via `preprocess::exact_pow2_scale` and directed rounding via `empqp_core::eft`.
        let mut c_eff = Vec::with_capacity(p);
        let mut inv_s_emitted = Vec::with_capacity(p);
        let mut s_eff = Vec::with_capacity(p);
        let mut dom_lo = Vec::with_capacity(p);
        let mut dom_hi = Vec::with_capacity(p);
        let mut dom_lo_pad = Vec::with_capacity(p);
        let mut dom_hi_pad = Vec::with_capacity(p);
        let mut dom_lo_hat = Vec::with_capacity(p);
        let mut dom_hi_hat = Vec::with_capacity(p);
        let mut min_cheb_scale = 1.0_f64;

        for j in 0..p {
            let c_raw = sol.theta_center[j];
            let s_raw = sol.theta_scale[j];
            if s_raw < 0.0 {
                return Err(CodegenError::InvalidDimensions(format!(
                    "negative theta_scale[{j}] = {s_raw}"
                )));
            }
            let s_pos = if s_raw > 0.0 { s_raw } else { 1.0 };

            let cj = quantize_scalar(c_raw, scalar, "theta_center")?;
            let (s_pow2, inv_s_pow2) =
                exact_pow2_scale(s_pos, is_f32 || table_is_f32).map_err(|_| {
                    CodegenError::ScalarOverflow {
                        field: "theta_inv_scale",
                        value: 1.0 / s_pos,
                    }
                })?;
            if s_raw > 0.0 {
                min_cheb_scale = min_cheb_scale.min(s_raw / s_pow2);
            }
            c_eff.push(cj);
            s_eff.push(s_pow2);
            inv_s_emitted.push(inv_s_pow2);

            let exact_lo = quantize_scalar(c_raw - s_raw, scalar, "dom_lo")?;
            let exact_hi = quantize_scalar(c_raw + s_raw, scalar, "dom_hi")?;
            dom_lo.push(exact_lo);
            dom_hi.push(exact_hi.max(exact_lo));

            // For frozen dimensions (`s_raw == 0.0`), preserve the zero-width domain interval
            // `[c_raw, c_raw]` padded only by `tol` rather than fabricating a `[-1, 1]` box.
            let s_dom = s_raw;
            let eps_pad = 4.0 * f64::EPSILON * (c_raw.abs() + s_dom);
            let d_lo = (c_raw - s_dom) - eps_pad;
            let d_hi = (c_raw + s_dom) + eps_pad;
            let pad = tol * s_pos;
            let d_lo_p = d_lo - pad;
            let d_hi_p = d_hi + pad;

            let d_lo_q = match scalar {
                ScalarType::F64 => quantize_scalar(d_lo_p, scalar, "dom_lo_pad")?,
                ScalarType::F32 => {
                    let widen = 2.0 * (f32::EPSILON as f64) * (d_lo_p.abs() + s_dom.max(pad));
                    quantize_f32_directed(d_lo_p - widen, false, "dom_lo_pad")?
                }
            };
            let d_hi_q = match scalar {
                ScalarType::F64 => quantize_scalar(d_hi_p, scalar, "dom_hi_pad")?,
                ScalarType::F32 => {
                    let widen = 2.0 * (f32::EPSILON as f64) * (d_hi_p.abs() + s_dom.max(pad));
                    quantize_f32_directed(d_hi_p + widen, true, "dom_hi_pad")?
                }
            };
            dom_lo_pad.push(d_lo_q);
            dom_hi_pad.push(d_hi_q);

            let lh = match scalar {
                ScalarType::F64 => (d_lo_q - cj) * inv_s_pow2,
                ScalarType::F32 => {
                    let diff32 = (d_lo_q as f32) - (cj as f32);
                    if !diff32.is_finite() {
                        return Err(CodegenError::ScalarOverflow {
                            field: "dom_lo_hat",
                            value: d_lo_q - cj,
                        });
                    }
                    let norm32 = diff32 * (inv_s_pow2 as f32);
                    if !norm32.is_finite() {
                        return Err(CodegenError::ScalarOverflow {
                            field: "dom_lo_hat",
                            value: (d_lo_q - cj) * inv_s_pow2,
                        });
                    }
                    (d_lo_q - cj) * inv_s_pow2
                }
            };
            let hh = match scalar {
                ScalarType::F64 => (d_hi_q - cj) * inv_s_pow2,
                ScalarType::F32 => {
                    let diff32 = (d_hi_q as f32) - (cj as f32);
                    if !diff32.is_finite() {
                        return Err(CodegenError::ScalarOverflow {
                            field: "dom_hi_hat",
                            value: d_hi_q - cj,
                        });
                    }
                    let norm32 = diff32 * (inv_s_pow2 as f32);
                    if !norm32.is_finite() {
                        return Err(CodegenError::ScalarOverflow {
                            field: "dom_hi_hat",
                            value: (d_hi_q - cj) * inv_s_pow2,
                        });
                    }
                    (d_hi_q - cj) * inv_s_pow2
                }
            };
            let w_dom = match scalar {
                ScalarType::F64 => 16.0 * f64::EPSILON * (1.0 + lh.abs().max(hh.abs())),
                ScalarType::F32 => 8.0 * (f32::EPSILON as f64) * (1.0 + lh.abs().max(hh.abs())),
            };
            let lh_w = quantize_scalar(lh - w_dom, scalar, "dom_lo_hat")?;
            let hh_w = quantize_scalar(hh + w_dom, scalar, "dom_hi_hat")?;
            dom_lo_hat.push(lh_w);
            dom_hi_hat.push(hh_w.max(lh_w));
        }

        // Single Source of Truth 106-bit EFT halfspace centering in exact `(c_eff, s_eff)` frame.
        let mut centered =
            CenteredHalfspaces::build_with_frame(sol, None, Some(&c_eff), Some(&s_eff), 1)
                .map_err(CodegenError::InvalidDimensions)?;
        centered.dom_norm_lo = dom_lo_hat.clone();
        centered.dom_norm_hi = dom_hi_hat.clone();
        // Certify inscribed Chebyshev ball radii under `s_pow2 >= s_pos` coordinate scaling.
        for rad in &mut centered.norm_cheb_radii {
            *rad *= min_cheb_scale;
        }

        // Quantize centered halfspaces to target `storage_scalar` for BVH/OHDD (in `FastBst`,
        // keep full f64 centered halfspaces for exact LP classification before physical denorm).
        let hs_slots = nh.max(1);
        let mut orig_a_hat = vec![0.0_f64; hs_slots * p];
        let mut orig_b_hat = vec![0.0_f64; hs_slots];
        let hs_quant_scalar = if opts.index_mode == CodegenIndexMode::FastBst {
            ScalarType::F64
        } else {
            storage_scalar
        };
        for h in 0..nh {
            if centered.inv_row_norm_box[h] > 0.0 {
                let bh = quantize_scalar(centered.b_hat[h], hs_quant_scalar, "b_hat")?;
                orig_b_hat[h] = bh;
                centered.b_hat[h] = bh;
                for j in 0..p {
                    let aj = quantize_scalar(centered.a_hat[h * p + j], hs_quant_scalar, "a_hat")?;
                    orig_a_hat[h * p + j] = aj;
                    centered.a_hat[h * p + j] = aj;
                }
            } else {
                let rhs = if centered.b_hat[h] < 0.0 {
                    -(tol + 1.0)
                } else {
                    0.0
                };
                let bh = quantize_scalar(rhs, hs_quant_scalar, "b_hat")?;
                orig_b_hat[h] = bh;
                centered.b_hat[h] = bh;
                centered.a_hat[h * p..(h + 1) * p].fill(0.0);
            }
        }

        // Compute tight, provably `fl_T`-sound `tol`-padded normalized AABBs via
        // `fbbt_tighten_norm` + `lp_certified_max_support` (also collecting extreme vertices for OHDD / FastBst).
        let mut reg_lo_hat = vec![0.0_f64; nr * p];
        let mut reg_hi_hat = vec![0.0_f64; nr * p];
        let collect_ev = opts.index_mode == CodegenIndexMode::TondelOhdd
            || (opts.index_mode == CodegenIndexMode::FastBst
                && (nr <= 1024 || opts.clip_prune_saturated));
        let ev_stride = 2 * p * p;
        let mut extreme_verts = if collect_ev {
            vec![0.0_f32; nr * ev_stride]
        } else {
            Vec::new()
        };

        let target_u = match hs_quant_scalar {
            ScalarType::F64 => f64::EPSILON,
            ScalarType::F32 => f32::EPSILON as f64,
        };
        let norm_pad_margin = match hs_quant_scalar {
            ScalarType::F64 => 16.0 * f64::EPSILON,
            ScalarType::F32 => 8.0 * (f32::EPSILON as f64),
        };
        let dom_max_abs: Vec<f64> = (0..p)
            .map(|j| dom_lo_hat[j].abs().max(dom_hi_hat[j].abs()))
            .collect();
        let mut rhs_pads = vec![0.0_f64; hs_slots];
        for h in 0..nh {
            let mut mag_h = orig_b_hat[h].abs();
            for j in 0..p {
                mag_h = fmadd(orig_a_hat[h * p + j].abs(), dom_max_abs[j], mag_h);
            }
            rhs_pads[h] = tol + ((p + 4) as f64) * 4.0 * target_u * mag_h;
        }

        let mut sc = SupportLpScratch::new(p);
        let mut lp_dir = vec![0.0_f64; p];
        let mut x_tmp = vec![0.0_f64; p];

        for r in 0..nr {
            let base = r * p;
            let hs_start = orig_hs_offsets[r] as usize;
            let hs_end = orig_hs_offsets[r + 1] as usize;
            let a_r = &orig_a_hat[hs_start * p..hs_end * p];
            let b_r = &orig_b_hat[hs_start..hs_end];
            let pads_r = &rhs_pads[hs_start..hs_end];

            fbbt_tighten_norm(
                &mut reg_lo_hat[base..base + p],
                &mut reg_hi_hat[base..base + p],
                &dom_lo_hat,
                &dom_hi_hat,
                a_r,
                b_r,
                tol,
                Some(pads_r),
                target_u,
            );

            let c_r = &centered.norm_cheb_centers[r * p..(r + 1) * p];
            if collect_ev {
                let ev_r = &mut extreme_verts[r * ev_stride..(r + 1) * ev_stride];
                for v in 0..(2 * p) {
                    for j in 0..p {
                        ev_r[v * p + j] = c_r[j] as f32;
                    }
                }
            }

            if hs_end > hs_start {
                let lo_r = &mut reg_lo_hat[base..base + p];
                let hi_r = &mut reg_hi_hat[base..base + p];
                for j in 0..p {
                    lp_dir.fill(0.0);
                    for &(sign, slot_off) in &[(1.0_f64, 0usize), (-1.0_f64, 1usize)] {
                        lp_dir[j] = sign;
                        if collect_ev {
                            x_tmp.copy_from_slice(c_r);
                        }
                        let ub = lp_certified_max_support(
                            &mut sc,
                            p,
                            a_r,
                            b_r,
                            lo_r,
                            hi_r,
                            &lp_dir,
                            tol,
                            Some(pads_r),
                            false,
                            if collect_ev { Some(&mut x_tmp) } else { None },
                        );
                        if sign > 0.0 {
                            if ub < hi_r[j] && ub >= lo_r[j] - 1.0e-7 {
                                hi_r[j] = ub.max(lo_r[j]);
                            }
                        } else {
                            let lb = -ub;
                            if lb > lo_r[j] && lb <= hi_r[j] + 1.0e-7 {
                                lo_r[j] = lb.min(hi_r[j]);
                            }
                        }
                        if collect_ev {
                            let ev_off = r * ev_stride + (2 * j + slot_off) * p;
                            for d in 0..p {
                                extreme_verts[ev_off + d] = x_tmp[d] as f32;
                            }
                        }
                    }
                }
            }

            for j in 0..p {
                let lo_w =
                    reg_lo_hat[base + j] - norm_pad_margin * (1.0 + reg_lo_hat[base + j].abs());
                let hi_w =
                    reg_hi_hat[base + j] + norm_pad_margin * (1.0 + reg_hi_hat[base + j].abs());
                reg_lo_hat[base + j] = match hs_quant_scalar {
                    ScalarType::F64 => quantize_scalar(lo_w, ScalarType::F64, "leaf_bounds")?,
                    ScalarType::F32 => quantize_f32_directed(lo_w, false, "leaf_bounds")?,
                };
                reg_hi_hat[base + j] = match hs_quant_scalar {
                    ScalarType::F64 => quantize_scalar(hi_w, ScalarType::F64, "leaf_bounds")?,
                    ScalarType::F32 => quantize_f32_directed(hi_w, true, "leaf_bounds")?,
                };
            }
        }

        let aabb = RegionAabbBounds {
            p,
            n_regions: nr,
            lo: reg_lo_hat,
            hi: reg_hi_hat,
            extreme_verts,
        };

        let (
            index,
            region_isolated_bits,
            hs_offsets,
            hs_off_u16,
            halfspaces,
            provably_finite_dots,
            laws,
            wcet,
        ) = match opts.index_mode {
            CodegenIndexMode::FastBst => {
                let (fbst, wcet) = PreparedFastBst::build(
                    sol,
                    &out_rows,
                    &centered,
                    &aabb,
                    &c_eff,
                    &s_eff,
                    &inv_s_emitted,
                    boundary_policy,
                    output_clip.as_ref(),
                    extra_clip_bytes,
                    opts,
                )?;
                (
                    PreparedIndex::FastBst(fbst),
                    Vec::new(),
                    Vec::new(),
                    true,
                    HalfspaceStorage::Flat {
                        a_hat: Vec::new(),
                        b_hat: Vec::new(),
                    },
                    true,
                    Vec::new(),
                    wcet,
                )
            }
            CodegenIndexMode::Bvh => {
                // Single Source of Truth Farkas isolation & sound stabbing WCET certificate.
                let iso = certify_region_isolation_farkas(
                    &centered,
                    &aabb,
                    tol,
                    is_f32 || table_is_f32,
                    Some(actual_buf),
                );
                // Build Binned-SAH DFS-preorder flat BVH over tight normalized AABBs.
                let mut bvh_nodes =
                    Vec::with_capacity((nr / opts.max_bvh_leaf_size.max(1)).max(1) * 2);
                let mut bvh_order_usize: Vec<usize> = (0..nr).collect();
                let max_bvh_depth = build_bvh_sah_preorder(
                    &mut bvh_nodes,
                    &mut bvh_order_usize,
                    0,
                    0,
                    &aabb.lo,
                    &aabb.hi,
                    p,
                    opts.max_bvh_leaf_size,
                );
                if max_bvh_depth >= BVH_STACK_CAP {
                    return Err(CodegenError::BvhDepthExceeded {
                        depth: max_bvh_depth,
                        limit: BVH_STACK_CAP - 1,
                    });
                }

                for node in &bvh_nodes {
                    if node.count > 1 {
                        let s = node.index as usize;
                        let e = s + node.count as usize;
                        bvh_order_usize[s..e].sort_by(|&a, &b| {
                            let ra = sol.cheb_radii_norm.get(a).copied().unwrap_or(0.0);
                            let rb = sol.cheb_radii_norm.get(b).copied().unwrap_or(0.0);
                            rb.partial_cmp(&ra)
                                .unwrap_or(std::cmp::Ordering::Equal)
                                .then_with(|| a.cmp(&b))
                        });
                    }
                }

                let mut bvh_order = Vec::with_capacity(nr);
                let mut reg_to_pos = vec![0u32; nr];
                for (pos, &r) in bvh_order_usize.iter().enumerate() {
                    bvh_order.push(r as u32);
                    reg_to_pos[r] = pos as u32;
                }

                // Pack all per-region tables sequentially in BVH leaf order (`pos = 0..nr`).
                let two_p = 2 * p;
                let mut leaf_bounds = vec![0.0_f64; nr * two_p];
                let mut hs_offsets = Vec::with_capacity(nr + 1);
                let mut a_hat = vec![0.0_f64; hs_slots * p];
                let mut b_hat = vec![0.0_f64; hs_slots];
                hs_offsets.push(0u32);
                let mut hs_cursor = 0usize;

                for (pos, &r_u32) in bvh_order.iter().enumerate() {
                    let r = r_u32 as usize;
                    let dst = pos * two_p;
                    let src = r * p;
                    for j in 0..p {
                        leaf_bounds[dst + 2 * j] = aabb.lo[src + j];
                        leaf_bounds[dst + 2 * j + 1] = aabb.hi[src + j];
                    }
                    let os = orig_hs_offsets[r] as usize;
                    let oe = orig_hs_offsets[r + 1] as usize;
                    let k = oe - os;
                    if k > 0 {
                        a_hat[hs_cursor * p..(hs_cursor + k) * p]
                            .copy_from_slice(&orig_a_hat[os * p..oe * p]);
                        b_hat[hs_cursor..hs_cursor + k].copy_from_slice(&orig_b_hat[os..oe]);
                        hs_cursor += k;
                    }
                    hs_offsets.push(hs_cursor as u32);
                }

                // Compute BVH node bounds bottom-up and count overlapping internal nodes.
                let n_nodes = bvh_nodes.len();
                let mut bvh_bounds = vec![0.0_f64; n_nodes * two_p];
                let mut n_overlap_internal_nodes = 0usize;
                for ni in (0..n_nodes).rev() {
                    let node = bvh_nodes[ni];
                    let nbase = ni * two_p;
                    if node.count > 0 {
                        let start = node.index as usize;
                        let end = start + node.count as usize;
                        for j in 0..p {
                            let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
                            for pos in start..end {
                                lo = lo.min(leaf_bounds[pos * two_p + 2 * j]);
                                hi = hi.max(leaf_bounds[pos * two_p + 2 * j + 1]);
                            }
                            bvh_bounds[nbase + 2 * j] = lo;
                            bvh_bounds[nbase + 2 * j + 1] = hi;
                        }
                    } else {
                        let (lbase, rbase) = ((ni + 1) * two_p, (node.index as usize) * two_p);
                        let mut children_overlap = true;
                        for j in 0..p {
                            let (l_lo, l_hi) =
                                (bvh_bounds[lbase + 2 * j], bvh_bounds[lbase + 2 * j + 1]);
                            let (r_lo, r_hi) =
                                (bvh_bounds[rbase + 2 * j], bvh_bounds[rbase + 2 * j + 1]);
                            if l_hi < r_lo || r_hi < l_lo {
                                children_overlap = false;
                            }
                            bvh_bounds[nbase + 2 * j] = l_lo.min(r_lo);
                            bvh_bounds[nbase + 2 * j + 1] = l_hi.max(r_hi);
                        }
                        if children_overlap {
                            n_overlap_internal_nodes += 1;
                        }
                    }
                }

                let mut iso_pos = iso;
                iso_pos.region_isolated = bvh_order
                    .iter()
                    .map(|&r| iso_pos.region_isolated[r as usize])
                    .collect();
                let mut region_isolated_bits = iso_pos.pack_bits();
                if region_isolated_bits.is_empty() {
                    region_isolated_bits.push(0);
                }

                let (laws, _emit_mid) = build_centered_laws(
                    sol,
                    &out_rows,
                    &bvh_order,
                    &aabb.lo,
                    &aabb.hi,
                    &c_eff,
                    &s_eff,
                    scalar,
                    storage_scalar,
                    false,
                )?;

                let idx_u16 = n_nodes <= 65_535 && nr <= 65_535;
                let hs_off_u16 = nh <= 65_535;
                let (halfspaces, hs_payload_bytes, raw_provably_finite) =
                    build_bvh_halfspace_storage(
                        a_hat,
                        b_hat,
                        nh,
                        p,
                        &dom_max_abs,
                        scalar,
                        storage_scalar,
                    )?;
                let provably_finite_dots =
                    raw_provably_finite && boundary_policy != CodegenBoundaryPolicy::Extrapolate;
                let wcet = WcetReport::compute(
                    p,
                    n_out,
                    nr,
                    n_nodes,
                    nh,
                    max_bvh_depth,
                    iso_pos.worst_case_halfspace_dots.min(nh),
                    iso_pos.worst_case_stabbing_regions.min(nr),
                    n_overlap_internal_nodes,
                    scalar,
                    BvhWcetLayout {
                        bvh_idx_u16: idx_u16,
                        hs_off_u16,
                        hs_payload_bytes,
                        provably_finite_dots,
                        storage_scalar,
                        boundary_policy,
                        extra_domain_bytes,
                        extra_clip_bytes,
                    },
                )?;
                (
                    PreparedIndex::Bvh(PreparedBvh {
                        idx_u16,
                        bvh_nodes,
                        bvh_bounds,
                        bvh_order,
                        reg_to_pos,
                        leaf_bounds,
                    }),
                    region_isolated_bits,
                    hs_offsets,
                    hs_off_u16,
                    halfspaces,
                    provably_finite_dots,
                    laws,
                    wcet,
                )
            }
            CodegenIndexMode::TondelOhdd => {
                let iso = certify_region_isolation_farkas(
                    &centered,
                    &aabb,
                    tol,
                    is_f32 || table_is_f32,
                    Some(actual_buf),
                );
                let mut region_isolated_bits = iso.pack_bits();
                if region_isolated_bits.is_empty() {
                    region_isolated_bits.push(0);
                }
                let orig_order: Vec<u32> = (0..nr as u32).collect();
                let (laws, emit_region_mid) = build_centered_laws(
                    sol,
                    &out_rows,
                    &orig_order,
                    &aabb.lo,
                    &aabb.hi,
                    &c_eff,
                    &s_eff,
                    scalar,
                    storage_scalar,
                    true,
                )?;
                let (
                    ohdd_prep,
                    ohdd_hs_offsets,
                    ohdd_halfspaces,
                    hs_off_u16,
                    provably_finite_dots,
                    wcet,
                ) = PreparedOhdd::build(
                    &centered,
                    &aabb,
                    &orig_hs_offsets,
                    &orig_a_hat,
                    &orig_b_hat,
                    n_out,
                    nh,
                    tol,
                    emit_region_mid,
                    boundary_policy,
                    extra_domain_bytes,
                    extra_clip_bytes,
                    opts,
                )?;
                (
                    PreparedIndex::TondelOhdd(ohdd_prep),
                    region_isolated_bits,
                    ohdd_hs_offsets,
                    hs_off_u16,
                    ohdd_halfspaces,
                    provably_finite_dots,
                    laws,
                    wcet,
                )
            }
        };

        Ok(Self {
            p,
            n_full,
            n_out,
            scalar,
            storage_scalar,
            boundary_policy,
            tol,
            tie_eps,
            strict_cutoff,
            dom_lo,
            dom_hi,
            dom_lo_pad,
            dom_hi_pad,
            theta_center: c_eff,
            theta_inv_scale: inv_s_emitted,
            output_clip,
            index,
            region_isolated_bits,
            hs_offsets,
            hs_off_u16,
            halfspaces,
            provably_finite_dots,
            laws,
            wcet,
        })
    }
}

fn build_output_clip(
    min_opt: Option<&[f64]>,
    max_opt: Option<&[f64]>,
    n_out: usize,
    scalar: ScalarType,
) -> Result<Option<OutputClipBounds>, CodegenError> {
    if let Some(m) = min_opt {
        if m.len() != n_out {
            return Err(CodegenError::InvalidOption(format!(
                "output_clip_min length ({}) != n_out ({n_out})",
                m.len()
            )));
        }
    }
    if let Some(m) = max_opt {
        if m.len() != n_out {
            return Err(CodegenError::InvalidOption(format!(
                "output_clip_max length ({}) != n_out ({n_out})",
                m.len()
            )));
        }
    }
    let mut mins = vec![None; n_out];
    let mut maxs = vec![None; n_out];
    let mut any_bound = false;
    for i in 0..n_out {
        let raw_lo = min_opt.and_then(|m| m[i].is_finite().then_some(m[i]));
        let raw_hi = max_opt.and_then(|m| m[i].is_finite().then_some(m[i]));
        if let (Some(lo), Some(hi)) = (raw_lo, raw_hi) {
            if lo > hi {
                return Err(CodegenError::InvalidOption(format!(
                    "output_clip_min[{i}] ({lo}) > output_clip_max[{i}] ({hi})"
                )));
            }
        }
        if let Some(v) = raw_lo {
            mins[i] = Some(quantize_scalar(v, scalar, "output_clip_min")?);
            any_bound = true;
        }
        if let Some(v) = raw_hi {
            maxs[i] = Some(quantize_scalar(v, scalar, "output_clip_max")?);
            any_bound = true;
        }
        if let (Some(lo), Some(hi)) = (mins[i], maxs[i]) {
            if lo > hi {
                return Err(CodegenError::InvalidOption(format!(
                    "output_clip_min[{i}] ({lo}) > output_clip_max[{i}] ({hi})"
                )));
            }
        }
    }
    if any_bound {
        Ok(Some(OutputClipBounds {
            min: mins,
            max: maxs,
        }))
    } else {
        Ok(None)
    }
}

/// Bit-exact sign-canonical key & normalized `[a_0..a_{p-1}, b]` row for exact plane deduplication.
///
/// Guarantees `(a, b)` and `(-a, -b)` share one canonical key with zero tolerance drift, while
/// returning `was_negated = true` iff the input row was sign-flipped to match the canonical row.
pub(crate) fn canonicalize_plane_bits(
    a_row: &[f64],
    b_val: f64,
    scalar: ScalarType,
) -> (Vec<u64>, bool, Vec<f64>) {
    let p = a_row.len();
    let mut neg = false;
    let mut found_nz = false;
    for &v in a_row {
        if v != 0.0 {
            neg = v < 0.0;
            found_nz = true;
            break;
        }
    }
    if !found_nz && b_val != 0.0 {
        neg = b_val < 0.0;
    }

    let mut key = Vec::with_capacity(p + 1);
    let mut canon = Vec::with_capacity(p + 1);
    let mut push_val = |v: f64| {
        let s = if neg { -v } else { v };
        let clean = if s == 0.0 { 0.0 } else { s };
        canon.push(clean);
        match scalar {
            ScalarType::F64 => key.push(clean.to_bits()),
            ScalarType::F32 => key.push((clean as f32).to_bits() as u64),
        }
    };
    for &v in a_row {
        push_val(v);
    }
    push_val(b_val);
    (key, neg, canon)
}

/// Static mathematical proof that every row `[a_0..a_{p-1}, b]` in `planes` produces strictly finite
/// IEEE-754 products, partial dot sums, and `dot - b` / `b - dot` for every in-domain `t_hat`.
pub(crate) fn dot_bound_is_provably_finite(
    planes: &[f64],
    n_rows: usize,
    p: usize,
    dom_max_abs: &[f64],
    scalar: ScalarType,
) -> bool {
    let limit = match scalar {
        ScalarType::F64 => 1.0e290_f64,
        ScalarType::F32 => 1.0e34_f64,
    };
    let stride = p + 1;
    for r in 0..n_rows {
        let base = r * stride;
        let b_abs = planes[base + p].abs();
        if !b_abs.is_finite() || b_abs >= limit {
            return false;
        }
        let mut bound = b_abs;
        for j in 0..p {
            let aj = planes[base + j].abs();
            let tj = dom_max_abs[j] * 1.001 + 1.0e-3;
            let prod = aj * tj;
            if !prod.is_finite() {
                return false;
            }
            bound += prod;
            if !bound.is_finite() || bound >= limit {
                return false;
            }
        }
    }
    true
}

/// Deduplicate BVH region halfspaces into a bit-exact sign-canonical plane dictionary whenever
/// deduplication strictly reduces Flash bytes; otherwise retain flat `(a_hat, b_hat)` arrays.
fn build_bvh_halfspace_storage(
    a_hat: Vec<f64>,
    b_hat: Vec<f64>,
    nh: usize,
    p: usize,
    dom_max_abs: &[f64],
    scalar: ScalarType,
    storage_scalar: ScalarType,
) -> Result<(HalfspaceStorage, usize, bool), CodegenError> {
    let s = storage_scalar.size_bytes();
    let stride = p + 1;
    let flat_bytes = nh
        .max(1)
        .checked_mul(stride)
        .and_then(|v| v.checked_mul(s))
        .ok_or_else(|| CodegenError::InvalidDimensions("flat halfspace bytes overflow".into()))?;

    if nh == 0 {
        return Ok((HalfspaceStorage::Flat { a_hat, b_hat }, flat_bytes, true));
    }

    let mut planes = Vec::with_capacity(nh * stride);
    let mut plane_map: HashMap<Vec<u64>, u32> = HashMap::with_capacity(nh);
    let mut hs_refs = Vec::with_capacity(nh);
    for h in 0..nh {
        let (ckey, was_neg, canon_row) =
            canonicalize_plane_bits(&a_hat[h * p..(h + 1) * p], b_hat[h], storage_scalar);
        let pid = if let Some(&existing) = plane_map.get(&ckey) {
            existing
        } else {
            let id = (planes.len() / stride) as u32;
            planes.extend_from_slice(&canon_row);
            plane_map.insert(ckey, id);
            id
        };
        hs_refs.push(pid | if was_neg { 0x8000_0000u32 } else { 0u32 });
    }
    let n_planes = planes.len() / stride;
    let provably_finite = dot_bound_is_provably_finite(&planes, n_planes, p, dom_max_abs, scalar);
    let ref_u16 = n_planes <= 32_767;
    let ref_elem = if ref_u16 { 2usize } else { 4usize };
    let indexed_bytes = n_planes
        .checked_mul(stride)
        .and_then(|v| v.checked_mul(s))
        .and_then(|v| v.checked_add(nh.checked_mul(ref_elem)?))
        .ok_or_else(|| {
            CodegenError::InvalidDimensions("indexed halfspace bytes overflow".into())
        })?;

    // Require >= 15% halfspace Flash savings in BVH before paying indirect plane lookup cost.
    if indexed_bytes.saturating_mul(20) <= flat_bytes.saturating_mul(17)
        && u32::try_from(n_planes * stride).is_ok()
    {
        if ref_u16 {
            for href in &mut hs_refs {
                let sign16 = (*href & 0x8000_0000u32) >> 16;
                *href = (*href & 0x7FFFu32) | sign16;
            }
        }
        Ok((
            HalfspaceStorage::Indexed {
                planes,
                hs_refs,
                ref_u16,
            },
            indexed_bytes,
            provably_finite,
        ))
    } else {
        Ok((
            HalfspaceStorage::Flat { a_hat, b_hat },
            flat_bytes,
            provably_finite,
        ))
    }
}

/// Center primal affine laws into contiguous interleaved `[f_0..f_{p-1}, g]` rows via full 106-bit EFT.
///
/// When `allow_elide_mid == true` (for `TondelOhdd`), tests whether omitting per-region AABB
/// midpoint shifts (`z_out = g_origin + f_hat * t_hat`) preserves full numerical conditioning;
/// returns `(laws, emit_region_mid)`.
#[allow(clippy::too_many_arguments)]
fn build_centered_laws(
    sol: &ExplicitSolution,
    out_rows: &[usize],
    order: &[u32],
    aabb_lo: &[f64],
    aabb_hi: &[f64],
    c_eff: &[f64],
    s_eff: &[f64],
    scalar: ScalarType,
    storage_scalar: ScalarType,
    allow_elide_mid: bool,
) -> Result<(Vec<f64>, bool), CodegenError> {
    let p = sol.p;
    let n_full = sol.n;
    let n_out = out_rows.len();
    let nr = order.len();
    let np = n_full * p;
    let row_stride = p + 1;

    let mut laws = Vec::with_capacity(nr * n_out * row_stride);
    let mut g_origin_q = if allow_elide_mid {
        Vec::with_capacity(nr * n_out)
    } else {
        Vec::new()
    };
    let mut can_elide_mid = allow_elide_mid;
    let mut mid_hat = vec![0.0_f64; p];
    let mut half_span = vec![0.0_f64; p];
    let mut reg_max_abs = vec![0.0_f64; p];
    let mut f_hat_f64 = vec![0.0_f64; p];

    for &r_u32 in order {
        let r = r_u32 as usize;
        for j in 0..p {
            let lo = aabb_lo[r * p + j];
            let hi = aabb_hi[r * p + j];
            let lo_q = match storage_scalar {
                ScalarType::F64 => lo,
                ScalarType::F32 => (lo as f32) as f64,
            };
            let hi_q = match storage_scalar {
                ScalarType::F64 => hi,
                ScalarType::F32 => (hi as f32) as f64,
            };
            // In BVH (`allow_elide_mid == false`), C99 computes `mid_j = 0.5*(scalar_t)lo + 0.5*(scalar_t)hi`
            // in compute `scalar` precision; in OHDD, `region_mid` is stored pre-computed in `storage_scalar`.
            let mid_scalar = if allow_elide_mid {
                storage_scalar
            } else {
                scalar
            };
            mid_hat[j] = match mid_scalar {
                ScalarType::F64 => (0.5_f64 * lo_q) + (0.5_f64 * hi_q),
                ScalarType::F32 => ((0.5_f32 * (lo_q as f32)) + (0.5_f32 * (hi_q as f32))) as f64,
            };
            half_span[j] = 0.5 * (hi - lo).abs();
            reg_max_abs[j] = lo.abs().max(hi.abs());
        }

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
            for j in 0..p {
                // Ensure physical Jacobian `f_hat * theta_inv_scale` remains finite in target scalar type.
                let _ = quantize_scalar(fz_row[j], scalar, "f_z")?;
                f_hat_f64[j] = fz_row[j] * s_eff[j];
            }
            let (h1, l1) = eft_dot(fz_row, c_eff);
            let (h2, l2) = eft_dot(&f_hat_f64, &mid_hat);
            let g_local = if h1.is_finite() && h2.is_finite() {
                let (s1, e1) = two_sum(gz_val, h1);
                let (s2, e2) = two_sum(s1, h2);
                let (c1, d1) = two_sum(e1, e2);
                let (c2, d2) = two_sum(l1, l2);
                let (c3, d3) = two_sum(c1, c2);
                let corr = c3 + (d1 + d2 + d3);
                if s2.is_finite() && corr.is_finite() {
                    s2 + corr
                } else {
                    s2
                }
            } else {
                gz_val + h1 + h2
            };
            let g_loc_q = quantize_scalar(g_local, storage_scalar, "g_hat")?;
            for &v in &f_hat_f64 {
                laws.push(quantize_scalar(v, storage_scalar, "f_hat")?);
            }
            laws.push(g_loc_q);

            if can_elide_mid {
                let g_orig = if h1.is_finite() {
                    let (s1, e1) = two_sum(gz_val, h1);
                    let corr = e1 + l1;
                    if s1.is_finite() && corr.is_finite() {
                        s1 + corr
                    } else {
                        s1
                    }
                } else {
                    gz_val + h1
                };
                match quantize_scalar(g_orig, storage_scalar, "g_hat") {
                    Ok(gq) => {
                        let mut amp_orig = gq.abs();
                        let mut amp_loc = g_loc_q.abs();
                        for j in 0..p {
                            let fj = f_hat_f64[j].abs();
                            amp_orig = fmadd(fj, reg_max_abs[j], amp_orig);
                            amp_loc = fmadd(fj, half_span[j], amp_loc);
                        }
                        let well_cond = match storage_scalar {
                            ScalarType::F32 => amp_orig <= 4.0 * amp_loc,
                            ScalarType::F64 => amp_orig <= 64.0 * amp_loc,
                        };
                        if well_cond && amp_orig.is_finite() {
                            g_origin_q.push(gq);
                        } else {
                            can_elide_mid = false;
                        }
                    }
                    Err(_) => {
                        can_elide_mid = false;
                    }
                }
            }
        }
    }

    if can_elide_mid {
        for (idx, &gq) in g_origin_q.iter().enumerate() {
            laws[idx * row_stride + p] = gq;
        }
        Ok((laws, false))
    } else {
        Ok((laws, true))
    }
}

fn check_all_finite(vals: &[f64], field: &'static str) -> Result<(), CodegenError> {
    for (index, &v) in vals.iter().enumerate() {
        if !v.is_finite() {
            return Err(CodegenError::NonFiniteValue { field, index });
        }
    }
    Ok(())
}

#[inline]
pub(crate) fn quantize_scalar(
    val: f64,
    scalar: ScalarType,
    field: &'static str,
) -> Result<f64, CodegenError> {
    if !val.is_finite() {
        return Err(CodegenError::ScalarOverflow { field, value: val });
    }
    match scalar {
        ScalarType::F64 => Ok(if val == 0.0 { 0.0 } else { val }),
        ScalarType::F32 => {
            let v32 = val as f32;
            if !v32.is_finite() {
                return Err(CodegenError::ScalarOverflow { field, value: val });
            }
            Ok(if v32 == 0.0_f32 { 0.0 } else { v32 as f64 })
        }
    }
}

/// Directed IEEE-754 `f64 -> f32` rounding via `empqp_core::eft::{f64_to_f32_down, f64_to_f32_up}`.
#[inline]
pub(crate) fn quantize_f32_directed(
    val: f64,
    up: bool,
    field: &'static str,
) -> Result<f64, CodegenError> {
    if !val.is_finite() || val.abs() > (f32::MAX as f64) {
        return Err(CodegenError::ScalarOverflow { field, value: val });
    }
    let v32 = if up {
        f64_to_f32_up(val)
    } else {
        f64_to_f32_down(val)
    };
    if !v32.is_finite() {
        return Err(CodegenError::ScalarOverflow { field, value: val });
    }
    Ok(if v32 == 0.0_f32 { 0.0 } else { v32 as f64 })
}

/// Build Binned-SAH DFS-preorder flat BVH (left child = `node_idx + 1`, right child in `index`).
/// Falls back to balanced median split when `depth >= 24` to guarantee shallow stack depth (`< 64`).
#[allow(clippy::too_many_arguments)]
fn build_bvh_sah_preorder(
    nodes: &mut Vec<FlatBvhNode>,
    order: &mut [usize],
    offset: usize,
    depth: usize,
    reg_lo_hat: &[f64],
    reg_hi_hat: &[f64],
    p: usize,
    leaf_cap: usize,
) -> usize {
    let node_idx = nodes.len();
    if order.len() <= leaf_cap {
        nodes.push(FlatBvhNode {
            index: offset as u32,
            count: order.len() as u32,
        });
        return 1;
    }

    let n = order.len();
    let split_idx = if n > 16 && depth < 24 {
        choose_binned_sah_split(order, reg_lo_hat, reg_hi_hat, p)
    } else {
        None
    };

    let mid = match split_idx {
        Some(m) if m > 0 && m < n => m,
        _ => {
            let mut split_axis = 0usize;
            let mut best_span = -1.0_f64;
            for j in 0..p {
                let mut cmin = f64::INFINITY;
                let mut cmax = f64::NEG_INFINITY;
                for &r in order.iter() {
                    let mid_c = 0.5 * (reg_lo_hat[r * p + j] + reg_hi_hat[r * p + j]);
                    cmin = cmin.min(mid_c);
                    cmax = cmax.max(mid_c);
                }
                let span = cmax - cmin;
                if span > best_span {
                    best_span = span;
                    split_axis = j;
                }
            }
            let m = n / 2;
            order.select_nth_unstable_by(m, |&a, &b| {
                let ma = 0.5 * (reg_lo_hat[a * p + split_axis] + reg_hi_hat[a * p + split_axis]);
                let mb = 0.5 * (reg_lo_hat[b * p + split_axis] + reg_hi_hat[b * p + split_axis]);
                ma.partial_cmp(&mb)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.cmp(&b))
            });
            m
        }
    };

    nodes.push(FlatBvhNode { index: 0, count: 0 });
    let (left_slice, right_slice) = order.split_at_mut(mid);
    let left_depth = build_bvh_sah_preorder(
        nodes,
        left_slice,
        offset,
        depth + 1,
        reg_lo_hat,
        reg_hi_hat,
        p,
        leaf_cap,
    );
    let right_id = nodes.len() as u32;
    let right_depth = build_bvh_sah_preorder(
        nodes,
        right_slice,
        offset + mid,
        depth + 1,
        reg_lo_hat,
        reg_hi_hat,
        p,
        leaf_cap,
    );
    nodes[node_idx].index = right_id;
    1 + left_depth.max(right_depth)
}

/// 8-bin SAH split selector minimizing `N_L * Perim(B_L) + N_R * Perim(B_R)` across all `p` axes.
fn choose_binned_sah_split(
    order: &mut [usize],
    reg_lo_hat: &[f64],
    reg_hi_hat: &[f64],
    p: usize,
) -> Option<usize> {
    const N_BINS: usize = 8;
    let mut best_cost = f64::INFINITY;
    let mut best_axis = 0usize;
    let mut best_plane = 0.0_f64;
    let mut found = false;

    let mut bin_cnt = [0usize; N_BINS];
    let mut bin_lo = vec![0.0_f64; N_BINS * p];
    let mut bin_hi = vec![0.0_f64; N_BINS * p];
    let mut pref_lo = vec![0.0_f64; N_BINS * p];
    let mut pref_hi = vec![0.0_f64; N_BINS * p];
    let mut pref_cnt = [0usize; N_BINS];
    let mut suff_lo = vec![0.0_f64; N_BINS * p];
    let mut suff_hi = vec![0.0_f64; N_BINS * p];
    let mut suff_cnt = [0usize; N_BINS];

    for axis in 0..p {
        let mut cmin = f64::INFINITY;
        let mut cmax = f64::NEG_INFINITY;
        for &r in order.iter() {
            let c = 0.5 * (reg_lo_hat[r * p + axis] + reg_hi_hat[r * p + axis]);
            if c < cmin {
                cmin = c;
            }
            if c > cmax {
                cmax = c;
            }
        }
        let span = cmax - cmin;
        if !(span > 1e-12 && span.is_finite()) {
            continue;
        }
        let inv_span = (N_BINS as f64) / span;

        bin_cnt.fill(0);
        bin_lo.fill(f64::INFINITY);
        bin_hi.fill(f64::NEG_INFINITY);

        for &r in order.iter() {
            let rbase = r * p;
            let c = 0.5 * (reg_lo_hat[rbase + axis] + reg_hi_hat[rbase + axis]);
            let b = (((c - cmin) * inv_span) as usize).min(N_BINS - 1);
            bin_cnt[b] += 1;
            let bbase = b * p;
            for k in 0..p {
                let lv = reg_lo_hat[rbase + k];
                let hv = reg_hi_hat[rbase + k];
                if lv < bin_lo[bbase + k] {
                    bin_lo[bbase + k] = lv;
                }
                if hv > bin_hi[bbase + k] {
                    bin_hi[bbase + k] = hv;
                }
            }
        }

        let mut acc_cnt = 0usize;
        for b in 0..N_BINS {
            acc_cnt += bin_cnt[b];
            pref_cnt[b] = acc_cnt;
            let bbase = b * p;
            if b == 0 {
                pref_lo[..p].copy_from_slice(&bin_lo[..p]);
                pref_hi[..p].copy_from_slice(&bin_hi[..p]);
            } else {
                let pbase = (b - 1) * p;
                for k in 0..p {
                    pref_lo[bbase + k] = pref_lo[pbase + k].min(bin_lo[bbase + k]);
                    pref_hi[bbase + k] = pref_hi[pbase + k].max(bin_hi[bbase + k]);
                }
            }
        }

        acc_cnt = 0;
        for b in (0..N_BINS).rev() {
            acc_cnt += bin_cnt[b];
            suff_cnt[b] = acc_cnt;
            let bbase = b * p;
            if b == N_BINS - 1 {
                suff_lo[bbase..bbase + p].copy_from_slice(&bin_lo[bbase..bbase + p]);
                suff_hi[bbase..bbase + p].copy_from_slice(&bin_hi[bbase..bbase + p]);
            } else {
                let nbase = (b + 1) * p;
                for k in 0..p {
                    suff_lo[bbase + k] = suff_lo[nbase + k].min(bin_lo[bbase + k]);
                    suff_hi[bbase + k] = suff_hi[nbase + k].max(bin_hi[bbase + k]);
                }
            }
        }

        let min_side = (order.len() / 6).max(1);
        for split in 0..(N_BINS - 1) {
            let nl = pref_cnt[split];
            let nr = suff_cnt[split + 1];
            if nl < min_side || nr < min_side {
                continue;
            }
            let lbase = split * p;
            let rbase = (split + 1) * p;
            let mut perim_l = 0.0_f64;
            let mut perim_r = 0.0_f64;
            for k in 0..p {
                perim_l += (pref_hi[lbase + k] - pref_lo[lbase + k]).max(0.0);
                perim_r += (suff_hi[rbase + k] - suff_lo[rbase + k]).max(0.0);
            }
            let cost = (nl as f64) * perim_l + (nr as f64) * perim_r;
            if cost < best_cost {
                best_cost = cost;
                best_axis = axis;
                best_plane = cmin + ((split + 1) as f64) * (span / (N_BINS as f64));
                found = true;
            }
        }
    }

    if !found {
        return None;
    }

    let mut left = 0usize;
    let mut right = order.len();
    while left < right {
        let r = order[left];
        let c = 0.5 * (reg_lo_hat[r * p + best_axis] + reg_hi_hat[r * p + best_axis]);
        if c < best_plane {
            left += 1;
        } else {
            right -= 1;
            order.swap(left, right);
        }
    }
    if left > 0 && left < order.len() {
        Some(left)
    } else {
        None
    }
}
