//! Exact static Flash (`.rodata`), deterministic Stack RAM, and WCET FLOP analysis (`wcet`).
//!
//! # Architectural Boundary
//! Computes exact compile-time footprint and provably sound worst-case execution bounds for a
//! prepared static flat-BVH explicit controller prior to C99 code emission. Every byte count
//! mirrors the exact `static const` C99 tables emitted by [`crate::emit`], with `0 B` static
//! `.data`/`.bss` RAM.

use crate::{CodegenBoundaryPolicy, CodegenError, CodegenIndexMode, ScalarType};

/// Fixed BVH traversal stack capacity emitted in C99 (`uint32_t stack[64]`).
pub const BVH_STACK_CAP: usize = 64;

/// Maximum static OHDD traversal depth allowed for freestanding C99 emission.
pub const OHDD_MAX_DEPTH_LIMIT: usize = 63;

/// Maximum static OHDD alternate dual-branch leaves allowed for freestanding C99 emission.
pub const OHDD_MAX_DUAL_BRANCHES_LIMIT: usize = 32;

/// Platform-independent size in bytes of the emitted `<prefix>_meta_t` struct.
///
/// Layout: `2 x uint64_t` (16 B) + `10 x uint32_t` (40 B) + `scalar_t tol` (8 B for `double`,
/// or 4 B `float` + 4 B explicit `uint32_t reserved`) = exact `64` bytes on 32-bit and 64-bit ABIs.
pub const META_STRUCT_BYTES: usize = 64;

/// Conservative non-array call-frame overhead (saved registers, local loop counters, scalars, EFT temps).
const FRAME_OVERHEAD_BYTES: usize = 384;

/// Maximum node/leaf table count fitting in the 31-bit OHDD index field (`bit 31` is `OHDD_LEAF_BIT`).
pub const OHDD_MAX_INDEX_COUNT: usize = 1usize << 31;

#[inline]
fn check_u32_range(val: usize, field: &'static str) -> Result<(), CodegenError> {
    if u32::try_from(val).is_err() {
        return Err(CodegenError::InvalidDimensions(format!(
            "{field} ({val}) exceeds uint32_t range"
        )));
    }
    Ok(())
}

/// Static embedded memory footprint and worst-case execution time (WCET) metrics.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WcetReport {
    /// Active point-location index backend (`FastBst`, `Bvh`, or `TondelOhdd`).
    pub index_mode: CodegenIndexMode,
    /// Total static Flash footprint in bytes (domain tables + metadata + index + halfspaces + laws).
    ///
    /// In table-driven modes (`Bvh`, `TondelOhdd`, and table-driven `FastBst`), this is the exact
    /// `.rodata` byte count. In inlined `FastBst` (`fast_bst_is_inlined == true`), `flash_bytes_ohdd`
    /// and `flash_bytes_total` include a conservative `.text` + literal-pool Flash estimate for the
    /// branch-compiled inline decision DAG so reported Flash reflects real ROM usage.
    pub flash_bytes_total: usize,
    /// Static `.rodata` bytes for BVH nodes, BVH bounds, leaf order, leaf bounds, and isolation bitset (`0` in OHDD/FastBst mode).
    pub flash_bytes_bvh: usize,
    /// Static Flash bytes for OHDD/FastBst index: exact `.rodata` tables in `TondelOhdd` and
    /// table-driven `FastBst`, or conservative `.text` + literal-pool estimate plus mapping tables
    /// in inlined `FastBst` (`0` in BVH mode).
    pub flash_bytes_ohdd: usize,
    /// Static `.rodata` bytes for CSR halfspace offsets, normalized normals `a_hat`, and RHS `b_hat`.
    pub flash_bytes_halfspaces: usize,
    /// Static `.rodata` bytes for affine control laws (plus optional clip tables when `n_out > 16`).
    pub flash_bytes_laws: usize,
    /// Conservative deterministic stack usage estimate in bytes.
    pub stack_bytes_est: usize,
    /// Maximum depth of the static flat BVH tree (root depth = 1; `0` in OHDD/FastBst mode).
    pub max_bvh_depth: usize,
    /// Maximum depth (longest root-to-leaf path) of the OHDD or FastBst DAG (`0` in BVH mode or single-leaf).
    pub ohdd_max_depth: usize,
    /// Number of internal nodes in the OHDD or FastBst DAG (`0` in BVH mode).
    pub ohdd_n_internal: usize,
    /// Number of distinct leaves in the OHDD or unique laws in FastBst (`0` in BVH mode).
    pub ohdd_n_leaves: usize,
    /// Number of unique split hyperplanes in the OHDD or FastBst dictionary (`0` in BVH mode).
    pub ohdd_n_planes: usize,
    /// Maximum critical regions inside any single OHDD leaf (`1` in FastBst mode, `0` in BVH mode).
    pub ohdd_max_leaf_regions: usize,
    /// Maximum total halfspaces across regions in any single OHDD leaf (`0` in BVH/FastBst mode).
    pub ohdd_max_leaf_halfspaces: usize,
    /// Configured maximum alternate dual-branch leaves (`0` for strict zero-backtrack / FastBst).
    pub ohdd_max_dual_branches: usize,
    /// Total DAG internal + leaf merges achieved during OHDD or FastBst construction.
    pub ohdd_dag_merges: usize,
    /// Provably sound static upper bound on halfspace dot products evaluated in a single query.
    pub worst_case_halfspace_dots: usize,
    /// Provably sound static upper bound on floating-point arithmetic FLOPs (`+`, `-`, `*`) per query.
    pub worst_case_flops: usize,
    /// Number of critical regions in the explicit partition.
    pub n_regions: usize,
    /// Number of flat BVH nodes (internal + leaf; `0` in OHDD/FastBst mode).
    pub n_bvh_nodes: usize,
    /// Total number of region halfspaces across all critical regions.
    pub n_halfspaces: usize,
    /// Number of emitted output coordinates (`n_out`, either full `n` or `output_indices.len()`).
    pub n_out: usize,
    /// Number of unique projected affine control laws in [`CodegenIndexMode::FastBst`] (`0` otherwise).
    pub fast_bst_n_unique_laws: usize,
    /// True when [`CodegenIndexMode::FastBst`] emitted direct branch-compiled inline C99 code (`false` otherwise).
    pub fast_bst_is_inlined: bool,
    /// Number of constant/saturated regions pruned by verified `clip_prune_saturated` (`0` otherwise).
    pub fast_bst_pruned_saturated: usize,
}

/// Static embedded layout sizing flags passed from prepared tables into [`WcetReport`].
#[derive(Copy, Clone, Debug)]
pub(crate) struct BvhWcetLayout {
    pub bvh_idx_u16: bool,
    pub hs_off_u16: bool,
    pub hs_payload_bytes: usize,
    pub provably_finite_dots: bool,
    pub storage_scalar: ScalarType,
    pub boundary_policy: CodegenBoundaryPolicy,
    pub extra_domain_bytes: usize,
    pub extra_clip_bytes: usize,
}

/// Static embedded layout sizing flags for [`CodegenIndexMode::TondelOhdd`].
#[derive(Copy, Clone, Debug)]
pub(crate) struct OhddWcetLayout {
    pub node_idx_u16: bool,
    pub leaf_off_u16: bool,
    pub leaf_reg_u16: bool,
    pub hs_off_u16: bool,
    pub hs_indexed: bool,
    pub hs_extra_planes: usize,
    pub hs_emitted_count: usize,
    pub hs_ref_u16: bool,
    pub emit_region_mid: bool,
    pub provably_finite_dots: bool,
    pub storage_scalar: ScalarType,
    pub boundary_policy: CodegenBoundaryPolicy,
    pub extra_domain_bytes: usize,
    pub extra_clip_bytes: usize,
}

/// Static embedded layout sizing flags for [`CodegenIndexMode::FastBst`].
#[derive(Copy, Clone, Debug)]
pub(crate) struct FastBstWcetLayout {
    pub is_inlined: bool,
    pub node_idx_u16: bool,
    pub law_rep_u16: bool,
    pub reg_to_law_u16: bool,
    pub storage_scalar: ScalarType,
    pub n_domain_vecs: usize,
    pub n_all_laws: usize,
    pub n_active_laws: usize,
    pub pruned_saturated: usize,
    pub extra_clip_bytes: usize,
    pub stack_work_vec: bool,
    /// Conservative `.text` + literal-pool Flash estimate when `is_inlined == true` (`0` in table mode).
    pub inlined_code_bytes_est: usize,
}

impl WcetReport {
    /// Compute exact Flash breakdown, deterministic stack estimate, and sound WCET FLOP counts.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn compute(
        p: usize,
        n_out: usize,
        n_regions: usize,
        n_bvh_nodes: usize,
        n_halfspaces: usize,
        max_bvh_depth: usize,
        worst_case_halfspace_dots: usize,
        worst_case_stabbing_regions: usize,
        n_overlap_internal_nodes: usize,
        scalar: ScalarType,
        layout: BvhWcetLayout,
    ) -> Result<Self, CodegenError> {
        let s = scalar.size_bytes();
        let st = layout.storage_scalar.size_bytes();
        let checked_mul = |a: usize, b: usize, ctx: &'static str| -> Result<usize, CodegenError> {
            a.checked_mul(b)
                .ok_or_else(|| CodegenError::InvalidDimensions(format!("{ctx} overflow")))
        };
        let checked_add = |a: usize, b: usize, ctx: &'static str| -> Result<usize, CodegenError> {
            a.checked_add(b)
                .ok_or_else(|| CodegenError::InvalidDimensions(format!("{ctx} overflow")))
        };

        // Domain & normalization tables: dom_lo_pad[p], dom_hi_pad[p], theta_center[p], theta_inv_scale[p], meta (+ optional exact dom_lo/dom_hi).
        let p_bytes = checked_mul(p, s, "domain vector bytes")?;
        let p_store_bytes = checked_mul(p, st, "table vector bytes")?;
        let domain_vec_bytes = checked_mul(4, p_bytes, "domain tables bytes")?;
        let flash_bytes_domain = checked_add(
            checked_add(domain_vec_bytes, META_STRUCT_BYTES, "domain flash")?,
            layout.extra_domain_bytes,
            "extra domain flash",
        )?;

        // BVH tables:
        // - bvh_nodes[n_bvh_nodes] : 2 x (uint16_t = 4 B or uint32_t = 8 B)
        // - bvh_bounds[n_bvh_nodes * 2 * p] : storage_scalar
        // - bvh_order[n_regions] + reg_to_pos[n_regions] : 2 x (uint16_t = 2 B or uint32_t = 4 B)
        // - leaf_bounds[n_regions * 2 * p] : storage_scalar
        // - region_isolated[(n_regions + 7) / 8] : uint8_t
        let two_p_s = checked_mul(2, p_store_bytes, "aabb stride bytes")?;
        let node_b = if layout.bvh_idx_u16 { 4usize } else { 8usize };
        let order_pair_b = if layout.bvh_idx_u16 { 4usize } else { 8usize };
        let bvh_nodes_bytes = checked_mul(n_bvh_nodes, node_b, "bvh_nodes bytes")?;
        let bvh_bounds_bytes = checked_mul(n_bvh_nodes, two_p_s, "bvh_bounds bytes")?;
        let bvh_order_bytes = checked_mul(n_regions, order_pair_b, "bvh_order + reg_to_pos bytes")?;
        let leaf_bounds_bytes = checked_mul(n_regions, two_p_s, "leaf_bounds bytes")?;
        let iso_bytes = n_regions.div_ceil(8).max(1);
        let flash_bytes_bvh = checked_add(
            checked_add(bvh_nodes_bytes, bvh_bounds_bytes, "bvh flash")?,
            checked_add(
                checked_add(bvh_order_bytes, leaf_bounds_bytes, "leaf flash")?,
                iso_bytes,
                "iso flash",
            )?,
            "total bvh flash",
        )?;

        // Halfspace tables:
        // - hs_offsets[n_regions + 1] : uint16_t (2 B) or uint32_t (4 B)
        // - payload: deduplicated planes + hs_refs (Indexed) OR flat a_hat + b_hat (Flat)
        let hs_slots = n_halfspaces.max(1);
        let hs_off_elem = if layout.hs_off_u16 { 2usize } else { 4usize };
        let hs_offsets_bytes = checked_mul(
            checked_add(n_regions, 1, "hs_offsets len")?,
            hs_off_elem,
            "hs_offsets bytes",
        )?;
        let flash_bytes_halfspaces =
            checked_add(hs_offsets_bytes, layout.hs_payload_bytes, "halfspace flash")?;

        // Affine law tables (interleaved `[f_0..f_{p-1}, g]`):
        // - laws[n_regions * n_out * (p + 1)] : storage_scalar
        let nr_nout = checked_mul(n_regions, n_out, "n_regions * n_out")?;
        let f_hat_bytes = checked_mul(nr_nout, p_store_bytes, "f_hat bytes")?;
        let g_hat_bytes = checked_mul(nr_nout, st, "g_hat bytes")?;
        let flash_bytes_laws = checked_add(
            checked_add(f_hat_bytes, g_hat_bytes, "laws flash")?,
            layout.extra_clip_bytes,
            "clip flash",
        )?;

        let flash_bytes_total = checked_add(
            checked_add(flash_bytes_domain, flash_bytes_bvh, "flash total 1")?,
            checked_add(flash_bytes_halfspaces, flash_bytes_laws, "flash total 2")?,
            "flash total",
        )?;

        // Deterministic stack estimate: uint32_t stack[64] (256 B) + t_hat[p] (p * s) + local frame, aligned to 16 B.
        let raw_stack = checked_add(
            checked_add(BVH_STACK_CAP * 4, p_bytes, "stack arrays")?,
            FRAME_OVERHEAD_BYTES,
            "stack frame",
        )?;
        let stack_bytes_est = raw_stack.div_ceil(16) * 16;

        // Provably sound worst-case arithmetic FLOPs per `<prefix>_eval`.
        let two_p = checked_mul(2, p, "2 * p")?;
        let norm_mult = if layout.boundary_policy == CodegenBoundaryPolicy::Strict {
            3usize
        } else {
            4usize
        };
        let norm_flops = checked_mul(norm_mult, p, "norm + finiteness flops")?;
        let shift_flops = checked_mul(4, p, "midpoint shift flops")?;
        let ten_p = checked_mul(10, p, "10 * p dist2 flops")?;
        let bvh_dist2_flops = checked_mul(n_overlap_internal_nodes, ten_p, "bvh dist2 flops")?;
        // Per halfspace: `(2*p - 1)` dot + `1` RHS sub + (`1` finiteness sub if !provably_finite)
        // (sign-bit negation `-v` on flipped indexed halfspaces is a 0-FLOP bit flip).
        let dot_flops = two_p.saturating_sub(1);
        let hs_extra = 1usize + usize::from(!layout.provably_finite_dots);
        let hs_per_dot = checked_add(dot_flops, hs_extra, "hs flops per dot")?;
        let hs_flops = checked_mul(worst_case_halfspace_dots, hs_per_dot, "halfspace flops")?;
        // Under `Extrapolate`, a Pass-1 miss triggers a Pass-2 nearest-AABB + unbounded
        // minimum-violation BVH walk bounded by all nodes and all region halfspaces.
        let (total_worst_hs_dots, extrap_flops) =
            if layout.boundary_policy == CodegenBoundaryPolicy::Extrapolate {
                let extra_dots = n_halfspaces;
                let total_dots =
                    checked_add(worst_case_halfspace_dots, extra_dots, "bvh extrap hs dots")?;
                let box_per_node = checked_add(checked_mul(6, p, "6 * p")?, 2, "6*p + 2")?;
                let box_per_leaf = checked_add(checked_mul(3, p, "3 * p")?, 1, "3*p + 1")?;
                let extrap_box_flops = checked_add(
                    checked_mul(n_bvh_nodes, box_per_node, "bvh extrap node box flops")?,
                    checked_mul(n_regions, box_per_leaf, "bvh extrap leaf box flops")?,
                    "bvh extrap box flops",
                )?;
                let extrap_hs_per_dot = checked_add(dot_flops, 2, "extrap hs flops per dot")?;
                let extrap_hs_flops =
                    checked_mul(extra_dots, extrap_hs_per_dot, "bvh extrap hs flops")?;
                (
                    total_dots,
                    checked_add(extrap_box_flops, extrap_hs_flops, "bvh extrap flops")?,
                )
            } else {
                (worst_case_halfspace_dots, 0usize)
            };
        let tie_flops = checked_mul(
            worst_case_stabbing_regions.saturating_sub(1),
            2,
            "tie-break flops",
        )?;
        let law_per_out = match scalar {
            ScalarType::F64 => checked_add(
                checked_mul(32, p, "32 * p f64 eft law flops")?,
                5,
                "f64 eft law flops",
            )?,
            ScalarType::F32 => checked_add(two_p, 1, "f32 law + finiteness flops")?,
        };
        let law_flops = checked_mul(n_out, law_per_out, "law flops")?;
        let worst_case_flops = checked_add(
            checked_add(
                checked_add(norm_flops, shift_flops, "norm + shift flops")?,
                bvh_dist2_flops,
                "norm + shift + dist2 flops",
            )?,
            checked_add(
                checked_add(
                    checked_add(hs_flops, extrap_flops, "hs + extrap flops")?,
                    tie_flops,
                    "hs + extrap + tie flops",
                )?,
                law_flops,
                "hs + extrap + tie + law flops",
            )?,
            "worst_case_flops",
        )?;

        check_u32_range(p, "n_params")?;
        check_u32_range(n_out, "n_out")?;
        check_u32_range(n_regions, "n_regions")?;
        check_u32_range(n_bvh_nodes, "n_bvh_nodes")?;
        check_u32_range(n_halfspaces, "n_halfspaces")?;
        check_u32_range(max_bvh_depth, "max_bvh_depth")?;
        check_u32_range(stack_bytes_est, "stack_bytes_est")?;
        check_u32_range(total_worst_hs_dots, "worst_case_halfspace_dots")?;
        // 32-bit `size_t` safety: verify every emitted flat array length and total Flash bytes fit in uint32_t.
        check_u32_range(
            checked_mul(n_bvh_nodes, two_p, "bvh_bounds elems")?,
            "bvh_bounds_elems",
        )?;
        check_u32_range(
            checked_mul(n_regions, two_p, "leaf_bounds elems")?,
            "leaf_bounds_elems",
        )?;
        check_u32_range(checked_mul(hs_slots, p, "a_hat elems")?, "a_hat_elems")?;
        check_u32_range(
            checked_mul(nr_nout, checked_add(p, 1, "p + 1")?, "laws elems")?,
            "laws_elems",
        )?;
        check_u32_range(
            checked_add(n_regions, 1, "hs_offsets len")?,
            "hs_offsets_len",
        )?;
        check_u32_range(flash_bytes_total, "flash_bytes_total")?;

        Ok(Self {
            index_mode: CodegenIndexMode::Bvh,
            flash_bytes_total,
            flash_bytes_bvh,
            flash_bytes_ohdd: 0,
            flash_bytes_halfspaces,
            flash_bytes_laws,
            stack_bytes_est,
            max_bvh_depth,
            ohdd_max_depth: 0,
            ohdd_n_internal: 0,
            ohdd_n_leaves: 0,
            ohdd_n_planes: 0,
            ohdd_max_leaf_regions: 0,
            ohdd_max_leaf_halfspaces: 0,
            ohdd_max_dual_branches: 0,
            ohdd_dag_merges: 0,
            worst_case_halfspace_dots: total_worst_hs_dots,
            worst_case_flops,
            n_regions,
            n_bvh_nodes,
            n_halfspaces,
            n_out,
            fast_bst_n_unique_laws: 0,
            fast_bst_is_inlined: false,
            fast_bst_pruned_saturated: 0,
        })
    }

    /// Compute exact Flash breakdown, deterministic stack estimate, and strict hard real-time
    /// WCET FLOP counts for [`CodegenIndexMode::TondelOhdd`].
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn compute_ohdd(
        p: usize,
        n_out: usize,
        n_regions: usize,
        n_halfspaces: usize,
        ohdd_n_internal: usize,
        ohdd_n_leaves: usize,
        ohdd_n_planes: usize,
        ohdd_total_leaf_refs: usize,
        ohdd_max_depth: usize,
        ohdd_max_leaf_regions: usize,
        ohdd_max_leaf_halfspaces: usize,
        ohdd_max_dual_branches: usize,
        ohdd_dag_merges: usize,
        scalar: ScalarType,
    ) -> Result<Self, CodegenError> {
        let layout = OhddWcetLayout {
            node_idx_u16: false,
            leaf_off_u16: false,
            leaf_reg_u16: false,
            hs_off_u16: false,
            hs_indexed: false,
            hs_extra_planes: 0,
            hs_emitted_count: n_halfspaces,
            hs_ref_u16: false,
            emit_region_mid: true,
            provably_finite_dots: false,
            storage_scalar: scalar,
            boundary_policy: CodegenBoundaryPolicy::Strict,
            extra_domain_bytes: 0,
            extra_clip_bytes: 0,
        };
        Self::compute_ohdd_with_visits(
            p,
            n_out,
            n_regions,
            n_halfspaces,
            ohdd_n_internal,
            ohdd_n_leaves,
            ohdd_n_planes,
            ohdd_total_leaf_refs,
            ohdd_max_depth,
            ohdd_max_leaf_regions,
            ohdd_max_leaf_halfspaces,
            ohdd_max_dual_branches,
            ohdd_dag_merges,
            None,
            scalar,
            layout,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn compute_ohdd_with_visits(
        p: usize,
        n_out: usize,
        n_regions: usize,
        n_halfspaces: usize,
        ohdd_n_internal: usize,
        ohdd_n_leaves: usize,
        ohdd_n_planes: usize,
        ohdd_total_leaf_refs: usize,
        ohdd_max_depth: usize,
        ohdd_max_leaf_regions: usize,
        ohdd_max_leaf_halfspaces: usize,
        ohdd_max_dual_branches: usize,
        ohdd_dag_merges: usize,
        ohdd_max_visits_opt: Option<usize>,
        scalar: ScalarType,
        layout: OhddWcetLayout,
    ) -> Result<Self, CodegenError> {
        let s = scalar.size_bytes();
        let st = layout.storage_scalar.size_bytes();
        let checked_mul = |a: usize, b: usize, ctx: &'static str| -> Result<usize, CodegenError> {
            a.checked_mul(b)
                .ok_or_else(|| CodegenError::InvalidDimensions(format!("{ctx} overflow")))
        };
        let checked_add = |a: usize, b: usize, ctx: &'static str| -> Result<usize, CodegenError> {
            a.checked_add(b)
                .ok_or_else(|| CodegenError::InvalidDimensions(format!("{ctx} overflow")))
        };

        // Domain & normalization tables: dom_lo_pad[p], dom_hi_pad[p], theta_center[p], theta_inv_scale[p], meta.
        let p_bytes = checked_mul(p, s, "domain vector bytes")?;
        let p_store_bytes = checked_mul(p, st, "table vector bytes")?;
        let plane_row_bytes = checked_mul(checked_add(p, 1, "p + 1")?, st, "plane row bytes")?;
        let domain_vec_bytes = checked_mul(4, p_bytes, "domain tables bytes")?;
        let flash_bytes_domain = checked_add(
            checked_add(domain_vec_bytes, META_STRUCT_BYTES, "domain flash")?,
            layout.extra_domain_bytes,
            "extra domain flash",
        )?;

        // OHDD tables:
        // - If ohdd_n_internal > 0:
        //   * ohdd_nodes[ohdd_n_internal] : 6 B (uint16_t) or 12 B (uint32_t)
        //   * ohdd split planes share in unified `planes` table: ohdd_n_planes * (p + 1) * st
        // - Always:
        //   * ohdd_leaf_offs[ohdd_n_leaves + 1] : 2 B (uint16_t) or 4 B (uint32_t)
        //   * ohdd_leaf_regs[ohdd_total_leaf_refs] : 2 B (uint16_t) or 4 B (uint32_t)
        //   * region_mid[n_regions * p] : storage_scalar (ONLY when `emit_region_mid == true`)
        //   * region_isolated[(n_regions + 7) / 8] : uint8_t
        let internal_and_planes_bytes = if ohdd_n_internal > 0 {
            let node_b = if layout.node_idx_u16 { 6usize } else { 12usize };
            let nodes_b = checked_mul(ohdd_n_internal, node_b, "ohdd_nodes bytes")?;
            let planes_b = checked_mul(ohdd_n_planes, plane_row_bytes, "ohdd planes bytes")?;
            checked_add(nodes_b, planes_b, "ohdd internal + planes bytes")?
        } else {
            0
        };
        let leaf_off_elem = if layout.leaf_off_u16 { 2usize } else { 4usize };
        let leaves_bytes = checked_mul(
            checked_add(ohdd_n_leaves, 1, "ohdd_leaf_offs len")?,
            leaf_off_elem,
            "ohdd_leaf_offs bytes",
        )?;
        let leaf_reg_elem = if layout.leaf_reg_u16 { 2usize } else { 4usize };
        let leaf_regs_bytes =
            checked_mul(ohdd_total_leaf_refs, leaf_reg_elem, "ohdd_leaf_regs bytes")?;
        let region_mid_bytes = if layout.emit_region_mid {
            checked_mul(n_regions, p_store_bytes, "region_mid bytes")?
        } else {
            0
        };
        let iso_bytes = n_regions.div_ceil(8).max(1);
        let flash_bytes_ohdd = checked_add(
            checked_add(internal_and_planes_bytes, leaves_bytes, "ohdd flash 1")?,
            checked_add(
                checked_add(leaf_regs_bytes, region_mid_bytes, "ohdd flash 2")?,
                iso_bytes,
                "ohdd iso flash",
            )?,
            "total ohdd flash",
        )?;

        // Halfspace tables:
        let hs_off_elem = if layout.hs_off_u16 { 2usize } else { 4usize };
        let hs_offsets_bytes = checked_mul(
            checked_add(n_regions, 1, "hs_offsets len")?,
            hs_off_elem,
            "hs_offsets bytes",
        )?;
        let hs_slots = layout.hs_emitted_count.max(1);
        let hs_payload_bytes = if layout.hs_indexed {
            let extra_planes_b = checked_mul(
                layout.hs_extra_planes,
                plane_row_bytes,
                "hs extra planes bytes",
            )?;
            let ref_elem = if layout.hs_ref_u16 { 2usize } else { 4usize };
            let refs_b = checked_mul(hs_slots, ref_elem, "hs_refs bytes")?;
            checked_add(extra_planes_b, refs_b, "indexed halfspace payload bytes")?
        } else {
            checked_mul(hs_slots, plane_row_bytes, "flat halfspace payload bytes")?
        };
        let flash_bytes_halfspaces =
            checked_add(hs_offsets_bytes, hs_payload_bytes, "halfspace flash")?;

        // Affine law tables (interleaved `[f_0..f_{p-1}, g]`):
        let nr_nout = checked_mul(n_regions, n_out, "n_regions * n_out")?;
        let f_hat_bytes = checked_mul(nr_nout, p_store_bytes, "f_hat bytes")?;
        let g_hat_bytes = checked_mul(nr_nout, st, "g_hat bytes")?;
        let flash_bytes_laws = checked_add(
            checked_add(f_hat_bytes, g_hat_bytes, "laws flash")?,
            layout.extra_clip_bytes,
            "clip flash",
        )?;

        let flash_bytes_total = checked_add(
            checked_add(flash_bytes_domain, flash_bytes_ohdd, "flash total 1")?,
            checked_add(flash_bytes_halfspaces, flash_bytes_laws, "flash total 2")?,
            "flash total",
        )?;

        // Deterministic stack estimate:
        // - Strict zero-backtrack (`ohdd_max_dual_branches == 0`): ZERO traversal stack array!
        // - Bounded dual-branch (`ohdd_max_dual_branches > 0`): fixed `alt_stack[depth+1]` + `visited[1+dual]`.
        let dual_stack_bytes = if ohdd_max_dual_branches > 0 && ohdd_max_depth > 0 {
            let alt_cap = checked_add(ohdd_max_depth, 1, "ohdd alt stack cap")?;
            let vis_cap = checked_add(ohdd_max_dual_branches, 1, "ohdd visited cap")?;
            checked_mul(
                checked_add(alt_cap, vis_cap, "ohdd dual stack elems")?,
                4,
                "ohdd dual stack bytes",
            )?
        } else {
            0
        };
        // Conservative call-chain overhead for Tondel OHDD (`_eval` -> `_locate_normalized` ->
        // `_scan_ohdd_leaf` -> `_check_region_leaf`, safe even under `-O0`).
        const TONDEL_FRAME_OVERHEAD_BYTES: usize = FRAME_OVERHEAD_BYTES + 128;
        let raw_stack = checked_add(
            checked_add(dual_stack_bytes, p_bytes, "stack arrays")?,
            TONDEL_FRAME_OVERHEAD_BYTES,
            "stack frame",
        )?;
        let stack_bytes_est = raw_stack.div_ceil(16) * 16;

        // Provably sound strict worst-case FLOPs per `<prefix>_eval`.
        let n_paths = if ohdd_max_depth > 0 {
            checked_add(1, ohdd_max_dual_branches, "ohdd paths")?
        } else {
            1
        };
        let trav_paths = if ohdd_max_depth == 0 {
            1
        } else if let Some(v) = ohdd_max_visits_opt {
            v.max(n_paths)
        } else if ohdd_dag_merges > 0 && ohdd_max_dual_branches > 0 {
            checked_mul(
                checked_mul(
                    n_paths,
                    checked_add(ohdd_max_depth, 1, "ohdd depth + 1")?,
                    "ohdd dag visits",
                )?,
                4,
                "ohdd dag visits cap",
            )?
        } else {
            n_paths
        };
        let two_p = checked_mul(2, p, "2 * p")?;
        let norm_mult = if layout.boundary_policy == CodegenBoundaryPolicy::Strict {
            3usize
        } else {
            4usize
        };
        let norm_flops = checked_mul(norm_mult, p, "norm + finiteness flops")?;
        let shift_flops = if layout.emit_region_mid { p } else { 0 };
        let trav_extra = if ohdd_max_dual_branches == 0 {
            if layout.provably_finite_dots {
                0usize // branchless `dot <= pl[p]`!
            } else {
                2usize // `s = dot - b` + finiteness sub
            }
        } else if layout.provably_finite_dots {
            2usize // `s = dot - b` + `s_abs = -s`
        } else {
            3usize // `s = dot - b` + finiteness sub + `s_abs = -s`
        };
        let dot_flops = two_p.saturating_sub(1);
        let trav_dot_cost = checked_add(dot_flops, trav_extra, "ohdd traversal dot cost")?;
        let hs_extra = 1usize + usize::from(!layout.provably_finite_dots);
        let hs_dot_cost = checked_add(dot_flops, hs_extra, "ohdd hs dot cost")?;
        let trav_dots = checked_mul(trav_paths, ohdd_max_depth, "ohdd traversal dots")?;
        let trav_flops = checked_mul(trav_dots, trav_dot_cost, "ohdd traversal flops")?;
        let pass1_hs_dots = checked_mul(n_paths, ohdd_max_leaf_halfspaces, "ohdd worst hs dots")?;
        let pass1_hs_flops = checked_mul(pass1_hs_dots, hs_dot_cost, "ohdd hs flops")?;
        // Under `Extrapolate`, a Pass-1 miss rescans at most the `n_paths` visited leaves via
        // `s_scan_ohdd_leaf_extrap` + `s_leaf_violation_unbounded`.
        let (worst_case_halfspace_dots, hs_flops) = if layout.boundary_policy
            == CodegenBoundaryPolicy::Extrapolate
        {
            let extrap_dots = pass1_hs_dots;
            let extrap_dot_cost = checked_add(dot_flops, 2, "ohdd extrap hs dot cost")?;
            let extrap_flops = checked_mul(extrap_dots, extrap_dot_cost, "ohdd extrap hs flops")?;
            (
                checked_add(pass1_hs_dots, extrap_dots, "ohdd total hs dots")?,
                checked_add(pass1_hs_flops, extrap_flops, "ohdd total hs flops")?,
            )
        } else {
            (pass1_hs_dots, pass1_hs_flops)
        };
        let worst_leaf_regs = checked_mul(n_paths, ohdd_max_leaf_regions, "ohdd worst leaf regs")?;
        let tie_flops = checked_mul(worst_leaf_regs.saturating_sub(1), 2, "tie-break flops")?;
        let law_per_out = match scalar {
            ScalarType::F64 => checked_add(
                checked_mul(32, p, "32 * p f64 eft law flops")?,
                5,
                "f64 eft law flops",
            )?,
            ScalarType::F32 => checked_add(two_p, 1, "f32 law + finiteness flops")?,
        };
        let law_flops = checked_mul(n_out, law_per_out, "law flops")?;
        let worst_case_flops = checked_add(
            checked_add(
                checked_add(norm_flops, shift_flops, "norm + shift flops")?,
                trav_flops,
                "norm + shift + trav flops",
            )?,
            checked_add(
                checked_add(hs_flops, tie_flops, "hs + tie flops")?,
                law_flops,
                "hs + tie + law flops",
            )?,
            "worst_case_flops",
        )?;

        if ohdd_n_internal >= OHDD_MAX_INDEX_COUNT {
            return Err(CodegenError::InvalidDimensions(format!(
                "ohdd_n_internal ({ohdd_n_internal}) exceeds 31-bit index limit ({OHDD_MAX_INDEX_COUNT})"
            )));
        }
        if ohdd_n_leaves >= OHDD_MAX_INDEX_COUNT {
            return Err(CodegenError::InvalidDimensions(format!(
                "ohdd_n_leaves ({ohdd_n_leaves}) exceeds 31-bit index limit ({OHDD_MAX_INDEX_COUNT})"
            )));
        }
        let total_planes = checked_add(ohdd_n_planes, layout.hs_extra_planes, "total planes")?;
        check_u32_range(total_planes, "ohdd_total_planes")?;
        check_u32_range(ohdd_total_leaf_refs, "ohdd_total_leaf_refs")?;
        check_u32_range(p, "n_params")?;
        check_u32_range(n_out, "n_out")?;
        check_u32_range(n_regions, "n_regions")?;
        check_u32_range(n_halfspaces, "n_halfspaces")?;
        check_u32_range(stack_bytes_est, "stack_bytes_est")?;
        check_u32_range(worst_case_halfspace_dots, "worst_case_halfspace_dots")?;
        check_u32_range(
            checked_mul(total_planes, checked_add(p, 1, "p + 1")?, "planes elems")?,
            "planes_elems",
        )?;
        if layout.emit_region_mid {
            check_u32_range(
                checked_mul(n_regions, p, "region_mid elems")?,
                "region_mid_elems",
            )?;
        }
        check_u32_range(
            checked_mul(nr_nout, checked_add(p, 1, "p + 1")?, "laws elems")?,
            "laws_elems",
        )?;
        check_u32_range(
            checked_add(n_regions, 1, "hs_offsets len")?,
            "hs_offsets_len",
        )?;
        check_u32_range(flash_bytes_total, "flash_bytes_total")?;

        Ok(Self {
            index_mode: CodegenIndexMode::TondelOhdd,
            flash_bytes_total,
            flash_bytes_bvh: 0,
            flash_bytes_ohdd,
            flash_bytes_halfspaces,
            flash_bytes_laws,
            stack_bytes_est,
            max_bvh_depth: 0,
            ohdd_max_depth,
            ohdd_n_internal,
            ohdd_n_leaves,
            ohdd_n_planes,
            ohdd_max_leaf_regions,
            ohdd_max_leaf_halfspaces,
            ohdd_max_dual_branches,
            ohdd_dag_merges,
            worst_case_halfspace_dots,
            worst_case_flops,
            n_regions,
            n_bvh_nodes: 0,
            n_halfspaces,
            n_out,
            fast_bst_n_unique_laws: 0,
            fast_bst_is_inlined: false,
            fast_bst_pruned_saturated: 0,
        })
    }

    /// Compute exact static Flash, Stack, and WCET FLOP bounds for [`CodegenIndexMode::FastBst`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn compute_fast_bst(
        p: usize,
        n_out: usize,
        n_regions: usize,
        n_halfspaces: usize,
        n_nodes: usize,
        n_planes: usize,
        max_depth: usize,
        dag_merges: usize,
        worst_case_flops: usize,
        scalar: ScalarType,
        layout: FastBstWcetLayout,
    ) -> Result<Self, CodegenError> {
        let s = scalar.size_bytes();
        let st = layout.storage_scalar.size_bytes();
        let checked_mul = |a: usize, b: usize, ctx: &'static str| -> Result<usize, CodegenError> {
            a.checked_mul(b)
                .ok_or_else(|| CodegenError::InvalidDimensions(format!("{ctx} overflow")))
        };
        let checked_add = |a: usize, b: usize, ctx: &'static str| -> Result<usize, CodegenError> {
            a.checked_add(b)
                .ok_or_else(|| CodegenError::InvalidDimensions(format!("{ctx} overflow")))
        };

        let p_bytes = checked_mul(p, s, "domain vector bytes")?;
        let p_store_bytes = checked_mul(p, st, "table vector bytes")?;
        let plane_row_bytes = checked_mul(checked_add(p, 1, "p + 1")?, st, "plane row bytes")?;
        let domain_vec_bytes = checked_mul(layout.n_domain_vecs, p_bytes, "domain tables bytes")?;
        let flash_bytes_domain = checked_add(domain_vec_bytes, META_STRUCT_BYTES, "domain flash")?;

        // FastBst index Flash:
        // - Mode B (table-driven, n_nodes > 0): exact `.rodata` for nodes[n_nodes] + planes[n_planes * (p + 1)]
        // - Mode A (inlined): conservative `.text` + literal-pool estimate for branch-compiled inline DAG
        // - Always: law_rep_region[n_active_laws] + reg_to_law[n_regions]
        let table_index_bytes = if !layout.is_inlined && n_nodes > 0 {
            let node_b = if layout.node_idx_u16 { 6usize } else { 12usize };
            let nodes_b = checked_mul(n_nodes, node_b, "fast_bst nodes bytes")?;
            let planes_b = checked_mul(n_planes, plane_row_bytes, "fast_bst planes bytes")?;
            checked_add(nodes_b, planes_b, "fast_bst table index bytes")?
        } else if layout.is_inlined {
            layout.inlined_code_bytes_est
        } else {
            0
        };
        let rep_elem = if layout.law_rep_u16 { 2usize } else { 4usize };
        let law_rep_bytes = checked_mul(layout.n_active_laws.max(1), rep_elem, "law_rep bytes")?;
        let r2l_elem = if layout.reg_to_law_u16 {
            2usize
        } else {
            4usize
        };
        let reg_to_law_bytes = checked_mul(n_regions, r2l_elem, "reg_to_law bytes")?;
        let flash_bytes_ohdd = checked_add(
            table_index_bytes,
            checked_add(law_rep_bytes, reg_to_law_bytes, "fast_bst map bytes")?,
            "fast_bst total index flash",
        )?;

        // Unique laws table: `[n_all_laws * n_out * (p + 1)]` in `storage_scalar`.
        let nl_nout = checked_mul(layout.n_all_laws.max(1), n_out, "n_laws * n_out")?;
        let f_bytes = checked_mul(nl_nout, p_store_bytes, "unique_laws f bytes")?;
        let g_bytes = checked_mul(nl_nout, st, "unique_laws g bytes")?;
        let flash_bytes_laws = checked_add(
            checked_add(f_bytes, g_bytes, "unique_laws flash")?,
            layout.extra_clip_bytes,
            "clip flash",
        )?;

        let flash_bytes_total = checked_add(
            checked_add(flash_bytes_domain, flash_bytes_ohdd, "flash total 1")?,
            flash_bytes_laws,
            "flash total 2",
        )?;

        let work_stack = if layout.stack_work_vec { p_bytes } else { 0 };
        let raw_stack = checked_add(work_stack, FRAME_OVERHEAD_BYTES, "fast_bst stack")?;
        let stack_bytes_est = raw_stack.div_ceil(16) * 16;

        check_u32_range(p, "n_params")?;
        check_u32_range(n_out, "n_out")?;
        check_u32_range(n_regions, "n_regions")?;
        check_u32_range(n_halfspaces, "n_halfspaces")?;
        check_u32_range(
            checked_add(n_nodes, layout.n_active_laws, "fast_bst max child")?,
            "fast_bst_max_child",
        )?;
        check_u32_range(n_planes, "fast_bst_n_planes")?;
        check_u32_range(stack_bytes_est, "stack_bytes_est")?;
        check_u32_range(flash_bytes_total, "flash_bytes_total")?;
        if !layout.is_inlined && n_nodes > 0 {
            check_u32_range(
                checked_mul(n_planes, checked_add(p, 1, "p + 1")?, "fbst planes elems")?,
                "fbst_planes_elems",
            )?;
        }
        check_u32_range(
            checked_mul(nl_nout, checked_add(p, 1, "p + 1")?, "unique_laws elems")?,
            "unique_laws_elems",
        )?;

        Ok(Self {
            index_mode: CodegenIndexMode::FastBst,
            flash_bytes_total,
            flash_bytes_bvh: 0,
            flash_bytes_ohdd,
            flash_bytes_halfspaces: 0,
            flash_bytes_laws,
            stack_bytes_est,
            max_bvh_depth: 0,
            ohdd_max_depth: max_depth,
            ohdd_n_internal: n_nodes,
            ohdd_n_leaves: layout.n_active_laws,
            ohdd_n_planes: n_planes,
            ohdd_max_leaf_regions: 1,
            ohdd_max_leaf_halfspaces: 0,
            ohdd_max_dual_branches: 0,
            ohdd_dag_merges: dag_merges,
            worst_case_halfspace_dots: 0,
            worst_case_flops,
            n_regions,
            n_bvh_nodes: 0,
            n_halfspaces,
            n_out,
            fast_bst_n_unique_laws: layout.n_active_laws,
            fast_bst_is_inlined: layout.is_inlined,
            fast_bst_pruned_saturated: layout.pruned_saturated,
        })
    }
}
