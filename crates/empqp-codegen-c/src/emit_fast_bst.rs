//! Freestanding ISO C99/C++ emitter for [`CodegenIndexMode::FastBst`] and shared output clipping
//! helpers (`emit_fast_bst`).
//!
//! Emits two high-performance `FastBst` backends:
//! - **Mode A (Direct Inline Branch-Compiled DAG)**: `n_nodes <= inline_node_limit && p <= 16`.
//!   Zero loops, zero array-chasing, hardware FMA enabled, axis-aligned 0-FLOP comparisons,
//!   sparse unrolled dot products, constant/saturated 0-FLOP leaves, structured `if/else` for
//!   tree nodes + single-copy `goto` labels for shared DAG nodes.
//! - **Mode B (Compact Table-Driven DAG Loop)**: `n_nodes > inline_node_limit || p > 16`.
//!   Single cache-packed `{ plane_id, ch[2] }` struct (`6 B` or `12 B`), branchless child select,
//!   register-resident unrolled dot products for `p <= 8`, and optional mixed `f32` Flash storage.

use std::fmt::Write as _;

use crate::bvh::{OutputClipBounds, PreparedController};
use crate::emit::{emit_compact_idx_array, emit_store_array, emit_u8_array, format_scalar};
use crate::fast_bst::{FastBstPlane, PreparedFastBst};
use crate::wcet::META_STRUCT_BYTES;
use crate::{CodegenBoundaryPolicy, CodegenError, CodegenOptions, ScalarType};

/// Emit optional output-clipping static helpers `s_<prefix>_clip_out` and `s_<prefix>_clip_out_jac`
/// (and compact `.rodata` tables when `n_out > 16`).
pub(crate) fn emit_clip_helper(
    c: &mut String,
    prefix: &str,
    upper: &str,
    scalar: ScalarType,
    clip: &OutputClipBounds,
) -> Result<(), CodegenError> {
    let n_out = clip.min.len();
    let zero_lit = match scalar {
        ScalarType::F64 => "0.0",
        ScalarType::F32 => "0.0f",
    };
    if n_out <= 16 {
        let _ = writeln!(
            c,
            "static void s_{prefix}_clip_out({prefix}_scalar_t *const z_out)"
        );
        let _ = writeln!(c, "{{");
        for i in 0..n_out {
            if let Some(lo) = clip.min[i] {
                let lo_lit = format_scalar(lo, scalar, "output_clip_min")?;
                let _ = writeln!(c, "    if (z_out[{i}U] < {lo_lit}) {{");
                let _ = writeln!(c, "        z_out[{i}U] = {lo_lit};");
                let _ = writeln!(c, "    }}");
            }
            if let Some(hi) = clip.max[i] {
                let hi_lit = format_scalar(hi, scalar, "output_clip_max")?;
                let _ = writeln!(c, "    if (z_out[{i}U] > {hi_lit}) {{");
                let _ = writeln!(c, "        z_out[{i}U] = {hi_lit};");
                let _ = writeln!(c, "    }}");
            }
        }
        let _ = writeln!(c, "}}");
        let _ = writeln!(c);

        let _ = writeln!(
            c,
            "static void s_{prefix}_clip_out_jac({prefix}_scalar_t *const z_out, {prefix}_scalar_t *const fz_out)"
        );
        let _ = writeln!(c, "{{");
        for i in 0..n_out {
            if clip.min[i].is_none() && clip.max[i].is_none() {
                continue;
            }
            let _ = writeln!(c, "    {{");
            let _ = writeln!(c, "        uint32_t sat = 0U;");
            if let Some(lo) = clip.min[i] {
                let lo_lit = format_scalar(lo, scalar, "output_clip_min")?;
                let _ = writeln!(c, "        if (z_out[{i}U] < {lo_lit}) {{");
                let _ = writeln!(c, "            z_out[{i}U] = {lo_lit};");
                let _ = writeln!(c, "            sat = 1U;");
                let _ = writeln!(c, "        }}");
            }
            if let Some(hi) = clip.max[i] {
                let hi_lit = format_scalar(hi, scalar, "output_clip_max")?;
                let _ = writeln!(c, "        if (z_out[{i}U] > {hi_lit}) {{");
                let _ = writeln!(c, "            z_out[{i}U] = {hi_lit};");
                let _ = writeln!(c, "            sat = 1U;");
                let _ = writeln!(c, "        }}");
            }
            let _ = writeln!(c, "        if (sat != 0U) {{");
            let _ = writeln!(c, "            size_t j;");
            let _ = writeln!(c, "            for (j = 0U; j < {upper}_N_PARAMS; ++j) {{");
            let _ = writeln!(
                c,
                "                fz_out[({i}U * {upper}_N_PARAMS) + j] = {zero_lit};"
            );
            let _ = writeln!(c, "            }}");
            let _ = writeln!(c, "        }}");
            let _ = writeln!(c, "    }}");
        }
        let _ = writeln!(c, "}}");
        let _ = writeln!(c);
        return Ok(());
    }

    // Compact table + bitmask representation for `n_out > 16` (zero `INFINITY` literals!).
    let mask_bytes = n_out.div_ceil(8).max(1);
    let mut min_vals = vec![0.0_f64; n_out];
    let mut max_vals = vec![0.0_f64; n_out];
    let mut min_mask = vec![0u8; mask_bytes];
    let mut max_mask = vec![0u8; mask_bytes];
    for i in 0..n_out {
        if let Some(lo) = clip.min[i] {
            min_vals[i] = lo;
            min_mask[i >> 3] |= 1u8 << (i & 7);
        }
        if let Some(hi) = clip.max[i] {
            max_vals[i] = hi;
            max_mask[i >> 3] |= 1u8 << (i & 7);
        }
    }
    emit_store_array(
        c,
        &format!("s_{prefix}_clip_min"),
        &format!("{prefix}_scalar_t"),
        &min_vals,
        scalar,
        "output_clip_min",
    )?;
    emit_store_array(
        c,
        &format!("s_{prefix}_clip_max"),
        &format!("{prefix}_scalar_t"),
        &max_vals,
        scalar,
        "output_clip_max",
    )?;
    emit_u8_array(c, &format!("s_{prefix}_clip_min_mask"), &min_mask);
    emit_u8_array(c, &format!("s_{prefix}_clip_max_mask"), &max_mask);

    let _ = writeln!(
        c,
        "static void s_{prefix}_clip_out({prefix}_scalar_t *const z_out)"
    );
    let _ = writeln!(c, "{{");
    let _ = writeln!(c, "    size_t i;");
    let _ = writeln!(c, "    for (i = 0U; i < {upper}_N_OUT; ++i) {{");
    let _ = writeln!(
        c,
        "        if ((((uint32_t)s_{prefix}_clip_min_mask[i >> 3U]) & (1U << (i & 7U))) != 0U) {{"
    );
    let _ = writeln!(c, "            if (z_out[i] < s_{prefix}_clip_min[i]) {{");
    let _ = writeln!(c, "                z_out[i] = s_{prefix}_clip_min[i];");
    let _ = writeln!(c, "            }}");
    let _ = writeln!(c, "        }}");
    let _ = writeln!(
        c,
        "        if ((((uint32_t)s_{prefix}_clip_max_mask[i >> 3U]) & (1U << (i & 7U))) != 0U) {{"
    );
    let _ = writeln!(c, "            if (z_out[i] > s_{prefix}_clip_max[i]) {{");
    let _ = writeln!(c, "                z_out[i] = s_{prefix}_clip_max[i];");
    let _ = writeln!(c, "            }}");
    let _ = writeln!(c, "        }}");
    let _ = writeln!(c, "    }}");
    let _ = writeln!(c, "}}");
    let _ = writeln!(c);

    let _ = writeln!(
        c,
        "static void s_{prefix}_clip_out_jac({prefix}_scalar_t *const z_out, {prefix}_scalar_t *const fz_out)"
    );
    let _ = writeln!(c, "{{");
    let _ = writeln!(c, "    size_t i;");
    let _ = writeln!(c, "    for (i = 0U; i < {upper}_N_OUT; ++i) {{");
    let _ = writeln!(c, "        uint32_t sat = 0U;");
    let _ = writeln!(
        c,
        "        if ((((uint32_t)s_{prefix}_clip_min_mask[i >> 3U]) & (1U << (i & 7U))) != 0U) {{"
    );
    let _ = writeln!(c, "            if (z_out[i] < s_{prefix}_clip_min[i]) {{");
    let _ = writeln!(c, "                z_out[i] = s_{prefix}_clip_min[i];");
    let _ = writeln!(c, "                sat = 1U;");
    let _ = writeln!(c, "            }}");
    let _ = writeln!(c, "        }}");
    let _ = writeln!(
        c,
        "        if ((((uint32_t)s_{prefix}_clip_max_mask[i >> 3U]) & (1U << (i & 7U))) != 0U) {{"
    );
    let _ = writeln!(c, "            if (z_out[i] > s_{prefix}_clip_max[i]) {{");
    let _ = writeln!(c, "                z_out[i] = s_{prefix}_clip_max[i];");
    let _ = writeln!(c, "                sat = 1U;");
    let _ = writeln!(c, "            }}");
    let _ = writeln!(c, "        }}");
    let _ = writeln!(c, "        if (sat != 0U) {{");
    let _ = writeln!(c, "            size_t j;");
    let _ = writeln!(c, "            for (j = 0U; j < {upper}_N_PARAMS; ++j) {{");
    let _ = writeln!(
        c,
        "                fz_out[(i * {upper}_N_PARAMS) + j] = {zero_lit};"
    );
    let _ = writeln!(c, "            }}");
    let _ = writeln!(c, "        }}");
    let _ = writeln!(c, "    }}");
    let _ = writeln!(c, "}}");
    let _ = writeln!(c);
    Ok(())
}

/// Emit the complete C99/C++ implementation body for [`CodegenIndexMode::FastBst`].
pub(crate) fn emit_fast_bst_impl(
    c: &mut String,
    prep: &PreparedController,
    fbst: &PreparedFastBst,
    opts: &CodegenOptions,
    prefix: &str,
    upper: &str,
) -> Result<(), CodegenError> {
    let scalar = fbst.scalar;
    let storage = fbst.storage_scalar;
    let zero_lit = match scalar {
        ScalarType::F64 => "0.0",
        ScalarType::F32 => "0.0f",
    };
    let tol_lit = format_scalar(prep.tol, scalar, "tol")?;
    let w = &prep.wcet;
    let store_cast = if storage != scalar {
        format!("({prefix}_scalar_t)")
    } else {
        String::new()
    };

    // Node struct for Mode B table-driven DAG.
    if !fbst.is_inlined && !fbst.nodes.is_empty() {
        let idx_ty = if fbst.node_idx_u16 {
            "uint16_t"
        } else {
            "uint32_t"
        };
        let node_sz = if fbst.node_idx_u16 { 6usize } else { 12usize };
        let _ = writeln!(c, "typedef struct {{");
        let _ = writeln!(c, "    {idx_ty} plane_id;");
        let _ = writeln!(c, "    {idx_ty} ch[2U];");
        let _ = writeln!(c, "}} {prefix}_fbst_node_t;");
        let _ = writeln!(c);
        if opts.emit_static_asserts {
            let _ = writeln!(
                c,
                "typedef char {prefix}_sa_fbst_node_size[(sizeof({prefix}_fbst_node_t) == {node_sz}U) ? 1 : -1];"
            );
        }
    }
    if opts.emit_static_asserts {
        let _ = writeln!(
            c,
            "typedef char {prefix}_sa_meta_size[(sizeof({prefix}_meta_t) == {META_STRUCT_BYTES}U) ? 1 : -1];"
        );
        let _ = writeln!(c);
    }

    // Exported immutable metadata struct in `.rodata`.
    let _ = writeln!(c, "const {prefix}_meta_t {prefix}_meta = {{");
    let _ = writeln!(c, "    (uint64_t){}ULL,", w.flash_bytes_total);
    let _ = writeln!(c, "    (uint64_t){}ULL,", w.worst_case_flops);
    let _ = writeln!(c, "    (uint32_t){}U,", prep.p);
    let _ = writeln!(c, "    (uint32_t){}U,", prep.n_out);
    let _ = writeln!(c, "    (uint32_t){}U,", prep.n_full);
    let _ = writeln!(c, "    (uint32_t){}U,", w.n_regions);
    let _ = writeln!(c, "    (uint32_t){}U,", w.n_bvh_nodes);
    let _ = writeln!(c, "    (uint32_t){}U,", w.n_halfspaces);
    let _ = writeln!(c, "    (uint32_t){}U,", w.max_bvh_depth);
    let _ = writeln!(c, "    (uint32_t){}U,", scalar.bits());
    let _ = writeln!(c, "    (uint32_t){}U,", w.stack_bytes_est);
    let _ = writeln!(c, "    (uint32_t){}U,", w.worst_case_halfspace_dots);
    if scalar == ScalarType::F32 {
        let _ = writeln!(c, "    {tol_lit},");
        let _ = writeln!(c, "    0U");
    } else {
        let _ = writeln!(c, "    {tol_lit}");
    }
    let _ = writeln!(c, "}};");
    let _ = writeln!(c);

    // Emit only the domain/shift vectors required by boundary_policy and use_shift.
    let scalar_ty = format!("{prefix}_scalar_t");
    let store_ty = format!("{prefix}_store_t");
    match fbst.boundary_policy {
        CodegenBoundaryPolicy::ClampDomain => {
            emit_store_array(
                c,
                &format!("s_{prefix}_dom_lo"),
                &scalar_ty,
                &prep.dom_lo,
                scalar,
                "dom_lo",
            )?;
            emit_store_array(
                c,
                &format!("s_{prefix}_dom_hi"),
                &scalar_ty,
                &prep.dom_hi,
                scalar,
                "dom_hi",
            )?;
        }
        CodegenBoundaryPolicy::Extrapolate => {}
        CodegenBoundaryPolicy::Strict | CodegenBoundaryPolicy::Auto => {
            unreachable!("FastBst supports only Extrapolate and ClampDomain")
        }
    }
    if fbst.use_shift {
        emit_store_array(
            c,
            &format!("s_{prefix}_theta_shift"),
            &scalar_ty,
            &fbst.theta_shift,
            scalar,
            "theta_shift",
        )?;
    }

    // Mode B table-driven DAG arrays (`nodes` + `planes`).
    if !fbst.is_inlined && !fbst.nodes.is_empty() {
        let _ = writeln!(
            c,
            "static const {prefix}_fbst_node_t s_{prefix}_fbst_nodes[{}U] = {{",
            fbst.nodes.len()
        );
        for (i, nd) in fbst.nodes.iter().enumerate() {
            let comma = if i + 1 < fbst.nodes.len() { "," } else { "" };
            if i.is_multiple_of(3) {
                c.push_str("    ");
            }
            // ch[0] = right (`dot > b`), ch[1] = left (`dot <= b`) for branchless indexing!
            let _ = write!(
                c,
                "{{{}U, {{{}U, {}U}}}}{comma}",
                nd.plane_id, nd.right, nd.left
            );
            if i % 3 == 2 || i + 1 == fbst.nodes.len() {
                c.push('\n');
            } else {
                c.push(' ');
            }
        }
        let _ = writeln!(c, "}};");
        let _ = writeln!(c);

        emit_store_array(
            c,
            &format!("s_{prefix}_fbst_planes"),
            &store_ty,
            &fbst.planes_flat,
            storage,
            "fast_bst_planes",
        )?;
    }

    // Compact law <-> region mappings & deduplicated affine laws table.
    emit_compact_idx_array(
        c,
        &format!("s_{prefix}_law_rep_region"),
        &fbst.law_rep_region,
        fbst.law_rep_u16,
    );
    emit_compact_idx_array(
        c,
        &format!("s_{prefix}_reg_to_law"),
        &fbst.reg_to_law,
        fbst.reg_to_law_u16,
    );
    emit_store_array(
        c,
        &format!("s_{prefix}_unique_laws"),
        &store_ty,
        &fbst.unique_laws,
        storage,
        "unique_laws",
    )?;

    if let Some(ref clip) = prep.output_clip {
        emit_clip_helper(c, prefix, upper, scalar, clip)?;
    }

    // Helper: zero output buffer (no <string.h>).
    let _ = writeln!(
        c,
        "static void s_{prefix}_zero_vec({prefix}_scalar_t *const dst, size_t len)"
    );
    let _ = writeln!(c, "{{");
    let _ = writeln!(c, "    size_t idx;");
    let _ = writeln!(c, "    for (idx = 0U; idx < len; ++idx) {{");
    let _ = writeln!(c, "        dst[idx] = {zero_lit};");
    let _ = writeln!(c, "    }}");
    let _ = writeln!(c, "}}");
    let _ = writeln!(c);

    // Helper: zero-libm IEEE-754 finiteness check without `-Wfloat-equal` (`v - v` in [0, 0]).
    let _ = writeln!(
        c,
        "static inline uint32_t s_{prefix}_is_finite({prefix}_scalar_t v)"
    );
    let _ = writeln!(c, "{{");
    let _ = writeln!(c, "    const {prefix}_scalar_t d = v - v;");
    let _ = writeln!(
        c,
        "    return ((d >= {zero_lit}) && (d <= {zero_lit})) ? 1U : 0U;"
    );
    let _ = writeln!(c, "}}");
    let _ = writeln!(c);

    // Helper: zero-libm IEEE-754 finiteness check across vector.
    let _ = writeln!(
        c,
        "static uint32_t s_{prefix}_vec_all_finite(const {prefix}_scalar_t *const src, size_t len)"
    );
    let _ = writeln!(c, "{{");
    let _ = writeln!(c, "    size_t idx;");
    let _ = writeln!(c, "    for (idx = 0U; idx < len; ++idx) {{");
    let _ = writeln!(c, "        if (s_{prefix}_is_finite(src[idx]) == 0U) {{");
    let _ = writeln!(c, "            return 0U;");
    let _ = writeln!(c, "        }}");
    let _ = writeln!(c, "    }}");
    let _ = writeln!(c, "    return 1U;");
    let _ = writeln!(c, "}}");
    let _ = writeln!(c);

    // Helper: boundary domain clamp detection (only emitted when `ClampDomain`).
    if fbst.boundary_policy == CodegenBoundaryPolicy::ClampDomain {
        let _ = writeln!(
            c,
            "static uint32_t s_{prefix}_check_clamped(const {prefix}_scalar_t *const theta)"
        );
        let _ = writeln!(c, "{{");
        let _ = writeln!(c, "    size_t j;");
        let _ = writeln!(c, "    for (j = 0U; j < {upper}_N_PARAMS; ++j) {{");
        let _ = writeln!(c, "        const {prefix}_scalar_t tj = theta[j];");
        let _ = writeln!(
            c,
            "        if ((tj < s_{prefix}_dom_lo[j]) || (tj > s_{prefix}_dom_hi[j])) {{"
        );
        let _ = writeln!(c, "            return 1U;");
        let _ = writeln!(c, "        }}");
        let _ = writeln!(c, "    }}");
        let _ = writeln!(c, "    return 0U;");
        let _ = writeln!(c, "}}");
        let _ = writeln!(c);
    }

    // Core blazing-fast evaluator returning `law_id` + lightweight law-only locator (no `z_tmp`!).
    if fbst.is_inlined {
        emit_fast_bst_inline_core(c, prep, fbst, prefix, zero_lit)?;
        emit_fast_bst_inline_locate_law(c, prep, fbst, prefix, zero_lit)?;
    } else {
        emit_fast_bst_table_core(c, prep, fbst, prefix, upper, zero_lit, &store_cast)?;
        emit_fast_bst_table_locate_law(c, prep, fbst, prefix, upper, &store_cast)?;
    }

    // Public API: ultra-fast `<prefix>_eval_fast` (returns void; fails closed to 0.0 on NULL /
    // non-finite input / output overflow before applying any output_clip).
    let _ = writeln!(c, "void {prefix}_eval_fast(");
    let _ = writeln!(c, "    const {prefix}_scalar_t * EMPQP_CG_RESTRICT theta,");
    let _ = writeln!(c, "    {prefix}_scalar_t * EMPQP_CG_RESTRICT z_out)");
    let _ = writeln!(c, "{{");
    let _ = writeln!(c, "    if (z_out == NULL) {{");
    let _ = writeln!(c, "        return;");
    let _ = writeln!(c, "    }}");
    let _ = writeln!(
        c,
        "    if ((theta == NULL) || (s_{prefix}_vec_all_finite(theta, {upper}_N_PARAMS) == 0U)) {{"
    );
    let _ = writeln!(c, "        s_{prefix}_zero_vec(z_out, {upper}_N_OUT);");
    let _ = writeln!(c, "        return;");
    let _ = writeln!(c, "    }}");
    let _ = writeln!(c, "    (void)s_{prefix}_eval_core(theta, z_out);");
    let _ = writeln!(
        c,
        "    if (s_{prefix}_vec_all_finite(z_out, {upper}_N_OUT) == 0U) {{"
    );
    let _ = writeln!(c, "        s_{prefix}_zero_vec(z_out, {upper}_N_OUT);");
    let _ = writeln!(c, "        return;");
    let _ = writeln!(c, "    }}");
    if prep.output_clip.is_some() {
        let _ = writeln!(c, "    s_{prefix}_clip_out(z_out);");
    }
    let _ = writeln!(c, "}}");
    let _ = writeln!(c);

    // Public API: get_meta.
    let _ = writeln!(c, "const {prefix}_meta_t *{prefix}_get_meta(void)");
    let _ = writeln!(c, "{{");
    let _ = writeln!(c, "    return &{prefix}_meta;");
    let _ = writeln!(c, "}}");
    let _ = writeln!(c);

    // Public API: locate (lightweight law-id lookup with zero `z_tmp[N_OUT]` stack allocation!).
    let _ = writeln!(c, "empqp_cg_status_t {prefix}_locate(");
    let _ = writeln!(c, "    const {prefix}_scalar_t *theta,");
    let _ = writeln!(c, "    uint32_t *region_id_out)");
    let _ = writeln!(c, "{{");
    let _ = writeln!(c, "    uint32_t law_id;");
    if fbst.boundary_policy == CodegenBoundaryPolicy::ClampDomain {
        let _ = writeln!(c, "    uint32_t clamped;");
    }
    let _ = writeln!(c);
    let _ = writeln!(c, "    if ((theta == NULL) || (region_id_out == NULL)) {{");
    let _ = writeln!(c, "        if (region_id_out != NULL) {{");
    let _ = writeln!(c, "            *region_id_out = {upper}_REGION_NONE;");
    let _ = writeln!(c, "        }}");
    let _ = writeln!(c, "        return EMPQP_CG_ERR_NULL;");
    let _ = writeln!(c, "    }}");
    let _ = writeln!(
        c,
        "    if (s_{prefix}_vec_all_finite(theta, {upper}_N_PARAMS) == 0U) {{"
    );
    let _ = writeln!(c, "        *region_id_out = {upper}_REGION_NONE;");
    let _ = writeln!(c, "        return EMPQP_CG_OUT_OF_DOMAIN;");
    let _ = writeln!(c, "    }}");
    if fbst.boundary_policy == CodegenBoundaryPolicy::ClampDomain {
        let _ = writeln!(c, "    clamped = s_{prefix}_check_clamped(theta);");
    }
    let _ = writeln!(c, "    law_id = s_{prefix}_locate_law(theta);");
    let _ = writeln!(
        c,
        "    *region_id_out = (uint32_t)s_{prefix}_law_rep_region[law_id];"
    );
    if fbst.boundary_policy == CodegenBoundaryPolicy::ClampDomain {
        let _ = writeln!(
            c,
            "    return (clamped != 0U) ? EMPQP_CG_EXTRAPOLATED : EMPQP_CG_OK;"
        );
    } else {
        let _ = writeln!(c, "    return EMPQP_CG_OK;");
    }
    let _ = writeln!(c, "}}");
    let _ = writeln!(c);

    // Public API: eval.
    let _ = writeln!(c, "empqp_cg_status_t {prefix}_eval(");
    let _ = writeln!(c, "    const {prefix}_scalar_t *theta,");
    let _ = writeln!(c, "    {prefix}_scalar_t *z_out,");
    let _ = writeln!(c, "    uint32_t *region_id_out)");
    let _ = writeln!(c, "{{");
    let _ = writeln!(c, "    uint32_t law_id;");
    if fbst.boundary_policy == CodegenBoundaryPolicy::ClampDomain {
        let _ = writeln!(c, "    uint32_t clamped;");
    }
    let _ = writeln!(c);
    let _ = writeln!(c, "    if ((theta == NULL) || (z_out == NULL)) {{");
    let _ = writeln!(c, "        if (z_out != NULL) {{");
    let _ = writeln!(c, "            s_{prefix}_zero_vec(z_out, {upper}_N_OUT);");
    let _ = writeln!(c, "        }}");
    let _ = writeln!(c, "        if (region_id_out != NULL) {{");
    let _ = writeln!(c, "            *region_id_out = {upper}_REGION_NONE;");
    let _ = writeln!(c, "        }}");
    let _ = writeln!(c, "        return EMPQP_CG_ERR_NULL;");
    let _ = writeln!(c, "    }}");
    let _ = writeln!(
        c,
        "    if (s_{prefix}_vec_all_finite(theta, {upper}_N_PARAMS) == 0U) {{"
    );
    let _ = writeln!(c, "        s_{prefix}_zero_vec(z_out, {upper}_N_OUT);");
    let _ = writeln!(c, "        if (region_id_out != NULL) {{");
    let _ = writeln!(c, "            *region_id_out = {upper}_REGION_NONE;");
    let _ = writeln!(c, "        }}");
    let _ = writeln!(c, "        return EMPQP_CG_OUT_OF_DOMAIN;");
    let _ = writeln!(c, "    }}");
    if fbst.boundary_policy == CodegenBoundaryPolicy::ClampDomain {
        let _ = writeln!(c, "    clamped = s_{prefix}_check_clamped(theta);");
    }
    let _ = writeln!(c, "    law_id = s_{prefix}_eval_core(theta, z_out);");
    let _ = writeln!(
        c,
        "    if (s_{prefix}_vec_all_finite(z_out, {upper}_N_OUT) == 0U) {{"
    );
    let _ = writeln!(c, "        s_{prefix}_zero_vec(z_out, {upper}_N_OUT);");
    let _ = writeln!(c, "        if (region_id_out != NULL) {{");
    let _ = writeln!(c, "            *region_id_out = {upper}_REGION_NONE;");
    let _ = writeln!(c, "        }}");
    let _ = writeln!(c, "        return EMPQP_CG_OUT_OF_DOMAIN;");
    let _ = writeln!(c, "    }}");
    if prep.output_clip.is_some() {
        let _ = writeln!(c, "    s_{prefix}_clip_out(z_out);");
    }
    let _ = writeln!(c, "    if (region_id_out != NULL) {{");
    let _ = writeln!(
        c,
        "        *region_id_out = (uint32_t)s_{prefix}_law_rep_region[law_id];"
    );
    let _ = writeln!(c, "    }}");
    if fbst.boundary_policy == CodegenBoundaryPolicy::ClampDomain {
        let _ = writeln!(
            c,
            "    return (clamped != 0U) ? EMPQP_CG_EXTRAPOLATED : EMPQP_CG_OK;"
        );
    } else {
        let _ = writeln!(c, "    return EMPQP_CG_OK;");
    }
    let _ = writeln!(c, "}}");
    let _ = writeln!(c);

    // Public API: eval_with_jacobian (shares `s_{prefix}_eval_core` for 0-ULP parity with `_eval`,
    // checks finiteness BEFORE clipping, and zeros Jacobian rows on clip saturation & columns on ClampDomain!).
    let _ = writeln!(c, "empqp_cg_status_t {prefix}_eval_with_jacobian(");
    let _ = writeln!(c, "    const {prefix}_scalar_t *theta,");
    let _ = writeln!(c, "    {prefix}_scalar_t *z_out,");
    let _ = writeln!(c, "    {prefix}_scalar_t *fz_out,");
    let _ = writeln!(c, "    uint32_t *region_id_out)");
    let _ = writeln!(c, "{{");
    let _ = writeln!(c, "    uint32_t law_id;");
    let _ = writeln!(c, "    size_t f_base;");
    let _ = writeln!(c, "    size_t i;");
    if fbst.boundary_policy == CodegenBoundaryPolicy::ClampDomain {
        let _ = writeln!(c, "    uint32_t clamped;");
    }
    let _ = writeln!(c);
    let _ = writeln!(
        c,
        "    if ((theta == NULL) || (z_out == NULL) || (fz_out == NULL)) {{"
    );
    let _ = writeln!(c, "        if (z_out != NULL) {{");
    let _ = writeln!(c, "            s_{prefix}_zero_vec(z_out, {upper}_N_OUT);");
    let _ = writeln!(c, "        }}");
    let _ = writeln!(c, "        if (fz_out != NULL) {{");
    let _ = writeln!(
        c,
        "            s_{prefix}_zero_vec(fz_out, {upper}_N_OUT * {upper}_N_PARAMS);"
    );
    let _ = writeln!(c, "        }}");
    let _ = writeln!(c, "        if (region_id_out != NULL) {{");
    let _ = writeln!(c, "            *region_id_out = {upper}_REGION_NONE;");
    let _ = writeln!(c, "        }}");
    let _ = writeln!(c, "        return EMPQP_CG_ERR_NULL;");
    let _ = writeln!(c, "    }}");
    let _ = writeln!(
        c,
        "    if (s_{prefix}_vec_all_finite(theta, {upper}_N_PARAMS) == 0U) {{"
    );
    let _ = writeln!(c, "        s_{prefix}_zero_vec(z_out, {upper}_N_OUT);");
    let _ = writeln!(
        c,
        "        s_{prefix}_zero_vec(fz_out, {upper}_N_OUT * {upper}_N_PARAMS);"
    );
    let _ = writeln!(c, "        if (region_id_out != NULL) {{");
    let _ = writeln!(c, "            *region_id_out = {upper}_REGION_NONE;");
    let _ = writeln!(c, "        }}");
    let _ = writeln!(c, "        return EMPQP_CG_OUT_OF_DOMAIN;");
    let _ = writeln!(c, "    }}");
    if fbst.boundary_policy == CodegenBoundaryPolicy::ClampDomain {
        let _ = writeln!(c, "    clamped = s_{prefix}_check_clamped(theta);");
    }
    let _ = writeln!(c, "    law_id = s_{prefix}_eval_core(theta, z_out);");
    let _ = writeln!(
        c,
        "    f_base = (size_t)law_id * {upper}_N_OUT * ({upper}_N_PARAMS + 1U);"
    );
    let _ = writeln!(c, "    for (i = 0U; i < {upper}_N_OUT; ++i) {{");
    let _ = writeln!(
        c,
        "        const {prefix}_store_t *const law = &s_{prefix}_unique_laws[f_base + (i * ({upper}_N_PARAMS + 1U))];"
    );
    let _ = writeln!(c, "        size_t j;");
    let _ = writeln!(c, "        for (j = 0U; j < {upper}_N_PARAMS; ++j) {{");
    if fbst.boundary_policy == CodegenBoundaryPolicy::ClampDomain {
        let _ = writeln!(
            c,
            "            if ((theta[j] < s_{prefix}_dom_lo[j]) || (theta[j] > s_{prefix}_dom_hi[j])) {{"
        );
        let _ = writeln!(
            c,
            "                fz_out[(i * {upper}_N_PARAMS) + j] = {zero_lit};"
        );
        let _ = writeln!(c, "            }} else {{");
        let _ = writeln!(
            c,
            "                fz_out[(i * {upper}_N_PARAMS) + j] = {store_cast}law[j];"
        );
        let _ = writeln!(c, "            }}");
    } else {
        let _ = writeln!(
            c,
            "            fz_out[(i * {upper}_N_PARAMS) + j] = {store_cast}law[j];"
        );
    }
    let _ = writeln!(c, "        }}");
    let _ = writeln!(c, "    }}");
    let _ = writeln!(
        c,
        "    if ((s_{prefix}_vec_all_finite(z_out, {upper}_N_OUT) == 0U) ||"
    );
    let _ = writeln!(
        c,
        "        (s_{prefix}_vec_all_finite(fz_out, {upper}_N_OUT * {upper}_N_PARAMS) == 0U)) {{"
    );
    let _ = writeln!(c, "        s_{prefix}_zero_vec(z_out, {upper}_N_OUT);");
    let _ = writeln!(
        c,
        "        s_{prefix}_zero_vec(fz_out, {upper}_N_OUT * {upper}_N_PARAMS);"
    );
    let _ = writeln!(c, "        if (region_id_out != NULL) {{");
    let _ = writeln!(c, "            *region_id_out = {upper}_REGION_NONE;");
    let _ = writeln!(c, "        }}");
    let _ = writeln!(c, "        return EMPQP_CG_OUT_OF_DOMAIN;");
    let _ = writeln!(c, "    }}");
    if prep.output_clip.is_some() {
        let _ = writeln!(c, "    s_{prefix}_clip_out_jac(z_out, fz_out);");
    }
    let _ = writeln!(c, "    if (region_id_out != NULL) {{");
    let _ = writeln!(
        c,
        "        *region_id_out = (uint32_t)s_{prefix}_law_rep_region[law_id];"
    );
    let _ = writeln!(c, "    }}");
    if fbst.boundary_policy == CodegenBoundaryPolicy::ClampDomain {
        let _ = writeln!(
            c,
            "    return (clamped != 0U) ? EMPQP_CG_EXTRAPOLATED : EMPQP_CG_OK;"
        );
    } else {
        let _ = writeln!(c, "    return EMPQP_CG_OK;");
    }
    let _ = writeln!(c, "}}");
    let _ = writeln!(c);

    // Public API: eval_region (supports ALL original `region_id in 0..n_regions`, including pruned ones!).
    let _ = writeln!(c, "empqp_cg_status_t {prefix}_eval_region(");
    let _ = writeln!(c, "    uint32_t region_id,");
    let _ = writeln!(c, "    const {prefix}_scalar_t *theta,");
    let _ = writeln!(c, "    {prefix}_scalar_t *z_out)");
    let _ = writeln!(c, "{{");
    let _ = writeln!(c, "    uint32_t law_id;");
    let _ = writeln!(c, "    size_t law_base;");
    let _ = writeln!(c, "    size_t i;");
    if fbst.boundary_policy == CodegenBoundaryPolicy::ClampDomain {
        let _ = writeln!(c, "    {prefix}_scalar_t t_eff[{upper}_N_PARAMS];");
        let _ = writeln!(c, "    uint32_t clamped = 0U;");
        let _ = writeln!(c, "    size_t cj;");
    }
    let _ = writeln!(c);
    let _ = writeln!(c, "    if ((theta == NULL) || (z_out == NULL)) {{");
    let _ = writeln!(c, "        if (z_out != NULL) {{");
    let _ = writeln!(c, "            s_{prefix}_zero_vec(z_out, {upper}_N_OUT);");
    let _ = writeln!(c, "        }}");
    let _ = writeln!(c, "        return EMPQP_CG_ERR_NULL;");
    let _ = writeln!(c, "    }}");
    let _ = writeln!(c, "    if ((size_t)region_id >= {upper}_N_REGIONS) {{");
    let _ = writeln!(c, "        s_{prefix}_zero_vec(z_out, {upper}_N_OUT);");
    let _ = writeln!(c, "        return EMPQP_CG_NOT_FOUND;");
    let _ = writeln!(c, "    }}");
    let _ = writeln!(
        c,
        "    if (s_{prefix}_vec_all_finite(theta, {upper}_N_PARAMS) == 0U) {{"
    );
    let _ = writeln!(c, "        s_{prefix}_zero_vec(z_out, {upper}_N_OUT);");
    let _ = writeln!(c, "        return EMPQP_CG_OUT_OF_DOMAIN;");
    let _ = writeln!(c, "    }}");
    if fbst.boundary_policy == CodegenBoundaryPolicy::ClampDomain {
        let _ = writeln!(c, "    for (cj = 0U; cj < {upper}_N_PARAMS; ++cj) {{");
        let _ = writeln!(c, "        {prefix}_scalar_t tj = theta[cj];");
        let _ = writeln!(c, "        if (tj < s_{prefix}_dom_lo[cj]) {{");
        let _ = writeln!(c, "            tj = s_{prefix}_dom_lo[cj];");
        let _ = writeln!(c, "            clamped = 1U;");
        let _ = writeln!(c, "        }} else if (tj > s_{prefix}_dom_hi[cj]) {{");
        let _ = writeln!(c, "            tj = s_{prefix}_dom_hi[cj];");
        let _ = writeln!(c, "            clamped = 1U;");
        let _ = writeln!(c, "        }}");
        let _ = writeln!(c, "        t_eff[cj] = tj;");
        let _ = writeln!(c, "    }}");
    }
    let _ = writeln!(
        c,
        "    law_id = (uint32_t)s_{prefix}_reg_to_law[region_id];"
    );
    let _ = writeln!(
        c,
        "    law_base = (size_t)law_id * {upper}_N_OUT * ({upper}_N_PARAMS + 1U);"
    );
    let _ = writeln!(c, "    for (i = 0U; i < {upper}_N_OUT; ++i) {{");
    let _ = writeln!(
        c,
        "        const {prefix}_store_t *const law = &s_{prefix}_unique_laws[law_base + (i * ({upper}_N_PARAMS + 1U))];"
    );
    let _ = writeln!(
        c,
        "        {prefix}_scalar_t acc = {store_cast}law[{upper}_N_PARAMS];"
    );
    let _ = writeln!(c, "        size_t j;");
    let _ = writeln!(c, "        for (j = 0U; j < {upper}_N_PARAMS; ++j) {{");
    let th_var = if fbst.boundary_policy == CodegenBoundaryPolicy::ClampDomain {
        "t_eff"
    } else {
        "theta"
    };
    if fbst.use_shift {
        let _ = writeln!(
            c,
            "            acc += ({store_cast}law[j]) * ({th_var}[j] - s_{prefix}_theta_shift[j]);"
        );
    } else {
        let _ = writeln!(c, "            acc += ({store_cast}law[j]) * {th_var}[j];");
    }
    let _ = writeln!(c, "        }}");
    let _ = writeln!(c, "        z_out[i] = acc;");
    let _ = writeln!(c, "    }}");
    let _ = writeln!(
        c,
        "    if (s_{prefix}_vec_all_finite(z_out, {upper}_N_OUT) == 0U) {{"
    );
    let _ = writeln!(c, "        s_{prefix}_zero_vec(z_out, {upper}_N_OUT);");
    let _ = writeln!(c, "        return EMPQP_CG_OUT_OF_DOMAIN;");
    let _ = writeln!(c, "    }}");
    if prep.output_clip.is_some() {
        let _ = writeln!(c, "    s_{prefix}_clip_out(z_out);");
    }
    if fbst.boundary_policy == CodegenBoundaryPolicy::ClampDomain {
        let _ = writeln!(
            c,
            "    return (clamped != 0U) ? EMPQP_CG_EXTRAPOLATED : EMPQP_CG_OK;"
        );
    } else {
        let _ = writeln!(c, "    return EMPQP_CG_OK;");
    }
    let _ = writeln!(c, "}}");

    Ok(())
}

/// Mode A: Direct branch-compiled inline DAG (`s_<prefix>_eval_core`).
fn emit_fast_bst_inline_core(
    c: &mut String,
    prep: &PreparedController,
    fbst: &PreparedFastBst,
    prefix: &str,
    zero_lit: &str,
) -> Result<(), CodegenError> {
    let p = fbst.p;
    let n_out = fbst.n_out;
    let n_int = fbst.nodes.len();
    let stride = p + 1;
    let scalar = fbst.scalar;

    // Determine which coordinates `t_0 .. t_{p-1}` are referenced by any plane or active leaf law.
    let mut used_dim = vec![false; p];
    for pl in &fbst.planes_meta {
        match pl {
            FastBstPlane::AxisAligned { dim, .. } => used_dim[*dim] = true,
            FastBstPlane::Sparse { terms, .. } => {
                for &(j, _) in terms {
                    used_dim[j] = true;
                }
            }
        }
    }
    for lid in 0..fbst.n_active_laws {
        let base = lid * n_out * stride;
        for i in 0..n_out {
            let row = &fbst.unique_laws[base + i * stride..base + (i + 1) * stride];
            for j in 0..p {
                if row[j] != 0.0 {
                    used_dim[j] = true;
                }
            }
        }
    }

    let _ = writeln!(c, "static inline uint32_t s_{prefix}_eval_core(");
    let _ = writeln!(c, "    const {prefix}_scalar_t * EMPQP_CG_RESTRICT theta,");
    let _ = writeln!(c, "    {prefix}_scalar_t * EMPQP_CG_RESTRICT z_out)");
    let _ = writeln!(c, "{{");

    // Load referenced parameters into scalar registers (with optional inline clamp / shift).
    let any_dim_used = used_dim.iter().any(|&u| u);
    if !any_dim_used {
        let _ = writeln!(c, "    (void)theta;");
    } else {
        for j in 0..p {
            if !used_dim[j] {
                continue;
            }
            let has_shift = fbst.use_shift && fbst.theta_shift[j] != 0.0;
            if fbst.boundary_policy == CodegenBoundaryPolicy::ClampDomain {
                let lo_lit = format_scalar(prep.dom_lo[j], scalar, "dom_lo")?;
                let hi_lit = format_scalar(prep.dom_hi[j], scalar, "dom_hi")?;
                let _ = writeln!(c, "    {prefix}_scalar_t t{j} = theta[{j}U];");
                let _ = writeln!(c, "    if (t{j} < {lo_lit}) {{ t{j} = {lo_lit}; }}");
                let _ = writeln!(c, "    else if (t{j} > {hi_lit}) {{ t{j} = {hi_lit}; }}");
                if has_shift {
                    let sh_lit = format_scalar(fbst.theta_shift[j], scalar, "theta_shift")?;
                    let _ = writeln!(c, "    t{j} -= {sh_lit};");
                }
            } else if has_shift {
                let sh_lit = format_scalar(fbst.theta_shift[j], scalar, "theta_shift")?;
                let _ = writeln!(
                    c,
                    "    const {prefix}_scalar_t t{j} = theta[{j}U] - {sh_lit};"
                );
            } else {
                let _ = writeln!(c, "    const {prefix}_scalar_t t{j} = theta[{j}U];");
            }
        }
    }
    let _ = writeln!(c);

    // Format a split hyperplane test expression in terms of `t0..t_{p-1}`.
    let format_cond = |plane_id: usize| -> Result<String, CodegenError> {
        match &fbst.planes_meta[plane_id] {
            FastBstPlane::AxisAligned {
                dim,
                positive,
                thresh,
            } => {
                let th_lit = format_scalar(*thresh, scalar, "fast_bst_plane_b")?;
                let op = if *positive { "<=" } else { ">=" };
                Ok(format!("t{dim} {op} {th_lit}"))
            }
            FastBstPlane::Sparse { terms, rhs } => {
                let rhs_lit = format_scalar(*rhs, scalar, "fast_bst_plane_b")?;
                if terms.is_empty() {
                    return Ok(format!("{zero_lit} <= {rhs_lit}"));
                }
                let mut expr = String::new();
                for (k, &(j, aj)) in terms.iter().enumerate() {
                    let term = if aj == 1.0 {
                        format!("t{j}")
                    } else if aj == -1.0 {
                        format!("(-t{j})")
                    } else {
                        let a_lit = format_scalar(aj, scalar, "fast_bst_plane_a")?;
                        format!("({a_lit} * t{j})")
                    };
                    if k == 0 {
                        expr = term;
                    } else {
                        expr = format!("({expr} + {term})");
                    }
                }
                Ok(format!("{expr} <= {rhs_lit}"))
            }
        }
    };

    // Helper: emit raw unclipped leaf `lid` assignments + `return lidU;`.
    // Note: callers verify finiteness of `z_out` BEFORE applying any `output_clip` so extreme
    // out-of-domain overflow (`±Inf`/`NaN`) never silently clamps into a valid `OK` control output!
    // Accumulates starting from `g_val` in ascending `j` order to match Mode B / `_eval_region`
    // bit-for-bit (0-ULP consistency across `_eval`, `_eval_with_jacobian`, and `_eval_region`).
    let emit_leaf_body = |out: &mut String, lid: usize, indent: &str| -> Result<(), CodegenError> {
        let base = lid * n_out * stride;
        for i in 0..n_out {
            let row = &fbst.unique_laws[base + i * stride..base + (i + 1) * stride];
            let mut terms: Vec<(usize, f64)> = Vec::new();
            for j in 0..p {
                if row[j] != 0.0 {
                    terms.push((j, row[j]));
                }
            }
            let g_val = row[p];
            if terms.is_empty() {
                // Constant/saturated row: 0 FLOPs, 0 loads; clipped by caller after finiteness check.
                let g_lit = format_scalar(g_val, scalar, "unique_laws")?;
                let _ = writeln!(out, "{indent}z_out[{i}U] = {g_lit};");
            } else {
                let mut expr = if g_val != 0.0 {
                    format_scalar(g_val, scalar, "unique_laws")?
                } else {
                    String::new()
                };
                for &(j, fj) in &terms {
                    let term = if fj == 1.0 {
                        format!("t{j}")
                    } else if fj == -1.0 {
                        format!("(-t{j})")
                    } else {
                        let f_lit = format_scalar(fj, scalar, "unique_laws")?;
                        format!("({f_lit} * t{j})")
                    };
                    if expr.is_empty() {
                        expr = term;
                    } else {
                        expr = format!("({expr} + {term})");
                    }
                }
                let _ = writeln!(out, "{indent}z_out[{i}U] = {expr};");
            }
        }
        let _ = writeln!(out, "{indent}return {lid}U;");
        Ok(())
    };

    if n_int == 0 {
        emit_leaf_body(c, fbst.root as usize, "    ")?;
        let _ = writeln!(c, "}}");
        let _ = writeln!(c);
        return Ok(());
    }

    // Compute in-degrees so tree-only nodes (`in_deg == 1`) inline cleanly as structured `if/else`
    // while shared DAG nodes (`in_deg > 1`) emit ONCE at `n_{u}:` with zero exponential blowup!
    let mut node_in_deg = vec![0usize; n_int];
    let mut leaf_in_deg = vec![0usize; fbst.n_active_laws];
    node_in_deg[fbst.root as usize] = 1;
    for nd in &fbst.nodes {
        for ch in [nd.left as usize, nd.right as usize] {
            if ch < n_int {
                node_in_deg[ch] += 1;
            } else {
                leaf_in_deg[ch - n_int] += 1;
            }
        }
    }

    // Tiny constant leaves (`nnz == 0` and `n_out <= 2`) are always cheaper to inline than `goto`.
    let mut leaf_use_label = vec![false; fbst.n_active_laws];
    for lid in 0..fbst.n_active_laws {
        if leaf_in_deg[lid] > 1 {
            let base = lid * n_out * stride;
            let all_const = (0..n_out).all(|i| {
                let row = &fbst.unique_laws[base + i * stride..base + (i + 1) * stride];
                row[..p].iter().all(|&v| v == 0.0)
            });
            if !(all_const && n_out <= 2) {
                leaf_use_label[lid] = true;
            }
        }
    }

    let mut need_node_label = vec![false; n_int];
    let mut emitted_node_label = vec![false; n_int];
    let mut need_leaf_label = vec![false; fbst.n_active_laws];
    let mut pending_nodes: Vec<usize> = Vec::new();

    #[allow(clippy::too_many_arguments)]
    fn emit_subtree(
        out: &mut String,
        child: usize,
        depth: usize,
        fbst: &PreparedFastBst,
        node_in_deg: &[usize],
        leaf_use_label: &[bool],
        need_node_label: &mut [bool],
        need_leaf_label: &mut [bool],
        pending_nodes: &mut Vec<usize>,
        format_cond: &dyn Fn(usize) -> Result<String, CodegenError>,
        emit_leaf_body: &dyn Fn(&mut String, usize, &str) -> Result<(), CodegenError>,
    ) -> Result<(), CodegenError> {
        let n_int = fbst.nodes.len();
        let ind = "    ".repeat(depth);
        if child >= n_int {
            let lid = child - n_int;
            if leaf_use_label[lid] {
                need_leaf_label[lid] = true;
                let _ = writeln!(out, "{ind}goto leaf_{lid};");
            } else {
                emit_leaf_body(out, lid, &ind)?;
            }
            return Ok(());
        }
        // Inline only non-shared nodes (and keep indentation shallow <= 16 for crisp readability).
        if node_in_deg[child] > 1 || depth >= 16 {
            if !need_node_label[child] {
                need_node_label[child] = true;
                pending_nodes.push(child);
            }
            let _ = writeln!(out, "{ind}goto n_{child};");
            return Ok(());
        }
        let nd = fbst.nodes[child];
        let cond = format_cond(nd.plane_id as usize)?;
        let _ = writeln!(out, "{ind}if ({cond}) {{");
        emit_subtree(
            out,
            nd.left as usize,
            depth + 1,
            fbst,
            node_in_deg,
            leaf_use_label,
            need_node_label,
            need_leaf_label,
            pending_nodes,
            format_cond,
            emit_leaf_body,
        )?;
        let _ = writeln!(out, "{ind}}} else {{");
        emit_subtree(
            out,
            nd.right as usize,
            depth + 1,
            fbst,
            node_in_deg,
            leaf_use_label,
            need_node_label,
            need_leaf_label,
            pending_nodes,
            format_cond,
            emit_leaf_body,
        )?;
        let _ = writeln!(out, "{ind}}}");
        Ok(())
    }

    // Emit root block.
    let root_nd = fbst.nodes[fbst.root as usize];
    let root_cond = format_cond(root_nd.plane_id as usize)?;
    let _ = writeln!(c, "    if ({root_cond}) {{");
    emit_subtree(
        c,
        root_nd.left as usize,
        2,
        fbst,
        &node_in_deg,
        &leaf_use_label,
        &mut need_node_label,
        &mut need_leaf_label,
        &mut pending_nodes,
        &format_cond,
        &emit_leaf_body,
    )?;
    let _ = writeln!(c, "    }} else {{");
    emit_subtree(
        c,
        root_nd.right as usize,
        2,
        fbst,
        &node_in_deg,
        &leaf_use_label,
        &mut need_node_label,
        &mut need_leaf_label,
        &mut pending_nodes,
        &format_cond,
        &emit_leaf_body,
    )?;
    let _ = writeln!(c, "    }}");

    // Emit all transitively referenced shared internal DAG nodes (each emitted exactly once!).
    let mut cursor = 0usize;
    while cursor < pending_nodes.len() {
        let u = pending_nodes[cursor];
        cursor += 1;
        if emitted_node_label[u] {
            continue;
        }
        emitted_node_label[u] = true;
        let nd = fbst.nodes[u];
        let cond = format_cond(nd.plane_id as usize)?;
        let _ = writeln!(c, "n_{u}:");
        let _ = writeln!(c, "    if ({cond}) {{");
        emit_subtree(
            c,
            nd.left as usize,
            2,
            fbst,
            &node_in_deg,
            &leaf_use_label,
            &mut need_node_label,
            &mut need_leaf_label,
            &mut pending_nodes,
            &format_cond,
            &emit_leaf_body,
        )?;
        let _ = writeln!(c, "    }} else {{");
        emit_subtree(
            c,
            nd.right as usize,
            2,
            fbst,
            &node_in_deg,
            &leaf_use_label,
            &mut need_node_label,
            &mut need_leaf_label,
            &mut pending_nodes,
            &format_cond,
            &emit_leaf_body,
        )?;
        let _ = writeln!(c, "    }}");
    }

    // Emit all referenced shared leaves (zero unused labels guaranteed!).
    for (lid, &needed) in need_leaf_label.iter().enumerate() {
        if needed {
            let _ = writeln!(c, "leaf_{lid}:");
            emit_leaf_body(c, lid, "    ")?;
        }
    }

    let _ = writeln!(c, "}}");
    let _ = writeln!(c);
    Ok(())
}

/// Mode B: Ultra-compact cache-aligned table-driven DAG loop (`s_<prefix>_eval_core`).
fn emit_fast_bst_table_core(
    c: &mut String,
    prep: &PreparedController,
    fbst: &PreparedFastBst,
    prefix: &str,
    upper: &str,
    _zero_lit: &str,
    store_cast: &str,
) -> Result<(), CodegenError> {
    let p = fbst.p;
    let scalar = fbst.scalar;
    let unroll_p = p <= 8;

    let _ = writeln!(c, "static inline uint32_t s_{prefix}_eval_core(");
    let _ = writeln!(c, "    const {prefix}_scalar_t * EMPQP_CG_RESTRICT theta,");
    let _ = writeln!(c, "    {prefix}_scalar_t * EMPQP_CG_RESTRICT z_out)");
    let _ = writeln!(c, "{{");

    if unroll_p {
        // Keep `theta[0..p-1]` resident in scalar CPU registers across the entire DAG walk!
        for j in 0..p {
            let has_shift = fbst.use_shift && fbst.theta_shift[j] != 0.0;
            if fbst.boundary_policy == CodegenBoundaryPolicy::ClampDomain {
                let lo_lit = format_scalar(prep.dom_lo[j], scalar, "dom_lo")?;
                let hi_lit = format_scalar(prep.dom_hi[j], scalar, "dom_hi")?;
                let _ = writeln!(c, "    {prefix}_scalar_t t{j} = theta[{j}U];");
                let _ = writeln!(c, "    if (t{j} < {lo_lit}) {{ t{j} = {lo_lit}; }}");
                let _ = writeln!(c, "    else if (t{j} > {hi_lit}) {{ t{j} = {hi_lit}; }}");
                if has_shift {
                    let sh_lit = format_scalar(fbst.theta_shift[j], scalar, "theta_shift")?;
                    let _ = writeln!(c, "    t{j} -= {sh_lit};");
                }
            } else if has_shift {
                let sh_lit = format_scalar(fbst.theta_shift[j], scalar, "theta_shift")?;
                let _ = writeln!(
                    c,
                    "    const {prefix}_scalar_t t{j} = theta[{j}U] - {sh_lit};"
                );
            } else {
                let _ = writeln!(c, "    const {prefix}_scalar_t t{j} = theta[{j}U];");
            }
        }
    } else {
        let needs_work =
            fbst.use_shift || fbst.boundary_policy == CodegenBoundaryPolicy::ClampDomain;
        if needs_work {
            let _ = writeln!(c, "    {prefix}_scalar_t th_work[{upper}_N_PARAMS];");
            let _ = writeln!(c, "    const {prefix}_scalar_t *const t_ptr = th_work;");
            let _ = writeln!(c, "    size_t j;");
        } else {
            let _ = writeln!(c, "    const {prefix}_scalar_t *const t_ptr = theta;");
        }
    }

    let _ = writeln!(c, "    uint32_t cur = {}U;", fbst.root);
    let _ = writeln!(c, "    uint32_t law_id;");
    let _ = writeln!(c, "    size_t law_base;");
    let _ = writeln!(c, "    size_t i;");
    let _ = writeln!(c);

    if !unroll_p && (fbst.use_shift || fbst.boundary_policy == CodegenBoundaryPolicy::ClampDomain) {
        let _ = writeln!(c, "    for (j = 0U; j < {upper}_N_PARAMS; ++j) {{");
        let _ = writeln!(c, "        {prefix}_scalar_t tj = theta[j];");
        if fbst.boundary_policy == CodegenBoundaryPolicy::ClampDomain {
            let _ = writeln!(c, "        if (tj < s_{prefix}_dom_lo[j]) {{");
            let _ = writeln!(c, "            tj = s_{prefix}_dom_lo[j];");
            let _ = writeln!(c, "        }} else if (tj > s_{prefix}_dom_hi[j]) {{");
            let _ = writeln!(c, "            tj = s_{prefix}_dom_hi[j];");
            let _ = writeln!(c, "        }}");
        }
        if fbst.use_shift {
            let _ = writeln!(c, "        tj -= s_{prefix}_theta_shift[j];");
        }
        let _ = writeln!(c, "        th_work[j] = tj;");
        let _ = writeln!(c, "    }}");
    }

    if !fbst.nodes.is_empty() {
        let _ = writeln!(c, "    while (cur < {upper}_FAST_BST_N_NODES) {{");
        let _ = writeln!(
            c,
            "        const {prefix}_fbst_node_t *const nd = &s_{prefix}_fbst_nodes[cur];"
        );
        let _ = writeln!(
            c,
            "        const {prefix}_store_t *const pl = &s_{prefix}_fbst_planes[(size_t)nd->plane_id * ({upper}_N_PARAMS + 1U)];"
        );
        if unroll_p {
            let mut dot_expr = format!("(({store_cast}pl[0U]) * t0)");
            for j in 1..p {
                let _ = write!(dot_expr, " + (({store_cast}pl[{j}U]) * t{j})");
            }
            let _ = writeln!(c, "        const {prefix}_scalar_t dot = {dot_expr};");
        } else {
            let _ = writeln!(
                c,
                "        {prefix}_scalar_t dot = ({store_cast}pl[0U]) * t_ptr[0U];"
            );
            let _ = writeln!(c, "        size_t d;");
            let _ = writeln!(c, "        for (d = 1U; d < {upper}_N_PARAMS; ++d) {{");
            let _ = writeln!(c, "            dot += ({store_cast}pl[d]) * t_ptr[d];");
            let _ = writeln!(c, "        }}");
        }
        let _ = writeln!(
            c,
            "        cur = (uint32_t)nd->ch[(dot <= ({store_cast}pl[{upper}_N_PARAMS])) ? 1U : 0U];"
        );
        let _ = writeln!(c, "    }}");
        let _ = writeln!(c, "    law_id = cur - (uint32_t){upper}_FAST_BST_N_NODES;");
    } else {
        let _ = writeln!(c, "    law_id = cur;");
    }

    let _ = writeln!(
        c,
        "    law_base = (size_t)law_id * {upper}_N_OUT * ({upper}_N_PARAMS + 1U);"
    );
    let _ = writeln!(c, "    for (i = 0U; i < {upper}_N_OUT; ++i) {{");
    let _ = writeln!(
        c,
        "        const {prefix}_store_t *const law = &s_{prefix}_unique_laws[law_base + (i * ({upper}_N_PARAMS + 1U))];"
    );
    if unroll_p {
        let mut acc_expr = format!("({store_cast}law[{upper}_N_PARAMS])");
        for j in 0..p {
            let _ = write!(acc_expr, " + (({store_cast}law[{j}U]) * t{j})");
        }
        let _ = writeln!(c, "        z_out[i] = {acc_expr};");
    } else {
        let _ = writeln!(
            c,
            "        {prefix}_scalar_t acc = {store_cast}law[{upper}_N_PARAMS];"
        );
        let _ = writeln!(c, "        size_t d;");
        let _ = writeln!(c, "        for (d = 0U; d < {upper}_N_PARAMS; ++d) {{");
        let _ = writeln!(c, "            acc += ({store_cast}law[d]) * t_ptr[d];");
        let _ = writeln!(c, "        }}");
        let _ = writeln!(c, "        z_out[i] = acc;");
    }
    let _ = writeln!(c, "    }}");
    let _ = writeln!(c, "    return law_id;");
    let _ = writeln!(c, "}}");
    let _ = writeln!(c);
    Ok(())
}

/// Mode A lightweight law-id locator (`s_<prefix>_locate_law`) — zero `z_tmp` stack & zero leaf math!
fn emit_fast_bst_inline_locate_law(
    c: &mut String,
    prep: &PreparedController,
    fbst: &PreparedFastBst,
    prefix: &str,
    zero_lit: &str,
) -> Result<(), CodegenError> {
    let p = fbst.p;
    let n_int = fbst.nodes.len();
    let scalar = fbst.scalar;

    let _ = writeln!(
        c,
        "static uint32_t s_{prefix}_locate_law(const {prefix}_scalar_t *const theta)"
    );
    let _ = writeln!(c, "{{");
    if n_int == 0 {
        let _ = writeln!(c, "    (void)theta;");
        let _ = writeln!(c, "    return {}U;", fbst.root);
        let _ = writeln!(c, "}}");
        let _ = writeln!(c);
        return Ok(());
    }

    let mut used_dim = vec![false; p];
    for pl in &fbst.planes_meta {
        match pl {
            FastBstPlane::AxisAligned { dim, .. } => used_dim[*dim] = true,
            FastBstPlane::Sparse { terms, .. } => {
                for &(j, _) in terms {
                    used_dim[j] = true;
                }
            }
        }
    }
    let any_dim_used = used_dim.iter().any(|&u| u);
    if !any_dim_used {
        let _ = writeln!(c, "    (void)theta;");
    } else {
        for j in 0..p {
            if !used_dim[j] {
                continue;
            }
            let has_shift = fbst.use_shift && fbst.theta_shift[j] != 0.0;
            if fbst.boundary_policy == CodegenBoundaryPolicy::ClampDomain {
                let lo_lit = format_scalar(prep.dom_lo[j], scalar, "dom_lo")?;
                let hi_lit = format_scalar(prep.dom_hi[j], scalar, "dom_hi")?;
                let _ = writeln!(c, "    {prefix}_scalar_t t{j} = theta[{j}U];");
                let _ = writeln!(c, "    if (t{j} < {lo_lit}) {{ t{j} = {lo_lit}; }}");
                let _ = writeln!(c, "    else if (t{j} > {hi_lit}) {{ t{j} = {hi_lit}; }}");
                if has_shift {
                    let sh_lit = format_scalar(fbst.theta_shift[j], scalar, "theta_shift")?;
                    let _ = writeln!(c, "    t{j} -= {sh_lit};");
                }
            } else if has_shift {
                let sh_lit = format_scalar(fbst.theta_shift[j], scalar, "theta_shift")?;
                let _ = writeln!(
                    c,
                    "    const {prefix}_scalar_t t{j} = theta[{j}U] - {sh_lit};"
                );
            } else {
                let _ = writeln!(c, "    const {prefix}_scalar_t t{j} = theta[{j}U];");
            }
        }
    }
    let _ = writeln!(c);

    let format_cond = |plane_id: usize| -> Result<String, CodegenError> {
        match &fbst.planes_meta[plane_id] {
            FastBstPlane::AxisAligned {
                dim,
                positive,
                thresh,
            } => {
                let th_lit = format_scalar(*thresh, scalar, "fast_bst_plane_b")?;
                let op = if *positive { "<=" } else { ">=" };
                Ok(format!("t{dim} {op} {th_lit}"))
            }
            FastBstPlane::Sparse { terms, rhs } => {
                let rhs_lit = format_scalar(*rhs, scalar, "fast_bst_plane_b")?;
                if terms.is_empty() {
                    return Ok(format!("{zero_lit} <= {rhs_lit}"));
                }
                let mut expr = String::new();
                for (k, &(j, aj)) in terms.iter().enumerate() {
                    let term = if aj == 1.0 {
                        format!("t{j}")
                    } else if aj == -1.0 {
                        format!("(-t{j})")
                    } else {
                        let a_lit = format_scalar(aj, scalar, "fast_bst_plane_a")?;
                        format!("({a_lit} * t{j})")
                    };
                    if k == 0 {
                        expr = term;
                    } else {
                        expr = format!("({expr} + {term})");
                    }
                }
                Ok(format!("{expr} <= {rhs_lit}"))
            }
        }
    };

    let mut node_in_deg = vec![0usize; n_int];
    node_in_deg[fbst.root as usize] = 1;
    for nd in &fbst.nodes {
        for ch in [nd.left as usize, nd.right as usize] {
            if ch < n_int {
                node_in_deg[ch] += 1;
            }
        }
    }
    let mut need_node_label = vec![false; n_int];
    let mut emitted_node_label = vec![false; n_int];
    let mut pending_nodes: Vec<usize> = Vec::new();

    #[allow(clippy::too_many_arguments)]
    fn emit_loc_subtree(
        out: &mut String,
        child: usize,
        depth: usize,
        fbst: &PreparedFastBst,
        node_in_deg: &[usize],
        need_node_label: &mut [bool],
        pending_nodes: &mut Vec<usize>,
        format_cond: &dyn Fn(usize) -> Result<String, CodegenError>,
    ) -> Result<(), CodegenError> {
        let n_int = fbst.nodes.len();
        let ind = "    ".repeat(depth);
        if child >= n_int {
            let lid = child - n_int;
            let _ = writeln!(out, "{ind}return {lid}U;");
            return Ok(());
        }
        if node_in_deg[child] > 1 || depth >= 16 {
            if !need_node_label[child] {
                need_node_label[child] = true;
                pending_nodes.push(child);
            }
            let _ = writeln!(out, "{ind}goto n_{child};");
            return Ok(());
        }
        let nd = fbst.nodes[child];
        let cond = format_cond(nd.plane_id as usize)?;
        let _ = writeln!(out, "{ind}if ({cond}) {{");
        emit_loc_subtree(
            out,
            nd.left as usize,
            depth + 1,
            fbst,
            node_in_deg,
            need_node_label,
            pending_nodes,
            format_cond,
        )?;
        let _ = writeln!(out, "{ind}}} else {{");
        emit_loc_subtree(
            out,
            nd.right as usize,
            depth + 1,
            fbst,
            node_in_deg,
            need_node_label,
            pending_nodes,
            format_cond,
        )?;
        let _ = writeln!(out, "{ind}}}");
        Ok(())
    }

    let root_nd = fbst.nodes[fbst.root as usize];
    let root_cond = format_cond(root_nd.plane_id as usize)?;
    let _ = writeln!(c, "    if ({root_cond}) {{");
    emit_loc_subtree(
        c,
        root_nd.left as usize,
        2,
        fbst,
        &node_in_deg,
        &mut need_node_label,
        &mut pending_nodes,
        &format_cond,
    )?;
    let _ = writeln!(c, "    }} else {{");
    emit_loc_subtree(
        c,
        root_nd.right as usize,
        2,
        fbst,
        &node_in_deg,
        &mut need_node_label,
        &mut pending_nodes,
        &format_cond,
    )?;
    let _ = writeln!(c, "    }}");

    let mut cursor = 0usize;
    while cursor < pending_nodes.len() {
        let u = pending_nodes[cursor];
        cursor += 1;
        if emitted_node_label[u] {
            continue;
        }
        emitted_node_label[u] = true;
        let nd = fbst.nodes[u];
        let cond = format_cond(nd.plane_id as usize)?;
        let _ = writeln!(c, "n_{u}:");
        let _ = writeln!(c, "    if ({cond}) {{");
        emit_loc_subtree(
            c,
            nd.left as usize,
            2,
            fbst,
            &node_in_deg,
            &mut need_node_label,
            &mut pending_nodes,
            &format_cond,
        )?;
        let _ = writeln!(c, "    }} else {{");
        emit_loc_subtree(
            c,
            nd.right as usize,
            2,
            fbst,
            &node_in_deg,
            &mut need_node_label,
            &mut pending_nodes,
            &format_cond,
        )?;
        let _ = writeln!(c, "    }}");
    }

    let _ = writeln!(c, "}}");
    let _ = writeln!(c);
    Ok(())
}

/// Mode B lightweight law-id locator (`s_<prefix>_locate_law`) — zero `z_tmp` stack & zero leaf math!
fn emit_fast_bst_table_locate_law(
    c: &mut String,
    prep: &PreparedController,
    fbst: &PreparedFastBst,
    prefix: &str,
    upper: &str,
    store_cast: &str,
) -> Result<(), CodegenError> {
    let p = fbst.p;
    let scalar = fbst.scalar;
    let unroll_p = p <= 8;

    let _ = writeln!(
        c,
        "static uint32_t s_{prefix}_locate_law(const {prefix}_scalar_t *const theta)"
    );
    let _ = writeln!(c, "{{");
    if fbst.nodes.is_empty() {
        let _ = writeln!(c, "    (void)theta;");
        let _ = writeln!(c, "    return {}U;", fbst.root);
        let _ = writeln!(c, "}}");
        let _ = writeln!(c);
        return Ok(());
    }

    if unroll_p {
        for j in 0..p {
            let has_shift = fbst.use_shift && fbst.theta_shift[j] != 0.0;
            if fbst.boundary_policy == CodegenBoundaryPolicy::ClampDomain {
                let lo_lit = format_scalar(prep.dom_lo[j], scalar, "dom_lo")?;
                let hi_lit = format_scalar(prep.dom_hi[j], scalar, "dom_hi")?;
                let _ = writeln!(c, "    {prefix}_scalar_t t{j} = theta[{j}U];");
                let _ = writeln!(c, "    if (t{j} < {lo_lit}) {{ t{j} = {lo_lit}; }}");
                let _ = writeln!(c, "    else if (t{j} > {hi_lit}) {{ t{j} = {hi_lit}; }}");
                if has_shift {
                    let sh_lit = format_scalar(fbst.theta_shift[j], scalar, "theta_shift")?;
                    let _ = writeln!(c, "    t{j} -= {sh_lit};");
                }
            } else if has_shift {
                let sh_lit = format_scalar(fbst.theta_shift[j], scalar, "theta_shift")?;
                let _ = writeln!(
                    c,
                    "    const {prefix}_scalar_t t{j} = theta[{j}U] - {sh_lit};"
                );
            } else {
                let _ = writeln!(c, "    const {prefix}_scalar_t t{j} = theta[{j}U];");
            }
        }
    } else {
        let needs_work =
            fbst.use_shift || fbst.boundary_policy == CodegenBoundaryPolicy::ClampDomain;
        if needs_work {
            let _ = writeln!(c, "    {prefix}_scalar_t th_work[{upper}_N_PARAMS];");
            let _ = writeln!(c, "    const {prefix}_scalar_t *const t_ptr = th_work;");
            let _ = writeln!(c, "    size_t j;");
        } else {
            let _ = writeln!(c, "    const {prefix}_scalar_t *const t_ptr = theta;");
        }
    }
    let _ = writeln!(c, "    uint32_t cur = {}U;", fbst.root);
    let _ = writeln!(c);

    if !unroll_p && (fbst.use_shift || fbst.boundary_policy == CodegenBoundaryPolicy::ClampDomain) {
        let _ = writeln!(c, "    for (j = 0U; j < {upper}_N_PARAMS; ++j) {{");
        let _ = writeln!(c, "        {prefix}_scalar_t tj = theta[j];");
        if fbst.boundary_policy == CodegenBoundaryPolicy::ClampDomain {
            let _ = writeln!(c, "        if (tj < s_{prefix}_dom_lo[j]) {{");
            let _ = writeln!(c, "            tj = s_{prefix}_dom_lo[j];");
            let _ = writeln!(c, "        }} else if (tj > s_{prefix}_dom_hi[j]) {{");
            let _ = writeln!(c, "            tj = s_{prefix}_dom_hi[j];");
            let _ = writeln!(c, "        }}");
        }
        if fbst.use_shift {
            let _ = writeln!(c, "        tj -= s_{prefix}_theta_shift[j];");
        }
        let _ = writeln!(c, "        th_work[j] = tj;");
        let _ = writeln!(c, "    }}");
    }

    let _ = writeln!(c, "    while (cur < {upper}_FAST_BST_N_NODES) {{");
    let _ = writeln!(
        c,
        "        const {prefix}_fbst_node_t *const nd = &s_{prefix}_fbst_nodes[cur];"
    );
    let _ = writeln!(
        c,
        "        const {prefix}_store_t *const pl = &s_{prefix}_fbst_planes[(size_t)nd->plane_id * ({upper}_N_PARAMS + 1U)];"
    );
    if unroll_p {
        let mut dot_expr = format!("(({store_cast}pl[0U]) * t0)");
        for j in 1..p {
            let _ = write!(dot_expr, " + (({store_cast}pl[{j}U]) * t{j})");
        }
        let _ = writeln!(c, "        const {prefix}_scalar_t dot = {dot_expr};");
    } else {
        let _ = writeln!(
            c,
            "        {prefix}_scalar_t dot = ({store_cast}pl[0U]) * t_ptr[0U];"
        );
        let _ = writeln!(c, "        size_t d;");
        let _ = writeln!(c, "        for (d = 1U; d < {upper}_N_PARAMS; ++d) {{");
        let _ = writeln!(c, "            dot += ({store_cast}pl[d]) * t_ptr[d];");
        let _ = writeln!(c, "        }}");
    }
    let _ = writeln!(
        c,
        "        cur = (uint32_t)nd->ch[(dot <= ({store_cast}pl[{upper}_N_PARAMS])) ? 1U : 0U];"
    );
    let _ = writeln!(c, "    }}");
    let _ = writeln!(c, "    return cur - (uint32_t){upper}_FAST_BST_N_NODES;");
    let _ = writeln!(c, "}}");
    let _ = writeln!(c);
    Ok(())
}
