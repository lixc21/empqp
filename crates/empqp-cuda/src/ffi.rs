//! Raw FFI declarations matching `cuda/empqp_cuda_api.h`.

#[cfg(feature = "cuda")]
use std::ffi::{c_char, c_void};

#[cfg(feature = "cuda")]
#[repr(C)]
pub struct EmpqpCudaDeviceTable {
    _private: [u8; 0],
}

#[cfg(feature = "cuda")]
#[repr(C)]
#[derive(Copy, Clone)]
pub struct EmpqpCudaDeviceInfoRaw {
    pub name: [c_char; 256],
    pub device_id: i32,
    pub sm_count: i32,
    pub compute_major: i32,
    pub compute_minor: i32,
    pub max_smem_per_block: i32,
    pub max_smem_optin: i32,
    pub l2_cache_bytes: i32,
    pub total_vram_bytes: u64,
}

#[cfg(feature = "cuda")]
#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct EmpqpCudaTimingRaw {
    pub h2d_ms: f64,
    pub kernel_ms: f64,
    pub d2h_ms: f64,
    pub total_ms: f64,
}

#[cfg(feature = "cuda")]
#[repr(C)]
pub struct EmpqpCudaHostTableRaw {
    pub n: u32,
    pub p: u32,
    pub n_regions: u32,
    pub n_bvh_nodes: u32,
    pub n_internal_nodes: u32,
    pub n_halfspaces: u32,
    pub precision: u32,
    pub has_primal_laws: u32,
    pub max_bvh_depth: u32,

    pub tol_f64: f64,
    pub strict_cutoff_f64: f64,
    pub tol_f32: f32,
    pub screen_tol_f32: f32,
    pub strict_cutoff_f32: f32,

    pub theta_center_f64: *const f64,
    pub theta_inv_scale_f64: *const f64,
    pub theta_center_f32: *const f32,
    pub theta_inv_scale_f32: *const f32,

    pub bvh_meta: *const u32,
    pub reg_hs_start: *const u32,
    pub reg_hs_len_iso: *const u32,
    pub reg_orig_id: *const u32,

    pub bvh_bounds_f32: *const f32,
    pub bvh_slabs_f32: *const f32,
    pub reg_bounds_f32: *const f32,
    pub halfspaces_f32: *const f32,
    pub laws_f32: *const f32,

    pub bvh_bounds_f64: *const f64,
    pub bvh_slabs_f64: *const f64,
    pub reg_bounds_f64: *const f64,
    pub halfspaces_f64: *const f64,
    pub laws_f64: *const f64,
}

#[cfg(feature = "cuda")]
#[allow(dead_code)]
extern "C" {
    pub fn empqp_cuda_error_string(err_code: i32) -> *const c_char;
    pub fn empqp_cuda_get_device_count(out_count: *mut i32) -> i32;
    pub fn empqp_cuda_get_device_info(device_id: i32, out_info: *mut EmpqpCudaDeviceInfoRaw)
        -> i32;

    pub fn empqp_cuda_table_create(
        host: *const EmpqpCudaHostTableRaw,
        device_id: i32,
        out_table: *mut *mut EmpqpCudaDeviceTable,
    ) -> i32;
    pub fn empqp_cuda_table_destroy(table: *mut EmpqpCudaDeviceTable);

    pub fn empqp_cuda_table_kernel_path(table: *const EmpqpCudaDeviceTable) -> u32;
    pub fn empqp_cuda_table_vram_bytes(table: *const EmpqpCudaDeviceTable) -> u64;
    pub fn empqp_cuda_table_smem_bytes(table: *const EmpqpCudaDeviceTable) -> u64;

    pub fn empqp_cuda_eval_batch_device_f32(
        table: *const EmpqpCudaDeviceTable,
        d_theta: *const f32,
        n_batch: usize,
        d_z_out: *mut f32,
        d_region_ids_opt: *mut u32,
        d_status_opt: *mut u8,
        d_fz_out_opt: *mut f32,
        cuda_stream: *mut c_void,
        timing_out: *mut EmpqpCudaTimingRaw,
    ) -> i32;

    pub fn empqp_cuda_eval_batch_device_f64(
        table: *const EmpqpCudaDeviceTable,
        d_theta: *const f64,
        n_batch: usize,
        d_z_out: *mut f64,
        d_region_ids_opt: *mut u32,
        d_status_opt: *mut u8,
        d_fz_out_opt: *mut f64,
        cuda_stream: *mut c_void,
        timing_out: *mut EmpqpCudaTimingRaw,
    ) -> i32;

    pub fn empqp_cuda_eval_batch_host_f32(
        table: *mut EmpqpCudaDeviceTable,
        h_theta: *const f32,
        n_batch: usize,
        h_z_out: *mut f32,
        h_region_ids_opt: *mut u32,
        h_status_opt: *mut u8,
        h_fz_out_opt: *mut f32,
        timing_out: *mut EmpqpCudaTimingRaw,
    ) -> i32;

    pub fn empqp_cuda_eval_batch_host_f64(
        table: *mut EmpqpCudaDeviceTable,
        h_theta: *const f64,
        n_batch: usize,
        h_z_out: *mut f64,
        h_region_ids_opt: *mut u32,
        h_status_opt: *mut u8,
        h_fz_out_opt: *mut f64,
        timing_out: *mut EmpqpCudaTimingRaw,
    ) -> i32;

    pub fn empqp_cuda_malloc(out_ptr: *mut *mut c_void, bytes: usize) -> i32;
    pub fn empqp_cuda_free(ptr: *mut c_void) -> i32;
    pub fn empqp_cuda_memcpy_h2d(
        dst_dev: *mut c_void,
        src_host: *const c_void,
        bytes: usize,
    ) -> i32;
    pub fn empqp_cuda_memcpy_d2h(
        dst_host: *mut c_void,
        src_dev: *const c_void,
        bytes: usize,
    ) -> i32;
    pub fn empqp_cuda_device_sync() -> i32;
    pub fn empqp_cuda_host_alloc(out_ptr: *mut *mut c_void, bytes: usize) -> i32;
    pub fn empqp_cuda_host_free(ptr: *mut c_void) -> i32;

    pub fn empqp_cuda_pareto_create(
        host: *const EmpqpCudaParetoHostRaw,
        device_id: i32,
        out_table: *mut *mut EmpqpCudaParetoTableRaw,
    ) -> i32;
    pub fn empqp_cuda_pareto_destroy(table: *mut EmpqpCudaParetoTableRaw);
    pub fn empqp_cuda_pareto_vram_bytes(table: *const EmpqpCudaParetoTableRaw) -> u64;

    pub fn empqp_cuda_pareto_eval_device_f64(
        table: *mut EmpqpCudaParetoTableRaw,
        d_theta: *const f64,
        n_batch: usize,
        d_z_out: *mut f64,
        d_orig_region_opt: *mut u32,
        cuda_stream: *mut c_void,
        timing_out: *mut EmpqpCudaParetoTimingRaw,
    ) -> i32;

    pub fn empqp_cuda_pareto_eval_device_warm_f64(
        table: *mut EmpqpCudaParetoTableRaw,
        d_theta: *const f64,
        n_batch: usize,
        d_prev_slot_opt: *const u32,
        d_z_out: *mut f64,
        d_orig_region_opt: *mut u32,
        d_jac_out_opt: *mut f64,
        cuda_stream: *mut c_void,
        timing_out: *mut EmpqpCudaParetoTimingRaw,
    ) -> i32;

    pub fn empqp_cuda_pareto_eval_device_warm_f32(
        table: *mut EmpqpCudaParetoTableRaw,
        d_theta: *const f32,
        n_batch: usize,
        d_prev_slot_opt: *const u32,
        d_z_out: *mut f32,
        d_orig_region_opt: *mut u32,
        d_jac_out_opt: *mut f32,
        cuda_stream: *mut c_void,
        timing_out: *mut EmpqpCudaParetoTimingRaw,
    ) -> i32;

    pub fn empqp_cuda_pareto_eval_host_f64(
        table: *mut EmpqpCudaParetoTableRaw,
        h_theta: *const f64,
        n_batch: usize,
        h_z_out: *mut f64,
        h_orig_region_opt: *mut u32,
        h_status_opt: *mut u8,
        is_pinned_io: u32,
        timing_out: *mut EmpqpCudaTimingRaw,
    ) -> i32;

    pub fn empqp_cuda_pareto_eval_host_warm_f64(
        table: *mut EmpqpCudaParetoTableRaw,
        h_theta: *const f64,
        n_batch: usize,
        h_prev_slot_opt: *const u32,
        h_z_out: *mut f64,
        h_orig_region_opt: *mut u32,
        h_status_opt: *mut u8,
        h_jac_out_opt: *mut f64,
        is_pinned_io: u32,
        timing_out: *mut EmpqpCudaTimingRaw,
    ) -> i32;

    pub fn empqp_cuda_pareto_eval_host_f32_io(
        table: *mut EmpqpCudaParetoTableRaw,
        h_theta: *const f32,
        n_batch: usize,
        h_z_out: *mut f32,
        h_orig_region_opt: *mut u32,
        h_status_opt: *mut u8,
        is_pinned_io: u32,
        timing_out: *mut EmpqpCudaTimingRaw,
    ) -> i32;

    pub fn empqp_cuda_pareto_eval_host_warm_f32_io(
        table: *mut EmpqpCudaParetoTableRaw,
        h_theta: *const f32,
        n_batch: usize,
        h_prev_slot_opt: *const u32,
        h_z_out: *mut f32,
        h_orig_region_opt: *mut u32,
        h_status_opt: *mut u8,
        h_jac_out_opt: *mut f32,
        is_pinned_io: u32,
        timing_out: *mut EmpqpCudaTimingRaw,
    ) -> i32;
}

#[cfg(feature = "cuda")]
#[repr(C)]
pub struct EmpqpCudaParetoTableRaw {
    _private: [u8; 0],
}

#[cfg(feature = "cuda")]
#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct EmpqpCudaParetoTimingRaw {
    pub total_ms: f64,
    pub route_ms: f64,
    pub sort_ms: f64,
    pub leaf8_hot_ms: f64,
    pub extra_nbr_esc_ms: f64,
    pub p2_trav_ms: f64,
    pub p2_cert_ms: f64,
    pub p2_retry_ms: f64,
    pub n_miss1: u32,
    pub n_esc: u32,
    pub n_p2_miss: u32,
    pub n_p2_retry: u32,
    pub n_warm_hits: u32,
    pub _pad: u32,
}

#[cfg(feature = "cuda")]
#[repr(C)]
pub struct EmpqpCudaParetoHostRaw {
    pub n: u32,
    pub m: u32,
    pub p: u32,
    pub n_eq: u32,
    pub n_red: u32,
    pub n_pad: u32,
    pub m_pad: u32,
    pub n_regions: u32,

    pub tol_f64: f64,
    pub max_ru_est: f64,
    pub g_max_abs: f64,
    pub g_stat_err: f64,
    pub xe_stat_err: f64,
    pub m_max_abs: f64,
    pub tol_f32: f32,
    pub well_conditioned_ru: u32,
    pub well_conditioned_h: u32,
    pub force_qr: u32,
    pub has_qp_core: u32,
    pub has_exact_hrep: u32,
    pub has_primal_laws: u32,
    pub as_mode: u32,

    pub theta_center_f64: *const f64,
    pub theta_inv_scale_f64: *const f64,
    pub theta_scale_eff_f64: *const f64,

    pub k_th: u32,
    pub dom_lo_f64: *const f64,
    pub dom_hi_f64: *const f64,
    pub ath_rows_f64: *const f64,
    pub bth_vals_f64: *const f64,
    pub ath_inv_norm_box_f64: *const f64,

    pub has_super_tree: u32,
    pub super_use_i16: u32,
    pub p1_root: u32,
    pub p1_n_nodes: u32,
    pub p1_n_leaves: u32,
    pub p1_max_super_depth: u32,
    pub s0_hot_cap: u32,
    pub s0_cold_cap: u32,
    pub nbr_flips: u32,
    pub nbr_hot_cap: u32,
    pub nbr_cold_cap: u32,
    pub super_n_extra: u32,
    pub super_nodes_i16: *const u8,
    pub super_f32_planes: *const f32,
    pub super_f32_meta: *const u8,
    pub super_leaves8: *const u32,
    pub super_leaf_extra_off: *const u32,
    pub super_leaf_hot_end: *const u32,
    pub super_leaf_extra: *const u32,

    pub k_hot: u32,
    pub k_l3: u32,
    pub hot_n_l3_facets: u32,
    pub hot_warm_compact6: u32,
    pub hot_n_warm_facets: u32,
    pub hot_law_mode: u32,
    pub r1_n_roots: u32,
    pub r1_n_children: u32,
    pub r1_child_stride: u32,

    pub hot_li: *const u32,
    pub hot_orig_reg: *const u32,
    pub hot_l3_hdr: *const u32,
    pub hot_l3_facets_f32: *const f32,
    pub hot_warm_hdr6: *const u8,
    pub hot_warm_facets16: *const u8,
    pub hot_warm_wc_gen: *const f32,
    pub hot_warm_hdr_gen: *const u32,
    pub hot_warm_neg_b_gen: *const f32,
    pub hot_warm_a_i16_gen: *const i16,

    pub hot_laws_f64: *const f64,
    pub r1_reg_meta: *const u32,
    pub r1_root_laws_f64: *const f64,
    pub r1_child_parent: *const u32,
    pub r1_child_data_f64: *const f64,

    pub cold_enabled: u32,
    pub cold_chunk_shift: u32,
    pub cold_n_chunks: u32,
    pub cold_n_facets: u32,
    pub cold_compact6: u32,
    pub li_cold_off: *const u32,
    pub li_hot_or_nf: *const u32,
    pub orig_to_li: *const u32,
    pub cold_chunk_centers: *const f32,
    pub cold_facets8: *const u8,
    pub cold_neg_b_f16_gen: *const u16,
    pub cold_a_i8_gen: *const i8,

    pub bvh_k: u32,
    pub bvh_kp: u32,
    pub bvh_leaf_k: u32,
    pub bvh_leaf_kp: u32,
    pub bvh_qmode: u32,
    pub bvh_leaf_filter: u32,
    pub bvh_root: u32,
    pub bvh_n_nodes: u32,
    pub bvh_node_stride: u32,
    pub bvh_max_depth: u32,
    pub bvh_n_u8_leaves: u32,
    pub bvh_leaf_plo_pinv_len: u32,

    pub bvh_d_t_f64: *const f64,
    pub bvh_global_lo_pad: *const f64,
    pub bvh_q_scale_pad: *const f64,
    pub bvh_node_buf: *const u8,
    pub bvh_leaf_i16_bounds: *const i16,
    pub bvh_leaf_meta_u8: *const u32,
    pub bvh_leaf_plo_pinv: *const f32,
    pub bvh_leaf_u8_bounds: *const u8,
    pub bvh_leaf_orig_reg: *const u32,

    pub leaf_as_n_idx: u32,
    pub leaf_mask64: *const u64,
    pub leaf_mask128: *const u64,
    pub leaf_as_off: *const u32,
    pub leaf_as_u8: *const u8,
    pub leaf_as_u32: *const u32,
    pub leaf_ldlt_banach_bf16: *const u32,

    pub h_f64: *const f64,
    pub f0_f64: *const f64,
    pub f_f64: *const f64,
    pub a_f64: *const f64,
    pub b0_f64: *const f64,
    pub b_f64: *const f64,
    pub eq: *const u32,
    pub is_eq: *const i32,
    pub m_f64: *const f64,
    pub g_f64: *const f64,
    pub xe0_f64: *const f64,
    pub xe_f64: *const f64,
    pub ru0_f64: *const f64,
    pub ru_t_f64: *const f64,
    pub lame0_f64: *const f64,
    pub lame_f64: *const f64,
    pub me_inv_ae_hinv_at: *const f64,
    pub a_u_f64: *const f64,
    pub w0_f64: *const f64,
    pub w_th_f64: *const f64,
    pub row_norm_f64: *const f64,
    pub z_unc_c_f64: *const f64,
    pub z_unc_th_f64: *const f64,
    pub t_u_f64: *const f64,
    pub m_f32: *const f32,
    pub ru0_f32: *const f32,
    pub ru_t_f32: *const f32,

    pub exact_n_hs: u32,
    pub exact_hs_offsets: *const u64,
    pub exact_a_hat_f64: *const f64,
    pub exact_b_hat_f64: *const f64,
    pub exact_f_z_f64: *const f64,
    pub exact_g_z_f64: *const f64,
}
