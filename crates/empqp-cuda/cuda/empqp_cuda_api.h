#ifndef EMPQP_CUDA_API_H
#define EMPQP_CUDA_API_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Precision modes */
#define EMPQP_CUDA_PREC_F32 0u
#define EMPQP_CUDA_PREC_F64 1u
#define EMPQP_CUDA_PREC_MIXED_F32_F64 2u

/* Automatic GPU kernel path selection */
#define EMPQP_CUDA_PATH_SMEM_RESIDENT 0u
#define EMPQP_CUDA_PATH_GLOBAL_L2_BVH 1u

/* Evaluation status codes (matching empqp_core::types::EvalStatus) */
#define EMPQP_STATUS_HIT_EXPLICIT 0u
#define EMPQP_STATUS_HIT_NEAREST 1u
#define EMPQP_STATUS_HIT_ONLINE 2u
#define EMPQP_STATUS_OUT_OF_DOMAIN 3u
#define EMPQP_STATUS_INFEASIBLE 4u
#define EMPQP_STATUS_NUMERICAL_ERROR 5u

/* Sentinel region ID when no explicit region matched */
#define EMPQP_REGION_NONE 0xFFFFFFFFu

/* BVH leaf bit in bvh_meta[2 * ni + 1] */
#define EMPQP_BVH_LEAF_BIT 0x80000000u

/* Missing child sentinel for internal BVH nodes (bit 31 == 0, unambiguous vs EMPQP_BVH_LEAF_BIT) */
#define EMPQP_BVH_CHILD_NONE 0x7FFFFFFFu

/* Region isolation flag bit in reg_hs_len_iso[r] */
#define EMPQP_REG_ISOLATED_BIT 0x80000000u

typedef struct EmpqpCudaDeviceTable EmpqpCudaDeviceTable;

typedef struct EmpqpCudaDeviceInfo {
    char name[256];
    int32_t device_id;
    int32_t sm_count;
    int32_t compute_major;
    int32_t compute_minor;
    int32_t max_smem_per_block;
    int32_t max_smem_optin;
    int32_t l2_cache_bytes;
    uint64_t total_vram_bytes;
} EmpqpCudaDeviceInfo;

typedef struct EmpqpCudaTiming {
    double h2d_ms;
    double kernel_ms;
    double d2h_ms;
    double total_ms;
} EmpqpCudaTiming;

typedef struct EmpqpCudaHostTable {
    uint32_t n;
    uint32_t p;
    uint32_t n_regions;
    uint32_t n_bvh_nodes;
    uint32_t n_internal_nodes;
    uint32_t n_halfspaces;
    uint32_t precision;
    uint32_t has_primal_laws;
    uint32_t max_bvh_depth;

    double tol_f64;
    double strict_cutoff_f64;
    float tol_f32;
    float screen_tol_f32;
    float strict_cutoff_f32;

    const double* theta_center_f64;
    const double* theta_inv_scale_f64;
    const float* theta_center_f32;
    const float* theta_inv_scale_f32;

    /* Flattened BVH & BVH-leaf-ordered region metadata.
     * Internal nodes are numbered [0, n_internal_nodes); leaf nodes [n_internal_nodes, n_bvh_nodes). */
    const uint32_t* bvh_meta;       /* [n_bvh_nodes * 2] */
    const uint32_t* reg_hs_start;   /* [n_regions] */
    const uint32_t* reg_hs_len_iso; /* [n_regions] */
    const uint32_t* reg_orig_id;    /* [n_regions] */

    /* FP32 payloads (non-null for F32 and MixedF32F64) */
    const float* bvh_bounds_f32; /* [n_bvh_nodes * p * 2] interleaved [lo_0, hi_0, ...] (node 0 = root) */
    const float* bvh_slabs_f32;  /* [n_internal_nodes * (p + 4)]: [w_0..w_{p-1}, l_min, l_max, r_min, r_max] */
    const float* reg_bounds_f32; /* [n_regions * p * 2] */
    const float* halfspaces_f32; /* [n_halfspaces * (p + 1)] */
    const float* laws_f32;       /* [n_regions * n * (p + 1)] (null for Mixed/no-laws) */

    /* FP64 payloads (non-null for F64 and MixedF32F64 as required) */
    const double* bvh_bounds_f64; /* [n_bvh_nodes * p * 2] (null for F32/Mixed) */
    const double* bvh_slabs_f64;  /* [n_internal_nodes * (p + 4)] (null for F32/Mixed) */
    const double* reg_bounds_f64; /* [n_regions * p * 2] (null for F32/Mixed) */
    const double* halfspaces_f64; /* [n_halfspaces * (p + 1)] (null for F32) */
    const double* laws_f64;       /* [n_regions * n * (p + 1)] (null for F32/no-laws) */
} EmpqpCudaHostTable;

/* Error reporting */
const char* empqp_cuda_error_string(int32_t err_code);
int32_t empqp_cuda_get_device_count(int32_t* out_count);
int32_t empqp_cuda_get_device_info(int32_t device_id, EmpqpCudaDeviceInfo* out_info);

/* Table lifecycle */
int32_t empqp_cuda_table_create(
    const EmpqpCudaHostTable* host,
    int32_t device_id,
    EmpqpCudaDeviceTable** out_table
);
void empqp_cuda_table_destroy(EmpqpCudaDeviceTable* table);

uint32_t empqp_cuda_table_kernel_path(const EmpqpCudaDeviceTable* table);
uint64_t empqp_cuda_table_vram_bytes(const EmpqpCudaDeviceTable* table);
uint64_t empqp_cuda_table_smem_bytes(const EmpqpCudaDeviceTable* table);

/* Zero-copy GPU-resident device-pointer evaluation (stream == NULL uses default stream 0). */
int32_t empqp_cuda_eval_batch_device_f32(
    const EmpqpCudaDeviceTable* table,
    const float* d_theta,
    size_t n_batch,
    float* d_z_out,
    uint32_t* d_region_ids_opt,
    uint8_t* d_status_opt,
    float* d_fz_out_opt,
    void* cuda_stream,
    EmpqpCudaTiming* timing_out
);

int32_t empqp_cuda_eval_batch_device_f64(
    const EmpqpCudaDeviceTable* table,
    const double* d_theta,
    size_t n_batch,
    double* d_z_out,
    uint32_t* d_region_ids_opt,
    uint8_t* d_status_opt,
    double* d_fz_out_opt,
    void* cuda_stream,
    EmpqpCudaTiming* timing_out
);

/* Host-staged pinned-memory evaluation with full H2D / Kernel / D2H timing breakdown. */
int32_t empqp_cuda_eval_batch_host_f32(
    EmpqpCudaDeviceTable* table,
    const float* h_theta,
    size_t n_batch,
    float* h_z_out,
    uint32_t* h_region_ids_opt,
    uint8_t* h_status_opt,
    float* h_fz_out_opt,
    EmpqpCudaTiming* timing_out
);

int32_t empqp_cuda_eval_batch_host_f64(
    EmpqpCudaDeviceTable* table,
    const double* h_theta,
    size_t n_batch,
    double* h_z_out,
    uint32_t* h_region_ids_opt,
    uint8_t* h_status_opt,
    double* h_fz_out_opt,
    EmpqpCudaTiming* timing_out
);

/* Minimal device memory & synchronization helpers for Rust tests/benchmarks */
int32_t empqp_cuda_malloc(void** out_ptr, size_t bytes);
int32_t empqp_cuda_free(void* ptr);
int32_t empqp_cuda_memcpy_h2d(void* dst_dev, const void* src_host, size_t bytes);
int32_t empqp_cuda_memcpy_d2h(void* dst_host, const void* src_dev, size_t bytes);
int32_t empqp_cuda_device_sync(void);
int32_t empqp_cuda_host_alloc(void** out_ptr, size_t bytes);
int32_t empqp_cuda_host_free(void* ptr);

/* ============================================================================
 * Pareto-Slim Multi-Stream Pinned Async Engine (ExactSearchIndex Direct Upload)
 * ============================================================================ */

typedef struct EmpqpCudaParetoTable EmpqpCudaParetoTable;

typedef struct EmpqpCudaParetoTiming {
    double total_ms;
    double route_ms;
    double sort_ms;
    double leaf8_hot_ms;
    double extra_nbr_esc_ms;
    double p2_trav_ms;
    double p2_cert_ms;
    double p2_retry_ms;
    uint32_t n_miss1;
    uint32_t n_esc;
    uint32_t n_p2_miss;
    uint32_t n_p2_retry;
    uint32_t n_warm_hits;
    uint32_t _pad;
} EmpqpCudaParetoTiming;

typedef struct EmpqpCudaParetoHost {
    /* Core problem & index dimensions */
    uint32_t n;
    uint32_t m;
    uint32_t p;
    uint32_t n_eq;
    uint32_t n_red;
    uint32_t n_pad;
    uint32_t m_pad;
    uint32_t n_regions;

    double tol_f64;
    double max_ru_est;
    double g_max_abs;
    double g_stat_err;
    double xe_stat_err;
    double m_max_abs;
    float tol_f32;
    uint32_t well_conditioned_ru;
    uint32_t well_conditioned_h;
    uint32_t force_qr;
    uint32_t has_qp_core;
    uint32_t has_exact_hrep;
    uint32_t has_primal_laws;
    uint32_t as_mode; /* 0=Mask64, 1=Mask128, 2=PackedU8, 3=PackedU32 */

    const double* theta_center_f64;    /* [p] */
    const double* theta_inv_scale_f64; /* [p] */
    const double* theta_scale_eff_f64; /* [p] or null (1/inv_scale fallback) */

    /* Full parameter-domain containment check: box [dom_lo, dom_hi] + A_th theta <= b_th */
    uint32_t k_th;
    const double* dom_lo_f64;          /* [p] or null */
    const double* dom_hi_f64;          /* [p] or null */
    const double* ath_rows_f64;        /* [k_th * p] when k_th > 0 */
    const double* bth_vals_f64;        /* [k_th] when k_th > 0 */
    const double* ath_inv_norm_box_f64;/* [k_th] when k_th > 0 */

    /* Pass-1 SuperTree (optional when nr <= 64) */
    uint32_t has_super_tree;
    uint32_t super_use_i16;
    uint32_t p1_root;
    uint32_t p1_n_nodes;
    uint32_t p1_n_leaves;
    uint32_t p1_max_super_depth;
    uint32_t s0_hot_cap;
    uint32_t s0_cold_cap;
    uint32_t nbr_flips;
    uint32_t nbr_hot_cap;
    uint32_t nbr_cold_cap;
    uint32_t super_n_extra;
    const uint8_t* super_nodes_i16;      /* [p1_n_nodes * 128] when super_use_i16 == 1 */
    const float* super_f32_planes;       /* [p1_n_nodes * (p + 1) * 8] when super_use_i16 == 0 */
    const uint8_t* super_f32_meta;       /* [p1_n_nodes * 16] when super_use_i16 == 0 */
    const uint32_t* super_leaves8;       /* [p1_n_leaves * 8] (hot_slot or 0x80000000|li) */
    const uint32_t* super_leaf_extra_off;/* [p1_n_leaves + 1] or null */
    const uint32_t* super_leaf_hot_end;  /* [p1_n_leaves] or null */
    const uint32_t* super_leaf_extra;    /* [super_n_extra] */

    /* ParetoHotAtlas (L3-Hot f32 + Warm-Hot i16/f32 + FullF64 / Rank1LawForest) */
    uint32_t k_hot;
    uint32_t k_l3;
    uint32_t hot_n_l3_facets;
    uint32_t hot_warm_compact6; /* 1 if p <= 6 (16B facets + 32B hdr), 0 if generic */
    uint32_t hot_n_warm_facets;
    uint32_t hot_law_mode;      /* 0 = FullF64, 1 = Rank1LawForest */
    uint32_t r1_n_roots;
    uint32_t r1_n_children;
    uint32_t r1_child_stride;

    const uint32_t* hot_li;             /* [k_hot] */
    const uint32_t* hot_orig_reg;       /* [k_hot] */
    const uint32_t* hot_l3_hdr;         /* [k_l3 * 2]: (fac_off, nf | bad_bit) */
    const float* hot_l3_facets_f32;     /* [hot_n_l3_facets * (p + 1)]: (neg_b, a_0..a_{p-1}) */
    const uint8_t* hot_warm_hdr6;       /* [k_warm * 32] when hot_warm_compact6 == 1 */
    const uint8_t* hot_warm_facets16;   /* [hot_n_warm_facets * 16] when hot_warm_compact6 == 1 */
    const float* hot_warm_wc_gen;       /* [k_warm * p] when hot_warm_compact6 == 0 */
    const uint32_t* hot_warm_hdr_gen;   /* [k_warm * 2] when hot_warm_compact6 == 0 */
    const float* hot_warm_neg_b_gen;    /* [hot_n_warm_facets] when hot_warm_compact6 == 0 */
    const int16_t* hot_warm_a_i16_gen;  /* [hot_n_warm_facets * p] when hot_warm_compact6 == 0 */

    const double* hot_laws_f64;         /* [k_hot * (p + 1) * n_pad] when hot_law_mode == 0 */
    const uint32_t* r1_reg_meta;        /* [k_hot] when hot_law_mode == 1 */
    const double* r1_root_laws_f64;     /* [r1_n_roots * (p + 1) * n_pad] */
    const uint32_t* r1_child_parent;    /* [r1_n_children] */
    const double* r1_child_data_f64;    /* [r1_n_children * r1_child_stride] */

    /* ColdHrepI8 (indexed directly by BVH li) */
    uint32_t cold_enabled;
    uint32_t cold_chunk_shift;
    uint32_t cold_n_chunks;
    uint32_t cold_n_facets;
    uint32_t cold_compact6; /* 1 if p <= 6 (8B facets), 0 if generic */
    const uint32_t* li_cold_off;        /* [n_regions]: full 32-bit cold facet offset */
    const uint32_t* li_hot_or_nf;       /* [n_regions]: bit31=1 -> hot_slot; bit31=0 -> cold facet count nf */
    const uint32_t* orig_to_li;         /* [n_regions]: inverse map orig_reg -> BVH li for O(1) warm-start */
    const float* cold_chunk_centers;    /* [cold_n_chunks * p] */
    const uint8_t* cold_facets8;        /* [cold_n_facets * 8] when cold_compact6 == 1 */
    const uint16_t* cold_neg_b_f16_gen; /* [cold_n_facets] when cold_compact6 == 0 */
    const int8_t* cold_a_i8_gen;        /* [cold_n_facets * p] when cold_compact6 == 0 */

    /* Pass-2 Zero-Dup 1.00x KdopBvh (zero-copy from ExactSearchIndex::kdop_bvh) */
    uint32_t bvh_k;
    uint32_t bvh_kp;
    uint32_t bvh_leaf_k;
    uint32_t bvh_leaf_kp;
    uint32_t bvh_qmode;       /* 0 = I16, 1 = U8Cw */
    uint32_t bvh_leaf_filter; /* 0 = None, 1 = I16Global, 2 = U8Local */
    uint32_t bvh_root;
    uint32_t bvh_n_nodes;
    uint32_t bvh_node_stride;
    uint32_t bvh_max_depth;
    uint32_t bvh_n_u8_leaves;
    uint32_t bvh_leaf_plo_pinv_len;

    const double* bvh_d_t_f64;          /* [p * bvh_kp] */
    const double* bvh_global_lo_pad;    /* [bvh_kp] */
    const double* bvh_q_scale_pad;      /* [bvh_kp] */
    const uint8_t* bvh_node_buf;        /* [bvh_n_nodes * bvh_node_stride] */
    const int16_t* bvh_leaf_i16_bounds; /* [n_regions * 2 * bvh_leaf_kp] or null */
    const uint32_t* bvh_leaf_meta_u8;   /* [bvh_n_u8_leaves * 4] or null */
    const float* bvh_leaf_plo_pinv;     /* [bvh_leaf_plo_pinv_len] or null */
    const uint8_t* bvh_leaf_u8_bounds;  /* [n_regions * 2 * bvh_leaf_kp] or null */
    const uint32_t* bvh_leaf_orig_reg;  /* [n_regions] */

    /* Active Sets (indexed directly by BVH li) */
    uint32_t leaf_as_n_idx;
    const uint64_t* leaf_mask64;          /* [n_regions] when as_mode == 0 */
    const uint64_t* leaf_mask128;         /* [n_regions * 2] when as_mode == 1 */
    const uint32_t* leaf_as_off;          /* [n_regions + 1] when as_mode == 2 or 3 */
    const uint8_t* leaf_as_u8;            /* [leaf_as_n_idx] when as_mode == 2 */
    const uint32_t* leaf_as_u32;          /* [leaf_as_n_idx] when as_mode == 3 */
    const uint32_t* leaf_ldlt_banach_bf16;/* [n_regions] or null (offline BF16 Banach LDLT hints) */

    /* Exact FP64 SchurQpCore + Whitened LDP (when has_qp_core == 1) */
    const double* H_f64;             /* [n * n] */
    const double* f0_f64;            /* [n] */
    const double* F_f64;             /* [n * p] */
    const double* A_f64;             /* [m * n] */
    const double* b0_f64;            /* [m] */
    const double* B_f64;             /* [m * p] */
    const uint32_t* eq;              /* [n_eq] */
    const int32_t* is_eq;            /* [m] */
    const double* M_f64;             /* [m * m_pad] */
    const double* G_f64;             /* [m * n] */
    const double* xe0_f64;           /* [n] */
    const double* Xe_f64;            /* [n * p] */
    const double* ru0_f64;           /* [m_pad] */
    const double* Ru_T_f64;          /* [p * m_pad] */
    const double* lame0_f64;         /* [n_eq] */
    const double* Lame_f64;          /* [n_eq * p] */
    const double* Me_inv_AeHinvAT;   /* [n_eq * m] */
    const double* A_u_f64;           /* [m * n_red] */
    const double* w0_f64;            /* [m] */
    const double* W_th_f64;          /* [m * p] */
    const double* row_norm_f64;      /* [m] */
    const double* z_unc_c_f64;       /* [n] */
    const double* Z_unc_th_f64;      /* [n * p] */
    const double* T_u_f64;           /* [n * n_red] */
    const float* M_f32;              /* [m * m_pad] when has_qp_core && m <= 128 && m_pad <= 128, else null */
    const float* ru0_f32;            /* [m_pad] when has_qp_core && m <= 128 && m_pad <= 128, else null */
    const float* Ru_T_f32;           /* [p * m_pad] when has_qp_core && m <= 128 && m_pad <= 128, else null */

    /* Optional Exact Centered f64 H-rep Fallback (when has_qp_core == 0) */
    uint32_t exact_n_hs;
    const uint64_t* exact_hs_offsets;/* [n_regions + 1] (orig_r indexed) */
    const double* exact_a_hat_f64;   /* [exact_n_hs * p] */
    const double* exact_b_hat_f64;   /* [exact_n_hs] */
    const double* exact_f_z_f64;     /* [n_regions * n * p] or null */
    const double* exact_g_z_f64;     /* [n_regions * n] or null */
} EmpqpCudaParetoHost;

int32_t empqp_cuda_pareto_create(
    const EmpqpCudaParetoHost* host,
    int32_t device_id,
    EmpqpCudaParetoTable** out_table
);
void empqp_cuda_pareto_destroy(EmpqpCudaParetoTable* table);
uint64_t empqp_cuda_pareto_vram_bytes(const EmpqpCudaParetoTable* table);

/* Zero-copy GPU-resident evaluation on device pointers (stream == NULL uses default stream 0). */
int32_t empqp_cuda_pareto_eval_device_f64(
    EmpqpCudaParetoTable* table,
    const double* d_theta,
    size_t n_batch,
    double* d_z_out,
    uint32_t* d_orig_region_opt,
    void* cuda_stream,
    EmpqpCudaParetoTiming* timing_out
);

/* Zero-copy GPU-resident FP64 evaluation with optional O(1) warm-start `d_prev_slot_opt`
 * (previous original region IDs) and optional analytical Jacobian `d_jac_out_opt` ([B, n, p]). */
int32_t empqp_cuda_pareto_eval_device_warm_f64(
    EmpqpCudaParetoTable* table,
    const double* d_theta,
    size_t n_batch,
    const uint32_t* d_prev_slot_opt,
    double* d_z_out,
    uint32_t* d_orig_region_opt,
    double* d_jac_out_opt,
    void* cuda_stream,
    EmpqpCudaParetoTiming* timing_out
);

/* Zero-copy GPU-resident FP32-I/O evaluation (exact internal FP64 certification) with optional
 * O(1) warm-start `d_prev_slot_opt` and optional analytical Jacobian `d_jac_out_opt` ([B, n, p]). */
int32_t empqp_cuda_pareto_eval_device_warm_f32(
    EmpqpCudaParetoTable* table,
    const float* d_theta,
    size_t n_batch,
    const uint32_t* d_prev_slot_opt,
    float* d_z_out,
    uint32_t* d_orig_region_opt,
    float* d_jac_out_opt,
    void* cuda_stream,
    EmpqpCudaParetoTiming* timing_out
);

/* 4-Stream Pinned Double-Buffered Host-to-Device-to-Host Pipeline (pageable or pinned host slices). */
int32_t empqp_cuda_pareto_eval_host_f64(
    EmpqpCudaParetoTable* table,
    const double* h_theta,
    size_t n_batch,
    double* h_z_out,
    uint32_t* h_orig_region_opt,
    uint8_t* h_status_opt,
    uint32_t is_pinned_io,
    EmpqpCudaTiming* timing_out
);

/* 4-Stream Pinned FP64 Host Pipeline with optional warm-start and optional analytical Jacobian. */
int32_t empqp_cuda_pareto_eval_host_warm_f64(
    EmpqpCudaParetoTable* table,
    const double* h_theta,
    size_t n_batch,
    const uint32_t* h_prev_slot_opt,
    double* h_z_out,
    uint32_t* h_orig_region_opt,
    uint8_t* h_status_opt,
    double* h_jac_out_opt,
    uint32_t is_pinned_io,
    EmpqpCudaTiming* timing_out
);

/* 4-Stream Pinned FP32-I/O Pipeline (exact internal FP64 certification, half PCIe bandwidth). */
int32_t empqp_cuda_pareto_eval_host_f32_io(
    EmpqpCudaParetoTable* table,
    const float* h_theta,
    size_t n_batch,
    float* h_z_out,
    uint32_t* h_orig_region_opt,
    uint8_t* h_status_opt,
    uint32_t is_pinned_io,
    EmpqpCudaTiming* timing_out
);

/* 4-Stream Pinned FP32-I/O Host Pipeline with optional warm-start and optional analytical Jacobian. */
int32_t empqp_cuda_pareto_eval_host_warm_f32_io(
    EmpqpCudaParetoTable* table,
    const float* h_theta,
    size_t n_batch,
    const uint32_t* h_prev_slot_opt,
    float* h_z_out,
    uint32_t* h_orig_region_opt,
    uint8_t* h_status_opt,
    float* h_jac_out_opt,
    uint32_t is_pinned_io,
    EmpqpCudaTiming* timing_out
);

#ifdef __cplusplus
}
#endif

#endif /* EMPQP_CUDA_API_H */
