#include "empqp_cuda_api.h"
#include "empqp_cuda_common.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cub/cub.cuh>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <type_traits>
#include <vector>

namespace {

using empqp_cuda_common::ScopedCudaDevice;

constexpr uint32_t kBvhEmptyChild = 0xFFFFFFFFu;
constexpr uint32_t kHotSolvedBit  = 0x80000000u;
constexpr uint32_t kBadLawBit     = 0x80000000u;
constexpr uint32_t kNonFiniteKey  = 0xFFFFFFFEu;
constexpr uint32_t kBanachBf16Uncertified = 0x7F800000u;
constexpr uint32_t kBanachBf16NotComputed = 0xFFFFFFFFu;
constexpr int kP2TopK             = 24;
constexpr int kP2BvhStackCap      = 256;
constexpr int kMaxRank1Depth      = 16;
constexpr int kDynMaxP            = 32;
constexpr int kDynMaxN            = 32;
constexpr int kDynMaxKp           = 64;
constexpr int kMaxDegAct          = 64;
constexpr int kNumStreams         = 4;
constexpr int kNumCounters        = 10; // 0:m1 1:esc 2:p2m 3:ret 4:wm 5:s3_cur 6:p2t_cur 7:ood 8:s5c_cur 9:rsv
constexpr int kCntStrideU32       = 32; // 128 B = 1 GPU L2 cache line per counter (zero false sharing)
constexpr size_t kCntsBytes       = (size_t)kNumCounters * (size_t)kCntStrideU32 * sizeof(uint32_t);
constexpr size_t kDefaultChunk    = 262144u;
constexpr size_t kMaxBatchSize    = static_cast<size_t>(std::numeric_limits<int32_t>::max() - 1024);

__host__ __device__ __forceinline__ int cnt_off(int idx) {
    return idx * kCntStrideU32;
}

struct alignas(64) GpuSuperNode8I16 {
    int16_t hp[7][8];
    uint32_t internal_base;
    uint32_t leaf_base;
    uint8_t child_meta[8];
};
static_assert(sizeof(GpuSuperNode8I16) == 128, "GpuSuperNode8I16 == 128B");

struct alignas(4) GpuSuperNodeMeta {
    uint32_t internal_base;
    uint32_t leaf_base;
    uint8_t child_meta[8];
};
static_assert(sizeof(GpuSuperNodeMeta) == 16, "GpuSuperNodeMeta == 16B");

struct alignas(32) GpuLeaf8 {
    uint32_t cand[8];
};
static_assert(sizeof(GpuLeaf8) == 32, "GpuLeaf8 == 32B");

struct alignas(32) GpuWarmHdr6 {
    float wc[6];
    uint32_t fac_off;
    uint32_t nf_flags;
};
static_assert(sizeof(GpuWarmHdr6) == 32, "GpuWarmHdr6 == 32B");

struct alignas(16) GpuWarmFacet16 {
    float neg_b;
    int16_t a[6];
};
static_assert(sizeof(GpuWarmFacet16) == 16, "GpuWarmFacet16 == 16B");

struct alignas(8) GpuColdFacet8 {
    uint16_t neg_b_f16;
    int8_t a[6];
};
static_assert(sizeof(GpuColdFacet8) == 8, "GpuColdFacet8 == 8B");

struct alignas(16) GpuLeafMetaU8 {
    uint32_t start;
    uint32_t count;
    uint32_t plo_off;
    uint32_t pad;
};
static_assert(sizeof(GpuLeafMetaU8) == 16, "GpuLeafMetaU8 == 16B");

struct DevParetoIdx {
    int n, m, p, n_eq, n_red, n_pad, m_pad;
    uint32_t nr;
    double tol_f64;
    float tol_f32;
    double h_inf_norm;
    double a_inf_norm;
    double max_ru_est;
    double g_max_abs;
    double g_stat_err;
    double xe_stat_err;
    double m_max_abs;
    int well_conditioned_ru;
    int well_conditioned_h;
    int force_qr;
    int has_qp_core;
    int has_exact_hrep;
    int has_primal_laws;
    int as_mode;

    const double* tc;
    const double* inv_ts;

    // Parameter-domain containment check: pre-padded box [dom_lo_pad, dom_hi_pad] + A_th theta <= b_th
    int k_th;
    const double* dom_lo_pad;
    const double* dom_hi_pad;
    const double* ath_rows;
    const double* bth_vals;
    const double* ath_inv_norm_box;

    // Pass-1 SuperTree
    int has_super_tree;
    int super_use_i16;
    uint32_t p1_root;
    uint32_t p1_n_leaves;
    int s0_hot_cap, s0_cold_cap, nbr_flips, nbr_hot_cap, nbr_cold_cap;
    const GpuSuperNode8I16* nodes_i16;
    const float* f32_planes;
    const GpuSuperNodeMeta* f32_meta;
    const GpuLeaf8* leaves8;
    const uint32_t* leaf_extra_off;
    const uint32_t* leaf_hot_end;
    const uint32_t* leaf_extra;

    // ParetoHotAtlas
    uint32_t k_hot, k_l3;
    int hot_warm_compact6;
    int hot_law_mode;
    uint32_t r1_n_roots;
    uint32_t r1_n_children;
    int r1_child_stride;
    const uint32_t* hot_li;
    const uint32_t* hot_orig_reg;
    const uint32_t* hot_l3_hdr;
    const float* hot_l3_facets_f32;
    const GpuWarmHdr6* hot_warm_hdr6;
    const GpuWarmFacet16* hot_warm_facets16;
    const float* hot_warm_wc_gen;
    const uint32_t* hot_warm_hdr_gen;
    const float* hot_warm_neg_b_gen;
    const int16_t* hot_warm_a_i16_gen;

    const double* hot_laws_f64;
    const uint32_t* r1_reg_meta;
    const double* r1_root_laws_f64;
    const uint32_t* r1_child_parent;
    const double* r1_child_data_f64;

    // ColdHrepI8 + packed per-li metadata (.x = li_hot_or_nf, .y = li_cold_off)
    // and 1-table O(1) warm-start lookup orig_warm_meta[orig_r]
    int cold_enabled;
    int cold_chunk_shift;
    int cold_compact6;
    const uint2* li_meta;
    const uint2* orig_warm_meta;
    const float* cold_chunk_centers;
    const GpuColdFacet8* cold_facets8;
    const uint16_t* cold_neg_b_f16_gen;
    const int8_t* cold_a_i8_gen;

    // Pass-2 KdopBvh
    int bvh_k, bvh_kp, bvh_leaf_k, bvh_leaf_kp;
    int bvh_qmode, bvh_leaf_filter;
    uint32_t bvh_root;
    uint32_t bvh_n_nodes;
    int bvh_max_depth;
    size_t bvh_node_stride, bvh_plo_off, bvh_pinv_off, bvh_bounds_off;
    const double* bvh_d_t_f64;
    const double* bvh_global_lo_pad;
    const double* bvh_q_scale_pad;
    const uint8_t* bvh_node_buf;
    const int16_t* bvh_leaf_i16_bounds;
    const GpuLeafMetaU8* bvh_leaf_meta_u8;
    const float* bvh_leaf_plo_pinv;
    const uint8_t* bvh_leaf_u8_bounds;
    const uint32_t* bvh_leaf_orig_reg;

    // Active sets (indexed by BVH li)
    const uint64_t* leaf_mask64;
    const uint64_t* leaf_mask128;
    const uint32_t* leaf_as_off;
    const uint8_t* leaf_as_u8;
    const uint32_t* leaf_as_u32;
    const uint32_t* ldlt_banach_bf16;

    // Exact FP64 SchurQpCore + Whitened LDP
    const double* H_f64;
    const double* f0_f64;
    const double* F_f64;
    const double* A_f64;
    const double* b0_f64;
    const double* B_f64;
    const uint32_t* eq;
    const int32_t* is_eq;
    const double* M_f64;
    const double* G_f64;
    const double* xe0_f64;
    const double* Xe_f64;
    const double* ru0_f64;
    const double* Ru_T_f64;
    const double* lame0_f64;
    const double* Lame_f64;
    const double* Me_inv_AeHinvAT;
    const double* A_u_f64;
    const double* w0_f64;
    const double* W_th_f64;
    const double* row_norm_f64;
    const double* z_unc_c_f64;
    const double* Z_unc_th_f64;
    const double* T_u_f64;
    const float* M_f32;
    const float* ru0_f32;
    const float* Ru_T_f32;

    // Exact Centered f64 H-rep Fallback (when has_qp_core == 0)
    const uint64_t* exact_hs_offsets;
    const double* exact_a_hat_f64;
    const double* exact_b_hat_f64;
    const double* exact_f_z_f64;
    const double* exact_g_z_f64;
};

// Unified FP64 / FP32-I/O query & output view (zero full-batch conversion passes).
struct DevIoPtrs {
    const double* th_f64;
    const float*  th_f32;
    double*       z_f64;
    float*        z_f32;
    uint32_t*     orig_reg;
    double*       jac_f64;
    float*        jac_f32;
};

// IO_MODE: 0 = FP64, 1 = FP32, 2 = Dynamic (check io.th_f64 != nullptr)
template <int IO_MODE>
__device__ __forceinline__ double d_load_th_mode(
    const DevIoPtrs& io, uint32_t q, int P, int j
) {
    size_t idx = (size_t)q * (size_t)P + (size_t)j;
    if constexpr (IO_MODE == 0) {
        return __ldg(&io.th_f64[idx]);
    } else if constexpr (IO_MODE == 1) {
        return (double)__ldg(&io.th_f32[idx]);
    } else {
        return (io.th_f64 != nullptr) ? __ldg(&io.th_f64[idx]) : (double)__ldg(&io.th_f32[idx]);
    }
}

template <int IO_MODE>
__device__ __forceinline__ void d_store_z_mode(
    const DevIoPtrs& io, uint32_t q, int N, int i, double val
) {
    size_t idx = (size_t)q * (size_t)N + (size_t)i;
    if constexpr (IO_MODE == 0) {
        io.z_f64[idx] = val;
    } else if constexpr (IO_MODE == 1) {
        io.z_f32[idx] = (float)val;
    } else {
        if (io.z_f64 != nullptr) io.z_f64[idx] = val;
        else io.z_f32[idx] = (float)val;
    }
}

__device__ __forceinline__ void d_load_th_vec(
    const DevIoPtrs& io, uint32_t q, int P, double* __restrict__ th_out
) {
    for (int j = 0; j < P; ++j) th_out[j] = d_load_th_mode<2>(io, q, P, j);
}

__device__ __forceinline__ void d_store_z_vec(
    const DevIoPtrs& io, uint32_t q, int N, const double* __restrict__ z
) {
    for (int i = 0; i < N; ++i) d_store_z_mode<2>(io, q, N, i, z[i]);
}

template <int IO_MODE, bool WITH_JAC>
__device__ __forceinline__ void d_zero_z_and_jac_T(
    const DevIoPtrs& io, uint32_t q, int N, int P
) {
    for (int i = 0; i < N; ++i) d_store_z_mode<IO_MODE>(io, q, N, i, 0.0);
    if constexpr (WITH_JAC) {
        int np = N * P;
        if constexpr (IO_MODE != 1) {
            if (io.jac_f64 != nullptr) {
                double* jdst = io.jac_f64 + (size_t)q * (size_t)np;
                for (int k = 0; k < np; ++k) jdst[k] = 0.0;
                return;
            }
        }
        if constexpr (IO_MODE != 0) {
            if (io.jac_f32 != nullptr) {
                float* jdst = io.jac_f32 + (size_t)q * (size_t)np;
                for (int k = 0; k < np; ++k) jdst[k] = 0.0f;
            }
        }
    }
}

__device__ __forceinline__ void d_zero_z_and_jac(
    const DevIoPtrs& io, uint32_t q, int N, int P
) {
    d_zero_z_and_jac_T<2, true>(io, q, N, P);
}

__device__ __forceinline__ bool d_has_jac(const DevIoPtrs& io) {
    return (io.jac_f64 != nullptr) || (io.jac_f32 != nullptr);
}

__device__ __forceinline__ void d_store_jac_elem(
    const DevIoPtrs& io, uint32_t q, int N, int P, int row, int col, double val
) {
    size_t idx = ((size_t)q * (size_t)N + (size_t)row) * (size_t)P + (size_t)col;
    if (io.jac_f64 != nullptr) {
        io.jac_f64[idx] = val;
    } else if (io.jac_f32 != nullptr) {
        io.jac_f32[idx] = (float)val;
    }
}

// ============================================================================
// Device Helpers: Domain Check & Pass-1 SuperTree (i16 for p<=7, f32 general)
// ============================================================================

template <int kMaxP, bool F32_IO>
__device__ __forceinline__ void d_load_qh_only_T(
    const DevParetoIdx& dp, const DevIoPtrs& io, uint32_t q, float* __restrict__ qh_out
) {
    const int P = dp.p;
    constexpr int IO_M = F32_IO ? 1 : 0;
    #pragma unroll
    for (int j = 0; j < kMaxP; ++j) {
        if (j < P) {
            double v = d_load_th_mode<IO_M>(io, q, P, j);
            qh_out[j] = (float)((v - __ldg(&dp.tc[j])) * __ldg(&dp.inv_ts[j]));
        } else {
            qh_out[j] = 0.0f;
        }
    }
}

template <int IO_MODE>
__device__ __noinline__ bool d_check_polytope_dom_noinline(
    const double* __restrict__ ath_rows,
    const double* __restrict__ bth_vals,
    const double* __restrict__ ath_inv_norm_box,
    int k_th, int P, double tol_pos,
    DevIoPtrs io, uint32_t q
) {
    for (int i = 0; i < k_th; ++i) {
        const double* row = ath_rows + (size_t)i * (size_t)P;
        double acc = -__ldg(&bth_vals[i]);
        for (int j = 0; j < P; ++j) {
            acc = fma(__ldg(&row[j]), d_load_th_mode<IO_MODE>(io, q, P, j), acc);
        }
        double inv = __ldg(&ath_inv_norm_box[i]);
        double sc = (inv > 0.0) ? (acc * inv) : ((isnan(acc) || acc > 0.0) ? INFINITY : 0.0);
        if (!(sc <= tol_pos)) return false;
    }
    return true;
}

template <int kMaxP, bool F32_IO>
__device__ __forceinline__ bool d_prep_qh_only_T(
    const DevParetoIdx& dp, const DevIoPtrs& io, uint32_t q, float* __restrict__ qh_out
) {
    const int P = dp.p;
    constexpr int IO_M = F32_IO ? 1 : 0;
    const double tol_pos = (dp.tol_f64 > 0.0) ? dp.tol_f64 : 0.0;
    const bool has_box = (dp.dom_lo_pad != nullptr && dp.dom_hi_pad != nullptr);

    if constexpr (kMaxP >= 12) {
        #pragma unroll
        for (int j = 0; j < kMaxP; ++j) {
            if (j < P) {
                double v = d_load_th_mode<IO_M>(io, q, P, j);
                if (!isfinite(v)) return false;
                if (has_box) {
                    if (!(v >= __ldg(&dp.dom_lo_pad[j]) && v <= __ldg(&dp.dom_hi_pad[j]))) {
                        return false;
                    }
                }
                double qd = (v - __ldg(&dp.tc[j])) * __ldg(&dp.inv_ts[j]);
                float qf = (float)qd;
                if (!isfinite(qd) || !isfinite(qf)) return false;
                if (qh_out) qh_out[j] = qf;
            } else {
                if (qh_out) qh_out[j] = 0.0f;
            }
        }
        if (dp.k_th > 0 && dp.ath_rows && dp.bth_vals && dp.ath_inv_norm_box) {
            return d_check_polytope_dom_noinline<IO_M>(
                dp.ath_rows, dp.bth_vals, dp.ath_inv_norm_box, dp.k_th, P, tol_pos, io, q
            );
        }
        return true;
    } else {
        if (dp.k_th > 0 && dp.ath_rows && dp.bth_vals && dp.ath_inv_norm_box) {
            double th_loc[kMaxP];
            #pragma unroll
            for (int j = 0; j < kMaxP; ++j) {
                if (j < P) {
                    double v = d_load_th_mode<IO_M>(io, q, P, j);
                    if (!isfinite(v)) return false;
                    if (has_box) {
                        if (!(v >= __ldg(&dp.dom_lo_pad[j]) && v <= __ldg(&dp.dom_hi_pad[j]))) {
                            return false;
                        }
                    }
                    th_loc[j] = v;
                    double qd = (v - __ldg(&dp.tc[j])) * __ldg(&dp.inv_ts[j]);
                    float qf = (float)qd;
                    if (!isfinite(qd) || !isfinite(qf)) return false;
                    if (qh_out) qh_out[j] = qf;
                } else {
                    th_loc[j] = 0.0;
                    if (qh_out) qh_out[j] = 0.0f;
                }
            }
            for (int i = 0; i < dp.k_th; ++i) {
                const double* row = dp.ath_rows + (size_t)i * (size_t)P;
                double acc = -__ldg(&dp.bth_vals[i]);
                #pragma unroll
                for (int j = 0; j < kMaxP; ++j) {
                    if (j < P) acc = fma(__ldg(&row[j]), th_loc[j], acc);
                }
                double inv = __ldg(&dp.ath_inv_norm_box[i]);
                double sc = (inv > 0.0) ? (acc * inv) : ((isnan(acc) || acc > 0.0) ? INFINITY : 0.0);
                if (!(sc <= tol_pos)) return false;
            }
            return true;
        }

        #pragma unroll
        for (int j = 0; j < kMaxP; ++j) {
            if (j < P) {
                double v = d_load_th_mode<IO_M>(io, q, P, j);
                if (!isfinite(v)) return false;
                if (has_box) {
                    if (!(v >= __ldg(&dp.dom_lo_pad[j]) && v <= __ldg(&dp.dom_hi_pad[j]))) {
                        return false;
                    }
                }
                double qd = (v - __ldg(&dp.tc[j])) * __ldg(&dp.inv_ts[j]);
                float qf = (float)qd;
                if (!isfinite(qd) || !isfinite(qf)) return false;
                if (qh_out) qh_out[j] = qf;
            } else {
                if (qh_out) qh_out[j] = 0.0f;
            }
        }
        return true;
    }
}

template <int kMaxP>
__device__ __forceinline__ void d_load_th_qh(
    const DevParetoIdx& dp, const DevIoPtrs& io, uint32_t q,
    double* __restrict__ th_out, float* __restrict__ qh_out
) {
    const int P = dp.p;
    #pragma unroll
    for (int j = 0; j < kMaxP; ++j) {
        if (j < P) {
            double v = d_load_th_mode<2>(io, q, P, j);
            if (th_out) th_out[j] = v;
            if (qh_out) qh_out[j] = (float)((v - __ldg(&dp.tc[j])) * __ldg(&dp.inv_ts[j]));
        } else {
            if (th_out) th_out[j] = 0.0;
            if (qh_out) qh_out[j] = 0.0f;
        }
    }
}

template <int kMaxP>
__device__ __forceinline__ void d_qh_to_qi16(
    const float* __restrict__ qh, int P, int16_t* __restrict__ qi
) {
    #pragma unroll
    for (int j = 0; j < 7; ++j) {
        if (j < kMaxP && j < P) {
            float vc = fminf(1.0f, fmaxf(-1.0f, qh[j])) * 16000.0f;
            qi[j] = (int16_t)__float2int_rn(vc);
        } else {
            qi[j] = 0;
        }
    }
    qi[7] = 16000;
}

__device__ __forceinline__ int32_t d_hp_dot_i16(
    const int16_t* __restrict__ hp, const int16_t* __restrict__ qi
) {
    int32_t s = 0;
    #pragma unroll
    for (int k = 0; k < 8; ++k) s += (int32_t)__ldg(&hp[k]) * (int32_t)qi[k];
    return s;
}

template <int kMaxP>
__device__ __forceinline__ float d_hp_dot_f32(
    const float* __restrict__ node_planes, int split_k, const float* __restrict__ qh, int P
) {
    float acc = __ldg(&node_planes[split_k]);
    #pragma unroll
    for (int j = 0; j < kMaxP; ++j) {
        if (j < P) acc = fmaf(__ldg(&node_planes[(1 + j) * 8 + split_k]), qh[j], acc);
    }
    return acc;
}

template <int kMaxP, int LV_START = -1>
__device__ __forceinline__ uint32_t d_super_advance_node(
    const DevParetoIdx& dp, uint32_t node_idx,
    const int16_t* __restrict__ qi, const float* __restrict__ qh,
    int lv_start, int c_bits, int idx
) {
    const int P = dp.p;
    uint8_t meta = 0;
    uint32_t ibase = 0, lbase = 0;
    bool did_i16 = false;
    if constexpr (kMaxP <= 8) {
        if (dp.super_use_i16 != 0) {
            const GpuSuperNode8I16* nd = dp.nodes_i16 + node_idx;
            if constexpr (LV_START == 0) {
                #pragma unroll
                for (int lv = 0; lv < 3; ++lv) {
                    int32_t d = d_hp_dot_i16(nd->hp[idx], qi);
                    int b = (d < 0) ? 1 : 0;
                    c_bits = (c_bits << 1) | b;
                    idx = (idx << 1) + 1 + b;
                }
            } else {
                for (int lv = lv_start; lv < 3; ++lv) {
                    int32_t d = d_hp_dot_i16(nd->hp[idx], qi);
                    int b = (d < 0) ? 1 : 0;
                    c_bits = (c_bits << 1) | b;
                    idx = (idx << 1) + 1 + b;
                }
            }
            meta  = __ldg(&nd->child_meta[c_bits]);
            ibase = __ldg(&nd->internal_base);
            lbase = __ldg(&nd->leaf_base);
            did_i16 = true;
        }
    }
    if (!did_i16) {
        const float* pl = dp.f32_planes + (size_t)node_idx * (size_t)(P + 1) * 8u;
        if constexpr (LV_START == 0 && kMaxP < 32) {
            #pragma unroll
            for (int lv = 0; lv < 3; ++lv) {
                float d = d_hp_dot_f32<kMaxP>(pl, idx, qh, P);
                int b = signbit(d) ? 1 : 0;
                c_bits = (c_bits << 1) | b;
                idx = (idx << 1) + 1 + b;
            }
        } else {
            #pragma unroll 1
            for (int lv = lv_start; lv < 3; ++lv) {
                float d = d_hp_dot_f32<kMaxP>(pl, idx, qh, P);
                int b = signbit(d) ? 1 : 0;
                c_bits = (c_bits << 1) | b;
                idx = (idx << 1) + 1 + b;
            }
        }
        const GpuSuperNodeMeta* md = dp.f32_meta + node_idx;
        meta  = __ldg(&md->child_meta[c_bits]);
        ibase = __ldg(&md->internal_base);
        lbase = __ldg(&md->leaf_base);
    }
    return (meta & 0x80u) ? (0x80000000u | (lbase + (uint32_t)(meta & 0x7Fu)))
                          : (ibase + (uint32_t)(meta & 0x7Fu));
}

template <int kMaxP>
__device__ __forceinline__ uint32_t d_route_from_super(
    const DevParetoIdx& dp, uint32_t cur, const int16_t* __restrict__ qi, const float* __restrict__ qh
) {
    while ((cur & 0x80000000u) == 0u) {
        cur = d_super_advance_node<kMaxP, 0>(dp, cur, qi, qh, 0, 0, 0);
    }
    return (cur == 0xFFFFFFFFu) ? 0xFFFFFFFFu : (cur & 0x7FFFFFFFu);
}

// ============================================================================
// Device Helpers: ParetoHotAtlas (L3 f32 + Warm i16/f32 + FullF64 / Rank1)
// ============================================================================

template <int kMaxP>
__device__ __forceinline__ float d_vec_l1(const float* __restrict__ v, int P) {
    float s = 0.0f;
    #pragma unroll
    for (int j = 0; j < kMaxP; ++j) {
        if (j < P) s += fabsf(v[j]);
    }
    return s;
}

// kMaxP == 0 selects compact runtime-P loops (used by cold retry kernel to avoid register bloat).
template <int kMaxP>
__device__ __forceinline__ int d_hot_screen_3state(
    const DevParetoIdx& dp, uint32_t hslot, const float* __restrict__ qh, float q_l1
) {
    const int P = dp.p;

    if (hslot < dp.k_l3) {
        uint32_t fac_off  = __ldg(&dp.hot_l3_hdr[(size_t)hslot * 2u]);
        uint32_t nf_flags = __ldg(&dp.hot_l3_hdr[(size_t)hslot * 2u + 1u]);
        bool bad_law = (nf_flags & kBadLawBit) != 0u;
        uint32_t nf  = nf_flags & 0x7FFFFFFFu;
        if (nf == 0u) return 2;

        float err = ((float)P + 4.0f) * 1.2e-7f * (1.0f + q_l1);
        float lim_out = fmaxf(err, 4.0e-6f) + dp.tol_f32;
        float lim_in  = (dp.force_qr != 0) ? fmaxf(2.0f * err, 2.5e-5f) : fmaxf(err, 4.0e-6f);

        const int stride = P + 1;
        const float* row = dp.hot_l3_facets_f32 + (size_t)fac_off * (size_t)stride;
        bool strict_in = !bad_law;
        for (uint32_t i = 0; i < nf; ++i, row += stride) {
            float acc = __ldg(&row[0]);
            if constexpr (kMaxP > 0) {
                #pragma unroll
                for (int j = 0; j < kMaxP; ++j) {
                    if (j < P) acc = fmaf(__ldg(&row[1 + j]), qh[j], acc);
                }
            } else {
                for (int j = 0; j < P; ++j) acc = fmaf(__ldg(&row[1 + j]), qh[j], acc);
            }
            if (!(acc <= lim_out)) return 0;
            if (!(acc <= -lim_in)) strict_in = false;
        }
        return strict_in ? 1 : 2;
    }

    uint32_t w = hslot - dp.k_l3;
    const float inv32767 = 1.0f / 32767.0f;
    if constexpr (kMaxP <= 6) {
        if (dp.hot_warm_compact6 != 0) {
            // Zero-padded 6-lane compact struct keeps `dq_s` and `fac.a` in registers for all p <= 6.
            const GpuWarmHdr6 hdr = dp.hot_warm_hdr6[w];
            bool bad_law = (hdr.nf_flags & kBadLawBit) != 0u;
            uint32_t nf  = hdr.nf_flags & 0x7FFFFFFFu;
            if (nf == 0u) return 2;

            float dq_s[6];
            float dq_l1 = 0.0f;
            #pragma unroll
            for (int j = 0; j < 6; ++j) {
                float d = (j < P && (kMaxP == 0 || j < kMaxP)) ? (qh[j] - hdr.wc[j]) : 0.0f;
                dq_l1 += fabsf(d);
                dq_s[j] = d * inv32767;
            }
            float err_b = (0.60f / 32767.0f) * dq_l1 + ((float)P + 4.0f) * 1.2e-7f * (1.0f + dq_l1 + q_l1);
            float lim_out = fmaxf(err_b, 3.0e-6f) + dp.tol_f32;
            float lim_in  = (dp.force_qr != 0)
                ? fmaxf((1.20f / 32767.0f) * dq_l1 + 2.5e-5f, 2.0f * err_b)
                : fmaxf(err_b, 3.0e-6f);
            const GpuWarmFacet16* facs = dp.hot_warm_facets16 + hdr.fac_off;
            bool strict_in = !bad_law;
            for (uint32_t i = 0; i < nf; ++i) {
                uint4 raw = __ldg(reinterpret_cast<const uint4*>(facs + i));
                GpuWarmFacet16 fac;
                memcpy(&fac, &raw, 16);
                float acc = fac.neg_b;
                #pragma unroll
                for (int j = 0; j < 6; ++j) acc = fmaf((float)fac.a[j], dq_s[j], acc);
                if (!(acc <= lim_out)) return 0;
                if (!(acc <= -lim_in)) strict_in = false;
            }
            return strict_in ? 1 : 2;
        }
    }

    uint32_t fac_off  = __ldg(&dp.hot_warm_hdr_gen[(size_t)w * 2u]);
    uint32_t nf_flags = __ldg(&dp.hot_warm_hdr_gen[(size_t)w * 2u + 1u]);
    bool bad_law = (nf_flags & kBadLawBit) != 0u;
    uint32_t nf  = nf_flags & 0x7FFFFFFFu;
    if (nf == 0u) return 2;

    const float* wc = dp.hot_warm_wc_gen + (size_t)w * (size_t)P;
    if constexpr (kMaxP >= 12) {
        // Stream (qh[j] - wc[j]) * inv32767 from L1-cached wc[] so the Warm-Hot cold branch
        // never leaks a 12-32 register `dq_s[kMaxP]` array into hot L3-dominated callers.
        float dq_l1 = 0.0f;
        #pragma unroll
        for (int j = 0; j < kMaxP; ++j) {
            if (j < P) dq_l1 += fabsf(qh[j] - __ldg(&wc[j]));
        }
        float err_b = (0.60f / 32767.0f) * dq_l1 + ((float)P + 4.0f) * 1.2e-7f * (1.0f + dq_l1 + q_l1);
        float lim_out = fmaxf(err_b, 3.0e-6f) + dp.tol_f32;
        float lim_in  = (dp.force_qr != 0)
            ? fmaxf((1.20f / 32767.0f) * dq_l1 + 2.5e-5f, 2.0f * err_b)
            : fmaxf(err_b, 3.0e-6f);
        bool strict_in = !bad_law;
        const int16_t* ar = dp.hot_warm_a_i16_gen + (size_t)fac_off * (size_t)P;
        for (uint32_t i = 0; i < nf; ++i, ar += P) {
            float acc = __ldg(&dp.hot_warm_neg_b_gen[fac_off + i]);
            #pragma unroll
            for (int j = 0; j < kMaxP; ++j) {
                if (j < P) {
                    float dj = (qh[j] - __ldg(&wc[j])) * inv32767;
                    acc = fmaf((float)__ldg(&ar[j]), dj, acc);
                }
            }
            if (!(acc <= lim_out)) return 0;
            if (!(acc <= -lim_in)) strict_in = false;
        }
        return strict_in ? 1 : 2;
    } else {
        constexpr int kArrP = (kMaxP > 0) ? kMaxP : kDynMaxP;
        float dq_s[kArrP];
        float dq_l1 = 0.0f;
        if constexpr (kMaxP > 0) {
            #pragma unroll
            for (int j = 0; j < kMaxP; ++j) {
                if (j < P) {
                    float d = qh[j] - __ldg(&wc[j]);
                    dq_l1 += fabsf(d);
                    dq_s[j] = d * inv32767;
                } else {
                    dq_s[j] = 0.0f;
                }
            }
        } else {
            for (int j = 0; j < P; ++j) {
                float d = qh[j] - __ldg(&wc[j]);
                dq_l1 += fabsf(d);
                dq_s[j] = d * inv32767;
            }
        }
        float err_b = (0.60f / 32767.0f) * dq_l1 + ((float)P + 4.0f) * 1.2e-7f * (1.0f + dq_l1 + q_l1);
        float lim_out = fmaxf(err_b, 3.0e-6f) + dp.tol_f32;
        float lim_in  = (dp.force_qr != 0)
            ? fmaxf((1.20f / 32767.0f) * dq_l1 + 2.5e-5f, 2.0f * err_b)
            : fmaxf(err_b, 3.0e-6f);
        bool strict_in = !bad_law;
        const int16_t* ar = dp.hot_warm_a_i16_gen + (size_t)fac_off * (size_t)P;
        for (uint32_t i = 0; i < nf; ++i, ar += P) {
            float acc = __ldg(&dp.hot_warm_neg_b_gen[fac_off + i]);
            if constexpr (kMaxP > 0) {
                #pragma unroll
                for (int j = 0; j < kMaxP; ++j) {
                    if (j < P) acc = fmaf((float)__ldg(&ar[j]), dq_s[j], acc);
                }
            } else {
                for (int j = 0; j < P; ++j) acc = fmaf((float)__ldg(&ar[j]), dq_s[j], acc);
            }
            if (!(acc <= lim_out)) return 0;
            if (!(acc <= -lim_in)) strict_in = false;
        }
        return strict_in ? 1 : 2;
    }
}

template <int kMaxP, int IO_MODE, bool WITH_JAC>
__device__ __forceinline__ void d_eval_transposed_law_T(
    const double* __restrict__ law, int P, int N, int n_pad,
    const DevIoPtrs& io, uint32_t q
) {
    if constexpr (kMaxP > 0 && kMaxP <= 12) {
        // Cache theta once per thread after `qh` is dead, avoiding N*P scattered global reads,
        // and unroll 4 output rows at a time to hide FP64 FMA latency.
        double th[kMaxP];
        #pragma unroll
        for (int d = 0; d < kMaxP; ++d) {
            th[d] = (d < P) ? d_load_th_mode<IO_MODE>(io, q, P, d) : 0.0;
        }
        int i = 0;
        for (; i + 3 < N; i += 4) {
            double v0 = __ldg(&law[i + 0]);
            double v1 = __ldg(&law[i + 1]);
            double v2 = __ldg(&law[i + 2]);
            double v3 = __ldg(&law[i + 3]);
            #pragma unroll
            for (int d = 0; d < kMaxP; ++d) {
                if (d < P) {
                    const double* row = law + (size_t)(1 + d) * (size_t)n_pad + i;
                    double td = th[d];
                    v0 = fma(__ldg(&row[0]), td, v0);
                    v1 = fma(__ldg(&row[1]), td, v1);
                    v2 = fma(__ldg(&row[2]), td, v2);
                    v3 = fma(__ldg(&row[3]), td, v3);
                }
            }
            d_store_z_mode<IO_MODE>(io, q, N, i + 0, v0);
            d_store_z_mode<IO_MODE>(io, q, N, i + 1, v1);
            d_store_z_mode<IO_MODE>(io, q, N, i + 2, v2);
            d_store_z_mode<IO_MODE>(io, q, N, i + 3, v3);
        }
        for (; i < N; ++i) {
            double v = __ldg(&law[i]);
            #pragma unroll
            for (int d = 0; d < kMaxP; ++d) {
                if (d < P) v = fma(__ldg(&law[(size_t)(1 + d) * (size_t)n_pad + i]), th[d], v);
            }
            d_store_z_mode<IO_MODE>(io, q, N, i, v);
        }
    } else {
        // Stream theta from L1 via __ldg for large-P / dynamic kernels while unrolling 4 output
        // rows at a time (4x fewer theta loads + 4-way FP64 ILP).
        int i = 0;
        for (; i + 3 < N; i += 4) {
            double v0 = __ldg(&law[i + 0]);
            double v1 = __ldg(&law[i + 1]);
            double v2 = __ldg(&law[i + 2]);
            double v3 = __ldg(&law[i + 3]);
            for (int d = 0; d < P; ++d) {
                const double* row = law + (size_t)(1 + d) * (size_t)n_pad + i;
                double td = d_load_th_mode<IO_MODE>(io, q, P, d);
                v0 = fma(__ldg(&row[0]), td, v0);
                v1 = fma(__ldg(&row[1]), td, v1);
                v2 = fma(__ldg(&row[2]), td, v2);
                v3 = fma(__ldg(&row[3]), td, v3);
            }
            d_store_z_mode<IO_MODE>(io, q, N, i + 0, v0);
            d_store_z_mode<IO_MODE>(io, q, N, i + 1, v1);
            d_store_z_mode<IO_MODE>(io, q, N, i + 2, v2);
            d_store_z_mode<IO_MODE>(io, q, N, i + 3, v3);
        }
        for (; i < N; ++i) {
            double v = __ldg(&law[i]);
            for (int d = 0; d < P; ++d) {
                v = fma(__ldg(&law[(size_t)(1 + d) * (size_t)n_pad + i]), d_load_th_mode<IO_MODE>(io, q, P, d), v);
            }
            d_store_z_mode<IO_MODE>(io, q, N, i, v);
        }
    }
    if constexpr (WITH_JAC) {
        if (d_has_jac(io)) {
            for (int i = 0; i < N; ++i) {
                for (int d = 0; d < P; ++d) {
                    d_store_jac_elem(io, q, N, P, i, d, __ldg(&law[(size_t)(1 + d) * (size_t)n_pad + i]));
                }
            }
        }
    }
}

// Cold out-of-line evaluator for Rank1LawForest chains of depth >= 3 so fast-path kernels
// (`k_s0_warm_fastpath`, `k_s2_leaf8_hot`, `k_s3_extra_and_nbr`) keep 0 B local stack for
// roots and depth 1..2 chains.
template <int IO_MODE, bool WITH_JAC>
__device__ __noinline__ void d_hot_eval_rank1_deep(
    const double* __restrict__ r1_root_laws_f64,
    const uint32_t* __restrict__ r1_child_parent,
    const double* __restrict__ r1_child_data_f64,
    uint32_t r1_n_roots,
    uint32_t r1_n_children,
    int cstride, int P, int N, int n_pad,
    uint32_t c0, uint32_t c1, uint32_t cur,
    DevIoPtrs io, uint32_t q
) {
    uint32_t chain[kMaxRank1Depth];
    double alpha[kMaxRank1Depth];
    chain[0] = c0;
    chain[1] = c1;
    int len = 2;
    while ((cur & 0x80000000u) == 0u && len < kMaxRank1Depth) {
        if (cur >= r1_n_children) {
            d_zero_z_and_jac_T<IO_MODE, WITH_JAC>(io, q, N, P);
            return;
        }
        chain[len++] = cur;
        cur = __ldg(&r1_child_parent[cur]);
    }
    if ((cur & 0x80000000u) == 0u) {
        d_zero_z_and_jac_T<IO_MODE, WITH_JAC>(io, q, N, P);
        return;
    }
    uint32_t ri = cur & 0x7FFFFFFFu;
    if (ri >= r1_n_roots) {
        d_zero_z_and_jac_T<IO_MODE, WITH_JAC>(io, q, N, P);
        return;
    }
    const size_t law_stride = (size_t)(P + 1) * (size_t)n_pad;
    const double* fg = r1_root_laws_f64 + (size_t)ri * law_stride;
    const int cols = P + 1;

    double th[kDynMaxP];
    for (int d = 0; d < P; ++d) th[d] = d_load_th_mode<IO_MODE>(io, q, P, d);
    for (int idx = 0; idx < len; ++idx) {
        const double* cd = r1_child_data_f64 + (size_t)chain[idx] * (size_t)cstride;
        double a = __ldg(&cd[P]);
        for (int d = 0; d < P; ++d) a = fma(__ldg(&cd[d]), th[d], a);
        alpha[idx] = a;
    }
    int i = 0;
    for (; i + 3 < N; i += 4) {
        double v0 = __ldg(&fg[i + 0]);
        double v1 = __ldg(&fg[i + 1]);
        double v2 = __ldg(&fg[i + 2]);
        double v3 = __ldg(&fg[i + 3]);
        for (int d = 0; d < P; ++d) {
            const double* row = fg + (size_t)(1 + d) * (size_t)n_pad + i;
            double td = th[d];
            v0 = fma(__ldg(&row[0]), td, v0);
            v1 = fma(__ldg(&row[1]), td, v1);
            v2 = fma(__ldg(&row[2]), td, v2);
            v3 = fma(__ldg(&row[3]), td, v3);
        }
        for (int idx = len - 1; idx >= 0; --idx) {
            const double* cd = r1_child_data_f64 + (size_t)chain[idx] * (size_t)cstride;
            double al = alpha[idx];
            v0 = fma(__ldg(&cd[cols + i + 0]), al, v0);
            v1 = fma(__ldg(&cd[cols + i + 1]), al, v1);
            v2 = fma(__ldg(&cd[cols + i + 2]), al, v2);
            v3 = fma(__ldg(&cd[cols + i + 3]), al, v3);
        }
        d_store_z_mode<IO_MODE>(io, q, N, i + 0, v0);
        d_store_z_mode<IO_MODE>(io, q, N, i + 1, v1);
        d_store_z_mode<IO_MODE>(io, q, N, i + 2, v2);
        d_store_z_mode<IO_MODE>(io, q, N, i + 3, v3);
    }
    for (; i < N; ++i) {
        double v = __ldg(&fg[i]);
        for (int d = 0; d < P; ++d) {
            v = fma(__ldg(&fg[(size_t)(1 + d) * (size_t)n_pad + i]), th[d], v);
        }
        for (int idx = len - 1; idx >= 0; --idx) {
            const double* cd = r1_child_data_f64 + (size_t)chain[idx] * (size_t)cstride;
            v = fma(__ldg(&cd[cols + i]), alpha[idx], v);
        }
        d_store_z_mode<IO_MODE>(io, q, N, i, v);
    }
    if constexpr (WITH_JAC) {
        if (d_has_jac(io)) {
            for (int r = 0; r < N; ++r) {
                for (int d = 0; d < P; ++d) {
                    double val = __ldg(&fg[(size_t)(1 + d) * (size_t)n_pad + r]);
                    for (int idx = len - 1; idx >= 0; --idx) {
                        const double* cd = r1_child_data_f64 + (size_t)chain[idx] * (size_t)cstride;
                        val = fma(__ldg(&cd[cols + r]), __ldg(&cd[d]), val);
                    }
                    d_store_jac_elem(io, q, N, P, r, d, val);
                }
            }
        }
    }
}

// IO_MODE: 0 = FP64, 1 = FP32, 2 = Dynamic; kMaxP == 0 -> compact runtime-P loops.
// LAW_MODE: 0 = FullF64 + no Jac (0 B stack), 1 = Rank1 + no Jac (0 B stack for depth <= 2), 2 = FullF64/Rank1 + WITH_JAC.
template <int kMaxP, int IO_MODE, int LAW_MODE>
__device__ __forceinline__ void d_hot_eval_law_T(
    const DevParetoIdx& dp, uint32_t hslot, const DevIoPtrs& io, uint32_t q
) {
    constexpr bool WITH_JAC = (LAW_MODE == 2);
    const int P = dp.p;
    const int N = dp.n;
    const int n_pad = dp.n_pad;
    const size_t law_stride = (size_t)(P + 1) * (size_t)n_pad;

    if constexpr (LAW_MODE == 0) {
        const double* fg = dp.hot_laws_f64 + (size_t)hslot * law_stride;
        d_eval_transposed_law_T<kMaxP, IO_MODE, false>(fg, P, N, n_pad, io, q);
        return;
    } else {
        if constexpr (LAW_MODE == 2) {
            if (dp.hot_law_mode == 0) {
                const double* fg = dp.hot_laws_f64 + (size_t)hslot * law_stride;
                d_eval_transposed_law_T<kMaxP, IO_MODE, true>(fg, P, N, n_pad, io, q);
                return;
            }
        }

        uint32_t m = __ldg(&dp.r1_reg_meta[hslot]);
        if ((m & 0x80000000u) != 0u) {
            uint32_t ri = m & 0x7FFFFFFFu;
            if (ri >= dp.r1_n_roots) {
                d_zero_z_and_jac_T<IO_MODE, WITH_JAC>(io, q, N, P);
                return;
            }
            const double* fg = dp.r1_root_laws_f64 + (size_t)ri * law_stride;
            d_eval_transposed_law_T<kMaxP, IO_MODE, WITH_JAC>(fg, P, N, n_pad, io, q);
            return;
        }

        uint32_t c0 = m;
        if (c0 >= dp.r1_n_children) {
            d_zero_z_and_jac_T<IO_MODE, WITH_JAC>(io, q, N, P);
            return;
        }
        uint32_t p0 = __ldg(&dp.r1_child_parent[c0]);
        uint32_t c1 = 0xFFFFFFFFu;
        uint32_t p1 = p0;
        bool fast12 = ((p0 & 0x80000000u) != 0u);
        if (!fast12) {
            c1 = p0;
            if (c1 >= dp.r1_n_children) {
                d_zero_z_and_jac_T<IO_MODE, WITH_JAC>(io, q, N, P);
                return;
            }
            p1 = __ldg(&dp.r1_child_parent[c1]);
            fast12 = ((p1 & 0x80000000u) != 0u);
        }

        const int cstride = dp.r1_child_stride;
        if (!fast12) {
            d_hot_eval_rank1_deep<IO_MODE, WITH_JAC>(
                dp.r1_root_laws_f64, dp.r1_child_parent, dp.r1_child_data_f64,
                dp.r1_n_roots, dp.r1_n_children, cstride, P, N, n_pad,
                c0, c1, p1, io, q
            );
            return;
        }

        uint32_t ri = p1 & 0x7FFFFFFFu;
        if (ri >= dp.r1_n_roots) {
            d_zero_z_and_jac_T<IO_MODE, WITH_JAC>(io, q, N, P);
            return;
        }
        const double* fg  = dp.r1_root_laws_f64 + (size_t)ri * law_stride;
        const double* cd0 = dp.r1_child_data_f64 + (size_t)c0 * (size_t)cstride;
        const double* cd1 = (c1 != 0xFFFFFFFFu)
            ? (dp.r1_child_data_f64 + (size_t)c1 * (size_t)cstride)
            : nullptr;
        const int cols = P + 1;

        if constexpr (kMaxP > 0 && kMaxP <= 12) {
            double th[kMaxP];
            #pragma unroll
            for (int d = 0; d < kMaxP; ++d) {
                th[d] = (d < P) ? d_load_th_mode<IO_MODE>(io, q, P, d) : 0.0;
            }
            double a0 = __ldg(&cd0[P]);
            double a1 = (cd1 != nullptr) ? __ldg(&cd1[P]) : 0.0;
            #pragma unroll
            for (int d = 0; d < kMaxP; ++d) {
                if (d < P) {
                    a0 = fma(__ldg(&cd0[d]), th[d], a0);
                    if (cd1 != nullptr) a1 = fma(__ldg(&cd1[d]), th[d], a1);
                }
            }
            int i = 0;
            for (; i + 3 < N; i += 4) {
                double v0 = __ldg(&fg[i + 0]);
                double v1 = __ldg(&fg[i + 1]);
                double v2 = __ldg(&fg[i + 2]);
                double v3 = __ldg(&fg[i + 3]);
                #pragma unroll
                for (int d = 0; d < kMaxP; ++d) {
                    if (d < P) {
                        const double* row = fg + (size_t)(1 + d) * (size_t)n_pad + i;
                        double td = th[d];
                        v0 = fma(__ldg(&row[0]), td, v0);
                        v1 = fma(__ldg(&row[1]), td, v1);
                        v2 = fma(__ldg(&row[2]), td, v2);
                        v3 = fma(__ldg(&row[3]), td, v3);
                    }
                }
                if (cd1 != nullptr) {
                    v0 = fma(__ldg(&cd1[cols + i + 0]), a1, v0);
                    v1 = fma(__ldg(&cd1[cols + i + 1]), a1, v1);
                    v2 = fma(__ldg(&cd1[cols + i + 2]), a1, v2);
                    v3 = fma(__ldg(&cd1[cols + i + 3]), a1, v3);
                }
                v0 = fma(__ldg(&cd0[cols + i + 0]), a0, v0);
                v1 = fma(__ldg(&cd0[cols + i + 1]), a0, v1);
                v2 = fma(__ldg(&cd0[cols + i + 2]), a0, v2);
                v3 = fma(__ldg(&cd0[cols + i + 3]), a0, v3);
                d_store_z_mode<IO_MODE>(io, q, N, i + 0, v0);
                d_store_z_mode<IO_MODE>(io, q, N, i + 1, v1);
                d_store_z_mode<IO_MODE>(io, q, N, i + 2, v2);
                d_store_z_mode<IO_MODE>(io, q, N, i + 3, v3);
            }
            for (; i < N; ++i) {
                double v = __ldg(&fg[i]);
                #pragma unroll
                for (int d = 0; d < kMaxP; ++d) {
                    if (d < P) v = fma(__ldg(&fg[(size_t)(1 + d) * (size_t)n_pad + i]), th[d], v);
                }
                if (cd1 != nullptr) v = fma(__ldg(&cd1[cols + i]), a1, v);
                v = fma(__ldg(&cd0[cols + i]), a0, v);
                d_store_z_mode<IO_MODE>(io, q, N, i, v);
            }
        } else {
            double a0 = __ldg(&cd0[P]);
            double a1 = (cd1 != nullptr) ? __ldg(&cd1[P]) : 0.0;
            for (int d = 0; d < P; ++d) {
                double td = d_load_th_mode<IO_MODE>(io, q, P, d);
                a0 = fma(__ldg(&cd0[d]), td, a0);
                if (cd1 != nullptr) a1 = fma(__ldg(&cd1[d]), td, a1);
            }
            int i = 0;
            for (; i + 3 < N; i += 4) {
                double v0 = __ldg(&fg[i + 0]);
                double v1 = __ldg(&fg[i + 1]);
                double v2 = __ldg(&fg[i + 2]);
                double v3 = __ldg(&fg[i + 3]);
                for (int d = 0; d < P; ++d) {
                    const double* row = fg + (size_t)(1 + d) * (size_t)n_pad + i;
                    double td = d_load_th_mode<IO_MODE>(io, q, P, d);
                    v0 = fma(__ldg(&row[0]), td, v0);
                    v1 = fma(__ldg(&row[1]), td, v1);
                    v2 = fma(__ldg(&row[2]), td, v2);
                    v3 = fma(__ldg(&row[3]), td, v3);
                }
                if (cd1 != nullptr) {
                    v0 = fma(__ldg(&cd1[cols + i + 0]), a1, v0);
                    v1 = fma(__ldg(&cd1[cols + i + 1]), a1, v1);
                    v2 = fma(__ldg(&cd1[cols + i + 2]), a1, v2);
                    v3 = fma(__ldg(&cd1[cols + i + 3]), a1, v3);
                }
                v0 = fma(__ldg(&cd0[cols + i + 0]), a0, v0);
                v1 = fma(__ldg(&cd0[cols + i + 1]), a0, v1);
                v2 = fma(__ldg(&cd0[cols + i + 2]), a0, v2);
                v3 = fma(__ldg(&cd0[cols + i + 3]), a0, v3);
                d_store_z_mode<IO_MODE>(io, q, N, i + 0, v0);
                d_store_z_mode<IO_MODE>(io, q, N, i + 1, v1);
                d_store_z_mode<IO_MODE>(io, q, N, i + 2, v2);
                d_store_z_mode<IO_MODE>(io, q, N, i + 3, v3);
            }
            for (; i < N; ++i) {
                double v = __ldg(&fg[i]);
                for (int d = 0; d < P; ++d) {
                    v = fma(__ldg(&fg[(size_t)(1 + d) * (size_t)n_pad + i]), d_load_th_mode<IO_MODE>(io, q, P, d), v);
                }
                if (cd1 != nullptr) v = fma(__ldg(&cd1[cols + i]), a1, v);
                v = fma(__ldg(&cd0[cols + i]), a0, v);
                d_store_z_mode<IO_MODE>(io, q, N, i, v);
            }
        }
        if constexpr (WITH_JAC) {
            if (d_has_jac(io)) {
                for (int i = 0; i < N; ++i) {
                    for (int d = 0; d < P; ++d) {
                        double val = __ldg(&fg[(size_t)(1 + d) * (size_t)n_pad + i]);
                        if (cd1 != nullptr) val = fma(__ldg(&cd1[cols + i]), __ldg(&cd1[d]), val);
                        val = fma(__ldg(&cd0[cols + i]), __ldg(&cd0[d]), val);
                        d_store_jac_elem(io, q, N, P, i, d, val);
                    }
                }
            }
        }
    }
}

// Out-of-line hot-law evaluator keeping Rank-1 stack & Jacobian code out of `k_s5_p2_cert_dev`.
template <bool WITH_JAC>
__device__ __noinline__ void d_hot_eval_law_noinline(
    const DevParetoIdx* __restrict__ d_dp, uint32_t hslot, DevIoPtrs io, uint32_t q
) {
    const DevParetoIdx& dp = *d_dp;
    if constexpr (WITH_JAC) {
        d_hot_eval_law_T<0, 2, 2>(dp, hslot, io, q);
    } else if (dp.hot_law_mode == 0) {
        d_hot_eval_law_T<0, 2, 0>(dp, hslot, io, q);
    } else {
        d_hot_eval_law_T<0, 2, 1>(dp, hslot, io, q);
    }
}

// ============================================================================
// Device Helpers: ColdHrepI8 (full 32-bit facet offset; 8B compact for p<=6)
// ============================================================================

template <int kMaxP>
__device__ __forceinline__ bool d_cold_i8_pass_dq(
    const DevParetoIdx& dp, uint32_t foff, uint32_t nf,
    const float* __restrict__ dq_s, float err_a, float& out_max_v,
    bool* __restrict__ out_strict = nullptr
) {
    if (dp.cold_enabled == 0 || nf == 0u) {
        out_max_v = 0.0f;
        if (out_strict != nullptr) *out_strict = false;
        return true;
    }
    const int P = dp.p;
    float mv = -1e9f;
    bool not_strict = false;
    if constexpr (kMaxP <= 6) {
        if (dp.cold_compact6 != 0) {
            const GpuColdFacet8* facs = dp.cold_facets8 + foff;
            for (uint32_t i = 0; i < nf; ++i) {
                uint2 raw = __ldg(reinterpret_cast<const uint2*>(facs + i));
                GpuColdFacet8 fac;
                memcpy(&fac, &raw, 8);
                float nb = __half2float(__ushort_as_half(fac.neg_b_f16));
                float acc = nb;
                #pragma unroll
                for (int j = 0; j < 6; ++j) acc = fmaf((float)fac.a[j], dq_s[j], acc);
                float lim = fabsf(nb) * 6.5e-4f + err_a;
                if (!(acc <= lim)) return false;
                if (out_strict != nullptr && !(acc <= -2.0f * lim)) not_strict = true;
                if (acc > mv) mv = acc;
            }
            out_max_v = mv;
            if (out_strict != nullptr) *out_strict = !not_strict;
            return true;
        }
    }
    for (uint32_t i = 0; i < nf; ++i) {
        uint32_t fi = foff + i;
        float nb = __half2float(__ushort_as_half(__ldg(&dp.cold_neg_b_f16_gen[fi])));
        float acc = nb;
        const int8_t* ar = dp.cold_a_i8_gen + (size_t)fi * (size_t)P;
        if constexpr (kMaxP > 0) {
            #pragma unroll
            for (int j = 0; j < kMaxP; ++j) {
                if (j < P) acc = fmaf((float)__ldg(&ar[j]), dq_s[j], acc);
            }
        } else {
            for (int j = 0; j < P; ++j) acc = fmaf((float)__ldg(&ar[j]), dq_s[j], acc);
        }
        float lim = fabsf(nb) * 6.5e-4f + err_a;
        if (!(acc <= lim)) return false;
        if (out_strict != nullptr && !(acc <= -2.0f * lim)) not_strict = true;
        if (acc > mv) mv = acc;
    }
    out_max_v = mv;
    if (out_strict != nullptr) *out_strict = !not_strict;
    return true;
}

template <int kMaxP>
__device__ __forceinline__ bool d_cold_i8_pass_single_meta(
    const DevParetoIdx& dp, uint32_t li, uint32_t foff, uint32_t nf,
    const float* __restrict__ qh, float& out_max_v
) {
    if (dp.cold_enabled == 0 || nf == 0u) {
        out_max_v = 0.0f;
        return true;
    }
    const int P = dp.p;
    uint32_t cid = li >> dp.cold_chunk_shift;
    const float* cc = dp.cold_chunk_centers + (size_t)cid * (size_t)P;
    constexpr int kArrP = (kMaxP > 0) ? kMaxP : kDynMaxP;
    float dq_s[kArrP];
    float dq_l1 = 0.0f, q_l1 = 0.0f;
    const float inv127 = 1.0f / 127.0f;
    if constexpr (kMaxP > 0) {
        #pragma unroll
        for (int j = 0; j < kMaxP; ++j) {
            if (j < P) {
                float qj = qh[j];
                float d = qj - __ldg(&cc[j]);
                dq_l1 += fabsf(d);
                q_l1 += fabsf(qj);
                dq_s[j] = d * inv127;
            } else {
                dq_s[j] = 0.0f;
            }
        }
    } else {
        for (int j = 0; j < P; ++j) {
            float qj = qh[j];
            float d = qj - __ldg(&cc[j]);
            dq_l1 += fabsf(d);
            q_l1 += fabsf(qj);
            dq_s[j] = d * inv127;
        }
        if (dp.cold_compact6 != 0) {
            for (int j = P; j < 6; ++j) dq_s[j] = 0.0f;
        }
    }
    float err_a = (0.52f / 127.0f) * dq_l1
                + ((float)P + 4.0f) * 1.2e-7f * (1.0f + dq_l1 + q_l1)
                + dp.tol_f32 + 2.0e-6f;
    return d_cold_i8_pass_dq<kMaxP>(dp, foff, nf, dq_s, err_a, out_max_v);
}

// Streaming cold-i8 facet check for kMaxP >= 12 (zero `dq_s[kMaxP]` register array).
template <int kMaxP>
__device__ __forceinline__ bool d_cold_i8_pass_cc(
    const DevParetoIdx& dp, uint32_t foff, uint32_t nf,
    const float* __restrict__ qh, const float* __restrict__ cc,
    float err_a, float& out_max_v, bool* __restrict__ out_strict = nullptr
) {
    if (dp.cold_enabled == 0 || nf == 0u) {
        out_max_v = 0.0f;
        if (out_strict != nullptr) *out_strict = false;
        return true;
    }
    const int P = dp.p;
    const float inv127 = 1.0f / 127.0f;
    float mv = -1e9f;
    bool not_strict = false;
    for (uint32_t i = 0; i < nf; ++i) {
        uint32_t fi = foff + i;
        float nb = __half2float(__ushort_as_half(__ldg(&dp.cold_neg_b_f16_gen[fi])));
        float acc = nb;
        const int8_t* ar = dp.cold_a_i8_gen + (size_t)fi * (size_t)P;
        #pragma unroll
        for (int j = 0; j < kMaxP; ++j) {
            if (j < P) {
                float dj = (qh[j] - __ldg(&cc[j])) * inv127;
                acc = fmaf((float)__ldg(&ar[j]), dj, acc);
            }
        }
        float lim = fabsf(nb) * 6.5e-4f + err_a;
        if (!(acc <= lim)) return false;
        if (out_strict != nullptr && !(acc <= -2.0f * lim)) not_strict = true;
        if (acc > mv) mv = acc;
    }
    out_max_v = mv;
    if (out_strict != nullptr) *out_strict = !not_strict;
    return true;
}

// Out-of-line cold-i8 warm-start helper for kMaxP >= 12: reloads `qh` internally so hot callers
// never take `&qh` or `&dp` and never allocate dead-path `dq_s[kMaxP]` registers.
template <int kMaxP, bool F32_IO>
__device__ __noinline__ bool d_cold_i8_pass_single_meta_noinline(
    const DevParetoIdx* __restrict__ d_dp, DevIoPtrs io, uint32_t q,
    uint32_t li, uint32_t foff, uint32_t nf
) {
    const DevParetoIdx& dp = *d_dp;
    float qh[kMaxP];
    d_load_qh_only_T<kMaxP, F32_IO>(dp, io, q, qh);
    float dummy = 0.0f;
    return d_cold_i8_pass_single_meta<kMaxP>(dp, li, foff, nf, qh, dummy);
}

// ============================================================================
// Device Helpers: Zero-Dup 1.00x k-DOP BVH (I16 & U8Cw; kp = 8, 16, 32, 48, 64)
// ============================================================================

template <int NWORDS>
__device__ __forceinline__ bool d_kdop_i16_slab(
    const uint32_t* __restrict__ bp, const uint32_t* __restrict__ qy, uint32_t* __restrict__ dmin_pair
) {
    uint32_t fail = 0u;
    #pragma unroll
    for (int i = 0; i < NWORDS; ++i) {
        uint32_t qv = qy[i];
        uint32_t dm = __vmins2(__vsubss2(qv, __ldg(&bp[i])), __vsubss2(__ldg(&bp[NWORDS + i]), qv));
        fail |= (dm & 0x80008000u);
        if (dmin_pair) *dmin_pair = __vmins2(*dmin_pair, dm);
    }
    return fail == 0u;
}

template <int NWORDS>
__device__ __forceinline__ bool d_kdop_u8_slab(
    const uint32_t* __restrict__ bp, const uint32_t* __restrict__ uq4, uint32_t* __restrict__ dm4
) {
    uint32_t fail = 0u;
    #pragma unroll
    for (int w = 0; w < NWORDS; ++w) {
        uint32_t qv = uq4[w];
        uint32_t lo = __ldg(&bp[w]);
        uint32_t hi = __ldg(&bp[NWORDS + w]);
        fail |= __vsubus4(lo, qv) | __vsubus4(qv, hi);
        if (dm4) *dm4 = __vminu4(*dm4, __vminu4(__vsubus4(qv, lo), __vsubus4(hi, qv)));
    }
    return fail == 0u;
}

template <int NCH>
__device__ __forceinline__ int d_test_bvh_i16(
    const DevParetoIdx& dp, uint32_t node_idx, const uint32_t* __restrict__ qy,
    uint32_t* __restrict__ hit_ch, int32_t* __restrict__ pen
) {
    const uint8_t* base = dp.bvh_node_buf + (size_t)node_idx * dp.bvh_node_stride;
    const uint32_t* ch_ptr = reinterpret_cast<const uint32_t*>(base);
    const uint32_t* bbase  = reinterpret_cast<const uint32_t*>(base + dp.bvh_bounds_off);
    const int kp = dp.bvh_kp;
    int nhit = 0;

    #pragma unroll 1
    for (int c = 0; c < 8; ++c) {
        uint32_t ch = __ldg(&ch_ptr[c]);
        if (ch == kBvhEmptyChild) break;
        bool ok = true;
        uint32_t dmin_pair = 0x7FFF7FFFu;
        if constexpr (NCH > 0) {
            #pragma unroll
            for (int g = 0; g < NCH; ++g) {
                if (ok) ok = d_kdop_i16_slab<8>(bbase + ((size_t)g * 8u + (size_t)c) * 16u, qy + g * 8, &dmin_pair);
            }
        } else if (kp == 8) {
            ok = d_kdop_i16_slab<4>(bbase + (size_t)c * 8u, qy, &dmin_pair);
        } else {
            const int nch = kp >> 4;
            for (int g = 0; g < nch && ok; ++g) {
                ok = d_kdop_i16_slab<8>(bbase + ((size_t)g * 8u + (size_t)c) * 16u, qy + g * 8, &dmin_pair);
            }
        }
        if (ok) {
            int16_t a0 = (int16_t)(dmin_pair & 0xFFFFu);
            int16_t a1 = (int16_t)(dmin_pair >> 16);
            hit_ch[nhit] = ch;
            pen[nhit] = (a0 < a1) ? (int32_t)a0 : (int32_t)a1;
            nhit++;
        }
    }
    return nhit;
}

template <int NCH>
__device__ __forceinline__ bool d_leaf_kdop_i16(
    const DevParetoIdx& dp, uint32_t li, const uint32_t* __restrict__ qy
) {
    const int lkp = (NCH > 0) ? (NCH * 16) : dp.bvh_leaf_kp;
    const uint32_t* b = reinterpret_cast<const uint32_t*>(dp.bvh_leaf_i16_bounds + (size_t)li * (size_t)(2 * lkp));
    if constexpr (NCH > 0) {
        #pragma unroll
        for (int ch = 0; ch < NCH; ++ch) {
            if (!d_kdop_i16_slab<8>(b + ch * 16, qy + ch * 8, nullptr)) return false;
        }
        return true;
    } else if (lkp == 8) {
        return d_kdop_i16_slab<4>(b, qy, nullptr);
    } else {
        const int nch = lkp >> 4;
        for (int ch = 0; ch < nch; ++ch) {
            if (!d_kdop_i16_slab<8>(b + ch * 16, qy + ch * 8, nullptr)) return false;
        }
        return true;
    }
}

template <int NCH>
__device__ __forceinline__ bool d_quant_y64_u8_packed(
    const double* __restrict__ y64, const float* __restrict__ plo, const float* __restrict__ pinv,
    int kp_dyn, uint32_t* __restrict__ uq4
) {
    auto pack_word = [&](int w) -> bool {
        int d = w * 4;
        double f0 = (y64[d + 0] - (double)__ldg(&plo[d + 0])) * (double)__ldg(&pinv[d + 0]);
        double f1 = (y64[d + 1] - (double)__ldg(&plo[d + 1])) * (double)__ldg(&pinv[d + 1]);
        double f2 = (y64[d + 2] - (double)__ldg(&plo[d + 2])) * (double)__ldg(&pinv[d + 2]);
        double f3 = (y64[d + 3] - (double)__ldg(&plo[d + 3])) * (double)__ldg(&pinv[d + 3]);
        if (!(f0 >= -0.5 && f0 <= 255.5 && f1 >= -0.5 && f1 <= 255.5 &&
              f2 >= -0.5 && f2 <= 255.5 && f3 >= -0.5 && f3 <= 255.5)) {
            return false;
        }
        uint32_t b0 = (uint32_t)max(0, min(255, __double2int_rn(f0)));
        uint32_t b1 = (uint32_t)max(0, min(255, __double2int_rn(f1)));
        uint32_t b2 = (uint32_t)max(0, min(255, __double2int_rn(f2)));
        uint32_t b3 = (uint32_t)max(0, min(255, __double2int_rn(f3)));
        uq4[w] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        return true;
    };
    if constexpr (NCH > 0) {
        #pragma unroll
        for (int w = 0; w < NCH * 4; ++w) {
            if (!pack_word(w)) return false;
        }
    } else {
        const int nwords = kp_dyn >> 2;
        for (int w = 0; w < nwords; ++w) {
            if (!pack_word(w)) return false;
        }
    }
    return true;
}

template <int NCH>
__device__ __forceinline__ int d_test_bvh_u8(
    const DevParetoIdx& dp, uint32_t node_idx, const double* __restrict__ y64,
    uint32_t* __restrict__ hit_ch, int32_t* __restrict__ pen
) {
    const uint8_t* base = dp.bvh_node_buf + (size_t)node_idx * dp.bvh_node_stride;
    const uint32_t* ch_ptr = reinterpret_cast<const uint32_t*>(base);
    const float* plo  = reinterpret_cast<const float*>(base + dp.bvh_plo_off);
    const float* pinv = reinterpret_cast<const float*>(base + dp.bvh_pinv_off);
    const uint32_t* bbase = reinterpret_cast<const uint32_t*>(base + dp.bvh_bounds_off);

    uint32_t uq4[(NCH > 0) ? (NCH * 4) : (kDynMaxKp / 4)];
    if (!d_quant_y64_u8_packed<NCH>(y64, plo, pinv, dp.bvh_kp, uq4)) {
        return 0;
    }

    const int kp = dp.bvh_kp;
    int nhit = 0;
    #pragma unroll 1
    for (int c = 0; c < 8; ++c) {
        uint32_t ch = __ldg(&ch_ptr[c]);
        if (ch == kBvhEmptyChild) break;
        bool ok = true;
        uint32_t dm4 = 0xFFFFFFFFu;
        if constexpr (NCH > 0) {
            #pragma unroll
            for (int g = 0; g < NCH; ++g) {
                if (ok) ok = d_kdop_u8_slab<4>(bbase + ((size_t)g * 8u + (size_t)c) * 8u, uq4 + g * 4, &dm4);
            }
        } else if (kp == 8) {
            ok = d_kdop_u8_slab<2>(bbase + (size_t)c * 4u, uq4, &dm4);
        } else {
            const int nch = kp >> 4;
            for (int g = 0; g < nch && ok; ++g) {
                ok = d_kdop_u8_slab<4>(bbase + ((size_t)g * 8u + (size_t)c) * 8u, uq4 + g * 4, &dm4);
            }
        }
        if (ok) {
            uint32_t m0 = min(dm4 & 0xFFu, (dm4 >> 8) & 0xFFu);
            uint32_t m1 = min((dm4 >> 16) & 0xFFu, (dm4 >> 24) & 0xFFu);
            hit_ch[nhit] = ch;
            pen[nhit] = (int32_t)min(m0, m1);
            nhit++;
        }
    }
    return nhit;
}

template <int NCH>
__device__ __forceinline__ bool d_leaf_kdop_u8(
    const DevParetoIdx& dp, uint32_t li, const uint32_t* __restrict__ uq4
) {
    const int lkp = (NCH > 0) ? (NCH * 16) : dp.bvh_leaf_kp;
    const uint32_t* b = reinterpret_cast<const uint32_t*>(dp.bvh_leaf_u8_bounds + (size_t)li * (size_t)(2 * lkp));
    if constexpr (NCH > 0) {
        #pragma unroll
        for (int g = 0; g < NCH; ++g) {
            if (!d_kdop_u8_slab<4>(b + g * 8, uq4 + g * 4, nullptr)) return false;
        }
        return true;
    } else if (lkp == 8) {
        return d_kdop_u8_slab<2>(b, uq4, nullptr);
    } else {
        const int nch = lkp >> 4;
        for (int g = 0; g < nch; ++g) {
            if (!d_kdop_u8_slab<4>(b + g * 8, uq4 + g * 4, nullptr)) return false;
        }
        return true;
    }
}

// ============================================================================
// Device Helpers: Exact FP64 Certifier (kMaxN in {8, 16, 20, 24, 32} ladder)
//   - Schur LDL^T fast path
//   - Vertex-LU + 2-Pass MGS2 QR (shared union workspace, __noinline__)
//   - Primal-degenerate / rank-deficient overdetermined QR + Lawson-Hanson NNLS
//   - Exact Centered f64 H-rep Fallback (including unconstrained m == 0)
//   - Optional exact analytical Jacobian F_z = dz*/dtheta on every hit path
// ============================================================================

// 1-cycle mathematically exact violation bitmask theorem filter (1:1 with CPU `pass_viol_bitmask`).
__device__ __forceinline__ bool d_pass_viol_bitmask(
    const DevParetoIdx& dp, uint32_t li,
    uint64_t vl0, uint64_t vl1, uint64_t vs0, uint64_t vs1
) {
    if (dp.as_mode == 0) {
        uint64_t w = __ldg(&dp.leaf_mask64[li]);
        return (w == 0ULL) ? (vs0 == 0ULL) : ((w & vl0) != 0ULL);
    } else if (dp.as_mode == 1) {
        uint64_t w0 = __ldg(&dp.leaf_mask128[(size_t)li * 2u]);
        uint64_t w1 = __ldg(&dp.leaf_mask128[(size_t)li * 2u + 1u]);
        return ((w0 | w1) == 0ULL)
            ? ((vs0 | vs1) == 0ULL)
            : (((w0 & vl0) | (w1 & vl1)) != 0ULL);
    }
    return true;
}

// Always returns the true total active-set cardinality `k_total`; stores up to `max_k` indices.
__device__ __forceinline__ int d_decode_as(
    const DevParetoIdx& dp, uint32_t li, uint32_t* __restrict__ act, int max_k
) {
    int k = 0;
    if (dp.as_mode == 0) {
        uint64_t msk = __ldg(&dp.leaf_mask64[li]);
        while (msk) {
            uint32_t bit = (uint32_t)(__ffsll((long long)msk) - 1);
            if (k < max_k) act[k] = bit;
            k++;
            msk &= msk - 1ULL;
        }
    } else if (dp.as_mode == 1) {
        uint64_t m0 = __ldg(&dp.leaf_mask128[(size_t)li * 2u]);
        while (m0) {
            uint32_t bit = (uint32_t)(__ffsll((long long)m0) - 1);
            if (k < max_k) act[k] = bit;
            k++;
            m0 &= m0 - 1ULL;
        }
        uint64_t m1 = __ldg(&dp.leaf_mask128[(size_t)li * 2u + 1u]);
        while (m1) {
            uint32_t bit = (uint32_t)(64 + __ffsll((long long)m1) - 1);
            if (k < max_k) act[k] = bit;
            k++;
            m1 &= m1 - 1ULL;
        }
    } else if (dp.as_mode == 2) {
        uint32_t s = __ldg(&dp.leaf_as_off[li]);
        uint32_t e = __ldg(&dp.leaf_as_off[li + 1u]);
        for (uint32_t idx = s; idx < e; ++idx) {
            if (k < max_k) act[k] = (uint32_t)__ldg(&dp.leaf_as_u8[idx]);
            k++;
        }
    } else {
        uint32_t s = __ldg(&dp.leaf_as_off[li]);
        uint32_t e = __ldg(&dp.leaf_as_off[li + 1u]);
        for (uint32_t idx = s; idx < e; ++idx) {
            if (k < max_k) act[k] = __ldg(&dp.leaf_as_u32[idx]);
            k++;
        }
    }
    return k;
}

template <int kMaxN>
__device__ __noinline__ double d_verify_full_kkt(
    const DevParetoIdx* __restrict__ d_dp, const uint32_t* __restrict__ act, int k,
    const double* __restrict__ th, const double* __restrict__ x,
    const double* __restrict__ lam, double min_lam, double* __restrict__ x_out,
    const double* __restrict__ lam_eq_opt = nullptr
) {
    const DevParetoIdx& dp = *d_dp;
    const int P = dp.p;
    const int N = dp.n;
    const int M = dp.m;
    const int n_eq = dp.n_eq;

    if (!isfinite(min_lam)) return 1e30;
    for (int j = 0; j < N; ++j) {
        if (!isfinite(x[j])) return 1e30;
    }
    for (int i = 0; i < k; ++i) {
        if (!isfinite(lam[i])) return 1e30;
    }

    double c_vec[kMaxN];
    double lin_inf = 0.0;
    for (int j = 0; j < N; ++j) {
        double fq = __ldg(&dp.f0_f64[j]);
        for (int d = 0; d < P; ++d) fq = fma(__ldg(&dp.F_f64[(size_t)j * P + d]), th[d], fq);
        if (!isfinite(fq)) return 1e30;
        c_vec[j] = fq;
        double af = fabs(fq);
        if (af > lin_inf) lin_inf = af;
    }
    double s_d = 1.0 + dp.h_inf_norm + lin_inf;
    if (!isfinite(s_d) || !(s_d > 0.0)) return 1e30;

    double dual_neg = (min_lam < 0.0) ? -min_lam : 0.0;
    double dual_rel = dual_neg / s_d;
    if (!isfinite(dual_rel)) return 1e30;
    if (!(dual_rel <= 1e-9)) return dual_rel;

    double pviol = 0.0, rhs_inf = 0.0;
    for (int i = 0; i < M; ++i) {
        double ax = 0.0;
        for (int j = 0; j < N; ++j) ax = fma(__ldg(&dp.A_f64[(size_t)i * N + j]), x[j], ax);
        double bu = __ldg(&dp.b0_f64[i]);
        for (int d = 0; d < P; ++d) bu = fma(__ldg(&dp.B_f64[(size_t)i * P + d]), th[d], bu);
        if (!isfinite(ax) || !isfinite(bu)) return 1e30;
        double diff = ax - bu;
        if (!isfinite(diff)) return 1e30;
        double r = (__ldg(&dp.is_eq[i]) != 0) ? fabs(diff) : ((diff > 0.0) ? diff : 0.0);
        if (!isfinite(r)) return 1e30;
        if (r > pviol) pviol = r;
        double ab = fabs(bu);
        if (ab > rhs_inf) rhs_inf = ab;
    }
    double s_p = 1.0 + rhs_inf;
    if (!isfinite(s_p) || !(s_p > 0.0)) return 1e30;
    double p_rel = pviol / s_p;
    if (!isfinite(p_rel)) return 1e30;
    if (!(p_rel <= 1e-9)) return p_rel;

    double lam_eq[kMaxN];
    if (lam_eq_opt != nullptr) {
        for (int e = 0; e < n_eq; ++e) {
            double v = lam_eq_opt[e];
            if (!isfinite(v)) return 1e30;
            lam_eq[e] = v;
        }
    } else {
        for (int e = 0; e < n_eq; ++e) {
            double v = __ldg(&dp.lame0_f64[e]);
            for (int d = 0; d < P; ++d) v = fma(__ldg(&dp.Lame_f64[(size_t)e * P + d]), th[d], v);
            for (int i = 0; i < k; ++i) {
                double lv = (lam[i] > 0.0) ? lam[i] : 0.0;
                v = fma(-__ldg(&dp.Me_inv_AeHinvAT[(size_t)e * M + act[i]]), lv, v);
            }
            if (!isfinite(v)) return 1e30;
            lam_eq[e] = v;
        }
    }

    double max_comp = 0.0;
    for (int i = 0; i < k; ++i) {
        uint32_t ai = act[i];
        if (__ldg(&dp.is_eq[ai]) != 0) continue;
        double ax = 0.0;
        for (int j = 0; j < N; ++j) ax = fma(__ldg(&dp.A_f64[(size_t)ai * N + j]), x[j], ax);
        double bu = __ldg(&dp.b0_f64[ai]);
        for (int d = 0; d < P; ++d) bu = fma(__ldg(&dp.B_f64[(size_t)ai * P + d]), th[d], bu);
        double c_val = fabs(lam[i] * (ax - bu));
        if (!isfinite(c_val)) return 1e30;
        if (c_val > max_comp) max_comp = c_val;
    }
    for (int e = 0; e < n_eq; ++e) {
        uint32_t ei = __ldg(&dp.eq[e]);
        double ax = 0.0;
        for (int j = 0; j < N; ++j) ax = fma(__ldg(&dp.A_f64[(size_t)ei * N + j]), x[j], ax);
        double bu = __ldg(&dp.b0_f64[ei]);
        for (int d = 0; d < P; ++d) bu = fma(__ldg(&dp.B_f64[(size_t)ei * P + d]), th[d], bu);
        double c_val = fabs(lam_eq[e] * (ax - bu));
        if (!isfinite(c_val)) return 1e30;
        if (c_val > max_comp) max_comp = c_val;
    }
    double s_c = s_p * s_d;
    if (!isfinite(s_c) || !(s_c > 0.0)) return 1e30;
    double comp_rel = max_comp / s_c;
    if (!isfinite(comp_rel)) return 1e30;
    if (!(comp_rel <= 1e-9)) return comp_rel;

    double stat = 0.0;
    for (int j = 0; j < N; ++j) {
        double hx = 0.0;
        for (int t = 0; t < N; ++t) hx = fma(__ldg(&dp.H_f64[(size_t)j * N + t]), x[t], hx);
        double atlam = 0.0;
        for (int i = 0; i < k; ++i) {
            double lv = (lam[i] > 0.0) ? lam[i] : 0.0;
            atlam = fma(__ldg(&dp.A_f64[(size_t)act[i] * N + j]), lv, atlam);
        }
        for (int e = 0; e < n_eq; ++e) {
            atlam = fma(__ldg(&dp.A_f64[(size_t)__ldg(&dp.eq[e]) * N + j]), lam_eq[e], atlam);
        }
        double s = fabs(hx + c_vec[j] + atlam);
        if (!isfinite(hx) || !isfinite(atlam) || !isfinite(s)) return 1e30;
        if (s > stat) stat = s;
    }
    double stat_rel = stat / s_d;
    if (!isfinite(stat_rel)) return 1e30;

    double kkt = fmax(fmax(p_rel, dual_rel), fmax(comp_rel, stat_rel));
    if (!isfinite(kkt)) return 1e30;
    if (kkt <= 1e-9 && x_out) {
        for (int j = 0; j < N; ++j) x_out[j] = x[j];
    }
    return kkt;
}

// Compute analytical Jacobian column-by-column from QR factors (Q: r x n_red, R: packed tri or dense r x r).
template <int kMaxN, bool PACKED_TRI>
__device__ __forceinline__ void d_write_jac_from_qr(
    const DevParetoIdx* __restrict__ d_dp, const DevIoPtrs& io, uint32_t q,
    const uint32_t* __restrict__ act_b, int r,
    const double* __restrict__ Q, const double* __restrict__ R
) {
    const DevParetoIdx& dp = *d_dp;
    const int P = dp.p;
    const int N = dp.n;
    const int n_red = dp.n_red;
    double dy[kMaxN], du[kMaxN];
    for (int d = 0; d < P; ++d) {
        for (int i = 0; i < r; ++i) {
            int col_i = (i * (i + 1)) >> 1;
            double s = -__ldg(&dp.W_th_f64[(size_t)act_b[i] * P + d]);
            for (int j = 0; j < i; ++j) {
                double r_ji = PACKED_TRI ? R[col_i + j] : R[j * r + i];
                s = fma(-r_ji, dy[j], s);
            }
            double r_ii = PACKED_TRI ? R[col_i + i] : R[i * r + i];
            dy[i] = s / r_ii;
        }
        for (int c = 0; c < n_red; ++c) {
            double s = 0.0;
            for (int col = 0; col < r; ++col) s = fma(-Q[col * n_red + c], dy[col], s);
            du[c] = s;
        }
        for (int j = 0; j < N; ++j) {
            double v = __ldg(&dp.Z_unc_th_f64[(size_t)j * P + d]);
            for (int c = 0; c < n_red; ++c) v = fma(__ldg(&dp.T_u_f64[(size_t)j * n_red + c]), du[c], v);
            d_store_jac_elem(io, q, N, P, j, d, v);
        }
    }
}

// Cold-path Vertex-LU (k == n_red) and 2-pass MGS2 QR (k < n_red) with compact union workspace
// (packed upper-triangular R_tri cuts local stack significantly).
// Sets `out_rank_def = true` ONLY when the active-set matrix is numerically rank-deficient.
template <int kMaxN, bool WITH_JAC>
__device__ __noinline__ double d_certify_qr_or_vertex(
    const DevParetoIdx* __restrict__ d_dp, const uint32_t* __restrict__ act, int k,
    const double* __restrict__ th, double* __restrict__ x_out,
    const DevIoPtrs& io, uint32_t q, bool& out_rank_def
) {
    const DevParetoIdx& dp = *d_dp;
    if constexpr (!WITH_JAC) { (void)io; (void)q; }
    out_rank_def = false;
    const int P = dp.p;
    const int N = dp.n;
    const int n_eq = dp.n_eq;
    const int n_red = dp.n_red;
    if (k <= 0 || k > n_red || N > kMaxN) return 1e30;

    constexpr int kTriSize = (kMaxN * (kMaxN + 1)) / 2;
    union {
        struct {
            double LU[kMaxN * kMaxN];
            double rhs[kMaxN], y[kMaxN], drhs[kMaxN], dy[kMaxN], dx[kMaxN], lam_all[kMaxN];
            int piv[kMaxN], rows[kMaxN];
        } lu;
        struct {
            double Q[kMaxN * kMaxN];
            double R_tri[kTriSize];
            double y[kMaxN], u[kMaxN];
        } qr;
    } work;

    double x[kMaxN], lam[kMaxN];
    double min_lam = 0.0;

    if (k == n_red) {
        for (int e = 0; e < n_eq; ++e) work.lu.rows[e] = (int)__ldg(&dp.eq[e]);
        for (int i = 0; i < k; ++i) work.lu.rows[n_eq + i] = (int)act[i];
        for (int i = 0; i < N; ++i) {
            int ri = work.lu.rows[i];
            work.lu.piv[i] = i;
            for (int j = 0; j < N; ++j) work.lu.LU[i * N + j] = __ldg(&dp.A_f64[(size_t)ri * N + j]);
            double b = __ldg(&dp.b0_f64[ri]);
            for (int d = 0; d < P; ++d) b = fma(__ldg(&dp.B_f64[(size_t)ri * P + d]), th[d], b);
            work.lu.rhs[i] = b;
        }
        for (int col = 0; col < N; ++col) {
            int best = col;
            double bv = fabs(work.lu.LU[col * N + col]);
            for (int r = col + 1; r < N; ++r) {
                double v = fabs(work.lu.LU[r * N + col]);
                if (v > bv) { bv = v; best = r; }
            }
            if (!(bv > 1e-13 && isfinite(bv))) {
                out_rank_def = true;
                return 1e30;
            }
            if (best != col) {
                int tp = work.lu.piv[col]; work.lu.piv[col] = work.lu.piv[best]; work.lu.piv[best] = tp;
                for (int j = 0; j < N; ++j) {
                    double t = work.lu.LU[col * N + j];
                    work.lu.LU[col * N + j] = work.lu.LU[best * N + j];
                    work.lu.LU[best * N + j] = t;
                }
            }
            double inv = 1.0 / work.lu.LU[col * N + col];
            for (int r = col + 1; r < N; ++r) {
                double f = work.lu.LU[r * N + col] * inv;
                work.lu.LU[r * N + col] = f;
                for (int j = col + 1; j < N; ++j) {
                    work.lu.LU[r * N + j] = fma(-f, work.lu.LU[col * N + j], work.lu.LU[r * N + j]);
                }
            }
        }
        for (int i = 0; i < N; ++i) {
            double s = work.lu.rhs[work.lu.piv[i]];
            for (int j = 0; j < i; ++j) s = fma(-work.lu.LU[i * N + j], work.lu.y[j], s);
            work.lu.y[i] = s;
        }
        for (int i = N - 1; i >= 0; --i) {
            double s = work.lu.y[i];
            for (int j = i + 1; j < N; ++j) s = fma(-work.lu.LU[i * N + j], x[j], s);
            x[i] = s / work.lu.LU[i * N + i];
            if (!isfinite(x[i])) return 1e30;
        }
        for (int i = 0; i < N; ++i) {
            double s = __ldg(&dp.f0_f64[i]);
            for (int d = 0; d < P; ++d) s = fma(__ldg(&dp.F_f64[(size_t)i * P + d]), th[d], s);
            for (int j = 0; j < N; ++j) s = fma(__ldg(&dp.H_f64[(size_t)i * N + j]), x[j], s);
            work.lu.drhs[i] = -s;
        }
        for (int i = 0; i < N; ++i) {
            double s = work.lu.drhs[i];
            for (int j = 0; j < i; ++j) s = fma(-work.lu.LU[j * N + i], work.lu.dy[j], s);
            work.lu.dy[i] = s / work.lu.LU[i * N + i];
        }
        for (int i = N - 1; i >= 0; --i) {
            double s = work.lu.dy[i];
            for (int j = i + 1; j < N; ++j) s = fma(-work.lu.LU[j * N + i], work.lu.dx[j], s);
            work.lu.dx[i] = s;
        }
        for (int i = 0; i < N; ++i) work.lu.lam_all[work.lu.piv[i]] = work.lu.dx[i];
        for (int i = 0; i < k; ++i) {
            lam[i] = work.lu.lam_all[n_eq + i];
            if (!isfinite(lam[i])) return 1e30;
            if (lam[i] < min_lam) min_lam = lam[i];
        }
        double kkt = d_verify_full_kkt<kMaxN>(
            d_dp, act, k, th, x, lam, min_lam, x_out, (n_eq > 0) ? work.lu.lam_all : nullptr
        );
        if constexpr (WITH_JAC) {
            if (isfinite(kkt) && kkt <= 1e-9 && d_has_jac(io)) {
                for (int d = 0; d < P; ++d) {
                    for (int i = 0; i < N; ++i) {
                        int ri = work.lu.rows[work.lu.piv[i]];
                        double s = __ldg(&dp.B_f64[(size_t)ri * P + d]);
                        for (int j = 0; j < i; ++j) s = fma(-work.lu.LU[i * N + j], work.lu.y[j], s);
                        work.lu.y[i] = s;
                    }
                    for (int i = N - 1; i >= 0; --i) {
                        double s = work.lu.y[i];
                        for (int j = i + 1; j < N; ++j) s = fma(-work.lu.LU[i * N + j], work.lu.dx[j], s);
                        work.lu.dx[i] = s / work.lu.LU[i * N + i];
                    }
                    for (int i = 0; i < N; ++i) d_store_jac_elem(io, q, N, P, i, d, work.lu.dx[i]);
                }
            }
        }
        return kkt;
    }

    int tri_k = (k * (k + 1)) >> 1;
    for (int i = 0; i < tri_k; ++i) work.qr.R_tri[i] = 0.0;
    for (int col = 0; col < k; ++col) {
        int ai = (int)act[col];
        int col_off = (col * (col + 1)) >> 1;
        for (int r = 0; r < n_red; ++r) {
            work.qr.Q[col * n_red + r] = __ldg(&dp.A_u_f64[(size_t)ai * n_red + r]);
        }
        for (int pass = 0; pass < 2; ++pass) {
            for (int prev = 0; prev < col; ++prev) {
                double dot = 0.0;
                for (int r = 0; r < n_red; ++r) {
                    dot = fma(work.qr.Q[prev * n_red + r], work.qr.Q[col * n_red + r], dot);
                }
                work.qr.R_tri[col_off + prev] += dot;
                for (int r = 0; r < n_red; ++r) {
                    work.qr.Q[col * n_red + r] = fma(-dot, work.qr.Q[prev * n_red + r], work.qr.Q[col * n_red + r]);
                }
            }
        }
        double nrm2 = 0.0;
        for (int r = 0; r < n_red; ++r) {
            nrm2 = fma(work.qr.Q[col * n_red + r], work.qr.Q[col * n_red + r], nrm2);
        }
        if (!(nrm2 > 1e-24 && isfinite(nrm2))) {
            out_rank_def = true;
            return 1e30;
        }
        double nrm = sqrt(nrm2), inv = 1.0 / nrm;
        work.qr.R_tri[col_off + col] = nrm;
        for (int r = 0; r < n_red; ++r) work.qr.Q[col * n_red + r] *= inv;
    }
    for (int i = 0; i < k; ++i) {
        int ai = (int)act[i];
        int col_i = (i * (i + 1)) >> 1;
        double w = __ldg(&dp.w0_f64[ai]);
        for (int d = 0; d < P; ++d) w = fma(__ldg(&dp.W_th_f64[(size_t)ai * P + d]), th[d], w);
        double s = -w;
        for (int j = 0; j < i; ++j) s = fma(-work.qr.R_tri[col_i + j], work.qr.y[j], s);
        work.qr.y[i] = s / work.qr.R_tri[col_i + i];
    }
    for (int i = k - 1; i >= 0; --i) {
        double s = work.qr.y[i];
        for (int j = i + 1; j < k; ++j) {
            s = fma(-work.qr.R_tri[((j * (j + 1)) >> 1) + i], lam[j], s);
        }
        lam[i] = s / work.qr.R_tri[((i * (i + 1)) >> 1) + i];
    }
    for (int i = 0; i < k; ++i) {
        lam[i] /= __ldg(&dp.row_norm_f64[act[i]]);
        if (!isfinite(lam[i])) return 1e30;
        if (lam[i] < min_lam) min_lam = lam[i];
    }
    for (int r = 0; r < n_red; ++r) {
        double s = 0.0;
        for (int col = 0; col < k; ++col) s = fma(-work.qr.Q[col * n_red + r], work.qr.y[col], s);
        if (!isfinite(s)) return 1e30;
        work.qr.u[r] = s;
    }
    for (int r = 0; r < N; ++r) {
        double s = __ldg(&dp.z_unc_c_f64[r]);
        for (int d = 0; d < P; ++d) s = fma(__ldg(&dp.Z_unc_th_f64[(size_t)r * P + d]), th[d], s);
        for (int c = 0; c < n_red; ++c) s = fma(__ldg(&dp.T_u_f64[(size_t)r * n_red + c]), work.qr.u[c], s);
        if (!isfinite(s)) return 1e30;
        x[r] = s;
    }
    double kkt = d_verify_full_kkt<kMaxN>(d_dp, act, k, th, x, lam, min_lam, x_out);
    if constexpr (WITH_JAC) {
        if (isfinite(kkt) && kkt <= 1e-9 && d_has_jac(io)) {
            d_write_jac_from_qr<kMaxN, true>(d_dp, io, q, act, k, work.qr.Q, work.qr.R_tri);
        }
    }
    return kkt;
}

// Cold-path certifier for primal-degenerate (k > n_red) or rank-deficient active sets.
// Uses only 2 kMaxN x kMaxN buffers (Q, R) reused across pivoted QR and Lawson-Hanson NNLS.
template <int kMaxN, bool WITH_JAC>
__device__ __noinline__ double d_certify_primal_degenerate(
    const DevParetoIdx* __restrict__ d_dp, uint32_t li, const double* __restrict__ th,
    double* __restrict__ x_out, const DevIoPtrs& io, uint32_t q
) {
    const DevParetoIdx& dp = *d_dp;
    if constexpr (!WITH_JAC) { (void)io; (void)q; }
    const int P = dp.p;
    const int N = dp.n;
    const int n_red = dp.n_red;
    if (N > kMaxN || n_red <= 0 || n_red > kMaxN) return 1e30;

    uint32_t act[kMaxDegAct];
    int k = d_decode_as(dp, li, act, kMaxDegAct);
    if (k <= 0 || k > kMaxDegAct) return 1e30;

    double w_val[kMaxDegAct];
    double w_inf = 0.0;
    for (int i = 0; i < k; ++i) {
        int ai = (int)act[i];
        double w = __ldg(&dp.w0_f64[ai]);
        for (int d = 0; d < P; ++d) w = fma(__ldg(&dp.W_th_f64[(size_t)ai * P + d]), th[d], w);
        if (!isfinite(w)) return 1e30;
        w_val[i] = w;
        double aw = fabs(w);
        if (aw > w_inf) w_inf = aw;
    }

    // Step 1: Column-pivoted MGS2 QR on A_{u,W}^T (n_red x k)
    double Q[kMaxN * kMaxN], R[kMaxN * kMaxN];
    double v_tmp[kMaxN], y[kMaxN], u[kMaxN], x[kMaxN];
    int basis[kMaxN];
    bool used[kMaxDegAct];
    for (int i = 0; i < k; ++i) used[i] = false;
    for (int i = 0; i < n_red * n_red; ++i) R[i] = 0.0;

    int rank = 0;
    for (int col = 0; col < n_red; ++col) {
        int best_j = -1;
        double best_nrm2 = 0.0;
        for (int j = 0; j < k; ++j) {
            if (used[j]) continue;
            int aj = (int)act[j];
            for (int r = 0; r < n_red; ++r) v_tmp[r] = __ldg(&dp.A_u_f64[(size_t)aj * n_red + r]);
            for (int pass = 0; pass < 2; ++pass) {
                for (int prev = 0; prev < col; ++prev) {
                    double dot = 0.0;
                    for (int r = 0; r < n_red; ++r) dot = fma(Q[prev * n_red + r], v_tmp[r], dot);
                    for (int r = 0; r < n_red; ++r) v_tmp[r] = fma(-dot, Q[prev * n_red + r], v_tmp[r]);
                }
            }
            double n2 = 0.0;
            for (int r = 0; r < n_red; ++r) n2 = fma(v_tmp[r], v_tmp[r], n2);
            if (isfinite(n2) && n2 > best_nrm2) {
                best_nrm2 = n2;
                best_j = j;
            }
        }
        if (best_j < 0 || !(best_nrm2 > 1e-22)) break;

        used[best_j] = true;
        basis[col] = best_j;
        int aj = (int)act[best_j];
        for (int r = 0; r < n_red; ++r) Q[col * n_red + r] = __ldg(&dp.A_u_f64[(size_t)aj * n_red + r]);
        for (int pass = 0; pass < 2; ++pass) {
            for (int prev = 0; prev < col; ++prev) {
                double dot = 0.0;
                for (int r = 0; r < n_red; ++r) {
                    dot = fma(Q[prev * n_red + r], Q[col * n_red + r], dot);
                }
                R[prev * n_red + col] += dot;
                for (int r = 0; r < n_red; ++r) {
                    Q[col * n_red + r] = fma(-dot, Q[prev * n_red + r], Q[col * n_red + r]);
                }
            }
        }
        double n2 = 0.0;
        for (int r = 0; r < n_red; ++r) n2 = fma(Q[col * n_red + r], Q[col * n_red + r], n2);
        if (!(n2 > 1e-24 && isfinite(n2))) break;
        double nrm = sqrt(n2), inv = 1.0 / nrm;
        R[col * n_red + col] = nrm;
        for (int r = 0; r < n_red; ++r) Q[col * n_red + r] *= inv;
        rank = col + 1;
    }
    double cons_tol = 1e-6 * (1.0 + w_inf);
    if (rank == 0) {
        for (int i = 0; i < k; ++i) {
            if (fabs(w_val[i]) > cons_tol) return 1e30;
        }
        for (int r = 0; r < N; ++r) {
            double s = __ldg(&dp.z_unc_c_f64[r]);
            for (int d = 0; d < P; ++d) s = fma(__ldg(&dp.Z_unc_th_f64[(size_t)r * P + d]), th[d], s);
            if (!isfinite(s)) return 1e30;
            x[r] = s;
        }
        double lam_zero[1] = {0.0};
        double kkt = d_verify_full_kkt<kMaxN>(d_dp, act, 0, th, x, lam_zero, 0.0, x_out);
        if constexpr (WITH_JAC) {
            if (isfinite(kkt) && kkt <= 1e-9 && d_has_jac(io)) {
                for (int i = 0; i < N; ++i) {
                    for (int d = 0; d < P; ++d) {
                        d_store_jac_elem(io, q, N, P, i, d, __ldg(&dp.Z_unc_th_f64[(size_t)i * P + d]));
                    }
                }
            }
        }
        return kkt;
    }

    // Pack R in-place from (n_red x n_red) stride to (rank x rank) stride
    uint32_t act_b[kMaxN];
    for (int i = 0; i < rank; ++i) {
        act_b[i] = act[basis[i]];
        if (rank < n_red) {
            for (int j = 0; j < rank; ++j) R[i * rank + j] = R[i * n_red + j];
        }
    }

    // Solve R^T y = -w_B and compute minimum-norm u = -Q y
    for (int i = 0; i < rank; ++i) {
        double s = -w_val[basis[i]];
        for (int j = 0; j < i; ++j) s = fma(-R[j * rank + i], y[j], s);
        y[i] = s / R[i * rank + i];
        if (!isfinite(y[i])) return 1e30;
    }
    double u_norm2 = 0.0;
    for (int r = 0; r < n_red; ++r) {
        double s = 0.0;
        for (int col = 0; col < rank; ++col) s = fma(-Q[col * n_red + r], y[col], s);
        if (!isfinite(s)) return 1e30;
        u[r] = s;
        u_norm2 = fma(s, s, u_norm2);
    }

    // Verify consistency across all k active constraints: A_{u,i}^T u == w_i(theta)
    for (int i = 0; i < k; ++i) {
        int ai = (int)act[i];
        double au = 0.0;
        for (int r = 0; r < n_red; ++r) au = fma(__ldg(&dp.A_u_f64[(size_t)ai * n_red + r]), u[r], au);
        if (!isfinite(au) || fabs(au - w_val[i]) > cons_tol) return 1e30;
    }

    // Reconstruct primal x = z_unc(theta) + T_u * u
    for (int r = 0; r < N; ++r) {
        double s = __ldg(&dp.z_unc_c_f64[r]);
        for (int d = 0; d < P; ++d) s = fma(__ldg(&dp.Z_unc_th_f64[(size_t)r * P + d]), th[d], s);
        for (int c = 0; c < n_red; ++c) s = fma(__ldg(&dp.T_u_f64[(size_t)r * n_red + c]), u[c], s);
        if (!isfinite(s)) return 1e30;
        x[r] = s;
    }

    // Step 2a: Fast basis dual try (R * mu_b = y)
    {
        double mu_b[kMaxN], lam_b[kMaxN];
        double min_mu = 0.0, max_mu = 0.0;
        bool ok_b = true;
        for (int i = rank - 1; i >= 0; --i) {
            double s = y[i];
            for (int j = i + 1; j < rank; ++j) s = fma(-R[i * rank + j], mu_b[j], s);
            mu_b[i] = s / R[i * rank + i];
            if (!isfinite(mu_b[i])) { ok_b = false; break; }
            if (mu_b[i] < min_mu) min_mu = mu_b[i];
            if (fabs(mu_b[i]) > max_mu) max_mu = fabs(mu_b[i]);
        }
        if (ok_b && min_mu >= -1e-9 * (1.0 + max_mu)) {
            double min_lam = 0.0;
            for (int i = 0; i < rank; ++i) {
                lam_b[i] = mu_b[i] / __ldg(&dp.row_norm_f64[act_b[i]]);
                if (lam_b[i] < min_lam) min_lam = lam_b[i];
            }
            double kkt = d_verify_full_kkt<kMaxN>(d_dp, act_b, rank, th, x, lam_b, min_lam, x_out);
            if (isfinite(kkt) && kkt <= 1e-9) {
                if constexpr (WITH_JAC) {
                    if (d_has_jac(io)) d_write_jac_from_qr<kMaxN, false>(d_dp, io, q, act_b, rank, Q, R);
                }
                return kkt;
            }
        }
    }

    // Step 2b: Lawson-Hanson NNLS solving min_{mu >= 0} 0.5 ||A_{u,W}^T mu + u||_2^2 (reusing Q & R)
    // Uses `banned[]` mask (cleared only when `mu` strictly advances) to prevent collinear/duplicate livelocks.
    double mu[kMaxDegAct];
    bool in_p[kMaxDegAct];
    bool banned[kMaxDegAct];
    for (int i = 0; i < k; ++i) { mu[i] = 0.0; in_p[i] = false; banned[i] = false; }
    int p_idx[kMaxN];
    int np = 0;
    double u_norm = sqrt(u_norm2);
    double grad_tol = 1e-12 * (1.0 + u_norm);
    double s_p[kMaxN], res_u[kMaxN];

    for (int outer = 0; outer < 4 * k; ++outer) {
        for (int r = 0; r < n_red; ++r) {
            double rv = -u[r];
            for (int t = 0; t < np; ++t) {
                int j = p_idx[t];
                rv = fma(-__ldg(&dp.A_u_f64[(size_t)act[j] * n_red + r]), mu[j], rv);
            }
            res_u[r] = rv;
        }
        int best_j = -1;
        double best_g = grad_tol;
        for (int j = 0; j < k; ++j) {
            if (in_p[j] || banned[j]) continue;
            int aj = (int)act[j];
            double g = 0.0;
            for (int r = 0; r < n_red; ++r) g = fma(__ldg(&dp.A_u_f64[(size_t)aj * n_red + r]), res_u[r], g);
            if (isfinite(g) && g > best_g) {
                best_g = g;
                best_j = j;
            }
        }
        if (best_j < 0 || np >= n_red) break;

        in_p[best_j] = true;
        p_idx[np++] = best_j;

        bool outer_progressed = false;
        for (int inner = 0; inner < 2 * k && np > 0; ++inner) {
            for (int i = 0; i < np * np; ++i) R[i] = 0.0;
            bool full_rank = true;
            for (int col = 0; col < np; ++col) {
                int aj = (int)act[p_idx[col]];
                for (int r = 0; r < n_red; ++r) Q[col * n_red + r] = __ldg(&dp.A_u_f64[(size_t)aj * n_red + r]);
                for (int pass = 0; pass < 2; ++pass) {
                    for (int prev = 0; prev < col; ++prev) {
                        double dot = 0.0;
                        for (int r = 0; r < n_red; ++r) dot = fma(Q[prev * n_red + r], Q[col * n_red + r], dot);
                        R[prev * np + col] += dot;
                        for (int r = 0; r < n_red; ++r) Q[col * n_red + r] = fma(-dot, Q[prev * n_red + r], Q[col * n_red + r]);
                    }
                }
                double n2 = 0.0;
                for (int r = 0; r < n_red; ++r) n2 = fma(Q[col * n_red + r], Q[col * n_red + r], n2);
                if (!(n2 > 1e-24 && isfinite(n2))) { full_rank = false; break; }
                double nrm = sqrt(n2), inv = 1.0 / nrm;
                R[col * np + col] = nrm;
                for (int r = 0; r < n_red; ++r) Q[col * n_red + r] *= inv;
            }
            if (!full_rank) {
                int dropped = p_idx[--np];
                in_p[dropped] = false;
                mu[dropped] = 0.0;
                banned[dropped] = true;
                break;
            }
            for (int i = 0; i < np; ++i) {
                double qt = 0.0;
                for (int r = 0; r < n_red; ++r) qt = fma(Q[i * n_red + r], -u[r], qt);
                v_tmp[i] = qt;
            }
            double min_s = 1e30;
            bool s_fin = true;
            for (int i = np - 1; i >= 0; --i) {
                double s = v_tmp[i];
                for (int j = i + 1; j < np; ++j) s = fma(-R[i * np + j], s_p[j], s);
                s_p[i] = s / R[i * np + i];
                if (!isfinite(s_p[i])) { s_fin = false; break; }
                if (s_p[i] < min_s) min_s = s_p[i];
            }
            if (!s_fin) {
                int dropped = p_idx[--np];
                in_p[dropped] = false;
                mu[dropped] = 0.0;
                banned[dropped] = true;
                break;
            }
            if (min_s > 0.0) {
                double max_d = 0.0;
                for (int t = 0; t < np; ++t) {
                    int j = p_idx[t];
                    double d = fabs(s_p[t] - mu[j]);
                    if (d > max_d) max_d = d;
                    mu[j] = s_p[t];
                }
                if (max_d > 0.0) outer_progressed = true;
                break;
            }
            double alpha = 1.0;
            int drop_t = -1;
            for (int t = 0; t < np; ++t) {
                if (s_p[t] <= 0.0) {
                    double denom = mu[p_idx[t]] - s_p[t];
                    double cand = (denom > 0.0) ? (mu[p_idx[t]] / denom) : 0.0;
                    if (drop_t < 0 || cand < alpha) {
                        alpha = cand;
                        drop_t = t;
                    }
                }
            }
            if (alpha < 0.0) alpha = 0.0;
            double max_d = 0.0;
            for (int t = 0; t < np; ++t) {
                int j = p_idx[t];
                double delta = alpha * (s_p[t] - mu[j]);
                if (fabs(delta) > max_d) max_d = fabs(delta);
                mu[j] += delta;
            }
            if (max_d > 1e-15) outer_progressed = true;
            int new_np = 0;
            for (int t = 0; t < np; ++t) {
                int j = p_idx[t];
                if (t == drop_t || (mu[j] <= 1e-15 && s_p[t] <= 0.0)) {
                    mu[j] = 0.0;
                    in_p[j] = false;
                    if (!outer_progressed) banned[j] = true;
                } else {
                    p_idx[new_np++] = j;
                }
            }
            np = new_np;
        }
        if (outer_progressed) {
            for (int i = 0; i < k; ++i) banned[i] = false;
        }
    }

    uint32_t act_p[kMaxN];
    double lam_p[kMaxN];
    for (int t = 0; t < np; ++t) {
        int j = p_idx[t];
        act_p[t] = act[j];
        double mv = (mu[j] > 0.0) ? mu[j] : 0.0;
        lam_p[t] = mv / __ldg(&dp.row_norm_f64[act_p[t]]);
    }
    double kkt = d_verify_full_kkt<kMaxN>(d_dp, act_p, np, th, x, lam_p, 0.0, x_out);
    if constexpr (WITH_JAC) {
        if (isfinite(kkt) && kkt <= 1e-9 && d_has_jac(io)) {
            // Re-factor the maximal basis `act_b` into Q, R (only when Jacobian output was requested).
            for (int i = 0; i < rank * rank; ++i) R[i] = 0.0;
            for (int col = 0; col < rank; ++col) {
                int aj = (int)act_b[col];
                for (int r = 0; r < n_red; ++r) Q[col * n_red + r] = __ldg(&dp.A_u_f64[(size_t)aj * n_red + r]);
                for (int pass = 0; pass < 2; ++pass) {
                    for (int prev = 0; prev < col; ++prev) {
                        double dot = 0.0;
                        for (int r = 0; r < n_red; ++r) dot = fma(Q[prev * n_red + r], Q[col * n_red + r], dot);
                        R[prev * rank + col] += dot;
                        for (int r = 0; r < n_red; ++r) Q[col * n_red + r] = fma(-dot, Q[prev * n_red + r], Q[col * n_red + r]);
                    }
                }
                double n2 = 0.0;
                for (int r = 0; r < n_red; ++r) n2 = fma(Q[col * n_red + r], Q[col * n_red + r], n2);
                double nrm = sqrt(n2), inv = 1.0 / nrm;
                R[col * rank + col] = nrm;
                for (int r = 0; r < n_red; ++r) Q[col * n_red + r] *= inv;
            }
            d_write_jac_from_qr<kMaxN, false>(d_dp, io, q, act_b, rank, Q, R);
        }
    }
    return kkt;
}

template <int kMaxN, bool WITH_JAC>
__device__ __noinline__ double d_exact_hrep_certify(
    const DevParetoIdx* __restrict__ d_dp, uint32_t li, const double* __restrict__ th,
    double* __restrict__ x_out, const DevIoPtrs& io, uint32_t q
) {
    const DevParetoIdx& dp = *d_dp;
    if constexpr (!WITH_JAC) { (void)io; (void)q; }
    if (!dp.exact_hs_offsets || !dp.exact_f_z_f64 || !dp.exact_g_z_f64) {
        return 1e30;
    }
    const int P = dp.p;
    const int N = dp.n;
    uint32_t orig_r = __ldg(&dp.bvh_leaf_orig_reg[li]);
    uint64_t h0 = __ldg(&dp.exact_hs_offsets[orig_r]);
    uint64_t h1 = __ldg(&dp.exact_hs_offsets[orig_r + 1u]);
    if (h0 == h1) {
        if (dp.m > 0) return 1e30;
    } else {
        if (!dp.exact_a_hat_f64 || !dp.exact_b_hat_f64) return 1e30;
    }

    double qh[kDynMaxP];
    for (int j = 0; j < P; ++j) {
        double tj = th[j];
        if (!isfinite(tj)) return 1e30;
        double qj = (tj - __ldg(&dp.tc[j])) * __ldg(&dp.inv_ts[j]);
        if (!isfinite(qj)) return 1e30;
        qh[j] = qj;
    }

    if (h0 < h1) {
        double max_v = -1e30;
        for (uint64_t h = h0; h < h1; ++h) {
            const double* row = dp.exact_a_hat_f64 + (size_t)h * (size_t)P;
            double acc = -__ldg(&dp.exact_b_hat_f64[h]);
            for (int j = 0; j < P; ++j) acc = fma(__ldg(&row[j]), qh[j], acc);
            if (!isfinite(acc) || !(acc <= dp.tol_f64)) return 1e30;
            if (acc > max_v) max_v = acc;
        }
        if (!isfinite(max_v) || !(max_v <= dp.tol_f64)) return 1e30;
    }

    double x_loc[kMaxN];
    const double* fz = dp.exact_f_z_f64 + (size_t)orig_r * (size_t)N * (size_t)P;
    const double* gz = dp.exact_g_z_f64 + (size_t)orig_r * (size_t)N;
    for (int i = 0; i < N; ++i) {
        double v = __ldg(&gz[i]);
        for (int d = 0; d < P; ++d) v = fma(__ldg(&fz[i * P + d]), th[d], v);
        if (!isfinite(v)) return 1e30;
        x_loc[i] = v;
    }
    if (x_out) {
        for (int i = 0; i < N; ++i) x_out[i] = x_loc[i];
    }
    if constexpr (WITH_JAC) {
        if (d_has_jac(io)) {
            for (int i = 0; i < N; ++i) {
                for (int d = 0; d < P; ++d) {
                    d_store_jac_elem(io, q, N, P, i, d, __ldg(&fz[i * P + d]));
                }
            }
        }
    }
    return 0.0;
}

template <int kMaxN>
__device__ __noinline__ void d_write_jac_from_ldlt(
    const DevParetoIdx* __restrict__ d_dp, const DevIoPtrs& io, uint32_t q,
    const uint32_t* __restrict__ act, int k,
    const double* __restrict__ L, const double* __restrict__ Dinv
) {
    const DevParetoIdx& dp = *d_dp;
    const int P = dp.p;
    const int N = dp.n;
    const int mp = dp.m_pad;
    double y[kMaxN], v[kMaxN];
    for (int d = 0; d < P; ++d) {
        for (int i = 0; i < k; ++i) {
            int row_i = (i * (i - 1)) >> 1;
            double sy = -__ldg(&dp.Ru_T_f64[(size_t)d * mp + act[i]]);
            for (int j = 0; j < i; ++j) sy -= L[row_i + j] * y[j];
            y[i] = sy;
        }
        for (int i = k - 1; i >= 0; --i) {
            double s = y[i] * Dinv[i];
            for (int t = i + 1; t < k; ++t) s -= L[((t * (t - 1)) >> 1) + i] * v[t];
            v[i] = s;
        }
        for (int j = 0; j < N; ++j) {
            double val = __ldg(&dp.Xe_f64[(size_t)j * P + d]);
            for (int i = 0; i < k; ++i) {
                val = fma(-__ldg(&dp.G_f64[(size_t)act[i] * N + j]), v[i], val);
            }
            d_store_jac_elem(io, q, N, P, j, d, val);
        }
    }
}

template <int kMaxN, bool ALLOW_QR, bool ALLOW_DEGEN, bool WITH_JAC>
__device__ __noinline__ double d_exact_f64_certify(
    const DevParetoIdx* __restrict__ d_dp, uint32_t li, const double* __restrict__ th,
    double* __restrict__ x_out, const DevIoPtrs& io, uint32_t q,
    const double* __restrict__ ru_pre = nullptr,
    const float* __restrict__ ru_abs_pre = nullptr
) {
    const DevParetoIdx& dp = *d_dp;
    if (dp.has_qp_core == 0) {
        return d_exact_hrep_certify<kMaxN, WITH_JAC>(d_dp, li, th, x_out, io, q);
    }
    const int P = dp.p;
    const int N = dp.n;
    const int M = dp.m;
    const int n_red = dp.n_red;

    uint32_t act[kMaxN];
    int k = d_decode_as(dp, li, act, kMaxN);
    double x[kMaxN], lam[kMaxN];
    double min_lam = 0.0;

    if (k == 0 || n_red == 0) {
        for (int r = 0; r < N; ++r) {
            double s = __ldg(&dp.z_unc_c_f64[r]);
            for (int d = 0; d < P; ++d) s = fma(__ldg(&dp.Z_unc_th_f64[(size_t)r * P + d]), th[d], s);
            x[r] = s;
        }
        double kkt = d_verify_full_kkt<kMaxN>(d_dp, act, 0, th, x, lam, 0.0, x_out);
        if constexpr (WITH_JAC) {
            if (isfinite(kkt) && kkt <= 1e-9 && d_has_jac(io)) {
                for (int i = 0; i < N; ++i) {
                    for (int d = 0; d < P; ++d) {
                        d_store_jac_elem(io, q, N, P, i, d, __ldg(&dp.Z_unc_th_f64[(size_t)i * P + d]));
                    }
                }
            }
        }
        return kkt;
    }

    if (k > n_red) {
        if constexpr (ALLOW_DEGEN) {
            return d_certify_primal_degenerate<kMaxN, WITH_JAC>(d_dp, li, th, x_out, io, q);
        } else {
            return 1e30;
        }
    }

    if (dp.force_qr != 0) {
        if constexpr (ALLOW_QR) {
            bool rank_def = false;
            double kkt = d_certify_qr_or_vertex<kMaxN, WITH_JAC>(d_dp, act, k, th, x_out, io, q, rank_def);
            if (rank_def) {
                if constexpr (ALLOW_DEGEN) {
                    return d_certify_primal_degenerate<kMaxN, WITH_JAC>(d_dp, li, th, x_out, io, q);
                } else {
                    return 1e30;
                }
            }
            return kkt;
        } else {
            return 1e30;
        }
    }

    // Well-conditioned fast path: Schur LDL^T + primal check, using optional offline BF16 Banach
    // pre-certification (`dp.ldlt_banach_bf16`) to bypass conservative M-matrix overestimation
    // and avoid the inner `v_inv` recursion on hot hits (falling back to post-factor Higham
    // M-matrix recursion reusing dead `v[]` only when uncached/uncomputed).
    // Directed-rounding FP32 scalars (`_rd` lower bounds / `_ru` upper bounds) trim live FP64
    // register pressure while preserving strict mathematical conservatism on every bound.
    double L[(kMaxN * (kMaxN - 1)) / 2 + 1], Dinv[kMaxN], v[kMaxN], y[kMaxN];
    int mp = dp.m_pad;
    bool ldlt_ok = (dp.well_conditioned_ru != 0);
    bool has_precert = false;
    bool precert_failed = false;
    float precert_cond_lb_f = 0.0f;
    float precert_inv_ub_f = INFINITY;
    if (ldlt_ok && dp.ldlt_banach_bf16 != nullptr && k <= 32) {
        uint32_t packed = __ldg(&dp.ldlt_banach_bf16[li]);
        if (packed == kBanachBf16Uncertified) {
            precert_failed = true;
        } else if (packed != kBanachBf16NotComputed) {
            uint32_t cond_bf = packed & 0xFFFFu;
            uint32_t inv_bf  = packed >> 16;
            if (cond_bf > 0u && cond_bf < 0x7F80u && inv_bf > 0u && inv_bf < 0x7F80u) {
                float c_lb = __uint_as_float(packed << 16);
                float i_ub = __uint_as_float(packed & 0xFFFF0000u);
                if (isfinite(c_lb) && c_lb > 0.0f && isfinite(i_ub) && i_ub > 0.0f) {
                    has_precert = true;
                    precert_cond_lb_f = c_lb;
                    precert_inv_ub_f = i_ub;
                } else {
                    precert_failed = true;
                }
            } else {
                precert_failed = true;
            }
        }
    }

    float th_abs_f[kDynMaxP];
    if (ldlt_ok) {
        for (int d = 0; d < P; ++d) {
            th_abs_f[d] = __double2float_ru(fabs(th[d]));
        }
    }

    float min_d_lb = INFINITY, max_orig_diag_ub = 0.0f, min_piv_ratio_lb = 1.0f;
    double max_abs_l = 0.0;
    float max_abs_ru_ub = 0.0f;
    for (int i = 0; i < k && ldlt_ok; ++i) {
        int ai = (int)act[i];
        if (dp.n_eq > 0 && __ldg(&dp.is_eq[ai]) != 0) { ldlt_ok = false; break; }
        const double* Mi = dp.M_f64 + (size_t)ai * (size_t)mp;
        int row_i = (i * (i - 1)) >> 1;
        double orig_d = __ldg(&Mi[ai]);
        if (!(orig_d > 0.0 && isfinite(orig_d))) { ldlt_ok = false; break; }
        double s_diag = orig_d;
        for (int j = 0; j < i; ++j) {
            double s = __ldg(&Mi[act[j]]);
            int row_j = (j * (j - 1)) >> 1;
            for (int t = 0; t < j; ++t) s -= L[row_j + t] * v[t];
            v[j] = s;
            double lij = s * Dinv[j];
            L[row_i + j] = lij;
            double al = fabs(lij);
            if (!isfinite(al)) { ldlt_ok = false; break; }
            if (al > max_abs_l) max_abs_l = al;
            s_diag -= lij * s;
        }
        if (!ldlt_ok || !(s_diag > 1e-13 && isfinite(s_diag))) { ldlt_ok = false; break; }
        float sd_lb = __double2float_rd(s_diag);
        float od_ub = __double2float_ru(orig_d);
        if (sd_lb < min_d_lb) min_d_lb = sd_lb;
        if (od_ub > max_orig_diag_ub) max_orig_diag_ub = od_ub;
        float piv_lb = __fdiv_rd(sd_lb, od_ub);
        if (piv_lb < min_piv_ratio_lb) min_piv_ratio_lb = piv_lb;
        Dinv[i] = 1.0 / s_diag;
        double ru_i;
        float ru_abs_f;
        if (ru_pre != nullptr) {
            ru_i = ru_pre[ai];
            ru_abs_f = ru_abs_pre[ai];
        } else {
            double ru0_i = __ldg(&dp.ru0_f64[ai]);
            ru_i = ru0_i;
            ru_abs_f = __double2float_ru(fabs(ru0_i));
            for (int d = 0; d < P; ++d) {
                double rt = __ldg(&dp.Ru_T_f64[(size_t)d * mp + ai]);
                ru_i = fma(rt, th[d], ru_i);
                ru_abs_f = __fmaf_ru(__double2float_ru(fabs(rt)), th_abs_f[d], ru_abs_f);
            }
        }
        if (!isfinite(ru_i)) { ldlt_ok = false; break; }
        if (!isfinite(ru_abs_f)) {
            max_abs_ru_ub = INFINITY;
        } else if (isfinite(max_abs_ru_ub)) {
            if (ru_abs_f > max_abs_ru_ub) max_abs_ru_ub = ru_abs_f;
        }
        double sy = -ru_i;
        for (int j = 0; j < i; ++j) sy -= L[row_i + j] * y[j];
        if (!isfinite(sy)) { ldlt_ok = false; break; }
        y[i] = sy;
    }

    if (ldlt_ok) {
        const float max_abs_l_f = isfinite(max_abs_l) ? __double2float_ru(max_abs_l) : INFINITY;
        float diag_ratio_lb = (max_orig_diag_ub > 0.0f && isfinite(max_orig_diag_ub))
            ? __fdiv_rd(min_d_lb, max_orig_diag_ub)
            : 0.0f;
        float base_ratio_lb = (diag_ratio_lb < min_piv_ratio_lb) ? diag_ratio_lb : min_piv_ratio_lb;
        float cond_ratio_lb = 0.0f;
        float inv_norm_ub_f = INFINITY;
        if (precert_failed) {
            cond_ratio_lb = 0.0f;
            inv_norm_ub_f = INFINITY;
        } else if (has_precert) {
            cond_ratio_lb = isfinite(base_ratio_lb) ? fminf(precert_cond_lb_f, base_ratio_lb) : 0.0f;
            float inv_d_ub = (min_d_lb > 0.0f && isfinite(min_d_lb)) ? __fdiv_ru(1.0f, min_d_lb) : INFINITY;
            inv_norm_ub_f = isfinite(inv_d_ub) ? fmaxf(precert_inv_ub_f, inv_d_ub) : INFINITY;
        } else {
            // Fallback Higham M-matrix bound reusing dead `v[]` (zero extra stack).
            double l_inv_ub = 1.0;
            for (int i = 0; i < k; ++i) {
                int row_i = (i * (i - 1)) >> 1;
                double vi = 1.0;
                for (int j = 0; j < i; ++j) {
                    vi = fma(fabs(L[row_i + j]), v[j], vi);
                }
                if (!isfinite(vi)) { l_inv_ub = INFINITY; break; }
                v[i] = vi;
                if (vi > l_inv_ub) l_inv_ub = vi;
            }
            float l_ub_f = isfinite(l_inv_ub) ? __double2float_ru(l_inv_ub) : INFINITY;
            float inv2_ub = __fmul_ru(l_ub_f, l_ub_f);
            cond_ratio_lb = (isfinite(base_ratio_lb) && isfinite(inv2_ub) && inv2_ub >= 1.0f)
                ? __fdiv_rd(base_ratio_lb, inv2_ub)
                : 0.0f;
            inv_norm_ub_f = (isfinite(inv2_ub) && min_d_lb > 0.0f && isfinite(min_d_lb))
                ? __fdiv_ru(__fmul_ru((float)k, inv2_ub), min_d_lb)
                : INFINITY;
        }
        double max_lam = 1.0;
        double lam_l1 = 0.0;
        min_lam = 0.0;
        for (int i = k - 1; i >= 0; --i) {
            double s = y[i] * Dinv[i];
            for (int t = i + 1; t < k; ++t) s -= L[((t * (t - 1)) >> 1) + i] * lam[t];
            if (!isfinite(s)) { ldlt_ok = false; break; }
            lam[i] = s;
            double a = fabs(s);
            lam_l1 += a;
            if (a > max_lam) max_lam = a;
            if (s < min_lam) min_lam = s;
        }

        const bool factor_well_cond = ldlt_ok
            && isfinite(cond_ratio_lb)
            && (cond_ratio_lb >= 1e-6f)
            && isfinite(max_abs_l_f)
            && (max_abs_l_f <= 100.0f);
        const bool fast_trusted = factor_well_cond
            && (cond_ratio_lb >= 1e-4f)
            && (dp.well_conditioned_h != 0);
        const bool allow_early_reject = (!ALLOW_DEGEN) && (dp.n_eq == 0) && fast_trusted;
        const double ru_scale = (isfinite(max_abs_ru_ub) && isfinite(dp.max_ru_est))
            ? fmax((double)max_abs_ru_ub, dp.max_ru_est)
            : INFINITY;
        const double inv_norm_ub = (double)inv_norm_ub_f;
        const double lam_err_scale = (dp.n_eq == 0) ? 1e-11 : 1e-10;
        const double lam_err_ub = lam_err_scale * inv_norm_ub * (1.0 + ru_scale);
        const double lam_tol = 1e-6 * fmax(max_lam, dp.h_inf_norm) + lam_err_ub;
        // Every entry in `act[0..k-1]` is strictly an inequality constraint (equality rows have
        // M[e,e] == 0 and are rejected by `orig_d > 0.0` above), so `lam[0..k-1]` contains ONLY
        // inequality multipliers. When `fast_trusted` holds (including `n_eq > 0` with verified
        // compound H/M_e conditioning and `inv_norm_ub * (1 + ru_scale) <= 1e5`), a strongly
        // negative inequality multiplier `min_lam < -lam_tol` proves non-optimality immediately.
        const bool allow_dual_early_reject = (!ALLOW_DEGEN) && fast_trusted
            && ((dp.n_eq == 0) || (isfinite(inv_norm_ub) && isfinite(ru_scale)
                                   && inv_norm_ub * (1.0 + ru_scale) <= 1e5));
        if (allow_dual_early_reject && isfinite(ru_scale) && isfinite(lam_tol) && min_lam < -lam_tol) {
            return 1e30;
        }

        bool prim_strict = false;
        if (fast_trusted && M <= 256) {
            uint64_t am[4] = {0ULL, 0ULL, 0ULL, 0ULL};
            for (int i = 0; i < k; ++i) {
                uint32_t ai = act[i];
                if (ai < 256u) am[ai >> 6] |= (1ULL << (ai & 63u));
            }
            prim_strict = true;
            bool prim_reject = false;
            const double m_lam_ub = dp.m_max_abs * lam_l1;
            const double m_col_ub = (double)k * dp.m_max_abs;
            const bool have_m_ub = isfinite(dp.m_max_abs) && (dp.m_max_abs >= 0.0)
                && isfinite(m_lam_ub) && isfinite(m_col_ub) && (m_col_ub < 1e300);

            // Mathematically sound FP32 inactive-primal fast-pass: skips FP64 DFMA on ~95%+
            // strictly positive rows; tight/violated rows (<5%) fall through to exact FP64.
            // When `ru_pre` is provided in shared memory, skips ALL `P` `Ru_T` FMAs per row.
            float th_f[kDynMaxP];
            float lam_f[kMaxN];
            bool f32_prim_ready = false;
            constexpr float kF32Eps = 1.1920928955078125e-7f;
            const float f32_err_scale = (float)(P + k + 8) * kF32Eps;
            const bool have_f32_src = (ru_pre != nullptr)
                ? (dp.M_f32 != nullptr)
                : (dp.M_f32 != nullptr && dp.ru0_f32 != nullptr && dp.Ru_T_f32 != nullptr);
            if (M <= 128 && mp <= 128 && have_f32_src) {
                bool ok_f32 = true;
                if (ru_pre == nullptr) {
                    for (int d = 0; d < P; ++d) {
                        float tf = (float)th[d];
                        if (!isfinite(tf) || fabsf(tf) > 1e20f) { ok_f32 = false; break; }
                        th_f[d] = tf;
                    }
                }
                for (int i = 0; i < k && ok_f32; ++i) {
                    float lf = (float)lam[i];
                    if (!isfinite(lf) || fabsf(lf) > 1e20f) { ok_f32 = false; break; }
                    lam_f[i] = lf;
                }
                f32_prim_ready = ok_f32;
            }

            for (int j = 0; j < M; ++j) {
                if ((am[j >> 6] >> (j & 63)) & 1ULL) continue;
                if (__ldg(&dp.is_eq[j]) != 0) continue;
                if (f32_prim_ready) {
                    float s_f;
                    float abs_f;
                    if (ru_pre != nullptr) {
                        s_f = (float)ru_pre[j];
                        abs_f = ru_abs_pre[j];
                    } else {
                        float r0 = __ldg(&dp.ru0_f32[j]);
                        s_f = r0;
                        abs_f = fabsf(r0);
                        for (int d = 0; d < P; ++d) {
                            float rt = __ldg(&dp.Ru_T_f32[(size_t)d * mp + j]);
                            s_f = fmaf(rt, th_f[d], s_f);
                            abs_f = __fmaf_ru(fabsf(rt), fabsf(th_f[d]), abs_f);
                        }
                    }
                    for (int i = 0; i < k; ++i) {
                        float mv = __ldg(&dp.M_f32[(size_t)act[i] * mp + j]);
                        s_f = fmaf(mv, lam_f[i], s_f);
                        abs_f = __fmaf_ru(fabsf(mv), fabsf(lam_f[i]), abs_f);
                    }
                    float err_pass_f = __fadd_ru(__fmul_ru(f32_err_scale, abs_f), 1e-10f);
                    if (isfinite(s_f) && isfinite(err_pass_f) && s_f >= err_pass_f) {
                        continue;
                    }
                }
                double ru_j;
                if (ru_pre != nullptr) {
                    ru_j = ru_pre[j];
                } else {
                    ru_j = __ldg(&dp.ru0_f64[j]);
                    for (int d = 0; d < P; ++d) ru_j = fma(__ldg(&dp.Ru_T_f64[(size_t)d * mp + j]), th[d], ru_j);
                }
                double s = ru_j;
                for (int i = 0; i < k; ++i) {
                    s = fma(__ldg(&dp.M_f64[(size_t)act[i] * mp + j]), lam[i], s);
                }
                // Mathematically equivalent fast-pass: since |M[act[i], j]| <= dp.m_max_abs and
                // abs_sum_exact <= (1 + 2*(k+1)*u) * (|ru_j| + m_max_abs * lam_l1), any row with
                // s >= -1e-11 + 1.0001e-11 * (|ru_j| + m_lam_ub) strictly satisfies s >= -1e-11 +
                // 1e-11 * abs_sum_exact with finite abs_sum & m_col_l1.
                if (have_m_ub && isfinite(ru_j) && isfinite(s)) {
                    double abs_ub = fabs(ru_j) + m_lam_ub;
                    if (isfinite(abs_ub) && abs_ub < 1e300 && s >= -1e-11 + 1.0001e-11 * abs_ub) {
                        continue;
                    }
                }
                double abs_sum = fabs(ru_j);
                double m_col_l1 = 0.0;
                for (int i = 0; i < k; ++i) {
                    double amij = fabs(__ldg(&dp.M_f64[(size_t)act[i] * mp + j]));
                    abs_sum = fma(amij, fabs(lam[i]), abs_sum);
                    m_col_l1 += amij;
                }
                if (!isfinite(ru_j) || !isfinite(s) || !isfinite(abs_sum) || !isfinite(m_col_l1)) {
                    prim_strict = false;
                    ldlt_ok = false;
                    break;
                }
                if (s < -1e-11 + 1e-11 * abs_sum) {
                    prim_strict = false;
                    if (isfinite(lam_err_ub)
                        && s < -1e-5 * (1.0 + abs_sum) - lam_err_ub * m_col_l1) {
                        prim_reject = true;
                        break;
                    }
                }
            }
            if (prim_reject && allow_early_reject && isfinite(inv_norm_ub) && isfinite(ru_scale)
                && inv_norm_ub * (1.0 + ru_scale) <= 1e5) {
                return 1e30;
            }
        }

        if (ldlt_ok) {
            float lam_abs_f[kMaxN];
            for (int i = 0; i < k; ++i) lam_abs_f[i] = __double2float_ru(fabs(lam[i]));
            bool x_fin = true;
            float max_x_abs_ub = 0.0f;
            for (int j = 0; j < N; ++j) {
                double xe0_j = __ldg(&dp.xe0_f64[j]);
                double val = xe0_j;
                float abs_j_f = __double2float_ru(fabs(xe0_j));
                for (int d = 0; d < P; ++d) {
                    double xejd = __ldg(&dp.Xe_f64[(size_t)j * P + d]);
                    val = fma(xejd, th[d], val);
                    abs_j_f = __fmaf_ru(__double2float_ru(fabs(xejd)), th_abs_f[d], abs_j_f);
                }
                for (int i = 0; i < k; ++i) {
                    double gij = __ldg(&dp.G_f64[(size_t)act[i] * N + j]);
                    val = fma(-gij, lam[i], val);
                    abs_j_f = __fmaf_ru(__double2float_ru(fabs(gij)), lam_abs_f[i], abs_j_f);
                }
                if (!isfinite(val)) { x_fin = false; break; }
                x[j] = val;
                if (!isfinite(abs_j_f)) {
                    max_x_abs_ub = INFINITY;
                } else if (isfinite(max_x_abs_ub)) {
                    if (abs_j_f > max_x_abs_ub) max_x_abs_ub = abs_j_f;
                }
            }
            if (x_fin) {
                constexpr double kEps = 2.220446049250313e-16;
                const double sd_lb = 1.0 + dp.h_inf_norm;
                const double x_abs_d = (double)max_x_abs_ub;
                const double diag_ub_d = (double)max_orig_diag_ub;
                const double stat_ub = (dp.xe_stat_err + dp.g_stat_err * lam_l1) / sd_lb
                    + (double)(N + P + k + 4) * kEps
                      * (x_abs_d + (dp.a_inf_norm * lam_l1) / sd_lb);
                const double prim_act_ub = (double)(2 * k + 4) * kEps * diag_ub_d * lam_l1
                    + ((double)(P + k + 2) * x_abs_d
                       + (double)(N + 1) * dp.g_max_abs * lam_l1) * kEps * dp.a_inf_norm
                    + 2.0 * (double)N * dp.g_stat_err * dp.g_max_abs * lam_l1
                    + 1e-11;
                const double comp_ub = (max_lam * prim_act_ub) / sd_lb;
                const bool fast_kkt_certified = isfinite(dp.g_stat_err) && isfinite(dp.g_max_abs)
                    && isfinite(dp.xe_stat_err) && isfinite(lam_l1) && isfinite(x_abs_d)
                    && isfinite(diag_ub_d) && isfinite(stat_ub) && isfinite(prim_act_ub)
                    && isfinite(comp_ub)
                    && (stat_ub <= 2.5e-10) && (prim_act_ub <= 2.5e-10) && (comp_ub <= 2.5e-10);
                if (dp.n_eq == 0 && fast_trusted && prim_strict && min_lam >= 0.0
                    && max_lam < 1e4 && fast_kkt_certified) {
                    if (x_out) {
                        for (int j = 0; j < N; ++j) x_out[j] = x[j];
                    }
                    if constexpr (WITH_JAC) {
                        if (d_has_jac(io)) d_write_jac_from_ldlt<kMaxN>(d_dp, io, q, act, k, L, Dinv);
                    }
                    return 0.0;
                }
                double kkt = d_verify_full_kkt<kMaxN>(d_dp, act, k, th, x, lam, min_lam, x_out);
                if (isfinite(kkt) && kkt <= 1e-9) {
                    if constexpr (!WITH_JAC) {
                        return kkt;
                    } else {
                        if (!d_has_jac(io)) {
                            return kkt;
                        }
                        if (factor_well_cond && dp.well_conditioned_h != 0) {
                            d_write_jac_from_ldlt<kMaxN>(d_dp, io, q, act, k, L, Dinv);
                            return kkt;
                        }
                    }
                }
                // Well-conditioned full-rank active set failed KKT cleanly => wrong region!
                if (allow_early_reject && isfinite(inv_norm_ub) && isfinite(ru_scale)
                    && inv_norm_ub * (1.0 + ru_scale) <= 1e5 && isfinite(kkt) && kkt > 1e-6) {
                    return kkt;
                }
            }
        }
    }

    if constexpr (ALLOW_QR) {
        bool rank_def = false;
        double kkt = d_certify_qr_or_vertex<kMaxN, WITH_JAC>(d_dp, act, k, th, x_out, io, q, rank_def);
        if (rank_def) {
            if constexpr (ALLOW_DEGEN) {
                return d_certify_primal_degenerate<kMaxN, WITH_JAC>(d_dp, li, th, x_out, io, q);
            } else {
                return 1e30;
            }
        }
        return kkt;
    } else {
        return 1e30;
    }
}

// ============================================================================
// Status Helper & Direct-BVH Init Kernel
// ============================================================================

__global__ void k_fill_status_from_reg(
    const uint32_t* __restrict__ orig_reg, uint8_t* __restrict__ status_out, size_t n_batch
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_batch) {
        status_out[idx] = (orig_reg[idx] != EMPQP_REGION_NONE)
            ? (uint8_t)EMPQP_STATUS_HIT_EXPLICIT
            : (uint8_t)EMPQP_STATUS_OUT_OF_DOMAIN;
    }
}

template <int kMaxP>
__global__ void k_init_direct_bvh_miss(
    DevParetoIdx dp, DevIoPtrs io, uint32_t NQ,
    uint32_t* __restrict__ miss_t1_q, uint32_t* __restrict__ miss_t1_cnt
) {
    uint32_t q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= NQ) return;
    bool in_dom = (dp.nr > 0u) && (dp.bvh_root != kBvhEmptyChild) && (
        (io.th_f64 != nullptr)
            ? d_prep_qh_only_T<kMaxP, false>(dp, io, q, nullptr)
            : d_prep_qh_only_T<kMaxP, true>(dp, io, q, nullptr)
    );
    if (!in_dom) {
        d_zero_z_and_jac(io, q, dp.n, dp.p);
        if (io.orig_reg) io.orig_reg[q] = EMPQP_REGION_NONE;
    } else {
        if (io.orig_reg) io.orig_reg[q] = EMPQP_REGION_NONE;
    }
    uint32_t active = __activemask();
    uint32_t m_mask = __ballot_sync(active, in_dom);
    if (m_mask != 0u) {
        int lane = (int)(threadIdx.x & 31);
        int leader = __ffs(m_mask) - 1;
        uint32_t base = 0u;
        if (lane == leader) base = atomicAdd(miss_t1_cnt, (uint32_t)__popc(m_mask));
        base = __shfl_sync(active, base, leader);
        if (in_dom) {
            uint32_t pos = base + (uint32_t)__popc(m_mask & ((1u << lane) - 1u));
            miss_t1_q[pos] = q;
        }
    }
}

// ============================================================================
// STAGE 0 (Optional): Ultra-Lean O(1) Prev-Slot Warm-Start Fast Path
//   - 1-table `orig_warm_meta[prev_r]` replaces 3-level pointer chasing
//   - Specialized <kMaxP, F32_IO, LAW_MODE>: 0 B stack for FullF64 & depth<=2 Rank1
//   - `__launch_bounds__(128, (kMaxP <= 8 && LAW_MODE == 0) ? 6 : 4)` (24 warps/SM for p<=8 FullF64; 128R 0-spill for mode1/2 & p>=12) + `__noinline__` cold helper
//   - Block-aggregated `__shared__` compaction (<=1 global atomicAdd/block; 0 atomics on all-hit batches)
//   - Exact host conservation `n_warm_hits = NQ - n_ood - n_warm_miss` eliminates `d_cnts+5` atomic storms
// ============================================================================

template <int kMaxP, bool F32_IO, int LAW_MODE>
__global__ void __launch_bounds__(128, (kMaxP <= 8 && LAW_MODE == 0) ? 6 : 4) k_s0_warm_fastpath(
    DevParetoIdx dp, const DevParetoIdx* __restrict__ d_dp, DevIoPtrs io, uint32_t NQ,
    const uint32_t* __restrict__ d_prev_slot,
    uint32_t* __restrict__ warm_esc_q,
    uint32_t* __restrict__ warm_esc_li,
    uint32_t* __restrict__ warm_miss_q,
    uint32_t* __restrict__ d_cnts,
    int has_super_tree,
    int track_ood
) {
    constexpr bool WITH_JAC = (LAW_MODE == 2);
    if constexpr (kMaxP < 12) { (void)d_dp; }
    const uint32_t q = blockIdx.x * blockDim.x + threadIdx.x;
    const bool active_t = (q < NQ);
    const int N = dp.n;
    const int P = dp.p;

    uint32_t win_hslot = 0xFFFFFFFFu;
    uint32_t win_orig_r = EMPQP_REGION_NONE;
    uint32_t esc_li = 0xFFFFFFFFu;
    bool is_warm_miss = false;
    bool is_warm_esc = false;
    bool is_ood = false;

    if (active_t) {
        {
            float qh[kMaxP];
            if (dp.nr == 0u || !d_prep_qh_only_T<kMaxP, F32_IO>(dp, io, q, qh)) {
                d_zero_z_and_jac_T<F32_IO ? 1 : 0, WITH_JAC>(io, q, N, P);
                if (io.orig_reg) io.orig_reg[q] = EMPQP_REGION_NONE;
                is_ood = true;
            } else {
                uint32_t prev_r = __ldg(&d_prev_slot[q]);
                if (prev_r < dp.nr && dp.orig_warm_meta != nullptr) {
                    uint2 wm = __ldg(&dp.orig_warm_meta[prev_r]);
                    if ((wm.x & 0x80000000u) != 0u) {
                        uint32_t hslot = wm.x & 0x7FFFFFFFu;
                        int sc = d_hot_screen_3state<kMaxP>(dp, hslot, qh, d_vec_l1<kMaxP>(qh, P));
                        if (sc == 1) {
                            win_hslot = hslot;
                            win_orig_r = prev_r;
                        } else if (sc == 2 && !has_super_tree) {
                            esc_li = wm.y;
                            is_warm_esc = true;
                        }
                    } else if (!has_super_tree || dp.k_hot < dp.nr) {
                        uint32_t li = wm.x;
                        if (li < dp.nr) {
                            uint32_t nf, foff;
                            if (wm.y != 0xFFFFFFFFu) {
                                nf   = wm.y & 127u;
                                foff = wm.y >> 7;
                            } else {
                                uint2 lm = __ldg(&dp.li_meta[li]);
                                nf   = lm.x;
                                foff = lm.y;
                            }
                            bool cold_pass = false;
                            if constexpr (kMaxP >= 12) {
                                cold_pass = d_cold_i8_pass_single_meta_noinline<kMaxP, F32_IO>(
                                    d_dp, io, q, li, foff, nf
                                );
                            } else {
                                float dummy = 0.0f;
                                cold_pass = d_cold_i8_pass_single_meta<kMaxP>(dp, li, foff, nf, qh, dummy);
                            }
                            if (cold_pass) {
                                esc_li = li;
                                is_warm_esc = true;
                            }
                        }
                    }
                }
                if (win_hslot == 0xFFFFFFFFu && !is_warm_esc) {
                    is_warm_miss = true;
                }
            }
        }

        // `qh[kMaxP]` is now out of scope (registers freed before affine law evaluation).
        if (win_hslot != 0xFFFFFFFFu) {
            d_hot_eval_law_T<kMaxP, F32_IO ? 1 : 0, LAW_MODE>(dp, win_hslot, io, q);
            if (io.orig_reg) io.orig_reg[q] = win_orig_r;
        } else if (is_warm_miss || is_warm_esc) {
            if (io.orig_reg) io.orig_reg[q] = EMPQP_REGION_NONE;
        }
    }

    // Block-aggregated compaction across 4 warps (128 threads): <= 1 global atomicAdd per block
    // per active queue, and 0 global atomics on all-hit feasible batches.
    __shared__ uint32_t s_miss_warp[4];
    __shared__ uint32_t s_esc_warp[4];
    __shared__ uint32_t s_ood_warp[4];

    const int warp_id = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const uint32_t lane_lt_mask = (1u << lane) - 1u;

    const uint32_t m_mask = __ballot_sync(0xFFFFFFFFu, is_warm_miss);
    const uint32_t e_mask = __ballot_sync(0xFFFFFFFFu, is_warm_esc);
    const uint32_t o_mask = (track_ood != 0) ? __ballot_sync(0xFFFFFFFFu, is_ood) : 0u;
    if (lane == 0) {
        s_miss_warp[warp_id] = (uint32_t)__popc(m_mask);
        s_esc_warp[warp_id]  = (uint32_t)__popc(e_mask);
        s_ood_warp[warp_id]  = (uint32_t)__popc(o_mask);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        uint32_t m0 = s_miss_warp[0], m1 = s_miss_warp[1], m2 = s_miss_warp[2], m3 = s_miss_warp[3];
        uint32_t m_tot = m0 + m1 + m2 + m3;
        uint32_t m_base = 0u;
        if (m_tot > 0u) {
            uint32_t* cnt_dst = has_super_tree ? (d_cnts + cnt_off(4)) : (d_cnts + cnt_off(2));
            m_base = atomicAdd(cnt_dst, m_tot);
        }
        s_miss_warp[0] = m_base;
        s_miss_warp[1] = m_base + m0;
        s_miss_warp[2] = m_base + m0 + m1;
        s_miss_warp[3] = m_base + m0 + m1 + m2;

        uint32_t e0 = s_esc_warp[0], e1 = s_esc_warp[1], e2 = s_esc_warp[2], e3 = s_esc_warp[3];
        uint32_t e_tot = e0 + e1 + e2 + e3;
        uint32_t e_base = 0u;
        if (e_tot > 0u) {
            e_base = atomicAdd(d_cnts + cnt_off(1), e_tot);
        }
        s_esc_warp[0] = e_base;
        s_esc_warp[1] = e_base + e0;
        s_esc_warp[2] = e_base + e0 + e1;
        s_esc_warp[3] = e_base + e0 + e1 + e2;

        if (track_ood != 0) {
            uint32_t o_tot = s_ood_warp[0] + s_ood_warp[1] + s_ood_warp[2] + s_ood_warp[3];
            if (o_tot > 0u) {
                atomicAdd(d_cnts + cnt_off(7), o_tot);
            }
        }
    }
    __syncthreads();

    if (is_warm_miss) {
        uint32_t pos = s_miss_warp[warp_id] + (uint32_t)__popc(m_mask & lane_lt_mask);
        warm_miss_q[pos] = q;
    }
    if (is_warm_esc) {
        uint32_t ep = s_esc_warp[warp_id] + (uint32_t)__popc(e_mask & lane_lt_mask);
        warm_esc_q[ep] = q;
        warm_esc_li[ep] = esc_li;
    }
}

// ============================================================================
// STAGE 1 & STAGE 2: SuperNode8 Route + Leaf-Sorted Primary Hot-Atlas Fast-Path
// ============================================================================

template <int kMaxP, bool F32_IO>
__global__ void k_s1_route(
    DevParetoIdx dp, DevIoPtrs io, uint32_t NQ,
    uint32_t* __restrict__ out_leaf_key, uint32_t* __restrict__ out_qids
) {
    uint32_t q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= NQ) return;
    float qh[kMaxP];
    if (dp.nr == 0u || !d_prep_qh_only_T<kMaxP, F32_IO>(dp, io, q, qh)) {
        out_leaf_key[q] = kNonFiniteKey;
        out_qids[q] = q;
        return;
    }
    int16_t qi[8];
    if constexpr (kMaxP <= 8) {
        if (dp.super_use_i16 != 0) d_qh_to_qi16<kMaxP>(qh, dp.p, qi);
    }
    out_leaf_key[q] = d_route_from_super<kMaxP>(dp, dp.p1_root, qi, qh);
    out_qids[q] = q;
}

template <int kMaxP, bool F32_IO>
__global__ void k_s1_route_indexed(
    DevParetoIdx dp, DevIoPtrs io, uint32_t NQ,
    const uint32_t* __restrict__ n_cnt_ptr,
    const uint32_t* __restrict__ in_q,
    uint32_t* __restrict__ out_leaf_key,
    uint32_t* __restrict__ out_qids
) {
    const uint32_t NQ_eff = (n_cnt_ptr != nullptr) ? *n_cnt_ptr : NQ;
    if ((size_t)blockIdx.x * blockDim.x >= NQ_eff) return;
    const uint32_t stride = blockDim.x * gridDim.x;
    for (uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < NQ_eff; idx += stride) {
        uint32_t q = in_q[idx];
        float qh[kMaxP];
        d_load_qh_only_T<kMaxP, F32_IO>(dp, io, q, qh);
        int16_t qi[8];
        if constexpr (kMaxP <= 8) {
            if (dp.super_use_i16 != 0) d_qh_to_qi16<kMaxP>(qh, dp.p, qi);
        }
        out_leaf_key[idx] = d_route_from_super<kMaxP>(dp, dp.p1_root, qi, qh);
        out_qids[idx] = q;
    }
}

template <int kMaxP, bool F32_IO, int LAW_MODE>
__global__ void __launch_bounds__(256, (kMaxP <= 12 && LAW_MODE == 0) ? 3 : 2) k_s2_leaf8_hot(
    DevParetoIdx dp, DevIoPtrs io, uint32_t NQ,
    const uint32_t* __restrict__ n_cnt_ptr,
    const uint32_t* __restrict__ leaf_sorted,
    const uint32_t* __restrict__ qid_sorted,
    uint32_t* __restrict__ miss1_q,
    uint32_t* __restrict__ miss1_lid,
    uint32_t* __restrict__ miss1_cnt
) {
    constexpr bool WITH_JAC = (LAW_MODE == 2);
    const uint32_t NQ_eff = (n_cnt_ptr != nullptr) ? *n_cnt_ptr : NQ;
    if ((size_t)blockIdx.x * blockDim.x >= NQ_eff) return;
    const uint32_t NQ_warp = (NQ_eff + 31u) & ~31u;
    const uint32_t stride = blockDim.x * gridDim.x;
    const int P = dp.p;
    const int N = dp.n;
    const int lane = (int)(threadIdx.x & 31);
    const uint32_t lane_lt_mask = (1u << lane) - 1u;

    for (uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x; tid < NQ_warp; tid += stride) {
        uint32_t q = 0u;
        uint32_t lid = 0xFFFFFFFFu;
        bool missed = false;
        bool any_sc2 = false;

        if (tid < NQ_eff) {
            q   = qid_sorted[tid];
            lid = leaf_sorted[tid];
            uint32_t win_hslot = 0xFFFFFFFFu;

            if (lid == kNonFiniteKey) {
                d_zero_z_and_jac_T<F32_IO ? 1 : 0, WITH_JAC>(io, q, N, P);
                if (io.orig_reg) io.orig_reg[q] = EMPQP_REGION_NONE;
            } else {
                if (lid != 0xFFFFFFFFu) {
                    float qh[kMaxP];
                    d_load_qh_only_T<kMaxP, F32_IO>(dp, io, q, qh);
                    float q_l1 = d_vec_l1<kMaxP>(qh, P);
                    #pragma unroll 1
                    for (int c = 0; c < 8; ++c) {
                        uint32_t e = __ldg(&dp.leaves8[lid].cand[c]);
                        if (e == 0xFFFFFFFFu || (e & 0x80000000u) != 0u) break;
                        int sc = d_hot_screen_3state<kMaxP>(dp, e, qh, q_l1);
                        if (sc == 1) {
                            win_hslot = e;
                            break;
                        }
                        if (sc == 2) any_sc2 = true;
                    }
                }
                // `qh[kMaxP]` is dead here; evaluate affine law using freed registers.
                if (win_hslot != 0xFFFFFFFFu) {
                    d_hot_eval_law_T<kMaxP, F32_IO ? 1 : 0, LAW_MODE>(dp, win_hslot, io, q);
                    if (io.orig_reg) io.orig_reg[q] = __ldg(&dp.hot_orig_reg[win_hslot]);
                } else {
                    if (io.orig_reg) io.orig_reg[q] = EMPQP_REGION_NONE;
                    missed = true;
                }
            }
        }

        uint32_t m_mask = __ballot_sync(0xFFFFFFFFu, missed);
        if (m_mask != 0u) {
            int leader = __ffs(m_mask) - 1;
            uint32_t base = 0u;
            if (lane == leader) base = atomicAdd(miss1_cnt, (uint32_t)__popc(m_mask));
            base = __shfl_sync(0xFFFFFFFFu, base, leader);
            if (missed) {
                uint32_t pos = base + (uint32_t)__popc(m_mask & lane_lt_mask);
                miss1_q[pos] = q;
                // Bit 31 == 1: none of primary 8 hot slots returned sc==2 (lid < 0x40000000).
                miss1_lid[pos] = (lid != 0xFFFFFFFFu && !any_sc2) ? (lid | 0x80000000u) : lid;
            }
        }
    }
}

// ============================================================================
// STAGE 3 (Warp-Cooperative Dynamic Work-Stealing):
//   - 1 warp (32 lanes) = 1 query, 4 warps/block (`__launch_bounds__(128, 4)`), 288 B SMEM
//   - Saturates all SMs even on small `miss1` batches, eliminates inter-query SIMT tail
//     divergence, runs 32-way parallel hot/cold scans & 6-way parallel neighbor routing.
// ============================================================================

template <int kMaxP, bool F32_IO, int LAW_MODE>
__global__ void __launch_bounds__(128, 4) k_s3_extra_and_nbr(
    DevParetoIdx dp, const DevParetoIdx* __restrict__ d_dp, DevIoPtrs io,
    const uint32_t* __restrict__ miss1_q,
    const uint32_t* __restrict__ miss1_lid,
    const uint32_t* __restrict__ miss1_cnt,
    uint32_t* __restrict__ work_cursor,
    uint32_t* __restrict__ esc_q,
    uint32_t* __restrict__ esc_cands4,
    uint32_t* __restrict__ esc_cnt,
    uint32_t* __restrict__ miss_t1_q,
    uint32_t* __restrict__ miss_t1_cnt
) {
    (void)d_dp;
    const uint32_t n_m1 = *miss1_cnt;
    if (n_m1 == 0u) return;

    const int P = dp.p;
    const int warp_id = (int)(threadIdx.x >> 5);
    const int lane    = (int)(threadIdx.x & 31);

    __shared__ uint32_t s_tn[4][6];
    __shared__ uint32_t s_tm[4][6];
    __shared__ uint32_t s_seen[4][6];
    __shared__ float    s_pabs[4][(kMaxP > 8) ? 7 : 1];
    __shared__ uint32_t s_r1_chain[4][(LAW_MODE == 1) ? kMaxRank1Depth : 1];
    __shared__ double   s_r1_alpha[4][(LAW_MODE == 1) ? kMaxRank1Depth : 1];
    if constexpr (kMaxP <= 8) { (void)s_pabs; }
    if constexpr (LAW_MODE != 1) { (void)s_r1_chain; (void)s_r1_alpha; }

    while (true) {
        uint32_t idx = 0u;
        if (lane == 0) idx = atomicAdd(work_cursor, 1u);
        idx = __shfl_sync(0xFFFFFFFFu, idx, 0);
        if (idx >= n_m1) break;

        uint32_t q = 0u, raw_lid = 0xFFFFFFFFu;
        if (lane == 0) {
            q       = miss1_q[idx];
            raw_lid = miss1_lid[idx];
        }
        q       = __shfl_sync(0xFFFFFFFFu, q, 0);
        raw_lid = __shfl_sync(0xFFFFFFFFu, raw_lid, 0);

        const bool has_leaf       = (raw_lid != 0xFFFFFFFFu);
        const bool skip_main8_hot = has_leaf && ((raw_lid & 0x80000000u) != 0u);
        const uint32_t lid        = has_leaf ? (raw_lid & 0x7FFFFFFFu) : 0xFFFFFFFFu;

        uint32_t win_hslot = 0xFFFFFFFFu;
        uint32_t my_li0 = 0xFFFFFFFFu, my_li1 = 0xFFFFFFFFu;
        float    my_sc0 = 1e30f,       my_sc1 = 1e30f;

        auto lane_add_cand = [&](uint32_t li, float sc) {
            if (my_li0 == li) {
                if (sc < my_sc0) my_sc0 = sc;
                return;
            }
            if (my_li1 == li) {
                if (sc < my_sc1) my_sc1 = sc;
                if (my_sc1 < my_sc0) {
                    float fs = my_sc0; my_sc0 = my_sc1; my_sc1 = fs;
                    uint32_t fl = my_li0; my_li0 = my_li1; my_li1 = fl;
                }
                return;
            }
            if (sc < my_sc0) {
                my_sc1 = my_sc0; my_li1 = my_li0;
                my_sc0 = sc;     my_li0 = li;
            } else if (sc < my_sc1) {
                my_sc1 = sc;     my_li1 = li;
            }
        };

        {
            float qh[kMaxP];
            d_load_qh_only_T<kMaxP, F32_IO>(dp, io, q, qh);
            const float q_l1 = d_vec_l1<kMaxP>(qh, P);

            uint32_t sc2_slot = 0u;
            auto screen_hot_warp_f32 = [&](uint32_t hslot) -> int {
                if (hslot < dp.k_l3) {
                    uint32_t fac_off  = __ldg(&dp.hot_l3_hdr[(size_t)hslot * 2u]);
                    uint32_t nf_flags = __ldg(&dp.hot_l3_hdr[(size_t)hslot * 2u + 1u]);
                    bool bad_law = (nf_flags & kBadLawBit) != 0u;
                    uint32_t nf  = nf_flags & 0x7FFFFFFFu;
                    if (nf == 0u) return 2;
                    float err = ((float)P + 4.0f) * 1.2e-7f * (1.0f + q_l1);
                    float lim_out = fmaxf(err, 4.0e-6f) + dp.tol_f32;
                    float lim_in  = (dp.force_qr != 0) ? fmaxf(2.0f * err, 2.5e-5f) : fmaxf(err, 4.0e-6f);
                    const int fstride = P + 1;
                    bool not_strict = false;
                    for (uint32_t base_f = 0u; base_f < nf; base_f += 32u) {
                        uint32_t fi = base_f + (uint32_t)lane;
                        bool fail_l = false;
                        if (fi < nf) {
                            const float* row = dp.hot_l3_facets_f32 + (size_t)(fac_off + fi) * (size_t)fstride;
                            float acc = __ldg(&row[0]);
                            #pragma unroll
                            for (int j = 0; j < kMaxP; ++j) {
                                if (j < P) acc = fmaf(__ldg(&row[1 + j]), qh[j], acc);
                            }
                            if (!(acc <= lim_out)) fail_l = true;
                            if (!(acc <= -lim_in)) not_strict = true;
                        }
                        if (__any_sync(0xFFFFFFFFu, fail_l)) return 0;
                    }
                    return (!bad_law && !__any_sync(0xFFFFFFFFu, not_strict)) ? 1 : 2;
                }
                int sc = 0;
                if (lane == 0) sc = d_hot_screen_3state<kMaxP>(dp, hslot, qh, q_l1);
                return __shfl_sync(0xFFFFFFFFu, sc, 0);
            };
            if constexpr (kMaxP < 12) { (void)sc2_slot; (void)screen_hot_warp_f32; }

            // 1. Primary leaf hot extra scan (kMaxP>=12: 32-lane facet-parallel avoids 35 KiB/warp L1 thrash;
            //    kMaxP<=8: 32-way slot-parallel with instant warp exit on hit).
            if (has_leaf && dp.leaf_extra_off != nullptr && dp.s0_hot_cap > 0) {
                uint32_t ex0  = __ldg(&dp.leaf_extra_off[lid]);
                uint32_t hend = __ldg(&dp.leaf_hot_end[lid]);
                uint32_t lim  = min(hend, ex0 + (uint32_t)dp.s0_hot_cap);
                if constexpr (kMaxP >= 12) {
                    for (uint32_t ei = ex0; ei < lim; ++ei) {
                        uint32_t hslot = __ldg(&dp.leaf_extra[ei]);
                        int sc = screen_hot_warp_f32(hslot);
                        if (sc == 1) { win_hslot = hslot; break; }
                        if (sc == 2) {
                            if (lane == (int)(sc2_slot & 31u)) lane_add_cand(__ldg(&dp.hot_li[hslot]), -1e-6f);
                            ++sc2_slot;
                        }
                    }
                } else {
                    for (uint32_t base = ex0; base < lim; base += 32u) {
                        uint32_t ei = base + (uint32_t)lane;
                        uint32_t hslot = 0xFFFFFFFFu;
                        int sc = 0;
                        if (ei < lim) {
                            hslot = __ldg(&dp.leaf_extra[ei]);
                            sc = d_hot_screen_3state<kMaxP>(dp, hslot, qh, q_l1);
                        }
                        uint32_t hit_m = __ballot_sync(0xFFFFFFFFu, sc == 1);
                        if (hit_m != 0u) {
                            int w = __ffs(hit_m) - 1;
                            win_hslot = __shfl_sync(0xFFFFFFFFu, hslot, w);
                            break;
                        }
                        if (sc == 2) lane_add_cand(__ldg(&dp.hot_li[hslot]), -1e-6f);
                    }
                }
            }

            // 2. Top-6 lazy neighbor routing (6-way parallel descent) + 32-way parallel neighbor hot scan.
            int n_seen = 0;
            const int max_flips = min(dp.nbr_flips, 6);
            if (win_hslot == 0xFFFFFFFFu && has_leaf && max_flips > 0
                && dp.p1_root != 0xFFFFFFFFu && (dp.p1_root & 0x80000000u) == 0u) {
                int16_t qi[8];
                if constexpr (kMaxP <= 8) {
                    if (dp.super_use_i16 != 0) d_qh_to_qi16<kMaxP>(qh, P, qi);
                }
                int n_flips = 0;
                if constexpr (kMaxP > 8) {
                    // 7-lane parallel coalesced f32 SuperNode descent (lanes 0..6 evaluate all 7
                    // planes simultaneously in 1 coalesced 32 B transaction per dimension).
                    float    ta[6] = {1e37f, 1e37f, 1e37f, 1e37f, 1e37f, 1e37f};
                    uint32_t tn[6] = {0u, 0u, 0u, 0u, 0u, 0u};
                    uint32_t tm[6] = {0u, 0u, 0u, 0u, 0u, 0u};
                    auto insert_top6 = [&](float a, uint32_t nd_id, uint32_t meta) {
                        if (a < ta[5]) {
                            if (n_flips < 6) ++n_flips;
                            ta[5] = a; tn[5] = nd_id; tm[5] = meta;
                            #pragma unroll
                            for (int s = 5; s > 0; --s) {
                                if (ta[s] < ta[s - 1]) {
                                    float    fa = ta[s - 1]; ta[s - 1] = ta[s]; ta[s] = fa;
                                    uint32_t fn = tn[s - 1]; tn[s - 1] = tn[s]; tn[s] = fn;
                                    uint32_t fm = tm[s - 1]; tm[s - 1] = tm[s]; tm[s] = fm;
                                }
                            }
                        }
                    };
                    uint32_t cur = dp.p1_root;
                    while ((cur & 0x80000000u) == 0u) {
                        bool is_neg = false;
                        bool is_nz  = false;
                        if (lane < 7) {
                            const float* pl = dp.f32_planes + (size_t)cur * (size_t)(P + 1) * 8u;
                            float c0 = __ldg(&pl[lane]);
                            float acc = c0;
                            uint32_t nz_bits = __float_as_uint(c0) & 0x7FFFFFFFu;
                            #pragma unroll
                            for (int j = 0; j < kMaxP; ++j) {
                                if (j < P) {
                                    float wj = __ldg(&pl[(1 + j) * 8 + lane]);
                                    nz_bits |= (__float_as_uint(wj) & 0x7FFFFFFFu);
                                    acc = fmaf(wj, qh[j], acc);
                                }
                            }
                            is_neg = signbit(acc);
                            is_nz  = (nz_bits != 0u);
                            s_pabs[warp_id][lane] = fabsf(acc);
                        }
                        uint32_t sm = __ballot_sync(0xFFFFFFFFu, is_neg);
                        uint32_t nz = __ballot_sync(0xFFFFFFFFu, is_nz);
                        __syncwarp();
                        if (lane == 0) {
                            int b0 = (int)(sm & 1u);
                            if (nz & 1u) insert_top6(s_pabs[warp_id][0], cur, (uint32_t)b0);
                            int s1 = 1 + b0;
                            int b1 = (int)((sm >> s1) & 1u);
                            if ((nz >> s1) & 1u) {
                                insert_top6(s_pabs[warp_id][s1], cur, (1u << 4) | ((uint32_t)b0 << 1) | (uint32_t)b1);
                            }
                            int c2 = (b0 << 1) | b1;
                            int s2 = (s1 << 1) + 1 + b1;
                            int b2 = (int)((sm >> s2) & 1u);
                            if ((nz >> s2) & 1u) {
                                insert_top6(s_pabs[warp_id][s2], cur, (2u << 4) | ((uint32_t)c2 << 1) | (uint32_t)b2);
                            }
                            int c_bits = (c2 << 1) | b2;
                            const GpuSuperNodeMeta* md = dp.f32_meta + cur;
                            uint8_t  meta  = __ldg(&md->child_meta[c_bits]);
                            uint32_t ibase = __ldg(&md->internal_base);
                            uint32_t lbase = __ldg(&md->leaf_base);
                            cur = (meta & 0x80u)
                                ? (0x80000000u | (lbase + (uint32_t)(meta & 0x7Fu)))
                                : (ibase + (uint32_t)(meta & 0x7Fu));
                        }
                        cur = __shfl_sync(0xFFFFFFFFu, cur, 0);
                        __syncwarp();
                    }
                    if (lane == 0) {
                        #pragma unroll
                        for (int f = 0; f < 6; ++f) {
                            s_tn[warp_id][f] = tn[f];
                            s_tm[warp_id][f] = tm[f];
                        }
                    }
                } else if (lane == 0) {
                    float    ta[6] = {1e37f, 1e37f, 1e37f, 1e37f, 1e37f, 1e37f};
                    uint32_t tn[6] = {0u, 0u, 0u, 0u, 0u, 0u};
                    uint32_t tm[6] = {0u, 0u, 0u, 0u, 0u, 0u};
                    auto insert_top6 = [&](float a, uint32_t nd_id, uint32_t meta) {
                        if (a < ta[5]) {
                            if (n_flips < 6) ++n_flips;
                            ta[5] = a; tn[5] = nd_id; tm[5] = meta;
                            #pragma unroll
                            for (int s = 5; s > 0; --s) {
                                if (ta[s] < ta[s - 1]) {
                                    float    fa = ta[s - 1]; ta[s - 1] = ta[s]; ta[s] = fa;
                                    uint32_t fn = tn[s - 1]; tn[s - 1] = tn[s]; tn[s] = fn;
                                    uint32_t fm = tm[s - 1]; tm[s - 1] = tm[s]; tm[s] = fm;
                                }
                            }
                        }
                    };
                    uint32_t cur = dp.p1_root;
                    while ((cur & 0x80000000u) == 0u) {
                        int sidx = 0, c_bits = 0;
                        uint8_t meta = 0;
                        uint32_t ibase = 0, lbase = 0;
                        bool did_i16 = false;
                        if (dp.super_use_i16 != 0) {
                            const GpuSuperNode8I16* nd = dp.nodes_i16 + cur;
                            #pragma unroll
                            for (int lv = 0; lv < 3; ++lv) {
                                uint4 raw = __ldg(reinterpret_cast<const uint4*>(nd->hp[sidx]));
                                bool active = (raw.x | raw.y | raw.z | raw.w) != 0u;
                                int32_t d = (int32_t)(int16_t)(raw.x & 0xFFFFu) * (int32_t)qi[0]
                                          + (int32_t)(int16_t)(raw.x >> 16)     * (int32_t)qi[1]
                                          + (int32_t)(int16_t)(raw.y & 0xFFFFu) * (int32_t)qi[2]
                                          + (int32_t)(int16_t)(raw.y >> 16)     * (int32_t)qi[3]
                                          + (int32_t)(int16_t)(raw.z & 0xFFFFu) * (int32_t)qi[4]
                                          + (int32_t)(int16_t)(raw.z >> 16)     * (int32_t)qi[5]
                                          + (int32_t)(int16_t)(raw.w & 0xFFFFu) * (int32_t)qi[6]
                                          + (int32_t)(int16_t)(raw.w >> 16)     * (int32_t)qi[7];
                                int b = (d < 0) ? 1 : 0;
                                if (active) {
                                    int64_t ad = (d < 0) ? -(int64_t)d : (int64_t)d;
                                    uint32_t mpack = ((uint32_t)lv << 4) | ((uint32_t)c_bits << 1) | (uint32_t)b;
                                    insert_top6((float)ad, cur, mpack);
                                }
                                c_bits = (c_bits << 1) | b;
                                sidx = (sidx << 1) + 1 + b;
                            }
                            meta  = __ldg(&nd->child_meta[c_bits]);
                            ibase = __ldg(&nd->internal_base);
                            lbase = __ldg(&nd->leaf_base);
                            did_i16 = true;
                        }
                        if (!did_i16) {
                            const float* pl = dp.f32_planes + (size_t)cur * (size_t)(P + 1) * 8u;
                            #pragma unroll 1
                            for (int lv = 0; lv < 3; ++lv) {
                                float c0 = __ldg(&pl[sidx]);
                                float acc = c0;
                                uint32_t nz_bits = __float_as_uint(c0) & 0x7FFFFFFFu;
                                #pragma unroll
                                for (int j = 0; j < kMaxP; ++j) {
                                    if (j < P) {
                                        float wj = __ldg(&pl[(1 + j) * 8 + sidx]);
                                        nz_bits |= (__float_as_uint(wj) & 0x7FFFFFFFu);
                                        acc = fmaf(wj, qh[j], acc);
                                    }
                                }
                                int b = signbit(acc) ? 1 : 0;
                                if (nz_bits != 0u) {
                                    uint32_t mpack = ((uint32_t)lv << 4) | ((uint32_t)c_bits << 1) | (uint32_t)b;
                                    insert_top6(fabsf(acc), cur, mpack);
                                }
                                c_bits = (c_bits << 1) | b;
                                sidx = (sidx << 1) + 1 + b;
                            }
                            const GpuSuperNodeMeta* md = dp.f32_meta + cur;
                            meta  = __ldg(&md->child_meta[c_bits]);
                            ibase = __ldg(&md->internal_base);
                            lbase = __ldg(&md->leaf_base);
                        }
                        cur = (meta & 0x80u)
                            ? (0x80000000u | (lbase + (uint32_t)(meta & 0x7Fu)))
                            : (ibase + (uint32_t)(meta & 0x7Fu));
                    }
                    #pragma unroll
                    for (int f = 0; f < 6; ++f) {
                        s_tn[warp_id][f] = tn[f];
                        s_tm[warp_id][f] = tm[f];
                    }
                }
                n_flips = __shfl_sync(0xFFFFFFFFu, n_flips, 0);
                __syncwarp();
                const int lim_flips = (max_flips < n_flips) ? max_flips : n_flips;

                // Route all `lim_flips` neighbor branches IN PARALLEL across lanes `0..lim_flips-1`.
                uint32_t my_nl = 0xFFFFFFFFu;
                if (lane < lim_flips) {
                    uint32_t fnode = s_tn[warp_id][lane];
                    uint32_t fmeta = s_tm[warp_id][lane];
                    int lv0    = (int)(fmeta >> 4);
                    int c_bits = (int)((fmeta >> 1) & 7u);
                    int fb     = 1 - (int)(fmeta & 1u);
                    int sidx   = ((1 << lv0) - 1) + c_bits;
                    c_bits = (c_bits << 1) | fb;
                    sidx   = (sidx << 1) + 1 + fb;
                    uint32_t nxt = d_super_advance_node<kMaxP>(dp, fnode, qi, qh, lv0 + 1, c_bits, sidx);
                    my_nl = d_route_from_super<kMaxP>(dp, nxt, qi, qh);
                }
                if (lane < 6) s_tn[warp_id][lane] = my_nl;
                __syncwarp();

                if (lane == 0) {
                    for (int f = 0; f < lim_flips; ++f) {
                        uint32_t nl = s_tn[warp_id][f];
                        if (nl == 0xFFFFFFFFu || nl == lid) continue;
                        bool dup = false;
                        for (int s = 0; s < n_seen; ++s) {
                            if (s_seen[warp_id][s] == nl) { dup = true; break; }
                        }
                        if (!dup) s_seen[warp_id][n_seen++] = nl;
                    }
                }
                n_seen = __shfl_sync(0xFFFFFFFFu, n_seen, 0);
                __syncwarp();

                // Neighbor main-8 hot scan (kMaxP>=12: facet-parallel; kMaxP<=8: 32-way slot-parallel).
                const int tot_main8 = n_seen * 8;
                if constexpr (kMaxP >= 12) {
                    for (int pos = 0; pos < tot_main8; ++pos) {
                        uint32_t nl = s_seen[warp_id][pos >> 3];
                        uint32_t e  = __ldg(&dp.leaves8[nl].cand[pos & 7]);
                        if (e != 0xFFFFFFFFu && (e & 0x80000000u) == 0u) {
                            int sc = screen_hot_warp_f32(e);
                            if (sc == 1) { win_hslot = e; break; }
                            if (sc == 2) {
                                if (lane == (int)(sc2_slot & 31u)) lane_add_cand(__ldg(&dp.hot_li[e]), -1e-6f);
                                ++sc2_slot;
                            }
                        }
                    }
                } else {
                    for (int base = 0; base < tot_main8; base += 32) {
                        int pos = base + lane;
                        uint32_t hslot = 0xFFFFFFFFu;
                        int sc = 0;
                        if (pos < tot_main8) {
                            uint32_t nl = s_seen[warp_id][pos >> 3];
                            uint32_t e  = __ldg(&dp.leaves8[nl].cand[pos & 7]);
                            if (e != 0xFFFFFFFFu && (e & 0x80000000u) == 0u) {
                                hslot = e;
                                sc = d_hot_screen_3state<kMaxP>(dp, hslot, qh, q_l1);
                            }
                        }
                        uint32_t hit_m = __ballot_sync(0xFFFFFFFFu, sc == 1);
                        if (hit_m != 0u) {
                            int w = __ffs(hit_m) - 1;
                            win_hslot = __shfl_sync(0xFFFFFFFFu, hslot, w);
                            break;
                        }
                        if (sc == 2) lane_add_cand(__ldg(&dp.hot_li[hslot]), -1e-6f);
                    }
                }

                // Neighbor extra hot scan.
                if (win_hslot == 0xFFFFFFFFu && dp.leaf_extra_off != nullptr && dp.nbr_hot_cap > 0) {
                    for (int s = 0; s < n_seen && win_hslot == 0xFFFFFFFFu; ++s) {
                        uint32_t nl   = s_seen[warp_id][s];
                        uint32_t ex0  = __ldg(&dp.leaf_extra_off[nl]);
                        uint32_t hend = __ldg(&dp.leaf_hot_end[nl]);
                        uint32_t lim  = min(hend, ex0 + (uint32_t)dp.nbr_hot_cap);
                        if constexpr (kMaxP >= 12) {
                            for (uint32_t ei = ex0; ei < lim; ++ei) {
                                uint32_t hslot = __ldg(&dp.leaf_extra[ei]);
                                int sc = screen_hot_warp_f32(hslot);
                                if (sc == 1) { win_hslot = hslot; break; }
                                if (sc == 2) {
                                    if (lane == (int)(sc2_slot & 31u)) lane_add_cand(__ldg(&dp.hot_li[hslot]), -1e-6f);
                                    ++sc2_slot;
                                }
                            }
                        } else {
                            for (uint32_t base = ex0; base < lim; base += 32u) {
                                uint32_t ei = base + (uint32_t)lane;
                                uint32_t hslot = 0xFFFFFFFFu;
                                int sc = 0;
                                if (ei < lim) {
                                    hslot = __ldg(&dp.leaf_extra[ei]);
                                    sc = d_hot_screen_3state<kMaxP>(dp, hslot, qh, q_l1);
                                }
                                uint32_t hit_m = __ballot_sync(0xFFFFFFFFu, sc == 1);
                                if (hit_m != 0u) {
                                    int w = __ffs(hit_m) - 1;
                                    win_hslot = __shfl_sync(0xFFFFFFFFu, hslot, w);
                                    break;
                                }
                                if (sc == 2) lane_add_cand(__ldg(&dp.hot_li[hslot]), -1e-6f);
                            }
                        }
                    }
                }
            }

            // 3. Primary-leaf main-8 sc==2 check.
            if (win_hslot == 0xFFFFFFFFu && has_leaf && !skip_main8_hot) {
                if constexpr (kMaxP >= 12) {
                    for (int c = 0; c < 8; ++c) {
                        uint32_t e = __ldg(&dp.leaves8[lid].cand[c]);
                        if (e == 0xFFFFFFFFu || (e & 0x80000000u) != 0u) break;
                        if (screen_hot_warp_f32(e) == 2) {
                            if (lane == (int)(sc2_slot & 31u)) lane_add_cand(__ldg(&dp.hot_li[e]), -1e-6f);
                            ++sc2_slot;
                        }
                    }
                } else if (lane < 8) {
                    uint32_t e = __ldg(&dp.leaves8[lid].cand[lane]);
                    if (e != 0xFFFFFFFFu && (e & 0x80000000u) == 0u) {
                        if (d_hot_screen_3state<kMaxP>(dp, e, qh, q_l1) == 2) {
                            lane_add_cand(__ldg(&dp.hot_li[e]), -1e-6f);
                        }
                    }
                }
            }

            // 4. Cold-region scan (32-way parallel per leaf, warp-wide early exit on cold_strict).
            if (win_hslot == 0xFFFFFFFFu && dp.k_hot < dp.nr) {
                uint32_t cached_cid = 0xFFFFFFFFu;
                const float* cached_cc = nullptr;
                float dq_s[(kMaxP < 12) ? kMaxP : 1];
                if constexpr (kMaxP >= 12) { (void)dq_s; }
                else { (void)cached_cc; }
                float err_a = 0.0f;
                bool cold_early_exit = false;

                auto test_cold_li = [&](uint32_t li) -> bool {
                    uint2 lm = __ldg(&dp.li_meta[li]);
                    uint32_t hn = lm.x;
                    if ((hn & 0x80000000u) != 0u) return false;
                    float score = 0.0f;
                    bool is_strict = false;
                    if (dp.cold_enabled != 0 && hn != 0u) {
                        uint32_t cid = li >> dp.cold_chunk_shift;
                        if (cid != cached_cid) {
                            cached_cid = cid;
                            const float* cc = dp.cold_chunk_centers + (size_t)cid * (size_t)P;
                            float dq_l1 = 0.0f;
                            if constexpr (kMaxP >= 12) {
                                cached_cc = cc;
                                #pragma unroll
                                for (int j = 0; j < kMaxP; ++j) {
                                    if (j < P) dq_l1 += fabsf(qh[j] - __ldg(&cc[j]));
                                }
                            } else {
                                const float inv127 = 1.0f / 127.0f;
                                #pragma unroll
                                for (int j = 0; j < kMaxP; ++j) {
                                    if (j < P) {
                                        float d = qh[j] - __ldg(&cc[j]);
                                        dq_l1 += fabsf(d);
                                        dq_s[j] = d * inv127;
                                    } else {
                                        dq_s[j] = 0.0f;
                                    }
                                }
                            }
                            err_a = (0.52f / 127.0f) * dq_l1
                                  + ((float)P + 4.0f) * 1.2e-7f * (1.0f + dq_l1 + q_l1)
                                  + dp.tol_f32 + 2.0e-6f;
                        }
                        bool cold_ok = false;
                        if constexpr (kMaxP >= 12) {
                            cold_ok = d_cold_i8_pass_cc<kMaxP>(dp, lm.y, hn, qh, cached_cc, err_a, score, &is_strict);
                        } else {
                            cold_ok = d_cold_i8_pass_dq<kMaxP>(dp, lm.y, hn, dq_s, err_a, score, &is_strict);
                        }
                        if (!cold_ok) return false;
                        bool cold_strict = (hn > 0u) && (hn < 120u) && ((hn & 7u) != 0u)
                            && (dp.has_qp_core != 0) && (dp.force_qr == 0) && is_strict;
                        if (cold_strict) {
                            lane_add_cand(li, -1e3f);
                            return true;
                        }
                    }
                    lane_add_cand(li, score);
                    return false;
                };

                auto scan_cold_leaf_warp = [&](uint32_t cur_lid, int cold_cap) {
                    bool hit_s = false;
                    if (lane < 8) {
                        uint32_t e = __ldg(&dp.leaves8[cur_lid].cand[lane]);
                        if (e != 0xFFFFFFFFu && (e & 0x80000000u) != 0u) {
                            hit_s = test_cold_li(e & 0x7FFFFFFFu);
                        }
                    }
                    if (__any_sync(0xFFFFFFFFu, hit_s)) {
                        cold_early_exit = true;
                        return;
                    }
                    if (dp.leaf_extra_off != nullptr && cold_cap > 0) {
                        uint32_t c0  = __ldg(&dp.leaf_hot_end[cur_lid]);
                        uint32_t c1  = __ldg(&dp.leaf_extra_off[cur_lid + 1u]);
                        uint32_t lim = min(c1, c0 + (uint32_t)cold_cap);
                        for (uint32_t base = c0; base < lim; base += 32u) {
                            uint32_t ei = base + (uint32_t)lane;
                            bool hs = (ei < lim) ? test_cold_li(__ldg(&dp.leaf_extra[ei])) : false;
                            if (__any_sync(0xFFFFFFFFu, hs)) {
                                cold_early_exit = true;
                                return;
                            }
                        }
                    }
                };

                if (has_leaf) {
                    scan_cold_leaf_warp(lid, min(dp.s0_cold_cap, 24));
                }
                for (int s = 0; s < n_seen && !cold_early_exit; ++s) {
                    scan_cold_leaf_warp(s_seen[warp_id][s], min(dp.nbr_cold_cap, 8));
                }
            }
        }

        // 5. Evaluate winning hot law OR extract deterministic warp-wide Top-4 distinct candidates.
        if (win_hslot != 0xFFFFFFFFu) {
            if constexpr (LAW_MODE == 0) {
                const int N = dp.n;
                const int n_pad = dp.n_pad;
                const double* fg = dp.hot_laws_f64 + (size_t)win_hslot * (size_t)(P + 1) * (size_t)n_pad;
                for (int i = lane; i < N; i += 32) {
                    double v = __ldg(&fg[i]);
                    #pragma unroll
                    for (int d = 0; d < kMaxP; ++d) {
                        if (d < P) {
                            v = fma(__ldg(&fg[(size_t)(1 + d) * (size_t)n_pad + i]),
                                    d_load_th_mode<F32_IO ? 1 : 0>(io, q, P, d), v);
                        }
                    }
                    d_store_z_mode<F32_IO ? 1 : 0>(io, q, N, i, v);
                }
                if (lane == 0 && io.orig_reg) io.orig_reg[q] = __ldg(&dp.hot_orig_reg[win_hslot]);
            } else if constexpr (LAW_MODE == 1) {
                const int N = dp.n;
                const int n_pad = dp.n_pad;
                const size_t law_stride = (size_t)(P + 1) * (size_t)n_pad;
                uint32_t ri = 0xFFFFFFFFu;
                int len = 0;
                if (lane == 0) {
                    uint32_t cur = __ldg(&dp.r1_reg_meta[win_hslot]);
                    while ((cur & 0x80000000u) == 0u && len < kMaxRank1Depth) {
                        if (cur >= dp.r1_n_children) { cur = 0u; break; }
                        s_r1_chain[warp_id][len++] = cur;
                        cur = __ldg(&dp.r1_child_parent[cur]);
                    }
                    if ((cur & 0x80000000u) != 0u) {
                        uint32_t cand_ri = cur & 0x7FFFFFFFu;
                        if (cand_ri < dp.r1_n_roots) ri = cand_ri;
                    }
                }
                ri  = __shfl_sync(0xFFFFFFFFu, ri, 0);
                len = __shfl_sync(0xFFFFFFFFu, len, 0);
                __syncwarp();
                if (ri == 0xFFFFFFFFu) {
                    for (int i = lane; i < N; i += 32) {
                        d_store_z_mode<F32_IO ? 1 : 0>(io, q, N, i, 0.0);
                    }
                } else {
                    const int cstride = dp.r1_child_stride;
                    const int cols = P + 1;
                    if (lane < len) {
                        const double* cd = dp.r1_child_data_f64 + (size_t)s_r1_chain[warp_id][lane] * (size_t)cstride;
                        double a = __ldg(&cd[P]);
                        #pragma unroll
                        for (int d = 0; d < kMaxP; ++d) {
                            if (d < P) a = fma(__ldg(&cd[d]), d_load_th_mode<F32_IO ? 1 : 0>(io, q, P, d), a);
                        }
                        s_r1_alpha[warp_id][lane] = a;
                    }
                    __syncwarp();
                    const double* fg = dp.r1_root_laws_f64 + (size_t)ri * law_stride;
                    for (int i = lane; i < N; i += 32) {
                        double v = __ldg(&fg[i]);
                        #pragma unroll
                        for (int d = 0; d < kMaxP; ++d) {
                            if (d < P) {
                                v = fma(__ldg(&fg[(size_t)(1 + d) * (size_t)n_pad + i]),
                                        d_load_th_mode<F32_IO ? 1 : 0>(io, q, P, d), v);
                            }
                        }
                        for (int c_idx = len - 1; c_idx >= 0; --c_idx) {
                            const double* cd = dp.r1_child_data_f64 + (size_t)s_r1_chain[warp_id][c_idx] * (size_t)cstride;
                            v = fma(__ldg(&cd[cols + i]), s_r1_alpha[warp_id][c_idx], v);
                        }
                        d_store_z_mode<F32_IO ? 1 : 0>(io, q, N, i, v);
                    }
                }
                if (lane == 0 && io.orig_reg) io.orig_reg[q] = __ldg(&dp.hot_orig_reg[win_hslot]);
            } else {
                if (lane == 0) {
                    d_hot_eval_law_noinline<true>(d_dp, win_hslot, io, q);
                    if (io.orig_reg) io.orig_reg[q] = __ldg(&dp.hot_orig_reg[win_hslot]);
                }
            }
        } else {
            uint32_t top_li[4] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                uint32_t bl = my_li0;
                float    bs = my_sc0;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    uint32_t ol = __shfl_xor_sync(0xFFFFFFFFu, bl, off);
                    float    os = __shfl_xor_sync(0xFFFFFFFFu, bs, off);
                    if (ol != 0xFFFFFFFFu && (bl == 0xFFFFFFFFu || os < bs || (os == bs && ol < bl))) {
                        bs = os;
                        bl = ol;
                    }
                }
                if (bl == 0xFFFFFFFFu) break;
                top_li[r] = bl;
                if (my_li0 == bl) {
                    my_li0 = my_li1; my_sc0 = my_sc1;
                    my_li1 = 0xFFFFFFFFu; my_sc1 = 1e30f;
                } else if (my_li1 == bl) {
                    my_li1 = 0xFFFFFFFFu; my_sc1 = 1e30f;
                }
            }
            if (lane == 0) {
                if (top_li[0] != 0xFFFFFFFFu) {
                    uint32_t ep = atomicAdd(esc_cnt, 1u);
                    esc_q[ep] = q;
                    uint32_t* dst4 = esc_cands4 + (size_t)ep * 4u;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) dst4[i] = top_li[i];
                } else {
                    uint32_t mp = atomicAdd(miss_t1_cnt, 1u);
                    miss_t1_q[mp] = q;
                }
            }
        }
        // Sync warp before reusing per-warp shared memory on the next query.
        __syncwarp();
    }
}

// ============================================================================
// STAGE 4 (Unified Warm + Cold Escalation Certifier)
//   - No kMaxP template dimension (runtime `dp.p` up to `kDynMaxP`)
//   - `__launch_bounds__(32, 8)`: 1 warp/block doubles SM distribution on small `n_esc` while
//     preserving full 255-register budget (0 extra register spills in FP64 LDL^T / KKT loops)
//   - Inside `d_exact_f64_certify`, sound FP32 inactive-primal fast-pass skips ~95%+ FP64 rows
//   - Warm failures append cleanly to `d_warm_miss_q` (zero warm_hits atomics)
// ============================================================================

template <int kMaxN, bool ALLOW_QR, bool WITH_JAC>
__global__ void __launch_bounds__(32, 8) k_s4_esc_f64(
    const DevParetoIdx* __restrict__ d_dp, DevIoPtrs io,
    const uint32_t* __restrict__ esc_q,
    const uint32_t* __restrict__ esc_cands,
    const uint32_t* __restrict__ esc_cnt,
    uint32_t* __restrict__ miss_q,
    uint32_t* __restrict__ miss_cnt,
    int is_warm
) {
    uint32_t n_esc = *esc_cnt;
    if ((size_t)blockIdx.x * blockDim.x >= n_esc) return;
    const DevParetoIdx& dp = *d_dp;

    const uint32_t n_esc_warp = (n_esc + 31u) & ~31u;
    const uint32_t stride = blockDim.x * gridDim.x;
    const int P = dp.p;
    const int N = dp.n;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t lane_lt_mask = (1u << lane) - 1u;
    const int max_c = (is_warm != 0) ? 1 : 4;

    for (uint32_t ei = blockIdx.x * blockDim.x + threadIdx.x; ei < n_esc_warp; ei += stride) {
        const bool active_lane = (ei < n_esc);
        uint32_t q = 0u;
        bool ok = false;

        if (active_lane) {
            q = esc_q[ei];
            double th[kDynMaxP];
            double x_tmp[kMaxN];
            d_load_th_vec(io, q, P, th);
            for (int j = 0; j < N; ++j) x_tmp[j] = 0.0;

            const uint32_t* cands = (is_warm != 0) ? (esc_cands + ei) : (esc_cands + (size_t)ei * 4u);
            for (int c = 0; c < max_c; ++c) {
                uint32_t li = cands[c];
                if (li == 0xFFFFFFFFu) break;
                double kkt = d_exact_f64_certify<kMaxN, ALLOW_QR, false, WITH_JAC>(
                    d_dp, li, th, x_tmp, io, q
                );
                if (isfinite(kkt) && kkt <= 1e-9) {
                    d_store_z_vec(io, q, N, x_tmp);
                    if (io.orig_reg) io.orig_reg[q] = __ldg(&dp.bvh_leaf_orig_reg[li]);
                    ok = true;
                    break;
                }
            }
        }

        uint32_t f_mask = __ballot_sync(0xFFFFFFFFu, active_lane && !ok);
        if (f_mask != 0u) {
            int leader = __ffs(f_mask) - 1;
            uint32_t base = 0u;
            if ((int)lane == leader) base = atomicAdd(miss_cnt, (uint32_t)__popc(f_mask));
            base = __shfl_sync(0xFFFFFFFFu, base, leader);
            if (active_lane && !ok) {
                uint32_t mp = base + (uint32_t)__popc(f_mask & lane_lt_mask);
                miss_q[mp] = q;
            }
        }
    }
}

// ============================================================================
// STAGE 5: Device-Side Async Pass-2 (24-bit Morton Sort + blk=32 Shared Top-K)
// ============================================================================

template <int kMaxP>
__global__ void k_s5_p2_morton_keys(
    DevParetoIdx dp, DevIoPtrs io,
    const uint32_t* __restrict__ miss_q,
    uint32_t n_miss,
    uint32_t* __restrict__ out_keys
) {
    uint32_t mi = blockIdx.x * blockDim.x + threadIdx.x;
    if (mi >= n_miss) return;
    uint32_t q = miss_q[mi];
    const int P = dp.p;
    const int D = (P < 24) ? P : 24;
    const int max_b = (24 + D - 1) / D;
    const double scale_max = (double)((1u << max_b) - 1u);
    constexpr int kArrD = (kMaxP < 24) ? kMaxP : 24;
    uint32_t qbits[kArrD];
    #pragma unroll
    for (int j = 0; j < kArrD; ++j) {
        if (j < D) {
            double v = d_load_th_mode<2>(io, q, P, j);
            double qd = (v - __ldg(&dp.tc[j])) * __ldg(&dp.inv_ts[j]);
            double u = isfinite(qd) ? fmin(1.0, fmax(0.0, 0.5 * qd + 0.5)) : 0.0;
            qbits[j] = (uint32_t)__double2uint_rn(u * scale_max);
        } else {
            qbits[j] = 0u;
        }
    }
    uint32_t code = 0u;
    int out_bits = 0;
    for (int b = max_b - 1; b >= 0 && out_bits < 24; --b) {
        for (int j = 0; j < D && out_bits < 24; ++j) {
            code = (code << 1) | ((qbits[j] >> b) & 1u);
            ++out_bits;
        }
    }
    out_keys[mi] = code;
}

template <int kMaxP>
__global__ void k_s5_p2_prep_dev(
    DevParetoIdx dp, DevIoPtrs io,
    const uint32_t* __restrict__ miss_q,
    const uint32_t* __restrict__ miss_cnt_ptr,
    uint32_t* __restrict__ out_qy_i16,
    double* __restrict__ out_y64_f64
) {
    uint32_t n_miss = *miss_cnt_ptr;
    if ((size_t)blockIdx.x * blockDim.x >= n_miss) return;
    uint32_t stride = blockDim.x * gridDim.x;
    const int P  = dp.p;
    const int kp = dp.bvh_kp;
    const bool need_i16 = (dp.bvh_qmode == 0) || (dp.bvh_leaf_filter == 1);
    const bool need_y64 = (dp.bvh_qmode == 1) || (dp.bvh_leaf_filter == 2);

    for (uint32_t mi = blockIdx.x * blockDim.x + threadIdx.x; mi < n_miss; mi += stride) {
        uint32_t q = miss_q[mi];
        double qh[kMaxP];
        if (io.th_f64 != nullptr) {
            const double* src = io.th_f64 + (size_t)q * (size_t)P;
            #pragma unroll
            for (int j = 0; j < kMaxP; ++j) {
                qh[j] = (j < P) ? ((src[j] - __ldg(&dp.tc[j])) * __ldg(&dp.inv_ts[j])) : 0.0;
            }
        } else {
            const float* src = io.th_f32 + (size_t)q * (size_t)P;
            #pragma unroll
            for (int j = 0; j < kMaxP; ++j) {
                qh[j] = (j < P) ? (((double)src[j] - __ldg(&dp.tc[j])) * __ldg(&dp.inv_ts[j])) : 0.0;
            }
        }

        uint32_t* qdst = need_i16 ? (out_qy_i16 + (size_t)mi * (size_t)(kp >> 1)) : nullptr;
        double*   ydst = need_y64 ? (out_y64_f64 + (size_t)mi * (size_t)kp)       : nullptr;

        for (int d = 0; d < kp; d += 2) {
            double y0 = 0.0, y1 = 0.0;
            #pragma unroll
            for (int u = 0; u < kMaxP; ++u) {
                if (u < P) {
                    y0 = fma(__ldg(&dp.bvh_d_t_f64[(size_t)u * kp + d]), qh[u], y0);
                    y1 = fma(__ldg(&dp.bvh_d_t_f64[(size_t)u * kp + d + 1]), qh[u], y1);
                }
            }
            if (ydst) {
                ydst[d]     = y0;
                ydst[d + 1] = y1;
            }
            if (qdst) {
                double r0 = (y0 - __ldg(&dp.bvh_global_lo_pad[d])) * __ldg(&dp.bvh_q_scale_pad[d]) - 32500.0;
                double r1 = (y1 - __ldg(&dp.bvh_global_lo_pad[d + 1])) * __ldg(&dp.bvh_q_scale_pad[d + 1]) - 32500.0;
                int i0 = isfinite(r0) ? __double2int_rn(fmin(32767.0, fmax(-32767.0, r0))) : 0;
                int i1 = isfinite(r1) ? __double2int_rn(fmin(32767.0, fmax(-32767.0, r1))) : 0;
                qdst[d >> 1] = ((uint32_t)(uint16_t)(int16_t)i0) | (((uint32_t)(uint16_t)(int16_t)i1) << 16);
            }
        }
    }
}

template <int kMaxP>
__global__ void __launch_bounds__(32, 8) k_s5_p2_trav_dev(
    DevParetoIdx dp, DevIoPtrs io,
    const uint32_t* __restrict__ miss_q,
    const uint32_t* __restrict__ miss_cnt_ptr,
    const uint32_t* __restrict__ qy_i16_all,
    const double* __restrict__ y64_f64_all,
    uint32_t* __restrict__ out_topK
) {
    uint32_t n_miss = *miss_cnt_ptr;
    if ((size_t)blockIdx.x * blockDim.x >= n_miss) return;
    __shared__ uint32_t s_top_li[kP2TopK][32];
    __shared__ float    s_top_sc[kP2TopK][32];
    const uint32_t lane = threadIdx.x;
    uint32_t stride = blockDim.x * gridDim.x;
    const int P   = dp.p;
    const int kp  = dp.bvh_kp;
    const int lkp = dp.bvh_leaf_kp;

    for (uint32_t mi = blockIdx.x * blockDim.x + threadIdx.x; mi < n_miss; mi += stride) {
        uint32_t q = miss_q[mi];
        float qh[kMaxP];
        float q_l1 = 0.0f;
        d_load_th_qh<kMaxP>(dp, io, q, nullptr, qh);
        #pragma unroll
        for (int j = 0; j < kMaxP; ++j) {
            if (j < P) q_l1 += fabsf(qh[j]);
        }

        uint32_t qy[kDynMaxKp / 2];
        const double* y64_ptr = nullptr;
        const bool need_i16 = (dp.bvh_qmode == 0) || (dp.bvh_leaf_filter == 1);
        if (need_i16) {
            const uint32_t* qp = qy_i16_all + (size_t)mi * (size_t)(kp >> 1);
            for (int i = 0; i < (kp >> 1); ++i) qy[i] = qp[i];
        }
        const bool need_y64 = (dp.bvh_qmode == 1) || (dp.bvh_leaf_filter == 2);
        if (need_y64) {
            y64_ptr = y64_f64_all + (size_t)mi * (size_t)kp;
        }

        #pragma unroll
        for (int i = 0; i < kP2TopK; ++i) {
            s_top_li[i][lane] = 0xFFFFFFFFu;
            s_top_sc[i][lane] = 1e30f;
        }
        float top_worst = 1e30f;

        uint32_t hot_win_slot = 0xFFFFFFFFu;
        if (dp.bvh_root != kBvhEmptyChild) {
            uint32_t stack[kP2BvhStackCap];
            int sp = 0;
            stack[sp++] = dp.bvh_root;

            while (sp > 0 && hot_win_slot == 0xFFFFFFFFu) {
                uint32_t h = stack[--sp];
                if ((h & 0x80000000u) != 0u) {
                    uint32_t st, cnt;
                    uint32_t uq4[kDynMaxKp / 4];
                    if (dp.bvh_leaf_filter == 2) {
                        GpuLeafMetaU8 lm = dp.bvh_leaf_meta_u8[h & 0x7FFFFFFFu];
                        st  = lm.start;
                        cnt = lm.count;
                        const float* plo = dp.bvh_leaf_plo_pinv + lm.plo_off;
                        if (!d_quant_y64_u8_packed<0>(y64_ptr, plo, plo + lkp, lkp, uq4)) {
                            continue;
                        }
                    } else {
                        st  = h & 0x01FFFFFFu;
                        cnt = ((h >> 25) & 0x3Fu) + 1u;
                    }

                    uint32_t cached_cid = 0xFFFFFFFFu;
                    float dq_s[kMaxP];
                    float err_a = 0.0f;
                    for (uint32_t i = 0; i < cnt; ++i) {
                        uint32_t li = st + i;
                        if (dp.bvh_leaf_filter == 1) {
                            if (!d_leaf_kdop_i16<0>(dp, li, qy)) continue;
                        } else if (dp.bvh_leaf_filter == 2) {
                            if (!d_leaf_kdop_u8<0>(dp, li, uq4)) continue;
                        }

                        uint2 lm = __ldg(&dp.li_meta[li]);
                        uint32_t hn = lm.x;
                        if ((hn & 0x80000000u) != 0u) {
                            uint32_t hslot = hn & 0x7FFFFFFFu;
                            int sc = d_hot_screen_3state<kMaxP>(dp, hslot, qh, q_l1);
                            if (sc == 1) {
                                hot_win_slot = hslot;
                                break;
                            } else if (sc == 2) {
                                float score = -1e-6f;
                                if (score < top_worst) {
                                    int pos = kP2TopK - 1;
                                    while (pos > 0) {
                                        float prev_sc = s_top_sc[pos - 1][lane];
                                        if (!(score < prev_sc)) break;
                                        s_top_sc[pos][lane] = prev_sc;
                                        s_top_li[pos][lane] = s_top_li[pos - 1][lane];
                                        pos--;
                                    }
                                    s_top_sc[pos][lane] = score;
                                    s_top_li[pos][lane] = li;
                                    top_worst = s_top_sc[kP2TopK - 1][lane];
                                }
                            }
                        } else {
                            float score = 0.0f;
                            if (dp.cold_enabled != 0 && hn != 0u) {
                                uint32_t cid = li >> dp.cold_chunk_shift;
                                if (cid != cached_cid) {
                                    cached_cid = cid;
                                    const float* cc = dp.cold_chunk_centers + (size_t)cid * (size_t)P;
                                    float dq_l1 = 0.0f;
                                    const float inv127 = 1.0f / 127.0f;
                                    #pragma unroll
                                    for (int j = 0; j < kMaxP; ++j) {
                                        if (j < P) {
                                            float d = qh[j] - __ldg(&cc[j]);
                                            dq_l1 += fabsf(d);
                                            dq_s[j] = d * inv127;
                                        } else {
                                            dq_s[j] = 0.0f;
                                        }
                                    }
                                    err_a = (0.52f / 127.0f) * dq_l1
                                          + ((float)P + 4.0f) * 1.2e-7f * (1.0f + dq_l1 + q_l1)
                                          + dp.tol_f32 + 2.0e-6f;
                                }
                                if (!d_cold_i8_pass_dq<kMaxP>(dp, lm.y, hn, dq_s, err_a, score)) continue;
                            }
                            if (score < top_worst) {
                                int pos = kP2TopK - 1;
                                while (pos > 0) {
                                    float prev_sc = s_top_sc[pos - 1][lane];
                                    if (!(score < prev_sc)) break;
                                    s_top_sc[pos][lane] = prev_sc;
                                    s_top_li[pos][lane] = s_top_li[pos - 1][lane];
                                    pos--;
                                }
                                s_top_sc[pos][lane] = score;
                                s_top_li[pos][lane] = li;
                                top_worst = s_top_sc[kP2TopK - 1][lane];
                            }
                        }
                    }
                } else {
                    uint32_t hit_ch[8];
                    int32_t  pen[8];
                    int nhit = (dp.bvh_qmode == 0)
                        ? d_test_bvh_i16<0>(dp, h, qy, hit_ch, pen)
                        : d_test_bvh_u8<0>(dp, h, y64_ptr, hit_ch, pen);
                    for (int i = 1; i < nhit; ++i) {
                        uint32_t c = hit_ch[i]; int32_t pv = pen[i]; int j = i - 1;
                        while (j >= 0 && pen[j] > pv) { hit_ch[j + 1] = hit_ch[j]; pen[j + 1] = pen[j]; j--; }
                        hit_ch[j + 1] = c; pen[j + 1] = pv;
                    }
                    for (int i = 0; i < nhit; ++i) if (sp < kP2BvhStackCap) stack[sp++] = hit_ch[i];
                }
            }
        }

        uint32_t* dst = out_topK + (size_t)mi * kP2TopK;
        if (hot_win_slot != 0xFFFFFFFFu) {
            dst[0] = kHotSolvedBit | hot_win_slot;
        } else {
            #pragma unroll
            for (int c = 0; c < kP2TopK; ++c) dst[c] = s_top_li[c][lane];
        }
    }
}

// ============================================================================
// STAGE 5 (Warp-Cooperative): 1 Warp = 1 Query + Fused Prep + Dynamic Queue
//   - Leaf kernel (0 __noinline__ calls -> 0 ABI call-spill overhead)
//   - `__launch_bounds__(128, (kMaxP <= 8) ? 5 : 4)`:
//     20 warps/SM (96R, 0 B spill) for p<=8, 16 warps/SM (128R, 0 B spill) for p>=12
//   - SMEM `s_qh` / `s_dqs` / `s_y64` / warp-uniform scalars eliminate inner-loop register spills
//   - Scoped leaf k-DOP query words (`uq0..3` / `iq0..7`) + single 8B `uint2 li_meta` loads
// ============================================================================

template <int kMaxP, int KP_MODE, int QMODE>
__global__ void __launch_bounds__(128, (kMaxP <= 8) ? 5 : 4) k_s5_p2_trav_warp(
    DevParetoIdx dp, DevIoPtrs io,
    const uint32_t* __restrict__ miss_q,
    const uint32_t* __restrict__ miss_cnt_ptr,
    uint32_t* __restrict__ work_idx_ptr,
    uint32_t* __restrict__ out_topK
) {
    const uint32_t n_miss = *miss_cnt_ptr;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t global_warp = (uint32_t)blockIdx.x * 4u + warp_id;
    if (global_warp >= n_miss) return;

    __shared__ uint32_t s_stack[4][kP2BvhStackCap];
    __shared__ uint32_t s_top_li[4][kP2TopK];
    __shared__ float    s_top_sc[4][kP2TopK];
    __shared__ float    s_qh[4][kMaxP];
    __shared__ float    s_dqs[4][kMaxP];
    __shared__ double   s_y64[4][(QMODE == 0) ? 1 : 32];
    __shared__ float    s_q_l1[4];
    __shared__ float    s_top_worst[4];
    __shared__ float    s_err_a[4];
    __shared__ uint32_t s_cached_cid[4];

    const int P   = dp.p;
    const int kp  = (KP_MODE == 1) ? 16 : ((KP_MODE == 2) ? 32 : dp.bvh_kp);
    const int lkp = (KP_MODE == 1) ? 16 : ((KP_MODE == 2) ? 32 : dp.bvh_leaf_kp);
    const bool use_u8_nodes = (QMODE == 1) ? true : ((QMODE == 0) ? false : (dp.bvh_qmode == 1));
    const bool need_i16     = (QMODE == 0) ? true : ((QMODE == 1) ? false : ((dp.bvh_qmode == 0) || (dp.bvh_leaf_filter == 1)));

    while (true) {
        uint32_t mi = 0u;
        if (lane == 0u) mi = atomicAdd(work_idx_ptr, 1u);
        mi = __shfl_sync(0xFFFFFFFFu, mi, 0);
        if (mi >= n_miss) break;

        uint32_t qy_pair = 0u;
        {
            // 1. Fused Prep: 32-lane parallel q_hat + k-DOP projection; store qh & y64 into SMEM
            // so `qh_d_u`, `qf_u`, and `y64_d` die before entering BVH traversal.
            const uint32_t q = miss_q[mi];
            double qh_d_u = 0.0;
            if ((int)lane < P) {
                double v = d_load_th_mode<2>(io, q, P, (int)lane);
                qh_d_u = (v - __ldg(&dp.tc[lane])) * __ldg(&dp.inv_ts[lane]);
            }
            float qf_u = ((int)lane < P) ? (float)qh_d_u : 0.0f;
            float q_l1 = fabsf(qf_u);
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                q_l1 += __shfl_xor_sync(0xFFFFFFFFu, q_l1, off);
            }

            __syncwarp();
            if ((int)lane < kMaxP) s_qh[warp_id][lane] = qf_u;
            if (lane == 0u) {
                s_q_l1[warp_id] = q_l1;
                s_top_worst[warp_id] = 1e30f;
                s_err_a[warp_id] = 0.0f;
                s_cached_cid[warp_id] = 0xFFFFFFFFu;
            }
            __syncwarp();

            double y64_d = 0.0;
            for (int u = 0; u < P; ++u) {
                double qhu = __shfl_sync(0xFFFFFFFFu, qh_d_u, u);
                if ((int)lane < kp) {
                    y64_d = fma(__ldg(&dp.bvh_d_t_f64[(size_t)u * (size_t)kp + lane]), qhu, y64_d);
                }
            }
            if constexpr (QMODE != 0) {
                if ((int)lane < kp) s_y64[warp_id][lane] = y64_d;
                __syncwarp();
            } else {
                (void)s_y64;
            }

            if (need_i16) {
                int16_t q16_d = 0;
                if ((int)lane < kp) {
                    double r = (y64_d - __ldg(&dp.bvh_global_lo_pad[lane])) * __ldg(&dp.bvh_q_scale_pad[lane]) - 32500.0;
                    int iv = isfinite(r) ? __double2int_rn(fmin(32767.0, fmax(-32767.0, r))) : 0;
                    q16_d = (int16_t)iv;
                }
                int16_t q16_hi = (int16_t)__shfl_down_sync(0xFFFFFFFFu, (int)q16_d, 1);
                qy_pair = ((uint32_t)(uint16_t)q16_d) | (((uint32_t)(uint16_t)q16_hi) << 16);
            }
        }

        auto quant_u8_warp = [&](const float* plo, const float* pinv, int n_dirs, uint32_t& out_w_pack) -> bool {
            if constexpr (QMODE == 0) {
                (void)plo; (void)pinv; (void)n_dirs; (void)out_w_pack;
                return false;
            } else {
                bool oob = false;
                uint32_t b_d = 0u;
                if ((int)lane < n_dirs) {
                    float plo_d  = __ldg(&plo[lane]);
                    float pinv_d = __ldg(&pinv[lane]);
                    double diff  = s_y64[warp_id][lane] - (double)plo_d;
                    float f      = (float)diff * pinv_d;
                    if (!(f >= -0.5f && f <= 255.5f)) {
                        oob = true;
                    } else {
                        b_d = (uint32_t)max(0, min(255, __float2int_rn(f)));
                    }
                }
                if (__any_sync(0xFFFFFFFFu, oob)) return false;
                uint32_t b1 = __shfl_down_sync(0xFFFFFFFFu, b_d, 1);
                uint32_t b2 = __shfl_down_sync(0xFFFFFFFFu, b_d, 2);
                uint32_t b3 = __shfl_down_sync(0xFFFFFFFFu, b_d, 3);
                out_w_pack = b_d | (b1 << 8) | (b2 << 16) | (b3 << 24);
                return true;
            }
        };

        if (lane < (uint32_t)kP2TopK) {
            s_top_li[warp_id][lane] = 0xFFFFFFFFu;
            s_top_sc[warp_id][lane] = 1e30f;
        }

        auto insert_top_lane0 = [&](uint32_t cand_li, float cand_sc) {
            if (lane == 0u && cand_sc < s_top_worst[warp_id]) {
                int pos = kP2TopK - 1;
                while (pos > 0) {
                    float prev_sc = s_top_sc[warp_id][pos - 1];
                    if (!(cand_sc < prev_sc)) break;
                    s_top_sc[warp_id][pos] = prev_sc;
                    s_top_li[warp_id][pos] = s_top_li[warp_id][pos - 1];
                    pos--;
                }
                s_top_sc[warp_id][pos] = cand_sc;
                s_top_li[warp_id][pos] = cand_li;
                s_top_worst[warp_id] = s_top_sc[warp_id][kP2TopK - 1];
            }
        };

        uint32_t hot_win_slot = 0xFFFFFFFFu;
        uint32_t cold_win_li  = 0xFFFFFFFFu;

        if (dp.bvh_root != kBvhEmptyChild) {
            if (lane == 0u) s_stack[warp_id][0] = dp.bvh_root;
            __syncwarp();
            int sp = 1;

            while (sp > 0 && hot_win_slot == 0xFFFFFFFFu && cold_win_li == 0xFFFFFFFFu) {
                --sp;
                uint32_t h = s_stack[warp_id][sp];

                if ((h & 0x80000000u) != 0u) {
                    // --- BVH LEAF: 16x2 coalesced k-DOP filter + 32-lane Hot/Cold screen ---
                    uint32_t st, cnt;
                    uint32_t w_pack = 0u;
                    if constexpr (QMODE == 0) {
                        st  = h & 0x01FFFFFFu;
                        cnt = ((h >> 25) & 0x3Fu) + 1u;
                    } else {
                        if (dp.bvh_leaf_filter == 2) {
                            uint4 lm_raw = __ldg(reinterpret_cast<const uint4*>(dp.bvh_leaf_meta_u8 + (h & 0x7FFFFFFFu)));
                            st  = lm_raw.x;
                            cnt = lm_raw.y;
                            const float* plo = dp.bvh_leaf_plo_pinv + lm_raw.z;
                            if (!quant_u8_warp(plo, plo + lkp, lkp, w_pack)) {
                                continue;
                            }
                        } else {
                            st  = h & 0x01FFFFFFu;
                            cnt = ((h >> 25) & 0x3Fu) + 1u;
                        }
                    }

                    const uint32_t item = lane >> 1;
                    const uint32_t half = lane & 1u;

                    for (uint32_t base_i = 0u;
                         base_i < cnt && hot_win_slot == 0xFFFFFFFFu && cold_win_li == 0xFFFFFFFFu;
                         base_i += 16u) {
                        uint32_t smask = 0u;
                        {
                            // Scoped leaf k-DOP query words die immediately at __ballot_sync (0 live regs across while(smask)).
                            uint32_t uq0 = 0u, uq1 = 0u, uq2 = 0u, uq3 = 0u;
                            if constexpr (QMODE == 0) {
                                (void)w_pack; (void)uq0; (void)uq1; (void)uq2; (void)uq3;
                            } else {
                                if (dp.bvh_leaf_filter == 2) {
                                    if constexpr (KP_MODE == 1) {
                                        uq0 = __shfl_sync(0xFFFFFFFFu, w_pack, (int)((half * 2u + 0u) * 4u));
                                        uq1 = __shfl_sync(0xFFFFFFFFu, w_pack, (int)((half * 2u + 1u) * 4u));
                                    } else if constexpr (KP_MODE == 2) {
                                        uq0 = __shfl_sync(0xFFFFFFFFu, w_pack, (int)((half * 4u + 0u) * 4u));
                                        uq1 = __shfl_sync(0xFFFFFFFFu, w_pack, (int)((half * 4u + 1u) * 4u));
                                        uq2 = __shfl_sync(0xFFFFFFFFu, w_pack, (int)((half * 4u + 2u) * 4u));
                                        uq3 = __shfl_sync(0xFFFFFFFFu, w_pack, (int)((half * 4u + 3u) * 4u));
                                    } else {
                                        if (lkp == 8) {
                                            uq0 = __shfl_sync(0xFFFFFFFFu, w_pack, (int)(half * 4u));
                                        } else if (lkp == 16) {
                                            uq0 = __shfl_sync(0xFFFFFFFFu, w_pack, (int)((half * 2u + 0u) * 4u));
                                            uq1 = __shfl_sync(0xFFFFFFFFu, w_pack, (int)((half * 2u + 1u) * 4u));
                                        } else {
                                            uq0 = __shfl_sync(0xFFFFFFFFu, w_pack, (int)((half * 4u + 0u) * 4u));
                                            uq1 = __shfl_sync(0xFFFFFFFFu, w_pack, (int)((half * 4u + 1u) * 4u));
                                            uq2 = __shfl_sync(0xFFFFFFFFu, w_pack, (int)((half * 4u + 2u) * 4u));
                                            uq3 = __shfl_sync(0xFFFFFFFFu, w_pack, (int)((half * 4u + 3u) * 4u));
                                        }
                                    }
                                }
                            }

                            uint32_t iq0 = 0u, iq1 = 0u, iq2 = 0u, iq3 = 0u;
                            uint32_t iq4 = 0u, iq5 = 0u, iq6 = 0u, iq7 = 0u;
                            if constexpr (QMODE == 1) {
                                (void)iq0; (void)iq1; (void)iq2; (void)iq3;
                                (void)iq4; (void)iq5; (void)iq6; (void)iq7;
                            } else {
                                if (dp.bvh_leaf_filter == 1) {
                                    if constexpr (KP_MODE == 1) {
                                        iq0 = __shfl_sync(0xFFFFFFFFu, qy_pair, (int)((half * 4u + 0u) * 2u));
                                        iq1 = __shfl_sync(0xFFFFFFFFu, qy_pair, (int)((half * 4u + 1u) * 2u));
                                        iq2 = __shfl_sync(0xFFFFFFFFu, qy_pair, (int)((half * 4u + 2u) * 2u));
                                        iq3 = __shfl_sync(0xFFFFFFFFu, qy_pair, (int)((half * 4u + 3u) * 2u));
                                    } else if constexpr (KP_MODE == 2) {
                                        iq0 = __shfl_sync(0xFFFFFFFFu, qy_pair, (int)((half * 8u + 0u) * 2u));
                                        iq1 = __shfl_sync(0xFFFFFFFFu, qy_pair, (int)((half * 8u + 1u) * 2u));
                                        iq2 = __shfl_sync(0xFFFFFFFFu, qy_pair, (int)((half * 8u + 2u) * 2u));
                                        iq3 = __shfl_sync(0xFFFFFFFFu, qy_pair, (int)((half * 8u + 3u) * 2u));
                                        iq4 = __shfl_sync(0xFFFFFFFFu, qy_pair, (int)((half * 8u + 4u) * 2u));
                                        iq5 = __shfl_sync(0xFFFFFFFFu, qy_pair, (int)((half * 8u + 5u) * 2u));
                                        iq6 = __shfl_sync(0xFFFFFFFFu, qy_pair, (int)((half * 8u + 6u) * 2u));
                                        iq7 = __shfl_sync(0xFFFFFFFFu, qy_pair, (int)((half * 8u + 7u) * 2u));
                                    } else {
                                        if (lkp == 8) {
                                            iq0 = __shfl_sync(0xFFFFFFFFu, qy_pair, (int)((half * 2u + 0u) * 2u));
                                            iq1 = __shfl_sync(0xFFFFFFFFu, qy_pair, (int)((half * 2u + 1u) * 2u));
                                        } else if (lkp == 16) {
                                            iq0 = __shfl_sync(0xFFFFFFFFu, qy_pair, (int)((half * 4u + 0u) * 2u));
                                            iq1 = __shfl_sync(0xFFFFFFFFu, qy_pair, (int)((half * 4u + 1u) * 2u));
                                            iq2 = __shfl_sync(0xFFFFFFFFu, qy_pair, (int)((half * 4u + 2u) * 2u));
                                            iq3 = __shfl_sync(0xFFFFFFFFu, qy_pair, (int)((half * 4u + 3u) * 2u));
                                        } else {
                                            iq0 = __shfl_sync(0xFFFFFFFFu, qy_pair, (int)((half * 8u + 0u) * 2u));
                                            iq1 = __shfl_sync(0xFFFFFFFFu, qy_pair, (int)((half * 8u + 1u) * 2u));
                                            iq2 = __shfl_sync(0xFFFFFFFFu, qy_pair, (int)((half * 8u + 2u) * 2u));
                                            iq3 = __shfl_sync(0xFFFFFFFFu, qy_pair, (int)((half * 8u + 3u) * 2u));
                                            iq4 = __shfl_sync(0xFFFFFFFFu, qy_pair, (int)((half * 8u + 4u) * 2u));
                                            iq5 = __shfl_sync(0xFFFFFFFFu, qy_pair, (int)((half * 8u + 5u) * 2u));
                                            iq6 = __shfl_sync(0xFFFFFFFFu, qy_pair, (int)((half * 8u + 6u) * 2u));
                                            iq7 = __shfl_sync(0xFFFFFFFFu, qy_pair, (int)((half * 8u + 7u) * 2u));
                                        }
                                    }
                                }
                            }

                            uint32_t batch_cnt = min(16u, cnt - base_i);
                            uint32_t lfail = 0u;

                            if (item < batch_cnt) {
                                uint32_t li_t = st + base_i + item;
                                if constexpr (QMODE != 0) {
                                    if (dp.bvh_leaf_filter == 2) {
                                        const uint32_t* lb = reinterpret_cast<const uint32_t*>(
                                            dp.bvh_leaf_u8_bounds + (size_t)li_t * (size_t)(2 * lkp)
                                        );
                                        if constexpr (KP_MODE == 1) {
                                            uint2 lo2 = __ldg(reinterpret_cast<const uint2*>(lb + half * 2u));
                                            uint2 hi2 = __ldg(reinterpret_cast<const uint2*>(lb + 4u + half * 2u));
                                            lfail = __vsubus4(lo2.x, uq0) | __vsubus4(uq0, hi2.x)
                                                  | __vsubus4(lo2.y, uq1) | __vsubus4(uq1, hi2.y);
                                        } else if constexpr (KP_MODE == 2) {
                                            const uint32_t* bp = lb + half * 8u;
                                            uint4 lo4 = __ldg(reinterpret_cast<const uint4*>(bp));
                                            uint4 hi4 = __ldg(reinterpret_cast<const uint4*>(bp + 4u));
                                            lfail = __vsubus4(lo4.x, uq0) | __vsubus4(uq0, hi4.x)
                                                  | __vsubus4(lo4.y, uq1) | __vsubus4(uq1, hi4.y)
                                                  | __vsubus4(lo4.z, uq2) | __vsubus4(uq2, hi4.z)
                                                  | __vsubus4(lo4.w, uq3) | __vsubus4(uq3, hi4.w);
                                        } else {
                                            if (lkp == 8) {
                                                uint32_t lo = __ldg(&lb[half]);
                                                uint32_t hi = __ldg(&lb[2u + half]);
                                                lfail = __vsubus4(lo, uq0) | __vsubus4(uq0, hi);
                                            } else if (lkp == 16) {
                                                uint2 lo2 = __ldg(reinterpret_cast<const uint2*>(lb + half * 2u));
                                                uint2 hi2 = __ldg(reinterpret_cast<const uint2*>(lb + 4u + half * 2u));
                                                lfail = __vsubus4(lo2.x, uq0) | __vsubus4(uq0, hi2.x)
                                                      | __vsubus4(lo2.y, uq1) | __vsubus4(uq1, hi2.y);
                                            } else {
                                                const uint32_t* bp = lb + half * 8u;
                                                uint4 lo4 = __ldg(reinterpret_cast<const uint4*>(bp));
                                                uint4 hi4 = __ldg(reinterpret_cast<const uint4*>(bp + 4u));
                                                lfail = __vsubus4(lo4.x, uq0) | __vsubus4(uq0, hi4.x)
                                                      | __vsubus4(lo4.y, uq1) | __vsubus4(uq1, hi4.y)
                                                      | __vsubus4(lo4.z, uq2) | __vsubus4(uq2, hi4.z)
                                                      | __vsubus4(lo4.w, uq3) | __vsubus4(uq3, hi4.w);
                                            }
                                        }
                                    }
                                }
                                if constexpr (QMODE != 1) {
                                    if (dp.bvh_leaf_filter == 1) {
                                        const uint32_t* lb = reinterpret_cast<const uint32_t*>(
                                            dp.bvh_leaf_i16_bounds + (size_t)li_t * (size_t)(2 * lkp)
                                        );
                                        if constexpr (KP_MODE == 1) {
                                            uint4 lo4 = __ldg(reinterpret_cast<const uint4*>(lb + half * 4u));
                                            uint4 hi4 = __ldg(reinterpret_cast<const uint4*>(lb + 8u + half * 4u));
                                            lfail = (__vsubss2(iq0, lo4.x) | __vsubss2(hi4.x, iq0)
                                                   | __vsubss2(iq1, lo4.y) | __vsubss2(hi4.y, iq1)
                                                   | __vsubss2(iq2, lo4.z) | __vsubss2(hi4.z, iq2)
                                                   | __vsubss2(iq3, lo4.w) | __vsubss2(hi4.w, iq3)) & 0x80008000u;
                                        } else if constexpr (KP_MODE == 2) {
                                            const uint32_t* bp = lb + half * 16u;
                                            uint4 lo4a = __ldg(reinterpret_cast<const uint4*>(bp));
                                            uint4 hi4a = __ldg(reinterpret_cast<const uint4*>(bp + 8u));
                                            uint4 lo4b = __ldg(reinterpret_cast<const uint4*>(bp + 4u));
                                            uint4 hi4b = __ldg(reinterpret_cast<const uint4*>(bp + 12u));
                                            lfail = (__vsubss2(iq0, lo4a.x) | __vsubss2(hi4a.x, iq0)
                                                   | __vsubss2(iq1, lo4a.y) | __vsubss2(hi4a.y, iq1)
                                                   | __vsubss2(iq2, lo4a.z) | __vsubss2(hi4a.z, iq2)
                                                   | __vsubss2(iq3, lo4a.w) | __vsubss2(hi4a.w, iq3)
                                                   | __vsubss2(iq4, lo4b.x) | __vsubss2(hi4b.x, iq4)
                                                   | __vsubss2(iq5, lo4b.y) | __vsubss2(hi4b.y, iq5)
                                                   | __vsubss2(iq6, lo4b.z) | __vsubss2(hi4b.z, iq6)
                                                   | __vsubss2(iq7, lo4b.w) | __vsubss2(hi4b.w, iq7)) & 0x80008000u;
                                        } else {
                                            if (lkp == 8) {
                                                uint2 lo2 = __ldg(reinterpret_cast<const uint2*>(lb + half * 2u));
                                                uint2 hi2 = __ldg(reinterpret_cast<const uint2*>(lb + 4u + half * 2u));
                                                lfail = (__vsubss2(iq0, lo2.x) | __vsubss2(hi2.x, iq0)
                                                       | __vsubss2(iq1, lo2.y) | __vsubss2(hi2.y, iq1)) & 0x80008000u;
                                            } else if (lkp == 16) {
                                                uint4 lo4 = __ldg(reinterpret_cast<const uint4*>(lb + half * 4u));
                                                uint4 hi4 = __ldg(reinterpret_cast<const uint4*>(lb + 8u + half * 4u));
                                                lfail = (__vsubss2(iq0, lo4.x) | __vsubss2(hi4.x, iq0)
                                                       | __vsubss2(iq1, lo4.y) | __vsubss2(hi4.y, iq1)
                                                       | __vsubss2(iq2, lo4.z) | __vsubss2(hi4.z, iq2)
                                                       | __vsubss2(iq3, lo4.w) | __vsubss2(hi4.w, iq3)) & 0x80008000u;
                                            } else {
                                                const uint32_t* bp = lb + half * 16u;
                                                uint4 lo4a = __ldg(reinterpret_cast<const uint4*>(bp));
                                                uint4 hi4a = __ldg(reinterpret_cast<const uint4*>(bp + 8u));
                                                uint4 lo4b = __ldg(reinterpret_cast<const uint4*>(bp + 4u));
                                                uint4 hi4b = __ldg(reinterpret_cast<const uint4*>(bp + 12u));
                                                lfail = (__vsubss2(iq0, lo4a.x) | __vsubss2(hi4a.x, iq0)
                                                       | __vsubss2(iq1, lo4a.y) | __vsubss2(hi4a.y, iq1)
                                                       | __vsubss2(iq2, lo4a.z) | __vsubss2(hi4a.z, iq2)
                                                       | __vsubss2(iq3, lo4a.w) | __vsubss2(hi4a.w, iq3)
                                                       | __vsubss2(iq4, lo4b.x) | __vsubss2(hi4b.x, iq4)
                                                       | __vsubss2(iq5, lo4b.y) | __vsubss2(hi4b.y, iq5)
                                                       | __vsubss2(iq6, lo4b.z) | __vsubss2(hi4b.z, iq6)
                                                       | __vsubss2(iq7, lo4b.w) | __vsubss2(hi4b.w, iq7)) & 0x80008000u;
                                            }
                                        }
                                    }
                                }
                            }

                            lfail |= __shfl_xor_sync(0xFFFFFFFFu, lfail, 1);
                            smask = __ballot_sync(0xFFFFFFFFu, (half == 0u) && (item < batch_cnt) && (lfail == 0u));
                        }

                        // 32-lane cooperative Hot/Cold facet screening for each surviving leaf item.
                        while (smask != 0u) {
                            int bit = __ffs(smask) - 1;
                            smask &= smask - 1u;
                            uint32_t li = st + base_i + (uint32_t)(bit >> 1);
                            uint2 li_m = __ldg(&dp.li_meta[li]);
                            uint32_t hn = li_m.x;

                            if ((hn & 0x80000000u) != 0u) {
                                uint32_t hslot = hn & 0x7FFFFFFFu;
                                if (hslot < dp.k_l3) {
                                    uint32_t fac_off  = __ldg(&dp.hot_l3_hdr[(size_t)hslot * 2u]);
                                    uint32_t nf_flags = __ldg(&dp.hot_l3_hdr[(size_t)hslot * 2u + 1u]);
                                    bool bad_law = (nf_flags & kBadLawBit) != 0u;
                                    uint32_t nf  = nf_flags & 0x7FFFFFFFu;
                                    if (nf == 0u) {
                                        insert_top_lane0(li, -1e-6f);
                                    } else {
                                        float err = ((float)P + 4.0f) * 1.2e-7f * (1.0f + s_q_l1[warp_id]);
                                        float lim_out = fmaxf(err, 4.0e-6f) + dp.tol_f32;
                                        float lim_in  = (dp.force_qr != 0) ? fmaxf(2.0f * err, 2.5e-5f) : fmaxf(err, 4.0e-6f);
                                        const int fstride = P + 1;
                                        bool fail_any = false;
                                        bool not_strict = false;
                                        for (uint32_t base_f = 0u; base_f < nf; base_f += 32u) {
                                            uint32_t fi = base_f + lane;
                                            bool fail_l = false;
                                            if (fi < nf) {
                                                const float* row = dp.hot_l3_facets_f32 + (size_t)(fac_off + fi) * (size_t)fstride;
                                                float acc = __ldg(&row[0]);
                                                if constexpr (kMaxP <= 8) {
                                                    #pragma unroll
                                                    for (int j = 0; j < kMaxP; ++j) {
                                                        if (j < P) acc = fmaf(__ldg(&row[1 + j]), s_qh[warp_id][j], acc);
                                                    }
                                                } else {
                                                    #pragma unroll 4
                                                    for (int j = 0; j < P; ++j) {
                                                        acc = fmaf(__ldg(&row[1 + j]), s_qh[warp_id][j], acc);
                                                    }
                                                }
                                                if (!(acc <= lim_out)) fail_l = true;
                                                if (!(acc <= -lim_in)) not_strict = true;
                                            }
                                            if (__any_sync(0xFFFFFFFFu, fail_l)) {
                                                fail_any = true;
                                                break;
                                            }
                                        }
                                        if (!fail_any) {
                                            if (!bad_law && !__any_sync(0xFFFFFFFFu, not_strict)) {
                                                hot_win_slot = hslot;
                                                break;
                                            }
                                            insert_top_lane0(li, -1e-6f);
                                        }
                                    }
                                } else {
                                    uint32_t w = hslot - dp.k_l3;
                                    const float inv32767 = 1.0f / 32767.0f;
                                    bool handled_compact6 = false;
                                    if constexpr (kMaxP <= 6) {
                                        if (dp.hot_warm_compact6 != 0) {
                                            handled_compact6 = true;
                                            const GpuWarmHdr6* hdr_p = dp.hot_warm_hdr6 + w;
                                            uint32_t fac_off  = __ldg(&hdr_p->fac_off);
                                            uint32_t nf_flags = __ldg(&hdr_p->nf_flags);
                                            bool bad_law = (nf_flags & kBadLawBit) != 0u;
                                            uint32_t nf  = nf_flags & 0x7FFFFFFFu;
                                            if (nf == 0u) {
                                                insert_top_lane0(li, -1e-6f);
                                            } else {
                                                float wd_u = ((int)lane < P) ? (s_qh[warp_id][lane] - __ldg(&hdr_p->wc[lane])) : 0.0f;
                                                float dq_l1 = fabsf(wd_u);
                                                #pragma unroll
                                                for (int off = 16; off >= 1; off >>= 1) {
                                                    dq_l1 += __shfl_xor_sync(0xFFFFFFFFu, dq_l1, off);
                                                }
                                                float wdqs_u = wd_u * inv32767;
                                                __syncwarp();
                                                if (lane == 0u) s_cached_cid[warp_id] = 0xFFFFFFFFu;
                                                if ((int)lane < kMaxP) s_dqs[warp_id][lane] = wdqs_u;
                                                __syncwarp();
                                                float err_b = (0.60f / 32767.0f) * dq_l1
                                                            + ((float)P + 4.0f) * 1.2e-7f * (1.0f + dq_l1 + s_q_l1[warp_id]);
                                                float lim_out = fmaxf(err_b, 3.0e-6f) + dp.tol_f32;
                                                float lim_in  = (dp.force_qr != 0)
                                                    ? fmaxf((1.20f / 32767.0f) * dq_l1 + 2.5e-5f, 2.0f * err_b)
                                                    : fmaxf(err_b, 3.0e-6f);
                                                const GpuWarmFacet16* facs = dp.hot_warm_facets16 + fac_off;
                                                bool fail_any = false;
                                                bool not_strict = false;
                                                for (uint32_t base_f = 0u; base_f < nf; base_f += 32u) {
                                                    uint32_t fi = base_f + lane;
                                                    bool fail_l = false;
                                                    if (fi < nf) {
                                                        uint4 raw = __ldg(reinterpret_cast<const uint4*>(facs + fi));
                                                        GpuWarmFacet16 fac;
                                                        memcpy(&fac, &raw, 16);
                                                        float acc = fac.neg_b;
                                                        #pragma unroll
                                                        for (int j = 0; j < 6; ++j) {
                                                            acc = fmaf((float)fac.a[j], s_dqs[warp_id][j], acc);
                                                        }
                                                        if (!(acc <= lim_out)) fail_l = true;
                                                        if (!(acc <= -lim_in)) not_strict = true;
                                                    }
                                                    if (__any_sync(0xFFFFFFFFu, fail_l)) {
                                                        fail_any = true;
                                                        break;
                                                    }
                                                }
                                                if (!fail_any) {
                                                    if (!bad_law && !__any_sync(0xFFFFFFFFu, not_strict)) {
                                                        hot_win_slot = hslot;
                                                        break;
                                                    }
                                                    insert_top_lane0(li, -1e-6f);
                                                }
                                            }
                                        }
                                    }
                                    if (!handled_compact6) {
                                        uint32_t fac_off  = __ldg(&dp.hot_warm_hdr_gen[(size_t)w * 2u]);
                                        uint32_t nf_flags = __ldg(&dp.hot_warm_hdr_gen[(size_t)w * 2u + 1u]);
                                        bool bad_law = (nf_flags & kBadLawBit) != 0u;
                                        uint32_t nf  = nf_flags & 0x7FFFFFFFu;
                                        if (nf == 0u) {
                                            insert_top_lane0(li, -1e-6f);
                                        } else {
                                            const float* wc = dp.hot_warm_wc_gen + (size_t)w * (size_t)P;
                                            float wd_u = ((int)lane < P) ? (s_qh[warp_id][lane] - __ldg(&wc[lane])) : 0.0f;
                                            float dq_l1 = fabsf(wd_u);
                                            #pragma unroll
                                            for (int off = 16; off >= 1; off >>= 1) {
                                                dq_l1 += __shfl_xor_sync(0xFFFFFFFFu, dq_l1, off);
                                            }
                                            float wdqs_u = wd_u * inv32767;
                                            __syncwarp();
                                            if (lane == 0u) s_cached_cid[warp_id] = 0xFFFFFFFFu;
                                            if ((int)lane < kMaxP) s_dqs[warp_id][lane] = wdqs_u;
                                            __syncwarp();
                                            float err_b = (0.60f / 32767.0f) * dq_l1
                                                        + ((float)P + 4.0f) * 1.2e-7f * (1.0f + dq_l1 + s_q_l1[warp_id]);
                                            float lim_out = fmaxf(err_b, 3.0e-6f) + dp.tol_f32;
                                            float lim_in  = (dp.force_qr != 0)
                                                ? fmaxf((1.20f / 32767.0f) * dq_l1 + 2.5e-5f, 2.0f * err_b)
                                                : fmaxf(err_b, 3.0e-6f);
                                            bool fail_any = false;
                                            bool not_strict = false;
                                            for (uint32_t base_f = 0u; base_f < nf; base_f += 32u) {
                                                uint32_t fi = base_f + lane;
                                                bool fail_l = false;
                                                if (fi < nf) {
                                                    uint32_t gfi = fac_off + fi;
                                                    float acc = __ldg(&dp.hot_warm_neg_b_gen[gfi]);
                                                    const int16_t* ar = dp.hot_warm_a_i16_gen + (size_t)gfi * (size_t)P;
                                                    if constexpr (kMaxP <= 8) {
                                                        #pragma unroll
                                                        for (int j = 0; j < kMaxP; ++j) {
                                                            if (j < P) acc = fmaf((float)__ldg(&ar[j]), s_dqs[warp_id][j], acc);
                                                        }
                                                    } else {
                                                        #pragma unroll 4
                                                        for (int j = 0; j < P; ++j) {
                                                            acc = fmaf((float)__ldg(&ar[j]), s_dqs[warp_id][j], acc);
                                                        }
                                                    }
                                                    if (!(acc <= lim_out)) fail_l = true;
                                                    if (!(acc <= -lim_in)) not_strict = true;
                                                }
                                                if (__any_sync(0xFFFFFFFFu, fail_l)) {
                                                    fail_any = true;
                                                    break;
                                                }
                                            }
                                            if (!fail_any) {
                                                if (!bad_law && !__any_sync(0xFFFFFFFFu, not_strict)) {
                                                    hot_win_slot = hslot;
                                                    break;
                                                }
                                                insert_top_lane0(li, -1e-6f);
                                            }
                                        }
                                    }
                                }
                            } else {
                                // Cold region (`nf = hn`, `foff = li_m.y`)
                                uint32_t nf = hn;
                                if (dp.cold_enabled == 0 || nf == 0u) {
                                    insert_top_lane0(li, 0.0f);
                                } else {
                                    uint32_t cid = li >> dp.cold_chunk_shift;
                                    if (cid != s_cached_cid[warp_id]) {
                                        const float* cc = dp.cold_chunk_centers + (size_t)cid * (size_t)P;
                                        float d_u = ((int)lane < P) ? (s_qh[warp_id][lane] - __ldg(&cc[lane])) : 0.0f;
                                        float dq_l1 = fabsf(d_u);
                                        #pragma unroll
                                        for (int off = 16; off >= 1; off >>= 1) {
                                            dq_l1 += __shfl_xor_sync(0xFFFFFFFFu, dq_l1, off);
                                        }
                                        float dqs_u = d_u * (1.0f / 127.0f);
                                        float ea = (0.52f / 127.0f) * dq_l1
                                                 + ((float)P + 4.0f) * 1.2e-7f * (1.0f + dq_l1 + s_q_l1[warp_id])
                                                 + dp.tol_f32 + 2.0e-6f;
                                        __syncwarp();
                                        if (lane == 0u) {
                                            s_cached_cid[warp_id] = cid;
                                            s_err_a[warp_id] = ea;
                                        }
                                        if ((int)lane < kMaxP) s_dqs[warp_id][lane] = dqs_u;
                                        __syncwarp();
                                    }
                                    uint32_t foff = li_m.y;
                                    float err_a_cur = s_err_a[warp_id];
                                    bool fail_any = false;
                                    bool not_strict_cold = false;
                                    float my_mv = -1e9f;
                                    for (uint32_t base_f = 0u; base_f < nf; base_f += 32u) {
                                        uint32_t fi = base_f + lane;
                                        bool fail_l = false;
                                        if (fi < nf) {
                                            float nb, acc;
                                            bool did_c6 = false;
                                            if constexpr (kMaxP <= 6) {
                                                if (dp.cold_compact6 != 0) {
                                                    did_c6 = true;
                                                    uint2 raw = __ldg(reinterpret_cast<const uint2*>(dp.cold_facets8 + foff + fi));
                                                    GpuColdFacet8 fac;
                                                    memcpy(&fac, &raw, 8);
                                                    nb = __half2float(__ushort_as_half(fac.neg_b_f16));
                                                    acc = nb;
                                                    #pragma unroll
                                                    for (int j = 0; j < 6; ++j) {
                                                        acc = fmaf((float)fac.a[j], s_dqs[warp_id][j], acc);
                                                    }
                                                }
                                            }
                                            if (!did_c6) {
                                                uint32_t gfi = foff + fi;
                                                nb = __half2float(__ushort_as_half(__ldg(&dp.cold_neg_b_f16_gen[gfi])));
                                                acc = nb;
                                                const int8_t* ar = dp.cold_a_i8_gen + (size_t)gfi * (size_t)P;
                                                if constexpr (kMaxP <= 8) {
                                                    #pragma unroll
                                                    for (int j = 0; j < kMaxP; ++j) {
                                                        if (j < P) acc = fmaf((float)__ldg(&ar[j]), s_dqs[warp_id][j], acc);
                                                    }
                                                } else {
                                                    #pragma unroll 4
                                                    for (int j = 0; j < P; ++j) {
                                                        acc = fmaf((float)__ldg(&ar[j]), s_dqs[warp_id][j], acc);
                                                    }
                                                }
                                            }
                                            float lim = fabsf(nb) * 6.5e-4f + err_a_cur;
                                            if (!(acc <= lim)) fail_l = true;
                                            if (!(acc <= -2.0f * lim)) not_strict_cold = true;
                                            if (acc > my_mv) my_mv = acc;
                                        }
                                        if (__any_sync(0xFFFFFFFFu, fail_l)) {
                                            fail_any = true;
                                            break;
                                        }
                                    }
                                    if (!fail_any) {
                                        bool cold_strict = (nf > 0u) && (nf < 120u) && ((nf & 7u) != 0u)
                                            && (dp.has_qp_core != 0) && (dp.force_qr == 0)
                                            && !__any_sync(0xFFFFFFFFu, not_strict_cold);
                                        if (cold_strict) {
                                            cold_win_li = li;
                                            break;
                                        }
                                        float score = my_mv;
                                        #pragma unroll
                                        for (int off = 16; off >= 1; off >>= 1) {
                                            score = fmaxf(score, __shfl_xor_sync(0xFFFFFFFFu, score, off));
                                        }
                                        insert_top_lane0(li, score);
                                    }
                                }
                            }
                        }
                    }
                } else {
                    // --- BVH INTERNAL NODE: 8x4 coalesced child check + 2-step XOR reduce ---
                    const uint8_t* base = dp.bvh_node_buf + (size_t)h * dp.bvh_node_stride;
                    const uint32_t* ch_ptr = reinterpret_cast<const uint32_t*>(base);
                    const uint32_t* bbase  = reinterpret_cast<const uint32_t*>(base + dp.bvh_bounds_off);
                    const uint32_t child_ch = (lane < 8u) ? __ldg(&ch_ptr[lane]) : kBvhEmptyChild;
                    const uint32_t c = lane >> 2;
                    const uint32_t t = lane & 3u;

                    uint32_t fail = 0u;
                    int32_t pen_c = 0;

                    if (use_u8_nodes) {
                        const float* plo  = reinterpret_cast<const float*>(base + dp.bvh_plo_off);
                        const float* pinv = reinterpret_cast<const float*>(base + dp.bvh_pinv_off);
                        uint32_t w_pack = 0u;
                        if (!quant_u8_warp(plo, pinv, kp, w_pack)) {
                            continue;
                        }
                        uint32_t dm4 = 0xFFFFFFFFu;
                        if constexpr (KP_MODE == 1) {
                            uint32_t qv = __shfl_sync(0xFFFFFFFFu, w_pack, (int)(t * 4u));
                            const uint32_t* bp = bbase + (size_t)c * 8u;
                            uint32_t lo = __ldg(&bp[t]);
                            uint32_t hi = __ldg(&bp[4u + t]);
                            fail = __vsubus4(lo, qv) | __vsubus4(qv, hi);
                            dm4  = __vminu4(__vsubus4(qv, lo), __vsubus4(hi, qv));
                        } else if constexpr (KP_MODE == 2) {
                            #pragma unroll
                            for (int g = 0; g < 2; ++g) {
                                uint32_t qv = __shfl_sync(0xFFFFFFFFu, w_pack, (int)((g * 4 + (int)t) * 4));
                                const uint32_t* bp = bbase + ((size_t)g * 8u + (size_t)c) * 8u;
                                uint32_t lo = __ldg(&bp[t]);
                                uint32_t hi = __ldg(&bp[4u + t]);
                                fail |= __vsubus4(lo, qv) | __vsubus4(qv, hi);
                                dm4   = __vminu4(dm4, __vminu4(__vsubus4(qv, lo), __vsubus4(hi, qv)));
                            }
                        } else {
                            if (kp == 8) {
                                uint32_t qv = __shfl_sync(0xFFFFFFFFu, w_pack, (int)((t & 1u) * 4u));
                                if (t < 2u) {
                                    const uint32_t* bp = bbase + (size_t)c * 4u;
                                    uint32_t lo = __ldg(&bp[t]);
                                    uint32_t hi = __ldg(&bp[2u + t]);
                                    fail = __vsubus4(lo, qv) | __vsubus4(qv, hi);
                                    dm4  = __vminu4(__vsubus4(qv, lo), __vsubus4(hi, qv));
                                }
                            } else {
                                const int nch = kp >> 4;
                                for (int g = 0; g < nch; ++g) {
                                    uint32_t qv = __shfl_sync(0xFFFFFFFFu, w_pack, (int)((g * 4 + (int)t) * 4));
                                    const uint32_t* bp = bbase + ((size_t)g * 8u + (size_t)c) * 8u;
                                    uint32_t lo = __ldg(&bp[t]);
                                    uint32_t hi = __ldg(&bp[4u + t]);
                                    fail |= __vsubus4(lo, qv) | __vsubus4(qv, hi);
                                    dm4   = __vminu4(dm4, __vminu4(__vsubus4(qv, lo), __vsubus4(hi, qv)));
                                }
                            }
                        }
                        fail |= __shfl_xor_sync(0xFFFFFFFFu, fail, 1);
                        fail |= __shfl_xor_sync(0xFFFFFFFFu, fail, 2);
                        dm4   = __vminu4(dm4, __shfl_xor_sync(0xFFFFFFFFu, dm4, 1));
                        dm4   = __vminu4(dm4, __shfl_xor_sync(0xFFFFFFFFu, dm4, 2));
                        uint32_t m0 = min(dm4 & 0xFFu, (dm4 >> 8) & 0xFFu);
                        uint32_t m1 = min((dm4 >> 16) & 0xFFu, (dm4 >> 24) & 0xFFu);
                        pen_c = (int32_t)min(m0, m1);
                    } else {
                        uint32_t dmin_pair = 0x7FFF7FFFu;
                        if constexpr (KP_MODE == 1) {
                            uint32_t qv0 = __shfl_sync(0xFFFFFFFFu, qy_pair, (int)(t * 4u));
                            uint32_t qv1 = __shfl_sync(0xFFFFFFFFu, qy_pair, (int)(t * 4u + 2u));
                            const uint32_t* bp = bbase + (size_t)c * 16u;
                            uint2 lo2 = __ldg(reinterpret_cast<const uint2*>(bp + t * 2u));
                            uint2 hi2 = __ldg(reinterpret_cast<const uint2*>(bp + 8u + t * 2u));
                            uint32_t dm0 = __vmins2(__vsubss2(qv0, lo2.x), __vsubss2(hi2.x, qv0));
                            uint32_t dm1 = __vmins2(__vsubss2(qv1, lo2.y), __vsubss2(hi2.y, qv1));
                            fail = (dm0 | dm1) & 0x80008000u;
                            dmin_pair = __vmins2(dm0, dm1);
                        } else if constexpr (KP_MODE == 2) {
                            #pragma unroll
                            for (int g = 0; g < 2; ++g) {
                                uint32_t qv0 = __shfl_sync(0xFFFFFFFFu, qy_pair, g * 16 + (int)(t * 4u));
                                uint32_t qv1 = __shfl_sync(0xFFFFFFFFu, qy_pair, g * 16 + (int)(t * 4u + 2u));
                                const uint32_t* bp = bbase + ((size_t)g * 8u + (size_t)c) * 16u;
                                uint2 lo2 = __ldg(reinterpret_cast<const uint2*>(bp + t * 2u));
                                uint2 hi2 = __ldg(reinterpret_cast<const uint2*>(bp + 8u + t * 2u));
                                uint32_t dm0 = __vmins2(__vsubss2(qv0, lo2.x), __vsubss2(hi2.x, qv0));
                                uint32_t dm1 = __vmins2(__vsubss2(qv1, lo2.y), __vsubss2(hi2.y, qv1));
                                fail |= (dm0 | dm1) & 0x80008000u;
                                dmin_pair = __vmins2(dmin_pair, __vmins2(dm0, dm1));
                            }
                        } else {
                            if (kp == 8) {
                                uint32_t qv = __shfl_sync(0xFFFFFFFFu, qy_pair, (int)(t * 2u));
                                const uint32_t* bp = bbase + (size_t)c * 8u;
                                uint32_t lo = __ldg(&bp[t]);
                                uint32_t hi = __ldg(&bp[4u + t]);
                                uint32_t dm = __vmins2(__vsubss2(qv, lo), __vsubss2(hi, qv));
                                fail = dm & 0x80008000u;
                                dmin_pair = dm;
                            } else {
                                const int nch = kp >> 4;
                                for (int g = 0; g < nch; ++g) {
                                    uint32_t qv0 = __shfl_sync(0xFFFFFFFFu, qy_pair, g * 16 + (int)(t * 4u));
                                    uint32_t qv1 = __shfl_sync(0xFFFFFFFFu, qy_pair, g * 16 + (int)(t * 4u + 2u));
                                    const uint32_t* bp = bbase + ((size_t)g * 8u + (size_t)c) * 16u;
                                    uint2 lo2 = __ldg(reinterpret_cast<const uint2*>(bp + t * 2u));
                                    uint2 hi2 = __ldg(reinterpret_cast<const uint2*>(bp + 8u + t * 2u));
                                    uint32_t dm0 = __vmins2(__vsubss2(qv0, lo2.x), __vsubss2(hi2.x, qv0));
                                    uint32_t dm1 = __vmins2(__vsubss2(qv1, lo2.y), __vsubss2(hi2.y, qv1));
                                    fail |= (dm0 | dm1) & 0x80008000u;
                                    dmin_pair = __vmins2(dmin_pair, __vmins2(dm0, dm1));
                                }
                            }
                        }
                        fail |= __shfl_xor_sync(0xFFFFFFFFu, fail, 1);
                        fail |= __shfl_xor_sync(0xFFFFFFFFu, fail, 2);
                        dmin_pair = __vmins2(dmin_pair, __shfl_xor_sync(0xFFFFFFFFu, dmin_pair, 1));
                        dmin_pair = __vmins2(dmin_pair, __shfl_xor_sync(0xFFFFFFFFu, dmin_pair, 2));
                        int16_t a0 = (int16_t)(dmin_pair & 0xFFFFu);
                        int16_t a1 = (int16_t)(dmin_pair >> 16);
                        pen_c = (a0 < a1) ? (int32_t)a0 : (int32_t)a1;
                    }

                    uint32_t child_fail = __shfl_sync(0xFFFFFFFFu, fail, (int)((lane & 7u) * 4u));
                    int32_t  child_pen  = __shfl_sync(0xFFFFFFFFu, pen_c, (int)((lane & 7u) * 4u));
                    bool c_hit = (lane < 8u) && (child_ch != kBvhEmptyChild) && (child_fail == 0u);
                    uint32_t hmask = __ballot_sync(0xFFFFFFFFu, c_hit);
                    int nhit = __popc(hmask);
                    if (nhit == 1) {
                        int c0 = __ffs(hmask) - 1;
                        uint32_t push_ch = __shfl_sync(0xFFFFFFFFu, child_ch, c0);
                        __syncwarp();
                        if (lane == 0u && sp < kP2BvhStackCap) s_stack[warp_id][sp] = push_ch;
                        if (sp < kP2BvhStackCap) sp += 1;
                        __syncwarp();
                    } else if (nhit > 1) {
                        int rank = 0;
                        uint32_t tmp = hmask;
                        while (tmp != 0u) {
                            int j = __ffs(tmp) - 1;
                            tmp &= tmp - 1u;
                            int32_t pj = __shfl_sync(0xFFFFFFFFu, child_pen, j);
                            if (pj < child_pen || (pj == child_pen && j < (int)lane)) rank++;
                        }
                        __syncwarp();
                        if (c_hit && sp + rank < kP2BvhStackCap) {
                            s_stack[warp_id][sp + rank] = child_ch;
                        }
                        sp = min(sp + nhit, kP2BvhStackCap);
                        __syncwarp();
                    }
                }
            }
        }

        __syncwarp();
        uint32_t* dst = out_topK + (size_t)mi * kP2TopK;
        if (hot_win_slot != 0xFFFFFFFFu) {
            if (lane == 0u) dst[0] = kHotSolvedBit | hot_win_slot;
        } else if (cold_win_li != 0xFFFFFFFFu) {
            if (lane == 0u) {
                dst[0] = cold_win_li;
            } else if (lane < (uint32_t)kP2TopK) {
                dst[lane] = s_top_li[warp_id][lane - 1u];
            }
        } else {
            if (lane < (uint32_t)kP2TopK) {
                dst[lane] = s_top_li[warp_id][lane];
            }
        }
        __syncwarp();
    }
}

// Warp-Cooperative Pass-2 Exact FP64 Certifier:
//   - 1 warp (32 lanes) = 1 query, 4 warps/block (`__launch_bounds__(128, 4)`), 6.5 KiB SMEM
//   - Dynamic work-stealing via `work_cursor` saturates all SMs even on small `p2_miss` batches
//   - 32-way parallel hoisted `s_ru[warp][0..M]` + `s_ru_abs` + `d_pass_viol_bitmask` kills ~70%
//     of candidates in 1 cycle and eliminates repeated `Ru_T * th` FMAs across all `kP2TopK` tests
//   - 2-wave parallel exact certification (top-8 surviving first, then remaining 8..23), choosing
//     the exact lowest surviving index deterministically with zero Jacobian write race.
template <int kMaxN, bool ALLOW_QR, bool WITH_JAC>
__global__ void __launch_bounds__(128, 4) k_s5_p2_cert_dev(
    const DevParetoIdx* __restrict__ d_dp, DevIoPtrs io,
    const uint32_t* __restrict__ miss_q,
    const uint32_t* __restrict__ miss_cnt_ptr,
    uint32_t* __restrict__ work_cursor,
    const uint32_t* __restrict__ topK_arr,
    uint32_t* __restrict__ retry_mi,
    uint32_t* __restrict__ retry_cnt
) {
    const uint32_t n_miss = *miss_cnt_ptr;
    if (n_miss == 0u) return;
    const DevParetoIdx& dp = *d_dp;

    const int P = dp.p;
    const int N = dp.n;
    const int M = dp.m;
    const int mp = dp.m_pad;
    const int warp_id = (int)(threadIdx.x >> 5);
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t lane_lt_mask = (1u << lane) - 1u;
    const bool has_sru  = (dp.has_qp_core != 0) && (M > 0) && (M <= 128);
    const bool use_viol = has_sru && (dp.well_conditioned_ru != 0) && (dp.as_mode <= 1);

    __shared__ double   s_ru[4][128];
    __shared__ float    s_ru_abs[4][128];
    __shared__ uint32_t s_cands[4][kP2TopK];

    while (true) {
        uint32_t mi = 0u;
        if (lane == 0u) mi = atomicAdd(work_cursor, 1u);
        mi = __shfl_sync(0xFFFFFFFFu, mi, 0);
        if (mi >= n_miss) break;
        // Sync warp before reusing per-warp shared memory across work-stealing iterations.
        __syncwarp();

        uint32_t q = 0u, c0 = 0xFFFFFFFFu;
        const uint32_t* cands = topK_arr + (size_t)mi * kP2TopK;
        if (lane == 0u) {
            q  = miss_q[mi];
            c0 = cands[0];
        }
        q  = __shfl_sync(0xFFFFFFFFu, q, 0);
        c0 = __shfl_sync(0xFFFFFFFFu, c0, 0);

        if (c0 != 0xFFFFFFFFu && (c0 & kHotSolvedBit) != 0u) {
            if (lane == 0u) {
                uint32_t hslot = c0 & 0x7FFFFFFFu;
                d_hot_eval_law_noinline<WITH_JAC>(d_dp, hslot, io, q);
                if (io.orig_reg) io.orig_reg[q] = __ldg(&dp.hot_orig_reg[hslot]);
            }
            continue;
        }
        if (c0 == 0xFFFFFFFFu) {
            if (lane == 0u) {
                uint32_t pos = atomicAdd(retry_cnt, 1u);
                retry_mi[pos] = mi;
            }
            continue;
        }

        double th[kDynMaxP];
        float  th_abs_f[kDynMaxP];
        d_load_th_vec(io, q, P, th);

        uint64_t vl0 = ~0ULL, vl1 = ~0ULL, vs0 = 0ULL, vs1 = 0ULL;
        const double* ru_ptr = nullptr;
        const float*  ru_abs_ptr = nullptr;
        if (has_sru) {
            for (int d = 0; d < P; ++d) th_abs_f[d] = __double2float_ru(fabs(th[d]));
            uint32_t vl_w[4] = {0u, 0u, 0u, 0u};
            uint32_t vs_w[4] = {0u, 0u, 0u, 0u};
            #pragma unroll
            for (int chunk = 0; chunk < 4; ++chunk) {
                int j = chunk * 32 + (int)lane;
                bool is_vl = false, is_vs = false;
                if (j < M) {
                    double r0 = __ldg(&dp.ru0_f64[j]);
                    double r = r0;
                    float ra = __double2float_ru(fabs(r0));
                    for (int d = 0; d < P; ++d) {
                        double rt = __ldg(&dp.Ru_T_f64[(size_t)d * mp + j]);
                        r = fma(rt, th[d], r);
                        ra = __fmaf_ru(__double2float_ru(fabs(rt)), th_abs_f[d], ra);
                    }
                    s_ru[warp_id][j] = r;
                    s_ru_abs[warp_id][j] = ra;
                    if (use_viol && !(dp.n_eq > 0 && dp.is_eq != nullptr && __ldg(&dp.is_eq[j]) != 0)) {
                        if (!isfinite(r)) {
                            is_vl = true; is_vs = true;
                        } else {
                            double tol = 1e-5 * (1.0 + fabs(r));
                            is_vl = (r <= tol);
                            is_vs = (r < -tol);
                        }
                    }
                }
                if (use_viol) {
                    vl_w[chunk] = __ballot_sync(0xFFFFFFFFu, is_vl);
                    vs_w[chunk] = __ballot_sync(0xFFFFFFFFu, is_vs);
                }
                if ((chunk + 1) * 32 >= M) break;
            }
            if (use_viol) {
                vl0 = (uint64_t)vl_w[0] | ((uint64_t)vl_w[1] << 32);
                vl1 = (uint64_t)vl_w[2] | ((uint64_t)vl_w[3] << 32);
                vs0 = (uint64_t)vs_w[0] | ((uint64_t)vs_w[1] << 32);
                vs1 = (uint64_t)vs_w[2] | ((uint64_t)vs_w[3] << 32);
            }
            ru_ptr     = s_ru[warp_id];
            ru_abs_ptr = s_ru_abs[warp_id];
            __syncwarp();
        }

        // 24-way parallel `d_pass_viol_bitmask` screening & order-preserving compaction.
        uint32_t cand_li = (lane < (uint32_t)kP2TopK) ? cands[lane] : 0xFFFFFFFFu;
        bool valid = (cand_li != 0xFFFFFFFFu)
            && (!use_viol || d_pass_viol_bitmask(dp, cand_li, vl0, vl1, vs0, vs1));
        uint32_t pass_mask = __ballot_sync(0xFFFFFFFFu, valid);
        int n_pass = __popc(pass_mask);
        if (n_pass == 0) {
            if (lane == 0u) {
                uint32_t pos = atomicAdd(retry_cnt, 1u);
                retry_mi[pos] = mi;
            }
            continue;
        }
        if (valid) {
            int dst_idx = __popc(pass_mask & lane_lt_mask);
            s_cands[warp_id][dst_idx] = cand_li;
        }
        __syncwarp();

        // Exact FP64 certification over surviving candidates `s_cands[0..n_pass-1]`:
        // - Inference (`!WITH_JAC || !d_has_jac(io)`): 2-wave parallel warp certification (top-8
        //   first, then 8..n_pass-1), committing the unique lowest-index winner (100% race-free).
        // - Analytical Jacobian (`WITH_JAC && d_has_jac(io)`): lane-0 sequential over pre-filtered
        //   `s_cands` reusing SMEM `s_ru` (zero Jacobian write race, identical ill-cond fallback).
        double x_tmp[kMaxN];
        bool solved = false;
        if constexpr (WITH_JAC) {
            if (d_has_jac(io)) {
                if (lane == 0u) {
                    for (int idx_c = 0; idx_c < n_pass; ++idx_c) {
                        uint32_t my_li = s_cands[warp_id][idx_c];
                        for (int j = 0; j < N; ++j) x_tmp[j] = 0.0;
                        double kkt = d_exact_f64_certify<kMaxN, ALLOW_QR, false, true>(
                            d_dp, my_li, th, x_tmp, io, q, ru_ptr, ru_abs_ptr
                        );
                        if (isfinite(kkt) && kkt <= 1e-9) {
                            d_store_z_vec(io, q, N, x_tmp);
                            if (io.orig_reg) io.orig_reg[q] = __ldg(&dp.bvh_leaf_orig_reg[my_li]);
                            solved = true;
                            break;
                        }
                    }
                    if (!solved) {
                        uint32_t pos = atomicAdd(retry_cnt, 1u);
                        retry_mi[pos] = mi;
                    }
                }
                continue;
            }
        }
        for (int base = 0; base < n_pass; base = (base == 0) ? 8 : n_pass) {
            int wave_end = (base == 0) ? min(n_pass, 8) : n_pass;
            int idx_c = base + (int)lane;
            uint32_t my_li = 0xFFFFFFFFu;
            bool ok = false;
            if (idx_c < wave_end) {
                my_li = s_cands[warp_id][idx_c];
                for (int j = 0; j < N; ++j) x_tmp[j] = 0.0;
                double kkt = d_exact_f64_certify<kMaxN, ALLOW_QR, false, false>(
                    d_dp, my_li, th, x_tmp, io, q, ru_ptr, ru_abs_ptr
                );
                ok = isfinite(kkt) && kkt <= 1e-9;
            }
            uint32_t win_mask = __ballot_sync(0xFFFFFFFFu, ok);
            if (win_mask != 0u) {
                uint32_t w = (uint32_t)(__ffs(win_mask) - 1);
                if (lane == w) {
                    d_store_z_vec(io, q, N, x_tmp);
                    if (io.orig_reg) io.orig_reg[q] = __ldg(&dp.bvh_leaf_orig_reg[my_li]);
                }
                solved = true;
                break;
            }
        }
        if (!solved && lane == 0u) {
            uint32_t pos = atomicAdd(retry_cnt, 1u);
            retry_mi[pos] = mi;
        }
    }
}

// High-throughput Pass-2 Exact FP64 Certifier for large `n_miss >= 2048`:
//   - 1 thread/query (`__launch_bounds__(32, 8)` -> full 255-reg budget, 0 extra register spills),
//     0 B SMEM, warp-aggregated dynamic work-stealing
//   - Tests `cands[0]` immediately (minimal overhead on first-candidate hits), then lazily
//     computes sound outward-rounded FP32 `(vl, vs)` violation bitmasks once when `cands[2]` exists
//     to filter most remaining candidates before FP64 certification.
template <int kMaxN, bool ALLOW_QR, bool WITH_JAC>
__global__ void __launch_bounds__(32, 8) k_s5_p2_cert_thr(
    const DevParetoIdx* __restrict__ d_dp, DevIoPtrs io,
    const uint32_t* __restrict__ miss_q,
    const uint32_t* __restrict__ miss_cnt_ptr,
    uint32_t* __restrict__ work_cursor,
    const uint32_t* __restrict__ topK_arr,
    uint32_t* __restrict__ retry_mi,
    uint32_t* __restrict__ retry_cnt
) {
    const uint32_t n_miss = *miss_cnt_ptr;
    if (n_miss == 0u) return;
    const DevParetoIdx& dp = *d_dp;
    const int P = dp.p;
    const int N = dp.n;
    const int M = dp.m;
    const int mp = dp.m_pad;
    const uint32_t lane = threadIdx.x & 31u;
    const bool can_viol = (dp.has_qp_core != 0) && (dp.well_conditioned_ru != 0)
                       && (M > 0) && (M <= 128) && (dp.as_mode <= 1)
                       && (dp.ru0_f32 != nullptr) && (dp.Ru_T_f32 != nullptr);

    while (true) {
        uint32_t base = 0u;
        if (lane == 0u) base = atomicAdd(work_cursor, 32u);
        base = __shfl_sync(0xFFFFFFFFu, base, 0);
        if (base >= n_miss) break;
        const uint32_t mi = base + lane;
        if (mi < n_miss) {
            uint32_t q = miss_q[mi];
            const uint32_t* cands = topK_arr + (size_t)mi * kP2TopK;
            uint32_t c0 = cands[0];
            if (c0 != 0xFFFFFFFFu && (c0 & kHotSolvedBit) != 0u) {
                uint32_t hslot = c0 & 0x7FFFFFFFu;
                d_hot_eval_law_noinline<WITH_JAC>(d_dp, hslot, io, q);
                if (io.orig_reg) io.orig_reg[q] = __ldg(&dp.hot_orig_reg[hslot]);
            } else if (c0 == 0xFFFFFFFFu) {
                uint32_t pos = atomicAdd(retry_cnt, 1u);
                retry_mi[pos] = mi;
            } else {
                double th[kDynMaxP];
                double x_tmp[kMaxN];
                d_load_th_vec(io, q, P, th);
                for (int j = 0; j < N; ++j) x_tmp[j] = 0.0;

                bool ok = false;
                {
                    double kkt = d_exact_f64_certify<kMaxN, ALLOW_QR, false, WITH_JAC>(
                        d_dp, c0, th, x_tmp, io, q
                    );
                    if (isfinite(kkt) && kkt <= 1e-9) {
                        d_store_z_vec(io, q, N, x_tmp);
                        if (io.orig_reg) io.orig_reg[q] = __ldg(&dp.bvh_leaf_orig_reg[c0]);
                        ok = true;
                    }
                }

                if (!ok && cands[1] != 0xFFFFFFFFu) {
                    bool use_viol = false;
                    uint64_t vl0 = ~0ULL, vl1 = ~0ULL, vs0 = 0ULL, vs1 = 0ULL;
                    if (can_viol && cands[2] != 0xFFFFFFFFu) {
                        bool f32_ok = true;
                        for (int d = 0; d < P; ++d) {
                            float tf = (float)th[d];
                            if (!isfinite(tf) || fabsf(tf) > 1e20f) { f32_ok = false; break; }
                        }
                        if (f32_ok) {
                            use_viol = true;
                            vl0 = 0ULL; vl1 = 0ULL;
                            const float err_k = (float)(P + 4) * 1.1920928955078125e-7f;
                            for (int j = 0; j < M; ++j) {
                                if (dp.n_eq > 0 && dp.is_eq != nullptr && __ldg(&dp.is_eq[j]) != 0) continue;
                                float r0 = __ldg(&dp.ru0_f32[j]);
                                float s_f = r0;
                                float abs_f = fabsf(r0);
                                for (int d = 0; d < P; ++d) {
                                    float tf = (float)th[d];
                                    float rt = __ldg(&dp.Ru_T_f32[(size_t)d * mp + j]);
                                    s_f = fmaf(rt, tf, s_f);
                                    abs_f = __fmaf_ru(fabsf(rt), fabsf(tf), abs_f);
                                }
                                float tol_f = __fadd_ru(__fmul_ru(err_k, abs_f), 1e-5f * (1.0f + fabsf(s_f)));
                                bool is_vl = !isfinite(s_f) || !isfinite(tol_f) || (s_f <= tol_f);
                                bool is_vs = isfinite(s_f) && isfinite(tol_f) && (s_f < -tol_f);
                                if (j < 64) {
                                    if (is_vl) vl0 |= (1ULL << j);
                                    if (is_vs) vs0 |= (1ULL << j);
                                } else {
                                    if (is_vl) vl1 |= (1ULL << (j - 64));
                                    if (is_vs) vs1 |= (1ULL << (j - 64));
                                }
                            }
                        }
                    }
                    for (int c = 1; c < kP2TopK; ++c) {
                        uint32_t li = cands[c];
                        if (li == 0xFFFFFFFFu) break;
                        if (use_viol && !d_pass_viol_bitmask(dp, li, vl0, vl1, vs0, vs1)) continue;
                        double kkt = d_exact_f64_certify<kMaxN, ALLOW_QR, false, WITH_JAC>(
                            d_dp, li, th, x_tmp, io, q
                        );
                        if (isfinite(kkt) && kkt <= 1e-9) {
                            d_store_z_vec(io, q, N, x_tmp);
                            if (io.orig_reg) io.orig_reg[q] = __ldg(&dp.bvh_leaf_orig_reg[li]);
                            ok = true;
                            break;
                        }
                    }
                }
                if (!ok) {
                    uint32_t pos = atomicAdd(retry_cnt, 1u);
                    retry_mi[pos] = mi;
                }
            }
        }
    }
}

template <int kMaxN>
__global__ void k_s5_p2_retry_exact(
    const DevParetoIdx* __restrict__ d_dp, DevIoPtrs io,
    const uint32_t* __restrict__ miss_q,
    const uint32_t* __restrict__ retry_mi,
    const uint32_t* __restrict__ retry_cnt
) {
    uint32_t n_ret = *retry_cnt;
    if ((size_t)blockIdx.x * blockDim.x >= n_ret) return;
    const DevParetoIdx& dp = *d_dp;
    uint32_t stride = blockDim.x * gridDim.x;
    const int P   = dp.p;
    const int N   = dp.n;
    const int kp  = dp.bvh_kp;
    const int lkp = dp.bvh_leaf_kp;
    const bool use_u8_nodes = (dp.bvh_qmode == 1);
    const bool need_i16     = !use_u8_nodes || (dp.bvh_leaf_filter == 1);
    const bool need_y64     = use_u8_nodes || (dp.bvh_leaf_filter == 2);

    for (uint32_t r = blockIdx.x * blockDim.x + threadIdx.x; r < n_ret; r += stride) {
        uint32_t mi = retry_mi[r];
        uint32_t q  = miss_q[mi];
        double th[kDynMaxP];
        double qh_d[kDynMaxP];
        double x_tmp[kMaxN];
        float  qh[kDynMaxP];
        float q_l1 = 0.0f;
        for (int j = 0; j < N; ++j) x_tmp[j] = 0.0;
        for (int d = 0; d < P; ++d) {
            double v = d_load_th_mode<2>(io, q, P, d);
            th[d] = v;
            double qd = (v - __ldg(&dp.tc[d])) * __ldg(&dp.inv_ts[d]);
            qh_d[d] = qd;
            float qf = (float)qd;
            qh[d] = qf;
            q_l1 += fabsf(qf);
        }

        // Self-contained k-DOP projection (independent of whether `k_s5_p2_prep_dev` was fused).
        uint32_t qy[kDynMaxKp / 2];
        double y64_loc[kDynMaxKp];
        const double* y64_ptr = need_y64 ? y64_loc : nullptr;
        for (int d = 0; d < kp; d += 2) {
            double y0 = 0.0, y1 = 0.0;
            for (int u = 0; u < P; ++u) {
                y0 = fma(__ldg(&dp.bvh_d_t_f64[(size_t)u * (size_t)kp + d]), qh_d[u], y0);
                y1 = fma(__ldg(&dp.bvh_d_t_f64[(size_t)u * (size_t)kp + d + 1]), qh_d[u], y1);
            }
            if (need_y64) {
                y64_loc[d]     = y0;
                y64_loc[d + 1] = y1;
            }
            if (need_i16) {
                double r0 = (y0 - __ldg(&dp.bvh_global_lo_pad[d])) * __ldg(&dp.bvh_q_scale_pad[d]) - 32500.0;
                double r1 = (y1 - __ldg(&dp.bvh_global_lo_pad[d + 1])) * __ldg(&dp.bvh_q_scale_pad[d + 1]) - 32500.0;
                int i0 = isfinite(r0) ? __double2int_rn(fmin(32767.0, fmax(-32767.0, r0))) : 0;
                int i1 = isfinite(r1) ? __double2int_rn(fmin(32767.0, fmax(-32767.0, r1))) : 0;
                qy[d >> 1] = ((uint32_t)(uint16_t)(int16_t)i0) | (((uint32_t)(uint16_t)(int16_t)i1) << 16);
            }
        }

        bool done = false;
        if (dp.bvh_root != kBvhEmptyChild) {
            for (int pass = 0; pass < 2 && !done; ++pass) {
                uint32_t stack[kP2BvhStackCap];
                int sp = 0;
                stack[sp++] = dp.bvh_root;
                while (sp > 0 && !done) {
                    uint32_t h = stack[--sp];
                    if ((h & 0x80000000u) != 0u) {
                        uint32_t st, cnt;
                        uint32_t uq4[kDynMaxKp / 4];
                        if (dp.bvh_leaf_filter == 2) {
                            GpuLeafMetaU8 lm = dp.bvh_leaf_meta_u8[h & 0x7FFFFFFFu];
                            st  = lm.start;
                            cnt = lm.count;
                            const float* plo = dp.bvh_leaf_plo_pinv + lm.plo_off;
                            if (!d_quant_y64_u8_packed<0>(y64_ptr, plo, plo + lkp, lkp, uq4)) {
                                continue;
                            }
                        } else {
                            st  = h & 0x01FFFFFFu;
                            cnt = ((h >> 25) & 0x3Fu) + 1u;
                        }
                        for (uint32_t i = 0; i < cnt; ++i) {
                            uint32_t li = st + i;
                            if (dp.bvh_leaf_filter == 1) {
                                if (!d_leaf_kdop_i16<0>(dp, li, qy)) continue;
                            } else if (dp.bvh_leaf_filter == 2) {
                                if (!d_leaf_kdop_u8<0>(dp, li, uq4)) continue;
                            }
                            if (pass == 0) {
                                uint2 li_m = __ldg(&dp.li_meta[li]);
                                uint32_t hn = li_m.x;
                                if ((hn & 0x80000000u) != 0u) {
                                    if (d_hot_screen_3state<0>(dp, hn & 0x7FFFFFFFu, qh, q_l1) == 0) continue;
                                } else {
                                    float dummy = 0.0f;
                                    if (!d_cold_i8_pass_single_meta<0>(dp, li, li_m.y, hn, qh, dummy)) continue;
                                }
                            }
                            double kkt = d_exact_f64_certify<kMaxN, true, true, true>(d_dp, li, th, x_tmp, io, q);
                            if (isfinite(kkt) && kkt <= 1e-9) {
                                d_store_z_vec(io, q, N, x_tmp);
                                if (io.orig_reg) io.orig_reg[q] = __ldg(&dp.bvh_leaf_orig_reg[li]);
                                done = true;
                                break;
                            }
                        }
                    } else {
                        uint32_t hit_ch[8];
                        int32_t  pen[8];
                        int nhit = (!use_u8_nodes)
                            ? d_test_bvh_i16<0>(dp, h, qy, hit_ch, pen)
                            : d_test_bvh_u8<0>(dp, h, y64_ptr, hit_ch, pen);
                        for (int i = 1; i < nhit; ++i) {
                            uint32_t c = hit_ch[i]; int32_t pv = pen[i]; int j = i - 1;
                            while (j >= 0 && pen[j] > pv) { hit_ch[j + 1] = hit_ch[j]; pen[j + 1] = pen[j]; j--; }
                            hit_ch[j + 1] = c; pen[j + 1] = pv;
                        }
                        for (int i = 0; i < nhit; ++i) if (sp < kP2BvhStackCap) stack[sp++] = hit_ch[i];
                    }
                }
            }
        }
        if (!done) {
            d_zero_z_and_jac(io, q, N, P);
            if (io.orig_reg) io.orig_reg[q] = EMPQP_REGION_NONE;
        }
    }
}

// ============================================================================
// Per-Stream Workspace + Unified Asynchronous Pipeline Dispatcher
// ============================================================================

struct StreamSlot {
    cudaStream_t stream = nullptr;
    cudaEvent_t ev_t[4] = {nullptr, nullptr, nullptr, nullptr}; // h2d0, kern0, d2h0, done
    size_t cap_b = 0;
    int p_alloc = 0, n_alloc = 0, kp_alloc = 0;

    // Pinned host staging (h_cnts_pin always allocated for timing counters)
    uint32_t* h_cnts_pin  = nullptr;
    double*   h_pin_th64  = nullptr;
    double*   h_pin_z64   = nullptr;
    double*   h_pin_jac64 = nullptr;
    float*    h_pin_th32  = nullptr;
    float*    h_pin_z32   = nullptr;
    float*    h_pin_jac32 = nullptr;
    uint32_t* h_pin_prev  = nullptr;
    uint32_t* h_pin_reg   = nullptr;
    uint8_t*  h_pin_st    = nullptr;
    size_t    pin_cap_b   = 0;

    // Device staging for host-streamed calls (lazy per active I/O type)
    double*   d_th64  = nullptr;
    double*   d_z64   = nullptr;
    double*   d_jac64 = nullptr;
    float*    d_th32  = nullptr;
    float*    d_z32   = nullptr;
    float*    d_jac32 = nullptr;
    uint32_t* d_prev  = nullptr;
    uint32_t* d_reg   = nullptr;
    uint8_t*  d_st    = nullptr;
    size_t    io_cap_b = 0;

    // Pipeline scratch buffers
    uint32_t* d_warm_miss_q = nullptr;
    uint32_t* d_lkey = nullptr;
    uint32_t* d_lkey_s = nullptr;
    uint32_t* d_qid = nullptr;
    uint32_t* d_qid_s = nullptr;
    uint32_t* d_miss1_q = nullptr;
    uint32_t* d_miss1_lid = nullptr;
    uint32_t* d_esc_q = nullptr;
    uint32_t* d_esc_cands4 = nullptr;
    uint32_t* d_miss_t1_q = nullptr;
    uint32_t* d_qy_i16 = nullptr;
    bool      qy_alloc = false;
    double*   d_y64_f64 = nullptr;
    bool      y64_alloc = false;
    uint32_t* d_topK = nullptr;
    uint32_t* d_retry_mi = nullptr;
    uint32_t* d_cnts = nullptr;
    void*     d_cub_tmp = nullptr;
    size_t    cub_bytes = 0;

    uint32_t* d_cnt(int idx) const { return d_cnts + cnt_off(idx); }
    uint32_t  h_cnt(int idx) const { return h_cnts_pin[cnt_off(idx)]; }

    cudaError_t ensure_scratch(size_t B, int kp, bool need_qy, bool need_y64, bool non_blocking, bool create_stream = true) {
        cudaError_t err = cudaSuccess;
        if (B > kMaxBatchSize) return cudaErrorInvalidValue;
        if (create_stream && stream == nullptr) {
            err = non_blocking
                ? cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking)
                : cudaStreamCreate(&stream);
            if (err != cudaSuccess) return err;
        }
        for (int i = 0; i < 4; ++i) {
            if (ev_t[i] == nullptr) {
                err = cudaEventCreate(&ev_t[i]);
                if (err != cudaSuccess) return err;
            }
        }
        if (h_cnts_pin == nullptr) {
            err = cudaHostAlloc(&h_cnts_pin, kCntsBytes, cudaHostAllocDefault);
            if (err != cudaSuccess) return err;
        }
        if (d_cnts == nullptr) {
            err = cudaMalloc(&d_cnts, kCntsBytes);
            if (err != cudaSuccess) return err;
        }
        if (B <= cap_b && kp <= kp_alloc && (!need_qy || qy_alloc) && (!need_y64 || y64_alloc)) return cudaSuccess;

        free_scratch_arrays();
        size_t alloc_b = (B > 0) ? B : 1u;
        int alloc_kp   = (kp >= 16) ? kp : 16;

        auto ma = [&](auto** ptr, size_t cnt) -> cudaError_t {
            using ElemT = typename std::remove_pointer<decltype(*ptr)>::type;
            if (cnt > std::numeric_limits<size_t>::max() / sizeof(ElemT)) {
                return cudaErrorInvalidValue;
            }
            return cudaMalloc(ptr, cnt * sizeof(ElemT));
        };
        if ((err = ma(&d_warm_miss_q, alloc_b)) != cudaSuccess ||
            (err = ma(&d_lkey, alloc_b)) != cudaSuccess ||
            (err = ma(&d_lkey_s, alloc_b)) != cudaSuccess ||
            (err = ma(&d_qid, alloc_b)) != cudaSuccess ||
            (err = ma(&d_qid_s, alloc_b)) != cudaSuccess ||
            (err = ma(&d_miss1_q, alloc_b)) != cudaSuccess ||
            (err = ma(&d_miss1_lid, alloc_b)) != cudaSuccess ||
            (err = ma(&d_esc_q, alloc_b)) != cudaSuccess ||
            (err = ma(&d_esc_cands4, alloc_b * 4u)) != cudaSuccess ||
            (err = ma(&d_miss_t1_q, alloc_b)) != cudaSuccess ||
            (need_qy  && (err = ma(&d_qy_i16, alloc_b * (size_t)(alloc_kp >> 1))) != cudaSuccess) ||
            (need_y64 && (err = ma(&d_y64_f64, alloc_b * (size_t)alloc_kp)) != cudaSuccess) ||
            (err = ma(&d_topK, alloc_b * (size_t)kP2TopK)) != cudaSuccess ||
            (err = ma(&d_retry_mi, alloc_b)) != cudaSuccess) {
            free_scratch_arrays();
            return err;
        }

        size_t b1 = 0, b2 = 0;
        err = cub::DeviceRadixSort::SortPairs(nullptr, b1, d_lkey, d_lkey_s, d_qid, d_qid_s, (int)alloc_b, 0, 20, stream);
        if (err == cudaSuccess) {
            err = cub::DeviceRadixSort::SortPairs(nullptr, b2, d_lkey, d_lkey_s, d_miss_t1_q, d_qid_s, (int)alloc_b, 0, 24, stream);
        }
        if (err != cudaSuccess) {
            free_scratch_arrays();
            return err;
        }
        size_t b_req = (b1 > b2) ? b1 : b2;
        cub_bytes = (b_req < 4096u) ? 4096u : b_req;
        err = cudaMalloc(&d_cub_tmp, cub_bytes);
        if (err != cudaSuccess) {
            free_scratch_arrays();
            return err;
        }
        cap_b = alloc_b;
        kp_alloc = alloc_kp;
        qy_alloc = need_qy;
        y64_alloc = need_y64;
        return cudaSuccess;
    }

    cudaError_t ensure_io(
        size_t B, int p, int n, bool need_pin, bool fp32_io,
        bool need_prev, bool need_reg, bool need_st, bool need_jac
    ) {
        cudaError_t err = cudaSuccess;
        if (B > kMaxBatchSize) return cudaErrorInvalidValue;
        if (B > io_cap_b || p > p_alloc || n > n_alloc) {
            free_io_arrays();
            free_pin_arrays();
            io_cap_b = (B > 0) ? B : 1u;
            p_alloc = p;
            n_alloc = n;
        }
        size_t ab = io_cap_b;
        size_t np = (size_t)n_alloc * (size_t)p_alloc;

        if (!fp32_io) {
            if (!d_th64 && (err = cudaMalloc(&d_th64, ab * (size_t)p_alloc * sizeof(double))) != cudaSuccess) return err;
            if (!d_z64  && (err = cudaMalloc(&d_z64,  ab * (size_t)n_alloc * sizeof(double))) != cudaSuccess) return err;
            if (need_jac && !d_jac64 && (err = cudaMalloc(&d_jac64, ab * np * sizeof(double))) != cudaSuccess) return err;
        } else {
            if (!d_th32 && (err = cudaMalloc(&d_th32, ab * (size_t)p_alloc * sizeof(float))) != cudaSuccess) return err;
            if (!d_z32  && (err = cudaMalloc(&d_z32,  ab * (size_t)n_alloc * sizeof(float))) != cudaSuccess) return err;
            if (need_jac && !d_jac32 && (err = cudaMalloc(&d_jac32, ab * np * sizeof(float))) != cudaSuccess) return err;
        }
        if (need_prev && !d_prev && (err = cudaMalloc(&d_prev, ab * sizeof(uint32_t))) != cudaSuccess) return err;
        if ((need_reg || need_st) && !d_reg && (err = cudaMalloc(&d_reg, ab * sizeof(uint32_t))) != cudaSuccess) return err;
        if (need_st && !d_st && (err = cudaMalloc(&d_st, ab * sizeof(uint8_t))) != cudaSuccess) return err;

        if (need_pin) {
            if (B > pin_cap_b) {
                free_pin_arrays();
                pin_cap_b = ab;
            }
            if (!fp32_io) {
                if (!h_pin_th64 && (err = cudaHostAlloc(&h_pin_th64, pin_cap_b * (size_t)p_alloc * sizeof(double), cudaHostAllocDefault)) != cudaSuccess) return err;
                if (!h_pin_z64  && (err = cudaHostAlloc(&h_pin_z64,  pin_cap_b * (size_t)n_alloc * sizeof(double), cudaHostAllocDefault)) != cudaSuccess) return err;
                if (need_jac && !h_pin_jac64 && (err = cudaHostAlloc(&h_pin_jac64, pin_cap_b * np * sizeof(double), cudaHostAllocDefault)) != cudaSuccess) return err;
            } else {
                if (!h_pin_th32 && (err = cudaHostAlloc(&h_pin_th32, pin_cap_b * (size_t)p_alloc * sizeof(float), cudaHostAllocDefault)) != cudaSuccess) return err;
                if (!h_pin_z32  && (err = cudaHostAlloc(&h_pin_z32,  pin_cap_b * (size_t)n_alloc * sizeof(float), cudaHostAllocDefault)) != cudaSuccess) return err;
                if (need_jac && !h_pin_jac32 && (err = cudaHostAlloc(&h_pin_jac32, pin_cap_b * np * sizeof(float), cudaHostAllocDefault)) != cudaSuccess) return err;
            }
            if (need_prev && !h_pin_prev && (err = cudaHostAlloc(&h_pin_prev, pin_cap_b * sizeof(uint32_t), cudaHostAllocDefault)) != cudaSuccess) return err;
            if (need_reg  && !h_pin_reg  && (err = cudaHostAlloc(&h_pin_reg,  pin_cap_b * sizeof(uint32_t), cudaHostAllocDefault)) != cudaSuccess) return err;
            if (need_st   && !h_pin_st   && (err = cudaHostAlloc(&h_pin_st,   pin_cap_b * sizeof(uint8_t),  cudaHostAllocDefault)) != cudaSuccess) return err;
        }
        return cudaSuccess;
    }

    template <typename T>
    static void free_dev_ptr(T*& p) {
        if (p) { cudaFree(p); p = nullptr; }
    }
    template <typename T>
    static void free_host_ptr(T*& p) {
        if (p) { cudaFreeHost(p); p = nullptr; }
    }

    void free_scratch_arrays() {
        free_dev_ptr(d_warm_miss_q); free_dev_ptr(d_lkey); free_dev_ptr(d_lkey_s);
        free_dev_ptr(d_qid); free_dev_ptr(d_qid_s); free_dev_ptr(d_miss1_q);
        free_dev_ptr(d_miss1_lid); free_dev_ptr(d_esc_q); free_dev_ptr(d_esc_cands4);
        free_dev_ptr(d_miss_t1_q); free_dev_ptr(d_qy_i16); free_dev_ptr(d_y64_f64);
        free_dev_ptr(d_topK); free_dev_ptr(d_retry_mi); free_dev_ptr(d_cub_tmp);
        cap_b = 0; kp_alloc = 0; qy_alloc = false; y64_alloc = false; cub_bytes = 0;
    }

    void free_io_arrays() {
        free_dev_ptr(d_th64); free_dev_ptr(d_z64); free_dev_ptr(d_jac64);
        free_dev_ptr(d_th32); free_dev_ptr(d_z32); free_dev_ptr(d_jac32);
        free_dev_ptr(d_prev); free_dev_ptr(d_reg); free_dev_ptr(d_st);
        io_cap_b = 0;
    }

    void free_pin_arrays() {
        free_host_ptr(h_pin_th64); free_host_ptr(h_pin_z64); free_host_ptr(h_pin_jac64);
        free_host_ptr(h_pin_th32); free_host_ptr(h_pin_z32); free_host_ptr(h_pin_jac32);
        free_host_ptr(h_pin_prev); free_host_ptr(h_pin_reg); free_host_ptr(h_pin_st);
        pin_cap_b = 0;
    }

    void destroy() {
        if (stream) { cudaStreamSynchronize(stream); cudaStreamDestroy(stream); stream = nullptr; }
        for (int i = 0; i < 4; ++i) {
            if (ev_t[i]) { cudaEventDestroy(ev_t[i]); ev_t[i] = nullptr; }
        }
        free_host_ptr(h_cnts_pin);
        free_dev_ptr(d_cnts);
        free_scratch_arrays();
        free_io_arrays();
        free_pin_arrays();
    }
};

// ============================================================================
// Typed Kernel Launch Helpers
// ============================================================================

static inline bool host_io_is_f32(const DevIoPtrs& io) {
    return io.th_f64 == nullptr;
}

static inline bool host_io_has_jac(const DevIoPtrs& io) {
    return (io.jac_f64 != nullptr) || (io.jac_f32 != nullptr);
}

static inline int compute_leaf_sort_bits(uint32_t p1_n_leaves) {
    int leaf_bits = 1;
    uint32_t nl = (p1_n_leaves > 2u) ? p1_n_leaves : 2u;
    while ((1u << leaf_bits) < nl && leaf_bits < 24) leaf_bits++;
    return std::min(20, std::max(12, leaf_bits));
}

template <typename Fn>
static inline cudaError_t dispatch_by_p(int p, Fn&& fn) {
    if (p <= 6) return fn(std::integral_constant<int, 6>{});
    if (p <= 8) return fn(std::integral_constant<int, 8>{});
    if (p <= 12) return fn(std::integral_constant<int, 12>{});
    if (p <= 16) return fn(std::integral_constant<int, 16>{});
    return fn(std::integral_constant<int, 32>{});
}

template <typename Fn>
static inline cudaError_t dispatch_by_n(int n, Fn&& fn) {
    if (n <= 8) return fn(std::integral_constant<int, 8>{});
    if (n <= 16) return fn(std::integral_constant<int, 16>{});
    if (n <= 20) return fn(std::integral_constant<int, 20>{});
    if (n <= 24) return fn(std::integral_constant<int, 24>{});
    return fn(std::integral_constant<int, 32>{});
}

template <typename Fn>
static inline cudaError_t dispatch_by_p_io(int p, bool f32, Fn&& fn) {
    return dispatch_by_p(p, [&](auto tp) -> cudaError_t {
        if (f32) return fn(tp, std::true_type{});
        return fn(tp, std::false_type{});
    });
}

template <typename Fn>
static inline cudaError_t dispatch_by_law(const DevParetoIdx& dp, const DevIoPtrs& io, Fn&& fn) {
    if (host_io_has_jac(io)) return fn(std::integral_constant<int, 2>{});
    if (dp.hot_law_mode == 0) return fn(std::integral_constant<int, 0>{});
    return fn(std::integral_constant<int, 1>{});
}

template <typename Fn>
static inline cudaError_t dispatch_by_cert(const DevParetoIdx& dp, const DevIoPtrs& io, Fn&& fn) {
    const bool need_qr = (dp.has_qp_core != 0) &&
        (dp.force_qr != 0 || dp.well_conditioned_ru == 0 || dp.well_conditioned_h == 0);
    const bool with_jac = host_io_has_jac(io);
    return dispatch_by_n(dp.n, [&](auto tn) -> cudaError_t {
        if (!need_qr && !with_jac)     return fn(tn, std::false_type{}, std::false_type{});
        if (!need_qr &&  with_jac)     return fn(tn, std::false_type{}, std::true_type{});
        if ( need_qr && !with_jac)     return fn(tn, std::true_type{},  std::false_type{});
        return                                fn(tn, std::true_type{},  std::true_type{});
    });
}

static inline bool host_need_p2_prep(const DevParetoIdx& dp) {
    return (dp.bvh_kp > 32) || (dp.bvh_leaf_filter != 0 && dp.bvh_leaf_kp > 32);
}

static cudaError_t dispatch_s0_warm(
    StreamSlot& sl, cudaStream_t st,
    const DevParetoIdx& dp, const DevParetoIdx* d_dp_dev, const DevIoPtrs& io, uint32_t NQ,
    const uint32_t* d_prev_slot, bool has_st, bool track_ood
) {
    const int blk = 128;
    const int grd = ((int)NQ + blk - 1) / blk;
    uint32_t* warm_miss_dst = has_st ? sl.d_warm_miss_q : sl.d_miss_t1_q;
    return dispatch_by_p_io(dp.p, host_io_is_f32(io), [&](auto tp, auto tf32) -> cudaError_t {
        return dispatch_by_law(dp, io, [&](auto tlaw) -> cudaError_t {
            k_s0_warm_fastpath<decltype(tp)::value, decltype(tf32)::value, decltype(tlaw)::value><<<grd, blk, 0, st>>>(
                dp, d_dp_dev, io, NQ, d_prev_slot, sl.d_esc_q, sl.d_esc_cands4,
                warm_miss_dst, sl.d_cnts, has_st ? 1 : 0, track_ood ? 1 : 0
            );
            return cudaGetLastError();
        });
    });
}

static cudaError_t dispatch_s1_route(
    StreamSlot& sl, cudaStream_t st, const DevParetoIdx& dp, const DevIoPtrs& io, uint32_t NQ
) {
    const int blk = 256;
    const int grd = ((int)NQ + blk - 1) / blk;
    return dispatch_by_p_io(dp.p, host_io_is_f32(io), [&](auto tp, auto tf32) -> cudaError_t {
        k_s1_route<decltype(tp)::value, decltype(tf32)::value><<<grd, blk, 0, st>>>(dp, io, NQ, sl.d_lkey, sl.d_qid);
        return cudaGetLastError();
    });
}

static cudaError_t dispatch_s1_route_indexed(
    StreamSlot& sl, cudaStream_t st, int grd, const DevParetoIdx& dp, const DevIoPtrs& io,
    uint32_t count, const uint32_t* n_cnt_ptr, const uint32_t* in_q
) {
    return dispatch_by_p_io(dp.p, host_io_is_f32(io), [&](auto tp, auto tf32) -> cudaError_t {
        k_s1_route_indexed<decltype(tp)::value, decltype(tf32)::value><<<grd, 256, 0, st>>>(
            dp, io, count, n_cnt_ptr, in_q, sl.d_lkey, sl.d_qid
        );
        return cudaGetLastError();
    });
}

static cudaError_t dispatch_s2_leaf8_hot(
    StreamSlot& sl, cudaStream_t st, int grd, const DevParetoIdx& dp, const DevIoPtrs& io,
    uint32_t count, const uint32_t* n_cnt_ptr, const uint32_t* lkey_use, const uint32_t* qid_use
) {
    return dispatch_by_p_io(dp.p, host_io_is_f32(io), [&](auto tp, auto tf32) -> cudaError_t {
        return dispatch_by_law(dp, io, [&](auto tlaw) -> cudaError_t {
            k_s2_leaf8_hot<decltype(tp)::value, decltype(tf32)::value, decltype(tlaw)::value><<<grd, 256, 0, st>>>(
                dp, io, count, n_cnt_ptr, lkey_use, qid_use, sl.d_miss1_q, sl.d_miss1_lid, sl.d_cnt(0)
            );
            return cudaGetLastError();
        });
    });
}

static cudaError_t dispatch_s3_extra_and_nbr(
    StreamSlot& sl, cudaStream_t st, int sm_count, uint32_t count_hint,
    const DevParetoIdx& dp, const DevParetoIdx* d_dp_dev, const DevIoPtrs& io
) {
    const int grd_s3 = std::min(std::max(sm_count * 8, 256), std::max(1, ((int)count_hint + 3) / 4));
    return dispatch_by_p_io(dp.p, host_io_is_f32(io), [&](auto tp, auto tf32) -> cudaError_t {
        return dispatch_by_law(dp, io, [&](auto tlaw) -> cudaError_t {
            k_s3_extra_and_nbr<decltype(tp)::value, decltype(tf32)::value, decltype(tlaw)::value><<<grd_s3, 128, 0, st>>>(
                dp, d_dp_dev, io, sl.d_miss1_q, sl.d_miss1_lid, sl.d_cnt(0), sl.d_cnt(5),
                sl.d_esc_q, sl.d_esc_cands4, sl.d_cnt(1), sl.d_miss_t1_q, sl.d_cnt(2)
            );
            return cudaGetLastError();
        });
    });
}

static cudaError_t dispatch_init_direct_bvh(
    StreamSlot& sl, cudaStream_t st, const DevParetoIdx& dp, const DevIoPtrs& io, uint32_t NQ
) {
    const int grd = ((int)NQ + 255) / 256;
    return dispatch_by_p(dp.p, [&](auto tag) -> cudaError_t {
        k_init_direct_bvh_miss<decltype(tag)::value><<<grd, 256, 0, st>>>(dp, io, NQ, sl.d_miss_t1_q, sl.d_cnt(2));
        return cudaGetLastError();
    });
}

static cudaError_t dispatch_s4_unified(
    StreamSlot& sl, cudaStream_t st, int grd, const DevParetoIdx& dp, const DevParetoIdx* d_dp_dev,
    const DevIoPtrs& io, uint32_t* miss_q, uint32_t* miss_cnt, bool is_warm
) {
    const int iw = is_warm ? 1 : 0;
    return dispatch_by_cert(dp, io, [&](auto tn, auto tqr, auto tjac) -> cudaError_t {
        k_s4_esc_f64<decltype(tn)::value, decltype(tqr)::value, decltype(tjac)::value><<<grd, 32, 0, st>>>(
            d_dp_dev, io, sl.d_esc_q, sl.d_esc_cands4, sl.d_cnt(1), miss_q, miss_cnt, iw
        );
        return cudaGetLastError();
    });
}

static cudaError_t dispatch_s4_warm_esc(
    StreamSlot& sl, cudaStream_t st, int grd, const DevParetoIdx& dp, const DevParetoIdx* d_dp_dev,
    const DevIoPtrs& io, bool has_st
) {
    return dispatch_s4_unified(sl, st, grd, dp, d_dp_dev, io,
        has_st ? sl.d_warm_miss_q : sl.d_miss_t1_q,
        has_st ? sl.d_cnt(4) : sl.d_cnt(2), true);
}

static cudaError_t dispatch_s4_esc(
    StreamSlot& sl, cudaStream_t st, int grd, const DevParetoIdx& dp, const DevParetoIdx* d_dp_dev,
    const DevIoPtrs& io
) {
    return dispatch_s4_unified(sl, st, grd, dp, d_dp_dev, io, sl.d_miss_t1_q, sl.d_cnt(2), false);
}

static cudaError_t dispatch_s5_morton_keys(
    cudaStream_t st, const DevParetoIdx& dp, const DevIoPtrs& io,
    const uint32_t* miss_q, uint32_t n_miss, uint32_t* out_keys
) {
    const int grd = std::max(1, ((int)n_miss + 255) / 256);
    return dispatch_by_p(dp.p, [&](auto tag) -> cudaError_t {
        k_s5_p2_morton_keys<decltype(tag)::value><<<grd, 256, 0, st>>>(dp, io, miss_q, n_miss, out_keys);
        return cudaGetLastError();
    });
}

template <int kMaxP>
static cudaError_t launch_p2_prep_and_trav_T(
    StreamSlot& sl, cudaStream_t st, int sm_count,
    const DevParetoIdx& dp, const DevIoPtrs& io, uint32_t n_hint,
    const uint32_t* p2_miss_q, const uint32_t* p2_miss_cnt
) {
    if (!host_need_p2_prep(dp)) {
        const int grd_warp = std::min(std::max(sm_count * 8, 256), std::max(1, ((int)n_hint + 3) / 4));
        const bool exact_kp = (dp.bvh_leaf_filter == 0) || (dp.bvh_kp == dp.bvh_leaf_kp);
        const bool i16_pure = exact_kp && (dp.bvh_qmode == 0) && (dp.bvh_leaf_filter <= 1);
        const bool u8_pure  = exact_kp && (dp.bvh_qmode == 1) && (dp.bvh_leaf_filter == 0 || dp.bvh_leaf_filter == 2);
        if constexpr (kMaxP <= 16) {
            if (i16_pure && dp.bvh_kp == 16) {
                k_s5_p2_trav_warp<kMaxP, 1, 0><<<grd_warp, 128, 0, st>>>(dp, io, p2_miss_q, p2_miss_cnt, sl.d_cnt(6), sl.d_topK);
                return cudaGetLastError();
            }
            if (u8_pure && dp.bvh_kp == 16) {
                k_s5_p2_trav_warp<kMaxP, 1, 1><<<grd_warp, 128, 0, st>>>(dp, io, p2_miss_q, p2_miss_cnt, sl.d_cnt(6), sl.d_topK);
                return cudaGetLastError();
            }
        }
        if (i16_pure && dp.bvh_kp == 32) {
            k_s5_p2_trav_warp<kMaxP, 2, 0><<<grd_warp, 128, 0, st>>>(dp, io, p2_miss_q, p2_miss_cnt, sl.d_cnt(6), sl.d_topK);
            return cudaGetLastError();
        }
        if (u8_pure && dp.bvh_kp == 32) {
            k_s5_p2_trav_warp<kMaxP, 2, 1><<<grd_warp, 128, 0, st>>>(dp, io, p2_miss_q, p2_miss_cnt, sl.d_cnt(6), sl.d_topK);
            return cudaGetLastError();
        }
        k_s5_p2_trav_warp<kMaxP, 0, -1><<<grd_warp, 128, 0, st>>>(dp, io, p2_miss_q, p2_miss_cnt, sl.d_cnt(6), sl.d_topK);
        return cudaGetLastError();
    }

    const int grd_p2_prep = std::min(std::max(sm_count * 4, 64), std::max(1, ((int)n_hint + 255) / 256));
    const int grd_p2_trav = std::min(std::max(sm_count * 16, 256), std::max(1, ((int)n_hint + 31) / 32));
    k_s5_p2_prep_dev<kMaxP><<<grd_p2_prep, 256, 0, st>>>(dp, io, p2_miss_q, p2_miss_cnt, sl.d_qy_i16, sl.d_y64_f64);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    k_s5_p2_trav_dev<kMaxP><<<grd_p2_trav, 32, 0, st>>>(dp, io, p2_miss_q, p2_miss_cnt, sl.d_qy_i16, sl.d_y64_f64, sl.d_topK);
    return cudaGetLastError();
}

static cudaError_t dispatch_p2_prep_and_trav(
    StreamSlot& sl, cudaStream_t st, int sm_count,
    const DevParetoIdx& dp, const DevIoPtrs& io, uint32_t n_hint,
    const uint32_t* p2_miss_q, const uint32_t* p2_miss_cnt
) {
    return dispatch_by_p(dp.p, [&](auto tag) -> cudaError_t {
        return launch_p2_prep_and_trav_T<decltype(tag)::value>(sl, st, sm_count, dp, io, n_hint, p2_miss_q, p2_miss_cnt);
    });
}

static cudaError_t dispatch_s5_cert(
    StreamSlot& sl, cudaStream_t st, int sm_count, uint32_t n_hint, bool prefer_warp,
    const DevParetoIdx& dp, const DevParetoIdx* d_dp_dev,
    const DevIoPtrs& io, const uint32_t* p2_miss_q, const uint32_t* p2_miss_cnt
) {
    return dispatch_by_cert(dp, io, [&](auto tn, auto tqr, auto tjac) -> cudaError_t {
        if (prefer_warp) {
            const int grd_cert = std::min(std::max(sm_count * 8, 256), std::max(1, ((int)n_hint + 3) / 4));
            k_s5_p2_cert_dev<decltype(tn)::value, decltype(tqr)::value, decltype(tjac)::value><<<grd_cert, 128, 0, st>>>(
                d_dp_dev, io, p2_miss_q, p2_miss_cnt, sl.d_cnt(8), sl.d_topK, sl.d_retry_mi, sl.d_cnt(3)
            );
        } else {
            const int grd_cert = std::min(std::max(sm_count * 16, 256), std::max(1, ((int)n_hint + 31) / 32));
            k_s5_p2_cert_thr<decltype(tn)::value, decltype(tqr)::value, decltype(tjac)::value><<<grd_cert, 32, 0, st>>>(
                d_dp_dev, io, p2_miss_q, p2_miss_cnt, sl.d_cnt(8), sl.d_topK, sl.d_retry_mi, sl.d_cnt(3)
            );
        }
        return cudaGetLastError();
    });
}

static cudaError_t dispatch_s5_retry(
    StreamSlot& sl, cudaStream_t st, int grd_ret, const DevParetoIdx& dp, const DevParetoIdx* d_dp_dev,
    const DevIoPtrs& io, const uint32_t* p2_miss_q
) {
    return dispatch_by_n(dp.n, [&](auto tag) -> cudaError_t {
        k_s5_p2_retry_exact<decltype(tag)::value><<<grd_ret, 64, 0, st>>>(d_dp_dev, io, p2_miss_q, sl.d_retry_mi, sl.d_cnt(3));
        return cudaGetLastError();
    });
}

// Mid-sync-free 4-stream async pipeline (used exclusively by eval_host_4stream_common).
static cudaError_t dispatch_full_pipeline_async(
    StreamSlot& sl, cudaStream_t st, int sm_count,
    const DevParetoIdx& dp, const DevParetoIdx* d_dp_dev, const DevIoPtrs& io, uint32_t NQ,
    const uint32_t* d_prev_slot_opt
) {
    cudaError_t err = cudaMemsetAsync(sl.d_cnts, 0, kCntsBytes, st);
    if (err != cudaSuccess) return err;

    const bool has_st = (dp.has_super_tree != 0 && dp.p1_root != 0xFFFFFFFFu);
    const int grd_s2_ind = std::min(std::max(sm_count * 4, 64), std::max(1, ((int)NQ + 255) / 256));
    const int grd_s4     = std::min(std::max(sm_count * 16, 128), std::max(1, ((int)NQ + 31) / 32));

    if (d_prev_slot_opt != nullptr) {
        if ((err = dispatch_s0_warm(sl, st, dp, d_dp_dev, io, NQ, d_prev_slot_opt, has_st, false)) != cudaSuccess) return err;
        if (!has_st || dp.k_hot < dp.nr) {
            if ((err = dispatch_s4_warm_esc(sl, st, grd_s4, dp, d_dp_dev, io, has_st)) != cudaSuccess) return err;
            if ((err = cudaMemsetAsync(sl.d_cnt(1), 0, sizeof(uint32_t), st)) != cudaSuccess) return err;
        }
        if (has_st) {
            if ((err = dispatch_s1_route_indexed(sl, st, grd_s2_ind, dp, io, NQ, sl.d_cnt(4), sl.d_warm_miss_q)) != cudaSuccess) return err;
            if ((err = dispatch_s2_leaf8_hot(sl, st, grd_s2_ind, dp, io, NQ, sl.d_cnt(4), sl.d_lkey, sl.d_qid)) != cudaSuccess) return err;
            if ((err = dispatch_s3_extra_and_nbr(sl, st, sm_count, NQ, dp, d_dp_dev, io)) != cudaSuccess) return err;
            if ((err = dispatch_s4_esc(sl, st, grd_s4, dp, d_dp_dev, io)) != cudaSuccess) return err;
        }
    } else if (!has_st) {
        if ((err = dispatch_init_direct_bvh(sl, st, dp, io, NQ)) != cudaSuccess) return err;
    } else {
        if ((err = dispatch_s1_route(sl, st, dp, io, NQ)) != cudaSuccess) return err;
        const uint32_t* lkey_use = sl.d_lkey;
        const uint32_t* qid_use  = sl.d_qid;
        if (NQ >= 4096u) {
            int leaf_bits = compute_leaf_sort_bits(dp.p1_n_leaves);
            err = cub::DeviceRadixSort::SortPairs(
                sl.d_cub_tmp, sl.cub_bytes,
                sl.d_lkey, sl.d_lkey_s, sl.d_qid, sl.d_qid_s,
                (int)NQ, 0, leaf_bits, st
            );
            if (err != cudaSuccess) return err;
            lkey_use = sl.d_lkey_s;
            qid_use  = sl.d_qid_s;
        }
        const int grd_s2 = ((int)NQ + 255) / 256;
        if ((err = dispatch_s2_leaf8_hot(sl, st, grd_s2, dp, io, NQ, nullptr, lkey_use, qid_use)) != cudaSuccess) return err;
        if ((err = dispatch_s3_extra_and_nbr(sl, st, sm_count, NQ, dp, d_dp_dev, io)) != cudaSuccess) return err;
        if ((err = dispatch_s4_esc(sl, st, grd_s4, dp, d_dp_dev, io)) != cudaSuccess) return err;
    }

    const uint32_t* p2_miss_q   = sl.d_miss_t1_q;
    const uint32_t* p2_miss_cnt = sl.d_cnt(2);
    if ((err = dispatch_p2_prep_and_trav(sl, st, sm_count, dp, io, NQ, p2_miss_q, p2_miss_cnt)) != cudaSuccess) return err;

    const int grd_p2_ret = std::min(std::max(sm_count * 4, 64), std::max(1, ((int)NQ + 63) / 64));
    if ((err = dispatch_s5_cert(sl, st, sm_count, NQ, true, dp, d_dp_dev, io, p2_miss_q, p2_miss_cnt)) != cudaSuccess) return err;
    return dispatch_s5_retry(sl, st, grd_p2_ret, dp, d_dp_dev, io, p2_miss_q);
}

static inline bool is_valid_bvh_kp(uint32_t kp) {
    return kp == 8u || kp == 16u || kp == 32u || kp == 48u || kp == 64u;
}

static inline bool checked_mul_sz(size_t a, size_t b, size_t& out) {
    return !empqp_cuda_common::mul_overflow_size(a, b, &out);
}

template <typename T>
static cudaError_t upload_vec(std::vector<void*>& owned, uint64_t& vram_bytes, const T* src, size_t count, const T** out_ptr) {
    size_t bytes = 0u;
    if (!checked_mul_sz(count, sizeof(T), bytes)) {
        *out_ptr = nullptr;
        return cudaErrorInvalidValue;
    }
    return empqp_cuda_common::upload_dev_blob<T>(owned, src, bytes, &vram_bytes, out_ptr);
}

} /* anonymous namespace */

struct EmpqpCudaParetoTable {
    int device_id = 0;
    int sm_count = 32;
    uint64_t vram_bytes = 0;
    DevParetoIdx dp{};
    const DevParetoIdx* d_dp_dev = nullptr;
    std::vector<void*> owned_dev_ptrs;

    StreamSlot dev_slot;
    cudaStream_t last_dev_stream = nullptr;
    bool has_last_dev_stream = false;
    bool dev_stream_in_flight = false;

    StreamSlot host_slots[kNumStreams];
    cudaEvent_t ev[8] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
};

// Gated single-stream GPU-resident evaluator with:
//   1. ScopedCudaDevice restoration on every exit path.
//   2. Cache-line-aligned pinned `d_cnts` gating: skips empty Stage 4 / Stage 5 / retry launches,
//      and on warm-start returns immediately with 0 downstream launches when n_warm_miss == 0,
//      or routes + CUB-sorts ONLY the compacted `n_warm_miss` subset when n_warm_miss > 0.
//   3. Async trailing-sync elision when `timing_out == nullptr` on the same stream: CUDA stream
//      FIFO ordering keeps `dev_slot` scratch safe across back-to-back calls on the same stream;
//      stream switches, scratch buffer growth, and table destruction synchronize before reusing
//      or freeing `dev_slot`.
static int32_t eval_device_warm_common(
    EmpqpCudaParetoTable* table,
    const DevIoPtrs& io,
    size_t n_batch,
    const uint32_t* d_prev_slot_opt,
    void* cuda_stream,
    EmpqpCudaParetoTiming* timing_out
) {
    if (table == nullptr) return static_cast<int32_t>(cudaErrorInvalidValue);
    if (timing_out != nullptr) std::memset(timing_out, 0, sizeof(*timing_out));
    if (n_batch == 0u) return 0;
    const bool has_th = (io.th_f64 != nullptr) || (io.th_f32 != nullptr);
    const bool has_z  = (io.z_f64 != nullptr) || (io.z_f32 != nullptr);
    if (!has_th || !has_z || n_batch > kMaxBatchSize) {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }

    ScopedCudaDevice dev_guard;
    cudaError_t err = dev_guard.init(table->device_id);
    if (err != cudaSuccess) return static_cast<int32_t>(err);

    const bool need_qy  = host_need_p2_prep(table->dp);
    const bool need_y64 = need_qy && ((table->dp.bvh_qmode == 1) || (table->dp.bvh_leaf_filter == 2));
    const bool need_grow = (n_batch > table->dev_slot.cap_b)
        || (table->dp.bvh_kp > table->dev_slot.kp_alloc)
        || (need_qy && !table->dev_slot.qy_alloc)
        || (need_y64 && !table->dev_slot.y64_alloc);
    // Map NULL directly to CUDA default stream 0 (consistent with empqp_eval.cu and PyTorch default stream).
    cudaStream_t st = reinterpret_cast<cudaStream_t>(cuda_stream);

    // Synchronize prior in-flight async work before switching streams, using per-thread stream
    // handles (which alias distinct per-thread queues across host threads), or reallocating `dev_slot`.
    if (table->dev_stream_in_flight
        && (!table->has_last_dev_stream || st != table->last_dev_stream || st == cudaStreamPerThread || need_grow)) {
        err = (table->has_last_dev_stream && table->last_dev_stream == nullptr)
            ? cudaStreamSynchronize(nullptr)
            : cudaDeviceSynchronize();
        if (err != cudaSuccess) return static_cast<int32_t>(err);
        table->dev_stream_in_flight = false;
    }

    err = table->dev_slot.ensure_scratch(n_batch, table->dp.bvh_kp, need_qy, need_y64, false, false);
    if (err != cudaSuccess) return static_cast<int32_t>(err);

    StreamSlot& sl = table->dev_slot;
    const DevParetoIdx& dp = table->dp;
    const DevParetoIdx* d_dp_dev = table->d_dp_dev;
    const int sm_count = table->sm_count;
    const uint32_t NQ = (uint32_t)n_batch;
    cudaEvent_t* ev = (timing_out != nullptr) ? table->ev : nullptr;

    auto fail_st = [&](cudaError_t e) -> int32_t {
        (void)cudaStreamSynchronize(st);
        table->dev_stream_in_flight = false;
        return static_cast<int32_t>(e);
    };

    auto read_cnts = [&](int n_slots) -> cudaError_t {
        cudaError_t e = cudaMemcpyAsync(
            sl.h_cnts_pin, sl.d_cnts, (size_t)n_slots * (size_t)kCntStrideU32 * sizeof(uint32_t),
            cudaMemcpyDeviceToHost, st
        );
        if (e != cudaSuccess) return e;
        return cudaStreamSynchronize(st);
    };

    if ((err = cudaMemsetAsync(sl.d_cnts, 0, kCntsBytes, st)) != cudaSuccess) return fail_st(err);
    if (ev && (err = cudaEventRecord(ev[0], st)) != cudaSuccess) return fail_st(err);

    const bool has_st = (dp.has_super_tree != 0 && dp.p1_root != 0xFFFFFFFFu);
    const bool track_warm = (timing_out != nullptr && d_prev_slot_opt != nullptr);

    bool ran_route = false, ran_sort = false, ran_hot8 = false, ran_s34 = false;
    bool ran_p2_trav = false, ran_p2_cert = false, ran_p2_retry = false;
    bool launched_after_last_sync = false;
    int last_ev = 0;

    uint32_t n_miss1 = 0u, n_warm_esc = 0u, n_s3_esc = 0u, n_p2_miss = 0u, n_p2_retry = 0u, n_warm_hits = 0u;
    bool early_done = false;

    auto run_supertree_stages = [&](uint32_t count, bool indexed_route) -> cudaError_t {
        cudaError_t e = cudaSuccess;
        if (indexed_route) {
            const int grd_r = ((int)count + 255) / 256;
            e = dispatch_s1_route_indexed(sl, st, grd_r, dp, io, count, nullptr, sl.d_warm_miss_q);
        } else {
            e = dispatch_s1_route(sl, st, dp, io, count);
        }
        if (e != cudaSuccess) return e;
        if (ev && (e = cudaEventRecord(ev[1], st)) != cudaSuccess) return e;
        ran_route = true;

        const uint32_t* lkey_use = sl.d_lkey;
        const uint32_t* qid_use  = sl.d_qid;
        if (count >= 4096u) {
            int leaf_bits = compute_leaf_sort_bits(dp.p1_n_leaves);
            e = cub::DeviceRadixSort::SortPairs(
                sl.d_cub_tmp, sl.cub_bytes,
                sl.d_lkey, sl.d_lkey_s, sl.d_qid, sl.d_qid_s,
                (int)count, 0, leaf_bits, st
            );
            if (e != cudaSuccess) return e;
            lkey_use = sl.d_lkey_s;
            qid_use  = sl.d_qid_s;
            ran_sort = true;
        }
        if (ev && (e = cudaEventRecord(ev[2], st)) != cudaSuccess) return e;

        const int grd_s2 = ((int)count + 255) / 256;
        if ((e = dispatch_s2_leaf8_hot(sl, st, grd_s2, dp, io, count, nullptr, lkey_use, qid_use)) != cudaSuccess) return e;
        if (ev && (e = cudaEventRecord(ev[3], st)) != cudaSuccess) return e;
        ran_hot8 = true;

        if ((e = dispatch_s3_extra_and_nbr(sl, st, sm_count, count, dp, d_dp_dev, io)) != cudaSuccess) return e;
        // Device-gated Stage 4 launches immediately back-to-back (eliminates S3->S4 sync bubble).
        int grd_s4 = std::min(std::max(sm_count * 16, 128), std::max(1, ((int)count + 31) / 32));
        if ((e = dispatch_s4_esc(sl, st, grd_s4, dp, d_dp_dev, io)) != cudaSuccess) return e;
        if (ev && (e = cudaEventRecord(ev[4], st)) != cudaSuccess) return e;
        ran_s34 = true;
        last_ev = 4;

        if ((e = read_cnts(4)) != cudaSuccess) return e;
        n_miss1   = sl.h_cnt(0);
        n_s3_esc  = sl.h_cnt(1);
        n_p2_miss = sl.h_cnt(2);
        return cudaSuccess;
    };

    if (d_prev_slot_opt != nullptr) {
        if ((err = dispatch_s0_warm(sl, st, dp, d_dp_dev, io, NQ, d_prev_slot_opt, has_st, track_warm)) != cudaSuccess) return fail_st(err);
        if (!has_st || dp.k_hot < dp.nr) {
            // Device-gated warm escalation launches immediately (eliminates S0->S4_warm sync bubble).
            int grd_wesc = std::min(std::max(sm_count * 16, 128), std::max(1, ((int)NQ + 31) / 32));
            if ((err = dispatch_s4_warm_esc(sl, st, grd_wesc, dp, d_dp_dev, io, has_st)) != cudaSuccess) return fail_st(err);
        }
        if (ev && (err = cudaEventRecord(ev[1], st)) != cudaSuccess) return fail_st(err);
        ran_route = true;
        last_ev = 1;

        if ((err = read_cnts(kNumCounters)) != cudaSuccess) return fail_st(err);
        n_warm_esc = sl.h_cnt(1);
        uint32_t n_warm_miss = has_st ? sl.h_cnt(4) : sl.h_cnt(2);
        uint32_t n_ood       = sl.h_cnt(7);
        uint64_t non_hit     = (uint64_t)n_ood + (uint64_t)n_warm_miss;
        n_warm_hits = (track_warm && (uint64_t)NQ >= non_hit) ? (uint32_t)((uint64_t)NQ - non_hit) : 0u;

        if (n_warm_miss == 0u) {
            early_done = true;
        } else if (has_st) {
            if (n_warm_esc > 0u) {
                if ((err = cudaMemsetAsync(sl.d_cnt(1), 0, sizeof(uint32_t), st)) != cudaSuccess) return fail_st(err);
            }
            if ((err = run_supertree_stages(n_warm_miss, true)) != cudaSuccess) return fail_st(err);
        } else {
            n_p2_miss = n_warm_miss;
        }
    } else if (!has_st) {
        if ((err = dispatch_init_direct_bvh(sl, st, dp, io, NQ)) != cudaSuccess) return fail_st(err);
        if (ev && (err = cudaEventRecord(ev[4], st)) != cudaSuccess) return fail_st(err);
        last_ev = 4;
        if ((err = read_cnts(4)) != cudaSuccess) return fail_st(err);
        n_p2_miss = sl.h_cnt(2);
    } else {
        if ((err = run_supertree_stages(NQ, false)) != cudaSuccess) return fail_st(err);
    }

    // Stage 5: gated on n_p2_miss > 0; runs 24-bit Morton sort (n_p2_miss > 32) + back-to-back
    // prep -> trav -> cert -> retry with ZERO mid-Stage-5 host sync bubbles.
    if (!early_done && n_p2_miss > 0u) {
        if (ev && last_ev < 4) {
            if ((err = cudaEventRecord(ev[4], st)) != cudaSuccess) return fail_st(err);
        }
        const uint32_t* p2_miss_q   = sl.d_miss_t1_q;
        const uint32_t* p2_miss_cnt = sl.d_cnt(2);
        if (n_p2_miss > 32u) {
            if ((err = dispatch_s5_morton_keys(st, dp, io, sl.d_miss_t1_q, n_p2_miss, sl.d_lkey)) != cudaSuccess) return fail_st(err);
            err = cub::DeviceRadixSort::SortPairs(
                sl.d_cub_tmp, sl.cub_bytes,
                sl.d_lkey, sl.d_lkey_s, sl.d_miss_t1_q, sl.d_qid_s,
                (int)n_p2_miss, 0, 24, st
            );
            if (err != cudaSuccess) return fail_st(err);
            p2_miss_q = sl.d_qid_s;
        }
        if ((err = dispatch_p2_prep_and_trav(sl, st, sm_count, dp, io, n_p2_miss, p2_miss_q, p2_miss_cnt)) != cudaSuccess) return fail_st(err);
        if (ev && (err = cudaEventRecord(ev[5], st)) != cudaSuccess) return fail_st(err);
        ran_p2_trav = true;

        if ((err = dispatch_s5_cert(sl, st, sm_count, n_p2_miss, n_p2_miss < 2048u, dp, d_dp_dev, io, p2_miss_q, p2_miss_cnt)) != cudaSuccess) return fail_st(err);
        if (ev && (err = cudaEventRecord(ev[6], st)) != cudaSuccess) return fail_st(err);
        ran_p2_cert = true;

        int grd_ret = std::min(std::max(sm_count * 4, 64), std::max(1, ((int)n_p2_miss + 63) / 64));
        if ((err = dispatch_s5_retry(sl, st, grd_ret, dp, d_dp_dev, io, p2_miss_q)) != cudaSuccess) return fail_st(err);
        if (ev && (err = cudaEventRecord(ev[7], st)) != cudaSuccess) return fail_st(err);
        ran_p2_retry = true;
        last_ev = 7;
        launched_after_last_sync = true;
    }

    if (timing_out != nullptr) {
        if (launched_after_last_sync) {
            err = read_cnts(4);
            if (err != cudaSuccess) {
                table->dev_stream_in_flight = false;
                return static_cast<int32_t>(err);
            }
            n_p2_retry = sl.h_cnt(3);
        }
        auto dt = [&](int a, int b) -> double {
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, table->ev[a], table->ev[b]);
            return (double)ms;
        };
        timing_out->route_ms         = ran_route    ? dt(0, 1) : 0.0;
        timing_out->sort_ms          = ran_sort     ? dt(1, 2) : 0.0;
        timing_out->leaf8_hot_ms     = ran_hot8     ? dt(2, 3) : 0.0;
        timing_out->extra_nbr_esc_ms = ran_s34      ? dt(3, 4) : 0.0;
        timing_out->p2_trav_ms       = ran_p2_trav  ? dt(4, 5) : 0.0;
        timing_out->p2_cert_ms       = ran_p2_cert  ? dt(5, 6) : 0.0;
        timing_out->p2_retry_ms      = ran_p2_retry ? dt(6, 7) : 0.0;
        timing_out->total_ms         = (last_ev > 0) ? dt(0, last_ev) : 0.0;
        timing_out->n_miss1          = n_miss1;
        timing_out->n_esc            = n_warm_esc + n_s3_esc;
        timing_out->n_p2_miss        = n_p2_miss;
        timing_out->n_p2_retry       = n_p2_retry;
        timing_out->n_warm_hits      = n_warm_hits;
        table->last_dev_stream       = st;
        table->has_last_dev_stream   = true;
        table->dev_stream_in_flight  = false;
    } else {
        // Async boundary: skip trailing cudaStreamSynchronize(st) on the same stream.
        // Same-stream FIFO ordering keeps `dev_slot` safe; cross-stream switch, scratch
        // growth, or table destroy will synchronize before touching or freeing `dev_slot`.
        table->last_dev_stream       = st;
        table->has_last_dev_stream   = true;
        table->dev_stream_in_flight  = launched_after_last_sync;
    }
    return 0;
}

static int32_t eval_host_4stream_common(
    EmpqpCudaParetoTable* table,
    const void* h_theta_raw,
    size_t n_batch,
    const uint32_t* h_prev_slot_opt,
    void* h_z_raw,
    uint32_t* h_orig_region_opt,
    uint8_t* h_status_opt,
    void* h_jac_raw_opt,
    bool fp32_io,
    bool is_pinned_io,
    EmpqpCudaTiming* timing_out
) {
    if (table == nullptr) return static_cast<int32_t>(cudaErrorInvalidValue);
    if (timing_out != nullptr) std::memset(timing_out, 0, sizeof(*timing_out));
    if (n_batch == 0u) return 0;
    if (h_theta_raw == nullptr || h_z_raw == nullptr || n_batch > kMaxBatchSize) {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }

    ScopedCudaDevice dev_guard;
    cudaError_t err = dev_guard.init(table->device_id);
    if (err != cudaSuccess) return static_cast<int32_t>(err);

    const int P = table->dp.p;
    const int N = table->dp.n;
    const size_t np = (size_t)N * (size_t)P;
    const bool need_prev  = (h_prev_slot_opt != nullptr);
    const bool need_reg   = (h_orig_region_opt != nullptr);
    const bool need_st    = (h_status_opt != nullptr);
    const bool need_d_reg = need_reg || need_st;
    const bool need_jac   = (h_jac_raw_opt != nullptr);
    const bool need_qy    = host_need_p2_prep(table->dp);
    const bool need_y64   = need_qy && ((table->dp.bvh_qmode == 1) || (table->dp.bvh_leaf_filter == 2));
    const bool record_ev  = (timing_out != nullptr);

    const int n_streams = (n_batch >= 32768u) ? kNumStreams : 1;
    size_t chunk = (n_streams == 1) ? n_batch : std::min(kDefaultChunk, (n_batch + (size_t)n_streams - 1u) / (size_t)n_streams);
    if (chunk < 16384u && n_streams > 1) chunk = std::min(n_batch, (size_t)16384u);

    for (int s = 0; s < n_streams; ++s) {
        if ((err = table->host_slots[s].ensure_scratch(chunk, table->dp.bvh_kp, need_qy, need_y64, true)) != cudaSuccess ||
            (err = table->host_slots[s].ensure_io(chunk, P, N, !is_pinned_io, fp32_io, need_prev, need_reg, need_st, need_jac)) != cudaSuccess) {
            return static_cast<int32_t>(err);
        }
    }

    const auto t0 = std::chrono::steady_clock::now();
    double sum_h2d_ms = 0.0, sum_kern_ms = 0.0, sum_d2h_ms = 0.0;

    struct InFlight {
        bool active = false;
        size_t qs = 0, ql = 0;
    };
    InFlight slot_state[kNumStreams];

    auto fail_sync = [&](cudaError_t e) -> int32_t {
        for (int s = 0; s < n_streams; ++s) {
            if (table->host_slots[s].stream != nullptr) {
                cudaStreamSynchronize(table->host_slots[s].stream);
            }
        }
        return static_cast<int32_t>(e);
    };

    auto drain_slot = [&](int s) -> cudaError_t {
        if (!slot_state[s].active) return cudaSuccess;
        StreamSlot& sl = table->host_slots[s];
        cudaError_t e = cudaStreamSynchronize(sl.stream);
        if (e != cudaSuccess) return e;
        if (record_ev) {
            float m_h2d = 0.0f, m_k = 0.0f, m_d2h = 0.0f;
            cudaEventElapsedTime(&m_h2d, sl.ev_t[0], sl.ev_t[1]);
            cudaEventElapsedTime(&m_k,   sl.ev_t[1], sl.ev_t[2]);
            cudaEventElapsedTime(&m_d2h, sl.ev_t[2], sl.ev_t[3]);
            sum_h2d_ms  += (double)m_h2d;
            sum_kern_ms += (double)m_k;
            sum_d2h_ms  += (double)m_d2h;
        }
        if (!is_pinned_io) {
            size_t qs = slot_state[s].qs;
            size_t ql = slot_state[s].ql;
            if (!fp32_io) {
                std::memcpy(reinterpret_cast<double*>(h_z_raw) + qs * (size_t)N, sl.h_pin_z64, ql * (size_t)N * sizeof(double));
                if (need_jac) {
                    std::memcpy(reinterpret_cast<double*>(h_jac_raw_opt) + qs * np, sl.h_pin_jac64, ql * np * sizeof(double));
                }
            } else {
                std::memcpy(reinterpret_cast<float*>(h_z_raw) + qs * (size_t)N, sl.h_pin_z32, ql * (size_t)N * sizeof(float));
                if (need_jac) {
                    std::memcpy(reinterpret_cast<float*>(h_jac_raw_opt) + qs * np, sl.h_pin_jac32, ql * np * sizeof(float));
                }
            }
            if (need_reg) std::memcpy(h_orig_region_opt + qs, sl.h_pin_reg, ql * sizeof(uint32_t));
            if (need_st)  std::memcpy(h_status_opt + qs, sl.h_pin_st, ql * sizeof(uint8_t));
        }
        slot_state[s].active = false;
        return cudaSuccess;
    };

    // Truly asynchronous 4-stream H2D -> (Stage 0..5) -> D2H ring with ZERO mid-pipeline host sync!
    const size_t n_chunks = (n_batch + chunk - 1u) / chunk;
    for (size_t ci = 0; ci < n_chunks; ++ci) {
        int s = (int)(ci % (size_t)n_streams);
        if ((err = drain_slot(s)) != cudaSuccess) return fail_sync(err);

        size_t qs = ci * chunk;
        size_t ql = std::min(chunk, n_batch - qs);
        StreamSlot& sl = table->host_slots[s];

        if (record_ev && (err = cudaEventRecord(sl.ev_t[0], sl.stream)) != cudaSuccess) return fail_sync(err);

        // H2D (theta + optional prev_slot)
        if (!fp32_io) {
            const double* src_th = reinterpret_cast<const double*>(h_theta_raw) + qs * (size_t)P;
            const double* h2d_src = src_th;
            if (!is_pinned_io) {
                std::memcpy(sl.h_pin_th64, src_th, ql * (size_t)P * sizeof(double));
                h2d_src = sl.h_pin_th64;
            }
            err = cudaMemcpyAsync(sl.d_th64, h2d_src, ql * (size_t)P * sizeof(double), cudaMemcpyHostToDevice, sl.stream);
            if (err != cudaSuccess) return fail_sync(err);
        } else {
            const float* src_th = reinterpret_cast<const float*>(h_theta_raw) + qs * (size_t)P;
            const float* h2d_src = src_th;
            if (!is_pinned_io) {
                std::memcpy(sl.h_pin_th32, src_th, ql * (size_t)P * sizeof(float));
                h2d_src = sl.h_pin_th32;
            }
            err = cudaMemcpyAsync(sl.d_th32, h2d_src, ql * (size_t)P * sizeof(float), cudaMemcpyHostToDevice, sl.stream);
            if (err != cudaSuccess) return fail_sync(err);
        }

        const uint32_t* d_prev_ptr = nullptr;
        if (need_prev) {
            const uint32_t* src_p = h_prev_slot_opt + qs;
            const uint32_t* h2d_p = src_p;
            if (!is_pinned_io) {
                std::memcpy(sl.h_pin_prev, src_p, ql * sizeof(uint32_t));
                h2d_p = sl.h_pin_prev;
            }
            err = cudaMemcpyAsync(sl.d_prev, h2d_p, ql * sizeof(uint32_t), cudaMemcpyHostToDevice, sl.stream);
            if (err != cudaSuccess) return fail_sync(err);
            d_prev_ptr = sl.d_prev;
        }

        if (record_ev && (err = cudaEventRecord(sl.ev_t[1], sl.stream)) != cudaSuccess) return fail_sync(err);

        DevIoPtrs io{};
        io.th_f64   = fp32_io ? nullptr : sl.d_th64;
        io.th_f32   = fp32_io ? sl.d_th32 : nullptr;
        io.z_f64    = fp32_io ? nullptr : sl.d_z64;
        io.z_f32    = fp32_io ? sl.d_z32 : nullptr;
        io.orig_reg = need_d_reg ? sl.d_reg : nullptr;
        io.jac_f64  = (!fp32_io && need_jac) ? sl.d_jac64 : nullptr;
        io.jac_f32  = (fp32_io && need_jac)  ? sl.d_jac32 : nullptr;

        err = dispatch_full_pipeline_async(
            sl, sl.stream, table->sm_count, table->dp, table->d_dp_dev, io, (uint32_t)ql, d_prev_ptr
        );
        if (err != cudaSuccess) return fail_sync(err);

        if (need_st) {
            int g_st = ((int)ql + 255) / 256;
            k_fill_status_from_reg<<<g_st, 256, 0, sl.stream>>>(sl.d_reg, sl.d_st, ql);
            if ((err = cudaGetLastError()) != cudaSuccess) return fail_sync(err);
        }

        if (record_ev && (err = cudaEventRecord(sl.ev_t[2], sl.stream)) != cudaSuccess) return fail_sync(err);

        // D2H (z + optional jac + optional reg + optional status; skips reg when reg_out == NULL)
        if (!fp32_io) {
            double* dst_z = is_pinned_io
                ? (reinterpret_cast<double*>(h_z_raw) + qs * (size_t)N)
                : sl.h_pin_z64;
            err = cudaMemcpyAsync(dst_z, sl.d_z64, ql * (size_t)N * sizeof(double), cudaMemcpyDeviceToHost, sl.stream);
            if (err != cudaSuccess) return fail_sync(err);
            if (need_jac) {
                double* dst_j = is_pinned_io
                    ? (reinterpret_cast<double*>(h_jac_raw_opt) + qs * np)
                    : sl.h_pin_jac64;
                err = cudaMemcpyAsync(dst_j, sl.d_jac64, ql * np * sizeof(double), cudaMemcpyDeviceToHost, sl.stream);
                if (err != cudaSuccess) return fail_sync(err);
            }
        } else {
            float* dst_z = is_pinned_io
                ? (reinterpret_cast<float*>(h_z_raw) + qs * (size_t)N)
                : sl.h_pin_z32;
            err = cudaMemcpyAsync(dst_z, sl.d_z32, ql * (size_t)N * sizeof(float), cudaMemcpyDeviceToHost, sl.stream);
            if (err != cudaSuccess) return fail_sync(err);
            if (need_jac) {
                float* dst_j = is_pinned_io
                    ? (reinterpret_cast<float*>(h_jac_raw_opt) + qs * np)
                    : sl.h_pin_jac32;
                err = cudaMemcpyAsync(dst_j, sl.d_jac32, ql * np * sizeof(float), cudaMemcpyDeviceToHost, sl.stream);
                if (err != cudaSuccess) return fail_sync(err);
            }
        }
        if (need_reg) {
            uint32_t* dst_r = is_pinned_io ? (h_orig_region_opt + qs) : sl.h_pin_reg;
            err = cudaMemcpyAsync(dst_r, sl.d_reg, ql * sizeof(uint32_t), cudaMemcpyDeviceToHost, sl.stream);
            if (err != cudaSuccess) return fail_sync(err);
        }
        if (need_st) {
            uint8_t* dst_s = is_pinned_io ? (h_status_opt + qs) : sl.h_pin_st;
            err = cudaMemcpyAsync(dst_s, sl.d_st, ql * sizeof(uint8_t), cudaMemcpyDeviceToHost, sl.stream);
            if (err != cudaSuccess) return fail_sync(err);
        }

        if (record_ev && (err = cudaEventRecord(sl.ev_t[3], sl.stream)) != cudaSuccess) return fail_sync(err);
        slot_state[s] = {true, qs, ql};
    }

    for (int s = 0; s < n_streams; ++s) {
        if ((err = drain_slot(s)) != cudaSuccess) return fail_sync(err);
    }

    const auto t1 = std::chrono::steady_clock::now();
    if (timing_out != nullptr) {
        const double total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        const size_t active_streams = std::max<size_t>(1u, std::min(n_chunks, (size_t)n_streams));
        const double inv_streams = 1.0 / (double)active_streams;
        timing_out->h2d_ms    = sum_h2d_ms * inv_streams;
        timing_out->kernel_ms = sum_kern_ms * inv_streams;
        timing_out->d2h_ms    = sum_d2h_ms * inv_streams;
        timing_out->total_ms  = total_ms;
    }
    return 0;
}

extern "C" {

int32_t empqp_cuda_pareto_create(
    const EmpqpCudaParetoHost* host,
    int32_t device_id,
    EmpqpCudaParetoTable** out_table
) {
    if (host == nullptr || out_table == nullptr) {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    *out_table = nullptr;
    if (host->n == 0u || host->p == 0u || host->n > (uint32_t)kDynMaxN || host->p > (uint32_t)kDynMaxP) {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    if (host->n_eq > host->n || host->n_red != (host->n - host->n_eq)) {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    if (!is_valid_bvh_kp(host->bvh_kp) || host->bvh_leaf_kp > host->bvh_kp) {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    if (host->bvh_leaf_filter != 0u && !is_valid_bvh_kp(host->bvh_leaf_kp)) {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    if (host->bvh_qmode > 1u || host->bvh_leaf_filter > 2u || host->as_mode > 3u || host->hot_law_mode > 1u) {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    if (host->bvh_max_depth > (uint32_t)((kP2BvhStackCap - 1) / 7)) {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    if (host->bvh_n_nodes > 0u && host->bvh_max_depth == 0u) {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    if (host->n_regions >= 0x80000000u) {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    if (host->k_l3 > host->k_hot || host->k_hot > host->n_regions) {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    if (host->p > 6u && (host->hot_warm_compact6 != 0u || host->cold_compact6 != 0u)) {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    if (host->p > 7u && host->has_super_tree != 0u && host->super_use_i16 != 0u) {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    if (host->n_regions == 0u && host->has_super_tree != 0u) {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    if (host->has_super_tree != 0u && host->p1_root != 0xFFFFFFFFu) {
        if (host->p1_n_leaves == 0u || host->p1_n_leaves >= 0x40000000u) {
            return static_cast<int32_t>(cudaErrorInvalidValue);
        }
        if ((host->p1_root & 0x80000000u) != 0u) {
            if ((host->p1_root & 0x7FFFFFFFu) >= host->p1_n_leaves) {
                return static_cast<int32_t>(cudaErrorInvalidValue);
            }
        } else if (host->p1_n_nodes == 0u || host->p1_root >= host->p1_n_nodes) {
            return static_cast<int32_t>(cudaErrorInvalidValue);
        }
    }
    if (!std::isfinite(host->tol_f64) || host->tol_f64 < 0.0 ||
        !std::isfinite(host->tol_f32) || host->tol_f32 < 0.0) {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    if (host->k_hot > 0u && host->n_pad < host->n) {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    if (host->has_qp_core != 0u && host->m_pad < host->m) {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    if ((host->dom_lo_f64 == nullptr) != (host->dom_hi_f64 == nullptr)) {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    if (host->cold_chunk_shift >= 32u) {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    if (host->cold_enabled != 0u && host->n_regions > 0u) {
        uint32_t max_cid = (host->n_regions - 1u) >> host->cold_chunk_shift;
        if (max_cid >= host->cold_n_chunks) {
            return static_cast<int32_t>(cudaErrorInvalidValue);
        }
    }

    // Validate Rank1LawForest graph invariants upfront (acyclic, depth <= 16, valid root/child bounds).
    if (host->hot_law_mode == 1u) {
        if (host->k_hot > 0u && (host->r1_reg_meta == nullptr || host->r1_n_roots == 0u)) {
            return static_cast<int32_t>(cudaErrorInvalidValue);
        }
        if (host->r1_n_children > 0u) {
            if (host->r1_child_parent == nullptr || host->r1_child_data_f64 == nullptr ||
                host->r1_child_stride < (host->p + 1u + host->n)) {
                return static_cast<int32_t>(cudaErrorInvalidValue);
            }
        }
        auto validate_r1_chain = [&](uint32_t start) -> bool {
            uint32_t cur = start;
            for (int depth = 0; depth < kMaxRank1Depth; ++depth) {
                if ((cur & 0x80000000u) != 0u) {
                    return (cur & 0x7FFFFFFFu) < host->r1_n_roots;
                }
                if (cur >= host->r1_n_children) return false;
                cur = host->r1_child_parent[cur];
            }
            return ((cur & 0x80000000u) != 0u) && ((cur & 0x7FFFFFFFu) < host->r1_n_roots);
        };
        for (uint32_t s = 0; s < host->k_hot; ++s) {
            if (!validate_r1_chain(host->r1_reg_meta[s])) {
                return static_cast<int32_t>(cudaErrorInvalidValue);
            }
        }
        for (uint32_t c = 0; c < host->r1_n_children; ++c) {
            if (!validate_r1_chain(c)) {
                return static_cast<int32_t>(cudaErrorInvalidValue);
            }
        }
    }

    const double kInf = std::numeric_limits<double>::infinity();
    double h_inf_norm = 0.0;
    double a_inf_norm = 0.0;
    double max_ru_est = 0.0;
    double g_max_abs = 0.0;
    double g_stat_err = kInf;
    double xe_stat_err = kInf;
    double m_max_abs = 0.0;
    int well_conditioned_ru = (int)host->well_conditioned_ru;
    const bool has_dom_box = (host->dom_lo_f64 != nullptr && host->dom_hi_f64 != nullptr);
    bool dom_box_valid = has_dom_box;
    bool dom_within_schur_box = dom_box_valid;
    std::vector<double> dom_lo_pad_host;
    std::vector<double> dom_hi_pad_host;
    if (has_dom_box) {
        const double tol_pos = (host->tol_f64 > 0.0) ? host->tol_f64 : 0.0;
        const double kQNaN = std::numeric_limits<double>::quiet_NaN();
        dom_lo_pad_host.resize(host->p);
        dom_hi_pad_host.resize(host->p);
        for (uint32_t j = 0; j < host->p; ++j) {
            double lo = host->dom_lo_f64[j];
            double hi = host->dom_hi_f64[j];
            double inv_s = (host->theta_inv_scale_f64 != nullptr) ? host->theta_inv_scale_f64[j] : 1.0;
            double sc = (host->theta_scale_eff_f64 != nullptr)
                ? host->theta_scale_eff_f64[j]
                : ((inv_s > 0.0) ? (1.0 / inv_s) : 1.0);
            double pad = tol_pos * sc;
            double lo_p = lo - pad;
            double hi_p = hi + pad;
            if (!std::isfinite(lo) || !std::isfinite(hi) || !(lo <= hi) || !std::isfinite(sc)
                || sc < 0.0 || !std::isfinite(pad) || !std::isfinite(lo_p) || !std::isfinite(hi_p))
            {
                dom_box_valid = false;
                dom_within_schur_box = false;
                dom_lo_pad_host[j] = kQNaN;
                dom_hi_pad_host[j] = kQNaN;
            } else {
                dom_lo_pad_host[j] = lo_p;
                dom_hi_pad_host[j] = hi_p;
                double s_raw = 0.5 * hi - 0.5 * lo;
                double schur_pad = (std::isfinite(s_raw) && s_raw > 0.0) ? (1e-3 * s_raw) : 1.0;
                double tmag = std::max(std::fabs(lo), std::fabs(hi)) + schur_pad;
                if (!(pad <= schur_pad) || !std::isfinite(tmag)
                    || !(std::fabs(dom_lo_pad_host[j]) <= tmag && std::fabs(dom_hi_pad_host[j]) <= tmag)) {
                    dom_within_schur_box = false;
                }
            }
        }
    }

    if (host->has_qp_core != 0u) {
        if (host->H_f64 == nullptr) {
            return static_cast<int32_t>(cudaErrorInvalidValue);
        }
        for (uint32_t i = 0; i < host->n; ++i) {
            double row_s = 0.0;
            for (uint32_t j = 0; j < host->n; ++j) {
                double hij = host->H_f64[(size_t)i * host->n + j];
                if (!std::isfinite(hij)) return static_cast<int32_t>(cudaErrorInvalidValue);
                row_s += std::fabs(hij);
            }
            if (row_s > h_inf_norm) h_inf_norm = row_s;
        }
        if (!std::isfinite(h_inf_norm)) return static_cast<int32_t>(cudaErrorInvalidValue);
        if (host->m > 0u) {
            if (host->A_f64 == nullptr) {
                return static_cast<int32_t>(cudaErrorInvalidValue);
            }
            for (uint32_t i = 0; i < host->m; ++i) {
                double row_s = 0.0;
                for (uint32_t j = 0; j < host->n; ++j) {
                    double aij = host->A_f64[(size_t)i * host->n + j];
                    if (!std::isfinite(aij)) return static_cast<int32_t>(cudaErrorInvalidValue);
                    row_s += std::fabs(aij);
                }
                if (row_s > a_inf_norm) a_inf_norm = row_s;
            }
            if (!std::isfinite(a_inf_norm)) return static_cast<int32_t>(cudaErrorInvalidValue);
            if (host->M_f64 == nullptr) {
                return static_cast<int32_t>(cudaErrorInvalidValue);
            }
            double m_scan = 0.0;
            for (uint32_t i = 0; i < host->m; ++i) {
                for (uint32_t j = 0; j < host->m; ++j) {
                    double mv = std::fabs(host->M_f64[(size_t)i * host->m_pad + j]);
                    if (!std::isfinite(mv)) {
                        m_scan = kInf;
                    } else if (std::isfinite(m_scan) && mv > m_scan) {
                        m_scan = mv;
                    }
                }
            }
            if (std::isfinite(host->m_max_abs) && host->m_max_abs >= 0.0 && std::isfinite(m_scan)) {
                m_max_abs = (host->m_max_abs > m_scan) ? host->m_max_abs : m_scan;
            } else {
                m_max_abs = kInf;
            }
        }

        // Validate SchurQpCore-certified bounds (fail-closed on negative or non-finite inputs).
        if (!has_dom_box) {
            max_ru_est = 0.0;
            xe_stat_err = kInf;
        } else if (dom_box_valid && std::isfinite(host->max_ru_est) && host->max_ru_est >= 0.0) {
            max_ru_est = host->max_ru_est;
        } else {
            max_ru_est = kInf;
            well_conditioned_ru = 0;
        }

        if (host->n_eq == 0u) {
            const bool stat_ok = std::isfinite(host->g_max_abs) && host->g_max_abs >= 0.0
                && std::isfinite(host->g_stat_err) && host->g_stat_err >= 0.0
                && std::isfinite(host->xe_stat_err) && host->xe_stat_err >= 0.0;
            if (!stat_ok) {
                g_max_abs = kInf;
                g_stat_err = kInf;
                xe_stat_err = kInf;
                well_conditioned_ru = 0;
            } else {
                g_max_abs = host->g_max_abs;
                g_stat_err = host->g_stat_err;
                if (dom_box_valid) {
                    xe_stat_err = host->xe_stat_err;
                }
            }
            // Lightweight ru0 vs (b0 - A xe0) consistency guard (disables no-KKT bypass on drift).
            if (std::isfinite(xe_stat_err) && host->m > 0u) {
                if (host->b0_f64 == nullptr || host->ru0_f64 == nullptr || host->xe0_f64 == nullptr) {
                    xe_stat_err = kInf;
                } else {
                    constexpr double kEps = 2.220446049250313e-16;
                    const double rfac = (double)(host->n + 2u) * kEps;
                    for (uint32_t i = 0; i < host->m; ++i) {
                        double b0i = host->b0_f64[i];
                        double r0i = host->ru0_f64[i];
                        double axe0 = 0.0, abs_axe0 = 0.0;
                        for (uint32_t t = 0; t < host->n; ++t) {
                            double ait = host->A_f64[(size_t)i * host->n + t];
                            double x0t = host->xe0_f64[t];
                            axe0 += ait * x0t;
                            abs_axe0 += std::fabs(ait) * std::fabs(x0t);
                        }
                        double diff = std::fabs(r0i - (b0i - axe0));
                        double tol = 1e-11 + rfac * (std::fabs(b0i) + abs_axe0 + std::fabs(r0i));
                        if (!std::isfinite(diff) || !std::isfinite(tol) || diff > tol) {
                            xe_stat_err = kInf;
                            break;
                        }
                    }
                }
            }
        } else {
            g_max_abs = 0.0;
            g_stat_err = kInf;
            xe_stat_err = kInf;
        }
        // Enforce Schur box padding containment only when a domain box is present;
        // `has_dom_box == false` already clears `dom_lo_pad = nullptr` and sets
        // `xe_stat_err = kInf` (disabling `fast_kkt_certified`), while preserving
        // per-query `max_abs_ru_ub` LDL^T certification.
        if (has_dom_box && !dom_within_schur_box) {
            well_conditioned_ru = 0;
            xe_stat_err = kInf;
            max_ru_est = kInf;
        }

        // Reject active sets exceeding kMaxDegAct upfront to prevent silent runtime misses.
        if (host->as_mode == 1u && host->n_regions > 0u) {
            if (host->leaf_mask128 == nullptr) return static_cast<int32_t>(cudaErrorInvalidValue);
            auto popcnt64 = [](uint64_t x) -> int {
                int c = 0;
                while (x) { x &= x - 1ULL; ++c; }
                return c;
            };
            for (uint32_t li = 0; li < host->n_regions; ++li) {
                int k = popcnt64(host->leaf_mask128[(size_t)li * 2u]) +
                        popcnt64(host->leaf_mask128[(size_t)li * 2u + 1u]);
                if (k > kMaxDegAct) return static_cast<int32_t>(cudaErrorInvalidValue);
            }
        } else if ((host->as_mode == 2u || host->as_mode == 3u) && host->n_regions > 0u) {
            if (host->leaf_as_off == nullptr) return static_cast<int32_t>(cudaErrorInvalidValue);
            for (uint32_t li = 0; li < host->n_regions; ++li) {
                uint32_t s = host->leaf_as_off[li];
                uint32_t e = host->leaf_as_off[li + 1u];
                if (e < s || (e - s) > (uint32_t)kMaxDegAct || e > host->leaf_as_n_idx) {
                    return static_cast<int32_t>(cudaErrorInvalidValue);
                }
            }
        }
    }

    ScopedCudaDevice dev_guard;
    cudaError_t err = dev_guard.init(device_id);
    if (err != cudaSuccess) return static_cast<int32_t>(err);

    int sm_count = 32;
    if (cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device_id) != cudaSuccess || sm_count <= 0) {
        sm_count = 32;
    }

    EmpqpCudaParetoTable* tbl = new (std::nothrow) EmpqpCudaParetoTable();
    if (tbl == nullptr) return static_cast<int32_t>(cudaErrorMemoryAllocation);
    tbl->device_id = device_id;
    tbl->sm_count = sm_count;

    DevParetoIdx& dp = tbl->dp;
    dp.n = (int)host->n;
    dp.m = (int)host->m;
    dp.p = (int)host->p;
    dp.n_eq = (int)host->n_eq;
    dp.n_red = (int)host->n_red;
    dp.n_pad = (int)host->n_pad;
    dp.m_pad = (int)host->m_pad;
    dp.nr = host->n_regions;
    dp.tol_f64 = host->tol_f64;
    dp.tol_f32 = host->tol_f32;
    dp.h_inf_norm = h_inf_norm;
    dp.a_inf_norm = a_inf_norm;
    dp.max_ru_est = max_ru_est;
    dp.g_max_abs = g_max_abs;
    dp.g_stat_err = g_stat_err;
    dp.xe_stat_err = xe_stat_err;
    dp.m_max_abs = m_max_abs;
    dp.well_conditioned_ru = well_conditioned_ru;
    dp.well_conditioned_h = (int)host->well_conditioned_h;
    dp.force_qr = (int)host->force_qr;
    dp.has_qp_core = (int)host->has_qp_core;
    dp.has_exact_hrep = (int)host->has_exact_hrep;
    dp.has_primal_laws = (int)host->has_primal_laws;
    dp.as_mode = (int)host->as_mode;
    dp.k_th = (int)host->k_th;

    dp.has_super_tree = (int)host->has_super_tree;
    dp.super_use_i16 = (int)host->super_use_i16;
    dp.p1_root = host->p1_root;
    dp.p1_n_leaves = host->p1_n_leaves;
    dp.s0_hot_cap = (int)host->s0_hot_cap;
    dp.s0_cold_cap = (int)host->s0_cold_cap;
    dp.nbr_flips = (int)host->nbr_flips;
    dp.nbr_hot_cap = (int)host->nbr_hot_cap;
    dp.nbr_cold_cap = (int)host->nbr_cold_cap;

    dp.k_hot = host->k_hot;
    dp.k_l3 = host->k_l3;
    dp.hot_warm_compact6 = (int)host->hot_warm_compact6;
    dp.hot_law_mode = (int)host->hot_law_mode;
    dp.r1_n_roots = host->r1_n_roots;
    dp.r1_n_children = host->r1_n_children;
    dp.r1_child_stride = (int)host->r1_child_stride;

    dp.cold_enabled = (int)host->cold_enabled;
    dp.cold_chunk_shift = (int)host->cold_chunk_shift;
    dp.cold_compact6 = (int)host->cold_compact6;

    dp.bvh_k = (int)host->bvh_k;
    dp.bvh_kp = (int)host->bvh_kp;
    dp.bvh_leaf_k = (int)host->bvh_leaf_k;
    dp.bvh_leaf_kp = (int)host->bvh_leaf_kp;
    dp.bvh_qmode = (int)host->bvh_qmode;
    dp.bvh_leaf_filter = (int)host->bvh_leaf_filter;
    dp.bvh_root = host->bvh_root;
    dp.bvh_n_nodes = host->bvh_n_nodes;
    dp.bvh_max_depth = (int)host->bvh_max_depth;
    dp.bvh_node_stride = (size_t)host->bvh_node_stride;
    dp.bvh_plo_off = 32u;
    dp.bvh_pinv_off = 32u + (size_t)host->bvh_kp * 4u;
    dp.bvh_bounds_off = (host->bvh_qmode == 0u) ? 32u : (32u + (size_t)host->bvh_kp * 8u);

    auto& own = tbl->owned_dev_ptrs;
    auto& vb  = tbl->vram_bytes;
    size_t k_warm = (size_t)(host->k_hot - host->k_l3);
    size_t law_stride = 0u;
    if (!checked_mul_sz((size_t)host->p + 1u, (size_t)host->n_pad, law_stride)) {
        empqp_cuda_pareto_destroy(tbl);
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }

    #define UP(src, cnt, dst) \
        do { \
            err = upload_vec(own, vb, (src), (cnt), &(dst)); \
            if (err != cudaSuccess) { empqp_cuda_pareto_destroy(tbl); return static_cast<int32_t>(err); } \
        } while (0)
    #define MUL_SZ(a, b, out) \
        do { \
            if (!checked_mul_sz((size_t)(a), (size_t)(b), (out))) { \
                empqp_cuda_pareto_destroy(tbl); \
                return static_cast<int32_t>(cudaErrorInvalidValue); \
            } \
        } while (0)

    UP(host->theta_center_f64, host->p, dp.tc);
    UP(host->theta_inv_scale_f64, host->p, dp.inv_ts);
    if (has_dom_box) {
        UP(dom_lo_pad_host.data(), host->p, dp.dom_lo_pad);
        UP(dom_hi_pad_host.data(), host->p, dp.dom_hi_pad);
    }
    if (host->k_th > 0u) {
        size_t ath_cnt = 0u;
        MUL_SZ(host->k_th, host->p, ath_cnt);
        UP(host->ath_rows_f64, ath_cnt, dp.ath_rows);
        UP(host->bth_vals_f64, host->k_th, dp.bth_vals);
        UP(host->ath_inv_norm_box_f64, host->k_th, dp.ath_inv_norm_box);
    }

    // SuperTree
    if (host->has_super_tree != 0u) {
        if (host->super_use_i16 != 0u) {
            UP(reinterpret_cast<const GpuSuperNode8I16*>(host->super_nodes_i16), host->p1_n_nodes, dp.nodes_i16);
        } else {
            size_t pl_cnt = 0u, pl_tmp = 0u;
            MUL_SZ(host->p1_n_nodes, (size_t)host->p + 1u, pl_tmp);
            MUL_SZ(pl_tmp, 8u, pl_cnt);
            UP(host->super_f32_planes, pl_cnt, dp.f32_planes);
            UP(reinterpret_cast<const GpuSuperNodeMeta*>(host->super_f32_meta), host->p1_n_nodes, dp.f32_meta);
        }
        UP(reinterpret_cast<const GpuLeaf8*>(host->super_leaves8), host->p1_n_leaves, dp.leaves8);
        if (host->super_leaf_extra_off != nullptr && host->p1_n_leaves > 0u) {
            UP(host->super_leaf_extra_off, (size_t)host->p1_n_leaves + 1u, dp.leaf_extra_off);
            UP(host->super_leaf_hot_end, host->p1_n_leaves, dp.leaf_hot_end);
            UP(host->super_leaf_extra, host->super_n_extra, dp.leaf_extra);
        }
    }

    // ParetoHotAtlas
    UP(host->hot_li, host->k_hot, dp.hot_li);
    UP(host->hot_orig_reg, host->k_hot, dp.hot_orig_reg);
    size_t l3_hdr_cnt = 0u, l3_fac_cnt = 0u;
    MUL_SZ(host->k_l3, 2u, l3_hdr_cnt);
    MUL_SZ(host->hot_n_l3_facets, (size_t)host->p + 1u, l3_fac_cnt);
    UP(host->hot_l3_hdr, l3_hdr_cnt, dp.hot_l3_hdr);
    UP(host->hot_l3_facets_f32, l3_fac_cnt, dp.hot_l3_facets_f32);
    if (k_warm > 0u) {
        if (host->hot_warm_compact6 != 0u) {
            UP(reinterpret_cast<const GpuWarmHdr6*>(host->hot_warm_hdr6), k_warm, dp.hot_warm_hdr6);
            UP(reinterpret_cast<const GpuWarmFacet16*>(host->hot_warm_facets16), host->hot_n_warm_facets, dp.hot_warm_facets16);
        } else {
            size_t wc_cnt = 0u, wh_cnt = 0u, wa_cnt = 0u;
            MUL_SZ(k_warm, host->p, wc_cnt);
            MUL_SZ(k_warm, 2u, wh_cnt);
            MUL_SZ(host->hot_n_warm_facets, host->p, wa_cnt);
            UP(host->hot_warm_wc_gen, wc_cnt, dp.hot_warm_wc_gen);
            UP(host->hot_warm_hdr_gen, wh_cnt, dp.hot_warm_hdr_gen);
            UP(host->hot_warm_neg_b_gen, host->hot_n_warm_facets, dp.hot_warm_neg_b_gen);
            UP(host->hot_warm_a_i16_gen, wa_cnt, dp.hot_warm_a_i16_gen);
        }
    }
    if (host->hot_law_mode == 0u) {
        size_t hl_cnt = 0u;
        MUL_SZ(host->k_hot, law_stride, hl_cnt);
        UP(host->hot_laws_f64, hl_cnt, dp.hot_laws_f64);
    } else {
        size_t rl_cnt = 0u, rc_cnt = 0u;
        MUL_SZ(host->r1_n_roots, law_stride, rl_cnt);
        MUL_SZ(host->r1_n_children, host->r1_child_stride, rc_cnt);
        UP(host->r1_reg_meta, host->k_hot, dp.r1_reg_meta);
        UP(host->r1_root_laws_f64, rl_cnt, dp.r1_root_laws_f64);
        UP(host->r1_child_parent, host->r1_n_children, dp.r1_child_parent);
        UP(host->r1_child_data_f64, rc_cnt, dp.r1_child_data_f64);
    }

    // ColdHrepI8 + packed uint2 li_meta + 1-table uint2 orig_warm_meta
    if (host->n_regions > 0u) {
        if (host->li_hot_or_nf == nullptr || host->li_cold_off == nullptr) {
            empqp_cuda_pareto_destroy(tbl);
            return static_cast<int32_t>(cudaErrorInvalidValue);
        }
        std::vector<uint2> li_meta_host(host->n_regions);
        for (uint32_t li = 0u; li < host->n_regions; ++li) {
            li_meta_host[li] = make_uint2(host->li_hot_or_nf[li], host->li_cold_off[li]);
        }
        UP(li_meta_host.data(), host->n_regions, dp.li_meta);

        if (host->orig_to_li != nullptr) {
            std::vector<uint2> orig_warm_host(host->n_regions);
            for (uint32_t r = 0u; r < host->n_regions; ++r) {
                uint32_t li = host->orig_to_li[r];
                if (li >= host->n_regions) {
                    orig_warm_host[r] = make_uint2(0x7FFFFFFFu, 0u);
                } else {
                    uint32_t hn = host->li_hot_or_nf[li];
                    if ((hn & 0x80000000u) != 0u) {
                        // Hot: .x = 0x80000000 | hslot, .y = li (used if sc==2)
                        orig_warm_host[r] = make_uint2(hn, li);
                    } else {
                        uint32_t foff = host->li_cold_off[li];
                        uint32_t packed = (foff < (1u << 25) && hn < 128u) ? ((foff << 7) | hn) : 0xFFFFFFFFu;
                        orig_warm_host[r] = make_uint2(li, packed);
                    }
                }
            }
            UP(orig_warm_host.data(), host->n_regions, dp.orig_warm_meta);
        }
    }
    if (host->cold_enabled != 0u) {
        size_t cc_cnt = 0u;
        MUL_SZ(host->cold_n_chunks, host->p, cc_cnt);
        UP(host->cold_chunk_centers, cc_cnt, dp.cold_chunk_centers);
        if (host->cold_compact6 != 0u) {
            UP(reinterpret_cast<const GpuColdFacet8*>(host->cold_facets8), host->cold_n_facets, dp.cold_facets8);
        } else {
            size_t ca_cnt = 0u;
            MUL_SZ(host->cold_n_facets, host->p, ca_cnt);
            UP(host->cold_neg_b_f16_gen, host->cold_n_facets, dp.cold_neg_b_f16_gen);
            UP(host->cold_a_i8_gen, ca_cnt, dp.cold_a_i8_gen);
        }
    }

    // KdopBvh
    size_t dt_cnt = 0u, nb_cnt = 0u;
    MUL_SZ(host->p, host->bvh_kp, dt_cnt);
    MUL_SZ(host->bvh_n_nodes, host->bvh_node_stride, nb_cnt);
    UP(host->bvh_d_t_f64, dt_cnt, dp.bvh_d_t_f64);
    UP(host->bvh_global_lo_pad, host->bvh_kp, dp.bvh_global_lo_pad);
    UP(host->bvh_q_scale_pad, host->bvh_kp, dp.bvh_q_scale_pad);
    UP(host->bvh_node_buf, nb_cnt, dp.bvh_node_buf);
    if (host->bvh_leaf_filter == 1u) {
        size_t li16_tmp = 0u, li16_cnt = 0u;
        MUL_SZ(host->n_regions, 2u, li16_tmp);
        MUL_SZ(li16_tmp, host->bvh_leaf_kp, li16_cnt);
        UP(host->bvh_leaf_i16_bounds, li16_cnt, dp.bvh_leaf_i16_bounds);
    } else if (host->bvh_leaf_filter == 2u) {
        size_t lu8_tmp = 0u, lu8_cnt = 0u;
        MUL_SZ(host->n_regions, 2u, lu8_tmp);
        MUL_SZ(lu8_tmp, host->bvh_leaf_kp, lu8_cnt);
        UP(reinterpret_cast<const GpuLeafMetaU8*>(host->bvh_leaf_meta_u8), host->bvh_n_u8_leaves, dp.bvh_leaf_meta_u8);
        UP(host->bvh_leaf_plo_pinv, host->bvh_leaf_plo_pinv_len, dp.bvh_leaf_plo_pinv);
        UP(host->bvh_leaf_u8_bounds, lu8_cnt, dp.bvh_leaf_u8_bounds);
    }
    UP(host->bvh_leaf_orig_reg, host->n_regions, dp.bvh_leaf_orig_reg);

    // Active Sets
    if (host->as_mode == 0u) {
        UP(host->leaf_mask64, host->n_regions, dp.leaf_mask64);
    } else if (host->as_mode == 1u) {
        size_t m128_cnt = 0u;
        MUL_SZ(host->n_regions, 2u, m128_cnt);
        UP(host->leaf_mask128, m128_cnt, dp.leaf_mask128);
    } else if (host->as_mode == 2u) {
        UP(host->leaf_as_off, (size_t)host->n_regions + 1u, dp.leaf_as_off);
        UP(host->leaf_as_u8, host->leaf_as_n_idx, dp.leaf_as_u8);
    } else {
        UP(host->leaf_as_off, (size_t)host->n_regions + 1u, dp.leaf_as_off);
        UP(host->leaf_as_u32, host->leaf_as_n_idx, dp.leaf_as_u32);
    }
    if (host->leaf_ldlt_banach_bf16 != nullptr && host->n_regions > 0u) {
        UP(host->leaf_ldlt_banach_bf16, host->n_regions, dp.ldlt_banach_bf16);
    }

    // SchurQpCore + LDP
    if (host->has_qp_core != 0u) {
        size_t nn = 0u, np = 0u, mn = 0u, mp_cnt = 0u, m_mp = 0u, p_mp = 0u;
        size_t eq_p = 0u, eq_m = 0u, m_nr = 0u, n_nr = 0u;
        MUL_SZ(host->n, host->n, nn);
        MUL_SZ(host->n, host->p, np);
        MUL_SZ(host->m, host->n, mn);
        MUL_SZ(host->m, host->p, mp_cnt);
        MUL_SZ(host->m, host->m_pad, m_mp);
        MUL_SZ(host->p, host->m_pad, p_mp);
        MUL_SZ(host->n_eq, host->p, eq_p);
        MUL_SZ(host->n_eq, host->m, eq_m);
        MUL_SZ(host->m, host->n_red, m_nr);
        MUL_SZ(host->n, host->n_red, n_nr);

        UP(host->H_f64, nn, dp.H_f64);
        UP(host->f0_f64, host->n, dp.f0_f64);
        UP(host->F_f64, np, dp.F_f64);
        UP(host->A_f64, mn, dp.A_f64);
        UP(host->b0_f64, host->m, dp.b0_f64);
        UP(host->B_f64, mp_cnt, dp.B_f64);
        UP(host->eq, host->n_eq, dp.eq);
        UP(host->is_eq, host->m, dp.is_eq);
        UP(host->M_f64, m_mp, dp.M_f64);
        UP(host->G_f64, mn, dp.G_f64);
        UP(host->xe0_f64, host->n, dp.xe0_f64);
        UP(host->Xe_f64, np, dp.Xe_f64);
        UP(host->ru0_f64, host->m_pad, dp.ru0_f64);
        UP(host->Ru_T_f64, p_mp, dp.Ru_T_f64);
        UP(host->lame0_f64, host->n_eq, dp.lame0_f64);
        UP(host->Lame_f64, eq_p, dp.Lame_f64);
        UP(host->Me_inv_AeHinvAT, eq_m, dp.Me_inv_AeHinvAT);
        UP(host->A_u_f64, m_nr, dp.A_u_f64);
        UP(host->w0_f64, host->m, dp.w0_f64);
        UP(host->W_th_f64, mp_cnt, dp.W_th_f64);
        UP(host->row_norm_f64, host->m, dp.row_norm_f64);
        UP(host->z_unc_c_f64, host->n, dp.z_unc_c_f64);
        UP(host->Z_unc_th_f64, np, dp.Z_unc_th_f64);
        UP(host->T_u_f64, n_nr, dp.T_u_f64);
        if (host->m > 0u && host->m <= 128u && host->m_pad <= 128u
            && host->M_f32 != nullptr && host->ru0_f32 != nullptr && host->Ru_T_f32 != nullptr
            && host->M_f64 != nullptr && host->ru0_f64 != nullptr && host->Ru_T_f64 != nullptr) {
            bool f32_match = true;
            for (size_t idx = 0u; idx < m_mp && f32_match; ++idx) {
                float exp_v = (float)host->M_f64[idx];
                if (!std::isfinite(exp_v) || std::fabs(exp_v) > 1e20f || host->M_f32[idx] != exp_v) {
                    f32_match = false;
                }
            }
            for (size_t idx = 0u; idx < (size_t)host->m_pad && f32_match; ++idx) {
                float exp_v = (float)host->ru0_f64[idx];
                if (!std::isfinite(exp_v) || std::fabs(exp_v) > 1e20f || host->ru0_f32[idx] != exp_v) {
                    f32_match = false;
                }
            }
            for (size_t idx = 0u; idx < p_mp && f32_match; ++idx) {
                float exp_v = (float)host->Ru_T_f64[idx];
                if (!std::isfinite(exp_v) || std::fabs(exp_v) > 1e20f || host->Ru_T_f32[idx] != exp_v) {
                    f32_match = false;
                }
            }
            if (f32_match) {
                UP(host->M_f32, m_mp, dp.M_f32);
                UP(host->ru0_f32, host->m_pad, dp.ru0_f32);
                UP(host->Ru_T_f32, p_mp, dp.Ru_T_f32);
            }
        }
    }

    // Exact H-rep Fallback (only when has_qp_core == 0)
    if (host->has_qp_core == 0u && host->has_exact_hrep != 0u) {
        size_t ea_cnt = 0u;
        MUL_SZ(host->exact_n_hs, host->p, ea_cnt);
        UP(host->exact_hs_offsets, (size_t)host->n_regions + 1u, dp.exact_hs_offsets);
        UP(host->exact_a_hat_f64, ea_cnt, dp.exact_a_hat_f64);
        UP(host->exact_b_hat_f64, host->exact_n_hs, dp.exact_b_hat_f64);
        if (host->exact_f_z_f64 != nullptr && host->exact_g_z_f64 != nullptr) {
            size_t gz_cnt = 0u, fz_cnt = 0u;
            MUL_SZ(host->n_regions, host->n, gz_cnt);
            MUL_SZ(gz_cnt, host->p, fz_cnt);
            UP(host->exact_f_z_f64, fz_cnt, dp.exact_f_z_f64);
            UP(host->exact_g_z_f64, gz_cnt, dp.exact_g_z_f64);
        }
    }

    // Upload device-resident DevParetoIdx descriptor (per-instance, zero file-scope __constant__).
    UP(&dp, 1u, tbl->d_dp_dev);

    #undef MUL_SZ
    #undef UP

    for (int i = 0; i < 8; ++i) {
        err = cudaEventCreate(&tbl->ev[i]);
        if (err != cudaSuccess) {
            empqp_cuda_pareto_destroy(tbl);
            return static_cast<int32_t>(err);
        }
    }

    *out_table = tbl;
    return 0;
}

void empqp_cuda_pareto_destroy(EmpqpCudaParetoTable* table) {
    if (table == nullptr) return;
    ScopedCudaDevice dev_guard;
    (void)dev_guard.init(table->device_id);
    if (table->dev_stream_in_flight) {
        if (table->has_last_dev_stream && table->last_dev_stream == nullptr) {
            (void)cudaStreamSynchronize(nullptr);
        } else {
            (void)cudaDeviceSynchronize();
        }
        table->dev_stream_in_flight = false;
    }
    table->dev_slot.destroy();
    for (int s = 0; s < kNumStreams; ++s) table->host_slots[s].destroy();
    for (int i = 0; i < 8; ++i) {
        if (table->ev[i] != nullptr) { cudaEventDestroy(table->ev[i]); table->ev[i] = nullptr; }
    }
    empqp_cuda_common::free_owned_dev_ptrs(table->owned_dev_ptrs);
    delete table;
}

uint64_t empqp_cuda_pareto_vram_bytes(const EmpqpCudaParetoTable* table) {
    return (table != nullptr) ? table->vram_bytes : 0u;
}

int32_t empqp_cuda_pareto_eval_device_f64(
    EmpqpCudaParetoTable* table,
    const double* d_theta,
    size_t n_batch,
    double* d_z_out,
    uint32_t* d_orig_region_opt,
    void* cuda_stream,
    EmpqpCudaParetoTiming* timing_out
) {
    return empqp_cuda_pareto_eval_device_warm_f64(
        table, d_theta, n_batch, nullptr, d_z_out, d_orig_region_opt, nullptr, cuda_stream, timing_out
    );
}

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
) {
    DevIoPtrs io{};
    io.th_f64   = d_theta;
    io.z_f64    = d_z_out;
    io.orig_reg = d_orig_region_opt;
    io.jac_f64  = d_jac_out_opt;
    return eval_device_warm_common(table, io, n_batch, d_prev_slot_opt, cuda_stream, timing_out);
}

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
) {
    DevIoPtrs io{};
    io.th_f32   = d_theta;
    io.z_f32    = d_z_out;
    io.orig_reg = d_orig_region_opt;
    io.jac_f32  = d_jac_out_opt;
    return eval_device_warm_common(table, io, n_batch, d_prev_slot_opt, cuda_stream, timing_out);
}

int32_t empqp_cuda_pareto_eval_host_f64(
    EmpqpCudaParetoTable* table,
    const double* h_theta,
    size_t n_batch,
    double* h_z_out,
    uint32_t* h_orig_region_opt,
    uint8_t* h_status_opt,
    uint32_t is_pinned_io,
    EmpqpCudaTiming* timing_out
) {
    return eval_host_4stream_common(
        table, h_theta, n_batch, nullptr, h_z_out, h_orig_region_opt, h_status_opt, nullptr,
        false, is_pinned_io != 0u, timing_out
    );
}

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
) {
    return eval_host_4stream_common(
        table, h_theta, n_batch, h_prev_slot_opt, h_z_out, h_orig_region_opt, h_status_opt, h_jac_out_opt,
        false, is_pinned_io != 0u, timing_out
    );
}

int32_t empqp_cuda_pareto_eval_host_f32_io(
    EmpqpCudaParetoTable* table,
    const float* h_theta,
    size_t n_batch,
    float* h_z_out,
    uint32_t* h_orig_region_opt,
    uint8_t* h_status_opt,
    uint32_t is_pinned_io,
    EmpqpCudaTiming* timing_out
) {
    return eval_host_4stream_common(
        table, h_theta, n_batch, nullptr, h_z_out, h_orig_region_opt, h_status_opt, nullptr,
        true, is_pinned_io != 0u, timing_out
    );
}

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
) {
    return eval_host_4stream_common(
        table, h_theta, n_batch, h_prev_slot_opt, h_z_out, h_orig_region_opt, h_status_opt, h_jac_out_opt,
        true, is_pinned_io != 0u, timing_out
    );
}

} /* extern "C" */
