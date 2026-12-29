#include "empqp_cuda_api.h"
#include "empqp_cuda_common.cuh"

#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <type_traits>
#include <vector>

namespace {

using namespace empqp_cuda_common;

constexpr uint32_t kBlockSize = 256u;
constexpr int kMaxBvhStack = 48;
constexpr int kMaxDynPStack = 64;

struct SmemOffsets {
    uint32_t center;
    uint32_t inv_scale;
    uint32_t bvh_bounds;
    uint32_t bvh_meta;
    uint32_t bvh_slabs;
    uint32_t reg_bounds;
    uint32_t reg_hs_start;
    uint32_t reg_hs_len_iso;
    uint32_t reg_orig_id;
    uint32_t halfspaces;
    uint32_t laws;
    uint32_t total_table_bytes;
};

struct KernelArgs {
    uint32_t n;
    uint32_t p;
    uint32_t n_regions;
    uint32_t n_bvh_nodes;
    uint32_t n_internal_nodes;
    uint32_t n_halfspaces;
    uint32_t has_primal_laws;
    uint32_t stage_theta;
    uint32_t stage_z;

    double tol_f64;
    double strict_cutoff_f64;
    float tol_f32;
    float screen_tol_f32;
    float strict_cutoff_f32;

    SmemOffsets off;

    /* Packed contiguous shared-memory blob (non-null in SMEM path) */
    const uint4* d_smem_blob;

    /* Global L2-resident table pointers */
    const double* d_center_f64;
    const double* d_inv_scale_f64;
    const float* d_center_f32;
    const float* d_inv_scale_f32;

    const uint2* d_bvh_meta;
    const uint32_t* d_reg_hs_start;
    const uint32_t* d_reg_hs_len_iso;
    const uint32_t* d_reg_orig_id;

    const float2* d_bvh_bounds_f32;
    const float* d_bvh_slabs_f32;
    const float2* d_reg_bounds_f32;
    const float* d_halfspaces_f32;
    const float* d_laws_f32;

    const double2* d_bvh_bounds_f64;
    const double* d_bvh_slabs_f64;
    const double2* d_reg_bounds_f64;
    const double* d_halfspaces_f64;
    const double* d_laws_f64;
};

/* Device math helpers */
__device__ __forceinline__ float fma_t(float a, float b, float c) { return fmaf(a, b, c); }
__device__ __forceinline__ double fma_t(double a, double b, double c) { return fma(a, b, c); }

__device__ __forceinline__ float fabs_t(float a) { return fabsf(a); }
__device__ __forceinline__ double fabs_t(double a) { return fabs(a); }

__device__ __forceinline__ bool isfinite_t(float a) { return isfinite(a); }
__device__ __forceinline__ bool isfinite_t(double a) { return isfinite(a); }

template <bool IS_SMEM, typename T>
__device__ __forceinline__ T rd_val(const T* ptr) {
    if constexpr (IS_SMEM) {
        return *ptr;
    } else {
        return __ldg(ptr);
    }
}

template <typename T>
struct BoundsVec2;
template <>
struct BoundsVec2<float> {
    using Type = float2;
};
template <>
struct BoundsVec2<double> {
    using Type = double2;
};

template <bool IS_SMEM, typename BvhT, int P_STATIC>
__device__ __forceinline__ bool aabb_contains(
    const typename BoundsVec2<BvhT>::Type* __restrict__ bounds,
    uint32_t idx,
    const BvhT* __restrict__ u,
    uint32_t p_dyn
) {
    const uint32_t P = (P_STATIC > 0) ? static_cast<uint32_t>(P_STATIC) : p_dyn;
    const auto* row = bounds + static_cast<size_t>(idx) * P;
    if constexpr (P_STATIC > 0) {
#pragma unroll
        for (int j = 0; j < P_STATIC; ++j) {
            const auto lh = rd_val<IS_SMEM>(row + j);
            const BvhT uj = u[j];
            if (!(uj >= lh.x && uj <= lh.y)) {
                return false;
            }
        }
    } else {
        for (uint32_t j = 0; j < P; ++j) {
            const auto lh = rd_val<IS_SMEM>(row + j);
            const BvhT uj = u[j];
            if (!(uj >= lh.x && uj <= lh.y)) {
                return false;
            }
        }
    }
    return true;
}

template <bool IS_SMEM, typename BvhT, typename IO_T>
__device__ __forceinline__ bool aabb_contains_global_theta(
    const typename BoundsVec2<BvhT>::Type* __restrict__ bounds,
    uint32_t idx,
    const IO_T* __restrict__ theta_row,
    const IO_T* __restrict__ center,
    const IO_T* __restrict__ inv_scale,
    uint32_t p_dyn
) {
    const auto* row = bounds + static_cast<size_t>(idx) * p_dyn;
    for (uint32_t j = 0; j < p_dyn; ++j) {
        const auto lh = rd_val<IS_SMEM>(row + j);
        const BvhT uj = static_cast<BvhT>(
            (theta_row[j] - rd_val<IS_SMEM>(center + j)) * rd_val<IS_SMEM>(inv_scale + j)
        );
        if (!(uj >= lh.x && uj <= lh.y)) {
            return false;
        }
    }
    return true;
}

template <bool IS_SMEM, typename BvhT, int P_STATIC>
__device__ __forceinline__ BvhT slab_project_u(
    const BvhT* __restrict__ slab_row,
    const BvhT* __restrict__ u,
    uint32_t p_dyn
) {
    BvhT proj = static_cast<BvhT>(0.0);
    if constexpr (P_STATIC > 0) {
#pragma unroll
        for (int j = 0; j < P_STATIC; ++j) {
            proj = fma_t(rd_val<IS_SMEM>(slab_row + j), u[j], proj);
        }
    } else {
        for (uint32_t j = 0; j < p_dyn; ++j) {
            proj = fma_t(rd_val<IS_SMEM>(slab_row + j), u[j], proj);
        }
    }
    return proj;
}

template <bool IS_SMEM, typename BvhT, typename IO_T>
__device__ __forceinline__ BvhT slab_project_global_theta(
    const BvhT* __restrict__ slab_row,
    const IO_T* __restrict__ theta_row,
    const IO_T* __restrict__ center,
    const IO_T* __restrict__ inv_scale,
    uint32_t p_dyn
) {
    BvhT proj = static_cast<BvhT>(0.0);
    for (uint32_t j = 0; j < p_dyn; ++j) {
        const BvhT uj = static_cast<BvhT>(
            (theta_row[j] - rd_val<IS_SMEM>(center + j)) * rd_val<IS_SMEM>(inv_scale + j)
        );
        proj = fma_t(rd_val<IS_SMEM>(slab_row + j), uj, proj);
    }
    return proj;
}

template <bool IS_SMEM, typename HsT, int P_STATIC>
__device__ __forceinline__ bool eval_halfspaces_u(
    const HsT* __restrict__ halfspaces,
    uint32_t hs_start,
    uint32_t hs_len,
    const HsT* __restrict__ u,
    uint32_t p_dyn,
    HsT cutoff,
    HsT* __restrict__ out_max_v
) {
    if (hs_len == 0u) {
        *out_max_v = static_cast<HsT>(0.0);
        return (static_cast<HsT>(0.0) <= cutoff);
    }
    const uint32_t P = (P_STATIC > 0) ? static_cast<uint32_t>(P_STATIC) : p_dyn;
    const uint32_t stride = P + 1u;
    HsT max_v = -static_cast<HsT>(INFINITY);
    for (uint32_t h = 0; h < hs_len; ++h) {
        const HsT* row = halfspaces + static_cast<size_t>(hs_start + h) * stride;
        HsT dot = static_cast<HsT>(0.0);
        if constexpr (P_STATIC > 0) {
#pragma unroll
            for (int j = 0; j < P_STATIC; ++j) {
                dot = fma_t(rd_val<IS_SMEM>(row + j), u[j], dot);
            }
        } else {
            for (uint32_t j = 0; j < P; ++j) {
                dot = fma_t(rd_val<IS_SMEM>(row + j), u[j], dot);
            }
        }
        const HsT v = dot - rd_val<IS_SMEM>(row + P);
        if (!(v <= cutoff)) {
            return false;
        }
        if (v > max_v) {
            max_v = v;
        }
    }
    *out_max_v = max_v;
    return true;
}

template <bool IS_SMEM, typename HsT, typename IO_T>
__device__ __forceinline__ bool eval_halfspaces_global_theta(
    const HsT* __restrict__ halfspaces,
    uint32_t hs_start,
    uint32_t hs_len,
    const IO_T* __restrict__ theta_row,
    const IO_T* __restrict__ center,
    const IO_T* __restrict__ inv_scale,
    uint32_t p_dyn,
    HsT cutoff,
    HsT* __restrict__ out_max_v
) {
    if (hs_len == 0u) {
        *out_max_v = static_cast<HsT>(0.0);
        return (static_cast<HsT>(0.0) <= cutoff);
    }
    const uint32_t stride = p_dyn + 1u;
    HsT max_v = -static_cast<HsT>(INFINITY);
    for (uint32_t h = 0; h < hs_len; ++h) {
        const HsT* row = halfspaces + static_cast<size_t>(hs_start + h) * stride;
        HsT dot = static_cast<HsT>(0.0);
        for (uint32_t j = 0; j < p_dyn; ++j) {
            const HsT uj = static_cast<HsT>(
                (theta_row[j] - rd_val<IS_SMEM>(center + j)) * rd_val<IS_SMEM>(inv_scale + j)
            );
            dot = fma_t(rd_val<IS_SMEM>(row + j), uj, dot);
        }
        const HsT v = dot - rd_val<IS_SMEM>(row + p_dyn);
        if (!(v <= cutoff)) {
            return false;
        }
        if (v > max_v) {
            max_v = v;
        }
    }
    *out_max_v = max_v;
    return true;
}

/* =========================================================================
 * Unified Templated Evaluation Kernel (Path 1 SMEM + Path 2 Global/L2)
 *   Oblique-Slab BIH internal nodes + LP-tightened leaf AABBs + Halfspaces
 *   MODE == 0: Pure FP32 (IO_T = float)
 *   MODE == 1: Pure FP64 (IO_T = double)
 *   MODE == 2: Mixed Certified (IO_T = double, FP32 BVH/screen + FP64 verify/law)
 * ========================================================================= */
template <int MODE, bool USE_SMEM, int P_STATIC>
__global__ void __launch_bounds__(kBlockSize) kernel_eval_batch(
    KernelArgs args,
    const typename std::conditional<MODE == 0, float, double>::type* __restrict__ d_theta,
    size_t n_batch,
    typename std::conditional<MODE == 0, float, double>::type* __restrict__ d_z_out,
    uint32_t* __restrict__ d_region_ids,
    uint8_t* __restrict__ d_status,
    typename std::conditional<MODE == 0, float, double>::type* __restrict__ d_fz_out
) {
    using IO_T = typename std::conditional<MODE == 0, float, double>::type;
    using BvhT = typename std::conditional<MODE == 1, double, float>::type;
    using BvhVec2 = typename BoundsVec2<BvhT>::Type;

    extern __shared__ uint4 smem_raw[];
    uint8_t* smem_bytes = reinterpret_cast<uint8_t*>(smem_raw);

    /* Path 1: Burst-load entire packed explicit table into __shared__ ONCE per block */
    if constexpr (USE_SMEM) {
        const uint4* __restrict__ src = args.d_smem_blob;
        const uint32_t n_vec = args.off.total_table_bytes >> 4;
        for (uint32_t idx = threadIdx.x; idx < n_vec; idx += blockDim.x) {
            smem_raw[idx] = src[idx];
        }
        __syncthreads();
    }

    const IO_T* center_io = nullptr;
    const IO_T* inv_scale_io = nullptr;
    const BvhVec2* bvh_bounds = nullptr;
    const uint2* bvh_meta = nullptr;
    const BvhT* bvh_slabs = nullptr;
    const BvhVec2* reg_bounds = nullptr;
    const uint32_t* reg_hs_start = nullptr;
    const uint32_t* reg_hs_len_iso = nullptr;
    const uint32_t* reg_orig_id = nullptr;
    const BvhT* halfspaces_search = nullptr;
    const IO_T* laws_io = nullptr;

    if constexpr (USE_SMEM) {
        center_io = reinterpret_cast<const IO_T*>(smem_bytes + args.off.center);
        inv_scale_io = reinterpret_cast<const IO_T*>(smem_bytes + args.off.inv_scale);
        bvh_bounds = reinterpret_cast<const BvhVec2*>(smem_bytes + args.off.bvh_bounds);
        bvh_meta = reinterpret_cast<const uint2*>(smem_bytes + args.off.bvh_meta);
        bvh_slabs = reinterpret_cast<const BvhT*>(smem_bytes + args.off.bvh_slabs);
        reg_bounds = reinterpret_cast<const BvhVec2*>(smem_bytes + args.off.reg_bounds);
        reg_hs_start = reinterpret_cast<const uint32_t*>(smem_bytes + args.off.reg_hs_start);
        reg_hs_len_iso = reinterpret_cast<const uint32_t*>(smem_bytes + args.off.reg_hs_len_iso);
        reg_orig_id = reinterpret_cast<const uint32_t*>(smem_bytes + args.off.reg_orig_id);
        halfspaces_search = reinterpret_cast<const BvhT*>(smem_bytes + args.off.halfspaces);
        if constexpr (MODE == 2) {
            laws_io = args.d_laws_f64;
        } else {
            laws_io = reinterpret_cast<const IO_T*>(smem_bytes + args.off.laws);
        }
    } else {
        if constexpr (MODE == 0) {
            center_io = args.d_center_f32;
            inv_scale_io = args.d_inv_scale_f32;
            bvh_bounds = args.d_bvh_bounds_f32;
            bvh_slabs = args.d_bvh_slabs_f32;
            reg_bounds = args.d_reg_bounds_f32;
            halfspaces_search = args.d_halfspaces_f32;
            laws_io = args.d_laws_f32;
        } else if constexpr (MODE == 1) {
            center_io = args.d_center_f64;
            inv_scale_io = args.d_inv_scale_f64;
            bvh_bounds = args.d_bvh_bounds_f64;
            bvh_slabs = args.d_bvh_slabs_f64;
            reg_bounds = args.d_reg_bounds_f64;
            halfspaces_search = args.d_halfspaces_f64;
            laws_io = args.d_laws_f64;
        } else {
            center_io = args.d_center_f64;
            inv_scale_io = args.d_inv_scale_f64;
            bvh_bounds = args.d_bvh_bounds_f32;
            bvh_slabs = args.d_bvh_slabs_f32;
            reg_bounds = args.d_reg_bounds_f32;
            halfspaces_search = args.d_halfspaces_f32;
            laws_io = args.d_laws_f64;
        }
        bvh_meta = args.d_bvh_meta;
        reg_hs_start = args.d_reg_hs_start;
        reg_hs_len_iso = args.d_reg_hs_len_iso;
        reg_orig_id = args.d_reg_orig_id;
    }

    IO_T* s_io = reinterpret_cast<IO_T*>(
        smem_bytes + (USE_SMEM ? static_cast<size_t>(args.off.total_table_bytes) : static_cast<size_t>(0))
    );

    const uint32_t P = (P_STATIC > 0) ? static_cast<uint32_t>(P_STATIC) : args.p;
    const uint32_t N = args.n;
    const uint32_t slab_stride = P + 4u;
    const bool stage_theta = (args.stage_theta != 0u);
    const bool stage_z = (args.stage_z != 0u);
    const bool has_laws = (args.has_primal_laws != 0u);
    const IO_T tie_eps = (MODE == 0) ? static_cast<IO_T>(1.0e-6f) : static_cast<IO_T>(1.0e-14);
    const IO_T tol_eval = (MODE == 0) ? static_cast<IO_T>(args.tol_f32) : static_cast<IO_T>(args.tol_f64);
    const IO_T strict_cutoff =
        (MODE == 0) ? static_cast<IO_T>(args.strict_cutoff_f32) : static_cast<IO_T>(args.strict_cutoff_f64);

    const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t tile_base = static_cast<size_t>(blockIdx.x) * blockDim.x;
         tile_base < n_batch;
         tile_base += grid_stride) {
        const size_t rem = n_batch - tile_base;
        const uint32_t tile_n = (rem < static_cast<size_t>(blockDim.x))
                                    ? static_cast<uint32_t>(rem)
                                    : static_cast<uint32_t>(blockDim.x);

        /* Step 1: Coalesced cooperative load of tile's theta into shared staging */
        if (stage_theta) {
            const size_t total_elems = static_cast<size_t>(tile_n) * P;
            const IO_T* src = d_theta + tile_base * P;
            for (size_t i = threadIdx.x; i < total_elems; i += blockDim.x) {
                s_io[i] = src[i];
            }
            __syncthreads();
        }

        const bool active = (threadIdx.x < tile_n);
        const size_t q = tile_base + threadIdx.x;

        /* Step 2: Load normalized u coordinates into registers (or L1 local) */
        constexpr int U_CAP = (P_STATIC > 0) ? P_STATIC : kMaxDynPStack;
        constexpr int U_BVH_CAP = (MODE == 2) ? U_CAP : 1;
        IO_T u_io[U_CAP];
        BvhT u_bvh_mixed[U_BVH_CAP];
        const BvhT* u_bvh =
            (MODE == 2) ? u_bvh_mixed : reinterpret_cast<const BvhT*>(u_io);
        bool finite_ok = true;
        const bool use_u_buf = (P_STATIC > 0) || (P <= static_cast<uint32_t>(kMaxDynPStack));
        const IO_T* th_src = stage_theta ? (s_io + static_cast<size_t>(threadIdx.x) * P)
                                         : (d_theta + q * P);

        if (active) {
            if constexpr (P_STATIC > 0) {
#pragma unroll
                for (int j = 0; j < P_STATIC; ++j) {
                    const IO_T tj = th_src[j];
                    if (!isfinite_t(tj)) {
                        finite_ok = false;
                    }
                    const IO_T uj = (tj - rd_val<USE_SMEM>(center_io + j)) *
                                    rd_val<USE_SMEM>(inv_scale_io + j);
                    if (!isfinite_t(uj)) {
                        finite_ok = false;
                    }
                    u_io[j] = uj;
                    if constexpr (MODE == 2) {
                        const BvhT ub = static_cast<BvhT>(uj);
                        if (!isfinite_t(ub)) {
                            finite_ok = false;
                        }
                        u_bvh_mixed[j] = ub;
                    }
                }
            } else if (use_u_buf) {
                for (uint32_t j = 0; j < P; ++j) {
                    const IO_T tj = th_src[j];
                    if (!isfinite_t(tj)) {
                        finite_ok = false;
                    }
                    const IO_T uj = (tj - rd_val<USE_SMEM>(center_io + j)) *
                                    rd_val<USE_SMEM>(inv_scale_io + j);
                    if (!isfinite_t(uj)) {
                        finite_ok = false;
                    }
                    u_io[j] = uj;
                    if constexpr (MODE == 2) {
                        const BvhT ub = static_cast<BvhT>(uj);
                        if (!isfinite_t(ub)) {
                            finite_ok = false;
                        }
                        u_bvh_mixed[j] = ub;
                    }
                }
            } else {
                for (uint32_t j = 0; j < P; ++j) {
                    const IO_T tj = th_src[j];
                    if (!isfinite_t(tj)) {
                        finite_ok = false;
                        break;
                    }
                    const IO_T uj = (tj - rd_val<USE_SMEM>(center_io + j)) *
                                    rd_val<USE_SMEM>(inv_scale_io + j);
                    if (!isfinite_t(uj)) {
                        finite_ok = false;
                        break;
                    }
                    if constexpr (MODE == 2) {
                        if (!isfinite_t(static_cast<BvhT>(uj))) {
                            finite_ok = false;
                            break;
                        }
                    }
                }
            }
        }

        if (stage_theta && stage_z) {
            __syncthreads();
        }

        /* Step 3: Iterative Oblique-Slab BIH + Tightened Leaf AABB + Halfspaces */
        uint32_t best_r = EMPQP_REGION_NONE;
        uint32_t best_orig_id = EMPQP_REGION_NONE;
        IO_T best_viol = static_cast<IO_T>(INFINITY);

        if (active && finite_ok && args.n_bvh_nodes > 0u) {
            const bool root_hit = use_u_buf
                ? aabb_contains<USE_SMEM, BvhT, P_STATIC>(bvh_bounds, 0u, u_bvh, P)
                : aabb_contains_global_theta<USE_SMEM, BvhT, IO_T>(
                      bvh_bounds, 0u, th_src, center_io, inv_scale_io, P
                  );

            if (root_hit) {
                uint32_t stack[kMaxBvhStack];
                int sp = 0;
                uint32_t ni = 0u;
                bool found_unique = false;

                while (!found_unique) {
                    const uint2 meta = rd_val<USE_SMEM>(bvh_meta + ni);
                    if (meta.y & EMPQP_BVH_LEAF_BIT) {
                        const uint32_t r_start = meta.x;
                        const uint32_t r_count = meta.y & (~EMPQP_BVH_LEAF_BIT);
                        for (uint32_t k = 0; k < r_count; ++k) {
                            const uint32_t r = r_start + k;
                            const bool reg_hit = use_u_buf
                                ? aabb_contains<USE_SMEM, BvhT, P_STATIC>(reg_bounds, r, u_bvh, P)
                                : aabb_contains_global_theta<USE_SMEM, BvhT, IO_T>(
                                      reg_bounds, r, th_src, center_io, inv_scale_io, P
                                  );
                            if (!reg_hit) {
                                continue;
                            }

                            const uint32_t hs_start = rd_val<USE_SMEM>(reg_hs_start + r);
                            const uint32_t hs_len_iso = rd_val<USE_SMEM>(reg_hs_len_iso + r);
                            const uint32_t hs_len = hs_len_iso & (~EMPQP_REG_ISOLATED_BIT);
                            const bool is_iso = (hs_len_iso & EMPQP_REG_ISOLATED_BIT) != 0u;

                            IO_T viol = static_cast<IO_T>(INFINITY);
                            bool feas = false;

                            if constexpr (MODE == 2) {
                                float screen_v = 0.0f;
                                const bool pass_screen = use_u_buf
                                    ? eval_halfspaces_u<USE_SMEM, float, P_STATIC>(
                                          halfspaces_search,
                                          hs_start,
                                          hs_len,
                                          u_bvh,
                                          P,
                                          args.screen_tol_f32,
                                          &screen_v
                                      )
                                    : eval_halfspaces_global_theta<USE_SMEM, float, double>(
                                          halfspaces_search,
                                          hs_start,
                                          hs_len,
                                          th_src,
                                          center_io,
                                          inv_scale_io,
                                          P,
                                          args.screen_tol_f32,
                                          &screen_v
                                      );
                                if (pass_screen) {
                                    feas = use_u_buf
                                        ? eval_halfspaces_u<false, double, P_STATIC>(
                                              args.d_halfspaces_f64,
                                              hs_start,
                                              hs_len,
                                              u_io,
                                              P,
                                              args.tol_f64,
                                              &viol
                                          )
                                        : eval_halfspaces_global_theta<false, double, double>(
                                              args.d_halfspaces_f64,
                                              hs_start,
                                              hs_len,
                                              th_src,
                                              args.d_center_f64,
                                              args.d_inv_scale_f64,
                                              P,
                                              args.tol_f64,
                                              &viol
                                          );
                                }
                            } else {
                                feas = use_u_buf
                                    ? eval_halfspaces_u<USE_SMEM, IO_T, P_STATIC>(
                                          halfspaces_search,
                                          hs_start,
                                          hs_len,
                                          u_io,
                                          P,
                                          tol_eval,
                                          &viol
                                      )
                                    : eval_halfspaces_global_theta<USE_SMEM, IO_T, IO_T>(
                                          halfspaces_search,
                                          hs_start,
                                          hs_len,
                                          th_src,
                                          center_io,
                                          inv_scale_io,
                                          P,
                                          tol_eval,
                                          &viol
                                      );
                            }

                            if (!feas) {
                                continue;
                            }

                            const uint32_t orig_id = rd_val<USE_SMEM>(reg_orig_id + r);
                            const bool better = (best_r == EMPQP_REGION_NONE) ||
                                                (viol < best_viol - tie_eps) ||
                                                (fabs_t(viol - best_viol) <= tie_eps &&
                                                 orig_id < best_orig_id);
                            if (better) {
                                best_r = r;
                                best_orig_id = orig_id;
                                best_viol = viol;
                                if (is_iso && viol < strict_cutoff) {
                                    found_unique = true;
                                    break;
                                }
                            }
                        }

                        if (found_unique || sp == 0) {
                            break;
                        }
                        ni = stack[--sp];
                    } else {
                        /* Internal node: single oblique separating slab test [w, l_min, l_max, r_min, r_max] */
                        const uint32_t left = meta.x;
                        const uint32_t right = meta.y;
                        const BvhT* slab = bvh_slabs + static_cast<size_t>(ni) * slab_stride;
                        const BvhT proj = use_u_buf
                            ? slab_project_u<USE_SMEM, BvhT, P_STATIC>(slab, u_bvh, P)
                            : slab_project_global_theta<USE_SMEM, BvhT, IO_T>(
                                  slab, th_src, center_io, inv_scale_io, P
                              );
                        const BvhT l_min = rd_val<USE_SMEM>(slab + P);
                        const BvhT l_max = rd_val<USE_SMEM>(slab + P + 1u);
                        const BvhT r_min = rd_val<USE_SMEM>(slab + P + 2u);
                        const BvhT r_max = rd_val<USE_SMEM>(slab + P + 3u);

                        bool hit_l = (proj >= l_min && proj <= l_max);
                        bool hit_r =
                            (right != EMPQP_BVH_CHILD_NONE) && (proj >= r_min && proj <= r_max);

                        /* Also prune surviving children on ALL p LP-tightened AABB dimensions */
                        if (hit_l) {
                            hit_l = use_u_buf
                                ? aabb_contains<USE_SMEM, BvhT, P_STATIC>(bvh_bounds, left, u_bvh, P)
                                : aabb_contains_global_theta<USE_SMEM, BvhT, IO_T>(
                                      bvh_bounds, left, th_src, center_io, inv_scale_io, P
                                  );
                        }
                        if (hit_r) {
                            hit_r = use_u_buf
                                ? aabb_contains<USE_SMEM, BvhT, P_STATIC>(bvh_bounds, right, u_bvh, P)
                                : aabb_contains_global_theta<USE_SMEM, BvhT, IO_T>(
                                      bvh_bounds, right, th_src, center_io, inv_scale_io, P
                                  );
                        }

                        if (hit_l && hit_r) {
                            const BvhT mid = static_cast<BvhT>(0.5) * (l_max + r_min);
                            if (proj <= mid) {
                                if (sp < kMaxBvhStack) {
                                    stack[sp++] = right;
                                }
                                ni = left;
                            } else {
                                if (sp < kMaxBvhStack) {
                                    stack[sp++] = left;
                                }
                                ni = right;
                            }
                        } else if (hit_l) {
                            ni = left;
                        } else if (hit_r) {
                            ni = right;
                        } else {
                            if (sp == 0) {
                                break;
                            }
                            ni = stack[--sp];
                        }
                    }
                }
            }
        }

        /* Step 4: Evaluate Affine Law z_star(theta) + Optional Jacobian F_z = dz_star / dtheta */
        if (active) {
            IO_T* z_dst = stage_z ? (s_io + static_cast<size_t>(threadIdx.x) * N)
                                  : (d_z_out + q * N);
            constexpr bool LAWS_IN_SMEM = USE_SMEM && (MODE != 2);

            if (best_r != EMPQP_REGION_NONE) {
                if (has_laws) {
                    const uint32_t row_stride = P + 1u;
                    const size_t reg_base = static_cast<size_t>(best_r) * N * row_stride;
                    for (uint32_t i = 0; i < N; ++i) {
                        const IO_T* lrow = laws_io + reg_base + static_cast<size_t>(i) * row_stride;
                        IO_T acc = rd_val<LAWS_IN_SMEM>(lrow);
                        if constexpr (P_STATIC > 0) {
#pragma unroll
                            for (int j = 0; j < P_STATIC; ++j) {
                                acc = fma_t(rd_val<LAWS_IN_SMEM>(lrow + 1 + j), u_io[j], acc);
                            }
                        } else if (use_u_buf) {
                            for (uint32_t j = 0; j < P; ++j) {
                                acc = fma_t(rd_val<LAWS_IN_SMEM>(lrow + 1 + j), u_io[j], acc);
                            }
                        } else {
                            for (uint32_t j = 0; j < P; ++j) {
                                const IO_T uj = (th_src[j] - rd_val<USE_SMEM>(center_io + j)) *
                                                rd_val<USE_SMEM>(inv_scale_io + j);
                                acc = fma_t(rd_val<LAWS_IN_SMEM>(lrow + 1 + j), uj, acc);
                            }
                        }
                        z_dst[i] = acc;
                    }

                    if (d_fz_out != nullptr) {
                        IO_T* fz_dst = d_fz_out + q * static_cast<size_t>(N) * P;
                        for (uint32_t i = 0; i < N; ++i) {
                            const IO_T* lrow =
                                laws_io + reg_base + static_cast<size_t>(i) * row_stride;
                            if constexpr (P_STATIC > 0) {
#pragma unroll
                                for (int j = 0; j < P_STATIC; ++j) {
                                    fz_dst[static_cast<size_t>(i) * P_STATIC + j] =
                                        rd_val<LAWS_IN_SMEM>(lrow + 1 + j) *
                                        rd_val<USE_SMEM>(inv_scale_io + j);
                                }
                            } else {
                                for (uint32_t j = 0; j < P; ++j) {
                                    fz_dst[static_cast<size_t>(i) * P + j] =
                                        rd_val<LAWS_IN_SMEM>(lrow + 1 + j) *
                                        rd_val<USE_SMEM>(inv_scale_io + j);
                                }
                            }
                        }
                    }
                } else {
                    for (uint32_t i = 0; i < N; ++i) {
                        z_dst[i] = static_cast<IO_T>(0.0);
                    }
                    if (d_fz_out != nullptr) {
                        IO_T* fz_dst = d_fz_out + q * static_cast<size_t>(N) * P;
                        const size_t np = static_cast<size_t>(N) * P;
                        for (size_t k = 0; k < np; ++k) {
                            fz_dst[k] = static_cast<IO_T>(0.0);
                        }
                    }
                }

                if (d_region_ids != nullptr) {
                    d_region_ids[q] = best_orig_id;
                }
                if (d_status != nullptr) {
                    d_status[q] = EMPQP_STATUS_HIT_EXPLICIT;
                }
            } else {
                for (uint32_t i = 0; i < N; ++i) {
                    z_dst[i] = static_cast<IO_T>(0.0);
                }
                if (d_fz_out != nullptr) {
                    IO_T* fz_dst = d_fz_out + q * static_cast<size_t>(N) * P;
                    const size_t np = static_cast<size_t>(N) * P;
                    for (size_t k = 0; k < np; ++k) {
                        fz_dst[k] = static_cast<IO_T>(0.0);
                    }
                }
                if (d_region_ids != nullptr) {
                    d_region_ids[q] = EMPQP_REGION_NONE;
                }
                if (d_status != nullptr) {
                    d_status[q] = EMPQP_STATUS_OUT_OF_DOMAIN;
                }
            }
        }

        /* Step 5: Coalesced cooperative store of tile's z_out from shared staging */
        if (stage_z) {
            __syncthreads();
            const size_t total_z = static_cast<size_t>(tile_n) * N;
            IO_T* dst = d_z_out + tile_base * N;
            for (size_t i = threadIdx.x; i < total_z; i += blockDim.x) {
                dst[i] = s_io[i];
            }
        }

        if ((stage_theta || stage_z) && (tile_base + grid_stride < n_batch)) {
            __syncthreads();
        }
    }
}

template <int MODE, bool USE_SMEM>
cudaError_t configure_and_launch_mode(
    const KernelArgs& args,
    dim3 grid,
    dim3 block,
    size_t smem_bytes,
    bool configure_only,
    int max_smem_optin,
    const void* d_theta,
    size_t n_batch,
    void* d_z_out,
    uint32_t* d_region_ids,
    uint8_t* d_status,
    void* d_fz_out,
    cudaStream_t stream
) {
    using IO_T = typename std::conditional<MODE == 0, float, double>::type;
    const auto* th = reinterpret_cast<const IO_T*>(d_theta);
    auto* z = reinterpret_cast<IO_T*>(d_z_out);
    auto* fz = reinterpret_cast<IO_T*>(d_fz_out);

#define EMPQP_DISPATCH_P(PVAL)                                                              \
    do {                                                                                    \
        if (configure_only) {                                                               \
            cudaFuncAttributes fattr{};                                                     \
            cudaError_t aerr =                                                              \
                cudaFuncGetAttributes(&fattr, kernel_eval_batch<MODE, USE_SMEM, PVAL>);     \
            if (aerr != cudaSuccess) return aerr;                                           \
            int hw_limit = max_smem_optin - static_cast<int>(fattr.sharedSizeBytes);        \
            if (hw_limit < 0 || smem_bytes > static_cast<size_t>(hw_limit)) {               \
                return cudaErrorInvalidValue;                                               \
            }                                                                               \
            int target = static_cast<int>(smem_bytes);                                      \
            /* Monotonic raise only: never shrink attribute below an existing larger table */ \
            if (fattr.maxDynamicSharedSizeBytes >= target) return cudaSuccess;              \
            return cudaFuncSetAttribute(                                                    \
                kernel_eval_batch<MODE, USE_SMEM, PVAL>,                                    \
                cudaFuncAttributeMaxDynamicSharedMemorySize,                                \
                target                                                                      \
            );                                                                              \
        }                                                                                   \
        kernel_eval_batch<MODE, USE_SMEM, PVAL><<<grid, block, smem_bytes, stream>>>(       \
            args, th, n_batch, z, d_region_ids, d_status, fz                                \
        );                                                                                  \
        return cudaGetLastError();                                                          \
    } while (0)

    switch (args.p) {
        case 2: EMPQP_DISPATCH_P(2);
        case 3: EMPQP_DISPATCH_P(3);
        case 4: EMPQP_DISPATCH_P(4);
        case 5: EMPQP_DISPATCH_P(5);
        case 6: EMPQP_DISPATCH_P(6);
        case 8: EMPQP_DISPATCH_P(8);
        case 10: EMPQP_DISPATCH_P(10);
        case 12: EMPQP_DISPATCH_P(12);
        default: EMPQP_DISPATCH_P(0);
    }

#undef EMPQP_DISPATCH_P
}

} /* anonymous namespace */

struct EmpqpCudaDeviceTable {
    int32_t device_id = 0;
    int32_t sm_count = 0;
    int32_t max_smem_default = 49152;
    int32_t max_smem_optin = 49152;

    uint32_t precision = EMPQP_CUDA_PREC_F32;
    uint32_t kernel_path = EMPQP_CUDA_PATH_GLOBAL_L2_BVH;
    uint64_t vram_bytes = 0;
    uint64_t smem_bytes = 0;
    uint32_t smem_blocks_per_sm = 2;

    KernelArgs args{};

    /* Owned GPU table allocations freed uniformly on destroy */
    std::vector<void*> owned_dev_ptrs;

    /* Tracks async device-stream launches so destroy explicitly synchronizes before freeing */
    mutable std::atomic<bool> dev_stream_used{false};

    /* Cached staging resources for host-batch calls */
    cudaStream_t host_stream = nullptr;
    cudaEvent_t ev_start = nullptr;
    cudaEvent_t ev_h2d = nullptr;
    cudaEvent_t ev_kern = nullptr;
    cudaEvent_t ev_d2h = nullptr;

    void* h_pin_theta = nullptr;
    size_t cap_pin_theta = 0;
    void* h_pin_z = nullptr;
    size_t cap_pin_z = 0;
    uint32_t* h_pin_reg = nullptr;
    size_t cap_pin_reg = 0;
    uint8_t* h_pin_status = nullptr;
    size_t cap_pin_status = 0;
    void* h_pin_fz = nullptr;
    size_t cap_pin_fz = 0;

    void* d_buf_theta = nullptr;
    size_t cap_d_theta = 0;
    void* d_buf_z = nullptr;
    size_t cap_d_z = 0;
    uint32_t* d_buf_reg = nullptr;
    size_t cap_d_reg = 0;
    uint8_t* d_buf_status = nullptr;
    size_t cap_d_status = 0;
    void* d_buf_fz = nullptr;
    size_t cap_d_fz = 0;
};

namespace {

static bool compute_smem_offsets(
    const EmpqpCudaHostTable* host,
    size_t smem_cap,
    SmemOffsets* out_off
) {
    SmemOffsets off{};
    const size_t io_sz = (host->precision == EMPQP_CUDA_PREC_F32) ? sizeof(float) : sizeof(double);
    const size_t bvh_sz = (host->precision == EMPQP_CUDA_PREC_F64) ? sizeof(double) : sizeof(float);

    const size_t p_sz = static_cast<size_t>(host->p);
    const size_t n_sz = static_cast<size_t>(host->n);
    const size_t nr_sz = static_cast<size_t>(host->n_regions);
    const size_t nb_sz = static_cast<size_t>(host->n_bvh_nodes);
    const size_t ni_sz = static_cast<size_t>(host->n_internal_nodes);
    const size_t nh_sz = static_cast<size_t>(host->n_halfspaces);

    size_t p_plus_1 = 0u;
    size_t p_plus_4 = 0u;
    if (add_overflow_size(p_sz, 1u, &p_plus_1) || add_overflow_size(p_sz, 4u, &p_plus_4)) {
        return false;
    }

    const size_t limit =
        (smem_cap < static_cast<size_t>(std::numeric_limits<uint32_t>::max()))
            ? smem_cap
            : static_cast<size_t>(std::numeric_limits<uint32_t>::max());

    size_t cur = 0u;
    auto push_section = [&](size_t bytes, uint32_t* out_field) -> bool {
        if (cur > limit) return false;
        size_t end = 0u;
        size_t aligned = 0u;
        if (add_overflow_size(cur, bytes, &end) || align16_checked(end, &aligned)) {
            return false;
        }
        if (aligned > limit) {
            return false;
        }
        *out_field = static_cast<uint32_t>(cur);
        cur = aligned;
        return true;
    };

    size_t bytes = 0u;
    if (mul_overflow_size(p_sz, io_sz, &bytes) || !push_section(bytes, &off.center)) return false;
    if (!push_section(bytes, &off.inv_scale)) return false;

    if (checked_mul4_size(nb_sz, p_sz, 2u, bvh_sz, &bytes) || !push_section(bytes, &off.bvh_bounds))
        return false;
    if (mul_overflow_size(nb_sz, sizeof(uint2), &bytes) || !push_section(bytes, &off.bvh_meta))
        return false;
    if (checked_mul3_size(ni_sz, p_plus_4, bvh_sz, &bytes) || !push_section(bytes, &off.bvh_slabs))
        return false;
    if (checked_mul4_size(nr_sz, p_sz, 2u, bvh_sz, &bytes) || !push_section(bytes, &off.reg_bounds))
        return false;
    if (mul_overflow_size(nr_sz, sizeof(uint32_t), &bytes) || !push_section(bytes, &off.reg_hs_start))
        return false;
    if (!push_section(bytes, &off.reg_hs_len_iso)) return false;
    if (!push_section(bytes, &off.reg_orig_id)) return false;
    if (checked_mul3_size(nh_sz, p_plus_1, bvh_sz, &bytes) || !push_section(bytes, &off.halfspaces))
        return false;

    if (host->has_primal_laws != 0u && host->precision != EMPQP_CUDA_PREC_MIXED_F32_F64) {
        if (checked_mul4_size(nr_sz, n_sz, p_plus_1, io_sz, &bytes) ||
            !push_section(bytes, &off.laws)) {
            return false;
        }
    } else {
        off.laws = static_cast<uint32_t>(cur);
    }

    off.total_table_bytes = static_cast<uint32_t>(cur);
    *out_off = off;
    return true;
}

static cudaError_t launch_table_kernel(
    const EmpqpCudaDeviceTable* table,
    const void* d_theta,
    size_t n_batch,
    void* d_z_out,
    uint32_t* d_region_ids,
    uint8_t* d_status,
    void* d_fz_out,
    cudaStream_t stream
) {
    if (n_batch == 0u) {
        return cudaSuccess;
    }

    if (table->args.n_regions == 0u || table->args.n_bvh_nodes == 0u) {
        const size_t io_sz = (table->precision == EMPQP_CUDA_PREC_F32) ? sizeof(float) : sizeof(double);
        size_t z_bytes = 0u;
        size_t fz_bytes = 0u;
        size_t reg_bytes = 0u;
        if (checked_mul3_size(n_batch, static_cast<size_t>(table->args.n), io_sz, &z_bytes)) {
            return cudaErrorInvalidValue;
        }
        cudaError_t err = cudaMemsetAsync(d_z_out, 0, z_bytes, stream);
        if (err != cudaSuccess) return err;
        if (d_fz_out != nullptr) {
            if (checked_mul4_size(
                    n_batch,
                    static_cast<size_t>(table->args.n),
                    static_cast<size_t>(table->args.p),
                    io_sz,
                    &fz_bytes
                )) {
                return cudaErrorInvalidValue;
            }
            err = cudaMemsetAsync(d_fz_out, 0, fz_bytes, stream);
            if (err != cudaSuccess) return err;
        }
        if (d_region_ids != nullptr) {
            if (mul_overflow_size(n_batch, sizeof(uint32_t), &reg_bytes)) {
                return cudaErrorInvalidValue;
            }
            err = cudaMemsetAsync(d_region_ids, 0xFF, reg_bytes, stream);
            if (err != cudaSuccess) return err;
        }
        if (d_status != nullptr) {
            err = cudaMemsetAsync(
                d_status, EMPQP_STATUS_OUT_OF_DOMAIN, n_batch * sizeof(uint8_t), stream
            );
            if (err != cudaSuccess) return err;
        }
        return cudaSuccess;
    }

    const size_t needed_blocks =
        (n_batch / kBlockSize) + ((n_batch % kBlockSize) != 0u ? 1u : 0u);
    uint32_t grid_x = 1u;
    if (table->kernel_path == EMPQP_CUDA_PATH_SMEM_RESIDENT) {
        const size_t resident =
            static_cast<size_t>(table->sm_count) * static_cast<size_t>(table->smem_blocks_per_sm);
        grid_x = static_cast<uint32_t>(needed_blocks < resident ? needed_blocks : resident);
    } else {
        const size_t cap = 65535u * 4u;
        grid_x = static_cast<uint32_t>(needed_blocks < cap ? needed_blocks : cap);
    }
    if (grid_x == 0u) grid_x = 1u;

    const dim3 grid(grid_x, 1u, 1u);
    const dim3 block(kBlockSize, 1u, 1u);
    const size_t smem = static_cast<size_t>(table->smem_bytes);

    if (table->kernel_path == EMPQP_CUDA_PATH_SMEM_RESIDENT) {
        switch (table->precision) {
            case EMPQP_CUDA_PREC_F32:
                return configure_and_launch_mode<0, true>(
                    table->args, grid, block, smem, false, table->max_smem_optin, d_theta, n_batch,
                    d_z_out, d_region_ids, d_status, d_fz_out, stream
                );
            case EMPQP_CUDA_PREC_F64:
                return configure_and_launch_mode<1, true>(
                    table->args, grid, block, smem, false, table->max_smem_optin, d_theta, n_batch,
                    d_z_out, d_region_ids, d_status, d_fz_out, stream
                );
            case EMPQP_CUDA_PREC_MIXED_F32_F64:
                return configure_and_launch_mode<2, true>(
                    table->args, grid, block, smem, false, table->max_smem_optin, d_theta, n_batch,
                    d_z_out, d_region_ids, d_status, d_fz_out, stream
                );
            default:
                return cudaErrorInvalidValue;
        }
    } else {
        switch (table->precision) {
            case EMPQP_CUDA_PREC_F32:
                return configure_and_launch_mode<0, false>(
                    table->args, grid, block, smem, false, table->max_smem_optin, d_theta, n_batch,
                    d_z_out, d_region_ids, d_status, d_fz_out, stream
                );
            case EMPQP_CUDA_PREC_F64:
                return configure_and_launch_mode<1, false>(
                    table->args, grid, block, smem, false, table->max_smem_optin, d_theta, n_batch,
                    d_z_out, d_region_ids, d_status, d_fz_out, stream
                );
            case EMPQP_CUDA_PREC_MIXED_F32_F64:
                return configure_and_launch_mode<2, false>(
                    table->args, grid, block, smem, false, table->max_smem_optin, d_theta, n_batch,
                    d_z_out, d_region_ids, d_status, d_fz_out, stream
                );
            default:
                return cudaErrorInvalidValue;
        }
    }
}

static int32_t eval_device_common(
    const EmpqpCudaDeviceTable* table,
    const void* d_theta,
    size_t n_batch,
    void* d_z_out,
    uint32_t* d_region_ids_opt,
    uint8_t* d_status_opt,
    void* d_fz_out_opt,
    void* cuda_stream,
    EmpqpCudaTiming* timing_out
) {
    if (table == nullptr) return static_cast<int32_t>(cudaErrorInvalidValue);
    if (n_batch > 0 && (d_theta == nullptr || d_z_out == nullptr)) {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    ScopedCudaDevice dev_guard;
    cudaError_t err = dev_guard.init(table->device_id);
    if (err != cudaSuccess) return static_cast<int32_t>(err);

    cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);
    if (timing_out == nullptr) {
        err = launch_table_kernel(
            table, d_theta, n_batch, d_z_out, d_region_ids_opt, d_status_opt, d_fz_out_opt, stream
        );
        if (err == cudaSuccess && n_batch > 0u) {
            table->dev_stream_used.store(true, std::memory_order_release);
        }
        return static_cast<int32_t>(err);
    }

    cudaEvent_t ev0 = nullptr;
    cudaEvent_t ev1 = nullptr;
    err = cudaEventCreate(&ev0);
    if (err != cudaSuccess) return static_cast<int32_t>(err);
    err = cudaEventCreate(&ev1);
    if (err != cudaSuccess) {
        cudaEventDestroy(ev0);
        return static_cast<int32_t>(err);
    }

    err = cudaEventRecord(ev0, stream);
    if (err == cudaSuccess) {
        err = launch_table_kernel(
            table, d_theta, n_batch, d_z_out, d_region_ids_opt, d_status_opt, d_fz_out_opt, stream
        );
    }
    if (err == cudaSuccess) {
        err = cudaEventRecord(ev1, stream);
    }
    if (err == cudaSuccess) {
        err = cudaEventSynchronize(ev1);
    }
    float ms = 0.0f;
    if (err == cudaSuccess) {
        err = cudaEventElapsedTime(&ms, ev0, ev1);
    }

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);

    if (err != cudaSuccess) {
        return static_cast<int32_t>(err);
    }
    timing_out->h2d_ms = 0.0;
    timing_out->kernel_ms = static_cast<double>(ms);
    timing_out->d2h_ms = 0.0;
    timing_out->total_ms = static_cast<double>(ms);
    return 0;
}

static int32_t eval_host_common(
    EmpqpCudaDeviceTable* table,
    const void* h_theta,
    size_t n_batch,
    void* h_z_out,
    uint32_t* h_region_ids_opt,
    uint8_t* h_status_opt,
    void* h_fz_out_opt,
    size_t io_elem_bytes,
    EmpqpCudaTiming* timing_out
) {
    if (table == nullptr) return static_cast<int32_t>(cudaErrorInvalidValue);
    if (n_batch == 0) {
        if (timing_out != nullptr) {
            timing_out->h2d_ms = 0.0;
            timing_out->kernel_ms = 0.0;
            timing_out->d2h_ms = 0.0;
            timing_out->total_ms = 0.0;
        }
        return 0;
    }
    if (h_theta == nullptr || h_z_out == nullptr) {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }

    ScopedCudaDevice dev_guard;
    cudaError_t err = dev_guard.init(table->device_id);
    if (err != cudaSuccess) return static_cast<int32_t>(err);

    size_t theta_bytes = 0u;
    size_t z_bytes = 0u;
    size_t reg_bytes = 0u;
    size_t status_bytes = 0u;
    size_t fz_bytes = 0u;
    if (checked_mul3_size(n_batch, static_cast<size_t>(table->args.p), io_elem_bytes, &theta_bytes) ||
        checked_mul3_size(n_batch, static_cast<size_t>(table->args.n), io_elem_bytes, &z_bytes)) {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    if (h_region_ids_opt != nullptr &&
        mul_overflow_size(n_batch, sizeof(uint32_t), &reg_bytes)) {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    if (h_status_opt != nullptr) {
        status_bytes = n_batch * sizeof(uint8_t);
    }
    if (h_fz_out_opt != nullptr &&
        checked_mul4_size(
            n_batch,
            static_cast<size_t>(table->args.n),
            static_cast<size_t>(table->args.p),
            io_elem_bytes,
            &fz_bytes
        )) {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }

    if ((err = ensure_pinned(&table->h_pin_theta, &table->cap_pin_theta, theta_bytes)) != cudaSuccess)
        return static_cast<int32_t>(err);
    if ((err = ensure_pinned(&table->h_pin_z, &table->cap_pin_z, z_bytes)) != cudaSuccess)
        return static_cast<int32_t>(err);
    if ((err = ensure_device(&table->d_buf_theta, &table->cap_d_theta, theta_bytes)) != cudaSuccess)
        return static_cast<int32_t>(err);
    if ((err = ensure_device(&table->d_buf_z, &table->cap_d_z, z_bytes)) != cudaSuccess)
        return static_cast<int32_t>(err);

    if (reg_bytes > 0u) {
        if ((err = ensure_pinned(
                 reinterpret_cast<void**>(&table->h_pin_reg), &table->cap_pin_reg, reg_bytes
             )) != cudaSuccess)
            return static_cast<int32_t>(err);
        if ((err = ensure_device(
                 reinterpret_cast<void**>(&table->d_buf_reg), &table->cap_d_reg, reg_bytes
             )) != cudaSuccess)
            return static_cast<int32_t>(err);
    }
    if (status_bytes > 0u) {
        if ((err = ensure_pinned(
                 reinterpret_cast<void**>(&table->h_pin_status), &table->cap_pin_status, status_bytes
             )) != cudaSuccess)
            return static_cast<int32_t>(err);
        if ((err = ensure_device(
                 reinterpret_cast<void**>(&table->d_buf_status), &table->cap_d_status, status_bytes
             )) != cudaSuccess)
            return static_cast<int32_t>(err);
    }
    if (fz_bytes > 0u) {
        if ((err = ensure_pinned(&table->h_pin_fz, &table->cap_pin_fz, fz_bytes)) != cudaSuccess)
            return static_cast<int32_t>(err);
        if ((err = ensure_device(&table->d_buf_fz, &table->cap_d_fz, fz_bytes)) != cudaSuccess)
            return static_cast<int32_t>(err);
    }

    const auto t0 = std::chrono::steady_clock::now();

    std::memcpy(table->h_pin_theta, h_theta, theta_bytes);

    cudaStream_t stream = table->host_stream;
    auto fail_sync = [&](cudaError_t e) -> int32_t {
        cudaStreamSynchronize(stream);
        return static_cast<int32_t>(e);
    };

    if ((err = cudaEventRecord(table->ev_start, stream)) != cudaSuccess)
        return fail_sync(err);
    if ((err = cudaMemcpyAsync(
             table->d_buf_theta, table->h_pin_theta, theta_bytes, cudaMemcpyHostToDevice, stream
         )) != cudaSuccess)
        return fail_sync(err);
    if ((err = cudaEventRecord(table->ev_h2d, stream)) != cudaSuccess)
        return fail_sync(err);

    if ((err = launch_table_kernel(
             table,
             table->d_buf_theta,
             n_batch,
             table->d_buf_z,
             (reg_bytes > 0u) ? table->d_buf_reg : nullptr,
             (status_bytes > 0u) ? table->d_buf_status : nullptr,
             (fz_bytes > 0u) ? table->d_buf_fz : nullptr,
             stream
         )) != cudaSuccess)
        return fail_sync(err);

    if ((err = cudaEventRecord(table->ev_kern, stream)) != cudaSuccess)
        return fail_sync(err);

    if ((err = cudaMemcpyAsync(
             table->h_pin_z, table->d_buf_z, z_bytes, cudaMemcpyDeviceToHost, stream
         )) != cudaSuccess)
        return fail_sync(err);
    if (reg_bytes > 0u) {
        if ((err = cudaMemcpyAsync(
                 table->h_pin_reg, table->d_buf_reg, reg_bytes, cudaMemcpyDeviceToHost, stream
             )) != cudaSuccess)
            return fail_sync(err);
    }
    if (status_bytes > 0u) {
        if ((err = cudaMemcpyAsync(
                 table->h_pin_status, table->d_buf_status, status_bytes, cudaMemcpyDeviceToHost, stream
             )) != cudaSuccess)
            return fail_sync(err);
    }
    if (fz_bytes > 0u) {
        if ((err = cudaMemcpyAsync(
                 table->h_pin_fz, table->d_buf_fz, fz_bytes, cudaMemcpyDeviceToHost, stream
             )) != cudaSuccess)
            return fail_sync(err);
    }

    if ((err = cudaEventRecord(table->ev_d2h, stream)) != cudaSuccess)
        return fail_sync(err);
    if ((err = cudaStreamSynchronize(stream)) != cudaSuccess)
        return static_cast<int32_t>(err);

    std::memcpy(h_z_out, table->h_pin_z, z_bytes);
    if (reg_bytes > 0) std::memcpy(h_region_ids_opt, table->h_pin_reg, reg_bytes);
    if (status_bytes > 0) std::memcpy(h_status_opt, table->h_pin_status, status_bytes);
    if (fz_bytes > 0) std::memcpy(h_fz_out_opt, table->h_pin_fz, fz_bytes);

    const auto t1 = std::chrono::steady_clock::now();

    if (timing_out != nullptr) {
        float h2d_ms = 0.0f;
        float kern_ms = 0.0f;
        float d2h_ms = 0.0f;
        cudaEventElapsedTime(&h2d_ms, table->ev_start, table->ev_h2d);
        cudaEventElapsedTime(&kern_ms, table->ev_h2d, table->ev_kern);
        cudaEventElapsedTime(&d2h_ms, table->ev_kern, table->ev_d2h);
        timing_out->h2d_ms = static_cast<double>(h2d_ms);
        timing_out->kernel_ms = static_cast<double>(kern_ms);
        timing_out->d2h_ms = static_cast<double>(d2h_ms);
        timing_out->total_ms =
            std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    return 0;
}

} /* anonymous namespace */

extern "C" {

const char* empqp_cuda_error_string(int32_t err_code) {
    return cudaGetErrorString(static_cast<cudaError_t>(err_code));
}

int32_t empqp_cuda_get_device_count(int32_t* out_count) {
    if (out_count == nullptr) return static_cast<int32_t>(cudaErrorInvalidValue);
    int cnt = 0;
    cudaError_t err = cudaGetDeviceCount(&cnt);
    if (err != cudaSuccess) {
        *out_count = 0;
        return static_cast<int32_t>(err);
    }
    *out_count = static_cast<int32_t>(cnt);
    return 0;
}

int32_t empqp_cuda_get_device_info(int32_t device_id, EmpqpCudaDeviceInfo* out_info) {
    if (out_info == nullptr) return static_cast<int32_t>(cudaErrorInvalidValue);
    std::memset(out_info, 0, sizeof(EmpqpCudaDeviceInfo));
    cudaDeviceProp prop{};
    cudaError_t err = cudaGetDeviceProperties(&prop, device_id);
    if (err != cudaSuccess) return static_cast<int32_t>(err);

    int max_optin = static_cast<int>(prop.sharedMemPerBlock);
    cudaError_t attr_err =
        cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device_id);
    if (attr_err != cudaSuccess) {
        max_optin = static_cast<int>(prop.sharedMemPerBlock);
        (void)cudaGetLastError();
    }

    std::strncpy(out_info->name, prop.name, sizeof(out_info->name) - 1u);
    out_info->name[sizeof(out_info->name) - 1u] = '\0';
    out_info->device_id = device_id;
    out_info->sm_count = static_cast<int32_t>(prop.multiProcessorCount);
    out_info->compute_major = static_cast<int32_t>(prop.major);
    out_info->compute_minor = static_cast<int32_t>(prop.minor);
    out_info->max_smem_per_block = static_cast<int32_t>(prop.sharedMemPerBlock);
    out_info->max_smem_optin = static_cast<int32_t>(max_optin);
    out_info->l2_cache_bytes = static_cast<int32_t>(prop.l2CacheSize);
    out_info->total_vram_bytes = static_cast<uint64_t>(prop.totalGlobalMem);
    return 0;
}

int32_t empqp_cuda_table_create(
    const EmpqpCudaHostTable* host,
    int32_t device_id,
    EmpqpCudaDeviceTable** out_table
) {
    if (host == nullptr || out_table == nullptr) {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    *out_table = nullptr;
    if (host->n == 0u || host->p == 0u) {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    if (host->precision > EMPQP_CUDA_PREC_MIXED_F32_F64) {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    if (host->max_bvh_depth > static_cast<uint32_t>(kMaxBvhStack)) {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    if (host->n_internal_nodes > host->n_bvh_nodes) {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    if (host->n_bvh_nodes >= EMPQP_BVH_LEAF_BIT || host->n_regions >= EMPQP_BVH_LEAF_BIT) {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }

    const size_t p_sz = static_cast<size_t>(host->p);
    const size_t n_sz = static_cast<size_t>(host->n);
    const size_t nr_sz = static_cast<size_t>(host->n_regions);
    const size_t nb_sz = static_cast<size_t>(host->n_bvh_nodes);
    const size_t ni_sz = static_cast<size_t>(host->n_internal_nodes);
    const size_t nh_sz = static_cast<size_t>(host->n_halfspaces);

    size_t p_plus_1 = 0u;
    size_t p_plus_4 = 0u;
    if (add_overflow_size(p_sz, 1u, &p_plus_1) || add_overflow_size(p_sz, 4u, &p_plus_4)) {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }

    const size_t io_sz = (host->precision == EMPQP_CUDA_PREC_F32) ? sizeof(float) : sizeof(double);
    const size_t bvh_sz = (host->precision == EMPQP_CUDA_PREC_F64) ? sizeof(double) : sizeof(float);

    /* Validate every host payload byte size with checked size_t arithmetic upfront */
    size_t center_io_bytes = 0u;
    size_t bvh_meta_bytes = 0u;
    size_t reg_u32_bytes = 0u;
    size_t bvh_bounds_bvh_bytes = 0u;
    size_t bvh_slabs_bvh_bytes = 0u;
    size_t reg_bounds_bvh_bytes = 0u;
    size_t hs_bvh_bytes = 0u;
    size_t laws_io_bytes = 0u;
    size_t hs_f64_bytes = 0u;
    size_t center_f64_bytes = 0u;
    if (mul_overflow_size(p_sz, io_sz, &center_io_bytes) ||
        checked_mul3_size(nb_sz, 2u, sizeof(uint32_t), &bvh_meta_bytes) ||
        mul_overflow_size(nr_sz, sizeof(uint32_t), &reg_u32_bytes) ||
        checked_mul4_size(nb_sz, p_sz, 2u, bvh_sz, &bvh_bounds_bvh_bytes) ||
        checked_mul3_size(ni_sz, p_plus_4, bvh_sz, &bvh_slabs_bvh_bytes) ||
        checked_mul4_size(nr_sz, p_sz, 2u, bvh_sz, &reg_bounds_bvh_bytes) ||
        checked_mul3_size(nh_sz, p_plus_1, bvh_sz, &hs_bvh_bytes) ||
        mul_overflow_size(p_sz, sizeof(double), &center_f64_bytes) ||
        checked_mul3_size(nh_sz, p_plus_1, sizeof(double), &hs_f64_bytes)) {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    if (host->has_primal_laws != 0u &&
        checked_mul4_size(nr_sz, n_sz, p_plus_1, io_sz, &laws_io_bytes)) {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }

    ScopedCudaDevice dev_guard;
    cudaError_t err = dev_guard.init(device_id);
    if (err != cudaSuccess) return static_cast<int32_t>(err);

    EmpqpCudaDeviceInfo dev_info{};
    int32_t rc = empqp_cuda_get_device_info(device_id, &dev_info);
    if (rc != 0) return rc;

    EmpqpCudaDeviceTable* tbl = new (std::nothrow) EmpqpCudaDeviceTable();
    if (tbl == nullptr) {
        return static_cast<int32_t>(cudaErrorMemoryAllocation);
    }

    try {
        tbl->device_id = device_id;
        tbl->sm_count = (dev_info.sm_count > 0) ? dev_info.sm_count : 1;
        tbl->max_smem_default = dev_info.max_smem_per_block;
        tbl->max_smem_optin =
            (dev_info.max_smem_optin > dev_info.max_smem_per_block) ? dev_info.max_smem_optin
                                                                    : dev_info.max_smem_per_block;
        tbl->precision = host->precision;

        tbl->args.n = host->n;
        tbl->args.p = host->p;
        tbl->args.n_regions = host->n_regions;
        tbl->args.n_bvh_nodes = host->n_bvh_nodes;
        tbl->args.n_internal_nodes = host->n_internal_nodes;
        tbl->args.n_halfspaces = host->n_halfspaces;
        tbl->args.has_primal_laws = host->has_primal_laws;
        tbl->args.tol_f64 = host->tol_f64;
        tbl->args.strict_cutoff_f64 = host->strict_cutoff_f64;
        tbl->args.tol_f32 = host->tol_f32;
        tbl->args.screen_tol_f32 = host->screen_tol_f32;
        tbl->args.strict_cutoff_f32 = host->strict_cutoff_f32;

        if ((err = cudaStreamCreateWithFlags(&tbl->host_stream, cudaStreamNonBlocking)) != cudaSuccess) {
            empqp_cuda_table_destroy(tbl);
            return static_cast<int32_t>(err);
        }
        if ((err = cudaEventCreate(&tbl->ev_start)) != cudaSuccess ||
            (err = cudaEventCreate(&tbl->ev_h2d)) != cudaSuccess ||
            (err = cudaEventCreate(&tbl->ev_kern)) != cudaSuccess ||
            (err = cudaEventCreate(&tbl->ev_d2h)) != cudaSuccess) {
            empqp_cuda_table_destroy(tbl);
            return static_cast<int32_t>(err);
        }

        size_t theta_tile_bytes = 0u;
        size_t z_tile_bytes = 0u;
        {
            size_t raw_th = 0u;
            size_t aligned_th = 0u;
            if (host->p <= 16u &&
                !checked_mul3_size(kBlockSize, p_sz, io_sz, &raw_th) &&
                raw_th <= 8192u &&
                !align16_checked(raw_th, &aligned_th)) {
                theta_tile_bytes = aligned_th;
            }
            size_t raw_z = 0u;
            size_t aligned_z = 0u;
            if (host->n > 1u &&
                !checked_mul3_size(kBlockSize, n_sz, io_sz, &raw_z) &&
                raw_z <= 8192u &&
                !align16_checked(raw_z, &aligned_z)) {
                z_tile_bytes = aligned_z;
            }
        }
        const size_t io_tile_bytes =
            (theta_tile_bytes > z_tile_bytes) ? theta_tile_bytes : z_tile_bytes;

        const size_t smem_cap =
            (tbl->max_smem_optin > 1024) ? static_cast<size_t>(tbl->max_smem_optin - 1024) : 0u;

        SmemOffsets off{};
        bool fits_smem = (host->n_regions > 0u) && compute_smem_offsets(host, smem_cap, &off);

        /* Enable cooperative shared I/O staging ONLY for small high-occupancy SMEM tables (<= 48 KiB),
         * avoiding warp tail-latency __syncthreads() stalls on larger/deeper BVH trees. */
        size_t smem_with_io = 0u;
        bool can_smem_with_io =
            fits_smem &&
            !add_overflow_size(static_cast<size_t>(off.total_table_bytes), io_tile_bytes, &smem_with_io) &&
            smem_with_io <= static_cast<size_t>(tbl->max_smem_default);

        /* Validate dynamic SMEM request against actual kernel static+opt-in hardware limit before
         * selecting SMEM path; fall back cleanly to Global/L2 BVH if kernel exceeds hardware cap. */
        if (fits_smem) {
            size_t req_smem = can_smem_with_io ? smem_with_io : static_cast<size_t>(off.total_table_bytes);
            const dim3 d1(1u, 1u, 1u);
            auto try_cfg_smem = [&](size_t bytes) -> cudaError_t {
                if (tbl->precision == EMPQP_CUDA_PREC_F32) {
                    return configure_and_launch_mode<0, true>(
                        tbl->args, d1, d1, bytes, true, tbl->max_smem_optin, nullptr, 0,
                        nullptr, nullptr, nullptr, nullptr, nullptr
                    );
                } else if (tbl->precision == EMPQP_CUDA_PREC_F64) {
                    return configure_and_launch_mode<1, true>(
                        tbl->args, d1, d1, bytes, true, tbl->max_smem_optin, nullptr, 0,
                        nullptr, nullptr, nullptr, nullptr, nullptr
                    );
                } else {
                    return configure_and_launch_mode<2, true>(
                        tbl->args, d1, d1, bytes, true, tbl->max_smem_optin, nullptr, 0,
                        nullptr, nullptr, nullptr, nullptr, nullptr
                    );
                }
            };
            cudaError_t smem_err = try_cfg_smem(req_smem);
            if (smem_err != cudaSuccess && can_smem_with_io) {
                (void)cudaGetLastError();
                can_smem_with_io = false;
                req_smem = static_cast<size_t>(off.total_table_bytes);
                smem_err = try_cfg_smem(req_smem);
            }
            if (smem_err != cudaSuccess) {
                (void)cudaGetLastError();
                fits_smem = false;
            }
        }

        if (fits_smem) {
            tbl->kernel_path = EMPQP_CUDA_PATH_SMEM_RESIDENT;
            tbl->args.off = off;
            if (can_smem_with_io) {
                tbl->args.stage_theta = (theta_tile_bytes > 0u) ? 1u : 0u;
                tbl->args.stage_z = (z_tile_bytes > 0u) ? 1u : 0u;
                tbl->smem_bytes = static_cast<uint64_t>(smem_with_io);
            } else {
                tbl->args.stage_theta = 0u;
                tbl->args.stage_z = 0u;
                tbl->smem_bytes = static_cast<uint64_t>(off.total_table_bytes);
            }

            if (tbl->smem_bytes <= 24576u) {
                tbl->smem_blocks_per_sm = 4u;
            } else if (tbl->smem_bytes <= static_cast<uint64_t>(tbl->max_smem_default)) {
                tbl->smem_blocks_per_sm = 2u;
            } else {
                tbl->smem_blocks_per_sm = 1u;
            }

            std::vector<uint8_t> blob(off.total_table_bytes, 0u);

            const void* c_src = (host->precision == EMPQP_CUDA_PREC_F32)
                                    ? static_cast<const void*>(host->theta_center_f32)
                                    : static_cast<const void*>(host->theta_center_f64);
            const void* is_src = (host->precision == EMPQP_CUDA_PREC_F32)
                                     ? static_cast<const void*>(host->theta_inv_scale_f32)
                                     : static_cast<const void*>(host->theta_inv_scale_f64);
            const void* bvh_b_src = (host->precision == EMPQP_CUDA_PREC_F64)
                                        ? static_cast<const void*>(host->bvh_bounds_f64)
                                        : static_cast<const void*>(host->bvh_bounds_f32);
            const void* slab_src = (host->precision == EMPQP_CUDA_PREC_F64)
                                       ? static_cast<const void*>(host->bvh_slabs_f64)
                                       : static_cast<const void*>(host->bvh_slabs_f32);
            const void* reg_b_src = (host->precision == EMPQP_CUDA_PREC_F64)
                                        ? static_cast<const void*>(host->reg_bounds_f64)
                                        : static_cast<const void*>(host->reg_bounds_f32);
            const void* hs_src = (host->precision == EMPQP_CUDA_PREC_F64)
                                     ? static_cast<const void*>(host->halfspaces_f64)
                                     : static_cast<const void*>(host->halfspaces_f32);

            bool copy_ok =
                checked_memcpy(blob.data() + off.center, c_src, center_io_bytes) &&
                checked_memcpy(blob.data() + off.inv_scale, is_src, center_io_bytes) &&
                checked_memcpy(blob.data() + off.bvh_bounds, bvh_b_src, bvh_bounds_bvh_bytes) &&
                checked_memcpy(blob.data() + off.bvh_meta, host->bvh_meta, bvh_meta_bytes) &&
                checked_memcpy(blob.data() + off.bvh_slabs, slab_src, bvh_slabs_bvh_bytes) &&
                checked_memcpy(blob.data() + off.reg_bounds, reg_b_src, reg_bounds_bvh_bytes) &&
                checked_memcpy(blob.data() + off.reg_hs_start, host->reg_hs_start, reg_u32_bytes) &&
                checked_memcpy(blob.data() + off.reg_hs_len_iso, host->reg_hs_len_iso, reg_u32_bytes) &&
                checked_memcpy(blob.data() + off.reg_orig_id, host->reg_orig_id, reg_u32_bytes) &&
                checked_memcpy(blob.data() + off.halfspaces, hs_src, hs_bvh_bytes);

            if (copy_ok && host->has_primal_laws != 0u &&
                host->precision != EMPQP_CUDA_PREC_MIXED_F32_F64) {
                const void* law_src = (host->precision == EMPQP_CUDA_PREC_F32)
                                          ? static_cast<const void*>(host->laws_f32)
                                          : static_cast<const void*>(host->laws_f64);
                copy_ok = checked_memcpy(blob.data() + off.laws, law_src, laws_io_bytes);
            }
            if (!copy_ok) {
                empqp_cuda_table_destroy(tbl);
                return static_cast<int32_t>(cudaErrorInvalidValue);
            }

            err = upload_dev_blob(
                tbl->owned_dev_ptrs, blob.data(), blob.size(), &tbl->vram_bytes,
                &tbl->args.d_smem_blob
            );
            if (err != cudaSuccess) {
                empqp_cuda_table_destroy(tbl);
                return static_cast<int32_t>(err);
            }

            if (host->precision == EMPQP_CUDA_PREC_MIXED_F32_F64) {
                if ((err = upload_dev_blob(
                         tbl->owned_dev_ptrs, host->theta_center_f64, center_f64_bytes,
                         &tbl->vram_bytes, &tbl->args.d_center_f64
                     )) != cudaSuccess ||
                    (err = upload_dev_blob(
                         tbl->owned_dev_ptrs, host->theta_inv_scale_f64, center_f64_bytes,
                         &tbl->vram_bytes, &tbl->args.d_inv_scale_f64
                     )) != cudaSuccess ||
                    (err = upload_dev_blob(
                         tbl->owned_dev_ptrs, host->halfspaces_f64, hs_f64_bytes,
                         &tbl->vram_bytes, &tbl->args.d_halfspaces_f64
                     )) != cudaSuccess ||
                    (host->has_primal_laws != 0u &&
                     (err = upload_dev_blob(
                          tbl->owned_dev_ptrs, host->laws_f64, laws_io_bytes,
                          &tbl->vram_bytes, &tbl->args.d_laws_f64
                      )) != cudaSuccess)) {
                    empqp_cuda_table_destroy(tbl);
                    return static_cast<int32_t>(err);
                }
            }
        } else {
            /* Path 2: Global / L2 Flat-BVH Kernel (0 shared mem, 0 __syncthreads(), max SM occupancy) */
            tbl->kernel_path = EMPQP_CUDA_PATH_GLOBAL_L2_BVH;
            tbl->args.stage_theta = 0u;
            tbl->args.stage_z = 0u;
            tbl->smem_bytes = 0u;

            if (host->n_regions > 0u) {
                if ((err = upload_dev_blob(
                         tbl->owned_dev_ptrs, host->bvh_meta, bvh_meta_bytes,
                         &tbl->vram_bytes, &tbl->args.d_bvh_meta
                     )) != cudaSuccess ||
                    (err = upload_dev_blob(
                         tbl->owned_dev_ptrs, host->reg_hs_start, reg_u32_bytes,
                         &tbl->vram_bytes, &tbl->args.d_reg_hs_start
                     )) != cudaSuccess ||
                    (err = upload_dev_blob(
                         tbl->owned_dev_ptrs, host->reg_hs_len_iso, reg_u32_bytes,
                         &tbl->vram_bytes, &tbl->args.d_reg_hs_len_iso
                     )) != cudaSuccess ||
                    (err = upload_dev_blob(
                         tbl->owned_dev_ptrs, host->reg_orig_id, reg_u32_bytes,
                         &tbl->vram_bytes, &tbl->args.d_reg_orig_id
                     )) != cudaSuccess) {
                    empqp_cuda_table_destroy(tbl);
                    return static_cast<int32_t>(err);
                }

                if (host->precision == EMPQP_CUDA_PREC_F32 ||
                    host->precision == EMPQP_CUDA_PREC_MIXED_F32_F64) {
                    if ((err = upload_dev_blob(
                             tbl->owned_dev_ptrs, host->bvh_bounds_f32, bvh_bounds_bvh_bytes,
                             &tbl->vram_bytes, &tbl->args.d_bvh_bounds_f32
                         )) != cudaSuccess ||
                        (err = upload_dev_blob(
                             tbl->owned_dev_ptrs, host->bvh_slabs_f32, bvh_slabs_bvh_bytes,
                             &tbl->vram_bytes, &tbl->args.d_bvh_slabs_f32
                         )) != cudaSuccess ||
                        (err = upload_dev_blob(
                             tbl->owned_dev_ptrs, host->reg_bounds_f32, reg_bounds_bvh_bytes,
                             &tbl->vram_bytes, &tbl->args.d_reg_bounds_f32
                         )) != cudaSuccess ||
                        (err = upload_dev_blob(
                             tbl->owned_dev_ptrs, host->halfspaces_f32, hs_bvh_bytes,
                             &tbl->vram_bytes, &tbl->args.d_halfspaces_f32
                         )) != cudaSuccess) {
                        empqp_cuda_table_destroy(tbl);
                        return static_cast<int32_t>(err);
                    }
                }

                if (host->precision == EMPQP_CUDA_PREC_F32) {
                    if ((err = upload_dev_blob(
                             tbl->owned_dev_ptrs, host->theta_center_f32, center_io_bytes,
                             &tbl->vram_bytes, &tbl->args.d_center_f32
                         )) != cudaSuccess ||
                        (err = upload_dev_blob(
                             tbl->owned_dev_ptrs, host->theta_inv_scale_f32, center_io_bytes,
                             &tbl->vram_bytes, &tbl->args.d_inv_scale_f32
                         )) != cudaSuccess ||
                        (host->has_primal_laws != 0u &&
                         (err = upload_dev_blob(
                              tbl->owned_dev_ptrs, host->laws_f32, laws_io_bytes,
                              &tbl->vram_bytes, &tbl->args.d_laws_f32
                          )) != cudaSuccess)) {
                        empqp_cuda_table_destroy(tbl);
                        return static_cast<int32_t>(err);
                    }
                } else {
                    if ((err = upload_dev_blob(
                             tbl->owned_dev_ptrs, host->theta_center_f64, center_f64_bytes,
                             &tbl->vram_bytes, &tbl->args.d_center_f64
                         )) != cudaSuccess ||
                        (err = upload_dev_blob(
                             tbl->owned_dev_ptrs, host->theta_inv_scale_f64, center_f64_bytes,
                             &tbl->vram_bytes, &tbl->args.d_inv_scale_f64
                         )) != cudaSuccess ||
                        (err = upload_dev_blob(
                             tbl->owned_dev_ptrs, host->halfspaces_f64, hs_f64_bytes,
                             &tbl->vram_bytes, &tbl->args.d_halfspaces_f64
                         )) != cudaSuccess ||
                        (host->precision == EMPQP_CUDA_PREC_F64 &&
                         ((err = upload_dev_blob(
                               tbl->owned_dev_ptrs, host->bvh_bounds_f64, bvh_bounds_bvh_bytes,
                               &tbl->vram_bytes, &tbl->args.d_bvh_bounds_f64
                           )) != cudaSuccess ||
                          (err = upload_dev_blob(
                               tbl->owned_dev_ptrs, host->bvh_slabs_f64, bvh_slabs_bvh_bytes,
                               &tbl->vram_bytes, &tbl->args.d_bvh_slabs_f64
                           )) != cudaSuccess ||
                          (err = upload_dev_blob(
                               tbl->owned_dev_ptrs, host->reg_bounds_f64, reg_bounds_bvh_bytes,
                               &tbl->vram_bytes, &tbl->args.d_reg_bounds_f64
                           )) != cudaSuccess)) ||
                        (host->has_primal_laws != 0u &&
                         (err = upload_dev_blob(
                              tbl->owned_dev_ptrs, host->laws_f64, laws_io_bytes,
                              &tbl->vram_bytes, &tbl->args.d_laws_f64
                          )) != cudaSuccess)) {
                        empqp_cuda_table_destroy(tbl);
                        return static_cast<int32_t>(err);
                    }
                }
            }
        }
    } catch (...) {
        empqp_cuda_table_destroy(tbl);
        return static_cast<int32_t>(cudaErrorMemoryAllocation);
    }

    *out_table = tbl;
    return 0;
}

void empqp_cuda_table_destroy(EmpqpCudaDeviceTable* table) {
    if (table == nullptr) return;
    ScopedCudaDevice dev_guard;
    (void)dev_guard.init(table->device_id);

    if (table->dev_stream_used.exchange(false, std::memory_order_acq_rel)) {
        (void)cudaDeviceSynchronize();
    }
    if (table->host_stream != nullptr) {
        cudaStreamSynchronize(table->host_stream);
        cudaStreamDestroy(table->host_stream);
    }
    if (table->ev_start != nullptr) cudaEventDestroy(table->ev_start);
    if (table->ev_h2d != nullptr) cudaEventDestroy(table->ev_h2d);
    if (table->ev_kern != nullptr) cudaEventDestroy(table->ev_kern);
    if (table->ev_d2h != nullptr) cudaEventDestroy(table->ev_d2h);

    if (table->h_pin_theta != nullptr) cudaFreeHost(table->h_pin_theta);
    if (table->h_pin_z != nullptr) cudaFreeHost(table->h_pin_z);
    if (table->h_pin_reg != nullptr) cudaFreeHost(table->h_pin_reg);
    if (table->h_pin_status != nullptr) cudaFreeHost(table->h_pin_status);
    if (table->h_pin_fz != nullptr) cudaFreeHost(table->h_pin_fz);

    if (table->d_buf_theta != nullptr) cudaFree(table->d_buf_theta);
    if (table->d_buf_z != nullptr) cudaFree(table->d_buf_z);
    if (table->d_buf_reg != nullptr) cudaFree(table->d_buf_reg);
    if (table->d_buf_status != nullptr) cudaFree(table->d_buf_status);
    if (table->d_buf_fz != nullptr) cudaFree(table->d_buf_fz);

    free_owned_dev_ptrs(table->owned_dev_ptrs);

    delete table;
}

uint32_t empqp_cuda_table_kernel_path(const EmpqpCudaDeviceTable* table) {
    return (table != nullptr) ? table->kernel_path : EMPQP_CUDA_PATH_GLOBAL_L2_BVH;
}

uint64_t empqp_cuda_table_vram_bytes(const EmpqpCudaDeviceTable* table) {
    return (table != nullptr) ? table->vram_bytes : 0u;
}

uint64_t empqp_cuda_table_smem_bytes(const EmpqpCudaDeviceTable* table) {
    return (table != nullptr) ? table->smem_bytes : 0u;
}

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
) {
    if (table == nullptr || table->precision != EMPQP_CUDA_PREC_F32) {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    return eval_device_common(
        table, d_theta, n_batch, d_z_out, d_region_ids_opt, d_status_opt, d_fz_out_opt, cuda_stream,
        timing_out
    );
}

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
) {
    if (table == nullptr ||
        (table->precision != EMPQP_CUDA_PREC_F64 &&
         table->precision != EMPQP_CUDA_PREC_MIXED_F32_F64)) {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    return eval_device_common(
        table, d_theta, n_batch, d_z_out, d_region_ids_opt, d_status_opt, d_fz_out_opt, cuda_stream,
        timing_out
    );
}

int32_t empqp_cuda_eval_batch_host_f32(
    EmpqpCudaDeviceTable* table,
    const float* h_theta,
    size_t n_batch,
    float* h_z_out,
    uint32_t* h_region_ids_opt,
    uint8_t* h_status_opt,
    float* h_fz_out_opt,
    EmpqpCudaTiming* timing_out
) {
    if (table == nullptr || table->precision != EMPQP_CUDA_PREC_F32) {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    return eval_host_common(
        table, h_theta, n_batch, h_z_out, h_region_ids_opt, h_status_opt, h_fz_out_opt,
        sizeof(float), timing_out
    );
}

int32_t empqp_cuda_eval_batch_host_f64(
    EmpqpCudaDeviceTable* table,
    const double* h_theta,
    size_t n_batch,
    double* h_z_out,
    uint32_t* h_region_ids_opt,
    uint8_t* h_status_opt,
    double* h_fz_out_opt,
    EmpqpCudaTiming* timing_out
) {
    if (table == nullptr ||
        (table->precision != EMPQP_CUDA_PREC_F64 &&
         table->precision != EMPQP_CUDA_PREC_MIXED_F32_F64)) {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    return eval_host_common(
        table, h_theta, n_batch, h_z_out, h_region_ids_opt, h_status_opt, h_fz_out_opt,
        sizeof(double), timing_out
    );
}

int32_t empqp_cuda_malloc(void** out_ptr, size_t bytes) {
    if (out_ptr == nullptr) return static_cast<int32_t>(cudaErrorInvalidValue);
    if (bytes == 0) {
        *out_ptr = nullptr;
        return 0;
    }
    return static_cast<int32_t>(cudaMalloc(out_ptr, bytes));
}

int32_t empqp_cuda_free(void* ptr) {
    if (ptr == nullptr) return 0;
    return static_cast<int32_t>(cudaFree(ptr));
}

int32_t empqp_cuda_memcpy_h2d(void* dst_dev, const void* src_host, size_t bytes) {
    if (bytes == 0) return 0;
    return static_cast<int32_t>(cudaMemcpy(dst_dev, src_host, bytes, cudaMemcpyHostToDevice));
}

int32_t empqp_cuda_memcpy_d2h(void* dst_host, const void* src_dev, size_t bytes) {
    if (bytes == 0) return 0;
    return static_cast<int32_t>(cudaMemcpy(dst_host, src_dev, bytes, cudaMemcpyDeviceToHost));
}

int32_t empqp_cuda_device_sync(void) {
    return static_cast<int32_t>(cudaDeviceSynchronize());
}

int32_t empqp_cuda_host_alloc(void** out_ptr, size_t bytes) {
    if (out_ptr == nullptr) return static_cast<int32_t>(cudaErrorInvalidValue);
    if (bytes == 0) {
        *out_ptr = nullptr;
        return 0;
    }
    return static_cast<int32_t>(cudaHostAlloc(out_ptr, bytes, cudaHostAllocDefault));
}

int32_t empqp_cuda_host_free(void* ptr) {
    if (ptr == nullptr) return 0;
    return static_cast<int32_t>(cudaFreeHost(ptr));
}

} /* extern "C" */
