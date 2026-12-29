#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace empqp_cuda_common {

static inline bool mul_overflow_size(size_t a, size_t b, size_t* out) {
    if (a != 0u && b > std::numeric_limits<size_t>::max() / a) {
        return true;
    }
    *out = a * b;
    return false;
}

static inline bool add_overflow_size(size_t a, size_t b, size_t* out) {
    if (b > std::numeric_limits<size_t>::max() - a) {
        return true;
    }
    *out = a + b;
    return false;
}

static inline bool checked_mul3_size(size_t a, size_t b, size_t c, size_t* out) {
    size_t tmp = 0u;
    if (mul_overflow_size(a, b, &tmp)) return true;
    return mul_overflow_size(tmp, c, out);
}

static inline bool checked_mul4_size(size_t a, size_t b, size_t c, size_t d, size_t* out) {
    size_t tmp = 0u;
    if (checked_mul3_size(a, b, c, &tmp)) return true;
    return mul_overflow_size(tmp, d, out);
}

static inline bool align16_checked(size_t x, size_t* out) {
    if (x > std::numeric_limits<size_t>::max() - 15u) {
        return true;
    }
    *out = (x + 15u) & ~static_cast<size_t>(15u);
    return false;
}

static inline bool checked_memcpy(void* dst, const void* src, size_t bytes) {
    if (bytes == 0u) return true;
    if (dst == nullptr || src == nullptr) return false;
    std::memcpy(dst, src, bytes);
    return true;
}

struct ScopedCudaDevice {
    int prev_dev = -1;
    bool need_restore = false;

    cudaError_t init(int target_dev) {
        int cur = -1;
        cudaError_t e = cudaGetDevice(&cur);
        if (e == cudaSuccess) {
            prev_dev = cur;
            if (cur == target_dev) return cudaSuccess;
            need_restore = true;
        }
        return cudaSetDevice(target_dev);
    }

    ~ScopedCudaDevice() {
        if (need_restore && prev_dev >= 0) {
            (void)cudaSetDevice(prev_dev);
        }
    }
};

static inline cudaError_t ensure_pinned(void** ptr, size_t* cap, size_t req_bytes) {
    if (req_bytes == 0u || *cap >= req_bytes) {
        return cudaSuccess;
    }
    if (*ptr != nullptr) {
        cudaFreeHost(*ptr);
        *ptr = nullptr;
        *cap = 0u;
    }
    cudaError_t err = cudaHostAlloc(ptr, req_bytes, cudaHostAllocDefault);
    if (err == cudaSuccess) {
        *cap = req_bytes;
    } else {
        *ptr = nullptr;
        *cap = 0u;
    }
    return err;
}

static inline cudaError_t ensure_device(void** ptr, size_t* cap, size_t req_bytes) {
    if (req_bytes == 0u || *cap >= req_bytes) {
        return cudaSuccess;
    }
    if (*ptr != nullptr) {
        cudaFree(*ptr);
        *ptr = nullptr;
        *cap = 0u;
    }
    cudaError_t err = cudaMalloc(ptr, req_bytes);
    if (err == cudaSuccess) {
        *cap = req_bytes;
    } else {
        *ptr = nullptr;
        *cap = 0u;
    }
    return err;
}

template <typename T>
static inline cudaError_t upload_dev_blob(
    std::vector<void*>& owned,
    const void* src_host,
    size_t bytes,
    uint64_t* vram_acc,
    const T** out_ptr
) {
    *out_ptr = nullptr;
    if (bytes == 0u) {
        return cudaSuccess;
    }
    if (src_host == nullptr) {
        return cudaErrorInvalidValue;
    }
    void* d_mem = nullptr;
    cudaError_t err = cudaMalloc(&d_mem, bytes);
    if (err != cudaSuccess) {
        return err;
    }
    err = cudaMemcpy(d_mem, src_host, bytes, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        cudaFree(d_mem);
        return err;
    }
    try {
        owned.push_back(d_mem);
    } catch (...) {
        cudaFree(d_mem);
        return cudaErrorMemoryAllocation;
    }
    if (vram_acc != nullptr) {
        *vram_acc += static_cast<uint64_t>(bytes);
    }
    *out_ptr = reinterpret_cast<const T*>(d_mem);
    return cudaSuccess;
}

static inline void free_owned_dev_ptrs(std::vector<void*>& owned) {
    for (void* p : owned) {
        if (p != nullptr) {
            cudaFree(p);
        }
    }
    owned.clear();
}

} /* namespace empqp_cuda_common */
