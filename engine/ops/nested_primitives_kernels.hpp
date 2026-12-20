// SPDX-License-Identifier: Apache-2.0
// Device helpers and GPU kernels for native Arrow-style nested & FIXED_VECTOR primitives.
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).
#pragma once

#include "tenzza_primitives_api.h"
#include "runtime/prim_compat.hpp"
#include "runtime/scratch_arena_pool.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace tenzza::ops::nested {

constexpr uint32_t kBlockThreads = 256u;
constexpr uint32_t kMaxGridBlocks = 65535u;
constexpr uint32_t kMaxNestDepth = 64u;
constexpr uint64_t kMaxU32 = static_cast<uint64_t>(std::numeric_limits<uint32_t>::max());
constexpr uint64_t kNullHash64 = 0xD6E8FEB86659FD93ULL;

struct alignas(16) U128Raw {
    uint64_t lo;
    uint64_t hi;
};
static_assert(sizeof(U128Raw) == sizeof(TenzzaI128), "U128Raw size mismatch");

inline bool HipFail(hipError_t err) {
    if (err == hipSuccess) return false;
    (void)hipGetLastError();
    return true;
}

inline uint32_t GridBlocksFor(uint64_t items) {
    if (items == 0ULL) return 0u;
    const uint64_t blocks = (items + kBlockThreads - 1ULL) / kBlockThreads;
    return static_cast<uint32_t>(blocks > kMaxGridBlocks ? kMaxGridBlocks : blocks);
}

__host__ __device__ __forceinline__ uint64_t NumBitmaskWords(uint64_t rows) {
    return (rows + 63ULL) >> 6u;
}

inline int32_t ValidateDevice(int32_t device_id) {
    int count = 0;
    if (HipFail(hipGetDeviceCount(&count)) || count <= 0 || device_id < 0 || device_id >= count ||
        HipFail(hipSetDevice(device_id))) {
        return TENZZA_PRIM_ERR_INVALID_ARG;
    }
    return TENZZA_PRIM_OK;
}

inline bool MulOverflowU64(uint64_t a, uint64_t b, uint64_t *out) {
    if (a != 0ULL && b > (std::numeric_limits<uint64_t>::max() / a)) return true;
    *out = a * b;
    return false;
}

inline uint32_t FixedScalarByteWidth(int32_t dtype) {
    switch (dtype) {
    case TENZZA_DTYPE_I8:
    case TENZZA_DTYPE_U8:
    case TENZZA_DTYPE_BOOL: return 1u;
    case TENZZA_DTYPE_I16:
    case TENZZA_DTYPE_U16:  return 2u;
    case TENZZA_DTYPE_I32:
    case TENZZA_DTYPE_U32:
    case TENZZA_DTYPE_F32:  return 4u;
    case TENZZA_DTYPE_I64:
    case TENZZA_DTYPE_U64:
    case TENZZA_DTYPE_F64:  return 8u;
    case TENZZA_DTYPE_I128: return 16u;
    default:                return 0u;
    }
}

struct DefaultStreamFence {
    hipEvent_t ev = nullptr;
    bool Wait(hipStream_t stream) {
        return !HipFail(hipEventCreateWithFlags(&ev, hipEventDisableTiming)) &&
               !HipFail(hipEventRecord(ev, nullptr)) &&
               !HipFail(hipStreamWaitEvent(stream, ev, 0u));
    }
    ~DefaultStreamFence() {
        if (ev != nullptr) (void)hipEventDestroy(ev);
    }
};

struct ScopedDeviceBuf {
    void *ptr = nullptr;
    int32_t device_id = 0;
    hipStream_t sync_stream = nullptr;

    explicit ScopedDeviceBuf(int32_t dev = 0, hipStream_t stream = nullptr)
        : device_id(dev), sync_stream(stream) {}
    ScopedDeviceBuf(const ScopedDeviceBuf &) = delete;
    ScopedDeviceBuf &operator=(const ScopedDeviceBuf &) = delete;
    ScopedDeviceBuf(ScopedDeviceBuf &&o) noexcept
        : ptr(o.ptr), device_id(o.device_id), sync_stream(o.sync_stream) {
        o.ptr = nullptr;
        o.sync_stream = nullptr;
    }
    ScopedDeviceBuf &operator=(ScopedDeviceBuf &&o) noexcept {
        if (this != &o) {
            Reset();
            ptr = o.ptr;
            device_id = o.device_id;
            sync_stream = o.sync_stream;
            o.ptr = nullptr;
            o.sync_stream = nullptr;
        }
        return *this;
    }
    bool Alloc(uint64_t bytes) {
        Reset();
        if (bytes == 0ULL) return true;
        return tenzza_device_alloc(bytes, &ptr, device_id) == TENZZA_PRIM_OK && ptr != nullptr;
    }
    void Reset() {
        if (ptr != nullptr) {
            if (sync_stream != nullptr) (void)hipStreamSynchronize(sync_stream);
            (void)tenzza_device_free(ptr, device_id);
            ptr = nullptr;
        }
    }
    void *Release() {
        void *out = ptr;
        ptr = nullptr;
        sync_stream = nullptr;
        return out;
    }
    template <typename T>
    T *As() const {
        return static_cast<T *>(ptr);
    }
    ~ScopedDeviceBuf() { Reset(); }
};

inline int32_t ExclusiveSumU32(const uint32_t *d_in, uint32_t *d_out, size_t count,
                               hipStream_t stream, int32_t device_id) {
    size_t temp_bytes = 0u;
    if (HipFail(tenzza::runtime::prim::ExclusiveSum(nullptr, temp_bytes, d_in, d_out, count,
                                                    nullptr))) {
        return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }
    ScopedDeviceBuf temp_buf(device_id, stream);
    const size_t alloc_bytes = (temp_bytes == 0u) ? 256u : temp_bytes;
    if (!temp_buf.Alloc(static_cast<uint64_t>(alloc_bytes))) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
    size_t exec_bytes = alloc_bytes;
    if (HipFail(tenzza::runtime::prim::ExclusiveSum(temp_buf.ptr, exec_bytes, d_in, d_out, count,
                                                    stream))) {
        return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }
    if (HipFail(hipStreamSynchronize(stream))) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    temp_buf.sync_stream = nullptr;
    return TENZZA_PRIM_OK;
}

// ---------------------------------------------------------------------------
// Portable Device Helpers (wave32/wave64 safe)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void PackBlockValidBits(uint8_t *s_valid, uint8_t vf, uint64_t block_row,
                                                   uint64_t total_rows, uint64_t *dst_valid,
                                                   uint32_t *d_any_null) {
    const uint32_t tid = threadIdx.x;
    s_valid[tid] = vf;
    __syncthreads();
    if (tid < 4u) {
        const uint64_t word_idx = (block_row >> 6u) + static_cast<uint64_t>(tid);
        const uint64_t base_row = word_idx << 6u;
        if (base_row < total_rows) {
            uint64_t word = 0ULL;
            const uint32_t base = tid * 64u;
            const uint64_t rem = total_rows - base_row;
            const uint32_t lim = (rem < 64ULL) ? static_cast<uint32_t>(rem) : 64u;
            bool any_zero = false;
            for (uint32_t b = 0u; b < lim; ++b) {
                if (s_valid[base + b] != 0u) {
                    word |= (1ULL << b);
                } else {
                    any_zero = true;
                }
            }
            if (dst_valid != nullptr) dst_valid[word_idx] = word;
            if (any_zero && d_any_null != nullptr) atomicOr(d_any_null, 1u);
        }
    }
    __syncthreads();
}

__device__ __forceinline__ uint64_t UpperBoundRowIdx(const uint32_t *offs, uint64_t num_rows,
                                                     uint32_t target) {
    uint64_t lo = 0ULL;
    uint64_t hi = num_rows + 1ULL;
    while (lo < hi) {
        const uint64_t mid = lo + ((hi - lo) >> 1u);
        if (offs[mid] <= target) {
            lo = mid + 1ULL;
        } else {
            hi = mid;
        }
    }
    return (lo > 0ULL) ? (lo - 1ULL) : 0ULL;
}

__device__ __forceinline__ uint64_t SplitMix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27u)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31u);
}

__device__ __forceinline__ uint64_t CombineHash64(uint64_t h, uint64_t v) {
    return SplitMix64(h ^ (v + 0x9E3779B97F4A7C15ULL + (h << 6u) + (h >> 2u)));
}

__device__ __forceinline__ uint64_t HashBytes64Dev(const uint8_t *ptr, uint32_t len) {
    uint64_t h = SplitMix64(0x243F6A8885A308D3ULL ^ static_cast<uint64_t>(len));
    uint32_t i = 0u;
    for (; i + 8u <= len; i += 8u) {
        uint64_t w = 0ULL;
        __builtin_memcpy(&w, ptr + i, 8u);
        h = CombineHash64(h, w);
    }
    if (i < len) {
        uint64_t tail = 0ULL;
        for (uint32_t k = 0u; i + k < len; ++k) {
            tail |= static_cast<uint64_t>(ptr[i + k]) << (k * 8u);
        }
        h = CombineHash64(h, tail);
    }
    return h;
}

struct LeafVarcharDev {
    const uint8_t *d_bytes = nullptr;
    const uint32_t *d_offs = nullptr;
    const uint32_t *d_lens = nullptr;
    const uint64_t *d_valid_bits = nullptr;
    const uint32_t *d_dict_codes = nullptr;
    const uint64_t *d_dict_valid_bits = nullptr;
    const int32_t *d_indexed_row_ids = nullptr;
    uint64_t row_count = 0ULL;
    uint32_t dict_cardinality = 0u;
    uint8_t is_transient_dict = 0u;
    uint8_t indexed_allow_null = 0u;
};

inline int32_t MakeLeafVarcharDev(const TenzzaColumnView &v, LeafVarcharDev &out) {
    out = LeafVarcharDev{};
    if (v.dtype != TENZZA_DTYPE_VARCHAR) return TENZZA_PRIM_ERR_UNSUPPORTED_DTYPE;
    out.row_count = v.row_count;
    out.d_indexed_row_ids = v.d_indexed_row_ids;
    out.indexed_allow_null = v.indexed_allow_null_sentinel;
    if (v.storage_kind == TENZZA_STORAGE_FLAT) {
        if (v.row_count > 0ULL && (!v.d_offs || (v.byte_count > 0ULL && !v.d_data))) {
            return TENZZA_PRIM_ERR_INVALID_ARG;
        }
        out.d_bytes = static_cast<const uint8_t *>(v.d_data);
        out.d_offs = v.d_offs;
        out.d_lens = v.d_lens;
        out.d_valid_bits = v.d_valid_bits;
        out.is_transient_dict = 0u;
        return TENZZA_PRIM_OK;
    }
    if (v.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT) {
        if (v.row_count > 0ULL && !v.d_dict_codes) return TENZZA_PRIM_ERR_INVALID_ARG;
        if (v.dict_cardinality > 0u && (!v.d_offs || (v.byte_count > 0ULL && !v.d_data))) {
            return TENZZA_PRIM_ERR_INVALID_ARG;
        }
        out.d_bytes = static_cast<const uint8_t *>(v.d_data);
        out.d_offs = v.d_offs;
        out.d_lens = v.d_lens;
        out.d_valid_bits = v.d_valid_bits;
        out.d_dict_codes = v.d_dict_codes;
        out.d_dict_valid_bits = v.d_dict_valid_bits;
        out.dict_cardinality = v.dict_cardinality;
        out.is_transient_dict = 1u;
        return TENZZA_PRIM_OK;
    }
    return TENZZA_PRIM_ERR_UNSUPPORTED_DTYPE;
}

__device__ __forceinline__ bool ReadLeafVarcharSpanDev(const LeafVarcharDev &src, uint64_t row,
                                                       const uint8_t *&ptr_out,
                                                       uint32_t &len_out) {
    ptr_out = nullptr;
    len_out = 0u;
    uint64_t eff_row = row;
    if (src.d_indexed_row_ids != nullptr) {
        const int32_t mapped = src.d_indexed_row_ids[row];
        if (mapped < 0) return false;
        eff_row = static_cast<uint64_t>(mapped);
    }
    if (!tenzza::runtime::prim::BitmaskRowValid(src.d_valid_bits, eff_row)) return false;
    if (src.is_transient_dict != 0u) {
        const uint32_t code = src.d_dict_codes[eff_row];
        if (code == 0xFFFFFFFFu || code >= src.dict_cardinality) return false;
        if (!tenzza::runtime::prim::BitmaskRowValid(src.d_dict_valid_bits, code)) return false;
        const uint32_t off = src.d_offs[code];
        const uint32_t len = (src.d_lens != nullptr) ? src.d_lens[code]
                                                     : (src.d_offs[code + 1u] - off);
        ptr_out = (len > 0u && src.d_bytes != nullptr) ? (src.d_bytes + off) : nullptr;
        len_out = len;
        return true;
    }
    const uint32_t off = src.d_offs[eff_row];
    const uint32_t len = (src.d_lens != nullptr) ? src.d_lens[eff_row]
                                                 : (src.d_offs[eff_row + 1ULL] - off);
    ptr_out = (len > 0u && src.d_bytes != nullptr) ? (src.d_bytes + off) : nullptr;
    len_out = len;
    return true;
}

__device__ __forceinline__ void WriteBigEndianU16(uint8_t *dst, uint16_t v) {
    dst[0] = static_cast<uint8_t>(v >> 8u);
    dst[1] = static_cast<uint8_t>(v & 0xFFu);
}

__device__ __forceinline__ void WriteBigEndianU32(uint8_t *dst, uint32_t v) {
    dst[0] = static_cast<uint8_t>(v >> 24u);
    dst[1] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
    dst[2] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    dst[3] = static_cast<uint8_t>(v & 0xFFu);
}

__device__ __forceinline__ void WriteBigEndianU64(uint8_t *dst, uint64_t v) {
    dst[0] = static_cast<uint8_t>(v >> 56u);
    dst[1] = static_cast<uint8_t>((v >> 48u) & 0xFFULL);
    dst[2] = static_cast<uint8_t>((v >> 40u) & 0xFFULL);
    dst[3] = static_cast<uint8_t>((v >> 32u) & 0xFFULL);
    dst[4] = static_cast<uint8_t>((v >> 24u) & 0xFFULL);
    dst[5] = static_cast<uint8_t>((v >> 16u) & 0xFFULL);
    dst[6] = static_cast<uint8_t>((v >> 8u) & 0xFFULL);
    dst[7] = static_cast<uint8_t>(v & 0xFFULL);
}

__device__ __forceinline__ void EncodeScalarCanonicalBytes(int32_t dtype, const void *d_data,
                                                           uint64_t elem_idx, uint8_t *dst) {
    switch (dtype) {
    case TENZZA_DTYPE_I8: {
        const uint8_t u = static_cast<const uint8_t *>(d_data)[elem_idx];
        dst[0] = static_cast<uint8_t>(u ^ 0x80u);
        break;
    }
    case TENZZA_DTYPE_U8:
        dst[0] = static_cast<const uint8_t *>(d_data)[elem_idx];
        break;
    case TENZZA_DTYPE_BOOL:
        dst[0] = (static_cast<const uint8_t *>(d_data)[elem_idx] != 0u) ? 1u : 0u;
        break;
    case TENZZA_DTYPE_I16: {
        const uint16_t u = static_cast<const uint16_t *>(d_data)[elem_idx];
        WriteBigEndianU16(dst, static_cast<uint16_t>(u ^ 0x8000u));
        break;
    }
    case TENZZA_DTYPE_U16:
        WriteBigEndianU16(dst, static_cast<const uint16_t *>(d_data)[elem_idx]);
        break;
    case TENZZA_DTYPE_I32: {
        const uint32_t u = static_cast<const uint32_t *>(d_data)[elem_idx];
        WriteBigEndianU32(dst, u ^ 0x80000000u);
        break;
    }
    case TENZZA_DTYPE_U32:
        WriteBigEndianU32(dst, static_cast<const uint32_t *>(d_data)[elem_idx]);
        break;
    case TENZZA_DTYPE_F32: {
        const float f = static_cast<const float *>(d_data)[elem_idx];
        WriteBigEndianU32(dst, tenzza::runtime::prim::FloatToCanonicalOrderKey(f));
        break;
    }
    case TENZZA_DTYPE_I64: {
        const uint64_t u = static_cast<const uint64_t *>(d_data)[elem_idx];
        WriteBigEndianU64(dst, u ^ 0x8000000000000000ULL);
        break;
    }
    case TENZZA_DTYPE_U64:
        WriteBigEndianU64(dst, static_cast<const uint64_t *>(d_data)[elem_idx]);
        break;
    case TENZZA_DTYPE_F64: {
        const double d = static_cast<const double *>(d_data)[elem_idx];
        WriteBigEndianU64(dst, tenzza::runtime::prim::DoubleToCanonicalOrderKey(d));
        break;
    }
    case TENZZA_DTYPE_I128: {
        const TenzzaI128 v = static_cast<const TenzzaI128 *>(d_data)[elem_idx];
        WriteBigEndianU64(dst, static_cast<uint64_t>(v.hi) ^ 0x8000000000000000ULL);
        WriteBigEndianU64(dst + 8u, v.lo);
        break;
    }
    default:
        break;
    }
}

__device__ __forceinline__ uint64_t HashScalarCanonicalDev(int32_t dtype, const void *d_data,
                                                           uint64_t elem_idx) {
    switch (dtype) {
    case TENZZA_DTYPE_I8:
        return SplitMix64(static_cast<uint64_t>(
            static_cast<int64_t>(static_cast<const int8_t *>(d_data)[elem_idx])));
    case TENZZA_DTYPE_U8:
        return SplitMix64(static_cast<uint64_t>(static_cast<const uint8_t *>(d_data)[elem_idx]));
    case TENZZA_DTYPE_BOOL:
        return SplitMix64(
            (static_cast<const uint8_t *>(d_data)[elem_idx] != 0u) ? 1ULL : 0ULL);
    case TENZZA_DTYPE_I16:
        return SplitMix64(static_cast<uint64_t>(
            static_cast<int64_t>(static_cast<const int16_t *>(d_data)[elem_idx])));
    case TENZZA_DTYPE_U16:
        return SplitMix64(static_cast<uint64_t>(static_cast<const uint16_t *>(d_data)[elem_idx]));
    case TENZZA_DTYPE_I32:
        return SplitMix64(static_cast<uint64_t>(
            static_cast<int64_t>(static_cast<const int32_t *>(d_data)[elem_idx])));
    case TENZZA_DTYPE_U32:
        return SplitMix64(static_cast<uint64_t>(static_cast<const uint32_t *>(d_data)[elem_idx]));
    case TENZZA_DTYPE_F32: {
        const float f = static_cast<const float *>(d_data)[elem_idx];
        return SplitMix64(static_cast<uint64_t>(tenzza::runtime::prim::FloatToCanonicalOrderKey(f)));
    }
    case TENZZA_DTYPE_I64:
        return SplitMix64(static_cast<const uint64_t *>(d_data)[elem_idx]);
    case TENZZA_DTYPE_U64:
        return SplitMix64(static_cast<const uint64_t *>(d_data)[elem_idx]);
    case TENZZA_DTYPE_F64: {
        const double d = static_cast<const double *>(d_data)[elem_idx];
        return SplitMix64(tenzza::runtime::prim::DoubleToCanonicalOrderKey(d));
    }
    case TENZZA_DTYPE_I128: {
        const TenzzaI128 v = static_cast<const TenzzaI128 *>(d_data)[elem_idx];
        return CombineHash64(SplitMix64(static_cast<uint64_t>(v.hi)), SplitMix64(v.lo));
    }
    default:
        return 0ULL;
    }
}

// ---------------------------------------------------------------------------
// Section 1: Recursive Bit-Exact Gather Kernels
// ---------------------------------------------------------------------------

struct GatherMetaDev {
    uint32_t oob;
    uint32_t any_null;
    uint32_t max_len;
    uint32_t _pad;
    unsigned long long total_items;
};
static_assert(sizeof(GatherMetaDev) == 24u, "GatherMetaDev size");

__global__ __launch_bounds__(kBlockThreads) void GatherValidityOnlyKernel(
    const uint64_t *__restrict__ src_valid, uint64_t src_rows,
    const int32_t *__restrict__ src_ind, uint8_t src_ind_allow_null,
    const int32_t *__restrict__ d_row_ids, uint64_t out_rows, uint8_t allow_null_sentinel,
    uint64_t *__restrict__ dst_valid, GatherMetaDev *__restrict__ d_meta) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint32_t local_oob = 0u;

    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < out_rows; block_row += stride) {
        const uint64_t i = block_row + tid;
        uint8_t vf = 0u;
        if (i < out_rows) {
            const int32_t rid = d_row_ids[i];
            if (rid < 0) {
                if (allow_null_sentinel == 0u) local_oob = 1u;
            } else if (static_cast<uint64_t>(rid) >= src_rows) {
                local_oob = 1u;
            } else {
                uint64_t eff_r = static_cast<uint64_t>(rid);
                bool ok = true;
                if (src_ind != nullptr) {
                    const int32_t m = src_ind[eff_r];
                    if (m < 0) {
                        if (src_ind_allow_null == 0u) local_oob = 1u;
                        ok = false;
                    } else {
                        eff_r = static_cast<uint64_t>(m);
                    }
                }
                if (ok && tenzza::runtime::prim::BitmaskRowValid(src_valid, eff_r)) vf = 1u;
            }
        }
        PackBlockValidBits(s_valid, vf, block_row, out_rows, dst_valid, &d_meta->any_null);
    }
    if (local_oob != 0u) atomicOr(&d_meta->oob, 1u);
}

template <typename RawT>
__global__ __launch_bounds__(kBlockThreads) void GatherLeafFixedRawKernel(
    const RawT *__restrict__ src_data, const uint64_t *__restrict__ src_valid, uint64_t src_rows,
    const int32_t *__restrict__ src_ind, uint8_t src_ind_allow_null,
    const int32_t *__restrict__ d_row_ids, uint64_t out_rows, uint8_t allow_null_sentinel,
    RawT *__restrict__ dst_data, uint64_t *__restrict__ dst_valid,
    GatherMetaDev *__restrict__ d_meta) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint32_t local_oob = 0u;

    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < out_rows; block_row += stride) {
        const uint64_t i = block_row + tid;
        uint8_t vf = 0u;
        if (i < out_rows) {
            RawT val{};
            const int32_t rid = d_row_ids[i];
            if (rid < 0) {
                if (allow_null_sentinel == 0u) local_oob = 1u;
            } else if (static_cast<uint64_t>(rid) >= src_rows) {
                local_oob = 1u;
            } else {
                uint64_t eff_r = static_cast<uint64_t>(rid);
                bool ok = true;
                if (src_ind != nullptr) {
                    const int32_t m = src_ind[eff_r];
                    if (m < 0) {
                        if (src_ind_allow_null == 0u) local_oob = 1u;
                        ok = false;
                    } else {
                        eff_r = static_cast<uint64_t>(m);
                    }
                }
                if (ok && tenzza::runtime::prim::BitmaskRowValid(src_valid, eff_r)) {
                    val = src_data[eff_r];
                    vf = 1u;
                }
            }
            dst_data[i] = val;
        }
        PackBlockValidBits(s_valid, vf, block_row, out_rows, dst_valid, &d_meta->any_null);
    }
    if (local_oob != 0u) atomicOr(&d_meta->oob, 1u);
}

template <typename RawT>
__global__ __launch_bounds__(kBlockThreads) void GatherFixedVectorRawKernel(
    const RawT *__restrict__ src_data, const uint64_t *__restrict__ src_valid, uint64_t src_rows,
    uint32_t dim, const int32_t *__restrict__ d_row_ids, uint64_t total_elems,
    RawT *__restrict__ dst_data) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total_elems; idx += stride) {
        const uint64_t out_r = idx / static_cast<uint64_t>(dim);
        const uint32_t d = static_cast<uint32_t>(idx - out_r * static_cast<uint64_t>(dim));
        const int32_t rid = d_row_ids[out_r];
        RawT val{};
        if (rid >= 0 && static_cast<uint64_t>(rid) < src_rows &&
            tenzza::runtime::prim::BitmaskRowValid(src_valid, static_cast<uint64_t>(rid))) {
            val = src_data[static_cast<uint64_t>(rid) * static_cast<uint64_t>(dim) + d];
        }
        dst_data[idx] = val;
    }
}

__global__ __launch_bounds__(kBlockThreads) void GatherLeafVarcharMetaKernel(
    LeafVarcharDev src, const int32_t *__restrict__ d_row_ids, uint64_t out_rows,
    uint8_t allow_null_sentinel, uint32_t *__restrict__ d_lens, uint64_t *__restrict__ dst_valid,
    GatherMetaDev *__restrict__ d_meta) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ uint64_t s_bytes[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint32_t local_oob = 0u;
    uint32_t local_max = 0u;
    uint64_t local_bytes = 0ULL;

    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < out_rows; block_row += stride) {
        const uint64_t i = block_row + tid;
        uint8_t vf = 0u;
        if (i < out_rows) {
            uint32_t len = 0u;
            const int32_t rid = d_row_ids[i];
            if (rid < 0) {
                if (allow_null_sentinel == 0u) local_oob = 1u;
            } else if (static_cast<uint64_t>(rid) >= src.row_count) {
                local_oob = 1u;
            } else {
                const uint8_t *sp = nullptr;
                if (ReadLeafVarcharSpanDev(src, static_cast<uint64_t>(rid), sp, len)) {
                    vf = 1u;
                    local_bytes += static_cast<uint64_t>(len);
                    if (len > local_max) local_max = len;
                }
            }
            d_lens[i] = len;
        }
        PackBlockValidBits(s_valid, vf, block_row, out_rows, dst_valid, &d_meta->any_null);
    }
    if (blockIdx.x == 0u && tid == 0u) d_lens[out_rows] = 0u;
    if (local_oob != 0u) atomicOr(&d_meta->oob, 1u);
    if (local_max > 0u) atomicMax(&d_meta->max_len, local_max);

    s_bytes[tid] = local_bytes;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) s_bytes[tid] += s_bytes[tid + s];
        __syncthreads();
    }
    if (tid == 0u && s_bytes[0] > 0ULL) {
        atomicAdd(&d_meta->total_items, static_cast<unsigned long long>(s_bytes[0]));
    }
}

__global__ __launch_bounds__(kBlockThreads) void GatherLeafVarcharCopyRowKernel(
    LeafVarcharDev src, const int32_t *__restrict__ d_row_ids,
    const uint32_t *__restrict__ dst_offs, const uint32_t *__restrict__ dst_lens, uint64_t out_rows,
    uint8_t *__restrict__ dst_bytes) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < out_rows;
         i += stride) {
        const uint32_t len = dst_lens[i];
        if (len == 0u) continue;
        const int32_t rid = d_row_ids[i];
        const uint8_t *sp = nullptr;
        uint32_t slen = 0u;
        if (!ReadLeafVarcharSpanDev(src, static_cast<uint64_t>(rid), sp, slen) || !sp) continue;
        uint8_t *dp = dst_bytes + dst_offs[i];
        for (uint32_t k = 0u; k < len; ++k) dp[k] = sp[k];
    }
}

__global__ __launch_bounds__(kBlockThreads) void GatherLeafVarcharCopyByteKernel(
    LeafVarcharDev src, const int32_t *__restrict__ d_row_ids,
    const uint32_t *__restrict__ dst_offs, uint64_t out_rows, uint64_t total_bytes,
    uint8_t *__restrict__ dst_bytes) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t b = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; b < total_bytes;
         b += stride) {
        const uint64_t i = UpperBoundRowIdx(dst_offs, out_rows, static_cast<uint32_t>(b));
        const uint32_t local_b = static_cast<uint32_t>(b) - dst_offs[i];
        const int32_t rid = d_row_ids[i];
        const uint8_t *sp = nullptr;
        uint32_t slen = 0u;
        if (ReadLeafVarcharSpanDev(src, static_cast<uint64_t>(rid), sp, slen) && sp != nullptr) {
            dst_bytes[b] = sp[local_b];
        }
    }
}

__global__ __launch_bounds__(kBlockThreads) void ListGatherMetaKernel(
    const uint32_t *__restrict__ src_offs, const uint64_t *__restrict__ src_valid,
    uint64_t src_rows, uint64_t child_rows, const int32_t *__restrict__ d_row_ids,
    uint64_t out_rows, uint8_t allow_null_sentinel, uint32_t *__restrict__ d_lens,
    uint64_t *__restrict__ dst_valid, GatherMetaDev *__restrict__ d_meta) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ uint64_t s_elems[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint32_t local_oob = 0u;
    uint64_t local_elems = 0ULL;

    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < out_rows; block_row += stride) {
        const uint64_t i = block_row + tid;
        uint8_t vf = 0u;
        if (i < out_rows) {
            uint32_t len = 0u;
            const int32_t rid = d_row_ids[i];
            if (rid < 0) {
                if (allow_null_sentinel == 0u) local_oob = 1u;
            } else if (static_cast<uint64_t>(rid) >= src_rows) {
                local_oob = 1u;
            } else if (tenzza::runtime::prim::BitmaskRowValid(src_valid, static_cast<uint64_t>(rid))) {
                const uint32_t s0 = src_offs[rid];
                const uint32_t s1 = src_offs[rid + 1];
                if (s1 < s0 || static_cast<uint64_t>(s1) > child_rows) {
                    local_oob = 1u;
                } else {
                    vf = 1u;
                    len = s1 - s0;
                    local_elems += static_cast<uint64_t>(len);
                }
            }
            d_lens[i] = len;
        }
        PackBlockValidBits(s_valid, vf, block_row, out_rows, dst_valid, &d_meta->any_null);
    }
    if (blockIdx.x == 0u && tid == 0u) d_lens[out_rows] = 0u;
    if (local_oob != 0u) atomicOr(&d_meta->oob, 1u);

    s_elems[tid] = local_elems;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) s_elems[tid] += s_elems[tid + s];
        __syncthreads();
    }
    if (tid == 0u && s_elems[0] > 0ULL) {
        atomicAdd(&d_meta->total_items, static_cast<unsigned long long>(s_elems[0]));
    }
}

__global__ __launch_bounds__(kBlockThreads) void BuildListChildGatherIdsKernel(
    const uint32_t *__restrict__ src_offs, const int32_t *__restrict__ d_row_ids,
    const uint32_t *__restrict__ dst_offs, uint64_t out_rows, uint64_t total_child_elems,
    int32_t *__restrict__ d_child_ids) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t e = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         e < total_child_elems; e += stride) {
        const uint64_t i = UpperBoundRowIdx(dst_offs, out_rows, static_cast<uint32_t>(e));
        const uint32_t j = static_cast<uint32_t>(e) - dst_offs[i];
        const int32_t src_row = d_row_ids[i];
        d_child_ids[e] = static_cast<int32_t>(src_offs[src_row] + j);
    }
}

// ---------------------------------------------------------------------------
// Section 2: Recursive DuckDB 1.3.0 Canonical Sort-Key Encoder Kernels
// ---------------------------------------------------------------------------

struct EncodedBuf {
    ScopedDeviceBuf bytes;
    ScopedDeviceBuf offs;
    ScopedDeviceBuf lens;
    ScopedDeviceBuf valid_bits;
    uint64_t row_count = 0ULL;
    uint64_t total_bytes = 0ULL;
    uint8_t has_nulls = 0u;

    EncodedBuf(int32_t dev, hipStream_t stream)
        : bytes(dev, stream), offs(dev, stream), lens(dev, stream), valid_bits(dev, stream) {}
};

__global__ __launch_bounds__(kBlockThreads) void EncodeFixedScalarLenKernel(
    const uint64_t *__restrict__ src_valid, const int32_t *__restrict__ src_ind,
    uint8_t src_ind_allow_null, uint64_t row_count, uint32_t elem_bytes, uint8_t is_top_level,
    uint32_t *__restrict__ d_lens, uint64_t *__restrict__ dst_valid,
    GatherMetaDev *__restrict__ d_meta) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ uint64_t s_bytes[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint64_t local_bytes = 0ULL;
    uint32_t local_oob = 0u;

    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < row_count; block_row += stride) {
        const uint64_t r = block_row + tid;
        uint8_t vf = 0u;
        if (r < row_count) {
            uint64_t eff_r = r;
            bool ok = true;
            if (src_ind != nullptr) {
                const int32_t m = src_ind[r];
                if (m < 0) {
                    if (src_ind_allow_null == 0u) local_oob = 1u;
                    ok = false;
                } else {
                    eff_r = static_cast<uint64_t>(m);
                }
            }
            if (ok && tenzza::runtime::prim::BitmaskRowValid(src_valid, eff_r)) vf = 1u;
            const uint32_t len = (is_top_level != 0u)
                                     ? ((vf != 0u) ? elem_bytes : 0u)
                                     : ((vf != 0u) ? (1u + elem_bytes) : 1u);
            d_lens[r] = len;
            local_bytes += static_cast<uint64_t>(len);
        }
        if (is_top_level != 0u) {
            PackBlockValidBits(s_valid, vf, block_row, row_count, dst_valid, &d_meta->any_null);
        }
    }
    if (blockIdx.x == 0u && tid == 0u) d_lens[row_count] = 0u;
    if (local_oob != 0u) atomicOr(&d_meta->oob, 1u);

    s_bytes[tid] = local_bytes;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) s_bytes[tid] += s_bytes[tid + s];
        __syncthreads();
    }
    if (tid == 0u && s_bytes[0] > 0ULL) {
        atomicAdd(&d_meta->total_items, static_cast<unsigned long long>(s_bytes[0]));
    }
}

__global__ __launch_bounds__(kBlockThreads) void EncodeFixedScalarWriteKernel(
    const void *__restrict__ src_data, const uint64_t *__restrict__ src_valid,
    const int32_t *__restrict__ src_ind, int32_t dtype, uint64_t row_count, uint8_t is_top_level,
    const uint32_t *__restrict__ dst_offs, uint8_t *__restrict__ dst_bytes) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; r < row_count;
         r += stride) {
        uint64_t eff_r = r;
        bool valid = true;
        if (src_ind != nullptr) {
            const int32_t m = src_ind[r];
            if (m < 0) {
                valid = false;
            } else {
                eff_r = static_cast<uint64_t>(m);
            }
        }
        if (valid) valid = tenzza::runtime::prim::BitmaskRowValid(src_valid, eff_r);
        uint8_t *dp = dst_bytes + dst_offs[r];
        if (!valid) {
            if (is_top_level == 0u) dp[0] = 0x02u;
            continue;
        }
        if (is_top_level == 0u) {
            dp[0] = 0x01u;
            dp += 1u;
        }
        EncodeScalarCanonicalBytes(dtype, src_data, eff_r, dp);
    }
}

__global__ __launch_bounds__(kBlockThreads) void GatherFixedVectorElemValidKernel(
    const uint64_t *__restrict__ src_elem_valid, const uint64_t *__restrict__ src_row_valid,
    uint64_t src_rows, uint32_t dim, const int32_t *__restrict__ d_row_ids, uint64_t out_rows,
    uint64_t *__restrict__ dst_elem_valid) {
    const uint64_t total_elems = out_rows * static_cast<uint64_t>(dim);
    const uint64_t num_words = (total_elems + 63ULL) >> 6u;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t w = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         w < num_words; w += stride) {
        uint64_t mask = 0ULL;
        const uint64_t base_e = w << 6u;
        const uint32_t limit = (base_e + 64ULL <= total_elems)
                                   ? 64u
                                   : static_cast<uint32_t>(total_elems - base_e);
        for (uint32_t b = 0u; b < limit; ++b) {
            const uint64_t e = base_e + static_cast<uint64_t>(b);
            const uint64_t out_r = e / static_cast<uint64_t>(dim);
            const uint32_t d = static_cast<uint32_t>(e - out_r * static_cast<uint64_t>(dim));
            const int32_t rid = d_row_ids[out_r];
            if (rid >= 0 && static_cast<uint64_t>(rid) < src_rows &&
                tenzza::runtime::prim::BitmaskRowValid(src_row_valid, static_cast<uint64_t>(rid))) {
                const uint64_t src_e =
                    static_cast<uint64_t>(rid) * static_cast<uint64_t>(dim) + static_cast<uint64_t>(d);
                if (tenzza::runtime::prim::BitmaskRowValid(src_elem_valid, src_e)) {
                    mask |= (1ULL << b);
                }
            }
        }
        dst_elem_valid[w] = mask;
    }
}

__global__ __launch_bounds__(kBlockThreads) void EncodeFixedVectorWriteKernel(
    const void *__restrict__ src_data, const uint64_t *__restrict__ src_valid,
    const uint64_t *__restrict__ src_elem_valid, int32_t elem_dtype, uint32_t elem_width,
    uint32_t dim, uint64_t row_count, uint8_t is_top_level,
    const uint32_t *__restrict__ dst_offs, uint8_t *__restrict__ dst_bytes) {
    const uint64_t total_elems = row_count * static_cast<uint64_t>(dim);
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    const size_t elem_slot = static_cast<size_t>(elem_width) + 1u;
    for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total_elems; idx += stride) {
        const uint64_t r = idx / static_cast<uint64_t>(dim);
        const uint32_t d = static_cast<uint32_t>(idx - r * static_cast<uint64_t>(dim));
        const bool valid = tenzza::runtime::prim::BitmaskRowValid(src_valid, r);
        uint8_t *row_dst = dst_bytes + dst_offs[r];
        if (!valid) {
            if (d == 0u && is_top_level == 0u) row_dst[0] = 0x02u;
            continue;
        }
        if (d == 0u && is_top_level == 0u) row_dst[0] = 0x01u;
        uint8_t *elem_dst = row_dst + (is_top_level == 0u ? 1u : 0u) +
                            static_cast<size_t>(d) * elem_slot;
        const bool elem_ok = tenzza::runtime::prim::BitmaskRowValid(src_elem_valid, idx);
        if (elem_ok) {
            elem_dst[0] = 0x01u;
            EncodeScalarCanonicalBytes(elem_dtype, src_data, idx, elem_dst + 1u);
        } else {
            elem_dst[0] = 0x02u;
            for (uint32_t k = 0u; k < elem_width; ++k) elem_dst[1u + k] = 0u;
        }
    }
}

__global__ __launch_bounds__(kBlockThreads) void EncodeVarcharLenKernel(
    LeafVarcharDev src, uint64_t row_count, uint8_t is_top_level, uint32_t *__restrict__ d_lens,
    uint64_t *__restrict__ dst_valid, GatherMetaDev *__restrict__ d_meta) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ uint64_t s_bytes[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint64_t local_bytes = 0ULL;

    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < row_count; block_row += stride) {
        const uint64_t r = block_row + tid;
        uint8_t vf = 0u;
        if (r < row_count) {
            const uint8_t *sp = nullptr;
            uint32_t slen = 0u;
            uint32_t enc_len = (is_top_level != 0u) ? 0u : 1u;
            if (ReadLeafVarcharSpanDev(src, r, sp, slen)) {
                vf = 1u;
                uint64_t zcnt = 0ULL;
                for (uint32_t k = 0u; k < slen; ++k) {
                    if (sp[k] == 0x00u) ++zcnt;
                }
                const uint64_t full = (is_top_level != 0u ? 0ULL : 1ULL) +
                                      static_cast<uint64_t>(slen) + zcnt + 2ULL;
                if (full > kMaxU32) {
                    atomicOr(&d_meta->oob, 1u);
                    enc_len = 0u;
                } else {
                    enc_len = static_cast<uint32_t>(full);
                }
            }
            d_lens[r] = enc_len;
            local_bytes += static_cast<uint64_t>(enc_len);
        }
        if (is_top_level != 0u) {
            PackBlockValidBits(s_valid, vf, block_row, row_count, dst_valid, &d_meta->any_null);
        }
    }
    if (blockIdx.x == 0u && tid == 0u) d_lens[row_count] = 0u;

    s_bytes[tid] = local_bytes;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) s_bytes[tid] += s_bytes[tid + s];
        __syncthreads();
    }
    if (tid == 0u && s_bytes[0] > 0ULL) {
        atomicAdd(&d_meta->total_items, static_cast<unsigned long long>(s_bytes[0]));
    }
}

__global__ __launch_bounds__(kBlockThreads) void EncodeVarcharWriteKernel(
    LeafVarcharDev src, uint64_t row_count, uint8_t is_top_level,
    const uint32_t *__restrict__ dst_offs, uint8_t *__restrict__ dst_bytes) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; r < row_count;
         r += stride) {
        const uint8_t *sp = nullptr;
        uint32_t slen = 0u;
        uint8_t *dp = dst_bytes + dst_offs[r];
        if (!ReadLeafVarcharSpanDev(src, r, sp, slen)) {
            if (is_top_level == 0u) dp[0] = 0x02u;
            continue;
        }
        uint32_t pos = 0u;
        if (is_top_level == 0u) dp[pos++] = 0x01u;
        for (uint32_t k = 0u; k < slen; ++k) {
            const uint8_t c = sp[k];
            if (c == 0x00u) {
                dp[pos++] = 0x00u;
                dp[pos++] = 0xFFu;
            } else {
                dp[pos++] = c;
            }
        }
        dp[pos++] = 0x00u;
        dp[pos++] = 0x00u;
    }
}

__global__ __launch_bounds__(kBlockThreads) void EncodeListLenKernel(
    const uint32_t *__restrict__ list_offs, const uint64_t *__restrict__ list_valid,
    uint64_t row_count, uint64_t child_rows, const uint32_t *__restrict__ child_enc_offs,
    uint8_t is_top_level, uint32_t *__restrict__ d_lens, uint64_t *__restrict__ dst_valid,
    GatherMetaDev *__restrict__ d_meta) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ uint64_t s_bytes[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint64_t local_bytes = 0ULL;
    uint32_t local_oob = 0u;

    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < row_count; block_row += stride) {
        const uint64_t r = block_row + tid;
        uint8_t vf = 0u;
        if (r < row_count) {
            uint32_t enc_len = (is_top_level != 0u) ? 0u : 1u;
            if (tenzza::runtime::prim::BitmaskRowValid(list_valid, r)) {
                const uint32_t s0 = list_offs[r];
                const uint32_t s1 = list_offs[r + 1ULL];
                if (s1 < s0 || static_cast<uint64_t>(s1) > child_rows) {
                    local_oob = 1u;
                    enc_len = 0u;
                } else {
                    vf = 1u;
                    const uint64_t payload =
                        static_cast<uint64_t>(child_enc_offs[s1] - child_enc_offs[s0]);
                    const uint64_t full = payload + 1ULL + (is_top_level != 0u ? 0ULL : 1ULL);
                    if (full > kMaxU32) {
                        local_oob = 1u;
                        enc_len = 0u;
                    } else {
                        enc_len = static_cast<uint32_t>(full);
                    }
                }
            }
            d_lens[r] = enc_len;
            local_bytes += static_cast<uint64_t>(enc_len);
        }
        if (is_top_level != 0u) {
            PackBlockValidBits(s_valid, vf, block_row, row_count, dst_valid, &d_meta->any_null);
        }
    }
    if (blockIdx.x == 0u && tid == 0u) d_lens[row_count] = 0u;
    if (local_oob != 0u) atomicOr(&d_meta->oob, 1u);

    s_bytes[tid] = local_bytes;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) s_bytes[tid] += s_bytes[tid + s];
        __syncthreads();
    }
    if (tid == 0u && s_bytes[0] > 0ULL) {
        atomicAdd(&d_meta->total_items, static_cast<unsigned long long>(s_bytes[0]));
    }
}

__global__ __launch_bounds__(kBlockThreads) void EncodeListWriteTagsAndCopyKernel(
    const uint32_t *__restrict__ list_offs, const uint64_t *__restrict__ list_valid,
    uint64_t row_count, const uint8_t *__restrict__ child_bytes,
    const uint32_t *__restrict__ child_offs, uint8_t is_top_level,
    const uint32_t *__restrict__ dst_offs, uint64_t total_out_bytes,
    uint8_t *__restrict__ dst_bytes) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t b = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         b < total_out_bytes; b += stride) {
        const uint64_t r = UpperBoundRowIdx(dst_offs, row_count, static_cast<uint32_t>(b));
        const uint32_t off = dst_offs[r];
        const uint32_t len = dst_offs[r + 1ULL] - off;
        const uint32_t local_b = static_cast<uint32_t>(b) - off;
        if (!tenzza::runtime::prim::BitmaskRowValid(list_valid, r)) {
            dst_bytes[b] = 0x02u;
            continue;
        }
        const uint32_t hdr = (is_top_level == 0u) ? 1u : 0u;
        if (is_top_level == 0u && local_b == 0u) {
            dst_bytes[b] = 0x01u;
        } else if (local_b + 1u == len) {
            dst_bytes[b] = 0x00u;
        } else {
            const uint32_t cbase = child_offs[list_offs[r]];
            dst_bytes[b] = child_bytes[cbase + (local_b - hdr)];
        }
    }
}

__global__ __launch_bounds__(kBlockThreads) void ConcatInitLenKernel(
    const uint64_t *__restrict__ struct_valid, uint64_t row_count, uint8_t is_top_level,
    uint32_t *__restrict__ d_lens, uint64_t *__restrict__ dst_valid,
    GatherMetaDev *__restrict__ d_meta) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < row_count; block_row += stride) {
        const uint64_t r = block_row + tid;
        uint8_t vf = 0u;
        if (r < row_count) {
            if (tenzza::runtime::prim::BitmaskRowValid(struct_valid, r)) vf = 1u;
            d_lens[r] = (is_top_level != 0u) ? 0u : 1u;
        }
        if (is_top_level != 0u) {
            PackBlockValidBits(s_valid, vf, block_row, row_count, dst_valid, &d_meta->any_null);
        }
    }
    if (blockIdx.x == 0u && tid == 0u) d_lens[row_count] = 0u;
}

__global__ __launch_bounds__(kBlockThreads) void ConcatAccumChildLenKernel(
    const uint64_t *__restrict__ struct_valid, const uint32_t *__restrict__ child_offs,
    uint64_t row_count, uint32_t *__restrict__ d_lens, uint32_t *__restrict__ d_ovf) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; r < row_count;
         r += stride) {
        if (!tenzza::runtime::prim::BitmaskRowValid(struct_valid, r)) continue;
        const uint64_t add = static_cast<uint64_t>(child_offs[r + 1ULL] - child_offs[r]);
        const uint64_t next = static_cast<uint64_t>(d_lens[r]) + add;
        if (next > kMaxU32) {
            atomicOr(d_ovf, 1u);
        } else {
            d_lens[r] = static_cast<uint32_t>(next);
        }
    }
}

__global__ __launch_bounds__(kBlockThreads) void SumU32ToU64Kernel(
    const uint32_t *__restrict__ d_lens, uint64_t row_count,
    unsigned long long *__restrict__ d_total) {
    __shared__ uint64_t s_sum[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint64_t local = 0ULL;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + tid; r < row_count;
         r += stride) {
        local += static_cast<uint64_t>(d_lens[r]);
    }
    s_sum[tid] = local;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) s_sum[tid] += s_sum[tid + s];
        __syncthreads();
    }
    if (tid == 0u && s_sum[0] > 0ULL) {
        atomicAdd(d_total, static_cast<unsigned long long>(s_sum[0]));
    }
}

__global__ __launch_bounds__(kBlockThreads) void ConcatInitCursorAndTagKernel(
    const uint64_t *__restrict__ struct_valid, const uint32_t *__restrict__ dst_offs,
    uint64_t row_count, uint8_t is_top_level, uint32_t *__restrict__ d_cursor,
    uint8_t *__restrict__ dst_bytes) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; r < row_count;
         r += stride) {
        const uint32_t off = dst_offs[r];
        const bool valid = tenzza::runtime::prim::BitmaskRowValid(struct_valid, r);
        if (is_top_level == 0u) {
            dst_bytes[off] = valid ? 0x01u : 0x02u;
            d_cursor[r] = off + 1u;
        } else {
            d_cursor[r] = off;
        }
    }
}

__global__ __launch_bounds__(kBlockThreads) void ConcatMeasureChildCopyKernel(
    const uint64_t *__restrict__ struct_valid, const uint32_t *__restrict__ child_offs,
    uint64_t row_count, uint32_t *__restrict__ d_copy_lens,
    unsigned long long *__restrict__ d_copy_total) {
    __shared__ uint64_t s_sum[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint64_t local = 0ULL;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + tid; r < row_count;
         r += stride) {
        uint32_t clen = 0u;
        if (tenzza::runtime::prim::BitmaskRowValid(struct_valid, r)) {
            clen = child_offs[r + 1ULL] - child_offs[r];
            local += static_cast<uint64_t>(clen);
        }
        d_copy_lens[r] = clen;
    }
    if (blockIdx.x == 0u && tid == 0u) d_copy_lens[row_count] = 0u;
    s_sum[tid] = local;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) s_sum[tid] += s_sum[tid + s];
        __syncthreads();
    }
    if (tid == 0u && s_sum[0] > 0ULL) {
        atomicAdd(d_copy_total, static_cast<unsigned long long>(s_sum[0]));
    }
}

__global__ __launch_bounds__(kBlockThreads) void ConcatCopyChildByteKernel(
    const uint8_t *__restrict__ child_bytes, const uint32_t *__restrict__ child_offs,
    const uint32_t *__restrict__ copy_offs, const uint32_t *__restrict__ d_cursor,
    uint64_t row_count, uint64_t copy_total, uint8_t *__restrict__ dst_bytes) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t b = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; b < copy_total;
         b += stride) {
        const uint64_t r = UpperBoundRowIdx(copy_offs, row_count, static_cast<uint32_t>(b));
        const uint32_t local_b = static_cast<uint32_t>(b) - copy_offs[r];
        dst_bytes[d_cursor[r] + local_b] = child_bytes[child_offs[r] + local_b];
    }
}

__global__ __launch_bounds__(kBlockThreads) void ConcatAdvanceCursorKernel(
    const uint32_t *__restrict__ d_copy_lens, uint64_t row_count, uint32_t *__restrict__ d_cursor) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; r < row_count;
         r += stride) {
        d_cursor[r] += d_copy_lens[r];
    }
}

// ---------------------------------------------------------------------------
// Section 3: Recursive Canonical 64-Bit Hash Kernels
// ---------------------------------------------------------------------------

__global__ __launch_bounds__(kBlockThreads) void HashLeafFixedKernel(
    const void *__restrict__ src_data, const uint64_t *__restrict__ src_valid,
    const int32_t *__restrict__ src_ind, int32_t dtype, uint64_t row_count,
    uint64_t *__restrict__ d_hashes) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; r < row_count;
         r += stride) {
        uint64_t eff_r = r;
        bool valid = true;
        if (src_ind != nullptr) {
            const int32_t m = src_ind[r];
            if (m < 0) {
                valid = false;
            } else {
                eff_r = static_cast<uint64_t>(m);
            }
        }
        if (valid) valid = tenzza::runtime::prim::BitmaskRowValid(src_valid, eff_r);
        d_hashes[r] = valid ? HashScalarCanonicalDev(dtype, src_data, eff_r) : kNullHash64;
    }
}

__global__ __launch_bounds__(kBlockThreads) void HashLeafVarcharKernel(
    LeafVarcharDev src, uint64_t row_count, uint64_t *__restrict__ d_hashes) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; r < row_count;
         r += stride) {
        const uint8_t *sp = nullptr;
        uint32_t len = 0u;
        d_hashes[r] = ReadLeafVarcharSpanDev(src, r, sp, len) ? HashBytes64Dev(sp, len) : kNullHash64;
    }
}

__global__ __launch_bounds__(kBlockThreads) void HashFixedVectorKernel(
    const void *__restrict__ src_data, const uint64_t *__restrict__ src_valid,
    const uint64_t *__restrict__ src_elem_valid, int32_t elem_dtype, uint32_t dim,
    uint64_t row_count, uint64_t *__restrict__ d_hashes) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; r < row_count;
         r += stride) {
        if (!tenzza::runtime::prim::BitmaskRowValid(src_valid, r)) {
            d_hashes[r] = kNullHash64;
            continue;
        }
        uint64_t h = SplitMix64(0xF1CED000ULL ^ static_cast<uint64_t>(dim));
        const uint64_t base = r * static_cast<uint64_t>(dim);
        for (uint32_t d = 0u; d < dim; ++d) {
            const uint64_t eidx = base + d;
            const uint64_t eh = tenzza::runtime::prim::BitmaskRowValid(src_elem_valid, eidx)
                                    ? HashScalarCanonicalDev(elem_dtype, src_data, eidx)
                                    : kNullHash64;
            h = CombineHash64(h, eh);
        }
        d_hashes[r] = h;
    }
}

__global__ __launch_bounds__(kBlockThreads) void HashStructInitKernel(
    const uint64_t *__restrict__ struct_valid, uint64_t row_count, uint32_t num_fields,
    uint64_t *__restrict__ d_hashes) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    const uint64_t seed = SplitMix64(0x57AC7000ULL ^ static_cast<uint64_t>(num_fields));
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; r < row_count;
         r += stride) {
        d_hashes[r] =
            tenzza::runtime::prim::BitmaskRowValid(struct_valid, r) ? seed : kNullHash64;
    }
}

__global__ __launch_bounds__(kBlockThreads) void HashStructCombineKernel(
    const uint64_t *__restrict__ struct_valid, const uint64_t *__restrict__ child_hashes,
    uint64_t row_count, uint64_t *__restrict__ d_hashes) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; r < row_count;
         r += stride) {
        if (tenzza::runtime::prim::BitmaskRowValid(struct_valid, r)) {
            d_hashes[r] = CombineHash64(d_hashes[r], child_hashes[r]);
        }
    }
}

__global__ __launch_bounds__(kBlockThreads) void HashListKernel(
    const uint32_t *__restrict__ list_offs, const uint64_t *__restrict__ list_valid,
    uint64_t row_count, uint64_t child_rows, const uint64_t *__restrict__ child_hashes,
    uint64_t domain_seed, uint64_t *__restrict__ d_hashes, uint32_t *__restrict__ d_oob) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    uint32_t local_oob = 0u;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; r < row_count;
         r += stride) {
        if (!tenzza::runtime::prim::BitmaskRowValid(list_valid, r)) {
            d_hashes[r] = kNullHash64;
            continue;
        }
        const uint32_t s0 = list_offs[r];
        const uint32_t s1 = list_offs[r + 1ULL];
        if (s1 < s0 || static_cast<uint64_t>(s1) > child_rows) {
            local_oob = 1u;
            d_hashes[r] = kNullHash64;
            continue;
        }
        uint64_t h = SplitMix64(domain_seed ^ static_cast<uint64_t>(s1 - s0));
        for (uint32_t e = s0; e < s1; ++e) {
            h = CombineHash64(h, child_hashes[e]);
        }
        d_hashes[r] = h;
    }
    if (local_oob != 0u) atomicOr(d_oob, 1u);
}

__global__ __launch_bounds__(kBlockThreads) void HashMapPairKernel(
    const uint32_t *__restrict__ map_offs, const uint64_t *__restrict__ map_valid,
    uint64_t row_count, uint64_t child_rows, const uint64_t *__restrict__ key_hashes,
    const uint64_t *__restrict__ val_hashes, uint64_t *__restrict__ d_hashes,
    uint32_t *__restrict__ d_oob) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    uint32_t local_oob = 0u;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; r < row_count;
         r += stride) {
        if (!tenzza::runtime::prim::BitmaskRowValid(map_valid, r)) {
            d_hashes[r] = kNullHash64;
            continue;
        }
        const uint32_t s0 = map_offs[r];
        const uint32_t s1 = map_offs[r + 1ULL];
        if (s1 < s0 || static_cast<uint64_t>(s1) > child_rows) {
            local_oob = 1u;
            d_hashes[r] = kNullHash64;
            continue;
        }
        uint64_t h = SplitMix64(0x3A900000ULL ^ static_cast<uint64_t>(s1 - s0));
        for (uint32_t e = s0; e < s1; ++e) {
            h = CombineHash64(h, CombineHash64(key_hashes[e], val_hashes[e]));
        }
        d_hashes[r] = h;
    }
    if (local_oob != 0u) atomicOr(d_oob, 1u);
}


} // namespace tenzza::ops::nested
