// SPDX-License-Identifier: Apache-2.0
// String Engine S3: Base-257 7-byte exact order-preserving radix keys,
// 8-byte big-endian Prefix64 sentinels, and exact binary tie-breaker comparisons.
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).
// Backed by ScratchArenaPool with zero external framework dependency.

#include "tenzza_string_api.h"
#include "tenzza_primitives_api.h"
#include "tenzza_expr_api.h"
#include "runtime/scratch_arena_pool.hpp"
#include "runtime/prim_compat.hpp"
#include "runtime/stream_scoped_buf.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>

namespace tenzza::string::s3 {
namespace {

constexpr uint32_t kBlockThreads = 256u;
constexpr uint32_t kMaxGridBlocks = 65535u;
constexpr size_t kScratchAlign = 256u;
constexpr uint64_t kRadix = 257ULL;
constexpr uint32_t kRadixBytes = 7u;

inline bool HipFail(hipError_t err) {
    if (err == hipSuccess) return false;
    (void)hipGetLastError();
    return true;
}

inline uint32_t GridBlocksFor(uint64_t items) {
    if (items == 0u) return 0u;
    const uint64_t blocks = (items + kBlockThreads - 1u) / kBlockThreads;
    return static_cast<uint32_t>(blocks > kMaxGridBlocks ? kMaxGridBlocks : blocks);
}

inline int32_t ValidateDevice(int32_t device_id) {
    int count = 0;
    if (HipFail(hipGetDeviceCount(&count)) || count <= 0) return TENZZA_STRING_ERR_INVALID_ARG;
    if (device_id < 0 || device_id >= count) return TENZZA_STRING_ERR_INVALID_ARG;
    if (HipFail(hipSetDevice(device_id))) return TENZZA_STRING_ERR_INVALID_ARG;
    return TENZZA_STRING_OK;
}

using tenzza::runtime::DefaultStreamFence;

__device__ __forceinline__ bool ResolveRowSpan(const uint32_t *offsets,
                                               const uint32_t *lengths,
                                               uint64_t byte_count,
                                               const uint8_t *bytes,
                                               uint64_t row,
                                               uint32_t &off_out,
                                               uint32_t &len_out) {
    const uint32_t off = offsets[row];
    uint32_t len = 0u;
    if (lengths != nullptr) {
        len = lengths[row];
    } else {
        const uint32_t end_off = offsets[row + 1u];
        if (end_off < off) return false;
        len = end_off - off;
    }
    if (len > 0u) {
        if (bytes == nullptr) return false;
        if (byte_count > 0u &&
            static_cast<uint64_t>(off) + static_cast<uint64_t>(len) > byte_count) {
            return false;
        }
    }
    off_out = off;
    len_out = len;
    return true;
}

// Base-257 7-byte order-preserving key: digit 0 = EOS, digit (byte + 1) in [1..256].
// Strictly preserves unsigned-byte lexicographical order even with embedded NUL (0x00) bytes.
// Max key value: 257^7 - 1 = 74,051,159,531,521,792 < INT64_MAX.
__device__ __forceinline__ uint64_t EncodeRadix257(const uint8_t *bytes, uint32_t len) {
    uint64_t key = 0ULL;
#pragma unroll
    for (uint32_t k = 0u; k < kRadixBytes; ++k) {
        const uint64_t digit = (k < len) ? (static_cast<uint64_t>(bytes[k]) + 1ULL) : 0ULL;
        key = key * kRadix + digit;
    }
    return key;
}

__device__ __forceinline__ uint32_t ByteSwap32Dev(uint32_t v) {
#if defined(TENZZA_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__)
    return __byte_perm(v, 0u, 0x0123u);
#else
    return __builtin_bswap32(v);
#endif
}

__device__ __forceinline__ uint64_t ByteSwap64Dev(uint64_t v) {
#if defined(TENZZA_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__)
    const uint32_t lo = __byte_perm(static_cast<uint32_t>(v), 0u, 0x0123u);
    const uint32_t hi = __byte_perm(static_cast<uint32_t>(v >> 32u), 0u, 0x0123u);
    return (static_cast<uint64_t>(lo) << 32u) | static_cast<uint64_t>(hi);
#else
    return __builtin_bswap64(v);
#endif
}

// Big-endian 8-byte 0-padded prefix: (b0 << 56) | (b1 << 48) | ... | b7.
// Monotonic under binary collation: Prefix64(a) < Prefix64(b) implies a < b.
__device__ __forceinline__ uint64_t EncodePrefix64(const uint8_t *bytes, uint32_t len) {
    if (len >= 8u) {
        uint64_t w = 0ULL;
        __builtin_memcpy(&w, bytes, 8u);
        return ByteSwap64Dev(w);
    }
    uint64_t pfx = 0ULL;
    uint32_t k = 0u;
    if (len >= 4u) {
        uint32_t w4 = 0u;
        __builtin_memcpy(&w4, bytes, 4u);
        pfx = static_cast<uint64_t>(ByteSwap32Dev(w4)) << 32u;
        k = 4u;
    }
    for (; k < len; ++k) {
        pfx |= static_cast<uint64_t>(bytes[k]) << (56u - (k << 3u));
    }
    return pfx;
}

// Exact unsigned-byte lexicographical compare using Prefix64 fast path + 64-bit tail verification.
__device__ __forceinline__ int8_t CompareStringsExact(const uint8_t *bytes,
                                                      uint32_t off_a,
                                                      uint32_t len_a,
                                                      uint32_t off_b,
                                                      uint32_t len_b) {
    const uint8_t *pa = (len_a > 0u) ? (bytes + off_a) : nullptr;
    const uint8_t *pb = (len_b > 0u) ? (bytes + off_b) : nullptr;
    const uint64_t pfx_a = EncodePrefix64(pa, len_a);
    const uint64_t pfx_b = EncodePrefix64(pb, len_b);
    if (pfx_a != pfx_b) {
        return (pfx_a < pfx_b) ? int8_t{-1} : int8_t{1};
    }
    // If Prefix64 values are equal and either string has length < 8, the first min(len_a, len_b)
    // bytes are guaranteed identical (any trailing bytes in the longer prefix are 0x00), so
    // the shorter string is a strict prefix of the longer string (or identical if lengths match).
    if (len_a < 8u || len_b < 8u) {
        if (len_a != len_b) return (len_a < len_b) ? int8_t{-1} : int8_t{1};
        return int8_t{0};
    }
    // Both lengths >= 8 and bytes [0..7] are guaranteed identical; compare from byte 8 onward.
    if (off_a == off_b && len_a == len_b) return int8_t{0};
    const uint32_t min_len = (len_a < len_b) ? len_a : len_b;
    uint32_t k = 8u;
    for (; k + 8u <= min_len; k += 8u) {
        uint64_t wa = 0ULL;
        uint64_t wb = 0ULL;
        __builtin_memcpy(&wa, pa + k, 8u);
        __builtin_memcpy(&wb, pb + k, 8u);
        if (wa != wb) {
            return (ByteSwap64Dev(wa) < ByteSwap64Dev(wb)) ? int8_t{-1} : int8_t{1};
        }
    }
    if (k + 4u <= min_len) {
        uint32_t wa4 = 0u;
        uint32_t wb4 = 0u;
        __builtin_memcpy(&wa4, pa + k, 4u);
        __builtin_memcpy(&wb4, pb + k, 4u);
        if (wa4 != wb4) {
            return (ByteSwap32Dev(wa4) < ByteSwap32Dev(wb4)) ? int8_t{-1} : int8_t{1};
        }
        k += 4u;
    }
    for (; k < min_len; ++k) {
        const uint8_t ca = pa[k];
        const uint8_t cb = pb[k];
        if (ca != cb) return (ca < cb) ? int8_t{-1} : int8_t{1};
    }
    if (len_a != len_b) return (len_a < len_b) ? int8_t{-1} : int8_t{1};
    return int8_t{0};
}

__global__ void Radix257KeysKernel(const uint8_t *__restrict__ bytes,
                                   const uint32_t *__restrict__ offsets,
                                   const uint32_t *__restrict__ lengths,
                                   const uint64_t *__restrict__ valid_bits,
                                   uint64_t row_count,
                                   uint64_t byte_count,
                                   uint64_t *__restrict__ d_radix257_out,
                                   uint64_t *__restrict__ d_prefix64_out,
                                   uint32_t *__restrict__ d_flags) {
    __shared__ uint32_t s_flags[2];
    const uint32_t tid = threadIdx.x;
    if (tid < 2u) s_flags[tid] = 0u;
    __syncthreads();

    uint32_t local_gt7 = 0u;
    uint32_t local_oob = 0u;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;

    for (uint64_t row = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid;
         row < row_count; row += stride) {
        if (!tenzza::runtime::prim::BitmaskRowValid(valid_bits, row)) {
            d_radix257_out[row] = 0ULL;
            if (d_prefix64_out != nullptr) d_prefix64_out[row] = 0ULL;
            continue;
        }
        uint32_t off = 0u;
        uint32_t len = 0u;
        if (!ResolveRowSpan(offsets, lengths, byte_count, bytes, row, off, len)) {
            local_oob = 1u;
            d_radix257_out[row] = 0ULL;
            if (d_prefix64_out != nullptr) d_prefix64_out[row] = 0ULL;
            continue;
        }
        if (len > kRadixBytes) local_gt7 = 1u;
        const uint8_t *ptr = (len > 0u) ? (bytes + off) : nullptr;
        d_radix257_out[row] = EncodeRadix257(ptr, len);
        if (d_prefix64_out != nullptr) {
            d_prefix64_out[row] = EncodePrefix64(ptr, len);
        }
    }

    if (local_gt7 != 0u) atomicOr(&s_flags[0], 1u);
    if (local_oob != 0u) atomicOr(&s_flags[1], 1u);
    __syncthreads();

    if (tid == 0u) {
        if (s_flags[0] != 0u) atomicOr(&d_flags[0], 1u);
        if (s_flags[1] != 0u) atomicOr(&d_flags[1], 1u);
    }
}

__global__ void Radix257CompareKernel(const uint8_t *__restrict__ bytes,
                                      const uint32_t *__restrict__ offsets,
                                      const uint32_t *__restrict__ lengths,
                                      const uint64_t *__restrict__ valid_bits,
                                      uint64_t row_count,
                                      uint64_t byte_count,
                                      const uint32_t *__restrict__ d_row_ids_a,
                                      const uint32_t *__restrict__ d_row_ids_b,
                                      uint64_t pair_count,
                                      int8_t *__restrict__ d_cmp_out,
                                      uint32_t *__restrict__ d_oob) {
    __shared__ uint32_t s_oob;
    const uint32_t tid = threadIdx.x;
    if (tid == 0u) s_oob = 0u;
    __syncthreads();

    uint32_t local_oob = 0u;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;

    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid;
         i < pair_count; i += stride) {
        const uint64_t row_a = static_cast<uint64_t>(d_row_ids_a[i]);
        const uint64_t row_b = static_cast<uint64_t>(d_row_ids_b[i]);
        if (row_a >= row_count || row_b >= row_count) {
            local_oob = 1u;
            d_cmp_out[i] = int8_t{0};
            continue;
        }
        const bool valid_a = tenzza::runtime::prim::BitmaskRowValid(valid_bits, row_a);
        const bool valid_b = tenzza::runtime::prim::BitmaskRowValid(valid_bits, row_b);
        if (!valid_a || !valid_b) {
            // Canonical NULLS FIRST total order (NULL == NULL -> 0, NULL < non-NULL -> -1).
            d_cmp_out[i] = (!valid_a && !valid_b) ? int8_t{0} : (!valid_a ? int8_t{-1} : int8_t{1});
            continue;
        }
        if (row_a == row_b) {
            d_cmp_out[i] = int8_t{0};
            continue;
        }
        uint32_t off_a = 0u, len_a = 0u;
        uint32_t off_b = 0u, len_b = 0u;
        if (!ResolveRowSpan(offsets, lengths, byte_count, bytes, row_a, off_a, len_a) ||
            !ResolveRowSpan(offsets, lengths, byte_count, bytes, row_b, off_b, len_b)) {
            local_oob = 1u;
            d_cmp_out[i] = int8_t{0};
            continue;
        }
        d_cmp_out[i] = CompareStringsExact(bytes, off_a, len_a, off_b, len_b);
    }

    if (local_oob != 0u) atomicOr(&s_oob, 1u);
    __syncthreads();
    if (tid == 0u && s_oob != 0u) atomicOr(d_oob, 1u);
}

inline int32_t ValidateVarcharColumn(const TenzzaColumnView *str_col) {
    if (!str_col) return TENZZA_STRING_ERR_INVALID_ARG;
    if (str_col->dtype != TENZZA_DTYPE_VARCHAR) return TENZZA_STRING_ERR_INVALID_ARG;
    if (str_col->storage_kind != TENZZA_STORAGE_FLAT) return TENZZA_STRING_ERR_INVALID_ARG;
    if (str_col->row_count > 0u) {
        if (!str_col->d_offs) return TENZZA_STRING_ERR_INVALID_ARG;
        if (str_col->byte_count > 0u && !str_col->d_data) return TENZZA_STRING_ERR_INVALID_ARG;
    }
    return TENZZA_STRING_OK;
}

} // namespace
} // namespace tenzza::string::s3

extern "C" int32_t tenzza_string_radix257_keys(const TenzzaColumnView *str_col,
                                                uint8_t collation_is_non_binary,
                                                uint64_t *d_radix257_out,
                                                uint64_t *d_prefix64_out_or_null,
                                                uint8_t *h_all_exact_7byte_out,
                                                int32_t device_id) {
    using namespace tenzza::string::s3;
    if (collation_is_non_binary != 0u) return TENZZA_STRING_ERR_NON_BINARY_COLLATION;
    if (!h_all_exact_7byte_out) return TENZZA_STRING_ERR_INVALID_ARG;
    if (str_col && str_col->dtype == TENZZA_DTYPE_VARCHAR &&
        str_col->storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT) {
        const int32_t dev_rc_td = ValidateDevice(device_id);
        if (dev_rc_td != TENZZA_STRING_OK) return dev_rc_td;
        TenzzaColumnView flat_v{};
        flat_v.dtype = TENZZA_DTYPE_VARCHAR;
        flat_v.storage_kind = TENZZA_STORAGE_FLAT;
        bool owned = false;
        if (str_col->row_count > 0ULL) {
            const int32_t mrc = tenzza_dict_materialize_flat(str_col, &flat_v, device_id);
            if (mrc != TENZZA_EXPR_OK) {
                return (mrc == TENZZA_EXPR_ERR_DEVICE_ALLOC) ? TENZZA_STRING_ERR_DEVICE_ALLOC
                                                             : TENZZA_STRING_ERR_INVALID_ARG;
            }
            owned = true;
        }
        const int32_t rc = tenzza_string_radix257_keys(
            &flat_v, collation_is_non_binary, d_radix257_out, d_prefix64_out_or_null,
            h_all_exact_7byte_out, device_id);
        if (owned) {
            if (flat_v.d_data) (void)tenzza_device_free(flat_v.d_data, device_id);
            if (flat_v.d_offs) (void)tenzza_device_free(flat_v.d_offs, device_id);
            if (flat_v.d_lens) (void)tenzza_device_free(flat_v.d_lens, device_id);
            if (flat_v.d_valid_bits) (void)tenzza_device_free(flat_v.d_valid_bits, device_id);
        }
        return rc;
    }
    const int32_t col_rc = ValidateVarcharColumn(str_col);
    if (col_rc != TENZZA_STRING_OK) return col_rc;
    const int32_t dev_rc = ValidateDevice(device_id);
    if (dev_rc != TENZZA_STRING_OK) return dev_rc;

    if (str_col->row_count == 0u) {
        *h_all_exact_7byte_out = 1u;
        return TENZZA_STRING_OK;
    }
    if (!d_radix257_out) return TENZZA_STRING_ERR_INVALID_ARG;

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST, kScratchAlign,
                                                   device_id);
    if (!sc || !sc.Ensure(kScratchAlign, kScratchAlign, device_id)) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }

    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;

    auto *d_flags = reinterpret_cast<uint32_t *>(sc.d_base());
    if (HipFail(hipMemsetAsync(d_flags, 0, sizeof(uint32_t) * 2u, stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }

    const uint32_t grid = GridBlocksFor(str_col->row_count);
    Radix257KeysKernel<<<grid, kBlockThreads, 0, stream>>>(
        static_cast<const uint8_t *>(str_col->d_data), str_col->d_offs, str_col->d_lens,
        str_col->d_valid_bits, str_col->row_count, str_col->byte_count, d_radix257_out,
        d_prefix64_out_or_null, d_flags);
    if (HipFail(hipGetLastError())) return TENZZA_STRING_ERR_KERNEL_LAUNCH;

    auto *h_flags = reinterpret_cast<uint32_t *>(sc.h_meta());
    if (HipFail(hipMemcpyAsync(h_flags, d_flags, sizeof(uint32_t) * 2u, hipMemcpyDeviceToHost,
                               stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    if (h_flags[1] != 0u) return TENZZA_STRING_ERR_INVALID_ARG;

    *h_all_exact_7byte_out = (h_flags[0] == 0u) ? 1u : 0u;
    return TENZZA_STRING_OK;
}

extern "C" int32_t tenzza_string_radix257_compare(const TenzzaColumnView *str_col,
                                                   const uint32_t *d_row_ids_a,
                                                   const uint32_t *d_row_ids_b,
                                                   uint64_t pair_count,
                                                   uint8_t collation_is_non_binary,
                                                   int8_t *d_cmp_out,
                                                   int32_t device_id) {
    using namespace tenzza::string::s3;
    if (collation_is_non_binary != 0u) return TENZZA_STRING_ERR_NON_BINARY_COLLATION;
    if (str_col && str_col->dtype == TENZZA_DTYPE_VARCHAR &&
        str_col->storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT) {
        const int32_t dev_rc_td = ValidateDevice(device_id);
        if (dev_rc_td != TENZZA_STRING_OK) return dev_rc_td;
        TenzzaColumnView flat_v{};
        flat_v.dtype = TENZZA_DTYPE_VARCHAR;
        flat_v.storage_kind = TENZZA_STORAGE_FLAT;
        bool owned = false;
        if (str_col->row_count > 0ULL) {
            const int32_t mrc = tenzza_dict_materialize_flat(str_col, &flat_v, device_id);
            if (mrc != TENZZA_EXPR_OK) {
                return (mrc == TENZZA_EXPR_ERR_DEVICE_ALLOC) ? TENZZA_STRING_ERR_DEVICE_ALLOC
                                                             : TENZZA_STRING_ERR_INVALID_ARG;
            }
            owned = true;
        }
        const int32_t rc = tenzza_string_radix257_compare(
            &flat_v, d_row_ids_a, d_row_ids_b, pair_count, collation_is_non_binary, d_cmp_out,
            device_id);
        if (owned) {
            if (flat_v.d_data) (void)tenzza_device_free(flat_v.d_data, device_id);
            if (flat_v.d_offs) (void)tenzza_device_free(flat_v.d_offs, device_id);
            if (flat_v.d_lens) (void)tenzza_device_free(flat_v.d_lens, device_id);
            if (flat_v.d_valid_bits) (void)tenzza_device_free(flat_v.d_valid_bits, device_id);
        }
        return rc;
    }
    const int32_t col_rc = ValidateVarcharColumn(str_col);
    if (col_rc != TENZZA_STRING_OK) return col_rc;
    const int32_t dev_rc = ValidateDevice(device_id);
    if (dev_rc != TENZZA_STRING_OK) return dev_rc;

    if (pair_count == 0u) return TENZZA_STRING_OK;
    if (!d_row_ids_a || !d_row_ids_b || !d_cmp_out) return TENZZA_STRING_ERR_INVALID_ARG;
    if (str_col->row_count == 0u) return TENZZA_STRING_ERR_INVALID_ARG;

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST, kScratchAlign,
                                                   device_id);
    if (!sc || !sc.Ensure(kScratchAlign, kScratchAlign, device_id)) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }

    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;

    auto *d_oob = reinterpret_cast<uint32_t *>(sc.d_base());
    if (HipFail(hipMemsetAsync(d_oob, 0, sizeof(uint32_t), stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }

    const uint32_t grid = GridBlocksFor(pair_count);
    Radix257CompareKernel<<<grid, kBlockThreads, 0, stream>>>(
        static_cast<const uint8_t *>(str_col->d_data), str_col->d_offs, str_col->d_lens,
        str_col->d_valid_bits, str_col->row_count, str_col->byte_count, d_row_ids_a, d_row_ids_b,
        pair_count, d_cmp_out, d_oob);
    if (HipFail(hipGetLastError())) return TENZZA_STRING_ERR_KERNEL_LAUNCH;

    auto *h_oob = reinterpret_cast<uint32_t *>(sc.h_meta());
    if (HipFail(hipMemcpyAsync(h_oob, d_oob, sizeof(uint32_t), hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    if (*h_oob != 0u) return TENZZA_STRING_ERR_INVALID_ARG;

    return TENZZA_STRING_OK;
}
