// SPDX-License-Identifier: Apache-2.0
// Partition mask changes are licensed under LicenseRef-MITNAR-1.0.
// Native native GPU advanced Tenzza GPU primitives (primitives 6-10).
// Portable across NVIDIA and AMD ROCm HIP (wave32/wave64 safe) via tenzza::runtime::prim::* and hip*.
// All temporary collective scratch is acquired strictly from ScratchArenaPool.

#include "tenzza_primitives_api.h"
#include "common/semantics/partition_mask.hpp"
#include "runtime/scratch_arena_pool.hpp"
#include "runtime/prim_compat.hpp"
#include "runtime/stream_scoped_buf.hpp"
#include "storage/column_store_internal.hpp"
#include "runtime/device_table.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

#define TENZZA_TRY_HIP(expr)                                                                         \
    do {                                                                                           \
        if ((expr) != hipSuccess) {                                                                \
            (void)hipGetLastError();                                                               \
            return TENZZA_PRIM_ERR_KERNEL_LAUNCH;                                                     \
        }                                                                                          \
    } while (0)

#define TENZZA_GRID_STRIDE(idx, limit)                                                               \
    for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;              \
         idx < (limit); idx += static_cast<uint64_t>(gridDim.x) * blockDim.x)

namespace tenzza::runtime::prim_adv {
namespace {

constexpr uint32_t kBlockThreads = 256u;
constexpr uint32_t kMaxGridBlocks = 65535u;
constexpr size_t kMinScratchBytes = 256u;
constexpr uint32_t kSharedHistMaxBins = 1024u;
constexpr uint64_t kMaxU32 = std::numeric_limits<uint32_t>::max();

inline uint32_t GridBlocks(uint64_t count, uint32_t threads = kBlockThreads) {
    if (count == 0u) return 0u;
    const uint64_t blocks = (count + static_cast<uint64_t>(threads) - 1u) / threads;
    return static_cast<uint32_t>(blocks > kMaxGridBlocks ? kMaxGridBlocks : blocks);
}

inline uint64_t NumBitmaskWords(uint64_t rows) { return (rows + 63ULL) >> 6u; }

__host__ __device__ __forceinline__ uint64_t WordTailMask(uint64_t w, uint64_t nw, uint64_t n) {
    if (w + 1ULL < nw) return ~0ULL;
    const uint64_t rem = n & 63ULL;
    return (rem == 0ULL) ? ~0ULL : ((1ULL << rem) - 1ULL);
}

inline bool IsFlat(const TenzzaColumnView *v) {
    return v != nullptr && v->storage_kind == TENZZA_STORAGE_FLAT;
}

inline bool IsNumericDType(int32_t dt) {
    return dt == TENZZA_DTYPE_I32 || dt == TENZZA_DTYPE_U32 || dt == TENZZA_DTYPE_I64 ||
           dt == TENZZA_DTYPE_U64 || dt == TENZZA_DTYPE_F32 || dt == TENZZA_DTYPE_F64;
}

inline bool IsFixedWidthDType(int32_t dt) {
    return tenzza::runtime::table::DTypeByteWidth(static_cast<TenzzaDType>(dt)) > 0u;
}

inline size_t AlignUp256(size_t n) { return (n + 255u) & ~static_cast<size_t>(255u); }

inline bool CheckedMul(size_t a, size_t b, size_t &out) {
    if (a != 0u && b > std::numeric_limits<size_t>::max() / a) return false;
    out = a * b;
    return true;
}

inline bool AddAlignedRegion(size_t &total, size_t count, size_t elem_size) {
    size_t raw = 0u;
    if (!CheckedMul(count, elem_size, raw)) return false;
    const size_t min_raw = (raw == 0u) ? 1u : raw;
    if (min_raw > std::numeric_limits<size_t>::max() - 255u) return false;
    const size_t aligned = AlignUp256(min_raw);
    if (aligned > std::numeric_limits<size_t>::max() - total) return false;
    total += aligned;
    return true;
}

struct BumpAlloc {
    uint8_t *base = nullptr;
    size_t cap = 0u;
    size_t off = 0u;

    BumpAlloc(uint8_t *b, size_t c) : base(b), cap(c), off(0u) {}

    void *AllocRaw(size_t bytes) {
        const size_t aligned = AlignUp256(off);
        const size_t n = (bytes == 0u) ? 1u : bytes;
        if (aligned > cap || n > cap - aligned) return nullptr;
        off = aligned + n;
        return base + aligned;
    }

    template <typename T>
    T *Alloc(size_t count) {
        size_t bytes = 0u;
        return CheckedMul(count, sizeof(T), bytes) ? static_cast<T *>(AllocRaw(bytes)) : nullptr;
    }
};

inline tenzza::runtime::arena_pool::ExecLane ChooseLane(size_t est_bytes) {
    return (est_bytes > tenzza::runtime::arena_pool::kFastSlotMaxResidentBytes)
               ? tenzza::runtime::arena_pool::ExecLane::HEAVY
               : tenzza::runtime::arena_pool::ExecLane::FAST;
}

inline int32_t SyncAndCheck(hipStream_t stream) {
    TENZZA_TRY_HIP(hipGetLastError());
    TENZZA_TRY_HIP(hipStreamSynchronize(stream));
    return TENZZA_PRIM_OK;
}

inline bool HipFailAdv(hipError_t err) {
    if (err == hipSuccess) return false;
    (void)hipGetLastError();
    return true;
}

inline int32_t ValidateDeviceAdv(int32_t device_id) {
    int count = 0;
    if (HipFailAdv(hipGetDeviceCount(&count)) || count <= 0) return TENZZA_PRIM_ERR_INVALID_ARG;
    if (device_id < 0 || device_id >= count) return TENZZA_PRIM_ERR_INVALID_ARG;
    if (HipFailAdv(hipSetDevice(device_id))) return TENZZA_PRIM_ERR_INVALID_ARG;
    return TENZZA_PRIM_OK;
}

// Wave32/wave64-safe per-block LSB-first validity bitmask packer (256 threads -> 4 u64 words).
__device__ inline void PackBlockValidBitsAdv(uint8_t *s_valid, uint8_t valid_flag,
                                             uint64_t block_row, uint64_t total_rows,
                                             uint64_t *dst_valid) {
    if (dst_valid == nullptr) return;
    const uint32_t tid = threadIdx.x;
    s_valid[tid] = valid_flag;
    __syncthreads();
    if (tid < 4u) {
        const uint64_t word_idx = (block_row >> 6u) + tid;
        if ((word_idx << 6u) < total_rows) {
            uint64_t word = 0ULL;
            const uint32_t base = tid * 64u;
            for (uint32_t b = 0u; b < 64u; ++b) {
                if (s_valid[base + b] != 0u) word |= (1ULL << b);
            }
            dst_valid[word_idx] = word;
        }
    }
    __syncthreads();
}

// ---------------------------------------------------------------------------
// Primitives 11-12: String Compression Packing & Selective Bool Scatter
// ---------------------------------------------------------------------------

template <typename OutT>
__device__ __forceinline__ OutT EncodeCompressedStringDev(const uint8_t *bytes, uint32_t len) {
    if constexpr (sizeof(OutT) == 1u) {
        return (len == 0u) ? static_cast<uint8_t>(0u)
                           : static_cast<uint8_t>(1u + static_cast<uint32_t>(bytes[0]));
    } else {
        constexpr uint32_t kDstBytes = static_cast<uint32_t>(sizeof(OutT));
        uint64_t acc = static_cast<uint64_t>(len);
        for (uint32_t i = 0u; i < len; ++i) {
            acc |= static_cast<uint64_t>(bytes[i]) << ((kDstBytes - 1u - i) * 8u);
        }
        return static_cast<OutT>(acc);
    }
}

__device__ __forceinline__ bool DecodeFsstBoundedDev(const uint8_t *cbytes, uint32_t clen,
                                                     const uint64_t *sym, const uint8_t *slen,
                                                     uint32_t max_len, uint8_t out_buf[8],
                                                     uint32_t &out_len) {
    out_len = 0u;
    if (clen == 0u) return true;
    if (!cbytes || !sym || !slen) return false;
    for (uint32_t i = 0u; i < clen;) {
        const uint8_t c = cbytes[i];
        if (c == 255u) {
            if (i + 1u < clen) {
                if (out_len >= max_len) return false;
                out_buf[out_len++] = cbytes[i + 1u];
            }
            i += 2u;
        } else {
            const uint32_t L = static_cast<uint32_t>(slen[c]);
            if (out_len + L > max_len) return false;
            uint64_t w = sym[c];
            for (uint32_t k = 0u; k < L; ++k) {
                out_buf[out_len++] = static_cast<uint8_t>(w & 0xFFu);
                w >>= 8u;
            }
            i += 1u;
        }
    }
    return true;
}

template <typename OutT>
__global__ void CompressStringFlatKernel(const uint8_t *__restrict__ src_chars,
                                         const uint32_t *__restrict__ src_offsets,
                                         const uint32_t *__restrict__ src_lengths_or_null,
                                         const uint64_t *__restrict__ src_valid,
                                         uint64_t byte_count, uint64_t n,
                                         OutT *__restrict__ dst_data,
                                         uint64_t *__restrict__ dst_valid,
                                         uint32_t *__restrict__ d_flags) {
    __shared__ uint8_t s_valid[kBlockThreads];
    constexpr uint32_t kMaxLen =
        (sizeof(OutT) == 1u) ? 1u : static_cast<uint32_t>(sizeof(OutT) - 1u);
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint32_t local_overflow = 0u;
    uint32_t local_null = 0u;
    uint32_t local_oob = 0u;

    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; block_row < n;
         block_row += block_stride) {
        const uint64_t row = block_row + tid;
        uint8_t valid_flag = 0u;
        if (row < n) {
            if (!tenzza::runtime::prim::BitmaskRowValid(src_valid, row)) {
                dst_data[row] = OutT{0};
                local_null = 1u;
            } else {
                const uint32_t off = src_offsets[row];
                uint32_t len = 0u;
                bool ok_span = true;
                if (src_lengths_or_null != nullptr) {
                    len = src_lengths_or_null[row];
                } else {
                    const uint32_t next_off = src_offsets[row + 1ULL];
                    if (next_off < off) {
                        ok_span = false;
                    } else {
                        len = next_off - off;
                    }
                }
                if (!ok_span ||
                    static_cast<uint64_t>(off) + static_cast<uint64_t>(len) > byte_count) {
                    dst_data[row] = OutT{0};
                    local_oob = 1u;
                } else if (len > kMaxLen) {
                    dst_data[row] = OutT{0};
                    local_overflow = 1u;
                } else {
                    const uint8_t *sp = (len > 0u) ? (src_chars + off) : nullptr;
                    dst_data[row] = EncodeCompressedStringDev<OutT>(sp, len);
                    valid_flag = 1u;
                }
            }
        }
        PackBlockValidBitsAdv(s_valid, valid_flag, block_row, n, dst_valid);
    }

    if (local_overflow != 0u) atomicOr(&d_flags[0], 1u);
    if (local_null != 0u) atomicOr(&d_flags[1], 1u);
    if (local_oob != 0u) atomicOr(&d_flags[2], 1u);
}

template <typename OutT>
__global__ void CompressStringFlexKernel(tenzza::storage::internal::FlexStrColDev scol, uint64_t n,
                                         OutT *__restrict__ dst_data,
                                         uint64_t *__restrict__ dst_valid,
                                         uint32_t *__restrict__ d_flags) {
    __shared__ uint8_t s_valid[kBlockThreads];
    constexpr uint32_t kMaxLen =
        (sizeof(OutT) == 1u) ? 1u : static_cast<uint32_t>(sizeof(OutT) - 1u);
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint32_t local_overflow = 0u;
    uint32_t local_null = 0u;

    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; block_row < n;
         block_row += block_stride) {
        const uint64_t row = block_row + tid;
        uint8_t valid_flag = 0u;
        if (row < n) {
            const uint64_t *sym = nullptr;
            const uint8_t *slen = nullptr;
            const auto sp = tenzza::storage::internal::ReadFlexStrRowDev(scol, row, sym, slen);
            if (sp.is_null != 0u) {
                dst_data[row] = OutT{0};
                local_null = 1u;
            } else if (!sp.is_fsst) {
                if (sp.len > kMaxLen) {
                    dst_data[row] = OutT{0};
                    local_overflow = 1u;
                } else {
                    dst_data[row] = EncodeCompressedStringDev<OutT>(sp.ptr, sp.len);
                    valid_flag = 1u;
                }
            } else {
                uint8_t buf[8];
                uint32_t dec_len = 0u;
                if (!DecodeFsstBoundedDev(sp.ptr, sp.len, sym, slen, kMaxLen, buf, dec_len)) {
                    dst_data[row] = OutT{0};
                    local_overflow = 1u;
                } else {
                    dst_data[row] = EncodeCompressedStringDev<OutT>(buf, dec_len);
                    valid_flag = 1u;
                }
            }
        }
        PackBlockValidBitsAdv(s_valid, valid_flag, block_row, n, dst_valid);
    }

    if (local_overflow != 0u) atomicOr(&d_flags[0], 1u);
    if (local_null != 0u) atomicOr(&d_flags[1], 1u);
}

__global__ void ScatterBoolTrueKernel(const uint8_t *__restrict__ src_data,
                                      const uint64_t *__restrict__ src_valid,
                                      const uint32_t *__restrict__ d_row_ids,
                                      uint64_t src_count, uint64_t dst_rows,
                                      uint8_t *__restrict__ dst_data,
                                      uint32_t *__restrict__ d_oob) {
    uint32_t local_oob = 0u;
    TENZZA_GRID_STRIDE(i, src_count) {
        const uint32_t row = d_row_ids[i];
        if (static_cast<uint64_t>(row) >= dst_rows) {
            local_oob = 1u;
            continue;
        }
        if (src_data[i] != 0u && tenzza::runtime::prim::BitmaskRowValid(src_valid, i)) {
            dst_data[row] = 1u;
        }
    }
    if (local_oob != 0u) atomicOr(d_oob, 1u);
}

template <typename T>
inline int32_t CopyScalarToHostAndSync(hipStream_t stream, const T *d_src, void *h_meta, T &out) {
    auto *h_dst = reinterpret_cast<T *>(h_meta);
    TENZZA_TRY_HIP(hipMemcpyAsync(h_dst, d_src, sizeof(T), hipMemcpyDeviceToHost, stream));
    const int32_t rc = SyncAndCheck(stream);
    if (rc != TENZZA_PRIM_OK) return rc;
    out = *h_dst;
    return TENZZA_PRIM_OK;
}

// ---------------------------------------------------------------------------
// Canonical Order Key, 128-bit Arithmetic, and Portable Atomics
// ---------------------------------------------------------------------------

struct alignas(16) CanonicalKey64 {
    uint64_t bits;
    uint64_t is_null;

    __host__ __device__ __forceinline__ bool operator==(const CanonicalKey64 &o) const {
        return is_null == o.is_null && bits == o.bits;
    }
};

template <typename T>
struct ValidAggState {
    T val;
    uint64_t has_val;
};

__host__ __device__ __forceinline__ uint64_t EncodeOrderBits(const void *data, int32_t dt,
                                                             uint64_t idx) {
    switch (dt) {
    case TENZZA_DTYPE_I32:
        return static_cast<uint64_t>(
            static_cast<uint32_t>(static_cast<const int32_t *>(data)[idx]) ^ 0x80000000u);
    case TENZZA_DTYPE_U32: return static_cast<uint64_t>(static_cast<const uint32_t *>(data)[idx]);
    case TENZZA_DTYPE_F32:
        return static_cast<uint64_t>(
            tenzza::runtime::prim::FloatToCanonicalOrderKey(static_cast<const float *>(data)[idx]));
    case TENZZA_DTYPE_I64:
        return static_cast<uint64_t>(static_cast<const int64_t *>(data)[idx]) ^
               0x8000000000000000ULL;
    case TENZZA_DTYPE_U64: return static_cast<const uint64_t *>(data)[idx];
    case TENZZA_DTYPE_F64:
        return tenzza::runtime::prim::DoubleToCanonicalOrderKey(static_cast<const double *>(data)[idx]);
    default: return 0ULL;
    }
}

__host__ __device__ __forceinline__ void DecodeOrderBits(void *data, int32_t dt, uint64_t idx,
                                                         uint64_t bits) {
    switch (dt) {
    case TENZZA_DTYPE_I32:
        static_cast<int32_t *>(data)[idx] =
            static_cast<int32_t>(static_cast<uint32_t>(bits) ^ 0x80000000u);
        break;
    case TENZZA_DTYPE_U32: static_cast<uint32_t *>(data)[idx] = static_cast<uint32_t>(bits); break;
    case TENZZA_DTYPE_F32:
        static_cast<float *>(data)[idx] =
            tenzza::runtime::prim::CanonicalOrderKeyToFloat(static_cast<uint32_t>(bits));
        break;
    case TENZZA_DTYPE_I64:
        static_cast<int64_t *>(data)[idx] = static_cast<int64_t>(bits ^ 0x8000000000000000ULL);
        break;
    case TENZZA_DTYPE_U64: static_cast<uint64_t *>(data)[idx] = bits; break;
    case TENZZA_DTYPE_F64:
        static_cast<double *>(data)[idx] = tenzza::runtime::prim::CanonicalOrderKeyToDouble(bits);
        break;
    default: break;
    }
}

__host__ __device__ __forceinline__ void WriteZeroNumeric(void *data, int32_t dt, uint64_t idx) {
    switch (dt) {
    case TENZZA_DTYPE_I32: static_cast<int32_t *>(data)[idx] = 0; break;
    case TENZZA_DTYPE_U32: static_cast<uint32_t *>(data)[idx] = 0u; break;
    case TENZZA_DTYPE_F32: static_cast<float *>(data)[idx] = 0.0f; break;
    case TENZZA_DTYPE_I64: static_cast<int64_t *>(data)[idx] = 0LL; break;
    case TENZZA_DTYPE_U64: static_cast<uint64_t *>(data)[idx] = 0ULL; break;
    case TENZZA_DTYPE_F64: static_cast<double *>(data)[idx] = 0.0; break;
    default: break;
    }
}

__host__ __device__ __forceinline__ void WriteIntOut(void *out, int32_t dt, uint64_t idx,
                                                     uint64_t v) {
    switch (dt) {
    case TENZZA_DTYPE_I64: static_cast<int64_t *>(out)[idx] = static_cast<int64_t>(v); break;
    case TENZZA_DTYPE_U64: static_cast<uint64_t *>(out)[idx] = v; break;
    case TENZZA_DTYPE_I32: static_cast<int32_t *>(out)[idx] = static_cast<int32_t>(v); break;
    case TENZZA_DTYPE_U32: static_cast<uint32_t *>(out)[idx] = static_cast<uint32_t>(v); break;
    default: break;
    }
}

__host__ __device__ __forceinline__ TenzzaI128 AddI128(TenzzaI128 a, TenzzaI128 b) {
    const uint64_t lo = a.lo + b.lo;
    const uint64_t carry = (lo < a.lo) ? 1ULL : 0ULL;
    const uint64_t hi_u = static_cast<uint64_t>(a.hi) + static_cast<uint64_t>(b.hi) + carry;
    return TenzzaI128{lo, static_cast<int64_t>(hi_u)};
}

__host__ __device__ __forceinline__ TenzzaI128 I64ToI128(int64_t v) {
    return TenzzaI128{static_cast<uint64_t>(v), (v < 0) ? int64_t{-1} : int64_t{0}};
}

template <typename UIntT, typename StepFn>
__device__ __forceinline__ void AtomicCasUpdate(void *addr, StepFn step) {
    auto *uaddr = reinterpret_cast<UIntT *>(addr);
    UIntT old = *uaddr, assumed = 0;
    do {
        assumed = old;
        old = atomicCAS(uaddr, assumed, step(assumed));
    } while (old != assumed);
}

template <typename OutT>
__device__ __forceinline__ void AtomicAddVal(OutT *addr, OutT val) {
    if constexpr (std::is_same_v<OutT, uint32_t>) {
        atomicAdd(addr, val);
    } else if constexpr (std::is_same_v<OutT, int32_t>) {
        AtomicCasUpdate<uint32_t>(addr, [&](uint32_t a) { return a + static_cast<uint32_t>(val); });
    } else if constexpr (std::is_same_v<OutT, uint64_t>) {
        atomicAdd(reinterpret_cast<unsigned long long *>(addr),
                  static_cast<unsigned long long>(val));
    } else if constexpr (std::is_same_v<OutT, int64_t>) {
        AtomicCasUpdate<unsigned long long>(addr, [&](unsigned long long a) {
            return static_cast<unsigned long long>(static_cast<uint64_t>(a) +
                                                   static_cast<uint64_t>(val));
        });
    } else if constexpr (std::is_same_v<OutT, float>) {
        AtomicCasUpdate<uint32_t>(
            addr, [&](uint32_t a) { return __float_as_uint(__uint_as_float(a) + val); });
    } else {
        AtomicCasUpdate<unsigned long long>(addr, [&](unsigned long long a) {
            const double next = __longlong_as_double(static_cast<long long>(a)) + val;
            return static_cast<unsigned long long>(__double_as_longlong(next));
        });
    }
}

template <typename PredFn>
__device__ __forceinline__ void PackWord64(uint64_t w, uint64_t num_words, uint64_t n,
                                           uint64_t *valid_out, uint32_t *any_null_out,
                                           PredFn is_valid) {
    uint64_t word = 0ULL;
    const uint64_t base = w << 6u;
    const uint64_t limit = (base + 64ULL < n) ? 64ULL : (n - base);
    for (uint64_t b = 0ULL; b < limit; ++b) {
        if (is_valid(base + b)) word |= (1ULL << b);
    }
    if (valid_out) valid_out[w] = word;
    if (any_null_out && word != WordTailMask(w, num_words, n)) *any_null_out = 1u;
}

// ---------------------------------------------------------------------------
// Shared Bitmask & Canonical Key Kernels
// ---------------------------------------------------------------------------

__global__ void FillAllValidBitmaskKernel(uint64_t *valid_bits, uint64_t n) {
    const uint64_t nw = (n + 63ULL) >> 6u;
    TENZZA_GRID_STRIDE(w, nw) { valid_bits[w] = WordTailMask(w, nw, n); }
}

__global__ void EncodeCanonicalKey64Kernel(const void *data, const uint64_t *valid_bits,
                                           int32_t dtype, uint64_t n, CanonicalKey64 *out) {
    TENZZA_GRID_STRIDE(i, n) {
        out[i] = tenzza::runtime::prim::BitmaskRowValid(valid_bits, i)
                     ? CanonicalKey64{EncodeOrderBits(data, dtype, i), 0ULL}
                     : CanonicalKey64{0ULL, 1ULL};
    }
}

__global__ void DecodeCanonicalKey64DataKernel(const CanonicalKey64 *in, uint64_t n, int32_t dtype,
                                               void *data_out) {
    TENZZA_GRID_STRIDE(i, n) {
        if (in[i].is_null == 0ULL) DecodeOrderBits(data_out, dtype, i, in[i].bits);
        else WriteZeroNumeric(data_out, dtype, i);
    }
}

__global__ void PackCanonicalKey64ValidKernel(const CanonicalKey64 *in, uint64_t n,
                                              uint64_t *valid_out, uint32_t *any_null_out) {
    const uint64_t nw = (n + 63ULL) >> 6u;
    TENZZA_GRID_STRIDE(w, nw) {
        PackWord64(w, nw, n, valid_out, any_null_out,
                   [&](uint64_t row) { return in[row].is_null == 0ULL; });
    }
}

// ---------------------------------------------------------------------------
// Primitive 7: Binary Search & Repeat-Interleave Kernels
// ---------------------------------------------------------------------------

template <typename T>
__device__ __forceinline__ auto BinarySearchKey(T v) {
    if constexpr (std::is_same_v<T, float>) return tenzza::runtime::prim::FloatToCanonicalOrderKey(v);
    else if constexpr (std::is_same_v<T, double>) return tenzza::runtime::prim::DoubleToCanonicalOrderKey(v);
    else return v;
}

template <typename T, bool IsUpper>
__global__ void BinarySearchKernel(const T *haystack, uint64_t hay_n, const T *needles,
                                   uint64_t needle_n, uint32_t *out_positions) {
    TENZZA_GRID_STRIDE(i, needle_n) {
        const auto nkey = BinarySearchKey(needles[i]);
        uint64_t lo = 0ULL, hi = hay_n;
        while (lo < hi) {
            const uint64_t mid = lo + ((hi - lo) >> 1u);
            const auto hkey = BinarySearchKey(haystack[mid]);
            if constexpr (IsUpper) {
                if (nkey < hkey) hi = mid; else lo = mid + 1ULL;
            } else {
                if (hkey < nkey) lo = mid + 1ULL; else hi = mid;
            }
        }
        out_positions[i] = static_cast<uint32_t>(lo);
    }
}

__global__ void WidenU32ToU64Kernel(const uint32_t *in, uint64_t n, uint64_t *out) {
    TENZZA_GRID_STRIDE(i, n) { out[i] = static_cast<uint64_t>(in[i]); }
}

__device__ __forceinline__ uint64_t UpperBoundU64(const uint64_t *prefix, uint64_t n,
                                                  uint64_t target) {
    uint64_t lo = 0ULL, hi = n;
    while (lo < hi) {
        const uint64_t mid = lo + ((hi - lo) >> 1u);
        if (target < prefix[mid]) hi = mid; else lo = mid + 1ULL;
    }
    return lo;
}

template <typename ElemT>
__global__ void RepeatInterleaveDataKernel(const ElemT *src, const uint64_t *prefix, uint64_t src_n,
                                           uint64_t total_out, ElemT *dst) {
    TENZZA_GRID_STRIDE(out_i, total_out) {
        const uint64_t src_idx = UpperBoundU64(prefix, src_n, out_i);
        if (src_idx < src_n) dst[out_i] = src[src_idx];
    }
}

__global__ void RepeatInterleaveValidKernel(const uint64_t *src_valid, const uint64_t *prefix,
                                            uint64_t src_n, uint64_t total_out, uint64_t *dst_valid,
                                            uint32_t *any_null_out) {
    const uint64_t nw = (total_out + 63ULL) >> 6u;
    TENZZA_GRID_STRIDE(w, nw) {
        PackWord64(w, nw, total_out, dst_valid, any_null_out, [&](uint64_t out_i) {
            const uint64_t src_idx = UpperBoundU64(prefix, src_n, out_i);
            return src_idx < src_n && tenzza::runtime::prim::BitmaskRowValid(src_valid, src_idx);
        });
    }
}

// ---------------------------------------------------------------------------
// Primitive 8: Reduce-By-Key Functors & Kernels
// ---------------------------------------------------------------------------

template <typename T>
struct IsValidAggState : std::false_type {};
template <typename T>
struct IsValidAggState<ValidAggState<T>> : std::true_type {};

template <typename T, typename CombineFn>
struct ValidReduceOp {
    CombineFn combine;
    __host__ __device__ __forceinline__ ValidAggState<T>
    operator()(const ValidAggState<T> &a, const ValidAggState<T> &b) const {
        if (!a.has_val) return b;
        if (!b.has_val) return a;
        return ValidAggState<T>{combine(a.val, b.val), 1ULL};
    }
};

struct PlusU64Op {
    __host__ __device__ __forceinline__ uint64_t operator()(uint64_t a, uint64_t b) const {
        return a + b;
    }
};
struct PlusF64Op {
    __host__ __device__ __forceinline__ double operator()(double a, double b) const { return a + b; }
};
struct PlusI128Op {
    __host__ __device__ __forceinline__ TenzzaI128 operator()(TenzzaI128 a, TenzzaI128 b) const {
        return AddI128(a, b);
    }
};
struct MinU64Op {
    __host__ __device__ __forceinline__ uint64_t operator()(uint64_t a, uint64_t b) const {
        return a < b ? a : b;
    }
};
struct MaxU64Op {
    __host__ __device__ __forceinline__ uint64_t operator()(uint64_t a, uint64_t b) const {
        return a > b ? a : b;
    }
};

__global__ void PrepCountValsKernel(const uint64_t *valid_bits, uint64_t n, uint64_t *out) {
    TENZZA_GRID_STRIDE(i, n) { out[i] = tenzza::runtime::prim::BitmaskRowValid(valid_bits, i) ? 1ULL : 0ULL; }
}

__global__ void UnpackCountValsKernel(const uint64_t *in, uint64_t n, int32_t out_dt, void *out) {
    TENZZA_GRID_STRIDE(i, n) { WriteIntOut(out, out_dt, i, in[i]); }
}

__global__ void PrepIntSumValsKernel(const void *data, const uint64_t *valid_bits, int32_t in_dt,
                                     uint64_t n, ValidAggState<uint64_t> *out) {
    TENZZA_GRID_STRIDE(i, n) {
        if (!tenzza::runtime::prim::BitmaskRowValid(valid_bits, i)) {
            out[i] = ValidAggState<uint64_t>{0ULL, 0ULL};
            continue;
        }
        uint64_t v = 0ULL;
        switch (in_dt) {
        case TENZZA_DTYPE_I32:
            v = static_cast<uint64_t>(static_cast<int64_t>(static_cast<const int32_t *>(data)[i]));
            break;
        case TENZZA_DTYPE_U32: v = static_cast<uint64_t>(static_cast<const uint32_t *>(data)[i]); break;
        case TENZZA_DTYPE_I64: v = static_cast<uint64_t>(static_cast<const int64_t *>(data)[i]); break;
        case TENZZA_DTYPE_U64: v = static_cast<const uint64_t *>(data)[i]; break;
        default: break;
        }
        out[i] = ValidAggState<uint64_t>{v, 1ULL};
    }
}

__global__ void UnpackIntSumValsKernel(const ValidAggState<uint64_t> *in, uint64_t n,
                                       int32_t out_dt, void *out) {
    TENZZA_GRID_STRIDE(i, n) { WriteIntOut(out, out_dt, i, in[i].has_val ? in[i].val : 0ULL); }
}

__global__ void PrepFloatSumValsKernel(const void *data, const uint64_t *valid_bits, int32_t in_dt,
                                       uint64_t n, ValidAggState<double> *out) {
    TENZZA_GRID_STRIDE(i, n) {
        if (!tenzza::runtime::prim::BitmaskRowValid(valid_bits, i)) {
            out[i] = ValidAggState<double>{0.0, 0ULL};
            continue;
        }
        double v = 0.0;
        switch (in_dt) {
        case TENZZA_DTYPE_F32: v = static_cast<double>(static_cast<const float *>(data)[i]); break;
        case TENZZA_DTYPE_F64: v = static_cast<const double *>(data)[i]; break;
        case TENZZA_DTYPE_I32: v = static_cast<double>(static_cast<const int32_t *>(data)[i]); break;
        case TENZZA_DTYPE_U32: v = static_cast<double>(static_cast<const uint32_t *>(data)[i]); break;
        case TENZZA_DTYPE_I64: v = static_cast<double>(static_cast<const int64_t *>(data)[i]); break;
        case TENZZA_DTYPE_U64: v = static_cast<double>(static_cast<const uint64_t *>(data)[i]); break;
        default: break;
        }
        out[i] = ValidAggState<double>{v, 1ULL};
    }
}

__global__ void UnpackFloatSumValsKernel(const ValidAggState<double> *in, uint64_t n,
                                         int32_t out_dt, void *out) {
    TENZZA_GRID_STRIDE(i, n) {
        const double v = in[i].has_val ? in[i].val : 0.0;
        if (out_dt == TENZZA_DTYPE_F32) static_cast<float *>(out)[i] = static_cast<float>(v);
        else static_cast<double *>(out)[i] = v;
    }
}

__global__ void PrepI128SumValsKernel(const void *data, const uint64_t *valid_bits, int32_t in_dt,
                                      uint64_t n, ValidAggState<TenzzaI128> *out) {
    TENZZA_GRID_STRIDE(i, n) {
        if (!tenzza::runtime::prim::BitmaskRowValid(valid_bits, i)) {
            out[i] = ValidAggState<TenzzaI128>{TenzzaI128{0ULL, 0LL}, 0ULL};
            continue;
        }
        TenzzaI128 v{0ULL, 0LL};
        switch (in_dt) {
        case TENZZA_DTYPE_I32: v = I64ToI128(static_cast<const int32_t *>(data)[i]); break;
        case TENZZA_DTYPE_U32: v = TenzzaI128{static_cast<const uint32_t *>(data)[i], 0LL}; break;
        case TENZZA_DTYPE_I64: v = I64ToI128(static_cast<const int64_t *>(data)[i]); break;
        case TENZZA_DTYPE_U64: v = TenzzaI128{static_cast<const uint64_t *>(data)[i], 0LL}; break;
        case TENZZA_DTYPE_I128: v = static_cast<const TenzzaI128 *>(data)[i]; break;
        default: break;
        }
        out[i] = ValidAggState<TenzzaI128>{v, 1ULL};
    }
}

__global__ void UnpackI128SumValsKernel(const ValidAggState<TenzzaI128> *in, uint64_t n,
                                        TenzzaI128 *out) {
    TENZZA_GRID_STRIDE(i, n) { out[i] = in[i].has_val ? in[i].val : TenzzaI128{0ULL, 0LL}; }
}

__global__ void PrepMinMaxValsKernel(const void *data, const uint64_t *valid_bits, int32_t in_dt,
                                     uint64_t n, ValidAggState<uint64_t> *out) {
    TENZZA_GRID_STRIDE(i, n) {
        out[i] = tenzza::runtime::prim::BitmaskRowValid(valid_bits, i)
                     ? ValidAggState<uint64_t>{EncodeOrderBits(data, in_dt, i), 1ULL}
                     : ValidAggState<uint64_t>{0ULL, 0ULL};
    }
}

__global__ void UnpackMinMaxValsKernel(const ValidAggState<uint64_t> *in, uint64_t n,
                                       int32_t out_dt, void *out) {
    TENZZA_GRID_STRIDE(i, n) {
        if (in[i].has_val) DecodeOrderBits(out, out_dt, i, in[i].val);
        else WriteZeroNumeric(out, out_dt, i);
    }
}

template <typename T>
__global__ void PackValidAggStateBitsKernel(const ValidAggState<T> *in, uint64_t n,
                                            uint64_t *valid_out, uint32_t *any_null_out) {
    const uint64_t nw = (n + 63ULL) >> 6u;
    TENZZA_GRID_STRIDE(w, nw) {
        PackWord64(w, nw, n, valid_out, any_null_out,
                   [&](uint64_t row) { return in[row].has_val != 0ULL; });
    }
}

// ---------------------------------------------------------------------------
// Primitive 9: Histogram & Scatter-Add Kernels
// ---------------------------------------------------------------------------

template <typename OutT>
__global__ void BincountDirectKernel(const uint32_t *d_bins, uint64_t row_count, uint32_t num_bins,
                                     OutT *out) {
    TENZZA_GRID_STRIDE(i, row_count) {
        const uint32_t bin = d_bins[i];
        if (bin < num_bins) AtomicAddVal(out + bin, static_cast<OutT>(1));
    }
}

template <typename OutT>
__global__ void BincountSharedKernel(const uint32_t *d_bins, uint64_t row_count, uint32_t num_bins,
                                     OutT *out) {
    __shared__ uint32_t s_bins[kSharedHistMaxBins];
    for (uint32_t b = threadIdx.x; b < num_bins; b += blockDim.x) s_bins[b] = 0u;
    __syncthreads();
    TENZZA_GRID_STRIDE(i, row_count) {
        const uint32_t bin = d_bins[i];
        if (bin < num_bins) atomicAdd(&s_bins[bin], 1u);
    }
    __syncthreads();
    for (uint32_t b = threadIdx.x; b < num_bins; b += blockDim.x) {
        if (s_bins[b] != 0u) AtomicAddVal(out + b, static_cast<OutT>(s_bins[b]));
    }
}

template <typename InT, typename OutT>
__global__ void ScatterAddKernel(const uint32_t *d_bins, const InT *weights,
                                 const uint64_t *valid_bits, uint64_t row_count, uint32_t num_bins,
                                 OutT *out) {
    TENZZA_GRID_STRIDE(i, row_count) {
        const uint32_t bin = d_bins[i];
        if (bin < num_bins && tenzza::runtime::prim::BitmaskRowValid(valid_bits, i)) {
            AtomicAddVal(out + bin, static_cast<OutT>(weights[i]));
        }
    }
}

// ---------------------------------------------------------------------------
// Primitive 10: Elementwise / Where / Arange / Cat / Fill / Validity Kernels
// ---------------------------------------------------------------------------

template <typename ElemT>
__global__ void WhereDataKernel(const uint8_t *cond, const ElemT *lhs, const ElemT *rhs, uint64_t n,
                                ElemT *dst) {
    TENZZA_GRID_STRIDE(i, n) { dst[i] = (cond[i] != 0u) ? lhs[i] : rhs[i]; }
}

__global__ void WhereDataU8VecKernel(const uint8_t *__restrict__ cond,
                                     const uint8_t *__restrict__ lhs,
                                     const uint8_t *__restrict__ rhs, uint64_t n,
                                     uint8_t *__restrict__ dst) {
    const uint64_t n16 = n >> 4u;
    const uint4 *c4 = reinterpret_cast<const uint4 *>(cond);
    const uint4 *l4 = reinterpret_cast<const uint4 *>(lhs);
    const uint4 *r4 = reinterpret_cast<const uint4 *>(rhs);
    uint4 *d4 = reinterpret_cast<uint4 *>(dst);
    auto sel4 = [](uint32_t c, uint32_t l, uint32_t r) -> uint32_t {
        uint32_t m = 0u;
        if (c & 0x000000FFu) m |= 0x000000FFu;
        if (c & 0x0000FF00u) m |= 0x0000FF00u;
        if (c & 0x00FF0000u) m |= 0x00FF0000u;
        if (c & 0xFF000000u) m |= 0xFF000000u;
        return (l & m) | (r & ~m);
    };
    TENZZA_GRID_STRIDE(i, n16) {
        const uint4 cv = c4[i];
        const uint4 lv = l4[i];
        const uint4 rv = r4[i];
        uint4 out;
        out.x = sel4(cv.x, lv.x, rv.x);
        out.y = sel4(cv.y, lv.y, rv.y);
        out.z = sel4(cv.z, lv.z, rv.z);
        out.w = sel4(cv.w, lv.w, rv.w);
        d4[i] = out;
    }
    const uint64_t tail_base = n16 << 4u;
    for (uint64_t i = tail_base + static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += static_cast<uint64_t>(gridDim.x) * blockDim.x) {
        dst[i] = (cond[i] != 0u) ? lhs[i] : rhs[i];
    }
}

__global__ void WhereValidKernel(const uint8_t *cond, const uint64_t *lhs_v, const uint64_t *rhs_v,
                                 uint64_t n, uint64_t *dst_v, uint32_t *any_null_out) {
    const uint64_t nw = (n + 63ULL) >> 6u;
    TENZZA_GRID_STRIDE(w, nw) {
        PackWord64(w, nw, n, dst_v, any_null_out, [&](uint64_t row) {
            return (cond[row] != 0u) ? tenzza::runtime::prim::BitmaskRowValid(lhs_v, row)
                                     : tenzza::runtime::prim::BitmaskRowValid(rhs_v, row);
        });
    }
}

template <typename IntT>
__global__ void ArangeKernel(uint64_t start_bits, uint64_t step_bits, uint64_t n, IntT *dst) {
    TENZZA_GRID_STRIDE(i, n) { dst[i] = static_cast<IntT>(start_bits + i * step_bits); }
}

__global__ void CatValidKernel(const uint64_t *lhs_v, uint64_t n1, const uint64_t *rhs_v,
                               uint64_t total, uint64_t *dst_v, uint32_t *any_null_out) {
    const uint64_t nw = (total + 63ULL) >> 6u;
    TENZZA_GRID_STRIDE(w, nw) {
        PackWord64(w, nw, total, dst_v, any_null_out, [&](uint64_t row) {
            return (row < n1) ? tenzza::runtime::prim::BitmaskRowValid(lhs_v, row)
                              : tenzza::runtime::prim::BitmaskRowValid(rhs_v, row - n1);
        });
    }
}

template <typename ElemT>
__global__ void FillKernel(ElemT value, uint64_t n, ElemT *dst) {
    TENZZA_GRID_STRIDE(i, n) { dst[i] = value; }
}

__global__ void ValidityBitwiseKernel(int32_t op_kind, const uint64_t *lhs_v, const uint64_t *rhs_v,
                                      uint64_t n, uint64_t *dst_v, uint32_t *any_null_out) {
    const uint64_t nw = (n + 63ULL) >> 6u;
    TENZZA_GRID_STRIDE(w, nw) {
        const uint64_t a = lhs_v ? lhs_v[w] : ~0ULL;
        const uint64_t b = rhs_v ? rhs_v[w] : ~0ULL;
        const uint64_t mask = WordTailMask(w, nw, n);
        const uint64_t res = (op_kind == TENZZA_EW_VALIDITY_AND)
                                 ? ((a & b) & mask)
                                 : ((op_kind == TENZZA_EW_VALIDITY_OR) ? ((a | b) & mask)
                                                                         : ((~a) & mask));
        dst_v[w] = res;
        if (any_null_out && res != mask) *any_null_out = 1u;
    }
}

// Each lane writes one byte, padding the last word with clear bits.
// Count flags in registers and issue only one atomic per block.
__global__ void PackEqualU8Kernel(const uint8_t *values, const uint64_t *valid, uint32_t n,
                                   uint8_t key, uint64_t *output) {
    __shared__ uint32_t counts[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    uint32_t count = 0;
    const uint32_t bytes = ((n + 63u) >> 6u) * 8u;
    for (uint32_t b = blockIdx.x * kBlockThreads + tid; b < bytes; b += gridDim.x * kBlockThreads) {
        const uint32_t base = b * 8u;
        uint32_t bits = 0u;
#pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) {
            if (base + i < n && values[base + i] == key) bits |= 1u << i;
        }
        if (valid) bits &= static_cast<uint32_t>(valid[b >> 3u] >> ((b & 7u) * 8u));
        reinterpret_cast<uint8_t *>(output + 1u)[b] = static_cast<uint8_t>(bits);
        count += static_cast<uint32_t>(__popc(bits));
    }
    counts[tid] = count;
    __syncthreads();
    for (uint32_t step = kBlockThreads / 2u; step; step >>= 1u) {
        if (tid < step) counts[tid] += counts[tid + step];
        __syncthreads();
    }
    if (!tid && counts[0]) atomicAdd(reinterpret_cast<unsigned long long *>(output), counts[0]);
}

template <bool kHasInMask, bool kIntersect>
__global__ __launch_bounds__(kBlockThreads) void PackBoolToBitmaskKernel(
    const uint8_t *__restrict__ d_bool_data, const uint64_t *__restrict__ d_valid_bits,
    const uint64_t *__restrict__ d_in_mask, uint64_t row_count,
    uint64_t *__restrict__ d_dst_bits) {
    __shared__ uint8_t s_bits[kBlockThreads];
    __shared__ uint64_t s_in_w[4];
    if constexpr (!kHasInMask) {
        (void)s_in_w;
        (void)d_in_mask;
    }
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < row_count; block_row += block_stride) {
        const uint64_t w_base = block_row >> 6u;
        if constexpr (kHasInMask) {
            if (tid < 4u) {
                const uint64_t w = w_base + static_cast<uint64_t>(tid);
                s_in_w[tid] = ((w << 6u) < row_count) ? d_in_mask[w] : 0ULL;
            }
            __syncthreads();
            if ((s_in_w[0] | s_in_w[1] | s_in_w[2] | s_in_w[3]) == 0ULL) {
                if (tid < 4u && d_dst_bits != d_in_mask) {
                    const uint64_t w = w_base + static_cast<uint64_t>(tid);
                    if ((w << 6u) < row_count) d_dst_bits[w] = 0ULL;
                }
                __syncthreads();
                continue;
            }
        }
        const uint64_t row = block_row + static_cast<uint64_t>(tid);
        uint8_t bit = 0u;
        if (row < row_count) {
            bool active = true;
            if constexpr (kHasInMask) {
                active = ((s_in_w[tid >> 6u] >> (tid & 63u)) & 1ULL) != 0ULL;
            }
            if (active && d_bool_data[row] != 0u) {
                if (d_valid_bits == nullptr ||
                    ((d_valid_bits[row >> 6u] >> (row & 63u)) & 1ULL) != 0ULL) {
                    bit = 1u;
                }
            }
        }
        s_bits[tid] = bit;
        __syncthreads();
        if (tid < 4u) {
            const uint64_t w = w_base + static_cast<uint64_t>(tid);
            if ((w << 6u) < row_count) {
                uint64_t word = 0ULL;
                const uint32_t base = tid * 64u;
                for (uint32_t b = 0u; b < 64u; ++b) {
                    if (s_bits[base + b] != 0u) word |= (1ULL << b);
                }
                if constexpr (kIntersect) {
                    d_dst_bits[w] &= word;
                } else {
                    d_dst_bits[w] = word;
                }
            }
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// Host Orchestration Helpers
// ---------------------------------------------------------------------------

template <typename Fn>
int32_t DispatchByByteWidth(size_t width, Fn &&fn) {
    switch (width) {
    case 1u: fn(uint8_t{}); return TENZZA_PRIM_OK;
    case 2u: fn(uint16_t{}); return TENZZA_PRIM_OK;
    case 4u: fn(uint32_t{}); return TENZZA_PRIM_OK;
    case 8u: fn(uint64_t{}); return TENZZA_PRIM_OK;
    case 16u: fn(TenzzaI128{}); return TENZZA_PRIM_OK;
    default: return TENZZA_PRIM_ERR_UNSUPPORTED_DTYPE;
    }
}

template <typename LaunchValidFn>
int32_t FinalizeOptionalValid(tenzza::runtime::arena_pool::ExecSlotLease &sc, bool has_src_valid,
                              TenzzaColumnView *dst_out, uint64_t n, uint32_t *d_any_null,
                              LaunchValidFn &&launch_valid) {
    hipStream_t stream = sc.stream();
    uint8_t has_nulls = 0u;
    if (dst_out->d_valid_bits != nullptr) {
        const uint64_t words = NumBitmaskWords(n);
        if (has_src_valid) {
            TENZZA_TRY_HIP(hipMemsetAsync(d_any_null, 0, sizeof(uint32_t), stream));
            launch_valid(words, d_any_null, stream);
            uint32_t any_null = 0u;
            const int32_t rc = CopyScalarToHostAndSync(stream, d_any_null, sc.h_meta(), any_null);
            if (rc != TENZZA_PRIM_OK) return rc;
            has_nulls = (any_null != 0u) ? 1u : 0u;
        } else {
            FillAllValidBitmaskKernel<<<GridBlocks(words), kBlockThreads, 0, stream>>>(
                dst_out->d_valid_bits, n);
            const int32_t rc = SyncAndCheck(stream);
            if (rc != TENZZA_PRIM_OK) return rc;
        }
    } else {
        const int32_t rc = SyncAndCheck(stream);
        if (rc != TENZZA_PRIM_OK) return rc;
    }
    dst_out->row_count = n;
    dst_out->has_nulls = has_nulls;
    return TENZZA_PRIM_OK;
}

template <typename IntT>
int32_t RunRleNonNullInt(const TenzzaColumnView *keys_in, TenzzaColumnView *unique_keys_out,
                         uint32_t *d_run_lengths_out, uint64_t *h_num_runs_out,
                         int32_t device_id) {
    const uint64_t n = keys_in->row_count;
    const auto *d_in = reinterpret_cast<const IntT *>(keys_in->d_data);
    auto *d_out = reinterpret_cast<IntT *>(unique_keys_out->d_data);

    tenzza::runtime::DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST, 0u, device_id);
    if (!sc) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream, device_id)) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;

    size_t temp_bytes = 0u;
    TENZZA_TRY_HIP(tenzza::runtime::prim::RunLengthEncode(nullptr, temp_bytes, d_in, d_out, d_run_lengths_out,
                                                static_cast<uint64_t *>(nullptr),
                                                static_cast<size_t>(n), stream));
    const size_t temp_alloc = std::max<size_t>(temp_bytes, kMinScratchBytes);
    size_t total_need = 0u;
    if (!AddAlignedRegion(total_need, 1u, sizeof(uint64_t)) ||
        !AddAlignedRegion(total_need, temp_alloc, 1u)) {
        return TENZZA_PRIM_ERR_OVERFLOW;
    }
    if (!sc.Ensure(total_need, 64u, device_id)) return TENZZA_PRIM_ERR_DEVICE_ALLOC;

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    auto *d_num_runs = ba.Alloc<uint64_t>(1u);
    void *d_temp = ba.AllocRaw(temp_alloc);
    if (!d_num_runs || !d_temp) return TENZZA_PRIM_ERR_DEVICE_ALLOC;

    size_t exec_temp = temp_alloc;
    TENZZA_TRY_HIP(tenzza::runtime::prim::RunLengthEncode(d_temp, exec_temp, d_in, d_out, d_run_lengths_out,
                                                d_num_runs, static_cast<size_t>(n), stream));

    uint64_t num_runs = 0u;
    const int32_t rc = CopyScalarToHostAndSync(stream, d_num_runs, sc.h_meta(), num_runs);
    if (rc != TENZZA_PRIM_OK) return rc;

    *h_num_runs_out = num_runs;
    unique_keys_out->row_count = num_runs;
    unique_keys_out->has_nulls = 0u;
    if (unique_keys_out->d_valid_bits != nullptr && num_runs > 0u) {
        FillAllValidBitmaskKernel<<<GridBlocks(NumBitmaskWords(num_runs)), kBlockThreads, 0,
                                    stream>>>(unique_keys_out->d_valid_bits, num_runs);
        return SyncAndCheck(stream);
    }
    return TENZZA_PRIM_OK;
}

template <typename StateT, typename ReductionOp, typename PrepFn, typename UnpackFn>
int32_t RunReduceByKeyWithState(const TenzzaColumnView *sorted_keys,
                                TenzzaColumnView *unique_keys_out,
                                TenzzaColumnView *agg_values_out, uint64_t *h_num_groups_out,
                                int32_t device_id, ReductionOp red_op, PrepFn prep_fn,
                                UnpackFn unpack_fn) {
    const uint64_t n = sorted_keys->row_count;
    size_t est_bytes = 0u;
    if (!AddAlignedRegion(est_bytes, n, sizeof(CanonicalKey64) * 2u) ||
        !AddAlignedRegion(est_bytes, n, sizeof(StateT) * 2u)) {
        return TENZZA_PRIM_ERR_OVERFLOW;
    }

    tenzza::runtime::DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(ChooseLane(est_bytes), 0u, device_id);
    if (!sc) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream, device_id)) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;

    size_t temp_bytes = 0u;
    TENZZA_TRY_HIP(tenzza::runtime::prim::ReduceByKey(
        nullptr, temp_bytes, static_cast<const CanonicalKey64 *>(nullptr),
        static_cast<CanonicalKey64 *>(nullptr), static_cast<const StateT *>(nullptr),
        static_cast<StateT *>(nullptr), static_cast<uint64_t *>(nullptr), red_op,
        static_cast<size_t>(n), stream));
    const size_t temp_alloc = std::max<size_t>(temp_bytes, kMinScratchBytes);

    size_t total_need = 0u;
    if (!AddAlignedRegion(total_need, n, sizeof(CanonicalKey64)) ||
        !AddAlignedRegion(total_need, n, sizeof(CanonicalKey64)) ||
        !AddAlignedRegion(total_need, n, sizeof(StateT)) ||
        !AddAlignedRegion(total_need, n, sizeof(StateT)) ||
        !AddAlignedRegion(total_need, 1u, sizeof(uint64_t)) ||
        !AddAlignedRegion(total_need, 2u, sizeof(uint32_t)) ||
        !AddAlignedRegion(total_need, temp_alloc, 1u)) {
        return TENZZA_PRIM_ERR_OVERFLOW;
    }
    if (!sc.Ensure(total_need, 64u, device_id)) return TENZZA_PRIM_ERR_DEVICE_ALLOC;

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    auto *d_ckeys_in = ba.Alloc<CanonicalKey64>(static_cast<size_t>(n));
    auto *d_ckeys_out = ba.Alloc<CanonicalKey64>(static_cast<size_t>(n));
    auto *d_vals_in = ba.Alloc<StateT>(static_cast<size_t>(n));
    auto *d_vals_out = ba.Alloc<StateT>(static_cast<size_t>(n));
    auto *d_num_groups = ba.Alloc<uint64_t>(1u);
    auto *d_any_null = ba.Alloc<uint32_t>(2u);
    void *d_temp = ba.AllocRaw(temp_alloc);
    if (!d_ckeys_in || !d_ckeys_out || !d_vals_in || !d_vals_out || !d_num_groups ||
        !d_any_null || !d_temp) {
        return TENZZA_PRIM_ERR_DEVICE_ALLOC;
    }

    EncodeCanonicalKey64Kernel<<<GridBlocks(n), kBlockThreads, 0, stream>>>(
        sorted_keys->d_data, sorted_keys->d_valid_bits, sorted_keys->dtype, n, d_ckeys_in);
    prep_fn(d_vals_in, stream);

    size_t exec_temp = temp_alloc;
    TENZZA_TRY_HIP(tenzza::runtime::prim::ReduceByKey(d_temp, exec_temp, d_ckeys_in, d_ckeys_out, d_vals_in,
                                            d_vals_out, d_num_groups, red_op,
                                            static_cast<size_t>(n), stream));

    uint64_t num_groups = 0u;
    const int32_t rc = CopyScalarToHostAndSync(stream, d_num_groups, sc.h_meta(), num_groups);
    if (rc != TENZZA_PRIM_OK) return rc;

    *h_num_groups_out = num_groups;
    unique_keys_out->row_count = num_groups;
    agg_values_out->row_count = num_groups;
    if (num_groups == 0u) {
        unique_keys_out->has_nulls = 0u;
        agg_values_out->has_nulls = 0u;
        return TENZZA_PRIM_OK;
    }

    TENZZA_TRY_HIP(hipMemsetAsync(d_any_null, 0, 2u * sizeof(uint32_t), stream));
    DecodeCanonicalKey64DataKernel<<<GridBlocks(num_groups), kBlockThreads, 0, stream>>>(
        d_ckeys_out, num_groups, unique_keys_out->dtype, unique_keys_out->d_data);

    const uint64_t words = NumBitmaskWords(num_groups);
    if (unique_keys_out->d_valid_bits != nullptr || sorted_keys->d_valid_bits != nullptr) {
        PackCanonicalKey64ValidKernel<<<GridBlocks(words), kBlockThreads, 0, stream>>>(
            d_ckeys_out, num_groups, unique_keys_out->d_valid_bits, d_any_null);
    }

    unpack_fn(d_vals_out, num_groups, stream);
    if constexpr (IsValidAggState<StateT>::value) {
        PackValidAggStateBitsKernel<<<GridBlocks(words), kBlockThreads, 0, stream>>>(
            d_vals_out, num_groups, agg_values_out->d_valid_bits, d_any_null + 1);
    } else if (agg_values_out->d_valid_bits != nullptr) {
        FillAllValidBitmaskKernel<<<GridBlocks(words), kBlockThreads, 0, stream>>>(
            agg_values_out->d_valid_bits, num_groups);
    }

    auto *h_flags = reinterpret_cast<uint32_t *>(sc.h_meta());
    TENZZA_TRY_HIP(
        hipMemcpyAsync(h_flags, d_any_null, 2u * sizeof(uint32_t), hipMemcpyDeviceToHost, stream));
    const int32_t final_rc = SyncAndCheck(stream);
    if (final_rc != TENZZA_PRIM_OK) return final_rc;

    unique_keys_out->has_nulls =
        (unique_keys_out->d_valid_bits != nullptr && h_flags[0] != 0u) ? 1u : 0u;
    agg_values_out->has_nulls =
        (IsValidAggState<StateT>::value && agg_values_out->d_valid_bits != nullptr && h_flags[1] != 0u)
            ? 1u
            : 0u;
    return TENZZA_PRIM_OK;
}

} // namespace
} // namespace tenzza::runtime::prim_adv

// ============================================================================
// Public C ABI Implementations (Primitives 6-10)
// ============================================================================

extern "C" {

int32_t tenzza_prim_rle_unique(const TenzzaColumnView *keys_in,
                               TenzzaColumnView *unique_keys_out, uint32_t *d_run_lengths_out,
                               uint64_t *h_num_runs_out, int32_t device_id) {
    using namespace tenzza::runtime::prim_adv;
    if (!IsFlat(keys_in) || !IsFlat(unique_keys_out) || !h_num_runs_out || device_id < 0) {
        return TENZZA_PRIM_ERR_INVALID_ARG;
    }
    if (!IsNumericDType(keys_in->dtype)) return TENZZA_PRIM_ERR_UNSUPPORTED_DTYPE;
    if (unique_keys_out->dtype != keys_in->dtype) return TENZZA_PRIM_ERR_INVALID_ARG;

    const uint64_t n = keys_in->row_count;
    if (n == 0u) {
        *h_num_runs_out = 0u;
        unique_keys_out->row_count = 0u;
        unique_keys_out->has_nulls = 0u;
        return TENZZA_PRIM_OK;
    }
    if (n > kMaxU32) return TENZZA_PRIM_ERR_OVERFLOW;
    if (!keys_in->d_data || !unique_keys_out->d_data || !d_run_lengths_out) {
        return TENZZA_PRIM_ERR_INVALID_ARG;
    }

    if (keys_in->d_valid_bits == nullptr) {
        if (keys_in->dtype == TENZZA_DTYPE_I32 || keys_in->dtype == TENZZA_DTYPE_U32) {
            return RunRleNonNullInt<uint32_t>(keys_in, unique_keys_out, d_run_lengths_out,
                                              h_num_runs_out, device_id);
        }
        if (keys_in->dtype == TENZZA_DTYPE_I64 || keys_in->dtype == TENZZA_DTYPE_U64) {
            return RunRleNonNullInt<uint64_t>(keys_in, unique_keys_out, d_run_lengths_out,
                                              h_num_runs_out, device_id);
        }
    }

    size_t est_bytes = 0u;
    if (!AddAlignedRegion(est_bytes, n, sizeof(CanonicalKey64) * 2u)) return TENZZA_PRIM_ERR_OVERFLOW;
    tenzza::runtime::DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(ChooseLane(est_bytes), 0u, device_id);
    if (!sc) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream, device_id)) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;

    size_t temp_bytes = 0u;
    TENZZA_TRY_HIP(tenzza::runtime::prim::RunLengthEncode(
        nullptr, temp_bytes, static_cast<const CanonicalKey64 *>(nullptr),
        static_cast<CanonicalKey64 *>(nullptr), d_run_lengths_out,
        static_cast<uint64_t *>(nullptr), static_cast<size_t>(n), stream));
    const size_t temp_alloc = std::max<size_t>(temp_bytes, kMinScratchBytes);

    size_t total_need = 0u;
    if (!AddAlignedRegion(total_need, n, sizeof(CanonicalKey64)) ||
        !AddAlignedRegion(total_need, n, sizeof(CanonicalKey64)) ||
        !AddAlignedRegion(total_need, 1u, sizeof(uint64_t)) ||
        !AddAlignedRegion(total_need, 1u, sizeof(uint32_t)) ||
        !AddAlignedRegion(total_need, temp_alloc, 1u)) {
        return TENZZA_PRIM_ERR_OVERFLOW;
    }
    if (!sc.Ensure(total_need, 64u, device_id)) return TENZZA_PRIM_ERR_DEVICE_ALLOC;

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    auto *d_ckeys_in = ba.Alloc<CanonicalKey64>(static_cast<size_t>(n));
    auto *d_ckeys_out = ba.Alloc<CanonicalKey64>(static_cast<size_t>(n));
    auto *d_num_runs = ba.Alloc<uint64_t>(1u);
    auto *d_any_null = ba.Alloc<uint32_t>(1u);
    void *d_temp = ba.AllocRaw(temp_alloc);
    if (!d_ckeys_in || !d_ckeys_out || !d_num_runs || !d_any_null || !d_temp) {
        return TENZZA_PRIM_ERR_DEVICE_ALLOC;
    }

    EncodeCanonicalKey64Kernel<<<GridBlocks(n), kBlockThreads, 0, stream>>>(
        keys_in->d_data, keys_in->d_valid_bits, keys_in->dtype, n, d_ckeys_in);

    size_t exec_temp = temp_alloc;
    TENZZA_TRY_HIP(tenzza::runtime::prim::RunLengthEncode(d_temp, exec_temp, d_ckeys_in, d_ckeys_out,
                                                d_run_lengths_out, d_num_runs,
                                                static_cast<size_t>(n), stream));

    uint64_t num_runs = 0u;
    const int32_t rc = CopyScalarToHostAndSync(stream, d_num_runs, sc.h_meta(), num_runs);
    if (rc != TENZZA_PRIM_OK) return rc;

    *h_num_runs_out = num_runs;
    unique_keys_out->row_count = num_runs;
    if (num_runs == 0u) {
        unique_keys_out->has_nulls = 0u;
        return TENZZA_PRIM_OK;
    }

    TENZZA_TRY_HIP(hipMemsetAsync(d_any_null, 0, sizeof(uint32_t), stream));
    DecodeCanonicalKey64DataKernel<<<GridBlocks(num_runs), kBlockThreads, 0, stream>>>(
        d_ckeys_out, num_runs, unique_keys_out->dtype, unique_keys_out->d_data);
    PackCanonicalKey64ValidKernel<<<GridBlocks(NumBitmaskWords(num_runs)), kBlockThreads, 0,
                                    stream>>>(d_ckeys_out, num_runs, unique_keys_out->d_valid_bits,
                                              d_any_null);

    uint32_t any_null = 0u;
    const int32_t flag_rc = CopyScalarToHostAndSync(stream, d_any_null, sc.h_meta(), any_null);
    if (flag_rc != TENZZA_PRIM_OK) return flag_rc;
    unique_keys_out->has_nulls =
        (unique_keys_out->d_valid_bits != nullptr && any_null != 0u) ? 1u : 0u;
    return TENZZA_PRIM_OK;
}

int32_t tenzza_prim_binary_search(const TenzzaColumnView *sorted_haystack,
                                  const TenzzaColumnView *needles, int32_t search_mode,
                                  uint32_t *d_out_positions, int32_t device_id) {
    using namespace tenzza::runtime::prim_adv;
    if (!IsFlat(sorted_haystack) || !IsFlat(needles) || device_id < 0) {
        return TENZZA_PRIM_ERR_INVALID_ARG;
    }
    if (!IsNumericDType(sorted_haystack->dtype)) return TENZZA_PRIM_ERR_UNSUPPORTED_DTYPE;
    if (needles->dtype != sorted_haystack->dtype) return TENZZA_PRIM_ERR_INVALID_ARG;
    if (search_mode != TENZZA_BSEARCH_LOWER_BOUND &&
        search_mode != TENZZA_BSEARCH_UPPER_BOUND &&
        search_mode != TENZZA_BSEARCH_BUCKETIZE_RIGHT) {
        return TENZZA_PRIM_ERR_INVALID_ARG;
    }
    if (sorted_haystack->row_count > kMaxU32) return TENZZA_PRIM_ERR_OVERFLOW;

    const uint64_t hay_n = sorted_haystack->row_count;
    const uint64_t needle_n = needles->row_count;
    if (needle_n == 0u) return TENZZA_PRIM_OK;
    if (!d_out_positions || !needles->d_data || (hay_n > 0u && !sorted_haystack->d_data)) {
        return TENZZA_PRIM_ERR_INVALID_ARG;
    }

    tenzza::runtime::DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST, 0u, device_id);
    if (!sc) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream, device_id)) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;

    if (hay_n == 0u) {
        TENZZA_TRY_HIP(hipMemsetAsync(d_out_positions, 0,
                                    static_cast<size_t>(needle_n) * sizeof(uint32_t), stream));
        return SyncAndCheck(stream);
    }

    const bool is_upper = (search_mode != TENZZA_BSEARCH_LOWER_BOUND);
    const uint32_t blocks = GridBlocks(needle_n);
    auto dispatch = [&](auto tag) {
        using T = decltype(tag);
        if (is_upper) {
            BinarySearchKernel<T, true><<<blocks, kBlockThreads, 0, stream>>>(
                static_cast<const T *>(sorted_haystack->d_data), hay_n,
                static_cast<const T *>(needles->d_data), needle_n, d_out_positions);
        } else {
            BinarySearchKernel<T, false><<<blocks, kBlockThreads, 0, stream>>>(
                static_cast<const T *>(sorted_haystack->d_data), hay_n,
                static_cast<const T *>(needles->d_data), needle_n, d_out_positions);
        }
    };
    switch (sorted_haystack->dtype) {
    case TENZZA_DTYPE_I32: dispatch(int32_t{}); break;
    case TENZZA_DTYPE_U32: dispatch(uint32_t{}); break;
    case TENZZA_DTYPE_I64: dispatch(int64_t{}); break;
    case TENZZA_DTYPE_U64: dispatch(uint64_t{}); break;
    case TENZZA_DTYPE_F32: dispatch(float{}); break;
    case TENZZA_DTYPE_F64: dispatch(double{}); break;
    default: return TENZZA_PRIM_ERR_UNSUPPORTED_DTYPE;
    }
    return SyncAndCheck(stream);
}

int32_t tenzza_prim_repeat_interleave(const TenzzaColumnView *src, const uint32_t *d_repeats,
                                      uint64_t total_out_rows, TenzzaColumnView *dst_out,
                                      int32_t device_id) {
    using namespace tenzza::runtime::prim_adv;
    if (!IsFlat(src) || !IsFlat(dst_out) || device_id < 0) return TENZZA_PRIM_ERR_INVALID_ARG;
    if (!IsFixedWidthDType(src->dtype)) return TENZZA_PRIM_ERR_UNSUPPORTED_DTYPE;
    if (dst_out->dtype != src->dtype) return TENZZA_PRIM_ERR_INVALID_ARG;
    if (total_out_rows == 0u) {
        dst_out->row_count = 0u;
        dst_out->has_nulls = 0u;
        return TENZZA_PRIM_OK;
    }
    if (src->row_count == 0u) return TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS;
    if (!src->d_data || !d_repeats || !dst_out->d_data) return TENZZA_PRIM_ERR_INVALID_ARG;

    const uint64_t src_n = src->row_count;
    size_t est_bytes = 0u;
    if (!AddAlignedRegion(est_bytes, src_n, sizeof(uint64_t) * 2u)) return TENZZA_PRIM_ERR_OVERFLOW;
    tenzza::runtime::DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(ChooseLane(est_bytes), 0u, device_id);
    if (!sc) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream, device_id)) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;

    size_t temp_bytes = 0u;
    TENZZA_TRY_HIP(tenzza::runtime::prim::InclusiveSum(nullptr, temp_bytes,
                                             static_cast<const uint64_t *>(nullptr),
                                             static_cast<uint64_t *>(nullptr),
                                             static_cast<size_t>(src_n), stream));
    const size_t temp_alloc = std::max<size_t>(temp_bytes, kMinScratchBytes);

    size_t total_need = 0u;
    if (!AddAlignedRegion(total_need, src_n, sizeof(uint64_t)) ||
        !AddAlignedRegion(total_need, src_n, sizeof(uint64_t)) ||
        !AddAlignedRegion(total_need, 1u, sizeof(uint32_t)) ||
        !AddAlignedRegion(total_need, temp_alloc, 1u)) {
        return TENZZA_PRIM_ERR_OVERFLOW;
    }
    if (!sc.Ensure(total_need, 64u, device_id)) return TENZZA_PRIM_ERR_DEVICE_ALLOC;

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    auto *d_rep64 = ba.Alloc<uint64_t>(static_cast<size_t>(src_n));
    auto *d_prefix = ba.Alloc<uint64_t>(static_cast<size_t>(src_n));
    auto *d_any_null = ba.Alloc<uint32_t>(1u);
    void *d_temp = ba.AllocRaw(temp_alloc);
    if (!d_rep64 || !d_prefix || !d_any_null || !d_temp) return TENZZA_PRIM_ERR_DEVICE_ALLOC;

    WidenU32ToU64Kernel<<<GridBlocks(src_n), kBlockThreads, 0, stream>>>(d_repeats, src_n, d_rep64);
    size_t exec_temp = temp_alloc;
    TENZZA_TRY_HIP(tenzza::runtime::prim::InclusiveSum(d_temp, exec_temp, d_rep64, d_prefix,
                                             static_cast<size_t>(src_n), stream));

    uint64_t total_sum = 0u;
    const int32_t sum_rc =
        CopyScalarToHostAndSync(stream, d_prefix + (src_n - 1u), sc.h_meta(), total_sum);
    if (sum_rc != TENZZA_PRIM_OK) return sum_rc;
    if (total_sum < total_out_rows) return TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS;

    const size_t width = tenzza::runtime::table::DTypeByteWidth(static_cast<TenzzaDType>(src->dtype));
    const int32_t drc = DispatchByByteWidth(width, [&](auto tag) {
        using ElemT = decltype(tag);
        RepeatInterleaveDataKernel<ElemT><<<GridBlocks(total_out_rows), kBlockThreads, 0, stream>>>(
            static_cast<const ElemT *>(src->d_data), d_prefix, src_n, total_out_rows,
            static_cast<ElemT *>(dst_out->d_data));
    });
    if (drc != TENZZA_PRIM_OK) return drc;

    return FinalizeOptionalValid(
        sc, src->d_valid_bits != nullptr, dst_out, total_out_rows, d_any_null,
        [&](uint64_t words, uint32_t *flag, hipStream_t s) {
            RepeatInterleaveValidKernel<<<GridBlocks(words), kBlockThreads, 0, s>>>(
                src->d_valid_bits, d_prefix, src_n, total_out_rows, dst_out->d_valid_bits, flag);
        });
}

int32_t tenzza_prim_reduce_by_key(const TenzzaColumnView *sorted_keys,
                                  const TenzzaColumnView *values, int32_t agg_kind,
                                  TenzzaColumnView *unique_keys_out,
                                  TenzzaColumnView *agg_values_out, uint64_t *h_num_groups_out,
                                  int32_t device_id) {
    using namespace tenzza::runtime::prim_adv;
    if (!IsFlat(sorted_keys) || !IsFlat(unique_keys_out) || !IsFlat(agg_values_out) ||
        !h_num_groups_out || device_id < 0) {
        return TENZZA_PRIM_ERR_INVALID_ARG;
    }
    if (!IsNumericDType(sorted_keys->dtype)) return TENZZA_PRIM_ERR_UNSUPPORTED_DTYPE;
    if (unique_keys_out->dtype != sorted_keys->dtype) return TENZZA_PRIM_ERR_INVALID_ARG;
    if (agg_kind < TENZZA_PRIM_AGG_COUNT || agg_kind > TENZZA_PRIM_AGG_SUM_I128) {
        return TENZZA_PRIM_ERR_INVALID_ARG;
    }
    if (agg_kind != TENZZA_PRIM_AGG_COUNT) {
        if (!IsFlat(values) || values->row_count != sorted_keys->row_count) {
            return TENZZA_PRIM_ERR_INVALID_ARG;
        }
    } else if (values != nullptr &&
               (!IsFlat(values) || values->row_count != sorted_keys->row_count)) {
        return TENZZA_PRIM_ERR_INVALID_ARG;
    }

    const int32_t out_dtype = agg_values_out->dtype;
    if (agg_kind == TENZZA_PRIM_AGG_COUNT) {
        if (out_dtype != TENZZA_DTYPE_I64 && out_dtype != TENZZA_DTYPE_U64 &&
            out_dtype != TENZZA_DTYPE_I32 && out_dtype != TENZZA_DTYPE_U32) {
            return TENZZA_PRIM_ERR_UNSUPPORTED_DTYPE;
        }
    } else if (agg_kind == TENZZA_PRIM_AGG_SUM) {
        if (!IsNumericDType(values->dtype)) return TENZZA_PRIM_ERR_UNSUPPORTED_DTYPE;
        const bool in_float = (values->dtype == TENZZA_DTYPE_F32 || values->dtype == TENZZA_DTYPE_F64);
        const bool out_float = (out_dtype == TENZZA_DTYPE_F32 || out_dtype == TENZZA_DTYPE_F64);
        const bool out_int = (out_dtype == TENZZA_DTYPE_I64 || out_dtype == TENZZA_DTYPE_U64 ||
                              out_dtype == TENZZA_DTYPE_I32 || out_dtype == TENZZA_DTYPE_U32);
        if ((!out_float && !out_int) || (in_float && !out_float)) {
            return TENZZA_PRIM_ERR_UNSUPPORTED_DTYPE;
        }
    } else if (agg_kind == TENZZA_PRIM_AGG_SUM_I128) {
        const int32_t vt = values->dtype;
        if ((vt != TENZZA_DTYPE_I32 && vt != TENZZA_DTYPE_U32 && vt != TENZZA_DTYPE_I64 &&
             vt != TENZZA_DTYPE_U64 && vt != TENZZA_DTYPE_I128) ||
            out_dtype != TENZZA_DTYPE_I128) {
            return TENZZA_PRIM_ERR_UNSUPPORTED_DTYPE;
        }
    } else {
        if (!IsNumericDType(values->dtype)) return TENZZA_PRIM_ERR_UNSUPPORTED_DTYPE;
        if (out_dtype != values->dtype) return TENZZA_PRIM_ERR_INVALID_ARG;
    }

    const uint64_t n = sorted_keys->row_count;
    if (n == 0u) {
        *h_num_groups_out = 0u;
        unique_keys_out->row_count = 0u;
        unique_keys_out->has_nulls = 0u;
        agg_values_out->row_count = 0u;
        agg_values_out->has_nulls = 0u;
        return TENZZA_PRIM_OK;
    }
    if (!sorted_keys->d_data || !unique_keys_out->d_data || !agg_values_out->d_data ||
        (agg_kind != TENZZA_PRIM_AGG_COUNT && !values->d_data)) {
        return TENZZA_PRIM_ERR_INVALID_ARG;
    }

    if (agg_kind == TENZZA_PRIM_AGG_COUNT) {
        const uint64_t *val_valid = values ? values->d_valid_bits : nullptr;
        return RunReduceByKeyWithState<uint64_t>(
            sorted_keys, unique_keys_out, agg_values_out, h_num_groups_out, device_id, PlusU64Op{},
            [&](uint64_t *d_in, hipStream_t s) {
                PrepCountValsKernel<<<GridBlocks(n), kBlockThreads, 0, s>>>(val_valid, n, d_in);
            },
            [&](const uint64_t *d_out, uint64_t g, hipStream_t s) {
                UnpackCountValsKernel<<<GridBlocks(g), kBlockThreads, 0, s>>>(
                    d_out, g, out_dtype, agg_values_out->d_data);
            });
    }

    if (agg_kind == TENZZA_PRIM_AGG_SUM) {
        if (out_dtype == TENZZA_DTYPE_F64 || out_dtype == TENZZA_DTYPE_F32) {
            return RunReduceByKeyWithState<ValidAggState<double>>(
                sorted_keys, unique_keys_out, agg_values_out, h_num_groups_out, device_id,
                ValidReduceOp<double, PlusF64Op>{PlusF64Op{}},
                [&](ValidAggState<double> *d_in, hipStream_t s) {
                    PrepFloatSumValsKernel<<<GridBlocks(n), kBlockThreads, 0, s>>>(
                        values->d_data, values->d_valid_bits, values->dtype, n, d_in);
                },
                [&](const ValidAggState<double> *d_out, uint64_t g, hipStream_t s) {
                    UnpackFloatSumValsKernel<<<GridBlocks(g), kBlockThreads, 0, s>>>(
                        d_out, g, out_dtype, agg_values_out->d_data);
                });
        }
        return RunReduceByKeyWithState<ValidAggState<uint64_t>>(
            sorted_keys, unique_keys_out, agg_values_out, h_num_groups_out, device_id,
            ValidReduceOp<uint64_t, PlusU64Op>{PlusU64Op{}},
            [&](ValidAggState<uint64_t> *d_in, hipStream_t s) {
                PrepIntSumValsKernel<<<GridBlocks(n), kBlockThreads, 0, s>>>(
                    values->d_data, values->d_valid_bits, values->dtype, n, d_in);
            },
            [&](const ValidAggState<uint64_t> *d_out, uint64_t g, hipStream_t s) {
                UnpackIntSumValsKernel<<<GridBlocks(g), kBlockThreads, 0, s>>>(
                    d_out, g, out_dtype, agg_values_out->d_data);
            });
    }

    if (agg_kind == TENZZA_PRIM_AGG_SUM_I128) {
        return RunReduceByKeyWithState<ValidAggState<TenzzaI128>>(
            sorted_keys, unique_keys_out, agg_values_out, h_num_groups_out, device_id,
            ValidReduceOp<TenzzaI128, PlusI128Op>{PlusI128Op{}},
            [&](ValidAggState<TenzzaI128> *d_in, hipStream_t s) {
                PrepI128SumValsKernel<<<GridBlocks(n), kBlockThreads, 0, s>>>(
                    values->d_data, values->d_valid_bits, values->dtype, n, d_in);
            },
            [&](const ValidAggState<TenzzaI128> *d_out, uint64_t g, hipStream_t s) {
                UnpackI128SumValsKernel<<<GridBlocks(g), kBlockThreads, 0, s>>>(
                    d_out, g, static_cast<TenzzaI128 *>(agg_values_out->d_data));
            });
    }

    auto prep_mm = [&](ValidAggState<uint64_t> *d_in, hipStream_t s) {
        PrepMinMaxValsKernel<<<GridBlocks(n), kBlockThreads, 0, s>>>(
            values->d_data, values->d_valid_bits, values->dtype, n, d_in);
    };
    auto unpack_mm = [&](const ValidAggState<uint64_t> *d_out, uint64_t g, hipStream_t s) {
        UnpackMinMaxValsKernel<<<GridBlocks(g), kBlockThreads, 0, s>>>(
            d_out, g, out_dtype, agg_values_out->d_data);
    };
    if (agg_kind == TENZZA_PRIM_AGG_MIN) {
        return RunReduceByKeyWithState<ValidAggState<uint64_t>>(
            sorted_keys, unique_keys_out, agg_values_out, h_num_groups_out, device_id,
            ValidReduceOp<uint64_t, MinU64Op>{MinU64Op{}}, prep_mm, unpack_mm);
    }
    return RunReduceByKeyWithState<ValidAggState<uint64_t>>(
        sorted_keys, unique_keys_out, agg_values_out, h_num_groups_out, device_id,
        ValidReduceOp<uint64_t, MaxU64Op>{MaxU64Op{}}, prep_mm, unpack_mm);
}

int32_t tenzza_prim_histogram_scatter(const uint32_t *d_bins,
                                      const TenzzaColumnView *weights_or_null, uint64_t row_count,
                                      uint32_t num_bins, TenzzaColumnView *bins_out,
                                      int32_t device_id) {
    using namespace tenzza::runtime::prim_adv;
    if (!IsFlat(bins_out) || device_id < 0) return TENZZA_PRIM_ERR_INVALID_ARG;

    const int32_t out_dtype = bins_out->dtype;
    if (weights_or_null == nullptr) {
        if (out_dtype != TENZZA_DTYPE_U64 && out_dtype != TENZZA_DTYPE_U32 &&
            out_dtype != TENZZA_DTYPE_I64 && out_dtype != TENZZA_DTYPE_I32) {
            return TENZZA_PRIM_ERR_UNSUPPORTED_DTYPE;
        }
    } else {
        if (!IsFlat(weights_or_null) || weights_or_null->row_count != row_count) {
            return TENZZA_PRIM_ERR_INVALID_ARG;
        }
        const int32_t wt = weights_or_null->dtype;
        const bool ok =
            (out_dtype == TENZZA_DTYPE_I64 && (wt == TENZZA_DTYPE_I64 || wt == TENZZA_DTYPE_I32)) ||
            (out_dtype == TENZZA_DTYPE_U64 && (wt == TENZZA_DTYPE_U64 || wt == TENZZA_DTYPE_U32)) ||
            (out_dtype == TENZZA_DTYPE_F64 && (wt == TENZZA_DTYPE_F64 || wt == TENZZA_DTYPE_F32)) ||
            (out_dtype == TENZZA_DTYPE_I32 && wt == TENZZA_DTYPE_I32) ||
            (out_dtype == TENZZA_DTYPE_U32 && wt == TENZZA_DTYPE_U32) ||
            (out_dtype == TENZZA_DTYPE_F32 && wt == TENZZA_DTYPE_F32);
        if (!ok) return TENZZA_PRIM_ERR_UNSUPPORTED_DTYPE;
    }

    if (num_bins == 0u) {
        bins_out->row_count = 0u;
        bins_out->has_nulls = 0u;
        return TENZZA_PRIM_OK;
    }
    if (!bins_out->d_data ||
        (row_count > 0u && (!d_bins || (weights_or_null && !weights_or_null->d_data)))) {
        return TENZZA_PRIM_ERR_INVALID_ARG;
    }

    tenzza::runtime::DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST, 0u, device_id);
    if (!sc) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream, device_id)) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;

    const size_t elem_bytes = tenzza::runtime::table::DTypeByteWidth(static_cast<TenzzaDType>(out_dtype));
    TENZZA_TRY_HIP(
        hipMemsetAsync(bins_out->d_data, 0, static_cast<size_t>(num_bins) * elem_bytes, stream));

    if (row_count > 0u) {
        const uint32_t blocks = GridBlocks(row_count);
        if (weights_or_null == nullptr) {
            const bool use_shared = (num_bins <= kSharedHistMaxBins && row_count <= kMaxU32);
            auto launch_bc = [&](auto tag) {
                using OutT = decltype(tag);
                if (use_shared) {
                    BincountSharedKernel<OutT><<<blocks, kBlockThreads, 0, stream>>>(
                        d_bins, row_count, num_bins, static_cast<OutT *>(bins_out->d_data));
                } else {
                    BincountDirectKernel<OutT><<<blocks, kBlockThreads, 0, stream>>>(
                        d_bins, row_count, num_bins, static_cast<OutT *>(bins_out->d_data));
                }
            };
            switch (out_dtype) {
            case TENZZA_DTYPE_U64: launch_bc(uint64_t{}); break;
            case TENZZA_DTYPE_U32: launch_bc(uint32_t{}); break;
            case TENZZA_DTYPE_I64: launch_bc(int64_t{}); break;
            case TENZZA_DTYPE_I32: launch_bc(int32_t{}); break;
            default: return TENZZA_PRIM_ERR_UNSUPPORTED_DTYPE;
            }
        } else {
            const uint64_t *w_valid = weights_or_null->d_valid_bits;
            auto launch_sa = [&](auto in_tag, auto out_tag) {
                using InT = decltype(in_tag);
                using OutT = decltype(out_tag);
                ScatterAddKernel<InT, OutT><<<blocks, kBlockThreads, 0, stream>>>(
                    d_bins, static_cast<const InT *>(weights_or_null->d_data), w_valid, row_count,
                    num_bins, static_cast<OutT *>(bins_out->d_data));
            };
            const int32_t wt = weights_or_null->dtype;
            if (out_dtype == TENZZA_DTYPE_I64 && wt == TENZZA_DTYPE_I64) launch_sa(int64_t{}, int64_t{});
            else if (out_dtype == TENZZA_DTYPE_I64 && wt == TENZZA_DTYPE_I32) launch_sa(int32_t{}, int64_t{});
            else if (out_dtype == TENZZA_DTYPE_U64 && wt == TENZZA_DTYPE_U64) launch_sa(uint64_t{}, uint64_t{});
            else if (out_dtype == TENZZA_DTYPE_U64 && wt == TENZZA_DTYPE_U32) launch_sa(uint32_t{}, uint64_t{});
            else if (out_dtype == TENZZA_DTYPE_F64 && wt == TENZZA_DTYPE_F64) launch_sa(double{}, double{});
            else if (out_dtype == TENZZA_DTYPE_F64 && wt == TENZZA_DTYPE_F32) launch_sa(float{}, double{});
            else if (out_dtype == TENZZA_DTYPE_I32 && wt == TENZZA_DTYPE_I32) launch_sa(int32_t{}, int32_t{});
            else if (out_dtype == TENZZA_DTYPE_U32 && wt == TENZZA_DTYPE_U32) launch_sa(uint32_t{}, uint32_t{});
            else if (out_dtype == TENZZA_DTYPE_F32 && wt == TENZZA_DTYPE_F32) launch_sa(float{}, float{});
            else return TENZZA_PRIM_ERR_UNSUPPORTED_DTYPE;
        }
    }

    if (bins_out->d_valid_bits != nullptr) {
        FillAllValidBitmaskKernel<<<GridBlocks(NumBitmaskWords(num_bins)), kBlockThreads, 0,
                                    stream>>>(bins_out->d_valid_bits, num_bins);
    }
    const int32_t rc = SyncAndCheck(stream);
    if (rc != TENZZA_PRIM_OK) return rc;
    bins_out->row_count = num_bins;
    bins_out->has_nulls = 0u;
    return TENZZA_PRIM_OK;
}

int32_t tenzza_prim_elementwise_where(int32_t op_kind, const uint8_t *d_cond_or_null,
                                      const TenzzaColumnView *lhs_or_null,
                                      const TenzzaColumnView *rhs_or_null, int64_t scalar_a,
                                      int64_t scalar_b, TenzzaColumnView *dst_out,
                                      int32_t device_id) {
    using namespace tenzza::runtime::prim_adv;
    if (!IsFlat(dst_out) || device_id < 0) return TENZZA_PRIM_ERR_INVALID_ARG;

    if (op_kind == tenzza::common::partition_mask::kPackEqualU8) {
        if (d_cond_or_null || rhs_or_null || scalar_b ||
            !tenzza::common::partition_mask::Valid(lhs_or_null, scalar_a, dst_out))
            return TENZZA_PRIM_ERR_INVALID_ARG;
        tenzza::runtime::DefaultStreamFence fence;
        auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(
            tenzza::runtime::arena_pool::ExecLane::FAST, 0u, device_id);
        if (!sc) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
        const auto stream = sc.stream();
        if (!fence.Wait(stream, device_id)) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
        tenzza::runtime::StreamSyncGuard guard;
        guard.Arm(stream, device_id, true);
        TENZZA_TRY_HIP(hipMemsetAsync(dst_out->d_data, 0, sizeof(uint64_t), stream));
        const uint32_t n = static_cast<uint32_t>(lhs_or_null->row_count);
        if (n) {
            PackEqualU8Kernel<<<GridBlocks((n + 7u) / 8u), kBlockThreads, 0, stream>>>(
                static_cast<const uint8_t *>(lhs_or_null->d_data), lhs_or_null->d_valid_bits,
                n, static_cast<uint8_t>(scalar_a), static_cast<uint64_t *>(dst_out->d_data));
        }
        const int32_t rc = SyncAndCheck(stream);
        if (rc == TENZZA_PRIM_OK) {
            guard.Disarm();
            dst_out->has_nulls = 0u;
        }
        return rc;
    }

    if (op_kind == TENZZA_EW_WHERE) {
        if (!IsFlat(lhs_or_null) || !IsFlat(rhs_or_null)) return TENZZA_PRIM_ERR_INVALID_ARG;
        if (!IsFixedWidthDType(lhs_or_null->dtype)) return TENZZA_PRIM_ERR_UNSUPPORTED_DTYPE;
        if (rhs_or_null->dtype != lhs_or_null->dtype || dst_out->dtype != lhs_or_null->dtype ||
            lhs_or_null->row_count != rhs_or_null->row_count) return TENZZA_PRIM_ERR_INVALID_ARG;
        const uint64_t n = lhs_or_null->row_count;
        if (n == 0u) { dst_out->row_count = 0u; dst_out->has_nulls = 0u; return TENZZA_PRIM_OK; }
        if (!d_cond_or_null || !lhs_or_null->d_data || !rhs_or_null->d_data || !dst_out->d_data)
            return TENZZA_PRIM_ERR_INVALID_ARG;
        tenzza::runtime::DefaultStreamFence fence;
        auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST, 0u, device_id);
        if (!sc || !sc.Ensure(kMinScratchBytes, 64u, device_id)) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
        hipStream_t stream = sc.stream();
        if (!fence.Wait(stream, device_id)) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
        const size_t elem_w = tenzza::runtime::table::DTypeByteWidth(static_cast<TenzzaDType>(dst_out->dtype));
        int32_t drc = TENZZA_PRIM_OK;
        if (elem_w == 1u && n >= 64u &&
            ((reinterpret_cast<uintptr_t>(d_cond_or_null) |
              reinterpret_cast<uintptr_t>(lhs_or_null->d_data) |
              reinterpret_cast<uintptr_t>(rhs_or_null->d_data) |
              reinterpret_cast<uintptr_t>(dst_out->d_data)) & 15u) == 0u) {
            WhereDataU8VecKernel<<<GridBlocks((n + 15ULL) >> 4u), kBlockThreads, 0, stream>>>(
                d_cond_or_null, static_cast<const uint8_t *>(lhs_or_null->d_data),
                static_cast<const uint8_t *>(rhs_or_null->d_data), n,
                static_cast<uint8_t *>(dst_out->d_data));
        } else {
            drc = DispatchByByteWidth(elem_w, [&](auto tag) {
                using ElemT = decltype(tag);
                WhereDataKernel<ElemT><<<GridBlocks(n), kBlockThreads, 0, stream>>>(
                    d_cond_or_null, static_cast<const ElemT *>(lhs_or_null->d_data),
                    static_cast<const ElemT *>(rhs_or_null->d_data), n,
                    static_cast<ElemT *>(dst_out->d_data));
            });
        }
        if (drc != TENZZA_PRIM_OK) return drc;
        const bool where_has_valid =
            (lhs_or_null->has_nulls != 0u && lhs_or_null->d_valid_bits != nullptr) ||
            (rhs_or_null->has_nulls != 0u && rhs_or_null->d_valid_bits != nullptr);
        return FinalizeOptionalValid(
            sc, where_has_valid, dst_out, n,
            reinterpret_cast<uint32_t *>(sc.d_base()),
            [&](uint64_t words, uint32_t *flag, hipStream_t s) {
                WhereValidKernel<<<GridBlocks(words), kBlockThreads, 0, s>>>(
                    d_cond_or_null, lhs_or_null->d_valid_bits, rhs_or_null->d_valid_bits, n,
                    dst_out->d_valid_bits, flag);
            });
    }

    if (op_kind == TENZZA_EW_ARANGE) {
        const int32_t dt = dst_out->dtype;
        if (dt != TENZZA_DTYPE_I32 && dt != TENZZA_DTYPE_U32 && dt != TENZZA_DTYPE_I64 && dt != TENZZA_DTYPE_U64)
            return TENZZA_PRIM_ERR_UNSUPPORTED_DTYPE;
        const uint64_t n = dst_out->row_count;
        if (n == 0u) { dst_out->has_nulls = 0u; return TENZZA_PRIM_OK; }
        if (!dst_out->d_data) return TENZZA_PRIM_ERR_INVALID_ARG;
        tenzza::runtime::DefaultStreamFence fence;
        auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST, 0u, device_id);
        if (!sc) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
        hipStream_t stream = sc.stream();
        if (!fence.Wait(stream, device_id)) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
        const uint64_t s0 = static_cast<uint64_t>(scalar_a), st = static_cast<uint64_t>(scalar_b);
        const uint32_t blocks = GridBlocks(n);
        if (dt == TENZZA_DTYPE_I32)
            ArangeKernel<int32_t><<<blocks, kBlockThreads, 0, stream>>>(s0, st, n, static_cast<int32_t *>(dst_out->d_data));
        else if (dt == TENZZA_DTYPE_U32)
            ArangeKernel<uint32_t><<<blocks, kBlockThreads, 0, stream>>>(s0, st, n, static_cast<uint32_t *>(dst_out->d_data));
        else if (dt == TENZZA_DTYPE_I64)
            ArangeKernel<int64_t><<<blocks, kBlockThreads, 0, stream>>>(s0, st, n, static_cast<int64_t *>(dst_out->d_data));
        else
            ArangeKernel<uint64_t><<<blocks, kBlockThreads, 0, stream>>>(s0, st, n, static_cast<uint64_t *>(dst_out->d_data));
        return FinalizeOptionalValid(sc, false, dst_out, n, nullptr, [](uint64_t, uint32_t *, hipStream_t) {});
    }

    if (op_kind == TENZZA_EW_CAT) {
        if (!IsFlat(lhs_or_null) || !IsFlat(rhs_or_null)) return TENZZA_PRIM_ERR_INVALID_ARG;
        if (!IsFixedWidthDType(lhs_or_null->dtype)) return TENZZA_PRIM_ERR_UNSUPPORTED_DTYPE;
        if (rhs_or_null->dtype != lhs_or_null->dtype || dst_out->dtype != lhs_or_null->dtype)
            return TENZZA_PRIM_ERR_INVALID_ARG;
        const uint64_t n1 = lhs_or_null->row_count, n2 = rhs_or_null->row_count;
        if (n2 > std::numeric_limits<uint64_t>::max() - n1) return TENZZA_PRIM_ERR_OVERFLOW;
        const uint64_t total = n1 + n2;
        if (total == 0u) { dst_out->row_count = 0u; dst_out->has_nulls = 0u; return TENZZA_PRIM_OK; }
        if (!dst_out->d_data || (n1 > 0u && !lhs_or_null->d_data) || (n2 > 0u && !rhs_or_null->d_data))
            return TENZZA_PRIM_ERR_INVALID_ARG;
        tenzza::runtime::DefaultStreamFence fence;
        auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST, 0u, device_id);
        if (!sc || !sc.Ensure(kMinScratchBytes, 64u, device_id)) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
        hipStream_t stream = sc.stream();
        if (!fence.Wait(stream, device_id)) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
        const size_t eb = tenzza::runtime::table::DTypeByteWidth(static_cast<TenzzaDType>(dst_out->dtype));
        if (n1 > 0u)
            TENZZA_TRY_HIP(hipMemcpyAsync(dst_out->d_data, lhs_or_null->d_data, static_cast<size_t>(n1) * eb,
                                        hipMemcpyDeviceToDevice, stream));
        if (n2 > 0u)
            TENZZA_TRY_HIP(hipMemcpyAsync(static_cast<uint8_t *>(dst_out->d_data) + static_cast<size_t>(n1) * eb,
                                        rhs_or_null->d_data, static_cast<size_t>(n2) * eb,
                                        hipMemcpyDeviceToDevice, stream));
        return FinalizeOptionalValid(
            sc, lhs_or_null->d_valid_bits || rhs_or_null->d_valid_bits, dst_out, total,
            reinterpret_cast<uint32_t *>(sc.d_base()),
            [&](uint64_t words, uint32_t *flag, hipStream_t s) {
                CatValidKernel<<<GridBlocks(words), kBlockThreads, 0, s>>>(
                    lhs_or_null->d_valid_bits, n1, rhs_or_null->d_valid_bits, total,
                    dst_out->d_valid_bits, flag);
            });
    }

    if (op_kind == TENZZA_EW_FILL) {
        if (!IsFixedWidthDType(dst_out->dtype)) return TENZZA_PRIM_ERR_UNSUPPORTED_DTYPE;
        const uint64_t n = dst_out->row_count;
        if (n == 0u) { dst_out->has_nulls = 0u; return TENZZA_PRIM_OK; }
        if (!dst_out->d_data) return TENZZA_PRIM_ERR_INVALID_ARG;
        tenzza::runtime::DefaultStreamFence fence;
        auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST, 0u, device_id);
        if (!sc) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
        hipStream_t stream = sc.stream();
        if (!fence.Wait(stream, device_id)) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
        const uint64_t raw64 =
            (dst_out->dtype == TENZZA_DTYPE_BOOL) ? (scalar_a != 0 ? 1ULL : 0ULL) : static_cast<uint64_t>(scalar_a);
        const int32_t drc = DispatchByByteWidth(
            tenzza::runtime::table::DTypeByteWidth(static_cast<TenzzaDType>(dst_out->dtype)), [&](auto tag) {
                using ElemT = decltype(tag);
                if constexpr (std::is_same_v<ElemT, TenzzaI128>) {
                    FillKernel<TenzzaI128><<<GridBlocks(n), kBlockThreads, 0, stream>>>(
                        TenzzaI128{raw64, scalar_b}, n, static_cast<TenzzaI128 *>(dst_out->d_data));
                } else {
                    FillKernel<ElemT><<<GridBlocks(n), kBlockThreads, 0, stream>>>(
                        static_cast<ElemT>(raw64), n, static_cast<ElemT *>(dst_out->d_data));
                }
            });
        if (drc != TENZZA_PRIM_OK) return drc;
        return FinalizeOptionalValid(sc, false, dst_out, n, nullptr, [](uint64_t, uint32_t *, hipStream_t) {});
    }

    if (op_kind == TENZZA_EW_VALIDITY_AND || op_kind == TENZZA_EW_VALIDITY_OR ||
        op_kind == TENZZA_EW_VALIDITY_NOT) {
        if (!IsFlat(lhs_or_null)) return TENZZA_PRIM_ERR_INVALID_ARG;
        if (op_kind != TENZZA_EW_VALIDITY_NOT &&
            (!IsFlat(rhs_or_null) || rhs_or_null->row_count != lhs_or_null->row_count))
            return TENZZA_PRIM_ERR_INVALID_ARG;
        const uint64_t n = lhs_or_null->row_count;
        if (n == 0u) { dst_out->row_count = 0u; dst_out->has_nulls = 0u; return TENZZA_PRIM_OK; }
        if (!dst_out->d_valid_bits) return TENZZA_PRIM_ERR_INVALID_ARG;
        tenzza::runtime::DefaultStreamFence fence;
        auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST, 0u, device_id);
        if (!sc || !sc.Ensure(kMinScratchBytes, 64u, device_id)) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
        if (!fence.Wait(sc.stream(), device_id)) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
        const uint64_t *rhs_bits =
            (op_kind == TENZZA_EW_VALIDITY_NOT || !rhs_or_null) ? nullptr : rhs_or_null->d_valid_bits;
        return FinalizeOptionalValid(
            sc, true, dst_out, n, reinterpret_cast<uint32_t *>(sc.d_base()),
            [&](uint64_t words, uint32_t *flag, hipStream_t s) {
                ValidityBitwiseKernel<<<GridBlocks(words), kBlockThreads, 0, s>>>(
                    op_kind, lhs_or_null->d_valid_bits, rhs_bits, n, dst_out->d_valid_bits, flag);
            });
    }

    return TENZZA_PRIM_ERR_INVALID_ARG;
}

int32_t tenzza_prim_compress_string(const TenzzaColumnView *src,
                                    TenzzaColumnView *dst_out,
                                    int32_t device_id) {
    using namespace tenzza::runtime::prim_adv;
    if (!src || !IsFlat(dst_out)) return TENZZA_PRIM_ERR_INVALID_ARG;
    if (src->dtype != TENZZA_DTYPE_VARCHAR) return TENZZA_PRIM_ERR_UNSUPPORTED_DTYPE;
    const int32_t out_dt = dst_out->dtype;
    if (out_dt != TENZZA_DTYPE_U8 && out_dt != TENZZA_DTYPE_U16 &&
        out_dt != TENZZA_DTYPE_U32 && out_dt != TENZZA_DTYPE_U64) {
        return TENZZA_PRIM_ERR_UNSUPPORTED_DTYPE;
    }
    const int32_t dev_rc = ValidateDeviceAdv(device_id);
    if (dev_rc != TENZZA_PRIM_OK) return dev_rc;

    const uint64_t n = src->row_count;
    if (n == 0u) {
        dst_out->row_count = 0u;
        dst_out->has_nulls = 0u;
        return TENZZA_PRIM_OK;
    }
    if (!dst_out->d_data) return TENZZA_PRIM_ERR_INVALID_ARG;

    if (src->storage_kind == TENZZA_STORAGE_FLAT) {
        if (!src->d_offs || (src->byte_count > 0u && !src->d_data)) {
            return TENZZA_PRIM_ERR_INVALID_ARG;
        }
        tenzza::runtime::DefaultStreamFence fence;
        auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(
            tenzza::runtime::arena_pool::ExecLane::FAST, kMinScratchBytes, device_id);
        if (!sc || !sc.Ensure(kMinScratchBytes, 64u, device_id)) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
        hipStream_t stream = sc.stream();
        if (!fence.Wait(stream, device_id)) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;

        auto *d_flags = reinterpret_cast<uint32_t *>(sc.d_base());
        TENZZA_TRY_HIP(hipMemsetAsync(d_flags, 0, sizeof(uint32_t) * 3u, stream));

        const uint32_t grid = GridBlocks(n);
        auto launch_flat = [&](auto tag) {
            using OutT = decltype(tag);
            CompressStringFlatKernel<OutT><<<grid, kBlockThreads, 0, stream>>>(
                static_cast<const uint8_t *>(src->d_data), src->d_offs, src->d_lens,
                src->d_valid_bits, src->byte_count, n, static_cast<OutT *>(dst_out->d_data),
                dst_out->d_valid_bits, d_flags);
        };
        switch (out_dt) {
        case TENZZA_DTYPE_U8: launch_flat(uint8_t{}); break;
        case TENZZA_DTYPE_U16: launch_flat(uint16_t{}); break;
        case TENZZA_DTYPE_U32: launch_flat(uint32_t{}); break;
        case TENZZA_DTYPE_U64: launch_flat(uint64_t{}); break;
        default: return TENZZA_PRIM_ERR_UNSUPPORTED_DTYPE;
        }

        auto *h_flags = reinterpret_cast<uint32_t *>(sc.h_meta());
        TENZZA_TRY_HIP(hipMemcpyAsync(h_flags, d_flags, sizeof(uint32_t) * 3u,
                                    hipMemcpyDeviceToHost, stream));
        const int32_t rc = SyncAndCheck(stream);
        if (rc != TENZZA_PRIM_OK) return rc;
        if (h_flags[2] != 0u) return TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS;
        if (h_flags[0] != 0u) return TENZZA_PRIM_ERR_OVERFLOW;
        dst_out->row_count = n;
        dst_out->has_nulls = (h_flags[1] != 0u) ? 1u : 0u;
        return TENZZA_PRIM_OK;
    }

    if (src->storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF ||
        src->storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF) {
        if (device_id != 0) return TENZZA_PRIM_ERR_INVALID_ARG;
        const uint64_t ref_rows = (src->store_table_rows != 0u) ? src->store_table_rows : n;
        if (n > ref_rows) return TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS;

        // Resolve resident store entry BEFORE acquiring ArenaPool slot (strict lock order).
        TenzzaColKey ck{src->store_table_hash, ref_rows, src->store_col_idx, 0u};
        auto entry = tenzza::storage::internal::Store().Find(ck);
        if (!entry) return TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS;
        const auto scol = tenzza::storage::internal::MakeFlexStrColDev(entry.get());
        if (scol.kind == 0) return TENZZA_PRIM_ERR_INVALID_ARG;

        tenzza::runtime::DefaultStreamFence fence;
        auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(
            tenzza::runtime::arena_pool::ExecLane::FAST, kMinScratchBytes, device_id);
        if (!sc || !sc.Ensure(kMinScratchBytes, 64u, device_id)) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
        hipStream_t stream = sc.stream();
        if (!fence.Wait(stream, device_id)) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;

        auto *d_flags = reinterpret_cast<uint32_t *>(sc.d_base());
        TENZZA_TRY_HIP(hipMemsetAsync(d_flags, 0, sizeof(uint32_t) * 2u, stream));

        const uint32_t grid = GridBlocks(n);
        auto launch_flex = [&](auto tag) {
            using OutT = decltype(tag);
            CompressStringFlexKernel<OutT><<<grid, kBlockThreads, 0, stream>>>(
                scol, n, static_cast<OutT *>(dst_out->d_data), dst_out->d_valid_bits, d_flags);
        };
        switch (out_dt) {
        case TENZZA_DTYPE_U8: launch_flex(uint8_t{}); break;
        case TENZZA_DTYPE_U16: launch_flex(uint16_t{}); break;
        case TENZZA_DTYPE_U32: launch_flex(uint32_t{}); break;
        case TENZZA_DTYPE_U64: launch_flex(uint64_t{}); break;
        default: return TENZZA_PRIM_ERR_UNSUPPORTED_DTYPE;
        }

        auto *h_flags = reinterpret_cast<uint32_t *>(sc.h_meta());
        TENZZA_TRY_HIP(hipMemcpyAsync(h_flags, d_flags, sizeof(uint32_t) * 2u,
                                    hipMemcpyDeviceToHost, stream));
        const int32_t rc = SyncAndCheck(stream);
        if (rc != TENZZA_PRIM_OK) return rc;
        if (h_flags[0] != 0u) return TENZZA_PRIM_ERR_OVERFLOW;
        dst_out->row_count = n;
        dst_out->has_nulls = (h_flags[1] != 0u) ? 1u : 0u;
        return TENZZA_PRIM_OK;
    }

    return TENZZA_PRIM_ERR_INVALID_ARG;
}

int32_t tenzza_prim_scatter_bool(const TenzzaColumnView *src_bool,
                                 const uint32_t *d_row_ids,
                                 uint64_t src_count,
                                 uint64_t dst_rows,
                                 TenzzaColumnView *dst_out,
                                 int32_t device_id) {
    using namespace tenzza::runtime::prim_adv;
    if (!IsFlat(src_bool) || !IsFlat(dst_out)) return TENZZA_PRIM_ERR_INVALID_ARG;
    if (src_bool->dtype != TENZZA_DTYPE_BOOL || dst_out->dtype != TENZZA_DTYPE_BOOL) {
        return TENZZA_PRIM_ERR_UNSUPPORTED_DTYPE;
    }
    if (src_bool->row_count < src_count) return TENZZA_PRIM_ERR_INVALID_ARG;
    const int32_t dev_rc = ValidateDeviceAdv(device_id);
    if (dev_rc != TENZZA_PRIM_OK) return dev_rc;

    if (dst_rows == 0u) {
        if (src_count > 0u) return TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS;
        dst_out->row_count = 0u;
        dst_out->has_nulls = 0u;
        return TENZZA_PRIM_OK;
    }
    if (!dst_out->d_data || (src_count > 0u && (!d_row_ids || !src_bool->d_data))) {
        return TENZZA_PRIM_ERR_INVALID_ARG;
    }

    tenzza::runtime::DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(
        tenzza::runtime::arena_pool::ExecLane::FAST, kMinScratchBytes, device_id);
    if (!sc || !sc.Ensure(kMinScratchBytes, 64u, device_id)) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream, device_id)) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;

    TENZZA_TRY_HIP(hipMemsetAsync(dst_out->d_data, 0, static_cast<size_t>(dst_rows), stream));
    if (dst_out->d_valid_bits != nullptr) {
        FillAllValidBitmaskKernel<<<GridBlocks(NumBitmaskWords(dst_rows)), kBlockThreads, 0,
                                    stream>>>(dst_out->d_valid_bits, dst_rows);
    }

    if (src_count > 0u) {
        auto *d_oob = reinterpret_cast<uint32_t *>(sc.d_base());
        TENZZA_TRY_HIP(hipMemsetAsync(d_oob, 0, sizeof(uint32_t), stream));
        ScatterBoolTrueKernel<<<GridBlocks(src_count), kBlockThreads, 0, stream>>>(
            static_cast<const uint8_t *>(src_bool->d_data), src_bool->d_valid_bits, d_row_ids,
            src_count, dst_rows, static_cast<uint8_t *>(dst_out->d_data), d_oob);
        uint32_t h_oob = 0u;
        const int32_t rc = CopyScalarToHostAndSync(stream, d_oob, sc.h_meta(), h_oob);
        if (rc != TENZZA_PRIM_OK) return rc;
        if (h_oob != 0u) return TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS;
    } else {
        const int32_t rc = SyncAndCheck(stream);
        if (rc != TENZZA_PRIM_OK) return rc;
    }

    dst_out->row_count = dst_rows;
    dst_out->has_nulls = 0u;
    return TENZZA_PRIM_OK;
}

int32_t tenzza_prim_pack_bool_to_bitmask(const uint8_t *d_bool_data,
                                         const uint64_t *d_valid_bits_or_null,
                                         const uint64_t *d_in_mask_or_null,
                                         uint64_t row_count,
                                         uint64_t *d_dst_bits,
                                         uint8_t intersect_in_place,
                                         int32_t device_id) {
    using namespace tenzza::runtime::prim_adv;
    const int32_t dev_rc = ValidateDeviceAdv(device_id);
    if (dev_rc != TENZZA_PRIM_OK) return dev_rc;
    if (row_count == 0u) return TENZZA_PRIM_OK;
    if (!d_bool_data || !d_dst_bits) return TENZZA_PRIM_ERR_INVALID_ARG;

    tenzza::runtime::DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST, 0u, device_id);
    if (!sc) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream, device_id)) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;

    const uint32_t grid = GridBlocks(row_count);
    const bool has_in = (d_in_mask_or_null != nullptr);
    const bool inter = (intersect_in_place != 0u);
    if (has_in && inter) {
        PackBoolToBitmaskKernel<true, true><<<grid, kBlockThreads, 0, stream>>>(
            d_bool_data, d_valid_bits_or_null, d_in_mask_or_null, row_count, d_dst_bits);
    } else if (has_in) {
        PackBoolToBitmaskKernel<true, false><<<grid, kBlockThreads, 0, stream>>>(
            d_bool_data, d_valid_bits_or_null, d_in_mask_or_null, row_count, d_dst_bits);
    } else if (inter) {
        PackBoolToBitmaskKernel<false, true><<<grid, kBlockThreads, 0, stream>>>(
            d_bool_data, d_valid_bits_or_null, nullptr, row_count, d_dst_bits);
    } else {
        PackBoolToBitmaskKernel<false, false><<<grid, kBlockThreads, 0, stream>>>(
            d_bool_data, d_valid_bits_or_null, nullptr, row_count, d_dst_bits);
    }
    return SyncAndCheck(stream);
}

} // extern "C"

#undef TENZZA_GRID_STRIDE
#undef TENZZA_TRY_HIP
