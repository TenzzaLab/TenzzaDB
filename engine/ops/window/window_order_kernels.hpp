// SPDX-License-Identifier: Apache-2.0
// GPU device helpers, range-probing kernels, multi-pass key encoders, VARCHAR
// tie-refinement kernels, and partition/peer boundary indexing kernels for
// window ordering. Included by engine/ops/window/window_order.hip.
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).
#if !defined(__CUDACC__) && !defined(__HIPCC__)
#error "window_order_kernels.hpp is device-TU-only; never include from host .cpp!"
#endif

#pragma once

#include "ops/window/window_bounded_internal.hpp"

namespace tenzza::window::ext::order_detail {

__global__ void MarkWinBoundariesKernel(const uint32_t *sorted_rows, const WinDeviceCol *cols,
                                        uint32_t num_part_keys, uint32_t num_order_keys,
                                        uint64_t n, uint32_t *part_heads,
                                        uint32_t *peer_heads_or_null) {
    TENZZA_WIN_GRID_STRIDE(s, n) {
        if (s == 0ULL) {
            if (part_heads) part_heads[0] = 0u;
            if (peer_heads_or_null != nullptr) peer_heads_or_null[0] = 0u;
            continue;
        }
        const uint32_t prev_r = sorted_rows[s - 1ULL];
        const uint32_t curr_r = sorted_rows[s];
        uint32_t diff_part = 0u;
        for (uint32_t k = 0u; k < num_part_keys; ++k) {
            if (CompareWinColPair(cols[k], prev_r, cols[k], curr_r, false, false) != 0) {
                diff_part = 1u;
                break;
            }
        }
        if (part_heads) part_heads[s] = diff_part;
        if (peer_heads_or_null != nullptr) {
            uint32_t diff_peer = diff_part;
            if (diff_peer == 0u) {
                for (uint32_t k = 0u; k < num_order_keys; ++k) {
                    const uint32_t idx = num_part_keys + k;
                    if (CompareWinColPair(cols[idx], prev_r, cols[idx], curr_r, false, false) !=
                        0) {
                        diff_peer = 1u;
                        break;
                    }
                }
            }
            peer_heads_or_null[s] = diff_peer;
        }
    }
}

__global__ void MarkPeerBoundariesGivenPartsKernel(const uint32_t *sorted_rows,
                                                   const WinDeviceCol *cols,
                                                   uint32_t num_part_keys, uint32_t num_order_keys,
                                                   uint64_t n, const uint32_t *part_heads,
                                                   uint32_t *peer_heads) {
    TENZZA_WIN_GRID_STRIDE(s, n) {
        if (s == 0ULL) {
            peer_heads[0] = 0u;
            continue;
        }
        uint32_t diff_peer = (part_heads != nullptr) ? part_heads[s] : 0u;
        if (diff_peer == 0u && num_order_keys > 0u) {
            const uint32_t prev_r = sorted_rows[s - 1ULL];
            const uint32_t curr_r = sorted_rows[s];
            for (uint32_t k = 0u; k < num_order_keys; ++k) {
                const uint32_t idx = num_part_keys + k;
                if (CompareWinColPair(cols[idx], prev_r, cols[idx], curr_r, false, false) != 0) {
                    diff_peer = 1u;
                    break;
                }
            }
        }
        peer_heads[s] = diff_peer;
    }
}



// Width is limited by the bits actually needed, not the physical column widths.
constexpr uint32_t kPackedFields = kMaxWindowSortKeys;
constexpr uint32_t kMaxOrderPasses = kPackedFields * 3u;
constexpr uint32_t kNullSeen = 1u;
constexpr uint32_t kNotIncreasing = 2u;
constexpr uint32_t kNotDecreasing = 4u;
constexpr uint32_t kNotMult1M = 8u;
constexpr uint32_t kNotMult1K = 16u;
constexpr uint32_t kNotMult1B = 32u;
constexpr size_t kVarcharRefineCutoff = 65536u;
constexpr uint32_t kVarcharMaxSuffixRounds = 6u;
constexpr size_t kVarcharNarrowSliceThreshold = 16u << 20;

constexpr uint64_t kInv125U64 = 0x1CAC083126E978D5ULL;
constexpr uint64_t kMaxQ125U64 = 0x020C49BA5E353F7CULL;
constexpr uint64_t kInv15625U64 = 0x790FB65668C26139ULL;
constexpr uint64_t kMaxQ15625U64 = 0x000431BDE82D7B63ULL;
constexpr uint64_t kInv1953125U64 = 0x8E47CE423A2E9C6DULL;
constexpr uint64_t kMaxQ1953125U64 = 0x0000089705F4136BULL;

__host__ __device__ __forceinline__ bool IsExactMult1K(uint64_t u) {
    return ((u & 7ULL) == 0ULL) && (((u >> 3u) * kInv125U64) <= kMaxQ125U64);
}
__host__ __device__ __forceinline__ bool IsExactMult1M(uint64_t u) {
    return ((u & 63ULL) == 0ULL) && (((u >> 6u) * kInv15625U64) <= kMaxQ15625U64);
}
__host__ __device__ __forceinline__ bool IsExactMult1B(uint64_t u) {
    return ((u & 511ULL) == 0ULL) && (((u >> 9u) * kInv1953125U64) <= kMaxQ1953125U64);
}
__host__ __device__ __forceinline__ uint64_t DivExact1K(uint64_t d) { return (d >> 3u) * kInv125U64; }
__host__ __device__ __forceinline__ uint64_t DivExact1M(uint64_t d) { return (d >> 6u) * kInv15625U64; }
__host__ __device__ __forceinline__ uint64_t DivExact1B(uint64_t d) { return (d >> 9u) * kInv1953125U64; }

struct OrderRange {
    unsigned long long inverted_min;
    unsigned long long max_key;
    unsigned long long i128_lo_inv_min;
    unsigned long long i128_lo_max;
    uint32_t flags;
    uint32_t _pad;
};

enum OrderFieldKind : uint8_t {
    kFieldFixed = 0u,
    kFieldFixedRaw64 = 1u,
    kFieldNullOnly = 2u,
    kFieldI128Lo = 3u,
    kFieldI128LoRaw64 = 4u,
    kFieldI128Hi = 5u,
    kFieldI128HiRaw64 = 6u,
    kFieldFixedDiv1M = 7u,
    kFieldFixedDiv1MBias1 = 8u,
    kFieldFixedDiv1K = 9u,
    kFieldFixedDiv1KBias1 = 10u,
    kFieldFixedDiv1B = 11u,
    kFieldFixedDiv1BBias1 = 12u,
};

struct OrderField {
    uint64_t base;
    uint64_t null_code;
    uint8_t key;
    uint8_t shift;
    uint8_t kind;
    bool descending;
    bool nulls_last;
};

struct OrderPass {
    OrderField fields[kPackedFields];
    uint32_t field_count;
    uint32_t bits;
    uint8_t varchar_key;
    bool is_varchar;
    bool varchar_desc;
    bool varchar_nulls_last;
};

struct WindowOrderPlan {
    OrderPass passes[kMaxOrderPasses];
    uint64_t partition_mask;
    uint64_t last_pass_part_mask;
    uint32_t pass_count;
    uint32_t max_bits;
    bool unique_order;
    bool reverse;
    bool single_packed;
    bool last_pass_exact_parts;
    bool enabled;
};

inline uint32_t BitWidthU64(uint64_t v) {
    uint32_t w = 0u;
    while (v != 0ULL) {
        ++w;
        v >>= 1u;
    }
    return w;
}

__device__ __forceinline__ void UpdateDivFlags64(int32_t dtype, uint64_t key, uint32_t &flags) {
    if ((flags & kNotMult1K) != 0u) return;
    uint64_t u = key;
    if (dtype == TENZZA_DTYPE_I64) {
        const int64_t sv = tenzza::runtime::semantics::CanonicalKeyCodec<int64_t>::Decode(key);
        u = (sv < 0LL) ? (0ULL - static_cast<uint64_t>(sv)) : static_cast<uint64_t>(sv);
    }
    if (!IsExactMult1K(u)) {
        flags |= (kNotMult1K | kNotMult1M | kNotMult1B);
    } else if ((flags & kNotMult1M) == 0u) {
        if (!IsExactMult1M(u)) flags |= (kNotMult1M | kNotMult1B);
        else if ((flags & kNotMult1B) == 0u && !IsExactMult1B(u)) flags |= kNotMult1B;
    }
}

template <bool kIsI128>
__device__ __forceinline__ void WindowRangeBlock(const WinFixedColLight &col, uint64_t n,
                                                 bool check_order, OrderRange *range) {
    if (col.dtype == TENZZA_DTYPE_VARCHAR) return;
    uint64_t inverted_min = 0ULL;
    uint64_t max_key = 0ULL;
    uint64_t lo_inv_min = 0ULL;
    uint64_t lo_max = 0ULL;
    const bool check_div = (col.dtype == TENZZA_DTYPE_I64 || col.dtype == TENZZA_DTYPE_U64);
    uint32_t flags = check_div ? 0u : (kNotMult1K | kNotMult1M | kNotMult1B);
    if constexpr (kIsI128) {
        if (col.dtype == TENZZA_DTYPE_I128) {
            const auto *vals = static_cast<const TenzzaI128 *>(col.data);
            TENZZA_WIN_GRID_STRIDE(i, n) {
                if (!WinFixedColRowValid(col, i)) {
                    flags |= kNullSeen;
                    continue;
                }
                const TenzzaI128 v = vals[i];
                const uint64_t hi_ord =
                    tenzza::runtime::semantics::CanonicalKeyCodec<int64_t>::Encode(v.hi);
                if (~hi_ord > inverted_min) inverted_min = ~hi_ord;
                if (hi_ord > max_key) max_key = hi_ord;
                if (~v.lo > lo_inv_min) lo_inv_min = ~v.lo;
                if (v.lo > lo_max) lo_max = v.lo;
            }
        } else {
            TENZZA_WIN_GRID_STRIDE(i, n) {
                if (!WinFixedColRowValid(col, i)) {
                    flags |= kNullSeen;
                    continue;
                }
                const uint64_t key = EncodeWinFixedColOrderU64(col, i);
                if (~key > inverted_min) inverted_min = ~key;
                if (key > max_key) max_key = key;
                if (check_div) UpdateDivFlags64(col.dtype, key, flags);
                if (check_order && i && WinFixedColRowValid(col, i - 1ULL)) {
                    const uint64_t prev = EncodeWinFixedColOrderU64(col, i - 1ULL);
                    if (key <= prev) flags |= kNotIncreasing;
                    if (key >= prev) flags |= kNotDecreasing;
                }
            }
        }
    } else {
        const bool no_null_buf = (col.valid_bits == nullptr && col.valid_u8 == nullptr);
        if (no_null_buf && !check_order && col.dtype == TENZZA_DTYPE_I32 &&
            (col.fixed_width == 0u || col.fixed_width == 4u)) {
            const auto *p = static_cast<const int32_t *>(col.data);
            TENZZA_WIN_GRID_STRIDE(i, n) {
                const uint64_t key = static_cast<uint64_t>(
                    tenzza::runtime::semantics::CanonicalKeyCodec<int32_t>::Encode(p[i]));
                if (~key > inverted_min) inverted_min = ~key;
                if (key > max_key) max_key = key;
            }
        } else if (no_null_buf && !check_order && col.dtype == TENZZA_DTYPE_U32 &&
                   (col.fixed_width == 0u || col.fixed_width == 4u)) {
            const auto *p = static_cast<const uint32_t *>(col.data);
            TENZZA_WIN_GRID_STRIDE(i, n) {
                const uint64_t key = static_cast<uint64_t>(p[i]);
                if (~key > inverted_min) inverted_min = ~key;
                if (key > max_key) max_key = key;
            }
        } else if (no_null_buf && !check_order && col.dtype == TENZZA_DTYPE_I16 &&
                   (col.fixed_width == 0u || col.fixed_width == 2u)) {
            const auto *p = static_cast<const int16_t *>(col.data);
            TENZZA_WIN_GRID_STRIDE(i, n) {
                const uint64_t key = static_cast<uint64_t>(
                    tenzza::runtime::semantics::CanonicalKeyCodec<int16_t>::Encode(p[i]));
                if (~key > inverted_min) inverted_min = ~key;
                if (key > max_key) max_key = key;
            }
        } else if (no_null_buf && !check_order && col.dtype == TENZZA_DTYPE_U16 &&
                   (col.fixed_width == 0u || col.fixed_width == 2u)) {
            const auto *p = static_cast<const uint16_t *>(col.data);
            TENZZA_WIN_GRID_STRIDE(i, n) {
                const uint64_t key = static_cast<uint64_t>(p[i]);
                if (~key > inverted_min) inverted_min = ~key;
                if (key > max_key) max_key = key;
            }
        } else if (no_null_buf && !check_order && col.dtype == TENZZA_DTYPE_U64 &&
                   (col.fixed_width == 0u || col.fixed_width == 8u)) {
            const auto *p = static_cast<const uint64_t *>(col.data);
            TENZZA_WIN_GRID_STRIDE(i, n) {
                const uint64_t key = p[i];
                if (~key > inverted_min) inverted_min = ~key;
                if (key > max_key) max_key = key;
                if ((flags & kNotMult1K) == 0u) {
                    if (!IsExactMult1K(key)) {
                        flags |= (kNotMult1K | kNotMult1M | kNotMult1B);
                    } else if ((flags & kNotMult1M) == 0u) {
                        if (!IsExactMult1M(key)) flags |= (kNotMult1M | kNotMult1B);
                        else if ((flags & kNotMult1B) == 0u && !IsExactMult1B(key)) flags |= kNotMult1B;
                    }
                }
            }
        } else if (no_null_buf && !check_order && col.dtype == TENZZA_DTYPE_I64 &&
                   (col.fixed_width == 0u || col.fixed_width == 8u)) {
            const auto *p = static_cast<const int64_t *>(col.data);
            TENZZA_WIN_GRID_STRIDE(i, n) {
                const int64_t sv = p[i];
                const uint64_t key =
                    tenzza::runtime::semantics::CanonicalKeyCodec<int64_t>::Encode(sv);
                if (~key > inverted_min) inverted_min = ~key;
                if (key > max_key) max_key = key;
                if ((flags & kNotMult1K) == 0u) {
                    const uint64_t u =
                        (sv < 0LL) ? (0ULL - static_cast<uint64_t>(sv)) : static_cast<uint64_t>(sv);
                    if (!IsExactMult1K(u)) {
                        flags |= (kNotMult1K | kNotMult1M | kNotMult1B);
                    } else if ((flags & kNotMult1M) == 0u) {
                        if (!IsExactMult1M(u)) flags |= (kNotMult1M | kNotMult1B);
                        else if ((flags & kNotMult1B) == 0u && !IsExactMult1B(u)) flags |= kNotMult1B;
                    }
                }
            }
        } else {
            TENZZA_WIN_GRID_STRIDE(i, n) {
                if (!WinFixedColRowValid(col, i)) {
                    flags |= kNullSeen;
                    continue;
                }
                const uint64_t key = EncodeWinFixedColOrderU64(col, i);
                if (~key > inverted_min) inverted_min = ~key;
                if (key > max_key) max_key = key;
                if (check_div) UpdateDivFlags64(col.dtype, key, flags);
                if (check_order && i && WinFixedColRowValid(col, i - 1ULL)) {
                    const uint64_t prev = EncodeWinFixedColOrderU64(col, i - 1ULL);
                    if (key <= prev) flags |= kNotIncreasing;
                    if (key >= prev) flags |= kNotDecreasing;
                }
            }
        }
    }

    __shared__ uint64_t lows[kBlockThreads], highs[kBlockThreads];
    __shared__ uint64_t lo_lows[kIsI128 ? kBlockThreads : 1u];
    __shared__ uint64_t lo_highs[kIsI128 ? kBlockThreads : 1u];
    __shared__ uint32_t tags[kBlockThreads];
    const uint32_t t = threadIdx.x;
    lows[t] = inverted_min;
    highs[t] = max_key;
    if constexpr (kIsI128) {
        lo_lows[t] = lo_inv_min;
        lo_highs[t] = lo_max;
    }
    tags[t] = flags;
    __syncthreads();
    for (uint32_t step = kBlockThreads / 2u; step; step >>= 1u) {
        if (t < step) {
            if (lows[t + step] > lows[t]) lows[t] = lows[t + step];
            if (highs[t + step] > highs[t]) highs[t] = highs[t + step];
            if constexpr (kIsI128) {
                if (lo_lows[t + step] > lo_lows[t]) lo_lows[t] = lo_lows[t + step];
                if (lo_highs[t + step] > lo_highs[t]) lo_highs[t] = lo_highs[t + step];
            }
            tags[t] |= tags[t + step];
        }
        __syncthreads();
    }
    if (t == 0u) {
        atomicMax(&range->inverted_min, static_cast<unsigned long long>(lows[0]));
        atomicMax(&range->max_key, static_cast<unsigned long long>(highs[0]));
        if constexpr (kIsI128) {
            atomicMax(&range->i128_lo_inv_min, static_cast<unsigned long long>(lo_lows[0]));
            atomicMax(&range->i128_lo_max, static_cast<unsigned long long>(lo_highs[0]));
        }
        atomicOr(&range->flags, tags[0]);
    }
}

template <bool kIsI128>
__global__ void WindowRangeKernel(WinFixedColLight col, uint64_t n, bool check_order,
                                  OrderRange *range) {
    WindowRangeBlock<kIsI128>(col, n, check_order, range);
}

template <bool kIsI128>
__global__ void WindowColumnRangesKernel(const WinFixedColLight *cols, uint64_t n, bool has_order,
                                         OrderRange *ranges) {
    const uint32_t k = blockIdx.y;
    WindowRangeBlock<kIsI128>(cols[k], n, has_order && k + 1u == gridDim.y, ranges + k);
}

__device__ __forceinline__ uint64_t EncodeOrderField(const WinDeviceCol &col, const OrderField &f,
                                                     uint32_t row) {
    const bool valid = WinColRowValid(col, row);
    switch (f.kind) {
    case kFieldFixed: {
        if (!valid) return f.null_code;
        const uint64_t v = EncodeWinColOrderU64(col, row);
        return f.descending ? (f.base - v) : (v - f.base);
    }
    case kFieldFixedRaw64: {
        if (!valid) return 0ULL;
        const uint64_t v = EncodeWinColOrderU64(col, row);
        return f.descending ? ~v : v;
    }
    case kFieldNullOnly:
        return f.nulls_last ? (valid ? 0ULL : 1ULL) : (valid ? 1ULL : 0ULL);
    case kFieldI128Lo: {
        if (!valid) return f.null_code;
        const uint64_t v = static_cast<const TenzzaI128 *>(col.data)[row].lo;
        return f.descending ? (f.base - v) : (v - f.base);
    }
    case kFieldI128LoRaw64: {
        if (!valid) return 0ULL;
        const uint64_t v = static_cast<const TenzzaI128 *>(col.data)[row].lo;
        return f.descending ? ~v : v;
    }
    case kFieldI128Hi: {
        if (!valid) return f.null_code;
        const uint64_t v = tenzza::runtime::semantics::CanonicalKeyCodec<int64_t>::Encode(
            static_cast<const TenzzaI128 *>(col.data)[row].hi);
        return f.descending ? (f.base - v) : (v - f.base);
    }
    case kFieldI128HiRaw64: {
        if (!valid) return 0ULL;
        const uint64_t v = tenzza::runtime::semantics::CanonicalKeyCodec<int64_t>::Encode(
            static_cast<const TenzzaI128 *>(col.data)[row].hi);
        return f.descending ? ~v : v;
    }
    case kFieldFixedDiv1M: {
        if (!valid) return f.null_code;
        const uint64_t v = EncodeWinColOrderU64(col, row);
        const uint64_t d = f.descending ? (f.base - v) : (v - f.base);
        return DivExact1M(d);
    }
    case kFieldFixedDiv1MBias1: {
        if (!valid) return f.null_code;
        const uint64_t v = EncodeWinColOrderU64(col, row);
        const uint64_t d = f.descending ? (f.base - v) : (v - f.base);
        return 1ULL + DivExact1M(d);
    }
    case kFieldFixedDiv1K: {
        if (!valid) return f.null_code;
        const uint64_t v = EncodeWinColOrderU64(col, row);
        const uint64_t d = f.descending ? (f.base - v) : (v - f.base);
        return DivExact1K(d);
    }
    case kFieldFixedDiv1KBias1: {
        if (!valid) return f.null_code;
        const uint64_t v = EncodeWinColOrderU64(col, row);
        const uint64_t d = f.descending ? (f.base - v) : (v - f.base);
        return 1ULL + DivExact1K(d);
    }
    case kFieldFixedDiv1B: {
        if (!valid) return f.null_code;
        const uint64_t v = EncodeWinColOrderU64(col, row);
        const uint64_t d = f.descending ? (f.base - v) : (v - f.base);
        return DivExact1B(d);
    }
    case kFieldFixedDiv1BBias1: {
        if (!valid) return f.null_code;
        const uint64_t v = EncodeWinColOrderU64(col, row);
        const uint64_t d = f.descending ? (f.base - v) : (v - f.base);
        return 1ULL + DivExact1B(d);
    }
    default:
        return 0ULL;
    }
}

__device__ __forceinline__ uint64_t EncodeOrderFieldLight(const WinFixedColLight &col,
                                                          const OrderField &f, uint32_t row) {
    const bool valid = WinFixedColRowValid(col, row);
    switch (f.kind) {
    case kFieldFixed: {
        if (!valid) return f.null_code;
        const uint64_t v = EncodeWinFixedColOrderU64(col, row);
        return f.descending ? (f.base - v) : (v - f.base);
    }
    case kFieldFixedRaw64: {
        if (!valid) return 0ULL;
        const uint64_t v = EncodeWinFixedColOrderU64(col, row);
        return f.descending ? ~v : v;
    }
    case kFieldNullOnly:
        return f.nulls_last ? (valid ? 0ULL : 1ULL) : (valid ? 1ULL : 0ULL);
    case kFieldFixedDiv1M: {
        if (!valid) return f.null_code;
        const uint64_t v = EncodeWinFixedColOrderU64(col, row);
        const uint64_t d = f.descending ? (f.base - v) : (v - f.base);
        return DivExact1M(d);
    }
    case kFieldFixedDiv1MBias1: {
        if (!valid) return f.null_code;
        const uint64_t v = EncodeWinFixedColOrderU64(col, row);
        const uint64_t d = f.descending ? (f.base - v) : (v - f.base);
        return 1ULL + DivExact1M(d);
    }
    case kFieldFixedDiv1K: {
        if (!valid) return f.null_code;
        const uint64_t v = EncodeWinFixedColOrderU64(col, row);
        const uint64_t d = f.descending ? (f.base - v) : (v - f.base);
        return DivExact1K(d);
    }
    case kFieldFixedDiv1KBias1: {
        if (!valid) return f.null_code;
        const uint64_t v = EncodeWinFixedColOrderU64(col, row);
        const uint64_t d = f.descending ? (f.base - v) : (v - f.base);
        return 1ULL + DivExact1K(d);
    }
    case kFieldFixedDiv1B: {
        if (!valid) return f.null_code;
        const uint64_t v = EncodeWinFixedColOrderU64(col, row);
        const uint64_t d = f.descending ? (f.base - v) : (v - f.base);
        return DivExact1B(d);
    }
    case kFieldFixedDiv1BBias1: {
        if (!valid) return f.null_code;
        const uint64_t v = EncodeWinFixedColOrderU64(col, row);
        const uint64_t d = f.descending ? (f.base - v) : (v - f.base);
        return 1ULL + DivExact1B(d);
    }
    default:
        return 0ULL;
    }
}

template <typename Key>
__global__ void EncodeOrderPass1LightKernel(WinFixedColLight c0, OrderField f0, bool seed_rows,
                                            bool reverse_seed, const uint32_t *rows_in, uint64_t n,
                                            Key *out_keys, uint32_t *out_rows) {
    TENZZA_WIN_GRID_STRIDE(i, n) {
        const uint32_t row = seed_rows ? static_cast<uint32_t>(reverse_seed ? (n - i - 1ULL) : i)
                                       : rows_in[i];
        if (seed_rows && out_rows != nullptr) out_rows[i] = row;
        out_keys[i] = static_cast<Key>(EncodeOrderFieldLight(c0, f0, row) << f0.shift);
    }
}

template <typename Key>
__global__ void EncodeOrderPass2LightKernel(WinFixedColLight c0, OrderField f0,
                                            WinFixedColLight c1, OrderField f1,
                                            bool seed_rows, bool reverse_seed,
                                            const uint32_t *rows_in, uint64_t n,
                                            Key *out_keys, uint32_t *out_rows) {
    TENZZA_WIN_GRID_STRIDE(i, n) {
        const uint32_t row = seed_rows ? static_cast<uint32_t>(reverse_seed ? (n - i - 1ULL) : i)
                                       : rows_in[i];
        if (seed_rows && out_rows != nullptr) out_rows[i] = row;
        const uint64_t e0 = EncodeOrderFieldLight(c0, f0, row) << f0.shift;
        const uint64_t e1 = EncodeOrderFieldLight(c1, f1, row) << f1.shift;
        out_keys[i] = static_cast<Key>(e0 | e1);
    }
}

__global__ void SeedRowsOnlyKernel(bool reverse_seed, uint64_t n, uint32_t *out_rows) {
    TENZZA_WIN_GRID_STRIDE(i, n) {
        out_rows[i] = static_cast<uint32_t>(reverse_seed ? (n - i - 1ULL) : i);
    }
}

template <typename Key>
__global__ void EncodeOrderPass1Kernel(const WinDeviceCol *cols, OrderField f0, bool seed_rows,
                                       bool reverse_seed, const uint32_t *rows_in, uint64_t n,
                                       Key *out_keys, uint32_t *out_rows) {
    TENZZA_WIN_GRID_STRIDE(i, n) {
        const uint32_t row = seed_rows ? static_cast<uint32_t>(reverse_seed ? (n - i - 1ULL) : i)
                                       : rows_in[i];
        if (seed_rows && out_rows != nullptr) out_rows[i] = row;
        out_keys[i] = static_cast<Key>(EncodeOrderField(cols[f0.key], f0, row) << f0.shift);
    }
}

template <typename Key>
__global__ void EncodeOrderPass2Kernel(const WinDeviceCol *cols, OrderField f0, OrderField f1,
                                       bool seed_rows, bool reverse_seed, const uint32_t *rows_in,
                                       uint64_t n, Key *out_keys, uint32_t *out_rows) {
    TENZZA_WIN_GRID_STRIDE(i, n) {
        const uint32_t row = seed_rows ? static_cast<uint32_t>(reverse_seed ? (n - i - 1ULL) : i)
                                       : rows_in[i];
        if (seed_rows && out_rows != nullptr) out_rows[i] = row;
        const uint64_t e0 = EncodeOrderField(cols[f0.key], f0, row) << f0.shift;
        const uint64_t e1 = EncodeOrderField(cols[f1.key], f1, row) << f1.shift;
        out_keys[i] = static_cast<Key>(e0 | e1);
    }
}

template <typename Key>
__global__ void EncodeOrderPassNKernel(const WinDeviceCol *cols, const OrderPass *d_pass,
                                       bool seed_rows, bool reverse_seed, const uint32_t *rows_in,
                                       uint64_t n, Key *out_keys, uint32_t *out_rows) {
    const uint32_t fc = d_pass->field_count;
    TENZZA_WIN_GRID_STRIDE(i, n) {
        const uint32_t row = seed_rows ? static_cast<uint32_t>(reverse_seed ? (n - i - 1ULL) : i)
                                       : rows_in[i];
        if (seed_rows && out_rows != nullptr) out_rows[i] = row;
        uint64_t encoded = 0ULL;
        for (uint32_t f = 0u; f < fc; ++f) {
            const auto &fld = d_pass->fields[f];
            encoded |= EncodeOrderField(cols[fld.key], fld, row) << fld.shift;
        }
        out_keys[i] = static_cast<Key>(encoded);
    }
}

__global__ void EncodeVarcharPassKernel(WinDeviceCol col, uint32_t byte_off, bool descending,
                                        bool nulls_last, bool seed_rows, bool reverse_seed,
                                        const uint32_t *rows_in, uint64_t n, uint64_t *out_keys,
                                        uint32_t *out_rows) {
    TENZZA_WIN_GRID_STRIDE(i, n) {
        const uint32_t row = seed_rows ? static_cast<uint32_t>(reverse_seed ? (n - i - 1ULL) : i)
                                       : rows_in[i];
        if (seed_rows && out_rows != nullptr) out_rows[i] = row;
        out_keys[i] = EncodeWinVarcharSlice64(col, row, byte_off, descending, nulls_last);
    }
}

__global__ void CheckVarcharPrefixTiesKernel(WinDeviceCol col, bool descending, bool nulls_last,
                                             const uint64_t *sorted_keys,
                                             const uint32_t *sorted_rows, uint64_t n,
                                             uint32_t *d_any_tie) {
    TENZZA_WIN_GRID_STRIDE(i, n) {
        if (i == 0ULL) continue;
        const uint64_t k = sorted_keys[i];
        if (k != sorted_keys[i - 1ULL] || !HasLongVarcharSliceTag(k, descending)) continue;
        if (CompareWinColPair(col, sorted_rows[i - 1ULL], col, sorted_rows[i], descending,
                              nulls_last) != 0) {
            atomicOr(d_any_tie, 1u);
        }
    }
}

__global__ void MarkPrefixRunHeadsKernel(const uint64_t *keys, uint64_t n, uint32_t *heads) {
    TENZZA_WIN_GRID_STRIDE(i, n) {
        heads[i] = (i == 0ULL || keys[i] != keys[i - 1ULL]) ? 1u : 0u;
    }
}

__global__ void MarkDirtyPrefixRunsKernel(WinDeviceCol col, bool descending, bool nulls_last,
                                          const uint64_t *sorted_keys,
                                          const uint32_t *sorted_rows, const uint32_t *run_ids,
                                          uint64_t n, uint8_t *run_dirty) {
    TENZZA_WIN_GRID_STRIDE(i, n) {
        if (i == 0ULL) continue;
        const uint64_t k = sorted_keys[i];
        if (k != sorted_keys[i - 1ULL] || !HasLongVarcharSliceTag(k, descending)) continue;
        if (CompareWinColPair(col, sorted_rows[i - 1ULL], col, sorted_rows[i], descending,
                              nulls_last) != 0) {
            run_dirty[run_ids[i]] = 1u;
        }
    }
}

__global__ void ExpandDirtyRunFlagsKernel(const uint32_t *run_ids, const uint8_t *run_dirty,
                                          uint64_t n, uint8_t *active_flags, uint32_t *positions) {
    TENZZA_WIN_GRID_STRIDE(i, n) {
        active_flags[i] = run_dirty[run_ids[i]];
        positions[i] = static_cast<uint32_t>(i);
    }
}

__global__ void GatherActiveRunsKernel(const uint32_t *orig_pos, const uint32_t *run_ids,
                                       const uint32_t *sorted_rows, uint64_t m, uint32_t *act_run,
                                       uint32_t *act_row) {
    TENZZA_WIN_GRID_STRIDE(j, m) {
        const uint32_t p = orig_pos[j];
        act_run[j] = run_ids[p];
        act_row[j] = sorted_rows[p];
    }
}

__device__ __forceinline__ uint32_t EncodeWinVarcharSlice32(const WinDeviceCol &col, uint64_t row,
                                                            uint32_t byte_off, bool descending,
                                                            bool nulls_last) {
    const uint64_t *sym = nullptr;
    const uint8_t *slen = nullptr;
    const VarcharNativeRowSpan sp = ReadVarcharWinRowDev(col, row, sym, slen);
    if (sp.is_null != 0u) {
        return nulls_last ? 0xFFFFFFFFu : 0x00000000u;
    }
    uint32_t pref = 0u;
    uint32_t out_len = 0u;
    if (!sp.is_fsst) {
        const uint32_t rem = (sp.len > byte_off) ? (sp.len - byte_off) : 0u;
        const uint32_t take = (rem < 3u) ? rem : 3u;
        for (uint32_t j = 0u; j < take; ++j) {
            pref |= static_cast<uint32_t>(sp.ptr[byte_off + j]) << (24u - (j << 3u));
        }
        out_len = (rem < 4u) ? rem : 4u;
    } else {
        uint32_t i = 0u;
        uint32_t decoded = 0u;
        const uint32_t target = byte_off + 4u;
        while (i < sp.len && decoded < target) {
            const uint8_t c = sp.ptr[i];
            if (c == 255u) {
                if (i + 1u < sp.len) {
                    if (decoded >= byte_off && decoded < byte_off + 3u) {
                        pref |= static_cast<uint32_t>(sp.ptr[i + 1u])
                                << (24u - ((decoded - byte_off) << 3u));
                    }
                    ++decoded;
                }
                i += 2u;
            } else {
                uint64_t w = sym[c];
                const uint32_t L = static_cast<uint32_t>(slen[c]);
                for (uint32_t k = 0u; k < L && decoded < target; ++k) {
                    if (decoded >= byte_off && decoded < byte_off + 3u) {
                        pref |= static_cast<uint32_t>(w & 0xFFULL)
                                << (24u - ((decoded - byte_off) << 3u));
                    }
                    w >>= 8u;
                    ++decoded;
                }
                i += 1u;
            }
        }
        out_len = (decoded > byte_off) ? (decoded - byte_off) : 0u;
    }
    const uint32_t asc_code = pref | static_cast<uint32_t>(out_len + 1u);
    return descending ? ~asc_code : asc_code;
}

__device__ __forceinline__ bool HasLongVarcharSliceTag32(uint32_t code, bool descending) {
    if (code == 0x00000000u || code == 0xFFFFFFFFu) return false;
    const uint32_t asc = descending ? ~code : code;
    return (asc & 0xFFu) == 5u;
}

template <typename SliceKeyT>
__global__ void EncodeActiveVarcharSliceKernel(WinDeviceCol col, uint32_t byte_off, bool descending,
                                               bool nulls_last, const uint32_t *act_row, uint64_t m,
                                               SliceKeyT *out_keys, uint32_t *out_idx) {
    TENZZA_WIN_GRID_STRIDE(j, m) {
        if constexpr (sizeof(SliceKeyT) == 4u) {
            out_keys[j] = EncodeWinVarcharSlice32(col, act_row[j], byte_off, descending, nulls_last);
        } else {
            out_keys[j] = EncodeWinVarcharSlice64(col, act_row[j], byte_off, descending, nulls_last);
        }
        out_idx[j] = static_cast<uint32_t>(j);
    }
}

__global__ void GatherU32ByIdxWinKernel(const uint32_t *src, const uint32_t *idx, uint64_t m,
                                        uint32_t *dst) {
    TENZZA_WIN_GRID_STRIDE(j, m) { dst[j] = src[idx[j]]; }
}

template <typename SliceKeyT>
__global__ void ApplyRefinedPermKernel(const uint32_t *orig_pos, const uint32_t *old_row,
                                       const SliceKeyT *old_slice, const uint32_t *perm, uint64_t m,
                                       uint32_t *new_row, SliceKeyT *new_slice,
                                       uint32_t *sorted_rows_out) {
    TENZZA_WIN_GRID_STRIDE(j, m) {
        const uint32_t src_j = perm[j];
        const uint32_t row = old_row[src_j];
        new_row[j] = row;
        if (new_slice != nullptr) new_slice[j] = old_slice[src_j];
        sorted_rows_out[orig_pos[j]] = row;
    }
}

template <typename SliceKeyT>
__global__ void ApplyRefinedPermEncodeSliceKernel(
    WinDeviceCol col, uint32_t byte_off, bool descending, bool nulls_last,
    const uint32_t *orig_pos, const uint32_t *old_row, const uint32_t *perm, uint64_t m,
    uint32_t *new_row, SliceKeyT *new_slice, uint32_t *sorted_rows_out) {
    TENZZA_WIN_GRID_STRIDE(j, m) {
        const uint32_t src_j = perm[j];
        const uint32_t row = old_row[src_j];
        new_row[j] = row;
        if constexpr (sizeof(SliceKeyT) == 4u) {
            new_slice[j] = EncodeWinVarcharSlice32(col, row, byte_off, descending, nulls_last);
        } else {
            new_slice[j] = EncodeWinVarcharSlice64(col, row, byte_off, descending, nulls_last);
        }
        sorted_rows_out[orig_pos[j]] = row;
    }
}

template <typename SliceKeyT>
__global__ void MarkSubRunHeadsKernel(const uint32_t *runs, const SliceKeyT *slices, uint64_t m,
                                      uint32_t *heads) {
    TENZZA_WIN_GRID_STRIDE(j, m) {
        heads[j] = (j == 0ULL || runs[j] != runs[j - 1ULL] || slices[j] != slices[j - 1ULL])
                       ? 1u
                       : 0u;
    }
}

template <typename SliceKeyT>
__global__ void MarkDirtySubRunsKernel(WinDeviceCol col, bool descending, bool nulls_last,
                                       const uint32_t *sub_runs, const SliceKeyT *slices,
                                       const uint32_t *rows, uint64_t m, uint8_t *dirty) {
    TENZZA_WIN_GRID_STRIDE(j, m) {
        if (j == 0ULL) continue;
        const bool is_long = (sizeof(SliceKeyT) == 4u)
                                 ? HasLongVarcharSliceTag32(static_cast<uint32_t>(slices[j]), descending)
                                 : HasLongVarcharSliceTag(static_cast<uint64_t>(slices[j]), descending);
        if (sub_runs[j] != sub_runs[j - 1ULL] || !is_long) continue;
        if (CompareWinColPair(col, rows[j - 1ULL], col, rows[j], descending, nulls_last) != 0) {
            dirty[sub_runs[j]] = 1u;
        }
    }
}

__global__ void GatherNextActiveKernel(const uint32_t *sel_idx, const uint32_t *old_pos,
                                       const uint32_t *old_sub_run, const uint32_t *old_row,
                                       uint64_t next_m, uint32_t *new_pos, uint32_t *new_run,
                                       uint32_t *new_row) {
    TENZZA_WIN_GRID_STRIDE(j, next_m) {
        const uint32_t s = sel_idx[j];
        new_pos[j] = old_pos[s];
        new_run[j] = old_sub_run[s];
        new_row[j] = old_row[s];
    }
}

__global__ void PackVarcharTieItemsKernel(const uint32_t *act_run, const uint32_t *orig_pos,
                                          const uint32_t *act_row, uint64_t m,
                                          WinVarcharTieItem *items, uint32_t *vals) {
    TENZZA_WIN_GRID_STRIDE(j, m) {
        items[j] = WinVarcharTieItem{act_run[j], orig_pos[j], act_row[j]};
        vals[j] = static_cast<uint32_t>(j);
    }
}

__global__ void ScatterVarcharTieItemsKernel(const uint32_t *orig_pos,
                                             const WinVarcharTieItem *items, uint64_t m,
                                             uint32_t *sorted_rows) {
    TENZZA_WIN_GRID_STRIDE(j, m) { sorted_rows[orig_pos[j]] = items[j].row_id; }
}

template <typename Key>
__global__ void MarkPackedWindowKernel(const Key *keys, uint64_t partition_mask, bool unique_order,
                                       uint64_t n, uint32_t *parts, uint32_t *peers) {
    __shared__ uint64_t s_keys[kBlockThreads + 1u];
    const uint32_t tid = threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    if (keys == nullptr) {
        TENZZA_WIN_GRID_STRIDE(i, n) {
            if (parts) parts[i] = 0u;
            if (peers) peers[i] = (i != 0ULL && unique_order) ? 1u : 0u;
        }
        return;
    }
    for (uint64_t base = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; base < n;
         base += stride) {
        const uint64_t i = base + tid;
        if (i < n) s_keys[tid + 1u] = static_cast<uint64_t>(keys[i]);
        if (tid == 0u) s_keys[0] = (base > 0ULL) ? static_cast<uint64_t>(keys[base - 1ULL]) : 0ULL;
        __syncthreads();
        if (i < n) {
            const uint64_t diff = (i != 0ULL) ? (s_keys[tid + 1u] ^ s_keys[tid]) : 0ULL;
            if (parts) parts[i] = ((diff & partition_mask) != 0ULL) ? 1u : 0u;
            if (peers) peers[i] = (i != 0ULL && (unique_order || diff != 0ULL)) ? 1u : 0u;
        }
        __syncthreads();
    }
}

// SMEM halo-shared single fixed-key peer boundary detector (2x fewer random global gathers).
__global__ void MarkPeerBoundariesLight1Kernel(const uint32_t *sorted_rows, WinFixedColLight ord0,
                                               uint64_t n, const uint32_t *part_heads,
                                               uint32_t *peer_heads) {
    __shared__ uint64_t s_ord[kBlockThreads + 1u];
    __shared__ uint8_t s_val[kBlockThreads + 1u];
    const uint32_t tid = threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t base = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; base < n;
         base += stride) {
        const uint64_t s = base + tid;
        if (s < n) {
            const uint32_t r = sorted_rows[s];
            const bool v = WinFixedColRowValid(ord0, r);
            s_val[tid + 1u] = v ? 1u : 0u;
            s_ord[tid + 1u] = v ? EncodeWinFixedColOrderU64(ord0, r) : 0ULL;
        }
        if (tid == 0u) {
            if (base > 0ULL) {
                const uint32_t r0 = sorted_rows[base - 1ULL];
                const bool v0 = WinFixedColRowValid(ord0, r0);
                s_val[0] = v0 ? 1u : 0u;
                s_ord[0] = v0 ? EncodeWinFixedColOrderU64(ord0, r0) : 0ULL;
            } else {
                s_val[0] = 0u;
                s_ord[0] = 0ULL;
            }
        }
        __syncthreads();
        if (s < n) {
            if (s == 0ULL) {
                peer_heads[0] = 0u;
            } else {
                uint32_t diff_peer = (part_heads != nullptr) ? part_heads[s] : 0u;
                if (diff_peer == 0u) {
                    const uint8_t vc = s_val[tid + 1u];
                    const uint8_t vp = s_val[tid];
                    if (vc != vp || (vc != 0u && s_ord[tid + 1u] != s_ord[tid])) diff_peer = 1u;
                }
                peer_heads[s] = diff_peer;
            }
        }
        __syncthreads();
    }
}

// Only run heads write starts. One extra terminal start gives the exclusive
// end of every run, including a singleton at the last position.
__global__ void IndexWindowRunsKernel(const uint32_t *parts, const uint32_t *peers, uint64_t n,
                                      uint32_t *part_starts, uint32_t *peer_starts,
                                      uint32_t *peer_parts) {
    __shared__ uint32_t s_part[kBlockThreads + 1u];
    __shared__ uint32_t s_peer[kBlockThreads + 1u];
    const uint32_t tid = threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t base = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; base < n;
         base += stride) {
        const uint64_t i = base + tid;
        if (i < n) {
            s_part[tid + 1u] = parts[i];
            if (peers) s_peer[tid + 1u] = peers[i];
        }
        if (tid == 0u) {
            s_part[0] = (base > 0ULL) ? parts[base - 1ULL] : 0u;
            if (peers) s_peer[0] = (base > 0ULL) ? peers[base - 1ULL] : 0u;
        }
        __syncthreads();
        if (i < n) {
            const uint32_t part = s_part[tid + 1u];
            if (!i || s_part[tid] != part) part_starts[part] = static_cast<uint32_t>(i);
            if (i + 1ULL == n) part_starts[part + 1u] = static_cast<uint32_t>(n);
            if (peers) {
                const uint32_t peer = s_peer[tid + 1u];
                if (!i || s_peer[tid] != peer) {
                    peer_starts[peer] = static_cast<uint32_t>(i);
                    if (peer_parts) peer_parts[peer] = part;
                }
                if (i + 1ULL == n) peer_starts[peer + 1u] = static_cast<uint32_t>(n);
            }
        }
        __syncthreads();
    }
}

} // namespace tenzza::window::ext::order_detail
