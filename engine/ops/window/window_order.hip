// SPDX-License-Identifier: Apache-2.0
// Multi-pass narrow-bit LSD radix sorter and partition/peer boundary builder for
// GPU window functions (fixed <=64-bit, I128, and binary-collated VARCHAR).
// Portable across NVIDIA CUDA and AMD ROCm HIP.

#include "ops/window/window_bounded_internal.hpp"

namespace tenzza::window::ext {
namespace {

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
constexpr uint32_t kVarcharMaxSuffixRounds = 3u;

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

struct WinStreamSyncGuard {
    hipStream_t stream = nullptr;
    bool armed = false;
    void Arm(hipStream_t s) {
        stream = s;
        armed = true;
    }
    void Disarm() { armed = false; }
    ~WinStreamSyncGuard() {
        if (armed && stream != nullptr) (void)hipStreamSynchronize(stream);
    }
};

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
        const int64_t sv = static_cast<int64_t>(key ^ 0x8000000000000000ULL);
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
                const uint64_t hi_ord = static_cast<uint64_t>(v.hi) ^ 0x8000000000000000ULL;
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
                const uint64_t key = static_cast<uint64_t>(static_cast<uint32_t>(p[i]) ^ 0x80000000u);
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
                const uint64_t key = static_cast<uint64_t>(static_cast<uint16_t>(p[i]) ^ 0x8000u);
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
                const uint64_t key = static_cast<uint64_t>(sv) ^ 0x8000000000000000ULL;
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

// Plans single-pass packed (<= 64-bit) or multi-pass narrow-bit LSD radix sort across
// arbitrary combinations of fixed <= 64-bit, I128, and binary-collated VARCHAR keys.
int32_t PlanWindowOrder(const WinDeviceCol *cols, const uint32_t *flags, uint32_t part_count,
                        uint32_t count, uint64_t n, int32_t device_id, WindowOrderPlan &plan) {
    if (!count || count > kPackedFields || n < 8u * kBlockThreads) return TENZZA_WIN_OK;
    bool any_non_varchar = false;
    bool any_i128 = false;
    WinFixedColLight light_cols[kPackedFields]{};
    for (uint32_t k = 0u; k < count; ++k) {
        light_cols[k] = MakeWinFixedColLight(cols[k]);
        if (cols[k].dtype != TENZZA_DTYPE_VARCHAR) {
            any_non_varchar = true;
            if (cols[k].dtype == TENZZA_DTYPE_I128) any_i128 = true;
        }
    }

    OrderRange h_ranges[kPackedFields]{};
    if (any_non_varchar) {
        const size_t bytes = count * sizeof(OrderRange);
        const size_t col_bytes = count > 2u ? count * sizeof(WinFixedColLight) : 0u;
        const size_t scratch = AlignUp(bytes) + col_bytes;
        DefaultStreamFence fence;
        auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST, scratch,
                                                       device_id);
        if (!sc || !sc.Ensure(scratch, scratch, device_id)) return TENZZA_WIN_ERR_DEVICE_ALLOC;
        hipStream_t stream = sc.stream();
        auto *d_ranges = reinterpret_cast<OrderRange *>(sc.d_base());
        if (!fence.Wait(stream) || HipFail(hipMemsetAsync(d_ranges, 0, bytes, stream)))
            return TENZZA_WIN_ERR_KERNEL_LAUNCH;
        const uint32_t blocks = std::min(GridBlocksFor(n), 2048u);
        if (col_bytes) {
            auto *d_cols = reinterpret_cast<WinFixedColLight *>(sc.d_base() + AlignUp(bytes));
            auto *h_cols = sc.h_meta() + AlignUp(bytes);
            std::memcpy(h_cols, light_cols, col_bytes);
            if (HipFail(hipMemcpyAsync(d_cols, h_cols, col_bytes, hipMemcpyHostToDevice, stream)))
                return TENZZA_WIN_ERR_KERNEL_LAUNCH;
            if (any_i128) {
                WindowColumnRangesKernel<true><<<dim3(blocks, count), kBlockThreads, 0, stream>>>(
                    d_cols, n, count > part_count, d_ranges);
            } else {
                WindowColumnRangesKernel<false><<<dim3(blocks, count), kBlockThreads, 0, stream>>>(
                    d_cols, n, count > part_count, d_ranges);
            }
            if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
        } else {
            for (uint32_t k = 0u; k < count; ++k) {
                if (cols[k].dtype == TENZZA_DTYPE_VARCHAR) continue;
                const bool chk_ord = (k >= part_count && k + 1u == count);
                if (cols[k].dtype == TENZZA_DTYPE_I128) {
                    WindowRangeKernel<true><<<blocks, kBlockThreads, 0, stream>>>(
                        light_cols[k], n, chk_ord, d_ranges + k);
                } else {
                    WindowRangeKernel<false><<<blocks, kBlockThreads, 0, stream>>>(
                        light_cols[k], n, chk_ord, d_ranges + k);
                }
                if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
            }
        }
        if (HipFail(hipMemcpyAsync(sc.h_meta(), d_ranges, bytes, hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream)))
            return TENZZA_WIN_ERR_KERNEL_LAUNCH;
        std::memcpy(h_ranges, sc.h_meta(), bytes);
    }

    OrderPass cur{};
    bool cur_active = false;
    uint32_t order_bits = 0u;
    bool split_any = false;
    bool has_varchar = false;
    bool part_has_varchar = false;
    bool part_split_across_passes = false;
    uint32_t first_part_pass = UINT32_MAX;
    uint32_t last_pass_ord_bits = 0u;
    uint32_t num_part_fields = 0u;

    auto flush_cur = [&]() -> bool {
        if (!cur_active || cur.field_count == 0u || cur.bits == 0u) {
            cur = OrderPass{};
            cur_active = false;
            return true;
        }
        if (plan.pass_count >= kMaxOrderPasses) return false;
        plan.passes[plan.pass_count++] = cur;
        if (cur.bits > plan.max_bits) plan.max_bits = cur.bits;
        cur = OrderPass{};
        cur_active = false;
        return true;
    };

    auto push_field = [&](const OrderField &fld, uint32_t width, bool is_order_key) -> bool {
        if (width == 0u || width > 64u) return false;
        if (cur_active && (cur.bits + width > 64u || cur.field_count >= kPackedFields)) {
            if (!flush_cur()) return false;
        }
        if (!is_order_key) {
            const uint32_t pidx = plan.pass_count;
            if (num_part_fields == 0u) {
                first_part_pass = pidx;
                last_pass_ord_bits = cur.bits;
            } else if (pidx != first_part_pass) {
                part_split_across_passes = true;
            }
            ++num_part_fields;
        }
        OrderField f = fld;
        f.shift = static_cast<uint8_t>(cur.bits);
        cur.fields[cur.field_count++] = f;
        cur.bits += width;
        cur_active = true;
        if (is_order_key) order_bits += width;
        return true;
    };

    for (uint32_t j = count; j > 0u; --j) {
        const uint32_t k = j - 1u;
        const bool is_order = (k >= part_count);
        const bool desc = (flags[k] & TENZZA_ORDER_DESC) != 0u;
        const bool nulls_last = (flags[k] & TENZZA_ORDER_NULLS_LAST) != 0u;

        if (cols[k].dtype == TENZZA_DTYPE_VARCHAR) {
            has_varchar = true;
            if (!is_order) part_has_varchar = true;
            if (!flush_cur()) return TENZZA_WIN_OK;
            if (plan.pass_count >= kMaxOrderPasses) return TENZZA_WIN_OK;
            OrderPass vp{};
            vp.is_varchar = true;
            vp.varchar_key = static_cast<uint8_t>(k);
            vp.varchar_desc = desc;
            vp.varchar_nulls_last = nulls_last;
            vp.bits = 64u;
            plan.passes[plan.pass_count++] = vp;
            plan.max_bits = 64u;
            continue;
        }

        const auto &r = h_ranges[k];
        const uint64_t lo = ~static_cast<uint64_t>(r.inverted_min);
        const uint64_t hi = static_cast<uint64_t>(r.max_key);
        if (lo > hi) continue; // all null
        const bool nullable = (r.flags & kNullSeen) != 0u;

        if (cols[k].dtype == TENZZA_DTYPE_I128) {
            const uint64_t lo_min = ~static_cast<uint64_t>(r.i128_lo_inv_min);
            const uint64_t lo_max = static_cast<uint64_t>(r.i128_lo_max);
            if (lo == hi) {
                // High 64 bits are constant across all non-null rows: encode lo directly.
                const uint64_t span = lo_max - lo_min;
                if (span == UINT64_MAX && nullable) {
                    split_any = true;
                    if (!push_field(OrderField{0ULL, 0ULL, static_cast<uint8_t>(k), 0u,
                                               kFieldI128LoRaw64, desc, nulls_last},
                                    64u, is_order) ||
                        !push_field(OrderField{0ULL, 0ULL, static_cast<uint8_t>(k), 0u,
                                               kFieldNullOnly, desc, nulls_last},
                                    1u, is_order)) {
                        return TENZZA_WIN_OK;
                    }
                } else {
                    const uint64_t last = span + static_cast<uint64_t>(nullable);
                    if (last == 0ULL) continue;
                    const uint32_t width = BitWidthU64(last);
                    const uint64_t bias = (nullable && !nulls_last) ? 1ULL : 0ULL;
                    if (!push_field(OrderField{desc ? lo_max + bias : lo_min - bias,
                                               nulls_last ? last : 0ULL, static_cast<uint8_t>(k),
                                               0u, kFieldI128Lo, desc, nulls_last},
                                    width, is_order)) {
                        return TENZZA_WIN_OK;
                    }
                }
            } else {
                // Full 128-bit LSD: 64-bit lo pass, then narrow/raw hi pass (+ optional null bit).
                split_any = true;
                if (!push_field(OrderField{0ULL, 0ULL, static_cast<uint8_t>(k), 0u,
                                           kFieldI128LoRaw64, desc, nulls_last},
                                64u, is_order)) {
                    return TENZZA_WIN_OK;
                }
                const uint64_t hi_span = hi - lo;
                if (hi_span == UINT64_MAX && nullable) {
                    if (!push_field(OrderField{0ULL, 0ULL, static_cast<uint8_t>(k), 0u,
                                               kFieldI128HiRaw64, desc, nulls_last},
                                    64u, is_order) ||
                        !push_field(OrderField{0ULL, 0ULL, static_cast<uint8_t>(k), 0u,
                                               kFieldNullOnly, desc, nulls_last},
                                    1u, is_order)) {
                        return TENZZA_WIN_OK;
                    }
                } else {
                    const uint64_t hi_last = hi_span + static_cast<uint64_t>(nullable);
                    const uint32_t hi_w = BitWidthU64(hi_last);
                    const uint64_t bias = (nullable && !nulls_last) ? 1ULL : 0ULL;
                    if (!push_field(OrderField{desc ? hi + bias : lo - bias,
                                               nulls_last ? hi_last : 0ULL,
                                               static_cast<uint8_t>(k), 0u, kFieldI128Hi, desc,
                                               nulls_last},
                                    hi_w, is_order)) {
                        return TENZZA_WIN_OK;
                    }
                }
            }
            continue;
        }

        // Standard fixed <= 64-bit key.
        if (is_order && j == count && !nullable &&
            (!(r.flags & kNotIncreasing) || !(r.flags & kNotDecreasing))) {
            plan.unique_order = true;
            plan.reverse = desc != ((r.flags & kNotDecreasing) == 0u);
            continue;
        }
        const uint64_t span = hi - lo;
        if (cols[k].dtype == TENZZA_DTYPE_I64 || cols[k].dtype == TENZZA_DTYPE_U64) {
            uint64_t divisor = 0ULL;
            uint8_t base_kind = 0u, bias_kind = 0u;
            if ((r.flags & kNotMult1B) == 0u && span >= 1000000000ULL) {
                divisor = 1000000000ULL;
                base_kind = kFieldFixedDiv1B;
                bias_kind = kFieldFixedDiv1BBias1;
            } else if ((r.flags & kNotMult1M) == 0u && span >= 1000000ULL) {
                divisor = 1000000ULL;
                base_kind = kFieldFixedDiv1M;
                bias_kind = kFieldFixedDiv1MBias1;
            } else if ((r.flags & kNotMult1K) == 0u && span >= 1000ULL) {
                divisor = 1000ULL;
                base_kind = kFieldFixedDiv1K;
                bias_kind = kFieldFixedDiv1KBias1;
            }
            if (divisor != 0ULL) {
                const uint64_t qspan = span / divisor;
                const uint64_t last = qspan + static_cast<uint64_t>(nullable);
                if (last == 0ULL) continue;
                const uint32_t width = BitWidthU64(last);
                const uint8_t fkind = (nullable && !nulls_last) ? bias_kind : base_kind;
                if (!push_field(OrderField{desc ? hi : lo, nulls_last ? last : 0ULL,
                                           static_cast<uint8_t>(k), 0u, fkind, desc, nulls_last},
                                width, is_order)) {
                    return TENZZA_WIN_OK;
                }
                continue;
            }
        }
        if (span == UINT64_MAX && nullable) {
            split_any = true;
            if (!push_field(OrderField{0ULL, 0ULL, static_cast<uint8_t>(k), 0u, kFieldFixedRaw64,
                                       desc, nulls_last},
                            64u, is_order) ||
                !push_field(OrderField{0ULL, 0ULL, static_cast<uint8_t>(k), 0u, kFieldNullOnly,
                                       desc, nulls_last},
                            1u, is_order)) {
                return TENZZA_WIN_OK;
            }
            continue;
        }
        const uint64_t last = span + static_cast<uint64_t>(nullable);
        if (last == 0ULL) continue; // constant non-null
        const uint32_t width = BitWidthU64(last);
        const uint64_t bias = (nullable && !nulls_last) ? 1ULL : 0ULL;
        if (!push_field(OrderField{desc ? hi + bias : lo - bias, nulls_last ? last : 0ULL,
                                   static_cast<uint8_t>(k), 0u, kFieldFixed, desc, nulls_last},
                        width, is_order)) {
            return TENZZA_WIN_OK;
        }
    }

    if (!flush_cur()) return TENZZA_WIN_OK;

    plan.single_packed =
        !has_varchar && !split_any && (plan.pass_count == 0u || plan.pass_count == 1u);
    if (plan.single_packed) {
        plan.partition_mask = (order_bits == 64u) ? 0ULL : (UINT64_MAX << order_bits);
    }
    if (!part_has_varchar && (part_count == 0u || num_part_fields == 0u)) {
        plan.last_pass_exact_parts = true;
        plan.last_pass_part_mask = 0ULL;
    } else if (!part_has_varchar && !part_split_across_passes && num_part_fields > 0u &&
               plan.pass_count > 0u && first_part_pass == plan.pass_count - 1u &&
               !plan.passes[plan.pass_count - 1u].is_varchar) {
        plan.last_pass_exact_parts = true;
        plan.last_pass_part_mask =
            (last_pass_ord_bits >= 64u) ? 0ULL : (UINT64_MAX << last_pass_ord_bits);
    }
    plan.enabled = true;
    return TENZZA_WIN_OK;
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
        const uint64_t v =
            static_cast<uint64_t>(static_cast<const TenzzaI128 *>(col.data)[row].hi) ^
            0x8000000000000000ULL;
        return f.descending ? (f.base - v) : (v - f.base);
    }
    case kFieldI128HiRaw64: {
        if (!valid) return 0ULL;
        const uint64_t v =
            static_cast<uint64_t>(static_cast<const TenzzaI128 *>(col.data)[row].hi) ^
            0x8000000000000000ULL;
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

__global__ void EncodeActiveVarcharSliceKernel(WinDeviceCol col, uint32_t byte_off, bool descending,
                                               bool nulls_last, const uint32_t *act_row, uint64_t m,
                                               uint64_t *out_keys, uint32_t *out_idx) {
    TENZZA_WIN_GRID_STRIDE(j, m) {
        out_keys[j] = EncodeWinVarcharSlice64(col, act_row[j], byte_off, descending, nulls_last);
        out_idx[j] = static_cast<uint32_t>(j);
    }
}

__global__ void GatherU32ByIdxWinKernel(const uint32_t *src, const uint32_t *idx, uint64_t m,
                                        uint32_t *dst) {
    TENZZA_WIN_GRID_STRIDE(j, m) { dst[j] = src[idx[j]]; }
}

__global__ void ApplyRefinedPermKernel(const uint32_t *orig_pos, const uint32_t *old_row,
                                       const uint64_t *old_slice, const uint32_t *perm, uint64_t m,
                                       uint32_t *new_row, uint64_t *new_slice,
                                       uint32_t *sorted_rows_out) {
    TENZZA_WIN_GRID_STRIDE(j, m) {
        const uint32_t src_j = perm[j];
        const uint32_t row = old_row[src_j];
        new_row[j] = row;
        new_slice[j] = old_slice[src_j];
        sorted_rows_out[orig_pos[j]] = row;
    }
}

__global__ void MarkSubRunHeadsKernel(const uint32_t *runs, const uint64_t *slices, uint64_t m,
                                      uint32_t *heads) {
    TENZZA_WIN_GRID_STRIDE(j, m) {
        heads[j] = (j == 0ULL || runs[j] != runs[j - 1ULL] || slices[j] != slices[j - 1ULL])
                       ? 1u
                       : 0u;
    }
}

__global__ void MarkDirtySubRunsKernel(WinDeviceCol col, bool descending, bool nulls_last,
                                       const uint32_t *sub_runs, const uint64_t *slices,
                                       const uint32_t *rows, uint64_t m, uint8_t *dirty) {
    TENZZA_WIN_GRID_STRIDE(j, m) {
        if (j == 0ULL) continue;
        if (sub_runs[j] != sub_runs[j - 1ULL] || !HasLongVarcharSliceTag(slices[j], descending))
            continue;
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

struct ScopedPoolBuf {
    void *ptr = nullptr;
    int32_t device_id = 0;
    ScopedPoolBuf() = default;
    explicit ScopedPoolBuf(int32_t dev) : device_id(dev) {}
    ScopedPoolBuf(const ScopedPoolBuf &) = delete;
    ScopedPoolBuf &operator=(const ScopedPoolBuf &) = delete;
    void Reset() {
        if (ptr != nullptr) {
            (void)tenzza_device_free(ptr, device_id);
            ptr = nullptr;
        }
    }
    bool Alloc(size_t bytes) {
        Reset();
        const size_t req = (bytes == 0u) ? 16u : bytes;
        return tenzza_device_alloc(req, &ptr, device_id) == TENZZA_PRIM_OK && ptr != nullptr;
    }
    ~ScopedPoolBuf() { Reset(); }
};

// Resolves equal-7B-prefix VARCHAR runs stably in-place inside `sorted_rows` without ever sorting
// already-resolved rows. Uses up to 3 suffix radix refinement rounds for large dirty sets and
// local MergeSortPairs on only the remaining unresolved items. All temporary buffers come from
// DevicePool slabs (zero raw hipMalloc/hipFree stalls).
int32_t RefineVarcharEqualPrefixRuns(const WinDeviceCol &col, bool descending, bool nulls_last,
                                     const uint64_t *d_sorted_keys, uint32_t *d_sorted_rows,
                                     size_t n, void *host_scalar, int32_t device_id,
                                     hipStream_t stream) {
    ScopedPoolBuf d_orig_pos_buf(device_id), d_act_run_buf(device_id), d_act_row_buf(device_id);
    ScopedPoolBuf d_count_buf(device_id), d_p1_slab(device_id), d_dirty_buf(device_id);
    WinStreamSyncGuard guard;
    guard.Arm(stream);

    size_t scan_tmp = 0u, sel_tmp = 0u;
    if (HipFail(tenzza::runtime::prim::InclusiveSum(nullptr, scan_tmp, static_cast<const uint32_t *>(nullptr),
                                            static_cast<uint32_t *>(nullptr), n, nullptr)) ||
        HipFail(tenzza::runtime::prim::SelectFlagged(nullptr, sel_tmp, static_cast<const uint32_t *>(nullptr),
                                             static_cast<const uint8_t *>(nullptr),
                                             static_cast<uint32_t *>(nullptr),
                                             static_cast<uint64_t *>(nullptr), n, nullptr))) {
        return TENZZA_WIN_ERR_KERNEL_LAUNCH;
    }
    const size_t tmp_cap = std::max(scan_tmp, sel_tmp) + kTempHeadroomBytes;
    size_t p1_bytes = 0u;
    if (!AddRegion(p1_bytes, n, sizeof(uint32_t)) || !AddRegion(p1_bytes, n, sizeof(uint8_t)) ||
        !AddRegion(p1_bytes, n, sizeof(uint32_t)) || !AddRegion(p1_bytes, tmp_cap, 1u) ||
        !d_p1_slab.Alloc(p1_bytes) || !d_orig_pos_buf.Alloc(n * sizeof(uint32_t)) ||
        !d_count_buf.Alloc(sizeof(uint64_t))) {
        return TENZZA_WIN_ERR_DEVICE_ALLOC;
    }

    BumpAlloc p1_ba(static_cast<uint8_t *>(d_p1_slab.ptr), p1_bytes);
    auto *d_run_ids = p1_ba.Alloc<uint32_t>(n);
    auto *d_active = p1_ba.Alloc<uint8_t>(n);
    auto *d_pos_in = p1_ba.Alloc<uint32_t>(n);
    void *d_tmp = p1_ba.AllocBytes(tmp_cap);
    auto *d_orig_pos = static_cast<uint32_t *>(d_orig_pos_buf.ptr);
    auto *d_count = static_cast<uint64_t *>(d_count_buf.ptr);
    if (!d_run_ids || !d_active || !d_pos_in || !d_tmp) return TENZZA_WIN_ERR_DEVICE_ALLOC;
    const uint32_t grid = GridBlocksFor(n);

    MarkPrefixRunHeadsKernel<<<grid, kBlockThreads, 0, stream>>>(d_sorted_keys, n, d_run_ids);
    size_t run_scan = tmp_cap;
    if (HipFail(hipGetLastError()) ||
        HipFail(tenzza::runtime::prim::InclusiveSum(d_tmp, run_scan, d_run_ids, d_run_ids, n, stream))) {
        return TENZZA_WIN_ERR_KERNEL_LAUNCH;
    }
    uint32_t max_run_id = 0u;
    int32_t rc = CopyScalarToHostSync(stream, d_run_ids + (n - 1u), host_scalar, max_run_id);
    if (rc != TENZZA_WIN_OK) return rc;

    const size_t dirty_len = static_cast<size_t>(max_run_id) + 1u;
    if (!d_dirty_buf.Alloc(dirty_len) ||
        HipFail(hipMemsetAsync(d_dirty_buf.ptr, 0, dirty_len, stream))) {
        return TENZZA_WIN_ERR_DEVICE_ALLOC;
    }
    auto *d_dirty = static_cast<uint8_t *>(d_dirty_buf.ptr);
    MarkDirtyPrefixRunsKernel<<<grid, kBlockThreads, 0, stream>>>(
        col, descending, nulls_last, d_sorted_keys, d_sorted_rows, d_run_ids, n, d_dirty);
    ExpandDirtyRunFlagsKernel<<<grid, kBlockThreads, 0, stream>>>(d_run_ids, d_dirty, n, d_active,
                                                                  d_pos_in);
    size_t run_sel = tmp_cap;
    if (HipFail(hipGetLastError()) ||
        HipFail(tenzza::runtime::prim::SelectFlagged(d_tmp, run_sel, d_pos_in, d_active, d_orig_pos,
                                             d_count, n, stream))) {
        return TENZZA_WIN_ERR_KERNEL_LAUNCH;
    }
    uint64_t m64 = 0ULL;
    rc = CopyScalarToHostSync(stream, d_count, host_scalar, m64);
    if (rc != TENZZA_WIN_OK) return rc;
    size_t m = static_cast<size_t>(m64);
    if (m <= 1u) {
        guard.Disarm();
        return TENZZA_WIN_OK;
    }

    if (!d_act_run_buf.Alloc(m * sizeof(uint32_t)) || !d_act_row_buf.Alloc(m * sizeof(uint32_t))) {
        return TENZZA_WIN_ERR_DEVICE_ALLOC;
    }
    GatherActiveRunsKernel<<<GridBlocksFor(m), kBlockThreads, 0, stream>>>(
        d_orig_pos, d_run_ids, d_sorted_rows, m, static_cast<uint32_t *>(d_act_run_buf.ptr),
        static_cast<uint32_t *>(d_act_row_buf.ptr));
    if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream)))
        return TENZZA_WIN_ERR_KERNEL_LAUNCH;

    // Release O(N) slabs back to DevicePool before refinement rounds over the compact active slice M.
    d_p1_slab.Reset();
    d_dirty_buf.Reset();

    uint32_t cur_max_run = max_run_id;
    for (uint32_t round = 0u; round < kVarcharMaxSuffixRounds && m > kVarcharRefineCutoff;
         ++round) {
        const uint32_t byte_off = 7u * (round + 1u);
        size_t t64 = 0u, t32 = 0u, ts = 0u, tsel = 0u;
        const uint32_t run_bits = std::max<uint32_t>(1u, BitWidthU64(cur_max_run));
        if (HipFail(tenzza::runtime::prim::RadixSortPairsBits(
                nullptr, t64, static_cast<const uint64_t *>(nullptr),
                static_cast<uint64_t *>(nullptr), static_cast<const uint32_t *>(nullptr),
                static_cast<uint32_t *>(nullptr), m, false, 64u, nullptr)) ||
            HipFail(tenzza::runtime::prim::RadixSortPairsBits(
                nullptr, t32, static_cast<const uint32_t *>(nullptr),
                static_cast<uint32_t *>(nullptr), static_cast<const uint32_t *>(nullptr),
                static_cast<uint32_t *>(nullptr), m, false, run_bits, nullptr)) ||
            HipFail(tenzza::runtime::prim::InclusiveSum(nullptr, ts, static_cast<const uint32_t *>(nullptr),
                                                static_cast<uint32_t *>(nullptr), m, nullptr)) ||
            HipFail(tenzza::runtime::prim::SelectFlagged(
                nullptr, tsel, static_cast<const uint32_t *>(nullptr),
                static_cast<const uint8_t *>(nullptr), static_cast<uint32_t *>(nullptr),
                static_cast<uint64_t *>(nullptr), m, nullptr))) {
            return TENZZA_WIN_ERR_KERNEL_LAUNCH;
        }
        const size_t rtmp = std::max({t64, t32, ts, tsel}) + kTempHeadroomBytes;
        size_t r_bytes = 0u;
        if (!AddRegion(r_bytes, m, sizeof(uint64_t)) || !AddRegion(r_bytes, m, sizeof(uint64_t)) ||
            !AddRegion(r_bytes, m, sizeof(uint32_t)) || !AddRegion(r_bytes, m, sizeof(uint32_t)) ||
            !AddRegion(r_bytes, m, sizeof(uint32_t)) || !AddRegion(r_bytes, m, sizeof(uint32_t)) ||
            !AddRegion(r_bytes, m, sizeof(uint32_t)) || !AddRegion(r_bytes, m, sizeof(uint32_t)) ||
            !AddRegion(r_bytes, m, sizeof(uint8_t)) || !AddRegion(r_bytes, m, sizeof(uint32_t)) ||
            !AddRegion(r_bytes, rtmp, 1u)) {
            return TENZZA_WIN_ERR_DEVICE_ALLOC;
        }
        ScopedPoolBuf r_slab(device_id), d_sub_dirty(device_id);
        ScopedPoolBuf d_next_pos(device_id), d_next_run(device_id), d_next_row(device_id);
        WinStreamSyncGuard rguard;
        rguard.Arm(stream);
        if (!r_slab.Alloc(r_bytes)) return TENZZA_WIN_ERR_DEVICE_ALLOC;
        BumpAlloc rba(static_cast<uint8_t *>(r_slab.ptr), r_bytes);
        auto *d_sk_a = rba.Alloc<uint64_t>(m);
        auto *d_sk_b = rba.Alloc<uint64_t>(m);
        auto *d_idx_a = rba.Alloc<uint32_t>(m);
        auto *d_idx_b = rba.Alloc<uint32_t>(m);
        auto *d_run_mid = rba.Alloc<uint32_t>(m);
        auto *d_run_out = rba.Alloc<uint32_t>(m);
        auto *d_row_new = rba.Alloc<uint32_t>(m);
        auto *d_sub_run = rba.Alloc<uint32_t>(m);
        auto *d_sub_act = rba.Alloc<uint8_t>(m);
        auto *d_sel_idx = rba.Alloc<uint32_t>(m);
        void *d_rtmp = rba.AllocBytes(rtmp);
        if (!d_sk_a || !d_sk_b || !d_idx_a || !d_idx_b || !d_run_mid || !d_run_out || !d_row_new ||
            !d_sub_run || !d_sub_act || !d_sel_idx || !d_rtmp) {
            return TENZZA_WIN_ERR_DEVICE_ALLOC;
        }

        const uint32_t mgrid = GridBlocksFor(m);
        auto *act_run = static_cast<uint32_t *>(d_act_run_buf.ptr);
        auto *act_row = static_cast<uint32_t *>(d_act_row_buf.ptr);
        auto *orig_pos = static_cast<uint32_t *>(d_orig_pos_buf.ptr);
        EncodeActiveVarcharSliceKernel<<<mgrid, kBlockThreads, 0, stream>>>(
            col, byte_off, descending, nulls_last, act_row, m, d_sk_a, d_idx_a);
        size_t avail = rtmp;
        if (HipFail(hipGetLastError()) ||
            HipFail(tenzza::runtime::prim::RadixSortPairsBits(d_rtmp, avail, d_sk_a, d_sk_b, d_idx_a,
                                                      d_idx_b, m, false, 64u, stream))) {
            return TENZZA_WIN_ERR_KERNEL_LAUNCH;
        }
        GatherU32ByIdxWinKernel<<<mgrid, kBlockThreads, 0, stream>>>(act_run, d_idx_b, m,
                                                                     d_run_mid);
        avail = rtmp;
        if (HipFail(hipGetLastError()) ||
            HipFail(tenzza::runtime::prim::RadixSortPairsBits(d_rtmp, avail, d_run_mid, d_run_out, d_idx_b,
                                                      d_idx_a, m, false, run_bits, stream))) {
            return TENZZA_WIN_ERR_KERNEL_LAUNCH;
        }
        ApplyRefinedPermKernel<<<mgrid, kBlockThreads, 0, stream>>>(
            orig_pos, act_row, d_sk_a, d_idx_a, m, d_row_new, d_sk_b, d_sorted_rows);
        MarkSubRunHeadsKernel<<<mgrid, kBlockThreads, 0, stream>>>(d_run_out, d_sk_b, m, d_sub_run);
        avail = rtmp;
        if (HipFail(hipGetLastError()) ||
            HipFail(tenzza::runtime::prim::InclusiveSum(d_rtmp, avail, d_sub_run, d_sub_run, m, stream))) {
            return TENZZA_WIN_ERR_KERNEL_LAUNCH;
        }
        uint32_t sub_max = 0u;
        rc = CopyScalarToHostSync(stream, d_sub_run + (m - 1u), host_scalar, sub_max);
        if (rc != TENZZA_WIN_OK) return rc;
        const size_t sd_len = static_cast<size_t>(sub_max) + 1u;
        if (!d_sub_dirty.Alloc(sd_len) ||
            HipFail(hipMemsetAsync(d_sub_dirty.ptr, 0, sd_len, stream))) {
            return TENZZA_WIN_ERR_DEVICE_ALLOC;
        }
        MarkDirtySubRunsKernel<<<mgrid, kBlockThreads, 0, stream>>>(
            col, descending, nulls_last, d_sub_run, d_sk_b, d_row_new, m,
            static_cast<uint8_t *>(d_sub_dirty.ptr));
        ExpandDirtyRunFlagsKernel<<<mgrid, kBlockThreads, 0, stream>>>(
            d_sub_run, static_cast<uint8_t *>(d_sub_dirty.ptr), m, d_sub_act, d_idx_b);
        avail = rtmp;
        if (HipFail(hipGetLastError()) ||
            HipFail(tenzza::runtime::prim::SelectFlagged(d_rtmp, avail, d_idx_b, d_sub_act, d_sel_idx,
                                                 d_count, m, stream))) {
            return TENZZA_WIN_ERR_KERNEL_LAUNCH;
        }
        uint64_t next_m64 = 0ULL;
        rc = CopyScalarToHostSync(stream, d_count, host_scalar, next_m64);
        if (rc != TENZZA_WIN_OK) return rc;
        const size_t next_m = static_cast<size_t>(next_m64);
        if (next_m <= 1u) {
            rguard.Disarm();
            guard.Disarm();
            return TENZZA_WIN_OK;
        }
        if (!d_next_pos.Alloc(next_m * sizeof(uint32_t)) ||
            !d_next_run.Alloc(next_m * sizeof(uint32_t)) ||
            !d_next_row.Alloc(next_m * sizeof(uint32_t))) {
            return TENZZA_WIN_ERR_DEVICE_ALLOC;
        }
        GatherNextActiveKernel<<<GridBlocksFor(next_m), kBlockThreads, 0, stream>>>(
            d_sel_idx, orig_pos, d_sub_run, d_row_new, next_m,
            static_cast<uint32_t *>(d_next_pos.ptr), static_cast<uint32_t *>(d_next_run.ptr),
            static_cast<uint32_t *>(d_next_row.ptr));
        if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream)))
            return TENZZA_WIN_ERR_KERNEL_LAUNCH;
        rguard.Disarm();
        std::swap(d_orig_pos_buf.ptr, d_next_pos.ptr);
        std::swap(d_act_run_buf.ptr, d_next_run.ptr);
        std::swap(d_act_row_buf.ptr, d_next_row.ptr);
        m = next_m;
        cur_max_run = sub_max;
    }

    // Final exact comparison tie-break on ONLY the remaining `m` active items.
    WinVarcharTieCompare cmp{col, static_cast<uint8_t>(descending),
                             static_cast<uint8_t>(nulls_last), {0u, 0u}};
    size_t merge_tmp = 0u;
    if (HipFail(tenzza::runtime::prim::MergeSortPairs(nullptr, merge_tmp,
                                              static_cast<WinVarcharTieItem *>(nullptr),
                                              static_cast<uint32_t *>(nullptr), m, cmp, nullptr))) {
        return TENZZA_WIN_ERR_KERNEL_LAUNCH;
    }
    const size_t mtmp_cap = merge_tmp + kTempHeadroomBytes;
    size_t m_bytes = 0u;
    if (!AddRegion(m_bytes, m, sizeof(WinVarcharTieItem)) ||
        !AddRegion(m_bytes, m, sizeof(uint32_t)) || !AddRegion(m_bytes, mtmp_cap, 1u)) {
        return TENZZA_WIN_ERR_DEVICE_ALLOC;
    }
    ScopedPoolBuf m_slab(device_id);
    WinStreamSyncGuard mguard;
    mguard.Arm(stream);
    if (!m_slab.Alloc(m_bytes)) return TENZZA_WIN_ERR_DEVICE_ALLOC;
    BumpAlloc mba(static_cast<uint8_t *>(m_slab.ptr), m_bytes);
    auto *d_items = mba.Alloc<WinVarcharTieItem>(m);
    auto *d_vals = mba.Alloc<uint32_t>(m);
    void *d_mtmp = mba.AllocBytes(mtmp_cap);
    if (!d_items || !d_vals || !d_mtmp) return TENZZA_WIN_ERR_DEVICE_ALLOC;

    const uint32_t mgrid = GridBlocksFor(m);
    PackVarcharTieItemsKernel<<<mgrid, kBlockThreads, 0, stream>>>(
        static_cast<uint32_t *>(d_act_run_buf.ptr), static_cast<uint32_t *>(d_orig_pos_buf.ptr),
        static_cast<uint32_t *>(d_act_row_buf.ptr), m, d_items, d_vals);
    size_t mavail = mtmp_cap;
    if (HipFail(hipGetLastError()) ||
        HipFail(tenzza::runtime::prim::MergeSortPairs(d_mtmp, mavail, d_items, d_vals, m, cmp, stream))) {
        return TENZZA_WIN_ERR_KERNEL_LAUNCH;
    }
    ScatterVarcharTieItemsKernel<<<mgrid, kBlockThreads, 0, stream>>>(
        static_cast<uint32_t *>(d_orig_pos_buf.ptr), d_items, m, d_sorted_rows);
    if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream)))
        return TENZZA_WIN_ERR_KERNEL_LAUNCH;
    mguard.Disarm();
    guard.Disarm();
    return TENZZA_WIN_OK;
}

int32_t MultiPassSortBytes(const WindowOrderPlan &plan, size_t n, size_t &total) {
    if (plan.pass_count == 0u) return TENZZA_WIN_OK;
    bool need32 = false;
    bool need64 = false;
    uint32_t max_bits32 = 0u;
    uint32_t max_bits64 = 0u;
    for (uint32_t p = 0u; p < plan.pass_count; ++p) {
        const uint32_t b = plan.passes[p].bits;
        if (b <= 32u) {
            need32 = true;
            if (b > max_bits32) max_bits32 = b;
        } else {
            need64 = true;
            if (b > max_bits64) max_bits64 = b;
        }
    }
    size_t temp = 0u;
    if (need32) {
        size_t t32 = 0u;
        if (HipFail(tenzza::runtime::prim::RadixSortPairsBits(
                nullptr, t32, static_cast<const uint32_t *>(nullptr),
                static_cast<uint32_t *>(nullptr), static_cast<const uint32_t *>(nullptr),
                static_cast<uint32_t *>(nullptr), n, false, max_bits32, nullptr))) {
            return TENZZA_WIN_ERR_KERNEL_LAUNCH;
        }
        temp = std::max(temp, t32);
    }
    if (need64) {
        size_t t64 = 0u;
        if (HipFail(tenzza::runtime::prim::RadixSortPairsBits(
                nullptr, t64, static_cast<const uint64_t *>(nullptr),
                static_cast<uint64_t *>(nullptr), static_cast<const uint32_t *>(nullptr),
                static_cast<uint32_t *>(nullptr), n, false, max_bits64, nullptr))) {
            return TENZZA_WIN_ERR_KERNEL_LAUNCH;
        }
        temp = std::max(temp, t64);
    }
    const size_t key_elem = need64 ? sizeof(uint64_t) : sizeof(uint32_t);
    if (!AddRegion(total, 1u, sizeof(uint32_t)) ||
        !AddRegion(total, std::max<size_t>(1u, plan.pass_count), sizeof(OrderPass)) ||
        !AddRegion(total, n, sizeof(uint32_t)) ||
        !AddRegion(total, n, key_elem) || !AddRegion(total, n, key_elem) ||
        !AddRegion(total, temp + kTempHeadroomBytes, 1u)) {
        return TENZZA_WIN_ERR_DEVICE_ALLOC;
    }
    return TENZZA_WIN_OK;
}

int32_t SortWindowMultiPass(const WindowOrderPlan &plan, const WinDeviceCol *h_cols,
                            const WinDeviceCol *d_cols, size_t n, BumpAlloc ba, WindowOrder &order,
                            int32_t device_id, hipStream_t stream) {
    const uint32_t grid = GridBlocksFor(n);
    if (plan.pass_count == 0u) {
        SeedRowsOnlyKernel<<<grid, kBlockThreads, 0, stream>>>(plan.reverse, n, order.rows);
        if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
        if (order.parts || order.peers) {
            MarkPackedWindowKernel<uint32_t><<<grid, kBlockThreads, 0, stream>>>(
                nullptr, plan.partition_mask, plan.unique_order, n, order.parts, order.peers);
            if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
        }
        return TENZZA_WIN_OK;
    }

    const size_t key_elem = (plan.max_bits > 32u) ? sizeof(uint64_t) : sizeof(uint32_t);
    auto *d_tie_flag = ba.Alloc<uint32_t>(1u);
    auto *d_passes_dev = ba.Alloc<OrderPass>(plan.pass_count);
    auto *d_aux_rows = ba.Alloc<uint32_t>(n);
    void *d_k_in = ba.AllocBytes(n * key_elem);
    void *d_k_out = ba.AllocBytes(n * key_elem);
    if (!d_tie_flag || !d_passes_dev || !d_aux_rows || !d_k_in || !d_k_out || ba.cap <= ba.off) {
        return TENZZA_WIN_ERR_DEVICE_ALLOC;
    }
    void *d_rad_tmp = ba.base + ba.off;
    const size_t rad_cap = ba.cap - ba.off;

    bool any_wide_pass = false;
    for (uint32_t p = 0u; p < plan.pass_count; ++p) {
        if (!plan.passes[p].is_varchar && plan.passes[p].field_count > 2u) {
            any_wide_pass = true;
            break;
        }
    }
    if (any_wide_pass) {
        uint8_t *h_pass_stage = reinterpret_cast<uint8_t *>(order.host_scalar) + 128u;
        const size_t pbytes = static_cast<size_t>(plan.pass_count) * sizeof(OrderPass);
        std::memcpy(h_pass_stage, plan.passes, pbytes);
        if (HipFail(hipMemcpyAsync(d_passes_dev, h_pass_stage, pbytes,
                                   hipMemcpyHostToDevice, stream))) {
            return TENZZA_WIN_ERR_KERNEL_LAUNCH;
        }
    }

    // Parity targeting: land the final pass directly in `order.rows` with zero extra copy.
    uint32_t *rows_src = ((plan.pass_count & 1u) != 0u) ? d_aux_rows : order.rows;
    uint32_t *rows_dst = ((plan.pass_count & 1u) != 0u) ? order.rows : d_aux_rows;

    auto is_light_field = [&](const OrderField &f) -> bool {
        return f.kind != kFieldI128Lo && f.kind != kFieldI128LoRaw64 &&
               f.kind != kFieldI128Hi && f.kind != kFieldI128HiRaw64 &&
               h_cols[f.key].dtype != TENZZA_DTYPE_I128 && h_cols[f.key].dtype != TENZZA_DTYPE_VARCHAR;
    };
    auto launch_encode = [&](uint32_t pass_idx, const OrderPass &pass, bool seed, bool use32) -> int32_t {
        if (pass.field_count == 1u) {
            if (is_light_field(pass.fields[0])) {
                const WinFixedColLight c0 = MakeWinFixedColLight(h_cols[pass.fields[0].key]);
                if (use32) {
                    EncodeOrderPass1LightKernel<uint32_t><<<grid, kBlockThreads, 0, stream>>>(
                        c0, pass.fields[0], seed, plan.reverse, rows_src, n,
                        static_cast<uint32_t *>(d_k_in), seed ? rows_src : nullptr);
                } else {
                    EncodeOrderPass1LightKernel<uint64_t><<<grid, kBlockThreads, 0, stream>>>(
                        c0, pass.fields[0], seed, plan.reverse, rows_src, n,
                        static_cast<uint64_t *>(d_k_in), seed ? rows_src : nullptr);
                }
            } else if (use32) {
                EncodeOrderPass1Kernel<uint32_t><<<grid, kBlockThreads, 0, stream>>>(
                    d_cols, pass.fields[0], seed, plan.reverse, rows_src, n,
                    static_cast<uint32_t *>(d_k_in), seed ? rows_src : nullptr);
            } else {
                EncodeOrderPass1Kernel<uint64_t><<<grid, kBlockThreads, 0, stream>>>(
                    d_cols, pass.fields[0], seed, plan.reverse, rows_src, n,
                    static_cast<uint64_t *>(d_k_in), seed ? rows_src : nullptr);
            }
        } else if (pass.field_count == 2u) {
            if (is_light_field(pass.fields[0]) && is_light_field(pass.fields[1])) {
                const WinFixedColLight c0 = MakeWinFixedColLight(h_cols[pass.fields[0].key]);
                const WinFixedColLight c1 = MakeWinFixedColLight(h_cols[pass.fields[1].key]);
                if (use32) {
                    EncodeOrderPass2LightKernel<uint32_t><<<grid, kBlockThreads, 0, stream>>>(
                        c0, pass.fields[0], c1, pass.fields[1], seed, plan.reverse, rows_src, n,
                        static_cast<uint32_t *>(d_k_in), seed ? rows_src : nullptr);
                } else {
                    EncodeOrderPass2LightKernel<uint64_t><<<grid, kBlockThreads, 0, stream>>>(
                        c0, pass.fields[0], c1, pass.fields[1], seed, plan.reverse, rows_src, n,
                        static_cast<uint64_t *>(d_k_in), seed ? rows_src : nullptr);
                }
            } else if (use32) {
                EncodeOrderPass2Kernel<uint32_t><<<grid, kBlockThreads, 0, stream>>>(
                    d_cols, pass.fields[0], pass.fields[1], seed, plan.reverse, rows_src, n,
                    static_cast<uint32_t *>(d_k_in), seed ? rows_src : nullptr);
            } else {
                EncodeOrderPass2Kernel<uint64_t><<<grid, kBlockThreads, 0, stream>>>(
                    d_cols, pass.fields[0], pass.fields[1], seed, plan.reverse, rows_src, n,
                    static_cast<uint64_t *>(d_k_in), seed ? rows_src : nullptr);
            }
        } else {
            if (use32) {
                EncodeOrderPassNKernel<uint32_t><<<grid, kBlockThreads, 0, stream>>>(
                    d_cols, d_passes_dev + pass_idx, seed, plan.reverse, rows_src, n,
                    static_cast<uint32_t *>(d_k_in), seed ? rows_src : nullptr);
            } else {
                EncodeOrderPassNKernel<uint64_t><<<grid, kBlockThreads, 0, stream>>>(
                    d_cols, d_passes_dev + pass_idx, seed, plan.reverse, rows_src, n,
                    static_cast<uint64_t *>(d_k_in), seed ? rows_src : nullptr);
            }
        }
        return HipFail(hipGetLastError()) ? TENZZA_WIN_ERR_KERNEL_LAUNCH : TENZZA_WIN_OK;
    };

    for (uint32_t p = 0u; p < plan.pass_count; ++p) {
        const OrderPass &pass = plan.passes[p];
        const bool seed = (p == 0u);
        size_t avail = rad_cap;

        if (pass.is_varchar) {
            const WinDeviceCol &vcol = h_cols[pass.varchar_key];
            auto *kin64 = static_cast<uint64_t *>(d_k_in);
            auto *kout64 = static_cast<uint64_t *>(d_k_out);
            EncodeVarcharPassKernel<<<grid, kBlockThreads, 0, stream>>>(
                vcol, 0u, pass.varchar_desc, pass.varchar_nulls_last, seed, plan.reverse,
                rows_src, n, kin64, seed ? rows_src : nullptr);
            if (HipFail(hipGetLastError()) ||
                HipFail(tenzza::runtime::prim::RadixSortPairsBits(d_rad_tmp, avail, kin64, kout64,
                                                          rows_src, rows_dst, n, false, 64u,
                                                          stream))) {
                return TENZZA_WIN_ERR_KERNEL_LAUNCH;
            }
            if (HipFail(hipMemsetAsync(d_tie_flag, 0, sizeof(uint32_t), stream))) {
                return TENZZA_WIN_ERR_KERNEL_LAUNCH;
            }
            CheckVarcharPrefixTiesKernel<<<grid, kBlockThreads, 0, stream>>>(
                vcol, pass.varchar_desc, pass.varchar_nulls_last, kout64, rows_dst, n, d_tie_flag);
            uint32_t any_tie = 0u;
            if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
            const int32_t crc =
                CopyScalarToHostSync(stream, d_tie_flag, order.host_scalar, any_tie);
            if (crc != TENZZA_WIN_OK) return crc;
            if (any_tie != 0u) {
                const int32_t rrc = RefineVarcharEqualPrefixRuns(
                    vcol, pass.varchar_desc, pass.varchar_nulls_last, kout64, rows_dst, n,
                    order.host_scalar, device_id, stream);
                if (rrc != TENZZA_WIN_OK) return rrc;
            }
        } else if (pass.bits <= 32u) {
            auto *kin32 = static_cast<uint32_t *>(d_k_in);
            auto *kout32 = static_cast<uint32_t *>(d_k_out);
            const int32_t erc = launch_encode(p, pass, seed, true);
            if (erc != TENZZA_WIN_OK) return erc;
            if (HipFail(tenzza::runtime::prim::RadixSortPairsBits(d_rad_tmp, avail, kin32, kout32,
                                                          rows_src, rows_dst, n, false, pass.bits,
                                                          stream))) {
                return TENZZA_WIN_ERR_KERNEL_LAUNCH;
            }
        } else {
            auto *kin64 = static_cast<uint64_t *>(d_k_in);
            auto *kout64 = static_cast<uint64_t *>(d_k_out);
            const int32_t erc = launch_encode(p, pass, seed, false);
            if (erc != TENZZA_WIN_OK) return erc;
            if (HipFail(tenzza::runtime::prim::RadixSortPairsBits(d_rad_tmp, avail, kin64, kout64,
                                                          rows_src, rows_dst, n, false, pass.bits,
                                                          stream))) {
                return TENZZA_WIN_ERR_KERNEL_LAUNCH;
            }
        }
        std::swap(rows_src, rows_dst);
    }

    const OrderPass &last_pass = plan.passes[plan.pass_count - 1u];
    if (plan.single_packed && (order.parts || order.peers)) {
        if (last_pass.bits <= 32u) {
            MarkPackedWindowKernel<uint32_t><<<grid, kBlockThreads, 0, stream>>>(
                static_cast<const uint32_t *>(d_k_out), plan.partition_mask, plan.unique_order, n,
                order.parts, order.peers);
        } else {
            MarkPackedWindowKernel<uint64_t><<<grid, kBlockThreads, 0, stream>>>(
                static_cast<const uint64_t *>(d_k_out), plan.partition_mask, plan.unique_order, n,
                order.parts, order.peers);
        }
        return HipFail(hipGetLastError()) ? TENZZA_WIN_ERR_KERNEL_LAUNCH : TENZZA_WIN_OK;
    }
    if (!plan.single_packed && plan.last_pass_exact_parts && order.parts != nullptr) {
        if (plan.last_pass_part_mask == 0ULL) {
            if (HipFail(hipMemsetAsync(order.parts, 0, n * sizeof(uint32_t), stream))) {
                return TENZZA_WIN_ERR_KERNEL_LAUNCH;
            }
        } else if (last_pass.bits <= 32u) {
            MarkPackedWindowKernel<uint32_t><<<grid, kBlockThreads, 0, stream>>>(
                static_cast<const uint32_t *>(d_k_out), plan.last_pass_part_mask, false, n,
                order.parts, nullptr);
        } else {
            MarkPackedWindowKernel<uint64_t><<<grid, kBlockThreads, 0, stream>>>(
                static_cast<const uint64_t *>(d_k_out), plan.last_pass_part_mask, false, n,
                order.parts, nullptr);
        }
        return HipFail(hipGetLastError()) ? TENZZA_WIN_ERR_KERNEL_LAUNCH : TENZZA_WIN_OK;
    }
    return TENZZA_WIN_OK;
}

} // namespace

int32_t WindowOrder::Build(const TenzzaTableDesc *input, const TenzzaWindowSpec *spec,
                           const WinDeviceCol *keys, int32_t device_id, bool need_peers,
                           bool map_peer_parts, size_t workspace_bytes, bool global_dense) {
    const size_t n = static_cast<size_t>(input->row_count);
    const uint32_t count = spec->num_partition_keys + spec->num_order_keys;
    uint32_t flags[kMaxWindowSortKeys]{};
    for (uint32_t i = 0u; i < spec->num_order_keys; ++i)
        flags[spec->num_partition_keys + i] = spec->order_flags[i];
    WindowOrderPlan plan{};
    int32_t rc = PlanWindowOrder(keys, flags, spec->num_partition_keys, count, n, device_id, plan);
    if (rc != TENZZA_WIN_OK) return rc;
    // Global dense ranks are the inclusive peer IDs. They need neither
    // partition IDs nor run-start tables. A strict order needs no peer scan.
    if (global_dense && (spec->num_partition_keys || !need_peers || map_peer_parts))
        return TENZZA_WIN_ERR_INVALID_ARG;
    const bool peer_ids =
        need_peers && !(global_dense && plan.enabled && plan.single_packed && plan.unique_order);
    bool external = false;
    if (!plan.enabled && count) {
        rc = TryPreSortViaSortV2(input, spec, n, device_id, presorted, external);
        if (rc != TENZZA_WIN_OK) return rc;
    }
    const bool merge = count && !external && !plan.enabled;
    size_t sort_bytes = 0u, scan_bytes = 0u, prefix = 0u;
    if (plan.enabled) {
        rc = MultiPassSortBytes(plan, n, sort_bytes);
        if (rc != TENZZA_WIN_OK) return rc;
    } else if (merge) {
        size_t temp = 0u;
        if (HipFail(tenzza::runtime::prim::MergeSortPairs(nullptr, temp, static_cast<uint32_t *>(nullptr),
                                                  static_cast<uint32_t *>(nullptr), n,
                                                  WinRowCompare{nullptr, nullptr, count}, nullptr)))
            return TENZZA_WIN_ERR_KERNEL_LAUNCH;
        if (!AddRegion(sort_bytes, n, sizeof(uint32_t)) ||
            !AddRegion(sort_bytes, temp + kTempHeadroomBytes, 1u))
            return TENZZA_WIN_ERR_DEVICE_ALLOC;
    }
    if (count && (!global_dense || peer_ids) &&
        HipFail(tenzza::runtime::prim::InclusiveSum(nullptr, scan_bytes,
                                            static_cast<uint32_t *>(nullptr),
                                            static_cast<uint32_t *>(nullptr), n, nullptr)))
        return TENZZA_WIN_ERR_KERNEL_LAUNCH;
    if ((count && !AddRegion(prefix, count, sizeof(WinDeviceCol))) ||
        (merge && !AddRegion(prefix, count, sizeof(uint32_t))) ||
        (!external && !AddRegion(prefix, n, sizeof(uint32_t))))
        return TENZZA_WIN_ERR_DEVICE_ALLOC;
    size_t maps = 0u;
    if ((!global_dense && !AddRegion(maps, n, sizeof(uint32_t))) ||
        (peer_ids && !AddRegion(maps, n, sizeof(uint32_t))))
        return TENZZA_WIN_ERR_DEVICE_ALLOC;
    size_t scans = maps;
    if (!AddRegion(scans, scan_bytes + kTempHeadroomBytes, 1u) ||
        (!global_dense && !AddRegion(maps, n + 1u, sizeof(uint32_t))) ||
        (need_peers && !global_dense && !AddRegion(maps, n + 1u, sizeof(uint32_t))) ||
        (map_peer_parts && !AddRegion(maps, n, sizeof(uint32_t))) ||
        !AddRegion(maps, workspace_bytes, 1u))
        return TENZZA_WIN_ERR_DEVICE_ALLOC;

    // The sort, the inclusive scans, and the frame evaluator run sequentially
    // on one stream. Only row IDs and key metadata survive the sort.
    size_t need = prefix;
    if (!AddRegion(need, std::max({sort_bytes, scans, maps}), 1u))
        return TENZZA_WIN_ERR_DEVICE_ALLOC;
    const size_t flag_offset = AlignUp(count * sizeof(WinDeviceCol));
    const size_t scalar_offset = flag_offset + AlignUp(sizeof(flags));
    DefaultStreamFence fence;
    lease = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(need), need, device_id);
    if (!lease || !lease.Ensure(need, scalar_offset + 128u + AlignUp(kMaxOrderPasses * sizeof(OrderPass)), device_id))
        return TENZZA_WIN_ERR_DEVICE_ALLOC;
    hipStream_t stream = lease.stream();
    if (!fence.Wait(stream)) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
    host_scalar = lease.h_meta() + scalar_offset;
    BumpAlloc ba(lease.d_base(), need);
    auto *d_keys = count ? ba.Alloc<WinDeviceCol>(count) : nullptr;
    auto *d_flags = merge ? ba.Alloc<uint32_t>(count) : nullptr;
    rows = external ? static_cast<uint32_t *>(presorted.ptr) : ba.Alloc<uint32_t>(n);
    if ((count && !d_keys) || (merge && !d_flags) || !rows) return TENZZA_WIN_ERR_DEVICE_ALLOC;
    this->d_keys = d_keys;
    this->num_part_keys = spec->num_partition_keys;
    BumpAlloc sort = ba;
    parts = global_dense ? nullptr : ba.Alloc<uint32_t>(n);
    peers = peer_ids ? ba.Alloc<uint32_t>(n) : nullptr;
    void *scan_tmp = ba.base + ba.off;
    const size_t scan_capacity = ba.cap - ba.off;
    part_starts = global_dense ? nullptr : ba.Alloc<uint32_t>(n + 1u);
    peer_starts = need_peers && !global_dense ? ba.Alloc<uint32_t>(n + 1u) : nullptr;
    peer_parts = map_peer_parts ? ba.Alloc<uint32_t>(n) : nullptr;
    workspace = static_cast<uint8_t *>(ba.AllocBytes(workspace_bytes));
    if ((!global_dense && (!parts || !part_starts || (need_peers && !peer_starts))) ||
        (peer_ids && !peers) || (map_peer_parts && !peer_parts) || !workspace)
        return TENZZA_WIN_ERR_DEVICE_ALLOC;

    if (count) {
        std::memcpy(lease.h_meta(), keys, count * sizeof(WinDeviceCol));
        if (HipFail(hipMemcpyAsync(d_keys, lease.h_meta(), count * sizeof(WinDeviceCol),
                                   hipMemcpyHostToDevice, stream)))
            return TENZZA_WIN_ERR_KERNEL_LAUNCH;
    }
    const uint32_t grid = GridBlocksFor(n);
    if (plan.enabled) {
        rc = SortWindowMultiPass(plan, keys, d_keys, n, sort, *this, device_id, stream);
        if (rc != TENZZA_WIN_OK) return rc;
        if (!plan.single_packed && count) {
            if (plan.last_pass_exact_parts) {
                if (peers != nullptr) {
                    if (spec->num_order_keys == 1u &&
                        keys[spec->num_partition_keys].dtype != TENZZA_DTYPE_VARCHAR &&
                        keys[spec->num_partition_keys].dtype != TENZZA_DTYPE_I128) {
                        const WinFixedColLight ord0 =
                            MakeWinFixedColLight(keys[spec->num_partition_keys]);
                        MarkPeerBoundariesLight1Kernel<<<grid, kBlockThreads, 0, stream>>>(
                            rows, ord0, n, parts, peers);
                    } else {
                        MarkPeerBoundariesGivenPartsKernel<<<grid, kBlockThreads, 0, stream>>>(
                            rows, d_keys, spec->num_partition_keys, spec->num_order_keys, n, parts,
                            peers);
                    }
                    if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
                }
            } else {
                MarkWinBoundariesKernel<<<grid, kBlockThreads, 0, stream>>>(
                    rows, d_keys, spec->num_partition_keys, spec->num_order_keys, n, parts, peers);
                if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
            }
        }
    } else {
        if (!external) {
            LaunchFillArangeU32(stream, grid, rows, n);
            if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
        }
        if (merge) {
            std::memcpy(lease.h_meta() + flag_offset, flags, count * sizeof(uint32_t));
            if (HipFail(hipMemcpyAsync(d_flags, lease.h_meta() + flag_offset,
                                       count * sizeof(uint32_t), hipMemcpyHostToDevice, stream)))
                return TENZZA_WIN_ERR_KERNEL_LAUNCH;
            auto *aux = sort.Alloc<uint32_t>(n);
            if (!aux || sort.cap <= sort.off) return TENZZA_WIN_ERR_DEVICE_ALLOC;
            size_t temp = sort.cap - sort.off;
            if (HipFail(tenzza::runtime::prim::MergeSortPairs(sort.base + sort.off, temp, rows, aux, n,
                                                       WinRowCompare{d_keys, d_flags, count},
                                                       stream)))
                return TENZZA_WIN_ERR_KERNEL_LAUNCH;
        }
        if (count) {
            MarkWinBoundariesKernel<<<grid, kBlockThreads, 0, stream>>>(
                rows, d_keys, spec->num_partition_keys, spec->num_order_keys, n, parts, peers);
            if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
        }
    }
    const bool parts_all_zero =
        (parts != nullptr && count > 0u) &&
        (spec->num_partition_keys == 0u ||
         (plan.enabled && plan.single_packed && plan.partition_mask == 0ULL) ||
         (plan.enabled && !plan.single_packed && plan.last_pass_exact_parts &&
          plan.last_pass_part_mask == 0ULL));
    for (uint32_t *ids : {parts, peers}) {
        if (!ids) continue;
        if (ids == parts && parts_all_zero) continue;
        size_t temp = scan_capacity;
        if (count) {
            if (HipFail(tenzza::runtime::prim::InclusiveSum(scan_tmp, temp, ids, ids, n, stream)))
                return TENZZA_WIN_ERR_KERNEL_LAUNCH;
        } else if (HipFail(hipMemsetAsync(ids, 0, n * sizeof(uint32_t), stream))) {
            return TENZZA_WIN_ERR_KERNEL_LAUNCH;
        }
    }
    if (global_dense) return TENZZA_WIN_OK;
    IndexWindowRunsKernel<<<grid, kBlockThreads, 0, stream>>>(parts, peers, n, part_starts,
                                                              peer_starts, peer_parts);
    if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
    if (map_peer_parts) {
        uint32_t last = 0u;
        rc = CopyScalarToHostSync(stream, peers + n - 1u, host_scalar, last);
        if (rc != TENZZA_WIN_OK) return rc;
        peer_count = static_cast<uint64_t>(last) + 1ULL;
    }
    return TENZZA_WIN_OK;
}

} // namespace tenzza::window::ext
