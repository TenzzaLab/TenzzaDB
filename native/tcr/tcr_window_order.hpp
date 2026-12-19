// SPDX-License-Identifier: Apache-2.0
// Included by tcr_window_bounded.hip after its arena, descriptor and sort helpers.
#pragma once

namespace tqex_tcr_win_ext {
namespace {

// Width is limited by the bits actually needed, not the physical column widths.
constexpr uint32_t kPackedFields = kMaxWindowSortKeys;
constexpr uint32_t kNullSeen = 1u;
constexpr uint32_t kNotIncreasing = 2u;
constexpr uint32_t kNotDecreasing = 4u;

struct OrderRange {
    unsigned long long inverted_min;
    unsigned long long max_key;
    uint32_t flags;
};

struct OrderField {
    uint64_t base;
    uint64_t null_code;
    uint8_t key;
    uint8_t shift;
    bool descending;
};

struct PackedOrder {
    OrderField fields[kPackedFields];
    uint64_t partition_mask;
    uint32_t field_count;
    uint32_t bits;
    bool unique_order;
    bool reverse;
    bool enabled;
};

__device__ __forceinline__ void WindowRangeBlock(const WinDeviceCol &col, uint64_t n,
                                                  bool check_order, OrderRange *range) {
    uint64_t inverted_min = 0, max_key = 0;
    uint32_t flags = 0;
    TQEX_WIN_GRID_STRIDE(i, n) {
        if (!WinColRowValid(col, i)) {
            flags |= kNullSeen;
            continue;
        }
        const uint64_t key = EncodeWinColOrderU64(col, i);
        if (~key > inverted_min) inverted_min = ~key;
        if (key > max_key) max_key = key;
        if (check_order && i && WinColRowValid(col, i - 1)) {
            const uint64_t prev = EncodeWinColOrderU64(col, i - 1);
            if (key <= prev) flags |= kNotIncreasing;
            if (key >= prev) flags |= kNotDecreasing;
        }
    }

    __shared__ uint64_t lows[kBlockThreads], highs[kBlockThreads];
    __shared__ uint32_t tags[kBlockThreads];
    const uint32_t t = threadIdx.x;
    lows[t] = inverted_min;
    highs[t] = max_key;
    tags[t] = flags;
    __syncthreads();
    for (uint32_t step = kBlockThreads / 2u; step; step >>= 1u) {
        if (t < step) {
            if (lows[t + step] > lows[t]) lows[t] = lows[t + step];
            if (highs[t + step] > highs[t]) highs[t] = highs[t + step];
            tags[t] |= tags[t + step];
        }
        __syncthreads();
    }
    if (t == 0) {
        atomicMax(&range->inverted_min, static_cast<unsigned long long>(lows[0]));
        atomicMax(&range->max_key, static_cast<unsigned long long>(highs[0]));
        atomicOr(&range->flags, tags[0]);
    }
}

__global__ void WindowRangeKernel(WinDeviceCol col, uint64_t n, bool check_order,
                                   OrderRange *range) {
    WindowRangeBlock(col, n, check_order, range);
}

__global__ void WindowColumnRangesKernel(const WinDeviceCol *cols, uint64_t n, bool has_order,
                                          OrderRange *ranges) {
    const uint32_t k = blockIdx.y;
    WindowRangeBlock(cols[k], n, has_order && k + 1u == gridDim.y, ranges + k);
}

// A strictly monotone final ORDER key is an exact tie breaker. Seed the stable
// radix pass in its order. Equal adjacent values disallow this shortcut.
int32_t PlanPackedOrder(const WinDeviceCol *cols, const uint32_t *flags, uint32_t part_count,
                        uint32_t count, uint64_t n, int32_t device_id, PackedOrder &plan) {
    if (!count || count > kPackedFields || n < 8u * kBlockThreads) return TQEX_TCR_RA_OK;
    for (uint32_t k = 0; k < count; ++k) {
        if (cols[k].dtype == TQEX_TCR_VARCHAR || cols[k].dtype == TQEX_TCR_I128)
            return TQEX_TCR_RA_OK;
    }
    const size_t bytes = count * sizeof(OrderRange);
    // Pass one or two columns by value. Larger tuples share one descriptor
    // transfer and one 2D launch, without serial kernel launches per column.
    const size_t col_bytes = count > 2u ? count * sizeof(WinDeviceCol) : 0;
    const size_t scratch = AlignUp(bytes) + col_bytes;
    DefaultStreamFence fence;
    auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::FAST, scratch,
                                                   device_id);
    if (!sc || !sc.Ensure(scratch, scratch, device_id)) return TQEX_TCR_RA_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    auto *d_ranges = reinterpret_cast<OrderRange *>(sc.d_base());
    if (!fence.Wait(stream) || HipFail(hipMemsetAsync(d_ranges, 0, bytes, stream)))
        return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
    const uint32_t blocks = std::min(GridBlocksFor(n), 2048u);
    if (col_bytes) {
        auto *d_cols = reinterpret_cast<WinDeviceCol *>(sc.d_base() + AlignUp(bytes));
        auto *h_cols = sc.h_meta() + AlignUp(bytes);
        std::memcpy(h_cols, cols, col_bytes);
        if (HipFail(hipMemcpyAsync(d_cols, h_cols, col_bytes, hipMemcpyHostToDevice, stream)))
            return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
        WindowColumnRangesKernel<<<dim3(blocks, count), kBlockThreads, 0, stream>>>(
            d_cols, n, count > part_count, d_ranges);
        if (HipFail(hipGetLastError())) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
    } else {
        for (uint32_t k = 0; k < count; ++k) {
            WindowRangeKernel<<<blocks, kBlockThreads, 0, stream>>>(
                cols[k], n, k >= part_count && k + 1 == count, d_ranges + k);
            if (HipFail(hipGetLastError())) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
        }
    }
    if (HipFail(hipMemcpyAsync(sc.h_meta(), d_ranges, bytes, hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
    const auto *ranges = reinterpret_cast<const OrderRange *>(sc.h_meta());
    uint32_t order_bits = 0;
    for (uint32_t j = count; j > 0; --j) {
        const uint32_t k = j - 1;
        const auto &r = ranges[k];
        const uint64_t lo = ~r.inverted_min, hi = r.max_key;
        if (lo > hi) continue;  // all null
        const bool nullable = (r.flags & kNullSeen) != 0;
        const bool desc = (flags[k] & TQEX_TCR_ORDER_DESC) != 0;
        if (k >= part_count && j == count && !nullable &&
            (!(r.flags & kNotIncreasing) || !(r.flags & kNotDecreasing))) {
            plan.unique_order = true;
            plan.reverse = desc != ((r.flags & kNotDecreasing) == 0);
            continue;
        }
        const uint64_t span = hi - lo;
        if (span == UINT64_MAX && nullable) return TQEX_TCR_RA_OK;
        const uint64_t last = span + static_cast<uint64_t>(nullable);
        if (!last) continue;  // constant non-null
        uint32_t width = 0;
        for (uint64_t v = last; v; v >>= 1u) ++width;
        if (width > 64u - plan.bits) return TQEX_TCR_RA_OK;
        const bool nulls_last = (flags[k] & TQEX_TCR_ORDER_NULLS_LAST) != 0;
        const uint64_t bias = (nullable && !nulls_last) ? 1u : 0u;
        // All differences are unsigned. The base may wrap at either endpoint,
        // but the checked encoded range [0,last] cannot wrap.
        plan.fields[plan.field_count++] =
            OrderField{desc ? hi + bias : lo - bias, nulls_last ? last : 0u,
                       static_cast<uint8_t>(k), static_cast<uint8_t>(plan.bits), desc};
        plan.bits += width;
        if (k >= part_count) order_bits += width;
    }
    plan.partition_mask = order_bits == 64u ? 0u : (UINT64_MAX << order_bits);
    plan.enabled = true;
    return TQEX_TCR_RA_OK;
}

template <typename Key>
__global__ void EncodeWindowOrderKernel(const WinDeviceCol *cols, PackedOrder plan,
                                        uint64_t n, Key *out, uint32_t *rows) {
    TQEX_WIN_GRID_STRIDE(i, n) {
        const uint32_t row = static_cast<uint32_t>(plan.reverse ? n - i - 1 : i);
        uint64_t encoded = 0;
        for (uint32_t k = 0; k < plan.field_count; ++k) {
            const auto &f = plan.fields[k];
            const auto &col = cols[f.key];
            uint64_t code = f.null_code;
            if (WinColRowValid(col, row)) {
                const uint64_t v = EncodeWinColOrderU64(col, row);
                code = f.descending ? f.base - v : v - f.base;
            }
            encoded |= code << f.shift;
        }
        rows[i] = row;
        if (out) out[i] = static_cast<Key>(encoded);
    }
}

template <typename Key>
__global__ void MarkPackedWindowKernel(const Key *keys, uint64_t partition_mask,
                                       bool unique_order, uint64_t n,
                                       uint32_t *parts, uint32_t *peers) {
    TQEX_WIN_GRID_STRIDE(i, n) {
        const uint64_t diff = (i && keys) ? static_cast<uint64_t>(keys[i] ^ keys[i - 1]) : 0;
        if (parts) parts[i] = (diff & partition_mask) != 0;
        if (peers) peers[i] = i && (unique_order || diff != 0);
    }
}

// Only run heads write starts. One extra terminal start gives the exclusive
// end of every run, including a singleton at the last position.
__global__ void IndexWindowRunsKernel(const uint32_t *parts, const uint32_t *peers,
                                      uint64_t n, uint32_t *part_starts, uint32_t *peer_starts,
                                      uint32_t *peer_parts) {
    TQEX_WIN_GRID_STRIDE(i, n) {
        const uint32_t part = parts[i];
        if (!i || parts[i - 1] != part) part_starts[part] = static_cast<uint32_t>(i);
        if (i + 1 == n) part_starts[part + 1u] = static_cast<uint32_t>(n);
        if (peers) {
            const uint32_t peer = peers[i];
            if (!i || peers[i - 1] != peer) {
                peer_starts[peer] = static_cast<uint32_t>(i);
                if (peer_parts) peer_parts[peer] = part;
            }
            if (i + 1 == n) peer_starts[peer + 1u] = static_cast<uint32_t>(n);
        }
    }
}

template <typename Key>
int32_t PackedSortBytes(size_t n, unsigned bits, size_t &total) {
    if (!bits) return TQEX_TCR_RA_OK;
    size_t temp = 0;
    if (HipFail(tqex_tcr_prim::RadixSortPairsBits(
            nullptr, temp, static_cast<const Key *>(nullptr), static_cast<Key *>(nullptr),
            static_cast<const uint32_t *>(nullptr), static_cast<uint32_t *>(nullptr), n,
            false, bits, nullptr))) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
    if (!AddRegion(total, n, sizeof(uint32_t)) || !AddRegion(total, n, sizeof(Key)) ||
        !AddRegion(total, n, sizeof(Key)) || !AddRegion(total, temp + kTempHeadroomBytes, 1u))
        return TQEX_TCR_RA_ERR_DEVICE_ALLOC;
    return TQEX_TCR_RA_OK;
}

template <typename Key>
int32_t SortPackedWindow(const PackedOrder &plan, const WinDeviceCol *cols, size_t n,
                         BumpAlloc ba, WindowOrder &order, hipStream_t stream) {
    const auto grid = GridBlocksFor(n);
    Key *out = nullptr;
    if (plan.bits) {
        auto *ids = ba.Alloc<uint32_t>(n);
        auto *in = ba.Alloc<Key>(n);
        // Heads (at most 2 x n x uint32_t) overlay ids and in only after sort.
        out = ba.Alloc<Key>(n);
        if (!ids || !in || !out || ba.cap <= ba.off) return TQEX_TCR_RA_ERR_DEVICE_ALLOC;
        EncodeWindowOrderKernel<Key><<<grid, kBlockThreads, 0, stream>>>(cols, plan, n, in, ids);
        size_t available = ba.cap - ba.off;
        if (HipFail(hipGetLastError()) ||
            HipFail(tqex_tcr_prim::RadixSortPairsBits(ba.base + ba.off, available, in, out,
                                                        ids, order.rows, n, false, plan.bits,
                                                        stream))) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
    } else {
        EncodeWindowOrderKernel<Key><<<grid, kBlockThreads, 0, stream>>>(
            cols, plan, n, nullptr, order.rows);
        if (HipFail(hipGetLastError())) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
    }
    if (!order.parts && !order.peers) return TQEX_TCR_RA_OK;
    MarkPackedWindowKernel<Key><<<grid, kBlockThreads, 0, stream>>>(
        out, plan.partition_mask, plan.unique_order, n, order.parts, order.peers);
    return HipFail(hipGetLastError()) ? TQEX_TCR_RA_ERR_KERNEL_LAUNCH : TQEX_TCR_RA_OK;
}

} // namespace

int32_t WindowOrder::Build(const TqexTcrTableDesc *input, const TqexTcrWindowSpec *spec,
                           const WinDeviceCol *keys, int32_t device_id, bool need_peers,
                           bool map_peer_parts, size_t workspace_bytes, bool global_dense) {
    const size_t n = static_cast<size_t>(input->row_count);
    const uint32_t count = spec->num_partition_keys + spec->num_order_keys;
    uint32_t flags[kMaxWindowSortKeys]{};
    for (uint32_t i = 0; i < spec->num_order_keys; ++i)
        flags[spec->num_partition_keys + i] = spec->order_flags[i];
    PackedOrder plan{};
    int32_t rc = PlanPackedOrder(keys, flags, spec->num_partition_keys, count, n, device_id, plan);
    if (rc != TQEX_TCR_RA_OK) return rc;
    // Global dense ranks are the inclusive peer IDs. They need neither
    // partition IDs nor run-start tables. A strict order needs no peer scan.
    if (global_dense && (spec->num_partition_keys || !need_peers || map_peer_parts))
        return TQEX_TCR_RA_ERR_INVALID_ARG;
    const bool peer_ids = need_peers && !(global_dense && plan.enabled && plan.unique_order);
    bool external = false;
    // Both the range reduction and the general sorter release their lease
    // before acquiring the evaluation arena.
    if (!plan.enabled && count) {
        rc = TryPreSortViaSortV2(input, spec, n, device_id, presorted, external);
        if (rc != TQEX_TCR_RA_OK) return rc;
    }
    const bool merge = count && !external && !plan.enabled;
    size_t sort_bytes = 0, scan_bytes = 0, prefix = 0;
    if (plan.enabled) {
        rc = plan.bits <= 32u ? PackedSortBytes<uint32_t>(n, plan.bits, sort_bytes)
                              : PackedSortBytes<uint64_t>(n, plan.bits, sort_bytes);
        if (rc != TQEX_TCR_RA_OK) return rc;
    } else if (merge) {
        size_t temp = 0;
        if (HipFail(tqex_tcr_prim::MergeSortPairs(nullptr, temp, static_cast<uint32_t *>(nullptr),
                                                  static_cast<uint32_t *>(nullptr), n,
                                                  WinRowCompare{nullptr, nullptr, count}, nullptr)))
            return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
        if (!AddRegion(sort_bytes, n, sizeof(uint32_t)) ||
            !AddRegion(sort_bytes, temp + kTempHeadroomBytes, 1u))
            return TQEX_TCR_RA_ERR_DEVICE_ALLOC;
    }
    if (count && (!global_dense || peer_ids) && HipFail(tqex_tcr_prim::InclusiveSum(nullptr, scan_bytes,
                                                     static_cast<uint32_t *>(nullptr),
                                                     static_cast<uint32_t *>(nullptr), n, nullptr)))
        return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
    if ((count && !AddRegion(prefix, count, sizeof(WinDeviceCol))) ||
        (merge && !AddRegion(prefix, count, sizeof(uint32_t))) ||
        (!external && !AddRegion(prefix, n, sizeof(uint32_t))))
        return TQEX_TCR_RA_ERR_DEVICE_ALLOC;
    size_t maps = 0;
    if ((!global_dense && !AddRegion(maps, n, sizeof(uint32_t))) ||
        (peer_ids && !AddRegion(maps, n, sizeof(uint32_t))))
        return TQEX_TCR_RA_ERR_DEVICE_ALLOC;
    size_t scans = maps;
    if (!AddRegion(scans, scan_bytes + kTempHeadroomBytes, 1u) ||
        (!global_dense && !AddRegion(maps, n + 1u, sizeof(uint32_t))) ||
        (need_peers && !global_dense && !AddRegion(maps, n + 1u, sizeof(uint32_t))) ||
        (map_peer_parts && !AddRegion(maps, n, sizeof(uint32_t))) ||
        !AddRegion(maps, workspace_bytes, 1u)) return TQEX_TCR_RA_ERR_DEVICE_ALLOC;

    // The sort, the inclusive scans, and the frame evaluator run sequentially
    // on one stream. Only row IDs and key metadata survive the sort.
    size_t need = prefix;
    if (!AddRegion(need, std::max({sort_bytes, scans, maps}), 1u))
        return TQEX_TCR_RA_ERR_DEVICE_ALLOC;
    const size_t flag_offset = AlignUp(count * sizeof(WinDeviceCol));
    const size_t scalar_offset = flag_offset + AlignUp(sizeof(flags));
    DefaultStreamFence fence;
    lease = tqex_arena_pool::ArenaPool().Acquire(LaneForBytes(need), need, device_id);
    if (!lease || !lease.Ensure(need, scalar_offset + 128u, device_id))
        return TQEX_TCR_RA_ERR_DEVICE_ALLOC;
    hipStream_t stream = lease.stream();
    if (!fence.Wait(stream)) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
    host_scalar = lease.h_meta() + scalar_offset;
    BumpAlloc ba(lease.d_base(), need);
    auto *d_keys = count ? ba.Alloc<WinDeviceCol>(count) : nullptr;
    auto *d_flags = merge ? ba.Alloc<uint32_t>(count) : nullptr;
    rows = external ? static_cast<uint32_t *>(presorted.ptr) : ba.Alloc<uint32_t>(n);
    if ((count && !d_keys) || (merge && !d_flags) || !rows) return TQEX_TCR_RA_ERR_DEVICE_ALLOC;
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
        return TQEX_TCR_RA_ERR_DEVICE_ALLOC;

    if (count) {
        std::memcpy(lease.h_meta(), keys, count * sizeof(WinDeviceCol));
        if (HipFail(hipMemcpyAsync(d_keys, lease.h_meta(), count * sizeof(WinDeviceCol),
                                   hipMemcpyHostToDevice, stream))) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
    }
    const uint32_t grid = GridBlocksFor(n);
    if (plan.enabled) {
        rc = plan.bits <= 32u ? SortPackedWindow<uint32_t>(plan, d_keys, n, sort, *this, stream)
                              : SortPackedWindow<uint64_t>(plan, d_keys, n, sort, *this, stream);
        if (rc != TQEX_TCR_RA_OK) return rc;
    } else {
        if (!external) {
            FillArangeU32Kernel<<<grid, kBlockThreads, 0, stream>>>(rows, n);
            if (HipFail(hipGetLastError())) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
        }
        if (merge) {
            std::memcpy(lease.h_meta() + flag_offset, flags, count * sizeof(uint32_t));
            if (HipFail(hipMemcpyAsync(d_flags, lease.h_meta() + flag_offset,
                                       count * sizeof(uint32_t), hipMemcpyHostToDevice, stream)))
                return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
            auto *aux = sort.Alloc<uint32_t>(n);
            if (!aux || sort.cap <= sort.off) return TQEX_TCR_RA_ERR_DEVICE_ALLOC;
            size_t temp = sort.cap - sort.off;
            if (HipFail(tqex_tcr_prim::MergeSortPairs(sort.base + sort.off, temp, rows, aux, n,
                                                       WinRowCompare{d_keys, d_flags, count}, stream)))
                return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
        }
        if (count) {
            MarkWinBoundariesKernel<<<grid, kBlockThreads, 0, stream>>>(
                rows, d_keys, spec->num_partition_keys, spec->num_order_keys, n, parts, peers);
            if (HipFail(hipGetLastError())) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
        }
    }
    for (uint32_t *ids : {parts, peers}) {
        if (!ids) continue;
        size_t temp = scan_capacity;
        if (count) {
            if (HipFail(tqex_tcr_prim::InclusiveSum(scan_tmp, temp, ids, ids, n, stream)))
                return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
        } else if (HipFail(hipMemsetAsync(ids, 0, n * sizeof(uint32_t), stream))) {
            return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
        }
    }
    if (global_dense) return TQEX_TCR_RA_OK;
    IndexWindowRunsKernel<<<grid, kBlockThreads, 0, stream>>>(
        parts, peers, n, part_starts, peer_starts, peer_parts);
    if (HipFail(hipGetLastError())) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
    if (map_peer_parts) {
        uint32_t last = 0;
        rc = CopyScalarToHostSync(stream, peers + n - 1u, host_scalar, last);
        if (rc != TQEX_TCR_RA_OK) return rc;
        peer_count = static_cast<uint64_t>(last) + 1;
    }
    return TQEX_TCR_RA_OK;
}

} // namespace tqex_tcr_win_ext
