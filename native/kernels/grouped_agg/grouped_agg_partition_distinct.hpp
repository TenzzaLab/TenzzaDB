// SPDX-License-Identifier: Apache-2.0
// Exact cardinalities with a bounded table, including more than 16 bits of group ID.
#pragma once
#include "kernels/grouped_agg/grouped_agg_internal.hpp"
#include "runtime/tcr_workspace_policy.hpp"

namespace tqex_gagg {
namespace {

// Publish one complete slot with CAS. For wide values the low word identifies
// an immutable source row. No thread waits for another thread to write a value.
// Equality always checks both the group and the canonical value.
template <bool PackValue>
__global__ void DistinctPartitionKernel(GaggDeviceCol col, const uint64_t *global_filter,
                                        const uint64_t *local_filter, const uint32_t *row_ids,
                                        const uint32_t *gids, uint64_t n, uint32_t groups,
                                        uint64_t *entries, uint32_t mask, uint32_t part_mask,
                                        uint32_t part, uint64_t *counts, uint32_t *overflow) {
    const uint64_t step = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += step) {
        const uint32_t gid = gids ? gids[i] : 0u;
        if (gid >= groups) continue;
        const uint32_t row = row_ids ? row_ids[i] : static_cast<uint32_t>(i);
        if (!RowPassesFilter(global_filter, local_filter, row) || !ColRowValidFixed(col, row)) continue;
        const uint64_t val = EncodeTotalOrderKey64Fixed(col, row);
        const uint64_t prefix = static_cast<uint64_t>(gid) << 32u;
        const uint64_t slot = prefix | (PackValue ? static_cast<uint32_t>(val) : row);
        const uint64_t h = PackValue ? SplitMix64(slot) : CombineHash64(SplitMix64(gid), val);
        if ((static_cast<uint32_t>(h >> 32u) & part_mask) != part) continue;

        // Probe four slots in one cache sector, then take a triangular step
        // over the power-of-two number of sectors. Equal keys follow the same path.
        const uint32_t start = static_cast<uint32_t>(h);
        uint32_t bucket = (start & mask) & ~3u;
        bool matched = false;
        for (uint32_t b = 1u; b <= 32u && !matched; ++b) {
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                uint64_t *pos = entries + (bucket | ((start + j) & 3u));
                uint64_t cur = AtomicLoadU64(pos);
                if (cur == kEmptyEntryU64) {
                    cur = AtomicCasU64(pos, kEmptyEntryU64, slot);
                    if (cur == kEmptyEntryU64) {
                        AtomicAddU64(counts + gid, 1ULL);
                        matched = true;
                        break;
                    }
                }
                if (PackValue ? cur == slot :
                    (static_cast<uint32_t>(cur >> 32u) == gid &&
                     EncodeTotalOrderKey64Fixed(col, static_cast<uint32_t>(cur)) == val)) {
                    matched = true;
                    break;
                }
            }
            bucket = (bucket + b * 4u) & mask;
        }
        if (!matched) {
            atomicOr(overflow, 1u);
            return;
        }
    }
}

// Counts enter zeroed. A failed attempt leaves no partial result for a retry or
// for the unchanged sort-dedup path. The allocation never exceeds one pool slab.
inline int32_t TryPartitionedDistinct(hipStream_t stream, uint8_t *h_meta, const GaggAggDesc &ad,
                                      const uint64_t *global, const uint32_t *rows,
                                      const uint32_t *gids, uint64_t n, uint64_t groups,
                                      uint64_t *counts, ScratchBudgetTracker &tracker, bool &done) {
    done = false;
    const auto &col = ad.val_col;
    if (ad.distinct_tier_hint != TQEX_GAGG_DISTINCT_AUTO || groups <= 1u ||
        groups > kInvalidGroupId || n >= kInvalidGroupId || n < 65536u ||
        ad.val_transform != TQEX_GAGG_VAL_IDENTITY || col.val_transform != TQEX_GAGG_VAL_IDENTITY ||
        !col.data || col.is_flex_varchar || !IsFixed64EncodableDType(col.dtype)) return TQEX_GAGG_OK;

    const auto limits = tqex_workspace::DeviceLimits(CachedDeviceTotalVramBytes(), 0u, 0u);
    const uint64_t wanted = (n * 4u + 2u) / 3u;
    // Keep the workspace bounded by the caller and current hardware. A hash
    // partition can be recomputed, so it should not evict a resident column.
    uint64_t budget = std::min(limits.block, limits.cache / 2u);
    if (tracker.budget_bytes) {
        const uint64_t left = tqex_workspace::Available(tracker.budget_bytes, tracker.current_bytes);
        budget = std::min(budget, tqex_workspace::Available(left, kScratchAlign));
    }
    if (NextPow2(wanted) * sizeof(uint64_t) >= (64ULL << 20)) {
        tqex_gpu_store::TqexArenaPoolStats stats{};
        tqex_arena_pool::ArenaPool().GetStats(&stats);
        const auto active = std::max(1u, stats.active_fast_slots + stats.active_heavy_slots);
        size_t free_bytes = 0, total = 0;
        if (!HipFail(hipMemGetInfo(&free_bytes, &total))) {
            const auto room = tqex_workspace::Available(free_bytes, limits.reserve);
            if (room) budget = std::min<uint64_t>(budget, room / active);
        }
    }
    const uint64_t cap = tqex_workspace::DistinctTableSlots(NextPow2(wanted), budget);
    if (cap < 4096u || wanted > cap * 16u) return TQEX_GAGG_OK;

    DeviceBuf table, status;
    if (!table.Alloc(cap * sizeof(uint64_t), &tracker) || !status.Alloc(sizeof(uint32_t), &tracker))
        return TQEX_GAGG_OK;

    const uint32_t grid = std::min(kInsertMaxBlocks, GridBlocksFor(n));
    const bool packed = CanPackDistinctValAsU32(col);
    const uint64_t *filter = ad.has_filter ? ad.filter_bits : nullptr;
    const uint32_t parts = static_cast<uint32_t>(NextPow2((wanted + cap - 1u) / cap));
    StreamSyncGuard guard;
    guard.Arm(stream);
    for (uint32_t np = parts; np <= std::min(16u, 2u * parts); np *= 2u) {
        if (HipFail(hipMemsetAsync(status.ptr, 0, sizeof(uint32_t), stream)))
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        for (uint32_t p = 0u; p < np; ++p) {
            if (HipFail(hipMemsetAsync(table.ptr, 0xff, table.bytes, stream)))
                return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            if (packed) {
                DistinctPartitionKernel<true><<<grid, kBlockThreads, 0, stream>>>(
                    col, global, filter, rows, gids, n, static_cast<uint32_t>(groups), table.As<uint64_t>(),
                    static_cast<uint32_t>(cap - 1u), np - 1u, p, counts, status.As<uint32_t>());
            } else {
                DistinctPartitionKernel<false><<<grid, kBlockThreads, 0, stream>>>(
                    col, global, filter, rows, gids, n, static_cast<uint32_t>(groups), table.As<uint64_t>(),
                    static_cast<uint32_t>(cap - 1u), np - 1u, p, counts, status.As<uint32_t>());
            }
            if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        if (HipFail(hipMemcpyAsync(h_meta, status.ptr, sizeof(uint32_t), hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        uint32_t failed = 0u;
        std::memcpy(&failed, h_meta, sizeof(failed));
        if (!failed) {
            done = true;
            guard.Disarm();
            return TQEX_GAGG_OK;
        }
        if (HipFail(hipMemsetAsync(counts, 0, groups * sizeof(uint64_t), stream)))
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
    return TQEX_GAGG_OK;
}

} // namespace
} // namespace tqex_gagg
