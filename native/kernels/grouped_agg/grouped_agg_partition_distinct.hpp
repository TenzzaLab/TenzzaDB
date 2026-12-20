// SPDX-License-Identifier: Apache-2.0
// Partitioned COUNT(DISTINCT) entrypoint + Tier 2/3 portable block-prefix compaction and
// block-reduced sorted distinct counting helpers.
#pragma once

#include "kernels/grouped_agg/grouped_agg_distinct_fast.hpp"
#include "runtime/tcr_workspace_policy.hpp"

namespace tqex_gagg {
namespace {

inline int32_t TryPartitionedDistinct(hipStream_t stream, uint8_t *h_meta, const GaggAggDesc &ad,
                                      const uint64_t *global, const uint32_t *rows,
                                      const uint32_t *gids, uint64_t n, uint64_t groups,
                                      uint64_t *counts, ScratchBudgetTracker &tracker, bool &done) {
    return TryRunFastPartitionedDistinct(stream, h_meta, ad, global, rows, gids, n, groups, counts,
                                         tracker, done);
}

__global__ void DistinctCompactValidKernel(GaggAggDesc ad, const uint64_t *global_filter,
                                           const uint32_t *d_row_ids_or_null,
                                           const uint32_t *d_row_gids_or_null, uint64_t num_rows,
                                           uint32_t *d_out_rows, uint32_t *d_out_gids,
                                           uint32_t *d_out_cnt) {
    __shared__ uint32_t s_scan[kBlockThreads];
    __shared__ uint32_t s_chunk[17];
    __shared__ uint32_t s_base;
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    const uint64_t *lfilt = ad.has_filter ? ad.filter_bits : nullptr;
    for (uint64_t base = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; base < num_rows;
         base += block_stride) {
        const uint64_t i = base + tid;
        uint32_t r = 0u;
        uint32_t gid = kInvalidGroupId;
        bool active = false;
        if (i < num_rows) {
            gid = d_row_gids_or_null ? d_row_gids_or_null[i] : 0u;
            if (gid != kInvalidGroupId) {
                r = d_row_ids_or_null ? d_row_ids_or_null[i] : static_cast<uint32_t>(i);
                active = RowPassesFilter(global_filter, lfilt, r) && ColRowValid(ad.val_col, r);
            }
        }
        const uint32_t pos =
            BlockCompactAlloc256(active ? 1u : 0u, d_out_cnt, s_scan, s_chunk, s_base);
        if (active) {
            d_out_rows[pos] = r;
            d_out_gids[pos] = gid;
        }
    }
}

__global__ void DistinctCountSortedKernel(GaggDeviceCol col, const uint32_t *d_val_rows,
                                          const uint32_t *d_val_gids, const uint32_t *d_sorted_idx,
                                          uint64_t n, uint64_t num_groups, uint64_t *d_counts_out) {
    __shared__ uint64_t s_cnt[kBlockThreads];
    __shared__ uint32_t s_gid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const bool single_g = (num_groups == 1ULL);
    const bool direct_smem = !single_g && (num_groups <= kBlockThreads);
    s_cnt[tid] = 0ULL;
    s_gid[tid] = kInvalidGroupId;
    __syncthreads();

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(n, row_begin, row_end);
    uint64_t local_single = 0ULL;
    uint32_t prev_gid = kInvalidGroupId;
    uint64_t prev_cnt = 0ULL;
    auto flush_gid = [&](uint32_t g, uint64_t c) {
        if (c == 0ULL) return;
        if (direct_smem) {
            AtomicAddU64(&s_cnt[g], c);
        } else {
            const uint32_t cs = (g ^ (g >> 8u)) & (kBlockThreads - 1u);
            uint32_t cg = *reinterpret_cast<const volatile uint32_t *>(&s_gid[cs]);
            if (cg == kInvalidGroupId) {
                const uint32_t pg = atomicCAS(&s_gid[cs], kInvalidGroupId, g);
                cg = (pg == kInvalidGroupId) ? g : pg;
            }
            if (cg == g) AtomicAddU64(&s_cnt[cs], c);
            else AtomicAddU64(&d_counts_out[g], c);
        }
    };

    for (uint64_t i = row_begin + tid; i < row_end; i += kBlockThreads) {
        const uint32_t cur_i = d_sorted_idx[i];
        const uint32_t gid = single_g ? 0u : d_val_gids[cur_i];
        bool is_new = (i == 0ULL);
        if (!is_new) {
            const uint32_t prev_i = d_sorted_idx[i - 1ULL];
            if ((!single_g && d_val_gids[prev_i] != gid) ||
                !SingleValuesEqual(col, d_val_rows[prev_i], d_val_rows[cur_i])) {
                is_new = true;
            }
        }
        if (is_new) {
            if (single_g) {
                ++local_single;
            } else if (gid == prev_gid) {
                ++prev_cnt;
            } else {
                flush_gid(prev_gid, prev_cnt);
                prev_gid = gid;
                prev_cnt = 1ULL;
            }
        }
    }
    if (single_g) s_cnt[tid] = local_single;
    else flush_gid(prev_gid, prev_cnt);
    __syncthreads();

    if (single_g) {
        for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
            if (tid < s) s_cnt[tid] += s_cnt[tid + s];
            __syncthreads();
        }
        if (tid == 0u && s_cnt[0] != 0ULL) AtomicAddU64(&d_counts_out[0], s_cnt[0]);
    } else if (direct_smem) {
        if (tid < num_groups && s_cnt[tid] != 0ULL) AtomicAddU64(&d_counts_out[tid], s_cnt[tid]);
    } else {
        const uint32_t g = s_gid[tid];
        if (g != kInvalidGroupId && s_cnt[tid] != 0ULL) AtomicAddU64(&d_counts_out[g], s_cnt[tid]);
    }
}

} // namespace
} // namespace tqex_gagg
