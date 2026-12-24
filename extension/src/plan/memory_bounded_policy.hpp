// SPDX-License-Identifier: Apache-2.0
// Pure leaf VRAM headroom and memory-bounded execution policy shared across
// GPU expression, aggregation, and window executors.
// Strict -std=c++11 compliant; zero DuckDB/executor/optimizer/planner includes.
#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>

namespace duckdb {
namespace tenzza {
namespace plan {

// Centralizes memory-bounded execution thresholds so tight-VRAM guards behave
// identically regardless of whether Tier-2 specializations are enabled or disabled.
// Parameters distinguish VRAM headroom from optional Tier-2 optimization eligibility
// (e.g. fused zero-intermediate pipelines, QualifyTopK, Bloom/TopK agg pushdown).
struct MemoryBoundedPolicy {
    // Unscoped C++11 fixed-width enum avoids ODR-use linkage issues with static constexpr.
    enum : uint64_t {
        kHeadroomUnknown = ~static_cast<uint64_t>(0ULL),
        kDefaultChunkRows = 4194304ULL,               // 4 Mi rows (~250-380 MiB flat VARCHAR)
        kMinChunkRows = 65536ULL,                     // Adaptive chunk floor
        kProactiveChunkRowThreshold = 4000000ULL,     // 4M rows proactive chunk threshold
        kAmpleHeadroomChunkRowThreshold = 8388608ULL, // 8 Mi rows when VRAM is ample + fused
        kTightHeadroom2GiB = (2ULL << 30),
        kTightHeadroom3_5GiB = (3584ULL << 20),
        kTightHeadroom4GiB = (4ULL << 30),
        kTightHeadroom4_5GiB = (4500ULL << 20),
        kTightHeadroom5GiB = (5ULL << 30),
        kTightHeadroom6GiB = (6ULL << 30),
        kTightHeadroom7GiB = (7ULL << 30)
    };

    // Adaptive initial row chunk cap for chunked VARCHAR expression/filter/projection passes.
    // Purely a function of live VRAM headroom and input row count.
    static uint64_t ComputeVarcharChunkInitRows(uint64_t live_headroom_bytes,
                                                uint64_t total_rows) {
        uint64_t init_cap = kDefaultChunkRows;
        if (live_headroom_bytes < kTightHeadroom2GiB) {
            init_cap = 524288ULL;
        } else if (live_headroom_bytes < kTightHeadroom3_5GiB) {
            init_cap = 1048576ULL;
        } else if (live_headroom_bytes < kTightHeadroom5GiB) {
            init_cap = 2097152ULL;
        }
        return std::min<uint64_t>(init_cap, total_rows);
    }

    // Row threshold above which VARCHAR-bearing aggregations proactively switch to
    // chunked/morsel execution to bound intermediate flat VARCHAR VRAM.
    static uint64_t ComputeVarcharAggChunkThresholdRows(uint64_t live_headroom_bytes,
                                                        bool fused_zero_intermediate_allowed) {
        if (!fused_zero_intermediate_allowed || live_headroom_bytes < kTightHeadroom6GiB) {
            return kProactiveChunkRowThreshold;
        }
        return kAmpleHeadroomChunkRowThreshold;
    }

    // Defers full VARCHAR StoreRef group-key materialization until after representative
    // row-id aggregation whenever VRAM headroom is tight (< 6 GiB) or NDV is unknown/high.
    static bool ShouldDeferVarcharKeyMaterialization(uint64_t live_headroom_bytes,
                                                     uint64_t estimated_ndv) {
        return live_headroom_bytes < kTightHeadroom6GiB || estimated_ndv == 0ULL ||
               estimated_ndv > 192ULL;
    }

    // Pre-checks hash-partitioned QUALIFY (evaluating WINDOW + FILTER inside 1/P slices)
    // whenever VRAM headroom is < 6 GiB (always-on base in both DS=0 and DS=1) OR when
    // Tier-2 QualifyTopK specialization is disallowed. Ample-VRAM DS=0 keeps QualifyTopK speed.
    static bool ShouldPrecheckPartitionedQualify(uint64_t live_headroom_bytes,
                                                 bool tier2_qualify_topk_allowed) {
        if (live_headroom_bytes == kHeadroomUnknown) {
            return false;
        }
        return !tier2_qualify_topk_allowed || live_headroom_bytes < kTightHeadroom6GiB;
    }

    // Returns true when estimated window scratch exceeds live VRAM headroom on non-trivial inputs.
    static bool ShouldPartitionWindowScratch(uint64_t live_headroom_bytes, uint64_t row_count,
                                             uint64_t est_scratch_bytes) {
        if (live_headroom_bytes == kHeadroomUnknown || row_count < 4096ULL) {
            return false;
        }
        return est_scratch_bytes > live_headroom_bytes;
    }

    // Considers hash-partitioned TOP_N over GROUP BY whenever VRAM headroom is < 7 GiB
    // or Tier-2 Bloom/TopK agg specialization is disallowed.
    static bool ShouldConsiderPartitionedTopNOverAgg(uint64_t live_headroom_bytes,
                                                     bool tier2_bloom_topk_allowed) {
        return !tier2_bloom_topk_allowed || live_headroom_bytes < kTightHeadroom7GiB;
    }

    // Forces partitioned TOP_N over GROUP BY for VARCHAR group keys under tight headroom
    // (< 4.5 GiB) or when Tier-2 Bloom/TopK agg specialization is disallowed.
    static bool ShouldForceVarcharGroupKeyTopNPartition(uint64_t live_headroom_bytes,
                                                        bool tier2_bloom_topk_allowed) {
        return !tier2_bloom_topk_allowed || live_headroom_bytes < kTightHeadroom4_5GiB;
    }

    // Selects partition count for partitioned TOP_N over GROUP BY based on live headroom
    // and Tier-2 eligibility.
    static uint32_t ComputeTopNOverAggPartitions(uint64_t live_headroom_bytes,
                                                 bool tier2_bloom_topk_allowed) {
        if (live_headroom_bytes < kTightHeadroom4_5GiB) {
            return 16u;
        }
        return tier2_bloom_topk_allowed ? 4u : 8u;
    }

    // Forces row-chunked evaluation of fixed-width expressions referencing VARCHAR StoreRefs
    // when fused zero-intermediate string pipelines are disallowed OR when a VARCHAR transform
    // is present under < 4 GiB VRAM headroom (preserving zero-unpack S1 predicates in DS=0).
    static bool ShouldForceChunkedFixedExprOverVarchar(uint64_t live_headroom_bytes,
                                                       bool fused_zero_intermediate_allowed,
                                                       bool has_varchar_transform) {
        return !fused_zero_intermediate_allowed ||
               (has_varchar_transform && live_headroom_bytes < kTightHeadroom4GiB);
    }
};

static_assert(MemoryBoundedPolicy::kHeadroomUnknown == std::numeric_limits<uint64_t>::max(),
              "kHeadroomUnknown must equal UINT64_MAX");

} // namespace plan
} // namespace tenzza
} // namespace duckdb
