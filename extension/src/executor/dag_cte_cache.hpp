// SPDX-License-Identifier: Apache-2.0
// Plan-Scoped DAG CTE & Structural Subtree Sharing Cache + Cross-Projection CSE Cache.
// Materializes ref-count >= 2 CTEs and DuckDB-inlined duplicate/subsumed subtrees ONCE on GPU
// (accelerating multi-branch UNION ALL / self-join CTE queries such as R00, R02, R08).
// Strict -std=c++11.
#pragma once

#include "abi/column_bridge.hpp"
#include "duckdb/common/types.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace duckdb {

class Expression;

namespace tenzza {

struct ExecNode;
struct ExecRuntimeState;

enum class RollupAggKind : uint8_t {
    SUM_OF_COUNT = 0,
    SUM = 1,
    MIN = 2,
    MAX = 3,
    AVG_FROM_SUM_COUNT = 4
};

struct RollupAggSpec {
    RollupAggKind kind;
    size_t src_col_idx;
    size_t src_count_col_idx;

    RollupAggSpec()
        : kind(RollupAggKind::SUM_OF_COUNT), src_col_idx(0u), src_count_col_idx(0u) {}
};

// Identifies a canonical shared subtree group (exact match, aggregate-superset, or rollup).
struct DagSubtreeBinding {
    uint64_t group_key;
    // Maps each output column of this ExecNode to the column index in the shared cached table.
    // Empty means 1:1 identity mapping (exact structural match).
    std::vector<idx_t> output_col_map;
    // Non-null only on the canonical superset/producer template node when aggregate subsumption
    // merged multiple branches sharing identical (source + filter + group_keys).
    const ExecNode *superset_template;
    // Rollup aggregate subsumption metadata (coarser consumer rolling up finer cached producer).
    bool is_rollup_consumer;
    std::vector<size_t> rollup_group_cols;
    std::vector<RollupAggSpec> rollup_agg_ops;
    const ExecNode *rollup_producer;

    DagSubtreeBinding()
        : group_key(0ULL),
          superset_template(nullptr),
          is_rollup_consumer(false),
          rollup_producer(nullptr) {}
};

struct DagCtePlanSummary {
    uint32_t shared_groups;
    uint32_t shared_consumers;
    uint32_t subsumed_agg_groups;
    uint32_t rollup_agg_consumers;
    std::unordered_map<const ExecNode *, DagSubtreeBinding> bindings;

    DagCtePlanSummary()
        : shared_groups(0u),
          shared_consumers(0u),
          subsumed_agg_groups(0u),
          rollup_agg_consumers(0u) {}
};

// Analyzes an ExecNode tree for:
//   (1) Exact structural duplicate heavy subtrees (AGGREGATE, WINDOW, JOIN, FILTER+SCAN)
//       produced when DuckDB inlines a multi-ref CTE into self-joins or UNION ALL branches;
//   (2) Aggregate superset subsumption (multiple AGGREGATE branches sharing identical input
//       scan/filter + group keys where branches project different subsets of aggregates).
DagCtePlanSummary AnalyzeExecTreeForDagCte(const ExecNode &root);

// Computes a deterministic structural hash for a bound Expression over an input table
// for plan-scoped cross-projection CSE (returns 0 if expression is volatile/non-cacheable).
uint64_t ComputePlanScopedExprCseKey(const Expression &expr);

// Per-query runtime cache storing materialized GPU DeviceTables for shared DAG subtrees
// (using ref-counted DeviceBuffer::Share() so consumers pay zero copy overhead) and
// plan-scoped CSE columns evaluated on the same input table generation.
class DagCteCache {
public:
    explicit DagCteCache(DagCtePlanSummary summary);
    ~DagCteCache();

    // Looks up whether `node` belongs to a shared DAG group.
    const DagSubtreeBinding *FindBinding(const ExecNode &node) const;

    // Attempts to fetch a previously computed shared DeviceTable for `binding`,
    // projecting `binding.output_col_map` via zero-copy DeviceBuffer::Share() if needed.
    bool TryFetchShared(const DagSubtreeBinding &binding,
                        const ExecNode &node,
                        DeviceTable &out_table);

    // Stores a newly computed shared DeviceTable for `group_key` (zero-copy ref-counted clone).
    void StoreShared(uint64_t group_key, const DeviceTable &table);

    // Plan-scoped CSE lookup/insert scoped to an input table fingerprint (e.g. table ptr + rows).
    bool TryFetchCseColumn(uint64_t table_scope_key,
                           uint64_t expr_key,
                           DeviceColumn &out_col,
                           const Expression *verify_expr = nullptr);
    void StoreCseColumn(uint64_t table_scope_key,
                        uint64_t expr_key,
                        const DeviceColumn &col,
                        const Expression *verify_expr = nullptr);

    // Releases all cached GPU buffers immediately (called on query completion or cancellation).
    void Clear();

    uint64_t HitCount() const { return hits_; }
    uint64_t MissCount() const { return misses_; }
    uint64_t CseHitCount() const { return cse_hits_; }
    const DagCtePlanSummary &Summary() const { return summary_; }

    // Clones a DeviceTable sharing all owned GPU buffers zero-copy (ref-counted DeviceBuffer::Share).
    static DeviceTable ShareDeviceTableZeroCopy(const DeviceTable &src);

private:
    DagCtePlanSummary summary_;
    std::unordered_map<uint64_t, DeviceTable> cached_tables_;
    struct CseEntry {
        const Expression *expr;
        DeviceColumn col;
        CseEntry() : expr(nullptr) {}
    };
    std::unordered_map<uint64_t, std::unordered_map<uint64_t, CseEntry>> cse_cols_;
    uint64_t hits_;
    uint64_t misses_;
    uint64_t cse_hits_;
};

// Executes a shared aggregate-superset node (merging aggregate lists across subsumed branches)
// and stores the unified GPU table into `cache`, returning the projected slice for `node`.
bool TryExecuteSubsumedAggSuperset(ExecRuntimeState &state,
                                   const ExecNode &node,
                                   const DagSubtreeBinding &binding,
                                   DagCteCache &cache,
                                   DeviceTable &out_table);

// Executes a coarser rollup AGGREGATE consumer directly over its finer cached producer table
// (computing and caching the producer once if the consumer runs first).
bool TryExecuteRollupAggFromCachedProducer(ExecRuntimeState &state,
                                           const ExecNode &node,
                                           const DagSubtreeBinding &binding,
                                           DagCteCache &cache,
                                           DeviceTable &out_table);

} // namespace tenzza
} // namespace duckdb
