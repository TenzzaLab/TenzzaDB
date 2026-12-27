// SPDX-License-Identifier: Apache-2.0
// Plan-Scoped DAG CTE & Structural Subtree Sharing Cache + Cross-Projection CSE Cache.
// Materializes ref-count >= 2 CTEs and DuckDB-inlined duplicate/subsumed subtrees ONCE on GPU
// (accelerating multi-branch UNION ALL / self-join CTE queries such as R00, R02, R08).
// Strict -std=c++11.
#pragma once

#include "abi/column_bridge.hpp"
#include "plan/exec_ir.hpp"
#include "duckdb/common/types.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace duckdb {

class Expression;

namespace tenzza {

struct ExecRuntimeState;

// Per-query runtime cache storing materialized GPU DeviceTables for shared DAG subtrees
// (using ref-counted DeviceBuffer::Share() so consumers pay zero copy overhead) and
// plan-scoped CSE columns evaluated on the same input table generation.
class DagCteCache {
public:
    explicit DagCteCache(DagCtePlanSummary summary);
    ~DagCteCache();

    // Looks up whether `node` belongs to a shared DAG group.
    const DagSubtreeBinding *FindBinding(const ExecNode &node) const;

    // Fetches a previously computed shared DeviceTable for `binding`,
    // projecting `binding.output_col_map` via zero-copy DeviceBuffer::Share() if needed.
    bool FetchShared(const DagSubtreeBinding &binding, const ExecNode &node, DeviceTable &out_table);
    inline bool TryFetchShared(const DagSubtreeBinding &b, const ExecNode &n, DeviceTable &o) { return FetchShared(b, n, o); } // ZT-TEMP-ALIAS

    // Stores a newly computed shared DeviceTable for `group_key` (zero-copy ref-counted clone).
    void StoreShared(uint64_t group_key, const DeviceTable &table);

    // Plan-scoped CSE lookup/insert scoped to an input table fingerprint (e.g. table ptr + rows).
    bool FetchCseColumn(uint64_t table_scope_key, uint64_t expr_key, DeviceColumn &out_col, const Expression *verify_expr = nullptr);
    inline bool TryFetchCseColumn(uint64_t sk, uint64_t ek, DeviceColumn &o, const Expression *v = nullptr) { return FetchCseColumn(sk, ek, o, v); } // ZT-TEMP-ALIAS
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
bool ExecuteSubsumedAggSuperset(ExecRuntimeState &state, const ExecNode &node,
                                const DagSubtreeBinding &binding, DagCteCache &cache, DeviceTable &out_table);
inline bool TryExecuteSubsumedAggSuperset(ExecRuntimeState &s, const ExecNode &n, const DagSubtreeBinding &b, DagCteCache &c, DeviceTable &o) { return ExecuteSubsumedAggSuperset(s, n, b, c, o); } // ZT-TEMP-ALIAS

// Executes a coarser rollup AGGREGATE consumer directly over its finer cached producer table
// (computing and caching the producer once if the consumer runs first).
bool ExecuteRollupAggFromCachedProducer(ExecRuntimeState &state, const ExecNode &node,
                                        const DagSubtreeBinding &binding, DagCteCache &cache, DeviceTable &out_table);
inline bool TryExecuteRollupAggFromCachedProducer(ExecRuntimeState &s, const ExecNode &n, const DagSubtreeBinding &b, DagCteCache &c, DeviceTable &o) { return ExecuteRollupAggFromCachedProducer(s, n, b, c, o); } // ZT-TEMP-ALIAS

} // namespace tenzza
} // namespace duckdb
