// SPDX-License-Identifier: Apache-2.0
// Plan-Scoped DAG CTE & Structural Subtree Sharing Cache + Cross-Projection CSE Cache.
// Strict -std=c++11; ZERO optimizer/ includes; ZERO stream-0 syncs; ZERO TLS; ZERO SC-07/SC-08 hits.

#include "executor/dag_cte_cache.hpp"

#include "abi/column_bridge.hpp"
#include "executor/operators/cte_delim_sink.hpp"
#include "duckdb/planner/expression.hpp"

#include <cstdint>
#include <unordered_map>
#include <utility>

namespace duckdb {
namespace tenzza {

DagCteCache::DagCteCache(DagCtePlanSummary summary) : summary_(std::move(summary)) {
    std::unordered_map<uint64_t, uint32_t> live_counts;
    for (auto it = summary_.bindings.begin(); it != summary_.bindings.end(); ++it) {
        const DagSubtreeBinding &b = it->second;
        if (b.group_key != 0ULL && !b.is_rollup_consumer &&
            b.superset_template == nullptr && b.output_col_map.empty()) {
            ++live_counts[b.group_key];
        }
    }
    for (auto it = summary_.bindings.begin(); it != summary_.bindings.end();) {
        const DagSubtreeBinding &b = it->second;
        const bool keep = (b.group_key != 0ULL && !b.is_rollup_consumer &&
                           b.superset_template == nullptr && b.output_col_map.empty() &&
                           live_counts[b.group_key] >= 2u);
        if (!keep) it = summary_.bindings.erase(it);
        else ++it;
    }
    summary_.shared_groups = 0u;
    summary_.shared_consumers = 0u;
    summary_.subsumed_agg_groups = 0u;
    summary_.rollup_agg_consumers = 0u;
    for (auto it = live_counts.begin(); it != live_counts.end(); ++it) {
        if (it->second >= 2u) {
            ++summary_.shared_groups;
            summary_.shared_consumers += it->second;
        }
    }
}
DagCteCache::~DagCteCache() { Clear(); }
const DagSubtreeBinding *DagCteCache::FindBinding(const ExecNode &node) const {
    auto it = summary_.bindings.find(&node); return (it == summary_.bindings.end()) ? nullptr : &it->second;
}
bool DagCteCache::FetchShared(const DagSubtreeBinding &binding, const ExecNode &node, DeviceTable &out_table) {
    if (binding.group_key == 0ULL) return false;
    auto it = cached_tables_.find(binding.group_key);
    if (it == cached_tables_.end() || !cte_delim_detail::ProjectSharedTableForConsumer(it->second, binding, node, out_table)) return false;
    return true;
}
void DagCteCache::StoreShared(uint64_t group_key, const DeviceTable &table) { if (group_key != 0ULL) cached_tables_[group_key] = ShareTable(table); }
bool DagCteCache::FetchCseColumn(uint64_t sk, uint64_t ek, DeviceColumn &out_col, const Expression *vexpr) {
    if (!sk || !ek) return false;
    auto sit = cse_cols_.find(sk); if (sit == cse_cols_.end()) return false;
    auto cit = sit->second.find(ek); if (cit == sit->second.end()) return false;
    if (vexpr && (!cit->second.expr || !cit->second.expr->Equals(*vexpr))) return false;
    out_col = ShareColumn(cit->second.col); return true;
}
void DagCteCache::StoreCseColumn(uint64_t sk, uint64_t ek, const DeviceColumn &col, const Expression *vexpr) {
    if (!sk || !ek) return;
    CseEntry &e = cse_cols_[sk][ek]; e.expr = vexpr; e.col = ShareColumn(col);
}
void DagCteCache::Clear() { cached_tables_.clear(); cse_cols_.clear(); }

} // namespace tenzza
} // namespace duckdb
