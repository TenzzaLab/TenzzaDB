// SPDX-License-Identifier: Apache-2.0
// Plan-Scoped DAG CTE, Verified Full-Superset Subtree Sharing, & Cross-Projection CSE Cache.
// Strict -std=c++11; ZERO optimizer/ includes; ZERO stream-0 syncs; ZERO TLS; ZERO SC-07/SC-08 hits.

#include "executor/dag_cte_cache.hpp"

#include "abi/column_bridge.hpp"
#include "executor/operators/cte_delim_sink.hpp"
#include "duckdb/planner/expression.hpp"

#include <cstdint>
#include <unordered_map>
#include <utility>
#include <vector>

namespace duckdb {
namespace tenzza {

DagCteCache::DagCteCache(DagCtePlanSummary summary) : summary_(std::move(summary)) {
    std::unordered_map<uint64_t, std::vector<const ExecNode *>> groups;
    for (auto it = summary_.bindings.begin(); it != summary_.bindings.end(); ++it)
        if (it->first != nullptr && it->second.group_key != 0ULL && !it->second.is_rollup_consumer)
            groups[it->second.group_key].push_back(it->first);
    std::unordered_map<const ExecNode *, DagSubtreeBinding> kept;
    summary_.shared_groups = summary_.shared_consumers = summary_.subsumed_agg_groups = summary_.rollup_agg_consumers = 0u;
    for (auto git = groups.begin(); git != groups.end(); ++git) {
        const std::vector<const ExecNode *> &ms = git->second;
        if (ms.size() < 2u) continue;
        bool all_exact = true, same_tpl = true;
        const ExecNode *tpl = nullptr;
        for (size_t i = 0u; i < ms.size(); ++i) {
            const DagSubtreeBinding &b = summary_.bindings[ms[i]];
            if (b.superset_template != nullptr || !b.output_col_map.empty()) all_exact = false;
            if (i == 0u) tpl = b.superset_template; else if (b.superset_template != tpl) same_tpl = false;
        }
        if (all_exact) {
            for (size_t i = 0u; i < ms.size(); ++i) kept[ms[i]] = summary_.bindings[ms[i]];
            ++summary_.shared_groups; summary_.shared_consumers += static_cast<uint32_t>(ms.size()); continue;
        }
        // Keep verified full-superset groups where `tpl` computes all projected slots with exact types.
        if (!same_tpl || tpl == nullptr) continue;
        auto tit = summary_.bindings.find(tpl);
        if (tit == summary_.bindings.end() || tit->second.group_key != git->first || tit->second.is_rollup_consumer) continue;
        const DagSubtreeBinding &tb = tit->second; const size_t tc = tpl->output_types.size();
        bool ok = (tpl->output_bindings.size() == tc && tb.output_col_map.size() == tc);
        for (size_t i = 0u; i < ms.size() && ok; ++i) {
            const ExecNode *mn = ms[i]; const DagSubtreeBinding &mb = summary_.bindings[mn];
            if (mn->output_bindings.size() != mn->output_types.size() || mb.output_col_map.size() != mn->output_types.size()) { ok = false; break; }
            for (size_t k = 0u; k < mb.output_col_map.size(); ++k) {
                const size_t s = static_cast<size_t>(mb.output_col_map[k]);
                if (s >= tc || tpl->output_types[s] != mn->output_types[k] || static_cast<size_t>(tb.output_col_map[s]) != s) { ok = false; break; }
            }
        }
        if (!ok) continue;
        for (size_t i = 0u; i < ms.size(); ++i) {
            const ExecNode *mn = ms[i]; DagSubtreeBinding b = summary_.bindings[mn];
            bool full_prod = (mn == tpl) || (b.output_col_map.size() == tc);
            for (size_t k = 0u; full_prod && mn != tpl && k < tc; ++k) if (static_cast<size_t>(b.output_col_map[k]) != k) full_prod = false;
            if (full_prod) { b.superset_template = nullptr; b.output_col_map.clear(); }
            kept[mn] = std::move(b);
        }
        ++summary_.shared_groups; ++summary_.subsumed_agg_groups; summary_.shared_consumers += static_cast<uint32_t>(ms.size());
    }
    summary_.bindings = std::move(kept);
}
DagCteCache::~DagCteCache() { Clear(); }
const DagSubtreeBinding *DagCteCache::FindBinding(const ExecNode &node) const {
    auto it = summary_.bindings.find(&node); return (it == summary_.bindings.end()) ? nullptr : &it->second;
}
bool DagCteCache::FetchShared(const DagSubtreeBinding &binding, const ExecNode &node, DeviceTable &out_table) {
    if (binding.group_key == 0ULL) return false;
    auto it = cached_tables_.find(binding.group_key);
    if (it == cached_tables_.end() || !cte_delim_detail::ProjectSharedTableForConsumer(it->second, binding, node, out_table)) return false;
    for (size_t c = 0u; c < out_table.columns.size(); ++c) {
        if (out_table.columns[c].row_count != out_table.row_count) { out_table = DeviceTable(); return false; }
        if (out_table.columns[c].IsDeferredLineage() && !out_table.lineage && it->second.lineage) out_table.lineage = it->second.lineage;
    }
    return true;
}
void DagCteCache::StoreShared(uint64_t group_key, const DeviceTable &table) {
    if (group_key == 0ULL) return;
    for (size_t c = 0u; c < table.columns.size(); ++c) if (table.columns[c].row_count != table.row_count) return;
    cached_tables_[group_key] = ShareTable(table);
}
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
