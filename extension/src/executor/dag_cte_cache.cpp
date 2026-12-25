// SPDX-License-Identifier: Apache-2.0
// Plan-Scoped DAG CTE & Structural Subtree Sharing Cache + Cross-Projection CSE Cache +
// Aggregate-Superset Subsumption & Rollup Runtime Executor backed by `cte_delim_sink.hpp`
// (`PipelineBufferRegistry` sync-before-free lifetimes) (Slice S-4F1).
// Strict -std=c++11; ZERO optimizer/ includes; ZERO stream-0 syncs; ZERO TLS; ZERO SC-07/SC-08 hits.

#include "executor/dag_cte_cache.hpp"

#include "abi/column_bridge.hpp"
#include "executor/chunked_varchar_ops.hpp"
#include "executor/expr_eval.hpp"
#include "executor/fragment_executor.hpp"
#include "executor/ops_agg_distinct_ext.hpp"
#include "executor/ops_internal.hpp"
#include "executor/operators/cte_delim_sink.hpp"
#include "planner/expr_ast_analysis.hpp"

#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

namespace duckdb {
namespace tenzza {

namespace {

struct ScopedSuppressDagCteCache {
    ExecRuntimeState &state; DagCteCache *saved;
    explicit ScopedSuppressDagCteCache(ExecRuntimeState &st) : state(st), saved(st.dag_cte_cache) { state.dag_cte_cache = nullptr; }
    ~ScopedSuppressDagCteCache() noexcept { state.dag_cte_cache = saved; }
    ScopedSuppressDagCteCache(const ScopedSuppressDagCteCache &) = delete;
    ScopedSuppressDagCteCache &operator=(const ScopedSuppressDagCteCache &) = delete;
};

DeviceColumn ComputeRollupAvgDivOnGpu(ExecRuntimeState &state, const DeviceColumn &total_sum, const DeviceColumn &total_cnt) {
    DeviceColumn s64 = (total_sum.logical_type.id() == LogicalTypeId::DOUBLE && total_sum.dtype == TENZZA_DTYPE_F64) ? ShareColumn(total_sum) : CastColumnOnGpu(state, total_sum, LogicalType::DOUBLE);
    DeviceColumn c64 = (total_cnt.logical_type.id() == LogicalTypeId::DOUBLE && total_cnt.dtype == TENZZA_DTYPE_F64) ? ShareColumn(total_cnt) : CastColumnOnGpu(state, total_cnt, LogicalType::DOUBLE);
    TenzzaExprProgramDesc p{}; p.num_instructions = 9u; p.output_reg = 8u; p.output_dtype = TENZZA_DTYPE_F64; p.num_inputs = 2u; p.max_live_regs = 9u;
    int64_t zbits = 0LL, obits = 0LL; const double dz = 0.0, d1 = 1.0; std::memcpy(&zbits, &dz, 8u); std::memcpy(&obits, &d1, 8u);
    ops_detail::SetJoinInstr(p.instructions[0], TENZZA_EOP_COLUMN, 0, 0, 0, 0, TENZZA_DTYPE_F64);
    ops_detail::SetJoinInstr(p.instructions[1], TENZZA_EOP_COLUMN, 1, 1, 0, 0, TENZZA_DTYPE_F64);
    ops_detail::SetJoinInstr(p.instructions[2], TENZZA_EOP_CONSTANT, 2, 0, 0, 0, TENZZA_DTYPE_F64, zbits);
    ops_detail::SetJoinInstr(p.instructions[3], TENZZA_EOP_CONSTANT, 3, 0, 0, 0, TENZZA_DTYPE_F64, obits);
    ops_detail::SetJoinInstr(p.instructions[4], TENZZA_EOP_GREATER_THAN, 4, 1, 2, 0, TENZZA_DTYPE_BOOL);
    ops_detail::SetJoinInstr(p.instructions[5], TENZZA_EOP_CASE_WHEN, 5, 4, 1, 3, TENZZA_DTYPE_F64);
    ops_detail::SetJoinInstr(p.instructions[6], TENZZA_EOP_DIVIDE, 6, 0, 5, 0, TENZZA_DTYPE_F64);
    ops_detail::SetJoinInstr(p.instructions[7], TENZZA_EOP_CONSTANT, 7, 0, 0, 0, TENZZA_DTYPE_F64); p.instructions[7].flags = static_cast<uint8_t>(TENZZA_EXPR_INSTR_FLAG_CONST_NULL);
    ops_detail::SetJoinInstr(p.instructions[8], TENZZA_EOP_CASE_WHEN, 8, 4, 6, 7, TENZZA_DTYPE_F64);
    std::vector<const DeviceColumn *> ins(2u); ins[0] = &s64; ins[1] = &c64;
    return RunCompiledProgramOnGpu(state, p, ins, LogicalType::DOUBLE);
}

DeviceTable ExecuteAggregateProducerIsolated(ExecRuntimeState &state, const ExecNode &agg_node) {
    ScopedSuppressDagCteCache sup(state); ScopedSuppressActiveSipBlooms ssip(state);
    cte_delim_detail::ScopedCteActivePlanGuard rp(state, nullptr);
    DeviceTable res; if (!TryExecuteCustomDistinctAggregateNode(state, agg_node, res, nullptr)) res = ExecuteAggregateNode(state, agg_node);
    return res;
}

bool TryExecuteRollupAggFromCachedProducerDepth(ExecRuntimeState &state, const ExecNode &node,
                                                const DagSubtreeBinding &binding, DagCteCache &cache,
                                                DeviceTable &out_table, int depth) {
    if (depth > 16 || !state.forced_variant.empty() || !binding.is_rollup_consumer ||
        !binding.rollup_producer || node.kind != ExecNodeKind::AGGREGATE) return false;
    const size_t ng = node.groups.size(), na = node.expressions.size();
    if (binding.rollup_group_cols.size() != ng || binding.rollup_agg_ops.size() != na ||
        node.output_types.size() != ng + na || node.output_bindings.size() != node.output_types.size()) return false;
    const ExecNode &prod = *binding.rollup_producer;
    const DagSubtreeBinding *pb = cache.FindBinding(prod);
    if (!pb) return false;

    DeviceTable ptbl;
    bool have = (pb->group_key != 0ULL && cache.TryFetchShared(*pb, prod, ptbl));
    if (!have) {
        if (pb->is_rollup_consumer) have = TryExecuteRollupAggFromCachedProducerDepth(state, prod, *pb, cache, ptbl, depth + 1);
        else if (pb->superset_template) have = TryExecuteSubsumedAggSuperset(state, prod, *pb, cache, ptbl);
        else if (pb->group_key != 0ULL) have = cte_delim_detail::PublishDagTableViaRegistry(state, pb->group_key, cache, ExecuteAggregateProducerIsolated(state, prod), ptbl);
    }
    if (!have) return false;
    EnsureHostTableUploadedToGpu(state, ptbl);
    if (ptbl.has_filter_bitmask) EnsureCompactedOnGpu(ptbl, state.device_id);
    for (size_t g = 0u; g < ng; ++g) if (binding.rollup_group_cols[g] >= ptbl.columns.size() || ptbl.columns[binding.rollup_group_cols[g]].logical_type != node.output_types[g]) return false;
    for (size_t a = 0u; a < na; ++a) {
        const auto &sp = binding.rollup_agg_ops[a];
        if (!node.expressions[a] || node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE || sp.src_col_idx >= ptbl.columns.size()) return false;
        if (sp.kind == RollupAggKind::AVG_FROM_SUM_COUNT && sp.src_count_col_idx >= ptbl.columns.size()) return false;
    }
    if (ptbl.row_count == 0ULL) {
        if (ng > 0u) out_table = ops_detail::MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id);
        else {
            DeviceTable zr; zr.row_count = 1ULL; zr.device_id = state.device_id; zr.bindings = node.output_bindings;
            for (size_t a = 0u; a < na; ++a)
                zr.columns.push_back(binding.rollup_agg_ops[a].kind == RollupAggKind::SUM_OF_COUNT
                    ? MakeConstantColumnOnGpu(Value::BIGINT(0), node.output_types[a], 1ULL, state.device_id)
                    : MakeAllNullColumnOnGpu(node.output_types[a], 1ULL, state.device_id));
            out_table = std::move(zr);
        }
        if (binding.group_key != 0ULL) cache.StoreShared(binding.group_key, out_table);
        return true;
    }

    ExecNode ragg; ragg.kind = ExecNodeKind::AGGREGATE; ragg.original_type = LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY;
    ragg.group_index = node.group_index; ragg.aggregate_index = node.aggregate_index; ragg.groupings_index = node.groupings_index;
    ragg.has_estimated_cardinality = true;
    ragg.estimated_cardinality = node.has_estimated_cardinality ? std::min<uint64_t>(node.estimated_cardinality, ptbl.row_count) : ptbl.row_count;
    for (size_t g = 0u; g < ng; ++g) {
        ragg.groups.push_back(make_uniq<BoundReferenceExpression>(node.output_types[g], static_cast<idx_t>(binding.rollup_group_cols[g])));
        ragg.output_types.push_back(node.output_types[g]); ragg.output_bindings.push_back(ColumnBinding(ragg.group_index, static_cast<idx_t>(g)));
    }
    struct PostPlan { RollupAggKind kind; size_t ca, cb; LogicalType tt; };
    std::vector<PostPlan> plans; plans.reserve(na); size_t nc = ng; idx_t nb = 0;
    auto push_agg = [&](const BoundAggregateExpression &orig, const char *fn, const LogicalType &it, size_t si, const LogicalType &ot, TenzzaAggOpKind op) -> size_t {
        unique_ptr<Expression> eu = orig.Copy(); auto &ba = eu->Cast<BoundAggregateExpression>();
        ba.function.name = fn; ba.aggr_type = AggregateType::NON_DISTINCT; ba.return_type = ot;
        ba.filter.reset(); ba.order_bys.reset(); ba.bind_info.reset(); ba.children.clear();
        ba.children.push_back(make_uniq<BoundReferenceExpression>(it, static_cast<idx_t>(si)));
        ExecExtendedAggSpec es; es.agg_op = op; es.is_extended_op = false; es.is_distinct = false;
        ragg.expressions.push_back(std::move(eu)); ragg.extended_agg_specs.push_back(es);
        ragg.output_types.push_back(ot); ragg.output_bindings.push_back(ColumnBinding(ragg.aggregate_index, nb++));
        return nc++;
    };
    for (size_t a = 0u; a < na; ++a) {
        const auto &orig = node.expressions[a]->Cast<BoundAggregateExpression>();
        const auto &sp = binding.rollup_agg_ops[a]; const LogicalType &tt = node.output_types[ng + a], &it = ptbl.columns[sp.src_col_idx].logical_type;
        PostPlan pp{sp.kind, 0u, 0u, tt};
        if (sp.kind == RollupAggKind::SUM_OF_COUNT) pp.ca = push_agg(orig, "sum", it, sp.src_col_idx, LogicalType::HUGEINT, TENZZA_AGG_OP_SUM_I128);
        else if (sp.kind == RollupAggKind::SUM) { const bool fp = (tt.id() == LogicalTypeId::DOUBLE || tt.id() == LogicalTypeId::FLOAT); pp.ca = push_agg(orig, "sum", it, sp.src_col_idx, tt, fp ? TENZZA_AGG_OP_SUM_F64 : TENZZA_AGG_OP_SUM_I128); }
        else if (sp.kind == RollupAggKind::MIN || sp.kind == RollupAggKind::MAX) { const bool m = (sp.kind == RollupAggKind::MIN); pp.ca = push_agg(orig, m ? "min" : "max", it, sp.src_col_idx, tt, m ? TENZZA_AGG_OP_MIN : TENZZA_AGG_OP_MAX); }
        else if (sp.kind == RollupAggKind::AVG_FROM_SUM_COUNT) {
            const bool fp = (it.id() == LogicalTypeId::DOUBLE || it.id() == LogicalTypeId::FLOAT);
            pp.ca = push_agg(orig, "sum", it, sp.src_col_idx, it, fp ? TENZZA_AGG_OP_SUM_F64 : TENZZA_AGG_OP_SUM_I128);
            pp.cb = push_agg(orig, "sum", ptbl.columns[sp.src_count_col_idx].logical_type, sp.src_count_col_idx, LogicalType::HUGEINT, TENZZA_AGG_OP_SUM_I128);
        } else return false;
        plans.push_back(pp);
    }

    DeviceTable merged;
    { ScopedSuppressDagCteCache sup(state); ScopedSuppressActiveSipBlooms ssip(state); cte_delim_detail::ScopedCteActivePlanGuard rp(state, nullptr); merged = ExecuteAggregateNodeOnTable(state, ragg, std::move(ptbl)); }
    DeviceTable ft; ft.row_count = merged.row_count; ft.device_id = state.device_id; ft.bindings = node.output_bindings; ft.columns.reserve(ng + na);
    for (size_t g = 0u; g < ng; ++g) ft.columns.push_back(std::move(merged.columns[g]));
    for (size_t a = 0u; a < na; ++a) {
        DeviceColumn col = (plans[a].kind == RollupAggKind::AVG_FROM_SUM_COUNT) ? ComputeRollupAvgDivOnGpu(state, merged.columns[plans[a].ca], merged.columns[plans[a].cb]) : std::move(merged.columns[plans[a].ca]);
        if (col.logical_type != plans[a].tt) col = CastColumnOnGpu(state, col, plans[a].tt);
        ft.columns.push_back(std::move(col));
    }
    if (binding.group_key != 0ULL) return cte_delim_detail::PublishDagTableViaRegistry(state, binding.group_key, cache, std::move(ft), out_table);
    out_table = std::move(ft); return true;
}

} // namespace

DagCteCache::DagCteCache(DagCtePlanSummary summary) : summary_(std::move(summary)), hits_(0ULL), misses_(0ULL), cse_hits_(0ULL) {}
DagCteCache::~DagCteCache() { Clear(); }
const DagSubtreeBinding *DagCteCache::FindBinding(const ExecNode &node) const {
    auto it = summary_.bindings.find(&node); return (it == summary_.bindings.end()) ? nullptr : &it->second;
}
bool DagCteCache::TryFetchShared(const DagSubtreeBinding &binding, const ExecNode &node, DeviceTable &out_table) {
    if (binding.group_key == 0ULL) return false;
    auto it = cached_tables_.find(binding.group_key);
    if (it == cached_tables_.end() || !cte_delim_detail::ProjectSharedTableForConsumer(it->second, binding, node, out_table)) { ++misses_; return false; }
    ++hits_; return true;
}
void DagCteCache::StoreShared(uint64_t group_key, const DeviceTable &table) { if (group_key != 0ULL) cached_tables_[group_key] = ShareDeviceTableZeroCopy(table); }
bool DagCteCache::TryFetchCseColumn(uint64_t sk, uint64_t ek, DeviceColumn &out_col, const Expression *vexpr) {
    if (!sk || !ek) return false;
    auto sit = cse_cols_.find(sk); if (sit == cse_cols_.end()) return false;
    auto cit = sit->second.find(ek); if (cit == sit->second.end()) return false;
    if (vexpr && (!cit->second.expr || !cit->second.expr->Equals(*vexpr))) return false;
    out_col = ShareColumn(cit->second.col); ++cse_hits_; return true;
}
void DagCteCache::StoreCseColumn(uint64_t sk, uint64_t ek, const DeviceColumn &col, const Expression *vexpr) {
    if (!sk || !ek) return;
    CseEntry &e = cse_cols_[sk][ek]; e.expr = vexpr; e.col = ShareColumn(col);
}
void DagCteCache::Clear() { cached_tables_.clear(); cse_cols_.clear(); }
DeviceTable DagCteCache::ShareDeviceTableZeroCopy(const DeviceTable &src) { return ShareTable(src); }

bool TryExecuteSubsumedAggSuperset(ExecRuntimeState &state, const ExecNode &node,
                                   const DagSubtreeBinding &binding, DagCteCache &cache, DeviceTable &out_table) {
    if (binding.group_key == 0ULL || !binding.superset_template || node.kind != ExecNodeKind::AGGREGATE) return false;
    if (cache.TryFetchShared(binding, node, out_table)) return true;
    const ExecNode &tpl = *binding.superset_template;
    if (tpl.kind != ExecNodeKind::AGGREGATE) return false;

    struct Member { const ExecNode *node; const DagSubtreeBinding *binding; };
    std::vector<Member> members;
    for (auto it = cache.Summary().bindings.begin(); it != cache.Summary().bindings.end(); ++it)
        if (it->second.group_key == binding.group_key) members.push_back(Member{it->first, &it->second});
    if (members.empty()) return false;

    const size_t ng = tpl.groups.size(); size_t max_c = ng; uint64_t max_card = 0ULL; bool has_card = false;
    for (size_t m = 0u; m < members.size(); ++m) {
        const ExecNode *mn = members[m].node; const auto *mb = members[m].binding;
        if (!mn || mn->kind != ExecNodeKind::AGGREGATE || mn->groups.size() != ng || mb->output_col_map.size() != ng + mn->expressions.size()) return false;
        if (mn->has_estimated_cardinality) { has_card = true; max_card = std::max<uint64_t>(max_card, mn->estimated_cardinality); }
        for (size_t i = 0u; i < mb->output_col_map.size(); ++i) max_c = std::max<size_t>(max_c, static_cast<size_t>(mb->output_col_map[i]) + 1u);
    }

    const DagSubtreeBinding *tb = cache.FindBinding(tpl); bool tpl_full = (tb != nullptr);
    for (size_t m = 0u; m < members.size() && tpl_full; ++m)
        for (size_t i = 0u; i < members[m].binding->output_col_map.size(); ++i) {
            const size_t s = static_cast<size_t>(members[m].binding->output_col_map[i]);
            if (s >= tpl.output_types.size() || s >= tb->output_col_map.size() || static_cast<size_t>(tb->output_col_map[s]) != s) { tpl_full = false; break; }
        }
    if (tpl_full)
        return cte_delim_detail::PublishDagTableViaRegistry(state, binding.group_key, cache, ExecuteAggregateProducerIsolated(state, tpl), out_table, &binding, &node);

    std::vector<ast_analysis::AggSlotSource> srcs(max_c - ng);
    for (size_t m = 0u; m < members.size(); ++m) {
        const ExecNode *mn = members[m].node; const auto &cmap = members[m].binding->output_col_map;
        for (size_t a = 0u; a < mn->expressions.size(); ++a) {
            const size_t ci = static_cast<size_t>(cmap[ng + a]);
            if (ci < ng || ci >= max_c) return false;
            if (!srcs[ci - ng].owner) { srcs[ci - ng].owner = mn; srcs[ci - ng].agg_idx = a; }
        }
    }
    for (size_t u = 0u; u < srcs.size(); ++u) if (!srcs[u].owner) return false;

    ExecNode sup_agg;
    if (!ast_analysis::BuildSynthesizedBaseScanSuperset(tpl, srcs, max_card, has_card, sup_agg) &&
        !ast_analysis::BuildSynthesizedChildSharedSuperset(tpl, srcs, max_card, has_card, sup_agg)) return false;
    return cte_delim_detail::PublishDagTableViaRegistry(state, binding.group_key, cache, ExecuteAggregateProducerIsolated(state, sup_agg), out_table, &binding, &node);
}

bool TryExecuteRollupAggFromCachedProducer(ExecRuntimeState &state, const ExecNode &node,
                                           const DagSubtreeBinding &binding, DagCteCache &cache, DeviceTable &out_table) {
    return TryExecuteRollupAggFromCachedProducerDepth(state, node, binding, cache, out_table, 0);
}

} // namespace tenzza
} // namespace duckdb
