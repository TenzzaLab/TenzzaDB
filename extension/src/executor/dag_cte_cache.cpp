// SPDX-License-Identifier: Apache-2.0
// Plan-Scoped DAG CTE & Structural Subtree Sharing Cache + Cross-Projection CSE Cache +
// Aggregate-Superset Subsumption Runtime Executor.
// Shares materialized GPU DeviceTables zero-copy via ref-counted DeviceBuffer::Share().
// Strict -std=c++11.

#include "executor/dag_cte_cache.hpp"

#include "abi/column_bridge.hpp"
#include "executor/chunked_varchar_ops.hpp"
#include "executor/expr_eval.hpp"
#include "executor/fragment_executor.hpp"
#include "executor/ops_agg_distinct_ext.hpp"
#include "executor/ops_internal.hpp"
#include "storage/tzdb_store.hpp"
#include "storage/tzdb_table_function.hpp"

#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <set>
#include <unordered_map>
#include <utility>
#include <vector>

namespace duckdb {
namespace tenzza {

namespace {

uint64_t PackBindingKeyCache(const ColumnBinding &b) {
    return (static_cast<uint64_t>(b.table_index) << 32) ^ static_cast<uint64_t>(b.column_index);
}

struct ScopedSuppressDagCteCache {
    ExecRuntimeState &state;
    DagCteCache *saved;

    explicit ScopedSuppressDagCteCache(ExecRuntimeState &st)
        : state(st), saved(st.dag_cte_cache) {
        state.dag_cte_cache = nullptr;
    }
    ~ScopedSuppressDagCteCache() {
        state.dag_cte_cache = saved;
    }

    ScopedSuppressDagCteCache(const ScopedSuppressDagCteCache &) = delete;
    ScopedSuppressDagCteCache &operator=(const ScopedSuppressDagCteCache &) = delete;
};

// Projects `src` into `out_table` according to `binding.output_col_map` (or 1:1 if empty),
// sharing every GPU buffer zero-copy and remapping column bindings to `node.output_bindings`.
bool ProjectCachedTableForConsumer(const DeviceTable &src,
                                   const DagSubtreeBinding &binding,
                                   const ExecNode &node,
                                   DeviceTable &out_table) {
    if (binding.output_col_map.empty()) {
        if (src.columns.size() != node.output_bindings.size() ||
            src.columns.size() != node.output_types.size()) {
            return false;
        }
        for (size_t i = 0u; i < src.columns.size(); ++i) {
            if (src.columns[i].logical_type != node.output_types[i]) {
                return false;
            }
        }
        DeviceTable shared = DagCteCache::ShareDeviceTableZeroCopy(src);
        shared.bindings = node.output_bindings;
        out_table = std::move(shared);
        return true;
    }

    if (binding.output_col_map.size() != node.output_bindings.size() ||
        binding.output_col_map.size() != node.output_types.size()) {
        return false;
    }
    for (size_t i = 0u; i < binding.output_col_map.size(); ++i) {
        const idx_t src_idx = binding.output_col_map[i];
        if (src_idx >= src.columns.size() ||
            src.columns[static_cast<size_t>(src_idx)].logical_type != node.output_types[i]) {
            return false;
        }
    }

    DeviceTable sliced;
    sliced.row_count = src.row_count;
    sliced.device_id = src.device_id;
    sliced.bindings = node.output_bindings;
    sliced.has_filter_bitmask = src.has_filter_bitmask;
    if (src.has_filter_bitmask) {
        sliced.filter_bitmask = src.filter_bitmask.Share();
        sliced.has_filter_surviving_count = src.has_filter_surviving_count;
        sliced.filter_surviving_count = src.filter_surviving_count;
        if (!src.filter_surviving_row_ids.Empty()) {
            sliced.filter_surviving_row_ids = src.filter_surviving_row_ids.Share();
        }
    }
    sliced.columns.reserve(binding.output_col_map.size());
    for (size_t i = 0u; i < binding.output_col_map.size(); ++i) {
        const size_t src_idx = static_cast<size_t>(binding.output_col_map[i]);
        sliced.columns.push_back(ShareColumn(src.columns[src_idx]));
    }
    out_table = std::move(sliced);
    return true;
}

bool InlineSlotExprsCache(unique_ptr<Expression> &expr_ptr,
                          const std::unordered_map<uint64_t, uint32_t> &bind_to_slot,
                          const std::vector<unique_ptr<Expression>> &slot_exprs,
                          int depth) {
    if (depth > 96 || !expr_ptr) {
        return false;
    }
    const ExpressionClass cls = expr_ptr->GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr_ptr->Cast<BoundColumnRefExpression>();
        if (cr.depth != 0) {
            return false;
        }
        std::unordered_map<uint64_t, uint32_t>::const_iterator it =
            bind_to_slot.find(PackBindingKeyCache(cr.binding));
        if (it == bind_to_slot.end() || it->second >= slot_exprs.size() ||
            !slot_exprs[it->second]) {
            return false;
        }
        expr_ptr = slot_exprs[it->second]->Copy();
        return true;
    }
    if (cls == ExpressionClass::BOUND_REF) {
        const BoundReferenceExpression &br = expr_ptr->Cast<BoundReferenceExpression>();
        if (br.index >= slot_exprs.size() || !slot_exprs[br.index]) {
            return false;
        }
        expr_ptr = slot_exprs[br.index]->Copy();
        return true;
    }
    bool ok = true;
    ExpressionIterator::EnumerateChildren(*expr_ptr, [&](unique_ptr<Expression> &child) {
        if (ok && !InlineSlotExprsCache(child, bind_to_slot, slot_exprs, depth + 1)) {
            ok = false;
        }
    });
    return ok;
}

struct BaseScanInputLineage {
    const ExecNode *scan;
    std::vector<unique_ptr<Expression>> slot_exprs;
    std::unordered_map<uint64_t, uint32_t> bind_to_slot;
    std::vector<unique_ptr<Expression>> inlined_scan_exprs;
    std::vector<unique_ptr<Expression>> inlined_filter_exprs;

    BaseScanInputLineage() : scan(nullptr) {}
};

bool ExtractBaseScanInputLineage(const ExecNode &agg_node, BaseScanInputLineage &out) {
    out = BaseScanInputLineage();
    if (agg_node.children.size() != 1u || !agg_node.children[0]) {
        return false;
    }
    std::vector<const ExecNode *> chain;
    const ExecNode *cur = agg_node.children[0].get();
    while (cur != nullptr && chain.size() < 6u &&
           (cur->kind == ExecNodeKind::FILTER || cur->kind == ExecNodeKind::PROJECTION)) {
        if (cur->children.size() != 1u || !cur->children[0]) {
            return false;
        }
        if (cur->kind == ExecNodeKind::PROJECTION && cur->is_scalar_subquery_error_guard) {
            return false;
        }
        if (cur->kind == ExecNodeKind::FILTER && cur->has_qualify_topk) {
            return false;
        }
        chain.push_back(cur);
        cur = cur->children[0].get();
    }
    if (!cur || cur->kind != ExecNodeKind::SEQ_SCAN || !cur->table_function.projection_pushdown) {
        return false;
    }
    const ExecNode &scan = *cur;
    const bool use_proj = !scan.projection_ids.empty();
    const size_t n_scan_out = scan.output_bindings.size();
    if (n_scan_out == 0u || scan.output_types.size() != n_scan_out) {
        return false;
    }

    std::vector<unique_ptr<Expression>> cur_slots;
    cur_slots.reserve(n_scan_out);
    std::unordered_map<uint64_t, uint32_t> cur_bmap;
    for (size_t i = 0u; i < n_scan_out; ++i) {
        const idx_t rel = use_proj ? scan.projection_ids[i] : static_cast<idx_t>(i);
        if (rel >= scan.column_ids.size()) {
            return false;
        }
        const ColumnIndex &ci = scan.column_ids[rel];
        if (ci.IsEmptyColumn()) {
            cur_slots.push_back(nullptr);
            continue;
        }
        if (ci.IsVirtualColumn() || ci.IsRowIdColumn() || !ci.GetChildIndexes().empty()) {
            return false;
        }
        const idx_t phys = ci.GetPrimaryIndex();
        if (phys >= scan.scan_returned_types.size()) {
            return false;
        }
        cur_slots.push_back(
            make_uniq<BoundReferenceExpression>(scan.scan_returned_types[phys], phys));
        cur_bmap[PackBindingKeyCache(scan.output_bindings[i])] = static_cast<uint32_t>(i);
    }

    for (size_t i = 0u; i < scan.expressions.size(); ++i) {
        if (!scan.expressions[i]) {
            continue;
        }
        unique_ptr<Expression> cp = scan.expressions[i]->Copy();
        if (!InlineSlotExprsCache(cp, cur_bmap, cur_slots, 0)) {
            return false;
        }
        out.inlined_scan_exprs.push_back(std::move(cp));
    }

    for (size_t idx = chain.size(); idx > 0u; --idx) {
        const ExecNode &stage = *chain[idx - 1u];
        if (stage.kind == ExecNodeKind::FILTER) {
            for (size_t e = 0u; e < stage.expressions.size(); ++e) {
                if (!stage.expressions[e]) {
                    return false;
                }
                unique_ptr<Expression> cp = stage.expressions[e]->Copy();
                if (!InlineSlotExprsCache(cp, cur_bmap, cur_slots, 0)) {
                    return false;
                }
                out.inlined_filter_exprs.push_back(std::move(cp));
            }
            if (!stage.projection_map.empty()) {
                std::vector<unique_ptr<Expression>> next_slots;
                next_slots.reserve(stage.projection_map.size());
                for (size_t p = 0u; p < stage.projection_map.size(); ++p) {
                    const idx_t src = stage.projection_map[p];
                    if (src >= cur_slots.size() || !cur_slots[src]) {
                        return false;
                    }
                    next_slots.push_back(cur_slots[src]->Copy());
                }
                cur_slots = std::move(next_slots);
            }
            if (stage.output_bindings.size() != cur_slots.size()) {
                return false;
            }
            cur_bmap.clear();
            for (size_t i = 0u; i < stage.output_bindings.size(); ++i) {
                cur_bmap[PackBindingKeyCache(stage.output_bindings[i])] = static_cast<uint32_t>(i);
            }
        } else if (stage.kind == ExecNodeKind::PROJECTION) {
            if (stage.expressions.size() != stage.output_bindings.size()) {
                return false;
            }
            std::vector<unique_ptr<Expression>> next_slots;
            next_slots.reserve(stage.expressions.size());
            for (size_t e = 0u; e < stage.expressions.size(); ++e) {
                if (!stage.expressions[e]) {
                    return false;
                }
                unique_ptr<Expression> cp = stage.expressions[e]->Copy();
                if (!InlineSlotExprsCache(cp, cur_bmap, cur_slots, 0)) {
                    return false;
                }
                next_slots.push_back(std::move(cp));
            }
            cur_slots = std::move(next_slots);
            cur_bmap.clear();
            for (size_t i = 0u; i < stage.output_bindings.size(); ++i) {
                cur_bmap[PackBindingKeyCache(stage.output_bindings[i])] = static_cast<uint32_t>(i);
            }
        }
    }

    out.scan = &scan;
    out.slot_exprs = std::move(cur_slots);
    out.bind_to_slot = std::move(cur_bmap);
    return true;
}

void CollectPhysRefsFromExpr(const Expression &expr, std::set<idx_t> &phys_out) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_REF) {
        phys_out.insert(expr.Cast<BoundReferenceExpression>().index);
        return;
    }
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        CollectPhysRefsFromExpr(child, phys_out);
    });
}

bool RewritePhysRefToBoundColRef(unique_ptr<Expression> &expr_ptr,
                                 idx_t table_index,
                                 const std::unordered_map<idx_t, idx_t> &phys_to_slot,
                                 bool emit_bound_ref) {
    if (!expr_ptr) {
        return false;
    }
    if (expr_ptr->GetExpressionClass() == ExpressionClass::BOUND_REF) {
        const BoundReferenceExpression &br = expr_ptr->Cast<BoundReferenceExpression>();
        std::unordered_map<idx_t, idx_t>::const_iterator it = phys_to_slot.find(br.index);
        if (it == phys_to_slot.end()) {
            return false;
        }
        if (emit_bound_ref) {
            expr_ptr = make_uniq<BoundReferenceExpression>(br.return_type, it->second);
        } else {
            expr_ptr = make_uniq<BoundColumnRefExpression>(
                br.return_type, ColumnBinding(table_index, it->second));
        }
        return true;
    }
    bool ok = true;
    ExpressionIterator::EnumerateChildren(*expr_ptr, [&](unique_ptr<Expression> &child) {
        if (ok && !RewritePhysRefToBoundColRef(child, table_index, phys_to_slot, emit_bound_ref)) {
            ok = false;
        }
    });
    return ok;
}

bool RemapBindingsByChildSlot(unique_ptr<Expression> &expr_ptr,
                              const std::unordered_map<uint64_t, uint32_t> &src_bind_to_slot,
                              const vector<ColumnBinding> &dst_child_bindings) {
    if (!expr_ptr) {
        return false;
    }
    if (expr_ptr->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        BoundColumnRefExpression &cr = expr_ptr->Cast<BoundColumnRefExpression>();
        if (cr.depth != 0) {
            return false;
        }
        std::unordered_map<uint64_t, uint32_t>::const_iterator it =
            src_bind_to_slot.find(PackBindingKeyCache(cr.binding));
        if (it == src_bind_to_slot.end() || it->second >= dst_child_bindings.size()) {
            return false;
        }
        cr.binding = dst_child_bindings[it->second];
        return true;
    }
    bool ok = true;
    ExpressionIterator::EnumerateChildren(*expr_ptr, [&](unique_ptr<Expression> &child) {
        if (ok && !RemapBindingsByChildSlot(child, src_bind_to_slot, dst_child_bindings)) {
            ok = false;
        }
    });
    return ok;
}

struct AggSlotSource {
    const ExecNode *owner;
    size_t agg_idx;

    AggSlotSource() : owner(nullptr), agg_idx(0u) {}
};

bool BuildSynthesizedBaseScanSuperset(const ExecNode &template_node,
                                      const std::vector<AggSlotSource> &agg_sources,
                                      uint64_t max_est_card,
                                      bool has_est_card,
                                      ExecNode &sup_agg_out) {
    BaseScanInputLineage tpl_lin;
    if (!ExtractBaseScanInputLineage(template_node, tpl_lin) || tpl_lin.scan == nullptr) {
        return false;
    }
    const ExecNode &tpl_scan = *tpl_lin.scan;
    if (!tpl_scan.bind_data) {
        return false;
    }

    // Extract lineage for each distinct owner member referenced by `agg_sources`.
    std::unordered_map<const ExecNode *, BaseScanInputLineage> owner_lineages;
    for (size_t u = 0u; u < agg_sources.size(); ++u) {
        const ExecNode *owner = agg_sources[u].owner;
        if (owner == nullptr) {
            return false;
        }
        if (owner != &template_node && owner_lineages.find(owner) == owner_lineages.end()) {
            BaseScanInputLineage lin;
            if (!ExtractBaseScanInputLineage(*owner, lin) || lin.scan == nullptr) {
                return false;
            }
            owner_lineages[owner] = std::move(lin);
        }
    }

    // Inline group expressions and merged aggregate expressions onto physical columns.
    std::vector<unique_ptr<Expression>> inlined_groups;
    inlined_groups.reserve(template_node.groups.size());
    for (size_t g = 0u; g < template_node.groups.size(); ++g) {
        if (!template_node.groups[g]) {
            return false;
        }
        unique_ptr<Expression> cp = template_node.groups[g]->Copy();
        if (!InlineSlotExprsCache(cp, tpl_lin.bind_to_slot, tpl_lin.slot_exprs, 0)) {
            return false;
        }
        inlined_groups.push_back(std::move(cp));
    }

    std::vector<unique_ptr<Expression>> inlined_aggs;
    std::vector<ExecExtendedAggSpec> merged_ext_specs;
    inlined_aggs.reserve(agg_sources.size());
    merged_ext_specs.reserve(agg_sources.size());
    for (size_t u = 0u; u < agg_sources.size(); ++u) {
        const ExecNode *owner = agg_sources[u].owner;
        const size_t aidx = agg_sources[u].agg_idx;
        if (aidx >= owner->expressions.size() || !owner->expressions[aidx] ||
            aidx >= owner->extended_agg_specs.size()) {
            return false;
        }
        const BaseScanInputLineage &lin =
            (owner == &template_node) ? tpl_lin : owner_lineages[owner];
        unique_ptr<Expression> cp = owner->expressions[aidx]->Copy();
        if (!InlineSlotExprsCache(cp, lin.bind_to_slot, lin.slot_exprs, 0)) {
            return false;
        }
        inlined_aggs.push_back(std::move(cp));
        merged_ext_specs.push_back(owner->extended_agg_specs[aidx]);
    }

    // Collect union of all required physical base columns.
    std::set<idx_t> phys_set;
    if (tpl_scan.table_filters) {
        for (std::map<idx_t, unique_ptr<TableFilter>>::const_iterator it =
                 tpl_scan.table_filters->filters.begin();
             it != tpl_scan.table_filters->filters.end(); ++it) {
            if (it->first >= tpl_scan.column_ids.size()) {
                return false;
            }
            const ColumnIndex &ci = tpl_scan.column_ids[it->first];
            if (ci.IsVirtualColumn() || !ci.GetChildIndexes().empty()) {
                return false;
            }
            phys_set.insert(ci.GetPrimaryIndex());
        }
    }
    for (size_t i = 0u; i < tpl_lin.inlined_scan_exprs.size(); ++i) {
        CollectPhysRefsFromExpr(*tpl_lin.inlined_scan_exprs[i], phys_set);
    }
    for (size_t i = 0u; i < tpl_lin.inlined_filter_exprs.size(); ++i) {
        CollectPhysRefsFromExpr(*tpl_lin.inlined_filter_exprs[i], phys_set);
    }
    for (size_t g = 0u; g < inlined_groups.size(); ++g) {
        CollectPhysRefsFromExpr(*inlined_groups[g], phys_set);
    }
    for (size_t u = 0u; u < inlined_aggs.size(); ++u) {
        CollectPhysRefsFromExpr(*inlined_aggs[u], phys_set);
    }
    if (phys_set.empty()) {
        for (size_t i = 0u; i < tpl_scan.column_ids.size(); ++i) {
            const ColumnIndex &ci = tpl_scan.column_ids[i];
            if (!ci.IsVirtualColumn() && !ci.IsRowIdColumn() && !ci.IsEmptyColumn() &&
                ci.GetPrimaryIndex() < tpl_scan.scan_returned_types.size()) {
                phys_set.insert(ci.GetPrimaryIndex());
                break;
            }
        }
    }
    if (phys_set.empty()) {
        return false;
    }

    // Construct unified SEQ_SCAN over the union of physical columns.
    shared_ptr<ExecNode> sup_scan = make_shared_ptr<ExecNode>();
    sup_scan->kind = ExecNodeKind::SEQ_SCAN;
    sup_scan->original_type = LogicalOperatorType::LOGICAL_GET;
    sup_scan->table_index = tpl_scan.table_index;
    sup_scan->table_function = tpl_scan.table_function;
    sup_scan->table_function.filter_prune = false;
    try {
        sup_scan->bind_data = tpl_scan.bind_data->Copy();
    } catch (...) {
        return false;
    }
    sup_scan->scan_returned_types = tpl_scan.scan_returned_types;
    sup_scan->has_estimated_cardinality = tpl_scan.has_estimated_cardinality;
    sup_scan->estimated_cardinality = tpl_scan.estimated_cardinality;

    std::unordered_map<idx_t, idx_t> phys_to_slot;
    idx_t next_slot = 0;
    for (std::set<idx_t>::const_iterator it = phys_set.begin(); it != phys_set.end(); ++it) {
        const idx_t phys = *it;
        if (phys >= tpl_scan.scan_returned_types.size()) {
            return false;
        }
        phys_to_slot[phys] = next_slot;
        sup_scan->column_ids.push_back(ColumnIndex(phys));
        sup_scan->output_bindings.push_back(ColumnBinding(sup_scan->table_index, next_slot));
        sup_scan->output_types.push_back(tpl_scan.scan_returned_types[phys]);
        ++next_slot;
    }

    if (tpl_scan.table_filters && !tpl_scan.table_filters->filters.empty()) {
        unique_ptr<TableFilterSet> remapped = make_uniq<TableFilterSet>();
        for (std::map<idx_t, unique_ptr<TableFilter>>::const_iterator it =
                 tpl_scan.table_filters->filters.begin();
             it != tpl_scan.table_filters->filters.end(); ++it) {
            if (!it->second) {
                continue;
            }
            const idx_t phys = tpl_scan.column_ids[it->first].GetPrimaryIndex();
            std::unordered_map<idx_t, idx_t>::const_iterator sit = phys_to_slot.find(phys);
            if (sit == phys_to_slot.end()) {
                return false;
            }
            remapped->filters[sit->second] = it->second->Copy();
        }
        sup_scan->table_filters = std::move(remapped);
    }

    for (size_t i = 0u; i < tpl_lin.inlined_scan_exprs.size(); ++i) {
        unique_ptr<Expression> cp = tpl_lin.inlined_scan_exprs[i]->Copy();
        if (!RewritePhysRefToBoundColRef(cp, sup_scan->table_index, phys_to_slot, true)) {
            return false;
        }
        sup_scan->expressions.push_back(std::move(cp));
    }

    shared_ptr<ExecNode> agg_input = sup_scan;
    if (!tpl_lin.inlined_filter_exprs.empty()) {
        shared_ptr<ExecNode> sup_flt = make_shared_ptr<ExecNode>();
        sup_flt->kind = ExecNodeKind::FILTER;
        sup_flt->original_type = LogicalOperatorType::LOGICAL_FILTER;
        sup_flt->output_bindings = sup_scan->output_bindings;
        sup_flt->output_types = sup_scan->output_types;
        sup_flt->has_estimated_cardinality = template_node.children[0]->has_estimated_cardinality;
        sup_flt->estimated_cardinality = template_node.children[0]->estimated_cardinality;
        for (size_t i = 0u; i < tpl_lin.inlined_filter_exprs.size(); ++i) {
            unique_ptr<Expression> cp = tpl_lin.inlined_filter_exprs[i]->Copy();
            if (!RewritePhysRefToBoundColRef(cp, sup_scan->table_index, phys_to_slot, false)) {
                return false;
            }
            sup_flt->expressions.push_back(std::move(cp));
        }
        sup_flt->children.push_back(sup_scan);
        agg_input = sup_flt;
    }

    // Build unified AGGREGATE node.
    sup_agg_out = ExecNode();
    sup_agg_out.kind = ExecNodeKind::AGGREGATE;
    sup_agg_out.original_type = LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY;
    sup_agg_out.group_index = template_node.group_index;
    sup_agg_out.aggregate_index = template_node.aggregate_index;
    sup_agg_out.groupings_index = template_node.groupings_index;
    sup_agg_out.has_estimated_cardinality = has_est_card;
    sup_agg_out.estimated_cardinality = max_est_card;
    sup_agg_out.has_agg_filters = false;
    sup_agg_out.has_grouping_sets = false;
    sup_agg_out.has_extended_aggs = (inlined_groups.size() > TENZZA_AGG_MAX_KEYS);
    sup_agg_out.children.push_back(agg_input);

    sup_agg_out.groups.reserve(inlined_groups.size());
    for (size_t g = 0u; g < inlined_groups.size(); ++g) {
        if (!RewritePhysRefToBoundColRef(inlined_groups[g], sup_scan->table_index, phys_to_slot,
                                         false)) {
            return false;
        }
        sup_agg_out.output_bindings.push_back(
            ColumnBinding(sup_agg_out.group_index, static_cast<idx_t>(g)));
        sup_agg_out.output_types.push_back(inlined_groups[g]->return_type);
        sup_agg_out.groups.push_back(std::move(inlined_groups[g]));
    }

    sup_agg_out.expressions.reserve(inlined_aggs.size());
    sup_agg_out.extended_agg_specs.reserve(merged_ext_specs.size());
    for (size_t u = 0u; u < inlined_aggs.size(); ++u) {
        if (!RewritePhysRefToBoundColRef(inlined_aggs[u], sup_scan->table_index, phys_to_slot,
                                         false)) {
            return false;
        }
        if (merged_ext_specs[u].is_extended_op) {
            sup_agg_out.has_extended_aggs = true;
        }
        sup_agg_out.output_bindings.push_back(
            ColumnBinding(sup_agg_out.aggregate_index, static_cast<idx_t>(u)));
        sup_agg_out.output_types.push_back(inlined_aggs[u]->return_type);
        sup_agg_out.expressions.push_back(std::move(inlined_aggs[u]));
        sup_agg_out.extended_agg_specs.push_back(merged_ext_specs[u]);
    }
    return true;
}

bool BuildSynthesizedChildSharedSuperset(const ExecNode &template_node,
                                         const std::vector<AggSlotSource> &agg_sources,
                                         uint64_t max_est_card,
                                         bool has_est_card,
                                         ExecNode &sup_agg_out) {
    if (template_node.children.size() != 1u || !template_node.children[0]) {
        return false;
    }
    const ExecNode &tpl_child = *template_node.children[0];
    sup_agg_out = ExecNode();
    sup_agg_out.kind = ExecNodeKind::AGGREGATE;
    sup_agg_out.original_type = LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY;
    sup_agg_out.group_index = template_node.group_index;
    sup_agg_out.aggregate_index = template_node.aggregate_index;
    sup_agg_out.groupings_index = template_node.groupings_index;
    sup_agg_out.has_estimated_cardinality = has_est_card;
    sup_agg_out.estimated_cardinality = max_est_card;
    sup_agg_out.has_agg_filters = false;
    sup_agg_out.has_grouping_sets = false;
    sup_agg_out.has_extended_aggs = (template_node.groups.size() > TENZZA_AGG_MAX_KEYS);
    sup_agg_out.children.push_back(template_node.children[0]);

    for (size_t g = 0u; g < template_node.groups.size(); ++g) {
        if (!template_node.groups[g]) {
            return false;
        }
        sup_agg_out.output_bindings.push_back(
            ColumnBinding(sup_agg_out.group_index, static_cast<idx_t>(g)));
        sup_agg_out.output_types.push_back(template_node.groups[g]->return_type);
        sup_agg_out.groups.push_back(template_node.groups[g]->Copy());
    }

    for (size_t u = 0u; u < agg_sources.size(); ++u) {
        const ExecNode *owner = agg_sources[u].owner;
        const size_t aidx = agg_sources[u].agg_idx;
        if (!owner || owner->children.size() != 1u || !owner->children[0] ||
            aidx >= owner->expressions.size() || !owner->expressions[aidx] ||
            aidx >= owner->extended_agg_specs.size()) {
            return false;
        }
        unique_ptr<Expression> cp = owner->expressions[aidx]->Copy();
        if (owner != &template_node) {
            const vector<ColumnBinding> &owner_cb = owner->children[0]->output_bindings;
            if (owner_cb.size() != tpl_child.output_bindings.size()) {
                return false;
            }
            std::unordered_map<uint64_t, uint32_t> owner_bmap;
            for (size_t i = 0u; i < owner_cb.size(); ++i) {
                owner_bmap[PackBindingKeyCache(owner_cb[i])] = static_cast<uint32_t>(i);
            }
            if (!RemapBindingsByChildSlot(cp, owner_bmap, tpl_child.output_bindings)) {
                return false;
            }
        }
        if (owner->extended_agg_specs[aidx].is_extended_op) {
            sup_agg_out.has_extended_aggs = true;
        }
        sup_agg_out.output_bindings.push_back(
            ColumnBinding(sup_agg_out.aggregate_index, static_cast<idx_t>(u)));
        sup_agg_out.output_types.push_back(cp->return_type);
        sup_agg_out.expressions.push_back(std::move(cp));
        sup_agg_out.extended_agg_specs.push_back(owner->extended_agg_specs[aidx]);
    }
    return true;
}

} // namespace

DagCteCache::DagCteCache(DagCtePlanSummary summary)
    : summary_(std::move(summary)), hits_(0ULL), misses_(0ULL), cse_hits_(0ULL) {}

DagCteCache::~DagCteCache() {
    Clear();
}

const DagSubtreeBinding *DagCteCache::FindBinding(const ExecNode &node) const {
    std::unordered_map<const ExecNode *, DagSubtreeBinding>::const_iterator it =
        summary_.bindings.find(&node);
    if (it == summary_.bindings.end()) {
        return nullptr;
    }
    return &it->second;
}

bool DagCteCache::TryFetchShared(const DagSubtreeBinding &binding,
                                 const ExecNode &node,
                                 DeviceTable &out_table) {
    if (binding.group_key == 0ULL) {
        return false;
    }
    std::unordered_map<uint64_t, DeviceTable>::const_iterator it =
        cached_tables_.find(binding.group_key);
    if (it == cached_tables_.end()) {
        ++misses_;
        return false;
    }
    if (!ProjectCachedTableForConsumer(it->second, binding, node, out_table)) {
        ++misses_;
        return false;
    }
    ++hits_;
    return true;
}

void DagCteCache::StoreShared(uint64_t group_key, const DeviceTable &table) {
    if (group_key == 0ULL) {
        return;
    }
    cached_tables_[group_key] = ShareDeviceTableZeroCopy(table);
}

bool DagCteCache::TryFetchCseColumn(uint64_t table_scope_key,
                                    uint64_t expr_key,
                                    DeviceColumn &out_col,
                                    const Expression *verify_expr) {
    if (table_scope_key == 0ULL || expr_key == 0ULL) {
        return false;
    }
    std::unordered_map<uint64_t, std::unordered_map<uint64_t, CseEntry>>::const_iterator sit =
        cse_cols_.find(table_scope_key);
    if (sit == cse_cols_.end()) {
        return false;
    }
    std::unordered_map<uint64_t, CseEntry>::const_iterator cit = sit->second.find(expr_key);
    if (cit == sit->second.end()) {
        return false;
    }
    if (verify_expr != nullptr) {
        if (cit->second.expr == nullptr || !cit->second.expr->Equals(*verify_expr)) {
            return false;
        }
    }
    out_col = ShareColumn(cit->second.col);
    ++cse_hits_;
    return true;
}

void DagCteCache::StoreCseColumn(uint64_t table_scope_key,
                                 uint64_t expr_key,
                                 const DeviceColumn &col,
                                 const Expression *verify_expr) {
    if (table_scope_key == 0ULL || expr_key == 0ULL) {
        return;
    }
    CseEntry &entry = cse_cols_[table_scope_key][expr_key];
    entry.expr = verify_expr;
    entry.col = ShareColumn(col);
}

void DagCteCache::Clear() {
    cached_tables_.clear();
    cse_cols_.clear();
}

DeviceTable DagCteCache::ShareDeviceTableZeroCopy(const DeviceTable &src) {
    return ShareTable(src);
}

bool TryExecuteSubsumedAggSuperset(ExecRuntimeState &state,
                                   const ExecNode &node,
                                   const DagSubtreeBinding &binding,
                                   DagCteCache &cache,
                                   DeviceTable &out_table) {
    if (binding.group_key == 0ULL || binding.superset_template == nullptr ||
        node.kind != ExecNodeKind::AGGREGATE) {
        return false;
    }
    if (cache.TryFetchShared(binding, node, out_table)) {
        return true;
    }

    const ExecNode &template_node = *binding.superset_template;
    if (template_node.kind != ExecNodeKind::AGGREGATE) {
        return false;
    }

    // Collect all members belonging to this subsumed group from the plan summary.
    struct GroupMember {
        const ExecNode *node;
        const DagSubtreeBinding *binding;
    };
    std::vector<GroupMember> members;
    const std::unordered_map<const ExecNode *, DagSubtreeBinding> &all_bindings =
        cache.Summary().bindings;
    for (std::unordered_map<const ExecNode *, DagSubtreeBinding>::const_iterator it =
             all_bindings.begin();
         it != all_bindings.end(); ++it) {
        if (it->second.group_key == binding.group_key) {
            GroupMember gm;
            gm.node = it->first;
            gm.binding = &it->second;
            members.push_back(gm);
        }
    }
    if (members.empty()) {
        return false;
    }

    const size_t num_groups = template_node.groups.size();
    size_t max_col_plus_one = num_groups;
    uint64_t max_est_card = 0ULL;
    bool has_est_card = false;
    for (size_t m = 0u; m < members.size(); ++m) {
        const ExecNode *mn = members[m].node;
        const DagSubtreeBinding *mb = members[m].binding;
        if (!mn || mn->kind != ExecNodeKind::AGGREGATE || mn->groups.size() != num_groups ||
            mb->output_col_map.size() != num_groups + mn->expressions.size()) {
            return false;
        }
        if (mn->has_estimated_cardinality) {
            has_est_card = true;
            max_est_card = std::max<uint64_t>(max_est_card, mn->estimated_cardinality);
        }
        for (size_t i = 0u; i < mb->output_col_map.size(); ++i) {
            const size_t idx = static_cast<size_t>(mb->output_col_map[i]);
            if (idx + 1u > max_col_plus_one) {
                max_col_plus_one = idx + 1u;
            }
        }
    }

    // Case 1: `template_node` itself already computes every column referenced by the group.
    const DagSubtreeBinding *tpl_binding = cache.FindBinding(template_node);
    bool template_is_full_superset = (tpl_binding != nullptr);
    if (template_is_full_superset) {
        for (size_t m = 0u; m < members.size() && template_is_full_superset; ++m) {
            const std::vector<idx_t> &cmap = members[m].binding->output_col_map;
            for (size_t i = 0u; i < cmap.size(); ++i) {
                const size_t slot = static_cast<size_t>(cmap[i]);
                if (slot >= template_node.output_types.size() ||
                    slot >= tpl_binding->output_col_map.size() ||
                    static_cast<size_t>(tpl_binding->output_col_map[slot]) != slot) {
                    template_is_full_superset = false;
                    break;
                }
            }
        }
    }

    if (template_is_full_superset) {
        DeviceTable unified;
        {
            ScopedSuppressDagCteCache suppress(state);
            ScopedSuppressActiveSipBlooms suppress_sip(state);
            if (!TryExecuteCustomDistinctAggregateNode(state, template_node, unified, nullptr)) {
                unified = ExecuteAggregateNode(state, template_node);
            }
        }
        cache.StoreShared(binding.group_key, unified);
        return ProjectCachedTableForConsumer(unified, binding, node, out_table);
    }

    // Case 2: Synthesize a temporary superset ExecNode combining all unique aggregates across branches.
    const size_t sup_agg_count = max_col_plus_one - num_groups;
    std::vector<AggSlotSource> agg_sources(sup_agg_count);
    for (size_t m = 0u; m < members.size(); ++m) {
        const ExecNode *mn = members[m].node;
        const std::vector<idx_t> &cmap = members[m].binding->output_col_map;
        for (size_t a = 0u; a < mn->expressions.size(); ++a) {
            const size_t col_idx = static_cast<size_t>(cmap[num_groups + a]);
            if (col_idx < num_groups || col_idx >= max_col_plus_one) {
                return false;
            }
            const size_t dst = col_idx - num_groups;
            if (agg_sources[dst].owner == nullptr) {
                agg_sources[dst].owner = mn;
                agg_sources[dst].agg_idx = a;
            }
        }
    }
    for (size_t u = 0u; u < sup_agg_count; ++u) {
        if (agg_sources[u].owner == nullptr) {
            return false;
        }
    }

    ExecNode sup_agg;
    bool built = BuildSynthesizedBaseScanSuperset(template_node, agg_sources, max_est_card,
                                                  has_est_card, sup_agg);
    if (!built) {
        built = BuildSynthesizedChildSharedSuperset(template_node, agg_sources, max_est_card,
                                                    has_est_card, sup_agg);
    }
    if (!built) {
        return false;
    }

    DeviceTable unified;
    {
        ScopedSuppressDagCteCache suppress(state);
        ScopedSuppressActiveSipBlooms suppress_sip(state);
        if (!TryExecuteCustomDistinctAggregateNode(state, sup_agg, unified, nullptr)) {
            unified = ExecuteAggregateNode(state, sup_agg);
        }
    }
    cache.StoreShared(binding.group_key, unified);
    return ProjectCachedTableForConsumer(unified, binding, node, out_table);
}

namespace {

// Computes `CAST(total_sum AS DOUBLE) / NULLIF(CAST(total_cnt AS DOUBLE), 0)` purely on GPU.
DeviceColumn ComputeRollupAvgDivOnGpu(ExecRuntimeState &state,
                                      const DeviceColumn &total_sum,
                                      const DeviceColumn &total_cnt) {
    DeviceColumn sum_f64 = (total_sum.logical_type.id() == LogicalTypeId::DOUBLE &&
                            total_sum.dtype == TENZZA_DTYPE_F64)
                               ? ShareColumn(total_sum)
                               : CastColumnOnGpu(state, total_sum, LogicalType::DOUBLE);
    DeviceColumn cnt_f64 = (total_cnt.logical_type.id() == LogicalTypeId::DOUBLE &&
                            total_cnt.dtype == TENZZA_DTYPE_F64)
                               ? ShareColumn(total_cnt)
                               : CastColumnOnGpu(state, total_cnt, LogicalType::DOUBLE);

    TenzzaExprProgramDesc prog;
    std::memset(&prog, 0, sizeof(prog));
    prog.num_instructions = 9u;
    prog.output_reg = 8u;
    prog.output_dtype = TENZZA_DTYPE_F64;
    prog.num_inputs = 2u;
    prog.max_live_regs = 9u;

    auto set_ins = [&](uint16_t pc, uint8_t op, uint8_t dst, uint8_t s0, uint8_t s1, uint8_t s2,
                       uint8_t dt, uint8_t flags) {
        prog.instructions[pc].opcode = op;
        prog.instructions[pc].dst_reg = dst;
        prog.instructions[pc].src0_reg = s0;
        prog.instructions[pc].src1_reg = s1;
        prog.instructions[pc].src2_reg = s2;
        prog.instructions[pc].result_type = dt;
        prog.instructions[pc].flags = flags;
    };

    const double d_zero = 0.0;
    const double d_one = 1.0;
    set_ins(0u, TENZZA_EOP_COLUMN, 0u, 0u, 0u, 0u, TENZZA_DTYPE_F64, 0u);
    set_ins(1u, TENZZA_EOP_COLUMN, 1u, 1u, 0u, 0u, TENZZA_DTYPE_F64, 0u);
    set_ins(2u, TENZZA_EOP_CONSTANT, 2u, 0u, 0u, 0u, TENZZA_DTYPE_F64, 0u);
    std::memcpy(&prog.instructions[2].imm_i64, &d_zero, sizeof(d_zero));
    set_ins(3u, TENZZA_EOP_CONSTANT, 3u, 0u, 0u, 0u, TENZZA_DTYPE_F64, 0u);
    std::memcpy(&prog.instructions[3].imm_i64, &d_one, sizeof(d_one));
    set_ins(4u, TENZZA_EOP_GREATER_THAN, 4u, 1u, 2u, 0u, TENZZA_DTYPE_BOOL, 0u);
    set_ins(5u, TENZZA_EOP_CASE_WHEN, 5u, 4u, 1u, 3u, TENZZA_DTYPE_F64, 0u);
    set_ins(6u, TENZZA_EOP_DIVIDE, 6u, 0u, 5u, 0u, TENZZA_DTYPE_F64, 0u);
    set_ins(7u, TENZZA_EOP_CONSTANT, 7u, 0u, 0u, 0u, TENZZA_DTYPE_F64,
            static_cast<uint8_t>(TENZZA_EXPR_INSTR_FLAG_CONST_NULL));
    set_ins(8u, TENZZA_EOP_CASE_WHEN, 8u, 4u, 6u, 7u, TENZZA_DTYPE_F64, 0u);

    std::vector<const DeviceColumn *> ins;
    ins.push_back(&sum_f64);
    ins.push_back(&cnt_f64);
    return RunCompiledProgramOnGpu(state, prog, ins, LogicalType::DOUBLE);
}

unique_ptr<Expression> MakeSyntheticRollupAggExpr(const BoundAggregateExpression &orig,
                                                  const char *fn_name,
                                                  const LogicalType &input_type,
                                                  size_t input_col_idx,
                                                  const LogicalType &out_type) {
    unique_ptr<Expression> expr_u = orig.Copy();
    BoundAggregateExpression &ba = expr_u->Cast<BoundAggregateExpression>();
    ba.function.name = fn_name;
    ba.aggr_type = AggregateType::NON_DISTINCT;
    ba.return_type = out_type;
    ba.filter.reset();
    ba.order_bys.reset();
    ba.bind_info.reset();
    ba.children.clear();
    ba.children.push_back(
        make_uniq<BoundReferenceExpression>(input_type, static_cast<idx_t>(input_col_idx)));
    return expr_u;
}

ExecExtendedAggSpec MakeSimpleRollupExtSpec(TenzzaAggOpKind op) {
    ExecExtendedAggSpec sp;
    sp.agg_op = op;
    sp.is_extended_op = false;
    sp.is_distinct = false;
    return sp;
}

bool TryExecuteRollupAggFromCachedProducerDepth(ExecRuntimeState &state,
                                                const ExecNode &node,
                                                const DagSubtreeBinding &binding,
                                                DagCteCache &cache,
                                                DeviceTable &out_table,
                                                int depth) {
    if (depth > 16 || !state.forced_variant.empty() || !binding.is_rollup_consumer ||
        binding.rollup_producer == nullptr || node.kind != ExecNodeKind::AGGREGATE) {
        return false;
    }
    const size_t num_groups = node.groups.size();
    const size_t num_aggs = node.expressions.size();
    if (binding.rollup_group_cols.size() != num_groups ||
        binding.rollup_agg_ops.size() != num_aggs ||
        node.output_types.size() != num_groups + num_aggs ||
        node.output_bindings.size() != node.output_types.size()) {
        return false;
    }

    const ExecNode &producer = *binding.rollup_producer;
    const DagSubtreeBinding *prod_binding = cache.FindBinding(producer);
    if (prod_binding == nullptr) {
        return false;
    }

    DeviceTable producer_table;
    bool have_producer = false;
    if (prod_binding->group_key != 0ULL &&
        cache.TryFetchShared(*prod_binding, producer, producer_table)) {
        have_producer = true;
    }
    if (!have_producer) {
        if (prod_binding->is_rollup_consumer) {
            have_producer = TryExecuteRollupAggFromCachedProducerDepth(
                state, producer, *prod_binding, cache, producer_table, depth + 1);
        } else if (prod_binding->superset_template != nullptr) {
            have_producer = TryExecuteSubsumedAggSuperset(state, producer, *prod_binding, cache,
                                                          producer_table);
        } else if (prod_binding->group_key != 0ULL) {
            {
                ScopedSuppressDagCteCache suppress(state);
                ScopedSuppressActiveSipBlooms suppress_sip(state);
                if (!TryExecuteCustomDistinctAggregateNode(state, producer, producer_table,
                                                           nullptr)) {
                    producer_table = ExecuteAggregateNode(state, producer);
                }
            }
            cache.StoreShared(prod_binding->group_key, producer_table);
            have_producer = true;
        }
    }
    if (!have_producer) {
        return false;
    }

    EnsureHostTableUploadedToGpu(state, producer_table);
    if (producer_table.has_filter_bitmask) {
        EnsureCompactedOnGpu(producer_table, state.device_id);
    }

    // Validate producer columns match expected group & aggregate rollup layout.
    for (size_t g = 0u; g < num_groups; ++g) {
        const size_t pg = binding.rollup_group_cols[g];
        if (pg >= producer_table.columns.size() ||
            producer_table.columns[pg].logical_type != node.output_types[g]) {
            return false;
        }
    }
    for (size_t a = 0u; a < num_aggs; ++a) {
        const RollupAggSpec &spec = binding.rollup_agg_ops[a];
        if (!node.expressions[a] ||
            node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE ||
            spec.src_col_idx >= producer_table.columns.size()) {
            return false;
        }
        if (spec.kind == RollupAggKind::AVG_FROM_SUM_COUNT &&
            spec.src_count_col_idx >= producer_table.columns.size()) {
            return false;
        }
    }

    // Handle 0-row producer cleanly: grouped rollup -> 0 rows; ungrouped global rollup -> 1 row
    // with exact SQL defaults (COUNT -> 0, SUM/MIN/MAX/AVG -> NULL).
    if (producer_table.row_count == 0ULL) {
        if (num_groups > 0u) {
            out_table = ops_detail::MakeEmptyTableFromSchema(node.output_types,
                                                             node.output_bindings, state.device_id);
        } else {
            DeviceTable zero_row;
            zero_row.row_count = 1ULL;
            zero_row.device_id = state.device_id;
            zero_row.bindings = node.output_bindings;
            zero_row.columns.reserve(num_aggs);
            for (size_t a = 0u; a < num_aggs; ++a) {
                if (binding.rollup_agg_ops[a].kind == RollupAggKind::SUM_OF_COUNT) {
                    zero_row.columns.push_back(MakeConstantColumnOnGpu(
                        Value::BIGINT(0), node.output_types[a], 1ULL, state.device_id));
                } else {
                    zero_row.columns.push_back(
                        MakeAllNullColumnOnGpu(node.output_types[a], 1ULL, state.device_id));
                }
            }
            out_table = std::move(zero_row);
        }
        if (binding.group_key != 0ULL) {
            cache.StoreShared(binding.group_key, out_table);
        }
        return true;
    }

    // Synthesize lightweight local rollup AGGREGATE node referencing `producer_table`.
    ExecNode rollup_agg;
    rollup_agg.kind = ExecNodeKind::AGGREGATE;
    rollup_agg.original_type = LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY;
    rollup_agg.group_index = node.group_index;
    rollup_agg.aggregate_index = node.aggregate_index;
    rollup_agg.groupings_index = node.groupings_index;
    rollup_agg.has_agg_filters = false;
    rollup_agg.has_grouping_sets = false;
    rollup_agg.has_extended_aggs = false;
    rollup_agg.has_estimated_cardinality = true;
    rollup_agg.estimated_cardinality =
        node.has_estimated_cardinality
            ? std::min<uint64_t>(node.estimated_cardinality, producer_table.row_count)
            : producer_table.row_count;

    rollup_agg.groups.reserve(num_groups);
    for (size_t g = 0u; g < num_groups; ++g) {
        const size_t pg = binding.rollup_group_cols[g];
        const LogicalType &gtype = node.output_types[g];
        rollup_agg.groups.push_back(
            make_uniq<BoundReferenceExpression>(gtype, static_cast<idx_t>(pg)));
        rollup_agg.output_types.push_back(gtype);
        rollup_agg.output_bindings.push_back(
            ColumnBinding(rollup_agg.group_index, static_cast<idx_t>(g)));
    }

    struct RollupPostPlan {
        RollupAggKind kind;
        size_t merged_col_a;
        size_t merged_col_b;
        LogicalType target_type;

        RollupPostPlan()
            : kind(RollupAggKind::SUM_OF_COUNT),
              merged_col_a(0u),
              merged_col_b(0u),
              target_type(LogicalType::BIGINT) {}
    };
    std::vector<RollupPostPlan> post_plans;
    post_plans.reserve(num_aggs);
    size_t next_merged_col = num_groups;
    idx_t next_agg_bind = 0;

    for (size_t a = 0u; a < num_aggs; ++a) {
        const BoundAggregateExpression &orig =
            node.expressions[a]->Cast<BoundAggregateExpression>();
        const RollupAggSpec &spec = binding.rollup_agg_ops[a];
        const LogicalType &target_type = node.output_types[num_groups + a];

        RollupPostPlan pp;
        pp.kind = spec.kind;
        pp.target_type = target_type;

        if (spec.kind == RollupAggKind::SUM_OF_COUNT) {
            const LogicalType &in_t = producer_table.columns[spec.src_col_idx].logical_type;
            rollup_agg.expressions.push_back(MakeSyntheticRollupAggExpr(
                orig, "sum", in_t, spec.src_col_idx, LogicalType::HUGEINT));
            rollup_agg.extended_agg_specs.push_back(
                MakeSimpleRollupExtSpec(TENZZA_AGG_OP_SUM_I128));
            rollup_agg.output_types.push_back(LogicalType::HUGEINT);
            rollup_agg.output_bindings.push_back(
                ColumnBinding(rollup_agg.aggregate_index, next_agg_bind++));
            pp.merged_col_a = next_merged_col++;
        } else if (spec.kind == RollupAggKind::SUM) {
            const LogicalType &in_t = producer_table.columns[spec.src_col_idx].logical_type;
            const bool is_fp = (target_type.id() == LogicalTypeId::DOUBLE ||
                                target_type.id() == LogicalTypeId::FLOAT);
            rollup_agg.expressions.push_back(
                MakeSyntheticRollupAggExpr(orig, "sum", in_t, spec.src_col_idx, target_type));
            rollup_agg.extended_agg_specs.push_back(MakeSimpleRollupExtSpec(
                is_fp ? TENZZA_AGG_OP_SUM_F64 : TENZZA_AGG_OP_SUM_I128));
            rollup_agg.output_types.push_back(target_type);
            rollup_agg.output_bindings.push_back(
                ColumnBinding(rollup_agg.aggregate_index, next_agg_bind++));
            pp.merged_col_a = next_merged_col++;
        } else if (spec.kind == RollupAggKind::MIN || spec.kind == RollupAggKind::MAX) {
            const LogicalType &in_t = producer_table.columns[spec.src_col_idx].logical_type;
            const bool is_min = (spec.kind == RollupAggKind::MIN);
            rollup_agg.expressions.push_back(MakeSyntheticRollupAggExpr(
                orig, is_min ? "min" : "max", in_t, spec.src_col_idx, target_type));
            rollup_agg.extended_agg_specs.push_back(
                MakeSimpleRollupExtSpec(is_min ? TENZZA_AGG_OP_MIN : TENZZA_AGG_OP_MAX));
            rollup_agg.output_types.push_back(target_type);
            rollup_agg.output_bindings.push_back(
                ColumnBinding(rollup_agg.aggregate_index, next_agg_bind++));
            pp.merged_col_a = next_merged_col++;
        } else if (spec.kind == RollupAggKind::AVG_FROM_SUM_COUNT) {
            const LogicalType &sum_t = producer_table.columns[spec.src_col_idx].logical_type;
            const LogicalType &cnt_t = producer_table.columns[spec.src_count_col_idx].logical_type;
            const bool sum_is_fp =
                (sum_t.id() == LogicalTypeId::DOUBLE || sum_t.id() == LogicalTypeId::FLOAT);

            rollup_agg.expressions.push_back(
                MakeSyntheticRollupAggExpr(orig, "sum", sum_t, spec.src_col_idx, sum_t));
            rollup_agg.extended_agg_specs.push_back(MakeSimpleRollupExtSpec(
                sum_is_fp ? TENZZA_AGG_OP_SUM_F64 : TENZZA_AGG_OP_SUM_I128));
            rollup_agg.output_types.push_back(sum_t);
            rollup_agg.output_bindings.push_back(
                ColumnBinding(rollup_agg.aggregate_index, next_agg_bind++));
            pp.merged_col_a = next_merged_col++;

            rollup_agg.expressions.push_back(MakeSyntheticRollupAggExpr(
                orig, "sum", cnt_t, spec.src_count_col_idx, LogicalType::HUGEINT));
            rollup_agg.extended_agg_specs.push_back(
                MakeSimpleRollupExtSpec(TENZZA_AGG_OP_SUM_I128));
            rollup_agg.output_types.push_back(LogicalType::HUGEINT);
            rollup_agg.output_bindings.push_back(
                ColumnBinding(rollup_agg.aggregate_index, next_agg_bind++));
            pp.merged_col_b = next_merged_col++;
        } else {
            return false;
        }
        post_plans.push_back(pp);
    }

    DeviceTable merged;
    {
        ScopedSuppressDagCteCache suppress(state);
        ScopedSuppressActiveSipBlooms suppress_sip(state);
        merged = ExecuteAggregateNodeOnTable(state, rollup_agg, std::move(producer_table));
    }

    DeviceTable final_tbl;
    final_tbl.row_count = merged.row_count;
    final_tbl.device_id = state.device_id;
    final_tbl.bindings = node.output_bindings;
    final_tbl.columns.reserve(num_groups + num_aggs);
    for (size_t g = 0u; g < num_groups; ++g) {
        final_tbl.columns.push_back(std::move(merged.columns[g]));
    }
    for (size_t a = 0u; a < num_aggs; ++a) {
        const RollupPostPlan &pp = post_plans[a];
        DeviceColumn col;
        if (pp.kind == RollupAggKind::AVG_FROM_SUM_COUNT) {
            col = ComputeRollupAvgDivOnGpu(state, merged.columns[pp.merged_col_a],
                                           merged.columns[pp.merged_col_b]);
            if (col.logical_type != pp.target_type) {
                col = CastColumnOnGpu(state, col, pp.target_type);
            }
        } else {
            col = std::move(merged.columns[pp.merged_col_a]);
            if (col.logical_type != pp.target_type) {
                col = CastColumnOnGpu(state, col, pp.target_type);
            }
        }
        final_tbl.columns.push_back(std::move(col));
    }

    if (binding.group_key != 0ULL) {
        cache.StoreShared(binding.group_key, final_tbl);
    }
    out_table = std::move(final_tbl);
    return true;
}

} // namespace

bool TryExecuteRollupAggFromCachedProducer(ExecRuntimeState &state,
                                           const ExecNode &node,
                                           const DagSubtreeBinding &binding,
                                           DagCteCache &cache,
                                           DeviceTable &out_table) {
    return TryExecuteRollupAggFromCachedProducerDepth(state, node, binding, cache, out_table, 0);
}

} // namespace tenzza
} // namespace duckdb
