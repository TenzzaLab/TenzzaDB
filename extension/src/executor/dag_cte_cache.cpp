// SPDX-License-Identifier: Apache-2.0
// Plan-Scoped DAG CTE & Structural Subtree Sharing Cache + Cross-Projection CSE Cache +
// Aggregate-Superset Subsumption Runtime Executor.
// Shares materialized GPU DeviceTables zero-copy via ref-counted DeviceBuffer::Share().
// Strict -std=c++11.

#include "executor/dag_cte_cache.hpp"

#include "abi/column_bridge.hpp"
#include "executor/expr_eval.hpp"
#include "executor/fragment_executor.hpp"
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
        ++misses_;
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
            unified = ExecuteAggregateNode(state, template_node);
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
        unified = ExecuteAggregateNode(state, sup_agg);
    }
    cache.StoreShared(binding.group_key, unified);
    return ProjectCachedTableForConsumer(unified, binding, node, out_table);
}

} // namespace tenzza
} // namespace duckdb
