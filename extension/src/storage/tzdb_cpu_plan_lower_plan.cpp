// SPDX-License-Identifier: Apache-2.0
// Direct LogicalOperator -> TzdbCpuPlan top-level plan shape lowerers
// (ConstantRow, Ungrouped/Grouped Aggregate, Late-Materialized Top-N, Ordered/Filtered Scan).
// Strict -std=c++11; zero NativePlan / legacy / GPU library dependencies.

#include "storage/tzdb_cpu_plan_lower_internal.hpp"

#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/execution/expression_executor.hpp"
#include "duckdb/function/table/table_scan.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/operator/logical_aggregate.hpp"
#include "duckdb/planner/operator/logical_comparison_join.hpp"
#include "duckdb/planner/operator/logical_dummy_scan.hpp"
#include "duckdb/planner/operator/logical_empty_result.hpp"
#include "duckdb/planner/operator/logical_expression_get.hpp"
#include "duckdb/planner/operator/logical_get.hpp"
#include "duckdb/planner/operator/logical_limit.hpp"
#include "duckdb/planner/operator/logical_order.hpp"
#include "duckdb/planner/operator/logical_projection.hpp"
#include "duckdb/planner/operator/logical_top_n.hpp"
#include "duckdb/storage/data_table.hpp"

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace duckdb {
namespace tenzza {

namespace {

using namespace tzdb_cpu_lower_detail;

// ============================================================================
// Constant Row, Ungrouped/Grouped Aggregate, Late-Mat & Ordered Scan Lowerers
// ============================================================================

unique_ptr<TzdbCpuPlan> TryLowerConstantRow(ClientContext &context, const LogicalOperator &root) {
    vector<const Expression *> source_exprs;
    if (root.type == LogicalOperatorType::LOGICAL_EXPRESSION_GET) {
        const auto &eget = root.Cast<LogicalExpressionGet>();
        if (eget.expressions.size() != 1u || eget.expressions[0].empty()) return nullptr;
        const auto &row = eget.expressions[0];
        source_exprs.reserve(row.size());
        for (size_t i = 0; i < row.size(); ++i) {
            if (!row[i] || row[i]->IsVolatile() || !row[i]->IsFoldable()) return nullptr;
            source_exprs.push_back(row[i].get());
        }
    } else if (root.type == LogicalOperatorType::LOGICAL_PROJECTION && root.children.size() == 1u &&
               root.children[0]) {
        const auto &proj = root.Cast<LogicalProjection>();
        if (proj.expressions.empty()) return nullptr;
        const LogicalOperator &child = *root.children[0];
        source_exprs.reserve(proj.expressions.size());

        if (child.type == LogicalOperatorType::LOGICAL_DUMMY_SCAN) {
            for (size_t i = 0; i < proj.expressions.size(); ++i) {
                if (!proj.expressions[i] || proj.expressions[i]->IsVolatile() ||
                    !proj.expressions[i]->IsFoldable()) {
                    return nullptr;
                }
                source_exprs.push_back(proj.expressions[i].get());
            }
        } else if (child.type == LogicalOperatorType::LOGICAL_EXPRESSION_GET) {
            const auto &eget = child.Cast<LogicalExpressionGet>();
            if (eget.expressions.size() != 1u) return nullptr;
            const auto &row = eget.expressions[0];
            for (size_t i = 0; i < proj.expressions.size(); ++i) {
                if (!proj.expressions[i] ||
                    proj.expressions[i]->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
                    return nullptr;
                }
                const auto &ref = proj.expressions[i]->Cast<BoundColumnRefExpression>();
                if (ref.depth != 0 || ref.binding.table_index != eget.table_index ||
                    ref.binding.column_index >= row.size() || !row[ref.binding.column_index] ||
                    row[ref.binding.column_index]->IsVolatile() ||
                    !row[ref.binding.column_index]->IsFoldable()) {
                    return nullptr;
                }
                source_exprs.push_back(row[ref.binding.column_index].get());
            }
        } else {
            return nullptr;
        }
    } else {
        return nullptr;
    }

    if (source_exprs.size() != root.types.size()) return nullptr;

    unique_ptr<TzdbCpuPlan> plan = make_uniq<TzdbCpuPlan>();
    plan->kind = TzdbCpuPlanKind::CONSTANT_ROW;
    plan->types = root.types;
    plan->constant_values.reserve(source_exprs.size());
    for (size_t i = 0; i < source_exprs.size(); ++i) {
        try {
            Value v = ExpressionExecutor::EvaluateScalar(context, *source_exprs[i], true);
            if (v.type() != plan->types[i]) v = v.DefaultCastAs(plan->types[i]);
            plan->constant_values.push_back(std::move(v));
        } catch (...) {
            return nullptr;
        }
    }
    return plan;
}

unique_ptr<TzdbCpuPlan> TryLowerAggregatePlan(ClientContext &context, const LogicalOperator &root) {
    vector<const LogicalProjection *> outer_projs;
    const LogicalOperator *cur = &root;
    while (cur && cur->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        if (cur->children.size() != 1u || !cur->children[0]) return nullptr;
        outer_projs.push_back(&cur->Cast<LogicalProjection>());
        cur = cur->children[0].get();
    }

    const LogicalTopN *top_n = nullptr;
    const LogicalLimit *limit_op = nullptr;
    const LogicalOrder *order_op = nullptr;
    if (cur && cur->type == LogicalOperatorType::LOGICAL_TOP_N) {
        if (cur->children.size() != 1u || !cur->children[0]) return nullptr;
        top_n = &cur->Cast<LogicalTopN>();
        cur = cur->children[0].get();
    } else if (cur && cur->type == LogicalOperatorType::LOGICAL_LIMIT) {
        if (cur->children.size() != 1u || !cur->children[0]) return nullptr;
        limit_op = &cur->Cast<LogicalLimit>();
        cur = cur->children[0].get();
        while (cur && cur->type == LogicalOperatorType::LOGICAL_PROJECTION) {
            if (cur->children.size() != 1u || !cur->children[0]) return nullptr;
            outer_projs.push_back(&cur->Cast<LogicalProjection>());
            cur = cur->children[0].get();
        }
        if (cur && cur->type == LogicalOperatorType::LOGICAL_ORDER_BY) {
            if (cur->children.size() != 1u || !cur->children[0]) return nullptr;
            order_op = &cur->Cast<LogicalOrder>();
            cur = cur->children[0].get();
        }
    } else if (cur && cur->type == LogicalOperatorType::LOGICAL_ORDER_BY) {
        if (cur->children.size() != 1u || !cur->children[0]) return nullptr;
        order_op = &cur->Cast<LogicalOrder>();
        cur = cur->children[0].get();
    }

    while (cur && cur->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        if (cur->children.size() != 1u || !cur->children[0]) return nullptr;
        outer_projs.push_back(&cur->Cast<LogicalProjection>());
        cur = cur->children[0].get();
    }

    if (!cur || cur->type != LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY ||
        cur->children.size() != 1u || !cur->children[0]) {
        return nullptr;
    }
    const auto &agg = cur->Cast<LogicalAggregate>();
    if (agg.grouping_sets.size() > 1u || !agg.grouping_functions.empty() ||
        agg.expressions.empty()) {
        return nullptr;
    }

    ProjectionChain scan_chain;
    vector<const Expression *> residual_filters;
    if (!PeelFilterProjectionChainToGet(agg.children[0].get(), scan_chain, residual_filters) ||
        !scan_chain.scan_get) {
        return nullptr;
    }
    unique_ptr<TzdbCpuScanSpec> scan_spec = BuildScanSpec(*scan_chain.scan_get);
    if (!scan_spec) return nullptr;

    unique_ptr<TzdbCpuPlan> plan = make_uniq<TzdbCpuPlan>();
    plan->types = root.types;
    plan->scan = std::move(scan_spec);

    for (size_t i = 0; i < residual_filters.size(); ++i) {
        if (!LowerResidualFilterExpr(*residual_filters[i], scan_chain, *plan)) return nullptr;
    }

    auto resolve_agg_ref = [&](const Expression &expr, idx_t &out_src) -> bool {
        const Expression *res =
            ResolveExprThroughProjections(expr, outer_projs, !agg.groups.empty(), 0);
        if (!res || res->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) return false;
        const auto &ref = res->Cast<BoundColumnRefExpression>();
        if (ref.depth != 0) return false;
        if (!agg.groups.empty() && ref.binding.table_index == agg.group_index &&
            ref.binding.column_index < agg.groups.size()) {
            out_src = ref.binding.column_index;
            return true;
        }
        if (ref.binding.table_index == agg.aggregate_index &&
            ref.binding.column_index < agg.expressions.size()) {
            out_src = agg.groups.size() + ref.binding.column_index;
            return true;
        }
        return false;
    };

    if (agg.groups.empty()) {
        if (top_n || limit_op || order_op) return nullptr;
        plan->kind = TzdbCpuPlanKind::UNGROUPED_AGGREGATE_SCAN;

        auto find_or_append_agg = [&](const TzdbCpuAggregateSpec &spec) -> idx_t {
            for (idx_t k = 0; k < plan->aggregates.size(); ++k) {
                const TzdbCpuAggregateSpec &ex = plan->aggregates[k];
                if (ex.kind == spec.kind && ex.input_index == spec.input_index &&
                    ex.input_type == spec.input_type && ex.result_type == spec.result_type) {
                    return k;
                }
            }
            plan->aggregates.push_back(spec);
            return plan->aggregates.size() - 1u;
        };

        vector<idx_t> lowered_agg_idx(agg.expressions.size(), DConstants::INVALID_INDEX);
        vector<TzdbCpuUngroupedAffineOutputSpec> affine_by_agg(agg.expressions.size());
        bool has_affine_outputs = false;

        for (size_t i = 0; i < agg.expressions.size(); ++i) {
            if (!agg.expressions[i] ||
                agg.expressions[i]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
                return nullptr;
            }
            const auto &aexpr = agg.expressions[i]->Cast<BoundAggregateExpression>();
            if (aexpr.IsDistinct() || aexpr.filter || aexpr.order_bys) return nullptr;

            idx_t affine_slot = 0;
            int64_t affine_const = 0LL;
            if (TryResolveRawSignedAffineSumInput(aexpr, scan_chain, *plan->scan, affine_slot,
                                                  affine_const)) {
                TzdbCpuAggregateSpec base_sum;
                base_sum.kind = TzdbCpuAggKind::SUM;
                base_sum.input_index = static_cast<int64_t>(affine_slot);
                base_sum.input_type = plan->scan->output_types[affine_slot];
                base_sum.result_type = LogicalType::HUGEINT;
                const idx_t base_sum_idx = find_or_append_agg(base_sum);
                lowered_agg_idx[i] = base_sum_idx;
                if (affine_const != 0LL) {
                    TzdbCpuAggregateSpec cnt_spec;
                    cnt_spec.kind = TzdbCpuAggKind::COUNT_VALUE;
                    cnt_spec.input_index = static_cast<int64_t>(affine_slot);
                    cnt_spec.input_type = plan->scan->output_types[affine_slot];
                    cnt_spec.result_type = LogicalType::BIGINT;
                    const idx_t cnt_idx = find_or_append_agg(cnt_spec);
                    affine_by_agg[i].base_sum_aggregate_index = base_sum_idx;
                    affine_by_agg[i].count_aggregate_index = cnt_idx;
                    affine_by_agg[i].constant = affine_const;
                    affine_by_agg[i].subtract = false;
                    has_affine_outputs = true;
                }
                continue;
            }

            TzdbCpuAggregateSpec spec;
            if (!TryMapAggregateKind(aexpr.function.name, spec.kind)) return nullptr;
            spec.result_type = aexpr.return_type;
            if (spec.kind == TzdbCpuAggKind::COUNT_STAR) {
                if (!aexpr.children.empty()) return nullptr;
                spec.input_index = -1;
                spec.input_type = LogicalType::INVALID;
            } else {
                if (aexpr.children.size() != 1u || !aexpr.children[0]) return nullptr;
                idx_t slot = 0;
                if (spec.kind == TzdbCpuAggKind::SUM &&
                    spec.result_type.id() == LogicalTypeId::HUGEINT &&
                    TryResolveRawSignedColumnSlot(*aexpr.children[0], scan_chain, *plan->scan,
                                                  slot)) {
                    spec.input_index = static_cast<int64_t>(slot);
                    spec.input_type = plan->scan->output_types[slot];
                } else {
                    if (!ResolveExprToScanSlot(*aexpr.children[0], scan_chain, slot)) {
                        return nullptr;
                    }
                    if (slot >= plan->scan->output_types.size() ||
                        plan->scan->output_types[slot] != aexpr.children[0]->return_type) {
                        return nullptr;
                    }
                    spec.input_index = static_cast<int64_t>(slot);
                    spec.input_type = plan->scan->output_types[slot];
                }
            }
            lowered_agg_idx[i] = find_or_append_agg(spec);
        }

        const vector<ColumnBinding> root_bindings =
            const_cast<LogicalOperator &>(root).GetColumnBindings();
        if (root_bindings.size() != root.types.size()) return nullptr;
        plan->aggregate_output_indices.reserve(root_bindings.size());
        if (has_affine_outputs) plan->ungrouped_affine_outputs.reserve(root_bindings.size());
        for (size_t i = 0; i < root_bindings.size(); ++i) {
            BoundColumnRefExpression root_ref(root.types[i], root_bindings[i]);
            idx_t src = 0;
            if (!resolve_agg_ref(root_ref, src) || src >= lowered_agg_idx.size() ||
                lowered_agg_idx[src] == DConstants::INVALID_INDEX) {
                return nullptr;
            }
            const idx_t actual_idx = lowered_agg_idx[src];
            if (plan->aggregates[actual_idx].result_type != plan->types[i]) return nullptr;
            plan->aggregate_output_indices.push_back(actual_idx);
            if (has_affine_outputs) plan->ungrouped_affine_outputs.push_back(affine_by_agg[src]);
        }
        return plan;
    }

    if (agg.groups.size() > 5u) return nullptr;
    vector<TzdbCpuAggregateSpec> agg_specs;
    agg_specs.reserve(agg.expressions.size());
    for (size_t i = 0; i < agg.expressions.size(); ++i) {
        if (!agg.expressions[i] ||
            agg.expressions[i]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
            return nullptr;
        }
        const auto &aexpr = agg.expressions[i]->Cast<BoundAggregateExpression>();
        if (aexpr.IsDistinct() || aexpr.filter || aexpr.order_bys) return nullptr;
        TzdbCpuAggregateSpec spec;
        if (!TryMapAggregateKind(aexpr.function.name, spec.kind)) return nullptr;
        spec.result_type = aexpr.return_type;
        if (spec.kind == TzdbCpuAggKind::COUNT_STAR) {
            if (!aexpr.children.empty()) return nullptr;
            spec.input_index = -1;
            spec.input_type = LogicalType::INVALID;
        } else {
            if (aexpr.children.size() != 1u || !aexpr.children[0]) return nullptr;
            idx_t slot = 0;
            if (!ResolveExprToScanSlot(*aexpr.children[0], scan_chain, slot)) return nullptr;
            if (slot >= plan->scan->output_types.size() ||
                plan->scan->output_types[slot] != aexpr.children[0]->return_type) {
                return nullptr;
            }
            spec.input_index = static_cast<int64_t>(slot);
            spec.input_type = plan->scan->output_types[slot];
        }
        agg_specs.push_back(std::move(spec));
    }

    plan->kind = TzdbCpuPlanKind::GROUPED_AGGREGATE_SCAN;
    plan->grouped_aggregates = std::move(agg_specs);
    plan->grouped_keys.reserve(agg.groups.size());

    for (size_t g = 0; g < agg.groups.size(); ++g) {
        if (!agg.groups[g]) return nullptr;
        TzdbCpuGroupedKeySpec ks;
        idx_t slot = 0;
        if (ResolveExprToScanSlot(*agg.groups[g], scan_chain, slot, true)) {
            if (slot >= plan->scan->output_types.size() ||
                slot >= plan->scan->column_ids.size() ||
                plan->scan->column_ids[slot].IsVirtualColumn()) {
                return nullptr;
            }
            ks.runtime_source_index = slot;
            ks.logical_type = plan->scan->output_types[slot];
        } else if (TryLowerStringCaseKey(*agg.groups[g], scan_chain, *plan, ks)) {
            // Populated ks + plan->string_case.
        } else if (!plan->temporal_key_expr.active && !plan->string_case &&
                   TryExtractTemporalGroupKey(*agg.groups[g], scan_chain, *plan->scan,
                                              plan->temporal_key_expr)) {
            ks.runtime_source_index = plan->temporal_key_expr.output_slot;
            ks.logical_type = LogicalType(plan->temporal_key_expr.result_type_id);
        } else {
            return nullptr;
        }
        plan->grouped_keys.push_back(std::move(ks));
    }

    const vector<ColumnBinding> root_bindings =
        const_cast<LogicalOperator &>(root).GetColumnBindings();
    if (root_bindings.size() != root.types.size()) return nullptr;
    plan->grouped_output_sources.reserve(root_bindings.size());
    for (size_t i = 0; i < root_bindings.size(); ++i) {
        BoundColumnRefExpression root_ref(root.types[i], root_bindings[i]);
        idx_t src = 0;
        if (!resolve_agg_ref(root_ref, src)) return nullptr;
        if (src < plan->grouped_keys.size()) {
            if (plan->types[i] != plan->grouped_keys[src].logical_type) return nullptr;
        } else {
            const idx_t agg_i = src - plan->grouped_keys.size();
            if (agg_i >= plan->grouped_aggregates.size() ||
                plan->types[i] != plan->grouped_aggregates[agg_i].result_type) {
                return nullptr;
            }
        }
        plan->grouped_output_sources.push_back(src);
    }

    const vector<BoundOrderByNode> *orders_ptr = nullptr;
    if (top_n) {
        plan->grouped_limit = static_cast<int64_t>(top_n->limit);
        plan->grouped_offset = static_cast<int64_t>(top_n->offset);
        orders_ptr = &top_n->orders;
    } else if (limit_op) {
        if (!ExtractConstantLimitOffset(*limit_op, plan->grouped_limit, plan->grouped_offset)) {
            return nullptr;
        }
        if (order_op) {
            orders_ptr = &order_op->orders;
        } else if (plan->grouped_limit >= 0) {
            plan->grouped_unordered_limit = true;
        }
    } else if (order_op) {
        orders_ptr = &order_op->orders;
    }

    if (orders_ptr) {
        for (size_t o = 0; o < orders_ptr->size(); ++o) {
            const BoundOrderByNode &ord = (*orders_ptr)[o];
            if (!ord.expression) return nullptr;
            idx_t src = 0;
            if (!resolve_agg_ref(*ord.expression, src)) return nullptr;
            bool desc = false;
            bool nf = false;
            if (!ResolveOrderDirection(context, ord, desc, nf)) return nullptr;
            plan->grouped_order_sources.push_back(src);
            plan->grouped_order_descending.push_back(desc);
            plan->grouped_order_nulls_first.push_back(nf);
        }
    }
    return plan;
}

unique_ptr<TzdbCpuPlan> TryLowerLateMaterializedTopN(ClientContext &context,
                                                     const LogicalOperator &root) {
    // Supports DuckDB 1.3.0's canonical LateMaterialization shapes:
    //  (A) [PROJECTION*] -> ORDER_BY -> [PROJECTION*] -> SEMI/INNER_JOIN(fetch_get, [PROJECTION*] -> TOP_N -> [PROJECTION*/FILTER*] -> narrow_get)
    //  (B) [PROJECTION*] -> INNER_JOIN(fetch_get, [PROJECTION*] -> TOP_N -> [PROJECTION*/FILTER*] -> narrow_get)
    vector<const LogicalProjection *> outer_projs;
    const LogicalOperator *cur = &root;
    while (cur && cur->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        if (cur->children.size() != 1u || !cur->children[0]) return nullptr;
        outer_projs.push_back(&cur->Cast<LogicalProjection>());
        cur = cur->children[0].get();
    }

    const LogicalOrder *outer_order = nullptr;
    vector<const LogicalProjection *> mid_projs;
    if (cur && cur->type == LogicalOperatorType::LOGICAL_ORDER_BY) {
        if (cur->children.size() != 1u || !cur->children[0]) return nullptr;
        outer_order = &cur->Cast<LogicalOrder>();
        cur = cur->children[0].get();
        while (cur && cur->type == LogicalOperatorType::LOGICAL_PROJECTION) {
            if (cur->children.size() != 1u || !cur->children[0]) return nullptr;
            mid_projs.push_back(&cur->Cast<LogicalProjection>());
            cur = cur->children[0].get();
        }
    }

    if (!cur || cur->type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
        cur->children.size() != 2u || !cur->children[0] || !cur->children[1]) {
        return nullptr;
    }
    const auto &join = cur->Cast<LogicalComparisonJoin>();
    const bool is_semi = (join.join_type == JoinType::SEMI);
    const bool is_inner = (join.join_type == JoinType::INNER);
    if ((!is_semi && !is_inner) || (is_semi && !outer_order) || join.conditions.size() != 1u ||
        join.conditions[0].comparison != ExpressionType::COMPARE_EQUAL) {
        return nullptr;
    }

    vector<const LogicalProjection *> lhs_projs;
    const LogicalOperator *lcur = join.children[0].get();
    while (lcur && lcur->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        if (lcur->children.size() != 1u || !lcur->children[0]) return nullptr;
        lhs_projs.push_back(&lcur->Cast<LogicalProjection>());
        lcur = lcur->children[0].get();
    }
    if (!lcur || lcur->type != LogicalOperatorType::LOGICAL_GET) return nullptr;
    const auto &fetch_get = lcur->Cast<LogicalGet>();
    if (!fetch_get.table_filters.filters.empty() || !fetch_get.expressions.empty()) return nullptr;

    vector<const LogicalProjection *> rhs_outer_projs;
    const LogicalOperator *rcur = join.children[1].get();
    while (rcur && rcur->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        if (rcur->children.size() != 1u || !rcur->children[0]) return nullptr;
        rhs_outer_projs.push_back(&rcur->Cast<LogicalProjection>());
        rcur = rcur->children[0].get();
    }
    if (!rcur || rcur->type != LogicalOperatorType::LOGICAL_TOP_N || rcur->children.size() != 1u ||
        !rcur->children[0]) {
        return nullptr;
    }
    const auto &top_n = rcur->Cast<LogicalTopN>();
    if (top_n.orders.empty() || top_n.orders.size() > 2u) return nullptr;
    if (outer_order && outer_order->orders.size() != top_n.orders.size()) return nullptr;

    ProjectionChain rhs_chain;
    rhs_chain.projections = rhs_outer_projs;
    vector<const Expression *> residual_filters;
    if (!PeelFilterProjectionChainToGet(top_n.children[0].get(), rhs_chain, residual_filters) ||
        !rhs_chain.scan_get) {
        return nullptr;
    }

    ProjectionChain lhs_chain;
    lhs_chain.projections = lhs_projs;
    lhs_chain.scan_get = &fetch_get;
    idx_t lhs_rowid_slot = 0;
    idx_t rhs_rowid_slot = 0;
    if (!ResolveExprToScanSlot(*join.conditions[0].left, lhs_chain, lhs_rowid_slot, true) ||
        !ResolveExprToScanSlot(*join.conditions[0].right, rhs_chain, rhs_rowid_slot, true)) {
        return nullptr;
    }
    if (!fetch_get.GetColumnIds()[lhs_rowid_slot].IsRowIdColumn() ||
        !rhs_chain.scan_get->GetColumnIds()[rhs_rowid_slot].IsRowIdColumn()) {
        return nullptr;
    }

    unique_ptr<TzdbCpuScanSpec> fetch_spec = BuildScanSpec(fetch_get);
    unique_ptr<TzdbCpuScanSpec> narrow_spec = BuildScanSpec(*rhs_chain.scan_get);
    if (!fetch_spec || !narrow_spec) return nullptr;
    auto &ftbl = fetch_spec->bind_data->Cast<TableScanBindData>().table;
    auto &ntbl = narrow_spec->bind_data->Cast<TableScanBindData>().table;
    if (&ftbl.Cast<DuckTableEntry>().GetStorage() != &ntbl.Cast<DuckTableEntry>().GetStorage()) {
        return nullptr;
    }

    ProjectionChain order_lhs_chain;
    order_lhs_chain.projections = mid_projs;
    order_lhs_chain.projections.insert(order_lhs_chain.projections.end(), lhs_projs.begin(),
                                       lhs_projs.end());
    order_lhs_chain.scan_get = &fetch_get;

    unique_ptr<TzdbCpuPlan> plan = make_uniq<TzdbCpuPlan>();
    plan->kind = TzdbCpuPlanKind::ORDERED_FILTERED_SCAN;
    plan->types = root.types;
    plan->scan = std::move(narrow_spec);
    plan->ordered_late_materialized = true;
    plan->ordered_fetch_scan = std::move(fetch_spec);
    plan->ordered_limit = static_cast<int64_t>(top_n.limit);
    plan->ordered_offset = static_cast<int64_t>(top_n.offset);
    plan->ordered_output_sources.push_back(rhs_rowid_slot);

    for (size_t i = 0; i < residual_filters.size(); ++i) {
        if (!LowerResidualFilterExpr(*residual_filters[i], rhs_chain, *plan)) return nullptr;
    }

    for (size_t o = 0; o < top_n.orders.size(); ++o) {
        const BoundOrderByNode &ord = top_n.orders[o];
        if (!ord.expression) return nullptr;
        idx_t sort_slot = 0;
        if (!ResolveExprToScanSlot(*ord.expression, rhs_chain, sort_slot, true) ||
            sort_slot >= plan->scan->output_types.size() ||
            sort_slot >= plan->scan->column_ids.size() ||
            plan->scan->column_ids[sort_slot].IsVirtualColumn()) {
            return nullptr;
        }
        bool desc = false;
        bool nf = false;
        if (!ResolveOrderDirection(context, ord, desc, nf)) return nullptr;

        if (outer_order) {
            const BoundOrderByNode &oord = outer_order->orders[o];
            if (!oord.expression) return nullptr;
            bool odesc = false;
            bool onf = false;
            if (!ResolveOrderDirection(context, oord, odesc, onf) || odesc != desc || onf != nf) {
                return nullptr;
            }
            idx_t left_sort_slot = 0;
            if (!ResolveExprToScanSlot(*oord.expression, order_lhs_chain, left_sort_slot, true) ||
                left_sort_slot >= plan->ordered_fetch_scan->column_ids.size() ||
                !(plan->ordered_fetch_scan->column_ids[left_sort_slot] ==
                  plan->scan->column_ids[sort_slot]) ||
                plan->ordered_fetch_scan->output_types[left_sort_slot] !=
                    plan->scan->output_types[sort_slot]) {
                return nullptr;
            }
        }

        TzdbCpuOrderedSortKeySpec ks;
        ks.source_index = sort_slot;
        ks.type = plan->scan->output_types[sort_slot];
        ks.order_type = desc ? 1 : 0;
        ks.null_order = nf ? 1 : 0;
        plan->ordered_sort_keys.push_back(std::move(ks));
    }

    ProjectionChain full_lhs_chain;
    full_lhs_chain.projections = outer_projs;
    full_lhs_chain.projections.insert(full_lhs_chain.projections.end(), mid_projs.begin(),
                                      mid_projs.end());
    full_lhs_chain.projections.insert(full_lhs_chain.projections.end(), lhs_projs.begin(),
                                      lhs_projs.end());
    full_lhs_chain.scan_get = &fetch_get;

    ProjectionChain full_rhs_chain = rhs_chain;
    full_rhs_chain.projections.insert(full_rhs_chain.projections.begin(), mid_projs.begin(),
                                      mid_projs.end());
    full_rhs_chain.projections.insert(full_rhs_chain.projections.begin(), outer_projs.begin(),
                                      outer_projs.end());

    const vector<ColumnBinding> root_bindings =
        const_cast<LogicalOperator &>(root).GetColumnBindings();
    if (root_bindings.size() != root.types.size()) return nullptr;
    plan->ordered_fetch_output_sources.reserve(root_bindings.size());
    for (size_t i = 0; i < root_bindings.size(); ++i) {
        BoundColumnRefExpression root_ref(root.types[i], root_bindings[i]);
        idx_t fetch_slot = 0;
        if (ResolveExprToScanSlot(root_ref, full_lhs_chain, fetch_slot, true)) {
            if (fetch_slot >= plan->ordered_fetch_scan->output_types.size() ||
                plan->ordered_fetch_scan->column_ids[fetch_slot].IsVirtualColumn() ||
                plan->ordered_fetch_scan->output_types[fetch_slot] != plan->types[i]) {
                return nullptr;
            }
            plan->ordered_fetch_output_sources.push_back(fetch_slot);
            continue;
        }
        if (is_semi) return nullptr;
        idx_t rhs_slot = 0;
        if (!ResolveExprToScanSlot(root_ref, full_rhs_chain, rhs_slot, true) ||
            rhs_slot >= plan->scan->column_ids.size() ||
            plan->scan->column_ids[rhs_slot].IsVirtualColumn() ||
            plan->scan->output_types[rhs_slot] != plan->types[i]) {
            return nullptr;
        }
        const ColumnIndex &ci = plan->scan->column_ids[rhs_slot];
        const LogicalType &ct = plan->scan->output_types[rhs_slot];
        idx_t mapped = plan->ordered_fetch_scan->column_ids.size();
        for (idx_t k = 0; k < plan->ordered_fetch_scan->column_ids.size(); ++k) {
            if (plan->ordered_fetch_scan->column_ids[k] == ci) {
                mapped = k;
                break;
            }
        }
        if (mapped == plan->ordered_fetch_scan->column_ids.size()) {
            plan->ordered_fetch_scan->column_ids.push_back(ci);
            plan->ordered_fetch_scan->output_types.push_back(ct);
        }
        plan->ordered_fetch_output_sources.push_back(mapped);
    }
    return plan;
}

unique_ptr<TzdbCpuPlan> TryLowerOrderedOrFilteredScan(ClientContext &context,
                                                      const LogicalOperator &root) {
    vector<const LogicalProjection *> outer_projs;
    const LogicalOperator *cur = &root;
    while (cur && cur->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        if (cur->children.size() != 1u || !cur->children[0]) return nullptr;
        outer_projs.push_back(&cur->Cast<LogicalProjection>());
        cur = cur->children[0].get();
    }

    const LogicalTopN *top_n = nullptr;
    const LogicalLimit *limit_op = nullptr;
    const LogicalOrder *order_op = nullptr;
    if (cur && cur->type == LogicalOperatorType::LOGICAL_TOP_N) {
        if (cur->children.size() != 1u || !cur->children[0]) return nullptr;
        top_n = &cur->Cast<LogicalTopN>();
        cur = cur->children[0].get();
    } else if (cur && cur->type == LogicalOperatorType::LOGICAL_LIMIT) {
        if (cur->children.size() != 1u || !cur->children[0]) return nullptr;
        limit_op = &cur->Cast<LogicalLimit>();
        cur = cur->children[0].get();
        while (cur && cur->type == LogicalOperatorType::LOGICAL_PROJECTION) {
            if (cur->children.size() != 1u || !cur->children[0]) return nullptr;
            outer_projs.push_back(&cur->Cast<LogicalProjection>());
            cur = cur->children[0].get();
        }
        if (cur && cur->type == LogicalOperatorType::LOGICAL_TOP_N) {
            if (cur->children.size() != 1u || !cur->children[0]) return nullptr;
            top_n = &cur->Cast<LogicalTopN>();
            cur = cur->children[0].get();
        } else if (cur && cur->type == LogicalOperatorType::LOGICAL_ORDER_BY) {
            if (cur->children.size() != 1u || !cur->children[0]) return nullptr;
            order_op = &cur->Cast<LogicalOrder>();
            cur = cur->children[0].get();
        }
    }

    ProjectionChain chain;
    chain.projections = outer_projs;
    vector<const Expression *> residual_filters;
    if (!PeelFilterProjectionChainToGet(cur, chain, residual_filters) || !chain.scan_get) {
        return nullptr;
    }

    unique_ptr<TzdbCpuScanSpec> scan_spec = BuildScanSpec(*chain.scan_get);
    if (!scan_spec) return nullptr;

    unique_ptr<TzdbCpuPlan> plan = make_uniq<TzdbCpuPlan>();
    plan->types = root.types;
    plan->scan = std::move(scan_spec);

    for (size_t i = 0; i < residual_filters.size(); ++i) {
        if (!LowerResidualFilterExpr(*residual_filters[i], chain, *plan)) return nullptr;
    }

    const vector<ColumnBinding> root_bindings =
        const_cast<LogicalOperator &>(root).GetColumnBindings();
    if (root_bindings.size() != root.types.size()) return nullptr;
    vector<idx_t> out_slots;
    out_slots.reserve(root_bindings.size());
    for (size_t i = 0; i < root_bindings.size(); ++i) {
        BoundColumnRefExpression root_ref(root.types[i], root_bindings[i]);
        idx_t slot = 0;
        if (!ResolveExprToScanSlot(root_ref, chain, slot, true) ||
            slot >= plan->scan->output_types.size() ||
            plan->scan->column_ids[slot].IsVirtualColumn() ||
            plan->scan->output_types[slot] != plan->types[i]) {
            return nullptr;
        }
        out_slots.push_back(slot);
    }

    if (top_n || (limit_op && order_op)) {
        const vector<BoundOrderByNode> &orders = top_n ? top_n->orders : order_op->orders;
        if (orders.empty() || orders.size() > 2u) return nullptr;
        int64_t lim = -1;
        int64_t off = 0;
        if (top_n) {
            lim = static_cast<int64_t>(top_n->limit);
            off = static_cast<int64_t>(top_n->offset);
            if (limit_op) {
                int64_t wlim = -1;
                int64_t woff = 0;
                if (!ExtractConstantLimitOffset(*limit_op, wlim, woff) || wlim != lim ||
                    woff != off) {
                    return nullptr;
                }
            }
        } else if (!ExtractConstantLimitOffset(*limit_op, lim, off)) {
            return nullptr;
        }
        if (lim <= 0 || off < 0) return nullptr;
        plan->kind = TzdbCpuPlanKind::ORDERED_FILTERED_SCAN;
        plan->ordered_limit = lim;
        plan->ordered_offset = off;
        plan->ordered_output_sources = std::move(out_slots);
        for (size_t o = 0; o < orders.size(); ++o) {
            if (!orders[o].expression) return nullptr;
            idx_t sort_slot = 0;
            if (!ResolveExprToScanSlot(*orders[o].expression, chain, sort_slot, true) ||
                sort_slot >= plan->scan->output_types.size() ||
                plan->scan->column_ids[sort_slot].IsVirtualColumn()) {
                return nullptr;
            }
            bool desc = false;
            bool nf = false;
            if (!ResolveOrderDirection(context, orders[o], desc, nf)) return nullptr;
            TzdbCpuOrderedSortKeySpec ks;
            ks.source_index = sort_slot;
            ks.type = plan->scan->output_types[sort_slot];
            ks.order_type = desc ? 1 : 0;
            ks.null_order = nf ? 1 : 0;
            plan->ordered_sort_keys.push_back(std::move(ks));
        }
        return plan;
    }

    if (limit_op) return nullptr;
    const bool has_any_filter =
        (plan->scan->table_filters && !plan->scan->table_filters->filters.empty()) ||
        !plan->filter_clauses.empty() || !plan->string_filters.empty();
    if (!has_any_filter) return nullptr;
    plan->kind = TzdbCpuPlanKind::FILTERED_SCAN;
    plan->filtered_output_sources = std::move(out_slots);
    return plan;
}

} // namespace

// ============================================================================
// Public Entry Point
// ============================================================================

unique_ptr<TzdbCpuPlan> LowerLogicalPlanToTzdbCpuPlan(ClientContext &context,
                                                      const LogicalOperator &root) {
    if (root.type == LogicalOperatorType::LOGICAL_EMPTY_RESULT) {
        unique_ptr<TzdbCpuPlan> plan = make_uniq<TzdbCpuPlan>();
        plan->kind = TzdbCpuPlanKind::EMPTY_RESULT;
        plan->types = root.types;
        return plan;
    }
    if (unique_ptr<TzdbCpuPlan> cst = TryLowerConstantRow(context, root)) return cst;
    if (unique_ptr<TzdbCpuPlan> lin = tzdb_cpu_lower_detail::TryLowerLinearAggregateScan(root)) {
        return lin;
    }
    if (unique_ptr<TzdbCpuPlan> agg = TryLowerAggregatePlan(context, root)) return agg;
    if (unique_ptr<TzdbCpuPlan> late = TryLowerLateMaterializedTopN(context, root)) return late;
    return TryLowerOrderedOrFilteredScan(context, root);
}

} // namespace tenzza
} // namespace duckdb
