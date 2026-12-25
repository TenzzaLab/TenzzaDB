// SPDX-License-Identifier: Apache-2.0
// Unified bottom-up FragmentPushdown planner, 14-operator Fragment IR classifier,
// WHOLE_QUERY_ROOT / LEAF_SOURCE / STREAMING_OPERATOR GPU-native lowering.
// Strict -std=c++11.
#include "planner/fragment_pushdown.hpp"
#include "common/config_flags.hpp"
#include "plan/func_alias_canonical.hpp"
#include "tenzza_execution_mode.hpp"
#include "storage/tzdb_duck_bridge.hpp"

#include "planner/fragment_tpch_ops.hpp"
#include "abi/ops_dispatch.hpp"
#include "plan/exec_ir.hpp"
#include "plan/gpu_capability_contract.hpp"
#include "storage/storage_source_factory.hpp"

#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/catalog/catalog_entry/table_catalog_entry.hpp"
#include "duckdb/common/enums/join_type.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/function/table/table_scan.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/planner/operator/logical_aggregate.hpp"
#include "duckdb/planner/operator/logical_comparison_join.hpp"
#include "duckdb/planner/operator/logical_cteref.hpp"
#include "duckdb/planner/operator/logical_distinct.hpp"
#include "duckdb/planner/operator/logical_filter.hpp"
#include "duckdb/planner/operator/logical_get.hpp"
#include "duckdb/planner/operator/logical_limit.hpp"
#include "duckdb/planner/operator/logical_order.hpp"
#include "duckdb/planner/operator/logical_projection.hpp"
#include "duckdb/planner/operator/logical_set_operation.hpp"
#include "duckdb/planner/operator/logical_top_n.hpp"
#include "duckdb/planner/operator/logical_window.hpp"
#include "duckdb/storage/data_table.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <functional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace duckdb {
namespace tenzza {

namespace {

const char *DefaultVariantForLogicalClass(LogicalOpClass cls) {
    switch (cls) {
    case LogicalOpClass::SCAN_FILTER:
        return "compressed_scan_filter";
    case LogicalOpClass::EXPR_EVAL:
        return "expr_eval_default";
    case LogicalOpClass::STRING_OP:
        return "string_op_native";
    case LogicalOpClass::GROUPED_AGG:
        return "grouped_agg_hash";
    case LogicalOpClass::UNGROUPED_AGG:
        return "ungrouped_agg_reduce";
    case LogicalOpClass::HASH_JOIN:
        return "hash_join_native";
    case LogicalOpClass::SORT_TOPN:
        return "sort_topn_native";
    case LogicalOpClass::WINDOW:
        return "window_native";
    case LogicalOpClass::SET_OP:
        return "set_op_native";
    case LogicalOpClass::LIMIT_OFFSET:
        return "limit_offset_native";
    default:
        return "compressed_scan_filter";
    }
}

bool HasNonBinaryVarcharCollation(const LogicalType &type) {
    if (type.id() != LogicalTypeId::VARCHAR) {
        return false;
    }
    const string col = StringUtil::Lower(StringType::GetCollation(type));
    return !col.empty() && col != "binary";
}

bool IsStringOperationName(const string &canonical_name) {
    return canonical_name == "~~" || canonical_name == "!~~" || canonical_name == "like_escape" ||
           canonical_name == "not_like_escape" || canonical_name == "prefix" ||
           canonical_name == "suffix" || canonical_name == "contains" ||
           canonical_name == "length" || canonical_name == "strlen" ||
           canonical_name == "lower" || canonical_name == "upper" ||
           canonical_name == "substr" || canonical_name == "substring" ||
           canonical_name == "regexp_matches" || canonical_name == "regexp_replace";
}

void InspectExpressionForStringAndCollation(const Expression &expr, bool &has_string_op,
                                            bool &requires_binary_collation) {
    if (HasNonBinaryVarcharCollation(expr.return_type)) {
        requires_binary_collation = true;
    }
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
        const auto &fn = expr.Cast<BoundFunctionExpression>();
        if (IsStringOperationName(CanonicalFuncName(fn))) {
            has_string_op = true;
        }
    }
    ExpressionIterator::EnumerateChildren(
        expr, [&](const Expression &child) {
            InspectExpressionForStringAndCollation(child, has_string_op,
                                                   requires_binary_collation);
        });
}

void CollectBridgeStats(const FragmentNode &node, bool &has_join, bool &has_set_op,
                        bool &has_window, bool &has_cte, size_t &agg_count, size_t &scan_count) {
    switch (node.op_kind) {
    case FragmentOpKind::HASH_JOIN:
    case FragmentOpKind::DELIM_JOIN:
    case FragmentOpKind::NESTED_LOOP_JOIN:
        has_join = true;
        break;
    case FragmentOpKind::SET_OP:
        has_set_op = true;
        break;
    case FragmentOpKind::WINDOW:
        has_window = true;
        break;
    case FragmentOpKind::CTE_REF:
        has_cte = true;
        break;
    case FragmentOpKind::AGGREGATE:
        ++agg_count;
        break;
    case FragmentOpKind::SCAN:
        ++scan_count;
        break;
    default:
        break;
    }
    for (size_t i = 0; i < node.children.size(); ++i) {
        if (node.children[i]) {
            CollectBridgeStats(*node.children[i], has_join, has_set_op, has_window, has_cte,
                               agg_count, scan_count);
        }
    }
}

bool IsUnaryStreamingLogicalOp(const LogicalOperator &op) {
    if (op.children.size() != 1) {
        return false;
    }
    switch (op.type) {
    case LogicalOperatorType::LOGICAL_FILTER:
    case LogicalOperatorType::LOGICAL_PROJECTION:
    case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY:
    case LogicalOperatorType::LOGICAL_ORDER_BY:
    case LogicalOperatorType::LOGICAL_TOP_N:
    case LogicalOperatorType::LOGICAL_LIMIT:
    case LogicalOperatorType::LOGICAL_DISTINCT:
        return true;
    default:
        return false;
    }
}

bool IsSupportedLeafBaseGet(const LogicalGet &get) {
    if (!get.children.empty() || !get.bind_data || !get.function.function) {
        return false;
    }
    if (get.function.name != "seq_scan") {
        return false;
    }
    if (get.dynamic_filters || get.extra_info.sample_options ||
        !get.extra_info.file_filters.empty() || !get.projected_input.empty()) {
        return false;
    }
    return true;
}

bool IsPureLeafScanSubtree(const LogicalOperator &op) {
    if (op.type == LogicalOperatorType::LOGICAL_GET) {
        return IsSupportedLeafBaseGet(op.Cast<LogicalGet>());
    }
    if (!IsUnaryStreamingLogicalOp(op)) {
        return false;
    }
    return IsPureLeafScanSubtree(*op.children[0]);
}

uint64_t EstimateLeafBaseRows(ClientContext &context, LogicalGet &get) {
    auto table = get.GetTable();
    if (table && table->IsDuckTable()) {
        return TenzzaGetTableTotalRows(context, table->Cast<DuckTableEntry>());
    }
    if (get.has_estimated_cardinality) {
        return static_cast<uint64_t>(get.estimated_cardinality);
    }
    return static_cast<uint64_t>(get.EstimateCardinality(context));
}

bool ResolveExpressionAgainstBindings(unique_ptr<Expression> &expr,
                                      const vector<ColumnBinding> &in_bindings) {
    if (!expr) {
        return false;
    }
    if (expr->GetExpressionClass() == ExpressionClass::BOUND_SUBQUERY) {
        return false;
    }
    if (expr->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        auto &colref = expr->Cast<BoundColumnRefExpression>();
        if (colref.depth != 0) {
            return false;
        }
        for (idx_t i = 0; i < in_bindings.size(); ++i) {
            if (in_bindings[i] == colref.binding) {
                expr = make_uniq<BoundReferenceExpression>(colref.alias, colref.return_type, i);
                return true;
            }
        }
        return false;
    }
    if (expr->GetExpressionClass() == ExpressionClass::BOUND_REF) {
        auto &bref = expr->Cast<BoundReferenceExpression>();
        return bref.index < in_bindings.size();
    }
    bool ok = true;
    ExpressionIterator::EnumerateChildren(
        *expr, [&](unique_ptr<Expression> &child) {
            if (ok && !ResolveExpressionAgainstBindings(child, in_bindings)) {
                ok = false;
            }
        });
    return ok;
}

bool MapAggregateKind(const BoundAggregateExpression &agg_expr, StreamingAggKind &out_kind) {
    if (agg_expr.filter || agg_expr.order_bys) {
        return false;
    }
    const string name = CanonicalFuncName(agg_expr);
    if (name == "count_star" || (name == "count" && agg_expr.children.empty())) {
        if (agg_expr.IsDistinct()) {
            return false;
        }
        out_kind = StreamingAggKind::COUNT_STAR;
        return true;
    }
    if (agg_expr.children.size() != 1) {
        return false;
    }
    if (name == "count") {
        out_kind =
            agg_expr.IsDistinct() ? StreamingAggKind::COUNT_DISTINCT : StreamingAggKind::COUNT_COL;
        return true;
    }
    if (agg_expr.IsDistinct()) {
        return false;
    }
    if (name == "sum" || name == "sum_no_overflow") {
        out_kind = StreamingAggKind::SUM;
        return true;
    }
    if (name == "avg") {
        out_kind = StreamingAggKind::AVG;
        return true;
    }
    if (name == "min") {
        out_kind = StreamingAggKind::MIN;
        return true;
    }
    if (name == "max") {
        out_kind = StreamingAggKind::MAX;
        return true;
    }
    return false;
}

bool TryLowerUnaryStage(LogicalOperator &op, const vector<ColumnBinding> &in_bindings,
                        FragmentStreamingStage &stage_out) {
    op.ResolveOperatorTypes();
    stage_out = FragmentStreamingStage();
    stage_out.output_types = op.types;

    switch (op.type) {
    case LogicalOperatorType::LOGICAL_FILTER: {
        auto &filter = op.Cast<LogicalFilter>();
        stage_out.kind = StreamingStageKind::FILTER;
        stage_out.projection_map = filter.projection_map;
        stage_out.predicates.reserve(filter.expressions.size());
        for (size_t i = 0; i < filter.expressions.size(); ++i) {
            unique_ptr<Expression> copy = filter.expressions[i]->Copy();
            if (!ResolveExpressionAgainstBindings(copy, in_bindings)) {
                return false;
            }
            stage_out.predicates.push_back(std::move(copy));
        }
        for (size_t i = 0; i < stage_out.projection_map.size(); ++i) {
            if (stage_out.projection_map[i] >= in_bindings.size()) {
                return false;
            }
        }
        return true;
    }
    case LogicalOperatorType::LOGICAL_PROJECTION: {
        auto &proj = op.Cast<LogicalProjection>();
        stage_out.kind = StreamingStageKind::PROJECTION;
        stage_out.projections.reserve(proj.expressions.size());
        for (size_t i = 0; i < proj.expressions.size(); ++i) {
            unique_ptr<Expression> copy = proj.expressions[i]->Copy();
            if (!ResolveExpressionAgainstBindings(copy, in_bindings)) {
                return false;
            }
            stage_out.projections.push_back(std::move(copy));
        }
        return true;
    }
    case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
        auto &agg = op.Cast<LogicalAggregate>();
        if (agg.grouping_sets.size() > 1 || !agg.grouping_functions.empty()) {
            return false;
        }
        stage_out.kind = StreamingStageKind::AGGREGATE;
        stage_out.group_exprs.reserve(agg.groups.size());
        for (size_t g = 0; g < agg.groups.size(); ++g) {
            unique_ptr<Expression> copy = agg.groups[g]->Copy();
            if (!ResolveExpressionAgainstBindings(copy, in_bindings)) {
                return false;
            }
            stage_out.group_exprs.push_back(std::move(copy));
        }
        stage_out.aggregates.reserve(agg.expressions.size());
        for (size_t a = 0; a < agg.expressions.size(); ++a) {
            if (agg.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
                return false;
            }
            const auto &agg_expr = agg.expressions[a]->Cast<BoundAggregateExpression>();
            StreamingAggSpec spec;
            if (!MapAggregateKind(agg_expr, spec.kind)) {
                return false;
            }
            spec.output_type = agg_expr.return_type;
            if (spec.kind != StreamingAggKind::COUNT_STAR) {
                unique_ptr<Expression> in_copy = agg_expr.children[0]->Copy();
                if (!ResolveExpressionAgainstBindings(in_copy, in_bindings)) {
                    return false;
                }
                spec.input_expr = std::move(in_copy);
            }
            stage_out.aggregates.push_back(std::move(spec));
        }
        return true;
    }
    case LogicalOperatorType::LOGICAL_ORDER_BY: {
        auto &order = op.Cast<LogicalOrder>();
        stage_out.kind = StreamingStageKind::ORDER;
        stage_out.order_projections = order.projection_map;
        stage_out.limit = -1;
        stage_out.offset = 0;
        stage_out.orders.reserve(order.orders.size());
        for (size_t i = 0; i < order.orders.size(); ++i) {
            BoundOrderByNode copy = order.orders[i].Copy();
            if (!ResolveExpressionAgainstBindings(copy.expression, in_bindings)) {
                return false;
            }
            stage_out.orders.push_back(std::move(copy));
        }
        for (size_t i = 0; i < stage_out.order_projections.size(); ++i) {
            if (stage_out.order_projections[i] >= in_bindings.size()) {
                return false;
            }
        }
        return true;
    }
    case LogicalOperatorType::LOGICAL_TOP_N: {
        auto &topn = op.Cast<LogicalTopN>();
        stage_out.kind = StreamingStageKind::TOP_N;
        stage_out.limit = static_cast<int64_t>(topn.limit);
        stage_out.offset = static_cast<int64_t>(topn.offset);
        stage_out.orders.reserve(topn.orders.size());
        for (size_t i = 0; i < topn.orders.size(); ++i) {
            BoundOrderByNode copy = topn.orders[i].Copy();
            if (!ResolveExpressionAgainstBindings(copy.expression, in_bindings)) {
                return false;
            }
            stage_out.orders.push_back(std::move(copy));
        }
        return true;
    }
    case LogicalOperatorType::LOGICAL_LIMIT: {
        auto &lim = op.Cast<LogicalLimit>();
        if (lim.limit_val.Type() != LimitNodeType::CONSTANT_VALUE &&
            lim.limit_val.Type() != LimitNodeType::UNSET) {
            return false;
        }
        if (lim.offset_val.Type() != LimitNodeType::CONSTANT_VALUE &&
            lim.offset_val.Type() != LimitNodeType::UNSET) {
            return false;
        }
        stage_out.kind = StreamingStageKind::LIMIT;
        stage_out.limit = (lim.limit_val.Type() == LimitNodeType::CONSTANT_VALUE)
                              ? static_cast<int64_t>(lim.limit_val.GetConstantValue())
                              : -1;
        stage_out.offset = (lim.offset_val.Type() == LimitNodeType::CONSTANT_VALUE)
                               ? static_cast<int64_t>(lim.offset_val.GetConstantValue())
                               : 0;
        return true;
    }
    case LogicalOperatorType::LOGICAL_DISTINCT: {
        auto &dist = op.Cast<LogicalDistinct>();
        if (dist.distinct_type != DistinctType::DISTINCT || dist.order_by) {
            return false;
        }
        stage_out.kind = StreamingStageKind::DISTINCT;
        stage_out.distinct_targets.reserve(dist.distinct_targets.size());
        for (size_t i = 0; i < dist.distinct_targets.size(); ++i) {
            unique_ptr<Expression> copy = dist.distinct_targets[i]->Copy();
            if (!ResolveExpressionAgainstBindings(copy, in_bindings)) {
                return false;
            }
            stage_out.distinct_targets.push_back(std::move(copy));
        }
        return true;
    }
    default:
        return false;
    }
}

bool TryTranslateLogicalGetTableFilters(const LogicalGet &get,
                                        unique_ptr<TableFilterSet> &out_filters) {
    out_filters.reset();
    if (get.table_filters.filters.empty()) {
        return true;
    }
    const auto &column_ids = get.GetColumnIds();
    unique_ptr<TableFilterSet> translated = make_uniq<TableFilterSet>();
    for (auto it = get.table_filters.filters.begin(); it != get.table_filters.filters.end(); ++it) {
        bool found = false;
        idx_t rel_idx = 0;
        for (idx_t i = 0; i < column_ids.size(); ++i) {
            if (it->first == column_ids[i].GetPrimaryIndex()) {
                rel_idx = i;
                found = true;
                break;
            }
        }
        if (!found) {
            return false;
        }
        if (get.function.supports_pushdown_type) {
            const idx_t primary_col = column_ids[rel_idx].GetPrimaryIndex();
            if (primary_col >= get.returned_types.size() ||
                !get.function.supports_pushdown_type(get.returned_types[primary_col])) {
                return false;
            }
        }
        translated->filters[rel_idx] = it->second->Copy();
    }
    out_filters = std::move(translated);
    return true;
}

unique_ptr<LogicalGpuFragment> TryBuildLeafSourceFragment(
    ClientContext &context, LogicalOperator &root, const FragmentPushdownOptions &options,
    const shared_ptr<TenzzaClientContextState> &hook_state, shared_ptr<FragmentPlan> &plan_out) {
    // Collect linear chain bottom-up: chain[0] == LogicalGet, chain[1..k] == unary ops.
    vector<LogicalOperator *> chain;
    LogicalOperator *cursor = &root;
    while (cursor) {
        chain.push_back(cursor);
        if (cursor->type == LogicalOperatorType::LOGICAL_GET) {
            break;
        }
        if (!IsUnaryStreamingLogicalOp(*cursor)) {
            return nullptr;
        }
        cursor = cursor->children[0].get();
    }
    if (chain.empty() || chain.back()->type != LogicalOperatorType::LOGICAL_GET) {
        return nullptr;
    }
    std::reverse(chain.begin(), chain.end());

    auto &get = chain[0]->Cast<LogicalGet>();
    if (!IsSupportedLeafBaseGet(get)) {
        return nullptr;
    }
    get.ResolveOperatorTypes();

    const uint64_t est_base_rows = EstimateLeafBaseRows(context, get);
    if (options.leaf_min_rows > 0 && est_base_rows < options.leaf_min_rows) {
        return nullptr;
    }

    unique_ptr<TableFilterSet> translated_filters;
    if (!TryTranslateLogicalGetTableFilters(get, translated_filters)) {
        return nullptr;
    }

    unique_ptr<FunctionData> bind_copy = get.bind_data->Copy();
    if (!bind_copy) {
        return nullptr;
    }

    shared_ptr<FragmentLeafSourceSpec> leaf_spec(new FragmentLeafSourceSpec());
    leaf_spec->table_function = get.function;
    leaf_spec->bind_data = std::move(bind_copy);
    leaf_spec->column_ids = get.GetColumnIds();
    leaf_spec->projection_ids = get.projection_ids;
    leaf_spec->scan_types = get.types;
    leaf_spec->returned_types = get.returned_types;
    leaf_spec->table_filters = std::move(translated_filters);
    leaf_spec->storage_backend = StorageSourceFactory::ClassifyLogicalGet(get);
    if (auto tbl = get.GetTable()) {
        leaf_spec->table_name = tbl->name;
    }
    leaf_spec->estimated_rows = est_base_rows;

    vector<ColumnBinding> cur_bindings = get.GetColumnBindings();
    leaf_spec->stages.reserve(chain.size() - 1);
    for (size_t i = 1; i < chain.size(); ++i) {
        FragmentStreamingStage stage;
        if (!TryLowerUnaryStage(*chain[i], cur_bindings, stage)) {
            return nullptr;
        }
        cur_bindings = chain[i]->GetColumnBindings();
        leaf_spec->stages.push_back(std::move(stage));
    }

    TenzzaSupportDecision graph_decision;
    unique_ptr<FragmentNode> ir_root = FragmentPushdown::BuildFragmentGraph(root, graph_decision);
    if (!ir_root) {
        return nullptr;
    }

    root.ResolveOperatorTypes();
    const vector<ColumnBinding> final_bindings = root.GetColumnBindings();
    const vector<LogicalType> final_types = root.types;
    const idx_t final_est =
        root.has_estimated_cardinality ? root.estimated_cardinality : static_cast<idx_t>(est_base_rows);

    shared_ptr<FragmentPlan> frag_plan(new FragmentPlan());
    frag_plan->ownership_mode = FragmentOwnershipMode::LEAF_SOURCE;
    frag_plan->backend = FragmentExecutionBackend::FAST_GPU_NATIVE;
    frag_plan->selected_variant = ir_root->selected_variant;
    frag_plan->operator_family = "subtree_grouped_fixed_multi_agg";
    frag_plan->root = std::move(ir_root);
    frag_plan->output_types = final_types;
    frag_plan->support_code = TenzzaSupportCode::SUPPORTED;
    frag_plan->support_message = "bottom-up leaf source fragment pushdown";
    frag_plan->native_physical_children = 0;
    frag_plan->is_multi_stage = false;

    plan_out = frag_plan;
    return make_uniq<LogicalGpuFragment>(final_bindings, final_types, final_est,
                                         std::move(frag_plan), std::move(leaf_spec), hook_state);
}

unique_ptr<LogicalGpuFragment> TryWrapUnaryStreamingFragment(
    ClientContext &context, unique_ptr<LogicalOperator> &node,
    const shared_ptr<TenzzaClientContextState> &hook_state, shared_ptr<FragmentPlan> &plan_out) {
    if (!node || !IsUnaryStreamingLogicalOp(*node) || node->children.size() != 1) {
        return nullptr;
    }
    LogicalOperator &child = *node->children[0];
    child.ResolveOperatorTypes();
    node->ResolveOperatorTypes();

    const vector<ColumnBinding> child_bindings = child.GetColumnBindings();
    FragmentStreamingStage stage;
    if (!TryLowerUnaryStage(*node, child_bindings, stage)) {
        return nullptr;
    }

    // Build FragmentNode for just this unary operator (leaf-truncated at child boundary).
    FragmentOpKind kind = FragmentOpKind::FILTER;
    if (!FragmentPushdown::ClassifyLogicalOperator(*node, kind)) {
        return nullptr;
    }
    unique_ptr<FragmentNode> ir_node = make_uniq<FragmentNode>();
    ir_node->node_id = 0;
    ir_node->op_kind = kind;
    ir_node->op_class = FragmentOpToLogicalClass(kind);
    if (node->type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
        const auto &agg = node->Cast<LogicalAggregate>();
        ir_node->op_class =
            agg.groups.empty() ? LogicalOpClass::UNGROUPED_AGG : LogicalOpClass::GROUPED_AGG;
        ir_node->table_index = agg.group_index;
    } else if (node->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        ir_node->table_index = node->Cast<LogicalProjection>().table_index;
    }
    ir_node->output_types = node->types;
    ir_node->estimated_cardinality =
        node->has_estimated_cardinality ? static_cast<uint64_t>(node->estimated_cardinality) : 0ULL;
    ir_node->storage_backend = StorageBackendKind::DUCKDB;
    ir_node->op_summary = LogicalOperatorToString(node->type);
    ir_node->selected_variant = DefaultVariantForLogicalClass(ir_node->op_class);

    const vector<ColumnBinding> final_bindings = node->GetColumnBindings();
    const vector<LogicalType> final_types = node->types;
    const idx_t final_est =
        node->has_estimated_cardinality ? node->estimated_cardinality : node->EstimateCardinality(context);

    shared_ptr<FragmentStreamingOpSpec> streaming_spec(new FragmentStreamingOpSpec());
    streaming_spec->input_types = child.types;
    streaming_spec->stages.push_back(std::move(stage));

    shared_ptr<FragmentPlan> frag_plan(new FragmentPlan());
    frag_plan->ownership_mode = FragmentOwnershipMode::STREAMING_OPERATOR;
    frag_plan->backend = FragmentExecutionBackend::FAST_GPU_NATIVE;
    frag_plan->selected_variant = ir_node->selected_variant;
    frag_plan->operator_family = "subtree_grouped_fixed_multi_agg";
    frag_plan->root = std::move(ir_node);
    frag_plan->output_types = final_types;
    frag_plan->support_code = TenzzaSupportCode::SUPPORTED;
    frag_plan->support_message = "bottom-up streaming GPU fragment operator";
    frag_plan->native_physical_children = 1;
    frag_plan->is_multi_stage = false;

    unique_ptr<LogicalOperator> owned_child = std::move(node->children[0]);
    plan_out = frag_plan;
    return make_uniq<LogicalGpuFragment>(final_bindings, final_types, final_est,
                                         std::move(frag_plan), std::move(streaming_spec),
                                         std::move(owned_child), hook_state);
}

void WalkMixedModeBottomUp(ClientContext &context, unique_ptr<LogicalOperator> &node,
                           const FragmentPushdownOptions &options,
                           const shared_ptr<TenzzaClientContextState> &hook_state,
                           FragmentPushdownResult &result) {
    if (!node) {
        return;
    }

    // 0. Fast-path resident GPU fixed multi-agg / Top-N leaf subtree replacement
    //    (supersedes legacy LogicalGpuFragment without ever opening libtenzza_engine.so).
    //    Bypassed under AC-M4.5 Tier1Base execution tier.
    if (options.allow_leaf_source && FragmentPushdown::IsSubtreePushdownEnabled() &&
        ResolveClientExecutionTier(context, false) == ExecutionTier::Tier2Spec) {
        shared_ptr<const FragmentSubtreeMultiAggSpec> multi_agg_spec;
        vector<ColumnBinding> out_bindings;
        vector<LogicalType> out_types;
        idx_t out_est = 0;
        if (TryMatchLeafSubtreeMultiAgg(context, *node, multi_agg_spec, out_bindings, out_types,
                                        out_est)) {
            TenzzaSupportDecision graph_decision;
            unique_ptr<FragmentNode> ir_root =
                FragmentPushdown::BuildFragmentGraph(*node, graph_decision);
            shared_ptr<FragmentPlan> frag_plan(new FragmentPlan());
            frag_plan->ownership_mode = FragmentOwnershipMode::LEAF_SOURCE;
            frag_plan->backend = FragmentExecutionBackend::FAST_GPU_NATIVE;
            frag_plan->operator_family = "subtree_grouped_fixed_multi_agg";
            frag_plan->selected_variant =
                KernelRegistry::Instance().DefaultVariantForLegacyFamily(
                    "subtree_grouped_fixed_multi_agg");
            if (frag_plan->selected_variant.empty()) {
                frag_plan->selected_variant = "agg.a4_global_hash";
            }
            frag_plan->root = std::move(ir_root);
            frag_plan->output_types = out_types;
            frag_plan->support_code = TenzzaSupportCode::SUPPORTED;
            frag_plan->support_message = "resident GPU leaf multi-agg subtree pushdown";
            frag_plan->native_physical_children = 0;
            frag_plan->is_multi_stage = false;
            frag_plan->subtree_multi_agg_spec = std::move(multi_agg_spec);
            frag_plan->gpu_device_id = options.gpu_device_id;

            node = make_uniq<LogicalGpuFragment>(
                std::move(out_bindings), std::move(out_types), out_est, frag_plan,
                shared_ptr<FragmentLeafSourceSpec>(), hook_state);
            result.leaf_sources_pushed++;
            result.pushed_fragments.push_back(frag_plan);
            return;
        }
    }

    if (options.prefer_resident_multi_agg_only) {
        // Recurse into children to find resident GPU multi-agg / Top-N leaf subtrees
        // (e.g. AGGREGATE beneath HAVING / TOP_N / WINDOW / CTE / JOIN) without wrapping
        // unmatched linear chains in host CPU FragmentLeafSourceSpec.
        for (size_t i = 0; i < node->children.size(); ++i) {
            WalkMixedModeBottomUp(context, node->children[i], options, hook_state, result);
        }
        return;
    }

    // 1. Check if this subtree is a pure single-table linear leaf chain over seq_scan.
    if (IsPureLeafScanSubtree(*node)) {
        if (options.allow_leaf_source) {
            if (!FragmentPushdown::IsSubtreePushdownEnabled()) {
                // Explicitly disabled by TENZZA_GPU_SUBTREE_PUSHDOWN=0 (or TENZZA_GPU_COLUMN_STORE=0).
                return;
            }
            shared_ptr<FragmentPlan> leaf_plan;
            auto replacement =
                TryBuildLeafSourceFragment(context, *node, options, hook_state, leaf_plan);
            if (replacement) {
                node = std::move(replacement);
                result.leaf_sources_pushed++;
                result.pushed_fragments.push_back(leaf_plan);
                return;
            }
        }
        // When leaf source pushdown is explicitly turned off via options.allow_leaf_source=false,
        // still permit wrapping a unary operator above the DuckDB scan as STREAMING_OPERATOR.
        if (!options.allow_leaf_source && options.allow_streaming_operator &&
            IsUnaryStreamingLogicalOp(*node)) {
            shared_ptr<FragmentPlan> op_plan;
            auto replacement = TryWrapUnaryStreamingFragment(context, node, hook_state, op_plan);
            if (replacement) {
                node = std::move(replacement);
                result.streaming_operators_pushed++;
                result.total_native_physical_children += 1;
                result.pushed_fragments.push_back(op_plan);
                return;
            }
        }
        return;
    }

    // 2. Non-leaf or non-seq_scan subtree: recurse bottom-up into children first.
    for (size_t i = 0; i < node->children.size(); ++i) {
        WalkMixedModeBottomUp(context, node->children[i], options, hook_state, result);
    }

    // 3. After rewriting children, consider wrapping eligible unary operator as STREAMING_OPERATOR.
    if (options.allow_streaming_operator && IsUnaryStreamingLogicalOp(*node)) {
        shared_ptr<FragmentPlan> op_plan;
        auto replacement = TryWrapUnaryStreamingFragment(context, node, hook_state, op_plan);
        if (replacement) {
            node = std::move(replacement);
            result.streaming_operators_pushed++;
            result.total_native_physical_children += 1;
            result.pushed_fragments.push_back(op_plan);
        }
    }
}

} // namespace

// ============================================================================
// FragmentPushdownOptions
// ============================================================================

FragmentPushdownOptions FragmentPushdownOptions::FromContext(ClientContext &context) {
    FragmentPushdownOptions opts;
    opts.mode = GetTenzzaExecutionMode(context);
    opts.require_native = IsTenzzaRequired(context);
    opts.device = NormalizeTenzzaDevice(GetTenzzaDevice(context));
    opts.fusion_policy = GetTenzzaFusionPolicy(context);
    opts.allow_leaf_source = FragmentPushdown::IsSubtreePushdownEnabled();
    opts.allow_streaming_operator = true;
    opts.allow_gpu_fragment_executor = true;
    opts.require_gpu_runtime_ready = true;
    opts.leaf_min_rows = FragmentPushdown::LeafMinRowsFromEnv();
    return opts;
}

// ============================================================================
// FragmentPushdown Environment Controls
// ============================================================================

bool FragmentPushdown::IsSubtreePushdownEnabled() {
    const char *env = std::getenv("TENZZA_GPU_SUBTREE_PUSHDOWN");
    if (env && env[0] == '0' && env[1] == '\0') {
        return false;
    }
    const char *store_env = std::getenv("TENZZA_GPU_COLUMN_STORE");
    if (store_env && store_env[0] == '0' && store_env[1] == '\0') {
        return false;
    }
    return true;
}

bool FragmentPushdown::IsForceCpuFallbackEnabled() {
    return IsFragmentForceCpuFallbackEnabled();
}

uint64_t FragmentPushdown::LeafMinRowsFromEnv() {
    const char *env = std::getenv("TENZZA_GPU_SUBTREE_MIN_ROWS");
    if (!env || env[0] == '\0') {
        return 100000ULL;
    }
    char *end = nullptr;
    errno = 0;
    const unsigned long long parsed = std::strtoull(env, &end, 10);
    if (errno != 0 || end == env || *end != '\0') {
        return 100000ULL;
    }
    return static_cast<uint64_t>(parsed);
}

// ============================================================================
// 14-Operator Bottom-Up Classification & Graph Builder
// ============================================================================

bool FragmentPushdown::ClassifyLogicalOperator(const LogicalOperator &op,
                                               FragmentOpKind &kind_out) {
    switch (op.type) {
    case LogicalOperatorType::LOGICAL_GET:
    case LogicalOperatorType::LOGICAL_CHUNK_GET:
    case LogicalOperatorType::LOGICAL_DELIM_GET:
    case LogicalOperatorType::LOGICAL_EXPRESSION_GET:
    case LogicalOperatorType::LOGICAL_DUMMY_SCAN:
    case LogicalOperatorType::LOGICAL_EMPTY_RESULT:
        kind_out = FragmentOpKind::SCAN;
        return true;
    case LogicalOperatorType::LOGICAL_FILTER:
        kind_out = FragmentOpKind::FILTER;
        return true;
    case LogicalOperatorType::LOGICAL_PROJECTION:
        kind_out = FragmentOpKind::PROJECTION;
        return true;
    case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY:
        kind_out = FragmentOpKind::AGGREGATE;
        return true;
    case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
    case LogicalOperatorType::LOGICAL_ANY_JOIN:
    case LogicalOperatorType::LOGICAL_ASOF_JOIN:
        kind_out = FragmentOpKind::HASH_JOIN;
        return true;
    case LogicalOperatorType::LOGICAL_ORDER_BY:
        kind_out = FragmentOpKind::ORDER;
        return true;
    case LogicalOperatorType::LOGICAL_TOP_N:
        kind_out = FragmentOpKind::TOP_N;
        return true;
    case LogicalOperatorType::LOGICAL_LIMIT:
        kind_out = FragmentOpKind::LIMIT;
        return true;
    case LogicalOperatorType::LOGICAL_DISTINCT:
        kind_out = FragmentOpKind::DISTINCT;
        return true;
    case LogicalOperatorType::LOGICAL_WINDOW:
        kind_out = FragmentOpKind::WINDOW;
        return true;
    case LogicalOperatorType::LOGICAL_UNION:
    case LogicalOperatorType::LOGICAL_INTERSECT:
    case LogicalOperatorType::LOGICAL_EXCEPT:
        kind_out = FragmentOpKind::SET_OP;
        return true;
    case LogicalOperatorType::LOGICAL_CTE_REF:
    case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE:
    case LogicalOperatorType::LOGICAL_RECURSIVE_CTE:
        kind_out = FragmentOpKind::CTE_REF;
        return true;
    case LogicalOperatorType::LOGICAL_DELIM_JOIN:
    case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
        kind_out = FragmentOpKind::DELIM_JOIN;
        return true;
    case LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
    case LogicalOperatorType::LOGICAL_POSITIONAL_JOIN:
        kind_out = FragmentOpKind::NESTED_LOOP_JOIN;
        return true;
    default:
        return false;
    }
}

unique_ptr<FragmentNode> FragmentPushdown::BuildFragmentGraph(const LogicalOperator &root,
                                                              uint32_t &next_node_id,
                                                              TenzzaSupportDecision &decision) {
    // Bottom-up: classify children first so post-order IDs and storage tags propagate upward.
    vector<unique_ptr<FragmentNode>> child_nodes;
    child_nodes.reserve(root.children.size());
    for (size_t i = 0; i < root.children.size(); ++i) {
        if (!root.children[i]) {
            decision = TenzzaSupportDecision(false, TenzzaSupportCode::UNSUPPORTED_LOGICAL_OPERATOR,
                                           "Null child operator in logical plan",
                                           LogicalOperatorToString(root.type));
            return nullptr;
        }
        auto child_node = BuildFragmentGraph(*root.children[i], next_node_id, decision);
        if (!child_node) {
            return nullptr;
        }
        child_nodes.push_back(std::move(child_node));
    }

    FragmentOpKind kind = FragmentOpKind::SCAN;
    if (!ClassifyLogicalOperator(root, kind)) {
        const string op_name = LogicalOperatorToString(root.type);
        decision = TenzzaSupportDecision(false, TenzzaSupportCode::UNSUPPORTED_LOGICAL_OPERATOR,
                                       "Logical operator outside Fragment IR: " + op_name, op_name);
        return nullptr;
    }

    unique_ptr<FragmentNode> node = make_uniq<FragmentNode>();
    node->node_id = next_node_id++;
    node->op_kind = kind;
    node->op_class = FragmentOpToLogicalClass(kind);
    node->output_types = root.types;
    node->estimated_cardinality =
        root.has_estimated_cardinality ? static_cast<uint64_t>(root.estimated_cardinality) : 0ULL;

    for (size_t i = 0; i < root.types.size(); ++i) {
        if (HasNonBinaryVarcharCollation(root.types[i])) {
            node->requires_binary_collation = true;
        }
    }

    bool has_string_op = false;
    for (size_t i = 0; i < root.expressions.size(); ++i) {
        if (root.expressions[i]) {
            InspectExpressionForStringAndCollation(*root.expressions[i], has_string_op,
                                                   node->requires_binary_collation);
        }
    }

    if (child_nodes.size() == 1 && child_nodes[0]) {
        node->storage_backend = child_nodes[0]->storage_backend;
    }

    switch (root.type) {
    case LogicalOperatorType::LOGICAL_GET: {
        const auto &get = root.Cast<LogicalGet>();
        node->table_index = get.table_index;
        node->storage_backend = StorageSourceFactory::ClassifyLogicalGet(get);
        node->op_summary = "GET(" + get.function.name + ")";
        break;
    }
    case LogicalOperatorType::LOGICAL_FILTER:
        if (has_string_op) {
            node->op_class = LogicalOpClass::STRING_OP;
        }
        node->op_summary = "FILTER(" + std::to_string(root.expressions.size()) + ")";
        break;
    case LogicalOperatorType::LOGICAL_PROJECTION: {
        const auto &proj = root.Cast<LogicalProjection>();
        node->table_index = proj.table_index;
        if (has_string_op) {
            node->op_class = LogicalOpClass::STRING_OP;
        }
        ScalarSubqueryErrorGuardDesc sq_guard;
        if (MatchScalarSubqueryErrorGuard(root, sq_guard)) {
            node->op_summary = "PROJECTION(SCALAR_SUBQUERY_GUARD)";
        } else if (IsCompressedMaterializationProjection(proj)) {
            node->op_summary = "PROJECTION(COMPRESSED_MATERIALIZATION)";
        } else {
            node->op_summary = "PROJECTION(" + std::to_string(proj.expressions.size()) + ")";
        }
        break;
    }
    case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
        const auto &agg = root.Cast<LogicalAggregate>();
        ExtendedAggregateLoweringDesc agg_desc;
        if (!LowerExtendedAggregateOperator(agg, agg_desc)) {
            decision = TenzzaSupportDecision(false, agg_desc.support_code, agg_desc.fail_reason,
                                           "AGGREGATE");
            return nullptr;
        }
        node->table_index = agg.group_index;
        node->op_class = (agg.groups.empty() && !agg_desc.has_grouping_sets)
                             ? LogicalOpClass::UNGROUPED_AGG
                             : LogicalOpClass::GROUPED_AGG;
        if (agg_desc.collation_is_non_binary) {
            node->requires_binary_collation = true;
        }
        std::string summary = "AGGREGATE(groups=" + std::to_string(agg.groups.size()) +
                              ",aggs=" + std::to_string(agg.expressions.size());
        if (agg_desc.has_grouping_sets) {
            summary += ",grouping_sets=" + std::to_string(agg_desc.grouping_sets.size());
        }
        if (agg_desc.has_extended_agg) {
            summary += ",ext";
        }
        if (agg_desc.has_agg_filter) {
            summary += ",filtered";
        }
        TwoStageGpuAggDesc two_stage;
        if (MatchTwoStageGpuAggregate(root, two_stage)) {
            summary += two_stage.has_compressed_materialization_wrapper ? ",two_stage_cm"
                                                                      : ",two_stage";
        }
        summary += ")";
        node->op_summary = summary;
        break;
    }
    case LogicalOperatorType::LOGICAL_COMPARISON_JOIN: {
        const auto &join = root.Cast<LogicalComparisonJoin>();
        node->op_summary = "HASH_JOIN(" + JoinTypeToString(join.join_type) + ")";
        break;
    }
    case LogicalOperatorType::LOGICAL_ANY_JOIN:
        node->op_summary = "HASH_JOIN(ANY)";
        break;
    case LogicalOperatorType::LOGICAL_DELIM_JOIN: {
        const auto &join = root.Cast<LogicalComparisonJoin>();
        node->op_summary = join.delim_flipped ? "RIGHT_DELIM_JOIN" : "DELIM_JOIN";
        break;
    }
    case LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
        node->op_summary = "NESTED_LOOP_JOIN(CROSS_PRODUCT)";
        break;
    case LogicalOperatorType::LOGICAL_ORDER_BY: {
        const auto &ord = root.Cast<LogicalOrder>();
        node->op_summary = "ORDER(" + std::to_string(ord.orders.size()) + ")";
        break;
    }
    case LogicalOperatorType::LOGICAL_TOP_N: {
        const auto &topn = root.Cast<LogicalTopN>();
        node->op_summary = "TOP_N(limit=" + std::to_string(topn.limit) +
                           ",offset=" + std::to_string(topn.offset) + ")";
        break;
    }
    case LogicalOperatorType::LOGICAL_LIMIT:
        node->op_summary = "LIMIT";
        break;
    case LogicalOperatorType::LOGICAL_DISTINCT:
        node->op_summary = "DISTINCT";
        break;
    case LogicalOperatorType::LOGICAL_WINDOW: {
        const auto &win = root.Cast<LogicalWindow>();
        node->table_index = win.window_index;
        node->op_summary = "WINDOW(" + std::to_string(win.expressions.size()) + ")";
        break;
    }
    case LogicalOperatorType::LOGICAL_UNION:
    case LogicalOperatorType::LOGICAL_INTERSECT:
    case LogicalOperatorType::LOGICAL_EXCEPT: {
        const auto &setop = root.Cast<LogicalSetOperation>();
        node->table_index = setop.table_index;
        node->op_summary = LogicalOperatorToString(root.type);
        break;
    }
    case LogicalOperatorType::LOGICAL_CTE_REF: {
        const auto &cte = root.Cast<LogicalCTERef>();
        node->table_index = cte.table_index;
        node->op_summary = "CTE_REF";
        break;
    }
    default:
        node->op_summary = LogicalOperatorToString(root.type);
        break;
    }

    node->selected_variant = DefaultVariantForLogicalClass(node->op_class);

    ExtendedAnalyticalOpDesc ext_desc;
    if (TryLowerExtendedAnalyticalOperator(root, ext_desc)) {
        if (!ext_desc.ok) {
            decision = TenzzaSupportDecision(false, ext_desc.support_code, ext_desc.error_message,
                                           ext_desc.op_summary);
            return nullptr;
        }
        if (root.type != LogicalOperatorType::LOGICAL_DUMMY_SCAN) {
            node->op_kind = ext_desc.fragment_op_kind;
            node->op_class = ext_desc.op_class;
        }
        if (!ext_desc.op_summary.empty()) {
            node->op_summary = ext_desc.op_summary;
        }
        if (!ext_desc.selected_variant.empty()) {
            node->selected_variant = ext_desc.selected_variant;
        }
        if (ext_desc.requires_binary_collation) {
            node->requires_binary_collation = true;
        }
        if (root.type == LogicalOperatorType::LOGICAL_CHUNK_GET) {
            node->table_index = ext_desc.column_data_scan.table_index;
            if (node->estimated_cardinality == 0) {
                node->estimated_cardinality = ext_desc.column_data_scan.row_count;
            }
        } else if (root.type == LogicalOperatorType::LOGICAL_MATERIALIZED_CTE ||
                   root.type == LogicalOperatorType::LOGICAL_RECURSIVE_CTE) {
            node->table_index = ext_desc.cte.table_index;
        } else if (root.type == LogicalOperatorType::LOGICAL_DELIM_GET) {
            node->table_index = ext_desc.delim.table_index;
        }
    }

    if (root.type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
        root.type == LogicalOperatorType::LOGICAL_CROSS_PRODUCT ||
        root.type == LogicalOperatorType::LOGICAL_ANY_JOIN) {
        ScalarSubqueryJoinRhsDesc sq_join;
        if (MatchScalarSubqueryJoinRhs(root, sq_join)) {
            node->op_summary += (sq_join.kind == ScalarSubqueryRhsKind::FIRST_WITH_ERROR_GUARD)
                                    ? "[SCALAR_SUBQUERY_GUARD]"
                                    : "[SCALAR_SUBQUERY_AGG]";
        }
    }

    node->children = std::move(child_nodes);

    decision = TenzzaSupportDecision(true, TenzzaSupportCode::SUPPORTED, "Fragment IR built",
                                   node->op_summary);
    return node;
}

unique_ptr<FragmentNode> FragmentPushdown::BuildFragmentGraph(const LogicalOperator &root,
                                                              TenzzaSupportDecision &decision) {
    uint32_t next_id = 0;
    return BuildFragmentGraph(root, next_id, decision);
}

// ============================================================================
// Multi-Stage Graph Detection & Whole-Query GPU-Native Analysis / Rewrite
// ============================================================================

bool FragmentPushdown::IsMultiStageFragmentGraph(const FragmentNode &node) {
    bool has_join = false;
    bool has_set_op = false;
    bool has_window = false;
    bool has_cte = false;
    size_t agg_count = 0;
    size_t scan_count = 0;
    CollectBridgeStats(node, has_join, has_set_op, has_window, has_cte, agg_count, scan_count);
    return has_join || has_set_op || has_window || has_cte || agg_count >= 2 || scan_count >= 2;
}

shared_ptr<FragmentPlan> FragmentPushdown::AnalyzeWholeQuery(
    ClientContext &context, const LogicalOperator &root, const FragmentPushdownOptions &options) {
    shared_ptr<FragmentPlan> plan(new FragmentPlan());
    plan->ownership_mode = FragmentOwnershipMode::WHOLE_QUERY_ROOT;
    plan->backend = FragmentExecutionBackend::FAST_GPU_NATIVE;
    plan->native_physical_children = 0;
    plan->output_types = root.types;
    plan->gpu_device_id = options.gpu_device_id;
    plan->forced_variant_id = options.forced_variant;

    if (options.mode == TenzzaExecutionMode::DUCKDB) {
        TenzzaSupportDecision ignored;
        plan->root = BuildFragmentGraph(root, ignored);
        plan->support_code = TenzzaSupportCode::MODE_DUCKDB;
        plan->support_message = "execution mode is duckdb";
        return plan;
    }

    TenzzaSupportDecision graph_decision;
    plan->root = BuildFragmentGraph(root, graph_decision);
    if (!plan->root) {
        plan->support_code = graph_decision.code;
        plan->support_message = graph_decision.message;
        return plan;
    }
    plan->is_multi_stage = IsMultiStageFragmentGraph(*plan->root);

    if (NormalizeTenzzaDevice(options.device) == "cpu") {
        plan->support_code = TenzzaSupportCode::BACKEND_UNAVAILABLE;
        plan->support_message = "CPU device cannot execute GPU-native FragmentPlan";
        return plan;
    }

    std::string exec_fail;
    shared_ptr<ExecNode> exec_root = LowerLogicalPlanToExecTree(context, root, exec_fail);
    if (exec_root) {
        if (!options.forced_variant.empty() &&
            !IsForcedVariantEligibleForExecTree(*exec_root, options.forced_variant)) {
            plan->support_code = TenzzaSupportCode::UNSUPPORTED_LOGICAL_OPERATOR;
            plan->support_message = "INELIGIBLE_FORCED_VARIANT: " + options.forced_variant;
            return plan;
        }
        plan->backend = FragmentExecutionBackend::FAST_GPU_NATIVE;
        plan->support_code = TenzzaSupportCode::SUPPORTED;
        plan->support_message = "native GPU fragment execution";
        plan->operator_family = "native_stage_graph";
        plan->selected_variant =
            options.forced_variant.empty() ? string("fast_gpu_native") : options.forced_variant;
        plan->exec_root = std::move(exec_root);
        plan->native_physical_children = 0;
        return plan;
    }

    const TenzzaSupportCode err_code =
        (exec_fail.find("NON_BINARY_COLLATION") != std::string::npos ||
         exec_fail.find("UNSUPPORTED_DATE_TRUNC") != std::string::npos ||
         exec_fail.find("UNSUPPORTED_REGEXP_REPLACE") != std::string::npos)
            ? TenzzaSupportCode::UNSUPPORTED_EXPRESSION
            : TenzzaSupportCode::NATIVE_PLAN_UNAVAILABLE;
    plan->support_code = err_code;
    plan->support_message =
        exec_fail.empty() ? string("native GPU fragment lowering declined") : exec_fail;
    plan->native_physical_children = 0;
    return plan;
}

FragmentPushdownResult FragmentPushdown::RewriteWholeQuery(
    ClientContext &context, unique_ptr<LogicalOperator> &plan,
    const FragmentPushdownOptions &options, shared_ptr<TenzzaClientContextState> hook_state) {
    FragmentPushdownResult result;
    result.ownership_mode = FragmentOwnershipMode::WHOLE_QUERY_ROOT;

    if (!plan) {
        result.decision = TenzzaSupportDecision(false, TenzzaSupportCode::NATIVE_PLAN_UNAVAILABLE,
                                              "null logical plan");
        return result;
    }

    plan->ResolveOperatorTypes();

    if (options.mode == TenzzaExecutionMode::DUCKDB) {
        result.decision = TenzzaSupportDecision(false, TenzzaSupportCode::MODE_DUCKDB,
                                              "execution mode is duckdb");
        return result;
    }

    if (NormalizeTenzzaDevice(options.device) == "cpu") {
        result.decision = TenzzaSupportDecision(false, TenzzaSupportCode::BACKEND_UNAVAILABLE,
                                              "CPU device cannot execute GPU-native FragmentPlan");
        return result;
    }

    if (!options.allow_gpu_fragment_executor) {
        result.decision = TenzzaSupportDecision(false, TenzzaSupportCode::NATIVE_PLAN_UNAVAILABLE,
                                              "GPU fragment executor disabled by options");
        return result;
    }

    if (options.require_gpu_runtime_ready && !IsEngineRuntimeReady()) {
        result.decision = TenzzaSupportDecision(false, TenzzaSupportCode::BACKEND_UNAVAILABLE,
                                              "GPU fast runtime is unavailable");
        return result;
    }

    shared_ptr<FragmentPlan> frag_plan = AnalyzeWholeQuery(context, *plan, options);
    result.plan = frag_plan;

    if (!frag_plan || frag_plan->support_code != TenzzaSupportCode::SUPPORTED ||
        !frag_plan->exec_root) {
        const TenzzaSupportCode code = frag_plan ? frag_plan->support_code
                                               : TenzzaSupportCode::NATIVE_PLAN_UNAVAILABLE;
        const string msg = (frag_plan && !frag_plan->support_message.empty())
                               ? frag_plan->support_message
                               : string("whole-query fragment pushdown declined");
        result.decision = TenzzaSupportDecision(false, code, msg);
        result.pushed_down = false;
        result.total_native_physical_children = 0;
        return result;
    }

    const vector<ColumnBinding> bindings = plan->GetColumnBindings();
    const vector<LogicalType> out_types = plan->types;
    const idx_t est_rows = plan->has_estimated_cardinality ? plan->estimated_cardinality
                                                           : plan->EstimateCardinality(context);
    if (options.mode == TenzzaExecutionMode::AUTO && !options.require_native) {
        frag_plan->cpu_fallback_logical_plan = std::move(plan);
    }

    frag_plan->native_physical_children = 0;
    plan = make_uniq<LogicalGpuFragment>(bindings, out_types, est_rows, frag_plan,
                                         shared_ptr<FragmentLeafSourceSpec>(), hook_state);
    result.pushed_down = true;
    result.leaf_sources_pushed = 1;
    result.total_native_physical_children = 0;
    result.pushed_fragments.push_back(frag_plan);
    result.decision = TenzzaSupportDecision(true, TenzzaSupportCode::SUPPORTED,
                                          "native GPU fragment root");
    return result;
}

// ============================================================================
// Mixed Mode Bottom-Up Rewrite (--mode auto && !require_native)
// ============================================================================

FragmentPushdownResult FragmentPushdown::RewriteMixedMode(
    ClientContext &context, unique_ptr<LogicalOperator> &plan,
    const FragmentPushdownOptions &options, shared_ptr<TenzzaClientContextState> hook_state) {
    FragmentPushdownResult result;
    result.ownership_mode = FragmentOwnershipMode::LEAF_SOURCE;

    if (!plan) {
        result.decision = TenzzaSupportDecision(false, TenzzaSupportCode::NATIVE_PLAN_UNAVAILABLE,
                                              "null logical plan");
        return result;
    }

    if (options.mode != TenzzaExecutionMode::AUTO || options.require_native) {
        result.decision = TenzzaSupportDecision(
            false, TenzzaSupportCode::NATIVE_PLAN_UNAVAILABLE,
            "mixed-mode fragment pushdown is strictly scoped to --mode auto without --require-native");
        return result;
    }

    WalkMixedModeBottomUp(context, plan, options, hook_state, result);

    result.pushed_down = (result.leaf_sources_pushed > 0 || result.streaming_operators_pushed > 0);
    if (result.streaming_operators_pushed > 0) {
        result.ownership_mode = FragmentOwnershipMode::STREAMING_OPERATOR;
    } else {
        result.ownership_mode = FragmentOwnershipMode::LEAF_SOURCE;
    }
    if (!result.pushed_fragments.empty()) {
        result.plan = result.pushed_fragments.back();
    }

    if (result.pushed_down) {
        result.decision = TenzzaSupportDecision(true, TenzzaSupportCode::SUPPORTED,
                                              "mixed-mode bottom-up fragment pushdown");
    } else {
        result.decision = TenzzaSupportDecision(false, TenzzaSupportCode::NATIVE_PLAN_UNAVAILABLE,
                                              "no eligible leaf or streaming fragments found");
    }
    return result;
}

// ============================================================================
// Unified Entrypoint
// ============================================================================

FragmentPushdownResult FragmentPushdown::Run(ClientContext &context,
                                             unique_ptr<LogicalOperator> &plan,
                                             const FragmentPushdownOptions &options,
                                             shared_ptr<TenzzaClientContextState> hook_state) {
    if (options.mode == TenzzaExecutionMode::DUCKDB) {
        FragmentPushdownResult res;
        res.ownership_mode = FragmentOwnershipMode::WHOLE_QUERY_ROOT;
        res.decision = TenzzaSupportDecision(false, TenzzaSupportCode::MODE_DUCKDB,
                                           "execution mode is duckdb");
        return res;
    }

    const bool strict_whole_query = options.mode == TenzzaExecutionMode::GPU ||
                                    options.require_native;
    if (strict_whole_query) {
        return RewriteWholeQuery(context, plan, options, hook_state);
    }

    // --mode auto && !require_native: attempt childless WHOLE_QUERY_ROOT first;
    // if declined, perform bottom-up mixed-mode LEAF_SOURCE + STREAMING_OPERATOR pushdown
    // unless a forced physical variant was explicitly rejected as ineligible.
    FragmentPushdownResult whole = RewriteWholeQuery(context, plan, options, hook_state);
    if (whole.pushed_down) {
        return whole;
    }
    if (!options.forced_variant.empty() &&
        whole.decision.message.find("INELIGIBLE_FORCED_VARIANT") != string::npos) {
        return whole;
    }
    return RewriteMixedMode(context, plan, options, hook_state);
}

} // namespace tenzza
} // namespace duckdb
