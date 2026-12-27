// SPDX-License-Identifier: Apache-2.0 AND LicenseRef-MITNAR-1.0
// The ASOF partition lowering change is licensed under LicenseRef-MITNAR-1.0.
// Native GPU relational fragment executor:
//   - CanLowerLogicalPlanToExec
//   - LowerLogicalPlanToExecTree
//   - ExecuteExecTreeOnGpu
// Powered exclusively by libtenzza_engine.so without ever loading libtenzza_engine.so.
// Strict -std=c++11.

#include "executor/fragment_executor.hpp"

#include "planner/asof_partition_policy.hpp"
#include "planner/expr_program_lowerer.hpp"
#include "planner/fragment_pushdown.hpp"
#include "planner/func_alias_canonical.hpp"
#include "planner/fragment_tpch_ops.hpp"
#include "planner/column_type.hpp"
#include "abi/ops_dispatch.hpp"
#include "planner/kernel_registry.hpp"
#include "abi/column_bridge.hpp"
#include "executor/cancel_bridge.hpp"
#include "executor/dag_cte_cache.hpp"
#include "executor/explain_analyze.hpp"
#include "executor/expr_eval.hpp"
#include "executor/expr_eval_ext.hpp"
#include "executor/fragment_expr_validation.hpp"
#include "executor/ops_agg_distinct_ext.hpp"
#include "executor/ops_agg_hll_ext.hpp"
#include "executor/ops_m4_general.hpp"
#include "executor/ops_relational_ext.hpp"
#include "executor/ops_window_distinct.hpp"
#include "executor/ops_window_framed_distinct.hpp"
#include "executor/temporal_eval_extended.hpp"
#include "planner/regexp_literal.hpp"
#include "executor/morsel_executor.hpp"
#include "executor/operators/agg_sink.hpp"
#include "executor/operators/cte_delim_sink.hpp"
#include "executor/operators/join_sink_probe.hpp"
#include "executor/operators/scan_source.hpp"
#include "executor/operators/window_sort_setop_sink.hpp"
#include "executor/pipeline_executor.hpp"
#include "executor/result_emit.hpp"
#include "planner/gpu_cost_model.hpp"
#include "planner/gpu_post_optimizer.hpp"
#include "planner/pipeline_builder/pipeline_builder.hpp"
#include "abi/primitives_loader.hpp"
#include "tenzza_execution_mode.hpp"
#include "tenzza_optimizer_hook.hpp"
#include "storage/tzdb_duck_bridge.hpp"
#include "storage/tzdb_table_function.hpp"

#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/function/table/table_scan.hpp"
#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/execution/execution_context.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression/bound_window_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/planner/filter/conjunction_filter.hpp"
#include "duckdb/planner/filter/optional_filter.hpp"
#include "duckdb/planner/operator/logical_aggregate.hpp"
#include "duckdb/planner/operator/logical_any_join.hpp"
#include "duckdb/planner/operator/logical_column_data_get.hpp"
#include "duckdb/planner/operator/logical_comparison_join.hpp"
#include "duckdb/planner/operator/logical_cross_product.hpp"
#include "duckdb/planner/operator/logical_cteref.hpp"
#include "duckdb/planner/operator/logical_delim_get.hpp"
#include "duckdb/planner/operator/logical_distinct.hpp"
#include "duckdb/planner/operator/logical_dummy_scan.hpp"
#include "duckdb/planner/operator/logical_empty_result.hpp"
#include "duckdb/planner/operator/logical_expression_get.hpp"
#include "duckdb/planner/operator/logical_filter.hpp"
#include "duckdb/planner/operator/logical_get.hpp"
#include "duckdb/planner/operator/logical_limit.hpp"
#include "duckdb/planner/operator/logical_materialized_cte.hpp"
#include "duckdb/planner/operator/logical_order.hpp"
#include "duckdb/planner/operator/logical_projection.hpp"
#include "duckdb/planner/operator/logical_set_operation.hpp"
#include "duckdb/planner/operator/logical_top_n.hpp"
#include "duckdb/planner/operator/logical_window.hpp"

#include <algorithm>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace duckdb {
namespace tenzza {

namespace {

bool ValidateExprCollation(const Expression &expr, std::string &fail_reason) {
    std::string coll;
    if (ExprProgramLowerer::HasNonBinaryVarcharCollation(expr, coll)) {
        fail_reason = "NON_BINARY_COLLATION: " + coll;
        return false;
    }
    return ValidateExprUnsupportedFunctions(expr, fail_reason);
}

bool ClassifyAggregateForExec(const BoundAggregateExpression &ba,
                                 ExecExtendedAggSpec &spec_out,
                                 std::string &fail_reason) {
    ExtendedAggItemDesc item;
    // ValidateExprCollation already checked the entire expression tree.
    // Resolving a FILTER recursively is independent of single-program fusion.
    const bool ok = TryClassifyExtendedAggregate(ba, item, true);
    if (!ok) {
        fail_reason = item.fail_reason;
        return false;
    }
    spec_out = ExecExtendedAggSpec();
    spec_out.agg_op = item.agg_op;
    spec_out.is_extended_op = item.is_extended_op;
    spec_out.is_distinct = item.is_distinct;
    spec_out.is_first_any_value = item.is_first_any_value;
    spec_out.has_filter = item.has_filter;
    spec_out.has_order_arg = item.has_order_arg;
    spec_out.is_quantile = item.is_quantile;
    spec_out.order_col_is_non_binary_collation = item.order_col_is_non_binary_collation;
    spec_out.order_col_idx = item.ext_spec.order_col_idx;
    spec_out.quantile_q = item.quantile_q;
    spec_out.quantile_desc = item.quantile_desc;
    spec_out.ext_spec = item.ext_spec;
    spec_out.is_m4_general_agg = item.is_m4_general_agg;
    spec_out.string_agg_sep = item.string_agg_sep;
    spec_out.string_agg_sep_is_null = item.string_agg_sep_is_null;
    spec_out.preserve_null_elements = item.preserve_null_elements;
    spec_out.multi_quantiles = item.multi_quantiles;
    spec_out.multi_quantile_desc = item.multi_quantile_desc;
    if (ba.IsDistinct() && (item.agg_op == TENZZA_AGG_OP_MODE ||
                            item.agg_op == TENZZA_AGG_OP_MULTI_QUANTILE_CONT ||
                            item.agg_op == TENZZA_AGG_OP_MULTI_QUANTILE_DISC)) {
        // Route DISTINCT MODE / multi-point QUANTILE through ExecuteCustomDistinctAggregateNode
        // rather than letting NodeHasM4GeneralAggregates bypass GPU deduplication.
        spec_out.agg_op = TENZZA_AGG_OP_COUNT_DISTINCT;
        spec_out.is_extended_op = true;
    }
    return true;
}

// Strips strictly optional table filters (`OPTIONAL_FILTER`, e.g. runtime Top-N/Join dynamic
// pruning hints or partial-pushdown zone-map hints whose exact predicate is always enforced by
// a parent operator). Returns `nullptr` when the filter reduces to tautologically TRUE (no-op).
// Non-optional filter types are preserved untouched.
unique_ptr<TableFilter> StripOptionalTableFilter(const TableFilter &tf, int depth = 0) {
    if (depth > 16) {
        return tf.Copy();
    }
    switch (tf.filter_type) {
    case TableFilterType::OPTIONAL_FILTER:
    case TableFilterType::DYNAMIC_FILTER:
        return nullptr;
    case TableFilterType::CONJUNCTION_AND: {
        const ConjunctionAndFilter &conj = tf.Cast<ConjunctionAndFilter>();
        vector<unique_ptr<TableFilter>> kept;
        kept.reserve(conj.child_filters.size());
        for (size_t i = 0; i < conj.child_filters.size(); ++i) {
            if (!conj.child_filters[i]) {
                continue;
            }
            unique_ptr<TableFilter> child =
                StripOptionalTableFilter(*conj.child_filters[i], depth + 1);
            if (child) {
                kept.push_back(std::move(child));
            }
        }
        if (kept.empty()) {
            return nullptr;
        }
        if (kept.size() == 1u) {
            return std::move(kept[0]);
        }
        unique_ptr<ConjunctionAndFilter> out = make_uniq<ConjunctionAndFilter>();
        out->child_filters = std::move(kept);
        return unique_ptr<TableFilter>(std::move(out));
    }
    case TableFilterType::CONJUNCTION_OR: {
        const ConjunctionOrFilter &conj = tf.Cast<ConjunctionOrFilter>();
        if (conj.child_filters.empty()) {
            return tf.Copy();
        }
        vector<unique_ptr<TableFilter>> kept;
        kept.reserve(conj.child_filters.size());
        for (size_t i = 0; i < conj.child_filters.size(); ++i) {
            if (!conj.child_filters[i]) {
                continue;
            }
            unique_ptr<TableFilter> child =
                StripOptionalTableFilter(*conj.child_filters[i], depth + 1);
            if (!child) {
                // Any tautologically TRUE branch makes the disjunction tautologically TRUE.
                return nullptr;
            }
            kept.push_back(std::move(child));
        }
        if (kept.empty()) {
            return tf.Copy();
        }
        if (kept.size() == 1u) {
            return std::move(kept[0]);
        }
        unique_ptr<ConjunctionOrFilter> out = make_uniq<ConjunctionOrFilter>();
        out->child_filters = std::move(kept);
        return unique_ptr<TableFilter>(std::move(out));
    }
    default:
        return tf.Copy();
    }
}

unique_ptr<TableFilterSet> CloneAndRemapTableFilters(const TableFilterSet &src_filters,
                                                     const vector<ColumnIndex> &column_ids,
                                                     std::string &fail_reason) {
    unique_ptr<TableFilterSet> remapped = make_uniq<TableFilterSet>();
    for (const auto &entry : src_filters.filters) {
        if (!entry.second) {
            continue;
        }
        unique_ptr<TableFilter> stripped = StripOptionalTableFilter(*entry.second);
        if (!stripped) {
            continue;
        }
        bool found = false;
        idx_t rel_idx = 0;
        for (idx_t i = 0; i < column_ids.size(); ++i) {
            if (entry.first == column_ids[i].GetPrimaryIndex()) {
                rel_idx = i;
                found = true;
                break;
            }
        }
        if (!found) {
            fail_reason = "Could not map table filter column index into LogicalGet column_ids";
            return nullptr;
        }
        remapped->filters[rel_idx] = std::move(stripped);
    }
    return remapped;
}

shared_ptr<ColumnDataCollection> CloneColumnDataCollection(ClientContext &context,
                                                           const ColumnDataCollection &src) {
    shared_ptr<ColumnDataCollection> dst =
        make_shared_ptr<ColumnDataCollection>(context, src.Types());
    if (src.Count() == 0) {
        return dst;
    }
    ColumnDataScanState scan_state;
    src.InitializeScan(scan_state);
    DataChunk chunk;
    src.InitializeScanChunk(chunk);
    ColumnDataAppendState append_state;
    dst->InitializeAppend(append_state);
    while (src.Scan(scan_state, chunk)) {
        dst->Append(append_state, chunk);
    }
    return dst;
}

bool ValidateColumnIdsCollation(const LogicalGet &get, const vector<ColumnIndex> &column_ids,
                                std::string &fail_reason) {
    for (size_t i = 0u; i < column_ids.size(); ++i) {
        const ColumnIndex &ci = column_ids[i];
        if (!ci.IsVirtualColumn() && ci.GetPrimaryIndex() < get.returned_types.size()) {
            if (!ValidateSupportedTypeAndCollation(get.returned_types[ci.GetPrimaryIndex()],
                                                   fail_reason)) {
                return false;
            }
        } else if (ci.IsVirtualColumn()) {
            auto vit = get.virtual_columns.find(ci.GetPrimaryIndex());
            if (vit != get.virtual_columns.end() &&
                !ValidateSupportedTypeAndCollation(vit->second.type, fail_reason)) {
                return false;
            }
        }
    }
    return true;
}

bool LowerOrderSpecs(const vector<BoundOrderByNode> &src_orders, vector<ExecOrderSpec> &dst_orders,
                     std::string &fail_reason) {
    dst_orders.reserve(src_orders.size());
    for (size_t i = 0u; i < src_orders.size(); ++i) {
        if (!src_orders[i].expression ||
            !ValidateExprCollation(*src_orders[i].expression, fail_reason)) {
            return false;
        }
        ExecOrderSpec spec;
        spec.type = src_orders[i].type;
        spec.null_order = src_orders[i].null_order;
        spec.expression = src_orders[i].expression->Copy();
        dst_orders.push_back(std::move(spec));
    }
    return true;
}

void AttachScalarSubqueryRhsMeta(const LogicalOperator &op, ExecNode &node) {
    ScalarSubqueryJoinRhsDesc sq_join;
    if (MatchScalarSubqueryJoinRhs(op, sq_join)) {
        node.has_scalar_subquery_rhs = true;
        node.scalar_subquery_child_idx = sq_join.scalar_child_idx;
    }
}

shared_ptr<ExecNode> LowerNodeRecursive(ClientContext &context, const LogicalOperator &op,
                                        std::string &fail_reason);

shared_ptr<ExecNode> FinishLowerChildren(ClientContext &context, const LogicalOperator &op,
                                         shared_ptr<ExecNode> node, size_t expected_children,
                                         const char *count_err, std::string &fail_reason) {
    if (expected_children != std::numeric_limits<size_t>::max() &&
        op.children.size() != expected_children) {
        fail_reason = count_err;
        return nullptr;
    }
    node->children.reserve(op.children.size());
    for (size_t i = 0u; i < op.children.size(); ++i) {
        shared_ptr<ExecNode> ch = LowerNodeRecursive(context, *op.children[i], fail_reason);
        if (!ch) return nullptr;
        node->children.push_back(std::move(ch));
    }
    return node;
}

shared_ptr<ExecNode> LowerNodeRecursive(ClientContext &context, const LogicalOperator &op,
                                           std::string &fail_reason) {
    LogicalOperator &mut_op = const_cast<LogicalOperator &>(op);
    if (mut_op.types.empty()) {
        mut_op.ResolveOperatorTypes();
    }

    if (!ValidateSupportedTypesAndCollation(mut_op.types, fail_reason)) {
        return nullptr;
    }

    shared_ptr<ExecNode> node = make_shared_ptr<ExecNode>();
    node->original_type = op.type;
    node->output_types = mut_op.types;
    node->output_bindings = mut_op.GetColumnBindings();
    CopyDuckDbLogicalOpCardinality(*node, op);

    switch (op.type) {
    case LogicalOperatorType::LOGICAL_GET: {
        const LogicalGet &get = op.Cast<LogicalGet>();
        if (!get.children.empty() || !get.projected_input.empty()) {
            fail_reason = "Table-in-out LogicalGet is unsupported";
            return nullptr;
        }
        if (!get.function.function) {
            fail_reason = "LogicalGet without scan function is unsupported";
            return nullptr;
        }
        if (get.extra_info.sample_options) {
            fail_reason = "Sampled table scans are unsupported";
            return nullptr;
        }

        if (IsDirectExternalStorageGet(get)) {
            StorageBackendKind ext_backend = StorageBackendKind::DUCKDB;
            if (!CanOpenDirectExternalStorage(context, get, ext_backend, fail_reason)) {
                return nullptr;
            }
            if (!CaptureDirectStorageScanSpec(get, node->direct_storage, fail_reason)) {
                return nullptr;
            }
            node->direct_storage.expected_backend = ext_backend;
            node->kind = ExecNodeKind::DIRECT_STORAGE_SCAN;
            node->table_index = get.table_index;
            node->column_ids = get.GetColumnIds();
            node->projection_ids = get.projection_ids;
            node->scan_returned_types = get.returned_types;
            if (!ValidateSupportedTypesAndCollation(node->direct_storage.output_types,
                                                    fail_reason) ||
                !ValidateColumnIdsCollation(get, node->column_ids, fail_reason)) {
                return nullptr;
            }
            for (const auto &tf_entry : get.table_filters.filters) {
                if (!tf_entry.second) continue;
                if (tf_entry.first >= get.returned_types.size()) {
                    fail_reason = "Direct storage table filter column index out of bounds";
                    return nullptr;
                }
                if (!ValidateSupportedTypeAndCollation(get.returned_types[tf_entry.first],
                                                       fail_reason)) {
                    return nullptr;
                }
            }
            return node;
        }

        node->kind = ExecNodeKind::SEQ_SCAN;
        node->table_index = get.table_index;
        bool bound_tzdb = false;
        if (get.function.name == "seq_scan" && get.bind_data) {
            auto &tbl = get.bind_data->Cast<TableScanBindData>().table;
            if (tbl.IsDuckTable()) {
                if (std::shared_ptr<TzdbTableHandle> tz =
                        FindTzdbForDuckTable(context, tbl.Cast<DuckTableEntry>())) {
                    node->table_function = MakeTzdbScanTableFunction(!get.projection_ids.empty());
                    node->bind_data = MakeTzdbScanBindData(tz);
                    bound_tzdb = true;
                }
            }
        }
        if (!bound_tzdb) {
            node->table_function = get.function;
            if (get.bind_data) {
                try {
                    node->bind_data = get.bind_data->Copy();
                } catch (const std::exception &ex) {
                    fail_reason =
                        std::string("TableFunctionData::Copy unsupported for ") +
                        get.function.name + ": " + ex.what();
                    return nullptr;
                }
            } else {
                node->bind_data = nullptr;
            }
        }
        node->column_ids = get.GetColumnIds();
        node->projection_ids = get.projection_ids;
        node->scan_returned_types = get.returned_types;

        if (!node->table_function.projection_pushdown) {
            if (!ValidateSupportedTypesAndCollation(node->scan_returned_types, fail_reason)) {
                return nullptr;
            }
        } else if (!ValidateColumnIdsCollation(get, node->column_ids, fail_reason)) {
            return nullptr;
        }

        if (!get.table_filters.filters.empty()) {
            unique_ptr<TableFilterSet> remapped =
                CloneAndRemapTableFilters(get.table_filters, node->column_ids, fail_reason);
            if (!remapped) {
                return nullptr;
            }

            // Mirror DuckDB plan_get.cpp: move any filter whose type is not pushdown-supported
            // (or when filter_pushdown == false) into residual GPU filter expressions.
            std::vector<idx_t> to_remove;
            for (const auto &entry : remapped->filters) {
                const idx_t rel_col = entry.first;
                const ColumnIndex &ci = node->column_ids[rel_col];
                const LogicalType &col_type =
                    ci.IsVirtualColumn() ? LogicalType::BIGINT
                                         : get.returned_types[ci.GetPrimaryIndex()];
                {
                    unique_ptr<Expression> check_ref =
                        make_uniq<BoundReferenceExpression>(col_type, 0);
                    unique_ptr<Expression> check_expr = entry.second->ToExpression(*check_ref);
                    if (check_expr && !ValidateExprCollation(*check_expr, fail_reason)) {
                        return nullptr;
                    }
                }
                const bool can_push =
                    get.function.filter_pushdown &&
                    (!get.function.supports_pushdown_type ||
                     get.function.supports_pushdown_type(col_type));
                if (!can_push) {
                    idx_t scan_out_col = rel_col;
                    if (!get.function.projection_pushdown) {
                        scan_out_col = ci.GetPrimaryIndex();
                    } else if (!node->projection_ids.empty()) {
                        bool found_proj = false;
                        for (idx_t p = 0; p < node->projection_ids.size(); ++p) {
                            if (node->column_ids[node->projection_ids[p]] ==
                                node->column_ids[rel_col]) {
                                scan_out_col = p;
                                found_proj = true;
                                break;
                            }
                        }
                        if (!found_proj) {
                            node->projection_ids.push_back(rel_col);
                            scan_out_col = node->projection_ids.size() - 1;
                        }
                    }
                    unique_ptr<Expression> ref =
                        make_uniq<BoundReferenceExpression>(col_type, scan_out_col);
                    unique_ptr<Expression> fexpr = entry.second->ToExpression(*ref);
                    if (!ValidateExprCollation(*fexpr, fail_reason)) {
                        return nullptr;
                    }
                    node->expressions.push_back(std::move(fexpr));
                    to_remove.push_back(rel_col);
                }
            }
            for (size_t r = 0; r < to_remove.size(); ++r) {
                remapped->filters.erase(to_remove[r]);
            }
            if (!remapped->filters.empty()) {
                node->table_filters = std::move(remapped);
            }
        }
        return node;
    }

    case LogicalOperatorType::LOGICAL_CHUNK_GET: {
        const LogicalColumnDataGet &cget = op.Cast<LogicalColumnDataGet>();
        node->kind = ExecNodeKind::CHUNK_GET;
        node->table_index = cget.table_index;
        if (cget.collection) {
            if (!ValidateSupportedTypesAndCollation(cget.collection->Types(), fail_reason)) {
                return nullptr;
            }
            node->inline_collection = CloneColumnDataCollection(context, *cget.collection);
        }
        return node;
    }

    case LogicalOperatorType::LOGICAL_DUMMY_SCAN: {
        const LogicalDummyScan &dscan = op.Cast<LogicalDummyScan>();
        node->kind = ExecNodeKind::DUMMY_SCAN;
        node->table_index = dscan.table_index;
        return node;
    }

    case LogicalOperatorType::LOGICAL_EMPTY_RESULT: {
        node->kind = ExecNodeKind::EMPTY_RESULT;
        return node;
    }

    case LogicalOperatorType::LOGICAL_EXPRESSION_GET: {
        const LogicalExpressionGet &eget = op.Cast<LogicalExpressionGet>();
        node->kind = ExecNodeKind::EXPRESSION_GET;
        node->table_index = eget.table_index;
        node->expression_rows.reserve(eget.expressions.size());
        for (size_t r = 0; r < eget.expressions.size(); ++r) {
            vector<unique_ptr<Expression>> row_copy;
            row_copy.reserve(eget.expressions[r].size());
            for (size_t c = 0; c < eget.expressions[r].size(); ++c) {
                if (!ValidateExprCollation(*eget.expressions[r][c], fail_reason)) {
                    return nullptr;
                }
                row_copy.push_back(eget.expressions[r][c]->Copy());
            }
            node->expression_rows.push_back(std::move(row_copy));
        }
        return FinishLowerChildren(context, op, std::move(node),
                                   std::numeric_limits<size_t>::max(), "", fail_reason);
    }

    case LogicalOperatorType::LOGICAL_FILTER: {
        const LogicalFilter &flt = op.Cast<LogicalFilter>();
        if (op.children.size() != 1) { fail_reason = "LogicalFilter must have exactly 1 child"; return nullptr; }
        node->kind = ExecNodeKind::FILTER;
        node->projection_map = flt.projection_map;
        node->expressions.reserve(flt.expressions.size());
        for (size_t i = 0; i < flt.expressions.size(); ++i) {
            if (!ValidateExprCollation(*flt.expressions[i], fail_reason)) return nullptr;
            node->expressions.push_back(flt.expressions[i]->Copy());
        }
        WindowQualifyTopKMatch qualify_match;
        if (TryMatchWindowQualifyTopK(flt, qualify_match)) {
            node->has_qualify_topk = true;
            node->qualify_window_expr_idx = qualify_match.window_expr_idx;
            node->qualify_filter_expr_idx = qualify_match.filter_expr_idx;
            node->qualify_func_kind = qualify_match.func_kind;
            node->qualify_k = qualify_match.qualify_k;
            node->qualify_strict_lt = qualify_match.strict_lt;
        }
        shared_ptr<ExecNode> child = LowerNodeRecursive(context, *op.children[0], fail_reason);
        if (!child) return nullptr;
        if (child->kind == ExecNodeKind::DIRECT_STORAGE_SCAN && !node->expressions.empty()) {
            PushFilterExpressionsToDirectStorageScan(*child, node->expressions);
        }
        node->children.push_back(std::move(child));
        return node;
    }

    case LogicalOperatorType::LOGICAL_PROJECTION: {
        const LogicalProjection &proj = op.Cast<LogicalProjection>();
        if (op.children.size() != 1) { fail_reason = "LogicalProjection must have exactly 1 child"; return nullptr; }
        node->kind = ExecNodeKind::PROJECTION;
        node->table_index = proj.table_index;
        node->expressions.reserve(proj.expressions.size());
        for (size_t i = 0; i < proj.expressions.size(); ++i) {
            if (!ValidateExprCollation(*proj.expressions[i], fail_reason)) return nullptr;
            node->expressions.push_back(proj.expressions[i]->Copy());
        }
        ScalarSubqueryErrorGuardDesc sq_guard;
        if (MatchScalarSubqueryErrorGuard(op, sq_guard)) {
            node->is_scalar_subquery_error_guard = true;
            node->scalar_guard_first_agg_idx = sq_guard.first_agg_expr_idx;
            node->scalar_guard_count_agg_idx = sq_guard.count_agg_expr_idx;
            node->scalar_guard_output_expr_idx = sq_guard.guard_output_expr_idx;
            node->scalar_guard_error_message = sq_guard.error_message;
        }
        return FinishLowerChildren(context, op, std::move(node), 1u,
                                   "LogicalProjection must have exactly 1 child", fail_reason);
    }

    case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
        const LogicalAggregate &agg = op.Cast<LogicalAggregate>();
        if (op.children.size() != 1) {
            fail_reason = "LogicalAggregate must have exactly 1 child";
            return nullptr;
        }
        for (size_t f = 0; f < agg.grouping_functions.size(); ++f) {
            const unsafe_vector<idx_t> &gargs = agg.grouping_functions[f];
            if (gargs.size() >= 63u) {
                fail_reason = "GROUPING(...) exceeds 62-bit BIGINT bitmask capacity";
                return nullptr;
            }
            for (idx_t k = 0; k < gargs.size(); ++k) {
                if (gargs[k] >= agg.groups.size()) {
                    fail_reason = "GROUPING(...) references out-of-range group index";
                    return nullptr;
                }
            }
        }
        for (size_t s = 0; s < agg.grouping_sets.size(); ++s) {
            const GroupingSet &gset = agg.grouping_sets[s];
            for (GroupingSet::const_iterator it = gset.begin(); it != gset.end(); ++it) {
                if (*it >= agg.groups.size()) {
                    fail_reason = "GROUPING SET contains out-of-range group index";
                    return nullptr;
                }
            }
        }

        node->kind = ExecNodeKind::AGGREGATE;
        // The descriptor bounds a single kernel call, not a SQL tuple.
        node->has_extended_aggs = agg.groups.size() > TENZZA_AGG_MAX_KEYS;
        node->group_index = agg.group_index;
        node->aggregate_index = agg.aggregate_index;
        node->groupings_index = agg.groupings_index;
        node->grouping_sets = agg.grouping_sets;
        node->grouping_functions = agg.grouping_functions;
        const bool partial_single_set =
            (agg.grouping_sets.size() == 1u &&
             agg.grouping_sets[0].size() != agg.groups.size());
        node->has_grouping_sets = (agg.grouping_sets.size() > 1u ||
                                   !agg.grouping_functions.empty() || partial_single_set);

        node->groups.reserve(agg.groups.size());
        for (size_t g = 0; g < agg.groups.size(); ++g) {
            if (!ValidateExprCollation(*agg.groups[g], fail_reason)) {
                return nullptr;
            }
            node->groups.push_back(agg.groups[g]->Copy());
        }
        node->expressions.reserve(agg.expressions.size());
        node->extended_agg_specs.reserve(agg.expressions.size());
        for (size_t a = 0; a < agg.expressions.size(); ++a) {
            if (agg.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
                fail_reason = "Non-aggregate expression inside LogicalAggregate";
                return nullptr;
            }
            const BoundAggregateExpression &ba =
                agg.expressions[a]->Cast<BoundAggregateExpression>();
            if (!ValidateExprCollation(ba, fail_reason)) {
                return nullptr;
            }
            if (ba.order_bys && !ba.order_bys->orders.empty()) {
                for (size_t o = 0u; o < ba.order_bys->orders.size(); ++o) {
                    if (!ba.order_bys->orders[o].expression ||
                        !ValidateExprCollation(*ba.order_bys->orders[o].expression, fail_reason)) {
                        return nullptr;
                    }
                }
            }
            ExecExtendedAggSpec ext_spec;
            if (!ClassifyAggregateForExec(ba, ext_spec, fail_reason)) {
                return nullptr;
            }
            if (ext_spec.is_extended_op) {
                node->has_extended_aggs = true;
            }
            if (ext_spec.has_filter) {
                node->has_agg_filters = true;
            }
            node->extended_agg_specs.push_back(ext_spec);
            node->expressions.push_back(agg.expressions[a]->Copy());
        }

        TwoStageGpuAggDesc two_stage;
        if (MatchTwoStageGpuAggregate(op, two_stage)) {
            node->is_two_stage_gpu_agg = true;
            node->two_stage_has_compressed_materialization =
                two_stage.has_compressed_materialization_wrapper;
        }

        return FinishLowerChildren(context, op, std::move(node), 1u,
                                   "LogicalAggregate must have exactly 1 child", fail_reason);
    }

    case LogicalOperatorType::LOGICAL_ASOF_JOIN: {
        const LogicalComparisonJoin &join = static_cast<const LogicalComparisonJoin &>(op);
        if (op.children.size() != 2) { fail_reason = "LogicalAsofJoin must have exactly 2 children"; return nullptr; }
        TenzzaJoinKind jkind = TENZZA_JOIN_INNER;
        bool flipped = false;
        if (!TryMapDuckDbJoinType(join.join_type, jkind, flipped) || flipped ||
            (jkind != TENZZA_JOIN_INNER && jkind != TENZZA_JOIN_LEFT &&
             jkind != TENZZA_JOIN_RIGHT && jkind != TENZZA_JOIN_FULL &&
             jkind != TENZZA_JOIN_SEMI && jkind != TENZZA_JOIN_ANTI)) {
            fail_reason = "Unsupported JoinType in ASOF JOIN";
            return nullptr;
        }
        if (join.predicate != nullptr) {
            if (jkind != TENZZA_JOIN_INNER && jkind != TENZZA_JOIN_LEFT &&
                jkind != TENZZA_JOIN_RIGHT && jkind != TENZZA_JOIN_FULL) {
                fail_reason = "ASOF JOIN residual predicate unsupported for SEMI/ANTI";
                return nullptr;
            }
            if (!ValidateExprCollation(*join.predicate, fail_reason)) return nullptr;
            node->join_predicate = join.predicate->Copy();
        }
        if (join.conditions.empty() || join.conditions.size() > TENZZA_JOIN_MAX_KEYS) {
            fail_reason = "ASOF JOIN key count out of [1..16] range";
            return nullptr;
        }
        node->kind = ExecNodeKind::ASOF_JOIN;
        node->join_type = join.join_type;
        node->left_projection_map = join.left_projection_map;
        node->right_projection_map = join.right_projection_map;
        node->join_conditions.reserve(join.conditions.size());
        size_t n_asof_ineq = 0u;
        for (size_t k = 0; k < join.conditions.size(); ++k) {
            const JoinCondition &jc = join.conditions[k];
            TenzzaJoinRangeOp rop = TENZZA_JOIN_CMP_EQ;
            bool is_ndf = false;
            if (!TryMapDuckDbComparisonToJoinRangeOp(jc.comparison, rop, is_ndf)) {
                fail_reason = "Unsupported ASOF JOIN condition comparison operator";
                return nullptr;
            }
            if (rop == TENZZA_JOIN_CMP_LT || rop == TENZZA_JOIN_CMP_LE ||
                rop == TENZZA_JOIN_CMP_GT || rop == TENZZA_JOIN_CMP_GE) ++n_asof_ineq;
            else if (rop != TENZZA_JOIN_CMP_EQ) {
                fail_reason = "ASOF JOIN only permits equality and {<, <=, >, >=} inequality";
                return nullptr;
            }
            if (!ValidateExprCollation(*jc.left, fail_reason) ||
                !ValidateExprCollation(*jc.right, fail_reason)) return nullptr;
            ExecJoinCondSpec spec;
            spec.comparison = jc.comparison;
            spec.left = jc.left->Copy();
            spec.right = jc.right->Copy();
            node->join_conditions.push_back(std::move(spec));
        }
        if (n_asof_ineq != 1u) { fail_reason = "ASOF JOIN requires exactly 1 inequality condition"; return nullptr; }
        BindAsofPartitionNulls(context, join, node->join_conditions);
        return FinishLowerChildren(context, op, std::move(node), 2u,
                                   "LogicalAsofJoin must have exactly 2 children", fail_reason);
    }

    case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
    case LogicalOperatorType::LOGICAL_DELIM_JOIN: {
        // LogicalComparisonJoin::TYPE is LOGICAL_INVALID because it serves both op types.
        const LogicalComparisonJoin &join = static_cast<const LogicalComparisonJoin &>(op);
        if (op.children.size() != 2) {
            fail_reason = "Comparison/Delim join must have exactly 2 children";
            return nullptr;
        }
        TenzzaJoinKind jkind = TENZZA_JOIN_INNER;
        bool flipped = false;
        if (!TryMapDuckDbJoinType(join.join_type, jkind, flipped)) {
            fail_reason = "Unsupported JoinType in comparison/delim join";
            return nullptr;
        }
        if (!SupportsJoinConditions(join)) {
            fail_reason = "Unsupported join predicate or key descriptor count";
            return nullptr;
        }

        const bool is_delim = (op.type == LogicalOperatorType::LOGICAL_DELIM_JOIN);
        if (is_delim && join.duplicate_eliminated_columns.size() > TENZZA_AGG_MAX_KEYS) {
            fail_reason = "DelimJoin exceeds 16 duplicate-eliminated columns";
            return nullptr;
        }

        node->kind = is_delim ? ExecNodeKind::DELIM_JOIN : ExecNodeKind::COMPARISON_JOIN;
        node->join_type = join.join_type;
        node->delim_flipped = join.delim_flipped;
        node->left_projection_map = join.left_projection_map;
        node->right_projection_map = join.right_projection_map;
        node->mark_index = join.mark_index;

        node->join_conditions.reserve(join.conditions.size());
        for (size_t k = 0; k < join.conditions.size(); ++k) {
            const JoinCondition &jc = join.conditions[k];
            TenzzaJoinRangeOp rop = TENZZA_JOIN_CMP_EQ;
            bool is_ndf = false;
            if (!TryMapDuckDbComparisonToJoinRangeOp(jc.comparison, rop, is_ndf)) {
                fail_reason = "Unsupported join condition comparison operator";
                return nullptr;
            }
            if (!ValidateExprCollation(*jc.left, fail_reason) ||
                !ValidateExprCollation(*jc.right, fail_reason)) {
                return nullptr;
            }
            ExecJoinCondSpec spec;
            spec.comparison = jc.comparison;
            spec.left = jc.left->Copy();
            spec.right = jc.right->Copy();
            node->join_conditions.push_back(std::move(spec));
        }

        if (join.predicate) {
            if (!ValidateExprCollation(*join.predicate, fail_reason)) {
                return nullptr;
            }
            node->join_predicate = join.predicate->Copy();
        }
        if (is_delim) {
            node->duplicate_eliminated_columns.reserve(join.duplicate_eliminated_columns.size());
            for (size_t d = 0; d < join.duplicate_eliminated_columns.size(); ++d) {
                if (!ValidateExprCollation(*join.duplicate_eliminated_columns[d], fail_reason)) {
                    return nullptr;
                }
                node->duplicate_eliminated_columns.push_back(
                    join.duplicate_eliminated_columns[d]->Copy());
            }
        }

        if (!is_delim) AttachScalarSubqueryRhsMeta(op, *node);
        return FinishLowerChildren(context, op, std::move(node), 2u,
                                   "Comparison/Delim join must have exactly 2 children", fail_reason);
    }

    case LogicalOperatorType::LOGICAL_ANY_JOIN: {
        const LogicalAnyJoin &ajoin = op.Cast<LogicalAnyJoin>();
        TenzzaJoinKind jkind = TENZZA_JOIN_INNER;
        bool flipped = false;
        if (!TryMapDuckDbJoinType(ajoin.join_type, jkind, flipped)) {
            fail_reason = "Unsupported JoinType in LogicalAnyJoin";
            return nullptr;
        }
        node->kind = ExecNodeKind::ANY_JOIN;
        node->join_type = ajoin.join_type;
        node->left_projection_map = ajoin.left_projection_map;
        node->right_projection_map = ajoin.right_projection_map;
        node->mark_index = ajoin.mark_index;
        if (ajoin.condition) {
            if (!ValidateExprCollation(*ajoin.condition, fail_reason)) return nullptr;
            node->join_predicate = ajoin.condition->Copy();
        }
        AttachScalarSubqueryRhsMeta(op, *node);
        return FinishLowerChildren(context, op, std::move(node), 2u,
                                   "LogicalAnyJoin must have exactly 2 children", fail_reason);
    }

    case LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
        node->kind = ExecNodeKind::CROSS_PRODUCT;
        node->join_type = JoinType::INNER;
        AttachScalarSubqueryRhsMeta(op, *node);
        return FinishLowerChildren(context, op, std::move(node), 2u,
                                   "LogicalCrossProduct must have exactly 2 children", fail_reason);

    case LogicalOperatorType::LOGICAL_POSITIONAL_JOIN:
        node->kind = ExecNodeKind::CROSS_PRODUCT;
        node->join_type = JoinType::OUTER;
        return FinishLowerChildren(context, op, std::move(node), 2u,
                                   "LogicalPositionalJoin must have exactly 2 children", fail_reason);

    case LogicalOperatorType::LOGICAL_DELIM_GET: {
        const LogicalDelimGet &dget = op.Cast<LogicalDelimGet>();
        if (!ValidateSupportedTypesAndCollation(dget.chunk_types, fail_reason)) return nullptr;
        node->kind = ExecNodeKind::DELIM_GET;
        node->table_index = dget.table_index;
        node->delim_chunk_types = dget.chunk_types;
        return node;
    }

    case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE:
        node->kind = ExecNodeKind::MATERIALIZED_CTE;
        node->cte_index = op.Cast<LogicalMaterializedCTE>().table_index;
        return FinishLowerChildren(context, op, std::move(node), 2u,
                                   "LogicalMaterializedCTE must have exactly 2 children", fail_reason);

    case LogicalOperatorType::LOGICAL_CTE_REF: {
        const LogicalCTERef &cref = op.Cast<LogicalCTERef>();
        if (cref.is_recurring) { fail_reason = "Recursive CTE_REF is unsupported on GPU"; return nullptr; }
        node->kind = ExecNodeKind::CTE_REF;
        node->table_index = cref.table_index;
        node->cte_index = cref.cte_index;
        return node;
    }

    case LogicalOperatorType::LOGICAL_ORDER_BY: {
        const LogicalOrder &ord = op.Cast<LogicalOrder>();
        node->kind = ExecNodeKind::ORDER_BY;
        node->projection_map = ord.projection_map;
        if (!LowerOrderSpecs(ord.orders, node->orders, fail_reason)) return nullptr;
        return FinishLowerChildren(context, op, std::move(node), 1u,
                                   "LogicalOrder must have exactly 1 child", fail_reason);
    }

    case LogicalOperatorType::LOGICAL_TOP_N: {
        const LogicalTopN &topn = op.Cast<LogicalTopN>();
        node->kind = ExecNodeKind::TOP_N;
        node->limit_val = static_cast<int64_t>(topn.limit);
        node->offset_val = static_cast<int64_t>(topn.offset);
        node->has_limit = true;
        node->has_offset = (topn.offset > 0);
        if (!LowerOrderSpecs(topn.orders, node->orders, fail_reason)) return nullptr;
        return FinishLowerChildren(context, op, std::move(node), 1u,
                                   "LogicalTopN must have exactly 1 child", fail_reason);
    }

    case LogicalOperatorType::LOGICAL_LIMIT: {
        const LogicalLimit &lim = op.Cast<LogicalLimit>();
        if (op.children.size() != 1) { fail_reason = "LogicalLimit must have exactly 1 child"; return nullptr; }
        node->kind = ExecNodeKind::LIMIT;
        auto is_scalar_foldable = [](const Expression &e) -> bool {
            return e.IsFoldable() && e.IsScalar() && !e.IsVolatile() && !e.HasParameter() &&
                   !e.HasSubquery();
        };
        if (lim.limit_val.Type() == LimitNodeType::CONSTANT_VALUE) {
            node->has_limit = true;
            node->limit_val = static_cast<int64_t>(lim.limit_val.GetConstantValue());
        } else if (lim.limit_val.Type() == LimitNodeType::CONSTANT_PERCENTAGE) {
            const double pct = lim.limit_val.GetConstantPercentage();
            std::memcpy(&node->limit_val, &pct, sizeof(double));
            node->expressions.push_back(make_uniq<BoundConstantExpression>(Value::DOUBLE(pct)));
        } else if (lim.limit_val.Type() == LimitNodeType::EXPRESSION_PERCENTAGE) {
            const Expression &pe = lim.limit_val.GetPercentageExpression();
            if (!is_scalar_foldable(pe)) { fail_reason = "Non-scalar percentage LIMIT expression is unsupported on GPU"; return nullptr; }
            unique_ptr<Expression> cp = pe.Copy();
            if (cp->return_type.id() != LogicalTypeId::DOUBLE)
                cp = BoundCastExpression::AddCastToType(context, std::move(cp), LogicalType::DOUBLE);
            node->expressions.push_back(std::move(cp));
        } else if (lim.limit_val.Type() == LimitNodeType::EXPRESSION_VALUE) {
            const Expression &ve = lim.limit_val.GetValueExpression();
            if (!is_scalar_foldable(ve)) { fail_reason = "Non-scalar LIMIT expression is unsupported on GPU"; return nullptr; }
            unique_ptr<Expression> cp = ve.Copy();
            if (cp->return_type.id() != LogicalTypeId::BIGINT)
                cp = BoundCastExpression::AddCastToType(context, std::move(cp), LogicalType::BIGINT);
            node->expressions.push_back(std::move(cp));
        } else if (lim.limit_val.Type() != LimitNodeType::UNSET) {
            fail_reason = "Unsupported LIMIT kind on GPU";
            return nullptr;
        }
        if (lim.offset_val.Type() == LimitNodeType::CONSTANT_VALUE) {
            node->has_offset = true;
            node->offset_val = static_cast<int64_t>(lim.offset_val.GetConstantValue());
        } else if (lim.offset_val.Type() == LimitNodeType::EXPRESSION_VALUE) {
            const Expression &oe = lim.offset_val.GetValueExpression();
            if (!is_scalar_foldable(oe)) { fail_reason = "Non-scalar OFFSET expression is unsupported on GPU"; return nullptr; }
            if (node->expressions.empty()) node->expressions.push_back(nullptr);
            node->expressions.push_back(oe.Copy());
        } else if (lim.offset_val.Type() != LimitNodeType::UNSET) {
            fail_reason = "Non-constant or percentage OFFSET is unsupported on GPU";
            return nullptr;
        }
        return FinishLowerChildren(context, op, std::move(node), 1u,
                                   "LogicalLimit must have exactly 1 child", fail_reason);
    }

    case LogicalOperatorType::LOGICAL_DISTINCT: {
        const LogicalDistinct &dist = op.Cast<LogicalDistinct>();
        node->kind = ExecNodeKind::DISTINCT;
        if (dist.order_by && !dist.order_by->orders.empty() &&
            !LowerOrderSpecs(dist.order_by->orders, node->orders, fail_reason)) return nullptr;
        node->expressions.reserve(dist.distinct_targets.size());
        for (size_t i = 0; i < dist.distinct_targets.size(); ++i) {
            if (!ValidateExprCollation(*dist.distinct_targets[i], fail_reason)) return nullptr;
            node->expressions.push_back(dist.distinct_targets[i]->Copy());
        }
        return FinishLowerChildren(context, op, std::move(node), 1u,
                                   "LogicalDistinct must have exactly 1 child", fail_reason);
    }

    case LogicalOperatorType::LOGICAL_WINDOW: {
        const LogicalWindow &win = op.Cast<LogicalWindow>();
        if (op.children.size() != 1) {
            fail_reason = "LogicalWindow must have exactly 1 child";
            return nullptr;
        }
        node->kind = ExecNodeKind::WINDOW;
        node->window_index = win.window_index;
        node->window_lowering = WindowLoweringDesc();
        node->window_lowering.window_index = win.window_index;
        node->expressions.reserve(win.expressions.size());
        node->window_lowering.frame_kinds.reserve(win.expressions.size());
        node->window_lowering.bounded_frame_specs.reserve(win.expressions.size());
        node->window_lowering.has_bounded_frames.reserve(win.expressions.size());
        node->window_lowering.ext_frame_specs.reserve(win.expressions.size());
        node->window_lowering.has_ext_frames.reserve(win.expressions.size());
        for (size_t i = 0; i < win.expressions.size(); ++i) {
            if (win.expressions[i]->GetExpressionClass() != ExpressionClass::BOUND_WINDOW) {
                fail_reason = "Non-window expression inside LogicalWindow";
                return nullptr;
            }
            const BoundWindowExpression &wexpr =
                win.expressions[i]->Cast<BoundWindowExpression>();
            if (!ValidateExprCollation(wexpr, fail_reason)) {
                return nullptr;
            }
            if (wexpr.filter_expr && !ValidateExprCollation(*wexpr.filter_expr, fail_reason)) {
                return nullptr;
            }
            TenzzaWindowBoundedFrameSpec bspec;
            std::memset(&bspec, 0, sizeof(bspec));
            bool has_bounded = false;
            TenzzaWindowExtFrameSpec ext_spec;
            std::memset(&ext_spec, 0, sizeof(ext_spec));
            uint8_t has_ext = 0u;
            TenzzaWindowFrameKind fkind = TENZZA_WIN_FRAME_UNSUPPORTED;
            const bool whole_part_grouped =
                IsWholePartitionAggViaGroupedExec(wexpr, fail_reason);
            const bool framed_gpu_ext =
                !whole_part_grouped && ShouldExecuteViaFramedWindowOnGpu(wexpr, fail_reason);
            if (whole_part_grouped || framed_gpu_ext) {
                fkind = TENZZA_WIN_FRAME_FULL_PARTITION;
            } else if (NeedsM4GeneralWindow(wexpr)) {
                if (!ClassifyM4GeneralWindowFrame(wexpr, fkind, ext_spec, fail_reason)) {
                    return nullptr;
                }
                has_ext = 1u;
            } else {
                fkind = ClassifyWindowFrame(wexpr, bspec, has_bounded, fail_reason);
                if (fkind == TENZZA_WIN_FRAME_UNSUPPORTED) {
                    return nullptr;
                }
            }
            TenzzaWindowFunc fk = TENZZA_WIN_ROW_NUMBER;
            if (!whole_part_grouped && !framed_gpu_ext &&
                !TryMapWindowFunctionKind(wexpr, fk, fail_reason)) {
                return nullptr;
            }
            node->window_lowering.frame_kinds.push_back(fkind);
            node->window_lowering.bounded_frame_specs.push_back(bspec);
            node->window_lowering.has_bounded_frames.push_back(has_bounded ? 1u : 0u);
            node->window_lowering.ext_frame_specs.push_back(ext_spec);
            node->window_lowering.has_ext_frames.push_back(has_ext);
            if (has_bounded && !node->window_lowering.has_bounded_frame) {
                node->window_lowering.has_bounded_frame = true;
                node->window_lowering.start_kind =
                    static_cast<TenzzaWindowBoundKind>(bspec.start_kind);
                node->window_lowering.end_kind =
                    static_cast<TenzzaWindowBoundKind>(bspec.end_kind);
                node->window_lowering.start_offset = bspec.start_offset;
                node->window_lowering.end_offset = bspec.end_offset;
            }
            node->expressions.push_back(win.expressions[i]->Copy());
        }
        node->window_lowering.all_frames_supported = true;
        return FinishLowerChildren(context, op, std::move(node), 1u,
                                   "LogicalWindow must have exactly 1 child", fail_reason);
    }

    case LogicalOperatorType::LOGICAL_UNION:
    case LogicalOperatorType::LOGICAL_INTERSECT:
    case LogicalOperatorType::LOGICAL_EXCEPT: {
        const LogicalSetOperation &setop = op.Cast<LogicalSetOperation>();
        if (setop.column_count == 0) { fail_reason = "Set operations need at least one column"; return nullptr; }
        TenzzaSetOpKind skind = TENZZA_SETOP_UNION;
        if (!TryMapSetOpKind(op.type, setop.setop_all, skind)) {
            fail_reason = "Unsupported SetOperation kind";
            return nullptr;
        }
        node->kind = ExecNodeKind::SET_OP;
        node->table_index = setop.table_index;
        node->setop_all = setop.setop_all;
        return FinishLowerChildren(context, op, std::move(node), 2u,
                                   "SetOperation must have exactly 2 children", fail_reason);
    }

    default:
        fail_reason = "Unsupported LogicalOperatorType: " + LogicalOperatorToString(op.type);
        return nullptr;
    }
}

int VariantPriorityRank(const std::string &vid) {
    if (vid.compare(0, 7, "window.") == 0 || vid.compare(0, 6, "setop.") == 0) return 6;
    if (vid.compare(0, 4, "agg.") == 0) return 5;
    if (vid.compare(0, 5, "join.") == 0) return 4;
    if (vid.compare(0, 5, "sort.") == 0) return 3;
    if (vid.compare(0, 4, "str.") == 0) return 2;
    if (vid.compare(0, 5, "expr.") == 0) return 1;
    return 0;
}

struct ExecTreeVariantCaps {
    bool has_ungrouped_agg;
    bool has_grouped_agg;
    struct JoinShape { bool equi; bool residual; size_t keys; };
    std::vector<JoinShape> joins;
    bool has_order_by;
    bool has_top_n;
    bool has_tiny_alu_topn;
    bool has_partitioned_zeromat;
    bool has_window;
    bool has_set_op;
    bool has_s2_string_op;
    bool has_vm_expr_e3;
    bool has_vm_expr_e4;
    bool has_asof_join;
    bool has_m4_string_list_agg;
    bool has_m4_mqm_agg;
    bool has_regex_nfa;
    bool has_unicode_case;

    ExecTreeVariantCaps()
        : has_ungrouped_agg(false),
          has_grouped_agg(false),
          has_order_by(false),
          has_top_n(false),
          has_tiny_alu_topn(false),
          has_partitioned_zeromat(false),
          has_window(false),
          has_set_op(false),
          has_s2_string_op(false),
          has_vm_expr_e3(false),
          has_vm_expr_e4(false),
          has_asof_join(false),
          has_m4_string_list_agg(false),
          has_m4_mqm_agg(false),
          has_regex_nfa(false),
          has_unicode_case(false) {}
};

bool ExprUsesI128OrVarcharType(const Expression &expr) {
    const auto type = ResolveColumnType(expr.return_type);
    if (type.dtype == TENZZA_DTYPE_I128 || type.dtype == TENZZA_DTYPE_VARCHAR) {
        return true;
    }
    bool found = false;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (!found && ExprUsesI128OrVarcharType(child)) {
            found = true;
        }
    });
    return found;
}

bool OrdersSupportTinyAluTopN(const vector<ExecOrderSpec> &orders) {
    if (orders.empty() || orders.size() > TENZZA_SORT_MAX_KEYS) {
        return false;
    }
    for (size_t i = 0u; i < orders.size(); ++i) {
        if (!orders[i].expression || ExprContainsErrorFunction(*orders[i].expression) ||
            ExprUsesI128OrVarcharType(*orders[i].expression)) {
            return false;
        }
        const auto ct = ResolveColumnType(orders[i].expression->return_type);
        if (ct.dtype > TENZZA_DTYPE_BOOL) {
            return false;
        }
    }
    return true;
}

bool AggOverEquiJoinForZeroMat(const ExecNode &agg) {
    if (agg.kind != ExecNodeKind::AGGREGATE || agg.children.size() != 1u || !agg.children[0] ||
        agg.has_extended_aggs || agg.has_grouping_sets || agg.has_agg_filters ||
        agg.groups.size() > TENZZA_AGG_MAX_KEYS || agg.expressions.empty() ||
        agg.expressions.size() > TENZZA_AGG_MAX_AGGS) {
        return false;
    }
    const ExecNode *cur = agg.children[0].get();
    for (size_t p = 0u; p < 16u && cur && cur->kind == ExecNodeKind::PROJECTION &&
                        cur->children.size() == 1u && cur->children[0]; ++p) {
        cur = cur->children[0].get();
    }
    if (cur && cur->kind == ExecNodeKind::FILTER && cur->children.size() == 1u &&
        cur->children[0] && !cur->has_qualify_topk) {
        cur = cur->children[0].get();
        for (size_t p = 0u; p < 16u && cur && cur->kind == ExecNodeKind::PROJECTION &&
                            cur->children.size() == 1u && cur->children[0]; ++p) {
            cur = cur->children[0].get();
        }
    }
    if (!cur || cur->kind != ExecNodeKind::COMPARISON_JOIN || cur->join_predicate ||
        cur->join_conditions.empty()) {
        return false;
    }
    for (size_t i = 0u; i < cur->join_conditions.size(); ++i) {
        const ExpressionType cmp = cur->join_conditions[i].comparison;
        if (cmp == ExpressionType::COMPARE_EQUAL ||
            cmp == ExpressionType::COMPARE_NOT_DISTINCT_FROM) {
            return true;
        }
    }
    return false;
}

void InspectExprForVariantCaps(const Expression &expr, ExprLoweringSite site,
                               ExecTreeVariantCaps &caps) {
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF || cls == ExpressionClass::BOUND_REF ||
        cls == ExpressionClass::BOUND_CONSTANT) {
        return;
    }

    if (cls == ExpressionClass::BOUND_FUNCTION) {
        const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
        const std::string lname = CanonicalFuncName(fn);
        if (lname == "lower" || lname == "upper") {
            caps.has_unicode_case = true;
        } else if (lname == "regexp_matches" || lname == "regexp_full_match" ||
                   lname == "regexp_extract" || lname == "regexp_replace") {
            caps.has_regex_nfa = true;
        }
    }

    ExprLoweringOptions opts;
    opts.site = site;
    const LoweredExprProgram lowered = ExprProgramLowerer::LowerExpression(expr, opts);
    if (lowered.ok) {
        if (!lowered.string_ops.empty()) {
            caps.has_s2_string_op = true;
        }
        const bool pure_single_string_op =
            (lowered.program.num_instructions == 1u &&
             lowered.program.instructions[0].opcode == TENZZA_EOP_STRING_PRED_REF);
        if (!pure_single_string_op) {
            caps.has_vm_expr_e4 = true;
            const bool must_use_e4 =
                lowered.uses_int128 || lowered.produces_varchar ||
                (lowered.program.max_live_regs > TENZZA_EXPR_MAX_REGISTERS) ||
                (lowered.program.output_dtype == TENZZA_DTYPE_I128) ||
                (lowered.program.output_dtype == TENZZA_DTYPE_VARCHAR) ||
                ExprUsesI128OrVarcharType(expr);
            if (!must_use_e4) {
                caps.has_vm_expr_e3 = true;
            }
        }
        return;
    }

    // Expressions evaluated recursively on GPU (e.g. SUBSTRING, DECIMAL rescaling, CASE, etc.).
    if (cls == ExpressionClass::BOUND_FUNCTION) {
        const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
        const std::string lname = CanonicalFuncName(fn);
        if (lname == "substring" || lname == "~~" || lname == "!~~" ||
            lname == "~~*" || lname == "!~~*" || lname == "like_escape" ||
            lname == "not_like_escape" || lname == "ilike_escape" ||
            lname == "not_ilike_escape" || lname == "prefix" ||
            lname == "suffix" || lname == "contains" || lname == "length" || lname == "strlen") {
            caps.has_s2_string_op = true;
        }
    } else if (cls == ExpressionClass::BOUND_OPERATOR ||
               cls == ExpressionClass::BOUND_COMPARISON ||
               cls == ExpressionClass::BOUND_CONJUNCTION ||
               cls == ExpressionClass::BOUND_BETWEEN || cls == ExpressionClass::BOUND_CASE) {
        caps.has_vm_expr_e4 = true;
        if (!ExprUsesI128OrVarcharType(expr)) {
            caps.has_vm_expr_e3 = true;
        }
    }
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        InspectExprForVariantCaps(child, site, caps);
    });
}

void CollectExecTreeVariantCaps(const ExecNode &node, ExecTreeVariantCaps &caps) {
    switch (node.kind) {
    case ExecNodeKind::FILTER:
        for (size_t i = 0; i < node.expressions.size(); ++i) {
            if (node.expressions[i]) {
                InspectExprForVariantCaps(*node.expressions[i], ExprLoweringSite::WHERE_FILTER, caps);
            }
        }
        break;
    case ExecNodeKind::PROJECTION:
        for (size_t i = 0; i < node.expressions.size(); ++i) {
            if (node.expressions[i]) {
                InspectExprForVariantCaps(*node.expressions[i], ExprLoweringSite::PROJECTION, caps);
            }
        }
        break;
    case ExecNodeKind::AGGREGATE:
        if (AggOverEquiJoinForZeroMat(node)) {
            caps.has_partitioned_zeromat = true;
        }
        if (node.has_grouping_sets) {
            for (size_t s = 0; s < node.grouping_sets.size(); ++s) {
                if (node.grouping_sets[s].empty()) {
                    caps.has_ungrouped_agg = true;
                } else {
                    caps.has_grouped_agg = true;
                }
            }
            if (node.grouping_sets.empty()) {
                if (node.groups.empty()) {
                    caps.has_ungrouped_agg = true;
                } else {
                    caps.has_grouped_agg = true;
                }
            }
        } else if (node.groups.empty()) {
            caps.has_ungrouped_agg = true;
        } else {
            caps.has_grouped_agg = true;
        }
        for (size_t g = 0; g < node.groups.size(); ++g) {
            if (node.groups[g]) {
                InspectExprForVariantCaps(*node.groups[g], ExprLoweringSite::GROUP_BY_KEY, caps);
            }
        }
        for (size_t a = 0; a < node.extended_agg_specs.size(); ++a) {
            const TenzzaAggOpKind aop = node.extended_agg_specs[a].agg_op;
            if (aop == TENZZA_AGG_OP_STRING_AGG || aop == TENZZA_AGG_OP_LIST_AGG) {
                caps.has_m4_string_list_agg = true;
            } else if (aop == TENZZA_AGG_OP_MULTI_QUANTILE_CONT ||
                       aop == TENZZA_AGG_OP_MULTI_QUANTILE_DISC || aop == TENZZA_AGG_OP_MODE ||
                       (node.extended_agg_specs[a].is_m4_general_agg &&
                        aop == TENZZA_AGG_OP_COUNT_DISTINCT)) {
                caps.has_m4_mqm_agg = true;
            }
        }
        for (size_t a = 0; a < node.expressions.size(); ++a) {
            if (node.expressions[a] &&
                node.expressions[a]->GetExpressionClass() == ExpressionClass::BOUND_AGGREGATE) {
                const BoundAggregateExpression &ae =
                    node.expressions[a]->Cast<BoundAggregateExpression>();
                for (size_t c = 0; c < ae.children.size(); ++c) {
                    if (ae.children[c]) {
                        InspectExprForVariantCaps(*ae.children[c],
                                                  ExprLoweringSite::AGG_INPUT, caps);
                    }
                }
                if (ae.filter) {
                    InspectExprForVariantCaps(*ae.filter, ExprLoweringSite::AGG_FILTER, caps);
                }
            }
        }
        break;
    case ExecNodeKind::ASOF_JOIN:
        caps.has_asof_join = true;
        for (size_t i = 0; i < node.join_conditions.size(); ++i) {
            if (node.join_conditions[i].left) {
                InspectExprForVariantCaps(*node.join_conditions[i].left,
                                          ExprLoweringSite::PROJECTION, caps);
            }
            if (node.join_conditions[i].right) {
                InspectExprForVariantCaps(*node.join_conditions[i].right,
                                          ExprLoweringSite::PROJECTION, caps);
            }
        }
        break;
    case ExecNodeKind::COMPARISON_JOIN:
    case ExecNodeKind::DELIM_JOIN: {
        size_t n_equi = 0;
        size_t n_non_equi = 0;
        for (size_t i = 0; i < node.join_conditions.size(); ++i) {
            const ExpressionType cmp = node.join_conditions[i].comparison;
            if (cmp == ExpressionType::COMPARE_EQUAL ||
                cmp == ExpressionType::COMPARE_NOT_DISTINCT_FROM) {
                ++n_equi;
            } else {
                ++n_non_equi;
            }
            if (node.join_conditions[i].left) {
                InspectExprForVariantCaps(*node.join_conditions[i].left,
                                          ExprLoweringSite::PROJECTION, caps);
            }
            if (node.join_conditions[i].right) {
                InspectExprForVariantCaps(*node.join_conditions[i].right,
                                          ExprLoweringSite::PROJECTION, caps);
            }
        }
        caps.joins.push_back({n_equi > 0u, n_non_equi > 0u, node.join_conditions.size()});
        if (node.join_predicate) {
            InspectExprForVariantCaps(*node.join_predicate, ExprLoweringSite::JOIN_RESIDUAL, caps);
        }
        break;
    }
    case ExecNodeKind::ANY_JOIN:
    case ExecNodeKind::CROSS_PRODUCT:
        caps.joins.push_back({false, true, 0u});
        if (node.join_predicate) {
            InspectExprForVariantCaps(*node.join_predicate, ExprLoweringSite::JOIN_RESIDUAL, caps);
        }
        break;
    case ExecNodeKind::ORDER_BY:
        caps.has_order_by = true;
        for (size_t i = 0; i < node.orders.size(); ++i) {
            if (node.orders[i].expression) {
                InspectExprForVariantCaps(*node.orders[i].expression,
                                          ExprLoweringSite::PROJECTION, caps);
            }
        }
        break;
    case ExecNodeKind::TOP_N:
        caps.has_top_n = true;
        if (node.has_limit && node.limit_val > 0LL && OrdersSupportTinyAluTopN(node.orders)) {
            caps.has_tiny_alu_topn = true;
        }
        for (size_t i = 0; i < node.orders.size(); ++i) {
            if (node.orders[i].expression) {
                InspectExprForVariantCaps(*node.orders[i].expression,
                                          ExprLoweringSite::PROJECTION, caps);
            }
        }
        break;
    case ExecNodeKind::LIMIT:
        if (node.has_limit && node.limit_val > 0LL && node.children.size() == 1u &&
            node.children[0]) {
            const ExecNode *cur = node.children[0].get();
            for (size_t p = 0u; p < 4u && cur && cur->kind == ExecNodeKind::PROJECTION &&
                                cur->children.size() == 1u && cur->children[0]; ++p) {
                cur = cur->children[0].get();
            }
            if (cur && cur->kind == ExecNodeKind::ORDER_BY &&
                OrdersSupportTinyAluTopN(cur->orders)) {
                caps.has_tiny_alu_topn = true;
            }
        }
        break;
    case ExecNodeKind::DISTINCT:
        caps.has_grouped_agg = true;
        if (!node.orders.empty()) {
            caps.has_order_by = true;
            for (size_t i = 0; i < node.orders.size(); ++i) {
                if (node.orders[i].expression) {
                    InspectExprForVariantCaps(*node.orders[i].expression,
                                              ExprLoweringSite::PROJECTION, caps);
                }
            }
        }
        for (size_t i = 0; i < node.expressions.size(); ++i) {
            if (node.expressions[i]) {
                InspectExprForVariantCaps(*node.expressions[i], ExprLoweringSite::PROJECTION, caps);
            }
        }
        break;
    case ExecNodeKind::WINDOW:
        caps.has_window = true;
        for (size_t i = 0; i < node.expressions.size(); ++i) {
            if (node.expressions[i] &&
                node.expressions[i]->GetExpressionClass() == ExpressionClass::BOUND_WINDOW) {
                const BoundWindowExpression &we =
                    node.expressions[i]->Cast<BoundWindowExpression>();
                for (size_t p = 0; p < we.partitions.size(); ++p) {
                    if (we.partitions[p]) {
                        InspectExprForVariantCaps(*we.partitions[p], ExprLoweringSite::PROJECTION,
                                                  caps);
                    }
                }
                for (size_t o = 0; o < we.orders.size(); ++o) {
                    if (we.orders[o].expression) {
                        InspectExprForVariantCaps(*we.orders[o].expression,
                                                  ExprLoweringSite::PROJECTION, caps);
                    }
                }
                for (size_t c = 0; c < we.children.size(); ++c) {
                    if (we.children[c]) {
                        InspectExprForVariantCaps(*we.children[c], ExprLoweringSite::PROJECTION,
                                                  caps);
                    }
                }
            }
        }
        break;
    case ExecNodeKind::SET_OP:
        caps.has_set_op = true;
        break;
    default:
        break;
    }

    for (size_t c = 0; c < node.children.size(); ++c) {
        if (node.children[c]) {
            CollectExecTreeVariantCaps(*node.children[c], caps);
        }
    }
}

// ============================================================================
// Tiny host tables retain explicit column ownership through projection, aliasing
// and reordering. There are no process-wide handles or synthetic GPU store keys.
// ============================================================================

static const uint64_t kMaxHostBackedTableRows = 4096ULL;

} // namespace

bool IsHostBackedTable(const DeviceTable &tbl) {
    return !tbl.columns.empty() && tbl.columns.front().host_source != nullptr;
}

shared_ptr<ColumnDataCollection> GetHostBackedCollection(const ExecRuntimeState &state,
                                                         const DeviceTable &tbl) {
    if (!IsHostBackedTable(tbl)) return nullptr;
    const auto &source = tbl.columns.front().host_source;
    if (source->Count() != tbl.row_count || tbl.has_filter_bitmask)
        throw InternalException("Invalid host column row domain");
    const auto &types = source->Types();
    bool identity = types.size() == tbl.columns.size();
    for (size_t i = 0; i < tbl.columns.size(); ++i) {
        const auto &col = tbl.columns[i];
        if (col.host_source.get() != source.get() || col.ref_col_idx >= types.size() ||
            col.logical_type != types[col.ref_col_idx] || col.row_count != tbl.row_count)
            throw InternalException("Invalid host column reference");
        identity = identity && col.ref_col_idx == i;
    }
    if (identity) return source;
    vector<idx_t> ids;
    vector<LogicalType> projected;
    for (const auto &col : tbl.columns) {
        ids.push_back(col.ref_col_idx);
        projected.push_back(col.logical_type);
    }
    return ProjectHostCollectionByMap(state.exec_ctx.client, source, ids, projected);
}

DeviceTable MakeHostBackedTable(ExecRuntimeState &state,
                                      shared_ptr<ColumnDataCollection> collection,
                                      const vector<ColumnBinding> &bindings) {
    if (!collection || collection->ColumnCount() == 0u) {
        DeviceTable empty;
        empty.row_count = 0ULL;
        empty.device_id = state.device_id;
        empty.bindings = bindings;
        return empty;
    }
    const uint64_t nrows = static_cast<uint64_t>(collection->Count());
    if (nrows > kMaxHostBackedTableRows) {
        return UploadCollectionToTable(*collection, bindings, state.device_id);
    }

    const vector<LogicalType> &types = collection->Types();
    DeviceTable tbl;
    tbl.row_count = nrows;
    tbl.device_id = state.device_id;
    tbl.bindings = bindings;
    tbl.has_filter_bitmask = false;
    tbl.columns.resize(types.size());
    for (size_t c = 0u; c < types.size(); ++c) {
        DeviceColumn &col = tbl.columns[c];
        col.logical_type = types[c];
        TenzzaDType dt = TENZZA_DTYPE_I64;
        if (!TryMapLogicalTypeToBridgeDType(types[c], dt))
            throw NotImplementedException("Unsupported host column: " + types[c].ToString());
        col.dtype = dt;
        col.row_count = nrows;
        col.byte_count = 0ULL;
        col.has_nulls = true;
        col.device_id = state.device_id;
        col.storage_kind = TENZZA_STORAGE_FLAT;
        col.host_source = collection;
        col.ref_col_idx = static_cast<uint32_t>(c);
    }
    return tbl;
}

void EnsureHostTableUploadedToGpu(ExecRuntimeState &state, DeviceTable &tbl) {
    if (!IsHostBackedTable(tbl)) {
        return;
    }
    shared_ptr<ColumnDataCollection> coll = GetHostBackedCollection(state, tbl);
    if (!coll) {
        throw InternalException("Host-backed table projection failed");
    }
    vector<ColumnBinding> saved_bindings = std::move(tbl.bindings);
    {
        ScopedGpuProfileSpan h2d_span(state.profiler, TENZZA_PROF_SPAN_H2D);
        tbl = UploadCollectionToTable(*coll, saved_bindings, state.device_id);
    }
}

bool DrainHostBackedTableToCollection(const ExecRuntimeState &state,
                                      const DeviceTable &tbl,
                                      ColumnDataCollection &dst) {
    if (!IsHostBackedTable(tbl)) {
        return false;
    }
    shared_ptr<ColumnDataCollection> coll = GetHostBackedCollection(state, tbl);
    if (!coll || coll->ColumnCount() != dst.ColumnCount()) {
        return false;
    }
    const vector<LogicalType> &src_types = coll->Types();
    const vector<LogicalType> &dst_types = dst.Types();
    for (size_t c = 0u; c < src_types.size(); ++c) {
        if (src_types[c] != dst_types[c]) {
            return false;
        }
    }
    if (coll->Count() == 0u) {
        return true;
    }
    ColumnDataScanState scan_state;
    coll->InitializeScan(scan_state);
    DataChunk chunk;
    coll->InitializeScanChunk(chunk);
    ColumnDataAppendState append_state;
    dst.InitializeAppend(append_state);
    while (coll->Scan(scan_state, chunk)) {
        dst.Append(append_state, chunk);
    }
    return true;
}

// ============================================================================
// Thin Operator Forwarder & Whole-DAG GpuPipelineExecutor Cutover
// ============================================================================

static bool TreeHasScalarSubqueryErrorGuard(const ExecNode &node, int depth = 0) {
    if (depth > 128) return false;
    if (node.is_scalar_subquery_error_guard) return true;
    for (size_t i = 0u; i < node.children.size(); ++i) {
        if (node.children[i] && TreeHasScalarSubqueryErrorGuard(*node.children[i], depth + 1)) {
            return true;
        }
    }
    return false;
}

static bool NeedsProfiledFastStageCallback(const ExecNode &root) {
    const ExecNode *cur = &root;
    for (int d = 0; d < 2 && cur != nullptr && cur->kind == ExecNodeKind::PROJECTION &&
                    cur->children.size() == 1u && cur->children[0]; ++d) {
        cur = cur->children[0].get();
    }
    if (cur == nullptr || cur->kind != ExecNodeKind::AGGREGATE) return false;
    if (cur->phys_plan.join_strategy == JoinStrategy::HashJoinZeroMatStar ||
        cur->phys_plan.shape_encoding_policy == "zeromat_shape" ||
        (!cur->children.empty() && cur->children[0] &&
         cur->children[0]->phys_plan.join_strategy == JoinStrategy::HashJoinZeroMatStar)) {
        return true;
    }
    if (cur->children.size() != 1u || !cur->children[0]) return false;
    const ExecNode *ch = cur->children[0].get();
    for (int d = 0; d < 8 && ch != nullptr; ++d) {
        if (ch->kind == ExecNodeKind::SEQ_SCAN || ch->kind == ExecNodeKind::DIRECT_STORAGE_SCAN ||
            ch->kind == ExecNodeKind::CHUNK_GET || ch->kind == ExecNodeKind::DUMMY_SCAN ||
            ch->kind == ExecNodeKind::EXPRESSION_GET) {
            return true;
        }
        if ((ch->kind == ExecNodeKind::FILTER || ch->kind == ExecNodeKind::PROJECTION) &&
            ch->children.size() == 1u && ch->children[0]) {
            ch = ch->children[0].get();
            continue;
        }
        break;
    }
    return false;
}

DeviceTable ExecuteExecNode(ExecRuntimeState &state, const ExecNode &node) {
    static const char *const kNodeNames[] = {
        "SEQ_SCAN", "DIRECT_STORAGE_SCAN", "CHUNK_GET", "DUMMY_SCAN", "EMPTY_RESULT",
        "FILTER", "PROJECTION", "AGGREGATE", "COMPARISON_JOIN", "ANY_JOIN", "CROSS_PRODUCT",
        "DELIM_JOIN", "DELIM_GET", "MATERIALIZED_CTE", "CTE_REF", "ORDER_BY", "TOP_N",
        "LIMIT", "DISTINCT", "WINDOW", "SET_OP", "EXPRESSION_GET", "ASOF_JOIN"};
    CheckQueryCancelled(state.exec_ctx.client);
    const GpuFusionBoundaryKind saved_fb = state.active_fusion_boundary;
    const PhysicalNodePlan *saved_plan = state.active_node_plan;
    struct ScopeRestore {
        ExecRuntimeState &st; GpuFusionBoundaryKind fb; const PhysicalNodePlan *pl;
        ~ScopeRestore() { st.active_fusion_boundary = fb; st.active_node_plan = pl; }
    } scope_guard{state, saved_fb, saved_plan};
    state.active_fusion_boundary =
        (state.EffectiveExecutionTier() == ExecutionTier::Tier1Base || !state.forced_variant.empty())
            ? GpuFusionBoundaryKind::FUSION_NONE : node.opt_fusion_boundary;
    const size_t kidx = static_cast<size_t>(node.kind);
    ScopedGpuProfileNode prof_node(
        state.profiler, (kidx < sizeof(kNodeNames) / sizeof(kNodeNames[0])) ? kNodeNames[kidx] : "UNKNOWN", node);
    auto vis_rows = [](const DeviceTable &t) -> uint64_t {
        return (t.has_filter_bitmask && t.has_filter_surviving_count) ? t.filter_surviving_count : t.row_count;
    };
    const DagSubtreeBinding *dag_b =
        (state.dag_cte_cache != nullptr && state.dag_cte_cache->Summary().shared_groups > 0u)
            ? state.dag_cte_cache->FindBinding(node) : nullptr;
    if (dag_b != nullptr) {
        DeviceTable hit;
        bool ok = state.dag_cte_cache->FetchShared(*dag_b, node, hit);
        if (!ok && (dag_b->is_rollup_consumer || dag_b->superset_template != nullptr)) {
            ok = dag_b->is_rollup_consumer
                     ? ExecuteRollupAggFromCachedProducer(state, node, *dag_b, *state.dag_cte_cache, hit)
                     : ExecuteSubsumedAggSuperset(state, node, *dag_b, *state.dag_cte_cache, hit);
        }
        if (ok) {
            if (hit.bindings != node.output_bindings) hit.bindings = node.output_bindings;
            prof_node.SetRowsOut(vis_rows(hit));
            return hit;
        }
    }
    DeviceTable res;
    {
        ScopedSuppressActiveSipBlooms suppress_sip(state, dag_b != nullptr);
        switch (node.kind) {
        case ExecNodeKind::SEQ_SCAN:
        case ExecNodeKind::DIRECT_STORAGE_SCAN:
        case ExecNodeKind::CHUNK_GET:
        case ExecNodeKind::DUMMY_SCAN:
        case ExecNodeKind::EMPTY_RESULT:
        case ExecNodeKind::EXPRESSION_GET: res = scan_source_detail::ExecuteUnifiedScanNode(state, node); break;
        case ExecNodeKind::FILTER: res = scan_source_detail::ExecuteUnifiedFilterNode(state, node); break;
        case ExecNodeKind::PROJECTION: res = scan_source_detail::ExecuteUnifiedProjectionNode(state, node); break;
        case ExecNodeKind::AGGREGATE:
            if (!ExecuteCustomDistinctAggregateNode(state, node, res, nullptr))
                res = agg_sink_detail::ExecuteAggregateViaGpuAggSink(state, node, nullptr, nullptr, nullptr, 0);
            break;
        case ExecNodeKind::COMPARISON_JOIN:
        case ExecNodeKind::ANY_JOIN:
        case ExecNodeKind::CROSS_PRODUCT:
        case ExecNodeKind::ASOF_JOIN: res = GpuJoinProbeOp::ExecuteJoinNode(state, node, nullptr); break;
        case ExecNodeKind::DELIM_JOIN: res = GpuJoinProbeOp::ExecuteDelimJoinNode(state, node, nullptr); break;
        case ExecNodeKind::DELIM_GET: res = DelimGetSource::ExecuteDelimGet(state, node); break;
        case ExecNodeKind::MATERIALIZED_CTE: res = ExecuteMaterializedCteNode(state, node); break;
        case ExecNodeKind::CTE_REF: res = ExecuteCteRefNode(state, node); break;
        case ExecNodeKind::ORDER_BY:
        case ExecNodeKind::TOP_N: res = GpuSortTopNSink::ExecuteSortOrTopN(state, node, nullptr); break;
        case ExecNodeKind::LIMIT: res = GpuLimitOp::ExecuteLimit(state, node, nullptr); break;
        case ExecNodeKind::DISTINCT: res = GpuDistinctSink::ExecuteDistinct(state, node, nullptr); break;
        case ExecNodeKind::WINDOW: res = GpuWindowSink::ExecuteWindow(state, node, nullptr); break;
        case ExecNodeKind::SET_OP: res = GpuSetOpSink::ExecuteSetOp(state, node, nullptr); break;
        default: throw NotImplementedException("Unknown ExecNodeKind in GPU pipeline executor");
        }
    }
    if (dag_b != nullptr && dag_b->group_key != 0ULL && !dag_b->is_rollup_consumer &&
        dag_b->superset_template == nullptr && dag_b->output_col_map.empty()) {
        state.dag_cte_cache->StoreShared(dag_b->group_key, res);
    }
    prof_node.SetRowsOut(vis_rows(res));
    return res;
}

bool CanLowerLogicalPlanToExec(ClientContext &context, const LogicalOperator &root,
                                  std::string &fail_reason) {
    fail_reason.clear();
    shared_ptr<ExecNode> lowered = LowerNodeRecursive(context, root, fail_reason);
    return lowered != nullptr;
}

shared_ptr<ExecNode> LowerLogicalPlanToExecTree(ClientContext &context,
                                                      const LogicalOperator &root,
                                                      std::string &fail_reason) {
    fail_reason.clear();
    return LowerNodeRecursive(context, root, fail_reason);
}

bool IsForcedVariantEligibleForExecTree(const ExecNode &root,
                                       const std::string &forced_variant) {
    if (forced_variant.empty()) {
        return true;
    }
    ExecTreeVariantCaps caps;
    CollectExecTreeVariantCaps(root, caps);

    if (forced_variant == "agg.a0_tree_rle") return caps.has_ungrouped_agg;
    if (forced_variant == "agg.a1_smem_direct" || forced_variant == "agg.a2_smem_spill" ||
        forced_variant == "agg.a3_compressed_preagg" || forced_variant == "agg.a4_global_hash" ||
        forced_variant == "agg.a5_radix_partitioned" || forced_variant == "agg.a6_sort_radix257" ||
        forced_variant == "agg.a7_bloom_topk" || forced_variant == "agg.a8_unordered_limit" ||
        forced_variant == "agg.l2_radix" || forced_variant == "agg.l2_radix_bitmask_distinct") {
        return caps.has_grouped_agg;
    }
    if (forced_variant == "agg.string_list_t1") return caps.has_m4_string_list_agg;
    if (forced_variant == "agg.multi_quantile_mode_t1") return caps.has_m4_mqm_agg;
    if (forced_variant == "join.j8_asof") return caps.has_asof_join;
    if (forced_variant == "join.partitioned_zeromat") return caps.has_partitioned_zeromat;
    int32_t join_hint = TENZZA_JOIN_VARIANT_AUTO;
    if (TryParseForcedJoinVariant(forced_variant, join_hint)) {
        for (const auto &shape : caps.joins) {
            if (JoinVariantSupportsKeys(join_hint, shape.equi, shape.residual, shape.keys)) return true;
        }
        return false;
    }
    if (forced_variant == "sort.v2_multi_key_gpu") return caps.has_order_by || caps.has_top_n;
    if (forced_variant == "sort.v2_topn_gpu") return caps.has_top_n;
    if (forced_variant == "sort.tiny_alu_topn") return caps.has_tiny_alu_topn;
    if (forced_variant == "window.native_gpu" || forced_variant == "window.general_t1") return caps.has_window;
    if (forced_variant == "setop.native_gpu") return caps.has_set_op;
    if (forced_variant == "str.s2_flat") return caps.has_s2_string_op;
    if (forced_variant == "str.regex_nfa") return caps.has_regex_nfa;
    if (forced_variant == "str.unicode_case_2pass") return caps.has_unicode_case;
    if (forced_variant == "expr.e3_bytecode_vm") return caps.has_vm_expr_e3;
    if (forced_variant == "expr.tiny_alu" || forced_variant == "expr.e5_jit") return caps.has_vm_expr_e3 || caps.has_vm_expr_e4;
    if (forced_variant == "expr.e4_microtile") return caps.has_vm_expr_e4;
    return false;
}

void ExecuteExecTreeOnGpu(ExecutionContext &exec_ctx, const ExecNode &root,
                             const std::string &forced_variant, int32_t device_id,
                             ColumnDataCollection &out_collection, ExecutionStats &stats_out,
                             TenzzaClientContextState *hook_state) {
    CheckQueryCancelled(exec_ctx.client);
    stats_out = ExecutionStats();

    KernelRegistry &registry = KernelRegistry::Instance();
    EnsureAnalyticalKernelVariantsRegistered(registry);
    RegisterStringExprEngineVariants();

    PhysicalKernelDescriptor forced_desc;
    if (!forced_variant.empty() && !registry.FindById(forced_variant, forced_desc)) {
        throw NotImplementedException("INELIGIBLE_FORCED_VARIANT: unknown variant '" +
                                      forced_variant + "'");
    }

    const PrimitivesApiTable &prim_api = GetPrimitivesApi();
    const NativeAnalyticalApiTable &ana_api = GetNativeAnalyticalApi();
    if (!prim_api.HasCorePrimitives() || !ana_api.HasAllNativeAnalyticalSymbols()) {
        throw NotImplementedException(
            "Native GPU runtime (libtenzza_engine.so) is unavailable");
    }

    const bool requested_tier1 =
        (ResolveTenzzaExecutionTier(exec_ctx.client) == ExecutionTier::Tier1Base) ||
        (hook_state != nullptr && hook_state->IsCallerTier1BaseActive());
    ScopedMemArbitratorQuery mem_query(device_id);
    ScopedGpuCancelBridge cancel_bridge(exec_ctx.client, device_id);
    ScopedNativeTier1Policy native_tier1_policy(prim_api, requested_tier1);
    const ExecutionTier effective_tier =
        native_tier1_policy.effective_tier1 ? ExecutionTier::Tier1Base : ExecutionTier::Tier2Spec;

    if (!forced_variant.empty() && effective_tier == ExecutionTier::Tier1Base &&
        forced_desc.is_specialization) {
        throw NotImplementedException("INELIGIBLE_FORCED_VARIANT: " + forced_variant +
                                      " (disabled under Tier1Base)");
    }

    const std::vector<std::string> disabled_rules = GetCanonicalDisabledRules(exec_ctx.client);
    std::unique_ptr<GpuProfileCollector> profiler_owner;
    if (ShouldProfileQueryExecution(exec_ctx.client)) {
        profiler_owner.reset(new GpuProfileCollector(device_id));
    }
    PlanningTelemetry plan_tel;
    std::string sel_err;
    if (!RunExecTreePostOptimizerWithTelemetry(&exec_ctx.client, const_cast<ExecNode &>(root),
                                               device_id, effective_tier, forced_variant,
                                               disabled_rules, nullptr,
                                               profiler_owner ? &plan_tel : nullptr, &sel_err) &&
        !sel_err.empty()) {
        throw NotImplementedException(sel_err);
    }
    if (profiler_owner) {
        profiler_owner->AttachPlanTelemetry(plan_tel);
        if (const ExecNode *pri = SelectPrimaryExecNodeInTree(root)) {
            profiler_owner->RecordNodeAttribution(*pri);
        }
    }

    const GpuCostEstimate cost_est = EstimateExecTreeGpuCost(root, device_id);
    ScopedGpuAdmission admission(exec_ctx.client, device_id, mem_query.QueryId(),
                                 cost_est.estimated_vram_bytes, cancel_bridge.TokenHandle(), true);

    const uint64_t configured_morsel_rows = GetConfiguredMorselRows(exec_ctx.client);
    bool use_morsel = false;
    uint64_t effective_morsel_rows = 0ULL;
    if (configured_morsel_rows > 0ULL) {
        use_morsel = true;
        effective_morsel_rows = configured_morsel_rows;
    } else if (admission.UseMorselPipeline()) {
        use_morsel = true;
        effective_morsel_rows = (admission.RecommendedMorselRows() > 0ULL)
                                    ? admission.RecommendedMorselRows() : 1966080ULL;
    } else if (cost_est.prefer_morsel_pipeline) {
        use_morsel = true;
        effective_morsel_rows = (cost_est.recommended_morsel_rows > 0ULL)
                                    ? cost_est.recommended_morsel_rows : 1966080ULL;
    }

    PipelineBuildSelectionHints hints;
    hints.execution_tier = effective_tier;
    hints.vram_precheck_skipped = root.phys_plan.skip_gpu_over_vram;
    hints.total_working_set_bytes = cost_est.estimated_vram_bytes;
    hints.recommended_initial_morsel_rows = effective_morsel_rows;
    hints.use_morsel_streaming = use_morsel;
    hints.device_id = device_id;
    hints.stats_feedback_sink = GetDefaultRuntimeStatsSink();
    GpuPipelineGraph graph;
    (void)BuildGpuPipelineGraph(root, &hints, graph);

    // Standard whole-DAG cutover executes directly inside GpuPipelineExecutor::Execute(nullptr).
    // Forced-variant, explicit morsel streaming, profiled runs (needing root-operator profiler
    // spans across fused stages), and scalar-subquery error-guard trees still run inside
    // GpuPipelineExecutor::Execute via a thin unified-operator callback.
    const bool need_param_cb = !forced_variant.empty() || use_morsel ||
                               (profiler_owner != nullptr && NeedsProfiledFastStageCallback(root)) ||
                               TreeHasScalarSubqueryErrorGuard(root);
    LegacyStageExecCallback param_cb;
    if (need_param_cb) {
        param_cb = [&](ExecutionContext &cb_ctx, const ExecNode &cb_root, const std::string &,
                       DeviceId cb_dev, ColumnDataCollection &cb_out, ExecutionStats &cb_stats,
                       TenzzaClientContextState *cb_hs) {
            DagCteCache dag_cache(AnalyzeExecTreeForDagCte(cb_root));
            ExecRuntimeState rt(cb_ctx, static_cast<int32_t>(cb_dev), forced_variant, cb_stats, cb_hs);
            rt.profiler = profiler_owner.get();
            rt.dag_cte_cache = &dag_cache;
            rt.cancel_token_handle = cancel_bridge.TokenHandle();
            rt.use_morsel_pipeline = use_morsel;
            rt.morsel_rows = effective_morsel_rows;
            rt.execution_tier = effective_tier;
            DeviceTable res_tbl = ExecuteExecNode(rt, cb_root);
            dag_cache.Clear();
            cb_stats.executed_on_gpu = true;
            if (!DrainHostBackedTableToCollection(rt, res_tbl, cb_out)) {
                EnsureHostTableUploadedToGpu(rt, res_tbl);
                ScopedGpuProfileSpan d2h_span(rt.profiler, TENZZA_PROF_SPAN_D2H);
                FastDownloadTableToCollection(cb_ctx.client, res_tbl, static_cast<int32_t>(cb_dev),
                                              rt.cancel_token_handle, cb_out);
            }
        };
    }

    GpuPipelineExecOutcome outcome;
    try {
        outcome = GpuPipelineExecutor::Execute(
            exec_ctx, graph, &root, TenzzaExecutionMode::GPU, static_cast<DeviceId>(device_id),
            out_collection, stats_out, hook_state, profiler_owner.get(),
            need_param_cb ? &param_cb : nullptr);
        cancel_bridge.CheckOrThrow();
    } catch (const InterruptException &) {
        throw;
    } catch (const std::exception &) {
        if (cancel_bridge.IsCancelled()) {
            throw InterruptException();
        }
        throw;
    }

    if (outcome.cpu_fallback_requested) {
        throw GpuVramBudgetExceeded(graph.total_estimated_vram_bytes, 0ULL,
                                    "GpuVramBudgetExceeded / GPU_VRAM_OOM: " +
                                        outcome.host_fallback_reason);
    }

    if (hook_state != nullptr &&
        (!outcome.aqe_triggers.empty() || !outcome.host_fallback_reason.empty())) {
        hook_state->AppendRuntimeAqeTelemetry(outcome.aqe_triggers, outcome.host_fallback_reason);
    }

    // Honest forced-variant verification: the forced variant must have genuinely executed.
    if (!forced_variant.empty()) {
        bool executed = false;
        for (size_t i = 0; i < stats_out.executed_variants.size(); ++i) {
            if (stats_out.executed_variants[i] == forced_variant) {
                executed = true;
                break;
            }
        }
        if (!executed) {
            throw NotImplementedException("INELIGIBLE_FORCED_VARIANT: '" + forced_variant +
                                          "' was not eligible for this query plan");
        }
        stats_out.primary_variant = forced_variant;
        stats_out.primary_operator_family = forced_desc.operator_family;
    } else if (!stats_out.executed_variants.empty()) {
        std::string best = stats_out.executed_variants[0];
        int best_rank = VariantPriorityRank(best);
        for (size_t i = 1; i < stats_out.executed_variants.size(); ++i) {
            const int r = VariantPriorityRank(stats_out.executed_variants[i]);
            if (r > best_rank) {
                best = stats_out.executed_variants[i];
                best_rank = r;
            }
        }
        stats_out.primary_variant = best;
        PhysicalKernelDescriptor best_desc;
        if (registry.FindById(best, best_desc)) {
            stats_out.primary_operator_family = best_desc.operator_family;
        }
    } else if (stats_out.primary_variant.empty()) {
        if (stats_out.storage_backend != StorageBackendKind::DUCKDB) {
            stats_out.primary_variant = "scan.compressed_fixed";
            stats_out.primary_operator_family = "point_select_fixed";
        } else {
            stats_out.primary_variant = "scan.filtered";
            stats_out.primary_operator_family = "filtered_scan";
        }
    }

    stats_out.executed_on_gpu = true;
    if (profiler_owner) {
        GpuProfileSnapshot snap = profiler_owner->Finalize();
        stats_out.peak_scratch_bytes = snap.peak_scratch_bytes;
        stats_out.spill_bytes = snap.spill_bytes;
        stats_out.profile_json = snap.json;
        stats_out.profile_text = snap.text;
        stats_out.profile_compact_tree = snap.compact_tree;
        if (hook_state != nullptr) {
            hook_state->SetLastProfile(snap.json, snap.text);
        } else if (exec_ctx.client.registered_state) {
            auto hs =
                exec_ctx.client.registered_state->Get<TenzzaClientContextState>("tenzza_optimizer_hook");
            if (hs) {
                hs->SetLastProfile(snap.json, snap.text);
            }
        }
    }
}

} // namespace tenzza
} // namespace duckdb
