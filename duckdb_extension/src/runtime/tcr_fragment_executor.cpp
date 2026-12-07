// SPDX-License-Identifier: Apache-2.0
// Zero-LibTorch GPU relational fragment executor:
//   - CanLowerLogicalPlanToTcrExec
//   - LowerLogicalPlanToTcrExecTree
//   - ExecuteTcrExecTreeOnGpu
// Powered exclusively by libtqex_rocm_fast.so without ever loading libtqex_libtorch.so.
// Strict -std=c++11.

#include "runtime/tcr_fragment_executor.hpp"

#include "planner/expr_program_lowerer.hpp"
#include "planner/fragment_tpch_ops.hpp"
#include "runtime/exec_agg_join_sort_tcr.hpp"
#include "runtime/kernel_registry.hpp"
#include "runtime/tcr_column_bridge.hpp"
#include "runtime/tcr_expr_eval.hpp"
#include "runtime/tcr_primitives_api.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/execution/execution_context.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression/bound_window_expression.hpp"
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
#include <string>
#include <unordered_set>
#include <vector>

namespace duckdb {
namespace tqex {

namespace {

bool ValidateSupportedTypesAndCollation(const vector<LogicalType> &types,
                                        std::string &fail_reason) {
    for (size_t i = 0; i < types.size(); ++i) {
        std::string coll;
        if (HasNonBinaryVarcharCollationInType(types[i], coll)) {
            fail_reason = "NON_BINARY_COLLATION: " + coll;
            return false;
        }
        TqexTcrDType dt = TQEX_TCR_I64;
        if (!TryMapLogicalTypeToBridgeDType(types[i], dt)) {
            fail_reason = "Unsupported column type: " + types[i].ToString();
            return false;
        }
    }
    return true;
}

bool ValidateExprCollation(const Expression &expr, std::string &fail_reason) {
    std::string coll;
    if (ExprProgramLowerer::HasNonBinaryVarcharCollation(expr, coll)) {
        fail_reason = "NON_BINARY_COLLATION: " + coll;
        return false;
    }
    return true;
}

bool IsSupportedAggregateFunctionName(const std::string &raw_name, bool is_distinct,
                                      std::string &fail_reason) {
    const std::string lname = StringUtil::Lower(raw_name);
    if (lname == "count_star" || lname == "count") {
        return true;
    }
    if (lname == "sum" || lname == "sum_no_overflow" || lname == "fsum" || lname == "avg") {
        if (is_distinct) {
            fail_reason = "DISTINCT non-COUNT aggregate is unsupported: " + raw_name;
            return false;
        }
        return true;
    }
    if (lname == "min" || lname == "max" || lname == "first" || lname == "any_value" ||
        lname == "arbitrary" || lname == "var_samp" || lname == "variance" || lname == "var_pop" ||
        lname == "stddev_samp" || lname == "stddev" || lname == "stddev_pop") {
        if (is_distinct && lname != "min" && lname != "max") {
            fail_reason = "DISTINCT aggregate is unsupported: " + raw_name;
            return false;
        }
        return true;
    }
    fail_reason = "Unsupported aggregate function: " + raw_name;
    return false;
}

unique_ptr<TableFilterSet> CloneAndRemapTableFilters(const TableFilterSet &src_filters,
                                                     const vector<ColumnIndex> &column_ids,
                                                     std::string &fail_reason) {
    unique_ptr<TableFilterSet> remapped = make_uniq<TableFilterSet>();
    for (const auto &entry : src_filters.filters) {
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
        remapped->filters[rel_idx] = entry.second->Copy();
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

shared_ptr<TcrExecNode> LowerNodeRecursive(ClientContext &context, const LogicalOperator &op,
                                           std::string &fail_reason) {
    LogicalOperator &mut_op = const_cast<LogicalOperator &>(op);
    if (mut_op.types.empty()) {
        mut_op.ResolveOperatorTypes();
    }

    if (!ValidateSupportedTypesAndCollation(mut_op.types, fail_reason)) {
        return nullptr;
    }

    shared_ptr<TcrExecNode> node = make_shared_ptr<TcrExecNode>();
    node->original_type = op.type;
    node->output_types = mut_op.types;
    node->output_bindings = mut_op.GetColumnBindings();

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
            node->kind = TcrExecNodeKind::DIRECT_STORAGE_SCAN;
            node->table_index = get.table_index;
            node->column_ids = get.GetColumnIds();
            node->projection_ids = get.projection_ids;
            node->scan_returned_types = get.returned_types;
            for (size_t ci_idx = 0; ci_idx < node->column_ids.size(); ++ci_idx) {
                const ColumnIndex &ci = node->column_ids[ci_idx];
                if (!ci.IsVirtualColumn() && ci.GetPrimaryIndex() < get.returned_types.size()) {
                    const LogicalType &ct = get.returned_types[ci.GetPrimaryIndex()];
                    std::string coll;
                    if (HasNonBinaryVarcharCollationInType(ct, coll)) {
                        fail_reason = "NON_BINARY_COLLATION: " + coll;
                        return nullptr;
                    }
                }
            }
            return node;
        }

        node->kind = TcrExecNodeKind::SEQ_SCAN;
        node->table_index = get.table_index;
        node->table_function = get.function;
        node->bind_data = get.bind_data ? get.bind_data->Copy() : nullptr;
        node->column_ids = get.GetColumnIds();
        node->projection_ids = get.projection_ids;
        node->scan_returned_types = get.returned_types;

        // Validate binary collation across ALL scanned columns (including filter-only columns).
        for (size_t ci_idx = 0; ci_idx < node->column_ids.size(); ++ci_idx) {
            const ColumnIndex &ci = node->column_ids[ci_idx];
            if (!ci.IsVirtualColumn()) {
                const LogicalType &ct = get.returned_types[ci.GetPrimaryIndex()];
                std::string coll;
                if (HasNonBinaryVarcharCollationInType(ct, coll)) {
                    fail_reason = "NON_BINARY_COLLATION: " + coll;
                    return nullptr;
                }
            }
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
        node->kind = TcrExecNodeKind::CHUNK_GET;
        node->table_index = cget.table_index;
        if (cget.collection) {
            node->inline_collection = CloneColumnDataCollection(context, *cget.collection);
        }
        return node;
    }

    case LogicalOperatorType::LOGICAL_DUMMY_SCAN: {
        const LogicalDummyScan &dscan = op.Cast<LogicalDummyScan>();
        node->kind = TcrExecNodeKind::DUMMY_SCAN;
        node->table_index = dscan.table_index;
        return node;
    }

    case LogicalOperatorType::LOGICAL_EMPTY_RESULT: {
        node->kind = TcrExecNodeKind::EMPTY_RESULT;
        return node;
    }

    case LogicalOperatorType::LOGICAL_EXPRESSION_GET: {
        const LogicalExpressionGet &eget = op.Cast<LogicalExpressionGet>();
        node->kind = TcrExecNodeKind::EXPRESSION_GET;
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
        for (size_t i = 0; i < op.children.size(); ++i) {
            shared_ptr<TcrExecNode> child = LowerNodeRecursive(context, *op.children[i], fail_reason);
            if (!child) {
                return nullptr;
            }
            node->children.push_back(std::move(child));
        }
        return node;
    }

    case LogicalOperatorType::LOGICAL_FILTER: {
        const LogicalFilter &flt = op.Cast<LogicalFilter>();
        if (op.children.size() != 1) {
            fail_reason = "LogicalFilter must have exactly 1 child";
            return nullptr;
        }
        node->kind = TcrExecNodeKind::FILTER;
        node->projection_map = flt.projection_map;
        node->expressions.reserve(flt.expressions.size());
        for (size_t i = 0; i < flt.expressions.size(); ++i) {
            if (!ValidateExprCollation(*flt.expressions[i], fail_reason)) {
                return nullptr;
            }
            node->expressions.push_back(flt.expressions[i]->Copy());
        }
        shared_ptr<TcrExecNode> child = LowerNodeRecursive(context, *op.children[0], fail_reason);
        if (!child) {
            return nullptr;
        }
        node->children.push_back(std::move(child));
        return node;
    }

    case LogicalOperatorType::LOGICAL_PROJECTION: {
        const LogicalProjection &proj = op.Cast<LogicalProjection>();
        if (op.children.size() != 1) {
            fail_reason = "LogicalProjection must have exactly 1 child";
            return nullptr;
        }
        node->kind = TcrExecNodeKind::PROJECTION;
        node->table_index = proj.table_index;
        node->expressions.reserve(proj.expressions.size());
        for (size_t i = 0; i < proj.expressions.size(); ++i) {
            if (!ValidateExprCollation(*proj.expressions[i], fail_reason)) {
                return nullptr;
            }
            node->expressions.push_back(proj.expressions[i]->Copy());
        }
        shared_ptr<TcrExecNode> child = LowerNodeRecursive(context, *op.children[0], fail_reason);
        if (!child) {
            return nullptr;
        }
        node->children.push_back(std::move(child));
        return node;
    }

    case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
        const LogicalAggregate &agg = op.Cast<LogicalAggregate>();
        if (op.children.size() != 1) {
            fail_reason = "LogicalAggregate must have exactly 1 child";
            return nullptr;
        }
        if (agg.grouping_sets.size() > 1 || !agg.grouping_functions.empty()) {
            fail_reason = "GROUPING SETS / ROLLUP / CUBE are unsupported on GPU";
            return nullptr;
        }
        if (agg.groups.size() > TQEX_GROUPED_AGG_MAX_KEYS) {
            fail_reason = "GROUP BY exceeds 16 key limit";
            return nullptr;
        }
        if (agg.expressions.size() > TQEX_GROUPED_AGG_MAX_AGGS) {
            fail_reason = "Aggregate exceeds 16 aggregate expressions limit";
            return nullptr;
        }

        node->kind = TcrExecNodeKind::AGGREGATE;
        node->group_index = agg.group_index;
        node->aggregate_index = agg.aggregate_index;
        node->groupings_index = agg.groupings_index;

        node->groups.reserve(agg.groups.size());
        for (size_t g = 0; g < agg.groups.size(); ++g) {
            if (!ValidateExprCollation(*agg.groups[g], fail_reason)) {
                return nullptr;
            }
            node->groups.push_back(agg.groups[g]->Copy());
        }
        node->expressions.reserve(agg.expressions.size());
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
                fail_reason = "Ordered aggregates are unsupported on GPU";
                return nullptr;
            }
            if (!IsSupportedAggregateFunctionName(ba.function.name, ba.IsDistinct(), fail_reason)) {
                return nullptr;
            }
            node->expressions.push_back(agg.expressions[a]->Copy());
        }

        shared_ptr<TcrExecNode> child = LowerNodeRecursive(context, *op.children[0], fail_reason);
        if (!child) {
            return nullptr;
        }
        node->children.push_back(std::move(child));
        return node;
    }

    case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
    case LogicalOperatorType::LOGICAL_DELIM_JOIN: {
        // LogicalComparisonJoin::TYPE is LOGICAL_INVALID because it serves both op types.
        const LogicalComparisonJoin &join = static_cast<const LogicalComparisonJoin &>(op);
        if (op.children.size() != 2) {
            fail_reason = "Comparison/Delim join must have exactly 2 children";
            return nullptr;
        }
        TqexJoinKind jkind = TQEX_JOIN_INNER;
        bool flipped = false;
        if (!TryMapDuckDbJoinType(join.join_type, jkind, flipped)) {
            fail_reason = "Unsupported JoinType in comparison/delim join";
            return nullptr;
        }
        if (join.conditions.size() > TQEX_HASH_JOIN_MAX_KEYS) {
            fail_reason = "Join exceeds 16 key conditions limit";
            return nullptr;
        }

        const bool is_delim = (op.type == LogicalOperatorType::LOGICAL_DELIM_JOIN);
        if (is_delim && join.duplicate_eliminated_columns.size() > TQEX_GROUPED_AGG_MAX_KEYS) {
            fail_reason = "DelimJoin exceeds 16 duplicate-eliminated columns";
            return nullptr;
        }

        node->kind = is_delim ? TcrExecNodeKind::DELIM_JOIN : TcrExecNodeKind::COMPARISON_JOIN;
        node->join_type = join.join_type;
        node->delim_flipped = join.delim_flipped;
        node->left_projection_map = join.left_projection_map;
        node->right_projection_map = join.right_projection_map;
        node->mark_index = join.mark_index;

        node->join_conditions.reserve(join.conditions.size());
        for (size_t k = 0; k < join.conditions.size(); ++k) {
            const JoinCondition &jc = join.conditions[k];
            TqexJoinRangeOp rop = TQEX_JOIN_CMP_EQ;
            bool is_ndf = false;
            if (!TryMapDuckDbComparisonToJoinRangeOp(jc.comparison, rop, is_ndf)) {
                fail_reason = "Unsupported join condition comparison operator";
                return nullptr;
            }
            if (!ValidateExprCollation(*jc.left, fail_reason) ||
                !ValidateExprCollation(*jc.right, fail_reason)) {
                return nullptr;
            }
            TcrExecJoinCondSpec spec;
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

        shared_ptr<TcrExecNode> lhs = LowerNodeRecursive(context, *op.children[0], fail_reason);
        if (!lhs) {
            return nullptr;
        }
        shared_ptr<TcrExecNode> rhs = LowerNodeRecursive(context, *op.children[1], fail_reason);
        if (!rhs) {
            return nullptr;
        }
        node->children.push_back(std::move(lhs));
        node->children.push_back(std::move(rhs));
        return node;
    }

    case LogicalOperatorType::LOGICAL_ANY_JOIN: {
        const LogicalAnyJoin &ajoin = op.Cast<LogicalAnyJoin>();
        if (op.children.size() != 2) {
            fail_reason = "LogicalAnyJoin must have exactly 2 children";
            return nullptr;
        }
        TqexJoinKind jkind = TQEX_JOIN_INNER;
        bool flipped = false;
        if (!TryMapDuckDbJoinType(ajoin.join_type, jkind, flipped)) {
            fail_reason = "Unsupported JoinType in LogicalAnyJoin";
            return nullptr;
        }
        node->kind = TcrExecNodeKind::ANY_JOIN;
        node->join_type = ajoin.join_type;
        node->left_projection_map = ajoin.left_projection_map;
        node->right_projection_map = ajoin.right_projection_map;
        node->mark_index = ajoin.mark_index;
        if (ajoin.condition) {
            if (!ValidateExprCollation(*ajoin.condition, fail_reason)) {
                return nullptr;
            }
            node->join_predicate = ajoin.condition->Copy();
        }
        shared_ptr<TcrExecNode> lhs = LowerNodeRecursive(context, *op.children[0], fail_reason);
        if (!lhs) {
            return nullptr;
        }
        shared_ptr<TcrExecNode> rhs = LowerNodeRecursive(context, *op.children[1], fail_reason);
        if (!rhs) {
            return nullptr;
        }
        node->children.push_back(std::move(lhs));
        node->children.push_back(std::move(rhs));
        return node;
    }

    case LogicalOperatorType::LOGICAL_CROSS_PRODUCT: {
        if (op.children.size() != 2) {
            fail_reason = "LogicalCrossProduct must have exactly 2 children";
            return nullptr;
        }
        node->kind = TcrExecNodeKind::CROSS_PRODUCT;
        node->join_type = JoinType::INNER;
        shared_ptr<TcrExecNode> lhs = LowerNodeRecursive(context, *op.children[0], fail_reason);
        if (!lhs) {
            return nullptr;
        }
        shared_ptr<TcrExecNode> rhs = LowerNodeRecursive(context, *op.children[1], fail_reason);
        if (!rhs) {
            return nullptr;
        }
        node->children.push_back(std::move(lhs));
        node->children.push_back(std::move(rhs));
        return node;
    }

    case LogicalOperatorType::LOGICAL_DELIM_GET: {
        const LogicalDelimGet &dget = op.Cast<LogicalDelimGet>();
        node->kind = TcrExecNodeKind::DELIM_GET;
        node->table_index = dget.table_index;
        node->delim_chunk_types = dget.chunk_types;
        return node;
    }

    case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE: {
        const LogicalMaterializedCTE &cte = op.Cast<LogicalMaterializedCTE>();
        if (op.children.size() != 2) {
            fail_reason = "LogicalMaterializedCTE must have exactly 2 children";
            return nullptr;
        }
        node->kind = TcrExecNodeKind::MATERIALIZED_CTE;
        node->cte_index = cte.table_index;
        shared_ptr<TcrExecNode> body = LowerNodeRecursive(context, *op.children[0], fail_reason);
        if (!body) {
            return nullptr;
        }
        shared_ptr<TcrExecNode> consumer =
            LowerNodeRecursive(context, *op.children[1], fail_reason);
        if (!consumer) {
            return nullptr;
        }
        node->children.push_back(std::move(body));
        node->children.push_back(std::move(consumer));
        return node;
    }

    case LogicalOperatorType::LOGICAL_CTE_REF: {
        const LogicalCTERef &cref = op.Cast<LogicalCTERef>();
        if (cref.is_recurring) {
            fail_reason = "Recursive CTE_REF is unsupported on GPU";
            return nullptr;
        }
        node->kind = TcrExecNodeKind::CTE_REF;
        node->table_index = cref.table_index;
        node->cte_index = cref.cte_index;
        return node;
    }

    case LogicalOperatorType::LOGICAL_ORDER_BY: {
        const LogicalOrder &ord = op.Cast<LogicalOrder>();
        if (op.children.size() != 1) {
            fail_reason = "LogicalOrder must have exactly 1 child";
            return nullptr;
        }
        if (ord.orders.size() > TQEX_SORT_V2_MAX_KEYS) {
            fail_reason = "ORDER BY exceeds 16 keys limit";
            return nullptr;
        }
        node->kind = TcrExecNodeKind::ORDER_BY;
        node->projection_map = ord.projection_map;
        node->orders.reserve(ord.orders.size());
        for (size_t i = 0; i < ord.orders.size(); ++i) {
            if (!ValidateExprCollation(*ord.orders[i].expression, fail_reason)) {
                return nullptr;
            }
            TcrExecOrderSpec spec;
            spec.type = ord.orders[i].type;
            spec.null_order = ord.orders[i].null_order;
            spec.expression = ord.orders[i].expression->Copy();
            node->orders.push_back(std::move(spec));
        }
        shared_ptr<TcrExecNode> child = LowerNodeRecursive(context, *op.children[0], fail_reason);
        if (!child) {
            return nullptr;
        }
        node->children.push_back(std::move(child));
        return node;
    }

    case LogicalOperatorType::LOGICAL_TOP_N: {
        const LogicalTopN &topn = op.Cast<LogicalTopN>();
        if (op.children.size() != 1) {
            fail_reason = "LogicalTopN must have exactly 1 child";
            return nullptr;
        }
        if (topn.orders.size() > TQEX_SORT_V2_MAX_KEYS) {
            fail_reason = "TOP_N exceeds 16 keys limit";
            return nullptr;
        }
        node->kind = TcrExecNodeKind::TOP_N;
        node->limit_val = static_cast<int64_t>(topn.limit);
        node->offset_val = static_cast<int64_t>(topn.offset);
        node->has_limit = true;
        node->has_offset = (topn.offset > 0);
        node->orders.reserve(topn.orders.size());
        for (size_t i = 0; i < topn.orders.size(); ++i) {
            if (!ValidateExprCollation(*topn.orders[i].expression, fail_reason)) {
                return nullptr;
            }
            TcrExecOrderSpec spec;
            spec.type = topn.orders[i].type;
            spec.null_order = topn.orders[i].null_order;
            spec.expression = topn.orders[i].expression->Copy();
            node->orders.push_back(std::move(spec));
        }
        shared_ptr<TcrExecNode> child = LowerNodeRecursive(context, *op.children[0], fail_reason);
        if (!child) {
            return nullptr;
        }
        node->children.push_back(std::move(child));
        return node;
    }

    case LogicalOperatorType::LOGICAL_LIMIT: {
        const LogicalLimit &lim = op.Cast<LogicalLimit>();
        if (op.children.size() != 1) {
            fail_reason = "LogicalLimit must have exactly 1 child";
            return nullptr;
        }
        node->kind = TcrExecNodeKind::LIMIT;
        if (lim.limit_val.Type() == LimitNodeType::CONSTANT_VALUE) {
            node->has_limit = true;
            node->limit_val = static_cast<int64_t>(lim.limit_val.GetConstantValue());
        } else if (lim.limit_val.Type() != LimitNodeType::UNSET) {
            fail_reason = "Non-constant or percentage LIMIT is unsupported on GPU";
            return nullptr;
        }
        if (lim.offset_val.Type() == LimitNodeType::CONSTANT_VALUE) {
            node->has_offset = true;
            node->offset_val = static_cast<int64_t>(lim.offset_val.GetConstantValue());
        } else if (lim.offset_val.Type() != LimitNodeType::UNSET) {
            fail_reason = "Non-constant or percentage OFFSET is unsupported on GPU";
            return nullptr;
        }
        shared_ptr<TcrExecNode> child = LowerNodeRecursive(context, *op.children[0], fail_reason);
        if (!child) {
            return nullptr;
        }
        node->children.push_back(std::move(child));
        return node;
    }

    case LogicalOperatorType::LOGICAL_DISTINCT: {
        const LogicalDistinct &dist = op.Cast<LogicalDistinct>();
        if (op.children.size() != 1) {
            fail_reason = "LogicalDistinct must have exactly 1 child";
            return nullptr;
        }
        if (dist.order_by && !dist.order_by->orders.empty()) {
            fail_reason = "DISTINCT ON with ORDER BY is unsupported on GPU";
            return nullptr;
        }
        if (dist.distinct_targets.size() > TQEX_GROUPED_AGG_MAX_KEYS) {
            fail_reason = "DISTINCT exceeds 16 key columns limit";
            return nullptr;
        }
        node->kind = TcrExecNodeKind::DISTINCT;
        node->expressions.reserve(dist.distinct_targets.size());
        for (size_t i = 0; i < dist.distinct_targets.size(); ++i) {
            if (!ValidateExprCollation(*dist.distinct_targets[i], fail_reason)) {
                return nullptr;
            }
            node->expressions.push_back(dist.distinct_targets[i]->Copy());
        }
        shared_ptr<TcrExecNode> child = LowerNodeRecursive(context, *op.children[0], fail_reason);
        if (!child) {
            return nullptr;
        }
        node->children.push_back(std::move(child));
        return node;
    }

    case LogicalOperatorType::LOGICAL_WINDOW: {
        const LogicalWindow &win = op.Cast<LogicalWindow>();
        if (op.children.size() != 1) {
            fail_reason = "LogicalWindow must have exactly 1 child";
            return nullptr;
        }
        node->kind = TcrExecNodeKind::WINDOW;
        node->window_index = win.window_index;
        node->expressions.reserve(win.expressions.size());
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
            if (wexpr.partitions.size() > TQEX_TCR_RA_MAX_KEYS ||
                wexpr.orders.size() > TQEX_TCR_RA_MAX_KEYS) {
                fail_reason = "Window exceeds 16 partition/order keys";
                return nullptr;
            }
            if (ClassifyWindowFrame(wexpr, fail_reason) == TQEX_WIN_FRAME_UNSUPPORTED) {
                return nullptr;
            }
            TqexTcrWindowFunc fk = TQEX_WIN_ROW_NUMBER;
            if (!TryMapWindowFunctionKind(wexpr, fk, fail_reason)) {
                return nullptr;
            }
            node->expressions.push_back(win.expressions[i]->Copy());
        }
        shared_ptr<TcrExecNode> child = LowerNodeRecursive(context, *op.children[0], fail_reason);
        if (!child) {
            return nullptr;
        }
        node->children.push_back(std::move(child));
        return node;
    }

    case LogicalOperatorType::LOGICAL_UNION:
    case LogicalOperatorType::LOGICAL_INTERSECT:
    case LogicalOperatorType::LOGICAL_EXCEPT: {
        const LogicalSetOperation &setop = op.Cast<LogicalSetOperation>();
        if (op.children.size() != 2) {
            fail_reason = "SetOperation must have exactly 2 children";
            return nullptr;
        }
        if (setop.column_count == 0 || setop.column_count > TQEX_TCR_RA_MAX_KEYS) {
            fail_reason = "SetOperation column count out of supported GPU range (1..16)";
            return nullptr;
        }
        TqexTcrSetOpKind skind = TQEX_SETOP_UNION;
        if (!TryMapSetOpKind(op.type, setop.setop_all, skind)) {
            fail_reason = "Unsupported SetOperation kind";
            return nullptr;
        }
        node->kind = TcrExecNodeKind::SET_OP;
        node->table_index = setop.table_index;
        node->setop_all = setop.setop_all;
        shared_ptr<TcrExecNode> lhs = LowerNodeRecursive(context, *op.children[0], fail_reason);
        if (!lhs) {
            return nullptr;
        }
        shared_ptr<TcrExecNode> rhs = LowerNodeRecursive(context, *op.children[1], fail_reason);
        if (!rhs) {
            return nullptr;
        }
        node->children.push_back(std::move(lhs));
        node->children.push_back(std::move(rhs));
        return node;
    }

    default:
        fail_reason = "Unsupported LogicalOperatorType: " + LogicalOperatorToString(op.type);
        return nullptr;
    }
}

int VariantPriorityRank(const std::string &vid) {
    if (vid.compare(0, 7, "window.") == 0) {
        return 6;
    }
    if (vid.compare(0, 6, "setop.") == 0) {
        return 6;
    }
    if (vid.compare(0, 4, "agg.") == 0) {
        return 5;
    }
    if (vid.compare(0, 5, "join.") == 0) {
        return 4;
    }
    if (vid.compare(0, 5, "sort.") == 0) {
        return 3;
    }
    if (vid.compare(0, 4, "str.") == 0) {
        return 2;
    }
    if (vid.compare(0, 5, "expr.") == 0) {
        return 1;
    }
    return 0;
}

} // namespace

// ============================================================================
// Tree Dispatcher & Public Entrypoints
// ============================================================================

TcrDeviceTable ExecuteTcrExecNode(TcrExecRuntimeState &state, const TcrExecNode &node) {
    switch (node.kind) {
    case TcrExecNodeKind::SEQ_SCAN:
    case TcrExecNodeKind::DIRECT_STORAGE_SCAN:
    case TcrExecNodeKind::CHUNK_GET:
    case TcrExecNodeKind::DUMMY_SCAN:
    case TcrExecNodeKind::EMPTY_RESULT:
    case TcrExecNodeKind::EXPRESSION_GET:
        return ExecuteScanNode(state, node);

    case TcrExecNodeKind::FILTER:
        return ExecuteFilterNode(state, node);

    case TcrExecNodeKind::PROJECTION:
        return ExecuteProjectionNode(state, node);

    case TcrExecNodeKind::AGGREGATE:
        return ExecuteAggregateNode(state, node);

    case TcrExecNodeKind::COMPARISON_JOIN:
    case TcrExecNodeKind::ANY_JOIN:
    case TcrExecNodeKind::CROSS_PRODUCT:
        return ExecuteJoinNode(state, node);

    case TcrExecNodeKind::DELIM_JOIN:
        return ExecuteDelimJoinNode(state, node);

    case TcrExecNodeKind::DELIM_GET:
        return ExecuteDelimGetNode(state, node);

    case TcrExecNodeKind::MATERIALIZED_CTE:
        return ExecuteMaterializedCteNode(state, node);

    case TcrExecNodeKind::CTE_REF:
        return ExecuteCteRefNode(state, node);

    case TcrExecNodeKind::ORDER_BY:
    case TcrExecNodeKind::TOP_N:
        return ExecuteSortOrTopNNode(state, node);

    case TcrExecNodeKind::LIMIT:
        return ExecuteLimitNode(state, node);

    case TcrExecNodeKind::DISTINCT:
        return ExecuteDistinctNode(state, node);

    case TcrExecNodeKind::WINDOW:
        return ExecuteWindowNode(state, node);

    case TcrExecNodeKind::SET_OP:
        return ExecuteSetOpNode(state, node);

    default:
        throw NotImplementedException("Unknown TcrExecNodeKind in GPU tree executor");
    }
}

bool CanLowerLogicalPlanToTcrExec(ClientContext &context, const LogicalOperator &root,
                                  std::string &fail_reason) {
    fail_reason.clear();
    shared_ptr<TcrExecNode> lowered = LowerNodeRecursive(context, root, fail_reason);
    return lowered != nullptr;
}

shared_ptr<TcrExecNode> LowerLogicalPlanToTcrExecTree(ClientContext &context,
                                                      const LogicalOperator &root,
                                                      std::string &fail_reason) {
    fail_reason.clear();
    return LowerNodeRecursive(context, root, fail_reason);
}

void ExecuteTcrExecTreeOnGpu(ExecutionContext &exec_ctx, const TcrExecNode &root,
                             const std::string &forced_variant, int32_t device_id,
                             ColumnDataCollection &out_collection, TcrExecutionStats &stats_out,
                             TqexClientContextState *hook_state) {
    stats_out = TcrExecutionStats();

    // Ensure all zero-LibTorch native physical variants are registered in KernelRegistry.
    KernelRegistry &registry = KernelRegistry::Instance();
    EnsureWave4KernelVariantsRegistered(registry);
    RegisterStringExprEngineVariants();

    PhysicalKernelDescriptor forced_desc;
    if (!forced_variant.empty()) {
        if (!registry.FindById(forced_variant, forced_desc)) {
            throw NotImplementedException("INELIGIBLE_FORCED_VARIANT: unknown variant '" +
                                          forced_variant + "'");
        }
    }

    // Verify libtqex_rocm_fast.so primitives and analytical symbols are ready.
    const TcrPrimitivesApiTable &prim_api = GetTcrPrimitivesApi();
    const NativeAnalyticalApiTable &ana_api = GetNativeAnalyticalApi();
    if (!prim_api.HasCorePrimitives() || !ana_api.HasAllNativeAnalyticalSymbols()) {
        throw NotImplementedException(
            "Zero-LibTorch GPU runtime (libtqex_rocm_fast.so) is unavailable");
    }

    TcrExecRuntimeState state(exec_ctx, device_id, forced_variant, stats_out, hook_state);
    TcrDeviceTable result_table = ExecuteTcrExecNode(state, root);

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
        // Select the highest-level analytical operator variant as primary telemetry.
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
    } else if (stats_out.storage_backend != StorageBackendKind::DUCKDB) {
        stats_out.primary_variant = "scan.compressed_fixed";
        stats_out.primary_operator_family = "point_select_fixed";
    } else {
        stats_out.primary_variant = "scan.tcr_filtered";
        stats_out.primary_operator_family = "tcr_filtered_scan";
    }

    stats_out.executed_on_gpu = true;
    DownloadTcrTableToCollection(exec_ctx.client, result_table, device_id, out_collection);
}

} // namespace tqex
} // namespace duckdb
