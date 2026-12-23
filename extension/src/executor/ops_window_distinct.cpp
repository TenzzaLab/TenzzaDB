// SPDX-License-Identifier: Apache-2.0
// Native GPU execution for whole-partition window DISTINCT aggregates (with optional
// FILTER) and whole-partition extended window aggregates (STDDEV/VAR/MEDIAN/QUANTILE/
// MODE/BOOL_AND/BOOL_OR/BIT_*/FIRST/LAST/ANY_VALUE/ARBITRARY/STRING_AGG/LIST/
// APPROX_COUNT_DISTINCT/PRODUCT/ENTROPY/CORR/COVAR/ARG_MIN/ARG_MAX/FSUM/FAVG).
// Strict -std=c++11.

#include "executor/ops_window_distinct.hpp"

#include "executor/cancel_bridge.hpp"
#include "executor/composite_keys.hpp"
#include "executor/ops_agg_distinct_ext.hpp"
#include "executor/ops_agg_ext.hpp"
#include "executor/ops_agg_hll_ext.hpp"
#include "executor/ops_m4_general.hpp"
#include "planner/column_type.hpp"
#include "planner/fragment_pushdown.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/planner/bound_result_modifier.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"

#include <string>
#include <vector>

namespace duckdb {
namespace tenzza {

// Defined in fragment_executor.cpp.
void EnsureHostTableUploadedToGpu(ExecRuntimeState &state, DeviceTable &tbl);

namespace {

unique_ptr<BoundAggregateExpression> BuildWindowBoundAggregate(const BoundWindowExpression &wexpr) {
    vector<unique_ptr<Expression>> agg_children;
    agg_children.reserve(wexpr.children.size());
    for (size_t i = 0u; i < wexpr.children.size(); ++i) {
        agg_children.push_back(wexpr.children[i] ? wexpr.children[i]->Copy() : nullptr);
    }
    unique_ptr<Expression> filter = wexpr.filter_expr ? wexpr.filter_expr->Copy() : nullptr;
    unique_ptr<FunctionData> binfo = wexpr.bind_info ? wexpr.bind_info->Copy() : nullptr;
    const AggregateType atype =
        wexpr.distinct ? AggregateType::DISTINCT : AggregateType::NON_DISTINCT;
    unique_ptr<BoundAggregateExpression> ba = make_uniq<BoundAggregateExpression>(
        *wexpr.aggregate, std::move(agg_children), std::move(filter), std::move(binfo), atype);
    ba->return_type = wexpr.return_type;
    if (!wexpr.arg_orders.empty()) {
        unique_ptr<BoundOrderModifier> om = make_uniq<BoundOrderModifier>();
        om->orders.reserve(wexpr.arg_orders.size());
        for (size_t o = 0u; o < wexpr.arg_orders.size(); ++o) {
            const BoundOrderByNode &ob = wexpr.arg_orders[o];
            om->orders.push_back(
                BoundOrderByNode(ob.type, ob.null_order,
                                 ob.expression ? ob.expression->Copy() : nullptr));
        }
        ba->order_bys = std::move(om);
    } else if (!wexpr.orders.empty() &&
               !IsOrderInsensitiveAggName(StringUtil::Lower(wexpr.aggregate->name))) {
        unique_ptr<BoundOrderModifier> om = make_uniq<BoundOrderModifier>();
        om->orders.reserve(wexpr.orders.size());
        for (size_t o = 0u; o < wexpr.orders.size(); ++o) {
            const BoundOrderByNode &ob = wexpr.orders[o];
            om->orders.push_back(
                BoundOrderByNode(ob.type, ob.null_order,
                                 ob.expression ? ob.expression->Copy() : nullptr));
        }
        ba->order_bys = std::move(om);
    }
    return ba;
}

bool IsCoreNativeWindowAggName(const std::string &lname, size_t num_children) {
    return lname == "count_star" || (lname == "count" && num_children <= 1u) ||
           lname == "sum" || lname == "sum_no_overflow" || lname == "avg" ||
           lname == "min" || lname == "max";
}

} // namespace

bool IsWholePartitionAggViaGroupedExec(const BoundWindowExpression &wexpr,
                                       std::string &fail_reason_out) {
    if (wexpr.type != ExpressionType::WINDOW_AGGREGATE || !wexpr.aggregate) {
        return false;
    }
    if (wexpr.exclude_clause != WindowExcludeMode::NO_OTHER || wexpr.ignore_nulls) {
        return false;
    }
    const bool is_unbounded_full =
        (wexpr.start == WindowBoundary::UNBOUNDED_PRECEDING &&
         wexpr.end == WindowBoundary::UNBOUNDED_FOLLOWING &&
         wexpr.start_expr == nullptr && wexpr.end_expr == nullptr);
    const bool is_default_no_order =
        (wexpr.start == WindowBoundary::UNBOUNDED_PRECEDING &&
         wexpr.end == WindowBoundary::CURRENT_ROW_RANGE &&
         wexpr.start_expr == nullptr && wexpr.end_expr == nullptr && wexpr.orders.empty());
    if (!is_unbounded_full && !is_default_no_order) {
        return false;
    }

    const std::string lname = StringUtil::Lower(wexpr.aggregate->name);
    if (!wexpr.orders.empty()) {
        if (!is_unbounded_full) {
            return false;
        }
        if (!IsOrderInsensitiveAggName(lname) && !wexpr.arg_orders.empty()) {
            // Let framed window executor handle combined window ORDER BY + arg ORDER BY.
            return false;
        }
        for (size_t o = 0u; o < wexpr.orders.size(); ++o) {
            if (!wexpr.orders[o].expression ||
                !ResolveColumnType(wexpr.orders[o].expression->return_type).Supported()) {
                fail_reason_out = "unsupported ORDER BY expression type in whole-partition window";
                return false;
            }
        }
    }

    const bool needs_grouped_exec =
        wexpr.distinct || !wexpr.arg_orders.empty() ||
        !IsCoreNativeWindowAggName(lname, wexpr.children.size());
    if (!needs_grouped_exec) {
        return false;
    }

    for (size_t p = 0u; p < wexpr.partitions.size(); ++p) {
        if (!wexpr.partitions[p] ||
            !ResolveColumnType(wexpr.partitions[p]->return_type).Supported()) {
            fail_reason_out = "unsupported partition key type in whole-partition window aggregate";
            return false;
        }
    }

    unique_ptr<BoundAggregateExpression> ba = BuildWindowBoundAggregate(wexpr);
    ExtendedAggItemDesc cls;
    if (!TryClassifyExtendedAggregate(*ba, cls, true)) {
        fail_reason_out = cls.fail_reason;
        return false;
    }
    fail_reason_out.clear();
    return true;
}

DeviceColumn ExecuteWholePartitionDistinctWindowOnGpu(ExecRuntimeState &state,
                                                      const DeviceTable &input,
                                                      const BoundWindowExpression &wexpr) {
    CheckQueryCancelled(state.exec_ctx.client);
    if (!wexpr.aggregate) {
        throw InternalException("Whole-partition window expression missing bound aggregate");
    }

    if (input.row_count == 0ULL) {
        if (wexpr.return_type.IsNested()) {
            return MakeAllNullColumnOnGpu(wexpr.return_type, 0ULL, state.device_id);
        }
        TenzzaDType out_dt = TENZZA_DTYPE_I64;
        if (!TryMapLogicalTypeToBridgeDType(wexpr.return_type, out_dt)) {
            throw NotImplementedException("Unsupported whole-partition window return type: " +
                                          wexpr.return_type.ToString());
        }
        return AllocateDeviceColumn(wexpr.return_type, out_dt, 0ULL, 0ULL, true, state.device_id);
    }

    unique_ptr<BoundAggregateExpression> ba = BuildWindowBoundAggregate(wexpr);
    const bool zero_on_empty = IsZeroOnEmptyAggregate(*ba);
    const std::string lname = StringUtil::Lower(wexpr.aggregate->name);

    // Handle typed SQLNULL single-arg window aggregates cleanly without invoking agg kernels.
    if (wexpr.children.size() == 1u && wexpr.children[0] &&
        wexpr.children[0]->return_type.id() == LogicalTypeId::SQLNULL &&
        lname != "list" && lname != "array_agg" && lname != "list_agg") {
        state.RecordVariant("window.native_gpu", "native_window");
        return MakeEmptyAggDefaultColumnOnGpu(state, *ba, input.row_count);
    }

    // 1. Evaluate partition keys and assign 0-based dense partition IDs [0..num_parts-1].
    std::vector<DeviceColumn> part_cols;
    part_cols.reserve(wexpr.partitions.size());
    for (size_t p = 0u; p < wexpr.partitions.size(); ++p) {
        if (!wexpr.partitions[p]) {
            throw InternalException("Null partition key expression in whole-partition window");
        }
        CheckNonBinaryCollationOrThrow(*wexpr.partitions[p]);
        part_cols.push_back(EvaluateExprOnGpu(state, input, *wexpr.partitions[p],
                                              ExprLoweringSite::PROJECTION));
    }

    DeviceColumn dense_pid;
    std::vector<DeviceColumn> unused_unique_parts;
    uint64_t num_parts = 0ULL;
    if (!AssignDenseGroupIdsOnGpu(state, part_cols, input.row_count, dense_pid, unused_unique_parts,
                                  num_parts)) {
        throw NotImplementedException("Failed to assign GPU partition IDs for window aggregate");
    }

    // 2. Share original input table (preserving all ColumnBindings for children, FILTER, and
    //    arg ORDER BY) and append dense_pid at the end under a synthetic table index.
    idx_t synth_tbl = 2000000ULL;
    for (size_t i = 0u; i < input.bindings.size(); ++i) {
        if (input.bindings[i].table_index >= synth_tbl) {
            synth_tbl = input.bindings[i].table_index + 1ULL;
        }
    }
    synth_tbl += 23ULL;

    DeviceTable agg_in = ShareTable(input);
    ExecNode agg_node;
    agg_node.kind = ExecNodeKind::AGGREGATE;
    agg_node.has_extended_aggs = true;
    agg_node.has_grouping_sets = false;
    agg_node.has_agg_filters = (wexpr.filter_expr != nullptr);
    agg_node.group_index = synth_tbl + 1ULL;
    agg_node.aggregate_index = synth_tbl + 2ULL;
    agg_node.has_estimated_cardinality = true;
    agg_node.estimated_cardinality = num_parts;

    const bool ungrouped = (num_parts == 1ULL);
    if (!ungrouped) {
        agg_in.columns.push_back(ShareColumn(dense_pid));
        agg_in.bindings.push_back(ColumnBinding(synth_tbl, 0));
        agg_node.groups.push_back(
            make_uniq<BoundColumnRefExpression>(LogicalType::BIGINT, ColumnBinding(synth_tbl, 0)));
        agg_node.output_types.push_back(LogicalType::BIGINT);
        agg_node.output_bindings.push_back(ColumnBinding(agg_node.group_index, 0));
    }

    // Support composite row/struct COUNT(DISTINCT (a, b)) OVER (...) by pre-encoding to U64 key.
    if (lname == "count" && wexpr.distinct && wexpr.children.size() == 1u && wexpr.children[0]) {
        DeviceColumn comp_vcol;
        if (TryEvalCompositeDistinctArgOnGpu(state, input, *wexpr.children[0], comp_vcol)) {
            const idx_t comp_slot = 1ULL;
            const LogicalType comp_ltype = comp_vcol.logical_type;
            agg_in.columns.push_back(std::move(comp_vcol));
            agg_in.bindings.push_back(ColumnBinding(synth_tbl, comp_slot));
            ba->children[0] = make_uniq<BoundColumnRefExpression>(
                comp_ltype, ColumnBinding(synth_tbl, comp_slot));
        }
    }

    ExtendedAggItemDesc cls;
    if (!TryClassifyExtendedAggregate(*ba, cls, true)) {
        throw NotImplementedException("Unsupported whole-partition window aggregate: " +
                                      cls.fail_reason);
    }
    ExecExtendedAggSpec espec;
    espec.agg_op = cls.agg_op;
    espec.is_extended_op = true;
    espec.is_distinct = cls.is_distinct;
    espec.is_first_any_value = cls.is_first_any_value;
    espec.has_filter = cls.has_filter;
    espec.has_order_arg = cls.has_order_arg;
    espec.is_quantile = cls.is_quantile;
    espec.order_col_is_non_binary_collation = cls.order_col_is_non_binary_collation;
    espec.order_col_idx = cls.ext_spec.order_col_idx;
    espec.quantile_q = cls.quantile_q;
    espec.quantile_desc = cls.quantile_desc;
    espec.ext_spec = cls.ext_spec;
    espec.is_m4_general_agg = cls.is_m4_general_agg;
    espec.string_agg_sep = cls.string_agg_sep;
    espec.string_agg_sep_is_null = cls.string_agg_sep_is_null;
    espec.preserve_null_elements = cls.preserve_null_elements;
    espec.multi_quantiles = cls.multi_quantiles;
    espec.multi_quantile_desc = cls.multi_quantile_desc;

    agg_node.extended_agg_specs.push_back(espec);
    agg_node.expressions.push_back(std::move(ba));
    agg_node.output_types.push_back(wexpr.return_type);
    agg_node.output_bindings.push_back(ColumnBinding(agg_node.aggregate_index, 0));

    DeviceTable agg_out;
    if (!TryExecuteCustomDistinctAggregateNode(state, agg_node, agg_out, &agg_in)) {
        if (NodeHasM4GeneralAggregates(agg_node)) {
            agg_out = ExecuteM4GeneralAggregateNode(state, agg_node, &agg_in);
        } else if (!TryExecuteExtendedOrGroupingSetsAggregate(state, agg_node, agg_out, &agg_in)) {
            throw NotImplementedException("GPU whole-partition window aggregate execution failed");
        }
    }
    EnsureHostTableUploadedToGpu(state, agg_out);

    state.RecordVariant("window.native_gpu", "native_window");

    // 3. Broadcast per-partition result back to every input row on GPU.
    if (ungrouped) {
        if (agg_out.row_count != 1ULL || agg_out.columns.empty()) {
            return MakeAllNullColumnOnGpu(wexpr.return_type, input.row_count, state.device_id);
        }
        DeviceColumn one = std::move(agg_out.columns[0]);
        if (one.logical_type != wexpr.return_type) {
            one = CastColumnOnGpu(state, one, wexpr.return_type);
        }
        if (input.row_count == 1ULL) {
            return one;
        }
        if (!one.IsNativeNested() && (one.IsStoreRef() || one.IsTransientDict())) {
            EnsureFlatOnGpu(one, state.device_id);
        }
        DeviceColumn zeros = MakeConstantColumnOnGpu(Value::INTEGER(0), LogicalType::INTEGER,
                                                     input.row_count, state.device_id);
        return GatherColumn(one, zeros.data.As<int32_t>(), input.row_count, false, state.device_id);
    }

    if (agg_out.columns.size() < 2u) {
        throw InternalException("Grouped whole-partition window aggregate returned invalid schema");
    }
    DeviceColumn aligned = AlignColumnByDenseGroupIdOnGpu(
        state, agg_out.columns[0], agg_out.columns[1], num_parts, wexpr.return_type,
        zero_on_empty);
    if (!aligned.IsNativeNested() && (aligned.IsStoreRef() || aligned.IsTransientDict())) {
        EnsureFlatOnGpu(aligned, state.device_id);
    }
    DeviceColumn pid_i32 = CastColumnOnGpu(state, dense_pid, LogicalType::INTEGER);
    EnsureFlatOnGpu(pid_i32, state.device_id);
    return GatherColumn(aligned, pid_i32.data.As<int32_t>(), input.row_count, false,
                        state.device_id);
}

} // namespace tenzza
} // namespace duckdb
