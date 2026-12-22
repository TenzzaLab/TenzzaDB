// SPDX-License-Identifier: Apache-2.0
// Native GPU execution for whole-partition window DISTINCT aggregates:
// COUNT/SUM/AVG(DISTINCT x) OVER (PARTITION BY p...) on full-partition frames.
// Strict -std=c++11.

#include "executor/ops_window_distinct.hpp"

#include "executor/cancel_bridge.hpp"
#include "executor/composite_keys.hpp"
#include "executor/ops_agg_distinct_ext.hpp"
#include "executor/ops_agg_ext.hpp"
#include "planner/fragment_pushdown.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"

#include <string>
#include <vector>

namespace duckdb {
namespace tenzza {

// Defined in fragment_executor.cpp.
void EnsureHostTableUploadedToGpu(ExecRuntimeState &state, DeviceTable &tbl);

DeviceColumn ExecuteWholePartitionDistinctWindowOnGpu(ExecRuntimeState &state,
                                                      const DeviceTable &input,
                                                      const BoundWindowExpression &wexpr) {
    CheckQueryCancelled(state.exec_ctx.client);
    if (!wexpr.aggregate) {
        throw InternalException("DISTINCT window expression missing bound aggregate function");
    }
    const std::string lname = StringUtil::Lower(wexpr.aggregate->name);

    if (input.row_count == 0ULL) {
        TenzzaDType out_dt = TENZZA_DTYPE_I64;
        if (!TryMapLogicalTypeToBridgeDType(wexpr.return_type, out_dt)) {
            throw NotImplementedException("Unsupported DISTINCT window return type: " +
                                          wexpr.return_type.ToString());
        }
        return AllocateDeviceColumn(wexpr.return_type, out_dt, 0ULL, 0ULL, true, state.device_id);
    }

    if (wexpr.children.empty() || !wexpr.children[0]) {
        throw InternalException("DISTINCT window aggregate missing required input expression");
    }

    // Handle typed SQLNULL child cleanly without invoking aggregate kernels.
    if (wexpr.children[0]->return_type.id() == LogicalTypeId::SQLNULL) {
        state.RecordVariant("window.native_gpu", "native_window");
        if (lname == "count") {
            return MakeConstantColumnOnGpu(Value::BIGINT(0LL), wexpr.return_type, input.row_count,
                                           state.device_id);
        }
        return MakeAllNullColumnOnGpu(wexpr.return_type, input.row_count, state.device_id);
    }

    // 1. Evaluate partition keys and assign 0-based dense partition IDs [0..num_parts-1].
    std::vector<DeviceColumn> part_cols;
    part_cols.reserve(wexpr.partitions.size());
    for (size_t p = 0u; p < wexpr.partitions.size(); ++p) {
        if (!wexpr.partitions[p]) {
            throw InternalException("Null partition key expression in DISTINCT window");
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
        throw NotImplementedException("Failed to assign GPU partition IDs for DISTINCT window");
    }

    // 2. Evaluate value column (supporting composite row/struct COUNT(DISTINCT (a, b))).
    CheckNonBinaryCollationOrThrow(*wexpr.children[0]);
    DeviceColumn vcol;
    if (lname == "count" &&
        TryEvalCompositeDistinctArgOnGpu(state, input, *wexpr.children[0], vcol)) {
        // Composite tuple encoded to a single U64/BIGINT key on GPU.
    } else {
        vcol = EvaluateExprOnGpu(state, input, *wexpr.children[0], ExprLoweringSite::AGG_INPUT);
    }

    // 3. Build a 2-column synthetic table (dense_pid, vcol) and run native GPU DISTINCT agg.
    idx_t synth_tbl = 2000000ULL;
    for (size_t i = 0u; i < input.bindings.size(); ++i) {
        if (input.bindings[i].table_index >= synth_tbl) {
            synth_tbl = input.bindings[i].table_index + 1ULL;
        }
    }
    synth_tbl += 23ULL;

    DeviceTable agg_in;
    agg_in.row_count = input.row_count;
    agg_in.device_id = state.device_id;

    ExecNode agg_node;
    agg_node.kind = ExecNodeKind::AGGREGATE;
    agg_node.has_extended_aggs = true;
    agg_node.has_grouping_sets = false;
    agg_node.has_agg_filters = false;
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

    const idx_t val_slot = static_cast<idx_t>(agg_in.columns.size());
    const LogicalType val_ltype = vcol.logical_type;
    agg_in.columns.push_back(std::move(vcol));
    agg_in.bindings.push_back(ColumnBinding(synth_tbl, val_slot));

    vector<unique_ptr<Expression>> agg_children;
    agg_children.push_back(
        make_uniq<BoundColumnRefExpression>(val_ltype, ColumnBinding(synth_tbl, val_slot)));
    unique_ptr<FunctionData> binfo = wexpr.bind_info ? wexpr.bind_info->Copy() : nullptr;
    unique_ptr<BoundAggregateExpression> ba = make_uniq<BoundAggregateExpression>(
        *wexpr.aggregate, std::move(agg_children), nullptr, std::move(binfo),
        AggregateType::DISTINCT);
    ba->return_type = wexpr.return_type;

    ExtendedAggItemDesc cls;
    if (!TryClassifyExtendedAggregate(*ba, cls, true)) {
        throw NotImplementedException("Unsupported DISTINCT window aggregate: " + cls.fail_reason);
    }
    ExecExtendedAggSpec espec;
    espec.agg_op = cls.agg_op;
    espec.is_extended_op = true;
    espec.is_distinct = true;
    espec.ext_spec = cls.ext_spec;

    agg_node.extended_agg_specs.push_back(espec);
    agg_node.expressions.push_back(std::move(ba));
    agg_node.output_types.push_back(wexpr.return_type);
    agg_node.output_bindings.push_back(ColumnBinding(agg_node.aggregate_index, 0));

    DeviceTable agg_out;
    if (!TryExecuteExtendedOrGroupingSetsAggregate(state, agg_node, agg_out, &agg_in)) {
        throw NotImplementedException("GPU DISTINCT window aggregate execution failed");
    }
    EnsureHostTableUploadedToGpu(state, agg_out);

    state.RecordVariant("window.native_gpu", "native_window");

    // 4. Broadcast per-partition result back to every input row on GPU.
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
        throw InternalException("Grouped DISTINCT window aggregate returned invalid schema");
    }
    DeviceColumn aligned = AlignColumnByDenseGroupIdOnGpu(
        state, agg_out.columns[0], agg_out.columns[1], num_parts, wexpr.return_type,
        /*fill_zero_if_missing=*/(lname == "count"));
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
