// SPDX-License-Identifier: Apache-2.0
// Window quantile and DISTINCT changes are licensed under LicenseRef-MITNAR-1.0.
// Native GPU execution for whole-partition window DISTINCT aggregates (with optional
// FILTER) and whole-partition extended window aggregates.
// Strict -std=c++11; ZERO SC-08 violations.

#include "executor/ops_window_distinct.hpp"
#include "executor/ops_window_frame_bounds.hpp"

#include "executor/cancel_bridge.hpp"
#include "executor/composite_keys.hpp"
#include "executor/gpu_micro_ops.hpp"
#include "executor/ops_agg_distinct_ext.hpp"
#include "executor/ops_agg_ext.hpp"
#include "executor/ops_agg_hll_ext.hpp"
#include "executor/ops_m4_general.hpp"
#include "planner/extended_op_classifiers.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"

#include <vector>

namespace duckdb {
namespace tenzza {

using namespace gpu_micro;

void EnsureHostTableUploadedToGpu(ExecRuntimeState &state, DeviceTable &tbl);

DeviceColumn ExecuteWholePartitionDistinctWindowOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                                      const BoundWindowExpression &wexpr) {
    CheckQueryCancelled(state.exec_ctx.client);
    if (!wexpr.aggregate) throw InternalException("Whole-partition window expression missing bound aggregate");
    if (input.row_count == 0ULL) return MakeEmptyColumn(wexpr.return_type, state.device_id, true);

    auto ba = BuildWholePartBoundAgg(wexpr);
    const bool zero_on_empty = IsZeroOnEmptyAggregate(*ba);
    if (IsWholePartNullArgEmptyDefault(wexpr)) {
        state.RecordVariant("window.native_gpu", "native_window");
        return MakeEmptyAggDefaultColumnOnGpu(state, *ba, input.row_count);
    }

    std::vector<DeviceColumn> part_cols; part_cols.reserve(wexpr.partitions.size());
    for (size_t p = 0u; p < wexpr.partitions.size(); ++p) {
        if (!wexpr.partitions[p]) throw InternalException("Null partition key expression in whole-partition window");
        CheckNonBinaryCollationOrThrow(*wexpr.partitions[p]);
        part_cols.push_back(EvaluateExprOnGpu(state, input, *wexpr.partitions[p], ExprLoweringSite::PROJECTION));
    }
    DeviceColumn dense_pid; std::vector<DeviceColumn> unused_u; uint64_t num_parts = 0ULL;
    if (!AssignDenseGroupIdsOnGpu(state, part_cols, input.row_count, dense_pid, unused_u, num_parts))
        throw NotImplementedException("Failed to assign GPU partition IDs for window aggregate");

    const idx_t synth_tbl = PickNextSyntheticTableIndex(input.bindings, 2000000ULL, 23ULL);
    DeviceTable agg_in = ShareTable(input);
    const bool ungrouped = (num_parts == 1ULL);
    if (!ungrouped) {
        agg_in.columns.push_back(ShareColumn(dense_pid)); agg_in.bindings.push_back(ColumnBinding(synth_tbl, 0));
    }
    if (IsWholePartCountDistinctSingleArg(wexpr)) {
        DeviceColumn comp_vcol;
        if (EvalCompositeDistinctArgOnGpu(state, input, *wexpr.children[0], comp_vcol)) {
            const LogicalType clt = comp_vcol.logical_type;
            agg_in.columns.push_back(std::move(comp_vcol)); agg_in.bindings.push_back(ColumnBinding(synth_tbl, 1ULL));
            ba->children[0] = make_uniq<BoundColumnRefExpression>(clt, ColumnBinding(synth_tbl, 1ULL));
        }
    }
    ExecNode agg_node;
    BuildWindowGroupedAggExecNode(std::move(ba), wexpr.return_type, synth_tbl, num_parts, ungrouped, "Unsupported whole-partition window aggregate: ", agg_node);

    // Constant partition quantiles use aggregate selection, with input
    // gathered in the window's order. Broadcast using original partition IDs.
    if (!wexpr.orders.empty()) {
        auto slots = WholePartitionOrderSlots(agg_node, input.bindings);
        if (!slots.empty()) {
            if (!ungrouped) slots.insert(input.columns.size());
            EnsureFlatOnGpu(dense_pid, state.device_id);
            std::vector<DeviceColumn> raw, keys;
            auto perm = ComputeWindowPermutation(state, input, wexpr, dense_pid, raw, keys);
            for (size_t i : slots)
                agg_in.columns[i] = GatherColumn(agg_in.columns[i], perm.data.As<int32_t>(), input.row_count, false, state.device_id);
        }
    }

    DeviceTable agg_out;
    if (!ExecuteCustomDistinctAggregateNode(state, agg_node, agg_out, &agg_in, DistinctAggSemantics::Window)) {
        if (NodeHasM4GeneralAggregates(agg_node)) agg_out = ExecuteM4GeneralAggregateNode(state, agg_node, &agg_in);
        else if (!ExecuteExtendedOrGroupingSetsAggregate(state, agg_node, agg_out, &agg_in))
            throw NotImplementedException("GPU whole-partition window aggregate execution failed");
    }
    EnsureHostTableUploadedToGpu(state, agg_out);
    state.RecordVariant("window.native_gpu", "native_window");

    if (ungrouped) {
        if (agg_out.row_count != 1ULL || agg_out.columns.empty())
            return MakeAllNullColumnOnGpu(wexpr.return_type, input.row_count, state.device_id);
        DeviceColumn one = std::move(agg_out.columns[0]);
        if (one.logical_type != wexpr.return_type) one = CastColumnOnGpu(state, one, wexpr.return_type);
        if (input.row_count == 1ULL) return one;
        EnsureFlatNonNested(one, state.device_id);
        return BroadcastGroupCol(state, one, dense_pid, input.row_count, true);
    }
    if (agg_out.columns.size() < 2u) throw InternalException("Grouped whole-partition window aggregate returned invalid schema");
    DeviceColumn aligned = AlignColumnByDenseGroupIdOnGpu(state, agg_out.columns[0], agg_out.columns[1], num_parts, wexpr.return_type, zero_on_empty);
    EnsureFlatNonNested(aligned, state.device_id);
    return BroadcastGroupCol(state, aligned, dense_pid, input.row_count, false);
}

} // namespace tenzza
} // namespace duckdb
