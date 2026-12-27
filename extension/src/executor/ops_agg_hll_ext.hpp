// SPDX-License-Identifier: Apache-2.0
// Native GPU execution for bit-exact DuckDB 1.3.0 HLL (APPROX_COUNT_DISTINCT),
// PRODUCT, ENTROPY, native create_sort_key ordered ARG_MIN/ARG_MAX, ordered
// ANY_VALUE/ARBITRARY/FIRST/LAST, ordered MODE / WITHIN GROUP, and non-DOUBLE
// multi-point QUANTILE_CONT (DECIMAL, DATE, TIMESTAMP, FLOAT, HUGEINT).
// Strict -std=c++11.
#pragma once

#include "abi/column_bridge.hpp"
#include "executor/fragment_executor.hpp"
#include "plan/gpu_capability_contract.hpp"
#include "planner/extended_op_classifiers.hpp"

#include "duckdb/common/types.hpp"
#include "duckdb/planner/expression.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace duckdb {
namespace tenzza {

bool IsNonDoubleMultiQuantileCont(const BoundAggregateExpression &ba);
bool IsZeroOnEmptyAggregate(const BoundAggregateExpression &ba);

// Allocates a `row_count`-row GPU column containing the empty-group default for `ba`.
DeviceColumn MakeEmptyAggDefaultColumnOnGpu(ExecRuntimeState &state,
                                            const BoundAggregateExpression &ba,
                                            uint64_t row_count);

bool IsHllExtAggregate(const BoundAggregateExpression &ba);

// Fast single-pass `tenzza_agg_eval_ext` path for pure native HLL/PRODUCT/ENTROPY
// aggregate nodes without grouping sets, custom DISTINCT, or >16 keys.
bool ExecuteFastNativeHllExtNode(ExecRuntimeState &state, const ExecNode &node,
                                 DeviceTable &out_table,
                                 DeviceTable *precomputed_input_or_null);

// Executes a single `IsHllExtAggregate` expression over compacted `input` grouped by
// 0-based `dense_gid` in `[0 .. total_groups - 1]` (or ungrouped when `is_ungrouped`).
DeviceColumn RunSingleHllExtAggOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                     const DeviceColumn &dense_gid, uint64_t total_groups,
                                     bool is_ungrouped, const BoundAggregateExpression &ba);

} // namespace tenzza
} // namespace duckdb
