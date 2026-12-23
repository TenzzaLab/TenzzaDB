// SPDX-License-Identifier: Apache-2.0
// Native GPU execution for whole-partition window DISTINCT aggregates (with optional
// FILTER) and whole-partition extended window aggregates (STDDEV/VAR/MEDIAN/QUANTILE/
// MODE/BOOL_AND/BOOL_OR/BIT_*/FIRST/LAST/ANY_VALUE/ARBITRARY/STRING_AGG/LIST/
// APPROX_COUNT_DISTINCT/PRODUCT/ENTROPY/CORR/COVAR/ARG_MIN/ARG_MAX/FSUM/FAVG).
// Strict -std=c++11.
#pragma once

#include "abi/column_bridge.hpp"
#include "executor/expr_eval.hpp"

#include "duckdb/planner/expression/bound_window_expression.hpp"

#include <string>

namespace duckdb {
namespace tenzza {

// Returns true iff `wexpr` is a whole-partition WINDOW_AGGREGATE (no bounded/sliding frame,
// no EXCLUDE, no IGNORE NULLS, and no ORDER BY except when frame is UNBOUNDED..UNBOUNDED
// on an order-insensitive aggregate) that should execute via dense partition IDs + native
// GPU grouped aggregation + per-row gather.
bool IsWholePartitionAggViaGroupedExec(const BoundWindowExpression &wexpr,
                                       std::string &fail_reason_out);

// Executes a whole-partition DISTINCT or extended window aggregate on GPU by assigning
// dense partition IDs, running the native GPU grouped aggregate (supporting FILTER,
// DISTINCT, arg ORDER BY, and nested return types), and gathering per-partition results
// back to every input row.
DeviceColumn ExecuteWholePartitionDistinctWindowOnGpu(ExecRuntimeState &state,
                                                      const DeviceTable &input,
                                                      const BoundWindowExpression &wexpr);

} // namespace tenzza
} // namespace duckdb
