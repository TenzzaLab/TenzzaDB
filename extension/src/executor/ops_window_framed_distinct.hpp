// SPDX-License-Identifier: Apache-2.0
// Native GPU execution for:
//   1. Framed / cumulative / sliding window DISTINCT & extended window aggregates
//      (ROWS / RANGE / GROUPS, FILTER, EXCLUDE {CURRENT ROW, GROUP, TIES}, arg ORDER BY,
//      O(N log N) zero-expansion cumulative DISTINCT COUNT/SUM/AVG, and general GPU
//      frame-expansion grouped execution for sliding/bounded DISTINCT & extended aggs).
//   2. Calendar-month/year RANGE BETWEEN INTERVAL windows (DATE / TIMESTAMP / TIMESTAMPTZ),
//      wide INT128 DECIMAL(19..38, s) bounded RANGE windows, and dynamic RANGE bounds.
// Strict -std=c++11.
#pragma once

#include "abi/column_bridge.hpp"
#include "executor/expr_eval.hpp"

#include "duckdb/planner/expression/bound_window_expression.hpp"

#include <string>

namespace duckdb {
namespace tenzza {

// Returns true iff `wexpr` is a bounded RANGE window requiring calendar-month/year
// INTERVAL arithmetic (DATE / TIMESTAMP / TIMESTAMPTZ), wide INT128 DECIMAL (>INT64_MAX)
// offsets, or dynamic per-row RANGE target expressions.
bool IsCalendarOrWideRangeWindow(const BoundWindowExpression &wexpr,
                                 std::string &fail_reason_out);

// Returns true iff `wexpr` is a framed / cumulative / sliding WINDOW_AGGREGATE using
// DISTINCT, argument ORDER BY, or an extended aggregate function (not already handled
// by whole-partition grouped execution).
bool IsFramedDistinctOrExtendedWindow(const BoundWindowExpression &wexpr,
                                      std::string &fail_reason_out);

// Returns true iff `wexpr` should execute through `ExecuteFramedWindowOnGpu`.
bool ShouldExecuteViaFramedWindowOnGpu(const BoundWindowExpression &wexpr,
                                       std::string &fail_reason_out);

// Executes framed / cumulative / sliding DISTINCT & extended window aggregates as well
// as calendar-month/year and wide-DECIMAL bounded RANGE windows 100% natively on GPU.
DeviceColumn ExecuteFramedWindowOnGpu(ExecRuntimeState &state,
                                      const DeviceTable &input,
                                      const BoundWindowExpression &wexpr);

} // namespace tenzza
} // namespace duckdb
