// SPDX-License-Identifier: Apache-2.0
// Native GPU execution for whole-partition window DISTINCT aggregates:
// COUNT/SUM/AVG(DISTINCT x) OVER (PARTITION BY p...) on full-partition frames.
// Strict -std=c++11.
#pragma once

#include "abi/column_bridge.hpp"
#include "executor/expr_eval.hpp"

#include "duckdb/planner/expression/bound_window_expression.hpp"

namespace duckdb {
namespace tenzza {

// Executes a whole-partition DISTINCT window aggregate (`COUNT/SUM/AVG(DISTINCT x) OVER (...)`)
// on GPU by computing dense partition IDs, running the native GPU grouped DISTINCT aggregate,
// and gathering the per-partition result back to every row.
DeviceColumn ExecuteWholePartitionDistinctWindowOnGpu(ExecRuntimeState &state,
                                                      const DeviceTable &input,
                                                      const BoundWindowExpression &wexpr);

} // namespace tenzza
} // namespace duckdb
