// SPDX-License-Identifier: Apache-2.0
// Zero-LibTorch GPU execution for extended aggregates,
// mixed standard + extended aggregates, universal per-aggregate FILTER (WHERE ...),
// GROUPING SETS / ROLLUP / CUBE + GROUPING(...) bitmask materialization, and
// reusable multi-table GPU concatenation.
// Strict -std=c++11.
#pragma once

#include "runtime/tcr_column_bridge.hpp"
#include "runtime/tcr_expr_eval.hpp"
#include "runtime/tcr_fragment_executor.hpp"

#include "duckdb/common/types.hpp"
#include "duckdb/common/vector.hpp"
#include "duckdb/planner/column_binding.hpp"

#include <vector>

namespace duckdb {
namespace tqex {

// Concatenates zero or more flat/ref GPU tables vertically on GPU VRAM without CPU round-trips.
// Supports arbitrary column counts and all TCR dtypes (fixed, I128, VARCHAR, nullable).
TcrDeviceTable ConcatTcrTablesOnGpu(TcrExecRuntimeState &state,
                                    std::vector<TcrDeviceTable> &tables,
                                    const vector<LogicalType> &output_types,
                                    const vector<ColumnBinding> &output_bindings);

// Executes LogicalAggregate nodes containing extended aggregate ops,
// mixed standard + extended aggregates with universal per-aggregate FILTER, and/or
// GROUPING SETS / ROLLUP / CUBE / GROUPING(...).
// A plain aggregate can opt into shared integer reduction before child execution.
// A declined aggregate leaves its supplied child untouched. Once consumed,
// any failure propagates to the caller without evaluating the child again.
bool TryExecuteExtendedOrGroupingSetsAggregate(TcrExecRuntimeState &state,
                                               const TcrExecNode &node,
                                               TcrDeviceTable &out_table,
                                               TcrDeviceTable *precomputed_input_or_null = nullptr);

} // namespace tqex
} // namespace duckdb
