// SPDX-License-Identifier: Apache-2.0
// Native GPU execution for extended aggregates, mixed standard + extended aggregates,
// universal per-aggregate FILTER (WHERE ...), GROUPING SETS / ROLLUP / CUBE + GROUPING(...)
// bitmask materialization, and reusable multi-table GPU concatenation.
// Strict -std=c++11.
#pragma once

#include "abi/column_bridge.hpp"
#include "executor/expr_eval.hpp"
#include "executor/fragment_executor.hpp"

#include "duckdb/common/types.hpp"
#include "duckdb/common/vector.hpp"
#include "duckdb/planner/column_binding.hpp"

#include <cstdint>
#include <vector>

namespace duckdb {
namespace tenzza {

// Concatenates zero or more flat/ref GPU tables vertically on GPU VRAM without CPU round-trips.
DeviceTable ConcatDeviceTablesOnGpu(ExecRuntimeState &state,
                                    std::vector<DeviceTable> &tables,
                                    const vector<LogicalType> &output_types,
                                    const vector<ColumnBinding> &output_bindings);

// Executes LogicalAggregate nodes containing extended aggregate ops, mixed standard +
// extended aggregates with universal per-aggregate FILTER, and/or GROUPING SETS / ROLLUP / CUBE.
bool ExecuteExtendedOrGroupingSetsAggregate(ExecRuntimeState &state,
                                            const ExecNode &node,
                                            DeviceTable &out_table,
                                            DeviceTable *precomputed_input_or_null = nullptr,
                                            uint64_t measured_group_hint = 0ULL);

inline bool TryExecuteExtendedOrGroupingSetsAggregate(ExecRuntimeState &s, const ExecNode &n, DeviceTable &o, DeviceTable *in = nullptr) { return ExecuteExtendedOrGroupingSetsAggregate(s, n, o, in); } // ZT-TEMP-ALIAS

} // namespace tenzza
} // namespace duckdb
