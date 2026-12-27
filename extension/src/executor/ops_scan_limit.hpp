// SPDX-License-Identifier: Apache-2.0
// Native GPU operators for:
//   - F11: Unsorted Scan + Filter + LIMIT [OFFSET] per-RG early-stop on multi-RG `.tzdb` tables
//   - F12: Filter + inline E3 expression sort key + Top-N / Order-By via
//          `tenzza_sort_multi_key_expr_filtered`
// Strict -std=c++11; ZERO static estimates (SC-19b); ZERO non-alias Try* decls (SC-19a).
#pragma once

#include "abi/column_bridge.hpp"
#include "executor/expr_eval.hpp"
#include "executor/fragment_executor.hpp"

namespace duckdb {
namespace tenzza {

// F11: Unsorted Scan + Filter + LIMIT [OFFSET] per-RG early-stop on multi-RG `.tzdb` tables.
bool ExecuteEarlyStopScanLimit(ExecRuntimeState &state, const ExecNode &limit_node,
                               DeviceTable &out_table, const PhysicalNodePlan *plan_opt = nullptr);

// F12 (tree-level): `TOP_N`/`ORDER_BY` over `PROJECTION`/`FILTER` with inline E3 sort-key expressions.
bool ExecuteFusedExprSortTopN(ExecRuntimeState &state, const ExecNode &node,
                              DeviceTable &out_table,
                              DeviceTable *fallback_child_table_out = nullptr,
                              bool *has_fallback_child_out = nullptr,
                              const PhysicalNodePlan *plan_opt = nullptr);

// F12 (table-level): `TOP_N`/`ORDER_BY` with inline E3 expression sort keys on an input `DeviceTable`.
bool ExecuteFusedExprSortOnTable(ExecRuntimeState &state, const ExecNode &node,
                                 const DeviceTable &input, DeviceTable &out_table,
                                 const PhysicalNodePlan *plan_opt = nullptr);

} // namespace tenzza
} // namespace duckdb
