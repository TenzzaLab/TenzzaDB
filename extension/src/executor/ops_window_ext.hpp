// SPDX-License-Identifier: Apache-2.0
// Native GPU Extended Window Execution (F9):
//   - Bounded ROWS frames, FIRST_VALUE / LAST_VALUE, and mixed bounded/unbounded windows
//   - Fused QUALIFY ROW_NUMBER() / RANK() / DENSE_RANK() <= K Top-K via `tenzza_window_qualify_topk`
// Strict -std=c++11; ZERO static estimates (SC-19b); ZERO non-alias Try* decls (SC-19a).
#pragma once

#include "abi/column_bridge.hpp"
#include "executor/expr_eval.hpp"
#include "executor/fragment_executor.hpp"
#include "tenzza_window_api.h"

namespace duckdb {
namespace tenzza {

void BindWindowAverageScale(const DeviceTable &work, const TenzzaWindowSpec &spec,
                            std::vector<TenzzaColumnView> &views);

DeviceTable ExecuteWindowExtNodeWithInput(ExecRuntimeState &state, const ExecNode &node, DeviceTable &input,
                                          const PhysicalNodePlan *plan_opt = nullptr, bool force_partitioned = false);
DeviceTable ExecuteWindowExtNode(ExecRuntimeState &state, const ExecNode &node,
                                 const PhysicalNodePlan *plan_opt = nullptr);

// F9 Fused QUALIFY Top-K: intercepts `FILTER -> WINDOW` without wide-payload materialization.
bool ExecuteQualifyTopKFilter(ExecRuntimeState &state, const ExecNode &filter_node, DeviceTable &out_table,
                              const PhysicalNodePlan *plan_opt = nullptr);
inline bool TryExecuteQualifyTopKFilter(ExecRuntimeState &s, const ExecNode &fn, DeviceTable &out) { return ExecuteQualifyTopKFilter(s, fn, out); } // ZT-TEMP-ALIAS

} // namespace tenzza
} // namespace duckdb
