// SPDX-License-Identifier: Apache-2.0
// Native GPU Extended Window Execution (F9):
//   - Bounded ROWS frames (PRECEDING / FOLLOWING / CURRENT ROW / UNBOUNDED / empty frames)
//   - Native GPU FIRST_VALUE / LAST_VALUE across numeric, float w/ NaN, DECIMAL, and VARCHAR
//     with exact DuckDB 1.3.0 peer-tie RANGE framing semantics
//   - Fused QUALIFY ROW_NUMBER() / RANK() / DENSE_RANK() <= K (or < K, = 1, K <= 0) Top-K
//     via `tenzza_window_qualify_topk` with zero wide-payload materialization
// Strict -std=c++11.
#pragma once

#include "abi/column_bridge.hpp"
#include "executor/expr_eval.hpp"
#include "executor/fragment_executor.hpp"
#include "tenzza_window_api.h"

namespace duckdb {
namespace tenzza {

void BindWindowAverageScale(const DeviceTable &work, const TenzzaWindowSpec &spec,
                            std::vector<TenzzaColumnView> &views);

// Executes a WINDOW node using `tenzza_window_eval_bounded` (bounded ROWS frames,
// FIRST_VALUE/LAST_VALUE, VARCHAR MIN/MAX) and `tenzza_window_eval` (unbounded/LAG/LEAD),
// supporting arbitrary mixes of bounded and unbounded window expressions in one LOGICAL_WINDOW.
DeviceTable ExecuteWindowExtNode(ExecRuntimeState &state, const ExecNode &node);

// F9 Fused QUALIFY Top-K: intercepts `FILTER -> WINDOW` when `filter_node.has_qualify_topk`
// (or a rank <= K with K <= 0 vacuous threshold) can execute directly via
// `tenzza_window_qualify_topk` without computing/materializing wide payloads for
// non-surviving rows. Returns false cleanly to fall back to standard ExecuteWindowNode + Filter
// when sibling window expressions require full-partition evaluation.
bool TryExecuteQualifyTopKFilter(ExecRuntimeState &state, const ExecNode &filter_node,
                                 DeviceTable &out_table);

} // namespace tenzza
} // namespace duckdb
