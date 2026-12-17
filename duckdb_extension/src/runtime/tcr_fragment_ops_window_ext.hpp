// SPDX-License-Identifier: Apache-2.0
// Zero-LibTorch GPU Extended Window Execution (F9):
//   - Bounded ROWS frames (PRECEDING / FOLLOWING / CURRENT ROW / UNBOUNDED / empty frames)
//   - Native GPU FIRST_VALUE / LAST_VALUE across numeric, float w/ NaN, DECIMAL, and VARCHAR
//     with exact DuckDB 1.3.0 peer-tie RANGE framing semantics
//   - Fused QUALIFY ROW_NUMBER() / RANK() / DENSE_RANK() <= K (or < K, = 1, K <= 0) Top-K
//     via `tqex_tcr_window_qualify_topk_v1` with zero wide-payload materialization
// Strict -std=c++11.
#pragma once

#include "runtime/tcr_column_bridge.hpp"
#include "runtime/tcr_expr_eval.hpp"
#include "runtime/tcr_fragment_executor.hpp"

namespace duckdb {
namespace tqex {

// Executes a WINDOW node using `tqex_tcr_window_eval_bounded_v1` (bounded ROWS frames,
// FIRST_VALUE/LAST_VALUE, VARCHAR MIN/MAX) and `tqex_tcr_window_eval_v1` (unbounded/LAG/LEAD),
// supporting arbitrary mixes of bounded and unbounded window expressions in one LOGICAL_WINDOW.
TcrDeviceTable ExecuteWindowExtNode(TcrExecRuntimeState &state, const TcrExecNode &node);

// F9 Fused QUALIFY Top-K: intercepts `FILTER -> WINDOW` when `filter_node.has_qualify_topk`
// (or a rank <= K with K <= 0 vacuous threshold) can execute directly via
// `tqex_tcr_window_qualify_topk_v1` without computing/materializing wide payloads for
// non-surviving rows. Returns false cleanly to fall back to standard ExecuteWindowNode + Filter
// when sibling window expressions require full-partition evaluation.
bool TryExecuteQualifyTopKFilter(TcrExecRuntimeState &state, const TcrExecNode &filter_node,
                                 TcrDeviceTable &out_table);

} // namespace tqex
} // namespace duckdb
