// SPDX-License-Identifier: Apache-2.0
// Morsel/row-chunked Zero-LibTorch GPU execution for large VARCHAR pipelines whose
// intermediate flat VARCHAR bytes could exceed 32-bit offset capacity (0xF0000000) or
// trigger GpuColumnStore VRAM evictions.
// Strict -std=c++11.
#pragma once

#include "runtime/tcr_column_bridge.hpp"
#include "runtime/tcr_expr_eval.hpp"
#include "runtime/tcr_fragment_executor.hpp"

#include <vector>

namespace duckdb {
namespace tqex {

// Table-level operator entrypoints defined in tcr_fragment_ops_a.cpp.
TcrDeviceTable ExecuteProjectionNodeWithInput(TcrExecRuntimeState &state, const TcrExecNode &node,
                                              TcrDeviceTable input);
TcrDeviceTable ExecuteAggregateNodeOnTable(TcrExecRuntimeState &state, const TcrExecNode &node,
                                           TcrDeviceTable input);
TcrDeviceTable ExecuteSortOrTopNNodeOnTable(TcrExecRuntimeState &state, const TcrExecNode &node,
                                        TcrDeviceTable input);

// Returns true iff `expr` contains a computed VARCHAR-returning subexpression (function, cast,
// case, or operator) referencing at least one column (and optionally requires a non-shrinking or
// nested transform when `require_non_shrinking_or_nested` is true).
bool ExprHasComputedVarcharTransform(const Expression &expr, bool require_non_shrinking_or_nested);

// Proactively evaluates a fixed-width expression (e.g., BOOL predicate or integer length) over
// a large table (>4M rows) containing a VARCHAR StoreRef column referenced by a computed VARCHAR
// subexpression in bounded 4M-row chunks (auto-halving on overflow).
bool TryEvalChunkedFixedExprOnGpu(TcrExecRuntimeState &state, const TcrDeviceTable &input,
                                  const Expression &expr, ExprLoweringSite site,
                                  TcrDeviceColumn &out_col);

// Fallback variant invoked after catching TcrFlatVarcharOverflowException on any fixed-width
// expression over >65K rows.
bool TryEvalChunkedFixedExprOnGpuFallback(TcrExecRuntimeState &state, const TcrDeviceTable &input,
                                          const Expression &expr, ExprLoweringSite site,
                                          TcrDeviceColumn &out_col);

// Returns true iff an AGGREGATE node (plus peeled `proj_chain`) has a decomposable aggregate set
// and a computed VARCHAR transform eligible for chunked execution.
bool IsAggregateEligibleForChunkedVarchar(const TcrExecNode &agg_node,
                                          const std::vector<const TcrExecNode *> &proj_chain,
                                          bool require_non_shrinking_or_nested);

// Executes an AGGREGATE (ungrouped or grouped) + `proj_chain` over `base_table` in bounded row
// chunks (<=4M rows, auto-halving on overflow) with rolling partial merge so peak temporary flat
// VARCHAR stays well under 1 GiB with zero store evictions.
bool TryExecuteChunkedVarcharAggregateOnBase(TcrExecRuntimeState &state,
                                             const TcrExecNode &agg_node,
                                             const std::vector<const TcrExecNode *> &proj_chain,
                                             const TcrDeviceTable &base_table,
                                             TcrDeviceTable &out_table);

// Executes a TOP_N node + `proj_chain` over `base_table` in bounded row chunks when sorting on
// or projecting large computed VARCHAR columns.
bool TryExecuteChunkedVarcharTopNOnBase(TcrExecRuntimeState &state, const TcrExecNode &topn_node,
                                        const std::vector<const TcrExecNode *> &proj_chain,
                                        const TcrDeviceTable &base_table,
                                        TcrDeviceTable &out_table);

} // namespace tqex
} // namespace duckdb
