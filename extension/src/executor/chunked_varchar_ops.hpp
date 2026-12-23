// SPDX-License-Identifier: Apache-2.0
// Morsel/row-chunked Native GPU execution for large VARCHAR pipelines whose
// intermediate flat VARCHAR bytes could exceed 32-bit offset capacity (0xF0000000) or
// trigger GpuColumnStore VRAM evictions.
// Strict -std=c++11.
#pragma once

#include "abi/column_bridge.hpp"
#include "executor/expr_eval.hpp"
#include "executor/fragment_executor.hpp"

#include <vector>

namespace duckdb {
namespace tenzza {

// Table-level operator entrypoints defined in ops_agg.cpp.
DeviceTable ExecuteProjectionNodeWithInput(ExecRuntimeState &state, const ExecNode &node,
                                              DeviceTable input);
DeviceTable ExecuteAggregateNodeOnTable(ExecRuntimeState &state, const ExecNode &node,
                                           DeviceTable input);
DeviceTable ExecuteSortOrTopNNodeOnTable(ExecRuntimeState &state, const ExecNode &node,
                                        DeviceTable input);

// Returns true iff `expr` contains a computed VARCHAR-returning subexpression (function, cast,
// case, or operator) referencing at least one column (and optionally requires a non-shrinking or
// nested transform when `require_non_shrinking_or_nested` is true).
bool ExprHasComputedVarcharTransform(const Expression &expr, bool require_non_shrinking_or_nested,
                                     bool disable_specializations = false);

// Proactively evaluates a fixed-width expression (e.g., BOOL predicate or integer length) over
// a large table (>4M rows) containing a VARCHAR StoreRef column referenced by a computed VARCHAR
// subexpression in bounded 4M-row chunks (auto-halving on overflow).
bool TryEvalChunkedFixedExprOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                  const Expression &expr, ExprLoweringSite site,
                                  DeviceColumn &out_col);

// Fallback variant invoked after catching FlatVarcharOverflowException on any fixed-width
// expression over >65K rows.
bool TryEvalChunkedFixedExprOnGpuFallback(ExecRuntimeState &state, const DeviceTable &input,
                                          const Expression &expr, ExprLoweringSite site,
                                          DeviceColumn &out_col);

// Returns true iff an AGGREGATE node (plus peeled `proj_chain`) has a decomposable aggregate set
// and a computed VARCHAR transform (or any VARCHAR input under DS=1) eligible for chunked execution.
bool IsAggregateEligibleForChunkedVarchar(const ExecNode &agg_node,
                                          const std::vector<const ExecNode *> &proj_chain,
                                          bool require_non_shrinking_or_nested,
                                          bool disable_specializations = false);

// Executes an AGGREGATE (ungrouped or grouped) + `proj_chain` over `base_table` in bounded row
// chunks (<=4M rows, auto-halving on overflow) with rolling partial merge so peak temporary flat
// VARCHAR stays well under 1 GiB with zero store evictions.
bool TryExecuteChunkedVarcharAggregateOnBase(ExecRuntimeState &state,
                                             const ExecNode &agg_node,
                                             const std::vector<const ExecNode *> &proj_chain,
                                             const DeviceTable &base_table,
                                             DeviceTable &out_table);

// Executes a TOP_N node + `proj_chain` over `base_table` in bounded row chunks when sorting on
// or projecting large computed VARCHAR columns.
bool TryExecuteChunkedVarcharTopNOnBase(ExecRuntimeState &state, const ExecNode &topn_node,
                                        const std::vector<const ExecNode *> &proj_chain,
                                        const DeviceTable &base_table,
                                        DeviceTable &out_table);

// Queries live remaining VRAM headroom from the GPU MemoryArbitrator (0 when unavailable).
uint64_t QueryLiveArbitratorHeadroomBytes(int32_t device_id);

bool TryExecutePartitionedChunkedTopNOverAgg(ExecRuntimeState &state, const ExecNode &topn_node,
                                             DeviceTable &out_table);

} // namespace tenzza
} // namespace duckdb
