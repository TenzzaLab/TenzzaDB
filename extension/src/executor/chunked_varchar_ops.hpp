// SPDX-License-Identifier: Apache-2.0
// Morsel/row-chunked Native GPU execution for large VARCHAR pipelines whose
// intermediate flat VARCHAR bytes could exceed 32-bit offset capacity (0xF0000000) or
// trigger GpuColumnStore VRAM evictions. Strict -std=c++11.
#pragma once

#include "abi/column_bridge.hpp"
#include "executor/expr_eval.hpp"
#include "executor/fragment_executor.hpp"

#include <vector>

namespace duckdb {
namespace tenzza {

// Table-level operator entrypoints defined in ops_agg.cpp / agg_sink.cpp.
DeviceTable ExecuteProjectionNodeWithInput(ExecRuntimeState &state, const ExecNode &node, DeviceTable input);
DeviceTable ExecuteAggregateNodeOnTable(ExecRuntimeState &state, const ExecNode &node, DeviceTable input);
DeviceTable ExecuteSortOrTopNNodeOnTable(ExecRuntimeState &state, const ExecNode &node, DeviceTable input);

// True iff `expr` contains a computed VARCHAR-returning subexpression referencing a column.
bool ExprHasComputedVarcharTransform(const Expression &expr, bool require_non_shrinking_or_nested,
                                     bool force_tier1_chunked = false);

// Proactively evaluates a fixed-width expression over large VARCHAR StoreRef tables in bounded chunks.
bool EvalChunkedFixedExprOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                               const Expression &expr, ExprLoweringSite site,
                               DeviceColumn &out_col);

// Overflow-recovery variant invoked after catching FlatVarcharOverflowException over >65K rows.
bool EvalChunkedFixedExprOnGpuFallback(ExecRuntimeState &state, const DeviceTable &input,
                                       const Expression &expr, ExprLoweringSite site,
                                       DeviceColumn &out_col);

// True iff an AGGREGATE node (+ peeled `proj_chain`) is eligible for chunked VARCHAR execution.
bool IsAggregateEligibleForChunkedVarchar(const ExecNode &agg_node,
                                          const std::vector<const ExecNode *> &proj_chain,
                                          bool require_non_shrinking_or_nested,
                                          bool force_tier1_chunked = false);

// Executes an AGGREGATE + `proj_chain` over `base_table` in bounded chunks with rolling partial merge.
bool ExecuteChunkedVarcharAggregateOnBase(ExecRuntimeState &state, const ExecNode &agg_node,
                                          const std::vector<const ExecNode *> &proj_chain,
                                          const DeviceTable &base_table, DeviceTable &out_table);

// Executes a TOP_N node + `proj_chain` over `base_table` in bounded row chunks.
bool ExecuteChunkedVarcharTopNOnBase(ExecRuntimeState &state, const ExecNode &topn_node,
                                     const std::vector<const ExecNode *> &proj_chain,
                                     const DeviceTable &base_table, DeviceTable &out_table);

// Queries live remaining VRAM headroom from the GPU MemoryArbitrator (kHeadroomUnknown when unavailable).
uint64_t QueryLiveArbitratorHeadroomBytes(int32_t device_id);

bool ExecutePartitionedChunkedTopNOverAgg(ExecRuntimeState &state, const ExecNode &topn_node,
                                          DeviceTable &out_table);

inline bool TryEvalChunkedFixedExprOnGpu(ExecRuntimeState &s, const DeviceTable &in, const Expression &e, ExprLoweringSite si, DeviceColumn &o) { return EvalChunkedFixedExprOnGpu(s, in, e, si, o); } // ZT-TEMP-ALIAS
inline bool TryEvalChunkedFixedExprOnGpuFallback(ExecRuntimeState &s, const DeviceTable &in, const Expression &e, ExprLoweringSite si, DeviceColumn &o) { return EvalChunkedFixedExprOnGpuFallback(s, in, e, si, o); } // ZT-TEMP-ALIAS
inline bool TryExecuteChunkedVarcharAggregateOnBase(ExecRuntimeState &s, const ExecNode &a, const std::vector<const ExecNode *> &pc, const DeviceTable &b, DeviceTable &o) { return ExecuteChunkedVarcharAggregateOnBase(s, a, pc, b, o); } // ZT-TEMP-ALIAS
inline bool TryExecuteChunkedVarcharTopNOnBase(ExecRuntimeState &s, const ExecNode &t, const std::vector<const ExecNode *> &pc, const DeviceTable &b, DeviceTable &o) { return ExecuteChunkedVarcharTopNOnBase(s, t, pc, b, o); } // ZT-TEMP-ALIAS
inline bool TryExecutePartitionedChunkedTopNOverAgg(ExecRuntimeState &s, const ExecNode &t, DeviceTable &o) { return ExecutePartitionedChunkedTopNOverAgg(s, t, o); } // ZT-TEMP-ALIAS

} // namespace tenzza
} // namespace duckdb
