// SPDX-License-Identifier: Apache-2.0
// GPU Resident `.tzdb` Column Store <-> TCR Execution Bridge & Exact GPU Temporal Evaluators.
// Strict -std=c++11; zero LibTorch; zero patches to third_party/duckdb.
#pragma once

#include "runtime/tcr_column_bridge.hpp"
#include "runtime/tcr_fragment_executor.hpp"

#include "duckdb/planner/expression/bound_function_expression.hpp"

namespace duckdb {
namespace tqex {

struct TcrExecRuntimeState;
struct TcrExecNode;

// Executes a `.tzdb`-backed SEQ_SCAN directly via the VRAM-resident GpuColumnStoreAPI,
// evaluating pushed table_filters on GPU first and sparsely materializing only surviving
// projected columns directly in VRAM. Returns false to fail closed to standard SEQ_SCAN.
bool TryExecuteTzdbGpuResidentScan(TcrExecRuntimeState &state, const TcrExecNode &node,
                                   TcrDeviceTable &out_table);

// Executes unfiltered single-VARCHAR-key GROUP BY k, COUNT(*) directly over VRAM-resident
// LOCAL_DICT segment weights in O(total_dict_entries). Returns false to fail closed.
bool TryExecuteGpuLocalDictGroupedCount(TcrExecRuntimeState &state, const TcrExecNode &node,
                                        TcrDeviceTable &out_table);

// Executes filtered resident LOCAL_DICT grouped aggregations directly in VRAM without
// materializing input VARCHAR payloads (supports low-card COUNT(*)/COUNT(DISTINCT),
// low-card derived hour(to_timestamp(...)) histogram, and high-card MIN/MAX/COUNT(i64)).
bool TryExecuteGpuFilteredResidentGroupedAgg(TcrExecRuntimeState &state, const TcrExecNode &node,
                                             TcrDeviceTable &out_table);

// Evaluates `to_timestamp(DOUBLE)` on GPU with exact finite/int64-range fail-closed guard.
bool TryEvaluateGpuToTimestampSec(TcrExecRuntimeState &state, const TcrDeviceColumn &sec_col,
                                  const LogicalType &return_type, TcrDeviceColumn &out_col);

// Evaluates `hour(TIMESTAMP | TIMESTAMP_TZ)` (and `date_part`/`extract('hour', ...)`) on GPU.
// For TIMESTAMP_TZ, probes DuckDB's active TimeZone across [min_ts, max_ts] and fails closed
// if any DST transition or non-finite timestamp is encountered.
bool TryEvaluateGpuExtractHour(TcrExecRuntimeState &state, const TcrDeviceColumn &ts_col,
                               const LogicalType &return_type, TcrDeviceColumn &out_col);

// Evaluates `date_diff(unit, start_ts, end_ts)` for TIMESTAMP / TIMESTAMP_TZ on GPU with exact
// DuckDB boundary-truncation semantics, non-finite -> NULL handling, and DST fail-closed guard.
bool TryEvaluateGpuDateDiff(TcrExecRuntimeState &state, const std::string &unit,
                            const TcrDeviceColumn &start_col, const TcrDeviceColumn &end_col,
                            const LogicalType &return_type, TcrDeviceColumn &out_col);

} // namespace tqex
} // namespace duckdb
