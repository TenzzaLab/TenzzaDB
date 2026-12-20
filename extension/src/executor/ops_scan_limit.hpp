// SPDX-License-Identifier: Apache-2.0
// Native GPU operators for:
//   - F11: Unsorted Scan + Filter + LIMIT [OFFSET] per-RG early-stop on multi-RG `.tzdb` tables
//   - F12: Filter + inline E3 expression sort key + Top-N / Order-By via
//          `tenzza_sort_multi_key_expr_filtered`
// Strict -std=c++11.
#pragma once

#include "abi/column_bridge.hpp"
#include "executor/expr_eval.hpp"
#include "executor/fragment_executor.hpp"

namespace duckdb {
namespace tenzza {

// F11: Matches `LIMIT [OFFSET] -> [PROJECTION*] -> [FILTER*] -> SEQ_SCAN(.tzdb)` with NO ORDER BY.
// Reads `.tzdb` row groups incrementally in small batches (skipping ZoneMap-pruned RGs), evaluates
// filters and projections on GPU per batch, and stops immediately once `accumulated >= limit + offset`.
// Updates `tenzza_storage_stats()` (`rg_loaded`, `rg_pruned`, `storage_backend`, `io_transport`).
// Returns false cleanly to fall back to standard `ExecuteLimitNode` when ineligible.
bool TryExecuteEarlyStopScanLimit(ExecRuntimeState &state, const ExecNode &limit_node,
                                  DeviceTable &out_table);

// F12 (tree-level): Matches `TOP_N` or `ORDER_BY` over a `PROJECTION` computing E3 sort-key
// expression(s) over an optional filtered child, lowering sort keys straight into
// `tenzza_sort_multi_key_expr_filtered` and materializing output columns ONLY for winning rows.
// If runtime evaluation hits `TENZZA_SORT_ERR_UNSUPPORTED` (e.g., checked arithmetic overflow),
// returns false and optionally populates `fallback_child_table_out` so the caller executes
// standard `ExecuteSortOrTopNOnTable` without scanning twice.
bool TryExecuteFusedExprSortTopN(ExecRuntimeState &state, const ExecNode &node,
                                 DeviceTable &out_table,
                                 DeviceTable *fallback_child_table_out = nullptr,
                                 bool *has_fallback_child_out = nullptr);

// F12 (table-level): Directly executes `TOP_N` or `ORDER_BY` with inline E3 expression sort keys
// over an already-evaluated (possibly filter-masked) `DeviceTable` via
// `tenzza_sort_multi_key_expr_filtered`. Returns false cleanly on `TENZZA_SORT_ERR_UNSUPPORTED`
// or when no sort key is a non-trivial E3 expression.
bool TryExecuteFusedExprSortOnTable(ExecRuntimeState &state, const ExecNode &node,
                                    const DeviceTable &input, DeviceTable &out_table);

} // namespace tenzza
} // namespace duckdb
