// SPDX-License-Identifier: Apache-2.0
// Zero-LibTorch GPU operators for:
//   - F11: Unsorted Scan + Filter + LIMIT [OFFSET] per-RG early-stop on multi-RG `.tzdb` tables
//   - F12: Filter + inline E3 expression sort key + Top-N / Order-By via
//          `tqex_sort_v2_multi_key_expr_filtered_v1`
// Strict -std=c++11.
#pragma once

#include "runtime/tcr_column_bridge.hpp"
#include "runtime/tcr_expr_eval.hpp"
#include "runtime/tcr_fragment_executor.hpp"

namespace duckdb {
namespace tqex {

// F11: Matches `LIMIT [OFFSET] -> [PROJECTION*] -> [FILTER*] -> SEQ_SCAN(.tzdb)` with NO ORDER BY.
// Reads `.tzdb` row groups incrementally in small batches (skipping ZoneMap-pruned RGs), evaluates
// filters and projections on GPU per batch, and stops immediately once `accumulated >= limit + offset`.
// Updates `tqex_storage_stats()` (`rg_loaded`, `rg_pruned`, `storage_backend`, `io_transport`).
// Returns false cleanly to fall back to standard `ExecuteLimitNode` when ineligible.
bool TryExecuteEarlyStopScanLimit(TcrExecRuntimeState &state, const TcrExecNode &limit_node,
                                  TcrDeviceTable &out_table);

// F12 (tree-level): Matches `TOP_N` or `ORDER_BY` over a `PROJECTION` computing E3 sort-key
// expression(s) over an optional filtered child, lowering sort keys straight into
// `tqex_sort_v2_multi_key_expr_filtered_v1` and materializing output columns ONLY for winning rows.
// If runtime evaluation hits `TQEX_SORT_ERR_UNSUPPORTED` (e.g., checked arithmetic overflow),
// returns false and optionally populates `fallback_child_table_out` so the caller executes
// standard `ExecuteSortOrTopNOnTable` without scanning twice.
bool TryExecuteFusedExprSortTopN(TcrExecRuntimeState &state, const TcrExecNode &node,
                                 TcrDeviceTable &out_table,
                                 TcrDeviceTable *fallback_child_table_out = nullptr,
                                 bool *has_fallback_child_out = nullptr);

// F12 (table-level): Directly executes `TOP_N` or `ORDER_BY` with inline E3 expression sort keys
// over an already-evaluated (possibly filter-masked) `TcrDeviceTable` via
// `tqex_sort_v2_multi_key_expr_filtered_v1`. Returns false cleanly on `TQEX_SORT_ERR_UNSUPPORTED`
// or when no sort key is a non-trivial E3 expression.
bool TryExecuteFusedExprSortOnTable(TcrExecRuntimeState &state, const TcrExecNode &node,
                                    const TcrDeviceTable &input, TcrDeviceTable &out_table);

} // namespace tqex
} // namespace duckdb
