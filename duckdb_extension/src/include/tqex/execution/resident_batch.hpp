// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "duckdb/common/shared_ptr.hpp"
#include "tqex/execution/host_column_buffer.hpp"
#include "tqex/resident_varchar_dictionary_cache.hpp"

#include <utility>

namespace duckdb {
namespace tqex {

struct NativeSmallGroupedWindowCache;
struct NativeNumericOrderRankCache;
struct NativeGroupedDistinctWindowCache;
struct NativePreparedCountWindowCache;
struct NativePreparedMultiCountWindowCache;
struct NativePreparedMultiDistinctWindowCache;
struct NativePreparedAvgWindowCache;
struct NativePreparedUngroupedAggregateCache;
struct NativeRowTopNWindowCache;
struct NativeNumericFilterGraphCache;
struct NativePreparedTemporalCountWindowCache;
struct NativeStringCaseCategoryCache;

// A dense copy of the rows that survive this plan's immutable literal
// filters, built once while the resident morsel is being adopted. Pipelines
// whose replay walks the whole scan width consume this instead of masking the
// full batch. It is never a cached result: the programs still execute.
struct NativeFilteredResidentInput {
    tqex_batch_state *batch = nullptr;
    int64_t row_count = 0;
    ResidentCacheReservation reservation;
    // At most one family program is prepared over the dense copy, matching the
    // window family that admitted this plan. The others stay empty.
    shared_ptr<NativePreparedCountWindowCache> prepared_count_window;
    shared_ptr<NativePreparedMultiCountWindowCache> prepared_multi_count_window;
};

// Owns the ledger lease and optional host inputs. The enclosing cache entry
// destroys the opaque native batch through its matching backend instance.
struct CachedResidentBatch {
    CachedResidentBatch(tqex_batch_state *batch_p, vector<int32_t> resident_slots_p,
                        idx_t byte_size_p, int32_t raw_column_count_p, int64_t row_count_p,
                        ResidentCacheReservation reservation_p)
        : batch(batch_p), resident_slots(std::move(resident_slots_p)), byte_size(byte_size_p),
          raw_column_count(raw_column_count_p), row_count(row_count_p),
          reservation(std::move(reservation_p)) {}

    tqex_batch_state *batch = nullptr;
    vector<int32_t> resident_slots;
    idx_t byte_size = 0;
    // Pre-expression input boundary, including any retained dictionary views.
    int32_t raw_column_count = 0;
    int64_t row_count = 0;
    ResidentCacheReservation reservation;
    shared_ptr<vector<NativeHostColumnBuffer>> ordered_host_columns;
    bool dictionary_sidecars_retained = false;
    shared_ptr<NativeSmallGroupedWindowCache> small_grouped_window;
    shared_ptr<NativeNumericOrderRankCache> numeric_order_ranks;
    shared_ptr<NativeGroupedDistinctWindowCache> grouped_distinct_window;
    shared_ptr<NativePreparedCountWindowCache> prepared_count_window;
    shared_ptr<NativePreparedMultiCountWindowCache> prepared_multi_count_window;
    shared_ptr<NativePreparedMultiDistinctWindowCache> prepared_multi_distinct_window;
    shared_ptr<NativePreparedAvgWindowCache> prepared_avg_window;
    shared_ptr<NativePreparedUngroupedAggregateCache> prepared_ungrouped_aggregate;
    shared_ptr<NativeRowTopNWindowCache> row_topn_window;
    shared_ptr<NativeNumericFilterGraphCache> numeric_filter_graph;
    shared_ptr<NativePreparedTemporalCountWindowCache> prepared_temporal_count_window;
    shared_ptr<NativeStringCaseCategoryCache> string_case_category_cache;
    shared_ptr<NativeFilteredResidentInput> filtered_input;
    // Identity of the immutable literal predicate ``filtered_input`` was built
    // for. This entry is shared by every query that scans the same columns, so
    // a different predicate must never reuse the dense copy.
    string filtered_input_signature;
    // Set when that predicate was attempted for this snapshot and rejected, so
    // later replays do not repeat a failed materialization.
    bool filtered_input_closed = false;
};

} // namespace tqex
} // namespace duckdb
