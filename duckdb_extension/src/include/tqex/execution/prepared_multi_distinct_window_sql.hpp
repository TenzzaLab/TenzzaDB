// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "tqex/execution/prepared_multi_distinct_window.hpp"
#include "tqex/resident_varchar_dictionary_cache.hpp"
#include "duckdb/common/types/value.hpp"
namespace duckdb {
namespace tqex {
struct NativePlan;
struct NativePreparedMultiDistinctWindowShape {
    tqex_prepared_multi_distinct_window_spec spec {}; // key slots are logical scan sources
    string output_signature;
};
struct NativePreparedMultiDistinctWindowCache {
    string signature;
    string reason;
    uint64_t snapshot = 0;
    NativePreparedMultiDistinctWindowShape shape;
    // Reverse destruction releases native aliases and decoder owners before lease.
    ResidentCacheReservation reservation;
    vector<ResidentVarcharDictionaryHandle> dictionaries; // key-aligned, numeric entries empty
    shared_ptr<NativePreparedMultiDistinctWindowProgram> program;
};
// Input residency may use the same strict raw shape under OFF. AUTO remains
// mandatory for execution/capture (the default); false changes only that gate.
bool TryGetPreparedMultiDistinctWindowShape(const NativePlan &, NativePreparedMultiDistinctWindowShape &,
    bool require_graph_auto = true);
// Caller proves immutable-root/autocommit/read-only complete single batch.
// Only successful capture, source/domain validation and lease commit publish.
bool TryPreparePreparedMultiDistinctWindow(const NativePlan &, const NativePreparedMultiDistinctWindowShape &,
    const tqex_batch_state *, const vector<int32_t> &slots, int32_t raw_column_count, int64_t row_count,
    uint64_t snapshot, vector<ResidentVarcharDictionaryHandle> dictionaries, ResidentCacheLedger &,
    shared_ptr<NativePreparedMultiDistinctWindowCache> &, string &error);
vector<vector<Value>> ExecutePreparedMultiDistinctWindowSQL(const NativePlan &,
    const NativePreparedMultiDistinctWindowShape &, const tqex_batch_state *,
    const NativePreparedMultiDistinctWindowCache &);
} // namespace tqex
} // namespace duckdb
