// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "tqex/execution/prepared_count_window.hpp"
#include "tqex/resident_varchar_dictionary_cache.hpp"
#include "duckdb/common/types/value.hpp"

namespace duckdb {
namespace tqex {
struct NativePlan;
class NativeStringDictionaryProgram;
struct NativePreparedCountWindowShape {
    tqex_prepared_count_window_spec spec{}; // Slots are logical scan sources.
    idx_t aggregate_source = 1; // One key, then zero or more typed literals.
    string literal_signature;
    bool bounded_full_output = false;
};
struct NativePreparedCountWindowCache {
    string signature;
    string reason;
    bool attempted = false;
    uint64_t snapshot_id = 0;
    ResidentCacheReservation reservation;
    shared_ptr<NativeStringDictionaryProgram> dictionary;
    shared_ptr<NativePreparedCountWindowProgram> program;
};
bool TryGetPreparedCountWindowShape(const NativePlan &, NativePreparedCountWindowShape &);
// Caller proves immutable-root/autocommit snapshot and complete single resident
// batch. Keep code/domain sidecars and raw input column storage unchanged across
// uses: selection alone may vary. Return true only after graph capture + lease.
// ``complete_filtered_input`` marks a dense batch that already carries this
// plan's immutable literal filters, so its row count deliberately differs from
// the table's and the program indexes only the surviving rows.
bool TryPreparePreparedCountWindow(const NativePlan &, const NativePreparedCountWindowShape &,
    const tqex_batch_state *, const vector<int32_t> &slots, int64_t row_count, uint64_t snapshot_id,
    shared_ptr<NativeStringDictionaryProgram> dictionary, ResidentCacheLedger &,
    shared_ptr<NativePreparedCountWindowCache> &, string &error,
    bool complete_filtered_input = false);
vector<vector<Value>> ExecutePreparedCountWindowSQL(const NativePlan &, const NativePreparedCountWindowShape &,
    const tqex_batch_state *, const NativePreparedCountWindowCache &);
} // namespace tqex
} // namespace duckdb
