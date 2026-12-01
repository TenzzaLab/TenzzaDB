// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "duckdb/common/types/value.hpp"
#include "tqex/resident_varchar_dictionary_cache.hpp"
#include "tqex_prepared_avg_window_c_api.h"

namespace duckdb {
namespace tqex {
struct NativePlan;
class NativePreparedAvgWindowProgram;

struct NativePreparedAvgWindowShape {
    tqex_prepared_avg_window_spec spec {}; // key/value slots are logical raw sources.
    idx_t avg_aggregate_index = 0;
    idx_t count_aggregate_index = 0;
    idx_t length_output_source = 0;
    string output_signature;
};

struct NativePreparedAvgWindowCache {
    string signature;
    uint64_t snapshot_id = 0;
    // Program dies before its lease; the source registry pin outlives both.
    ResidentVarcharDictionaryHandle source_dictionary;
    ResidentCacheReservation reservation;
    shared_ptr<NativePreparedAvgWindowProgram> program;
};

// Shape-only: deliberately independent of off/auto policy. Cold input handling
// may retain the same raw authoritative sidecars before AUTO capture admission.
bool TryGetPreparedAvgWindowShape(const NativePlan &, NativePreparedAvgWindowShape &,
                                  bool allow_raw_byte_length = false);

// Caller proves read-only immutable-root/autocommit complete single batch and
// has attached raw source dictionary sidecars. New native producer semantics
// must probe an existing LUT without inserting into the dictionary. The source
// registry accounts its current persistent payload before any AVG preparation.
bool TryPreparePreparedAvgWindow(
    const NativePlan &, const NativePreparedAvgWindowShape &,
    const tqex_batch_state *, const vector<int32_t> &resident_slots,
    int32_t raw_column_count, int64_t row_count, uint64_t snapshot_id,
    const ResidentVarcharDictionaryHandle &source_dictionary,
    const vector<ResidentVarcharDictionaryHandle> &parent_pins,
    ResidentVarcharDictionaryRegistry &, ResidentCacheLedger &,
    shared_ptr<NativePreparedAvgWindowCache> &, string &reason);

// Selection must already reflect numeric and string predicates. Do not apply
// the row UTF8 transform: the prepared program owns its immutable feature.
// Output columns preserve original projection order/type and SQL NULLs.
vector<vector<Value>> ExecutePreparedAvgWindowSQL(
    const NativePlan &, const NativePreparedAvgWindowShape &,
    const tqex_batch_state *, const NativePreparedAvgWindowCache &);
} // namespace tqex
} // namespace duckdb
