// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "tqex/execution/prepared_temporal_count_window.hpp"
#include "tqex/resident_varchar_dictionary_cache.hpp"

namespace duckdb {
namespace tqex {
struct NativePlan;
struct NativeTemporalMinuteCountShape;
struct NativeTemporalCountOnceView;

struct NativePreparedTemporalCountWindowCache {
    string signature;
    string admission_reason;
    uint64_t snapshot_id = 0;
    // Reverse destruction drops the program/Graph before its ledger lease.
    ResidentCacheReservation reservation;
    shared_ptr<NativePreparedTemporalCountWindowProgram> program;
};

// Invoked only inside the existing qualified temporal path, after the caller
// resets selection and applies FiltersOnly. Caller owns the immutable-root,
// autocommit, complete-single-batch snapshot proof and passes warm_resident.
// False means disabled/unavailable/bounded admission miss: use the existing
// temporal native path. Preparation faults and all execution errors propagate.
// The output view uses the existing temporal materialization contract.
bool TryExecutePreparedTemporalCountWindowSQL(
    const NativePlan &, const NativeTemporalMinuteCountShape &qualified_shape,
    const tqex_batch_state *, const vector<int32_t> &resident_slots,
    int32_t raw_column_count, int64_t row_count, uint64_t snapshot_id,
    bool warm_resident, ResidentCacheLedger &,
    shared_ptr<NativePreparedTemporalCountWindowCache> &,
    NativeTemporalCountOnceView &output, string &reason);
} // namespace tqex
} // namespace duckdb
