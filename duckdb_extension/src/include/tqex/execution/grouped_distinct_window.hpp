// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "tqex/execution/grouped_topn_v2.hpp"
#include "tqex/resident_varchar_dictionary_cache.hpp"
#include "duckdb/common/types/value.hpp"

namespace duckdb {
namespace tqex {
struct NativePlan;
struct CachedResidentBatch;
struct NativeGroupedDistinctWindowCache {
    string signature;
    uint64_t snapshot_id = 0;
    // Reverse destruction order: release program-owned graph storage first.
    ResidentCacheReservation reservation;
    shared_ptr<NativeGroupedTopNV2Program> program;
};
// Call only for an existing immutable-root/autocommit resident cache hit with
// exactly one batch. Returns true only after capture and lease commit succeed.
bool TryPrepareGroupedDistinctWindow(const NativePlan &, CachedResidentBatch &, ResidentCacheLedger &);
vector<vector<Value>> ExecuteGroupedDistinctWindow(const NativePlan &, CachedResidentBatch &);
} // namespace tqex
} // namespace duckdb
