// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "tqex/execution/row_topn_pipeline.hpp"
#include "tqex/native_aggregate_backend.hpp"
#include "tqex/resident_varchar_dictionary_cache.hpp"

namespace duckdb {
namespace tqex {
struct NativePlan;
struct CachedResidentBatch;
struct NativeRowTopNWindowCache {
    string signature;
    string reason;
    uint64_t snapshot_id = 0;
    ResidentCacheReservation reservation;
    shared_ptr<NativeRowTopNPipelineProgram> program;
};
struct NativeRowTopNWindowOutput {
    // Release host buffers before their query-live lease.
    ResidentQueryLiveReservation reservation;
    NativeRowTopNOutputColumn column;
};
// Caller has already proved immutable/autocommit/read-only cache eligibility.
// Only a complete single input batch and a successfully captured program admit.
bool TryPrepareRowTopNWindow(const NativePlan &, CachedResidentBatch &, ResidentCacheLedger &);
NativeRowTopNWindowOutput ExecuteRowTopNWindow(
    const NativePlan &, CachedResidentBatch &, const ResidentVarcharDictionaryHandle &,
    ResidentCacheLedger &);
} // namespace tqex
} // namespace duckdb
