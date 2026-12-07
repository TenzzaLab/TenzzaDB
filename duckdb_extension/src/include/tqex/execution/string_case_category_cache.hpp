// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "duckdb/common/shared_ptr.hpp"
#include "tqex/resident_varchar_dictionary_cache.hpp"
#include "tqex_batch_c_api.h"

namespace duckdb {
namespace tqex {
class NativeAggregateBackend;
class NativeStringCaseProgram;
class NativeStringCaseDictionaryResult;

struct NativeStringCaseCategoryCache {
    string signature;
    // Reverse destruction: prepared payload, owned-byte lease, registry pin.
    // A native dictionary Program alone does not retain the registry's lease.
    ResidentVarcharDictionaryHandle source_handle;
    ResidentCacheReservation reservation;
    shared_ptr<NativeStringCaseDictionaryResult> prepared;
    idx_t OwnedBytes() const;
};

// Caller serializes use and supplies the matching complete warm input entry's
// registry pins. Only empty-constant category metadata is cached. Per-row CASE
// codes, validity, exact-code authorities, selections and results remain local.
// The returned aliasing shared_ptr keeps cache+lease+base handle alive even if
// the parent's cache slot is cleared before the query's result owner is gone.
// Missing capability/pin/lease returns nullptr. Actual preparation faults are
// propagated, never disguised as a cache miss.
shared_ptr<NativeStringCaseDictionaryResult> TryGetCachedStringCaseCategoryPayload(
    const shared_ptr<NativeAggregateBackend> &backend, const NativeStringCaseProgram &case_program,
    const ResidentVarcharDictionaryHandle &source_handle,
    const vector<ResidentVarcharDictionaryHandle> &parent_pins,
    const tqex_batch_state *batch, int32_t source_slot,
    ResidentCacheLedger &ledger, shared_ptr<NativeStringCaseCategoryCache> &cache,
    string &reason);
} // namespace tqex
} // namespace duckdb
