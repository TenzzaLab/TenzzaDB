// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "tqex/execution/numeric_filter_graph.hpp"
#include "tqex/resident_varchar_dictionary_cache.hpp"

namespace duckdb {
namespace tqex {

struct NativePlan;

struct NativeNumericFilterGraphCache {
    string signature;
    string reason;
    bool attempted = false;
    bool last_hit = false;
    idx_t replay_count = 0;
    // Reverse destruction releases the program before its charge.
    ResidentCacheReservation reservation;
    shared_ptr<NativeNumericFilterGraphProgram> program;
    idx_t Bytes() const;
};

// Canonical identity of one plan's immutable literal predicate over the
// resident slots it maps to. A resident input entry is shared by every query
// that scans the same columns, so anything materialized from that predicate
// must be keyed on this signature and rebuilt when it differs. Returns an
// empty string when the predicate cannot be encoded.
string NativeFilterPredicateSignature(const NativePlan &plan,
                                      const vector<int32_t> &filter_slots);

// Call only for warm, immutable input batches when graph policy permits it.
// source_storage_budget bounds the sum of referenced raw values/validity
// storage bytes (including repeated mappings); literals are added here.
// The cache belongs to this resident input, not to a temporary SQL plan.
// Returns false on admission/identity misses without applying any predicate;
// the caller then runs its ordinary numeric filter. Execution errors throw.
bool TryApplyCachedNumericFilterGraph(
    const NativePlan &plan, tqex_batch_state *batch,
    const vector<int32_t> &resident_slots, int32_t raw_column_count,
    int64_t row_count, uint64_t snapshot_id, idx_t source_storage_budget,
    ResidentCacheLedger &ledger, shared_ptr<NativeNumericFilterGraphCache> &cache,
    int64_t max_workspace_bytes = 128LL * 1024LL * 1024LL);

} // namespace tqex
} // namespace duckdb
