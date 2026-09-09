// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "duckdb/common/shared_ptr.hpp"
#include "duckdb/common/vector.hpp"
#include "tqex/resident_varchar_dictionary_cache.hpp"
#include "tqex_small_grouped_window_c_api.h"

namespace duckdb {
namespace tqex {

class NativeAggregateBackend;
struct NativeGroupedWindowView;

// Owns an opaque fixed-input program and keeps its dynamically loaded library
// alive. Cache admission must separately own a lease for ReservedBytes().
class NativeSmallGroupedWindowProgram {
public:
    NativeSmallGroupedWindowProgram(shared_ptr<NativeAggregateBackend> backend,
                                    tqex_small_grouped_window_state *state,
                                    decltype(&tqex_small_grouped_window_execute) execute,
                                    decltype(&tqex_small_grouped_window_destroy) destroy,
                                    int64_t reserved_bytes, int64_t limit, int32_t key_count,
                                    int32_t aggregate_count);
    ~NativeSmallGroupedWindowProgram();
    NativeSmallGroupedWindowProgram(const NativeSmallGroupedWindowProgram &) = delete;
    NativeSmallGroupedWindowProgram &operator=(const NativeSmallGroupedWindowProgram &) = delete;
    int64_t ReservedBytes() const;
    // False is an admission miss (too many selected rows), not DuckDB fallback.
    // Other execution failures throw and must not silently become query results.
    bool TryExecute(const tqex_batch_state *batch, NativeGroupedWindowView &result) const;

private:
    shared_ptr<NativeAggregateBackend> backend;
    tqex_small_grouped_window_state *state;
    decltype(&tqex_small_grouped_window_execute) execute;
    decltype(&tqex_small_grouped_window_destroy) destroy;
    int64_t reserved_bytes;
    int64_t limit;
    int32_t key_count;
    int32_t aggregate_count;
};

struct NativeSmallGroupedWindowCache {
    string signature;
    string reason;
    ResidentCacheReservation reservation;
    shared_ptr<NativeSmallGroupedWindowProgram> program;
    idx_t replay_count = 0;
};

bool TryExecuteCachedSmallGroupedWindow(NativeAggregateBackend &backend,
                                        const tqex_multi_key_count_once_spec &grouping,
                                        const vector<tqex_grouped_window_aggregate> &aggregates,
                                        int32_t order, const tqex_batch_state *batch,
                                        ResidentCacheLedger &ledger,
                                        shared_ptr<NativeSmallGroupedWindowCache> &cache,
                                        NativeGroupedWindowView &result);

} // namespace tqex
} // namespace duckdb
