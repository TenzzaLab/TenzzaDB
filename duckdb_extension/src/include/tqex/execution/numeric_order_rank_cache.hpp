// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "tqex/execution/numeric_order_rank.hpp"
#include "tqex/resident_varchar_dictionary_cache.hpp"
#include "tqex_multi_key_count_once_c_api.h"

namespace duckdb {
namespace tqex {

struct NativeNumericOrderRankCache {
    // Reverse destruction releases aliases before their ledger leases.
    vector<ResidentCacheReservation> reservations;
    vector<shared_ptr<NativeNumericOrderRankProgram>> programs;
    vector<bool> attempted;
    idx_t Bytes() const;
};

vector<shared_ptr<NativeNumericOrderRankProgram>> PrepareCachedNumericOrderRanks(
    NativeAggregateBackend &backend, const tqex_batch_state *batch, int64_t row_count,
    int32_t raw_column_count, const tqex_multi_key_count_once_spec &spec,
    ResidentCacheLedger &ledger, shared_ptr<NativeNumericOrderRankCache> &cache);

} // namespace tqex
} // namespace duckdb
