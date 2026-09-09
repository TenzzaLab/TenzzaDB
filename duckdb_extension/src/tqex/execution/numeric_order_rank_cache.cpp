// SPDX-License-Identifier: Apache-2.0
#include "tqex/execution/numeric_order_rank_cache.hpp"
#include "duckdb/common/numeric_utils.hpp"
#include "tqex/native_aggregate_backend.hpp"

namespace duckdb {
namespace tqex {

idx_t NativeNumericOrderRankCache::Bytes() const {
    idx_t bytes = 0;
    for (const auto &reservation : reservations)
        bytes += reservation.Bytes();
    return bytes;
}

vector<shared_ptr<NativeNumericOrderRankProgram>> PrepareCachedNumericOrderRanks(
    NativeAggregateBackend &backend, const tqex_batch_state *batch, int64_t row_count,
    int32_t raw_column_count, const tqex_multi_key_count_once_spec &spec,
    ResidentCacheLedger &ledger, shared_ptr<NativeNumericOrderRankCache> &cache) {
    vector<shared_ptr<NativeNumericOrderRankProgram>> result(spec.key_count);
    if (row_count <= 0 || raw_column_count <= 0)
        return result;
    if (!cache) {
        cache = make_shared_ptr<NativeNumericOrderRankCache>();
        cache->programs.resize(raw_column_count);
        cache->reservations.resize(raw_column_count);
        cache->attempted.resize(raw_column_count, false);
    }
    if (cache->programs.size() != NumericCast<idx_t>(raw_column_count))
        throw InternalException("numeric rank cached input layout changed");
    for (int32_t index = 0; index < spec.key_count; ++index) {
        const auto &key = spec.keys[index];
        if (key.slot < 0 || key.slot >= raw_column_count ||
            (key.scalar_type != TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_INT32 &&
             key.scalar_type != TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_INT64))
            continue;
        const auto slot = NumericCast<idx_t>(key.slot);
        if (!cache->attempted[slot]) {
            cache->attempted[slot] = true;
            int64_t owned = 0, build = 0;
            string error;
            const auto scalar = key.scalar_type == TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_INT32
                                    ? TQEX_BATCH_SCALAR_INT32
                                    : TQEX_BATCH_SCALAR_INT64;
            if (!backend.TryEstimateNumericOrderRank(row_count, scalar, owned, build, error))
                continue;
            auto reservation =
                ledger.TryReserve(ResidentCacheClass::COLUMN_PAGE, NumericCast<idx_t>(build));
            if (!reservation.Valid())
                continue;
            auto program = backend.TryCreateNumericOrderRank(batch, key.slot, owned, build, error);
            if (!program || !reservation.Shrink(NumericCast<idx_t>(program->ReservedBytes())) ||
                !reservation.Commit())
                continue;
            cache->reservations[slot] = std::move(reservation);
            cache->programs[slot] = std::move(program);
        }
        if (cache->programs[slot] && !cache->programs[slot]->Matches(batch, key.slot))
            throw InternalException("numeric rank resident input identity changed");
        result[index] = cache->programs[slot];
    }
    return result;
}

} // namespace tqex
} // namespace duckdb
