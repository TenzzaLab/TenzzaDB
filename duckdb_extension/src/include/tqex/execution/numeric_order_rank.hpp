// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "duckdb/common/shared_ptr.hpp"
#include "tqex_numeric_order_rank_c_api.h"

namespace duckdb {
namespace tqex {

class NativeAggregateBackend;

// Immutable input sidecar. The cache owner separately charges the build
// allowance and then ReservedBytes(); the wrapper pins its backend library.
class NativeNumericOrderRankProgram {
public:
    NativeNumericOrderRankProgram(
        shared_ptr<NativeAggregateBackend> backend,
        tqex_numeric_order_rank *state,
        decltype(&tqex_numeric_order_rank_matches_batch) matches,
        decltype(&tqex_numeric_order_rank_destroy) destroy,
        const tqex_numeric_order_rank_metadata &metadata);
    ~NativeNumericOrderRankProgram();
    NativeNumericOrderRankProgram(const NativeNumericOrderRankProgram &) = delete;
    NativeNumericOrderRankProgram &operator=(const NativeNumericOrderRankProgram &) = delete;

    int64_t ReservedBytes() const;
    const tqex_numeric_order_rank_metadata &Metadata() const;
    // A well-formed different source returns false; malformed inputs throw.
    bool Matches(const tqex_batch_state *batch, int32_t source_slot) const;

private:
    friend class NativeAggregateBackend;
    shared_ptr<NativeAggregateBackend> backend;
    tqex_numeric_order_rank *state;
    decltype(&tqex_numeric_order_rank_matches_batch) matches;
    decltype(&tqex_numeric_order_rank_destroy) destroy;
    tqex_numeric_order_rank_metadata metadata;
};

} // namespace tqex
} // namespace duckdb
