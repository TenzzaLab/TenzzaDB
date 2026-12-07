// SPDX-License-Identifier: Apache-2.0
// Internal declarations for resident GPU grouped distinct and pair heavy-hitter executors.
#pragma once

#include "runtime/exec_shared_types.hpp"

namespace duckdb {
namespace tqex {

struct TlPairHeavyLayout {
    idx_t key0 = 0;
    idx_t key1 = 0;
    idx_t sum = 0;
    idx_t avg = 0;
    LogicalType key0_type;
    LogicalType key1_type;
    LogicalType sum_type;
    LogicalType avg_type;
};

#ifdef TQEX_PACKED_VARCHAR_130

bool TryResIntDistinctScan(ExecutionContext &ctx, const NativePlan &p,
                           const TqexExecutionSourceStateShared &state,
                           idx_t key, const LogicalType &key_type,
                           idx_t dis,
                           idx_t sum, const LogicalType &sum_type,
                           idx_t avg, const LogicalType &avg_type,
                           bool order_by_count_star, DataChunk &out);

bool TryResPairHeavyScan(ExecutionContext &ctx, const NativePlan &p,
                         const TqexExecutionSourceStateShared &state,
                         const TlPairHeavyLayout &layout, DataChunk &out);

#endif // TQEX_PACKED_VARCHAR_130

} // namespace tqex
} // namespace duckdb
