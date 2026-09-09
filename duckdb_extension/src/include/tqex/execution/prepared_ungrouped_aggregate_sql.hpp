// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "tqex/execution/prepared_ungrouped_aggregate.hpp"
#include "tqex/resident_varchar_dictionary_cache.hpp"

namespace duckdb {
class ClientContext;
namespace tqex {
struct NativePlan;
struct NativePreparedUngroupedAggregateShape {
    // Aggregate order, with input_slot naming an ORIGINAL logical scan source.
    vector<tqex_prepared_ungrouped_aggregate_spec> specs;
    // Nonempty only for signed SUM/AVG; contains the bound AVG convention.
    vector<tqex_prepared_ungrouped_aggregate_spec_v2> specs_v2;
    // SQL output order may reorder or repeat aggregate results.
    vector<idx_t> output_aggregate_indices;
    string signature;
};
struct NativePreparedUngroupedAggregateCache {
    string signature;
    string reason;
    uint64_t snapshot = 0;
    NativePreparedUngroupedAggregateShape shape;
    vector<tqex_prepared_ungrouped_aggregate_spec> physical_specs;
    vector<tqex_prepared_ungrouped_aggregate_spec_v2> physical_specs_v2;
    ResidentCacheReservation reservation;
    shared_ptr<NativeAggregateBackend> backend_owner;
    shared_ptr<NativePreparedUngroupedAggregateProgram> program;
};
// false is available solely for identical input retention with Graph OFF.
bool TryGetPreparedUngroupedAggregateShape(const NativePlan &,
    NativePreparedUngroupedAggregateShape &, bool require_graph_auto = true);
bool TryPreparePreparedUngroupedAggregate(ClientContext &, const NativePlan &,
    const NativePreparedUngroupedAggregateShape &, const tqex_batch_state *,
    const vector<int32_t> &slots, int32_t raw_column_count, int64_t row_count,
    idx_t resident_batch_count, uint64_t snapshot, ResidentCacheLedger &,
    shared_ptr<NativePreparedUngroupedAggregateCache> &, string &error);
// Returns AGGREGATE order, not SQL projection order. The physical caller must
// use plan.aggregate_output_indices and existing AggregateResultValue to
// restore logical DATE/TIMESTAMP/numeric types. Unexpected pristine misses are
// errors, never a retry through an uninitialized ordinary aggregate state.
vector<tqex_aggregate_result> ExecutePreparedUngroupedAggregateSQL(const NativePlan &,
    const NativePreparedUngroupedAggregateShape &, const tqex_batch_state *,
    const NativePreparedUngroupedAggregateCache &);
} // namespace tqex
} // namespace duckdb
