// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "duckdb/common/shared_ptr.hpp"
#include "duckdb/common/vector.hpp"
#include "tqex_prepared_ungrouped_aggregate_c_api.h"

namespace duckdb {
namespace tqex {
class NativeAggregateBackend;
// Caller serializes execution and owns the matching resident-ledger lease.
// V1 physical INT32/INT64 extrema/counts remain INT64 carriers; v2 integer SUM
// uses INT128 and AVG uses FLOAT64 with its explicit bound convention. SQL
// types belong to the adapter. Native state pins inputs; this owner pins its library.
class NativePreparedUngroupedAggregateProgram {
public:
    NativePreparedUngroupedAggregateProgram(shared_ptr<NativeAggregateBackend>,
        tqex_prepared_ungrouped_aggregate_state *, decltype(&tqex_prepared_ungrouped_aggregate_replay),
        decltype(&tqex_prepared_ungrouped_aggregate_export), decltype(&tqex_prepared_ungrouped_aggregate_get_metrics),
        decltype(&tqex_prepared_ungrouped_aggregate_destroy), vector<tqex_prepared_ungrouped_aggregate_spec>,
        uint64_t snapshot, int64_t max_rows, int64_t budget, int32_t selection_mode,
        const tqex_prepared_ungrouped_aggregate_metrics &);
    ~NativePreparedUngroupedAggregateProgram();
    NativePreparedUngroupedAggregateProgram(const NativePreparedUngroupedAggregateProgram &) = delete;
    NativePreparedUngroupedAggregateProgram &operator=(const NativePreparedUngroupedAggregateProgram &) = delete;
    int64_t ReservedBytes() const;
    uint64_t SnapshotId() const;
    const vector<tqex_prepared_ungrouped_aggregate_spec> &Specs() const;
    bool IsV2() const;
    const vector<tqex_prepared_ungrouped_aggregate_spec_v2> &SpecsV2() const;
private:
    friend class NativeAggregateBackend;
    shared_ptr<NativeAggregateBackend> backend;
    tqex_prepared_ungrouped_aggregate_state *state;
    decltype(&tqex_prepared_ungrouped_aggregate_replay) replay;
    decltype(&tqex_prepared_ungrouped_aggregate_export) export_results;
    decltype(&tqex_prepared_ungrouped_aggregate_get_metrics) metrics;
    decltype(&tqex_prepared_ungrouped_aggregate_destroy) destroy;
    vector<tqex_prepared_ungrouped_aggregate_spec> specs;
    uint64_t snapshot;
    int64_t max_rows;
    int64_t budget;
    int32_t selection_mode;
    tqex_prepared_ungrouped_aggregate_metrics admission;
    vector<tqex_prepared_ungrouped_aggregate_spec_v2> specs_v2;
    decltype(&tqex_prepared_ungrouped_aggregate_get_sum_metrics) sum_metrics = nullptr;
    tqex_prepared_ungrouped_aggregate_sum_metrics sum_admission {};
};
} // namespace tqex
} // namespace duckdb
