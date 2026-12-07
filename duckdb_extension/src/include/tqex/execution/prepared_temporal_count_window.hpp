// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "duckdb/common/shared_ptr.hpp"
#include "tqex_prepared_temporal_count_window_c_api.h"

namespace duckdb {
namespace tqex {
class NativeAggregateBackend;

// Immutable prepared inputs, not cached results. Caller serializes use and
// holds a ledger lease for ReservedBytes(), including the captured private
// pool. The backend anchor outlives native state/graph destruction. Only a
// successfully captured and fully validated native program is published.
class NativePreparedTemporalCountWindowProgram {
public:
    NativePreparedTemporalCountWindowProgram(
        shared_ptr<NativeAggregateBackend>, tqex_prepared_temporal_count_window_state *,
        decltype(&tqex_prepared_temporal_count_window_replay),
        decltype(&tqex_prepared_temporal_count_window_export),
        decltype(&tqex_prepared_temporal_count_window_get_metrics),
        decltype(&tqex_prepared_temporal_count_window_destroy),
        const tqex_prepared_temporal_count_window_spec &, uint64_t snapshot_id,
        const tqex_prepared_temporal_count_window_metrics &);
    ~NativePreparedTemporalCountWindowProgram();
    NativePreparedTemporalCountWindowProgram(const NativePreparedTemporalCountWindowProgram &) = delete;
    NativePreparedTemporalCountWindowProgram &operator=(const NativePreparedTemporalCountWindowProgram &) = delete;

    int64_t ReservedBytes() const;
    const tqex_prepared_temporal_count_window_spec &Spec() const;

private:
    friend class NativeAggregateBackend;
    shared_ptr<NativeAggregateBackend> backend;
    tqex_prepared_temporal_count_window_state *state;
    decltype(&tqex_prepared_temporal_count_window_replay) replay;
    decltype(&tqex_prepared_temporal_count_window_export) export_rows;
    decltype(&tqex_prepared_temporal_count_window_get_metrics) metrics;
    decltype(&tqex_prepared_temporal_count_window_destroy) destroy;
    tqex_prepared_temporal_count_window_spec spec;
    uint64_t snapshot_id;
    tqex_prepared_temporal_count_window_metrics admission;
};
} // namespace tqex
} // namespace duckdb
