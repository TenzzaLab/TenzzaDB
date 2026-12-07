// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "duckdb/common/shared_ptr.hpp"
#include "tqex_prepared_count_window_c_api.h"

namespace duckdb {
namespace tqex {
class NativeAggregateBackend;
// Caller serializes use and retains the matching ledger lease. The backend
// anchor outlives the native handle and its graph/allocator-pool destruction.
class NativePreparedCountWindowProgram {
public:
    NativePreparedCountWindowProgram(shared_ptr<NativeAggregateBackend>, tqex_prepared_count_window_state *,
        decltype(&tqex_prepared_count_window_replay), decltype(&tqex_prepared_count_window_export),
        decltype(&tqex_prepared_count_window_get_domain), decltype(&tqex_prepared_count_window_get_metrics),
        decltype(&tqex_prepared_count_window_destroy), const tqex_prepared_count_window_spec &,
        const tqex_prepared_count_window_domain &, uint64_t snapshot_id, bool use_graph, int64_t reserved_bytes);
    ~NativePreparedCountWindowProgram();
    NativePreparedCountWindowProgram(const NativePreparedCountWindowProgram &) = delete;
    NativePreparedCountWindowProgram &operator=(const NativePreparedCountWindowProgram &) = delete;
    int64_t ReservedBytes() const;
    const tqex_prepared_count_window_spec &Spec() const;
    const tqex_prepared_count_window_domain &Domain() const;

private:
    friend class NativeAggregateBackend;
    shared_ptr<NativeAggregateBackend> backend;
    tqex_prepared_count_window_state *state;
    decltype(&tqex_prepared_count_window_replay) replay;
    decltype(&tqex_prepared_count_window_export) export_rows;
    decltype(&tqex_prepared_count_window_get_domain) domain_fn;
    decltype(&tqex_prepared_count_window_get_metrics) metrics;
    decltype(&tqex_prepared_count_window_destroy) destroy;
    tqex_prepared_count_window_spec spec;
    tqex_prepared_count_window_domain domain;
    uint64_t snapshot_id;
    bool use_graph;
    int64_t reserved_bytes;
};
} // namespace tqex
} // namespace duckdb
