// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "duckdb/common/shared_ptr.hpp"
#include "duckdb/common/vector.hpp"
#include "tqex_prepared_multi_distinct_window_c_api.h"
namespace duckdb {
namespace tqex {
class NativeAggregateBackend;
class NativePreparedMultiDistinctWindowProgram {
public:
    NativePreparedMultiDistinctWindowProgram(shared_ptr<NativeAggregateBackend>,
        tqex_prepared_multi_distinct_window_state *, decltype(&tqex_prepared_multi_distinct_window_replay),
        decltype(&tqex_prepared_multi_distinct_window_export), decltype(&tqex_prepared_multi_distinct_window_get_metrics),
        decltype(&tqex_prepared_multi_distinct_window_destroy), const tqex_prepared_multi_distinct_window_spec &,
        uint64_t, const tqex_prepared_multi_distinct_window_metrics &,
        vector<tqex_multi_key_count_once_domain>);
    ~NativePreparedMultiDistinctWindowProgram();
    NativePreparedMultiDistinctWindowProgram(const NativePreparedMultiDistinctWindowProgram &) = delete;
    NativePreparedMultiDistinctWindowProgram &operator=(const NativePreparedMultiDistinctWindowProgram &) = delete;
    int64_t ReservedBytes() const;
    const tqex_prepared_multi_distinct_window_spec &Spec() const;
    const vector<tqex_multi_key_count_once_domain> &Domains() const;
private:
    friend class NativeAggregateBackend;
    shared_ptr<NativeAggregateBackend> backend;
    tqex_prepared_multi_distinct_window_state *state;
    decltype(&tqex_prepared_multi_distinct_window_replay) replay;
    decltype(&tqex_prepared_multi_distinct_window_export) export_rows;
    decltype(&tqex_prepared_multi_distinct_window_get_metrics) metrics;
    decltype(&tqex_prepared_multi_distinct_window_destroy) destroy;
    tqex_prepared_multi_distinct_window_spec spec;
    uint64_t snapshot;
    tqex_prepared_multi_distinct_window_metrics admission;
    vector<tqex_multi_key_count_once_domain> domains;
};
} // namespace tqex
} // namespace duckdb
