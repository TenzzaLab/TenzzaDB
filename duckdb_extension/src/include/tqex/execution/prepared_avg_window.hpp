// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "duckdb/common/shared_ptr.hpp"
#include "duckdb/common/vector.hpp"
#include "tqex_prepared_avg_window_c_api.h"

namespace duckdb {
namespace tqex {
class NativeAggregateBackend;
class NativeStringDictionaryProgram;

// The caller serializes state use and retains a lease for ReservedBytes().
// A producer LUT also retained by the dictionary needs dictionary-lifetime
// charging; this program's lease cannot replace that independent ownership.
class NativePreparedAvgWindowProgram {
public:
    NativePreparedAvgWindowProgram(shared_ptr<NativeAggregateBackend>,
        shared_ptr<NativeStringDictionaryProgram>, tqex_prepared_avg_window_state *,
        decltype(&tqex_prepared_avg_window_replay), decltype(&tqex_prepared_avg_window_export),
        decltype(&tqex_prepared_avg_window_get_metrics), decltype(&tqex_prepared_avg_window_get_value_domain),
        decltype(&tqex_prepared_avg_window_destroy), const tqex_prepared_avg_window_spec &,
        uint64_t, const tqex_prepared_avg_window_metrics &, const tqex_dictionary_domain &);
    ~NativePreparedAvgWindowProgram();
    NativePreparedAvgWindowProgram(const NativePreparedAvgWindowProgram &) = delete;
    NativePreparedAvgWindowProgram &operator=(const NativePreparedAvgWindowProgram &) = delete;
    int64_t ReservedBytes() const;
    const tqex_prepared_avg_window_spec &Spec() const;
    const tqex_dictionary_domain &SourceDomain() const;
private:
    friend class NativeAggregateBackend;
    shared_ptr<NativeAggregateBackend> backend;
    shared_ptr<NativeStringDictionaryProgram> source_dictionary;
    tqex_prepared_avg_window_state *state;
    decltype(&tqex_prepared_avg_window_replay) replay;
    decltype(&tqex_prepared_avg_window_export) export_rows;
    decltype(&tqex_prepared_avg_window_get_metrics) metrics;
    decltype(&tqex_prepared_avg_window_get_value_domain) value_domain;
    decltype(&tqex_prepared_avg_window_destroy) destroy;
    tqex_prepared_avg_window_spec spec;
    uint64_t snapshot;
    tqex_prepared_avg_window_metrics admission;
    tqex_dictionary_domain domain;
};
} // namespace tqex
} // namespace duckdb
