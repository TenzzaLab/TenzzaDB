// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "duckdb/common/shared_ptr.hpp"
#include "duckdb/common/vector.hpp"
#include "tqex_prepared_multi_count_window_c_api.h"
namespace duckdb {
namespace tqex {
class NativeAggregateBackend;
class NativeStringCaseDictionaryResult;
class NativePreparedMultiCountWindowProgram {
public:
    NativePreparedMultiCountWindowProgram(shared_ptr<NativeAggregateBackend>,
        tqex_prepared_multi_count_window_state *, decltype(&tqex_prepared_multi_count_window_replay),
        decltype(&tqex_prepared_multi_count_window_export), decltype(&tqex_prepared_multi_count_window_get_metrics),
        decltype(&tqex_prepared_multi_count_window_destroy), const tqex_prepared_multi_count_window_spec &,
        uint64_t, const tqex_prepared_multi_count_window_metrics &,
        vector<tqex_multi_key_count_once_domain>, vector<int32_t>,
        decltype(&tqex_prepared_multi_count_window_get_key_transform_metrics),
        const tqex_prepared_multi_count_key_transform_metrics &);
    ~NativePreparedMultiCountWindowProgram();
    NativePreparedMultiCountWindowProgram(const NativePreparedMultiCountWindowProgram &) = delete;
    NativePreparedMultiCountWindowProgram &operator=(const NativePreparedMultiCountWindowProgram &) = delete;
    int64_t ReservedBytes() const;
    const tqex_prepared_multi_count_window_spec &Spec() const;
    const vector<tqex_multi_key_count_once_domain> &Domains() const;
    const vector<int32_t> &KeyTransforms() const;
    const tqex_prepared_multi_count_key_transform_metrics &KeyTransformMetrics() const;
    const tqex_prepared_multi_count_case_key_spec *CaseSpec() const;
    // Retains the original alias owner, including its category lease and registry pin.
    const shared_ptr<NativeStringCaseDictionaryResult> &CaseDictionary() const;
    const tqex_prepared_multi_count_case_metrics &CaseMetrics() const;
private:
    friend class NativeAggregateBackend;
    shared_ptr<NativeAggregateBackend> backend;
    tqex_prepared_multi_count_window_state *state;
    decltype(&tqex_prepared_multi_count_window_replay) replay;
    decltype(&tqex_prepared_multi_count_window_export) export_rows;
    decltype(&tqex_prepared_multi_count_window_get_metrics) metrics;
    decltype(&tqex_prepared_multi_count_window_destroy) destroy;
    tqex_prepared_multi_count_window_spec spec;
    uint64_t snapshot;
    tqex_prepared_multi_count_window_metrics admission;
    vector<tqex_multi_key_count_once_domain> domains;
    vector<int32_t> key_transforms;
    decltype(&tqex_prepared_multi_count_window_get_key_transform_metrics) key_transform_metrics;
    tqex_prepared_multi_count_key_transform_metrics transform_admission;
    bool has_case = false;
    tqex_prepared_multi_count_case_key_spec case_spec {};
    tqex_multi_key_count_once_domain case_source_domain {};
    decltype(&tqex_prepared_multi_count_window_get_case_metrics) case_metrics = nullptr;
    tqex_prepared_multi_count_case_metrics case_admission {};
    shared_ptr<NativeStringCaseDictionaryResult> case_dictionary;
};
} // namespace tqex
} // namespace duckdb
