// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "tqex/execution/prepared_multi_count_window.hpp"
#include "tqex/resident_varchar_dictionary_cache.hpp"
#include "duckdb/common/types/value.hpp"
namespace duckdb {
namespace tqex {
struct NativePlan;
struct NativeStringCaseCategoryCache;
struct NativePreparedMultiCountWindowShape {
    tqex_prepared_multi_count_window_spec spec {}; // key slots are ORIGINAL logical scan sources
    vector<int32_t> key_transforms; // key-aligned RAW or fixed EXTRACT_MINUTE producer
    bool has_key_transforms = false;
    bool has_case_key = false;
    tqex_prepared_multi_count_case_key_spec case_spec {}; // ORIGINAL logical slots
    string output_signature;
};
struct NativePreparedMultiCountWindowCache {
    string signature;
    string reason;
    uint64_t snapshot = 0;
    NativePreparedMultiCountWindowShape shape;
    tqex_prepared_multi_count_case_key_spec physical_case_spec {};
    // Reverse destruction releases native aliases and decoder owners before lease.
    ResidentCacheReservation reservation;
    vector<ResidentVarcharDictionaryHandle> dictionaries; // key-aligned, numeric entries empty
    shared_ptr<NativeStringCaseDictionaryResult> case_dictionary; // alias pins category lease + registry
    shared_ptr<NativePreparedMultiCountWindowProgram> program;
};
// Input retention passes false so OFF/AUTO retain identical raw sidecars.
// AUTO factory admission remains separately checked in TryPrepare below.
bool TryGetPreparedMultiCountWindowShape(const NativePlan &, NativePreparedMultiCountWindowShape &,
                                        bool require_graph_auto = true);
// Caller proves immutable-root/autocommit/read-only complete single batch, or
// explicitly marks ``complete_filtered_input`` to prove the handed batch is
// the dense result of this plan's immutable literal filters. Only successful
// capture, source/domain validation and lease commit publish.
bool TryPreparePreparedMultiCountWindow(const NativePlan &, const NativePreparedMultiCountWindowShape &,
    const tqex_batch_state *, const vector<int32_t> &slots, int32_t raw_column_count, int64_t row_count,
    uint64_t snapshot, vector<ResidentVarcharDictionaryHandle> dictionaries, ResidentCacheLedger &,
    shared_ptr<NativePreparedMultiCountWindowCache> &, string &error,
    const vector<ResidentVarcharDictionaryHandle> *parent_pins = nullptr,
    shared_ptr<NativeStringCaseCategoryCache> *case_category_cache = nullptr,
    bool complete_filtered_input = false);
vector<vector<Value>> ExecutePreparedMultiCountWindowSQL(const NativePlan &,
    const NativePreparedMultiCountWindowShape &, const tqex_batch_state *,
    const NativePreparedMultiCountWindowCache &);
} // namespace tqex
} // namespace duckdb
