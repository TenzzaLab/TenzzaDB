// SPDX-License-Identifier: Apache-2.0
// Frozen shared execution types and helper contracts between physical execution
// translation units and legacy scan translation units (strict -std=c++11).
#pragma once

#include "tqex/native_aggregate_backend.hpp"
#include "tqex/native_plan.hpp"
#include "tqex/execution/duckdb_segment_reader.hpp"
#include "tqex/execution/duckdb_storage_stats.hpp"
#include "tqex/execution/gpu_upload_lock.hpp"
#include "tqex/execution/host_column_buffer.hpp"
#include "tqex/execution/prepared_avg_window_sql.hpp"
#include "tqex/execution/prepared_multi_count_window_sql.hpp"
#include "tqex/execution/row_group_pruner.hpp"
#include "tqex/resident_varchar_dictionary_cache.hpp"
#include "tqex_optimizer_hook.hpp"

#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/catalog/catalog_entry/table_catalog_entry.hpp"
#include "duckdb/common/constants.hpp"
#include "duckdb/common/operator/add.hpp"
#include "duckdb/common/operator/subtract.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/common/types/date.hpp"
#include "duckdb/common/types/decimal.hpp"
#include "duckdb/common/types/timestamp.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/execution/execution_context.hpp"
#include "duckdb/function/table_function.hpp"
#include "duckdb/function/table/table_scan.hpp"
#include "duckdb/planner/table_filter.hpp"
#include "duckdb/storage/storage_index.hpp"

#include <cstdint>
#include <utility>
#include <vector>

namespace duckdb {
namespace tqex {

// Public base of TqexExecutionSourceState exposing only the fields/methods
// needed by standalone scan TUs while keeping TqexExecutionSourceState internals private.
struct TqexExecutionSourceStateShared {
    unique_ptr<GlobalTableFunctionState> scan_global_state;
    unique_ptr<NativeScanSpec> tzdb_effective_primary_scan;
    shared_ptr<TqexClientContextState> hook_state_ref;
    bool prefer_owned_text_count = false;
    bool resident_cache_hit = false;
    bool resident_cache_build = false;
    bool varchar_dictionary_hit_mode = false;
    ResidentVarcharDictionaryPolicy varchar_dictionary_policy =
        ResidentVarcharDictionaryPolicy::OFF;

    virtual ~TqexExecutionSourceStateShared() {}
    virtual bool CanReadRawVarchar(const NativePlan &plan) const = 0;
    const NativeScanSpec &EffectivePrimaryScan(const NativeScanSpec &plan_scan) const {
        return tzdb_effective_primary_scan ? *tzdb_effective_primary_scan : plan_scan;
    }
};

struct NativeScanRuntimeState {
    unique_ptr<GlobalTableFunctionState> global_state;
    unique_ptr<LocalTableFunctionState> local_state;
};

struct CompactScanLimit {};

struct CompactKeyLayout {
    idx_t text = 0;
    idx_t number = DConstants::INVALID_INDEX;
    idx_t minute = DConstants::INVALID_INDEX;
    idx_t timestamp_slot = DConstants::INVALID_INDEX;
    idx_t text_request = 0;
    idx_t case_key = DConstants::INVALID_INDEX;
    idx_t distinct_slot = DConstants::INVALID_INDEX;
    vector<idx_t> numbers;
    bool filtered_text = false;
    bool require_fast_text = false;
};

struct GpuFixedCompColSpec {
    StorageIndex col_idx;
    LogicalType col_type;

    GpuFixedCompColSpec() : col_idx(), col_type(LogicalType::INVALID) {}
    GpuFixedCompColSpec(StorageIndex idx, const LogicalType &type)
        : col_idx(idx), col_type(type) {}
};

template <class T>
inline int64_t CheckedGroupedAffineInteger(const NativeGroupedAffineOutputSpec &spec,
                                           int64_t base_value) {
    const auto base = NumericCast<T>(base_value);
    const auto constant = NumericCast<T>(spec.constant);
    T result = 0;
    const auto valid = spec.subtract ? TrySubtractOperator::Operation(base, constant, result)
                                     : TryAddOperator::Operation(base, constant, result);
    if (!valid) {
        throw OutOfRangeException("Overflow in grouped affine determinant %s (%s %s %s)!",
                                  spec.result_type.ToString(), NumericHelper::ToString(base),
                                  spec.subtract ? "-" : "+", NumericHelper::ToString(constant));
    }
    return NumericCast<int64_t>(result);
}

inline int64_t CheckedGroupedAffineInteger(const NativeGroupedAffineOutputSpec &spec,
                                           int64_t base_value) {
    switch (spec.result_type.id()) {
    case LogicalTypeId::TINYINT:
        return CheckedGroupedAffineInteger<int8_t>(spec, base_value);
    case LogicalTypeId::SMALLINT:
        return CheckedGroupedAffineInteger<int16_t>(spec, base_value);
    case LogicalTypeId::INTEGER:
        return CheckedGroupedAffineInteger<int32_t>(spec, base_value);
    case LogicalTypeId::BIGINT:
        return CheckedGroupedAffineInteger<int64_t>(spec, base_value);
    default:
        throw InternalException("native grouped affine output is not a signed fixed-width integer");
    }
}

class TzdbTableHandle;

// Shared helpers exported from physical execution core (exec_core / exec_filter_scan / exec_grouped_agg).
bool ScanFiltersPushed(const NativePlan &plan);
NativeScanRuntimeState CreateNativeScanRuntimeState(ExecutionContext &context,
                                                    const NativeScanSpec &scan,
                                                    TableFilterSet *filters = nullptr,
                                                    bool initialize_local = true);
idx_t NativeScanParallelThreads(const NativePlan &plan, GlobalTableFunctionState *global_state,
                                bool dictionary_coded_string_keys, bool raw_distinct = false);
StorageIndex ResolveLateFetchStorageIndex(TableCatalogEntry &table, const ColumnIndex &column_id);
bool TqexFetchTzdbRowsFast(ClientContext &ctx, const TzdbTableHandle &tz,
                           const std::vector<uint64_t> &rids,
                           const std::vector<uint32_t> &col_ids,
                           const vector<LogicalType> &out_types, DataChunk &out,
                           std::string &err);
void FetchLateMaterializedRows(ExecutionContext &context, DataChunk &output, const NativePlan &plan,
                               const vector<int64_t> &ordered_rowids);
idx_t GroupedKeyCount(const NativePlan &plan);
idx_t GroupedAggregateSourceOffset(const NativePlan &plan);
Value GroupedLiteralOutputValue(const NativePlan &plan, idx_t literal_index);
const LogicalType &GroupedKeyType(const NativePlan &plan, idx_t key_index);
Value GroupedKeyValue(const LogicalType &type, int64_t group_id);

// Opaque morsel helpers isolating sparse_filtered_scan and streamed_text_min_scan from
// NativeScanMorsel / NativeGroupedScanMorsel internals.
void ExecFlushSparseScanChunks(const NativePlan &plan, TqexExecutionSourceStateShared &state,
                               const vector<DataChunk *> &chunks);
bool ExecSmallTextWindowEligible(const NativePlan &plan,
                                 const TqexExecutionSourceStateShared &state);
bool ExecFinishSmallTextMatches(const NativePlan &plan, TqexExecutionSourceStateShared &state,
                                idx_t key_idx, idx_t text_idx,
                                const vector<vector<std::pair<Value, Value>>> &results,
                                DataChunk &output);

} // namespace tqex
} // namespace duckdb
