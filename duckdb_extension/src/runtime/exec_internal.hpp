// SPDX-License-Identifier: Apache-2.0
// Internal cross-TU execution types, states, and helper contracts (strict -std=c++11).
#pragma once

#include "tqex/physical_tqex_execution.hpp"
#include "runtime/exec_shared_types.hpp"
#include "runtime/legacy_scans/legacy_scan_decl.hpp"
#include "storage/tzdb_duck_bridge.hpp"
#include "tqex_compact_case_key.hpp"

#include "tqex/native_aggregate_backend.hpp"
#include "tqex/execution/host_column_buffer.hpp"
#include "tqex/execution/resident_batch.hpp"
#include "tqex/execution/grouped_window.hpp"
#include "tqex/execution/grouped_distinct_window.hpp"
#include "tqex/execution/prepared_count_window_sql.hpp"
#include "tqex/execution/prepared_multi_count_window_sql.hpp"
#include "tqex/execution/prepared_multi_distinct_window_sql.hpp"
#include "tqex/execution/prepared_avg_window_sql.hpp"
#include "tqex/execution/prepared_ungrouped_aggregate_sql.hpp"
#include "tqex/execution/prepared_temporal_count_window_sql.hpp"
#include "tqex/execution/string_case_category_cache.hpp"
#include "tqex/native_phase_scope.hpp"
#include "tqex/execution/small_grouped_window.hpp"
#include "tqex/execution/numeric_order_rank_cache.hpp"
#include "tqex/execution/exact_code_domain.hpp"
#include "tqex/execution/numeric_filter_graph_cache.hpp"
#include "tqex/execution/row_topn_window.hpp"
#include "tqex/execution/scan_lifecycle.hpp"
#include "tqex/resident_varchar_dictionary_cache.hpp"
#include "tqex_optimizer_hook.hpp"
#include "tqex/execution/gpu_upload_lock.hpp"
#include "tqex/execution/duckdb_storage_stats.hpp"

#include "duckdb/function/table_function.hpp"
#include "duckdb/function/partition_stats.hpp"
#include "duckdb/function/scalar/string_common.hpp"
#include "duckdb/function/table/table_scan.hpp"
#include "duckdb/catalog/catalog.hpp"
#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/catalog/catalog_entry/table_catalog_entry.hpp"
#include "duckdb/common/constants.hpp"
#include "duckdb/common/operator/add.hpp"
#include "duckdb/common/operator/subtract.hpp"
#include "duckdb/common/types/date.hpp"
#include "duckdb/common/types/decimal.hpp"
#include "duckdb/common/types/timestamp.hpp"
#include "duckdb/common/vector_operations/vector_operations.hpp"
#include "duckdb/planner/filter/constant_filter.hpp"
#include "duckdb/planner/filter/conjunction_filter.hpp"
#include "duckdb/planner/filter/null_filter.hpp"
#include "duckdb/execution/partition_info.hpp"
#include "duckdb/planner/filter/dynamic_filter.hpp"
#include "duckdb/planner/filter/expression_filter.hpp"
#include "duckdb/planner/filter/optional_filter.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/main/attached_database.hpp"
#include "duckdb/storage/data_table.hpp"
#include "duckdb/storage/statistics/numeric_stats.hpp"
#include "duckdb/storage/storage_index.hpp"
#include "duckdb/storage/table/scan_state.hpp"
#include "duckdb/storage/table/row_group.hpp"
#include "duckdb/storage/table/row_group_collection.hpp"
#include "duckdb/storage/table/column_segment.hpp"
#include "duckdb/storage/storage_manager.hpp"
#include "duckdb/storage/table/column_segment_tree.hpp"
#include "duckdb/function/compression_function.hpp"
#include "duckdb/transaction/duck_transaction.hpp"
#include "duckdb/transaction/local_storage.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include "duckdb/parallel/task_scheduler.hpp"
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <functional>
#include <mutex>
#include <numeric>
#include <thread>
#include <unordered_map>
#include <unordered_set>


namespace duckdb {
namespace tqex {
class CompressedStorageSource;
namespace exec_detail {

constexpr int64_t NATIVE_GROUPED_UPDATE_MANY_AUTO_MAX_CAPACITY = 4096;
constexpr idx_t NATIVE_SCAN_MORSEL_ROWS = 2ULL * 1024ULL * 1024ULL;
constexpr idx_t NATIVE_STAGE_SCAN_MORSEL_ROWS = 8ULL * 1024ULL * 1024ULL;
// Numeric group discovery has no string-byte guard and its resident merge is
// linear in the discovered domain, so a larger row target amortizes the merge
// and per-morsel selection work. The value is tuned so the growing domain
// still fits comfortably beside the scan's host and device buffers.
constexpr idx_t NATIVE_GROUPED_NUMERIC_MORSEL_ROWS =
    4ULL * 1024ULL * 1024ULL;
// Raw composite VARCHAR grouping can replay a multi-morsel resident input, so
// admit a bounded TPC-H-sized table instead of the single-morsel numeric cap.
constexpr idx_t NATIVE_GROUPED_RESIDENT_MAX_ROWS = 16ULL * 1024ULL * 1024ULL;
constexpr idx_t NATIVE_ORDERED_STRING_MORSEL_ROWS =
    2ULL * 1024ULL * 1024ULL;
// Parallel scan workers accumulate this many rows before handing a batch to
// the consumer, so a morsel can overshoot its row target by one batch.
constexpr idx_t NATIVE_PARALLEL_SCAN_BATCH_ROWS = 32ULL * 1024ULL;
constexpr idx_t NATIVE_STRING_MORSEL_BYTES = 64ULL * 1024ULL * 1024ULL;
constexpr idx_t NATIVE_JOIN_BUILD_MAX_ROWS = 4ULL * 1024ULL * 1024ULL;
constexpr idx_t NATIVE_GROUPED_STRING_OUTPUT_MAX_ROWS = 4096;
constexpr idx_t NATIVE_GROUPED_COMPOSITE_OUTPUT_MAX_ROWS = 4096;

class TqexExecutionSourceState;

struct NativeVarcharDictionaryExecutionRequest {
    explicit NativeVarcharDictionaryExecutionRequest(
        const NativeVarcharDictionaryRequest &request_p)
        : request(request_p) {
    }

    NativeVarcharDictionaryRequest request;
    ResidentVarcharDictionaryKey key;
    ResidentVarcharDictionaryHandle handle;
    ResidentVarcharDictionaryBuildLease build_lease;
    shared_ptr<NativeStringDictionaryProgram> builder;
    int64_t scanned_rows = 0;
    bool eligible = false;
};

void ReleaseFilteredResidentInput(CachedResidentBatch &item, NativeAggregateBackend *backend);

struct ResidentUngroupedCacheEntry {
    ResidentUngroupedCacheEntry(
        string key_p, shared_ptr<NativeAggregateBackend> backend_p,
        weak_ptr<TqexClientContextState> owner_p,
        vector<ResidentVarcharDictionaryHandle> pinned_dictionaries_p)
        : key(std::move(key_p)), backend(std::move(backend_p)),
          owner(std::move(owner_p)),
          pinned_dictionaries(std::move(pinned_dictionaries_p)) {
    }

    ~ResidentUngroupedCacheEntry() {
        Clear();
    }

    void Clear() {
        grouped_topn_pipeline.reset();
        grouped_topn_pipeline_reservation.Reset();
        if (backend) {
            for (auto &item : batches) {
                ReleaseFilteredResidentInput(item, backend.get());
                item.numeric_filter_graph.reset();
                item.prepared_multi_distinct_window.reset();
                item.prepared_avg_window.reset();
                item.prepared_ungrouped_aggregate.reset();
                backend->DestroyBatch(item.batch);
                item.batch = nullptr;
            }
        }
        batches.clear();
        byte_size = 0;
        complete = false;
    }

    string key;
    shared_ptr<NativeAggregateBackend> backend;
    weak_ptr<TqexClientContextState> owner;
    // Dictionary payload is charged by its registry reservation.  Holding the
    // publication handle here only pins the immutable domain for cached
    // code-only sidecars; it must not be counted again in byte_size.
    vector<ResidentVarcharDictionaryHandle> pinned_dictionaries;
    shared_ptr<NativeGroupedTopNPipelineProgram> grouped_topn_pipeline;
    tqex_grouped_topn_pipeline_metrics grouped_topn_pipeline_metrics {};
    ResidentCacheReservation grouped_topn_pipeline_reservation;
    vector<CachedResidentBatch> batches;
    idx_t byte_size = 0;
    bool complete = false;
};

struct GroupedTopNPipelineQualification {
    bool eligible = false;
    string reason = "DISABLED";
    NativeGroupedTopNPipelineShape shape;
    tqex_grouped_topn_pipeline_spec spec {};
    string cache_suffix;
};

struct NumericPairCountWindowQualification {
    bool eligible = false;
    string reason = "DISABLED";
    NativeNumericPairCountWindowShape shape;
    tqex_numeric_pair_count_window_spec spec {};
};

struct MultiKeyCountOnceQualification {
    bool eligible = false;
    string reason = "DISABLED";
    NativeMultiKeyCountOnceShape shape;
    tqex_multi_key_count_once_spec spec {};
};

struct TemporalMinuteCountQualification {
    bool eligible = false;
    string reason = "DISABLED";
    NativeTemporalMinuteCountShape shape;
};

struct CachedJoinedAggregateBatch {
    CachedJoinedAggregateBatch(tqex_batch_state *batch_p,
                               int32_t raw_column_count_p,
                               idx_t byte_size_p,
                               ResidentCacheReservation reservation_p)
        : batch(batch_p), raw_column_count(raw_column_count_p),
          byte_size(byte_size_p), reservation(std::move(reservation_p)) {
    }

    tqex_batch_state *batch = nullptr;
    int32_t raw_column_count = 0;
    idx_t byte_size = 0;
    ResidentCacheReservation reservation;
};

struct ResidentJoinedAggregateCacheEntry {
    ResidentJoinedAggregateCacheEntry(
        string key_p, shared_ptr<NativeAggregateBackend> backend_p,
        weak_ptr<TqexClientContextState> owner_p)
        : key(std::move(key_p)), backend(std::move(backend_p)),
          owner(std::move(owner_p)) {
    }

    ~ResidentJoinedAggregateCacheEntry() {
        Clear();
    }

    void Clear() {
        if (backend) {
            for (auto &item : batches) {
                if (item.batch) {
                    backend->DestroyBatch(item.batch);
                    item.batch = nullptr;
                }
            }
        }
        batches.clear();
        byte_size = 0;
        complete = false;
    }

    string key;
    shared_ptr<NativeAggregateBackend> backend;
    weak_ptr<TqexClientContextState> owner;
    vector<CachedJoinedAggregateBatch> batches;
    idx_t byte_size = 0;
    bool complete = false;
};

struct CachedStageScanMorsel {
    CachedStageScanMorsel(tqex_batch_state *batch_p,
                          vector<int32_t> resident_slots_p,
                          idx_t byte_size_p, int32_t raw_column_count_p,
                          int64_t row_count_p,
                          ResidentCacheReservation reservation_p)
        : batch(batch_p), resident_slots(std::move(resident_slots_p)),
          byte_size(byte_size_p), raw_column_count(raw_column_count_p),
          row_count(row_count_p), reservation(std::move(reservation_p)) {
    }
    tqex_batch_state *batch = nullptr;
    vector<int32_t> resident_slots;
    idx_t byte_size = 0;
    int32_t raw_column_count = 0;
    int64_t row_count = 0;
    ResidentCacheReservation reservation;
};

struct ResidentStageGraphCacheEntry {
    ResidentStageGraphCacheEntry(
        string key_p, shared_ptr<NativeAggregateBackend> backend_p,
        weak_ptr<TqexClientContextState> owner_p)
        : key(std::move(key_p)), backend(std::move(backend_p)),
          owner(std::move(owner_p)) {
    }
    ~ResidentStageGraphCacheEntry() {
        Clear();
    }
    void Clear() {
        if (backend) {
            for (auto &stage : stages) {
                for (auto &morsel : stage.second) {
                    if (morsel.batch) {
                        backend->DestroyBatch(morsel.batch);
                        morsel.batch = nullptr;
                    }
                }
            }
        }
        stages.clear();
        completed_stages.clear();
        byte_size = 0;
        complete = false;
    }
    string key;
    shared_ptr<NativeAggregateBackend> backend;
    weak_ptr<TqexClientContextState> owner;
    std::unordered_map<NativeStageId, vector<CachedStageScanMorsel>> stages;
    std::unordered_set<NativeStageId> completed_stages;
    idx_t byte_size = 0;
    bool complete = false;
};

struct NativeFilterClauseStorage {
    int32_t int32_value = 0;
    int64_t int64_value = 0;
    float float32_value = 0;
    double float64_value = 0;
    vector<int32_t> int32_values;
    vector<int64_t> int64_values;
    vector<float> float32_values;
    vector<double> float64_values;
};

class NativeBatchGuard {
public:
    NativeBatchGuard(shared_ptr<NativeAggregateBackend> backend_p, idx_t row_count)
        : backend(std::move(backend_p)), batch(backend->CreateBatch(row_count)) {
    }

    ~NativeBatchGuard() {
        backend->DestroyBatch(batch);
    }

    tqex_batch_state *Get() const {
        return batch;
    }

    tqex_batch_state *Release() {
        auto result = batch;
        batch = nullptr;
        return result;
    }

private:
    shared_ptr<NativeAggregateBackend> backend;
    tqex_batch_state *batch;
};

struct NativeBatchOwnership {
    shared_ptr<NativeAggregateBackend> backend;
    tqex_batch_state *batch = nullptr;

    ~NativeBatchOwnership() {
        if (backend && batch) {
            backend->DestroyBatch(batch);
        }
    }
};

class NativeStageResidentSlots {
public:
    explicit NativeStageResidentSlots(const NativeStageGraph &graph) {
        slots.assign(NumericCast<idx_t>(graph.Budget().max_slots), -1);
    }

    void Assign(NativeSlotId logical_slot, int32_t resident_slot,
                const char *label) {
        if (logical_slot >= slots.size() || resident_slot < 0) {
            throw InternalException(
                "native stage %s slot mapping is out of range", label);
        }
        if (slots[logical_slot] >= 0) {
            throw InternalException(
                "native stage %s assigns a logical slot more than once", label);
        }
        slots[logical_slot] = resident_slot;
    }

    int32_t Require(NativeSlotId logical_slot, const char *label) const {
        if (logical_slot >= slots.size() || slots[logical_slot] < 0) {
            throw InternalException(
                "native stage %s logical slot is not resident", label);
        }
        return slots[logical_slot];
    }

    template <class SLOT_CONTAINER>
    vector<int32_t> RequireAll(const SLOT_CONTAINER &logical_slots,
                               const char *label) const {
        vector<int32_t> result;
        result.reserve(logical_slots.size());
        for (auto slot : logical_slots) {
            result.push_back(Require(slot, label));
        }
        return result;
    }

private:
    vector<int32_t> slots;
};

struct NativeStageInputPipeline {
    NativeStageInputPipeline(const NativeStageNode *scan_p,
                             const NativeStageNode *evaluate_p)
        : scan(scan_p), evaluate(evaluate_p) {
    }

    const NativeStageNode *scan;
    const NativeStageNode *evaluate;
};

struct NativeStageGroupedFirstSliceShape {
    int64_t count_specs = 0;
    int64_t integer_sum_specs = 0;
    int64_t integer_minmax_specs = 0;
    int64_t distinct_specs = 0;
};

extern mutex resident_ungrouped_cache_lock;
extern ResidentUngroupedCacheEntry *resident_ungrouped_cache;
extern mutex resident_joined_aggregate_cache_lock;
extern ResidentJoinedAggregateCacheEntry *resident_joined_aggregate_cache;
extern mutex resident_stage_graph_cache_lock;
extern ResidentStageGraphCacheEntry *resident_stage_graph_cache;

class TqexExecutionSourceState : public GlobalSourceState, public TqexExecutionSourceStateShared {
public:
    TqexExecutionSourceState(ClientContext &context, const NativePlan &plan, const shared_ptr<TqexClientContextState> &hook_state);
    static bool VarcharDictionaryHandleMatches( const NativePlan &plan, const ResidentVarcharDictionaryHandle &handle);
    void InitializeVarcharDictionaryRequests(ClientContext &context, const NativePlan &plan);
    void InitializeVarcharDictionaryBuilders(const NativePlan &plan);
    bool CanOmitVarcharRaw( const NativePlan &plan, const NativeVarcharDictionaryRequest &request) const;
    bool CanUseStringCaseDictionary(const NativePlan &plan) const;
    bool CanUseDirectGroupedDictionaryKeys(const NativePlan &plan) const;
    bool DictionaryCodedGroupKeysAvailable(const NativePlan &plan) const;
    bool CanUseResidentCacheForCurrentDictionaries( const NativePlan &plan) const;
    vector<ResidentVarcharDictionaryHandle> PinnedVarcharDictionaries() const;
    bool CanAdoptResidentBatch( bool cache_backed_dictionary_sidecars = false) const;
    void UpdateUngroupedAggregates( const NativePlan &plan, const tqex_batch_state *batch, const vector<int32_t> &resident_slots, const vector<int64_t> *exact_string_distinct_cardinality = nullptr);
    const NativeVarcharDictionaryExecutionRequest * WarmVarcharDictionaryRequest(idx_t output_source) const;
    vector<ResidentQueryLiveReservation> PrepareVarcharDictionaryBatch( const NativePlan &plan, tqex_batch_state *batch, vector<int32_t> &resident_slots, int64_t row_count, const vector<int64_t> &request_string_bytes, idx_t current_unreserved_query_live_bytes, bool *all_full_range_cache_backed = nullptr);
    void CompleteVarcharDictionaryBuilds(const NativePlan &plan);
    void HandleVarcharDictionaryBuildFailure( NativeVarcharDictionaryExecutionRequest &runtime, const string &detail);
    void EnsureDeferredProgramsPrepared(const NativePlan &plan);
    void InitializeUngroupedAggregateState(const NativePlan &plan);
    void InitializeGenericGroupedState(const NativePlan &plan);
    ~TqexExecutionSourceState() override;
    bool AdoptResidentBatch(tqex_batch_state *batch, vector<int32_t> resident_slots, idx_t byte_size, int32_t raw_column_count, int64_t row_count);
    void MaybePrewarmPreparedMultiCountWindow(const NativePlan &plan);
    // Ordinary warm input boundary shared by every prepared window family: raw
    // columns only, selection reset, then this plan's predicates.
    void ReplayPreparedPredicates(const NativePlan &plan, CachedResidentBatch &cached);
    // Encodes the immutable literal predicate this dense input would hold.
    // Empty when the predicate cannot be encoded or its inputs are unmapped.
    string FilteredResidentInputSignature( const NativePlan &plan, const CachedResidentBatch &cached) const;
    // Materializes the rows this plan's immutable literal predicates select and
    // prepares the multi COUNT program over that dense child batch. Built at
    // most once per predicate and reused by every later replay of it, so the
    // whole-scan column truncate, selection reset and predicate pass that the
    // ordinary warm path repeats disappear. The prepared programs still run on
    // every replay: this is a materialized predicate selection, not a result.
    bool TryBuildFilteredResidentInput(const NativePlan &plan, CachedResidentBatch &cached);
    void MaybePrewarmPreparedMultiDistinctWindow(const NativePlan &plan);
    void MaybePrewarmPreparedAvgWindow(const NativePlan &plan);
    void MaybePrepareGroupedTopNPipeline( const NativePlan &plan, tqex_batch_state *batch, const vector<int32_t> &resident_slots, int64_t row_count, bool dictionary_full_range_cache_backed);
    void MaybePrewarmPreparedUngroupedAggregate(ClientContext &context, const NativePlan &plan);
    void CompleteResidentCacheBuild();
    const vector<CachedStageScanMorsel> *CachedStageScan( NativeStageId stage_id) const;
    bool AdoptStageScanMorsel(NativeStageId stage_id, tqex_batch_state *batch, vector<int32_t> resident_slots, idx_t byte_size, int32_t raw_column_count, int64_t row_count);
    void CompleteStageScan(NativeStageId stage_id);
    void CompleteStageCacheBuild(const NativePlan &plan);
    idx_t StageCachePayloadBytes() const;
    bool AdoptJoinedAggregateBatch(tqex_batch_state *batch, int32_t raw_column_count, idx_t byte_size);
    void CompleteJoinedAggregateCacheBuild();
    bool emitted;
    bool filtered_scan_pruned_empty = false;
    bool tried_sparse_parallel_scan = false;
    bool fast_min_max_from_storage = false;
    vector<Value> fast_min_max_values;
    bool prepared_ungrouped_candidate = false;
    bool prepared_ungrouped_enabled = false;
    NativePreparedUngroupedAggregateShape prepared_ungrouped_shape;
    bool CanReadRawVarchar(const NativePlan &plan) const override;
    bool CanPreferRawTimestampWindow(const NativePlan &plan) const;
    void PublishStorageBound(const Value &value, bool descending);
    shared_ptr<DynamicFilterData> window_storage_bound;
    unique_ptr<TableFilterSet> window_scan_filters;
    NativeQueryBackend aggregate_backend;
    tqex_aggregate_state *aggregate_state;
    shared_ptr<NativeGroupedAggregateProgram> grouped_state;
    bool grouped_dictionary_count_once_enabled = false;
    bool grouped_dictionary_count_once_consumed = false;
    NativeDictionaryGroupedCountView grouped_dictionary_count_once_rows;
    NativeStringDictionarySelectedValues grouped_dictionary_count_once_keys;
    idx_t grouped_dictionary_count_once_output_end = 0;
    bool grouped_numeric_pair_count_window_enabled = false;
    bool grouped_numeric_pair_count_window_consumed = false;
    NativeNumericPairCountWindowView grouped_numeric_pair_count_window_rows;
    idx_t grouped_numeric_pair_count_window_output_end = 0;
    bool grouped_window_enabled = false;
    bool grouped_distinct_window_enabled = false;
    bool prepared_count_window_candidate = false;
    bool prepared_multi_count_input_candidate = false;
    bool prepared_multi_count_window_candidate = false;
    bool prepared_multi_count_window_enabled = false;
    NativePreparedMultiCountWindowShape prepared_multi_count_window_shape;
    // Optional dense replay input for the prepared multi COUNT warm path.
    bool filtered_resident_input_swap = false;
    bool prepared_multi_distinct_window_candidate = false;
    bool prepared_multi_distinct_input_candidate = false;
    bool prepared_multi_distinct_window_enabled = false;
    NativePreparedMultiDistinctWindowShape prepared_multi_distinct_window_shape;
    bool prepared_avg_input_candidate = false;
    bool prepared_avg_window_enabled = false;
    NativePreparedAvgWindowShape prepared_avg_window_shape;
    bool prepared_count_window_enabled = false;
    NativePreparedCountWindowShape prepared_count_window_shape;
    bool grouped_window_executed = false;
    NativeGroupedWindowShape grouped_window_shape;
    vector<vector<Value>> grouped_window_columns;
    bool grouped_multi_key_count_once_enabled = false;
    bool grouped_multi_key_count_once_consumed = false;
    NativeMultiKeyCountOnceView grouped_multi_key_count_once_rows;
    vector<NativeStringCaseSelectedValues>
        grouped_multi_key_case_values;
    vector<NativeStringDictionarySelectedValues>
        grouped_multi_key_dictionary_values;
    idx_t grouped_multi_key_count_once_output_end = 0;
    bool grouped_temporal_minute_count_enabled = false;
    bool grouped_temporal_minute_count_consumed = false;
    NativeTemporalCountOnceView grouped_temporal_minute_count_rows;
    idx_t grouped_temporal_minute_count_output_end = 0;
    bool grouped_dictionary_distinct_once_enabled = false;
    shared_ptr<NativeGroupedDictionaryDistinctOnceResult>
        grouped_dictionary_distinct_once_result;
    NativeDictionaryGroupedCountView grouped_dictionary_distinct_once_rows;
    NativeStringDictionarySelectedValues grouped_dictionary_distinct_once_keys;
    idx_t grouped_dictionary_distinct_once_output_end = 0;
    bool grouped_unique_count_enabled = false;
    shared_ptr<NativeGroupKeyUniqueCountProgram> grouped_unique_count_program;
    NativeGroupKeyUniqueCountView grouped_unique_count_rows;
    idx_t grouped_unique_count_output_end = 0;
    bool grouped_distinct_once_enabled = false;
    shared_ptr<NativeGroupedDistinctOnceResult> grouped_distinct_once_result;
    NativeGroupedDistinctOnceView grouped_distinct_once_rows;
    idx_t grouped_distinct_once_output_end = 0;
    vector<shared_ptr<NativeGroupedStringMinProgram>> grouped_string_min_programs;
    vector<NativeSelectedGroupedStrings> grouped_string_min_results;
    shared_ptr<NativeGroupKeyProgram> grouped_group_key_program;
    shared_ptr<NativeCompositeGroupKeyProgram> grouped_composite_group_key_program;
    bool grouped_string_case_dictionary_enabled = false;
    bool grouped_direct_dictionary_keys_enabled = false;
    shared_ptr<NativeStringCaseDictionaryResult>
        grouped_string_case_dictionary_result;
    shared_ptr<NativeFilterProgram> grouped_filter_program;
    vector<shared_ptr<NativeStringProgram>> grouped_string_filter_programs;
    bool grouped_prepared = false;
    bool generic_grouped_deferred = false;
    bool ungrouped_aggregate_deferred = false;
    bool grouped_finished = false;
    idx_t grouped_finalized_group_count = 0;
    vector<int64_t> grouped_group_values;
    NativeDenseStringKeys grouped_string_group_values;
    idx_t grouped_string_output_count = 0;
    vector<NativeDenseCompositeComponent> grouped_composite_group_values;
    idx_t grouped_composite_output_count = 0;
    idx_t grouped_encoded_output_count = 0;
    int64_t grouped_null_group_id = -1;
    vector<tqex_grouped_aggregate_result> grouped_results;
    vector<int64_t> grouped_sort_indices;
    idx_t grouped_output_offset = 0;
    GroupedTopNPipelineQualification grouped_topn_pipeline_qualification;
    NumericPairCountWindowQualification
        numeric_pair_count_window_qualification;
    MultiKeyCountOnceQualification multi_key_count_once_qualification;
    TemporalMinuteCountQualification temporal_minute_count_qualification;
    bool grouped_topn_pipeline_hit = false;
    vector<tqex_grouped_topn_pipeline_row> grouped_topn_pipeline_rows;
    vector<NativeHostColumnBuffer> grouped_order_candidate_columns;
    bool stage_materialized = false;
    idx_t stage_output_offset = 0;
    vector<vector<Value>> stage_output_columns;
    vector<tqex_aggregate_result> aggregate_results;
    vector<shared_ptr<NativeStringDistinctProgram>> string_distinct_programs;
    vector<shared_ptr<NativeDecimalProductSumProgram>> decimal_product_sum_programs;
    shared_ptr<NativeLinearAggregateProgram> linear_aggregate_program;
    vector<tqex_linear_aggregate_result> linear_aggregate_results;
    bool filtered_scan_exhausted = false;
    idx_t numeric_filter_graph_attempts = 0;
    idx_t numeric_filter_graph_hits = 0;
    idx_t numeric_filter_graph_replays = 0;
    idx_t filtered_output_offset = 0;
    vector<vector<Value>> filtered_output_columns;
    bool ordered_scan_exhausted = false;
    bool ordered_scan_prepared = false;
    idx_t ordered_output_offset = 0;
    vector<int64_t> ordered_sorted_indices;
    vector<NativeHostColumnBuffer> ordered_candidate_columns;
    idx_t ordered_candidate_runs = 0;
    shared_ptr<NativeRowTopNProgram> ordered_row_topn_program;
    bool ordered_row_window_used = false;
    ResidentQueryLiveReservation ordered_row_window_output_lease;
    vector<NativeRowTopNOutputColumn> ordered_row_topn_outputs;
    int64_t ordered_row_topn_count = 0;
    tqex_batch_state *joined_build_batch = nullptr;
    vector<int32_t> joined_build_slots;
    shared_ptr<NativePersistentHashJoinProgram> joined_persistent_hash_program;
    int64_t joined_persistent_build_rows = 0;
    int64_t joined_persistent_build_capacity = 0;
    int64_t joined_persistent_index_runs = 0;
    int64_t joined_persistent_probe_rows = 0;
    int64_t joined_persistent_output_rows = 0;
    vector<shared_ptr<NativeStringProgram>> joined_string_bool_programs;
    vector<shared_ptr<NativeDecimalAffineProductSumProgram>> joined_decimal_programs;
    vector<tqex_decimal_affine_product_sum_result> joined_decimal_results;
    unique_lock<mutex> resident_cache_guard;
    ResidentUngroupedCacheEntry *resident_cache_entry = nullptr;
    bool resident_cache_disabled = false;
    unique_lock<mutex> joined_cache_guard;
    ResidentJoinedAggregateCacheEntry *joined_cache_entry = nullptr;
    bool joined_cache_hit = false;
    bool joined_cache_build = false;
    bool joined_cache_disabled = false;
    unique_lock<mutex> stage_cache_guard;
    ResidentStageGraphCacheEntry *stage_cache_entry = nullptr;
    bool stage_cache_hit = false;
    bool stage_cache_build = false;
    bool stage_cache_disabled = false;
    shared_ptr<ResidentVarcharDictionaryRegistry>
        varchar_dictionary_registry;
    shared_ptr<ResidentCacheLedger> varchar_dictionary_ledger;
    vector<unique_ptr<NativeVarcharDictionaryExecutionRequest>>
        varchar_dictionary_requests;
};

class TqexExecutionLocalSourceState : public LocalSourceState {
public:
    TqexExecutionLocalSourceState(ExecutionContext &context,
                                  TqexExecutionSourceState &global_state,
                                  const NativePlan &plan) {
        // These operators try a separate snapshot cursor before consuming the primary one,
        // or execute directly via the compressed-domain CPU .tzdb executor without a primary scan.
        deferred = plan.cpu_small_tzdb_eligible ||
                   (plan.kind == NativePlanKind::GROUPED_AGGREGATE_SCAN &&
                    (global_state.generic_grouped_deferred || plan.string_filters.size() == 2)) ||
                   (plan.kind == NativePlanKind::UNGROUPED_AGGREGATE_SCAN &&
                    global_state.ungrouped_aggregate_deferred);
        if (!deferred) Initialize(context, global_state, plan);
    }

    void EnsureInitialized(ExecutionContext &context, TqexExecutionSourceState &global_state, const NativePlan &plan) {
        if (deferred) Initialize(context, global_state, plan);
        deferred = false;
    }

    unique_ptr<LocalTableFunctionState> scan_local_state;
private:
    bool deferred = false;
    void Initialize(ExecutionContext &context, TqexExecutionSourceState &global_state, const NativePlan &plan) {
        if (!plan.cpu_small_tzdb_eligible &&
            !global_state.filtered_scan_pruned_empty &&
            !global_state.fast_min_max_from_storage &&
            NeedsPrimaryScanInitialization(plan.kind, global_state.resident_cache_hit)) {
            const auto &scan = global_state.EffectivePrimaryScan(*plan.scan);
            if (scan.function.init_local && global_state.scan_global_state) {
                TableFunctionInitInput input(scan.bind_data.get(), scan.column_ids,
                                             scan.projection_ids, global_state.window_scan_filters ? global_state.window_scan_filters.get() : scan.table_filters.get());
                scan_local_state = scan.function.init_local(context, input,
                                                            global_state.scan_global_state.get());
            }
        }
    }

};

class ParallelChunkScan {
public:
    ParallelChunkScan(ExecutionContext &context, const NativeScanSpec &scan, GlobalTableFunctionState *global_state, idx_t thread_count, LocalTableFunctionState *seed_local_state, bool own_raw_strings, const NativeOrderedSortKeySpec *prune_key = nullptr, const Value *prune_bound = nullptr, TableFilterSet *scan_filters = nullptr, idx_t fold_slot = DConstants::INVALID_INDEX, bool batch_filtered_strings = false, bool binary_nonempty_window = false);
    ~ParallelChunkScan();
    void PublishBound(const Value &value);
    // The returned chunk stays valid until the next call.
    DataChunk *Next();
private:
    static constexpr idx_t BATCH_TARGET_ROWS =
        NATIVE_PARALLEL_SCAN_BATCH_ROWS;
    // A scan call can return a full standard vector, so leave room for the
    // final append that crosses the target.
    static constexpr idx_t BATCH_CAPACITY =
        BATCH_TARGET_ROWS + 4096;
    void AppendBatchChunk(DataChunk &batch, DataChunk &source);
    void WorkerBatch(LocalTableFunctionState *local_state);
    void Worker(bool use_seed);
    ExecutionContext &context_;
    const NativeScanSpec &scan_;
    GlobalTableFunctionState *global_state_;
    LocalTableFunctionState *seed_local_state_;
    TableFilterSet *scan_filters_;
    const NativeOrderedSortKeySpec *prune_key_;
    Value prune_bound_;
    std::mutex bound_mutex_;
    std::atomic<idx_t> bound_version_{0};
    std::mutex mutex_;
    std::condition_variable cv_free_;
    std::condition_variable cv_ready_;
    std::deque<unique_ptr<DataChunk>> free_chunks_;
    std::deque<unique_ptr<DataChunk>> ready_chunks_;
    std::vector<std::thread> workers_;
    unique_ptr<DataChunk> current_;
    idx_t active_workers_ = 0;
    bool own_strings_ = false;
    bool batch_strings_ = false;
    idx_t fold_slot_ = DConstants::INVALID_INDEX;
    bool binary_nonempty_window_ = false;
    bool batch_mode_ = false;
    bool skip_batch_varchar_ = false;
    bool stop_ = false;
    std::exception_ptr error_;
};

class NativeJoinMorsel {
public:
    NativeJoinMorsel(const NativeScanSpec &scan_p, const vector<idx_t> &active_sources_p, idx_t target_rows_p, idx_t string_byte_budget_p = NATIVE_STRING_MORSEL_BYTES);
    void Append(DataChunk &chunk);
    bool WouldExceedStringBudget(DataChunk &chunk) const;
    bool Full() const;
    bool Empty() const;
    idx_t RowCount() const;
    idx_t TargetRows() const;
    int64_t ResidentPayloadBytes() const;
    idx_t MaximumStringByteLength(idx_t source_index) const;
    vector<int32_t> PopulateBatch(tqex_batch_state *batch, const shared_ptr<NativeAggregateBackend> &backend) const;
    void Reset();
private:
    const NativeScanSpec &scan;
    idx_t row_count;
    idx_t target_rows;
    idx_t string_byte_budget;
    vector<NativeHostColumnBuffer> columns;
};

template <class FLUSH_CALLBACK>
void AppendNativeStageChunkBounded(NativeJoinMorsel &morsel,
                                   DataChunk &chunk,
                                   FLUSH_CALLBACK flush) {
    idx_t input_offset = 0;
    while (input_offset < chunk.size()) {
        const auto next_rows = NativeStageNextMorselSliceRows(
            NumericCast<uint64_t>(chunk.size() - input_offset),
            NumericCast<uint64_t>(morsel.RowCount()),
            NumericCast<uint64_t>(morsel.TargetRows()));
        if (next_rows == 0) {
            flush(morsel);
            continue;
        }
        if (input_offset == 0 &&
            next_rows == NumericCast<uint64_t>(chunk.size())) {
            if (morsel.WouldExceedStringBudget(chunk)) {
                flush(morsel);
                continue;
            }
            morsel.Append(chunk);
            if (morsel.Full()) {
                flush(morsel);
            }
            return;
        }
        DataChunk slice;
        slice.InitializeEmpty(chunk.GetTypes());
        slice.Reference(chunk);
        slice.Slice(input_offset, NumericCast<idx_t>(next_rows));
        if (morsel.WouldExceedStringBudget(slice)) {
            flush(morsel);
            continue;
        }
        morsel.Append(slice);
        input_offset += NumericCast<idx_t>(next_rows);
        if (morsel.Full()) {
            flush(morsel);
        }
    }
}

class NativeScanMorsel {
public:
    NativeScanMorsel(const NativePlan &plan_p, const TqexExecutionSourceState &state, bool keep_binary_window_raw = false);
    void Append(DataChunk &chunk);
    Value ValueAt(idx_t column, idx_t row) const;
    bool WouldExceedStringBudget(DataChunk &chunk) const;
    bool Full() const;
    bool Empty() const;
    // Tells ParallelChunkScan whether this morsel will consume the actual
    // VARCHAR bytes. Only then must the producer deep-copy the scan chunk;
    // dictionary-coded keys and pushed filter-only columns never read them.
    bool RequiresRawStrings() const;
    void Flush(TqexExecutionSourceState &state);
    void FlushOrdered(TqexExecutionSourceState &state, Value *seed_bound = nullptr);
    bool CanUseHostWindow(const TqexExecutionSourceState &state) const;
private:
    bool TryHostWindow(TqexExecutionSourceState &state, Value *bound);
    const NativePlan &plan;
    idx_t row_count;
    idx_t target_rows;
    bool keep_binary_window_raw;
    vector<NativeHostColumnBuffer> columns;
    vector<bool> omit_raw_varchar;
};

class NativeGroupedScanMorsel {
public:
    NativeGroupedScanMorsel(const NativePlan &plan_p, const TqexExecutionSourceState &state);
    void AppendBudgeted(DataChunk &chunk, TqexExecutionSourceState &state);
    bool Full() const;
    bool Empty() const;
    // Grouped string transforms need real raw VARCHAR bytes; direct
    // dictionary-coded group keys do not and stay zero-copy.
    bool RequiresRawStrings() const;
    void Flush(TqexExecutionSourceState &state);
    void AppendSmallTextMatch(idx_t key, idx_t value, const Value &group, const Value &text);
    static bool SmallTextWindowEligible(const NativePlan &plan, const TqexExecutionSourceState &state);
    bool FinishSmallTextWindow(TqexExecutionSourceState &state, DataChunk &out);
private:
    const NativePlan &plan;
    idx_t row_count;
    idx_t target_rows;
    vector<NativeHostColumnBuffer> columns;
    vector<bool> omit_raw_varchar;
    vector<int64_t> measured_bytes;
    bool already_flushed = false;
};

class NativeStageChainedExecutor {
public:
    NativeStageChainedExecutor(ExecutionContext &context_p, DataChunk &chunk_p, const NativePlan &plan_p, vector<vector<Value>> *materialized_output_p = nullptr, TqexExecutionSourceState *source_state_p = nullptr);
    SourceResultType Execute();
private:
    SourceResultType ExecuteRowTopN(const NativeStageNode &node);
    struct LookupRuntime {
        NativeStateId group_state_id = NATIVE_STAGE_INVALID_ID;
        NativeStateId aggregate_state_id = NATIVE_STAGE_INVALID_ID;
        shared_ptr<NativeGroupKeyProgram> group;
        shared_ptr<NativeCompositeGroupKeyProgram> composite_group;
        shared_ptr<NativeGroupedAggregateProgram> aggregates;
        NativeStageGroupedFirstSliceShape shape;
        bool building = false;
        bool finalized = false;
        tqex_grouped_aggregate_result sum_max_result {};
        uint32_t sum_max_aggregate_index = UINT32_MAX;
        uint64_t sum_max_threshold_lower = 0;
        int64_t sum_max_threshold_upper = 0;
        bool sum_max_ready = false;
    };
    void EnsureLookupSumMax(LookupRuntime &runtime, uint32_t aggregate_index);
    LookupRuntime &EnsureLookupGroupState( const NativeGroupLookupStageSpec &lookup);
    SourceResultType ExecuteGlobalAggregate();
    SourceResultType ExecuteNestedGroups( const NativeStageNode &inner_update_node, const NativeStageNode &outer_group_node, const NativeGroupEncodeStageSpec &outer_group_spec, const NativeStageNode &outer_update_node, const NativeGroupUpdateStageSpec &outer_update_spec, const NativeFinalOrderStageSpec &order_spec, const NativeFinalProjectStageSpec &project_spec);
    struct HashRuntime {
        const NativeStageNode *node = nullptr;
        const NativeHashBuildStageSpec *spec = nullptr;
        shared_ptr<NativePersistentHashJoinProgram> program;
        bool building = false;
        bool finalized = false;
    };
    struct GlobalRuntime {
        const NativeStageNode *node = nullptr;
        const NativeGlobalAggregateStageSpec *spec = nullptr;
        tqex_batch_scalar_value value {};
        bool building = false;
        bool finalized = false;
    };
    using BatchConsumer = std::function<void(
        tqex_batch_state *, NativeStageResidentSlots &, int64_t, int64_t,
        int64_t)>;
    const NativeStageNode &Node(NativeStageId id) const;
    int64_t HashPayload(bool peak = false, NativeStateId peak_state = NATIVE_STAGE_INVALID_ID) const;
    int64_t RepresentativePayload(bool peak = false) const;
    int64_t GroupPayload(bool peak = false) const;
    int64_t LookupGroupedPayload() const;
    int64_t GroupedPayload() const;
    void RequireLive(int64_t live_batches, int64_t workspace, const char *operation, bool group_peak = false, NativeStateId hash_peak_state = NATIVE_STAGE_INVALID_ID) const;
    int64_t ProjectedBatchPayloadUpper( const std::vector<NativeSlotId> &slots, int64_t row_count) const;
    void EnsureGlobalState(NativeStateId state_id);
    void StreamNode(const NativeStageNode &node, const BatchConsumer &consumer);
    void StreamScan(const NativeStageNode &node, const BatchConsumer &consumer);
    void EnsureHashState(NativeStateId state_id);
    void StreamProbe(const NativeStageNode &node, const BatchConsumer &consumer);
    void CollectInputHashStates(NativeStageId stage_id, std::unordered_set<NativeStateId> &states) const;
    void ReleaseInputHashStates( NativeStageId stage_id, NativeStateId preserve = NATIVE_STAGE_INVALID_ID);
    int64_t PipelineLivePayloadUpper(const NativeStageNode &node) const;
    int64_t PipelineCurrentBatchPayloadUpper( const NativeStageNode &node) const;
    void InitializeGroups(const NativeGroupEncodeStageSpec &group_spec, const NativeGroupUpdateStageSpec &update_spec, const NativeStageNode &group_input);
    void EnsureCompositeGroup( const NativeGroupEncodeStageSpec &group_spec, int64_t live_batches);
    int64_t ActiveGroups() const;
    void UpdateGroups(const NativeGroupEncodeStageSpec &group_spec, const NativeGroupUpdateStageSpec &update_spec, tqex_batch_state *batch, NativeStageResidentSlots &slots, int64_t row_count, int64_t live_batches, bool encode_group_id = true, bool update_aggregates = true);
    void FinalizeNestedGroups( const NativeGroupEncodeStageSpec &inner_group_spec, const NativeGroupUpdateStageSpec &inner_update_spec, const NativeGroupEncodeStageSpec &outer_group_spec, const NativeGroupUpdateStageSpec &outer_update_spec, const NativeFinalOrderStageSpec &order_spec, const NativeFinalProjectStageSpec &project_spec);
    vector<int64_t> SelectCompositeGroupComponentOrder( const NativeGroupEncodeStageSpec &group_spec, const NativeFinalOrderStageSpec &order_spec, int64_t active);
    vector<int64_t> SelectSingleStringGroupMixedOrder( const NativeGroupEncodeStageSpec &group_spec, const NativeGroupUpdateStageSpec &update_spec, const NativeFinalOrderStageSpec &order_spec, int64_t active);
    vector<int64_t> SelectCompositeMixedOrder( const NativeGroupEncodeStageSpec &group_spec, const NativeGroupUpdateStageSpec &update_spec, const NativeFinalOrderStageSpec &order_spec, int64_t active);
    void FinalizeOutput(const NativeGroupEncodeStageSpec &group_spec, const NativeGroupUpdateStageSpec &update_spec, const NativeFinalOrderStageSpec &order_spec, const NativeFinalProjectStageSpec &project_spec, const hugeint_t *having_threshold = nullptr);
    ExecutionContext &context;
    DataChunk &chunk;
    const NativePlan &plan;
    const NativeStageGraph &graph;
    vector<vector<Value>> *materialized_output;
    TqexExecutionSourceState *source_state;
    const int64_t live_budget;
    const int64_t prepared_literals;
    const int64_t max_morsel_rows;
    std::unordered_map<NativeStateId, HashRuntime> hashes;
    std::unordered_map<NativeStateId, GlobalRuntime> globals;
    shared_ptr<NativeGroupKeyProgram> single_group;
    shared_ptr<NativeCompositeGroupKeyProgram> composite_group;
    vector<int32_t> composite_key_scalars;
    shared_ptr<NativeRepresentativePayloadProgram> representative_payload;
    vector<int32_t> representative_payload_scalars;
    bool representative_validation_finalized = false;
    shared_ptr<NativeGroupedAggregateProgram> grouped_program;
    NativeStageGroupedFirstSliceShape grouped_shape;
    std::unordered_map<NativeStateId, LookupRuntime> lookup_states;
    shared_ptr<NativeRowTopNProgram> row_topn_program;
    int64_t composite_group_input_payload_upper = 0;
    uint64_t grouped_distinct_pairs = 0;
    int64_t grouped_distinct_payload_upper = 0;
    bool empty_result = false;
};

// --- Core helpers (exec_core.cpp) ---
int64_t NativeEnvPositiveInt64(const char *name, int64_t fallback, int64_t maximum);
int64_t NativeVarcharDictionaryMaxRows();
int64_t NativeVarcharDictionaryMaxStringBytes();
idx_t NativeVarcharDictionaryReservationBytes();
idx_t NativeVarcharDictionaryResidentCapBytes();
idx_t NativeResidentCacheBytes();
int64_t NativeVarcharPredicateLutCacheBytes();
int64_t NativeVarcharTransformLutCacheBytes();
int64_t NativeStringCaseDictionaryResultBytes();
int32_t SortScalarTypeForLogical(const LogicalType &type);
idx_t GroupedScanTargetRows(const NativePlan &plan);
idx_t ResidentUngroupedScanTargetRows(const NativePlan &plan);
bool TryMapBatchScalarType(const LogicalType &type, int32_t &scalar_type);
int32_t BatchScalarTypeForLogical(const LogicalType &type);
StorageIndex TransformLateFetchStorageIndex(const ColumnIndex &column_id);

// --- Resident cache helpers (exec_resident_loader.cpp) ---
void DestroyResidentStageGraphCache();
void DestroyResidentUngroupedCache();
void DestroyResidentJoinedAggregateCache();
bool IsUngroupedResidentCacheShape(const NativePlan &plan);
bool CanUseUngroupedResidentCache(ClientContext &context, const NativePlan &plan);
void AppendResidentDictionaryDomains( string &key, const vector<unique_ptr<NativeVarcharDictionaryExecutionRequest>> &requests);
string UngroupedResidentCacheKey( ClientContext &context, const NativePlan &plan, const vector<unique_ptr<NativeVarcharDictionaryExecutionRequest>> &dictionary_requests, const GroupedTopNPipelineQualification &pipeline);
bool IsJoinedAggregateResidentCacheShape(const NativePlan &plan);
bool CanUseJoinedAggregateResidentCache(ClientContext &context, const NativePlan &plan);
void AppendJoinedAggregateScanCacheKey(string &key, const char *label, const NativeScanSpec &scan);
string JoinedAggregateResidentCacheKey(const NativePlan &plan);
bool CanUseStageGraphResidentCache(ClientContext &context, const NativePlan &plan);
string StageGraphResidentCacheKey(const NativePlan &plan);
bool FilteredResidentInputRequested();
bool PlanHasResidentPredicates(const NativePlan &plan);
const char *FilteredResidentInputRejection( const NativePlan &plan, bool allow_string_predicates, bool has_case_key, bool has_key_transforms, bool allow_case_key);
bool CanUseOrderedPersistentResidentCache(const NativePlan &plan);
bool CanUseFilteredResidentCache(const NativePlan &plan);
bool CanUseOrderedResidentCache(const NativePlan &plan);
bool CanReplayGroupedStringMin(const NativePlan &plan);
bool CanUseGroupedResidentCache(const NativePlan &plan, string *reason = nullptr);

// --- String & dictionary helpers (exec_string_paths.cpp) ---
bool IsExpectedVarcharDictionaryBudgetRejection(const string &message);
bool CanApplyStringPredicateLut(const NativeStringFilterSpec &filter);
void ApplyPreparedStringTransforms(const NativePlan &plan, TqexExecutionSourceState &state, tqex_batch_state *batch, vector<int32_t> &resident_slots);
void ApplyPreparedStringCase(const NativePlan &plan, TqexExecutionSourceState &state, tqex_batch_state *batch, vector<int32_t> &resident_slots, shared_ptr<NativeExactCodeDomain> *order_domain = nullptr, CachedResidentBatch *cached = nullptr);
bool HasLengthOnlyCategoryTransforms(const NativePlan &plan);
bool PlanRequiresStringColumns(const NativePlan &plan);
bool ColumnNeededOutsidePushedStringFilters(const NativePlan &plan, idx_t column);
bool ColumnHasPushedStringFilter(const NativePlan &plan, idx_t column);
void OmitPushedStringFilterOnlyColumns(const NativePlan &plan, vector<NativeHostColumnBuffer> &columns, vector<bool> &omit_raw_varchar);
idx_t SelectNonemptyPrefix(DataChunk &chunk, const string_t *bound, SelectionVector &keep);
bool IsSingleBinaryNonemptyWindow(const NativePlan &plan);
idx_t FoldableStringDistinctSlot(const NativePlan &p, const TqexExecutionSourceState &s);
void FoldRepeatedString(DataChunk &chunk, idx_t slot, SelectionVector &keep);

// --- Filter & scan helpers (exec_filter_scan.cpp) ---
bool TryGetIntegralFilterValue(const Value &value, const LogicalType &type, int64_t &result);
bool TryGetExactFilterColumnRange(ClientContext &context, const NativePlan &plan, idx_t filter_input_index, int64_t &minimum, int64_t &maximum);
bool NativeFilterClauseCannotMatch(ClientContext &context, const NativePlan &plan, int32_t clause_index);
bool FilteredScanCanPruneToEmpty(ClientContext &context, const NativePlan &plan);
bool TryGetExactTableRowCount(ClientContext &context, const NativePlan &plan, idx_t &row_count);
bool TryGetUngroupedMinMaxStorageValues(ClientContext &context, const NativePlan &plan, vector<Value> &values);
bool ExactIntegralColumnDomain( ClientContext &context, const NativePlan &plan, idx_t source, int32_t expected_scalar_type, int64_t &minimum, int64_t &maximum, int32_t &nullable, string &reason);
bool ExactIntegralColumnRange( ClientContext &context, const NativePlan &plan, idx_t source, int32_t expected_scalar_type, int64_t &minimum, int64_t &maximum, string &reason);
void RecordNumericFilterGraphProfile(const NativePlan &plan, TqexExecutionSourceState &state);
bool TryApplyResidentNumericFilterGraph(const NativePlan &plan, TqexExecutionSourceState &state, tqex_batch_state *batch, const vector<int32_t> &resident_slots, CachedResidentBatch *cached, bool publish_profile);
void ApplyPreparedScalarPrograms(const NativePlan &plan, TqexExecutionSourceState &state, tqex_batch_state *batch, vector<int32_t> &resident_slots, CachedResidentBatch *cached = nullptr, bool publish_filter_graph = true, bool apply_row_expressions = true);
void ApplyPreparedFiltersOnly(const NativePlan &plan, TqexExecutionSourceState &state, tqex_batch_state *batch, vector<int32_t> &resident_slots, CachedResidentBatch *cached = nullptr, bool publish_filter_graph = true);
int32_t GroupedFilterInt32Value(const Value &value, int32_t scalar_type);
int64_t GroupedFilterInt64Value(const Value &value, int32_t scalar_type);
vector<tqex_filter_clause> BuildGroupedFilterClauses(const NativePlan &plan, vector<NativeFilterClauseStorage> &storage);

// --- Ordered TopN & window helpers (exec_topn_window.cpp) ---
idx_t OrderedWindowLimit(const NativePlan &plan);
bool CanUseOrderedPersistentTopN(const NativePlan &plan);
bool CanUseLateFetchWindow(const NativePlan &plan);
GroupedTopNPipelineQualification QualifyGroupedTopNPipeline( ClientContext &context, const NativePlan &plan);
NumericPairCountWindowQualification QualifyNumericPairCountWindow( ClientContext &context, const NativePlan &plan);
MultiKeyCountOnceQualification QualifyMultiKeyCountOnce( ClientContext &context, const NativePlan &plan);
TemporalMinuteCountQualification QualifyTemporalMinuteCount( ClientContext &context, const NativePlan &plan);
NativeMultiKeyCountOnceView ExecuteMultiKeyCountWindow( const NativePlan &plan, const TqexExecutionSourceState &state, const tqex_batch_state *batch, const vector<int32_t> &slots, CachedResidentBatch *cached = nullptr, shared_ptr<NativeExactCodeDomain> case_order_domain = nullptr);
idx_t OrderedCandidateSourceIndex(const NativePlan &plan, idx_t candidate_index);
bool CanUseOrderedBoundedNumericTopN(const NativePlan &plan);
vector<int64_t> OrderedSortRowIndices( const NativePlan &plan, const tqex_batch_state *batch, const vector<tqex_sort_batch_key_spec> &sort_keys);
void InitializeOrderedCandidateColumns(TqexExecutionSourceState &state, const NativePlan &plan);
void PruneOrderedCandidates(TqexExecutionSourceState &state, const NativePlan &plan);
void EnsureOrderedRowTopNProgram( const NativePlan &plan, TqexExecutionSourceState &state, const vector<int32_t> &resident_slots);
bool TryOrderedRangeWindow(ExecutionContext &ctx, const NativePlan &plan, TqexExecutionSourceState &state, idx_t workers);
bool TryTimestampPrefixWindow(ExecutionContext &context, const NativePlan &plan, TqexExecutionSourceState &state, idx_t workers);

// --- Grouped aggregate helpers (exec_grouped_agg.cpp) ---
bool IsGroupedUpdateManyKind(int32_t kind);
void RecordGroupedUpdateInput( vector<tqex_grouped_aggregate_batch_input> &inputs, unordered_set<int32_t> &incompatible_inputs, int32_t input_index, int32_t data_slot, int32_t aggregate_kind);
void ApplyGroupedUpdateInputs( NativeAggregateBackend &backend, NativeGroupedAggregateProgram &program, const tqex_batch_state *batch, int32_t group_id_slot, const vector<tqex_grouped_aggregate_batch_input> &inputs, const unordered_set<int32_t> &incompatible_inputs, TqexFusionPolicy policy);
void ValidateGroupedAffineOutputRanges(ClientContext &context, const NativePlan &plan);
bool CanUseGroupedUniqueCount(const NativePlan &plan);
bool CanUseGroupedDistinctOnce(const NativePlan &plan);
bool CanDeferGroupedReductionState(const NativePlan &plan, const TqexExecutionSourceState &state);
void InitializeGroupedCandidateColumns(TqexExecutionSourceState &state, const NativePlan &plan, idx_t row_count);

// --- Result emission & dense export helpers (exec_result_emit.cpp) ---
Value OrderedRowTopNStringValue(const NativeRowTopNOutputColumn &column, int64_t row, int64_t row_count);
Value SelectedDictionaryStringValue( const NativeStringDictionarySelectedValues &values, idx_t row);
Value GroupedPipelineIntegerValue(const LogicalType &type, int64_t value);
Value GroupedCompositeKeyValue( const NativeGroupedKeySpec &key, const NativeDenseCompositeComponent &component, idx_t row_index, idx_t row_count);
Value GroupedStringKeyValue(const NativeDenseStringKeys &group_values, idx_t row_index, idx_t group_count);
NativeDenseStringKeys ExportSelectedDenseStringKeys( const NativeAggregateBackend &backend, const NativeGroupKeyProgram &program, const vector<int64_t> &selected_dense_ids, idx_t active_group_count, int64_t null_group_id, NativeSelectedVarcharByteBudget &varchar_budget);
NativeDenseCompositeComponent ExportSelectedDenseCompositeComponentPaged( const NativeAggregateBackend &backend, const NativeCompositeGroupKeyProgram &program, int32_t component_index, const vector<int64_t> &selected_dense_ids, NativeSelectedVarcharByteBudget &varchar_budget);
vector<int64_t> ExportSelectedDenseNumericKeys( const NativeAggregateBackend &backend, const NativeGroupKeyProgram &program, const vector<int64_t> &selected_dense_ids, idx_t active_group_count);
vector<NativeDenseCompositeComponent> ExportSelectedDenseCompositeKeys( const NativeAggregateBackend &backend, const NativeCompositeGroupKeyProgram &program, const vector<NativeGroupedKeySpec> &grouped_keys, const vector<int64_t> &selected_dense_ids, idx_t active_group_count, NativeSelectedVarcharByteBudget &varchar_budget, const TqexExecutionSourceState *execution_state = nullptr);
vector<int64_t> SelectFullOrderedCompositeGroupIds( const NativePlan &plan, const NativeCompositeGroupKeyProgram &program, idx_t active_group_count);
Value AggregateResultValue(const NativeAggregateSpec &spec, const tqex_aggregate_result &result);
Value UngroupedAffineAggregateOutputValue( const NativePlan &plan, const NativeUngroupedAffineAggregateOutputSpec &affine, const vector<tqex_aggregate_result> &results, const LogicalType &result_type);
void MaterializeUngroupedAggregateResults(const NativePlan &plan, const vector<tqex_aggregate_result> &results, DataChunk &chunk);
Value GroupedAggregateResultValue(const NativeGroupedAggregateSpec &spec, const tqex_grouped_aggregate_result &result);
LogicalType GroupedOutputSourceType(const NativePlan &plan, idx_t source);
idx_t GroupedNumericStateIndex(const NativePlan &plan, idx_t sql_aggregate_index);
Value GroupedStringAggregateValue( const NativeSelectedGroupedStrings &result, idx_t row_index, int64_t expected_group_id);
Value GroupedRealKeyOutputValue( const NativePlan &plan, idx_t key_index, idx_t row_index, const vector<int64_t> &group_values, const NativeDenseStringKeys &string_group_values, const vector<NativeDenseCompositeComponent> &composite_group_values, idx_t group_count, idx_t key_output_row_index, idx_t key_output_row_count, int64_t null_group_id);
int64_t GroupedSignedIntegerValue(const Value &value, const LogicalType &type);
Value GroupedOutputSourceValue(const NativePlan &plan, idx_t source, idx_t row_index, const vector<int64_t> &group_values, const NativeDenseStringKeys &string_group_values, const vector<NativeDenseCompositeComponent> &composite_group_values, const vector<NativeSelectedGroupedStrings> &string_aggregate_results, const vector<tqex_grouped_aggregate_result> &results, idx_t group_count, idx_t key_output_row_index, idx_t key_output_row_count, idx_t result_row_index, idx_t result_group_count, int64_t null_group_id);
Value GroupedDictionaryCountOnceOutputValue( const NativePlan &plan, idx_t source, idx_t row_index, const NativeStringDictionarySelectedValues &keys, const NativeDictionaryGroupedCountView &rows);
Value GroupedNumericPairCountWindowOutputValue( const NativePlan &plan, idx_t source, idx_t row_index, const NativeNumericPairCountWindowView &rows);
Value GroupedTemporalMinuteCountOutputValue( const NativePlan &plan, idx_t source, idx_t row_index, const NativeTemporalCountOnceView &rows);
Value GroupedUniqueCountOutputValue( const NativePlan &plan, idx_t source, idx_t row_index, const NativeGroupKeyUniqueCountView &rows);
Value LinearAggregateResultValue(const LogicalType &type, const tqex_linear_aggregate_result &result);
Value DecimalAffineResultValue(const LogicalType &type, const tqex_decimal_affine_product_sum_result &result);
Value PostAggregateRatioValue(const NativePostAggregateRatioSpec &spec, const vector<tqex_decimal_affine_product_sum_result> &results);

// --- Join & stage graph helpers (exec_join_stage*.cpp) ---
const NativeStageNode &RequireNativeStageNode(const NativePlan &plan, NativeStageId stage_id, NativeStageKind kind);
const NativeStageScanRuntimeSpec &RequireNativeStageScanRuntime( const NativePlan &plan, NativeStageId stage_id);
idx_t RequirePreparedNativeEvaluateIndex(const NativePlan &plan, NativeStageId stage_id);
const NativeStageEvaluateRuntimeSpec &RequireNativeStageEvaluateRuntime( const NativePlan &plan, NativeStageId stage_id);
void ExecuteNativeEvaluateStage(const NativePlan &plan, const NativeStageNode &node, tqex_batch_state *batch, NativeStageResidentSlots &resident_slots);
const NativeStageNode &RequireSingleNativeStageKind(const NativePlan &plan, NativeStageKind kind);
const NativeStageNode &RequireNativeStageDataDependency( const NativePlan &plan, const NativeStageNode &node, NativeStageKind expected_kind);
const NativeStageNode &RequireNativeStageDataDependency( const NativePlan &plan, const NativeStageNode &node);
NativeStageInputPipeline ResolveNativeStageInputPipeline( const NativePlan &plan, const NativeStageNode &consumer);
int32_t NativeStageHashJoinKind(NativeStageJoinKind kind);
const NativeStageSlotType &RequireNativeStageSlotType( const NativePlan &plan, NativeSlotId slot_id);
int32_t NativeStageHashKeyScalar(const NativeStageSlotType &type);
int32_t NativeStageBatchScalar(const NativeStageSlotType &type);
int32_t NativeStageGroupKeyScalar(const NativeStageSlotType &type);
int32_t NativeStageRepresentativeScalar(const NativeStageSlotType &type);
int32_t NativeStageGroupedScalar(const NativeStageSlotType &type);
int32_t NativeStageGroupedKind(NativeStageAggregateKind kind);
int64_t CheckedNativeStagePayloadAdd(int64_t left, int64_t right);
int64_t CheckedNativeStagePayloadMultiply(int64_t count, int64_t width);
int64_t NativeStageAppendedPayloadBytes( const NativePlan &plan, const std::vector<NativeSlotId> &output_slots, int64_t row_count);
int64_t NativeStageEvaluateAppendedPayloadBytes( const NativePlan &plan, const NativeStageEvaluateRuntimeSpec &runtime, const std::vector<NativeSlotId> &output_slots, int64_t row_count);
int64_t NativeStageScanPayloadUpper( const NativePlan &plan, const std::vector<NativeSlotId> &output_slots, int64_t row_count, int64_t string_byte_budget);
int64_t NativeStageEvaluateWorkspaceUpper( const NativeStageEvaluateRuntimeSpec &runtime, int64_t row_count);
int64_t NativeStagePreparedLiteralPayloadUpper(const NativePlan &plan);
void RequireNativeStageLivePayload(int64_t requested, int64_t budget, const char *operation);
NativeStageGroupedFirstSliceShape NativeStageGroupedShape( const NativePlan &plan, const NativeGroupEncodeStageSpec &group_spec, const NativeGroupUpdateStageSpec &update_spec);
int64_t NativeStageGroupedOwnedPayloadUpper( const NativeStageGroupedFirstSliceShape &shape, int64_t capacity);
int64_t NativeStageGroupedUpdateWorkspaceUpper( const NativeStageGroupedFirstSliceShape &shape, int64_t row_count, int64_t allocated_capacity);
int64_t NativeStageNextGroupedCapacity(int64_t allocated_capacity, int64_t required_groups, int64_t max_groups);
int64_t NativeStageGroupedReservePayloadUpper( const NativeStageGroupedFirstSliceShape &shape, int64_t old_capacity, int64_t new_capacity);
void AssignNativeStageScanSlots( const NativeStageScanRuntimeSpec &runtime, const vector<int32_t> &scan_resident_slots, NativeStageResidentSlots &stage_slots);
Value NativeStageGroupedResultValue( const LogicalType &type, const tqex_grouped_aggregate_result &result);
Value NativeStageGroupedRatioValue( const LogicalType &type, const tqex_grouped_aggregate_result &numerator, const tqex_grouped_aggregate_result &denominator);
bool NativeStageNeedsChainedExecutor(const NativeStageGraph &graph, bool prefer_resident_replay = false);
SourceResultType ExecuteNativeStageGraph(ExecutionContext &context, DataChunk &chunk, const NativePlan &plan, vector<vector<Value>> *materialized_output = nullptr, TqexExecutionSourceState *source_state = nullptr);
SourceResultType ExecuteNativeStageGraphSingleHash(ExecutionContext &context, DataChunk &chunk, const NativePlan &plan);

// --- Plan-kind execution entrypoints ---
SourceResultType ExecuteFilteredScanPath(ExecutionContext &context, DataChunk &chunk, OperatorSourceInput &input, const NativePlan *native_plan, TqexExecutionSourceState &state, const shared_ptr<TqexClientContextState> &hook_state);
SourceResultType ExecuteOrderedFilteredScanPath(ExecutionContext &context, DataChunk &chunk, OperatorSourceInput &input, const NativePlan *native_plan, TqexExecutionSourceState &state, const shared_ptr<TqexClientContextState> &hook_state);
bool TryExecuteGroupedTopNAndPreparedWindows(DataChunk &chunk, OperatorSourceInput &input, const NativePlan *native_plan, TqexExecutionSourceState &state, SourceResultType &out_result);
SourceResultType ExecuteGroupedAggregateScanPath(ExecutionContext &context, DataChunk &chunk, OperatorSourceInput &input, const NativePlan *native_plan, TqexExecutionSourceState &state, const shared_ptr<TqexClientContextState> &hook_state);
void FinalizeGenericGroupedOutput(const NativePlan *native_plan, TqexExecutionSourceState &state);
SourceResultType EmitGroupedAggregateOutput(DataChunk &chunk, const NativePlan *native_plan, TqexExecutionSourceState &state);
SourceResultType ExecuteNativeReadData(ExecutionContext &context, DataChunk &chunk, OperatorSourceInput &input, const NativePlan *native_plan, const shared_ptr<TqexClientContextState> &hook_state);

// --- Pluggable direct storage factory bridge ---
unique_ptr<duckdb::tqex::CompressedStorageSource> TryOpenDirectStorageSource(
    ClientContext &context, const std::string &path, std::string *fail_reason = nullptr);
void RecordDirectStorageTelemetry(const duckdb::tqex::CompressedStorageSource *source);

} // namespace exec_detail
} // namespace tqex
} // namespace duckdb
