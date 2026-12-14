// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "c_abi_bridge_types.hpp"
#include "tqex_gpu_tzdb_c_api.h"

#include <atomic>
#include <mutex>

namespace duckdb {
namespace tqex {

struct TqexTzdbCodecAPI {
    typedef int32_t (*EncodeFixedBatchFn)(const TzdbFixedEncodeInput *, uint32_t, uint32_t,
                                          uint32_t, void *, uint8_t *, size_t, TzdbChunkDesc *,
                                          size_t *);
    typedef int32_t (*EncodeVarcharRgFn)(const TzdbVarcharEncodeInput *, uint32_t, uint32_t,
                                         void *, uint8_t *, size_t, TzdbChunkDesc *);
    typedef int32_t (*DecodeFixedBatchFn)(const TzdbFixedDecodeChunkDesc *, uint32_t,
                                          const uint8_t *, size_t, void *, size_t, uint64_t *,
                                          size_t, uint32_t, void *);
    typedef int32_t (*DecodeVarcharBatchFn)(const TzdbVarcharDecodeChunkDesc *, uint32_t,
                                            const uint8_t *, size_t, TzdbVarcharDecodedBatchOut *,
                                            uint32_t, void *);
    typedef int32_t (*CompressOuterBlobFn)(const uint8_t *, uint32_t, uint32_t, void *, uint8_t *,
                                           size_t, uint8_t *, uint32_t *);
    typedef int32_t (*CpuBlockDecompressFn)(int32_t, const uint8_t *, uint32_t, uint8_t *,
                                            uint32_t, uint32_t *);
    typedef int32_t (*CpuDecompressOuterFn)(uint8_t, const uint8_t *, uint32_t, uint8_t *,
                                            uint32_t);
    typedef int32_t (*CpuDecodeFixedChunkFn)(const TzdbFixedDecodeChunkDesc *, const uint8_t *,
                                             void *, uint64_t *);
    typedef int32_t (*CpuDecodeVarcharChunkFn)(const TzdbVarcharDecodeChunkDesc *, const uint8_t *,
                                               uint32_t *, uint8_t *, size_t, uint64_t *,
                                               size_t *);

    EncodeFixedBatchFn encode_fixed_batch;
    EncodeVarcharRgFn encode_varchar_rg;
    DecodeFixedBatchFn decode_fixed_batch;
    DecodeVarcharBatchFn decode_varchar_batch;
    CompressOuterBlobFn compress_outer_blob;
    CpuBlockDecompressFn cpu_block_decompress;
    CpuDecompressOuterFn cpu_decompress_outer;
    CpuDecodeFixedChunkFn cpu_decode_fixed_chunk;
    CpuDecodeVarcharChunkFn cpu_decode_varchar_chunk;

    TqexTzdbCodecAPI()
        : encode_fixed_batch(nullptr),
          encode_varchar_rg(nullptr),
          decode_fixed_batch(nullptr),
          decode_varchar_batch(nullptr),
          compress_outer_blob(nullptr),
          cpu_block_decompress(nullptr),
          cpu_decompress_outer(nullptr),
          cpu_decode_fixed_chunk(nullptr),
          cpu_decode_varchar_chunk(nullptr) {}

    bool HasGpuEncode() const {
        return encode_fixed_batch != nullptr && encode_varchar_rg != nullptr;
    }

    bool HasGpuDecode() const {
        return decode_fixed_batch != nullptr && decode_varchar_batch != nullptr;
    }

    bool HasCpuDecode() const {
        return cpu_decompress_outer != nullptr && cpu_decode_fixed_chunk != nullptr &&
               cpu_decode_varchar_chunk != nullptr;
    }
};

class NativeAggregateBackend
    : public enable_shared_from_this<NativeAggregateBackend> {
public:
    ~NativeAggregateBackend();

    NativeAggregateBackend(const NativeAggregateBackend &) = delete;
    NativeAggregateBackend &operator=(const NativeAggregateBackend &) = delete;

    static shared_ptr<NativeAggregateBackend> Open(int32_t device_index, string &error);
    static shared_ptr<NativeAggregateBackend> Open(
        int32_t device_index, const NativeAggregateBackendRequirements &requirements,
        string &error, std::shared_future<void> *query_check = nullptr, const string &only_path = {});
    enum class FastScanKind {
        TEXT_DISTINCT,
        TEXT_MIN,
        COMPACT_COUNT,
        HOST_WINDOW,
        FIXED_REDUCE,
        DISTINCT_I64,
        PAIR_HEAVY,
        INT_DISTINCT,
        NUMERIC_COUNT,
        LENGTH_AVG,
        STRING_DISTINCT,
        STRING_KEY_AGG,
        STRING_CONTAINS,
        SMALL_GROUPED_AGG
    };
    static shared_ptr<NativeAggregateBackend> OpenFastScan(
        const NativeAggregateBackendRequirements &requirements, FastScanKind kind,
        std::shared_future<void> &ready, std::shared_future<shared_ptr<NativeAggregateBackend>> &full);

    // Fast (<0.01 ms) driver-free check: returns true iff a Linux GPU device node
    // (/dev/kfd, /dev/nvidiactl, /dev/nvidia0, /dev/dxg) AND a readable fast library
    // path exist on disk. NEVER calls dlopen or touches ROCm/CUDA drivers.
    static bool HasFastGpuDeviceNode();

    // Lock-free atomic read returning true iff WarmFastScan has already completed
    // successfully. NEVER calls dlopen or touches ROCm/CUDA drivers.
    static bool IsFastScanReadyNow();

    // Idempotently launches ONE background std::async warmup calling WarmFastScan
    // (dlopen + device probe) if not already ready or in flight. Strictly in-query
    // opt-in: never invoked during server startup or /health.
    static void KickoffAsyncWarmFastScan(int32_t device_index);

    // Waits for any in-flight async warmup future (outside singleton mutex) and
    // falls back to synchronous warmup if none was started.
    static bool WaitAsyncWarmFastScan(int32_t device_index, string &error);

    // Run the ROCm fast-library device probe once (joining any in-flight async warmup).
    // Returns false when no fast backend is installed.
    static bool WarmFastScan(int32_t device_index, string &error);

    // Process-wide single-instance GPU column store API backed by libtqex_rocm_fast.so
    // (reuses WarmFastScan's persistent handle to avoid RTLD_LOCAL split-brain).
    static const tqex_gpu_store::GpuColumnStoreAPI *FastGpuColumnStoreAPI();

    // Process-wide single-instance `.tzdb` codec API backed by libtqex_rocm_fast.so
    // (reuses WarmFastScan's persistent handle; zero LibTorch).
    static const TqexTzdbCodecAPI *TzdbCodecAPI();

    tqex_aggregate_state *Create(const vector<tqex_aggregate_spec> &specs) const;
    void Update(tqex_aggregate_state *state, int32_t input_index, const void *data,
                idx_t count, const uint8_t *validity) const;
    void UpdateManyFromBatch(
        tqex_aggregate_state *state, const tqex_batch_state *batch,
        const vector<tqex_aggregate_batch_input> &bindings) const;
    tqex_batch_state *CreateBatch(idx_t row_count) const;
    int32_t AddBatchColumn(tqex_batch_state *batch, const void *data, int32_t scalar_type,
                           const uint8_t *validity) const;
    int32_t AppendBatchScalar(tqex_batch_state *batch,
                              const tqex_batch_scalar_value &value) const;
    shared_ptr<NativeGroupedDistinctOnceResult> CreateGroupedDistinctOnce(
        const tqex_batch_state *batch, int32_t group_key_slot,
        int32_t distinct_value_slot, int64_t max_input_rows) const;
    int64_t GroupCount(const NativeGroupedDistinctOnceResult &result) const;
    NativeGroupedDistinctOnceView ExportCountOrdered(
        const NativeGroupedDistinctOnceResult &result, bool descending,
        bool nulls_first, int64_t limit, int64_t offset) const;
    NativeDictionaryGroupedCountView ExportDictionaryCountOnceOrderedWindow(
        const tqex_batch_state *batch, int32_t string_slot, bool descending,
        bool nulls_first, int64_t limit, int64_t offset) const;
    NativeNumericPairCountWindowView ExportNumericPairCountWindow(
        const tqex_batch_state *batch,
        const tqex_numeric_pair_count_window_spec &spec) const;
    bool SupportsMultiKeyCountOnce() const;
    bool SupportsGroupedWindow() const;
    shared_ptr<NativeSmallGroupedWindowProgram> TryCreateSmallGroupedWindow(
        const tqex_multi_key_count_once_spec &grouping,
        const vector<tqex_grouped_window_aggregate> &aggregates, int32_t order_aggregate,
        int32_t capacity, bool use_graph, int64_t budget, string &error);
    NativeGroupedWindowView ExportGroupedWindow(
        const tqex_batch_state *batch, const tqex_multi_key_count_once_spec &grouping,
        const vector<tqex_grouped_window_aggregate> &aggregates, int32_t order_aggregate) const;
    bool SupportsMultiKeyCountDistinctOnce() const;
    bool TryEstimateNumericOrderRank(
        int64_t row_count, int32_t scalar_type, int64_t &owned_bytes,
        int64_t &build_estimated_bytes, string &error) const;
    shared_ptr<NativeNumericOrderRankProgram> TryCreateNumericOrderRank(
        const tqex_batch_state *batch, int32_t source_slot, int64_t owned_budget,
        int64_t build_estimated_budget, string &error);
    NativeMultiKeyCountOnceView ExportMultiKeyCountOnce(
        const tqex_batch_state *batch,
        const tqex_multi_key_count_once_spec &spec,
        const tqex_multi_key_count_once_key *distinct_value = nullptr,
        const vector<shared_ptr<NativeNumericOrderRankProgram>> *numeric_ranks = nullptr,
        bool unordered = false,
        const vector<shared_ptr<NativeExactCodeDomain>> *code_domains = nullptr) const;
    NativeTemporalCountOnceView ExportTemporalCountOnceMinuteOrderedWindow(
        const tqex_batch_state *batch, int32_t timestamp_slot,
        bool descending, bool nulls_first, int64_t limit,
        int64_t offset) const;
    shared_ptr<NativeGroupedDictionaryDistinctOnceResult>
    CreateGroupedDictionaryDistinctOnce(
        const tqex_batch_state *batch, int32_t group_string_slot,
        int32_t distinct_value_slot, int64_t max_input_rows,
        bool descending, bool nulls_first, int64_t limit,
        int64_t offset) const;
    int64_t GroupedDictionaryDistinctOnceRowCount(
        const NativeGroupedDictionaryDistinctOnceResult &result) const;
    NativeDictionaryGroupedCountView ExportGroupedDictionaryDistinctOnce(
        const NativeGroupedDictionaryDistinctOnceResult &result) const;
    shared_ptr<NativeGroupKeyUniqueCountProgram> CreateGroupKeyUniqueCount(
        const tqex_batch_state *batch, int32_t key_slot) const;
    shared_ptr<NativeGroupKeyUniqueCountProgram>
    CreateGroupKeyUniqueCountProvenZeroBasedDomain(
        const tqex_batch_state *batch, int32_t key_slot,
        int64_t maximum_value) const;
    int64_t GroupKeyUniqueCountValidGroupCount(
        const NativeGroupKeyUniqueCountProgram &program) const;
    bool GroupKeyUniqueCountHasNull(
        const NativeGroupKeyUniqueCountProgram &program) const;
    int64_t GroupKeyUniqueCountNullCount(
        const NativeGroupKeyUniqueCountProgram &program) const;
    NativeGroupKeyUniqueCountView ExportGroupKeyUniqueCount(
        const NativeGroupKeyUniqueCountProgram &program, int64_t start_index,
        int64_t output_capacity) const;
    NativeGroupKeyUniqueCountView ExportOrderedGroupKeyUniqueCount(
        const NativeGroupKeyUniqueCountProgram &program, bool descending,
        bool nulls_first, int64_t limit, int64_t offset) const;
    shared_ptr<NativeGroupKeyProgram> CreateGroupKey(int32_t scalar_type) const;
    shared_ptr<NativeGroupKeyProgram> CreateGroupKeyBounded(
        int32_t scalar_type, int64_t max_groups, int64_t max_string_bytes,
        int64_t max_live_payload_bytes) const;
    int32_t EncodeGroupKeyBatch(const NativeGroupKeyProgram &program, tqex_batch_state *batch,
                                int32_t key_slot) const;
    int32_t LookupGroupKeyBatch(const NativeGroupKeyProgram &program,
                                tqex_batch_state *batch,
                                int32_t key_slot) const;
    int64_t ActiveGroupCount(const NativeGroupKeyProgram &program) const;
    int64_t NullGroupId(const NativeGroupKeyProgram &program) const;
    int64_t GroupKeyCurrentPayloadBytes(
        const NativeGroupKeyProgram &program) const;
    int64_t GroupKeyPeakPayloadBytes(
        const NativeGroupKeyProgram &program) const;
    vector<int64_t> SelectGroupKeyTopN(const NativeGroupKeyProgram &program,
                                       bool descending, bool nulls_first,
                                       int64_t limit, int64_t offset) const;
    vector<int64_t> ExportDenseKeys(const NativeGroupKeyProgram &program, int64_t start_index,
                                    int64_t keys_out_capacity) const;
    NativeDenseStringKeys ExportDenseStringKeys(const NativeGroupKeyProgram &program,
                                                 int64_t start_index,
                                                 int64_t key_count) const;
    shared_ptr<NativeCompositeGroupKeyProgram> CreateCompositeGroupKey(
        const vector<int32_t> &scalar_types) const;
    bool SupportsCompositeGroupKeyPackedMixed() const;
    shared_ptr<NativeCompositeGroupKeyProgram>
    CreateCompositeGroupKeyPackedMixed(
        const vector<int32_t> &scalar_types,
        const vector<tqex_composite_group_key_component_domain> &domains) const;
    shared_ptr<NativeCompositeGroupKeyProgram> CreateCompositeGroupKeyBounded(
        const vector<int32_t> &scalar_types, int64_t max_groups,
        int64_t max_string_bytes, int64_t max_live_payload_bytes) const;
    int32_t EncodeCompositeGroupKeyBatch(const NativeCompositeGroupKeyProgram &program,
                                         tqex_batch_state *batch,
                                         const vector<int32_t> &key_slots) const;
    int32_t LookupCompositeGroupKeyBatch(
        const NativeCompositeGroupKeyProgram &program,
        tqex_batch_state *batch, const vector<int32_t> &key_slots) const;
    int64_t ActiveGroupCount(const NativeCompositeGroupKeyProgram &program) const;
    int64_t CompositeGroupKeyCurrentStringBytes(
        const NativeCompositeGroupKeyProgram &program) const;
    int64_t CompositeGroupKeyCurrentPayloadBytes(
        const NativeCompositeGroupKeyProgram &program) const;
    int64_t CompositeGroupKeyPeakPayloadBytes(
        const NativeCompositeGroupKeyProgram &program) const;
    NativeDenseCompositeComponent ExportDenseCompositeComponent(
        const NativeCompositeGroupKeyProgram &program, int32_t component_index,
        int64_t start_index, int64_t key_count) const;
    NativeDenseCompositeComponent ExportDenseCompositeStringComponent(
        const NativeCompositeGroupKeyProgram &program, int32_t component_index,
        int64_t start_index, int64_t key_count) const;
    NativeDenseCompositeComponent ExportSelectedDenseCompositeComponent(
        const NativeCompositeGroupKeyProgram &program, int32_t component_index,
        const vector<int64_t> &selected_dense_ids) const;
    NativeDenseCompositeComponent ExportSelectedDenseCompositeComponent(
        const NativeCompositeGroupKeyProgram &program, int32_t component_index,
        const vector<int64_t> &selected_dense_ids,
        NativeSelectedVarcharByteBudget &varchar_budget) const;
    bool SupportsCompositeDictionaryCodeExport() const;
    NativeSelectedCompositeDictionaryCodes
    ExportSelectedDenseCompositeDictionaryCodes(
        const NativeCompositeGroupKeyProgram &program,
        int32_t component_index,
        const vector<int64_t> &selected_dense_ids) const;
    shared_ptr<NativeRepresentativePayloadProgram> CreateRepresentativePayload(
        const vector<int32_t> &scalar_types, int32_t validation_mode,
        int64_t max_groups, int64_t max_string_bytes,
        int64_t max_live_payload_bytes) const;
    void CaptureRepresentativePayload(
        const NativeRepresentativePayloadProgram &program,
        const tqex_batch_state *batch, int32_t group_id_slot,
        const vector<int32_t> &payload_slots, int64_t active_group_count,
        int64_t max_call_live_payload_bytes) const;
    void FinalizeRepresentativePayloadValidation(
        const NativeRepresentativePayloadProgram &program) const;
    int64_t RepresentativePayloadActiveGroupCount(
        const NativeRepresentativePayloadProgram &program) const;
    int64_t RepresentativePayloadCurrentStringBytes(
        const NativeRepresentativePayloadProgram &program) const;
    int64_t RepresentativePayloadCurrentLivePayloadBytes(
        const NativeRepresentativePayloadProgram &program) const;
    int64_t RepresentativePayloadPeakLivePayloadBytes(
        const NativeRepresentativePayloadProgram &program) const;
    NativeDenseCompositeComponent ExportDenseRepresentativePayloadComponent(
        const NativeRepresentativePayloadProgram &program,
        int32_t component_index, int64_t start_index,
        int64_t group_count) const;
    NativeDenseCompositeComponent
    ExportDenseRepresentativePayloadStringComponent(
        const NativeRepresentativePayloadProgram &program,
        int32_t component_index, int64_t start_index,
        int64_t group_count) const;
    NativeDenseCompositeComponent ExportSelectedRepresentativePayloadComponent(
        const NativeRepresentativePayloadProgram &program,
        int32_t component_index,
        const vector<int64_t> &selected_dense_ids) const;
    NativeDenseCompositeComponent ExportSelectedRepresentativePayloadComponent(
        const NativeRepresentativePayloadProgram &program,
        int32_t component_index,
        const vector<int64_t> &selected_dense_ids,
        NativeSelectedVarcharByteBudget &varchar_budget) const;
    vector<NativeDenseCompositeComponent>
    ExportSelectedRepresentativePayloadComponents(
        const NativeRepresentativePayloadProgram &program,
        const vector<int64_t> &selected_dense_ids,
        NativeSelectedVarcharByteBudget &varchar_budget,
        int64_t max_call_live_payload_bytes) const;
    shared_ptr<NativeGroupedAggregateProgram> CreateGroupedAggregate(
        const vector<tqex_grouped_aggregate_spec> &specs, int64_t group_count,
        int32_t group_id_scalar_type) const;
    shared_ptr<NativeGroupedAggregateProgram> CreateGroupedBounded(
        const vector<tqex_grouped_aggregate_spec> &specs,
        int64_t initial_group_capacity, int64_t max_group_count,
        int32_t group_id_scalar_type) const;
    void ReserveGroupedAggregate(NativeGroupedAggregateProgram &program,
                                 int64_t active_group_count) const;
    int64_t AllocatedGroupedAggregateCapacity(
        const NativeGroupedAggregateProgram &program) const;
    void UpdateGroupedFromBatch(NativeGroupedAggregateProgram &program,
                                int32_t input_index, const tqex_batch_state *batch,
                                int32_t group_id_slot, int32_t data_slot) const;
    void UpdateGroupedManyFromBatch(
        NativeGroupedAggregateProgram &program, const tqex_batch_state *batch,
        int32_t group_id_slot,
        const vector<tqex_grouped_aggregate_batch_input> &inputs) const;
    int32_t GatherGroupedFromBatch(
        const NativeGroupedAggregateProgram &program,
        int32_t aggregate_index, tqex_batch_state *batch,
        int32_t group_id_slot) const;
    int32_t GatherGroupedSumGreaterThanFromBatch(
        const NativeGroupedAggregateProgram &program,
        int32_t aggregate_index, uint64_t constant_lower,
        int64_t constant_upper, tqex_batch_state *batch,
        int32_t group_id_slot) const;
    int32_t GatherGroupedProbeScaledGreaterThanSumFromBatch(
        const NativeGroupedAggregateProgram &program,
        int32_t aggregate_index, uint64_t probe_multiplier,
        uint64_t sum_multiplier, tqex_batch_state *batch,
        int32_t group_id_slot, int32_t probe_slot) const;
    vector<tqex_grouped_aggregate_result> FinalizeGrouped(
        const NativeGroupedAggregateProgram &program, idx_t result_count) const;
    vector<int64_t> SelectGroupedTopN(const NativeGroupedAggregateProgram &program,
                                      int32_t aggregate_index, bool descending,
                                      bool nulls_first, int64_t active_group_count,
                                      int64_t limit, int64_t offset) const;
    int64_t EstimateGroupedOrderedTopNWorkspace(
        const NativeGroupedAggregateProgram &program,
        const vector<tqex_grouped_order_key_spec> &keys,
        int64_t active_group_count, int64_t limit, int64_t offset) const;
    vector<int64_t> SelectGroupedOrderedTopN(
        const NativeGroupedAggregateProgram &program,
        const vector<tqex_grouped_order_key_spec> &keys,
        int64_t active_group_count, int64_t limit, int64_t offset,
        int64_t max_workspace_payload_bytes) const;
    vector<int64_t> SelectGroupedFilteredTopN(
        const NativeGroupedAggregateProgram &program,
        int32_t having_count_aggregate_index,
        int32_t order_avg_aggregate_index, bool descending, bool nulls_first,
        int64_t having_count_greater_than, int64_t active_group_count,
        int64_t limit, int64_t offset) const;
    vector<tqex_grouped_aggregate_result> FinalizeGroupedSelected(
        const NativeGroupedAggregateProgram &program,
        const vector<int64_t> &group_ids) const;
    shared_ptr<NativeGroupedTopNPipelineProgram> CreateGroupedTopNPipeline(
        const tqex_grouped_topn_pipeline_spec &spec) const;
    void PrepareGroupedTopNPipeline(
        const NativeGroupedTopNPipelineProgram &program,
        const tqex_batch_state *batch) const;
    void CaptureGroupedTopNPipeline(
        const NativeGroupedTopNPipelineProgram &program) const;
    void ReplayGroupedTopNPipeline(
        const NativeGroupedTopNPipelineProgram &program) const;
    vector<tqex_grouped_topn_pipeline_row> ExportGroupedTopNPipeline(
        const NativeGroupedTopNPipelineProgram &program) const;
    tqex_grouped_topn_pipeline_metrics GroupedTopNPipelineMetrics(
        const NativeGroupedTopNPipelineProgram &program) const;
    shared_ptr<NativeGroupedTopNV2Program> TryCreateGroupedTopNV2(
        const tqex_grouped_topn_v2_spec &spec, const tqex_batch_state *batch,
        uint64_t snapshot_id, bool use_graph, string &error);
    vector<tqex_grouped_topn_v2_row> ExecuteGroupedTopNV2(
        const NativeGroupedTopNV2Program &program, const tqex_batch_state *batch,
        uint64_t snapshot_id) const;
    tqex_grouped_topn_v2_metrics GroupedTopNV2Metrics(
        const NativeGroupedTopNV2Program &program) const;
    shared_ptr<NativePreparedCountWindowProgram> TryCreatePreparedCountWindow(
        const tqex_prepared_count_window_spec &spec, const tqex_batch_state *batch,
        uint64_t snapshot_id, bool use_graph, string &error);
    vector<tqex_prepared_count_window_row> ExecutePreparedCountWindow(
        const NativePreparedCountWindowProgram &program, const tqex_batch_state *batch,
        uint64_t snapshot_id) const;
    tqex_prepared_count_window_metrics PreparedCountWindowMetrics(
        const NativePreparedCountWindowProgram &program) const;
    shared_ptr<NativePreparedUngroupedAggregateProgram> TryCreatePreparedUngroupedAggregate(
        const vector<tqex_prepared_ungrouped_aggregate_spec> &, const tqex_batch_state *, uint64_t snapshot,
        int64_t max_rows, int64_t budget, int32_t selection_mode, string &error);
    vector<tqex_aggregate_result> ExecutePreparedUngroupedAggregate(
        const NativePreparedUngroupedAggregateProgram &, const tqex_batch_state *, uint64_t snapshot) const;
    tqex_prepared_ungrouped_aggregate_metrics PreparedUngroupedAggregateMetrics(
        const NativePreparedUngroupedAggregateProgram &) const;
    shared_ptr<NativePreparedUngroupedAggregateProgram> TryCreatePreparedUngroupedAggregateV2(
        const vector<tqex_prepared_ungrouped_aggregate_spec_v2> &, const tqex_batch_state *, uint64_t snapshot,
        int64_t max_rows, int64_t budget, int32_t selection_mode, string &error);
    tqex_prepared_ungrouped_aggregate_sum_metrics PreparedUngroupedAggregateSumMetrics(
        const NativePreparedUngroupedAggregateProgram &) const;
    // CASE metadata must be the category-cache alias owner returned by
    // TryGetCachedStringCaseCategoryPayload, retaining its registry pin/lease.
    shared_ptr<NativePreparedMultiCountWindowProgram> TryCreatePreparedMultiCountWindow(
        const tqex_prepared_multi_count_window_spec &, const tqex_batch_state *, uint64_t snapshot_id,
        string &error, const vector<int32_t> *key_transforms = nullptr,
        const tqex_prepared_multi_count_case_key_spec *case_spec = nullptr,
        shared_ptr<NativeStringCaseDictionaryResult> category_payload = nullptr);
    vector<tqex_multi_key_count_once_row> ExecutePreparedMultiCountWindow(
        const NativePreparedMultiCountWindowProgram &, const tqex_batch_state *, uint64_t snapshot_id) const;
    tqex_prepared_multi_count_window_metrics PreparedMultiCountWindowMetrics(
        const NativePreparedMultiCountWindowProgram &) const;
    shared_ptr<NativePreparedMultiDistinctWindowProgram> TryCreatePreparedMultiDistinctWindow(
        const tqex_prepared_multi_distinct_window_spec &, const tqex_batch_state *,
        uint64_t snapshot_id, string &error);
    // count is COUNT DISTINCT; activity is independently validated, so active
    // groups with count zero are retained in the returned rows.
    vector<tqex_multi_key_count_once_row> ExecutePreparedMultiDistinctWindow(
        const NativePreparedMultiDistinctWindowProgram &, const tqex_batch_state *, uint64_t snapshot_id) const;
    tqex_prepared_multi_distinct_window_metrics PreparedMultiDistinctWindowMetrics(
        const NativePreparedMultiDistinctWindowProgram &) const;
    shared_ptr<NativePreparedAvgWindowProgram> TryCreatePreparedAvgWindow(
        const tqex_prepared_avg_window_spec &, const tqex_batch_state *,
        shared_ptr<NativeStringDictionaryProgram> source_dictionary, uint64_t snapshot_id, string &error);
    vector<tqex_prepared_avg_window_row> ExecutePreparedAvgWindow(
        const NativePreparedAvgWindowProgram &, const tqex_batch_state *, uint64_t snapshot_id) const;
    tqex_prepared_avg_window_metrics PreparedAvgWindowMetrics(const NativePreparedAvgWindowProgram &) const;
    shared_ptr<NativePreparedTemporalCountWindowProgram> TryCreatePreparedTemporalCountWindow(
        const tqex_prepared_temporal_count_window_spec &spec, const tqex_batch_state *batch,
        uint64_t snapshot_id, string &error);
    vector<tqex_prepared_temporal_count_window_row> ExecutePreparedTemporalCountWindow(
        const NativePreparedTemporalCountWindowProgram &program, const tqex_batch_state *batch,
        uint64_t snapshot_id) const;
    tqex_prepared_temporal_count_window_metrics PreparedTemporalCountWindowMetrics(
        const NativePreparedTemporalCountWindowProgram &program) const;
    shared_ptr<NativeRowTopNPipelineProgram> TryCreateRowTopNPipeline(
        const tqex_row_topn_pipeline_spec &spec, const tqex_batch_state *batch,
        const vector<shared_ptr<NativeNumericOrderRankProgram>> &numeric_ranks,
        uint64_t snapshot_id, string &error);
    vector<tqex_row_topn_pipeline_row> ExecuteRowTopNPipeline(
        const NativeRowTopNPipelineProgram &program, const tqex_batch_state *batch,
        uint64_t snapshot_id, tqex_dictionary_domain &payload_domain) const;
    tqex_row_topn_pipeline_metrics RowTopNPipelineMetrics(
        const NativeRowTopNPipelineProgram &program) const;
    shared_ptr<NativeGroupedStringMinProgram> CreateGroupedStringMin(
        int64_t max_group_count, int64_t initial_active_group_count = 0) const;
    void ReserveGroupedStringMin(NativeGroupedStringMinProgram &program,
                                 int64_t active_group_count) const;
    bool SupportsGroupedStringMinDictionary() const;
    void UpdateGroupedStringMinFromBatch(
        const NativeGroupedStringMinProgram &program,
        const tqex_batch_state *batch, int32_t group_id_slot,
        int32_t string_slot,
        const NativeStringDictionaryProgram *dictionary = nullptr) const;
    NativeSelectedGroupedStrings FinalizeGroupedStringMinSelected(
        const NativeGroupedStringMinProgram &program,
        const vector<int64_t> &group_ids) const;
    NativeSelectedGroupedStrings FinalizeGroupedStringMinSelected(
        const NativeGroupedStringMinProgram &program,
        const vector<int64_t> &group_ids,
        NativeSelectedVarcharByteBudget &varchar_budget) const;
    shared_ptr<NativeLinearAggregateProgram> CreateLinearAggregate(
        const vector<tqex_linear_aggregate_spec> &specs, int32_t scalar_type) const;
    shared_ptr<NativeLinearAggregateProgram> CreateFilteredLinearAggregate(
        const vector<tqex_linear_aggregate_spec> &specs, int32_t scalar_type,
        int32_t compare_kind, int64_t filter_int64_value,
        double filter_double_value) const;
    void UpdateLinearFromBatch(const NativeLinearAggregateProgram &program,
                               const tqex_batch_state *batch, int32_t column_slot) const;
    void UpdateFilteredLinearFromBatch(const NativeLinearAggregateProgram &program,
                                       const tqex_batch_state *batch,
                                       int32_t column_slot) const;
    vector<tqex_linear_aggregate_result> FinalizeLinear(
        const NativeLinearAggregateProgram &program, idx_t result_count) const;
    shared_ptr<NativeDecimalAffineProductSumProgram> CreateDecimalAffineProductSum(
        const tqex_decimal_affine_product_sum_spec &spec) const;
    void UpdateDecimalAffineProductSumFromBatch(const NativeDecimalAffineProductSumProgram &program,
                                                const tqex_batch_state *batch, int32_t lhs_slot,
                                                int32_t rhs_slot,
                                                int32_t predicate_bool_slot) const;
    tqex_decimal_affine_product_sum_result FinalizeDecimalAffineProductSum(
        const NativeDecimalAffineProductSumProgram &program) const;
    shared_ptr<NativeDecimalProductSumProgram> CreateDecimalProductSum(
        const tqex_decimal_product_sum_spec &spec) const;
    void UpdateDecimalProductSumFromBatch(const NativeDecimalProductSumProgram &program,
                                          const tqex_batch_state *batch, int32_t lhs_slot,
                                          int32_t rhs_slot) const;
    void UpdateDecimalProductSumFromBatch(const NativeDecimalProductSumProgram &program,
                                          const tqex_batch_state *batch, int32_t lhs_slot,
                                          int32_t rhs_slot,
                                          int32_t predicate_bool_slot) const;
    tqex_decimal_product_sum_result FinalizeDecimalProductSum(
        const NativeDecimalProductSumProgram &program) const;
    vector<int64_t> SortRowIndices(const vector<tqex_sort_key_spec> &keys, int64_t row_count,
                                   int64_t limit, int64_t offset) const;
    vector<int64_t> SortRowIndicesBatch(const tqex_batch_state *batch,
                                       const vector<tqex_sort_batch_key_spec> &keys,
                                       int64_t limit, int64_t offset) const;
    vector<int64_t> BoundedSortRowIndicesBatch(
        const tqex_batch_state *batch,
        const vector<tqex_sort_batch_key_spec> &keys,
        int64_t limit, int64_t offset) const;
    shared_ptr<NativeRowTopNProgram> CreateRowTopN(
        const vector<tqex_sort_batch_key_spec> &keys,
        const vector<tqex_row_topn_column_spec> &payloads,
        int64_t limit, int64_t offset, int64_t max_input_rows,
        int64_t max_live_payload_bytes) const;
    bool SupportsRowTopNDictionaryBinding() const;
    void BindRowTopNDictionary(
        NativeRowTopNProgram &program, int32_t slot,
        const shared_ptr<NativeStringDictionaryProgram> &dictionary) const;
    void UpdateRowTopN(const NativeRowTopNProgram &program,
                       const tqex_batch_state *batch) const;
    vector<NativeRowTopNOutputColumn> FinalizeRowTopN(
        const NativeRowTopNProgram &program, int64_t &row_count) const;
    vector<int64_t> ExportBatchSelection(const tqex_batch_state *batch) const;
    void ResetBatchSelection(tqex_batch_state *batch) const;
    void TruncateBatchColumns(tqex_batch_state *batch,
                              int32_t raw_column_count) const;
    // Produces a dense batch holding exactly the current selection (or the
    // explicit row indices) of ``batch``. The source batch is not modified.
    tqex_batch_state *CompactBatch(const tqex_batch_state *batch, int32_t gather_mode,
                                   const int64_t *row_indices,
                                   int64_t row_indices_count) const;
    int64_t BatchRowCount(const tqex_batch_state *batch) const;
    void IntersectBatchSelectionBool(tqex_batch_state *batch, int32_t bool_slot) const;
    void UpdateFromBatch(tqex_aggregate_state *state, int32_t input_index,
                         const tqex_batch_state *batch, int32_t column_slot) const;
    void DestroyBatch(tqex_batch_state *batch) const;
    shared_ptr<NativeFilterProgram> CreateFilter(
        const vector<tqex_filter_clause> &clauses, int32_t root_index);
    void ApplyFilter(const NativeFilterProgram &filter, tqex_batch_state *batch,
                     const vector<int32_t> &column_slots) const;
    bool TryEstimateNumericFilterGraph(
        const NativeFilterProgram &filter, int64_t row_count, int64_t &fixed_mask_bytes,
        int64_t &build_estimated_bytes, string &error) const;
    shared_ptr<NativeNumericFilterGraphProgram> TryCreateNumericFilterGraph(
        const NativeFilterProgram &filter, const tqex_batch_state *batch,
        const vector<int32_t> &slots, uint64_t snapshot_id, int64_t budget, string &error);
    bool TryApplyNumericFilterGraph(
        const NativeNumericFilterGraphProgram &program, const NativeFilterProgram &filter,
        tqex_batch_state *batch, const vector<int32_t> &slots, uint64_t snapshot_id,
        string &reason) const;
    tqex_filter_graph_metrics NumericFilterGraphMetrics(
        const NativeNumericFilterGraphProgram &program) const;
    void DestroyFilter(tqex_filter_state *filter) const;
    shared_ptr<NativeExpressionProgram> CreateExpression(
        const vector<tqex_expression_instruction> &instructions,
        const vector<tqex_expression_output_spec> &outputs);
    vector<int32_t> ApplyExpression(const NativeExpressionProgram &program,
                                    tqex_batch_state *batch,
                                    const vector<int32_t> &input_slots,
                                    idx_t output_count) const;
    shared_ptr<NativeFusedExpressionProgram> TryCreateFusedExpression(
        const vector<tqex_filter_clause> &filter_clauses, int32_t filter_root_index,
        const vector<tqex_expression_instruction> &expression_instructions,
        const vector<tqex_expression_output_spec> &expression_outputs,
        string &error) const;
    vector<int32_t> ApplyFusedExpression(
        const NativeFusedExpressionProgram &program, tqex_batch_state *batch,
        const vector<int32_t> &filter_input_slots,
        const vector<int32_t> &expression_input_slots, idx_t output_count) const;
    shared_ptr<NativeStringProgram> CreateStringFilter(const tqex_string_predicate &predicate);
    void ApplyStringFilter(const NativeStringProgram &program, tqex_batch_state *batch,
                           int32_t column_slot) const;
    bool ApplyStringFilterWithDictionary(
        const NativeStringProgram &program,
        const NativeStringDictionaryProgram &dictionary,
        tqex_batch_state *batch, int32_t column_slot,
        int64_t max_predicate_lut_cache_bytes) const;
    int32_t ApplyStringFilterAppendBool(const NativeStringProgram &program,
                                        tqex_batch_state *batch, int32_t column_slot) const;
    shared_ptr<NativeStringTransformProgram> CreateStringTransform(int32_t kind) const;
    shared_ptr<NativeStringTransformProgram> CreateStringTransform(
        const tqex_string_transform_spec &spec) const;
    int32_t EvaluateStringTransformBatch(
        const NativeStringTransformProgram &program, tqex_batch_state *batch,
        int32_t input_slot) const;
    NativeStringTransformEvaluationResult EvaluateStringTransformDictionaryBatch(
        const NativeStringTransformProgram &program,
        const NativeStringDictionaryProgram &dictionary,
        tqex_batch_state *batch, int32_t input_slot,
        int64_t max_transform_lut_cache_bytes) const;
    bool SupportsStringTransformDictionaryResult() const;
    shared_ptr<NativeStringTransformDictionaryResult>
    PrepareStringTransformDictionaryResult(
        const NativeStringTransformProgram &program,
        shared_ptr<NativeStringDictionaryProgram> source_dictionary,
        const tqex_batch_state *source_batch, int32_t source_slot,
        int64_t max_resident_payload_bytes) const;
    int32_t ApplyStringTransformDictionaryCodes(
        const NativeStringTransformDictionaryResult &result,
        tqex_batch_state *batch, int32_t source_slot) const;
    int32_t ApplyStringTransformDictionarySourceLengths(
        const NativeStringTransformDictionaryResult &result,
        tqex_batch_state *batch, int32_t source_slot) const;
    NativeStringTransformSelectedValues
    ExportStringTransformDictionarySelected(
        const NativeStringTransformDictionaryResult &result,
        const vector<int32_t> &category_codes,
        const vector<uint8_t> &validity,
        int64_t max_selected_string_bytes) const;
    bool SupportsStringCaseDictionaryResult() const;
    bool SupportsExactCodeOrderDomains() const;
    shared_ptr<NativeStringCaseDictionaryResult>
    PrepareStringCaseDictionaryResult(
        const NativeStringCaseProgram &program,
        shared_ptr<NativeStringDictionaryProgram> source_dictionary,
        const tqex_batch_state *source_batch, int32_t source_slot,
        const string &constant, int64_t max_resident_payload_bytes) const;
    int32_t ApplyStringCaseDictionaryCodes(
        const NativeStringCaseDictionaryResult &result,
        tqex_batch_state *batch, int32_t condition_slot,
        int32_t source_slot,
        shared_ptr<NativeExactCodeDomain> *order_domain = nullptr) const;
    NativeStringCaseSelectedValues
    ExportStringCaseDictionarySelected(
        const NativeStringCaseDictionaryResult &result,
        const vector<int32_t> &category_codes,
        const vector<uint8_t> &validity,
        int64_t max_selected_string_bytes) const;
    shared_ptr<NativeStringCaseProgram> CreateStringCase() const;
    int32_t EvaluateStringCaseBatch(
        const NativeStringCaseProgram &program, tqex_batch_state *batch,
        int32_t cond_left_slot, int32_t cond_right_slot,
        int32_t source_slot) const;
    shared_ptr<NativeStringDistinctProgram> CreateStringDistinct() const;
    void UpdateStringDistinct(const NativeStringDistinctProgram &program,
                              const tqex_batch_state *batch, int32_t column_slot) const;
    int64_t FinalizeStringDistinct(const NativeStringDistinctProgram &program) const;
    shared_ptr<NativeStringDictionaryProgram> CreateStringDictionary(
        int64_t max_rows, int64_t max_unique_values,
        int64_t max_string_bytes, int64_t max_live_payload_bytes) const;
    void UpdateStringDictionaryFromBatch(
        const NativeStringDictionaryProgram &program,
        const tqex_batch_state *batch, int32_t row_id_slot,
        int32_t string_slot) const;
    void FinalizeStringDictionary(
        const NativeStringDictionaryProgram &program,
        int64_t expected_row_count_at_eof) const;
    NativeStringDictionaryDomain StringDictionaryDomainInfo(
        const NativeStringDictionaryProgram &program) const;
    NativeStringDictionaryAttachResult AttachStringDictionaryToBatch(
        const NativeStringDictionaryProgram &program,
        tqex_batch_state *batch, int32_t row_id_slot,
        int32_t string_slot, int64_t max_call_live_payload_bytes) const;
    int64_t EstimateStringDictionaryLivePayload(
        const NativeStringDictionaryProgram &program, int32_t operation,
        int64_t row_count, int64_t string_bytes) const;
    NativeStringDictionarySelectedValues ExportSelectedStringDictionary(
        const NativeStringDictionaryProgram &program,
        const vector<int32_t> &category_codes,
        const vector<uint8_t> &validity,
        int64_t max_selected_string_bytes) const;
    NativeStringDictionaryMetrics StringDictionaryMetrics(
        const NativeStringDictionaryProgram &program) const;
    // Caller owns the returned batch and must destroy it with DestroyBatch(...).
    tqex_batch_state *ExecuteHashJoinBatchProject(
        const tqex_batch_state *build_batch, const vector<int32_t> &build_key_slots,
        const vector<int32_t> &build_payload_slots, const tqex_batch_state *probe_batch,
        const vector<int32_t> &probe_key_slots,
        const vector<int32_t> &probe_payload_slots) const;
    shared_ptr<NativePersistentHashJoinProgram> CreatePersistentHashJoin(
        const vector<int32_t> &key_scalar_types, int32_t join_kind,
        bool probe_is_left, bool include_row_ids, int64_t initial_build_capacity,
        int64_t max_build_rows) const;
    shared_ptr<NativePersistentHashJoinProgram> CreatePersistentHashJoinBounded(
        const vector<int32_t> &key_scalar_types, int32_t join_kind,
        bool probe_is_left, bool include_row_ids,
        int64_t initial_build_capacity, int64_t max_build_rows,
        int64_t max_resident_payload_bytes) const;
    shared_ptr<NativePersistentHashJoinProgram>
    CreatePersistentHashJoinBuildOutputBounded(
        const vector<int32_t> &key_scalar_types, int32_t join_kind,
        bool probe_is_left, int64_t initial_build_capacity,
        int64_t max_build_rows, int64_t max_resident_payload_bytes) const;
    void BuildUpdatePersistentHashJoin(
        NativePersistentHashJoinProgram &program, const tqex_batch_state *build_batch,
        const vector<int32_t> &build_key_slots,
        const vector<int32_t> &build_payload_slots) const;
    void FinalizePersistentHashJoinBuild(NativePersistentHashJoinProgram &program) const;
    NativePersistentHashJoinProbeResult ProbePersistentHashJoinBatchProject(
        const NativePersistentHashJoinProgram &program,
        const tqex_batch_state *probe_batch, const vector<int32_t> &probe_key_slots,
        const vector<int32_t> &probe_payload_slots, int32_t probe_row_id_slot = -1) const;
    NativePersistentHashJoinProbeResult
    ProbePersistentHashJoinBatchProjectBounded(
        const NativePersistentHashJoinProgram &program,
        const tqex_batch_state *probe_batch,
        const vector<int32_t> &probe_key_slots,
        const vector<int32_t> &probe_payload_slots,
        int64_t max_output_rows, int64_t max_output_payload_bytes,
        int64_t max_live_payload_bytes, int32_t probe_row_id_slot = -1) const;
    tqex_hash_join_result AccumulatePersistentHashJoinBuildMatches(
        NativePersistentHashJoinProgram &program,
        const tqex_batch_state *probe_batch,
        const vector<int32_t> &probe_key_slots, int64_t max_probe_rows,
        int64_t max_live_payload_bytes) const;
    tqex_hash_join_result FinalizePersistentHashJoinBuildMatches(
        NativePersistentHashJoinProgram &program) const;
    NativePersistentHashJoinMatchedBuildWindow
    ProjectPersistentHashJoinMatchedBuildWindow(
        const NativePersistentHashJoinProgram &program,
        int64_t window_offset, int64_t max_output_rows,
        int64_t max_output_payload_bytes,
        int64_t max_live_payload_bytes) const;
    int64_t PersistentHashJoinBuildRowCount(
        const NativePersistentHashJoinProgram &program) const;
    int64_t PersistentHashJoinAllocatedBuildCapacity(
        const NativePersistentHashJoinProgram &program) const;
    int64_t PersistentHashJoinIndexRunCount(
        const NativePersistentHashJoinProgram &program) const;
    int64_t PersistentHashJoinCurrentPayloadBytes(
        const NativePersistentHashJoinProgram &program) const;
    int64_t PersistentHashJoinPeakPayloadBytes(
        const NativePersistentHashJoinProgram &program) const;
    int32_t AddBatchStringColumn(tqex_batch_state *batch, const int64_t *offsets,
                                 const uint8_t *bytes, int64_t byte_length,
                                 const uint8_t *validity, const int32_t *dictionary_codes) const;
    vector<tqex_aggregate_result> Finalize(tqex_aggregate_state *state,
                                           idx_t result_count) const;
    void Destroy(tqex_aggregate_state *state) const;

    int32_t DeviceIndex() const;
    const tqex_compact_count_api *CompactTextCountAPI() const;
    const tqex_compact_count_api *CompactCountAPI(bool large_input, bool minute_key, bool case_key = false, bool distinct = false) const;
    decltype(&tqex_rocm_small_text_min_count_v1) SmallTextMinCountAPI() const;
    const tqex_text_contains_api *TextContainsAPI() const;
    const tqex_async_contains_api *AsyncContainsAPI() const;
    decltype(&tqex_rocm_compact_count_window_v1) CompactCountWindowAPI() const;
    const tqex_length_avg::API *LengthAvgAPI(bool byte_length) const;
    const tqex_numeric_count::API *NumericCountAPI() const;
    const tqex_fixed_scan_reduce::API *FixedScanReduceAPI() const;
    const tqex_int_distinct::API *IntDistinctAPI() const;
    const tqex_pair_stats::API *PairStatsAPI() const;
    const tqex_tcr_fused::FixedReduceAPI *FixedReduceTLAPI() const;
    const tqex_tcr_fused::DistinctI64API *DistinctI64TLAPI() const;
    const tqex_tcr_fused::PairHeavyAPI *PairHeavyTLAPI() const;
    const tqex_tcr_fused::StringDistinctAPI *StringDistinctTLAPI() const;
    const tqex_tcr_fused::StringKeyAggAPI *StringKeyAggTLAPI() const;
    const tqex_tcr_fused::StringContainsAPI *StringContainsTLAPI() const;
    const tqex_tcr_fused::SmallGroupedAggAPI *SmallGroupedAggTLAPI() const;
    const tqex_tcr_fused::StringCountTopNAPI *StringCountTopNTLAPI() const;
    const tqex_gpu_store::GpuColumnStoreAPI *GpuColumnStoreAPI() const;
    decltype(&tqex_rocm_host_window_v1) HostWindowAPI() const;
    uintptr_t ModuleIdentity() const;
    const string &Path() const;

private:
    using BatchRowCountFunction = int64_t (*)(const tqex_batch_state *);
    using BatchDeviceIndexFunction = int32_t (*)(const tqex_batch_state *);
    using FilterDestroyFunction = void (*)(tqex_filter_state *);
    using StringDictionaryDestroyFunction = void (*)(tqex_string_dictionary_state *);

    NativeAggregateBackend();
    NativeAggregateBackend(void *handle_p, bool owns_handle_p,
                           std::unique_ptr<CAbiBridgeSymbols> syms_p,
                           BatchRowCountFunction batch_row_count_p,
                           BatchDeviceIndexFunction batch_device_index_p,
                           FilterDestroyFunction filter_destroy_p,
                           StringDictionaryDestroyFunction string_dictionary_destroy_p,
                           int32_t device_index_p, string path_p);

    void EnsureFastApiBound() const;

    void *handle = nullptr;
    bool owns_handle = true;
    mutable std::atomic<bool> fast_api_bound {true};
    mutable std::mutex fast_api_bind_mu;
    BatchRowCountFunction batch_row_count = nullptr;
    BatchDeviceIndexFunction batch_device_index = nullptr;
    FilterDestroyFunction filter_destroy = nullptr;
    StringDictionaryDestroyFunction string_dictionary_destroy = nullptr;
    std::unique_ptr<CAbiBridgeSymbols> syms;
    int32_t device_index = -1;
    string path;
};

int32_t ResolveNativeAggregateDevice(const string &device, string &error);

} // namespace tqex
} // namespace duckdb
