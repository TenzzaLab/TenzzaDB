// SPDX-License-Identifier: Apache-2.0
// Preselected scan AQE mode and pin lifetime changes are licensed under LicenseRef-MITNAR-1.0.
// 3-Facet Push-Based GPU Scan Source (`GpuScanSource` + `ScanOperatorDescriptor`) &
// Single Exhaustive `switch (ScanDispatchKind)` Linear Scan/Filter/Projection Execution.
// Strict -std=c++11; ZERO optimizer/ includes; ZERO stream-0 syncs; ZERO mutable statics;
// ZERO static estimates (SC-19b); ZERO non-alias Try* decls (SC-19a).
#pragma once

#include "abi/column_bridge.hpp"
#include "abi/primitives_loader.hpp"
#include "common/error_and_cancel.hpp"
#include "executor/aqe_runtime.hpp"
#include "executor/expr_eval.hpp"
#include "executor/gpu_morsel.hpp"
#include "executor/ops_internal.hpp"
#include "executor/pipeline_executor.hpp"
#include "plan/exec_ir.hpp"
#include "storage/table_cache_invalidation.hpp"

#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/common/types/vector.hpp"
#include "duckdb/common/unique_ptr.hpp"
#include "duckdb/function/table_function.hpp"

#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace duckdb {
class ClientContext;
namespace tenzza {

typedef std::function<DeviceTable(const ExecNode &)> PipelineNodeExecCallback;

struct ScanOperatorDescriptor {
    ScanDispatchKind dispatch = ScanDispatchKind::StandardScan;
    ScanStrategy strategy = ScanStrategy::DuckDbChunkUpload;
    AotGateClass aot_gate_class = AotGateClass::None;
    DataFeatureTrust data_feature_trust = DataFeatureTrust::UnverifiedEstimate;
    bool supports_aqe = false;
};

enum class GpuScanSourceKind : uint8_t {
    RESIDENT_STORE = 0, DIRECT_LAKEHOUSE = 1, DUCKDB_MVCC_STREAM = 2,
    CHUNK_GET = 3, EXPRESSION_GET = 4, DUMMY_SCAN = 5, EMPTY_RESULT = 6
};

enum class MorselMode : uint8_t { WholeResident = 0, StreamingRowGroup = 1 };

struct GpuScanSourceDesc {
    GpuScanSourceKind source_kind;
    MorselMode morsel_mode;
    AqeScanMorselChoice aqe_planned_choice;
    uint64_t initial_morsel_rows;
    uint32_t num_streams;
    bool allow_sip_bloom;
    bool switched_from_streaming;
    bool filtered_scan_cold_load_authorized;
    std::vector<idx_t> projected_col_indices;
    uint32_t pushed_filter_count;
    CommittedEpoch committed_epoch;
    TableMvccCacheStatus mvcc_status;
    GpuScanSourceDesc()
        : source_kind(GpuScanSourceKind::DUCKDB_MVCC_STREAM), morsel_mode(MorselMode::WholeResident),
          aqe_planned_choice(AqeScanMorselChoice::WholeResident),
          initial_morsel_rows(0ULL), num_streams(2u), allow_sip_bloom(false),
          switched_from_streaming(false), filtered_scan_cold_load_authorized(false),
          pushed_filter_count(0u),
          committed_epoch(0ULL), mvcc_status(TableMvccCacheStatus::UNCHECKPOINTED_OR_INMEMORY) {}
};

GpuScanSourceDesc BuildGpuScanSourceDesc(ExecRuntimeState &state, const ExecNode &scan_node,
                                         const PhysicalNodePlan *plan_opt = nullptr,
                                         const AqeScanModeDecision *preselected_mode_opt = nullptr,
                                         AqeScanModeDecision *resolved_mode_out = nullptr);

class GpuScanSource final : public GpuSource {
public:
    GpuScanSource(ExecRuntimeState &state, const ExecNode &scan_node, const ExecNode *stacked_filter_opt = nullptr,
                  const PhysicalNodePlan *plan_opt = nullptr, bool allow_lazy_varchar_mask = true,
                  const AqeScanModeDecision *preselected_mode_opt = nullptr);
    ~GpuScanSource() override;
    GpuScanSource(const GpuScanSource &) = delete;
    GpuScanSource &operator=(const GpuScanSource &) = delete;

    static ScanOperatorDescriptor Describe(const ExecNode &node);
    static DeviceTable ExecuteDispatch(ExecRuntimeState &state, const ExecNode &node,
                                       const PipelineNodeExecCallback *child_cb = nullptr,
                                       const PhysicalNodePlan *plan_opt = nullptr);

    const GpuScanSourceDesc &Desc() const { return desc_; }
    const PhysicalNodePlan &Plan() const { return phys_plan_; }
    bool IsExhausted() const { return eof_; }

    bool NextMorsel(DeviceId device_id, TenzzaStream stream, uint32_t stream_slot,
                    uint64_t target_morsel_rows, GpuMorsel &morsel_out) override;
    bool NextDeviceTableMorsel(DeviceId device_id, TenzzaStream stream, uint32_t stream_slot,
                               uint64_t target_morsel_rows, DeviceTable &table_out, bool &is_single_resident_out);

private:
    void InitDuckDbMvccStream();
    bool NextDuckDbMvccMorsel(DeviceId device_id, uint64_t target_morsel_rows, DeviceTable &table_out);
    bool NextSingleShotTable(DeviceId device_id, DeviceTable &table_out, bool &is_resident_out,
                             AqeScanDeclineReason &decline_reason_out,
                             std::string &decline_detail_out, bool &scan_work_started_out);

    ExecRuntimeState &state_;
    const ExecNode &node_;
    const ExecNode *stacked_filter_opt_;
    const PhysicalNodePlan &phys_plan_;
    bool allow_lazy_varchar_mask_;
    GpuScanSourceDesc desc_;
    bool has_pending_aqe_trigger_;
    AqeTriggerRecord pending_aqe_trigger_;
    uint64_t next_morsel_id_, emitted_rows_;
    bool initialized_, eof_, mvcc_pushdown_proj_;
    vector<LogicalType> mvcc_scan_types_;
    vector<ColumnBinding> mvcc_scan_bindings_;
    unique_ptr<GlobalTableFunctionState> mvcc_global_state_;
    unique_ptr<LocalTableFunctionState> mvcc_local_state_;
    DataChunk mvcc_scan_chunk_;
    DeviceTable cached_whole_table_;
    bool has_cached_whole_table_;
    uint64_t cached_slice_offset_;
};

// SC-18c Direct DuckDB DictionaryVector Result Emission Cursor (defined in result_emit.cpp)
struct DictVectorEmitTelemetry {
    uint64_t dict_vector_cols_emitted, dict_vector_overcap_fallbacks;
    DictVectorEmitTelemetry() : dict_vector_cols_emitted(0ULL), dict_vector_overcap_fallbacks(0ULL) {}
};

class ScopedDictVectorEmitObserver {
public:
    explicit ScopedDictVectorEmitObserver(DictVectorEmitTelemetry *target);
    ~ScopedDictVectorEmitObserver();
    ScopedDictVectorEmitObserver(const ScopedDictVectorEmitObserver &) = delete;
    ScopedDictVectorEmitObserver &operator=(const ScopedDictVectorEmitObserver &) = delete;
private:
    DictVectorEmitTelemetry *prev_;
};

struct DirectDictColumnCache {
    bool is_dict_emitted, needs_null_slot;
    uint32_t dict_cardinality, dict_size, null_slot;
    std::string dict_id;
    unique_ptr<Vector> dict_vec;
    std::vector<uint32_t> slab_codes;
    DirectDictColumnCache()
        : is_dict_emitted(false), needs_null_slot(false), dict_cardinality(0u), dict_size(0u), null_slot(0u) {}
    DirectDictColumnCache(DirectDictColumnCache &&) noexcept = default;
    DirectDictColumnCache &operator=(DirectDictColumnCache &&) noexcept = default;
    DirectDictColumnCache(const DirectDictColumnCache &) = delete;
    DirectDictColumnCache &operator=(const DirectDictColumnCache &) = delete;
};

struct DirectResultEmitCursor {
    bool active, use_fast_pinned;
    DeviceId device_id;
    uint64_t cancel_token_handle, total_rows, slab_base_row, slab_row_count, slab_local_pos, fallback_row_pos;
    uint32_t chunk_counter;
    DeviceTable table;
    std::vector<DeviceColumn> materialized_overrides;
    std::vector<uint8_t> has_override;
    vector<LogicalType> out_types;
    std::vector<DirectDictColumnCache> dict_caches;
    std::vector<HostColumnSlab> slabs;
    DirectResultEmitCursor()
        : active(false), use_fast_pinned(false), device_id(kDefaultDeviceId), cancel_token_handle(0ULL),
          total_rows(0ULL), slab_base_row(0ULL), slab_row_count(0ULL), slab_local_pos(0ULL),
          fallback_row_pos(0ULL), chunk_counter(0u) {}
    DirectResultEmitCursor(DirectResultEmitCursor &&) noexcept = default;
    DirectResultEmitCursor &operator=(DirectResultEmitCursor &&) noexcept = default;
    DirectResultEmitCursor(const DirectResultEmitCursor &) = delete;
    DirectResultEmitCursor &operator=(const DirectResultEmitCursor &) = delete;
    void Reset() { *this = DirectResultEmitCursor(); }
};

void InitializeDirectResultEmitCursor(ClientContext &ctx, DeviceTable &&table, DeviceId device_id,
                                      uint64_t cancel_token_handle, const vector<LogicalType> &out_types,
                                      DirectResultEmitCursor &cursor_out, DictVectorEmitTelemetry *telemetry_opt = nullptr);
bool EmitDeviceTableMorselToDataChunk(ClientContext &ctx, DirectResultEmitCursor &cursor, DataChunk &out_chunk);

class ScopedDirectEmitCursorTarget {
public:
    ScopedDirectEmitCursorTarget(DirectResultEmitCursor *cursor_target, bool *active_flag);
    ~ScopedDirectEmitCursorTarget();
    ScopedDirectEmitCursorTarget(const ScopedDirectEmitCursorTarget &) = delete;
    ScopedDirectEmitCursorTarget &operator=(const ScopedDirectEmitCursorTarget &) = delete;
private:
    DirectResultEmitCursor *prev_cursor_;
    bool *prev_active_;
};

bool ExecuteHostProjectionOnCollection(ExecRuntimeState &state, const ExecNode &node, const ColumnDataCollection &in_coll,
                                       const vector<ColumnBinding> &ib, ColumnDataCollection &out_coll);

uint64_t GetConfiguredMorselRows(ClientContext &context);
bool ExecuteMorselScanFilterProjPipeline(ExecRuntimeState &state, const ExecNode &root_node,
                                         DeviceTable &out_table,
                                         const PhysicalNodePlan *plan_opt = nullptr,
                                         uint64_t row_limit = std::numeric_limits<uint64_t>::max());

namespace ops_detail {
bool EvalSingleVNativeEmptyPredToBitmask(ExecRuntimeState &state, const DeviceTable &input,
                                         const Expression &expr, DeviceBuffer &bitmask_out);
bool EvalSingleVNativeEmptyPredListToBitmask(ExecRuntimeState &state, const DeviceTable &input,
                                             const vector<unique_ptr<Expression>> &predicates, DeviceBuffer &bitmask_out);
CostOrderedConjResult EvalCostOrderedConjunctionOnGpu(
    ExecRuntimeState &state, const DeviceTable &input, const vector<unique_ptr<Expression>> &predicates,
    ExprLoweringSite site, const std::vector<uint64_t> &col_est_bytes, const DeviceBuffer *d_init_ids_or_null = nullptr,
    uint64_t init_ids_count = 0ULL, const DeviceBuffer *init_bitmask_or_null = nullptr,
    bool has_init_bitmask_surv = false, uint64_t init_bitmask_surv = 0ULL,
    const DeviceBuffer *init_cached_ids_or_null = nullptr, bool skip_final_popcnt = false);
#ifdef TENZZA_PACKED_VARCHAR_130
bool ResolveStoreScanSource(ExecRuntimeState &state, const ExecNode &scan_node, StoreScanSource &out);
bool ResolveStoreColSpec(const StoreScanSource &src, const ColumnIndex &ci, StoreColSpec &out);
bool ResolveStoreColByPrimaryIdx(const StoreScanSource &src, idx_t primary_idx, StoreColSpec &out);
bool PruneTzdbRowGroupsFromGpuPreds(const TzdbTableHandle &tz, const std::vector<StoreColSpec> &filter_specs,
                                    const vector<ColumnBinding> &filter_bindings,
                                    const vector<unique_ptr<Expression>> &all_preds, RowGroupPruneResult &pr_out);
bool MaterializeTinyTzdbRowsToHostTable(ExecRuntimeState &state, const StoreScanSource &src,
                                        const std::vector<StoreColSpec> &final_specs, const vector<LogicalType> &out_types,
                                        const vector<ColumnBinding> &out_bindings, const void *d_row_ids_u32,
                                        uint64_t out_count, const char *d2h_label, DeviceTable &out_table);
bool EvalStoreScanFiltersToSelection(
    ExecRuntimeState &state, const StoreScanSource &src, const ExecNode &scan_node, const ExecNode *extra_filter_or_null,
    const std::vector<StoreColSpec> &scan_out_specs, std::unordered_map<uint32_t, DeviceColumn> &resident_refs,
    bool &has_selection_out, DeviceBuffer &d_surv_ids_out, uint64_t &surviving_out, DeviceColumn *pred_out_or_null = nullptr,
    bool skip_select_nonzero = false, bool allow_varchar_lazy_mask = false, bool defer_select_nonzero_for_lazy_mask = false,
    DeviceBuffer *bitmask_out_or_null = nullptr, const PhysicalNodePlan *plan_opt = nullptr);
bool ExecuteFusedStoreScanProjection(ExecRuntimeState &state, const ExecNode &node, DeviceTable &out_table,
                                     const PhysicalNodePlan *plan_opt = nullptr);
bool ExecuteTopNOverStoreScan(ExecRuntimeState &state, const ExecNode &topn_node, DeviceTable &out_table,
                              const PhysicalNodePlan *plan_opt = nullptr);
#endif
} // namespace ops_detail

namespace scan_source_detail {
uint64_t ReadConfiguredMorselRows(const ClientContext &client);
AqeScanModeDecision SelectScanMorselMode(ExecRuntimeState &state, const ExecNode &scan_node,
                                         const PhysicalNodePlan *plan_opt = nullptr,
                                         bool record_aqe_trigger = false);
bool ResolveUnifiedMorselPlan(ExecRuntimeState &state, const ExecNode &scan_node, MorselMode &mode_out,
                              uint64_t &morsel_rows_out, uint32_t &num_streams_out);
bool UnwindLinearScanFilterProjChain(const ExecNode &start_node, std::vector<const ExecNode *> &ops_bottom_up,
                                     const ExecNode *&leaf_scan_out);
DeviceTable ApplyFilterNodeOnMorselCore(ExecRuntimeState &state, const ExecNode &node, DeviceTable input);
DeviceTable ApplyLinearUnaryOpsOnMorsel(ExecRuntimeState &state, const std::vector<const ExecNode *> &ops_bottom_up,
                                        DeviceTable morsel, bool preserve_single_shot_meta = false);
bool ExecuteScanFilterProjStageOnPipeline(ExecRuntimeState &state, const ExecNode &root_node, PipelineStreamContext &stream_ctx,
                                          DeviceTable &out_table, const PhysicalNodePlan *plan_opt = nullptr,
                                          uint64_t row_limit = std::numeric_limits<uint64_t>::max());
DeviceTable ExecuteUnifiedScanNode(ExecRuntimeState &state, const ExecNode &node);
DeviceTable ExecuteUnifiedFilterNode(ExecRuntimeState &state, const ExecNode &node);
DeviceTable ExecuteUnifiedFilterNodeWithCb(ExecRuntimeState &state, const ExecNode &node, const PipelineNodeExecCallback *child_cb);
DeviceTable ExecuteUnifiedProjectionNodeWithInput(ExecRuntimeState &state, const ExecNode &node, DeviceTable input);
DeviceTable ExecuteUnifiedProjectionNode(ExecRuntimeState &state, const ExecNode &node);
DeviceTable ExecuteUnifiedProjectionNodeWithCb(ExecRuntimeState &state, const ExecNode &node, const PipelineNodeExecCallback *child_cb);
#ifdef TENZZA_PACKED_VARCHAR_130
bool ResolveStoreScanSourceCore(ExecRuntimeState &state, const ExecNode &scan_node, ops_detail::StoreScanSource &out);
bool CollectStoreScanFilterSpecsAndPredsCore(const ops_detail::StoreScanSource &src, const ExecNode &scan_node,
                                             const ExecNode *extra_filter_or_null, const std::vector<ops_detail::StoreColSpec> &scan_out_specs,
                                             std::vector<ops_detail::StoreColSpec> &filter_specs, vector<ColumnBinding> &filter_bindings,
                                             vector<unique_ptr<Expression>> &all_preds, std::vector<uint8_t> &filter_slot_used);
bool EvalStoreScanFiltersToSelectionCore(ExecRuntimeState &state, const ops_detail::StoreScanSource &src, const ExecNode &scan_node,
                                         const ExecNode *extra_filter_or_null, const std::vector<ops_detail::StoreColSpec> &scan_out_specs,
                                         std::unordered_map<uint32_t, DeviceColumn> &resident_refs, bool &has_selection_out,
                                         DeviceBuffer &d_surv_ids_out, uint64_t &surviving_out, DeviceColumn *pred_out_or_null,
                                         bool skip_select_nonzero, bool allow_varchar_lazy_mask, bool defer_select_nonzero_for_lazy_mask,
                                         DeviceBuffer *bitmask_out_or_null, const PhysicalNodePlan *plan_opt = nullptr,
                                         AqeScanDeclineReason *decline_reason_out = nullptr,
                                         std::string *decline_detail_out = nullptr,
                                         bool *scan_work_started_out = nullptr);
bool ExecuteStoreScanOrFilterCore(ExecRuntimeState &state, const ExecNode &scan_node, const ExecNode *extra_filter_or_null,
                                  DeviceTable &out_table, bool allow_lazy_varchar_mask = true, const PhysicalNodePlan *plan_opt = nullptr,
                                  AqeScanDeclineReason *decline_reason_out = nullptr,
                                  std::string *decline_detail_out = nullptr,
                                  bool *scan_work_started_out = nullptr,
                                  bool *is_duck_non_tzdb_out = nullptr,
                                  bool whole_filtered_mode = false,
                                  bool allow_filtered_cold_load = false);
#endif
} // namespace scan_source_detail

} // namespace tenzza
} // namespace duckdb
