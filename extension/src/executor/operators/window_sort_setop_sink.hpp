// SPDX-License-Identifier: Apache-2.0
// Unified Push-Based GPU Sort/TopN (`GpuSortTopNSink`), Limit (`GpuLimitOp`),
// Distinct (`GpuDistinctSink`), Window (`GpuWindowSink`), and SetOp (`GpuSetOpSink`)
// operators + shared Store-Scan late-materialization helpers (Slice S-4F1).
// Strict -std=c++11; ZERO optimizer/ includes; ZERO stream-0 syncs; ZERO TLS;
// ZERO mutable statics; ZERO SC-07 tier-flag tokens; ZERO SC-08 violations.
#pragma once

#include "abi/column_bridge.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/primitives_loader.hpp"
#include "executor/aqe_runtime.hpp"
#include "executor/expr_eval.hpp"
#include "executor/ops_internal.hpp"
#include "executor/pipeline_executor.hpp"
#include "plan/exec_ir.hpp"
#include "plan/func_alias_canonical.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

namespace duckdb {
namespace tenzza {

typedef std::function<DeviceTable(const ExecNode &)> PipelineNodeExecCallback;

namespace window_sort_setop_detail {

// Stack-local RAII guard: StreamRing sync runs strictly BEFORE GPU buffer destructors.
// Always declare strictly AFTER all GPU DeviceTable / Sink / Registry locals.
class ScopedWssStreamSyncFirstGuard {
public:
    explicit ScopedWssStreamSyncFirstGuard(const PipelineStreamContext &ctx) : ctx_(ctx) {}
    ~ScopedWssStreamSyncFirstGuard() noexcept { ctx_.SyncAllNoThrow(); }
    ScopedWssStreamSyncFirstGuard(const ScopedWssStreamSyncFirstGuard &) = delete;
    ScopedWssStreamSyncFirstGuard &operator=(const ScopedWssStreamSyncFirstGuard &) = delete;
private:
    const PipelineStreamContext &ctx_;
};

// RAII guard scoping `state.active_node_plan` so child calls never inherit parent plan.
class ScopedWssActivePlanGuard {
public:
    ScopedWssActivePlanGuard(ExecRuntimeState &state, const PhysicalNodePlan *plan_opt)
        : state_(state), prev_(state.active_node_plan) { state_.active_node_plan = plan_opt; }
    ~ScopedWssActivePlanGuard() noexcept { state_.active_node_plan = prev_; }
    ScopedWssActivePlanGuard(const ScopedWssActivePlanGuard &) = delete;
    ScopedWssActivePlanGuard &operator=(const ScopedWssActivePlanGuard &) = delete;
private:
    ExecRuntimeState &state_;
    const PhysicalNodePlan *prev_;
};

inline ExecutionTier EffectiveWssTier(const ExecRuntimeState &state, const PhysicalNodePlan *plan_opt = nullptr) {
    return (plan_opt != nullptr && plan_opt->execution_tier == ExecutionTier::Tier1Base)
               ? ExecutionTier::Tier1Base : state.EffectiveExecutionTier();
}
inline bool IsWssTier1Base(const ExecRuntimeState &state, const PhysicalNodePlan *plan_opt = nullptr) {
    return EffectiveWssTier(state, plan_opt) == ExecutionTier::Tier1Base;
}
inline bool IsTier2OnlySortForcedVariant(const std::string &fv) {
    return fv == "sort.tiny_alu_topn" || fv == "sort.radix_topn" ||
           fv == "str.short_key128" || fv == "agg.a8_unordered_limit";
}
inline bool IsTier2OnlyLimitForcedVariant(const std::string &fv) {
    return fv == "agg.a8_unordered_limit" || fv == "limit.unordered_fast";
}
inline uint32_t EncodeSortOrderFlags(OrderType type, OrderByNullType null_order) {
    uint32_t fl = (type == OrderType::DESCENDING) ? TENZZA_ORDER_DESC : TENZZA_ORDER_ASC;
    return fl | ((null_order == OrderByNullType::NULLS_LAST || null_order == OrderByNullType::ORDER_DEFAULT)
                     ? TENZZA_ORDER_NULLS_LAST : TENZZA_ORDER_NULLS_FIRST);
}
inline DeviceTable ExecuteWssChildNode(ExecRuntimeState &state, const ExecNode &child,
                                       const PipelineNodeExecCallback *cb_opt = nullptr) {
    ScopedWssActivePlanGuard reset_plan(state, nullptr);
    return (cb_opt != nullptr && static_cast<bool>(*cb_opt)) ? (*cb_opt)(child) : ExecuteExecNode(state, child);
}
inline DeviceTable ExecuteWssProjWithInput(ExecRuntimeState &state, const ExecNode &proj, DeviceTable &&in) {
    ScopedWssActivePlanGuard reset_plan(state, proj.phys_plan.cost_selected ? &proj.phys_plan : nullptr);
    return ExecuteProjectionNodeWithInput(state, proj, std::move(in));
}

DeviceTable GatherProjectedTable(const DeviceTable &input, const int32_t *gather_ids, uint64_t count,
                                 const vector<idx_t> &proj_map, const vector<ColumnBinding> &out_bindings,
                                 int32_t device_id);
uint64_t SelectNonZeroRowIds(ExecRuntimeState &state, DeviceColumn &pred_col, uint64_t row_count,
                             DeviceBuffer &d_ids_out, const char *tag);
DeviceColumn MuxColumnsOnBoolOnGpu(ExecRuntimeState &state, const DeviceColumn &cond,
                                   const DeviceColumn &t_col, const DeviceColumn &f_col,
                                   const LogicalType &out_type);
void MarkUncondProjRefs(const Expression &expr, const std::unordered_map<uint64_t, size_t> &layer_bmap,
                        std::vector<uint8_t> &strict_used_out);
bool InlineSingleProjLayer(unique_ptr<Expression> &expr_ptr, const ExecNode &proj_node,
                           const std::unordered_map<uint64_t, size_t> &proj_bmap, size_t &budget);
bool NormalizeBaseBoundRefs(unique_ptr<Expression> &expr_ptr, const std::vector<ops_detail::StoreColSpec> &base_specs,
                            const vector<ColumnBinding> &base_bindings);

#ifdef TENZZA_PACKED_VARCHAR_130
struct StoreScanProjFilterStack {
    std::vector<const ExecNode *> mid_projs;
    const ExecNode *mid_filter;
    const ExecNode *scan_node;
    ops_detail::StoreScanSource src;
    std::vector<ops_detail::StoreColSpec> scan_out_specs, base_specs;
    vector<ColumnBinding> base_bindings;
    std::vector<std::unordered_map<uint64_t, size_t>> mid_bmaps;
    std::unordered_map<uint64_t, size_t> base_bind_to_slot;
    StoreScanProjFilterStack() : mid_filter(nullptr), scan_node(nullptr) {}
};
struct StoreScanFilterState {
    std::unordered_map<uint32_t, DeviceColumn> resident_refs;
    bool has_sel, use_lazy_filter_mask, empty_result;
    DeviceBuffer d_surv_ids, d_filter_bits;
    uint64_t surviving, eff_rows;
    StoreScanFilterState()
        : has_sel(false), use_lazy_filter_mask(false), empty_result(false), surviving(0ULL), eff_rows(0ULL) {}
};

bool PeelStoreScanProjFilterStack(ExecRuntimeState &state, const ExecNode *root_child,
                                  bool reject_cte_cached, StoreScanProjFilterStack &out);
bool ValidateMidProjsStrict(const StoreScanProjFilterStack &stack, const std::vector<const Expression *> &top_exprs);
bool InlineNormalizeStoreExpr(const StoreScanProjFilterStack &stack, const Expression &expr,
                              size_t max_budget, unique_ptr<Expression> &out_expr);
bool EvalStoreScanFilterToLazyMaskOrIds(ExecRuntimeState &state, const StoreScanProjFilterStack &stack,
                                        StoreScanFilterState &out);
bool CompactStoreScanLazyMask(ExecRuntimeState &state, const StoreScanProjFilterStack &stack,
                              StoreScanFilterState &fs, const char *tag);
bool MaterializeStoreWorkBase(ExecRuntimeState &state, const StoreScanProjFilterStack &stack,
                              StoreScanFilterState &fs, const std::vector<ops_detail::StoreColSpec> &col_specs,
                              const vector<ColumnBinding> &col_binds, bool compact_now,
                              const char *compact_tag, DeviceTable &base_out);
void MapLocalRowIdsThroughSelection(ExecRuntimeState &state, const DeviceBuffer &d_surv_ids,
                                    uint64_t surviving, const DeviceBuffer &d_local_ids,
                                    uint64_t out_count, DeviceBuffer &d_base_rids_out, const char *tag);
bool LateMaterializeStoreRowsAndReplayProjs(ExecRuntimeState &state, const StoreScanProjFilterStack &stack,
                                            StoreScanFilterState &fs, const int32_t *base_rid_ptr,
                                            const DeviceBuffer *base_rid_buf, uint64_t out_count,
                                            const vector<LogicalType> &out_types,
                                            const vector<ColumnBinding> &out_bindings,
                                            const char *d2h_tag, DeviceTable &out_table);
#endif

class GpuMorselSinkBase : public GpuSink {
public:
    GpuMorselSinkBase(ExecRuntimeState &state, const ExecNode &node, uint32_t buffer_id = 0u,
                      uint32_t consumer_ref_count = 0u, const PipelineStreamContext *stream_ctx_opt = nullptr)
        : state_(state), node_(node), buffer_id_(buffer_id), consumer_ref_count_(consumer_ref_count),
          stream_ctx_opt_(stream_ctx_opt), last_stream_slot_(0u) {}
    void ConsumeMorsel(DeviceId, TenzzaStream, uint32_t stream_slot, GpuMorsel &&morsel) override;
protected:
    void PublishIfNeeded(DeviceId dev, DeviceTable &&out, PipelineBufferRegistry &reg);
    DeviceTable DrainMorselsToTable();
    ExecRuntimeState &state_;
    const ExecNode &node_;
    uint32_t buffer_id_, consumer_ref_count_;
    const PipelineStreamContext *stream_ctx_opt_;
    uint32_t last_stream_slot_;
    std::vector<DeviceTable> morsels_;
};

} // namespace window_sort_setop_detail

class GpuSortTopNSink : public window_sort_setop_detail::GpuMorselSinkBase {
public:
    using GpuMorselSinkBase::GpuMorselSinkBase;
    void Finalize(DeviceId device_id, TenzzaStream stream, PipelineBufferRegistry &registry) override;
    DeviceTable FinalizeToTable();
    static DeviceTable ExecuteSortOrTopNOnTable(ExecRuntimeState &state, const ExecNode &node, DeviceTable input);
    static DeviceTable ExecuteSortOrTopN(ExecRuntimeState &state, const ExecNode &node,
                                         const PipelineNodeExecCallback *child_cb_opt = nullptr);
};

class GpuLimitOp {
public:
    static DeviceTable ExecuteLimit(ExecRuntimeState &state, const ExecNode &node,
                                    const PipelineNodeExecCallback *child_cb_opt = nullptr);
};

class GpuDistinctSink : public window_sort_setop_detail::GpuMorselSinkBase {
public:
    using GpuMorselSinkBase::GpuMorselSinkBase;
    void Finalize(DeviceId device_id, TenzzaStream stream, PipelineBufferRegistry &registry) override;
    static DeviceTable ExecuteDistinctOnTable(ExecRuntimeState &state, const ExecNode &node, DeviceTable in);
    static DeviceTable ExecuteDistinct(ExecRuntimeState &state, const ExecNode &node,
                                       const PipelineNodeExecCallback *child_cb_opt = nullptr);
};

class GpuWindowSink : public window_sort_setop_detail::GpuMorselSinkBase {
public:
    using GpuMorselSinkBase::GpuMorselSinkBase;
    void Finalize(DeviceId device_id, TenzzaStream stream, PipelineBufferRegistry &registry) override;
    static DeviceTable ExecuteWindow(ExecRuntimeState &state, const ExecNode &node,
                                     const PipelineNodeExecCallback *child_cb_opt = nullptr);
};

class GpuSetOpSink : public window_sort_setop_detail::GpuMorselSinkBase {
public:
    using GpuMorselSinkBase::GpuMorselSinkBase;
    void Finalize(DeviceId device_id, TenzzaStream stream, PipelineBufferRegistry &registry) override;
    static DeviceTable ExecuteSetOp(ExecRuntimeState &state, const ExecNode &node,
                                    const PipelineNodeExecCallback *child_cb_opt = nullptr);
};

} // namespace tenzza
} // namespace duckdb
