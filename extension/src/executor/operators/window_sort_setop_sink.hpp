// SPDX-License-Identifier: Apache-2.0
// 3-Facet GPU Sort/TopN, Limit, Distinct, Window, and SetOp operators with Single
// `switch (<op>_dispatch)`, `IAqeAdaptable`, & shared Store-Scan late-materialization helpers.
// Strict -std=c++11; ZERO optimizer/ includes; ZERO stream-0 syncs; ZERO TLS;
// ZERO mutable statics; ZERO static estimates (SC-19b); ZERO Try* defs (SC-19a).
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
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

namespace duckdb {
namespace tenzza {

typedef std::function<DeviceTable(const ExecNode &)> PipelineNodeExecCallback;

// Pure declarative Descriptor Facets read by plan/ & optimizer/ telemetry.
template <typename DispatchT, typename StrategyT = uint8_t>
struct WssOperatorDescriptor {
    DispatchT dispatch = DispatchT();
    StrategyT strategy = StrategyT();
    AotGateClass aot_gate_class = AotGateClass::None;
    DataFeatureTrust data_feature_trust = DataFeatureTrust::UnverifiedEstimate;
    bool supports_aqe = true;
};
typedef WssOperatorDescriptor<SortTopNDispatchKind, SortStrategy> SortTopNOperatorDescriptor;
typedef WssOperatorDescriptor<uint8_t, uint8_t> LimitOperatorDescriptor;
typedef WssOperatorDescriptor<DistinctDispatchKind, AggStrategy> DistinctOperatorDescriptor;
typedef WssOperatorDescriptor<WindowDispatchKind, WindowStrategy> WindowOperatorDescriptor;
typedef WssOperatorDescriptor<SetOpDispatchKind, uint8_t> SetOpOperatorDescriptor;

namespace window_sort_setop_detail {

// Stack-local RAII guard: StreamRing sync runs strictly BEFORE GPU buffer destructors.
class ScopedWssStreamSyncFirstGuard {
    const PipelineStreamContext &ctx_;
public:
    explicit ScopedWssStreamSyncFirstGuard(const PipelineStreamContext &ctx) : ctx_(ctx) {}
    ~ScopedWssStreamSyncFirstGuard() noexcept { ctx_.SyncAllNoThrow(); }
    ScopedWssStreamSyncFirstGuard(const ScopedWssStreamSyncFirstGuard &) = delete;
    ScopedWssStreamSyncFirstGuard &operator=(const ScopedWssStreamSyncFirstGuard &) = delete;
};

// RAII guard scoping `state.active_node_plan` so child calls never inherit parent plan.
class ScopedWssActivePlanGuard {
    ExecRuntimeState &state_; const PhysicalNodePlan *prev_;
public:
    ScopedWssActivePlanGuard(ExecRuntimeState &s, const PhysicalNodePlan *p) : state_(s), prev_(s.active_node_plan) { state_.active_node_plan = p; }
    ~ScopedWssActivePlanGuard() noexcept { state_.active_node_plan = prev_; }
    ScopedWssActivePlanGuard(const ScopedWssActivePlanGuard &) = delete;
    ScopedWssActivePlanGuard &operator=(const ScopedWssActivePlanGuard &) = delete;
};

inline uint64_t SaturatingMulU64(uint64_t a, uint64_t b) {
    if (!a || !b) return 0ULL;
    const uint64_t m = std::numeric_limits<uint64_t>::max();
    return (a > m / b) ? m : (a * b);
}
inline uint64_t SaturatingAddU64(uint64_t a, uint64_t b) {
    const uint64_t m = std::numeric_limits<uint64_t>::max();
    return (a > m - b) ? m : (a + b);
}
inline uint32_t CeilDivClampU32(uint64_t num, uint64_t den, uint32_t lo, uint32_t hi) {
    if (!den) return hi;
    const uint64_t q = (num / den) + ((num % den) ? 1ULL : 0ULL);
    return (q <= lo) ? lo : ((q >= hi) ? hi : static_cast<uint32_t>(q));
}
inline ExecutionTier EffectiveWssTier(const ExecRuntimeState &s, const PhysicalNodePlan *p = nullptr) {
    if (p && p->execution_tier == ExecutionTier::Tier1Base) return ExecutionTier::Tier1Base;
    return s.EffectiveExecutionTier();
}
inline bool IsWssTier1Base(const ExecRuntimeState &s, const PhysicalNodePlan *p = nullptr) { return EffectiveWssTier(s, p) == ExecutionTier::Tier1Base; }
inline bool IsTier2OnlySortForcedVariant(const std::string &fv) { return fv == "sort.tiny_alu_topn" || fv == "sort.radix_topn" || fv == "str.short_key128" || fv == "agg.a8_unordered_limit"; }
inline bool IsTier2OnlyLimitForcedVariant(const std::string &fv) { return fv == "agg.a8_unordered_limit" || fv == "limit.unordered_fast"; }
inline uint32_t EncodeSortOrderFlags(OrderType type, OrderByNullType null_order) {
    return ((type == OrderType::DESCENDING) ? TENZZA_ORDER_DESC : TENZZA_ORDER_ASC) |
           ((null_order == OrderByNullType::NULLS_LAST || null_order == OrderByNullType::ORDER_DEFAULT) ? TENZZA_ORDER_NULLS_LAST : TENZZA_ORDER_NULLS_FIRST);
}
inline void EmitWssAqeTrigger(GpuProfileCollector *prof, uint32_t stage_id, const char *trig, const char *from_s,
                              const char *to_s, uint64_t actual_rows, const std::string &detail) {
    if (!prof) return;
    AqeTriggerRecord rec; rec.stage_id = stage_id; rec.trigger_kind = trig ? trig : "LiveVramHeadroom";
    rec.from_strategy = from_s ? from_s : ""; rec.to_strategy = to_s ? to_s : "";
    rec.estimated_rows = actual_rows; rec.actual_rows = actual_rows;
    rec.reason = std::string(OwnerTag(OwnerComponent::AqeRuntime)) + " " + detail;
    prof->RecordAqeTrigger(rec);
}
inline DeviceTable ExecuteWssChildNode(ExecRuntimeState &s, const ExecNode &c, const PipelineNodeExecCallback *ccb = nullptr) {
    ScopedWssActivePlanGuard g(s, nullptr);
    return (ccb && static_cast<bool>(*ccb)) ? (*ccb)(c) : ExecuteExecNode(s, c);
}
inline DeviceTable ExecuteWssProjWithInput(ExecRuntimeState &s, const ExecNode &pn, DeviceTable &&in) {
    ScopedWssActivePlanGuard g(s, pn.phys_plan.cost_selected ? &pn.phys_plan : nullptr);
    return ExecuteProjectionNodeWithInput(s, pn, std::move(in));
}

DeviceTable GatherProjectedTable(const DeviceTable &in, const int32_t *gids, uint64_t cnt, const vector<idx_t> &pm, const vector<ColumnBinding> &ob, int32_t dev);
uint64_t SelectNonZeroRowIds(ExecRuntimeState &state, DeviceColumn &pred, uint64_t rows, DeviceBuffer &d_ids, const char *tag);
DeviceColumn MuxColumnsOnBoolOnGpu(ExecRuntimeState &state, const DeviceColumn &cond, const DeviceColumn &tc, const DeviceColumn &fc, const LogicalType &ot);
void MarkUncondProjRefs(const Expression &expr, const std::unordered_map<uint64_t, size_t> &bmap, std::vector<uint8_t> &used);
bool InlineSingleProjLayer(unique_ptr<Expression> &expr_ptr, const ExecNode &pn, const std::unordered_map<uint64_t, size_t> &bmap, size_t &budget);
void MapLocalRowIdsThroughSelection(ExecRuntimeState &state, const DeviceBuffer &d_surv, uint64_t surv, const DeviceBuffer &d_loc, uint64_t ocnt, DeviceBuffer &d_base, const char *tag);

#ifdef TENZZA_PACKED_VARCHAR_130
struct StoreScanProjFilterStack {
    std::vector<const ExecNode *> mid_projs;
    const ExecNode *mid_filter = nullptr, *scan_node = nullptr;
    ops_detail::StoreScanSource src;
    std::vector<ops_detail::StoreColSpec> scan_out_specs, base_specs;
    vector<ColumnBinding> base_bindings;
    std::vector<std::unordered_map<uint64_t, size_t>> mid_bmaps;
    std::unordered_map<uint64_t, size_t> base_bind_to_slot;
};
struct StoreScanFilterState {
    std::unordered_map<uint32_t, DeviceColumn> resident_refs;
    bool has_sel = false, use_lazy_filter_mask = false, empty_result = false;
    DeviceBuffer d_surv_ids, d_filter_bits;
    uint64_t surviving = 0ULL, eff_rows = 0ULL;
};
bool NormalizeBaseBoundRefs(unique_ptr<Expression> &expr_ptr, const std::vector<ops_detail::StoreColSpec> &bspecs, const vector<ColumnBinding> &bbinds);
bool PeelStoreScanProjFilterStack(ExecRuntimeState &state, const ExecNode *rc, bool rej_cte, StoreScanProjFilterStack &out);
bool ValidateMidProjsStrict(const StoreScanProjFilterStack &st, const std::vector<const Expression *> &top);
bool InlineNormalizeStoreExpr(const StoreScanProjFilterStack &st, const Expression &expr, size_t max_b, unique_ptr<Expression> &out);
bool EvalStoreScanFilterToLazyMaskOrIds(ExecRuntimeState &state, const StoreScanProjFilterStack &st, StoreScanFilterState &out);
bool CompactStoreScanLazyMask(ExecRuntimeState &state, const StoreScanProjFilterStack &st, StoreScanFilterState &fs, const char *tag);
bool MaterializeStoreWorkBase(ExecRuntimeState &state, const StoreScanProjFilterStack &st, StoreScanFilterState &fs,
                              const std::vector<ops_detail::StoreColSpec> &cs, const vector<ColumnBinding> &cb, bool comp, const char *ctag, DeviceTable &base);
bool LateMaterializeStoreRowsAndReplayProjs(ExecRuntimeState &state, const StoreScanProjFilterStack &st, StoreScanFilterState &fs,
                                            const int32_t *rp, const DeviceBuffer *rb, uint64_t ocnt, const vector<LogicalType> &ot,
                                            const vector<ColumnBinding> &ob, const char *tag, DeviceTable &out_table);
#endif

// Shared morsel accumulation + `IAqeAdaptable` breaker base for Sort/Distinct/Window/SetOp sinks.
class GpuMorselSinkBase : public GpuSink, public IAqeAdaptable {
public:
    GpuMorselSinkBase(ExecRuntimeState &s, const ExecNode &n, uint32_t bid = 0u, uint32_t rc = 0u,
                      const PipelineStreamContext *ctx = nullptr, const PhysicalNodePlan *plan_opt = nullptr,
                      AqeRuntimeDriver *aqe_opt = nullptr)
        : state_(s), node_(n), phys_plan_(plan_opt ? *plan_opt : n.phys_plan),
          buffer_id_(bid), consumer_ref_count_(rc), stream_ctx_opt_(ctx), aqe_driver_opt_(aqe_opt), last_stream_slot_(0u) {}
    void ConsumeMorsel(DeviceId device_id, TenzzaStream stream, uint32_t stream_slot, GpuMorsel &&morsel) override;
    AqeBreakerObservation ObserveRuntime(const DeviceTable &input, uint64_t live_headroom_bytes) const;
    AqeBreakerObservation ObserveRuntimePair(const DeviceTable &lhs, const DeviceTable &rhs, uint64_t live_headroom_bytes) const;
protected:
    DeviceTable DrainMorselsToTable();
    void PublishIfNeeded(DeviceId dev, DeviceTable &&out, PipelineBufferRegistry &reg);
    bool EvalAqeBreaker(const AqeBreakerObservation &obs, AqeRuntimeDriver *aqe_opt);
    ExecRuntimeState &state_; const ExecNode &node_; const PhysicalNodePlan &phys_plan_;
    uint32_t buffer_id_, consumer_ref_count_;
    const PipelineStreamContext *stream_ctx_opt_; AqeRuntimeDriver *aqe_driver_opt_;
    uint32_t last_stream_slot_; std::vector<DeviceTable> morsels_;
    AqePartitionModeDecision aqe_decision_; bool aqe_breaker_triggered_ = false;
};

} // namespace window_sort_setop_detail

class GpuSortTopNSink final : public window_sort_setop_detail::GpuMorselSinkBase {
    SortTopNDispatchKind active_dispatch_ = SortTopNDispatchKind::StandardSort;
public:
    using GpuMorselSinkBase::GpuMorselSinkBase;
    static SortTopNOperatorDescriptor Describe(const ExecNode &node);
    PipelineBreakerKind AqeBreakerKind() const override { return PipelineBreakerKind::SortOrTopN; }
    bool ApplyAqeReplan(const AqeReplanOutcome &outcome) override;
    AqePartitionModeDecision SelectNextMode(const DeviceTable &in, uint64_t eff, uint64_t lim, uint64_t off, bool has_vc, uint64_t hr, AqeRuntimeDriver *aqe_opt = nullptr);
    DeviceTable FinalizeToTable();
    void Finalize(DeviceId dev, TenzzaStream stream, PipelineBufferRegistry &reg) override;
    DeviceTable ExecuteOnTable(DeviceTable in);
    DeviceTable Execute(const PipelineNodeExecCallback *ccb = nullptr);
    static DeviceTable ExecuteSortOrTopNOnTable(ExecRuntimeState &s, const ExecNode &n, DeviceTable in, const PhysicalNodePlan *p = nullptr);
    static DeviceTable ExecuteSortOrTopN(ExecRuntimeState &s, const ExecNode &n, const PipelineNodeExecCallback *ccb = nullptr, const PhysicalNodePlan *p = nullptr);
};

class GpuLimitOp {
public:
    static LimitOperatorDescriptor Describe(const ExecNode &node);
    static DeviceTable ExecuteLimit(ExecRuntimeState &s, const ExecNode &n, const PipelineNodeExecCallback *ccb = nullptr, const PhysicalNodePlan *p = nullptr);
};

class GpuDistinctSink final : public window_sort_setop_detail::GpuMorselSinkBase {
    DistinctDispatchKind active_dispatch_ = DistinctDispatchKind::StandardDistinct;
    bool aqe_force_partitioned_ = false;
public:
    using GpuMorselSinkBase::GpuMorselSinkBase;
    static DistinctOperatorDescriptor Describe(const ExecNode &node);
    PipelineBreakerKind AqeBreakerKind() const override { return PipelineBreakerKind::HashAggregate; }
    bool ApplyAqeReplan(const AqeReplanOutcome &outcome) override;
    int32_t SelectNextMode(const DeviceTable &ktbl, uint64_t eff, AqeRuntimeDriver *aqe_opt = nullptr);
    void Finalize(DeviceId dev, TenzzaStream stream, PipelineBufferRegistry &reg) override;
    DeviceTable ExecuteOnTable(DeviceTable in);
    DeviceTable Execute(const PipelineNodeExecCallback *ccb = nullptr);
    static DeviceTable ExecuteDistinctOnTable(ExecRuntimeState &s, const ExecNode &n, DeviceTable in, const PhysicalNodePlan *p = nullptr);
    static DeviceTable ExecuteDistinct(ExecRuntimeState &s, const ExecNode &n, const PipelineNodeExecCallback *ccb = nullptr, const PhysicalNodePlan *p = nullptr);
};

class GpuWindowSink final : public window_sort_setop_detail::GpuMorselSinkBase {
    WindowDispatchKind active_dispatch_ = WindowDispatchKind::StandardWindow;
public:
    using GpuMorselSinkBase::GpuMorselSinkBase;
    static WindowOperatorDescriptor Describe(const ExecNode &node);
    PipelineBreakerKind AqeBreakerKind() const override { return PipelineBreakerKind::WindowPartition; }
    bool ApplyAqeReplan(const AqeReplanOutcome &outcome) override;
    AqePartitionModeDecision SelectNextMode(const DeviceTable &in, uint64_t sc, uint64_t hb, bool retry, bool spill, uint64_t hr, AqeRuntimeDriver *aqe_opt = nullptr);
    void Finalize(DeviceId dev, TenzzaStream stream, PipelineBufferRegistry &reg) override;
    DeviceTable ExecuteOnTable(DeviceTable &in);
    DeviceTable Execute(const PipelineNodeExecCallback *ccb = nullptr);
    static DeviceTable ExecuteWindow(ExecRuntimeState &s, const ExecNode &n, const PipelineNodeExecCallback *ccb = nullptr, const PhysicalNodePlan *p = nullptr);
};

class GpuSetOpSink final : public window_sort_setop_detail::GpuMorselSinkBase {
    SetOpDispatchKind active_dispatch_ = SetOpDispatchKind::StandardSetOp;
public:
    using GpuMorselSinkBase::GpuMorselSinkBase;
    static SetOpOperatorDescriptor Describe(const ExecNode &node);
    PipelineBreakerKind AqeBreakerKind() const override { return PipelineBreakerKind::SetOpMaterialize; }
    bool ApplyAqeReplan(const AqeReplanOutcome &outcome) override;
    AqePartitionModeDecision SelectNextMode(const DeviceTable &lhs, const DeviceTable &rhs, uint64_t sc, uint64_t hr, AqeRuntimeDriver *aqe_opt = nullptr);
    void Finalize(DeviceId dev, TenzzaStream stream, PipelineBufferRegistry &reg) override;
    DeviceTable Execute(const PipelineNodeExecCallback *ccb = nullptr);
    static DeviceTable ExecuteSetOp(ExecRuntimeState &s, const ExecNode &n, const PipelineNodeExecCallback *ccb = nullptr, const PhysicalNodePlan *p = nullptr);
};

} // namespace tenzza
} // namespace duckdb
