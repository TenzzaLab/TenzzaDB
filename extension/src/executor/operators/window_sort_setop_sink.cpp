// SPDX-License-Identifier: Apache-2.0 AND LicenseRef-MITNAR-1.0
// Partition mask changes are licensed under LicenseRef-MITNAR-1.0.
// Original code: Apache-2.0. Relational key and representative changes: MITNAR-1.0, TenzzaLab 2026.
// 3-Facet GPU Sort/TopN, Limit, Distinct, Window, and SetOp Sinks with Single
// `switch (<op>_dispatch)` and `IAqeAdaptable`.
// Strict -std=c++11; ZERO optimizer/ includes; ZERO stream-0 syncs; ZERO TLS;
// ZERO mutable statics; ZERO static estimates (SC-19b); ZERO Try* defs (SC-19a).

#include "executor/operators/window_sort_setop_sink.hpp"

#include "abi/nested_column_bridge.hpp"
#include "executor/chunked_varchar_ops.hpp"
#include "executor/composite_keys.hpp"
#include "executor/dag_cte_cache.hpp"
#include "executor/dict_propagation.hpp"
#include "abi/explain_analyze.hpp"
#include "executor/fragment_executor.hpp"
#include "executor/gpu_micro_ops.hpp"
#include "executor/operators/agg_sink.hpp"
#include "executor/operators/join_sink_probe.hpp"
#include "executor/operators/scan_source.hpp"
#include "executor/ops_agg_ext.hpp"
#include "executor/ops_agg_partitioned_distinct.hpp"
#include "executor/ops_join_sip.hpp"
#include "executor/ops_relational_ext.hpp"
#include "executor/ops_scan_limit.hpp"
#include "executor/ops_window_ext.hpp"
#include "executor/ops_window_partitioned.hpp"
#include "plan/memory_bounded_policy.hpp"
#include "planner/expr_ast_analysis.hpp"
#include "planner/fragment_tpch_ops.hpp"
#include "planner/gpu_cost_model.hpp"
#include "planner/group_cap_plan.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/exception/conversion_exception.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"

#include <algorithm>
#include <cstring>
#include <limits>

namespace duckdb {
namespace tenzza {

using namespace ops_detail;
using namespace window_sort_setop_detail;

namespace window_sort_setop_detail {

DeviceTable GatherProjectedTable(const DeviceTable &in, const int32_t *gids, uint64_t cnt, const vector<idx_t> &pm,
                                 const vector<ColumnBinding> &ob, int32_t dev) {
    DeviceTable out = GatherTableProjected(in, pm, nullptr, gids, cnt, false, dev, cnt <= 4096ULL);
    out.bindings = ob;
    return out;
}

uint64_t SelectNonZeroRowIds(ExecRuntimeState &state, DeviceColumn &pred, uint64_t rows, DeviceBuffer &d_ids, const char *tag) {
    if (pred.IsStoreRef()) EnsureFlatOnGpu(pred, state.device_id);
    if (pred.dtype != TENZZA_DTYPE_BOOL) pred = CastColumnOnGpu(state, pred, LogicalType::BOOLEAN);
    d_ids.Allocate(std::max<uint64_t>(1ULL, rows) * sizeof(uint32_t), state.device_id); uint64_t cnt = 0ULL;
    CheckPrimStatus(GetPrimitivesApi().select_nonzero(pred.data.As<uint8_t>(), pred.has_nulls ? pred.valid_bits.As<uint64_t>() : nullptr, rows, d_ids.As<uint32_t>(), &cnt, state.device_id), tag);
    state.RecordKernelLaunch(1ULL); return cnt;
}

DeviceColumn MuxColumnsOnBoolOnGpu(ExecRuntimeState &state, const DeviceColumn &cond, const DeviceColumn &tc,
                                   const DeviceColumn &fc, const LogicalType &ot) {
    return tc.IsNativeNested() ? MuxNativeNestedColumnsOnGpu(cond, tc, fc, state.device_id) : gpu_micro::EvalSelectOp(state, cond, tc, fc, ot);
}

void GpuMorselSinkBase::ConsumeMorsel(DeviceId device_id, TenzzaStream, uint32_t slot, GpuMorsel &&m) {
    last_stream_slot_ = slot;
    morsels_.push_back(ConvertMorselToDeviceTable(std::move(m), device_id, &node_.output_bindings));
}
DeviceTable GpuMorselSinkBase::DrainMorselsToTable() {
    if (morsels_.empty()) return MakeEmptyTableFromSchema(node_.output_types, node_.output_bindings, state_.device_id);
    if (morsels_.size() == 1u) { DeviceTable t = std::move(morsels_[0]); morsels_.clear(); return t; }
    vector<LogicalType> ts; for (size_t c = 0u; c < morsels_[0].columns.size(); ++c) ts.push_back(morsels_[0].columns[c].logical_type);
    DeviceTable cat = ConcatDeviceTablesOnGpu(state_, morsels_, ts, morsels_[0].bindings); morsels_.clear(); return cat;
}
void GpuMorselSinkBase::PublishIfNeeded(DeviceId dev, DeviceTable &&out, PipelineBufferRegistry &reg) {
    if (!consumer_ref_count_) return;
    std::vector<StreamScopedDeviceBuf> eb; reg.Publish(buffer_id_, std::move(out), std::move(eb), consumer_ref_count_, dev, last_stream_slot_, 0ULL, stream_ctx_opt_);
}
static uint64_t MeasureTableApproxBytesWss(const DeviceTable &in) {
    uint64_t total = 0ULL;
    for (size_t c = 0u; c < in.columns.size(); ++c) {
        total = SaturatingAddU64(total, in.columns[c].data.SizeBytes());
        total = SaturatingAddU64(total, in.columns[c].offsets.SizeBytes());
        total = SaturatingAddU64(total, in.columns[c].lengths.SizeBytes());
    }
    return total;
}
static uint64_t ObserveEffectiveRowsWss(ExecRuntimeState &state, const DeviceTable &in) {
    if (!in.has_filter_bitmask) return in.row_count;
    if (in.has_filter_surviving_count && in.filter_surviving_count <= in.row_count) return in.filter_surviving_count;
    uint64_t cnt = 0ULL;
    if (in.row_count >= 65536ULL && !in.filter_bitmask.Empty() && CountBitmaskSetBitsOnGpu(state, in.filter_bitmask, in.row_count, cnt)) return std::min<uint64_t>(cnt, in.row_count);
    return in.row_count;
}
static AqeBreakerObservation MakeMeasuredBreakerObsWss(const ExecNode &node, const PhysicalNodePlan &plan, uint64_t rows, uint64_t bytes, uint64_t hr) {
    AqeBreakerObservation obs; obs.base.actual_rows = rows; obs.base.actual_bytes = bytes;
    obs.base.live_vram_headroom_bytes = hr; obs.live_free_vram_bytes = hr;
    obs.is_measured_actual = true; obs.current_morsel_rows = plan.initial_morsel_rows; obs.current_agg_strategy = plan.agg_strategy;
    if (node.est_stats.populated) { obs.table_hash = node.est_stats.source_table_hash; obs.committed_epoch = node.est_stats.source_committed_epoch; obs.stage_fingerprint = node.est_stats.stage_fingerprint; }
    return obs;
}
AqeBreakerObservation GpuMorselSinkBase::ObserveRuntime(const DeviceTable &in, uint64_t hr) const {
    return MakeMeasuredBreakerObsWss(node_, phys_plan_, ObserveEffectiveRowsWss(state_, in), MeasureTableApproxBytesWss(in), hr);
}
AqeBreakerObservation GpuMorselSinkBase::ObserveRuntimePair(const DeviceTable &l, const DeviceTable &r, uint64_t hr) const {
    return MakeMeasuredBreakerObsWss(node_, phys_plan_, SaturatingAddU64(l.row_count, r.row_count),
                                     SaturatingAddU64(MeasureTableApproxBytesWss(l), MeasureTableApproxBytesWss(r)), hr);
}
bool GpuMorselSinkBase::EvalAqeBreaker(const AqeBreakerObservation &obs, AqeRuntimeDriver *aqe_opt) {
    aqe_breaker_triggered_ = false;
    AqeRuntimeDriver *drv = aqe_opt ? aqe_opt : aqe_driver_opt_;
    if (!drv) return false;
    PipelineBreaker brk; brk.kind = AqeBreakerKind(); brk.producer_stage_id = phys_plan_.pipeline_stage_id;
    AqeReplanOutcome out;
    if (drv->EvaluateBreakerReplan(brk, phys_plan_.aqe_fallback, obs, out)) {
        const bool applied = ApplyAqeReplan(out);
        aqe_breaker_triggered_ = applied || !out.triggers.empty();
        return applied;
    }
    return false;
}

} // namespace window_sort_setop_detail

namespace {

const ExecNode *PeelUnaryProjFilter(const ExecNode *n) {
    for (size_t d = 0u; n && (n->kind == ExecNodeKind::PROJECTION || n->kind == ExecNodeKind::FILTER) && d < 6u; ++d)
        n = (n->children.size() == 1u) ? n->children[0].get() : nullptr;
    return n;
}
SortTopNDispatchKind ResolveSortDispatch(const ExecRuntimeState &s, const ExecNode &n, const PhysicalNodePlan &p) {
    if (s.forced_variant == "sort.v2_multi_key_gpu") return SortTopNDispatchKind::StandardSort;
    if (s.forced_variant == "sort.v2_topn_gpu" || s.forced_variant == "sort.radix_topn")
        return (n.kind == ExecNodeKind::TOP_N) ? SortTopNDispatchKind::RadixTopK : SortTopNDispatchKind::StandardSort;
    if (n.kind == ExecNodeKind::ORDER_BY) return SortTopNDispatchKind::StandardSort;
    if (p.cost_selected) return (IsWssTier1Base(s, &p) && p.sort_dispatch == SortTopNDispatchKind::FusedExprSortTopN) ? SortTopNDispatchKind::RadixTopK : p.sort_dispatch;
    return (n.kind == ExecNodeKind::TOP_N) ? SortTopNDispatchKind::RadixTopK : SortTopNDispatchKind::StandardSort;
}
DistinctDispatchKind ResolveDistinctDispatch(const ExecNode &n, const PhysicalNodePlan &p) {
    return p.cost_selected ? p.distinct_dispatch : (!n.orders.empty() ? DistinctDispatchKind::OrderedDistinctOn : DistinctDispatchKind::StandardDistinct);
}
WindowDispatchKind ResolveWindowDispatch(const ExecRuntimeState &s, const ExecNode &n, const PhysicalNodePlan &p) {
    if (n.kind == ExecNodeKind::FILTER) return WindowDispatchKind::QualifyTopK;
    if (!p.cost_selected || p.window_dispatch == WindowDispatchKind::QualifyTopK) return WindowDispatchKind::StandardWindow;
    if (IsWssTier1Base(s, &p) && p.window_dispatch == WindowDispatchKind::HashFastWindow) return WindowDispatchKind::StandardWindow;
    return p.window_dispatch;
}
SetOpDispatchKind ResolveSetOpDispatch(const ExecRuntimeState &s, const PhysicalNodePlan &p, TenzzaSetOpKind k) {
    (void)s;
    if (k == TENZZA_SETOP_UNION_ALL) return SetOpDispatchKind::UnionAllIndexedPreserve;
    if (!p.cost_selected || p.setop_dispatch == SetOpDispatchKind::UnionAllIndexedPreserve ||
        p.setop_dispatch == SetOpDispatchKind::ZeroUnpackVNativeSetOp) return SetOpDispatchKind::StandardSetOp;
    return p.setop_dispatch;
}
bool ShouldUseTopKModeAqe(ExecRuntimeState &state, const ExecNode &node, const PhysicalNodePlan &plan,
                          uint64_t eff, uint64_t lim, uint64_t off) {
    if (node.kind != ExecNodeKind::TOP_N || state.forced_variant == "sort.v2_multi_key_gpu") return false;
    if (state.forced_variant == "sort.v2_topn_gpu") return true;
    const uint64_t tk = SaturatingAddU64(off, lim);
    if (IsWssTier1Base(state, &plan)) return tk <= 65536ULL;
    if (eff <= 4096ULL) return false;
    return tk > 0ULL && tk < eff && tk <= std::min<uint64_t>(65536ULL, eff / 4ULL);
}

int32_t SelectDistinctVariantMeasured(ExecRuntimeState &state, const PhysicalNodePlan &plan, const DeviceTable &ktbl, uint64_t eff, bool force_part) {
    int32_t fh = TENZZA_AGG_VARIANT_AUTO;
    if (!state.forced_variant.empty()) return ParseForcedAggVariant(state.forced_variant, fh) ? fh : TENZZA_AGG_VARIANT_AUTO;
    const bool t1 = IsWssTier1Base(state, &plan); bool any_vc = false; uint64_t bpr = 24ULL;
    for (size_t c = 0u; c < ktbl.columns.size(); ++c) {
        const DeviceColumn &col = ktbl.columns[c];
        if (col.dtype == TENZZA_DTYPE_VARCHAR) { any_vc = true; bpr += ((col.IsFlat() && col.row_count && col.byte_count) ? std::max<uint64_t>(16ULL, col.byte_count / col.row_count) : 64ULL) + 16ULL; }
        else bpr += (col.dtype == TENZZA_DTYPE_I128) ? 16ULL : 8ULL;
    }
    const uint64_t live_hr = QueryLiveArbitratorHeadroomBytes(state.device_id);
    const AqeAggModeDecision agg_dec = AqeRuntimeDriver::SelectAqeAggMode(eff, bpr, live_hr, false, 0ULL, plan.pipeline_stage_id, nullptr);
    const auto hw = QueryGpuHardwareCostProfile(state.device_id);
    const uint64_t hw_b = ((hw.total_vram_bytes > 0ULL) ? hw.total_vram_bytes : (4ULL << 30)) / 4ULL;
    const bool hr_known = (live_hr != plan::MemoryBoundedPolicy::kHeadroomUnknown);
    const uint64_t budget = hr_known ? ((live_hr == 0ULL) ? 0ULL : std::min<uint64_t>(hw_b, live_hr / 2ULL)) : std::max<uint64_t>(256ULL << 20, hw_b);
    const uint64_t est = SaturatingMulU64(SaturatingMulU64(eff, bpr), 2ULL);
    if (!force_part && !agg_dec.use_radix_partition && !any_vc && eff <= 16000000ULL && est <= budget) return TENZZA_AGG_VARIANT_AUTO;
    if (force_part || agg_dec.use_radix_partition || (hr_known && live_hr == 0ULL) || est > budget || (any_vc && eff > 16000000ULL))
        return (!t1 && !any_vc && ktbl.columns.size() <= 4u) ? TENZZA_AGG_VARIANT_L2_RADIX : TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED;
    return TENZZA_AGG_VARIANT_AUTO;
}
inline void EmitDistinctVariantAqeTrigger(ExecRuntimeState &state, const PhysicalNodePlan &plan, int32_t h, uint64_t eff, bool emit_aqe) {
    if (emit_aqe && h != TENZZA_AGG_VARIANT_AUTO && state.forced_variant.empty())
        EmitWssAqeTrigger(state.profiler, plan.pipeline_stage_id, "LiveVramHeadroom", "StandardDistinct",
                          (h == TENZZA_AGG_VARIANT_L2_RADIX) ? "L2RadixDistinct" : "A5RadixPartitionedDistinct", eff, "AqeReason::LiveVramHeadroom (distinct_radix_partition)");
}
void RunDistinctAggWithAqeFallback(ExecRuntimeState &state, const PhysicalNodePlan &plan, DeviceTable &ktbl, const std::vector<TenzzaAggKeySpec> &ks,
                                   const std::vector<TenzzaAggSpec> &as, const std::vector<LogicalType> &at, const std::vector<TenzzaDType> &ad,
                                   const std::vector<uint64_t> &av, uint64_t eff, int32_t h, bool emit_aqe, DeviceBuffer &dr, std::vector<DeviceColumn> &ok,
                                   std::vector<DeviceColumn> &oa, TenzzaAggResultDesc &rd) {
    bool unsup = false;
    RunGroupedAggWithRetry(state, ktbl, ks, as, at, ad, av, h, false, nullptr, dr, ok, oa, rd, nullptr, nullptr, nullptr,
                           (h != TENZZA_AGG_VARIANT_AUTO && state.forced_variant.empty()) ? &unsup : nullptr);
    if (unsup) RunGroupedAggWithRetry(state, ktbl, ks, as, at, ad, av, TENZZA_AGG_VARIANT_AUTO, false, nullptr, dr, ok, oa, rd);
    else EmitDistinctVariantAqeTrigger(state, plan, h, eff, emit_aqe);
}

void EvalSortKeysIntoTable(ExecRuntimeState &state, const ExecNode &node, const DeviceTable &in, DeviceTable &ktbl, std::vector<TenzzaSortKeySpec> &ksp, size_t bk = 0u, size_t ek = std::numeric_limits<size_t>::max()) {
    ScopedActivePlanGuard kp_guard(state, nullptr);
    if (!bk) { ktbl = DeviceTable(); ktbl.row_count = in.row_count; ktbl.device_id = state.device_id; ksp.clear(); }
    const size_t end = std::min<size_t>(ek, node.orders.size());
    for (size_t i = bk; i < end; ++i) {
        CheckNonBinaryCollationOrThrow(*node.orders[i].expression);
        TenzzaSortKeySpec ks{}; ks.col_idx = static_cast<uint32_t>(ktbl.columns.size()); ks.order_flags = gpu_micro::EncodeOrderFlags(node.orders[i].type, node.orders[i].null_order);
        DeviceColumn kc = EvaluateExprOnGpu(state, in, *node.orders[i].expression, ExprLoweringSite::PROJECTION);
        if (kc.logical_type.id() == LogicalTypeId::INTERVAL || kc.logical_type.id() == LogicalTypeId::TIME_TZ) kc = MakeTemporalComparisonKey(state, kc);
        ktbl.columns.push_back(std::move(kc)); ksp.push_back(ks);
    }
}

DeviceTable FinishSortGatherOutput(ExecRuntimeState &state, const ExecNode &node, const DeviceTable &in, const DeviceBuffer &d_ids,
                                   uint64_t ocnt, bool is_topn, bool use_topn, uint64_t off, uint64_t lim) {
    state.RecordVariant(use_topn ? "sort.v2_topn_gpu" : "sort.v2_multi_key_gpu", use_topn ? "sort_v2_topn" : "sort_multi_key");
    state.RecordKernelLaunch(1ULL);
    const uint64_t goff = (is_topn && !use_topn) ? off : 0ULL;
    if (!ocnt || goff >= ocnt) return MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id);
    const uint64_t gcnt = (is_topn && !use_topn) ? std::min<uint64_t>(lim, ocnt - goff) : ocnt;
    if (!gcnt) return MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id);
    DeviceTable out = GatherTableProjected(in, node.projection_map, (goff == 0ULL && !d_ids.Empty()) ? &d_ids : nullptr,
                                           d_ids.As<int32_t>() + goff, gcnt, false, state.device_id, gcnt <= 4096ULL);
    out.bindings = node.output_bindings;
    return out;
}

bool ExecuteLimitOverOrderBy(ExecRuntimeState &state, const ExecNode &ln, const PhysicalNodePlan &plan,
                             const PipelineNodeExecCallback *ccb, DeviceTable &out_table) {
    if (ln.kind != ExecNodeKind::LIMIT || !ln.has_limit || ln.limit_val < 0LL || (ln.has_offset && ln.offset_val < 0LL) || ln.children.size() != 1u || !ln.children[0] ||
        (!state.forced_variant.empty() && state.forced_variant != "sort.v2_topn_gpu")) return false;
    std::vector<const ExecNode *> pc; const ExecNode *cur = ln.children[0].get();
    while (cur && cur->kind == ExecNodeKind::PROJECTION && pc.size() < 4u) {
        if (cur->children.size() != 1u || !cur->children[0] || cur->expressions.size() != cur->output_bindings.size()) return false;
        for (size_t i = 0u; i < cur->expressions.size(); ++i) { if (!cur->expressions[i]) return false; CheckNonBinaryCollationOrThrow(*cur->expressions[i]); if (!ast_analysis::IsNonThrowingExpr(*cur->expressions[i])) return false; }
        pc.push_back(cur); cur = cur->children[0].get();
    }
    if (!cur || cur->kind != ExecNodeKind::ORDER_BY || cur->orders.empty() || cur->children.size() != 1u || !cur->children[0]) return false;
    ExecNode sy; sy.kind = ExecNodeKind::TOP_N; sy.original_type = LogicalOperatorType::LOGICAL_TOP_N; sy.output_bindings = cur->output_bindings; sy.output_types = cur->output_types;
    sy.projection_map = cur->projection_map; sy.children = cur->children; sy.has_limit = true; sy.limit_val = ln.limit_val;
    sy.has_offset = ln.has_offset; sy.offset_val = ln.has_offset ? ln.offset_val : 0LL; sy.phys_plan.execution_tier = EffectiveWssTier(state, &plan);
    for (size_t i = 0u; i < cur->orders.size(); ++i) { if (!cur->orders[i].expression) return false; ExecOrderSpec os; os.type = cur->orders[i].type; os.null_order = cur->orders[i].null_order; os.expression = cur->orders[i].expression->Copy(); sy.orders.push_back(std::move(os)); }
    DeviceTable sg = GpuSortTopNSink::ExecuteSortOrTopN(state, sy, ccb);
    for (size_t p = pc.size(); p > 0u; --p) {
        if (!sg.row_count) sg = MakeEmptyTableFromSchema(pc[p - 1u]->output_types, pc[p - 1u]->output_bindings, state.device_id);
        else { EnsureHostTableUploadedToGpu(state, sg); sg = ExecuteWssProjWithInput(state, *pc[p - 1u], std::move(sg)); }
    }
    sg.bindings = ln.output_bindings; out_table = std::move(sg); return true;
}

struct ScopedGroupCapStatsGuard {
    ExecRuntimeState &st; std::vector<std::string> ev; std::string pv, pf; GpuProfileCollector *pr; bool active;
    explicit ScopedGroupCapStatsGuard(ExecRuntimeState &s, bool mute_prof = true) : st(s), ev(s.stats.executed_variants), pv(s.stats.primary_variant), pf(s.stats.primary_operator_family), pr(s.profiler), active(true) { if (mute_prof) st.profiler = nullptr; }
    ~ScopedGroupCapStatsGuard() noexcept { if (active) { st.stats.executed_variants = std::move(ev); st.stats.primary_variant = std::move(pv); st.stats.primary_operator_family = std::move(pf); } st.profiler = pr; }
    ScopedGroupCapStatsGuard(const ScopedGroupCapStatsGuard &) = delete; ScopedGroupCapStatsGuard &operator=(const ScopedGroupCapStatsGuard &) = delete;
};

bool ExecuteGroupCapLimit(ExecRuntimeState &state, const ExecNode &node, const PipelineNodeExecCallback *ccb, DeviceTable &out_table) {
    GroupCapPlan plan;
    if (!state.forced_variant.empty() || !AnalyzeGroupCapLimitPlan(node, plan)) return false;
    const bool has_dag = (state.dag_cte_cache != nullptr && state.dag_cte_cache->Summary().shared_groups > 0u);
    auto is_shared = [&](const ExecNode &n) { return has_dag && state.dag_cte_cache->FindBinding(n) != nullptr; };
    if (is_shared(*plan.target)) return false; else for (size_t i = 0u; i < plan.peeled_projs.size(); ++i) if (is_shared(*plan.peeled_projs[i])) return false;
    const ExecNode &child_node = *plan.target->children[0]; const DeviceId dev = static_cast<DeviceId>(state.device_id);
    const ExecNode seed_node = BuildGroupCapSeedDistinctNode(*plan.target, false), merge_node = BuildGroupCapSeedDistinctNode(*plan.target, true);
    ScopedGroupCapStatsGuard outer_guard(state, false);
    auto finish_out = [&](DeviceTable &&res, bool rec_empty = false) -> bool {
        if (res.row_count) { EnsureHostTableUploadedToGpu(state, res); ScopedStoreRefPinGuard pin(res, nullptr); res = SliceTable(res, plan.offset_val, plan.limit_val, state.device_id); }
        else if (rec_empty) { if (state.profiler) state.profiler->RecordNodeAttribution(*plan.target); RecordEmptyGroupedAggVariant(state, nullptr); }
        if (!res.row_count) { out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id); outer_guard.active = false; return true; }
        res.bindings = plan.target->output_bindings; for (size_t p = plan.peeled_projs.size(); p > 0u; --p) res = ExecuteWssProjWithInput(state, *plan.peeled_projs[p - 1u], std::move(res));
        res.bindings = node.output_bindings; out_table = std::move(res); outer_guard.active = false; return true;
    };
    auto run_agg = [&](DeviceTable &&inp) -> DeviceTable { if (state.profiler) state.profiler->RecordNodeAttribution(*plan.target); ScopedActivePlanGuard rp(state, nullptr); return ExecuteAggregateNodeImpl(state, *plan.target, nullptr, nullptr, &inp); };
    auto finish_parts = [&](std::vector<DeviceTable> &pts) -> bool {
        if (pts.empty()) return finish_out(DeviceTable(), true);
        DeviceTable comb = (pts.size() == 1u) ? std::move(pts[0]) : ConcatDeviceTablesOnGpu(state, pts, child_node.output_types, child_node.output_bindings);
        pts.clear(); return finish_out(run_agg(std::move(comb)));
    };
    auto accum_seeds = [&](DeviceTable &seeds, DeviceTable &&wt) {
        if (!wt.row_count) return;
        EnsureHostTableUploadedToGpu(state, wt); DeviceTable ck; { ScopedActivePlanGuard rp(state, nullptr); ck = ExecuteAggregateNodeImpl(state, seed_node, nullptr, nullptr, &wt); }
        if (!ck.row_count) return; else EnsureHostTableUploadedToGpu(state, ck);
        if (!seeds.row_count) seeds = std::move(ck); else { std::vector<DeviceTable> pts; pts.push_back(std::move(seeds)); pts.push_back(std::move(ck)); DeviceTable cat = ConcatDeviceTablesOnGpu(state, pts, seed_node.output_types, seed_node.output_bindings); ScopedActivePlanGuard rp(state, nullptr); seeds = ExecuteAggregateNodeImpl(state, merge_node, nullptr, nullptr, &cat); EnsureHostTableUploadedToGpu(state, seeds); }
        if (seeds.row_count > plan.cap) { seeds = SliceTable(seeds, 0ULL, plan.cap, state.device_id); seeds.bindings = seed_node.output_bindings; }
    };
    auto probe_semi = [&](const ExecNode *fn, const ExecNode &sn, const DeviceTable &pr, const DeviceTable &sd) -> DeviceTable {
        auto rj = [&](const ExecNode &jn, const DeviceTable &p) -> DeviceTable { ScopedGroupCapStatsGuard sg(state); ScopedActivePlanGuard rp(state, nullptr); join_sink_detail::JoinExecOptions jo; jo.rewrite_depth = 1; return GpuJoinProbeOp::ExecuteJoinOnTables(state, jn, p, sd, jo); };
        if (!fn) return rj(sn, pr);
        DeviceTable pre = rj(*fn, pr); const uint64_t pn = ObserveEffectiveRowsWss(state, pre);
        if (pn && pre.has_filter_bitmask && SaturatingMulU64(pn, 8ULL) <= pre.row_count && pn <= 1048576ULL) EnsureCompactedOnGpu(pre, state.device_id);
        return pn ? rj(sn, pre) : std::move(pre);
    };
    auto prep_seeds = [&](DeviceTable &seeds) { EnsureHostTableUploadedToGpu(state, seeds); EnsureCompactedOnGpu(seeds, state.device_id); EnsureTableFlatOnGpu(seeds, state.device_id); seeds.bindings = seed_node.output_bindings; };

    std::vector<const ExecNode *> ops_bu; const ExecNode *leaf = nullptr; bool linear_stream = false; AqeScanModeDecision scan_dec;
    if (scan_source_detail::UnwindLinearScanFilterProjChain(child_node, ops_bu, leaf) && leaf && leaf->kind == ExecNodeKind::SEQ_SCAN) {
        bool ok_s = !is_shared(*leaf) && !(plan.zero_agg_mode && GroupCapLinearChainMayThrow(*leaf, ops_bu));
        for (size_t i = 0u; ok_s && i < ops_bu.size(); ++i) ok_s = !is_shared(*ops_bu[i]);
        if (ok_s) { bool st_ok = false; scan_dec = scan_source_detail::SelectScanMorselMode(state, *leaf, &leaf->phys_plan, false, (!ops_bu.empty() && ops_bu[0]->kind == ExecNodeKind::FILTER) ? ops_bu[0] : nullptr, &st_ok); linear_stream = (scan_dec.mode == AqeScanMorselChoice::StreamingRowGroup); }
    }
    if (linear_stream) {
        GpuScanSource source(state, *leaf, nullptr, &leaf->phys_plan, true, &scan_dec); const uint64_t cmr = scan_dec.morsel_rows ? scan_dec.morsel_rows : 262144ULL;
        auto pull_m = [&](DeviceTable &m) -> bool {
            for (bool sr = false; source.NextDeviceTableMorsel(dev, nullptr, 0u, cmr, m, sr);) {
                CheckQueryCancelled(state.exec_ctx.client);
                if (m.row_count && !ops_bu.empty()) { ScopedStoreRefPinGuard pin(m, nullptr); m = scan_source_detail::ApplyLinearUnaryOpsOnMorsel(state, ops_bu, std::move(m), false); }
                if (ObserveEffectiveRowsWss(state, m)) { EnsureHostTableUploadedToGpu(state, m); return true; }
            }
            return false;
        };
        if (plan.zero_agg_mode) { try { if (state.profiler) state.profiler->RecordNodeAttribution(*plan.target); DeviceTable seeds, m; while (seeds.row_count < plan.cap && pull_m(m)) accum_seeds(seeds, std::move(m)); return finish_out(std::move(seeds), !seeds.row_count); } catch (const FlatVarcharOverflowException &) { return false; } }
        std::vector<DeviceTable> p1_ms, mparts; DeviceTable seeds, m; uint64_t p1_rows = 0ULL, max_mr = 4194304ULL, accum = 0ULL; bool p1_hit = false;
        const uint64_t lhr = QueryLiveArbitratorHeadroomBytes(state.device_id), ehr = (lhr == plan::MemoryBoundedPolicy::kHeadroomUnknown) ? (2ULL << 30) : lhr;
        std::unique_ptr<GpuAggSink> rs;
        auto start_rolling = [&](std::vector<DeviceTable> &buf) -> bool { rs.reset(new GpuAggSink(state, *plan.target, plan.target->phys_plan, dev, nullptr, nullptr, state.aqe_driver, 0)); if (!rs->CanDecomposeRollingMerge()) return false; for (size_t i = 0u; i < buf.size(); ++i) rs->ConsumeDeviceTableMorsel(dev, nullptr, 0u, std::move(buf[i]), false); buf.clear(); return true; };
        auto finish_rs = [&]() { if (state.profiler) state.profiler->RecordNodeAttribution(*plan.target); return finish_out(rs->FinalizeTable(dev, nullptr, nullptr, 0u, 0u)); };
        try {
            while (seeds.row_count < plan.cap && pull_m(m)) {
                if (p1_ms.empty()) max_mr = std::min<uint64_t>(4194304ULL, ehr / std::max<uint64_t>(64ULL, SaturatingMulU64(4ULL, std::max<uint64_t>(8ULL, EstimateObservedRowBytes(m)))));
                { ScopedGroupCapStatsGuard sg(state); accum_seeds(seeds, ShareTable(m)); }
                p1_rows = SaturatingAddU64(p1_rows, ObserveEffectiveRowsWss(state, m)); p1_ms.push_back(std::move(m));
                if (seeds.row_count < plan.cap && p1_rows > std::min<uint64_t>(max_mr, 2097152ULL)) { p1_hit = true; break; }
            }
            if (seeds.row_count < plan.cap) {
                seeds = DeviceTable(); if (p1_ms.empty()) return finish_out(DeviceTable(), true);
                if (!start_rolling(p1_ms)) return p1_hit ? false : finish_parts(p1_ms);
                while (p1_hit && pull_m(m)) rs->ConsumeDeviceTableMorsel(dev, nullptr, 0u, std::move(m), false);
                return finish_rs();
            }
            prep_seeds(seeds); const ExecNode semi_node = BuildGroupCapSemiJoinNode(*plan.target, child_node, seed_node, false), fsemi = plan.has_mixed_fixed_varchar_keys ? BuildGroupCapSemiJoinNode(*plan.target, child_node, seed_node, true) : ExecNode();
            for (size_t p1_idx = 0u; (p1_idx < p1_ms.size()) ? (m = std::move(p1_ms[p1_idx++]), true) : pull_m(m);) {
                DeviceTable mt = probe_semi(plan.has_mixed_fixed_varchar_keys ? &fsemi : nullptr, semi_node, m, seeds); m = DeviceTable(); const uint64_t mn = ObserveEffectiveRowsWss(state, mt); if (!mn) continue;
                if (rs) { if (mt.has_filter_bitmask && SaturatingMulU64(mn, 8ULL) <= mt.row_count && mn <= 1048576ULL) EnsureCompactedOnGpu(mt, state.device_id); rs->ConsumeDeviceTableMorsel(dev, nullptr, 0u, std::move(mt), false); continue; }
                EnsureCompactedOnGpu(mt, state.device_id); accum = SaturatingAddU64(accum, mt.row_count); mparts.push_back(std::move(mt));
                if (accum > max_mr && !start_rolling(mparts)) return false;
            }
        } catch (const FlatVarcharOverflowException &) { return false; }
        seeds = DeviceTable(); p1_ms.clear(); return rs ? finish_rs() : finish_parts(mparts);
    }
    DeviceTable child, seeds, matched;
    try { child = ExecuteWssChildNode(state, child_node, ccb); } catch (const FlatVarcharOverflowException &) { return false; }
    EnsureHostTableUploadedToGpu(state, child); ScopedStoreRefPinGuard child_pin(child, nullptr);
    uint64_t total_rows = ObserveEffectiveRowsWss(state, child);
    if (!plan.zero_agg_mode && total_rows <= 262144ULL) return finish_out(run_agg(std::move(child)));
    if (child.has_filter_bitmask && child.filter_surviving_row_ids.Empty() && child.row_count && !(child.has_filter_surviving_count && !child.filter_surviving_count) && GetPrimitivesApi().library_loaded && GetPrimitivesApi().select_nonzero) {
        DeviceBuffer d_ids(((child.has_filter_surviving_count && child.filter_surviving_count <= child.row_count) ? std::max<uint64_t>(1ULL, child.filter_surviving_count) : child.row_count) * sizeof(uint32_t), state.device_id);
        uint64_t surv = 0ULL; CheckPrimStatus(GetPrimitivesApi().select_nonzero(nullptr, child.filter_bitmask.As<uint64_t>(), child.row_count, d_ids.As<uint32_t>(), &surv, state.device_id), "GroupCap:select_nonzero");
        state.RecordKernelLaunch(1ULL); child.filter_surviving_row_ids = std::move(d_ids); child.has_filter_surviving_count = true; child.filter_surviving_count = surv; total_rows = surv;
    }
    if (!total_rows) return finish_out(DeviceTable(), true); else if (!plan.zero_agg_mode && total_rows <= 262144ULL) return finish_out(run_agg(std::move(child)));
    const uint64_t max_scan = plan.zero_agg_mode ? total_rows : (total_rows / 4ULL);
    try {
        if (plan.zero_agg_mode && state.profiler) state.profiler->RecordNodeAttribution(*plan.target);
        { std::unique_ptr<ScopedGroupCapStatsGuard> sg(plan.zero_agg_mode ? nullptr : new ScopedGroupCapStatsGuard(state));
          for (uint64_t cur = 0ULL, win = 65536ULL; cur < max_scan && seeds.row_count < plan.cap; win = std::min<uint64_t>(plan.zero_agg_mode ? 4194304ULL : 1048576ULL, win * 4ULL)) {
              CheckQueryCancelled(state.exec_ctx.client); const uint64_t take = std::min<uint64_t>(win, max_scan - cur);
              accum_seeds(seeds, (!cur && take == total_rows && !child.has_filter_bitmask) ? ShareTable(child) : SliceTable(child, cur, take, state.device_id)); cur += take;
          } }
        if (plan.zero_agg_mode) return finish_out(std::move(seeds));
        if (seeds.row_count < plan.cap) { seeds = DeviceTable(); return finish_out(run_agg(std::move(child))); }
        prep_seeds(seeds); const ExecNode fsemi = plan.has_mixed_fixed_varchar_keys ? BuildGroupCapSemiJoinNode(*plan.target, child_node, seed_node, true) : ExecNode();
        matched = probe_semi(plan.has_mixed_fixed_varchar_keys ? &fsemi : nullptr, BuildGroupCapSemiJoinNode(*plan.target, child_node, seed_node, false), child, seeds);
    } catch (const FlatVarcharOverflowException &) { seeds = DeviceTable(); return plan.zero_agg_mode ? false : finish_out(run_agg(std::move(child))); }
    ScopedStoreRefPinGuard match_pin(matched, nullptr); seeds = DeviceTable(); child = DeviceTable(); const uint64_t out_n = ObserveEffectiveRowsWss(state, matched);
    if (matched.has_filter_bitmask && SaturatingMulU64(out_n, 8ULL) <= matched.row_count && out_n <= 1048576ULL) EnsureCompactedOnGpu(matched, state.device_id);
    return finish_out(run_agg(std::move(matched)));
}

inline bool IsDistinctAggEligibleType(const LogicalType &t) { return t.id() != LogicalTypeId::INTERVAL && !t.IsNested(); }

bool ExecutePlainDistinctAsFusedAgg(ExecRuntimeState &state, const ExecNode &node, const PhysicalNodePlan &plan, DeviceTable &out_table) {
    int32_t fa = TENZZA_AGG_VARIANT_AUTO;
    if (node.children.size() != 1u || !node.children[0] || (!state.forced_variant.empty() && !ParseForcedAggVariant(state.forced_variant, fa))) return false;
    const ExecNode &ch = *node.children[0]; const size_t nout = node.output_bindings.size();
    if (!nout || nout > TENZZA_AGG_MAX_KEYS || node.output_types.size() != nout || ch.output_bindings.size() != nout || ch.output_types.size() != nout) return false;
    for (size_t c = 0u; c < nout; ++c) { if (!IsDistinctAggEligibleType(node.output_types[c]) || node.output_types[c] != ch.output_types[c]) return false; CheckNonBinaryCollationInTypeOrThrow(node.output_types[c]); }
    if (!node.expressions.empty()) {
        if (node.expressions.size() != nout) return false;
        std::vector<uint8_t> cov(nout, 0u); size_t cc = 0u;
        for (size_t i = 0u; i < node.expressions.size(); ++i) {
            if (!node.expressions[i]) return false;
            const Expression &e = *node.expressions[i]; CheckNonBinaryCollationOrThrow(e); size_t sl = 0u;
            if (!ast_analysis::ResolveExprColSlotAst(e, ch.output_bindings, nout, sl) || cov[sl] || e.return_type != ch.output_types[sl]) return false;
            cov[sl] = 1u; ++cc;
        }
        if (cc != nout) return false;
    }
    const bool t1 = IsWssTier1Base(state, &plan);
    ExecNode agg; agg.kind = ExecNodeKind::AGGREGATE; agg.original_type = LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY;
    agg.children.push_back(node.children[0]); agg.output_bindings = node.output_bindings; agg.output_types = node.output_types;
    agg.est_stats = node.est_stats; agg.phys_plan.execution_tier = EffectiveWssTier(state, &plan);
    agg.opt_fusion_boundary = node.opt_fusion_boundary; agg.opt_dict_output_mask = node.opt_dict_output_mask;
    for (size_t c = 0u; c < nout; ++c) agg.groups.push_back(make_uniq<BoundColumnRefExpression>(ch.output_types[c], ch.output_bindings[c]));
    ScopedActivePlanGuard rp(state, nullptr); DeviceTable out;
    if (t1 || !ExecuteFusedExprAggregate(state, agg, nullptr, nullptr, out)) out = ExecuteAggregateNodeImpl(state, agg, nullptr);
    out.bindings = node.output_bindings; out_table = std::move(out); return true;
}

bool HasTemporalOrderKey(const ExecNode &n) {
    for (size_t i = 0u; i < n.orders.size(); ++i)
        if (n.orders[i].expression && (n.orders[i].expression->return_type.id() == LogicalTypeId::INTERVAL || n.orders[i].expression->return_type.id() == LogicalTypeId::TIME_TZ)) return true;
    return false;
}
inline bool IsFixed64TopKDType(TenzzaDType dt) { return dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_BOOL; }
bool ExecuteStageBlockTopKOnTable(ExecRuntimeState &st, const ExecNode &node, const PhysicalNodePlan &plan, const DeviceTable &base,
                                  const std::vector<const Expression *> &oexprs, const ExecNode *pproj, DeviceTable &out_table) {
    if (IsWssTier1Base(st, &plan) || !st.forced_variant.empty() || node.kind != ExecNodeKind::TOP_N || !node.has_limit || node.limit_val <= 0LL ||
        (node.has_offset && node.offset_val < 0LL) || oexprs.empty() || oexprs.size() > 4u || HasTemporalOrderKey(node) || IsHostBackedTable(base) ||
        !GetNativeAnalyticalApi().HasSortTinyAluTopN()) return false;
    const uint64_t off = (node.has_offset && node.offset_val > 0LL) ? static_cast<uint64_t>(node.offset_val) : 0ULL, lim = static_cast<uint64_t>(node.limit_val);
    if (lim > 512ULL || off > 512ULL || lim + off > 512ULL || base.row_count < 4096ULL || base.row_count > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) || off >= base.row_count) return false;
    std::vector<TenzzaDType> bdts(base.columns.size()); std::vector<uint8_t> bnest(base.columns.size(), 0u);
    for (size_t c = 0u; c < base.columns.size(); ++c) { bdts[c] = base.columns[c].dtype; bnest[c] = base.columns[c].IsNativeNested() ? 1u : 0u; }
    std::vector<idx_t> cslots; std::unordered_map<idx_t, uint32_t> b2c; std::vector<TenzzaSortKeySpec> ksp(oexprs.size());
    std::vector<LoweredExprProgram> lprogs(oexprs.size()); std::vector<uint8_t> is_ek(oexprs.size(), 0u); bool any_ek = false;
    for (size_t k = 0u; k < oexprs.size(); ++k) {
        const Expression *oe = oexprs[k]; if (!oe || ExprContainsErrorFunction(*oe)) return false;
        CheckNonBinaryCollationOrThrow(*oe); std::memset(&ksp[k], 0, sizeof(TenzzaSortKeySpec));
        ksp[k].order_flags = gpu_micro::EncodeOrderFlags(node.orders[k].type, node.orders[k].null_order); size_t sl = 0u;
        if (ast_analysis::IsBareColOrBoundRef(*oe) && ast_analysis::ResolveExprColSlotAst(*oe, base.bindings, base.columns.size(), sl)) {
            if (!IsFixed64TopKDType(bdts[sl]) || bnest[sl]) return false;
            auto it = b2c.find(static_cast<idx_t>(sl)); uint32_t ci = 0u;
            if (it != b2c.end()) ci = it->second; else { if (cslots.size() >= 255u) return false; ci = static_cast<uint32_t>(cslots.size()); cslots.push_back(static_cast<idx_t>(sl)); b2c[static_cast<idx_t>(sl)] = ci; }
            ksp[k].col_idx = ci;
        } else {
            if (k >= 1u && !ast_analysis::IsNonThrowingExpr(*oe, ast_analysis::NonThrowingProofMode::SCAN_LIMIT_PROJ)) return false;
            if (!ast_analysis::TryLowerOrderExprToCompactProgram(*oe, base.bindings, bdts, bnest, true, cslots, b2c, nullptr, lprogs[k]) ||
                !IsFixed64TopKDType(static_cast<TenzzaDType>(lprogs[k].program.output_dtype))) return false;
            is_ek[k] = 1u; any_ek = true;
        }
    }
    DeviceTable ctbl; ctbl.row_count = base.row_count; ctbl.device_id = st.device_id; ctbl.columns.reserve(cslots.size());
    std::vector<TenzzaColumnView> cviews; cviews.reserve(cslots.size());
    bool any_comp_key = false;
    for (size_t i = 0u; i < cslots.size(); ++i) {
        DeviceColumn col = ShareColumn(base.columns[cslots[i]]); if (col.IsNativeNested() || !IsFixed64TopKDType(col.dtype)) return false;
        if (col.IsDirectStoreRef() && col.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF) any_comp_key = true;
        else if (col.IsStoreRef() || col.IsTransientDict()) EnsureFlatOnGpu(col, st.device_id);
        cviews.push_back(col.MakeView()); ctbl.columns.push_back(std::move(col));
    }
    bool pproj_has_compute = false;
    if (pproj) {
        for (size_t p = 0u; p < pproj->expressions.size(); ++p)
            if (pproj->expressions[p] && !ast_analysis::IsBareColOrBoundRef(*pproj->expressions[p])) { pproj_has_compute = true; break; }
    }
    if (!any_ek && !pproj_has_compute && !any_comp_key && !base.has_filter_bitmask && (base.row_count > 262144ULL || (lim + off) > 64ULL)) return false;
    std::vector<const TenzzaExprProgramDesc *> pptrs(oexprs.size(), nullptr);
    for (size_t k = 0u; k < oexprs.size(); ++k) if (is_ek[k]) { lprogs[k].program.num_inputs = static_cast<uint8_t>(cviews.size()); lprogs[k].program.flags &= ~static_cast<uint32_t>(TENZZA_EXPR_FLAG_DISABLE_SPECIALIZATIONS); pptrs[k] = &lprogs[k].program; }
    TenzzaTableDesc cd{}; cd.num_cols = static_cast<uint32_t>(cviews.size()); cd.row_count = base.row_count; cd.cols = cviews.empty() ? nullptr : &cviews[0];
    TenzzaSortPlanDesc sp{}; sp.num_keys = static_cast<uint32_t>(ksp.size()); sp.stable_tiebreak = 1u; sp.has_limit = 1u; sp.limit_k = std::min<uint64_t>(lim, base.row_count - off); sp.offset_m = off; sp.keys = &ksp[0];
    DeviceBuffer d_ids(std::max<uint64_t>(1ULL, sp.limit_k) * sizeof(uint32_t), st.device_id); uint64_t ocnt = 0ULL;
    const int32_t rc = TryDispatchSortTinyAluTopN(cd, sp, any_ek ? &pptrs[0] : nullptr, base.has_filter_bitmask ? base.filter_bitmask.As<uint64_t>() : nullptr, d_ids.As<uint32_t>(), &ocnt, st.device_id);
    if (rc == TENZZA_SORT_ERR_UNSUPPORTED) return false;
    ThrowOnSortStatus(rc); st.RecordVariant("sort.tiny_alu_topn", "sort_tiny_alu_topn"); st.RecordKernelLaunch(1ULL);
    if (!ocnt) { out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings, st.device_id); return true; }
    if (pproj) {
        const vector<idx_t> empty_pm;
        DeviceTable po = ExecuteWssProjWithInput(
            st, *pproj,
            GatherTableProjected(base, empty_pm, &d_ids, d_ids.As<int32_t>(), ocnt, false, st.device_id, ocnt <= 4096ULL));
        if (!node.projection_map.empty()) {
            out_table = DeviceTable(); out_table.row_count = po.row_count; out_table.device_id = st.device_id; out_table.bindings = node.output_bindings;
            for (size_t i = 0u; i < node.projection_map.size(); ++i) out_table.columns.push_back(ShareColumn(po.columns[node.projection_map[i]]));
        } else { po.bindings = node.output_bindings; out_table = std::move(po); }
        return true;
    }
    out_table = GatherProjectedTable(base, d_ids.As<int32_t>(), ocnt, node.projection_map, node.output_bindings, st.device_id); return true;
}
bool ExecuteStageBlockTopKChildRoute(ExecRuntimeState &st, const ExecNode &node, const PhysicalNodePlan &plan, const PipelineNodeExecCallback *ccb, DeviceTable &out_table, DeviceTable &fb_child, bool &has_fb) {
    if (IsWssTier1Base(st, &plan) || !st.forced_variant.empty() || node.kind != ExecNodeKind::TOP_N || !node.has_limit || node.limit_val <= 0LL || (node.has_offset && node.offset_val < 0LL) ||
        node.orders.empty() || node.orders.size() > 4u || HasTemporalOrderKey(node) || node.children.size() != 1u || !node.children[0] || !GetNativeAnalyticalApi().HasSortTinyAluTopN()) return false;
    const uint64_t off = (node.has_offset && node.offset_val > 0LL) ? static_cast<uint64_t>(node.offset_val) : 0ULL, lim = static_cast<uint64_t>(node.limit_val);
    if (lim > 512ULL || off > 512ULL || lim + off > 512ULL) return false;
    const ExecNode &ch = *node.children[0]; if (ch.kind != ExecNodeKind::PROJECTION || ch.children.size() != 1u || !ch.children[0] || ch.is_scalar_subquery_error_guard) return false;
    std::vector<unique_ptr<Expression>> ist; std::vector<const Expression *> iptrs; std::vector<uint8_t> ord_slot(ch.expressions.size(), 0u);
    for (size_t k = 0u; k < node.orders.size(); ++k) {
        if (!node.orders[k].expression) return false;
        size_t ps = 0u; if (ast_analysis::ResolveExprColSlotAst(*node.orders[k].expression, ch.output_bindings, ord_slot.size(), ps)) ord_slot[ps] = 1u;
        unique_ptr<Expression> cp = node.orders[k].expression->Copy(); TenzzaDType odt = TENZZA_DTYPE_I64;
        if (!ast_analysis::InlineSingleProjLayer(cp, ch) || ExprContainsErrorFunction(*cp) || !TryMapLogicalTypeToBridgeDType(cp->return_type, odt) || !IsFixed64TopKDType(odt)) return false;
        iptrs.push_back(cp.get()); ist.push_back(std::move(cp));
    }
    for (size_t p = 0u; p < ch.expressions.size(); ++p) {
        if (!ch.expressions[p]) return false; else CheckNonBinaryCollationOrThrow(*ch.expressions[p]);
        if (!ord_slot[p] && !ast_analysis::IsNonThrowingExpr(*ch.expressions[p], ast_analysis::NonThrowingProofMode::SCAN_LIMIT_PROJ)) return false;
    }
    DeviceTable btbl = ExecuteWssChildNode(st, *ch.children[0], ccb); EnsureHostTableUploadedToGpu(st, btbl);
    ScopedStoreRefPinGuard base_pin_guard(btbl, nullptr);
    if (ExecuteStageBlockTopKOnTable(st, node, plan, btbl, iptrs, &ch, out_table)) return true;
    fb_child = ExecuteWssProjWithInput(st, ch, std::move(btbl)); has_fb = true; return false;
}
// Child-kind directed Top-N specialization dispatcher (replaces cascading blind Try* waterfall).
bool ExecuteTopNChildRoute(ExecRuntimeState &state, const ExecNode &node, const PhysicalNodePlan &plan,
                           const PipelineNodeExecCallback *ccb, bool allow_fused_expr,
                           DeviceTable &out_table, DeviceTable &fb_child, bool &has_fb) {
    const bool t1 = IsWssTier1Base(state, &plan), hto = HasTemporalOrderKey(node);
    const bool can_t2 = !t1 && state.forced_variant != "str.short_key128";
    if (node.kind == ExecNodeKind::TOP_N && node.has_limit && node.limit_val >= 0LL && node.children.size() == 1u && node.children[0]) {
        const ExecNode *inner = PeelUnaryProjFilter(node.children[0].get());
        ScopedActivePlanGuard rp(state, nullptr);
        switch (inner ? inner->kind : ExecNodeKind::PROJECTION) {
        case ExecNodeKind::AGGREGATE:
            if (can_t2) {
                const std::vector<std::string> prev_variants = state.stats.executed_variants;
                const std::string prev_primary = state.stats.primary_variant, prev_family = state.stats.primary_operator_family;
                try { if (ExecuteTopNOverAggregate(state, node, out_table)) return true; }
                catch (const FlatVarcharOverflowException &) {
                    state.stats.executed_variants = prev_variants;
                    state.stats.primary_variant = prev_primary;
                    state.stats.primary_operator_family = prev_family;
                }
            }
            if (ExecutePartitionedChunkedTopNOverAgg(state, node, out_table) || ExecutePartitionedTopNOverDistinctAgg(state, node, out_table)) return true;
            break;
        default: break;
        }
    }
#ifdef TENZZA_PACKED_VARCHAR_130
    if (allow_fused_expr && !has_fb && ExecuteColdStoreDeferredTopN(state, node, plan, out_table)) return true;
#endif
    if (!hto && allow_fused_expr && !t1 && state.forced_variant.empty() && !has_fb && ExecuteStageBlockTopKChildRoute(state, node, plan, ccb, out_table, fb_child, has_fb)) return true;
    if (allow_fused_expr && !has_fb) {
        ScopedActivePlanGuard rp(state, nullptr);
        const std::vector<std::string> prev_variants = state.stats.executed_variants; const std::string prev_primary = state.stats.primary_variant, prev_family = state.stats.primary_operator_family;
        try { if (ExecuteFusedExprSortTopN(state, node, out_table, &fb_child, &has_fb, &plan)) return true; }
        catch (const FlatVarcharOverflowException &) { has_fb = false; state.stats.executed_variants = prev_variants; state.stats.primary_variant = prev_primary; state.stats.primary_operator_family = prev_family; }
    }
    if (node.kind == ExecNodeKind::TOP_N && !has_fb && !node.children.empty() && node.children[0]) {
        std::vector<const ExecNode *> peeled; const ExecNode *bc = node.children[0].get();
        while (bc && bc->kind == ExecNodeKind::PROJECTION && peeled.size() < 4u && bc->children.size() == 1u && bc->children[0]) { peeled.push_back(bc); bc = bc->children[0].get(); }
        bool hvx = false;
        for (size_t p = 0u; !hvx && p < peeled.size(); ++p) for (size_t i = 0u; i < peeled[p]->expressions.size(); ++i) if (peeled[p]->expressions[i] && ExprHasComputedVarcharTransform(*peeled[p]->expressions[i], false)) { hvx = true; break; }
        for (size_t i = 0u; !hvx && i < node.orders.size(); ++i) if (node.orders[i].expression && ExprHasComputedVarcharTransform(*node.orders[i].expression, false)) hvx = true;
        if (hvx && bc) {
            DeviceTable btbl = ExecuteWssChildNode(state, *bc, ccb); EnsureHostTableUploadedToGpu(state, btbl);
            try {
                DeviceTable st = ShareTable(btbl); for (size_t p = peeled.size(); p > 0u; --p) st = ExecuteWssProjWithInput(state, *peeled[p - 1u], std::move(st));
                out_table = GpuSortTopNSink::ExecuteSortOrTopNOnTable(state, node, std::move(st), &plan); return true;
            } catch (const FlatVarcharOverflowException &) { ScopedActivePlanGuard rp(state, nullptr); if (ExecuteChunkedVarcharTopNOnBase(state, node, peeled, btbl, out_table)) return true; throw; }
        }
    }
    return false;
}

} // namespace

// --- 3-Facet GpuSortTopNSink ---
SortTopNOperatorDescriptor GpuSortTopNSink::Describe(const ExecNode &n) {
    SortTopNOperatorDescriptor d; d.dispatch = n.phys_plan.sort_dispatch; d.strategy = n.phys_plan.sort_strategy;
    d.aot_gate_class = n.phys_plan.aot_gate_class; d.data_feature_trust = n.phys_plan.data_feature_trust; return d;
}
bool GpuSortTopNSink::ApplyAqeReplan(const AqeReplanOutcome &o) {
    if (!o.decision.switch_to_partitioned) return false;
    aqe_decision_.use_partitioned = true; active_dispatch_ = SortTopNDispatchKind::StreamingChunkedTopK; return true;
}
AqePartitionModeDecision GpuSortTopNSink::SelectNextMode(const DeviceTable &in, uint64_t eff, uint64_t lim, uint64_t off, bool has_vc, uint64_t hr, AqeRuntimeDriver *aqe_opt) {
    aqe_decision_ = AqeRuntimeDriver::SelectAqeSortTopKMode(eff, SaturatingAddU64(off, lim), SaturatingMulU64(eff, has_vc ? 64ULL : 32ULL),
                                                            hr, node_.kind == ExecNodeKind::TOP_N && node_.has_limit, has_vc, phys_plan_.pipeline_stage_id, nullptr);
    EvalAqeBreaker(ObserveRuntime(in, hr), aqe_opt); return aqe_decision_;
}
DeviceTable GpuSortTopNSink::FinalizeToTable() { return ExecuteOnTable(DrainMorselsToTable()); }
void GpuSortTopNSink::Finalize(DeviceId dev, TenzzaStream, PipelineBufferRegistry &reg) { PublishIfNeeded(dev, FinalizeToTable(), reg); }
DeviceTable GpuSortTopNSink::ExecuteOnTable(DeviceTable in) {
    ScopedActivePlanGuard plan_guard(state_, &phys_plan_);
    if (state_.forced_variant == "str.short_key128" || state_.forced_variant == "sort.tiny_alu_topn" ||
        state_.forced_variant == "agg.a8_unordered_limit")
        throw NotImplementedException("INELIGIBLE_FORCED_VARIANT: " + state_.forced_variant + " (retired)");
    const bool t1 = IsWssTier1Base(state_, &phys_plan_);
    active_dispatch_ = ResolveSortDispatch(state_, node_, phys_plan_);
    if (IsHostBackedTable(in)) EnsureHostTableUploadedToGpu(state_, in);
    ScopedStoreRefPinGuard sort_pin_guard(in, nullptr);
    const bool is_topn = (node_.kind == ExecNodeKind::TOP_N); const uint64_t eff = ObserveEffectiveRowsWss(state_, in);
    const uint64_t aoff = (is_topn && node_.has_offset && node_.offset_val > 0LL) ? static_cast<uint64_t>(node_.offset_val) : 0ULL;
    const uint64_t alim = (is_topn && node_.has_limit && node_.limit_val >= 0LL) ? static_cast<uint64_t>(node_.limit_val) : eff;
    const bool use_topn = ShouldUseTopKModeAqe(state_, node_, phys_plan_, eff, alim, aoff);
    if (!t1 && !HasTemporalOrderKey(node_) && state_.forced_variant.empty() && is_topn && !node_.orders.empty() && node_.orders.size() <= 4u) {
        std::vector<const Expression *> op; op.reserve(node_.orders.size());
        for (size_t k = 0u; k < node_.orders.size(); ++k) if (node_.orders[k].expression) op.push_back(node_.orders[k].expression.get());
        DeviceTable bs; if (op.size() == node_.orders.size() && ExecuteStageBlockTopKOnTable(state_, node_, phys_plan_, in, op, nullptr, bs)) return bs;
    }
    if (!HasTemporalOrderKey(node_) && (state_.forced_variant.empty() || state_.forced_variant == "sort.v2_multi_key_gpu" || state_.forced_variant == "sort.v2_topn_gpu")) { DeviceTable es; if (ExecuteFusedExprSortOnTable(state_, node_, in, es, &phys_plan_)) return es; }
    auto all_ord_nt = [&]() { for (size_t k = 0u; k < node_.orders.size(); ++k) if (node_.orders[k].expression && (ExprContainsErrorFunction(*node_.orders[k].expression) || !ast_analysis::IsNonThrowingExpr(*node_.orders[k].expression, ast_analysis::NonThrowingProofMode::SCAN_LIMIT_PROJ))) return false; return true; };
    auto rec_emp = [&]() {
        if (!state_.forced_variant.empty()) {
            if (state_.forced_variant == "sort.v2_topn_gpu" && is_topn) state_.RecordVariant("sort.v2_topn_gpu", "sort_v2_topn");
            else if (state_.forced_variant == "sort.v2_multi_key_gpu") state_.RecordVariant("sort.v2_multi_key_gpu", "sort_multi_key");
            return;
        }
        state_.RecordVariant(use_topn ? "sort.v2_topn_gpu" : "sort.v2_multi_key_gpu", use_topn ? "sort_v2_topn" : "sort_multi_key");
    };
    if (in.has_filter_bitmask && in.row_count > 0ULL && !node_.orders.empty() && node_.orders.size() <= TENZZA_SORT_MAX_KEYS) {
        const auto &fapi = GetSortV2FilteredApi(); bool any_err = false;
        for (size_t i = 0u; i < node_.orders.size(); ++i) if (node_.orders[i].expression && ExprContainsErrorFunction(*node_.orders[i].expression)) { any_err = true; break; }
        if (fapi.Available() && !any_err) {
            const uint64_t off = (is_topn && node_.has_offset && node_.offset_val > 0LL) ? static_cast<uint64_t>(node_.offset_val) : 0ULL;
            const uint64_t lim = (is_topn && node_.has_limit && node_.limit_val >= 0LL) ? static_cast<uint64_t>(node_.limit_val) : in.row_count;
            if (is_topn && (off >= in.row_count || !lim)) { if (all_ord_nt()) { rec_emp(); return MakeEmptyTableFromSchema(node_.output_types, node_.output_bindings, state_.device_id); } }
            else {
                DeviceTable ktbl; std::vector<TenzzaSortKeySpec> ksp; bool kok = true;
                try { EvalSortKeysIntoTable(state_, node_, in, ktbl, ksp); } catch (const OutOfRangeException &) { kok = false; } catch (const ConversionException &) { kok = false; }
                if (kok) {
                    for (size_t c = 0u; c < ktbl.columns.size(); ++c) if (ktbl.columns[c].IsTransientDict() && !(ktbl.columns[c].dict_is_canonical && ktbl.columns[c].dict_is_sorted_lex)) EnsureLexSortedTransientDictOnGpu(ktbl.columns[c], state_.device_id);
                    std::vector<TenzzaColumnView> kv; const TenzzaTableDesc kd = BuildSortOrKeyTableDescFlexSafe(ktbl, state_.device_id, kv);
                    const uint64_t ocap = use_topn ? std::min<uint64_t>(lim, in.row_count - off) : in.row_count;
                    TenzzaSortPlanDesc pl{}; pl.num_keys = static_cast<uint32_t>(ksp.size()); pl.stable_tiebreak = 1u; pl.has_limit = use_topn ? 1u : 0u; pl.limit_k = use_topn ? ocap : 0ULL; pl.offset_m = use_topn ? off : 0ULL; pl.keys = &ksp[0];
                    DeviceBuffer d_ids(ocap * sizeof(uint32_t), state_.device_id); uint64_t ocnt = 0ULL;
                    int32_t rc = fapi.multi_key_filtered(&kd, &pl, in.filter_bitmask.As<uint64_t>(), d_ids.As<uint32_t>(), &ocnt, state_.device_id);
                    if (rc == TENZZA_SORT_ERR_UNSUPPORTED) {
                        bool had_td = false; for (size_t c = 0u; c < ktbl.columns.size(); ++c) if (ktbl.columns[c].IsTransientDict()) { EnsureFlatOnGpu(ktbl.columns[c], state_.device_id); had_td = true; }
                        if (had_td) { const TenzzaTableDesc fd = BuildSortOrKeyTableDescFlexSafe(ktbl, state_.device_id, kv); rc = fapi.multi_key_filtered(&fd, &pl, in.filter_bitmask.As<uint64_t>(), d_ids.As<uint32_t>(), &ocnt, state_.device_id); }
                    }
                    if (rc == TENZZA_ERR_CANCELLED) throw InterruptException();
                    if (rc == TENZZA_SORT_OK) return FinishSortGatherOutput(state_, node_, in, d_ids, ocnt, is_topn, use_topn, off, lim);
                }
            }
        }
    }
    DeviceBuffer d_key_surv_ids; DeviceTable key_only_in; bool has_key_surv_map = false;
    if (in.has_filter_bitmask && !node_.orders.empty() && in.row_count > 0ULL && in.row_count <= static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) && GetPrimitivesApi().HasCorePrimitives()) {
        if (in.has_filter_surviving_count && in.filter_surviving_count == 0ULL) { rec_emp(); return MakeEmptyTableFromSchema(node_.output_types, node_.output_bindings, state_.device_id); }
        const bool reuse_surv = !in.filter_surviving_row_ids.Empty() && in.has_filter_surviving_count && in.device_id == state_.device_id && in.filter_surviving_count <= in.row_count && SaturatingMulU64(in.filter_surviving_count, sizeof(uint32_t)) <= in.filter_surviving_row_ids.SizeBytes();
        if (reuse_surv || !in.filter_bitmask.Empty()) {
            uint64_t scnt = 0ULL;
            if (reuse_surv) { d_key_surv_ids = in.filter_surviving_row_ids.Share(); scnt = in.filter_surviving_count; }
            else { const uint64_t an = (in.has_filter_surviving_count && in.filter_surviving_count <= in.row_count) ? std::max<uint64_t>(1ULL, in.filter_surviving_count) : in.row_count; d_key_surv_ids.Allocate(an * sizeof(uint32_t), state_.device_id); CheckPrimStatus(GetPrimitivesApi().select_nonzero(nullptr, in.filter_bitmask.As<uint64_t>(), in.row_count, d_key_surv_ids.As<uint32_t>(), &scnt, state_.device_id), "SortKeyOnly:sel"); state_.RecordKernelLaunch(1ULL); }
            if (!scnt) { rec_emp(); return MakeEmptyTableFromSchema(node_.output_types, node_.output_bindings, state_.device_id); }
            if (scnt == in.row_count) { in.has_filter_bitmask = false; in.filter_bitmask.Reset(); in.filter_surviving_row_ids.Reset(); in.has_filter_surviving_count = false; in.filter_surviving_count = 0ULL; d_key_surv_ids.Reset(); }
            else { std::vector<uint8_t> kused(in.columns.size(), 0u); for (size_t i = 0u; i < node_.orders.size(); ++i) if (node_.orders[i].expression) CollectWinInputColsLocal(in, *node_.orders[i].expression, kused); key_only_in = GatherPartitionSliceTableOnGpu(in, kused, d_key_surv_ids.As<int32_t>(), scnt, state_.device_id); has_key_surv_map = true; }
        } else EnsureCompactedOnGpu(in, state_.device_id);
    } else EnsureCompactedOnGpu(in, state_.device_id);
    const DeviceTable &work_in = has_key_surv_map ? key_only_in : in;
    if (!work_in.row_count) { rec_emp(); return MakeEmptyTableFromSchema(node_.output_types, node_.output_bindings, state_.device_id); }
    const uint64_t off = (is_topn && node_.has_offset && node_.offset_val > 0LL) ? static_cast<uint64_t>(node_.offset_val) : 0ULL;
    const uint64_t lim = (is_topn && node_.has_limit && node_.limit_val >= 0LL) ? static_cast<uint64_t>(node_.limit_val) : work_in.row_count;
    if (is_topn && (off >= work_in.row_count || !lim)) { if (!all_ord_nt()) { DeviceTable kt; std::vector<TenzzaSortKeySpec> ks; EvalSortKeysIntoTable(state_, node_, work_in, kt, ks); } else for (size_t k = 0u; k < node_.orders.size(); ++k) if (node_.orders[k].expression) CheckNonBinaryCollationOrThrow(*node_.orders[k].expression); rec_emp(); return MakeEmptyTableFromSchema(node_.output_types, node_.output_bindings, state_.device_id); }
    if (node_.orders.empty()) { if (is_topn) return SliceTable(in, off, lim, state_.device_id); return in; }
    auto finish_mapped = [&](const DeviceBuffer &d_ids, uint64_t ocnt, bool used_topn) -> DeviceTable {
        if (!has_key_surv_map) return FinishSortGatherOutput(state_, node_, in, d_ids, ocnt, is_topn, used_topn, off, lim);
        const uint64_t goff = (is_topn && !used_topn) ? off : 0ULL, gcnt = (ocnt > goff) ? ((is_topn && !used_topn) ? std::min<uint64_t>(lim, ocnt - goff) : (ocnt - goff)) : 0ULL;
        if (!gcnt) { rec_emp(); return MakeEmptyTableFromSchema(node_.output_types, node_.output_bindings, state_.device_id); }
        DeviceBuffer mapped = std::move(GatherColumn(gpu_micro::WrapI32Buf(d_key_surv_ids.Share(), work_in.row_count, state_.device_id), d_ids.As<int32_t>() + goff, gcnt, false, state_.device_id).data);
        return FinishSortGatherOutput(state_, node_, in, mapped, gcnt, is_topn, used_topn, 0ULL, gcnt);
    };

    // Measured-only AQE Streaming Chunked Top-K when LIMIT+OFFSET > 65536 under live VRAM pressure (DS=0 & DS=1).
    const uint64_t tk = SaturatingAddU64(off, lim); bool has_vc_ord = false;
    for (size_t i = 0u; !has_vc_ord && i < node_.orders.size(); ++i) if (node_.orders[i].expression && node_.orders[i].expression->return_type.id() == LogicalTypeId::VARCHAR) has_vc_ord = true;
    if (is_topn && (!use_topn || tk > 65536ULL) && state_.forced_variant.empty() && lim <= (1ULL << 20) && off <= (1ULL << 20) &&
        tk > 0ULL && SaturatingMulU64(tk, 4ULL) < work_in.row_count && work_in.row_count <= static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        const uint64_t hr = QueryLiveArbitratorHeadroomBytes(state_.device_id); const PrimitivesApiTable &papi = GetPrimitivesApi();
        const SortTopNDispatchKind prev_dispatch = active_dispatch_;
        const AqePartitionModeDecision sdec = SelectNextMode(work_in, work_in.row_count, lim, off, has_vc_ord, hr, aqe_driver_opt_);
        const bool pressure = sdec.use_partitioned || (hr != plan::MemoryBoundedPolicy::kHeadroomUnknown && (hr == 0ULL || SaturatingMulU64(work_in.row_count, 32ULL) > hr));
        if (pressure && papi.library_loaded) {
            const uint64_t eff_hr = (hr == plan::MemoryBoundedPolicy::kHeadroomUnknown) ? (4ULL << 30) : hr;
            const uint64_t chunk_n = (eff_hr < (1ULL << 30))
                ? std::max<uint64_t>(std::max<uint64_t>(524288ULL, SaturatingMulU64(tk, 2ULL)), std::min<uint64_t>(4194304ULL, eff_hr / 96ULL))
                : std::max<uint64_t>(std::max<uint64_t>(4194304ULL, SaturatingMulU64(tk, 4ULL)), std::min<uint64_t>(16777216ULL, eff_hr / 96ULL));
            if (!aqe_breaker_triggered_ && prev_dispatch != SortTopNDispatchKind::StreamingChunkedTopK)
                EmitWssAqeTrigger(state_.profiler, phys_plan_.pipeline_stage_id, "LiveVramHeadroom", ToString(prev_dispatch), "StreamingChunkedTopK", work_in.row_count, "AqeReason::LiveVramHeadroom (chunk_rows=" + std::to_string(chunk_n) + ")");
            std::vector<uint8_t> kused(work_in.columns.size(), 0u);
            for (size_t i = 0u; i < node_.orders.size(); ++i) if (node_.orders[i].expression) CollectWinInputColsLocal(work_in, *node_.orders[i].expression, kused);
            DeviceBuffer best_rids; uint64_t best_n = 0ULL;
            for (uint64_t pos = 0ULL; pos < work_in.row_count; pos += chunk_n) {
                CheckQueryCancelled(state_.exec_ctx.client);
                const uint64_t cn = std::min<uint64_t>(chunk_n, work_in.row_count - pos), cand_n = best_n + cn;
                DeviceBuffer cand_rids(cand_n * sizeof(int32_t), state_.device_id), ar = MakeArangeI32OnGpu(static_cast<int64_t>(pos), cn, state_.device_id);
                if (best_n) CheckPrimStatus(DeviceMemcpyD2D(papi, cand_rids.Data(), best_rids.Data(), best_n * sizeof(int32_t), state_.device_id), "StreamTopK:copy_best");
                CheckPrimStatus(DeviceMemcpyD2D(papi, cand_rids.As<int32_t>() + best_n, ar.Data(), cn * sizeof(int32_t), state_.device_id), "StreamTopK:copy_chunk"); ar.Reset();
                DeviceTable ct = GatherPartitionSliceTableOnGpu(work_in, kused, cand_rids.As<int32_t>(), cand_n, state_.device_id), ktbl; std::vector<TenzzaSortKeySpec> ksp;
                EvalSortKeysIntoTable(state_, node_, ct, ktbl, ksp); CompactWideSortKeys(state_, ktbl, ksp); ct = DeviceTable();
                for (size_t c = 0u; c < ktbl.columns.size(); ++c) if (ktbl.columns[c].IsTransientDict()) EnsureFlatOnGpu(ktbl.columns[c], state_.device_id);
                std::vector<TenzzaColumnView> kv; const TenzzaTableDesc kd = BuildSortOrKeyTableDescFlexSafe(ktbl, state_.device_id, kv);
                TenzzaSortPlanDesc pl{}; pl.num_keys = static_cast<uint32_t>(ksp.size()); pl.stable_tiebreak = 1u; pl.keys = &ksp[0];
                DeviceBuffer sids(cand_n * sizeof(uint32_t), state_.device_id); uint64_t sn = 0ULL;
                DispatchSortMultiKey(kd, pl, sids.As<uint32_t>(), &sn, state_.device_id); state_.RecordKernelLaunch(1ULL);
                const uint64_t keep = std::min<uint64_t>(tk, sn);
                best_rids = std::move(GatherColumn(gpu_micro::WrapI32Buf(std::move(cand_rids), cand_n, state_.device_id), sids.As<int32_t>(), keep, false, state_.device_id).data); best_n = keep;
            }
            const uint64_t out_n = (best_n > off) ? std::min<uint64_t>(lim, best_n - off) : 0ULL;
            if (!out_n) { rec_emp(); return MakeEmptyTableFromSchema(node_.output_types, node_.output_bindings, state_.device_id); }
            DeviceBuffer fr(out_n * sizeof(int32_t), state_.device_id);
            CheckPrimStatus(DeviceMemcpyD2D(papi, fr.Data(), best_rids.As<int32_t>() + off, out_n * sizeof(int32_t), state_.device_id), "StreamTopK:slice_out");
            return finish_mapped(fr, out_n, true);
        }
    }

    DeviceTable ktbl; std::vector<TenzzaSortKeySpec> ksp; bool pref_eval = false;
    const size_t kPref = static_cast<size_t>(TENZZA_SORT_MAX_KEYS);
    bool tail_non_throwing = (node_.orders.size() > kPref);
    for (size_t i = kPref; tail_non_throwing && i < node_.orders.size(); ++i) if (!node_.orders[i].expression || !ast_analysis::IsNonThrowingExpr(*node_.orders[i].expression)) tail_non_throwing = false;
    if (is_topn && state_.forced_variant != "sort.v2_multi_key_gpu" && tail_non_throwing && !HasTemporalOrderKey(node_) && work_in.row_count <= static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) && tk > 0ULL && tk <= 65536ULL && SaturatingMulU64(tk, 2ULL) < work_in.row_count) {
        EvalSortKeysIntoTable(state_, node_, work_in, ktbl, ksp, 0u, kPref); pref_eval = true; bool p_ok = true;
        for (size_t c = 0u; c < ktbl.columns.size(); ++c) { if (ktbl.columns[c].IsNativeNested()) p_ok = false; else if (ktbl.columns[c].IsTransientDict()) EnsureFlatOnGpu(ktbl.columns[c], state_.device_id); }
        DeviceBuffer top_ids(tk * sizeof(uint32_t), state_.device_id), surv2; uint64_t top_n = 0ULL, surv2_n = 0ULL;
        const uint64_t scap = std::min<uint64_t>(work_in.row_count / 2ULL, std::max<uint64_t>(SaturatingMulU64(tk, 16ULL), 262144ULL));
        if (p_ok) { std::vector<TenzzaColumnView> pv; const TenzzaTableDesc pd = BuildSortOrKeyTableDescFlexSafe(ktbl, state_.device_id, pv); TenzzaSortPlanDesc ppl{}; ppl.num_keys = static_cast<uint32_t>(kPref); ppl.stable_tiebreak = 1u; ppl.has_limit = 1u; ppl.limit_k = tk; ppl.keys = &ksp[0]; DispatchSortMultiKey(pd, ppl, top_ids.As<uint32_t>(), &top_n, state_.device_id); state_.RecordKernelLaunch(1ULL); }
        if (p_ok && top_n == tk && SelectPrefixTopKSurvivors(state_, ktbl, ksp, top_ids, tk, scap, surv2, surv2_n)) {
            std::vector<uint8_t> tused(work_in.columns.size(), 0u); for (size_t i = kPref; i < node_.orders.size(); ++i) if (node_.orders[i].expression) CollectWinInputColsLocal(work_in, *node_.orders[i].expression, tused);
            DeviceTable sub_in = GatherPartitionSliceTableOnGpu(work_in, tused, surv2.As<int32_t>(), surv2_n, state_.device_id), kt2; kt2.row_count = surv2_n; kt2.device_id = state_.device_id; std::vector<TenzzaSortKeySpec> ks2 = ksp;
            for (size_t k = 0u; k < kPref; ++k) kt2.columns.push_back(GatherColumn(ktbl.columns[k], surv2.As<int32_t>(), surv2_n, false, state_.device_id));
            ktbl = DeviceTable(); EvalSortKeysIntoTable(state_, node_, sub_in, kt2, ks2, kPref); sub_in = DeviceTable(); CompactWideSortKeys(state_, kt2, ks2);
            for (size_t c = 0u; c < kt2.columns.size(); ++c) if (kt2.columns[c].IsTransientDict()) EnsureFlatOnGpu(kt2.columns[c], state_.device_id);
            std::vector<TenzzaColumnView> kv2; const TenzzaTableDesc kd2 = BuildSortOrKeyTableDescFlexSafe(kt2, state_.device_id, kv2);
            TenzzaSortPlanDesc pl2{}; pl2.num_keys = static_cast<uint32_t>(ks2.size()); pl2.stable_tiebreak = 1u; pl2.has_limit = 1u; pl2.limit_k = lim; pl2.offset_m = off; pl2.keys = &ks2[0];
            DeviceBuffer s2_ids(std::min<uint64_t>(lim, surv2_n - off) * sizeof(uint32_t), state_.device_id); uint64_t sn2 = 0ULL; DispatchSortMultiKey(kd2, pl2, s2_ids.As<uint32_t>(), &sn2, state_.device_id);
            DeviceBuffer m2 = sn2 ? std::move(GatherColumn(gpu_micro::WrapI32Buf(std::move(surv2), surv2_n, state_.device_id), s2_ids.As<int32_t>(), sn2, false, state_.device_id).data) : DeviceBuffer();
            return finish_mapped(m2, sn2, true);
        }
    }
    EvalSortKeysIntoTable(state_, node_, work_in, ktbl, ksp, pref_eval ? kPref : 0u); CompactWideSortKeys(state_, ktbl, ksp);
    bool any_td = false;
    for (size_t c = 0u; c < ktbl.columns.size(); ++c) if (ktbl.columns[c].IsTransientDict()) { if (!(ktbl.columns[c].dict_is_canonical && ktbl.columns[c].dict_is_sorted_lex)) EnsureLexSortedTransientDictOnGpu(ktbl.columns[c], state_.device_id); any_td = true; }
    std::vector<TenzzaColumnView> kv; const TenzzaTableDesc kd = BuildSortOrKeyTableDescFlexSafe(ktbl, state_.device_id, kv);
    TenzzaSortPlanDesc pl{}; pl.num_keys = static_cast<uint32_t>(ksp.size()); pl.stable_tiebreak = 1u; pl.has_limit = use_topn ? 1u : 0u; pl.limit_k = use_topn ? lim : 0ULL; pl.offset_m = use_topn ? off : 0ULL; pl.keys = &ksp[0];
    const uint64_t ocap = use_topn ? std::min<uint64_t>(lim, work_in.row_count - off) : work_in.row_count;
    DeviceBuffer d_ids(ocap * sizeof(uint32_t), state_.device_id); uint64_t ocnt = 0ULL;
    if (any_td) {
        const auto &sapi = GetNativeAnalyticalApi(); if (!sapi.HasSort()) throw NotImplementedException("Native GPU sort symbol is unavailable in libtenzza_engine");
        int32_t rc = sapi.sort_multi_key(&kd, &pl, d_ids.As<uint32_t>(), &ocnt, state_.device_id);
        if (rc == TENZZA_SORT_ERR_UNSUPPORTED) { for (size_t c = 0u; c < ktbl.columns.size(); ++c) if (ktbl.columns[c].IsTransientDict()) EnsureFlatOnGpu(ktbl.columns[c], state_.device_id); DispatchSortMultiKey(BuildSortOrKeyTableDescFlexSafe(ktbl, state_.device_id, kv), pl, d_ids.As<uint32_t>(), &ocnt, state_.device_id); }
        else ThrowOnSortStatus(rc);
    } else DispatchSortMultiKey(kd, pl, d_ids.As<uint32_t>(), &ocnt, state_.device_id);
    return finish_mapped(d_ids, ocnt, use_topn);
}

// Single exhaustive switch over plan::SortTopNDispatchKind.
DeviceTable GpuSortTopNSink::Execute(const PipelineNodeExecCallback *ccb) {
    ScopedActivePlanGuard plan_guard(state_, &phys_plan_);
    if (state_.forced_variant == "sort.tiny_alu_topn" || state_.forced_variant == "agg.a8_unordered_limit")
        throw NotImplementedException("INELIGIBLE_FORCED_VARIANT: " + state_.forced_variant + " (retired)");
    const bool t1 = IsWssTier1Base(state_, &phys_plan_);
    if (state_.forced_variant == "str.short_key128")
        throw NotImplementedException("INELIGIBLE_FORCED_VARIANT: " + state_.forced_variant);
    if (t1 && IsTier2OnlySortForcedVariant(state_.forced_variant))
        throw NotImplementedException("INELIGIBLE_FORCED_VARIANT: " + state_.forced_variant + " (disabled by Tier1Base)");
    active_dispatch_ = ResolveSortDispatch(state_, node_, phys_plan_);
    DeviceTable out, fb_child; bool has_fb = false;
    switch (active_dispatch_) {
    case SortTopNDispatchKind::StandardSort:
        if (node_.kind != ExecNodeKind::ORDER_BY && node_.kind != ExecNodeKind::TOP_N) throw InternalException("[OWNER:OPTIMIZER_ROUTE] StandardSort dispatch requires ORDER_BY or TOP_N node");
        if (node_.kind == ExecNodeKind::TOP_N) {
            const bool af = state_.forced_variant.empty() || state_.forced_variant == "sort.v2_multi_key_gpu" || state_.forced_variant == "sort.v2_topn_gpu";
            if (ExecuteTopNChildRoute(state_, node_, phys_plan_, ccb, af, out, fb_child, has_fb)) return out;
        } else if (!HasTemporalOrderKey(node_) && state_.forced_variant.empty()) {
            ScopedActivePlanGuard rp(state_, nullptr);
            const std::vector<std::string> prev_variants = state_.stats.executed_variants; const std::string prev_primary = state_.stats.primary_variant, prev_family = state_.stats.primary_operator_family;
            try { if (ExecuteFusedExprSortTopN(state_, node_, out, &fb_child, &has_fb, &phys_plan_)) return out; }
            catch (const FlatVarcharOverflowException &) { has_fb = false; state_.stats.executed_variants = prev_variants; state_.stats.primary_variant = prev_primary; state_.stats.primary_operator_family = prev_family; }
        }
        break;
    case SortTopNDispatchKind::FusedExprSortTopN:
        if (ExecuteTopNChildRoute(state_, node_, phys_plan_, ccb, true, out, fb_child, has_fb)) return out;
        break;
    case SortTopNDispatchKind::RadixTopK: case SortTopNDispatchKind::StreamingChunkedTopK:
        if (node_.kind != ExecNodeKind::TOP_N) throw InternalException("[OWNER:OPTIMIZER_ROUTE] TopK sort dispatch requires TOP_N node");
        if (ExecuteTopNChildRoute(state_, node_, phys_plan_, ccb, true, out, fb_child, has_fb)) return out;
        break;
    }
    return ExecuteOnTable(has_fb ? std::move(fb_child) : ExecuteWssChildNode(state_, *node_.children[0], ccb));
}
DeviceTable GpuSortTopNSink::ExecuteSortOrTopNOnTable(ExecRuntimeState &s, const ExecNode &n, DeviceTable in, const PhysicalNodePlan *p) { return GpuSortTopNSink(s, n, 0u, 0u, nullptr, p).ExecuteOnTable(std::move(in)); }
DeviceTable GpuSortTopNSink::ExecuteSortOrTopN(ExecRuntimeState &s, const ExecNode &n, const PipelineNodeExecCallback *ccb, const PhysicalNodePlan *p) { return GpuSortTopNSink(s, n, 0u, 0u, nullptr, p).Execute(ccb); }

// --- Pure Deterministic GpuLimitOp ---
LimitOperatorDescriptor GpuLimitOp::Describe(const ExecNode &node) {
    LimitOperatorDescriptor d; d.supports_aqe = false; d.aot_gate_class = node.phys_plan.aot_gate_class; d.data_feature_trust = node.phys_plan.data_feature_trust; return d;
}

DeviceTable GpuLimitOp::ExecuteLimit(ExecRuntimeState &state, const ExecNode &node, const PipelineNodeExecCallback *ccb, const PhysicalNodePlan *plan_opt) {
    const PhysicalNodePlan &plan = plan_opt ? *plan_opt : node.phys_plan;
    ScopedActivePlanGuard plan_guard(state, &plan);
    if (state.forced_variant == "agg.a8_unordered_limit" || state.forced_variant == "sort.tiny_alu_topn")
        throw NotImplementedException("INELIGIBLE_FORCED_VARIANT: " + state.forced_variant + " (retired)");
    if (!node.expressions.empty()) { ScopedActivePlanGuard rp(state, nullptr); return ExecuteLimitPercentNode(state, node); }
    const bool t1 = IsWssTier1Base(state, &plan);
    if (t1 && IsTier2OnlyLimitForcedVariant(state.forced_variant))
        throw NotImplementedException("INELIGIBLE_FORCED_VARIANT: " + state.forced_variant + " (disabled by Tier1Base)");
    if (node.has_limit && node.limit_val == 0LL && (!node.has_offset || node.offset_val >= 0LL) && state.forced_variant.empty())
        return MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id);
    if (node.children.size() == 1u && node.children[0]) {
        DeviceTable fo;
        { ScopedActivePlanGuard rp(state, nullptr); if (ExecuteGroupCapLimit(state, node, ccb, fo)) return fo; }
        const ExecNode *inner = PeelUnaryProjFilter(node.children[0].get());
        switch (inner ? inner->kind : ExecNodeKind::PROJECTION) {
        case ExecNodeKind::ORDER_BY: { ScopedActivePlanGuard rp(state, nullptr); if (ExecuteLimitOverOrderBy(state, node, plan, ccb, fo)) return fo; } break;
        case ExecNodeKind::AGGREGATE:
            { ScopedActivePlanGuard rp(state, nullptr); if (ExecutePartitionedChunkedTopNOverAgg(state, node, fo) || ExecutePartitionedTopNOverDistinctAgg(state, node, fo)) return fo; } break;
        default: break;
        }
    }
    DeviceTable in; bool got_early = false;
    if (node.has_limit && node.limit_val > 0LL && (!node.has_offset || node.offset_val >= 0LL) && node.children.size() == 1u && node.children[0]) {
        const uint64_t off_l = (node.has_offset && node.offset_val > 0LL) ? static_cast<uint64_t>(node.offset_val) : 0ULL;
        const uint64_t target_l = SaturatingAddU64(off_l, static_cast<uint64_t>(node.limit_val));
        if (target_l < std::numeric_limits<uint64_t>::max()) { ScopedActivePlanGuard rp(state, nullptr); got_early = ExecuteMorselScanFilterProjPipeline(state, *node.children[0], in, &node.children[0]->phys_plan, target_l); }
    }
    if (!got_early) in = ExecuteWssChildNode(state, *node.children[0], ccb);
    const uint64_t off = (node.has_offset && node.offset_val > 0LL) ? static_cast<uint64_t>(node.offset_val) : 0ULL;
    const uint64_t lim = (node.has_limit && node.limit_val >= 0LL) ? static_cast<uint64_t>(node.limit_val) : in.row_count;
    if (IsHostBackedTable(in)) {
        if (auto ic = GetHostBackedCollection(state, in)) {
            auto sl = make_shared_ptr<ColumnDataCollection>(state.exec_ctx.client, ic->Types());
            if (off < in.row_count && lim > 0ULL) {
                const uint64_t wend = std::min<uint64_t>(in.row_count, SaturatingAddU64(off, lim));
                ColumnDataScanState ss; ic->InitializeScan(ss); DataChunk ch; ic->InitializeScanChunk(ch); ColumnDataAppendState as; sl->InitializeAppend(as);
                for (uint64_t cur = 0ULL; ic->Scan(ss, ch) && cur < wend;) {
                    const uint64_t csz = static_cast<uint64_t>(ch.size()), cend = cur + csz;
                    if (cend > off) { const uint64_t lo = off > cur ? off - cur : 0ULL, hi = std::min<uint64_t>(csz, wend - cur); if (lo || hi < csz) { ch.Slice(static_cast<idx_t>(lo), static_cast<idx_t>(hi - lo)); ch.Flatten(); } sl->Append(as, ch); }
                    cur = cend;
                }
            }
            return MakeHostBackedTable(state, sl, node.output_bindings);
        }
        EnsureHostTableUploadedToGpu(state, in);
    }
    ScopedStoreRefPinGuard limit_pin(in, nullptr); DeviceTable out = SliceTable(in, off, lim, state.device_id); out.bindings = node.output_bindings; return out;
}

// --- 3-Facet GpuDistinctSink ---
DistinctOperatorDescriptor GpuDistinctSink::Describe(const ExecNode &n) {
    DistinctOperatorDescriptor d; d.dispatch = n.phys_plan.distinct_dispatch; d.strategy = n.phys_plan.agg_strategy;
    d.aot_gate_class = n.phys_plan.aot_gate_class; d.data_feature_trust = n.phys_plan.data_feature_trust; return d;
}
bool GpuDistinctSink::ApplyAqeReplan(const AqeReplanOutcome &o) {
    if (!o.decision.switch_to_partitioned && !(o.agg_strategy_changed && (o.target_agg_strategy == AggStrategy::HashGroupedPartitioned || o.target_agg_strategy == AggStrategy::ChunkedVarcharGrouped))) return false;
    aqe_force_partitioned_ = true; return true;
}
int32_t GpuDistinctSink::SelectNextMode(const DeviceTable &ktbl, uint64_t eff, AqeRuntimeDriver *aqe_opt) {
    EvalAqeBreaker(ObserveRuntime(ktbl, QueryLiveArbitratorHeadroomBytes(state_.device_id)), aqe_opt);
    return SelectDistinctVariantMeasured(state_, phys_plan_, ktbl, eff, aqe_force_partitioned_);
}
void GpuDistinctSink::Finalize(DeviceId dev, TenzzaStream, PipelineBufferRegistry &reg) { PublishIfNeeded(dev, ExecuteOnTable(DrainMorselsToTable()), reg); }
DeviceTable GpuDistinctSink::ExecuteOnTable(DeviceTable in) {
    ScopedActivePlanGuard plan_guard(state_, &phys_plan_);
    const bool hord = !node_.orders.empty(); EnsureHostTableUploadedToGpu(state_, in);
    if (!in.row_count) return MakeEmptyTableFromSchema(node_.output_types, node_.output_bindings, state_.device_id);
    ScopedStoreRefPinGuard dist_pin_guard(in, nullptr);
    if (hord) {
        if (in.has_filter_bitmask) { EnsureCompactedOnGpu(in, state_.device_id); if (!in.row_count) return MakeEmptyTableFromSchema(node_.output_types, node_.output_bindings, state_.device_id); }
        if (in.row_count > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) throw NotImplementedException("DISTINCT ON with ORDER BY exceeds 2B rows on GPU");
        ExecNode sn; sn.kind = ExecNodeKind::ORDER_BY; sn.output_types = (!node_.children.empty() && node_.children[0]) ? node_.children[0]->output_types : node_.output_types;
        sn.output_bindings = in.bindings; sn.phys_plan.execution_tier = EffectiveWssTier(state_, &phys_plan_);
        for (size_t i = 0u; i < node_.orders.size(); ++i) { ExecOrderSpec sp; sp.type = node_.orders[i].type; sp.null_order = node_.orders[i].null_order; sp.expression = node_.orders[i].expression->Copy(); sn.orders.push_back(std::move(sp)); }
        in = GpuSortTopNSink::ExecuteSortOrTopNOnTable(state_, sn, std::move(in));
        if (!in.row_count) return MakeEmptyTableFromSchema(node_.output_types, node_.output_bindings, state_.device_id);
    }
    if (node_.expressions.empty()) { std::vector<idx_t> ac(in.columns.size()); for (idx_t c = 0u; c < in.columns.size(); ++c) ac[c] = c; DeviceTable dd = DeduplicateTableOnGpu(state_, in, ac); dd.bindings = node_.output_bindings; return dd; }
    if (in.has_filter_bitmask) {
        for (size_t i = 0u; i < node_.expressions.size(); ++i) if (node_.expressions[i] && ExprContainsErrorFunction(*node_.expressions[i])) { EnsureCompactedOnGpu(in, state_.device_id); if (!in.row_count) return MakeEmptyTableFromSchema(node_.output_types, node_.output_bindings, state_.device_id); break; }
    }
    DeviceTable ktbl; std::vector<TenzzaAggKeySpec> ksp;
    for (int pass = 0; pass < 2; ++pass) {
        try {
            ScopedActivePlanGuard kp(state_, nullptr); ktbl = DeviceTable(); ktbl.row_count = in.row_count; ktbl.device_id = state_.device_id; ShareFilterBitmaskMeta(in, ktbl); ksp.clear();
            for (size_t i = 0u; i < node_.expressions.size(); ++i) { CheckNonBinaryCollationOrThrow(*node_.expressions[i]); TenzzaAggKeySpec ks{}; ks.col_idx = static_cast<uint32_t>(ktbl.columns.size()); DeviceColumn kc = EvaluateExprOnGpu(state_, in, *node_.expressions[i], ExprLoweringSite::GROUP_BY_KEY); if (kc.logical_type.id() == LogicalTypeId::INTERVAL) kc = MakeTemporalComparisonKey(state_, kc); ktbl.columns.push_back(std::move(kc)); ksp.push_back(ks); }
            break;
        } catch (const OutOfRangeException &) { if (pass != 0 || !in.has_filter_bitmask) throw; EnsureCompactedOnGpu(in, state_.device_id); if (!in.row_count) return MakeEmptyTableFromSchema(node_.output_types, node_.output_bindings, state_.device_id); }
          catch (const ConversionException &) { if (pass != 0 || !in.has_filter_bitmask) throw; EnsureCompactedOnGpu(in, state_.device_id); if (!in.row_count) return MakeEmptyTableFromSchema(node_.output_types, node_.output_bindings, state_.device_id); }
    }
    if (ksp.size() > TENZZA_AGG_MAX_KEYS) { DeviceColumn rk = AssignCompositeGroupIdsHash(state_, ktbl.columns); ktbl.columns.clear(); ktbl.columns.push_back(std::move(rk)); ksp.assign(1u, TenzzaAggKeySpec{}); }
    std::vector<TenzzaAggSpec> as(1u); std::memset(&as[0], 0, sizeof(TenzzaAggSpec)); std::vector<LogicalType> at; std::vector<TenzzaDType> ad;
    if (hord) { as[0].agg_op = TENZZA_AGG_OP_MIN; as[0].value_col_idx = static_cast<uint32_t>(ktbl.columns.size()); ktbl.columns.push_back(gpu_micro::MakeArangeI32(state_, in.row_count)); at.push_back(LogicalType::INTEGER); ad.push_back(TENZZA_DTYPE_I32); }
    else { as[0].agg_op = TENZZA_AGG_OP_COUNT_STAR; at.push_back(LogicalType::BIGINT); ad.push_back(TENZZA_DTYPE_I64); }
    std::vector<uint64_t> av(1u, 0ULL); DeviceBuffer d_rep; std::vector<DeviceColumn> ok, oa; TenzzaAggResultDesc rd{};
    const uint64_t eff = ObserveEffectiveRowsWss(state_, in);
    const int32_t vh = SelectNextMode(ktbl, eff, aqe_driver_opt_);
    RunDistinctAggWithAqeFallback(state_, phys_plan_, ktbl, ksp, as, at, ad, av, eff, vh, !aqe_breaker_triggered_, d_rep, ok, oa, rd);
    if (!rd.out_num_groups) return MakeEmptyTableFromSchema(node_.output_types, node_.output_bindings, state_.device_id);
    DeviceTable out = GatherTable(in, hord ? oa[0].data.As<int32_t>() : d_rep.As<int32_t>(), rd.out_num_groups, false, state_.device_id);
    out.bindings = node_.output_bindings; return out;
}

// Single exhaustive switch over plan::DistinctDispatchKind.
DeviceTable GpuDistinctSink::Execute(const PipelineNodeExecCallback *ccb) {
    ScopedActivePlanGuard plan_guard(state_, &phys_plan_);
    active_dispatch_ = ResolveDistinctDispatch(node_, phys_plan_);
    bool ok = false; DeviceTable po;
    switch (active_dispatch_) {
    case DistinctDispatchKind::StandardDistinct:
        if (node_.orders.empty() && ExecutePlainDistinctAsFusedAgg(state_, node_, phys_plan_, po)) return po;
        ok = true; break;
    case DistinctDispatchKind::OrderedDistinctOn:
    case DistinctDispatchKind::ArgMaxDistinctOn:
        if (node_.orders.empty()) throw InternalException("[OWNER:OPTIMIZER_ROUTE] Ordered/ArgMax distinct dispatch requires non-empty ORDER BY");
        ok = true; break;
    case DistinctDispatchKind::DistinctLimitStream:
        if (node_.kind == ExecNodeKind::LIMIT) return GpuLimitOp::ExecuteLimit(state_, node_, ccb, &phys_plan_);
        if (node_.orders.empty() && ExecutePlainDistinctAsFusedAgg(state_, node_, phys_plan_, po)) return po;
        ok = true; break;
    }
    if (!ok) throw InternalException("[OWNER:OPTIMIZER_ROUTE] Unhandled DistinctDispatchKind in GpuDistinctSink");
    return ExecuteOnTable(ExecuteWssChildNode(state_, *node_.children[0], ccb));
}
DeviceTable GpuDistinctSink::ExecuteDistinct(ExecRuntimeState &s, const ExecNode &n, const PipelineNodeExecCallback *ccb, const PhysicalNodePlan *p) { return GpuDistinctSink(s, n, 0u, 0u, nullptr, p).Execute(ccb); }

// --- 3-Facet GpuWindowSink ---
WindowOperatorDescriptor GpuWindowSink::Describe(const ExecNode &n) {
    WindowOperatorDescriptor d; d.dispatch = n.phys_plan.window_dispatch; d.strategy = n.phys_plan.window_strategy;
    d.aot_gate_class = n.phys_plan.aot_gate_class; d.data_feature_trust = n.phys_plan.data_feature_trust; return d;
}
bool GpuWindowSink::ApplyAqeReplan(const AqeReplanOutcome &o) {
    if (!o.decision.switch_to_partitioned) return false;
    aqe_decision_.use_partitioned = true; active_dispatch_ = WindowDispatchKind::PartitionedWindow; return true;
}
AqePartitionModeDecision GpuWindowSink::SelectNextMode(const DeviceTable &in, uint64_t sc, uint64_t hb, bool retry, bool spill, uint64_t hr, AqeRuntimeDriver *aqe_opt) {
    const bool pp = phys_plan_.cost_selected && (phys_plan_.window_strategy == WindowStrategy::ScratchPartitioned || phys_plan_.window_dispatch == WindowDispatchKind::PartitionedWindow);
    aqe_decision_ = AqeRuntimeDriver::SelectAqeWindowMode(in.row_count, sc, hr, hb, pp, retry, spill, phys_plan_.pipeline_stage_id, nullptr);
    EvalAqeBreaker(ObserveRuntime(in, hr), aqe_opt); return aqe_decision_;
}
void GpuWindowSink::Finalize(DeviceId dev, TenzzaStream, PipelineBufferRegistry &reg) { DeviceTable in = DrainMorselsToTable(); PublishIfNeeded(dev, ExecuteOnTable(in), reg); }
DeviceTable GpuWindowSink::ExecuteOnTable(DeviceTable &in) {
    ScopedActivePlanGuard plan_guard(state_, &phys_plan_);
    active_dispatch_ = ResolveWindowDispatch(state_, node_, phys_plan_);
    if (node_.kind != ExecNodeKind::WINDOW) throw InternalException("[OWNER:OPTIMIZER_ROUTE] Window dispatch requires WINDOW node");
    EnsureHostTableUploadedToGpu(state_, in); EnsureCompactedOnGpu(in, state_.device_id);
    const uint64_t hr = QueryLiveArbitratorHeadroomBytes(state_.device_id);
    const uint64_t sc = ops_detail::EstimateWindowScratchBytes(node_, &in, nullptr, in.row_count, false, IsWssTier1Base(state_, &phys_plan_));
    (void)SelectNextMode(in, sc, SaturatingMulU64(in.row_count, 16ULL), false, false, hr, aqe_driver_opt_);
    const bool aqe_force_part = aqe_breaker_triggered_ && aqe_decision_.use_partitioned;
    switch (active_dispatch_) {
    case WindowDispatchKind::QualifyTopK:
    case WindowDispatchKind::StandardWindow:
    case WindowDispatchKind::HashFastWindow:
    case WindowDispatchKind::PartitionedWindow:
    case WindowDispatchKind::FramedDistinctWindow:
        { ScopedActivePlanGuard rp(state_, nullptr); return ExecuteWindowExtNodeWithInput(state_, node_, in, &phys_plan_, aqe_force_part); }
    }
    throw InternalException("[OWNER:OPTIMIZER_ROUTE] Unhandled WindowDispatchKind in GpuWindowSink");
}
// Single exhaustive switch over plan::WindowDispatchKind.
DeviceTable GpuWindowSink::Execute(const PipelineNodeExecCallback *ccb) {
    ScopedActivePlanGuard plan_guard(state_, &phys_plan_);
    active_dispatch_ = ResolveWindowDispatch(state_, node_, phys_plan_);
    bool ok_win = false;
    switch (active_dispatch_) {
    case WindowDispatchKind::QualifyTopK:
        if (node_.kind == ExecNodeKind::FILTER) {
            DeviceTable qout; ScopedActivePlanGuard rp(state_, nullptr);
            if (ExecutePartitionedQualifyFilterNode(state_, node_, qout, &phys_plan_)) return qout;
            return scan_source_detail::ExecuteUnifiedFilterNodeWithCb(state_, node_, ccb);
        }
        if (node_.kind != ExecNodeKind::WINDOW) throw InternalException("[OWNER:OPTIMIZER_ROUTE] QualifyTopK dispatch requires FILTER or WINDOW node");
        ok_win = true; break;
    case WindowDispatchKind::StandardWindow:
    case WindowDispatchKind::HashFastWindow:
    case WindowDispatchKind::PartitionedWindow:
    case WindowDispatchKind::FramedDistinctWindow:
        if (node_.kind != ExecNodeKind::WINDOW) throw InternalException("[OWNER:OPTIMIZER_ROUTE] Window dispatch requires WINDOW node");
        ok_win = true; break;
    }
    if (!ok_win) throw InternalException("[OWNER:OPTIMIZER_ROUTE] Unhandled WindowDispatchKind in GpuWindowSink");
    DeviceTable in = ExecuteWssChildNode(state_, *node_.children[0], ccb);
    return ExecuteOnTable(in);
}
DeviceTable GpuWindowSink::ExecuteWindow(ExecRuntimeState &s, const ExecNode &n, const PipelineNodeExecCallback *ccb, const PhysicalNodePlan *p) { return GpuWindowSink(s, n, 0u, 0u, nullptr, p).Execute(ccb); }

// --- 3-Facet GpuSetOpSink ---
namespace {

inline bool SameBaseStoreRefCol(const DeviceColumn &a, const DeviceColumn &b) {
    return a.IsGpuColumnStoreRef() && b.IsGpuColumnStoreRef() && a.storage_kind == b.storage_kind && a.dtype == b.dtype &&
           a.ref_table_hash != 0ULL && a.ref_table_hash == b.ref_table_hash && a.ref_table_rows == b.ref_table_rows &&
           a.ref_col_idx == b.ref_col_idx && !a.indexed_allow_null_sentinel && !b.indexed_allow_null_sentinel;
}

bool LowerSharedVarcharKeyToU32SetOp(ExecRuntimeState &state, const DeviceColumn &lcol, const DeviceColumn &rcol,
                                     DeviceColumn &lu32_out, DeviceColumn &ru32_out) {
    if (lcol.dtype != TENZZA_DTYPE_VARCHAR || rcol.dtype != TENZZA_DTYPE_VARCHAR) return false;
    if (BindSharedDictJoinKeyAsU32(state, lcol, rcol, TENZZA_JOIN_CMP_EQ, lu32_out, ru32_out)) return true;
    if (!SameBaseStoreRefCol(lcol, rcol) || lcol.storage_kind != TENZZA_STORAGE_VARCHAR_NATIVE_REF ||
        !ast_analysis::HasBinaryVarcharCollation(lcol.logical_type) || SaturatingAddU64(lcol.row_count, rcol.row_count) < 16000000ULL) return false;
    const auto &sapi = GetStringExprEngineApi(); const auto &papi = GetPrimitivesApi();
    if (!sapi.HasTransientDictApi() || !papi.library_loaded || !papi.device_free) return false;
    auto extract_codes = [&](const DeviceColumn &src, DeviceColumn &u32_out, uint32_t &card_out) -> bool {
        card_out = 0u; TenzzaTransientDictOpDesc id_op{}; id_op.op_kind = TENZZA_TDICT_OP_IDENTITY;
        TenzzaColumnView sv = src.MakeViewAllowIndexed(), dv{}; uint8_t owns = 0u;
        const int32_t rc = sapi.expr_eval_transient_dict_string(&sv, &id_op, 1u, 1u, &dv, &owns, state.device_id);
        if (dv.d_data) (void)papi.device_free(dv.d_data, state.device_id);
        if (dv.d_offs) (void)papi.device_free(dv.d_offs, state.device_id);
        if (dv.d_lens) (void)papi.device_free(dv.d_lens, state.device_id);
        if (dv.d_valid_bits) (void)papi.device_free(dv.d_valid_bits, state.device_id);
        if (dv.d_dict_valid_bits) (void)papi.device_free(const_cast<uint64_t *>(dv.d_dict_valid_bits), state.device_id);
        if (rc != TENZZA_EXPR_OK || !dv.dict_is_canonical || !owns || (src.row_count > 0ULL && !dv.d_dict_codes)) {
            if (owns && dv.d_dict_codes) (void)papi.device_free(const_cast<uint32_t *>(dv.d_dict_codes), state.device_id);
            return false;
        }
        card_out = dv.dict_cardinality;
        DeviceColumn c; c.logical_type = LogicalType::UINTEGER; c.dtype = TENZZA_DTYPE_U32; c.row_count = src.row_count;
        c.byte_count = SaturatingMulU64(src.row_count, sizeof(uint32_t)); c.device_id = state.device_id; c.storage_kind = TENZZA_STORAGE_FLAT; c.has_nulls = false;
        if (src.row_count > 0ULL) c.data = DeviceBuffer::Adopt(const_cast<uint32_t *>(dv.d_dict_codes), c.byte_count, state.device_id);
        if (dv.has_nulls != 0u && src.row_count > 0ULL) {
            gpu_micro::GpuProg p; const uint8_t r0 = p.In(c);
            DeviceColumn nn = p.Run(state, p.Bin(TENZZA_EOP_NOT_EQUAL, r0, p.Const(TENZZA_DTYPE_U32, static_cast<int64_t>(0xFFFFFFFFu)), TENZZA_DTYPE_BOOL), TENZZA_DTYPE_BOOL, LogicalType::BOOLEAN);
            c.valid_bits = PackBoolColumnToBitmaskOnGpu(nn, state.device_id); c.has_nulls = true; state.RecordKernelLaunch(1ULL);
        }
        u32_out = std::move(c); return true;
    };
    uint32_t lc = 0u, rc = 0u; DeviceColumn lu, ru;
    if (!extract_codes(lcol, lu, lc) || !extract_codes(rcol, ru, rc) || lc != rc) return false;
    lu32_out = std::move(lu); ru32_out = std::move(ru); return true;
}

DeviceColumn ComposeSharedStoreRefSetOpOutput(ExecRuntimeState &state, const DeviceColumn &lcol, const DeviceColumn &rcol,
                                              const DeviceColumn &is_lhs, const DeviceColumn &lidx, const DeviceColumn &ridx, uint64_t out_n) {
    auto map_base = [&](const DeviceColumn &col, const DeviceColumn &idx) -> DeviceColumn {
        if (!col.IsIndexedStoreRef()) return ShareColumn(idx);
        DeviceColumn rc_col; rc_col.logical_type = LogicalType::INTEGER; rc_col.dtype = TENZZA_DTYPE_I32;
        rc_col.row_count = col.row_count; rc_col.device_id = state.device_id; rc_col.data = col.indexed_row_ids.Share();
        return GatherColumn(rc_col, idx.data.As<int32_t>(), out_n, true, state.device_id);
    };
    DeviceColumn base_rids = MuxColumnsOnBoolOnGpu(state, is_lhs, map_base(lcol, lidx), map_base(rcol, ridx), LogicalType::INTEGER);
    DeviceColumn out = MakeStoreRefColumn(lcol.logical_type, lcol.dtype, lcol.storage_kind, lcol.ref_table_hash,
                                          lcol.ref_table_rows, lcol.ref_col_idx, lcol.has_nulls || rcol.has_nulls, state.device_id);
    out.row_count = out_n; out.indexed_row_ids = std::move(base_rids.data); out.indexed_allow_null_sentinel = false; return out;
}

DeviceTable MaterializeSetOpResultFromSideIds(ExecRuntimeState &state, const ExecNode &node, const DeviceTable &lhs, const DeviceTable &rhs,
                                              DeviceBuffer &&d_side, DeviceBuffer &&d_ids, uint64_t out_n) {
    const size_t ncols = node.output_types.size();
    if (!out_n) return MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id);
    DeviceColumn sc; sc.logical_type = LogicalType::UTINYINT; sc.dtype = TENZZA_DTYPE_U8; sc.row_count = out_n; sc.device_id = state.device_id; sc.data = std::move(d_side);
    DeviceColumn rc = gpu_micro::WrapI32Buf(std::move(d_ids), out_n, state.device_id);
    DeviceColumn is_lhs = gpu_micro::EvalConstOrCastOp(state, sc, TENZZA_EOP_EQUAL, TENZZA_DTYPE_U8, 0LL, TENZZA_DTYPE_BOOL, LogicalType::BOOLEAN);
    auto mask_idx = [&](bool on_lhs) {
        gpu_micro::GpuProg p; const uint8_t rb = p.In(is_lhs), ri = p.In(rc), rn = p.I32(-1);
        return p.Run(state, on_lhs ? p.Sel(rb, ri, rn, TENZZA_DTYPE_I32) : p.Sel(rb, rn, ri, TENZZA_DTYPE_I32), TENZZA_DTYPE_I32, LogicalType::INTEGER);
    };
    DeviceColumn lidx = mask_idx(true), ridx = mask_idx(false);
    DeviceTable out; out.row_count = out_n; out.device_id = state.device_id; out.bindings = node.output_bindings; out.columns.reserve(ncols);
    for (size_t c = 0u; c < ncols; ++c) {
        if (SameBaseStoreRefCol(lhs.columns[c], rhs.columns[c]) && lhs.columns[c].dtype == TENZZA_DTYPE_VARCHAR)
            out.columns.push_back(ComposeSharedStoreRefSetOpOutput(state, lhs.columns[c], rhs.columns[c], is_lhs, lidx, ridx, out_n));
        else if (!rhs.row_count && lhs.columns[c].dtype == TENZZA_DTYPE_VARCHAR && lhs.columns[c].IsStoreRef())
            out.columns.push_back(GatherColumn(lhs.columns[c], lidx.data.As<int32_t>(), out_n, false, state.device_id));
        else if (!lhs.row_count && rhs.columns[c].dtype == TENZZA_DTYPE_VARCHAR && rhs.columns[c].IsStoreRef())
            out.columns.push_back(GatherColumn(rhs.columns[c], ridx.data.As<int32_t>(), out_n, false, state.device_id));
        else {
            DeviceColumn lg = GatherColumn(lhs.columns[c], lidx.data.As<int32_t>(), out_n, true, state.device_id);
            DeviceColumn rg = GatherColumn(rhs.columns[c], ridx.data.As<int32_t>(), out_n, true, state.device_id);
            out.columns.push_back(MuxColumnsOnBoolOnGpu(state, is_lhs, lg, rg, node.output_types[c]));
        }
    }
    return out;
}

void RunSingleSetOpDispatch(ExecRuntimeState &state, const ExecNode &node, TenzzaSetOpKind kind, const DeviceTable &lhs,
                            const DeviceTable &rhs, DeviceTable &lk, DeviceTable &rk, DeviceBuffer &d_side_out, DeviceBuffer &d_ids_out, uint64_t &out_n_out) {
    const size_t ncols = node.output_types.size(); const uint64_t cap = SaturatingAddU64(lhs.row_count, rhs.row_count);
    TenzzaSetOpSpec spec{}; spec.setop_kind = static_cast<int32_t>(kind);
    d_side_out.Allocate(std::max<uint64_t>(1ULL, cap), state.device_id);
    d_ids_out.Allocate(SaturatingMulU64(std::max<uint64_t>(1ULL, cap), sizeof(uint32_t)), state.device_id);
    TenzzaSetOpResult res{}; res.capacity_rows = cap; res.d_out_side = d_side_out.As<uint8_t>(); res.d_out_row_ids = d_ids_out.As<uint32_t>();
    EnsureTableFlatOnGpu(lk, state.device_id); EnsureTableFlatOnGpu(rk, state.device_id);
    for (size_t c = 0u; c < ncols; ++c) {
        if (lk.columns[c].IsNativeNested()) { lk.columns[c] = EncodeNativeNestedSortKeyOnGpu(lk.columns[c], state.device_id); rk.columns[c] = EncodeNativeNestedSortKeyOnGpu(rk.columns[c], state.device_id); }
        else if (node.output_types[c].id() == LogicalTypeId::INTERVAL) { lk.columns[c] = MakeTemporalComparisonKey(state, lk.columns[c]); rk.columns[c] = MakeTemporalComparisonKey(state, rk.columns[c]); }
    }
    if (ncols > TENZZA_WINDOW_MAX_KEYS) {
        vector<LogicalType> ct; for (size_t c = 0u; c < ncols; ++c) ct.push_back(lk.columns[c].logical_type);
        std::vector<DeviceTable> parts; parts.push_back(std::move(lk)); parts.push_back(std::move(rk));
        DeviceTable all = ConcatDeviceTablesOnGpu(state, parts, ct, node.output_bindings);
        DeviceTable codes; codes.row_count = cap; codes.device_id = state.device_id; codes.columns.push_back(RankCompositeKeys(state, all.columns, {}));
        lk = SliceTable(codes, 0, lhs.row_count, state.device_id); rk = SliceTable(codes, lhs.row_count, rhs.row_count, state.device_id);
    }
    spec.num_cols = static_cast<uint32_t>(lk.columns.size()); std::vector<TenzzaColumnView> lv, rv;
    DispatchSetOp(lk.BuildTableDesc(lv), rk.BuildTableDesc(rv), spec, res, state.device_id);
    state.RecordVariant("setop.native_gpu", "native_set_op"); state.RecordKernelLaunch(1ULL); out_n_out = res.out_row_count;
}

bool ExecutePartitionedVarcharSetOp(ExecRuntimeState &state, const ExecNode &node, const PhysicalNodePlan &plan,
                                    TenzzaSetOpKind kind, const DeviceTable &lhs, const DeviceTable &rhs,
                                    DeviceTable &out_table, bool has_varchar, bool record_aqe, const char *from_strat) {
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    const size_t ncols = node.output_types.size();
    const uint64_t total_n = SaturatingAddU64(lhs.row_count, rhs.row_count), max_i32 = static_cast<uint64_t>(std::numeric_limits<int32_t>::max());
    if (!papi.library_loaded || !papi.select_nonzero || !ncols || ncols > 32u || !total_n || lhs.row_count > max_i32 || rhs.row_count > max_i32) return false;
    for (size_t c = 0u; c < ncols; ++c) if (lhs.columns[c].IsNativeNested() || node.output_types[c].id() == LogicalTypeId::INTERVAL) return false;
    const uint64_t hr = QueryLiveArbitratorHeadroomBytes(state.device_id);
    const uint64_t est_b = SaturatingMulU64(total_n, has_varchar ? 160ULL : 40ULL);
    const uint64_t avail_b = (hr == plan::MemoryBoundedPolicy::kHeadroomUnknown) ? (4ULL << 30) : ((hr == 0ULL) ? 0ULL : std::max<uint64_t>(64ULL << 20, hr / 2ULL));
    uint32_t np = (avail_b == 0ULL) ? 64u : CeilDivClampU32(est_b, std::max<uint64_t>(64ULL << 20, avail_b), 4u, 64u);
    np = std::max<uint32_t>(np, has_varchar ? 8u : 4u);
    if (total_n > 32000000ULL) np = std::max<uint32_t>(np, has_varchar ? 16u : 8u);
    if (total_n > 80000000ULL && has_varchar) np = std::max<uint32_t>(np, 32u);
    uint32_t p2 = 4u; while (p2 < np && p2 < 64u) p2 <<= 1u; np = p2;

    ScopedStoreRefPinGuard pin_l(lhs, nullptr), pin_r(rhs, nullptr);
    vector<unique_ptr<Expression>> ref_exprs; std::vector<const Expression *> kexprs;
    ref_exprs.reserve(ncols); kexprs.reserve(ncols);
    for (size_t c = 0u; c < ncols; ++c) { ref_exprs.push_back(make_uniq<BoundReferenceExpression>(node.output_types[c], c)); kexprs.push_back(ref_exprs.back().get()); }
    DeviceColumn l_part, r_part;
    if ((lhs.row_count > 0ULL && !ComputeChunkedPartitionIdsU8OnGpu(state, lhs, kexprs, np, l_part)) ||
        (rhs.row_count > 0ULL && !ComputeChunkedPartitionIdsU8OnGpu(state, rhs, kexprs, np, r_part))) return false;
    if (record_aqe) EmitWssAqeTrigger(state.profiler, plan.pipeline_stage_id, "LiveVramHeadroom", from_strat, "PartitionedSetOp", total_n, "AqeReason::LiveVramHeadroom (parts=" + std::to_string(np) + ")");

    DeviceBuffer d_tmp_ids; std::vector<DeviceTable> out_parts; out_parts.reserve(np); uint64_t total_out_n = 0ULL;
    for (uint32_t p = 0u; p < np; ++p) {
        CheckQueryCancelled(state.exec_ctx.client);
        const uint64_t ln = lhs.row_count ? SelectPartitionRowIdsReuseOnGpu(state, l_part, p, lhs.row_count, d_tmp_ids, "PartitionedSetOp:lhs_sel") : 0ULL;
        if ((kind == TENZZA_SETOP_INTERSECT || kind == TENZZA_SETOP_INTERSECT_ALL || kind == TENZZA_SETOP_EXCEPT || kind == TENZZA_SETOP_EXCEPT_ALL) && !ln) continue;
        DeviceTable lp = ln ? GatherTable(lhs, d_tmp_ids.As<int32_t>(), ln, false, state.device_id) : MakeEmptyTableFromSchema(node.output_types, lhs.bindings, state.device_id);
        const uint64_t rn = rhs.row_count ? SelectPartitionRowIdsReuseOnGpu(state, r_part, p, rhs.row_count, d_tmp_ids, "PartitionedSetOp:rhs_sel") : 0ULL;
        if (((kind == TENZZA_SETOP_INTERSECT || kind == TENZZA_SETOP_INTERSECT_ALL) && !rn) || (!ln && !rn)) continue;
        DeviceTable rp = rn ? GatherTable(rhs, d_tmp_ids.As<int32_t>(), rn, false, state.device_id) : MakeEmptyTableFromSchema(node.output_types, rhs.bindings, state.device_id);
        d_tmp_ids.Reset();
        DeviceTable lk = ShareTable(lp), rk = ShareTable(rp); DeviceBuffer d_side_p, d_ids_p; uint64_t out_n_p = 0ULL;
        RunSingleSetOpDispatch(state, node, kind, lp, rp, lk, rk, d_side_p, d_ids_p, out_n_p); lk = DeviceTable(); rk = DeviceTable();
        if (!out_n_p) continue;
        DeviceTable op = MaterializeSetOpResultFromSideIds(state, node, lp, rp, std::move(d_side_p), std::move(d_ids_p), out_n_p);
        total_out_n += op.row_count; out_parts.push_back(std::move(op));
    }
    l_part = DeviceColumn(); r_part = DeviceColumn(); d_tmp_ids.Reset();
    if (out_parts.empty() || !total_out_n) { out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id); return true; }
    out_table = (out_parts.size() == 1u) ? std::move(out_parts[0]) : ConcatDeviceTablesOnGpu(state, out_parts, node.output_types, node.output_bindings);
    return true;
}

} // namespace

SetOpOperatorDescriptor GpuSetOpSink::Describe(const ExecNode &n) {
    SetOpOperatorDescriptor d; d.dispatch = n.phys_plan.setop_dispatch;
    d.aot_gate_class = n.phys_plan.aot_gate_class; d.data_feature_trust = n.phys_plan.data_feature_trust; return d;
}
bool GpuSetOpSink::ApplyAqeReplan(const AqeReplanOutcome &o) {
    if (!o.decision.switch_to_partitioned) return false;
    aqe_decision_.use_partitioned = true; active_dispatch_ = SetOpDispatchKind::PartitionedSetOp; return true;
}
AqePartitionModeDecision GpuSetOpSink::SelectNextMode(const DeviceTable &lhs, const DeviceTable &rhs, uint64_t sc, uint64_t hr, AqeRuntimeDriver *aqe_opt) {
    aqe_decision_ = AqeRuntimeDriver::SelectAqeSetOpMode(SaturatingAddU64(lhs.row_count, rhs.row_count), sc, hr, phys_plan_.pipeline_stage_id, nullptr);
    EvalAqeBreaker(ObserveRuntimePair(lhs, rhs, hr), aqe_opt); return aqe_decision_;
}
void GpuSetOpSink::Finalize(DeviceId dev, TenzzaStream, PipelineBufferRegistry &reg) { PublishIfNeeded(dev, DrainMorselsToTable(), reg); }

// Single exhaustive switch over plan::SetOpDispatchKind.
DeviceTable GpuSetOpSink::Execute(const PipelineNodeExecCallback *ccb) {
    ScopedActivePlanGuard plan_guard(state_, &phys_plan_);
    DeviceTable lhs = ExecuteWssChildNode(state_, *node_.children[0], ccb); EnsureHostTableUploadedToGpu(state_, lhs);
    ScopedStoreRefPinGuard setop_pin_l(lhs, nullptr);
    DeviceTable rhs = ExecuteWssChildNode(state_, *node_.children[1], ccb); EnsureHostTableUploadedToGpu(state_, rhs);
    ScopedStoreRefPinGuard setop_pin_r(rhs, nullptr);
    EnsureCompactedOnGpu(lhs, state_.device_id); EnsureCompactedOnGpu(rhs, state_.device_id);
    const size_t ncols = node_.output_types.size();
    if (!ncols || lhs.columns.size() != ncols || rhs.columns.size() != ncols)
        throw InternalException("[OWNER:PLANNER_LOWER] Set operation input and output widths do not match");
    for (size_t c = 0u; c < ncols; ++c) {
        CheckNonBinaryCollationInTypeOrThrow(node_.output_types[c]);
        if (lhs.columns[c].logical_type != node_.output_types[c]) lhs.columns[c] = CastColumnOnGpu(state_, lhs.columns[c], node_.output_types[c]);
        if (rhs.columns[c].logical_type != node_.output_types[c]) rhs.columns[c] = CastColumnOnGpu(state_, rhs.columns[c], node_.output_types[c]);
    }
    TenzzaSetOpKind kind = TENZZA_SETOP_UNION;
    if (!TryMapSetOpKind(node_.original_type, node_.setop_all, kind)) throw NotImplementedException("Unsupported SQL set operation kind");
    const bool t1 = IsWssTier1Base(state_, &phys_plan_);
    const uint64_t hr = QueryLiveArbitratorHeadroomBytes(state_.device_id);
    active_dispatch_ = ResolveSetOpDispatch(state_, phys_plan_, kind);

    auto run_general_or_partitioned = [&](bool allow_u32_lower, bool force_part) -> DeviceTable {
        DeviceTable lk = ShareTable(lhs), rk = ShareTable(rhs);
        bool any_input_varchar = false, any_remaining_varchar = false;
        for (size_t c = 0u; c < ncols; ++c) {
            if (lhs.columns[c].dtype != TENZZA_DTYPE_VARCHAR) continue;
            any_input_varchar = true; DeviceColumn lu32, ru32;
            if (allow_u32_lower && !t1 && LowerSharedVarcharKeyToU32SetOp(state_, lhs.columns[c], rhs.columns[c], lu32, ru32)) { lk.columns[c] = std::move(lu32); rk.columns[c] = std::move(ru32); }
            else any_remaining_varchar = true;
        }
        const uint64_t cap = SaturatingAddU64(lhs.row_count, rhs.row_count);
        const SetOpDispatchKind prev_dispatch = active_dispatch_;
        const AqePartitionModeDecision sdec = SelectNextMode(lhs, rhs, SaturatingMulU64(cap, any_remaining_varchar ? 160ULL : 40ULL), hr, aqe_driver_opt_);
        const bool hr_known = (hr != plan::MemoryBoundedPolicy::kHeadroomUnknown);
        const bool v_part = any_remaining_varchar && cap > 2097152ULL && (cap > 4000000ULL || (hr_known && (hr == 0ULL || SaturatingMulU64(cap, 160ULL) > hr / 3ULL)));
        const bool f_part = !any_remaining_varchar && cap > 4000000ULL && hr_known && (hr == 0ULL || SaturatingMulU64(cap, 40ULL) > hr);
        const bool emit_part_aqe = !force_part && !aqe_breaker_triggered_ && prev_dispatch != SetOpDispatchKind::PartitionedSetOp;
        if (force_part || v_part || f_part || (sdec.use_partitioned && cap > 2097152ULL)) {
            lk = DeviceTable(); rk = DeviceTable(); DeviceTable pout;
            if (ExecutePartitionedVarcharSetOp(state_, node_, phys_plan_, kind, lhs, rhs, pout, any_input_varchar, emit_part_aqe, ToString(prev_dispatch))) return pout;
            lk = ShareTable(lhs); rk = ShareTable(rhs);
        }
        DeviceBuffer d_side, d_ids; uint64_t out_n = 0ULL;
        try { RunSingleSetOpDispatch(state_, node_, kind, lhs, rhs, lk, rk, d_side, d_ids, out_n); }
        catch (const FlatVarcharOverflowException &) {
            lk = DeviceTable(); rk = DeviceTable(); d_side.Reset(); d_ids.Reset(); DeviceTable pout;
            if (any_remaining_varchar && ExecutePartitionedVarcharSetOp(state_, node_, phys_plan_, kind, lhs, rhs, pout, true, !aqe_breaker_triggered_ && prev_dispatch != SetOpDispatchKind::PartitionedSetOp, ToString(prev_dispatch))) return pout;
            throw;
        }
        lk = DeviceTable(); rk = DeviceTable();
        return MaterializeSetOpResultFromSideIds(state_, node_, lhs, rhs, std::move(d_side), std::move(d_ids), out_n);
    };

    switch (active_dispatch_) {
    case SetOpDispatchKind::UnionAllIndexedPreserve: {
        if (kind != TENZZA_SETOP_UNION_ALL) throw InternalException("[OWNER:OPTIMIZER_ROUTE] UnionAllIndexedPreserve dispatch requires UNION ALL");
        std::vector<DeviceTable> parts; parts.push_back(std::move(lhs)); parts.push_back(std::move(rhs));
        DeviceTable out = ConcatDeviceTablesOnGpu(state_, parts, node_.output_types, node_.output_bindings);
        state_.RecordVariant("setop.native_gpu", "native_set_op"); return out;
    }
    case SetOpDispatchKind::PartitionedSetOp: return run_general_or_partitioned(false, true);
    case SetOpDispatchKind::ZeroUnpackVNativeSetOp:
    case SetOpDispatchKind::StandardSetOp: return run_general_or_partitioned(!t1, false);
    }
    throw InternalException("[OWNER:OPTIMIZER_ROUTE] Unhandled SetOpDispatchKind in GpuSetOpSink");
}

DeviceTable GpuSetOpSink::ExecuteSetOp(ExecRuntimeState &s, const ExecNode &n, const PipelineNodeExecCallback *ccb, const PhysicalNodePlan *p) { return GpuSetOpSink(s, n, 0u, 0u, nullptr, p).Execute(ccb); }

namespace ops_detail {
DeviceTable ExecuteSortOrTopNOnTable(ExecRuntimeState &state, const ExecNode &node, DeviceTable input) {
    return GpuSortTopNSink::ExecuteSortOrTopNOnTable(state, node, std::move(input));
}
} // namespace ops_detail

DeviceTable ExecuteSortOrTopNNodeOnTable(ExecRuntimeState &state, const ExecNode &node, DeviceTable input) {
    return GpuSortTopNSink::ExecuteSortOrTopNOnTable(state, node, std::move(input));
}

} // namespace tenzza
} // namespace duckdb
