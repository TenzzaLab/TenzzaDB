// SPDX-License-Identifier: Apache-2.0 AND LicenseRef-MITNAR-1.0
// Original code: Apache-2.0. Stamped scalar dictionary streaming yield changes: MITNAR-1.0, TenzzaLab 2026.
// Complete Native 23-ExecNodeKind GPU Pipeline Executor (Slice S-4F1):
//   - Executes ALL 23 ExecNodeKinds (0..22) natively via unified push-based operators
//     (GpuScanSource, GpuAggSink, GpuHashBuildSink/GpuJoinProbeOp/DelimDistinctSink,
//     MaterializedCteSink/CteRefSource/DelimGetSource, GpuSortTopNSink/GpuLimitOp/
//     GpuDistinctSink/GpuWindowSink/GpuSetOpSink); ZERO legacy stage adapter bridge.
//   - Per-query PipelineStreamContext (StreamRing) + ref-counted PipelineBufferRegistry
//     + AqeRuntimeDriver + zero-leak GpuVramBudgetExceeded handling.
// Strict -std=c++11; ZERO optimizer/ includes; ZERO stream-0 syncs; ZERO TLS;
// ZERO mutable statics; ZERO SC-07 tier-flag tokens; ZERO SC-08 violations.

#include "executor/pipeline_executor.hpp"

#include "executor/dag_cte_cache.hpp"
#include "executor/expr_eval.hpp"
#include "executor/gpu_scheduler_adapter.hpp"
#include "executor/ops_agg_dict_lift.hpp"
#include "executor/ops_agg_distinct_ext.hpp"
#include "executor/ops_agg_partitioned_distinct.hpp"
#include "executor/operators/agg_sink.hpp"
#include "executor/operators/cte_delim_sink.hpp"
#include "executor/operators/fused_stage_op.hpp"
#include "executor/operators/join_sink_probe.hpp"
#include "executor/operators/scan_source.hpp"
#include "executor/operators/window_sort_setop_sink.hpp"
#include "executor/result_emit.hpp"
#include "plan/exec_ir.hpp"
#include "planner/dict_peel_and_weighted_plan.hpp"
#include "planner/expr_ast_analysis.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/main/client_context.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace duckdb {
namespace tenzza {

bool DrainHostBackedTableToCollection(const ExecRuntimeState &state, const DeviceTable &tbl,
                                      ColumnDataCollection &dst);

namespace scan_source_detail {
DeviceTable ExecuteUnifiedFilterNodeWithCb(ExecRuntimeState &state, const ExecNode &node,
                                           const PipelineNodeExecCallback *child_cb);
DeviceTable ExecuteUnifiedProjectionNodeWithCb(ExecRuntimeState &state, const ExecNode &node,
                                               const PipelineNodeExecCallback *child_cb);
} // namespace scan_source_detail

namespace {

inline uint32_t ClampStreamCount(uint32_t n) { return n <= 1u ? 1u : (n > 3u ? 3u : n); }

bool NeedsMultiStreamRing(const ClientContext &client, const GpuPipelineGraph &graph,
                          const ExecNode *root_opt) {
    if (scan_source_detail::ReadConfiguredMorselRows(client) > 0ULL) return true;
    if (root_opt != nullptr && root_opt->phys_plan.use_morsel_streaming) return true;
    for (size_t i = 0u; i < graph.stages.size(); ++i) {
        const GpuPipelineStage &st = graph.stages[i];
        for (size_t j = 0u; j < st.physical_nodes.size(); ++j)
            if (st.physical_nodes[j] && st.physical_nodes[j]->use_morsel_streaming) return true;
        for (size_t j = 0u; j < st.nodes.size(); ++j)
            if (st.nodes[j] && st.nodes[j]->phys_plan.use_morsel_streaming) return true;
    }
    const char *eb = std::getenv("TENZZA_VRAM_BUDGET_MB");
    return eb != nullptr && eb[0] != '\0';
}

bool DetectVramPrecheckSkipped(const GpuPipelineGraph &graph, const ExecNode *root_opt,
                               uint64_t &req_out, std::string &reason_out) {
    req_out = graph.total_estimated_vram_bytes; reason_out.clear();
    auto check_plan = [&](const PhysicalNodePlan *p) -> bool {
        if (!p || !p->skip_gpu_over_vram) return false;
        req_out = std::max<uint64_t>(req_out, p->estimated_vram_bytes);
        reason_out = "VRAM_PRECHECK_SKIPPED_INDIVISIBLE_BREAKER";
        return true;
    };
    if (root_opt != nullptr && check_plan(&root_opt->phys_plan)) return true;
    for (size_t i = 0u; i < graph.stages.size(); ++i) {
        const GpuPipelineStage &st = graph.stages[i];
        for (size_t j = 0u; j < st.physical_nodes.size(); ++j) if (check_plan(st.physical_nodes[j])) return true;
        for (size_t j = 0u; j < st.nodes.size(); ++j) if (st.nodes[j] && check_plan(&st.nodes[j]->phys_plan)) return true;
    }
    return false;
}

std::vector<size_t> ComputeTopologicalStageIndices(const GpuPipelineGraph &graph) {
    const size_t n = graph.stages.size();
    std::vector<size_t> order; order.reserve(n);
    if (n == 0u) return order;
    std::unordered_map<uint32_t, size_t> id_to_idx;
    for (size_t i = 0u; i < n; ++i) id_to_idx[graph.stages[i].stage_id] = i;
    std::vector<uint32_t> indeg(n, 0u); std::vector<std::vector<size_t>> adj(n);
    for (size_t i = 0u; i < n; ++i)
        for (size_t u = 0u; u < graph.stages[i].upstream_stage_ids.size(); ++u) {
            auto it = id_to_idx.find(graph.stages[i].upstream_stage_ids[u]);
            if (it != id_to_idx.end() && it->second != i) { adj[it->second].push_back(i); ++indeg[i]; }
        }
    std::vector<size_t> ready; ready.reserve(n);
    for (size_t i = 0u; i < n; ++i) if (indeg[i] == 0u) ready.push_back(i);
    std::vector<uint8_t> vis(n, 0u);
    for (size_t h = 0u; h < ready.size(); ++h) {
        const size_t cur = ready[h]; if (vis[cur]) continue;
        vis[cur] = 1u; order.push_back(cur);
        for (size_t k = 0u; k < adj[cur].size(); ++k) if (indeg[adj[cur][k]] > 0u && --indeg[adj[cur][k]] == 0u) ready.push_back(adj[cur][k]);
    }
    for (size_t i = 0u; i < n; ++i) if (!vis[i]) order.push_back(i);
    return order;
}

GpuVramBudgetExceeded WrapOomAsVramBudgetExceeded(DeviceId dev, const std::string &raw) {
    uint64_t budget = 0ULL, live = 0ULL;
    if (IsPrimitivesEngineLoadedNow() && GetPrimitivesApi().mem_arbitrator_stats != nullptr) {
        TenzzaMemoryArbitratorStats st{};
        if (GetPrimitivesApi().mem_arbitrator_stats(static_cast<int32_t>(dev), &st) == TENZZA_PRIM_OK) {
            budget = st.effective_budget_bytes; live = st.store_live_bytes + st.query_live_bytes + st.scratch_live_bytes;
        }
    }
    return GpuVramBudgetExceeded(std::max<uint64_t>(live + 1ULL, budget + 1ULL), budget, "GpuVramBudgetExceeded / GPU_VRAM_OOM: " + raw);
}

struct ScopedRegistryDrain {
    PipelineBufferRegistry &reg; const PipelineStreamContext &ctx;
    ScopedRegistryDrain(PipelineBufferRegistry &r, const PipelineStreamContext &c) : reg(r), ctx(c) {}
    ~ScopedRegistryDrain() noexcept { reg.DrainAllOnAbort(ctx); }
    ScopedRegistryDrain(const ScopedRegistryDrain &) = delete;
    ScopedRegistryDrain &operator=(const ScopedRegistryDrain &) = delete;
};

struct ScopedPipelineFusionBoundary {
    ExecRuntimeState &state; GpuFusionBoundaryKind saved;
    ScopedPipelineFusionBoundary(ExecRuntimeState &st, const ExecNode &n) : state(st), saved(st.active_fusion_boundary) {
        state.active_fusion_boundary =
            (st.EffectiveExecutionTier() == ExecutionTier::Tier1Base || !st.forced_variant.empty())
                ? GpuFusionBoundaryKind::FUSION_NONE
                : n.opt_fusion_boundary;
    }
    ~ScopedPipelineFusionBoundary() noexcept { state.active_fusion_boundary = saved; }
};

class ScopedPipelineRuntimeContext {
public:
    ScopedPipelineRuntimeContext(ExecRuntimeState &state,
                                 PipelineStreamContext *stream_ctx,
                                 PipelineBufferRegistry *buffer_registry,
                                 cte_delim_detail::CteRegistryState *cte_registry,
                                 AqeRuntimeDriver *aqe_driver,
                                 uint32_t active_stream_slot)
        : state_(state),
          prev_stream_ctx_(state.stream_ctx),
          prev_buffer_registry_(state.buffer_registry),
          prev_cte_registry_(state.cte_registry),
          prev_aqe_driver_(state.aqe_driver),
          prev_stream_slot_(state.active_stream_slot) {
        state_.stream_ctx = stream_ctx;
        state_.buffer_registry = buffer_registry;
        state_.cte_registry = cte_registry;
        state_.aqe_driver = aqe_driver;
        state_.active_stream_slot = active_stream_slot;
    }
    ~ScopedPipelineRuntimeContext() noexcept {
        state_.stream_ctx = prev_stream_ctx_;
        state_.buffer_registry = prev_buffer_registry_;
        state_.cte_registry = prev_cte_registry_;
        state_.aqe_driver = prev_aqe_driver_;
        state_.active_stream_slot = prev_stream_slot_;
    }
    ScopedPipelineRuntimeContext(const ScopedPipelineRuntimeContext &) = delete;
    ScopedPipelineRuntimeContext &operator=(const ScopedPipelineRuntimeContext &) = delete;

private:
    ExecRuntimeState &state_;
    PipelineStreamContext *prev_stream_ctx_;
    PipelineBufferRegistry *prev_buffer_registry_;
    cte_delim_detail::CteRegistryState *prev_cte_registry_;
    AqeRuntimeDriver *prev_aqe_driver_;
    uint32_t prev_stream_slot_;
};

const char *PipelineNodeKindName(ExecNodeKind kind) {
    static const char *const kNames[] = {
        "SEQ_SCAN", "DIRECT_STORAGE_SCAN", "CHUNK_GET", "DUMMY_SCAN", "EMPTY_RESULT",
        "FILTER", "PROJECTION", "AGGREGATE", "COMPARISON_JOIN", "ANY_JOIN", "CROSS_PRODUCT",
        "DELIM_JOIN", "DELIM_GET", "MATERIALIZED_CTE", "CTE_REF", "ORDER_BY", "TOP_N",
        "LIMIT", "DISTINCT", "WINDOW", "SET_OP", "EXPRESSION_GET", "ASOF_JOIN"};
    const size_t idx = static_cast<size_t>(kind);
    return (idx < sizeof(kNames) / sizeof(kNames[0])) ? kNames[idx] : "UNKNOWN";
}

inline uint64_t TableVisibleRows(const DeviceTable &t) {
    return (t.has_filter_bitmask && t.has_filter_surviving_count) ? t.filter_surviving_count : t.row_count;
}

} // namespace

// Single unified recursive dispatcher covering ALL 23 ExecNodeKinds (0..22).
DeviceTable ExecutePipelineNode(ExecRuntimeState &state, const ExecNode &node) {
    CheckQueryCancelled(state.exec_ctx.client);
    ScopedPipelineFusionBoundary fusion_scope(state, node);
    ScopedGpuProfileNode prof_node(state.profiler, PipelineNodeKindName(node.kind), node);

    const DagSubtreeBinding *dag_binding =
        (state.dag_cte_cache != nullptr && state.dag_cte_cache->Summary().shared_groups > 0u)
            ? state.dag_cte_cache->FindBinding(node) : nullptr;
    if (dag_binding != nullptr) {
        DeviceTable hit;
        if (state.dag_cte_cache->FetchShared(*dag_binding, node, hit)) {
            if (hit.bindings != node.output_bindings) hit.bindings = node.output_bindings;
            prof_node.SetRowsOut(TableVisibleRows(hit));
            return hit;
        }
    }

    PipelineNodeExecCallback child_cb = [&](const ExecNode &child) -> DeviceTable {
        ScopedActivePlanGuard reset_plan(state, nullptr);
        return ExecutePipelineNode(state, child);
    };

    DeviceTable res;
    {
        ScopedSuppressActiveSipBlooms suppress_sip(state, dag_binding != nullptr);
        ScopedActivePlanGuard plan_guard(
            state, node.phys_plan.cost_selected ? &node.phys_plan : nullptr);
        switch (node.kind) {
        case ExecNodeKind::SEQ_SCAN:
        case ExecNodeKind::DIRECT_STORAGE_SCAN:
        case ExecNodeKind::CHUNK_GET:
        case ExecNodeKind::DUMMY_SCAN:
        case ExecNodeKind::EMPTY_RESULT:
        case ExecNodeKind::EXPRESSION_GET:
            res = scan_source_detail::ExecuteUnifiedScanNode(state, node); break;
        case ExecNodeKind::FILTER:
            if (!agg_sink_detail::ExecuteHavingDeferredKeyMatFilter(state, node, res)) res = scan_source_detail::ExecuteUnifiedFilterNodeWithCb(state, node, &child_cb);
            break;
        case ExecNodeKind::PROJECTION:
            res = scan_source_detail::ExecuteUnifiedProjectionNodeWithCb(state, node, &child_cb); break;
        case ExecNodeKind::AGGREGATE: {
            bool custom_ok = false;
            { ScopedActivePlanGuard rp(state, nullptr); custom_ok = ExecuteCustomDistinctAggregateNode(state, node, res, nullptr); }
            if (!custom_ok) res = agg_sink_detail::ExecuteAggregateViaGpuAggSink(state, node, nullptr, nullptr, nullptr, 0);
            break;
        }
        case ExecNodeKind::COMPARISON_JOIN:
        case ExecNodeKind::ANY_JOIN:
        case ExecNodeKind::CROSS_PRODUCT:
        case ExecNodeKind::ASOF_JOIN:
        case ExecNodeKind::DELIM_JOIN: {
            join_sink_detail::JoinExecOptions jopts;
            jopts.aqe_driver_opt = state.aqe_driver;
            jopts.stream_ctx_opt = state.stream_ctx;
            jopts.registry_opt = state.buffer_registry;
            jopts.stream_slot = state.active_stream_slot;
            res = (node.kind == ExecNodeKind::DELIM_JOIN) ? GpuJoinProbeOp::ExecuteDelimJoinNode(state, node, &jopts)
                                                          : GpuJoinProbeOp::ExecuteJoinNode(state, node, &jopts);
            break;
        }
        case ExecNodeKind::DELIM_GET:
            res = DelimGetSource::ExecuteDelimGet(state, node); break;
        case ExecNodeKind::MATERIALIZED_CTE: {
            std::unique_ptr<PipelineStreamContext> local_ctx;
            std::unique_ptr<PipelineBufferRegistry> local_reg;
            std::unique_ptr<cte_delim_detail::CteRegistryState> local_cte;
            PipelineStreamContext *eff_ctx = state.stream_ctx;
            PipelineBufferRegistry *eff_reg = state.buffer_registry;
            cte_delim_detail::CteRegistryState *eff_cte = state.cte_registry;
            if (eff_ctx == nullptr) {
                local_ctx.reset(new PipelineStreamContext(
                    static_cast<DeviceId>(state.device_id), 1u, state.cancel_token_handle));
                eff_ctx = local_ctx.get();
            }
            if (eff_reg == nullptr) {
                local_reg.reset(new PipelineBufferRegistry());
                eff_reg = local_reg.get();
            }
            if (eff_cte == nullptr) {
                local_cte.reset(new cte_delim_detail::CteRegistryState());
                eff_cte = local_cte.get();
            }
            struct LocalRegDrain {
                PipelineBufferRegistry *reg;
                const PipelineStreamContext *ctx;
                ~LocalRegDrain() noexcept {
                    if (reg != nullptr && ctx != nullptr) reg->DrainAllOnAbort(*ctx);
                }
            } local_drain{local_reg.get(), eff_ctx};
            ScopedPipelineRuntimeContext bind_cte_ctx(
                state, eff_ctx, eff_reg, eff_cte, state.aqe_driver, state.active_stream_slot);
            res = MaterializedCteSink::ExecuteMaterializedCte(
                state, node, *eff_ctx, *eff_reg, *eff_cte, state.active_stream_slot, child_cb);
            break;
        }
        case ExecNodeKind::CTE_REF:
            res = CteRefSource::ExecuteCteRef(
                state, node, state.stream_ctx, state.buffer_registry, state.cte_registry, state.active_stream_slot);
            break;
        case ExecNodeKind::ORDER_BY:
        case ExecNodeKind::TOP_N:
            res = GpuSortTopNSink::ExecuteSortOrTopN(state, node, &child_cb); break;
        case ExecNodeKind::LIMIT:
            res = GpuLimitOp::ExecuteLimit(state, node, &child_cb); break;
        case ExecNodeKind::DISTINCT:
            res = GpuDistinctSink::ExecuteDistinct(state, node, &child_cb); break;
        case ExecNodeKind::WINDOW:
            res = GpuWindowSink::ExecuteWindow(state, node, &child_cb); break;
        case ExecNodeKind::SET_OP:
            res = GpuSetOpSink::ExecuteSetOp(state, node, &child_cb); break;
        default:
            throw NotImplementedException("Unknown ExecNodeKind in native GPU pipeline executor");
        }
    }

    if (dag_binding != nullptr && dag_binding->group_key != 0ULL &&
        !dag_binding->is_rollup_consumer && dag_binding->superset_template == nullptr && dag_binding->output_col_map.empty())
        state.dag_cte_cache->StoreShared(dag_binding->group_key, res);
    prof_node.SetRowsOut(TableVisibleRows(res));
    return res;
}

// ============================================================================
// PipelineStreamContext
// ============================================================================

PipelineStreamContext::PipelineStreamContext(DeviceId device_id, uint32_t num_streams, uint64_t external_cancel_token)
    : device_id_(device_id), num_streams_(ClampStreamCount(num_streams)),
      stream_ring_handle_(0ULL), cancel_token_handle_(external_cancel_token), owns_cancel_token_(false) {
    if (num_streams_ <= 1u || !IsPrimitivesEngineLoadedNow()) return;
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (cancel_token_handle_ == 0ULL && papi.HasCancelTokenApi()) {
        uint64_t tok = 0ULL;
        if (papi.cancel_token_create(device_id_, &tok) == TENZZA_PRIM_OK && tok != 0ULL) { cancel_token_handle_ = tok; owns_cancel_token_ = true; }
    }
    if (papi.HasMorselPipelineApi()) {
        uint64_t ring = 0ULL;
        if (papi.stream_ring_create(device_id_, num_streams_, &ring) == TENZZA_PRIM_OK && ring != 0ULL) stream_ring_handle_ = ring;
    }
}

PipelineStreamContext::~PipelineStreamContext() {
    if (IsPrimitivesEngineLoadedNow()) {
        const PrimitivesApiTable &papi = GetPrimitivesApi();
        if (stream_ring_handle_ != 0ULL) {
            if (papi.stream_ring_sync_all != nullptr) (void)papi.stream_ring_sync_all(stream_ring_handle_, cancel_token_handle_);
            if (papi.stream_ring_destroy != nullptr) (void)papi.stream_ring_destroy(stream_ring_handle_);
        }
        if (owns_cancel_token_ && cancel_token_handle_ != 0ULL && papi.cancel_token_destroy != nullptr)
            (void)papi.cancel_token_destroy(cancel_token_handle_);
    }
    stream_ring_handle_ = 0ULL; cancel_token_handle_ = 0ULL; owns_cancel_token_ = false;
}

TenzzaStream PipelineStreamContext::GetStream(uint32_t slot) const {
    if (stream_ring_handle_ == 0ULL || !IsPrimitivesEngineLoadedNow()) return nullptr;
    const PrimitivesApiTable &papi = GetPrimitivesApi(); TenzzaStream s = nullptr;
    return (papi.stream_ring_get_stream != nullptr && papi.stream_ring_get_stream(stream_ring_handle_, slot % num_streams_, &s) == TENZZA_PRIM_OK) ? s : nullptr;
}

void PipelineStreamContext::SyncSlot(uint32_t slot) const {
    if (stream_ring_handle_ == 0ULL || !IsPrimitivesEngineLoadedNow()) return;
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (papi.stream_ring_record_and_wait == nullptr) return;
    const int32_t rc = papi.stream_ring_record_and_wait(stream_ring_handle_, slot % num_streams_, cancel_token_handle_);
    if (rc == TENZZA_PRIM_ERR_CANCELLED) throw InterruptException();
    CheckPrimStatus(rc, "PipelineStreamContext:stream_ring_record_and_wait");
}

void PipelineStreamContext::SyncAll() const {
    if (stream_ring_handle_ == 0ULL || !IsPrimitivesEngineLoadedNow()) return;
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (papi.stream_ring_sync_all == nullptr) return;
    const int32_t rc = papi.stream_ring_sync_all(stream_ring_handle_, cancel_token_handle_);
    if (rc == TENZZA_PRIM_ERR_CANCELLED) throw InterruptException();
    CheckPrimStatus(rc, "PipelineStreamContext:stream_ring_sync_all");
}

void PipelineStreamContext::SyncAllNoThrow() const noexcept {
    if (stream_ring_handle_ == 0ULL || !IsPrimitivesEngineLoadedNow()) return;
    try {
        const PrimitivesApiTable &papi = GetPrimitivesApi();
        if (papi.stream_ring_sync_all != nullptr) (void)papi.stream_ring_sync_all(stream_ring_handle_, cancel_token_handle_);
    } catch (...) {}
}

// ============================================================================
// PipelineBufferRegistry
// ============================================================================

void PipelineBufferRegistry::SyncTouchedMask(uint32_t mask, const PipelineStreamContext &stream_ctx) {
    if (mask == 0u || !stream_ctx.HasActiveRing()) return;
    for (uint32_t s = 0u, n = stream_ctx.NumStreams(); s < n && s < 32u; ++s)
        if ((mask & (1u << s)) != 0u) stream_ctx.SyncSlot(s);
}

void PipelineBufferRegistry::Publish(uint32_t buffer_id, DeviceTable &&table, std::vector<StreamScopedDeviceBuf> &&owned_bufs,
                                     uint32_t consumer_ref_count, DeviceId device_id, uint32_t stream_slot,
                                     uint64_t approx_bytes, const PipelineStreamContext *stream_ctx_opt) {
    auto existing = entries_.find(buffer_id);
    if (existing != entries_.end()) {
        if (stream_ctx_opt != nullptr) SyncTouchedMask(existing->second.touched_stream_mask, *stream_ctx_opt);
        entries_.erase(existing);
    }
    if (consumer_ref_count == 0u) {
        if (stream_ctx_opt != nullptr) stream_ctx_opt->SyncSlot(stream_slot);
        owned_bufs.clear(); table = DeviceTable(); return;
    }
    Entry e; e.table = std::move(table); e.owned_bufs = std::move(owned_bufs);
    e.remaining_consumers = consumer_ref_count; e.device_id = device_id;
    e.last_stream_slot = stream_slot; e.touched_stream_mask = (1u << (stream_slot & 31u)); e.approx_bytes = approx_bytes;
    entries_[buffer_id] = std::move(e);
}

const PipelineBufferRegistry::Entry *PipelineBufferRegistry::AcquireReadOnly(uint32_t id) const {
    auto it = entries_.find(id); return (it == entries_.end()) ? nullptr : &it->second;
}
bool PipelineBufferRegistry::HasBuffer(uint32_t id) const { return entries_.find(id) != entries_.end(); }

bool PipelineBufferRegistry::ReleaseConsumer(uint32_t buffer_id, const PipelineStreamContext &stream_ctx, uint32_t consumer_stream_slot) {
    auto it = entries_.find(buffer_id); if (it == entries_.end()) return false;
    Entry &e = it->second;
    if (consumer_stream_slot == kAnyStreamSlot) e.touched_stream_mask |= ((1u << std::min<uint32_t>(stream_ctx.NumStreams(), 31u)) - 1u);
    else e.touched_stream_mask |= (1u << (consumer_stream_slot & 31u));
    if (e.remaining_consumers > 0u) --e.remaining_consumers;
    if (e.remaining_consumers > 0u) return false;
    const uint32_t mask = e.touched_stream_mask;
    try { SyncTouchedMask(mask, stream_ctx); }
    catch (...) { stream_ctx.SyncAllNoThrow(); entries_.erase(it); throw; }
    entries_.erase(it); return true;
}

void PipelineBufferRegistry::DrainAllOnAbort(const PipelineStreamContext &stream_ctx) noexcept {
    if (entries_.empty()) return;
    stream_ctx.SyncAllNoThrow(); entries_.clear();
}

// ============================================================================
// GpuPipelineExecutor (ALL 23 ExecNodeKinds Native; Zero Legacy Bridge)
// ============================================================================

GpuPipelineExecOutcome GpuPipelineExecutor::Execute(
    ExecutionContext &exec_ctx, const GpuPipelineGraph &graph, const ExecNode *root_opt,
    TenzzaExecutionMode exec_mode, DeviceId device_id, ColumnDataCollection &out_collection,
    ExecutionStats &stats_out, TenzzaClientContextState *hook_state,
    GpuProfileCollector *profile_opt, const PipelineExecOptions &opts) {
    GpuPipelineExecOutcome outcome;
    const bool allow_auto_cpu = (exec_mode == TenzzaExecutionMode::AUTO && !IsTenzzaRequired(exec_ctx.client));

    const TenzzaSchedulerPolicy sched_policy = ResolveTenzzaSchedulerPolicy(exec_ctx.client);
    const bool gs_eligible = (sched_policy != TenzzaSchedulerPolicy::CPU) &&
                             (graph.gpu_sched_route != GpuSchedulerRouteKind::CpuOnly ||
                              (root_opt != nullptr && root_opt->phys_plan.gpu_sched_route != GpuSchedulerRouteKind::CpuOnly));
    uint64_t req_bytes = 0ULL; std::string skip_reason;
    if (!gs_eligible && DetectVramPrecheckSkipped(graph, root_opt, req_bytes, skip_reason)) {
        if (profile_opt) profile_opt->RecordHostFallbackReason(skip_reason);
        outcome.executed_on_gpu = false; outcome.host_fallback_reason = skip_reason;
        if (allow_auto_cpu) { outcome.cpu_fallback_requested = true; return outcome; }
        throw GpuVramBudgetExceeded(req_bytes, 0ULL, "GpuVramBudgetExceeded / GPU_VRAM_OOM: " + skip_reason);
    }

    AqeRuntimeDriver aqe_driver(graph.stats_feedback_sink, profile_opt, graph.execution_tier);
    GpuSchedulerExecOutcome gs_out;
    if (root_opt != nullptr &&
        ExecuteViaGpuSchedulerIfSelected(exec_ctx, graph, *root_opt, device_id, opts,
                                         out_collection, stats_out, hook_state,
                                         &aqe_driver, profile_opt, gs_out)) {
        if (hook_state != nullptr) hook_state->RecordSchedulerGpuExecution(gs_out.stats);
        outcome.executed_on_gpu = true; outcome.cpu_fallback_requested = false;
        outcome.stages_scheduled = 1u; outcome.aqe_triggers = aqe_driver.RecordedTriggers();
        return outcome;
    }

    const bool need_stream_ring = opts.use_morsel_pipeline || opts.morsel_rows > 0ULL ||
                                  NeedsMultiStreamRing(exec_ctx.client, graph, root_opt);
    PipelineStreamContext stream_ctx(device_id, need_stream_ring ? 3u : 1u, opts.cancel_token_handle);
    PipelineBufferRegistry registry;
    ScopedRegistryDrain abort_guard(registry, stream_ctx);
    cte_delim_detail::CteRegistryState cte_reg_state;

    std::unordered_map<uint32_t, uint32_t> stage_consumers;
    for (size_t i = 0u; i < graph.stages.size(); ++i)
        for (size_t u = 0u; u < graph.stages[i].upstream_stage_ids.size(); ++u) ++stage_consumers[graph.stages[i].upstream_stage_ids[u]];
    std::unordered_map<uint32_t, std::vector<const PipelineBreaker *>> stage_breakers;
    for (size_t i = 0u; i < graph.breakers.size(); ++i) stage_breakers[graph.breakers[i].producer_stage_id].push_back(&graph.breakers[i]);
    const std::vector<size_t> topo = ComputeTopologicalStageIndices(graph);
    bool root_executed = false;

    auto execute_root_native = [&](uint32_t slot, uint64_t &obs_build_rows_out, bool &measured_out) {
        ExecRuntimeState rt(exec_ctx, static_cast<int32_t>(device_id), opts.forced_variant, stats_out, hook_state);
        rt.execution_tier = graph.execution_tier; rt.profiler = profile_opt;
        rt.cancel_token_handle = stream_ctx.CancelTokenHandle();
        rt.use_morsel_pipeline = opts.use_morsel_pipeline; rt.morsel_rows = opts.morsel_rows;
        rt.active_stream = stream_ctx.GetStream(slot); rt.active_node_plan = nullptr;
        ScopedPipelineRuntimeContext bind_ctx(rt, &stream_ctx, &registry, &cte_reg_state, &aqe_driver, slot);
        DagCteCache dag_cache(AnalyzeExecTreeForDagCte(*root_opt));
        rt.dag_cte_cache = &dag_cache;

        // Declare GPU `stage_out` strictly BEFORE stack-local sync guard so StreamRing ALWAYS
        // syncs before GPU buffer destructors on normal exit or exception unwind.
        DeviceTable stage_out;
        pipeline_detail::ScopedStreamSyncFirstGuard stage_sync_guard(stream_ctx);

        bool fast_handled = false; uint64_t obs_in = 0ULL, obs_grp = 0ULL, obs_bld = 0ULL;
        auto set_default_var = [&](const char *v, const char *fam) {
            if (stats_out.primary_variant.empty()) { stats_out.primary_variant = v; stats_out.primary_operator_family = fam; }
        };
        if (!opts.skip_fast_stage_shortcuts && IsPrimitivesEngineLoadedNow()) {
            std::vector<const ExecNode *> ops_bu; const ExecNode *leaf_scan = nullptr;
            if (scan_source_detail::UnwindLinearScanFilterProjChain(*root_opt, ops_bu, leaf_scan) && leaf_scan &&
                scan_source_detail::ExecuteScanFilterProjStageOnPipeline(rt, *root_opt, stream_ctx, stage_out)) {
                fast_handled = true; set_default_var("scan.filtered", "filtered_scan");
            }
            if (!fast_handled && agg_sink_detail::ExecuteScanFilterAggStageOnPipeline(rt, *root_opt, stream_ctx, &aqe_driver, stage_out, obs_in, obs_grp)) {
                fast_handled = true; set_default_var("agg.a4_global_hash", "grouped_aggregate_scan");
            }
            if (!fast_handled && agg_sink_detail::ExecuteTopNAggStageOnPipeline(rt, *root_opt, stream_ctx, &aqe_driver, stage_out, obs_in, obs_grp)) {
                fast_handled = true;
                const bool t1 = (graph.execution_tier == ExecutionTier::Tier1Base);
                set_default_var(t1 ? "agg.a4_global_hash" : "agg.a7_bloom_topk", t1 ? "grouped_aggregate_scan" : "grouped_agg_bloom_topk");
            }
            if (!fast_handled && join_sink_detail::ExecuteJoinStageOnPipeline(rt, *root_opt, stream_ctx, registry, &aqe_driver, stage_out, obs_bld, obs_in)) {
                fast_handled = true; obs_build_rows_out = obs_bld; set_default_var("join.j2_chained", "gpu_join_pipeline");
            }
        }
        if (!fast_handled) stage_out = ExecutePipelineNode(rt, *root_opt);
        if (stream_ctx.HasActiveRing()) stream_ctx.SyncAll();
        dag_cache.Clear(); stats_out.executed_on_gpu = true;
        if (!DrainHostBackedTableToCollection(rt, stage_out, out_collection)) {
            EnsureHostTableUploadedToGpu(rt, stage_out);
            ScopedGpuProfileSpan d2h_span(rt.profiler, TENZZA_PROF_SPAN_D2H);
            FastDownloadTableToCollection(exec_ctx.client, stage_out, static_cast<int32_t>(device_id), rt.cancel_token_handle, out_collection);
        }
        root_executed = true; measured_out = true;
    };

    auto finish_vram_ex = [&](const std::string &reason) -> bool {
        registry.DrainAllOnAbort(stream_ctx);
        if (profile_opt) profile_opt->RecordHostFallbackReason(reason);
        outcome.executed_on_gpu = false; outcome.host_fallback_reason = reason;
        outcome.aqe_triggers = aqe_driver.RecordedTriggers();
        if (allow_auto_cpu) { outcome.cpu_fallback_requested = true; return true; }
        return false;
    };

    try {
        for (size_t step = 0u; step < topo.size(); ++step) {
            ThrowIfContextInterrupted(exec_ctx.client);
            const GpuPipelineStage &stage = graph.stages[topo[step]];
            const uint32_t slot = static_cast<uint32_t>(step % stream_ctx.NumStreams());
            ++outcome.stages_scheduled;
            bool measured = false; uint64_t obs_bld = 0ULL;
            if (root_opt != nullptr && !root_executed && (stage.stage_id == graph.root_stage_id || step + 1u == topo.size()))
                execute_root_native(slot, obs_bld, measured);
            if (stage.stage_id != graph.root_stage_id && stage_consumers[stage.stage_id] > 0u) {
                DeviceTable empty_tbl; empty_tbl.device_id = static_cast<int32_t>(device_id);
                std::vector<StreamScopedDeviceBuf> eb;
                registry.Publish(stage.stage_id, std::move(empty_tbl), std::move(eb), stage_consumers[stage.stage_id], device_id, slot, stage.estimated_vram_bytes, &stream_ctx);
            }
            const auto bit = stage_breakers.find(stage.stage_id);
            if (bit != stage_breakers.end()) {
                const ExecNode *sink = stage.nodes.empty() ? nullptr : stage.nodes.back();
                for (size_t b = 0u; b < bit->second.size(); ++b) {
                    const PipelineBreaker &br = *bit->second[b];
                    const bool use_b = (br.kind == PipelineBreakerKind::HashJoinBuild && obs_bld > 0ULL);
                    if (!measured && !use_b) continue;
                    AqeBreakerMetrics m; m.breaker_id = br.breaker_id;
                    m.actual_rows = use_b ? obs_bld : static_cast<uint64_t>(out_collection.Count());
                    m.actual_bytes = measured ? stats_out.peak_scratch_bytes : 0ULL;
                    AqeRuntimeDecision dec; (void)aqe_driver.EvaluateBreakerReplan(br, sink, m, dec, true);
                    ++outcome.breakers_evaluated;
                }
            }
            for (size_t u = 0u; u < stage.upstream_stage_ids.size(); ++u) (void)registry.ReleaseConsumer(stage.upstream_stage_ids[u], stream_ctx, slot);
        }
        if (root_opt != nullptr && !root_executed) { uint64_t ob = 0ULL; bool ms = false; execute_root_native(0u, ob, ms); }
        if (stream_ctx.HasActiveRing() && !root_executed) stream_ctx.SyncAll();
        registry.DrainAllOnAbort(stream_ctx);
        if (hook_state != nullptr) {
            if (sched_policy == TenzzaSchedulerPolicy::GPU) {
                const std::string fb =
                    !gs_out.fallback_reason.empty()
                        ? gs_out.fallback_reason
                        : (!graph.gpu_sched_ineligible_reason.empty()
                               ? graph.gpu_sched_ineligible_reason
                               : std::string("[OWNER:OPTIMIZER_ROUTE] ineligible_plan_shape"));
                hook_state->RecordSchedulerGpuFallbackToCpu(fb);
            } else {
                hook_state->RecordSchedulerCpuExecution();
            }
        }
        outcome.executed_on_gpu = true; outcome.cpu_fallback_requested = false;
        outcome.aqe_triggers = aqe_driver.RecordedTriggers();
        return outcome;
    } catch (const InterruptException &) {
        registry.DrainAllOnAbort(stream_ctx); throw;
    } catch (const GpuVramBudgetExceeded &ex) {
        if (finish_vram_ex(ex.what())) return outcome;
        throw;
    } catch (const OutOfMemoryException &oom) {
        GpuVramBudgetExceeded typed = WrapOomAsVramBudgetExceeded(device_id, oom.what());
        if (finish_vram_ex(typed.what())) return outcome;
        throw typed;
    } catch (...) {
        registry.DrainAllOnAbort(stream_ctx); throw;
    }
}

namespace agg_sink_detail {

namespace {

const ExecNode *PeelOuterProjs(const ExecNode &root, std::vector<const ExecNode *> &outer_projs) {
    outer_projs.clear();
    const ExecNode *cur = &root;
    while (cur && cur->kind == ExecNodeKind::PROJECTION && outer_projs.size() < 4u &&
           cur->children.size() == 1u && cur->children[0]) {
        outer_projs.push_back(cur);
        cur = cur->children[0].get();
    }
    return cur;
}

bool UnwindOuterProjsToTopNOverAgg(const ExecNode &root,
                                   std::vector<const ExecNode *> &outer_projs,
                                   const ExecNode *&topn_out, const ExecNode *&agg_out) {
    const ExecNode *cur = PeelOuterProjs(root, outer_projs);
    if (!cur || cur->kind != ExecNodeKind::TOP_N || cur->children.size() != 1u || !cur->children[0]) {
        return false;
    }
    topn_out = cur;
    auto skip_p = [](const ExecNode *n) -> const ExecNode * {
        for (int h = 0; h < 6 && n && n->kind == ExecNodeKind::PROJECTION &&
                        n->children.size() == 1u && n->children[0];
             ++h) {
            n = n->children[0].get();
        }
        return n;
    };
    const ExecNode *inner = skip_p(cur->children[0].get());
    if (inner && inner->kind == ExecNodeKind::FILTER && inner->children.size() == 1u &&
        inner->children[0]) {
        inner = skip_p(inner->children[0].get());
    }
    if (!inner || inner->kind != ExecNodeKind::AGGREGATE) return false;
    agg_out = inner;
    return true;
}

struct ScopedMorselStageRecursionGuard {
    ExecRuntimeState &st;
    bool prev_morsel;
    DagCteCache *prev_dag;
    explicit ScopedMorselStageRecursionGuard(ExecRuntimeState &s)
        : st(s), prev_morsel(s.use_morsel_pipeline), prev_dag(s.dag_cte_cache) {
        st.use_morsel_pipeline = false;
        st.dag_cte_cache = nullptr;
    }
    ~ScopedMorselStageRecursionGuard() {
        st.use_morsel_pipeline = prev_morsel;
        st.dag_cte_cache = prev_dag;
    }
    ScopedMorselStageRecursionGuard(const ScopedMorselStageRecursionGuard &) = delete;
    ScopedMorselStageRecursionGuard &operator=(const ScopedMorselStageRecursionGuard &) = delete;
};

void PackDeviceTableAsGpuMorsel(DeviceTable &&tbl, uint64_t mid, DeviceId dev, TenzzaStream stream,
                                uint32_t slot, bool single_res, GpuMorsel &out) {
    out = GpuMorsel();
    out.morsel_id = mid;
    out.device_id = dev;
    out.stream = stream;
    out.stream_slot = slot;
    out.row_count = tbl.row_count;
    out.is_single_resident_morsel = single_res;
    out.bindings = std::move(tbl.bindings);
    out.columns.reserve(tbl.columns.size());
    for (size_t c = 0u; c < tbl.columns.size(); ++c) {
        ColumnSlice sl;
        sl.column = std::move(tbl.columns[c]);
        sl.row_count = tbl.row_count;
        sl.device_id = dev;
        out.columns.push_back(std::move(sl));
    }
    if (tbl.has_filter_bitmask && !tbl.filter_bitmask.Empty()) {
        out.filter_bitmask = StreamScopedDeviceBuf(std::move(tbl.filter_bitmask), 0ULL, slot, 0ULL, dev);
        out.has_filter_bitmask = true;
        out.surviving_rows = tbl.has_filter_surviving_count ? tbl.filter_surviving_count
                                                            : std::numeric_limits<uint64_t>::max();
    } else {
        out.surviving_rows = tbl.row_count;
    }
    if (!tbl.filter_surviving_row_ids.Empty()) {
        out.row_ids = StreamScopedDeviceBuf(std::move(tbl.filter_surviving_row_ids), 0ULL, slot, 0ULL, dev);
        out.has_row_ids = true;
    }
}

bool ShouldYieldStreamingAggToFastDirect(ExecRuntimeState &state, const ExecNode &agg_node,
                                         const std::vector<const ExecNode *> &inner_ops,
                                         const ExecNode &leaf_scan,
                                         const ops_detail::GroupedAggExecOptions *override_opts) {
    if (IsAggTier1Base(state, &agg_node.phys_plan) || !state.forced_variant.empty() ||
        leaf_scan.kind != ExecNodeKind::SEQ_SCAN ||
        scan_source_detail::ReadConfiguredMorselRows(state.exec_ctx.client) != 0ULL) {
        return false;
    }
    if (ops_detail::ShouldYieldMorselAggToDictLift(state, agg_node, inner_ops, leaf_scan, override_opts)) {
        return true;
    }
    if (ast_analysis::IsAllCountStarAggNode(agg_node, false)) return true;
#ifdef TENZZA_PACKED_VARCHAR_130
    ops_detail::StoreScanSource tmp_src;
    if (ops_detail::ResolveStoreScanSource(state, leaf_scan, tmp_src)) {
        std::vector<const ExecNode *> wprojs; const ExecNode *wbchild = nullptr;
        agg_sink_detail::PeelProjectionsBelow(agg_node, 4u, wprojs, wbchild);
        WeightedDomainAggPlan wplan;
        if (wbchild && AnalyzeWeightedDomainAggPlan(agg_node, wprojs, *wbchild, wplan)) return true;
        auto any_vx = [](const std::vector<unique_ptr<Expression>> &es) {
            for (size_t i = 0u; i < es.size(); ++i) {
                if (es[i] && ExprHasComputedVarcharTransform(*es[i], true, false)) return true;
            }
            return false;
        };
        bool has_vx = any_vx(agg_node.groups) || any_vx(agg_node.expressions);
        for (size_t i = 0u; !has_vx && i < inner_ops.size(); ++i) {
            if (inner_ops[i] && any_vx(inner_ops[i]->expressions)) has_vx = true;
        }
        if (!has_vx) return true;
    }
#endif
    return false;
}

} // namespace

bool ExecuteStreamingMorselAggDirect(ExecRuntimeState &state, const ExecNode &agg_node,
                                     AqeRuntimeDriver *aqe_driver_opt,
                                     const ops_detail::GroupedAggExecOptions *override_opts,
                                     DeviceTable &out_table) {
    if (!state.use_morsel_pipeline || !state.forced_variant.empty() ||
        agg_node.kind != ExecNodeKind::AGGREGATE || agg_node.children.size() != 1u ||
        !agg_node.children[0] || agg_node.has_extended_aggs || agg_node.has_grouping_sets) {
        return false;
    }
    std::vector<const ExecNode *> inner_ops;
    const ExecNode *leaf_scan = nullptr;
    if (!scan_source_detail::UnwindLinearScanFilterProjChain(*agg_node.children[0], inner_ops, leaf_scan) ||
        !leaf_scan) {
        return false;
    }
    MorselMode mode = MorselMode::WholeResident;
    uint64_t mrows = 0ULL;
    uint32_t nstreams = 2u;
    if (ShouldYieldStreamingAggToFastDirect(state, agg_node, inner_ops, *leaf_scan, override_opts) ||
        !scan_source_detail::ResolveUnifiedMorselPlan(state, *leaf_scan, mode, mrows, nstreams) ||
        mode != MorselMode::StreamingRowGroup) {
        return false;
    }
    PipelineStreamContext stream_ctx(static_cast<DeviceId>(state.device_id), nstreams, state.cancel_token_handle);
    uint64_t obs_in = 0ULL, obs_g = 0ULL;
    return ExecuteScanFilterAggStageOnPipeline(state, agg_node, stream_ctx, aqe_driver_opt, out_table,
                                               obs_in, obs_g, override_opts, true);
}

bool ExecuteScanFilterAggStageOnPipeline(ExecRuntimeState &state, const ExecNode &root_node,
                                         PipelineStreamContext &stream_ctx,
                                         AqeRuntimeDriver *aqe_driver_opt,
                                         DeviceTable &out_table,
                                         uint64_t &observed_input_rows_out,
                                         uint64_t &observed_groups_out,
                                         const ops_detail::GroupedAggExecOptions *override_opts,
                                         bool require_streaming) {
    std::vector<const ExecNode *> outer_projs;
    const ExecNode *agg_node = PeelOuterProjs(root_node, outer_projs);
    if (!agg_node || agg_node->kind != ExecNodeKind::AGGREGATE || agg_node->children.size() != 1u ||
        !agg_node->children[0]) {
        return false;
    }
    std::vector<const ExecNode *> inner_ops;
    const ExecNode *leaf_scan = nullptr;
    if (!scan_source_detail::UnwindLinearScanFilterProjChain(*agg_node->children[0], inner_ops, leaf_scan) ||
        !leaf_scan) {
        return false;
    }

    ScopedActivePlanGuard plan_guard(state, &agg_node->phys_plan);
    MorselMode mode = MorselMode::WholeResident;
    uint64_t mrows = 0ULL;
    uint32_t nstreams = 2u;
    (void)scan_source_detail::ResolveUnifiedMorselPlan(state, *leaf_scan, mode, mrows, nstreams);
    const DeviceId dev = static_cast<DeviceId>(state.device_id);
    const int32_t dev_i32 = static_cast<int32_t>(dev);
    // GPU locals declared strictly BEFORE sync_guard so SyncAllNoThrow runs before GPU frees.
    DeviceTable agg_out, morsel;
    GpuAggSink sink(state, *agg_node, agg_node->phys_plan, dev, stream_ctx.GetStream(0u),
                    override_opts, aqe_driver_opt, 0);
    pipeline_detail::ScopedStreamSyncFirstGuard sync_guard(stream_ctx);

    const bool yield_fast = !require_streaming &&
                            ShouldYieldStreamingAggToFastDirect(state, *agg_node, inner_ops, *leaf_scan, override_opts);
    const bool can_stream = (!yield_fast && mode == MorselMode::StreamingRowGroup && sink.CanDecomposeRollingMerge() &&
                             !agg_node->has_extended_aggs && !agg_node->has_grouping_sets);
    if (require_streaming && !can_stream) return false;

    if (can_stream) {
        // Construct GpuScanSource BEFORE clearing use_morsel_pipeline (keeps StreamingRowGroup);
        // pass stacked_filter_opt=nullptr and keep ALL inner_ops intact for non-SEQ_SCAN leaves too.
        GpuScanSource src(state, *leaf_scan, nullptr, &leaf_scan->phys_plan, true);
        pipeline_detail::ScopedStreamSyncFirstGuard scan_sync_guard(stream_ctx);
        ScopedMorselStageRecursionGuard rec_guard(state);
        const fused_stage_op::FusedStageExecContext fctx(state, &agg_node->phys_plan);
        uint64_t cur_mrows = (mrows > 0ULL) ? mrows : 1966080ULL;
        const uint64_t kAlign = 16384ULL, kFloor = 16384ULL;
        uint32_t midx = 0u;
        bool single_res = false;
        while (src.NextDeviceTableMorsel(dev, stream_ctx.GetStream(midx % stream_ctx.NumStreams()),
                                         midx % stream_ctx.NumStreams(), cur_mrows, morsel, single_res)) {
            CheckQueryCancelled(state.exec_ctx.client);
            const uint32_t slot = midx % stream_ctx.NumStreams();
            TenzzaStream strm = stream_ctx.GetStream(slot);
            bool overflow_consumed = false;
            if (morsel.row_count > 0ULL && !inner_ops.empty()) {
                try {
                    ScopedActivePlanGuard inner_plan_guard(state, nullptr);
                    DeviceTable next = scan_source_detail::ApplyLinearUnaryOpsOnMorsel(state, inner_ops, ShareTable(morsel));
                    morsel = std::move(next);
                } catch (const FlatVarcharOverflowException &) {
                    EnsureHostTableUploadedToGpu(state, morsel);
                    EnsureCompactedOnGpu(morsel, dev_i32);
                    const uint64_t total_m = morsel.row_count;
                    const uint64_t init_sub = std::max<uint64_t>(kFloor, ((total_m / 2ULL) / kAlign) * kAlign);
                    fused_stage_op::StreamChunkedRowsWithOverflowRetry(
                        fctx, total_m, init_sub, kFloor, kAlign, "scan_filter_agg_morsel",
                        [&](uint64_t pos, uint64_t chunk_n) {
                            ScopedActivePlanGuard inner_plan_guard(state, nullptr);
                            DeviceTable sub = scan_source_detail::ApplyLinearUnaryOpsOnMorsel(
                                state, inner_ops, SliceTable(morsel, pos, chunk_n, dev_i32));
                            if (sub.row_count > 0ULL) {
                                GpuMorsel gm;
                                PackDeviceTableAsGpuMorsel(std::move(sub), midx, dev, strm, slot, false, gm);
                                sink.ConsumeMorsel(dev, strm, slot, std::move(gm));
                            }
                        });
                    if (cur_mrows > kFloor) cur_mrows = std::max<uint64_t>(kFloor, ((cur_mrows / 2ULL) / kAlign) * kAlign);
                    morsel = DeviceTable();
                    overflow_consumed = true;
                }
            }
            if (!overflow_consumed && morsel.row_count > 0ULL) {
                GpuMorsel gm;
                PackDeviceTableAsGpuMorsel(std::move(morsel), midx, dev, strm, slot, single_res && src.IsExhausted(), gm);
                sink.ConsumeMorsel(dev, strm, slot, std::move(gm));
            }
            morsel = DeviceTable();
            stream_ctx.SyncSlot(slot);
            ++midx;
        }
        stream_ctx.SyncAll();
        agg_out = sink.FinalizeTable(dev, stream_ctx.GetStream(0u), nullptr, 0u, 0u);
    } else {
        agg_out = sink.ExecuteDirect(nullptr, nullptr);
    }
    agg_out = ApplyProjChain(state, outer_projs, std::move(agg_out));
    observed_input_rows_out = sink.TotalRowsSeen();
    observed_groups_out = agg_out.row_count;
    out_table = std::move(agg_out);
    return true;
}

bool ExecuteTopNAggStageOnPipeline(ExecRuntimeState &state, const ExecNode &root_node,
                                   PipelineStreamContext &stream_ctx,
                                   AqeRuntimeDriver *aqe_driver_opt,
                                   DeviceTable &out_table,
                                   uint64_t &observed_input_rows_out,
                                   uint64_t &observed_groups_out) {
    (void)aqe_driver_opt;
    std::vector<const ExecNode *> outer_projs;
    const ExecNode *topn_node = nullptr, *agg_node = nullptr;
    if (!UnwindOuterProjsToTopNOverAgg(root_node, outer_projs, topn_node, agg_node)) return false;
    const bool is_tier1 = IsAggTier1Base(state, &topn_node->phys_plan) || IsAggTier1Base(state, &agg_node->phys_plan);
    DeviceTable stage_out;
    pipeline_detail::ScopedStreamSyncFirstGuard sync_guard(stream_ctx);
    bool handled = false;
    {
        ScopedActivePlanGuard clear_plan_guard(state, nullptr);
        if (!is_tier1) {
            const std::vector<std::string> prev_variants = state.stats.executed_variants;
            const std::string prev_primary = state.stats.primary_variant;
            const std::string prev_family = state.stats.primary_operator_family;
            try {
                handled = ops_detail::ExecuteTopNOverAggregate(state, *topn_node, stage_out);
            } catch (const FlatVarcharOverflowException &) {
                state.stats.executed_variants = prev_variants;
                state.stats.primary_variant = prev_primary;
                state.stats.primary_operator_family = prev_family;
                stage_out = DeviceTable();
                handled = false;
            }
        }
        if (!handled) {
            handled = ExecutePartitionedChunkedTopNOverAgg(state, *topn_node, stage_out) ||
                      ops_detail::ExecutePartitionedTopNOverDistinctAgg(state, *topn_node, stage_out, 0);
        }
    }
    if (!handled) return false;
    stage_out = ApplyProjChain(state, outer_projs, std::move(stage_out));
    observed_input_rows_out = stage_out.row_count;
    observed_groups_out = stage_out.row_count;
    out_table = std::move(stage_out);
    return true;
}

} // namespace agg_sink_detail

} // namespace tenzza
} // namespace duckdb
