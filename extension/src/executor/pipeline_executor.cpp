// SPDX-License-Identifier: Apache-2.0
// Strangler Fig GPU Pipeline Executor with migrated `ScanFilterProj` stage backed by
// `GpuScanSource`, `PipelineStreamContext` (`StreamRing`), `AqeOverflowRetry`, and fail-fast
// 0-leak `GpuVramBudgetExceeded` handling (Slice S-4C2).
// Strict -std=c++11; ZERO includes of optimizer/; ZERO stream-0 syncs; ZERO global mutable statics;
// Tier-2 policy via PhysicalNodePlan/ExecutionTier.

#include "executor/pipeline_executor.hpp"

#include "executor/operators/agg_sink.hpp"
#include "executor/operators/scan_source.hpp"
#include "executor/result_emit.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/main/client_context.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace duckdb {
namespace tenzza {

bool TryDrainHostBackedTableToCollection(const ExecRuntimeState &state, const DeviceTable &tbl,
                                         ColumnDataCollection &dst);

namespace {

uint32_t ClampStreamCount(uint32_t n) {
    return n < 2u ? 2u : (n > 3u ? 3u : n);
}

bool DetectVramPrecheckSkipped(const GpuPipelineGraph &graph, const ExecNode *legacy_root_opt,
                               uint64_t &required_bytes_out, std::string &reason_out) {
    required_bytes_out = graph.total_estimated_vram_bytes;
    reason_out.clear();
    if (legacy_root_opt != nullptr && legacy_root_opt->phys_plan.skip_gpu_over_vram) {
        required_bytes_out =
            std::max<uint64_t>(required_bytes_out, legacy_root_opt->phys_plan.estimated_vram_bytes);
        reason_out = "VRAM_PRECHECK_SKIPPED_INDIVISIBLE_BREAKER";
        return true;
    }
    for (size_t i = 0u; i < graph.stages.size(); ++i) {
        const GpuPipelineStage &st = graph.stages[i];
        for (size_t j = 0u; j < st.physical_nodes.size(); ++j) {
            if (st.physical_nodes[j] != nullptr && st.physical_nodes[j]->skip_gpu_over_vram) {
                required_bytes_out = std::max<uint64_t>(required_bytes_out,
                                                        st.physical_nodes[j]->estimated_vram_bytes);
                reason_out = "VRAM_PRECHECK_SKIPPED_INDIVISIBLE_BREAKER";
                return true;
            }
        }
        for (size_t j = 0u; j < st.nodes.size(); ++j) {
            if (st.nodes[j] != nullptr && st.nodes[j]->phys_plan.skip_gpu_over_vram) {
                required_bytes_out = std::max<uint64_t>(required_bytes_out,
                                                        st.nodes[j]->phys_plan.estimated_vram_bytes);
                reason_out = "VRAM_PRECHECK_SKIPPED_INDIVISIBLE_BREAKER";
                return true;
            }
        }
    }
    return false;
}

std::vector<size_t> ComputeTopologicalStageIndices(const GpuPipelineGraph &graph) {
    const size_t n = graph.stages.size();
    std::vector<size_t> order;
    order.reserve(n);
    if (n == 0u) { return order; }
    std::unordered_map<uint32_t, size_t> id_to_idx;
    for (size_t i = 0u; i < n; ++i) { id_to_idx[graph.stages[i].stage_id] = i; }
    std::vector<uint32_t> indegree(n, 0u);
    std::vector<std::vector<size_t>> adj(n);
    for (size_t i = 0u; i < n; ++i) {
        const std::vector<uint32_t> &ups = graph.stages[i].upstream_stage_ids;
        for (size_t u = 0u; u < ups.size(); ++u) {
            const auto it = id_to_idx.find(ups[u]);
            if (it != id_to_idx.end() && it->second != i) {
                adj[it->second].push_back(i);
                ++indegree[i];
            }
        }
    }
    std::vector<size_t> ready;
    ready.reserve(n);
    for (size_t i = 0u; i < n; ++i) {
        if (indegree[i] == 0u) { ready.push_back(i); }
    }
    std::vector<uint8_t> visited(n, 0u);
    for (size_t head = 0u; head < ready.size(); ++head) {
        const size_t cur = ready[head];
        if (visited[cur] != 0u) { continue; }
        visited[cur] = 1u;
        order.push_back(cur);
        for (size_t k = 0u; k < adj[cur].size(); ++k) {
            const size_t nxt = adj[cur][k];
            if (indegree[nxt] > 0u && --indegree[nxt] == 0u) { ready.push_back(nxt); }
        }
    }
    for (size_t i = 0u; i < n; ++i) {
        if (visited[i] == 0u) { order.push_back(i); }
    }
    return order;
}

const ExecNode *FindStageSinkNode(const GpuPipelineStage &stage) {
    return stage.nodes.empty() ? nullptr : stage.nodes.back();
}

GpuVramBudgetExceeded WrapOomAsVramBudgetExceeded(DeviceId device_id, const std::string &raw) {
    uint64_t budget = 0ULL, live = 0ULL;
    if (IsPrimitivesEngineLoadedNow()) {
        const PrimitivesApiTable &papi = GetPrimitivesApi();
        if (papi.mem_arbitrator_stats != nullptr) {
            TenzzaMemoryArbitratorStats st;
            std::memset(&st, 0, sizeof(st));
            if (papi.mem_arbitrator_stats(static_cast<int32_t>(device_id), &st) == TENZZA_PRIM_OK) {
                budget = st.effective_budget_bytes;
                live = st.store_live_bytes + st.query_live_bytes + st.scratch_live_bytes;
            }
        }
    }
    const uint64_t req = std::max<uint64_t>(live + 1ULL, budget + 1ULL);
    return GpuVramBudgetExceeded(req, budget, "GpuVramBudgetExceeded / GPU_VRAM_OOM: " + raw);
}

class ScopedRegistryDrain {
public:
    ScopedRegistryDrain(PipelineBufferRegistry &registry, const PipelineStreamContext &stream_ctx)
        : registry_(registry), stream_ctx_(stream_ctx) {}
    ~ScopedRegistryDrain() noexcept { registry_.DrainAllOnAbort(stream_ctx_); }
    ScopedRegistryDrain(const ScopedRegistryDrain &) = delete;
    ScopedRegistryDrain &operator=(const ScopedRegistryDrain &) = delete;
private:
    PipelineBufferRegistry &registry_;
    const PipelineStreamContext &stream_ctx_;
};



} // namespace

// ============================================================================
// PipelineStreamContext
// ============================================================================

PipelineStreamContext::PipelineStreamContext(DeviceId device_id, uint32_t num_streams,
                                             uint64_t external_cancel_token)
    : device_id_(device_id), num_streams_(ClampStreamCount(num_streams)),
      stream_ring_handle_(0ULL), cancel_token_handle_(external_cancel_token),
      owns_cancel_token_(false) {
    if (!IsPrimitivesEngineLoadedNow()) { return; }
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (cancel_token_handle_ == 0ULL && papi.HasCancelTokenApi()) {
        uint64_t tok = 0ULL;
        if (papi.cancel_token_create(device_id_, &tok) == TENZZA_PRIM_OK && tok != 0ULL) {
            cancel_token_handle_ = tok;
            owns_cancel_token_ = true;
        }
    }
    if (papi.HasMorselPipelineApi()) {
        uint64_t ring = 0ULL;
        if (papi.stream_ring_create(device_id_, num_streams_, &ring) == TENZZA_PRIM_OK &&
            ring != 0ULL) {
            stream_ring_handle_ = ring;
        }
    }
}

PipelineStreamContext::~PipelineStreamContext() {
    if (!IsPrimitivesEngineLoadedNow()) {
        stream_ring_handle_ = 0ULL;
        cancel_token_handle_ = 0ULL;
        owns_cancel_token_ = false;
        return;
    }
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (stream_ring_handle_ != 0ULL) {
        if (papi.stream_ring_sync_all != nullptr) {
            (void)papi.stream_ring_sync_all(stream_ring_handle_, cancel_token_handle_);
        }
        if (papi.stream_ring_destroy != nullptr) {
            (void)papi.stream_ring_destroy(stream_ring_handle_);
        }
        stream_ring_handle_ = 0ULL;
    }
    if (owns_cancel_token_ && cancel_token_handle_ != 0ULL &&
        papi.cancel_token_destroy != nullptr) {
        (void)papi.cancel_token_destroy(cancel_token_handle_);
    }
    cancel_token_handle_ = 0ULL;
    owns_cancel_token_ = false;
}

TenzzaStream PipelineStreamContext::GetStream(uint32_t slot) const {
    if (stream_ring_handle_ == 0ULL || !IsPrimitivesEngineLoadedNow()) { return nullptr; }
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    TenzzaStream s = nullptr;
    if (papi.stream_ring_get_stream != nullptr &&
        papi.stream_ring_get_stream(stream_ring_handle_, slot % num_streams_, &s) ==
            TENZZA_PRIM_OK) {
        return s;
    }
    return nullptr;
}

void PipelineStreamContext::SyncSlot(uint32_t slot) const {
    if (stream_ring_handle_ == 0ULL || !IsPrimitivesEngineLoadedNow()) { return; }
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (papi.stream_ring_record_and_wait == nullptr) { return; }
    const int32_t rc = papi.stream_ring_record_and_wait(stream_ring_handle_, slot % num_streams_,
                                                        cancel_token_handle_);
    if (rc == TENZZA_PRIM_ERR_CANCELLED) { throw InterruptException(); }
    CheckPrimStatus(rc, "PipelineStreamContext:stream_ring_record_and_wait");
}

void PipelineStreamContext::SyncAll() const {
    if (stream_ring_handle_ == 0ULL || !IsPrimitivesEngineLoadedNow()) { return; }
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (papi.stream_ring_sync_all == nullptr) { return; }
    const int32_t rc = papi.stream_ring_sync_all(stream_ring_handle_, cancel_token_handle_);
    if (rc == TENZZA_PRIM_ERR_CANCELLED) { throw InterruptException(); }
    CheckPrimStatus(rc, "PipelineStreamContext:stream_ring_sync_all");
}

void PipelineStreamContext::SyncAllNoThrow() const noexcept {
    if (stream_ring_handle_ == 0ULL || !IsPrimitivesEngineLoadedNow()) { return; }
    try {
        const PrimitivesApiTable &papi = GetPrimitivesApi();
        if (papi.stream_ring_sync_all != nullptr) {
            (void)papi.stream_ring_sync_all(stream_ring_handle_, cancel_token_handle_);
        }
    } catch (...) {}
}

// ============================================================================
// PipelineBufferRegistry
// ============================================================================

void PipelineBufferRegistry::SyncTouchedMask(uint32_t mask,
                                             const PipelineStreamContext &stream_ctx) {
    if (mask == 0u || !stream_ctx.HasActiveRing()) { return; }
    const uint32_t n = stream_ctx.NumStreams();
    for (uint32_t s = 0u; s < n && s < 32u; ++s) {
        if ((mask & (1u << s)) != 0u) { stream_ctx.SyncSlot(s); }
    }
}

void PipelineBufferRegistry::Publish(uint32_t buffer_id, DeviceTable &&table,
                                     std::vector<StreamScopedDeviceBuf> &&owned_bufs,
                                     uint32_t consumer_ref_count, DeviceId device_id,
                                     uint32_t stream_slot, uint64_t approx_bytes,
                                     const PipelineStreamContext *stream_ctx_opt) {
    auto existing = entries_.find(buffer_id);
    if (existing != entries_.end()) {
        if (stream_ctx_opt != nullptr) {
            SyncTouchedMask(existing->second.touched_stream_mask, *stream_ctx_opt);
        }
        entries_.erase(existing);
    }
    if (consumer_ref_count == 0u) {
        if (stream_ctx_opt != nullptr) { stream_ctx_opt->SyncSlot(stream_slot); }
        owned_bufs.clear();
        table = DeviceTable();
        return;
    }
    Entry entry;
    entry.table = std::move(table);
    entry.owned_bufs = std::move(owned_bufs);
    entry.remaining_consumers = consumer_ref_count;
    entry.device_id = device_id;
    entry.last_stream_slot = stream_slot;
    entry.touched_stream_mask = (1u << (stream_slot & 31u));
    entry.approx_bytes = approx_bytes;
    entries_[buffer_id] = std::move(entry);
}

const PipelineBufferRegistry::Entry *
PipelineBufferRegistry::AcquireReadOnly(uint32_t buffer_id) const {
    const auto it = entries_.find(buffer_id);
    return (it == entries_.end()) ? nullptr : &it->second;
}

bool PipelineBufferRegistry::HasBuffer(uint32_t buffer_id) const {
    return entries_.find(buffer_id) != entries_.end();
}

uint32_t PipelineBufferRegistry::RemainingConsumers(uint32_t buffer_id) const {
    const auto it = entries_.find(buffer_id);
    return (it == entries_.end()) ? 0u : it->second.remaining_consumers;
}

uint32_t PipelineBufferRegistry::TouchedStreamMask(uint32_t buffer_id) const {
    const auto it = entries_.find(buffer_id);
    return (it == entries_.end()) ? 0u : it->second.touched_stream_mask;
}

uint64_t PipelineBufferRegistry::LiveApproxBytes() const {
    uint64_t total = 0ULL;
    for (auto it = entries_.begin(); it != entries_.end(); ++it) {
        total += it->second.approx_bytes;
    }
    return total;
}

bool PipelineBufferRegistry::ReleaseConsumer(uint32_t buffer_id,
                                             const PipelineStreamContext &stream_ctx,
                                             uint32_t consumer_stream_slot) {
    auto it = entries_.find(buffer_id);
    if (it == entries_.end()) { return false; }
    Entry &e = it->second;
    if (consumer_stream_slot == kAnyStreamSlot) {
        const uint32_t n = std::min<uint32_t>(stream_ctx.NumStreams(), 31u);
        e.touched_stream_mask |= ((1u << n) - 1u);
    } else {
        e.touched_stream_mask |= (1u << (consumer_stream_slot & 31u));
    }
    if (e.remaining_consumers > 0u) { --e.remaining_consumers; }
    if (e.remaining_consumers > 0u) { return false; }
    SyncTouchedMask(e.touched_stream_mask, stream_ctx);
    entries_.erase(it);
    return true;
}

void PipelineBufferRegistry::DrainAllOnAbort(const PipelineStreamContext &stream_ctx) noexcept {
    try { stream_ctx.SyncAll(); } catch (...) {}
    entries_.clear();
}

// ============================================================================
// LegacyExecNodeStageAdapter & GpuPipelineExecutor
// ============================================================================

void LegacyExecNodeStageAdapter::Execute(ExecutionContext &exec_ctx, const ExecNode &root,
                                         const std::string &forced_variant, DeviceId device_id,
                                         ColumnDataCollection &out_collection,
                                         ExecutionStats &stats_out,
                                         TenzzaClientContextState *hook_state,
                                         const LegacyStageExecCallback *override_cb_opt) {
    if (override_cb_opt != nullptr && static_cast<bool>(*override_cb_opt)) {
        (*override_cb_opt)(exec_ctx, root, forced_variant, device_id, out_collection, stats_out,
                           hook_state);
        return;
    }
    ExecuteExecTreeOnGpu(exec_ctx, root, forced_variant, static_cast<int32_t>(device_id),
                         out_collection, stats_out, hook_state);
}

GpuPipelineExecOutcome GpuPipelineExecutor::Execute(
    ExecutionContext &exec_ctx, const GpuPipelineGraph &graph, const ExecNode *legacy_root_opt,
    TenzzaExecutionMode exec_mode, DeviceId device_id, ColumnDataCollection &out_collection,
    ExecutionStats &stats_out, TenzzaClientContextState *hook_state,
    GpuProfileCollector *profile_opt, const LegacyStageExecCallback *legacy_override_opt) {
    GpuPipelineExecOutcome outcome;
    const bool allow_auto_cpu_fallback =
        (exec_mode == TenzzaExecutionMode::AUTO && !IsTenzzaRequired(exec_ctx.client));

    // Step 1: <0.5 ms zero-allocation indivisible-breaker VRAM pre-check.
    uint64_t required_bytes = 0ULL;
    std::string skip_reason;
    if (DetectVramPrecheckSkipped(graph, legacy_root_opt, required_bytes, skip_reason)) {
        if (profile_opt != nullptr) { profile_opt->RecordHostFallbackReason(skip_reason); }
        outcome.executed_on_gpu = false;
        outcome.host_fallback_reason = skip_reason;
        if (allow_auto_cpu_fallback) {
            outcome.cpu_fallback_requested = true;
            return outcome;
        }
        throw GpuVramBudgetExceeded(required_bytes, 0ULL,
                                    "GpuVramBudgetExceeded / GPU_VRAM_OOM: " + skip_reason);
    }

    // Step 2: Per-query StreamRing + buffer registry + AQE runtime driver (0 global statics).
    PipelineStreamContext stream_ctx(device_id, 3u, 0ULL);
    PipelineBufferRegistry registry;
    ScopedRegistryDrain abort_guard(registry, stream_ctx);
    AqeRuntimeDriver aqe_driver(graph.stats_feedback_sink, profile_opt);

    std::unordered_map<uint32_t, uint32_t> stage_consumer_counts;
    for (size_t i = 0u; i < graph.stages.size(); ++i) {
        const auto &ups = graph.stages[i].upstream_stage_ids;
        for (size_t u = 0u; u < ups.size(); ++u) { ++stage_consumer_counts[ups[u]]; }
    }
    std::unordered_map<uint32_t, std::vector<const PipelineBreaker *>> stage_breakers;
    for (size_t i = 0u; i < graph.breakers.size(); ++i) {
        stage_breakers[graph.breakers[i].producer_stage_id].push_back(&graph.breakers[i]);
    }

    const std::vector<size_t> topo_indices = ComputeTopologicalStageIndices(graph);
    bool root_executed = false;

    try {
        for (size_t step = 0u; step < topo_indices.size(); ++step) {
            ThrowIfContextInterrupted(exec_ctx.client);
            const GpuPipelineStage &stage = graph.stages[topo_indices[step]];
            const uint32_t slot = static_cast<uint32_t>(step % stream_ctx.NumStreams());
            ++outcome.stages_scheduled;

            bool stage_has_measured_output = false;
            const bool is_root_stage =
                (stage.stage_id == graph.root_stage_id || step + 1u == topo_indices.size());

            // Migrated S-4C2 ScanFilterProj + S-4D ScanFilterAgg / TopNAgg push-pipeline stages
            // via GpuScanSource + GpuAggSink + StreamRing + AqeRuntimeDriver (sync-before-free).
            if (legacy_root_opt != nullptr && !root_executed && is_root_stage &&
                legacy_override_opt == nullptr && IsPrimitivesEngineLoadedNow()) {
                ExecRuntimeState rt_state(exec_ctx, static_cast<int32_t>(device_id),
                                          std::string(), stats_out, hook_state);
                rt_state.execution_tier = graph.execution_tier;
                rt_state.profiler = profile_opt;
                rt_state.cancel_token_handle = stream_ctx.CancelTokenHandle();
                rt_state.active_stream = stream_ctx.GetStream(slot);
                rt_state.active_node_plan = &legacy_root_opt->phys_plan;

                // Declare GPU stage_out BEFORE stack-local sync guard so StreamRing ALWAYS syncs
                // strictly before GPU buffer destructors on normal exit or exception unwind.
                DeviceTable stage_out;
                agg_sink_detail::ScopedAggStreamSyncFirstGuard stage_sync_guard(stream_ctx);
                bool migrated_handled = false;
                uint64_t obs_in_rows = 0ULL, obs_groups = 0ULL;

                if (stage.sink_breaker == PipelineBreakerKind::RootResult &&
                    stage.upstream_stage_ids.empty()) {
                    std::vector<const ExecNode *> ops_bottom_up;
                    const ExecNode *leaf_scan = nullptr;
                    if (scan_source_detail::UnwindLinearScanFilterProjChain(
                            *legacy_root_opt, ops_bottom_up, leaf_scan) &&
                        leaf_scan != nullptr &&
                        scan_source_detail::TryExecuteScanFilterProjStageOnPipeline(
                            rt_state, *legacy_root_opt, stream_ctx, stage_out)) {
                        migrated_handled = true;
                        if (stats_out.primary_variant.empty()) {
                            stats_out.primary_variant = "scan.filtered";
                            stats_out.primary_operator_family = "filtered_scan";
                        }
                    }
                }
                if (!migrated_handled &&
                    agg_sink_detail::TryExecuteScanFilterAggStageOnPipeline(
                        rt_state, *legacy_root_opt, stream_ctx, &aqe_driver, stage_out,
                        obs_in_rows, obs_groups)) {
                    migrated_handled = true;
                    if (stats_out.primary_variant.empty()) {
                        stats_out.primary_variant = "agg.a4_global_hash";
                        stats_out.primary_operator_family = "grouped_aggregate_scan";
                    }
                }
                if (!migrated_handled &&
                    agg_sink_detail::TryExecuteTopNAggStageOnPipeline(
                        rt_state, *legacy_root_opt, stream_ctx, &aqe_driver, stage_out,
                        obs_in_rows, obs_groups)) {
                    migrated_handled = true;
                    if (stats_out.primary_variant.empty()) {
                        const bool is_t1 = (graph.execution_tier == ExecutionTier::Tier1Base);
                        stats_out.primary_variant = is_t1 ? "agg.a4_global_hash" : "agg.a7_bloom_topk";
                        stats_out.primary_operator_family = is_t1 ? "grouped_aggregate_scan" : "grouped_agg_bloom_topk";
                    }
                }

                if (migrated_handled) {
                    stats_out.executed_on_gpu = true;
                    if (!TryDrainHostBackedTableToCollection(rt_state, stage_out, out_collection)) {
                        EnsureHostTableUploadedToGpu(rt_state, stage_out);
                        FastDownloadTableToCollection(exec_ctx.client, stage_out,
                                                      static_cast<int32_t>(device_id),
                                                      stream_ctx.CancelTokenHandle(),
                                                      out_collection);
                    }
                    root_executed = true;
                    stage_has_measured_output = true;
                }
            }

            if (legacy_root_opt != nullptr && !root_executed && is_root_stage) {
                LegacyExecNodeStageAdapter::Execute(exec_ctx, *legacy_root_opt, std::string(),
                                                    device_id, out_collection, stats_out,
                                                    hook_state, legacy_override_opt);
                root_executed = true;
                stage_has_measured_output = stats_out.executed_on_gpu;
            }

            if (stage.stage_id != graph.root_stage_id) {
                const uint32_t refs = stage_consumer_counts[stage.stage_id];
                if (refs > 0u) {
                    DeviceTable empty_tbl;
                    empty_tbl.device_id = static_cast<int32_t>(device_id);
                    std::vector<StreamScopedDeviceBuf> empty_bufs;
                    registry.Publish(stage.stage_id, std::move(empty_tbl), std::move(empty_bufs),
                                     refs, device_id, slot, stage.estimated_vram_bytes,
                                     &stream_ctx);
                }
            }

            const auto bit = stage_breakers.find(stage.stage_id);
            if (bit != stage_breakers.end()) {
                const ExecNode *sink_node = FindStageSinkNode(stage);
                for (size_t b = 0u; b < bit->second.size(); ++b) {
                    const PipelineBreaker &br = *bit->second[b];
                    AqeBreakerMetrics m;
                    m.breaker_id = br.breaker_id;
                    m.actual_rows = stage_has_measured_output
                                        ? static_cast<uint64_t>(out_collection.Count())
                                        : br.estimated_rows;
                    m.actual_bytes =
                        stage_has_measured_output ? stats_out.peak_scratch_bytes : br.estimated_bytes;
                    AqeRuntimeDecision dec;
                    (void)aqe_driver.EvaluateBreakerReplan(br, sink_node, m, dec,
                                                           stage_has_measured_output);
                    ++outcome.breakers_evaluated;
                }
            }

            for (size_t u = 0u; u < stage.upstream_stage_ids.size(); ++u) {
                (void)registry.ReleaseConsumer(stage.upstream_stage_ids[u], stream_ctx, slot);
            }
        }

        if (legacy_root_opt != nullptr && !root_executed) {
            LegacyExecNodeStageAdapter::Execute(exec_ctx, *legacy_root_opt, std::string(),
                                                device_id, out_collection, stats_out, hook_state,
                                                legacy_override_opt);
            root_executed = true;
        }

        stream_ctx.SyncAll();
        registry.DrainAllOnAbort(stream_ctx);
        outcome.executed_on_gpu = true;
        outcome.cpu_fallback_requested = false;
        outcome.aqe_triggers = aqe_driver.RecordedTriggers();
        return outcome;
    } catch (const InterruptException &) {
        registry.DrainAllOnAbort(stream_ctx);
        throw;
    } catch (const GpuVramBudgetExceeded &vram_ex) {
        registry.DrainAllOnAbort(stream_ctx);
        const std::string reason(vram_ex.what());
        if (profile_opt != nullptr) { profile_opt->RecordHostFallbackReason(reason); }
        outcome.executed_on_gpu = false;
        outcome.host_fallback_reason = reason;
        outcome.aqe_triggers = aqe_driver.RecordedTriggers();
        if (allow_auto_cpu_fallback) {
            outcome.cpu_fallback_requested = true;
            return outcome;
        }
        throw;
    } catch (const OutOfMemoryException &oom_ex) {
        registry.DrainAllOnAbort(stream_ctx);
        GpuVramBudgetExceeded typed_ex = WrapOomAsVramBudgetExceeded(device_id, oom_ex.what());
        const std::string reason(typed_ex.what());
        if (profile_opt != nullptr) { profile_opt->RecordHostFallbackReason(reason); }
        outcome.executed_on_gpu = false;
        outcome.host_fallback_reason = reason;
        outcome.aqe_triggers = aqe_driver.RecordedTriggers();
        if (allow_auto_cpu_fallback) {
            outcome.cpu_fallback_requested = true;
            return outcome;
        }
        throw typed_ex;
    } catch (...) {
        registry.DrainAllOnAbort(stream_ctx);
        throw;
    }
}

} // namespace tenzza
} // namespace duckdb
