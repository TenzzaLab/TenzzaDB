// SPDX-License-Identifier: Apache-2.0
// Strangler Fig GPU Pipeline Executor implementation.
// Strict -std=c++11; ZERO includes of optimizer/; ZERO global mutable statics.

#include "executor/pipeline_executor.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/main/client_context.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace duckdb {
namespace tenzza {

namespace {

uint32_t ClampStreamCount(uint32_t n) {
    if (n < 2u) {
        return 2u;
    }
    if (n > 3u) {
        return 3u;
    }
    return n;
}

bool DetectVramPrecheckSkipped(const GpuPipelineGraph &graph,
                               const ExecNode *legacy_root_opt,
                               uint64_t &required_bytes_out,
                               std::string &reason_out) {
    required_bytes_out = graph.total_estimated_vram_bytes;
    reason_out.clear();

    if (legacy_root_opt != nullptr && legacy_root_opt->phys_plan.skip_gpu_over_vram) {
        if (legacy_root_opt->phys_plan.estimated_vram_bytes > required_bytes_out) {
            required_bytes_out = legacy_root_opt->phys_plan.estimated_vram_bytes;
        }
        reason_out = "VRAM_PRECHECK_SKIPPED_INDIVISIBLE_BREAKER";
        return true;
    }

    for (size_t i = 0u; i < graph.stages.size(); ++i) {
        const GpuPipelineStage &st = graph.stages[i];
        for (size_t j = 0u; j < st.physical_nodes.size(); ++j) {
            if (st.physical_nodes[j] != nullptr && st.physical_nodes[j]->skip_gpu_over_vram) {
                if (st.physical_nodes[j]->estimated_vram_bytes > required_bytes_out) {
                    required_bytes_out = st.physical_nodes[j]->estimated_vram_bytes;
                }
                reason_out = "VRAM_PRECHECK_SKIPPED_INDIVISIBLE_BREAKER";
                return true;
            }
        }
        for (size_t j = 0u; j < st.nodes.size(); ++j) {
            if (st.nodes[j] != nullptr && st.nodes[j]->phys_plan.skip_gpu_over_vram) {
                if (st.nodes[j]->phys_plan.estimated_vram_bytes > required_bytes_out) {
                    required_bytes_out = st.nodes[j]->phys_plan.estimated_vram_bytes;
                }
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
    if (n == 0u) {
        return order;
    }

    std::unordered_map<uint32_t, size_t> id_to_idx;
    for (size_t i = 0u; i < n; ++i) {
        id_to_idx[graph.stages[i].stage_id] = i;
    }

    std::vector<uint32_t> indegree(n, 0u);
    std::vector<std::vector<size_t>> adj(n);
    for (size_t i = 0u; i < n; ++i) {
        const std::vector<uint32_t> &ups = graph.stages[i].upstream_stage_ids;
        for (size_t u = 0u; u < ups.size(); ++u) {
            const std::unordered_map<uint32_t, size_t>::const_iterator it = id_to_idx.find(ups[u]);
            if (it != id_to_idx.end() && it->second != i) {
                adj[it->second].push_back(i);
                ++indegree[i];
            }
        }
    }

    std::vector<size_t> ready;
    ready.reserve(n);
    for (size_t i = 0u; i < n; ++i) {
        if (indegree[i] == 0u) {
            ready.push_back(i);
        }
    }

    std::vector<uint8_t> visited(n, 0u);
    size_t head = 0u;
    while (head < ready.size()) {
        const size_t cur = ready[head++];
        if (visited[cur] != 0u) {
            continue;
        }
        visited[cur] = 1u;
        order.push_back(cur);
        for (size_t k = 0u; k < adj[cur].size(); ++k) {
            const size_t nxt = adj[cur][k];
            if (indegree[nxt] > 0u) {
                --indegree[nxt];
                if (indegree[nxt] == 0u) {
                    ready.push_back(nxt);
                }
            }
        }
    }

    for (size_t i = 0u; i < n; ++i) {
        if (visited[i] == 0u) {
            order.push_back(i);
        }
    }
    return order;
}

const ExecNode *FindStageSinkNode(const GpuPipelineStage &stage) {
    if (stage.nodes.empty()) {
        return nullptr;
    }
    return stage.nodes.back();
}

// Stack-local RAII guard guaranteeing `registry.DrainAllOnAbort(stream_ctx)` always
// runs BEFORE `~PipelineBufferRegistry()` and `~PipelineStreamContext()` on every exit path.
class ScopedRegistryDrain {
public:
    ScopedRegistryDrain(PipelineBufferRegistry &registry, const PipelineStreamContext &stream_ctx)
        : registry_(registry), stream_ctx_(stream_ctx) {}

    ~ScopedRegistryDrain() noexcept {
        registry_.DrainAllOnAbort(stream_ctx_);
    }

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

PipelineStreamContext::PipelineStreamContext(DeviceId device_id,
                                             uint32_t num_streams,
                                             uint64_t external_cancel_token)
    : device_id_(device_id),
      num_streams_(ClampStreamCount(num_streams)),
      stream_ring_handle_(0ULL),
      cancel_token_handle_(external_cancel_token),
      owns_cancel_token_(false) {
    if (!IsPrimitivesEngineLoadedNow()) {
        return;
    }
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
    if (stream_ring_handle_ == 0ULL || !IsPrimitivesEngineLoadedNow()) {
        return nullptr;
    }
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (papi.stream_ring_get_stream == nullptr) {
        return nullptr;
    }
    TenzzaStream s = nullptr;
    if (papi.stream_ring_get_stream(stream_ring_handle_, slot % num_streams_, &s) ==
        TENZZA_PRIM_OK) {
        return s;
    }
    return nullptr;
}

void PipelineStreamContext::SyncSlot(uint32_t slot) const {
    if (stream_ring_handle_ == 0ULL || !IsPrimitivesEngineLoadedNow()) {
        return;
    }
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (papi.stream_ring_record_and_wait == nullptr) {
        return;
    }
    const int32_t rc = papi.stream_ring_record_and_wait(stream_ring_handle_, slot % num_streams_,
                                                        cancel_token_handle_);
    if (rc == TENZZA_PRIM_ERR_CANCELLED) {
        throw InterruptException();
    }
    CheckPrimStatus(rc, "PipelineStreamContext:stream_ring_record_and_wait");
}

void PipelineStreamContext::SyncAll() const {
    if (stream_ring_handle_ == 0ULL || !IsPrimitivesEngineLoadedNow()) {
        return;
    }
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (papi.stream_ring_sync_all == nullptr) {
        return;
    }
    const int32_t rc = papi.stream_ring_sync_all(stream_ring_handle_, cancel_token_handle_);
    if (rc == TENZZA_PRIM_ERR_CANCELLED) {
        throw InterruptException();
    }
    CheckPrimStatus(rc, "PipelineStreamContext:stream_ring_sync_all");
}

void PipelineStreamContext::SyncAllNoThrow() const noexcept {
    if (stream_ring_handle_ == 0ULL || !IsPrimitivesEngineLoadedNow()) {
        return;
    }
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (papi.stream_ring_sync_all != nullptr) {
        (void)papi.stream_ring_sync_all(stream_ring_handle_, cancel_token_handle_);
    }
}

// ============================================================================
// PipelineBufferRegistry
// ============================================================================

const uint32_t PipelineBufferRegistry::kAnyStreamSlot;

void PipelineBufferRegistry::SyncTouchedMask(uint32_t mask,
                                             const PipelineStreamContext &stream_ctx) {
    if (mask == 0u) {
        return;
    }
    const uint32_t num = stream_ctx.NumStreams();
    for (uint32_t s = 0u; s < num && s < 32u; ++s) {
        if ((mask & (1u << s)) != 0u) {
            stream_ctx.SyncSlot(s);
        }
    }
}

void PipelineBufferRegistry::Publish(uint32_t buffer_id,
                                     DeviceTable &&table,
                                     std::vector<StreamScopedDeviceBuf> &&owned_bufs,
                                     uint32_t consumer_ref_count,
                                     DeviceId device_id,
                                     uint32_t stream_slot,
                                     uint64_t approx_bytes,
                                     const PipelineStreamContext *stream_ctx_opt) {
    // Synchronize and release any previously published entry for `buffer_id` before replacing
    // (or discarding when `consumer_ref_count == 0u`).
    const std::unordered_map<uint32_t, Entry>::iterator existing = entries_.find(buffer_id);
    if (existing != entries_.end()) {
        if (stream_ctx_opt != nullptr) {
            SyncTouchedMask(existing->second.touched_stream_mask, *stream_ctx_opt);
        }
        for (size_t i = 0u; i < existing->second.owned_bufs.size(); ++i) {
            existing->second.owned_bufs[i].ReleaseAsync();
        }
        entries_.erase(existing);
    }

    if (consumer_ref_count == 0u) {
        if (stream_ctx_opt != nullptr) {
            stream_ctx_opt->SyncSlot(stream_slot);
        }
        for (size_t i = 0u; i < owned_bufs.size(); ++i) {
            owned_bufs[i].ReleaseAsync();
        }
        return;
    }

    const uint32_t norm_slot =
        (stream_ctx_opt != nullptr) ? (stream_slot % stream_ctx_opt->NumStreams())
                                    : (stream_slot % 32u);
    Entry entry;
    entry.table = std::move(table);
    entry.owned_bufs = std::move(owned_bufs);
    entry.remaining_consumers = consumer_ref_count;
    entry.device_id = device_id;
    entry.last_stream_slot = norm_slot;
    entry.touched_stream_mask = (1u << norm_slot);
    entry.approx_bytes = approx_bytes;
    entries_.emplace(buffer_id, std::move(entry));
}

const PipelineBufferRegistry::Entry *PipelineBufferRegistry::AcquireReadOnly(
    uint32_t buffer_id) const {
    const std::unordered_map<uint32_t, Entry>::const_iterator it = entries_.find(buffer_id);
    if (it == entries_.end()) {
        return nullptr;
    }
    return &it->second;
}

bool PipelineBufferRegistry::HasBuffer(uint32_t buffer_id) const {
    return entries_.find(buffer_id) != entries_.end();
}

uint32_t PipelineBufferRegistry::RemainingConsumers(uint32_t buffer_id) const {
    const std::unordered_map<uint32_t, Entry>::const_iterator it = entries_.find(buffer_id);
    return (it == entries_.end()) ? 0u : it->second.remaining_consumers;
}

uint32_t PipelineBufferRegistry::TouchedStreamMask(uint32_t buffer_id) const {
    const std::unordered_map<uint32_t, Entry>::const_iterator it = entries_.find(buffer_id);
    return (it == entries_.end()) ? 0u : it->second.touched_stream_mask;
}

uint64_t PipelineBufferRegistry::LiveApproxBytes() const {
    uint64_t total = 0ULL;
    for (std::unordered_map<uint32_t, Entry>::const_iterator it = entries_.begin();
         it != entries_.end(); ++it) {
        total += it->second.approx_bytes;
    }
    return total;
}

bool PipelineBufferRegistry::ReleaseConsumer(uint32_t buffer_id,
                                             const PipelineStreamContext &stream_ctx,
                                             uint32_t consumer_stream_slot) {
    const std::unordered_map<uint32_t, Entry>::iterator it = entries_.find(buffer_id);
    if (it == entries_.end()) {
        return false;
    }
    const uint32_t num = stream_ctx.NumStreams();
    if (consumer_stream_slot == kAnyStreamSlot) {
        it->second.touched_stream_mask |= ((1u << num) - 1u);
    } else {
        const uint32_t norm_slot = consumer_stream_slot % num;
        it->second.touched_stream_mask |= (1u << norm_slot);
        it->second.last_stream_slot = norm_slot;
    }

    if (it->second.remaining_consumers > 1u) {
        --it->second.remaining_consumers;
        return false;
    }

    if (consumer_stream_slot == kAnyStreamSlot) {
        stream_ctx.SyncAll();
    } else {
        SyncTouchedMask(it->second.touched_stream_mask, stream_ctx);
    }
    for (size_t i = 0u; i < it->second.owned_bufs.size(); ++i) {
        it->second.owned_bufs[i].ReleaseAsync();
    }
    entries_.erase(it);
    return true;
}

void PipelineBufferRegistry::DrainAllOnAbort(const PipelineStreamContext &stream_ctx) noexcept {
    if (entries_.empty()) {
        return;
    }
    stream_ctx.SyncAllNoThrow();
    for (std::unordered_map<uint32_t, Entry>::iterator it = entries_.begin();
         it != entries_.end(); ++it) {
        for (size_t i = 0u; i < it->second.owned_bufs.size(); ++i) {
            it->second.owned_bufs[i].ReleaseAsync();
        }
    }
    entries_.clear();
}

// ============================================================================
// LegacyExecNodeStageAdapter
// ============================================================================

void LegacyExecNodeStageAdapter::Execute(ExecutionContext &exec_ctx,
                                         const ExecNode &root,
                                         const std::string &forced_variant,
                                         DeviceId device_id,
                                         ColumnDataCollection &out_collection,
                                         ExecutionStats &stats_out,
                                         TenzzaClientContextState *hook_state,
                                         const LegacyStageExecCallback *override_cb_opt) {
    if (override_cb_opt != nullptr && *override_cb_opt) {
        (*override_cb_opt)(exec_ctx, root, forced_variant, device_id, out_collection, stats_out,
                           hook_state);
        return;
    }
    ExecuteExecTreeOnGpu(exec_ctx, root, forced_variant, device_id, out_collection, stats_out,
                         hook_state);
}

// ============================================================================
// GpuPipelineExecutor
// ============================================================================

GpuPipelineExecOutcome GpuPipelineExecutor::Execute(
    ExecutionContext &exec_ctx,
    const GpuPipelineGraph &graph,
    const ExecNode *legacy_root_opt,
    TenzzaExecutionMode exec_mode,
    DeviceId device_id,
    ColumnDataCollection &out_collection,
    ExecutionStats &stats_out,
    TenzzaClientContextState *hook_state,
    GpuProfileCollector *profile_opt,
    const LegacyStageExecCallback *legacy_override_opt) {
    ThrowIfContextInterrupted(exec_ctx.client);

    GpuPipelineExecOutcome outcome;
    const bool allow_auto_cpu_fallback =
        (exec_mode == TenzzaExecutionMode::AUTO && !IsTenzzaRequired(exec_ctx.client));

    // Fast <0.1 ms pre-check skip before any VRAM or stream allocation.
    uint64_t precheck_required_bytes = 0ULL;
    std::string precheck_reason;
    if (DetectVramPrecheckSkipped(graph, legacy_root_opt, precheck_required_bytes,
                                  precheck_reason)) {
        if (profile_opt != nullptr) {
            profile_opt->RecordHostFallbackReason(precheck_reason);
        }
        outcome.executed_on_gpu = false;
        outcome.host_fallback_reason = precheck_reason;
        if (allow_auto_cpu_fallback) {
            outcome.cpu_fallback_requested = true;
            return outcome;
        }
        throw GpuVramBudgetExceeded(precheck_required_bytes, 0ULL, precheck_reason);
    }

    PipelineStreamContext stream_ctx(device_id, 2u);
    PipelineBufferRegistry registry;
    ScopedRegistryDrain registry_drain_guard(registry, stream_ctx);
    AqeRuntimeDriver aqe_driver(graph.stats_feedback_sink, profile_opt, graph.execution_tier);

    // Pre-compute exact consumer ref counts for intermediate stage buffers.
    std::unordered_map<uint32_t, uint32_t> stage_consumer_counts;
    for (size_t i = 0u; i < graph.stages.size(); ++i) {
        const std::vector<uint32_t> &ups = graph.stages[i].upstream_stage_ids;
        for (size_t u = 0u; u < ups.size(); ++u) {
            ++stage_consumer_counts[ups[u]];
        }
    }

    // Index outgoing breakers by producer_stage_id for AQE checkpoint evaluation.
    std::unordered_map<uint32_t, std::vector<const PipelineBreaker *>> stage_breakers;
    for (size_t i = 0u; i < graph.breakers.size(); ++i) {
        stage_breakers[graph.breakers[i].producer_stage_id].push_back(&graph.breakers[i]);
    }

    const std::vector<size_t> topo_indices = ComputeTopologicalStageIndices(graph);
    bool legacy_root_executed = false;

    try {
        for (size_t step = 0u; step < topo_indices.size(); ++step) {
            ThrowIfContextInterrupted(exec_ctx.client);
            const GpuPipelineStage &stage = graph.stages[topo_indices[step]];
            const uint32_t slot = static_cast<uint32_t>(step % stream_ctx.NumStreams());
            ++outcome.stages_scheduled;

            // Strangler Fig dispatch: execute root ExecNode tree via isolated legacy adapter.
            bool stage_has_measured_output = false;
            if (legacy_root_opt != nullptr && !legacy_root_executed &&
                (stage.stage_id == graph.root_stage_id || step + 1u == topo_indices.size())) {
                LegacyExecNodeStageAdapter::Execute(exec_ctx, *legacy_root_opt, std::string(),
                                                    device_id, out_collection, stats_out,
                                                    hook_state, legacy_override_opt);
                legacy_root_executed = true;
                stage_has_measured_output = stats_out.executed_on_gpu;
            }

            // Register placeholder slot for non-root intermediate stages so downstream
            // stages deterministically exercise ref-counted lifecycle & multi-slot sync.
            if (stage.stage_id != graph.root_stage_id) {
                const uint32_t refs = stage_consumer_counts[stage.stage_id];
                if (refs > 0u) {
                    DeviceTable empty_tbl;
                    empty_tbl.device_id = device_id;
                    std::vector<StreamScopedDeviceBuf> empty_bufs;
                    registry.Publish(stage.stage_id, std::move(empty_tbl), std::move(empty_bufs),
                                     refs, device_id, slot, stage.estimated_vram_bytes,
                                     &stream_ctx);
                }
            }

            // Evaluate breaker AQE checkpoints; ONLY feed observed stats into
            // `stats_feedback_sink` when real measured execution counts exist (NEVER pollute
            // RuntimeStatsCache with unmeasured estimates from legacy/placeholder stages!).
            const std::unordered_map<uint32_t, std::vector<const PipelineBreaker *>>::const_iterator
                bit = stage_breakers.find(stage.stage_id);
            if (bit != stage_breakers.end()) {
                const ExecNode *sink_node = FindStageSinkNode(stage);
                for (size_t b = 0u; b < bit->second.size(); ++b) {
                    const PipelineBreaker &br = *bit->second[b];
                    AqeBreakerMetrics m;
                    m.breaker_id = br.breaker_id;
                    if (stage_has_measured_output) {
                        m.actual_rows = static_cast<uint64_t>(out_collection.Count());
                        m.actual_bytes = stats_out.peak_scratch_bytes;
                    } else {
                        m.actual_rows = br.estimated_rows;
                        m.actual_bytes = br.estimated_bytes;
                    }
                    AqeRuntimeDecision dec;
                    (void)aqe_driver.EvaluateBreakerReplan(br, sink_node, m, dec,
                                                           stage_has_measured_output);
                    ++outcome.breakers_evaluated;
                }
            }

            // Release upstream stage buffers recording this consumer's stream slot.
            for (size_t u = 0u; u < stage.upstream_stage_ids.size(); ++u) {
                (void)registry.ReleaseConsumer(stage.upstream_stage_ids[u], stream_ctx, slot);
            }
        }

        // Handle empty-graph fallback cleanly if legacy_root_opt was supplied directly.
        if (legacy_root_opt != nullptr && !legacy_root_executed) {
            LegacyExecNodeStageAdapter::Execute(exec_ctx, *legacy_root_opt, std::string(),
                                                device_id, out_collection, stats_out, hook_state,
                                                legacy_override_opt);
            legacy_root_executed = true;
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
        if (profile_opt != nullptr) {
            profile_opt->RecordHostFallbackReason(reason);
        }
        outcome.executed_on_gpu = false;
        outcome.host_fallback_reason = reason;
        outcome.aqe_triggers = aqe_driver.RecordedTriggers();
        if (allow_auto_cpu_fallback) {
            outcome.cpu_fallback_requested = true;
            return outcome;
        }
        throw;
    } catch (...) {
        registry.DrainAllOnAbort(stream_ctx);
        throw;
    }
}

} // namespace tenzza
} // namespace duckdb
