// SPDX-License-Identifier: Apache-2.0
// Unified Push-Based Materialized CTE Sink (`MaterializedCteSink`), CTE Ref Source
// (`CteRefSource`), Correlated Delim Source (`DelimGetSource`), and DAG-CTE shared buffer
// helpers backed by ref-counted `PipelineBufferRegistry` (Slice S-4F1).
// Strict -std=c++11; ZERO optimizer/ includes; ZERO stream-0 syncs; ZERO TLS / global statics;
// ZERO throwing destructors; ZERO SC-07/SC-08 violations.
#pragma once

#include "abi/column_bridge.hpp"
#include "executor/dag_cte_cache.hpp"
#include "executor/expr_eval.hpp"
#include "executor/ops_agg_ext.hpp"
#include "executor/ops_internal.hpp"
#include "executor/operators/join_sink_probe.hpp"
#include "executor/pipeline_executor.hpp"
#include "plan/exec_ir.hpp"

#include "duckdb/common/exception.hpp"

#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>

namespace duckdb {
namespace tenzza {

namespace cte_delim_detail {

static const uint32_t kCteBufferIdBase = 0xC0000000u;
static const uint32_t kDagSharedBufferIdBase = 0xA0000000u;

// Stack-local RAII sync-first guard: ALWAYS declare strictly AFTER GPU locals.
class ScopedCteStreamSyncFirstGuard {
public:
    explicit ScopedCteStreamSyncFirstGuard(const PipelineStreamContext &ctx) : ctx_(ctx) {}
    ~ScopedCteStreamSyncFirstGuard() noexcept { ctx_.SyncAllNoThrow(); }
    ScopedCteStreamSyncFirstGuard(const ScopedCteStreamSyncFirstGuard &) = delete;
    ScopedCteStreamSyncFirstGuard &operator=(const ScopedCteStreamSyncFirstGuard &) = delete;
private:
    const PipelineStreamContext &ctx_;
};

// RAII guard scoping `state.active_node_plan` so child calls never inherit parent plan.
class ScopedCteActivePlanGuard {
public:
    ScopedCteActivePlanGuard(ExecRuntimeState &state, const PhysicalNodePlan *plan_opt)
        : state_(state), prev_(state.active_node_plan) { state_.active_node_plan = plan_opt; }
    ~ScopedCteActivePlanGuard() noexcept { state_.active_node_plan = prev_; }
    ScopedCteActivePlanGuard(const ScopedCteActivePlanGuard &) = delete;
    ScopedCteActivePlanGuard &operator=(const ScopedCteActivePlanGuard &) = delete;
private:
    ExecRuntimeState &state_;
    const PhysicalNodePlan *prev_;
};

// Non-throwing RAII guard draining any remaining consumer refs on a published registry entry.
class ScopedCteRegistryReleaseGuard {
public:
    ScopedCteRegistryReleaseGuard(PipelineBufferRegistry &reg, const PipelineStreamContext &ctx,
                                  uint32_t buf_id, uint32_t slot, uint32_t max_iters)
        : reg_(reg), ctx_(ctx), buf_id_(buf_id), slot_(slot), max_iters_(max_iters) {}
    ~ScopedCteRegistryReleaseGuard() noexcept {
        try {
            for (uint32_t i = 0u; i < max_iters_ && reg_.HasBuffer(buf_id_); ++i)
                if (reg_.ReleaseConsumer(buf_id_, ctx_, slot_)) break;
        } catch (...) { ctx_.SyncAllNoThrow(); }
    }
    ScopedCteRegistryReleaseGuard(const ScopedCteRegistryReleaseGuard &) = delete;
    ScopedCteRegistryReleaseGuard &operator=(const ScopedCteRegistryReleaseGuard &) = delete;
private:
    PipelineBufferRegistry &reg_;
    const PipelineStreamContext &ctx_;
    uint32_t buf_id_, slot_, max_iters_;
};

// Per-query stack of active CTE buffer IDs in `PipelineBufferRegistry` (zero TLS / statics).
struct CteRegistryState {
    std::unordered_map<idx_t, std::vector<uint32_t>> cte_buf_stacks;
    uint32_t next_cte_buf_id;
    CteRegistryState() : next_cte_buf_id(kCteBufferIdBase) {}
    uint32_t AllocateCteBufferId() { return next_cte_buf_id++; }
    uint32_t CurrentCteBufferId(idx_t cte_index) const {
        auto it = cte_buf_stacks.find(cte_index);
        return (it == cte_buf_stacks.end() || it->second.empty()) ? 0u : it->second.back();
    }
};

class ScopedCteBindingPush {
public:
    ScopedCteBindingPush(CteRegistryState &st, idx_t idx, uint32_t buf_id) : st_(st), idx_(idx) {
        st_.cte_buf_stacks[idx_].push_back(buf_id);
    }
    ~ScopedCteBindingPush() noexcept {
        auto it = st_.cte_buf_stacks.find(idx_);
        if (it != st_.cte_buf_stacks.end() && !it->second.empty()) {
            it->second.pop_back();
            if (it->second.empty()) st_.cte_buf_stacks.erase(it);
        }
    }
    ScopedCteBindingPush(const ScopedCteBindingPush &) = delete;
    ScopedCteBindingPush &operator=(const ScopedCteBindingPush &) = delete;
private:
    CteRegistryState &st_;
    idx_t idx_;
};

// RAII mirror into `state.cte_tables` so cross-TU child operators see the same shared buffers.
class ScopedLegacyCteMirror {
public:
    ScopedLegacyCteMirror(ExecRuntimeState &state, idx_t idx, DeviceTable &&tbl)
        : state_(state), idx_(idx), had_prev_(false) {
        auto it = state_.cte_tables.find(idx_);
        if (it != state_.cte_tables.end()) { had_prev_ = true; prev_ = std::move(it->second); }
        state_.cte_tables[idx_] = std::move(tbl);
    }
    ~ScopedLegacyCteMirror() noexcept {
        try { if (had_prev_) state_.cte_tables[idx_] = std::move(prev_); else state_.cte_tables.erase(idx_); } catch (...) {}
    }
    ScopedLegacyCteMirror(const ScopedLegacyCteMirror &) = delete;
    ScopedLegacyCteMirror &operator=(const ScopedLegacyCteMirror &) = delete;
private:
    ExecRuntimeState &state_;
    idx_t idx_;
    bool had_prev_;
    DeviceTable prev_;
};

inline uint64_t EstimateDeviceTableBytes(const DeviceTable &tbl) {
    uint64_t total = 0ULL;
    for (size_t c = 0u; c < tbl.columns.size(); ++c) {
        const DeviceColumn &col = tbl.columns[c];
        total += col.data.SizeBytes() + col.offsets.SizeBytes() + col.lengths.SizeBytes() +
                 col.valid_bits.SizeBytes() + col.dict_codes.SizeBytes() +
                 col.dict_valid_bits.SizeBytes() + col.indexed_row_ids.SizeBytes();
    }
    if (tbl.has_filter_bitmask) total += tbl.filter_bitmask.SizeBytes() + tbl.filter_surviving_row_ids.SizeBytes();
    return total;
}

inline uint32_t CountCteRefConsumersRecursive(const ExecNode &node, idx_t target_cte_index, uint32_t depth) {
    if (depth > 128u) return 0u;
    if (node.kind == ExecNodeKind::CTE_REF) return (node.cte_index == target_cte_index) ? 1u : 0u;
    if (node.kind == ExecNodeKind::MATERIALIZED_CTE && node.cte_index == target_cte_index)
        return (!node.children.empty() && node.children[0])
                   ? CountCteRefConsumersRecursive(*node.children[0], target_cte_index, depth + 1u) : 0u;
    uint32_t total = 0u;
    for (size_t i = 0u; i < node.children.size(); ++i)
        if (node.children[i]) total += CountCteRefConsumersRecursive(*node.children[i], target_cte_index, depth + 1u);
    return total;
}

inline bool ProjectSharedTableForConsumer(const DeviceTable &src, const DagSubtreeBinding &binding,
                                          const ExecNode &node, DeviceTable &out_table) {
    const bool identity = binding.output_col_map.empty();
    const size_t ncols = identity ? src.columns.size() : binding.output_col_map.size();
    if (ncols != node.output_bindings.size() || ncols != node.output_types.size()) return false;
    for (size_t i = 0u; i < ncols; ++i) {
        const size_t src_idx = identity ? i : static_cast<size_t>(binding.output_col_map[i]);
        if (src_idx >= src.columns.size() || src.columns[src_idx].logical_type != node.output_types[i]) return false;
    }
    if (identity) { DeviceTable shared = ShareTable(src); shared.bindings = node.output_bindings; out_table = std::move(shared); return true; }
    DeviceTable sliced; sliced.row_count = src.row_count; sliced.device_id = src.device_id; sliced.bindings = node.output_bindings;
    ops_detail::ShareFilterBitmaskMeta(src, sliced); sliced.columns.reserve(ncols);
    for (size_t i = 0u; i < ncols; ++i) sliced.columns.push_back(ShareColumn(src.columns[static_cast<size_t>(binding.output_col_map[i])]));
    out_table = std::move(sliced); return true;
}

// Publishes a DAG-shared table via PipelineBufferRegistry (sync-before-free RAII), mirrors into `cache`,
// and optionally projects via `(binding_opt, consumer_node_opt)`. Reuses `stream_ctx_opt` when provided.
inline bool PublishDagTableViaRegistry(ExecRuntimeState &state, uint64_t group_key, DagCteCache &cache,
                                       DeviceTable &&tbl, DeviceTable &out_table,
                                       const DagSubtreeBinding *binding_opt = nullptr,
                                       const ExecNode *consumer_node_opt = nullptr,
                                       const PipelineStreamContext *stream_ctx_opt = nullptr) {
    std::unique_ptr<PipelineStreamContext> owned_ctx;
    const PipelineStreamContext *ctx = stream_ctx_opt;
    if (ctx == nullptr) {
        owned_ctx.reset(new PipelineStreamContext(static_cast<DeviceId>(state.device_id), 2u, state.cancel_token_handle));
        ctx = owned_ctx.get();
    }
    PipelineBufferRegistry reg; DeviceTable result;
    const uint32_t buf_id = kDagSharedBufferIdBase | static_cast<uint32_t>(group_key & 0x0FFFFFFFu);
    const uint64_t approx = EstimateDeviceTableBytes(tbl);
    std::vector<StreamScopedDeviceBuf> empty_bufs;
    reg.Publish(buf_id, std::move(tbl), std::move(empty_bufs), 1u, static_cast<DeviceId>(state.device_id), 0u, approx, ctx);
    ScopedCteRegistryReleaseGuard rel_guard(reg, *ctx, buf_id, 0u, 2u);
    ScopedCteStreamSyncFirstGuard sync_guard(*ctx);
    const PipelineBufferRegistry::Entry *entry = reg.AcquireReadOnly(buf_id);
    if (entry == nullptr) return false;
    cache.StoreShared(group_key, entry->table);
    if (binding_opt != nullptr && consumer_node_opt != nullptr) {
        if (!ProjectSharedTableForConsumer(entry->table, *binding_opt, *consumer_node_opt, result)) return false;
    } else result = ShareTable(entry->table);
    out_table = std::move(result);
    return true;
}

inline DeviceTable ConvertCteMorselToDeviceTable(GpuMorsel &&m, DeviceId device_id,
                                                 const vector<ColumnBinding> *fallback_binds_opt = nullptr) {
    const int32_t dev = static_cast<int32_t>(device_id);
    DeviceTable t; t.device_id = dev;
    t.bindings = (!m.bindings.empty() || fallback_binds_opt == nullptr) ? std::move(m.bindings) : *fallback_binds_opt;
    t.columns.reserve(m.columns.size());
    if ((m.has_filter_bitmask || m.has_row_ids) && m.surviving_rows == 0ULL) {
        t.row_count = 0ULL;
        for (size_t i = 0u; i < m.columns.size(); ++i)
            t.columns.push_back(AllocateDeviceColumn(m.columns[i].column.logical_type, m.columns[i].column.dtype, 0ULL, 0ULL, true, dev));
        return t;
    }
    t.row_count = m.row_count;
    for (size_t i = 0u; i < m.columns.size(); ++i) t.columns.push_back(std::move(m.columns[i].column));
    if (m.has_filter_bitmask && !m.filter_bitmask.Empty()) {
        t.has_filter_bitmask = true; t.filter_bitmask = m.filter_bitmask.Buffer().Share();
        if (m.surviving_rows <= m.row_count) { t.has_filter_surviving_count = true; t.filter_surviving_count = m.surviving_rows; }
        if (m.has_row_ids && !m.row_ids.Empty()) t.filter_surviving_row_ids = m.row_ids.Buffer().Share();
    } else if (m.has_row_ids && !m.row_ids.Empty()) {
        DeviceTable c; c.row_count = m.surviving_rows; c.device_id = dev; c.bindings = std::move(t.bindings); c.columns.reserve(t.columns.size());
        for (size_t i = 0u; i < t.columns.size(); ++i) c.columns.push_back(GatherColumn(t.columns[i], m.row_ids.As<int32_t>(), m.surviving_rows, false, dev));
        return c;
    }
    return t;
}

} // namespace cte_delim_detail

class MaterializedCteSink : public GpuSink {
public:
    MaterializedCteSink(ExecRuntimeState &state, idx_t cte_index, uint32_t buffer_id,
                        uint32_t consumer_ref_count, const PipelineStreamContext *stream_ctx_opt,
                        const vector<LogicalType> *schema_types_opt = nullptr,
                        const vector<ColumnBinding> *schema_binds_opt = nullptr)
        : state_(state), cte_index_(cte_index), buffer_id_(buffer_id),
          consumer_ref_count_(consumer_ref_count), stream_ctx_opt_(stream_ctx_opt), last_stream_slot_(0u) {
        if (schema_types_opt != nullptr) fallback_types_ = *schema_types_opt;
        if (schema_binds_opt != nullptr) fallback_binds_ = *schema_binds_opt;
    }

    void ConsumeMorsel(DeviceId device_id, TenzzaStream, uint32_t slot, GpuMorsel &&m) override {
        last_stream_slot_ = slot;
        morsels_.push_back(cte_delim_detail::ConvertCteMorselToDeviceTable(
            std::move(m), device_id, fallback_binds_.empty() ? nullptr : &fallback_binds_));
    }
    void ConsumeBodyTable(DeviceTable &&body, uint32_t slot) { last_stream_slot_ = slot; morsels_.clear(); morsels_.push_back(std::move(body)); }

    void Finalize(DeviceId device_id, TenzzaStream, PipelineBufferRegistry &registry) override {
        DeviceTable body;
        if (morsels_.empty()) {
            if (!fallback_types_.empty() && fallback_types_.size() == fallback_binds_.size())
                body = ops_detail::MakeEmptyTableFromSchema(fallback_types_, fallback_binds_, static_cast<int32_t>(device_id));
            else { body.row_count = 0ULL; body.device_id = static_cast<int32_t>(device_id); body.bindings = fallback_binds_; }
        } else if (morsels_.size() == 1u) {
            body = std::move(morsels_[0]);
        } else {
            vector<LogicalType> types;
            for (size_t c = 0u; c < morsels_[0].columns.size(); ++c) types.push_back(morsels_[0].columns[c].logical_type);
            body = ConcatDeviceTablesOnGpu(state_, morsels_, types, morsels_[0].bindings);
        }
        morsels_.clear();
        EnsureHostTableUploadedToGpu(state_, body);
        const uint64_t approx = cte_delim_detail::EstimateDeviceTableBytes(body);
        std::vector<StreamScopedDeviceBuf> empty_bufs;
        registry.Publish(buffer_id_, std::move(body), std::move(empty_bufs), consumer_ref_count_, device_id, last_stream_slot_, approx, stream_ctx_opt_);
    }

    template <typename ChildExecFn>
    static DeviceTable ExecuteMaterializedCte(ExecRuntimeState &state, const ExecNode &node,
                                              const PipelineStreamContext &stream_ctx,
                                              PipelineBufferRegistry &registry,
                                              cte_delim_detail::CteRegistryState &cte_reg_state,
                                              uint32_t stream_slot, ChildExecFn exec_child_fn) {
        if (node.children.size() < 2u || !node.children[0] || !node.children[1])
            throw InternalException("MATERIALIZED_CTE node requires body and consumer children");
        DeviceTable body;
        { ScopedSuppressActiveSipBlooms suppress_sip(state); cte_delim_detail::ScopedCteActivePlanGuard rp(state, nullptr); body = exec_child_fn(*node.children[0]); }
        const uint32_t n_refs = cte_delim_detail::CountCteRefConsumersRecursive(*node.children[1], node.cte_index, 0u);
        const uint32_t buf_id = cte_reg_state.AllocateCteBufferId();
        // Publish with (n_refs + 1) when referenced so 1 scope-owned ref stays alive in `registry`
        // across the consumer subtree, preventing mid-consumer erasure while recording touched streams.
        const uint32_t pub_refs = (n_refs == 0u) ? 0u : (n_refs + 1u);
        MaterializedCteSink sink(state, node.cte_index, buf_id, pub_refs, &stream_ctx,
                                 &node.children[0]->output_types, &node.children[0]->output_bindings);
        sink.ConsumeBodyTable(std::move(body), stream_slot);
        sink.Finalize(static_cast<DeviceId>(state.device_id), state.active_stream, registry);
        if (n_refs == 0u) { cte_delim_detail::ScopedCteActivePlanGuard rp(state, nullptr); return exec_child_fn(*node.children[1]); }

        const PipelineBufferRegistry::Entry *entry = registry.AcquireReadOnly(buf_id);
        if (entry == nullptr) throw InternalException("MaterializedCteSink failed to publish CTE buffer");
        // LIFO teardown order: sync_guard -> mirror_guard -> push_guard -> rel_guard.
        cte_delim_detail::ScopedCteRegistryReleaseGuard rel_guard(registry, stream_ctx, buf_id, stream_slot, pub_refs + 1u);
        cte_delim_detail::ScopedCteBindingPush push_guard(cte_reg_state, node.cte_index, buf_id);
        cte_delim_detail::ScopedLegacyCteMirror mirror_guard(state, node.cte_index, ShareTable(entry->table));
        cte_delim_detail::ScopedCteStreamSyncFirstGuard sync_guard(stream_ctx);
        cte_delim_detail::ScopedCteActivePlanGuard rp(state, nullptr);
        return exec_child_fn(*node.children[1]);
    }
private:
    ExecRuntimeState &state_; idx_t cte_index_; uint32_t buffer_id_, consumer_ref_count_;
    const PipelineStreamContext *stream_ctx_opt_; uint32_t last_stream_slot_;
    vector<LogicalType> fallback_types_; vector<ColumnBinding> fallback_binds_;
    std::vector<DeviceTable> morsels_;
};

class CteRefSource {
public:
    static DeviceTable ExecuteCteRef(ExecRuntimeState &state, const ExecNode &node,
                                     const PipelineStreamContext *stream_ctx_opt,
                                     PipelineBufferRegistry *registry_opt,
                                     const cte_delim_detail::CteRegistryState *cte_reg_state_opt, uint32_t stream_slot) {
        if (registry_opt != nullptr && cte_reg_state_opt != nullptr) {
            const uint32_t buf_id = cte_reg_state_opt->CurrentCteBufferId(node.cte_index);
            if (buf_id != 0u) {
                if (const PipelineBufferRegistry::Entry *entry = registry_opt->AcquireReadOnly(buf_id)) {
                    DeviceTable out = ShareTable(entry->table); out.bindings = node.output_bindings;
                    if (stream_ctx_opt != nullptr) (void)registry_opt->ReleaseConsumer(buf_id, *stream_ctx_opt, stream_slot);
                    return out;
                }
            }
        }
        auto it = state.cte_tables.find(node.cte_index);
        if (it == state.cte_tables.end()) throw InternalException("CTE_REF references unmaterialized CTE index");
        DeviceTable out = ShareTable(it->second); out.bindings = node.output_bindings; return out;
    }
};

class DelimGetSource {
public:
    static DeviceTable ExecuteDelimGet(ExecRuntimeState &state, const ExecNode &node) {
        if (state.delim_stack.empty() || state.delim_stack.back() == nullptr)
            throw InternalException("DELIM_GET executed without active DELIM_JOIN context");
        return DelimDistinctSink::MaterializeDelimTableFromEntry(state, node, *state.delim_stack.back());
    }
};

} // namespace tenzza
} // namespace duckdb
