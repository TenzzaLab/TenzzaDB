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
#include <limits>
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
    const PipelineStreamContext &ctx_;
public:
    explicit ScopedCteStreamSyncFirstGuard(const PipelineStreamContext &c) : ctx_(c) {}
    ~ScopedCteStreamSyncFirstGuard() noexcept { ctx_.SyncAllNoThrow(); }
    ScopedCteStreamSyncFirstGuard(const ScopedCteStreamSyncFirstGuard &) = delete;
    ScopedCteStreamSyncFirstGuard &operator=(const ScopedCteStreamSyncFirstGuard &) = delete;
};

class ScopedCteActivePlanGuard {
    ExecRuntimeState &state_; const PhysicalNodePlan *prev_;
public:
    ScopedCteActivePlanGuard(ExecRuntimeState &s, const PhysicalNodePlan *p) : state_(s), prev_(s.active_node_plan) { state_.active_node_plan = p; }
    ~ScopedCteActivePlanGuard() noexcept { state_.active_node_plan = prev_; }
    ScopedCteActivePlanGuard(const ScopedCteActivePlanGuard &) = delete;
    ScopedCteActivePlanGuard &operator=(const ScopedCteActivePlanGuard &) = delete;
};

class ScopedCteRegistryReleaseGuard {
    PipelineBufferRegistry &reg_; const PipelineStreamContext &ctx_; uint32_t buf_id_, slot_, max_iters_;
public:
    ScopedCteRegistryReleaseGuard(PipelineBufferRegistry &r, const PipelineStreamContext &c, uint32_t b, uint32_t sl, uint32_t m)
        : reg_(r), ctx_(c), buf_id_(b), slot_(sl), max_iters_(m) {}
    ~ScopedCteRegistryReleaseGuard() noexcept {
        try { for (uint32_t i = 0u; i < max_iters_ && reg_.HasBuffer(buf_id_); ++i) if (reg_.ReleaseConsumer(buf_id_, ctx_, slot_)) break; }
        catch (...) { ctx_.SyncAllNoThrow(); }
    }
    ScopedCteRegistryReleaseGuard(const ScopedCteRegistryReleaseGuard &) = delete;
    ScopedCteRegistryReleaseGuard &operator=(const ScopedCteRegistryReleaseGuard &) = delete;
};

struct CteRegistryState {
    std::unordered_map<idx_t, std::vector<uint32_t>> cte_buf_stacks;
    uint32_t next_cte_buf_id;
    CteRegistryState() : next_cte_buf_id(kCteBufferIdBase) {}
    uint32_t AllocateCteBufferId() { return next_cte_buf_id++; }
    uint32_t CurrentCteBufferId(idx_t idx) const { auto it = cte_buf_stacks.find(idx); return (it == cte_buf_stacks.end() || it->second.empty()) ? 0u : it->second.back(); }
};

class ScopedCteBindingPush {
    CteRegistryState &st_; idx_t idx_;
public:
    ScopedCteBindingPush(CteRegistryState &st, idx_t idx, uint32_t bid) : st_(st), idx_(idx) { st_.cte_buf_stacks[idx_].push_back(bid); }
    ~ScopedCteBindingPush() noexcept {
        auto it = st_.cte_buf_stacks.find(idx_);
        if (it != st_.cte_buf_stacks.end() && !it->second.empty()) { it->second.pop_back(); if (it->second.empty()) st_.cte_buf_stacks.erase(it); }
    }
    ScopedCteBindingPush(const ScopedCteBindingPush &) = delete;
    ScopedCteBindingPush &operator=(const ScopedCteBindingPush &) = delete;
};

class ScopedLegacyCteMirror {
    ExecRuntimeState &state_; idx_t idx_; bool had_prev_; DeviceTable prev_;
public:
    ScopedLegacyCteMirror(ExecRuntimeState &s, idx_t idx, DeviceTable &&tbl) : state_(s), idx_(idx), had_prev_(false) {
        auto it = state_.cte_tables.find(idx_);
        if (it != state_.cte_tables.end()) { had_prev_ = true; prev_ = std::move(it->second); }
        state_.cte_tables[idx_] = std::move(tbl);
    }
    ~ScopedLegacyCteMirror() noexcept { try { if (had_prev_) state_.cte_tables[idx_] = std::move(prev_); else state_.cte_tables.erase(idx_); } catch (...) {} }
    ScopedLegacyCteMirror(const ScopedLegacyCteMirror &) = delete;
    ScopedLegacyCteMirror &operator=(const ScopedLegacyCteMirror &) = delete;
};

inline uint64_t SaturatingAddCteU64(uint64_t a, uint64_t b) { const uint64_t m = std::numeric_limits<uint64_t>::max(); return (a > m - b) ? m : (a + b); }
inline uint64_t EstimateDeviceTableBytes(const DeviceTable &tbl) {
    uint64_t t = 0ULL;
    for (size_t c = 0u; c < tbl.columns.size(); ++c) {
        const DeviceColumn &col = tbl.columns[c];
        t = SaturatingAddCteU64(t, col.data.SizeBytes()); t = SaturatingAddCteU64(t, col.offsets.SizeBytes());
        t = SaturatingAddCteU64(t, col.lengths.SizeBytes()); t = SaturatingAddCteU64(t, col.valid_bits.SizeBytes());
        t = SaturatingAddCteU64(t, col.dict_codes.SizeBytes()); t = SaturatingAddCteU64(t, col.dict_valid_bits.SizeBytes());
        t = SaturatingAddCteU64(t, col.indexed_row_ids.SizeBytes());
    }
    if (tbl.has_filter_bitmask) { t = SaturatingAddCteU64(t, tbl.filter_bitmask.SizeBytes()); t = SaturatingAddCteU64(t, tbl.filter_surviving_row_ids.SizeBytes()); }
    return t;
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
inline bool PublishDagTableViaRegistry(ExecRuntimeState &state, uint64_t group_key, DagCteCache &cache, DeviceTable &&tbl, DeviceTable &out_table,
                                       const DagSubtreeBinding *binding_opt = nullptr, const ExecNode *consumer_node_opt = nullptr,
                                       const PipelineStreamContext *stream_ctx_opt = nullptr) {
    std::unique_ptr<PipelineStreamContext> owned_ctx; const PipelineStreamContext *ctx = stream_ctx_opt;
    if (!ctx) { owned_ctx.reset(new PipelineStreamContext(static_cast<DeviceId>(state.device_id), 2u, state.cancel_token_handle)); ctx = owned_ctx.get(); }
    PipelineBufferRegistry reg; DeviceTable result;
    const uint32_t buf_id = kDagSharedBufferIdBase | static_cast<uint32_t>(group_key & 0x0FFFFFFFu);
    const uint64_t approx = EstimateDeviceTableBytes(tbl); std::vector<StreamScopedDeviceBuf> empty_bufs;
    reg.Publish(buf_id, std::move(tbl), std::move(empty_bufs), 1u, static_cast<DeviceId>(state.device_id), 0u, approx, ctx);
    ScopedCteRegistryReleaseGuard rel_guard(reg, *ctx, buf_id, 0u, 2u);
    ScopedCteStreamSyncFirstGuard sync_guard(*ctx);
    const PipelineBufferRegistry::Entry *entry = reg.AcquireReadOnly(buf_id);
    if (!entry) return false;
    cache.StoreShared(group_key, entry->table);
    if (binding_opt && consumer_node_opt) { if (!ProjectSharedTableForConsumer(entry->table, *binding_opt, *consumer_node_opt, result)) return false; }
    else result = ShareTable(entry->table);
    out_table = std::move(result); return true;
}

inline DeviceTable ConvertCteMorselToDeviceTable(GpuMorsel &&m, DeviceId device_id, const vector<ColumnBinding> *fb_binds = nullptr) {
    const int32_t dev = static_cast<int32_t>(device_id); DeviceTable t; t.device_id = dev;
    t.bindings = (!m.bindings.empty() || !fb_binds) ? std::move(m.bindings) : *fb_binds; t.columns.reserve(m.columns.size());
    if ((m.has_filter_bitmask || m.has_row_ids) && m.surviving_rows == 0ULL) {
        t.row_count = 0ULL;
        for (size_t i = 0u; i < m.columns.size(); ++i) t.columns.push_back(AllocateDeviceColumn(m.columns[i].column.logical_type, m.columns[i].column.dtype, 0ULL, 0ULL, true, dev));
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

struct CteOperatorDescriptor {
    AotGateClass aot_gate_class = AotGateClass::None;
    DataFeatureTrust data_feature_trust = DataFeatureTrust::UnverifiedEstimate;
    bool supports_aqe = false;
};

class MaterializedCteSink : public GpuSink {
public:
    static CteOperatorDescriptor Describe(const ExecNode &node) {
        CteOperatorDescriptor d; d.aot_gate_class = node.phys_plan.aot_gate_class; d.data_feature_trust = node.phys_plan.data_feature_trust; return d;
    }
    MaterializedCteSink(ExecRuntimeState &s, idx_t idx, uint32_t bid, uint32_t rc, const PipelineStreamContext *ctx,
                        const vector<LogicalType> *ts = nullptr, const vector<ColumnBinding> *bs = nullptr)
        : state_(s), cte_index_(idx), buffer_id_(bid), consumer_ref_count_(rc), stream_ctx_opt_(ctx), last_stream_slot_(0u) {
        if (ts) fallback_types_ = *ts;
        if (bs) fallback_binds_ = *bs;
    }
    void ConsumeMorsel(DeviceId dev, TenzzaStream, uint32_t slot, GpuMorsel &&m) override {
        last_stream_slot_ = slot;
        morsels_.push_back(cte_delim_detail::ConvertCteMorselToDeviceTable(std::move(m), dev, fallback_binds_.empty() ? nullptr : &fallback_binds_));
    }
    void ConsumeBodyTable(DeviceTable &&body, uint32_t slot) { last_stream_slot_ = slot; morsels_.clear(); morsels_.push_back(std::move(body)); }
    void Finalize(DeviceId dev, TenzzaStream, PipelineBufferRegistry &registry) override {
        DeviceTable body;
        if (morsels_.empty()) {
            if (!fallback_types_.empty() && fallback_types_.size() == fallback_binds_.size())
                body = ops_detail::MakeEmptyTableFromSchema(fallback_types_, fallback_binds_, static_cast<int32_t>(dev));
            else { body.row_count = 0ULL; body.device_id = static_cast<int32_t>(dev); body.bindings = fallback_binds_; }
        } else if (morsels_.size() == 1u) {
            body = std::move(morsels_[0]);
        } else {
            vector<LogicalType> types; for (size_t c = 0u; c < morsels_[0].columns.size(); ++c) types.push_back(morsels_[0].columns[c].logical_type);
            body = ConcatDeviceTablesOnGpu(state_, morsels_, types, morsels_[0].bindings);
        }
        morsels_.clear(); EnsureHostTableUploadedToGpu(state_, body);
        const uint64_t approx = cte_delim_detail::EstimateDeviceTableBytes(body); std::vector<StreamScopedDeviceBuf> empty_bufs;
        registry.Publish(buffer_id_, std::move(body), std::move(empty_bufs), consumer_ref_count_, dev, last_stream_slot_, approx, stream_ctx_opt_);
    }
    template <typename ChildExecFn>
    static DeviceTable ExecuteMaterializedCte(ExecRuntimeState &state, const ExecNode &node, const PipelineStreamContext &stream_ctx,
                                              PipelineBufferRegistry &registry, cte_delim_detail::CteRegistryState &cte_reg_state,
                                              uint32_t stream_slot, ChildExecFn exec_child_fn) {
        if (node.children.size() < 2u || !node.children[0] || !node.children[1])
            throw InternalException("[OWNER:PLANNER_LOWER] MATERIALIZED_CTE node requires body and consumer children");
        DeviceTable body;
        { ScopedSuppressActiveSipBlooms suppress_sip(state); cte_delim_detail::ScopedCteActivePlanGuard rp(state, nullptr); body = exec_child_fn(*node.children[0]); }
        const uint32_t n_refs = cte_delim_detail::CountCteRefConsumersRecursive(*node.children[1], node.cte_index, 0u);
        const uint32_t buf_id = cte_reg_state.AllocateCteBufferId(), pub_refs = (n_refs == 0u) ? 0u : (n_refs + 1u);
        MaterializedCteSink sink(state, node.cte_index, buf_id, pub_refs, &stream_ctx, &node.children[0]->output_types, &node.children[0]->output_bindings);
        sink.ConsumeBodyTable(std::move(body), stream_slot);
        sink.Finalize(static_cast<DeviceId>(state.device_id), state.active_stream, registry);
        if (n_refs == 0u) { cte_delim_detail::ScopedCteActivePlanGuard rp(state, nullptr); return exec_child_fn(*node.children[1]); }
        const PipelineBufferRegistry::Entry *entry = registry.AcquireReadOnly(buf_id);
        if (!entry) throw InternalException("[OWNER:EXECUTOR_EXEC] MaterializedCteSink failed to publish CTE buffer");
        // LIFO teardown: sync_guard -> mirror_guard -> push_guard -> rel_guard.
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
    vector<LogicalType> fallback_types_; vector<ColumnBinding> fallback_binds_; std::vector<DeviceTable> morsels_;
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
        if (it == state.cte_tables.end()) throw InternalException("[OWNER:EXECUTOR_EXEC] CTE_REF references unmaterialized CTE index");
        DeviceTable out = ShareTable(it->second); out.bindings = node.output_bindings; return out;
    }
};

class DelimGetSource {
public:
    static DeviceTable ExecuteDelimGet(ExecRuntimeState &state, const ExecNode &node) {
        if (state.delim_stack.empty() || state.delim_stack.back() == nullptr)
            throw InternalException("[OWNER:EXECUTOR_EXEC] DELIM_GET executed without active DELIM_JOIN context");
        return DelimDistinctSink::MaterializeDelimTableFromEntry(state, node, *state.delim_stack.back());
    }
};

} // namespace tenzza
} // namespace duckdb
