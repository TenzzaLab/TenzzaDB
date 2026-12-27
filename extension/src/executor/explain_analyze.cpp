// SPDX-License-Identifier: Apache-2.0
// Built-in GPU EXPLAIN ANALYZE profiler collector, MemoryArbitrator query lease RAII,
// and SQL inspection functions. Pure JSON/tree formatting lives in `plan/profile_formatter.{hpp,cpp}`.
// Strict -std=c++11.

#include "executor/explain_analyze.hpp"

#include "abi/engine_loader.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/primitives_loader.hpp"
#include "plan/profile_formatter.hpp"
#include "tenzza_execution_mode.hpp"
#include "tenzza_optimizer_hook.hpp"

#include "duckdb/catalog/catalog.hpp"
#include "duckdb/function/scalar_function.hpp"
#include "duckdb/function/table_function.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/main/query_profiler.hpp"
#include "duckdb/parser/parsed_data/create_scalar_function_info.hpp"
#include "duckdb/parser/parsed_data/create_table_function_info.hpp"

#include <algorithm>
#include <cstring>

namespace duckdb {
namespace tenzza {

namespace {

void CopyCStringFixed(char *dst, size_t dst_cap, const std::string &src) {
    if (dst == nullptr || dst_cap == 0u) return;
    const size_t n = std::min(src.size(), dst_cap - 1u);
    if (n > 0u) std::memcpy(dst, src.data(), n);
    dst[n] = '\0';
}

bool QueryMemArbitratorStats(int32_t device_id, TenzzaMemoryArbitratorStats &out) {
    std::memset(&out, 0, sizeof(out));
    const bool any_loaded = NativeEngineBackend::IsEngineLoadedNow() ||
                            IsPrimitivesEngineLoadedNow() ||
                            IsAnalyticalEngineLoadedNow();
    if (!any_loaded) return false;
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    return papi.mem_arbitrator_stats != nullptr &&
           papi.mem_arbitrator_stats(device_id, &out) == TENZZA_OK;
}

void GetLastProfileFromContext(ClientContext &ctx, std::string &json_str, std::string &text_str) {
    auto hook = ctx.registered_state->Get<TenzzaClientContextState>("tenzza_optimizer_hook");
    if (hook) hook->GetLastProfile(json_str, text_str);
}

void TenzzaLastProfileJsonScalar(DataChunk &args, ExpressionState &state, Vector &result) {
    (void)args;
    std::string json_str, text_str;
    GetLastProfileFromContext(state.GetContext(), json_str, text_str);
    json_str = AugmentProfileJsonWithAttribution(json_str.empty() ? EmptyGpuProfileJson() : std::move(json_str), PlanAttributionMeta());
    result.Reference(Value(json_str));
}

void TenzzaLastProfileTextScalar(DataChunk &args, ExpressionState &state, Vector &result) {
    (void)args;
    std::string json_str, text_str;
    GetLastProfileFromContext(state.GetContext(), json_str, text_str);
    if (text_str.empty()) text_str = "(no GPU profile recorded)";
    result.Reference(Value(text_str));
}

struct TenzzaMemoryStatsBindData : public TableFunctionData {};

struct TenzzaMemoryStatsGlobalState : public GlobalTableFunctionState {
    bool finished;
    TenzzaMemoryStatsGlobalState() : finished(false) {}
};

unique_ptr<FunctionData> TenzzaMemoryStatsBind(ClientContext & /*context*/,
                                               TableFunctionBindInput & /*input*/,
                                               vector<LogicalType> &return_types,
                                               vector<string> &names) {
    return_types.assign(17u, LogicalType::UBIGINT);
    return_types.push_back(LogicalType::BOOLEAN);
    names = {
        "total_vram_bytes",         "effective_budget_bytes",   "store_live_bytes",
        "store_pinned_bytes",       "query_live_bytes",         "query_peak_bytes",
        "query_pool_cached_bytes",  "scratch_live_bytes",       "host_spill_live_bytes",
        "host_spill_peak_bytes",    "spill_out_bytes_total",    "spill_in_bytes_total",
        "driver_alloc_count",       "slab_reuse_count",         "reclaim_tier1_count",
        "reclaim_tier2_count",      "reclaim_tier3_spill_count","unified_memory",
    };
    return make_uniq<TenzzaMemoryStatsBindData>();
}

unique_ptr<GlobalTableFunctionState> TenzzaMemoryStatsInit(ClientContext & /*context*/,
                                                           TableFunctionInitInput & /*input*/) {
    return make_uniq<TenzzaMemoryStatsGlobalState>();
}

void TenzzaMemoryStatsFunction(ClientContext & /*context*/, TableFunctionInput &input,
                               DataChunk &output) {
    auto &gstate = input.global_state->Cast<TenzzaMemoryStatsGlobalState>();
    if (gstate.finished) return;
    TenzzaMemoryArbitratorStats st;
    (void)QueryMemArbitratorStats(0, st);

    const uint64_t u64_vals[17] = {
        st.total_vram_bytes,        st.effective_budget_bytes,  st.store_live_bytes,
        st.store_pinned_bytes,      st.query_live_bytes,        st.query_peak_bytes,
        st.query_pool_cached_bytes, st.scratch_live_bytes,      st.host_spill_live_bytes,
        st.host_spill_peak_bytes,   st.spill_out_bytes_total,   st.spill_in_bytes_total,
        st.driver_alloc_count,      st.slab_reuse_count,        st.reclaim_tier1_count,
        st.reclaim_tier2_count,     st.reclaim_tier3_spill_count,
    };
    output.SetCardinality(1);
    for (idx_t c = 0; c < 17; ++c) {
        output.SetValue(c, 0, Value::UBIGINT(u64_vals[c]));
    }
    output.SetValue(17, 0, Value::BOOLEAN(st.unified_memory != 0u));
    gstate.finished = true;
}

} // namespace

bool ShouldProfileQueryExecution(ClientContext &context) {
    if (QueryProfiler::Get(context).IsEnabled() || IsTenzzaProfileEnabled(context)) return true;
    if (IsPrimitivesEngineLoadedNow()) {
        const PrimitivesApiTable &papi = GetPrimitivesApi();
        if (papi.profiler_is_enabled != nullptr && papi.profiler_is_enabled() != 0) return true;
    }
    return false;
}

// ============================================================================
// ScopedMemArbitratorQuery
// ============================================================================

ScopedMemArbitratorQuery::ScopedMemArbitratorQuery(int32_t device_id, uint64_t soft_quota_bytes)
    : query_id_(0ULL), active_(false) {
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (papi.mem_begin_query != nullptr && papi.mem_end_query != nullptr) {
        uint64_t qid = 0ULL;
        if (papi.mem_begin_query(device_id, soft_quota_bytes, &qid) == TENZZA_OK && qid != 0ULL) {
            query_id_ = qid;
            active_ = true;
        }
    }
}

ScopedMemArbitratorQuery::~ScopedMemArbitratorQuery() {
    if (active_ && query_id_ != 0ULL) {
        const PrimitivesApiTable &papi = GetPrimitivesApi();
        if (papi.mem_end_query != nullptr) (void)papi.mem_end_query(query_id_);
        active_ = false;
        query_id_ = 0ULL;
    }
}

// ============================================================================
// GpuProfileCollector
// ============================================================================

GpuProfileCollector::GpuProfileCollector(int32_t device_id)
    : device_id_(device_id),
      handle_(0ULL),
      prev_enabled_(0),
      toggled_enabled_(false),
      finalized_(false),
      next_node_id_(1u),
      query_start_(std::chrono::steady_clock::now()),
      query_start_spill_total_(0ULL) {
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (papi.HasProfilerApi()) {
        prev_enabled_ = papi.profiler_is_enabled();
        if (prev_enabled_ == 0 && papi.profiler_set_enabled(1) == TENZZA_OK) {
            toggled_enabled_ = true;
        }
        uint64_t h = 0ULL;
        if (papi.profiler_begin_query(&h) == TENZZA_OK) handle_ = h;
    }
    TenzzaMemoryArbitratorStats st;
    if (QueryMemArbitratorStats(device_id_, st)) {
        query_start_spill_total_ = st.spill_out_bytes_total;
    }
}

GpuProfileCollector::~GpuProfileCollector() {
    std::lock_guard<std::mutex> lk(mu_);
    if (!finalized_) {
        const PrimitivesApiTable &papi = GetPrimitivesApi();
        if (handle_ != 0ULL && papi.profiler_destroy != nullptr) {
            (void)papi.profiler_destroy(handle_);
            handle_ = 0ULL;
        }
        if (toggled_enabled_ && papi.profiler_set_enabled != nullptr) {
            (void)papi.profiler_set_enabled(prev_enabled_);
            toggled_enabled_ = false;
        }
        finalized_ = true;
    }
}

uint32_t GpuProfileCollector::PushNode(const char *op_name, uint64_t est_ndv) {
    std::lock_guard<std::mutex> lk(mu_);
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (handle_ != 0ULL && !stack_.empty() && stack_.back().kernel_span_id != 0u &&
        papi.profiler_end_gpu_span != nullptr) {
        (void)papi.profiler_end_gpu_span(handle_, stack_.back().kernel_span_id, nullptr);
        stack_.back().kernel_span_id = 0u;
    }

    ActiveFrame frame;
    frame.node_id = next_node_id_++;
    frame.parent_node_id = stack_.empty() ? 0u : stack_.back().node_id;
    frame.op_name = (op_name != nullptr) ? std::string(op_name) : std::string("OP");
    frame.est_ndv = est_ndv;
    frame.start_time = std::chrono::steady_clock::now();

    if (TenzzaStorageStatsState *ss = CurrentStorageStatsState()) {
        frame.start_rg_pruned = ss->rg_pruned.load(std::memory_order_relaxed);
        frame.start_rg_loaded = ss->rg_loaded.load(std::memory_order_relaxed);
    }
    TenzzaMemoryArbitratorStats mst;
    if (QueryMemArbitratorStats(device_id_, mst)) {
        frame.start_spill_total = mst.spill_out_bytes_total;
        frame.start_scratch_live = mst.scratch_live_bytes;
    }
    if (handle_ != 0ULL && papi.profiler_begin_gpu_span != nullptr) {
        uint32_t sid = 0u;
        if (papi.profiler_begin_gpu_span(handle_, frame.node_id,
                                         static_cast<int32_t>(TENZZA_PROF_SPAN_KERNEL),
                                         nullptr, &sid) == TENZZA_OK) {
            frame.kernel_span_id = sid;
        }
    }

    stack_.push_back(frame);
    return frame.node_id;
}

void GpuProfileCollector::PopNode(uint64_t rows_out, const std::string &fallback_reason) {
    std::lock_guard<std::mutex> lk(mu_);
    if (stack_.empty()) return;
    ActiveFrame frame = stack_.back();
    stack_.pop_back();

    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (handle_ != 0ULL && frame.kernel_span_id != 0u && papi.profiler_end_gpu_span != nullptr) {
        (void)papi.profiler_end_gpu_span(handle_, frame.kernel_span_id, nullptr);
    }

    const auto now = std::chrono::steady_clock::now();
    const double total_wall_ms =
        std::chrono::duration<double, std::milli>(now - frame.start_time).count();
    double self_host_ms = total_wall_ms - frame.children_wall_ms + frame.extra_host_ms;
    if (self_host_ms < 0.0) self_host_ms = 0.0;

    if (!stack_.empty()) {
        stack_.back().children_wall_ms += total_wall_ms;
        stack_.back().rows_in += rows_out;
    }

    uint32_t rg_pruned_delta = 0u, rg_total_delta = 0u;
    if (TenzzaStorageStatsState *ss = CurrentStorageStatsState()) {
        const int64_t end_pruned = ss->rg_pruned.load(std::memory_order_relaxed);
        const int64_t end_loaded = ss->rg_loaded.load(std::memory_order_relaxed);
        const int64_t dp = (end_pruned > frame.start_rg_pruned) ? (end_pruned - frame.start_rg_pruned) : 0;
        const int64_t dl = (end_loaded > frame.start_rg_loaded) ? (end_loaded - frame.start_rg_loaded) : 0;
        rg_pruned_delta = static_cast<uint32_t>(dp);
        rg_total_delta = static_cast<uint32_t>(dp + dl);
    }

    uint64_t peak_scratch = 0ULL;
    uint64_t spill_delta = frame.spill_bytes;
    TenzzaMemoryArbitratorStats mst;
    if (QueryMemArbitratorStats(device_id_, mst)) {
        peak_scratch = std::max(mst.scratch_live_bytes, mst.query_peak_bytes);
        if (mst.spill_out_bytes_total > frame.start_spill_total) {
            spill_delta = std::max(spill_delta, mst.spill_out_bytes_total - frame.start_spill_total);
        }
    } else if (papi.device_vram_stats != nullptr) {
        uint64_t live_b = 0ULL, peak_b = 0ULL;
        if (papi.device_vram_stats(&live_b, &peak_b) == TENZZA_PRIM_OK) peak_scratch = peak_b;
    }

    TenzzaProfilerNodeRecord rec;
    std::memset(&rec, 0, sizeof(rec));
    rec.node_id = frame.node_id;
    rec.parent_node_id = frame.parent_node_id;
    CopyCStringFixed(rec.op_name, sizeof(rec.op_name), frame.op_name);
    CopyCStringFixed(rec.chosen_variant, sizeof(rec.chosen_variant), frame.chosen_variant);
    const std::string eff_fb = !fallback_reason.empty() ? fallback_reason : frame.fallback_reason;
    CopyCStringFixed(rec.fallback_or_miss_reason, sizeof(rec.fallback_or_miss_reason), eff_fb);
    rec.host_ms = self_host_ms;
    rec.rows_in = frame.rows_in;
    rec.rows_out = rows_out;
    rec.est_ndv = frame.est_ndv;
    rec.actual_ndv = frame.actual_ndv;
    rec.peak_scratch_bytes = peak_scratch;
    rec.spill_bytes = spill_delta;
    rec.rg_pruned = rg_pruned_delta;
    rec.rg_total = rg_total_delta;

    if (handle_ != 0ULL && papi.profiler_record_node != nullptr) {
        (void)papi.profiler_record_node(handle_, &rec);
    }
    local_nodes_.push_back(rec);

    if (handle_ != 0ULL && !stack_.empty() && papi.profiler_begin_gpu_span != nullptr) {
        uint32_t sid = 0u;
        if (papi.profiler_begin_gpu_span(handle_, stack_.back().node_id,
                                         static_cast<int32_t>(TENZZA_PROF_SPAN_KERNEL),
                                         nullptr, &sid) == TENZZA_OK) {
            stack_.back().kernel_span_id = sid;
        }
    }
}

void GpuProfileCollector::RecordVariantOnActiveNode(const std::string &variant) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!stack_.empty() && !variant.empty()) stack_.back().chosen_variant = variant;
}

void GpuProfileCollector::RecordNdvOnActiveNode(uint64_t est_ndv, uint64_t actual_ndv) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!stack_.empty()) {
        if (est_ndv > 0ULL) stack_.back().est_ndv = est_ndv;
        if (actual_ndv > 0ULL) stack_.back().actual_ndv = actual_ndv;
    }
}

void GpuProfileCollector::RecordSpillOnActiveNode(uint64_t spill_bytes) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!stack_.empty()) stack_.back().spill_bytes += spill_bytes;
}

void GpuProfileCollector::RecordFallbackReasonOnActiveNode(const std::string &reason) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!stack_.empty() && !reason.empty()) stack_.back().fallback_reason = reason;
}

void GpuProfileCollector::RecordHostMsOnActiveNode(double extra_host_ms) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!stack_.empty() && extra_host_ms > 0.0) stack_.back().extra_host_ms += extra_host_ms;
}

void GpuProfileCollector::AttachPlanTelemetry(const GpuPlanWhiteBoxTelemetry &telemetry) {
    std::lock_guard<std::mutex> lk(mu_);
    plan_telemetry_ = telemetry;
}

void GpuProfileCollector::RecordAqeTrigger(const AqeTriggerRecord &record) {
    std::lock_guard<std::mutex> lk(mu_);
    aqe_triggers_.push_back(record);
}

void GpuProfileCollector::RecordHostFallbackReason(const std::string &reason) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!reason.empty()) host_fallback_reasons_.push_back(reason);
}
void GpuProfileCollector::RecordNodeAttribution(const ExecNode &node) { std::lock_guard<std::mutex> lk(mu_); MergePlanAttributionFromNode(attr_meta_, node); }
ScopedGpuProfileNode::ScopedGpuProfileNode(GpuProfileCollector *c, const char *op, const ExecNode &n) : ScopedGpuProfileNode(c, op, n.has_estimated_cardinality ? n.estimated_cardinality : 0ULL) { if (c != nullptr) c->RecordNodeAttribution(n); }

uint32_t GpuProfileCollector::BeginGpuSpanOnActiveNode(TenzzaProfilerSpanKind kind,
                                                       TenzzaStream stream) {
    std::lock_guard<std::mutex> lk(mu_);
    if (handle_ == 0ULL) return 0u;
    const uint32_t nid = stack_.empty() ? 1u : stack_.back().node_id;
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (papi.profiler_begin_gpu_span == nullptr) return 0u;
    uint32_t sid = 0u;
    return (papi.profiler_begin_gpu_span(handle_, nid, static_cast<int32_t>(kind), stream, &sid) ==
            TENZZA_OK)
               ? sid
               : 0u;
}

void GpuProfileCollector::EndGpuSpan(uint32_t span_id, TenzzaStream stream) {
    std::lock_guard<std::mutex> lk(mu_);
    if (handle_ == 0ULL || span_id == 0u) return;
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (papi.profiler_end_gpu_span != nullptr) (void)papi.profiler_end_gpu_span(handle_, span_id, stream);
}

GpuProfileSnapshot GpuProfileCollector::Finalize() {
    std::lock_guard<std::mutex> lk(mu_);
    GpuProfileSnapshot snap;
    if (finalized_) return snap;
    finalized_ = true;

    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (handle_ != 0ULL && papi.HasProfilerApi()) {
        (void)papi.profiler_end_query(handle_, device_id_);
        uint32_t count = 0u;
        if (papi.profiler_get_nodes(handle_, nullptr, 0u, &count) == TENZZA_OK && count > 0u) {
            snap.nodes.resize(count);
            uint32_t copied = 0u;
            if (papi.profiler_get_nodes(handle_, &snap.nodes[0], count, &copied) == TENZZA_OK) {
                snap.nodes.resize(std::min(count, copied));
            } else {
                snap.nodes.clear();
            }
        }
        (void)papi.profiler_destroy(handle_);
        handle_ = 0ULL;
    }
    if (toggled_enabled_ && papi.profiler_set_enabled != nullptr) {
        (void)papi.profiler_set_enabled(prev_enabled_);
        toggled_enabled_ = false;
    }

    if (snap.nodes.empty() && !local_nodes_.empty()) snap.nodes = local_nodes_;
    std::sort(snap.nodes.begin(), snap.nodes.end(),
              [](const TenzzaProfilerNodeRecord &a, const TenzzaProfilerNodeRecord &b) {
                  return a.node_id < b.node_id;
              });

    const auto now = std::chrono::steady_clock::now();
    snap.total_ms = std::chrono::duration<double, std::milli>(now - query_start_).count();

    uint64_t peak_scratch = 0ULL, total_spill = 0ULL;
    for (size_t i = 0u; i < snap.nodes.size(); ++i) {
        if (snap.nodes[i].peak_scratch_bytes > peak_scratch) peak_scratch = snap.nodes[i].peak_scratch_bytes;
        total_spill += snap.nodes[i].spill_bytes;
    }
    TenzzaMemoryArbitratorStats mst;
    if (QueryMemArbitratorStats(device_id_, mst)) {
        peak_scratch = std::max(peak_scratch, std::max(mst.query_peak_bytes, mst.scratch_live_bytes));
        if (mst.spill_out_bytes_total > query_start_spill_total_) {
            total_spill = std::max(total_spill, mst.spill_out_bytes_total - query_start_spill_total_);
        }
    }

    snap.peak_scratch_bytes = peak_scratch;
    snap.spill_bytes = total_spill;
    snap.plan_telemetry = plan_telemetry_;
    snap.aqe_triggers = aqe_triggers_;
    snap.host_fallback_reasons = host_fallback_reasons_;
    snap.json = AugmentProfileJsonWithAttribution(FormatGpuProfileJson(snap), attr_meta_);
    snap.text = FormatGpuProfileText(snap);
    snap.compact_tree = FormatGpuProfileCompactSummary(snap);
    snap.valid = true;
    return snap;
}

void RegisterTenzzaExplainAnalyzeFunctions(const Connection &connection) {
    auto &catalog = Catalog::GetSystemCatalog(*connection.context);

    ScalarFunction json_fn("tenzza_last_profile_json", {}, LogicalType::VARCHAR,
                           TenzzaLastProfileJsonScalar);
    json_fn.stability = FunctionStability::VOLATILE;
    CreateScalarFunctionInfo json_info(json_fn);
    catalog.CreateFunction(*connection.context, json_info);

    ScalarFunction text_fn("tenzza_last_profile_text", {}, LogicalType::VARCHAR,
                           TenzzaLastProfileTextScalar);
    text_fn.stability = FunctionStability::VOLATILE;
    CreateScalarFunctionInfo text_info(text_fn);
    catalog.CreateFunction(*connection.context, text_info);

    TableFunction mem_fn("tenzza_memory_stats", {}, TenzzaMemoryStatsFunction,
                         TenzzaMemoryStatsBind, TenzzaMemoryStatsInit);
    CreateTableFunctionInfo mem_info(mem_fn);
    catalog.CreateTableFunction(*connection.context, mem_info);
}

} // namespace tenzza
} // namespace duckdb
