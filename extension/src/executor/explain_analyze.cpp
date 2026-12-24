// SPDX-License-Identifier: Apache-2.0
// Built-in GPU EXPLAIN ANALYZE profiler collector, JSON/tree formatters,
// MemoryArbitrator query lease RAII, and SQL inspection functions.
// Strict -std=c++11.

#include "executor/explain_analyze.hpp"

#include "abi/engine_loader.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/primitives_loader.hpp"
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
#include <cmath>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <unordered_map>

namespace duckdb {
namespace tenzza {

namespace {

void CopyCStringFixed(char *dst, size_t dst_cap, const std::string &src) {
    if (dst == nullptr || dst_cap == 0u) {
        return;
    }
    const size_t n = std::min(src.size(), dst_cap - 1u);
    if (n > 0u) {
        std::memcpy(dst, src.data(), n);
    }
    dst[n] = '\0';
}

std::string SafeFixedCString(const char *src, size_t max_len) {
    if (src == nullptr || max_len == 0u) {
        return std::string();
    }
    size_t len = 0u;
    while (len < max_len && src[len] != '\0') {
        ++len;
    }
    return std::string(src, len);
}

void AppendJsonEscaped(std::string &out, const std::string &raw) {
    out.push_back('"');
    for (size_t i = 0u; i < raw.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(raw[i]);
        switch (c) {
        case '"':
            out.append("\\\"");
            break;
        case '\\':
            out.append("\\\\");
            break;
        case '\b':
            out.append("\\b");
            break;
        case '\f':
            out.append("\\f");
            break;
        case '\n':
            out.append("\\n");
            break;
        case '\r':
            out.append("\\r");
            break;
        case '\t':
            out.append("\\t");
            break;
        default:
            if (c < 0x20u) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned int>(c));
                out.append(buf);
            } else {
                out.push_back(static_cast<char>(c));
            }
            break;
        }
    }
    out.push_back('"');
}

std::string FormatDoubleFixed(double v, int precision) {
    if (!std::isfinite(v) || v < 0.0) {
        v = 0.0;
    }
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.*f", precision, v);
    return std::string(buf);
}

bool TryQueryMemArbitratorStats(int32_t device_id, TenzzaMemoryArbitratorStats &out) {
    std::memset(&out, 0, sizeof(out));
    const bool any_loaded = NativeEngineBackend::IsEngineLoadedNow() ||
                            IsPrimitivesEngineLoadedNow() ||
                            IsAnalyticalEngineLoadedNow();
    if (!any_loaded) {
        return false;
    }
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (papi.mem_arbitrator_stats == nullptr) {
        return false;
    }
    return papi.mem_arbitrator_stats(device_id, &out) == TENZZA_OK;
}

void RenderProfileTreeNode(const std::vector<TenzzaProfilerNodeRecord> &nodes,
                           const std::unordered_map<uint32_t, std::vector<size_t>> &children_map,
                           size_t idx, const std::string &prefix, bool is_last,
                           bool is_root, bool compact, std::ostringstream &oss) {
    const TenzzaProfilerNodeRecord &n = nodes[idx];
    const std::string op_name = SafeFixedCString(n.op_name, sizeof(n.op_name));
    const std::string variant = SafeFixedCString(n.chosen_variant, sizeof(n.chosen_variant));
    const std::string fb =
        SafeFixedCString(n.fallback_or_miss_reason, sizeof(n.fallback_or_miss_reason));

    if (is_root) {
        oss << (is_last ? "└─ " : "├─ ");
    } else {
        oss << prefix << (is_last ? "└─ " : "├─ ");
    }
    oss << "[" << n.node_id << "] " << (op_name.empty() ? "OP" : op_name);
    if (!variant.empty()) {
        oss << " (" << variant << ")";
    }
    oss << " rows=" << n.rows_in << "->" << n.rows_out;
    oss << " gpu=" << FormatDoubleFixed(n.gpu_kernel_ms, 3) << "ms";
    if (!compact || n.h2d_ms > 0.0 || n.d2h_ms > 0.0) {
        oss << " h2d=" << FormatDoubleFixed(n.h2d_ms, 3) << "ms";
        oss << " d2h=" << FormatDoubleFixed(n.d2h_ms, 3) << "ms";
    }
    if (!compact) {
        oss << " alloc=" << FormatDoubleFixed(n.alloc_ms, 3) << "ms";
        oss << " sync=" << FormatDoubleFixed(n.sync_wait_ms, 3) << "ms";
    }
    oss << " host=" << FormatDoubleFixed(n.host_ms, 3) << "ms";
    if (n.est_ndv > 0ULL || n.actual_ndv > 0ULL) {
        oss << " ndv=" << n.est_ndv << "/" << n.actual_ndv;
    }
    if (n.rg_total > 0u || n.rg_pruned > 0u) {
        oss << " rg_pruned=" << n.rg_pruned << "/" << n.rg_total;
    }
    if (n.peak_scratch_bytes > 0ULL) {
        oss << " scratch=" << n.peak_scratch_bytes << "B";
    }
    if (n.spill_bytes > 0ULL) {
        oss << " spill=" << n.spill_bytes << "B";
    }
    if (!fb.empty()) {
        oss << " reason=" << fb;
    }
    oss << "\n";

    std::unordered_map<uint32_t, std::vector<size_t>>::const_iterator it =
        children_map.find(n.node_id);
    if (it == children_map.end() || it->second.empty()) {
        return;
    }
    const std::string child_prefix =
        is_root ? (is_last ? "   " : "│  ") : (prefix + (is_last ? "   " : "│  "));
    const std::vector<size_t> &kids = it->second;
    for (size_t i = 0u; i < kids.size(); ++i) {
        RenderProfileTreeNode(nodes, children_map, kids[i], child_prefix,
                              (i + 1u == kids.size()), false, compact, oss);
    }
}

void TenzzaLastProfileJsonScalar(DataChunk &args, ExpressionState &state, Vector &result) {
    (void)args;
    ClientContext &ctx = state.GetContext();
    std::string json_str;
    std::string text_str;
    auto hook = ctx.registered_state->Get<TenzzaClientContextState>("tenzza_optimizer_hook");
    if (hook) {
        hook->GetLastProfile(json_str, text_str);
    }
    if (json_str.empty()) {
        json_str = EmptyGpuProfileJson();
    }
    result.Reference(Value(json_str));
}

void TenzzaLastProfileTextScalar(DataChunk &args, ExpressionState &state, Vector &result) {
    (void)args;
    ClientContext &ctx = state.GetContext();
    std::string json_str;
    std::string text_str;
    auto hook = ctx.registered_state->Get<TenzzaClientContextState>("tenzza_optimizer_hook");
    if (hook) {
        hook->GetLastProfile(json_str, text_str);
    }
    if (text_str.empty()) {
        text_str = "(no GPU profile recorded)";
    }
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
    return_types = {
        LogicalType::UBIGINT,  // 0: total_vram_bytes
        LogicalType::UBIGINT,  // 1: effective_budget_bytes
        LogicalType::UBIGINT,  // 2: store_live_bytes
        LogicalType::UBIGINT,  // 3: store_pinned_bytes
        LogicalType::UBIGINT,  // 4: query_live_bytes
        LogicalType::UBIGINT,  // 5: query_peak_bytes
        LogicalType::UBIGINT,  // 6: query_pool_cached_bytes
        LogicalType::UBIGINT,  // 7: scratch_live_bytes
        LogicalType::UBIGINT,  // 8: host_spill_live_bytes
        LogicalType::UBIGINT,  // 9: host_spill_peak_bytes
        LogicalType::UBIGINT,  // 10: spill_out_bytes_total
        LogicalType::UBIGINT,  // 11: spill_in_bytes_total
        LogicalType::UBIGINT,  // 12: driver_alloc_count
        LogicalType::UBIGINT,  // 13: slab_reuse_count
        LogicalType::UBIGINT,  // 14: reclaim_tier1_count
        LogicalType::UBIGINT,  // 15: reclaim_tier2_count
        LogicalType::UBIGINT,  // 16: reclaim_tier3_spill_count
        LogicalType::BOOLEAN,  // 17: unified_memory
    };
    names = {
        "total_vram_bytes",
        "effective_budget_bytes",
        "store_live_bytes",
        "store_pinned_bytes",
        "query_live_bytes",
        "query_peak_bytes",
        "query_pool_cached_bytes",
        "scratch_live_bytes",
        "host_spill_live_bytes",
        "host_spill_peak_bytes",
        "spill_out_bytes_total",
        "spill_in_bytes_total",
        "driver_alloc_count",
        "slab_reuse_count",
        "reclaim_tier1_count",
        "reclaim_tier2_count",
        "reclaim_tier3_spill_count",
        "unified_memory",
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
    if (gstate.finished) {
        return;
    }
    TenzzaMemoryArbitratorStats st;
    (void)TryQueryMemArbitratorStats(0, st);

    output.SetCardinality(1);
    output.SetValue(0, 0, Value::UBIGINT(st.total_vram_bytes));
    output.SetValue(1, 0, Value::UBIGINT(st.effective_budget_bytes));
    output.SetValue(2, 0, Value::UBIGINT(st.store_live_bytes));
    output.SetValue(3, 0, Value::UBIGINT(st.store_pinned_bytes));
    output.SetValue(4, 0, Value::UBIGINT(st.query_live_bytes));
    output.SetValue(5, 0, Value::UBIGINT(st.query_peak_bytes));
    output.SetValue(6, 0, Value::UBIGINT(st.query_pool_cached_bytes));
    output.SetValue(7, 0, Value::UBIGINT(st.scratch_live_bytes));
    output.SetValue(8, 0, Value::UBIGINT(st.host_spill_live_bytes));
    output.SetValue(9, 0, Value::UBIGINT(st.host_spill_peak_bytes));
    output.SetValue(10, 0, Value::UBIGINT(st.spill_out_bytes_total));
    output.SetValue(11, 0, Value::UBIGINT(st.spill_in_bytes_total));
    output.SetValue(12, 0, Value::UBIGINT(st.driver_alloc_count));
    output.SetValue(13, 0, Value::UBIGINT(st.slab_reuse_count));
    output.SetValue(14, 0, Value::UBIGINT(st.reclaim_tier1_count));
    output.SetValue(15, 0, Value::UBIGINT(st.reclaim_tier2_count));
    output.SetValue(16, 0, Value::UBIGINT(st.reclaim_tier3_spill_count));
    output.SetValue(17, 0, Value::BOOLEAN(st.unified_memory != 0u));
    gstate.finished = true;
}

} // namespace

namespace {

void AppendJsonStringArray(std::string &out, const std::vector<std::string> &items) {
    out.push_back('[');
    for (size_t i = 0u; i < items.size(); ++i) {
        if (i > 0u) {
            out.push_back(',');
        }
        AppendJsonEscaped(out, items[i]);
    }
    out.push_back(']');
}

std::vector<std::string> SplitDisabledRulesCsv(const std::string &csv) {
    std::vector<std::string> items;
    if (csv.empty()) {
        return items;
    }
    size_t pos = 0u;
    while (pos <= csv.size()) {
        const size_t comma = csv.find(',', pos);
        const std::string raw =
            (comma == std::string::npos) ? csv.substr(pos) : csv.substr(pos, comma - pos);
        const std::string trimmed = config_detail::TrimAsciiWhitespace(raw);
        if (!trimmed.empty()) {
            items.push_back(trimmed);
        }
        if (comma == std::string::npos) {
            break;
        }
        pos = comma + 1u;
    }
    return items;
}

void AppendUniqueNonEmpty(std::vector<std::string> &dst, const std::string &val) {
    if (val.empty()) {
        return;
    }
    for (size_t i = 0u; i < dst.size(); ++i) {
        if (dst[i] == val) {
            return;
        }
    }
    dst.push_back(val);
}

void AppendAqeTriggerJson(std::string &out, const AqeTriggerRecord &tr) {
    out.append("{\"stage_id\":");
    out.append(std::to_string(tr.stage_id));
    out.append(",\"trigger_kind\":");
    AppendJsonEscaped(out, tr.trigger_kind);
    out.append(",\"from_strategy\":");
    AppendJsonEscaped(out, tr.from_strategy);
    out.append(",\"to_strategy\":");
    AppendJsonEscaped(out, tr.to_strategy);
    out.append(",\"estimated_rows\":");
    out.append(std::to_string(tr.estimated_rows));
    out.append(",\"actual_rows\":");
    out.append(std::to_string(tr.actual_rows));
    out.append(",\"reason\":");
    AppendJsonEscaped(out, tr.reason);
    out.push_back('}');
}

} // namespace

std::string EmptyGpuProfileJson() {
    return FormatGpuProfileJson(GpuProfileSnapshot());
}

std::string FormatGpuProfileJson(const GpuProfileSnapshot &snapshot) {
    const GpuPlanWhiteBoxTelemetry &pt = snapshot.plan_telemetry;
    std::string out;
    out.reserve(512u + snapshot.nodes.size() * 256u + pt.stages.size() * 192u);
    out.append("{\"schema_version\":");
    out.append(std::to_string(snapshot.schema_version));
    out.append(",\"total_ms\":");
    out.append(FormatDoubleFixed(snapshot.total_ms, 4));
    out.append(",\"peak_scratch_bytes\":");
    out.append(std::to_string(snapshot.peak_scratch_bytes));
    out.append(",\"spill_bytes\":");
    out.append(std::to_string(snapshot.spill_bytes));
    out.append(",\"nodes\":[");
    for (size_t i = 0u; i < snapshot.nodes.size(); ++i) {
        if (i > 0u) {
            out.push_back(',');
        }
        const TenzzaProfilerNodeRecord &n = snapshot.nodes[i];
        out.append("{\"node_id\":");
        out.append(std::to_string(n.node_id));
        out.append(",\"parent_node_id\":");
        out.append(std::to_string(n.parent_node_id));
        out.append(",\"op_name\":");
        AppendJsonEscaped(out, SafeFixedCString(n.op_name, sizeof(n.op_name)));
        out.append(",\"gpu_kernel_ms\":");
        out.append(FormatDoubleFixed(n.gpu_kernel_ms, 4));
        out.append(",\"h2d_ms\":");
        out.append(FormatDoubleFixed(n.h2d_ms, 4));
        out.append(",\"d2h_ms\":");
        out.append(FormatDoubleFixed(n.d2h_ms, 4));
        out.append(",\"alloc_ms\":");
        out.append(FormatDoubleFixed(n.alloc_ms, 4));
        out.append(",\"sync_wait_ms\":");
        out.append(FormatDoubleFixed(n.sync_wait_ms, 4));
        out.append(",\"host_ms\":");
        out.append(FormatDoubleFixed(n.host_ms, 4));
        out.append(",\"rows_in\":");
        out.append(std::to_string(n.rows_in));
        out.append(",\"rows_out\":");
        out.append(std::to_string(n.rows_out));
        out.append(",\"est_ndv\":");
        out.append(std::to_string(n.est_ndv));
        out.append(",\"actual_ndv\":");
        out.append(std::to_string(n.actual_ndv));
        out.append(",\"peak_scratch_bytes\":");
        out.append(std::to_string(n.peak_scratch_bytes));
        out.append(",\"spill_bytes\":");
        out.append(std::to_string(n.spill_bytes));
        out.append(",\"rg_pruned\":");
        out.append(std::to_string(n.rg_pruned));
        out.append(",\"rg_total\":");
        out.append(std::to_string(n.rg_total));
        out.append(",\"chosen_variant\":");
        AppendJsonEscaped(out, SafeFixedCString(n.chosen_variant, sizeof(n.chosen_variant)));
        out.append(",\"fallback_or_miss_reason\":");
        AppendJsonEscaped(
            out, SafeFixedCString(n.fallback_or_miss_reason, sizeof(n.fallback_or_miss_reason)));
        out.push_back('}');
    }
    out.append("]");

    // White-box planning, execution tier, stage breakdown, AQE triggers & host fallbacks
    out.append(",\"execution_tier\":");
    AppendJsonEscaped(out, ExecutionTierToName(pt.execution_tier));
    out.append(",\"planning_us\":");
    out.append(std::to_string(pt.planning_us));
    out.append(",\"disabled_rules\":");
    AppendJsonStringArray(out, SplitDisabledRulesCsv(pt.disabled_rules));
    out.append(",\"fired_rules\":");
    AppendJsonStringArray(out, pt.fired_rules);
    out.append(",\"vram_precheck_skipped\":");
    out.append(pt.vram_precheck_skipped ? "true" : "false");
    out.append(",\"vram_precheck_us\":");
    out.append(std::to_string(pt.vram_precheck_us));

    out.append(",\"stages\":[");
    for (size_t i = 0u; i < pt.stages.size(); ++i) {
        if (i > 0u) {
            out.push_back(',');
        }
        const StageExplainTelemetry &st = pt.stages[i];
        out.append("{\"stage_id\":");
        out.append(std::to_string(st.stage_id));
        out.append(",\"op_summary\":");
        AppendJsonEscaped(out, st.op_summary);
        out.append(",\"chosen_strategy\":");
        AppendJsonEscaped(out, st.chosen_strategy);
        out.append(",\"expr_tier\":");
        AppendJsonEscaped(out, st.expr_tier);
        out.append(",\"aot_template\":");
        AppendJsonEscaped(out, st.aot_template);
        out.append(",\"fusion_kind\":");
        AppendJsonEscaped(out, st.fusion_kind);
        out.append(",\"breaker_kind\":");
        AppendJsonEscaped(out, st.breaker_kind);
        out.append(",\"estimated_rows\":");
        out.append(std::to_string(st.estimated_rows));
        out.append(",\"estimated_ndv\":");
        out.append(std::to_string(st.estimated_ndv));
        out.append(",\"estimated_vram_bytes\":");
        out.append(std::to_string(st.estimated_vram_bytes));
        out.append(",\"actual_rows\":");
        out.append(std::to_string(st.actual_rows));
        out.append(",\"gpu_time_ms\":");
        out.append(FormatDoubleFixed(st.gpu_time_ms, 4));
        out.append(",\"aqe_replanned\":");
        out.append(st.aqe_replanned ? "true" : "false");
        out.push_back('}');
    }
    out.append("]");

    out.append(",\"aqe_triggers\":[");
    size_t trigger_count = 0u;
    for (size_t i = 0u; i < pt.aqe_triggers.size(); ++i) {
        if (trigger_count > 0u) {
            out.push_back(',');
        }
        AppendAqeTriggerJson(out, pt.aqe_triggers[i]);
        ++trigger_count;
    }
    for (size_t i = 0u; i < snapshot.aqe_triggers.size(); ++i) {
        if (trigger_count > 0u) {
            out.push_back(',');
        }
        AppendAqeTriggerJson(out, snapshot.aqe_triggers[i]);
        ++trigger_count;
    }
    out.append("]");

    std::vector<std::string> fb_reasons;
    AppendUniqueNonEmpty(fb_reasons, pt.host_fallback_reason);
    for (size_t i = 0u; i < pt.host_fallback_reasons.size(); ++i) {
        AppendUniqueNonEmpty(fb_reasons, pt.host_fallback_reasons[i]);
    }
    for (size_t i = 0u; i < snapshot.host_fallback_reasons.size(); ++i) {
        AppendUniqueNonEmpty(fb_reasons, snapshot.host_fallback_reasons[i]);
    }
    for (size_t i = 0u; i < snapshot.nodes.size(); ++i) {
        AppendUniqueNonEmpty(
            fb_reasons,
            SafeFixedCString(snapshot.nodes[i].fallback_or_miss_reason,
                             sizeof(snapshot.nodes[i].fallback_or_miss_reason)));
    }
    out.append(",\"host_fallback_reasons\":");
    AppendJsonStringArray(out, fb_reasons);

    out.push_back('}');
    return out;
}

std::string FormatGpuProfileText(const GpuProfileSnapshot &snapshot) {
    if (snapshot.nodes.empty()) {
        return "(no GPU profile recorded)";
    }
    std::ostringstream oss;
    oss << "TenzzaDB GPU Profile (total=" << FormatDoubleFixed(snapshot.total_ms, 3)
        << "ms, peak_scratch=" << snapshot.peak_scratch_bytes
        << "B, spill=" << snapshot.spill_bytes << "B)\n";

    std::unordered_map<uint32_t, size_t> id_to_idx;
    for (size_t i = 0u; i < snapshot.nodes.size(); ++i) {
        id_to_idx[snapshot.nodes[i].node_id] = i;
    }
    std::unordered_map<uint32_t, std::vector<size_t>> children_map;
    std::vector<size_t> roots;
    for (size_t i = 0u; i < snapshot.nodes.size(); ++i) {
        const uint32_t pid = snapshot.nodes[i].parent_node_id;
        if (pid == 0u || id_to_idx.find(pid) == id_to_idx.end() || pid == snapshot.nodes[i].node_id) {
            roots.push_back(i);
        } else {
            children_map[pid].push_back(i);
        }
    }
    for (size_t r = 0u; r < roots.size(); ++r) {
        RenderProfileTreeNode(snapshot.nodes, children_map, roots[r], std::string(),
                              (r + 1u == roots.size()), true, false, oss);
    }
    return oss.str();
}

std::string FormatGpuProfileCompactSummary(const GpuProfileSnapshot &snapshot) {
    const GpuPlanWhiteBoxTelemetry &pt = snapshot.plan_telemetry;
    const bool has_whitebox =
        (pt.planning_us > 0ULL) || !pt.stages.empty() || pt.vram_precheck_skipped ||
        !pt.aqe_triggers.empty() || !snapshot.aqe_triggers.empty();
    if (snapshot.nodes.empty() && !has_whitebox) {
        return std::string();
    }
    std::ostringstream oss;
    if (has_whitebox) {
        oss << "[tier=" << ExecutionTierToName(pt.execution_tier)
            << " plan=" << pt.planning_us << "us"
            << " stages=" << pt.stages.size();
        if (pt.vram_precheck_skipped) {
            oss << " vram_skip=" << pt.vram_precheck_us << "us";
        }
        const size_t total_aqe = pt.aqe_triggers.size() + snapshot.aqe_triggers.size();
        if (total_aqe > 0u) {
            oss << " aqe=" << total_aqe;
        }
        oss << "]";
        if (!snapshot.nodes.empty()) {
            oss << "\n";
        }
    }
    if (!snapshot.nodes.empty()) {
        std::unordered_map<uint32_t, size_t> id_to_idx;
        for (size_t i = 0u; i < snapshot.nodes.size(); ++i) {
            id_to_idx[snapshot.nodes[i].node_id] = i;
        }
        std::unordered_map<uint32_t, std::vector<size_t>> children_map;
        std::vector<size_t> roots;
        for (size_t i = 0u; i < snapshot.nodes.size(); ++i) {
            const uint32_t pid = snapshot.nodes[i].parent_node_id;
            if (pid == 0u || id_to_idx.find(pid) == id_to_idx.end() ||
                pid == snapshot.nodes[i].node_id) {
                roots.push_back(i);
            } else {
                children_map[pid].push_back(i);
            }
        }
        for (size_t r = 0u; r < roots.size(); ++r) {
            RenderProfileTreeNode(snapshot.nodes, children_map, roots[r], std::string(),
                                  (r + 1u == roots.size()), true, true, oss);
        }
    }
    std::string out = oss.str();
    while (!out.empty() && out[out.size() - 1u] == '\n') {
        out.erase(out.size() - 1u);
    }
    return out;
}

bool ShouldProfileQueryExecution(ClientContext &context) {
    if (QueryProfiler::Get(context).IsEnabled() || IsTenzzaProfileEnabled(context)) {
        return true;
    }
    if (IsPrimitivesEngineLoadedNow()) {
        const PrimitivesApiTable &papi = GetPrimitivesApi();
        if (papi.profiler_is_enabled != nullptr && papi.profiler_is_enabled() != 0) {
            return true;
        }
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
        if (papi.mem_end_query != nullptr) {
            (void)papi.mem_end_query(query_id_);
        }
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
        if (prev_enabled_ == 0) {
            if (papi.profiler_set_enabled(1) == TENZZA_OK) {
                toggled_enabled_ = true;
            }
        }
        uint64_t h = 0ULL;
        if (papi.profiler_begin_query(&h) == TENZZA_OK) {
            handle_ = h;
        }
    }
    TenzzaMemoryArbitratorStats st;
    if (TryQueryMemArbitratorStats(device_id_, st)) {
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
    if (TryQueryMemArbitratorStats(device_id_, mst)) {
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
    if (stack_.empty()) {
        return;
    }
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
    if (self_host_ms < 0.0) {
        self_host_ms = 0.0;
    }

    if (!stack_.empty()) {
        stack_.back().children_wall_ms += total_wall_ms;
        stack_.back().rows_in += rows_out;
    }

    uint32_t rg_pruned_delta = 0u;
    uint32_t rg_total_delta = 0u;
    if (TenzzaStorageStatsState *ss = CurrentStorageStatsState()) {
        const int64_t end_pruned = ss->rg_pruned.load(std::memory_order_relaxed);
        const int64_t end_loaded = ss->rg_loaded.load(std::memory_order_relaxed);
        const int64_t dp = (end_pruned > frame.start_rg_pruned)
                               ? (end_pruned - frame.start_rg_pruned)
                               : 0;
        const int64_t dl = (end_loaded > frame.start_rg_loaded)
                               ? (end_loaded - frame.start_rg_loaded)
                               : 0;
        rg_pruned_delta = static_cast<uint32_t>(dp);
        rg_total_delta = static_cast<uint32_t>(dp + dl);
    }

    uint64_t peak_scratch = 0ULL;
    uint64_t spill_delta = frame.spill_bytes;
    TenzzaMemoryArbitratorStats mst;
    if (TryQueryMemArbitratorStats(device_id_, mst)) {
        peak_scratch = std::max(mst.scratch_live_bytes, mst.query_peak_bytes);
        if (mst.spill_out_bytes_total > frame.start_spill_total) {
            spill_delta = std::max(spill_delta, mst.spill_out_bytes_total - frame.start_spill_total);
        }
    } else if (papi.device_vram_stats != nullptr) {
        uint64_t live_b = 0ULL;
        uint64_t peak_b = 0ULL;
        if (papi.device_vram_stats(&live_b, &peak_b) == TENZZA_PRIM_OK) {
            peak_scratch = peak_b;
        }
    }

    TenzzaProfilerNodeRecord rec;
    std::memset(&rec, 0, sizeof(rec));
    rec.node_id = frame.node_id;
    rec.parent_node_id = frame.parent_node_id;
    CopyCStringFixed(rec.op_name, sizeof(rec.op_name), frame.op_name);
    CopyCStringFixed(rec.chosen_variant, sizeof(rec.chosen_variant), frame.chosen_variant);
    const std::string eff_fb =
        !fallback_reason.empty() ? fallback_reason : frame.fallback_reason;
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
    if (!stack_.empty() && !variant.empty()) {
        stack_.back().chosen_variant = variant;
    }
}

void GpuProfileCollector::RecordNdvOnActiveNode(uint64_t est_ndv, uint64_t actual_ndv) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!stack_.empty()) {
        if (est_ndv > 0ULL) {
            stack_.back().est_ndv = est_ndv;
        }
        if (actual_ndv > 0ULL) {
            stack_.back().actual_ndv = actual_ndv;
        }
    }
}

void GpuProfileCollector::RecordSpillOnActiveNode(uint64_t spill_bytes) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!stack_.empty()) {
        stack_.back().spill_bytes += spill_bytes;
    }
}

void GpuProfileCollector::RecordFallbackReasonOnActiveNode(const std::string &reason) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!stack_.empty() && !reason.empty()) {
        stack_.back().fallback_reason = reason;
    }
}

void GpuProfileCollector::RecordHostMsOnActiveNode(double extra_host_ms) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!stack_.empty() && extra_host_ms > 0.0) {
        stack_.back().extra_host_ms += extra_host_ms;
    }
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
    if (!reason.empty()) {
        host_fallback_reasons_.push_back(reason);
    }
}

uint32_t GpuProfileCollector::BeginGpuSpanOnActiveNode(TenzzaProfilerSpanKind kind,
                                                       TenzzaStream stream) {
    std::lock_guard<std::mutex> lk(mu_);
    if (handle_ == 0ULL) {
        return 0u;
    }
    const uint32_t nid = stack_.empty() ? 1u : stack_.back().node_id;
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (papi.profiler_begin_gpu_span == nullptr) {
        return 0u;
    }
    uint32_t sid = 0u;
    if (papi.profiler_begin_gpu_span(handle_, nid, static_cast<int32_t>(kind), stream, &sid) ==
        TENZZA_OK) {
        return sid;
    }
    return 0u;
}

void GpuProfileCollector::EndGpuSpan(uint32_t span_id, TenzzaStream stream) {
    std::lock_guard<std::mutex> lk(mu_);
    if (handle_ == 0ULL || span_id == 0u) {
        return;
    }
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (papi.profiler_end_gpu_span != nullptr) {
        (void)papi.profiler_end_gpu_span(handle_, span_id, stream);
    }
}

GpuProfileSnapshot GpuProfileCollector::Finalize() {
    std::lock_guard<std::mutex> lk(mu_);
    GpuProfileSnapshot snap;
    if (finalized_) {
        return snap;
    }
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

    if (snap.nodes.empty() && !local_nodes_.empty()) {
        snap.nodes = local_nodes_;
    }

    // Order nodes monotonically by node_id (top-down preorder of execution tree).
    std::sort(snap.nodes.begin(), snap.nodes.end(),
              [](const TenzzaProfilerNodeRecord &a, const TenzzaProfilerNodeRecord &b) {
                  return a.node_id < b.node_id;
              });

    const auto now = std::chrono::steady_clock::now();
    snap.total_ms = std::chrono::duration<double, std::milli>(now - query_start_).count();

    uint64_t peak_scratch = 0ULL;
    uint64_t total_spill = 0ULL;
    for (size_t i = 0u; i < snap.nodes.size(); ++i) {
        if (snap.nodes[i].peak_scratch_bytes > peak_scratch) {
            peak_scratch = snap.nodes[i].peak_scratch_bytes;
        }
        total_spill += snap.nodes[i].spill_bytes;
    }

    TenzzaMemoryArbitratorStats mst;
    if (TryQueryMemArbitratorStats(device_id_, mst)) {
        peak_scratch = std::max(peak_scratch, std::max(mst.query_peak_bytes, mst.scratch_live_bytes));
        if (mst.spill_out_bytes_total > query_start_spill_total_) {
            total_spill =
                std::max(total_spill, mst.spill_out_bytes_total - query_start_spill_total_);
        }
    }

    snap.peak_scratch_bytes = peak_scratch;
    snap.spill_bytes = total_spill;
    snap.plan_telemetry = plan_telemetry_;
    snap.aqe_triggers = aqe_triggers_;
    snap.host_fallback_reasons = host_fallback_reasons_;
    snap.json = FormatGpuProfileJson(snap);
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
