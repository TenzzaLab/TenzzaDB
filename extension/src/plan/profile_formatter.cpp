// SPDX-License-Identifier: Apache-2.0
// Pure GPU EXPLAIN ANALYZE profile snapshot formatters (JSON, hierarchical UTF-8
// tree report, and compact summary). Strict -std=c++11.
// SC-12 pure plan/ leaf: ZERO executor/, optimizer/, or planner/ includes.

#include "plan/profile_formatter.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace duckdb {
namespace tenzza {

namespace {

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

std::string FormatDoubleFixed(double v, int precision) {
    if (!std::isfinite(v) || v < 0.0) {
        v = 0.0;
    }
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.*f", precision, v);
    return std::string(buf);
}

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

void BuildProfileTreeIndex(const std::vector<TenzzaProfilerNodeRecord> &nodes,
                           std::unordered_map<uint32_t, std::vector<size_t>> &children_map,
                           std::vector<size_t> &roots) {
    std::unordered_map<uint32_t, size_t> id_to_idx;
    for (size_t i = 0u; i < nodes.size(); ++i) {
        id_to_idx[nodes[i].node_id] = i;
    }
    for (size_t i = 0u; i < nodes.size(); ++i) {
        const uint32_t pid = nodes[i].parent_node_id;
        if (pid == 0u || id_to_idx.find(pid) == id_to_idx.end() || pid == nodes[i].node_id) {
            roots.push_back(i);
        } else {
            children_map[pid].push_back(i);
        }
    }
}

} // namespace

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

    std::unordered_map<uint32_t, std::vector<size_t>> children_map;
    std::vector<size_t> roots;
    BuildProfileTreeIndex(snapshot.nodes, children_map, roots);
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
        std::unordered_map<uint32_t, std::vector<size_t>> children_map;
        std::vector<size_t> roots;
        BuildProfileTreeIndex(snapshot.nodes, children_map, roots);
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

} // namespace tenzza
} // namespace duckdb
