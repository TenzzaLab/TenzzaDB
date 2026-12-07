// SPDX-License-Identifier: Apache-2.0
// Unified Fragment IR serialization, node counting, and canonical LogicalOpClass mapping.
// Strict -std=c++11.
#include "planner/fragment_ir.hpp"

#include <sstream>

namespace duckdb {
namespace tqex {

namespace {

const char *FragmentOwnershipModeToName(FragmentOwnershipMode mode) {
    switch (mode) {
    case FragmentOwnershipMode::WHOLE_QUERY_ROOT:
        return "WHOLE_QUERY_ROOT";
    case FragmentOwnershipMode::LEAF_SOURCE:
        return "LEAF_SOURCE";
    case FragmentOwnershipMode::STREAMING_OPERATOR:
        return "STREAMING_OPERATOR";
    default:
        return "UNKNOWN";
    }
}

const char *FragmentExecutionBackendToName(FragmentExecutionBackend backend) {
    switch (backend) {
    case FragmentExecutionBackend::FAST_GPU_NATIVE:
        return "FAST_GPU_NATIVE";
    case FragmentExecutionBackend::STAGE_GRAPH_BRIDGE:
        return "STAGE_GRAPH_BRIDGE";
    case FragmentExecutionBackend::LEGACY_NATIVE_PLAN:
        return "LEGACY_NATIVE_PLAN";
    default:
        return "UNKNOWN";
    }
}

void AppendJsonEscaped(std::string &out, const std::string &value) {
    out.push_back('"');
    for (size_t i = 0; i < value.size(); ++i) {
        const char ch = value[i];
        switch (ch) {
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
        default: {
            const unsigned char uch = static_cast<unsigned char>(ch);
            if (uch < 0x20u) {
                static const char kHex[] = "0123456789abcdef";
                out.append("\\u00");
                out.push_back(kHex[(uch >> 4) & 0x0Fu]);
                out.push_back(kHex[uch & 0x0Fu]);
            } else {
                out.push_back(ch);
            }
            break;
        }
        }
    }
    out.push_back('"');
}

void AppendUint64(std::string &out, uint64_t value) {
    std::ostringstream oss;
    oss << value;
    out.append(oss.str());
}

void AppendTypesArray(std::string &out, const vector<LogicalType> &types) {
    out.push_back('[');
    for (size_t i = 0; i < types.size(); ++i) {
        if (i > 0) {
            out.push_back(',');
        }
        AppendJsonEscaped(out, types[i].ToString());
    }
    out.push_back(']');
}

size_t CountFragmentNodes(const FragmentNode *node) {
    if (!node) {
        return 0;
    }
    size_t count = 1;
    for (size_t i = 0; i < node->children.size(); ++i) {
        count += CountFragmentNodes(node->children[i].get());
    }
    return count;
}

void AppendFragmentNodeJson(std::string &out, const FragmentNode *node) {
    if (!node) {
        out.append("null");
        return;
    }
    out.append("{\"node_id\":");
    AppendUint64(out, static_cast<uint64_t>(node->node_id));
    out.append(",\"op_kind\":");
    AppendJsonEscaped(out, FragmentOpKindToName(node->op_kind));
    out.append(",\"op_class\":");
    AppendJsonEscaped(out, LogicalOpClassToName(node->op_class));
    out.append(",\"table_index\":");
    AppendUint64(out, static_cast<uint64_t>(node->table_index));
    out.append(",\"estimated_cardinality\":");
    AppendUint64(out, node->estimated_cardinality);
    out.append(",\"storage_backend\":");
    AppendJsonEscaped(out, StorageBackendKindToName(node->storage_backend));
    out.append(",\"requires_binary_collation\":");
    out.append(node->requires_binary_collation ? "true" : "false");
    out.append(",\"op_summary\":");
    AppendJsonEscaped(out, node->op_summary);
    out.append(",\"selected_variant\":");
    AppendJsonEscaped(out, node->selected_variant);
    out.append(",\"output_types\":");
    AppendTypesArray(out, node->output_types);
    out.append(",\"children\":[");
    for (size_t i = 0; i < node->children.size(); ++i) {
        if (i > 0) {
            out.push_back(',');
        }
        AppendFragmentNodeJson(out, node->children[i].get());
    }
    out.append("]}");
}

} // namespace

LogicalOpClass FragmentOpToLogicalClass(FragmentOpKind kind) {
    switch (kind) {
    case FragmentOpKind::SCAN:
    case FragmentOpKind::FILTER:
    case FragmentOpKind::CTE_REF:
        return LogicalOpClass::SCAN_FILTER;
    case FragmentOpKind::PROJECTION:
        return LogicalOpClass::EXPR_EVAL;
    case FragmentOpKind::AGGREGATE:
    case FragmentOpKind::DISTINCT:
        return LogicalOpClass::GROUPED_AGG;
    case FragmentOpKind::HASH_JOIN:
    case FragmentOpKind::DELIM_JOIN:
    case FragmentOpKind::NESTED_LOOP_JOIN:
        return LogicalOpClass::HASH_JOIN;
    case FragmentOpKind::ORDER:
    case FragmentOpKind::TOP_N:
        return LogicalOpClass::SORT_TOPN;
    case FragmentOpKind::LIMIT:
        return LogicalOpClass::LIMIT_OFFSET;
    case FragmentOpKind::WINDOW:
        return LogicalOpClass::WINDOW;
    case FragmentOpKind::SET_OP:
        return LogicalOpClass::SET_OP;
    default:
        return LogicalOpClass::SCAN_FILTER;
    }
}

size_t FragmentPlan::NodeCount() const {
    return CountFragmentNodes(root.get());
}

std::string FragmentPlan::ToSummaryJson() const {
    std::string out;
    out.reserve(512);
    out.append("{\"ownership_mode\":");
    AppendJsonEscaped(out, FragmentOwnershipModeToName(ownership_mode));
    out.append(",\"backend\":");
    AppendJsonEscaped(out, FragmentExecutionBackendToName(backend));
    out.append(",\"support_code\":");
    AppendJsonEscaped(out, TqexSupportCodeName(support_code));
    out.append(",\"support_message\":");
    AppendJsonEscaped(out, support_message);
    out.append(",\"operator_family\":");
    AppendJsonEscaped(out, operator_family);
    out.append(",\"selected_variant\":");
    AppendJsonEscaped(out, selected_variant);
    out.append(",\"native_physical_children\":");
    AppendUint64(out, static_cast<uint64_t>(native_physical_children));
    out.append(",\"has_stage_graph_bridge\":");
    out.append(has_stage_graph_bridge ? "true" : "false");
    out.append(",\"has_bridged_native_plan\":");
    out.append(bridged_native_plan ? "true" : "false");
    out.append(",\"node_count\":");
    AppendUint64(out, static_cast<uint64_t>(NodeCount()));
    out.append(",\"output_types\":");
    AppendTypesArray(out, output_types);
    out.append(",\"root\":");
    AppendFragmentNodeJson(out, root.get());
    out.push_back('}');
    return out;
}

} // namespace tqex
} // namespace duckdb
