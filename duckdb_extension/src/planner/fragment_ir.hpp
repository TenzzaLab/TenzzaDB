// SPDX-License-Identifier: Apache-2.0
// Unified Fragment IR representing relational subplans for whole-query root,
// childless leaf source, and streaming non-leaf GPU operator pushdown (strict -std=c++11).
#pragma once

#include "runtime/kernel_registry.hpp"
#include "storage/compressed_storage_source.hpp"
#include "tqex/native_plan.hpp"
#include "tqex_support.hpp"

#include "duckdb/common/types.hpp"
#include "duckdb/common/unique_ptr.hpp"
#include "duckdb/common/vector.hpp"
#include "duckdb/planner/logical_operator.hpp"

#include <cstdint>
#include <memory>
#include <string>

namespace duckdb {
namespace tqex {

// All 14 relational operator families covered by the unified Fragment IR.
enum class FragmentOpKind : uint8_t {
    SCAN = 0,
    FILTER = 1,
    PROJECTION = 2,
    AGGREGATE = 3,
    HASH_JOIN = 4,
    ORDER = 5,
    TOP_N = 6,
    LIMIT = 7,
    DISTINCT = 8,
    WINDOW = 9,
    SET_OP = 10,
    CTE_REF = 11,
    DELIM_JOIN = 12,
    NESTED_LOOP_JOIN = 13,
};

enum { TQEX_FRAGMENT_OP_KIND_COUNT = 14 };

inline const char *FragmentOpKindToName(FragmentOpKind kind) {
    switch (kind) {
    case FragmentOpKind::SCAN:
        return "SCAN";
    case FragmentOpKind::FILTER:
        return "FILTER";
    case FragmentOpKind::PROJECTION:
        return "PROJECTION";
    case FragmentOpKind::AGGREGATE:
        return "AGGREGATE";
    case FragmentOpKind::HASH_JOIN:
        return "HASH_JOIN";
    case FragmentOpKind::ORDER:
        return "ORDER";
    case FragmentOpKind::TOP_N:
        return "TOP_N";
    case FragmentOpKind::LIMIT:
        return "LIMIT";
    case FragmentOpKind::DISTINCT:
        return "DISTINCT";
    case FragmentOpKind::WINDOW:
        return "WINDOW";
    case FragmentOpKind::SET_OP:
        return "SET_OP";
    case FragmentOpKind::CTE_REF:
        return "CTE_REF";
    case FragmentOpKind::DELIM_JOIN:
        return "DELIM_JOIN";
    case FragmentOpKind::NESTED_LOOP_JOIN:
        return "NESTED_LOOP_JOIN";
    default:
        return "UNKNOWN";
    }
}

enum class FragmentOwnershipMode : uint8_t {
    // Whole-query root replacement (childless, native_physical_children == 0).
    WHOLE_QUERY_ROOT = 0,
    // Childless leaf source inside mixed auto mode (supersedes PhysicalTqexSubtree).
    LEAF_SOURCE = 1,
    // Non-leaf streaming GPU operator ingesting DuckDB DataChunk children.
    STREAMING_OPERATOR = 2,
};

enum class FragmentExecutionBackend : uint8_t {
    // Zero-LibTorch fast compressed / TCR native GPU execution path.
    FAST_GPU_NATIVE = 0,
    // Compatibility bridge for not-yet-ported multi-stage or CPU-only stage-graph plans.
    STAGE_GRAPH_BRIDGE = 1,
    // Delegated through existing NativePlan execution runtime.
    LEGACY_NATIVE_PLAN = 2,
};

struct FragmentNode {
    uint32_t node_id;
    FragmentOpKind op_kind;
    LogicalOpClass op_class;
    idx_t table_index;
    vector<LogicalType> output_types;
    vector<unique_ptr<FragmentNode>> children;
    uint64_t estimated_cardinality;
    StorageBackendKind storage_backend;
    bool requires_binary_collation;
    std::string op_summary;
    std::string selected_variant;

    FragmentNode()
        : node_id(0),
          op_kind(FragmentOpKind::SCAN),
          op_class(LogicalOpClass::SCAN_FILTER),
          table_index(0),
          estimated_cardinality(0),
          storage_backend(StorageBackendKind::DUCKDB),
          requires_binary_collation(false) {}
};

struct TcrExecNode;
struct FragmentSubtreeMultiAggSpec;

struct FragmentPlan {
    FragmentOwnershipMode ownership_mode;
    FragmentExecutionBackend backend;
    unique_ptr<FragmentNode> root;
    vector<LogicalType> output_types;
    TqexSupportCode support_code;
    std::string support_message;
    std::string operator_family;
    std::string selected_variant;
    idx_t native_physical_children;
    bool has_stage_graph_bridge;
    // Optional bridge carrying an existing compiled NativePlan during incremental migration.
    std::shared_ptr<NativePlan> bridged_native_plan;
    // Zero-LibTorch GPU relational execution tree (TcrFragmentExecutor over libtqex_rocm_fast.so).
    shared_ptr<TcrExecNode> tcr_exec_root;
    // Leaf resident fixed multi-aggregate / Top-N subtree spec (supersedes LegacySubtree).
    shared_ptr<const FragmentSubtreeMultiAggSpec> subtree_multi_agg_spec;
    // Original DuckDB logical plan stashed only in AUTO && !require_native mode so
    // runtime GPU VRAM OOM can fall back cleanly inside the active ClientContext transaction.
    unique_ptr<LogicalOperator> cpu_fallback_logical_plan;
    int32_t gpu_device_id;
    std::string forced_variant_id;

    FragmentPlan()
        : ownership_mode(FragmentOwnershipMode::WHOLE_QUERY_ROOT),
          backend(FragmentExecutionBackend::FAST_GPU_NATIVE),
          support_code(TqexSupportCode::NOT_EVALUATED),
          native_physical_children(0),
          has_stage_graph_bridge(false),
          gpu_device_id(0) {}

    bool IsWholeQuery() const {
        return ownership_mode == FragmentOwnershipMode::WHOLE_QUERY_ROOT;
    }
    bool IsLeafSource() const {
        return ownership_mode == FragmentOwnershipMode::LEAF_SOURCE;
    }
    bool IsStreamingOperator() const {
        return ownership_mode == FragmentOwnershipMode::STREAMING_OPERATOR;
    }

    size_t NodeCount() const;
    std::string ToSummaryJson() const;
};

// Maps a FragmentOpKind to its canonical LogicalOpClass (<= 10 classes).
LogicalOpClass FragmentOpToLogicalClass(FragmentOpKind kind);

} // namespace tqex
} // namespace duckdb
