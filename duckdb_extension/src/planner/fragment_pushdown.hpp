// SPDX-License-Identifier: Apache-2.0
// Unified bottom-up FragmentPushdown planner and compatibility bridge over Fragment IR.
// Replaces split NativePlan + LogicalTqexSubtree planning with one bottom-up pass covering
// all 14 FragmentOpKind relational families, WHOLE_QUERY_ROOT, LEAF_SOURCE, STREAMING_OPERATOR,
// and STAGE_GRAPH_BRIDGE / LEGACY_NATIVE_PLAN delegation (strict -std=c++11).
#pragma once

#include "planner/fragment_ir.hpp"
#include "runtime/physical_gpu_fragment.hpp"
#include "tqex_execution_mode.hpp"
#include "tqex_optimizer_hook.hpp"

#include "duckdb/planner/logical_operator.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace duckdb {

class ClientContext;

namespace tqex {

struct FragmentPushdownOptions {
    TqexExecutionMode mode;
    bool require_native;
    string device;
    TqexFusionPolicy fusion_policy;
    bool allow_leaf_source;
    bool allow_streaming_operator;
    bool prepare_bridged_native_plan;
    uint64_t leaf_min_rows;
    bool allow_tcr_gpu_executor;
    bool prefer_resident_multi_agg_only;
    int32_t gpu_device_id;
    std::string forced_variant;

    FragmentPushdownOptions()
        : mode(TqexExecutionMode::AUTO),
          require_native(false),
          device("auto"),
          fusion_policy(TqexFusionPolicy::AUTO),
          allow_leaf_source(true),
          allow_streaming_operator(true),
          prepare_bridged_native_plan(false),
          leaf_min_rows(0),
          allow_tcr_gpu_executor(false),
          prefer_resident_multi_agg_only(false),
          gpu_device_id(0) {}

    static FragmentPushdownOptions FromContext(ClientContext &context);
};

struct FragmentPushdownResult {
    bool pushed_down;
    FragmentOwnershipMode ownership_mode;
    size_t leaf_sources_pushed;
    size_t streaming_operators_pushed;
    idx_t total_native_physical_children;
    shared_ptr<FragmentPlan> plan;
    vector<shared_ptr<FragmentPlan>> pushed_fragments;
    TqexSupportDecision decision;

    FragmentPushdownResult()
        : pushed_down(false),
          ownership_mode(FragmentOwnershipMode::WHOLE_QUERY_ROOT),
          leaf_sources_pushed(0),
          streaming_operators_pushed(0),
          total_native_physical_children(0) {}
};

class FragmentPushdown {
public:
    // Classifies a single DuckDB LogicalOperator into one of the 14 FragmentOpKind families.
    // Returns false for DDL/DML/utility or unsupported extension operators.
    static bool ClassifyLogicalOperator(const LogicalOperator &op, FragmentOpKind &kind_out);

    // Builds a bottom-up FragmentNode graph covering the full DuckDB LogicalOperator tree.
    // Tags SCAN nodes with StorageSourceFactory::ClassifyLogicalGet and assigns post-order IDs.
    // Fails closed with TqexSupportCode::UNSUPPORTED_LOGICAL_OPERATOR on unknown nodes.
    static unique_ptr<FragmentNode> BuildFragmentGraph(const LogicalOperator &root,
                                                       uint32_t &next_node_id,
                                                       TqexSupportDecision &decision);
    static unique_ptr<FragmentNode> BuildFragmentGraph(const LogicalOperator &root,
                                                       TqexSupportDecision &decision);

    // Environment controls inherited from legacy subtree pushdown.
    static bool IsSubtreePushdownEnabled();
    static bool IsForceCpuFallbackEnabled();
    static uint64_t LeafMinRowsFromEnv();

    // Compatibility bridge helpers: detects multi-stage join/aggregate/delim/set/window/CTE
    // topologies and attaches existing compiled NativePlans cleanly onto FragmentPlan.
    static bool RequiresStageGraphBridge(const FragmentNode &node);
    static void AttachNativePlanBridge(FragmentPlan &fragment_plan,
                                       unique_ptr<NativePlan> native_plan,
                                       const TqexSupportDecision &native_decision,
                                       const FragmentPushdownOptions &options);

    // Whole-query analysis (WHOLE_QUERY_ROOT, strictly native_physical_children == 0).
    // Used under tqex-gpu, tqex-hybrid, --require-native, or whole-query auto.
    // Fails closed with stable TqexSupportCode when unsupported.
    static shared_ptr<FragmentPlan> AnalyzeWholeQuery(const LogicalOperator &root,
                                                      const FragmentPushdownOptions &options);

    // Whole-query logical rewrite replacing `plan` with a childless LogicalGpuFragment
    // (WHOLE_QUERY_ROOT, native_physical_children == 0) when supported.
    static FragmentPushdownResult RewriteWholeQuery(
        ClientContext &context, unique_ptr<LogicalOperator> &plan,
        const FragmentPushdownOptions &options,
        shared_ptr<TqexClientContextState> hook_state = nullptr);

    // Mixed-mode bottom-up rewrite strictly scoped to `--mode auto && !require_native`.
    // Splits childless LEAF_SOURCE (PhysicalGpuFragmentSource) and non-leaf STREAMING_OPERATOR
    // (PhysicalGpuFragmentOperator) with exact native_physical_children accounting.
    static FragmentPushdownResult RewriteMixedMode(
        ClientContext &context, unique_ptr<LogicalOperator> &plan,
        const FragmentPushdownOptions &options,
        shared_ptr<TqexClientContextState> hook_state = nullptr);

    // Unified top-level entrypoint: dispatches DUCKDB, strict WHOLE_QUERY_ROOT, or
    // AUTO (whole-query first, then mixed-mode bottom-up fragment pushdown).
    static FragmentPushdownResult Run(ClientContext &context, unique_ptr<LogicalOperator> &plan,
                                      const FragmentPushdownOptions &options,
                                      shared_ptr<TqexClientContextState> hook_state = nullptr);
};

} // namespace tqex
} // namespace duckdb
