// SPDX-License-Identifier: Apache-2.0
// Unified bottom-up GPU-native FragmentPushdown planner over Fragment IR.
// Covers all 14 FragmentOpKind relational families across WHOLE_QUERY_ROOT,
// LEAF_SOURCE, and STREAMING_OPERATOR pushdown (strict -std=c++11).
#pragma once

#include "planner/expr_program_lowerer.hpp"
#include "planner/fragment_ir.hpp"
#include "executor/physical_gpu_fragment.hpp"
#include "tenzza_execution_mode.hpp"
#include "tenzza_agg_api.h"
#include "tenzza_optimizer_hook.hpp"

#include "duckdb/parser/group_by_node.hpp"
#include "duckdb/planner/column_binding.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/logical_operator.hpp"
#include "duckdb/planner/operator/logical_aggregate.hpp"
#include "duckdb/planner/operator/logical_projection.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace duckdb {

class ClientContext;

namespace tenzza {

struct FragmentPushdownOptions {
    TenzzaExecutionMode mode;
    bool require_native;
    string device;
    TenzzaFusionPolicy fusion_policy;
    bool allow_leaf_source;
    bool allow_streaming_operator;
    uint64_t leaf_min_rows;
    bool allow_gpu_fragment_executor;
    bool require_gpu_runtime_ready;
    bool prefer_resident_multi_agg_only;
    int32_t gpu_device_id;
    std::string forced_variant;

    FragmentPushdownOptions()
        : mode(TenzzaExecutionMode::AUTO),
          require_native(false),
          device("auto"),
          fusion_policy(TenzzaFusionPolicy::AUTO),
          allow_leaf_source(true),
          allow_streaming_operator(true),
          leaf_min_rows(0),
          allow_gpu_fragment_executor(true),
          require_gpu_runtime_ready(false),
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
    TenzzaSupportDecision decision;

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
    // Fails closed with TenzzaSupportCode::UNSUPPORTED_LOGICAL_OPERATOR on unknown nodes.
    static unique_ptr<FragmentNode> BuildFragmentGraph(const LogicalOperator &root,
                                                       uint32_t &next_node_id,
                                                       TenzzaSupportDecision &decision);
    static unique_ptr<FragmentNode> BuildFragmentGraph(const LogicalOperator &root,
                                                       TenzzaSupportDecision &decision);

    // Environment controls inherited from legacy subtree pushdown.
    static bool IsSubtreePushdownEnabled();
    static bool IsForceCpuFallbackEnabled();
    static uint64_t LeafMinRowsFromEnv();

    // Detects multi-stage join/aggregate/delim/set/window/CTE fragment graphs.
    static bool IsMultiStageFragmentGraph(const FragmentNode &node);

    // Whole-query GPU-native analysis (WHOLE_QUERY_ROOT, strictly native_physical_children == 0).
    // Lowers directly to ExecNode with FAST_GPU_NATIVE backend; fails closed with stable
    // TenzzaSupportCode when unsupported.
    static shared_ptr<FragmentPlan> AnalyzeWholeQuery(ClientContext &context,
                                                      const LogicalOperator &root,
                                                      const FragmentPushdownOptions &options);

    // Whole-query logical rewrite replacing `plan` with a childless LogicalGpuFragment
    // (WHOLE_QUERY_ROOT, native_physical_children == 0) when supported.
    static FragmentPushdownResult RewriteWholeQuery(
        ClientContext &context, unique_ptr<LogicalOperator> &plan,
        const FragmentPushdownOptions &options,
        shared_ptr<TenzzaClientContextState> hook_state = nullptr);

    // Mixed-mode bottom-up rewrite strictly scoped to `--mode auto && !require_native`.
    // Splits childless LEAF_SOURCE (PhysicalGpuFragmentSource) and non-leaf STREAMING_OPERATOR
    // (PhysicalGpuFragmentOperator) with exact native_physical_children accounting.
    static FragmentPushdownResult RewriteMixedMode(
        ClientContext &context, unique_ptr<LogicalOperator> &plan,
        const FragmentPushdownOptions &options,
        shared_ptr<TenzzaClientContextState> hook_state = nullptr);

    // Unified top-level entrypoint: dispatches DUCKDB, strict WHOLE_QUERY_ROOT, or
    // AUTO (whole-query first, then mixed-mode bottom-up fragment pushdown).
    static FragmentPushdownResult Run(ClientContext &context, unique_ptr<LogicalOperator> &plan,
                                      const FragmentPushdownOptions &options,
                                      shared_ptr<TenzzaClientContextState> hook_state = nullptr);
};

// ============================================================================
// Extended Aggregate, GROUPING SETS, agg FILTER, Scalar-Subquery RHS, and
// Two-Stage GPU Aggregation Planner Descriptors (fragment_pushdown_ext.cpp)
// ============================================================================

struct ExtendedAggItemDesc {
    bool supported;
    TenzzaAggOpKind agg_op;
    bool is_distinct;
    bool is_extended_op;
    bool is_first_any_value;
    bool has_filter;
    bool has_order_arg;
    bool is_quantile;
    double quantile_q;
    bool quantile_desc;
    bool collation_is_non_binary;
    bool order_col_is_non_binary_collation;
    bool is_m4_general_agg;
    bool string_agg_sep_is_null;
    bool preserve_null_elements;
    bool multi_quantile_desc;
    std::string string_agg_sep;
    std::vector<double> multi_quantiles;
    TenzzaAggExtSpec ext_spec;
    LoweredExprProgram filter_program;
    std::string func_name;
    std::string fail_reason;

    ExtendedAggItemDesc()
        : supported(false),
          agg_op(TENZZA_AGG_OP_COUNT_STAR),
          is_distinct(false),
          is_extended_op(false),
          is_first_any_value(false),
          has_filter(false),
          has_order_arg(false),
          is_quantile(false),
          quantile_q(0.5),
          quantile_desc(false),
          collation_is_non_binary(false),
          order_col_is_non_binary_collation(false),
          is_m4_general_agg(false),
          string_agg_sep_is_null(false),
          preserve_null_elements(false),
          multi_quantile_desc(false),
          string_agg_sep(",") {
        std::memset(&ext_spec, 0, sizeof(ext_spec));
        ext_spec.order_col_idx = std::numeric_limits<uint32_t>::max();
        ext_spec.quantile_q = 0.5;
    }
};

struct GroupingSetPlanEntry {
    std::vector<idx_t> active_group_indices;
    std::vector<idx_t> null_group_indices;
    std::vector<int64_t> grouping_function_values;
    bool is_empty_set;

    GroupingSetPlanEntry() : is_empty_set(false) {}
};

struct ExtendedAggregateLoweringDesc {
    bool ok;
    bool has_extended_agg;
    bool has_agg_filter;
    bool has_grouping_sets;
    bool collation_is_non_binary;
    idx_t group_index;
    idx_t aggregate_index;
    idx_t groupings_index;
    uint32_t num_groups;
    uint32_t num_aggregates;
    uint32_t num_grouping_functions;
    std::vector<ExtendedAggItemDesc> aggs;
    std::vector<GroupingSetPlanEntry> grouping_sets;
    TenzzaSupportCode support_code;
    std::string fail_reason;

    ExtendedAggregateLoweringDesc()
        : ok(false),
          has_extended_agg(false),
          has_agg_filter(false),
          has_grouping_sets(false),
          collation_is_non_binary(false),
          group_index(0),
          aggregate_index(0),
          groupings_index(DConstants::INVALID_INDEX),
          num_groups(0),
          num_aggregates(0),
          num_grouping_functions(0),
          support_code(TenzzaSupportCode::NOT_EVALUATED) {}
};

enum class ScalarSubqueryRhsKind : uint8_t {
    NONE = 0,
    // LOGICAL_PROJECTION(CASE WHEN count_star > 1 THEN error(...) ELSE first(...) END)
    //   -> LOGICAL_AGGREGATE(groups.empty(), first(...), count_star())
    FIRST_WITH_ERROR_GUARD = 1,
    // [LOGICAL_PROJECTION*] -> LOGICAL_AGGREGATE(groups.empty()) (guaranteed 1-row scalar agg)
    UNGROUPED_SCALAR_AGGREGATE = 2,
};

struct ScalarSubqueryErrorGuardDesc {
    bool matched;
    const LogicalProjection *guard_projection;
    const LogicalAggregate *scalar_aggregate;
    idx_t first_agg_expr_idx;
    idx_t count_agg_expr_idx;
    idx_t guard_output_expr_idx;
    ColumnBinding output_binding;
    LogicalType value_type;
    std::string error_message;

    ScalarSubqueryErrorGuardDesc()
        : matched(false),
          guard_projection(nullptr),
          scalar_aggregate(nullptr),
          first_agg_expr_idx(0),
          count_agg_expr_idx(0),
          guard_output_expr_idx(0),
          output_binding(0, 0),
          value_type(LogicalType::INVALID) {}
};

struct ScalarSubqueryJoinRhsDesc {
    bool matched;
    ScalarSubqueryRhsKind kind;
    uint32_t scalar_child_idx;
    uint32_t probe_child_idx;
    const LogicalOperator *scalar_subtree_root;
    const LogicalAggregate *scalar_aggregate;
    ScalarSubqueryErrorGuardDesc error_guard;
    uint32_t outer_projection_count;
    std::vector<const LogicalProjection *> outer_projections;

    ScalarSubqueryJoinRhsDesc()
        : matched(false),
          kind(ScalarSubqueryRhsKind::NONE),
          scalar_child_idx(1),
          probe_child_idx(0),
          scalar_subtree_root(nullptr),
          scalar_aggregate(nullptr),
          outer_projection_count(0) {}
};

struct TwoStageGpuAggDesc {
    bool matched;
    bool has_compressed_materialization_wrapper;
    bool has_integral_compress_wrapper;
    bool has_integral_decompress_wrapper;
    bool has_string_compress_wrapper;
    const LogicalAggregate *outer_aggregate;
    const LogicalAggregate *inner_aggregate;
    std::vector<const LogicalProjection *> intermediate_projections;
    ExtendedAggregateLoweringDesc outer_agg_desc;
    ExtendedAggregateLoweringDesc inner_agg_desc;
    std::string fail_reason;

    TwoStageGpuAggDesc()
        : matched(false),
          has_compressed_materialization_wrapper(false),
          has_integral_compress_wrapper(false),
          has_integral_decompress_wrapper(false),
          has_string_compress_wrapper(false),
          outer_aggregate(nullptr),
          inner_aggregate(nullptr) {}
};

// Extended aggregate admission, scalar quantile parameter extraction, per-aggregate FILTER
// lowering, and GROUPING SETS / ROLLUP / CUBE / GROUPING(...) analysis.
bool TryExtractScalarQuantileParams(const BoundAggregateExpression &agg_expr,
                                    double &out_q, bool &out_desc,
                                    std::string &fail_reason_out);
bool TryClassifyExtendedAggregate(const BoundAggregateExpression &agg_expr,
                                  ExtendedAggItemDesc &out_item,
                                  bool allow_validated_recursive_filter = false);
bool IsExtendedAggregateFunctionSupported(const BoundAggregateExpression &agg_expr,
                                          std::string &fail_reason_out);
int64_t ComputeGroupingFunctionValue(const GroupingSet &grouping_set,
                                     const unsafe_vector<idx_t> &grouping_func_args);
bool LowerExtendedAggregateOperator(const LogicalAggregate &agg,
                                    ExtendedAggregateLoweringDesc &out_desc);

// Post-optimizer scalar-subquery RHS recognition (error-guarded first+count_star and
// ungrouped 1-row scalar aggregate subtrees under comparison/cross/any joins).
bool MatchScalarSubqueryErrorGuard(const LogicalOperator &op,
                                   ScalarSubqueryErrorGuardDesc &out_desc);
bool MatchScalarSubqueryJoinRhs(const LogicalOperator &join_op,
                                ScalarSubqueryJoinRhsDesc &out_desc);

// Two-stage GPU aggregation handoff across DuckDB CompressedMaterialization wrappers
// (`__internal_compress_integral_*` / `__internal_decompress_integral_*`).
bool IsCompressedMaterializationFunctionName(const std::string &raw_name);
bool IsCompressedMaterializationProjection(const LogicalProjection &proj,
                                           bool *out_has_integral_compress = nullptr,
                                           bool *out_has_integral_decompress = nullptr,
                                           bool *out_has_string_compress = nullptr);
bool MatchTwoStageGpuAggregate(const LogicalOperator &op,
                               TwoStageGpuAggDesc &out_desc);

} // namespace tenzza
} // namespace duckdb
