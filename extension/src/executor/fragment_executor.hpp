// SPDX-License-Identifier: Apache-2.0
// Native GPU relational fragment executor over libtenzza_engine.so.
// Lowers DuckDB post-optimizer LogicalOperator trees into self-contained ExecNode
// trees and executes Scan/Filter/Project/Expr(E1..E4)/String(S1..S5)/Agg(A0..A8)/
// Join(J1..J6)/Sort(SortV2)/Window(NativeWindow)/SetOps(NativeSetOps)/DelimJoin/CTE/Limit/
// Distinct/Parquet/Vortex purely on GPU VRAM without ever loading libtenzza_engine.so.
// Strict -std=c++11.
#pragma once

#include "planner/fragment_tpch_ops.hpp"
#include "executor/direct_storage_gpu_scan.hpp"
#include "storage/compressed_storage_source.hpp"
#include "tenzza_agg_api.h"
#include "tenzza_primitives_api.h"
#include "tenzza_window_api.h"
#include "tenzza_setop_api.h"

#include "duckdb/common/enums/join_type.hpp"
#include "duckdb/common/enums/logical_operator_type.hpp"
#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/common/unique_ptr.hpp"
#include "duckdb/common/vector.hpp"
#include "duckdb/function/table_function.hpp"
#include "duckdb/parser/group_by_node.hpp"
#include "duckdb/planner/bound_query_node.hpp"
#include "duckdb/planner/column_binding.hpp"
#include "duckdb/planner/expression.hpp"
#include "duckdb/planner/joinside.hpp"
#include "duckdb/planner/logical_operator.hpp"
#include "duckdb/planner/operator/logical_limit.hpp"
#include "duckdb/planner/table_filter.hpp"

#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace duckdb {

class ClientContext;
class ExecutionContext;

namespace tenzza {

class TenzzaClientContextState;

enum class ExecNodeKind : uint8_t {
    SEQ_SCAN = 0,
    DIRECT_STORAGE_SCAN = 1,
    CHUNK_GET = 2,
    DUMMY_SCAN = 3,
    EMPTY_RESULT = 4,
    FILTER = 5,
    PROJECTION = 6,
    AGGREGATE = 7,
    COMPARISON_JOIN = 8,
    ANY_JOIN = 9,
    CROSS_PRODUCT = 10,
    DELIM_JOIN = 11,
    DELIM_GET = 12,
    MATERIALIZED_CTE = 13,
    CTE_REF = 14,
    ORDER_BY = 15,
    TOP_N = 16,
    LIMIT = 17,
    DISTINCT = 18,
    WINDOW = 19,
    SET_OP = 20,
    EXPRESSION_GET = 21,
    ASOF_JOIN = 22,
};

struct ExecOrderSpec {
    OrderType type;
    OrderByNullType null_order;
    unique_ptr<Expression> expression;

    ExecOrderSpec()
        : type(OrderType::ASCENDING), null_order(OrderByNullType::NULLS_LAST) {}
};

struct ExecJoinCondSpec {
    ExpressionType comparison;
    unique_ptr<Expression> left;
    unique_ptr<Expression> right;

    ExecJoinCondSpec() : comparison(ExpressionType::COMPARE_EQUAL) {}
};

// Per-aggregate extended metadata lowered from BoundAggregateExpression (ops 0..22).
struct ExecExtendedAggSpec {
    TenzzaAggOpKind agg_op;
    bool is_extended_op;
    bool is_distinct;
    bool is_first_any_value;
    bool has_filter;
    bool has_order_arg;
    bool is_quantile;
    bool order_col_is_non_binary_collation;
    uint32_t order_col_idx;
    double quantile_q;
    bool quantile_desc;
    bool is_m4_general_agg;
    bool string_agg_sep_is_null;
    bool preserve_null_elements;
    bool multi_quantile_desc;
    std::string string_agg_sep;
    std::vector<double> multi_quantiles;
    TenzzaAggExtSpec ext_spec;

    ExecExtendedAggSpec()
        : agg_op(TENZZA_AGG_OP_COUNT_STAR),
          is_extended_op(false),
          is_distinct(false),
          is_first_any_value(false),
          has_filter(false),
          has_order_arg(false),
          is_quantile(false),
          order_col_is_non_binary_collation(false),
          order_col_idx(std::numeric_limits<uint32_t>::max()),
          quantile_q(0.5),
          quantile_desc(false),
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

// Self-contained executable relational node cloned from DuckDB's post-optimizer LogicalOperator.
// Unified GPU pipeline fusion boundary decision stamped by GpuFusionBoundaryPlanner.
enum class GpuFusionBoundaryKind : uint8_t {
    FUSION_NONE = 0,
    FUSION_LEAN_AOT = 1,
    FUSION_JOIN_PROBE_EXPR_AGG = 2,
    FUSION_WHOLE_STAGE_E5_JIT = 3,
    FUSION_SCAN_EXPR_TOPN = 4
};

struct ExecNode {
    ExecNodeKind kind;
    LogicalOperatorType original_type;
    idx_t table_index;
    idx_t group_index;
    idx_t aggregate_index;
    idx_t groupings_index;
    idx_t window_index;
    idx_t cte_index;
    vector<ColumnBinding> output_bindings;
    vector<LogicalType> output_types;
    vector<shared_ptr<ExecNode>> children;

    // SEQ_SCAN payload
    TableFunction table_function;
    unique_ptr<FunctionData> bind_data;
    vector<ColumnIndex> column_ids;
    vector<idx_t> projection_ids;
    vector<LogicalType> scan_returned_types;
    unique_ptr<TableFilterSet> table_filters;

    // DIRECT_STORAGE_SCAN payload (Parquet / Vortex via gpu_codec.hip)
    DirectStorageScanSpec direct_storage;

    // CHUNK_GET / EXPRESSION_GET payload
    shared_ptr<ColumnDataCollection> inline_collection;
    vector<vector<unique_ptr<Expression>>> expression_rows;

    // FILTER / PROJECTION / AGGREGATE / WINDOW / DISTINCT expressions
    vector<unique_ptr<Expression>> expressions;
    vector<unique_ptr<Expression>> groups;
    vector<idx_t> projection_map;

    // Extended AGGREGATE / GROUPING SETS / ROLLUP / CUBE / GROUPING(...) payload
    vector<GroupingSet> grouping_sets;
    vector<unsafe_vector<idx_t>> grouping_functions;
    bool has_extended_aggs;
    bool has_agg_filters;
    bool has_grouping_sets;
    std::vector<ExecExtendedAggSpec> extended_agg_specs;

    // WINDOW bounded frame & FILTER QUALIFY Top-K payload
    WindowLoweringDesc window_lowering;
    bool has_qualify_topk;
    idx_t qualify_window_expr_idx;
    idx_t qualify_filter_expr_idx;
    TenzzaWindowFunc qualify_func_kind;
    int64_t qualify_k;
    bool qualify_strict_lt;

    // F13 scalar-subquery & two-stage GPU aggregation metadata
    bool is_scalar_subquery_error_guard;
    idx_t scalar_guard_first_agg_idx;
    idx_t scalar_guard_count_agg_idx;
    idx_t scalar_guard_output_expr_idx;
    std::string scalar_guard_error_message;
    bool has_scalar_subquery_rhs;
    uint32_t scalar_subquery_child_idx;
    bool is_two_stage_gpu_agg;
    bool two_stage_has_compressed_materialization;

    // JOIN / DELIM_JOIN payload
    JoinType join_type;
    vector<ExecJoinCondSpec> join_conditions;
    unique_ptr<Expression> join_predicate;
    vector<unique_ptr<Expression>> duplicate_eliminated_columns;
    bool delim_flipped;
    vector<idx_t> left_projection_map;
    vector<idx_t> right_projection_map;
    idx_t mark_index;
    vector<LogicalType> delim_chunk_types;

    // ORDER_BY / TOP_N / LIMIT payload
    vector<ExecOrderSpec> orders;
    int64_t limit_val;
    int64_t offset_val;
    bool has_limit;
    bool has_offset;

    // SET_OP payload
    bool setop_all;

    // Optimizer cardinality estimate (used to size grouped-agg hash tables without retries)
    uint64_t estimated_cardinality;
    bool has_estimated_cardinality;

    // M3 GpuPostOptimizer / GpuCostModel / DagCteCache metadata hints (zero-cost defaults)
    uint64_t opt_dag_cte_key;
    uint64_t opt_estimated_vram_bytes;
    bool opt_prefer_zeromat_star;
    bool opt_prefer_sip_pushdown;
    uint32_t opt_pipeline_stage_id;
    GpuFusionBoundaryKind opt_fusion_boundary;
    bool opt_is_pipeline_breaker;
    uint64_t opt_dict_output_mask;

    ExecNode()
        : kind(ExecNodeKind::EMPTY_RESULT),
          original_type(LogicalOperatorType::LOGICAL_EMPTY_RESULT),
          table_index(0),
          group_index(0),
          aggregate_index(0),
          groupings_index(0),
          window_index(0),
          cte_index(0),
          has_extended_aggs(false),
          has_agg_filters(false),
          has_grouping_sets(false),
          has_qualify_topk(false),
          qualify_window_expr_idx(0),
          qualify_filter_expr_idx(0),
          qualify_func_kind(TENZZA_WIN_ROW_NUMBER),
          qualify_k(0),
          qualify_strict_lt(false),
          is_scalar_subquery_error_guard(false),
          scalar_guard_first_agg_idx(0),
          scalar_guard_count_agg_idx(0),
          scalar_guard_output_expr_idx(0),
          has_scalar_subquery_rhs(false),
          scalar_subquery_child_idx(1u),
          is_two_stage_gpu_agg(false),
          two_stage_has_compressed_materialization(false),
          join_type(JoinType::INNER),
          delim_flipped(false),
          mark_index(0),
          limit_val(-1),
          offset_val(0),
          has_limit(false),
          has_offset(false),
          setop_all(false),
          estimated_cardinality(0ULL),
          has_estimated_cardinality(false),
          opt_dag_cte_key(0ULL),
          opt_estimated_vram_bytes(0ULL),
          opt_prefer_zeromat_star(false),
          opt_prefer_sip_pushdown(false),
          opt_pipeline_stage_id(0u),
          opt_fusion_boundary(GpuFusionBoundaryKind::FUSION_NONE),
          opt_is_pipeline_breaker(false),
          opt_dict_output_mask(0ULL) {}
};

struct ExecutionStats {
    std::string primary_variant;
    std::string primary_operator_family;
    std::vector<std::string> executed_variants;
    uint64_t gpu_kernel_launches;
    // Rows processed by host operators, distinct from source decoding and
    // final result transfer. A query can invoke more than one such operator.
    uint64_t host_scalar_rows = 0;
    uint64_t host_projection_rows = 0;
    uint64_t host_sort_rows = 0;
    bool executed_on_gpu;
    StorageBackendKind storage_backend;
    uint64_t peak_scratch_bytes;
    uint64_t spill_bytes;
    std::string profile_json;
    std::string profile_text;
    std::string profile_compact_tree;

    ExecutionStats()
        : gpu_kernel_launches(0),
          executed_on_gpu(false),
          storage_backend(StorageBackendKind::DUCKDB),
          peak_scratch_bytes(0ULL),
          spill_bytes(0ULL) {}
};

// Returns true iff `root` can be lowered cleanly to an executable native GPU ExecNode.
bool CanLowerLogicalPlanToExec(ClientContext &context, const LogicalOperator &root,
                                  std::string &fail_reason);

// Lowers a DuckDB post-optimizer LogicalOperator tree into a self-contained ExecNode tree.
// Returns nullptr and sets `fail_reason` on unsupported operators, non-binary collations, etc.
shared_ptr<ExecNode> LowerLogicalPlanToExecTree(ClientContext &context,
                                                      const LogicalOperator &root,
                                                      std::string &fail_reason);

// Returns true iff `forced_variant` is genuinely executed by FragmentExecutor on `root`.
// Used for plan-time fail-closed validation so `auto` mode falls back cleanly and strict
// modes reject ineligible forced variants before execution.
bool IsForcedVariantEligibleForExecTree(const ExecNode &root,
                                       const std::string &forced_variant);

// Executes a lowered ExecNode tree end-to-end on GPU VRAM using ONLY libtenzza_engine.so.
// Honors `forced_variant` honestly (actually dispatches that GPU variant hint and throws
// NotImplementedException if the forced variant was ineligible or could not execute).
void ExecuteExecTreeOnGpu(ExecutionContext &exec_ctx, const ExecNode &root,
                             const std::string &forced_variant, int32_t device_id,
                             ColumnDataCollection &out_collection, ExecutionStats &stats_out,
                             TenzzaClientContextState *hook_state);

} // namespace tenzza
} // namespace duckdb
