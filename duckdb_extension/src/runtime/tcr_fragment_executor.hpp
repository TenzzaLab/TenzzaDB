// SPDX-License-Identifier: Apache-2.0
// Zero-LibTorch GPU relational fragment executor over libtqex_rocm_fast.so.
// Lowers DuckDB post-optimizer LogicalOperator trees into self-contained TcrExecNode
// trees and executes Scan/Filter/Project/Expr(E1..E4)/String(S1..S5)/Agg(A0..A8)/
// Join(J1..J6)/Sort(SortV2)/Window(TcrWindow)/SetOps(TcrSetOps)/DelimJoin/CTE/Limit/
// Distinct/Parquet/Vortex purely on GPU VRAM without ever loading libtqex_libtorch.so.
// Strict -std=c++11.
#pragma once

#include "runtime/direct_storage_gpu_scan.hpp"
#include "storage/compressed_storage_source.hpp"
#include "tqex_tcr_primitives_c_api.h"

#include "duckdb/common/enums/join_type.hpp"
#include "duckdb/common/enums/logical_operator_type.hpp"
#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/common/unique_ptr.hpp"
#include "duckdb/common/vector.hpp"
#include "duckdb/function/table_function.hpp"
#include "duckdb/planner/bound_query_node.hpp"
#include "duckdb/planner/column_binding.hpp"
#include "duckdb/planner/expression.hpp"
#include "duckdb/planner/joinside.hpp"
#include "duckdb/planner/logical_operator.hpp"
#include "duckdb/planner/operator/logical_limit.hpp"
#include "duckdb/planner/table_filter.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace duckdb {

class ClientContext;
class ExecutionContext;

namespace tqex {

class TqexClientContextState;

enum class TcrExecNodeKind : uint8_t {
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
};

struct TcrExecOrderSpec {
    OrderType type;
    OrderByNullType null_order;
    unique_ptr<Expression> expression;

    TcrExecOrderSpec()
        : type(OrderType::ASCENDING), null_order(OrderByNullType::NULLS_LAST) {}
};

struct TcrExecJoinCondSpec {
    ExpressionType comparison;
    unique_ptr<Expression> left;
    unique_ptr<Expression> right;

    TcrExecJoinCondSpec() : comparison(ExpressionType::COMPARE_EQUAL) {}
};

// Self-contained executable relational node cloned from DuckDB's post-optimizer LogicalOperator.
struct TcrExecNode {
    TcrExecNodeKind kind;
    LogicalOperatorType original_type;
    idx_t table_index;
    idx_t group_index;
    idx_t aggregate_index;
    idx_t groupings_index;
    idx_t window_index;
    idx_t cte_index;
    vector<ColumnBinding> output_bindings;
    vector<LogicalType> output_types;
    vector<shared_ptr<TcrExecNode>> children;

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

    // JOIN / DELIM_JOIN payload
    JoinType join_type;
    vector<TcrExecJoinCondSpec> join_conditions;
    unique_ptr<Expression> join_predicate;
    vector<unique_ptr<Expression>> duplicate_eliminated_columns;
    bool delim_flipped;
    vector<idx_t> left_projection_map;
    vector<idx_t> right_projection_map;
    idx_t mark_index;
    vector<LogicalType> delim_chunk_types;

    // ORDER_BY / TOP_N / LIMIT payload
    vector<TcrExecOrderSpec> orders;
    int64_t limit_val;
    int64_t offset_val;
    bool has_limit;
    bool has_offset;

    // SET_OP payload
    bool setop_all;

    // Optimizer cardinality estimate (used to size grouped-agg hash tables without retries)
    uint64_t estimated_cardinality;
    bool has_estimated_cardinality;

    TcrExecNode()
        : kind(TcrExecNodeKind::EMPTY_RESULT),
          original_type(LogicalOperatorType::LOGICAL_EMPTY_RESULT),
          table_index(0),
          group_index(0),
          aggregate_index(0),
          groupings_index(0),
          window_index(0),
          cte_index(0),
          join_type(JoinType::INNER),
          delim_flipped(false),
          mark_index(0),
          limit_val(-1),
          offset_val(0),
          has_limit(false),
          has_offset(false),
          setop_all(false),
          estimated_cardinality(0ULL),
          has_estimated_cardinality(false) {}
};

struct TcrExecutionStats {
    std::string primary_variant;
    std::string primary_operator_family;
    std::vector<std::string> executed_variants;
    uint64_t gpu_kernel_launches;
    bool executed_on_gpu;
    StorageBackendKind storage_backend;

    TcrExecutionStats()
        : gpu_kernel_launches(0),
          executed_on_gpu(false),
          storage_backend(StorageBackendKind::DUCKDB) {}
};

// Returns true iff `root` can be lowered cleanly to an executable zero-LibTorch GPU TcrExecNode.
bool CanLowerLogicalPlanToTcrExec(ClientContext &context, const LogicalOperator &root,
                                  std::string &fail_reason);

// Lowers a DuckDB post-optimizer LogicalOperator tree into a self-contained TcrExecNode tree.
// Returns nullptr and sets `fail_reason` on unsupported operators, non-binary collations, etc.
shared_ptr<TcrExecNode> LowerLogicalPlanToTcrExecTree(ClientContext &context,
                                                      const LogicalOperator &root,
                                                      std::string &fail_reason);

// Returns true iff `forced_variant` is genuinely executed by TcrFragmentExecutor on `root`.
// Used for plan-time fail-closed validation so `auto` mode falls back cleanly and strict
// modes reject ineligible forced variants before execution.
bool IsForcedVariantEligibleForTcrTree(const TcrExecNode &root,
                                       const std::string &forced_variant);

// Executes a lowered TcrExecNode tree end-to-end on GPU VRAM using ONLY libtqex_rocm_fast.so.
// Honors `forced_variant` honestly (actually dispatches that GPU variant hint and throws
// NotImplementedException if the forced variant was ineligible or could not execute).
void ExecuteTcrExecTreeOnGpu(ExecutionContext &exec_ctx, const TcrExecNode &root,
                             const std::string &forced_variant, int32_t device_id,
                             ColumnDataCollection &out_collection, TcrExecutionStats &stats_out,
                             TqexClientContextState *hook_state);

} // namespace tqex
} // namespace duckdb
