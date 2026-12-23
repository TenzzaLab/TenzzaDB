// SPDX-License-Identifier: Apache-2.0
// Unified GPU Pipeline Fusion Boundary Planner & Cross-Operator Dict Demand Pass.
// Hardware-parameterized strictly via GpuHardwareCostProfile; zero table/column hardcoding.
// Strict -std=c++11.

#include "planner/gpu_fusion_boundary_planner.hpp"
#include "planner/func_alias_canonical.hpp"

#include "executor/dag_cte_cache.hpp"
#include "executor/fragment_executor.hpp"
#include "planner/column_type.hpp"
#include "planner/expr_program_lowerer.hpp"
#include "storage/tzdb_store.hpp"
#include "storage/tzdb_table_function.hpp"
#include "tenzza_agg_api.h"
#include "tenzza_sort_api.h"

#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/string_type.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_between_expression.hpp"
#include "duckdb/planner/expression/bound_case_expression.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace duckdb {
namespace tenzza {

namespace {

static const uint64_t kE5JitMinEstimatedRows = 4096ULL;
static const uint32_t kMaxStarJoinDepth = 8u;
static const int kMaxTreeWalkDepth = 128;

// ============================================================================
// Shared AST / Cardinality / Join-Direction Helpers
// ============================================================================

bool IsBinaryVarcharType(const LogicalType &lt) {
    return lt.id() == LogicalTypeId::VARCHAR && StringType::GetCollation(lt).empty();
}

uint64_t BinaryVarcharOutputMask(const ExecNode &node) {
    uint64_t mask = 0ULL;
    const size_t limit = std::min<size_t>(64u, node.output_types.size());
    for (size_t i = 0u; i < limit; ++i) {
        if (IsBinaryVarcharType(node.output_types[i])) {
            mask |= (1ULL << i);
        }
    }
    return mask;
}

bool IsCachedCteProducerNode(const ExecNode &node, const DagCtePlanSummary &dag_summary) {
    if (node.opt_dag_cte_key != 0ULL) {
        return true;
    }
    std::unordered_map<const ExecNode *, DagSubtreeBinding>::const_iterator it =
        dag_summary.bindings.find(&node);
    if (it != dag_summary.bindings.end() && !it->second.is_rollup_consumer &&
        it->second.group_key != 0ULL) {
        return true;
    }
    return false;
}

bool IsHardPipelineBreakerKind(ExecNodeKind kind) {
    switch (kind) {
    case ExecNodeKind::AGGREGATE:
    case ExecNodeKind::ORDER_BY:
    case ExecNodeKind::TOP_N:
    case ExecNodeKind::WINDOW:
    case ExecNodeKind::DISTINCT:
    case ExecNodeKind::SET_OP:
    case ExecNodeKind::MATERIALIZED_CTE:
        return true;
    default:
        return false;
    }
}

bool IsHardPipelineBreaker(const ExecNode &node, const DagCtePlanSummary &dag_summary) {
    return IsHardPipelineBreakerKind(node.kind) || IsCachedCteProducerNode(node, dag_summary);
}

bool IsAsymmetricJoinKind(ExecNodeKind kind) {
    switch (kind) {
    case ExecNodeKind::COMPARISON_JOIN:
    case ExecNodeKind::ANY_JOIN:
    case ExecNodeKind::CROSS_PRODUCT:
    case ExecNodeKind::DELIM_JOIN:
    case ExecNodeKind::ASOF_JOIN:
        return true;
    default:
        return false;
    }
}

bool IsStarEquiJoinCandidate(const ExecNode &node) {
    if (node.kind != ExecNodeKind::COMPARISON_JOIN || node.children.size() != 2u ||
        !node.children[0] || !node.children[1] || node.join_conditions.empty() ||
        node.join_predicate != nullptr) {
        return false;
    }
    for (size_t i = 0u; i < node.join_conditions.size(); ++i) {
        const ExpressionType cmp = node.join_conditions[i].comparison;
        if (cmp != ExpressionType::COMPARE_EQUAL &&
            cmp != ExpressionType::COMPARE_NOT_DISTINCT_FROM) {
            return false;
        }
    }
    switch (node.join_type) {
    case JoinType::INNER:
    case JoinType::SEMI:
    case JoinType::RIGHT_SEMI:
    case JoinType::ANTI:
    case JoinType::RIGHT_ANTI:
    case JoinType::LEFT:
    case JoinType::RIGHT:
    case JoinType::MARK:
        return true;
    default:
        return false;
    }
}

uint64_t QuickNodeRows(const ExecNode &node, int depth) {
    if (depth > 32) {
        return 65536ULL;
    }
    if (node.kind == ExecNodeKind::EMPTY_RESULT) {
        return 0ULL;
    }
    if (node.kind == ExecNodeKind::DUMMY_SCAN) {
        return 1ULL;
    }
    if (node.kind == ExecNodeKind::CHUNK_GET) {
        return node.inline_collection ? static_cast<uint64_t>(node.inline_collection->Count())
                                      : 1ULL;
    }
    if (node.kind == ExecNodeKind::EXPRESSION_GET) {
        return static_cast<uint64_t>(node.expression_rows.size());
    }
    if (node.has_estimated_cardinality && node.estimated_cardinality > 0ULL) {
        return node.estimated_cardinality;
    }
    if (node.kind == ExecNodeKind::SEQ_SCAN && node.bind_data) {
        std::shared_ptr<TzdbTableHandle> tz = GetTzdbHandleFromBindData(node.bind_data.get());
        if (tz) {
            return tz->total_rows();
        }
    }
    if (node.kind == ExecNodeKind::AGGREGATE && node.groups.empty() && !node.has_grouping_sets) {
        return 1ULL;
    }
    if (!node.children.empty() && node.children[0]) {
        return QuickNodeRows(*node.children[0], depth + 1);
    }
    return 65536ULL;
}

void DetermineJoinBuildProbeSides(const ExecNode &join_node,
                                  size_t &build_idx_out,
                                  size_t &probe_idx_out) {
    build_idx_out = 1u;
    probe_idx_out = 0u;
    if (join_node.children.size() < 2u || !join_node.children[0] || !join_node.children[1]) {
        return;
    }
    if (join_node.kind == ExecNodeKind::DELIM_JOIN) {
        // Correlated consumer child executes against delim_stack and builds its output side.
        build_idx_out = join_node.delim_flipped ? 0u : 1u;
        probe_idx_out = join_node.delim_flipped ? 1u : 0u;
        return;
    }
    if (join_node.join_type == JoinType::RIGHT || join_node.join_type == JoinType::RIGHT_SEMI ||
        join_node.join_type == JoinType::RIGHT_ANTI) {
        build_idx_out = 0u;
        probe_idx_out = 1u;
        return;
    }
    if (join_node.join_type == JoinType::LEFT || join_node.join_type == JoinType::SEMI ||
        join_node.join_type == JoinType::ANTI || join_node.join_type == JoinType::MARK ||
        join_node.join_type == JoinType::OUTER) {
        build_idx_out = 1u;
        probe_idx_out = 0u;
        return;
    }
    // INNER / CROSS_PRODUCT / ASOF_JOIN: keep star probe spine intact when one side is a star join,
    // otherwise place the smaller side on build.
    if (join_node.kind == ExecNodeKind::COMPARISON_JOIN &&
        join_node.join_type == JoinType::INNER) {
        const bool lhs_star = IsStarEquiJoinCandidate(*join_node.children[0]);
        const bool rhs_star = IsStarEquiJoinCandidate(*join_node.children[1]);
        if (rhs_star && !lhs_star) {
            build_idx_out = 0u;
            probe_idx_out = 1u;
            return;
        }
        if (lhs_star && !rhs_star) {
            build_idx_out = 1u;
            probe_idx_out = 0u;
            return;
        }
    }
    const uint64_t l_rows = QuickNodeRows(*join_node.children[0], 0);
    const uint64_t r_rows = QuickNodeRows(*join_node.children[1], 0);
    if (l_rows < r_rows) {
        build_idx_out = 0u;
        probe_idx_out = 1u;
    } else {
        build_idx_out = 1u;
        probe_idx_out = 0u;
    }
}

// ============================================================================
// Pass 1: Explicit Stage Slicing Across All GPU Pipeline Breakers
// ============================================================================

void SlicePipelineStagesRecursive(ExecNode &node,
                                  uint32_t stage_id,
                                  bool force_stage_breaker,
                                  uint32_t &next_stage_id,
                                  const DagCtePlanSummary &dag_summary,
                                  int depth) {
    if (depth > kMaxTreeWalkDepth) {
        return;
    }
    node.opt_pipeline_stage_id = stage_id;
    const bool hard_breaker = IsHardPipelineBreaker(node, dag_summary);
    node.opt_is_pipeline_breaker = hard_breaker || force_stage_breaker;

    if (IsAsymmetricJoinKind(node.kind) && node.children.size() == 2u && node.children[0] &&
        node.children[1]) {
        size_t build_idx = 1u;
        size_t probe_idx = 0u;
        DetermineJoinBuildProbeSides(node, build_idx, probe_idx);

        // Build child always terminates its own producer stage.
        const uint32_t build_stage_id = next_stage_id++;
        SlicePipelineStagesRecursive(*node.children[build_idx], build_stage_id, true, next_stage_id,
                                     dag_summary, depth + 1);

        // Probe child stays fused in the consumer stage unless it is itself a hard breaker.
        ExecNode &probe_child = *node.children[probe_idx];
        const bool probe_hard_break = IsHardPipelineBreaker(probe_child, dag_summary);
        const uint32_t probe_stage_id = probe_hard_break ? (next_stage_id++) : stage_id;
        SlicePipelineStagesRecursive(probe_child, probe_stage_id, false, next_stage_id, dag_summary,
                                     depth + 1);
        return;
    }

    if (node.kind == ExecNodeKind::MATERIALIZED_CTE) {
        for (size_t c = 0u; c < node.children.size(); ++c) {
            if (!node.children[c]) {
                continue;
            }
            const uint32_t child_stage = next_stage_id++;
            SlicePipelineStagesRecursive(*node.children[c], child_stage, c == 0u, next_stage_id,
                                         dag_summary, depth + 1);
        }
        return;
    }

    if (node.kind == ExecNodeKind::SET_OP) {
        for (size_t c = 0u; c < node.children.size(); ++c) {
            if (!node.children[c]) {
                continue;
            }
            const uint32_t child_stage = next_stage_id++;
            SlicePipelineStagesRecursive(*node.children[c], child_stage, false, next_stage_id,
                                         dag_summary, depth + 1);
        }
        return;
    }

    for (size_t c = 0u; c < node.children.size(); ++c) {
        if (!node.children[c]) {
            continue;
        }
        ExecNode &child = *node.children[c];
        const bool child_hard_break = IsHardPipelineBreaker(child, dag_summary);
        const uint32_t child_stage = child_hard_break ? (next_stage_id++) : stage_id;
        SlicePipelineStagesRecursive(child, child_stage, false, next_stage_id, dag_summary,
                                     depth + 1);
    }
}

// ============================================================================
// Pass 2: Centralized Top-Down Stage Fusion Classification
// ============================================================================

void ResetFusionAndDictHintsRecursive(ExecNode &node, int depth) {
    if (depth > kMaxTreeWalkDepth) {
        return;
    }
    node.opt_fusion_boundary = GpuFusionBoundaryKind::FUSION_NONE;
    node.opt_dict_output_mask = 0ULL;
    for (size_t c = 0u; c < node.children.size(); ++c) {
        if (node.children[c]) {
            ResetFusionAndDictHintsRecursive(*node.children[c], depth + 1);
        }
    }
}

void StampStageFusionBoundary(ExecNode &node,
                              uint32_t stage_id,
                              GpuFusionBoundaryKind kind,
                              bool stamp_zeromat_star,
                              int depth) {
    if (depth > kMaxTreeWalkDepth || node.opt_pipeline_stage_id != stage_id) {
        return;
    }
    node.opt_fusion_boundary = kind;
    if (stamp_zeromat_star) {
        node.opt_prefer_zeromat_star = true;
    }
    for (size_t c = 0u; c < node.children.size(); ++c) {
        if (node.children[c] && node.children[c]->opt_pipeline_stage_id == stage_id) {
            StampStageFusionBoundary(*node.children[c], stage_id, kind, stamp_zeromat_star,
                                     depth + 1);
        }
    }
}

bool TryClassifyJoinProbeExprAggStage(ExecNode &sink,
                                      const GpuHardwareCostProfile &hw,
                                      std::vector<ExecNode *> &spine_nodes_out) {
    spine_nodes_out.clear();
    if (sink.kind != ExecNodeKind::AGGREGATE || sink.children.size() != 1u || !sink.children[0]) {
        return false;
    }
    if (sink.has_agg_filters || sink.has_grouping_sets || !sink.grouping_functions.empty() ||
        sink.grouping_sets.size() > 1u || sink.groups.size() > TENZZA_AGG_MAX_KEYS ||
        sink.expressions.size() > TENZZA_AGG_MAX_AGGS) {
        return false;
    }
    const uint32_t stage_id = sink.opt_pipeline_stage_id;
    spine_nodes_out.push_back(&sink);

    ExecNode *cur = sink.children[0].get();
    // Peel 0..2 PROJECTION nodes within the same stage.
    for (int hop = 0; hop < 2 && cur != nullptr && cur->opt_pipeline_stage_id == stage_id &&
                      cur->kind == ExecNodeKind::PROJECTION && cur->children.size() == 1u &&
                      cur->children[0] && !cur->is_scalar_subquery_error_guard;
         ++hop) {
        spine_nodes_out.push_back(cur);
        cur = cur->children[0].get();
    }

    // Optional post-join INNER FILTER within the same stage.
    bool saw_post_join_filter = false;
    if (cur != nullptr && cur->opt_pipeline_stage_id == stage_id &&
        cur->kind == ExecNodeKind::FILTER && cur->children.size() == 1u && cur->children[0] &&
        !cur->has_qualify_topk) {
        saw_post_join_filter = true;
        spine_nodes_out.push_back(cur);
        cur = cur->children[0].get();
    }

    if (cur == nullptr || cur->opt_pipeline_stage_id != stage_id || !IsStarEquiJoinCandidate(*cur)) {
        return false;
    }
    if (saw_post_join_filter && cur->join_type != JoinType::INNER) {
        return false;
    }

    uint32_t dim_joins = 0u;
    uint64_t total_build_rows = 0ULL;
    ExecNode *probe_leaf = nullptr;
    while (cur != nullptr && cur->opt_pipeline_stage_id == stage_id &&
           dim_joins < kMaxStarJoinDepth && IsStarEquiJoinCandidate(*cur)) {
        spine_nodes_out.push_back(cur);
        size_t build_idx = 1u;
        size_t probe_idx = 0u;
        DetermineJoinBuildProbeSides(*cur, build_idx, probe_idx);

        total_build_rows += QuickNodeRows(*cur->children[build_idx], 0);
        ++dim_joins;

        ExecNode *next = cur->children[probe_idx].get();
        probe_leaf = next;
        while (next != nullptr && next->opt_pipeline_stage_id == stage_id &&
               next->kind == ExecNodeKind::PROJECTION && next->children.size() == 1u &&
               next->children[0] && !next->is_scalar_subquery_error_guard) {
            spine_nodes_out.push_back(next);
            next = next->children[0].get();
        }
        cur = next;
    }

    if (dim_joins == 0u || probe_leaf == nullptr) {
        return false;
    }
    const uint64_t probe_rows = QuickNodeRows(*probe_leaf, 0);
    if (!EvaluateStarZeroMatBenefit(hw, probe_rows, total_build_rows, dim_joins)) {
        return false;
    }
    // Include remaining probe-spine nodes belonging to this stage (e.g. FILTER / SEQ_SCAN).
    ExecNode *tail = cur;
    int tail_hops = 0;
    while (tail != nullptr && tail->opt_pipeline_stage_id == stage_id && tail_hops < 16) {
        spine_nodes_out.push_back(tail);
        if (tail->children.size() == 1u && tail->children[0] &&
            tail->children[0]->opt_pipeline_stage_id == stage_id) {
            tail = tail->children[0].get();
        } else {
            break;
        }
        ++tail_hops;
    }
    return true;
}

bool IsOrderExprGpuLowerable(const Expression &expr) {
    if (expr.IsVolatile() || expr.HasSubquery()) {
        return false;
    }
    std::string bad_coll;
    if (ExprProgramLowerer::HasNonBinaryVarcharCollation(expr, bad_coll)) {
        return false;
    }
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF || cls == ExpressionClass::BOUND_REF ||
        cls == ExpressionClass::BOUND_CONSTANT) {
        return ResolveColumnType(expr.return_type).Supported();
    }
    ExprLoweringOptions opts;
    opts.site = ExprLoweringSite::PROJECTION;
    const LoweredExprProgram lowered = ExprProgramLowerer::LowerExpression(expr, opts);
    return lowered.ok;
}

bool TryClassifyScanExprTopNStage(const ExecNode &sink) {
    if (sink.kind != ExecNodeKind::TOP_N || !sink.has_limit || sink.limit_val < 0LL ||
        sink.orders.empty() || sink.orders.size() > TENZZA_SORT_MAX_KEYS ||
        sink.children.size() != 1u || !sink.children[0]) {
        return false;
    }
    for (size_t i = 0u; i < sink.orders.size(); ++i) {
        if (!sink.orders[i].expression || !IsOrderExprGpuLowerable(*sink.orders[i].expression)) {
            return false;
        }
    }

    const uint32_t stage_id = sink.opt_pipeline_stage_id;
    const ExecNode *cur = sink.children[0].get();
    for (int hop = 0; hop < 4 && cur != nullptr && cur->opt_pipeline_stage_id == stage_id &&
                      cur->kind == ExecNodeKind::PROJECTION && cur->children.size() == 1u &&
                      cur->children[0] && !cur->is_scalar_subquery_error_guard;
         ++hop) {
        cur = cur->children[0].get();
    }
    if (cur != nullptr && cur->opt_pipeline_stage_id == stage_id &&
        cur->kind == ExecNodeKind::FILTER && cur->children.size() == 1u && cur->children[0] &&
        !cur->has_qualify_topk) {
        cur = cur->children[0].get();
    }
    if (cur == nullptr || cur->opt_pipeline_stage_id != stage_id) {
        return false;
    }
    return cur->kind == ExecNodeKind::SEQ_SCAN || cur->kind == ExecNodeKind::DIRECT_STORAGE_SCAN;
}

bool IsNonVarcharScalarType(const LogicalType &lt) {
    if (lt.id() == LogicalTypeId::VARCHAR || lt.id() == LogicalTypeId::BLOB || lt.IsNested() ||
        lt.id() == LogicalTypeId::SQLNULL) {
        return false;
    }
    const ColumnTypeInfo info = ResolveColumnType(lt);
    return info.Supported() && !info.UsesKeyEncoding() && !info.IsNativeNested();
}

bool IsStringRegexJsonOrVectorFuncName(const std::string &raw_name) {
    const std::string lname = CanonicalizeDuckDbFuncName(raw_name);
    if (lname.rfind("regexp_", 0u) == 0u || lname.rfind("json_", 0u) == 0u ||
        lname.rfind("list_", 0u) == 0u || lname.rfind("array_", 0u) == 0u ||
        lname.rfind("struct_", 0u) == 0u || lname.rfind("map_", 0u) == 0u ||
        lname.rfind("str_", 0u) == 0u || lname.rfind("string_", 0u) == 0u ||
        lname.rfind("parse_", 0u) == 0u || lname.rfind("md5", 0u) == 0u) {
        return true;
    }
    return lname == "like_escape" || lname == "ilike_escape" || lname == "~~" || lname == "!~~" ||
           lname == "~~*" || lname == "!~~*" || lname == "~~~" || lname == "!~~~" ||
           lname == "glob" || lname == "similar_to" || lname == "not_similar_to" ||
           lname == "contains" || lname == "prefix" || lname == "suffix" ||
           lname == "concat" || lname == "concat_ws" || lname == "||" ||
           lname == "lower" || lname == "upper" ||
           lname == "trim" || lname == "ltrim" || lname == "rtrim" ||
           lname == "substring" || lname == "left" || lname == "right" ||
           lname == "replace" || lname == "split_part" || lname == "strpos" ||
           lname == "strlen" || lname == "length" || lname == "octet_length" ||
           lname == "length_grapheme" || lname == "left_grapheme" ||
           lname == "right_grapheme" || lname == "substring_grapheme" ||
           lname == "sha256" || lname == "hex" || lname == "to_hex" ||
           lname == "from_hex" || lname == "base64" || lname == "from_base64" ||
           lname == "bin" || lname == "url_encode" || lname == "url_decode" ||
           lname == "encode" || lname == "decode" || lname == "printf" ||
           lname == "format" || lname == "strip_accents" || lname == "strptime" ||
           lname == "try_strptime" || lname == "dayname" || lname == "monthname" ||
           lname == "__internal_decompress_string";
}

struct ScalarDagInspectResult {
    bool valid_non_varchar_dag;
    bool has_compute_op;

    ScalarDagInspectResult() : valid_non_varchar_dag(true), has_compute_op(false) {}
};

void InspectScalarNonVarcharDag(const Expression &expr,
                                ScalarDagInspectResult &res,
                                int depth) {
    if (!res.valid_non_varchar_dag || depth > 64) {
        res.valid_non_varchar_dag = false;
        return;
    }
    if (expr.IsVolatile() || expr.HasSubquery()) {
        res.valid_non_varchar_dag = false;
        return;
    }
    if (!IsNonVarcharScalarType(expr.return_type)) {
        res.valid_non_varchar_dag = false;
        return;
    }
    const ExpressionClass cls = expr.GetExpressionClass();
    switch (cls) {
    case ExpressionClass::BOUND_COLUMN_REF:
    case ExpressionClass::BOUND_REF:
    case ExpressionClass::BOUND_CONSTANT:
        return;
    case ExpressionClass::BOUND_CAST: {
        const BoundCastExpression &ce = expr.Cast<BoundCastExpression>();
        res.has_compute_op = true;
        if (!ce.child) {
            res.valid_non_varchar_dag = false;
            return;
        }
        InspectScalarNonVarcharDag(*ce.child, res, depth + 1);
        return;
    }
    case ExpressionClass::BOUND_COMPARISON: {
        const BoundComparisonExpression &cmp = expr.Cast<BoundComparisonExpression>();
        res.has_compute_op = true;
        if (!cmp.left || !cmp.right) {
            res.valid_non_varchar_dag = false;
            return;
        }
        InspectScalarNonVarcharDag(*cmp.left, res, depth + 1);
        InspectScalarNonVarcharDag(*cmp.right, res, depth + 1);
        return;
    }
    case ExpressionClass::BOUND_CONJUNCTION: {
        const BoundConjunctionExpression &conj = expr.Cast<BoundConjunctionExpression>();
        res.has_compute_op = true;
        for (size_t i = 0u; i < conj.children.size() && res.valid_non_varchar_dag; ++i) {
            if (!conj.children[i]) {
                res.valid_non_varchar_dag = false;
                return;
            }
            InspectScalarNonVarcharDag(*conj.children[i], res, depth + 1);
        }
        return;
    }
    case ExpressionClass::BOUND_OPERATOR: {
        const BoundOperatorExpression &op = expr.Cast<BoundOperatorExpression>();
        res.has_compute_op = true;
        for (size_t i = 0u; i < op.children.size() && res.valid_non_varchar_dag; ++i) {
            if (!op.children[i]) {
                res.valid_non_varchar_dag = false;
                return;
            }
            if ((op.GetExpressionType() == ExpressionType::COMPARE_IN ||
                 op.GetExpressionType() == ExpressionType::COMPARE_NOT_IN) &&
                i > 0u && op.children[i]->return_type.id() == LogicalTypeId::SQLNULL) {
                continue;
            }
            InspectScalarNonVarcharDag(*op.children[i], res, depth + 1);
        }
        return;
    }
    case ExpressionClass::BOUND_BETWEEN: {
        const BoundBetweenExpression &bt = expr.Cast<BoundBetweenExpression>();
        res.has_compute_op = true;
        if (!bt.input || !bt.lower || !bt.upper) {
            res.valid_non_varchar_dag = false;
            return;
        }
        InspectScalarNonVarcharDag(*bt.input, res, depth + 1);
        InspectScalarNonVarcharDag(*bt.lower, res, depth + 1);
        InspectScalarNonVarcharDag(*bt.upper, res, depth + 1);
        return;
    }
    case ExpressionClass::BOUND_CASE: {
        const BoundCaseExpression &cs = expr.Cast<BoundCaseExpression>();
        res.has_compute_op = true;
        for (size_t i = 0u; i < cs.case_checks.size() && res.valid_non_varchar_dag; ++i) {
            if (!cs.case_checks[i].when_expr || !cs.case_checks[i].then_expr) {
                res.valid_non_varchar_dag = false;
                return;
            }
            InspectScalarNonVarcharDag(*cs.case_checks[i].when_expr, res, depth + 1);
            InspectScalarNonVarcharDag(*cs.case_checks[i].then_expr, res, depth + 1);
        }
        if (cs.else_expr) {
            InspectScalarNonVarcharDag(*cs.else_expr, res, depth + 1);
        }
        return;
    }
    case ExpressionClass::BOUND_FUNCTION: {
        const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
        if (IsStringRegexJsonOrVectorFuncName(fn.function.name)) {
            res.valid_non_varchar_dag = false;
            return;
        }
        res.has_compute_op = true;
        const std::string lname = CanonicalizeDuckDbFuncName(fn.function.name);
        for (size_t i = 0u; i < fn.children.size() && res.valid_non_varchar_dag; ++i) {
            if (!fn.children[i]) {
                res.valid_non_varchar_dag = false;
                return;
            }
            // Allow constant unit string argument in temporal extract/date_trunc functions.
            if (i == 0u && fn.children[i]->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT &&
                fn.children[i]->return_type.id() == LogicalTypeId::VARCHAR &&
                (lname == "date_trunc" || lname == "datetrunc" || lname == "date_part" ||
                 lname == "datepart" || lname == "extract")) {
                continue;
            }
            InspectScalarNonVarcharDag(*fn.children[i], res, depth + 1);
        }
        return;
    }
    default:
        res.valid_non_varchar_dag = false;
        return;
    }
}

bool HasKnownTinyStageCardinality(const ExecNode &sink) {
    const uint32_t stage_id = sink.opt_pipeline_stage_id;
    const ExecNode *cur = &sink;
    int hops = 0;
    while (cur != nullptr && cur->opt_pipeline_stage_id == stage_id && hops < 32) {
        if (cur->kind == ExecNodeKind::EMPTY_RESULT || cur->kind == ExecNodeKind::DUMMY_SCAN) {
            return true;
        }
        if (cur->kind == ExecNodeKind::CHUNK_GET) {
            const uint64_t rows =
                cur->inline_collection ? static_cast<uint64_t>(cur->inline_collection->Count())
                                       : 0ULL;
            return rows < kE5JitMinEstimatedRows;
        }
        if (cur->kind == ExecNodeKind::EXPRESSION_GET) {
            return static_cast<uint64_t>(cur->expression_rows.size()) < kE5JitMinEstimatedRows;
        }
        if (cur->kind == ExecNodeKind::SEQ_SCAN || cur->kind == ExecNodeKind::DIRECT_STORAGE_SCAN) {
            if (cur->kind == ExecNodeKind::SEQ_SCAN && cur->bind_data) {
                std::shared_ptr<TzdbTableHandle> tz =
                    GetTzdbHandleFromBindData(cur->bind_data.get());
                if (tz) {
                    return tz->total_rows() < kE5JitMinEstimatedRows;
                }
            }
            if (cur->has_estimated_cardinality) {
                return cur->estimated_cardinality < kE5JitMinEstimatedRows;
            }
            return false;
        }
        if (cur->children.empty() || !cur->children[0]) {
            break;
        }
        if (cur->children[0]->opt_pipeline_stage_id != stage_id) {
            // Post-breaker stage: only treat as tiny if producer breaker explicitly reports < 4096.
            const ExecNode &prod = *cur->children[0];
            if (prod.kind == ExecNodeKind::EMPTY_RESULT || prod.kind == ExecNodeKind::DUMMY_SCAN) {
                return true;
            }
            if (prod.has_estimated_cardinality && prod.estimated_cardinality > 0ULL) {
                return prod.estimated_cardinality < kE5JitMinEstimatedRows;
            }
            // Unknown post-breaker cardinality -> eligible for whole-stage E5 JIT.
            return false;
        }
        cur = cur->children[0].get();
        ++hops;
    }
    return false;
}

struct StageE5InspectSummary {
    bool has_scan;
    bool has_non_varchar_filter;
    bool has_scalar_non_varchar_dag;
    size_t scan_col_count;

    StageE5InspectSummary()
        : has_scan(false),
          has_non_varchar_filter(false),
          has_scalar_non_varchar_dag(false),
          scan_col_count(0u) {}
};

bool TableFiltersContainNonVarchar(const TableFilterSet *filters,
                                   const vector<ColumnIndex> &col_ids,
                                   const vector<LogicalType> &returned_types) {
    if (!filters) {
        return false;
    }
    for (std::map<idx_t, unique_ptr<TableFilter>>::const_iterator it = filters->filters.begin();
         it != filters->filters.end(); ++it) {
        if (!it->second || it->first >= col_ids.size()) {
            continue;
        }
        const ColumnIndex &ci = col_ids[it->first];
        if (ci.IsVirtualColumn() || !ci.GetChildIndexes().empty()) {
            continue;
        }
        const idx_t phys = ci.GetPrimaryIndex();
        if (phys < returned_types.size() && IsNonVarcharScalarType(returned_types[phys])) {
            return true;
        }
    }
    return false;
}

void InspectStageExprsForE5(const ExecNode &node,
                            uint32_t stage_id,
                            StageE5InspectSummary &sum,
                            int depth) {
    if (depth > kMaxTreeWalkDepth || node.opt_pipeline_stage_id != stage_id) {
        return;
    }
    if (node.kind == ExecNodeKind::SEQ_SCAN || node.kind == ExecNodeKind::DIRECT_STORAGE_SCAN) {
        sum.has_scan = true;
        sum.scan_col_count = std::max<size_t>(sum.scan_col_count, node.output_types.size());
        if (node.kind == ExecNodeKind::SEQ_SCAN &&
            TableFiltersContainNonVarchar(node.table_filters.get(), node.column_ids,
                                          node.scan_returned_types)) {
            sum.has_non_varchar_filter = true;
        }
        if (node.kind == ExecNodeKind::DIRECT_STORAGE_SCAN &&
            TableFiltersContainNonVarchar(node.direct_storage.table_filters.get(),
                                          node.direct_storage.column_ids,
                                          node.direct_storage.returned_types)) {
            sum.has_non_varchar_filter = true;
        }
        for (size_t i = 0u; i < node.expressions.size(); ++i) {
            if (!node.expressions[i]) {
                continue;
            }
            ScalarDagInspectResult r;
            InspectScalarNonVarcharDag(*node.expressions[i], r, 0);
            if (r.valid_non_varchar_dag && r.has_compute_op) {
                sum.has_non_varchar_filter = true;
                sum.has_scalar_non_varchar_dag = true;
            }
        }
    }
    auto inspect_one = [&](const Expression *e, bool is_filter_expr) {
        if (e == nullptr) {
            return;
        }
        ScalarDagInspectResult r;
        InspectScalarNonVarcharDag(*e, r, 0);
        if (r.valid_non_varchar_dag && r.has_compute_op) {
            sum.has_scalar_non_varchar_dag = true;
            if (is_filter_expr) {
                sum.has_non_varchar_filter = true;
            }
        }
    };

    if (node.kind == ExecNodeKind::FILTER || node.kind == ExecNodeKind::PROJECTION ||
        node.kind == ExecNodeKind::DISTINCT) {
        const bool is_flt = (node.kind == ExecNodeKind::FILTER);
        for (size_t i = 0u; i < node.expressions.size(); ++i) {
            inspect_one(node.expressions[i].get(), is_flt);
        }
    } else if (node.kind == ExecNodeKind::AGGREGATE) {
        for (size_t g = 0u; g < node.groups.size(); ++g) {
            inspect_one(node.groups[g].get(), false);
        }
        for (size_t a = 0u; a < node.expressions.size(); ++a) {
            if (!node.expressions[a] ||
                node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
                continue;
            }
            const BoundAggregateExpression &ba =
                node.expressions[a]->Cast<BoundAggregateExpression>();
            for (size_t c = 0u; c < ba.children.size(); ++c) {
                inspect_one(ba.children[c].get(), false);
            }
            if (ba.filter) {
                inspect_one(ba.filter.get(), true);
            }
        }
    }

    for (size_t c = 0u; c < node.children.size(); ++c) {
        if (node.children[c] && node.children[c]->opt_pipeline_stage_id == stage_id) {
            InspectStageExprsForE5(*node.children[c], stage_id, sum, depth + 1);
        }
    }
}

bool TryClassifyWholeStageE5Jit(const ExecNode &sink) {
    if (sink.kind != ExecNodeKind::AGGREGATE && sink.kind != ExecNodeKind::DISTINCT &&
        sink.kind != ExecNodeKind::FILTER && sink.kind != ExecNodeKind::PROJECTION) {
        return false;
    }
    if (HasKnownTinyStageCardinality(sink)) {
        return false;
    }
    StageE5InspectSummary sum;
    InspectStageExprsForE5(sink, sink.opt_pipeline_stage_id, sum, 0);
    if (sum.has_scalar_non_varchar_dag) {
        return true;
    }
    // Multi-column Scan -> Filter -> Expr -> Agg pipeline over non-tiny non-VARCHAR input.
    if (sink.kind == ExecNodeKind::AGGREGATE && sum.has_scan && sum.has_non_varchar_filter &&
        sum.scan_col_count >= 2u && !sink.has_grouping_sets) {
        bool all_non_varchar_aggs = !sink.expressions.empty();
        for (size_t a = 0u; a < sink.expressions.size(); ++a) {
            if (!sink.expressions[a] || !IsNonVarcharScalarType(sink.expressions[a]->return_type)) {
                all_non_varchar_aggs = false;
                break;
            }
        }
        if (all_non_varchar_aggs) {
            return true;
        }
    }
    return false;
}

void ClassifyStagesRecursive(ExecNode &node,
                             uint32_t parent_stage_id,
                             const GpuHardwareCostProfile &hw,
                             GpuFusionBoundaryStats &stats,
                             int depth) {
    if (depth > kMaxTreeWalkDepth) {
        return;
    }
    const uint32_t my_stage = node.opt_pipeline_stage_id;
    if (my_stage != parent_stage_id) {
        // `node` is the sink of pipeline stage `my_stage`.
        std::vector<ExecNode *> star_spine;
        if (TryClassifyJoinProbeExprAggStage(node, hw, star_spine)) {
            StampStageFusionBoundary(node, my_stage, GpuFusionBoundaryKind::FUSION_LEAN_AOT, false,
                                     0);
            for (size_t i = 0u; i < star_spine.size(); ++i) {
                star_spine[i]->opt_fusion_boundary =
                    GpuFusionBoundaryKind::FUSION_JOIN_PROBE_EXPR_AGG;
                star_spine[i]->opt_prefer_zeromat_star = true;
            }
            ++stats.fusion_join_probe_agg;
        } else if (TryClassifyScanExprTopNStage(node)) {
            StampStageFusionBoundary(node, my_stage, GpuFusionBoundaryKind::FUSION_SCAN_EXPR_TOPN,
                                     false, 0);
            ++stats.fusion_scan_expr_topn;
        } else if (TryClassifyWholeStageE5Jit(node)) {
            StampStageFusionBoundary(node, my_stage,
                                     GpuFusionBoundaryKind::FUSION_WHOLE_STAGE_E5_JIT, false, 0);
            ++stats.fusion_whole_stage_e5_jit;
        } else {
            StampStageFusionBoundary(node, my_stage, GpuFusionBoundaryKind::FUSION_LEAN_AOT, false,
                                     0);
            ++stats.fusion_lean_aot;
        }
    }

    for (size_t c = 0u; c < node.children.size(); ++c) {
        if (node.children[c]) {
            ClassifyStagesRecursive(*node.children[c], my_stage, hw, stats, depth + 1);
        }
    }
}

// ============================================================================
// Pass 3: Cross-Operator Dictionary-as-Integer Demand Propagation
// ============================================================================

bool ResolvePureChildColSlot(const Expression &expr, const ExecNode &child, size_t &slot_out) {
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_REF) {
        const BoundReferenceExpression &br = expr.Cast<BoundReferenceExpression>();
        if (br.index < child.output_types.size()) {
            slot_out = static_cast<size_t>(br.index);
            return true;
        }
        return false;
    }
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr.Cast<BoundColumnRefExpression>();
        if (cr.depth != 0) {
            return false;
        }
        for (size_t i = 0u; i < child.output_bindings.size(); ++i) {
            if (child.output_bindings[i] == cr.binding) {
                slot_out = i;
                return true;
            }
        }
        return false;
    }
    return false;
}

void CollectChildRefMask(const Expression &expr,
                         const ExecNode &child,
                         uint64_t &mask_out,
                         int depth) {
    if (depth > 64) {
        return;
    }
    size_t slot = 0u;
    if (ResolvePureChildColSlot(expr, child, slot)) {
        if (slot < 64u) {
            mask_out |= (1ULL << slot);
        }
        return;
    }
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &sub) {
        CollectChildRefMask(sub, child, mask_out, depth + 1);
    });
}

bool TryUnwrapDictUnaryStringArg(const Expression &expr,
                                 const ExecNode &child,
                                 size_t &slot_out,
                                 int depth) {
    if (depth > 8 || expr.IsVolatile() || expr.HasSubquery()) {
        return false;
    }
    if (ResolvePureChildColSlot(expr, child, slot_out)) {
        return slot_out < child.output_types.size() &&
               IsBinaryVarcharType(child.output_types[slot_out]);
    }
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) {
        return false;
    }
    const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
    if (fn.children.empty() || !fn.children[0]) {
        return false;
    }
    const std::string lname = CanonicalizeDuckDbFuncName(fn.function.name);
    if ((lname == "lower" || lname == "upper" ||
         lname == "trim" || lname == "ltrim" || lname == "rtrim" ||
         lname == "strlen" || lname == "length" || lname == "octet_length") &&
        fn.children.size() == 1u) {
        return TryUnwrapDictUnaryStringArg(*fn.children[0], child, slot_out, depth + 1);
    }
    if ((lname == "substring" || lname == "left") &&
        (fn.children.size() == 2u || fn.children.size() == 3u)) {
        for (size_t i = 1u; i < fn.children.size(); ++i) {
            if (!fn.children[i] ||
                fn.children[i]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
                return false;
            }
        }
        return TryUnwrapDictUnaryStringArg(*fn.children[0], child, slot_out, depth + 1);
    }
    return false;
}

void ClassifyFilterPredDictDemand(const Expression &expr,
                                  const ExecNode &child,
                                  uint64_t &dict_ok_out,
                                  uint64_t &non_dict_out,
                                  int depth) {
    if (depth > 64) {
        CollectChildRefMask(expr, child, non_dict_out, 0);
        return;
    }
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_CONJUNCTION) {
        const BoundConjunctionExpression &conj = expr.Cast<BoundConjunctionExpression>();
        for (size_t i = 0u; i < conj.children.size(); ++i) {
            if (conj.children[i]) {
                ClassifyFilterPredDictDemand(*conj.children[i], child, dict_ok_out, non_dict_out,
                                             depth + 1);
            }
        }
        return;
    }
    if (cls == ExpressionClass::BOUND_OPERATOR) {
        const BoundOperatorExpression &op = expr.Cast<BoundOperatorExpression>();
        const ExpressionType et = op.GetExpressionType();
        if (et == ExpressionType::OPERATOR_NOT && op.children.size() == 1u && op.children[0]) {
            ClassifyFilterPredDictDemand(*op.children[0], child, dict_ok_out, non_dict_out,
                                         depth + 1);
            return;
        }
        if ((et == ExpressionType::OPERATOR_IS_NULL ||
             et == ExpressionType::OPERATOR_IS_NOT_NULL) &&
            op.children.size() == 1u && op.children[0]) {
            size_t slot = 0u;
            if (ResolvePureChildColSlot(*op.children[0], child, slot)) {
                if (slot < 64u) {
                    dict_ok_out |= (1ULL << slot);
                }
                return;
            }
        }
        if ((et == ExpressionType::COMPARE_IN || et == ExpressionType::COMPARE_NOT_IN) &&
            op.children.size() >= 2u && op.children[0]) {
            size_t slot = 0u;
            bool rhs_all_const = true;
            for (size_t i = 1u; i < op.children.size(); ++i) {
                if (!op.children[i] ||
                    op.children[i]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
                    rhs_all_const = false;
                    break;
                }
            }
            if (rhs_all_const && TryUnwrapDictUnaryStringArg(*op.children[0], child, slot, 0)) {
                if (slot < 64u) {
                    dict_ok_out |= (1ULL << slot);
                }
                return;
            }
        }
        CollectChildRefMask(expr, child, non_dict_out, 0);
        return;
    }
    if (cls == ExpressionClass::BOUND_COMPARISON) {
        const BoundComparisonExpression &cmp = expr.Cast<BoundComparisonExpression>();
        if (cmp.left && cmp.right) {
            size_t slot = 0u;
            if (cmp.right->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT &&
                TryUnwrapDictUnaryStringArg(*cmp.left, child, slot, 0)) {
                if (slot < 64u) {
                    dict_ok_out |= (1ULL << slot);
                }
                return;
            }
            if (cmp.left->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT &&
                TryUnwrapDictUnaryStringArg(*cmp.right, child, slot, 0)) {
                if (slot < 64u) {
                    dict_ok_out |= (1ULL << slot);
                }
                return;
            }
        }
        CollectChildRefMask(expr, child, non_dict_out, 0);
        return;
    }
    if (cls == ExpressionClass::BOUND_BETWEEN) {
        const BoundBetweenExpression &bt = expr.Cast<BoundBetweenExpression>();
        size_t slot = 0u;
        if (bt.input && bt.lower && bt.upper &&
            bt.lower->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT &&
            bt.upper->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT &&
            TryUnwrapDictUnaryStringArg(*bt.input, child, slot, 0)) {
            if (slot < 64u) {
                dict_ok_out |= (1ULL << slot);
            }
            return;
        }
        CollectChildRefMask(expr, child, non_dict_out, 0);
        return;
    }
    if (cls == ExpressionClass::BOUND_FUNCTION) {
        const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
        const std::string lname = CanonicalizeDuckDbFuncName(fn.function.name);
        const bool is_unary_str_pred =
            (lname == "like_escape" || lname == "ilike_escape" || lname == "~~" || lname == "!~~" ||
             lname == "~~*" || lname == "!~~*" || lname == "~~~" || lname == "!~~~" ||
             lname == "glob" || lname == "contains" || lname == "prefix" || lname == "suffix" ||
             lname == "regexp_matches");
        if (is_unary_str_pred && fn.children.size() >= 2u && fn.children[0]) {
            bool rest_const = true;
            for (size_t i = 1u; i < fn.children.size(); ++i) {
                if (!fn.children[i] ||
                    fn.children[i]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
                    rest_const = false;
                    break;
                }
            }
            size_t slot = 0u;
            if (rest_const && TryUnwrapDictUnaryStringArg(*fn.children[0], child, slot, 0)) {
                if (slot < 64u) {
                    dict_ok_out |= (1ULL << slot);
                }
                return;
            }
        }
    }
    CollectChildRefMask(expr, child, non_dict_out, 0);
}

void PropagateDictDemandRecursive(ExecNode &node,
                                  uint64_t demand_mask,
                                  GpuFusionBoundaryStats &stats,
                                  int depth) {
    if (depth > kMaxTreeWalkDepth) {
        return;
    }
    node.opt_dict_output_mask = demand_mask & BinaryVarcharOutputMask(node);
    if (node.opt_dict_output_mask != 0ULL) {
        ++stats.dict_demand_nodes_annotated;
    }

    switch (node.kind) {
    case ExecNodeKind::FILTER: {
        if (node.children.size() != 1u || !node.children[0]) {
            return;
        }
        ExecNode &child = *node.children[0];
        uint64_t dict_ok = 0ULL;
        uint64_t non_dict = 0ULL;
        if (node.projection_map.empty()) {
            const size_t n = std::min<size_t>(64u, child.output_types.size());
            for (size_t i = 0u; i < n; ++i) {
                dict_ok |= (1ULL << i);
            }
        } else {
            for (size_t i = 0u; i < node.projection_map.size(); ++i) {
                const idx_t cidx = node.projection_map[i];
                if (cidx < 64u) {
                    dict_ok |= (1ULL << cidx);
                }
            }
        }
        for (size_t e = 0u; e < node.expressions.size(); ++e) {
            if (node.expressions[e]) {
                ClassifyFilterPredDictDemand(*node.expressions[e], child, dict_ok, non_dict, 0);
            }
        }
        PropagateDictDemandRecursive(child, dict_ok & (~non_dict), stats, depth + 1);
        return;
    }

    case ExecNodeKind::PROJECTION: {
        if (node.children.size() != 1u || !node.children[0]) {
            return;
        }
        ExecNode &child = *node.children[0];
        uint64_t dict_ok = 0ULL;
        uint64_t non_dict = 0ULL;
        for (size_t i = 0u; i < node.expressions.size(); ++i) {
            if (!node.expressions[i]) {
                continue;
            }
            size_t slot = 0u;
            if (ResolvePureChildColSlot(*node.expressions[i], child, slot) &&
                slot < child.output_types.size() &&
                child.output_types[slot] == node.expressions[i]->return_type) {
                if (slot < 64u) {
                    if (i < 64u && (node.opt_dict_output_mask & (1ULL << i)) != 0ULL) {
                        dict_ok |= (1ULL << slot);
                    } else {
                        non_dict |= (1ULL << slot);
                    }
                }
            } else {
                CollectChildRefMask(*node.expressions[i], child, non_dict, 0);
            }
        }
        PropagateDictDemandRecursive(child, dict_ok & (~non_dict), stats, depth + 1);
        return;
    }

    case ExecNodeKind::COMPARISON_JOIN: {
        if (node.children.size() != 2u || !node.children[0] || !node.children[1]) {
            return;
        }
        ExecNode &lhs = *node.children[0];
        ExecNode &rhs = *node.children[1];
        uint64_t l_ok = 0ULL;
        uint64_t l_bad = 0ULL;
        uint64_t r_ok = 0ULL;
        uint64_t r_bad = 0ULL;

        for (size_t i = 0u; i < node.join_conditions.size(); ++i) {
            size_t slot = 0u;
            if (node.join_conditions[i].left) {
                if (ResolvePureChildColSlot(*node.join_conditions[i].left, lhs, slot)) {
                    if (slot < 64u) {
                        l_ok |= (1ULL << slot);
                    }
                } else {
                    CollectChildRefMask(*node.join_conditions[i].left, lhs, l_bad, 0);
                }
            }
            if (node.join_conditions[i].right) {
                if (ResolvePureChildColSlot(*node.join_conditions[i].right, rhs, slot)) {
                    if (slot < 64u) {
                        r_ok |= (1ULL << slot);
                    }
                } else {
                    CollectChildRefMask(*node.join_conditions[i].right, rhs, r_bad, 0);
                }
            }
        }
        if (node.join_predicate) {
            CollectChildRefMask(*node.join_predicate, lhs, l_bad, 0);
            CollectChildRefMask(*node.join_predicate, rhs, r_bad, 0);
        }

        const bool outputs_left =
            (node.join_type != JoinType::RIGHT_SEMI && node.join_type != JoinType::RIGHT_ANTI);
        const bool outputs_right = (node.join_type != JoinType::SEMI &&
                                    node.join_type != JoinType::ANTI &&
                                    node.join_type != JoinType::MARK);
        if (outputs_left) {
            if (node.left_projection_map.empty()) {
                const size_t n = std::min<size_t>(64u, lhs.output_types.size());
                for (size_t i = 0u; i < n; ++i) {
                    l_ok |= (1ULL << i);
                }
            } else {
                for (size_t i = 0u; i < node.left_projection_map.size(); ++i) {
                    if (node.left_projection_map[i] < 64u) {
                        l_ok |= (1ULL << node.left_projection_map[i]);
                    }
                }
            }
        }
        if (outputs_right) {
            if (node.right_projection_map.empty()) {
                const size_t n = std::min<size_t>(64u, rhs.output_types.size());
                for (size_t i = 0u; i < n; ++i) {
                    r_ok |= (1ULL << i);
                }
            } else {
                for (size_t i = 0u; i < node.right_projection_map.size(); ++i) {
                    if (node.right_projection_map[i] < 64u) {
                        r_ok |= (1ULL << node.right_projection_map[i]);
                    }
                }
            }
        }
        PropagateDictDemandRecursive(lhs, l_ok & (~l_bad), stats, depth + 1);
        PropagateDictDemandRecursive(rhs, r_ok & (~r_bad), stats, depth + 1);
        return;
    }

    case ExecNodeKind::AGGREGATE: {
        if (node.children.size() != 1u || !node.children[0]) {
            return;
        }
        ExecNode &child = *node.children[0];
        uint64_t dict_ok = 0ULL;
        uint64_t non_dict = 0ULL;
        for (size_t g = 0u; g < node.groups.size(); ++g) {
            if (!node.groups[g]) {
                continue;
            }
            size_t slot = 0u;
            if (ResolvePureChildColSlot(*node.groups[g], child, slot)) {
                if (slot < 64u) {
                    dict_ok |= (1ULL << slot);
                }
            } else {
                CollectChildRefMask(*node.groups[g], child, non_dict, 0);
            }
        }
        for (size_t a = 0u; a < node.expressions.size(); ++a) {
            if (!node.expressions[a] ||
                node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
                continue;
            }
            const BoundAggregateExpression &ba =
                node.expressions[a]->Cast<BoundAggregateExpression>();
            const std::string lname = StringUtil::Lower(ba.function.name);
            if (!ba.IsDistinct() && lname == "count" && ba.children.size() == 1u &&
                ba.children[0]) {
                size_t slot = 0u;
                if (ResolvePureChildColSlot(*ba.children[0], child, slot)) {
                    if (slot < 64u) {
                        dict_ok |= (1ULL << slot);
                    }
                } else {
                    CollectChildRefMask(*ba.children[0], child, non_dict, 0);
                }
            } else if (!(lname == "count_star" || (lname == "count" && ba.children.empty()))) {
                for (size_t c = 0u; c < ba.children.size(); ++c) {
                    if (ba.children[c]) {
                        CollectChildRefMask(*ba.children[c], child, non_dict, 0);
                    }
                }
            }
            if (ba.filter) {
                ClassifyFilterPredDictDemand(*ba.filter, child, dict_ok, non_dict, 0);
            }
            if (ba.order_bys) {
                for (size_t o = 0u; o < ba.order_bys->orders.size(); ++o) {
                    if (ba.order_bys->orders[o].expression) {
                        CollectChildRefMask(*ba.order_bys->orders[o].expression, child, non_dict,
                                            0);
                    }
                }
            }
        }
        PropagateDictDemandRecursive(child, dict_ok & (~non_dict), stats, depth + 1);
        return;
    }

    case ExecNodeKind::ORDER_BY:
    case ExecNodeKind::TOP_N: {
        if (node.children.size() != 1u || !node.children[0]) {
            return;
        }
        ExecNode &child = *node.children[0];
        uint64_t dict_ok = 0ULL;
        uint64_t non_dict = 0ULL;
        if (node.projection_map.empty()) {
            const size_t n = std::min<size_t>(64u, child.output_types.size());
            for (size_t i = 0u; i < n; ++i) {
                dict_ok |= (1ULL << i);
            }
        } else {
            for (size_t i = 0u; i < node.projection_map.size(); ++i) {
                if (node.projection_map[i] < 64u) {
                    dict_ok |= (1ULL << node.projection_map[i]);
                }
            }
        }
        for (size_t o = 0u; o < node.orders.size(); ++o) {
            if (!node.orders[o].expression) {
                continue;
            }
            size_t slot = 0u;
            if (ResolvePureChildColSlot(*node.orders[o].expression, child, slot)) {
                if (slot < 64u) {
                    dict_ok |= (1ULL << slot);
                }
            } else {
                CollectChildRefMask(*node.orders[o].expression, child, non_dict, 0);
            }
        }
        PropagateDictDemandRecursive(child, dict_ok & (~non_dict), stats, depth + 1);
        return;
    }

    case ExecNodeKind::LIMIT: {
        if (node.children.size() != 1u || !node.children[0]) {
            return;
        }
        ExecNode &child = *node.children[0];
        PropagateDictDemandRecursive(child, BinaryVarcharOutputMask(child), stats, depth + 1);
        return;
    }

    case ExecNodeKind::DISTINCT: {
        if (node.children.size() != 1u || !node.children[0]) {
            return;
        }
        ExecNode &child = *node.children[0];
        uint64_t dict_ok = BinaryVarcharOutputMask(child);
        uint64_t non_dict = 0ULL;
        for (size_t i = 0u; i < node.expressions.size(); ++i) {
            if (!node.expressions[i]) {
                continue;
            }
            size_t slot = 0u;
            if (ResolvePureChildColSlot(*node.expressions[i], child, slot)) {
                if (slot < 64u) {
                    dict_ok |= (1ULL << slot);
                }
            } else {
                CollectChildRefMask(*node.expressions[i], child, non_dict, 0);
            }
        }
        PropagateDictDemandRecursive(child, dict_ok & (~non_dict), stats, depth + 1);
        return;
    }

    case ExecNodeKind::MATERIALIZED_CTE: {
        for (size_t c = 0u; c < node.children.size(); ++c) {
            if (!node.children[c]) {
                continue;
            }
            const uint64_t cmask = (c == 1u) ? node.opt_dict_output_mask : 0ULL;
            PropagateDictDemandRecursive(*node.children[c], cmask, stats, depth + 1);
        }
        return;
    }

    default: {
        for (size_t c = 0u; c < node.children.size(); ++c) {
            if (node.children[c]) {
                PropagateDictDemandRecursive(*node.children[c], 0ULL, stats, depth + 1);
            }
        }
        return;
    }
    }
}

} // namespace

void RunGpuFusionBoundaryPlanner(ExecNode &root,
                                 const GpuHardwareCostProfile &hw,
                                 const DagCtePlanSummary &dag_summary,
                                 bool disable_specializations,
                                 const std::string &forced_variant,
                                 GpuFusionBoundaryStats *stats_out) {
    GpuFusionBoundaryStats local_stats;

    // Pass 1: Slice explicit pipeline stages across all GPU pipeline breakers.
    uint32_t next_stage_id = 2u;
    SlicePipelineStagesRecursive(root, 1u, false, next_stage_id, dag_summary, 0);
    local_stats.pipeline_stages_sliced = (next_stage_id > 1u) ? (next_stage_id - 1u) : 1u;

    // Never override explicit forced_variant or disable_specializations.
    if (disable_specializations || !forced_variant.empty()) {
        ResetFusionAndDictHintsRecursive(root, 0);
        if (stats_out != nullptr) {
            *stats_out = local_stats;
        }
        return;
    }

    // Pass 2: Centralized top-down GPU stage fusion classification.
    ClassifyStagesRecursive(root, 0u, hw, local_stats, 0);

    // Pass 3: Cross-operator dictionary-as-integer demand propagation (root = 0ULL for D2H).
    PropagateDictDemandRecursive(root, 0ULL, local_stats, 0);

    if (stats_out != nullptr) {
        *stats_out = local_stats;
    }
}

} // namespace tenzza
} // namespace duckdb
