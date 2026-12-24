// SPDX-License-Identifier: Apache-2.0
// Post-DuckDB GPU Optimizer Pass:
//   1. Runs the Rule-Based LogicalPassManager (CanonicalizeFuncAliases Once batch +
//      FixedPoint(4) batch of StripCompressShells, FoldSmallChunkGetToIn,
//      InlineLogicalCse, ExpandScalarMacros, CollapseTrivialProjections).
//   2. Performs GPU-cost-guided join reordering (smaller build side on right for INNER joins).
//   3. Detects multi-way Star-Join ZeroMat & build-side SIP pushdown opportunities.
//   4. Annotates ExecNode trees for DagCteCache (duplicated/subsumed subtrees) & Plan-Scoped CSE.
// Zero table/column/query hardcoding — 100% general relational & hardware-cost grounded.
// Strict -std=c++11.

#include "planner/gpu_post_optimizer.hpp"

#include "abi/primitives_loader.hpp"
#include "common/config_flags.hpp"
#include "optimizer/logical/logical_pass_manager.hpp"
#include "plan/exec_ir.hpp"
#include "planner/gpu_cost_model.hpp"
#include "planner/gpu_fusion_boundary_planner.hpp"
#include "storage/tzdb_store.hpp"
#include "storage/tzdb_table_function.hpp"
#include "tenzza_execution_mode.hpp"

#include "duckdb/common/types.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_window_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/planner/logical_operator.hpp"
#include "duckdb/planner/operator/logical_aggregate.hpp"
#include "duckdb/planner/operator/logical_any_join.hpp"
#include "duckdb/planner/operator/logical_comparison_join.hpp"
#include "duckdb/planner/operator/logical_distinct.hpp"
#include "duckdb/planner/operator/logical_filter.hpp"
#include "duckdb/planner/operator/logical_get.hpp"
#include "duckdb/planner/operator/logical_order.hpp"
#include "duckdb/planner/operator/logical_top_n.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace duckdb {
namespace tenzza {

namespace {

bool IsPostOptDisabledByEnv() {
    const char *raw = std::getenv("TENZZA_DISABLE_POST_OPT");
    return raw != nullptr && raw[0] == '1' && raw[1] == '\0';
}

bool ExprHasBoundRefOrCorrelatedOrSubquery(const Expression &expr) {
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_REF || cls == ExpressionClass::BOUND_SUBQUERY) {
        return true;
    }
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        if (expr.Cast<BoundColumnRefExpression>().depth != 0) {
            return true;
        }
        return false;
    }
    bool bad = false;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (!bad && ExprHasBoundRefOrCorrelatedOrSubquery(child)) {
            bad = true;
        }
    });
    return bad;
}

bool OperatorExprsHaveUnsafeRefs(const LogicalOperator &op) {
    for (size_t i = 0u; i < op.expressions.size(); ++i) {
        if (op.expressions[i] && ExprHasBoundRefOrCorrelatedOrSubquery(*op.expressions[i])) {
            return true;
        }
    }
    if (op.type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
        const LogicalAggregate &agg = op.Cast<LogicalAggregate>();
        for (size_t g = 0u; g < agg.groups.size(); ++g) {
            if (agg.groups[g] && ExprHasBoundRefOrCorrelatedOrSubquery(*agg.groups[g])) {
                return true;
            }
        }
    } else if (op.type == LogicalOperatorType::LOGICAL_ORDER_BY) {
        const LogicalOrder &ord = op.Cast<LogicalOrder>();
        for (size_t i = 0u; i < ord.orders.size(); ++i) {
            if (ord.orders[i].expression &&
                ExprHasBoundRefOrCorrelatedOrSubquery(*ord.orders[i].expression)) {
                return true;
            }
        }
    } else if (op.type == LogicalOperatorType::LOGICAL_TOP_N) {
        const LogicalTopN &tn = op.Cast<LogicalTopN>();
        for (size_t i = 0u; i < tn.orders.size(); ++i) {
            if (tn.orders[i].expression &&
                ExprHasBoundRefOrCorrelatedOrSubquery(*tn.orders[i].expression)) {
                return true;
            }
        }
    } else if (op.type == LogicalOperatorType::LOGICAL_DISTINCT) {
        const LogicalDistinct &dist = op.Cast<LogicalDistinct>();
        for (size_t i = 0u; i < dist.distinct_targets.size(); ++i) {
            if (dist.distinct_targets[i] &&
                ExprHasBoundRefOrCorrelatedOrSubquery(*dist.distinct_targets[i])) {
                return true;
            }
        }
    } else if (op.type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
               op.type == LogicalOperatorType::LOGICAL_DELIM_JOIN) {
        const LogicalComparisonJoin &join = static_cast<const LogicalComparisonJoin &>(op);
        for (size_t k = 0u; k < join.conditions.size(); ++k) {
            if ((join.conditions[k].left &&
                 ExprHasBoundRefOrCorrelatedOrSubquery(*join.conditions[k].left)) ||
                (join.conditions[k].right &&
                 ExprHasBoundRefOrCorrelatedOrSubquery(*join.conditions[k].right))) {
                return true;
            }
        }
        if (join.predicate && ExprHasBoundRefOrCorrelatedOrSubquery(*join.predicate)) {
            return true;
        }
    } else if (op.type == LogicalOperatorType::LOGICAL_ANY_JOIN) {
        const LogicalAnyJoin &aj = op.Cast<LogicalAnyJoin>();
        if (aj.condition && ExprHasBoundRefOrCorrelatedOrSubquery(*aj.condition)) {
            return true;
        }
    }
    return false;
}

// ============================================================================
// Pass 2: GPU-Cost-Guided Join Reordering (Smaller Build Side on Right)
// ============================================================================

bool TryFlipJoinComparison(ExpressionType cmp, ExpressionType &out_flipped) {
    switch (cmp) {
    case ExpressionType::COMPARE_EQUAL:
    case ExpressionType::COMPARE_NOTEQUAL:
    case ExpressionType::COMPARE_DISTINCT_FROM:
    case ExpressionType::COMPARE_NOT_DISTINCT_FROM:
        out_flipped = cmp;
        return true;
    case ExpressionType::COMPARE_LESSTHAN:
        out_flipped = ExpressionType::COMPARE_GREATERTHAN;
        return true;
    case ExpressionType::COMPARE_LESSTHANOREQUALTO:
        out_flipped = ExpressionType::COMPARE_GREATERTHANOREQUALTO;
        return true;
    case ExpressionType::COMPARE_GREATERTHAN:
        out_flipped = ExpressionType::COMPARE_LESSTHAN;
        return true;
    case ExpressionType::COMPARE_GREATERTHANOREQUALTO:
        out_flipped = ExpressionType::COMPARE_LESSTHANOREQUALTO;
        return true;
    default:
        return false;
    }
}

uint64_t EstimateLogicalCardForJoin(ClientContext &context, LogicalOperator &op) {
    if (op.type == LogicalOperatorType::LOGICAL_GET) {
        const LogicalGet &get = op.Cast<LogicalGet>();
        if (get.has_estimated_cardinality && get.estimated_cardinality > 0u) {
            return static_cast<uint64_t>(get.estimated_cardinality);
        }
        if (get.bind_data) {
            std::shared_ptr<TzdbTableHandle> tz = GetTzdbHandleFromBindData(get.bind_data.get());
            if (tz) {
                return tz->total_rows();
            }
        }
    }
    if (op.has_estimated_cardinality) {
        return static_cast<uint64_t>(op.estimated_cardinality);
    }
    return static_cast<uint64_t>(op.EstimateCardinality(context));
}

uint32_t EstimateLogicalRowWidthBytes(LogicalOperator &op) {
    op.ResolveOperatorTypes();
    if (op.types.empty()) {
        return 8u;
    }
    uint64_t bytes = 0ULL;
    for (size_t i = 0u; i < op.types.size(); ++i) {
        const LogicalType &lt = op.types[i];
        if (lt.id() == LogicalTypeId::VARCHAR || lt.id() == LogicalTypeId::BLOB) {
            bytes += 24ULL;
        } else {
            const idx_t sz = GetTypeIdSize(lt.InternalType());
            bytes += (sz > 0) ? static_cast<uint64_t>(sz) : 8ULL;
        }
    }
    return static_cast<uint32_t>(std::min<uint64_t>(std::max<uint64_t>(4ULL, bytes), 65536ULL));
}

void RunGpuJoinReorderingPass(ClientContext &context,
                              LogicalOperator &op,
                              const GpuHardwareCostProfile &hw,
                              bool order_matters,
                              uint32_t &joins_reordered_out,
                              int depth) {
    if (depth > 128) {
        return;
    }

    const bool has_unsafe_refs = OperatorExprsHaveUnsafeRefs(op);
    std::vector<bool> child_order_matters(op.children.size(), true);

    switch (op.type) {
    case LogicalOperatorType::LOGICAL_PROJECTION:
    case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY:
        if (!has_unsafe_refs && !child_order_matters.empty()) {
            child_order_matters[0] = false;
        }
        break;
    case LogicalOperatorType::LOGICAL_FILTER: {
        const LogicalFilter &flt = op.Cast<LogicalFilter>();
        if (!has_unsafe_refs && flt.projection_map.empty() && !child_order_matters.empty()) {
            child_order_matters[0] = order_matters;
        }
        break;
    }
    case LogicalOperatorType::LOGICAL_ORDER_BY: {
        const LogicalOrder &ord = op.Cast<LogicalOrder>();
        if (!has_unsafe_refs && ord.projection_map.empty() && !child_order_matters.empty()) {
            child_order_matters[0] = order_matters;
        }
        break;
    }
    case LogicalOperatorType::LOGICAL_TOP_N:
    case LogicalOperatorType::LOGICAL_LIMIT:
        if (!has_unsafe_refs && !child_order_matters.empty()) {
            child_order_matters[0] = order_matters;
        }
        break;
    case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
    case LogicalOperatorType::LOGICAL_DELIM_JOIN:
    case LogicalOperatorType::LOGICAL_ANY_JOIN: {
        const LogicalJoin &lj = static_cast<const LogicalJoin &>(op);
        if (!has_unsafe_refs && child_order_matters.size() == 2u) {
            child_order_matters[0] = lj.left_projection_map.empty() ? order_matters : true;
            child_order_matters[1] = lj.right_projection_map.empty() ? order_matters : true;
        }
        break;
    }
    case LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
        if (!has_unsafe_refs && child_order_matters.size() == 2u) {
            child_order_matters[0] = order_matters;
            child_order_matters[1] = order_matters;
        }
        break;
    default:
        break;
    }

    for (size_t i = 0u; i < op.children.size(); ++i) {
        if (op.children[i]) {
            RunGpuJoinReorderingPass(context, *op.children[i], hw, child_order_matters[i],
                                     joins_reordered_out, depth + 1);
        }
    }

    if (order_matters || op.type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN) {
        return;
    }

    LogicalComparisonJoin &join = op.Cast<LogicalComparisonJoin>();
    if (join.join_type != JoinType::INNER || join.delim_flipped ||
        !join.duplicate_eliminated_columns.empty() || join.children.size() != 2u ||
        !join.children[0] || !join.children[1] || join.conditions.empty() || has_unsafe_refs) {
        return;
    }

    std::vector<ExpressionType> flipped_cmps;
    flipped_cmps.reserve(join.conditions.size());
    for (size_t k = 0u; k < join.conditions.size(); ++k) {
        if (!join.conditions[k].left || !join.conditions[k].right) {
            return;
        }
        ExpressionType flipped = ExpressionType::COMPARE_EQUAL;
        if (!TryFlipJoinComparison(join.conditions[k].comparison, flipped)) {
            return;
        }
        flipped_cmps.push_back(flipped);
    }

    const uint64_t left_rows = EstimateLogicalCardForJoin(context, *join.children[0]);
    const uint64_t right_rows = EstimateLogicalCardForJoin(context, *join.children[1]);
    const uint32_t left_width = EstimateLogicalRowWidthBytes(*join.children[0]);
    const uint32_t right_width = EstimateLogicalRowWidthBytes(*join.children[1]);

    if (!ShouldSwapJoinBuildSideForGpu(hw, left_rows, right_rows, left_width, right_width,
                                       static_cast<uint32_t>(join.conditions.size()))) {
        return;
    }

    std::swap(join.children[0], join.children[1]);
    std::swap(join.left_projection_map, join.right_projection_map);
    for (size_t k = 0u; k < join.conditions.size(); ++k) {
        std::swap(join.conditions[k].left, join.conditions[k].right);
        join.conditions[k].comparison = flipped_cmps[k];
    }
    if (join.join_stats.size() == join.conditions.size() * 2u) {
        for (size_t k = 0u; k < join.conditions.size(); ++k) {
            std::swap(join.join_stats[k * 2u], join.join_stats[k * 2u + 1u]);
        }
    } else {
        join.join_stats.clear();
    }
    join.filter_pushdown.reset();
    join.types.clear();
    join.ResolveOperatorTypes();
    ++joins_reordered_out;
}

// ============================================================================
// ExecNode Tree Annotation Pass (VRAM, Star ZeroMat, SIP, DAG CTE, Plan CSE)
// ============================================================================

bool IsStarEquiJoinNode(const ExecNode &node) {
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

uint64_t QuickExecRows(const ExecNode &node, int depth) {
    if (depth > 32) {
        return 65536ULL;
    }
    if (node.kind == ExecNodeKind::EMPTY_RESULT) {
        return 0ULL;
    }
    if (node.kind == ExecNodeKind::DUMMY_SCAN) {
        return 1ULL;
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
        return QuickExecRows(*node.children[0], depth + 1);
    }
    return 65536ULL;
}

bool ShouldMarkStarZeroMatOnAgg(const GpuHardwareCostProfile &hw, const ExecNode &agg_node) {
    if (agg_node.kind != ExecNodeKind::AGGREGATE || agg_node.children.size() != 1u ||
        !agg_node.children[0]) {
        return false;
    }
    const ExecNode *cur = agg_node.children[0].get();
    for (int hop = 0; hop < 4 && cur != nullptr && cur->kind == ExecNodeKind::PROJECTION &&
                      cur->children.size() == 1u && cur->children[0];
         ++hop) {
        cur = cur->children[0].get();
    }
    if (!cur || !IsStarEquiJoinNode(*cur)) {
        return false;
    }

    uint32_t dim_joins = 0u;
    uint64_t total_build_rows = 0ULL;
    const ExecNode *probe_leaf = nullptr;
    while (cur != nullptr && dim_joins < 8u && IsStarEquiJoinNode(*cur)) {
        const ExecNode *lhs = cur->children[0].get();
        const ExecNode *rhs = cur->children[1].get();
        const uint64_t l_rows = QuickExecRows(*lhs, 0);
        const uint64_t r_rows = QuickExecRows(*rhs, 0);

        bool build_is_left = false;
        if (cur->join_type == JoinType::RIGHT_SEMI || cur->join_type == JoinType::RIGHT_ANTI ||
            cur->join_type == JoinType::RIGHT) {
            build_is_left = true;
        } else if (cur->join_type == JoinType::INNER) {
            const bool lhs_join = IsStarEquiJoinNode(*lhs);
            const bool rhs_join = IsStarEquiJoinNode(*rhs);
            if (rhs_join && !lhs_join) {
                build_is_left = true;
            } else if (!lhs_join && !rhs_join && l_rows < r_rows) {
                build_is_left = true;
            }
        }

        const uint64_t b_rows = build_is_left ? l_rows : r_rows;
        total_build_rows += b_rows;
        ++dim_joins;
        probe_leaf = build_is_left ? rhs : lhs;

        const ExecNode *next = probe_leaf;
        while (next != nullptr && next->kind == ExecNodeKind::PROJECTION &&
               next->children.size() == 1u && next->children[0]) {
            next = next->children[0].get();
        }
        cur = next;
    }
    if (dim_joins == 0u || probe_leaf == nullptr) {
        return false;
    }
    return EvaluateStarZeroMatBenefit(hw, QuickExecRows(*probe_leaf, 0), total_build_rows,
                                      dim_joins);
}

bool ShouldMarkSipOnJoin(const GpuHardwareCostProfile &hw, const ExecNode &join_node) {
    if (join_node.kind != ExecNodeKind::COMPARISON_JOIN || join_node.children.size() != 2u ||
        !join_node.children[0] || !join_node.children[1] || join_node.join_conditions.empty()) {
        return false;
    }
    if (join_node.join_type != JoinType::INNER && join_node.join_type != JoinType::SEMI &&
        join_node.join_type != JoinType::RIGHT_SEMI && join_node.join_type != JoinType::RIGHT) {
        return false;
    }
    bool has_equi = false;
    for (size_t i = 0u; i < join_node.join_conditions.size(); ++i) {
        const ExpressionType cmp = join_node.join_conditions[i].comparison;
        if (cmp == ExpressionType::COMPARE_EQUAL ||
            cmp == ExpressionType::COMPARE_NOT_DISTINCT_FROM) {
            has_equi = true;
            break;
        }
    }
    if (!has_equi) {
        return false;
    }
    const uint64_t l_rows = QuickExecRows(*join_node.children[0], 0);
    const uint64_t r_rows = QuickExecRows(*join_node.children[1], 0);
    uint64_t build_rows = r_rows;
    uint64_t probe_rows = l_rows;
    if (join_node.join_type == JoinType::RIGHT || join_node.join_type == JoinType::RIGHT_SEMI) {
        build_rows = l_rows;
        probe_rows = r_rows;
    } else if (join_node.join_type == JoinType::INNER && l_rows < r_rows) {
        build_rows = l_rows;
        probe_rows = r_rows;
    }
    return EvaluateSipPushdownBenefit(hw, build_rows, probe_rows);
}

void CollectCseKeysInExprList(const vector<unique_ptr<Expression>> &exprs,
                              std::unordered_map<uint64_t, uint32_t> &key_counts) {
    for (size_t i = 0u; i < exprs.size(); ++i) {
        if (!exprs[i]) {
            continue;
        }
        const uint64_t k = ComputePlanScopedExprCseKey(*exprs[i]);
        if (k != 0ULL) {
            ++key_counts[k];
        }
    }
}

void AnnotateExecTreeRecursive(ExecNode &node,
                               int32_t device_id,
                               const GpuHardwareCostProfile &hw,
                               const DagCtePlanSummary &dag_summary,
                               bool spec_disabled,
                               GpuPostOptStats &stats,
                               int depth) {
    if (depth > 128) {
        return;
    }
    for (size_t c = 0u; c < node.children.size(); ++c) {
        if (node.children[c]) {
            AnnotateExecTreeRecursive(*node.children[c], device_id, hw, dag_summary,
                                      spec_disabled, stats, depth + 1);
        }
    }

    const GpuCostEstimate est = EstimateExecTreeGpuCost(node, device_id);
    node.opt_estimated_vram_bytes = est.estimated_vram_bytes;

    node.opt_prefer_zeromat_star = false;
    if (!spec_disabled && node.kind == ExecNodeKind::AGGREGATE &&
        ShouldMarkStarZeroMatOnAgg(hw, node)) {
        node.opt_prefer_zeromat_star = true;
        ++stats.star_zeromat_marked;
    }
    node.opt_prefer_sip_pushdown = false;
    if (!spec_disabled && node.kind == ExecNodeKind::COMPARISON_JOIN &&
        ShouldMarkSipOnJoin(hw, node)) {
        node.opt_prefer_sip_pushdown = true;
        ++stats.sip_pushdowns_marked;
    }

    std::unordered_map<const ExecNode *, DagSubtreeBinding>::const_iterator dit =
        dag_summary.bindings.find(&node);
    if (dit != dag_summary.bindings.end() && dit->second.group_key != 0ULL) {
        node.opt_dag_cte_key = dit->second.group_key;
        ++stats.dag_cte_shared_nodes;
    }

    if (node.kind == ExecNodeKind::PROJECTION || node.kind == ExecNodeKind::FILTER ||
        node.kind == ExecNodeKind::AGGREGATE || node.kind == ExecNodeKind::WINDOW) {
        std::unordered_map<uint64_t, uint32_t> counts;
        if (node.kind == ExecNodeKind::AGGREGATE) {
            CollectCseKeysInExprList(node.groups, counts);
            for (size_t a = 0u; a < node.expressions.size(); ++a) {
                if (node.expressions[a] &&
                    node.expressions[a]->GetExpressionClass() == ExpressionClass::BOUND_AGGREGATE) {
                    const BoundAggregateExpression &ba =
                        node.expressions[a]->Cast<BoundAggregateExpression>();
                    CollectCseKeysInExprList(ba.children, counts);
                }
            }
        } else if (node.kind == ExecNodeKind::WINDOW) {
            for (size_t w = 0u; w < node.expressions.size(); ++w) {
                if (node.expressions[w] &&
                    node.expressions[w]->GetExpressionClass() == ExpressionClass::BOUND_WINDOW) {
                    const BoundWindowExpression &bw =
                        node.expressions[w]->Cast<BoundWindowExpression>();
                    CollectCseKeysInExprList(bw.partitions, counts);
                    CollectCseKeysInExprList(bw.children, counts);
                }
            }
        } else {
            CollectCseKeysInExprList(node.expressions, counts);
        }
        for (std::unordered_map<uint64_t, uint32_t>::const_iterator it = counts.begin();
             it != counts.end(); ++it) {
            if (it->second >= 2u) {
                stats.cse_subexprs_deduped += (it->second - 1u);
            }
        }
    }
}

} // namespace

void RunGpuPostOptimizerWithTelemetryForDevice(ClientContext &context,
                                               unique_ptr<LogicalOperator> &plan,
                                               int32_t device_id,
                                               GpuPostOptStats *stats_out,
                                               PlanningTelemetry *telemetry_out,
                                               bool disable_specializations) {
    GpuPostOptStats local_stats;
    if (!plan || IsPostOptDisabledByEnv()) {
        if (stats_out != nullptr) {
            *stats_out = local_stats;
        }
        return;
    }

    plan->ResolveOperatorTypes();

    // Pass 1: Rule-Based Logical Optimizer PassManager.
    LogicalPassManager pm;
    {
        std::vector<unique_ptr<LogicalRule>> canon_batch;
        canon_batch.push_back(MakeCanonicalizeFuncAliasesRule());
        pm.AddOnceBatch("Canonicalize", std::move(canon_batch));
    }
    {
        std::vector<unique_ptr<LogicalRule>> fp_batch;
        fp_batch.push_back(MakeStripCompressShellsRule(&local_stats.compress_shells_stripped));
        fp_batch.push_back(MakeFoldSmallChunkGetToInRule(&local_stats.small_in_joins_folded));
        fp_batch.push_back(MakeInlineLogicalCseRule());
        fp_batch.push_back(MakeExpandScalarMacrosRule());
        fp_batch.push_back(MakeCollapseTrivialProjectionsRule(&local_stats.projections_collapsed));
        pm.AddFixedPointBatch("LogicalRewrites", std::move(fp_batch), 4u);
    }

    if (telemetry_out != nullptr) {
        telemetry_out->execution_tier = ResolveExecutionTier(context, disable_specializations);
    }
    pm.Run(context, plan, telemetry_out);

    // Pass 2: GPU-cost-guided join reordering (place smaller/cheaper build side on RHS).
    const GpuHardwareCostProfile hw = QueryGpuHardwareCostProfile(device_id);
    RunGpuJoinReorderingPass(context, *plan, hw, true, local_stats.joins_reordered, 0);
    if (local_stats.joins_reordered > 0u && IsVerifyPlanInvariantsEnabled(context) && plan) {
        VerifyLogicalPlanInvariants(*plan, "GpuJoinReordering");
    }

    plan->ResolveOperatorTypes();

    if (stats_out != nullptr) {
        *stats_out = local_stats;
    }
}

void RunGpuPostOptimizerWithTelemetry(ClientContext &context,
                                      unique_ptr<LogicalOperator> &plan,
                                      GpuPostOptStats *stats_out,
                                      PlanningTelemetry *telemetry_out,
                                      bool disable_specializations) {
    RunGpuPostOptimizerWithTelemetryForDevice(context, plan, 0, stats_out, telemetry_out,
                                              disable_specializations);
}

void RunGpuPostOptimizer(ClientContext &context,
                         unique_ptr<LogicalOperator> &plan,
                         int32_t device_id,
                         GpuPostOptStats *stats_out) {
    RunGpuPostOptimizerWithTelemetryForDevice(context, plan, device_id, stats_out, nullptr, false);
}

void RunExecTreePostOptimizer(ExecNode &root,
                              int32_t device_id,
                              GpuPostOptStats *stats_out,
                              bool disable_specializations,
                              const std::string &forced_variant) {
    GpuPostOptStats local_stats;
    if (IsPostOptDisabledByEnv()) {
        if (stats_out != nullptr) {
            *stats_out = local_stats;
        }
        return;
    }

    const GpuHardwareCostProfile hw = QueryGpuHardwareCostProfile(device_id);
    const DagCtePlanSummary dag_summary = AnalyzeExecTreeForDagCte(root);
    const bool eff_disable_spec = disable_specializations ||
                                  IsTenzzaSpecializationsDisabledEnv() ||
                                  IsNativeDisableSpecializationsThreadActive();
    AnnotateExecTreeRecursive(root, device_id, hw, dag_summary, eff_disable_spec, local_stats, 0);

    GpuFusionBoundaryStats fb_stats;
    RunGpuFusionBoundaryPlanner(root, hw, dag_summary, eff_disable_spec, forced_variant, &fb_stats);
    local_stats.pipeline_stages_sliced = fb_stats.pipeline_stages_sliced;
    local_stats.fusion_boundaries_classified =
        fb_stats.fusion_join_probe_agg + fb_stats.fusion_scan_expr_topn +
        fb_stats.fusion_whole_stage_e5_jit + fb_stats.fusion_lean_aot;
    local_stats.dict_demand_nodes_annotated = fb_stats.dict_demand_nodes_annotated;

    if (stats_out != nullptr) {
        *stats_out = local_stats;
    }
}

} // namespace tenzza
} // namespace duckdb
