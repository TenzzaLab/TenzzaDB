// SPDX-License-Identifier: Apache-2.0
// Optional statistics collection, scalar dictionary, and composite distinct changes are licensed under LicenseRef-MITNAR-1.0.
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
#include "optimizer/physical/physical_plan_selector.hpp"
#include "plan/exec_ir.hpp"
#include "plan/gpu_capability_contract.hpp"
#include "planner/expr_compiler/physical_expr_planner.hpp"
#include "planner/expr_ast_analysis.hpp"
#include "planner/fd_strip_and_rewriters.hpp"
#include "planner/gpu_cost_model.hpp"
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
// ExecNode Tree Legacy Stats Accounting (DAG CTE count + Plan-Scoped CSE count)
// ============================================================================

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

void CollectPostOptCseAndDagStatsRecursive(const ExecNode &node,
                                           const DagCtePlanSummary &dag_summary,
                                           GpuPostOptStats &stats,
                                           int depth) {
    if (depth > 128) {
        return;
    }
    for (size_t c = 0u; c < node.children.size(); ++c) {
        if (node.children[c]) {
            CollectPostOptCseAndDagStatsRecursive(*node.children[c], dag_summary, stats, depth + 1);
        }
    }

    std::unordered_map<const ExecNode *, DagSubtreeBinding>::const_iterator dit =
        dag_summary.bindings.find(&node);
    if ((dit != dag_summary.bindings.end() && dit->second.group_key != 0ULL) ||
        node.opt_dag_cte_key != 0ULL) {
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

void ClearPrebuiltAggRewritesRecursive(ExecNode &node, int depth) {
    if (depth > 128) return;
    node.phys_plan.prebuilt_case_enum_plan.reset();
    node.phys_plan.prebuilt_fd_stripped_plan.reset();
    node.phys_plan.prebuilt_scalar_dict_plan.reset();
    node.phys_plan.prebuilt_composite_distinct_plan.reset();
    node.phys_plan.cost_selected = false;
    if (node.kind == ExecNodeKind::AGGREGATE &&
        (node.phys_plan.agg_dispatch == AggDispatchKind::CaseEnumAgg ||
         node.phys_plan.agg_dispatch == AggDispatchKind::FdStrippedAgg ||
         node.phys_plan.agg_dispatch == AggDispatchKind::LocalDictPreAgg ||
         node.phys_plan.agg_dispatch == AggDispatchKind::CompositeCountDistinct)) {
        node.phys_plan.agg_dispatch = AggDispatchKind::StandardAgg;
        if (node.groups.empty() &&
            node.phys_plan.agg_strategy == AggStrategy::TwoStageCompressed) {
            node.phys_plan.agg_strategy = AggStrategy::UngroupedFast;
        }
        node.phys_plan.aot_gate_class = ClassifyAotGateClass(node.phys_plan);
    }
    for (size_t i = 0u; i < node.children.size(); ++i) {
        if (node.children[i]) {
            ClearPrebuiltAggRewritesRecursive(*node.children[i], depth + 1);
        }
    }
}

bool AttachMandatoryCompositeDistinctPlansRecursive(ExecNode &node,
                                                    ExecutionTier eff_tier,
                                                    const std::string &forced_variant,
                                                    std::string *error_out,
                                                    int depth,
                                                    bool preserve_existing_route = false) {
    if (depth > 128) return true;
    for (size_t i = 0u; i < node.children.size(); ++i) {
        if (node.children[i] &&
            !AttachMandatoryCompositeDistinctPlansRecursive(*node.children[i], eff_tier,
                                                            forced_variant, error_out,
                                                            depth + 1, preserve_existing_route)) {
            return false;
        }
    }
    if (node.kind != ExecNodeKind::AGGREGATE ||
        node.has_grouping_sets || node.has_extended_aggs || node.is_two_stage_gpu_agg ||
        node.expressions.empty()) {
        return true;
    }
    if (preserve_existing_route &&
        node.phys_plan.agg_dispatch == AggDispatchKind::CompositeCountDistinct) {
        const auto existing_comp = GetPrebuiltCompositeCountDistinctPlan(node.phys_plan);
        if (existing_comp != nullptr && existing_comp->direct != nullptr &&
            existing_comp->direct->requires_key_normalization) {
            if (!forced_variant.empty()) {
                std::string inelig_reason;
                if (!IsForcedVariantCompatibleWithMandatoryComposite(
                        node, *existing_comp->direct, eff_tier, forced_variant, &inelig_reason)) {
                    if (error_out != nullptr && error_out->empty()) {
                        *error_out = inelig_reason;
                    }
                    return false;
                }
            }
            return true;
        }
    }
    auto comp_bundle = BuildMandatoryCompositeCountDistinctPlan(node);
    if (comp_bundle != nullptr && comp_bundle->direct != nullptr) {
        if (!forced_variant.empty()) {
            std::string inelig_reason;
            if (!IsForcedVariantCompatibleWithMandatoryComposite(
                    node, *comp_bundle->direct, eff_tier, forced_variant, &inelig_reason)) {
                if (error_out != nullptr && error_out->empty()) {
                    *error_out = inelig_reason;
                }
                return false;
            }
            if (!preserve_existing_route) {
                node.phys_plan.selected_variant = forced_variant;
            }
        }
        SetPrebuiltCompositeCountDistinctPlan(node.phys_plan, std::move(comp_bundle));
        node.phys_plan.agg_dispatch = AggDispatchKind::CompositeCountDistinct;
        node.phys_plan.aot_gate_class = AotGateClass::ShapeOrEncodingOnly;
        if (!preserve_existing_route) {
            node.phys_plan.owner_component = OwnerComponent::PlannerLower;
            node.phys_plan.cost_selected = true;
        }
    }
    return true;
}

void InitDerivedRewriteNodePlan(ExecNode &derived, const ExecNode &orig) {
    derived.phys_plan.execution_tier = orig.phys_plan.execution_tier;
    derived.phys_plan.aqe_fallback = orig.phys_plan.aqe_fallback;
    derived.phys_plan.pipeline_stage_id = orig.phys_plan.pipeline_stage_id;
    derived.phys_plan.agg_dispatch = AggDispatchKind::StandardAgg;
    derived.phys_plan.agg_strategy = AggStrategy::HashGroupedGlobal;
    derived.phys_plan.cost_selected = false;
    derived.phys_plan.prebuilt_case_enum_plan.reset();
    derived.phys_plan.prebuilt_fd_stripped_plan.reset();
    derived.phys_plan.prebuilt_scalar_dict_plan.reset();
    derived.phys_plan.prebuilt_composite_distinct_plan.reset();
    (void)CompilePhysicalExprPlanForNode(derived);
    if (!derived.children.empty() && derived.children[0] &&
        (orig.children.empty() || derived.children[0].get() != orig.children[0].get())) {
        (void)CompilePhysicalExprPlanForNode(*derived.children[0]);
    }
}

std::shared_ptr<PrebuiltFdStrippedAggPlan> BuildPrebuiltFdBundle(ClientContext *context,
                                                                 const ExecNode &node) {
    if (node.kind != ExecNodeKind::AGGREGATE || node.is_two_stage_gpu_agg ||
        node.groups.size() < 2u) {
        return nullptr;
    }
    std::shared_ptr<FdStrippedAggPlan> unpruned(new FdStrippedAggPlan());
    bool ok_unpruned = false;
    try {
        ok_unpruned = TryBuildFdStrippedAggPlan(context, node, false, *unpruned);
    } catch (const Exception &) {
        ok_unpruned = false;
    }
    std::shared_ptr<FdStrippedAggPlan> pruned(new FdStrippedAggPlan());
    bool ok_pruned = false;
    try {
        ok_pruned = TryBuildFdStrippedAggPlan(context, node, true, *pruned);
    } catch (const Exception &) {
        ok_pruned = false;
    }
    if (!ok_unpruned && !ok_pruned) {
        return nullptr;
    }
    std::shared_ptr<PrebuiltFdStrippedAggPlan> bundle(new PrebuiltFdStrippedAggPlan());
    if (ok_unpruned) {
        InitDerivedRewriteNodePlan(unpruned->reduced_agg, node);
        bundle->unpruned = unpruned;
    }
    if (ok_pruned) {
        if (ok_unpruned && pruned->strip_kinds == unpruned->strip_kinds) {
            bundle->pruned = unpruned;
        } else {
            InitDerivedRewriteNodePlan(pruned->reduced_agg, node);
            bundle->pruned = pruned;
        }
    }
    return bundle;
}

void AttachPrebuiltAggRewritesRecursive(ClientContext *context, ExecNode &node,
                                        ExecutionTier eff_tier,
                                        const std::string &forced_variant,
                                        bool fd_strip_disabled,
                                        bool under_pruned_parent, int depth) {
    if (depth > 128) return;
    bool child_under_pruned = false;
    if (node.kind == ExecNodeKind::TOP_N || node.kind == ExecNodeKind::LIMIT ||
        node.kind == ExecNodeKind::FILTER) {
        child_under_pruned = true;
    } else if (node.kind == ExecNodeKind::PROJECTION) {
        child_under_pruned = under_pruned_parent;
    }
    for (size_t i = 0u; i < node.children.size(); ++i) {
        if (node.children[i]) {
            AttachPrebuiltAggRewritesRecursive(context, *node.children[i], eff_tier,
                                               forced_variant, fd_strip_disabled,
                                               child_under_pruned, depth + 1);
        }
    }
    node.phys_plan.prebuilt_case_enum_plan.reset();
    node.phys_plan.prebuilt_fd_stripped_plan.reset();
    const bool keep_bound_scalar_dict =
        node.kind == ExecNodeKind::AGGREGATE && eff_tier == ExecutionTier::Tier2Spec &&
        (forced_variant.empty() || forced_variant == "agg.a3_compressed_preagg") &&
        node.groups.empty() && !node.has_grouping_sets && !node.is_two_stage_gpu_agg &&
        node.phys_plan.agg_dispatch == AggDispatchKind::LocalDictPreAgg &&
        node.phys_plan.prebuilt_scalar_dict_plan != nullptr;
    if (!keep_bound_scalar_dict) {
        node.phys_plan.prebuilt_scalar_dict_plan.reset();
        if (node.kind == ExecNodeKind::AGGREGATE && node.groups.empty() &&
            node.phys_plan.agg_dispatch == AggDispatchKind::LocalDictPreAgg) {
            node.phys_plan.agg_dispatch = AggDispatchKind::StandardAgg;
            if (node.phys_plan.agg_strategy == AggStrategy::TwoStageCompressed) {
                node.phys_plan.agg_strategy = AggStrategy::UngroupedFast;
            }
            node.phys_plan.aot_gate_class = ClassifyAotGateClass(node.phys_plan);
        }
    }
    const bool allow_bound_composite =
        node.kind == ExecNodeKind::AGGREGATE &&
        !node.has_grouping_sets && !node.has_extended_aggs && !node.is_two_stage_gpu_agg &&
        node.phys_plan.agg_dispatch == AggDispatchKind::CompositeCountDistinct;
    if (allow_bound_composite) {
        const auto existing_comp = GetPrebuiltCompositeCountDistinctPlan(node.phys_plan);
        const bool existing_has_direct =
            existing_comp != nullptr && existing_comp->direct != nullptr;
        const bool existing_is_mandatory =
            existing_has_direct && existing_comp->direct->requires_key_normalization;
        if (!existing_has_direct || (!forced_variant.empty() && !existing_is_mandatory)) {
            auto comp_bundle = forced_variant.empty()
                                   ? BuildPrebuiltCompositeCountDistinctPlan(node)
                                   : BuildMandatoryCompositeCountDistinctPlan(node);
            if (comp_bundle != nullptr && comp_bundle->direct != nullptr) {
                SetPrebuiltCompositeCountDistinctPlan(node.phys_plan, std::move(comp_bundle));
            } else {
                node.phys_plan.prebuilt_composite_distinct_plan.reset();
                node.phys_plan.agg_dispatch = AggDispatchKind::StandardAgg;
                node.phys_plan.aot_gate_class = ClassifyAotGateClass(node.phys_plan);
            }
        }
    } else {
        node.phys_plan.prebuilt_composite_distinct_plan.reset();
        if (node.kind == ExecNodeKind::AGGREGATE &&
            node.phys_plan.agg_dispatch == AggDispatchKind::CompositeCountDistinct) {
            node.phys_plan.agg_dispatch = AggDispatchKind::StandardAgg;
            node.phys_plan.aot_gate_class = ClassifyAotGateClass(node.phys_plan);
        }
    }
    if (node.kind != ExecNodeKind::AGGREGATE || eff_tier != ExecutionTier::Tier2Spec ||
        !forced_variant.empty()) {
        if (node.kind == ExecNodeKind::AGGREGATE &&
            (node.phys_plan.agg_dispatch == AggDispatchKind::CaseEnumAgg ||
             node.phys_plan.agg_dispatch == AggDispatchKind::FdStrippedAgg)) {
            node.phys_plan.agg_dispatch = AggDispatchKind::StandardAgg;
            node.phys_plan.aot_gate_class = ClassifyAotGateClass(node.phys_plan);
        }
        return;
    }

    auto reset_dispatch_to_fallback = [&]() {
        if (node.phys_plan.agg_strategy == AggStrategy::DictLiftedGrouped) {
            node.phys_plan.agg_dispatch = AggDispatchKind::DictLiftedAgg;
        } else if (node.phys_plan.aot_template == AotTemplateId::AggTinyAlu ||
                   node.phys_plan.expr_tier == ExprExecTier::E5WholeStageJit) {
            node.phys_plan.agg_dispatch = AggDispatchKind::FusedExprAgg;
        } else if (node.phys_plan.use_morsel_streaming) {
            node.phys_plan.agg_dispatch = AggDispatchKind::MorselAgg;
        } else {
            node.phys_plan.agg_dispatch = AggDispatchKind::StandardAgg;
        }
    };

    const AggDispatchKind prev_disp = node.phys_plan.agg_dispatch;
    const bool ce_allowed_over_dispatch = (prev_disp != AggDispatchKind::StarJoinAgg);
    std::shared_ptr<PrebuiltCaseEnumAggPlan> ce_plan;
    if (ce_allowed_over_dispatch && !node.is_two_stage_gpu_agg && !node.groups.empty()) {
        std::shared_ptr<PrebuiltCaseEnumAggPlan> cand(new PrebuiltCaseEnumAggPlan());
        bool ok_ce = false;
        try {
            ok_ce = TryBuildCaseEnumRewrittenAggNode(node, false, cand->rewritten_agg,
                                                     cand->key_dicts, context);
        } catch (const Exception &) {
            ok_ce = false;
        }
        if (ok_ce) {
            cand->requires_uncomputed_child =
                !cand->rewritten_agg.children.empty() && !node.children.empty() &&
                cand->rewritten_agg.children[0].get() != node.children[0].get();
            InitDerivedRewriteNodePlan(cand->rewritten_agg, node);
            const bool allow_nested_fd =
                !fd_strip_disabled && prev_disp != AggDispatchKind::ExtendedOrGroupingSets &&
                prev_disp != AggDispatchKind::CompositeCountDistinct;
            if (allow_nested_fd) {
                auto ce_fd = BuildPrebuiltFdBundle(context, cand->rewritten_agg);
                if (ce_fd) {
                    SetPrebuiltFdStrippedAggPlan(cand->rewritten_agg.phys_plan, std::move(ce_fd));
                }
            }
            if (prev_disp == AggDispatchKind::CompositeCountDistinct) {
                auto ce_comp = BuildPrebuiltCompositeCountDistinctPlan(cand->rewritten_agg);
                if (ce_comp) {
                    SetPrebuiltCompositeCountDistinctPlan(cand->rewritten_agg.phys_plan,
                                                          std::move(ce_comp));
                    cand->rewritten_agg.phys_plan.agg_dispatch =
                        AggDispatchKind::CompositeCountDistinct;
                    cand->rewritten_agg.phys_plan.aot_gate_class =
                        ClassifyAotGateClass(cand->rewritten_agg.phys_plan);
                }
            }
            if (cand->requires_uncomputed_child) {
                std::shared_ptr<PrebuiltCaseEnumAggPlan> direct(new PrebuiltCaseEnumAggPlan());
                bool ok_dir = false;
                try {
                    ok_dir = TryBuildCaseEnumRewrittenAggNode(node, true, direct->rewritten_agg,
                                                              direct->key_dicts, context);
                } catch (const Exception &) {
                    ok_dir = false;
                }
                if (ok_dir) {
                    direct->requires_uncomputed_child = false;
                    InitDerivedRewriteNodePlan(direct->rewritten_agg, node);
                    if (prev_disp == AggDispatchKind::CompositeCountDistinct) {
                        auto dir_comp =
                            BuildPrebuiltCompositeCountDistinctPlan(direct->rewritten_agg);
                        if (dir_comp) {
                            SetPrebuiltCompositeCountDistinctPlan(direct->rewritten_agg.phys_plan,
                                                                  std::move(dir_comp));
                            direct->rewritten_agg.phys_plan.agg_dispatch =
                                AggDispatchKind::CompositeCountDistinct;
                            direct->rewritten_agg.phys_plan.aot_gate_class =
                                ClassifyAotGateClass(direct->rewritten_agg.phys_plan);
                        }
                    }
                    cand->direct_only_for_precomp = std::move(direct);
                }
            }
            ce_plan = std::move(cand);
            SetPrebuiltCaseEnumAggPlan(node.phys_plan, ce_plan);
        }
    }

    if (ce_plan) {
        node.phys_plan.agg_dispatch = AggDispatchKind::CaseEnumAgg;
        node.phys_plan.prebuilt_composite_distinct_plan.reset();
    } else if (prev_disp == AggDispatchKind::CaseEnumAgg) {
        reset_dispatch_to_fallback();
    }

    const AggDispatchKind after_ce = node.phys_plan.agg_dispatch;
    const bool fd_allowed_over_dispatch =
        (after_ce == AggDispatchKind::FdStrippedAgg ||
         after_ce == AggDispatchKind::SubtreeMultiAgg ||
         after_ce == AggDispatchKind::TopNAgg ||
         after_ce == AggDispatchKind::StandardAgg ||
         after_ce == AggDispatchKind::FusedExprAgg ||
         after_ce == AggDispatchKind::DictLiftedAgg ||
         after_ce == AggDispatchKind::MorselAgg);
    std::shared_ptr<PrebuiltFdStrippedAggPlan> fd_bundle;
    if (!fd_strip_disabled && fd_allowed_over_dispatch) {
        fd_bundle = BuildPrebuiltFdBundle(context, node);
        if (fd_bundle) {
            SetPrebuiltFdStrippedAggPlan(node.phys_plan, fd_bundle);
        }
    }
    const bool promote_fd_dispatch =
        fd_bundle && (under_pruned_parent ? (fd_bundle->pruned != nullptr)
                                          : (fd_bundle->unpruned != nullptr));
    if (promote_fd_dispatch) {
        node.phys_plan.agg_dispatch = AggDispatchKind::FdStrippedAgg;
    } else if (after_ce == AggDispatchKind::FdStrippedAgg) {
        reset_dispatch_to_fallback();
    }

    if (node.phys_plan.agg_dispatch != prev_disp) {
        node.phys_plan.aot_gate_class = ClassifyAotGateClass(node.phys_plan);
    }
}

} // namespace

void RunGpuPostOptimizerWithTelemetryForDevice(ClientContext &context,
                                               unique_ptr<LogicalOperator> &plan,
                                               int32_t device_id,
                                               GpuPostOptStats *stats_out,
                                               PlanningTelemetry *telemetry_out,
                                               ExecutionTier execution_tier) {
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
        telemetry_out->execution_tier =
            ResolveExecutionTier(context, execution_tier == ExecutionTier::Tier1Base);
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
                                      ExecutionTier execution_tier) {
    RunGpuPostOptimizerWithTelemetryForDevice(context, plan, 0, stats_out, telemetry_out,
                                              execution_tier);
}

void RunGpuPostOptimizer(ClientContext &context,
                         unique_ptr<LogicalOperator> &plan,
                         int32_t device_id,
                         GpuPostOptStats *stats_out) {
    RunGpuPostOptimizerWithTelemetryForDevice(context, plan, device_id, stats_out, nullptr,
                                              ExecutionTier::Tier2Spec);
}

bool RunExecTreePostOptimizerWithTelemetry(ClientContext *context,
                                           ExecNode &root,
                                           int32_t device_id,
                                           ExecutionTier execution_tier,
                                           const std::string &forced_variant,
                                           const std::vector<std::string> &disabled_rules,
                                           GpuPostOptStats *stats_out,
                                           PlanningTelemetry *telemetry_out,
                                           std::string *error_out) {
    GpuPostOptStats local_stats;
    bool eff_tier1 = (execution_tier == ExecutionTier::Tier1Base) ||
                     (ResolveEnvExecutionTier() == ExecutionTier::Tier1Base) ||
                     IsNativeTier1BaseThreadActive();
    const ExecutionTier eff_tier =
        (context != nullptr)
            ? ResolveClientExecutionTier(*context, eff_tier1)
            : (eff_tier1 ? ExecutionTier::Tier1Base : ExecutionTier::Tier2Spec);

    if (IsPostOptDisabledByEnv()) {
        ClearPrebuiltAggRewritesRecursive(root, 0);
        const bool mand_ok = AttachMandatoryCompositeDistinctPlansRecursive(
            root, eff_tier, forced_variant, error_out, 0);
        (void)CompilePhysicalExprPlansForTree(root);
        if (stats_out != nullptr) {
            *stats_out = local_stats;
        }
        return mand_ok;
    }

    PhysicalSelectorInput sel_in;
    sel_in.client_ctx = context;
    sel_in.device_id = device_id;
    sel_in.execution_tier = eff_tier;
    sel_in.forced_variant = forced_variant;
    sel_in.disabled_rules =
        (!disabled_rules.empty() || context == nullptr)
            ? disabled_rules
            : GetCanonicalDisabledRules(*context);
    sel_in.verify_plan_invariants =
        (context != nullptr) && IsVerifyPlanInvariantsEnabled(*context);
    sel_in.stats_feedback_sink = GetDefaultRuntimeStatsSink();

    PhysicalPlanSelectionReport report;
    const bool ok = PhysicalPlanSelector::Select(root, sel_in, report);

    if (report.skip_gpu_over_vram) {
        struct PrecheckRefiner {
            static bool HasSelectiveDescendant(const ExecNode &n, int depth) {
                if (depth > 32) return false;
                if (n.kind == ExecNodeKind::FILTER || n.kind == ExecNodeKind::AGGREGATE ||
                    n.kind == ExecNodeKind::DISTINCT || n.kind == ExecNodeKind::LIMIT ||
                    n.kind == ExecNodeKind::TOP_N || n.kind == ExecNodeKind::DELIM_JOIN ||
                    n.kind == ExecNodeKind::DELIM_GET || n.kind == ExecNodeKind::MATERIALIZED_CTE ||
                    n.kind == ExecNodeKind::CTE_REF) {
                    return true;
                }
                if ((n.kind == ExecNodeKind::SEQ_SCAN ||
                     n.kind == ExecNodeKind::DIRECT_STORAGE_SCAN) &&
                    (!n.expressions.empty() ||
                     (n.table_filters && !n.table_filters->filters.empty()))) {
                    return true;
                }
                for (size_t i = 0u; i < n.children.size(); ++i) {
                    if (n.children[i] && HasSelectiveDescendant(*n.children[i], depth + 1)) {
                        return true;
                    }
                }
                return false;
            }
            static bool Refine(ExecNode &n, bool under_limit, int depth) {
                if (depth > 48) return false;
                const bool next_lim =
                    under_limit ||
                    ((n.kind == ExecNodeKind::LIMIT || n.kind == ExecNodeKind::TOP_N) &&
                     n.has_limit && n.limit_val >= 0);
                bool child_skip = false;
                for (size_t i = 0u; i < n.children.size(); ++i) {
                    if (n.children[i] && Refine(*n.children[i], next_lim, depth + 1)) {
                        child_skip = true;
                    }
                }
                if (n.phys_plan.skip_gpu_over_vram && !child_skip) {
                    bool reduced = (n.kind == ExecNodeKind::ORDER_BY && under_limit);
                    for (size_t i = 0u; !reduced && i < n.children.size(); ++i) {
                        if (n.children[i] && HasSelectiveDescendant(*n.children[i], 0)) {
                            reduced = true;
                        }
                    }
                    if (reduced) {
                        n.phys_plan.skip_gpu_over_vram = false;
                    }
                }
                return n.phys_plan.skip_gpu_over_vram || child_skip;
            }
        };
        if (!PrecheckRefiner::Refine(root, false, 0)) {
            root.phys_plan.skip_gpu_over_vram = false;
            report.skip_gpu_over_vram = false;
            report.telemetry.vram_precheck_skipped = false;
            if (report.host_fallback_reason == "VRAM_PRECHECK_BREAKER_EXCEEDS_BUDGET") {
                report.host_fallback_reason.clear();
            }
            if (report.telemetry.host_fallback_reason == "VRAM_PRECHECK_BREAKER_EXCEEDS_BUDGET") {
                report.telemetry.host_fallback_reason.clear();
            }
            auto &reasons = report.telemetry.host_fallback_reasons;
            reasons.erase(
                std::remove(reasons.begin(), reasons.end(),
                            std::string("VRAM_PRECHECK_BREAKER_EXCEEDS_BUDGET")),
                reasons.end());
        }
    }

    bool final_ok = ok;
    if (ok) {
        // Pre-build & attach CaseEnumAgg and FdStrippedAgg rewrite plans once at plan time
        // so executor/ consumes them directly without runtime AST probing.
        const bool fd_strip_disabled =
            std::find(sel_in.disabled_rules.begin(), sel_in.disabled_rules.end(),
                      std::string("FunctionalDependencyStrip")) != sel_in.disabled_rules.end();
        AttachPrebuiltAggRewritesRecursive(context, root, report.effective_tier, forced_variant,
                                           fd_strip_disabled, false, 0);

        if (!forced_variant.empty()) {
            std::string mand_err;
            if (!AttachMandatoryCompositeDistinctPlansRecursive(
                    root, report.effective_tier, forced_variant, &mand_err, 0, true)) {
                final_ok = false;
                if (error_out != nullptr) {
                    *error_out = mand_err;
                }
            }
        }
    }

    // Pre-compile PhysicalExprPlan once AFTER all logical/structural rewrites complete
    // so every ExecNode carries a 1:1 deterministic expression dispatch plan.
    if (final_ok) {
        std::string expr_plan_err;
        const bool expr_plan_ok = CompilePhysicalExprPlansForTree(root, &expr_plan_err);
        if (!expr_plan_ok) {
            struct AdmittedUncompiledChecker {
                static bool Check(const ExecNode &n, int depth) {
                    if (depth > 128) return false;
                    for (size_t i = 0u; i < n.children.size(); ++i) {
                        if (n.children[i] && Check(*n.children[i], depth + 1)) return true;
                    }
                    if (n.phys_plan.expr_plan && !n.phys_plan.expr_plan->compiled) {
                        for (size_t i = 0u; i < n.phys_plan.expr_plan->root_exprs.size(); ++i) {
                            const auto &cn = n.phys_plan.expr_plan->root_exprs[i];
                            if (cn && CompiledExprTreeHasUnset(*cn) && cn->source_expr != nullptr) {
                                plan::ExprCapabilityOptions cap_opts;
                                cap_opts.reject_volatile = false;
                                if (plan::ClassifyExprGpuCapability(*cn->source_expr, nullptr,
                                                                    cap_opts) !=
                                    plan::ExprGpuCapability::UNSUPPORTED) {
                                    return true;
                                }
                            }
                        }
                    }
                    return false;
                }
            };
            if (AdmittedUncompiledChecker::Check(root, 0)) {
                root.phys_plan.owner_component = OwnerComponent::PlannerLower;
                final_ok = false;
                if (error_out != nullptr) {
                    *error_out = expr_plan_err.empty()
                                     ? std::string("[OWNER:PLANNER_LOWER] Admitted expression failed "
                                                   "PhysicalExprPlan pre-compilation")
                                     : expr_plan_err;
                }
            }
        }
    }

    if (stats_out != nullptr) {
        local_stats.star_zeromat_marked = report.star_zeromat_marked;
        local_stats.sip_pushdowns_marked = report.sip_blooms_selected;
        local_stats.pipeline_stages_sliced = report.pipeline_stages_sliced;
        local_stats.fusion_boundaries_classified = report.fusion_boundaries_classified;
        local_stats.dict_demand_nodes_annotated = report.dict_demand_nodes_annotated;
        CollectPostOptCseAndDagStatsRecursive(root, report.dag_summary, local_stats, 0);
        *stats_out = local_stats;
    }
    if (telemetry_out != nullptr) {
        telemetry_out->planning_us += report.telemetry.planning_us;
        telemetry_out->stats_prop_us = report.telemetry.stats_prop_us;
        telemetry_out->physical_rules_us = report.telemetry.physical_rules_us;
        telemetry_out->selectors_us = report.telemetry.selectors_us;
        telemetry_out->execution_tier = report.effective_tier;
        if (telemetry_out->disabled_rules.empty() && !sel_in.disabled_rules.empty()) {
            telemetry_out->disabled_rules = FormatCanonicalDisabledRules(sel_in.disabled_rules);
        }
        for (size_t i = 0u; i < report.telemetry.fired_rules.size(); ++i) {
            const std::string &r = report.telemetry.fired_rules[i];
            if (!r.empty() &&
                std::find(telemetry_out->fired_rules.begin(),
                          telemetry_out->fired_rules.end(), r) ==
                    telemetry_out->fired_rules.end()) {
                telemetry_out->fired_rules.push_back(r);
            }
        }
        telemetry_out->stages = report.telemetry.stages;
        telemetry_out->vram_precheck_skipped = report.telemetry.vram_precheck_skipped;
        telemetry_out->vram_precheck_us = report.telemetry.vram_precheck_us;
        if (!report.telemetry.host_fallback_reason.empty()) {
            telemetry_out->host_fallback_reason = report.telemetry.host_fallback_reason;
        }
        for (size_t i = 0u; i < report.telemetry.host_fallback_reasons.size(); ++i) {
            const std::string &hr = report.telemetry.host_fallback_reasons[i];
            if (!hr.empty() &&
                std::find(telemetry_out->host_fallback_reasons.begin(),
                          telemetry_out->host_fallback_reasons.end(), hr) ==
                    telemetry_out->host_fallback_reasons.end()) {
                telemetry_out->host_fallback_reasons.push_back(hr);
            }
        }
    }
    if (!ok && error_out != nullptr) {
        *error_out = report.error;
    }
    return final_ok;
}

void RunExecTreePostOptimizer(ExecNode &root,
                              int32_t device_id,
                              GpuPostOptStats *stats_out,
                              ExecutionTier execution_tier,
                              const std::string &forced_variant) {
    std::vector<std::string> empty_disabled;
    (void)RunExecTreePostOptimizerWithTelemetry(nullptr, root, device_id, execution_tier,
                                                forced_variant, empty_disabled, stats_out,
                                                nullptr, nullptr);
}

} // namespace tenzza
} // namespace duckdb
