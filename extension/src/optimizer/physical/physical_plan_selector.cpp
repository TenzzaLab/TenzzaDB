// SPDX-License-Identifier: Apache-2.0
// Metadata cache sizing and fail-closed selector error propagation changes are licensed under LicenseRef-MITNAR-1.0.
// Phase-2 Single-Pass O(N) PhysicalPlanSelector driver:
//   (1) Bottom-up statistics propagation (`PropagatePlanStats`)
//   (2) Rule-Based PhysicalPassManager (4 canonical physical rules)
//   (3) Selectors 1..6 in O(N) (< 300 us median planning_us)
//   (4) Builds `GpuPipelineGraph` (with optional `IRuntimeStatsSink *stats_feedback_sink`)
//       and white-box `PlanningTelemetry` stage summaries.
// Strict -std=c++11; ZERO executor/ includes.

#include "optimizer/physical/physical_plan_selector.hpp"

#include "optimizer/physical/gpu_scheduler_eligibility.hpp"
#include "plan/func_alias_canonical.hpp"

#include "duckdb/common/string_util.hpp"
#include "duckdb/planner/expression/bound_case_expression.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <map>
#include <string>
#include <vector>

namespace duckdb {
namespace tenzza {

namespace {

static const int kMaxBuildDepth = 128;

uint64_t ElapsedMicros(const std::chrono::steady_clock::time_point &t0,
                       const std::chrono::steady_clock::time_point &t1) {
    const int64_t raw = std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
    return (raw >= 0) ? static_cast<uint64_t>(raw) : 0ULL;
}

PipelineBreakerKind ClassifyBreakerKind(ExecNodeKind kind) {
    switch (kind) {
    case ExecNodeKind::COMPARISON_JOIN:
    case ExecNodeKind::ANY_JOIN:
    case ExecNodeKind::CROSS_PRODUCT:
    case ExecNodeKind::DELIM_JOIN:
    case ExecNodeKind::ASOF_JOIN:
        return PipelineBreakerKind::HashJoinBuild;
    case ExecNodeKind::AGGREGATE:
    case ExecNodeKind::DISTINCT:
        return PipelineBreakerKind::HashAggregate;
    case ExecNodeKind::ORDER_BY:
    case ExecNodeKind::TOP_N:
        return PipelineBreakerKind::SortOrTopN;
    case ExecNodeKind::WINDOW:
        return PipelineBreakerKind::WindowPartition;
    case ExecNodeKind::MATERIALIZED_CTE:
        return PipelineBreakerKind::CteMaterialize;
    case ExecNodeKind::SET_OP:
        return PipelineBreakerKind::SetOpMaterialize;
    default:
        return PipelineBreakerKind::None;
    }
}

std::string DescribeNodeStrategy(const ExecNode &node) {
    if (!node.phys_plan.selected_variant.empty()) {
        return node.phys_plan.selected_variant;
    }
    switch (node.kind) {
    case ExecNodeKind::AGGREGATE:
    case ExecNodeKind::DISTINCT:
        return AggStrategyToName(node.phys_plan.agg_strategy);
    case ExecNodeKind::COMPARISON_JOIN:
    case ExecNodeKind::ANY_JOIN:
    case ExecNodeKind::CROSS_PRODUCT:
    case ExecNodeKind::DELIM_JOIN:
    case ExecNodeKind::ASOF_JOIN:
        return JoinStrategyToName(node.phys_plan.join_strategy);
    case ExecNodeKind::TOP_N:
    case ExecNodeKind::ORDER_BY:
        return SortStrategyToName(node.phys_plan.sort_strategy);
    case ExecNodeKind::WINDOW:
        return WindowStrategyToName(node.phys_plan.window_strategy);
    default:
        return ExecNodeKindToShortName(node.kind);
    }
}

struct StageBuildBucket {
    GpuPipelineStage stage;
    StageExplainTelemetry telemetry;
    bool has_primary_op;
    bool has_breaker_op;

    StageBuildBucket() : has_primary_op(false), has_breaker_op(false) {}
};

void CollectStagesAndMarkSelectedRecursive(ExecNode &node,
                                           std::map<uint32_t, StageBuildBucket> &stages_map,
                                           std::vector<PipelineBreaker> &breakers,
                                           uint32_t &next_breaker_id,
                                           int depth) {
    if (depth > kMaxBuildDepth) {
        return;
    }

    node.phys_plan.cost_selected = true;
    node.phys_plan.owner_component = OwnerComponent::OptimizerRoute;
    node.phys_plan.aot_gate_class = ClassifyAotGateClass(node.phys_plan);
    const uint32_t sid =
        (node.phys_plan.pipeline_stage_id > 0u) ? node.phys_plan.pipeline_stage_id : 1u;

    StageBuildBucket &bucket = stages_map[sid];
    bucket.stage.stage_id = sid;
    bucket.stage.nodes.push_back(&node);
    bucket.stage.physical_nodes.push_back(&node.phys_plan);
    bucket.stage.supports_morsel_streaming =
        bucket.stage.supports_morsel_streaming || node.phys_plan.use_morsel_streaming;
    if (node.phys_plan.gpu_sched_route != GpuSchedulerRouteKind::CpuOnly) {
        bucket.stage.gpu_sched_route = node.phys_plan.gpu_sched_route;
        bucket.stage.gpu_sched_supports_spill =
            bucket.stage.gpu_sched_supports_spill || node.phys_plan.gpu_sched_supports_spill;
        bucket.stage.gpu_sched_ineligible_reason.clear();
    } else if (bucket.stage.gpu_sched_route == GpuSchedulerRouteKind::CpuOnly &&
               bucket.stage.gpu_sched_ineligible_reason.empty() &&
               !node.phys_plan.gpu_sched_ineligible_reason.empty()) {
        bucket.stage.gpu_sched_ineligible_reason = node.phys_plan.gpu_sched_ineligible_reason;
    }
    if (node.phys_plan.estimated_rows > bucket.stage.estimated_rows) {
        bucket.stage.estimated_rows = node.phys_plan.estimated_rows;
    }
    if (node.phys_plan.estimated_vram_bytes > bucket.stage.estimated_vram_bytes) {
        bucket.stage.estimated_vram_bytes = node.phys_plan.estimated_vram_bytes;
    }

    const PipelineBreakerKind bk = ClassifyBreakerKind(node.kind);
    if (bk != PipelineBreakerKind::None && bucket.stage.sink_breaker == PipelineBreakerKind::None) {
        bucket.stage.sink_breaker = bk;
    }

    // Preserve the stage sink breaker (first breaker seen in top-down walk) so fused
    // child joins do not overwrite the stage sink's op_summary / chosen_strategy.
    const bool is_breaker = (bk != PipelineBreakerKind::None);
    const bool is_more_primary =
        !bucket.has_primary_op ||
        (!bucket.has_breaker_op &&
         (is_breaker || bucket.telemetry.op_summary == "SEQ_SCAN" ||
          bucket.telemetry.op_summary == "DIRECT_STORAGE_SCAN"));
    if (is_more_primary) {
        bucket.has_primary_op = true;
        if (is_breaker) {
            bucket.has_breaker_op = true;
        }
        bucket.telemetry.stage_id = sid;
        bucket.telemetry.op_summary = ExecNodeKindToShortName(node.kind);
        bucket.telemetry.chosen_strategy = DescribeNodeStrategy(node);
        bucket.telemetry.expr_tier =
            ExprExecTierToLabel(node.phys_plan.expr_tier, node.phys_plan.selected_variant);
        bucket.telemetry.aot_template = AotTemplateIdToName(node.phys_plan.aot_template);
        bucket.telemetry.fusion_kind = FusionBoundaryPlanKindToName(node.phys_plan.fusion_kind);
        bucket.telemetry.breaker_kind = PipelineBreakerKindToName(
            (bk != PipelineBreakerKind::None) ? bk : bucket.stage.sink_breaker);
        bucket.telemetry.estimated_rows =
            node.est_stats.populated ? node.est_stats.est_rows : node.phys_plan.estimated_rows;
        bucket.telemetry.estimated_ndv = node.est_stats.populated ? node.est_stats.est_ndv : 0ULL;
        bucket.telemetry.estimated_vram_bytes = node.phys_plan.estimated_vram_bytes;
    }

    for (size_t c = 0u; c < node.children.size(); ++c) {
        if (!node.children[c]) {
            continue;
        }
        ExecNode &child = *node.children[c];
        const uint32_t child_sid =
            (child.phys_plan.pipeline_stage_id > 0u) ? child.phys_plan.pipeline_stage_id : 1u;
        if (child_sid != sid) {
            if (std::find(bucket.stage.upstream_stage_ids.begin(),
                          bucket.stage.upstream_stage_ids.end(),
                          child_sid) == bucket.stage.upstream_stage_ids.end()) {
                bucket.stage.upstream_stage_ids.push_back(child_sid);
            }
            PipelineBreaker br;
            br.breaker_id = ++next_breaker_id;
            br.producer_stage_id = child_sid;
            br.consumer_stage_id = sid;
            br.kind = (ClassifyBreakerKind(child.kind) != PipelineBreakerKind::None)
                          ? ClassifyBreakerKind(child.kind)
                          : ((bk != PipelineBreakerKind::None) ? bk
                                                               : PipelineBreakerKind::RootResult);
            br.estimated_rows = child.phys_plan.estimated_rows;
            br.estimated_bytes = child.phys_plan.estimated_vram_bytes;
            br.aqe_checkpoint_enabled =
                child.phys_plan.aqe_fallback.allow_hash_partition_fallback ||
                child.phys_plan.aqe_fallback.allow_side_swap ||
                child.phys_plan.aqe_fallback.allow_runtime_sip;
            breakers.push_back(br);
        }
        CollectStagesAndMarkSelectedRecursive(child, stages_map, breakers, next_breaker_id,
                                              depth + 1);
    }
}

void AppendUniqueStr(std::vector<std::string> &dst, const std::string &val) {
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

bool IsBoundedCalendarClockType(const LogicalType &t) {
    switch (t.id()) {
    case LogicalTypeId::DATE:
    case LogicalTypeId::TIME:
    case LogicalTypeId::TIME_TZ:
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_SEC:
    case LogicalTypeId::TIMESTAMP_MS:
    case LogicalTypeId::TIMESTAMP_NS:
    case LogicalTypeId::TIMESTAMP_TZ:
        return true;
    default:
        return false;
    }
}

bool TryResolveSmallBoundedExtractBound(const std::string &part_lower, uint64_t &bound_out) {
    if (part_lower == "quarter" || part_lower == "qtr" || part_lower == "quarters") {
        bound_out = 5ULL; // 4 quarters + NULL
        return true;
    }
    if (part_lower == "dow" || part_lower == "dayofweek" || part_lower == "isodow") {
        bound_out = 8ULL; // 7 days + NULL
        return true;
    }
    if (part_lower == "month" || part_lower == "mon" || part_lower == "months") {
        bound_out = 13ULL; // 12 months + NULL
        return true;
    }
    if (part_lower == "hour" || part_lower == "hours") {
        bound_out = 26ULL; // 0..24 (TIME '24:00:00' == 24) + NULL
        return true;
    }
    if (part_lower == "day" || part_lower == "days" || part_lower == "dayofmonth") {
        bound_out = 32ULL; // 31 days + NULL
        return true;
    }
    if (part_lower == "week" || part_lower == "wk" || part_lower == "weeks" ||
        part_lower == "weekofyear") {
        bound_out = 55ULL; // up to 54 weeks + NULL
        return true;
    }
    if (part_lower == "minute" || part_lower == "min" || part_lower == "minutes" ||
        part_lower == "second" || part_lower == "sec" || part_lower == "seconds") {
        bound_out = 61ULL; // 60 units + NULL
        return true;
    }
    if (part_lower == "doy" || part_lower == "dayofyear") {
        bound_out = 367ULL; // 366 days + NULL
        return true;
    }
    return false;
}

const ColumnStatSummary *FindColStatForExpr(const Expression &expr, const ExecNode *child) {
    if (child == nullptr) return nullptr;
    const size_t n = child->est_stats.col_stats.size();
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr.Cast<BoundColumnRefExpression>();
        if (cr.depth != 0) return nullptr;
        for (size_t i = 0u; i < child->output_bindings.size() && i < n; ++i) {
            if (child->output_bindings[i] == cr.binding) return &child->est_stats.col_stats[i];
        }
    } else if (expr.GetExpressionClass() == ExpressionClass::BOUND_REF) {
        const idx_t idx = expr.Cast<BoundReferenceExpression>().index;
        if (idx < n) return &child->est_stats.col_stats[static_cast<size_t>(idx)];
    }
    return nullptr;
}

DataFeatureTrust CombineNonUnverifiedTrust(DataFeatureTrust a, DataFeatureTrust b) {
    if (a == DataFeatureTrust::UnverifiedEstimate || b == DataFeatureTrust::UnverifiedEstimate) {
        return DataFeatureTrust::UnverifiedEstimate;
    }
    if (a == DataFeatureTrust::BuildSideMeasured || b == DataFeatureTrust::BuildSideMeasured) {
        return DataFeatureTrust::BuildSideMeasured;
    }
    if (a == DataFeatureTrust::StorageMetadataExact ||
        b == DataFeatureTrust::StorageMetadataExact) {
        return DataFeatureTrust::StorageMetadataExact;
    }
    return DataFeatureTrust::HardDomainBound;
}

void SuppressSkipOverVramOnGpuSchedNodesRec(ExecNode &node, int depth) {
    if (depth > kMaxBuildDepth) {
        return;
    }
    if (node.phys_plan.gpu_sched_route != GpuSchedulerRouteKind::CpuOnly) {
        node.phys_plan.skip_gpu_over_vram = false;
    }
    for (size_t i = 0u; i < node.children.size(); ++i) {
        if (node.children[i]) {
            SuppressSkipOverVramOnGpuSchedNodesRec(*node.children[i], depth + 1);
        }
    }
}

bool TreeHasAnySkipOverVramRec(const ExecNode &node, int depth) {
    if (depth > kMaxBuildDepth) {
        return false;
    }
    if (node.phys_plan.skip_gpu_over_vram) {
        return true;
    }
    for (size_t i = 0u; i < node.children.size(); ++i) {
        if (node.children[i] && TreeHasAnySkipOverVramRec(*node.children[i], depth + 1)) {
            return true;
        }
    }
    return false;
}

} // namespace

bool IsDataFeatureDependentPlan(const PhysicalNodePlan &plan) {
    if (plan.selected_variant == "agg.a1_smem_direct" ||
        plan.selected_variant == "agg.a2_smem_spill" ||
        plan.selected_variant == "agg.a7_bloom_topk" ||
        plan.agg_dispatch == AggDispatchKind::StarJoinAgg ||
        plan.agg_dispatch == AggDispatchKind::LocalDictPreAgg) {
        return true;
    }
    if (plan.join_strategy == JoinStrategy::HashJoinZeroMatStar ||
        plan.join_strategy == JoinStrategy::HashJoinSipPushdown ||
        plan.join_dispatch == JoinDispatchKind::ZeroMatStar ||
        plan.join_dispatch == JoinDispatchKind::SipHash ||
        plan.use_sip_bloom) {
        return true;
    }
    return false;
}

AotGateClass ClassifyAotGateClass(const PhysicalNodePlan &plan) {
    if (IsDataFeatureDependentPlan(plan)) {
        return AotGateClass::DataFeatureDependent;
    }
    return ClassifyAotTemplateGateClass(plan.aot_template);
}

DataFeatureTrust ResolveExprDataFeatureTrust(const Expression &expr,
                                             const ExecNode *child,
                                             uint64_t *proven_bound_out) {
    if (proven_bound_out != nullptr) *proven_bound_out = 0ULL;

    const ExpressionClass cls = expr.GetExpressionClass();
    // 1. Literal constant expression (domain cardinality <= 1).
    if (cls == ExpressionClass::BOUND_CONSTANT) {
        if (proven_bound_out != nullptr) *proven_bound_out = 1ULL;
        return DataFeatureTrust::HardDomainBound;
    }

    // 2. Exact finite mathematical SQL type domains (BOOL -> 3, TINYINT/UTINYINT -> 257).
    uint64_t type_dom = 0ULL;
    if (TryResolveHardDomainTypeBound(expr.return_type, type_dom)) {
        const ColumnStatSummary *cs = FindColStatForExpr(expr, child);
        if (cs != nullptr && cs->ndv_trust != DataFeatureTrust::UnverifiedEstimate &&
            cs->exact_ndv_upper_bound > 0ULL && cs->exact_ndv_upper_bound < type_dom) {
            type_dom = cs->exact_ndv_upper_bound;
        }
        if (proven_bound_out != nullptr) *proven_bound_out = type_dom;
        return DataFeatureTrust::HardDomainBound;
    }

    // 3. CASE expression whose THEN/ELSE results are all literal constants.
    if (cls == ExpressionClass::BOUND_CASE) {
        const BoundCaseExpression &ce = expr.Cast<BoundCaseExpression>();
        bool all_const = !ce.case_checks.empty();
        for (size_t i = 0u; all_const && i < ce.case_checks.size(); ++i) {
            if (!ce.case_checks[i].then_expr ||
                ce.case_checks[i].then_expr->GetExpressionClass() !=
                    ExpressionClass::BOUND_CONSTANT) {
                all_const = false;
            }
        }
        if (all_const && ce.else_expr &&
            ce.else_expr->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
            all_const = false;
        }
        if (all_const) {
            if (proven_bound_out != nullptr) {
                *proven_bound_out = static_cast<uint64_t>(ce.case_checks.size()) + 1ULL;
            }
            return DataFeatureTrust::HardDomainBound;
        }
    }

    // 4. Small bounded EXTRACT / date_part functions (SC-08 CanonicalFuncName compliant).
    //    Require exact arity AND bounded calendar/clock temporal operand (explicitly excluding INTERVAL).
    if (cls == ExpressionClass::BOUND_FUNCTION) {
        const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
        const std::string cname = CanonicalFuncName(fn);
        uint64_t part_bound = 0ULL;
        if (cname != "extract" && cname != "date_part" && fn.children.size() == 1u &&
            fn.children[0] && IsBoundedCalendarClockType(fn.children[0]->return_type) &&
            TryResolveSmallBoundedExtractBound(cname, part_bound)) {
            if (proven_bound_out != nullptr) *proven_bound_out = part_bound;
            return DataFeatureTrust::HardDomainBound;
        }
        if ((cname == "extract" || cname == "date_part") && fn.children.size() == 2u &&
            fn.children[0] && fn.children[1] &&
            IsBoundedCalendarClockType(fn.children[1]->return_type) &&
            fn.children[0]->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
            const BoundConstantExpression &part_ce =
                fn.children[0]->Cast<BoundConstantExpression>();
            if (!part_ce.value.IsNull() && part_ce.value.type().id() == LogicalTypeId::VARCHAR) {
                const std::string pl = StringUtil::Lower(part_ce.value.ToString());
                if (TryResolveSmallBoundedExtractBound(pl, part_bound)) {
                    if (proven_bound_out != nullptr) *proven_bound_out = part_bound;
                    return DataFeatureTrust::HardDomainBound;
                }
            }
        }
    }

    // 5. Cast over an already bounded expression preserves an upper bound (+1 for TRY_CAST NULL).
    if (cls == ExpressionClass::BOUND_CAST) {
        const BoundCastExpression &bc = expr.Cast<BoundCastExpression>();
        if (bc.child) {
            uint64_t sub_bound = 0ULL;
            const DataFeatureTrust sub_t =
                ResolveExprDataFeatureTrust(*bc.child, child, &sub_bound);
            if (sub_t != DataFeatureTrust::UnverifiedEstimate) {
                if (proven_bound_out != nullptr) {
                    *proven_bound_out =
                        (bc.try_cast && sub_bound < std::numeric_limits<uint64_t>::max())
                            ? (sub_bound + 1ULL)
                            : sub_bound;
                }
                return sub_t;
            }
        }
    }

    // 6. Direct column reference inheriting ColumnStatSummary trust.
    const ColumnStatSummary *cs = FindColStatForExpr(expr, child);
    if (cs != nullptr && cs->ndv_trust != DataFeatureTrust::UnverifiedEstimate) {
        uint64_t ub = cs->exact_ndv_upper_bound;
        if (ub == 0ULL && cs->has_exact_storage_dict_bound && cs->exact_storage_dict_size > 0ULL) {
            ub = cs->exact_storage_dict_size;
        }
        if (ub == 0ULL && cs->has_distinct_count) {
            ub = cs->distinct_count;
        }
        if (proven_bound_out != nullptr) *proven_bound_out = ub;
        return cs->ndv_trust;
    }

    return DataFeatureTrust::UnverifiedEstimate;
}

DataFeatureTrust ResolveDataFeatureTrust(const ExecNode &node, uint64_t *proven_bound_out) {
    if (proven_bound_out != nullptr) *proven_bound_out = 0ULL;

    // Measured runtime AQE breaker feedback is always BuildSideMeasured.
    if (node.est_stats.populated && node.est_stats.from_runtime_aqe) {
        if (proven_bound_out != nullptr) {
            *proven_bound_out = (node.est_stats.est_ndv > 0ULL) ? node.est_stats.est_ndv
                                                                : node.est_stats.est_rows;
        }
        return DataFeatureTrust::BuildSideMeasured;
    }

    const ExecNode *child0 =
        (!node.children.empty() && node.children[0]) ? node.children[0].get() : nullptr;

    if (node.kind == ExecNodeKind::AGGREGATE) {
        if (node.groups.empty() && !node.has_grouping_sets) {
            if (node.phys_plan.agg_dispatch == AggDispatchKind::LocalDictPreAgg) {
                return DataFeatureTrust::UnverifiedEstimate;
            }
            if (proven_bound_out != nullptr) *proven_bound_out = 1ULL;
            return DataFeatureTrust::HardDomainBound;
        }
        if (node.groups.empty()) {
            return DataFeatureTrust::UnverifiedEstimate;
        }
        DataFeatureTrust combined = DataFeatureTrust::HardDomainBound;
        uint64_t prod_bound = 1ULL;
        const uint64_t max_u64 = std::numeric_limits<uint64_t>::max();
        for (size_t g = 0u; g < node.groups.size(); ++g) {
            if (!node.groups[g]) return DataFeatureTrust::UnverifiedEstimate;
            uint64_t key_bound = 0ULL;
            DataFeatureTrust kt =
                ResolveExprDataFeatureTrust(*node.groups[g], child0, &key_bound);
            if (kt == DataFeatureTrust::UnverifiedEstimate &&
                g < node.est_stats.col_stats.size() &&
                node.est_stats.col_stats[g].ndv_trust != DataFeatureTrust::UnverifiedEstimate) {
                kt = node.est_stats.col_stats[g].ndv_trust;
                key_bound = (node.est_stats.col_stats[g].exact_ndv_upper_bound > 0ULL)
                                ? node.est_stats.col_stats[g].exact_ndv_upper_bound
                                : node.est_stats.col_stats[g].distinct_count;
            }
            if (kt == DataFeatureTrust::UnverifiedEstimate) {
                return DataFeatureTrust::UnverifiedEstimate;
            }
            combined = CombineNonUnverifiedTrust(combined, kt);
            if (key_bound == 0ULL) {
                prod_bound = 0ULL;
            } else if (prod_bound > 0ULL) {
                if (prod_bound > max_u64 / key_bound) {
                    return DataFeatureTrust::UnverifiedEstimate;
                }
                prod_bound *= key_bound;
            }
        }
        if (proven_bound_out != nullptr) *proven_bound_out = prod_bound;
        return combined;
    }

    if (node.kind == ExecNodeKind::DISTINCT) {
        if (node.expressions.empty()) {
            return DataFeatureTrust::UnverifiedEstimate;
        }
        DataFeatureTrust combined = DataFeatureTrust::HardDomainBound;
        uint64_t prod_bound = 1ULL;
        const uint64_t max_u64 = std::numeric_limits<uint64_t>::max();
        for (size_t i = 0u; i < node.expressions.size(); ++i) {
            if (!node.expressions[i]) return DataFeatureTrust::UnverifiedEstimate;
            uint64_t key_bound = 0ULL;
            const DataFeatureTrust kt =
                ResolveExprDataFeatureTrust(*node.expressions[i], child0, &key_bound);
            if (kt == DataFeatureTrust::UnverifiedEstimate) {
                return DataFeatureTrust::UnverifiedEstimate;
            }
            combined = CombineNonUnverifiedTrust(combined, kt);
            if (key_bound > 0ULL && prod_bound > 0ULL) {
                if (prod_bound > max_u64 / key_bound) {
                    return DataFeatureTrust::UnverifiedEstimate;
                }
                prod_bound *= key_bound;
            }
        }
        if (proven_bound_out != nullptr) *proven_bound_out = prod_bound;
        return combined;
    }

    if (node.kind == ExecNodeKind::COMPARISON_JOIN || node.kind == ExecNodeKind::ANY_JOIN ||
        node.kind == ExecNodeKind::CROSS_PRODUCT || node.kind == ExecNodeKind::DELIM_JOIN ||
        node.kind == ExecNodeKind::ASOF_JOIN) {
        if (node.children.size() < 2u || !node.children[0] || !node.children[1]) {
            return DataFeatureTrust::UnverifiedEstimate;
        }
        const bool build_is_left =
            node.phys_plan.swap_join_sides ||
            node.join_type == JoinType::RIGHT ||
            node.join_type == JoinType::RIGHT_SEMI ||
            node.join_type == JoinType::RIGHT_ANTI;
        const ExecNode &build_child = build_is_left ? *node.children[0] : *node.children[1];
        if (build_child.est_stats.populated && build_child.est_stats.from_runtime_aqe) {
            if (proven_bound_out != nullptr) *proven_bound_out = build_child.est_stats.est_rows;
            return DataFeatureTrust::BuildSideMeasured;
        }
        if (build_child.est_stats.populated &&
            build_child.est_stats.row_count_trust != DataFeatureTrust::UnverifiedEstimate) {
            if (proven_bound_out != nullptr) {
                *proven_bound_out = (build_child.est_stats.exact_row_upper_bound > 0ULL)
                                        ? build_child.est_stats.exact_row_upper_bound
                                        : build_child.est_stats.est_rows;
            }
            return build_child.est_stats.row_count_trust;
        }
        return DataFeatureTrust::UnverifiedEstimate;
    }

    if (node.est_stats.populated &&
        node.est_stats.row_count_trust != DataFeatureTrust::UnverifiedEstimate) {
        if (proven_bound_out != nullptr) {
            *proven_bound_out = (node.est_stats.exact_row_upper_bound > 0ULL)
                                    ? node.est_stats.exact_row_upper_bound
                                    : node.est_stats.est_rows;
        }
        return node.est_stats.row_count_trust;
    }
    return DataFeatureTrust::UnverifiedEstimate;
}

bool PhysicalPlanSelector::Select(ExecNode &root,
                                  const PhysicalSelectorInput &in,
                                  PhysicalPlanSelectionReport &out) {
    const std::chrono::steady_clock::time_point t_total_start = std::chrono::steady_clock::now();
    out = PhysicalPlanSelectionReport();

    // Resolve single effective ExecutionTier for the entire planning invocation.
    ExecutionTier eff_tier = in.execution_tier;
    if (in.execution_tier == ExecutionTier::Tier1Base ||
        ResolveEnvExecutionTier() == ExecutionTier::Tier1Base) {
        eff_tier = ExecutionTier::Tier1Base;
    } else if (in.client_ctx != nullptr) {
        eff_tier = ResolveClientExecutionTier(*in.client_ctx, false);
    }
    out.effective_tier = eff_tier;
    out.telemetry.execution_tier = eff_tier;

    // Centralized fail-closed forced_variant gate before running selection passes.
    if (!in.forced_variant.empty()) {
        std::string val_err;
        if (!physical_selectors::ValidateForcedVariantForTier(in.forced_variant, eff_tier,
                                                              val_err)) {
            out.ok = false;
            out.error = val_err;
            out.total_planning_us = ElapsedMicros(t_total_start, std::chrono::steady_clock::now());
            out.telemetry.planning_us = std::max<uint64_t>(1ULL, out.total_planning_us);
            return false;
        }
    }

    const GpuHardwareCostProfile hw =
        in.hw_explicit ? in.hw : QueryGpuHardwareCostProfile(in.device_id);

    // ------------------------------------------------------------------------
    // Step 1: Bottom-up O(N) Statistics Propagation
    // ------------------------------------------------------------------------
    {
        const std::chrono::steady_clock::time_point t1 = std::chrono::steady_clock::now();
        // Share the provider's bounded capacity. A smaller per-selector
        // limit can evict an entire wide projection on each sequential pass.
        static const ColumnStatsProvider kDefaultStatsProvider;
        const ColumnStatsProvider &provider =
            (in.stats_provider != nullptr) ? *in.stats_provider : kDefaultStatsProvider;
        if (in.runtime_stats_cache == nullptr) {
            RegisterDefaultRuntimeStatsSink(&RuntimeStatsCache::Instance());
        }
        const RuntimeStatsCache &rt_cache = (in.runtime_stats_cache != nullptr)
                                                ? *in.runtime_stats_cache
                                                : RuntimeStatsCache::Instance();

        PropagatePlanStats(in.client_ctx, root, provider, rt_cache);
        out.stats_prop_us = ElapsedMicros(t1, std::chrono::steady_clock::now());
    }

    // ------------------------------------------------------------------------
    // Step 2: Rule-Based PhysicalPassManager (4 canonical physical rules)
    // ------------------------------------------------------------------------
    bool dict_propagation_disabled = false;
    {
        const std::chrono::steady_clock::time_point t2 = std::chrono::steady_clock::now();
        PhysicalPassManager pm = PhysicalPassManager::CreateDefault();
        PhysicalOptContext phys_ctx(hw);
        phys_ctx.client_ctx = in.client_ctx;
        phys_ctx.device_id = in.device_id;
        phys_ctx.execution_tier = eff_tier;
        phys_ctx.disabled_rules = in.disabled_rules;
        phys_ctx.verify_plan_invariants = in.verify_plan_invariants;
        phys_ctx.dag_summary_out = &out.dag_summary;

        (void)pm.Run(root, phys_ctx, &out.telemetry);
        dict_propagation_disabled =
            (std::find(phys_ctx.disabled_rules.begin(), phys_ctx.disabled_rules.end(), std::string("DictPropagation")) != phys_ctx.disabled_rules.end());
        out.physical_rules_us = ElapsedMicros(t2, std::chrono::steady_clock::now());
    }

    // ------------------------------------------------------------------------
    // Step 3: All 6 Targeted O(N) Cost-Based Selectors
    // ------------------------------------------------------------------------
    {
        const std::chrono::steady_clock::time_point t3 = std::chrono::steady_clock::now();
        out.effective_vram_budget_bytes =
            EffectiveQueryVramBudgetBytes(hw, in.live_vram_budget_bytes);

        physical_selectors::RunSelector1JoinOrderAndResidualGroup(root, hw, eff_tier, out,
                                                                  in.client_ctx);
        physical_selectors::RunSelector2JoinStrategyAndSip(root, hw, eff_tier, in.forced_variant,
                                                           out, in.client_ctx);
        if (out.ok) {
            physical_selectors::RunSelector3AggStrategyAndAqe(in.client_ctx, in.device_id, root, hw,
                                                              eff_tier, in.forced_variant,
                                                              out.dag_summary, out);
        }
        if (!out.ok || !physical_selectors::RunSelector4ExecTierAndAot(
                           root, hw, eff_tier, in.forced_variant, out)) {
            out.ok = false;
            out.selectors_us = ElapsedMicros(t3, std::chrono::steady_clock::now());
            out.total_planning_us = ElapsedMicros(t_total_start, std::chrono::steady_clock::now());
            out.telemetry.stats_prop_us = out.stats_prop_us;
            out.telemetry.physical_rules_us = out.physical_rules_us;
            out.telemetry.selectors_us = out.selectors_us;
            out.telemetry.planning_us = std::max<uint64_t>(1ULL, out.total_planning_us);
            return false;
        }
        physical_selectors::RunSelector5FusionBoundary(root, hw, eff_tier, in.forced_variant,
                                                       out.dag_summary, dict_propagation_disabled,
                                                       out);
        physical_selectors::RunSelector6MorselAndVramPrecheck(root, hw, eff_tier,
                                                              in.live_vram_budget_bytes, out);
        if (!out.ok) {
            out.selectors_us = ElapsedMicros(t3, std::chrono::steady_clock::now());
            out.total_planning_us = ElapsedMicros(t_total_start, std::chrono::steady_clock::now());
            out.telemetry.stats_prop_us = out.stats_prop_us;
            out.telemetry.physical_rules_us = out.physical_rules_us;
            out.telemetry.selectors_us = out.selectors_us;
            out.telemetry.planning_us = std::max<uint64_t>(1ULL, out.total_planning_us);
            return false;
        }

        // Static GPU-Based Scheduler eligibility classification ([OWNER:OPTIMIZER_ROUTE]),
        // identical under both Tier1Base (DS=1) and Tier2Spec (DS=0).
        (void)ClassifyGpuSchedulerEligibility(in.client_ctx, root, out.effective_vram_budget_bytes);

        // Tight-VRAM Precheck Suppression: when a routed subtree is eligible for GpuScheduler
        // and the session scheduler policy is NOT explicitly CPU, clear skip_gpu_over_vram so
        // tight VRAM budgets (e.g. 256 MiB) do not prematurely reject GPU execution before
        // AqeRuntimeDriver routes it to GpuScheduler's bounded slab pool.
        if (SubtreeHasGpuSchedulerRoute(root)) {
            const TenzzaSchedulerPolicy sched_policy =
                (in.client_ctx != nullptr)
                    ? ResolveTenzzaSchedulerPolicy(*in.client_ctx)
                    : ResolveEnvTenzzaSchedulerPolicy();
            const bool allow_vram_precheck_suppress =
                (sched_policy != TenzzaSchedulerPolicy::CPU);
            if (allow_vram_precheck_suppress) {
                SuppressSkipOverVramOnGpuSchedNodesRec(root, 0);
                if (!TreeHasAnySkipOverVramRec(root, 0)) {
                    out.skip_gpu_over_vram = false;
                    out.telemetry.vram_precheck_skipped = false;
                    if (out.host_fallback_reason == "VRAM_PRECHECK_BREAKER_EXCEEDS_BUDGET") {
                        out.host_fallback_reason.clear();
                    }
                    if (out.telemetry.host_fallback_reason ==
                        "VRAM_PRECHECK_BREAKER_EXCEEDS_BUDGET") {
                        out.telemetry.host_fallback_reason.clear();
                    }
                }
            }
        }

        // Assemble GpuPipelineGraph (with stats_feedback_sink) & stage white-box telemetry.
        std::map<uint32_t, StageBuildBucket> stages_map;
        std::vector<PipelineBreaker> breakers;
        uint32_t next_breaker_id = 0u;
        CollectStagesAndMarkSelectedRecursive(root, stages_map, breakers, next_breaker_id, 0);

        out.pipeline_graph.stages.clear();
        out.pipeline_graph.breakers = std::move(breakers);
        out.pipeline_graph.root_stage_id =
            (root.phys_plan.pipeline_stage_id > 0u) ? root.phys_plan.pipeline_stage_id : 1u;
        out.pipeline_graph.total_estimated_vram_bytes = out.total_working_set_bytes;
        out.pipeline_graph.execution_tier = eff_tier;
        out.pipeline_graph.gpu_sched_route = root.phys_plan.gpu_sched_route;
        out.pipeline_graph.gpu_sched_supports_spill = root.phys_plan.gpu_sched_supports_spill;
        out.pipeline_graph.gpu_sched_ineligible_reason =
            root.phys_plan.gpu_sched_ineligible_reason;
        out.pipeline_graph.stats_feedback_sink = in.stats_feedback_sink;

        out.telemetry.stages.clear();
        for (std::map<uint32_t, StageBuildBucket>::iterator it = stages_map.begin();
             it != stages_map.end(); ++it) {
            if (it->second.stage.stage_id == out.pipeline_graph.root_stage_id &&
                it->second.stage.sink_breaker == PipelineBreakerKind::None) {
                it->second.stage.sink_breaker = PipelineBreakerKind::RootResult;
                it->second.telemetry.breaker_kind =
                    PipelineBreakerKindToName(PipelineBreakerKind::RootResult);
            }
            it->second.stage.description =
                it->second.telemetry.op_summary + ":" + it->second.telemetry.chosen_strategy;
            out.pipeline_graph.stages.push_back(std::move(it->second.stage));
            out.telemetry.stages.push_back(std::move(it->second.telemetry));
        }

        if (!out.host_fallback_reason.empty()) {
            AppendUniqueStr(out.telemetry.host_fallback_reasons, out.host_fallback_reason);
        }

        out.selectors_us = ElapsedMicros(t3, std::chrono::steady_clock::now());
    }

    out.total_planning_us = ElapsedMicros(t_total_start, std::chrono::steady_clock::now());
    out.telemetry.stats_prop_us = out.stats_prop_us;
    out.telemetry.physical_rules_us = out.physical_rules_us;
    out.telemetry.selectors_us = out.selectors_us;
    out.telemetry.planning_us = std::max<uint64_t>(1ULL, out.total_planning_us);
    return out.ok;
}

} // namespace tenzza
} // namespace duckdb
