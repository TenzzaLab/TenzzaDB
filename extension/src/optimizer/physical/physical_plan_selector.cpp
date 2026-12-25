// SPDX-License-Identifier: Apache-2.0
// Phase-2 Single-Pass O(N) PhysicalPlanSelector driver:
//   (1) Bottom-up statistics propagation (`PropagatePlanStats`)
//   (2) Rule-Based PhysicalPassManager (4 canonical physical rules)
//   (3) Selectors 1..6 in O(N) (< 300 us median planning_us)
//   (4) Builds `GpuPipelineGraph` (with optional `IRuntimeStatsSink *stats_feedback_sink`)
//       and white-box `PlanningTelemetry` stage summaries.
// Strict -std=c++11; ZERO executor/ includes.

#include "optimizer/physical/physical_plan_selector.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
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
    const uint32_t sid =
        (node.phys_plan.pipeline_stage_id > 0u) ? node.phys_plan.pipeline_stage_id : 1u;

    StageBuildBucket &bucket = stages_map[sid];
    bucket.stage.stage_id = sid;
    bucket.stage.nodes.push_back(&node);
    bucket.stage.physical_nodes.push_back(&node.phys_plan);
    bucket.stage.supports_morsel_streaming =
        bucket.stage.supports_morsel_streaming || node.phys_plan.use_morsel_streaming;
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

} // namespace

bool PhysicalPlanSelector::Select(ExecNode &root,
                                  const PhysicalSelectorInput &in,
                                  PhysicalPlanSelectionReport &out) {
    const std::chrono::steady_clock::time_point t_total_start = std::chrono::steady_clock::now();
    out = PhysicalPlanSelectionReport();

    // Resolve single effective ExecutionTier for the entire planning invocation.
    ExecutionTier eff_tier = in.execution_tier;
    if (in.execution_tier == ExecutionTier::Tier1Base || in.disable_specializations ||
        IsTruthyEnvString(std::getenv("TENZZA_DISABLE_SPECIALIZATIONS"))) {
        eff_tier = ExecutionTier::Tier1Base;
    } else if (in.client_ctx != nullptr) {
        eff_tier = ResolveExecutionTier(*in.client_ctx, false);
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
        static const ColumnStatsProvider kDefaultStatsProvider(64u);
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

        physical_selectors::RunSelector1JoinOrderAndResidualGroup(root, hw, eff_tier, out);
        physical_selectors::RunSelector2JoinStrategyAndSip(root, hw, eff_tier, in.forced_variant,
                                                           out);
        physical_selectors::RunSelector3AggStrategyAndAqe(root, hw, eff_tier, in.forced_variant,
                                                          out.dag_summary, out);
        if (!physical_selectors::RunSelector4ExecTierAndAot(root, hw, eff_tier, in.forced_variant,
                                                            out)) {
            out.ok = false;
            out.selectors_us = ElapsedMicros(t3, std::chrono::steady_clock::now());
            out.total_planning_us = ElapsedMicros(t_total_start, std::chrono::steady_clock::now());
            out.telemetry.planning_us = std::max<uint64_t>(1ULL, out.total_planning_us);
            return false;
        }
        physical_selectors::RunSelector5FusionBoundary(root, hw, eff_tier, in.forced_variant,
                                                       out.dag_summary, dict_propagation_disabled,
                                                       out);
        physical_selectors::RunSelector6MorselAndVramPrecheck(root, hw, eff_tier,
                                                              in.live_vram_budget_bytes, out);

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
    out.ok = true;
    return true;
}

} // namespace tenzza
} // namespace duckdb
