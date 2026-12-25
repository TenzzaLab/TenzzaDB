// SPDX-License-Identifier: Apache-2.0
// Pure `plan/`-IR OptimizerPipeline orchestrator implementation.
// Connects LogicalPassManager (S-4A3) -> ExecNode lowering -> PhysicalPlanSelector (S-4B1b)
// -> BuildGpuPipelineGraph + RuntimeStatsCache::Instance() feedback binding (S-4B2).
// Strict -std=c++11; ZERO executor/ includes.

#include "optimizer/optimizer_pipeline.hpp"

#include "planner/pipeline_builder/pipeline_builder.hpp"

#include "duckdb/main/client_context.hpp"
#include "duckdb/planner/logical_operator.hpp"

#include <algorithm>
#include <string>
#include <vector>

namespace duckdb {
namespace tenzza {

namespace {

void MergeRuleNames(std::vector<std::string> &dst, const std::vector<std::string> &src) {
    for (size_t i = 0u; i < src.size(); ++i) {
        if (src[i].empty()) {
            continue;
        }
        bool seen = false;
        for (size_t j = 0u; j < dst.size(); ++j) {
            if (dst[j] == src[i]) {
                seen = true;
                break;
            }
        }
        if (!seen) {
            dst.push_back(src[i]);
        }
    }
}

std::string MergeDisabledRulesCsvStr(const std::string &a, const std::string &b) {
    std::vector<std::string> combined;
    if (!a.empty()) {
        ParseAndValidateDisabledRules(a, combined);
    }
    if (!b.empty()) {
        std::vector<std::string> parsed_b;
        ParseAndValidateDisabledRules(b, parsed_b);
        combined.insert(combined.end(), parsed_b.begin(), parsed_b.end());
    }
    return FormatCanonicalDisabledRules(combined);
}

} // namespace

bool OptimizerPipeline::RunLogicalStage(ClientContext &context,
                                        unique_ptr<LogicalOperator> &plan,
                                        const OptimizerPipelineConfig &cfg,
                                        GpuPostOptStats *stats_out,
                                        PlanningTelemetry *telemetry_out) {
    if (!plan) {
        return false;
    }
    const bool eff_disable_spec =
        cfg.disable_specializations || (cfg.execution_tier == ExecutionTier::Tier1Base);
    RunGpuPostOptimizerWithTelemetryForDevice(context, plan, cfg.device_id, stats_out,
                                              telemetry_out, eff_disable_spec);
    return plan != nullptr;
}

bool OptimizerPipeline::RunPhysicalStage(ClientContext *context,
                                         ExecNode &root,
                                         const OptimizerPipelineConfig &cfg,
                                         PhysicalPlanSelectionReport &report_out) {
    IRuntimeStatsSink *effective_sink =
        (cfg.stats_feedback_sink != nullptr) ? cfg.stats_feedback_sink
                                             : &RuntimeStatsCache::Instance();
    if (cfg.stats_feedback_sink == nullptr) {
        RegisterDefaultRuntimeStatsSink(&RuntimeStatsCache::Instance());
    }

    PhysicalSelectorInput in;
    in.client_ctx = context;
    in.device_id = cfg.device_id;
    in.hw = cfg.hw;
    in.hw_explicit = cfg.hw_explicit;
    in.execution_tier = cfg.execution_tier;
    in.disable_specializations =
        cfg.disable_specializations || (cfg.execution_tier == ExecutionTier::Tier1Base);
    in.forced_variant = cfg.forced_variant;
    in.disabled_rules = cfg.disabled_rules;
    in.verify_plan_invariants = cfg.verify_plan_invariants;
    in.live_vram_budget_bytes = cfg.live_vram_budget_bytes;
    in.stats_provider = cfg.stats_provider;
    in.runtime_stats_cache = (cfg.runtime_stats_cache != nullptr)
                                 ? cfg.runtime_stats_cache
                                 : &RuntimeStatsCache::Instance();
    in.stats_feedback_sink = effective_sink;

    if (!PhysicalPlanSelector::Select(root, in, report_out)) {
        return false;
    }

    // Build canonical post-order GpuPipelineGraph sliced strictly at Pipeline Breakers
    // and bind IRuntimeStatsSink feedback sink (defaulting to RuntimeStatsCache::Instance()).
    PipelineBuildSelectionHints hints;
    hints.execution_tier = report_out.effective_tier;
    hints.vram_precheck_skipped = report_out.skip_gpu_over_vram;
    hints.host_fallback_reason = report_out.host_fallback_reason;
    hints.total_working_set_bytes = report_out.total_working_set_bytes;
    hints.recommended_initial_morsel_rows = report_out.recommended_initial_morsel_rows;
    hints.use_morsel_streaming = report_out.use_morsel_streaming;
    hints.device_id = cfg.device_id;
    hints.stats_feedback_sink = effective_sink;

    (void)BuildGpuPipelineGraph(root, &hints, report_out.pipeline_graph);
    report_out.pipeline_graph.stats_feedback_sink = effective_sink;
    return true;
}

bool OptimizerPipeline::RunFull(ClientContext &context,
                                unique_ptr<LogicalOperator> &logical_plan,
                                const OptimizerPipelineConfig &cfg,
                                shared_ptr<ExecNode> &exec_root_out,
                                OptimizerPipelineResult &result_out) {
    result_out = OptimizerPipelineResult();
    exec_root_out.reset();

    if (!logical_plan) {
        result_out.ok = false;
        result_out.error = "NULL_LOGICAL_PLAN";
        return false;
    }

    PlanningTelemetry logical_tel;
    const bool eff_disable_spec =
        cfg.disable_specializations || (cfg.execution_tier == ExecutionTier::Tier1Base);
    logical_tel.execution_tier = ResolveExecutionTier(context, eff_disable_spec);

    // Stage 1: Rule-based logical optimizer + GPU join reordering.
    if (!RunLogicalStage(context, logical_plan, cfg, &result_out.logical_stats, &logical_tel)) {
        result_out.ok = false;
        result_out.error = "LOGICAL_OPTIMIZER_STAGE_FAILED";
        return false;
    }

    // Stage 2: Pure plan/ lowering into ExecNode IR.
    std::string lower_err;
    exec_root_out = LowerLogicalPlanToExecTree(context, *logical_plan, lower_err);
    if (!exec_root_out) {
        result_out.ok = false;
        result_out.error = lower_err.empty() ? "EXEC_LOWERING_FAILED" : lower_err;
        result_out.combined_telemetry = logical_tel;
        return false;
    }

    // Stage 3: Cost-based PhysicalPlanSelector -> BuildGpuPipelineGraph + RuntimeStatsCache sink.
    const bool phys_ok =
        RunPhysicalStage(&context, *exec_root_out, cfg, result_out.physical_report);

    // Combine logical + physical white-box telemetry additively.
    PlanningTelemetry &comb = result_out.combined_telemetry;
    comb = result_out.physical_report.telemetry;
    comb.planning_us = logical_tel.planning_us + result_out.physical_report.telemetry.planning_us;
    comb.disabled_rules =
        MergeDisabledRulesCsvStr(logical_tel.disabled_rules,
                                 result_out.physical_report.telemetry.disabled_rules);

    std::vector<std::string> merged_fired;
    MergeRuleNames(merged_fired, logical_tel.fired_rules);
    MergeRuleNames(merged_fired, result_out.physical_report.telemetry.fired_rules);
    comb.fired_rules = std::move(merged_fired);

    if (!phys_ok) {
        result_out.ok = false;
        result_out.error = result_out.physical_report.error;
        return false;
    }
    result_out.ok = true;
    return true;
}

} // namespace tenzza
} // namespace duckdb
