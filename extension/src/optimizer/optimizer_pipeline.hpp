// SPDX-License-Identifier: Apache-2.0
// Pure `plan/`-IR OptimizerPipeline orchestrator connecting:
//   Stage 1: Rule-Based LogicalPassManager (7 canonical logical rules)
//   Stage 2: Logical -> ExecNode lowering (`plan/exec_ir.hpp`)
//   Stage 3: Cost-Based PhysicalPlanSelector (Stats -> PhysicalPassManager -> Selectors 1..6)
// Strict -std=c++11; ZERO executor/ includes.
#pragma once

#include "common/config_flags.hpp"
#include "common/telemetry_and_profile.hpp"
#include "optimizer/cost/column_stats_provider.hpp"
#include "optimizer/logical/logical_pass_manager.hpp"
#include "optimizer/physical/physical_plan_selector.hpp"
#include "plan/exec_ir.hpp"
#include "planner/gpu_cost_model.hpp"
#include "planner/gpu_post_optimizer.hpp"

#include "duckdb/common/unique_ptr.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace duckdb {

class ClientContext;
class LogicalOperator;

namespace tenzza {

struct OptimizerPipelineConfig {
    int32_t device_id;
    GpuHardwareCostProfile hw;
    bool hw_explicit;
    ExecutionTier execution_tier;
    bool disable_specializations;
    std::string forced_variant;
    std::vector<std::string> disabled_rules;
    bool verify_plan_invariants;
    uint64_t live_vram_budget_bytes;
    const ColumnStatsProvider *stats_provider;
    const RuntimeStatsCache *runtime_stats_cache;
    IRuntimeStatsSink *stats_feedback_sink;

    OptimizerPipelineConfig()
        : device_id(0),
          hw_explicit(false),
          execution_tier(ExecutionTier::Tier2Spec),
          disable_specializations(false),
          verify_plan_invariants(false),
          live_vram_budget_bytes(0ULL),
          stats_provider(nullptr),
          runtime_stats_cache(nullptr),
          stats_feedback_sink(nullptr) {}
};

struct OptimizerPipelineResult {
    bool ok;
    std::string error;
    GpuPostOptStats logical_stats;
    PhysicalPlanSelectionReport physical_report;
    PlanningTelemetry combined_telemetry;

    OptimizerPipelineResult() : ok(true) {}
};

// Pure `plan/`-IR orchestrator with ZERO `executor/` dependencies.
class OptimizerPipeline {
public:
    // Stage 1: Executes the canonical logical rule pipeline on a DuckDB LogicalOperator tree.
    static bool RunLogicalStage(ClientContext &context,
                                unique_ptr<LogicalOperator> &plan,
                                const OptimizerPipelineConfig &cfg,
                                GpuPostOptStats *stats_out = nullptr,
                                PlanningTelemetry *telemetry_out = nullptr);

    // Stage 2: Executes PhysicalPlanSelector (Stats -> PhysicalPassManager -> Selectors 1..6)
    // on an ExecNode tree.
    static bool RunPhysicalStage(ClientContext *context,
                                 ExecNode &root,
                                 const OptimizerPipelineConfig &cfg,
                                 PhysicalPlanSelectionReport &report_out);

    // End-to-end orchestration:
    // LogicalPassManager -> LowerLogicalPlanToExecTree -> PhysicalPlanSelector,
    // merging logical + physical white-box PlanningTelemetry cleanly.
    static bool RunFull(ClientContext &context,
                        unique_ptr<LogicalOperator> &logical_plan,
                        const OptimizerPipelineConfig &cfg,
                        shared_ptr<ExecNode> &exec_root_out,
                        OptimizerPipelineResult &result_out);
};

} // namespace tenzza
} // namespace duckdb
