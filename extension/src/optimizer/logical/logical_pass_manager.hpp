// SPDX-License-Identifier: Apache-2.0
// Rule-Based Logical Optimizer PassManager, release-active plan invariant verifier,
// and factories for all 7 independent logical rewrite rules (strict -std=c++11).
// ZERO includes of executor/ or planner/.
#pragma once

#include "common/config_flags.hpp"
#include "common/telemetry_and_profile.hpp"

#include "duckdb/common/unique_ptr.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace duckdb {

class ClientContext;
class LogicalOperator;

namespace tenzza {

struct GpuPostOptStats;
struct TenzzaSemanticFilterCapture;

class LogicalRule {
public:
    virtual ~LogicalRule() {}
    virtual const char *Name() const = 0;
    virtual bool Apply(ClientContext &context, unique_ptr<LogicalOperator> &plan) const = 0;
};

enum class LogicalBatchMode : uint8_t {
    ONCE = 0,
    FIXED_POINT = 1,
};

struct LogicalRuleBatch {
    std::string batch_name;
    LogicalBatchMode mode;
    uint32_t max_iters;
    std::vector<unique_ptr<LogicalRule>> rules;

    LogicalRuleBatch() : mode(LogicalBatchMode::ONCE), max_iters(1u) {}
};

class LogicalPassManager {
public:
    LogicalPassManager() {}

    void AddOnceBatch(const std::string &batch_name,
                      std::vector<unique_ptr<LogicalRule>> rules);

    void AddFixedPointBatch(const std::string &batch_name,
                            std::vector<unique_ptr<LogicalRule>> rules,
                            uint32_t max_iters = 4u);

    // Executes all configured batches in order.
    // Honors `tenzza_disable_rule` and `tenzza_verify_plan_invariants` /
    // `TENZZA_VERIFY_PLAN_INVARIANTS`. Accumulates telemetry additively into
    // `telemetry_out` when non-null.
    bool Run(ClientContext &context,
             unique_ptr<LogicalOperator> &plan,
             PlanningTelemetry *telemetry_out = nullptr) const;

private:
    std::vector<LogicalRuleBatch> batches_;
};

// Release-active structural, type, table_index, projection_map, and ColumnBinding
// invariant verifier. Throws InternalException formatted via
// `ThrowPlanInvariantViolation("VerifyLogicalPlanInvariants", rule_name, detail)`
// on any violation (active in both Debug and Release builds).
void VerifyLogicalPlanInvariants(LogicalOperator &root, const char *rule_name);

// Factories for the 7 canonical logical optimizer rules (names match
// `common/config_flags.hpp` verbatim).
unique_ptr<LogicalRule> MakeCanonicalizeFuncAliasesRule(uint32_t *rewritten_out = nullptr);
unique_ptr<LogicalRule> MakeExpandScalarMacrosRule(uint32_t *expanded_out = nullptr);
unique_ptr<LogicalRule> MakeStripCompressShellsRule(uint32_t *stripped_out = nullptr);
unique_ptr<LogicalRule> MakeFoldSmallChunkGetToInRule(uint32_t *folded_out = nullptr);
unique_ptr<LogicalRule> MakeInlineLogicalCseRule(uint32_t *inlined_out = nullptr);
unique_ptr<LogicalRule> MakeCollapseTrivialProjectionsRule(uint32_t *collapsed_out = nullptr);
unique_ptr<LogicalRule> MakeFilterProvenanceRule(const TenzzaSemanticFilterCapture &capture,
                                                 bool *rejected_out = nullptr);
unique_ptr<LogicalRule> MakeLeftJoinIsNullToAntiRule(uint32_t *rewritten_out = nullptr);
unique_ptr<LogicalRule> MakePushJoinBelowOuterJoinRule(uint32_t *pushed_out = nullptr);
unique_ptr<LogicalRule> MakeFunctionalDependencyStripRule(uint32_t *stripped_out = nullptr);

// Runs the post-DuckDB logical optimizer pipeline (LogicalPassManager + join reordering)
// with white-box PlanningTelemetry output. Defined in `planner/gpu_post_optimizer.cpp`.
void RunGpuPostOptimizerWithTelemetry(ClientContext &context,
                                      unique_ptr<LogicalOperator> &plan,
                                      GpuPostOptStats *stats_out = nullptr,
                                      PlanningTelemetry *telemetry_out = nullptr,
                                      ExecutionTier execution_tier = ExecutionTier::Tier2Spec);

void RunGpuPostOptimizerWithTelemetryForDevice(ClientContext &context,
                                               unique_ptr<LogicalOperator> &plan,
                                               int32_t device_id,
                                               GpuPostOptStats *stats_out = nullptr,
                                               PlanningTelemetry *telemetry_out = nullptr,
                                               ExecutionTier execution_tier = ExecutionTier::Tier2Spec);

} // namespace tenzza
} // namespace duckdb
