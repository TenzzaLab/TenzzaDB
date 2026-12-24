// SPDX-License-Identifier: Apache-2.0
// Post-GPU Rule-Based Physical Optimizer PassManager, 4 canonical physical rules,
// and Release-active VerifyPhysicalPlanInvariants().
// Strict -std=c++11; ZERO executor/ includes.
#pragma once

#include "common/config_flags.hpp"
#include "common/telemetry_and_profile.hpp"
#include "optimizer/cost/gpu_cost_profile.hpp"
#include "plan/exec_ir.hpp"

#include "duckdb/common/unique_ptr.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace duckdb {

class ClientContext;

namespace tenzza {

struct PhysicalOptContext {
    ClientContext *client_ctx;
    int32_t device_id;
    ExecutionTier execution_tier;
    const GpuHardwareCostProfile &hw;
    std::vector<std::string> disabled_rules; // canonical sorted
    bool verify_plan_invariants;
    DagCtePlanSummary *dag_summary_out;
    std::vector<std::string> fired_rules;
    std::vector<std::string> skipped_disabled_rules;
    uint64_t planning_us;

    explicit PhysicalOptContext(const GpuHardwareCostProfile &hw_p)
        : client_ctx(nullptr),
          device_id(hw_p.device_id),
          execution_tier(ExecutionTier::Tier2Spec),
          hw(hw_p),
          verify_plan_invariants(false),
          dag_summary_out(nullptr),
          planning_us(0ULL) {}
};

class IPhysicalRule {
public:
    virtual ~IPhysicalRule() {}
    virtual const char *Name() const = 0;
    virtual bool Apply(ExecNode &root, PhysicalOptContext &ctx) = 0;
};

class PhysicalPassManager {
public:
    PhysicalPassManager() {}

    void AddRule(unique_ptr<IPhysicalRule> rule);

    // Registers the 4 canonical Post-GPU physical rules in execution order
    // (names match `common/config_flags.hpp` verbatim):
    //   1. DagCteAndRollupShare
    //   2. FunctionalDependencyStrip
    //   3. DictPropagation
    //   4. SubtreeMultiAggRecognize
    static PhysicalPassManager CreateDefault();

    // Runs all registered physical rules on `root`.
    // Honors `ctx.disabled_rules` (+ `GetCanonicalDisabledRules(*ctx.client_ctx)` when
    // `ctx.client_ctx != nullptr`), `ctx.execution_tier`, and `ctx.verify_plan_invariants`.
    // Records `ctx.fired_rules`, `ctx.skipped_disabled_rules`, and `ctx.planning_us`,
    // and optionally mirrors them into `telemetry_out`.
    bool Run(ExecNode &root,
             PhysicalOptContext &ctx,
             PlanningTelemetry *telemetry_out = nullptr) const;

    size_t RuleCount() const { return rules_.size(); }

private:
    std::vector<unique_ptr<IPhysicalRule>> rules_;
};

// Release-active bottom-up structural, binding, type, dictionary-mask, and
// FD-stripping invariant verifier for ExecNode physical plans.
// Throws InternalException formatted via
// `ThrowPlanInvariantViolation("VerifyPhysicalPlanInvariants", rule_name, detail)`
// on any violation (active in both Debug and Release builds).
void VerifyPhysicalPlanInvariants(const ExecNode &root, const char *rule_name);

// Factories for the 4 canonical Post-GPU physical rules.
unique_ptr<IPhysicalRule> MakeDagCteAndRollupShareRule();
unique_ptr<IPhysicalRule> MakeFunctionalDependencyStripRule();
unique_ptr<IPhysicalRule> MakeDictPropagationRule();
unique_ptr<IPhysicalRule> MakeSubtreeMultiAggRecognizeRule();

} // namespace tenzza
} // namespace duckdb
