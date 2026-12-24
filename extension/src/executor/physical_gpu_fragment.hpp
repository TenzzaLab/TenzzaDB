// SPDX-License-Identifier: Apache-2.0
// Physical GPU fragment operators:
//   - PhysicalGpuFragmentSource (childless source, native_physical_children == 0)
//   - PhysicalGpuFragmentOperator (non-leaf sink/source ingesting DuckDB DataChunks)
// LogicalGpuFragment, GpuFragmentRuntimeTelemetry, and fragment streaming specs
// live canonically in plan/pipeline_ir.hpp and common/telemetry_and_profile.hpp.
// Strict -std=c++11.
#pragma once

#include "plan/pipeline_ir.hpp"
#include "planner/fragment_ir.hpp"
#include "tenzza_optimizer_hook.hpp"

#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/execution/physical_operator.hpp"

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>

namespace duckdb {

class PhysicalPlan;

namespace tenzza {

// Childless physical source operator (IsSource() == true, IsSink() == false,
// native_physical_children == 0). Supersedes PhysicalGpuFragment for LEAF_SOURCE
// and also executes childless WHOLE_QUERY_ROOT plans.
class PhysicalGpuFragmentSource : public PhysicalOperator {
public:
    PhysicalGpuFragmentSource(vector<LogicalType> types_p,
                              idx_t estimated_cardinality_p,
                              shared_ptr<FragmentPlan> fragment_plan_p,
                              shared_ptr<const FragmentLeafSourceSpec> leaf_spec_p,
                              shared_ptr<TenzzaClientContextState> hook_state_p,
                              ExecutionTier compiled_tier_p = ExecutionTier::Tier2Spec,
                              std::string compiled_disabled_rules_p = std::string());
    ~PhysicalGpuFragmentSource() override;

    string GetName() const override;
    InsertionOrderPreservingMap<string> ParamsToString() const override;
    InsertionOrderPreservingMap<string> ExtraSourceParams(GlobalSourceState &gstate,
                                                          LocalSourceState &lstate) const override;

    unique_ptr<GlobalSourceState> GetGlobalSourceState(ClientContext &context) const override;
    unique_ptr<LocalSourceState> GetLocalSourceState(ExecutionContext &context,
                                                     GlobalSourceState &global_state) const override;
    SourceResultType GetData(ExecutionContext &context, DataChunk &chunk,
                             OperatorSourceInput &input) const override;

    bool IsSource() const override {
        return true;
    }
    bool IsSink() const override {
        return false;
    }
    bool ParallelSource() const override {
        return false;
    }

    idx_t NativePhysicalChildren() const {
        return 0;
    }

    const shared_ptr<FragmentPlan> &GetFragmentPlan() const {
        return fragment_plan;
    }

    ExecutionTier GetCompiledTier() const {
        return compiled_tier;
    }

    const std::string &GetCompiledDisabledRules() const {
        return compiled_disabled_rules;
    }

private:
    shared_ptr<FragmentPlan> fragment_plan;
    shared_ptr<const FragmentLeafSourceSpec> leaf_spec;
    shared_ptr<TenzzaClientContextState> hook_state;
    ExecutionTier compiled_tier;
    std::string compiled_disabled_rules;
    mutable std::mutex telemetry_mu;
    mutable GpuFragmentRuntimeTelemetry runtime_telemetry;
    mutable std::mutex fallback_plan_mu;
    mutable unique_ptr<PhysicalPlan> cached_fallback_plan;
};

// Non-leaf physical sink/source operator ingesting DuckDB DataChunks from child
// physical operators (native_physical_children == children.size() >= 1) and
// emitting transformed/aggregated/ordered results downstream.
class PhysicalGpuFragmentOperator : public PhysicalOperator {
public:
    PhysicalGpuFragmentOperator(vector<LogicalType> types_p,
                                idx_t estimated_cardinality_p,
                                shared_ptr<FragmentPlan> fragment_plan_p,
                                shared_ptr<const FragmentStreamingOpSpec> streaming_spec_p,
                                shared_ptr<TenzzaClientContextState> hook_state_p,
                                ExecutionTier compiled_tier_p = ExecutionTier::Tier2Spec,
                                std::string compiled_disabled_rules_p = std::string());

    string GetName() const override;
    InsertionOrderPreservingMap<string> ParamsToString() const override;
    InsertionOrderPreservingMap<string> ExtraSourceParams(GlobalSourceState &gstate,
                                                          LocalSourceState &lstate) const override;

    // Sink interface
    unique_ptr<GlobalSinkState> GetGlobalSinkState(ClientContext &context) const override;
    unique_ptr<LocalSinkState> GetLocalSinkState(ExecutionContext &context) const override;
    SinkResultType Sink(ExecutionContext &context, DataChunk &chunk,
                        OperatorSinkInput &input) const override;
    SinkCombineResultType Combine(ExecutionContext &context,
                                  OperatorSinkCombineInput &input) const override;
    SinkFinalizeType Finalize(Pipeline &pipeline, Event &event, ClientContext &context,
                              OperatorSinkFinalizeInput &input) const override;

    bool IsSink() const override {
        return true;
    }
    bool ParallelSink() const override {
        return false;
    }

    // Source interface
    unique_ptr<GlobalSourceState> GetGlobalSourceState(ClientContext &context) const override;
    SourceResultType GetData(ExecutionContext &context, DataChunk &chunk,
                             OperatorSourceInput &input) const override;

    bool IsSource() const override {
        return true;
    }
    bool ParallelSource() const override {
        return false;
    }

    idx_t NativePhysicalChildren() const {
        return children.size();
    }

    const shared_ptr<FragmentPlan> &GetFragmentPlan() const {
        return fragment_plan;
    }

    ExecutionTier GetCompiledTier() const {
        return compiled_tier;
    }

    const std::string &GetCompiledDisabledRules() const {
        return compiled_disabled_rules;
    }

private:
    shared_ptr<FragmentPlan> fragment_plan;
    shared_ptr<const FragmentStreamingOpSpec> streaming_spec;
    shared_ptr<TenzzaClientContextState> hook_state;
    ExecutionTier compiled_tier;
    std::string compiled_disabled_rules;
};

void RegisterDefaultPhysicalFragmentFactory();

} // namespace tenzza
} // namespace duckdb
