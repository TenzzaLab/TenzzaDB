// SPDX-License-Identifier: Apache-2.0
// Thin PhysicalTqexExecution operator entrypoints delegating to modular runtime TUs.
#include "tqex/physical_tqex_execution.hpp"
#include "runtime/exec_internal.hpp"

namespace duckdb {
namespace tqex {

PhysicalTqexExecution::PhysicalTqexExecution(vector<LogicalType> types,
                                             idx_t estimated_cardinality,
                                             unique_ptr<NativePlan> native_plan_p,
                                             shared_ptr<TqexClientContextState> hook_state_p)
    : PhysicalOperator(PhysicalOperatorType::EXTENSION, std::move(types), estimated_cardinality),
      native_plan(std::move(native_plan_p)), hook_state(std::move(hook_state_p)) {
}

string PhysicalTqexExecution::GetName() const {
    return "TQEX_EXECUTION";
}

unique_ptr<GlobalSourceState> PhysicalTqexExecution::GetGlobalSourceState(ClientContext &context) const {
    auto stats_state = hook_state ? hook_state->GetOrCreateStorageStatsState()
                                  : shared_ptr<TqexStorageStatsState>();
    ScopedStorageStatsContext stats_guard(stats_state.get());
    try {
        auto state = make_uniq<exec_detail::TqexExecutionSourceState>(context, *native_plan, hook_state);
        SetStorageBackend("duckdb");
        return std::move(state);
    } catch (const std::exception &exception) {
        hook_state->RecordNativeError(exception.what());
        throw;
    }
}

unique_ptr<LocalSourceState> PhysicalTqexExecution::GetLocalSourceState(
    ExecutionContext &context, GlobalSourceState &global_state) const {
    try {
        return make_uniq<exec_detail::TqexExecutionLocalSourceState>(
            context, global_state.Cast<exec_detail::TqexExecutionSourceState>(), *native_plan);
    } catch (const std::exception &exception) {
        hook_state->RecordNativeError(exception.what());
        throw;
    }
}

SourceResultType PhysicalTqexExecution::GetData(ExecutionContext &context, DataChunk &chunk,
                                                OperatorSourceInput &input) const {
    auto stats_state = hook_state ? hook_state->GetOrCreateStorageStatsState()
                                  : shared_ptr<TqexStorageStatsState>();
    ScopedStorageStatsContext stats_guard(stats_state.get());
    const auto result = ReadNativeData(context, chunk, input);
    native_plan->aggregate_backend.Wait(); // Even empty output must observe a failed device check.
    return result;
}

SourceResultType PhysicalTqexExecution::ReadNativeData(ExecutionContext &context, DataChunk &chunk,
                                                       OperatorSourceInput &input) const {
    return exec_detail::ExecuteNativeReadData(context, chunk, input, native_plan.get(), hook_state);
}

bool PhysicalTqexExecution::IsSource() const {
    return true;
}

InsertionOrderPreservingMap<string> PhysicalTqexExecution::ParamsToString() const {
    InsertionOrderPreservingMap<string> result;
    result["mode"] = "whole_query";
    result["children"] = "0";
    return result;
}

} // namespace tqex
} // namespace duckdb
