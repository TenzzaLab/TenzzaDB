// SPDX-License-Identifier: Apache-2.0
// Thin PhysicalTqexExecution operator entrypoints delegating to modular runtime TUs.
#include "tqex/physical_tqex_execution.hpp"
#include "runtime/exec_internal.hpp"
#include "duckdb/main/client_context.hpp"

#include <chrono>
#include <cstdio>

namespace duckdb {
namespace tqex {

PhysicalTqexExecution::PhysicalTqexExecution(vector<LogicalType> types,
                                             idx_t estimated_cardinality,
                                             unique_ptr<NativePlan> native_plan_p,
                                             shared_ptr<TqexClientContextState> hook_state_p)
    : PhysicalOperator(PhysicalOperatorType::EXTENSION, std::move(types), estimated_cardinality),
      native_plan(std::move(native_plan_p)),
      hook_state(std::move(hook_state_p)),
      executed(false),
      gpu_time_ms(0.0),
      rg_pruned(0),
      rg_loaded(0),
      last_storage_backend("duckdb") {
}

string PhysicalTqexExecution::GetName() const {
    return "TQEX_EXECUTION";
}

unique_ptr<GlobalSourceState> PhysicalTqexExecution::GetGlobalSourceState(ClientContext &context) const {
    if (context.interrupted) {
        throw InterruptException();
    }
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
    if (context.client.interrupted) {
        throw InterruptException();
    }
    auto stats_state = hook_state ? hook_state->GetOrCreateStorageStatsState()
                                  : shared_ptr<TqexStorageStatsState>();
    ScopedStorageStatsContext stats_guard(stats_state.get());
    const auto t0 = std::chrono::steady_clock::now();
    const auto result = ReadNativeData(context, chunk, input);
    native_plan->aggregate_backend.Wait(); // Even empty output must observe a failed device check.
    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    {
        std::lock_guard<std::mutex> lk(telemetry_mu);
        executed = true;
        gpu_time_ms += elapsed_ms;
        if (stats_state) {
            rg_pruned = stats_state->rg_pruned.load(std::memory_order_relaxed);
            rg_loaded = stats_state->rg_loaded.load(std::memory_order_relaxed);
            std::lock_guard<std::mutex> tlk(stats_state->text_mu);
            if (!stats_state->storage_backend.empty()) {
                last_storage_backend = stats_state->storage_backend;
            }
        }
        if (hook_state) {
            const auto snap = hook_state->Snapshot();
            if (!snap.operator_family.empty()) {
                last_family = snap.operator_family;
            }
            if (!snap.physical_variant.empty()) {
                last_variant = snap.physical_variant;
            }
        }
    }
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
    bool did_exec = false;
    double elapsed = 0.0;
    int64_t pruned = 0;
    int64_t loaded = 0;
    string fam;
    string var;
    string backend;
    {
        std::lock_guard<std::mutex> lk(telemetry_mu);
        did_exec = executed;
        elapsed = gpu_time_ms;
        pruned = rg_pruned;
        loaded = rg_loaded;
        fam = last_family;
        var = last_variant;
        backend = last_storage_backend;
    }
    InsertionOrderPreservingMap<string> result;
    result["operator"] = GetName();
    result["engine"] = "TenzzaDB GPU";
    result["mode"] = "whole_query";
    result["children"] = "0";
    if (!fam.empty()) {
        result["operator_family"] = fam;
    }
    if (!var.empty()) {
        result["variant"] = var;
    }
    result["storage"] = backend.empty() ? "duckdb" : backend;
    if (did_exec) {
        char buf[48];
        std::snprintf(buf, sizeof(buf), "%.3f", elapsed);
        result["gpu_time_ms"] = string(buf);
        if (pruned > 0 || loaded > 0) {
            result["rg_pruned"] = std::to_string(pruned);
            result["rg_loaded"] = std::to_string(loaded);
        }
    }
    return result;
}

InsertionOrderPreservingMap<string>
PhysicalTqexExecution::ExtraSourceParams(GlobalSourceState & /*gstate*/,
                                         LocalSourceState & /*lstate*/) const {
    return ParamsToString();
}

} // namespace tqex
} // namespace duckdb
