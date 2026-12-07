// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "duckdb/execution/physical_operator.hpp"
#include "tqex/native_plan.hpp"

#include <mutex>

namespace duckdb {
namespace tqex {

class TqexClientContextState;

void ClearTqexResidentCache(const TqexClientContextState *owner);

class PhysicalTqexExecution : public PhysicalOperator {
public:
    PhysicalTqexExecution(vector<LogicalType> types, idx_t estimated_cardinality,
                          unique_ptr<NativePlan> native_plan,
                          shared_ptr<TqexClientContextState> hook_state);

    string GetName() const override;
    const string &PreparedPolicyFingerprint() const { return native_plan->prepared_policy_fingerprint; }
    uint64_t PreparedPolicyEpoch() const { return native_plan->prepared_policy_epoch; }
    uint64_t PreparedOwnerGeneration() const { return native_plan->prepared_owner_generation; }
    unique_ptr<GlobalSourceState> GetGlobalSourceState(ClientContext &context) const override;
    unique_ptr<LocalSourceState> GetLocalSourceState(ExecutionContext &context,
                                                     GlobalSourceState &global_state) const override;
    SourceResultType GetData(ExecutionContext &context, DataChunk &chunk,
                             OperatorSourceInput &input) const override;
    bool IsSource() const override;
    InsertionOrderPreservingMap<string> ParamsToString() const override;
    InsertionOrderPreservingMap<string> ExtraSourceParams(GlobalSourceState &gstate,
                                                          LocalSourceState &lstate) const override;

private:
    SourceResultType ReadNativeData(ExecutionContext &, DataChunk &, OperatorSourceInput &) const;
    unique_ptr<NativePlan> native_plan;
    shared_ptr<TqexClientContextState> hook_state;
    mutable std::mutex telemetry_mu;
    mutable bool executed;
    mutable double gpu_time_ms;
    mutable int64_t rg_pruned;
    mutable int64_t rg_loaded;
    mutable string last_family;
    mutable string last_variant;
    mutable string last_storage_backend;
};

} // namespace tqex
} // namespace duckdb
