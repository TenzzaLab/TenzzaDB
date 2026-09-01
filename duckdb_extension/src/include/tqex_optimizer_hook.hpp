#pragma once

#include "tqex_execution_mode.hpp"
#include "tqex/native_plan.hpp"
#include "tqex_support.hpp"
#include "duckdb/main/client_context_state.hpp"
#include "duckdb/main/connection.hpp"

namespace duckdb {
namespace tqex {

struct TqexHookSnapshot {
    idx_t captured_plans = 0;
    idx_t finalized_plans = 0;
    idx_t physical_handoffs = 0;
    idx_t cpu_fallback_executions = 0;
    idx_t native_query_plans = 0;
    idx_t native_query_executions = 0;
    string previous_plan_json;
    string last_plan_json;
    bool physical_handoff_enabled = true;
    string last_error;
    string last_native_error;
    string requested_mode = "auto";
    string selected_engine = "none";
    string support_code = "NOT_EVALUATED";
    string support_message;
    string support_plan_path;
    idx_t native_physical_children = 0;
    idx_t native_scan_time_ns = 0;
    idx_t native_append_time_ns = 0;
    idx_t native_compute_time_ns = 0;
    string expression_fusion_policy = "auto";
    bool expression_fusion_selected = false;
};

class TqexClientContextState : public ClientContextState {
public:
    ~TqexClientContextState() override;
    bool CanRequestRebind() override;
    RebindQueryInfo OnFinalizePrepare(ClientContext &context, PreparedStatementData &prepared_statement,
                                      PreparedStatementMode mode) override;

    void CapturePlan(string plan_json);
    void CaptureError(string error);
    void RecordFinalizedPlan();
    void RecordPhysicalHandoff();
    void RecordCpuFallbackExecution();
    void RecordNativeError(string error);
    void RecordNativeQueryPlan();
    void RecordNativeQueryExecution();
    void RecordNativeProfile(idx_t scan_time_ns, idx_t append_time_ns,
                             idx_t compute_time_ns);
    void RecordFusionDecision(TqexFusionPolicy policy, bool selected);
    void RecordSupportDecision(TqexExecutionMode requested_mode, string selected_engine,
                               const TqexSupportDecision &decision, idx_t native_physical_children);
    void CaptureNativeCandidate(NativePlanCandidate candidate);
    NativePlanCandidate TakeNativeCandidate();
    void BeginInternalPlanning();
    void EndInternalPlanning();
    bool IsInternalPlanningActive();
    TqexHookSnapshot Snapshot();

private:
    mutex state_lock;
    TqexHookSnapshot state;
    NativePlanCandidate pending_native_candidate;
    idx_t internal_planning_depth = 0;
};

class TqexInternalPlanningGuard {
public:
    explicit TqexInternalPlanningGuard(shared_ptr<TqexClientContextState> state);
    ~TqexInternalPlanningGuard();
    TqexInternalPlanningGuard(const TqexInternalPlanningGuard &) = delete;
    TqexInternalPlanningGuard &operator=(const TqexInternalPlanningGuard &) = delete;

private:
    shared_ptr<TqexClientContextState> state;
};

shared_ptr<TqexClientContextState> GetOrCreateTqexState(ClientContext &context);
void RegisterTqexOptimizerHook(const Connection &connection);
void RegisterTqexHookStatusFunction(const Connection &connection);

} // namespace tqex
} // namespace duckdb
