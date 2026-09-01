#include "tqex_optimizer_hook.hpp"

#include "tqex_execution_mode.hpp"
#include "tqex/physical_tqex_execution.hpp"
#include "tqex_plan_generator.hpp"

#include "duckdb/catalog/catalog.hpp"
#include "duckdb/function/table_function.hpp"
#include "duckdb/execution/physical_operator.hpp"
#include "duckdb/execution/physical_plan_generator.hpp"
#include "duckdb/execution/operator/scan/physical_table_scan.hpp"
#include "duckdb/execution/operator/helper/physical_execute.hpp"
#include "duckdb/execution/operator/helper/physical_prepare.hpp"
#include "duckdb/main/config.hpp"
#include "duckdb/main/prepared_statement_data.hpp"
#include "duckdb/optimizer/optimizer_extension.hpp"
#include "duckdb/planner/operator/logical_execute.hpp"
#include "duckdb/planner/operator/logical_get.hpp"
#include "duckdb/planner/operator/logical_prepare.hpp"
#include "duckdb/parser/parsed_data/create_table_function_info.hpp"

namespace duckdb {
namespace tqex {

namespace {

constexpr const char *TQEX_STATE_KEY = "tqex_optimizer_hook";
constexpr const char *TQEX_STATUS_FUNCTION = "tqex_hook_status";

bool PhysicalPlanContainsStatusFunction(const PhysicalOperator &op);

struct TqexHookStatusBindData : public TableFunctionData {
    explicit TqexHookStatusBindData(shared_ptr<TqexClientContextState> state_p) : state(std::move(state_p)) {
    }

    shared_ptr<TqexClientContextState> state;
};

struct TqexHookStatusGlobalState : public GlobalTableFunctionState {
    explicit TqexHookStatusGlobalState(shared_ptr<TqexClientContextState> state_p) : state(std::move(state_p)) {
    }

    shared_ptr<TqexClientContextState> state;
    bool finished = false;
};

bool PlanContainsStatusFunction(const LogicalOperator &op) {
    if (op.type == LogicalOperatorType::LOGICAL_EXECUTE) {
        auto &execute = op.Cast<LogicalExecute>();
        if (execute.prepared && execute.prepared->physical_plan &&
            PhysicalPlanContainsStatusFunction(execute.prepared->physical_plan->Root())) {
            return true;
        }
    }
    if (op.type == LogicalOperatorType::LOGICAL_GET) {
        auto &get = op.Cast<LogicalGet>();
        if (get.function.name == TQEX_STATUS_FUNCTION) {
            return true;
        }
    }
    for (auto &child : op.children) {
        if (PlanContainsStatusFunction(*child)) {
            return true;
        }
    }
    return false;
}

bool PhysicalPlanContainsStatusFunction(const PhysicalOperator &op) {
    if (op.type == PhysicalOperatorType::PREPARE) {
        auto &prepare = op.Cast<PhysicalPrepare>();
        if (prepare.prepared && prepare.prepared->physical_plan &&
            PhysicalPlanContainsStatusFunction(prepare.prepared->physical_plan->Root())) {
            return true;
        }
    }
    if (op.type == PhysicalOperatorType::EXECUTE) {
        auto &execute = op.Cast<PhysicalExecute>();
        if (PhysicalPlanContainsStatusFunction(execute.plan)) {
            return true;
        }
    }
    if (op.type == PhysicalOperatorType::TABLE_SCAN) {
        auto &scan = op.Cast<PhysicalTableScan>();
        if (scan.function.name == TQEX_STATUS_FUNCTION) {
            return true;
        }
    }
    for (auto &child : op.GetChildren()) {
        if (PhysicalPlanContainsStatusFunction(child.get())) {
            return true;
        }
    }
    return false;
}

void CaptureOptimizedPlan(OptimizerExtensionInput &input, unique_ptr<LogicalOperator> &plan) {
    if (GetTqexExecutionMode(input.context) == TqexExecutionMode::DUCKDB) {
        return;
    }
    if (PlanContainsStatusFunction(*plan)) {
        return;
    }
    auto state = GetOrCreateTqexState(input.context);
    if (state->IsInternalPlanningActive()) {
        return;
    }
    try {
        state->CaptureNativeCandidate(LowerTqexPlan(*plan));
    } catch (const std::exception &exception) {
        NativePlanCandidate candidate;
        candidate.decision = TqexSupportDecision(
            false, TqexSupportCode::NATIVE_PLAN_UNAVAILABLE,
            "native lowering raised an exception: " + string(exception.what()));
        state->CaptureNativeCandidate(std::move(candidate));
    }
    try {
        state->CapturePlan(TqexPlanGenerator::CreatePlanJson(*plan));
    } catch (std::exception &exception) {
        state->CaptureError(exception.what());
    } catch (...) {
        state->CaptureError("unknown plan capture error");
    }
}

unique_ptr<FunctionData> TqexHookStatusBind(ClientContext &context, TableFunctionBindInput &input,
                                            vector<LogicalType> &return_types, vector<string> &names) {
    return_types = {
        LogicalType::UBIGINT,
        LogicalType::UBIGINT,
        LogicalType::UBIGINT,
        LogicalType::UBIGINT,
        LogicalType::VARCHAR,
        LogicalType::VARCHAR,
        LogicalType::BOOLEAN,
        LogicalType::VARCHAR,
        LogicalType::VARCHAR,
        LogicalType::VARCHAR,
        LogicalType::VARCHAR,
        LogicalType::VARCHAR,
        LogicalType::VARCHAR,
        LogicalType::VARCHAR,
        LogicalType::UBIGINT,
        LogicalType::UBIGINT,
        LogicalType::UBIGINT,
        LogicalType::UINTEGER,
        LogicalType::UBIGINT,
        LogicalType::UBIGINT,
        LogicalType::UBIGINT,
        LogicalType::VARCHAR,
        LogicalType::BOOLEAN,
    };
    names = {
        "captured_plans",
        "finalized_plans",
        "physical_handoffs",
        "cpu_fallback_executions",
        "previous_plan_json",
        "last_plan_json",
        "physical_handoff_enabled",
        "last_error",
        "last_native_error",
        "requested_mode",
        "selected_engine",
        "support_code",
        "support_message",
        "support_plan_path",
        "native_physical_children",
        "native_query_plans",
        "native_query_executions",
        "max_cpu_cores",
        "native_scan_time_ns",
        "native_append_time_ns",
        "native_compute_time_ns",
        "expression_fusion_policy",
        "expression_fusion_selected",
    };
    return make_uniq<TqexHookStatusBindData>(GetOrCreateTqexState(context));
}

unique_ptr<GlobalTableFunctionState> TqexHookStatusInit(ClientContext &context, TableFunctionInitInput &input) {
    auto &bind_data = input.bind_data->Cast<TqexHookStatusBindData>();
    return make_uniq<TqexHookStatusGlobalState>(bind_data.state);
}

void TqexHookStatusFunction(ClientContext &context, TableFunctionInput &input, DataChunk &output) {
    auto &data = input.global_state->Cast<TqexHookStatusGlobalState>();
    if (data.finished) {
        return;
    }
    auto snapshot = data.state->Snapshot();
    output.SetCardinality(1);
    output.SetValue(0, 0, Value::UBIGINT(snapshot.captured_plans));
    output.SetValue(1, 0, Value::UBIGINT(snapshot.finalized_plans));
    output.SetValue(2, 0, Value::UBIGINT(snapshot.physical_handoffs));
    output.SetValue(3, 0, Value::UBIGINT(snapshot.cpu_fallback_executions));
    output.SetValue(4, 0, snapshot.previous_plan_json);
    output.SetValue(5, 0, snapshot.last_plan_json);
    output.SetValue(6, 0, Value::BOOLEAN(snapshot.physical_handoff_enabled));
    output.SetValue(7, 0, snapshot.last_error);
    output.SetValue(8, 0, snapshot.last_native_error);
    output.SetValue(9, 0, snapshot.requested_mode);
    output.SetValue(10, 0, snapshot.selected_engine);
    output.SetValue(11, 0, snapshot.support_code);
    output.SetValue(12, 0, snapshot.support_message);
    output.SetValue(13, 0, snapshot.support_plan_path);
    output.SetValue(14, 0, Value::UBIGINT(snapshot.native_physical_children));
    output.SetValue(15, 0, Value::UBIGINT(snapshot.native_query_plans));
    output.SetValue(16, 0, Value::UBIGINT(snapshot.native_query_executions));
    output.SetValue(17, 0, Value::UINTEGER(8));
    output.SetValue(18, 0, Value::UBIGINT(snapshot.native_scan_time_ns));
    output.SetValue(19, 0, Value::UBIGINT(snapshot.native_append_time_ns));
    output.SetValue(20, 0, Value::UBIGINT(snapshot.native_compute_time_ns));
    output.SetValue(21, 0, snapshot.expression_fusion_policy);
    output.SetValue(22, 0, Value::BOOLEAN(snapshot.expression_fusion_selected));
    data.finished = true;
}

} // namespace

TqexClientContextState::~TqexClientContextState() {
    ClearTqexResidentCache(this);
}

bool TqexClientContextState::CanRequestRebind() {
    return true;
}

RebindQueryInfo TqexClientContextState::OnFinalizePrepare(ClientContext &context,
                                                          PreparedStatementData &prepared_statement,
                                                          PreparedStatementMode mode) {
    if (!prepared_statement.physical_plan) {
        return RebindQueryInfo::DO_NOT_REBIND;
    }
    if (PhysicalPlanContainsStatusFunction(prepared_statement.physical_plan->Root())) {
        return RebindQueryInfo::DO_NOT_REBIND;
    }
    const auto execution_mode = GetTqexExecutionMode(context);
    const auto fusion_policy = GetTqexFusionPolicy(context);
    if (execution_mode == TqexExecutionMode::DUCKDB) {
        RecordFusionDecision(fusion_policy, false);
        RecordSupportDecision(execution_mode, "duckdb",
                              TqexSupportDecision(false, TqexSupportCode::MODE_DUCKDB,
                                                  "duckdb mode bypasses TQEX"),
                              0);
        return RebindQueryInfo::DO_NOT_REBIND;
    }
    RecordFinalizedPlan();
    auto &outer_plan = *prepared_statement.physical_plan;
    auto &outer_root = outer_plan.Root();
    bool prepares_select = prepared_statement.statement_type == StatementType::SELECT_STATEMENT;
    PhysicalPlan *select_plan = prepares_select ? &outer_plan : nullptr;
    if (outer_root.type == PhysicalOperatorType::PREPARE) {
        auto &prepare = outer_root.Cast<PhysicalPrepare>();
        prepares_select = prepare.prepared && prepare.prepared->statement_type == StatementType::SELECT_STATEMENT;
        if (prepares_select && prepare.prepared->physical_plan) {
            select_plan = prepare.prepared->physical_plan.get();
        }
    }

    NativePlanCandidate candidate;
    if (prepares_select) {
        candidate = TakeNativeCandidate();
    }
    const bool has_native_candidate_decision =
        static_cast<bool>(candidate.plan) ||
        candidate.decision.code != TqexSupportCode::NOT_EVALUATED;
    if (candidate.plan && execution_mode == TqexExecutionMode::TQEX_GPU &&
        !candidate.plan->supports_gpu) {
        candidate.plan.reset();
        candidate.decision = TqexSupportDecision(
            false, TqexSupportCode::GPU_IMPLEMENTATION_UNAVAILABLE,
            "this native plan currently has only a TQEX CPU/hybrid implementation",
            candidate.decision.plan_path);
    }
    if (candidate.plan && execution_mode == TqexExecutionMode::TQEX_HYBRID &&
        !candidate.plan->supports_hybrid) {
        candidate.plan.reset();
        candidate.decision = TqexSupportDecision(
            false, TqexSupportCode::GPU_IMPLEMENTATION_UNAVAILABLE,
            "this native plan does not have a TQEX hybrid implementation",
            candidate.decision.plan_path);
    }
    if (candidate.plan) {
        auto prepared = PrepareTqexPlan(*candidate.plan, execution_mode, GetTqexDevice(context),
                                        fusion_policy);
        if (!prepared.supported) {
            candidate.plan.reset();
            candidate.decision = std::move(prepared);
        }
    }
    if (has_native_candidate_decision) {
        RecordFusionDecision(
            fusion_policy,
            candidate.plan &&
                (static_cast<bool>(candidate.plan->fused_expression_program) ||
                 candidate.plan->linear_filter_fusion_selected));
    }
    if (select_plan && candidate.plan && candidate.decision.supported) {
        auto hook_state = GetOrCreateTqexState(context);
        auto &original_root = select_plan->Root();
        auto &native_root = select_plan->Make<PhysicalTqexExecution>(
            original_root.types, original_root.estimated_cardinality, std::move(candidate.plan), hook_state);
        select_plan->SetRoot(native_root);
        RecordSupportDecision(execution_mode, "tqex", candidate.decision, 0);
        RecordNativeQueryPlan();
        RecordPhysicalHandoff();
        return RebindQueryInfo::DO_NOT_REBIND;
    }

    const bool complete_native_required = execution_mode == TqexExecutionMode::TQEX_GPU ||
                                          execution_mode == TqexExecutionMode::TQEX_HYBRID ||
                                          IsTqexRequired(context);
    if (prepares_select && complete_native_required) {
        const auto support_code = candidate.decision.code == TqexSupportCode::NOT_EVALUATED
                                      ? TqexSupportCode::NATIVE_PLAN_UNAVAILABLE
                                      : candidate.decision.code;
        const string detail = candidate.decision.message.empty()
                                  ? "complete childless TQEX plan lowering is not available for this query"
                                  : candidate.decision.message;
        const string message = "NATIVE_PLAN_UNAVAILABLE: " + string(TqexSupportCodeName(support_code)) +
                               ": " + detail;
        RecordSupportDecision(execution_mode, "none",
                              TqexSupportDecision(false, support_code, message,
                                                  candidate.decision.plan_path),
                              0);
        RecordNativeError(message);
        throw NotImplementedException(message);
    }

    if (select_plan) {
        auto fallback_code = candidate.decision.code == TqexSupportCode::NOT_EVALUATED
                                 ? TqexSupportCode::NATIVE_PLAN_UNAVAILABLE
                                 : candidate.decision.code;
        string fallback_message = candidate.decision.message.empty()
                                      ? "complete childless TQEX plan lowering is not available"
                                      : candidate.decision.message;
        if (!candidate.decision.supported &&
            candidate.decision.code != TqexSupportCode::NOT_EVALUATED) {
            fallback_code = candidate.decision.code;
            if (!candidate.decision.message.empty()) {
                fallback_message = candidate.decision.message;
            }
        }
        RecordSupportDecision(execution_mode, "duckdb",
                              TqexSupportDecision(false, fallback_code, fallback_message,
                                                  candidate.decision.plan_path),
                              0);
    }
    return RebindQueryInfo::DO_NOT_REBIND;
}

void TqexClientContextState::CapturePlan(string plan_json) {
    lock_guard<mutex> guard(state_lock);
    state.previous_plan_json = std::move(state.last_plan_json);
    state.last_plan_json = std::move(plan_json);
    state.last_error.clear();
    state.captured_plans++;
}

void TqexClientContextState::CaptureError(string error) {
    lock_guard<mutex> guard(state_lock);
    state.last_error = std::move(error);
}

void TqexClientContextState::RecordFinalizedPlan() {
    lock_guard<mutex> guard(state_lock);
    state.finalized_plans++;
}

void TqexClientContextState::RecordPhysicalHandoff() {
    lock_guard<mutex> guard(state_lock);
    state.physical_handoffs++;
}

void TqexClientContextState::RecordCpuFallbackExecution() {
    lock_guard<mutex> guard(state_lock);
    state.cpu_fallback_executions++;
}

void TqexClientContextState::RecordNativeError(string error) {
    lock_guard<mutex> guard(state_lock);
    state.last_native_error = std::move(error);
}

void TqexClientContextState::RecordNativeQueryPlan() {
    lock_guard<mutex> guard(state_lock);
    state.native_query_plans++;
    state.last_native_error.clear();
}

void TqexClientContextState::RecordNativeQueryExecution() {
    lock_guard<mutex> guard(state_lock);
    state.native_query_executions++;
    state.last_native_error.clear();
    state.native_scan_time_ns = 0;
    state.native_append_time_ns = 0;
    state.native_compute_time_ns = 0;
}

void TqexClientContextState::RecordNativeProfile(idx_t scan_time_ns,
                                                 idx_t append_time_ns,
                                                 idx_t compute_time_ns) {
    lock_guard<mutex> guard(state_lock);
    state.native_scan_time_ns = scan_time_ns;
    state.native_append_time_ns = append_time_ns;
    state.native_compute_time_ns = compute_time_ns;
}

void TqexClientContextState::RecordFusionDecision(TqexFusionPolicy policy, bool selected) {
    lock_guard<mutex> guard(state_lock);
    state.expression_fusion_policy = TqexFusionPolicyName(policy);
    state.expression_fusion_selected = selected;
}

void TqexClientContextState::RecordSupportDecision(TqexExecutionMode requested_mode_p,
                                                   string selected_engine_p,
                                                   const TqexSupportDecision &decision,
                                                   idx_t native_physical_children_p) {
    lock_guard<mutex> guard(state_lock);
    state.requested_mode = TqexExecutionModeName(requested_mode_p);
    state.selected_engine = std::move(selected_engine_p);
    state.support_code = TqexSupportCodeName(decision.code);
    state.support_message = decision.message;
    state.support_plan_path = decision.plan_path;
    state.native_physical_children = native_physical_children_p;
}

void TqexClientContextState::CaptureNativeCandidate(NativePlanCandidate candidate) {
    lock_guard<mutex> guard(state_lock);
    pending_native_candidate = std::move(candidate);
}

NativePlanCandidate TqexClientContextState::TakeNativeCandidate() {
    lock_guard<mutex> guard(state_lock);
    NativePlanCandidate result = std::move(pending_native_candidate);
    pending_native_candidate = NativePlanCandidate();
    return result;
}

void TqexClientContextState::BeginInternalPlanning() {
    lock_guard<mutex> guard(state_lock);
    internal_planning_depth++;
}

void TqexClientContextState::EndInternalPlanning() {
    lock_guard<mutex> guard(state_lock);
    D_ASSERT(internal_planning_depth > 0);
    if (internal_planning_depth > 0) {
        internal_planning_depth--;
    }
}

bool TqexClientContextState::IsInternalPlanningActive() {
    lock_guard<mutex> guard(state_lock);
    return internal_planning_depth > 0;
}

TqexInternalPlanningGuard::TqexInternalPlanningGuard(shared_ptr<TqexClientContextState> state_p)
    : state(std::move(state_p)) {
    state->BeginInternalPlanning();
}

TqexInternalPlanningGuard::~TqexInternalPlanningGuard() {
    state->EndInternalPlanning();
}

TqexHookSnapshot TqexClientContextState::Snapshot() {
    lock_guard<mutex> guard(state_lock);
    return state;
}

shared_ptr<TqexClientContextState> GetOrCreateTqexState(ClientContext &context) {
    return context.registered_state->GetOrCreate<TqexClientContextState>(TQEX_STATE_KEY);
}

void RegisterTqexOptimizerHook(const Connection &connection) {
    OptimizerExtension extension;
    extension.optimize_function = CaptureOptimizedPlan;
    DBConfig::GetConfig(*connection.context).optimizer_extensions.push_back(std::move(extension));
}

void RegisterTqexHookStatusFunction(const Connection &connection) {
    auto &catalog = Catalog::GetSystemCatalog(*connection.context);
    TableFunction function(TQEX_STATUS_FUNCTION, {}, TqexHookStatusFunction, TqexHookStatusBind, TqexHookStatusInit);
    CreateTableFunctionInfo info(function);
    catalog.CreateTableFunction(*connection.context, info);
}

} // namespace tqex
} // namespace duckdb
