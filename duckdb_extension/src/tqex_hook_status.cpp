// SPDX-License-Identifier: Apache-2.0
// Hook status table function (73 columns, including additive col 73 physical_variant),
// plan JSON capture/fingerprinting, telemetry recording, and context state lifecycle.

#include "tqex_optimizer_hook.hpp"

#include "runtime/kernel_registry.hpp"
#include "tqex/native_phase_scope.hpp"
#include "tqex/physical_tqex_execution.hpp"
#include "tqex/resident_column_page_cache.hpp"
#include "tqex/resident_varchar_dictionary_cache.hpp"
#include "tqex_execution_mode.hpp"
#include "tqex_plan_generator.hpp"

#include <cstring>

#include "duckdb/catalog/catalog.hpp"
#include "duckdb/catalog/catalog_entry/table_catalog_entry.hpp"
#include "duckdb/function/table_function.hpp"
#include "duckdb/parser/parsed_data/create_table_function_info.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/planner/operator/logical_aggregate.hpp"
#include "duckdb/planner/operator/logical_comparison_join.hpp"
#include "duckdb/planner/operator/logical_filter.hpp"
#include "duckdb/planner/operator/logical_get.hpp"
#include "duckdb/planner/operator/logical_limit.hpp"
#include "duckdb/planner/operator/logical_order.hpp"
#include "duckdb/planner/operator/logical_top_n.hpp"

namespace duckdb {
namespace tqex {

namespace {

constexpr const char *TQEX_STATUS_FUNCTION = "tqex_hook_status";

struct TqexHookStatusBindData : public TableFunctionData {
    explicit TqexHookStatusBindData(shared_ptr<TqexClientContextState> state_p)
        : state(std::move(state_p)) {
    }

    shared_ptr<TqexClientContextState> state;
};

struct TqexHookStatusGlobalState : public GlobalTableFunctionState {
    explicit TqexHookStatusGlobalState(shared_ptr<TqexClientContextState> state_p)
        : state(std::move(state_p)) {
    }

    shared_ptr<TqexClientContextState> state;
    bool finished = false;
};

unique_ptr<FunctionData> TqexHookStatusBind(ClientContext &context,
                                            TableFunctionBindInput &,
                                            vector<LogicalType> &return_types,
                                            vector<string> &names) {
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
        LogicalType::UBIGINT,
        LogicalType::BOOLEAN,
        LogicalType::UBIGINT,
        LogicalType::BOOLEAN,
        LogicalType::BOOLEAN,
        LogicalType::VARCHAR,
        LogicalType::UBIGINT,
        LogicalType::UBIGINT,
        LogicalType::UBIGINT,
        LogicalType::UBIGINT,
        LogicalType::UBIGINT,
        LogicalType::UBIGINT,
        LogicalType::UBIGINT,
        LogicalType::UBIGINT,
        LogicalType::UBIGINT,
        LogicalType::UBIGINT,
        LogicalType::UBIGINT,
        LogicalType::UBIGINT,
        LogicalType::UBIGINT,
        LogicalType::VARCHAR,
        LogicalType::BOOLEAN,
        LogicalType::VARCHAR,
        LogicalType::UBIGINT,
        LogicalType::UBIGINT,
        LogicalType::UBIGINT,
        LogicalType::UBIGINT,
        LogicalType::UBIGINT,
        LogicalType::UBIGINT,
        LogicalType::UBIGINT,
        LogicalType::UBIGINT,
        LogicalType::UBIGINT,
        LogicalType::UBIGINT,
        LogicalType::UBIGINT,
        LogicalType::UBIGINT,
        LogicalType::UBIGINT,
        LogicalType::UBIGINT,
        LogicalType::UBIGINT,
        LogicalType::UBIGINT,
        LogicalType::VARCHAR,
        LogicalType::UBIGINT,
        LogicalType::BOOLEAN,
        LogicalType::VARCHAR,
        LogicalType::BOOLEAN,
        LogicalType::BOOLEAN,
        LogicalType::BOOLEAN,
        LogicalType::UBIGINT,
        LogicalType::VARCHAR,
        LogicalType::VARCHAR,
        LogicalType::VARCHAR,
        LogicalType::VARCHAR,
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
        "stage_scan_cache_bytes",
        "stage_scan_cache_hit",
        "joined_result_cache_bytes",
        "joined_result_cache_hit",
        "lex_dictionary_cache_hit",
        "lex_dictionary_cache_reason",
        "lex_dictionary_cache_hits",
        "lex_dictionary_cache_misses",
        "lex_dictionary_cache_builds",
        "lex_dictionary_cache_admission_rejections",
        "lex_dictionary_cache_evictions",
        "lex_dictionary_cache_resident_bytes",
        "lex_dictionary_cache_query_bytes",
        "lex_dictionary_cache_peak_bytes",
        "lex_dictionary_cache_requested_peak_bytes",
        "lex_dictionary_cache_available_bytes",
        "lex_dictionary_cache_reserved_headroom_bytes",
        "lex_dictionary_cache_columns_requested",
        "lex_dictionary_cache_columns_hit",
        "lex_dictionary_cache_policy",
        "column_page_cache_hit",
        "column_page_cache_reason",
        "column_page_cache_hits",
        "column_page_cache_misses",
        "column_page_cache_builds",
        "column_page_cache_admission_rejections",
        "column_page_cache_evictions",
        "column_page_cache_resident_bytes",
        "column_page_cache_query_bytes",
        "column_page_cache_peak_bytes",
        "column_page_cache_requested_peak_bytes",
        "column_page_cache_available_bytes",
        "column_page_cache_reserved_headroom_bytes",
        "column_page_cache_pages_requested",
        "column_page_cache_pages_hit",
        "column_page_cache_pages_built",
        "column_page_cache_columns_requested",
        "column_page_cache_columns_hit",
        "column_page_cache_policy",
        "aggregate_batch_cache_bytes",
        "aggregate_batch_cache_hit",
        "cuda_graph_policy",
        "cuda_graph_eligible",
        "cuda_graph_captured",
        "cuda_graph_hit",
        "cuda_graph_replay_count",
        "cuda_graph_reason",
        "kernel_tier",
        "operator_family",
        "physical_variant",
    };
    auto state = GetOrCreateTqexState(context);
    state->MarkHookOptIn();
    return make_uniq<TqexHookStatusBindData>(std::move(state));
}

unique_ptr<GlobalTableFunctionState> TqexHookStatusInit(ClientContext &,
                                                        TableFunctionInitInput &input) {
    auto &bind_data = input.bind_data->Cast<TqexHookStatusBindData>();
    return make_uniq<TqexHookStatusGlobalState>(bind_data.state);
}

void TqexHookStatusFunction(ClientContext &, TableFunctionInput &input,
                            DataChunk &output) {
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
    output.SetValue(23, 0, Value::UBIGINT(snapshot.stage_scan_cache_bytes));
    output.SetValue(24, 0, Value::BOOLEAN(snapshot.stage_scan_cache_hit));
    output.SetValue(25, 0, Value::UBIGINT(snapshot.joined_result_cache_bytes));
    output.SetValue(26, 0, Value::BOOLEAN(snapshot.joined_result_cache_hit));
    output.SetValue(27, 0,
                    Value::BOOLEAN(snapshot.lex_dictionary_cache_hit));
    output.SetValue(28, 0, snapshot.lex_dictionary_cache_reason);
    output.SetValue(29, 0,
                    Value::UBIGINT(snapshot.lex_dictionary_cache_hits));
    output.SetValue(30, 0,
                    Value::UBIGINT(snapshot.lex_dictionary_cache_misses));
    output.SetValue(31, 0,
                    Value::UBIGINT(snapshot.lex_dictionary_cache_builds));
    output.SetValue(
        32, 0,
        Value::UBIGINT(
            snapshot.lex_dictionary_cache_admission_rejections));
    output.SetValue(33, 0,
                    Value::UBIGINT(snapshot.lex_dictionary_cache_evictions));
    output.SetValue(
        34, 0,
        Value::UBIGINT(snapshot.lex_dictionary_cache_resident_bytes));
    output.SetValue(35, 0,
                    Value::UBIGINT(snapshot.lex_dictionary_cache_query_bytes));
    output.SetValue(36, 0,
                    Value::UBIGINT(snapshot.lex_dictionary_cache_peak_bytes));
    output.SetValue(
        37, 0,
        Value::UBIGINT(
            snapshot.lex_dictionary_cache_requested_peak_bytes));
    output.SetValue(
        38, 0,
        Value::UBIGINT(snapshot.lex_dictionary_cache_available_bytes));
    output.SetValue(
        39, 0,
        Value::UBIGINT(
            snapshot.lex_dictionary_cache_reserved_headroom_bytes));
    output.SetValue(
        40, 0,
        Value::UBIGINT(snapshot.lex_dictionary_cache_columns_requested));
    output.SetValue(41, 0,
                    Value::UBIGINT(snapshot.lex_dictionary_cache_columns_hit));
    output.SetValue(42, 0, snapshot.lex_dictionary_cache_policy);
    output.SetValue(43, 0,
                    Value::BOOLEAN(snapshot.column_page_cache_hit));
    output.SetValue(44, 0, snapshot.column_page_cache_reason);
    output.SetValue(45, 0,
                    Value::UBIGINT(snapshot.column_page_cache_hits));
    output.SetValue(46, 0,
                    Value::UBIGINT(snapshot.column_page_cache_misses));
    output.SetValue(47, 0,
                    Value::UBIGINT(snapshot.column_page_cache_builds));
    output.SetValue(
        48, 0,
        Value::UBIGINT(snapshot.column_page_cache_admission_rejections));
    output.SetValue(49, 0,
                    Value::UBIGINT(snapshot.column_page_cache_evictions));
    output.SetValue(
        50, 0,
        Value::UBIGINT(snapshot.column_page_cache_resident_bytes));
    output.SetValue(51, 0,
                    Value::UBIGINT(snapshot.column_page_cache_query_bytes));
    output.SetValue(52, 0,
                    Value::UBIGINT(snapshot.column_page_cache_peak_bytes));
    output.SetValue(
        53, 0,
        Value::UBIGINT(snapshot.column_page_cache_requested_peak_bytes));
    output.SetValue(
        54, 0,
        Value::UBIGINT(snapshot.column_page_cache_available_bytes));
    output.SetValue(
        55, 0,
        Value::UBIGINT(snapshot.column_page_cache_reserved_headroom_bytes));
    output.SetValue(
        56, 0,
        Value::UBIGINT(snapshot.column_page_cache_pages_requested));
    output.SetValue(57, 0,
                    Value::UBIGINT(snapshot.column_page_cache_pages_hit));
    output.SetValue(58, 0,
                    Value::UBIGINT(snapshot.column_page_cache_pages_built));
    output.SetValue(
        59, 0,
        Value::UBIGINT(snapshot.column_page_cache_columns_requested));
    output.SetValue(
        60, 0,
        Value::UBIGINT(snapshot.column_page_cache_columns_hit));
    output.SetValue(61, 0, snapshot.column_page_cache_policy);
    output.SetValue(
        62, 0, Value::UBIGINT(snapshot.aggregate_batch_cache_bytes));
    output.SetValue(
        63, 0, Value::BOOLEAN(snapshot.aggregate_batch_cache_hit));
    output.SetValue(64, 0, snapshot.cuda_graph_policy);
    output.SetValue(65, 0, Value::BOOLEAN(snapshot.cuda_graph_eligible));
    output.SetValue(66, 0, Value::BOOLEAN(snapshot.cuda_graph_captured));
    output.SetValue(67, 0, Value::BOOLEAN(snapshot.cuda_graph_hit));
    output.SetValue(
        68, 0, Value::UBIGINT(snapshot.cuda_graph_replay_count));
    output.SetValue(69, 0, snapshot.cuda_graph_reason);
    output.SetValue(70, 0, snapshot.kernel_tier);
    output.SetValue(71, 0, snapshot.operator_family);
    output.SetValue(72, 0, snapshot.physical_variant);
    data.finished = true;
}

// The optimizer hook publishes the DuckDB plan as debug JSON. Rebuilding that
// JSON on every execution is pure instrumentation overhead inside the timed
// path, and repeated executions of one statement produce byte-identical JSON.
// The fingerprint below mirrors every field TqexPlanGenerator serializes, so a
// stable fingerprint lets the hook reuse the previous serialization instead of
// rebuilding it while still tracking real plan changes.
void MixFingerprint(uint64_t &state, uint64_t value) {
    state ^= value + 0x9e3779b97f4a7c15ULL + (state << 6) + (state >> 2);
}

// Value::Hash() materializes a one-element vector pair per call, which is far
// too heavy for a per-constant fingerprint on aggregate-heavy plans. Hash the
// scalar payloads directly and fall back to Value::Hash() only for the rare
// composite constant.
void MixConstantFingerprint(uint64_t &state, const Value &value) {
    MixFingerprint(state, static_cast<uint64_t>(value.type().id()));
    if (value.IsNull()) {
        return;
    }
    switch (value.type().id()) {
    case LogicalTypeId::BOOLEAN:
        MixFingerprint(state, value.GetValue<bool>() ? 1ULL : 0ULL);
        break;
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::BIGINT:
        MixFingerprint(state, static_cast<uint64_t>(value.GetValue<int64_t>()));
        break;
    case LogicalTypeId::UTINYINT:
    case LogicalTypeId::USMALLINT:
    case LogicalTypeId::UINTEGER:
    case LogicalTypeId::UBIGINT:
        MixFingerprint(state, static_cast<uint64_t>(value.GetValue<uint64_t>()));
        break;
    case LogicalTypeId::FLOAT:
    case LogicalTypeId::DOUBLE: {
        const auto number = value.GetValue<double>();
        uint64_t bits = 0;
        std::memcpy(&bits, &number, sizeof(bits));
        MixFingerprint(state, bits);
        break;
    }
    case LogicalTypeId::VARCHAR: {
        const auto &text = StringValue::Get(value);
        MixFingerprint(state, Hash(text.c_str(), text.size()));
        break;
    }
    default:
        MixFingerprint(state, value.Hash());
        break;
    }
}

uint64_t FingerprintExpression(const Expression &expression) {
    uint64_t state = 0xcbf29ce484222325ULL;
    MixFingerprint(state, static_cast<uint64_t>(expression.expression_class));
    MixFingerprint(state, static_cast<uint64_t>(expression.GetExpressionType()));
    MixFingerprint(state, expression.return_type.Hash());
    MixFingerprint(state, Hash(expression.alias.c_str(), expression.alias.size()));
    switch (expression.expression_class) {
    case ExpressionClass::BOUND_REF:
        MixFingerprint(
            state,
            static_cast<uint64_t>(expression.Cast<BoundReferenceExpression>().index));
        break;
    case ExpressionClass::BOUND_CONSTANT: {
        auto &constant = expression.Cast<BoundConstantExpression>();
        MixConstantFingerprint(state, constant.value);
        break;
    }
    case ExpressionClass::BOUND_FUNCTION: {
        auto &function = expression.Cast<BoundFunctionExpression>();
        MixFingerprint(state, Hash(function.function.name.c_str(), function.function.name.size()));
        break;
    }
    case ExpressionClass::BOUND_AGGREGATE: {
        auto &aggregate = expression.Cast<BoundAggregateExpression>();
        MixFingerprint(state,
                       Hash(aggregate.function.name.c_str(), aggregate.function.name.size()));
        MixFingerprint(state, aggregate.IsDistinct() ? 1ULL : 0ULL);
        break;
    }
    default:
        break;
    }
    ExpressionIterator::EnumerateChildren(expression, [&](const Expression &child) {
        MixFingerprint(state, FingerprintExpression(child));
    });
    return state;
}

uint64_t FingerprintOperator(const LogicalOperator &op) {
    uint64_t state = 0x84222325cbf29ce4ULL;
    MixFingerprint(state, static_cast<uint64_t>(op.type));
    for (const auto &expression : op.expressions) {
        MixFingerprint(state, FingerprintExpression(*expression));
    }
    switch (op.type) {
    case LogicalOperatorType::LOGICAL_GET: {
        auto &get = op.Cast<LogicalGet>();
        auto table = get.GetTable();
        MixFingerprint(state, table ? Hash(table->name.c_str(), table->name.size()) : 0ULL);
        for (auto index : get.projection_ids) {
            MixFingerprint(state, static_cast<uint64_t>(index));
        }
        for (const auto &column : get.GetColumnIds()) {
            MixFingerprint(state, static_cast<uint64_t>(column.GetPrimaryIndex()));
        }
        break;
    }
    case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
        auto &aggregate = op.Cast<LogicalAggregate>();
        for (const auto &group : aggregate.groups) {
            MixFingerprint(state, FingerprintExpression(*group));
        }
        break;
    }
    case LogicalOperatorType::LOGICAL_FILTER:
        for (auto index : op.Cast<LogicalFilter>().projection_map) {
            MixFingerprint(state, static_cast<uint64_t>(index));
        }
        break;
    case LogicalOperatorType::LOGICAL_ORDER_BY:
        for (const auto &order : op.Cast<LogicalOrder>().orders) {
            MixFingerprint(state, FingerprintExpression(*order.expression));
            MixFingerprint(state, static_cast<uint64_t>(order.type));
        }
        break;
    case LogicalOperatorType::LOGICAL_TOP_N: {
        auto &top_n = op.Cast<LogicalTopN>();
        for (const auto &order : top_n.orders) {
            MixFingerprint(state, FingerprintExpression(*order.expression));
            MixFingerprint(state, static_cast<uint64_t>(order.type));
        }
        MixFingerprint(state, static_cast<uint64_t>(top_n.limit));
        MixFingerprint(state, static_cast<uint64_t>(top_n.offset));
        break;
    }
    case LogicalOperatorType::LOGICAL_LIMIT: {
        auto &limit = op.Cast<LogicalLimit>();
        MixFingerprint(state, static_cast<uint64_t>(limit.limit_val.Type()));
        if (limit.limit_val.Type() == LimitNodeType::CONSTANT_VALUE) {
            MixFingerprint(state, static_cast<uint64_t>(limit.limit_val.GetConstantValue()));
        }
        MixFingerprint(state, static_cast<uint64_t>(limit.offset_val.Type()));
        if (limit.offset_val.Type() == LimitNodeType::CONSTANT_VALUE) {
            MixFingerprint(state, static_cast<uint64_t>(limit.offset_val.GetConstantValue()));
        }
        break;
    }
    case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
    case LogicalOperatorType::LOGICAL_DELIM_JOIN: {
        auto &join = op.Cast<LogicalComparisonJoin>();
        MixFingerprint(state, static_cast<uint64_t>(join.join_type));
        for (const auto &condition : join.conditions) {
            MixFingerprint(state, static_cast<uint64_t>(condition.comparison));
            MixFingerprint(state, FingerprintExpression(*condition.left));
            MixFingerprint(state, FingerprintExpression(*condition.right));
        }
        break;
    }
    default:
        break;
    }
    for (const auto &child : op.children) {
        MixFingerprint(state, FingerprintOperator(*child));
    }
    return state;
}

} // namespace

TqexClientContextState::~TqexClientContextState() {
    if (resident_column_page_registry) {
        resident_column_page_registry->Clear();
    }
    if (resident_varchar_dictionary_registry) {
        resident_varchar_dictionary_registry->Clear();
    }
    ClearTqexResidentCache(this);
    resident_column_page_registry.reset();
    resident_varchar_dictionary_registry.reset();
    resident_cache_ledger.reset();
}

void TqexClientContextState::QueryBegin(ClientContext &) {
    lock_guard<mutex> guard(state_lock);
    if (internal_planning_depth > 0) {
        return;
    }
    query_epoch_sequence++;
    if (query_epoch_sequence == 0) {
        query_epoch_sequence++;
    }
    current_query_epoch = query_epoch_sequence;
    prepared_policy_proof = TqexPreparedPolicyProof();
    InvalidateOptimizerPlanningLocked();
}

void TqexClientContextState::QueryEnd(ClientContext &,
                                      optional_ptr<ErrorData>) {
    lock_guard<mutex> guard(state_lock);
    if (internal_planning_depth > 0) {
        return;
    }
    InvalidateOptimizerPlanningLocked();
    current_query_epoch = 0;
    prepared_policy_proof = TqexPreparedPolicyProof();
}

bool TqexClientContextState::CanRequestRebind() {
    return true;
}

RebindQueryInfo TqexClientContextState::OnPlanningError(ClientContext &,
                                                        SQLStatement &,
                                                        ErrorData &) {
    if (!IsInternalPlanningActive()) {
        InvalidateOptimizerPlanning();
    }
    return RebindQueryInfo::DO_NOT_REBIND;
}

void TqexClientContextState::CapturePlan(const LogicalOperator &plan) {
    tqex::NativePhaseScope phase_scope("capture_plan");
    const auto fingerprint = FingerprintOperator(plan);
    {
        lock_guard<mutex> guard(state_lock);
        if (plan_json_fingerprint_valid && fingerprint == last_plan_fingerprint) {
            state.previous_plan_json = state.last_plan_json;
            state.last_error.clear();
            state.captured_plans++;
            return;
        }
    }
    string plan_json;
    try {
        plan_json = TqexPlanGenerator::CreatePlanJson(plan);
    } catch (std::exception &exception) {
        lock_guard<mutex> guard(state_lock);
        state.last_error = exception.what();
        return;
    } catch (...) {
        lock_guard<mutex> guard(state_lock);
        state.last_error = "unknown plan capture error";
        return;
    }
    lock_guard<mutex> guard(state_lock);
    state.previous_plan_json = std::move(state.last_plan_json);
    state.last_plan_json = std::move(plan_json);
    last_plan_fingerprint = fingerprint;
    plan_json_fingerprint_valid = true;
    state.last_error.clear();
    state.captured_plans++;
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

void TqexClientContextState::RecordExecutionPath(string kernel_tier_p,
                                                 string operator_family_p) {
    string resolved_variant;
    if (operator_family_p.empty() || kernel_tier_p == "none") {
        resolved_variant.clear();
    } else if (kernel_tier_p == "duckdb_fallback" ||
               operator_family_p == "duckdb" ||
               operator_family_p == "subtree_cpu_fallback") {
        resolved_variant = "duckdb";
    } else {
        // Honest telemetry: never relabel a legacy GPU path with an unrelated forced variant ID.
        // Forced GPU variants route directly through TcrFragmentExecutor (RecordTcrFragmentExecution).
        resolved_variant =
            KernelRegistry::Instance().DefaultVariantForLegacyFamily(
                operator_family_p);
        if (resolved_variant.empty()) {
            resolved_variant = operator_family_p;
        }
    }
    lock_guard<mutex> guard(state_lock);
    state.kernel_tier = std::move(kernel_tier_p);
    state.operator_family = std::move(operator_family_p);
    state.physical_variant = std::move(resolved_variant);
}

void TqexClientContextState::RecordTcrFragmentExecution(string kernel_tier_p,
                                                        string operator_family_p,
                                                        string physical_variant_p, string host_work) {
    auto registry = GetOrCreateResidentVarcharDictionaryRegistry();
    auto column_registry = GetOrCreateResidentColumnPageRegistry();
    registry->BeginQuery();
    column_registry->BeginQuery();
    lock_guard<mutex> guard(state_lock);
    state.native_query_executions++;
    state.selected_engine = "tqex";
    state.kernel_tier = std::move(kernel_tier_p);
    state.operator_family = std::move(operator_family_p);
    state.physical_variant = std::move(physical_variant_p);
    // Preserve the 73-column status contract and replace per-execution scope
    // on each invocation, including repeated executions of a prepared plan.
    const auto detail = state.support_message.find(" [host_scalar_rows=");
    if (detail != string::npos) state.support_message.resize(detail);
    state.support_message += host_work;
    state.last_native_error.clear();
    state.native_scan_time_ns = 0;
    state.native_append_time_ns = 0;
    state.native_compute_time_ns = 0;
    state.stage_scan_cache_hit = false;
    state.stage_scan_cache_bytes = 0;
    state.joined_result_cache_hit = false;
    state.joined_result_cache_bytes = 0;
    state.aggregate_batch_cache_hit = false;
    state.aggregate_batch_cache_bytes = 0;
    state.cuda_graph_hit = false;
}

void TqexClientContextState::RecordForcedVariantFailure(TqexExecutionMode requested_mode,
                                                        string detail,
                                                        bool strict_required) {
    lock_guard<mutex> guard(state_lock);
    state.requested_mode = TqexExecutionModeName(requested_mode);
    state.selected_engine = strict_required ? "none" : "duckdb";
    state.support_code = "UNSUPPORTED_OPERATION";
    state.support_message = detail;
    state.native_physical_children = 0;
    state.last_native_error = std::move(detail);
    state.kernel_tier = strict_required ? "none" : "duckdb_fallback";
    state.operator_family = strict_required ? "" : "duckdb";
    state.physical_variant = strict_required ? "" : "duckdb";
}

void TqexClientContextState::RecordPreparedDuckDbFallback() {
    lock_guard<mutex> guard(state_lock);
    state.selected_engine = "duckdb";
    state.kernel_tier = "duckdb_fallback";
    state.operator_family = "duckdb";
    state.physical_variant = "duckdb";
}

void TqexClientContextState::RecordNativeProfile(idx_t scan_time_ns,
                                                 idx_t append_time_ns,
                                                 idx_t compute_time_ns) {
    lock_guard<mutex> guard(state_lock);
    state.native_scan_time_ns = scan_time_ns;
    state.native_append_time_ns = append_time_ns;
    state.native_compute_time_ns = compute_time_ns;
}

void TqexClientContextState::RecordFusionDecision(TqexFusionPolicy policy,
                                                  bool selected) {
    lock_guard<mutex> guard(state_lock);
    state.expression_fusion_policy = TqexFusionPolicyName(policy);
    state.expression_fusion_selected = selected;
}

void TqexClientContextState::RecordStageScanCache(bool hit, idx_t byte_size) {
    lock_guard<mutex> guard(state_lock);
    state.stage_scan_cache_hit = hit;
    state.stage_scan_cache_bytes = byte_size;
}

void TqexClientContextState::RecordJoinedResultCache(bool hit,
                                                     idx_t byte_size) {
    lock_guard<mutex> guard(state_lock);
    state.joined_result_cache_hit = hit;
    state.joined_result_cache_bytes = byte_size;
}

void TqexClientContextState::RecordAggregateBatchCache(bool hit,
                                                       idx_t byte_size) {
    lock_guard<mutex> guard(state_lock);
    state.aggregate_batch_cache_hit = hit;
    state.aggregate_batch_cache_bytes = byte_size;
}

void TqexClientContextState::RecordCudaGraph(
    TqexFusionPolicy policy, bool eligible, bool captured, bool hit,
    idx_t replay_count, string reason) {
    lock_guard<mutex> guard(state_lock);
    state.cuda_graph_policy = TqexFusionPolicyName(policy);
    state.cuda_graph_eligible = eligible;
    state.cuda_graph_captured = captured;
    state.cuda_graph_hit = hit;
    state.cuda_graph_replay_count = replay_count;
    state.cuda_graph_reason = std::move(reason);
}

void TqexClientContextState::RecordResidentVarcharDictionaryPolicy(
    ResidentVarcharDictionaryPolicy policy) {
    lock_guard<mutex> guard(state_lock);
    state.lex_dictionary_cache_policy =
        ResidentVarcharDictionaryPolicyName(policy);
}

void TqexClientContextState::RecordResidentColumnPagePolicy(
    ResidentColumnPagePolicy policy) {
    lock_guard<mutex> guard(state_lock);
    state.column_page_cache_policy = ResidentColumnPagePolicyName(policy);
}

void TqexClientContextState::RecordSupportDecision(
    TqexExecutionMode requested_mode_p, string selected_engine_p,
    const TqexSupportDecision &decision, idx_t native_physical_children_p) {
    lock_guard<mutex> guard(state_lock);
    state.requested_mode = TqexExecutionModeName(requested_mode_p);
    state.selected_engine = std::move(selected_engine_p);
    state.support_code = TqexSupportCodeName(decision.code);
    state.support_message = decision.message;
    state.support_plan_path = decision.plan_path;
    state.native_physical_children = native_physical_children_p;
}

void TqexClientContextState::InvalidateOptimizerPlanningLocked() {
    active_optimizer_epoch = TqexOptimizerEpoch();
    pending_semantic_filters_epoch = TqexOptimizerEpoch();
    pending_native_candidate_epoch = TqexOptimizerEpoch();
    optimizer_epoch_armed = false;
    optimizer_post_completed = false;
    pending_native_candidate = NativePlanCandidate();
    pending_reject_duckdb_fallback = false;
    pending_semantic_filters = TqexSemanticFilterCapture();
}

bool TqexClientContextState::IsActiveOptimizerEpochLocked(
    const TqexOptimizerEpoch &epoch) const {
    return epoch.IsValid() && optimizer_epoch_armed &&
           epoch == active_optimizer_epoch &&
           epoch.query == current_query_epoch;
}

TqexOptimizerEpoch TqexClientContextState::BeginOptimizerPlanning() {
    lock_guard<mutex> guard(state_lock);
    if (current_query_epoch == 0) {
        query_epoch_sequence++;
        if (query_epoch_sequence == 0) {
            query_epoch_sequence++;
        }
        current_query_epoch = query_epoch_sequence;
    }
    InvalidateOptimizerPlanningLocked();
    optimizer_epoch_sequence++;
    if (optimizer_epoch_sequence == 0) {
        optimizer_epoch_sequence++;
    }
    active_optimizer_epoch.query = current_query_epoch;
    active_optimizer_epoch.optimizer = optimizer_epoch_sequence;
    optimizer_epoch_armed = true;
    return active_optimizer_epoch;
}

void TqexClientContextState::AbandonOptimizerPlanning(
    const TqexOptimizerEpoch &epoch) {
    lock_guard<mutex> guard(state_lock);
    if (IsActiveOptimizerEpochLocked(epoch)) {
        InvalidateOptimizerPlanningLocked();
    }
}

bool TqexClientContextState::CaptureSemanticFilters(
    const TqexOptimizerEpoch &epoch, TqexSemanticFilterCapture capture) {
    lock_guard<mutex> guard(state_lock);
    if (!IsActiveOptimizerEpochLocked(epoch) || optimizer_post_completed) {
        return false;
    }
    pending_semantic_filters = std::move(capture);
    pending_semantic_filters_epoch = epoch;
    return true;
}

bool TqexClientContextState::TakeSemanticFiltersForPost(
    TqexOptimizerEpoch &epoch, TqexSemanticFilterCapture &capture) {
    lock_guard<mutex> guard(state_lock);
    if (!optimizer_epoch_armed || optimizer_post_completed ||
        !pending_semantic_filters_epoch.IsValid() ||
        pending_semantic_filters_epoch != active_optimizer_epoch ||
        active_optimizer_epoch.query != current_query_epoch) {
        return false;
    }
    epoch = active_optimizer_epoch;
    capture = std::move(pending_semantic_filters);
    pending_semantic_filters = TqexSemanticFilterCapture();
    pending_semantic_filters_epoch = TqexOptimizerEpoch();
    return true;
}

bool TqexClientContextState::CaptureNativeCandidate(
    const TqexOptimizerEpoch &epoch, NativePlanCandidate candidate,
    bool reject_duckdb_fallback) {
    lock_guard<mutex> guard(state_lock);
    if (!IsActiveOptimizerEpochLocked(epoch)) {
        return false;
    }
    if (optimizer_post_completed) {
        if (!pending_native_candidate.plan && !candidate.plan &&
            candidate.decision.code != TqexSupportCode::NOT_EVALUATED) {
            pending_native_candidate.decision = std::move(candidate.decision);
            pending_reject_duckdb_fallback = pending_reject_duckdb_fallback || reject_duckdb_fallback;
            return true;
        }
        return false;
    }
    pending_native_candidate = std::move(candidate);
    pending_reject_duckdb_fallback = reject_duckdb_fallback;
    pending_native_candidate_epoch = epoch;
    optimizer_post_completed = true;
    return true;
}

NativePlanCandidate TqexClientContextState::TakeNativeCandidate(
    bool &reject_duckdb_fallback, bool &epoch_matched) {
    lock_guard<mutex> guard(state_lock);
    epoch_matched = optimizer_epoch_armed && optimizer_post_completed &&
                    pending_native_candidate_epoch.IsValid() &&
                    pending_native_candidate_epoch == active_optimizer_epoch &&
                    active_optimizer_epoch.query == current_query_epoch;
    NativePlanCandidate result;
    reject_duckdb_fallback = false;
    if (epoch_matched) {
        result = std::move(pending_native_candidate);
        reject_duckdb_fallback = pending_reject_duckdb_fallback;
    }
    InvalidateOptimizerPlanningLocked();
    return result;
}

void TqexClientContextState::InvalidateOptimizerPlanning() {
    lock_guard<mutex> guard(state_lock);
    InvalidateOptimizerPlanningLocked();
}

void TqexClientContextState::MarkHookOptIn() {
    lock_guard<mutex> guard(state_lock);
    hook_opted_in = true;
}

bool TqexClientContextState::IsHookOptedIn() {
    lock_guard<mutex> guard(state_lock);
    return hook_opted_in;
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

TqexInternalPlanningGuard::TqexInternalPlanningGuard(
    shared_ptr<TqexClientContextState> state_p)
    : state(std::move(state_p)) {
    state->BeginInternalPlanning();
}

TqexInternalPlanningGuard::~TqexInternalPlanningGuard() {
    state->EndInternalPlanning();
}

TqexHookSnapshot TqexClientContextState::Snapshot() {
    TqexHookSnapshot result;
    auto registry = GetOrCreateResidentVarcharDictionaryRegistry();
    auto column_registry = GetOrCreateResidentColumnPageRegistry();
    {
        lock_guard<mutex> guard(state_lock);
        result = state;
    }
    const auto metrics = registry->Metrics();
    result.lex_dictionary_cache_hit = metrics.last_query_hit;
    result.lex_dictionary_cache_reason =
        ResidentVarcharDictionaryReasonName(metrics.last_reason);
    result.lex_dictionary_cache_hits = metrics.hits;
    result.lex_dictionary_cache_misses = metrics.misses;
    result.lex_dictionary_cache_builds = metrics.builds;
    result.lex_dictionary_cache_admission_rejections =
        metrics.admission_rejections;
    result.lex_dictionary_cache_evictions = metrics.evictions;
    result.lex_dictionary_cache_resident_bytes = metrics.resident_bytes;
    result.lex_dictionary_cache_query_bytes = metrics.query_bytes;
    result.lex_dictionary_cache_peak_bytes = metrics.peak_bytes;
    result.lex_dictionary_cache_requested_peak_bytes =
        metrics.requested_peak_bytes;
    result.lex_dictionary_cache_available_bytes = metrics.available_bytes;
    result.lex_dictionary_cache_reserved_headroom_bytes =
        metrics.reserved_headroom_bytes;
    result.lex_dictionary_cache_columns_requested =
        metrics.columns_requested;
    result.lex_dictionary_cache_columns_hit = metrics.columns_hit;
    const auto column_metrics = column_registry->Metrics();
    result.column_page_cache_hit = column_metrics.last_query_hit;
    result.column_page_cache_reason =
        ResidentColumnPageReasonName(column_metrics.last_reason);
    result.column_page_cache_hits = column_metrics.hits;
    result.column_page_cache_misses = column_metrics.misses;
    result.column_page_cache_builds = column_metrics.builds;
    result.column_page_cache_admission_rejections =
        column_metrics.admission_rejections;
    result.column_page_cache_evictions = column_metrics.evictions;
    result.column_page_cache_resident_bytes =
        column_metrics.resident_bytes;
    result.column_page_cache_query_bytes = column_metrics.query_bytes;
    result.column_page_cache_peak_bytes = column_metrics.peak_bytes;
    result.column_page_cache_requested_peak_bytes =
        column_metrics.requested_peak_bytes;
    result.column_page_cache_available_bytes =
        column_metrics.available_bytes;
    result.column_page_cache_reserved_headroom_bytes =
        column_metrics.reserved_headroom_bytes;
    result.column_page_cache_pages_requested =
        column_metrics.pages_requested;
    result.column_page_cache_pages_hit = column_metrics.pages_hit;
    result.column_page_cache_pages_built = column_metrics.pages_built;
    result.column_page_cache_columns_requested =
        column_metrics.columns_requested;
    result.column_page_cache_columns_hit = column_metrics.columns_hit;
    return result;
}

shared_ptr<ResidentCacheLedger>
TqexClientContextState::GetOrCreateResidentCacheLedger() {
    lock_guard<mutex> guard(state_lock);
    if (!resident_cache_ledger) {
        resident_cache_ledger =
            shared_ptr<ResidentCacheLedger>(new ResidentCacheLedger());
    }
    return resident_cache_ledger;
}

shared_ptr<ResidentVarcharDictionaryRegistry>
TqexClientContextState::GetOrCreateResidentVarcharDictionaryRegistry() {
    lock_guard<mutex> guard(state_lock);
    if (!resident_cache_ledger) {
        resident_cache_ledger =
            shared_ptr<ResidentCacheLedger>(new ResidentCacheLedger());
    }
    if (!resident_varchar_dictionary_registry) {
        resident_varchar_dictionary_registry =
            shared_ptr<ResidentVarcharDictionaryRegistry>(
                new ResidentVarcharDictionaryRegistry(
                    resident_cache_ledger));
    }
    return resident_varchar_dictionary_registry;
}

shared_ptr<ResidentColumnPageRegistry>
TqexClientContextState::GetOrCreateResidentColumnPageRegistry() {
    lock_guard<mutex> guard(state_lock);
    if (!resident_cache_ledger) {
        resident_cache_ledger =
            shared_ptr<ResidentCacheLedger>(new ResidentCacheLedger());
    }
    if (!resident_column_page_registry) {
        resident_column_page_registry =
            shared_ptr<ResidentColumnPageRegistry>(
                new ResidentColumnPageRegistry(resident_cache_ledger));
    }
    return resident_column_page_registry;
}

void RegisterTqexHookStatusFunction(const Connection &connection) {
    auto &catalog = Catalog::GetSystemCatalog(*connection.context);
    TableFunction function(TQEX_STATUS_FUNCTION, {}, TqexHookStatusFunction,
                           TqexHookStatusBind, TqexHookStatusInit);
    CreateTableFunctionInfo info(function);
    catalog.CreateTableFunction(*connection.context, info);
}

} // namespace tqex
} // namespace duckdb
