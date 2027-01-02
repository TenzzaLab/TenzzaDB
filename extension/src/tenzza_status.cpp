// SPDX-License-Identifier: Apache-2.0
// Read-only tenzza_status() table function (exact 26 active columns),
// plan JSON capture/fingerprinting, telemetry recording, and context state lifecycle.

#include "tenzza_optimizer_hook.hpp"

#include "abi/engine_loader.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/primitives_loader.hpp"
#include "abi/string_expr_loader.hpp"
#include "planner/kernel_registry.hpp"
#include "planner/plan_json_serializer.hpp"
#include "tenzza_execution_mode.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <thread>

#include "duckdb/catalog/catalog.hpp"
#include "duckdb/catalog/catalog_entry/table_catalog_entry.hpp"
#include "duckdb/function/table_function.hpp"
#include "duckdb/main/config.hpp"
#include "duckdb/main/database.hpp"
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
namespace tenzza {

namespace {

constexpr const char *TENZZA_STATUS_FUNCTION = "tenzza_status";
constexpr const char *TENZZA_SCHEDULER_STATS_FUNCTION = "tenzza_scheduler_stats";

const char *TenzzaGpuSchedTransportName(uint32_t kind) {
    switch (static_cast<TenzzaGpuSchedTransportKind>(kind)) {
    case TENZZA_GPUSCHED_TRANSPORT_PREAD:
        return "pread";
    case TENZZA_GPUSCHED_TRANSPORT_IO_URING:
        return "io_uring";
    case TENZZA_GPUSCHED_TRANSPORT_GDS:
        return "gds";
    case TENZZA_GPUSCHED_TRANSPORT_METAL_UMA:
        return "metal_uma";
    case TENZZA_GPUSCHED_TRANSPORT_NONE:
    default:
        return "none";
    }
}

uint32_t DetectMaxCpuCores() {
    const unsigned int hw = std::thread::hardware_concurrency();
    uint32_t cores = (hw > 0u) ? static_cast<uint32_t>(hw) : 1u;
    if (const char *env = std::getenv("TENZZA_MAX_CPU_THREADS")) {
        if (env[0] != '\0') {
            char *end = nullptr;
            const long parsed = std::strtol(env, &end, 10);
            if (end != nullptr && *end == '\0' && parsed > 0 && parsed <= 1024) {
                cores = static_cast<uint32_t>(parsed);
            }
        }
    }
    return cores;
}

struct TenzzaStatusBindData : public TableFunctionData {
    explicit TenzzaStatusBindData(shared_ptr<TenzzaClientContextState> state_p)
        : state(std::move(state_p)) {
    }

    shared_ptr<TenzzaClientContextState> state;
};

struct TenzzaStatusGlobalState : public GlobalTableFunctionState {
    explicit TenzzaStatusGlobalState(shared_ptr<TenzzaClientContextState> state_p)
        : state(std::move(state_p)) {
    }

    shared_ptr<TenzzaClientContextState> state;
    bool finished = false;
};

unique_ptr<FunctionData> TenzzaStatusBind(ClientContext &context,
                                          TableFunctionBindInput &,
                                          vector<LogicalType> &return_types,
                                          vector<string> &names) {
    // Exact 26-column tenzza_status() schema.
    return_types = {
        LogicalType::VARCHAR,   // 0: extension_version
        LogicalType::VARCHAR,   // 1: execution_mode
        LogicalType::BOOLEAN,   // 2: required
        LogicalType::VARCHAR,   // 3: device
        LogicalType::BOOLEAN,   // 4: engine_loaded
        LogicalType::BOOLEAN,   // 5: gpu_available
        LogicalType::UINTEGER,  // 6: gpu_device_count
        LogicalType::UINTEGER,  // 7: active_cpu_threads
        LogicalType::UINTEGER,  // 8: max_cpu_cores
        LogicalType::UBIGINT,   // 9: native_query_executions
        LogicalType::UBIGINT,   // 10: cpu_fallback_executions
        LogicalType::UBIGINT,   // 11: native_physical_children
        LogicalType::VARCHAR,   // 12: selected_engine
        LogicalType::VARCHAR,   // 13: physical_variant
        LogicalType::VARCHAR,   // 14: kernel_tier
        LogicalType::VARCHAR,   // 15: operator_family
        LogicalType::VARCHAR,   // 16: support_code
        LogicalType::VARCHAR,   // 17: support_message
        LogicalType::VARCHAR,   // 18: expression_fusion_policy
        LogicalType::BOOLEAN,   // 19: expression_fusion_selected
        LogicalType::UBIGINT,   // 20: captured_plans
        LogicalType::VARCHAR,   // 21: last_plan_json
        LogicalType::UBIGINT,   // 22: native_scan_time_ns
        LogicalType::UBIGINT,   // 23: native_append_time_ns
        LogicalType::UBIGINT,   // 24: native_compute_time_ns
        LogicalType::VARCHAR,   // 25: last_error
    };
    names = {
        "extension_version",
        "execution_mode",
        "required",
        "device",
        "engine_loaded",
        "gpu_available",
        "gpu_device_count",
        "active_cpu_threads",
        "max_cpu_cores",
        "native_query_executions",
        "cpu_fallback_executions",
        "native_physical_children",
        "selected_engine",
        "physical_variant",
        "kernel_tier",
        "operator_family",
        "support_code",
        "support_message",
        "expression_fusion_policy",
        "expression_fusion_selected",
        "captured_plans",
        "last_plan_json",
        "native_scan_time_ns",
        "native_append_time_ns",
        "native_compute_time_ns",
        "last_error",
    };
    auto state = GetOrCreateTenzzaState(context);
    return make_uniq<TenzzaStatusBindData>(std::move(state));
}

unique_ptr<GlobalTableFunctionState> TenzzaStatusInit(ClientContext &,
                                                      TableFunctionInitInput &input) {
    auto &bind_data = input.bind_data->Cast<TenzzaStatusBindData>();
    return make_uniq<TenzzaStatusGlobalState>(bind_data.state);
}

void TenzzaStatusFunction(ClientContext &context, TableFunctionInput &input,
                          DataChunk &output) {
    auto &data = input.global_state->Cast<TenzzaStatusGlobalState>();
    if (data.finished) {
        return;
    }
    const TenzzaHookSnapshot snapshot = data.state->Snapshot();
    const string active_mode = TenzzaExecutionModeName(GetTenzzaExecutionMode(context));
    const bool active_required = IsTenzzaRequired(context);
    const string active_device = GetTenzzaDevice(context);
    const string active_fusion = TenzzaFusionPolicyName(GetTenzzaFusionPolicy(context));

    // Strictly read-only lock-free checks: NEVER triggers dlopen or GPU driver init.
    const bool engine_loaded = NativeEngineBackend::IsEngineLoadedNow() ||
                               IsAnalyticalEngineLoadedNow() ||
                               IsPrimitivesEngineLoadedNow() ||
                               IsStringExprEngineLoadedNow();
    const bool gpu_available = NativeEngineBackend::IsFastScanReadyNow() ||
                               IsAnalyticalGpuAvailableNow();
    const uint32_t gpu_device_count = std::max(NativeEngineBackend::CachedGpuDeviceCountNow(),
                                               CachedAnalyticalGpuDeviceCountNow());
    const uint32_t active_cpu_threads =
        static_cast<uint32_t>(DBConfig::GetConfig(context).options.maximum_threads);
    const uint32_t max_cpu_cores = DetectMaxCpuCores();

    output.SetCardinality(1);
    output.SetValue(0, 0, Value(DuckDB::LibraryVersion()));
    output.SetValue(1, 0, Value(active_mode));
    output.SetValue(2, 0, Value::BOOLEAN(active_required));
    output.SetValue(3, 0, Value(active_device));
    output.SetValue(4, 0, Value::BOOLEAN(engine_loaded));
    output.SetValue(5, 0, Value::BOOLEAN(gpu_available));
    output.SetValue(6, 0, Value::UINTEGER(gpu_device_count));
    output.SetValue(7, 0, Value::UINTEGER(active_cpu_threads));
    output.SetValue(8, 0, Value::UINTEGER(max_cpu_cores));
    output.SetValue(9, 0, Value::UBIGINT(snapshot.native_query_executions));
    output.SetValue(10, 0, Value::UBIGINT(snapshot.cpu_fallback_executions));
    output.SetValue(11, 0, Value::UBIGINT(snapshot.native_physical_children));
    output.SetValue(12, 0, Value(snapshot.selected_engine));
    output.SetValue(13, 0, Value(snapshot.physical_variant));
    output.SetValue(14, 0, Value(snapshot.kernel_tier));
    output.SetValue(15, 0, Value(snapshot.operator_family));
    output.SetValue(16, 0, Value(snapshot.support_code));
    output.SetValue(17, 0, Value(snapshot.support_message));
    output.SetValue(18, 0, Value(active_fusion));
    output.SetValue(19, 0, Value::BOOLEAN(snapshot.expression_fusion_selected));
    output.SetValue(20, 0, Value::UBIGINT(snapshot.captured_plans));
    output.SetValue(21, 0, Value(snapshot.last_plan_json));
    output.SetValue(22, 0, Value::UBIGINT(snapshot.native_scan_time_ns));
    output.SetValue(23, 0, Value::UBIGINT(snapshot.native_append_time_ns));
    output.SetValue(24, 0, Value::UBIGINT(snapshot.native_compute_time_ns));
    output.SetValue(25, 0, Value(snapshot.last_error));
    data.finished = true;
}

struct TenzzaSchedulerStatsBindData : public TableFunctionData {
    explicit TenzzaSchedulerStatsBindData(shared_ptr<TenzzaClientContextState> state_p)
        : state(std::move(state_p)) {
    }

    shared_ptr<TenzzaClientContextState> state;
};

struct TenzzaSchedulerStatsGlobalState : public GlobalTableFunctionState {
    explicit TenzzaSchedulerStatsGlobalState(shared_ptr<TenzzaClientContextState> state_p)
        : state(std::move(state_p)) {
    }

    shared_ptr<TenzzaClientContextState> state;
    bool finished = false;
};

unique_ptr<FunctionData> TenzzaSchedulerStatsBind(ClientContext &context,
                                                  TableFunctionBindInput &,
                                                  vector<LogicalType> &return_types,
                                                  vector<string> &names) {
    // Locked 16-column tenzza_scheduler_stats() schema.
    return_types = {
        LogicalType::VARCHAR,   // 0: scheduler_policy
        LogicalType::VARCHAR,   // 1: active_scheduler
        LogicalType::BOOLEAN,   // 2: gpu_scheduler_available
        LogicalType::VARCHAR,   // 3: io_transport
        LogicalType::UBIGINT,   // 4: gpu_queries_executed
        LogicalType::UBIGINT,   // 5: cpu_queries_executed
        LogicalType::UBIGINT,   // 6: gpu_fallback_to_cpu_count
        LogicalType::VARCHAR,   // 7: last_fallback_reason
        LogicalType::UBIGINT,   // 8: waves_executed
        LogicalType::UBIGINT,   // 9: subpages_read
        LogicalType::UBIGINT,   // 10: subpages_skipped
        LogicalType::UBIGINT,   // 11: coalesced_ios
        LogicalType::UBIGINT,   // 12: ring_wait_us
        LogicalType::UBIGINT,   // 13: spill_bytes
        LogicalType::UBIGINT,   // 14: unspill_bytes
        LogicalType::UBIGINT,   // 15: vram_pool_bytes
    };
    names = {
        "scheduler_policy",
        "active_scheduler",
        "gpu_scheduler_available",
        "io_transport",
        "gpu_queries_executed",
        "cpu_queries_executed",
        "gpu_fallback_to_cpu_count",
        "last_fallback_reason",
        "waves_executed",
        "subpages_read",
        "subpages_skipped",
        "coalesced_ios",
        "ring_wait_us",
        "spill_bytes",
        "unspill_bytes",
        "vram_pool_bytes",
    };
    auto state = GetOrCreateTenzzaState(context);
    return make_uniq<TenzzaSchedulerStatsBindData>(std::move(state));
}

unique_ptr<GlobalTableFunctionState> TenzzaSchedulerStatsInit(ClientContext &,
                                                              TableFunctionInitInput &input) {
    auto &bind_data = input.bind_data->Cast<TenzzaSchedulerStatsBindData>();
    return make_uniq<TenzzaSchedulerStatsGlobalState>(bind_data.state);
}

void TenzzaSchedulerStatsFunction(ClientContext &context, TableFunctionInput &input,
                                  DataChunk &output) {
    auto &data = input.global_state->Cast<TenzzaSchedulerStatsGlobalState>();
    if (data.finished) {
        return;
    }
    const TenzzaSchedulerStatsSnapshot snapshot = data.state->SchedulerSnapshot();
    const string active_policy = TenzzaSchedulerPolicyName(GetTenzzaSchedulerPolicy(context));
    // Strictly lock-free non-loading check: NEVER triggers dlopen or GPU driver init.
    const bool gpu_sched_available = IsGpuSchedulerAvailableNow();

    output.SetCardinality(1);
    output.SetValue(0, 0, Value(active_policy));
    output.SetValue(1, 0, Value(snapshot.active_scheduler));
    output.SetValue(2, 0, Value::BOOLEAN(gpu_sched_available));
    output.SetValue(3, 0, Value(snapshot.io_transport));
    output.SetValue(4, 0, Value::UBIGINT(snapshot.gpu_queries_executed));
    output.SetValue(5, 0, Value::UBIGINT(snapshot.cpu_queries_executed));
    output.SetValue(6, 0, Value::UBIGINT(snapshot.gpu_fallback_to_cpu_count));
    output.SetValue(7, 0, Value(snapshot.last_fallback_reason));
    output.SetValue(8, 0, Value::UBIGINT(snapshot.waves_executed));
    output.SetValue(9, 0, Value::UBIGINT(snapshot.subpages_read));
    output.SetValue(10, 0, Value::UBIGINT(snapshot.subpages_skipped));
    output.SetValue(11, 0, Value::UBIGINT(snapshot.coalesced_ios));
    output.SetValue(12, 0, Value::UBIGINT(snapshot.ring_wait_us));
    output.SetValue(13, 0, Value::UBIGINT(snapshot.spill_bytes));
    output.SetValue(14, 0, Value::UBIGINT(snapshot.unspill_bytes));
    output.SetValue(15, 0, Value::UBIGINT(snapshot.vram_pool_bytes));
    data.finished = true;
}

void MixFingerprint(uint64_t &state, uint64_t value) {
    state ^= value + 0x9e3779b97f4a7c15ULL + (state << 6) + (state >> 2);
}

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

TenzzaClientContextState::~TenzzaClientContextState() {
}

void TenzzaClientContextState::QueryBegin(ClientContext &) {
    lock_guard<mutex> guard(state_lock);
    if (internal_planning_depth > 0) {
        return;
    }
    query_epoch_sequence++;
    if (query_epoch_sequence == 0) {
        query_epoch_sequence++;
    }
    current_query_epoch = query_epoch_sequence;
    prepared_policy_proof = TenzzaPreparedPolicyProof();
    caller_tier1_base_.store(IsNativeTier1BaseThreadActive(), std::memory_order_release);
    last_runtime_aqe_triggers_.clear();
    last_runtime_fallback_reasons_.clear();
    InvalidateOptimizerPlanningLocked();
}

void TenzzaClientContextState::QueryEnd(ClientContext &,
                                        optional_ptr<ErrorData>) {
    lock_guard<mutex> guard(state_lock);
    if (internal_planning_depth > 0) {
        return;
    }
    InvalidateOptimizerPlanningLocked();
    current_query_epoch = 0;
    prepared_policy_proof = TenzzaPreparedPolicyProof();
    caller_tier1_base_.store(false, std::memory_order_release);
}

bool TenzzaClientContextState::CanRequestRebind() {
    return true;
}

RebindQueryInfo TenzzaClientContextState::OnPlanningError(ClientContext &,
                                                          SQLStatement &,
                                                          ErrorData &) {
    if (!IsInternalPlanningActive()) {
        InvalidateOptimizerPlanning();
    }
    return RebindQueryInfo::DO_NOT_REBIND;
}

void TenzzaClientContextState::CapturePlan(const LogicalOperator &plan) {
    const auto fingerprint = FingerprintOperator(plan);
    {
        lock_guard<mutex> guard(state_lock);
        if (plan_json_fingerprint_valid && fingerprint == last_plan_fingerprint) {
            state.last_plan_json = last_logical_plan_json;
            state.last_error.clear();
            state.captured_plans++;
            return;
        }
    }
    string plan_json;
    try {
        plan_json = PlanJsonSerializer::CreatePlanJson(plan);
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
    last_logical_plan_json = plan_json;
    state.last_plan_json = std::move(plan_json);
    last_plan_fingerprint = fingerprint;
    plan_json_fingerprint_valid = true;
    state.last_error.clear();
    state.captured_plans++;
}

void TenzzaClientContextState::UpdateLastPlanJsonExecAttribution(const ExecNode &exec_root) {
    string base_json;
    {
        lock_guard<mutex> guard(state_lock);
        if (last_logical_plan_json.empty()) {
            return;
        }
        base_json = last_logical_plan_json;
    }
    string overlaid;
    try {
        overlaid = PlanJsonSerializer::OverlayExecAttribution(base_json, exec_root);
    } catch (...) {
        return;
    }
    if (overlaid.empty()) {
        return;
    }
    lock_guard<mutex> guard(state_lock);
    if (last_logical_plan_json == base_json) {
        state.last_plan_json = std::move(overlaid);
    }
}

void TenzzaClientContextState::RecordCpuFallbackExecution() {
    lock_guard<mutex> guard(state_lock);
    state.cpu_fallback_executions++;
}

void TenzzaClientContextState::RecordNativeError(string error) {
    lock_guard<mutex> guard(state_lock);
    state.last_error = std::move(error);
}

void TenzzaClientContextState::ClearLastError() {
    lock_guard<mutex> guard(state_lock);
    state.last_error.clear();
}

void TenzzaClientContextState::RecordExecutionPath(string kernel_tier_p,
                                                   string operator_family_p) {
    string resolved_variant;
    if (operator_family_p.empty() || kernel_tier_p == "none") {
        resolved_variant.clear();
    } else if (kernel_tier_p == "duckdb_fallback" ||
               operator_family_p == "duckdb" ||
               operator_family_p == "subtree_cpu_fallback") {
        resolved_variant = "duckdb";
    } else {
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

void TenzzaClientContextState::RecordFragmentExecution(string kernel_tier_p,
                                                       string operator_family_p,
                                                       string physical_variant_p,
                                                       string host_work) {
    lock_guard<mutex> guard(state_lock);
    state.native_query_executions++;
    state.selected_engine = "tenzza";
    state.kernel_tier = std::move(kernel_tier_p);
    state.operator_family = std::move(operator_family_p);
    state.physical_variant = std::move(physical_variant_p);
    const auto detail = state.support_message.find(" [host_scalar_rows=");
    if (detail != string::npos) {
        state.support_message.resize(detail);
    }
    state.support_message += host_work;
    state.last_error.clear();
    state.native_scan_time_ns = 0;
    state.native_append_time_ns = 0;
    state.native_compute_time_ns = 0;
}

void TenzzaClientContextState::RecordForcedVariantFailure(TenzzaExecutionMode requested_mode,
                                                          string detail,
                                                          bool strict_required) {
    lock_guard<mutex> guard(state_lock);
    state.requested_mode = TenzzaExecutionModeName(requested_mode);
    state.selected_engine = strict_required ? "none" : "duckdb";
    state.support_code = "UNSUPPORTED_OPERATION";
    state.support_message = detail;
    state.native_physical_children = 0;
    state.last_error = std::move(detail);
    state.kernel_tier = strict_required ? "none" : "duckdb_fallback";
    state.operator_family = strict_required ? "" : "duckdb";
    state.physical_variant = strict_required ? "" : "duckdb";
}

void TenzzaClientContextState::RecordPreparedDuckDbFallback() {
    lock_guard<mutex> guard(state_lock);
    state.selected_engine = "duckdb";
    state.kernel_tier = "duckdb_fallback";
    state.operator_family = "duckdb";
    state.physical_variant = "duckdb";
}

void TenzzaClientContextState::RecordNativeProfile(idx_t scan_time_ns,
                                                   idx_t append_time_ns,
                                                   idx_t compute_time_ns) {
    lock_guard<mutex> guard(state_lock);
    state.native_scan_time_ns = scan_time_ns;
    state.native_append_time_ns = append_time_ns;
    state.native_compute_time_ns = compute_time_ns;
}

void TenzzaClientContextState::RecordFusionDecision(TenzzaFusionPolicy policy,
                                                    bool selected) {
    lock_guard<mutex> guard(state_lock);
    state.expression_fusion_policy = TenzzaFusionPolicyName(policy);
    state.expression_fusion_selected = selected;
}

void TenzzaClientContextState::RecordSupportDecision(
    TenzzaExecutionMode requested_mode_p, string selected_engine_p,
    const TenzzaSupportDecision &decision, idx_t native_physical_children_p) {
    lock_guard<mutex> guard(state_lock);
    state.requested_mode = TenzzaExecutionModeName(requested_mode_p);
    state.selected_engine = std::move(selected_engine_p);
    state.support_code = TenzzaSupportCodeName(decision.code);
    state.support_message = decision.message;
    state.native_physical_children = native_physical_children_p;
}

void TenzzaClientContextState::InvalidateOptimizerPlanningLocked() {
    active_optimizer_epoch = TenzzaOptimizerEpoch();
    pending_semantic_filters_epoch = TenzzaOptimizerEpoch();
    pending_plan_decision_epoch = TenzzaOptimizerEpoch();
    pending_lazy_prepare_epoch = TenzzaOptimizerEpoch();
    optimizer_epoch_armed = false;
    optimizer_post_completed = false;
    pending_lazy_prepare_deferred_ = false;
    pending_plan_decision = TenzzaSupportDecision();
    pending_reject_duckdb_fallback = false;
    pending_semantic_filters = TenzzaSemanticFilterCapture();
}

bool TenzzaClientContextState::IsActiveOptimizerEpochLocked(
    const TenzzaOptimizerEpoch &epoch) const {
    return epoch.IsValid() && optimizer_epoch_armed &&
           epoch == active_optimizer_epoch &&
           epoch.query == current_query_epoch;
}

TenzzaOptimizerEpoch TenzzaClientContextState::BeginOptimizerPlanning() {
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

void TenzzaClientContextState::AbandonOptimizerPlanning(
    const TenzzaOptimizerEpoch &epoch) {
    lock_guard<mutex> guard(state_lock);
    if (IsActiveOptimizerEpochLocked(epoch)) {
        InvalidateOptimizerPlanningLocked();
    }
}

bool TenzzaClientContextState::CaptureSemanticFilters(
    const TenzzaOptimizerEpoch &epoch, TenzzaSemanticFilterCapture capture) {
    lock_guard<mutex> guard(state_lock);
    if (!IsActiveOptimizerEpochLocked(epoch) || optimizer_post_completed) {
        return false;
    }
    pending_semantic_filters = std::move(capture);
    pending_semantic_filters_epoch = epoch;
    return true;
}

bool TenzzaClientContextState::TakeSemanticFiltersForPost(
    TenzzaOptimizerEpoch &epoch, TenzzaSemanticFilterCapture &capture) {
    lock_guard<mutex> guard(state_lock);
    if (!optimizer_epoch_armed || optimizer_post_completed ||
        !pending_semantic_filters_epoch.IsValid() ||
        pending_semantic_filters_epoch != active_optimizer_epoch ||
        active_optimizer_epoch.query != current_query_epoch) {
        return false;
    }
    epoch = active_optimizer_epoch;
    capture = std::move(pending_semantic_filters);
    pending_semantic_filters = TenzzaSemanticFilterCapture();
    pending_semantic_filters_epoch = TenzzaOptimizerEpoch();
    return true;
}

bool TenzzaClientContextState::CapturePlanDecision(
    const TenzzaOptimizerEpoch &epoch, TenzzaSupportDecision decision,
    bool reject_duckdb_fallback) {
    lock_guard<mutex> guard(state_lock);
    if (!IsActiveOptimizerEpochLocked(epoch)) {
        return false;
    }
    if (optimizer_post_completed) {
        if (decision.code != TenzzaSupportCode::NOT_EVALUATED) {
            pending_plan_decision = std::move(decision);
            pending_reject_duckdb_fallback = pending_reject_duckdb_fallback || reject_duckdb_fallback;
            return true;
        }
        return false;
    }
    pending_plan_decision = std::move(decision);
    pending_reject_duckdb_fallback = reject_duckdb_fallback;
    pending_plan_decision_epoch = epoch;
    optimizer_post_completed = true;
    return true;
}

TenzzaSupportDecision TenzzaClientContextState::TakePlanDecision(
    bool &reject_duckdb_fallback, bool &epoch_matched) {
    lock_guard<mutex> guard(state_lock);
    epoch_matched = optimizer_epoch_armed && optimizer_post_completed &&
                    pending_plan_decision_epoch.IsValid() &&
                    pending_plan_decision_epoch == active_optimizer_epoch &&
                    active_optimizer_epoch.query == current_query_epoch;
    TenzzaSupportDecision result;
    reject_duckdb_fallback = false;
    if (epoch_matched) {
        result = std::move(pending_plan_decision);
        reject_duckdb_fallback = pending_reject_duckdb_fallback;
    }
    InvalidateOptimizerPlanningLocked();
    return result;
}

void TenzzaClientContextState::InvalidateOptimizerPlanning() {
    lock_guard<mutex> guard(state_lock);
    InvalidateOptimizerPlanningLocked();
}

void TenzzaClientContextState::CaptureLazyPrepareDeferred(const TenzzaOptimizerEpoch &epoch) {
    lock_guard<mutex> guard(state_lock);
    if (!IsActiveOptimizerEpochLocked(epoch)) {
        return;
    }
    pending_lazy_prepare_epoch = epoch;
    pending_lazy_prepare_deferred_ = true;
}

bool TenzzaClientContextState::TakeLazyPrepareDeferred() {
    lock_guard<mutex> guard(state_lock);
    const bool matched = pending_lazy_prepare_deferred_ && optimizer_epoch_armed &&
                         pending_lazy_prepare_epoch.IsValid() &&
                         pending_lazy_prepare_epoch == active_optimizer_epoch &&
                         active_optimizer_epoch.query == current_query_epoch;
    pending_lazy_prepare_deferred_ = false;
    pending_lazy_prepare_epoch = TenzzaOptimizerEpoch();
    return matched;
}

void TenzzaClientContextState::MarkLazyPrepareDeferred(const void *prepared_key) {
    if (!prepared_key) {
        return;
    }
    lock_guard<mutex> guard(state_lock);
    if (lazy_deferred_prepares_.size() >= 256u) {
        lazy_deferred_prepares_.clear();
    }
    lazy_deferred_prepares_.insert(prepared_key);
}

void TenzzaClientContextState::UnmarkLazyPrepareDeferred(const void *prepared_key) {
    if (!prepared_key) {
        return;
    }
    lock_guard<mutex> guard(state_lock);
    lazy_deferred_prepares_.erase(prepared_key);
}

bool TenzzaClientContextState::IsLazyDeferredPrepare(const void *prepared_key) {
    if (!prepared_key) {
        return false;
    }
    lock_guard<mutex> guard(state_lock);
    return lazy_deferred_prepares_.find(prepared_key) != lazy_deferred_prepares_.end();
}

void TenzzaClientContextState::BeginInternalPlanning() {
    lock_guard<mutex> guard(state_lock);
    internal_planning_depth++;
}

void TenzzaClientContextState::EndInternalPlanning() {
    lock_guard<mutex> guard(state_lock);
    D_ASSERT(internal_planning_depth > 0);
    if (internal_planning_depth > 0) {
        internal_planning_depth--;
    }
}

bool TenzzaClientContextState::IsInternalPlanningActive() {
    lock_guard<mutex> guard(state_lock);
    return internal_planning_depth > 0;
}

TenzzaInternalPlanningGuard::TenzzaInternalPlanningGuard(
    shared_ptr<TenzzaClientContextState> state_p)
    : state(std::move(state_p)) {
    state->BeginInternalPlanning();
}

TenzzaInternalPlanningGuard::~TenzzaInternalPlanningGuard() {
    state->EndInternalPlanning();
}

TenzzaHookSnapshot TenzzaClientContextState::Snapshot() {
    lock_guard<mutex> guard(state_lock);
    return state;
}

void TenzzaClientContextState::RecordSchedulerCpuExecution(
    const std::string &fallback_reason_opt) {
    lock_guard<mutex> guard(state_lock);
    scheduler_state.active_scheduler = "cpu";
    scheduler_state.cpu_queries_executed++;
    if (!fallback_reason_opt.empty()) {
        scheduler_state.gpu_fallback_to_cpu_count++;
        scheduler_state.last_fallback_reason = fallback_reason_opt;
    }
    scheduler_state.waves_executed = 0;
    scheduler_state.subpages_read = 0;
    scheduler_state.subpages_skipped = 0;
    scheduler_state.coalesced_ios = 0;
    scheduler_state.ring_wait_us = 0;
    scheduler_state.spill_bytes = 0;
    scheduler_state.unspill_bytes = 0;
    scheduler_state.vram_pool_bytes = 0;
}

void TenzzaClientContextState::RecordSchedulerGpuExecution(
    const TenzzaGpuSchedulerStats &stats) {
    lock_guard<mutex> guard(state_lock);
    scheduler_state.active_scheduler = "gpu";
    scheduler_state.io_transport = TenzzaGpuSchedTransportName(stats.transport_kind);
    scheduler_state.gpu_queries_executed++;
    scheduler_state.last_fallback_reason.clear();
    scheduler_state.waves_executed = stats.waves_executed;
    scheduler_state.subpages_read = stats.subpages_read;
    scheduler_state.subpages_skipped = stats.subpages_skipped;
    scheduler_state.coalesced_ios = stats.coalesced_ios;
    scheduler_state.ring_wait_us = stats.ring_wait_ns / 1000ULL;
    scheduler_state.spill_bytes = stats.spill_bytes;
    scheduler_state.unspill_bytes = stats.unspill_bytes;
    scheduler_state.vram_pool_bytes = stats.vram_pool_bytes;
}

void TenzzaClientContextState::RecordSchedulerNoneExecution() {
    lock_guard<mutex> guard(state_lock);
    scheduler_state.active_scheduler = "none";
    scheduler_state.waves_executed = 0;
    scheduler_state.subpages_read = 0;
    scheduler_state.subpages_skipped = 0;
    scheduler_state.coalesced_ios = 0;
    scheduler_state.ring_wait_us = 0;
    scheduler_state.spill_bytes = 0;
    scheduler_state.unspill_bytes = 0;
    scheduler_state.vram_pool_bytes = 0;
}

void TenzzaClientContextState::RecordSchedulerGpuFallbackToCpu(const std::string &reason) {
    lock_guard<mutex> guard(state_lock);
    scheduler_state.active_scheduler = "cpu";
    scheduler_state.cpu_queries_executed++;
    scheduler_state.gpu_fallback_to_cpu_count++;
    scheduler_state.last_fallback_reason = reason;
    scheduler_state.waves_executed = 0;
    scheduler_state.subpages_read = 0;
    scheduler_state.subpages_skipped = 0;
    scheduler_state.coalesced_ios = 0;
    scheduler_state.ring_wait_us = 0;
    scheduler_state.spill_bytes = 0;
    scheduler_state.unspill_bytes = 0;
    scheduler_state.vram_pool_bytes = 0;
}

TenzzaSchedulerStatsSnapshot TenzzaClientContextState::SchedulerSnapshot() {
    lock_guard<mutex> guard(state_lock);
    return scheduler_state;
}

void TenzzaClientContextState::RecordPlanningTelemetry(const FragmentPlan *plan_key,
                                                       const PlanningTelemetry &telemetry) {
    lock_guard<mutex> guard(state_lock);
    last_planning_telemetry_ = telemetry;
    has_last_planning_telemetry_ = true;
    if (plan_key == nullptr) {
        return;
    }
    for (size_t i = 0u; i < plan_telemetry_ring_.size(); ++i) {
        if (plan_telemetry_ring_[i].first == plan_key) {
            plan_telemetry_ring_[i].second = telemetry;
            return;
        }
    }
    static const size_t kMaxTelemetryEntries = 32u;
    if (plan_telemetry_ring_.size() >= kMaxTelemetryEntries) {
        plan_telemetry_ring_.erase(plan_telemetry_ring_.begin());
    }
    plan_telemetry_ring_.push_back(std::make_pair(plan_key, telemetry));
}

bool TenzzaClientContextState::TryGetPlanningTelemetry(const FragmentPlan *plan_key,
                                                       PlanningTelemetry &out) {
    lock_guard<mutex> guard(state_lock);
    if (plan_key != nullptr) {
        for (size_t i = plan_telemetry_ring_.size(); i > 0u; --i) {
            if (plan_telemetry_ring_[i - 1u].first == plan_key) {
                out = plan_telemetry_ring_[i - 1u].second;
                return true;
            }
        }
    }
    if (has_last_planning_telemetry_) {
        out = last_planning_telemetry_;
        return true;
    }
    return false;
}

void TenzzaClientContextState::AppendRuntimeAqeTelemetry(
    const std::vector<AqeTriggerRecord> &triggers, const std::string &host_fallback_reason) {
    lock_guard<mutex> guard(state_lock);
    for (size_t i = 0u; i < triggers.size(); ++i) {
        last_runtime_aqe_triggers_.push_back(triggers[i]);
    }
    if (!host_fallback_reason.empty() &&
        std::find(last_runtime_fallback_reasons_.begin(), last_runtime_fallback_reasons_.end(),
                  host_fallback_reason) == last_runtime_fallback_reasons_.end()) {
        last_runtime_fallback_reasons_.push_back(host_fallback_reason);
    }
}

void TenzzaClientContextState::GetLastRuntimeAqeTelemetry(
    std::vector<AqeTriggerRecord> &triggers_out, std::vector<std::string> &fallback_reasons_out) {
    lock_guard<mutex> guard(state_lock);
    triggers_out = last_runtime_aqe_triggers_;
    fallback_reasons_out = last_runtime_fallback_reasons_;
}

void TenzzaClientContextState::RecordCompiledPolicy(ExecutionTier tier,
                                                    std::string disabled_rules) {
    lock_guard<mutex> guard(state_lock);
    has_compiled_policy_ = true;
    compiled_execution_tier_ = tier;
    compiled_disabled_rules_ = std::move(disabled_rules);
}

bool TenzzaClientContextState::TryGetCompiledPolicy(ExecutionTier &tier_out,
                                                    std::string &disabled_rules_out) {
    lock_guard<mutex> guard(state_lock);
    if (!has_compiled_policy_) {
        return false;
    }
    tier_out = compiled_execution_tier_;
    disabled_rules_out = compiled_disabled_rules_;
    return true;
}

void RegisterTenzzaStatusFunction(const Connection &connection) {
    auto &catalog = Catalog::GetSystemCatalog(*connection.context);
    TableFunction function(TENZZA_STATUS_FUNCTION, {}, TenzzaStatusFunction,
                           TenzzaStatusBind, TenzzaStatusInit);
    CreateTableFunctionInfo info(function);
    catalog.CreateTableFunction(*connection.context, info);
}

void RegisterTenzzaSchedulerStatsFunction(const Connection &connection) {
    auto &catalog = Catalog::GetSystemCatalog(*connection.context);
    TableFunction function(TENZZA_SCHEDULER_STATS_FUNCTION, {}, TenzzaSchedulerStatsFunction,
                           TenzzaSchedulerStatsBind, TenzzaSchedulerStatsInit);
    CreateTableFunctionInfo info(function);
    catalog.CreateTableFunction(*connection.context, info);
}

} // namespace tenzza
} // namespace duckdb
