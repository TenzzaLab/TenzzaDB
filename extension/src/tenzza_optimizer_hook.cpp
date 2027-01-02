// SPDX-License-Identifier: Apache-2.0 AND LicenseRef-MITNAR-1.0
// Original code: Apache-2.0. Prepared companion rebinding: MITNAR-1.0, TenzzaLab 2026.
#include "tenzza_optimizer_hook.hpp"

#include "abi/engine_loader.hpp"
#include "abi/native_backend.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/primitives_loader.hpp"
#include "common/config_flags.hpp"
#include "optimizer/logical/logical_pass_manager.hpp"
#include "plan/exec_ir.hpp"
#include "plan/func_alias_canonical.hpp"
#include "plan/pipeline_ir.hpp"
#include "storage/table_cache_invalidation.hpp"
#include "planner/expr_program_lowerer.hpp"
#include "planner/fragment_pushdown.hpp"
#include "planner/gpu_post_optimizer.hpp"
#include "planner/kernel_registry.hpp"
#include "planner/semantic_filter_provenance.hpp"
#include "storage/gpu_column_store_loader.hpp"
#include "storage/tzdb_cpu_exec.hpp"
#include "storage/tzdb_cpu_plan.hpp"
#include "storage/tzdb_duck_bridge.hpp"
#include "storage/tzdb_table_function.hpp"
#include "tenzza_execution_mode.hpp"

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <unordered_set>

#if defined(__linux__) || defined(__APPLE__)
#include <unistd.h>
#endif

#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/common/constants.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/execution/operator/helper/physical_execute.hpp"
#include "duckdb/execution/operator/helper/physical_prepare.hpp"
#include "duckdb/execution/operator/projection/physical_projection.hpp"
#include "duckdb/execution/operator/scan/physical_table_scan.hpp"
#include "duckdb/execution/physical_operator.hpp"
#include "duckdb/execution/physical_plan_generator.hpp"
#include "duckdb/function/table/table_scan.hpp"
#include "duckdb/main/attached_database.hpp"
#include "duckdb/main/config.hpp"
#include "duckdb/main/connection_manager.hpp"
#include "duckdb/main/prepared_statement_data.hpp"
#include "duckdb/optimizer/optimizer_extension.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/planner/extension_callback.hpp"
#include "duckdb/planner/operator/logical_aggregate.hpp"
#include "duckdb/planner/operator/logical_execute.hpp"
#include "duckdb/planner/operator/logical_explain.hpp"
#include "duckdb/planner/operator/logical_get.hpp"
#include "duckdb/planner/operator/logical_prepare.hpp"
#include "duckdb/planner/operator/logical_projection.hpp"
#include "duckdb/storage/data_table.hpp"

#if __has_include("duckdb/main/extension_callback_manager.hpp")
#define TENZZA_DUCKDB_HAS_EXTENSION_CALLBACK_MANAGER 1
#endif

namespace duckdb {
namespace tenzza {

namespace {

constexpr const char *TENZZA_STATE_KEY = "tenzza_optimizer_hook";
constexpr const char *TENZZA_STATUS_FUNCTION = "tenzza_status";
constexpr const char *TENZZA_SCHEDULER_STATS_FUNCTION = "tenzza_scheduler_stats";
constexpr const char *TENZZA_STORAGE_STATS_FUNCTION = "tenzza_storage_stats";
constexpr const char *TENZZA_WARMUP_FUNCTION = "tenzza_warmup";
constexpr const char *TENZZA_PIN_FUNCTION = "tenzza_pin";
constexpr const char *TENZZA_UNPIN_FUNCTION = "tenzza_unpin";
constexpr const char *TENZZA_WRITE_TZDB_FUNCTION = "tenzza_write_tzdb";
constexpr const char *TENZZA_APPEND_TZDB_FUNCTION = "tenzza_append_tzdb";
constexpr const char *TENZZA_TZDB_INFO_FUNCTION = "tenzza_tzdb_info";
constexpr const char *TENZZA_TZDB_SUBSTREAM_STATS_FUNCTION = "tenzza_tzdb_substream_stats";
constexpr const char *TENZZA_SCAN_TZDB_FUNCTION = "tenzza_scan_tzdb";
constexpr const char *TENZZA_PLAN_JSON_FUNCTION = "tenzza_plan_json";
constexpr const char *TENZZA_LAST_PROFILE_JSON_FUNCTION = "tenzza_last_profile_json";
constexpr const char *TENZZA_LAST_PROFILE_TEXT_FUNCTION = "tenzza_last_profile_text";
constexpr const char *TENZZA_MEMORY_STATS_FUNCTION = "tenzza_memory_stats";
constexpr const char *TENZZA_ADMISSION_STATS_FUNCTION = "tenzza_admission_stats";

bool PhysicalPlanContainsStatusFunction(const PhysicalOperator &op);

bool TenzzaHookEnabledForConnection(ClientContext &context) {
    Value mode_value;
    return static_cast<bool>(context.TryGetCurrentSetting("tenzza_execution_mode", mode_value));
}

bool HasActiveQuery(ClientContext &context) {
    return context.transaction.HasActiveTransaction() &&
           context.transaction.GetActiveQuery() != MAXIMUM_QUERY_ID;
}

class TenzzaConnectionCallback : public ExtensionCallback {
public:
    void OnConnectionOpened(ClientContext &context) override {
        (void)GetOrCreateTenzzaState(context);
    }
};

bool IsDdlDmlOrAdminOperator(LogicalOperatorType type) {
    switch (type) {
    case LogicalOperatorType::LOGICAL_COPY_TO_FILE:
    case LogicalOperatorType::LOGICAL_COPY_DATABASE:
    case LogicalOperatorType::LOGICAL_INSERT:
    case LogicalOperatorType::LOGICAL_DELETE:
    case LogicalOperatorType::LOGICAL_UPDATE:
    case LogicalOperatorType::LOGICAL_ALTER:
    case LogicalOperatorType::LOGICAL_CREATE_TABLE:
    case LogicalOperatorType::LOGICAL_CREATE_INDEX:
    case LogicalOperatorType::LOGICAL_CREATE_SEQUENCE:
    case LogicalOperatorType::LOGICAL_CREATE_VIEW:
    case LogicalOperatorType::LOGICAL_CREATE_SCHEMA:
    case LogicalOperatorType::LOGICAL_CREATE_MACRO:
    case LogicalOperatorType::LOGICAL_DROP:
    case LogicalOperatorType::LOGICAL_PRAGMA:
    case LogicalOperatorType::LOGICAL_TRANSACTION:
    case LogicalOperatorType::LOGICAL_CREATE_TYPE:
    case LogicalOperatorType::LOGICAL_ATTACH:
    case LogicalOperatorType::LOGICAL_DETACH:
    case LogicalOperatorType::LOGICAL_EXPORT:
    case LogicalOperatorType::LOGICAL_VACUUM:
    case LogicalOperatorType::LOGICAL_SET:
    case LogicalOperatorType::LOGICAL_LOAD:
    case LogicalOperatorType::LOGICAL_RESET:
    case LogicalOperatorType::LOGICAL_UPDATE_EXTENSIONS:
    case LogicalOperatorType::LOGICAL_CREATE_SECRET:
        return true;
    default:
        return false;
    }
}

bool IsAdminUtilityTableFunction(const string &name) {
    const string lower = StringUtil::Lower(name);
    return lower == "checkpoint" || lower == "force_checkpoint" || lower == "which_secret";
}

bool IsInternalSystemTableFunction(const string &name, bool strict_gpu_requested) {
    const string lower = StringUtil::Lower(name);
    if (IsAdminUtilityTableFunction(lower)) {
        return true;
    }
    if (StringUtil::StartsWith(lower, "pragma_") ||
        lower == "sqlite_master" ||
        lower == "sqlite_temp_master" ||
        lower == "sqlite_schema" ||
        lower == "sqlite_temp_schema") {
        return true;
    }
    if (StringUtil::StartsWith(lower, "duckdb_")) {
        if (!strict_gpu_requested) {
            return true;
        }
        // Under explicit strict gpu/required mode, keep duckdb_functions() permitted
        // for catalog/nested SQL tests while rejecting all other metadata catalog
        // table functions before any GPU readiness probe.
        return lower != "duckdb_functions";
    }
    return false;
}

struct PlanEligibilityScan {
    bool has_ineligible_op = false;
    bool has_data_scan = false;
    bool has_analytical_op = false;
    bool has_inline_rows = false;
};

void InspectPlanEligibility(const LogicalOperator &op, bool strict_gpu_requested,
                            PlanEligibilityScan &out) {
    if (out.has_ineligible_op) {
        return;
    }
    if (IsDdlDmlOrAdminOperator(op.type) || op.type == LogicalOperatorType::LOGICAL_EXPLAIN) {
        out.has_ineligible_op = true;
        return;
    }
    switch (op.type) {
    case LogicalOperatorType::LOGICAL_GET: {
        const auto &get = op.Cast<LogicalGet>();
        if (IsInternalSystemTableFunction(get.function.name, strict_gpu_requested)) {
            out.has_ineligible_op = true;
            return;
        }
        out.has_data_scan = true;
        break;
    }
    case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY:
    case LogicalOperatorType::LOGICAL_FILTER:
    case LogicalOperatorType::LOGICAL_WINDOW:
    case LogicalOperatorType::LOGICAL_ORDER_BY:
    case LogicalOperatorType::LOGICAL_TOP_N:
    case LogicalOperatorType::LOGICAL_DISTINCT:
    case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
    case LogicalOperatorType::LOGICAL_DELIM_JOIN:
    case LogicalOperatorType::LOGICAL_ANY_JOIN:
    case LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
    case LogicalOperatorType::LOGICAL_POSITIONAL_JOIN:
    case LogicalOperatorType::LOGICAL_ASOF_JOIN:
    case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
    case LogicalOperatorType::LOGICAL_JOIN:
    case LogicalOperatorType::LOGICAL_UNION:
    case LogicalOperatorType::LOGICAL_EXCEPT:
    case LogicalOperatorType::LOGICAL_INTERSECT:
        out.has_analytical_op = true;
        break;
    case LogicalOperatorType::LOGICAL_CHUNK_GET:
    case LogicalOperatorType::LOGICAL_EXPRESSION_GET:
        out.has_inline_rows = true;
        break;
    default:
        break;
    }
    for (size_t i = 0; i < op.children.size(); ++i) {
        if (op.children[i]) {
            InspectPlanEligibility(*op.children[i], strict_gpu_requested, out);
        }
    }
}

bool PlanHasGpuEligibleCandidate(const LogicalOperator &op, bool strict_gpu_requested) {
    PlanEligibilityScan scan;
    InspectPlanEligibility(op, strict_gpu_requested, scan);
    if (scan.has_ineligible_op) {
        return false;
    }
    if (strict_gpu_requested) {
        return true;
    }
    return scan.has_data_scan || (scan.has_inline_rows && scan.has_analytical_op);
}

bool HasGpuHardwareNode() {
#if defined(__linux__)
    return (::access("/dev/kfd", F_OK) == 0) ||
           (::access("/dev/nvidiactl", F_OK) == 0) ||
           (::access("/dev/nvidia0", F_OK) == 0) ||
           (::access("/dev/dxg", F_OK) == 0);
#elif defined(__APPLE__) && defined(__aarch64__)
    return true;
#else
    return false;
#endif
}

TenzzaSupportDecision ClassifyGpuUnavailableDecision(const string &norm_device,
                                                     bool allow_auto_download) {
    if (norm_device == "cpu") {
        return TenzzaSupportDecision(false, TenzzaSupportCode::BACKEND_UNAVAILABLE,
                                     "requested GPU device is unavailable (cpu)");
    }
    if (!HasGpuHardwareNode()) {
        return TenzzaSupportDecision(false, TenzzaSupportCode::NO_GPU_DEVICE,
                                     "no GPU hardware device detected (" + norm_device + ")");
    }
    const EngineLoadDiagnostics load_diag = GetEngineLoadDiagnostics();
    if (load_diag.state == EngineLoadState::ENGINE_ABI_MISMATCH) {
        string msg = load_diag.error_message.empty()
                         ? ("loaded engine library has an incompatible ABI (" + norm_device + ")")
                         : load_diag.error_message;
        return TenzzaSupportDecision(false, TenzzaSupportCode::ENGINE_ABI_MISMATCH,
                                     std::move(msg));
    }
    if (!IsAnalyticalEngineLoadedNow() && !NativeEngineBackend::IsEngineLoadedNow()) {
        string msg = string("GPU device detected, but ") + TenzzaEngineLibraryFileName() +
                     " is not installed (" + norm_device + ")";
        if (!allow_auto_download) {
            msg += " (auto-download disabled)";
        }
        return TenzzaSupportDecision(false, TenzzaSupportCode::ENGINE_NOT_INSTALLED,
                                     std::move(msg));
    }
    const auto &api = GetNativeAnalyticalApi();
    if (!api.HasAllNativeAnalyticalSymbols()) {
        return TenzzaSupportDecision(
            false, TenzzaSupportCode::ENGINE_ABI_MISMATCH,
            "loaded engine library is missing required analytical ABI symbols (" + norm_device +
                ")");
    }
    return TenzzaSupportDecision(false, TenzzaSupportCode::DRIVER_UNSUPPORTED,
                                 "GPU driver or device probe failed (" + norm_device + ")");
}

bool IsPreparedPolicyBarrier(StatementType type) {
    return type != StatementType::SELECT_STATEMENT && type != StatementType::PREPARE_STATEMENT &&
           type != StatementType::EXECUTE_STATEMENT && type != StatementType::EXPLAIN_STATEMENT;
}

bool ExpressionContainsStatusFunction(const Expression &expr) {
    const auto cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF || cls == ExpressionClass::BOUND_CONSTANT) {
        return false;
    }
    if (cls == ExpressionClass::BOUND_FUNCTION) {
        const auto &fn = expr.Cast<BoundFunctionExpression>();
        const std::string fn_name = CanonicalFuncName(fn);
        if (fn_name == TENZZA_WARMUP_FUNCTION ||
            fn_name == TENZZA_LAST_PROFILE_JSON_FUNCTION ||
            fn_name == TENZZA_LAST_PROFILE_TEXT_FUNCTION) {
            return true;
        }
    }
    bool found = false;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (!found && ExpressionContainsStatusFunction(child)) {
            found = true;
        }
    });
    return found;
}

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
        if (get.function.name == TENZZA_STATUS_FUNCTION ||
            get.function.name == TENZZA_SCHEDULER_STATS_FUNCTION ||
            get.function.name == TENZZA_STORAGE_STATS_FUNCTION ||
            get.function.name == TENZZA_PIN_FUNCTION ||
            get.function.name == TENZZA_UNPIN_FUNCTION ||
            get.function.name == TENZZA_WRITE_TZDB_FUNCTION ||
            get.function.name == TENZZA_APPEND_TZDB_FUNCTION ||
            get.function.name == TENZZA_TZDB_INFO_FUNCTION ||
            get.function.name == TENZZA_TZDB_SUBSTREAM_STATS_FUNCTION ||
            get.function.name == TENZZA_SCAN_TZDB_FUNCTION ||
            get.function.name == TENZZA_PLAN_JSON_FUNCTION ||
            get.function.name == TENZZA_MEMORY_STATS_FUNCTION ||
            get.function.name == TENZZA_ADMISSION_STATS_FUNCTION ||
            IsAdminUtilityTableFunction(get.function.name)) {
            return true;
        }
    }
    for (size_t i = 0; i < op.expressions.size(); ++i) {
        if (op.expressions[i] && ExpressionContainsStatusFunction(*op.expressions[i])) {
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
        if (scan.function.name == TENZZA_STATUS_FUNCTION ||
            scan.function.name == TENZZA_SCHEDULER_STATS_FUNCTION ||
            scan.function.name == TENZZA_STORAGE_STATS_FUNCTION ||
            scan.function.name == TENZZA_PIN_FUNCTION ||
            scan.function.name == TENZZA_UNPIN_FUNCTION ||
            scan.function.name == TENZZA_WRITE_TZDB_FUNCTION ||
            scan.function.name == TENZZA_APPEND_TZDB_FUNCTION ||
            scan.function.name == TENZZA_TZDB_INFO_FUNCTION ||
            scan.function.name == TENZZA_TZDB_SUBSTREAM_STATS_FUNCTION ||
            scan.function.name == TENZZA_PLAN_JSON_FUNCTION ||
            scan.function.name == TENZZA_MEMORY_STATS_FUNCTION ||
            scan.function.name == TENZZA_ADMISSION_STATS_FUNCTION ||
            IsAdminUtilityTableFunction(scan.function.name) ||
            (scan.function.name == TENZZA_SCAN_TZDB_FUNCTION &&
             !IsCompanionFallbackTzdbBindData(scan.bind_data.get()))) {
            return true;
        }
    }
    if (op.type == PhysicalOperatorType::PROJECTION) {
        const auto &proj = op.Cast<PhysicalProjection>();
        for (size_t i = 0; i < proj.select_list.size(); ++i) {
            if (proj.select_list[i] && ExpressionContainsStatusFunction(*proj.select_list[i])) {
                return true;
            }
        }
    }
    for (auto &child : op.GetChildren()) {
        if (PhysicalPlanContainsStatusFunction(child.get())) {
            return true;
        }
    }
    return false;
}

std::atomic<bool> g_any_status_observed(false);

std::mutex &StatusObservedMutex() {
    static std::mutex mu;
    return mu;
}

std::unordered_set<const TenzzaClientContextState *> &StatusObservedStates() {
    static std::unordered_set<const TenzzaClientContextState *> states;
    return states;
}

void MarkStatusObserved(const TenzzaClientContextState *state_ptr) {
    if (!state_ptr) {
        return;
    }
    std::lock_guard<std::mutex> lk(StatusObservedMutex());
    StatusObservedStates().insert(state_ptr);
    g_any_status_observed.store(true, std::memory_order_release);
}

bool HasObservedStatus(const TenzzaClientContextState *state_ptr) {
    if (!state_ptr || !g_any_status_observed.load(std::memory_order_acquire)) {
        return false;
    }
    std::lock_guard<std::mutex> lk(StatusObservedMutex());
    return StatusObservedStates().find(state_ptr) != StatusObservedStates().end();
}

bool IsTruthyHookEnv(const char *raw) {
    if (!raw || !raw[0]) {
        return false;
    }
    if (raw[0] == '1' && raw[1] == '\0') {
        return true;
    }
    const string low = StringUtil::Lower(string(raw));
    return low == "true" || low == "yes" || low == "on";
}

bool PlanJsonCaptureEnvEnabled() {
    return IsTruthyHookEnv(std::getenv("TENZZA_CAPTURE_PLAN_JSON")) ||
           IsTruthyHookEnv(std::getenv("TENZZA_TRACE_STATUS")) ||
           IsTruthyHookEnv(std::getenv("BENCH_TENZZA_TRACE_STATUS"));
}

bool PhysicalPlanContainsStatusCall(const PhysicalOperator &op);

bool PlanContainsStatusCall(const LogicalOperator &op) {
    if (op.type == LogicalOperatorType::LOGICAL_EXECUTE) {
        auto &execute = op.Cast<LogicalExecute>();
        if (execute.prepared && execute.prepared->physical_plan &&
            PhysicalPlanContainsStatusCall(execute.prepared->physical_plan->Root())) {
            return true;
        }
    }
    if (op.type == LogicalOperatorType::LOGICAL_GET &&
        op.Cast<LogicalGet>().function.name == TENZZA_STATUS_FUNCTION) {
        return true;
    }
    for (const auto &child : op.children) {
        if (child && PlanContainsStatusCall(*child)) {
            return true;
        }
    }
    return false;
}

bool PhysicalPlanContainsStatusCall(const PhysicalOperator &op) {
    if (op.type == PhysicalOperatorType::PREPARE) {
        auto &prepare = op.Cast<PhysicalPrepare>();
        if (prepare.prepared && prepare.prepared->physical_plan &&
            PhysicalPlanContainsStatusCall(prepare.prepared->physical_plan->Root())) {
            return true;
        }
    }
    if (op.type == PhysicalOperatorType::EXECUTE) {
        return PhysicalPlanContainsStatusCall(op.Cast<PhysicalExecute>().plan);
    }
    if (op.type == PhysicalOperatorType::TABLE_SCAN &&
        op.Cast<PhysicalTableScan>().function.name == TENZZA_STATUS_FUNCTION) {
        return true;
    }
    for (const auto &child : op.GetChildren()) {
        if (PhysicalPlanContainsStatusCall(child.get())) {
            return true;
        }
    }
    return false;
}

bool ShouldCapturePlanJson(const LogicalOperator &active_plan, bool is_explain,
                           const TenzzaClientContextState *state_ptr) {
    return is_explain || active_plan.type == LogicalOperatorType::LOGICAL_PREPARE ||
           PlanJsonCaptureEnvEnabled() || HasObservedStatus(state_ptr);
}

bool CanBeCleanStorageMetadataOnlyShape(const LogicalOperator &op) {
    const LogicalOperator *root = &op;
    if ((root->type == LogicalOperatorType::LOGICAL_PREPARE ||
         root->type == LogicalOperatorType::LOGICAL_EXECUTE) &&
        root->children.size() == 1 && root->children[0]) {
        root = root->children[0].get();
    }
    while (root->type == LogicalOperatorType::LOGICAL_PROJECTION && root->children.size() == 1 &&
           root->children[0]) {
        root = root->children[0].get();
    }
    if (root->type == LogicalOperatorType::LOGICAL_EMPTY_RESULT ||
        root->type == LogicalOperatorType::LOGICAL_DUMMY_SCAN ||
        root->type == LogicalOperatorType::LOGICAL_EXPRESSION_GET) {
        return true;
    }
    if (root->type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
        return root->Cast<LogicalAggregate>().groups.empty();
    }
    return false;
}

bool IsGpuUngroupedFixedAggType(const LogicalType &lt) {
    const LogicalTypeId id = lt.id();
    return id == LogicalTypeId::TINYINT || id == LogicalTypeId::SMALLINT ||
           id == LogicalTypeId::INTEGER || id == LogicalTypeId::BIGINT ||
           id == LogicalTypeId::DATE || id == LogicalTypeId::TIMESTAMP ||
           id == LogicalTypeId::TIMESTAMP_TZ;
}

bool ShouldPreferGpuUngroupedFixedAgg(ClientContext &context, const TzdbCpuPlan &plan) {
    const char *cpu_env = std::getenv("TENZZA_TZDB_CPU_FAST_PATH");
    if (cpu_env && std::strcmp(cpu_env, "force") == 0) {
        return false;
    }
    const char *force_env = std::getenv("TENZZA_CPU_EXEC_FORCE");
    if (force_env && force_env[0] == '1' && force_env[1] == '\0') {
        return false;
    }
    if (!NativeEngineBackend::HasFastGpuDeviceNode() || !TenzzaGpuStoreEnabled()) {
        return false;
    }
    if (plan.kind != TzdbCpuPlanKind::UNGROUPED_AGGREGATE_SCAN &&
        plan.kind != TzdbCpuPlanKind::LINEAR_AGGREGATE_SCAN) {
        return false;
    }
    if (!plan.scan || !plan.scan->bind_data || plan.scan->function.name != "seq_scan") {
        return false;
    }
    if (!plan.filter_clauses.empty() || plan.filter_root_index >= 0 ||
        (plan.scan->table_filters && !plan.scan->table_filters->filters.empty()) ||
        !plan.string_filters.empty() || plan.string_case || plan.temporal_key_expr.active) {
        return false;
    }
    bool has_value_agg = false;
    if (plan.kind == TzdbCpuPlanKind::LINEAR_AGGREGATE_SCAN) {
        has_value_agg = !plan.linear_aggregate_specs.empty();
    } else {
        for (size_t i = 0u; i < plan.aggregates.size(); ++i) {
            const TzdbCpuAggregateSpec &agg = plan.aggregates[i];
            if (agg.kind == TzdbCpuAggKind::COUNT_STAR) {
                continue;
            }
            if (agg.kind != TzdbCpuAggKind::SUM && agg.kind != TzdbCpuAggKind::AVG &&
                agg.kind != TzdbCpuAggKind::MIN && agg.kind != TzdbCpuAggKind::MAX &&
                agg.kind != TzdbCpuAggKind::COUNT_VALUE) {
                return false;
            }
            if (agg.input_index < 0 ||
                static_cast<idx_t>(agg.input_index) >= plan.scan->output_types.size() ||
                !IsGpuUngroupedFixedAggType(
                    plan.scan->output_types[static_cast<idx_t>(agg.input_index)])) {
                return false;
            }
            has_value_agg = true;
        }
    }
    if (!has_value_agg) {
        return false;
    }
    auto &tbl = plan.scan->bind_data->Cast<TableScanBindData>().table;
    if (!tbl.IsDuckTable()) {
        return false;
    }
    std::shared_ptr<TzdbTableHandle> tz =
        FindTzdbForDuckTable(context, tbl.Cast<DuckTableEntry>());
    return tz && tz->total_rows() >= 1000000ULL;
}

unique_ptr<NodeStatistics> TzdbShellScanCardinality(ClientContext &context,
                                                    const FunctionData *bind_data_p) {
    if (bind_data_p) {
        auto &tbl = bind_data_p->Cast<TableScanBindData>().table;
        if (tbl.IsDuckTable()) {
            auto &dt = tbl.Cast<DuckTableEntry>();
            if (std::shared_ptr<TzdbTableHandle> tz = FindTzdbForDuckTable(context, dt)) {
                const idx_t rows = static_cast<idx_t>(tz->total_rows());
                return make_uniq<NodeStatistics>(rows, rows);
            }
        }
    }
    return make_uniq<NodeStatistics>();
}

void SanitizeTzdbShellScanStatistics(ClientContext &ctx, LogicalOperator &op,
                                     bool &saw_tzdb_scan, bool &saw_non_tzdb_scan,
                                     std::shared_ptr<TzdbTableHandle> &first_tzdb) {
    if (op.type == LogicalOperatorType::LOGICAL_GET) {
        auto &get = op.Cast<LogicalGet>();
        if (std::shared_ptr<TzdbTableHandle> bound_tz = GetTzdbHandleFromBindData(get.bind_data.get())) {
            saw_tzdb_scan = true;
            if (!first_tzdb) first_tzdb = std::move(bound_tz);
        } else if (get.function.name == "seq_scan" && get.bind_data) {
            auto &tbl = get.bind_data->Cast<TableScanBindData>().table;
            if (tbl.IsDuckTable()) {
                auto &dt = tbl.Cast<DuckTableEntry>();
                if (std::shared_ptr<TzdbTableHandle> tz = FindTzdbForDuckTable(ctx, dt)) {
                    saw_tzdb_scan = true;
                    if (!first_tzdb) first_tzdb = tz;
                    get.function.statistics =
                        [](ClientContext &context, const FunctionData *bind_data_p,
                           column_t column_index) -> unique_ptr<BaseStatistics> {
                        if (!bind_data_p) {
                            return nullptr;
                        }
                        auto &t = bind_data_p->Cast<TableScanBindData>().table;
                        if (!t.IsDuckTable()) {
                            return nullptr;
                        }
                        auto &d = t.Cast<DuckTableEntry>();
                        std::shared_ptr<TzdbTableHandle> h = FindTzdbForDuckTable(context, d);
                        if (!h || column_index == COLUMN_IDENTIFIER_ROW_ID ||
                            column_index == COLUMN_IDENTIFIER_EMPTY ||
                            column_index >= h->num_cols()) {
                            return nullptr;
                        }
                        return BuildTzdbColumnStatistics(*h, static_cast<uint32_t>(column_index));
                    };
                    get.function.cardinality = TzdbShellScanCardinality;
                    get.estimated_cardinality = static_cast<idx_t>(tz->total_rows());
                    get.has_estimated_cardinality = true;
                } else {
                    saw_non_tzdb_scan = true;
                }
            } else {
                saw_non_tzdb_scan = true;
            }
        } else {
            saw_non_tzdb_scan = true;
        }
    }
    for (size_t i = 0; i < op.children.size(); ++i) {
        if (op.children[i]) {
            SanitizeTzdbShellScanStatistics(ctx, *op.children[i], saw_tzdb_scan, saw_non_tzdb_scan,
                                            first_tzdb);
        }
    }
}

void StampFoldedEmptyResultTzdbHandle(ExecNode &root, const std::shared_ptr<TzdbTableHandle> &tz) {
    if (!tz) return;
    std::vector<ExecNode *> empty_nodes;
    bool saw_scan = false;
    std::vector<ExecNode *> stack;
    stack.push_back(&root);
    while (!stack.empty()) {
        ExecNode *cur = stack.back();
        stack.pop_back();
        if (!cur) continue;
        if (cur->kind == ExecNodeKind::EMPTY_RESULT) {
            empty_nodes.push_back(cur);
        } else if (cur->kind == ExecNodeKind::SEQ_SCAN ||
                   cur->kind == ExecNodeKind::DIRECT_STORAGE_SCAN ||
                   cur->kind == ExecNodeKind::CHUNK_GET ||
                   cur->kind == ExecNodeKind::EXPRESSION_GET) {
            saw_scan = true;
            break;
        }
        for (size_t i = 0u; i < cur->children.size(); ++i) {
            if (cur->children[i]) stack.push_back(cur->children[i].get());
        }
    }
    if (saw_scan || empty_nodes.empty()) return;
    for (size_t i = 0u; i < empty_nodes.size(); ++i) {
        if (!empty_nodes[i]->bind_data) {
            empty_nodes[i]->bind_data = MakeTzdbScanBindData(tz);
        }
    }
}

void CapturePreOptimizedSemanticFilters(OptimizerExtensionInput &input,
                                        unique_ptr<LogicalOperator> &plan) {
    if (!plan) {
        return;
    }
    LogicalOperator &target =
        (plan->type == LogicalOperatorType::LOGICAL_EXPLAIN &&
         plan->children.size() == 1 && plan->children[0])
            ? *plan->children[0]
            : *plan;
    bool saw_tzdb_scan = false;
    bool saw_non_tzdb_scan = false;
    std::shared_ptr<TzdbTableHandle> first_tzdb;
    if (target.type != LogicalOperatorType::LOGICAL_DELETE &&
        target.type != LogicalOperatorType::LOGICAL_UPDATE) {
        SanitizeTzdbShellScanStatistics(input.context, target, saw_tzdb_scan, saw_non_tzdb_scan,
                                        first_tzdb);
    }
    if (!TenzzaHookEnabledForConnection(input.context)) {
        return;
    }
    auto state = GetOrCreateTenzzaState(input.context);
    if (state->IsInternalPlanningActive()) {
        return;
    }
    const auto epoch = state->BeginOptimizerPlanning();
    if (GetTenzzaExecutionMode(input.context) == TenzzaExecutionMode::DUCKDB ||
        IsDdlDmlOrAdminOperator(target.type) ||
        (target.type == LogicalOperatorType::LOGICAL_EXECUTE && target.children.empty()) ||
        PlanContainsStatusFunction(target)) {
        if (PlanContainsStatusCall(target)) {
            MarkStatusObserved(state.get());
        }
        state->AbandonOptimizerPlanning(epoch);
        return;
    }
    TenzzaSemanticFilterCapture captured = CaptureSemanticFilters(input.context, target);
    captured.pre_opt_all_tzdb_scans = (saw_tzdb_scan && !saw_non_tzdb_scan);
    if (captured.pre_opt_all_tzdb_scans) {
        captured.pre_opt_tzdb_handle = std::move(first_tzdb);
    }
    if (!state->CaptureSemanticFilters(epoch, std::move(captured))) {
        state->AbandonOptimizerPlanning(epoch);
    }
}

void RewriteRemainingTzdbScans(ClientContext &ctx, unique_ptr<LogicalOperator> &op) {
    if (!op) {
        return;
    }
    if (op->type == LogicalOperatorType::LOGICAL_DELETE ||
        op->type == LogicalOperatorType::LOGICAL_UPDATE) {
        return;
    }
    if (op->type == LogicalOperatorType::LOGICAL_GET) {
        auto &get = op->Cast<LogicalGet>();
        if (get.function.name == "seq_scan" && get.bind_data) {
            auto &tbl = get.bind_data->Cast<TableScanBindData>().table;
            if (tbl.IsDuckTable()) {
                auto &dt = tbl.Cast<DuckTableEntry>();
                if (std::shared_ptr<TzdbTableHandle> tz = FindTzdbForDuckTable(ctx, dt)) {
                    get.function = MakeTzdbScanTableFunction(!get.projection_ids.empty());
                    get.bind_data = MakeTzdbScanBindData(tz);
                    get.estimated_cardinality = static_cast<idx_t>(tz->total_rows());
                    get.has_estimated_cardinality = true;
                }
            }
        }
    }
    for (size_t i = 0; i < op->children.size(); ++i) {
        RewriteRemainingTzdbScans(ctx, op->children[i]);
    }
}

bool TryParseValidGpuDeviceId(const string &norm_device, int32_t &dev_id_out) {
    dev_id_out = 0;
    if (norm_device == "cpu") {
        return false;
    }
    if (norm_device == "auto" || norm_device == "gpu") {
        int32_t count = 0;
        const auto &api = GetNativeAnalyticalApi();
        if (!api.device_count || api.device_count(&count) != 0 || count <= 0) {
            return false;
        }
        dev_id_out = 0;
        return true;
    }
    const size_t colon = norm_device.find(':');
    if (colon == string::npos || colon + 1 >= norm_device.size()) {
        return false;
    }
    char *end = nullptr;
    const long parsed = std::strtol(norm_device.c_str() + colon + 1, &end, 10);
    if (!end || *end != '\0' || parsed < 0 || parsed > 1024) {
        return false;
    }
    int32_t count = 0;
    const auto &api = GetNativeAnalyticalApi();
    if (!api.device_count || api.device_count(&count) != 0 || parsed >= count) {
        return false;
    }
    dev_id_out = static_cast<int32_t>(parsed);
    return true;
}

KernelRegistry &EnsureAllKernelVariantsRegisteredOnce() {
    KernelRegistry &registry = KernelRegistry::Instance();
    static const bool registered = [&]() {
        registry.EnsureBuiltinRegistered();
        RegisterStringExprEngineVariants();
        EnsureAnalyticalKernelVariantsRegistered(registry);
        return true;
    }();
    (void)registered;
    return registry;
}

void StampPlanningTelemetry(LogicalOperator &op, const PlanningTelemetry &telemetry) {
    if (auto *frag = dynamic_cast<LogicalGpuFragment *>(&op)) {
        frag->planning_telemetry = telemetry;
    }
    for (size_t i = 0u; i < op.children.size(); ++i) {
        if (op.children[i]) {
            StampPlanningTelemetry(*op.children[i], telemetry);
        }
    }
}

bool ShouldRethrowInvariantViolation(const ClientContext &ctx, const InternalException &ex) {
    if (IsVerifyPlanInvariantsEnabled(ctx)) {
        return true;
    }
    const std::string what = ex.what();
    return what.find("[VerifyLogicalPlanInvariants]") != std::string::npos;
}

uint64_t ComputeHookPostOptSignature(const ClientContext &ctx, int32_t dev_id, ExecutionTier tier,
                                     const std::string &forced_variant,
                                     const std::vector<std::string> &disabled_rules) {
    const ExecutionTier eff_tier =
        (tier == ExecutionTier::Tier1Base || IsNativeTier1BaseThreadActive())
            ? ExecutionTier::Tier1Base
            : ExecutionTier::Tier2Spec;
    uint64_t morsel_rows = 0ULL;
    Value sv;
    if (ctx.TryGetCurrentSetting("tenzza_morsel_rows", sv) && !sv.IsNull()) {
        const int64_t v = sv.GetValue<int64_t>();
        if (v > 0LL) morsel_rows = static_cast<uint64_t>(v);
    }
    if (morsel_rows == 0ULL) {
        if (const char *ev = std::getenv("TENZZA_MORSEL_ROWS")) {
            if (ev[0]) {
                char *ep = nullptr;
                const unsigned long long p = std::strtoull(ev, &ep, 10);
                if (ep && ep != ev && !*ep && p > 0ULL) morsel_rows = static_cast<uint64_t>(p);
            }
        }
    }
    uint64_t vram_budget = 0ULL;
    if (const char *raw = std::getenv("TENZZA_VRAM_BUDGET_MB")) {
        if (raw[0] != '\0' && raw[0] != '-') {
            char *ep = nullptr;
            const unsigned long long mb = std::strtoull(raw, &ep, 10);
            if (ep && ep != raw && mb > 0ULL && mb <= (std::numeric_limits<uint64_t>::max() >> 20)) {
                vram_budget = static_cast<uint64_t>(mb) * (1ULL << 20);
            }
        }
    }
    const char *dis_po = std::getenv("TENZZA_DISABLE_POST_OPT");
    const uint32_t flags = (IsVerifyPlanInvariantsEnabled(ctx) ? 1u : 0u) |
                           ((dis_po && dis_po[0] == '1' && dis_po[1] == '\0') ? 2u : 0u);
    return ComputeExecPostOptSignature(dev_id, eff_tier, ResolveTenzzaSchedulerPolicy(ctx),
                                       morsel_rows, vram_budget, flags, forced_variant,
                                       disabled_rules);
}

void CaptureOptimizedPlan(OptimizerExtensionInput &input, unique_ptr<LogicalOperator> &plan) {
    if (plan && PlanContainsDml(*plan)) {
        HandleDmlOrDdlCacheBarrier(input.context, plan.get(), StatementType::INSERT_STATEMENT);
    }
    const bool is_explain = plan && plan->type == LogicalOperatorType::LOGICAL_EXPLAIN &&
                            plan->children.size() == 1 && plan->children[0];
    const bool is_explain_analyze =
        is_explain &&
        plan->Cast<LogicalExplain>().explain_type == ExplainType::EXPLAIN_ANALYZE;
    unique_ptr<LogicalOperator> &active_plan = is_explain ? plan->children[0] : plan;
    struct TzdbFallbackRewriteGuard {
        ClientContext &ctx;
        unique_ptr<LogicalOperator> &root;
        ~TzdbFallbackRewriteGuard() {
            if (root) {
                RewriteRemainingTzdbScans(ctx, root);
            }
        }
    } tzdb_rewrite_guard{input.context, active_plan};

    if (!active_plan || !TenzzaHookEnabledForConnection(input.context)) {
        return;
    }
    auto state = GetOrCreateTenzzaState(input.context);
    if (state->IsInternalPlanningActive()) {
        return;
    }
    const auto exec_mode = GetTenzzaExecutionMode(input.context);
    if (exec_mode == TenzzaExecutionMode::DUCKDB ||
        IsDdlDmlOrAdminOperator(active_plan->type) ||
        (active_plan->type == LogicalOperatorType::LOGICAL_EXECUTE &&
         active_plan->children.empty()) ||
        PlanContainsStatusFunction(*active_plan)) {
        if (PlanContainsStatusCall(*active_plan)) {
            MarkStatusObserved(state.get());
        }
        state->InvalidateOptimizerPlanning();
        return;
    }
    TenzzaOptimizerEpoch epoch;
    TenzzaSemanticFilterCapture semantic_filters;
    if (!state->TakeSemanticFiltersForPost(epoch, semantic_filters)) {
        state->InvalidateOptimizerPlanning();
        return;
    }

    KernelRegistry &registry = EnsureAllKernelVariantsRegisteredOnce();

    const string norm_device = NormalizeTenzzaDevice(GetTenzzaDevice(input.context));
    const bool out_of_query_prepare = !HasActiveQuery(input.context);
    const bool is_prepare =
        (active_plan->type == LogicalOperatorType::LOGICAL_PREPARE) || out_of_query_prepare;
    const bool allow_auto_download = !is_prepare && IsTenzzaAutoDownloadEnabled(input.context);
    int32_t gpu_dev_id = 0;
    bool fast_gpu_checked = false;
    bool fast_gpu_cached = false;
    auto get_fast_gpu_ready = [&]() -> bool {
        if (!fast_gpu_checked) {
            fast_gpu_checked = true;
            fast_gpu_cached = (norm_device != "cpu") && HasGpuHardwareNode() &&
                              IsEngineRuntimeReady() &&
                              ((norm_device == "auto" || norm_device == "gpu")
                                   ? (gpu_dev_id = 0, true)
                                   : TryParseValidGpuDeviceId(norm_device, gpu_dev_id));
        }
        return fast_gpu_cached;
    };
    const bool require_native = IsTenzzaRequired(input.context);
    const bool strict_gpu_requested = (exec_mode == TenzzaExecutionMode::GPU || require_native);
    const bool defer_out_of_query_prepare =
        out_of_query_prepare && !strict_gpu_requested && norm_device != "cpu";
    auto is_engine_loaded_now = []() -> bool {
        return NativeEngineBackend::IsEngineLoadedNow() || IsAnalyticalEngineLoadedNow();
    };
    const auto fusion_policy = GetTenzzaFusionPolicy(input.context);
    const auto scheduler_policy = GetTenzzaSchedulerPolicy(input.context);
    const ExecutionTier active_tier = ResolveTenzzaExecutionTier(input.context);
    const bool is_tier1 = (active_tier == ExecutionTier::Tier1Base);
    const std::string forced_variant = KernelSelector::ActiveForcedVariantEnv();

    bool forced_unknown = false;
    bool forced_known = false;
    bool forced_disabled_by_tier1 = false;
    PhysicalKernelDescriptor forced_desc;
    if (!forced_variant.empty()) {
        if (registry.FindById(forced_variant, forced_desc)) {
            forced_known = true;
            if (is_tier1 && forced_desc.is_specialization) {
                forced_disabled_by_tier1 = true;
            }
        } else {
            forced_unknown = true;
        }
    }

    unique_ptr<LogicalOperator> &frag_target =
        ((active_plan->type == LogicalOperatorType::LOGICAL_PREPARE ||
          active_plan->type == LogicalOperatorType::LOGICAL_EXECUTE) &&
         active_plan->children.size() == 1 && active_plan->children[0])
            ? active_plan->children[0]
            : active_plan;

    bool whole_query_claimed = false;
    bool provenance_rejected = false;
    bool plan_json_captured = false;
    auto capture_plan_json_once = [&]() {
        if (!plan_json_captured && ShouldCapturePlanJson(*active_plan, is_explain, state.get())) {
            state->CapturePlan(*active_plan);
            plan_json_captured = true;
        }
    };

    const std::vector<std::string> disabled_rules_vec = GetCanonicalDisabledRules(input.context);
    PlanningTelemetry planning_telemetry;
    planning_telemetry.execution_tier = active_tier;
    planning_telemetry.disabled_rules = FormatCanonicalDisabledRules(disabled_rules_vec);

    if (!is_explain) {
        try {
            LogicalPassManager provenance_pm;
            std::vector<unique_ptr<LogicalRule>> provenance_rules;
            provenance_rules.push_back(
                MakeFilterProvenanceRule(semantic_filters, &provenance_rejected));
            provenance_pm.AddOnceBatch("FilterProvenance", std::move(provenance_rules));
            provenance_pm.Run(input.context, active_plan, &planning_telemetry);
            if (provenance_rejected) {
                const bool is_prepared_or_rebound_execute =
                    active_plan->type == LogicalOperatorType::LOGICAL_PREPARE ||
                    (active_plan->type == LogicalOperatorType::LOGICAL_EXECUTE &&
                     active_plan->children.size() == 1 && active_plan->children[0]);
                const bool force_fail_closed =
                    require_native || exec_mode != TenzzaExecutionMode::AUTO ||
                    is_prepared_or_rebound_execute;
                state->CapturePlanDecision(
                    epoch,
                    TenzzaSupportDecision(
                        false, TenzzaSupportCode::UNSUPPORTED_EXPRESSION,
                        "optimizer provenance cannot safely preserve an ambiguous integral predicate"),
                    force_fail_closed);
            } else {
                if (forced_disabled_by_tier1) {
                    state->CapturePlanDecision(
                        epoch,
                        TenzzaSupportDecision(
                            false, TenzzaSupportCode::UNSUPPORTED_EXPRESSION,
                            "INELIGIBLE_FORCED_VARIANT: " + forced_variant +
                                " (disabled under Tier1Base)"));
                } else if (!forced_unknown) {
                    const bool gpu_ready_now = NativeEngineBackend::IsFastScanReadyNow();
                    const bool is_meta_shape = CanBeCleanStorageMetadataOnlyShape(*active_plan);
                    if (is_meta_shape || (forced_variant.empty() && !gpu_ready_now)) {
                        frag_target->ResolveOperatorTypes();
                        unique_ptr<TzdbCpuPlan> cpu_plan =
                            LowerLogicalPlanToTzdbCpuPlan(input.context, *frag_target);
                        if (cpu_plan) {
                            bool claim_cpu_plan = false;
                            vector<Value> meta_values;
                            if (IsCleanStorageMetadataOnlyTzdbCpuPlan(input.context, *cpu_plan,
                                                                      meta_values)) {
                                const bool is_const_or_empty =
                                    cpu_plan->kind == TzdbCpuPlanKind::CONSTANT_ROW ||
                                    cpu_plan->kind == TzdbCpuPlanKind::EMPTY_RESULT;
                                if (forced_variant.empty()) {
                                    if (!is_const_or_empty) {
                                        if (!defer_out_of_query_prepare && !is_tier1 &&
                                            scheduler_policy != TenzzaSchedulerPolicy::GPU) {
                                            cpu_plan->storage_metadata_only = true;
                                            cpu_plan->constant_values = std::move(meta_values);
                                            claim_cpu_plan = true;
                                        }
                                    } else if (!(cpu_plan->kind == TzdbCpuPlanKind::EMPTY_RESULT &&
                                                 semantic_filters.pre_opt_all_tzdb_scans &&
                                                 semantic_filters.pre_opt_tzdb_handle &&
                                                 !defer_out_of_query_prepare &&
                                                 !(is_prepare && !strict_gpu_requested &&
                                                   !is_engine_loaded_now()) &&
                                                 get_fast_gpu_ready())) {
                                        claim_cpu_plan = true;
                                    }
                                } else if (forced_known) {
                                    const bool device_ok =
                                        (norm_device != "cpu" || forced_desc.supports_cpu);
                                    if (cpu_plan->kind == TzdbCpuPlanKind::CONSTANT_ROW &&
                                        forced_desc.op_class == LogicalOpClass::EXPR_EVAL &&
                                        device_ok) {
                                        cpu_plan->forced_variant = forced_variant;
                                        claim_cpu_plan = true;
                                    } else if (cpu_plan->kind == TzdbCpuPlanKind::EMPTY_RESULT &&
                                               forced_variant == "scan.empty" && device_ok) {
                                        cpu_plan->forced_variant = forced_variant;
                                        claim_cpu_plan = true;
                                    } else if (!defer_out_of_query_prepare && !is_tier1 &&
                                               !is_const_or_empty &&
                                               forced_variant == "agg.u1_storage_minmax" &&
                                               device_ok) {
                                        cpu_plan->storage_metadata_only = true;
                                        cpu_plan->constant_values = std::move(meta_values);
                                        cpu_plan->forced_variant = forced_variant;
                                        claim_cpu_plan = true;
                                    }
                                }
                            } else if (!defer_out_of_query_prepare && forced_variant.empty() &&
                                       !gpu_ready_now &&
                                       scheduler_policy != TenzzaSchedulerPolicy::GPU &&
                                       semantic_filters.complete &&
                                       exec_mode == TenzzaExecutionMode::AUTO && !require_native &&
                                       !ShouldPreferGpuUngroupedFixedAgg(input.context,
                                                                         *cpu_plan) &&
                                       IsSmallTzdbCpuPlanEligible(input.context, *cpu_plan,
                                                                  exec_mode)) {
                                cpu_plan->cpu_small_tzdb_eligible = true;
                                claim_cpu_plan = true;
                            }
                            if (claim_cpu_plan) {
                                capture_plan_json_once();
                                const vector<ColumnBinding> bindings =
                                    frag_target->GetColumnBindings();
                                const vector<LogicalType> out_types = frag_target->types;
                                const idx_t est_rows =
                                    frag_target->has_estimated_cardinality
                                        ? frag_target->estimated_cardinality
                                        : frag_target->EstimateCardinality(input.context);
                                shared_ptr<TzdbCpuPlan> shared_cpu_plan(cpu_plan.release());
                                frag_target = make_uniq<LogicalTzdbCpuSource>(
                                    bindings, out_types, est_rows, std::move(shared_cpu_plan),
                                    state);
                                whole_query_claimed = true;
                            }
                        }
                    }
                }
            }
        } catch (const InternalException &ex) {
            if (ShouldRethrowInvariantViolation(input.context, ex)) {
                throw;
            }
        } catch (...) {
        }
    }

    capture_plan_json_once();

    if (whole_query_claimed || provenance_rejected || forced_unknown || forced_disabled_by_tier1) {
        return;
    }

    const bool engine_loaded_now = is_engine_loaded_now();
    if (is_explain && !is_explain_analyze && !strict_gpu_requested && !engine_loaded_now) {
        state->AbandonOptimizerPlanning(epoch);
        return;
    }

    if (!frag_target || !PlanHasGpuEligibleCandidate(*frag_target, strict_gpu_requested)) {
        if (!is_explain) {
            state->CapturePlanDecision(
                epoch,
                TenzzaSupportDecision(
                    false, TenzzaSupportCode::NATIVE_PLAN_UNAVAILABLE,
                    "query is not GPU-eligible (system catalog or non-analytical shape)"));
        }
        return;
    }

    if (is_prepare && !strict_gpu_requested && norm_device != "cpu" &&
        (out_of_query_prepare || !engine_loaded_now)) {
        state->CaptureLazyPrepareDeferred(epoch);
        return;
    }

    if (!get_fast_gpu_ready()) {
        if (!is_explain) {
            if (forced_known && !forced_variant.empty() && norm_device == "cpu") {
                state->CapturePlanDecision(
                    epoch,
                    TenzzaSupportDecision(false, TenzzaSupportCode::UNSUPPORTED_EXPRESSION,
                                          "INELIGIBLE_FORCED_VARIANT: " + forced_variant));
            } else {
                state->CapturePlanDecision(
                    epoch, ClassifyGpuUnavailableDecision(norm_device, allow_auto_download));
            }
        }
        return;
    }

    if (frag_target) {
        try {
            GpuPostOptStats post_opt_stats;
            RunGpuPostOptimizerWithTelemetryForDevice(input.context, frag_target, gpu_dev_id,
                                                      &post_opt_stats, &planning_telemetry,
                                                      active_tier);
            frag_target->ResolveOperatorTypes();
        } catch (const InternalException &ex) {
            if (ShouldRethrowInvariantViolation(input.context, ex)) {
                throw;
            }
        } catch (...) {
        }
    }

    FragmentPushdownOptions frag_opts;
    frag_opts.mode = exec_mode;
    frag_opts.require_native = require_native;
    frag_opts.device = norm_device;
    frag_opts.fusion_policy = fusion_policy;
    frag_opts.allow_leaf_source = !is_tier1;
    frag_opts.allow_streaming_operator = false;
    frag_opts.leaf_min_rows = FragmentPushdown::LeafMinRowsFromEnv();
    frag_opts.allow_gpu_fragment_executor = true;
    frag_opts.require_gpu_runtime_ready = true;
    frag_opts.prefer_resident_multi_agg_only = true;
    frag_opts.gpu_device_id = gpu_dev_id;
    frag_opts.forced_variant = forced_variant;

    FragmentPushdownResult frag_res =
        FragmentPushdown::Run(input.context, frag_target, frag_opts, state);

    if (frag_res.pushed_down && frag_target) {
        if (frag_res.plan && frag_res.plan->exec_root) {
            if (semantic_filters.pre_opt_all_tzdb_scans && semantic_filters.pre_opt_tzdb_handle) {
                StampFoldedEmptyResultTzdbHandle(*frag_res.plan->exec_root,
                                                 semantic_filters.pre_opt_tzdb_handle);
            }
            try {
                std::string phys_err;
                const bool post_opt_ok = RunExecTreePostOptimizerWithTelemetry(
                    &input.context, *frag_res.plan->exec_root, gpu_dev_id, active_tier,
                    forced_variant, disabled_rules_vec, nullptr, &planning_telemetry, &phys_err);
                frag_res.plan->exec_root->post_opt_invocations++;
                if (post_opt_ok) {
                    frag_res.plan->exec_root->post_opt_signature = ComputeHookPostOptSignature(
                        input.context, gpu_dev_id, active_tier, forced_variant, disabled_rules_vec);
                    frag_res.plan->exec_root->post_opt_telemetry = planning_telemetry;
                    frag_res.plan->exec_root->post_opt_completed = true;
                } else {
                    frag_res.plan->exec_root->post_opt_completed = false;
                }
            } catch (const InternalException &ex) {
                if (ShouldRethrowInvariantViolation(input.context, ex)) {
                    throw;
                }
            } catch (...) {
            }
            if (plan_json_captured) {
                state->UpdateLastPlanJsonExecAttribution(*frag_res.plan->exec_root);
            }
        }
        StampPlanningTelemetry(*frag_target, planning_telemetry);
        state->RecordPlanningTelemetry(frag_res.plan.get(), planning_telemetry);
    }

    if (!frag_res.pushed_down && !is_explain) {
        state->CapturePlanDecision(epoch, frag_res.decision);
    }
}

// Both fallback table scans and lowered native scans can retain an
// immutable companion handle. DML changes its visibility without changing
// the catalog version. Repeat discovery in the executing transaction.
bool HasBoundCompanionScan(const ExecNode &node) {
    if (IsCompanionFallbackTzdbBindData(node.bind_data.get())) return true;
    for (const auto &child : node.children) {
        if (child && HasBoundCompanionScan(*child)) return true;
    }
    return false;
}

bool HasBoundCompanionScan(const PhysicalOperator &op) {
    if (const auto *source = dynamic_cast<const PhysicalTzdbCpuSource *>(&op)) {
        const auto &plan = source->GetCpuPlan();
        if (!plan || !plan->scan || !plan->scan->bind_data || plan->scan->function.name != "seq_scan")
            return false;
        const auto &bind = plan->scan->bind_data->Cast<TableScanBindData>();
        // A metadata-only or compressed CPU source cannot switch to an
        // MVCC scan in GetData after writes have invalidated its snapshot.
        return !bind.table.ParentCatalog().GetAttached().IsReadOnly();
    }
    if (const auto fragment = GetGpuFragmentPlanIfSource(op)) {
        if (fragment->exec_root && HasBoundCompanionScan(*fragment->exec_root)) return true;
        if (fragment->subtree_multi_agg_spec &&
            IsCompanionFallbackTzdbBindData(fragment->subtree_multi_agg_spec->bind_data.get())) return true;
    }
    if (op.type == PhysicalOperatorType::TABLE_SCAN) {
        const auto &scan = op.Cast<PhysicalTableScan>();
        return scan.function.name == TENZZA_SCAN_TZDB_FUNCTION &&
               IsCompanionFallbackTzdbBindData(scan.bind_data.get());
    }
    if (op.type == PhysicalOperatorType::EXECUTE)
        return HasBoundCompanionScan(op.Cast<PhysicalExecute>().plan);
    for (auto &child : op.GetChildren()) {
        if (HasBoundCompanionScan(child.get())) return true;
    }
    return false;
}

bool PhysicalPlanContainsStorageMetadataOnlyTzdbCpuSource(const PhysicalOperator &op) {
    if (const auto *src = dynamic_cast<const PhysicalTzdbCpuSource *>(&op)) {
        const auto &cpu_plan = src->GetCpuPlan();
        if (cpu_plan && cpu_plan->storage_metadata_only) {
            return true;
        }
    }
    if (op.type == PhysicalOperatorType::PREPARE) {
        const auto &prepare = op.Cast<PhysicalPrepare>();
        if (prepare.prepared && prepare.prepared->physical_plan &&
            PhysicalPlanContainsStorageMetadataOnlyTzdbCpuSource(
                prepare.prepared->physical_plan->Root())) {
            return true;
        }
        return false;
    }
    if (op.type == PhysicalOperatorType::EXECUTE) {
        return PhysicalPlanContainsStorageMetadataOnlyTzdbCpuSource(
            op.Cast<PhysicalExecute>().plan);
    }
    const auto kids = op.GetChildren();
    for (size_t i = 0; i < kids.size(); ++i) {
        if (PhysicalPlanContainsStorageMetadataOnlyTzdbCpuSource(kids[i].get())) {
            return true;
        }
    }
    return false;
}

bool PhysicalPlanContainsScanTzdbCpuSource(const PhysicalOperator &op) {
    if (const auto *src = dynamic_cast<const PhysicalTzdbCpuSource *>(&op)) {
        const auto &cpu_plan = src->GetCpuPlan();
        if (cpu_plan && cpu_plan->kind != TzdbCpuPlanKind::CONSTANT_ROW &&
            cpu_plan->kind != TzdbCpuPlanKind::EMPTY_RESULT) {
            return true;
        }
    }
    if (op.type == PhysicalOperatorType::PREPARE) {
        const auto &prepare = op.Cast<PhysicalPrepare>();
        if (prepare.prepared && prepare.prepared->physical_plan &&
            PhysicalPlanContainsScanTzdbCpuSource(prepare.prepared->physical_plan->Root())) {
            return true;
        }
        return false;
    }
    if (op.type == PhysicalOperatorType::EXECUTE) {
        return PhysicalPlanContainsScanTzdbCpuSource(op.Cast<PhysicalExecute>().plan);
    }
    const auto kids = op.GetChildren();
    for (size_t i = 0; i < kids.size(); ++i) {
        if (PhysicalPlanContainsScanTzdbCpuSource(kids[i].get())) {
            return true;
        }
    }
    return false;
}

} // namespace

void TenzzaClientContextState::RecordDuckDbFallbackSchedulerIfUnrecorded(
    ClientContext &context) {
    {
        lock_guard<mutex> guard(state_lock);
        if (current_query_epoch != 0 &&
            last_scheduler_recorded_query_epoch == current_query_epoch) {
            return;
        }
        if (current_query_epoch != 0) {
            last_scheduler_recorded_query_epoch = current_query_epoch;
        }
    }
    const auto exec_mode = GetTenzzaExecutionMode(context);
    if (exec_mode == TenzzaExecutionMode::DUCKDB) {
        RecordSchedulerNoneExecution();
        return;
    }
    const auto scheduler_policy = GetTenzzaSchedulerPolicy(context);
    const string norm_device = NormalizeTenzzaDevice(GetTenzzaDevice(context));
    if (exec_mode == TenzzaExecutionMode::AUTO && norm_device == "cpu" &&
        scheduler_policy == TenzzaSchedulerPolicy::GPU && !IsTenzzaRequired(context)) {
        RecordSchedulerGpuFallbackToCpu("[OWNER:AQE_RUNTIME] cpu_device_selected");
        return;
    }
    if (scheduler_policy == TenzzaSchedulerPolicy::GPU && !IsTenzzaRequired(context)) {
        RecordSchedulerGpuFallbackToCpu("[OWNER:PLAN_ADMIT] duckdb_fallback");
        return;
    }
    RecordSchedulerCpuExecution();
}

RebindQueryInfo TenzzaClientContextState::GuardPreparedPolicy(
    ClientContext &context, PreparedStatementData &prepared, RebindQueryInfo current_rebind) {
    if (!prepared.physical_plan) {
        return current_rebind;
    }
    const PhysicalOperator &root = prepared.physical_plan->Root();
    if (prepared.unbound_statement && HasBoundCompanionScan(root)) {
        return RebindQueryInfo::ATTEMPT_TO_REBIND;
    }
    const ExecutionTier current_tier = ResolveTenzzaExecutionTier(context);
    const std::string current_disabled_rules =
        FormatCanonicalDisabledRules(GetCanonicalDisabledRules(context));
    if (PhysicalPlanContainsGpuFragment(root) || PhysicalPlanContainsTzdbCpuSource(root)) {
        if (GetTenzzaExecutionMode(context) == TenzzaExecutionMode::DUCKDB ||
            !TenzzaHookEnabledForConnection(context)) {
            return RebindQueryInfo::ATTEMPT_TO_REBIND;
        }
        if (current_tier == ExecutionTier::Tier1Base &&
            PhysicalPlanContainsStorageMetadataOnlyTzdbCpuSource(root)) {
            return RebindQueryInfo::ATTEMPT_TO_REBIND;
        }
        if (ResolveTenzzaSchedulerPolicy(context) == TenzzaSchedulerPolicy::GPU &&
            PhysicalPlanContainsScanTzdbCpuSource(root)) {
            return RebindQueryInfo::ATTEMPT_TO_REBIND;
        }
        if (PhysicalPlanContainsGpuFragment(root)) {
            if (!PhysicalPlanMatchesFragmentPolicy(root, current_tier, current_disabled_rules)) {
                return RebindQueryInfo::ATTEMPT_TO_REBIND;
            }
            if (current_tier == ExecutionTier::Tier1Base &&
                PhysicalPlanContainsGpuSubtreeMultiAgg(root)) {
                return RebindQueryInfo::ATTEMPT_TO_REBIND;
            }
        }
        return current_rebind;
    }
    if (TenzzaHookEnabledForConnection(context) &&
        GetTenzzaExecutionMode(context) != TenzzaExecutionMode::DUCKDB &&
        !PhysicalPlanContainsStatusFunction(root)) {
        const bool strict_gpu_requested =
            GetTenzzaExecutionMode(context) == TenzzaExecutionMode::GPU ||
            IsTenzzaRequired(context);
        if (IsLazyDeferredPrepare(&prepared) && prepared.unbound_statement &&
            prepared.statement_type == StatementType::SELECT_STATEMENT &&
            (strict_gpu_requested || NormalizeTenzzaDevice(GetTenzzaDevice(context)) != "cpu")) {
            return RebindQueryInfo::ATTEMPT_TO_REBIND;
        }
        ExecutionTier compiled_tier = ExecutionTier::Tier2Spec;
        std::string compiled_rules;
        if (TryGetCompiledPolicy(compiled_tier, compiled_rules) &&
            (compiled_tier != current_tier || compiled_rules != current_disabled_rules)) {
            return RebindQueryInfo::ATTEMPT_TO_REBIND;
        }
    }
    return current_rebind;
}

RebindQueryInfo TenzzaClientContextState::OnRebindPreparedStatement(
    ClientContext &context, BindPreparedStatementCallbackInfo &info,
    RebindQueryInfo current_rebind) {
    return GuardPreparedPolicy(context, info.prepared_statement, current_rebind);
}

RebindQueryInfo TenzzaClientContextState::OnExecutePrepared(
    ClientContext &context, PreparedStatementCallbackInfo &info,
    RebindQueryInfo current_rebind) {
    if (info.prepared_statement.physical_plan) {
        HandlePreparedDmlCacheBarrier(context, info.prepared_statement.physical_plan->Root(),
                                      info.prepared_statement.statement_type);
    }
    const auto rebind = GuardPreparedPolicy(context, info.prepared_statement, current_rebind);
    if (rebind == RebindQueryInfo::DO_NOT_REBIND && !IsInternalPlanningActive() &&
        TenzzaHookEnabledForConnection(context) && info.prepared_statement.physical_plan) {
        const auto &root = info.prepared_statement.physical_plan->Root();
        const bool executes_select =
            info.prepared_statement.statement_type == StatementType::SELECT_STATEMENT ||
            (info.prepared_statement.statement_type == StatementType::EXECUTE_STATEMENT &&
             info.prepared_statement.properties.return_type == StatementReturnType::QUERY_RESULT &&
             root.type == PhysicalOperatorType::EXECUTE);
        if (executes_select && !PhysicalPlanContainsStatusFunction(root)) {
            if (!PhysicalPlanContainsGpuFragment(root) &&
                !PhysicalPlanContainsTzdbCpuSource(root)) {
                RecordPreparedDuckDbFallback();
                RecordDuckDbFallbackSchedulerIfUnrecorded(context);
            }
        }
    }
    return rebind;
}

RebindQueryInfo TenzzaClientContextState::OnFinalizePrepare(
    ClientContext &context, PreparedStatementData &prepared_statement,
    PreparedStatementMode prepare_mode) {
    bool trigger_broad_cache_barrier = false;
    {
        lock_guard<mutex> guard(state_lock);
        if (internal_planning_depth == 0 &&
            IsPreparedPolicyBarrier(prepared_statement.statement_type)) {
            if (prepared_policy_epoch == std::numeric_limits<uint64_t>::max()) {
                throw OutOfRangeException("Tenzza prepared policy epoch exhausted");
            }
            ++prepared_policy_epoch;
            prepared_policy_proof = TenzzaPreparedPolicyProof();
            const StatementType st = prepared_statement.statement_type;
            trigger_broad_cache_barrier =
                (st == StatementType::ALTER_STATEMENT || st == StatementType::DROP_STATEMENT ||
                 st == StatementType::COPY_STATEMENT ||
                 st == StatementType::COPY_DATABASE_STATEMENT ||
                 st == StatementType::VACUUM_STATEMENT || st == StatementType::DETACH_STATEMENT);
        }
    }
    if (trigger_broad_cache_barrier) {
        HandleDmlOrDdlCacheBarrier(context, nullptr, prepared_statement.statement_type);
    }
    if (IsInternalPlanningActive()) {
        return RebindQueryInfo::DO_NOT_REBIND;
    }
    const PreparedStatementData *target_prepared = &prepared_statement;
    if (prepared_statement.physical_plan &&
        prepared_statement.physical_plan->Root().type == PhysicalOperatorType::PREPARE) {
        auto &prepare = prepared_statement.physical_plan->Root().Cast<PhysicalPrepare>();
        if (prepare.prepared) {
            target_prepared = prepare.prepared.get();
        }
    }
    const bool was_lazy_deferred =
        IsLazyDeferredPrepare(&prepared_statement) ||
        (target_prepared != &prepared_statement && IsLazyDeferredPrepare(target_prepared));
    UnmarkLazyPrepareDeferred(&prepared_statement);
    if (target_prepared != &prepared_statement) {
        UnmarkLazyPrepareDeferred(target_prepared);
    }
    if (!TenzzaHookEnabledForConnection(context)) {
        InvalidateOptimizerPlanning();
        return RebindQueryInfo::DO_NOT_REBIND;
    }
    if (!prepared_statement.physical_plan) {
        InvalidateOptimizerPlanning();
        return RebindQueryInfo::DO_NOT_REBIND;
    }
    if (PhysicalPlanContainsStatusFunction(prepared_statement.physical_plan->Root())) {
        if (PhysicalPlanContainsStatusCall(prepared_statement.physical_plan->Root())) {
            MarkStatusObserved(this);
        }
        InvalidateOptimizerPlanning();
        return RebindQueryInfo::DO_NOT_REBIND;
    }
    const auto execution_mode = GetTenzzaExecutionMode(context);
    const auto fusion_policy = GetTenzzaFusionPolicy(context);
    if (execution_mode == TenzzaExecutionMode::DUCKDB) {
        InvalidateOptimizerPlanning();
        RecordFusionDecision(fusion_policy, false);
        RecordSupportDecision(execution_mode, "duckdb",
                              TenzzaSupportDecision(false, TenzzaSupportCode::MODE_DUCKDB,
                                                    "duckdb mode bypasses Tenzza"),
                              0);
        const auto &root = prepared_statement.physical_plan->Root();
        const bool is_prepare_only = prepare_mode == PreparedStatementMode::PREPARE_ONLY ||
                                     root.type == PhysicalOperatorType::PREPARE;
        const bool prepares_select_duckdb =
            (root.type == PhysicalOperatorType::PREPARE)
                ? (target_prepared != &prepared_statement &&
                   target_prepared->statement_type == StatementType::SELECT_STATEMENT)
                : (prepared_statement.statement_type == StatementType::SELECT_STATEMENT);
        if (is_prepare_only && prepares_select_duckdb) {
            MarkLazyPrepareDeferred(target_prepared);
        }
        const bool executes_query =
            prepared_statement.statement_type == StatementType::SELECT_STATEMENT ||
            (prepared_statement.statement_type == StatementType::EXECUTE_STATEMENT &&
             prepared_statement.properties.return_type == StatementReturnType::QUERY_RESULT);
        if (!is_prepare_only && executes_query) {
            RecordExecutionPath("duckdb_fallback", "duckdb");
            RecordSchedulerNoneExecution();
        } else {
            RecordExecutionPath("none", "");
        }
        return RebindQueryInfo::DO_NOT_REBIND;
    }
    auto &outer_plan = *prepared_statement.physical_plan;
    auto &outer_root = outer_plan.Root();
    bool prepares_select = prepared_statement.statement_type == StatementType::SELECT_STATEMENT;
    PhysicalPlan *select_plan = prepares_select ? &outer_plan : nullptr;
    if (outer_root.type == PhysicalOperatorType::PREPARE) {
        auto &prepare = outer_root.Cast<PhysicalPrepare>();
        prepares_select = prepare.prepared &&
                          prepare.prepared->statement_type == StatementType::SELECT_STATEMENT;
        if (prepares_select && prepare.prepared->physical_plan) {
            select_plan = prepare.prepared->physical_plan.get();
        }
    } else if (outer_root.type == PhysicalOperatorType::EXECUTE) {
        auto &execute = outer_root.Cast<PhysicalExecute>();
        if (execute.prepared &&
            execute.prepared->statement_type == StatementType::SELECT_STATEMENT) {
            prepares_select = true;
            select_plan = &outer_plan;
        }
    }

    const bool lazy_prepare_deferred = prepares_select ? TakeLazyPrepareDeferred() : false;
    TenzzaSupportDecision decision;
    bool reject_duckdb_fallback = false;
    bool decision_epoch_matched = false;
    if (prepares_select) {
        decision = TakePlanDecision(reject_duckdb_fallback, decision_epoch_matched);
    } else {
        InvalidateOptimizerPlanning();
    }
    const bool has_captured_decision =
        decision_epoch_matched && decision.code != TenzzaSupportCode::NOT_EVALUATED;

    if (prepares_select) {
        RecordCompiledPolicy(ResolveTenzzaExecutionTier(context),
                             FormatCanonicalDisabledRules(GetCanonicalDisabledRules(context)));
    }

    if (lazy_prepare_deferred && select_plan &&
        !PhysicalPlanContainsGpuFragment(select_plan->Root()) &&
        !PhysicalPlanContainsTzdbCpuSource(select_plan->Root())) {
        MarkLazyPrepareDeferred(target_prepared);
        RecordSupportDecision(
            execution_mode, "duckdb",
            TenzzaSupportDecision(false, TenzzaSupportCode::NOT_EVALUATED,
                                  "lazy prepare deferred until execution"),
            0);
        RecordExecutionPath("none", "");
        return RebindQueryInfo::DO_NOT_REBIND;
    }

    const std::string forced_variant = KernelSelector::ActiveForcedVariantEnv();
    if (prepares_select && !forced_variant.empty()) {
        KernelRegistry &registry = EnsureAllKernelVariantsRegisteredOnce();
        PhysicalKernelDescriptor forced_desc;
        const bool forced_known = registry.FindById(forced_variant, forced_desc);
        const bool is_cpu_device = NormalizeTenzzaDevice(GetTenzzaDevice(context)) == "cpu";
        const bool is_tier1 = (ResolveTenzzaExecutionTier(context) == ExecutionTier::Tier1Base);
        string forced_fail_detail;
        if (!forced_known) {
            forced_fail_detail = "UNKNOWN_PHYSICAL_VARIANT: " + forced_variant;
        } else if (is_tier1 && forced_desc.is_specialization) {
            forced_fail_detail = "INELIGIBLE_FORCED_VARIANT: " + forced_variant +
                                 " (disabled under Tier1Base)";
        } else if (is_cpu_device && !forced_desc.supports_cpu) {
            forced_fail_detail = "INELIGIBLE_FORCED_VARIANT: " + forced_variant;
        } else if (decision.message.find("INELIGIBLE_FORCED_VARIANT") != string::npos) {
            forced_fail_detail = decision.message;
        }
        if (!forced_fail_detail.empty()) {
            const bool complete_native_required_forced =
                execution_mode == TenzzaExecutionMode::GPU ||
                IsTenzzaRequired(context) || reject_duckdb_fallback;
            const bool is_prepare_only =
                prepare_mode == PreparedStatementMode::PREPARE_ONLY ||
                outer_root.type == PhysicalOperatorType::PREPARE;
            {
                lock_guard<mutex> guard(state_lock);
                state.requested_mode = TenzzaExecutionModeName(execution_mode);
                state.selected_engine = complete_native_required_forced ? "none" : "duckdb";
                state.support_code = "UNSUPPORTED_OPERATION";
                state.support_message = forced_fail_detail;
                state.native_physical_children = 0;
                state.last_error = forced_fail_detail;
            }
            if (complete_native_required_forced) {
                if (was_lazy_deferred) {
                    MarkLazyPrepareDeferred(target_prepared);
                }
                RecordExecutionPath("none", "");
                throw NotImplementedException(forced_fail_detail);
            }
            if (is_prepare_only) {
                RecordExecutionPath("none", "");
            } else {
                RecordExecutionPath("duckdb_fallback", "duckdb");
            }
            return RebindQueryInfo::DO_NOT_REBIND;
        }
    }

    if (has_captured_decision) {
        RecordFusionDecision(fusion_policy, false);
    }

    if (select_plan && PhysicalPlanContainsTzdbCpuSource(select_plan->Root())) {
        RecordSupportDecision(
            execution_mode, "tenzza",
            TenzzaSupportDecision(true, TenzzaSupportCode::SUPPORTED,
                                  "zero-GPU-load storage metadata / .tzdb CPU execution"),
            0);
        RecordExecutionPath("none", "");
        ClearLastError();
        return RebindQueryInfo::DO_NOT_REBIND;
    }

    if (select_plan && PhysicalPlanContainsGpuFragment(select_plan->Root())) {
        const shared_ptr<FragmentPlan> frag_plan =
            GetGpuFragmentPlanIfSource(select_plan->Root());
        const bool is_whole_query_native =
            frag_plan && frag_plan->exec_root != nullptr;
        const bool is_prepare_only = prepare_mode == PreparedStatementMode::PREPARE_ONLY ||
                                     outer_root.type == PhysicalOperatorType::PREPARE;
        if (is_whole_query_native) {
            RecordSupportDecision(
                execution_mode, "tenzza",
                TenzzaSupportDecision(true, TenzzaSupportCode::SUPPORTED,
                                      "native GPU fragment execution"),
                0);
            RecordExecutionPath("none", "");
            ClearLastError();
            return RebindQueryInfo::DO_NOT_REBIND;
        }
        const bool complete_native_required_mixed =
            execution_mode == TenzzaExecutionMode::GPU ||
            IsTenzzaRequired(context) || reject_duckdb_fallback;
        if (!complete_native_required_mixed) {
            RecordSupportDecision(
                execution_mode, "tenzza",
                TenzzaSupportDecision(true, TenzzaSupportCode::SUPPORTED,
                                      "GPU fragment leaf pushdown"),
                CountGpuFragmentPhysicalChildren(select_plan->Root()));
            if (is_prepare_only) {
                RecordExecutionPath("none", "");
            } else {
                RecordExecutionPath("fused", "subtree_grouped_fixed_multi_agg");
            }
            return RebindQueryInfo::DO_NOT_REBIND;
        }
    }

    const bool complete_native_required =
        execution_mode == TenzzaExecutionMode::GPU ||
        IsTenzzaRequired(context) || reject_duckdb_fallback;
    if (prepares_select && complete_native_required) {
        const auto support_code = decision.code == TenzzaSupportCode::NOT_EVALUATED
                                      ? TenzzaSupportCode::NATIVE_PLAN_UNAVAILABLE
                                      : decision.code;
        const string npu_prefix = "NATIVE_PLAN_UNAVAILABLE: ";
        string detail =
            decision.message.empty()
                ? "complete childless Tenzza plan lowering is not available for this query"
                : decision.message;
        while (detail.compare(0, npu_prefix.size(), npu_prefix) == 0) {
            detail.erase(0, npu_prefix.size());
        }
        if (detail.empty()) {
            detail = "complete childless Tenzza plan lowering is not available for this query";
        }
        const string message =
            (support_code == TenzzaSupportCode::NATIVE_PLAN_UNAVAILABLE)
                ? (npu_prefix + detail)
                : (npu_prefix + string(TenzzaSupportCodeName(support_code)) + ": " + detail);
        if (was_lazy_deferred) {
            MarkLazyPrepareDeferred(target_prepared);
        }
        RecordSupportDecision(execution_mode, "none",
                              TenzzaSupportDecision(false, support_code, message,
                                                    decision.plan_path),
                              0);
        RecordExecutionPath("none", "");
        RecordNativeError(message);
        throw NotImplementedException(message);
    }

    if (select_plan) {
        auto fallback_code = decision.code == TenzzaSupportCode::NOT_EVALUATED
                                 ? TenzzaSupportCode::NATIVE_PLAN_UNAVAILABLE
                                 : decision.code;
        string fallback_message = decision.message.empty()
                                      ? "complete childless Tenzza plan lowering is not available"
                                      : decision.message;
        if (!decision.supported && decision.code != TenzzaSupportCode::NOT_EVALUATED) {
            fallback_code = decision.code;
            if (!decision.message.empty()) {
                fallback_message = decision.message;
            }
        }
        RecordSupportDecision(execution_mode, "duckdb",
                              TenzzaSupportDecision(false, fallback_code, fallback_message,
                                                    decision.plan_path),
                              0);
        const bool is_prepare_only = prepare_mode == PreparedStatementMode::PREPARE_ONLY ||
                                     outer_root.type == PhysicalOperatorType::PREPARE;
        if (is_prepare_only) {
            RecordExecutionPath("none", "");
        } else {
            RecordExecutionPath("duckdb_fallback", "duckdb");
            RecordDuckDbFallbackSchedulerIfUnrecorded(context);
        }
    } else if (prepare_mode != PreparedStatementMode::PREPARE_ONLY &&
               prepared_statement.statement_type == StatementType::EXECUTE_STATEMENT &&
               prepared_statement.properties.return_type == StatementReturnType::QUERY_RESULT &&
               outer_root.type == PhysicalOperatorType::EXECUTE) {
        if (!PhysicalPlanContainsGpuFragment(outer_root) &&
            !PhysicalPlanContainsTzdbCpuSource(outer_root)) {
            RecordPreparedDuckDbFallback();
            RecordDuckDbFallbackSchedulerIfUnrecorded(context);
        }
    }
    return RebindQueryInfo::DO_NOT_REBIND;
}

void TenzzaClientContextState::RecordTzdbCpuExecution(const string &operator_family_p,
                                                      const string &forced_variant_p) {
    string resolved_variant =
        !forced_variant_p.empty()
            ? forced_variant_p
            : KernelRegistry::Instance().DefaultVariantForLegacyFamily(operator_family_p);
    if (resolved_variant.empty()) {
        resolved_variant = operator_family_p;
    }
    string kernel_tier = "native_pipeline";
    PhysicalKernelDescriptor desc;
    if (KernelRegistry::Instance().FindById(resolved_variant, desc)) {
        kernel_tier = KernelTierKindToName(desc.tier);
    } else if (operator_family_p == "storage_minmax" ||
               operator_family_p.compare(0, 9, "tzdb_cpu_") == 0) {
        kernel_tier = "fused";
    }
    {
        lock_guard<mutex> guard(state_lock);
        state.native_query_executions++;
        state.selected_engine = "tenzza";
        state.support_code = "SUPPORTED";
        state.native_physical_children = 0;
        state.kernel_tier = std::move(kernel_tier);
        state.operator_family = operator_family_p;
        state.physical_variant = std::move(resolved_variant);
        state.last_error.clear();
        state.native_scan_time_ns = 0;
        state.native_append_time_ns = 0;
        state.native_compute_time_ns = 0;
    }
    RecordSchedulerCpuExecution();
}

shared_ptr<TenzzaClientContextState> GetOrCreateTenzzaState(ClientContext &context) {
    return context.registered_state->GetOrCreate<TenzzaClientContextState>(TENZZA_STATE_KEY);
}

void RegisterTenzzaOptimizerHook(const Connection &connection) {
    auto &config = DBConfig::GetConfig(*connection.context);
#if defined(TENZZA_DUCKDB_HAS_EXTENSION_CALLBACK_MANAGER)
    ExtensionCallback::Register(config, make_shared_ptr<TenzzaConnectionCallback>());
#else
    config.extension_callbacks.push_back(make_uniq<TenzzaConnectionCallback>());
#endif
    auto connections = ConnectionManager::Get(*connection.context).GetConnectionList();
    for (size_t i = 0; i < connections.size(); ++i) {
        if (connections[i]) {
            (void)GetOrCreateTenzzaState(*connections[i]);
        }
    }
    OptimizerExtension extension;
    extension.pre_optimize_function = CapturePreOptimizedSemanticFilters;
    extension.optimize_function = CaptureOptimizedPlan;
#if defined(TENZZA_DUCKDB_HAS_EXTENSION_CALLBACK_MANAGER)
    OptimizerExtension::Register(config, std::move(extension));
#else
    config.optimizer_extensions.push_back(std::move(extension));
#endif
}

} // namespace tenzza
} // namespace duckdb
