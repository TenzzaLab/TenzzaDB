// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "common/telemetry_and_profile.hpp"
#include "tenzza_execution_mode.hpp"
#include "tenzza_primitives_api.h"
#include "tenzza_support.hpp"
#include "duckdb/common/enums/expression_type.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/main/client_context_state.hpp"
#include "duckdb/main/connection.hpp"
#include "duckdb/planner/expression.hpp"
#include <atomic>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace duckdb {
namespace tenzza {

struct ExecNode;
struct FragmentPlan;
class TzdbTableHandle;

struct TenzzaHookSnapshot {
    idx_t captured_plans = 0;
    idx_t native_query_executions = 0;
    idx_t cpu_fallback_executions = 0;
    idx_t native_physical_children = 0;
    string last_plan_json;
    string last_error;
    string requested_mode = "auto";
    string selected_engine = "none";
    string support_code = "NOT_EVALUATED";
    string support_message;
    idx_t native_scan_time_ns = 0;
    idx_t native_append_time_ns = 0;
    idx_t native_compute_time_ns = 0;
    string expression_fusion_policy = "auto";
    bool expression_fusion_selected = false;
    string kernel_tier = "none";
    string operator_family;
    string physical_variant;
};

struct TenzzaSchedulerStatsSnapshot {
    string active_scheduler = "none";
    string io_transport = "none";
    uint64_t gpu_queries_executed = 0;
    uint64_t cpu_queries_executed = 0;
    uint64_t gpu_fallback_to_cpu_count = 0;
    string last_fallback_reason;
    uint64_t waves_executed = 0;
    uint64_t subpages_read = 0;
    uint64_t subpages_skipped = 0;
    uint64_t coalesced_ios = 0;
    uint64_t ring_wait_us = 0;
    uint64_t spill_bytes = 0;
    uint64_t unspill_bytes = 0;
    uint64_t vram_pool_bytes = 0;
};

struct TenzzaSemanticFilterSignature {
    idx_t table_index = DConstants::INVALID_INDEX;
    idx_t physical_column_id = DConstants::INVALID_INDEX;
    LogicalType column_type;
    ExpressionType comparison = ExpressionType::INVALID;
    Value constant;
};

struct TenzzaSemanticFilterColumn {
    idx_t table_index = DConstants::INVALID_INDEX;
    idx_t physical_column_id = DConstants::INVALID_INDEX;
    LogicalType column_type;
};

struct TenzzaSemanticFilterCapture {
    bool complete = false;
    vector<TenzzaSemanticFilterSignature> signatures;
    vector<TenzzaSemanticFilterColumn> passthrough_columns;
    vector<TenzzaSemanticFilterColumn> direct_filter_columns;
    vector<unique_ptr<Expression>> passthrough_expressions;
    bool has_unresolved_ambiguity = false;
    bool incomplete_allows_exact_survival = true;
    bool pre_opt_all_tzdb_scans = false;
    std::shared_ptr<TzdbTableHandle> pre_opt_tzdb_handle;
};

struct TenzzaOptimizerEpoch {
    idx_t query = 0;
    idx_t optimizer = 0;

    bool IsValid() const {
        return query != 0 && optimizer != 0;
    }

    bool operator==(const TenzzaOptimizerEpoch &other) const {
        return query == other.query && optimizer == other.optimizer;
    }

    bool operator!=(const TenzzaOptimizerEpoch &other) const {
        return !(*this == other);
    }
};

// Value-only proof: validating owner A never validates owner B in the same
// query, and no borrowed statement/physical address survives a callback.
struct TenzzaPreparedPolicyProof {
    TenzzaPreparedPolicyProof(uint64_t query_p = 0, uint64_t owner_p = 0, uint64_t epoch_p = 0)
        : query(query_p), owner(owner_p), epoch(epoch_p) {}
    bool Matches(uint64_t query_p, uint64_t owner_p, uint64_t epoch_p) const {
        return query_p != 0 && owner_p != 0 && query == query_p && owner == owner_p && epoch == epoch_p;
    }
    uint64_t query;
    uint64_t owner;
    uint64_t epoch;
};

// Connection-local per-query storage telemetry state owned by TenzzaClientContextState.
// Eliminates global static counter races under concurrent multi-connection execution.
struct TenzzaStorageStatsState {
    std::atomic<int64_t> rg_pruned;
    std::atomic<int64_t> rg_loaded;
    std::atomic<int64_t> compressed_segs_loaded;
    std::atomic<int64_t> rg_scan_fallback_count;
    mutable std::mutex text_mu;
    std::string col_layout;
    std::string storage_backend;
    std::string io_transport;

    TenzzaStorageStatsState()
        : rg_pruned(0),
          rg_loaded(0),
          compressed_segs_loaded(0),
          rg_scan_fallback_count(0),
          storage_backend("duckdb"),
          io_transport("pread") {}

    void ResetPerQuery() {
        rg_pruned.store(0, std::memory_order_relaxed);
        rg_loaded.store(0, std::memory_order_relaxed);
        compressed_segs_loaded.store(0, std::memory_order_relaxed);
        rg_scan_fallback_count.store(0, std::memory_order_relaxed);
        std::lock_guard<std::mutex> lk(text_mu);
        col_layout.clear();
    }
};

// Thread-local active storage stats context pointer bound at query execution entry and
// propagated into parallel loader worker threads so 0-context call sites run race-free.
inline TenzzaStorageStatsState *&ActiveStorageStatsStateSlot() {
    static thread_local TenzzaStorageStatsState *slot = nullptr;
    return slot;
}

inline TenzzaStorageStatsState *CurrentStorageStatsState() {
    return ActiveStorageStatsStateSlot();
}

class ScopedStorageStatsContext {
public:
    explicit ScopedStorageStatsContext(TenzzaStorageStatsState *state)
        : prev_(ActiveStorageStatsStateSlot()) {
        ActiveStorageStatsStateSlot() = state;
    }
    ~ScopedStorageStatsContext() { ActiveStorageStatsStateSlot() = prev_; }
    ScopedStorageStatsContext(const ScopedStorageStatsContext &) = delete;
    ScopedStorageStatsContext &operator=(const ScopedStorageStatsContext &) = delete;

private:
    TenzzaStorageStatsState *prev_;
};

class TenzzaClientContextState : public ClientContextState {
public:
    ~TenzzaClientContextState() override;
    void QueryBegin(ClientContext &context) override;
    void QueryEnd(ClientContext &context, optional_ptr<ErrorData> error) override;
    bool CanRequestRebind() override;
    RebindQueryInfo OnPlanningError(ClientContext &context, SQLStatement &statement,
                                    ErrorData &error) override;
    RebindQueryInfo OnFinalizePrepare(ClientContext &context, PreparedStatementData &prepared_statement,
                                      PreparedStatementMode mode) override;
    RebindQueryInfo OnRebindPreparedStatement(ClientContext &context, BindPreparedStatementCallbackInfo &info,
                                              RebindQueryInfo current_rebind) override;
    RebindQueryInfo OnExecutePrepared(ClientContext &context, PreparedStatementCallbackInfo &info,
                                      RebindQueryInfo current_rebind) override;

    void CapturePlan(const LogicalOperator &plan);
    void UpdateLastPlanJsonExecAttribution(const ExecNode &exec_root);
    void RecordCpuFallbackExecution();
    void RecordNativeError(string error);
    void ClearLastError();
    void RecordTzdbCpuExecution(const string &operator_family_p,
                                const string &forced_variant_p = string());
    void RecordExecutionPath(string kernel_tier, string operator_family);
    void RecordFragmentExecution(string kernel_tier, string operator_family,
                                 string physical_variant, string host_work);
    void RecordForcedVariantFailure(TenzzaExecutionMode requested_mode, string detail,
                                    bool strict_required);
    void RecordPhysicalVariant(string physical_variant_p) {
        lock_guard<mutex> guard(state_lock);
        state.physical_variant = std::move(physical_variant_p);
    }
    void RecordNativeProfile(idx_t scan_time_ns, idx_t append_time_ns,
                             idx_t compute_time_ns);
    void RecordFusionDecision(TenzzaFusionPolicy policy, bool selected);
    void RecordSupportDecision(TenzzaExecutionMode requested_mode, string selected_engine,
                               const TenzzaSupportDecision &decision, idx_t native_physical_children);
    TenzzaOptimizerEpoch BeginOptimizerPlanning();
    void AbandonOptimizerPlanning(const TenzzaOptimizerEpoch &epoch);
    bool CaptureSemanticFilters(const TenzzaOptimizerEpoch &epoch,
                                TenzzaSemanticFilterCapture capture);
    bool TakeSemanticFiltersForPost(TenzzaOptimizerEpoch &epoch,
                                    TenzzaSemanticFilterCapture &capture);
    bool CapturePlanDecision(const TenzzaOptimizerEpoch &epoch,
                             TenzzaSupportDecision decision,
                             bool reject_duckdb_fallback = false);
    TenzzaSupportDecision TakePlanDecision(bool &reject_duckdb_fallback,
                                           bool &epoch_matched);
    void InvalidateOptimizerPlanning();
    void CaptureLazyPrepareDeferred(const TenzzaOptimizerEpoch &epoch);
    bool TakeLazyPrepareDeferred();
    void MarkLazyPrepareDeferred(const void *prepared_key);
    void UnmarkLazyPrepareDeferred(const void *prepared_key);
    bool IsLazyDeferredPrepare(const void *prepared_key);
    void BeginInternalPlanning();
    void EndInternalPlanning();
    bool IsInternalPlanningActive();
    void SetCallerTier1Base(bool tier1_base) {
        caller_tier1_base_.store(tier1_base, std::memory_order_release);
    }
    bool IsCallerTier1BaseActive() const {
        return caller_tier1_base_.load(std::memory_order_acquire);
    }
    void RecordPlanningTelemetry(const FragmentPlan *plan_key, const PlanningTelemetry &telemetry);
    bool TryGetPlanningTelemetry(const FragmentPlan *plan_key, PlanningTelemetry &out);
    void AppendRuntimeAqeTelemetry(const std::vector<AqeTriggerRecord> &triggers,
                                   const std::string &host_fallback_reason);
    void GetLastRuntimeAqeTelemetry(std::vector<AqeTriggerRecord> &triggers_out,
                                    std::vector<std::string> &fallback_reasons_out);
    void RecordCompiledPolicy(ExecutionTier tier, std::string disabled_rules);
    bool TryGetCompiledPolicy(ExecutionTier &tier_out, std::string &disabled_rules_out);
    shared_ptr<TenzzaStorageStatsState> GetOrCreateStorageStatsState() {
        lock_guard<mutex> guard(state_lock);
        if (!storage_stats_state) {
            storage_stats_state =
                shared_ptr<TenzzaStorageStatsState>(new TenzzaStorageStatsState());
        }
        return storage_stats_state;
    }
    void SetLastProfile(string json_p, string text_p) {
        lock_guard<mutex> guard(state_lock);
        last_profile_json = std::move(json_p);
        last_profile_text = std::move(text_p);
    }
    void GetLastProfile(string &json_out, string &text_out) {
        lock_guard<mutex> guard(state_lock);
        json_out = last_profile_json;
        text_out = last_profile_text;
    }
    TenzzaHookSnapshot Snapshot();
    void RecordSchedulerCpuExecution(const std::string &fallback_reason_opt = std::string());
    void RecordSchedulerGpuExecution(const TenzzaGpuSchedulerStats &stats);
    void RecordSchedulerNoneExecution();
    void RecordSchedulerGpuFallbackToCpu(const std::string &reason);
    TenzzaSchedulerStatsSnapshot SchedulerSnapshot();

private:
    RebindQueryInfo GuardPreparedPolicy(ClientContext &context, PreparedStatementData &prepared,
                                        RebindQueryInfo current_rebind);
    void RecordPreparedDuckDbFallback();
    void RecordDuckDbFallbackSchedulerIfUnrecorded(ClientContext &context);
    void InvalidateOptimizerPlanningLocked();
    bool IsActiveOptimizerEpochLocked(const TenzzaOptimizerEpoch &epoch) const;

    mutex state_lock;
    TenzzaHookSnapshot state;
    TenzzaSchedulerStatsSnapshot scheduler_state;
    idx_t last_scheduler_recorded_query_epoch = 0;
    idx_t query_epoch_sequence = 0;
    idx_t optimizer_epoch_sequence = 0;
    idx_t current_query_epoch = 0;
    uint64_t prepared_policy_epoch = 1;
    TenzzaPreparedPolicyProof prepared_policy_proof;
    TenzzaOptimizerEpoch active_optimizer_epoch;
    TenzzaOptimizerEpoch pending_semantic_filters_epoch;
    TenzzaOptimizerEpoch pending_plan_decision_epoch;
    bool optimizer_epoch_armed = false;
    bool optimizer_post_completed = false;
    TenzzaOptimizerEpoch pending_lazy_prepare_epoch;
    bool pending_lazy_prepare_deferred_ = false;
    std::unordered_set<const void *> lazy_deferred_prepares_;
    uint64_t last_plan_fingerprint = 0;
    bool plan_json_fingerprint_valid = false;
    string last_logical_plan_json;
    TenzzaSupportDecision pending_plan_decision;
    bool pending_reject_duckdb_fallback = false;
    TenzzaSemanticFilterCapture pending_semantic_filters;
    idx_t internal_planning_depth = 0;
    std::atomic<bool> caller_tier1_base_{false};
    bool has_compiled_policy_ = false;
    ExecutionTier compiled_execution_tier_ = ExecutionTier::Tier2Spec;
    std::string compiled_disabled_rules_;
    std::vector<std::pair<const FragmentPlan *, PlanningTelemetry>> plan_telemetry_ring_;
    PlanningTelemetry last_planning_telemetry_;
    bool has_last_planning_telemetry_ = false;
    std::vector<AqeTriggerRecord> last_runtime_aqe_triggers_;
    std::vector<std::string> last_runtime_fallback_reasons_;
    shared_ptr<TenzzaStorageStatsState> storage_stats_state;
    string last_profile_json;
    string last_profile_text;
};

class TenzzaInternalPlanningGuard {
public:
    explicit TenzzaInternalPlanningGuard(shared_ptr<TenzzaClientContextState> state);
    ~TenzzaInternalPlanningGuard();
    TenzzaInternalPlanningGuard(const TenzzaInternalPlanningGuard &) = delete;
    TenzzaInternalPlanningGuard &operator=(const TenzzaInternalPlanningGuard &) = delete;

private:
    shared_ptr<TenzzaClientContextState> state;
};

shared_ptr<TenzzaClientContextState> GetOrCreateTenzzaState(ClientContext &context);
void RegisterTenzzaOptimizerHook(const Connection &connection);
void RegisterTenzzaStatusFunction(const Connection &connection);
void RegisterTenzzaSchedulerStatsFunction(const Connection &connection);

} // namespace tenzza
} // namespace duckdb
