#pragma once

#include "tqex_execution_mode.hpp"
#include "tqex/native_plan.hpp"
#include "tqex_support.hpp"
#include "duckdb/common/enums/expression_type.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/main/client_context_state.hpp"
#include "duckdb/main/connection.hpp"
#include "duckdb/planner/expression.hpp"
#include <atomic>
#include <mutex>
#include <string>

namespace duckdb {
namespace tqex {

class ResidentCacheLedger;
class ResidentColumnPageRegistry;
class ResidentVarcharDictionaryRegistry;
enum class ResidentColumnPagePolicy : uint8_t;
enum class ResidentVarcharDictionaryPolicy : uint8_t;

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
    idx_t stage_scan_cache_bytes = 0;
    bool stage_scan_cache_hit = false;
    idx_t joined_result_cache_bytes = 0;
    bool joined_result_cache_hit = false;
    idx_t aggregate_batch_cache_bytes = 0;
    bool aggregate_batch_cache_hit = false;
    string cuda_graph_policy = "auto";
    bool cuda_graph_eligible = false;
    bool cuda_graph_captured = false;
    bool cuda_graph_hit = false;
    idx_t cuda_graph_replay_count = 0;
    string cuda_graph_reason = "DISABLED";
    bool lex_dictionary_cache_hit = false;
    string lex_dictionary_cache_reason = "DISABLED";
    idx_t lex_dictionary_cache_hits = 0;
    idx_t lex_dictionary_cache_misses = 0;
    idx_t lex_dictionary_cache_builds = 0;
    idx_t lex_dictionary_cache_admission_rejections = 0;
    idx_t lex_dictionary_cache_evictions = 0;
    idx_t lex_dictionary_cache_resident_bytes = 0;
    idx_t lex_dictionary_cache_query_bytes = 0;
    idx_t lex_dictionary_cache_peak_bytes = 0;
    idx_t lex_dictionary_cache_requested_peak_bytes = 0;
    idx_t lex_dictionary_cache_available_bytes = 0;
    idx_t lex_dictionary_cache_reserved_headroom_bytes = 0;
    idx_t lex_dictionary_cache_columns_requested = 0;
    idx_t lex_dictionary_cache_columns_hit = 0;
    string lex_dictionary_cache_policy = "off";
    bool column_page_cache_hit = false;
    string column_page_cache_reason = "DISABLED";
    idx_t column_page_cache_hits = 0;
    idx_t column_page_cache_misses = 0;
    idx_t column_page_cache_builds = 0;
    idx_t column_page_cache_admission_rejections = 0;
    idx_t column_page_cache_evictions = 0;
    idx_t column_page_cache_resident_bytes = 0;
    idx_t column_page_cache_query_bytes = 0;
    idx_t column_page_cache_peak_bytes = 0;
    idx_t column_page_cache_requested_peak_bytes = 0;
    idx_t column_page_cache_available_bytes = 0;
    idx_t column_page_cache_reserved_headroom_bytes = 0;
    idx_t column_page_cache_pages_requested = 0;
    idx_t column_page_cache_pages_hit = 0;
    idx_t column_page_cache_pages_built = 0;
    idx_t column_page_cache_columns_requested = 0;
    idx_t column_page_cache_columns_hit = 0;
    string column_page_cache_policy = "gpu";
    string kernel_tier = "none";
    string operator_family;
    string physical_variant;
};

struct TqexSemanticFilterSignature {
    idx_t table_index = DConstants::INVALID_INDEX;
    idx_t physical_column_id = DConstants::INVALID_INDEX;
    LogicalType column_type;
    ExpressionType comparison = ExpressionType::INVALID;
    Value constant;
};

struct TqexSemanticFilterColumn {
    idx_t table_index = DConstants::INVALID_INDEX;
    idx_t physical_column_id = DConstants::INVALID_INDEX;
    LogicalType column_type;
};

struct TqexSemanticFilterCapture {
    bool complete = false;
    vector<TqexSemanticFilterSignature> signatures;
    vector<TqexSemanticFilterColumn> passthrough_columns;
    vector<TqexSemanticFilterColumn> direct_filter_columns;
    vector<unique_ptr<Expression>> passthrough_expressions;
    bool has_unresolved_ambiguity = false;
    bool incomplete_allows_exact_survival = true;
};

struct TqexOptimizerEpoch {
    idx_t query = 0;
    idx_t optimizer = 0;

    bool IsValid() const {
        return query != 0 && optimizer != 0;
    }

    bool operator==(const TqexOptimizerEpoch &other) const {
        return query == other.query && optimizer == other.optimizer;
    }

    bool operator!=(const TqexOptimizerEpoch &other) const {
        return !(*this == other);
    }
};

// Value-only proof: validating owner A never validates owner B in the same
// query, and no borrowed statement/physical address survives a callback.
struct TqexPreparedPolicyProof {
    TqexPreparedPolicyProof(uint64_t query_p = 0, uint64_t owner_p = 0, uint64_t epoch_p = 0)
        : query(query_p), owner(owner_p), epoch(epoch_p) {}
    bool Matches(uint64_t query_p, uint64_t owner_p, uint64_t epoch_p) const {
        return query_p != 0 && owner_p != 0 && query == query_p && owner == owner_p && epoch == epoch_p;
    }
    uint64_t query;
    uint64_t owner;
    uint64_t epoch;
};

// Connection-local per-query storage telemetry state owned by TqexClientContextState.
// Eliminates global static counter races under concurrent multi-connection execution.
struct TqexStorageStatsState {
    std::atomic<int64_t> rg_pruned;
    std::atomic<int64_t> rg_loaded;
    std::atomic<int64_t> compressed_segs_loaded;
    std::atomic<int64_t> rg_scan_fallback_count;
    mutable std::mutex text_mu;
    std::string col_layout;
    std::string storage_backend;
    std::string io_transport;

    TqexStorageStatsState()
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
// propagated into parallel loader worker threads so legacy 0-context call sites run race-free.
inline TqexStorageStatsState *&ActiveStorageStatsStateSlot() {
    static thread_local TqexStorageStatsState *slot = nullptr;
    return slot;
}

inline TqexStorageStatsState *CurrentStorageStatsState() {
    return ActiveStorageStatsStateSlot();
}

class ScopedStorageStatsContext {
public:
    explicit ScopedStorageStatsContext(TqexStorageStatsState *state)
        : prev_(ActiveStorageStatsStateSlot()) {
        ActiveStorageStatsStateSlot() = state;
    }
    ~ScopedStorageStatsContext() { ActiveStorageStatsStateSlot() = prev_; }
    ScopedStorageStatsContext(const ScopedStorageStatsContext &) = delete;
    ScopedStorageStatsContext &operator=(const ScopedStorageStatsContext &) = delete;

private:
    TqexStorageStatsState *prev_;
};

class TqexClientContextState : public ClientContextState {
public:
    ~TqexClientContextState() override;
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
    void RecordFinalizedPlan();
    void RecordPhysicalHandoff();
    void RecordCpuFallbackExecution();
    void RecordNativeError(string error);
    void RecordNativeQueryPlan();
    void RecordNativeQueryExecution(NativePlanKind plan_kind);
    void RecordExecutionPath(string kernel_tier, string operator_family);
    void RecordTcrFragmentExecution(string kernel_tier, string operator_family,
                                    string physical_variant, string host_work);
    void RecordForcedVariantFailure(TqexExecutionMode requested_mode, string detail,
                                    bool strict_required);
    void RecordPhysicalVariant(string physical_variant_p) {
        lock_guard<mutex> guard(state_lock);
        state.physical_variant = std::move(physical_variant_p);
    }
    void RecordNativeProfile(idx_t scan_time_ns, idx_t append_time_ns,
                             idx_t compute_time_ns);
    void RecordFusionDecision(TqexFusionPolicy policy, bool selected);
    void RecordStageScanCache(bool hit, idx_t byte_size);
    void RecordJoinedResultCache(bool hit, idx_t byte_size);
    void RecordAggregateBatchCache(bool hit, idx_t byte_size);
    void RecordCudaGraph(TqexFusionPolicy policy, bool eligible,
                         bool captured, bool hit, idx_t replay_count,
                         string reason);
    void RecordResidentVarcharDictionaryPolicy(
        ResidentVarcharDictionaryPolicy policy);
    void RecordResidentColumnPagePolicy(ResidentColumnPagePolicy policy);
    void RecordSupportDecision(TqexExecutionMode requested_mode, string selected_engine,
                               const TqexSupportDecision &decision, idx_t native_physical_children);
    TqexOptimizerEpoch BeginOptimizerPlanning();
    void AbandonOptimizerPlanning(const TqexOptimizerEpoch &epoch);
    bool CaptureSemanticFilters(const TqexOptimizerEpoch &epoch,
                                TqexSemanticFilterCapture capture);
    bool TakeSemanticFiltersForPost(TqexOptimizerEpoch &epoch,
                                    TqexSemanticFilterCapture &capture);
    bool CaptureNativeCandidate(const TqexOptimizerEpoch &epoch,
                                NativePlanCandidate candidate,
                                bool reject_duckdb_fallback = false);
    NativePlanCandidate TakeNativeCandidate(bool &reject_duckdb_fallback,
                                            bool &epoch_matched);
    void InvalidateOptimizerPlanning();
    void MarkHookOptIn();
    bool IsHookOptedIn();
    void BeginInternalPlanning();
    void EndInternalPlanning();
    bool IsInternalPlanningActive();
    shared_ptr<ResidentCacheLedger> GetOrCreateResidentCacheLedger();
    shared_ptr<ResidentVarcharDictionaryRegistry>
    GetOrCreateResidentVarcharDictionaryRegistry();
    shared_ptr<ResidentColumnPageRegistry>
    GetOrCreateResidentColumnPageRegistry();
    shared_ptr<TqexStorageStatsState> GetOrCreateStorageStatsState() {
        lock_guard<mutex> guard(state_lock);
        if (!storage_stats_state) {
            storage_stats_state =
                shared_ptr<TqexStorageStatsState>(new TqexStorageStatsState());
        }
        return storage_stats_state;
    }
    TqexHookSnapshot Snapshot();

private:
    RebindQueryInfo GuardPreparedPolicy(ClientContext &context, PreparedStatementData &prepared,
                                         RebindQueryInfo current_rebind);
    void RecordPreparedDuckDbFallback();
    void InvalidateOptimizerPlanningLocked();
    bool IsActiveOptimizerEpochLocked(const TqexOptimizerEpoch &epoch) const;

    mutex state_lock;
    TqexHookSnapshot state;
    idx_t query_epoch_sequence = 0;
    idx_t optimizer_epoch_sequence = 0;
    idx_t current_query_epoch = 0;
    uint64_t prepared_policy_epoch = 1;
    TqexPreparedPolicyProof prepared_policy_proof;
    TqexOptimizerEpoch active_optimizer_epoch;
    TqexOptimizerEpoch pending_semantic_filters_epoch;
    TqexOptimizerEpoch pending_native_candidate_epoch;
    bool optimizer_epoch_armed = false;
    bool optimizer_post_completed = false;
    bool hook_opted_in = false;
    uint64_t last_plan_fingerprint = 0;
    bool plan_json_fingerprint_valid = false;
    NativePlanCandidate pending_native_candidate;
    bool pending_reject_duckdb_fallback = false;
    TqexSemanticFilterCapture pending_semantic_filters;
    idx_t internal_planning_depth = 0;
    shared_ptr<ResidentCacheLedger> resident_cache_ledger;
    shared_ptr<ResidentVarcharDictionaryRegistry>
        resident_varchar_dictionary_registry;
    shared_ptr<ResidentColumnPageRegistry> resident_column_page_registry;
    shared_ptr<TqexStorageStatsState> storage_stats_state;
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
