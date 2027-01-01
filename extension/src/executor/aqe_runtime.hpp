// SPDX-License-Identifier: Apache-2.0 AND LicenseRef-MITNAR-1.0
// Original code: Apache-2.0. Observation identity and scan AQE mode selection changes: MITNAR-1.0, TenzzaLab 2026.
// Per-query Adaptive Query Execution (AQE) runtime driver & optional `IAqeAdaptable` facet:
//   - Strictly measured runtime observations (live `MemoryArbitrator` headroom, measured
//     row/byte/group counts, measured bloom pass ratio, SMEM/hash/VRAM overflow signals)
//   - Zero static planner estimate reads (`SC-19b`); zero `Try*` route probes (`SC-19a`)
//   - Breaker-localized strategy adaptation strictly authorized by `AqeFallbackPolicy`
//   - Zero-include feedback into `RuntimeStatsCache` exclusively via `IRuntimeStatsSink *`
//   - RowGroup-aligned `AqeOverflowRetry` (halving down to 122,880 floor, max 6 retries)
// Strict -std=c++11; ZERO includes of optimizer/; ZERO global mutable statics.
#pragma once

#include "abi/gpu_morsel.hpp"
#include "common/error_and_cancel.hpp"
#include "common/telemetry_and_profile.hpp"
#include "abi/explain_analyze.hpp"
#include "plan/exec_ir.hpp"
#include "plan/pipeline_ir.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace duckdb {
namespace tenzza {

static const uint64_t kAqeRowGroupRows = 122880ULL;
static const uint32_t kAqeMaxOverflowRetries = 6u;

// Measured runtime observations captured at a Pipeline Breaker checkpoint.
struct AqeBreakerObservation {
    AqeBreakerMetrics base;
    bool is_measured_actual;
    uint64_t actual_ndv;
    double skew_ratio;
    double measured_bloom_pass_ratio;
    uint64_t live_free_vram_bytes;
    uint64_t table_hash;
    uint64_t committed_epoch;
    uint64_t stage_fingerprint;
    uint64_t current_morsel_rows;
    JoinStrategy current_join_strategy;
    AggStrategy current_agg_strategy;
    bool current_use_sip_bloom;
    bool current_swap_join_sides;

    // Optional explicit transition proposal validated fail-closed against `AqeFallbackPolicy`.
    bool has_proposed_join_strategy;
    JoinStrategy proposed_join_strategy;
    bool has_proposed_agg_strategy;
    AggStrategy proposed_agg_strategy;
    bool propose_side_swap;
    bool propose_runtime_sip_toggle;
    bool strict_invariant_check;

    AqeBreakerObservation()
        : base(), is_measured_actual(true), actual_ndv(0ULL), skew_ratio(1.0),
          measured_bloom_pass_ratio(0.0), live_free_vram_bytes(0ULL), table_hash(0ULL),
          committed_epoch(0ULL), stage_fingerprint(0ULL), current_morsel_rows(0ULL),
          current_join_strategy(JoinStrategy::HashJoinMaterialized),
          current_agg_strategy(AggStrategy::HashGroupedGlobal), current_use_sip_bloom(false),
          current_swap_join_sides(false), has_proposed_join_strategy(false),
          proposed_join_strategy(JoinStrategy::HashJoinMaterialized),
          has_proposed_agg_strategy(false), proposed_agg_strategy(AggStrategy::HashGroupedGlobal),
          propose_side_swap(false), propose_runtime_sip_toggle(false),
          strict_invariant_check(false) {}
};

// Full breaker adaptation outcome carrying `AqeRuntimeDecision`, authorized target
// strategies, and white-box `AqeTriggerRecord`s attributed to `[OWNER:AQE_RUNTIME]`.
struct AqeReplanOutcome {
    AqeRuntimeDecision decision;
    bool join_strategy_changed;
    JoinStrategy target_join_strategy;
    bool agg_strategy_changed;
    AggStrategy target_agg_strategy;
    bool toggle_runtime_sip;
    bool target_use_sip_bloom;
    bool authorization_rejected;
    std::vector<AqeTriggerRecord> triggers;

    AqeReplanOutcome()
        : decision(), join_strategy_changed(false),
          target_join_strategy(JoinStrategy::HashJoinMaterialized), agg_strategy_changed(false),
          target_agg_strategy(AggStrategy::HashGroupedGlobal), toggle_runtime_sip(false),
          target_use_sip_bloom(false), authorization_rejected(false) {}
};

// Optional 3-Facet AQE interface implemented only by memory/skew-sensitive breakers
// (HashAgg, HashJoin, Window, Sort/TopN, SetOp). Pure deterministic operators omit it.
class IAqeAdaptable {
public:
    virtual ~IAqeAdaptable() {}
    virtual PipelineBreakerKind AqeBreakerKind() const = 0;
    virtual bool ApplyAqeReplan(const AqeReplanOutcome &outcome) = 0;
};

// Measured-only per-operator AQE sizing & partitioning decisions.
struct AqeAggModeDecision {
    bool use_radix_partition;
    bool use_hash_partition_slices;
    uint32_t num_partitions;
    uint64_t estimated_scratch_bytes;

    AqeAggModeDecision()
        : use_radix_partition(false), use_hash_partition_slices(false),
          num_partitions(1u), estimated_scratch_bytes(0ULL) {}
};

struct AqeDistinctPartitionDecision {
    bool should_partition;
    uint32_t num_partitions;
    uint32_t skew_sub_partitions;
    uint64_t chunk_cap_rows;
    uint64_t merge_cap_bytes;

    AqeDistinctPartitionDecision()
        : should_partition(false), num_partitions(1u), skew_sub_partitions(8u),
          chunk_cap_rows(2097152ULL), merge_cap_bytes(256ULL << 20) {}
};

struct AqeMadModeDecision {
    bool use_weighted_chunked_mad;
    uint64_t chunk_rows;
    uint64_t max_distinct_pairs;

    AqeMadModeDecision()
        : use_weighted_chunked_mad(false), chunk_rows(2097152ULL), max_distinct_pairs(262144ULL) {}
};

struct AqePartitionModeDecision {
    bool use_partitioned;
    uint32_t num_partitions;
    uint64_t chunk_rows;

    AqePartitionModeDecision()
        : use_partitioned(false), num_partitions(1u), chunk_rows(2097152ULL) {}
};

// Measured-only scan morsel vs zero-copy resident-store passthrough vs compressed TZDB cold-load
// vs filtered compressed store scan AQE choice.
enum class AqeScanMorselChoice : uint8_t {
    WholeResident = 0,
    StreamingRowGroup = 1,
    WholeCompressedColdLoad = 2,
    WholeFilteredCompressedScan = 3,
};

struct AqeScanModeInput {
    bool streaming_requested;
    bool is_resident_store_source;
    bool is_tzdb_store_source;
    bool all_outputs_resident;
    bool has_cold_tzdb_columns;
    bool cold_upload_bytes_known;
    bool cold_upload_fits_vram;
    bool all_filtered_scan_cols_resident;
    bool has_cold_filtered_scan_tzdb_columns;
    bool filtered_eval_bytes_known;
    bool has_explicit_tight_budget;
    bool is_zero_row_tzdb_shell;
    bool native_resident_fast_path;
    uint64_t cold_upload_bytes;
    uint64_t filtered_eval_bytes;
    uint64_t explicit_morsel_rows;
    uint64_t observed_rows;
    uint64_t live_headroom_bytes;
    uint64_t native_morsel_rows;
    uint64_t fallback_morsel_rows;
    uint32_t native_num_streams;
    uint32_t stage_id;
    AqeFallbackPolicy policy;

    AqeScanModeInput()
        : streaming_requested(false),
          is_resident_store_source(false),
          is_tzdb_store_source(false),
          all_outputs_resident(false),
          has_cold_tzdb_columns(false),
          cold_upload_bytes_known(false),
          cold_upload_fits_vram(false),
          all_filtered_scan_cols_resident(false),
          has_cold_filtered_scan_tzdb_columns(false),
          filtered_eval_bytes_known(false),
          has_explicit_tight_budget(false),
          is_zero_row_tzdb_shell(false),
          native_resident_fast_path(false),
          cold_upload_bytes(0ULL),
          filtered_eval_bytes(0ULL),
          explicit_morsel_rows(0ULL),
          observed_rows(0ULL),
          live_headroom_bytes(0ULL),
          native_morsel_rows(0ULL),
          fallback_morsel_rows(0ULL),
          native_num_streams(2u),
          stage_id(0u),
          policy() {}
};

struct AqeScanModeDecision {
    AqeScanMorselChoice mode;
    uint64_t morsel_rows;
    uint32_t num_streams;
    bool aqe_switched_to_resident_passthrough;
    bool aqe_switched_to_compressed_cold_load;
    bool aqe_switched_to_filtered_compressed_scan;
    bool filtered_scan_cold_load_authorized;
    bool has_trigger;
    AqeTriggerRecord trigger;

    AqeScanModeDecision()
        : mode(AqeScanMorselChoice::WholeResident),
          morsel_rows(0ULL),
          num_streams(2u),
          aqe_switched_to_resident_passthrough(false),
          aqe_switched_to_compressed_cold_load(false),
          aqe_switched_to_filtered_compressed_scan(false),
          filtered_scan_cold_load_authorized(false),
          has_trigger(false),
          trigger() {}
};

// Classification for single-shot store scan decline handling (zero unauthorized downgrades).
enum class AqeScanDeclineReason : uint8_t {
    None = 0,
    StaticPlanViolation = 1,
    LiveStoreRejectedBeforeRows = 2,
    FailedAfterScanStarted = 3,
};

struct AqeScanDeclineInput {
    AqeScanMorselChoice attempted_mode;
    AqeScanDeclineReason decline_reason;
    bool switched_from_streaming;
    bool rows_already_emitted;
    bool scan_already_started;
    uint64_t observed_rows;
    uint64_t live_headroom_bytes;
    uint64_t fallback_morsel_rows;
    uint32_t stage_id;
    AqeFallbackPolicy policy;
    std::string detail;

    AqeScanDeclineInput()
        : attempted_mode(AqeScanMorselChoice::WholeResident),
          decline_reason(AqeScanDeclineReason::None),
          switched_from_streaming(false),
          rows_already_emitted(false),
          scan_already_started(false),
          observed_rows(0ULL),
          live_headroom_bytes(0ULL),
          fallback_morsel_rows(0ULL),
          stage_id(0u),
          policy() {}
};

struct AqeScanDeclineDecision {
    AqeScanMorselChoice authorized_mode;
    uint64_t morsel_rows;
    bool has_trigger;
    AqeTriggerRecord trigger;

    AqeScanDeclineDecision()
        : authorized_mode(AqeScanMorselChoice::StreamingRowGroup),
          morsel_rows(0ULL),
          has_trigger(false),
          trigger() {}
};

// Measured-only dual-scheduler selection (Spec v3 §2.1.1 3-way `auto` precedence).
enum class ActiveSchedulerKind : uint8_t { CpuScheduler = 0, GpuScheduler = 1 };

struct AqeSchedulerSelectInput {
    TenzzaSchedulerPolicy policy = TenzzaSchedulerPolicy::AUTO;
    GpuSchedulerRouteKind static_route = GpuSchedulerRouteKind::CpuOnly;
    bool supports_spill = false, gpu_scheduler_available = false, has_forced_variant = false;
    bool is_tzdb_source = false, all_cols_resident_in_store = false, has_explicit_tight_budget = false;
    uint64_t cold_col_bytes = 0ULL, live_store_headroom_bytes = 0ULL;
    uint64_t live_effective_budget_bytes = 0ULL, measured_input_rows = 0ULL;
    uint32_t stage_id = 0u;
    std::string static_ineligible_reason;
};

struct AqeSchedulerSelectDecision {
    ActiveSchedulerKind active = ActiveSchedulerKind::CpuScheduler;
    GpuSchedulerRouteKind effective_route = GpuSchedulerRouteKind::CpuOnly;
    bool is_gpu_policy_fallback = false, has_trigger = false;
    std::string reason;
    AqeTriggerRecord trigger;
};

// Configuration & result for RowGroup-aligned VRAM overflow retry.
struct AqeOverflowRetryConfig {
    uint32_t stage_id;
    DeviceId device_id;
    uint64_t initial_morsel_rows;
    uint64_t min_morsel_rows;
    uint32_t max_retries;
    uint64_t effective_budget_bytes;
    bool is_indivisible_breaker;
    std::string stage_label;

    AqeOverflowRetryConfig()
        : stage_id(0u), device_id(kDefaultDeviceId),
          initial_morsel_rows(kAqeRowGroupRows * 16ULL), min_morsel_rows(kAqeRowGroupRows),
          max_retries(kAqeMaxOverflowRetries), effective_budget_bytes(0ULL),
          is_indivisible_breaker(false) {}
};

struct AqeOverflowRetryResult {
    bool succeeded;
    uint32_t attempts;
    uint64_t final_morsel_rows;
    uint64_t last_required_bytes;

    AqeOverflowRetryResult()
        : succeeded(false), attempts(0u), final_morsel_rows(0ULL), last_required_bytes(0ULL) {}
};

// Strictly per-query AQE runtime coordinator (zero global mutable state).
class AqeRuntimeDriver {
public:
    explicit AqeRuntimeDriver(IRuntimeStatsSink *stats_feedback_sink = nullptr,
                              GpuProfileCollector *profile_opt = nullptr,
                              ExecutionTier execution_tier = ExecutionTier::Tier2Spec);

    bool HasStatsFeedbackSink() const { return stats_feedback_sink_ != nullptr; }

    // Fail-closed policy & execution-tier authorization predicates.
    static bool IsJoinStrategyAuthorized(const AqeFallbackPolicy &policy, JoinStrategy target);
    static bool IsAggStrategyAuthorized(const AqeFallbackPolicy &policy, AggStrategy target);
    static bool IsAuthorizedTransition(const AqeFallbackPolicy &policy,
                                       const AqeBreakerObservation &obs,
                                       const AqeReplanOutcome &proposed,
                                       std::string &violation_out,
                                       ExecutionTier tier = ExecutionTier::Tier2Spec);

    // RowGroup-aligned morsel halving helper (122,880 multiple down to `min_rows` floor).
    static uint64_t HalveMorselRowsAligned(uint64_t current_rows,
                                           uint64_t min_rows = kAqeRowGroupRows);

    // Measured-only operator AQE selectors (live rows + live `MemoryArbitrator` headroom only).
    static AqeAggModeDecision SelectAqeAggMode(
        uint64_t observed_rows, uint64_t bytes_per_group, uint64_t live_headroom_bytes,
        bool allow_hash_partition_slices, uint64_t slice_scratch_bytes = 0ULL,
        uint32_t stage_id = 0u, GpuProfileCollector *profile_opt = nullptr,
        const char *from_label = "HashGroupedGlobal", const char *to_label = "PartitionedExtAgg");

    static AqeDistinctPartitionDecision SelectAqeDistinctPartitions(
        uint64_t observed_rows, uint64_t scratch_bytes, uint64_t live_headroom_bytes,
        bool is_tier1, bool has_varchar_xform, bool is_topn_over_agg,
        uint32_t stage_id = 0u, GpuProfileCollector *profile_opt = nullptr,
        const char *from_label = "HashGroupedGlobal", const char *to_label = "PartitionedDistinct");

    static AqeMadModeDecision SelectAqeMadMode(
        uint64_t observed_rows, uint64_t scratch_bytes, uint64_t live_headroom_bytes,
        uint32_t num_keys, bool has_filter_bitmask, bool has_varchar_xform,
        uint32_t stage_id = 0u, GpuProfileCollector *profile_opt = nullptr);

    static AqePartitionModeDecision SelectAqeWindowMode(
        uint64_t observed_rows, uint64_t scratch_bytes, uint64_t live_headroom_bytes,
        uint64_t harness_bytes, bool planner_partitioned, bool retry_sort, bool mapped_spill,
        uint32_t stage_id = 0u, GpuProfileCollector *profile_opt = nullptr,
        const char *from_label = "GeneralPartitioned", const char *to_label = "ScratchPartitioned");

    static AqePartitionModeDecision SelectAqeSetOpMode(
        uint64_t total_rows, uint64_t scratch_bytes, uint64_t live_headroom_bytes,
        uint32_t stage_id = 0u, GpuProfileCollector *profile_opt = nullptr);

    static AqePartitionModeDecision SelectAqeSortTopKMode(
        uint64_t observed_rows, uint64_t limit_plus_offset, uint64_t scratch_bytes,
        uint64_t live_headroom_bytes, bool has_limit, bool has_varchar_col,
        uint32_t stage_id = 0u, GpuProfileCollector *profile_opt = nullptr);

    static AqeScanModeDecision SelectAqeScanMode(
        const AqeScanModeInput &input,
        GpuProfileCollector *profile_opt = nullptr,
        AqeRuntimeDriver *driver_opt = nullptr);

    static void RecordScanTrigger(
        const AqeTriggerRecord &rec,
        GpuProfileCollector *profile_opt = nullptr,
        AqeRuntimeDriver *driver_opt = nullptr);

    static AqeScanDeclineDecision AuthorizeScanSingleShotDecline(
        const AqeScanDeclineInput &input,
        GpuProfileCollector *profile_opt = nullptr,
        AqeRuntimeDriver *driver_opt = nullptr);

    static AqeSchedulerSelectDecision SelectActiveScheduler(
        const AqeSchedulerSelectInput &input,
        GpuProfileCollector *profile_opt = nullptr,
        AqeRuntimeDriver *driver_opt = nullptr);

    static void HandleJoinSkewVramBudgetExceeded(
        uint64_t observed_rows, uint64_t required_bytes, uint64_t live_headroom_bytes,
        uint32_t observed_max_chain, uint32_t stage_id = 0u,
        GpuProfileCollector *profile_opt = nullptr,
        AqeRuntimeDriver *driver_opt = nullptr);

    // Evaluates breaker-localized AQE adaptation, feeds measured metrics to
    // `stats_feedback_sink`, enforces `policy` + `execution_tier` fail-closed, and records triggers.
    bool EvaluateBreakerReplan(const PipelineBreaker &breaker,
                               const AqeFallbackPolicy &policy,
                               const AqeBreakerObservation &actual,
                               AqeReplanOutcome &outcome_out);

    // Convenience overload matching `plan/pipeline_ir.hpp` types directly.
    bool EvaluateBreakerReplan(const PipelineBreaker &breaker,
                               const ExecNode *breaker_node_opt,
                               const AqeBreakerMetrics &actual,
                               AqeRuntimeDecision &decision_out,
                               bool is_measured_actual = true);

    // Executes `attempt_fn(morsel_rows, attempt)` with RowGroup-aligned morsel halving on
    // VRAM budget overflow, calling `cleanup_temp_bufs_fn()` before each retry or unwind.
    AqeOverflowRetryResult ExecuteWithOverflowRetry(
        const AqeOverflowRetryConfig &cfg,
        const std::function<void(uint64_t morsel_rows, uint32_t attempt)> &attempt_fn,
        const std::function<void()> &cleanup_temp_bufs_fn);

    const std::vector<AqeTriggerRecord> &RecordedTriggers() const { return triggers_; }

private:
    void RecordTrigger(const AqeTriggerRecord &rec);
    void EmitStatsFeedback(const AqeBreakerObservation &actual);

    IRuntimeStatsSink *stats_feedback_sink_;
    GpuProfileCollector *profile_opt_;
    ExecutionTier execution_tier_;
    std::vector<AqeTriggerRecord> triggers_;
};

} // namespace tenzza
} // namespace duckdb
