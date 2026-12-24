// SPDX-License-Identifier: Apache-2.0
// Per-query Adaptive Query Execution (AQE) runtime driver:
//   - Breaker-localized strategy adaptation strictly authorized by `AqeFallbackPolicy`
//   - Zero-include feedback into `RuntimeStatsCache` exclusively via `IRuntimeStatsSink *`
//     (strictly gated on real measured execution metrics)
//   - RowGroup-aligned `AqeOverflowRetry` (halving down to 122,880 floor, max 6 retries)
//   - Fail-fast 0-leak `GpuVramBudgetExceeded` (reused from `common/error_and_cancel.hpp`)
// Strict -std=c++11; ZERO includes of optimizer/; ZERO global mutable statics.
#pragma once

#include "common/error_and_cancel.hpp"
#include "common/telemetry_and_profile.hpp"
#include "executor/explain_analyze.hpp"
#include "executor/gpu_morsel.hpp"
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

// Rich runtime metrics captured at a Pipeline Breaker checkpoint.
struct AqeBreakerObservation {
    AqeBreakerMetrics base;
    bool is_measured_actual;
    uint64_t actual_ndv;
    double skew_ratio;
    double bloom_selectivity;
    uint64_t live_free_vram_bytes;
    uint64_t table_hash;
    uint64_t committed_epoch;
    uint64_t stage_fingerprint;
    uint64_t estimated_ndv;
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
        : base(),
          is_measured_actual(true),
          actual_ndv(0ULL),
          skew_ratio(1.0),
          bloom_selectivity(0.0),
          live_free_vram_bytes(0ULL),
          table_hash(0ULL),
          committed_epoch(0ULL),
          stage_fingerprint(0ULL),
          estimated_ndv(0ULL),
          current_morsel_rows(0ULL),
          current_join_strategy(JoinStrategy::HashJoinMaterialized),
          current_agg_strategy(AggStrategy::HashGroupedGlobal),
          current_use_sip_bloom(false),
          current_swap_join_sides(false),
          has_proposed_join_strategy(false),
          proposed_join_strategy(JoinStrategy::HashJoinMaterialized),
          has_proposed_agg_strategy(false),
          proposed_agg_strategy(AggStrategy::HashGroupedGlobal),
          propose_side_swap(false),
          propose_runtime_sip_toggle(false),
          strict_invariant_check(false) {}
};

// Full breaker adaptation outcome carrying `plan/pipeline_ir.hpp::AqeRuntimeDecision`
// plus authorized target strategies and white-box `AqeTriggerRecord`s.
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
        : decision(),
          join_strategy_changed(false),
          target_join_strategy(JoinStrategy::HashJoinMaterialized),
          agg_strategy_changed(false),
          target_agg_strategy(AggStrategy::HashGroupedGlobal),
          toggle_runtime_sip(false),
          target_use_sip_bloom(false),
          authorization_rejected(false) {}
};

// Configuration for RowGroup-aligned VRAM overflow retry.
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
        : stage_id(0u),
          device_id(kDefaultDeviceId),
          initial_morsel_rows(kAqeRowGroupRows * 16ULL),
          min_morsel_rows(kAqeRowGroupRows),
          max_retries(kAqeMaxOverflowRetries),
          effective_budget_bytes(0ULL),
          is_indivisible_breaker(false) {}
};

struct AqeOverflowRetryResult {
    bool succeeded;
    uint32_t attempts;
    uint64_t final_morsel_rows;
    uint64_t last_required_bytes;

    AqeOverflowRetryResult()
        : succeeded(false),
          attempts(0u),
          final_morsel_rows(0ULL),
          last_required_bytes(0ULL) {}
};

// Strictly per-query AQE runtime coordinator (zero global mutable state).
class AqeRuntimeDriver {
public:
    explicit AqeRuntimeDriver(IRuntimeStatsSink *stats_feedback_sink = nullptr,
                              GpuProfileCollector *profile_opt = nullptr,
                              ExecutionTier execution_tier = ExecutionTier::Tier2Spec);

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

    // Evaluates breaker-localized AQE adaptation, feeds measured metrics to
    // `stats_feedback_sink`, enforces `policy` + `execution_tier` fail-closed, and records triggers.
    bool EvaluateBreakerReplan(const PipelineBreaker &breaker,
                               const AqeFallbackPolicy &policy,
                               const AqeBreakerObservation &actual,
                               AqeReplanOutcome &outcome_out);

    // Convenience overload matching `plan/pipeline_ir.hpp` types directly.
    // Set `is_measured_actual = false` for unmeasured placeholder stages so
    // `RuntimeStatsCache` is never polluted with fabricated estimates.
    bool EvaluateBreakerReplan(const PipelineBreaker &breaker,
                               const ExecNode *breaker_node_opt,
                               const AqeBreakerMetrics &actual,
                               AqeRuntimeDecision &decision_out,
                               bool is_measured_actual = true);

    // Produces a `plan/pipeline_ir.hpp::AqeReplanHook` bound to this per-query driver.
    AqeReplanHook MakeReplanHook(const PipelineBreaker &breaker,
                                 const ExecNode *breaker_node_opt);

    // Executes `attempt_fn(morsel_rows, attempt)` with RowGroup-aligned morsel halving on
    // VRAM budget overflow, calling `cleanup_temp_bufs_fn()` before each retry or unwind.
    // Throws typed `GpuVramBudgetExceeded` immediately (fail-fast, 0 NVMe spill) if the
    // breaker is indivisible or retries / floor are exhausted.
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
