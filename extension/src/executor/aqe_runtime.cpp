// SPDX-License-Identifier: Apache-2.0
// Per-query Adaptive Query Execution (AQE) runtime driver implementation.
// Strict -std=c++11; ZERO includes of optimizer/; ZERO global mutable statics.

#include "executor/aqe_runtime.hpp"

#include "abi/primitives_loader.hpp"

#include "duckdb/common/exception.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>

namespace duckdb {
namespace tenzza {

namespace {

const char *JoinStrategyLabel(JoinStrategy s) {
    switch (s) {
    case JoinStrategy::HashJoinMaterialized:
        return "HashJoinMaterialized";
    case JoinStrategy::HashJoinZeroMatStar:
        return "HashJoinZeroMatStar";
    case JoinStrategy::HashJoinPartitioned:
        return "HashJoinPartitioned";
    case JoinStrategy::HashJoinSipPushdown:
        return "HashJoinSipPushdown";
    case JoinStrategy::NestedLoopOrRangeJoin:
        return "NestedLoopOrRangeJoin";
    case JoinStrategy::AsofJoin:
        return "AsofJoin";
    case JoinStrategy::DelimJoin:
        return "DelimJoin";
    }
    return "HashJoinMaterialized";
}

const char *AggStrategyLabel(AggStrategy s) {
    switch (s) {
    case AggStrategy::UngroupedFast:
        return "UngroupedFast";
    case AggStrategy::HashGroupedGlobal:
        return "HashGroupedGlobal";
    case AggStrategy::HashGroupedPartitioned:
        return "HashGroupedPartitioned";
    case AggStrategy::DictLiftedGrouped:
        return "DictLiftedGrouped";
    case AggStrategy::SubtreeMultiAgg:
        return "SubtreeMultiAgg";
    case AggStrategy::TwoStageCompressed:
        return "TwoStageCompressed";
    case AggStrategy::RollupFromCachedProducer:
        return "RollupFromCachedProducer";
    case AggStrategy::ChunkedVarcharGrouped:
        return "ChunkedVarcharGrouped";
    }
    return "HashGroupedGlobal";
}

bool IsTier2OnlyJoinStrategy(JoinStrategy s) {
    return s == JoinStrategy::HashJoinZeroMatStar || s == JoinStrategy::HashJoinSipPushdown;
}

bool IsTier2OnlyAggStrategy(AggStrategy s) {
    return s == AggStrategy::DictLiftedGrouped || s == AggStrategy::SubtreeMultiAgg ||
           s == AggStrategy::TwoStageCompressed;
}

uint64_t RoundDownToRowGroup(uint64_t rows, uint64_t min_rows) {
    const uint64_t floor_rows = (min_rows >= kAqeRowGroupRows) ? min_rows : kAqeRowGroupRows;
    if (rows <= floor_rows) {
        return floor_rows;
    }
    const uint64_t rg_count = rows / kAqeRowGroupRows;
    const uint64_t aligned = rg_count * kAqeRowGroupRows;
    return (aligned >= floor_rows) ? aligned : floor_rows;
}

void TryReclaimNativeVram(DeviceId device_id, uint64_t target_bytes) {
    if (!IsPrimitivesEngineLoadedNow()) {
        return;
    }
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (papi.mem_reclaim != nullptr) {
        uint64_t reclaimed = 0ULL;
        (void)papi.mem_reclaim(device_id, target_bytes, &reclaimed);
    }
}

} // namespace

AqeRuntimeDriver::AqeRuntimeDriver(IRuntimeStatsSink *stats_feedback_sink,
                                   GpuProfileCollector *profile_opt,
                                   ExecutionTier execution_tier)
    : stats_feedback_sink_(stats_feedback_sink),
      profile_opt_(profile_opt),
      execution_tier_(execution_tier) {}

bool AqeRuntimeDriver::IsJoinStrategyAuthorized(const AqeFallbackPolicy &policy,
                                                JoinStrategy target) {
    for (size_t i = 0u; i < policy.allowed_join_strategies.size(); ++i) {
        if (policy.allowed_join_strategies[i] == target) {
            return true;
        }
    }
    return false;
}

bool AqeRuntimeDriver::IsAggStrategyAuthorized(const AqeFallbackPolicy &policy,
                                               AggStrategy target) {
    for (size_t i = 0u; i < policy.allowed_agg_strategies.size(); ++i) {
        if (policy.allowed_agg_strategies[i] == target) {
            return true;
        }
    }
    return false;
}

bool AqeRuntimeDriver::IsAuthorizedTransition(const AqeFallbackPolicy &policy,
                                              const AqeBreakerObservation &obs,
                                              const AqeReplanOutcome &proposed,
                                              std::string &violation_out,
                                              ExecutionTier tier) {
    violation_out.clear();
    if (proposed.decision.swap_join_build_side && !policy.allow_side_swap) {
        violation_out = "join side-swap disallowed by AqeFallbackPolicy";
        return false;
    }
    if (proposed.toggle_runtime_sip && !policy.allow_runtime_sip) {
        violation_out = "runtime SIP Bloom toggle disallowed by AqeFallbackPolicy";
        return false;
    }
    if (tier == ExecutionTier::Tier1Base && proposed.toggle_runtime_sip &&
        proposed.target_use_sip_bloom) {
        violation_out = "enabling runtime SIP Bloom is disallowed under Tier1Base";
        return false;
    }
    if (proposed.join_strategy_changed &&
        proposed.target_join_strategy != obs.current_join_strategy) {
        if (tier == ExecutionTier::Tier1Base &&
            IsTier2OnlyJoinStrategy(proposed.target_join_strategy)) {
            violation_out = std::string("Tier-2-only join strategy '") +
                            JoinStrategyLabel(proposed.target_join_strategy) +
                            "' disallowed under Tier1Base";
            return false;
        }
        if (!IsJoinStrategyAuthorized(policy, proposed.target_join_strategy)) {
            violation_out = std::string("target join strategy '") +
                            JoinStrategyLabel(proposed.target_join_strategy) +
                            "' not in AqeFallbackPolicy::allowed_join_strategies";
            return false;
        }
    }
    if (proposed.agg_strategy_changed &&
        proposed.target_agg_strategy != obs.current_agg_strategy) {
        if (tier == ExecutionTier::Tier1Base &&
            IsTier2OnlyAggStrategy(proposed.target_agg_strategy)) {
            violation_out = std::string("Tier-2-only agg strategy '") +
                            AggStrategyLabel(proposed.target_agg_strategy) +
                            "' disallowed under Tier1Base";
            return false;
        }
        if (!IsAggStrategyAuthorized(policy, proposed.target_agg_strategy)) {
            violation_out = std::string("target agg strategy '") +
                            AggStrategyLabel(proposed.target_agg_strategy) +
                            "' not in AqeFallbackPolicy::allowed_agg_strategies";
            return false;
        }
    }
    if (proposed.decision.recommended_morsel_rows > 0ULL && !policy.allow_morsel_chunking) {
        violation_out = "morsel chunking adjustment disallowed by AqeFallbackPolicy";
        return false;
    }
    return true;
}

uint64_t AqeRuntimeDriver::HalveMorselRowsAligned(uint64_t current_rows, uint64_t min_rows) {
    const uint64_t floor_rows = (min_rows >= kAqeRowGroupRows) ? min_rows : kAqeRowGroupRows;
    if (current_rows <= floor_rows) {
        return floor_rows;
    }
    const uint64_t halved = current_rows / 2ULL;
    return RoundDownToRowGroup(halved, floor_rows);
}

void AqeRuntimeDriver::RecordTrigger(const AqeTriggerRecord &rec) {
    triggers_.push_back(rec);
    if (profile_opt_ != nullptr) {
        profile_opt_->RecordAqeTrigger(rec);
    }
}

void AqeRuntimeDriver::EmitStatsFeedback(const AqeBreakerObservation &actual) {
    if (!actual.is_measured_actual || stats_feedback_sink_ == nullptr) {
        return;
    }
    if (actual.table_hash == 0ULL && actual.stage_fingerprint == 0ULL) {
        return;
    }
    const BreakerStatsKey key(actual.table_hash, actual.committed_epoch, actual.stage_fingerprint);
    ObservedBreakerStats obs;
    obs.actual_rows = actual.base.actual_rows;
    obs.actual_ndv = (actual.actual_ndv > 0ULL) ? actual.actual_ndv : actual.base.actual_rows;
    obs.actual_vram_bytes = actual.base.actual_bytes;
    obs.actual_gpu_time_ms = actual.base.elapsed_ms;
    obs.observation_count = 1ULL;
    stats_feedback_sink_->RecordObservedBreakerStats(key, obs);
}

bool AqeRuntimeDriver::EvaluateBreakerReplan(const PipelineBreaker &breaker,
                                             const AqeFallbackPolicy &policy,
                                             const AqeBreakerObservation &actual,
                                             AqeReplanOutcome &outcome_out) {
    outcome_out = AqeReplanOutcome();
    outcome_out.target_join_strategy = actual.current_join_strategy;
    outcome_out.target_agg_strategy = actual.current_agg_strategy;
    outcome_out.target_use_sip_bloom = actual.current_use_sip_bloom;

    // Step 1: Feed MEASURED breaker actuals back into RuntimeStatsCache strictly via
    // `IRuntimeStatsSink *` (zero `optimizer/` includes in `executor/`).
    EmitStatsFeedback(actual);

    const uint64_t live_free = (actual.live_free_vram_bytes > 0ULL)
                                   ? actual.live_free_vram_bytes
                                   : actual.base.live_vram_headroom_bytes;

    // Step 2: Validate explicit caller-proposed transitions fail-closed against `policy` & tier.
    const bool has_explicit_proposal = actual.has_proposed_join_strategy ||
                                       actual.has_proposed_agg_strategy ||
                                       actual.propose_side_swap ||
                                       actual.propose_runtime_sip_toggle;
    if (has_explicit_proposal) {
        AqeReplanOutcome candidate = outcome_out;
        if (actual.propose_side_swap) {
            candidate.decision.swap_join_build_side = true;
            candidate.decision.replan_required = true;
        }
        if (actual.propose_runtime_sip_toggle) {
            candidate.toggle_runtime_sip = true;
            candidate.target_use_sip_bloom = !actual.current_use_sip_bloom;
            candidate.decision.replan_required = true;
        }
        if (actual.has_proposed_join_strategy &&
            actual.proposed_join_strategy != actual.current_join_strategy) {
            candidate.join_strategy_changed = true;
            candidate.target_join_strategy = actual.proposed_join_strategy;
            candidate.decision.replan_required = true;
            if (actual.proposed_join_strategy == JoinStrategy::HashJoinPartitioned) {
                candidate.decision.switch_to_partitioned = true;
            }
        }
        if (actual.has_proposed_agg_strategy &&
            actual.proposed_agg_strategy != actual.current_agg_strategy) {
            candidate.agg_strategy_changed = true;
            candidate.target_agg_strategy = actual.proposed_agg_strategy;
            candidate.decision.replan_required = true;
            if (actual.proposed_agg_strategy == AggStrategy::HashGroupedPartitioned ||
                actual.proposed_agg_strategy == AggStrategy::ChunkedVarcharGrouped) {
                candidate.decision.switch_to_partitioned = true;
            }
        }

        std::string violation;
        if (!IsAuthorizedTransition(policy, actual, candidate, violation, execution_tier_)) {
            AqeTriggerRecord rej;
            rej.stage_id = breaker.producer_stage_id;
            rej.trigger_kind = "unauthorized_transition_rejected";
            rej.from_strategy = (breaker.kind == PipelineBreakerKind::HashJoinBuild)
                                    ? JoinStrategyLabel(actual.current_join_strategy)
                                    : AggStrategyLabel(actual.current_agg_strategy);
            rej.to_strategy = rej.from_strategy;
            rej.estimated_rows = breaker.estimated_rows;
            rej.actual_rows = actual.base.actual_rows;
            rej.reason = violation;
            RecordTrigger(rej);
            outcome_out.triggers.push_back(rej);
            outcome_out.authorization_rejected = true;
            outcome_out.decision.replan_required = false;
            outcome_out.decision.reason = violation;
            if (actual.strict_invariant_check) {
                throw InternalException("[AqeRuntime] unauthorized strategy transition: %s",
                                        violation);
            }
            return false;
        }

        // Shape-First VRAM/memory-bounded guard: gate HashAggregate -> HashGroupedPartitioned
        // proposals strictly on real physical VRAM pressure (tight headroom or vram_trigger_bytes
        // breach), never blind input-row overrides (`observed_rows >= 8M`) or static NDV guesses.
        if (breaker.kind == PipelineBreakerKind::HashAggregate &&
            candidate.agg_strategy_changed &&
            candidate.target_agg_strategy == AggStrategy::HashGroupedPartitioned) {
            static const uint64_t kTightHeadroomBytes = 4ULL << 30;
            const bool known_free =
                (live_free > 0ULL && live_free != std::numeric_limits<uint64_t>::max());
            const uint64_t mem_bytes =
                actual.is_measured_actual
                    ? actual.base.actual_bytes
                    : (breaker.estimated_bytes > 0ULL ? breaker.estimated_bytes
                                                      : actual.base.actual_bytes);
            const bool tight_headroom =
                known_free &&
                (live_free < kTightHeadroomBytes ||
                 (mem_bytes > 0ULL && mem_bytes * 2ULL > live_free));
            const bool vram_trigger_hit =
                (policy.vram_trigger_bytes > 0ULL && mem_bytes > policy.vram_trigger_bytes);
            if (!tight_headroom && !vram_trigger_hit) {
                return false;
            }
        }

        outcome_out = candidate;
        if (outcome_out.decision.replan_required) {
            AqeTriggerRecord rec;
            rec.stage_id = breaker.producer_stage_id;
            rec.trigger_kind = "authorized_replan";
            rec.from_strategy = (breaker.kind == PipelineBreakerKind::HashJoinBuild)
                                    ? JoinStrategyLabel(actual.current_join_strategy)
                                    : AggStrategyLabel(actual.current_agg_strategy);
            rec.to_strategy = (breaker.kind == PipelineBreakerKind::HashJoinBuild)
                                  ? JoinStrategyLabel(outcome_out.target_join_strategy)
                                  : AggStrategyLabel(outcome_out.target_agg_strategy);
            rec.estimated_rows = breaker.estimated_rows;
            rec.actual_rows = actual.base.actual_rows;
            rec.reason = "policy_authorized_transition";
            RecordTrigger(rec);
            outcome_out.triggers.push_back(rec);
            outcome_out.decision.reason = rec.reason;
        }
        return outcome_out.decision.replan_required;
    }

    // Step 3: Data-driven breaker-localized adaptation strictly within `policy` & tier.
    const uint64_t row_trigger = std::max<uint64_t>(
        policy.row_count_trigger,
        (breaker.estimated_rows > 0ULL) ? (breaker.estimated_rows * 4ULL) : 65536ULL);
    const bool card_blowup = (actual.base.actual_rows > row_trigger);
    const bool vram_pressure =
        (live_free > 0ULL && actual.base.actual_bytes > 0ULL &&
         actual.base.actual_bytes * 2ULL > live_free) ||
        (policy.vram_trigger_bytes > 0ULL && actual.base.actual_bytes > policy.vram_trigger_bytes);
    const bool heavy_skew = (actual.skew_ratio >= 8.0);

    if (breaker.kind == PipelineBreakerKind::HashJoinBuild) {
        if (policy.allow_side_swap && !actual.current_swap_join_sides &&
            (card_blowup || actual.skew_ratio >= 4.0)) {
            outcome_out.decision.swap_join_build_side = true;
            outcome_out.decision.replan_required = true;
            outcome_out.decision.reason = "join_build_cardinality_or_skew_side_swap";

            AqeTriggerRecord rec;
            rec.stage_id = breaker.producer_stage_id;
            rec.trigger_kind = "join_side_swap";
            rec.from_strategy = JoinStrategyLabel(actual.current_join_strategy);
            rec.to_strategy = JoinStrategyLabel(actual.current_join_strategy);
            rec.estimated_rows = breaker.estimated_rows;
            rec.actual_rows = actual.base.actual_rows;
            rec.reason = outcome_out.decision.reason;
            RecordTrigger(rec);
            outcome_out.triggers.push_back(rec);
        }

        if ((vram_pressure || heavy_skew) &&
            actual.current_join_strategy != JoinStrategy::HashJoinPartitioned &&
            policy.allow_hash_partition_fallback &&
            IsJoinStrategyAuthorized(policy, JoinStrategy::HashJoinPartitioned)) {
            outcome_out.join_strategy_changed = true;
            outcome_out.target_join_strategy = JoinStrategy::HashJoinPartitioned;
            outcome_out.decision.switch_to_partitioned = true;
            outcome_out.decision.replan_required = true;
            outcome_out.decision.reason =
                vram_pressure ? "join_vram_pressure_partition" : "join_skew_partition";

            AqeTriggerRecord rec;
            rec.stage_id = breaker.producer_stage_id;
            rec.trigger_kind = "join_strategy_switch";
            rec.from_strategy = JoinStrategyLabel(actual.current_join_strategy);
            rec.to_strategy = JoinStrategyLabel(JoinStrategy::HashJoinPartitioned);
            rec.estimated_rows = breaker.estimated_rows;
            rec.actual_rows = actual.base.actual_rows;
            rec.reason = outcome_out.decision.reason;
            RecordTrigger(rec);
            outcome_out.triggers.push_back(rec);
        }

        if (policy.allow_runtime_sip && execution_tier_ == ExecutionTier::Tier2Spec) {
            if (actual.current_use_sip_bloom && actual.bloom_selectivity > 0.85) {
                outcome_out.toggle_runtime_sip = true;
                outcome_out.target_use_sip_bloom = false;
                outcome_out.decision.replan_required = true;
                outcome_out.decision.reason = "sip_bloom_selectivity_too_high_disable";

                AqeTriggerRecord rec;
                rec.stage_id = breaker.producer_stage_id;
                rec.trigger_kind = "runtime_sip_toggle";
                rec.from_strategy = "sip_enabled";
                rec.to_strategy = "sip_disabled";
                rec.estimated_rows = breaker.estimated_rows;
                rec.actual_rows = actual.base.actual_rows;
                rec.reason = outcome_out.decision.reason;
                RecordTrigger(rec);
                outcome_out.triggers.push_back(rec);
            } else if (!actual.current_use_sip_bloom && actual.base.actual_rows > 0ULL &&
                       actual.base.actual_rows <= 262144ULL && actual.bloom_selectivity > 0.0 &&
                       actual.bloom_selectivity <= 0.35) {
                outcome_out.toggle_runtime_sip = true;
                outcome_out.target_use_sip_bloom = true;
                outcome_out.decision.replan_required = true;
                outcome_out.decision.reason = "sip_bloom_compact_build_enable";

                AqeTriggerRecord rec;
                rec.stage_id = breaker.producer_stage_id;
                rec.trigger_kind = "runtime_sip_toggle";
                rec.from_strategy = "sip_disabled";
                rec.to_strategy = "sip_enabled";
                rec.estimated_rows = breaker.estimated_rows;
                rec.actual_rows = actual.base.actual_rows;
                rec.reason = outcome_out.decision.reason;
                RecordTrigger(rec);
                outcome_out.triggers.push_back(rec);
            }
        }
    } else if (breaker.kind == PipelineBreakerKind::HashAggregate) {
        const uint64_t est_ndv =
            (actual.estimated_ndv > 0ULL) ? actual.estimated_ndv : breaker.estimated_rows;
        const bool ndv_blowup =
            (actual.actual_ndv > 65536ULL) &&
            (est_ndv == 0ULL || actual.actual_ndv > est_ndv * 4ULL);

        if ((vram_pressure || ndv_blowup || heavy_skew) && policy.allow_hash_partition_fallback) {
            AggStrategy target = actual.current_agg_strategy;
            if (vram_pressure &&
                actual.current_agg_strategy != AggStrategy::ChunkedVarcharGrouped &&
                IsAggStrategyAuthorized(policy, AggStrategy::ChunkedVarcharGrouped)) {
                target = AggStrategy::ChunkedVarcharGrouped;
            } else if (actual.current_agg_strategy != AggStrategy::HashGroupedPartitioned &&
                       IsAggStrategyAuthorized(policy, AggStrategy::HashGroupedPartitioned)) {
                target = AggStrategy::HashGroupedPartitioned;
            }
            if (target != actual.current_agg_strategy) {
                outcome_out.agg_strategy_changed = true;
                outcome_out.target_agg_strategy = target;
                outcome_out.decision.switch_to_partitioned = true;
                outcome_out.decision.replan_required = true;
                outcome_out.decision.reason =
                    ndv_blowup ? "agg_ndv_blowup_escalate" : "agg_vram_pressure_escalate";

                AqeTriggerRecord rec;
                rec.stage_id = breaker.producer_stage_id;
                rec.trigger_kind = "agg_strategy_escalation";
                rec.from_strategy = AggStrategyLabel(actual.current_agg_strategy);
                rec.to_strategy = AggStrategyLabel(target);
                rec.estimated_rows = breaker.estimated_rows;
                rec.actual_rows = actual.base.actual_rows;
                rec.reason = outcome_out.decision.reason;
                RecordTrigger(rec);
                outcome_out.triggers.push_back(rec);
            }
        }
    }

    if (vram_pressure && policy.allow_morsel_chunking &&
        actual.current_morsel_rows > kAqeRowGroupRows) {
        const uint64_t next_morsel = HalveMorselRowsAligned(actual.current_morsel_rows);
        if (next_morsel < actual.current_morsel_rows) {
            outcome_out.decision.recommended_morsel_rows = next_morsel;
            outcome_out.decision.replan_required = true;
            if (outcome_out.decision.reason.empty()) {
                outcome_out.decision.reason = "vram_pressure_morsel_shrink";
            }

            AqeTriggerRecord rec;
            rec.stage_id = breaker.producer_stage_id;
            rec.trigger_kind = "vram_pressure_morsel_shrink";
            rec.from_strategy = "morsel_" + std::to_string(actual.current_morsel_rows);
            rec.to_strategy = "morsel_" + std::to_string(next_morsel);
            rec.estimated_rows = actual.current_morsel_rows;
            rec.actual_rows = next_morsel;
            rec.reason = "vram_pressure_morsel_shrink";
            RecordTrigger(rec);
            outcome_out.triggers.push_back(rec);
        }
    }

    std::string final_violation;
    if (!IsAuthorizedTransition(policy, actual, outcome_out, final_violation, execution_tier_)) {
        outcome_out.authorization_rejected = true;
        outcome_out.decision = AqeRuntimeDecision();
        outcome_out.join_strategy_changed = false;
        outcome_out.agg_strategy_changed = false;
        outcome_out.toggle_runtime_sip = false;
        if (actual.strict_invariant_check) {
            throw InternalException("[AqeRuntime] unauthorized strategy transition: %s",
                                    final_violation);
        }
        return false;
    }

    return outcome_out.decision.replan_required;
}

bool AqeRuntimeDriver::EvaluateBreakerReplan(const PipelineBreaker &breaker,
                                             const ExecNode *breaker_node_opt,
                                             const AqeBreakerMetrics &actual,
                                             AqeRuntimeDecision &decision_out,
                                             bool is_measured_actual) {
    AqeFallbackPolicy policy;
    AqeBreakerObservation obs;
    obs.base = actual;
    obs.is_measured_actual = is_measured_actual;
    obs.live_free_vram_bytes = actual.live_vram_headroom_bytes;
    obs.actual_ndv = actual.actual_rows;

    if (breaker_node_opt != nullptr) {
        policy = breaker_node_opt->phys_plan.aqe_fallback;
        obs.current_join_strategy = breaker_node_opt->phys_plan.join_strategy;
        obs.current_agg_strategy = breaker_node_opt->phys_plan.agg_strategy;
        obs.current_use_sip_bloom = breaker_node_opt->phys_plan.use_sip_bloom;
        obs.current_swap_join_sides = breaker_node_opt->phys_plan.swap_join_sides;
        obs.current_morsel_rows = breaker_node_opt->phys_plan.initial_morsel_rows;
        if (breaker_node_opt->est_stats.populated) {
            obs.table_hash = breaker_node_opt->est_stats.source_table_hash;
            obs.committed_epoch = breaker_node_opt->est_stats.source_committed_epoch;
            obs.stage_fingerprint = breaker_node_opt->est_stats.stage_fingerprint;
            obs.estimated_ndv = breaker_node_opt->est_stats.est_ndv;
        }
    }

    AqeReplanOutcome outcome;
    const bool replanned = EvaluateBreakerReplan(breaker, policy, obs, outcome);
    decision_out = outcome.decision;
    return replanned;
}

AqeReplanHook AqeRuntimeDriver::MakeReplanHook(const PipelineBreaker &breaker,
                                               const ExecNode *breaker_node_opt) {
    return [this, breaker, breaker_node_opt](const AqeBreakerMetrics &metrics) -> AqeRuntimeDecision {
        AqeRuntimeDecision dec;
        (void)this->EvaluateBreakerReplan(breaker, breaker_node_opt, metrics, dec, true);
        return dec;
    };
}

AqeOverflowRetryResult AqeRuntimeDriver::ExecuteWithOverflowRetry(
    const AqeOverflowRetryConfig &cfg,
    const std::function<void(uint64_t morsel_rows, uint32_t attempt)> &attempt_fn,
    const std::function<void()> &cleanup_temp_bufs_fn) {
    AqeOverflowRetryResult res;
    const uint64_t min_rows =
        (cfg.min_morsel_rows >= kAqeRowGroupRows) ? cfg.min_morsel_rows : kAqeRowGroupRows;
    const uint32_t max_retries =
        (cfg.max_retries <= kAqeMaxOverflowRetries) ? cfg.max_retries : kAqeMaxOverflowRetries;
    uint64_t cur_morsel_rows =
        (cfg.initial_morsel_rows > 0ULL)
            ? RoundDownToRowGroup(cfg.initial_morsel_rows, min_rows)
            : min_rows;

    for (uint32_t attempt = 0u; attempt <= max_retries; ++attempt) {
        res.attempts = attempt + 1u;
        res.final_morsel_rows = cur_morsel_rows;
        try {
            attempt_fn(cur_morsel_rows, attempt);
            res.succeeded = true;
            return res;
        } catch (const InterruptException &) {
            if (cleanup_temp_bufs_fn) {
                cleanup_temp_bufs_fn();
            }
            throw;
        } catch (const GpuVramBudgetExceeded &vram_ex) {
            if (cleanup_temp_bufs_fn) {
                cleanup_temp_bufs_fn();
            }
            res.last_required_bytes = vram_ex.RequiredBytes();
            const uint64_t budget = (vram_ex.BudgetBytes() > 0ULL)
                                        ? vram_ex.BudgetBytes()
                                        : cfg.effective_budget_bytes;

            TryReclaimNativeVram(cfg.device_id, vram_ex.RequiredBytes());

            const uint64_t next_rows = HalveMorselRowsAligned(cur_morsel_rows, min_rows);
            const bool can_retry =
                !cfg.is_indivisible_breaker && (attempt < max_retries) &&
                (next_rows < cur_morsel_rows);

            AqeTriggerRecord rec;
            rec.stage_id = cfg.stage_id;
            rec.trigger_kind = can_retry ? "vram_overflow_morsel_halve" : "vram_budget_exceeded";
            rec.from_strategy = "morsel_" + std::to_string(cur_morsel_rows);
            rec.to_strategy = can_retry ? ("morsel_" + std::to_string(next_rows)) : "abort_fail_fast";
            rec.estimated_rows = cur_morsel_rows;
            rec.actual_rows = next_rows;
            rec.reason = cfg.is_indivisible_breaker
                             ? "indivisible_pipeline_breaker_exceeds_vram_budget"
                             : (can_retry ? "rowgroup_aligned_morsel_halve_retry"
                                          : "morsel_floor_or_max_retries_exhausted");
            RecordTrigger(rec);

            if (!can_retry) {
                if (profile_opt_ != nullptr) {
                    profile_opt_->RecordHostFallbackReason(vram_ex.what());
                }
                throw GpuVramBudgetExceeded(vram_ex.RequiredBytes(), budget,
                                            cfg.stage_label.empty() ? rec.reason : cfg.stage_label);
            }
            cur_morsel_rows = next_rows;
        } catch (const OutOfMemoryException &oom_ex) {
            if (cleanup_temp_bufs_fn) {
                cleanup_temp_bufs_fn();
            }
            const uint64_t req_bytes =
                (cfg.effective_budget_bytes > 0ULL) ? (cfg.effective_budget_bytes + 1ULL) : 1ULL;
            res.last_required_bytes = req_bytes;

            TryReclaimNativeVram(cfg.device_id, req_bytes);

            const uint64_t next_rows = HalveMorselRowsAligned(cur_morsel_rows, min_rows);
            const bool can_retry =
                !cfg.is_indivisible_breaker && (attempt < max_retries) &&
                (next_rows < cur_morsel_rows);

            AqeTriggerRecord rec;
            rec.stage_id = cfg.stage_id;
            rec.trigger_kind = can_retry ? "vram_overflow_morsel_halve" : "vram_budget_exceeded";
            rec.from_strategy = "morsel_" + std::to_string(cur_morsel_rows);
            rec.to_strategy = can_retry ? ("morsel_" + std::to_string(next_rows)) : "abort_fail_fast";
            rec.estimated_rows = cur_morsel_rows;
            rec.actual_rows = next_rows;
            rec.reason = oom_ex.what();
            RecordTrigger(rec);

            if (!can_retry) {
                if (profile_opt_ != nullptr) {
                    profile_opt_->RecordHostFallbackReason(oom_ex.what());
                }
                throw GpuVramBudgetExceeded(req_bytes, cfg.effective_budget_bytes, oom_ex.what());
            }
            cur_morsel_rows = next_rows;
        } catch (...) {
            if (cleanup_temp_bufs_fn) {
                cleanup_temp_bufs_fn();
            }
            throw;
        }
    }

    throw GpuVramBudgetExceeded(res.last_required_bytes, cfg.effective_budget_bytes,
                                "AqeOverflowRetry exhausted");
}

} // namespace tenzza
} // namespace duckdb
