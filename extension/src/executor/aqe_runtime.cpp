// SPDX-License-Identifier: Apache-2.0 AND LicenseRef-MITNAR-1.0
// Distinct slice sizing and live scan AQE mode selection changes are licensed under LicenseRef-MITNAR-1.0.
// Original code: Apache-2.0. Observation identity changes: MITNAR-1.0, TenzzaLab 2026.
// Per-query Adaptive Query Execution (AQE) runtime driver implementation.
// Strictly measured runtime signals only (`SC-19b`); zero `Try*` probes (`SC-19a`).
// Strict -std=c++11; ZERO includes of optimizer/; ZERO global mutable statics.

#include "executor/aqe_runtime.hpp"

#include "abi/primitives_loader.hpp"
#include "plan/memory_bounded_policy.hpp"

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
    case JoinStrategy::HashJoinMaterialized: return "HashJoinMaterialized";
    case JoinStrategy::HashJoinZeroMatStar: return "HashJoinZeroMatStar";
    case JoinStrategy::HashJoinPartitioned: return "HashJoinPartitioned";
    case JoinStrategy::HashJoinSipPushdown: return "HashJoinSipPushdown";
    case JoinStrategy::NestedLoopOrRangeJoin: return "NestedLoopOrRangeJoin";
    case JoinStrategy::AsofJoin: return "AsofJoin";
    case JoinStrategy::DelimJoin: return "DelimJoin";
    }
    return "HashJoinMaterialized";
}

const char *AggStrategyLabel(AggStrategy s) {
    switch (s) {
    case AggStrategy::UngroupedFast: return "UngroupedFast";
    case AggStrategy::HashGroupedGlobal: return "HashGroupedGlobal";
    case AggStrategy::HashGroupedPartitioned: return "HashGroupedPartitioned";
    case AggStrategy::DictLiftedGrouped: return "DictLiftedGrouped";
    case AggStrategy::SubtreeMultiAgg: return "SubtreeMultiAgg";
    case AggStrategy::TwoStageCompressed: return "TwoStageCompressed";
    case AggStrategy::RollupFromCachedProducer: return "RollupFromCachedProducer";
    case AggStrategy::ChunkedVarcharGrouped: return "ChunkedVarcharGrouped";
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
    if (rows <= floor_rows) return floor_rows;
    const uint64_t aligned = (rows / kAqeRowGroupRows) * kAqeRowGroupRows;
    return (aligned >= floor_rows) ? aligned : floor_rows;
}

void ReclaimNativeVram(DeviceId device_id, uint64_t target_bytes) {
    if (!IsPrimitivesEngineLoadedNow()) return;
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (papi.mem_reclaim != nullptr) {
        uint64_t reclaimed = 0ULL;
        (void)papi.mem_reclaim(device_id, target_bytes, &reclaimed);
    }
}

uint64_t SaturatingMulU64(uint64_t a, uint64_t b) {
    if (a == 0ULL || b == 0ULL) return 0ULL;
    return (a > std::numeric_limits<uint64_t>::max() / b) ? std::numeric_limits<uint64_t>::max() : (a * b);
}

uint32_t CeilDivClampU32(uint64_t num, uint64_t den) {
    if (den == 0ULL) return std::numeric_limits<uint32_t>::max();
    const uint64_t q = num / den + ((num % den) != 0ULL ? 1ULL : 0ULL);
    return (q > std::numeric_limits<uint32_t>::max()) ? std::numeric_limits<uint32_t>::max() : static_cast<uint32_t>(q);
}

uint32_t SnapPow2Parts(uint32_t want, uint32_t max_pow2) {
    uint32_t p = 4u;
    while (p < want && p < max_pow2) p <<= 1u;
    return std::min<uint32_t>(p, max_pow2);
}

uint32_t ComputeSlicePartsPow2(uint64_t scratch_bytes, uint64_t headroom_bytes,
                               uint64_t harness_bytes, uint32_t max_pow2) {
    const uint64_t slice = (headroom_bytes > harness_bytes) ? ((headroom_bytes - harness_bytes) / 3ULL) : 0ULL;
    uint32_t p = 4u;
    while (p < max_pow2 && (scratch_bytes / p + ((scratch_bytes % p) != 0ULL)) > slice) p <<= 1u;
    return p;
}

AqeTriggerRecord MakeAqeTrigger(uint32_t stage_id, const std::string &kind,
                                const std::string &from_s, const std::string &to_s,
                                uint64_t ref_rows, uint64_t actual_rows,
                                const std::string &reason) {
    AqeTriggerRecord rec;
    rec.stage_id = stage_id;
    rec.trigger_kind = kind;
    rec.from_strategy = from_s;
    rec.to_strategy = to_s;
    rec.estimated_rows = ref_rows;
    rec.actual_rows = actual_rows;
    rec.reason = std::string(OwnerTag(OwnerComponent::AqeRuntime)) + " " + reason;
    return rec;
}

void EmitProfileAqeTrigger(GpuProfileCollector *profile_opt, uint32_t stage_id,
                           const char *kind, const char *from_s, const char *to_s,
                           uint64_t actual_rows, const std::string &detail) {
    if (!profile_opt) return;
    profile_opt->RecordAqeTrigger(
        MakeAqeTrigger(stage_id, kind, from_s ? from_s : "", to_s ? to_s : "",
                       actual_rows, actual_rows, detail));
}

} // namespace

AqeRuntimeDriver::AqeRuntimeDriver(IRuntimeStatsSink *stats_feedback_sink,
                                   GpuProfileCollector *profile_opt,
                                   ExecutionTier execution_tier)
    : stats_feedback_sink_(stats_feedback_sink),
      profile_opt_(profile_opt),
      execution_tier_(execution_tier) {}

bool AqeRuntimeDriver::IsJoinStrategyAuthorized(const AqeFallbackPolicy &policy, JoinStrategy target) {
    for (size_t i = 0u; i < policy.allowed_join_strategies.size(); ++i) {
        if (policy.allowed_join_strategies[i] == target) return true;
    }
    return false;
}

bool AqeRuntimeDriver::IsAggStrategyAuthorized(const AqeFallbackPolicy &policy, AggStrategy target) {
    for (size_t i = 0u; i < policy.allowed_agg_strategies.size(); ++i) {
        if (policy.allowed_agg_strategies[i] == target) return true;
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
    if (proposed.join_strategy_changed && proposed.target_join_strategy != obs.current_join_strategy) {
        if (tier == ExecutionTier::Tier1Base && IsTier2OnlyJoinStrategy(proposed.target_join_strategy)) {
            violation_out = std::string("Tier-2-only join strategy '") +
                            JoinStrategyLabel(proposed.target_join_strategy) + "' disallowed under Tier1Base";
            return false;
        }
        if (!IsJoinStrategyAuthorized(policy, proposed.target_join_strategy)) {
            violation_out = std::string("target join strategy '") +
                            JoinStrategyLabel(proposed.target_join_strategy) +
                            "' not in AqeFallbackPolicy::allowed_join_strategies";
            return false;
        }
    }
    if (proposed.agg_strategy_changed && proposed.target_agg_strategy != obs.current_agg_strategy) {
        if (tier == ExecutionTier::Tier1Base && IsTier2OnlyAggStrategy(proposed.target_agg_strategy)) {
            violation_out = std::string("Tier-2-only agg strategy '") +
                            AggStrategyLabel(proposed.target_agg_strategy) + "' disallowed under Tier1Base";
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
    if (current_rows <= floor_rows) return floor_rows;
    return RoundDownToRowGroup(current_rows / 2ULL, floor_rows);
}

AqeAggModeDecision AqeRuntimeDriver::SelectAqeAggMode(
    uint64_t observed_rows, uint64_t bytes_per_group, uint64_t live_headroom_bytes,
    bool allow_hash_partition_slices, uint64_t slice_scratch_bytes,
    uint32_t stage_id, GpuProfileCollector *profile_opt,
    const char *from_label, const char *to_label) {
    AqeAggModeDecision dec;
    const bool hr_known = (live_headroom_bytes != plan::MemoryBoundedPolicy::kHeadroomUnknown);
    if (bytes_per_group > 0ULL && hr_known &&
        observed_rows > (live_headroom_bytes / 2ULL) / bytes_per_group) {
        dec.use_radix_partition = true;
    }
    if (allow_hash_partition_slices) {
        dec.estimated_scratch_bytes =
            (slice_scratch_bytes > 0ULL) ? slice_scratch_bytes : SaturatingMulU64(observed_rows, bytes_per_group);
        if (hr_known && observed_rows >= 4096ULL &&
            dec.estimated_scratch_bytes > live_headroom_bytes / 2ULL) {
            dec.use_hash_partition_slices = true;
            dec.num_partitions = ComputeSlicePartsPow2(
                dec.estimated_scratch_bytes, live_headroom_bytes, SaturatingMulU64(observed_rows, 5ULL), 64u);
            EmitProfileAqeTrigger(profile_opt, stage_id, "LiveVramHeadroom", from_label, to_label,
                                  observed_rows,
                                  "AqeReason::LiveVramHeadroom (parts=" +
                                      std::to_string(dec.num_partitions) + ")");
        }
    }
    if (!dec.use_hash_partition_slices && dec.use_radix_partition) {
        EmitProfileAqeTrigger(profile_opt, stage_id, "LiveVramHeadroom", from_label,
                              "HashGroupedPartitioned", observed_rows,
                              "AqeReason::LiveVramHeadroom (radix_partition)");
    }
    return dec;
}

AqeDistinctPartitionDecision AqeRuntimeDriver::SelectAqeDistinctPartitions(
    uint64_t observed_rows, uint64_t scratch_bytes, uint64_t live_headroom_bytes,
    bool is_tier1, bool has_varchar_xform, bool is_topn_over_agg,
    uint32_t stage_id, GpuProfileCollector *profile_opt,
    const char *from_label, const char *to_label) {
    AqeDistinctPartitionDecision dec;
    const bool hr_known = (live_headroom_bytes != plan::MemoryBoundedPolicy::kHeadroomUnknown);
    const uint64_t eff_hr = hr_known ? live_headroom_bytes : (4ULL << 30);
    dec.chunk_cap_rows = (eff_hr < plan::MemoryBoundedPolicy::kTightHeadroom2GiB)
                             ? 524288ULL
                             : ((eff_hr < plan::MemoryBoundedPolicy::kTightHeadroom3_5GiB)
                                    ? 1048576ULL : 2097152ULL);
    dec.skew_sub_partitions = (observed_rows > 16000000ULL || eff_hr < (3ULL << 30)) ? 16u : 8u;
    dec.merge_cap_bytes = hr_known
                              ? std::min<uint64_t>(256ULL << 20, std::max<uint64_t>(48ULL << 20, eff_hr / 8ULL))
                              : (256ULL << 20);
    if (observed_rows < 4096ULL) return dec;
    const bool tight_for_rows =
        hr_known && live_headroom_bytes < plan::MemoryBoundedPolicy::kTightHeadroom7GiB &&
        (observed_rows > 16000000ULL || observed_rows > live_headroom_bytes / 256ULL);
    const bool need_vx_part =
        has_varchar_xform &&
        (!is_topn_over_agg ||
         (observed_rows > 4000000ULL &&
          (is_tier1 || tight_for_rows ||
           (hr_known && observed_rows > live_headroom_bytes / 192ULL))));
    if (!need_vx_part && (!hr_known || scratch_bytes <= live_headroom_bytes)) return dec;

    dec.should_partition = true;
    // One U8 partition label remains live per active row. A fixed
    // minimum slice can exceed the available budget on small devices.
    const uint64_t available = eff_hr > observed_rows ? eff_hr - observed_rows : 0ULL;
    const uint64_t safe_slice = std::max<uint64_t>(1ULL, available / 3ULL);
    uint32_t raw_parts = CeilDivClampU32(scratch_bytes, safe_slice);
    if (is_topn_over_agg) {
        raw_parts = std::max<uint32_t>(
            raw_parts, plan::MemoryBoundedPolicy::ComputeTopNOverAggPartitions(eff_hr, !is_tier1));
        if (need_vx_part) {
            const uint64_t target_rows =
                (eff_hr < plan::MemoryBoundedPolicy::kTightHeadroom6GiB) ? 2500000ULL : 4000000ULL;
            raw_parts = std::max<uint32_t>(raw_parts, CeilDivClampU32(observed_rows, target_rows));
        }
    }
    dec.num_partitions = SnapPow2Parts(raw_parts, (eff_hr < (3ULL << 30)) ? 32u : 16u);
    EmitProfileAqeTrigger(profile_opt, stage_id, "LiveVramHeadroom", from_label, to_label,
                          observed_rows,
                          "AqeReason::LiveVramHeadroom (parts=" +
                              std::to_string(dec.num_partitions) + ")");
    return dec;
}

AqeMadModeDecision AqeRuntimeDriver::SelectAqeMadMode(
    uint64_t observed_rows, uint64_t scratch_bytes, uint64_t live_headroom_bytes,
    uint32_t num_keys, bool has_filter_bitmask, bool has_varchar_xform,
    uint32_t stage_id, GpuProfileCollector *profile_opt) {
    AqeMadModeDecision dec;
    const bool hr_known = (live_headroom_bytes != plan::MemoryBoundedPolicy::kHeadroomUnknown);
    if (has_filter_bitmask || observed_rows < 4096ULL || num_keys == 0u ||
        num_keys >= TENZZA_AGG_MAX_KEYS) {
        return dec;
    }
    if (!has_varchar_xform && (!hr_known || scratch_bytes <= live_headroom_bytes)) return dec;
    dec.use_weighted_chunked_mad = true;
    EmitProfileAqeTrigger(profile_opt, stage_id, "LiveVramHeadroom", "HashGroupedGlobal",
                          "WeightedChunkedMad", observed_rows,
                          "AqeReason::LiveVramHeadroom (weighted_chunked_mad)");
    return dec;
}

AqePartitionModeDecision AqeRuntimeDriver::SelectAqeWindowMode(
    uint64_t observed_rows, uint64_t scratch_bytes, uint64_t live_headroom_bytes,
    uint64_t harness_bytes, bool planner_partitioned, bool retry_sort, bool mapped_spill,
    uint32_t stage_id, GpuProfileCollector *profile_opt,
    const char *from_label, const char *to_label) {
    AqePartitionModeDecision dec;
    if (observed_rows < 4096ULL) return dec;
    const bool hr_known = (live_headroom_bytes != plan::MemoryBoundedPolicy::kHeadroomUnknown);
    if (!retry_sort && !mapped_spill && !planner_partitioned &&
        !plan::MemoryBoundedPolicy::ShouldPartitionWindowScratch(
            live_headroom_bytes, observed_rows, scratch_bytes)) {
        return dec;
    }
    dec.use_partitioned = true;
    const uint64_t eff_hr = hr_known ? live_headroom_bytes : (256ULL << 20);
    dec.num_partitions = ComputeSlicePartsPow2(scratch_bytes, eff_hr, harness_bytes, 64u);
    EmitProfileAqeTrigger(profile_opt, stage_id, "LiveVramHeadroom", from_label, to_label,
                          observed_rows,
                          "AqeReason::LiveVramHeadroom (parts=" +
                              std::to_string(dec.num_partitions) + ")");
    return dec;
}

AqePartitionModeDecision AqeRuntimeDriver::SelectAqeSetOpMode(
    uint64_t total_rows, uint64_t scratch_bytes, uint64_t live_headroom_bytes,
    uint32_t stage_id, GpuProfileCollector *profile_opt) {
    AqePartitionModeDecision dec;
    const bool hr_known = (live_headroom_bytes != plan::MemoryBoundedPolicy::kHeadroomUnknown);
    if (!hr_known || total_rows < 4096ULL || scratch_bytes <= live_headroom_bytes / 2ULL) return dec;
    dec.use_partitioned = true;
    const uint64_t safe_slice = std::max<uint64_t>(64ULL << 20, live_headroom_bytes / 3ULL);
    dec.num_partitions = SnapPow2Parts(
        CeilDivClampU32(scratch_bytes, safe_slice),
        (live_headroom_bytes < (3ULL << 30)) ? 32u : 16u);
    EmitProfileAqeTrigger(profile_opt, stage_id, "LiveVramHeadroom", "StandardSetOp",
                          "PartitionedSetOp", total_rows,
                          "AqeReason::LiveVramHeadroom (parts=" +
                              std::to_string(dec.num_partitions) + ")");
    return dec;
}

AqePartitionModeDecision AqeRuntimeDriver::SelectAqeSortTopKMode(
    uint64_t observed_rows, uint64_t limit_plus_offset, uint64_t scratch_bytes,
    uint64_t live_headroom_bytes, bool has_limit, bool has_varchar_col,
    uint32_t stage_id, GpuProfileCollector *profile_opt) {
    AqePartitionModeDecision dec;
    const bool hr_known = (live_headroom_bytes != plan::MemoryBoundedPolicy::kHeadroomUnknown);
    dec.chunk_rows = hr_known
                         ? plan::MemoryBoundedPolicy::ComputeVarcharChunkInitRows(
                               live_headroom_bytes, observed_rows)
                         : std::min<uint64_t>(plan::MemoryBoundedPolicy::kDefaultChunkRows, observed_rows);
    if (!has_limit || observed_rows < 4096ULL || limit_plus_offset == 0ULL ||
        limit_plus_offset >= observed_rows) {
        return dec;
    }
    const bool pressure = hr_known && (scratch_bytes > live_headroom_bytes / 2ULL ||
                                       (has_varchar_col &&
                                        live_headroom_bytes < plan::MemoryBoundedPolicy::kTightHeadroom4_5GiB));
    if (!pressure) return dec;
    dec.use_partitioned = true;
    dec.num_partitions = SnapPow2Parts(
        CeilDivClampU32(observed_rows, std::max<uint64_t>(1ULL, dec.chunk_rows)), 32u);
    EmitProfileAqeTrigger(profile_opt, stage_id, "LiveVramHeadroom", "RadixTopK",
                          "StreamingChunkedTopK", observed_rows,
                          "AqeReason::LiveVramHeadroom (chunk_rows=" +
                              std::to_string(dec.chunk_rows) + ")");
    return dec;
}

AqeScanModeDecision AqeRuntimeDriver::SelectAqeScanMode(
    const AqeScanModeInput &input,
    GpuProfileCollector *profile_opt,
    AqeRuntimeDriver *driver_opt) {
    AqeScanModeDecision dec;
    dec.num_streams =
        (input.native_num_streams >= 2u && input.native_num_streams <= 3u)
            ? input.native_num_streams
            : 2u;

    auto emit_scan_trigger = [&](const char *from_s, const char *to_s, const std::string &detail) {
        dec.has_trigger = true;
        dec.trigger = MakeAqeTrigger(
            input.stage_id, "LiveVramHeadroom", from_s, to_s,
            input.observed_rows, input.observed_rows, detail);
        RecordScanTrigger(dec.trigger, profile_opt, driver_opt);
    };

    if (input.is_zero_row_tzdb_shell) {
        dec.mode = AqeScanMorselChoice::WholeResident;
        dec.morsel_rows = 0ULL;
        return dec;
    }

    const bool tight_hr = (input.live_headroom_bytes == 0ULL);
    const bool explicit_override = (input.explicit_morsel_rows > 0ULL);
    if (explicit_override) {
        dec.mode = AqeScanMorselChoice::StreamingRowGroup;
        dec.morsel_rows = tight_hr ? std::min<uint64_t>(input.explicit_morsel_rows, kAqeRowGroupRows)
                                   : input.explicit_morsel_rows;
        return dec;
    }

    // Native `MorselScheduler::ComputePlan` sets `pl.morsel_rows = total_rows` when
    // `adaptive_resident_fast_path == 1`, so never reuse `native_morsel_rows` as a chunk
    // size if a native resident suggestion is rejected.
    auto select_safe_chunk_rows = [&]() -> uint64_t {
        const uint64_t native_chunk =
            (!input.native_resident_fast_path && input.native_morsel_rows > 0ULL)
                ? input.native_morsel_rows
                : 0ULL;
        const uint64_t base_chunk =
            (native_chunk > 0ULL)
                ? native_chunk
                : ((input.fallback_morsel_rows > 0ULL) ? input.fallback_morsel_rows
                                                       : kAqeRowGroupRows);
        return tight_hr ? std::min<uint64_t>(base_chunk, kAqeRowGroupRows) : base_chunk;
    };

    if (!input.streaming_requested) {
        if (!tight_hr) {
            dec.mode = AqeScanMorselChoice::WholeResident;
            dec.morsel_rows = input.observed_rows;
            return dec;
        }
        if (!input.policy.allow_morsel_chunking) {
            throw GpuVramBudgetExceeded(
                1ULL, 0ULL,
                std::string(OwnerTag(OwnerComponent::AqeRuntime)) +
                    " live VRAM headroom exhausted (0 bytes) and "
                    "AqeFallbackPolicy::allow_morsel_chunking is false; "
                    "no authorized safe scan mode");
        }
        dec.mode = AqeScanMorselChoice::StreamingRowGroup;
        dec.morsel_rows = select_safe_chunk_rows();
        emit_scan_trigger(
            "WholeResident", "StreamingRowGroup",
            "AqeReason::LiveVramHeadroom (exhausted_headroom_streaming; morsel_rows=" +
                std::to_string(dec.morsel_rows) + ")");
        return dec;
    }

    // Path 1: Zero-copy warm-only passthrough (StreamingRowGroup -> WholeResident).
    // Requires policy authorization AND live proof that every projected output column is
    // already resident in the GPU store (native_resident_fast_path is never sufficient).
    if (!tight_hr && input.is_resident_store_source &&
        input.policy.allow_whole_resident_passthrough &&
        input.all_outputs_resident && input.observed_rows > 0ULL) {
        dec.mode = AqeScanMorselChoice::WholeResident;
        dec.morsel_rows = input.observed_rows;
        dec.aqe_switched_to_resident_passthrough = true;
        const std::string hr_label =
            (input.live_headroom_bytes == plan::MemoryBoundedPolicy::kHeadroomUnknown)
                ? std::string("unknown")
                : std::to_string(input.live_headroom_bytes);
        emit_scan_trigger(
            "StreamingRowGroup", "WholeResident",
            "AqeReason::LiveVramHeadroom (resident_store_passthrough; headroom=" + hr_label +
                (input.has_explicit_tight_budget ? "; tight_budget=1)" : "; tight_budget=0)"));
        return dec;
    }

    // Path 2: Plan-authorized whole compressed TZDB store read including cold-column upload
    // (StreamingRowGroup -> WholeCompressedColdLoad). Strictly distinct from warm-only
    // passthrough: never claims warm residency and requires separate policy authorization,
    // genuine TZDB cold columns, bounded non-overflowing upper-bound cold bytes, no explicit
    // tight budget, measured live headroom exceeding cold bytes, and live VRAM fit.
    const bool hr_known = (input.live_headroom_bytes != plan::MemoryBoundedPolicy::kHeadroomUnknown);
    const bool cold_bytes_valid =
        input.cold_upload_bytes_known && input.cold_upload_bytes > 0ULL &&
        input.cold_upload_bytes < std::numeric_limits<uint64_t>::max();
    if (!tight_hr && hr_known && !input.has_explicit_tight_budget &&
        input.is_resident_store_source && input.is_tzdb_store_source &&
        !input.all_outputs_resident && input.has_cold_tzdb_columns &&
        input.policy.allow_whole_compressed_store_cold_load &&
        cold_bytes_valid && input.cold_upload_fits_vram &&
        input.cold_upload_bytes < input.live_headroom_bytes &&
        input.observed_rows > 0ULL) {
        dec.mode = AqeScanMorselChoice::WholeCompressedColdLoad;
        dec.morsel_rows = input.observed_rows;
        dec.aqe_switched_to_compressed_cold_load = true;
        emit_scan_trigger(
            "StreamingRowGroup", "WholeCompressedColdLoad",
            "AqeReason::LiveVramHeadroom (compressed_store_cold_load; cold_bytes=" +
                std::to_string(input.cold_upload_bytes) + "; headroom=" +
                std::to_string(input.live_headroom_bytes) + ")");
        return dec;
    }

    // Path 3: Plan-authorized whole filtered compressed store scan
    // (StreamingRowGroup -> WholeFilteredCompressedScan). Strictly distinct from unfiltered
    // warm passthrough and unfiltered cold-load: evaluates pushed predicates/masks on GPU in
    // ExecuteStoreScanOrFilterCore once, requiring separate policy authorization, live residency
    // and cold-upload measurements across both projected and filter-only columns, bounded live
    // eval/mask/selected-output memory, and store-cap + headroom fit for any cold TZDB columns.
    const bool eval_bytes_valid =
        input.filtered_eval_bytes_known && input.filtered_eval_bytes > 0ULL &&
        input.filtered_eval_bytes < std::numeric_limits<uint64_t>::max();
    const bool filtered_warm_ok =
        input.all_filtered_scan_cols_resident && !input.has_cold_filtered_scan_tzdb_columns &&
        input.filtered_eval_bytes <= input.live_headroom_bytes / 2ULL;
    const bool filtered_cold_ok =
        !input.all_filtered_scan_cols_resident && input.has_cold_filtered_scan_tzdb_columns &&
        !input.has_explicit_tight_budget && input.is_tzdb_store_source &&
        cold_bytes_valid && input.cold_upload_fits_vram &&
        input.cold_upload_bytes < input.live_headroom_bytes &&
        input.filtered_eval_bytes <= (input.live_headroom_bytes - input.cold_upload_bytes) / 2ULL;
    if (!tight_hr && hr_known && input.is_resident_store_source &&
        input.policy.allow_whole_filtered_compressed_scan &&
        eval_bytes_valid && input.observed_rows > 0ULL &&
        (filtered_warm_ok || filtered_cold_ok)) {
        const uint64_t cold_used = filtered_cold_ok ? input.cold_upload_bytes : 0ULL;
        dec.mode = AqeScanMorselChoice::WholeFilteredCompressedScan;
        dec.morsel_rows = input.observed_rows;
        dec.aqe_switched_to_filtered_compressed_scan = true;
        dec.filtered_scan_cold_load_authorized = filtered_cold_ok;
        emit_scan_trigger(
            "StreamingRowGroup", "WholeFilteredCompressedScan",
            "AqeReason::LiveVramHeadroom (filtered_compressed_store_scan; " +
                std::string(filtered_warm_ok ? "all_warm=1; " : "all_warm=0; ") +
                "cold_bytes=" + std::to_string(cold_used) +
                "; eval_bytes=" + std::to_string(input.filtered_eval_bytes) +
                "; headroom=" + std::to_string(input.live_headroom_bytes) + ")");
        return dec;
    }

    if (!input.policy.allow_morsel_chunking) {
        throw GpuVramBudgetExceeded(
            1ULL, 0ULL,
            std::string(OwnerTag(OwnerComponent::AqeRuntime)) +
                (tight_hr
                     ? " live VRAM headroom exhausted (0 bytes) and "
                       "AqeFallbackPolicy::allow_morsel_chunking is false; "
                       "no authorized safe scan mode"
                     : " streaming scan cannot switch to WholeResident, WholeCompressedColdLoad, "
                       "or WholeFilteredCompressedScan without authorized policy and live fit, "
                       "and AqeFallbackPolicy::allow_morsel_chunking is false; "
                       "no authorized safe scan mode"));
    }

    dec.mode = AqeScanMorselChoice::StreamingRowGroup;
    dec.morsel_rows = select_safe_chunk_rows();
    return dec;
}

void AqeRuntimeDriver::RecordScanTrigger(
    const AqeTriggerRecord &rec,
    GpuProfileCollector *profile_opt,
    AqeRuntimeDriver *driver_opt) {
    if (driver_opt != nullptr) {
        driver_opt->RecordTrigger(rec);
        if (profile_opt != nullptr && profile_opt != driver_opt->profile_opt_) {
            profile_opt->RecordAqeTrigger(rec);
        }
    } else if (profile_opt != nullptr) {
        profile_opt->RecordAqeTrigger(rec);
    }
}

AqeScanDeclineDecision AqeRuntimeDriver::AuthorizeScanSingleShotDecline(
    const AqeScanDeclineInput &input,
    GpuProfileCollector *profile_opt,
    AqeRuntimeDriver *driver_opt) {
    const std::string detail = input.detail.empty() ? std::string("unspecified") : input.detail;
    if (input.decline_reason == AqeScanDeclineReason::StaticPlanViolation) {
        throw InternalException(
            "%s scan single-shot static plan precondition violated (%s); refusing runtime downgrade",
            OwnerTag(OwnerComponent::PlannerLower), detail);
    }
    if (input.rows_already_emitted || input.scan_already_started ||
        input.decline_reason == AqeScanDeclineReason::FailedAfterScanStarted) {
        throw InternalException(
            "%s scan single-shot declined after scan work or row emission started (%s); "
            "refusing second scan",
            OwnerTag(OwnerComponent::ExecutorExec), detail);
    }
    if (!input.switched_from_streaming ||
        input.decline_reason != AqeScanDeclineReason::LiveStoreRejectedBeforeRows) {
        throw InternalException(
            "%s unauthorized scan single-shot downgrade (%s)",
            OwnerTag(OwnerComponent::AqeRuntime), detail);
    }
    if (!input.policy.allow_morsel_chunking) {
        throw GpuVramBudgetExceeded(
            1ULL, 0ULL,
            std::string(OwnerTag(OwnerComponent::AqeRuntime)) +
                " live store scan rejected before rows (" + detail +
                ") and AqeFallbackPolicy::allow_morsel_chunking is false; "
                "no authorized safe scan mode");
    }

    AqeScanDeclineDecision dec;
    dec.authorized_mode = AqeScanMorselChoice::StreamingRowGroup;
    const uint64_t base_rows =
        (input.fallback_morsel_rows > 0ULL) ? input.fallback_morsel_rows : kAqeRowGroupRows;
    const bool zero_hr = (input.live_headroom_bytes == 0ULL);
    dec.morsel_rows = zero_hr ? std::min<uint64_t>(base_rows, kAqeRowGroupRows) : base_rows;

    const char *from_label =
        (input.attempted_mode == AqeScanMorselChoice::WholeCompressedColdLoad)
            ? "WholeCompressedColdLoad"
            : ((input.attempted_mode == AqeScanMorselChoice::WholeFilteredCompressedScan)
                   ? "WholeFilteredCompressedScan"
                   : "WholeResident");
    dec.has_trigger = true;
    dec.trigger = MakeAqeTrigger(
        input.stage_id, "LiveScanDecline", from_label, "StreamingRowGroup",
        input.observed_rows, input.observed_rows,
        "AqeReason::LiveScanDecline (" + detail +
            "; new_mode=StreamingRowGroup; morsel_rows=" +
            std::to_string(dec.morsel_rows) + ")");
    RecordScanTrigger(dec.trigger, profile_opt, driver_opt);
    return dec;
}

AqeSchedulerSelectDecision AqeRuntimeDriver::SelectActiveScheduler(
    const AqeSchedulerSelectInput &in, GpuProfileCollector *profile_opt,
    AqeRuntimeDriver *driver_opt) {
    AqeSchedulerSelectDecision dec;
    auto emit = [&](const char *k, const char *f, const char *t, const std::string &det) {
        dec.has_trigger = true;
        dec.trigger = MakeAqeTrigger(in.stage_id, k, f, t, in.measured_input_rows, in.measured_input_rows, det);
        RecordScanTrigger(dec.trigger, profile_opt, driver_opt);
    };
    auto reject = [&](const std::string &r) {
        if (in.policy == TenzzaSchedulerPolicy::GPU) {
            dec.is_gpu_policy_fallback = true; dec.reason = r;
            emit("SchedulerFallback", "GpuScheduler", "CpuScheduler", r);
        }
        return dec;
    };
    if (in.policy == TenzzaSchedulerPolicy::CPU) return dec;
    if (in.has_forced_variant) return reject(std::string(OwnerTag(OwnerComponent::AqeRuntime)) + " forced_variant_requested");
    if (in.static_route == GpuSchedulerRouteKind::CpuOnly) {
        return reject(!in.static_ineligible_reason.empty()
                          ? in.static_ineligible_reason
                          : std::string(OwnerTag(OwnerComponent::OptimizerRoute)) + " ineligible_plan_shape");
    }
    if (!in.gpu_scheduler_available) return reject(std::string(OwnerTag(OwnerComponent::AqeRuntime)) + " gpu_scheduler_unavailable");
    if (!in.is_tzdb_source) return reject(std::string(OwnerTag(OwnerComponent::AqeRuntime)) + " non_tzdb_source");
    if (in.policy == TenzzaSchedulerPolicy::GPU) {
        dec.active = ActiveSchedulerKind::GpuScheduler; dec.effective_route = in.static_route;
        emit("SchedulerSelect", "CpuScheduler", "GpuScheduler", "explicit_gpu_scheduler_policy");
        return dec;
    }
    const bool known = (in.live_effective_budget_bytes > 0ULL);
    const bool cold_ooc = !in.all_cols_resident_in_store && known && (in.cold_col_bytes > in.live_store_headroom_bytes);
    const bool tight_spill = (in.static_route == GpuSchedulerRouteKind::GpuSpillAgg) && !in.all_cols_resident_in_store &&
                             known && (in.has_explicit_tight_budget || in.live_effective_budget_bytes <= (512ULL << 20));
    if (cold_ooc || tight_spill) {
        dec.active = ActiveSchedulerKind::GpuScheduler; dec.effective_route = in.static_route;
        emit("SchedulerSelect", "CpuScheduler", "GpuScheduler",
             cold_ooc ? ("auto_ooc_cold=" + std::to_string(in.cold_col_bytes) + ">hr=" + std::to_string(in.live_store_headroom_bytes))
                      : "auto_tight_vram_spill_agg");
    }
    return dec;
}

void AqeRuntimeDriver::RecordTrigger(const AqeTriggerRecord &rec) {
    triggers_.push_back(rec);
    if (profile_opt_ != nullptr) profile_opt_->RecordAqeTrigger(rec);
}

void AqeRuntimeDriver::EmitStatsFeedback(const AqeBreakerObservation &actual) {
    if (!actual.is_measured_actual || stats_feedback_sink_ == nullptr) return;
    if (!actual.table_hash || !actual.stage_fingerprint) return;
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

    EmitStatsFeedback(actual);

    const uint64_t live_free = (actual.live_free_vram_bytes > 0ULL)
                                   ? actual.live_free_vram_bytes
                                   : actual.base.live_vram_headroom_bytes;
    const char *cur_label = (breaker.kind == PipelineBreakerKind::HashJoinBuild)
                                ? JoinStrategyLabel(actual.current_join_strategy)
                                : AggStrategyLabel(actual.current_agg_strategy);
    auto push_trig = [&](const char *kind, const std::string &from_s, const std::string &to_s,
                         uint64_t ref_rows, uint64_t act_rows, const std::string &reason) {
        const AqeTriggerRecord rec = MakeAqeTrigger(
            breaker.producer_stage_id, kind, from_s, to_s, ref_rows, act_rows, reason);
        RecordTrigger(rec);
        outcome_out.triggers.push_back(rec);
    };

    // Step 1: Validate explicit caller-proposed transitions fail-closed against `policy` & tier.
    if (actual.has_proposed_join_strategy || actual.has_proposed_agg_strategy ||
        actual.propose_side_swap || actual.propose_runtime_sip_toggle) {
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
            push_trig("unauthorized_transition_rejected", cur_label, cur_label,
                      0ULL, actual.base.actual_rows, violation);
            outcome_out.authorization_rejected = true;
            outcome_out.decision.replan_required = false;
            outcome_out.decision.reason = violation;
            if (actual.strict_invariant_check) {
                throw InternalException("[AqeRuntime] unauthorized strategy transition: %s", violation);
            }
            return false;
        }

        // Gate HashAggregate -> HashGroupedPartitioned strictly on live measured VRAM pressure.
        if (breaker.kind == PipelineBreakerKind::HashAggregate &&
            candidate.agg_strategy_changed &&
            candidate.target_agg_strategy == AggStrategy::HashGroupedPartitioned) {
            const bool known_free =
                (live_free > 0ULL && live_free != std::numeric_limits<uint64_t>::max());
            const uint64_t mem_bytes = actual.base.actual_bytes;
            const bool tight_headroom =
                known_free && (live_free < plan::MemoryBoundedPolicy::kTightHeadroom4GiB ||
                               mem_bytes > live_free / 2ULL);
            const bool vram_trigger_hit =
                (policy.vram_trigger_bytes > 0ULL && mem_bytes > policy.vram_trigger_bytes);
            if (!tight_headroom && !vram_trigger_hit) return false;
        }

        outcome_out = candidate;
        if (outcome_out.decision.replan_required) {
            std::string from_lbl(cur_label);
            std::string to_lbl((breaker.kind == PipelineBreakerKind::HashJoinBuild)
                                   ? JoinStrategyLabel(outcome_out.target_join_strategy)
                                   : AggStrategyLabel(outcome_out.target_agg_strategy));
            if (breaker.kind == PipelineBreakerKind::HashJoinBuild &&
                outcome_out.decision.swap_join_build_side && !outcome_out.join_strategy_changed) {
                from_lbl = std::string(cur_label) + (actual.current_swap_join_sides ? ":lhs_build" : ":rhs_build");
                to_lbl = std::string(cur_label) + (actual.current_swap_join_sides ? ":rhs_build" : ":lhs_build");
            } else if (outcome_out.toggle_runtime_sip && !outcome_out.join_strategy_changed &&
                       !outcome_out.agg_strategy_changed && !outcome_out.decision.swap_join_build_side) {
                from_lbl = actual.current_use_sip_bloom ? "sip_enabled" : "sip_disabled";
                to_lbl = outcome_out.target_use_sip_bloom ? "sip_enabled" : "sip_disabled";
            }
            outcome_out.decision.reason = "policy_authorized_transition";
            push_trig("authorized_replan", from_lbl, to_lbl, 0ULL, actual.base.actual_rows,
                      outcome_out.decision.reason);
        }
        return outcome_out.decision.replan_required;
    }

    // Step 2: Measured-only breaker-localized adaptation strictly within `policy` & tier.
    std::vector<AqeTriggerRecord> pending_triggers;
    auto defer_trig = [&](const char *kind, const std::string &from_s, const std::string &to_s,
                          uint64_t ref_rows, uint64_t act_rows, const std::string &reason) {
        pending_triggers.push_back(MakeAqeTrigger(
            breaker.producer_stage_id, kind, from_s, to_s, ref_rows, act_rows, reason));
    };
    const uint64_t row_trigger = std::max<uint64_t>(policy.row_count_trigger, 65536ULL);
    const bool card_blowup = (actual.base.actual_rows > row_trigger);
    const bool vram_pressure =
        (live_free > 0ULL && live_free != std::numeric_limits<uint64_t>::max() &&
         actual.base.actual_bytes > 0ULL && actual.base.actual_bytes > live_free / 2ULL) ||
        (policy.vram_trigger_bytes > 0ULL && actual.base.actual_bytes > policy.vram_trigger_bytes);
    const bool heavy_skew = (actual.skew_ratio >= 8.0);

    if (breaker.kind == PipelineBreakerKind::HashJoinBuild) {
        if (policy.allow_side_swap && !actual.current_swap_join_sides &&
            (card_blowup || actual.skew_ratio >= 4.0)) {
            outcome_out.decision.swap_join_build_side = true;
            outcome_out.decision.replan_required = true;
            outcome_out.decision.reason = "join_build_cardinality_or_skew_side_swap";
            defer_trig("join_side_swap",
                       std::string(cur_label) + ":rhs_build",
                       std::string(cur_label) + ":lhs_build",
                       0ULL, actual.base.actual_rows, outcome_out.decision.reason);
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
            defer_trig("join_strategy_switch", cur_label,
                       JoinStrategyLabel(JoinStrategy::HashJoinPartitioned),
                       0ULL, actual.base.actual_rows, outcome_out.decision.reason);
        }
        if (policy.allow_runtime_sip) {
            if (actual.current_use_sip_bloom && actual.measured_bloom_pass_ratio > 0.85) {
                outcome_out.toggle_runtime_sip = true;
                outcome_out.target_use_sip_bloom = false;
                outcome_out.decision.replan_required = true;
                outcome_out.decision.reason = "sip_bloom_pass_ratio_too_high_disable";
                defer_trig("runtime_sip_toggle", "sip_enabled", "sip_disabled",
                           0ULL, actual.base.actual_rows, outcome_out.decision.reason);
            } else if (execution_tier_ == ExecutionTier::Tier2Spec &&
                       !actual.current_use_sip_bloom && actual.base.actual_rows > 0ULL &&
                       actual.base.actual_rows <= 262144ULL &&
                       actual.measured_bloom_pass_ratio > 0.0 &&
                       actual.measured_bloom_pass_ratio <= 0.35) {
                outcome_out.toggle_runtime_sip = true;
                outcome_out.target_use_sip_bloom = true;
                outcome_out.decision.replan_required = true;
                outcome_out.decision.reason = "sip_bloom_compact_build_enable";
                defer_trig("runtime_sip_toggle", "sip_disabled", "sip_enabled",
                           0ULL, actual.base.actual_rows, outcome_out.decision.reason);
            }
        }
    } else if (breaker.kind == PipelineBreakerKind::HashAggregate) {
        const bool ndv_blowup =
            (actual.actual_ndv > 65536ULL) &&
            (policy.row_count_trigger == 0ULL || actual.actual_ndv > policy.row_count_trigger);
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
                defer_trig("agg_strategy_escalation", cur_label, AggStrategyLabel(target),
                           0ULL, actual.base.actual_rows, outcome_out.decision.reason);
            }
        }
    }

    if (vram_pressure && policy.allow_morsel_chunking && actual.current_morsel_rows > kAqeRowGroupRows) {
        const uint64_t next_morsel = HalveMorselRowsAligned(actual.current_morsel_rows);
        if (next_morsel < actual.current_morsel_rows) {
            outcome_out.decision.recommended_morsel_rows = next_morsel;
            outcome_out.decision.replan_required = true;
            if (outcome_out.decision.reason.empty()) {
                outcome_out.decision.reason = "vram_pressure_morsel_shrink";
            }
            defer_trig("vram_pressure_morsel_shrink",
                       "morsel_" + std::to_string(actual.current_morsel_rows),
                       "morsel_" + std::to_string(next_morsel),
                       actual.current_morsel_rows, next_morsel, "vram_pressure_morsel_shrink");
        }
    }

    std::string final_violation;
    if (!IsAuthorizedTransition(policy, actual, outcome_out, final_violation, execution_tier_)) {
        outcome_out.authorization_rejected = true;
        outcome_out.decision = AqeRuntimeDecision();
        outcome_out.decision.reason = final_violation;
        outcome_out.join_strategy_changed = false;
        outcome_out.target_join_strategy = actual.current_join_strategy;
        outcome_out.agg_strategy_changed = false;
        outcome_out.target_agg_strategy = actual.current_agg_strategy;
        outcome_out.toggle_runtime_sip = false;
        outcome_out.target_use_sip_bloom = actual.current_use_sip_bloom;
        if (actual.strict_invariant_check) {
            throw InternalException("[AqeRuntime] unauthorized strategy transition: %s", final_violation);
        }
        return false;
    }
    for (size_t i = 0u; i < pending_triggers.size(); ++i) {
        RecordTrigger(pending_triggers[i]);
        outcome_out.triggers.push_back(pending_triggers[i]);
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
        }
    }
    AqeReplanOutcome outcome;
    const bool replanned = EvaluateBreakerReplan(breaker, policy, obs, outcome);
    decision_out = outcome.decision;
    return replanned;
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
    uint64_t cur_morsel_rows = (cfg.initial_morsel_rows > 0ULL)
                                   ? RoundDownToRowGroup(cfg.initial_morsel_rows, min_rows)
                                   : min_rows;

    auto handle_overflow = [&](uint32_t attempt, uint64_t req_bytes, uint64_t budget_bytes,
                               const std::string &reason, const std::string &abort_msg,
                               const std::string &fallback_what) {
        if (cleanup_temp_bufs_fn) cleanup_temp_bufs_fn();
        res.last_required_bytes = req_bytes;
        ReclaimNativeVram(cfg.device_id, req_bytes);
        const uint64_t next_rows = HalveMorselRowsAligned(cur_morsel_rows, min_rows);
        const bool can_retry =
            !cfg.is_indivisible_breaker && (attempt < max_retries) && (next_rows < cur_morsel_rows);
        const AqeTriggerRecord rec = MakeAqeTrigger(
            cfg.stage_id, can_retry ? "vram_overflow_morsel_halve" : "vram_budget_exceeded",
            "morsel_" + std::to_string(cur_morsel_rows),
            can_retry ? ("morsel_" + std::to_string(next_rows)) : "abort_fail_fast",
            cur_morsel_rows, next_rows, reason);
        RecordTrigger(rec);
        if (!can_retry) {
            if (profile_opt_ != nullptr) profile_opt_->RecordHostFallbackReason(fallback_what);
            throw GpuVramBudgetExceeded(req_bytes, budget_bytes, abort_msg);
        }
        cur_morsel_rows = next_rows;
    };

    for (uint32_t attempt = 0u; attempt <= max_retries; ++attempt) {
        res.attempts = attempt + 1u;
        res.final_morsel_rows = cur_morsel_rows;
        try {
            attempt_fn(cur_morsel_rows, attempt);
            res.succeeded = true;
            return res;
        } catch (const InterruptException &) {
            if (cleanup_temp_bufs_fn) cleanup_temp_bufs_fn();
            throw;
        } catch (const GpuVramBudgetExceeded &vram_ex) {
            const uint64_t budget =
                (vram_ex.BudgetBytes() > 0ULL) ? vram_ex.BudgetBytes() : cfg.effective_budget_bytes;
            const bool can_r = !cfg.is_indivisible_breaker && (attempt < max_retries) &&
                               (HalveMorselRowsAligned(cur_morsel_rows, min_rows) < cur_morsel_rows);
            const std::string rsn = cfg.is_indivisible_breaker
                                        ? "indivisible_pipeline_breaker_exceeds_vram_budget"
                                        : (can_r ? "rowgroup_aligned_morsel_halve_retry"
                                                 : "morsel_floor_or_max_retries_exhausted");
            handle_overflow(attempt, vram_ex.RequiredBytes(), budget, rsn,
                            cfg.stage_label.empty() ? rsn : cfg.stage_label, vram_ex.what());
        } catch (const OutOfMemoryException &oom_ex) {
            const uint64_t req =
                (cfg.effective_budget_bytes > 0ULL) ? (cfg.effective_budget_bytes + 1ULL) : 1ULL;
            handle_overflow(attempt, req, cfg.effective_budget_bytes, oom_ex.what(),
                            oom_ex.what(), oom_ex.what());
        } catch (...) {
            if (cleanup_temp_bufs_fn) cleanup_temp_bufs_fn();
            throw;
        }
    }
    throw GpuVramBudgetExceeded(res.last_required_bytes, cfg.effective_budget_bytes,
                                "AqeOverflowRetry exhausted");
}

void AqeRuntimeDriver::HandleJoinSkewVramBudgetExceeded(
    uint64_t observed_rows, uint64_t required_bytes, uint64_t live_headroom_bytes,
    uint32_t observed_max_chain, uint32_t stage_id,
    GpuProfileCollector *profile_opt, AqeRuntimeDriver *driver_opt) {
    const bool hr_known = (live_headroom_bytes != plan::MemoryBoundedPolicy::kHeadroomUnknown);
    const uint64_t budget = hr_known ? live_headroom_bytes : 0ULL;
    const uint64_t req = (required_bytes > 0ULL) ? required_bytes : (budget + 1ULL);
    const std::string detail =
        "join_skew_output_exceeds_vram_budget (rows=" + std::to_string(observed_rows) +
        ", req_bytes=" + std::to_string(req) + ", headroom=" + std::to_string(budget) +
        ", max_chain=" + std::to_string(observed_max_chain) + ")";
    const AqeTriggerRecord rec = MakeAqeTrigger(
        stage_id, "join_skew_vram_budget_guard", "JoinSkewMergePath", "CpuFallbackOrAbort",
        observed_rows, observed_rows, detail);
    RecordScanTrigger(rec, profile_opt, driver_opt);
    throw GpuVramBudgetExceeded(
        req, budget, std::string(OwnerTag(OwnerComponent::AqeRuntime)) + " " + detail);
}

} // namespace tenzza
} // namespace duckdb
