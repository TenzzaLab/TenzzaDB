// SPDX-License-Identifier: Apache-2.0
// Internal shared descriptors & AOT GPU kernel launchers for Whole-Stage E5 JIT finalization,
// 8K-row multi-CTA strided N-key NDV sampling, and dictionary-coded key string materialization.
#pragma once

#include "fused_agg_jit.hpp"
#include "runtime/gpu_compat.hpp"

#include <cstdint>

namespace tenzza::jit::detail {

inline constexpr uint32_t kFusedEmptyRow = 0xFFFFFFFFu;
inline constexpr uint64_t kFusedEmptyKey64 = 0xFFFFFFFFFFFFFFFFULL;
inline constexpr uint32_t kFusedSampleHtSlots = 16384u;
inline constexpr uint64_t kFusedSampleTargetRows = 8192ULL;

struct FusedFinalAggDesc {
    uint8_t agg_op;
    uint8_t input_dtype;
    uint8_t dst_dtype;
    uint8_t is_int_avg;
    void *dst_data;
    uint64_t *dst_valid;
};

struct FusedFinalKeyDesc {
    uint8_t dtype;
    uint8_t val_bits;
    uint8_t bit_offset;
    uint8_t has_null_bit;
    uint8_t null_bit_pos;
    uint8_t has_bias;
    uint8_t is_dict_code;
    uint8_t single_direct;
    uint64_t bias_u64;
    void *dst_data;
    uint64_t *dst_valid;
};

struct FusedA0FinalPlan {
    FusedFinalAggDesc aggs[kFusedMaxUngroupedAggs];
    uint32_t num_aggs;
};

struct FusedBFinalPlan {
    FusedFinalKeyDesc keys[kFusedMaxGroupedKeys];
    FusedFinalAggDesc aggs[kFusedMaxGroupedAggs];
    FusedAggSoaDev soa;
    uint32_t num_keys;
    uint32_t num_aggs;
    uint8_t has_out_keys;
    uint8_t key_is_128;
    uint8_t _pad[2];
};

struct FusedSampleKeyArg {
    FusedColStorageKind storage_kind;
    uint8_t dtype;
    uint8_t has_nulls;
    uint8_t fixed_width;
    FusedFlatColArg flat;
    FusedCompColArg comp;
};

struct FusedSamplePlan {
    uint32_t num_keys;
    uint32_t _pad;
    FusedSampleKeyArg keys[kFusedMaxGroupedKeys];
};

struct FusedDictKeyMeta {
    const uint8_t *d_dict_bytes = nullptr;
    const uint32_t *d_dict_off = nullptr;
    const uint32_t *d_dict_len = nullptr;
    uint32_t dict_cardinality = 0u;
    uint8_t code_zero_is_empty = 0u; // 1 for VARCHAR_DICT_REF, 0 for VARCHAR_DICT_TRANSIENT
    uint8_t active = 0u;
    uint8_t _pad[2]{};
};

struct FusedDictKeyStatusDev {
    uint32_t any_null;
    uint32_t _pad;
    unsigned long long total_bytes;
};

struct FusedSampleNdvOutcome {
    bool ok = false;
    bool high_card = false;
    uint64_t est_ndv = 0ULL;
};

void LaunchFusedA0Finalize(hipStream_t stream,
                           const FusedA0FinalPlan *d_fplan,
                           const FusedA0Partial *d_partials,
                           uint32_t num_blocks,
                           uint32_t *d_any_null,
                           uint32_t *d_overflow);

void LaunchFusedBCountOccupied(hipStream_t stream, uint32_t grid,
                               const uint64_t *d_ht_k0,
                               const uint32_t *d_ht_rep,
                               uint64_t ht_cap, uint32_t extra_slots, uint8_t key_is_128,
                               uint32_t *d_count);

void LaunchFusedBCompactSlots(hipStream_t stream, uint32_t grid,
                              const uint64_t *d_ht_k0,
                              const uint32_t *d_ht_rep,
                              uint64_t ht_cap, uint32_t extra_slots, uint8_t key_is_128,
                              uint32_t *d_occ_slots, uint32_t *d_cursor);

void LaunchFusedBFinalizeFromSlots(hipStream_t stream, uint32_t grid,
                                   const FusedBFinalPlan *d_fplan,
                                   const uint32_t *d_occ_slots,
                                   const uint64_t *d_ht_k0,
                                   const uint64_t *d_ht_k1,
                                   const uint64_t *d_ht_k2,
                                   const uint32_t *d_ht_rep,
                                   uint64_t ht_cap, uint64_t out_groups,
                                   uint32_t *d_rep_out,
                                   uint32_t *d_key_null,
                                   uint32_t *d_agg_null,
                                   uint32_t *d_overflow);

void LaunchFusedSampleKeysNdv(hipStream_t stream,
                              const FusedSamplePlan *d_plan,
                              const uint64_t *d_global_filter,
                              uint64_t num_rows,
                              uint32_t *d_ht,
                              uint32_t *d_out);

void LaunchFusedDictKeyLens(hipStream_t stream, uint32_t grid,
                            const uint32_t *d_codes, uint64_t out_groups,
                            const uint32_t *d_dict_off, const uint32_t *d_dict_len,
                            uint32_t dict_cardinality, uint8_t code_zero_is_empty,
                            uint32_t *d_lens_scan, uint32_t *d_out_lens,
                            FusedDictKeyStatusDev *d_status);

void LaunchFusedDictKeyCopy(hipStream_t stream, uint32_t grid,
                            const uint32_t *d_codes, uint64_t out_groups,
                            const uint8_t *d_dict_bytes, const uint32_t *d_dict_off,
                            const uint32_t *d_lens_scan, const uint32_t *d_out_offs,
                            uint32_t dict_cardinality, uint8_t code_zero_is_empty,
                            uint8_t *d_out_data);

// Evaluates host NDV decision from 8K-sample output counters [valid, dist, f1, f2, ovf, fb].
FusedSampleNdvOutcome EvaluateSampleNdvCounters(const uint32_t h_res[6]);

} // namespace tenzza::jit::detail
