// SPDX-License-Identifier: Apache-2.0
// Pure host C++20/C++23 Aggregation Sink Bricks for Modular StageIR JIT:
//   - UngroupedReduceSink (StageKind::AGG_UNGROUPED, StageAggMode::UNGROUPED_A0)
//   - SmemHashAggSink     (StageKind::AGG_GROUPED,   StageAggMode::SMEM_HASH)
//   - GlobalHashAggSink   (StageKind::AGG_GROUPED,   StageAggMode::GLOBAL_HASH)
//   - DirectArrayAggSink  (StageKind::AGG_GROUPED,   StageAggMode::DIRECT_ARRAY)
// Bit-for-bit ABI compatible with FusedA0Partial, FusedAggSoaDev, and FusedFinalKeyDesc
// in fused_agg_finalize.hip. Zero CUDA/HIP/Metal runtime headers.
#pragma once

#include "expr/jit_codegen/stage_bricks_core.hpp"
#include "expr/jit_codegen/stage_emitter.hpp"
#include "expr/jit_codegen/stage_ir.hpp"

#include <cstdint>
#include <string>

namespace tenzza::jit {

inline constexpr uint32_t kStageEmptyRow = 0xFFFFFFFFu;
inline constexpr uint32_t kStageClaimingRow = 0xFFFFFFFEu;
inline constexpr uint64_t kStageEmptyKey64 = 0xFFFFFFFFFFFFFFFFULL;

// Per-block partial aggregate state for UngroupedReduceSink (32B, matches FusedA0Partial).
struct StageA0Partial {
    uint64_t u0 = 0ULL;
    uint64_t u1 = 0ULL;
    uint64_t u2 = 0ULL;
    uint64_t u3 = 0ULL;
};
static_assert(sizeof(StageA0Partial) == 32u, "StageA0Partial ABI size");

// Per-aggregate global hash-table SoA pointers (matches FusedAggSoaSlotPtrs).
struct StageAggSoaSlotPtrs {
    uint64_t *u64_a = nullptr;
    uint64_t *u64_b = nullptr;
    uint64_t *u64_c = nullptr;
    uint64_t *u64_d = nullptr;
    double *f64_a = nullptr;
};
static_assert(sizeof(StageAggSoaSlotPtrs) == 40u, "StageAggSoaSlotPtrs ABI size");

// Grouped SoA device descriptor for up to 16 aggregates per kernel chunk (matches FusedAggSoaDev).
struct StageAggSoaDev {
    StageAggSoaSlotPtrs ptrs[kStageMaxGroupedAggs]{};
};
static_assert(sizeof(StageAggSoaDev) == 640u, "StageAggSoaDev ABI size");

// Per-sub-sink device table descriptor for MultiSink (ROLLUP / CUBE / GROUPING SETS).
struct StageMultiSubSinkDev {
    uint64_t *d_ht_k0 = nullptr;
    uint64_t *d_ht_k1 = nullptr;
    uint64_t *d_ht_k2 = nullptr;
    uint32_t *d_ht_rep = nullptr;
    const StageAggSoaDev *d_soa = nullptr;
    StageA0Partial *d_partials = nullptr;
    uint64_t ht_cap = 0ULL;
    uint64_t direct_min_key = 0ULL;
    uint64_t direct_range = 0ULL;
    uint32_t extra_slots = 0u;
    uint32_t _pad = 0u;
};
static_assert(sizeof(StageMultiSubSinkDev) == 80u, "StageMultiSubSinkDev ABI size");

struct StageMultiSinkDev {
    StageMultiSubSinkDev sinks[kStageMaxMultiSinks]{};
};
static_assert(sizeof(StageMultiSinkDev) == 640u, "StageMultiSinkDev ABI size");

// FusedFinalKeyDesc-compatible metadata for each packed grouped key field.
struct StageKeyPackField {
    int32_t dtype = TENZZA_DTYPE_I64;
    uint8_t val_bits = 0u;            // 1..64 (or 128 for 1-key I128 / ShortStrKey128)
    uint8_t bit_offset = 0u;          // Bit offset in packed words (0..63 / 0..127 / 0..191)
    uint8_t has_null_bit = 0u;        // 1 iff validity bit (1=valid, 0=null) packed in key words
    uint8_t null_bit_pos = 0u;        // Bit position of validity bit in key words
    uint8_t has_bias = 0u;            // 1 iff integer stored biased by bias_u64
    uint8_t is_dict_code = 0u;        // 1 iff uint32_t DictCodeU32 (0xFFFFFFFFu = NULL)
    uint8_t is_short_str128 = 0u;     // 1 iff 15-byte inline ShortStrKey128 VARCHAR key
    uint8_t single_direct = 0u;       // 1 iff num_keys==1 && key_words==1 (ht_cap+1 null slot)
    uint8_t requires_rep_gather = 0u; // 1 iff F32/F64 key must be gathered via d_ht_rep to preserve negative zero
    uint64_t bias_u64 = 0ULL;

    bool operator==(const StageKeyPackField &) const = default;
};

// Packed grouped key layout across 1 (64b), 2 (128b + 8b nmask in header), or 3 (192b) words.
// Finalization contract for J3b:
//   - fused_finalize_compat == 1u iff key_words <= 2u, no key is I128, and no key has
//     requires_rep_gather == 1u (F32/F64). Such plans can unpack keys directly with
//     FusedBFinalizeFromSlotsKernel in fused_agg_finalize.hip.
//   - fused_finalize_compat == 0u requires extended J3b finalization: rep-row gather for
//     F32/F64 keys (preserving negative zero bit-exactness while grouping signed zeros
//     together), 1-key I128 unpack from (d_ht_k1, d_ht_k2), or 3-word 192-bit unpack.
struct StageKeyPackPlan {
    uint8_t num_keys = 0u;
    uint8_t key_words = 0u;             // 1, 2, or 3
    uint8_t key_is_128 = 0u;            // 1 iff key_words == 2 (matches FusedBFinalPlan.key_is_128)
    uint8_t key_has_nulls = 0u;         // 1 iff nullable keys are tracked
    uint8_t single_direct = 0u;         // 1 iff num_keys == 1 && key_words == 1
    uint8_t extra_slots = 0u;           // Extra sentinel/null slots appended past ht_cap
    uint8_t fused_finalize_compat = 0u; // 1 iff directly compatible with fused_agg_finalize.hip
    uint8_t _pad = 0u;
    uint16_t total_bits = 0u;
    StageKeyPackField fields[kStageMaxKeys]{};

    bool operator==(const StageKeyPackPlan &) const = default;
};

struct StageDirectSmemPlan {
    uint32_t replicas = 0u;
    uint32_t stride_slots = 0u;
    uint32_t dyn_smem_bytes = 0u;
};

struct StageSmemHashPlan {
    uint32_t replicas = 0u;
    uint32_t smem_cap = 0u;
    uint32_t stride_slots = 0u;
    uint32_t dyn_smem_bytes = 0u;
};

// Returns 64-bit SMEM pool words per slot across all aggregates (0 if COUNT_DISTINCT present).
uint32_t StageAggSmemWords(const StageSinkSpec &sink) noexcept;

// Plans 8x/4x/1x replicated dynamic SMEM pre-agg for DIRECT_ARRAY (replicas=0 => global fallback).
StageDirectSmemPlan PlanStageDirectSmem(const StageSinkSpec &sink, uint64_t direct_range,
                                        uint32_t extra_slots, uint32_t max_dyn_smem_bytes) noexcept;

// Plans 8x/4x/1x dynamic SMEM hash table (up to 2048 slots; replicas=0 => GLOBAL_HASH fallback).
StageSmemHashPlan PlanStageSmemHash(const StageSinkSpec &sink, const StageKeyPackPlan &kp,
                                    uint64_t est_ndv, uint32_t max_dyn_smem_bytes) noexcept;

// Computes deterministic 64b/128b/192b bijective key-packing layout for 1..8 grouped keys
// (including DictCodeU32, ShortStrKey128, float/double canonicalization, and 1-key I128).
// Fails closed if keys cannot fit within 192 bits or use unsupported dtypes.
bool ComputeStageKeyPackPlan(const StageSinkSpec &sink,
                             StageKeyPackPlan &plan_out,
                             std::string &error_out);

// Emits UngroupedReduceSink (StageKind::AGG_UNGROUPED, StageAggMode::UNGROUPED_A0).
bool EmitUngroupedReduceSink(BrickEmitContext &ctx,
                             uint32_t &approx_smem_bytes_out,
                             std::string &error_out);

// Dispatches SmemHashAggSink / GlobalHashAggSink / DirectArrayAggSink (StageKind::AGG_GROUPED).
bool EmitGroupedAggSink(BrickEmitContext &ctx,
                        uint32_t &approx_smem_bytes_out,
                        std::string &error_out);

// Emits single-scan MultiSink fanning out to 2..8 ROLLUP/CUBE/GROUPING SETS sub-sinks.
bool EmitMultiSink(BrickEmitContext &ctx,
                   uint32_t &approx_smem_bytes_out,
                   std::string &error_out);

// Registers AGG_UNGROUPED, AGG_GROUPED, and MULTI_SINK sink emitters on `emitter`.
void RegisterAggStageSinkEmitters(StageEmitter &emitter);

} // namespace tenzza::jit
