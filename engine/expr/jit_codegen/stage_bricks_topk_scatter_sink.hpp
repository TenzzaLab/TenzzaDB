// SPDX-License-Identifier: Apache-2.0
// Pure host C++20/C++23 BlockTopKSink, RadixScatterSink, and PostAggFinalizeSink Bricks
// for Modular StageIR JIT, plus RegisterAllStageSinkEmitters().
// Zero CUDA/HIP/Metal runtime headers.
#pragma once

#include "expr/jit_codegen/stage_bricks_core.hpp"
#include "expr/jit_codegen/stage_emitter.hpp"
#include "expr/jit_codegen/stage_ir.hpp"

#include <cstdint>
#include <string>

namespace tenzza::jit {

inline constexpr uint32_t kStageMaxRadixBits = 10u;
inline constexpr uint32_t kStageMaxRadixBuckets = (1u << kStageMaxRadixBits);

// Per-CTA candidate output record for BlockTopKSink (48B, 8B aligned, host/device mirror).
// `nulls[k]` stores the direction-adjusted null rank (0 = first, 1 = second) and `keys[k]`
// stores the full 64-bit sortable order key (bitwise-inverted when DESC), preserving all
// 64 bits of I64/U64/F64 with zero precision loss.
struct StageTopKBlockCand {
    uint64_t row_id = 0ULL;
    uint64_t keys[kStageMaxTopKKeys]{};
    uint8_t nulls[kStageMaxTopKKeys]{};
    uint8_t valid = 0u;
    uint8_t _pad[3]{};
};
static_assert(sizeof(StageTopKBlockCand) == 48u, "StageTopKBlockCand ABI size");

// Dynamic shared memory layout plan for BlockTopKSink / PostAggFinalize(+TopK).
struct StageTopKSmemPlan {
    uint32_t k_eff = 0u;
    uint32_t cap_m = 0u;
    uint32_t batch_b = 0u;
    uint32_t dyn_smem_bytes = 0u;
};

// Computes 8B-aligned dynamic SMEM size for BlockTopKSink (num_keys in 1..4, k_eff in 1..512).
StageTopKSmemPlan PlanStageTopKSmem(uint32_t num_keys, uint32_t k_eff) noexcept;

// Emits BlockTopKSink (StageKind::TOPN_BLOCK) with runtime limit_k/offset_m & dynamic SMEM.
bool EmitBlockTopKSink(BrickEmitContext &ctx,
                       uint32_t &approx_smem_bytes_out,
                       std::string &error_out);

// Emits RadixScatterSink (StageKind::RADIX_SCATTER).
bool EmitRadixScatterSink(BrickEmitContext &ctx,
                          uint32_t &approx_smem_bytes_out,
                          std::string &error_out);

// Emits PostAggFinalizeSink (StageKind::POST_AGG_FINALIZE: HAVING scatter or HAVING+BlockTopK).
bool EmitPostAggFinalizeSink(BrickEmitContext &ctx,
                             uint32_t &approx_smem_bytes_out,
                             std::string &error_out);

// Registers all pluggable sink hooks (AGG_UNGROUPED, AGG_GROUPED, TOPN_BLOCK, RADIX_SCATTER,
// POST_AGG_FINALIZE, MULTI_SINK).
void RegisterAllStageSinkEmitters(StageEmitter &emitter);

} // namespace tenzza::jit
