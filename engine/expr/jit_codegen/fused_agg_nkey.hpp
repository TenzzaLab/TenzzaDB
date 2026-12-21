// SPDX-License-Identifier: Apache-2.0
// Universal N-Key (1..8 keys) bijective bit-packing planner, JIT key/HT codegen helpers,
// and DogQC lane-refill eligibility analysis for Whole-Stage E5 JIT.
#pragma once

#include "fused_agg_jit.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace tenzza::jit {

// Plans exact bijective bit-packing for 1..8 keys into either 64-bit key64 or 128-bit (k0, k1)+nmask.
// Uses tight domain bit-widths from `bounds` (with literal biases stored in `literals` so IR stays
// literal-free) and outputs bias values per key into `key_bias_u64_out` for AOT finalization unpack.
// Returns false if keys cannot fit within 128 value bits (caller falls through cleanly to AOT).
bool PlanFusedKeyPacking(FusedAggStructuralIR &ir,
                         const std::vector<FusedColBounds> &bounds,
                         FusedAggLiteralPack &literals,
                         uint64_t key_bias_u64_out[kFusedMaxGroupedKeys]);

// Decides whether to emit DogQC-style SMEM lane refill (cheap filter -> heavy downstream consumer).
bool ShouldEnableLaneRefill(const FusedAggStructuralIR &ir);

namespace detail {

// Emits N-key (1..8) packing code producing either (key_null, key64) or (nmask, k0_enc, k1_enc).
void EmitFusedNKeyPack(const FusedAggStructuralIR &ir,
                       const std::string kv[kFusedMaxGroupedKeys],
                       const std::string kok[kFusedMaxGroupedKeys],
                       const std::string &indent,
                       std::string &body);

// Emits global HT probe helpers supporting 64-bit keys and 128-bit keys with 8-bit nmask.
void EmitGlobalHtProbeHelpers(bool key_is_128, bool noinline_probe, std::string &src);

// Emits SMEM HT lookup helpers supporting 64-bit keys and 128-bit keys with 8-bit nmask.
void EmitSmemHtHelpers(const FusedAggStructuralIR &ir, std::string &src);

// Emits SIP Bloom probe check for row `r` inside the filter stage.
void EmitSipBloomCheck(const FusedAggStructuralIR &ir, const std::string &indent,
                       const std::string &reject_stmt, std::string &body);

} // namespace detail
} // namespace tenzza::jit
