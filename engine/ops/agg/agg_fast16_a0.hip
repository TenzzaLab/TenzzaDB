// SPDX-License-Identifier: Apache-2.0
// Retired Fast16 A0 ungrouped fused stub (superseded by E5 Fused Agg JIT and TinyAlu/E3).
// Portable across NVIDIA CUDA and AMD ROCm HIP.

#include "ops/agg/agg_tiny_alu_types.hpp"

namespace tenzza::agg {

bool TryLaunchA0FusedMultiAggFast(hipStream_t, const GaggResolvedContext &, uint32_t,
                                  GaggPartialAggState *, uint32_t *, void *, size_t, uint8_t) {
    return false;
}

} // namespace tenzza::agg
