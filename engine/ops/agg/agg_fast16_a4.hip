// SPDX-License-Identifier: Apache-2.0
// Retired Fast16 A4 grouped fused stub (superseded by E5 Fused Agg JIT and TinyAlu/E3).
// Portable across NVIDIA CUDA and AMD ROCm HIP.

#include "ops/agg/agg_tiny_alu_types.hpp"

namespace tenzza::agg {

int32_t TryRunA4Inline64MultiAggFusedFast16(const GaggResolvedContext &,
                                            const TenzzaAggPlanDesc *,
                                            TenzzaAggResultDesc *, int32_t,
                                            ScratchBudgetTracker &, uint8_t,
                                            const TinyAluA4Plan *) {
    return TENZZA_AGG_ERR_UNSUPPORTED;
}

} // namespace tenzza::agg
