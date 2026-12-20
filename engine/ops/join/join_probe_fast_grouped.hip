// SPDX-License-Identifier: Apache-2.0
// Fast single-key Zero-Materialization grouped Join->Agg probe kernel instantiations.
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).

#include "ops/join/join_probe_internal.hpp"

namespace tenzza::join::core {
namespace {
#include "ops/join/join_probe_fast_kernels.hpp"
} // namespace

void LaunchCoreProbeFastZeroMatGrouped(
    bool use_smem, bool dir_bkt, bool dedup_build, uint32_t pg, size_t dyn_smem, hipStream_t st,
    const CoreProbeParams &pm, const JoinFixedKeyView &bkey0, const JoinFixedKeyView &pkey0,
    const JoinFixedKeyView &gkey0, uint8_t gkey0_tbl, uint8_t gkey0_same_as_probe,
    uint32_t zm_smem_slots, uint32_t zm_smem_off) {
    if (dedup_build) {
        if (use_smem) {
            LaunchCoreProbeFastZeroMatByAggs<true, false, true, true>(
                pg, dyn_smem, st, pm, bkey0, pkey0, gkey0, gkey0_tbl, gkey0_same_as_probe,
                zm_smem_slots, zm_smem_off);
        } else {
            LaunchCoreProbeFastZeroMatByAggs<false, false, true, true>(
                pg, dyn_smem, st, pm, bkey0, pkey0, gkey0, gkey0_tbl, gkey0_same_as_probe,
                zm_smem_slots, zm_smem_off);
        }
    } else if (use_smem && dir_bkt) {
        LaunchCoreProbeFastZeroMatByAggs<true, true, false, true>(
            pg, dyn_smem, st, pm, bkey0, pkey0, gkey0, gkey0_tbl, gkey0_same_as_probe,
            zm_smem_slots, zm_smem_off);
    } else if (use_smem) {
        LaunchCoreProbeFastZeroMatByAggs<true, false, false, true>(
            pg, dyn_smem, st, pm, bkey0, pkey0, gkey0, gkey0_tbl, gkey0_same_as_probe,
            zm_smem_slots, zm_smem_off);
    } else {
        LaunchCoreProbeFastZeroMatByAggs<false, false, false, true>(
            pg, dyn_smem, st, pm, bkey0, pkey0, gkey0, gkey0_tbl, gkey0_same_as_probe,
            zm_smem_slots, zm_smem_off);
    }
}

} // namespace tenzza::join::core
