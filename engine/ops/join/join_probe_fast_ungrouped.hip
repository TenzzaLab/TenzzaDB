// SPDX-License-Identifier: Apache-2.0
// Fast single-key Zero-Materialization ungrouped Join->Agg and Fast-Pairs probe instantiations.
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).

#include "ops/join/join_probe_internal.hpp"

namespace tenzza::join::core {
namespace {
#include "ops/join/join_probe_fast_kernels.hpp"
} // namespace

void LaunchCoreProbeFastZeroMatUngrouped(
    bool use_smem, bool dir_bkt, bool dedup_build, uint32_t pg, size_t dyn_smem, hipStream_t st,
    const CoreProbeParams &pm, const JoinFixedKeyView &bkey0, const JoinFixedKeyView &pkey0,
    const JoinFixedKeyView &gkey0, uint32_t zm_smem_off) {
    if (dedup_build) {
        if (use_smem) {
            LaunchCoreProbeFastZeroMatByAggs<true, false, true, false>(
                pg, dyn_smem, st, pm, bkey0, pkey0, gkey0, 0u, 0u, 0u, zm_smem_off);
        } else {
            LaunchCoreProbeFastZeroMatByAggs<false, false, true, false>(
                pg, dyn_smem, st, pm, bkey0, pkey0, gkey0, 0u, 0u, 0u, zm_smem_off);
        }
    } else if (use_smem && dir_bkt) {
        LaunchCoreProbeFastZeroMatByAggs<true, true, false, false>(
            pg, dyn_smem, st, pm, bkey0, pkey0, gkey0, 0u, 0u, 0u, zm_smem_off);
    } else if (use_smem) {
        LaunchCoreProbeFastZeroMatByAggs<true, false, false, false>(
            pg, dyn_smem, st, pm, bkey0, pkey0, gkey0, 0u, 0u, 0u, zm_smem_off);
    } else {
        LaunchCoreProbeFastZeroMatByAggs<false, false, false, false>(
            pg, dyn_smem, st, pm, bkey0, pkey0, gkey0, 0u, 0u, 0u, zm_smem_off);
    }
}

void LaunchCoreProbeFastPairs(bool use_smem, bool dir_bkt, uint32_t pg, size_t dyn_smem,
                              hipStream_t st, const CoreProbeParams &pm,
                              const JoinFixedKeyView &bkey0, const JoinFixedKeyView &pkey0) {
    if (use_smem && dir_bkt) {
        CoreProbeFastPairsKernel<true, true><<<pg, kBlockThreads, dyn_smem, st>>>(pm, bkey0, pkey0);
    } else if (use_smem) {
        CoreProbeFastPairsKernel<true, false><<<pg, kBlockThreads, dyn_smem, st>>>(pm, bkey0, pkey0);
    } else {
        CoreProbeFastPairsKernel<false, false><<<pg, kBlockThreads, 0, st>>>(pm, bkey0, pkey0);
    }
}

} // namespace tenzza::join::core
