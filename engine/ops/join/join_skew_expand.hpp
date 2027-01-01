// SPDX-License-Identifier: Apache-2.0
// Budget-bounded load-balanced Merge-Path 1:N join expansion (count-first ExclusiveSum +
// CTA-tiled Merge-Path binary search + MemoryArbitrator VRAM guard).
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe; zero CUB/rocPRIM headers).
#pragma once

#include "tenzza_join_api.h"
#include "tenzza_primitives_api.h"
#include "runtime/cancellation.hpp"
#include "runtime/gpu_compat.hpp"
#include "runtime/memory_arbitrator.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

namespace tenzza::join::codec {
struct JoinKeyColumnDevice;
}

namespace tenzza::join::core {
struct CoreProbeParams;
struct J3PartEntry;
struct J3WavePartDesc;
struct OwnedTempPool;
}

namespace tenzza::join::skew_expand {

inline constexpr uint32_t kBlockThreads = 256u;
inline constexpr uint32_t kMaxGridBlocks = 65535u;
inline constexpr uint32_t kNullSlotSentinel = 0xFFFFFFFFu;
inline constexpr uint32_t kDefaultSkewMergePathThreshold = 64u;
inline constexpr uint32_t kMergePathTileItems = 2048u;
inline constexpr uint32_t kMergePathSmemOffsCap = 512u;

inline uint32_t GridBlocksFor(uint64_t items) {
    if (items == 0ULL) return 0u;
    const uint64_t blocks = (items + kBlockThreads - 1ULL) / kBlockThreads;
    return static_cast<uint32_t>(blocks > kMaxGridBlocks ? kMaxGridBlocks : blocks);
}

inline uint32_t MergePathGridBlocksFor(uint64_t items) {
    if (items == 0ULL) return 0u;
    const uint64_t tiles = (items + kMergePathTileItems - 1ULL) / kMergePathTileItems;
    return static_cast<uint32_t>(tiles > kMaxGridBlocks ? kMaxGridBlocks : tiles);
}

// Mandatory VRAM Budget Guard via MemoryArbitrator before allocating or expanding 1:N join pairs.
// Honors both explicit plan->vram_budget_bytes and live MemoryArbitrator effective free VRAM
// (reserving a safety margin so MemoryArbitrator never triggers Tier-2 store evictions or OOM).
inline bool CheckSkewOutputVramBudget(uint64_t total_pairs,
                                      uint64_t pair_bytes,
                                      uint64_t plan_vram_budget,
                                      bool output_already_allocated,
                                      int32_t device_id) {
    if (total_pairs == 0ULL || pair_bytes == 0ULL) return true;
    if (total_pairs > (std::numeric_limits<uint64_t>::max() / pair_bytes)) return false;
    const uint64_t req_bytes = total_pairs * pair_bytes;
    if (plan_vram_budget > 0ULL && req_bytes > plan_vram_budget) return false;
    if (output_already_allocated) return true;
    uint64_t arb_rem = std::numeric_limits<uint64_t>::max();
    bool have_free = false;
    const uint64_t eff_free =
        tenzza::runtime::QueryEffectiveFreeVramBytes(device_id, &arb_rem, nullptr, &have_free);
    if (!have_free) return true;
    const uint64_t reserve = std::max<uint64_t>(16ULL << 20, eff_free / 8ULL);
    const uint64_t safe_budget = (eff_free > reserve) ? (eff_free - reserve) : 0ULL;
    return req_bytes <= safe_budget;
}

// Checks whether temporary internal scratch bytes fit within live MemoryArbitrator headroom.
inline bool CheckSkewScratchFitsBudget(uint64_t scratch_bytes,
                                       uint64_t plan_vram_budget,
                                       int32_t device_id) {
    if (scratch_bytes == 0ULL) return true;
    if (plan_vram_budget > 0ULL && scratch_bytes > plan_vram_budget) return false;
    uint64_t arb_rem = std::numeric_limits<uint64_t>::max();
    bool have_free = false;
    const uint64_t eff_free =
        tenzza::runtime::QueryEffectiveFreeVramBytes(device_id, &arb_rem, nullptr, &have_free);
    if (!have_free) return true;
    const uint64_t reserve = std::max<uint64_t>(8ULL << 20, eff_free / 16ULL);
    const uint64_t safe_budget = (eff_free > reserve) ? (eff_free - reserve) : 0ULL;
    return scratch_bytes <= safe_budget;
}

// Launches CTA-tiled Merge-Path expansion for output slice [slice_offset, slice_offset + slice_count).
// Maps each output match index `global_idx = slice_offset + local_idx` via CTA-tiled binary search
// on d_match_offsets[0..num_probe_rows-1], emitting (probe_idx, build_row_id) with zero warp stall.
int32_t LaunchSkewExpandSlice(const uint64_t *d_match_offsets,
                              const int32_t *d_build_row_ids_by_slot,
                              const uint32_t *d_probe_start_slots,
                              uint64_t num_probe_rows,
                              uint64_t slice_offset,
                              uint64_t slice_count,
                              int32_t *d_out_probe_ids,
                              int32_t *d_out_build_ids,
                              hipStream_t stream,
                              const volatile uint32_t *d_abort_flag);

// Convenience full-range Merge-Path expansion over [0, total_matches).
inline int32_t LaunchSkewExpand(const uint64_t *d_match_offsets,
                                const int32_t *d_build_row_ids_by_slot,
                                const uint32_t *d_probe_start_slots,
                                uint64_t num_probe_rows,
                                uint64_t total_matches,
                                int32_t *d_out_probe_ids,
                                int32_t *d_out_build_ids,
                                hipStream_t stream,
                                const volatile uint32_t *d_abort_flag) {
    return LaunchSkewExpandSlice(d_match_offsets, d_build_row_ids_by_slot, d_probe_start_slots,
                                 num_probe_rows, 0ULL, total_matches, d_out_probe_ids,
                                 d_out_build_ids, stream, d_abort_flag);
}

// J3 mapped Merge-Path expansion: reads probe row_id from d_j3_p_entries[probe_idx].row_id.
int32_t LaunchSkewExpandSliceMapped(const uint64_t *d_match_offsets,
                                    const int32_t *d_build_row_ids_by_slot,
                                    const uint32_t *d_probe_start_slots,
                                    const tenzza::join::core::J3PartEntry *d_j3_p_entries,
                                    uint64_t num_probe_rows,
                                    uint64_t slice_offset,
                                    uint64_t slice_count,
                                    int32_t *d_out_probe_ids,
                                    int32_t *d_out_build_ids,
                                    hipStream_t stream,
                                    const volatile uint32_t *d_abort_flag);

// J2 Count-First + MemoryArbitrator-guarded Merge-Path 1:N join expansion driver.
// Invoked strictly when live measured max_chain > skew_threshold on INNER/LEFT/RIGHT/FULL joins.
int32_t ExecuteCoreJ2SkewMergePath(const TenzzaJoinPlanDesc *plan,
                                   const tenzza::join::core::CoreProbeParams &pm,
                                   const std::vector<tenzza::join::codec::JoinKeyColumnDevice> &hb,
                                   const std::vector<tenzza::join::codec::JoinKeyColumnDevice> &hp,
                                   uint64_t brows,
                                   uint64_t prows,
                                   uint64_t ht_cap,
                                   uint64_t ht_alloc_slots,
                                   uint64_t max_cap,
                                   bool track_b,
                                   uint32_t observed_max_chain,
                                   uint32_t *d_u32,
                                   unsigned long long *d_u64,
                                   TenzzaJoinResultDesc *res,
                                   hipStream_t st,
                                   int32_t dev,
                                   bool &handled_out);

// J3 per-partition Count-First + MemoryArbitrator-guarded Merge-Path 1:N join expansion driver.
// Invoked strictly when a partition exhibits live measured max_chain > skew_threshold.
int32_t ExecuteJ3PartSkewMergePath(const TenzzaJoinPlanDesc *plan,
                                   const tenzza::join::core::CoreProbeParams &pm,
                                   const tenzza::join::core::J3WavePartDesc &pt,
                                   uint8_t j3_key_mode,
                                   uint32_t skew_threshold,
                                   const tenzza::join::core::J3PartEntry *d_b_entries,
                                   const uint64_t *d_b_keys64,
                                   const tenzza::join::core::J3PartEntry *d_p_entries,
                                   const uint64_t *d_p_keys64,
                                   const void *d_batch_ht,
                                   uint32_t *d_max_chain,
                                   unsigned long long *d_u64,
                                   hipStream_t st,
                                   int32_t dev,
                                   bool &handled_out,
                                   bool &vram_budget_tripped_out,
                                   uint32_t &part_max_chain_out);

} // namespace tenzza::join::skew_expand
