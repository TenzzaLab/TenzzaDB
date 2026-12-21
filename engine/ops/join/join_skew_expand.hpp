// SPDX-License-Identifier: Apache-2.0
// Branch-free skew-resilient 1:N join expansion (prefix_sum + binary_search / repeat_interleave).
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe; zero CUB/rocPRIM headers).
#pragma once

#include "tenzza_join_api.h"
#include "tenzza_primitives_api.h"
#include "runtime/cancellation.hpp"
#include "runtime/gpu_compat.hpp"

#include <cstdint>

namespace tenzza::join::skew_expand {

inline constexpr uint32_t kBlockThreads = 256u;
inline constexpr uint32_t kMaxGridBlocks = 65535u;
inline constexpr uint32_t kNullSlotSentinel = 0xFFFFFFFFu;

inline uint32_t GridBlocksFor(uint64_t items) {
    if (items == 0ULL) return 0u;
    const uint64_t blocks = (items + kBlockThreads - 1ULL) / kBlockThreads;
    return static_cast<uint32_t>(blocks > kMaxGridBlocks ? kMaxGridBlocks : blocks);
}

// Launches the skew-resilient expansion kernel for output slice [slice_offset, slice_offset + slice_count).
// Maps each output match index `global_idx = slice_offset + local_idx` via O(log P) upper_bound on
// d_match_offsets[0..num_probe_rows-1], emitting (probe_idx, build_row_id) with zero warp divergence.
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

} // namespace tenzza::join::skew_expand
