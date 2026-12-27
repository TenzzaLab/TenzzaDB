// SPDX-License-Identifier: Apache-2.0
// Portable CUDA (wave32) + AMD ROCm HIP (wave32/wave64) DogQC-style SMEM lane-refill primitive.
// Compacts surviving row_ids after cheap filter predicates into a 2 KB per-CTA SMEM staging
// buffer and drains full 256-lane lockstep batches into heavy downstream payload/agg consumers.
#pragma once

#include <cstdint>

namespace tenzza::jit {

inline constexpr uint32_t kLaneRefillBlockThreads = 256u;
inline constexpr uint32_t kLaneRefillCap = 512u;          // 2 * 256 staging buffer (2048 B)
inline constexpr uint32_t kLaneRefillFastThreshold = 192u; // >= 75% survival -> zero-cost pass-through

struct LaneRefillSmem {
    uint32_t rows[kLaneRefillCap];
    uint32_t wave_counts[8]; // up to 8 waves (wave32: 8 waves; wave64: 4 waves)
    uint32_t count;          // currently buffered surviving rows in [0, 255]
};

// Returns zero-include self-contained CUDA/HIP device source snippet for NVRTC/hipRTC JIT kernels.
const char *JitLaneRefillDeviceSource();

} // namespace tenzza::jit
