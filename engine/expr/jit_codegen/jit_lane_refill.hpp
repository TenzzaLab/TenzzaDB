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

#if defined(__CUDACC__) || defined(__HIPCC__)

__device__ __forceinline__ void LaneRefillInit(LaneRefillSmem &s) {
    if (threadIdx.x == 0u) s.count = 0u;
    if (threadIdx.x < 8u) s.wave_counts[threadIdx.x] = 0u;
}

__device__ __forceinline__ void LaneRefillWaveBallot(
    int pred, uint32_t tid, uint32_t &wid_out, uint32_t &lane_out,
    uint32_t &in_wave_off_out, uint32_t &wave_cnt_out, uint32_t &nwaves_out) {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    const uint32_t ws = static_cast<uint32_t>(warpSize);
    const unsigned long long mask = static_cast<unsigned long long>(__ballot(pred));
    const uint32_t lane = tid & (ws - 1u);
    wid_out = (ws == 64u) ? (tid >> 6u) : (tid >> 5u);
    nwaves_out = (ws == 64u) ? 4u : 8u;
    lane_out = lane;
    const unsigned long long below = (lane == 0u) ? 0ULL : ((1ULL << lane) - 1ULL);
    in_wave_off_out = static_cast<uint32_t>(__popcll(mask & below));
    wave_cnt_out = static_cast<uint32_t>(__popcll(mask));
#else
    const uint32_t mask = __ballot_sync(0xFFFFFFFFu, pred);
    const uint32_t lane = tid & 31u;
    wid_out = tid >> 5u;
    nwaves_out = 8u;
    lane_out = lane;
    const uint32_t below = (lane == 0u) ? 0u : ((1u << lane) - 1u);
    in_wave_off_out = static_cast<uint32_t>(__popc(mask & below));
    wave_cnt_out = static_cast<uint32_t>(__popc(mask));
#endif
}

// Feeds one 256-lane tile of filter results into the DogQC lane-refill stage.
// - Fast pass-through when tile_surv >= 192 (>= 75% survival): zero SMEM traffic.
// - Otherwise compacts surviving row_ids into s.rows[count..] and drains a full 256-lane
//   lockstep batch whenever buffered count reaches >= 256 (LIFO top-256 drain: zero wrap/memmove).
// ConsumerFn signature: void(uint32_t row_id). Must NOT skip __syncthreads() across calls.
template <typename ConsumerFn>
__device__ __forceinline__ void LaneRefillFeedTile(
    LaneRefillSmem &s, uint32_t row_id, bool passed, ConsumerFn &&consume) {
    const uint32_t tid = threadIdx.x;
    uint32_t wid = 0u, lane = 0u, in_wave_off = 0u, wave_cnt = 0u, nwaves = 8u;
    LaneRefillWaveBallot(passed ? 1 : 0, tid, wid, lane, in_wave_off, wave_cnt, nwaves);
    if (lane == 0u) s.wave_counts[wid] = wave_cnt;
    __syncthreads();

    uint32_t wave_base = 0u;
    uint32_t tile_surv = 0u;
    for (uint32_t w = 0u; w < nwaves; ++w) {
        const uint32_t c = s.wave_counts[w];
        if (w < wid) wave_base += c;
        tile_surv += c;
    }

    if (tile_surv == 0u) return;

    if (tile_surv >= kLaneRefillFastThreshold) {
        if (passed) consume(row_id);
        return;
    }

    const uint32_t prev_cnt = s.count;
    if (passed) {
        s.rows[prev_cnt + wave_base + in_wave_off] = row_id;
    }
    const uint32_t new_cnt = prev_cnt + tile_surv;
    __syncthreads();
    if (new_cnt >= kLaneRefillBlockThreads) {
        const uint32_t drain_base = new_cnt - kLaneRefillBlockThreads;
        const uint32_t dr = s.rows[drain_base + tid];
        __syncthreads();
        if (tid == 0u) s.count = drain_base;
        __syncthreads();
        consume(dr);
    } else {
        if (tid == 0u) s.count = new_cnt;
        __syncthreads();
    }
}

// Flushes any remaining < 256 buffered surviving row_ids at segment boundary or chunk end.
template <typename ConsumerFn>
__device__ __forceinline__ void LaneRefillFlush(LaneRefillSmem &s, ConsumerFn &&consume) {
    const uint32_t cnt = s.count;
    if (cnt == 0u) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t dr = (tid < cnt) ? s.rows[tid] : 0u;
    __syncthreads();
    if (tid == 0u) s.count = 0u;
    __syncthreads();
    if (tid < cnt) consume(dr);
}

#endif // defined(__CUDACC__) || defined(__HIPCC__)

} // namespace tenzza::jit
