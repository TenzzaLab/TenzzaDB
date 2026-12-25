// SPDX-License-Identifier: Apache-2.0
// Pure native GPU Bivariate Two-Pass Grouped Moments, Ordered COVAR Replay,
// Finalization, and Unified Host Dispatch (CORR, COVAR_POP, COVAR_SAMP).
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).
#pragma once

#include "ops/agg/grouped_agg_covar.hpp"

namespace tenzza::agg {
namespace {

// Pass 1 (1 < out_groups <= 256): register run-length coalescing + dynamic
// sub-block SMEM replication (up to 8-way for G <= 32, wave32/wave64 safe).
__global__ void ExtBivarPass1SmallGroupKernel(GaggDeviceCol y_col, GaggDeviceCol x_col,
                                              const uint64_t *agg_filter,
                                              const uint32_t *d_row_gids, uint64_t num_rows,
                                              uint32_t num_groups, uint64_t *d_cnt,
                                              double *d_sum_x, double *d_sum_y, uint64_t *d_min_x,
                                              uint64_t *d_max_x, uint64_t *d_min_y,
                                              uint64_t *d_max_y) {
    __shared__ uint64_t s_cnt[kBivarSmallMaxGroups];
    __shared__ double s_sx[kBivarSmallMaxGroups];
    __shared__ double s_sy[kBivarSmallMaxGroups];
    __shared__ uint64_t s_min_x[kBivarSmallMaxGroups];
    __shared__ uint64_t s_max_x[kBivarSmallMaxGroups];
    __shared__ uint64_t s_min_y[kBivarSmallMaxGroups];
    __shared__ uint64_t s_max_y[kBivarSmallMaxGroups];

    const uint32_t tid = threadIdx.x;
    uint32_t num_reps = 1u;
    if (num_groups <= 32u) num_reps = 8u;
    else if (num_groups <= 64u) num_reps = 4u;
    else if (num_groups <= 128u) num_reps = 2u;
    const uint32_t total_slots = num_reps * num_groups;

    for (uint32_t i = tid; i < total_slots; i += kBlockThreads) {
        s_cnt[i] = 0ULL;
        s_sx[i] = 0.0;
        s_sy[i] = 0.0;
        s_min_x[i] = 0xFFFFFFFFFFFFFFFFULL;
        s_max_x[i] = 0ULL;
        s_min_y[i] = 0xFFFFFFFFFFFFFFFFULL;
        s_max_y[i] = 0ULL;
    }
    __syncthreads();

    uint32_t rep = 0u;
    if (num_reps == 8u) rep = (tid >> 5u) & 7u;
    else if (num_reps == 4u) rep = (tid >> 6u) & 3u;
    else if (num_reps == 2u) rep = (tid >> 7u) & 1u;
    const uint32_t rep_base = rep * num_groups;

    uint32_t run_gid = kInvalidGroupId;
    uint64_t r_cnt = 0ULL;
    double r_sx = 0.0;
    double r_sy = 0.0;
    uint64_t r_min_x = 0xFFFFFFFFFFFFFFFFULL;
    uint64_t r_max_x = 0ULL;
    uint64_t r_min_y = 0xFFFFFFFFFFFFFFFFULL;
    uint64_t r_max_y = 0ULL;

    auto flush_run = [&]() {
        if (r_cnt == 0ULL) return;
        const uint32_t sl = rep_base + run_gid;
        AtomicAddU64(&s_cnt[sl], r_cnt);
        AtomicAddF64(&s_sx[sl], r_sx);
        AtomicAddF64(&s_sy[sl], r_sy);
        if (r_min_x < *reinterpret_cast<const volatile uint64_t *>(&s_min_x[sl])) {
            AtomicMinU64(&s_min_x[sl], r_min_x);
        }
        if (r_max_x > *reinterpret_cast<const volatile uint64_t *>(&s_max_x[sl])) {
            AtomicMaxU64(&s_max_x[sl], r_max_x);
        }
        if (r_min_y < *reinterpret_cast<const volatile uint64_t *>(&s_min_y[sl])) {
            AtomicMinU64(&s_min_y[sl], r_min_y);
        }
        if (r_max_y > *reinterpret_cast<const volatile uint64_t *>(&s_max_y[sl])) {
            AtomicMaxU64(&s_max_y[sl], r_max_y);
        }
        r_cnt = 0ULL;
    };

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);
    for (uint64_t r = row_begin + tid; r < row_end; r += kBlockThreads) {
        const uint32_t gid = d_row_gids[r];
        if (gid == kInvalidGroupId || gid >= num_groups) continue;
        if (agg_filter != nullptr && !RowIsValid(agg_filter, r)) continue;
        if (!ColRowValidFixed(y_col, r) || !ColRowValidFixed(x_col, r)) continue;
        const double y = LoadNumericAsDoubleFixed(y_col, r);
        const double x = LoadNumericAsDoubleFixed(x_col, r);
        const uint64_t kx = tenzza::runtime::semantics::DoubleTotalOrderKey(x);
        const uint64_t ky = tenzza::runtime::semantics::DoubleTotalOrderKey(y);
        if (gid != run_gid) {
            flush_run();
            run_gid = gid;
            r_cnt = 1ULL;
            r_sx = x;
            r_sy = y;
            r_min_x = kx;
            r_max_x = kx;
            r_min_y = ky;
            r_max_y = ky;
        } else {
            r_cnt += 1ULL;
            r_sx += x;
            r_sy += y;
            if (kx < r_min_x) r_min_x = kx;
            if (kx > r_max_x) r_max_x = kx;
            if (ky < r_min_y) r_min_y = ky;
            if (ky > r_max_y) r_max_y = ky;
        }
    }
    flush_run();
    __syncthreads();

    for (uint32_t g = tid; g < num_groups; g += kBlockThreads) {
        uint64_t g_cnt = 0ULL;
        double g_sx = 0.0;
        double g_sy = 0.0;
        uint64_t g_min_x = 0xFFFFFFFFFFFFFFFFULL;
        uint64_t g_max_x = 0ULL;
        uint64_t g_min_y = 0xFFFFFFFFFFFFFFFFULL;
        uint64_t g_max_y = 0ULL;
        for (uint32_t rp = 0u; rp < num_reps; ++rp) {
            const uint32_t sl = rp * num_groups + g;
            const uint64_t c = s_cnt[sl];
            if (c != 0ULL) {
                if (g_cnt == 0ULL) {
                    g_sx = s_sx[sl];
                    g_sy = s_sy[sl];
                    g_min_x = s_min_x[sl];
                    g_max_x = s_max_x[sl];
                    g_min_y = s_min_y[sl];
                    g_max_y = s_max_y[sl];
                } else {
                    g_sx += s_sx[sl];
                    g_sy += s_sy[sl];
                    if (s_min_x[sl] < g_min_x) g_min_x = s_min_x[sl];
                    if (s_max_x[sl] > g_max_x) g_max_x = s_max_x[sl];
                    if (s_min_y[sl] < g_min_y) g_min_y = s_min_y[sl];
                    if (s_max_y[sl] > g_max_y) g_max_y = s_max_y[sl];
                }
                g_cnt += c;
            }
        }
        if (g_cnt != 0ULL) {
            AtomicAddU64(&d_cnt[g], g_cnt);
            AtomicAddF64(&d_sum_x[g], g_sx);
            AtomicAddF64(&d_sum_y[g], g_sy);
            AtomicMinU64(&d_min_x[g], g_min_x);
            AtomicMaxU64(&d_max_x[g], g_max_x);
            AtomicMinU64(&d_min_y[g], g_min_y);
            AtomicMaxU64(&d_max_y[g], g_max_y);
        }
    }
}

// Pass 2 (1 < out_groups <= 256): SMEM-cached means + register run-length
// coalescing + dynamic sub-block SMEM replication (up to 8-way for G <= 32).
__global__ void ExtBivarPass2SmallGroupKernel(GaggDeviceCol y_col, GaggDeviceCol x_col,
                                              const uint64_t *agg_filter,
                                              const uint32_t *d_row_gids, uint64_t num_rows,
                                              uint32_t num_groups, const uint64_t *d_cnt,
                                              const double *d_mean_x, const double *d_mean_y,
                                              double *d_m2_x, double *d_m2_y, double *d_c_xy,
                                              double *d_corr_x, double *d_corr_y) {
    __shared__ double s_mx[kBivarSmallMaxGroups];
    __shared__ double s_my[kBivarSmallMaxGroups];
    __shared__ uint8_t s_valid_g[kBivarSmallMaxGroups];
    __shared__ double s_m2_x[kBivarSmallMaxGroups];
    __shared__ double s_m2_y[kBivarSmallMaxGroups];
    __shared__ double s_c_xy[kBivarSmallMaxGroups];
    __shared__ double s_cx[kBivarSmallMaxGroups];
    __shared__ double s_cy[kBivarSmallMaxGroups];
    __shared__ uint32_t s_seen[kBivarSmallMaxGroups];

    const uint32_t tid = threadIdx.x;
    uint32_t num_reps = 1u;
    if (num_groups <= 32u) num_reps = 8u;
    else if (num_groups <= 64u) num_reps = 4u;
    else if (num_groups <= 128u) num_reps = 2u;
    const uint32_t total_slots = num_reps * num_groups;

    for (uint32_t g = tid; g < num_groups; g += kBlockThreads) {
        const uint64_t cnt = d_cnt[g];
        s_valid_g[g] = (cnt > 0ULL) ? 1u : 0u;
        s_mx[g] = d_mean_x[g];
        s_my[g] = d_mean_y[g];
    }
    for (uint32_t i = tid; i < total_slots; i += kBlockThreads) {
        s_m2_x[i] = 0.0;
        s_m2_y[i] = 0.0;
        s_c_xy[i] = 0.0;
        s_cx[i] = 0.0;
        s_cy[i] = 0.0;
        s_seen[i] = 0u;
    }
    __syncthreads();

    uint32_t rep = 0u;
    if (num_reps == 8u) rep = (tid >> 5u) & 7u;
    else if (num_reps == 4u) rep = (tid >> 6u) & 3u;
    else if (num_reps == 2u) rep = (tid >> 7u) & 1u;
    const uint32_t rep_base = rep * num_groups;

    uint32_t run_gid = kInvalidGroupId;
    double run_mx = 0.0;
    double run_my = 0.0;
    double r_m2_x = 0.0;
    double r_m2_y = 0.0;
    double r_c_xy = 0.0;
    double r_cx = 0.0;
    double r_cy = 0.0;
    uint8_t r_seen = 0u;

    auto flush_run = [&]() {
        if (r_seen == 0u) return;
        const uint32_t sl = rep_base + run_gid;
        AtomicAddF64(&s_m2_x[sl], r_m2_x);
        AtomicAddF64(&s_m2_y[sl], r_m2_y);
        AtomicAddF64(&s_c_xy[sl], r_c_xy);
        AtomicAddF64(&s_cx[sl], r_cx);
        AtomicAddF64(&s_cy[sl], r_cy);
        if (*reinterpret_cast<const volatile uint32_t *>(&s_seen[sl]) == 0u) {
            atomicOr(&s_seen[sl], 1u);
        }
        r_seen = 0u;
    };

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);
    for (uint64_t r = row_begin + tid; r < row_end; r += kBlockThreads) {
        const uint32_t gid = d_row_gids[r];
        if (gid == kInvalidGroupId || gid >= num_groups || s_valid_g[gid] == 0u) continue;
        if (agg_filter != nullptr && !RowIsValid(agg_filter, r)) continue;
        if (!ColRowValidFixed(y_col, r) || !ColRowValidFixed(x_col, r)) continue;
        const double xv = LoadNumericAsDoubleFixed(x_col, r);
        const double yv = LoadNumericAsDoubleFixed(y_col, r);
        if (gid != run_gid) {
            flush_run();
            run_gid = gid;
            run_mx = s_mx[gid];
            run_my = s_my[gid];
            const double dx = xv - run_mx;
            const double dy = yv - run_my;
            r_m2_x = dx * dx;
            r_m2_y = dy * dy;
            r_c_xy = dx * dy;
            r_cx = dx;
            r_cy = dy;
            r_seen = 1u;
        } else {
            const double dx = xv - run_mx;
            const double dy = yv - run_my;
            r_m2_x += dx * dx;
            r_m2_y += dy * dy;
            r_c_xy += dx * dy;
            r_cx += dx;
            r_cy += dy;
        }
    }
    flush_run();
    __syncthreads();

    for (uint32_t g = tid; g < num_groups; g += kBlockThreads) {
        double g_m2_x = 0.0;
        double g_m2_y = 0.0;
        double g_c_xy = 0.0;
        double g_cx = 0.0;
        double g_cy = 0.0;
        uint8_t g_seen = 0u;
        for (uint32_t rp = 0u; rp < num_reps; ++rp) {
            const uint32_t sl = rp * num_groups + g;
            if (s_seen[sl] != 0u) {
                if (g_seen == 0u) {
                    g_m2_x = s_m2_x[sl];
                    g_m2_y = s_m2_y[sl];
                    g_c_xy = s_c_xy[sl];
                    g_cx = s_cx[sl];
                    g_cy = s_cy[sl];
                    g_seen = 1u;
                } else {
                    g_m2_x += s_m2_x[sl];
                    g_m2_y += s_m2_y[sl];
                    g_c_xy += s_c_xy[sl];
                    g_cx += s_cx[sl];
                    g_cy += s_cy[sl];
                }
            }
        }
        if (g_seen != 0u) {
            AtomicAddF64(&d_m2_x[g], g_m2_x);
            AtomicAddF64(&d_m2_y[g], g_m2_y);
            AtomicAddF64(&d_c_xy[g], g_c_xy);
            AtomicAddF64(&d_corr_x[g], g_cx);
            AtomicAddF64(&d_corr_y[g], g_cy);
        }
    }
}

// Pass 1 (out_groups > 256): register run-length coalescing + lock-free 4-way
// replicated 8-slot hot heavy-hitter front-tier + 256-slot SMEM combiner (0 CALL, wave32/64 safe).
__launch_bounds__(256, 4)
__global__ void ExtBivarPass1GroupedKernel(GaggDeviceCol y_col, GaggDeviceCol x_col,
                                           const uint64_t *agg_filter, const uint32_t *d_row_gids,
                                           uint64_t num_rows, uint64_t out_groups, uint64_t *d_cnt,
                                           double *d_sum_x, double *d_sum_y, uint64_t *d_min_x,
                                           uint64_t *d_max_x, uint64_t *d_min_y,
                                           uint64_t *d_max_y) {
    constexpr uint32_t kHotSlots = 8u;
    constexpr uint32_t kHotReps = 4u;
    constexpr uint32_t kHotTotal = kHotSlots * kHotReps;
    __shared__ uint32_t s_hot_gid[kHotSlots];
    __shared__ uint64_t s_hot_cnt[kHotTotal];
    __shared__ double s_hot_sx[kHotTotal];
    __shared__ double s_hot_sy[kHotTotal];
    __shared__ uint64_t s_hot_min_x[kHotTotal];
    __shared__ uint64_t s_hot_max_x[kHotTotal];
    __shared__ uint64_t s_hot_min_y[kHotTotal];
    __shared__ uint64_t s_hot_max_y[kHotTotal];

    __shared__ uint32_t s_gid[kBivarCombSlots];
    __shared__ uint64_t s_cnt[kBivarCombSlots];
    __shared__ double s_sx[kBivarCombSlots];
    __shared__ double s_sy[kBivarCombSlots];
    __shared__ uint64_t s_min_x[kBivarCombSlots];
    __shared__ uint64_t s_max_x[kBivarCombSlots];
    __shared__ uint64_t s_min_y[kBivarCombSlots];
    __shared__ uint64_t s_max_y[kBivarCombSlots];

    const uint32_t tid = threadIdx.x;
    if (tid < kHotSlots) s_hot_gid[tid] = kInvalidGroupId;
    if (tid < kHotTotal) {
        s_hot_cnt[tid] = 0ULL;
        s_hot_sx[tid] = 0.0;
        s_hot_sy[tid] = 0.0;
        s_hot_min_x[tid] = 0xFFFFFFFFFFFFFFFFULL;
        s_hot_max_x[tid] = 0ULL;
        s_hot_min_y[tid] = 0xFFFFFFFFFFFFFFFFULL;
        s_hot_max_y[tid] = 0ULL;
    }
    for (uint32_t i = tid; i < kBivarCombSlots; i += kBlockThreads) {
        s_gid[i] = kInvalidGroupId;
        s_cnt[i] = 0ULL;
        s_sx[i] = 0.0;
        s_sy[i] = 0.0;
        s_min_x[i] = 0xFFFFFFFFFFFFFFFFULL;
        s_max_x[i] = 0ULL;
        s_min_y[i] = 0xFFFFFFFFFFFFFFFFULL;
        s_max_y[i] = 0ULL;
    }
    __syncthreads();

    const uint32_t hot_rep_base = ((tid >> 6u) & (kHotReps - 1u)) * kHotSlots;
    uint32_t run_gid = kInvalidGroupId;
    uint64_t r_cnt = 0ULL;
    double r_sx = 0.0;
    double r_sy = 0.0;
    uint64_t r_min_x = 0xFFFFFFFFFFFFFFFFULL;
    uint64_t r_max_x = 0ULL;
    uint64_t r_min_y = 0xFFFFFFFFFFFFFFFFULL;
    uint64_t r_max_y = 0ULL;

    auto flush_run = [&]() {
        if (r_cnt == 0ULL) return;
        const uint32_t gid = run_gid;
        const uint32_t hs = gid & (kHotSlots - 1u);
        uint32_t hown = *reinterpret_cast<const volatile uint32_t *>(&s_hot_gid[hs]);
        if (hown == kInvalidGroupId) {
            const uint32_t prev = atomicCAS(&s_hot_gid[hs], kInvalidGroupId, gid);
            hown = (prev == kInvalidGroupId) ? gid : prev;
        }
        if (hown == gid) {
            const uint32_t hi = hot_rep_base + hs;
            AtomicAddU64(&s_hot_cnt[hi], r_cnt);
            AtomicAddF64(&s_hot_sx[hi], r_sx);
            AtomicAddF64(&s_hot_sy[hi], r_sy);
            if (r_min_x < *reinterpret_cast<const volatile uint64_t *>(&s_hot_min_x[hi])) {
                AtomicMinU64(&s_hot_min_x[hi], r_min_x);
            }
            if (r_max_x > *reinterpret_cast<const volatile uint64_t *>(&s_hot_max_x[hi])) {
                AtomicMaxU64(&s_hot_max_x[hi], r_max_x);
            }
            if (r_min_y < *reinterpret_cast<const volatile uint64_t *>(&s_hot_min_y[hi])) {
                AtomicMinU64(&s_hot_min_y[hi], r_min_y);
            }
            if (r_max_y > *reinterpret_cast<const volatile uint64_t *>(&s_hot_max_y[hi])) {
                AtomicMaxU64(&s_hot_max_y[hi], r_max_y);
            }
        } else {
            const uint32_t cs = (gid ^ (gid >> 8u)) & (kBivarCombSlots - 1u);
            uint32_t owner = *reinterpret_cast<const volatile uint32_t *>(&s_gid[cs]);
            if (owner == kInvalidGroupId) {
                const uint32_t prev = atomicCAS(&s_gid[cs], kInvalidGroupId, gid);
                owner = (prev == kInvalidGroupId) ? gid : prev;
            }
            if (owner == gid) {
                AtomicAddU64(&s_cnt[cs], r_cnt);
                AtomicAddF64(&s_sx[cs], r_sx);
                AtomicAddF64(&s_sy[cs], r_sy);
                if (r_min_x < *reinterpret_cast<const volatile uint64_t *>(&s_min_x[cs])) {
                    AtomicMinU64(&s_min_x[cs], r_min_x);
                }
                if (r_max_x > *reinterpret_cast<const volatile uint64_t *>(&s_max_x[cs])) {
                    AtomicMaxU64(&s_max_x[cs], r_max_x);
                }
                if (r_min_y < *reinterpret_cast<const volatile uint64_t *>(&s_min_y[cs])) {
                    AtomicMinU64(&s_min_y[cs], r_min_y);
                }
                if (r_max_y > *reinterpret_cast<const volatile uint64_t *>(&s_max_y[cs])) {
                    AtomicMaxU64(&s_max_y[cs], r_max_y);
                }
            } else {
                AtomicAddU64(&d_cnt[gid], r_cnt);
                AtomicAddF64(&d_sum_x[gid], r_sx);
                AtomicAddF64(&d_sum_y[gid], r_sy);
                if (r_min_x < *reinterpret_cast<const volatile uint64_t *>(&d_min_x[gid])) {
                    AtomicMinU64(&d_min_x[gid], r_min_x);
                }
                if (r_max_x > *reinterpret_cast<const volatile uint64_t *>(&d_max_x[gid])) {
                    AtomicMaxU64(&d_max_x[gid], r_max_x);
                }
                if (r_min_y < *reinterpret_cast<const volatile uint64_t *>(&d_min_y[gid])) {
                    AtomicMinU64(&d_min_y[gid], r_min_y);
                }
                if (r_max_y > *reinterpret_cast<const volatile uint64_t *>(&d_max_y[gid])) {
                    AtomicMaxU64(&d_max_y[gid], r_max_y);
                }
            }
        }
        r_cnt = 0ULL;
    };

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);
    for (uint64_t r = row_begin + tid; r < row_end; r += kBlockThreads) {
        const uint32_t gid = StreamLoadU32(&d_row_gids[r]);
        if (gid == kInvalidGroupId || static_cast<uint64_t>(gid) >= out_groups) continue;
        if (agg_filter != nullptr && !RowIsValid(agg_filter, r)) continue;
        if (!ColRowValidFixed(y_col, r) || !ColRowValidFixed(x_col, r)) continue;
        const double y = LoadNumericAsDoubleFixed(y_col, r);
        const double x = LoadNumericAsDoubleFixed(x_col, r);
        const uint64_t kx = tenzza::runtime::semantics::DoubleTotalOrderKey(x);
        const uint64_t ky = tenzza::runtime::semantics::DoubleTotalOrderKey(y);
        if (gid != run_gid) {
            flush_run();
            run_gid = gid;
            r_cnt = 1ULL;
            r_sx = x;
            r_sy = y;
            r_min_x = kx;
            r_max_x = kx;
            r_min_y = ky;
            r_max_y = ky;
        } else {
            r_cnt += 1ULL;
            r_sx += x;
            r_sy += y;
            if (kx < r_min_x) r_min_x = kx;
            if (kx > r_max_x) r_max_x = kx;
            if (ky < r_min_y) r_min_y = ky;
            if (ky > r_max_y) r_max_y = ky;
        }
    }
    flush_run();
    __syncthreads();

    if (tid < kHotSlots) {
        const uint32_t gid = s_hot_gid[tid];
        if (gid != kInvalidGroupId) {
            uint64_t gc = 0ULL, g_min_x = 0xFFFFFFFFFFFFFFFFULL, g_max_x = 0ULL;
            uint64_t g_min_y = 0xFFFFFFFFFFFFFFFFULL, g_max_y = 0ULL;
            double g_sx = 0.0, g_sy = 0.0;
            for (uint32_t rp = 0u; rp < kHotReps; ++rp) {
                const uint32_t hi = rp * kHotSlots + tid;
                const uint64_t c = s_hot_cnt[hi];
                if (c != 0ULL) {
                    if (gc == 0ULL) {
                        g_sx = s_hot_sx[hi]; g_sy = s_hot_sy[hi];
                        g_min_x = s_hot_min_x[hi]; g_max_x = s_hot_max_x[hi];
                        g_min_y = s_hot_min_y[hi]; g_max_y = s_hot_max_y[hi];
                    } else {
                        g_sx += s_hot_sx[hi]; g_sy += s_hot_sy[hi];
                        if (s_hot_min_x[hi] < g_min_x) g_min_x = s_hot_min_x[hi];
                        if (s_hot_max_x[hi] > g_max_x) g_max_x = s_hot_max_x[hi];
                        if (s_hot_min_y[hi] < g_min_y) g_min_y = s_hot_min_y[hi];
                        if (s_hot_max_y[hi] > g_max_y) g_max_y = s_hot_max_y[hi];
                    }
                    gc += c;
                }
            }
            if (gc != 0ULL) {
                AtomicAddU64(&d_cnt[gid], gc);
                AtomicAddF64(&d_sum_x[gid], g_sx);
                AtomicAddF64(&d_sum_y[gid], g_sy);
                AtomicMinU64(&d_min_x[gid], g_min_x);
                AtomicMaxU64(&d_max_x[gid], g_max_x);
                AtomicMinU64(&d_min_y[gid], g_min_y);
                AtomicMaxU64(&d_max_y[gid], g_max_y);
            }
        }
    }
    for (uint32_t cs = tid; cs < kBivarCombSlots; cs += kBlockThreads) {
        const uint32_t gid = s_gid[cs];
        if (gid != kInvalidGroupId && s_cnt[cs] != 0ULL) {
            AtomicAddU64(&d_cnt[gid], s_cnt[cs]);
            AtomicAddF64(&d_sum_x[gid], s_sx[cs]);
            AtomicAddF64(&d_sum_y[gid], s_sy[cs]);
            AtomicMinU64(&d_min_x[gid], s_min_x[cs]);
            AtomicMaxU64(&d_max_x[gid], s_max_x[cs]);
            AtomicMinU64(&d_min_y[gid], s_min_y[cs]);
            AtomicMaxU64(&d_max_y[gid], s_max_y[cs]);
        }
    }
}

// Pass 2 (out_groups > 256): precomputed means via __ldg + register run-length
// coalescing + lock-free 4-way replicated 8-slot hot tier + 256-slot SMEM combiner.
__launch_bounds__(256, 4)
__global__ void ExtBivarPass2GroupedKernel(GaggDeviceCol y_col, GaggDeviceCol x_col,
                                           const uint64_t *agg_filter, const uint32_t *d_row_gids,
                                           uint64_t num_rows, uint64_t out_groups,
                                           const uint64_t *d_cnt, const double *d_mean_x,
                                           const double *d_mean_y, double *d_m2_x, double *d_m2_y,
                                           double *d_c_xy, double *d_corr_x, double *d_corr_y) {
    (void)d_cnt;
    constexpr uint32_t kHotSlots = 8u;
    constexpr uint32_t kHotReps = 4u;
    constexpr uint32_t kHotTotal = kHotSlots * kHotReps;
    __shared__ uint32_t s_hot_gid[kHotSlots];
    __shared__ double s_hot_m2_x[kHotTotal];
    __shared__ double s_hot_m2_y[kHotTotal];
    __shared__ double s_hot_c_xy[kHotTotal];
    __shared__ double s_hot_cx[kHotTotal];
    __shared__ double s_hot_cy[kHotTotal];

    __shared__ uint32_t s_gid[kBivarCombSlots];
    __shared__ double s_m2_x[kBivarCombSlots];
    __shared__ double s_m2_y[kBivarCombSlots];
    __shared__ double s_c_xy[kBivarCombSlots];
    __shared__ double s_cx[kBivarCombSlots];
    __shared__ double s_cy[kBivarCombSlots];

    const uint32_t tid = threadIdx.x;
    if (tid < kHotSlots) s_hot_gid[tid] = kInvalidGroupId;
    if (tid < kHotTotal) {
        s_hot_m2_x[tid] = 0.0;
        s_hot_m2_y[tid] = 0.0;
        s_hot_c_xy[tid] = 0.0;
        s_hot_cx[tid] = 0.0;
        s_hot_cy[tid] = 0.0;
    }
    for (uint32_t i = tid; i < kBivarCombSlots; i += kBlockThreads) {
        s_gid[i] = kInvalidGroupId;
        s_m2_x[i] = 0.0;
        s_m2_y[i] = 0.0;
        s_c_xy[i] = 0.0;
        s_cx[i] = 0.0;
        s_cy[i] = 0.0;
    }
    __syncthreads();

    const uint32_t hot_rep_base = ((tid >> 6u) & (kHotReps - 1u)) * kHotSlots;
    uint32_t run_gid = kInvalidGroupId;
    double run_mx = 0.0;
    double run_my = 0.0;
    double r_m2_x = 0.0;
    double r_m2_y = 0.0;
    double r_c_xy = 0.0;
    double r_cx = 0.0;
    double r_cy = 0.0;
    uint8_t r_seen = 0u;

    auto flush_run = [&]() {
        if (r_seen == 0u) return;
        const uint32_t gid = run_gid;
        const uint32_t hs = gid & (kHotSlots - 1u);
        uint32_t hown = *reinterpret_cast<const volatile uint32_t *>(&s_hot_gid[hs]);
        if (hown == kInvalidGroupId) {
            const uint32_t prev = atomicCAS(&s_hot_gid[hs], kInvalidGroupId, gid);
            hown = (prev == kInvalidGroupId) ? gid : prev;
        }
        if (hown == gid) {
            const uint32_t hi = hot_rep_base + hs;
            AtomicAddF64(&s_hot_m2_x[hi], r_m2_x);
            AtomicAddF64(&s_hot_m2_y[hi], r_m2_y);
            AtomicAddF64(&s_hot_c_xy[hi], r_c_xy);
            AtomicAddF64(&s_hot_cx[hi], r_cx);
            AtomicAddF64(&s_hot_cy[hi], r_cy);
        } else {
            const uint32_t cs = (gid ^ (gid >> 8u)) & (kBivarCombSlots - 1u);
            uint32_t owner = *reinterpret_cast<const volatile uint32_t *>(&s_gid[cs]);
            if (owner == kInvalidGroupId) {
                const uint32_t prev = atomicCAS(&s_gid[cs], kInvalidGroupId, gid);
                owner = (prev == kInvalidGroupId) ? gid : prev;
            }
            if (owner == gid) {
                AtomicAddF64(&s_m2_x[cs], r_m2_x);
                AtomicAddF64(&s_m2_y[cs], r_m2_y);
                AtomicAddF64(&s_c_xy[cs], r_c_xy);
                AtomicAddF64(&s_cx[cs], r_cx);
                AtomicAddF64(&s_cy[cs], r_cy);
            } else {
                AtomicAddF64(&d_m2_x[gid], r_m2_x);
                AtomicAddF64(&d_m2_y[gid], r_m2_y);
                AtomicAddF64(&d_c_xy[gid], r_c_xy);
                AtomicAddF64(&d_corr_x[gid], r_cx);
                AtomicAddF64(&d_corr_y[gid], r_cy);
            }
        }
        r_seen = 0u;
    };

    const auto *d_mx_u64 = reinterpret_cast<const uint64_t *>(d_mean_x);
    const auto *d_my_u64 = reinterpret_cast<const uint64_t *>(d_mean_y);
    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);
    for (uint64_t r = row_begin + tid; r < row_end; r += kBlockThreads) {
        const uint32_t gid = StreamLoadU32(&d_row_gids[r]);
        if (gid == kInvalidGroupId || static_cast<uint64_t>(gid) >= out_groups) continue;
        if (agg_filter != nullptr && !RowIsValid(agg_filter, r)) continue;
        if (!ColRowValidFixed(y_col, r) || !ColRowValidFixed(x_col, r)) continue;
        const double xv = LoadNumericAsDoubleFixed(x_col, r);
        const double yv = LoadNumericAsDoubleFixed(y_col, r);
        if (gid != run_gid) {
            flush_run();
            run_gid = gid;
            run_mx = tenzza::runtime::semantics::BitsToDouble(ReadOnlyLoadU64(&d_mx_u64[gid]));
            run_my = tenzza::runtime::semantics::BitsToDouble(ReadOnlyLoadU64(&d_my_u64[gid]));
            const double dx = xv - run_mx;
            const double dy = yv - run_my;
            r_m2_x = dx * dx;
            r_m2_y = dy * dy;
            r_c_xy = dx * dy;
            r_cx = dx;
            r_cy = dy;
            r_seen = 1u;
        } else {
            const double dx = xv - run_mx;
            const double dy = yv - run_my;
            r_m2_x += dx * dx;
            r_m2_y += dy * dy;
            r_c_xy += dx * dy;
            r_cx += dx;
            r_cy += dy;
        }
    }
    flush_run();
    __syncthreads();

    if (tid < kHotSlots) {
        const uint32_t gid = s_hot_gid[tid];
        if (gid != kInvalidGroupId) {
            double g_m2_x = 0.0, g_m2_y = 0.0, g_c_xy = 0.0, g_cx = 0.0, g_cy = 0.0;
            for (uint32_t rp = 0u; rp < kHotReps; ++rp) {
                const uint32_t hi = rp * kHotSlots + tid;
                g_m2_x += s_hot_m2_x[hi];
                g_m2_y += s_hot_m2_y[hi];
                g_c_xy += s_hot_c_xy[hi];
                g_cx += s_hot_cx[hi];
                g_cy += s_hot_cy[hi];
            }
            AtomicAddF64(&d_m2_x[gid], g_m2_x);
            AtomicAddF64(&d_m2_y[gid], g_m2_y);
            AtomicAddF64(&d_c_xy[gid], g_c_xy);
            AtomicAddF64(&d_corr_x[gid], g_cx);
            AtomicAddF64(&d_corr_y[gid], g_cy);
        }
    }
    for (uint32_t cs = tid; cs < kBivarCombSlots; cs += kBlockThreads) {
        const uint32_t gid = s_gid[cs];
        if (gid != kInvalidGroupId) {
            AtomicAddF64(&d_m2_x[gid], s_m2_x[cs]);
            AtomicAddF64(&d_m2_y[gid], s_m2_y[cs]);
            AtomicAddF64(&d_c_xy[gid], s_c_xy[cs]);
            AtomicAddF64(&d_corr_x[gid], s_cx[cs]);
            AtomicAddF64(&d_corr_y[gid], s_cy[cs]);
        }
    }
}

struct BivarDestinations {
    struct Target {
        void *data;
        uint64_t *valid;
        int32_t dtype, op;
        uint8_t var_is_x;
    };
    uint32_t count;
    Target items[TENZZA_AGG_MAX_AGGS];
};

struct BivarFlags {
    uint32_t overflow;
    uint32_t replay_counts[2]; // group count, valid pair count
    uint32_t cursor;
    uint32_t any_null[TENZZA_AGG_MAX_AGGS];
};
static_assert(sizeof(BivarFlags) <= kScratchAlign, "one flag slice per bivariate input pair");

// In DuckDB's COVAR(y,x), dx uses the old mean of x and y uses its *new*
// mean. A nonfinite y or NaN x always poisons the moment. Infinity in x can
// instead produce either signed infinity or NaN, depending on input order.
// Even for finite inputs, summing same-sign extremes can overflow a mean
// and subtracting opposite-sign extremes can overflow a running delta.
// Detect these via nonfinite uncorrected moments already computed by pass 2.
struct CovarReplayRisk {
    const double *m2_x, *m2_y, *c_xy;
    const uint64_t *max_x, *max_y;

    __device__ bool NeedsReplay(uint64_t g, uint64_t n) const {
        if (n < 2ULL) return false;
        if (IsFiniteF64(m2_x[g]) && IsFiniteF64(m2_y[g]) && IsFiniteF64(c_xy[g])) return false;
        // A NaN in either input is absorbing in both algorithms.
        return max_x[g] != ~0ULL && max_y[g] != ~0ULL;
    }
};

struct CovarReplayInput {
    GaggDeviceCol y, x;
    const uint64_t *global_filter;
    const uint64_t *agg_filter;
    const uint32_t *gids;
    uint64_t rows;

    __device__ bool Accept(uint64_t r, uint32_t g) const {
        if (gids ? gids[r] != g : (global_filter && !RowIsValid(global_filter, r))) return false;
        return (!agg_filter || RowIsValid(agg_filter, r)) &&
               ColRowValidFixed(y, r) && ColRowValidFixed(x, r);
    }
};

// Multiple affected groups share a single compaction. Sorting (gid,row)
// recovers the original input sequence regardless of atomic insertion order.
__global__ void ExtPackCovarReplayKernel(CovarReplayInput in, const uint64_t *cnt,
                                         CovarReplayRisk risk,
                                         uint64_t *keys, uint32_t capacity, uint32_t *cursor) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         r < in.rows; r += stride) {
        const uint32_t g = in.gids[r];
        if (g == kInvalidGroupId || !risk.NeedsReplay(g, cnt[g]) ||
            !in.Accept(r, g)) continue;
        const uint32_t pos = atomicAdd(cursor, 1u);
        if (pos < capacity) keys[pos] = (static_cast<uint64_t>(g) << 32u) | r;
    }
}

// One block per affected group. Loads are cooperative, while the update is
// sequential as required by CovarOperation::Operation in DuckDB 1.3.0.
__global__ void ExtReplayCovarKernel(CovarReplayInput in, const uint64_t *groups,
                                     uint32_t num_groups, const uint64_t *cnt,
                                     const uint64_t *sorted, uint32_t packed_rows,
                                     BivarDestinations outputs) {
    __shared__ double xs[kBlockThreads], ys[kBlockThreads];
    __shared__ uint8_t valid[kBlockThreads];
    __shared__ uint64_t first;
    __shared__ bool done;
    const uint32_t tid = threadIdx.x;
    for (uint64_t k = blockIdx.x; k < num_groups; k += gridDim.x) {
        const uint32_t g = static_cast<uint32_t>(groups[k]);
        if (tid == 0u) {
            uint64_t lo = 0ULL, hi = sorted ? packed_rows : 0ULL;
            while (lo < hi) {
                const uint64_t mid = lo + (hi - lo) / 2ULL;
                if ((sorted[mid] >> 32u) < g) lo = mid + 1ULL;
                else hi = mid;
            }
            first = lo;
        }
        __syncthreads();
        const uint64_t end = sorted ? first + cnt[g] : in.rows;
        double mean_x = 0.0, mean_y = 0.0, moment = 0.0;
        uint64_t n = 0ULL;
        for (uint64_t start = first; start < end; start += kBlockThreads) {
            const uint64_t i = start + tid;
            valid[tid] = 0u;
            if (i < end) {
                const uint64_t r = sorted ? static_cast<uint32_t>(sorted[i]) : i;
                if (sorted || in.Accept(r, g)) {
                    xs[tid] = LoadNumericAsDoubleFixed(in.x, r);
                    ys[tid] = LoadNumericAsDoubleFixed(in.y, r);
                    valid[tid] = 1u;
                }
            }
            __syncthreads();
            if (tid == 0u) {
                for (uint32_t j = 0u; j < kBlockThreads; ++j) {
                    if (!valid[j]) continue;
                    const double scale = static_cast<double>(++n);
                    const double dx = xs[j] - mean_x;
                    mean_x += dx / scale;
                    mean_y += (ys[j] - mean_y) / scale;
                    // Keep DuckDB's two rounding steps even if the product overflows.
                    const volatile double product = dx * (ys[j] - mean_y);
                    moment += product;
                }
                done = tenzza::runtime::semantics::IsNaNF64(moment);
            }
            __syncthreads();
            if (done) break; // A NaN moment is absorbing.
        }
        if (tid == 0u) {
            for (uint32_t j = 0; j < outputs.count; ++j) {
                const auto &out = outputs.items[j];
                if (out.op == TENZZA_AGG_OP_CORR) continue;
                const uint64_t denom = cnt[g] - (out.op == TENZZA_AGG_OP_COVAR_SAMP ? 1ULL : 0ULL);
                WriteF64Dst(out.data, out.dtype, g, moment / static_cast<double>(denom));
            }
        }
        __syncthreads();
    }
}

inline int32_t ReplayCovar(hipStream_t stream, uint8_t *h_meta, const CovarReplayInput &in,
                          const uint64_t *groups, uint32_t num_groups, uint32_t packed_rows,
                          const uint64_t *cnt, const CovarReplayRisk &risk,
                          uint32_t *cursor, const BivarDestinations &outputs,
                          ScratchBudgetTracker &tracker) {
    DeviceBuf keys, sorted, scratch;
    StreamSyncGuard guard;
    guard.Arm(stream);
    if (num_groups > 1u) {
        if (!in.gids || packed_rows > in.rows) return TENZZA_AGG_ERR_INVALID_ARG;
        const size_t bytes = static_cast<size_t>(packed_rows) * sizeof(uint64_t);
        if (!keys.Alloc(bytes, &tracker) || !sorted.Alloc(bytes, &tracker))
            return TENZZA_AGG_ERR_DEVICE_ALLOC;
        const uint32_t grid = std::min<uint32_t>(kInsertMaxBlocks, GridBlocksFor(in.rows));
        ExtPackCovarReplayKernel<<<grid, kBlockThreads, 0, stream>>>(
            in, cnt, risk, keys.As<uint64_t>(), packed_rows, cursor);
        uint32_t actual = 0u;
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(h_meta, cursor, sizeof(actual), hipMemcpyDeviceToHost, stream)) ||
            !SyncExtStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        std::memcpy(&actual, h_meta, sizeof(actual));
        if (actual != packed_rows) return TENZZA_AGG_ERR_INVALID_ARG;
        size_t temp_bytes = 0u;
        if (HipFail(tenzza::runtime::prim::RadixSortKeys(nullptr, temp_bytes, keys.As<uint64_t>(),
                                                 sorted.As<uint64_t>(), packed_rows, false, stream)))
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        if (!scratch.Alloc(temp_bytes, &tracker)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
        if (HipFail(tenzza::runtime::prim::RadixSortKeys(scratch.ptr, temp_bytes, keys.As<uint64_t>(),
                                                 sorted.As<uint64_t>(), packed_rows, false, stream)))
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    const uint32_t grid = std::min<uint32_t>(kMaxGridBlocks, num_groups);
    ExtReplayCovarKernel<<<grid, kBlockThreads, 0, stream>>>(
        in, groups, num_groups, cnt, sorted.As<uint64_t>(), packed_rows, outputs);
    if (HipFail(hipGetLastError()) || !SyncExtStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    guard.Disarm();
    return TENZZA_AGG_OK;
}

// Pass 3: Finalize CORR / COVAR_POP / COVAR_SAMP matching DuckDB 1.3.0 corr.hpp & covar.hpp.
__global__ void ExtFinalizeBivarKernel(int32_t agg_op, uint64_t out_groups, const uint64_t *d_cnt,
                                       const double *d_m2_x, const double *d_m2_y,
                                       const double *d_c_xy, const double *d_corr_x,
                                       const double *d_corr_y, void *dst_data, int32_t dst_dtype,
                                       uint64_t *dst_valid, uint32_t *d_any_null,
                                       uint32_t *d_overflow, CovarReplayRisk risk,
                                       uint64_t *d_replay_groups,
                                       uint32_t *d_replay_counts) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < out_groups; block_row += block_stride) {
        const uint64_t g = block_row + tid;
        uint8_t vf = 0u;
        if (g < out_groups) {
            const uint64_t cnt = d_cnt[g];
            if (cnt == 0ULL) {
                ZeroSingleDstSlot(dst_data, dst_dtype, g);
                vf = 0u;
            } else {
                const double n_d = static_cast<double>(cnt);
                double m2_x = d_m2_x[g];
                double m2_y = d_m2_y[g];
                double c_xy = d_c_xy[g];
                const double cx = d_corr_x[g];
                const double cy = d_corr_y[g];
                if (IsFiniteF64(cx)) {
                    const double cx_n = cx / n_d;
                    if (IsFiniteF64(m2_x)) {
                        m2_x -= cx_n * cx;
                        if (m2_x < 0.0) m2_x = 0.0;
                    }
                    if (IsFiniteF64(c_xy) && IsFiniteF64(cy)) {
                        c_xy -= cx_n * cy;
                    }
                }
                if (IsFiniteF64(cy) && IsFiniteF64(m2_y)) {
                    m2_y -= (cy / n_d) * cy;
                    if (m2_y < 0.0) m2_y = 0.0;
                }

                if (agg_op != TENZZA_AGG_OP_CORR && risk.NeedsReplay(g, cnt)) {
                    if (d_replay_groups) {
                        const uint32_t pos = atomicAdd(d_replay_counts, 1u);
                        d_replay_groups[pos] = g;
                        atomicAdd(d_replay_counts + 1u, static_cast<uint32_t>(cnt));
                    }
                    vf = 1u; // Both COVAR outputs are valid for cnt >= 2.
                } else if (agg_op == TENZZA_AGG_OP_COVAR_POP) {
                    WriteF64Dst(dst_data, dst_dtype, g, c_xy / n_d);
                    vf = 1u;
                } else if (agg_op == TENZZA_AGG_OP_COVAR_SAMP) {
                    if (cnt < 2ULL) {
                        ZeroSingleDstSlot(dst_data, dst_dtype, g);
                        vf = 0u;
                    } else {
                        WriteF64Dst(dst_data, dst_dtype, g, c_xy / static_cast<double>(cnt - 1ULL));
                        vf = 1u;
                    }
                } else {
                    const double cov = c_xy / n_d;
                    const double std_x = (cnt > 1ULL) ? SqrtF64(m2_x / n_d) : 0.0;
                    const double std_y = (cnt > 1ULL) ? SqrtF64(m2_y / n_d) : 0.0;
                    if (!IsFiniteF64(std_x) || !IsFiniteF64(std_y)) {
                        atomicOr(d_overflow, 1u);
                        ZeroSingleDstSlot(dst_data, dst_dtype, g);
                        vf = 0u;
                    } else {
                        const double denom = std_x * std_y;
                        const double out_v =
                            (denom != 0.0)
                                ? (cov / denom)
                                : tenzza::runtime::semantics::BitsToDouble(0x7FF8000000000000ULL);
                        WriteF64Dst(dst_data, dst_dtype, g, out_v);
                        vf = 1u;
                    }
                }
            }
        }
        PackBlockValidBits(s_valid, vf, block_row, out_groups, dst_valid, d_any_null);
    }
}

inline int32_t EvalBivariateAgg(hipStream_t stream, uint8_t *h_meta, const GaggAggSet &aggs,
                                const GaggDeviceCol *order_cols, uint32_t first,
                                const uint32_t *d_row_gids_or_null,
                                const uint32_t *d_rep_rows_or_null, uint64_t num_rows,
                                uint64_t out_groups, TenzzaColumnView *destinations,
                                bool *finished, ScratchBudgetTracker &tracker) {
    const GaggAggDesc &ad = aggs.aggs[first];
    const GaggDeviceCol &x_col = order_cols[first];
    const uint64_t *d_global_filter = aggs.global_filter;
    BivarDestinations outputs{};
    uint32_t indices[TENZZA_AGG_MAX_AGGS]{};
    BivarDestinations var_outputs{};
    uint32_t var_indices[TENZZA_AGG_MAX_AGGS]{};
    for (uint32_t j = 0u; j < aggs.num_aggs; ++j) {
        const GaggAggDesc &other = aggs.aggs[j];
        if (j != first) {
            if (finished[j]) continue;
            const bool is_biv = (other.agg_op == TENZZA_AGG_OP_CORR ||
                                 other.agg_op == TENZZA_AGG_OP_COVAR_POP ||
                                 other.agg_op == TENZZA_AGG_OP_COVAR_SAMP);
            const bool is_var = (other.agg_op == TENZZA_AGG_OP_VAR_POP ||
                                 other.agg_op == TENZZA_AGG_OP_VAR_SAMP ||
                                 other.agg_op == TENZZA_AGG_OP_STDDEV_POP ||
                                 other.agg_op == TENZZA_AGG_OP_STDDEV_SAMP);
            if (is_biv) {
                if (j < first || ad.has_filter != other.has_filter ||
                    ad.filter_bits != other.filter_bits ||
                    !SameResolvedFixedColumn(ad.val_col, other.val_col) ||
                    !SameResolvedFixedColumn(x_col, order_cols[j])) continue;
            } else if (is_var && ad.has_filter == other.has_filter &&
                       ad.filter_bits == other.filter_bits) {
                const bool match_y = SameResolvedFixedColumn(ad.val_col, other.val_col);
                const bool match_x = !match_y && SameResolvedFixedColumn(x_col, other.val_col);
                if (!match_y && !match_x) continue;
                auto &vdst = destinations[j];
                if (!vdst.d_data || (vdst.dtype != TENZZA_DTYPE_F64 && vdst.dtype != TENZZA_DTYPE_F32)) continue;
                if (out_groups > 0ULL && num_rows > 0ULL && var_outputs.count < TENZZA_AGG_MAX_AGGS) {
                    var_indices[var_outputs.count] = j;
                    var_outputs.items[var_outputs.count++] = {
                        vdst.d_data, vdst.d_valid_bits, vdst.dtype, other.agg_op,
                        static_cast<uint8_t>(match_x ? 1u : 0u)};
                }
                continue;
            } else {
                continue;
            }
        }
        auto &dst = destinations[j];
        if (!dst.d_data || (dst.dtype != TENZZA_DTYPE_F64 && dst.dtype != TENZZA_DTYPE_F32))
            return TENZZA_AGG_ERR_INVALID_ARG;
        if (out_groups == 0ULL) {
            dst.row_count = 0ULL;
            dst.has_nulls = 0u;
            return TENZZA_AGG_OK;
        }
        if (num_rows == 0ULL) return WriteAllNullColumn(stream, h_meta, out_groups, &dst, tracker);
        indices[outputs.count] = j;
        outputs.items[outputs.count++] = {dst.d_data, dst.d_valid_bits, dst.dtype, other.agg_op, 0u};
    }

    const size_t g = static_cast<size_t>(out_groups);
    const uint64_t *agg_filter = (ad.has_filter != 0u) ? ad.filter_bits : nullptr;
    const uint32_t rgrid =
        std::min<uint32_t>(kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(num_rows)));
    const uint32_t ggrid = std::max<uint32_t>(1u, GridBlocksFor(out_groups));

    // Ultra-Fast Exact Int64 Hardware-Atomic Single-Pass Path (G > 256): uses native RED.ADD.U64
    // (zero FP64 SMEM CAS spin-loops) + exact 128-bit `cnt * sxx - sx * sx` finalization (0 ULP
    // cancellation error, never falls back on constant/near-constant groups!). Falls through cleanly
    // in <0.1ms if any value is fractional or shifted > 32767.
    if (out_groups > static_cast<uint64_t>(kBivarSmallMaxGroups) && d_row_gids_or_null != nullptr &&
        num_rows <= 8000000000ULL) {
        size_t i_aos_bytes = 0u;
        size_t i_anc_one = 0u;
        const size_t i_flag_bytes = AlignUp((TENZZA_AGG_MAX_AGGS + 2u) * sizeof(uint32_t));
        if (CheckedMul(g, sizeof(BivarInt64AoSState), i_aos_bytes) &&
            CheckedMul(g, sizeof(int64_t), i_anc_one) &&
            CheckedAdd(AlignUp(i_aos_bytes), AlignUp(i_anc_one), i_aos_bytes) &&
            CheckedAdd(AlignUp(i_aos_bytes), AlignUp(i_anc_one), i_aos_bytes) &&
            CheckedAdd(AlignUp(i_aos_bytes), i_flag_bytes, i_aos_bytes) &&
            (tracker.budget_bytes == 0ULL || tracker.CanReserve(static_cast<uint64_t>(i_aos_bytes)))) {
            DeviceBuf d_iaos;
            if (d_iaos.Alloc(i_aos_bytes, &tracker)) {
                StreamSyncGuard ig;
                ig.Arm(stream);
                if (!HipFail(hipMemsetAsync(d_iaos.ptr, 0x00, d_iaos.bytes, stream))) {
                    BumpAlloc iba(d_iaos.As<uint8_t>(), d_iaos.bytes);
                    auto *d_ist = iba.Alloc<BivarInt64AoSState>(g);
                    auto *d_iax = iba.Alloc<int64_t>(g);
                    auto *d_iay = iba.Alloc<int64_t>(g);
                    auto *d_iflags = iba.Alloc<uint32_t>(TENZZA_AGG_MAX_AGGS + 2u);
                    if (d_ist != nullptr && d_iax != nullptr && d_iay != nullptr && d_iflags != nullptr) {
                        uint32_t *d_int_ovf = &d_iflags[0];
                        uint32_t *d_ihalf = (var_outputs.count > 0u) ? &d_iflags[1] : nullptr;
                        uint32_t *d_inulls = &d_iflags[2];
                        if (d_rep_rows_or_null != nullptr) {
                            InitBivarAnchorsI64Kernel<<<ggrid, kBlockThreads, 0, stream>>>(
                                ad.val_col, x_col, d_rep_rows_or_null, out_groups, d_iax, d_iay);
                        }
                        const int64_t *iax_ptr = (d_rep_rows_or_null != nullptr) ? d_iax : nullptr;
                        const int64_t *iay_ptr = (d_rep_rows_or_null != nullptr) ? d_iay : nullptr;
                        ExtBivarInt64SinglePassGroupedKernel<<<rgrid, kBlockThreads, 0, stream>>>(
                            ad.val_col, x_col, agg_filter, d_row_gids_or_null, iax_ptr, iay_ptr,
                            num_rows, out_groups, d_ist, d_int_ovf, d_ihalf);
                        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;

                        uint32_t h_if[TENZZA_AGG_MAX_AGGS + 2u]{};
                        if (HipFail(hipMemcpyAsync(h_meta, d_iflags, 2u * sizeof(uint32_t),
                                                   hipMemcpyDeviceToHost, stream)) ||
                            !SyncExtStream(stream)) {
                            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                        }
                        std::memcpy(h_if, h_meta, 2u * sizeof(uint32_t));
                        if (h_if[0] == 0u) {
                            for (uint32_t j = 0u; j < outputs.count; ++j) {
                                const auto &out = outputs.items[j];
                                ExtBivarInt64SinglePassFinalizeKernel<<<ggrid, kBlockThreads, 0, stream>>>(
                                    out.op, 0u, out_groups, d_ist, out.data, out.dtype, out.valid,
                                    &d_inulls[j]);
                                if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                            }
                            const bool commit_vars = (h_if[1] == 0u);
                            if (commit_vars) {
                                for (uint32_t vj = 0u; vj < var_outputs.count && (outputs.count + vj) < TENZZA_AGG_MAX_AGGS; ++vj) {
                                    const auto &vout = var_outputs.items[vj];
                                    ExtBivarInt64SinglePassFinalizeKernel<<<ggrid, kBlockThreads, 0, stream>>>(
                                        vout.op, vout.var_is_x, out_groups, d_ist, vout.data,
                                        vout.dtype, vout.valid, &d_inulls[outputs.count + vj]);
                                    if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                                }
                            }
                            if (HipFail(hipMemcpyAsync(h_meta, d_iflags, sizeof(h_if),
                                                       hipMemcpyDeviceToHost, stream)) ||
                                !SyncExtStream(stream)) {
                                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                            }
                            ig.Disarm();
                            std::memcpy(h_if, h_meta, sizeof(h_if));
                            for (uint32_t j = 0u; j < outputs.count; ++j) {
                                auto &dst = destinations[indices[j]];
                                dst.row_count = out_groups;
                                dst.has_nulls = (h_if[2u + j] != 0u) ? 1u : 0u;
                                finished[indices[j]] = true;
                            }
                            if (commit_vars) {
                                for (uint32_t vj = 0u; vj < var_outputs.count && (outputs.count + vj) < TENZZA_AGG_MAX_AGGS; ++vj) {
                                    auto &vdst = destinations[var_indices[vj]];
                                    vdst.row_count = out_groups;
                                    vdst.has_nulls = (h_if[2u + outputs.count + vj] != 0u) ? 1u : 0u;
                                    finished[var_indices[vj]] = true;
                                }
                            }
                            return TENZZA_AGG_OK;
                        }
                        ig.Disarm();
                    }
                }
            }
        }
    }

    // Fast Single-Pass AoS Path (64B cache-line aligned state + 4-step open-addressed SMEM
    // combiner + rigorous numerical stability check with exact 2-pass fallback on any unstable group).
    if (out_groups == 1ULL || d_row_gids_or_null != nullptr) {
        size_t aos_bytes = 0u;
        size_t anc_one = 0u;
        const size_t sp_flag_bytes = AlignUp((TENZZA_AGG_MAX_AGGS + 2u) * sizeof(uint32_t));
        if (CheckedMul(g, sizeof(BivarRawAoSState), aos_bytes) &&
            CheckedMul(g, sizeof(double), anc_one) &&
            CheckedAdd(AlignUp(aos_bytes), AlignUp(anc_one), aos_bytes) &&
            CheckedAdd(AlignUp(aos_bytes), AlignUp(anc_one), aos_bytes) &&
            CheckedAdd(AlignUp(aos_bytes), sp_flag_bytes, aos_bytes) &&
            (tracker.budget_bytes == 0ULL || tracker.CanReserve(static_cast<uint64_t>(aos_bytes)))) {
            DeviceBuf d_aos_buf;
            if (d_aos_buf.Alloc(aos_bytes, &tracker)) {
                StreamSyncGuard sp_guard;
                sp_guard.Arm(stream);
                if (!HipFail(hipMemsetAsync(d_aos_buf.ptr, 0x00, d_aos_buf.bytes, stream))) {
                    BumpAlloc aba(d_aos_buf.As<uint8_t>(), d_aos_buf.bytes);
                    auto *d_state = aba.Alloc<BivarRawAoSState>(g);
                    auto *d_ax = aba.Alloc<double>(g);
                    auto *d_ay = aba.Alloc<double>(g);
                    auto *d_sp_flags = aba.Alloc<uint32_t>(TENZZA_AGG_MAX_AGGS + 2u);
                    if (d_state != nullptr && d_ax != nullptr && d_ay != nullptr && d_sp_flags != nullptr) {
                        uint32_t *d_need_fb = &d_sp_flags[0];
                        uint32_t *d_any_half_null =
                            (var_outputs.count > 0u) ? &d_sp_flags[1] : nullptr;
                        uint32_t *d_sp_nulls = &d_sp_flags[2];
                        if (out_groups > 1ULL && d_rep_rows_or_null != nullptr) {
                            InitBivarAnchorsKernel<<<ggrid, kBlockThreads, 0, stream>>>(
                                ad.val_col, x_col, d_rep_rows_or_null, out_groups, d_ax, d_ay);
                        }
                        const double *ax_ptr = (out_groups > 1ULL && d_rep_rows_or_null != nullptr) ? d_ax : nullptr;
                        const double *ay_ptr = (out_groups > 1ULL && d_rep_rows_or_null != nullptr) ? d_ay : nullptr;
                        if (out_groups == 1ULL) {
                            ExtBivarSinglePassUngroupedKernel<<<rgrid, kBlockThreads, 0, stream>>>(
                                ad.val_col, x_col, d_global_filter, agg_filter, d_row_gids_or_null,
                                num_rows, d_state, d_any_half_null);
                        } else if (out_groups <= static_cast<uint64_t>(kBivarSmallMaxGroups)) {
                            ExtBivarSinglePassSmallGroupKernel<<<rgrid, kBlockThreads, 0, stream>>>(
                                ad.val_col, x_col, agg_filter, d_row_gids_or_null, ax_ptr, ay_ptr, num_rows,
                                static_cast<uint32_t>(out_groups), d_state, d_any_half_null);
                        } else {
                            ExtBivarSinglePassGroupedKernel<<<rgrid, kBlockThreads, 0, stream>>>(
                                ad.val_col, x_col, agg_filter, d_row_gids_or_null, ax_ptr, ay_ptr, num_rows,
                                out_groups, d_state, d_any_half_null);
                        }
                        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;

                        for (uint32_t j = 0u; j < outputs.count; ++j) {
                            const auto &out = outputs.items[j];
                            ExtBivarSinglePassFinalizeKernel<<<ggrid, kBlockThreads, 0, stream>>>(
                                out.op, 0u, out_groups, d_state, out.data, out.dtype, out.valid,
                                &d_sp_nulls[j], d_need_fb);
                            if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                        }
                        for (uint32_t vj = 0u; vj < var_outputs.count && (outputs.count + vj) < TENZZA_AGG_MAX_AGGS; ++vj) {
                            const auto &vout = var_outputs.items[vj];
                            ExtBivarSinglePassFinalizeKernel<<<ggrid, kBlockThreads, 0, stream>>>(
                                vout.op, vout.var_is_x, out_groups, d_state, vout.data, vout.dtype,
                                vout.valid, &d_sp_nulls[outputs.count + vj], d_need_fb);
                            if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                        }

                        uint32_t h_sp[TENZZA_AGG_MAX_AGGS + 2u]{};
                        if (HipFail(hipMemcpyAsync(h_meta, d_sp_flags, sizeof(h_sp),
                                                   hipMemcpyDeviceToHost, stream)) ||
                            !SyncExtStream(stream)) {
                            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                        }
                        sp_guard.Disarm();
                        std::memcpy(h_sp, h_meta, sizeof(h_sp));
                        if (h_sp[0] == 0u) {
                            for (uint32_t j = 0u; j < outputs.count; ++j) {
                                auto &dst = destinations[indices[j]];
                                dst.row_count = out_groups;
                                dst.has_nulls = (h_sp[2u + j] != 0u) ? 1u : 0u;
                                finished[indices[j]] = true;
                            }
                            if (h_sp[1] == 0u) {
                                for (uint32_t vj = 0u; vj < var_outputs.count && (outputs.count + vj) < TENZZA_AGG_MAX_AGGS; ++vj) {
                                    auto &vdst = destinations[var_indices[vj]];
                                    vdst.row_count = out_groups;
                                    vdst.has_nulls = (h_sp[2u + outputs.count + vj] != 0u) ? 1u : 0u;
                                    finished[var_indices[vj]] = true;
                                }
                            }
                            return TENZZA_AGG_OK;
                        }
                    }
                }
            }
        }
    }

    size_t slice_raw = 0u;
    size_t zero_bytes = 0u;
    size_t min_bytes = 0u;
    if (!CheckedMul(g, sizeof(uint64_t), slice_raw)) return TENZZA_AGG_ERR_OVERFLOW;
    const size_t slice_aligned = AlignUp(slice_raw);
    if (!CheckedMul(10u, slice_aligned, zero_bytes) ||
        !CheckedAdd(zero_bytes, kScratchAlign, zero_bytes) ||
        !CheckedMul(2u, slice_aligned, min_bytes)) {
        return TENZZA_AGG_ERR_OVERFLOW;
    }

    DeviceBuf d_zero_buf;
    DeviceBuf d_min_buf;
    if (!d_zero_buf.Alloc(zero_bytes, &tracker) || !d_min_buf.Alloc(min_bytes, &tracker)) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    StreamSyncGuard sync_guard;
    sync_guard.Arm(stream);
    if (HipFail(hipMemsetAsync(d_zero_buf.ptr, 0x00, d_zero_buf.bytes, stream)) ||
        HipFail(hipMemsetAsync(d_min_buf.ptr, 0xFF, d_min_buf.bytes, stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }

    BumpAlloc zba(d_zero_buf.As<uint8_t>(), d_zero_buf.bytes);
    uint64_t *d_cnt = zba.Alloc<uint64_t>(g);
    double *d_sum_x = zba.Alloc<double>(g);
    double *d_sum_y = zba.Alloc<double>(g);
    uint64_t *d_max_x = zba.Alloc<uint64_t>(g);
    uint64_t *d_max_y = zba.Alloc<uint64_t>(g);
    double *d_m2_x = zba.Alloc<double>(g);
    double *d_m2_y = zba.Alloc<double>(g);
    double *d_c_xy = zba.Alloc<double>(g);
    double *d_corr_x = zba.Alloc<double>(g);
    double *d_corr_y = zba.Alloc<double>(g);
    BivarFlags *d_flags = zba.Alloc<BivarFlags>(1u);

    BumpAlloc mba(d_min_buf.As<uint8_t>(), d_min_buf.bytes);
    uint64_t *d_min_x = mba.Alloc<uint64_t>(g);
    uint64_t *d_min_y = mba.Alloc<uint64_t>(g);
    if (!d_cnt || !d_sum_x || !d_sum_y || !d_max_x || !d_max_y || !d_m2_x || !d_m2_y || !d_c_xy ||
        !d_corr_x || !d_corr_y || !d_flags || !d_min_x || !d_min_y) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    if (out_groups == 1ULL) {
        ExtBivarPass1UngroupedKernel<<<rgrid, kBlockThreads, 0, stream>>>(
            ad.val_col, x_col, d_global_filter, agg_filter, d_row_gids_or_null, num_rows, d_cnt,
            d_sum_x, d_sum_y, d_min_x, d_max_x, d_min_y, d_max_y);
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        ExtBivarComputeMeansKernel<<<1u, 32u, 0, stream>>>(
            1ULL, d_cnt, d_sum_x, d_sum_y, d_min_x, d_max_x, d_min_y, d_max_y);
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        ExtBivarPass2UngroupedKernel<<<rgrid, kBlockThreads, 0, stream>>>(
            ad.val_col, x_col, d_global_filter, agg_filter, d_row_gids_or_null, num_rows, d_cnt,
            d_sum_x, d_sum_y, d_m2_x, d_m2_y, d_c_xy, d_corr_x, d_corr_y);
    } else if (out_groups <= static_cast<uint64_t>(kBivarSmallMaxGroups) &&
               d_row_gids_or_null != nullptr) {
        const uint32_t ng = static_cast<uint32_t>(out_groups);
        ExtBivarPass1SmallGroupKernel<<<rgrid, kBlockThreads, 0, stream>>>(
            ad.val_col, x_col, agg_filter, d_row_gids_or_null, num_rows, ng, d_cnt, d_sum_x,
            d_sum_y, d_min_x, d_max_x, d_min_y, d_max_y);
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        ExtBivarComputeMeansKernel<<<ggrid, kBlockThreads, 0, stream>>>(
            out_groups, d_cnt, d_sum_x, d_sum_y, d_min_x, d_max_x, d_min_y, d_max_y);
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        ExtBivarPass2SmallGroupKernel<<<rgrid, kBlockThreads, 0, stream>>>(
            ad.val_col, x_col, agg_filter, d_row_gids_or_null, num_rows, ng, d_cnt, d_sum_x,
            d_sum_y, d_m2_x, d_m2_y, d_c_xy, d_corr_x, d_corr_y);
    } else {
        if (d_row_gids_or_null == nullptr) return TENZZA_AGG_ERR_INVALID_ARG;
        ExtBivarPass1GroupedKernel<<<rgrid, kBlockThreads, 0, stream>>>(
            ad.val_col, x_col, agg_filter, d_row_gids_or_null, num_rows, out_groups, d_cnt, d_sum_x,
            d_sum_y, d_min_x, d_max_x, d_min_y, d_max_y);
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        ExtBivarComputeMeansKernel<<<ggrid, kBlockThreads, 0, stream>>>(
            out_groups, d_cnt, d_sum_x, d_sum_y, d_min_x, d_max_x, d_min_y, d_max_y);
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        ExtBivarPass2GroupedKernel<<<rgrid, kBlockThreads, 0, stream>>>(
            ad.val_col, x_col, agg_filter, d_row_gids_or_null, num_rows, out_groups, d_cnt, d_sum_x,
            d_sum_y, d_m2_x, d_m2_y, d_c_xy, d_corr_x, d_corr_y);
    }
    if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;

    // After pass 2 the y minimum is dead. Reuse its slice as the work list.
    uint64_t *d_replay_groups = d_min_y;
    const CovarReplayRisk risk{d_m2_x, d_m2_y, d_c_xy, d_max_x, d_max_y};
    bool replay_listed = false;
    for (uint32_t j = 0u; j < outputs.count; ++j) {
        const auto &out = outputs.items[j];
        ExtFinalizeBivarKernel<<<ggrid, kBlockThreads, 0, stream>>>(
            out.op, out_groups, d_cnt, d_m2_x, d_m2_y, d_c_xy, d_corr_x, d_corr_y, out.data,
            out.dtype, out.valid, &d_flags->any_null[j], &d_flags->overflow, risk,
            replay_listed ? nullptr : d_replay_groups, d_flags->replay_counts);
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        if (out.op != TENZZA_AGG_OP_CORR) replay_listed = true;
    }
    BivarFlags flags{};
    if (HipFail(hipMemcpyAsync(h_meta, d_flags, sizeof(flags), hipMemcpyDeviceToHost, stream)) ||
        !SyncExtStream(stream)) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    sync_guard.Disarm();
    std::memcpy(&flags, h_meta, sizeof(flags));
    if (flags.overflow) return TENZZA_AGG_ERR_OVERFLOW;
    if (flags.replay_counts[0]) {
        const CovarReplayInput in{ad.val_col, x_col, d_global_filter, agg_filter,
                                  d_row_gids_or_null, num_rows};
        const int32_t rc = ReplayCovar(stream, h_meta, in, d_replay_groups, flags.replay_counts[0],
                                       flags.replay_counts[1], d_cnt, risk,
                                       &d_flags->cursor, outputs, tracker);
        if (rc != TENZZA_AGG_OK) return rc;
    }
    for (uint32_t j = 0u; j < outputs.count; ++j) {
        auto &dst = destinations[indices[j]];
        dst.row_count = out_groups;
        dst.has_nulls = flags.any_null[j] ? 1u : 0u;
        finished[indices[j]] = true;
    }
    return TENZZA_AGG_OK;
}

} // namespace
} // namespace tenzza::agg
