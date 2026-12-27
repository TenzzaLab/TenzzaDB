// SPDX-License-Identifier: LicenseRef-MITNAR-1.0
// Floating quantile selection for CUDA and HIP. Only active rows appear
// here. Their initial order within each group is the original input order.
#pragma once

#include "common/semantics/quantile_selection.hpp"
#include "runtime/cancellation.hpp"
#include "tenzza_agg_api.h"

namespace tenzza::agg::selection {
namespace quantile = tenzza::common::quantile;

struct Column {
    const void *data;
    const int32_t *index;
    bool single;
    bool descending;

    TENZZA_HD double Read(uint32_t row) const {
        const uint32_t physical = index ? static_cast<uint32_t>(index[row]) : row;
        return single ? static_cast<double>(static_cast<const float *>(data)[physical])
                      : static_cast<const double *>(data)[physical];
    }
    TENZZA_HD bool operator()(uint32_t a, uint32_t b) const {
        return descending ? Read(a) > Read(b) : Read(a) < Read(b);
    }
};

constexpr uint32_t kThreads = 256u;

struct Tile {
    uint32_t scan[kThreads];
    uint32_t chunk[17];
    uint32_t cut;
    uint32_t cancel;

    // Each half-word independently counts at most 256 positions. The two
    // lists can overlap because equal keys stop both partition scans.
    __device__ uint32_t Prefix(uint32_t mask, uint32_t &total) {
        const uint32_t tid = threadIdx.x;
        scan[tid] = mask;
        __syncthreads();
        if (tid < 16u) {
            uint32_t local = 0u;
            for (uint32_t i = 16u * tid; i < 16u * (tid + 1u); ++i) {
                const uint32_t v = scan[i];
                scan[i] = local;
                local += v;
            }
            chunk[tid] = local;
        }
        __syncthreads();
        if (tid == 0u) {
            uint32_t sum = 0u;
            for (uint32_t i = 0; i < 16u; ++i) {
                const uint32_t v = chunk[i];
                chunk[i] = sum;
                sum += v;
            }
            chunk[16] = sum;
        }
        __syncthreads();
        const uint32_t offset = chunk[tid / 16u] + scan[tid];
        total = chunk[16];
        __syncthreads();
        return offset;
    }

    // Pair the kth forward stop with the kth backward stop until they
    // cross. Every pair is disjoint. The new forward sentinel is the last
    // right-hand row swapped in, which can precede the next forward stop.
    __device__ bool Select(uint32_t *rows, uint32_t n, uint32_t target, Column less,
                           uint32_t *left, uint32_t *right, const volatile uint32_t *abort) {
        const uint32_t tid = threadIdx.x;
        unsigned depth = quantile::SelectionDepth(n);
        while (n > kThreads && depth) {
            --depth;
            if (tid == 0u) quantile::MovePivot(rows, n, less);
            __syncthreads();
            const double pivot = less.Read(rows[0]);
            uint32_t nl = 0u, nr = 0u;
            for (uint64_t base = 1u; base < n; base += kThreads) {
                if (((base - 1u) % (256u * kThreads)) == 0u) {
                    if (tid == 0u) cancel = tenzza::runtime::DeviceCancelFlagTripped(abort);
                    __syncthreads();
                    if (cancel) return false;
                }
                const uint64_t i = base + tid;
                uint32_t mask = 0u;
                if (i < n) {
                    const double v = less.Read(rows[i]);
                    const bool before = less.descending ? v > pivot : v < pivot;
                    const bool after = less.descending ? v < pivot : v > pivot;
                    mask = (before ? 0u : 1u) | (after ? 0u : (1u << 16u));
                }
                uint32_t total;
                const uint32_t prefix = Prefix(mask, total);
                if (mask & 1u) left[nl + (prefix & 65535u)] = static_cast<uint32_t>(i);
                if (mask >> 16u) right[nr + (prefix >> 16u)] = static_cast<uint32_t>(i);
                nl += total & 65535u;
                nr += total >> 16u;
            }
            __syncthreads();
            const uint32_t pairs = nl < nr ? nl : nr;
            if (tid == 0u) {
                uint32_t lo = 0u, hi = pairs;
                while (lo < hi) {
                    const uint32_t mid = lo + (hi - lo) / 2u;
                    if (left[mid] < right[nr - 1u - mid]) lo = mid + 1u;
                    else hi = mid;
                }
                cut = lo < nl ? left[lo] : n;
                if (lo && right[nr - lo] < cut) cut = right[nr - lo];
            }
            for (uint64_t i = tid; i < pairs; i += kThreads) {
                const uint32_t a = left[i], b = right[nr - 1u - i];
                if (a < b) quantile::ExchangeRows(rows[a], rows[b]);
            }
            __syncthreads();
            const uint32_t split = cut;
            if (split <= target) {
                rows += split;
                n -= split;
                target -= split;
            } else {
                n = split;
            }
        }
        if (tid == 0u) quantile::SelectTail(rows, n, target, depth, less);
        __syncthreads();
        return true;
    }
};

__device__ inline void StoreValue(void *dst, bool single, uint64_t index, double value) {
    if (single) static_cast<float *>(dst)[index] = static_cast<float>(value);
    else static_cast<double *>(dst)[index] = value;
}

// A scalar call starts afresh. A list reuses its mutated suffix starting
// at the preceding lower rank, including when the probability repeats.
static __global__ void SelectKernel(Column col, uint32_t *rows, uint32_t *scratch,
                                    const uint32_t *starts, const uint32_t *ends,
                                    uint64_t groups, uint32_t count, bool continuous,
                                    TenzzaAggExtSpec spec, TenzzaAggExtSpec previous,
                                    const uint32_t *offsets, uint32_t slot,
                                    void *values, bool single_output, int32_t *picks,
                                    const volatile uint32_t *abort) {
    __shared__ Tile tile;
    for (uint64_t g = blockIdx.x; g < groups; g += gridDim.x) {
        const uint32_t start = starts ? starts[g] : 0u;
        const uint32_t n = ends ? ends[g] - start : count;
        if (!n) continue;
        const auto rank = quantile::Ranks(n, continuous, spec);
        const uint32_t prior = quantile::Ranks(n, continuous, previous).lo;
        const uint32_t begin = prior <= rank.lo ? prior : 0u;
        uint32_t *group = rows + start;
        uint32_t *left = scratch + start, *right = scratch + count + start;
        if (!tile.Select(group + begin, n - begin, rank.lo - begin, col, left, right, abort))
            return;
        if (rank.lo != rank.hi &&
            !tile.Select(group + rank.lo, n - rank.lo, rank.hi - rank.lo, col, left, right, abort))
            return;
        if (threadIdx.x == 0u && offsets) {
            const uint32_t pos = offsets[g] + slot;
            if (values) {
                const double result = quantile::InterpolateFloating(
                    col.Read(group[rank.lo]), col.Read(group[rank.hi]), rank.fraction, col.single);
                StoreValue(values, single_output, pos, result);
            } else {
                picks[pos] = static_cast<int32_t>(group[rank.lo]);
            }
        }
        __syncthreads();
    }
}

} // namespace tenzza::agg::selection
