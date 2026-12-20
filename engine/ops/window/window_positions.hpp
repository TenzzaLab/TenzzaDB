// SPDX-License-Identifier: Apache-2.0
// Included from the window device TU after its stream and grid helpers.
#pragma once

namespace tenzza::window::ext {

// These use partition and peer bounds already computed for the window.
// Fractional ranks always use the whole partition in the absence of an
// argument ORDER BY. The planner rejects argument-level ordering separately.
__global__ void RelativeRankKernel(bool cumulative, uint64_t n, const uint32_t *rows,
                                   const uint32_t *parts, const uint32_t *starts,
                                   const uint32_t *peers, const uint32_t *peer_starts,
                                   double *out) {
    TENZZA_WIN_GRID_STRIDE(s, n) {
        const uint32_t part = parts[s];
        const uint32_t first = starts[part];
        const uint32_t count = starts[part + 1u] - first;
        const uint32_t numerator = peer_starts[peers[s] + static_cast<uint32_t>(cumulative)] - first;
        const uint32_t denominator = count - static_cast<uint32_t>(!cumulative);
        out[rows[s]] = denominator ? static_cast<double>(numerator) / denominator : 0.0;
    }
}

__global__ void NtileKernel(WinDeviceCol buckets, uint64_t n, const uint32_t *rows,
                             const uint32_t *parts, const uint32_t *starts, int64_t *out,
                             uint8_t *valid, uint32_t *status) {
    TENZZA_WIN_GRID_STRIDE(s, n) {
        const uint32_t row = rows[s];
        const bool present = WinColRowValid(buckets, row);
        const int64_t requested = present ? ReadWindowIndex(buckets, row) : 0;
        if (requested <= 0) {
            if (present) atomicOr(status, kBadBucketCount);
            out[row] = 0;
            valid[row] = 0u;
            continue;
        }
        const uint32_t part = parts[s];
        const uint32_t count = starts[part + 1u] - starts[part];
        const uint32_t pos = static_cast<uint32_t>(s - starts[part]);
        const uint32_t groups = requested >= count ? count : static_cast<uint32_t>(requested);
        const uint32_t small = count / groups;
        const uint32_t extra = count % groups;
        const uint64_t cutoff = static_cast<uint64_t>(extra) * (small + 1ULL);
        out[row] = pos < cutoff ? 1LL + pos / (small + 1ULL)
                                : 1LL + extra + (pos - cutoff) / small;
        valid[row] = 1u;
    }
}

int32_t EvalDistributionWindow(const WindowOrder &order, int32_t fn, const WinDeviceCol &value,
                               uint64_t n, TenzzaColumnView &dst, uint8_t *valid, uint32_t *status) {
    const auto stream = order.lease.stream();
    const uint32_t grid = GridBlocksFor(n);
    if (fn == TENZZA_WIN_NTILE) {
        if (HipFail(hipMemsetAsync(status, 0, sizeof(uint32_t), stream)))
            return TENZZA_WIN_ERR_KERNEL_LAUNCH;
        NtileKernel<<<grid, kBlockThreads, 0, stream>>>(
            value, n, order.rows, order.parts, order.part_starts,
            static_cast<int64_t *>(dst.d_data), valid, status);
    } else {
        RelativeRankKernel<<<grid, kBlockThreads, 0, stream>>>(
            fn == TENZZA_WIN_CUME_DIST, n, order.rows, order.parts, order.part_starts,
            order.peers, order.peer_starts, static_cast<double *>(dst.d_data));
    }
    return HipFail(hipGetLastError()) ? TENZZA_WIN_ERR_KERNEL_LAUNCH : TENZZA_WIN_OK;
}

__global__ void NthRowKernel(int32_t kind, TenzzaWindowBoundedFrameSpec bounds,
                              const uint32_t *rows, const uint32_t *parts, const uint32_t *starts,
                              const uint32_t *peers, const uint32_t *peer_starts,
                              WinDeviceCol positions, uint64_t n, int32_t *out) {
    TENZZA_WIN_GRID_STRIDE(s, n) {
        const uint32_t row = rows[s];
        const int64_t index = WinColRowValid(positions, row) ? ReadWindowIndex(positions, row) : 0;
        uint64_t first, lo, hi;
        if (index <= 0 || !ComputeFrameBounds(kind, bounds, s, parts, starts, peers, peer_starts,
                                              first, lo, hi) ||
            static_cast<uint64_t>(index) > hi - lo + 1u) {
            out[row] = -1;
        } else {
            out[row] = static_cast<int32_t>(rows[lo + static_cast<uint64_t>(index) - 1u]);
        }
    }
}

} // namespace tenzza::window::ext
