// SPDX-License-Identifier: Apache-2.0
// Window means preserve the original calendar components, not their sort key.
#pragma once

#include "runtime/tcr_temporal_average.hpp"
#include "tcr/tcr_window_bounded_common.hpp"

namespace tqex_tcr_win_ext {

// Equal comparison keys can carry distinct values, e.g. one month and
// thirty days. Match DuckDB's order-insensitive segment-tree visitation:
// aligned internal runs from lower to higher levels, then ragged leaves.
// Each contiguous run still uses the existing range-minimum index.
__device__ inline uint32_t SelectFrameExtremum(
    uint64_t first, uint64_t begin, uint64_t end, const uint32_t *vals, const uint32_t *pref,
    const uint32_t *suff, const uint32_t *st, uint64_t blocks, RowExtremumOp op) {
    uint32_t winner = kNullRowSentinel;
    auto visit = [&](uint64_t a, uint64_t b) {
        if (a < b)
            winner = op(winner, QueryRmqRange(first + a, first + b - 1u, vals, pref, suff,
                                               st, blocks, op));
    };
    begin -= first;
    end -= first;
    const uint64_t left = (begin + kWindowFanout - 1u) / kWindowFanout * kWindowFanout;
    const uint64_t right = end / kWindowFanout * kWindowFanout;
    if (left >= right) {
        visit(begin, end);
        return winner;
    }
    uint64_t a = left, b = right;
    for (uint64_t span = kWindowFanout * kWindowFanout; a < b; span *= kWindowFanout) {
        if (a / span == b / span) {
            visit(a, b);
            break;
        }
        const uint64_t l = (a + span - 1u) / span * span;
        const uint64_t r = b / span * span;
        visit(a, l);
        visit(r, b);
        a = l;
        b = r;
    }
    visit(begin, left);
    visit(right, end);
    return winner;
}

// The row-ID bound gives signed 64-bit month/day totals and 96-bit tick
// totals. Keep them wide until the requested interval has been isolated.
struct IntervalPrefix {
    int64_t months;
    int64_t days;
    TqexTcrI128 ticks;
    uint32_t count;
    uint32_t large;
};

struct AddIntervalPrefix {
    __host__ __device__ inline IntervalPrefix operator()(const IntervalPrefix &a,
                                                         const IntervalPrefix &b) const {
        return IntervalPrefix{a.months + b.months, a.days + b.days, AddI128Vals(a.ticks, b.ticks),
                              a.count + b.count, a.large + b.large};
    }
};

__global__ void PrepareIntervalPrefixKernel(const uint32_t *rows, WinDeviceCol col, uint64_t n,
                                            int64_t safe_date, int64_t safe_time,
                                            IntervalPrefix *prefix) {
    TQEX_WIN_GRID_STRIDE(i, n) {
        const uint32_t r = rows[i];
        IntervalPrefix v{};
        if (WinColRowValid(col, r)) {
            const auto packed = static_cast<const TqexTcrI128 *>(col.data)[r];
            int64_t micros;
            tqex_expr_cast::UnpackIntervalFields(tqex_semantics::SignedI128{packed.lo, packed.hi},
                                                v.months, v.days, micros);
            v.ticks = TqexTcrI128{static_cast<uint64_t>(micros), micros < 0 ? -1LL : 0LL};
            v.count = 1u;
            v.large = v.months < -safe_date || v.months > safe_date ||
                      v.days < -safe_date || v.days > safe_date ||
                      micros < -safe_time || micros > safe_time;
        }
        prefix[i] = v;
    }
}

__device__ inline IntervalPrefix IntervalRange(const IntervalPrefix *prefix, uint64_t first,
                                              uint64_t begin, uint64_t end) {
    auto v = prefix[end - 1u];
    if (begin > first) {
        const auto left = prefix[begin - 1u];
        v.months -= left.months;
        v.days -= left.days;
        v.ticks = SubI128Vals(v.ticks, left.ticks);
        v.count -= left.count;
        v.large -= left.large;
    }
    return v;
}

__device__ inline bool IntervalFits(const IntervalPrefix &v) {
    return v.months >= INT32_MIN && v.months <= INT32_MAX &&
           v.days >= INT32_MIN && v.days <= INT32_MAX &&
           v.ticks.hi == (static_cast<int64_t>(v.ticks.lo) < 0 ? -1LL : 0LL);
}

// Unlike HUGEINT, DuckDB also checks every INTERVAL state combination.
__device__ inline bool IntervalNodeOverflow(const IntervalPrefix *prefix, uint64_t s,
                                            uint64_t first, uint64_t end, int32_t kind) {
    if (!prefix[s].large) return false;
    if (kind == TQEX_WIN_FRAME_FULL_PARTITION) return !IntervalFits(prefix[s]);
    const uint64_t pos = s - first;
    for (uint64_t size = kWindowFanout; ; size *= kWindowFanout) {
        if (!IntervalFits(IntervalRange(prefix, first, s - pos % size, s + 1u))) return true;
        if (size >= end - first || ((pos + 1u) % size && s + 1u != end)) return false;
    }
}

__device__ inline bool IntervalFrameOverflow(const IntervalPrefix *prefix, uint64_t first,
                                             uint64_t lo, uint64_t end) {
    const uint64_t begin = lo;
    uint64_t step = 1u;
    while (lo < end) {
        while (step * kWindowFanout <= end - lo && !((lo - first) % (step * kWindowFanout)))
            step *= kWindowFanout;
        while (step > end - lo) step /= kWindowFanout;
        lo += step;
        if (!IntervalFits(IntervalRange(prefix, first, begin, lo))) return true;
    }
    return false;
}

__global__ void AverageIntervalWindowKernel(
    int32_t kind, TqexTcrWindowBoundedFrameSpec bounds, const uint32_t *rows,
    const uint32_t *part, const uint32_t *starts, const uint32_t *peers, const uint32_t *peer_starts,
    const IntervalPrefix *prefix, uint64_t n, TqexTcrI128 *dst, uint8_t *valid, uint32_t *status) {
    TQEX_WIN_GRID_STRIDE(s, n) {
        const auto r = rows[s];
        dst[r] = TqexTcrI128{};
        valid[r] = 0u;
        uint64_t first, lo, hi;
        const bool nonempty = ComputeFrameBounds(kind, bounds, s, part, starts, peers, peer_starts,
                                                 first, lo, hi);
        if (IntervalNodeOverflow(prefix, s, first, starts[part[s] + 1u], kind)) {
            atomicOr(status, kWindowOverflow);
            continue;
        }
        if (!nonempty) continue;
        const auto frame = IntervalRange(prefix, first, lo, hi + 1u);
        if (!frame.count) continue;
        if (!IntervalFits(frame) || (frame.large && frame.count > 2u &&
             kind != TQEX_WIN_FRAME_FULL_PARTITION && IntervalFrameOverflow(prefix, first, lo, hi + 1u))) {
            atomicOr(status, kWindowOverflow);
            continue;
        }
        tqex_temporal::IntervalSum sum{static_cast<int32_t>(frame.months),
                                       static_cast<int32_t>(frame.days),
                                       static_cast<int64_t>(frame.ticks.lo)};
        tqex_semantics::SignedI128 result{};
        if (!tqex_temporal::AverageInterval(sum, frame.count, result)) {
            atomicOr(status, kWindowOverflow);
            continue;
        }
        dst[r] = TqexTcrI128{result.lo, result.hi};
        valid[r] = 1u;
    }
}

} // namespace tqex_tcr_win_ext
