// SPDX-License-Identifier: LicenseRef-MITNAR-1.0
// DuckDB PhysicalStreamingWindow updates one state in input order. A
// finalize happens on every row, including skipped and NULL inputs.
#pragma once

#include "common/semantics/quantile_list.hpp"
#include "ops/agg/agg_string_list.hpp"
#include "ops/agg/quantile_selection.hpp"

namespace tenzza::agg::t1 {
namespace {
namespace running {
namespace q = tenzza::common::quantile;

struct Output {
    selection::Column col;
    const TenzzaAggExtSpec *points;
    uint32_t count;
    bool continuous;
    void *values;

    __device__ void Write(uint32_t row, uint32_t point, uint32_t lo, uint32_t hi, double frac) const {
        const double value = q::InterpolateFloating(col.Read(lo), col.Read(hi), frac, col.single);
        selection::StoreValue(values, col.single, static_cast<uint64_t>(row) * count + point, value);
    }
};

__global__ void LayoutKernel(uint32_t n, uint32_t first, uint32_t count,
                             uint64_t *validity, uint32_t *offsets) {
    __shared__ uint8_t valid[kBlockThreads];
    const uint32_t stride = gridDim.x * kBlockThreads;
    for (uint32_t base = blockIdx.x * kBlockThreads; base < n; base += stride) {
        const uint32_t i = base + threadIdx.x;
        if (offsets && i < n) offsets[i] = i < first ? 0u : (i - first) * count;
        if (validity) PackBlockValidBits(valid, i >= first, base, n, validity, nullptr);
    }
    if (offsets && !blockIdx.x && !threadIdx.x) offsets[n] = (n - first) * count;
}

// Rows are precompacted in input order. Each update exposes one more
// entry at the end of the mutable prefix. The suffix is never touched.
__global__ void FinalizePrefixesKernel(Output out, const uint32_t *order, const uint64_t *active,
                                       uint32_t first, uint32_t n, uint32_t *rows, uint32_t *scratch,
                                       uint32_t count, const volatile uint32_t *abort) {
    __shared__ selection::Tile tile;
    uint32_t size = 0u;
    for (uint32_t i = first; i < n; ++i) {
        if ((i & 255u) == 0u) {
            if (threadIdx.x == 0u) tile.cancel = tenzza::runtime::DeviceCancelFlagTripped(abort);
            __syncthreads();
            if (tile.cancel) return;
            __syncthreads();
        }
        if (BitmaskValid(active, i)) ++size;
        uint32_t begin = 0u;
        for (uint32_t j = 0; j < out.count; ++j) {
            const uint32_t point = order[j];
            const auto rank = q::Ranks(size, out.continuous, out.points[point]);
            if (begin > rank.lo) begin = 0u;
            if (!tile.Select(rows + begin, size - begin, rank.lo - begin, out.col,
                             scratch, scratch + count, abort)) return;
            if (rank.hi != rank.lo &&
                !tile.Select(rows + rank.lo, size - rank.lo, rank.hi - rank.lo, out.col,
                             scratch, scratch + count, abort)) return;
            if (threadIdx.x == 0u) out.Write(i - first, point, rows[rank.lo], rows[rank.hi], rank.fraction);
            __syncthreads();
            begin = rank.lo;
        }
    }
}

// When equivalent inputs have identical payloads, the history of the
// partitions is unobservable. A wavelet matrix over value ranks answers
// every prefix in parallel using one packed bit per rank per level.
struct Bits {
    const uint64_t *words;
    const uint32_t *sums;

    __device__ uint32_t Ones(uint32_t end) const {
        const uint32_t w = end / 64u, b = end % 64u;
        if (!b) return sums[w];
        return sums[w] + __popcll(words[w] & ((uint64_t(1) << b) - 1u));
    }
};

struct Matrix {
    uint64_t *words;
    uint32_t *sums;
    uint32_t width;
    uint32_t levels;
    uint32_t count;

    __device__ Bits Level(uint32_t d) const {
        return {words + width * d, sums + (width + 1u) * d};
    }

    __device__ uint32_t Select(uint32_t end, uint32_t k) const {
        uint32_t begin = 0u, result = 0u;
        for (uint32_t d = 0u; d < levels; ++d) {
            const auto level = Level(d);
            const uint32_t l = level.Ones(begin), r = level.Ones(end);
            const uint32_t zeros = (end - begin) - (r - l);
            result <<= 1u;
            if (k < zeros) {
                begin -= l;
                end -= r;
            } else {
                result |= 1u;
                const uint32_t offset = count - level.sums[width];
                begin = offset + l;
                end = offset + r;
                k -= zeros;
            }
        }
        return result;
    }
};

__global__ void CountWordsKernel(const uint64_t *words, uint32_t n, uint32_t *counts) {
    for (uint32_t i = blockIdx.x * kBlockThreads + threadIdx.x; i <= n; i += gridDim.x * kBlockThreads)
        counts[i] = i < n ? __popcll(words[i]) : 0u;
}

__global__ void InitRanksKernel(const uint32_t *sorted, Bits active, uint32_t n, uint32_t *ranks) {
    for (uint32_t i = blockIdx.x * kBlockThreads + threadIdx.x; i < n; i += gridDim.x * kBlockThreads)
        ranks[active.Ones(sorted[i])] = i;
}

__global__ void RankBitsKernel(const uint32_t *ranks, uint32_t n, uint32_t shift, uint64_t *words) {
    __shared__ uint8_t bits[kBlockThreads];
    for (uint32_t base = blockIdx.x * kBlockThreads; base < n; base += gridDim.x * kBlockThreads) {
        const uint32_t i = base + threadIdx.x;
        const uint8_t bit = i < n ? (ranks[i] >> shift) & 1u : 0u;
        PackBlockValidBits(bits, bit, base, n, words, nullptr);
    }
}

__global__ void PartitionRanksKernel(const uint32_t *ranks, Matrix index, uint32_t depth, uint32_t *next) {
    const auto level = index.Level(depth);
    const uint32_t zeros = index.count - level.sums[index.width];
    for (uint32_t i = blockIdx.x * kBlockThreads + threadIdx.x; i < index.count; i += gridDim.x * kBlockThreads) {
        const uint32_t before = level.Ones(i);
        next[BitmaskValid(level.words, i) ? zeros + before : i - before] = ranks[i];
    }
}

__global__ void LookupKernel(Output out, const uint32_t *sorted, Matrix index, Bits active,
                             uint32_t first, uint32_t n, const volatile uint32_t *abort) {
    const uint64_t total = static_cast<uint64_t>(n - first) * out.count;
    for (uint64_t i = blockIdx.x * kBlockThreads + threadIdx.x; i < total; i += gridDim.x * kBlockThreads) {
        if (tenzza::runtime::DeviceCancelFlagTripped(abort)) return;
        const uint32_t row = static_cast<uint32_t>(i / out.count), point = i % out.count;
        const uint32_t size = active.Ones(row + first + 1u);
        const auto rank = q::Ranks(size, out.continuous, out.points[point]);
        const uint32_t lo = sorted[index.Select(size, rank.lo)];
        const uint32_t hi = rank.lo == rank.hi ? lo : sorted[index.Select(size, rank.hi)];
        out.Write(row, point, lo, hi, rank.fraction);
    }
}

inline int32_t Lookup(Output out, const uint64_t *mask, uint32_t first, uint32_t n,
                      const uint32_t *sorted, uint32_t count, int32_t dev,
                      const volatile uint32_t *abort) {
    ScopedDevBuf active(dev), counts(dev), a(dev), b(dev), words(dev), sums(dev);
    tenzza::runtime::StreamSyncGuard guard;
    guard.Arm(nullptr, dev, true);
    uint32_t levels = 0u;
    for (uint32_t span = count - 1u; span; span >>= 1u) ++levels;
    const uint32_t width = static_cast<uint32_t>(NumBitmaskWords(count));
    const uint32_t all = static_cast<uint32_t>(NumBitmaskWords(n));
    const uint64_t bytes = static_cast<uint64_t>(all + 1u) * sizeof(uint32_t);
    if (!active.Alloc(bytes) || !counts.Alloc(bytes) ||
        !a.Alloc(sizeof(uint32_t) * count) || !b.Alloc(sizeof(uint32_t) * count) ||
        !words.Alloc(sizeof(uint64_t) * width * levels) ||
        !sums.Alloc(sizeof(uint32_t) * (width + 1u) * levels))
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    const auto scan = [&](const uint64_t *bits, uint32_t size, uint32_t *prefix) -> int32_t {
        CountWordsKernel<<<GridBlocksFor(size + 1u), kBlockThreads>>>(bits, size, counts.As<uint32_t>());
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        return RunExclusivePrefixU32(counts.As<uint32_t>(), prefix, size + 1u, dev);
    };
    int32_t rc = scan(mask, all, active.As<uint32_t>());
    if (rc != TENZZA_AGG_OK) return rc;
    const Bits valid{mask, active.As<uint32_t>()};
    Matrix index{words.As<uint64_t>(), sums.As<uint32_t>(), width, levels, count};
    uint32_t *cur = a.As<uint32_t>(), *next = b.As<uint32_t>();
    const auto blocks = GridBlocksFor(count);
    InitRanksKernel<<<blocks, kBlockThreads>>>(sorted, valid, count, cur);
    if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    for (uint32_t d = 0u; d < levels; ++d) {
        uint64_t *bits = index.words + d * width;
        RankBitsKernel<<<blocks, kBlockThreads>>>(cur, count, levels - 1u - d, bits);
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        rc = scan(bits, width, index.sums + d * (width + 1u));
        if (rc != TENZZA_AGG_OK) return rc;
        if (d + 1u < levels) {
            PartitionRanksKernel<<<blocks, kBlockThreads>>>(cur, index, d, next);
            if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            std::swap(cur, next);
        }
    }
    LookupKernel<<<GridBlocksFor(static_cast<uint64_t>(n - first) * out.count), kBlockThreads>>>(
        out, sorted, index, valid, first, n, abort);
    if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    rc = SyncDefaultCooperative();
    if (rc == TENZZA_AGG_OK) guard.Disarm();
    return rc;
}

inline int32_t Run(const q::ListPlan &plan, selection::Column col, uint32_t n, uint32_t nonempty,
                   const uint64_t *active, uint32_t *rows, uint32_t count, bool mutate,
                   const volatile uint32_t *abort, int32_t dev, TenzzaColumnView &dst) {
    if (!nonempty || nonempty > n || !count) return TENZZA_AGG_ERR_INVALID_ARG;
    const uint32_t first = n - nonempty;
    const uint64_t total = plan.scalar ? n : static_cast<uint64_t>(nonempty) * plan.count;
    if (count >= plan.overflow || total > UINT32_MAX) return TENZZA_AGG_ERR_OVERFLOW;
    const auto width = FixedScalarWidth(plan.child);
    auto children = std::make_unique<TenzzaColumnView[]>(plan.scalar ? 0u : 1u);
    ScopedDevBuf values(dev), validity(dev), offsets(dev), points(dev), order(dev), scratch(dev);
    tenzza::runtime::StreamSyncGuard guard;
    guard.Arm(nullptr, dev, true);
    if (!values.Alloc(total * width) ||
        (first && !validity.Alloc(NumBitmaskWords(n) * sizeof(uint64_t))) ||
        (!plan.scalar && !offsets.Alloc((n + 1ULL) * sizeof(uint32_t))) ||
        !points.Alloc(plan.count * sizeof(TenzzaAggExtSpec))) return TENZZA_AGG_ERR_DEVICE_ALLOC;
    if (tenzza_memcpy_h2d(points.ptr, plan.ranks.data(), plan.count * sizeof(TenzzaAggExtSpec), dev) != TENZZA_PRIM_OK)
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    if (plan.scalar && first && tenzza_device_memset(values.ptr, 0, static_cast<uint64_t>(first) * width, dev) != TENZZA_PRIM_OK)
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    if (first || !plan.scalar) {
        LayoutKernel<<<GridBlocksFor(n), kBlockThreads>>>(
            n, first, plan.count, validity.As<uint64_t>(), offsets.As<uint32_t>());
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    Output out{col, points.As<TenzzaAggExtSpec>(), plan.count, plan.continuous,
               values.As<uint8_t>() + (plan.scalar ? static_cast<uint64_t>(first) * width : 0u)};
    int32_t rc;
    if (mutate) {
        if (!order.Alloc(plan.count * sizeof(uint32_t)) || !scratch.Alloc(2ULL * count * sizeof(uint32_t)))
            return TENZZA_AGG_ERR_DEVICE_ALLOC;
        if (tenzza_memcpy_h2d(order.ptr, plan.order.data(), plan.count * sizeof(uint32_t), dev) != TENZZA_PRIM_OK)
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        FinalizePrefixesKernel<<<1u, selection::kThreads>>>(
            out, order.As<uint32_t>(), active, first, n, rows, scratch.As<uint32_t>(), count, abort);
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        rc = SyncDefaultCooperative();
    } else {
        rc = Lookup(out, active, first, n, rows, count, dev, abort);
    }
    if (rc != TENZZA_AGG_OK) return rc;
    guard.Disarm();
    auto &payload = plan.scalar ? dst : children[0];
    payload.dtype = plan.child;
    payload.storage_kind = TENZZA_STORAGE_FLAT;
    payload.row_count = total;
    payload.d_data = values.Release();
    if (!plan.scalar) {
        dst.dtype = TENZZA_DTYPE_LIST;
        dst.storage_kind = TENZZA_STORAGE_NESTED_LIST;
        dst.row_count = n;
        dst.d_offs = static_cast<uint32_t *>(offsets.Release());
        dst.nested_num_children = 1u;
        dst.nested_children = children.release();
    }
    dst.d_valid_bits = static_cast<uint64_t *>(validity.Release());
    dst.has_nulls = first != 0u;
    return TENZZA_AGG_OK;
}

} // namespace running
} // namespace
} // namespace tenzza::agg::t1
