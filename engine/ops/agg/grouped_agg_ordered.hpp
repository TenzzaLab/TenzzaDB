// SPDX-License-Identifier: Apache-2.0
// Ordered floating-point changes are licensed under LicenseRef-MITNAR-1.0.
// Order-sensitive aggregates over the row-to-group mapping of the current
// batch. The group id already represents the full, null-aware key tuple.
#pragma once

#include "ops/agg/grouped_agg_internal.hpp"
#include "ops/agg/grouped_agg_bivariate.hpp"
#include "runtime/temporal_average.hpp"
#include "common/semantics/ordered_float.hpp"
#include "runtime/cancellation.hpp"
#include "tenzza_version.h"

namespace tenzza::agg {
namespace {

__global__ void ExtSelectOrdinalKernel(GaggAggDesc ad, const uint64_t *global_filter,
                                       const uint32_t *gids, uint64_t rows, uint32_t *best) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    const bool skip_null = ad.agg_op == TENZZA_AGG_OP_ANY_VALUE;
    const bool last = ad.agg_op == TENZZA_AGG_OP_LAST;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < rows; i += stride) {
        const uint32_t row = static_cast<uint32_t>(last ? rows - 1ULL - i : i);
        const uint32_t g = gids ? gids[row] : 0u;
        if (g == kInvalidGroupId) continue;
        if (AtomicLoadU32(best + g) <= i) {
            if (!gids) break;
            continue;
        }
        if (!RowPassesFilter(gids ? nullptr : global_filter, ad.has_filter ? ad.filter_bits : nullptr,
                             row)) continue;
        if (skip_null && !ColRowValid(ad.val_col, row)) continue;
        atomicMin(best + g, static_cast<uint32_t>(i));
    }
}

__global__ void ExtReverseOrdinalKernel(uint32_t *best, uint64_t groups, uint64_t rows) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t g = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         g < groups; g += stride) {
        if (best[g] != kEmptyRowId) best[g] = static_cast<uint32_t>(rows - 1ULL - best[g]);
    }
}

inline int32_t EvalOrdinalAgg(hipStream_t stream, uint8_t *meta, const GaggAggDesc &ad,
                              const uint64_t *global_filter, const uint32_t *gids,
                              uint64_t rows, uint64_t groups, TenzzaColumnView *dst,
                              ScratchBudgetTracker &tracker) {
    if (dst->dtype != ad.val_col.dtype) return TENZZA_AGG_ERR_INVALID_ARG;
    DeviceBuf best;
    if (!best.Alloc(static_cast<size_t>(groups) * sizeof(uint32_t), &tracker))
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    StreamSyncGuard guard;
    guard.Arm(stream);
    if (HipFail(hipMemsetAsync(best.ptr, 0xFF, best.bytes, stream))) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    if (rows) {
        const uint32_t grid = std::min<uint32_t>(kInsertMaxBlocks, GridBlocksFor(rows));
        ExtSelectOrdinalKernel<<<grid, kBlockThreads, 0, stream>>>(
            ad, global_filter, gids, rows, best.As<uint32_t>());
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        if (ad.agg_op == TENZZA_AGG_OP_LAST) {
            ExtReverseOrdinalKernel<<<GridBlocksFor(groups), kBlockThreads, 0, stream>>>(
                best.As<uint32_t>(), groups, rows);
            if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
    }
    // Gathering the winning row preserves FIRST(NULL), empty strings, and
    // empty groups. It also covers wide integers and resident string columns.
    const int32_t rc = GatherSingleColumnByRowIds(stream, meta, ad.val_col, best.As<uint32_t>(),
                                                  groups, dst, tracker);
    if (rc == TENZZA_AGG_OK) guard.Disarm();
    return rc;
}

// The same permutation can serve every ordered reduction in a batch.
// Excluded rows sort after all group ranges. Per-aggregate filters are applied
// after looking up the original row, never to the permutation position.
__global__ void ExtMakeOrderKeysKernel(const uint32_t *gids, uint64_t rows, uint64_t *keys) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         r < rows; r += stride) {
        keys[r] = (static_cast<uint64_t>(gids[r]) << 32u) | r;
    }
}

inline int32_t MakeOrderedGroupRows(hipStream_t stream, const uint32_t *gids, uint64_t rows,
                                    DeviceBuf &sorted, ScratchBudgetTracker &tracker) {
    if (!gids) return TENZZA_AGG_ERR_INVALID_ARG;
    DeviceBuf keys, scratch;
    const size_t bytes = static_cast<size_t>(rows) * sizeof(uint64_t);
    if (!keys.Alloc(bytes, &tracker) || !sorted.Alloc(bytes, &tracker))
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    size_t temp_bytes = 0u;
    if (HipFail(tenzza::runtime::prim::RadixSortKeys(nullptr, temp_bytes, keys.As<uint64_t>(),
                                             sorted.As<uint64_t>(), rows, false, stream)))
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    if (!scratch.Alloc(temp_bytes, &tracker)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
    StreamSyncGuard guard;
    guard.Arm(stream);
    ExtMakeOrderKeysKernel<<<GridBlocksFor(rows), kBlockThreads, 0, stream>>>(
        gids, rows, keys.As<uint64_t>());
    if (HipFail(hipGetLastError()) ||
        HipFail(tenzza::runtime::prim::RadixSortKeys(scratch.ptr, temp_bytes, keys.As<uint64_t>(),
                                             sorted.As<uint64_t>(), rows, false, stream)) ||
        !SyncExtStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    guard.Disarm();
    return TENZZA_AGG_OK;
}

__device__ inline uint64_t ExtGroupBegin(const uint64_t *order, uint64_t n, uint64_t group) {
    uint64_t lo = 0ULL;
    while (lo < n) {
        const uint64_t mid = lo + (n - lo) / 2ULL;
        if ((order[mid] >> 32u) < group) lo = mid + 1ULL;
        else n = mid;
    }
    return lo;
}

namespace ordered_float = tenzza::common::ordered_float;

struct ExtKahanPeer {
    double *data;
    uint64_t *valid;
};

// A normal binary64 value with biased exponent E is a multiple of
// 2^(E-1075+tz), where tz counts trailing zero bits in its significand.
// Its magnitude is below 2^(E-1022). If max(E)+ceil(log2(n)) does not
// exceed min(E+tz), every partial sum fits exactly in 53 bits. Also check
// the exponent headroom. The compensation then stays identically zero in
// every order. Unproved inputs retain the ordered, compensated recurrence.
struct ExtExactFloatState {
    double sum;
    uint32_t count, high, reverse_low;
};
constexpr uint32_t kMaxNormalExponent = 2046u;
constexpr uint32_t kReverseBound = kMaxNormalExponent + 52u;

__device__ inline ExtExactFloatState InspectFloat(double v) {
    ExtExactFloatState part{v, 1u, 0u, 0u};
    const uint64_t magnitude = tenzza::runtime::semantics::DoubleToBits(v) & 0x7FFFFFFFFFFFFFFFULL;
    if (!magnitude) return part;
    const uint32_t e = static_cast<uint32_t>(magnitude >> 52u);
    if (!e || e > kMaxNormalExponent) {
        // Subnormal, infinity or NaN: use the existing ordered kernel.
        part.high = kMaxNormalExponent + 1u;
        part.sum = 0.0;
        return part;
    }
    const uint64_t mantissa = (magnitude & ((1ULL << 52u) - 1ULL)) | (1ULL << 52u);
    const uint32_t tz = static_cast<uint32_t>(__ffsll(static_cast<long long>(mantissa)) - 1);
    part.high = e;
    part.reverse_low = kReverseBound - (e + tz);
    return part;
}

__device__ inline void MergeFloatBound(ExtExactFloatState &dst, const ExtExactFloatState &v) {
    dst.sum += v.sum;
    dst.count += v.count;
    if (dst.high < v.high) dst.high = v.high;
    if (dst.reverse_low < v.reverse_low) dst.reverse_low = v.reverse_low;
}

__device__ inline void PublishFloatBound(ExtExactFloatState &dst, const ExtExactFloatState &v) {
    if (!v.count) return;
    AtomicAddF64(&dst.sum, v.sum);
    atomicAdd(&dst.count, v.count);
    atomicMax(&dst.high, v.high);
    atomicMax(&dst.reverse_low, v.reverse_low);
}

template <bool single>
__global__ void ExtExactFloatKernel(GaggAggDesc ad, const uint64_t *global_filter,
                                    const uint32_t *gids, uint64_t rows, uint32_t groups,
                                    ExtExactFloatState *partials) {
    __shared__ ExtExactFloatState block[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    ExtExactFloatState part{};
    if constexpr (!single) {
        if (tid < groups) block[tid] = ExtExactFloatState{};
        __syncthreads();
    }
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; r < rows; r += stride) {
        const uint32_t g = gids ? gids[r] : 0u;
        if (g >= groups || !RowPassesFilter(gids ? nullptr : global_filter,
                                            ad.has_filter ? ad.filter_bits : nullptr, r) ||
            !ColRowValidFixed(ad.val_col, r)) continue;
        const auto v = InspectFloat(LoadNumericAsDoubleFixed(ad.val_col, r));
        if constexpr (single) MergeFloatBound(part, v);
        else PublishFloatBound(block[g], v);
    }
    if constexpr (single) {
        block[tid] = part;
        __syncthreads();
        for (uint32_t s = kBlockThreads / 2u; s; s >>= 1u) {
            if (tid < s) MergeFloatBound(block[tid], block[tid + s]);
            __syncthreads();
        }
        if (!tid) PublishFloatBound(partials[0], block[0]);
    } else {
        __syncthreads();
        if (tid < groups) PublishFloatBound(partials[tid], block[tid]);
    }
}

__global__ void ExtCheckFloatBoundKernel(const ExtExactFloatState *partials, uint32_t groups,
                                         bool average, double *out, uint64_t *valid,
                                         uint32_t *flags, ExtKahanPeer peer) {
    __shared__ uint32_t reject;
    const uint32_t g = threadIdx.x;
    if (!g) reject = 0u;
    __syncthreads();
    if (g < groups) {
        const auto &s = partials[g];
        const uint32_t extra = s.count > 1u ? 32u - static_cast<uint32_t>(__clz(s.count - 1u)) : 0u;
        if (s.high + extra > kMaxNormalExponent ||
            s.reverse_low > kReverseBound - 53u || // no subnormal partial can arise
            s.high + extra + s.reverse_low > kReverseBound) atomicOr(&reject, 1u);
    }
    __syncthreads();
    // Check the entire reduction before writing any result or validity bit.
    if (reject) {
        if (!g) flags[2] = 1u;
        return;
    }
    if (g >= groups) return;
    const auto &s = partials[g];
    if (!s.count) atomicOr(flags, 1u);
    else {
        if (valid) AtomicOrU64(valid + (g >> 6u), 1ULL << (g & 63u));
        if (peer.valid) AtomicOrU64(peer.valid + (g >> 6u), 1ULL << (g & 63u));
    }
    const double mean = s.count ? s.sum / static_cast<double>(s.count) : 0.0;
    out[g] = tenzza::runtime::semantics::CanonicalizeF64(average ? mean : s.sum);
    if (peer.data) peer.data[g] = tenzza::runtime::semantics::CanonicalizeF64(average ? s.sum : mean);
}

// Floating point compensation and checked calendar or integer addition are order
// sensitive. Parallelize across groups and load tiles cooperatively, keeping
// the DuckDB per-group update sequence (including intermediate overflow).
template <bool kWide, bool kStats = false>
__global__ void ExtOrderedReduceKernel(GaggAggDesc ad, const uint64_t *global_filter,
                                       const uint32_t *gids, const uint64_t *order,
                                       uint64_t rows, uint64_t groups, void *dst,
                                       uint64_t *valid, uint32_t *flags, ExtKahanPeer peer,
                                       const volatile uint32_t *cancel, GaggDeviceCol x_col) {
    __shared__ uint64_t begin, end;
    __shared__ uint32_t stop;
    __shared__ uint64_t lo[kBlockThreads];
    __shared__ int64_t hi[kWide ? kBlockThreads : 1u];
    __shared__ double x_values[kStats ? kBlockThreads : 1u];
    const bool paired = kStats && ordered_float::Paired(ad.agg_op);
    __shared__ uint8_t seen[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    for (uint64_t g = blockIdx.x; g < groups; g += gridDim.x) {
        if (tid == 0u) {
            begin = order ? ExtGroupBegin(order, rows, g) : 0ULL;
            end = order ? ExtGroupBegin(order, rows, g + 1ULL) : rows;
        }
        __syncthreads();
        tenzza::runtime::semantics::SignedI128 total{0ULL, 0LL};
        tenzza::runtime::temporal::IntervalSum interval{};
        ordered_float::Statistics stats{};
        ordered_float::State fp{ad.agg_op == ordered_float::Product ? 1.0 : 0.0, 0.0};
        uint64_t n = 0ULL;
        for (uint64_t base = begin; base < end; base += kBlockThreads) {
            if (tid == 0u) stop = tenzza::runtime::DeviceCancelFlagTripped(cancel);
            const uint64_t i = base + tid;
            seen[tid] = 0u;
            if (i < end) {
                const uint64_t r = order ? static_cast<uint32_t>(order[i]) : i;
                if ((!gids || gids[r] == g) &&
                    RowPassesFilter(gids ? nullptr : global_filter,
                                    ad.has_filter ? ad.filter_bits : nullptr, r) &&
                    ColRowValidFixed(ad.val_col, r) && (!paired || ColRowValidFixed(x_col, r))) {
                    if constexpr (kStats) x_values[tid] = paired ? LoadNumericAsDoubleFixed(x_col, r) : 0.0;
                    if constexpr (kWide) {
                        const auto v = LoadNumericAsI128Fixed(ad.val_col, r);
                        lo[tid] = v.lo;
                        hi[tid] = v.hi;
                    } else {
                        lo[tid] = tenzza::runtime::semantics::DoubleToBits(LoadNumericAsDoubleFixed(ad.val_col, r));
                    }
                    seen[tid] = 1u;
                }
            }
            __syncthreads();
            if (stop) return;
            if (tid == 0u) {
                for (uint32_t j = 0u; j < kBlockThreads; ++j) {
                    if (!seen[j]) continue;
                    if constexpr (kWide) {
                        tenzza::runtime::semantics::SignedI128 v{lo[j], hi[j]};
                        if (ad.agg_op == TENZZA_AGG_OP_AVG_INTERVAL) {
                            if (!tenzza::runtime::temporal::AddInterval(interval, v)) atomicOr(flags + 1u, 1u);
                        } else {
                            if (ad.agg_op == TENZZA_AGG_OP_AVG_TIMETZ)
                                v = tenzza::runtime::semantics::MakeI128FromI64(tenzza::runtime::temporal::NormalizeTimeTz(v.lo));
                            if (!tenzza::runtime::semantics::CheckedAddI128(total, v, total))
                                atomicOr(flags + 1u, 1u);
                        }
                    } else if constexpr (kStats) {
                        stats.Update(ad.agg_op, static_cast<double>(n + 1u),
                                     tenzza::runtime::semantics::BitsToDouble(lo[j]), x_values[j]);
                    } else {
                        fp.Update(ad.agg_op, tenzza::runtime::semantics::BitsToDouble(lo[j]));
                    }
                    ++n;
                }
            }
            __syncthreads();
        }
        if (tid == 0u) {
            bool nonnull = n > 0;
            if constexpr (kStats) {
                const auto answer = stats.Finalize(ad.agg_op, static_cast<double>(n));
                nonnull = answer.valid;
                if (answer.overflow) atomicOr(flags + 1u, 1u);
                static_cast<double *>(dst)[g] = answer.value;
            } else if constexpr (kWide) {
                if (ad.agg_op == TENZZA_AGG_OP_AVG_TIMETZ) {
                    const int64_t ticks = n ? tenzza::runtime::temporal::AverageTicks(
                        total.lo, static_cast<uint64_t>(total.hi), n) : 0LL;
                    if (ticks < 0 || ticks >= tenzza::runtime::semantics::kMicrosPerDay) atomicOr(flags + 1u, 1u);
                    static_cast<uint64_t *>(dst)[g] = tenzza::runtime::temporal::EncodeTimeTzUtc(ticks);
                } else if (ad.agg_op == TENZZA_AGG_OP_AVG_CHECKED_I128) {
                    static_cast<double *>(dst)[g] = n ? DivI128ByU64ToDoubleExact(total, n) : 0.0;
                } else {
                    if (n && ad.agg_op == TENZZA_AGG_OP_AVG_INTERVAL &&
                        !tenzza::runtime::temporal::AverageInterval(interval, n, total)) atomicOr(flags + 1u, 1u);
                    static_cast<TenzzaI128 *>(dst)[g] = TenzzaI128{total.lo, total.hi};
                }
            } else {
                const bool direct = ordered_float::Supported(ad.agg_op);
                const double count = static_cast<double>(n);
                const double answer = !n ? 0.0 : direct ? fp.FinalizeOrdered(ad.agg_op, count)
                                                        : fp.Finalize(ad.agg_op == TENZZA_AGG_OP_FAVG, count);
                static_cast<double *>(dst)[g] = direct ? answer : tenzza::runtime::semantics::CanonicalizeF64(answer);
                if (peer.data) {
                    const double other = n ? fp.Finalize(ad.agg_op == TENZZA_AGG_OP_FSUM,
                                                                   static_cast<double>(n)) : 0.0;
                    peer.data[g] = tenzza::runtime::semantics::CanonicalizeF64(other);
                    if (n && peer.valid) AtomicOrU64(peer.valid + (g >> 6u), 1ULL << (g & 63u));
                }
            }
            if (!nonnull) atomicOr(flags, 1u);
            else if (valid) AtomicOrU64(valid + (g >> 6u), 1ULL << (g & 63u));
        }
        __syncthreads();
    }
}

inline int32_t EvalOrderedAgg(hipStream_t stream, uint8_t *meta, const GaggAggSet &aggs,
                              uint32_t first, const uint32_t *gids, uint64_t rows, uint64_t groups,
                              TenzzaColumnView *destinations, bool *finished,
                              DeviceBuf &order, ScratchBudgetTracker &tracker,
                              const GaggDeviceCol &x_col) {
    const auto &ad = aggs.aggs[first];
    auto *dst = &destinations[first];
    const auto *global_filter = aggs.global_filter;
    const bool wide_result = ad.agg_op == TENZZA_AGG_OP_SUM_CHECKED_I128 ||
                             ad.agg_op == TENZZA_AGG_OP_AVG_INTERVAL;
    const bool timetz = ad.agg_op == TENZZA_AGG_OP_AVG_TIMETZ;
    const auto expected = wide_result ? TENZZA_DTYPE_I128 : (timetz ? TENZZA_DTYPE_I64 : TENZZA_DTYPE_F64);
    if (!dst->d_data || dst->dtype != expected) return TENZZA_AGG_ERR_INVALID_ARG;
    const bool kahan = ad.agg_op == TENZZA_AGG_OP_FSUM || ad.agg_op == TENZZA_AGG_OP_FAVG;
    ExtKahanPeer peer{};
    uint32_t partner = first;
    if (kahan) {
        const int32_t wanted = ad.agg_op == TENZZA_AGG_OP_FSUM ? TENZZA_AGG_OP_FAVG : TENZZA_AGG_OP_FSUM;
        for (uint32_t i = first + 1u; i < aggs.num_aggs; ++i) {
            const auto &b = aggs.aggs[i];
            if (finished[i] || b.agg_op != wanted || ad.has_filter != b.has_filter ||
                ad.filter_bits != b.filter_bits || !SameResolvedFixedColumn(ad.val_col, b.val_col)) continue;
            if (!destinations[i].d_data || destinations[i].dtype != TENZZA_DTYPE_F64)
                return TENZZA_AGG_ERR_INVALID_ARG;
            partner = i;
            peer = {static_cast<double *>(destinations[i].d_data), destinations[i].d_valid_bits};
            break;
        }
    }
    DeviceBuf flags;
    if (!flags.Alloc(3u * sizeof(uint32_t), &tracker)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
    StreamSyncGuard guard;
    guard.Arm(stream);
    const size_t vb = static_cast<size_t>(NumBitmaskWords(groups)) * sizeof(uint64_t);
    if (HipFail(hipMemsetAsync(flags.ptr, 0, flags.bytes, stream)) ||
        (dst->d_valid_bits && HipFail(hipMemsetAsync(dst->d_valid_bits, 0, vb, stream))) ||
        (peer.valid && HipFail(hipMemsetAsync(peer.valid, 0, vb, stream))))
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    auto publish = [&](bool nulls) {
        dst->row_count = groups;
        dst->has_nulls = nulls ? 1u : 0u;
        if (partner != first) {
            destinations[partner].row_count = groups;
            destinations[partner].has_nulls = dst->has_nulls;
            finished[partner] = true;
        }
    };
    if (kahan && groups <= kBlockThreads && rows > groups * kBlockThreads) {
        DeviceBuf partials;
        if (partials.Alloc(static_cast<size_t>(groups) * sizeof(ExtExactFloatState), &tracker)) {
            StreamSyncGuard safe_guard;
            safe_guard.Arm(stream);
            if (HipFail(hipMemsetAsync(partials.ptr, 0, partials.bytes, stream)))
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            const uint32_t grid = std::min<uint32_t>(kInsertMaxBlocks, GridBlocksFor(rows, 4u*kBlockThreads));
            const uint32_t ng = static_cast<uint32_t>(groups);
            if (ng == 1u)
                ExtExactFloatKernel<true><<<grid, kBlockThreads, 0, stream>>>(
                    ad, global_filter, gids, rows, ng, partials.As<ExtExactFloatState>());
            else
                ExtExactFloatKernel<false><<<grid, kBlockThreads, 0, stream>>>(
                    ad, global_filter, gids, rows, ng, partials.As<ExtExactFloatState>());
            if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            ExtCheckFloatBoundKernel<<<1u, kBlockThreads, 0, stream>>>(
                partials.As<ExtExactFloatState>(), ng, ad.agg_op == TENZZA_AGG_OP_FAVG,
                static_cast<double *>(dst->d_data), dst->d_valid_bits, flags.As<uint32_t>(), peer);
            uint32_t status[3]{};
            if (HipFail(hipGetLastError()) ||
                HipFail(hipMemcpyAsync(meta, flags.ptr, sizeof(status), hipMemcpyDeviceToHost, stream)) ||
                !SyncExtStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            safe_guard.Disarm();
            std::memcpy(status, meta, sizeof(status));
            if (!status[2]) {
                guard.Disarm();
                publish(status[0] != 0u);
                return TENZZA_AGG_OK;
            }
        }
    }
    if (groups > 1ULL && !order.ptr) {
        const int32_t rc = MakeOrderedGroupRows(stream, gids, rows, order, tracker);
        if (rc != TENZZA_AGG_OK) return rc;
    }
    const uint32_t grid = static_cast<uint32_t>(std::min<uint64_t>(groups, kMaxGridBlocks));
    if (ordered_float::Statistical(ad.agg_op)) {
        ExtOrderedReduceKernel<false, true><<<grid, kBlockThreads, 0, stream>>>(
            ad, global_filter, gids, order.As<uint64_t>(), rows, groups,
            dst->d_data, dst->d_valid_bits, flags.As<uint32_t>(), peer,
            tenzza::runtime::GetActiveThreadCancelFlag(), x_col);
    } else if (wide_result || timetz || ad.agg_op == TENZZA_AGG_OP_AVG_CHECKED_I128) {
        ExtOrderedReduceKernel<true><<<grid, kBlockThreads, 0, stream>>>(
            ad, global_filter, gids, order.As<uint64_t>(), rows, groups,
            dst->d_data, dst->d_valid_bits, flags.As<uint32_t>(), peer,
            tenzza::runtime::GetActiveThreadCancelFlag(), x_col);
    } else {
        ExtOrderedReduceKernel<false><<<grid, kBlockThreads, 0, stream>>>(
            ad, global_filter, gids, order.As<uint64_t>(), rows, groups,
            dst->d_data, dst->d_valid_bits, flags.As<uint32_t>(), peer,
            tenzza::runtime::GetActiveThreadCancelFlag(), x_col);
    }
    uint32_t status[2]{};
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(meta, flags.ptr, sizeof(status), hipMemcpyDeviceToHost, stream)) ||
        !SyncExtStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    guard.Disarm();
    std::memcpy(status, meta, sizeof(status));
    if (tenzza::runtime::IsActiveThreadCancelled()) return TENZZA_ERR_CANCELLED;
    if (status[1]) return TENZZA_AGG_ERR_OVERFLOW;
    publish(status[0] != 0u);
    return TENZZA_AGG_OK;
}

} // namespace
} // namespace tenzza::agg
