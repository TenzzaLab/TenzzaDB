// SPDX-License-Identifier: Apache-2.0
// Floating mean output changes are licensed under LicenseRef-MITNAR-1.0.
// Prefix-sum (I64, I128, Float, Interval) and 2-level Block Sparse Table RMQ (MIN/MAX)
// GPU window kernels and evaluators. Portable across NVIDIA CUDA and AMD ROCm HIP.

#include "common/semantics/floating_mean.hpp"
#include "ops/window/window_bounded_internal.hpp"
#include "ops/window/window_interval.hpp"

namespace tenzza::window::ext {
namespace {

__global__ void PrepI64RunningSumKernel(const uint32_t *sorted_rows, WinFixedColLight col,
                                        uint64_t n, int64_t *out) {
    const uint8_t fw = col.fixed_width;
    const int32_t dt = col.dtype;
    if ((fw == 0u && dt == TENZZA_DTYPE_I32) || (fw == 4u && dt == TENZZA_DTYPE_I32)) {
        const auto *p = static_cast<const int32_t *>(col.data);
        TENZZA_WIN_GRID_STRIDE(s, n) { out[s] = static_cast<int64_t>(p[sorted_rows[s]]); }
        return;
    }
    if ((fw == 0u && dt == TENZZA_DTYPE_I16) ||
        (fw == 2u && (dt == TENZZA_DTYPE_I16 || dt == TENZZA_DTYPE_I32))) {
        const auto *p = static_cast<const int16_t *>(col.data);
        TENZZA_WIN_GRID_STRIDE(s, n) { out[s] = static_cast<int64_t>(p[sorted_rows[s]]); }
        return;
    }
    if ((fw == 0u && dt == TENZZA_DTYPE_I8) ||
        (fw == 1u && (dt == TENZZA_DTYPE_I8 || dt == TENZZA_DTYPE_I16 || dt == TENZZA_DTYPE_I32))) {
        const auto *p = static_cast<const int8_t *>(col.data);
        TENZZA_WIN_GRID_STRIDE(s, n) { out[s] = static_cast<int64_t>(p[sorted_rows[s]]); }
        return;
    }
    if ((fw == 0u || fw == 4u) && dt == TENZZA_DTYPE_U32) {
        const auto *p = static_cast<const uint32_t *>(col.data);
        TENZZA_WIN_GRID_STRIDE(s, n) { out[s] = static_cast<int64_t>(p[sorted_rows[s]]); }
        return;
    }
    if ((fw == 0u || fw == 2u) && dt == TENZZA_DTYPE_U16) {
        const auto *p = static_cast<const uint16_t *>(col.data);
        TENZZA_WIN_GRID_STRIDE(s, n) { out[s] = static_cast<int64_t>(p[sorted_rows[s]]); }
        return;
    }
    if ((fw == 0u || fw == 1u) && dt == TENZZA_DTYPE_U8) {
        const auto *p = static_cast<const uint8_t *>(col.data);
        TENZZA_WIN_GRID_STRIDE(s, n) { out[s] = static_cast<int64_t>(p[sorted_rows[s]]); }
        return;
    }
    TENZZA_WIN_GRID_STRIDE(s, n) {
        out[s] = LoadWinFixedNarrowAsI64(col, sorted_rows[s]);
    }
}

__global__ void ScatterI64RunningSumToI128Kernel(const uint32_t *sorted_rows,
                                                 const int64_t *prefix_i64, uint64_t n,
                                                 TenzzaI128 *dst) {
    TENZZA_WIN_GRID_STRIDE(s, n) {
        const int64_t v = prefix_i64[s];
        dst[sorted_rows[s]] = TenzzaI128{static_cast<uint64_t>(v), v < 0LL ? -1LL : 0LL};
    }
}

__global__ void PrepI64ValidRunningSumKernel(const uint32_t *sorted_rows, WinFixedColLight col,
                                             uint64_t n, I64SumValidState *out) {
    TENZZA_WIN_GRID_STRIDE(s, n) {
        const uint32_t r = sorted_rows[s];
        if (WinFixedColRowValid(col, r)) {
            out[s] = I64SumValidState{LoadWinFixedNarrowAsI64(col, r), 1ULL};
        } else {
            out[s] = I64SumValidState{0LL, 0ULL};
        }
    }
}

__global__ void ScatterI64ValidRunningSumToI128Kernel(const uint32_t *sorted_rows,
                                                      const I64SumValidState *prefix, uint64_t n,
                                                      TenzzaI128 *dst, uint8_t *out_valid_flags) {
    TENZZA_WIN_GRID_STRIDE(s, n) {
        const uint32_t orig_row = sorted_rows[s];
        const I64SumValidState st = prefix[s];
        if (st.has_val != 0ULL) {
            dst[orig_row] = TenzzaI128{static_cast<uint64_t>(st.sum), st.sum < 0LL ? -1LL : 0LL};
            out_valid_flags[orig_row] = 1u;
        } else {
            dst[orig_row] = TenzzaI128{0ULL, 0LL};
            out_valid_flags[orig_row] = 0u;
        }
    }
}

__global__ void PrepI128SumKernel(const uint32_t *sorted_rows, WinDeviceCol val_col, uint64_t n,
                                  uint64_t safe_high, bool time_tz, I128SumState *out) {
    TENZZA_WIN_GRID_STRIDE(s, n) {
        const uint32_t r = sorted_rows[s];
        if (WinColRowValid(val_col, r)) {
            auto value = LoadWinColAsI128(val_col, r);
            if (time_tz) {
                value.lo = static_cast<uint64_t>(tenzza::runtime::temporal::NormalizeTimeTz(value.lo));
                value.hi = 0;
            }
            const auto magnitude = static_cast<uint64_t>(value.hi < 0 ? ~value.hi : value.hi);
            out[s] = I128SumState{value, 0, 1u, static_cast<uint32_t>(magnitude >= safe_high)};
        } else {
            out[s] = I128SumState{};
        }
    }
}

__device__ __forceinline__ I128SumState WindowSumRange(const I128SumState *inc, uint64_t first,
                                                        uint64_t begin, uint64_t end) {
    return begin == first ? inc[end - 1u] : Difference(inc[end - 1u], inc[begin - 1u]);
}

// DuckDB 1.3 checks HUGEINT additions while forming 16-row leaf states,
// even for an empty or one-row frame. Higher levels combine partial states;
// an unrequested combination must not invalidate a representable frame.
__device__ inline bool SegmentOverflows(const I128SumState *inc, uint64_t s, uint64_t first,
                                         int32_t kind) {
    if (!inc[s].large) return false;
    if (kind == TENZZA_WIN_FRAME_FULL_PARTITION) return inc[s].wraps != 0;
    const uint64_t start = s - (s - first) % kWindowFanout;
    return WindowSumRange(inc, first, start, s + 1u).wraps != 0;
}

// Preserve checked leaf additions around the aligned interior. SUM combines
// interior blocks before the ragged edges, AVG preserves row order. Check the
// complete frame separately, using its extended sum before narrowing.
__device__ inline bool FrameOverflows(const I128SumState *inc, uint64_t first, uint64_t begin,
                                      uint64_t end, bool ordered) {
    I128SumState acc{};
    auto append = [&](uint64_t l, uint64_t r) {
        for (uint64_t i = l; i < r; ++i) {
            acc = PlusI128SumOp{}(acc, WindowSumRange(inc, first, i, i + 1u));
            if (acc.wraps) return true;
        }
        return false;
    };
    const uint64_t left = first + (begin - first + kWindowFanout - 1) / kWindowFanout * kWindowFanout;
    const uint64_t right = end - (end - first) % kWindowFanout;
    if (left >= right) return append(begin, end);
    if (ordered && append(begin, left)) return true;
    acc.sum = AddI128Vals(acc.sum, WindowSumRange(inc, first, left, right).sum);
    if (!ordered && append(begin, left)) return true;
    return append(right, end);
}

template <bool Wide>
__global__ void EvalI128PrefixBoundedKernel(
    int32_t fn, int32_t frame_kind, TenzzaWindowBoundedFrameSpec bounds,
    const uint32_t *sorted_rows, const uint32_t *part_ids, const uint32_t *part_starts,
    const uint32_t *peer_ids, const uint32_t *peer_starts,
    const I128SumState *inc, uint64_t n, int32_t input_dtype, uint64_t avg_scale_bits, int32_t out_dtype,
    void *dst_data, uint8_t *out_valid_flags, uint32_t *status) {
    TENZZA_WIN_GRID_STRIDE(s, n) {
        const uint32_t orig_row = sorted_rows[s];
        uint64_t part_lo = 0ULL;
        uint64_t lo = 0ULL;
        uint64_t hi = 0ULL;
        const bool ok = ComputeFrameBounds(frame_kind, bounds, s, part_ids, part_starts,
                                           peer_ids, peer_starts, part_lo, lo, hi);
        if (Wide && SegmentOverflows(inc, s, part_lo, frame_kind)) {
            atomicOr(status, kWindowOverflow);
            out_valid_flags[orig_row] = 0u;
            continue;
        }
        if (!ok) {
            WriteZeroFixed(dst_data, out_dtype, orig_row);
            out_valid_flags[orig_row] = 0u;
            continue;
        }
        const auto frame = WindowSumRange(inc, part_lo, lo, hi + 1u);
        if (!frame.count) {
            WriteZeroFixed(dst_data, out_dtype, orig_row);
            out_valid_flags[orig_row] = 0u;
            continue;
        }
        if (Wide && (frame.wraps ||
                     (frame.large && frame.count > 2u && frame_kind != TENZZA_WIN_FRAME_FULL_PARTITION &&
                      FrameOverflows(inc, part_lo, lo, hi + 1u, fn == TENZZA_WIN_AVG)))) {
            atomicOr(status, kWindowOverflow);
            out_valid_flags[orig_row] = 0u;
            continue;
        }
        if (fn == TENZZA_WIN_SUM_I128) {
            static_cast<TenzzaI128 *>(dst_data)[orig_row] = frame.sum;
        } else if (out_dtype == TENZZA_DTYPE_I64) {
            const int64_t ticks = tenzza::runtime::temporal::AverageTicks(
                frame.sum.lo, static_cast<uint64_t>(frame.sum.hi), frame.count);
            static_cast<int64_t *>(dst_data)[orig_row] = fn == TENZZA_WIN_AVG_TIME_TZ
                ? static_cast<int64_t>(tenzza::runtime::temporal::EncodeTimeTzUtc(ticks)) : ticks;
        } else {
            const double v = (fn == TENZZA_WIN_AVG)
                                 ? FinalizeWindowAverage(frame.sum, frame.count, input_dtype, avg_scale_bits)
                                 : I128ToDouble(frame.sum);
            if (out_dtype == TENZZA_DTYPE_F32) {
                static_cast<float *>(dst_data)[orig_row] = static_cast<float>(v);
            } else {
                static_cast<double *>(dst_data)[orig_row] = v;
            }
        }
        out_valid_flags[orig_row] = 1u;
    }
}

__global__ void PrepFloatSumKernel(const uint32_t *sorted_rows, WinDeviceCol val_col, uint64_t n,
                                   FloatSumState *out) {
    TENZZA_WIN_GRID_STRIDE(s, n) {
        const uint32_t r = sorted_rows[s];
        if (!WinColRowValid(val_col, r)) {
            out[s] = FloatSumState{0.0, 0ULL, 0u, 0u, 0u, 0u};
            continue;
        }
        const double v = LoadWinColAsDouble(val_col, r);
        if (tenzza::runtime::semantics::IsNaNF64(v)) {
            out[s] = FloatSumState{0.0, 1ULL, 1u, 0u, 0u, 0u};
        } else if (IsPosInfF64(v)) {
            out[s] = FloatSumState{0.0, 1ULL, 0u, 1u, 0u, 0u};
        } else if (IsNegInfF64(v)) {
            out[s] = FloatSumState{0.0, 1ULL, 0u, 0u, 1u, 0u};
        } else {
            out[s] = FloatSumState{
                tenzza::runtime::semantics::CanonicalizeSignedZeroDev(v), 1ULL, 0u, 0u, 0u, 0u};
        }
    }
}

__global__ void EvalFloatPrefixBoundedKernel(
    bool is_avg, int32_t frame_kind, TenzzaWindowBoundedFrameSpec bounds,
    const uint32_t *sorted_rows, const uint32_t *part_ids, const uint32_t *part_starts,
    const uint32_t *peer_ids, const uint32_t *peer_starts,
    WinDeviceCol val_col, const FloatSumState *inc, uint64_t n,
    int32_t out_dtype, void *dst_data, uint8_t *out_valid_flags) {
    TENZZA_WIN_GRID_STRIDE(s, n) {
        const uint32_t orig_row = sorted_rows[s];
        uint64_t part_lo = 0ULL;
        uint64_t lo = 0ULL;
        uint64_t hi = 0ULL;
        const bool ok = ComputeFrameBounds(frame_kind, bounds, s, part_ids, part_starts,
                                           peer_ids, peer_starts, part_lo, lo, hi);
        if (!ok) {
            WriteZeroFixed(dst_data, out_dtype, orig_row);
            out_valid_flags[orig_row] = 0u;
            continue;
        }
        const FloatSumState hi_st = inc[hi];
        uint64_t cnt_valid = hi_st.cnt_valid;
        uint32_t cnt_nan = hi_st.cnt_nan;
        uint32_t cnt_pinf = hi_st.cnt_pinf;
        uint32_t cnt_ninf = hi_st.cnt_ninf;
        double lo_finite_sum = 0.0, lo_correction = 0.0;
        if (lo > part_lo) {
            const FloatSumState lo_st = inc[lo - 1ULL];
            cnt_valid -= lo_st.cnt_valid;
            cnt_nan -= lo_st.cnt_nan;
            cnt_pinf -= lo_st.cnt_pinf;
            cnt_ninf -= lo_st.cnt_ninf;
            lo_finite_sum = lo_st.finite_sum;
            lo_correction = lo_st.correction;
        }
        if (cnt_valid == 0ULL) {
            WriteZeroFixed(dst_data, out_dtype, orig_row);
            out_valid_flags[orig_row] = 0u;
            continue;
        }
        double res = 0.0;
        if (cnt_nan > 0u || (cnt_pinf > 0u && cnt_ninf > 0u)) {
            res = QuietNaNF64();
        } else if (cnt_pinf > 0u) {
            res = PosInfF64();
        } else if (cnt_ninf > 0u) {
            res = NegInfF64();
        } else {
            double sum = (hi_st.finite_sum - lo_finite_sum) + (hi_st.correction - lo_correction);
            // A second cancellation can erase even the correction when two
            // very different magnitudes leave the frame. Re-read only such
            // ill-conditioned intervals (less than half the mantissa intact).
            const double low_scale = ::fabs(hi_st.correction) + ::fabs(lo_correction);
            if (lo == part_lo) {
                sum = hi_st.finite_sum;
            } else if ((hi - lo + 1ULL) <= kRmqBlockSize || !IsFiniteF64(sum) ||
                       ::fabs(sum) < 0x1p-26 * low_scale) {
                // Exact direct range scan avoids float subtraction cancellation on small windows
                // or intermediate prefix-sum overflow to Inf.
                sum = 0.0;
                for (uint64_t i = lo; i <= hi; ++i) {
                    const uint32_t r = sorted_rows[i];
                    if (WinColRowValid(val_col, r)) {
                        sum += LoadWinColAsDouble(val_col, r);
                    }
                }
            }
            res = is_avg ? tenzza::common::semantics::FloatingMean(sum, cnt_valid) : sum;
        }
        if (out_dtype == TENZZA_DTYPE_F32) {
            static_cast<float *>(dst_data)[orig_row] =
                tenzza::runtime::semantics::CanonicalizeNaNF32(static_cast<float>(res));
        } else {
            static_cast<double *>(dst_data)[orig_row] =
                tenzza::runtime::semantics::CanonicalizeNaNF64(res);
        }
        out_valid_flags[orig_row] = 1u;
    }
}

// --- O(1) 2-Level Block-Prefix/Suffix + Block Sparse Table RMQ Kernels ---

__global__ void PrepRmqU64Kernel(const uint32_t *sorted_rows, WinDeviceCol val_col, uint64_t n,
                                 ValidState<uint64_t> *out) {
    TENZZA_WIN_GRID_STRIDE(s, n) {
        const uint32_t r = sorted_rows[s];
        out[s] = WinColRowValid(val_col, r) ? MakeWinMinMaxStateU64(val_col, r)
                                            : ValidState<uint64_t>{0ULL, 0ULL};
    }
}

__global__ void PrepRmqI128Kernel(const uint32_t *sorted_rows, WinDeviceCol val_col, uint64_t n,
                                  ValidState<TenzzaI128> *out) {
    TENZZA_WIN_GRID_STRIDE(s, n) {
        const uint32_t r = sorted_rows[s];
        out[s] = WinColRowValid(val_col, r)
                     ? ValidState<TenzzaI128>{LoadWinColAsI128(val_col, r), 1ULL}
                     : ValidState<TenzzaI128>{TenzzaI128{0ULL, 0LL}, 0ULL};
    }
}

__global__ void PrepRmqRowsKernel(const uint32_t *sorted_rows, WinDeviceCol val_col, uint64_t n,
                                     uint32_t *out) {
    TENZZA_WIN_GRID_STRIDE(s, n) {
        const uint32_t r = sorted_rows[s];
        out[s] = WinColRowValid(val_col, r) ? r : kNullRowSentinel;
    }
}

template <typename StateT, typename CombineOp>
__global__ void BuildRmqBlocksKernel(const StateT *vals, uint64_t n, uint64_t num_blocks,
                                     StateT *blk_pref, StateT *blk_suff, StateT *st_level0,
                                     CombineOp combine) {
    TENZZA_WIN_GRID_STRIDE(b, num_blocks) {
        const uint64_t start = b << kRmqBlockShift;
        const uint64_t end = (start + kRmqBlockSize < n) ? (start + kRmqBlockSize) : n;
        StateT acc = vals[start];
        blk_pref[start] = acc;
        for (uint64_t i = start + 1ULL; i < end; ++i) {
            acc = combine(acc, vals[i]);
            blk_pref[i] = acc;
        }
        st_level0[b] = acc;
        StateT rev = vals[end - 1ULL];
        blk_suff[end - 1ULL] = rev;
        for (uint64_t i = end - 1ULL; i > start; --i) {
            rev = combine(vals[i - 1ULL], rev);
            blk_suff[i - 1ULL] = rev;
        }
    }
}

template <typename StateT, typename CombineOp>
__global__ void BuildRmqSparseLevelKernel(const StateT *prev_lvl, StateT *curr_lvl, uint64_t half,
                                          uint64_t count, CombineOp combine) {
    TENZZA_WIN_GRID_STRIDE(b, count) {
        curr_lvl[b] = combine(prev_lvl[b], prev_lvl[b + half]);
    }
}

template <typename CombineOp>
__global__ void EvalMinMaxU64RmqKernel(
    int32_t frame_kind, TenzzaWindowBoundedFrameSpec bounds, const uint32_t *sorted_rows,
    const uint32_t *part_ids, const uint32_t *part_starts,
    const uint32_t *peer_ids, const uint32_t *peer_starts,
    const uint32_t *part_tree_offsets,
    const ValidState<uint64_t> *vals, const ValidState<uint64_t> *blk_pref,
    const ValidState<uint64_t> *blk_suff, const ValidState<uint64_t> *st, uint64_t num_blocks,
    uint64_t n, int32_t out_dtype, void *dst_data, uint8_t *out_valid_flags, CombineOp combine) {
    TENZZA_WIN_GRID_STRIDE(s, n) {
        const uint32_t orig_row = sorted_rows[s];
        uint64_t part_lo = 0ULL;
        uint64_t lo = 0ULL;
        uint64_t hi = 0ULL;
        const bool ok = ComputeFrameBounds(frame_kind, bounds, s, part_ids, part_starts,
                                           peer_ids, peer_starts, part_lo, lo, hi);
        if (!ok) {
            WriteZeroFixed(dst_data, out_dtype, orig_row);
            out_valid_flags[orig_row] = 0u;
            continue;
        }
        const bool is_full_part =
            (frame_kind == TENZZA_WIN_FRAME_FULL_PARTITION) ||
            (frame_kind == TENZZA_WIN_FRAME_ROWS_BOUNDED &&
             bounds.start_kind == TENZZA_WIN_BOUND_UNBOUNDED_PRECEDING &&
             bounds.end_kind == TENZZA_WIN_BOUND_UNBOUNDED_FOLLOWING);
        const bool use_segtree_order =
            !is_full_part &&
            (out_dtype == TENZZA_DTYPE_F32 || out_dtype == TENZZA_DTYPE_F64);
        const uint64_t tree_off =
            part_tree_offsets ? static_cast<uint64_t>(part_tree_offsets[part_ids[s]]) : 0ULL;
        const ValidState<uint64_t> best = use_segtree_order
            ? SelectFrameExtremum(
                  part_lo, lo, hi + 1ULL, ValidState<uint64_t>{0ULL, 0ULL},
                  [&](uint64_t a, uint64_t b) {
                      return QueryRmqRange(a, b - 1ULL, vals, blk_pref, blk_suff, st,
                                           num_blocks, combine);
                  },
                  combine, false, 0ULL, tree_off)
            : QueryRmqRange(lo, hi, vals, blk_pref, blk_suff, st, num_blocks, combine);
        if (best.has_val != 0ULL) {
            DecodeWinMinMaxStateU64(dst_data, out_dtype, orig_row, best);
            out_valid_flags[orig_row] = 1u;
        } else {
            WriteZeroFixed(dst_data, out_dtype, orig_row);
            out_valid_flags[orig_row] = 0u;
        }
    }
}

template <typename CombineOp>
__global__ void EvalMinMaxI128RmqKernel(
    int32_t frame_kind, TenzzaWindowBoundedFrameSpec bounds, const uint32_t *sorted_rows,
    const uint32_t *part_ids, const uint32_t *part_starts,
    const uint32_t *peer_ids, const uint32_t *peer_starts,
    const ValidState<TenzzaI128> *vals, const ValidState<TenzzaI128> *blk_pref,
    const ValidState<TenzzaI128> *blk_suff, const ValidState<TenzzaI128> *st, uint64_t num_blocks,
    uint64_t n, void *dst_data, uint8_t *out_valid_flags, CombineOp combine) {
    TENZZA_WIN_GRID_STRIDE(s, n) {
        const uint32_t orig_row = sorted_rows[s];
        uint64_t part_lo = 0ULL;
        uint64_t lo = 0ULL;
        uint64_t hi = 0ULL;
        const bool ok = ComputeFrameBounds(frame_kind, bounds, s, part_ids, part_starts,
                                           peer_ids, peer_starts, part_lo, lo, hi);
        if (!ok) {
            static_cast<TenzzaI128 *>(dst_data)[orig_row] = TenzzaI128{0ULL, 0LL};
            out_valid_flags[orig_row] = 0u;
            continue;
        }
        const ValidState<TenzzaI128> best =
            QueryRmqRange(lo, hi, vals, blk_pref, blk_suff, st, num_blocks, combine);
        if (best.has_val != 0ULL) {
            static_cast<TenzzaI128 *>(dst_data)[orig_row] = best.val;
            out_valid_flags[orig_row] = 1u;
        } else {
            static_cast<TenzzaI128 *>(dst_data)[orig_row] = TenzzaI128{0ULL, 0LL};
            out_valid_flags[orig_row] = 0u;
        }
    }
}

__global__ void EvalMinMaxRowsRmqKernel(
    int32_t frame_kind, TenzzaWindowBoundedFrameSpec bounds, const uint32_t *sorted_rows,
    const uint32_t *part_ids, const uint32_t *part_starts,
    const uint32_t *peer_ids, const uint32_t *peer_starts,
    const uint32_t *part_tree_offsets,
    const uint32_t *vals, const uint32_t *blk_pref, const uint32_t *blk_suff, const uint32_t *st,
    uint64_t num_blocks, uint64_t n, uint32_t *out_src_row_ids, uint8_t *out_valid_flags,
    RowExtremumOp combine, bool return_rows) {
    TENZZA_WIN_GRID_STRIDE(s, n) {
        const uint32_t orig_row = sorted_rows[s];
        uint64_t part_lo = 0ULL;
        uint64_t lo = 0ULL;
        uint64_t hi = 0ULL;
        const bool ok = ComputeFrameBounds(frame_kind, bounds, s, part_ids, part_starts,
                                           peer_ids, peer_starts, part_lo, lo, hi);
        if (!ok) {
            out_src_row_ids[orig_row] = kNullRowSentinel;
            out_valid_flags[orig_row] = 0u;
            continue;
        }
        const uint64_t tree_off =
            part_tree_offsets ? static_cast<uint64_t>(part_tree_offsets[part_ids[s]]) : 0ULL;
        const uint32_t best = return_rows && frame_kind != TENZZA_WIN_FRAME_FULL_PARTITION
            ? SelectFrameExtremum<uint32_t>(
                  part_lo, lo, hi + 1ULL, kNullRowSentinel,
                  [&](uint64_t a, uint64_t b) {
                      return QueryRmqRange(a, b - 1ULL, vals, blk_pref, blk_suff, st, num_blocks,
                                           combine);
                  },
                  combine, false, 0ULL, tree_off)
            : QueryRmqRange(lo, hi, vals, blk_pref, blk_suff, st, num_blocks, combine);
        if (best != kNullRowSentinel) {
            out_src_row_ids[orig_row] = best;
            out_valid_flags[orig_row] = 1u;
        } else {
            out_src_row_ids[orig_row] = kNullRowSentinel;
            out_valid_flags[orig_row] = 0u;
        }
    }
}

// Fast direct scan for statically small bounded windows (<= 16 rows) without building RMQ tables.
// For frames of length <= 16, DuckDB's fanout-16 segment tree visits [lo, hi] in a single
// left-to-right scan regardless of partition tree_base_offset.
__global__ void EvalMinMaxSmallFixedKernel(
    bool is_max, TenzzaWindowBoundedFrameSpec bounds, const uint32_t *sorted_rows,
    const uint32_t *part_ids, const uint32_t *part_starts,
    WinDeviceCol val_col, uint64_t n, void *dst_data, uint8_t *out_valid_flags) {
    TENZZA_WIN_GRID_STRIDE(s, n) {
        const uint32_t orig_row = sorted_rows[s];
        uint64_t part_lo = 0ULL;
        uint64_t lo = 0ULL;
        uint64_t hi = 0ULL;
        const bool ok = ComputeFrameBounds(TENZZA_WIN_FRAME_ROWS_BOUNDED, bounds, s, part_ids,
                                           part_starts, nullptr, nullptr,
                                           part_lo, lo, hi);
        if (!ok) {
            WriteZeroFixed(dst_data, val_col.dtype, orig_row);
            out_valid_flags[orig_row] = 0u;
            continue;
        }
        if (val_col.dtype == TENZZA_DTYPE_I128) {
            bool has_best = false;
            TenzzaI128 best{0ULL, 0LL};
            for (uint64_t i = lo; i <= hi; ++i) {
                const uint32_t r = sorted_rows[i];
                if (!WinColRowValid(val_col, r)) continue;
                const TenzzaI128 v = LoadWinColAsI128(val_col, r);
                if (!has_best ||
                    (is_max ? (CompareI128Vals(v, best) > 0) : (CompareI128Vals(v, best) < 0))) {
                    best = v;
                    has_best = true;
                }
            }
            if (has_best) {
                static_cast<TenzzaI128 *>(dst_data)[orig_row] = best;
                out_valid_flags[orig_row] = 1u;
            } else {
                static_cast<TenzzaI128 *>(dst_data)[orig_row] = TenzzaI128{0ULL, 0LL};
                out_valid_flags[orig_row] = 0u;
            }
        } else {
            ValidState<uint64_t> best{0ULL, 0ULL};
            for (uint64_t i = lo; i <= hi; ++i) {
                const uint32_t r = sorted_rows[i];
                if (!WinColRowValid(val_col, r)) continue;
                const ValidState<uint64_t> st = MakeWinMinMaxStateU64(val_col, r);
                if (best.has_val == 0ULL || (is_max ? (st.val > best.val) : (st.val < best.val))) {
                    best = st;
                }
            }
            if (best.has_val != 0ULL) {
                DecodeWinMinMaxStateU64(dst_data, val_col.dtype, orig_row, best);
                out_valid_flags[orig_row] = 1u;
            } else {
                WriteZeroFixed(dst_data, val_col.dtype, orig_row);
                out_valid_flags[orig_row] = 0u;
            }
        }
    }
}

__global__ void EvalMinMaxSmallRowsKernel(
    TenzzaWindowBoundedFrameSpec bounds, const uint32_t *sorted_rows, const uint32_t *part_ids,
    const uint32_t *part_starts, uint64_t n, uint32_t *out_src_row_ids,
    uint8_t *out_valid_flags, RowExtremumOp combine) {
    TENZZA_WIN_GRID_STRIDE(s, n) {
        const uint32_t orig_row = sorted_rows[s];
        uint64_t part_lo = 0ULL;
        uint64_t lo = 0ULL;
        uint64_t hi = 0ULL;
        const bool ok = ComputeFrameBounds(TENZZA_WIN_FRAME_ROWS_BOUNDED, bounds, s, part_ids,
                                           part_starts, nullptr, nullptr,
                                           part_lo, lo, hi);
        if (!ok) {
            out_src_row_ids[orig_row] = kNullRowSentinel;
            out_valid_flags[orig_row] = 0u;
            continue;
        }
        uint32_t best = kNullRowSentinel;
        for (uint64_t i = lo; i <= hi; ++i) {
            const uint32_t r = sorted_rows[i];
            if (!WinColRowValid(combine.col, r)) continue;
            best = combine(best, r);
        }
        if (best != kNullRowSentinel) {
            out_src_row_ids[orig_row] = best;
            out_valid_flags[orig_row] = 1u;
        } else {
            out_src_row_ids[orig_row] = kNullRowSentinel;
            out_valid_flags[orig_row] = 0u;
        }
    }
}

// --- 2-Pass Flat VARCHAR Output Gather Kernels ---


template <typename StateT, typename CombineOp>
inline int32_t BuildRmqTable(const StateT *d_vals, uint64_t n, uint64_t num_blocks,
                             uint32_t num_levels, StateT *d_blk_pref, StateT *d_blk_suff,
                             StateT *d_st, CombineOp combine, hipStream_t stream) {
    BuildRmqBlocksKernel<StateT, CombineOp><<<GridBlocksFor(num_blocks), kBlockThreads, 0,
                                              stream>>>(
        d_vals, n, num_blocks, d_blk_pref, d_blk_suff, d_st, combine);
    if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
    for (uint32_t k = 1u; k < num_levels; ++k) {
        const uint64_t half = 1ULL << (k - 1u);
        const uint64_t span = 1ULL << k;
        const uint64_t count = num_blocks - span + 1ULL;
        const StateT *prev_lvl = d_st + static_cast<uint64_t>(k - 1u) * num_blocks;
        StateT *curr_lvl = d_st + static_cast<uint64_t>(k) * num_blocks;
        BuildRmqSparseLevelKernel<StateT, CombineOp><<<GridBlocksFor(count), kBlockThreads, 0,
                                                       stream>>>(
            prev_lvl, curr_lvl, half, count, combine);
        if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
    }
    return TENZZA_WIN_OK;
}


// ---------------------------------------------------------------------------
// Full-GPU Multi-CTA 2-Pass Block-Prefix Segmented Scan (Portable CUDA/ROCm)
// & Shared-Memory Halo-Tiled Bounded Sliding Window Evaluators
// ---------------------------------------------------------------------------

constexpr uint32_t kPrefixTileThreads = 256u;
constexpr uint32_t kPrefixItemsPerThread = 4u;
constexpr uint32_t kPrefixTileItems = kPrefixTileThreads * kPrefixItemsPerThread;
constexpr uint32_t kBoundedHaloMaxRadiusSum = 128u;
constexpr uint32_t kBoundedHaloSmemCap = kBlockThreads + kBoundedHaloMaxRadiusSum;

template <typename StateT>
inline size_t TwoPassBlockPrefixTempBytes(size_t n) {
    size_t total = 0u;
    size_t cur = n;
    while (cur > kPrefixTileItems) {
        const size_t tiles = (cur + kPrefixTileItems - 1u) / kPrefixTileItems;
        total += AlignUp(tiles * sizeof(uint32_t)) + AlignUp(tiles * sizeof(StateT));
        cur = tiles;
    }
    return total;
}

template <typename StateT, typename CombineOp>
__global__ void TwoPassBlockPrefixPass1Kernel(const uint32_t *d_keys, StateT *d_vals, uint64_t n,
                                              uint32_t *d_blk_keys, StateT *d_blk_totals,
                                              CombineOp op) {
    __shared__ uint32_t s_key[2][kPrefixTileThreads];
    __shared__ StateT s_val[2][kPrefixTileThreads];

    const uint32_t t = threadIdx.x;
    const uint64_t num_tiles = (n + kPrefixTileItems - 1ULL) / kPrefixTileItems;
    for (uint64_t tile = blockIdx.x; tile < num_tiles; tile += gridDim.x) {
        const uint64_t tile_base = tile * static_cast<uint64_t>(kPrefixTileItems);
        const uint64_t tile_len =
            (n - tile_base < kPrefixTileItems) ? (n - tile_base) : kPrefixTileItems;
        const uint32_t last_t = static_cast<uint32_t>((tile_len - 1ULL) >> 2u);
        const uint64_t t_base = tile_base + static_cast<uint64_t>(t) * kPrefixItemsPerThread;
        const uint32_t m = (t_base < n)
                               ? static_cast<uint32_t>((n - t_base < kPrefixItemsPerThread)
                                                           ? (n - t_base)
                                                           : kPrefixItemsPerThread)
                               : 0u;

        uint32_t lk[kPrefixItemsPerThread];
        StateT lv[kPrefixItemsPerThread];
        for (uint32_t j = 0u; j < m; ++j) {
            lk[j] = d_keys[t_base + j];
            lv[j] = d_vals[t_base + j];
            if (j > 0u && lk[j] == lk[j - 1u]) {
                lv[j] = op(lv[j - 1u], lv[j]);
            }
        }

        uint32_t cur = 0u;
        if (m > 0u) {
            s_key[0][t] = lk[m - 1u];
            s_val[0][t] = lv[m - 1u];
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t offset = 1u; offset < kPrefixTileThreads; offset <<= 1u) {
            const uint32_t nxt = cur ^ 1u;
            if (m > 0u) {
                const uint32_t my_k = s_key[cur][t];
                StateT my_v = s_val[cur][t];
                if (t >= offset && s_key[cur][t - offset] == my_k) {
                    my_v = op(s_val[cur][t - offset], my_v);
                }
                s_key[nxt][t] = my_k;
                s_val[nxt][t] = my_v;
            }
            cur = nxt;
            __syncthreads();
        }

        if (m > 0u) {
            if (t > 0u) {
                const uint32_t ck = s_key[cur][t - 1u];
                const StateT cv = s_val[cur][t - 1u];
                for (uint32_t j = 0u; j < m; ++j) {
                    if (lk[j] == ck) lv[j] = op(cv, lv[j]);
                    else break;
                }
            }
            for (uint32_t j = 0u; j < m; ++j) {
                d_vals[t_base + j] = lv[j];
            }
        }
        if (d_blk_keys != nullptr && t == last_t) {
            d_blk_keys[tile] = s_key[cur][last_t];
            d_blk_totals[tile] = s_val[cur][last_t];
        }
        __syncthreads();
    }
}

template <typename StateT, typename CombineOp>
__global__ void TwoPassBlockPrefixPass2Kernel(const uint32_t *d_keys, StateT *d_vals, uint64_t n,
                                              const uint32_t *d_blk_keys,
                                              const StateT *d_blk_totals, CombineOp op) {
    const uint32_t t = threadIdx.x;
    const uint64_t num_tiles = (n + kPrefixTileItems - 1ULL) / kPrefixTileItems;
    for (uint64_t tile = static_cast<uint64_t>(blockIdx.x) + 1ULL; tile < num_tiles;
         tile += gridDim.x) {
        const uint64_t tile_base = tile * static_cast<uint64_t>(kPrefixTileItems);
        const uint32_t carry_k = d_blk_keys[tile - 1ULL];
        if (d_keys[tile_base] != carry_k) continue;
        const StateT carry_v = d_blk_totals[tile - 1ULL];
        #pragma unroll
        for (uint32_t j = 0u; j < kPrefixItemsPerThread; ++j) {
            const uint64_t idx = tile_base + static_cast<uint64_t>(j) * kPrefixTileThreads + t;
            if (idx < n && d_keys[idx] == carry_k) {
                d_vals[idx] = op(carry_v, d_vals[idx]);
            }
        }
    }
}

template <typename StateT, typename CombineOp>
inline hipError_t RunTwoPassBlockPrefix(const uint32_t *d_keys, StateT *d_vals, size_t n,
                                        CombineOp op, void *d_temp, size_t temp_cap,
                                        hipStream_t stream) {
    if (n == 0u) return hipSuccess;
    if (n <= kPrefixTileItems) {
        TwoPassBlockPrefixPass1Kernel<StateT, CombineOp><<<1u, kPrefixTileThreads, 0, stream>>>(
            d_keys, d_vals, static_cast<uint64_t>(n), nullptr, nullptr, op);
        return hipGetLastError();
    }
    const size_t need = TwoPassBlockPrefixTempBytes<StateT>(n);
    if (!d_temp || temp_cap < need) {
        size_t avail = temp_cap;
        return tenzza::runtime::prim::InclusiveScanByKey(d_temp, avail, d_keys, d_vals, d_vals,
                                                         op, n, stream);
    }
    const size_t num_tiles = (n + kPrefixTileItems - 1u) / kPrefixTileItems;
    const size_t k_bytes = AlignUp(num_tiles * sizeof(uint32_t));
    const size_t v_bytes = AlignUp(num_tiles * sizeof(StateT));
    auto *base = static_cast<uint8_t *>(d_temp);
    auto *d_blk_keys = reinterpret_cast<uint32_t *>(base);
    auto *d_blk_totals = reinterpret_cast<StateT *>(base + k_bytes);
    void *next_temp = base + k_bytes + v_bytes;
    const size_t next_cap = temp_cap - (k_bytes + v_bytes);

    const uint32_t g1 = static_cast<uint32_t>(
        num_tiles > kMaxGridBlocks ? kMaxGridBlocks : num_tiles);
    TwoPassBlockPrefixPass1Kernel<StateT, CombineOp><<<g1, kPrefixTileThreads, 0, stream>>>(
        d_keys, d_vals, static_cast<uint64_t>(n), d_blk_keys, d_blk_totals, op);
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return err;

    err = RunTwoPassBlockPrefix<StateT, CombineOp>(d_blk_keys, d_blk_totals, num_tiles, op,
                                                   next_temp, next_cap, stream);
    if (err != hipSuccess) return err;

    const uint32_t g2 = static_cast<uint32_t>(
        (num_tiles - 1u) > kMaxGridBlocks ? kMaxGridBlocks : (num_tiles - 1u));
    TwoPassBlockPrefixPass2Kernel<StateT, CombineOp><<<g2, kPrefixTileThreads, 0, stream>>>(
        d_keys, d_vals, static_cast<uint64_t>(n), d_blk_keys, d_blk_totals, op);
    return hipGetLastError();
}

inline bool ExtractSmallStaticBoundedOffsets(int32_t frame_kind,
                                             const TenzzaWindowBoundedFrameSpec &bounds,
                                             uint32_t max_radius_sum, uint32_t &left_off_out,
                                             uint32_t &right_off_out) {
    if (frame_kind != TENZZA_WIN_FRAME_ROWS_BOUNDED) return false;
    int64_t s_rel = 0LL, e_rel = 0LL;
    if (bounds.start_kind == TENZZA_WIN_BOUND_PRECEDING) s_rel = -bounds.start_offset;
    else if (bounds.start_kind == TENZZA_WIN_BOUND_CURRENT_ROW) s_rel = 0LL;
    else if (bounds.start_kind == TENZZA_WIN_BOUND_FOLLOWING) s_rel = bounds.start_offset;
    else return false;
    if (bounds.end_kind == TENZZA_WIN_BOUND_PRECEDING) e_rel = -bounds.end_offset;
    else if (bounds.end_kind == TENZZA_WIN_BOUND_CURRENT_ROW) e_rel = 0LL;
    else if (bounds.end_kind == TENZZA_WIN_BOUND_FOLLOWING) e_rel = bounds.end_offset;
    else return false;
    if (s_rel > e_rel) return false;
    const int64_t left_off = (s_rel < 0LL) ? -s_rel : 0LL;
    const int64_t right_off = (e_rel > 0LL) ? e_rel : 0LL;
    if (left_off > static_cast<int64_t>(max_radius_sum) ||
        right_off > static_cast<int64_t>(max_radius_sum) ||
        (left_off + right_off) > static_cast<int64_t>(max_radius_sum)) {
        return false;
    }
    left_off_out = static_cast<uint32_t>(left_off);
    right_off_out = static_cast<uint32_t>(right_off);
    return true;
}

__global__ void EvalFloatSmallBoundedTiledKernel(
    bool is_avg, TenzzaWindowBoundedFrameSpec bounds, uint32_t left_off, uint32_t right_off,
    const uint32_t *sorted_rows, const uint32_t *part_ids, const uint32_t *part_starts,
    WinDeviceCol val_col, uint64_t n, int32_t out_dtype, void *dst_data,
    uint8_t *out_valid_flags) {
    __shared__ double s_val[kBoundedHaloSmemCap];
    __shared__ uint8_t s_tag[kBoundedHaloSmemCap]; // 0=NULL, 1=finite, 2=NaN, 3=+Inf, 4=-Inf

    const uint32_t tid = threadIdx.x;
    const uint64_t num_tiles = (n + kBlockThreads - 1ULL) / kBlockThreads;
    for (uint64_t tile = blockIdx.x; tile < num_tiles; tile += gridDim.x) {
        const uint64_t tile_s0 = tile * static_cast<uint64_t>(kBlockThreads);
        const uint64_t tile_s1 =
            (tile_s0 + kBlockThreads < n) ? (tile_s0 + kBlockThreads) : n;
        const uint64_t halo_lo = (tile_s0 > left_off) ? (tile_s0 - left_off) : 0ULL;
        const uint64_t halo_hi =
            (tile_s1 + right_off < n) ? (tile_s1 + right_off) : n;
        const uint32_t halo_len = static_cast<uint32_t>(halo_hi - halo_lo);

        for (uint32_t j = tid; j < halo_len; j += kBlockThreads) {
            const uint32_t r = sorted_rows[halo_lo + j];
            if (!WinColRowValid(val_col, r)) {
                s_val[j] = 0.0;
                s_tag[j] = 0u;
            } else {
                const double v = LoadWinColAsDouble(val_col, r);
                s_val[j] = v;
                if (tenzza::runtime::semantics::IsNaNF64(v)) s_tag[j] = 2u;
                else if (IsPosInfF64(v)) s_tag[j] = 3u;
                else if (IsNegInfF64(v)) s_tag[j] = 4u;
                else s_tag[j] = 1u;
            }
        }
        __syncthreads();

        const uint64_t s = tile_s0 + tid;
        if (s < tile_s1) {
            const uint32_t orig_row = sorted_rows[s];
            uint64_t part_lo = 0ULL, lo = 0ULL, hi = 0ULL;
            const bool ok = ComputeFrameBounds(TENZZA_WIN_FRAME_ROWS_BOUNDED, bounds, s, part_ids,
                                               part_starts, nullptr, nullptr, part_lo, lo, hi);
            if (!ok) {
                WriteZeroFixed(dst_data, out_dtype, orig_row);
                out_valid_flags[orig_row] = 0u;
            } else {
                uint64_t cnt_valid = 0ULL;
                uint32_t cnt_nan = 0u, cnt_pinf = 0u, cnt_ninf = 0u;
                double sum = 0.0;
                const uint32_t i0 = static_cast<uint32_t>(lo - halo_lo);
                const uint32_t i1 = static_cast<uint32_t>(hi - halo_lo);
                for (uint32_t i = i0; i <= i1; ++i) {
                    const uint8_t tg = s_tag[i];
                    if (tg == 0u) continue;
                    ++cnt_valid;
                    if (tg == 1u) sum += s_val[i];
                    else if (tg == 2u) ++cnt_nan;
                    else if (tg == 3u) ++cnt_pinf;
                    else ++cnt_ninf;
                }
                if (cnt_valid == 0ULL) {
                    WriteZeroFixed(dst_data, out_dtype, orig_row);
                    out_valid_flags[orig_row] = 0u;
                } else {
                    double res = 0.0;
                    if (cnt_nan > 0u || (cnt_pinf > 0u && cnt_ninf > 0u)) res = QuietNaNF64();
                    else if (cnt_pinf > 0u) res = PosInfF64();
                    else if (cnt_ninf > 0u) res = NegInfF64();
                    else res = is_avg ? tenzza::common::semantics::FloatingMean(sum, cnt_valid) : sum;
                    if (out_dtype == TENZZA_DTYPE_F32) {
                        static_cast<float *>(dst_data)[orig_row] =
                            tenzza::runtime::semantics::CanonicalizeNaNF32(static_cast<float>(res));
                    } else {
                        static_cast<double *>(dst_data)[orig_row] =
                            tenzza::runtime::semantics::CanonicalizeNaNF64(res);
                    }
                    out_valid_flags[orig_row] = 1u;
                }
            }
        }
        __syncthreads();
    }
}

__global__ void EvalMinMaxSmallBoundedTiledU64Kernel(
    bool is_max, TenzzaWindowBoundedFrameSpec bounds, uint32_t left_off, uint32_t right_off,
    const uint32_t *sorted_rows, const uint32_t *part_ids, const uint32_t *part_starts,
    WinDeviceCol val_col, uint64_t n, void *dst_data, uint8_t *out_valid_flags) {
    __shared__ ValidState<uint64_t> s_st[kBoundedHaloSmemCap];

    const uint32_t tid = threadIdx.x;
    const uint64_t num_tiles = (n + kBlockThreads - 1ULL) / kBlockThreads;
    for (uint64_t tile = blockIdx.x; tile < num_tiles; tile += gridDim.x) {
        const uint64_t tile_s0 = tile * static_cast<uint64_t>(kBlockThreads);
        const uint64_t tile_s1 =
            (tile_s0 + kBlockThreads < n) ? (tile_s0 + kBlockThreads) : n;
        const uint64_t halo_lo = (tile_s0 > left_off) ? (tile_s0 - left_off) : 0ULL;
        const uint64_t halo_hi =
            (tile_s1 + right_off < n) ? (tile_s1 + right_off) : n;
        const uint32_t halo_len = static_cast<uint32_t>(halo_hi - halo_lo);

        for (uint32_t j = tid; j < halo_len; j += kBlockThreads) {
            const uint32_t r = sorted_rows[halo_lo + j];
            s_st[j] = WinColRowValid(val_col, r) ? MakeWinMinMaxStateU64(val_col, r)
                                                 : ValidState<uint64_t>{0ULL, 0ULL};
        }
        __syncthreads();

        const uint64_t s = tile_s0 + tid;
        if (s < tile_s1) {
            const uint32_t orig_row = sorted_rows[s];
            uint64_t part_lo = 0ULL, lo = 0ULL, hi = 0ULL;
            const bool ok = ComputeFrameBounds(TENZZA_WIN_FRAME_ROWS_BOUNDED, bounds, s, part_ids,
                                               part_starts, nullptr, nullptr, part_lo, lo, hi);
            if (!ok) {
                WriteZeroFixed(dst_data, val_col.dtype, orig_row);
                out_valid_flags[orig_row] = 0u;
            } else {
                ValidState<uint64_t> best{0ULL, 0ULL};
                const uint32_t i0 = static_cast<uint32_t>(lo - halo_lo);
                const uint32_t i1 = static_cast<uint32_t>(hi - halo_lo);
                for (uint32_t i = i0; i <= i1; ++i) {
                    const ValidState<uint64_t> st = s_st[i];
                    if (st.has_val == 0ULL) continue;
                    if (best.has_val == 0ULL ||
                        (is_max ? (st.val > best.val) : (st.val < best.val))) {
                        best = st;
                    }
                }
                if (best.has_val != 0ULL) {
                    DecodeWinMinMaxStateU64(dst_data, val_col.dtype, orig_row, best);
                    out_valid_flags[orig_row] = 1u;
                } else {
                    WriteZeroFixed(dst_data, val_col.dtype, orig_row);
                    out_valid_flags[orig_row] = 0u;
                }
            }
        }
        __syncthreads();
    }
}

__global__ void EvalMinMaxSmallBoundedTiledI128Kernel(
    bool is_max, TenzzaWindowBoundedFrameSpec bounds, uint32_t left_off, uint32_t right_off,
    const uint32_t *sorted_rows, const uint32_t *part_ids, const uint32_t *part_starts,
    WinDeviceCol val_col, uint64_t n, void *dst_data, uint8_t *out_valid_flags) {
    __shared__ ValidState<TenzzaI128> s_st[kBoundedHaloSmemCap];

    const uint32_t tid = threadIdx.x;
    const uint64_t num_tiles = (n + kBlockThreads - 1ULL) / kBlockThreads;
    for (uint64_t tile = blockIdx.x; tile < num_tiles; tile += gridDim.x) {
        const uint64_t tile_s0 = tile * static_cast<uint64_t>(kBlockThreads);
        const uint64_t tile_s1 =
            (tile_s0 + kBlockThreads < n) ? (tile_s0 + kBlockThreads) : n;
        const uint64_t halo_lo = (tile_s0 > left_off) ? (tile_s0 - left_off) : 0ULL;
        const uint64_t halo_hi =
            (tile_s1 + right_off < n) ? (tile_s1 + right_off) : n;
        const uint32_t halo_len = static_cast<uint32_t>(halo_hi - halo_lo);

        for (uint32_t j = tid; j < halo_len; j += kBlockThreads) {
            const uint32_t r = sorted_rows[halo_lo + j];
            s_st[j] = WinColRowValid(val_col, r)
                          ? ValidState<TenzzaI128>{LoadWinColAsI128(val_col, r), 1ULL}
                          : ValidState<TenzzaI128>{TenzzaI128{0ULL, 0LL}, 0ULL};
        }
        __syncthreads();

        const uint64_t s = tile_s0 + tid;
        if (s < tile_s1) {
            const uint32_t orig_row = sorted_rows[s];
            uint64_t part_lo = 0ULL, lo = 0ULL, hi = 0ULL;
            const bool ok = ComputeFrameBounds(TENZZA_WIN_FRAME_ROWS_BOUNDED, bounds, s, part_ids,
                                               part_starts, nullptr, nullptr, part_lo, lo, hi);
            if (!ok) {
                static_cast<TenzzaI128 *>(dst_data)[orig_row] = TenzzaI128{0ULL, 0LL};
                out_valid_flags[orig_row] = 0u;
            } else {
                bool has_best = false;
                TenzzaI128 best{0ULL, 0LL};
                const uint32_t i0 = static_cast<uint32_t>(lo - halo_lo);
                const uint32_t i1 = static_cast<uint32_t>(hi - halo_lo);
                for (uint32_t i = i0; i <= i1; ++i) {
                    const ValidState<TenzzaI128> st = s_st[i];
                    if (st.has_val == 0ULL) continue;
                    if (!has_best ||
                        (is_max ? (CompareI128Vals(st.val, best) > 0)
                                : (CompareI128Vals(st.val, best) < 0))) {
                        best = st.val;
                        has_best = true;
                    }
                }
                if (has_best) {
                    static_cast<TenzzaI128 *>(dst_data)[orig_row] = best;
                    out_valid_flags[orig_row] = 1u;
                } else {
                    static_cast<TenzzaI128 *>(dst_data)[orig_row] = TenzzaI128{0ULL, 0LL};
                    out_valid_flags[orig_row] = 0u;
                }
            }
        }
        __syncthreads();
    }
}

__global__ void ScatterMinMaxU64PrefixKernel(const uint32_t *sorted_rows,
                                             const ValidState<uint64_t> *prefix, uint64_t n,
                                             int32_t out_dtype, void *dst_data,
                                             uint8_t *out_valid_flags) {
    TENZZA_WIN_GRID_STRIDE(s, n) {
        const uint32_t orig_row = sorted_rows[s];
        const ValidState<uint64_t> best = prefix[s];
        if (best.has_val != 0ULL) {
            DecodeWinMinMaxStateU64(dst_data, out_dtype, orig_row, best);
            out_valid_flags[orig_row] = 1u;
        } else {
            WriteZeroFixed(dst_data, out_dtype, orig_row);
            out_valid_flags[orig_row] = 0u;
        }
    }
}

__global__ void ScatterMinMaxI128PrefixKernel(const uint32_t *sorted_rows,
                                              const ValidState<TenzzaI128> *prefix, uint64_t n,
                                              void *dst_data, uint8_t *out_valid_flags) {
    TENZZA_WIN_GRID_STRIDE(s, n) {
        const uint32_t orig_row = sorted_rows[s];
        const ValidState<TenzzaI128> best = prefix[s];
        if (best.has_val != 0ULL) {
            static_cast<TenzzaI128 *>(dst_data)[orig_row] = best.val;
            out_valid_flags[orig_row] = 1u;
        } else {
            static_cast<TenzzaI128 *>(dst_data)[orig_row] = TenzzaI128{0ULL, 0LL};
            out_valid_flags[orig_row] = 0u;
        }
    }
}

} // namespace

int32_t QueryWindowPrefixScanTempBytes(bool use_interval_prefix, bool use_i64_fast_sum,
                                       bool use_i64_valid_fast_sum, bool use_i128_prefix,
                                       bool use_float_prefix, size_t n_sz,
                                       size_t &max_temp_inout) {
    if (use_interval_prefix) {
        max_temp_inout = std::max(max_temp_inout, TwoPassBlockPrefixTempBytes<IntervalPrefix>(n_sz));
    } else if (use_i64_fast_sum) {
        max_temp_inout = std::max(max_temp_inout, TwoPassBlockPrefixTempBytes<int64_t>(n_sz));
    } else if (use_i64_valid_fast_sum) {
        max_temp_inout = std::max(max_temp_inout, TwoPassBlockPrefixTempBytes<I64SumValidState>(n_sz));
    } else if (use_i128_prefix) {
        max_temp_inout = std::max(max_temp_inout, TwoPassBlockPrefixTempBytes<I128SumState>(n_sz));
    } else if (use_float_prefix) {
        max_temp_inout = std::max(max_temp_inout, TwoPassBlockPrefixTempBytes<FloatSumState>(n_sz));
    }
    return TENZZA_WIN_OK;
}

int32_t EvalRunningSumI64Window(const WindowOrder &order, const WinDeviceCol &value, uint64_t n,
                                int64_t *prefix, void *temp, size_t capacity,
                                TenzzaColumnView &dst) {
    const uint32_t grid = GridBlocksFor(n);
    const auto stream = order.lease.stream();
    const WinFixedColLight light = MakeWinFixedColLight(value);
    PrepI64RunningSumKernel<<<grid, kBlockThreads, 0, stream>>>(order.rows, light, n, prefix);
    if (HipFail(hipGetLastError()) ||
        HipFail(RunTwoPassBlockPrefix<int64_t, PlusI64Op>(
            order.parts, prefix, static_cast<size_t>(n), PlusI64Op{}, temp, capacity, stream))) {
        return TENZZA_WIN_ERR_KERNEL_LAUNCH;
    }
    ScatterI64RunningSumToI128Kernel<<<grid, kBlockThreads, 0, stream>>>(
        order.rows, prefix, n, static_cast<TenzzaI128 *>(dst.d_data));
    return HipFail(hipGetLastError()) ? TENZZA_WIN_ERR_KERNEL_LAUNCH : TENZZA_WIN_OK;
}

int32_t EvalRunningSumI64ValidWindow(const WindowOrder &order, const WinDeviceCol &value,
                                     uint64_t n, I64SumValidState *prefix, void *temp,
                                     size_t capacity, TenzzaColumnView &dst, uint8_t *valid) {
    const uint32_t grid = GridBlocksFor(n);
    const auto stream = order.lease.stream();
    const WinFixedColLight light = MakeWinFixedColLight(value);
    PrepI64ValidRunningSumKernel<<<grid, kBlockThreads, 0, stream>>>(order.rows, light, n, prefix);
    if (HipFail(hipGetLastError()) ||
        HipFail(RunTwoPassBlockPrefix<I64SumValidState, PlusI64SumValidOp>(
            order.parts, prefix, static_cast<size_t>(n), PlusI64SumValidOp{}, temp, capacity,
            stream))) {
        return TENZZA_WIN_ERR_KERNEL_LAUNCH;
    }
    ScatterI64ValidRunningSumToI128Kernel<<<grid, kBlockThreads, 0, stream>>>(
        order.rows, prefix, n, static_cast<TenzzaI128 *>(dst.d_data), valid);
    return HipFail(hipGetLastError()) ? TENZZA_WIN_ERR_KERNEL_LAUNCH : TENZZA_WIN_OK;
}

int32_t EvalIntegralWindow(const WindowOrder &order, const TenzzaWindowSpec &spec,
                          TenzzaWindowBoundedFrameSpec bounds, const WinDeviceCol &value,
                          uint64_t n, I128SumState *prefix, void *temp, size_t capacity,
                          TenzzaColumnView &dst, uint8_t *valid, uint32_t *status,
                          bool reuse_prefix) {
    const uint32_t grid = GridBlocksFor(n);
    const auto stream = order.lease.stream();
    if (HipFail(hipMemsetAsync(status, 0, sizeof(*status), stream)))
        return TENZZA_WIN_ERR_KERNEL_LAUNCH;
    if (!reuse_prefix) {
        PrepI128SumKernel<<<grid, kBlockThreads, 0, stream>>>(
            order.rows, value, n, static_cast<uint64_t>(INT64_MAX) / n,
            spec.func_kind == TENZZA_WIN_AVG_TIME_TZ, prefix);
        if (HipFail(hipGetLastError()) ||
            HipFail(RunTwoPassBlockPrefix<I128SumState, PlusI128SumOp>(
                order.parts, prefix, static_cast<size_t>(n), PlusI128SumOp{}, temp, capacity,
                stream))) {
            return TENZZA_WIN_ERR_KERNEL_LAUNCH;
        }
    }
    auto launch = [&](auto wide) {
        EvalI128PrefixBoundedKernel<decltype(wide)::value><<<grid, kBlockThreads, 0, stream>>>(
            spec.func_kind, spec.frame_kind, bounds, order.rows, order.parts, order.part_starts,
            order.peers, order.peer_starts, prefix, n, value.dtype, value.avg_scale_bits,
            dst.dtype, dst.d_data, valid, status);
    };
    if (value.dtype == TENZZA_DTYPE_I128) launch(std::true_type{});
    else launch(std::false_type{});
    return HipFail(hipGetLastError()) ? TENZZA_WIN_ERR_KERNEL_LAUNCH : TENZZA_WIN_OK;
}

int32_t EvalIntervalWindow(const WindowOrder &order, const TenzzaWindowSpec &spec,
                           TenzzaWindowBoundedFrameSpec bounds, const WinDeviceCol &value,
                           uint64_t n, IntervalPrefix *prefix, void *temp, size_t capacity,
                           TenzzaColumnView &dst, uint8_t *valid, uint32_t *status,
                           bool reuse_prefix) {
    const uint32_t grid = GridBlocksFor(n);
    const auto stream = order.lease.stream();
    if (HipFail(hipMemsetAsync(status, 0, sizeof(*status), stream)))
        return TENZZA_WIN_ERR_KERNEL_LAUNCH;
    if (!reuse_prefix) {
        PrepareIntervalPrefixKernel<<<grid, kBlockThreads, 0, stream>>>(
            order.rows, value, n, INT32_MAX / static_cast<int64_t>(n),
            INT64_MAX / static_cast<int64_t>(n), prefix);
        if (HipFail(hipGetLastError()) ||
            HipFail(RunTwoPassBlockPrefix<IntervalPrefix, AddIntervalPrefix>(
                order.parts, prefix, static_cast<size_t>(n), AddIntervalPrefix{}, temp, capacity,
                stream))) {
            return TENZZA_WIN_ERR_KERNEL_LAUNCH;
        }
    }
    AverageIntervalWindowKernel<<<grid, kBlockThreads, 0, stream>>>(
        spec.frame_kind, bounds, order.rows, order.parts, order.part_starts, order.peers,
        order.peer_starts, prefix, n, static_cast<TenzzaI128 *>(dst.d_data), valid, status);
    return HipFail(hipGetLastError()) ? TENZZA_WIN_ERR_KERNEL_LAUNCH : TENZZA_WIN_OK;
}

int32_t EvalFloatWindow(const WindowOrder &order, const TenzzaWindowSpec &spec,
                        TenzzaWindowBoundedFrameSpec bounds, const WinDeviceCol &value,
                        uint64_t n, FloatSumState *prefix, void *temp, size_t capacity,
                        TenzzaColumnView &dst, uint8_t *valid, bool reuse_prefix) {
    const uint32_t grid = GridBlocksFor(n);
    const auto stream = order.lease.stream();
    if (!reuse_prefix) {
        PrepFloatSumKernel<<<grid, kBlockThreads, 0, stream>>>(order.rows, value, n, prefix);
        if (HipFail(hipGetLastError()) ||
            HipFail(RunTwoPassBlockPrefix<FloatSumState, PlusFloatSumOp>(
                order.parts, prefix, static_cast<size_t>(n), PlusFloatSumOp{}, temp, capacity,
                stream))) {
            return TENZZA_WIN_ERR_KERNEL_LAUNCH;
        }
    }
    uint32_t left_off = 0u, right_off = 0u;
    if (ExtractSmallStaticBoundedOffsets(spec.frame_kind, bounds, kBoundedHaloMaxRadiusSum,
                                         left_off, right_off)) {
        EvalFloatSmallBoundedTiledKernel<<<grid, kBlockThreads, 0, stream>>>(
            spec.func_kind == TENZZA_WIN_AVG, bounds, left_off, right_off, order.rows, order.parts,
            order.part_starts, value, n, dst.dtype, dst.d_data, valid);
        return HipFail(hipGetLastError()) ? TENZZA_WIN_ERR_KERNEL_LAUNCH : TENZZA_WIN_OK;
    }
    EvalFloatPrefixBoundedKernel<<<grid, kBlockThreads, 0, stream>>>(
        spec.func_kind == TENZZA_WIN_AVG, spec.frame_kind, bounds, order.rows, order.parts,
        order.part_starts, order.peers, order.peer_starts, value, prefix, n, dst.dtype,
        dst.d_data, valid);
    return HipFail(hipGetLastError()) ? TENZZA_WIN_ERR_KERNEL_LAUNCH : TENZZA_WIN_OK;
}

int32_t EvalMinMaxRowsWindow(const WindowOrder &order, const TenzzaWindowSpec &spec,
                             TenzzaWindowBoundedFrameSpec bounds, const WinDeviceCol &value,
                             uint64_t n, bool is_max, bool extreme_rows, bool use_rmq,
                             uint64_t rmq_blocks, uint32_t rmq_levels, void *d_rmq_vals,
                             void *d_rmq_pref, void *d_rmq_suff, void *d_rmq_st, uint32_t *ids,
                             uint8_t *valid) {
    const uint32_t grid = GridBlocksFor(n);
    const auto stream = order.lease.stream();
    RowExtremumOp op{value, static_cast<uint8_t>(is_max), {0u, 0u, 0u}};
    if (!use_rmq) {
        EvalMinMaxSmallRowsKernel<<<grid, kBlockThreads, 0, stream>>>(
            bounds, order.rows, order.parts, order.part_starts, n, ids, valid, op);
    } else {
        auto *vals = static_cast<uint32_t *>(d_rmq_vals);
        auto *pref = static_cast<uint32_t *>(d_rmq_pref);
        auto *suff = static_cast<uint32_t *>(d_rmq_suff);
        auto *st = static_cast<uint32_t *>(d_rmq_st);
        PrepRmqRowsKernel<<<grid, kBlockThreads, 0, stream>>>(order.rows, value, n, vals);
        if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
        const auto rc = BuildRmqTable(vals, n, rmq_blocks, rmq_levels, pref, suff, st, op, stream);
        if (rc != TENZZA_WIN_OK) return rc;
        tenzza::runtime::StreamScopedDeviceBuf tree_offs;
        if (extreme_rows && spec.frame_kind != TENZZA_WIN_FRAME_FULL_PARTITION &&
            order.num_part_keys > 0u) {
            const int32_t dev_id = order.lease.raw() ? order.lease.raw()->device_id : 0;
            const int32_t trc = ComputeDuckDbPartTreeOffsetsHost(
                order.d_keys, order.num_part_keys, order.rows, order.parts, order.part_starts, n,
                tree_offs, stream, dev_id);
            if (trc != TENZZA_WIN_OK) return trc;
        }
        EvalMinMaxRowsRmqKernel<<<grid, kBlockThreads, 0, stream>>>(
            spec.frame_kind, bounds, order.rows, order.parts, order.part_starts, order.peers,
            order.peer_starts, tree_offs.As<uint32_t>(), vals, pref, suff, st, rmq_blocks, n, ids,
            valid, op, extreme_rows);
    }
    return HipFail(hipGetLastError()) ? TENZZA_WIN_ERR_KERNEL_LAUNCH : TENZZA_WIN_OK;
}

int32_t EvalMinMaxFixedWindow(const WindowOrder &order, const TenzzaWindowSpec &spec,
                              TenzzaWindowBoundedFrameSpec bounds, const WinDeviceCol &value,
                              uint64_t n, bool is_max, bool use_rmq, uint64_t rmq_blocks,
                              uint32_t rmq_levels, void *d_rmq_vals, void *d_rmq_pref,
                              void *d_rmq_suff, void *d_rmq_st, TenzzaColumnView &dst,
                              uint8_t *valid) {
    const uint32_t grid = GridBlocksFor(n);
    const auto stream = order.lease.stream();
    const int32_t dev_id = order.lease.raw() ? order.lease.raw()->device_id : 0;
    const bool is_float_val =
        (value.dtype == TENZZA_DTYPE_F32 || value.dtype == TENZZA_DTYPE_F64);
    uint32_t left_off = 0u, right_off = 0u;
    const uint32_t max_halo = is_float_val ? 15u : kBoundedHaloMaxRadiusSum;
    if (ExtractSmallStaticBoundedOffsets(spec.frame_kind, bounds, max_halo, left_off, right_off)) {
        if (value.dtype == TENZZA_DTYPE_I128) {
            EvalMinMaxSmallBoundedTiledI128Kernel<<<grid, kBlockThreads, 0, stream>>>(
                is_max, bounds, left_off, right_off, order.rows, order.parts, order.part_starts,
                value, n, dst.d_data, valid);
        } else {
            EvalMinMaxSmallBoundedTiledU64Kernel<<<grid, kBlockThreads, 0, stream>>>(
                is_max, bounds, left_off, right_off, order.rows, order.parts, order.part_starts,
                value, n, dst.d_data, valid);
        }
        return HipFail(hipGetLastError()) ? TENZZA_WIN_ERR_KERNEL_LAUNCH : TENZZA_WIN_OK;
    }
    if (!use_rmq) {
        EvalMinMaxSmallFixedKernel<<<grid, kBlockThreads, 0, stream>>>(
            is_max, bounds, order.rows, order.parts, order.part_starts,
            value, n, dst.d_data, valid);
        return HipFail(hipGetLastError()) ? TENZZA_WIN_ERR_KERNEL_LAUNCH : TENZZA_WIN_OK;
    }
    const bool is_running_unbounded =
        (spec.frame_kind == TENZZA_WIN_FRAME_ROWS_UNBOUNDED_TO_CURRENT) ||
        (spec.frame_kind == TENZZA_WIN_FRAME_ROWS_BOUNDED &&
         bounds.start_kind == TENZZA_WIN_BOUND_UNBOUNDED_PRECEDING &&
         bounds.end_kind == TENZZA_WIN_BOUND_CURRENT_ROW);
    if (!is_float_val && is_running_unbounded) {
        const size_t n_sz = static_cast<size_t>(n);
        if (value.dtype == TENZZA_DTYPE_I128) {
            const size_t pref_cap = n_sz * sizeof(ValidState<TenzzaI128>);
            if (pref_cap >= TwoPassBlockPrefixTempBytes<ValidState<TenzzaI128>>(n_sz)) {
                auto *vals = static_cast<ValidState<TenzzaI128> *>(d_rmq_vals);
                PrepRmqI128Kernel<<<grid, kBlockThreads, 0, stream>>>(order.rows, value, n, vals);
                if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
                const hipError_t err =
                    is_max ? RunTwoPassBlockPrefix<ValidState<TenzzaI128>, MaxI128ValidOp>(
                                 order.parts, vals, n_sz, MaxI128ValidOp{}, d_rmq_pref, pref_cap,
                                 stream)
                           : RunTwoPassBlockPrefix<ValidState<TenzzaI128>, MinI128ValidOp>(
                                 order.parts, vals, n_sz, MinI128ValidOp{}, d_rmq_pref, pref_cap,
                                 stream);
                if (HipFail(err)) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
                ScatterMinMaxI128PrefixKernel<<<grid, kBlockThreads, 0, stream>>>(
                    order.rows, vals, n, dst.d_data, valid);
                return HipFail(hipGetLastError()) ? TENZZA_WIN_ERR_KERNEL_LAUNCH : TENZZA_WIN_OK;
            }
        } else {
            const size_t pref_cap = n_sz * sizeof(ValidState<uint64_t>);
            if (pref_cap >= TwoPassBlockPrefixTempBytes<ValidState<uint64_t>>(n_sz)) {
                auto *vals = static_cast<ValidState<uint64_t> *>(d_rmq_vals);
                PrepRmqU64Kernel<<<grid, kBlockThreads, 0, stream>>>(order.rows, value, n, vals);
                if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
                const hipError_t err =
                    is_max ? RunTwoPassBlockPrefix<ValidState<uint64_t>, MaxU64ValidOp>(
                                 order.parts, vals, n_sz, MaxU64ValidOp{}, d_rmq_pref, pref_cap,
                                 stream)
                           : RunTwoPassBlockPrefix<ValidState<uint64_t>, MinU64ValidOp>(
                                 order.parts, vals, n_sz, MinU64ValidOp{}, d_rmq_pref, pref_cap,
                                 stream);
                if (HipFail(err)) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
                ScatterMinMaxU64PrefixKernel<<<grid, kBlockThreads, 0, stream>>>(
                    order.rows, vals, n, dst.dtype, dst.d_data, valid);
                return HipFail(hipGetLastError()) ? TENZZA_WIN_ERR_KERNEL_LAUNCH : TENZZA_WIN_OK;
            }
        }
    }
    const bool need_tree_offs =
        (order.num_part_keys > 0u) && is_float_val &&
        (use_rmq && spec.frame_kind != TENZZA_WIN_FRAME_FULL_PARTITION);
    tenzza::runtime::StreamScopedDeviceBuf tree_offs;
    if (need_tree_offs) {
        const int32_t trc = ComputeDuckDbPartTreeOffsetsHost(
            order.d_keys, order.num_part_keys, order.rows, order.parts, order.part_starts, n,
            tree_offs, stream, dev_id);
        if (trc != TENZZA_WIN_OK) return trc;
    }
    if (value.dtype == TENZZA_DTYPE_I128) {
        auto *vals = static_cast<ValidState<TenzzaI128> *>(d_rmq_vals);
        auto *pref = static_cast<ValidState<TenzzaI128> *>(d_rmq_pref);
        auto *suff = static_cast<ValidState<TenzzaI128> *>(d_rmq_suff);
        auto *st = static_cast<ValidState<TenzzaI128> *>(d_rmq_st);
        PrepRmqI128Kernel<<<grid, kBlockThreads, 0, stream>>>(order.rows, value, n, vals);
        if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
        if (is_max) {
            const int32_t brc = BuildRmqTable(vals, n, rmq_blocks, rmq_levels, pref, suff, st,
                                              MaxI128ValidOp{}, stream);
            if (brc != TENZZA_WIN_OK) return brc;
            EvalMinMaxI128RmqKernel<<<grid, kBlockThreads, 0, stream>>>(
                spec.frame_kind, bounds, order.rows, order.parts, order.part_starts, order.peers,
                order.peer_starts, vals, pref, suff, st, rmq_blocks, n, dst.d_data, valid,
                MaxI128ValidOp{});
        } else {
            const int32_t brc = BuildRmqTable(vals, n, rmq_blocks, rmq_levels, pref, suff, st,
                                              MinI128ValidOp{}, stream);
            if (brc != TENZZA_WIN_OK) return brc;
            EvalMinMaxI128RmqKernel<<<grid, kBlockThreads, 0, stream>>>(
                spec.frame_kind, bounds, order.rows, order.parts, order.part_starts, order.peers,
                order.peer_starts, vals, pref, suff, st, rmq_blocks, n, dst.d_data, valid,
                MinI128ValidOp{});
        }
        return HipFail(hipGetLastError()) ? TENZZA_WIN_ERR_KERNEL_LAUNCH : TENZZA_WIN_OK;
    }
    auto *vals = static_cast<ValidState<uint64_t> *>(d_rmq_vals);
    auto *pref = static_cast<ValidState<uint64_t> *>(d_rmq_pref);
    auto *suff = static_cast<ValidState<uint64_t> *>(d_rmq_suff);
    auto *st = static_cast<ValidState<uint64_t> *>(d_rmq_st);
    PrepRmqU64Kernel<<<grid, kBlockThreads, 0, stream>>>(order.rows, value, n, vals);
    if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
    if (is_max) {
        const int32_t brc = BuildRmqTable(vals, n, rmq_blocks, rmq_levels, pref, suff, st,
                                          MaxU64ValidOp{}, stream);
        if (brc != TENZZA_WIN_OK) return brc;
        EvalMinMaxU64RmqKernel<<<grid, kBlockThreads, 0, stream>>>(
            spec.frame_kind, bounds, order.rows, order.parts, order.part_starts, order.peers,
            order.peer_starts, tree_offs.As<uint32_t>(), vals, pref, suff, st, rmq_blocks, n,
            dst.dtype, dst.d_data, valid, MaxU64ValidOp{});
    } else {
        const int32_t brc = BuildRmqTable(vals, n, rmq_blocks, rmq_levels, pref, suff, st,
                                          MinU64ValidOp{}, stream);
        if (brc != TENZZA_WIN_OK) return brc;
        EvalMinMaxU64RmqKernel<<<grid, kBlockThreads, 0, stream>>>(
            spec.frame_kind, bounds, order.rows, order.parts, order.part_starts, order.peers,
            order.peer_starts, tree_offs.As<uint32_t>(), vals, pref, suff, st, rmq_blocks, n,
            dst.dtype, dst.d_data, valid, MinU64ValidOp{});
    }
    return HipFail(hipGetLastError()) ? TENZZA_WIN_ERR_KERNEL_LAUNCH : TENZZA_WIN_OK;
}

} // namespace tenzza::window::ext
