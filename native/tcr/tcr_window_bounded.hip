// SPDX-License-Identifier: Apache-2.0
// Native zero-LibTorch GPU Extended Window Operations:
//   - tqex_tcr_window_eval_bounded_v1:
//       * Full support for all 14 window functions (ROW_NUMBER, RANK, DENSE_RANK, LAG, LEAD,
//         SUM_I128, SUM_F64, AVG, MIN, MAX, COUNT, COUNT_STAR, FIRST_VALUE, LAST_VALUE)
//       * All 4 valid frame modes: FULL_PARTITION, ROWS_UNBOUNDED_TO_CURRENT,
//         RANGE_UNBOUNDED_TO_CURRENT, and ROWS_BOUNDED (exact 64-bit clamping & empty frames)
//       * O(1) prefix-sum SUM/AVG/COUNT (exact I128 for integers; NaN/Inf-exact FloatSumState
//         + finite-overflow fallback for F32/F64), O(1) 2-level Block-Prefix/Suffix + Block
//         Sparse Table RMQ for MIN/MAX across numeric, I128, and FLAT/compressed VARCHAR,
//         and 2-pass VARCHAR gather respecting TQEX_TCR_RA_ERR_BUFFER_TOO_SMALL.
//   - tqex_tcr_window_qualify_topk_v1:
//       * Fused QUALIFY ROW_NUMBER()/RANK()/DENSE_RANK() <= K (or < K) sorting ONLY partition
//         and order keys with zero wide payload materialization, NULL==NULL partition grouping,
//         and optional compacted rank output column.
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).

#include "tcr/tcr_window_bounded_common.hpp"
#include "tcr/tcr_window_interval.hpp"

#include <cmath>
#include <type_traits>

namespace tqex_tcr_win_ext {

// ---------------------------------------------------------------------------
// Core Partition, Bitmask, RMQ, Bounded Evaluation, & QUALIFY Kernels
// ---------------------------------------------------------------------------

__global__ void FillArangeU32Kernel(uint32_t *dst, uint64_t n) {
    TQEX_WIN_GRID_STRIDE(i, n) { dst[i] = static_cast<uint32_t>(i); }
}

__global__ void FillAllValidBitmaskKernel(uint64_t *valid_bits, uint64_t n) {
    const uint64_t nw = (n + 63ULL) >> 6u;
    TQEX_WIN_GRID_STRIDE(w, nw) { valid_bits[w] = WordTailMask(w, nw, n); }
}

__global__ void PackFlagsToBitmaskKernel(const uint8_t *flags, uint64_t n, uint64_t *valid_out,
                                         uint32_t *any_null_out) {
    const uint64_t nw = (n + 63ULL) >> 6u;
    TQEX_WIN_GRID_STRIDE(w, nw) {
        uint64_t word = 0ULL;
        const uint64_t base = w << 6u;
        const uint64_t limit = (base + 64ULL < n) ? 64ULL : (n - base);
        for (uint64_t b = 0ULL; b < limit; ++b) {
            if (flags[base + b] != 0u) word |= (1ULL << b);
        }
        if (valid_out != nullptr) valid_out[w] = word;
        if (any_null_out != nullptr && word != WordTailMask(w, nw, n)) atomicOr(any_null_out, 1u);
    }
}

__global__ void MarkWinBoundariesKernel(const uint32_t *sorted_rows, const WinDeviceCol *cols,
                                        uint32_t num_part_keys, uint32_t num_order_keys,
                                        uint64_t n, uint32_t *part_heads,
                                        uint32_t *peer_heads_or_null) {
    TQEX_WIN_GRID_STRIDE(s, n) {
        if (s == 0ULL) {
            if (part_heads) part_heads[0] = 0u;
            if (peer_heads_or_null != nullptr) peer_heads_or_null[0] = 0u;
            continue;
        }
        const uint32_t prev_r = sorted_rows[s - 1ULL];
        const uint32_t curr_r = sorted_rows[s];
        uint32_t diff_part = 0u;
        for (uint32_t k = 0u; k < num_part_keys; ++k) {
            if (CompareWinColPair(cols[k], prev_r, cols[k], curr_r, false, false) != 0) {
                diff_part = 1u;
                break;
            }
        }
        if (part_heads) part_heads[s] = diff_part;
        if (peer_heads_or_null != nullptr) {
            uint32_t diff_peer = diff_part;
            if (diff_peer == 0u) {
                for (uint32_t k = 0u; k < num_order_keys; ++k) {
                    const uint32_t idx = num_part_keys + k;
                    if (CompareWinColPair(cols[idx], prev_r, cols[idx], curr_r, false, false) !=
                        0) {
                        diff_peer = 1u;
                        break;
                    }
                }
            }
            peer_heads_or_null[s] = diff_peer;
        }
    }
}

__global__ void MarkPeerBoundariesGivenPartsKernel(const uint32_t *sorted_rows,
                                                   const WinDeviceCol *cols,
                                                   uint32_t num_part_keys, uint32_t num_order_keys,
                                                   uint64_t n, const uint32_t *part_heads,
                                                   uint32_t *peer_heads) {
    TQEX_WIN_GRID_STRIDE(s, n) {
        if (s == 0ULL) {
            peer_heads[0] = 0u;
            continue;
        }
        uint32_t diff_peer = (part_heads != nullptr) ? part_heads[s] : 0u;
        if (diff_peer == 0u && num_order_keys > 0u) {
            const uint32_t prev_r = sorted_rows[s - 1ULL];
            const uint32_t curr_r = sorted_rows[s];
            for (uint32_t k = 0u; k < num_order_keys; ++k) {
                const uint32_t idx = num_part_keys + k;
                if (CompareWinColPair(cols[idx], prev_r, cols[idx], curr_r, false, false) != 0) {
                    diff_peer = 1u;
                    break;
                }
            }
        }
        peer_heads[s] = diff_peer;
    }
}

__global__ void EvalRankWindowKernel(int32_t func_kind, const uint32_t *sorted_rows,
                                     const uint32_t *part_ids, const uint32_t *peer_ids,
                                     const uint32_t *part_starts, const uint32_t *peer_starts,
                                     uint64_t n, int32_t out_dtype, void *dst_data) {
    TQEX_WIN_GRID_STRIDE(s, n) {
        const uint32_t p_start = part_starts[part_ids[s]];
        uint64_t val = 0ULL;
        if (func_kind == TQEX_WIN_ROW_NUMBER) {
            val = (s - static_cast<uint64_t>(p_start)) + 1ULL;
        } else if (func_kind == TQEX_WIN_RANK) {
            val = static_cast<uint64_t>(peer_starts[peer_ids[s]] - p_start) + 1ULL;
        } else {
            val = static_cast<uint64_t>(peer_ids[s] - peer_ids[p_start]) + 1ULL;
        }
        WriteIntValue(dst_data, out_dtype, sorted_rows[s], val);
    }
}

__global__ void EvalLagLeadFixedKernel(bool is_lead, int64_t offset, uint8_t has_default,
                                       int64_t def_bits, const uint32_t *sorted_rows,
                                       const uint32_t *part_ids, const uint32_t *part_starts,
                                       WinDeviceCol val_col, uint64_t n,
                                       void *dst_data, uint8_t *out_valid_flags) {
    TQEX_WIN_GRID_STRIDE(s, n) {
        const uint32_t orig_row = sorted_rows[s];
        const uint32_t p = part_ids[s];
        const uint64_t p_start = static_cast<uint64_t>(part_starts[p]);
        const uint64_t p_end = static_cast<uint64_t>(part_starts[p + 1u]);
        const bool forward = (offset >= 0LL) ? is_lead : !is_lead;
        const uint64_t mag = (offset >= 0LL)
                                 ? static_cast<uint64_t>(offset)
                                 : ((offset == kI64Min)
                                        ? (static_cast<uint64_t>(kI64Max) + 1ULL)
                                        : static_cast<uint64_t>(-offset));
        const bool in_bounds = forward ? (mag < p_end - s) : (mag <= s - p_start);
        if (in_bounds) {
            const uint64_t target_s = forward ? (s + mag) : (s - mag);
            const uint32_t src_row = sorted_rows[target_s];
            if (WinColRowValid(val_col, src_row)) {
                CopyWinColFixedElem(val_col, dst_data, src_row, orig_row);
                out_valid_flags[orig_row] = 1u;
            } else {
                WriteZeroFixed(dst_data, val_col.dtype, orig_row);
                out_valid_flags[orig_row] = 0u;
            }
        } else if (has_default != 0u) {
            StoreDefaultFixed(dst_data, val_col.dtype, orig_row, def_bits);
            out_valid_flags[orig_row] = 1u;
        } else {
            WriteZeroFixed(dst_data, val_col.dtype, orig_row);
            out_valid_flags[orig_row] = 0u;
        }
    }
}

__global__ void EvalLagLeadVarcharIdsKernel(bool is_lead, int64_t offset,
                                            const uint32_t *sorted_rows, const uint32_t *part_ids,
                                            const uint32_t *part_starts,
                                            uint64_t n, uint32_t *out_src_row_ids,
                                            uint8_t *out_valid_flags) {
    TQEX_WIN_GRID_STRIDE(s, n) {
        const uint32_t orig_row = sorted_rows[s];
        const uint32_t p = part_ids[s];
        const uint64_t p_start = static_cast<uint64_t>(part_starts[p]);
        const uint64_t p_end = static_cast<uint64_t>(part_starts[p + 1u]);
        const bool forward = (offset >= 0LL) ? is_lead : !is_lead;
        const uint64_t mag = (offset >= 0LL)
                                 ? static_cast<uint64_t>(offset)
                                 : ((offset == kI64Min)
                                        ? (static_cast<uint64_t>(kI64Max) + 1ULL)
                                        : static_cast<uint64_t>(-offset));
        const bool in_bounds = forward ? (mag < p_end - s) : (mag <= s - p_start);
        if (in_bounds) {
            const uint64_t target_s = forward ? (s + mag) : (s - mag);
            out_src_row_ids[orig_row] = sorted_rows[target_s];
            out_valid_flags[orig_row] = 1u;
        } else {
            out_src_row_ids[orig_row] = 0u;
            out_valid_flags[orig_row] = 0u;
        }
    }
}

// The offset belongs to the current input row. Navigate in partition order,
// then map the selected position back to the original payload.
__global__ void SelectOffsetRowsKernel(bool lead, const uint32_t *rows, const uint32_t *parts,
                                       const uint32_t *starts, WinDeviceCol offsets, uint64_t n,
                                       int32_t *out, uint32_t *error) {
    TQEX_WIN_GRID_STRIDE(s, n) {
        const uint32_t row = rows[s];
        if (!WinColRowValid(offsets, row)) {
            out[row] = -2;
            continue;
        }
        const int64_t offset = ReadWindowIndex(offsets, row);
        const uint32_t part = parts[s];
        const uint32_t first = starts[part];
        const int64_t pos = static_cast<int64_t>(s - first);
        int64_t dst = 0;
        const bool ok = lead ? tqex_semantics::CheckedAddI64(pos, offset, dst)
                             : tqex_semantics::CheckedSubI64(pos, offset, dst);
        if (!ok) atomicOr(error, 1u);
        out[row] = ok && dst >= 0 && dst < static_cast<int64_t>(starts[part + 1u] - first)
                       ? static_cast<int32_t>(rows[first + static_cast<uint32_t>(dst)]) : -1;
    }
}

__global__ void EvalCountStarBoundedKernel(int32_t frame_kind,
                                           TqexTcrWindowBoundedFrameSpec bounds,
                                           const uint32_t *sorted_rows, const uint32_t *part_ids,
                                           const uint32_t *part_starts,
                                           const uint32_t *peer_ids, const uint32_t *peer_starts,
                                           uint64_t n,
                                           int32_t out_dtype, void *dst_data) {
    TQEX_WIN_GRID_STRIDE(s, n) {
        uint64_t part_lo = 0ULL;
        uint64_t lo = 0ULL;
        uint64_t hi = 0ULL;
        const bool ok = ComputeFrameBounds(frame_kind, bounds, s, part_ids, part_starts,
                                           peer_ids, peer_starts, part_lo, lo, hi);
        const uint64_t cnt = ok ? (hi - lo + 1ULL) : 0ULL;
        WriteIntValue(dst_data, out_dtype, sorted_rows[s], cnt);
    }
}

__global__ void PrepCountValidKernel(const uint32_t *sorted_rows, WinDeviceCol val_col, uint64_t n,
                                     uint64_t *out) {
    TQEX_WIN_GRID_STRIDE(s, n) {
        out[s] = WinColRowValid(val_col, sorted_rows[s]) ? 1ULL : 0ULL;
    }
}

__device__ inline uint64_t PrefixCount(uint64_t n) { return n; }
__device__ inline uint64_t PrefixCount(const I128SumState &v) { return v.count; }
__device__ inline uint64_t PrefixCount(const FloatSumState &v) { return v.cnt_valid; }
__device__ inline uint64_t PrefixCount(const IntervalPrefix &v) { return v.count; }

template <class State>
__global__ void EvalCountPrefixBoundedKernel(
    int32_t frame_kind, TqexTcrWindowBoundedFrameSpec bounds, const uint32_t *sorted_rows,
    const uint32_t *part_ids, const uint32_t *part_starts,
    const uint32_t *peer_ids, const uint32_t *peer_starts,
    const State *cnt_inc, uint64_t n, int32_t out_dtype, void *dst_data) {
    TQEX_WIN_GRID_STRIDE(s, n) {
        uint64_t part_lo = 0ULL;
        uint64_t lo = 0ULL;
        uint64_t hi = 0ULL;
        const bool ok = ComputeFrameBounds(frame_kind, bounds, s, part_ids, part_starts,
                                           peer_ids, peer_starts, part_lo, lo, hi);
        uint64_t cnt = 0ULL;
        if (ok) {
            cnt = PrefixCount(cnt_inc[hi]);
            if (lo > part_lo) cnt -= PrefixCount(cnt_inc[lo - 1ULL]);
        }
        WriteIntValue(dst_data, out_dtype, sorted_rows[s], cnt);
    }
}

__global__ void EvalFirstLastFixedKernel(bool is_last, int32_t frame_kind,
                                         TqexTcrWindowBoundedFrameSpec bounds,
                                         const uint32_t *sorted_rows, const uint32_t *part_ids,
                                         const uint32_t *part_starts,
                                         const uint32_t *peer_ids, const uint32_t *peer_starts,
                                         WinDeviceCol val_col,
                                         uint64_t n, void *dst_data, uint8_t *out_valid_flags) {
    TQEX_WIN_GRID_STRIDE(s, n) {
        const uint32_t orig_row = sorted_rows[s];
        uint64_t part_lo = 0ULL;
        uint64_t lo = 0ULL;
        uint64_t hi = 0ULL;
        const bool ok = ComputeFrameBounds(frame_kind, bounds, s, part_ids, part_starts,
                                           peer_ids, peer_starts, part_lo, lo, hi);
        if (!ok) {
            WriteZeroFixed(dst_data, val_col.dtype, orig_row);
            out_valid_flags[orig_row] = 0u;
            continue;
        }
        const uint32_t src_row = sorted_rows[is_last ? hi : lo];
        if (WinColRowValid(val_col, src_row)) {
            CopyWinColFixedElem(val_col, dst_data, src_row, orig_row);
            out_valid_flags[orig_row] = 1u;
        } else {
            WriteZeroFixed(dst_data, val_col.dtype, orig_row);
            out_valid_flags[orig_row] = 0u;
        }
    }
}

__global__ void EvalFirstLastVarcharIdsKernel(
    bool is_last, int32_t frame_kind, TqexTcrWindowBoundedFrameSpec bounds,
    const uint32_t *sorted_rows, const uint32_t *part_ids, const uint32_t *part_starts,
    const uint32_t *peer_ids, const uint32_t *peer_starts,
    uint64_t n, uint32_t *out_src_row_ids, uint8_t *out_valid_flags) {
    TQEX_WIN_GRID_STRIDE(s, n) {
        const uint32_t orig_row = sorted_rows[s];
        uint64_t part_lo = 0ULL;
        uint64_t lo = 0ULL;
        uint64_t hi = 0ULL;
        const bool ok = ComputeFrameBounds(frame_kind, bounds, s, part_ids, part_starts,
                                           peer_ids, peer_starts, part_lo, lo, hi);
        if (!ok) {
            out_src_row_ids[orig_row] = 0u;
            out_valid_flags[orig_row] = 0u;
        } else {
            out_src_row_ids[orig_row] = sorted_rows[is_last ? hi : lo];
            out_valid_flags[orig_row] = 1u;
        }
    }
}

__global__ void PrepI64RunningSumKernel(const uint32_t *sorted_rows, WinFixedColLight col,
                                        uint64_t n, int64_t *out) {
    const uint8_t fw = col.fixed_width;
    const int32_t dt = col.dtype;
    if ((fw == 0u && dt == TQEX_TCR_I32) || (fw == 4u && dt == TQEX_TCR_I32)) {
        const auto *p = static_cast<const int32_t *>(col.data);
        TQEX_WIN_GRID_STRIDE(s, n) { out[s] = static_cast<int64_t>(p[sorted_rows[s]]); }
        return;
    }
    if ((fw == 0u && dt == TQEX_TCR_I16) ||
        (fw == 2u && (dt == TQEX_TCR_I16 || dt == TQEX_TCR_I32))) {
        const auto *p = static_cast<const int16_t *>(col.data);
        TQEX_WIN_GRID_STRIDE(s, n) { out[s] = static_cast<int64_t>(p[sorted_rows[s]]); }
        return;
    }
    if ((fw == 0u && dt == TQEX_TCR_I8) ||
        (fw == 1u && (dt == TQEX_TCR_I8 || dt == TQEX_TCR_I16 || dt == TQEX_TCR_I32))) {
        const auto *p = static_cast<const int8_t *>(col.data);
        TQEX_WIN_GRID_STRIDE(s, n) { out[s] = static_cast<int64_t>(p[sorted_rows[s]]); }
        return;
    }
    if ((fw == 0u || fw == 4u) && dt == TQEX_TCR_U32) {
        const auto *p = static_cast<const uint32_t *>(col.data);
        TQEX_WIN_GRID_STRIDE(s, n) { out[s] = static_cast<int64_t>(p[sorted_rows[s]]); }
        return;
    }
    if ((fw == 0u || fw == 2u) && dt == TQEX_TCR_U16) {
        const auto *p = static_cast<const uint16_t *>(col.data);
        TQEX_WIN_GRID_STRIDE(s, n) { out[s] = static_cast<int64_t>(p[sorted_rows[s]]); }
        return;
    }
    if ((fw == 0u || fw == 1u) && dt == TQEX_TCR_U8) {
        const auto *p = static_cast<const uint8_t *>(col.data);
        TQEX_WIN_GRID_STRIDE(s, n) { out[s] = static_cast<int64_t>(p[sorted_rows[s]]); }
        return;
    }
    TQEX_WIN_GRID_STRIDE(s, n) {
        out[s] = LoadWinFixedNarrowAsI64(col, sorted_rows[s]);
    }
}

__global__ void ScatterI64RunningSumToI128Kernel(const uint32_t *sorted_rows,
                                                 const int64_t *prefix_i64, uint64_t n,
                                                 TqexTcrI128 *dst) {
    TQEX_WIN_GRID_STRIDE(s, n) {
        const int64_t v = prefix_i64[s];
        dst[sorted_rows[s]] = TqexTcrI128{static_cast<uint64_t>(v), v < 0LL ? -1LL : 0LL};
    }
}

__global__ void PrepI64ValidRunningSumKernel(const uint32_t *sorted_rows, WinFixedColLight col,
                                             uint64_t n, I64SumValidState *out) {
    TQEX_WIN_GRID_STRIDE(s, n) {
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
                                                      TqexTcrI128 *dst, uint8_t *out_valid_flags) {
    TQEX_WIN_GRID_STRIDE(s, n) {
        const uint32_t orig_row = sorted_rows[s];
        const I64SumValidState st = prefix[s];
        if (st.has_val != 0ULL) {
            dst[orig_row] = TqexTcrI128{static_cast<uint64_t>(st.sum), st.sum < 0LL ? -1LL : 0LL};
            out_valid_flags[orig_row] = 1u;
        } else {
            dst[orig_row] = TqexTcrI128{0ULL, 0LL};
            out_valid_flags[orig_row] = 0u;
        }
    }
}

__global__ void PrepI128SumKernel(const uint32_t *sorted_rows, WinDeviceCol val_col, uint64_t n,
                                  uint64_t safe_high, bool time_tz, I128SumState *out) {
    TQEX_WIN_GRID_STRIDE(s, n) {
        const uint32_t r = sorted_rows[s];
        if (WinColRowValid(val_col, r)) {
            auto value = LoadWinColAsI128(val_col, r);
            if (time_tz) {
                value.lo = static_cast<uint64_t>(tqex_temporal::NormalizeTimeTz(value.lo));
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
    if (kind == TQEX_WIN_FRAME_FULL_PARTITION) return inc[s].wraps != 0;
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
    int32_t fn, int32_t frame_kind, TqexTcrWindowBoundedFrameSpec bounds,
    const uint32_t *sorted_rows, const uint32_t *part_ids, const uint32_t *part_starts,
    const uint32_t *peer_ids, const uint32_t *peer_starts,
    const I128SumState *inc, uint64_t n, int32_t out_dtype,
    void *dst_data, uint8_t *out_valid_flags, uint32_t *status) {
    TQEX_WIN_GRID_STRIDE(s, n) {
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
                     (frame.large && frame.count > 2u && frame_kind != TQEX_WIN_FRAME_FULL_PARTITION &&
                      FrameOverflows(inc, part_lo, lo, hi + 1u, fn == TQEX_WIN_AVG)))) {
            atomicOr(status, kWindowOverflow);
            out_valid_flags[orig_row] = 0u;
            continue;
        }
        if (fn == TQEX_WIN_SUM_I128) {
            static_cast<TqexTcrI128 *>(dst_data)[orig_row] = frame.sum;
        } else if (out_dtype == TQEX_TCR_I64) {
            const int64_t ticks = tqex_temporal::AverageTicks(
                frame.sum.lo, static_cast<uint64_t>(frame.sum.hi), frame.count);
            static_cast<int64_t *>(dst_data)[orig_row] = fn == TQEX_WIN_AVG_TIME_TZ
                ? static_cast<int64_t>(tqex_temporal::EncodeTimeTzUtc(ticks)) : ticks;
        } else {
            double v = I128ToDouble(frame.sum);
            if (fn == TQEX_WIN_AVG) v /= static_cast<double>(frame.count);
            if (out_dtype == TQEX_TCR_F32) {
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
    TQEX_WIN_GRID_STRIDE(s, n) {
        const uint32_t r = sorted_rows[s];
        if (!WinColRowValid(val_col, r)) {
            out[s] = FloatSumState{0.0, 0ULL, 0u, 0u, 0u, 0u};
            continue;
        }
        const double v = LoadWinColAsDouble(val_col, r);
        if (tqex_semantics::IsNaNF64(v)) {
            out[s] = FloatSumState{0.0, 1ULL, 1u, 0u, 0u, 0u};
        } else if (IsPosInfF64(v)) {
            out[s] = FloatSumState{0.0, 1ULL, 0u, 1u, 0u, 0u};
        } else if (IsNegInfF64(v)) {
            out[s] = FloatSumState{0.0, 1ULL, 0u, 0u, 1u, 0u};
        } else {
            out[s] = FloatSumState{v, 1ULL, 0u, 0u, 0u, 0u};
        }
    }
}

__global__ void EvalFloatPrefixBoundedKernel(
    bool is_avg, int32_t frame_kind, TqexTcrWindowBoundedFrameSpec bounds,
    const uint32_t *sorted_rows, const uint32_t *part_ids, const uint32_t *part_starts,
    const uint32_t *peer_ids, const uint32_t *peer_starts,
    WinDeviceCol val_col, const FloatSumState *inc, uint64_t n,
    int32_t out_dtype, void *dst_data, uint8_t *out_valid_flags) {
    TQEX_WIN_GRID_STRIDE(s, n) {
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
            res = is_avg ? (sum / static_cast<double>(cnt_valid)) : sum;
        }
        if (out_dtype == TQEX_TCR_F32) {
            static_cast<float *>(dst_data)[orig_row] = static_cast<float>(res);
        } else {
            static_cast<double *>(dst_data)[orig_row] = res;
        }
        out_valid_flags[orig_row] = 1u;
    }
}

// --- O(1) 2-Level Block-Prefix/Suffix + Block Sparse Table RMQ Kernels ---

__global__ void PrepRmqU64Kernel(const uint32_t *sorted_rows, WinDeviceCol val_col, uint64_t n,
                                 ValidState<uint64_t> *out) {
    TQEX_WIN_GRID_STRIDE(s, n) {
        const uint32_t r = sorted_rows[s];
        out[s] = WinColRowValid(val_col, r)
                     ? ValidState<uint64_t>{EncodeWinColOrderU64(val_col, r), 1ULL}
                     : ValidState<uint64_t>{0ULL, 0ULL};
    }
}

__global__ void PrepRmqI128Kernel(const uint32_t *sorted_rows, WinDeviceCol val_col, uint64_t n,
                                  ValidState<TqexTcrI128> *out) {
    TQEX_WIN_GRID_STRIDE(s, n) {
        const uint32_t r = sorted_rows[s];
        out[s] = WinColRowValid(val_col, r)
                     ? ValidState<TqexTcrI128>{LoadWinColAsI128(val_col, r), 1ULL}
                     : ValidState<TqexTcrI128>{TqexTcrI128{0ULL, 0LL}, 0ULL};
    }
}

__global__ void PrepRmqRowsKernel(const uint32_t *sorted_rows, WinDeviceCol val_col, uint64_t n,
                                     uint32_t *out) {
    TQEX_WIN_GRID_STRIDE(s, n) {
        const uint32_t r = sorted_rows[s];
        out[s] = WinColRowValid(val_col, r) ? r : kNullRowSentinel;
    }
}

template <typename StateT, typename CombineOp>
__global__ void BuildRmqBlocksKernel(const StateT *vals, uint64_t n, uint64_t num_blocks,
                                     StateT *blk_pref, StateT *blk_suff, StateT *st_level0,
                                     CombineOp combine) {
    TQEX_WIN_GRID_STRIDE(b, num_blocks) {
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
    TQEX_WIN_GRID_STRIDE(b, count) {
        curr_lvl[b] = combine(prev_lvl[b], prev_lvl[b + half]);
    }
}

template <typename CombineOp>
__global__ void EvalMinMaxU64RmqKernel(
    int32_t frame_kind, TqexTcrWindowBoundedFrameSpec bounds, const uint32_t *sorted_rows,
    const uint32_t *part_ids, const uint32_t *part_starts,
    const uint32_t *peer_ids, const uint32_t *peer_starts,
    const ValidState<uint64_t> *vals, const ValidState<uint64_t> *blk_pref,
    const ValidState<uint64_t> *blk_suff, const ValidState<uint64_t> *st, uint64_t num_blocks,
    uint64_t n, int32_t out_dtype, void *dst_data, uint8_t *out_valid_flags, CombineOp combine) {
    TQEX_WIN_GRID_STRIDE(s, n) {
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
        const ValidState<uint64_t> best =
            QueryRmqRange(lo, hi, vals, blk_pref, blk_suff, st, num_blocks, combine);
        if (best.has_val != 0ULL) {
            DecodeOrderU64(dst_data, out_dtype, orig_row, best.val);
            out_valid_flags[orig_row] = 1u;
        } else {
            WriteZeroFixed(dst_data, out_dtype, orig_row);
            out_valid_flags[orig_row] = 0u;
        }
    }
}

template <typename CombineOp>
__global__ void EvalMinMaxI128RmqKernel(
    int32_t frame_kind, TqexTcrWindowBoundedFrameSpec bounds, const uint32_t *sorted_rows,
    const uint32_t *part_ids, const uint32_t *part_starts,
    const uint32_t *peer_ids, const uint32_t *peer_starts,
    const ValidState<TqexTcrI128> *vals, const ValidState<TqexTcrI128> *blk_pref,
    const ValidState<TqexTcrI128> *blk_suff, const ValidState<TqexTcrI128> *st, uint64_t num_blocks,
    uint64_t n, void *dst_data, uint8_t *out_valid_flags, CombineOp combine) {
    TQEX_WIN_GRID_STRIDE(s, n) {
        const uint32_t orig_row = sorted_rows[s];
        uint64_t part_lo = 0ULL;
        uint64_t lo = 0ULL;
        uint64_t hi = 0ULL;
        const bool ok = ComputeFrameBounds(frame_kind, bounds, s, part_ids, part_starts,
                                           peer_ids, peer_starts, part_lo, lo, hi);
        if (!ok) {
            static_cast<TqexTcrI128 *>(dst_data)[orig_row] = TqexTcrI128{0ULL, 0LL};
            out_valid_flags[orig_row] = 0u;
            continue;
        }
        const ValidState<TqexTcrI128> best =
            QueryRmqRange(lo, hi, vals, blk_pref, blk_suff, st, num_blocks, combine);
        if (best.has_val != 0ULL) {
            static_cast<TqexTcrI128 *>(dst_data)[orig_row] = best.val;
            out_valid_flags[orig_row] = 1u;
        } else {
            static_cast<TqexTcrI128 *>(dst_data)[orig_row] = TqexTcrI128{0ULL, 0LL};
            out_valid_flags[orig_row] = 0u;
        }
    }
}

__global__ void EvalMinMaxRowsRmqKernel(
    int32_t frame_kind, TqexTcrWindowBoundedFrameSpec bounds, const uint32_t *sorted_rows,
    const uint32_t *part_ids, const uint32_t *part_starts,
    const uint32_t *peer_ids, const uint32_t *peer_starts,
    const uint32_t *vals, const uint32_t *blk_pref, const uint32_t *blk_suff, const uint32_t *st,
    uint64_t num_blocks, uint64_t n, uint32_t *out_src_row_ids, uint8_t *out_valid_flags,
    RowExtremumOp combine, bool return_rows) {
    TQEX_WIN_GRID_STRIDE(s, n) {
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
        const uint32_t best = return_rows && frame_kind != TQEX_WIN_FRAME_FULL_PARTITION
            ? SelectFrameExtremum(part_lo, lo, hi + 1u, vals, blk_pref, blk_suff, st, num_blocks, combine)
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
__global__ void EvalMinMaxSmallFixedKernel(
    bool is_max, TqexTcrWindowBoundedFrameSpec bounds, const uint32_t *sorted_rows,
    const uint32_t *part_ids, const uint32_t *part_starts,
    WinDeviceCol val_col, uint64_t n, void *dst_data, uint8_t *out_valid_flags) {
    TQEX_WIN_GRID_STRIDE(s, n) {
        const uint32_t orig_row = sorted_rows[s];
        uint64_t part_lo = 0ULL;
        uint64_t lo = 0ULL;
        uint64_t hi = 0ULL;
        const bool ok = ComputeFrameBounds(TQEX_WIN_FRAME_ROWS_BOUNDED, bounds, s, part_ids,
                                           part_starts, nullptr, nullptr,
                                           part_lo, lo, hi);
        if (!ok) {
            WriteZeroFixed(dst_data, val_col.dtype, orig_row);
            out_valid_flags[orig_row] = 0u;
            continue;
        }
        if (val_col.dtype == TQEX_TCR_I128) {
            bool has_best = false;
            TqexTcrI128 best{0ULL, 0LL};
            for (uint64_t i = lo; i <= hi; ++i) {
                const uint32_t r = sorted_rows[i];
                if (!WinColRowValid(val_col, r)) continue;
                const TqexTcrI128 v = LoadWinColAsI128(val_col, r);
                if (!has_best ||
                    (is_max ? (CompareI128Vals(v, best) > 0) : (CompareI128Vals(v, best) < 0))) {
                    best = v;
                    has_best = true;
                }
            }
            if (has_best) {
                static_cast<TqexTcrI128 *>(dst_data)[orig_row] = best;
                out_valid_flags[orig_row] = 1u;
            } else {
                static_cast<TqexTcrI128 *>(dst_data)[orig_row] = TqexTcrI128{0ULL, 0LL};
                out_valid_flags[orig_row] = 0u;
            }
        } else {
            bool has_best = false;
            uint64_t best = 0ULL;
            for (uint64_t i = lo; i <= hi; ++i) {
                const uint32_t r = sorted_rows[i];
                if (!WinColRowValid(val_col, r)) continue;
                const uint64_t k = EncodeWinColOrderU64(val_col, r);
                if (!has_best || (is_max ? (k > best) : (k < best))) {
                    best = k;
                    has_best = true;
                }
            }
            if (has_best) {
                DecodeOrderU64(dst_data, val_col.dtype, orig_row, best);
                out_valid_flags[orig_row] = 1u;
            } else {
                WriteZeroFixed(dst_data, val_col.dtype, orig_row);
                out_valid_flags[orig_row] = 0u;
            }
        }
    }
}

__global__ void EvalMinMaxSmallRowsKernel(
    TqexTcrWindowBoundedFrameSpec bounds, const uint32_t *sorted_rows, const uint32_t *part_ids,
    const uint32_t *part_starts, uint64_t n, uint32_t *out_src_row_ids,
    uint8_t *out_valid_flags, RowExtremumOp combine) {
    TQEX_WIN_GRID_STRIDE(s, n) {
        const uint32_t orig_row = sorted_rows[s];
        uint64_t part_lo = 0ULL;
        uint64_t lo = 0ULL;
        uint64_t hi = 0ULL;
        const bool ok = ComputeFrameBounds(TQEX_WIN_FRAME_ROWS_BOUNDED, bounds, s, part_ids,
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

__global__ void MeasureVarcharGatherKernel(WinDeviceCol val_col, const uint32_t *src_row_ids,
                                           uint8_t *valid_flags, uint64_t n, uint32_t *out_lens,
                                           uint32_t *dst_lengths_or_null,
                                           unsigned long long *d_total_bytes) {
    TQEX_WIN_GRID_STRIDE(r, n) {
        uint32_t len = 0u;
        if (valid_flags[r] != 0u) {
            const uint32_t src_r = src_row_ids[r];
            const uint64_t *sym = nullptr;
            const uint8_t *slen = nullptr;
            const VarcharNativeRowSpan sp = ReadVarcharWinRowDev(val_col, src_r, sym, slen);
            if (sp.is_null != 0u) {
                valid_flags[r] = 0u;
            } else {
                len = tqex_gpu_store_internal::VNativeRowDecodedLenDev(sp, slen);
            }
        }
        out_lens[r] = len;
        if (dst_lengths_or_null != nullptr) dst_lengths_or_null[r] = len;
        if (len > 0u) atomicAdd(d_total_bytes, static_cast<unsigned long long>(len));
    }
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        out_lens[n] = 0u;
    }
}

__global__ void CopyVarcharGatherKernel(WinDeviceCol val_col, const uint32_t *src_row_ids,
                                        const uint8_t *valid_flags, const uint32_t *lens,
                                        const uint32_t *dst_offsets, uint64_t n,
                                        uint8_t *dst_data) {
    TQEX_WIN_GRID_STRIDE(r, n) {
        if (valid_flags[r] == 0u || lens[r] == 0u) continue;
        const uint32_t src_r = src_row_ids[r];
        const uint32_t dst_off = dst_offsets[r];
        const uint64_t *sym = nullptr;
        const uint8_t *slen = nullptr;
        const VarcharNativeRowSpan sp = ReadVarcharWinRowDev(val_col, src_r, sym, slen);
        (void)tqex_gpu_store_internal::VNativeRowCopyBytesDev(sp, sym, slen, dst_data, dst_off);
    }
}

// --- Fused QUALIFY Top-K Kernels ---

__device__ __forceinline__ uint64_t QualifyRank(int32_t fn, uint64_t s,
                                                  const uint32_t *parts, const uint32_t *peers,
                                                  const uint32_t *starts, const uint32_t *peer_starts) {
    const uint32_t first = starts[parts[s]];
    if (fn == TQEX_WIN_ROW_NUMBER) return s - first + 1ULL;
    if (fn == TQEX_WIN_RANK) return peer_starts[peers[s]] - first + 1ULL;
    return peers[s] - peers[first] + 1ULL;
}

__global__ void EvalQualifyRankFlagsKernel(int32_t fn, uint64_t limit, const uint32_t *parts,
                                           const uint32_t *peers, const uint32_t *starts,
                                           const uint32_t *peer_starts, uint64_t n,
                                           uint8_t *keep, uint32_t *positions) {
    TQEX_WIN_GRID_STRIDE(s, n) {
        keep[s] = QualifyRank(fn, s, parts, peers, starts, peer_starts) <= limit;
        if (positions) positions[s] = static_cast<uint32_t>(s);
    }
}

// DeviceSelect returns sorted positions when the caller also wants the rank.
// Only survivors need an output rank. The position slot becomes the original ID.
__global__ void EmitQualifySelectedKernel(int32_t fn, const uint32_t *sorted_rows,
                                          const uint32_t *parts, const uint32_t *peers,
                                          const uint32_t *starts, const uint32_t *peer_starts,
                                          uint64_t count, uint32_t *rows, int32_t dtype, void *ranks) {
    TQEX_WIN_GRID_STRIDE(i, count) {
        const uint32_t s = rows[i];
        rows[i] = sorted_rows[s];
        WriteIntValue(ranks, dtype, i, QualifyRank(fn, s, parts, peers, starts, peer_starts));
    }
}

__global__ void FillOneBasedSeqKernel(void *dst_data, int32_t dtype, uint64_t count) {
    TQEX_WIN_GRID_STRIDE(i, count) { WriteIntValue(dst_data, dtype, i, i + 1ULL); }
}

__global__ void FillConstRankKernel(void *dst_data, int32_t dtype, uint64_t count, uint64_t val) {
    TQEX_WIN_GRID_STRIDE(i, count) { WriteIntValue(dst_data, dtype, i, val); }
}

// ---------------------------------------------------------------------------
// Host Helpers & Validation
// ---------------------------------------------------------------------------

namespace {

inline size_t AlignUp(size_t n, size_t align = kScratchAlign) {
    return (n + align - 1u) & ~(align - 1u);
}

inline bool MulOverflow(size_t a, size_t b, size_t *out) {
    if (a != 0u && b > (std::numeric_limits<size_t>::max() / a)) return true;
    *out = a * b;
    return false;
}

inline bool AddRegion(size_t &total, size_t count, size_t elem_size) {
    size_t raw = 0u;
    if (MulOverflow(count, elem_size, &raw)) return false;
    const size_t min_raw = (raw == 0u) ? kScratchAlign : raw;
    if (min_raw > std::numeric_limits<size_t>::max() - kScratchAlign) return false;
    const size_t aligned = AlignUp(min_raw);
    if (aligned > std::numeric_limits<size_t>::max() - total) return false;
    total += aligned;
    return true;
}

inline bool HipFail(hipError_t err) {
    if (err == hipSuccess) return false;
    (void)hipGetLastError();
    return true;
}

inline uint32_t GridBlocksFor(uint64_t items) {
    if (items == 0ULL) return 0u;
    const uint64_t blocks = (items + kBlockThreads - 1ULL) / kBlockThreads;
    return static_cast<uint32_t>(blocks > kMaxGridBlocks ? kMaxGridBlocks : blocks);
}

inline uint64_t NumBitmaskWords(uint64_t rows) { return (rows + 63ULL) >> 6u; }

inline tqex_arena_pool::ExecLane LaneForBytes(size_t need) {
    return (need <= tqex_arena_pool::kFastSlotMaxResidentBytes)
               ? tqex_arena_pool::ExecLane::FAST
               : tqex_arena_pool::ExecLane::HEAVY;
}

inline int32_t ValidateDevice(int32_t device_id) {
    int count = 0;
    if (HipFail(hipGetDeviceCount(&count)) || count <= 0) return TQEX_TCR_RA_ERR_INVALID_ARG;
    if (device_id < 0 || device_id >= count) return TQEX_TCR_RA_ERR_INVALID_ARG;
    return HipFail(hipSetDevice(device_id)) ? TQEX_TCR_RA_ERR_INVALID_ARG : TQEX_TCR_RA_OK;
}

struct DefaultStreamFence {
    hipEvent_t ev = nullptr;
    bool Wait(hipStream_t stream) {
        if (HipFail(hipEventCreateWithFlags(&ev, hipEventDisableTiming))) return false;
        return !HipFail(hipEventRecord(ev, nullptr)) &&
               !HipFail(hipStreamWaitEvent(stream, ev, 0u));
    }
    ~DefaultStreamFence() {
        if (ev != nullptr) (void)hipEventDestroy(ev);
    }
};

struct BumpAlloc {
    uint8_t *base = nullptr;
    size_t cap = 0u;
    size_t off = 0u;
    BumpAlloc(uint8_t *p, size_t c) : base(p), cap(c), off(0u) {}
    void *AllocBytes(size_t bytes) {
        const size_t aligned = AlignUp(bytes == 0u ? kScratchAlign : bytes);
        if (off > cap || aligned > cap - off) return nullptr;
        void *out = base + off;
        off += aligned;
        return out;
    }
    template <typename T>
    T *Alloc(size_t count) {
        size_t bytes = 0u;
        return MulOverflow(count, sizeof(T), &bytes) ? nullptr
                                                     : static_cast<T *>(AllocBytes(bytes));
    }
};

inline bool IsValidDType(int32_t dt) {
    return dt >= static_cast<int32_t>(TQEX_TCR_I8) && dt <= static_cast<int32_t>(TQEX_TCR_I128);
}

inline bool IsIntOutDType(int32_t dt) {
    return dt == TQEX_TCR_I64 || dt == TQEX_TCR_U64 || dt == TQEX_TCR_I32 || dt == TQEX_TCR_U32;
}

inline bool IsNumericDType(int32_t dt) {
    return (dt >= TQEX_TCR_I8 && dt <= TQEX_TCR_F64) || dt == TQEX_TCR_I128;
}

inline bool IsIntLikeDType(int32_t dt) {
    return (dt >= TQEX_TCR_I8 && dt <= TQEX_TCR_U64) || dt == TQEX_TCR_BOOL || dt == TQEX_TCR_I128;
}

inline int32_t ResolveWinCol(const TqexTcrColumnView &v, uint64_t expected_rows, int32_t device_id,
                             std::vector<std::shared_ptr<void>> &pins, WinDeviceCol &out) {
    out = WinDeviceCol{};
    if (!IsValidDType(v.dtype) || v.row_count != expected_rows) return TQEX_TCR_RA_ERR_INVALID_ARG;
    out.dtype = v.dtype;

    if (v.storage_kind == TQEX_TCR_STORAGE_FLAT) {
        if (expected_rows > 0ULL) {
            if (v.dtype == TQEX_TCR_VARCHAR) {
                if (!v.offsets || (v.byte_count > 0ULL && !v.data)) {
                    return TQEX_TCR_RA_ERR_INVALID_ARG;
                }
            } else if (!v.data) {
                return TQEX_TCR_RA_ERR_INVALID_ARG;
            }
        }
        out.data = v.data;
        out.offsets = v.offsets;
        out.lengths = v.lengths;
        out.valid_bits = v.valid_bits;
        out.byte_count = v.byte_count;
        return TQEX_TCR_RA_OK;
    }

    if (v.storage_kind == TQEX_TCR_STORAGE_FIXED_COMP_REF) {
        if (v.indexed_row_ids != nullptr || v.dtype == TQEX_TCR_VARCHAR || v.dtype == TQEX_TCR_I128) {
            return TQEX_TCR_RA_ERR_UNSUPPORTED_OP;
        }
        if (expected_rows == 0ULL) return TQEX_TCR_RA_OK;
        if (device_id != 0) return TQEX_TCR_RA_ERR_UNSUPPORTED_OP;
        const uint64_t ref_rows = (v.ref_table_rows != 0ULL) ? v.ref_table_rows : expected_rows;
        tqex_gpu_store::ColKey ck{v.ref_table_hash, ref_rows, v.ref_col_idx, 0u};
        auto entry = tqex_gpu_store_internal::Store().Find(ck);
        if (!entry) return TQEX_TCR_RA_ERR_INVALID_ARG;
        auto ff = tqex_gpu_store_internal::ResolveFixedColView(ck, entry, nullptr);
        if (!ff || !ff->d_data || ff->rows < expected_rows) return TQEX_TCR_RA_ERR_INVALID_ARG;
        if (ff->width != 1u && ff->width != 2u && ff->width != 4u && ff->width != 8u) {
            return TQEX_TCR_RA_ERR_UNSUPPORTED_OP;
        }
        if ((v.dtype == TQEX_TCR_F32 && ff->width != 4u) ||
            (v.dtype == TQEX_TCR_F64 && ff->width != 8u)) {
            return TQEX_TCR_RA_ERR_UNSUPPORTED_OP;
        }
        pins.push_back(std::move(entry));
        pins.push_back(ff);
        out.data = ff->d_data;
        out.valid_u8 = (ff->has_null && ff->d_valid != nullptr) ? ff->d_valid : nullptr;
        out.fixed_width = ff->width;
        out.valid_is_u8 = (out.valid_u8 != nullptr) ? 1u : 0u;
        return TQEX_TCR_RA_OK;
    }

    if (v.storage_kind == TQEX_TCR_STORAGE_VARCHAR_NATIVE_REF ||
        v.storage_kind == TQEX_TCR_STORAGE_VARCHAR_DICT_REF) {
        if (v.dtype != TQEX_TCR_VARCHAR) return TQEX_TCR_RA_ERR_UNSUPPORTED_OP;
        if (expected_rows == 0ULL) return TQEX_TCR_RA_OK;
        if (device_id != 0) return TQEX_TCR_RA_ERR_UNSUPPORTED_OP;
        const uint64_t ref_rows = (v.ref_table_rows != 0ULL) ? v.ref_table_rows : expected_rows;
        tqex_gpu_store::ColKey ck{v.ref_table_hash, ref_rows, v.ref_col_idx, 0u};
        auto entry = tqex_gpu_store_internal::Store().Find(ck);
        if (!entry) return TQEX_TCR_RA_ERR_INVALID_ARG;
        const auto flex = tqex_gpu_store_internal::MakeFlexStrColDev(entry.get(), &v);
        if (flex.kind != 1 && flex.kind != 2) return TQEX_TCR_RA_ERR_UNSUPPORTED_OP;
        if (flex.kind == 1 &&
            (!entry->vnative || (v.indexed_row_ids == nullptr && entry->vnative->total_rows < expected_rows))) {
            return TQEX_TCR_RA_ERR_INVALID_ARG;
        }
        if (flex.kind == 2 &&
            (!entry->vdict || (v.indexed_row_ids == nullptr && entry->vdict->total_rows < expected_rows))) {
            return TQEX_TCR_RA_ERR_INVALID_ARG;
        }
        pins.push_back(std::move(entry));
        out.is_flex_str = 1u;
        out.flex_str = flex;
        return TQEX_TCR_RA_OK;
    }

    return TQEX_TCR_RA_ERR_UNSUPPORTED_OP;
}

template <typename T>
inline int32_t CopyScalarToHostSync(hipStream_t stream, const T *d_src, void *h_scratch, T &out) {
    auto *h_dst = reinterpret_cast<T *>(h_scratch);
    if (HipFail(hipMemcpyAsync(h_dst, d_src, sizeof(T), hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
    }
    out = *h_dst;
    return TQEX_TCR_RA_OK;
}

// Returns true iff frame_kind is ROWS_BOUNDED with static max window span <= 16 rows.
inline bool IsSmallStaticBoundedWindow(int32_t frame_kind,
                                       const TqexTcrWindowBoundedFrameSpec &b) {
    if (frame_kind != TQEX_WIN_FRAME_ROWS_BOUNDED) return false;
    auto is_rel = [](int32_t k) {
        return k == TQEX_WIN_BOUND_PRECEDING || k == TQEX_WIN_BOUND_CURRENT_ROW ||
               k == TQEX_WIN_BOUND_FOLLOWING;
    };
    if (!is_rel(b.start_kind) || !is_rel(b.end_kind)) return false;
    if (b.start_offset > 1000000LL || b.end_offset > 1000000LL) return false;
    const int64_t s_rel = (b.start_kind == TQEX_WIN_BOUND_PRECEDING)
                              ? -b.start_offset
                              : ((b.start_kind == TQEX_WIN_BOUND_FOLLOWING) ? b.start_offset : 0LL);
    const int64_t e_rel = (b.end_kind == TQEX_WIN_BOUND_PRECEDING)
                              ? -b.end_offset
                              : ((b.end_kind == TQEX_WIN_BOUND_FOLLOWING) ? b.end_offset : 0LL);
    return (e_rel - s_rel) <= 15LL;
}

inline uint32_t ComputeRmqLevels(uint64_t num_blocks) {
    uint32_t levels = 1u;
    while ((1ULL << levels) <= num_blocks) {
        ++levels;
    }
    return levels;
}

template <typename StateT, typename CombineOp>
inline int32_t BuildRmqTable(const StateT *d_vals, uint64_t n, uint64_t num_blocks,
                             uint32_t num_levels, StateT *d_blk_pref, StateT *d_blk_suff,
                             StateT *d_st, CombineOp combine, hipStream_t stream) {
    BuildRmqBlocksKernel<StateT, CombineOp><<<GridBlocksFor(num_blocks), kBlockThreads, 0,
                                              stream>>>(
        d_vals, n, num_blocks, d_blk_pref, d_blk_suff, d_st, combine);
    if (HipFail(hipGetLastError())) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
    for (uint32_t k = 1u; k < num_levels; ++k) {
        const uint64_t half = 1ULL << (k - 1u);
        const uint64_t span = 1ULL << k;
        const uint64_t count = num_blocks - span + 1ULL;
        const StateT *prev_lvl = d_st + static_cast<uint64_t>(k - 1u) * num_blocks;
        StateT *curr_lvl = d_st + static_cast<uint64_t>(k) * num_blocks;
        BuildRmqSparseLevelKernel<StateT, CombineOp><<<GridBlocksFor(count), kBlockThreads, 0,
                                                       stream>>>(
            prev_lvl, curr_lvl, half, count, combine);
        if (HipFail(hipGetLastError())) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
    }
    return TQEX_TCR_RA_OK;
}

// 2-pass flat VARCHAR gather from selected source row IDs indexed by original row [0..n-1].
inline int32_t GatherVarcharToDstOut(const WinDeviceCol &val_col, const uint32_t *d_src_row_ids,
                                     uint8_t *d_out_valid_flags, uint64_t n, uint32_t *d_vlen,
                                     VarcharGatherMeta *d_vmeta, void *d_temp, size_t temp_alloc,
                                     void *h_scalar, TqexTcrColumnView *dst_out,
                                     hipStream_t stream) {
    if (HipFail(hipMemsetAsync(d_vmeta, 0, sizeof(VarcharGatherMeta), stream))) {
        return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
    }
    const uint32_t grid = GridBlocksFor(n);
    MeasureVarcharGatherKernel<<<grid, kBlockThreads, 0, stream>>>(
        val_col, d_src_row_ids, d_out_valid_flags, n, d_vlen, dst_out->lengths,
        &d_vmeta->total_bytes);
    if (HipFail(hipGetLastError())) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;

    PackFlagsToBitmaskKernel<<<GridBlocksFor(NumBitmaskWords(n)), kBlockThreads, 0, stream>>>(
        d_out_valid_flags, n, dst_out->valid_bits, &d_vmeta->any_null);
    if (HipFail(hipGetLastError())) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;

    const size_t scan_count = static_cast<size_t>(n) + 1u;
    size_t exec_temp = temp_alloc;
    if (HipFail(tqex_tcr_prim::ExclusiveSum(d_temp, exec_temp, d_vlen, dst_out->offsets, scan_count,
                                            stream))) {
        return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
    }

    VarcharGatherMeta h_meta{};
    const int32_t crc = CopyScalarToHostSync(stream, d_vmeta, h_scalar, h_meta);
    if (crc != TQEX_TCR_RA_OK) return crc;

    const uint64_t total_bytes = static_cast<uint64_t>(h_meta.total_bytes);
    const uint8_t has_nulls = (h_meta.any_null != 0u) ? 1u : 0u;
    if (total_bytes > kMaxU32) {
        dst_out->row_count = n;
        dst_out->byte_count = total_bytes;
        dst_out->has_nulls = has_nulls;
        return TQEX_TCR_RA_ERR_BUFFER_TOO_SMALL;
    }
    if (total_bytes > dst_out->byte_count || (total_bytes > 0ULL && dst_out->data == nullptr)) {
        dst_out->row_count = n;
        dst_out->byte_count = total_bytes;
        dst_out->has_nulls = has_nulls;
        return TQEX_TCR_RA_ERR_BUFFER_TOO_SMALL;
    }
    if (total_bytes > 0ULL) {
        CopyVarcharGatherKernel<<<grid, kBlockThreads, 0, stream>>>(
            val_col, d_src_row_ids, d_out_valid_flags, d_vlen, dst_out->offsets, n,
            static_cast<uint8_t *>(dst_out->data));
        if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) {
            return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
        }
    }
    dst_out->row_count = n;
    dst_out->byte_count = total_bytes;
    dst_out->has_nulls = has_nulls;
    return TQEX_TCR_RA_OK;
}

inline int32_t MapSortV2StatusToRa(int32_t rc) {
    switch (rc) {
    case TQEX_SORT_OK:                         return TQEX_TCR_RA_OK;
    case TQEX_SORT_ERR_INVALID_ARG:            return TQEX_TCR_RA_ERR_INVALID_ARG;
    case TQEX_SORT_ERR_UNSUPPORTED:            return TQEX_TCR_RA_ERR_UNSUPPORTED_OP;
    case TQEX_SORT_ERR_NON_BINARY_COLLATION:   return TQEX_TCR_RA_ERR_NON_BINARY_COLLATION;
    case TQEX_SORT_ERR_DEVICE_ALLOC:           return TQEX_TCR_RA_ERR_DEVICE_ALLOC;
    case TQEX_SORT_ERR_BUFFER_TOO_SMALL:       return TQEX_TCR_RA_ERR_BUFFER_TOO_SMALL;
    default:                                   return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
    }
}

// Sorts ONLY partition + order key row IDs via fast radix-accelerated sort_v2 when applicable.
// MUST be called with ZERO ExecSlotLease held (lock-order invariant).
inline int32_t TryPreSortViaSortV2(const TqexTcrTableDesc *input_table,
                                   const TqexTcrWindowSpec *spec, uint64_t n, int32_t device_id,
                                   ScopedDeviceRaw &d_presorted_out, bool &used_sort_v2) {
    used_sort_v2 = false;
    const uint32_t total_keys = spec->num_partition_keys + spec->num_order_keys;
    if (total_keys == 0u || total_keys > TQEX_SORT_V2_MAX_KEYS || n < kSortV2MinRows) {
        return TQEX_TCR_RA_OK;
    }
    TqexSortKeySpec ks[TQEX_SORT_V2_MAX_KEYS]{};
    for (uint32_t k = 0u; k < spec->num_partition_keys; ++k) {
        ks[k].col_idx = spec->partition_col_idxs[k];
        ks[k].order_flags = 0u; // ASC | NULLS_FIRST (groups NULL==NULL contiguously)
    }
    for (uint32_t k = 0u; k < spec->num_order_keys; ++k) {
        ks[spec->num_partition_keys + k].col_idx = spec->order_col_idxs[k];
        ks[spec->num_partition_keys + k].order_flags = spec->order_flags[k];
    }
    TqexSortPlanDesc plan{};
    plan.num_keys = total_keys;
    plan.stable_tiebreak = 1u;
    plan.has_limit = 0u;
    plan.keys = ks;

    if (!d_presorted_out.Alloc(static_cast<size_t>(n) * sizeof(uint32_t), device_id)) {
        return TQEX_TCR_RA_ERR_DEVICE_ALLOC;
    }
    uint64_t sorted_cnt = 0ULL;
    const int32_t src = tqex_sort_v2_multi_key_v1(
        input_table, &plan, static_cast<uint32_t *>(d_presorted_out.ptr), &sorted_cnt, device_id);
    if (src == TQEX_SORT_OK && sorted_cnt == n) {
        used_sort_v2 = true;
        return TQEX_TCR_RA_OK;
    }
    d_presorted_out.Reset();
    if (src == TQEX_SORT_OK) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
    if (src == TQEX_SORT_ERR_UNSUPPORTED) return TQEX_TCR_RA_OK; // fall back to MergeSortPairs
    return MapSortV2StatusToRa(src);
}

} // namespace
} // namespace tqex_tcr_win_ext

#include "tcr/tcr_window_order.hpp"
#include "tcr/tcr_window_positions.hpp"

namespace tqex_tcr_win_ext {

int32_t EvalRunningSumI64Window(const WindowOrder &order, const WinDeviceCol &value, uint64_t n,
                                int64_t *prefix, void *temp, size_t capacity,
                                TqexTcrColumnView &dst) {
    const uint32_t grid = GridBlocksFor(n);
    const auto stream = order.lease.stream();
    const WinFixedColLight light = MakeWinFixedColLight(value);
    PrepI64RunningSumKernel<<<grid, kBlockThreads, 0, stream>>>(order.rows, light, n, prefix);
    if (HipFail(hipGetLastError()) ||
        HipFail(tqex_tcr_prim::InclusiveScanByKey(temp, capacity, order.parts, prefix, prefix,
                                                  PlusI64Op{}, static_cast<size_t>(n), stream))) {
        return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
    }
    ScatterI64RunningSumToI128Kernel<<<grid, kBlockThreads, 0, stream>>>(
        order.rows, prefix, n, static_cast<TqexTcrI128 *>(dst.data));
    return HipFail(hipGetLastError()) ? TQEX_TCR_RA_ERR_KERNEL_LAUNCH : TQEX_TCR_RA_OK;
}

int32_t EvalRunningSumI64ValidWindow(const WindowOrder &order, const WinDeviceCol &value,
                                     uint64_t n, I64SumValidState *prefix, void *temp,
                                     size_t capacity, TqexTcrColumnView &dst, uint8_t *valid) {
    const uint32_t grid = GridBlocksFor(n);
    const auto stream = order.lease.stream();
    const WinFixedColLight light = MakeWinFixedColLight(value);
    PrepI64ValidRunningSumKernel<<<grid, kBlockThreads, 0, stream>>>(order.rows, light, n, prefix);
    if (HipFail(hipGetLastError()) ||
        HipFail(tqex_tcr_prim::InclusiveScanByKey(temp, capacity, order.parts, prefix, prefix,
                                                  PlusI64SumValidOp{}, static_cast<size_t>(n),
                                                  stream))) {
        return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
    }
    ScatterI64ValidRunningSumToI128Kernel<<<grid, kBlockThreads, 0, stream>>>(
        order.rows, prefix, n, static_cast<TqexTcrI128 *>(dst.data), valid);
    return HipFail(hipGetLastError()) ? TQEX_TCR_RA_ERR_KERNEL_LAUNCH : TQEX_TCR_RA_OK;
}

int32_t EvalIntegralWindow(const WindowOrder &order, const TqexTcrWindowSpec &spec,
                          TqexTcrWindowBoundedFrameSpec bounds, const WinDeviceCol &value,
                          uint64_t n, I128SumState *prefix, void *temp, size_t capacity,
                          TqexTcrColumnView &dst, uint8_t *valid, uint32_t *status,
                          bool reuse_prefix) {
    const uint32_t grid = GridBlocksFor(n);
    const auto stream = order.lease.stream();
    if (HipFail(hipMemsetAsync(status, 0, sizeof(*status), stream)))
        return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
    if (!reuse_prefix) {
        PrepI128SumKernel<<<grid, kBlockThreads, 0, stream>>>(
            order.rows, value, n, static_cast<uint64_t>(INT64_MAX) / n,
            spec.func_kind == TQEX_WIN_AVG_TIME_TZ, prefix);
        if (HipFail(hipGetLastError()) ||
            HipFail(tqex_tcr_prim::InclusiveScanByKey(temp, capacity, order.parts, prefix, prefix,
                                                      PlusI128SumOp{}, static_cast<size_t>(n), stream)))
            return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
    }
    auto launch = [&](auto wide) {
        EvalI128PrefixBoundedKernel<decltype(wide)::value><<<grid, kBlockThreads, 0, stream>>>(
            spec.func_kind, spec.frame_kind, bounds, order.rows, order.parts, order.part_starts,
            order.peers, order.peer_starts, prefix, n, dst.dtype, dst.data, valid, status);
    };
    if (value.dtype == TQEX_TCR_I128) launch(std::true_type{});
    else launch(std::false_type{});
    return HipFail(hipGetLastError()) ? TQEX_TCR_RA_ERR_KERNEL_LAUNCH : TQEX_TCR_RA_OK;
}

} // namespace tqex_tcr_win_ext

// ============================================================================
// Pure-C ABI Exports
// ============================================================================

#include "tcr/tcr_window_hash_fast.hpp"
#include "tcr/tcr_window_frames.hpp"

extern "C" int32_t tqex_tcr_window_qualify_topk_v1(
    const TqexTcrTableDesc *input_table, const TqexTcrWindowSpec *spec, int64_t qualify_k,
    uint8_t strict_lt, uint32_t *d_out_row_ids, uint64_t *h_out_count,
    TqexTcrColumnView *out_rank_col_or_null, int32_t device_id) {
    using namespace tqex_tcr_win_ext;
    if (!input_table || !spec || !h_out_count) return TQEX_TCR_RA_ERR_INVALID_ARG;

    // 1. Mandatory fail-closed checks FIRST.
    if (spec->collation_is_non_binary != 0u) return TQEX_TCR_RA_ERR_NON_BINARY_COLLATION;
    if (spec->has_exclude_clause != 0u || spec->ignore_nulls != 0u ||
        spec->has_filter_clause != 0u || spec->frame_kind == TQEX_WIN_FRAME_UNSUPPORTED ||
        spec->frame_kind < TQEX_WIN_FRAME_FULL_PARTITION ||
        spec->frame_kind > TQEX_WIN_FRAME_ROWS_BOUNDED) {
        return TQEX_TCR_RA_ERR_UNSUPPORTED_FRAME;
    }

    const int32_t fn = spec->func_kind;
    if (fn != TQEX_WIN_ROW_NUMBER && fn != TQEX_WIN_RANK && fn != TQEX_WIN_DENSE_RANK) {
        return TQEX_TCR_RA_ERR_UNSUPPORTED_OP;
    }
    if (spec->num_partition_keys > TQEX_TCR_RA_MAX_KEYS ||
        spec->num_order_keys > TQEX_TCR_RA_MAX_KEYS) {
        return TQEX_TCR_RA_ERR_INVALID_ARG;
    }
    if (input_table->num_cols > 0u && !input_table->cols) return TQEX_TCR_RA_ERR_INVALID_ARG;
    if (out_rank_col_or_null != nullptr) {
        if (out_rank_col_or_null->storage_kind != TQEX_TCR_STORAGE_FLAT) {
            return TQEX_TCR_RA_ERR_INVALID_ARG;
        }
        if (!IsIntOutDType(out_rank_col_or_null->dtype)) return TQEX_TCR_RA_ERR_UNSUPPORTED_OP;
    }

    const int32_t dev_rc = ValidateDevice(device_id);
    if (dev_rc != TQEX_TCR_RA_OK) return dev_rc;

    const uint64_t n = input_table->row_count;
    const uint32_t total_keys = spec->num_partition_keys + spec->num_order_keys;
    std::vector<std::shared_ptr<void>> pins;
    WinDeviceCol h_key_cols[kMaxWindowSortKeys]{};

    for (uint32_t k = 0u; k < spec->num_partition_keys; ++k) {
        const uint32_t ci = spec->partition_col_idxs[k];
        if (ci >= input_table->num_cols) return TQEX_TCR_RA_ERR_INVALID_ARG;
        const int32_t vrc = ResolveWinCol(input_table->cols[ci], n, device_id, pins, h_key_cols[k]);
        if (vrc != TQEX_TCR_RA_OK) return vrc;
    }
    for (uint32_t k = 0u; k < spec->num_order_keys; ++k) {
        const uint32_t ci = spec->order_col_idxs[k];
        if (ci >= input_table->num_cols || (spec->order_flags[k] & ~kValidOrderMask) != 0u) {
            return TQEX_TCR_RA_ERR_INVALID_ARG;
        }
        const int32_t vrc = ResolveWinCol(input_table->cols[ci], n, device_id, pins,
                                          h_key_cols[spec->num_partition_keys + k]);
        if (vrc != TQEX_TCR_RA_OK) return vrc;
    }

    // 2. O(1) empty input & vacuous threshold (rank >= 1 always).
    if (n == 0ULL || qualify_k <= 0LL || (strict_lt != 0u && qualify_k <= 1LL)) {
        *h_out_count = 0ULL;
        if (out_rank_col_or_null != nullptr) {
            out_rank_col_or_null->row_count = 0ULL;
            out_rank_col_or_null->has_nulls = 0u;
        }
        return TQEX_TCR_RA_OK;
    }
    if (n > kMaxU32 || !d_out_row_ids) return TQEX_TCR_RA_ERR_INVALID_ARG;
    if (out_rank_col_or_null != nullptr && !out_rank_col_or_null->data) {
        return TQEX_TCR_RA_ERR_INVALID_ARG;
    }

    const uint64_t max_rank_incl = (strict_lt != 0u)
                                       ? static_cast<uint64_t>(qualify_k - 1LL)
                                       : static_cast<uint64_t>(qualify_k);
    const uint64_t rank_cap =
        (out_rank_col_or_null != nullptr) ? out_rank_col_or_null->row_count : 0ULL;

    // 3. O(1) no-key fast path (no PARTITION BY and no ORDER BY).
    if (total_keys == 0u) {
        const uint64_t out_cnt =
            (fn == TQEX_WIN_ROW_NUMBER) ? ((max_rank_incl < n) ? max_rank_incl : n) : n;
        if (out_rank_col_or_null != nullptr && rank_cap != 0ULL && rank_cap < out_cnt) {
            *h_out_count = out_cnt;
            return TQEX_TCR_RA_ERR_BUFFER_TOO_SMALL;
        }
        DefaultStreamFence fence;
        auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::FAST, 0u,
                                                       device_id);
        if (!sc) return TQEX_TCR_RA_ERR_DEVICE_ALLOC;
        hipStream_t stream = sc.stream();
        if (!fence.Wait(stream)) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
        const uint32_t g = GridBlocksFor(out_cnt);
        FillArangeU32Kernel<<<g, kBlockThreads, 0, stream>>>(d_out_row_ids, out_cnt);
        if (HipFail(hipGetLastError())) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
        if (out_rank_col_or_null != nullptr) {
            if (fn == TQEX_WIN_ROW_NUMBER) {
                FillOneBasedSeqKernel<<<g, kBlockThreads, 0, stream>>>(
                    out_rank_col_or_null->data, out_rank_col_or_null->dtype, out_cnt);
            } else {
                FillConstRankKernel<<<g, kBlockThreads, 0, stream>>>(
                    out_rank_col_or_null->data, out_rank_col_or_null->dtype, out_cnt, 1ULL);
            }
            if (HipFail(hipGetLastError())) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
            if (out_rank_col_or_null->valid_bits != nullptr) {
                FillAllValidBitmaskKernel<<<GridBlocksFor(NumBitmaskWords(out_cnt)), kBlockThreads,
                                            0, stream>>>(out_rank_col_or_null->valid_bits, out_cnt);
                if (HipFail(hipGetLastError())) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
            }
            out_rank_col_or_null->row_count = out_cnt;
            out_rank_col_or_null->has_nulls = 0u;
        }
        if (HipFail(hipStreamSynchronize(stream))) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
        *h_out_count = out_cnt;
        return TQEX_TCR_RA_OK;
    }

    // 4. Bounded global Top-N fast path for QUALIFY ROW_NUMBER() OVER (ORDER BY ...) <= K.
    if (spec->num_partition_keys == 0u && fn == TQEX_WIN_ROW_NUMBER &&
        spec->num_order_keys > 0u && spec->num_order_keys <= TQEX_SORT_V2_MAX_KEYS &&
        max_rank_incl < n) {
        const uint64_t expected_cnt = max_rank_incl;
        if (out_rank_col_or_null != nullptr && rank_cap != 0ULL && rank_cap < expected_cnt) {
            *h_out_count = expected_cnt;
            return TQEX_TCR_RA_ERR_BUFFER_TOO_SMALL;
        }
        TqexSortKeySpec ks[TQEX_SORT_V2_MAX_KEYS]{};
        for (uint32_t k = 0u; k < spec->num_order_keys; ++k) {
            ks[k].col_idx = spec->order_col_idxs[k];
            ks[k].order_flags = spec->order_flags[k];
        }
        TqexSortPlanDesc plan{};
        plan.num_keys = spec->num_order_keys;
        plan.stable_tiebreak = 1u;
        plan.has_limit = 1u;
        plan.limit_k = expected_cnt;
        plan.offset_m = 0ULL;
        plan.keys = ks;
        uint64_t out_cnt = 0ULL;
        const int32_t src =
            tqex_sort_v2_multi_key_v1(input_table, &plan, d_out_row_ids, &out_cnt, device_id);
        if (src == TQEX_SORT_OK) {
            if (out_rank_col_or_null != nullptr && out_cnt > 0ULL) {
                DefaultStreamFence fence;
                auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::FAST, 0u,
                                                               device_id);
                if (!sc) return TQEX_TCR_RA_ERR_DEVICE_ALLOC;
                hipStream_t stream = sc.stream();
                if (!fence.Wait(stream)) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
                FillOneBasedSeqKernel<<<GridBlocksFor(out_cnt), kBlockThreads, 0, stream>>>(
                    out_rank_col_or_null->data, out_rank_col_or_null->dtype, out_cnt);
                if (HipFail(hipGetLastError())) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
                if (out_rank_col_or_null->valid_bits != nullptr) {
                    FillAllValidBitmaskKernel<<<GridBlocksFor(NumBitmaskWords(out_cnt)),
                                                kBlockThreads, 0, stream>>>(
                        out_rank_col_or_null->valid_bits, out_cnt);
                    if (HipFail(hipGetLastError())) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
                }
                if (HipFail(hipStreamSynchronize(stream))) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
            }
            if (out_rank_col_or_null != nullptr) {
                out_rank_col_or_null->row_count = out_cnt;
                out_rank_col_or_null->has_nulls = 0u;
            }
            *h_out_count = out_cnt;
            return TQEX_TCR_RA_OK;
        }
        if (src != TQEX_SORT_ERR_UNSUPPORTED) return MapSortV2StatusToRa(src);
    }

    // 4b. Single-pass hash ARG_MIN/ARG_MAX fast path for partitioned QUALIFY ROW_NUMBER() = 1.
    if (spec->num_partition_keys > 0u && fn == TQEX_WIN_ROW_NUMBER && max_rank_incl == 1ULL) {
        bool used_hash_top1 = false;
        const int32_t hrc = TryQualifyPartitionedTop1Hash(
            spec, h_key_cols, n, max_rank_incl, d_out_row_ids, h_out_count,
            out_rank_col_or_null, rank_cap, device_id, used_hash_top1);
        if (used_hash_top1 || hrc != TQEX_TCR_RA_OK) return hrc;
    }

    // 5. Shared order and exact partition/peer boundaries.
    const size_t n_sz = static_cast<size_t>(n);
    const bool need_peer = (fn == TQEX_WIN_RANK || fn == TQEX_WIN_DENSE_RANK);
    const bool emit_rank = (out_rank_col_or_null != nullptr);

    size_t max_temp = kScratchAlign;
    size_t t = 0u;
    if (HipFail(tqex_tcr_prim::SelectFlagged(
            nullptr, t, static_cast<const uint32_t *>(nullptr),
            static_cast<const uint8_t *>(nullptr), static_cast<uint32_t *>(nullptr),
            static_cast<uint64_t *>(nullptr), n_sz, nullptr))) {
        return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
    }
    max_temp = std::max(max_temp, t);

    const size_t temp_alloc = AlignUp(max_temp + kTempHeadroomBytes);
    size_t need_dev = 0u;
    if (!AddRegion(need_dev, n_sz, sizeof(uint8_t)) ||
        (emit_rank && !AddRegion(need_dev, n_sz, sizeof(uint32_t))) ||
        !AddRegion(need_dev, 1u, sizeof(uint64_t)) ||
        !AddRegion(need_dev, temp_alloc, 1u)) {
        return TQEX_TCR_RA_ERR_DEVICE_ALLOC;
    }
    WindowOrder order;
    const int32_t order_rc = order.Build(input_table, spec, h_key_cols, device_id, need_peer,
                                         false, need_dev);
    if (order_rc != TQEX_TCR_RA_OK) return order_rc;
    hipStream_t stream = order.lease.stream();
    BumpAlloc ba(order.workspace, need_dev);
    auto *d_keep_flags = ba.Alloc<uint8_t>(n_sz);
    auto *d_positions = emit_rank ? ba.Alloc<uint32_t>(n_sz) : nullptr;
    auto *d_num_out = ba.Alloc<uint64_t>(1u);
    void *d_temp = ba.AllocBytes(temp_alloc);
    if (!d_keep_flags || (emit_rank && !d_positions) || !d_num_out || !d_temp)
        return TQEX_TCR_RA_ERR_DEVICE_ALLOC;

    EvalQualifyRankFlagsKernel<<<GridBlocksFor(n), kBlockThreads, 0, stream>>>(
        fn, max_rank_incl, order.parts, order.peers, order.part_starts, order.peer_starts, n,
        d_keep_flags, d_positions);
    if (HipFail(hipGetLastError())) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
    size_t exec_temp = temp_alloc;
    if (HipFail(tqex_tcr_prim::SelectFlagged(d_temp, exec_temp,
                                              emit_rank ? d_positions : order.rows,
                                              d_keep_flags, d_out_row_ids, d_num_out, n_sz, stream)))
        return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
    uint64_t surviving = 0;
    const int32_t crc = CopyScalarToHostSync(stream, d_num_out, order.host_scalar, surviving);
    if (crc != TQEX_TCR_RA_OK) return crc;
    *h_out_count = surviving;
    if (!emit_rank) return TQEX_TCR_RA_OK;
    if (rank_cap && rank_cap < surviving) return TQEX_TCR_RA_ERR_BUFFER_TOO_SMALL;
    if (surviving > 0ULL) {
        EmitQualifySelectedKernel<<<GridBlocksFor(surviving), kBlockThreads, 0, stream>>>(
            fn, order.rows, order.parts, order.peers, order.part_starts, order.peer_starts,
            surviving, d_out_row_ids, out_rank_col_or_null->dtype, out_rank_col_or_null->data);
        if (HipFail(hipGetLastError())) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
        if (out_rank_col_or_null->valid_bits != nullptr) {
            FillAllValidBitmaskKernel<<<GridBlocksFor(NumBitmaskWords(surviving)), kBlockThreads, 0,
                                        stream>>>(out_rank_col_or_null->valid_bits, surviving);
            if (HipFail(hipGetLastError())) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
        }
        if (HipFail(hipStreamSynchronize(stream))) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
    }

    out_rank_col_or_null->row_count = surviving;
    out_rank_col_or_null->has_nulls = 0u;
    return TQEX_TCR_RA_OK;
}

#undef TQEX_WIN_GRID_STRIDE
