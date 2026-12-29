// SPDX-License-Identifier: Apache-2.0
// Ordered ARG_MIN/MAX changes are licensed under LicenseRef-MITNAR-1.0.
// Native native GPU GPU Extended Window Operations:
//   - tenzza_window_eval_bounded:
//       * Full support for all 14 window functions (ROW_NUMBER, RANK, DENSE_RANK, LAG, LEAD,
//         SUM_I128, SUM_F64, AVG, MIN, MAX, COUNT, COUNT_STAR, FIRST_VALUE, LAST_VALUE)
//       * All 4 valid frame modes: FULL_PARTITION, ROWS_UNBOUNDED_TO_CURRENT,
//         RANGE_UNBOUNDED_TO_CURRENT, and ROWS_BOUNDED (exact 64-bit clamping & empty frames)
//       * O(1) prefix-sum SUM/AVG/COUNT (exact I128 for integers; NaN/Inf-exact FloatSumState
//         + finite-overflow fallback for F32/F64), O(1) 2-level Block-Prefix/Suffix + Block
//         Sparse Table RMQ for MIN/MAX across numeric, I128, and FLAT/compressed VARCHAR,
//         and 2-pass VARCHAR gather respecting TENZZA_WIN_ERR_BUFFER_TOO_SMALL.
//   - tenzza_window_qualify_topk:
//       * Fused QUALIFY ROW_NUMBER()/RANK()/DENSE_RANK() <= K (or < K) sorting ONLY partition
//         and order keys with zero wide payload materialization, NULL==NULL partition grouping,
//         and optional compacted rank output column.
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).


#include "ops/window/window_bounded_internal.hpp"
#include "common/semantics/ordered_arg_topk.hpp"
#include "runtime/cancellation.hpp"
#include "tenzza_version.h"

namespace tenzza::window::ext {

// ---------------------------------------------------------------------------
// Core Bitmask, Rank, Lag/Lead, Count, First/Last, VARCHAR Gather & QUALIFY Kernels
// ---------------------------------------------------------------------------

__global__ void FillArangeU32Kernel(uint32_t *dst, uint64_t n) {
    TENZZA_WIN_GRID_STRIDE(i, n) { dst[i] = static_cast<uint32_t>(i); }
}

__global__ void FillAllValidBitmaskKernel(uint64_t *valid_bits, uint64_t n) {
    const uint64_t nw = (n + 63ULL) >> 6u;
    TENZZA_WIN_GRID_STRIDE(w, nw) { valid_bits[w] = WordTailMask(w, nw, n); }
}

__global__ void PackFlagsToBitmaskKernel(const uint8_t *flags, uint64_t n, uint64_t *valid_out,
                                         uint32_t *any_null_out) {
    const uint64_t nw = (n + 63ULL) >> 6u;
    TENZZA_WIN_GRID_STRIDE(w, nw) {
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


__global__ void EvalRankWindowKernel(int32_t func_kind, const uint32_t *sorted_rows,
                                     const uint32_t *part_ids, const uint32_t *peer_ids,
                                     const uint32_t *part_starts, const uint32_t *peer_starts,
                                     uint64_t n, int32_t out_dtype, void *dst_data) {
    TENZZA_WIN_GRID_STRIDE(s, n) {
        const uint32_t p_start = part_starts[part_ids[s]];
        uint64_t val = 0ULL;
        if (func_kind == TENZZA_WIN_ROW_NUMBER) {
            val = (s - static_cast<uint64_t>(p_start)) + 1ULL;
        } else if (func_kind == TENZZA_WIN_RANK) {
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
    TENZZA_WIN_GRID_STRIDE(s, n) {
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
    TENZZA_WIN_GRID_STRIDE(s, n) {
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
    TENZZA_WIN_GRID_STRIDE(s, n) {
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
        const bool ok = lead ? tenzza::runtime::semantics::CheckedAddI64(pos, offset, dst)
                             : tenzza::runtime::semantics::CheckedSubI64(pos, offset, dst);
        if (!ok) atomicOr(error, 1u);
        out[row] = ok && dst >= 0 && dst < static_cast<int64_t>(starts[part + 1u] - first)
                       ? static_cast<int32_t>(rows[first + static_cast<uint32_t>(dst)]) : -1;
    }
}

__global__ void EvalCountStarBoundedKernel(int32_t frame_kind,
                                           TenzzaWindowBoundedFrameSpec bounds,
                                           const uint32_t *sorted_rows, const uint32_t *part_ids,
                                           const uint32_t *part_starts,
                                           const uint32_t *peer_ids, const uint32_t *peer_starts,
                                           uint64_t n,
                                           int32_t out_dtype, void *dst_data) {
    TENZZA_WIN_GRID_STRIDE(s, n) {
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
    TENZZA_WIN_GRID_STRIDE(s, n) {
        out[s] = WinColRowValid(val_col, sorted_rows[s]) ? 1ULL : 0ULL;
    }
}

__device__ inline uint64_t PrefixCount(uint64_t n) { return n; }
__device__ inline uint64_t PrefixCount(const I128SumState &v) { return v.count; }
__device__ inline uint64_t PrefixCount(const FloatSumState &v) { return v.cnt_valid; }
__device__ inline uint64_t PrefixCount(const IntervalPrefix &v) { return v.count; }

template <class State>
__global__ void EvalCountPrefixBoundedKernel(
    int32_t frame_kind, TenzzaWindowBoundedFrameSpec bounds, const uint32_t *sorted_rows,
    const uint32_t *part_ids, const uint32_t *part_starts,
    const uint32_t *peer_ids, const uint32_t *peer_starts,
    const State *cnt_inc, uint64_t n, int32_t out_dtype, void *dst_data) {
    TENZZA_WIN_GRID_STRIDE(s, n) {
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
                                         TenzzaWindowBoundedFrameSpec bounds,
                                         const uint32_t *sorted_rows, const uint32_t *part_ids,
                                         const uint32_t *part_starts,
                                         const uint32_t *peer_ids, const uint32_t *peer_starts,
                                         WinDeviceCol val_col,
                                         uint64_t n, void *dst_data, uint8_t *out_valid_flags) {
    TENZZA_WIN_GRID_STRIDE(s, n) {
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
    bool is_last, int32_t frame_kind, TenzzaWindowBoundedFrameSpec bounds,
    const uint32_t *sorted_rows, const uint32_t *part_ids, const uint32_t *part_starts,
    const uint32_t *peer_ids, const uint32_t *peer_starts,
    uint64_t n, uint32_t *out_src_row_ids, uint8_t *out_valid_flags) {
    TENZZA_WIN_GRID_STRIDE(s, n) {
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


__global__ void MeasureVarcharGatherKernel(WinDeviceCol val_col, const uint32_t *src_row_ids,
                                           uint8_t *valid_flags, uint64_t n, uint32_t *out_lens,
                                           uint32_t *dst_lengths_or_null,
                                           unsigned long long *d_total_bytes) {
    TENZZA_WIN_GRID_STRIDE(r, n) {
        uint32_t len = 0u;
        if (valid_flags[r] != 0u) {
            const uint32_t src_r = src_row_ids[r];
            const uint64_t *sym = nullptr;
            const uint8_t *slen = nullptr;
            const VarcharNativeRowSpan sp = ReadVarcharWinRowDev(val_col, src_r, sym, slen);
            if (sp.is_null != 0u) {
                valid_flags[r] = 0u;
            } else {
                len = tenzza::storage::internal::VNativeRowDecodedLenDev(sp, slen);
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
    TENZZA_WIN_GRID_STRIDE(r, n) {
        if (valid_flags[r] == 0u || lens[r] == 0u) continue;
        const uint32_t src_r = src_row_ids[r];
        const uint32_t dst_off = dst_offsets[r];
        const uint64_t *sym = nullptr;
        const uint8_t *slen = nullptr;
        const VarcharNativeRowSpan sp = ReadVarcharWinRowDev(val_col, src_r, sym, slen);
        (void)tenzza::storage::internal::VNativeRowCopyBytesDev(sp, sym, slen, dst_data, dst_off);
    }
}

// --- Fused QUALIFY Top-K Kernels ---

__device__ __forceinline__ uint64_t QualifyRank(int32_t fn, uint64_t s,
                                                  const uint32_t *parts, const uint32_t *peers,
                                                  const uint32_t *starts, const uint32_t *peer_starts) {
    const uint32_t first = starts[parts[s]];
    if (fn == TENZZA_WIN_ROW_NUMBER) return s - first + 1ULL;
    if (fn == TENZZA_WIN_RANK) return peer_starts[peers[s]] - first + 1ULL;
    return peers[s] - peers[first] + 1ULL;
}

// A dense rank equal to the partition length proves all keys distinct.
// Save the permutation before scattering such partitions in parallel.
__global__ void MarkStrictOrdersKernel(const uint32_t *rows, const uint32_t *parts,
                                       const uint32_t *starts, const int64_t *rank, uint64_t n,
                                       uint32_t *saved, uint8_t *unique) {
    TENZZA_WIN_GRID_STRIDE(i, n) {
        const uint32_t p = parts[i];
        saved[i] = rows[i];
        if (rank[rows[i]] == starts[p + 1u] - starts[p]) unique[p] = 1u;
    }
}

struct HeapCancelled {
    const volatile uint32_t *flag;
    __device__ bool operator()() const { return tenzza::runtime::DeviceCancelFlagTripped(flag); }
};

__global__ void OrderedArgTopKKernel(uint32_t *rows, const uint32_t *parts, const uint32_t *starts,
                                     const int64_t *rank, uint64_t n, uint32_t k,
                                     const uint32_t *saved, const uint8_t *unique, HeapCancelled cancelled) {
    TENZZA_WIN_GRID_STRIDE(i, n) {
        const uint32_t p = parts[i], start = starts[p], size = starts[p + 1u] - start;
        if (unique[p]) {
            const uint32_t row = saved[i];
            const int64_t r = rank[row];
            if (r > 0 && r <= k && r <= size) rows[start + r - 1] = row;
        } else if (i == start) {
            // Rows in each partition are already in aggregate ORDER BY order.
            const tenzza::common::arg_topk::Heap heap{rows + start, rank};
            if (!heap.Select(size, k, cancelled)) return;
        }
    }
}

__global__ void EvalQualifyRankFlagsKernel(int32_t fn, uint64_t limit, const uint32_t *parts,
                                           const uint32_t *peers, const uint32_t *starts,
                                           const uint32_t *peer_starts, uint64_t n,
                                           uint8_t *keep, uint32_t *positions) {
    TENZZA_WIN_GRID_STRIDE(s, n) {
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
    TENZZA_WIN_GRID_STRIDE(i, count) {
        const uint32_t s = rows[i];
        rows[i] = sorted_rows[s];
        WriteIntValue(ranks, dtype, i, QualifyRank(fn, s, parts, peers, starts, peer_starts));
    }
}

__global__ void FillOneBasedSeqKernel(void *dst_data, int32_t dtype, uint64_t count) {
    TENZZA_WIN_GRID_STRIDE(i, count) { WriteIntValue(dst_data, dtype, i, i + 1ULL); }
}

__global__ void FillConstRankKernel(void *dst_data, int32_t dtype, uint64_t count, uint64_t val) {
    TENZZA_WIN_GRID_STRIDE(i, count) { WriteIntValue(dst_data, dtype, i, val); }
}

// ---------------------------------------------------------------------------
// Host Helpers & Validation
// ---------------------------------------------------------------------------


namespace {

// 2-pass flat VARCHAR gather from selected source row IDs indexed by original row [0..n-1].
inline int32_t GatherVarcharToDstOut(const WinDeviceCol &val_col, const uint32_t *d_src_row_ids,
                                     uint8_t *d_out_valid_flags, uint64_t n, uint32_t *d_vlen,
                                     VarcharGatherMeta *d_vmeta, void *d_temp, size_t temp_alloc,
                                     void *h_scalar, TenzzaColumnView *dst_out,
                                     hipStream_t stream) {
    if (HipFail(hipMemsetAsync(d_vmeta, 0, sizeof(VarcharGatherMeta), stream))) {
        return TENZZA_WIN_ERR_KERNEL_LAUNCH;
    }
    const uint32_t grid = GridBlocksFor(n);
    MeasureVarcharGatherKernel<<<grid, kBlockThreads, 0, stream>>>(
        val_col, d_src_row_ids, d_out_valid_flags, n, d_vlen, dst_out->d_lens,
        &d_vmeta->total_bytes);
    if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;

    PackFlagsToBitmaskKernel<<<GridBlocksFor(NumBitmaskWords(n)), kBlockThreads, 0, stream>>>(
        d_out_valid_flags, n, dst_out->d_valid_bits, &d_vmeta->any_null);
    if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;

    const size_t scan_count = static_cast<size_t>(n) + 1u;
    size_t exec_temp = temp_alloc;
    if (HipFail(tenzza::runtime::prim::ExclusiveSum(d_temp, exec_temp, d_vlen, dst_out->d_offs, scan_count,
                                            stream))) {
        return TENZZA_WIN_ERR_KERNEL_LAUNCH;
    }

    VarcharGatherMeta h_meta{};
    const int32_t crc = CopyScalarToHostSync(stream, d_vmeta, h_scalar, h_meta);
    if (crc != TENZZA_WIN_OK) return crc;

    const uint64_t total_bytes = static_cast<uint64_t>(h_meta.total_bytes);
    const uint8_t has_nulls = (h_meta.any_null != 0u) ? 1u : 0u;
    if (total_bytes > kMaxU32) {
        dst_out->row_count = n;
        dst_out->byte_count = total_bytes;
        dst_out->has_nulls = has_nulls;
        return TENZZA_WIN_ERR_UNSUPPORTED_OP;
    }
    if (total_bytes > dst_out->byte_count || (total_bytes > 0ULL && dst_out->d_data == nullptr)) {
        dst_out->row_count = n;
        dst_out->byte_count = total_bytes;
        dst_out->has_nulls = has_nulls;
        return TENZZA_WIN_ERR_BUFFER_TOO_SMALL;
    }
    if (total_bytes > 0ULL) {
        CopyVarcharGatherKernel<<<grid, kBlockThreads, 0, stream>>>(
            val_col, d_src_row_ids, d_out_valid_flags, d_vlen, dst_out->d_offs, n,
            static_cast<uint8_t *>(dst_out->d_data));
        if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_WIN_ERR_KERNEL_LAUNCH;
        }
    }
    dst_out->row_count = n;
    dst_out->byte_count = total_bytes;
    dst_out->has_nulls = has_nulls;
    return TENZZA_WIN_OK;
}


} // namespace

void LaunchFillArangeU32(hipStream_t stream, uint32_t grid, uint32_t *dst, uint64_t n) {
    FillArangeU32Kernel<<<grid, kBlockThreads, 0, stream>>>(dst, n);
}

void LaunchFillAllValidBitmask(hipStream_t stream, uint32_t grid, uint64_t *valid_bits,
                               uint64_t n) {
    FillAllValidBitmaskKernel<<<grid, kBlockThreads, 0, stream>>>(valid_bits, n);
}

} // namespace tenzza::window::ext

#include "ops/window/window_positions.hpp"
#include "ops/window/window_frames.hpp"

// ============================================================================
// Pure-C ABI Exports
// ============================================================================

extern "C" uint32_t tenzza_window_abi_version(void) {
    return TENZZA_WINDOW_ABI_VERSION;
}

extern "C" int32_t tenzza_window_qualify_topk(
    const TenzzaTableDesc *input_table, const TenzzaWindowSpec *spec, int64_t qualify_k,
    uint8_t strict_lt, uint32_t *d_out_row_ids, uint64_t *h_out_count,
    TenzzaColumnView *out_rank_col_or_null, int32_t device_id) {
    using namespace tenzza::window::ext;
    if (!input_table || !spec || !h_out_count) return TENZZA_WIN_ERR_INVALID_ARG;

    // 1. Mandatory fail-closed checks FIRST.
    if (spec->collation_is_non_binary != 0u) return TENZZA_WIN_ERR_NON_BINARY_COLLATION;
    if (spec->has_exclude_clause != 0u || spec->ignore_nulls != 0u ||
        spec->has_filter_clause != 0u || spec->frame_kind == TENZZA_WIN_FRAME_UNSUPPORTED ||
        spec->frame_kind < TENZZA_WIN_FRAME_FULL_PARTITION ||
        spec->frame_kind > TENZZA_WIN_FRAME_ROWS_BOUNDED) {
        return TENZZA_WIN_ERR_UNSUPPORTED_FRAME;
    }

    const int32_t fn = spec->func_kind;
    const bool ordered_arg = fn == tenzza::common::arg_topk::OrderedHeapRank;
    if (ordered_arg) {
        if (!tenzza::common::arg_topk::Valid(*input_table, *spec, qualify_k, strict_lt, out_rank_col_or_null))
            return TENZZA_WIN_ERR_INVALID_ARG;
        if (tenzza::runtime::IsActiveThreadCancelled()) return TENZZA_ERR_CANCELLED;
    } else if (fn != TENZZA_WIN_ROW_NUMBER && fn != TENZZA_WIN_RANK && fn != TENZZA_WIN_DENSE_RANK) {
        return TENZZA_WIN_ERR_UNSUPPORTED_OP;
    }
    if (spec->num_partition_keys > TENZZA_WINDOW_MAX_KEYS ||
        spec->num_order_keys > TENZZA_WINDOW_MAX_KEYS) {
        return TENZZA_WIN_ERR_INVALID_ARG;
    }
    if (input_table->num_cols > 0u && !input_table->cols) return TENZZA_WIN_ERR_INVALID_ARG;
    if (out_rank_col_or_null != nullptr) {
        if (out_rank_col_or_null->storage_kind != TENZZA_STORAGE_FLAT) {
            return TENZZA_WIN_ERR_INVALID_ARG;
        }
        if (!IsIntOutDType(out_rank_col_or_null->dtype)) return TENZZA_WIN_ERR_UNSUPPORTED_OP;
    }

    const int32_t dev_rc = ValidateDevice(device_id);
    if (dev_rc != TENZZA_WIN_OK) return dev_rc;

    const uint64_t n = input_table->row_count;
    const uint32_t total_keys = spec->num_partition_keys + spec->num_order_keys;
    std::vector<std::shared_ptr<void>> pins;
    WinDeviceCol h_key_cols[kMaxWindowSortKeys]{};

    for (uint32_t k = 0u; k < spec->num_partition_keys; ++k) {
        const uint32_t ci = spec->partition_col_idxs[k];
        if (ci >= input_table->num_cols) return TENZZA_WIN_ERR_INVALID_ARG;
        const int32_t vrc = ResolveWinCol(input_table->cols[ci], n, device_id, pins, h_key_cols[k]);
        if (vrc != TENZZA_WIN_OK) return vrc;
    }
    for (uint32_t k = 0u; k < spec->num_order_keys; ++k) {
        const uint32_t ci = spec->order_col_idxs[k];
        if (ci >= input_table->num_cols || (spec->order_flags[k] & ~kValidOrderMask) != 0u) {
            return TENZZA_WIN_ERR_INVALID_ARG;
        }
        const int32_t vrc = ResolveWinCol(input_table->cols[ci], n, device_id, pins,
                                          h_key_cols[spec->num_partition_keys + k]);
        if (vrc != TENZZA_WIN_OK) return vrc;
    }

    // 2. O(1) empty input & vacuous threshold (rank >= 1 always).
    if (n == 0ULL || qualify_k <= 0LL || (strict_lt != 0u && qualify_k <= 1LL)) {
        *h_out_count = 0ULL;
        if (out_rank_col_or_null != nullptr) {
            out_rank_col_or_null->row_count = 0ULL;
            out_rank_col_or_null->has_nulls = 0u;
        }
        return TENZZA_WIN_OK;
    }
    if (n > kMaxU32 || !d_out_row_ids) return TENZZA_WIN_ERR_INVALID_ARG;
    if (out_rank_col_or_null != nullptr && !out_rank_col_or_null->d_data) {
        return TENZZA_WIN_ERR_INVALID_ARG;
    }

    const uint64_t max_rank_incl = (strict_lt != 0u)
                                       ? static_cast<uint64_t>(qualify_k - 1LL)
                                       : static_cast<uint64_t>(qualify_k);
    const uint64_t rank_cap =
        (out_rank_col_or_null != nullptr) ? out_rank_col_or_null->row_count : 0ULL;

    // 3. O(1) no-key fast path (no PARTITION BY and no ORDER BY).
    if (total_keys == 0u) {
        const uint64_t out_cnt =
            (fn == TENZZA_WIN_ROW_NUMBER) ? ((max_rank_incl < n) ? max_rank_incl : n) : n;
        if (out_rank_col_or_null != nullptr && rank_cap != 0ULL && rank_cap < out_cnt) {
            *h_out_count = out_cnt;
            return TENZZA_WIN_ERR_BUFFER_TOO_SMALL;
        }
        DefaultStreamFence fence;
        auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST, 0u,
                                                       device_id);
        if (!sc) return TENZZA_WIN_ERR_DEVICE_ALLOC;
        hipStream_t stream = sc.stream();
        if (!fence.Wait(stream)) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
        const uint32_t g = GridBlocksFor(out_cnt);
        FillArangeU32Kernel<<<g, kBlockThreads, 0, stream>>>(d_out_row_ids, out_cnt);
        if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
        if (out_rank_col_or_null != nullptr) {
            if (fn == TENZZA_WIN_ROW_NUMBER) {
                FillOneBasedSeqKernel<<<g, kBlockThreads, 0, stream>>>(
                    out_rank_col_or_null->d_data, out_rank_col_or_null->dtype, out_cnt);
            } else {
                FillConstRankKernel<<<g, kBlockThreads, 0, stream>>>(
                    out_rank_col_or_null->d_data, out_rank_col_or_null->dtype, out_cnt, 1ULL);
            }
            if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
            if (out_rank_col_or_null->d_valid_bits != nullptr) {
                FillAllValidBitmaskKernel<<<GridBlocksFor(NumBitmaskWords(out_cnt)), kBlockThreads,
                                            0, stream>>>(out_rank_col_or_null->d_valid_bits, out_cnt);
                if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
            }
            out_rank_col_or_null->row_count = out_cnt;
            out_rank_col_or_null->has_nulls = 0u;
        }
        if (HipFail(hipStreamSynchronize(stream))) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
        *h_out_count = out_cnt;
        return TENZZA_WIN_OK;
    }

    // 4. Bounded global Top-N fast path for QUALIFY ROW_NUMBER() OVER (ORDER BY ...) <= K.
    if (spec->num_partition_keys == 0u && fn == TENZZA_WIN_ROW_NUMBER &&
        spec->num_order_keys > 0u && spec->num_order_keys <= TENZZA_SORT_MAX_KEYS &&
        max_rank_incl < n) {
        const uint64_t expected_cnt = max_rank_incl;
        if (out_rank_col_or_null != nullptr && rank_cap != 0ULL && rank_cap < expected_cnt) {
            *h_out_count = expected_cnt;
            return TENZZA_WIN_ERR_BUFFER_TOO_SMALL;
        }
        TenzzaSortKeySpec ks[TENZZA_SORT_MAX_KEYS]{};
        for (uint32_t k = 0u; k < spec->num_order_keys; ++k) {
            ks[k].col_idx = spec->order_col_idxs[k];
            ks[k].order_flags = spec->order_flags[k];
        }
        TenzzaSortPlanDesc plan{};
        plan.num_keys = spec->num_order_keys;
        plan.stable_tiebreak = 1u;
        plan.has_limit = 1u;
        plan.limit_k = expected_cnt;
        plan.offset_m = 0ULL;
        plan.keys = ks;
        uint64_t out_cnt = 0ULL;
        const int32_t src =
            tenzza_sort_multi_key(input_table, &plan, d_out_row_ids, &out_cnt, device_id);
        if (src == TENZZA_SORT_OK) {
            if (out_rank_col_or_null != nullptr && out_cnt > 0ULL) {
                DefaultStreamFence fence;
                auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST, 0u,
                                                               device_id);
                if (!sc) return TENZZA_WIN_ERR_DEVICE_ALLOC;
                hipStream_t stream = sc.stream();
                if (!fence.Wait(stream)) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
                FillOneBasedSeqKernel<<<GridBlocksFor(out_cnt), kBlockThreads, 0, stream>>>(
                    out_rank_col_or_null->d_data, out_rank_col_or_null->dtype, out_cnt);
                if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
                if (out_rank_col_or_null->d_valid_bits != nullptr) {
                    FillAllValidBitmaskKernel<<<GridBlocksFor(NumBitmaskWords(out_cnt)),
                                                kBlockThreads, 0, stream>>>(
                        out_rank_col_or_null->d_valid_bits, out_cnt);
                    if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
                }
                if (HipFail(hipStreamSynchronize(stream))) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
            }
            if (out_rank_col_or_null != nullptr) {
                out_rank_col_or_null->row_count = out_cnt;
                out_rank_col_or_null->has_nulls = 0u;
            }
            *h_out_count = out_cnt;
            return TENZZA_WIN_OK;
        }
        if (src != TENZZA_SORT_ERR_UNSUPPORTED) return MapSortV2StatusToRa(src);
    }

    WindowOrder order;
    // 4b. Single-pass hash ARG_MIN/ARG_MAX fast path for partitioned QUALIFY ROW_NUMBER() = 1.
    if (spec->num_partition_keys > 0u && fn == TENZZA_WIN_ROW_NUMBER && max_rank_incl == 1ULL) {
        if (n >= 4096ULL) order.hash_fallback_budget = ComputeWinEffectiveFreeVram(device_id, n);
        bool used_hash_top1 = false;
        const int32_t hrc = TryQualifyPartitionedTop1Hash(
            spec, h_key_cols, n, max_rank_incl, d_out_row_ids, h_out_count,
            out_rank_col_or_null, rank_cap, device_id, used_hash_top1, order.hash_fallback_budget);
        if (used_hash_top1 || hrc != TENZZA_WIN_OK) return hrc;
    }

    // 5. Shared order and exact partition/peer boundaries.
    const size_t n_sz = static_cast<size_t>(n);
    const bool need_peer = (fn == TENZZA_WIN_RANK || fn == TENZZA_WIN_DENSE_RANK);
    const bool emit_rank = (out_rank_col_or_null != nullptr);

    size_t max_temp = kScratchAlign;
    size_t t = 0u;
    if (HipFail(tenzza::runtime::prim::SelectFlagged(
            nullptr, t, static_cast<const uint32_t *>(nullptr),
            static_cast<const uint8_t *>(nullptr), static_cast<uint32_t *>(nullptr),
            static_cast<uint64_t *>(nullptr), n_sz, nullptr))) {
        return TENZZA_WIN_ERR_KERNEL_LAUNCH;
    }
    max_temp = std::max(max_temp, t);

    if (ordered_arg) max_temp = std::max(max_temp, n_sz * sizeof(uint32_t));
    const size_t temp_alloc = AlignUp(max_temp + kTempHeadroomBytes);
    size_t need_dev = 0u;
    if (!AddRegion(need_dev, n_sz, sizeof(uint8_t)) ||
        (emit_rank && !AddRegion(need_dev, n_sz, sizeof(uint32_t))) ||
        !AddRegion(need_dev, 1u, sizeof(uint64_t)) ||
        !AddRegion(need_dev, temp_alloc, 1u)) {
        return TENZZA_WIN_ERR_DEVICE_ALLOC;
    }
    const int32_t order_rc = order.Build(input_table, spec, h_key_cols, device_id, need_peer,
                                         false, need_dev);
    if (order_rc != TENZZA_WIN_OK) return order_rc;
    hipStream_t stream = order.lease.stream();
    BumpAlloc ba(order.workspace, need_dev);
    auto *d_keep_flags = ba.Alloc<uint8_t>(n_sz);
    auto *d_positions = emit_rank ? ba.Alloc<uint32_t>(n_sz) : nullptr;
    auto *d_num_out = ba.Alloc<uint64_t>(1u);
    void *d_temp = ba.AllocBytes(temp_alloc);
    if (!d_keep_flags || (emit_rank && !d_positions) || !d_num_out || !d_temp)
        return TENZZA_WIN_ERR_DEVICE_ALLOC;

    if (ordered_arg) {
        // The flag buffer and select workspace are free until compaction.
        const auto *rank = static_cast<const int64_t *>(input_table->cols[spec->value_col_idx].d_data);
        auto *saved = static_cast<uint32_t *>(d_temp);
        if (HipFail(hipMemsetAsync(d_keep_flags, 0, n_sz, stream))) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
        MarkStrictOrdersKernel<<<GridBlocksFor(n), kBlockThreads, 0, stream>>>(
            order.rows, order.parts, order.part_starts, rank, n, saved, d_keep_flags);
        if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
        OrderedArgTopKKernel<<<GridBlocksFor(n), kBlockThreads, 0, stream>>>(
            order.rows, order.parts, order.part_starts, rank, n, static_cast<uint32_t>(qualify_k),
            saved, d_keep_flags, HeapCancelled{tenzza::runtime::GetActiveThreadCancelFlag()});
        if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
    }
    EvalQualifyRankFlagsKernel<<<GridBlocksFor(n), kBlockThreads, 0, stream>>>(
        ordered_arg ? static_cast<int32_t>(TENZZA_WIN_ROW_NUMBER) : fn, max_rank_incl,
        order.parts, order.peers, order.part_starts, order.peer_starts, n, d_keep_flags, d_positions);
    if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
    size_t exec_temp = temp_alloc;
    if (HipFail(tenzza::runtime::prim::SelectFlagged(d_temp, exec_temp,
                                              emit_rank ? d_positions : order.rows,
                                              d_keep_flags, d_out_row_ids, d_num_out, n_sz, stream)))
        return TENZZA_WIN_ERR_KERNEL_LAUNCH;
    uint64_t surviving = 0;
    const int32_t crc = CopyScalarToHostSync(stream, d_num_out, order.host_scalar, surviving);
    if (crc != TENZZA_WIN_OK) return crc;
    if (ordered_arg && tenzza::runtime::IsActiveThreadCancelled()) return TENZZA_ERR_CANCELLED;
    *h_out_count = surviving;
    if (!emit_rank) return TENZZA_WIN_OK;
    if (rank_cap && rank_cap < surviving) return TENZZA_WIN_ERR_BUFFER_TOO_SMALL;
    if (surviving > 0ULL) {
        EmitQualifySelectedKernel<<<GridBlocksFor(surviving), kBlockThreads, 0, stream>>>(
            fn, order.rows, order.parts, order.peers, order.part_starts, order.peer_starts,
            surviving, d_out_row_ids, out_rank_col_or_null->dtype, out_rank_col_or_null->d_data);
        if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
        if (out_rank_col_or_null->d_valid_bits != nullptr) {
            FillAllValidBitmaskKernel<<<GridBlocksFor(NumBitmaskWords(surviving)), kBlockThreads, 0,
                                        stream>>>(out_rank_col_or_null->d_valid_bits, surviving);
            if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
        }
        if (HipFail(hipStreamSynchronize(stream))) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
    }

    out_rank_col_or_null->row_count = surviving;
    out_rank_col_or_null->has_nulls = 0u;
    return TENZZA_WIN_OK;
}

#undef TENZZA_WIN_GRID_STRIDE
