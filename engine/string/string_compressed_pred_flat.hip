// SPDX-License-Identifier: Apache-2.0
// Flat VARCHAR, Global Dictionary (TENZZA_COL_VARCHAR_DICT), and fused VNative
// empty-string predicate kernels + compressed string C ABI dispatch.
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).

#include "string/string_compressed_common.hpp"

namespace tenzza::string::s1 {
namespace {

// ---------------------------------------------------------------------------
// Flat VARCHAR Evaluation & Transform Kernels
// ---------------------------------------------------------------------------

template <int Mode>
__global__ void FlatEvalKernel(const uint8_t *__restrict__ chars, const uint32_t *__restrict__ offs,
                               const uint32_t *__restrict__ lens, const uint64_t *__restrict__ sv,
                               uint64_t n, uint64_t bcnt, int32_t op_kind, int32_t out_dtype,
                               CompiledPatternDev cp, SliceParamsDev sp_desc,
                               void *__restrict__ dst_data, uint32_t *__restrict__ d_slice_off,
                               uint32_t *__restrict__ d_row_len, uint32_t *__restrict__ dst_lens,
                               uint64_t *__restrict__ dst_valid, uint32_t *__restrict__ d_flags,
                               unsigned long long *__restrict__ d_total_bytes) {
    using ExtraSmem = std::conditional_t<Mode == kModeXform, FlatSmemXform, FlatSmemPred>;
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ ExtraSmem smem;
    const uint32_t tid = threadIdx.x;
    const uint64_t *cm_ptr = nullptr;
    if constexpr (Mode == kModePred || Mode == kModeLen) {
        if ((Mode == kModePred || op_kind == TENZZA_STR_OP_STRPOS) &&
            cp.use_shift_and && cp.d_char_mask) {
            smem.cm[tid] = cp.d_char_mask[tid];
            cm_ptr = smem.cm;
        }
        __syncthreads();
    } else if constexpr (Mode == kModeXform) {
        if (blockIdx.x == 0u && tid == 0u) d_row_len[n] = 0u;
    }
    const bool check_case = (Mode == kModeXform) &&
                            (op_kind == TENZZA_STR_OP_LOWER_ASCII ||
                             op_kind == TENZZA_STR_OP_UPPER_ASCII ||
                             op_kind == TENZZA_STR_OP_LOWER_UTF8_BMP ||
                             op_kind == TENZZA_STR_OP_UPPER_UTF8_BMP);
    uint32_t l_err = 0u, l_null = 0u, l_non_ascii = 0u;
    uint64_t tbytes = 0ULL;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < n; br += stride) {
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        if (row < n) {
            uint32_t off = 0u, len = 0u;
            const bool is_valid = tenzza::runtime::prim::BitmaskRowValid(sv, row);
            const bool span_ok = is_valid && ReadFlatRowSpan(offs, lens, bcnt, row, off, len);
            if (!is_valid) l_null = 1u;
            else if (!span_ok) l_err = 1u;
            else vf = 1u;
            const uint8_t *ptr = (span_ok && len > 0u) ? (chars + off) : nullptr;
            if constexpr (Mode == kModePred) {
                static_cast<uint8_t *>(dst_data)[row] =
                    (span_ok && FlatEvalPredicate(op_kind, ptr, len, cp, cm_ptr)) ? 1u : 0u;
            } else if constexpr (Mode == kModeLen) {
                uint32_t res = 0u;
                if (span_ok) {
                    if (op_kind == TENZZA_STR_OP_STRPOS) {
                        res = FlatEvalStrpos(ptr, len, cp, cm_ptr);
                    } else if (op_kind == TENZZA_STR_OP_LENGTH_UTF8 && len > 0u) {
                        res = CountUtf8Swar(ptr, len);
                    } else {
                        res = len;
                    }
                }
                WriteLenTyped(dst_data, out_dtype, row, res);
            } else {
                uint32_t rel = 0u, out_l = 0u;
                if (span_ok) {
                    if (check_case) {
                        rel = 0u;
                        if (MeasureCaseFoldFlat(op_kind, ptr, len, out_l)) {
                            l_non_ascii = 1u;
                            out_l = 0u;
                        }
                    } else {
                        FlatTransformSlice(op_kind, ptr, len, sp_desc, rel, out_l);
                    }
                    tbytes += static_cast<uint64_t>(out_l);
                }
                d_slice_off[row] = span_ok ? (off + rel) : 0u;
                d_row_len[row] = out_l;
                if (dst_lens) dst_lens[row] = out_l;
            }
        }
        PackBlockValidBits(s_valid, vf, br, n, dst_valid);
    }
    if constexpr (Mode == kModeXform) BlockAccumBytes(smem.bytes, tbytes, d_total_bytes);
    if (l_err) atomicOr(&d_flags[0], 1u);
    if (l_null) atomicOr(&d_flags[1], 1u);
    if (l_non_ascii) atomicOr(&d_flags[2], 1u);
}

template <int CaseMode = 0>
__launch_bounds__(256)
__global__ void FlatTransformCopyKernel(const uint8_t *__restrict__ src_chars,
                                        const uint32_t *__restrict__ d_slice_off,
                                        const uint32_t *__restrict__ dst_offsets,
                                        const uint32_t *__restrict__ d_row_len, uint64_t n,
                                        uint8_t *__restrict__ dst_chars) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; r < n; r += stride) {
        const uint32_t len = d_row_len[r];
        if (len == 0u) continue;
        const uint8_t *sp = src_chars + d_slice_off[r];
        uint8_t *dp = dst_chars + dst_offsets[r];
        CopyBytesBulk<CaseMode>(dp, sp, len, src_chars);
    }
}

// ---------------------------------------------------------------------------
// Single-Pass Fused VNative Empty-String Predicate Kernels (Mode A & Mode B)
// ---------------------------------------------------------------------------

__device__ __forceinline__ bool EvalLocalDictEmptyFast(const uint8_t *packed, const uint32_t *idx,
                                                       const uint64_t *vwords, uint8_t vk,
                                                       uint8_t bw, uint32_t num_entries,
                                                       uint32_t empty_code, bool col_has_empty,
                                                       uint32_t r, bool &is_empty_out) {
    if (!ValidityBitIsValid(vk, vwords, r)) {
        is_empty_out = false;
        return false;
    }
    const uint32_t code = UnpackCodeFast(packed, r, bw);
    if (code == 0u || code >= num_entries) {
        is_empty_out = false;
        return false;
    }
    if (empty_code != 0xFFFFFFFFu) {
        is_empty_out = (code == empty_code);
    } else if (!col_has_empty) {
        is_empty_out = false;
    } else {
        is_empty_out = (idx[code] <= idx[code - 1u]);
    }
    return true;
}

__device__ __forceinline__ bool EvalVNativeSegRowEmpty(const NativeS1View &v,
                                                       const VarcharNativeSegDesc &seg, uint32_t r,
                                                       bool col_has_empty, bool &is_empty_out) {
    if (seg.valid_kind == TENZZA_VALID_ALL_NULL) {
        is_empty_out = false;
        return false;
    }
    if (seg.encoding == TENZZA_VNATIVE_SEG_LOCAL_DICT || seg.encoding == TENZZA_VNATIVE_SEG_DICT_FSST) {
        const uint8_t *packed = v.d_packed ? (v.d_packed + seg.packed_off) : nullptr;
        const uint32_t *idx = v.d_idx ? (v.d_idx + seg.idx_off) : nullptr;
        return EvalLocalDictEmptyFast(packed, idx, SegValidPtr(v, seg), seg.valid_kind,
                                      seg.bit_width, seg.num_entries, seg.empty_code, col_has_empty,
                                      r, is_empty_out);
    }
    if (seg.encoding == TENZZA_VNATIVE_SEG_FSST) {
        if (!ValidityBitIsValid(seg.valid_kind, SegValidPtr(v, seg), r)) {
            is_empty_out = false;
            return false;
        }
        if (!seg.has_symtable || !v.d_fsst_clens) {
            is_empty_out = true;
            return true;
        }
        is_empty_out = (v.d_fsst_clens[seg.fsst_row_off + r] == 0u);
        return true;
    }
    const auto sp = ReadUncompRow(v, seg, r);
    if (sp.is_null) {
        is_empty_out = false;
        return false;
    }
    is_empty_out = (sp.len == 0u);
    return true;
}

__device__ __forceinline__ bool EvalVNativeAbsRowEmpty(const NativeS1View &v, uint64_t abs_row,
                                                       bool col_has_empty, bool &is_empty_out) {
    const uint32_t s = FindVNativeSegIdx(v, abs_row);
    if (s >= v.num_segs) {
        is_empty_out = false;
        return false;
    }
    const VarcharNativeSegDesc seg = v.d_segs[s];
    const uint32_t r = static_cast<uint32_t>(abs_row - seg.row_start);
    return EvalVNativeSegRowEmpty(v, seg, r, col_has_empty, is_empty_out);
}

// Mode A: Single-pass barrier-free fused empty-string predicate directly to LSB-first bitmask.
// Bit r = 1 iff row r is non-NULL AND matches (col <> '' / col > '' when kWantNonEmpty,
// col = '' / col <= '' otherwise). Zero shared memory, zero __syncthreads(), zero BOOL buffer.
template <bool kWantNonEmpty>
__launch_bounds__(256)
__global__ void VNativeEmptyPredBitmaskKernel(NativeS1View v, uint64_t n, uint8_t col_has_empty_u8,
                                              uint64_t *__restrict__ dst_valid) {
    const uint64_t nw = (n + 63ULL) >> 6u;
    const bool col_has_empty = (col_has_empty_u8 != 0u);
    uint32_t seg_idx = 0xFFFFFFFFu;
    VarcharNativeSegDesc seg{};
    uint64_t seg_end = 0ULL;

#if defined(TENZZA_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    const uint64_t total_groups = (nw + 7ULL) >> 3u;
    const uint64_t gdim = static_cast<uint64_t>(gridDim.x);
    const uint64_t bidx = static_cast<uint64_t>(blockIdx.x);
    const uint64_t q = total_groups / gdim;
    const uint64_t rem = total_groups % gdim;
    const uint64_t g_begin = q * bidx + (bidx < rem ? bidx : rem);
    const uint64_t g_end = g_begin + q + (bidx < rem ? 1ULL : 0ULL);
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp_in_block = threadIdx.x >> 5u;

    for (uint64_t g = g_begin; g < g_end; ++g) {
        const uint64_t w = (g << 3u) + static_cast<uint64_t>(warp_in_block);
        if (w >= nw) break;
        const uint64_t base = w << 6u;
        const uint64_t end_row = (n - base < 64ULL) ? n : (base + 64ULL);
        UpdateCachedVNativeSeg(v, base, seg_idx, seg, seg_end);
        const bool whole_word_in_seg =
            (seg_idx < v.num_segs) && (base >= seg.row_start) && (end_row <= seg_end);
        const uint64_t row0 = base + static_cast<uint64_t>(lane);
        const uint64_t row1 = row0 + 32ULL;
        bool match0 = false;
        bool match1 = false;
        if (whole_word_in_seg) {
            if (seg.valid_kind != TENZZA_VALID_ALL_NULL) {
                const uint32_t r_base = static_cast<uint32_t>(base - seg.row_start);
                if (seg.encoding == TENZZA_VNATIVE_SEG_LOCAL_DICT || seg.encoding == TENZZA_VNATIVE_SEG_DICT_FSST) {
                    const uint8_t *packed = v.d_packed ? (v.d_packed + seg.packed_off) : nullptr;
                    const uint32_t *idx = v.d_idx ? (v.d_idx + seg.idx_off) : nullptr;
                    const uint64_t *vwords = SegValidPtr(v, seg);
                    if (row0 < n) {
                        bool e0 = false;
                        const bool v0 = EvalLocalDictEmptyFast(
                            packed, idx, vwords, seg.valid_kind, seg.bit_width, seg.num_entries,
                            seg.empty_code, col_has_empty, r_base + lane, e0);
                        match0 = v0 && (kWantNonEmpty ? !e0 : e0);
                    }
                    if (row1 < n) {
                        bool e1 = false;
                        const bool v1 = EvalLocalDictEmptyFast(
                            packed, idx, vwords, seg.valid_kind, seg.bit_width, seg.num_entries,
                            seg.empty_code, col_has_empty, r_base + 32u + lane, e1);
                        match1 = v1 && (kWantNonEmpty ? !e1 : e1);
                    }
                } else {
                    if (row0 < n) {
                        bool e0 = false;
                        const bool v0 =
                            EvalVNativeSegRowEmpty(v, seg, r_base + lane, col_has_empty, e0);
                        match0 = v0 && (kWantNonEmpty ? !e0 : e0);
                    }
                    if (row1 < n) {
                        bool e1 = false;
                        const bool v1 =
                            EvalVNativeSegRowEmpty(v, seg, r_base + 32u + lane, col_has_empty, e1);
                        match1 = v1 && (kWantNonEmpty ? !e1 : e1);
                    }
                }
            }
        } else {
            if (row0 < n) {
                bool e0 = false;
                const bool v0 = EvalVNativeAbsRowEmpty(v, row0, col_has_empty, e0);
                match0 = v0 && (kWantNonEmpty ? !e0 : e0);
            }
            if (row1 < n) {
                bool e1 = false;
                const bool v1 = EvalVNativeAbsRowEmpty(v, row1, col_has_empty, e1);
                match1 = v1 && (kWantNonEmpty ? !e1 : e1);
            }
        }
        const uint32_t lo = __ballot_sync(0xFFFFFFFFu, match0);
        const uint32_t hi = __ballot_sync(0xFFFFFFFFu, match1);
        if (lane == 0u) {
            dst_valid[w] = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32u);
        }
    }
#else
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * static_cast<uint64_t>(blockDim.x);
    for (uint64_t w = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x) +
                      static_cast<uint64_t>(threadIdx.x);
         w < nw; w += stride) {
        const uint64_t base = w << 6u;
        const uint32_t lim = static_cast<uint32_t>((n - base < 64ULL) ? (n - base) : 64ULL);
        const uint64_t end_row = base + static_cast<uint64_t>(lim);
        UpdateCachedVNativeSeg(v, base, seg_idx, seg, seg_end);
        const bool whole_word_in_seg =
            (seg_idx < v.num_segs) && (base >= seg.row_start) && (end_row <= seg_end);
        uint64_t word = 0ULL;
        if (whole_word_in_seg) {
            if (seg.valid_kind != TENZZA_VALID_ALL_NULL) {
                const uint32_t r_base = static_cast<uint32_t>(base - seg.row_start);
                if (seg.encoding == TENZZA_VNATIVE_SEG_LOCAL_DICT || seg.encoding == TENZZA_VNATIVE_SEG_DICT_FSST) {
                    const uint8_t *packed = v.d_packed ? (v.d_packed + seg.packed_off) : nullptr;
                    const uint32_t *idx = v.d_idx ? (v.d_idx + seg.idx_off) : nullptr;
                    const uint64_t *vwords = SegValidPtr(v, seg);
                    for (uint32_t b = 0u; b < lim; ++b) {
                        bool emp = false;
                        const bool ok = EvalLocalDictEmptyFast(
                            packed, idx, vwords, seg.valid_kind, seg.bit_width, seg.num_entries,
                            seg.empty_code, col_has_empty, r_base + b, emp);
                        if (ok && (kWantNonEmpty ? !emp : emp)) word |= (1ULL << b);
                    }
                } else {
                    for (uint32_t b = 0u; b < lim; ++b) {
                        bool emp = false;
                        const bool ok =
                            EvalVNativeSegRowEmpty(v, seg, r_base + b, col_has_empty, emp);
                        if (ok && (kWantNonEmpty ? !emp : emp)) word |= (1ULL << b);
                    }
                }
            }
        } else {
            for (uint32_t b = 0u; b < lim; ++b) {
                bool emp = false;
                const bool ok = EvalVNativeAbsRowEmpty(
                    v, base + static_cast<uint64_t>(b), col_has_empty, emp);
                if (ok && (kWantNonEmpty ? !emp : emp)) word |= (1ULL << b);
            }
        }
        dst_valid[w] = word;
    }
#endif
}

// Mode B: Single-pass barrier-free fused empty-string predicate writing 3-valued SQL BOOL
// (`dst_data`) and optional SQL validity bitmask (`dst_valid`, 1 iff row is non-NULL).
// Eliminates LocalDictEntryKernel, d_epred, d_row_valid, and PackValidBytesToBitmaskKernel.
template <bool kWantNonEmpty>
__launch_bounds__(256)
__global__ void VNativeEmptyPredBoolKernel(NativeS1View v, uint64_t n, uint8_t col_has_empty_u8,
                                           uint8_t *__restrict__ dst_data,
                                           uint64_t *__restrict__ dst_valid) {
    const uint64_t nw = (n + 63ULL) >> 6u;
    const bool col_has_empty = (col_has_empty_u8 != 0u);
    uint32_t seg_idx = 0xFFFFFFFFu;
    VarcharNativeSegDesc seg{};
    uint64_t seg_end = 0ULL;

#if defined(TENZZA_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    const uint64_t total_groups = (nw + 7ULL) >> 3u;
    const uint64_t gdim = static_cast<uint64_t>(gridDim.x);
    const uint64_t bidx = static_cast<uint64_t>(blockIdx.x);
    const uint64_t q = total_groups / gdim;
    const uint64_t rem = total_groups % gdim;
    const uint64_t g_begin = q * bidx + (bidx < rem ? bidx : rem);
    const uint64_t g_end = g_begin + q + (bidx < rem ? 1ULL : 0ULL);
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp_in_block = threadIdx.x >> 5u;

    for (uint64_t g = g_begin; g < g_end; ++g) {
        const uint64_t w = (g << 3u) + static_cast<uint64_t>(warp_in_block);
        if (w >= nw) break;
        const uint64_t base = w << 6u;
        const uint64_t end_row = (n - base < 64ULL) ? n : (base + 64ULL);
        UpdateCachedVNativeSeg(v, base, seg_idx, seg, seg_end);
        const bool whole_word_in_seg =
            (seg_idx < v.num_segs) && (base >= seg.row_start) && (end_row <= seg_end);
        const uint64_t row0 = base + static_cast<uint64_t>(lane);
        const uint64_t row1 = row0 + 32ULL;
        bool v0 = false;
        bool v1 = false;
        bool e0 = false;
        bool e1 = false;
        if (whole_word_in_seg) {
            if (seg.valid_kind != TENZZA_VALID_ALL_NULL) {
                const uint32_t r_base = static_cast<uint32_t>(base - seg.row_start);
                if (seg.encoding == TENZZA_VNATIVE_SEG_LOCAL_DICT || seg.encoding == TENZZA_VNATIVE_SEG_DICT_FSST) {
                    const uint8_t *packed = v.d_packed ? (v.d_packed + seg.packed_off) : nullptr;
                    const uint32_t *idx = v.d_idx ? (v.d_idx + seg.idx_off) : nullptr;
                    const uint64_t *vwords = SegValidPtr(v, seg);
                    if (row0 < n) {
                        v0 = EvalLocalDictEmptyFast(packed, idx, vwords, seg.valid_kind,
                                                    seg.bit_width, seg.num_entries, seg.empty_code,
                                                    col_has_empty, r_base + lane, e0);
                    }
                    if (row1 < n) {
                        v1 = EvalLocalDictEmptyFast(packed, idx, vwords, seg.valid_kind,
                                                    seg.bit_width, seg.num_entries, seg.empty_code,
                                                    col_has_empty, r_base + 32u + lane, e1);
                    }
                } else {
                    if (row0 < n) {
                        v0 = EvalVNativeSegRowEmpty(v, seg, r_base + lane, col_has_empty, e0);
                    }
                    if (row1 < n) {
                        v1 = EvalVNativeSegRowEmpty(v, seg, r_base + 32u + lane, col_has_empty, e1);
                    }
                }
            }
        } else {
            if (row0 < n) v0 = EvalVNativeAbsRowEmpty(v, row0, col_has_empty, e0);
            if (row1 < n) v1 = EvalVNativeAbsRowEmpty(v, row1, col_has_empty, e1);
        }
        if (row0 < n) dst_data[row0] = (v0 && (kWantNonEmpty ? !e0 : e0)) ? 1u : 0u;
        if (row1 < n) dst_data[row1] = (v1 && (kWantNonEmpty ? !e1 : e1)) ? 1u : 0u;
        if (dst_valid != nullptr) {
            const uint32_t vlo = __ballot_sync(0xFFFFFFFFu, v0);
            const uint32_t vhi = __ballot_sync(0xFFFFFFFFu, v1);
            if (lane == 0u) {
                dst_valid[w] = static_cast<uint64_t>(vlo) | (static_cast<uint64_t>(vhi) << 32u);
            }
        }
    }
#else
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * static_cast<uint64_t>(blockDim.x);
    for (uint64_t w = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x) +
                      static_cast<uint64_t>(threadIdx.x);
         w < nw; w += stride) {
        const uint64_t base = w << 6u;
        const uint32_t lim = static_cast<uint32_t>((n - base < 64ULL) ? (n - base) : 64ULL);
        const uint64_t end_row = base + static_cast<uint64_t>(lim);
        UpdateCachedVNativeSeg(v, base, seg_idx, seg, seg_end);
        const bool whole_word_in_seg =
            (seg_idx < v.num_segs) && (base >= seg.row_start) && (end_row <= seg_end);
        uint64_t vword = 0ULL;
        if (whole_word_in_seg) {
            if (seg.valid_kind == TENZZA_VALID_ALL_NULL) {
                for (uint32_t b = 0u; b < lim; ++b) dst_data[base + b] = 0u;
            } else {
                const uint32_t r_base = static_cast<uint32_t>(base - seg.row_start);
                if (seg.encoding == TENZZA_VNATIVE_SEG_LOCAL_DICT || seg.encoding == TENZZA_VNATIVE_SEG_DICT_FSST) {
                    const uint8_t *packed = v.d_packed ? (v.d_packed + seg.packed_off) : nullptr;
                    const uint32_t *idx = v.d_idx ? (v.d_idx + seg.idx_off) : nullptr;
                    const uint64_t *vwords = SegValidPtr(v, seg);
                    for (uint32_t b = 0u; b < lim; ++b) {
                        bool emp = false;
                        const bool ok = EvalLocalDictEmptyFast(
                            packed, idx, vwords, seg.valid_kind, seg.bit_width, seg.num_entries,
                            seg.empty_code, col_has_empty, r_base + b, emp);
                        dst_data[base + b] = (ok && (kWantNonEmpty ? !emp : emp)) ? 1u : 0u;
                        if (ok) vword |= (1ULL << b);
                    }
                } else {
                    for (uint32_t b = 0u; b < lim; ++b) {
                        bool emp = false;
                        const bool ok =
                            EvalVNativeSegRowEmpty(v, seg, r_base + b, col_has_empty, emp);
                        dst_data[base + b] = (ok && (kWantNonEmpty ? !emp : emp)) ? 1u : 0u;
                        if (ok) vword |= (1ULL << b);
                    }
                }
            }
        } else {
            for (uint32_t b = 0u; b < lim; ++b) {
                bool emp = false;
                const bool ok = EvalVNativeAbsRowEmpty(
                    v, base + static_cast<uint64_t>(b), col_has_empty, emp);
                dst_data[base + b] = (ok && (kWantNonEmpty ? !emp : emp)) ? 1u : 0u;
                if (ok) vword |= (1ULL << b);
            }
        }
        if (dst_valid != nullptr) dst_valid[w] = vword;
    }
#endif
}

// ---------------------------------------------------------------------------
// Direct Flat & Global Dictionary Dispatchers
// ---------------------------------------------------------------------------

int32_t EvalFlatView(const TenzzaColumnView *str_col, int32_t op_kind, HostPreparedPattern &hp,
                     const SliceParamsDev &sp_desc, TenzzaColumnView *dst_out, int32_t device_id) {
    const uint64_t n = str_col->row_count;
    if (n == 0u) return HandleEmptyOutput(op_kind, dst_out, device_id);
    if (!str_col->d_offs || (str_col->byte_count > 0u && !str_col->d_data)) {
        return TENZZA_STRING_ERR_INVALID_ARG;
    }
    const bool is_pred = IsPredOp(op_kind), is_xform = IsXformOp(op_kind);
    const bool needs_pat = NeedsPatternOp(op_kind);
    const int case_mode = CaseFoldModeForOp(op_kind);
    if (!is_xform && !dst_out->d_data) return TENZZA_STRING_ERR_INVALID_ARG;
    if (is_xform && !dst_out->d_offs) return TENZZA_STRING_ERR_INVALID_ARG;

    size_t scan_count = 0u, scan_temp = 0u;
    if (is_xform) {
        if (n >= static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
            return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;
        }
        scan_count = static_cast<size_t>(n) + 1u;
        if (HipFail(tenzza::runtime::prim::ExclusiveSum(nullptr, scan_temp,
                                                static_cast<const uint32_t *>(nullptr),
                                                static_cast<uint32_t *>(nullptr), scan_count,
                                                nullptr))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
    }

    size_t need = kScratchAlign * 2u;
    if ((needs_pat && !AddPatternScratch(need, hp)) ||
        (is_xform && (!AddAligned(need, static_cast<size_t>(n), sizeof(uint32_t)) ||
                      !AddAligned(need, scan_count, sizeof(uint32_t)) ||
                      !AddAligned(need, scan_temp, 1u)))) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }
    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(need), need, device_id);
    if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    StreamSyncGuard guard(stream);
    if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    uint32_t *d_flags = ba.Alloc<uint32_t>(3u);
    auto *d_total_bytes = is_xform ? ba.Alloc<unsigned long long>(1u) : nullptr;
    uint32_t *d_off = is_xform ? ba.Alloc<uint32_t>(static_cast<size_t>(n)) : nullptr;
    uint32_t *d_len = is_xform ? ba.Alloc<uint32_t>(scan_count) : nullptr;
    const size_t temp_alloc = is_xform ? AlignUp(scan_temp == 0u ? kScratchAlign : scan_temp) : 0u;
    void *d_temp = is_xform ? ba.AllocBytes(temp_alloc) : nullptr;
    if (!d_flags || (is_xform && (!d_total_bytes || !d_off || !d_len || !d_temp))) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }

    guard.dirty = true;
    if (HipFail(hipMemsetAsync(d_flags, 0, sizeof(uint32_t) * 3u, stream)) ||
        (is_xform && HipFail(hipMemsetAsync(d_total_bytes, 0, sizeof(unsigned long long), stream)))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    if (needs_pat) {
        const int32_t prc = UploadPattern(hp, ba, stream);
        if (prc != TENZZA_STRING_OK) return prc;
    }

    const uint32_t grid = GridBlocksFor(n);
    const auto *chars = static_cast<const uint8_t *>(str_col->d_data);
    if (is_pred) {
        FlatEvalKernel<kModePred><<<grid, kBlockThreads, 0, stream>>>(
            chars, str_col->d_offs, str_col->d_lens, str_col->d_valid_bits, n, str_col->byte_count,
            op_kind, dst_out->dtype, hp.dev, sp_desc, dst_out->d_data, nullptr, nullptr, nullptr,
            dst_out->d_valid_bits, d_flags, nullptr);
    } else if (IsLenOp(op_kind)) {
        FlatEvalKernel<kModeLen><<<grid, kBlockThreads, 0, stream>>>(
            chars, str_col->d_offs, str_col->d_lens, str_col->d_valid_bits, n, str_col->byte_count,
            op_kind, dst_out->dtype, hp.dev, sp_desc, dst_out->d_data, nullptr, nullptr, nullptr,
            dst_out->d_valid_bits, d_flags, nullptr);
    } else {
        FlatEvalKernel<kModeXform><<<grid, kBlockThreads, 0, stream>>>(
            chars, str_col->d_offs, str_col->d_lens, str_col->d_valid_bits, n, str_col->byte_count,
            op_kind, dst_out->dtype, hp.dev, sp_desc, nullptr, d_off, d_len, dst_out->d_lens,
            dst_out->d_valid_bits, d_flags, d_total_bytes);
    }

    struct HostMeta { uint32_t err, any_null, non_ascii, _pad; unsigned long long total_bytes; };
    auto *hm = reinterpret_cast<HostMeta *>(sc.h_meta());
    hm->total_bytes = 0ULL;
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(&hm->err, d_flags, sizeof(uint32_t) * 3u, hipMemcpyDeviceToHost,
                               stream)) ||
        (is_xform && HipFail(hipMemcpyAsync(&hm->total_bytes, d_total_bytes,
                                            sizeof(unsigned long long), hipMemcpyDeviceToHost,
                                            stream))) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    guard.dirty = false;
    if (hm->err != 0u) return TENZZA_STRING_ERR_INVALID_ARG;
    if (case_mode != 0 && hm->non_ascii != 0u) return TENZZA_STRING_ERR_UNSUPPORTED_OP;

    if (is_xform) {
        const uint64_t total_bytes = static_cast<uint64_t>(hm->total_bytes);
        const int32_t crc = CheckOutCap(total_bytes, n, dst_out);
        if (crc != TENZZA_STRING_OK) return crc;
        guard.dirty = true;
        size_t exec_temp = temp_alloc;
        if (HipFail(tenzza::runtime::prim::ExclusiveSum(d_temp, exec_temp, d_len, dst_out->d_offs,
                                                scan_count, stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        if (total_bytes > 0u) {
            auto *d_chars = static_cast<uint8_t *>(dst_out->d_data);
            if (case_mode == 1) {
                FlatTransformCopyKernel<1><<<grid, kBlockThreads, 0, stream>>>(
                    chars, d_off, dst_out->d_offs, d_len, n, d_chars);
            } else if (case_mode == 2) {
                FlatTransformCopyKernel<2><<<grid, kBlockThreads, 0, stream>>>(
                    chars, d_off, dst_out->d_offs, d_len, n, d_chars);
            } else if (case_mode == 3) {
                FlatTransformCopyKernel<3><<<grid, kBlockThreads, 0, stream>>>(
                    chars, d_off, dst_out->d_offs, d_len, n, d_chars);
            } else if (case_mode == 4) {
                FlatTransformCopyKernel<4><<<grid, kBlockThreads, 0, stream>>>(
                    chars, d_off, dst_out->d_offs, d_len, n, d_chars);
            } else {
                FlatTransformCopyKernel<0><<<grid, kBlockThreads, 0, stream>>>(
                    chars, d_off, dst_out->d_offs, d_len, n, d_chars);
            }
            if (HipFail(hipGetLastError())) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        if (HipFail(hipStreamSynchronize(stream))) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        guard.dirty = false;
        dst_out->byte_count = total_bytes;
    }
    dst_out->row_count = n;
    dst_out->has_nulls = (hm->any_null != 0u) ? 1u : 0u;
    return TENZZA_STRING_OK;
}

// Global dictionary (TENZZA_COL_VARCHAR_DICT) O(|dict|) entry evaluator (codes 0..num_unique).
template <int Mode>
__global__ void GlobalDictEntryKernel(const uint8_t *__restrict__ dict_bytes,
                                      const uint32_t *__restrict__ dict_off,
                                      const uint32_t *__restrict__ dict_len,
                                      uint32_t num_unique, int32_t op_kind,
                                      CompiledPatternDev cp, SliceParamsDev sp_desc,
                                      uint8_t *__restrict__ d_epred,
                                      uint32_t *__restrict__ d_eoff,
                                      uint32_t *__restrict__ d_elen,
                                      uint32_t *__restrict__ d_non_ascii) {
    using ExtraSmem = std::conditional_t<Mode == kModeXform, EmptySmem, FlatSmemPred>;
    __shared__ ExtraSmem smem;
    const uint32_t tid = threadIdx.x;
    const uint64_t *cm_ptr = nullptr;
    if constexpr (Mode == kModePred || Mode == kModeLen) {
        if ((Mode == kModePred || op_kind == TENZZA_STR_OP_STRPOS) &&
            cp.use_shift_and && cp.d_char_mask) {
            smem.cm[tid] = cp.d_char_mask[tid];
            cm_ptr = smem.cm;
        }
        __syncthreads();
    }
    const bool check_case = (Mode == kModeXform) &&
                            (op_kind == TENZZA_STR_OP_LOWER_ASCII ||
                             op_kind == TENZZA_STR_OP_UPPER_ASCII ||
                             op_kind == TENZZA_STR_OP_LOWER_UTF8_BMP ||
                             op_kind == TENZZA_STR_OP_UPPER_UTF8_BMP);
    uint32_t l_non_ascii = 0u;
    const uint64_t num_entries = static_cast<uint64_t>(num_unique) + 1ULL;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t c = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + tid; c < num_entries;
         c += stride) {
        const uint32_t off = (c > 0ULL && dict_off) ? dict_off[c] : 0u;
        const uint32_t len = (c > 0ULL && dict_len) ? dict_len[c] : 0u;
        const uint8_t *ptr = (len > 0u && dict_bytes) ? (dict_bytes + off) : nullptr;
        if constexpr (Mode == kModePred) {
            d_epred[c] = FlatEvalPredicate(op_kind, ptr, len, cp, cm_ptr) ? 1u : 0u;
        } else if constexpr (Mode == kModeLen) {
            uint32_t res = 0u;
            if (op_kind == TENZZA_STR_OP_STRPOS) {
                res = FlatEvalStrpos(ptr, len, cp, cm_ptr);
            } else if (len > 0u && op_kind == TENZZA_STR_OP_LENGTH_UTF8) {
                res = CountUtf8Swar(ptr, len);
            } else {
                res = len;
            }
            d_elen[c] = res;
        } else {
            uint32_t rel = 0u, ol = 0u;
            if (len > 0u) {
                if (check_case) {
                    rel = 0u;
                    if (MeasureCaseFoldFlat(op_kind, ptr, len, ol)) {
                        l_non_ascii = 1u;
                        ol = 0u;
                    }
                } else {
                    FlatTransformSlice(op_kind, ptr, len, sp_desc, rel, ol);
                }
            }
            d_eoff[c] = (ol > 0u) ? (off + rel) : 0u;
            d_elen[c] = ol;
        }
    }
    if constexpr (Mode == kModeXform) {
        if (l_non_ascii && d_non_ascii) atomicOr(d_non_ascii, 1u);
    }
}

// Global dictionary (TENZZA_COL_VARCHAR_DICT) O(N) row broadcast by uint32 code lookup.
template <int Mode>
__global__ void GlobalDictBroadcastKernel(const uint32_t *__restrict__ d_row_codes, uint64_t n,
                                          uint32_t num_unique, int32_t out_dtype,
                                          const uint8_t *__restrict__ d_epred,
                                          const uint32_t *__restrict__ d_eoff,
                                          const uint32_t *__restrict__ d_elen,
                                          void *__restrict__ dst_data,
                                          uint32_t *__restrict__ d_row_off,
                                          uint32_t *__restrict__ d_row_len,
                                          uint32_t *__restrict__ dst_lens,
                                          uint64_t *__restrict__ dst_valid,
                                          uint32_t *__restrict__ d_any_null,
                                          unsigned long long *__restrict__ d_total_bytes) {
    using ExtraSmem = std::conditional_t<Mode == kModeXform, FlatSmemXform, EmptySmem>;
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ ExtraSmem smem;
    const uint32_t tid = threadIdx.x;
    if constexpr (Mode == kModeXform) {
        if (blockIdx.x == 0u && tid == 0u) d_row_len[n] = 0u;
    }
    uint32_t l_null = 0u;
    uint64_t tbytes = 0ULL;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < n; br += stride) {
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        if (row < n) {
            const uint32_t code = d_row_codes[row];
            const bool valid = (code != 0xFFFFFFFFu);
            if (!valid) l_null = 1u;
            else vf = 1u;
            const uint32_t c = (valid && code <= num_unique) ? code : 0u;
            if constexpr (Mode == kModePred) {
                static_cast<uint8_t *>(dst_data)[row] = valid ? d_epred[c] : 0u;
            } else if constexpr (Mode == kModeLen) {
                WriteLenTyped(dst_data, out_dtype, row, valid ? d_elen[c] : 0u);
            } else {
                const uint32_t so = valid ? d_eoff[c] : 0u;
                const uint32_t sl = valid ? d_elen[c] : 0u;
                d_row_off[row] = so;
                d_row_len[row] = sl;
                if (dst_lens) dst_lens[row] = sl;
                tbytes += static_cast<uint64_t>(sl);
            }
        }
        PackBlockValidBits(s_valid, vf, br, n, dst_valid);
    }
    if constexpr (Mode == kModeXform) BlockAccumBytes(smem.bytes, tbytes, d_total_bytes);
    if (l_null) atomicOr(d_any_null, 1u);
}

int32_t EvalVarcharDictCol(const GpuVarcharDictCol &col, int32_t op_kind, HostPreparedPattern &hp,
                           const SliceParamsDev &sp_desc, TenzzaColumnView *dst_out,
                           int32_t device_id) {
    const uint64_t n = col.total_rows;
    if (n == 0u) return HandleEmptyOutput(op_kind, dst_out, device_id);
    if (!col.d_row_codes) return TENZZA_STRING_ERR_INVALID_ARG;
    const bool is_pred = IsPredOp(op_kind), is_len = IsLenOp(op_kind), is_xform = IsXformOp(op_kind);
    const bool needs_pat = NeedsPatternOp(op_kind);
    const int case_mode = CaseFoldModeForOp(op_kind);
    if (!is_xform && !dst_out->d_data) return TENZZA_STRING_ERR_INVALID_ARG;
    if (is_xform && !dst_out->d_offs) return TENZZA_STRING_ERR_INVALID_ARG;

    const size_t dict_entries = static_cast<size_t>(col.num_unique) + 1u;
    size_t scan_count = 0u, scan_temp = 0u;
    if (is_xform) {
        if (n >= static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
            return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;
        }
        scan_count = static_cast<size_t>(n) + 1u;
        if (HipFail(tenzza::runtime::prim::ExclusiveSum(nullptr, scan_temp,
                                                static_cast<const uint32_t *>(nullptr),
                                                static_cast<uint32_t *>(nullptr), scan_count,
                                                nullptr))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
    }

    size_t need = kScratchAlign * 2u;
    if ((needs_pat && !AddPatternScratch(need, hp)) ||
        (is_pred && !AddAligned(need, dict_entries, 1u)) ||
        (is_len && !AddAligned(need, dict_entries, sizeof(uint32_t))) ||
        (is_xform && (!AddAligned(need, dict_entries, sizeof(uint32_t)) ||
                      !AddAligned(need, dict_entries, sizeof(uint32_t)) ||
                      !AddAligned(need, static_cast<size_t>(n), sizeof(uint32_t)) ||
                      !AddAligned(need, scan_count, sizeof(uint32_t)) ||
                      !AddAligned(need, scan_temp, 1u)))) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(need), need, device_id);
    if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    StreamSyncGuard guard(stream);
    if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    uint32_t *d_flags = ba.Alloc<uint32_t>(2u);
    uint32_t *d_any_null = d_flags;
    uint32_t *d_non_ascii = d_flags ? (d_flags + 1u) : nullptr;
    auto *d_total_bytes = is_xform ? ba.Alloc<unsigned long long>(1u) : nullptr;
    uint8_t *d_epred = is_pred ? ba.Alloc<uint8_t>(dict_entries) : nullptr;
    uint32_t *d_eoff = is_xform ? ba.Alloc<uint32_t>(dict_entries) : nullptr;
    uint32_t *d_elen = !is_pred ? ba.Alloc<uint32_t>(dict_entries) : nullptr;
    uint32_t *d_row_off = is_xform ? ba.Alloc<uint32_t>(static_cast<size_t>(n)) : nullptr;
    uint32_t *d_row_len = is_xform ? ba.Alloc<uint32_t>(scan_count) : nullptr;
    const size_t temp_alloc = is_xform ? AlignUp(scan_temp == 0u ? kScratchAlign : scan_temp) : 0u;
    void *d_temp = is_xform ? ba.AllocBytes(temp_alloc) : nullptr;
    if (!d_flags || (is_pred && !d_epred) || (!is_pred && !d_elen) ||
        (is_xform && (!d_total_bytes || !d_eoff || !d_row_off || !d_row_len || !d_temp))) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }

    guard.dirty = true;
    if (HipFail(hipMemsetAsync(d_flags, 0, sizeof(uint32_t) * 2u, stream)) ||
        (is_xform && HipFail(hipMemsetAsync(d_total_bytes, 0, sizeof(unsigned long long), stream)))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    if (needs_pat) {
        const int32_t prc = UploadPattern(hp, ba, stream);
        if (prc != TENZZA_STRING_OK) return prc;
    }

    const uint32_t dict_grid = GridBlocksFor(dict_entries);
    const uint32_t row_grid = GridBlocksFor(n);
    if (is_pred) {
        GlobalDictEntryKernel<kModePred><<<dict_grid, kBlockThreads, 0, stream>>>(
            col.d_dict_bytes, col.d_dict_off, col.d_dict_len, col.num_unique, op_kind, hp.dev,
            sp_desc, d_epred, nullptr, nullptr, nullptr);
        GlobalDictBroadcastKernel<kModePred><<<row_grid, kBlockThreads, 0, stream>>>(
            col.d_row_codes, n, col.num_unique, dst_out->dtype, d_epred, nullptr, nullptr,
            dst_out->d_data, nullptr, nullptr, nullptr, dst_out->d_valid_bits, d_any_null, nullptr);
    } else if (is_len) {
        GlobalDictEntryKernel<kModeLen><<<dict_grid, kBlockThreads, 0, stream>>>(
            col.d_dict_bytes, col.d_dict_off, col.d_dict_len, col.num_unique, op_kind, hp.dev,
            sp_desc, nullptr, nullptr, d_elen, nullptr);
        GlobalDictBroadcastKernel<kModeLen><<<row_grid, kBlockThreads, 0, stream>>>(
            col.d_row_codes, n, col.num_unique, dst_out->dtype, nullptr, nullptr, d_elen,
            dst_out->d_data, nullptr, nullptr, nullptr, dst_out->d_valid_bits, d_any_null, nullptr);
    } else {
        GlobalDictEntryKernel<kModeXform><<<dict_grid, kBlockThreads, 0, stream>>>(
            col.d_dict_bytes, col.d_dict_off, col.d_dict_len, col.num_unique, op_kind, hp.dev,
            sp_desc, nullptr, d_eoff, d_elen, d_non_ascii);
        GlobalDictBroadcastKernel<kModeXform><<<row_grid, kBlockThreads, 0, stream>>>(
            col.d_row_codes, n, col.num_unique, dst_out->dtype, nullptr, d_eoff, d_elen, nullptr,
            d_row_off, d_row_len, dst_out->d_lens, dst_out->d_valid_bits, d_any_null,
            d_total_bytes);
    }

    struct XMeta { uint32_t any_null, non_ascii; unsigned long long total_bytes; };
    auto *hm = reinterpret_cast<XMeta *>(sc.h_meta());
    hm->total_bytes = 0ULL;
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(&hm->any_null, d_flags, sizeof(uint32_t) * 2u, hipMemcpyDeviceToHost,
                               stream)) ||
        (is_xform && HipFail(hipMemcpyAsync(&hm->total_bytes, d_total_bytes,
                                            sizeof(unsigned long long), hipMemcpyDeviceToHost,
                                            stream))) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    guard.dirty = false;
    if (case_mode != 0 && hm->non_ascii != 0u) return TENZZA_STRING_ERR_UNSUPPORTED_OP;

    if (is_xform) {
        const uint64_t total_bytes = static_cast<uint64_t>(hm->total_bytes);
        const int32_t crc = CheckOutCap(total_bytes, n, dst_out);
        if (crc != TENZZA_STRING_OK) return crc;
        guard.dirty = true;
        size_t exec_temp = temp_alloc;
        if (HipFail(tenzza::runtime::prim::ExclusiveSum(d_temp, exec_temp, d_row_len, dst_out->d_offs,
                                                scan_count, stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        if (total_bytes > 0u) {
            auto *d_chars = static_cast<uint8_t *>(dst_out->d_data);
            if (case_mode == 1) {
                FlatTransformCopyKernel<1><<<row_grid, kBlockThreads, 0, stream>>>(
                    col.d_dict_bytes, d_row_off, dst_out->d_offs, d_row_len, n, d_chars);
            } else if (case_mode == 2) {
                FlatTransformCopyKernel<2><<<row_grid, kBlockThreads, 0, stream>>>(
                    col.d_dict_bytes, d_row_off, dst_out->d_offs, d_row_len, n, d_chars);
            } else if (case_mode == 3) {
                FlatTransformCopyKernel<3><<<row_grid, kBlockThreads, 0, stream>>>(
                    col.d_dict_bytes, d_row_off, dst_out->d_offs, d_row_len, n, d_chars);
            } else if (case_mode == 4) {
                FlatTransformCopyKernel<4><<<row_grid, kBlockThreads, 0, stream>>>(
                    col.d_dict_bytes, d_row_off, dst_out->d_offs, d_row_len, n, d_chars);
            } else {
                FlatTransformCopyKernel<0><<<row_grid, kBlockThreads, 0, stream>>>(
                    col.d_dict_bytes, d_row_off, dst_out->d_offs, d_row_len, n, d_chars);
            }
            if (HipFail(hipGetLastError())) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        if (HipFail(hipStreamSynchronize(stream))) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        guard.dirty = false;
        dst_out->byte_count = total_bytes;
    }

    dst_out->row_count = n;
    dst_out->has_nulls = (hm->any_null != 0u) ? 1u : 0u;
    return TENZZA_STRING_OK;
}

} // namespace

int32_t EvalNativeCompEmptyPred(const GpuVarcharNativeCompCol &col, bool want_non_empty,
                                bool direct_bitmask_mode, TenzzaColumnView *dst_out,
                                int32_t device_id) {
    const uint64_t n = col.total_rows;
    const uint64_t nw = (n + 63ULL) >> 6u;
    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST, kScratchAlign,
                                                   device_id);
    if (!sc) return TENZZA_STRING_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    StreamSyncGuard guard(stream);
    if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    guard.dirty = true;

    const bool stats_valid = (col.empty_rows <= n) && (col.null_rows <= n - col.empty_rows);
    const uint64_t non_empty_rows = stats_valid ? (n - col.empty_rows - col.null_rows) : 0ULL;
    const uint64_t match_rows = want_non_empty ? non_empty_rows : col.empty_rows;
    const uint8_t col_has_empty_u8 = (!stats_valid || col.empty_rows > 0ULL) ? 1u : 0u;

    auto fill_all_ones_bits = [&](uint64_t *d_bits) -> bool {
        if (nw > 1ULL &&
            HipFail(hipMemsetAsync(d_bits, 0xFF, static_cast<size_t>(nw - 1ULL) * sizeof(uint64_t),
                                   stream))) {
            return false;
        }
        const uint64_t tail_rem = n & 63ULL;
        const uint64_t last_word = (tail_rem == 0ULL) ? ~0ULL : ((1ULL << tail_rem) - 1ULL);
        *reinterpret_cast<uint64_t *>(sc.h_meta()) = last_word;
        return !HipFail(hipMemcpyAsync(d_bits + (nw - 1ULL), sc.h_meta(), sizeof(uint64_t),
                                       hipMemcpyHostToDevice, stream));
    };

#if defined(TENZZA_GPU_BACKEND_CUDA)
    const uint64_t total_groups = (nw + 7ULL) >> 3u;
    const uint32_t grid = static_cast<uint32_t>(
        total_groups > kMaxGridBlocks ? kMaxGridBlocks : total_groups);
#else
    const uint32_t grid = GridBlocksFor(nw);
#endif
    const NativeS1View nv = MakeNativeS1View(col);

    if (direct_bitmask_mode) {
        if (stats_valid && match_rows == 0ULL) {
            if (HipFail(hipMemsetAsync(dst_out->d_valid_bits, 0,
                                       static_cast<size_t>(nw) * sizeof(uint64_t), stream))) {
                return TENZZA_STRING_ERR_KERNEL_LAUNCH;
            }
        } else if (stats_valid && match_rows == n) {
            if (!fill_all_ones_bits(dst_out->d_valid_bits)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        } else if (want_non_empty) {
            VNativeEmptyPredBitmaskKernel<true><<<grid, kBlockThreads, 0, stream>>>(
                nv, n, col_has_empty_u8, dst_out->d_valid_bits);
        } else {
            VNativeEmptyPredBitmaskKernel<false><<<grid, kBlockThreads, 0, stream>>>(
                nv, n, col_has_empty_u8, dst_out->d_valid_bits);
        }
        if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        guard.dirty = false;
        dst_out->row_count = n;
        dst_out->has_nulls = 0u;
        return TENZZA_STRING_OK;
    }

    auto *dst_u8 = static_cast<uint8_t *>(dst_out->d_data);
    if (stats_valid && col.null_rows == n) {
        if (HipFail(hipMemsetAsync(dst_u8, 0, static_cast<size_t>(n), stream)) ||
            (dst_out->d_valid_bits &&
             HipFail(hipMemsetAsync(dst_out->d_valid_bits, 0,
                                    static_cast<size_t>(nw) * sizeof(uint64_t), stream)))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
    } else if (stats_valid && col.null_rows == 0ULL && (match_rows == 0ULL || match_rows == n)) {
        if (HipFail(hipMemsetAsync(dst_u8, (match_rows == n) ? 1 : 0, static_cast<size_t>(n),
                                   stream)) ||
            (dst_out->d_valid_bits && !fill_all_ones_bits(dst_out->d_valid_bits))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
    } else if (want_non_empty) {
        VNativeEmptyPredBoolKernel<true><<<grid, kBlockThreads, 0, stream>>>(
            nv, n, col_has_empty_u8, dst_u8, dst_out->d_valid_bits);
    } else {
        VNativeEmptyPredBoolKernel<false><<<grid, kBlockThreads, 0, stream>>>(
            nv, n, col_has_empty_u8, dst_u8, dst_out->d_valid_bits);
    }
    if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    guard.dirty = false;
    dst_out->row_count = n;
    dst_out->has_nulls =
        (stats_valid ? (col.null_rows > 0ULL) : (col.null_rows > 0ULL || col.has_null)) ? 1u : 0u;
    return TENZZA_STRING_OK;
}

} // namespace tenzza::string::s1

extern "C" {

uint32_t tenzza_string_abi_version(void) { return TENZZA_STRING_ABI_VERSION; }

int32_t tenzza_string_eval_compressed_capture(const TenzzaColumnView *str_col, int32_t op_kind,
                                       const TenzzaLikePatternDesc *pattern_or_null,
                                       const TenzzaStringSliceDesc *slice_or_null,
                                       const TenzzaDelimitedCaptureSpec *capture_spec,
                                       TenzzaColumnView *dst_out, int32_t device_id) {
    using namespace tenzza::string::s1;
    if ((pattern_or_null && pattern_or_null->collation_is_non_binary != 0u) ||
        (slice_or_null && slice_or_null->collation_is_non_binary != 0u)) {
        return TENZZA_STRING_ERR_NON_BINARY_COLLATION;
    }
    if (!str_col || !dst_out || str_col->dtype != TENZZA_DTYPE_VARCHAR ||
        dst_out->storage_kind != TENZZA_STORAGE_FLAT) {
        return TENZZA_STRING_ERR_INVALID_ARG;
    }
    const bool is_pred = IsPredOp(op_kind), is_len = IsLenOp(op_kind), is_xform = IsXformOp(op_kind);
    if (!is_pred && !is_len && !is_xform) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
    if ((is_pred && dst_out->dtype != TENZZA_DTYPE_BOOL && dst_out->dtype != TENZZA_DTYPE_U8) ||
        (is_len && !IsLenDType(dst_out->dtype)) ||
        (is_xform && dst_out->dtype != TENZZA_DTYPE_VARCHAR)) {
        return TENZZA_STRING_ERR_INVALID_ARG;
    }

    HostPreparedPattern hp;
    if (NeedsPatternOp(op_kind)) {
        const int32_t prc = PreparePatternHost(op_kind, pattern_or_null, hp);
        if (prc != TENZZA_STRING_OK) return prc;
    }
    SliceParamsDev sp_desc{};
    if (is_xform) {
        const int32_t src =
            BuildSliceParams(op_kind, pattern_or_null, slice_or_null, capture_spec, sp_desc);
        if (src != TENZZA_STRING_OK) return src;
    }
    const int32_t drc = ValidateDevice(device_id);
    if (drc != TENZZA_STRING_OK) return drc;

    if (str_col->storage_kind == TENZZA_STORAGE_FLAT) {
        return EvalFlatView(str_col, op_kind, hp, sp_desc, dst_out, device_id);
    }
    if (str_col->storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT) {
        ScopedMaterializedFlatS1 mat(device_id);
        const int32_t mrc = mat.Materialize(str_col);
        if (mrc != TENZZA_STRING_OK) return mrc;
        return EvalFlatView(&mat.view, op_kind, hp, sp_desc, dst_out, device_id);
    }
    if (str_col->storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF ||
        str_col->storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF) {
        TenzzaColKey key{str_col->store_table_hash,
                   (str_col->store_table_rows != 0u) ? str_col->store_table_rows : str_col->row_count,
                   str_col->store_col_idx, 0u};
        auto entry = tenzza::storage::internal::Store().Find(key);
        if (!entry) return TENZZA_STRING_ERR_INVALID_ARG;
        if (entry->layout == TENZZA_COL_VARCHAR_NATIVE_COMP && entry->vnative) {
            if (str_col->row_count != 0u && str_col->row_count != entry->vnative->total_rows) {
                return TENZZA_STRING_ERR_INVALID_ARG;
            }
            return EvalNativeCompCol(*entry->vnative, op_kind, hp, sp_desc, dst_out, device_id);
        }
        if (entry->layout == TENZZA_COL_VARCHAR_DICT && entry->vdict) {
            if (str_col->row_count != 0u && str_col->row_count != entry->vdict->total_rows) {
                return TENZZA_STRING_ERR_INVALID_ARG;
            }
            return EvalVarcharDictCol(*entry->vdict, op_kind, hp, sp_desc, dst_out, device_id);
        }
        return TENZZA_STRING_ERR_INVALID_ARG;
    }
    return TENZZA_STRING_ERR_INVALID_ARG;
}

int32_t tenzza_string_eval_compressed(const TenzzaColumnView *str_col, int32_t op_kind,
                                       const TenzzaLikePatternDesc *pattern_or_null,
                                       const TenzzaStringSliceDesc *slice_or_null,
                                       TenzzaColumnView *dst_out, int32_t device_id) {
    return tenzza_string_eval_compressed_capture(str_col, op_kind, pattern_or_null, slice_or_null,
                                          nullptr, dst_out, device_id);
}

} // extern "C"
