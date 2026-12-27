// SPDX-License-Identifier: Apache-2.0
// Extended GPU String Slicing, Indexing, Split Position, Parse-Path List Extractors,
// Regexp Escape, To-Base, SHA-1, and Unbin (CUDA & AMD ROCm HIP portable).
#pragma once

#include "string/string_extended_ops_common.hpp"
#define TENZZA_DICT_TRANSFORMS_CORE_ONLY 1
#include "string/string_dict_transforms.hpp"
#undef TENZZA_DICT_TRANSFORMS_CORE_ONLY
#include "runtime/duckdb_semantics.hpp"

namespace tenzza::string::ext {
namespace r8_slice_enc {

constexpr uint32_t kR8FlagInvalidInput = 8u; // Maps to dst_out->has_nulls = 3u (InvalidInputException)

__device__ __forceinline__ bool IsUtf8LeadDev(uint8_t b) {
    return (b & 0xC0u) != 0x80u;
}

__device__ __forceinline__ uint32_t CountUtf8CodepointsDev(const uint8_t *p, uint32_t len) {
    uint32_t cnt = 0u;
    for (uint32_t i = 0u; i < len; ++i) {
        if (IsUtf8LeadDev(p[i])) ++cnt;
    }
    return cnt;
}

// Computes exact byte slice [rel_off, rel_off + out_len) for DuckDB array_slice(str, begin, end).
__device__ __forceinline__ void ComputeArraySliceUtf8Dev(const uint8_t *p, uint32_t len,
                                                         bool begin_empty, int64_t begin_val,
                                                         bool end_empty, int64_t end_val,
                                                         uint32_t &rel_off, uint32_t &out_len) {
    rel_off = 0u;
    out_len = 0u;
    if (len == 0u) return;
    const uint32_t cp_len = CountUtf8CodepointsDev(p, len);
    if (cp_len == 0u) return;
    const int64_t L = static_cast<int64_t>(cp_len);

    int64_t b = 1LL;
    if (!begin_empty) {
        if (begin_val < -L) b = 1LL;
        else if (begin_val < 0LL) b = L + begin_val + 1LL;
        else if (begin_val == 0LL) b = 1LL;
        else b = begin_val;
    }
    int64_t e = L;
    if (!end_empty) {
        if (end_val < -L) e = 0LL;
        else if (end_val < 0LL) e = L + end_val + 1LL;
        else if (end_val > L) e = L;
        else e = end_val;
    }
    if (b > e || b > L || e < 1LL) return;

    const uint32_t start_cp = static_cast<uint32_t>(b - 1LL);
    const uint32_t end_cp = static_cast<uint32_t>(e); // exclusive 0-based
    uint32_t cur_cp = 0u;
    uint32_t start_byte = len;
    uint32_t end_byte = len;
    for (uint32_t i = 0u; i < len; ++i) {
        if (IsUtf8LeadDev(p[i])) {
            if (cur_cp == start_cp) start_byte = i;
            if (cur_cp == end_cp) {
                end_byte = i;
                break;
            }
            ++cur_cp;
        }
    }
    if (start_byte < end_byte) {
        rel_off = start_byte;
        out_len = end_byte - start_byte;
    }
}

// Computes exact byte slice for DuckDB array_extract(str, idx) (1-based UTF-8 codepoint).
__device__ __forceinline__ void ComputeArrayExtractUtf8Dev(const uint8_t *p, uint32_t len,
                                                           int64_t idx_val, uint32_t &rel_off,
                                                           uint32_t &out_len) {
    rel_off = 0u;
    out_len = 0u;
    if (len == 0u || idx_val == 0LL) return;
    const uint32_t cp_len = CountUtf8CodepointsDev(p, len);
    const int64_t L = static_cast<int64_t>(cp_len);
    int64_t target = -1LL;
    if (idx_val > 0LL) {
        if (idx_val > L) return;
        target = idx_val - 1LL;
    } else {
        if (idx_val < -L) return;
        target = L + idx_val;
        if (target < 0LL || target >= L) return;
    }
    const uint32_t tgt = static_cast<uint32_t>(target);
    uint32_t cur_cp = 0u;
    uint32_t start_byte = len;
    for (uint32_t i = 0u; i < len; ++i) {
        if (IsUtf8LeadDev(p[i])) {
            if (cur_cp == tgt) {
                start_byte = i;
                uint32_t end_byte = i + 1u;
                while (end_byte < len && !IsUtf8LeadDev(p[end_byte])) ++end_byte;
                rel_off = start_byte;
                out_len = end_byte - start_byte;
                return;
            }
            ++cur_cp;
        }
    }
}

template <bool SrcFsst>
__global__ void ArraySliceStrMeasureKernel(ExtStrInputDev src, DynIntInputDev beg_in,
                                           DynIntInputDev end_in, uint32_t flags_mask,
                                           const uint64_t *__restrict__ d_fb, uint64_t row_count,
                                           uint32_t *__restrict__ d_rel_off,
                                           uint32_t *__restrict__ d_row_len,
                                           uint32_t *__restrict__ dst_offsets,
                                           uint64_t *__restrict__ dst_valid,
                                           uint32_t *__restrict__ d_flags,
                                           unsigned long long *__restrict__ d_total_bytes) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ uint64_t s_bytes[kBlockThreads];
    __shared__ BlockVNativeSegCache s_src_cache;
    const uint32_t tid = threadIdx.x;
    if (blockIdx.x == 0u && tid == 0u) dst_offsets[0] = 0u;
    const bool beg_empty = (flags_mask & 1u) != 0u;
    const bool end_empty = (flags_mask & 2u) != 0u;
    const bool is_extract = (flags_mask & 4u) != 0u;
    uint32_t l_null = 0u, l_err = 0u;
    uint64_t tbytes = 0ULL;
    const bool cache_src = (src.row_count > 1ULL);
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        if (cache_src) LoadBlockVNativeSegCache(src, br, row_count, s_src_cache);
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        uint32_t rel_off = 0u, out_len = 0u;
        if (row < row_count) {
            const bool active = (d_fb == nullptr) || tenzza::runtime::prim::BitmaskRowValid(d_fb, row);
            ExtStrRowRawOrFsst sp{};
            int64_t bval = 1LL, eval = 0LL;
            bool bhi = false, ehi = false;
            const bool b_ok = beg_empty || ReadDynIntRowDev(beg_in, row, bval, bhi);
            const bool e_ok = is_extract || end_empty || ReadDynIntRowDev(end_in, row, eval, ehi);
            if (!active || !b_ok || !e_ok ||
                !ReadExtStrRowSpanCachedDev(src, row, cache_src ? &s_src_cache : nullptr, sp)) {
                l_null = 1u;
            } else {
                vf = 1u;
                if (bhi) bval = kDynI64Max;
                if (ehi) eval = kDynI64Max;
                uint8_t sbuf[SrcFsst ? kFsstStackBufBytes : 1u];
                const uint8_t *ptr = nullptr;
                uint32_t slen = 0u;
                if (!DecodeRawOrFsstToBufDev(sp, SrcFsst ? sbuf : nullptr,
                                             SrcFsst ? kFsstStackBufBytes : 0u, ptr, slen)) {
                    l_err |= kExtFlagUnsup;
                } else if (is_extract) {
                    ComputeArrayExtractUtf8Dev(ptr, slen, bval, rel_off, out_len);
                } else {
                    ComputeArraySliceUtf8Dev(ptr, slen, beg_empty, bval, end_empty, eval, rel_off,
                                             out_len);
                }
            }
            d_rel_off[row] = rel_off;
            d_row_len[row] = out_len;
            tbytes += static_cast<uint64_t>(out_len);
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }
    BlockAccumBytes(s_bytes, tbytes, d_total_bytes);
    if (l_null) atomicOr(&d_flags[0], 1u);
    if (l_err) atomicOr(&d_flags[1], l_err);
}

// ---------------------------------------------------------------------------
// 2. list_position(string_split(s, d), needle) -> 1-based I64 (NULL if absent)
// ---------------------------------------------------------------------------

__device__ __forceinline__ int64_t SplitPositionDev(const uint8_t *s, uint32_t slen,
                                                    bool d_is_null, const uint8_t *d, uint32_t dlen,
                                                    const uint8_t *ndl, uint32_t nlen) {
    // A NULL delimiter leaves the source intact. The empty delimiter splits UTF-8 codepoints.
    if (d_is_null) return (slen == nlen && (slen == 0u || BytesEqDev(s, ndl, slen))) ? 1LL : 0LL;
    if (dlen == 0u) {
        if (slen == 0u) return (nlen == 0u) ? 1LL : 0LL;
        int64_t idx = 1LL;
        uint32_t pos = 0u;
        while (pos < slen) {
            uint32_t end = pos + 1u;
            while (end < slen && !IsUtf8LeadDev(s[end])) ++end;
            const uint32_t clen = end - pos;
            if (clen == nlen) {
                bool eq = true;
                for (uint32_t k = 0u; k < nlen; ++k) {
                    if (s[pos + k] != ndl[k]) { eq = false; break; }
                }
                if (eq) return idx;
            }
            pos = end;
            ++idx;
        }
        return 0LL;
    }
    int64_t idx = 1LL;
    uint32_t tok_start = 0u;
    uint32_t pos = 0u;
    while (pos + dlen <= slen) {
        bool match = true;
        for (uint32_t k = 0u; k < dlen; ++k) {
            if (s[pos + k] != d[k]) { match = false; break; }
        }
        if (match) {
            const uint32_t tlen = pos - tok_start;
            if (tlen == nlen) {
                bool eq = true;
                for (uint32_t k = 0u; k < nlen; ++k) {
                    if (s[tok_start + k] != ndl[k]) { eq = false; break; }
                }
                if (eq) return idx;
            }
            pos += dlen;
            tok_start = pos;
            ++idx;
        } else {
            ++pos;
        }
    }
    const uint32_t tail_len = slen - tok_start;
    if (tail_len == nlen) {
        bool eq = true;
        for (uint32_t k = 0u; k < nlen; ++k) {
            if (s[tok_start + k] != ndl[k]) { eq = false; break; }
        }
        if (eq) return idx;
    }
    return 0LL;
}

template <bool AnyFsst>
__global__ void SplitPositionKernel(ExtStrInputDev s0, ExtStrInputDev s1, ExtStrInputDev s2,
                                    const uint64_t *__restrict__ d_fb, uint64_t row_count,
                                    int64_t *__restrict__ dst_i64,
                                    uint64_t *__restrict__ dst_valid,
                                    uint32_t *__restrict__ d_flags) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    uint32_t l_null = 0u, l_err = 0u;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        int64_t pos_out = 0LL;
        if (row < row_count) {
            const bool active = (d_fb == nullptr) || tenzza::runtime::prim::BitmaskRowValid(d_fb, row);
            ExtStrRowRawOrFsst sp0{}, sp1{}, sp2{};
            if (!active || !ReadExtStrRowSpanCachedDev(s0, row, nullptr, sp0) ||
                !ReadExtStrRowSpanCachedDev(s2, row, nullptr, sp2)) {
                l_null = 1u;
            } else {
                const bool d_ok = ReadExtStrRowSpanCachedDev(s1, row, nullptr, sp1);
                uint8_t b0[AnyFsst ? kDynFsstStackBuf : 1u];
                uint8_t b1[AnyFsst ? 256u : 1u];
                uint8_t b2[AnyFsst ? 512u : 1u];
                const uint8_t *p0 = nullptr, *p1 = nullptr, *p2 = nullptr;
                uint32_t l0 = 0u, l1 = 0u, l2 = 0u;
                if (!DecodeRawOrFsstToBufDev(sp0, AnyFsst ? b0 : nullptr,
                                             AnyFsst ? kDynFsstStackBuf : 0u, p0, l0) ||
                    (d_ok && !DecodeRawOrFsstToBufDev(sp1, AnyFsst ? b1 : nullptr,
                                                      AnyFsst ? 256u : 0u, p1, l1)) ||
                    !DecodeRawOrFsstToBufDev(sp2, AnyFsst ? b2 : nullptr,
                                             AnyFsst ? 512u : 0u, p2, l2)) {
                    l_err |= kExtFlagUnsup;
                    l_null = 1u;
                } else {
                    pos_out = SplitPositionDev(p0, l0, !d_ok, p1, l1, p2, l2);
                    if (pos_out > 0LL) vf = 1u;
                    else l_null = 1u; // DuckDB list_position returns NULL when element is absent.
                }
            }
            dst_i64[row] = pos_out;
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }
    if (l_null) atomicOr(&d_flags[0], 1u);
    if (l_err) atomicOr(&d_flags[1], l_err);
}

// ---------------------------------------------------------------------------
// 3. parse_path(s[, sep]) fused list ops: len / [idx] / first / last
// ---------------------------------------------------------------------------

__device__ __forceinline__ bool IsPathSepR8Dev(uint8_t c, uint32_t sep_kind) {
    if (sep_kind == 1u) return c == '/';
    if (sep_kind == 2u) return c == '\\';
    return c == '/' || c == '\\';
}

__device__ __forceinline__ uint32_t CountParsePathPartsDev(const uint8_t *p, uint32_t len,
                                                           uint32_t sep_kind) {
    if (len == 0u) return 0u;
    uint32_t count = 0u;
    uint32_t i = 0u;
    if (IsPathSepR8Dev(p[0], sep_kind)) {
        count = 1u;
        while (i < len && IsPathSepR8Dev(p[i], sep_kind)) ++i;
    }
    while (i < len) {
        ++count;
        while (i < len && !IsPathSepR8Dev(p[i], sep_kind)) ++i;
        while (i < len && IsPathSepR8Dev(p[i], sep_kind)) ++i;
    }
    return count;
}

__device__ __forceinline__ bool ExtractParsePathPartDev(const uint8_t *p, uint32_t len,
                                                        uint32_t sep_kind, int64_t idx_1based,
                                                        uint32_t &rel_off, uint32_t &out_len) {
    rel_off = 0u;
    out_len = 0u;
    if (len == 0u || idx_1based == 0LL) return false;
    const uint32_t nparts = CountParsePathPartsDev(p, len, sep_kind);
    if (nparts == 0u) return false;
    const int64_t N = static_cast<int64_t>(nparts);
    int64_t tgt = -1LL;
    if (idx_1based > 0LL) {
        if (idx_1based > N) return false;
        tgt = idx_1based - 1LL;
    } else {
        if (idx_1based < -N) return false;
        tgt = N + idx_1based;
        if (tgt < 0LL || tgt >= N) return false;
    }
    uint32_t cur = 0u;
    uint32_t i = 0u;
    if (IsPathSepR8Dev(p[0], sep_kind)) {
        if (cur == static_cast<uint32_t>(tgt)) {
            rel_off = 0u;
            out_len = 1u;
            return true;
        }
        ++cur;
        while (i < len && IsPathSepR8Dev(p[i], sep_kind)) ++i;
    }
    while (i < len) {
        const uint32_t start = i;
        while (i < len && !IsPathSepR8Dev(p[i], sep_kind)) ++i;
        if (cur == static_cast<uint32_t>(tgt)) {
            rel_off = start;
            out_len = i - start;
            return true;
        }
        ++cur;
        while (i < len && IsPathSepR8Dev(p[i], sep_kind)) ++i;
    }
    return false;
}

__device__ __forceinline__ uint32_t CountParsePathPartsFsstDev(const ExtStrRowRawOrFsst &sp,
                                                               uint32_t sep_kind) {
    if (!sp.is_fsst) return CountParsePathPartsDev(sp.ptr, sp.len, sep_kind);
    ExtFsstCursor cur{};
    uint8_t b = 0u;
    if (!cur.NextByte(sp.ptr, sp.len, sp.fsst_syms, sp.fsst_slens, b)) return 0u;
    uint32_t count = 1u;
    bool in_sep = IsPathSepR8Dev(b, sep_kind);
    while (cur.NextByte(sp.ptr, sp.len, sp.fsst_syms, sp.fsst_slens, b)) {
        const bool is_s = IsPathSepR8Dev(b, sep_kind);
        if (in_sep && !is_s) ++count;
        in_sep = is_s;
    }
    return count;
}

struct ParsePathLenDictOp {
    uint32_t sep_kind;
    __device__ __forceinline__ bool operator()(const ExtStrRowRawOrFsst &sp, int64_t &out_v,
                                               uint8_t & /*err_m*/) const {
        out_v = static_cast<int64_t>(CountParsePathPartsFsstDev(sp, sep_kind));
        return true;
    }
};

template <bool SrcFsst>
__global__ void ParsePathLenKernel(ExtStrInputDev src, uint32_t sep_kind,
                                   const uint64_t *__restrict__ d_fb, uint64_t row_count,
                                   int64_t *__restrict__ dst_i64, uint64_t *__restrict__ dst_valid,
                                   uint32_t *__restrict__ d_flags) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ BlockVNativeSegCache s_src_cache;
    const uint32_t tid = threadIdx.x;
    uint32_t l_null = 0u, l_err = 0u;
    const bool cache_src = (src.row_count > 1ULL);
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        if (cache_src) LoadBlockVNativeSegCache(src, br, row_count, s_src_cache);
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        int64_t cnt = 0LL;
        if (row < row_count) {
            const bool active = (d_fb == nullptr) || tenzza::runtime::prim::BitmaskRowValid(d_fb, row);
            ExtStrRowRawOrFsst sp{};
            if (!active || !ReadExtStrRowSpanCachedDev(src, row, cache_src ? &s_src_cache : nullptr, sp)) {
                l_null = 1u;
            } else {
                uint8_t sbuf[SrcFsst ? kFsstStackBufBytes : 1u];
                const uint8_t *ptr = nullptr;
                uint32_t slen = 0u;
                if (!DecodeRawOrFsstToBufDev(sp, SrcFsst ? sbuf : nullptr,
                                             SrcFsst ? kFsstStackBufBytes : 0u, ptr, slen)) {
                    l_err |= kExtFlagUnsup;
                    l_null = 1u;
                } else {
                    cnt = static_cast<int64_t>(CountParsePathPartsDev(ptr, slen, sep_kind));
                    vf = 1u;
                }
            }
            dst_i64[row] = cnt;
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }
    if (l_null) atomicOr(&d_flags[0], 1u);
    if (l_err) atomicOr(&d_flags[1], l_err);
}

template <bool SrcFsst>
__global__ void ParsePathExtractMeasureKernel(ExtStrInputDev src, DynIntInputDev idx_in,
                                              uint32_t op_kind, uint32_t sep_kind,
                                              const uint64_t *__restrict__ d_fb, uint64_t row_count,
                                              uint32_t *__restrict__ d_rel_off,
                                              uint32_t *__restrict__ d_row_len,
                                              uint32_t *__restrict__ dst_offsets,
                                              uint64_t *__restrict__ dst_valid,
                                              uint32_t *__restrict__ d_flags,
                                              unsigned long long *__restrict__ d_total_bytes) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ uint64_t s_bytes[kBlockThreads];
    __shared__ BlockVNativeSegCache s_src_cache;
    const uint32_t tid = threadIdx.x;
    if (blockIdx.x == 0u && tid == 0u) dst_offsets[0] = 0u;
    uint32_t l_null = 0u, l_err = 0u;
    uint64_t tbytes = 0ULL;
    const bool cache_src = (src.row_count > 1ULL);
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        if (cache_src) LoadBlockVNativeSegCache(src, br, row_count, s_src_cache);
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        uint32_t rel_off = 0u, out_len = 0u;
        if (row < row_count) {
            const bool active = (d_fb == nullptr) || tenzza::runtime::prim::BitmaskRowValid(d_fb, row);
            ExtStrRowRawOrFsst sp{};
            int64_t idx_val = (op_kind == 2u) ? 1LL : ((op_kind == 3u) ? -1LL : 0LL);
            bool hi_ovf = false;
            const bool idx_ok = (op_kind != 1u) || ReadDynIntRowDev(idx_in, row, idx_val, hi_ovf);
            if (!active || !idx_ok || hi_ovf ||
                !ReadExtStrRowSpanCachedDev(src, row, cache_src ? &s_src_cache : nullptr, sp)) {
                l_null = 1u;
            } else {
                uint8_t sbuf[SrcFsst ? kFsstStackBufBytes : 1u];
                const uint8_t *ptr = nullptr;
                uint32_t slen = 0u;
                if (!DecodeRawOrFsstToBufDev(sp, SrcFsst ? sbuf : nullptr,
                                             SrcFsst ? kFsstStackBufBytes : 0u, ptr, slen)) {
                    l_err |= kExtFlagUnsup;
                    l_null = 1u;
                } else if (ExtractParsePathPartDev(ptr, slen, sep_kind, idx_val, rel_off, out_len)) {
                    vf = 1u;
                } else {
                    l_null = 1u;
                }
            }
            d_rel_off[row] = rel_off;
            d_row_len[row] = out_len;
            tbytes += static_cast<uint64_t>(out_len);
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }
    BlockAccumBytes(s_bytes, tbytes, d_total_bytes);
    if (l_null) atomicOr(&d_flags[0], 1u);
    if (l_err) atomicOr(&d_flags[1], l_err);
}

// ---------------------------------------------------------------------------
// 4. REGEXP_ESCAPE (exact RE2::QuoteMeta) & UNBIN (FromBinaryOperator)
// ---------------------------------------------------------------------------

__device__ __forceinline__ bool NeedsRe2QuoteMetaDev(uint8_t c) {
    if (c >= 0x80u) return false;
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_') {
        return false;
    }
    return true;
}

template <bool SrcFsst>
__global__ void RegexpEscapeOrUnbinMeasureKernel(ExtStrInputDev src, uint8_t is_unbin,
                                                 const uint64_t *__restrict__ d_fb,
                                                 uint64_t row_count,
                                                 uint32_t *__restrict__ d_row_len,
                                                 uint32_t *__restrict__ dst_offsets,
                                                 uint64_t *__restrict__ dst_valid,
                                                 uint32_t *__restrict__ d_flags,
                                                 unsigned long long *__restrict__ d_total_bytes) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ uint64_t s_bytes[kBlockThreads];
    __shared__ BlockVNativeSegCache s_src_cache;
    const uint32_t tid = threadIdx.x;
    if (blockIdx.x == 0u && tid == 0u) dst_offsets[0] = 0u;
    uint32_t l_null = 0u, l_err = 0u;
    uint64_t tbytes = 0ULL;
    const bool cache_src = (src.row_count > 1ULL);
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        if (cache_src) LoadBlockVNativeSegCache(src, br, row_count, s_src_cache);
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        uint32_t out_len = 0u;
        if (row < row_count) {
            const bool active = (d_fb == nullptr) || tenzza::runtime::prim::BitmaskRowValid(d_fb, row);
            ExtStrRowRawOrFsst sp{};
            if (!active || !ReadExtStrRowSpanCachedDev(src, row, cache_src ? &s_src_cache : nullptr, sp)) {
                l_null = 1u;
            } else {
                vf = 1u;
                uint8_t sbuf[SrcFsst ? kFsstStackBufBytes : 1u];
                const uint8_t *ptr = nullptr;
                uint32_t slen = 0u;
                if (!DecodeRawOrFsstToBufDev(sp, SrcFsst ? sbuf : nullptr,
                                             SrcFsst ? kFsstStackBufBytes : 0u, ptr, slen)) {
                    l_err |= kExtFlagUnsup;
                } else if (is_unbin != 0u) {
                    bool bad = false;
                    for (uint32_t i = 0u; i < slen; ++i) {
                        if (ptr[i] != '0' && ptr[i] != '1') { bad = true; break; }
                    }
                    if (bad) {
                        l_err |= kR8FlagInvalidInput;
                    } else {
                        out_len = (slen + 7u) >> 3u;
                    }
                } else {
                    uint64_t n = 0ULL;
                    for (uint32_t i = 0u; i < slen; ++i) n += NeedsRe2QuoteMetaDev(ptr[i]) ? 2ULL : 1ULL;
                    if (n > kMaxU32) l_err |= kExtFlagOvf;
                    else out_len = static_cast<uint32_t>(n);
                }
            }
            d_row_len[row] = out_len;
            tbytes += static_cast<uint64_t>(out_len);
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }
    BlockAccumBytes(s_bytes, tbytes, d_total_bytes);
    if (l_null) atomicOr(&d_flags[0], 1u);
    if (l_err) atomicOr(&d_flags[1], l_err);
}

template <bool SrcFsst>
__global__ void RegexpEscapeOrUnbinWriteKernel(ExtStrInputDev src, uint8_t is_unbin,
                                               const uint32_t *__restrict__ dst_offsets,
                                               const uint32_t *__restrict__ d_row_len,
                                               uint64_t row_count,
                                               uint8_t *__restrict__ dst_chars) {
    __shared__ BlockVNativeSegCache s_src_cache;
    const uint32_t tid = threadIdx.x;
    const bool cache_src = (src.row_count > 1ULL);
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        if (cache_src) LoadBlockVNativeSegCache(src, br, row_count, s_src_cache);
        const uint64_t row = br + tid;
        if (row < row_count && d_row_len[row] > 0u) {
            ExtStrRowRawOrFsst sp{};
            if (ReadExtStrRowSpanCachedDev(src, row, cache_src ? &s_src_cache : nullptr, sp)) {
                uint8_t sbuf[SrcFsst ? kFsstStackBufBytes : 1u];
                const uint8_t *ptr = nullptr;
                uint32_t slen = 0u;
                if (DecodeRawOrFsstToBufDev(sp, SrcFsst ? sbuf : nullptr,
                                            SrcFsst ? kFsstStackBufBytes : 0u, ptr, slen)) {
                    uint8_t *dst = dst_chars + dst_offsets[row];
                    if (is_unbin != 0u) {
                        uint32_t o = 0u;
                        uint32_t i = 0u;
                        const uint32_t rem = slen & 7u;
                        if (rem != 0u) {
                            uint8_t b = 0u;
                            for (uint32_t k = 0u; k < rem; ++k) {
                                b = static_cast<uint8_t>((b << 1u) | (ptr[i++] == '1' ? 1u : 0u));
                            }
                            dst[o++] = b;
                        }
                        while (i + 8u <= slen) {
                            uint8_t b = 0u;
                            for (uint32_t k = 0u; k < 8u; ++k) {
                                b = static_cast<uint8_t>((b << 1u) | (ptr[i++] == '1' ? 1u : 0u));
                            }
                            dst[o++] = b;
                        }
                    } else {
                        uint32_t o = 0u;
                        for (uint32_t i = 0u; i < slen; ++i) {
                            const uint8_t c = ptr[i];
                            if (NeedsRe2QuoteMetaDev(c)) dst[o++] = '\\';
                            dst[o++] = c;
                        }
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 5. TO_BASE(num, radix[, min_len]) -> VARCHAR (exact DuckDB to_base.cpp)
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint32_t FormatToBaseDev(int64_t num, int64_t radix, int64_t min_len,
                                                    uint8_t *dst_or_null, bool &bad_arg) {
    if (num < 0LL || radix < 2LL || radix > 36LL || min_len < 0LL || min_len > 64LL) {
        bad_arg = true;
        return 0u;
    }
    static constexpr char kDigits[37] = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ";
    uint8_t rev[68];
    uint32_t nd = 0u;
    uint64_t v = static_cast<uint64_t>(num);
    const uint64_t r = static_cast<uint64_t>(radix);
    do {
        rev[nd++] = static_cast<uint8_t>(kDigits[v % r]);
        v /= r;
    } while (v > 0ULL);
    const uint32_t target = (static_cast<uint32_t>(min_len) > nd)
                                ? static_cast<uint32_t>(min_len)
                                : nd;
    if (dst_or_null != nullptr) {
        uint32_t pad = target - nd;
        for (uint32_t i = 0u; i < pad; ++i) dst_or_null[i] = '0';
        for (uint32_t i = 0u; i < nd; ++i) dst_or_null[pad + i] = rev[nd - 1u - i];
    }
    return target;
}

__global__ void ToBaseMeasureKernel(DynIntInputDev num_in, DynIntInputDev rad_in,
                                    DynIntInputDev ml_in, uint8_t has_ml,
                                    const uint64_t *__restrict__ d_fb, uint64_t row_count,
                                    uint32_t *__restrict__ d_row_len,
                                    uint32_t *__restrict__ dst_offsets,
                                    uint64_t *__restrict__ dst_valid,
                                    uint32_t *__restrict__ d_flags,
                                    unsigned long long *__restrict__ d_total_bytes) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ uint64_t s_bytes[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    if (blockIdx.x == 0u && tid == 0u) dst_offsets[0] = 0u;
    uint32_t l_null = 0u, l_err = 0u;
    uint64_t tbytes = 0ULL;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        uint32_t out_len = 0u;
        if (row < row_count) {
            const bool active = (d_fb == nullptr) || tenzza::runtime::prim::BitmaskRowValid(d_fb, row);
            int64_t n = 0LL, rad = 10LL, ml = 0LL;
            bool nhi = false, rhi = false, mhi = false;
            const bool ok_n = ReadDynIntRowDev(num_in, row, n, nhi);
            const bool ok_r = ReadDynIntRowDev(rad_in, row, rad, rhi);
            const bool ok_m = (has_ml == 0u) || ReadDynIntRowDev(ml_in, row, ml, mhi);
            if (!active || !ok_n || !ok_r || !ok_m) {
                l_null = 1u;
            } else if (nhi || rhi || mhi) {
                l_err |= kR8FlagInvalidInput;
                vf = 1u;
            } else {
                vf = 1u;
                bool bad = false;
                out_len = FormatToBaseDev(n, rad, ml, nullptr, bad);
                if (bad) l_err |= kR8FlagInvalidInput;
            }
            d_row_len[row] = out_len;
            tbytes += static_cast<uint64_t>(out_len);
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }
    BlockAccumBytes(s_bytes, tbytes, d_total_bytes);
    if (l_null) atomicOr(&d_flags[0], 1u);
    if (l_err) atomicOr(&d_flags[1], l_err);
}

__global__ void ToBaseWriteKernel(DynIntInputDev num_in, DynIntInputDev rad_in, DynIntInputDev ml_in,
                                  uint8_t has_ml, const uint32_t *__restrict__ dst_offsets,
                                  const uint32_t *__restrict__ d_row_len, uint64_t row_count,
                                  uint8_t *__restrict__ dst_chars) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t row = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         row < row_count; row += stride) {
        if (d_row_len[row] == 0u) continue;
        int64_t n = 0LL, rad = 10LL, ml = 0LL;
        bool nhi = false, rhi = false, mhi = false;
        (void)ReadDynIntRowDev(num_in, row, n, nhi);
        (void)ReadDynIntRowDev(rad_in, row, rad, rhi);
        if (has_ml != 0u) (void)ReadDynIntRowDev(ml_in, row, ml, mhi);
        bool bad = false;
        (void)FormatToBaseDev(n, rad, ml, dst_chars + dst_offsets[row], bad);
    }
}

// ---------------------------------------------------------------------------
// 6. SHA1(VARCHAR | BLOB) -> 40-char lowercase hex (streaming FSST/Flat!)
// ---------------------------------------------------------------------------

struct Sha1CtxDev {
    uint32_t h[5];
    uint8_t buf[64];
    uint32_t buf_len;
    uint64_t total_bytes;

    __device__ __forceinline__ void Init() {
        h[0] = 0x67452301u;
        h[1] = 0xEFCDAB89u;
        h[2] = 0x98BADCFEu;
        h[3] = 0x10325476u;
        h[4] = 0xC3D2E1F0u;
        buf_len = 0u;
        total_bytes = 0ULL;
    }

    __device__ __forceinline__ static uint32_t RotL(uint32_t x, uint32_t n) {
        return (x << n) | (x >> (32u - n));
    }

    __device__ __forceinline__ void Compress(const uint8_t blk[64]) {
        uint32_t w[80];
        for (uint32_t i = 0u; i < 16u; ++i) {
            w[i] = (static_cast<uint32_t>(blk[i * 4u]) << 24u) |
                   (static_cast<uint32_t>(blk[i * 4u + 1u]) << 16u) |
                   (static_cast<uint32_t>(blk[i * 4u + 2u]) << 8u) |
                   static_cast<uint32_t>(blk[i * 4u + 3u]);
        }
        for (uint32_t i = 16u; i < 80u; ++i) {
            w[i] = RotL(w[i - 3u] ^ w[i - 8u] ^ w[i - 14u] ^ w[i - 16u], 1u);
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4];
        for (uint32_t i = 0u; i < 80u; ++i) {
            uint32_t f = 0u, k = 0u;
            if (i < 20u) { f = (b & c) | ((~b) & d); k = 0x5A827999u; }
            else if (i < 40u) { f = b ^ c ^ d; k = 0x6ED9EBA1u; }
            else if (i < 60u) { f = (b & c) | (b & d) | (c & d); k = 0x8F1BBCDCu; }
            else { f = b ^ c ^ d; k = 0xCA62C1D6u; }
            const uint32_t tmp = RotL(a, 5u) + f + e + k + w[i];
            e = d; d = c; c = RotL(b, 30u); b = a; a = tmp;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e;
    }

    __device__ __forceinline__ void UpdateByte(uint8_t b) {
        buf[buf_len++] = b;
        ++total_bytes;
        if (buf_len == 64u) { Compress(buf); buf_len = 0u; }
    }

    __device__ __forceinline__ void FinalizeHex(uint8_t out40[40]) {
        const uint64_t bit_len = total_bytes * 8ULL;
        UpdateByte(0x80u);
        while (buf_len != 56u) UpdateByte(0x00u);
        for (int i = 7; i >= 0; --i) {
            buf[buf_len++] = static_cast<uint8_t>((bit_len >> (static_cast<uint32_t>(i) * 8u)) & 0xFFu);
        }
        Compress(buf);
        static constexpr char kHex[17] = "0123456789abcdef";
        for (uint32_t i = 0u; i < 5u; ++i) {
            for (int nib = 7; nib >= 0; --nib) {
                out40[i * 8u + static_cast<uint32_t>(7 - nib)] =
                    static_cast<uint8_t>(kHex[(h[i] >> (static_cast<uint32_t>(nib) * 4u)) & 0xFu]);
            }
        }
    }
};

__global__ void Sha1MeasureKernel(ExtStrInputDev src, const uint64_t *__restrict__ d_fb,
                                  uint64_t row_count, uint32_t *__restrict__ d_row_len,
                                  uint32_t *__restrict__ dst_offsets,
                                  uint64_t *__restrict__ dst_valid,
                                  uint32_t *__restrict__ d_flags,
                                  unsigned long long *__restrict__ d_total_bytes) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ uint64_t s_bytes[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    if (blockIdx.x == 0u && tid == 0u) dst_offsets[0] = 0u;
    uint32_t l_null = 0u;
    uint64_t tbytes = 0ULL;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        uint32_t out_len = 0u;
        if (row < row_count) {
            const bool active = (d_fb == nullptr) || tenzza::runtime::prim::BitmaskRowValid(d_fb, row);
            ExtStrRowRawOrFsst sp{};
            if (!active || !ReadExtStrRowSpanCachedDev(src, row, nullptr, sp)) {
                l_null = 1u;
            } else {
                vf = 1u;
                out_len = 40u;
            }
            d_row_len[row] = out_len;
            tbytes += static_cast<uint64_t>(out_len);
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }
    BlockAccumBytes(s_bytes, tbytes, d_total_bytes);
    if (l_null) atomicOr(&d_flags[0], 1u);
}

__global__ void Sha1WriteKernel(ExtStrInputDev src, const uint32_t *__restrict__ dst_offsets,
                                const uint32_t *__restrict__ d_row_len, uint64_t row_count,
                                uint8_t *__restrict__ dst_chars) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t row = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         row < row_count; row += stride) {
        if (d_row_len[row] == 0u) continue;
        ExtStrRowRawOrFsst sp{};
        if (!ReadExtStrRowSpanCachedDev(src, row, nullptr, sp)) continue;
        Sha1CtxDev ctx{};
        ctx.Init();
        if (sp.is_fsst == 0u) {
            for (uint32_t i = 0u; i < sp.len; ++i) ctx.UpdateByte(sp.ptr[i]);
        } else {
            uint32_t i = 0u;
            while (i < sp.len) {
                const uint8_t code = sp.ptr[i++];
                if (code == 255u) {
                    if (i < sp.len) ctx.UpdateByte(sp.ptr[i++]);
                } else {
                    const uint8_t sl = sp.fsst_slens[code];
                    const uint64_t sym = sp.fsst_syms[code];
                    for (uint8_t k = 0u; k < sl; ++k) {
                        ctx.UpdateByte(static_cast<uint8_t>((sym >> (static_cast<uint32_t>(k) * 8u)) & 0xFFu));
                    }
                }
            }
        }
        ctx.FinalizeHex(dst_chars + dst_offsets[row]);
    }
}

// ---------------------------------------------------------------------------
// Host Dispatcher for Modes 67..71, 73..75
// ---------------------------------------------------------------------------

inline int32_t EvalSlicePathEncodeExtHost(const TenzzaColumnView *inputs, uint32_t num_inputs,
                                          uint8_t mode, uint32_t sep_len, uint8_t sep_is_null,
                                          TenzzaColumnView *dst_out, int32_t device_id) {
    if (!inputs || num_inputs == 0u) return TENZZA_STRING_ERR_INVALID_ARG;
    const bool has_fv = (sep_is_null != 0u);
    if (has_fv && num_inputs < 2u) return TENZZA_STRING_ERR_INVALID_ARG;
    const uint32_t op_in = has_fv ? (num_inputs - 1u) : num_inputs;
    const uint64_t *d_fb = has_fv ? inputs[num_inputs - 1u].d_valid_bits : nullptr;
    const uint64_t fr = has_fv ? inputs[num_inputs - 1u].row_count : 0ULL;
    const int32_t drc = ValidateDevice(device_id);
    if (drc != TENZZA_STRING_OK) return drc;

    std::vector<std::shared_ptr<GpuColEntry>> pinned;

    // A. SPLIT_POSITION -> I64
    if (mode == TENZZA_STR_DYN_SPLIT_POSITION) {
        ResetOutView(dst_out, TENZZA_DTYPE_I64);
        if (op_in != 3u) return TENZZA_STRING_ERR_INVALID_ARG;
        ExtStrInputDev s0{}, s1{}, s2{};
        int32_t rc = ResolveStringInput(inputs[0], s0, pinned);
        if (rc != TENZZA_STRING_OK) return rc;
        rc = ResolveStringInput(inputs[1], s1, pinned);
        if (rc != TENZZA_STRING_OK) return rc;
        rc = ResolveStringInput(inputs[2], s2, pinned);
        if (rc != TENZZA_STRING_OK) return rc;
        uint64_t nrows = s0.row_count;
        if (s1.row_count > nrows) nrows = s1.row_count;
        if (s2.row_count > nrows) nrows = s2.row_count;
        if (has_fv && fr > nrows) nrows = fr;
        if (s0.row_count == 0ULL || s1.row_count == 0ULL || s2.row_count == 0ULL || nrows == 0ULL) {
            return TENZZA_STRING_OK;
        }
        ScopedDeviceBuf b_data(device_id), b_valid(device_id);
        if (!b_data.Alloc(nrows * sizeof(int64_t)) ||
            !b_valid.Alloc(NumBitmaskWords(nrows) * sizeof(uint64_t))) {
            return TENZZA_STRING_ERR_DEVICE_ALLOC;
        }
        DefaultStreamFence fence;
        auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(
            tenzza::runtime::arena_pool::ExecLane::FAST, kScratchAlign, device_id);
        if (!sc || !sc.Ensure(kScratchAlign, kScratchAlign, device_id)) {
            return TENZZA_STRING_ERR_DEVICE_ALLOC;
        }
        hipStream_t stream = sc.stream();
        StreamSyncGuard guard(stream);
        if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        BumpAlloc ba(sc.d_base(), sc.d_cap());
        auto *d_meta = ba.Alloc<DynStringMeasureMeta>(1u);
        if (!d_meta) return TENZZA_STRING_ERR_DEVICE_ALLOC;
        guard.dirty = true;
        if (HipFail(hipMemsetAsync(d_meta, 0, sizeof(*d_meta), stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        const uint32_t grid = GridBlocksFor(nrows);
        const bool any_fsst = (s0.kind == kInVNativeFsst) || (s1.kind == kInVNativeFsst) ||
                              (s2.kind == kInVNativeFsst);
        if (any_fsst) {
            SplitPositionKernel<true><<<grid, kBlockThreads, 0, stream>>>(
                s0, s1, s2, d_fb, nrows, b_data.As<int64_t>(), b_valid.As<uint64_t>(), d_meta->flags);
        } else {
            SplitPositionKernel<false><<<grid, kBlockThreads, 0, stream>>>(
                s0, s1, s2, d_fb, nrows, b_data.As<int64_t>(), b_valid.As<uint64_t>(), d_meta->flags);
        }
        auto *hm = reinterpret_cast<DynStringMeasureMeta *>(sc.h_meta());
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(hm, d_meta, sizeof(*hm), hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        guard.dirty = false;
        if ((hm->flags[1] & kExtFlagUnsup) != 0u) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
        dst_out->d_data = b_data.Release();
        if (hm->flags[0] != 0u) {
            dst_out->d_valid_bits = static_cast<uint64_t *>(b_valid.Release());
            dst_out->has_nulls = 1u;
        }
        dst_out->row_count = nrows;
        return TENZZA_STRING_OK;
    }

    // B. PARSE_PATH_LIST_OP len -> I64
    if (mode == TENZZA_STR_DYN_PARSE_PATH_LIST_OP && (sep_len & 3u) == 0u) {
        ResetOutView(dst_out, TENZZA_DTYPE_I64);
        if (op_in != 1u) return TENZZA_STRING_ERR_INVALID_ARG;
        std::shared_ptr<GpuVarcharNativeCompCol> vnative;
        std::shared_ptr<GpuVarcharDictCol> vdict;
        ExtStrInputDev src{};
        const int32_t rc = ResolveStringInput(inputs[0], src, pinned, &vnative, &vdict);
        if (rc != TENZZA_STRING_OK) return rc;
        uint64_t nrows = src.row_count;
        if (has_fv && fr > nrows) nrows = fr;
        if (src.row_count == 0ULL || nrows == 0ULL) return TENZZA_STRING_OK;
        const uint32_t sep_kind = (sep_len >> 2u) & 3u;
        uint32_t dict_err = 0u;
        const int32_t drc_dict = TryEvalUnaryFixedOpOnVNativeDict<int64_t>(
            src, vnative, vdict, d_fb, nrows, ParsePathLenDictOp{sep_kind}, dict_err, dst_out,
            device_id);
        if (drc_dict != kDictPushdownFallback) return drc_dict;
        ScopedDeviceBuf b_data(device_id), b_valid(device_id);
        if (!b_data.Alloc(nrows * sizeof(int64_t)) ||
            !b_valid.Alloc(NumBitmaskWords(nrows) * sizeof(uint64_t))) {
            return TENZZA_STRING_ERR_DEVICE_ALLOC;
        }
        DefaultStreamFence fence;
        auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(
            tenzza::runtime::arena_pool::ExecLane::FAST, kScratchAlign, device_id);
        if (!sc || !sc.Ensure(kScratchAlign, kScratchAlign, device_id)) {
            return TENZZA_STRING_ERR_DEVICE_ALLOC;
        }
        hipStream_t stream = sc.stream();
        StreamSyncGuard guard(stream);
        if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        BumpAlloc ba(sc.d_base(), sc.d_cap());
        auto *d_meta = ba.Alloc<DynStringMeasureMeta>(1u);
        if (!d_meta) return TENZZA_STRING_ERR_DEVICE_ALLOC;
        guard.dirty = true;
        if (HipFail(hipMemsetAsync(d_meta, 0, sizeof(*d_meta), stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        const uint32_t grid = GridBlocksFor(nrows);
        if (src.kind == kInVNativeFsst) {
            ParsePathLenKernel<true><<<grid, kBlockThreads, 0, stream>>>(
                src, sep_kind, d_fb, nrows, b_data.As<int64_t>(), b_valid.As<uint64_t>(), d_meta->flags);
        } else {
            ParsePathLenKernel<false><<<grid, kBlockThreads, 0, stream>>>(
                src, sep_kind, d_fb, nrows, b_data.As<int64_t>(), b_valid.As<uint64_t>(), d_meta->flags);
        }
        auto *hm = reinterpret_cast<DynStringMeasureMeta *>(sc.h_meta());
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(hm, d_meta, sizeof(*hm), hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        guard.dirty = false;
        if ((hm->flags[1] & kExtFlagUnsup) != 0u) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
        dst_out->d_data = b_data.Release();
        if (hm->flags[0] != 0u) {
            dst_out->d_valid_bits = static_cast<uint64_t *>(b_valid.Release());
            dst_out->has_nulls = 1u;
        }
        dst_out->row_count = nrows;
        return TENZZA_STRING_OK;
    }

    // C. TO_BASE -> VARCHAR
    if (mode == TENZZA_STR_DYN_TO_BASE) {
        ResetOutView(dst_out, TENZZA_DTYPE_VARCHAR);
        if (op_in != 2u && op_in != 3u) return TENZZA_STRING_ERR_INVALID_ARG;
        DynIntInputDev num_in{}, rad_in{}, ml_in{};
        int32_t rc = ResolveIntInput(inputs[0], num_in);
        if (rc != TENZZA_STRING_OK) return rc;
        rc = ResolveIntInput(inputs[1], rad_in);
        if (rc != TENZZA_STRING_OK) return rc;
        const uint8_t has_ml = (op_in == 3u) ? 1u : 0u;
        if (has_ml != 0u) {
            rc = ResolveIntInput(inputs[2], ml_in);
            if (rc != TENZZA_STRING_OK) return rc;
        }
        uint64_t nrows = num_in.row_count;
        if (rad_in.row_count > nrows) nrows = rad_in.row_count;
        if (has_ml != 0u && ml_in.row_count > nrows) nrows = ml_in.row_count;
        if (has_fv && fr > nrows) nrows = fr;
        if (num_in.row_count == 0ULL || rad_in.row_count == 0ULL ||
            (has_ml != 0u && ml_in.row_count == 0ULL) || nrows == 0ULL) {
            return TENZZA_STRING_OK;
        }
        const size_t scan_count = static_cast<size_t>(nrows);
        size_t temp_bytes = 0u;
        if (HipFail(tenzza::runtime::prim::InclusiveSum(
                nullptr, temp_bytes, static_cast<const uint32_t *>(nullptr),
                static_cast<uint32_t *>(nullptr), scan_count, nullptr))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        ScopedDeviceBuf b_offs(device_id), b_lens(device_id), b_valid(device_id), b_data(device_id);
        if (!b_offs.Alloc((nrows + 1ULL) * sizeof(uint32_t)) ||
            !b_lens.Alloc(nrows * sizeof(uint32_t)) ||
            !b_valid.Alloc(NumBitmaskWords(nrows) * sizeof(uint64_t))) {
            return TENZZA_STRING_ERR_DEVICE_ALLOC;
        }
        const size_t need = AlignUp(sizeof(DynStringMeasureMeta)) +
                            AlignUp(temp_bytes == 0u ? kScratchAlign : temp_bytes);
        DefaultStreamFence fence;
        auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(need), need, device_id);
        if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
        hipStream_t stream = sc.stream();
        StreamSyncGuard guard(stream);
        if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        BumpAlloc ba(sc.d_base(), sc.d_cap());
        auto *d_meta = ba.Alloc<DynStringMeasureMeta>(1u);
        void *d_temp = ba.AllocBytes(temp_bytes == 0u ? kScratchAlign : temp_bytes);
        if (!d_meta || !d_temp) return TENZZA_STRING_ERR_DEVICE_ALLOC;
        guard.dirty = true;
        if (HipFail(hipMemsetAsync(d_meta, 0, sizeof(*d_meta), stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        const uint32_t grid = GridBlocksFor(nrows);
        ToBaseMeasureKernel<<<grid, kBlockThreads, 0, stream>>>(
            num_in, rad_in, ml_in, has_ml, d_fb, nrows, b_lens.As<uint32_t>(),
            b_offs.As<uint32_t>(), b_valid.As<uint64_t>(), d_meta->flags, &d_meta->total_bytes);
        auto *hm = reinterpret_cast<DynStringMeasureMeta *>(sc.h_meta());
        if (!FinishDynStringMeasure(stream, d_temp, temp_bytes, b_lens.As<uint32_t>(),
                                    b_offs.As<uint32_t>(), scan_count, d_meta, hm)) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        guard.dirty = false;
        if ((hm->flags[1] & kR8FlagInvalidInput) != 0u) {
            dst_out->has_nulls = 3u;
            return TENZZA_STRING_ERR_INVALID_ARG;
        }
        if (hm->total_bytes > kMaxU32) return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;
        const uint64_t total_bytes = static_cast<uint64_t>(hm->total_bytes);
        if (total_bytes > 0ULL) {
            if (!b_data.Alloc(total_bytes)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
            guard.dirty = true;
            ToBaseWriteKernel<<<grid, kBlockThreads, 0, stream>>>(
                num_in, rad_in, ml_in, has_ml, b_offs.As<uint32_t>(), b_lens.As<uint32_t>(), nrows,
                b_data.As<uint8_t>());
            if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) {
                return TENZZA_STRING_ERR_KERNEL_LAUNCH;
            }
            guard.dirty = false;
        }
        dst_out->d_data = b_data.Release();
        dst_out->d_offs = b_offs.As<uint32_t>(); b_offs.Release();
        dst_out->d_lens = b_lens.As<uint32_t>(); b_lens.Release();
        if (hm->flags[0] != 0u) {
            dst_out->d_valid_bits = static_cast<uint64_t *>(b_valid.Release());
            dst_out->has_nulls = 1u;
        }
        dst_out->row_count = nrows;
        dst_out->byte_count = total_bytes;
        return TENZZA_STRING_OK;
    }

    // D. String-input -> VARCHAR output ops: ARRAY_SLICE_STR, ARRAY_EXTRACT_STR,
    //    PARSE_PATH_LIST_OP (extract/first/last), REGEXP_ESCAPE, SHA1, UNBIN
    ResetOutView(dst_out, TENZZA_DTYPE_VARCHAR);
    ExtStrInputDev src{};
    const int32_t s_rc = ResolveStringInput(inputs[0], src, pinned);
    if (s_rc != TENZZA_STRING_OK) return s_rc;
    uint64_t nrows = src.row_count;
    bool any_zero = (src.row_count == 0ULL);

    DynIntInputDev arg1{}, arg2{};
    const bool is_slice_like =
        (mode == TENZZA_STR_DYN_ARRAY_SLICE_STR || mode == TENZZA_STR_DYN_ARRAY_EXTRACT_STR ||
         mode == TENZZA_STR_DYN_PARSE_PATH_LIST_OP);
    if (mode == TENZZA_STR_DYN_ARRAY_SLICE_STR) {
        if (op_in != 3u) return TENZZA_STRING_ERR_INVALID_ARG;
        if ((sep_len & 1u) == 0u) {
            const int32_t rc1 = ResolveIntInput(inputs[1], arg1);
            if (rc1 != TENZZA_STRING_OK) return rc1;
            if (arg1.row_count == 0ULL) any_zero = true;
            if (arg1.row_count > nrows) nrows = arg1.row_count;
        }
        if ((sep_len & 2u) == 0u) {
            const int32_t rc2 = ResolveIntInput(inputs[2], arg2);
            if (rc2 != TENZZA_STRING_OK) return rc2;
            if (arg2.row_count == 0ULL) any_zero = true;
            if (arg2.row_count > nrows) nrows = arg2.row_count;
        }
    } else if (mode == TENZZA_STR_DYN_ARRAY_EXTRACT_STR ||
               (mode == TENZZA_STR_DYN_PARSE_PATH_LIST_OP && (sep_len & 3u) == 1u)) {
        if (op_in != 2u) return TENZZA_STRING_ERR_INVALID_ARG;
        const int32_t rc1 = ResolveIntInput(inputs[1], arg1);
        if (rc1 != TENZZA_STRING_OK) return rc1;
        if (arg1.row_count == 0ULL) any_zero = true;
        if (arg1.row_count > nrows) nrows = arg1.row_count;
    } else {
        if (op_in != 1u) return TENZZA_STRING_ERR_INVALID_ARG;
    }
    if (has_fv && fr > nrows) nrows = fr;
    if (any_zero || nrows == 0ULL) return TENZZA_STRING_OK;

    const size_t scan_count = static_cast<size_t>(nrows);
    size_t temp_bytes = 0u;
    if (HipFail(tenzza::runtime::prim::InclusiveSum(
            nullptr, temp_bytes, static_cast<const uint32_t *>(nullptr),
            static_cast<uint32_t *>(nullptr), scan_count, nullptr))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    ScopedDeviceBuf b_offs(device_id), b_lens(device_id), b_valid(device_id), b_data(device_id);
    if (!b_offs.Alloc((nrows + 1ULL) * sizeof(uint32_t)) ||
        !b_lens.Alloc(nrows * sizeof(uint32_t)) ||
        !b_valid.Alloc(NumBitmaskWords(nrows) * sizeof(uint64_t))) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }
    const size_t need = AlignUp(sizeof(DynStringMeasureMeta)) +
                        (is_slice_like ? AlignUp(scan_count * sizeof(uint32_t)) : 0u) +
                        AlignUp(temp_bytes == 0u ? kScratchAlign : temp_bytes);
    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(need), need, device_id);
    if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    StreamSyncGuard guard(stream);
    if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    BumpAlloc ba(sc.d_base(), sc.d_cap());
    auto *d_meta = ba.Alloc<DynStringMeasureMeta>(1u);
    uint32_t *d_rel = is_slice_like ? ba.Alloc<uint32_t>(scan_count) : nullptr;
    void *d_temp = ba.AllocBytes(temp_bytes == 0u ? kScratchAlign : temp_bytes);
    if (!d_meta || (is_slice_like && !d_rel) || !d_temp) return TENZZA_STRING_ERR_DEVICE_ALLOC;
    guard.dirty = true;
    if (HipFail(hipMemsetAsync(d_meta, 0, sizeof(*d_meta), stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    const uint32_t grid = GridBlocksFor(nrows);
    const bool has_fsst = (src.kind == kInVNativeFsst);
    if (mode == TENZZA_STR_DYN_ARRAY_SLICE_STR || mode == TENZZA_STR_DYN_ARRAY_EXTRACT_STR) {
        const uint32_t smask =
            (mode == TENZZA_STR_DYN_ARRAY_EXTRACT_STR) ? 4u : (sep_len & 3u);
        if (has_fsst) {
            ArraySliceStrMeasureKernel<true><<<grid, kBlockThreads, 0, stream>>>(
                src, arg1, arg2, smask, d_fb, nrows, d_rel, b_lens.As<uint32_t>(),
                b_offs.As<uint32_t>(), b_valid.As<uint64_t>(), d_meta->flags, &d_meta->total_bytes);
        } else {
            ArraySliceStrMeasureKernel<false><<<grid, kBlockThreads, 0, stream>>>(
                src, arg1, arg2, smask, d_fb, nrows, d_rel, b_lens.As<uint32_t>(),
                b_offs.As<uint32_t>(), b_valid.As<uint64_t>(), d_meta->flags, &d_meta->total_bytes);
        }
    } else if (mode == TENZZA_STR_DYN_PARSE_PATH_LIST_OP) {
        const uint32_t op_k = sep_len & 3u;
        const uint32_t sep_k = (sep_len >> 2u) & 3u;
        if (has_fsst) {
            ParsePathExtractMeasureKernel<true><<<grid, kBlockThreads, 0, stream>>>(
                src, arg1, op_k, sep_k, d_fb, nrows, d_rel, b_lens.As<uint32_t>(),
                b_offs.As<uint32_t>(), b_valid.As<uint64_t>(), d_meta->flags, &d_meta->total_bytes);
        } else {
            ParsePathExtractMeasureKernel<false><<<grid, kBlockThreads, 0, stream>>>(
                src, arg1, op_k, sep_k, d_fb, nrows, d_rel, b_lens.As<uint32_t>(),
                b_offs.As<uint32_t>(), b_valid.As<uint64_t>(), d_meta->flags, &d_meta->total_bytes);
        }
    } else if (mode == TENZZA_STR_DYN_SHA1) {
        Sha1MeasureKernel<<<grid, kBlockThreads, 0, stream>>>(
            src, d_fb, nrows, b_lens.As<uint32_t>(), b_offs.As<uint32_t>(),
            b_valid.As<uint64_t>(), d_meta->flags, &d_meta->total_bytes);
    } else {
        const uint8_t is_unbin = (mode == TENZZA_STR_DYN_UNBIN) ? 1u : 0u;
        if (has_fsst) {
            RegexpEscapeOrUnbinMeasureKernel<true><<<grid, kBlockThreads, 0, stream>>>(
                src, is_unbin, d_fb, nrows, b_lens.As<uint32_t>(), b_offs.As<uint32_t>(),
                b_valid.As<uint64_t>(), d_meta->flags, &d_meta->total_bytes);
        } else {
            RegexpEscapeOrUnbinMeasureKernel<false><<<grid, kBlockThreads, 0, stream>>>(
                src, is_unbin, d_fb, nrows, b_lens.As<uint32_t>(), b_offs.As<uint32_t>(),
                b_valid.As<uint64_t>(), d_meta->flags, &d_meta->total_bytes);
        }
    }
    auto *hm = reinterpret_cast<DynStringMeasureMeta *>(sc.h_meta());
    if (!FinishDynStringMeasure(stream, d_temp, temp_bytes, b_lens.As<uint32_t>(),
                                b_offs.As<uint32_t>(), scan_count, d_meta, hm)) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    guard.dirty = false;
    if ((hm->flags[1] & kR8FlagInvalidInput) != 0u) {
        dst_out->has_nulls = 3u;
        return TENZZA_STRING_ERR_INVALID_ARG;
    }
    if ((hm->flags[1] & kExtFlagUnsup) != 0u) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
    if ((hm->flags[1] & kExtFlagOvf) != 0u || hm->total_bytes > kMaxU32) {
        return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;
    }
    const uint64_t total_bytes = static_cast<uint64_t>(hm->total_bytes);
    if (total_bytes > 0ULL) {
        if (!b_data.Alloc(total_bytes)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
        guard.dirty = true;
        if (is_slice_like) {
            DynamicSliceCopyKernel<<<grid, kBlockThreads, 0, stream>>>(
                src, d_rel, b_offs.As<uint32_t>(), b_lens.As<uint32_t>(), nrows,
                b_data.As<uint8_t>());
        } else if (mode == TENZZA_STR_DYN_SHA1) {
            Sha1WriteKernel<<<grid, kBlockThreads, 0, stream>>>(
                src, b_offs.As<uint32_t>(), b_lens.As<uint32_t>(), nrows, b_data.As<uint8_t>());
        } else {
            const uint8_t is_unbin = (mode == TENZZA_STR_DYN_UNBIN) ? 1u : 0u;
            if (has_fsst) {
                RegexpEscapeOrUnbinWriteKernel<true><<<grid, kBlockThreads, 0, stream>>>(
                    src, is_unbin, b_offs.As<uint32_t>(), b_lens.As<uint32_t>(), nrows,
                    b_data.As<uint8_t>());
            } else {
                RegexpEscapeOrUnbinWriteKernel<false><<<grid, kBlockThreads, 0, stream>>>(
                    src, is_unbin, b_offs.As<uint32_t>(), b_lens.As<uint32_t>(), nrows,
                    b_data.As<uint8_t>());
            }
        }
        if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        guard.dirty = false;
    }
    dst_out->d_data = b_data.Release();
    dst_out->d_offs = b_offs.As<uint32_t>(); b_offs.Release();
    dst_out->d_lens = b_lens.As<uint32_t>(); b_lens.Release();
    if (hm->flags[0] != 0u) {
        dst_out->d_valid_bits = static_cast<uint64_t *>(b_valid.Release());
        dst_out->has_nulls = 1u;
    }
    dst_out->row_count = nrows;
    dst_out->byte_count = total_bytes;
    return TENZZA_STRING_OK;
}

} // namespace r8_slice_enc
} // namespace tenzza::string::ext
