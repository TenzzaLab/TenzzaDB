// SPDX-License-Identifier: Apache-2.0
// GPU GLOB (`~~~`), Zero-List `string_split` Fusions (LENGTH / CONTAINS / EXTRACT),
// Dynamic / >16-arg CONCAT_WS, and GREATEST/LEAST on VARCHAR (CUDA & AMD ROCm HIP portable).
#pragma once

#include "string/string_extended_ops_common.hpp"

namespace tenzza::string::ext {
namespace r7_glob_split {

// Iterative (bounded stack, zero recursion) exact port of DuckDB 1.3.0 Glob (`like.cpp:238-373`).
// Supports `*`, `?`, `[a-z]`, `[!a-z]`, `]` as first char in bracket, and `\` escape.
__device__ __forceinline__ bool GlobMatchDev(const uint8_t *str, uint32_t slen,
                                             const uint8_t *pat, uint32_t plen) {
    uint32_t sidx = 0u;
    uint32_t pidx = 0u;
    uint32_t star_p = 0xFFFFFFFFu;
    uint32_t star_s = 0u;

    for (;;) {
        if (pidx < plen && pat[pidx] == '*') {
            while (pidx < plen && pat[pidx] == '*') ++pidx;
            if (pidx == plen) return true;
            star_p = pidx;
            star_s = sidx;
            continue;
        }
        bool matched = false;
        uint32_t next_p = pidx;
        if (sidx < slen && pidx < plen) {
            const uint8_t s = str[sidx];
            const uint8_t p = pat[pidx];
            if (p == '?') {
                matched = true;
                next_p = pidx + 1u;
            } else if (p == '\\') {
                if (pidx + 1u < plen && s == pat[pidx + 1u]) {
                    matched = true;
                    next_p = pidx + 2u;
                }
            } else if (p == '[') {
                uint32_t q = pidx + 1u;
                if (q < plen) {
                    bool invert = false;
                    if (pat[q] == '!') {
                        invert = true;
                        ++q;
                    }
                    bool found = invert;
                    const uint32_t start_pos = q;
                    bool closed = false;
                    while (q < plen) {
                        const uint8_t c = pat[q];
                        if (c == ']' && q > start_pos) {
                            closed = true;
                            ++q;
                            break;
                        }
                        if (q + 1u == plen) break;
                        bool hit = false;
                        if (pat[q + 1u] == '-') {
                            if (q + 2u == plen) break;
                            // Signed char range matching DuckDB `s >= p && s <= next_char`.
                            const signed char ss = static_cast<signed char>(s);
                            const signed char lo = static_cast<signed char>(c);
                            const signed char hi = static_cast<signed char>(pat[q + 2u]);
                            hit = (ss >= lo && ss <= hi);
                            q += 3u;
                        } else {
                            hit = (c == s);
                            ++q;
                        }
                        if (found == invert && hit) found = !invert;
                    }
                    if (closed && found) {
                        matched = true;
                        next_p = q;
                    }
                }
            } else if (s == p) {
                matched = true;
                next_p = pidx + 1u;
            }
        }
        if (matched) {
            ++sidx;
            pidx = next_p;
            continue;
        }
        if (sidx == slen && pidx == plen) return true;
        if (star_p != 0xFFFFFFFFu && star_s < slen) {
            ++star_s;
            sidx = star_s;
            pidx = star_p;
            continue;
        }
        while (pidx < plen && pat[pidx] == '*') ++pidx;
        return (sidx == slen && pidx == plen);
    }
}

template <bool HayFsst, bool PatFsst>
__global__ void DynamicGlobKernel(ExtStrInputDev hay, ExtStrInputDev pat, uint8_t negated,
                                  const uint64_t *__restrict__ d_filter_bits, uint64_t row_count,
                                  uint8_t *__restrict__ dst_bool, uint64_t *__restrict__ dst_valid,
                                  uint32_t *__restrict__ d_flags) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ BlockVNativeSegCache s_hcache;
    __shared__ BlockVNativeSegCache s_pcache;
    const uint32_t tid = threadIdx.x;
    uint32_t l_null = 0u, l_err = 0u;
    const bool ch = (hay.row_count > 1ULL);
    const bool cp = (pat.row_count > 1ULL);
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        if (ch) LoadBlockVNativeSegCache(hay, br, row_count, s_hcache);
        if (cp) LoadBlockVNativeSegCache(pat, br, row_count, s_pcache);
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        uint8_t out_b = 0u;
        if (row < row_count) {
            const bool active = (d_filter_bits == nullptr) ||
                                tenzza::runtime::prim::BitmaskRowValid(d_filter_bits, row);
            ExtStrRowRawOrFsst hsp{}, psp{};
            if (!active ||
                !ReadExtStrRowSpanCachedDev(hay, row, ch ? &s_hcache : nullptr, hsp) ||
                !ReadExtStrRowSpanCachedDev(pat, row, cp ? &s_pcache : nullptr, psp)) {
                l_null = 1u;
            } else {
                vf = 1u;
                uint8_t hbuf[HayFsst ? kDynFsstStackBuf : 1u];
                uint8_t pbuf[PatFsst ? kDynFsstStackBuf : 1u];
                const uint8_t *hptr = nullptr, *pptr = nullptr;
                uint32_t hlen = 0u, plen = 0u;
                if (!DecodeRawOrFsstToBufDev(hsp, HayFsst ? hbuf : nullptr,
                                             HayFsst ? kDynFsstStackBuf : 0u, hptr, hlen) ||
                    !DecodeRawOrFsstToBufDev(psp, PatFsst ? pbuf : nullptr,
                                             PatFsst ? kDynFsstStackBuf : 0u, pptr, plen)) {
                    l_err |= kExtFlagUnsup;
                } else {
                    const bool m = GlobMatchDev(hptr, hlen, pptr, plen);
                    out_b = (negated ? !m : m) ? 1u : 0u;
                }
            }
            dst_bool[row] = out_b;
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }
    if (l_null) atomicOr(&d_flags[0], 1u);
    if (l_err) atomicOr(&d_flags[1], l_err);
}

// ---------------------------------------------------------------------------
// Zero-List `string_split(s, d)` Fusions: LENGTH, CONTAINS, EXTRACT (NULL on OOB)
// Exact DuckDB `string_split.cpp` semantics:
//   - s is NULL -> NULL
//   - d is NULL -> single-element list [s]
//   - d == ""   -> splits into UTF-8 codepoints (empty string "" -> [""], len 1!)
//   - d != ""   -> greedy non-overlapping matches of d in s; trailing empty token preserved!
// ---------------------------------------------------------------------------

__device__ __forceinline__ int64_t CountSplitTokensDev(const uint8_t *s, uint32_t slen,
                                                       bool d_is_null, const uint8_t *d,
                                                       uint32_t dlen) {
    if (d_is_null || slen == 0u) return 1LL;
    if (dlen == 0u) {
        int64_t cnt = 0LL;
        for (uint32_t i = 0u; i < slen; ++i) {
            if ((s[i] & 0xC0u) != 0x80u) ++cnt;
        }
        return cnt > 0LL ? cnt : 1LL;
    }
    int64_t cnt = 1LL;
    uint32_t pos = 0u;
    while (pos + dlen <= slen) {
        const int64_t hit = FindNeedleBytePosDev(s + pos, slen - pos, d, dlen);
        if (hit < 0LL) break;
        ++cnt;
        pos += static_cast<uint32_t>(hit) + dlen;
    }
    return cnt;
}

__device__ __forceinline__ bool SplitContainsTokenDev(const uint8_t *s, uint32_t slen,
                                                      bool d_is_null, const uint8_t *d,
                                                      uint32_t dlen, const uint8_t *ndl,
                                                      uint32_t nlen) {
    if (d_is_null) return (slen == nlen && (slen == 0u || BytesEqDev(s, ndl, slen)));
    if (slen == 0u) return (nlen == 0u);
    if (dlen == 0u) {
        uint32_t pos = 0u;
        while (pos < slen) {
            uint32_t next = pos + 1u;
            while (next < slen && (s[next] & 0xC0u) == 0x80u) ++next;
            const uint32_t tlen = next - pos;
            if (tlen == nlen && BytesEqDev(s + pos, ndl, tlen)) return true;
            pos = next;
        }
        return false;
    }
    uint32_t pos = 0u;
    for (;;) {
        const int64_t hit = (pos + dlen <= slen)
                                ? FindNeedleBytePosDev(s + pos, slen - pos, d, dlen)
                                : -1LL;
        if (hit < 0LL) {
            const uint32_t tlen = slen - pos;
            return (tlen == nlen && (tlen == 0u || BytesEqDev(s + pos, ndl, tlen)));
        }
        const uint32_t tlen = static_cast<uint32_t>(hit);
        if (tlen == nlen && (tlen == 0u || BytesEqDev(s + pos, ndl, tlen))) return true;
        pos += tlen + dlen;
    }
}

// Bare `list_extract(string_split(s, d), idx)` -> returns false (NULL) if idx == 0 or OOB.
__device__ __forceinline__ bool ExtractSplitTokenDev(const uint8_t *s, uint32_t slen,
                                                     bool d_is_null, const uint8_t *d,
                                                     uint32_t dlen, int64_t idx, bool u64_hi,
                                                     uint32_t &rel_off, uint32_t &out_len) {
    rel_off = 0u;
    out_len = 0u;
    if (u64_hi || idx == 0LL || idx == kDynI64Min) return false;
    int64_t target = idx; // 1-based
    if (target < 0LL) {
        const int64_t total = CountSplitTokensDev(s, slen, d_is_null, d, dlen);
        target = total + target + 1LL;
        if (target < 1LL || target > total) return false;
    }
    if (d_is_null || slen == 0u) {
        if (target != 1LL) return false;
        rel_off = 0u;
        out_len = slen;
        return true;
    }
    if (dlen == 0u) {
        int64_t cur = 1LL;
        uint32_t pos = 0u;
        while (pos < slen) {
            uint32_t next = pos + 1u;
            while (next < slen && (s[next] & 0xC0u) == 0x80u) ++next;
            if (cur == target) {
                rel_off = pos;
                out_len = next - pos;
                return true;
            }
            ++cur;
            pos = next;
        }
        return false;
    }
    int64_t cur = 1LL;
    uint32_t pos = 0u;
    for (;;) {
        const int64_t hit = (pos + dlen <= slen)
                                ? FindNeedleBytePosDev(s + pos, slen - pos, d, dlen)
                                : -1LL;
        if (hit < 0LL) {
            if (cur == target) {
                rel_off = pos;
                out_len = slen - pos;
                return true;
            }
            return false;
        }
        const uint32_t tlen = static_cast<uint32_t>(hit);
        if (cur == target) {
            rel_off = pos;
            out_len = tlen;
            return true;
        }
        ++cur;
        pos += tlen + dlen;
    }
}

template <bool SrcFsst, bool DelFsst>
__global__ void SplitLengthKernel(ExtStrInputDev src, ExtStrInputDev del,
                                  const uint64_t *__restrict__ d_filter_bits, uint64_t row_count,
                                  int64_t *__restrict__ dst_i64, uint64_t *__restrict__ dst_valid,
                                  uint32_t *__restrict__ d_flags) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ BlockVNativeSegCache s_scache;
    __shared__ BlockVNativeSegCache s_dcache;
    const uint32_t tid = threadIdx.x;
    uint32_t l_null = 0u, l_err = 0u;
    const bool cs = (src.row_count > 1ULL);
    const bool cd = (del.row_count > 1ULL);
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        if (cs) LoadBlockVNativeSegCache(src, br, row_count, s_scache);
        if (cd) LoadBlockVNativeSegCache(del, br, row_count, s_dcache);
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        int64_t out_v = 0LL;
        if (row < row_count) {
            const bool active = (d_filter_bits == nullptr) ||
                                tenzza::runtime::prim::BitmaskRowValid(d_filter_bits, row);
            ExtStrRowRawOrFsst ssp{}, dsp{};
            if (!active || !ReadExtStrRowSpanCachedDev(src, row, cs ? &s_scache : nullptr, ssp)) {
                l_null = 1u;
            } else {
                vf = 1u;
                const bool d_ok = ReadExtStrRowSpanCachedDev(del, row, cd ? &s_dcache : nullptr, dsp);
                uint8_t sbuf[SrcFsst ? kDynFsstStackBuf : 1u];
                uint8_t dbuf[DelFsst ? kDynFsstStackBuf : 1u];
                const uint8_t *sptr = nullptr, *dptr = nullptr;
                uint32_t slen = 0u, dlen = 0u;
                const bool ds_ok = DecodeRawOrFsstToBufDev(
                    ssp, SrcFsst ? sbuf : nullptr, SrcFsst ? kDynFsstStackBuf : 0u, sptr, slen);
                const bool dd_ok = !d_ok || DecodeRawOrFsstToBufDev(
                    dsp, DelFsst ? dbuf : nullptr, DelFsst ? kDynFsstStackBuf : 0u, dptr, dlen);
                if (!ds_ok || !dd_ok) {
                    l_err |= kExtFlagUnsup;
                } else {
                    out_v = CountSplitTokensDev(sptr, slen, !d_ok, dptr, dlen);
                }
            }
            dst_i64[row] = out_v;
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }
    if (l_null) atomicOr(&d_flags[0], 1u);
    if (l_err) atomicOr(&d_flags[1], l_err);
}

template <bool AnyFsst>
__global__ void SplitContainsKernel(ExtStrInputDev src, ExtStrInputDev del, ExtStrInputDev ndl,
                                    const uint64_t *__restrict__ d_filter_bits, uint64_t row_count,
                                    uint8_t *__restrict__ dst_bool,
                                    uint64_t *__restrict__ dst_valid,
                                    uint32_t *__restrict__ d_flags) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ BlockVNativeSegCache s_scache;
    const uint32_t tid = threadIdx.x;
    uint32_t l_null = 0u, l_err = 0u;
    const bool cs = (src.row_count > 1ULL);
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        if (cs) LoadBlockVNativeSegCache(src, br, row_count, s_scache);
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        uint8_t out_b = 0u;
        if (row < row_count) {
            const bool active = (d_filter_bits == nullptr) ||
                                tenzza::runtime::prim::BitmaskRowValid(d_filter_bits, row);
            ExtStrRowRawOrFsst ssp{}, dsp{}, nsp{};
            if (!active ||
                !ReadExtStrRowSpanCachedDev(src, row, cs ? &s_scache : nullptr, ssp) ||
                !ReadExtStrRowSpanCachedDev(ndl, row, nullptr, nsp)) {
                l_null = 1u;
            } else {
                vf = 1u;
                const bool d_ok = ReadExtStrRowSpanCachedDev(del, row, nullptr, dsp);
                uint8_t sbuf[AnyFsst ? kDynFsstStackBuf : 1u];
                uint8_t dbuf[AnyFsst ? 256u : 1u];
                uint8_t nbuf[AnyFsst ? 512u : 1u];
                const uint8_t *sptr = nullptr, *dptr = nullptr, *nptr = nullptr;
                uint32_t slen = 0u, dlen = 0u, nlen = 0u;
                if (!DecodeRawOrFsstToBufDev(ssp, AnyFsst ? sbuf : nullptr, AnyFsst ? kDynFsstStackBuf : 0u, sptr, slen) ||
                    (d_ok && !DecodeRawOrFsstToBufDev(dsp, AnyFsst ? dbuf : nullptr, AnyFsst ? 256u : 0u, dptr, dlen)) ||
                    !DecodeRawOrFsstToBufDev(nsp, AnyFsst ? nbuf : nullptr, AnyFsst ? 512u : 0u, nptr, nlen)) {
                    l_err |= kExtFlagUnsup;
                } else {
                    out_b = SplitContainsTokenDev(sptr, slen, !d_ok, dptr, dlen, nptr, nlen) ? 1u : 0u;
                }
            }
            dst_bool[row] = out_b;
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }
    if (l_null) atomicOr(&d_flags[0], 1u);
    if (l_err) atomicOr(&d_flags[1], l_err);
}

template <bool SrcFsst, bool DelFsst>
__global__ void SplitExtractMeasureKernel(ExtStrInputDev src, ExtStrInputDev del,
                                          DynIntInputDev idx_col,
                                          const uint64_t *__restrict__ d_filter_bits,
                                          uint64_t row_count, uint32_t *__restrict__ d_rel_off,
                                          uint32_t *__restrict__ d_row_len,
                                          uint32_t *__restrict__ dst_offsets,
                                          uint64_t *__restrict__ dst_valid,
                                          uint32_t *__restrict__ d_flags,
                                          unsigned long long *__restrict__ d_total_bytes) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ uint64_t s_bytes[kBlockThreads];
    __shared__ BlockVNativeSegCache s_scache;
    __shared__ BlockVNativeSegCache s_dcache;
    const uint32_t tid = threadIdx.x;
    if (blockIdx.x == 0u && tid == 0u) dst_offsets[0] = 0u;
    uint32_t l_null = 0u, l_err = 0u;
    uint64_t tbytes = 0ULL;
    const bool cs = (src.row_count > 1ULL);
    const bool cd = (del.row_count > 1ULL);
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        if (cs) LoadBlockVNativeSegCache(src, br, row_count, s_scache);
        if (cd) LoadBlockVNativeSegCache(del, br, row_count, s_dcache);
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        uint32_t rel_off = 0u, out_len = 0u;
        if (row < row_count) {
            const bool active = (d_filter_bits == nullptr) ||
                                tenzza::runtime::prim::BitmaskRowValid(d_filter_bits, row);
            ExtStrRowRawOrFsst ssp{}, dsp{};
            int64_t idx = 0LL;
            bool u_hi = false;
            if (!active ||
                !ReadExtStrRowSpanCachedDev(src, row, cs ? &s_scache : nullptr, ssp) ||
                !ReadDynIntRowDev(idx_col, row, idx, u_hi)) {
                l_null = 1u;
            } else {
                const bool d_ok = ReadExtStrRowSpanCachedDev(del, row, cd ? &s_dcache : nullptr, dsp);
                uint8_t sbuf[SrcFsst ? kDynFsstStackBuf : 1u];
                uint8_t dbuf[DelFsst ? kDynFsstStackBuf : 1u];
                const uint8_t *sptr = nullptr, *dptr = nullptr;
                uint32_t slen = 0u, dlen = 0u;
                const bool ds_ok = DecodeRawOrFsstToBufDev(
                    ssp, SrcFsst ? sbuf : nullptr, SrcFsst ? kDynFsstStackBuf : 0u, sptr, slen);
                const bool dd_ok = !d_ok || DecodeRawOrFsstToBufDev(
                    dsp, DelFsst ? dbuf : nullptr, DelFsst ? kDynFsstStackBuf : 0u, dptr, dlen);
                if (!ds_ok || !dd_ok) {
                    l_err |= kExtFlagUnsup;
                    l_null = 1u;
                } else if (ExtractSplitTokenDev(sptr, slen, !d_ok, dptr, dlen, idx, u_hi, rel_off,
                                                out_len)) {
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
// Dynamic-Separator & >16-Arg CONCAT_WS + Multi-Arg GREATEST/LEAST on VARCHAR
// ---------------------------------------------------------------------------

__global__ void DynamicConcatWsMeasureKernel(const ExtStrInputDev *__restrict__ cols,
                                             uint32_t num_cols,
                                             const uint64_t *__restrict__ d_filter_bits,
                                             uint64_t row_count, uint32_t *__restrict__ d_row_len,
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
            const bool active = (d_filter_bits == nullptr) ||
                                tenzza::runtime::prim::BitmaskRowValid(d_filter_bits, row);
            ExtStrRowRawOrFsst sep_sp{};
            if (!active || !ReadExtStrRowSpanCachedDev(cols[0], row, nullptr, sep_sp)) {
                l_null = 1u;
            } else {
                vf = 1u;
                const uint64_t sep_len = sep_sp.is_fsst
                    ? ExtFsstMeasureLen64(sep_sp.ptr, sep_sp.len, sep_sp.fsst_slens)
                    : static_cast<uint64_t>(sep_sp.len);
                uint64_t acc = 0ULL;
                uint32_t non_nulls = 0u;
                for (uint32_t k = 1u; k < num_cols; ++k) {
                    ExtStrRowRawOrFsst asp{};
                    if (!ReadExtStrRowSpanCachedDev(cols[k], row, nullptr, asp)) continue;
                    const uint64_t alen = asp.is_fsst
                        ? ExtFsstMeasureLen64(asp.ptr, asp.len, asp.fsst_slens)
                        : static_cast<uint64_t>(asp.len);
                    if (non_nulls > 0u) acc += sep_len;
                    acc += alen;
                    ++non_nulls;
                }
                if (acc > kMaxU32) l_err |= kExtFlagOvf;
                else out_len = static_cast<uint32_t>(acc);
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

__global__ void DynamicConcatWsWriteKernel(const ExtStrInputDev *__restrict__ cols,
                                           uint32_t num_cols,
                                           const uint32_t *__restrict__ dst_offsets,
                                           const uint32_t *__restrict__ d_row_len,
                                           uint64_t row_count, uint8_t *__restrict__ dst_chars) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t row = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         row < row_count; row += stride) {
        if (d_row_len[row] == 0u) continue;
        ExtStrRowRawOrFsst sep_sp{};
        if (!ReadExtStrRowSpanCachedDev(cols[0], row, nullptr, sep_sp)) continue;
        uint8_t *dp = dst_chars + dst_offsets[row];
        uint32_t pos = 0u;
        uint32_t non_nulls = 0u;
        for (uint32_t k = 1u; k < num_cols; ++k) {
            ExtStrRowRawOrFsst asp{};
            if (!ReadExtStrRowSpanCachedDev(cols[k], row, nullptr, asp)) continue;
            if (non_nulls > 0u && sep_sp.len > 0u) {
                if (!sep_sp.is_fsst) {
                    for (uint32_t i = 0u; i < sep_sp.len; ++i) dp[pos++] = sep_sp.ptr[i];
                } else {
                    pos += tenzza::tl::FsstDecompressTo(sep_sp.ptr, 0u, sep_sp.len,
                                                        sep_sp.fsst_syms, sep_sp.fsst_slens,
                                                        dp + pos, 0u);
                }
            }
            if (asp.len > 0u) {
                if (!asp.is_fsst) {
                    for (uint32_t i = 0u; i < asp.len; ++i) dp[pos++] = asp.ptr[i];
                } else {
                    pos += tenzza::tl::FsstDecompressTo(asp.ptr, 0u, asp.len,
                                                        asp.fsst_syms, asp.fsst_slens,
                                                        dp + pos, 0u);
                }
            }
            ++non_nulls;
        }
    }
}

__device__ __forceinline__ int32_t CompareRawOrFsstDev(const ExtStrRowRawOrFsst &a,
                                                       const ExtStrRowRawOrFsst &b) {
    if (!a.is_fsst && !b.is_fsst) {
        const uint32_t m = (a.len < b.len) ? a.len : b.len;
        for (uint32_t i = 0u; i < m; ++i) {
            if (a.ptr[i] != b.ptr[i]) return (a.ptr[i] < b.ptr[i]) ? -1 : 1;
        }
        return (a.len < b.len) ? -1 : ((a.len > b.len) ? 1 : 0);
    }
    ExtFsstCursor ca{}, cb{};
    uint32_t ia = 0u, ib = 0u;
    for (;;) {
        uint8_t ba = 0u, bb = 0u;
        const bool ha = a.is_fsst ? ca.NextByte(a.ptr, a.len, a.fsst_syms, a.fsst_slens, ba)
                                  : (ia < a.len ? (ba = a.ptr[ia++], true) : false);
        const bool hb = b.is_fsst ? cb.NextByte(b.ptr, b.len, b.fsst_syms, b.fsst_slens, bb)
                                  : (ib < b.len ? (bb = b.ptr[ib++], true) : false);
        if (!ha && !hb) return 0;
        if (!ha) return -1;
        if (!hb) return 1;
        if (ba != bb) return (ba < bb) ? -1 : 1;
    }
}

__global__ void GreatestLeastStrMeasureKernel(const ExtStrInputDev *__restrict__ cols,
                                              uint32_t num_cols, uint8_t is_least,
                                              const uint64_t *__restrict__ d_filter_bits,
                                              uint64_t row_count, uint16_t *__restrict__ d_winner,
                                              uint32_t *__restrict__ d_row_len,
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
        uint16_t win = 0xFFFFu;
        uint32_t out_len = 0u;
        if (row < row_count) {
            const bool active = (d_filter_bits == nullptr) ||
                                tenzza::runtime::prim::BitmaskRowValid(d_filter_bits, row);
            if (!active) {
                l_null = 1u;
            } else {
                ExtStrRowRawOrFsst best{};
                bool has_best = false;
                for (uint32_t k = 0u; k < num_cols; ++k) {
                    ExtStrRowRawOrFsst cur{};
                    if (!ReadExtStrRowSpanCachedDev(cols[k], row, nullptr, cur)) continue;
                    if (!has_best) {
                        best = cur;
                        win = static_cast<uint16_t>(k);
                        has_best = true;
                    } else {
                        const int32_t cmp = CompareRawOrFsstDev(cur, best);
                        if ((is_least == 0u && cmp > 0) || (is_least != 0u && cmp < 0)) {
                            best = cur;
                            win = static_cast<uint16_t>(k);
                        }
                    }
                }
                if (!has_best) {
                    l_null = 1u;
                } else {
                    vf = 1u;
                    out_len = static_cast<uint32_t>(
                        best.is_fsst ? ExtFsstMeasureLen64(best.ptr, best.len, best.fsst_slens)
                                     : static_cast<uint64_t>(best.len));
                }
            }
            d_winner[row] = win;
            d_row_len[row] = out_len;
            tbytes += static_cast<uint64_t>(out_len);
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }
    BlockAccumBytes(s_bytes, tbytes, d_total_bytes);
    if (l_null) atomicOr(&d_flags[0], 1u);
}

__global__ void GreatestLeastStrWriteKernel(const ExtStrInputDev *__restrict__ cols,
                                            const uint16_t *__restrict__ d_winner,
                                            const uint32_t *__restrict__ dst_offsets,
                                            const uint32_t *__restrict__ d_row_len,
                                            uint64_t row_count, uint8_t *__restrict__ dst_chars) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t row = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         row < row_count; row += stride) {
        const uint32_t len = d_row_len[row];
        const uint16_t win = d_winner[row];
        if (len == 0u || win == 0xFFFFu) continue;
        CopyExtStrRowSliceDev(cols[win], row, 0u, len, dst_chars + dst_offsets[row]);
    }
}

inline int32_t EvalGlobSplitConcatOpsHost(const TenzzaColumnView *inputs, uint32_t num_inputs,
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

    // 1. GLOB / SPLIT_LENGTH / SPLIT_CONTAINS
    if (mode == TENZZA_STR_DYN_GLOB || mode == TENZZA_STR_DYN_SPLIT_LENGTH ||
        mode == TENZZA_STR_DYN_SPLIT_CONTAINS) {
        const int32_t out_dt = (mode == TENZZA_STR_DYN_SPLIT_LENGTH) ? TENZZA_DTYPE_I64 : TENZZA_DTYPE_BOOL;
        ResetOutView(dst_out, out_dt);
        const uint32_t exp_in = (mode == TENZZA_STR_DYN_SPLIT_CONTAINS) ? 3u : 2u;
        if (op_in != exp_in) return TENZZA_STRING_ERR_INVALID_ARG;
        ExtStrInputDev s0{}, s1{}, s2{};
        int32_t rc = ResolveStringInput(inputs[0], s0, pinned);
        if (rc != TENZZA_STRING_OK) return rc;
        rc = ResolveStringInput(inputs[1], s1, pinned);
        if (rc != TENZZA_STRING_OK) return rc;
        if (exp_in == 3u) {
            rc = ResolveStringInput(inputs[2], s2, pinned);
            if (rc != TENZZA_STRING_OK) return rc;
        }
        bool any_zero = (s0.row_count == 0ULL) || (s1.row_count == 0ULL) ||
                        (exp_in == 3u && s2.row_count == 0ULL);
        uint64_t nrows = s0.row_count;
        if (s1.row_count > nrows) nrows = s1.row_count;
        if (exp_in == 3u && s2.row_count > nrows) nrows = s2.row_count;
        if (has_fv && fr > nrows) nrows = fr;
        if (any_zero || nrows == 0ULL) return TENZZA_STRING_OK;
        const size_t esz = (out_dt == TENZZA_DTYPE_I64) ? sizeof(int64_t) : sizeof(uint8_t);
        ScopedDeviceBuf b_data(device_id), b_valid(device_id);
        if (!b_data.Alloc(nrows * esz) || !b_valid.Alloc(NumBitmaskWords(nrows) * sizeof(uint64_t))) {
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
        const bool f0 = (s0.kind == kInVNativeFsst);
        const bool f1 = (s1.kind == kInVNativeFsst);
        const bool f2 = (exp_in == 3u && s2.kind == kInVNativeFsst);
        if (mode == TENZZA_STR_DYN_GLOB) {
            const uint8_t neg = (sep_len != 0u) ? 1u : 0u;
            if (!f0 && !f1) DynamicGlobKernel<false, false><<<grid, kBlockThreads, 0, stream>>>(s0, s1, neg, d_fb, nrows, b_data.As<uint8_t>(), b_valid.As<uint64_t>(), d_meta->flags);
            else if (f0 && !f1) DynamicGlobKernel<true, false><<<grid, kBlockThreads, 0, stream>>>(s0, s1, neg, d_fb, nrows, b_data.As<uint8_t>(), b_valid.As<uint64_t>(), d_meta->flags);
            else if (!f0 && f1) DynamicGlobKernel<false, true><<<grid, kBlockThreads, 0, stream>>>(s0, s1, neg, d_fb, nrows, b_data.As<uint8_t>(), b_valid.As<uint64_t>(), d_meta->flags);
            else DynamicGlobKernel<true, true><<<grid, kBlockThreads, 0, stream>>>(s0, s1, neg, d_fb, nrows, b_data.As<uint8_t>(), b_valid.As<uint64_t>(), d_meta->flags);
        } else if (mode == TENZZA_STR_DYN_SPLIT_LENGTH) {
            if (!f0 && !f1) SplitLengthKernel<false, false><<<grid, kBlockThreads, 0, stream>>>(s0, s1, d_fb, nrows, b_data.As<int64_t>(), b_valid.As<uint64_t>(), d_meta->flags);
            else if (f0 && !f1) SplitLengthKernel<true, false><<<grid, kBlockThreads, 0, stream>>>(s0, s1, d_fb, nrows, b_data.As<int64_t>(), b_valid.As<uint64_t>(), d_meta->flags);
            else if (!f0 && f1) SplitLengthKernel<false, true><<<grid, kBlockThreads, 0, stream>>>(s0, s1, d_fb, nrows, b_data.As<int64_t>(), b_valid.As<uint64_t>(), d_meta->flags);
            else SplitLengthKernel<true, true><<<grid, kBlockThreads, 0, stream>>>(s0, s1, d_fb, nrows, b_data.As<int64_t>(), b_valid.As<uint64_t>(), d_meta->flags);
        } else {
            if (f0 || f1 || f2) SplitContainsKernel<true><<<grid, kBlockThreads, 0, stream>>>(s0, s1, s2, d_fb, nrows, b_data.As<uint8_t>(), b_valid.As<uint64_t>(), d_meta->flags);
            else SplitContainsKernel<false><<<grid, kBlockThreads, 0, stream>>>(s0, s1, s2, d_fb, nrows, b_data.As<uint8_t>(), b_valid.As<uint64_t>(), d_meta->flags);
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

    // 2. SPLIT_EXTRACT (bare string_split(s, d)[idx])
    if (mode == TENZZA_STR_DYN_SPLIT_EXTRACT) {
        ResetOutView(dst_out, TENZZA_DTYPE_VARCHAR);
        if (op_in != 3u) return TENZZA_STRING_ERR_INVALID_ARG;
        ExtStrInputDev s0{}, s1{};
        DynIntInputDev idx{};
        int32_t rc = ResolveStringInput(inputs[0], s0, pinned);
        if (rc != TENZZA_STRING_OK) return rc;
        rc = ResolveStringInput(inputs[1], s1, pinned);
        if (rc != TENZZA_STRING_OK) return rc;
        rc = ResolveIntInput(inputs[2], idx);
        if (rc != TENZZA_STRING_OK) return rc;
        if (s0.row_count == 0ULL || s1.row_count == 0ULL || idx.row_count == 0ULL) return TENZZA_STRING_OK;
        uint64_t nrows = s0.row_count;
        if (s1.row_count > nrows) nrows = s1.row_count;
        if (idx.row_count > nrows) nrows = idx.row_count;
        if (has_fv && fr > nrows) nrows = fr;
        if (nrows == 0ULL) return TENZZA_STRING_OK;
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
                            AlignUp(scan_count * sizeof(uint32_t)) +
                            AlignUp(temp_bytes == 0u ? kScratchAlign : temp_bytes);
        DefaultStreamFence fence;
        auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(need), need, device_id);
        if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
        hipStream_t stream = sc.stream();
        StreamSyncGuard guard(stream);
        if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        BumpAlloc ba(sc.d_base(), sc.d_cap());
        auto *d_meta = ba.Alloc<DynStringMeasureMeta>(1u);
        auto *d_rel = ba.Alloc<uint32_t>(scan_count);
        void *d_temp = ba.AllocBytes(temp_bytes == 0u ? kScratchAlign : temp_bytes);
        if (!d_meta || !d_rel || !d_temp) return TENZZA_STRING_ERR_DEVICE_ALLOC;
        guard.dirty = true;
        if (HipFail(hipMemsetAsync(d_meta, 0, sizeof(*d_meta), stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        const uint32_t grid = GridBlocksFor(nrows);
        const bool f0 = (s0.kind == kInVNativeFsst), f1 = (s1.kind == kInVNativeFsst);
        if (!f0 && !f1) SplitExtractMeasureKernel<false, false><<<grid, kBlockThreads, 0, stream>>>(s0, s1, idx, d_fb, nrows, d_rel, b_lens.As<uint32_t>(), b_offs.As<uint32_t>(), b_valid.As<uint64_t>(), d_meta->flags, &d_meta->total_bytes);
        else if (f0 && !f1) SplitExtractMeasureKernel<true, false><<<grid, kBlockThreads, 0, stream>>>(s0, s1, idx, d_fb, nrows, d_rel, b_lens.As<uint32_t>(), b_offs.As<uint32_t>(), b_valid.As<uint64_t>(), d_meta->flags, &d_meta->total_bytes);
        else if (!f0 && f1) SplitExtractMeasureKernel<false, true><<<grid, kBlockThreads, 0, stream>>>(s0, s1, idx, d_fb, nrows, d_rel, b_lens.As<uint32_t>(), b_offs.As<uint32_t>(), b_valid.As<uint64_t>(), d_meta->flags, &d_meta->total_bytes);
        else SplitExtractMeasureKernel<true, true><<<grid, kBlockThreads, 0, stream>>>(s0, s1, idx, d_fb, nrows, d_rel, b_lens.As<uint32_t>(), b_offs.As<uint32_t>(), b_valid.As<uint64_t>(), d_meta->flags, &d_meta->total_bytes);
        auto *hm = reinterpret_cast<DynStringMeasureMeta *>(sc.h_meta());
        if (!FinishDynStringMeasure(stream, d_temp, temp_bytes, b_lens.As<uint32_t>(),
                                    b_offs.As<uint32_t>(), scan_count, d_meta, hm)) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        guard.dirty = false;
        if ((hm->flags[1] & kExtFlagUnsup) != 0u) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
        if (hm->total_bytes > kMaxU32) return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;
        const uint64_t total_bytes = static_cast<uint64_t>(hm->total_bytes);
        if (total_bytes > 0ULL) {
            if (!b_data.Alloc(total_bytes)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
            guard.dirty = true;
            DynamicSliceCopyKernel<<<grid, kBlockThreads, 0, stream>>>(
                s0, d_rel, b_offs.As<uint32_t>(), b_lens.As<uint32_t>(), nrows, b_data.As<uint8_t>());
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

    // 3. Dynamic CONCAT_WS or GREATEST/LEAST on VARCHAR
    ResetOutView(dst_out, TENZZA_DTYPE_VARCHAR);
    if (op_in == 0u || op_in > 256u) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
    std::vector<ExtStrInputDev> h_cols(op_in);
    bool any_zero = false;
    uint64_t nrows = has_fv ? fr : 0ULL;
    for (uint32_t i = 0u; i < op_in; ++i) {
        const int32_t rc = ResolveStringInput(inputs[i], h_cols[i], pinned);
        if (rc != TENZZA_STRING_OK) return rc;
        if (h_cols[i].row_count == 0ULL) any_zero = true;
        if (h_cols[i].row_count > nrows) nrows = h_cols[i].row_count;
    }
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
    const bool is_gl = (mode == TENZZA_STR_DYN_GREATEST_LEAST_STR);
    const size_t need = AlignUp(sizeof(DynStringMeasureMeta)) +
                        AlignUp(op_in * sizeof(ExtStrInputDev)) +
                        (is_gl ? AlignUp(scan_count * sizeof(uint16_t)) : 0u) +
                        AlignUp(temp_bytes == 0u ? kScratchAlign : temp_bytes);
    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(need), need, device_id);
    if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    StreamSyncGuard guard(stream);
    if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    BumpAlloc ba(sc.d_base(), sc.d_cap());
    auto *d_meta = ba.Alloc<DynStringMeasureMeta>(1u);
    auto *d_cols = ba.Alloc<ExtStrInputDev>(op_in);
    uint16_t *d_win = is_gl ? ba.Alloc<uint16_t>(scan_count) : nullptr;
    void *d_temp = ba.AllocBytes(temp_bytes == 0u ? kScratchAlign : temp_bytes);
    if (!d_meta || !d_cols || (is_gl && !d_win) || !d_temp) return TENZZA_STRING_ERR_DEVICE_ALLOC;
    guard.dirty = true;
    if (HipFail(hipMemsetAsync(d_meta, 0, sizeof(*d_meta), stream)) ||
        HipFail(hipMemcpyAsync(d_cols, h_cols.data(), op_in * sizeof(ExtStrInputDev),
                               hipMemcpyHostToDevice, stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    const uint32_t grid = GridBlocksFor(nrows);
    if (is_gl) {
        GreatestLeastStrMeasureKernel<<<grid, kBlockThreads, 0, stream>>>(
            d_cols, op_in, (sep_len != 0u) ? 1u : 0u, d_fb, nrows, d_win, b_lens.As<uint32_t>(),
            b_offs.As<uint32_t>(), b_valid.As<uint64_t>(), d_meta->flags, &d_meta->total_bytes);
    } else {
        DynamicConcatWsMeasureKernel<<<grid, kBlockThreads, 0, stream>>>(
            d_cols, op_in, d_fb, nrows, b_lens.As<uint32_t>(), b_offs.As<uint32_t>(),
            b_valid.As<uint64_t>(), d_meta->flags, &d_meta->total_bytes);
    }
    auto *hm = reinterpret_cast<DynStringMeasureMeta *>(sc.h_meta());
    if (!FinishDynStringMeasure(stream, d_temp, temp_bytes, b_lens.As<uint32_t>(),
                                b_offs.As<uint32_t>(), scan_count, d_meta, hm)) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    guard.dirty = false;
    if ((hm->flags[1] & kExtFlagOvf) != 0u || hm->total_bytes > kMaxU32) {
        return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;
    }
    const uint64_t total_bytes = static_cast<uint64_t>(hm->total_bytes);
    if (total_bytes > 0ULL) {
        if (!b_data.Alloc(total_bytes)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
        guard.dirty = true;
        if (is_gl) {
            GreatestLeastStrWriteKernel<<<grid, kBlockThreads, 0, stream>>>(
                d_cols, d_win, b_offs.As<uint32_t>(), b_lens.As<uint32_t>(), nrows,
                b_data.As<uint8_t>());
        } else {
            DynamicConcatWsWriteKernel<<<grid, kBlockThreads, 0, stream>>>(
                d_cols, op_in, b_offs.As<uint32_t>(), b_lens.As<uint32_t>(), nrows,
                b_data.As<uint8_t>());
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

} // namespace r7_glob_split
} // namespace tenzza::string::ext
