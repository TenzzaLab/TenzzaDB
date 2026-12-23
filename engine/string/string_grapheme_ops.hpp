// SPDX-License-Identifier: Apache-2.0
// Full-Unicode Grapheme Cluster Operations on GPU (CUDA & AMD ROCm HIP portable):
//   - Exact utf8proc_grapheme_break_stateful port using 27.75 KiB 2-stage LUT
//   - Full-Unicode REVERSE (ASCII fast path + exact grapheme cluster reversal)
//   - length_grapheme(str) -> I64
//   - left_grapheme(str, n) -> VARCHAR
//   - right_grapheme(str, n) -> VARCHAR
//   - substring_grapheme(str, start[, len]) -> VARCHAR
#pragma once

#include "string/unicode_grapheme_lut.hpp"

namespace tenzza::string::ext {
namespace r7_grapheme {

using namespace tenzza::string::grapheme;

// Matches DuckDB Utf8Proc::UTF8ToCodepoint + safe bounds check.
// Returns codepoint (>= 0) and sets sz_out (1..4); returns -1 and sz_out = 1 on invalid UTF-8.
__device__ __forceinline__ int32_t DecodeUtf8GraphemeCpDev(const uint8_t *p, uint32_t pos,
                                                           uint32_t len, uint32_t &sz_out) {
    const uint8_t u0 = p[pos];
    if (u0 <= 0x7Fu) {
        sz_out = 1u;
        return static_cast<int32_t>(u0);
    }
    if (u0 >= 0xC2u && u0 <= 0xDFu) {
        if (pos + 2u <= len) {
            const uint8_t u1 = p[pos + 1u];
            if ((u1 & 0xC0u) == 0x80u) {
                sz_out = 2u;
                return (static_cast<int32_t>(u0 - 0xC0u) << 6) | static_cast<int32_t>(u1 - 0x80u);
            }
        }
        sz_out = 1u;
        return -1;
    }
    if (u0 >= 0xE0u && u0 <= 0xEFu) {
        if (pos + 3u <= len) {
            const uint8_t u1 = p[pos + 1u];
            const uint8_t u2 = p[pos + 2u];
            if ((u1 & 0xC0u) == 0x80u && (u2 & 0xC0u) == 0x80u &&
                !(u0 == 0xE0u && u1 < 0xA0u) && !(u0 == 0xEDu && (u1 & 0xA0u) == 0xA0u)) {
                sz_out = 3u;
                return (static_cast<int32_t>(u0 - 0xE0u) << 12) |
                       (static_cast<int32_t>(u1 - 0x80u) << 6) |
                       static_cast<int32_t>(u2 - 0x80u);
            }
        }
        sz_out = 1u;
        return -1;
    }
    if (u0 >= 0xF0u && u0 <= 0xF4u) {
        if (pos + 4u <= len) {
            const uint8_t u1 = p[pos + 1u];
            const uint8_t u2 = p[pos + 2u];
            const uint8_t u3 = p[pos + 3u];
            if ((u1 & 0xC0u) == 0x80u && (u2 & 0xC0u) == 0x80u && (u3 & 0xC0u) == 0x80u &&
                !(u0 == 0xF0u && u1 < 0x90u) && !(u0 == 0xF4u && u1 > 0x8Fu)) {
                sz_out = 4u;
                return (static_cast<int32_t>(u0 - 0xF0u) << 18) |
                       (static_cast<int32_t>(u1 - 0x80u) << 12) |
                       (static_cast<int32_t>(u2 - 0x80u) << 6) |
                       static_cast<int32_t>(u3 - 0x80u);
            }
        }
        sz_out = 1u;
        return -1;
    }
    sz_out = 1u;
    return -1;
}

// Direct port of DuckDB 1.3.0 third_party/utf8proc/utf8proc.cpp:262-356
// (`utf8proc_grapheme_break_stateful`).
__device__ __forceinline__ bool GraphemeBreakStatefulDev(int32_t c1, int32_t c2, int32_t &state) {
    const uint8_t p1 = LookupGraphemePropsDev(c1);
    const uint8_t p2 = LookupGraphemePropsDev(c2);
    const uint8_t c1_bc = p1 & 0x1Fu;
    const uint8_t c2_bc = p2 & 0x1Fu;
    const uint8_t c1_icb = (p1 >> 5u) & 0x3u;
    const uint8_t c2_icb = (p2 >> 5u) & 0x3u;

    int32_t state_bc = state & 0xFF;
    int32_t state_icb = state >> 8;

    bool grapheme_break = false;

    // GB9c: Indic_Conjunct_Break state machine.
    if (state_icb == 0) {
        if (c1_icb == kIcbConsonant) {
            if (c2_icb == kIcbLinker) state_icb = 2;
            else if (c2_icb == kIcbExtend) state_icb = 1;
        }
    } else if (state_icb == 1) {
        if (c2_icb == kIcbLinker) state_icb = 2;
        else if (c2_icb != kIcbExtend) state_icb = 0;
    } else if (state_icb == 2) {
        if (c2_icb == kIcbConsonant) {
            state_icb = 0;
            // GB9c: do NOT break between Linker [Extend|Linker]* and Consonant.
            state_bc = kBcStart;
            state = state_bc + (state_icb << 8);
            return false;
        } else if (c2_icb != kIcbExtend && c2_icb != kIcbLinker) {
            state_icb = 0;
        }
    }

    if (state_bc == kBcStart) {
        state_bc = static_cast<int32_t>(c1_bc);
    }

    // Track Extended_Pictographic Extend* ZWJ sequence (GB11) and RI pairs (GB12/13).
    if (state_bc == kBcExtPict && c2_bc == kBcZwj) {
        state_bc = kBcEZwg;
    } else if (state_bc == kBcExtPict && c2_bc == kBcExtend) {
        // Stay in kBcExtPict across Extend codepoints.
    } else if (state_bc == kBcRegionalIndicator && c2_bc == kBcRegionalIndicator) {
        state_bc = kBcOther;
        state = state_bc + (state_icb << 8);
        return false;
    } else {
        if (c1_bc == kBcCr && c2_bc == kBcLf) {
            grapheme_break = false; // GB3
        } else if (c1_bc == kBcControl || c1_bc == kBcCr || c1_bc == kBcLf ||
                   c2_bc == kBcControl || c2_bc == kBcCr || c2_bc == kBcLf) {
            grapheme_break = true; // GB4, GB5
        } else if ((c1_bc == kBcL && (c2_bc == kBcL || c2_bc == kBcV ||
                                      c2_bc == kBcLv || c2_bc == kBcLvt)) ||
                   ((c1_bc == kBcLv || c1_bc == kBcV) && (c2_bc == kBcV || c2_bc == kBcT)) ||
                   ((c1_bc == kBcLvt || c1_bc == kBcT) && c2_bc == kBcT)) {
            grapheme_break = false; // GB6, GB7, GB8
        } else if (c2_bc == kBcExtend || c2_bc == kBcZwj) {
            grapheme_break = false; // GB9
        } else if (c2_bc == kBcSpacingMark) {
            grapheme_break = false; // GB9a
        } else if (c1_bc == kBcPrepend) {
            grapheme_break = false; // GB9b
        } else if (state_bc == kBcEZwg && c2_bc == kBcExtPict) {
            grapheme_break = false; // GB11
        } else {
            grapheme_break = true; // GB999
        }
        state_bc = grapheme_break ? kBcStart : static_cast<int32_t>(c2_bc);
        if (grapheme_break) state_icb = 0;
    }

    state = state_bc + (state_icb << 8);
    return grapheme_break;
}

// Advances from byte offset `start` to the byte offset immediately after one grapheme cluster.
__device__ __forceinline__ uint32_t NextGraphemeClusterDev(const uint8_t *p, uint32_t len,
                                                           uint32_t start) {
    if (start >= len) return len;
    uint32_t sz = 0u;
    int32_t prev = DecodeUtf8GraphemeCpDev(p, start, len, sz);
    uint32_t pos = start + sz;
    if (prev < 0) return pos;
    int32_t state = 0;
    while (pos < len) {
        uint32_t nsz = 0u;
        const int32_t next = DecodeUtf8GraphemeCpDev(p, pos, len, nsz);
        if (next < 0) break;
        if (GraphemeBreakStatefulDev(prev, next, state)) break;
        pos += nsz;
        prev = next;
    }
    return pos;
}

__device__ __forceinline__ bool IsAllAsciiDev(const uint8_t *p, uint32_t len) {
    for (uint32_t i = 0u; i < len; ++i) {
        if ((p[i] & 0x80u) != 0u) return false;
    }
    return true;
}

// Exact full-Unicode grapheme cluster reversal matching DuckDB reverse.cpp:
// pure ASCII strings use byte-reverse (so "\r\n" -> "\n\r" matching DuckDB's IsAscii fast path),
// non-ASCII strings reverse by exact utf8proc grapheme clusters!
__device__ __forceinline__ void ReverseGraphemeStringDev(const uint8_t *src, uint32_t len,
                                                         uint8_t *dst) {
    if (len == 0u) return;
    if (IsAllAsciiDev(src, len)) {
        for (uint32_t i = 0u; i < len; ++i) dst[i] = src[len - 1u - i];
        return;
    }
    uint32_t pos = 0u;
    uint32_t write_end = len;
    while (pos < len) {
        const uint32_t next_pos = NextGraphemeClusterDev(src, len, pos);
        const uint32_t clen = next_pos - pos;
        write_end -= clen;
        for (uint32_t k = 0u; k < clen; ++k) dst[write_end + k] = src[pos + k];
        pos = next_pos;
    }
}

__device__ __forceinline__ int64_t CountGraphemesDev(const uint8_t *p, uint32_t len) {
    if (len == 0u) return 0LL;
    if (IsAllAsciiDev(p, len)) return static_cast<int64_t>(len);
    int64_t count = 0LL;
    uint32_t pos = 0u;
    while (pos < len) {
        pos = NextGraphemeClusterDev(p, len, pos);
        ++count;
    }
    return count;
}

__device__ __forceinline__ bool SubstringStartEndGraphemeDev(int64_t input_size, int64_t offset,
                                                             int64_t length, int64_t &start,
                                                             int64_t &end) {
    if (length == 0LL) return false;
    if (offset > 0LL) {
        start = (offset - 1LL < input_size) ? (offset - 1LL) : input_size;
    } else if (offset < 0LL) {
        const int64_t s = input_size + offset;
        start = (s > 0LL) ? s : 0LL;
    } else {
        start = 0LL;
        --length;
        if (length <= 0LL) return false;
    }
    if (length > 0LL) {
        const int64_t e = start + length;
        end = (e < input_size) ? e : input_size;
    } else {
        end = start;
        const int64_t s = start + length;
        start = (s > 0LL) ? s : 0LL;
    }
    return start < end;
}

__device__ __forceinline__ void ComputeSubstringGraphemeSpanDev(const uint8_t *p, uint32_t slen,
                                                                int64_t offset, int64_t length,
                                                                bool has_len, uint32_t &rel_off,
                                                                uint32_t &out_len, bool &r_err) {
    rel_off = 0u;
    out_len = 0u;
    r_err = false;
    const int64_t eff_len = has_len ? length : kSubstrMaxBound;
    if (offset < kSubstrMinBound || offset > kSubstrMaxBound ||
        eff_len < kSubstrMinBound || eff_len > kSubstrMaxBound) {
        r_err = true;
        return;
    }
    if (slen == 0u || eff_len == 0LL) return;
    int64_t start_g = 0LL, end_g = 0LL;
    if (!SubstringStartEndGraphemeDev(static_cast<int64_t>(slen), offset, eff_len, start_g, end_g)) {
        return;
    }
    const uint32_t ascii_end =
        (end_g + 1LL < static_cast<int64_t>(slen)) ? static_cast<uint32_t>(end_g + 1LL) : slen;
    bool is_ascii = true;
    for (uint32_t i = 0u; i < ascii_end; ++i) {
        if ((p[i] & 0x80u) != 0u) {
            is_ascii = false;
            break;
        }
    }
    if (is_ascii) {
        rel_off = static_cast<uint32_t>(start_g);
        out_len = static_cast<uint32_t>(end_g - start_g);
        return;
    }
    if (offset < 0LL) {
        const int64_t total_g = CountGraphemesDev(p, slen);
        (void)SubstringStartEndGraphemeDev(total_g, offset, eff_len, start_g, end_g);
    }
    uint32_t pos = 0u;
    uint32_t byte_start = 0xFFFFFFFFu;
    uint32_t byte_end = slen;
    int64_t cur = 0LL;
    while (pos < slen) {
        if (cur == start_g) {
            byte_start = pos;
        } else if (cur == end_g) {
            byte_end = pos;
            break;
        }
        pos = NextGraphemeClusterDev(p, slen, pos);
        ++cur;
    }
    if (byte_start != 0xFFFFFFFFu && byte_start < byte_end) {
        rel_off = byte_start;
        out_len = byte_end - byte_start;
    }
}

__device__ __forceinline__ void ComputeLeftRightGraphemeSpanDev(const uint8_t *p, uint32_t slen,
                                                                int64_t n, bool u64_hi,
                                                                bool is_right, uint32_t &rel_off,
                                                                uint32_t &out_len) {
    rel_off = 0u;
    out_len = 0u;
    if (slen == 0u) return;
    const int64_t total_g = CountGraphemesDev(p, slen);
    int64_t start_g = 0LL;
    int64_t take_g = 0LL;
    if (!is_right) {
        if (u64_hi) {
            take_g = total_g;
        } else if (n >= 0LL) {
            take_g = (n < total_g) ? n : total_g;
        } else {
            const int64_t rem = (n == kDynI64Min) ? 0LL : (total_g + n);
            take_g = (rem > 0LL) ? rem : 0LL;
        }
        start_g = 0LL;
    } else {
        if (u64_hi) {
            take_g = total_g;
        } else if (n >= 0LL) {
            take_g = (n < total_g) ? n : total_g;
        } else if (n == kDynI64Min) {
            take_g = 0LL;
        } else {
            const int64_t drop = (-n < total_g) ? -n : total_g;
            take_g = total_g - drop;
        }
        start_g = total_g - take_g;
    }
    if (take_g <= 0LL) return;
    if (IsAllAsciiDev(p, slen)) {
        rel_off = static_cast<uint32_t>(start_g);
        out_len = static_cast<uint32_t>(take_g);
        return;
    }
    const int64_t end_g = start_g + take_g;
    uint32_t pos = 0u;
    uint32_t byte_start = slen;
    uint32_t byte_end = slen;
    int64_t cur = 0LL;
    while (pos < slen) {
        if (cur == start_g) byte_start = pos;
        if (cur == end_g) { byte_end = pos; break; }
        pos = NextGraphemeClusterDev(p, slen, pos);
        ++cur;
    }
    if (byte_start < byte_end) {
        rel_off = byte_start;
        out_len = byte_end - byte_start;
    }
}

template <bool SrcFsst>
__global__ void LengthGraphemeKernel(ExtStrInputDev src,
                                     const uint64_t *__restrict__ d_filter_bits,
                                     uint64_t row_count, int64_t *__restrict__ dst_i64,
                                     uint64_t *__restrict__ dst_valid,
                                     uint32_t *__restrict__ d_flags) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ BlockVNativeSegCache s_src_cache;
    const uint32_t tid = threadIdx.x;
    uint32_t l_null = 0u;
    uint32_t l_err = 0u;
    const bool cache_src = (src.row_count > 1ULL);
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        if (cache_src) LoadBlockVNativeSegCache(src, br, row_count, s_src_cache);
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        int64_t out_v = 0LL;
        if (row < row_count) {
            const bool active =
                (d_filter_bits == nullptr) ||
                tenzza::runtime::prim::BitmaskRowValid(d_filter_bits, row);
            if (!active) {
                l_null = 1u;
            } else {
                ExtStrRowRawOrFsst sp{};
                if (!ReadExtStrRowSpanCachedDev(src, row, cache_src ? &s_src_cache : nullptr, sp)) {
                    l_null = 1u;
                } else {
                    vf = 1u;
                    uint8_t sbuf[SrcFsst ? kFsstStackBufBytes : 1u];
                    const uint8_t *ptr = nullptr;
                    uint32_t slen = 0u;
                    if (!DecodeRawOrFsstToBufDev(sp, SrcFsst ? sbuf : nullptr,
                                                 SrcFsst ? kFsstStackBufBytes : 0u, ptr, slen)) {
                        l_err |= kExtFlagUnsup;
                    } else {
                        out_v = CountGraphemesDev(ptr, slen);
                    }
                }
            }
            dst_i64[row] = out_v;
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }
    if (l_null) atomicOr(&d_flags[0], 1u);
    if (l_err) atomicOr(&d_flags[1], l_err);
}

template <bool SrcFsst>
__global__ void SliceGraphemeMeasureKernel(ExtStrInputDev src, DynIntInputDev arg1,
                                           DynIntInputDev arg2, uint8_t has_arg2, uint8_t mode,
                                           const uint64_t *__restrict__ d_filter_bits,
                                           uint64_t row_count, uint32_t *__restrict__ d_rel_off,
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
    uint32_t l_null = 0u;
    uint32_t l_err = 0u;
    uint64_t tbytes = 0ULL;
    const bool cache_src = (src.row_count > 1ULL);
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        if (cache_src) LoadBlockVNativeSegCache(src, br, row_count, s_src_cache);
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        uint32_t rel_off = 0u;
        uint32_t out_len = 0u;
        if (row < row_count) {
            const bool active =
                (d_filter_bits == nullptr) ||
                tenzza::runtime::prim::BitmaskRowValid(d_filter_bits, row);
            if (!active) {
                l_null = 1u;
            } else {
                ExtStrRowRawOrFsst sp{};
                int64_t v1 = 0LL, v2 = 0LL;
                bool u1_hi = false, u2_hi = false;
                const bool ok = ReadExtStrRowSpanCachedDev(
                                    src, row, cache_src ? &s_src_cache : nullptr, sp) &&
                                ReadDynIntRowDev(arg1, row, v1, u1_hi) &&
                                (!has_arg2 || ReadDynIntRowDev(arg2, row, v2, u2_hi));
                if (!ok) {
                    l_null = 1u;
                } else {
                    vf = 1u;
                    uint8_t sbuf[SrcFsst ? kFsstStackBufBytes : 1u];
                    const uint8_t *ptr = nullptr;
                    uint32_t slen = 0u;
                    if (!DecodeRawOrFsstToBufDev(sp, SrcFsst ? sbuf : nullptr,
                                                 SrcFsst ? kFsstStackBufBytes : 0u, ptr, slen)) {
                        l_err |= kExtFlagUnsup;
                    } else if (mode == TENZZA_STR_DYN_SUBSTRING_GRAPHEME) {
                        bool r_err = false;
                        if (u1_hi || (has_arg2 && u2_hi)) {
                            r_err = true;
                        } else {
                            ComputeSubstringGraphemeSpanDev(ptr, slen, v1, v2, has_arg2 != 0u,
                                                            rel_off, out_len, r_err);
                        }
                        if (r_err) l_err |= kDynFlagRangeErr;
                    } else {
                        ComputeLeftRightGraphemeSpanDev(
                            ptr, slen, v1, u1_hi, mode == TENZZA_STR_DYN_RIGHT_GRAPHEME,
                            rel_off, out_len);
                    }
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

inline int32_t EvalGraphemeOpsHost(const TenzzaColumnView *inputs, uint32_t num_inputs,
                                   uint8_t mode, uint8_t sep_is_null, TenzzaColumnView *dst_out,
                                   int32_t device_id) {
    const bool is_len = (mode == TENZZA_STR_DYN_LENGTH_GRAPHEME);
    ResetOutView(dst_out, is_len ? TENZZA_DTYPE_I64 : TENZZA_DTYPE_VARCHAR);
    if (!inputs || num_inputs == 0u) return TENZZA_STRING_ERR_INVALID_ARG;
    const bool has_fv = (sep_is_null != 0u);
    if (has_fv && num_inputs < 2u) return TENZZA_STRING_ERR_INVALID_ARG;
    const uint32_t op_in = has_fv ? (num_inputs - 1u) : num_inputs;
    if (is_len && op_in != 1u) return TENZZA_STRING_ERR_INVALID_ARG;
    if ((mode == TENZZA_STR_DYN_LEFT_GRAPHEME || mode == TENZZA_STR_DYN_RIGHT_GRAPHEME) &&
        op_in != 2u) {
        return TENZZA_STRING_ERR_INVALID_ARG;
    }
    if (mode == TENZZA_STR_DYN_SUBSTRING_GRAPHEME && op_in != 2u && op_in != 3u) {
        return TENZZA_STRING_ERR_INVALID_ARG;
    }
    const uint64_t *d_fb = has_fv ? inputs[num_inputs - 1u].d_valid_bits : nullptr;
    const uint64_t fr = has_fv ? inputs[num_inputs - 1u].row_count : 0ULL;

    const int32_t drc = ValidateDevice(device_id);
    if (drc != TENZZA_STRING_OK) return drc;

    std::vector<std::shared_ptr<GpuColEntry>> pinned;
    ExtStrInputDev src{};
    const int32_t s_rc = ResolveStringInput(inputs[0], src, pinned);
    if (s_rc != TENZZA_STRING_OK) return s_rc;
    DynIntInputDev a1{}, a2{};
    if (!is_len) {
        const int32_t r1 = ResolveIntInput(inputs[1], a1);
        if (r1 != TENZZA_STRING_OK) return r1;
        if (op_in == 3u) {
            const int32_t r2 = ResolveIntInput(inputs[2], a2);
            if (r2 != TENZZA_STRING_OK) return r2;
        }
    }

    bool any_zero = (src.row_count == 0ULL) || (!is_len && a1.row_count == 0ULL) ||
                    (op_in == 3u && a2.row_count == 0ULL);
    uint64_t nrows = src.row_count;
    if (!is_len && a1.row_count > nrows) nrows = a1.row_count;
    if (op_in == 3u && a2.row_count > nrows) nrows = a2.row_count;
    if (has_fv && fr > nrows) nrows = fr;
    if (any_zero || nrows == 0ULL) return TENZZA_STRING_OK;
    if ((src.row_count != nrows && src.row_count != 1ULL) ||
        (!is_len && a1.row_count != nrows && a1.row_count != 1ULL) ||
        (op_in == 3u && a2.row_count != nrows && a2.row_count != 1ULL) ||
        (has_fv && d_fb != nullptr && fr != nrows)) {
        return TENZZA_STRING_ERR_INVALID_ARG;
    }

    const bool has_fsst = (src.kind == kInVNativeFsst);
    const uint32_t grid = GridBlocksFor(nrows);

    if (is_len) {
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
        if (has_fsst) {
            LengthGraphemeKernel<true><<<grid, kBlockThreads, 0, stream>>>(
                src, d_fb, nrows, b_data.As<int64_t>(), b_valid.As<uint64_t>(), d_meta->flags);
        } else {
            LengthGraphemeKernel<false><<<grid, kBlockThreads, 0, stream>>>(
                src, d_fb, nrows, b_data.As<int64_t>(), b_valid.As<uint64_t>(), d_meta->flags);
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

    // Slice grapheme (LEFT / RIGHT / SUBSTRING)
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
    size_t need = AlignUp(sizeof(DynStringMeasureMeta)) +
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
    if (has_fsst) {
        SliceGraphemeMeasureKernel<true><<<grid, kBlockThreads, 0, stream>>>(
            src, a1, a2, (op_in == 3u) ? 1u : 0u, mode, d_fb, nrows, d_rel, b_lens.As<uint32_t>(),
            b_offs.As<uint32_t>(), b_valid.As<uint64_t>(), d_meta->flags, &d_meta->total_bytes);
    } else {
        SliceGraphemeMeasureKernel<false><<<grid, kBlockThreads, 0, stream>>>(
            src, a1, a2, (op_in == 3u) ? 1u : 0u, mode, d_fb, nrows, d_rel, b_lens.As<uint32_t>(),
            b_offs.As<uint32_t>(), b_valid.As<uint64_t>(), d_meta->flags, &d_meta->total_bytes);
    }
    auto *hm = reinterpret_cast<DynStringMeasureMeta *>(sc.h_meta());
    if (!FinishDynStringMeasure(stream, d_temp, temp_bytes, b_lens.As<uint32_t>(),
                                b_offs.As<uint32_t>(), scan_count, d_meta, hm)) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    guard.dirty = false;
    if ((hm->flags[1] & kDynFlagRangeErr) != 0u) {
        dst_out->has_nulls = 2u;
        return TENZZA_STRING_ERR_INVALID_ARG;
    }
    if ((hm->flags[1] & kExtFlagUnsup) != 0u) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
    if (hm->total_bytes > kMaxU32) return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;
    const uint64_t total_bytes = static_cast<uint64_t>(hm->total_bytes);
    if (total_bytes > 0ULL) {
        if (!b_data.Alloc(total_bytes)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
        guard.dirty = true;
        DynamicSliceCopyKernel<<<grid, kBlockThreads, 0, stream>>>(
            src, d_rel, b_offs.As<uint32_t>(), b_lens.As<uint32_t>(), nrows, b_data.As<uint8_t>());
        if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        guard.dirty = false;
    }
    dst_out->d_data = b_data.Release();
    dst_out->d_offs = b_offs.As<uint32_t>();
    b_offs.Release();
    dst_out->d_lens = b_lens.As<uint32_t>();
    b_lens.Release();
    if (hm->flags[0] != 0u) {
        dst_out->d_valid_bits = static_cast<uint64_t *>(b_valid.Release());
        dst_out->has_nulls = 1u;
    }
    dst_out->row_count = nrows;
    dst_out->byte_count = total_bytes;
    return TENZZA_STRING_OK;
}

} // namespace r7_grapheme
} // namespace tenzza::string::ext
