// SPDX-License-Identifier: Apache-2.0
// Portable GPU device FSST cursor, predicate, strpos, length, trim, slice,
// and transform decoding helpers for compressed string operations.
#pragma once

#include "string/string_compressed_common.hpp"

namespace tenzza::string::s1 {

struct FsstCursor {
    uint32_t ci = 0u, rem = 0u, byte_pos = 0u;
    uint64_t word = 0ULL;

    __device__ __forceinline__ bool NextByte(const uint8_t *p, uint32_t clen,
                                             const uint64_t *s_sym, const uint8_t *s_slen,
                                             uint8_t &out_b) {
        while (rem == 0u) {
            if (ci >= clen) return false;
            const uint8_t c = p[ci];
            if (c == 255u) {
                if (ci + 1u < clen) { out_b = p[ci + 1u]; ci += 2u; ++byte_pos; return true; }
                ci += 2u;
                return false;
            }
            word = s_sym[c];
            rem = static_cast<uint32_t>(s_slen[c]);
            ++ci;
        }
        out_b = static_cast<uint8_t>(word & 0xFFu);
        word >>= 8u;
        --rem;
        ++byte_pos;
        return true;
    }

    __device__ __forceinline__ bool SkipTo(uint32_t target, const uint8_t *p, uint32_t clen,
                                           const uint64_t *s_sym, const uint8_t *s_slen) {
        if (byte_pos > target) return false;
        if (rem > 0u) {
            const uint32_t need = target - byte_pos;
            if (need < rem) { word >>= (need << 3u); rem -= need; byte_pos = target; return true; }
            byte_pos += rem;
            rem = 0u;
            word = 0ULL;
        }
        while (byte_pos < target) {
            if (ci >= clen) return false;
            const uint8_t c = p[ci];
            if (c == 255u) {
                if (ci + 1u >= clen) { ci += 2u; return false; }
                ++byte_pos;
                ci += 2u;
            } else {
                const uint32_t L = static_cast<uint32_t>(s_slen[c]);
                if (byte_pos + L <= target) { byte_pos += L; ++ci; }
                else {
                    const uint32_t drop = target - byte_pos;
                    word = s_sym[c] >> (drop << 3u);
                    rem = L - drop;
                    byte_pos = target;
                    ++ci;
                    return true;
                }
            }
        }
        return byte_pos == target;
    }
};

__device__ __forceinline__ bool FsstMatchExact(FsstCursor &cur, const uint8_t *p, uint32_t clen,
                                               const uint64_t *s_sym, const uint8_t *s_slen,
                                               const uint8_t *pat, const uint8_t *wmask, uint32_t L,
                                               uint8_t ci) {
    for (uint32_t j = 0u; j < L; ++j) {
        uint8_t b = 0u;
        if (!cur.NextByte(p, clen, s_sym, s_slen, b)) return false;
        if (!wmask || wmask[j] == 0u) {
            const uint8_t mb = ci ? AsciiToLower(b) : b;
            if (mb != pat[j]) return false;
        }
    }
    return true;
}

__device__ __forceinline__ bool FsstFindEarliestSeg(FsstCursor &cur, const uint8_t *p,
                                                    uint32_t clen, const uint64_t *s_sym,
                                                    const uint8_t *s_slen,
                                                    const CompiledPatternDev &cp, uint32_t s,
                                                    const uint64_t *s_cm) {
    const uint32_t L = cp.seg_lengths[s];
    if (L == 0u) return true;
    if (cp.use_shift_and && s_cm) {
        const uint32_t bbase = static_cast<uint32_t>(cp.seg_bit_base[s]);
        const uint64_t accept = 1ULL << (L - 1u);
        uint64_t state = 0ULL;
        uint8_t b = 0u;
        while (cur.NextByte(p, clen, s_sym, s_slen, b)) {
            state = ((state << 1u) | 1ULL) & (s_cm[b] >> bbase);
            if (state & accept) return true;
        }
        return false;
    }
    const uint32_t off = cp.seg_offsets[s];
    const uint8_t *seg_pat = cp.d_pat + off;
    if (!cp.has_wildcard && cp.d_kmp_pi) {
        const uint32_t *pi = cp.d_kmp_pi + cp.seg_pi_base[s];
        uint32_t q = 0u;
        uint8_t b = 0u;
        while (cur.NextByte(p, clen, s_sym, s_slen, b)) {
            const uint8_t mb = cp.case_insensitive ? AsciiToLower(b) : b;
            while (q > 0u && seg_pat[q] != mb) q = pi[q - 1u];
            if (seg_pat[q] == mb) ++q;
            if (q == L) return true;
        }
        return false;
    }
    const uint8_t *seg_wm = cp.d_wmask ? (cp.d_wmask + off) : nullptr;
    while (true) {
        FsstCursor probe = cur;
        if (FsstMatchExact(probe, p, clen, s_sym, s_slen, seg_pat, seg_wm, L,
                           cp.case_insensitive)) {
            cur = probe;
            return true;
        }
        uint8_t dummy = 0u;
        if (!cur.NextByte(p, clen, s_sym, s_slen, dummy)) return false;
    }
}

__device__ __forceinline__ bool FsstEvalPredicate(int32_t op_kind, const uint8_t *seg_bytes,
                                                  uint32_t coff, uint32_t clen,
                                                  const uint64_t *s_sym, const uint8_t *s_slen,
                                                  const CompiledPatternDev &cp,
                                                  const uint64_t *s_cm) {
    if (clen == 0u) return FlatEvalPredicate(op_kind, nullptr, 0u, cp, s_cm);
    if (op_kind >= TENZZA_STR_OP_EQ && op_kind <= TENZZA_STR_OP_GE) {
        return EvalOrderCmp(op_kind,
                            FsstCompareFlat(seg_bytes, coff, clen, s_sym, s_slen, cp.d_pat, cp.total_len));
    }
    const uint8_t *p = seg_bytes + coff;
    FsstCursor cur{};
    bool matched = false;
    if (op_kind == TENZZA_STR_OP_PREFIX) {
        const uint32_t L = cp.seg_lengths[0];
        matched = (L == 0u) || FsstMatchExact(cur, p, clen, s_sym, s_slen, cp.d_pat, cp.d_wmask, L,
                                              cp.case_insensitive);
    } else if (op_kind == TENZZA_STR_OP_SUFFIX) {
        const uint32_t L = cp.seg_lengths[0];
        if (L == 0u) matched = true;
        else {
            const uint32_t dlen = FsstMeasureLen(seg_bytes, coff, clen, s_slen);
            matched = (dlen >= L) && cur.SkipTo(dlen - L, p, clen, s_sym, s_slen) &&
                      FsstMatchExact(cur, p, clen, s_sym, s_slen, cp.d_pat, cp.d_wmask, L,
                                     cp.case_insensitive);
        }
    } else if (op_kind == TENZZA_STR_OP_CONTAINS) {
        matched = FsstFindEarliestSeg(cur, p, clen, s_sym, s_slen, cp, 0u, s_cm);
    } else {
        auto seg_cur = [&](uint32_t s) {
            const uint32_t off = cp.seg_offsets[s], L = cp.seg_lengths[s];
            return L == 0u || FsstMatchExact(cur, p, clen, s_sym, s_slen, cp.d_pat + off,
                                             cp.d_wmask ? (cp.d_wmask + off) : nullptr, L,
                                             cp.case_insensitive);
        };
        matched = EvalMultiLikeGeneric(
            cp, false,
            [&]() { uint8_t x = 0u; return seg_cur(0u) && !cur.NextByte(p, clen, s_sym, s_slen, x); },
            [&]() { return seg_cur(0u); },
            [&](uint32_t s) { return FsstFindEarliestSeg(cur, p, clen, s_sym, s_slen, cp, s, s_cm); },
            [&]() {
                const uint32_t k = cp.num_segments - 1u, L = cp.seg_lengths[k];
                if (L == 0u) return true;
                const uint32_t dlen = FsstMeasureLen(seg_bytes, coff, clen, s_slen);
                return dlen >= L && dlen - L >= cur.byte_pos &&
                       cur.SkipTo(dlen - L, p, clen, s_sym, s_slen) && seg_cur(k);
            });
    }
    return cp.negated ? !matched : matched;
}

__device__ __forceinline__ uint32_t FsstEvalStrpos(
    const uint8_t *seg_bytes, uint32_t coff, uint32_t clen, const uint64_t *s_sym,
    const uint8_t *s_slen, const uint8_t *s_utf8, const CompiledPatternDev &cp,
    const uint64_t *s_cm) {
    (void)s_utf8;
    const uint32_t L = cp.seg_lengths[0];
    if (L == 0u) return 1u;
    if (clen == 0u) return 0u;
    const uint8_t *p = seg_bytes + coff;
    const uint32_t off = cp.seg_offsets[0];
    const uint8_t *seg_pat = cp.d_pat + off;
    auto count_needle_cp = [&]() -> uint32_t {
        uint32_t ncp = 0u;
        for (uint32_t j = 0u; j < L; ++j) {
            if ((seg_pat[j] & 0xC0u) != 0x80u) ++ncp;
        }
        return ncp;
    };
    FsstCursor cur{};
    if (cp.use_shift_and && s_cm) {
        const uint32_t bbase = static_cast<uint32_t>(cp.seg_bit_base[0]);
        const uint64_t accept = 1ULL << (L - 1u);
        uint64_t state = 0ULL;
        uint32_t cp_total = 0u;
        uint8_t b = 0u;
        while (cur.NextByte(p, clen, s_sym, s_slen, b)) {
            cp_total += static_cast<uint32_t>((b & 0xC0u) != 0x80u);
            state = ((state << 1u) | 1ULL) & (s_cm[b] >> bbase);
            if (state & accept) return 1u + (cp_total - count_needle_cp());
        }
        return 0u;
    }
    if (!cp.has_wildcard && cp.d_kmp_pi) {
        const uint32_t *pi = cp.d_kmp_pi + cp.seg_pi_base[0];
        uint32_t q = 0u, cp_total = 0u;
        uint8_t b = 0u;
        while (cur.NextByte(p, clen, s_sym, s_slen, b)) {
            cp_total += static_cast<uint32_t>((b & 0xC0u) != 0x80u);
            const uint8_t mb = cp.case_insensitive ? AsciiToLower(b) : b;
            while (q > 0u && seg_pat[q] != mb) q = pi[q - 1u];
            if (seg_pat[q] == mb) ++q;
            if (q == L) return 1u + (cp_total - count_needle_cp());
        }
        return 0u;
    }
    const uint8_t *seg_wm = cp.d_wmask ? (cp.d_wmask + off) : nullptr;
    uint32_t cp_start = 0u;
    while (true) {
        FsstCursor probe = cur;
        if (FsstMatchExact(probe, p, clen, s_sym, s_slen, seg_pat, seg_wm, L,
                           cp.case_insensitive)) {
            return 1u + cp_start;
        }
        uint8_t dummy = 0u;
        if (!cur.NextByte(p, clen, s_sym, s_slen, dummy)) return 0u;
        cp_start += static_cast<uint32_t>((dummy & 0xC0u) != 0x80u);
    }
}

__device__ __forceinline__ void FsstFindTrimSlice(
    const uint8_t *seg_bytes, uint32_t coff, uint32_t clen, const uint64_t *s_sym,
    const uint8_t *s_slen, int32_t op_kind, uint32_t &out_begin, uint32_t &out_len) {
    out_begin = 0u;
    out_len = 0u;
    if (clen == 0u) return;
    const uint8_t *p = seg_bytes + coff;
    FsstCursor cur{};
    bool seen_non_ws = false;
    uint32_t first_non_ws = 0u, last_non_ws_end = 0u;
    uint8_t b0 = 0u;
    while (cur.NextByte(p, clen, s_sym, s_slen, b0)) {
        const uint32_t cp_start = cur.byte_pos - 1u;
        bool is_zs = false;
        if (b0 == 0x20u) {
            is_zs = true;
        } else if (b0 == 0xC2u) {
            FsstCursor probe = cur;
            uint8_t b1 = 0u;
            if (probe.NextByte(p, clen, s_sym, s_slen, b1) && b1 == 0xA0u) {
                cur = probe;
                is_zs = true;
            }
        } else if (b0 == 0xE1u || b0 == 0xE2u || b0 == 0xE3u) {
            FsstCursor probe = cur;
            uint8_t b1 = 0u, b2 = 0u;
            if (probe.NextByte(p, clen, s_sym, s_slen, b1) &&
                probe.NextByte(p, clen, s_sym, s_slen, b2)) {
                if ((b0 == 0xE1u && b1 == 0x9Au && b2 == 0x80u) ||
                    (b0 == 0xE2u &&
                     ((b1 == 0x80u && ((b2 >= 0x80u && b2 <= 0x8Au) || b2 == 0xAFu)) ||
                      (b1 == 0x81u && b2 == 0x9Fu))) ||
                    (b0 == 0xE3u && b1 == 0x80u && b2 == 0x80u)) {
                    cur = probe;
                    is_zs = true;
                }
            }
        }
        if (!is_zs) {
            if (!seen_non_ws) {
                first_non_ws = cp_start;
                seen_non_ws = true;
            }
            last_non_ws_end = cur.byte_pos;
        }
    }
    if (!seen_non_ws) return;
    const uint32_t total = cur.byte_pos;
    if (op_kind == TENZZA_STR_OP_LTRIM_WS) {
        out_begin = first_non_ws;
        out_len = total - first_non_ws;
    } else if (op_kind == TENZZA_STR_OP_RTRIM_WS) {
        out_begin = 0u;
        out_len = last_non_ws_end;
    } else {
        out_begin = first_non_ws;
        out_len = last_non_ws_end - first_non_ws;
    }
}

__device__ __forceinline__ uint32_t FsstMeasureLenAndCheckAscii(
    const uint8_t *seg_bytes, uint32_t coff, uint32_t clen, const uint8_t *s_slen,
    const uint8_t *s_non_ascii, bool &has_non_ascii) {
    uint32_t out = 0u;
    bool non_ascii = false;
    const uint8_t *p = seg_bytes + coff;
    for (uint32_t i = 0u; i < clen;) {
        const uint8_t c = p[i];
        if (c == 255u) {
            if (i + 1u < clen) {
                if ((p[i + 1u] & 0x80u) != 0u) non_ascii = true;
                out += 1u;
            }
            i += 2u;
        } else {
            if (s_non_ascii[c] != 0u) non_ascii = true;
            out += static_cast<uint32_t>(s_slen[c]);
            i += 1u;
        }
    }
    has_non_ascii = non_ascii;
    return out;
}

template <bool ToUpper>
__device__ __forceinline__ uint32_t FsstMeasureLenAndCheckUtf8Bmp(
    const uint8_t *seg_bytes, uint32_t coff, uint32_t clen, const uint64_t *s_sym,
    const uint8_t *s_slen, const uint8_t *s_non_ascii, bool &unsupported) {
    bool non_ascii = false;
    const uint32_t dec_len =
        FsstMeasureLenAndCheckAscii(seg_bytes, coff, clen, s_slen, s_non_ascii, non_ascii);
    if (!non_ascii) {
        unsupported = false;
        return dec_len;
    }
    const uint8_t *p = seg_bytes + coff;
    FsstCursor cur{};
    uint8_t b0 = 0u;
    uint32_t out_len = 0u;
    while (cur.NextByte(p, clen, s_sym, s_slen, b0)) {
        if (b0 < 0x80u) {
            ++out_len;
            continue;
        }
        if (b0 >= 0xC2u && b0 <= 0xDFu) {
            uint8_t b1 = 0u;
            if (!cur.NextByte(p, clen, s_sym, s_slen, b1) || (b1 & 0xC0u) != 0x80u) {
                unsupported = true;
                return 0u;
            }
            const uint32_t cp =
                (static_cast<uint32_t>(b0 & 0x1Fu) << 6u) | static_cast<uint32_t>(b1 & 0x3Fu);
            out_len += tenzza::string::utf8_case::Utf8CodepointBytes(
                tenzza::string::utf8_case::LookupUnicodeCase<ToUpper>(cp));
            continue;
        }
        if (b0 >= 0xE0u && b0 <= 0xEFu) {
            uint8_t b1 = 0u, b2 = 0u;
            if (!cur.NextByte(p, clen, s_sym, s_slen, b1) ||
                !cur.NextByte(p, clen, s_sym, s_slen, b2) || (b1 & 0xC0u) != 0x80u ||
                (b2 & 0xC0u) != 0x80u || (b0 == 0xE0u && b1 < 0xA0u) ||
                (b0 == 0xEDu && b1 >= 0xA0u)) {
                unsupported = true;
                return 0u;
            }
            const uint32_t cp = (static_cast<uint32_t>(b0 & 0x0Fu) << 12u) |
                                (static_cast<uint32_t>(b1 & 0x3Fu) << 6u) |
                                static_cast<uint32_t>(b2 & 0x3Fu);
            out_len += tenzza::string::utf8_case::Utf8CodepointBytes(
                tenzza::string::utf8_case::LookupUnicodeCase<ToUpper>(cp));
            continue;
        }
        if (b0 >= 0xF0u && b0 <= 0xF4u) {
            uint8_t b1 = 0u, b2 = 0u, b3 = 0u;
            if (!cur.NextByte(p, clen, s_sym, s_slen, b1) ||
                !cur.NextByte(p, clen, s_sym, s_slen, b2) ||
                !cur.NextByte(p, clen, s_sym, s_slen, b3) || (b1 & 0xC0u) != 0x80u ||
                (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u || (b0 == 0xF0u && b1 < 0x90u) ||
                (b0 == 0xF4u && b1 >= 0x90u)) {
                unsupported = true;
                return 0u;
            }
            const uint32_t cp = (static_cast<uint32_t>(b0 & 0x07u) << 18u) |
                                (static_cast<uint32_t>(b1 & 0x3Fu) << 12u) |
                                (static_cast<uint32_t>(b2 & 0x3Fu) << 6u) |
                                static_cast<uint32_t>(b3 & 0x3Fu);
            out_len += tenzza::string::utf8_case::Utf8CodepointBytes(
                tenzza::string::utf8_case::LookupUnicodeCase<ToUpper>(cp));
            continue;
        }
        unsupported = true;
        return 0u;
    }
    unsupported = false;
    return out_len;
}

__device__ __forceinline__ void FsstFindTrimCharsSlice(
    const uint8_t *seg_bytes, uint32_t coff, uint32_t clen, const uint64_t *s_sym,
    const uint8_t *s_slen, int32_t op_kind, const tenzza::string::utf8_case::TrimCharsSpec &spec,
    uint32_t &out_begin, uint32_t &out_len) {
    out_begin = 0u;
    out_len = 0u;
    if (clen == 0u) return;
    if (spec.has_ascii == 0u && spec.num_mb == 0u) {
        out_len = FsstMeasureLen(seg_bytes, coff, clen, s_slen);
        return;
    }
    const uint8_t *p = seg_bytes + coff;
    FsstCursor cur{};
    bool seen_non_trim = false;
    uint32_t first_non_trim = 0u, last_non_trim_end = 0u;
    uint8_t b0 = 0u;
    while (cur.NextByte(p, clen, s_sym, s_slen, b0)) {
        const uint32_t cp_start = cur.byte_pos - 1u;
        bool is_trim = false;
        if (b0 < 0x80u) {
            is_trim = tenzza::string::utf8_case::TrimCharsContains(spec, static_cast<uint32_t>(b0));
        } else if (spec.num_mb > 0u) {
            uint8_t buf[4]{b0, 0u, 0u, 0u};
            uint32_t need_extra = 0u;
            if (b0 >= 0xC2u && b0 <= 0xDFu) need_extra = 1u;
            else if (b0 >= 0xE0u && b0 <= 0xEFu) need_extra = 2u;
            else if (b0 >= 0xF0u && b0 <= 0xF4u) need_extra = 3u;
            if (need_extra > 0u) {
                FsstCursor probe = cur;
                bool ok = true;
                for (uint32_t j = 0u; j < need_extra; ++j) {
                    if (!probe.NextByte(p, clen, s_sym, s_slen, buf[1u + j])) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    uint32_t cp = 0u;
                    if (tenzza::string::utf8_case::DecodeUtf8CodepointForward(buf, 1u + need_extra, cp) ==
                        1u + need_extra) {
                        cur = probe;
                        is_trim = tenzza::string::utf8_case::TrimCharsContains(spec, cp);
                    }
                }
            }
        }
        if (!is_trim) {
            if (!seen_non_trim) {
                first_non_trim = cp_start;
                seen_non_trim = true;
            }
            last_non_trim_end = cur.byte_pos;
        }
    }
    if (!seen_non_trim) return;
    const uint32_t total = cur.byte_pos;
    if (op_kind == TENZZA_STR_OP_LTRIM_CHARS) {
        out_begin = first_non_trim;
        out_len = total - first_non_trim;
    } else if (op_kind == TENZZA_STR_OP_RTRIM_CHARS) {
        out_begin = 0u;
        out_len = last_non_trim_end;
    } else {
        out_begin = first_non_trim;
        out_len = last_non_trim_end - first_non_trim;
    }
}

__device__ __forceinline__ void FsstFindSubstrSlice(const uint8_t *seg_bytes, uint32_t coff,
                                                    uint32_t clen, const uint64_t *s_sym,
                                                    const uint8_t *s_slen, const uint8_t *s_utf8,
                                                    const SliceParamsDev &sp, uint32_t &out_begin,
                                                    uint32_t &out_len);

__device__ __forceinline__ void FsstFindLeftRightSlice(
    const uint8_t *seg_bytes, uint32_t coff, uint32_t clen, const uint64_t *s_sym,
    const uint8_t *s_slen, const uint8_t *s_utf8, int64_t n, bool is_right,
    uint32_t &out_begin, uint32_t &out_len) {
    out_begin = 0u;
    out_len = 0u;
    if (clen == 0u || n == 0) return;
    const uint32_t total_cp = FsstMeasureUtf8Len(seg_bytes, coff, clen, s_utf8);
    if (total_cp == 0u) return;
    uint32_t cs = 0u, ce = 0u;
    if (!is_right) {
        if (n > 0) {
            const uint64_t keep = static_cast<uint64_t>(n);
            cs = 0u;
            ce = (keep >= static_cast<uint64_t>(total_cp)) ? total_cp : static_cast<uint32_t>(keep);
        } else {
            const uint64_t drop = static_cast<uint64_t>(-(n + 1)) + 1ULL;
            if (drop >= static_cast<uint64_t>(total_cp)) return;
            cs = 0u;
            ce = total_cp - static_cast<uint32_t>(drop);
        }
    } else {
        if (n > 0) {
            const uint64_t keep = static_cast<uint64_t>(n);
            cs = (keep >= static_cast<uint64_t>(total_cp)) ? 0u
                                                           : (total_cp - static_cast<uint32_t>(keep));
            ce = total_cp;
        } else {
            const uint64_t drop = static_cast<uint64_t>(-(n + 1)) + 1ULL;
            if (drop >= static_cast<uint64_t>(total_cp)) return;
            cs = static_cast<uint32_t>(drop);
            ce = total_cp;
        }
    }
    if (cs >= ce) return;
    SliceParamsDev tmp{};
    tmp.start_pos = static_cast<int64_t>(cs) + 1;
    tmp.slice_len = static_cast<int64_t>(ce - cs);
    tmp.is_utf8 = 1u;
    FsstFindSubstrSlice(seg_bytes, coff, clen, s_sym, s_slen, s_utf8, tmp, out_begin, out_len);
}

__device__ __forceinline__ void FsstFindSubstrSlice(const uint8_t *seg_bytes, uint32_t coff,
                                                    uint32_t clen, const uint64_t *s_sym,
                                                    const uint8_t *s_slen, const uint8_t *s_utf8,
                                                    const SliceParamsDev &sp, uint32_t &out_begin,
                                                    uint32_t &out_len) {
    out_begin = out_len = 0u;
    if (clen == 0u || sp.slice_len == 0) return;
    const uint32_t total = sp.is_utf8 ? FsstMeasureUtf8Len(seg_bytes, coff, clen, s_utf8)
                                      : FsstMeasureLen(seg_bytes, coff, clen, s_slen);
    uint32_t us = 0u, ue = 0u;
    ComputeDuckDbSliceRange(total, sp.start_pos, sp.slice_len, us, ue);
    if (us >= ue) return;
    if (!sp.is_utf8) { out_begin = us; out_len = ue - us; return; }

    const uint8_t *p = seg_bytes + coff;
    uint32_t cp = 0u, bpos = 0u, bstart = 0u, bend = 0u;
    bool got_s = false, got_e = false;
    auto step = [&](uint8_t b) {
        if ((b & 0xC0u) != 0x80u) {
            if (!got_s && cp == us) { bstart = bpos; got_s = true; }
            if (cp == ue) { bend = bpos; got_e = true; return; }
            ++cp;
        }
        ++bpos;
    };
    for (uint32_t i = 0u; i < clen && !got_e;) {
        const uint8_t c = p[i];
        if (c == 255u) { if (i + 1u < clen) step(p[i + 1u]); i += 2u; }
        else {
            const uint32_t L = s_slen[c], U = s_utf8[c];
            if ((!got_s && cp + U <= us) || (got_s && ue < total && cp + U <= ue)) {
                cp += U;
                bpos += L;
            } else if (got_s && ue == total) {
                bpos += L;
            } else {
                uint64_t w = s_sym[c];
                for (uint32_t k = 0u; k < L && !got_e; ++k, w >>= 8u) {
                    step(static_cast<uint8_t>(w & 0xFFu));
                }
            }
            ++i;
        }
    }
    if (!got_s) return;
    if (!got_e) bend = bpos;
    out_begin = bstart;
    out_len = (bend >= bstart) ? (bend - bstart) : 0u;
}

template <int CaseMode = 0>
__device__ __forceinline__ void FsstDecodeSliceTo(const uint8_t *seg_bytes, uint32_t coff,
                                                  uint32_t clen, const uint64_t *s_sym,
                                                  const uint8_t *s_slen, uint32_t sbegin,
                                                  uint32_t slen, uint8_t *dst) {
    if (slen == 0u || clen == 0u) return;
    const uint8_t *p = seg_bytes + coff;
    FsstCursor cur{};
    if (!cur.SkipTo(sbegin, p, clen, s_sym, s_slen)) return;
    if constexpr (CaseMode == 3 || CaseMode == 4) {
        constexpr bool kToUpper = (CaseMode == 4);
        uint32_t k = 0u;
        while (k < slen) {
            uint8_t b0 = 0u;
            if (!cur.NextByte(p, clen, s_sym, s_slen, b0)) break;
            if (b0 < 0x80u) {
                dst[k++] = CaseFoldByte<kToUpper ? 2 : 1>(b0);
            } else if (b0 >= 0xC2u && b0 <= 0xDFu) {
                uint8_t b1 = 0u;
                if (!cur.NextByte(p, clen, s_sym, s_slen, b1)) break;
                const uint32_t cp =
                    (static_cast<uint32_t>(b0 & 0x1Fu) << 6u) | static_cast<uint32_t>(b1 & 0x3Fu);
                k += tenzza::string::utf8_case::WriteUtf8Codepoint(
                    dst + k, tenzza::string::utf8_case::LookupUnicodeCase<kToUpper>(cp));
            } else if (b0 >= 0xE0u && b0 <= 0xEFu) {
                uint8_t b1 = 0u, b2 = 0u;
                if (!cur.NextByte(p, clen, s_sym, s_slen, b1) ||
                    !cur.NextByte(p, clen, s_sym, s_slen, b2)) {
                    break;
                }
                const uint32_t cp = (static_cast<uint32_t>(b0 & 0x0Fu) << 12u) |
                                    (static_cast<uint32_t>(b1 & 0x3Fu) << 6u) |
                                    static_cast<uint32_t>(b2 & 0x3Fu);
                k += tenzza::string::utf8_case::WriteUtf8Codepoint(
                    dst + k, tenzza::string::utf8_case::LookupUnicodeCase<kToUpper>(cp));
            } else if (b0 >= 0xF0u && b0 <= 0xF4u) {
                uint8_t b1 = 0u, b2 = 0u, b3 = 0u;
                if (!cur.NextByte(p, clen, s_sym, s_slen, b1) ||
                    !cur.NextByte(p, clen, s_sym, s_slen, b2) ||
                    !cur.NextByte(p, clen, s_sym, s_slen, b3)) {
                    break;
                }
                const uint32_t cp = (static_cast<uint32_t>(b0 & 0x07u) << 18u) |
                                    (static_cast<uint32_t>(b1 & 0x3Fu) << 12u) |
                                    (static_cast<uint32_t>(b2 & 0x3Fu) << 6u) |
                                    static_cast<uint32_t>(b3 & 0x3Fu);
                k += tenzza::string::utf8_case::WriteUtf8Codepoint(
                    dst + k, tenzza::string::utf8_case::LookupUnicodeCase<kToUpper>(cp));
            } else {
                dst[k++] = b0;
            }
        }
        return;
    } else {
        for (uint32_t k = 0u; k < slen; ++k) {
            uint8_t b = 0u;
            if (!cur.NextByte(p, clen, s_sym, s_slen, b)) break;
            dst[k] = CaseFoldByte<CaseMode>(b);
        }
    }
}


} // namespace tenzza::string::s1
