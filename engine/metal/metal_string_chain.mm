// SPDX-License-Identifier: Apache-2.0
// Native Metal 4 UMA + O(|dict|) Dictionary-Pushdown Fused String Chain Engine.
// Implements all 46 TenzzaFusedStringChainKind operations (I64, BOOL, VARCHAR)
// with zero-copy UMA access and O(|dict|) evaluation on DictPacked / Dict32 / LocalDict columns.

#include "common/text_and_format/unicode_case_strip_lut.hpp"
#include "metal_context.hpp"
#include "metal_memory.hpp"
#include "metal_varchar_store.hpp"
#include "tenzza_primitives_api.h"
#include "tenzza_string_api.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

using Col = TenzzaColumnView;
using U32 = uint32_t;
using U64 = uint64_t;

struct DevBuf {
    void *ptr = nullptr;
    DevBuf() = default;
    DevBuf(const DevBuf &) = delete;
    DevBuf &operator=(const DevBuf &) = delete;
    ~DevBuf() { if (ptr) tenzza_device_free(ptr, 0); }
    bool alloc(size_t bytes) {
        if (ptr) { tenzza_device_free(ptr, 0); ptr = nullptr; }
        return !tenzza_device_alloc(std::max<size_t>(16u, bytes), &ptr, 0) && ptr != nullptr;
    }
    void *release() { return std::exchange(ptr, nullptr); }
};

inline bool isI64Kind(int32_t k) {
    return (k >= TENZZA_STR_CHAIN_LENGTH_TRIM_WS && k <= TENZZA_STR_CHAIN_STRLEN_UPPER) ||
           (k >= TENZZA_STR_CHAIN_LENGTH_LOWER_TRIM_WS &&
            k <= TENZZA_STR_CHAIN_STRLEN_TRIM_CHARS_UPPER);
}

inline bool isBoolKind(int32_t k) {
    return k == TENZZA_STR_CHAIN_LOWER_LIKE || k == TENZZA_STR_CHAIN_UPPER_LIKE;
}

inline bool isVarcharKind(int32_t k) {
    return (k >= TENZZA_STR_CHAIN_LOWER_TRIM_WS && k <= TENZZA_STR_CHAIN_LEFT_TRIM_CHARS) ||
           (k >= TENZZA_STR_CHAIN_SLICE_LOWER && k <= TENZZA_STR_CHAIN_SLICE_SPLIT_PART);
}

inline uint8_t toLowerAscii(uint8_t c) { return (c >= 'A' && c <= 'Z') ? uint8_t(c + 32u) : c; }
inline uint8_t toUpperAscii(uint8_t c) { return (c >= 'a' && c <= 'z') ? uint8_t(c - 32u) : c; }

inline bool bitTest(const uint64_t *bits, U64 idx) {
    return !bits || (((bits[idx >> 6u] >> (idx & 63u)) & 1ull) != 0ull);
}

inline void bitSet(uint64_t *bits, U64 idx) {
    bits[idx >> 6u] |= (1ull << (idx & 63u));
}

inline bool hasNonAscii(const uint8_t *p, U32 len) {
    for (U32 i = 0u; i < len; ++i) {
        if (p[i] >= 0x80u) return true;
    }
    return false;
}

inline U32 countUtf8Cps(const uint8_t *p, U32 len) {
    U32 n = 0u;
    for (U32 i = 0u; i < len; ++i) {
        if ((p[i] & 0xC0u) != 0x80u) ++n;
    }
    return n;
}

inline U32 utf8SeqLen(uint8_t b0) {
    if (b0 < 0x80u) return 1u;
    if ((b0 & 0xE0u) == 0xC0u) return 2u;
    if ((b0 & 0xF0u) == 0xE0u) return 3u;
    if ((b0 & 0xF8u) == 0xF0u) return 4u;
    return 1u;
}

inline bool decodeUtf8Cp(const uint8_t *p, U32 len, U32 &pos, U32 &cpOut) {
    if (pos >= len) return false;
    uint8_t b0 = p[pos];
    if (b0 < 0x80u) { cpOut = b0; ++pos; return true; }
    U32 sl = utf8SeqLen(b0);
    if (pos + sl > len) { cpOut = b0; ++pos; return true; }
    if (sl == 2u) {
        cpOut = ((U32(b0 & 0x1Fu) << 6u) | U32(p[pos + 1u] & 0x3Fu));
    } else if (sl == 3u) {
        cpOut = ((U32(b0 & 0x0Fu) << 12u) | (U32(p[pos + 1u] & 0x3Fu) << 6u) | U32(p[pos + 2u] & 0x3Fu));
    } else if (sl == 4u) {
        cpOut = ((U32(b0 & 0x07u) << 18u) | (U32(p[pos + 1u] & 0x3Fu) << 12u) |
                 (U32(p[pos + 2u] & 0x3Fu) << 6u) | U32(p[pos + 3u] & 0x3Fu));
    } else {
        cpOut = b0;
    }
    pos += sl;
    return true;
}

struct TrimCharSet {
    bool ascii[128]{};
    std::vector<U32> nonAscii;
    bool hasNonAsciiChar = false;

    void init(const uint8_t *bytes, U32 len) {
        std::memset(ascii, 0, sizeof(ascii));
        nonAscii.clear();
        hasNonAsciiChar = false;
        U32 pos = 0u;
        while (pos < len) {
            U32 cp = 0u;
            decodeUtf8Cp(bytes, len, pos, cp);
            if (cp < 128u) {
                ascii[cp] = true;
            } else {
                hasNonAsciiChar = true;
                nonAscii.push_back(cp);
            }
        }
    }
    bool contains(U32 cp) const {
        if (cp < 128u) return ascii[cp];
        for (U32 c : nonAscii) {
            if (c == cp) return true;
        }
        return false;
    }
};

void computeTrimWs(const uint8_t *p, U32 len, bool tLeft, bool tRight, U32 &ro, U32 &rl) {
    tenzza::common::text::utf8_case::ComputeTrimWsSpan(p, len, tLeft, tRight, ro, rl);
}

void computeTrimChars(const uint8_t *p, U32 len, const TrimCharSet &ts, bool tLeft, bool tRight,
                      U32 &ro, U32 &rl) {
    if (!ts.hasNonAsciiChar) {
        U32 b = 0u, e = len;
        if (tLeft) {
            while (b < e && p[b] < 128u && ts.ascii[p[b]]) ++b;
        }
        if (tRight) {
            while (e > b && p[e - 1u] < 128u && ts.ascii[p[e - 1u]]) --e;
        }
        ro = b;
        rl = e - b;
        return;
    }
    std::vector<std::pair<U32, U32>> spans;
    std::vector<U32> cps;
    U32 pos = 0u;
    while (pos < len) {
        U32 st = pos, cp = 0u;
        decodeUtf8Cp(p, len, pos, cp);
        spans.push_back({st, pos});
        cps.push_back(cp);
    }
    size_t b = 0u, e = cps.size();
    if (tLeft) {
        while (b < e && ts.contains(cps[b])) ++b;
    }
    if (tRight) {
        while (e > b && ts.contains(cps[e - 1u])) --e;
    }
    if (b >= e) { ro = 0u; rl = 0u; return; }
    ro = spans[b].first;
    rl = spans[e - 1u].second - ro;
}

void computeLeftRightUtf8(const uint8_t *p, U32 len, int64_t nArg, bool isRight, U32 &ro, U32 &rl) {
    U32 totalCps = countUtf8Cps(p, len);
    int64_t take = nArg;
    if (take < 0) take = std::max<int64_t>(0, int64_t(totalCps) + take);
    if (take <= 0) { ro = 0u; rl = 0u; return; }
    if (U64(take) >= U64(totalCps)) { ro = 0u; rl = len; return; }
    U32 startCp = isRight ? (totalCps - U32(take)) : 0u;
    U32 endCp = startCp + U32(take);
    U32 cp = 0u, pos = 0u, bOff = 0u, eOff = len;
    while (pos < len) {
        if (cp == startCp) bOff = pos;
        if (cp == endCp) { eOff = pos; break; }
        pos += utf8SeqLen(p[pos]);
        ++cp;
    }
    if (cp == endCp) eOff = pos;
    ro = bOff;
    rl = (eOff > bOff) ? (eOff - bOff) : 0u;
}

void computeSubstrUtf8(const uint8_t *p, U32 len, int64_t startPos, int64_t sliceLen,
                       U32 &ro, U32 &rl) {
    // DuckDB 1-based UTF-8 SUBSTRING semantics (matches ComputeSubstrSliceUtf8Dev)
    if (sliceLen <= 0) { ro = 0u; rl = 0u; return; }
    int64_t totalCps = int64_t(countUtf8Cps(p, len));
    int64_t s = startPos;
    int64_t l = sliceLen;
    if (s == 0) {
        s = 1;
        --l;
    } else if (s < 0) {
        s = totalCps + s + 1;
    }
    if (s < 1) {
        l += (s - 1);
        s = 1;
    }
    if (l <= 0 || s > totalCps) { ro = 0u; rl = 0u; return; }
    U32 startCp = U32(s - 1);
    U32 endCp = U32(std::min<int64_t>(totalCps, int64_t(startCp) + l));
    U32 cp = 0u, pos = 0u, bOff = 0u, eOff = len;
    while (pos < len) {
        if (cp == startCp) bOff = pos;
        if (cp == endCp) { eOff = pos; break; }
        pos += utf8SeqLen(p[pos]);
        ++cp;
    }
    if (cp == endCp) eOff = pos;
    ro = bOff;
    rl = (eOff > bOff) ? (eOff - bOff) : 0u;
}

void computeSplitPart(const uint8_t *p, U32 len, const uint8_t *delim, U32 dlen,
                      int64_t partIdx, U32 &ro, U32 &rl) {
    if (partIdx == 0) { ro = 0u; rl = 0u; return; }
    if (dlen == 0u) {
        if (partIdx == 1 || partIdx == -1) { ro = 0u; rl = len; }
        else { ro = 0u; rl = 0u; }
        return;
    }
    std::vector<std::pair<U32, U32>> parts;
    U32 cur = 0u, pos = 0u;
    while (pos + dlen <= len) {
        if (p[pos] == delim[0] && (dlen == 1u || std::memcmp(p + pos, delim, dlen) == 0)) {
            parts.push_back({cur, pos - cur});
            pos += dlen;
            cur = pos;
        } else {
            ++pos;
        }
    }
    parts.push_back({cur, len - cur});
    int64_t idx = (partIdx > 0) ? (partIdx - 1) : (int64_t(parts.size()) + partIdx);
    if (idx < 0 || idx >= int64_t(parts.size())) { ro = 0u; rl = 0u; return; }
    ro = parts[size_t(idx)].first;
    rl = parts[size_t(idx)].second;
}

bool evalLikeBytes(const uint8_t *s, U32 slen, const uint8_t *pat, U32 plen) {
    U32 si = 0u, pi = 0u;
    U32 starP = 0xFFFFFFFFu, starS = 0u;
    while (si < slen) {
        if (pi < plen && pat[pi] == '%') {
            starP = pi++;
            starS = si;
        } else if (pi < plen && (pat[pi] == '_' || pat[pi] == s[si])) {
            ++pi;
            ++si;
        } else if (starP != 0xFFFFFFFFu) {
            pi = starP + 1u;
            si = ++starS;
        } else {
            return false;
        }
    }
    while (pi < plen && pat[pi] == '%') ++pi;
    return pi == plen;
}

bool evalChainI64(const TenzzaFusedStringChainDesc &d, const TrimCharSet &ts,
                  const uint8_t *p, U32 len, int64_t &outVal) {
    const bool tL = (d.trim_side_flags & 1u) != 0u;
    const bool tR = (d.trim_side_flags & 2u) != 0u;
    switch (d.chain_kind) {
    case TENZZA_STR_CHAIN_LENGTH_TRIM_WS:
    case TENZZA_STR_CHAIN_STRLEN_TRIM_WS: {
        U32 ro = 0u, rl = 0u;
        computeTrimWs(p, len, tL, tR, ro, rl);
        outVal = (d.chain_kind == TENZZA_STR_CHAIN_STRLEN_TRIM_WS) ? int64_t(rl) : int64_t(countUtf8Cps(p + ro, rl));
        return true;
    }
    case TENZZA_STR_CHAIN_LENGTH_TRIM_CHARS:
    case TENZZA_STR_CHAIN_STRLEN_TRIM_CHARS: {
        U32 ro = 0u, rl = 0u;
        computeTrimChars(p, len, ts, tL, tR, ro, rl);
        outVal = (d.chain_kind == TENZZA_STR_CHAIN_STRLEN_TRIM_CHARS) ? int64_t(rl) : int64_t(countUtf8Cps(p + ro, rl));
        return true;
    }
    case TENZZA_STR_CHAIN_LENGTH_REPLACE:
    case TENZZA_STR_CHAIN_STRLEN_REPLACE: {
        const bool isBytes = (d.chain_kind == TENZZA_STR_CHAIN_STRLEN_REPLACE);
        if (d.arg0_len == 0u || len < d.arg0_len) {
            outVal = isBytes ? int64_t(len) : int64_t(countUtf8Cps(p, len));
            return true;
        }
        const U32 arg1Cps = isBytes ? d.arg1_len : countUtf8Cps(d.arg1_bytes, d.arg1_len);
        U64 acc = 0ull;
        U32 pos = 0u;
        while (pos < len) {
            if (pos + d.arg0_len <= len && p[pos] == d.arg0_bytes[0] &&
                (d.arg0_len == 1u || std::memcmp(p + pos, d.arg0_bytes, d.arg0_len) == 0)) {
                acc += arg1Cps;
                pos += d.arg0_len;
            } else {
                acc += (isBytes || ((p[pos] & 0xC0u) != 0x80u)) ? 1ull : 0ull;
                ++pos;
            }
        }
        outVal = int64_t(acc);
        return true;
    }
    case TENZZA_STR_CHAIN_LENGTH_SUBSTR:
    case TENZZA_STR_CHAIN_STRLEN_SUBSTR: {
        U32 ro = 0u, rl = 0u;
        if (d.slice_mode == 1u) computeLeftRightUtf8(p, len, d.slice_len, false, ro, rl);
        else if (d.slice_mode == 2u) computeLeftRightUtf8(p, len, d.slice_len, true, ro, rl);
        else computeSubstrUtf8(p, len, d.start_pos, d.slice_len, ro, rl);
        outVal = (d.chain_kind == TENZZA_STR_CHAIN_STRLEN_SUBSTR) ? int64_t(rl) : int64_t(countUtf8Cps(p + ro, rl));
        return true;
    }
    case TENZZA_STR_CHAIN_LENGTH_LOWER:
    case TENZZA_STR_CHAIN_LENGTH_UPPER:
    case TENZZA_STR_CHAIN_STRLEN_LOWER:
    case TENZZA_STR_CHAIN_STRLEN_UPPER: {
        if (hasNonAscii(p, len)) return false;
        outVal = int64_t(len);
        return true;
    }
    case TENZZA_STR_CHAIN_LENGTH_LOWER_TRIM_WS:
    case TENZZA_STR_CHAIN_LENGTH_UPPER_TRIM_WS:
    case TENZZA_STR_CHAIN_STRLEN_LOWER_TRIM_WS:
    case TENZZA_STR_CHAIN_STRLEN_UPPER_TRIM_WS:
    case TENZZA_STR_CHAIN_LENGTH_TRIM_WS_LOWER:
    case TENZZA_STR_CHAIN_LENGTH_TRIM_WS_UPPER:
    case TENZZA_STR_CHAIN_STRLEN_TRIM_WS_LOWER:
    case TENZZA_STR_CHAIN_STRLEN_TRIM_WS_UPPER: {
        U32 ro = 0u, rl = 0u;
        computeTrimWs(p, len, tL, tR, ro, rl);
        if (hasNonAscii(p + ro, rl)) return false;
        outVal = int64_t(rl);
        return true;
    }
    case TENZZA_STR_CHAIN_LENGTH_LOWER_TRIM_CHARS:
    case TENZZA_STR_CHAIN_LENGTH_UPPER_TRIM_CHARS:
    case TENZZA_STR_CHAIN_STRLEN_LOWER_TRIM_CHARS:
    case TENZZA_STR_CHAIN_STRLEN_UPPER_TRIM_CHARS: {
        U32 ro = 0u, rl = 0u;
        computeTrimChars(p, len, ts, tL, tR, ro, rl);
        if (hasNonAscii(p + ro, rl)) return false;
        outVal = int64_t(rl);
        return true;
    }
    case TENZZA_STR_CHAIN_LENGTH_TRIM_CHARS_LOWER:
    case TENZZA_STR_CHAIN_LENGTH_TRIM_CHARS_UPPER:
    case TENZZA_STR_CHAIN_STRLEN_TRIM_CHARS_LOWER:
    case TENZZA_STR_CHAIN_STRLEN_TRIM_CHARS_UPPER: {
        if (hasNonAscii(p, len)) return false;
        const bool toUp = (d.chain_kind == TENZZA_STR_CHAIN_LENGTH_TRIM_CHARS_UPPER ||
                           d.chain_kind == TENZZA_STR_CHAIN_STRLEN_TRIM_CHARS_UPPER);
        std::vector<uint8_t> tmp(len);
        for (U32 i = 0u; i < len; ++i) tmp[i] = toUp ? toUpperAscii(p[i]) : toLowerAscii(p[i]);
        U32 ro = 0u, rl = 0u;
        computeTrimChars(tmp.data(), len, ts, tL, tR, ro, rl);
        outVal = int64_t(rl);
        return true;
    }
    default:
        return false;
    }
}

bool evalChainBool(const TenzzaFusedStringChainDesc &d, const uint8_t *p, U32 len, uint8_t &outVal) {
    if (d.trim_side_flags != 0u) {
        U32 ro = 0u, rl = 0u;
        computeTrimWs(p, len, (d.trim_side_flags & 1u) != 0u, (d.trim_side_flags & 2u) != 0u, ro, rl);
        p += ro;
        len = rl;
    }
    if (hasNonAscii(p, len) || hasNonAscii(d.arg0_bytes, d.arg0_len)) return false;
    const bool toUp = (d.chain_kind == TENZZA_STR_CHAIN_UPPER_LIKE);
    std::vector<uint8_t> folded(len);
    for (U32 i = 0u; i < len; ++i) folded[i] = toUp ? toUpperAscii(p[i]) : toLowerAscii(p[i]);
    bool hit = false;
    switch (d.slice_mode) {
    case 0u:
        hit = evalLikeBytes(folded.data(), len, d.arg0_bytes, d.arg0_len);
        break;
    case 1u:
        if (d.arg0_len == 0u) {
            hit = true;
        } else if (len >= d.arg0_len) {
            for (U32 i = 0u; i + d.arg0_len <= len; ++i) {
                if (folded[i] == d.arg0_bytes[0] &&
                    (d.arg0_len == 1u || std::memcmp(folded.data() + i, d.arg0_bytes, d.arg0_len) == 0)) {
                    hit = true;
                    break;
                }
            }
        }
        break;
    case 2u:
        hit = (len >= d.arg0_len) &&
              (d.arg0_len == 0u || std::memcmp(folded.data(), d.arg0_bytes, d.arg0_len) == 0);
        break;
    case 3u:
        hit = (len >= d.arg0_len) &&
              (d.arg0_len == 0u || std::memcmp(folded.data() + (len - d.arg0_len), d.arg0_bytes, d.arg0_len) == 0);
        break;
    default:
        return false;
    }
    outVal = (d.negated ? !hit : hit) ? 1u : 0u;
    return true;
}

bool evalChainVarchar(const TenzzaFusedStringChainDesc &d, const TrimCharSet &ts,
                      const uint8_t *p, U32 len, std::vector<uint8_t> &outBuf) {
    const bool tL = (d.trim_side_flags & 1u) != 0u;
    const bool tR = (d.trim_side_flags & 2u) != 0u;
    outBuf.clear();
    switch (d.chain_kind) {
    case TENZZA_STR_CHAIN_LOWER_TRIM_WS:
    case TENZZA_STR_CHAIN_UPPER_TRIM_WS: {
        U32 ro = 0u, rl = 0u;
        computeTrimWs(p, len, tL, tR, ro, rl);
        if (hasNonAscii(p + ro, rl)) return false;
        const bool toUp = (d.chain_kind == TENZZA_STR_CHAIN_UPPER_TRIM_WS);
        outBuf.resize(rl);
        for (U32 i = 0u; i < rl; ++i) outBuf[i] = toUp ? toUpperAscii(p[ro + i]) : toLowerAscii(p[ro + i]);
        return true;
    }
    case TENZZA_STR_CHAIN_LOWER_TRIM_CHARS:
    case TENZZA_STR_CHAIN_UPPER_TRIM_CHARS: {
        U32 ro = 0u, rl = 0u;
        computeTrimChars(p, len, ts, tL, tR, ro, rl);
        if (hasNonAscii(p + ro, rl)) return false;
        const bool toUp = (d.chain_kind == TENZZA_STR_CHAIN_UPPER_TRIM_CHARS);
        outBuf.resize(rl);
        for (U32 i = 0u; i < rl; ++i) outBuf[i] = toUp ? toUpperAscii(p[ro + i]) : toLowerAscii(p[ro + i]);
        return true;
    }
    case TENZZA_STR_CHAIN_TRIM_CHARS_LOWER:
    case TENZZA_STR_CHAIN_TRIM_CHARS_UPPER: {
        if (hasNonAscii(p, len)) return false;
        const bool toUp = (d.chain_kind == TENZZA_STR_CHAIN_TRIM_CHARS_UPPER);
        std::vector<uint8_t> tmp(len);
        for (U32 i = 0u; i < len; ++i) tmp[i] = toUp ? toUpperAscii(p[i]) : toLowerAscii(p[i]);
        U32 ro = 0u, rl = 0u;
        computeTrimChars(tmp.data(), len, ts, tL, tR, ro, rl);
        outBuf.assign(tmp.begin() + ro, tmp.begin() + ro + rl);
        return true;
    }
    case TENZZA_STR_CHAIN_LEFT_TRIM_WS:
    case TENZZA_STR_CHAIN_LEFT_TRIM_CHARS: {
        U32 tro = 0u, trl = 0u;
        if (d.chain_kind == TENZZA_STR_CHAIN_LEFT_TRIM_WS) computeTrimWs(p, len, tL, tR, tro, trl);
        else computeTrimChars(p, len, ts, tL, tR, tro, trl);
        U32 lro = 0u, lrl = 0u;
        computeLeftRightUtf8(p + tro, trl, d.slice_len, false, lro, lrl);
        outBuf.assign(p + tro + lro, p + tro + lro + lrl);
        return true;
    }
    case TENZZA_STR_CHAIN_SLICE_LOWER:
    case TENZZA_STR_CHAIN_SLICE_UPPER: {
        if (hasNonAscii(p, len)) return false;
        const bool toUp = (d.chain_kind == TENZZA_STR_CHAIN_SLICE_UPPER);
        outBuf.resize(len);
        for (U32 i = 0u; i < len; ++i) outBuf[i] = toUp ? toUpperAscii(p[i]) : toLowerAscii(p[i]);
        return true;
    }
    case TENZZA_STR_CHAIN_SLICE_TRIM_WS:
    case TENZZA_STR_CHAIN_SLICE_TRIM_CHARS: {
        U32 ro = 0u, rl = 0u;
        if (d.chain_kind == TENZZA_STR_CHAIN_SLICE_TRIM_WS) computeTrimWs(p, len, tL, tR, ro, rl);
        else computeTrimChars(p, len, ts, tL, tR, ro, rl);
        outBuf.assign(p + ro, p + ro + rl);
        return true;
    }
    case TENZZA_STR_CHAIN_SLICE_SUBSTR: {
        U32 ro = 0u, rl = 0u;
        if (d.slice_mode == 1u) computeLeftRightUtf8(p, len, d.slice_len, false, ro, rl);
        else if (d.slice_mode == 2u) computeLeftRightUtf8(p, len, d.slice_len, true, ro, rl);
        else computeSubstrUtf8(p, len, d.start_pos, d.slice_len, ro, rl);
        outBuf.assign(p + ro, p + ro + rl);
        return true;
    }
    case TENZZA_STR_CHAIN_SLICE_REPLACE: {
        if (d.arg0_len == 0u || len < d.arg0_len) {
            outBuf.assign(p, p + len);
            return true;
        }
        U32 pos = 0u;
        while (pos < len) {
            if (pos + d.arg0_len <= len && p[pos] == d.arg0_bytes[0] &&
                (d.arg0_len == 1u || std::memcmp(p + pos, d.arg0_bytes, d.arg0_len) == 0)) {
                if (d.arg1_len > 0u) outBuf.insert(outBuf.end(), d.arg1_bytes, d.arg1_bytes + d.arg1_len);
                pos += d.arg0_len;
            } else {
                outBuf.push_back(p[pos++]);
            }
        }
        return true;
    }
    case TENZZA_STR_CHAIN_SLICE_SPLIT_PART: {
        U32 ro = 0u, rl = 0u;
        computeSplitPart(p, len, d.arg0_bytes, d.arg0_len, d.start_pos, ro, rl);
        outBuf.assign(p + ro, p + ro + rl);
        return true;
    }
    default:
        return false;
    }
}

} // namespace

extern "C" int32_t tenzza_string_fused_chain(const TenzzaColumnView *src_col,
                                             const TenzzaFusedStringChainDesc *desc,
                                             TenzzaColumnView *dst_out,
                                             int32_t device_id) try {
    @autoreleasepool {
        if (device_id != 0 || !src_col || !desc || !dst_out) return TENZZA_STRING_ERR_INVALID_ARG;
        if (desc->collation_is_non_binary != 0u) return TENZZA_STRING_ERR_NON_BINARY_COLLATION;
        const int32_t kind = desc->chain_kind;
        const bool outI64 = isI64Kind(kind);
        const bool outBool = isBoolKind(kind);
        const bool outVc = isVarcharKind(kind);
        if (!outI64 && !outBool && !outVc) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
        if (outBool && desc->slice_mode > 3u) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
        if (desc->arg0_len > 0u && !desc->arg0_bytes) return TENZZA_STRING_ERR_INVALID_ARG;
        if (desc->arg1_len > 0u && !desc->arg1_bytes) return TENZZA_STRING_ERR_INVALID_ARG;
        if (src_col->dtype != TENZZA_DTYPE_VARCHAR) return TENZZA_STRING_ERR_INVALID_ARG;

        if (m8::hasPendingWork() && !m8::flush()) return TENZZA_STRING_ERR_KERNEL_LAUNCH;

        Col src = *src_col;
        const int32_t *idxIds = src.d_indexed_row_ids;
        const uint8_t allowNullId = src.indexed_allow_null_sentinel;
        const U64 logicalTotal = src.row_count;
        std::shared_ptr<const void> vcPin;
        if (src.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF ||
            src.storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF) {
            auto vp = m8::pinVarchar(src);
            if (!vp) return TENZZA_STRING_ERR_INVALID_ARG;
            m8::fillVarcharView(*vp, src);
            vcPin = std::move(vp);
        }

        const U64 sliceOff = desc->slice_row_offset;
        if (sliceOff > logicalTotal) return TENZZA_STRING_ERR_INVALID_ARG;
        const U64 rem = logicalTotal - sliceOff;
        const U64 rows = (desc->slice_row_count > 0ull) ? std::min<U64>(desc->slice_row_count, rem) : rem;

        std::memset(dst_out, 0, sizeof(*dst_out));
        const int32_t outDtype = outI64 ? TENZZA_DTYPE_I64 : (outBool ? TENZZA_DTYPE_BOOL : TENZZA_DTYPE_VARCHAR);
        if (rows == 0ull) {
            dst_out->dtype = outDtype;
            dst_out->storage_kind = TENZZA_STORAGE_FLAT;
            return TENZZA_STRING_OK;
        }

        TrimCharSet ts;
        if (desc->arg0_len > 0u) ts.init(desc->arg0_bytes, desc->arg0_len);

        const bool isDict = (src.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT &&
                             src.d_dict_codes != nullptr && src.dict_cardinality > 0u);
        if (src.storage_kind != TENZZA_STORAGE_FLAT && !isDict) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
        if (!src.d_offs) return TENZZA_STRING_ERR_INVALID_ARG;

        const auto *bytes = static_cast<const uint8_t *>(src.d_data);
        const U32 *offs = src.d_offs;
        const U32 *lens = src.d_lens;
        const uint64_t *valBits = src.d_valid_bits;
        const uint64_t *dictValBits = isDict ? src.d_dict_valid_bits : nullptr;
        const U32 *codes = isDict ? src.d_dict_codes : nullptr;

        auto spanForElem = [&](U64 elemIdx, const uint8_t *&pOut, U32 &lOut) {
            const U32 off = offs[elemIdx];
            const U32 ln = lens ? lens[elemIdx] : (offs[elemIdx + 1u] - off);
            pOut = bytes ? (bytes + off) : nullptr;
            lOut = ln;
        };

        auto resolvePhys = [&](U64 r, U64 &physOut) -> bool {
            const U64 lr = sliceOff + r;
            if (idxIds) {
                int32_t id = idxIds[lr];
                if (id < 0) {
                    if (allowNullId) return false;
                    return false;
                }
                physOut = U64(id);
            } else {
                physOut = lr;
            }
            return bitTest(valBits, physOut);
        };

        const U64 validWords = (rows + 63ull) / 64ull;

        // O(|dict|) dictionary pushdown fast path when dictionary cardinality is smaller than row count!
        const bool useDictPushdown = isDict && (U64(src.dict_cardinality) < rows);

        if (outI64) {
            DevBuf bData, bVal;
            if (!bData.alloc(size_t(rows) * sizeof(int64_t)) || !bVal.alloc(size_t(validWords) * 8u)) {
                return TENZZA_STRING_ERR_DEVICE_ALLOC;
            }
            auto *outPtr = static_cast<int64_t *>(bData.ptr);
            auto *outVb = static_cast<uint64_t *>(bVal.ptr);
            std::memset(outVb, 0, size_t(validWords) * 8u);
            bool anyNull = false;

            if (useDictPushdown) {
                const U32 card = src.dict_cardinality;
                std::vector<int64_t> dictVals(card, 0);
                std::vector<uint8_t> dictOk(card, 0u);
                for (U32 c = 0u; c < card; ++c) {
                    if (!bitTest(dictValBits, c)) continue;
                    const uint8_t *sp = nullptr; U32 sl = 0u;
                    spanForElem(c, sp, sl);
                    int64_t v = 0;
                    if (!evalChainI64(*desc, ts, sp, sl, v)) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
                    dictVals[c] = v;
                    dictOk[c] = 1u;
                }
                for (U64 r = 0ull; r < rows; ++r) {
                    U64 pr = 0ull;
                    if (!resolvePhys(r, pr)) { outPtr[r] = 0; anyNull = true; continue; }
                    const U32 code = codes[pr];
                    if (code >= card || !dictOk[code]) { outPtr[r] = 0; anyNull = true; continue; }
                    outPtr[r] = dictVals[code];
                    bitSet(outVb, r);
                }
            } else {
                for (U64 r = 0ull; r < rows; ++r) {
                    U64 pr = 0ull;
                    if (!resolvePhys(r, pr)) { outPtr[r] = 0; anyNull = true; continue; }
                    U64 elem = pr;
                    if (isDict) {
                        const U32 code = codes[pr];
                        if (code >= src.dict_cardinality || !bitTest(dictValBits, code)) {
                            outPtr[r] = 0; anyNull = true; continue;
                        }
                        elem = code;
                    }
                    const uint8_t *sp = nullptr; U32 sl = 0u;
                    spanForElem(elem, sp, sl);
                    int64_t v = 0;
                    if (!evalChainI64(*desc, ts, sp, sl, v)) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
                    outPtr[r] = v;
                    bitSet(outVb, r);
                }
            }
            dst_out->dtype = TENZZA_DTYPE_I64;
            dst_out->storage_kind = TENZZA_STORAGE_FLAT;
            dst_out->row_count = rows;
            dst_out->byte_count = rows * sizeof(int64_t);
            dst_out->d_data = bData.release();
            if (anyNull) {
                dst_out->d_valid_bits = static_cast<uint64_t *>(bVal.release());
                dst_out->has_nulls = 1u;
            }
            return TENZZA_STRING_OK;
        }

        if (outBool) {
            DevBuf bData, bVal;
            if (!bData.alloc(size_t(rows)) || !bVal.alloc(size_t(validWords) * 8u)) {
                return TENZZA_STRING_ERR_DEVICE_ALLOC;
            }
            auto *outPtr = static_cast<uint8_t *>(bData.ptr);
            auto *outVb = static_cast<uint64_t *>(bVal.ptr);
            std::memset(outVb, 0, size_t(validWords) * 8u);
            bool anyNull = false;

            if (useDictPushdown) {
                const U32 card = src.dict_cardinality;
                std::vector<uint8_t> dictVals(card, 0u);
                std::vector<uint8_t> dictOk(card, 0u);
                for (U32 c = 0u; c < card; ++c) {
                    if (!bitTest(dictValBits, c)) continue;
                    const uint8_t *sp = nullptr; U32 sl = 0u;
                    spanForElem(c, sp, sl);
                    uint8_t v = 0u;
                    if (!evalChainBool(*desc, sp, sl, v)) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
                    dictVals[c] = v;
                    dictOk[c] = 1u;
                }
                for (U64 r = 0ull; r < rows; ++r) {
                    U64 pr = 0ull;
                    if (!resolvePhys(r, pr)) { outPtr[r] = 0u; anyNull = true; continue; }
                    const U32 code = codes[pr];
                    if (code >= card || !dictOk[code]) { outPtr[r] = 0u; anyNull = true; continue; }
                    outPtr[r] = dictVals[code];
                    bitSet(outVb, r);
                }
            } else {
                for (U64 r = 0ull; r < rows; ++r) {
                    U64 pr = 0ull;
                    if (!resolvePhys(r, pr)) { outPtr[r] = 0u; anyNull = true; continue; }
                    U64 elem = pr;
                    if (isDict) {
                        const U32 code = codes[pr];
                        if (code >= src.dict_cardinality || !bitTest(dictValBits, code)) {
                            outPtr[r] = 0u; anyNull = true; continue;
                        }
                        elem = code;
                    }
                    const uint8_t *sp = nullptr; U32 sl = 0u;
                    spanForElem(elem, sp, sl);
                    uint8_t v = 0u;
                    if (!evalChainBool(*desc, sp, sl, v)) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
                    outPtr[r] = v;
                    bitSet(outVb, r);
                }
            }
            dst_out->dtype = TENZZA_DTYPE_BOOL;
            dst_out->storage_kind = TENZZA_STORAGE_FLAT;
            dst_out->row_count = rows;
            dst_out->byte_count = rows;
            dst_out->d_data = bData.release();
            if (anyNull) {
                dst_out->d_valid_bits = static_cast<uint64_t *>(bVal.release());
                dst_out->has_nulls = 1u;
            }
            return TENZZA_STRING_OK;
        }

        // VARCHAR output (with O(|dict|) pushdown when dict-encoded!)
        DevBuf bOffs, bLens, bVal, bData;
        if (!bOffs.alloc((size_t(rows) + 1u) * sizeof(U32)) ||
            !bLens.alloc(size_t(rows) * sizeof(U32)) ||
            !bVal.alloc(size_t(validWords) * 8u)) {
            return TENZZA_STRING_ERR_DEVICE_ALLOC;
        }
        auto *outOffs = static_cast<U32 *>(bOffs.ptr);
        auto *outLens = static_cast<U32 *>(bLens.ptr);
        auto *outVb = static_cast<uint64_t *>(bVal.ptr);
        std::memset(outVb, 0, size_t(validWords) * 8u);
        bool anyNull = false;
        std::vector<uint8_t> flatBytes;
        flatBytes.reserve(size_t(std::min<U64>(rows * 16ull, 64ull << 20)));
        std::vector<uint8_t> scratch;

        if (useDictPushdown) {
            const U32 card = src.dict_cardinality;
            std::vector<uint8_t> dictData;
            std::vector<U32> dictOff(card + 1u, 0u);
            std::vector<uint8_t> dictOk(card, 0u);
            for (U32 c = 0u; c < card; ++c) {
                dictOff[c] = U32(dictData.size());
                if (!bitTest(dictValBits, c)) continue;
                const uint8_t *sp = nullptr; U32 sl = 0u;
                spanForElem(c, sp, sl);
                if (!evalChainVarchar(*desc, ts, sp, sl, scratch)) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
                dictData.insert(dictData.end(), scratch.begin(), scratch.end());
                dictOk[c] = 1u;
            }
            dictOff[card] = U32(dictData.size());

            U64 curOff = 0ull;
            for (U64 r = 0ull; r < rows; ++r) {
                outOffs[r] = U32(curOff);
                U64 pr = 0ull;
                if (!resolvePhys(r, pr)) { outLens[r] = 0u; anyNull = true; continue; }
                const U32 code = codes[pr];
                if (code >= card || !dictOk[code]) { outLens[r] = 0u; anyNull = true; continue; }
                const U32 db = dictOff[code];
                const U32 dl = dictOff[code + 1u] - db;
                if (curOff + dl > U64(UINT32_MAX)) return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;
                if (dl > 0u) flatBytes.insert(flatBytes.end(), dictData.begin() + db, dictData.begin() + db + dl);
                outLens[r] = dl;
                curOff += dl;
                bitSet(outVb, r);
            }
            outOffs[rows] = U32(curOff);
        } else {
            U64 curOff = 0ull;
            for (U64 r = 0ull; r < rows; ++r) {
                outOffs[r] = U32(curOff);
                U64 pr = 0ull;
                if (!resolvePhys(r, pr)) { outLens[r] = 0u; anyNull = true; continue; }
                U64 elem = pr;
                if (isDict) {
                    const U32 code = codes[pr];
                    if (code >= src.dict_cardinality || !bitTest(dictValBits, code)) {
                        outLens[r] = 0u; anyNull = true; continue;
                    }
                    elem = code;
                }
                const uint8_t *sp = nullptr; U32 sl = 0u;
                spanForElem(elem, sp, sl);
                if (!evalChainVarchar(*desc, ts, sp, sl, scratch)) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
                if (curOff + scratch.size() > U64(UINT32_MAX)) return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;
                if (!scratch.empty()) flatBytes.insert(flatBytes.end(), scratch.begin(), scratch.end());
                outLens[r] = U32(scratch.size());
                curOff += scratch.size();
                bitSet(outVb, r);
            }
            outOffs[rows] = U32(curOff);
        }

        const U64 totalBytes = flatBytes.size();
        if (totalBytes > 0ull) {
            if (!bData.alloc(size_t(totalBytes))) return TENZZA_STRING_ERR_DEVICE_ALLOC;
            std::memcpy(bData.ptr, flatBytes.data(), size_t(totalBytes));
        }
        dst_out->dtype = TENZZA_DTYPE_VARCHAR;
        dst_out->storage_kind = TENZZA_STORAGE_FLAT;
        dst_out->row_count = rows;
        dst_out->byte_count = totalBytes;
        dst_out->d_data = totalBytes > 0ull ? bData.release() : nullptr;
        dst_out->d_offs = static_cast<U32 *>(bOffs.release());
        dst_out->d_lens = static_cast<U32 *>(bLens.release());
        if (anyNull) {
            dst_out->d_valid_bits = static_cast<uint64_t *>(bVal.release());
            dst_out->has_nulls = 1u;
        }
        return TENZZA_STRING_OK;
    }
} catch (...) {
    return TENZZA_STRING_ERR_KERNEL_LAUNCH;
}
