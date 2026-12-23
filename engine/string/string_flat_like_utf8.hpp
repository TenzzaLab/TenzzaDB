// SPDX-License-Identifier: Apache-2.0
// UTF-8 codepoint-aware LIKE/ILIKE '_' wildcard matching helpers for flat VARCHAR ops.
#pragma once

#include <cstdint>

namespace tenzza {
namespace string_ops {
namespace flat_utf8_like {

__device__ __forceinline__ uint8_t AsciiLowerDev(uint8_t c) {
    return (c >= static_cast<uint8_t>('A') && c <= static_cast<uint8_t>('Z'))
               ? static_cast<uint8_t>(c | 0x20u)
               : c;
}

__device__ __forceinline__ uint32_t AdvanceUtf8CpDev(const uint8_t *str, uint32_t slen,
                                                     uint32_t pos) {
    ++pos;
    while (pos < slen && (str[pos] & 0xC0u) == 0x80u) ++pos;
    return pos;
}

__device__ __forceinline__ bool MatchSegUtf8AtDev(const uint8_t *str, uint32_t slen, uint32_t pos,
                                                  const uint8_t *pat, const uint8_t *wc,
                                                  uint32_t seg_off, uint32_t seg_len, uint8_t ci,
                                                  uint32_t &end_out) {
    uint32_t cur = pos;
    for (uint32_t j = 0u; j < seg_len; ++j) {
        if (cur >= slen) return false;
        if (wc != nullptr && wc[seg_off + j] != 0u) {
            cur = AdvanceUtf8CpDev(str, slen, cur);
        } else {
            const uint8_t sb = ci ? AsciiLowerDev(str[cur]) : str[cur];
            const uint8_t pb = ci ? AsciiLowerDev(pat[seg_off + j]) : pat[seg_off + j];
            if (sb != pb) return false;
            ++cur;
        }
    }
    end_out = cur;
    return true;
}

__device__ __forceinline__ bool FindEarliestSegUtf8Dev(const uint8_t *str, uint32_t slen,
                                                       uint32_t &pos, const uint8_t *pat,
                                                       const uint8_t *wc, uint32_t seg_off,
                                                       uint32_t seg_len, uint8_t ci) {
    if (seg_len == 0u) return true;
    if (pos > slen || slen - pos < seg_len) return false;
    const bool lead_wc = (wc != nullptr && wc[seg_off] != 0u);
    const uint8_t lead_lit = lead_wc ? 0u : (ci ? AsciiLowerDev(pat[seg_off]) : pat[seg_off]);
    for (uint32_t p = pos; p + seg_len <= slen; ++p) {
        if (lead_wc) {
            if (p > 0u && (str[p] & 0xC0u) == 0x80u) continue;
        } else if ((ci ? AsciiLowerDev(str[p]) : str[p]) != lead_lit) {
            continue;
        }
        uint32_t end_pos = 0u;
        if (MatchSegUtf8AtDev(str, slen, p, pat, wc, seg_off, seg_len, ci, end_pos)) {
            pos = end_pos;
            return true;
        }
    }
    return false;
}

__device__ __forceinline__ bool MatchAnchoredEndSegUtf8Dev(const uint8_t *str, uint32_t slen,
                                                           uint32_t min_pos, const uint8_t *pat,
                                                           const uint8_t *wc, uint32_t seg_off,
                                                           uint32_t seg_len, uint8_t ci) {
    if (seg_len == 0u) return true;
    if (min_pos > slen || slen - min_pos < seg_len) return false;
    const bool lead_wc = (wc != nullptr && wc[seg_off] != 0u);
    const uint8_t lead_lit = lead_wc ? 0u : (ci ? AsciiLowerDev(pat[seg_off]) : pat[seg_off]);
    for (uint32_t p = min_pos; p + seg_len <= slen; ++p) {
        if (lead_wc) {
            if (p > 0u && (str[p] & 0xC0u) == 0x80u) continue;
        } else if ((ci ? AsciiLowerDev(str[p]) : str[p]) != lead_lit) {
            continue;
        }
        uint32_t end_pos = 0u;
        if (MatchSegUtf8AtDev(str, slen, p, pat, wc, seg_off, seg_len, ci, end_pos) &&
            end_pos == slen) {
            return true;
        }
    }
    return false;
}

}  // namespace flat_utf8_like
}  // namespace string_ops
}  // namespace tenzza
