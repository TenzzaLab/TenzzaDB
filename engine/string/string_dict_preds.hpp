// SPDX-License-Identifier: Apache-2.0
// Fused zero-intermediate GPU string chain predicate, length, and transform evaluators
// (CUDA & AMD ROCm HIP portable, wave32/wave64 safe). Builds on DictPushdownDev/Host
// from string_dict_transforms.hpp and includes fused predicate & dict-chain kernels.
#pragma once

#include "string/string_dict_transforms.hpp"

namespace tenzza::string::ext {

// ---------------------------------------------------------------------------
// Fused Zero-Intermediate String Chain Device Helpers (Exact DuckDB 1.3.0)
// ---------------------------------------------------------------------------

struct FusedChainDevParams {
    int32_t chain_kind = 0;
    uint32_t trim_side_flags = 3u;
    const uint8_t *d_arg0 = nullptr;
    uint32_t arg0_len = 0u;
    const uint8_t *d_arg1 = nullptr;
    uint32_t arg1_len = 0u;
    uint32_t arg1_cp_len = 0u; // Precomputed UTF-8 codepoint count of replace_to
    uint8_t slice_mode = 0u;   // 0=SUBSTR, 1=LEFT, 2=RIGHT
    uint8_t negated = 0u;
    uint8_t _pad[2]{};
    int64_t start_pos = 1LL;
    int64_t slice_len = -1LL;
    tenzza::string::utf8_case::TrimCharsSpec trim_spec{};
};

__device__ __forceinline__ uint32_t CountUtf8CpsDev(const uint8_t *p, uint32_t len) {
    uint32_t cnt = 0u;
    for (uint32_t i = 0u; i < len; ++i) {
        if ((p[i] & 0xC0u) != 0x80u) ++cnt;
    }
    return cnt;
}

__device__ __forceinline__ bool ValidateAndCountUtf8CpsDev(const uint8_t *p, uint32_t len,
                                                           uint32_t &cp_out) {
    return tenzza::string::utf8_case::MeasureUtf8CaseCpsFastDev<false>(p, len, cp_out);
}

__device__ __forceinline__ void ComputeSubstrSliceUtf8Dev(const uint8_t *p, uint32_t len,
                                                          int64_t start_1idx, int64_t req_len,
                                                          uint32_t &rel_off, uint32_t &out_len) {
    rel_off = 0u;
    out_len = 0u;
    const bool to_end = (req_len < 0LL);
    if (!p || len == 0u || (!to_end && req_len == 0LL)) return;
    auto safe_add = [](int64_t a, int64_t b, int64_t cap) -> int64_t {
        return (a > 0LL && b > INT64_MAX - a) ? cap : (a + b);
    };
    int64_t cp_begin = 0LL;
    int64_t cp_end = 0LL;
    if (start_1idx < 0LL) {
        const int64_t total_cps = static_cast<int64_t>(CountUtf8CpsDev(p, len));
        const int64_t rb = total_cps + start_1idx;
        const int64_t re = to_end ? total_cps : safe_add(rb, req_len, total_cps);
        cp_begin = (rb < 0LL) ? 0LL : (rb > total_cps ? total_cps : rb);
        cp_end = (re < cp_begin) ? cp_begin : (re > total_cps ? total_cps : re);
        if (cp_end <= cp_begin) return;
    } else {
        const int64_t rb = start_1idx - 1LL;
        const int64_t re = to_end ? INT64_MAX : safe_add(rb, req_len, INT64_MAX);
        cp_begin = (rb < 0LL) ? 0LL : rb;
        cp_end = (re < cp_begin) ? cp_begin : re;
        if (!to_end && cp_end <= cp_begin) return;
    }
    int64_t cp = 0LL;
    uint32_t byte_begin = len;
    uint32_t byte_end = len;
    bool found = false;
    for (uint32_t i = 0u; i < len; ++i) {
        if ((p[i] & 0xC0u) != 0x80u) {
            if (!found && cp == cp_begin) {
                byte_begin = i;
                found = true;
            }
            if (!to_end && cp == cp_end) {
                byte_end = i;
                break;
            }
            ++cp;
        }
    }
    if (found && byte_end > byte_begin) {
        rel_off = byte_begin;
        out_len = byte_end - byte_begin;
    }
}

__device__ __forceinline__ void ComputeTrimCharsAfterCaseSpanDev(
    const uint8_t *p, uint32_t len, const tenzza::string::utf8_case::TrimCharsSpec &spec, bool to_upper,
    bool trim_left, bool trim_right, uint32_t &rel_off, uint32_t &out_len, bool &valid_utf8) {
    valid_utf8 = true;
    uint32_t s = 0u;
    uint32_t e = len;
    if (trim_left) {
        while (s < e) {
            uint32_t cp = 0u;
            const uint32_t adv = tenzza::string::utf8_case::DecodeUtf8CodepointForward(p + s, e - s, cp);
            if (adv == 0u) {
                valid_utf8 = false;
                rel_off = 0u;
                out_len = 0u;
                return;
            }
            const uint32_t mapped = to_upper ? tenzza::string::utf8_case::LookupUnicodeCase<true>(cp)
                                             : tenzza::string::utf8_case::LookupUnicodeCase<false>(cp);
            if (!tenzza::string::utf8_case::TrimCharsContains(spec, mapped)) break;
            s += adv;
        }
    }
    if (trim_right) {
        while (e > s) {
            uint32_t cp = 0u;
            const uint32_t dec = tenzza::string::utf8_case::DecodeUtf8CodepointBackward(p + s, e - s, cp);
            if (dec == 0u) {
                valid_utf8 = false;
                rel_off = 0u;
                out_len = 0u;
                return;
            }
            const uint32_t mapped = to_upper ? tenzza::string::utf8_case::LookupUnicodeCase<true>(cp)
                                             : tenzza::string::utf8_case::LookupUnicodeCase<false>(cp);
            if (!tenzza::string::utf8_case::TrimCharsContains(spec, mapped)) break;
            e -= dec;
        }
    }
    rel_off = s;
    out_len = e - s;
}

// Full-Unicode case-folded SQL LIKE matcher (zero intermediate allocation).
// Exact DuckDB 1.3.0 semantics: '_' matches 1 Unicode codepoint, '%' matches 0+ codepoints.
template <bool ToUpper>
__device__ __forceinline__ bool EvalCaseFoldLikeSpanDev(const uint8_t *s, uint32_t slen,
                                                        const uint8_t *pat, uint32_t plen,
                                                        bool &unsup_out) {
    unsup_out = false;
    uint32_t si = 0u;
    uint32_t pi = 0u;
    uint32_t star_pi = 0xFFFFFFFFu;
    uint32_t star_si = 0u;

    while (si < slen) {
        if (pi < plen && pat[pi] == static_cast<uint8_t>('%')) {
            while (pi < plen && pat[pi] == static_cast<uint8_t>('%')) ++pi;
            if (pi >= plen) {
                // Verify remaining UTF-8 validity cleanly on tail if non-ASCII bytes exist.
                uint32_t chk = 0u;
                if (!ValidateAndCountUtf8CpsDev(s + si, slen - si, chk)) {
                    unsup_out = true;
                    return false;
                }
                return true;
            }
            star_pi = pi;
            star_si = si;
            continue;
        }

        uint32_t scp = 0u;
        uint32_t s_step = 0u;
        if (s[si] < 0x80u) {
            scp = static_cast<uint32_t>(s[si]);
            s_step = 1u;
        } else {
            s_step = tenzza::string::utf8_case::DecodeUtf8CodepointForward(s + si, slen - si, scp);
            if (s_step == 0u) {
                unsup_out = true;
                return false;
            }
        }
        const uint32_t fcp = tenzza::string::utf8_case::LookupUnicodeCase<ToUpper>(scp);

        bool matched_cp = false;
        uint32_t p_step = 0u;
        if (pi < plen) {
            uint32_t pcp = 0u;
            if (pat[pi] < 0x80u) {
                pcp = static_cast<uint32_t>(pat[pi]);
                p_step = 1u;
            } else {
                p_step = tenzza::string::utf8_case::DecodeUtf8CodepointForward(pat + pi, plen - pi, pcp);
                if (p_step == 0u) {
                    unsup_out = true;
                    return false;
                }
            }
            if (pcp == static_cast<uint32_t>('_') || pcp == fcp) {
                matched_cp = true;
            }
        }

        if (matched_cp) {
            si += s_step;
            pi += p_step;
        } else if (star_pi != 0xFFFFFFFFu) {
            // Advance star_si by 1 codepoint
            uint32_t dummy = 0u;
            const uint32_t adv = (s[star_si] < 0x80u)
                                     ? 1u
                                     : tenzza::string::utf8_case::DecodeUtf8CodepointForward(
                                           s + star_si, slen - star_si, dummy);
            if (adv == 0u) {
                unsup_out = true;
                return false;
            }
            star_si += adv;
            si = star_si;
            pi = star_pi;
        } else {
            uint32_t chk = 0u;
            if (!ValidateAndCountUtf8CpsDev(s + si, slen - si, chk)) {
                unsup_out = true;
            }
            return false;
        }
    }

    while (pi < plen && pat[pi] == static_cast<uint8_t>('%')) ++pi;
    return pi == plen;
}

__device__ __forceinline__ int64_t EvalFusedChainI64SpanDev(const FusedChainDevParams &pr,
                                                            const uint8_t *p, uint32_t len,
                                                            bool &unsup_out) {
    unsup_out = false;
    const bool t_left = (pr.trim_side_flags & 1u) != 0u;
    const bool t_right = (pr.trim_side_flags & 2u) != 0u;
    switch (pr.chain_kind) {
    case TENZZA_STR_CHAIN_LENGTH_TRIM_WS:
    case TENZZA_STR_CHAIN_STRLEN_TRIM_WS: {
        uint32_t ro = 0u, rl = 0u;
        tenzza::string::utf8_case::ComputeTrimWsSpan(p, len, t_left, t_right, ro, rl);
        return (pr.chain_kind == TENZZA_STR_CHAIN_STRLEN_TRIM_WS)
                   ? static_cast<int64_t>(rl)
                   : static_cast<int64_t>(CountUtf8CpsDev(p + ro, rl));
    }
    case TENZZA_STR_CHAIN_LENGTH_TRIM_CHARS:
    case TENZZA_STR_CHAIN_STRLEN_TRIM_CHARS: {
        uint32_t ro = 0u, rl = 0u;
        tenzza::string::utf8_case::ComputeTrimCharsSpan(p, len, pr.trim_spec, t_left, t_right, ro, rl);
        return (pr.chain_kind == TENZZA_STR_CHAIN_STRLEN_TRIM_CHARS)
                   ? static_cast<int64_t>(rl)
                   : static_cast<int64_t>(CountUtf8CpsDev(p + ro, rl));
    }
    case TENZZA_STR_CHAIN_LENGTH_REPLACE:
    case TENZZA_STR_CHAIN_STRLEN_REPLACE: {
        const bool is_bytes = (pr.chain_kind == TENZZA_STR_CHAIN_STRLEN_REPLACE);
        if (pr.arg0_len == 0u || len < pr.arg0_len) {
            return is_bytes ? static_cast<int64_t>(len)
                            : static_cast<int64_t>(CountUtf8CpsDev(p, len));
        }
        const uint8_t f0 = pr.d_arg0[0];
        uint64_t acc = 0ULL;
        uint32_t pos = 0u;
        while (pos + pr.arg0_len <= len) {
            if (p[pos] == f0 &&
                (pr.arg0_len == 1u || BytesEqDev(p + pos, pr.d_arg0, pr.arg0_len))) {
                acc += is_bytes ? static_cast<uint64_t>(pr.arg1_len)
                                : static_cast<uint64_t>(pr.arg1_cp_len);
                pos += pr.arg0_len;
            } else {
                acc += (is_bytes || ((p[pos] & 0xC0u) != 0x80u)) ? 1ULL : 0ULL;
                ++pos;
            }
        }
        while (pos < len) {
            acc += (is_bytes || ((p[pos] & 0xC0u) != 0x80u)) ? 1ULL : 0ULL;
            ++pos;
        }
        return static_cast<int64_t>(acc);
    }
    case TENZZA_STR_CHAIN_SLICE_SPLIT_PART: {
        uint32_t ro = 0u, rl = 0u;
        ComputeSplitPartSpanDev(p, len, pr.d_arg0, pr.arg0_len, pr.start_pos, ro, rl);
        return (pr.slice_mode == 2u) ? static_cast<int64_t>(rl)
                                     : static_cast<int64_t>(CountUtf8CpsDev(p + ro, rl));
    }
    case TENZZA_STR_CHAIN_LENGTH_SUBSTR:
    case TENZZA_STR_CHAIN_STRLEN_SUBSTR: {
        uint32_t ro = 0u, rl = 0u;
        if (pr.slice_mode == 1u) {
            tenzza::string::utf8_case::ComputeLeftRightSpanUtf8(p, len, pr.slice_len, false, ro, rl);
        } else if (pr.slice_mode == 2u) {
            tenzza::string::utf8_case::ComputeLeftRightSpanUtf8(p, len, pr.slice_len, true, ro, rl);
        } else {
            ComputeSubstrSliceUtf8Dev(p, len, pr.start_pos, pr.slice_len, ro, rl);
        }
        return (pr.chain_kind == TENZZA_STR_CHAIN_STRLEN_SUBSTR)
                   ? static_cast<int64_t>(rl)
                   : static_cast<int64_t>(CountUtf8CpsDev(p + ro, rl));
    }
    case TENZZA_STR_CHAIN_LENGTH_LOWER:
    case TENZZA_STR_CHAIN_LENGTH_UPPER: {
        uint32_t cps = 0u;
        if (!ValidateAndCountUtf8CpsDev(p, len, cps)) {
            unsup_out = true;
            return 0LL;
        }
        return static_cast<int64_t>(cps);
    }
    case TENZZA_STR_CHAIN_STRLEN_LOWER: {
        uint32_t out_bytes = 0u;
        if (!tenzza::string::utf8_case::MeasureUtf8CaseSpan<false>(p, len, out_bytes)) {
            unsup_out = true;
            return 0LL;
        }
        return static_cast<int64_t>(out_bytes);
    }
    case TENZZA_STR_CHAIN_STRLEN_UPPER: {
        uint32_t out_bytes = 0u;
        if (!tenzza::string::utf8_case::MeasureUtf8CaseSpan<true>(p, len, out_bytes)) {
            unsup_out = true;
            return 0LL;
        }
        return static_cast<int64_t>(out_bytes);
    }
    case TENZZA_STR_CHAIN_LENGTH_LOWER_TRIM_WS:
    case TENZZA_STR_CHAIN_LENGTH_UPPER_TRIM_WS:
    case TENZZA_STR_CHAIN_LENGTH_TRIM_WS_LOWER:
    case TENZZA_STR_CHAIN_LENGTH_TRIM_WS_UPPER: {
        const bool to_up = (pr.chain_kind == TENZZA_STR_CHAIN_LENGTH_UPPER_TRIM_WS ||
                            pr.chain_kind == TENZZA_STR_CHAIN_LENGTH_TRIM_WS_UPPER);
        uint32_t ro = 0u, rl = 0u;
        tenzza::string::utf8_case::ComputeTrimWsSpan(p, len, t_left, t_right, ro, rl);
        uint32_t cps = 0u;
        const bool ok = to_up
                            ? tenzza::string::utf8_case::MeasureUtf8CaseCpsFastDev<true>(p + ro, rl, cps)
                            : tenzza::string::utf8_case::MeasureUtf8CaseCpsFastDev<false>(p + ro, rl, cps);
        if (!ok) {
            unsup_out = true;
            return 0LL;
        }
        return static_cast<int64_t>(cps);
    }
    case TENZZA_STR_CHAIN_STRLEN_LOWER_TRIM_WS:
    case TENZZA_STR_CHAIN_STRLEN_UPPER_TRIM_WS:
    case TENZZA_STR_CHAIN_STRLEN_TRIM_WS_LOWER:
    case TENZZA_STR_CHAIN_STRLEN_TRIM_WS_UPPER: {
        const bool to_up = (pr.chain_kind == TENZZA_STR_CHAIN_STRLEN_UPPER_TRIM_WS ||
                            pr.chain_kind == TENZZA_STR_CHAIN_STRLEN_TRIM_WS_UPPER);
        uint32_t ro = 0u, rl = 0u;
        tenzza::string::utf8_case::ComputeTrimWsSpan(p, len, t_left, t_right, ro, rl);
        uint32_t out_bytes = 0u;
        const bool ok = to_up ? tenzza::string::utf8_case::MeasureUtf8CaseSpan<true>(p + ro, rl, out_bytes)
                              : tenzza::string::utf8_case::MeasureUtf8CaseSpan<false>(p + ro, rl, out_bytes);
        if (!ok) {
            unsup_out = true;
            return 0LL;
        }
        return static_cast<int64_t>(out_bytes);
    }
    case TENZZA_STR_CHAIN_LENGTH_LOWER_TRIM_CHARS:
    case TENZZA_STR_CHAIN_LENGTH_UPPER_TRIM_CHARS: {
        const bool to_up = (pr.chain_kind == TENZZA_STR_CHAIN_LENGTH_UPPER_TRIM_CHARS);
        uint32_t ro = 0u, rl = 0u;
        tenzza::string::utf8_case::ComputeTrimCharsSpan(p, len, pr.trim_spec, t_left, t_right, ro, rl);
        uint32_t cps = 0u;
        const bool ok = to_up
                            ? tenzza::string::utf8_case::MeasureUtf8CaseCpsFastDev<true>(p + ro, rl, cps)
                            : tenzza::string::utf8_case::MeasureUtf8CaseCpsFastDev<false>(p + ro, rl, cps);
        if (!ok) {
            unsup_out = true;
            return 0LL;
        }
        return static_cast<int64_t>(cps);
    }
    case TENZZA_STR_CHAIN_STRLEN_LOWER_TRIM_CHARS:
    case TENZZA_STR_CHAIN_STRLEN_UPPER_TRIM_CHARS: {
        const bool to_up = (pr.chain_kind == TENZZA_STR_CHAIN_STRLEN_UPPER_TRIM_CHARS);
        uint32_t ro = 0u, rl = 0u;
        tenzza::string::utf8_case::ComputeTrimCharsSpan(p, len, pr.trim_spec, t_left, t_right, ro, rl);
        uint32_t out_bytes = 0u;
        const bool ok = to_up ? tenzza::string::utf8_case::MeasureUtf8CaseSpan<true>(p + ro, rl, out_bytes)
                              : tenzza::string::utf8_case::MeasureUtf8CaseSpan<false>(p + ro, rl, out_bytes);
        if (!ok) {
            unsup_out = true;
            return 0LL;
        }
        return static_cast<int64_t>(out_bytes);
    }
    case TENZZA_STR_CHAIN_LENGTH_TRIM_CHARS_LOWER:
    case TENZZA_STR_CHAIN_LENGTH_TRIM_CHARS_UPPER: {
        const bool to_up = (pr.chain_kind == TENZZA_STR_CHAIN_LENGTH_TRIM_CHARS_UPPER);
        uint32_t ro = 0u, rl = 0u;
        bool valid_u8 = true;
        ComputeTrimCharsAfterCaseSpanDev(p, len, pr.trim_spec, to_up, t_left, t_right, ro, rl,
                                         valid_u8);
        if (!valid_u8) {
            unsup_out = true;
            return 0LL;
        }
        uint32_t cps = 0u;
        const bool ok = to_up
                            ? tenzza::string::utf8_case::MeasureUtf8CaseCpsFastDev<true>(p + ro, rl, cps)
                            : tenzza::string::utf8_case::MeasureUtf8CaseCpsFastDev<false>(p + ro, rl, cps);
        if (!ok) {
            unsup_out = true;
            return 0LL;
        }
        return static_cast<int64_t>(cps);
    }
    case TENZZA_STR_CHAIN_STRLEN_TRIM_CHARS_LOWER:
    case TENZZA_STR_CHAIN_STRLEN_TRIM_CHARS_UPPER: {
        const bool to_up = (pr.chain_kind == TENZZA_STR_CHAIN_STRLEN_TRIM_CHARS_UPPER);
        uint32_t ro = 0u, rl = 0u;
        bool valid_u8 = true;
        ComputeTrimCharsAfterCaseSpanDev(p, len, pr.trim_spec, to_up, t_left, t_right, ro, rl,
                                         valid_u8);
        if (!valid_u8) {
            unsup_out = true;
            return 0LL;
        }
        uint32_t out_bytes = 0u;
        const bool ok = to_up ? tenzza::string::utf8_case::MeasureUtf8CaseSpan<true>(p + ro, rl, out_bytes)
                              : tenzza::string::utf8_case::MeasureUtf8CaseSpan<false>(p + ro, rl, out_bytes);
        if (!ok) {
            unsup_out = true;
            return 0LL;
        }
        return static_cast<int64_t>(out_bytes);
    }
    default:
        unsup_out = true;
        return 0LL;
    }
}

__device__ __forceinline__ bool EvalFusedChainBoolExtendedDev(const FusedChainDevParams &pr,
                                                              const uint8_t *p, uint32_t len,
                                                              bool &unsup_out);
template <bool ToUpper>
__device__ __forceinline__ bool EvalCaseFoldLiteralSpanDev(const uint8_t *s, uint32_t slen,
                                                           const uint8_t *lit, uint32_t llen,
                                                           uint8_t mode, bool &unsup_out);

__device__ __forceinline__ bool EvalFusedChainBoolSpanDev(const FusedChainDevParams &pr,
                                                          const uint8_t *p, uint32_t len,
                                                          bool &unsup_out) {
    if (pr.chain_kind >= TENZZA_STR_CHAIN_TRIM_EQ &&
        pr.chain_kind <= TENZZA_STR_CHAIN_REPLACE_MATCH) {
        return EvalFusedChainBoolExtendedDev(pr, p, len, unsup_out);
    }
    if (pr.trim_side_flags != 0u) {
        uint32_t ro = 0u, rl = 0u;
        tenzza::string::utf8_case::ComputeTrimWsSpan(p, len, (pr.trim_side_flags & 1u) != 0u,
                                          (pr.trim_side_flags & 2u) != 0u, ro, rl);
        p += ro;
        len = rl;
    }
    bool hit = false;
    if (pr.chain_kind == TENZZA_STR_CHAIN_LOWER_LIKE) {
        hit = (pr.slice_mode == 0u)
                  ? EvalCaseFoldLikeSpanDev<false>(p, len, pr.d_arg0, pr.arg0_len, unsup_out)
                  : EvalCaseFoldLiteralSpanDev<false>(p, len, pr.d_arg0, pr.arg0_len, pr.slice_mode,
                                                      unsup_out);
    } else if (pr.chain_kind == TENZZA_STR_CHAIN_UPPER_LIKE) {
        hit = (pr.slice_mode == 0u)
                  ? EvalCaseFoldLikeSpanDev<true>(p, len, pr.d_arg0, pr.arg0_len, unsup_out)
                  : EvalCaseFoldLiteralSpanDev<true>(p, len, pr.d_arg0, pr.arg0_len, pr.slice_mode,
                                                     unsup_out);
    } else {
        unsup_out = true;
        return false;
    }
    return pr.negated ? !hit : hit;
}

template <bool Write>
__device__ __forceinline__ bool EvalFusedChainVarcharSpanDev(const FusedChainDevParams &pr,
                                                             const uint8_t *p, uint32_t len,
                                                             uint8_t *dst, uint32_t &out_len,
                                                             bool &unsup_out, bool &ovf_out,
                                                             uint32_t known_out_len = 0xFFFFFFFFu) {
    out_len = 0u;
    unsup_out = false;
    ovf_out = false;
    const bool t_left = (pr.trim_side_flags & 1u) != 0u;
    const bool t_right = (pr.trim_side_flags & 2u) != 0u;

    switch (pr.chain_kind) {
    case TENZZA_STR_CHAIN_LOWER_TRIM_WS:
    case TENZZA_STR_CHAIN_UPPER_TRIM_WS: {
        const bool to_up = (pr.chain_kind == TENZZA_STR_CHAIN_UPPER_TRIM_WS);
        uint32_t ro = 0u, rl = 0u;
        tenzza::string::utf8_case::ComputeTrimWsSpan(p, len, t_left, t_right, ro, rl);
        uint32_t ml = known_out_len;
        if constexpr (!Write) {
            const bool ok = to_up ? tenzza::string::utf8_case::MeasureUtf8CaseSpan<true>(p + ro, rl, ml)
                                  : tenzza::string::utf8_case::MeasureUtf8CaseSpan<false>(p + ro, rl, ml);
            if (!ok) { unsup_out = true; return false; }
        } else if (ml == 0xFFFFFFFFu) {
            const bool ok = to_up ? tenzza::string::utf8_case::MeasureUtf8CaseSpan<true>(p + ro, rl, ml)
                                  : tenzza::string::utf8_case::MeasureUtf8CaseSpan<false>(p + ro, rl, ml);
            if (!ok) { unsup_out = true; return false; }
        }
        out_len = ml;
        if constexpr (Write) {
            if (ml > 0u) {
                if (to_up) tenzza::string::utf8_case::CopyUtf8CaseSpanByOutLen<true>(dst, p + ro, ml);
                else tenzza::string::utf8_case::CopyUtf8CaseSpanByOutLen<false>(dst, p + ro, ml);
            }
        }
        return true;
    }
    case TENZZA_STR_CHAIN_LOWER_TRIM_CHARS:
    case TENZZA_STR_CHAIN_UPPER_TRIM_CHARS: {
        const bool to_up = (pr.chain_kind == TENZZA_STR_CHAIN_UPPER_TRIM_CHARS);
        uint32_t ro = 0u, rl = 0u;
        tenzza::string::utf8_case::ComputeTrimCharsSpan(p, len, pr.trim_spec, t_left, t_right, ro, rl);
        uint32_t ml = known_out_len;
        if constexpr (!Write) {
            const bool ok = to_up ? tenzza::string::utf8_case::MeasureUtf8CaseSpan<true>(p + ro, rl, ml)
                                  : tenzza::string::utf8_case::MeasureUtf8CaseSpan<false>(p + ro, rl, ml);
            if (!ok) { unsup_out = true; return false; }
        } else if (ml == 0xFFFFFFFFu) {
            const bool ok = to_up ? tenzza::string::utf8_case::MeasureUtf8CaseSpan<true>(p + ro, rl, ml)
                                  : tenzza::string::utf8_case::MeasureUtf8CaseSpan<false>(p + ro, rl, ml);
            if (!ok) { unsup_out = true; return false; }
        }
        out_len = ml;
        if constexpr (Write) {
            if (ml > 0u) {
                if (to_up) tenzza::string::utf8_case::CopyUtf8CaseSpanByOutLen<true>(dst, p + ro, ml);
                else tenzza::string::utf8_case::CopyUtf8CaseSpanByOutLen<false>(dst, p + ro, ml);
            }
        }
        return true;
    }
    case TENZZA_STR_CHAIN_TRIM_CHARS_LOWER:
    case TENZZA_STR_CHAIN_TRIM_CHARS_UPPER: {
        const bool to_up = (pr.chain_kind == TENZZA_STR_CHAIN_TRIM_CHARS_UPPER);
        uint32_t ro = 0u, rl = 0u;
        bool valid_u8 = true;
        ComputeTrimCharsAfterCaseSpanDev(p, len, pr.trim_spec, to_up, t_left, t_right, ro, rl,
                                         valid_u8);
        if (!valid_u8) { unsup_out = true; return false; }
        uint32_t ml = known_out_len;
        if constexpr (!Write) {
            const bool ok = to_up ? tenzza::string::utf8_case::MeasureUtf8CaseSpan<true>(p + ro, rl, ml)
                                  : tenzza::string::utf8_case::MeasureUtf8CaseSpan<false>(p + ro, rl, ml);
            if (!ok) { unsup_out = true; return false; }
        } else if (ml == 0xFFFFFFFFu) {
            const bool ok = to_up ? tenzza::string::utf8_case::MeasureUtf8CaseSpan<true>(p + ro, rl, ml)
                                  : tenzza::string::utf8_case::MeasureUtf8CaseSpan<false>(p + ro, rl, ml);
            if (!ok) { unsup_out = true; return false; }
        }
        out_len = ml;
        if constexpr (Write) {
            if (ml > 0u) {
                if (to_up) tenzza::string::utf8_case::CopyUtf8CaseSpanByOutLen<true>(dst, p + ro, ml);
                else tenzza::string::utf8_case::CopyUtf8CaseSpanByOutLen<false>(dst, p + ro, ml);
            }
        }
        return true;
    }
    case TENZZA_STR_CHAIN_LEFT_TRIM_WS:
    case TENZZA_STR_CHAIN_LEFT_TRIM_CHARS: {
        uint32_t tro = 0u, trl = 0u;
        if (pr.chain_kind == TENZZA_STR_CHAIN_LEFT_TRIM_WS) {
            tenzza::string::utf8_case::ComputeTrimWsSpan(p, len, t_left, t_right, tro, trl);
        } else {
            tenzza::string::utf8_case::ComputeTrimCharsSpan(p, len, pr.trim_spec, t_left, t_right, tro, trl);
        }
        uint32_t lro = 0u, lrl = 0u;
        tenzza::string::utf8_case::ComputeLeftRightSpanUtf8(p + tro, trl, pr.slice_len, false, lro, lrl);
        out_len = lrl;
        if constexpr (Write) {
            if (lrl > 0u) HybridCopyBytesFastDev(dst, p + tro + lro, lrl);
        }
        return true;
    }
    case TENZZA_STR_CHAIN_SLICE_LOWER:
    case TENZZA_STR_CHAIN_SLICE_UPPER: {
        const bool to_up = (pr.chain_kind == TENZZA_STR_CHAIN_SLICE_UPPER);
        uint32_t ml = known_out_len;
        if constexpr (!Write) {
            const bool ok = to_up ? tenzza::string::utf8_case::MeasureUtf8CaseSpan<true>(p, len, ml)
                                  : tenzza::string::utf8_case::MeasureUtf8CaseSpan<false>(p, len, ml);
            if (!ok) { unsup_out = true; return false; }
        } else if (ml == 0xFFFFFFFFu) {
            const bool ok = to_up ? tenzza::string::utf8_case::MeasureUtf8CaseSpan<true>(p, len, ml)
                                  : tenzza::string::utf8_case::MeasureUtf8CaseSpan<false>(p, len, ml);
            if (!ok) { unsup_out = true; return false; }
        }
        out_len = ml;
        if constexpr (Write) {
            if (ml > 0u) {
                if (to_up) tenzza::string::utf8_case::CopyUtf8CaseSpanByOutLen<true>(dst, p, ml);
                else tenzza::string::utf8_case::CopyUtf8CaseSpanByOutLen<false>(dst, p, ml);
            }
        }
        return true;
    }
    case TENZZA_STR_CHAIN_SLICE_TRIM_WS:
    case TENZZA_STR_CHAIN_SLICE_TRIM_CHARS: {
        uint32_t ro = 0u, rl = 0u;
        if (pr.chain_kind == TENZZA_STR_CHAIN_SLICE_TRIM_WS) {
            tenzza::string::utf8_case::ComputeTrimWsSpan(p, len, t_left, t_right, ro, rl);
        } else {
            tenzza::string::utf8_case::ComputeTrimCharsSpan(p, len, pr.trim_spec, t_left, t_right, ro, rl);
        }
        out_len = rl;
        if constexpr (Write) {
            if (rl > 0u) HybridCopyBytesFastDev(dst, p + ro, rl);
        }
        return true;
    }
    case TENZZA_STR_CHAIN_SLICE_SUBSTR: {
        uint32_t ro = 0u, rl = 0u;
        if (pr.slice_mode == 1u) {
            tenzza::string::utf8_case::ComputeLeftRightSpanUtf8(p, len, pr.slice_len, false, ro, rl);
        } else if (pr.slice_mode == 2u) {
            tenzza::string::utf8_case::ComputeLeftRightSpanUtf8(p, len, pr.slice_len, true, ro, rl);
        } else {
            ComputeSubstrSliceUtf8Dev(p, len, pr.start_pos, pr.slice_len, ro, rl);
        }
        out_len = rl;
        if constexpr (Write) {
            if (rl > 0u) HybridCopyBytesFastDev(dst, p + ro, rl);
        }
        return true;
    }
    case TENZZA_STR_CHAIN_SLICE_REPLACE: {
        if (pr.arg0_len == 0u || len < pr.arg0_len) {
            out_len = len;
            if constexpr (Write) {
                if (len > 0u) CopyBytesSimple(dst, p, len);
            }
            return true;
        }
        const uint8_t f0 = pr.d_arg0[0];
        uint64_t acc = 0ULL;
        uint32_t pos = 0u;
        while (pos + pr.arg0_len <= len) {
            if (p[pos] == f0 &&
                (pr.arg0_len == 1u || BytesEqDev(p + pos, pr.d_arg0, pr.arg0_len))) {
                if constexpr (Write) {
                    if (pr.arg1_len > 0u) CopyBytesSimple(dst + acc, pr.d_arg1, pr.arg1_len);
                }
                acc += pr.arg1_len;
                pos += pr.arg0_len;
            } else {
                if constexpr (Write) dst[acc] = p[pos];
                ++acc;
                ++pos;
            }
        }
        if (pos < len) {
            if constexpr (Write) CopyBytesSimple(dst + acc, p + pos, len - pos);
            acc += (len - pos);
        }
        if (acc > kMaxU32) {
            ovf_out = true;
            return false;
        }
        out_len = static_cast<uint32_t>(acc);
        return true;
    }
    case TENZZA_STR_CHAIN_SLICE_SPLIT_PART: {
        uint32_t ro = 0u, rl = 0u;
        ComputeSplitPartSpanDev(p, len, pr.d_arg0, pr.arg0_len, pr.start_pos, ro, rl);
        out_len = rl;
        if constexpr (Write) {
            if (rl > 0u) CopyBytesSimple(dst, p + ro, rl);
        }
        return true;
    }
    default:
        unsup_out = true;
        return false;
    }
}

// ---------------------------------------------------------------------------
// Fused Chain Dict & Row Kernels (I64 / BOOL / VARCHAR)
// ---------------------------------------------------------------------------

struct FusedChainHybridOp {
    using HostArgs = FusedChainDevParams;
    struct Shared { FusedChainDevParams pr; };
    static __device__ __forceinline__ void LoadShared(const HostArgs &args, Shared &s) {
        if (threadIdx.x == 0u) s.pr = args;
        __syncthreads();
    }
    static __device__ __forceinline__ int64_t EvalI64(const Shared &s, const uint8_t *p,
                                                      uint32_t len, bool &unsup) {
        return EvalFusedChainI64SpanDev(s.pr, p, len, unsup);
    }
    static __device__ __forceinline__ bool EvalBool(const Shared &s, const uint8_t *p,
                                                    uint32_t len, bool &unsup) {
        return EvalFusedChainBoolSpanDev(s.pr, p, len, unsup);
    }
    static __device__ __forceinline__ void EvalVarcharMeasure(const Shared &s, const uint8_t *p,
                                                              uint32_t len, uint32_t &out_len,
                                                              bool &unsup, bool &ovf) {
        (void)EvalFusedChainVarcharSpanDev<false>(s.pr, p, len, nullptr, out_len, unsup, ovf);
    }
    static __device__ __forceinline__ void EvalVarcharWrite(const Shared &s, const uint8_t *p,
                                                            uint32_t len, uint8_t *dst) {
        uint32_t olen = 0u;
        bool unsup = false, ovf = false;
        (void)EvalFusedChainVarcharSpanDev<true>(s.pr, p, len, dst, olen, unsup, ovf);
    }
};

} // namespace tenzza::string::ext

#include "string/string_fused_pred_helpers.hpp"
#include "string/string_fused_chain_dict_kernels.hpp"

namespace tenzza::string::ext {

template <bool AllowFsst>
__global__ void FusedChainRowI64Kernel(ExtStrInputDev src, FusedChainDevParams pr,
                                       uint64_t row_count, int64_t *__restrict__ dst_i64,
                                       uint64_t *__restrict__ dst_valid,
                                       uint32_t *__restrict__ d_flags) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ BlockVNativeSegCache s_cache;
    const uint32_t tid = threadIdx.x;
    uint32_t l_null = 0u;
    uint32_t l_unsup = 0u;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += static_cast<uint64_t>(gridDim.x) * kBlockThreads) {
        LoadBlockVNativeSegCache(src, br, row_count, s_cache);
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        if (row < row_count) {
            ExtStrRowRawOrFsst sp{};
            if (ReadExtStrRowSpanCachedDev(src, row, &s_cache, sp)) {
                vf = 1u;
                bool u = false;
                int64_t v = 0LL;
                WithFsstFastOrColdDev<AllowFsst>(
                    sp.ptr, sp.len, sp.is_fsst, sp.fsst_syms, sp.fsst_slens,
                    [&](const uint8_t *bp, uint32_t bl) {
                        v = EvalFusedChainI64SpanDev(pr, bp, bl, u);
                    },
                    u);
                dst_i64[row] = u ? 0LL : v;
                if (u) l_unsup = 1u;
            } else {
                dst_i64[row] = 0LL;
                l_null = 1u;
            }
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }
    if (l_null != 0u) atomicOr(&d_flags[0], 1u);
    if (l_unsup != 0u) atomicOr(&d_flags[1], 1u);
}

template <bool AllowFsst>
__global__ void FusedChainRowBoolKernel(ExtStrInputDev src, FusedChainDevParams pr,
                                        uint64_t row_count, uint8_t *__restrict__ dst_bool,
                                        uint64_t *__restrict__ dst_valid,
                                        uint32_t *__restrict__ d_flags) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ BlockVNativeSegCache s_cache;
    const uint32_t tid = threadIdx.x;
    uint32_t l_null = 0u;
    uint32_t l_unsup = 0u;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += static_cast<uint64_t>(gridDim.x) * kBlockThreads) {
        LoadBlockVNativeSegCache(src, br, row_count, s_cache);
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        if (row < row_count) {
            ExtStrRowRawOrFsst sp{};
            if (ReadExtStrRowSpanCachedDev(src, row, &s_cache, sp)) {
                vf = 1u;
                bool u = false;
                bool hit = false;
                WithFsstFastOrColdDev<AllowFsst>(
                    sp.ptr, sp.len, sp.is_fsst, sp.fsst_syms, sp.fsst_slens,
                    [&](const uint8_t *bp, uint32_t bl) {
                        hit = EvalFusedChainBoolSpanDev(pr, bp, bl, u);
                    },
                    u);
                dst_bool[row] = hit ? 1u : 0u;
                if (u) l_unsup = 1u;
            } else {
                dst_bool[row] = 0u;
                l_null = 1u;
            }
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }
    if (l_null != 0u) atomicOr(&d_flags[0], 1u);
    if (l_unsup != 0u) atomicOr(&d_flags[1], 1u);
}

template <bool AllowFsst>
__global__ void FusedChainRowVarcharMeasureKernel(ExtStrInputDev src, FusedChainDevParams pr,
                                                  uint64_t row_count,
                                                  uint32_t *__restrict__ d_row_len,
                                                  uint32_t *__restrict__ dst_offsets,
                                                  uint64_t *__restrict__ dst_valid,
                                                  uint32_t *__restrict__ d_flags,
                                                  unsigned long long *__restrict__ d_total_bytes) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ uint64_t s_bytes[kBlockThreads];
    __shared__ BlockVNativeSegCache s_cache;
    const uint32_t tid = threadIdx.x;
    const bool need_seg_cache = (src.kind == kInVNativeNoFsst || src.kind == kInVNativeFsst);
    if (blockIdx.x == 0u && tid == 0u) dst_offsets[0] = 0u;
    uint32_t l_null = 0u;
    uint32_t l_err = 0u;
    uint64_t l_bytes = 0ULL;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += static_cast<uint64_t>(gridDim.x) * kBlockThreads) {
        if (need_seg_cache) LoadBlockVNativeSegCache(src, br, row_count, s_cache);
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        if (row < row_count) {
            ExtStrRowRawOrFsst sp{};
            if (ReadExtStrRowSpanCachedDev(src, row, need_seg_cache ? &s_cache : nullptr, sp)) {
                vf = 1u;
                uint32_t olen = 0u;
                bool unsup = false;
                bool ovf = false;
                WithFsstFastOrColdDev<AllowFsst>(
                    sp.ptr, sp.len, sp.is_fsst, sp.fsst_syms, sp.fsst_slens,
                    [&](const uint8_t *bp, uint32_t bl) {
                        (void)EvalFusedChainVarcharSpanDev<false>(pr, bp, bl, nullptr, olen, unsup,
                                                                  ovf);
                    },
                    unsup);
                if (unsup) l_err |= 1u;
                if (ovf) l_err |= 2u;
                d_row_len[row] = olen;
                l_bytes += olen;
            } else {
                d_row_len[row] = 0u;
                l_null = 1u;
            }
        }
        if (dst_valid != nullptr) PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }
    if (l_null != 0u) atomicOr(&d_flags[0], 1u);
    if (l_err != 0u) atomicOr(&d_flags[1], l_err);
    BlockAccumBytes(s_bytes, l_bytes, d_total_bytes);
}

template <bool AllowFsst>
__global__ void FusedChainRowVarcharWriteKernel(ExtStrInputDev src, FusedChainDevParams pr,
                                                uint64_t row_count,
                                                const uint32_t *__restrict__ dst_offsets,
                                                uint8_t *__restrict__ dst_bytes) {
    __shared__ BlockVNativeSegCache s_cache;
    const uint32_t tid = threadIdx.x;
    const bool need_seg_cache = (src.kind == kInVNativeNoFsst || src.kind == kInVNativeFsst);
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += static_cast<uint64_t>(gridDim.x) * kBlockThreads) {
        if (need_seg_cache) LoadBlockVNativeSegCache(src, br, row_count, s_cache);
        const uint64_t row = br + tid;
        if (row >= row_count) continue;
        const uint32_t off0 = dst_offsets[row];
        const uint32_t klen = dst_offsets[row + 1u] - off0;
        if (klen == 0u) continue;
        ExtStrRowRawOrFsst sp{};
        if (!ReadExtStrRowSpanCachedDev(src, row, need_seg_cache ? &s_cache : nullptr, sp)) continue;
        uint8_t *dst = dst_bytes + off0;
        uint32_t olen = 0u;
        bool unsup = false;
        bool ovf = false;
        WithFsstFastOrColdDev<AllowFsst>(
            sp.ptr, sp.len, sp.is_fsst, sp.fsst_syms, sp.fsst_slens,
            [&](const uint8_t *bp, uint32_t bl) {
                (void)EvalFusedChainVarcharSpanDev<true>(pr, bp, bl, dst, olen, unsup, ovf, klen);
            },
            unsup);
    }
}

// ---------------------------------------------------------------------------
// Host Dispatcher for tenzza_string_fused_chain
// ---------------------------------------------------------------------------

inline bool IsFusedChainI64Kind(int32_t k) {
    return (k >= TENZZA_STR_CHAIN_LENGTH_TRIM_WS && k <= TENZZA_STR_CHAIN_STRLEN_UPPER) ||
           (k >= TENZZA_STR_CHAIN_LENGTH_LOWER_TRIM_WS &&
            k <= TENZZA_STR_CHAIN_STRLEN_TRIM_CHARS_UPPER);
}

inline bool IsFusedChainBoolKind(int32_t k) {
    return k == TENZZA_STR_CHAIN_LOWER_LIKE || k == TENZZA_STR_CHAIN_UPPER_LIKE ||
           (k >= TENZZA_STR_CHAIN_TRIM_EQ && k <= TENZZA_STR_CHAIN_REPLACE_MATCH);
}

inline bool IsFusedChainVarcharKind(int32_t k) {
    return (k >= TENZZA_STR_CHAIN_LOWER_TRIM_WS && k <= TENZZA_STR_CHAIN_LEFT_TRIM_CHARS) ||
           (k >= TENZZA_STR_CHAIN_SLICE_LOWER && k <= TENZZA_STR_CHAIN_SLICE_SPLIT_PART);
}

inline int32_t EvalFusedStringChainHost(const TenzzaColumnView *src_col,
                                        const TenzzaFusedStringChainDesc *desc,
                                        TenzzaColumnView *dst_out, int32_t device_id) {
    if (!src_col || !desc || !dst_out) return TENZZA_STRING_ERR_INVALID_ARG;
    if (desc->collation_is_non_binary != 0u) return TENZZA_STRING_ERR_NON_BINARY_COLLATION;
    const int32_t kind = desc->chain_kind;
    const bool split_part_len_mode =
        (kind == TENZZA_STR_CHAIN_SLICE_SPLIT_PART && desc->slice_mode != 0u);
    const bool out_i64 = IsFusedChainI64Kind(kind) || split_part_len_mode;
    const bool out_bool = IsFusedChainBoolKind(kind);
    const bool out_vc = IsFusedChainVarcharKind(kind) && !split_part_len_mode;
    if (!out_i64 && !out_bool && !out_vc) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
    if (desc->arg0_len > 0u && !desc->arg0_bytes) return TENZZA_STRING_ERR_INVALID_ARG;
    if (desc->arg1_len > 0u && !desc->arg1_bytes) return TENZZA_STRING_ERR_INVALID_ARG;

    const int32_t dev_rc = ValidateDevice(device_id);
    if (dev_rc != TENZZA_STRING_OK) return dev_rc;

    std::vector<std::shared_ptr<GpuColEntry>> pinned;
    std::shared_ptr<GpuVarcharNativeCompCol> vnative;
    std::shared_ptr<GpuVarcharDictCol> vdict;
    ExtStrInputDev src{};
    const int32_t res_rc = ResolveStringInput(*src_col, src, pinned, &vnative, &vdict);
    if (res_rc != TENZZA_STRING_OK) return res_rc;

    uint64_t row_count = 0ULL;
    const int32_t sl_rc =
        ApplySliceToExtStrInput(src, desc->slice_row_offset, desc->slice_row_count, row_count);
    if (sl_rc != TENZZA_STRING_OK) return sl_rc;

    FusedChainDevParams pr{};
    pr.chain_kind = kind;
    pr.trim_side_flags = desc->trim_side_flags;
    pr.arg0_len = desc->arg0_len;
    pr.arg1_len = desc->arg1_len;
    pr.slice_mode = desc->slice_mode;
    pr.negated = desc->negated;
    pr.start_pos = desc->start_pos;
    pr.slice_len = desc->slice_len;

    const bool needs_trim_chars =
        (kind == TENZZA_STR_CHAIN_LENGTH_TRIM_CHARS || kind == TENZZA_STR_CHAIN_STRLEN_TRIM_CHARS ||
         kind == TENZZA_STR_CHAIN_LOWER_TRIM_CHARS || kind == TENZZA_STR_CHAIN_UPPER_TRIM_CHARS ||
         kind == TENZZA_STR_CHAIN_TRIM_CHARS_LOWER || kind == TENZZA_STR_CHAIN_TRIM_CHARS_UPPER ||
         kind == TENZZA_STR_CHAIN_LEFT_TRIM_CHARS || kind == TENZZA_STR_CHAIN_SLICE_TRIM_CHARS ||
         (kind >= TENZZA_STR_CHAIN_LENGTH_LOWER_TRIM_CHARS &&
          kind <= TENZZA_STR_CHAIN_STRLEN_LOWER_TRIM_CHARS + 1) ||
         (kind >= TENZZA_STR_CHAIN_LENGTH_TRIM_CHARS_LOWER &&
          kind <= TENZZA_STR_CHAIN_STRLEN_TRIM_CHARS_UPPER) ||
         (kind == TENZZA_STR_CHAIN_TRIM_EQ && desc->slice_mode == 1u));
    if (needs_trim_chars) {
        if (!tenzza::string::utf8_case::PrepareTrimCharsHost(desc->arg0_bytes, desc->arg0_len, pr.trim_spec)) {
            return TENZZA_STRING_ERR_UNSUPPORTED_OP;
        }
    }
    if (kind == TENZZA_STR_CHAIN_LENGTH_REPLACE && desc->arg1_len > 0u) {
        uint32_t cps = 0u;
        for (uint32_t i = 0u; i < desc->arg1_len; ++i) {
            if ((desc->arg1_bytes[i] & 0xC0u) != 0x80u) ++cps;
        }
        pr.arg1_cp_len = cps;
    }

    std::memset(dst_out, 0, sizeof(*dst_out));
    const int32_t out_dtype = out_i64 ? TENZZA_DTYPE_I64 : (out_bool ? TENZZA_DTYPE_BOOL : TENZZA_DTYPE_VARCHAR);
    if (row_count == 0ULL) {
        dst_out->dtype = out_dtype;
        dst_out->storage_kind = TENZZA_STORAGE_FLAT;
        return TENZZA_STRING_OK;
    }

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST,
                                                   kScratchAlign, device_id);
    if (!sc || !sc.Ensure(kScratchAlign, kScratchAlign, device_id)) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;

    ScopedDeviceBuf b_arg0(device_id), b_arg1(device_id);
    DictPushdownHost dph(device_id);
    StreamSyncGuard outer_guard(stream);

    if (!needs_trim_chars && desc->arg0_len > 0u) {
        if (!b_arg0.Alloc(desc->arg0_len)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
        outer_guard.dirty = true;
        if (HipFail(hipMemcpyAsync(b_arg0.ptr, desc->arg0_bytes, desc->arg0_len,
                                   hipMemcpyHostToDevice, stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        pr.d_arg0 = b_arg0.As<uint8_t>();
    }
    if (desc->arg1_len > 0u) {
        if (!b_arg1.Alloc(desc->arg1_len)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
        outer_guard.dirty = true;
        if (HipFail(hipMemcpyAsync(b_arg1.ptr, desc->arg1_bytes, desc->arg1_len,
                                   hipMemcpyHostToDevice, stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        pr.d_arg1 = b_arg1.As<uint8_t>();
    }

    // Per-segment hybrid LocalDict + SMEM FSST + Uncompressed + All-Null path on VNative columns.
    if ((src.kind == kInVNativeNoFsst || src.kind == kInVNativeFsst) && vnative) {
        int32_t hrc = 1;
        if (out_i64) {
            hrc = RunHybridVNativeI64Host<FusedChainHybridOp>(src, vnative, pr, row_count, dst_out,
                                                              device_id, stream);
        } else if (out_bool) {
            RegexMultiReqLit chain_mreq{};
            const RegexMultiReqLit *chain_mreq_ptr = nullptr;
            if ((kind == TENZZA_STR_CHAIN_LOWER_LIKE || kind == TENZZA_STR_CHAIN_UPPER_LIKE) &&
                desc->negated == 0u && desc->arg0_bytes != nullptr && desc->arg0_len > 0u) {
                const bool is_lower = (kind == TENZZA_STR_CHAIN_LOWER_LIKE);
                uint32_t best_off = 0u, best_len = 0u;
                uint32_t cur_off = 0u, cur_len = 0u;
                for (uint32_t i = 0u; i < desc->arg0_len; ++i) {
                    const uint8_t ch = desc->arg0_bytes[i];
                    const bool is_wc = (desc->slice_mode == 0u && (ch == '%' || ch == '_'));
                    // Exclude ASCII letters that non-ASCII UTF-8 codepoints can fold into:
                    // LOWER: U+0130 -> 'i', U+212A -> 'k'; UPPER: U+017F -> 'S', U+0131 -> 'I'.
                    const uint8_t lo = (ch >= 'A' && ch <= 'Z') ? static_cast<uint8_t>(ch + 32u) : ch;
                    const bool fold_ambig = is_lower ? (lo == 'i' || lo == 'k')
                                                     : (lo == 's' || lo == 'i');
                    const bool safe = !is_wc && ch < 0x80u && !fold_ambig;
                    if (safe) {
                        if (cur_len == 0u) cur_off = i;
                        ++cur_len;
                        if (cur_len > best_len) {
                            best_off = cur_off;
                            best_len = cur_len;
                        }
                    } else {
                        cur_len = 0u;
                    }
                }
                if (best_len >= 2u) {
                    const uint32_t use_len =
                        (best_len > static_cast<uint32_t>(sizeof(chain_mreq.lits[0].bytes))) ? static_cast<uint32_t>(sizeof(chain_mreq.lits[0].bytes)) : best_len;
                    chain_mreq.count = 1u;
                    chain_mreq.lits[0].len = static_cast<uint8_t>(use_len);
                    chain_mreq.lits[0].icase = 1u;
                    for (uint32_t j = 0u; j < use_len; ++j) {
                        const uint8_t b = desc->arg0_bytes[best_off + j];
                        chain_mreq.lits[0].bytes[j] =
                            (b >= 'A' && b <= 'Z') ? static_cast<uint8_t>(b + 32u) : b;
                    }
                    chain_mreq_ptr = &chain_mreq;
                }
            }
            hrc = RunHybridVNativeBoolHost<FusedChainHybridOp>(src, vnative, pr, row_count, dst_out,
                                                               device_id, stream, chain_mreq_ptr);
        } else {
            hrc = RunHybridVNativeVarcharHost<FusedChainHybridOp>(src, vnative, pr, row_count,
                                                                  dst_out, device_id, stream);
        }
        if (hrc != 1) {
            if (hrc == TENZZA_STRING_OK) outer_guard.dirty = false;
            return hrc;
        }
    }

    const bool use_dict = PrepareDictPushdownHost(src, vnative, vdict, row_count, out_vc, device_id,
                                                  stream, dph);
    if (use_dict) outer_guard.dirty = true;

    if (out_i64) {
        const uint64_t valid_words = (row_count + 63ULL) / 64ULL;
        ScopedDeviceBuf b_data(device_id), b_val(device_id), b_flags(device_id), b_eres(device_id);
        uint32_t h_flags[2]{0u, 0u};
        StreamSyncGuard guard(stream);
        if (!b_data.Alloc(row_count * sizeof(int64_t)) ||
            !b_val.Alloc(valid_words * sizeof(uint64_t)) || !b_flags.Alloc(8u)) {
            return TENZZA_STRING_ERR_DEVICE_ALLOC;
        }
        guard.dirty = true;
        if (HipFail(hipMemsetAsync(b_flags.ptr, 0, 8u, stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        auto *d_flags = b_flags.As<uint32_t>();
        if (use_dict) {
            if (!b_eres.Alloc(static_cast<uint64_t>(dph.dev.total_entries) * sizeof(int64_t))) {
                return TENZZA_STRING_ERR_DEVICE_ALLOC;
            }
            if (dph.dev.has_dict_fsst != 0u) {
                FusedChainDictI64Kernel<true><<<GridBlocksFor(dph.dev.total_entries), kBlockThreads,
                                                0, stream>>>(dph.dev, pr, b_eres.As<int64_t>());
            } else {
                FusedChainDictI64Kernel<false><<<GridBlocksFor(dph.dev.total_entries),
                                                 kBlockThreads, 0, stream>>>(dph.dev, pr,
                                                                             b_eres.As<int64_t>());
            }
            DictBroadcastI64Kernel<<<GridBlocksFor(row_count), kBlockThreads, 0, stream>>>(
                dph.dev, b_eres.As<int64_t>(), row_count, b_data.As<int64_t>(),
                b_val.As<uint64_t>(), d_flags);
        } else {
            const uint32_t grid = GridBlocksFor(row_count);
            if (src.kind == kInVNativeFsst) {
                FusedChainRowI64Kernel<true><<<grid, kBlockThreads, 0, stream>>>(
                    src, pr, row_count, b_data.As<int64_t>(), b_val.As<uint64_t>(), d_flags);
            } else {
                FusedChainRowI64Kernel<false><<<grid, kBlockThreads, 0, stream>>>(
                    src, pr, row_count, b_data.As<int64_t>(), b_val.As<uint64_t>(), d_flags);
            }
        }
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(h_flags, d_flags, 8u, hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        guard.dirty = false;
        outer_guard.dirty = false;
        if (h_flags[1] != 0u) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
        dst_out->dtype = TENZZA_DTYPE_I64;
        dst_out->storage_kind = TENZZA_STORAGE_FLAT;
        dst_out->row_count = row_count;
        dst_out->byte_count = row_count * sizeof(int64_t);
        dst_out->d_data = b_data.Release();
        if (h_flags[0] != 0u) {
            dst_out->d_valid_bits = static_cast<uint64_t *>(b_val.Release());
            dst_out->has_nulls = 1u;
        } else {
            dst_out->d_valid_bits = nullptr;
            dst_out->has_nulls = 0u;
        }
        return TENZZA_STRING_OK;
    }

    if (out_bool) {
        const uint64_t valid_words = (row_count + 63ULL) / 64ULL;
        ScopedDeviceBuf b_data(device_id), b_val(device_id), b_flags(device_id), b_eres(device_id);
        uint32_t h_flags[2]{0u, 0u};
        StreamSyncGuard guard(stream);
        if (!b_data.Alloc(row_count) || !b_val.Alloc(valid_words * sizeof(uint64_t)) ||
            !b_flags.Alloc(8u)) {
            return TENZZA_STRING_ERR_DEVICE_ALLOC;
        }
        guard.dirty = true;
        if (HipFail(hipMemsetAsync(b_flags.ptr, 0, 8u, stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        auto *d_flags = b_flags.As<uint32_t>();
        if (use_dict) {
            if (!b_eres.Alloc(static_cast<uint64_t>(dph.dev.total_entries))) {
                return TENZZA_STRING_ERR_DEVICE_ALLOC;
            }
            if (dph.dev.has_dict_fsst != 0u) {
                FusedChainDictBoolKernel<true><<<GridBlocksFor(dph.dev.total_entries),
                                                 kBlockThreads, 0, stream>>>(dph.dev, pr,
                                                                             b_eres.As<uint8_t>());
            } else {
                FusedChainDictBoolKernel<false><<<GridBlocksFor(dph.dev.total_entries),
                                                  kBlockThreads, 0, stream>>>(dph.dev, pr,
                                                                              b_eres.As<uint8_t>());
            }
            DictBroadcastBoolKernel<<<GridBlocksFor(row_count), kBlockThreads, 0, stream>>>(
                dph.dev, b_eres.As<uint8_t>(), row_count, b_data.As<uint8_t>(),
                b_val.As<uint64_t>(), d_flags);
        } else {
            const uint32_t grid = GridBlocksFor(row_count);
            if (src.kind == kInVNativeFsst) {
                FusedChainRowBoolKernel<true><<<grid, kBlockThreads, 0, stream>>>(
                    src, pr, row_count, b_data.As<uint8_t>(), b_val.As<uint64_t>(), d_flags);
            } else {
                FusedChainRowBoolKernel<false><<<grid, kBlockThreads, 0, stream>>>(
                    src, pr, row_count, b_data.As<uint8_t>(), b_val.As<uint64_t>(), d_flags);
            }
        }
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(h_flags, d_flags, 8u, hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        guard.dirty = false;
        outer_guard.dirty = false;
        if (h_flags[1] != 0u) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
        dst_out->dtype = TENZZA_DTYPE_BOOL;
        dst_out->storage_kind = TENZZA_STORAGE_FLAT;
        dst_out->row_count = row_count;
        dst_out->byte_count = row_count;
        dst_out->d_data = b_data.Release();
        if (h_flags[0] != 0u) {
            dst_out->d_valid_bits = static_cast<uint64_t *>(b_val.Release());
            dst_out->has_nulls = 1u;
        } else {
            dst_out->d_valid_bits = nullptr;
            dst_out->has_nulls = 0u;
        }
        return TENZZA_STRING_OK;
    }

    // VARCHAR output: try O(|dict|) materialization + broadcast first (GlobalDict).
    if (use_dict) {
        const uint32_t n_ent = dph.dev.total_entries;
        ScopedDeviceBuf b_elen(device_id), b_eerr(device_id), b_eoff(device_id), b_etotal(device_id),
            b_escan(device_id), b_ebytes(device_id);
        unsigned long long h_etotal = 0ULL;
        StreamSyncGuard guard(stream);
        if (b_elen.Alloc(static_cast<uint64_t>(n_ent) * sizeof(uint32_t)) &&
            b_eerr.Alloc(static_cast<uint64_t>(n_ent)) &&
            b_eoff.Alloc((static_cast<uint64_t>(n_ent) + 1ULL) * sizeof(uint32_t)) &&
            b_etotal.Alloc(sizeof(unsigned long long))) {
            guard.dirty = true;
            if (!HipFail(hipMemsetAsync(b_etotal.ptr, 0, sizeof(unsigned long long), stream))) {
                auto *d_etotal = b_etotal.As<unsigned long long>();
                size_t escan_bytes = 0u;
                if (!HipFail(tenzza::runtime::prim::InclusiveSum(nullptr, escan_bytes,
                                                         b_elen.As<uint32_t>(),
                                                         b_eoff.As<uint32_t>() + 1, n_ent,
                                                         stream)) &&
                    b_escan.Alloc(escan_bytes)) {
                    const uint32_t egrid = GridBlocksFor(n_ent);
                    if (dph.dev.has_dict_fsst != 0u) {
                        FusedChainDictVarcharMeasureKernel<true>
                            <<<egrid, kBlockThreads, 0, stream>>>(
                                dph.dev, pr, b_elen.As<uint32_t>(), b_eerr.As<uint8_t>(),
                                b_eoff.As<uint32_t>(), d_etotal);
                    } else {
                        FusedChainDictVarcharMeasureKernel<false>
                            <<<egrid, kBlockThreads, 0, stream>>>(
                                dph.dev, pr, b_elen.As<uint32_t>(), b_eerr.As<uint8_t>(),
                                b_eoff.As<uint32_t>(), d_etotal);
                    }
                    if (!HipFail(hipGetLastError()) &&
                        !HipFail(tenzza::runtime::prim::InclusiveSum(b_escan.ptr, escan_bytes,
                                                             b_elen.As<uint32_t>(),
                                                             b_eoff.As<uint32_t>() + 1, n_ent,
                                                             stream)) &&
                        !HipFail(hipMemcpyAsync(&h_etotal, d_etotal, sizeof(unsigned long long),
                                                hipMemcpyDeviceToHost, stream)) &&
                        !HipFail(hipStreamSynchronize(stream))) {
                        guard.dirty = false;
                        const uint64_t dict_bytes = static_cast<uint64_t>(h_etotal);
                        if (dict_bytes <= MaxDictMaterializeBytes(device_id) &&
                            dict_bytes <= kMaxExtOutBytes) {
                            bool dict_ok = true;
                            if (dict_bytes > 0ULL) {
                                if (!b_ebytes.Alloc(dict_bytes)) {
                                    dict_ok = false;
                                } else {
                                    guard.dirty = true;
                                    if (dph.dev.has_dict_fsst != 0u) {
                                        FusedChainDictVarcharWriteKernel<true>
                                            <<<egrid, kBlockThreads, 0, stream>>>(
                                                dph.dev, pr, b_eerr.As<uint8_t>(),
                                                b_eoff.As<uint32_t>(), b_ebytes.As<uint8_t>());
                                    } else {
                                        FusedChainDictVarcharWriteKernel<false>
                                            <<<egrid, kBlockThreads, 0, stream>>>(
                                                dph.dev, pr, b_eerr.As<uint8_t>(),
                                                b_eoff.As<uint32_t>(), b_ebytes.As<uint8_t>());
                                    }
                                    if (HipFail(hipGetLastError()) ||
                                        HipFail(hipStreamSynchronize(stream))) {
                                        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
                                    }
                                    guard.dirty = false;
                                }
                            }
                            if (dict_ok) {
                                const int32_t brc = BroadcastDictVarcharOutput(
                                    dph.dev, b_ebytes.As<uint8_t>(), b_eoff.As<uint32_t>(),
                                    b_elen.As<uint32_t>(), row_count, dst_out, device_id, stream,
                                    b_eerr.As<uint8_t>());
                                if (brc == TENZZA_STRING_OK) outer_guard.dirty = false;
                                return brc;
                            }
                        }
                    }
                }
            }
        }
    }

    // Direct 2-pass exact-sizing row path (FLAT VARCHAR or dict-budget fallback).
    const bool flat_no_nulls = (src.kind == kInFlat && src.d_valid_bits == nullptr);
    const uint64_t valid_words = (row_count + 63ULL) / 64ULL;
    ScopedDeviceBuf b_off(device_id), b_len(device_id), b_val(device_id), b_data(device_id),
        b_scan_tmp(device_id), b_meta(device_id);
    struct MetaPod {
        uint32_t flags[2];
        unsigned long long total_bytes;
    } h_meta{};
    StreamSyncGuard guard(stream);
    if (!b_off.Alloc((row_count + 1ULL) * sizeof(uint32_t)) ||
        !b_len.Alloc(row_count * sizeof(uint32_t)) ||
        (!flat_no_nulls && !b_val.Alloc(valid_words * sizeof(uint64_t))) || !b_meta.Alloc(16u)) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }
    guard.dirty = true;
    if (HipFail(hipMemsetAsync(b_meta.ptr, 0, 16u, stream))) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    auto *d_flags = b_meta.As<uint32_t>();
    auto *d_total = reinterpret_cast<unsigned long long *>(d_flags + 2);
    auto *d_val = flat_no_nulls ? nullptr : b_val.As<uint64_t>();

    size_t scan_tmp_bytes = 0u;
    if (HipFail(tenzza::runtime::prim::InclusiveSum(nullptr, scan_tmp_bytes, b_len.As<uint32_t>(),
                                            b_off.As<uint32_t>() + 1,
                                            static_cast<size_t>(row_count), stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    if (!b_scan_tmp.Alloc(scan_tmp_bytes)) return TENZZA_STRING_ERR_DEVICE_ALLOC;

    const uint32_t grid = GridBlocksFor(row_count);
    if (src.kind == kInVNativeFsst) {
        FusedChainRowVarcharMeasureKernel<true><<<grid, kBlockThreads, 0, stream>>>(
            src, pr, row_count, b_len.As<uint32_t>(), b_off.As<uint32_t>(), d_val,
            d_flags, d_total);
    } else {
        FusedChainRowVarcharMeasureKernel<false><<<grid, kBlockThreads, 0, stream>>>(
            src, pr, row_count, b_len.As<uint32_t>(), b_off.As<uint32_t>(), d_val,
            d_flags, d_total);
    }
    if (HipFail(hipGetLastError()) ||
        HipFail(tenzza::runtime::prim::InclusiveSum(b_scan_tmp.ptr, scan_tmp_bytes, b_len.As<uint32_t>(),
                                            b_off.As<uint32_t>() + 1,
                                            static_cast<size_t>(row_count), stream)) ||
        HipFail(hipMemcpyAsync(&h_meta, b_meta.ptr, sizeof(h_meta), hipMemcpyDeviceToHost,
                               stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    guard.dirty = false;
    if ((h_meta.flags[1] & 1u) != 0u) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
    if ((h_meta.flags[1] & 2u) != 0u) return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;
    const uint64_t total_bytes = static_cast<uint64_t>(h_meta.total_bytes);
    if (total_bytes > kMaxExtOutBytes) return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;

    if (total_bytes > 0ULL) {
        if (!b_data.Alloc(total_bytes)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
        guard.dirty = true;
        if (src.kind == kInVNativeFsst) {
            FusedChainRowVarcharWriteKernel<true><<<grid, kBlockThreads, 0, stream>>>(
                src, pr, row_count, b_off.As<uint32_t>(), b_data.As<uint8_t>());
        } else {
            FusedChainRowVarcharWriteKernel<false><<<grid, kBlockThreads, 0, stream>>>(
                src, pr, row_count, b_off.As<uint32_t>(), b_data.As<uint8_t>());
        }
        if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        guard.dirty = false;
    }
    outer_guard.dirty = false;

    dst_out->dtype = TENZZA_DTYPE_VARCHAR;
    dst_out->storage_kind = TENZZA_STORAGE_FLAT;
    dst_out->row_count = row_count;
    dst_out->byte_count = total_bytes;
    dst_out->d_data = b_data.Release();
    dst_out->d_offs = static_cast<uint32_t *>(b_off.Release());
    dst_out->d_lens = static_cast<uint32_t *>(b_len.Release());
    if (!flat_no_nulls && h_meta.flags[0] != 0u) {
        dst_out->d_valid_bits = static_cast<uint64_t *>(b_val.Release());
        dst_out->has_nulls = 1u;
    } else {
        dst_out->d_valid_bits = nullptr;
        dst_out->has_nulls = 0u;
    }
    return TENZZA_STRING_OK;
}

} // namespace tenzza::string::ext
