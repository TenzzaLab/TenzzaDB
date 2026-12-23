// SPDX-License-Identifier: Apache-2.0
// Zero-intermediate fused boolean predicate evaluators over raw/decompressed string spans:
// - Case-folded literal CONTAINS / PREFIX / SUFFIX (exact UTF-8 BMP, treats %/_ literally)
// - [L|R]TRIM(s [, chars]) = / <> const
// - LEFT/RIGHT/SUBSTR(s, ...) = / <> const
// - SPLIT_PART(s, delim, idx) = / <> const
// - REPLACE(s, from, to) {EQ, CONTAINS, PREFIX, SUFFIX, LIKE} const (streaming O(1) stack!)
// Included by engine/string/string_dict_ops.hpp inside namespace tenzza::string::ext.
// Portable NVIDIA CUDA + AMD ROCm HIP (wave32/wave64 safe).
#pragma once

namespace tenzza::string::ext {

template <bool ToUpper>
__device__ __forceinline__ bool EvalCaseFoldLiteralSpanDev(const uint8_t *s, uint32_t slen,
                                                           const uint8_t *lit, uint32_t llen,
                                                           uint8_t mode, bool &unsup_out) {
    // mode: 1 = CONTAINS, 2 = PREFIX, 3 = SUFFIX
    unsup_out = false;
    if (llen == 0u) {
        uint32_t chk = 0u;
        if (!ValidateAndCountUtf8CpsDev(s, slen, chk)) {
            unsup_out = true;
            return false;
        }
        return true;
    }
    // Check if literal is pure ASCII for ultra-fast byte-stepped scanning.
    bool lit_ascii = true;
    for (uint32_t i = 0u; i < llen; ++i) {
        if (lit[i] >= 0x80u) {
            lit_ascii = false;
            break;
        }
    }

    auto fold_cp = [&](const uint8_t *p, uint32_t rem, uint32_t &step, uint32_t &fcp) -> bool {
        if (p[0] < 0x80u) {
            step = 1u;
            const uint32_t c = static_cast<uint32_t>(p[0]);
            if constexpr (ToUpper) {
                fcp = (c >= 'a' && c <= 'z') ? (c - 32u) : c;
            } else {
                fcp = (c >= 'A' && c <= 'Z') ? (c + 32u) : c;
            }
            return true;
        }
        uint32_t cp = 0u;
        step = tenzza::string::utf8_case::DecodeUtf8CodepointForward(p, rem, cp);
        if (step == 0u) {
            unsup_out = true;
            return false;
        }
        fcp = tenzza::string::utf8_case::LookupUnicodeCase<ToUpper>(cp);
        return true;
    };

    if (mode == 2u) {
        // PREFIX
        uint32_t si = 0u;
        uint32_t pi = 0u;
        while (pi < llen) {
            if (si >= slen) return false;
            uint32_t s_step = 0u, fcp = 0u;
            if (!fold_cp(s + si, slen - si, s_step, fcp)) return false;
            uint32_t p_step = 0u, pcp = 0u;
            if (lit[pi] < 0x80u) {
                pcp = static_cast<uint32_t>(lit[pi]);
                p_step = 1u;
            } else {
                p_step = tenzza::string::utf8_case::DecodeUtf8CodepointForward(lit + pi, llen - pi, pcp);
                if (p_step == 0u) {
                    unsup_out = true;
                    return false;
                }
            }
            if (fcp != pcp) return false;
            si += s_step;
            pi += p_step;
        }
        uint32_t chk = 0u;
        if (!ValidateAndCountUtf8CpsDev(s + si, slen - si, chk)) {
            unsup_out = true;
            return false;
        }
        return true;
    }

    if (mode == 1u && lit_ascii) {
        // Fast ASCII-needle CONTAINS over arbitrary UTF-8 string (case-folding each ASCII byte,
        // skipping multi-byte UTF-8 codepoints only when their folded cp != lit[0] — note
        // LookupUnicodeCase maps non-ASCII to ASCII only for U+017F (ſ->S) / U+212A (K->k)).
        const uint8_t l0 = lit[0];
        uint32_t si = 0u;
        bool found = false;
        while (si < slen) {
            uint32_t s_step = 0u, fcp = 0u;
            if (!fold_cp(s + si, slen - si, s_step, fcp)) return false;
            if (!found && fcp == static_cast<uint32_t>(l0)) {
                uint32_t sj = si + s_step;
                uint32_t pj = 1u;
                bool ok = true;
                while (pj < llen) {
                    if (sj >= slen) {
                        ok = false;
                        break;
                    }
                    uint32_t j_step = 0u, jcp = 0u;
                    if (!fold_cp(s + sj, slen - sj, j_step, jcp)) return false;
                    if (jcp != static_cast<uint32_t>(lit[pj])) {
                        ok = false;
                        break;
                    }
                    sj += j_step;
                    ++pj;
                }
                if (ok) {
                    found = true;
                    uint32_t chk = 0u;
                    if (!ValidateAndCountUtf8CpsDev(s + sj, slen - sj, chk)) {
                        unsup_out = true;
                        return false;
                    }
                    return true;
                }
            }
            si += s_step;
        }
        return false;
    }

    // General UTF-8 CONTAINS (mode == 1) or SUFFIX (mode == 3)
    uint32_t lit0 = 0u, lit0_step = 0u;
    if (lit[0] < 0x80u) {
        lit0 = static_cast<uint32_t>(lit[0]);
        lit0_step = 1u;
    } else {
        lit0_step = tenzza::string::utf8_case::DecodeUtf8CodepointForward(lit, llen, lit0);
        if (lit0_step == 0u) {
            unsup_out = true;
            return false;
        }
    }
    uint32_t si = 0u;
    while (si < slen) {
        uint32_t s_step = 0u, fcp = 0u;
        if (!fold_cp(s + si, slen - si, s_step, fcp)) return false;
        if (fcp == lit0) {
            uint32_t sj = si + s_step;
            uint32_t pj = lit0_step;
            bool ok = true;
            while (pj < llen) {
                if (sj >= slen) {
                    ok = false;
                    break;
                }
                uint32_t j_step = 0u, jcp = 0u;
                if (!fold_cp(s + sj, slen - sj, j_step, jcp)) return false;
                uint32_t p_step = 0u, pcp = 0u;
                if (lit[pj] < 0x80u) {
                    pcp = static_cast<uint32_t>(lit[pj]);
                    p_step = 1u;
                } else {
                    p_step = tenzza::string::utf8_case::DecodeUtf8CodepointForward(lit + pj, llen - pj, pcp);
                    if (p_step == 0u) {
                        unsup_out = true;
                        return false;
                    }
                }
                if (jcp != pcp) {
                    ok = false;
                    break;
                }
                sj += j_step;
                pj += p_step;
            }
            if (ok) {
                if (mode == 1u) {
                    uint32_t chk = 0u;
                    if (!ValidateAndCountUtf8CpsDev(s + sj, slen - sj, chk)) {
                        unsup_out = true;
                        return false;
                    }
                    return true;
                }
                if (mode == 3u && sj == slen) {
                    return true;
                }
            }
        }
        si += s_step;
    }
    return false;
}

__device__ __forceinline__ bool EvalPlainLikeSpanDev(const uint8_t *s, uint32_t slen,
                                                     const uint8_t *pat, uint32_t plen) {
    uint32_t si = 0u;
    uint32_t pi = 0u;
    uint32_t star_pi = 0xFFFFFFFFu;
    uint32_t star_si = 0u;
    while (si < slen) {
        if (pi < plen && pat[pi] == static_cast<uint8_t>('%')) {
            while (pi < plen && pat[pi] == static_cast<uint8_t>('%')) ++pi;
            if (pi >= plen) return true;
            star_pi = pi;
            star_si = si;
            continue;
        }
        uint32_t s_step = 1u;
        if (s[si] >= 0x80u) {
            uint32_t cp = 0u;
            const uint32_t st = tenzza::string::utf8_case::DecodeUtf8CodepointForward(s + si, slen - si, cp);
            s_step = (st > 0u) ? st : 1u;
        }
        if (pi < plen && pat[pi] == static_cast<uint8_t>('_')) {
            si += s_step;
            ++pi;
        } else if (pi < plen && pat[pi] == s[si]) {
            ++si;
            ++pi;
        } else if (star_pi != 0xFFFFFFFFu) {
            uint32_t adv = 1u;
            if (s[star_si] >= 0x80u) {
                uint32_t cp = 0u;
                const uint32_t st = tenzza::string::utf8_case::DecodeUtf8CodepointForward(
                    s + star_si, slen - star_si, cp);
                adv = (st > 0u) ? st : 1u;
            }
            star_si += adv;
            si = star_si;
            pi = star_pi;
        } else {
            return false;
        }
    }
    while (pi < plen && pat[pi] == static_cast<uint8_t>('%')) ++pi;
    return pi == plen;
}

// Streaming evaluator for REPLACE(s, from, to) {EQ=0, CONTAINS=1, PREFIX=2, SUFFIX=3, LIKE=4} pat.
// Uses O(1) stack for EQ, PREFIX, and short-needle (<= 64 B) CONTAINS/SUFFIX on unbounded inputs.
__device__ __forceinline__ bool EvalReplaceMatchSpanDev(const uint8_t *p, uint32_t len,
                                                        const uint8_t *from, uint32_t from_len,
                                                        const uint8_t *to, uint32_t to_len,
                                                        const uint8_t *pat, uint32_t pat_len,
                                                        uint8_t mode, bool &unsup_out) {
    unsup_out = false;
    auto eval_direct = [&](const uint8_t *s, uint32_t sl) -> bool {
        if (mode == 0u) return sl == pat_len && (pat_len == 0u || BytesEqDev(s, pat, pat_len));
        if (mode == 2u) return sl >= pat_len && (pat_len == 0u || BytesEqDev(s, pat, pat_len));
        if (mode == 3u) return sl >= pat_len && (pat_len == 0u || BytesEqDev(s + (sl - pat_len), pat, pat_len));
        if (mode == 1u) {
            if (pat_len == 0u) return true;
            if (sl < pat_len) return false;
            const uint8_t p0 = pat[0];
            for (uint32_t i = 0u; i + pat_len <= sl; ++i) {
                if (s[i] == p0 && (pat_len == 1u || BytesEqDev(s + i, pat, pat_len))) return true;
            }
            return false;
        }
        return EvalPlainLikeSpanDev(s, sl, pat, pat_len);
    };

    if (from_len == 0u || len < from_len) {
        return eval_direct(p, len);
    }

    const uint8_t f0 = from[0];
    if (mode == 0u || mode == 2u) {
        // Streaming EQ (0) or PREFIX (2): zero stack buffer, stops immediately on mismatch or pat_len.
        uint32_t pos = 0u;
        uint32_t out_i = 0u;
        while (pos < len) {
            const bool is_rep = (pos + from_len <= len && p[pos] == f0 &&
                                 (from_len == 1u || BytesEqDev(p + pos, from, from_len)));
            if (is_rep) {
                for (uint32_t k = 0u; k < to_len; ++k) {
                    if (out_i >= pat_len) return (mode == 2u);
                    if (to[k] != pat[out_i]) return false;
                    ++out_i;
                }
                pos += from_len;
            } else {
                if (out_i >= pat_len) return (mode == 2u);
                if (p[pos] != pat[out_i]) return false;
                ++out_i;
                ++pos;
            }
            if (mode == 2u && out_i == pat_len) return true;
        }
        return out_i == pat_len;
    }

    if ((mode == 1u || mode == 3u) && pat_len <= 64u) {
        if (pat_len == 0u) return true;
        uint8_t win[64];
        uint32_t wpos = 0u;
        uint32_t wcnt = 0u;
        auto push_byte = [&](uint8_t b) -> bool {
            win[wpos] = b;
            wpos = (wpos + 1u == pat_len) ? 0u : (wpos + 1u);
            if (wcnt < pat_len) ++wcnt;
            if (mode == 1u && wcnt == pat_len) {
                uint32_t idx = wpos;
                bool eq = true;
                for (uint32_t j = 0u; j < pat_len; ++j) {
                    if (win[idx] != pat[j]) {
                        eq = false;
                        break;
                    }
                    idx = (idx + 1u == pat_len) ? 0u : (idx + 1u);
                }
                if (eq) return true;
            }
            return false;
        };
        uint32_t pos = 0u;
        while (pos < len) {
            if (pos + from_len <= len && p[pos] == f0 &&
                (from_len == 1u || BytesEqDev(p + pos, from, from_len))) {
                for (uint32_t k = 0u; k < to_len; ++k) {
                    if (push_byte(to[k])) return true;
                }
                pos += from_len;
            } else {
                if (push_byte(p[pos])) return true;
                ++pos;
            }
        }
        if (mode == 1u) return false;
        if (wcnt < pat_len) return false;
        uint32_t idx = wpos;
        for (uint32_t j = 0u; j < pat_len; ++j) {
            if (win[idx] != pat[j]) return false;
            idx = (idx + 1u == pat_len) ? 0u : (idx + 1u);
        }
        return true;
    }

    // General fallback for LIKE or >64B CONTAINS/SUFFIX: materialize into bounded buffer.
    uint8_t rbuf[kFsstStackBufBytes];
    uint32_t pos = 0u;
    uint32_t rlen = 0u;
    while (pos < len) {
        if (pos + from_len <= len && p[pos] == f0 &&
            (from_len == 1u || BytesEqDev(p + pos, from, from_len))) {
            if (rlen + to_len > kFsstStackBufBytes) {
                unsup_out = true;
                return false;
            }
            for (uint32_t k = 0u; k < to_len; ++k) rbuf[rlen++] = to[k];
            pos += from_len;
        } else {
            if (rlen >= kFsstStackBufBytes) {
                unsup_out = true;
                return false;
            }
            rbuf[rlen++] = p[pos++];
        }
    }
    return eval_direct(rbuf, rlen);
}

__device__ __forceinline__ bool EvalFusedChainBoolExtendedDev(const FusedChainDevParams &pr,
                                                              const uint8_t *p, uint32_t len,
                                                              bool &unsup_out) {
    bool hit = false;
    switch (pr.chain_kind) {
    case TENZZA_STR_CHAIN_TRIM_EQ: {
        uint32_t ro = 0u, rl = 0u;
        const bool tl = (pr.trim_side_flags & 1u) != 0u;
        const bool tr = (pr.trim_side_flags & 2u) != 0u;
        const uint8_t *cmp_ptr = pr.d_arg0;
        uint32_t cmp_len = pr.arg0_len;
        if (pr.slice_mode == 1u) {
            tenzza::string::utf8_case::ComputeTrimCharsSpan(p, len, pr.trim_spec, tl, tr, ro, rl);
            cmp_ptr = pr.d_arg1;
            cmp_len = pr.arg1_len;
        } else {
            tenzza::string::utf8_case::ComputeTrimWsSpan(p, len, tl, tr, ro, rl);
        }
        hit = (rl == cmp_len) && (cmp_len == 0u || BytesEqDev(p + ro, cmp_ptr, cmp_len));
        break;
    }
    case TENZZA_STR_CHAIN_SLICE_EQ: {
        uint32_t ro = 0u, rl = 0u;
        if (pr.slice_mode == 1u) {
            tenzza::string::utf8_case::ComputeLeftRightSpanUtf8(p, len, pr.slice_len, false, ro, rl);
        } else if (pr.slice_mode == 2u) {
            tenzza::string::utf8_case::ComputeLeftRightSpanUtf8(p, len, pr.slice_len, true, ro, rl);
        } else {
            ComputeSubstrSliceUtf8Dev(p, len, pr.start_pos, pr.slice_len, ro, rl);
        }
        hit = (rl == pr.arg0_len) && (pr.arg0_len == 0u || BytesEqDev(p + ro, pr.d_arg0, pr.arg0_len));
        break;
    }
    case TENZZA_STR_CHAIN_SPLIT_PART_EQ: {
        uint32_t ro = 0u, rl = 0u;
        ComputeSplitPartSpanDev(p, len, pr.d_arg0, pr.arg0_len, pr.start_pos, ro, rl);
        hit = (rl == pr.arg1_len) && (pr.arg1_len == 0u || BytesEqDev(p + ro, pr.d_arg1, pr.arg1_len));
        break;
    }
    case TENZZA_STR_CHAIN_REPLACE_MATCH: {
        const uint32_t from_len =
            (pr.start_pos >= 0LL && static_cast<uint64_t>(pr.start_pos) <= pr.arg0_len)
                ? static_cast<uint32_t>(pr.start_pos)
                : 0u;
        const uint32_t to_len = pr.arg0_len - from_len;
        const uint8_t *from_ptr = pr.d_arg0;
        const uint8_t *to_ptr = (to_len > 0u) ? (pr.d_arg0 + from_len) : nullptr;
        hit = EvalReplaceMatchSpanDev(p, len, from_ptr, from_len, to_ptr, to_len, pr.d_arg1,
                                      pr.arg1_len, pr.slice_mode, unsup_out);
        break;
    }
    default:
        unsup_out = true;
        return false;
    }
    return pr.negated ? !hit : hit;
}

} // namespace tenzza::string::ext
