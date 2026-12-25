// SPDX-License-Identifier: Apache-2.0
// Pure backend-agnostic Regex NFA IR types, instruction opcodes, SWAR literal prefilter
// dominator extractor, character-class helpers, rewrite parser, and host NFA compiler.
// Portable across pure C++20/C++23 host, NVIDIA CUDA, AMD ROCm HIP, and Apple Metal host code
// (zero CUDA/HIP/Metal runtime headers).
#pragma once

#include "tenzza_string_api.h"
#include "common/port/gpu_qualifiers.hpp"
#include "common/text_and_format/unicode_case_strip_lut.hpp"

#include <cstdint>
#include <cstring>

namespace tenzza::common::text::nfa {

inline constexpr uint32_t kNfaMaxInsts = 256u;
inline constexpr uint32_t kSwarMaxLitLen = 32u;
inline constexpr uint32_t kNfaMaxClasses = 32u;
inline constexpr uint32_t kNfaMaxGroups = 9u;
inline constexpr uint32_t kNfaMaxSlots = 20u;
inline constexpr uint32_t kNfaMaxRepeatBound = 64u;
inline constexpr uint32_t kNfaMaxParenDepth = 32u;
inline constexpr uint32_t kNfaMaxRewritePieces = 64u;
inline constexpr uint32_t kNfaMaxRewriteLitBytes = 512u;
inline constexpr uint32_t kNfaNoLastEnd = 0xFFFFFFFFu;

enum NfaOp : uint8_t {
    kNfaOpMatch = 0u,
    kNfaOpByte = 1u,             // exact single ASCII/raw byte: arg = byte (0..255)
    kNfaOpByteIcase = 2u,        // ASCII case-insensitive byte: arg = lowercase byte
    kNfaOpUtf8Lit = 3u,          // exact non-ASCII Unicode codepoint: arg = cp
    kNfaOpUtf8LitIcase = 4u,     // Unicode case-insensitive codepoint: arg = lower(cp)
    kNfaOpAnyNoNl = 5u,          // '.' without 's': any UTF-8 codepoint != '\n'
    kNfaOpAnyNl = 6u,            // '.' with 's': any UTF-8 codepoint
    kNfaOpClass = 7u,            // char class index in classes[]: arg = class_idx
    kNfaOpJmp = 8u,              // unconditional epsilon jump to out0
    kNfaOpSplit = 9u,            // epsilon split: higher priority out0, lower priority out1
    kNfaOpSave = 10u,            // epsilon capture save: slot = compact slot (0..19), then out0
    kNfaOpAnchorTextStart = 11u, // \A or non-multiline ^ (pos == 0)
    kNfaOpAnchorTextEnd = 12u,   // \z or non-multiline $ (pos == len)
    kNfaOpAnchorLineStart = 13u, // multiline ^ (pos == 0 || text[pos - 1] == '\n')
    kNfaOpAnchorLineEnd = 14u,   // multiline $ (pos == len || text[pos] == '\n')
    kNfaOpWordBoundary = 15u,    // \b: is_word(pos - 1) != is_word(pos)
    kNfaOpNotWordBoundary = 16u, // \B: is_word(pos - 1) == is_word(pos)
};

struct NfaInst {
    uint8_t op;
    uint8_t slot;
    uint16_t out0;
    uint16_t out1;
    uint16_t _pad;
    uint32_t arg;
};
static_assert(sizeof(NfaInst) == 12u, "NfaInst layout check");

enum SwarPrefilterKind : uint8_t {
    kSwarPrefilterNone = 0u,
    kSwarPrefilterSubstring = 1u, // mandatory literal anywhere in haystack
    kSwarPrefilterPrefix = 2u,    // mandatory literal anchored at byte offset 0
};

struct SwarPrefilterDesc {
    uint8_t kind;
    uint8_t len;            // 0 if disabled; 1..kSwarMaxLitLen when active
    uint8_t is_match_start; // 1 iff every match starts with bytes[0..len-1]
    uint8_t _pad;
    uint8_t bytes[kSwarMaxLitLen];
};

struct NfaCharClass {
    uint64_t lo; // ASCII 0..63
    uint64_t hi; // ASCII 64..127
    uint8_t match_non_ascii;
    uint8_t _pad[7];
};
static_assert(sizeof(NfaCharClass) == 24u, "NfaCharClass layout check");

struct NfaProgramDev {
    uint32_t num_insts;
    uint32_t num_classes;
    uint32_t start_pc;
    uint32_t match_pc;
    uint32_t num_groups;
    uint8_t full_match;
    uint8_t anchored_start; // 1 iff pattern starts deterministically with \A / non-m ^
    uint8_t extract_slot_pair;
    uint8_t _pad;
    SwarPrefilterDesc prefilter;
    NfaInst insts[kNfaMaxInsts];
    NfaCharClass classes[kNfaMaxClasses];
};

struct NfaRewritePiece {
    uint8_t is_group;  // 0 = literal span in lit_buf; 1 = capture slot_pair (0..9)
    uint8_t slot_pair; // compact pair index -> cap[2*p], cap[2*p+1]
    uint16_t lit_off;
    uint16_t lit_len;
    uint16_t lit_cp_len;
};

struct NfaRewriteDev {
    uint32_t num_pieces;
    uint32_t num_cap_pairs; // always includes group 0 at pair 0
    uint8_t global_replace;
    uint8_t has_group_ref;
    uint8_t _pad[2];
    uint32_t lit_total_bytes;
    uint32_t lit_total_cps;
    NfaRewritePiece pieces[kNfaMaxRewritePieces];
    uint8_t lit_buf[kNfaMaxRewriteLitBytes];
};

struct NfaParsedOptions {
    bool icase = false;
    bool dotall = false;
    bool multiline = false;
    bool global_replace = false;
    bool ignore_ws = false;
    bool literal_mode = false;
};

// ============================================================================
// Portable SWAR Literal Prefilter & UTF-8 / Char-Class Helpers
// ============================================================================

TENZZA_HD TENZZA_FORCEINLINE uint32_t SwarCtz64(uint64_t x) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return static_cast<uint32_t>(__ffsll(static_cast<long long>(x)) - 1);
#elif defined(__GNUC__) || defined(__clang__)
    return static_cast<uint32_t>(__builtin_ctzll(x));
#else
    uint32_t n = 0u;
    while ((x & 1ULL) == 0ULL && n < 64u) {
        x >>= 1u;
        ++n;
    }
    return n;
#endif
}

TENZZA_HD TENZZA_FORCEINLINE bool SwarBytesEqual(const uint8_t *a, const uint8_t *b, uint32_t len) {
    uint32_t i = 0u;
    for (; i + 8u <= len; i += 8u) {
        uint64_t wa = 0ULL;
        uint64_t wb = 0ULL;
        std::memcpy(&wa, a + i, 8u);
        std::memcpy(&wb, b + i, 8u);
        if (wa != wb) return false;
    }
    for (; i + 4u <= len; i += 4u) {
        uint32_t wa = 0u;
        uint32_t wb = 0u;
        std::memcpy(&wa, a + i, 4u);
        std::memcpy(&wb, b + i, 4u);
        if (wa != wb) return false;
    }
    for (; i < len; ++i) {
        if (a[i] != b[i]) return false;
    }
    return true;
}

TENZZA_HD TENZZA_FORCEINLINE uint32_t SwarFindSubstr(const uint8_t *hay, uint32_t hlen,
                                                     uint32_t start_pos, const uint8_t *needle,
                                                     uint32_t nlen) {
    if (nlen == 0u) return start_pos;
    if (nlen > hlen || start_pos > hlen - nlen) return hlen + 1u;
    const uint8_t b0 = needle[0];
    const uint8_t bL = needle[nlen - 1u];
    const uint64_t mask0 = static_cast<uint64_t>(b0) * 0x0101010101010101ULL;
    const uint64_t maskL = static_cast<uint64_t>(bL) * 0x0101010101010101ULL;
    const uint32_t last_off = nlen - 1u;
    const uint32_t max_start = hlen - nlen;

    uint32_t pos = start_pos;
    while (pos + 7u <= max_start) {
        uint64_t w0 = 0ULL;
        std::memcpy(&w0, hay + pos, 8u);
        const uint64_t x0 = w0 ^ mask0;
        uint64_t hits = (x0 - 0x0101010101010101ULL) & ~x0 & 0x8080808080808080ULL;
        if (hits != 0ULL && nlen > 1u) {
            uint64_t wL = 0ULL;
            std::memcpy(&wL, hay + pos + last_off, 8u);
            const uint64_t xL = wL ^ maskL;
            const uint64_t hitL = (xL - 0x0101010101010101ULL) & ~xL & 0x8080808080808080ULL;
            hits &= hitL;
        }
        while (hits != 0ULL) {
            const uint32_t byte_off = SwarCtz64(hits) >> 3u;
            const uint32_t cand = pos + byte_off;
            if (nlen <= 2u || SwarBytesEqual(hay + cand + 1u, needle + 1u, nlen - 2u)) {
                return cand;
            }
            hits &= (hits - 1ULL);
        }
        pos += 8u;
    }
    while (pos <= max_start) {
        if (hay[pos] == b0 && hay[pos + last_off] == bL) {
            if (nlen <= 2u || SwarBytesEqual(hay + pos + 1u, needle + 1u, nlen - 2u)) {
                return pos;
            }
        }
        ++pos;
    }
    return hlen + 1u;
}

TENZZA_HD TENZZA_FORCEINLINE bool SwarPrefilterMayMatch(const SwarPrefilterDesc &pf,
                                                        const uint8_t *text, uint32_t len,
                                                        uint32_t start_pos = 0u) {
    if (pf.kind == kSwarPrefilterNone || pf.len == 0u) return true;
    const uint32_t nlen = static_cast<uint32_t>(pf.len);
    if (pf.kind == kSwarPrefilterPrefix) {
        if (start_pos != 0u || len < nlen) return false;
        return SwarBytesEqual(text, pf.bytes, nlen);
    }
    return SwarFindSubstr(text, len, start_pos, pf.bytes, nlen) <= len;
}

TENZZA_HD TENZZA_FORCEINLINE uint32_t SwarFindFirstMatchStart(const SwarPrefilterDesc &pf,
                                                              const uint8_t *text, uint32_t len,
                                                              uint32_t start_pos) {
    if (pf.kind == kSwarPrefilterNone || pf.len == 0u || pf.is_match_start == 0u) {
        return start_pos;
    }
    const uint32_t nlen = static_cast<uint32_t>(pf.len);
    if (pf.kind == kSwarPrefilterPrefix) {
        if (start_pos != 0u || len < nlen) return len + 1u;
        return SwarBytesEqual(text, pf.bytes, nlen) ? 0u : (len + 1u);
    }
    return SwarFindSubstr(text, len, start_pos, pf.bytes, nlen);
}

inline bool NfaIsSingleOutEpsilon(uint8_t op) {
    return op == kNfaOpJmp || op == kNfaOpSave || op == kNfaOpAnchorTextStart ||
           op == kNfaOpAnchorTextEnd || op == kNfaOpAnchorLineStart || op == kNfaOpAnchorLineEnd ||
           op == kNfaOpWordBoundary || op == kNfaOpNotWordBoundary;
}

inline bool NfaCanReachMatchWithout(const NfaInst *insts, uint32_t num_insts, uint32_t start_pc,
                                    uint32_t forbid_pc) {
    if (start_pc >= num_insts || start_pc == forbid_pc) return false;
    uint64_t vis[4]{};
    uint16_t stk[kNfaMaxInsts];
    uint32_t sp = 0u;
    vis[start_pc >> 6u] |= (1ULL << (start_pc & 63u));
    stk[sp++] = static_cast<uint16_t>(start_pc);
    while (sp > 0u) {
        const uint32_t u = static_cast<uint32_t>(stk[--sp]);
        const NfaInst &ins = insts[u];
        if (ins.op == kNfaOpMatch) return true;
        const uint32_t n_edges = (ins.op == kNfaOpSplit) ? 2u : 1u;
        const uint16_t targets[2] = {ins.out0, ins.out1};
        for (uint32_t e = 0u; e < n_edges; ++e) {
            const uint32_t v = static_cast<uint32_t>(targets[e]);
            if (v >= num_insts || v == forbid_pc) continue;
            const uint64_t bit = 1ULL << (v & 63u);
            if ((vis[v >> 6u] & bit) == 0ULL) {
                vis[v >> 6u] |= bit;
                if (sp < kNfaMaxInsts) stk[sp++] = static_cast<uint16_t>(v);
            }
        }
    }
    return false;
}

inline void ExtractSwarPrefilterFromNfa(const NfaInst *insts, uint32_t num_insts, uint32_t start_pc,
                                        bool full_match, SwarPrefilterDesc &out) {
    std::memset(&out, 0, sizeof(out));
    if (!insts || num_insts == 0u || num_insts > kNfaMaxInsts || start_pc >= num_insts) return;

    uint32_t cur = start_pc;
    bool anchored_text_start = full_match;
    uint64_t entry_vis[4]{};
    while (cur < num_insts) {
        const uint64_t bit = 1ULL << (cur & 63u);
        if ((entry_vis[cur >> 6u] & bit) != 0ULL) break;
        entry_vis[cur >> 6u] |= bit;
        const NfaInst &ins = insts[cur];
        if (ins.op == kNfaOpAnchorTextStart) {
            anchored_text_start = true;
            cur = ins.out0;
        } else if (NfaIsSingleOutEpsilon(ins.op)) {
            cur = ins.out0;
        } else {
            break;
        }
    }

    auto collect_chain = [&](uint32_t first_pc, uint8_t *buf) -> uint32_t {
        uint32_t len = 0u;
        uint32_t pc = first_pc;
        uint64_t vis[4]{};
        while (pc < num_insts && len < kSwarMaxLitLen) {
            const uint64_t bit = 1ULL << (pc & 63u);
            if ((vis[pc >> 6u] & bit) != 0ULL) break;
            vis[pc >> 6u] |= bit;
            const NfaInst &ins = insts[pc];
            if (ins.op == kNfaOpByte) {
                buf[len++] = static_cast<uint8_t>(ins.arg & 0xFFu);
                pc = ins.out0;
            } else if (NfaIsSingleOutEpsilon(ins.op)) {
                pc = ins.out0;
            } else {
                break;
            }
        }
        return len;
    };

    const uint32_t start_lit_pc = cur;
    uint8_t prefix_buf[kSwarMaxLitLen]{};
    uint32_t prefix_len = 0u;
    if (start_lit_pc < num_insts && insts[start_lit_pc].op == kNfaOpByte) {
        prefix_len = collect_chain(start_lit_pc, prefix_buf);
    }

    if (anchored_text_start && prefix_len >= 1u) {
        out.kind = kSwarPrefilterPrefix;
        out.len = static_cast<uint8_t>(prefix_len);
        out.is_match_start = 1u;
        std::memcpy(out.bytes, prefix_buf, prefix_len);
        return;
    }

    uint8_t best_buf[kSwarMaxLitLen]{};
    uint32_t best_len = 0u;
    uint8_t best_is_start = 0u;
    if (prefix_len >= 1u) {
        best_len = prefix_len;
        best_is_start = 1u;
        std::memcpy(best_buf, prefix_buf, prefix_len);
    }

    for (uint32_t u = 0u; u < num_insts; ++u) {
        if (insts[u].op != kNfaOpByte) continue;
        if (NfaCanReachMatchWithout(insts, num_insts, start_pc, u)) continue;
        uint8_t cand_buf[kSwarMaxLitLen]{};
        const uint32_t cand_len = collect_chain(u, cand_buf);
        const uint8_t cand_is_start = (u == start_lit_pc) ? 1u : 0u;
        if (cand_len > best_len || (cand_len == best_len && cand_is_start > best_is_start)) {
            best_len = cand_len;
            best_is_start = cand_is_start;
            std::memcpy(best_buf, cand_buf, cand_len);
        }
    }

    if (best_len >= 1u) {
        out.kind = kSwarPrefilterSubstring;
        out.len = static_cast<uint8_t>(best_len);
        out.is_match_start = best_is_start;
        std::memcpy(out.bytes, best_buf, best_len);
    }
}

TENZZA_HD TENZZA_FORCEINLINE uint8_t NfaAsciiLower(uint8_t c) {
    return (c >= static_cast<uint8_t>('A') && c <= static_cast<uint8_t>('Z'))
               ? static_cast<uint8_t>(c | 0x20u)
               : c;
}

TENZZA_HD TENZZA_FORCEINLINE bool NfaIsWordByte(uint8_t c) {
    return (c >= static_cast<uint8_t>('0') && c <= static_cast<uint8_t>('9')) ||
           (c >= static_cast<uint8_t>('A') && c <= static_cast<uint8_t>('Z')) ||
           (c >= static_cast<uint8_t>('a') && c <= static_cast<uint8_t>('z')) ||
           (c == static_cast<uint8_t>('_'));
}

TENZZA_HD TENZZA_FORCEINLINE void NfaDecodeUtf8Next(const uint8_t *text, uint32_t len, uint32_t pos,
                                                    uint32_t &cp_out, uint32_t &step_out) {
    const uint8_t b0 = text[pos];
    if (b0 < 0x80u) {
        cp_out = static_cast<uint32_t>(b0);
        step_out = 1u;
        return;
    }
    if (b0 >= 0xC2u && b0 <= 0xDFu && pos + 1u < len && (text[pos + 1u] & 0xC0u) == 0x80u) {
        cp_out = (static_cast<uint32_t>(b0 & 0x1Fu) << 6u) |
                 static_cast<uint32_t>(text[pos + 1u] & 0x3Fu);
        step_out = 2u;
        return;
    }
    if (b0 >= 0xE0u && b0 <= 0xEFu && pos + 2u < len) {
        const uint8_t b1 = text[pos + 1u];
        const uint8_t b2 = text[pos + 2u];
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u &&
            !(b0 == 0xE0u && b1 < 0xA0u) && !(b0 == 0xEDu && b1 >= 0xA0u)) {
            cp_out = (static_cast<uint32_t>(b0 & 0x0Fu) << 12u) |
                     (static_cast<uint32_t>(b1 & 0x3Fu) << 6u) | static_cast<uint32_t>(b2 & 0x3Fu);
            step_out = 3u;
            return;
        }
    }
    if (b0 >= 0xF0u && b0 <= 0xF4u && pos + 3u < len) {
        const uint8_t b1 = text[pos + 1u];
        const uint8_t b2 = text[pos + 2u];
        const uint8_t b3 = text[pos + 3u];
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u &&
            !(b0 == 0xF0u && b1 < 0x90u) && !(b0 == 0xF4u && b1 >= 0x90u)) {
            cp_out = (static_cast<uint32_t>(b0 & 0x07u) << 18u) |
                     (static_cast<uint32_t>(b1 & 0x3Fu) << 12u) |
                     (static_cast<uint32_t>(b2 & 0x3Fu) << 6u) | static_cast<uint32_t>(b3 & 0x3Fu);
            step_out = 4u;
            return;
        }
    }
    cp_out = static_cast<uint32_t>(b0);
    step_out = 1u;
}

TENZZA_HD TENZZA_FORCEINLINE uint32_t NfaCountUtf8Cps(const uint8_t *p, uint32_t len) {
    uint32_t cnt = 0u;
    for (uint32_t i = 0u; i < len; ++i) {
        if ((p[i] & 0xC0u) != 0x80u) ++cnt;
    }
    return cnt;
}

TENZZA_HD TENZZA_FORCEINLINE bool NfaCheckZeroWidth(uint8_t op, const uint8_t *text, uint32_t len,
                                                    uint32_t pos) {
    switch (op) {
    case kNfaOpAnchorTextStart: return pos == 0u;
    case kNfaOpAnchorTextEnd: return pos == len;
    case kNfaOpAnchorLineStart: return (pos == 0u) || (text[pos - 1u] == static_cast<uint8_t>('\n'));
    case kNfaOpAnchorLineEnd: return (pos == len) || (text[pos] == static_cast<uint8_t>('\n'));
    case kNfaOpWordBoundary: {
        const bool pw = (pos > 0u) && NfaIsWordByte(text[pos - 1u]);
        const bool cw = (pos < len) && NfaIsWordByte(text[pos]);
        return pw != cw;
    }
    case kNfaOpNotWordBoundary: {
        const bool pw = (pos > 0u) && NfaIsWordByte(text[pos - 1u]);
        const bool cw = (pos < len) && NfaIsWordByte(text[pos]);
        return pw == cw;
    }
    default:
        return false;
    }
}

TENZZA_HD TENZZA_FORCEINLINE bool NfaInstMatchesCp(const NfaProgramDev &prog, const NfaInst &ins,
                                                   uint32_t cp) {
    switch (ins.op) {
    case kNfaOpByte:
        return cp == ins.arg;
    case kNfaOpByteIcase:
        return (cp < 0x80u) &&
               (NfaAsciiLower(static_cast<uint8_t>(cp)) == static_cast<uint8_t>(ins.arg));
    case kNfaOpUtf8Lit:
        return cp == ins.arg;
    case kNfaOpUtf8LitIcase:
        return (cp == ins.arg) ||
               (tenzza::common::text::utf8_case::LookupUnicodeCase<false>(cp) == ins.arg);
    case kNfaOpAnyNoNl:
        return cp != static_cast<uint32_t>('\n');
    case kNfaOpAnyNl:
        return true;
    case kNfaOpClass: {
        const NfaCharClass &cc = prog.classes[ins.arg];
        if (cp < 64u) return ((cc.lo >> cp) & 1ULL) != 0ULL;
        if (cp < 128u) return ((cc.hi >> (cp - 64u)) & 1ULL) != 0ULL;
        return cc.match_non_ascii != 0u;
    }
    default:
        return false;
    }
}

// ============================================================================
// Host Options Parser, Rewrite Parser, Char-Class Helpers & NFA Compiler
// ============================================================================

inline bool ParseNfaOptionsHost(const TenzzaRegexNfaSpec &spec, NfaParsedOptions &out) {
    out = NfaParsedOptions{};
    out.icase = (spec.case_insensitive != 0u);
    out.dotall = (spec.dot_matches_nl != 0u);
    out.multiline = (spec.multiline != 0u);
    out.global_replace = (spec.global_replace != 0u);
    if (spec.options_len > 0u && !spec.h_options_or_null) return false;
    for (uint32_t i = 0u; i < spec.options_len; ++i) {
        const char ch = spec.h_options_or_null[i];
        switch (ch) {
        case 'i': out.icase = true; break;
        case 'c': out.icase = false; break;
        case 's': out.dotall = true; break;
        case 'm':
        case 'n':
        case 'p':
            out.dotall = false;
            break;
        case 'g':
            if (spec.op_mode != TENZZA_REGEX_NFA_REPLACE) return false;
            out.global_replace = true;
            break;
        case 'l': out.literal_mode = true; break;
        case ' ':
        case '\t':
        case '\n':
            break;
        default:
            return false;
        }
    }
    return true;
}

inline bool ParseNfaRewriteHost(const uint8_t *rew, uint32_t rew_len, bool global_replace,
                                NfaRewriteDev &out_rew,
                                uint8_t group_slot_map[kNfaMaxGroups + 1u],
                                uint32_t &max_group_ref_out) {
    std::memset(&out_rew, 0, sizeof(out_rew));
    out_rew.global_replace = global_replace ? 1u : 0u;
    out_rew.num_cap_pairs = 1u;
    for (uint32_t g = 0u; g <= kNfaMaxGroups; ++g) group_slot_map[g] = 0xFFu;
    group_slot_map[0] = 0u;
    max_group_ref_out = 0u;
    if (rew_len > 0u && !rew) return false;

    uint32_t lit_pos = 0u;
    uint32_t cur_lit_start = 0u;
    uint32_t cur_lit_len = 0u;

    auto flush_lit = [&]() -> bool {
        if (cur_lit_len == 0u) return true;
        if (out_rew.num_pieces >= kNfaMaxRewritePieces) return false;
        NfaRewritePiece &pc = out_rew.pieces[out_rew.num_pieces++];
        pc.is_group = 0u;
        pc.slot_pair = 0u;
        pc.lit_off = static_cast<uint16_t>(cur_lit_start);
        pc.lit_len = static_cast<uint16_t>(cur_lit_len);
        const uint32_t cps = NfaCountUtf8Cps(out_rew.lit_buf + cur_lit_start, cur_lit_len);
        pc.lit_cp_len = static_cast<uint16_t>(cps);
        out_rew.lit_total_bytes += cur_lit_len;
        out_rew.lit_total_cps += cps;
        cur_lit_start = lit_pos;
        cur_lit_len = 0u;
        return true;
    };

    auto push_lit_byte = [&](uint8_t b) -> bool {
        if (lit_pos >= kNfaMaxRewriteLitBytes) return false;
        out_rew.lit_buf[lit_pos++] = b;
        ++cur_lit_len;
        return true;
    };

    auto push_group = [&](uint32_t g) -> bool {
        if (g > kNfaMaxGroups) return false;
        if (!flush_lit()) return false;
        if (out_rew.num_pieces >= kNfaMaxRewritePieces) return false;
        if (group_slot_map[g] == 0xFFu) {
            if (out_rew.num_cap_pairs >= (kNfaMaxSlots / 2u)) return false;
            group_slot_map[g] = static_cast<uint8_t>(out_rew.num_cap_pairs++);
        }
        if (g > max_group_ref_out) max_group_ref_out = g;
        NfaRewritePiece &pc = out_rew.pieces[out_rew.num_pieces++];
        pc.is_group = 1u;
        pc.slot_pair = group_slot_map[g];
        out_rew.has_group_ref = 1u;
        return true;
    };

    for (uint32_t i = 0u; i < rew_len;) {
        const uint8_t c = rew[i++];
        if (c != static_cast<uint8_t>('\\')) {
            if (!push_lit_byte(c)) return false;
            continue;
        }
        if (i >= rew_len) return false;
        const uint8_t esc = rew[i++];
        if (esc >= static_cast<uint8_t>('0') && esc <= static_cast<uint8_t>('9')) {
            if (!push_group(static_cast<uint32_t>(esc - static_cast<uint8_t>('0')))) return false;
        } else if (esc == static_cast<uint8_t>('&')) {
            if (!push_group(0u)) return false;
        } else if (esc == static_cast<uint8_t>('\\')) {
            if (!push_lit_byte(static_cast<uint8_t>('\\'))) return false;
        } else if (esc == static_cast<uint8_t>('n')) {
            if (!push_lit_byte(static_cast<uint8_t>('\n'))) return false;
        } else if (esc == static_cast<uint8_t>('t')) {
            if (!push_lit_byte(static_cast<uint8_t>('\t'))) return false;
        } else {
            return false;
        }
    }
    return flush_lit();
}

inline void NfaClassSetBit(NfaCharClass &cc, uint8_t c, bool icase) {
    auto set1 = [&](uint8_t b) {
        if (b < 64u) cc.lo |= (1ULL << b);
        else if (b < 128u) cc.hi |= (1ULL << (b - 64u));
    };
    set1(c);
    if (icase) {
        if (c >= static_cast<uint8_t>('a') && c <= static_cast<uint8_t>('z')) {
            set1(static_cast<uint8_t>(c ^ 0x20u));
        } else if (c >= static_cast<uint8_t>('A') && c <= static_cast<uint8_t>('Z')) {
            set1(static_cast<uint8_t>(c | 0x20u));
        }
    }
}

inline void NfaClassSetRange(NfaCharClass &cc, uint8_t a, uint8_t b, bool icase) {
    for (uint32_t c = a; c <= b; ++c) NfaClassSetBit(cc, static_cast<uint8_t>(c), icase);
}

inline void NfaClassAddPredef(NfaCharClass &cc, char esc) {
    NfaCharClass tmp{};
    if (esc == 'd' || esc == 'D') {
        NfaClassSetRange(tmp, '0', '9', false);
    } else if (esc == 'w' || esc == 'W') {
        NfaClassSetRange(tmp, '0', '9', false);
        NfaClassSetRange(tmp, 'A', 'Z', false);
        NfaClassSetRange(tmp, 'a', 'z', false);
        NfaClassSetBit(tmp, '_', false);
    } else if (esc == 's' || esc == 'S') {
        NfaClassSetBit(tmp, '\t', false);
        NfaClassSetBit(tmp, '\n', false);
        NfaClassSetBit(tmp, '\f', false);
        NfaClassSetBit(tmp, '\r', false);
        NfaClassSetBit(tmp, ' ', false);
    }
    if (esc == 'D' || esc == 'W' || esc == 'S') {
        cc.lo |= ~tmp.lo;
        cc.hi |= ~tmp.hi;
        cc.match_non_ascii = 1u;
    } else {
        cc.lo |= tmp.lo;
        cc.hi |= tmp.hi;
    }
}

inline bool NfaClassAddPosix(NfaCharClass &cc, const uint8_t *name, uint32_t len, bool icase) {
    bool neg = false;
    if (len > 0u && name[0] == static_cast<uint8_t>('^')) { neg = true; ++name; --len; }
    auto eq = [&](const char *lit) -> bool {
        const size_t n = std::strlen(lit);
        return len == static_cast<uint32_t>(n) && std::memcmp(name, lit, n) == 0;
    };
    NfaCharClass tmp{};
    if (eq("alpha")) {
        NfaClassSetRange(tmp, 'A', 'Z', false); NfaClassSetRange(tmp, 'a', 'z', false);
    } else if (eq("digit")) {
        NfaClassSetRange(tmp, '0', '9', false);
    } else if (eq("alnum")) {
        NfaClassSetRange(tmp, '0', '9', false); NfaClassSetRange(tmp, 'A', 'Z', false);
        NfaClassSetRange(tmp, 'a', 'z', false);
    } else if (eq("space")) {
        static constexpr uint8_t kWs[6] = {'\t', '\n', '\v', '\f', '\r', ' '}; for (uint8_t b : kWs) NfaClassSetBit(tmp, b, false);
    } else if (eq("upper")) {
        NfaClassSetRange(tmp, 'A', 'Z', icase);
    } else if (eq("lower")) {
        NfaClassSetRange(tmp, 'a', 'z', icase);
    } else if (eq("xdigit")) {
        NfaClassSetRange(tmp, '0', '9', false); NfaClassSetRange(tmp, 'A', 'F', false);
        NfaClassSetRange(tmp, 'a', 'f', false);
    } else if (eq("blank")) {
        NfaClassSetBit(tmp, '\t', false); NfaClassSetBit(tmp, ' ', false);
    } else if (eq("word")) {
        NfaClassSetRange(tmp, '0', '9', false); NfaClassSetRange(tmp, 'A', 'Z', false);
        NfaClassSetRange(tmp, 'a', 'z', false); NfaClassSetBit(tmp, '_', false);
    } else if (eq("ascii")) {
        NfaClassSetRange(tmp, 0x00u, 0x7Fu, false);
    } else if (eq("cntrl")) {
        NfaClassSetRange(tmp, 0x00u, 0x1Fu, false); NfaClassSetBit(tmp, 0x7Fu, false);
    } else if (eq("graph")) {
        NfaClassSetRange(tmp, 0x21u, 0x7Eu, false);
    } else if (eq("print")) {
        NfaClassSetRange(tmp, 0x20u, 0x7Eu, false);
    } else if (eq("punct")) {
        NfaClassSetRange(tmp, 0x21u, 0x2Fu, false); NfaClassSetRange(tmp, 0x3Au, 0x40u, false);
        NfaClassSetRange(tmp, 0x5Bu, 0x60u, false); NfaClassSetRange(tmp, 0x7Bu, 0x7Eu, false);
    } else {
        return false;
    }
    if (neg) { cc.lo |= ~tmp.lo; cc.hi |= ~tmp.hi; cc.match_non_ascii = 1u; }
    else { cc.lo |= tmp.lo; cc.hi |= tmp.hi; }
    return true;
}

inline int NfaHexDigit(uint8_t c) {
    if (c >= static_cast<uint8_t>('0') && c <= static_cast<uint8_t>('9')) {
        return static_cast<int>(c - static_cast<uint8_t>('0'));
    }
    if (c >= static_cast<uint8_t>('a') && c <= static_cast<uint8_t>('f')) {
        return 10 + static_cast<int>(c - static_cast<uint8_t>('a'));
    }
    if (c >= static_cast<uint8_t>('A') && c <= static_cast<uint8_t>('F')) {
        return 10 + static_cast<int>(c - static_cast<uint8_t>('A'));
    }
    return -1;
}

class NfaHostCompiler {
public:
    NfaHostCompiler(const uint8_t *pat, uint32_t pat_len, const NfaParsedOptions &opts,
                    bool full_match, bool emit_saves,
                    const uint8_t group_slot_map[kNfaMaxGroups + 1u], NfaProgramDev &out)
        : pat_(pat),
          len_(pat_len),
          full_match_(full_match),
          emit_saves_(emit_saves),
          icase_(opts.icase),
          dotall_(opts.dotall),
          multiline_(opts.multiline),
          ignore_ws_(opts.ignore_ws),
          literal_mode_(opts.literal_mode),
          ungreedy_(false),
          out_(out) {
        for (uint32_t g = 0u; g <= kNfaMaxGroups; ++g) {
            group_slot_map_[g] = group_slot_map ? group_slot_map[g] : 0xFFu;
        }
    }

    bool Compile() {
        std::memset(&out_, 0, sizeof(out_));
        if (len_ > 0u && !pat_) return false;
        out_.full_match = full_match_ ? 1u : 0u;
        out_.start_pc = 0u;

        if (emit_saves_ && group_slot_map_[0] != 0xFFu) {
            if (!EmitSimple(kNfaOpSave, 0u, static_cast<uint8_t>(group_slot_map_[0] * 2u))) {
                return false;
            }
        }
        if (full_match_) {
            if (!EmitSimple(kNfaOpAnchorTextStart, 0u, 0u)) return false;
        }
        if (literal_mode_) {
            if (!CompileLiteralPattern()) return false;
        } else {
            Frag root{};
            if (!ParseAlt(root)) return false;
            SkipIgnorableWs();
            if (pos_ != len_) return false;
        }
        if (full_match_) {
            if (!EmitSimple(kNfaOpAnchorTextEnd, 0u, 0u)) return false;
        }
        if (emit_saves_ && group_slot_map_[0] != 0xFFu) {
            if (!EmitSimple(kNfaOpSave, 0u, static_cast<uint8_t>(group_slot_map_[0] * 2u + 1u))) {
                return false;
            }
        }
        if (out_.num_insts >= kNfaMaxInsts) return false;
        const uint32_t mpc = out_.num_insts++;
        NfaInst &mi = out_.insts[mpc];
        mi.op = kNfaOpMatch;
        mi.out0 = static_cast<uint16_t>(mpc);
        mi.out1 = static_cast<uint16_t>(mpc);
        out_.match_pc = mpc;
        out_.num_groups = num_groups_;

        out_.anchored_start = full_match_ ? 1u : 0u;
        if (out_.anchored_start == 0u) {
            uint32_t pc = out_.start_pc;
            uint64_t vis[4]{};
            while (pc < out_.num_insts) {
                const uint64_t bit = 1ULL << (pc & 63u);
                if ((vis[pc >> 6u] & bit) != 0ULL) break;
                vis[pc >> 6u] |= bit;
                const NfaInst &ins = out_.insts[pc];
                if (ins.op == kNfaOpAnchorTextStart) {
                    out_.anchored_start = 1u;
                    break;
                }
                if (ins.op == kNfaOpJmp || ins.op == kNfaOpSave) {
                    pc = ins.out0;
                } else {
                    break;
                }
            }
        }

        ExtractSwarPrefilterFromNfa(out_.insts, out_.num_insts, out_.start_pc, full_match_,
                                    out_.prefilter);
        return true;
    }

private:
    struct Frag {
        uint16_t start = 0u;
        uint16_t end = 0u;
        bool quantifiable = false;
    };

    const uint8_t *pat_ = nullptr;
    uint32_t len_ = 0u;
    uint32_t pos_ = 0u;
    uint32_t depth_ = 0u;
    uint32_t num_groups_ = 0u;
    bool full_match_ = false;
    bool emit_saves_ = false;
    bool icase_ = false;
    bool dotall_ = false;
    bool multiline_ = false;
    bool ignore_ws_ = false;
    bool literal_mode_ = false;
    bool ungreedy_ = false;
    uint8_t group_slot_map_[kNfaMaxGroups + 1u]{};
    NfaProgramDev &out_;

    static constexpr uint32_t kMaxBodyInsts = kNfaMaxInsts - 4u;

    void SkipIgnorableWs() {
        if (!ignore_ws_) return;
        while (pos_ < len_) {
            const uint8_t c = pat_[pos_];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v') {
                ++pos_;
            } else if (c == '#') {
                while (pos_ < len_ && pat_[pos_] != '\n') ++pos_;
            } else {
                break;
            }
        }
    }

    bool EmitSimple(uint8_t op, uint32_t arg, uint8_t slot) {
        if (out_.num_insts >= kMaxBodyInsts) return false;
        const uint16_t pc = static_cast<uint16_t>(out_.num_insts++);
        NfaInst &ins = out_.insts[pc];
        ins.op = op;
        ins.slot = slot;
        ins.out0 = static_cast<uint16_t>(pc + 1u);
        ins.out1 = 0u;
        ins.arg = arg;
        return true;
    }

    bool EmitCodepointLit(uint32_t cp) {
        if (cp < 0x80u) {
            const uint8_t b = static_cast<uint8_t>(cp);
            if (icase_ && ((b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z'))) {
                return EmitSimple(kNfaOpByteIcase, static_cast<uint32_t>(NfaAsciiLower(b)), 0u);
            }
            return EmitSimple(kNfaOpByte, static_cast<uint32_t>(b), 0u);
        }
        if (icase_) {
            const uint32_t lo = tenzza::common::text::utf8_case::LookupUnicodeCase<false>(cp);
            return EmitSimple(kNfaOpUtf8LitIcase, lo, 0u);
        }
        return EmitSimple(kNfaOpUtf8Lit, cp, 0u);
    }

    int32_t InternClass(const NfaCharClass &cc) {
        for (uint32_t i = 0u; i < out_.num_classes; ++i) {
            if (out_.classes[i].lo == cc.lo && out_.classes[i].hi == cc.hi &&
                out_.classes[i].match_non_ascii == cc.match_non_ascii) {
                return static_cast<int32_t>(i);
            }
        }
        if (out_.num_classes >= kNfaMaxClasses) return -1;
        const uint32_t idx = out_.num_classes++;
        out_.classes[idx] = cc;
        return static_cast<int32_t>(idx);
    }

    bool ShiftFragRight(uint16_t start, uint16_t end, uint16_t shift) {
        if (static_cast<uint32_t>(out_.num_insts) + static_cast<uint32_t>(shift) > kMaxBodyInsts) {
            return false;
        }
        for (uint32_t i = end; i > start; --i) {
            NfaInst ins = out_.insts[i - 1u];
            ins.out0 = static_cast<uint16_t>(ins.out0 + shift);
            if (ins.op == kNfaOpSplit) ins.out1 = static_cast<uint16_t>(ins.out1 + shift);
            out_.insts[i - 1u + shift] = ins;
        }
        out_.num_insts += shift;
        return true;
    }

    bool CloneFrag(uint16_t src_start, uint16_t src_end, Frag &dst_out) {
        const uint16_t flen = static_cast<uint16_t>(src_end - src_start);
        if (static_cast<uint32_t>(out_.num_insts) + static_cast<uint32_t>(flen) > kMaxBodyInsts) {
            return false;
        }
        const uint16_t dst_start = static_cast<uint16_t>(out_.num_insts);
        const uint16_t delta = static_cast<uint16_t>(dst_start - src_start);
        for (uint16_t i = 0u; i < flen; ++i) {
            NfaInst ins = out_.insts[src_start + i];
            ins.out0 = static_cast<uint16_t>(ins.out0 + delta);
            if (ins.op == kNfaOpSplit) ins.out1 = static_cast<uint16_t>(ins.out1 + delta);
            out_.insts[dst_start + i] = ins;
        }
        out_.num_insts += flen;
        dst_out = Frag{dst_start, static_cast<uint16_t>(dst_start + flen), true};
        return true;
    }

    bool ApplyOptional(Frag &f, bool greedy) {
        if (f.end == f.start) return true;
        if (!ShiftFragRight(f.start, f.end, 1u)) return false;
        const uint16_t body_s = static_cast<uint16_t>(f.start + 1u);
        const uint16_t body_e = static_cast<uint16_t>(f.end + 1u);
        NfaInst &sp = out_.insts[f.start];
        sp = NfaInst{};
        sp.op = kNfaOpSplit;
        sp.out0 = greedy ? body_s : body_e;
        sp.out1 = greedy ? body_e : body_s;
        f.end = body_e;
        return true;
    }

    bool ApplyStar(Frag &f, bool greedy) {
        if (f.end == f.start) return true;
        if (!ShiftFragRight(f.start, f.end, 1u)) return false;
        if (out_.num_insts >= kMaxBodyInsts) return false;
        const uint16_t body_s = static_cast<uint16_t>(f.start + 1u);
        const uint16_t jmp_pc = static_cast<uint16_t>(out_.num_insts++);
        const uint16_t after = static_cast<uint16_t>(out_.num_insts);
        NfaInst &jp = out_.insts[jmp_pc];
        jp = NfaInst{};
        jp.op = kNfaOpJmp;
        jp.out0 = f.start;
        NfaInst &sp = out_.insts[f.start];
        sp = NfaInst{};
        sp.op = kNfaOpSplit;
        sp.out0 = greedy ? body_s : after;
        sp.out1 = greedy ? after : body_s;
        f.end = after;
        return true;
    }

    bool ApplyPlus(Frag &f, bool greedy) {
        if (f.end == f.start) return true;
        if (out_.num_insts >= kMaxBodyInsts) return false;
        const uint16_t sp_pc = static_cast<uint16_t>(out_.num_insts++);
        const uint16_t after = static_cast<uint16_t>(out_.num_insts);
        NfaInst &sp = out_.insts[sp_pc];
        sp = NfaInst{};
        sp.op = kNfaOpSplit;
        sp.out0 = greedy ? f.start : after;
        sp.out1 = greedy ? after : f.start;
        f.end = after;
        return true;
    }

    bool CompileLiteralPattern() {
        while (pos_ < len_) {
            uint32_t cp = 0u;
            uint32_t step = 0u;
            NfaDecodeUtf8Next(pat_, len_, pos_, cp, step);
            pos_ += step;
            if (!EmitCodepointLit(cp)) return false;
        }
        return true;
    }

    bool ParseAlt(Frag &out_f) {
        const uint16_t alt_start = static_cast<uint16_t>(out_.num_insts);
        Frag lhs{};
        if (!ParseConcat(lhs)) return false;
        SkipIgnorableWs();
        if (pos_ >= len_ || pat_[pos_] != static_cast<uint8_t>('|')) {
            out_f = lhs;
            return true;
        }
        uint16_t jmp_pcs[kNfaMaxInsts];
        uint32_t num_jmps = 0u;
        Frag cur = lhs;
        while (pos_ < len_ && pat_[pos_] == static_cast<uint8_t>('|')) {
            ++pos_;
            if (!ShiftFragRight(cur.start, cur.end, 1u)) return false;
            for (uint32_t j = 0u; j < num_jmps; ++j) ++jmp_pcs[j];
            const uint16_t sp_pc = cur.start;
            const uint16_t a_start = static_cast<uint16_t>(cur.start + 1u);
            if (out_.num_insts >= kMaxBodyInsts) return false;
            const uint16_t jmp_pc = static_cast<uint16_t>(out_.num_insts++);
            if (num_jmps >= kNfaMaxInsts) return false;
            jmp_pcs[num_jmps++] = jmp_pc;
            Frag rhs{};
            if (!ParseConcat(rhs)) return false;
            NfaInst &sp = out_.insts[sp_pc];
            sp = NfaInst{};
            sp.op = kNfaOpSplit;
            sp.out0 = a_start;
            sp.out1 = rhs.start;
            cur = Frag{sp_pc, rhs.end, true};
            SkipIgnorableWs();
        }
        const uint16_t join_pc = static_cast<uint16_t>(out_.num_insts);
        for (uint32_t i = 0u; i < num_jmps; ++i) {
            NfaInst &jp = out_.insts[jmp_pcs[i]];
            jp = NfaInst{};
            jp.op = kNfaOpJmp;
            jp.out0 = join_pc;
        }
        out_f = Frag{alt_start, join_pc, true};
        return true;
    }

    bool ParseConcat(Frag &out_f) {
        const uint16_t start = static_cast<uint16_t>(out_.num_insts);
        bool any = false;
        while (true) {
            SkipIgnorableWs();
            if (pos_ >= len_) break;
            const uint8_t c = pat_[pos_];
            if (c == static_cast<uint8_t>('|') || c == static_cast<uint8_t>(')')) break;
            Frag piece{};
            if (!ParseQuantified(piece)) return false;
            any = true;
        }
        out_f = Frag{start, static_cast<uint16_t>(out_.num_insts), any};
        return true;
    }

    bool ParseHexEscape(uint32_t &cp_out) {
        if (pos_ >= len_) return false;
        if (pat_[pos_] == static_cast<uint8_t>('{')) {
            ++pos_;
            uint32_t val = 0u;
            uint32_t digits = 0u;
            while (pos_ < len_ && pat_[pos_] != static_cast<uint8_t>('}')) {
                const int d = NfaHexDigit(pat_[pos_++]);
                if (d < 0 || digits >= 6u) return false;
                val = (val << 4u) | static_cast<uint32_t>(d);
                ++digits;
            }
            if (digits == 0u || pos_ >= len_ || pat_[pos_] != static_cast<uint8_t>('}')) {
                return false;
            }
            ++pos_;
            if (val > 0x10FFFFu || (val >= 0xD800u && val <= 0xDFFFu)) return false;
            cp_out = val;
            return true;
        }
        if (pos_ + 2u > len_) return false;
        const int h0 = NfaHexDigit(pat_[pos_++]);
        const int h1 = NfaHexDigit(pat_[pos_++]);
        if (h0 < 0 || h1 < 0) return false;
        cp_out = static_cast<uint32_t>((h0 << 4) | h1);
        return true;
    }

    bool ParseClassAtom(uint8_t &byte_out, bool &is_predef, char &predef_ch) {
        is_predef = false;
        predef_ch = 0;
        if (pos_ >= len_) return false;
        const uint8_t c = pat_[pos_++];
        if (c >= 0x80u) return false;
        if (c != static_cast<uint8_t>('\\')) {
            byte_out = c;
            return true;
        }
        if (pos_ >= len_) return false;
        const uint8_t e = pat_[pos_++];
        switch (e) {
        case 'd': case 'D': case 'w': case 'W': case 's': case 'S':
            is_predef = true;
            predef_ch = static_cast<char>(e);
            return true;
        case 'n': byte_out = '\n'; return true;
        case 'r': byte_out = '\r'; return true;
        case 't': byte_out = '\t'; return true;
        case 'f': byte_out = '\f'; return true;
        case 'v': byte_out = '\v'; return true;
        case 'a': byte_out = '\a'; return true;
        case 'x': {
            uint32_t cp = 0u;
            if (!ParseHexEscape(cp) || cp >= 0x80u) return false;
            byte_out = static_cast<uint8_t>(cp);
            return true;
        }
        default:
            if ((e >= '0' && e <= '9') || (e >= 'a' && e <= 'z') || (e >= 'A' && e <= 'Z') ||
                e >= 0x80u) {
                return false;
            }
            byte_out = e;
            return true;
        }
    }

    bool ParseCharClass(Frag &out_f) {
        const uint16_t start = static_cast<uint16_t>(out_.num_insts);
        ++pos_;
        bool negated = false;
        if (pos_ < len_ && pat_[pos_] == static_cast<uint8_t>('^')) {
            negated = true;
            ++pos_;
        }
        NfaCharClass cc{};
        bool first = true;
        while (pos_ < len_) {
            if (!first && pat_[pos_] == static_cast<uint8_t>(']')) {
                ++pos_;
                if (negated) {
                    cc.lo = ~cc.lo;
                    cc.hi = ~cc.hi;
                    cc.match_non_ascii = (cc.match_non_ascii == 0u) ? 1u : 0u;
                }
                const int32_t cid = InternClass(cc);
                if (cid < 0 || !EmitSimple(kNfaOpClass, static_cast<uint32_t>(cid), 0u)) {
                    return false;
                }
                out_f = Frag{start, static_cast<uint16_t>(out_.num_insts), true};
                return true;
            }
            first = false;
            if (pat_[pos_] == static_cast<uint8_t>('[') && pos_ + 1u < len_ &&
                pat_[pos_ + 1u] == static_cast<uint8_t>(':')) {
                uint32_t close = pos_ + 2u;
                while (close + 1u < len_ && !(pat_[close] == static_cast<uint8_t>(':') &&
                                              pat_[close + 1u] == static_cast<uint8_t>(']'))) {
                    ++close;
                }
                if (close + 1u >= len_) return false;
                if (!NfaClassAddPosix(cc, pat_ + pos_ + 2u, close - (pos_ + 2u), icase_)) {
                    return false;
                }
                pos_ = close + 2u;
                continue;
            }
            uint8_t b0 = 0u;
            bool is_predef0 = false;
            char pch0 = 0;
            if (!ParseClassAtom(b0, is_predef0, pch0)) return false;
            if (is_predef0) {
                NfaClassAddPredef(cc, pch0);
                continue;
            }
            if (pos_ + 1u < len_ && pat_[pos_] == static_cast<uint8_t>('-') &&
                pat_[pos_ + 1u] != static_cast<uint8_t>(']')) {
                ++pos_;
                uint8_t b1 = 0u;
                bool is_predef1 = false;
                char pch1 = 0;
                if (!ParseClassAtom(b1, is_predef1, pch1) || is_predef1 || b1 < b0) return false;
                NfaClassSetRange(cc, b0, b1, icase_);
            } else {
                NfaClassSetBit(cc, b0, icase_);
            }
        }
        return false;
    }

    struct SavedFlags {
        bool icase, dotall, multiline, ignore_ws, ungreedy;
    };

    SavedFlags CaptureFlags() const {
        return SavedFlags{icase_, dotall_, multiline_, ignore_ws_, ungreedy_};
    }

    void RestoreFlags(const SavedFlags &s) {
        icase_ = s.icase;
        dotall_ = s.dotall;
        multiline_ = s.multiline;
        ignore_ws_ = s.ignore_ws;
        ungreedy_ = s.ungreedy;
    }

    bool ParseGroup(Frag &out_f) {
        if (depth_ >= kNfaMaxParenDepth) return false;
        ++depth_;
        ++pos_;
        const SavedFlags saved = CaptureFlags();

        if (pos_ < len_ && pat_[pos_] == static_cast<uint8_t>('?')) {
            ++pos_;
            if (pos_ >= len_) { --depth_; return false; }
            const uint8_t tag = pat_[pos_];
            if (tag == '=' || tag == '!' || tag == '<' || tag == '>') { --depth_; return false; }
            if (tag == ':') {
                ++pos_;
                Frag body{};
                const bool ok = ParseAlt(body);
                SkipIgnorableWs();
                const bool closed = ok && pos_ < len_ && pat_[pos_] == static_cast<uint8_t>(')');
                if (closed) ++pos_;
                RestoreFlags(saved);
                --depth_;
                if (!closed) return false;
                out_f = Frag{body.start, body.end, true};
                return true;
            }
            bool clearing = false, saw_flag = false;
            SavedFlags next = saved;
            while (pos_ < len_) {
                const uint8_t fc = pat_[pos_];
                if (fc == static_cast<uint8_t>(')') || fc == static_cast<uint8_t>(':')) break;
                if (fc == static_cast<uint8_t>('-')) {
                    if (clearing) { --depth_; return false; }
                    clearing = true;
                    ++pos_;
                    continue;
                }
                if (fc == 'i') next.icase = !clearing;
                else if (fc == 's') next.dotall = !clearing;
                else if (fc == 'm') next.multiline = !clearing;
                else if (fc == 'x') next.ignore_ws = !clearing;
                else if (fc == 'U') next.ungreedy = !clearing;
                else { --depth_; return false; }
                saw_flag = true;
                ++pos_;
            }
            if (!saw_flag || pos_ >= len_) { --depth_; return false; }
            if (pat_[pos_] == static_cast<uint8_t>(')')) {
                ++pos_;
                RestoreFlags(next);
                --depth_;
                out_f = Frag{static_cast<uint16_t>(out_.num_insts),
                             static_cast<uint16_t>(out_.num_insts), false};
                return true;
            }
            ++pos_;
            RestoreFlags(next);
            Frag body{};
            const bool ok = ParseAlt(body);
            SkipIgnorableWs();
            const bool closed = ok && pos_ < len_ && pat_[pos_] == static_cast<uint8_t>(')');
            if (closed) ++pos_;
            RestoreFlags(saved);
            --depth_;
            if (!closed) return false;
            out_f = Frag{body.start, body.end, true};
            return true;
        }

        if (num_groups_ >= kNfaMaxGroups) { --depth_; return false; }
        const uint32_t gid = ++num_groups_;
        const uint16_t start = static_cast<uint16_t>(out_.num_insts);
        const uint8_t pair = (emit_saves_ && gid <= kNfaMaxGroups) ? group_slot_map_[gid] : 0xFFu;
        if (pair != 0xFFu && !EmitSimple(kNfaOpSave, 0u, static_cast<uint8_t>(pair * 2u))) {
            --depth_;
            return false;
        }
        Frag body{};
        const bool ok = ParseAlt(body);
        SkipIgnorableWs();
        const bool closed = ok && pos_ < len_ && pat_[pos_] == static_cast<uint8_t>(')');
        if (closed) ++pos_;
        RestoreFlags(saved);
        --depth_;
        if (!closed) return false;
        if (pair != 0xFFu && !EmitSimple(kNfaOpSave, 0u, static_cast<uint8_t>(pair * 2u + 1u))) {
            return false;
        }
        out_f = Frag{start, static_cast<uint16_t>(out_.num_insts), true};
        return true;
    }

    bool EmitAtomFrag(uint16_t start, uint8_t op, uint32_t arg, bool quant, Frag &out_f) {
        if (!EmitSimple(op, arg, 0u)) return false;
        out_f = Frag{start, static_cast<uint16_t>(out_.num_insts), quant};
        return true;
    }

    bool ParseAtom(Frag &out_f) {
        const uint16_t start = static_cast<uint16_t>(out_.num_insts);
        const uint8_t c = pat_[pos_];
        if (c == '*' || c == '+' || c == '?') return false;
        if (c == '(') return ParseGroup(out_f);
        if (c == '[') return ParseCharClass(out_f);
        if (c == '.') { ++pos_; return EmitAtomFrag(start, dotall_ ? kNfaOpAnyNl : kNfaOpAnyNoNl, 0u, true, out_f); }
        if (c == '^') { ++pos_; return EmitAtomFrag(start, multiline_ ? kNfaOpAnchorLineStart : kNfaOpAnchorTextStart, 0u, false, out_f); }
        if (c == '$') { ++pos_; return EmitAtomFrag(start, multiline_ ? kNfaOpAnchorLineEnd : kNfaOpAnchorTextEnd, 0u, false, out_f); }
        if (c == '\\') {
            ++pos_;
            if (pos_ >= len_) return false;
            const uint8_t e = pat_[pos_++];
            switch (e) {
            case 'd': case 'D': case 'w': case 'W': case 's': case 'S': {
                NfaCharClass cc{};
                NfaClassAddPredef(cc, static_cast<char>(e));
                const int32_t cid = InternClass(cc);
                return (cid >= 0) && EmitAtomFrag(start, kNfaOpClass, static_cast<uint32_t>(cid), true, out_f);
            }
            case 'A': return EmitAtomFrag(start, kNfaOpAnchorTextStart, 0u, false, out_f);
            case 'z': return EmitAtomFrag(start, kNfaOpAnchorTextEnd, 0u, false, out_f);
            case 'b': return EmitAtomFrag(start, kNfaOpWordBoundary, 0u, false, out_f);
            case 'B': return EmitAtomFrag(start, kNfaOpNotWordBoundary, 0u, false, out_f);
            case 'n': if (!EmitCodepointLit('\n')) return false; break;
            case 'r': if (!EmitCodepointLit('\r')) return false; break;
            case 't': if (!EmitCodepointLit('\t')) return false; break;
            case 'f': if (!EmitCodepointLit('\f')) return false; break;
            case 'v': if (!EmitCodepointLit('\v')) return false; break;
            case 'a': if (!EmitCodepointLit('\a')) return false; break;
            case 'x': {
                uint32_t cp = 0u;
                if (!ParseHexEscape(cp) || !EmitCodepointLit(cp)) return false;
                break;
            }
            default:
                if ((e >= '0' && e <= '9') || (e >= 'a' && e <= 'z') || (e >= 'A' && e <= 'Z') ||
                    e >= 0x80u) {
                    return false;
                }
                if (!EmitCodepointLit(static_cast<uint32_t>(e))) return false;
                break;
            }
            out_f = Frag{start, static_cast<uint16_t>(out_.num_insts), true};
            return true;
        }
        uint32_t cp = 0u, step = 0u;
        NfaDecodeUtf8Next(pat_, len_, pos_, cp, step);
        pos_ += step;
        if (!EmitCodepointLit(cp)) return false;
        out_f = Frag{start, static_cast<uint16_t>(out_.num_insts), true};
        return true;
    }

    bool TryParseRepeatBrace(uint32_t &min_out, uint32_t &max_out, bool &unbounded_out,
                             bool &matched_out) {
        matched_out = false;
        if (pos_ >= len_ || pat_[pos_] != static_cast<uint8_t>('{')) return true;
        if (pos_ + 1u >= len_ || pat_[pos_ + 1u] < static_cast<uint8_t>('0') ||
            pat_[pos_ + 1u] > static_cast<uint8_t>('9')) {
            return true;
        }
        uint32_t p = pos_ + 1u;
        uint32_t m = 0u;
        while (p < len_ && pat_[p] >= static_cast<uint8_t>('0') &&
               pat_[p] <= static_cast<uint8_t>('9')) {
            m = m * 10u + static_cast<uint32_t>(pat_[p++] - static_cast<uint8_t>('0'));
            if (m > kNfaMaxRepeatBound) return false;
        }
        bool has_comma = false;
        bool has_n = false;
        uint32_t n = m;
        if (p < len_ && pat_[p] == static_cast<uint8_t>(',')) {
            has_comma = true;
            ++p;
            n = 0u;
            while (p < len_ && pat_[p] >= static_cast<uint8_t>('0') &&
                   pat_[p] <= static_cast<uint8_t>('9')) {
                has_n = true;
                n = n * 10u + static_cast<uint32_t>(pat_[p++] - static_cast<uint8_t>('0'));
                if (n > kNfaMaxRepeatBound) return false;
            }
        }
        if (p >= len_ || pat_[p] != static_cast<uint8_t>('}')) return false;
        if (has_comma && has_n && n < m) return false;
        pos_ = p + 1u;
        min_out = m;
        max_out = has_comma ? (has_n ? n : m) : m;
        unbounded_out = has_comma && !has_n;
        matched_out = true;
        return true;
    }

    bool ParseQuantified(Frag &out_f) {
        Frag atom{};
        if (!ParseAtom(atom)) return false;
        SkipIgnorableWs();
        if (pos_ >= len_) {
            out_f = atom;
            return true;
        }
        const uint8_t q = pat_[pos_];
        bool is_q = (q == '*' || q == '+' || q == '?');
        uint32_t rep_min = 1u, rep_max = 1u;
        bool rep_unbounded = false, is_brace = false;
        if (!is_q && q == '{') {
            if (!TryParseRepeatBrace(rep_min, rep_max, rep_unbounded, is_brace)) return false;
        }
        if (!is_q && !is_brace) {
            out_f = atom;
            return true;
        }
        if (!atom.quantifiable) return false;

        if (is_q) ++pos_;
        bool lazy = ungreedy_;
        if (pos_ < len_ && pat_[pos_] == static_cast<uint8_t>('?')) {
            lazy = !lazy;
            ++pos_;
        }
        const bool greedy = !lazy;

        SkipIgnorableWs();
        if (pos_ < len_ && (pat_[pos_] == '*' || pat_[pos_] == '+' || pat_[pos_] == '?')) {
            return false;
        }
        if (is_q) {
            if (q == '*') {
                if (!ApplyStar(atom, greedy)) return false;
            } else if (q == '+') {
                if (!ApplyPlus(atom, greedy)) return false;
            } else {
                if (!ApplyOptional(atom, greedy)) return false;
            }
            out_f = atom;
            return true;
        }

        const uint16_t orig_s = atom.start;
        const uint16_t orig_e = atom.end;
        if (orig_e == orig_s) {
            out_f = atom;
            return true;
        }
        if (rep_min == 0u && !rep_unbounded && rep_max == 0u) {
            out_.num_insts = orig_s;
            out_f = Frag{orig_s, orig_s, true};
            return true;
        }
        if (rep_min == 0u && rep_unbounded) {
            if (!ApplyStar(atom, greedy)) return false;
            out_f = atom;
            return true;
        }
        if (rep_min == 0u) {
            if (!ApplyOptional(atom, greedy)) return false;
            const uint16_t opt_s = atom.start;
            const uint16_t opt_e = atom.end;
            for (uint32_t k = 1u; k < rep_max; ++k) {
                Frag copy{};
                if (!CloneFrag(opt_s, opt_e, copy)) return false;
            }
            out_f = Frag{orig_s, static_cast<uint16_t>(out_.num_insts), true};
            return true;
        }
        for (uint32_t k = 1u; k < rep_min; ++k) {
            Frag copy{};
            if (!CloneFrag(orig_s, orig_e, copy)) return false;
        }
        if (rep_unbounded) {
            Frag tail{};
            if (!CloneFrag(orig_s, orig_e, tail)) return false;
            if (!ApplyStar(tail, greedy)) return false;
        } else if (rep_max > rep_min) {
            Frag opt{};
            if (!CloneFrag(orig_s, orig_e, opt)) return false;
            if (!ApplyOptional(opt, greedy)) return false;
            const uint16_t opt_s = opt.start;
            const uint16_t opt_e = opt.end;
            for (uint32_t k = rep_min + 1u; k < rep_max; ++k) {
                Frag copy{};
                if (!CloneFrag(opt_s, opt_e, copy)) return false;
            }
        }
        out_f = Frag{orig_s, static_cast<uint16_t>(out_.num_insts), true};
        return true;
    }
};

inline int32_t CompileNfaSpecHost(const TenzzaRegexNfaSpec &spec, NfaProgramDev &prog_out,
                                  NfaRewriteDev &rew_out) {
    std::memset(&prog_out, 0, sizeof(prog_out));
    std::memset(&rew_out, 0, sizeof(rew_out));
    rew_out.num_cap_pairs = 1u;
    if (spec.op_mode > TENZZA_REGEX_NFA_REPLACE) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
    if (spec.pattern_len > 0u && !spec.h_pattern) return TENZZA_STRING_ERR_INVALID_ARG;
    if (spec.options_len > 0u && !spec.h_options_or_null) return TENZZA_STRING_ERR_INVALID_ARG;
    if (spec.op_mode == TENZZA_REGEX_NFA_REPLACE && spec.rewrite_len > 0u &&
        !spec.h_rewrite_or_null) {
        return TENZZA_STRING_ERR_INVALID_ARG;
    }
    if (spec.op_mode == TENZZA_REGEX_NFA_EXTRACT &&
        (spec.extract_group_idx < 0 ||
         spec.extract_group_idx > static_cast<int32_t>(kNfaMaxGroups))) {
        return TENZZA_STRING_ERR_UNSUPPORTED_OP;
    }

    NfaParsedOptions opts{};
    if (!ParseNfaOptionsHost(spec, opts)) return TENZZA_STRING_ERR_UNSUPPORTED_OP;

    uint8_t group_slot_map[kNfaMaxGroups + 1u];
    for (uint32_t g = 0u; g <= kNfaMaxGroups; ++g) group_slot_map[g] = 0xFFu;
    uint32_t max_group_ref = 0u;
    bool emit_saves = false;
    uint8_t extract_pair = 0u;

    if (spec.op_mode == TENZZA_REGEX_NFA_EXTRACT) {
        emit_saves = true;
        group_slot_map[0] = 0u;
        if (spec.extract_group_idx > 0) {
            group_slot_map[spec.extract_group_idx] = 1u;
            extract_pair = 1u;
        }
    } else if (spec.op_mode == TENZZA_REGEX_NFA_REPLACE) {
        emit_saves = true;
        if (!ParseNfaRewriteHost(reinterpret_cast<const uint8_t *>(spec.h_rewrite_or_null),
                                 spec.rewrite_len, opts.global_replace, rew_out, group_slot_map,
                                 max_group_ref)) {
            return TENZZA_STRING_ERR_UNSUPPORTED_OP;
        }
    }

    const bool full_match = (spec.op_mode == TENZZA_REGEX_NFA_FULL_MATCH);
    NfaHostCompiler compiler(reinterpret_cast<const uint8_t *>(spec.h_pattern), spec.pattern_len,
                             opts, full_match, emit_saves, group_slot_map, prog_out);
    if (!compiler.Compile()) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
    if (spec.op_mode == TENZZA_REGEX_NFA_REPLACE && max_group_ref > prog_out.num_groups) {
        return TENZZA_STRING_ERR_UNSUPPORTED_OP;
    }
    prog_out.extract_slot_pair = extract_pair;
    return TENZZA_STRING_OK;
}

} // namespace tenzza::common::text::nfa
