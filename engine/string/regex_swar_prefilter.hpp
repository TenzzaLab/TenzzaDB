// SPDX-License-Identifier: Apache-2.0
// Automatic SWAR Literal Prefix/Substring Prefilter for Unified GPU NFA Regex Engine.
// Extracts provably sound mandatory case-sensitive literal prefixes or substrings directly
// from compiled NFA bytecode (via 256-state reachability dominator analysis) and executes
// O(len / 8) 64-bit SWAR scans on GPU so non-matching rows skip PikeVM/Thompson simulation.
// 100% NVIDIA CUDA and AMD ROCm HIP portable (wave32/wave64 safe, zero warp-mask intrinsics).
#pragma once

#include <cstdint>
#include <cstring>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define TENZZA_SWAR_HD __host__ __device__ __forceinline__
#else
#define TENZZA_SWAR_HD inline
#endif

namespace tenzza::string::nfa {

constexpr uint32_t kNfaMaxInsts = 256u;
constexpr uint32_t kSwarMaxLitLen = 32u;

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

// Portable trailing-zero count for non-zero uint64_t (CUDA, ROCm HIP, and host C++20).
TENZZA_SWAR_HD uint32_t SwarCtz64(uint64_t x) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return static_cast<uint32_t>(__ffsll(static_cast<long long>(x)) - 1);
#else
    return static_cast<uint32_t>(__builtin_ctzll(x));
#endif
}

TENZZA_SWAR_HD bool SwarBytesEqual(const uint8_t *a, const uint8_t *b, uint32_t len) {
    uint32_t i = 0u;
    for (; i + 8u <= len; i += 8u) {
        uint64_t wa = 0ULL;
        uint64_t wb = 0ULL;
        __builtin_memcpy(&wa, a + i, 8u);
        __builtin_memcpy(&wb, b + i, 8u);
        if (wa != wb) return false;
    }
    for (; i + 4u <= len; i += 4u) {
        uint32_t wa = 0u;
        uint32_t wb = 0u;
        __builtin_memcpy(&wa, a + i, 4u);
        __builtin_memcpy(&wb, b + i, 4u);
        if (wa != wb) return false;
    }
    for (; i < len; ++i) {
        if (a[i] != b[i]) return false;
    }
    return true;
}

// Finds first occurrence of needle[0..nlen-1] in hay[start_pos..hlen-1] using O(len / 8)
// 64-bit SWAR first+last byte filtering. Returns hlen + 1u if not found.
TENZZA_SWAR_HD uint32_t SwarFindSubstr(const uint8_t *hay, uint32_t hlen, uint32_t start_pos,
                                       const uint8_t *needle, uint32_t nlen) {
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
        __builtin_memcpy(&w0, hay + pos, 8u);
        const uint64_t x0 = w0 ^ mask0;
        uint64_t hits = (x0 - 0x0101010101010101ULL) & ~x0 & 0x8080808080808080ULL;
        if (hits != 0ULL && nlen > 1u) {
            uint64_t wL = 0ULL;
            __builtin_memcpy(&wL, hay + pos + last_off, 8u);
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

// Fast whole-row rejection test. Guaranteed zero false negatives when pf was extracted
// from the compiled NFA by ExtractSwarPrefilterFromNfa.
TENZZA_SWAR_HD bool SwarPrefilterMayMatchDev(const SwarPrefilterDesc &pf, const uint8_t *text,
                                             uint32_t len, uint32_t start_pos = 0u) {
    if (pf.kind == kSwarPrefilterNone || pf.len == 0u) return true;
    const uint32_t nlen = static_cast<uint32_t>(pf.len);
    if (pf.kind == kSwarPrefilterPrefix) {
        if (start_pos != 0u || len < nlen) return false;
        return SwarBytesEqual(text, pf.bytes, nlen);
    }
    return SwarFindSubstr(text, len, start_pos, pf.bytes, nlen) <= len;
}

// Returns earliest byte position >= start_pos where a match can begin when pf.is_match_start != 0.
// Returns len + 1u if no match is possible.
TENZZA_SWAR_HD uint32_t SwarFindFirstMatchStartDev(const SwarPrefilterDesc &pf, const uint8_t *text,
                                                   uint32_t len, uint32_t start_pos) {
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

// ---------------------------------------------------------------------------
// Host-Side Automatic Mandatory Literal Extractor from Compiled NFA Bytecode
// ---------------------------------------------------------------------------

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

// Extracts the strongest provably sound case-sensitive literal prefilter (prefix or
// mandatory substring) directly from the compiled NFA transition graph.
inline void ExtractSwarPrefilterFromNfa(const NfaInst *insts, uint32_t num_insts,
                                        uint32_t start_pc, bool full_match,
                                        SwarPrefilterDesc &out) {
    std::memset(&out, 0, sizeof(out));
    if (!insts || num_insts == 0u || num_insts > kNfaMaxInsts || start_pc >= num_insts) return;

    // 1. Walk deterministic epsilon chain from start_pc to check for anchored prefix or
    //    deterministic match-start literal.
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

    // If anchored at offset 0 and we have a non-empty literal prefix, O(1) prefix reject wins!
    if (anchored_text_start && prefix_len >= 1u) {
        out.kind = kSwarPrefilterPrefix;
        out.len = static_cast<uint8_t>(prefix_len);
        out.is_match_start = 1u;
        std::memcpy(out.bytes, prefix_buf, prefix_len);
        return;
    }

    // 2. General mandatory-node dominator analysis for unanchored substring prefilter.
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
        // Prefer strictly longer mandatory literal; break ties in favor of match-start literal.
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

} // namespace tenzza::string::nfa
