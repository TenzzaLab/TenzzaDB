// SPDX-License-Identifier: Apache-2.0
// Provably sound mandatory-literal pre-filter helpers for GPU regex predicate evaluation.
// Extracts a contiguous ASCII literal substring (2..16 bytes) guaranteed to appear in every
// match (from raw pattern syntax or compiled NFA dominators), plus portable device checks.
// 100% NVIDIA CUDA + AMD ROCm HIP portable (zero warp-size assumptions or warp-sync intrinsics).
#pragma once

#include <cstdint>
#include <cstring>
#include <type_traits>
#include <utility>

namespace tenzza::string::ext {

constexpr uint32_t kRegexReqLitMinLen = 2u;
constexpr uint32_t kRegexReqLitMaxLen = 16u;
constexpr uint32_t kRegexReqLitMaxRep = 64u;

struct RegexReqLit {
    uint8_t bytes[kRegexReqLitMaxLen]{};
    uint8_t len = 0u;       // 0 if none; 2..16 iff mandatory ASCII literal is provably sound
    uint8_t icase = 0u;     // 1 iff ASCII case-insensitive (bytes[] stored lowercase)
    uint8_t ci_has_ks = 0u; // 1 iff icase && bytes[] contains 'k' or 's' (Unicode fold guard)
    uint8_t _pad = 0u;
};

__host__ __device__ __forceinline__ uint8_t ReqLitAsciiLower(uint8_t c) {
    return (c >= 'A' && c <= 'Z') ? static_cast<uint8_t>(c | 0x20u) : c;
}

inline void FinalizeRegexReqLit(const uint8_t *best, uint32_t best_len, bool icase,
                                RegexReqLit &out) {
    out = RegexReqLit{};
    if (best_len < kRegexReqLitMinLen || best_len > kRegexReqLitMaxLen) return;
    out.len = static_cast<uint8_t>(best_len);
    out.icase = icase ? 1u : 0u;
    for (uint32_t i = 0u; i < best_len; ++i) {
        const uint8_t c = icase ? ReqLitAsciiLower(best[i]) : best[i];
        out.bytes[i] = c;
        if (icase && (c == 'k' || c == 's')) out.ci_has_ks = 1u;
    }
}

inline bool ConsumeRegexQuantifier(const uint8_t *pat, uint32_t len, uint32_t &pos,
                                   uint32_t &min_rep, bool &var_rep) {
    min_rep = 1u; var_rep = false;
    if (pos >= len) return true;
    const uint8_t q = pat[pos];
    if (q == '?' || q == '*' || q == '+') {
        if (++pos < len && pat[pos] == '?') ++pos;
        min_rep = (q == '+') ? 1u : 0u; var_rep = true;
        return true;
    }
    if (q != '{') return true;
    uint32_t p = pos + 1u, m = 0u, n = 0u;
    bool has_m = false, has_comma = false, has_n = false;
    while (p < len && pat[p] >= '0' && pat[p] <= '9') {
        has_m = true;
        if ((m = m * 10u + static_cast<uint32_t>(pat[p++] - '0')) > kRegexReqLitMaxRep) return false;
    }
    if (!has_m) return false;
    if (p < len && pat[p] == ',') {
        has_comma = true; ++p;
        while (p < len && pat[p] >= '0' && pat[p] <= '9') {
            has_n = true;
            if ((n = n * 10u + static_cast<uint32_t>(pat[p++] - '0')) > kRegexReqLitMaxRep) return false;
        }
    }
    if (p >= len || pat[p] != '}' || (has_comma && has_n && n < m)) return false;
    if (++p < len && pat[p] == '?') ++p;
    pos = p; min_rep = m; var_rep = has_comma && (!has_n || n > m);
    return true;
}

inline bool SkipRegexCharClass(const uint8_t *pat, uint32_t len, uint32_t &pos) {
    if (pos >= len || pat[pos] != '[') return false;
    if (++pos < len && pat[pos] == '^') ++pos;
    if (pos < len && pat[pos] == ']') ++pos;
    while (pos < len) {
        const uint8_t c = pat[pos++];
        if (c == '\\') { if (pos >= len) return false; ++pos; }
        else if (c == ']') return true;
    }
    return false;
}

// Provably sound top-level pattern extractor (length 2..16, zero false negatives).
inline bool ExtractRegexReqLitFromPattern(const uint8_t *pat, uint32_t len, bool icase,
                                          RegexReqLit &out) {
    out = RegexReqLit{};
    if (!pat || len < kRegexReqLitMinLen) return false;
    uint32_t depth = 0u;
    for (uint32_t i = 0u; i < len;) {
        const uint8_t c = pat[i];
        if (icase && c >= 0x80u) return false;
        if (c == '\\') { if (i + 1u >= len) return false; i += 2u; }
        else if (c == '[') { if (!SkipRegexCharClass(pat, len, i)) return false; }
        else if (c == '(') { ++depth; ++i; }
        else if (c == ')') { if (depth == 0u) return false; --depth; ++i; }
        else if (c == '|' && depth == 0u) return false;
        else ++i;
    }
    if (depth != 0u) return false;

    uint8_t cur[kRegexReqLitMaxLen]{}, best[kRegexReqLitMaxLen]{};
    uint32_t cur_len = 0u, best_len = 0u;
    auto flush_run = [&]() {
        if (cur_len >= kRegexReqLitMinLen && cur_len >= best_len) {
            best_len = cur_len; std::memcpy(best, cur, cur_len);
        }
        cur_len = 0u;
    };
    auto push_byte = [&](uint8_t b) {
        if (cur_len == kRegexReqLitMaxLen) {
            if (cur_len >= best_len) { best_len = cur_len; std::memcpy(best, cur, cur_len); }
            std::memmove(cur, cur + 1u, kRegexReqLitMaxLen - 1u);
            cur[kRegexReqLitMaxLen - 1u] = b;
        } else cur[cur_len++] = b;
    };

    for (uint32_t pos = 0u; pos < len;) {
        const uint8_t ch = pat[pos];
        bool is_lit = false; uint8_t lit = 0u;
        if (ch == '(') {
            if (pos + 1u < len && pat[pos + 1u] == '?' &&
                (pos + 2u >= len || pat[pos + 2u] != ':')) return false;
            uint32_t d = 1u;
            for (++pos; pos < len && d > 0u;) {
                if (pat[pos] == '\\') { if (pos + 1u >= len) return false; pos += 2u; }
                else if (pat[pos] == '[') { if (!SkipRegexCharClass(pat, len, pos)) return false; }
                else if (pat[pos] == '(') { ++d; ++pos; }
                else if (pat[pos] == ')') { --d; ++pos; }
                else ++pos;
            }
            if (d != 0u) return false;
        } else if (ch == '[') { if (!SkipRegexCharClass(pat, len, pos)) return false; }
        else if (ch == '^' || ch == '$' || ch == '.') { ++pos; }
        else if (ch == '\\') {
            if (++pos >= len) return false;
            const uint8_t e = pat[pos++];
            if (e == 'd' || e == 'D' || e == 'w' || e == 'W' || e == 's' || e == 'S' ||
                e == 'b' || e == 'B' || e == 'A' || e == 'Z' || e == 'z') is_lit = false;
            else if (e == 'n' || e == 'r' || e == 't' || e == 'f' || e == 'v') {
                is_lit = true;
                lit = (e == 'n') ? '\n' : ((e == 'r') ? '\r' : ((e == 't') ? '\t' : ((e == 'f') ? '\f' : '\v')));
            } else if (e >= 0x20u && e < 0x7Fu &&
                       !((e >= '0' && e <= '9') || (e >= 'A' && e <= 'Z') || (e >= 'a' && e <= 'z'))) {
                is_lit = true; lit = e;
            } else return false;
        } else if (ch == '*' || ch == '+' || ch == '?' || ch == '{' || ch == ')' || ch == '|') {
            return false;
        } else if (ch >= 0x80u) {
            for (++pos; pos < len && (pat[pos] & 0xC0u) == 0x80u; ++pos) {}
        } else { is_lit = true; lit = ch; ++pos; }
        uint32_t min_rep = 1u; bool var_rep = false;
        if (!ConsumeRegexQuantifier(pat, len, pos, min_rep, var_rep)) return false;
        if (pos < len && (pat[pos] == '*' || pat[pos] == '+' || pat[pos] == '?' || pat[pos] == '{')) return false;
        if (!is_lit || min_rep == 0u) flush_run();
        else if (!var_rep) { for (uint32_t r = 0u; r < min_rep; ++r) push_byte(lit); }
        else {
            for (uint32_t r = 0u; r < min_rep; ++r) push_byte(lit);
            flush_run();
            const uint32_t seed = (min_rep < kRegexReqLitMaxLen) ? min_rep : kRegexReqLitMaxLen;
            for (uint32_t r = 0u; r < seed; ++r) cur[cur_len++] = lit;
        }
    }
    flush_run();
    FinalizeRegexReqLit(best, best_len, icase, out);
    return out.len >= kRegexReqLitMinLen;
}

// Provably sound NFA dominator extractor over compiled Thompson-NFA RegexProgramDev (length 2..16).
template <typename ProgT>
inline bool ExtractRegexReqLitFromProg(const ProgT &prog, RegexReqLit &out) {
    out = RegexReqLit{};
    constexpr uint32_t kMaxStates = 128u;
    constexpr uint8_t kOpChar = 0u, kOpSplit = 6u, kOpJmp = 7u, kOpSave = 8u, kOpMatch = 9u;
    const uint32_t n = prog.num_insts;
    if (n == 0u || n > kMaxStates || prog.start_pc >= n || prog.accept_pc >= n) return false;
    auto skip_eps = [&](uint8_t pc) -> uint8_t {
        for (uint32_t steps = 0u; steps < n && pc < n; ++steps) {
            const uint8_t op = prog.insts[pc].op;
            if (op == kOpSave || op == kOpJmp) pc = prog.insts[pc].out1;
            else break;
        }
        return pc;
    };
    auto reaches_accept = [&](uint32_t skip_pc) -> bool {
        uint64_t v0 = 0ULL, v1 = 0ULL;
        uint8_t st[kMaxStates]; uint32_t sp = 0u;
        auto push = [&](uint8_t pc) {
            if (pc >= n || pc == skip_pc) return;
            uint64_t &w = (pc < 64u) ? v0 : v1;
            const uint64_t bit = 1ULL << (pc & 63u);
            if ((w & bit) == 0ULL) { w |= bit; st[sp++] = pc; }
        };
        push(static_cast<uint8_t>(prog.start_pc));
        while (sp > 0u) {
            const uint8_t pc = st[--sp];
            if (pc == prog.accept_pc) return true;
            const auto &ins = prog.insts[pc];
            if (ins.op == kOpSplit) { push(ins.out1); push(ins.out2); }
            else if (ins.op != kOpMatch) push(ins.out1);
        }
        return false;
    };
    if (!reaches_accept(kMaxStates)) return false;
    uint8_t best[kRegexReqLitMaxLen]{}; uint32_t best_len = 0u;
    for (uint32_t s = 0u; s < n; ++s) {
        if (prog.insts[s].op != kOpChar || reaches_accept(s)) continue;
        uint8_t run[kRegexReqLitMaxLen];
        uint32_t rlen = 0u, cur = s; uint64_t seen0 = 0ULL, seen1 = 0ULL;
        while (rlen < kRegexReqLitMaxLen && cur < n && prog.insts[cur].op == kOpChar) {
            uint64_t &sw = (cur < 64u) ? seen0 : seen1;
            const uint64_t sbit = 1ULL << (cur & 63u);
            if ((sw & sbit) != 0ULL) break;
            sw |= sbit;
            run[rlen++] = static_cast<uint8_t>(prog.insts[cur].arg);
            cur = skip_eps(prog.insts[cur].out1);
        }
        if (rlen >= kRegexReqLitMinLen && rlen >= best_len) {
            best_len = rlen; std::memcpy(best, run, rlen);
        }
    }
    FinalizeRegexReqLit(best, best_len, prog.case_insensitive != 0u, out);
    return out.len >= kRegexReqLitMinLen;
}

__host__ __device__ __forceinline__ bool ContainsReqLitDev(const uint8_t *p, uint32_t len,
                                                           const RegexReqLit &req) {
    const uint32_t rlen = static_cast<uint32_t>(req.len);
    if (rlen < kRegexReqLitMinLen) return true;
    if (len < rlen) {
        if (req.icase != 0u) {
            for (uint32_t k = 0u; k < len; ++k) if (p[k] == 0xC5u || p[k] == 0xE2u) return true;
        }
        return false;
    }
    const uint8_t f = req.bytes[0], l = req.bytes[rlen - 1u];
    const uint32_t last_off = rlen - 1u, limit = len - rlen;
    if (req.icase == 0u) {
        for (uint32_t i = 0u; i <= limit; ++i) {
            if (p[i] == f && p[i + last_off] == l) {
                uint32_t k = 1u;
                while (k < last_off && p[i + k] == req.bytes[k]) ++k;
                if (k == last_off) return true;
            }
        }
        return false;
    }
    for (uint32_t i = 0u; i <= limit; ++i) {
        const uint8_t b0 = p[i];
        if (b0 == 0xC5u || b0 == 0xE2u) return true;
        if (ReqLitAsciiLower(b0) == f && ReqLitAsciiLower(p[i + last_off]) == l) {
            uint32_t k = 1u;
            while (k < last_off && ReqLitAsciiLower(p[i + k]) == req.bytes[k]) ++k;
            if (k == last_off) return true;
        }
    }
    for (uint32_t i = limit + 1u; i < len; ++i) if (p[i] == 0xC5u || p[i] == 0xE2u) return true;
    return false;
}

__device__ __forceinline__ uint64_t ReqLitSwarEqZeroMask(uint64_t x) {
    return (x - 0x0101010101010101ULL) & (~x) & 0x8080808080808080ULL;
}

template <bool CaseInsensitive>
__device__ __forceinline__ uint64_t ReqLitSwarByteEq64(uint64_t w, uint64_t splat,
                                                       uint32_t alpha_mask, uint32_t bit_idx) {
    if constexpr (CaseInsensitive) {
        const uint64_t folded = ((alpha_mask & (1u << bit_idx)) != 0u) ? (w | 0x2020202020202020ULL) : w;
        return ReqLitSwarEqZeroMask(folded ^ splat);
    } else { (void)alpha_mask; (void)bit_idx; return ReqLitSwarEqZeroMask(w ^ splat); }
}

template <bool CaseInsensitive>
__device__ __forceinline__ bool ReqLitBytesMatchAtDev(const uint8_t *seg_bytes, uint32_t gpos,
                                                      const uint8_t *pat, uint32_t m) {
    for (uint32_t k = 0u; k < m; ++k) {
        if ((CaseInsensitive ? ReqLitAsciiLower(seg_bytes[gpos + k]) : seg_bytes[gpos + k]) != pat[k]) return false;
    }
    return true;
}

template <typename T, typename = void>
struct HasRegexProgShared : std::false_type {};

template <typename T>
struct HasRegexProgShared<
    T, std::void_t<decltype(std::declval<const typename T::Shared &>().prog.req_lit_len),
                   decltype(std::declval<const typename T::Shared &>().prog.insts),
                   decltype(std::declval<const typename T::Shared &>().prog.num_insts)>>
    : std::true_type {};

} // namespace tenzza::string::ext
