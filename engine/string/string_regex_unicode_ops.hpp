// SPDX-License-Identifier: Apache-2.0
// UTF-8 Codepoint-Aware GPU PikeVM / Thompson NFA Regex Engine & Fused List Ops:
//   - Full Unicode character class ranges (e.g. Cyrillic, Greek, Latin-Extended)
//   - REGEXP_MATCHES, REGEXP_FULL_MATCH, REGEXP_EXTRACT, REGEXP_REPLACE
//   - Fused REGEXP_EXTRACT_ALL (len / [idx] / first / last) & STRING_SPLIT_REGEX (len / [idx] / first / last)
// Portable NVIDIA CUDA & AMD ROCm HIP (zero warp-width assumptions).
#pragma once

#include "string/string_extended_ops_common.hpp"
#define TENZZA_DICT_TRANSFORMS_CORE_ONLY 1
#include "string/string_dict_transforms.hpp"
#undef TENZZA_DICT_TRANSFORMS_CORE_ONLY
#include "runtime/duckdb_semantics.hpp"

namespace tenzza::string::ext {
namespace r8_regex_uni {

constexpr uint32_t kUniMaxInst = 128u;
constexpr uint32_t kUniMaxClasses = 16u;
constexpr uint32_t kUniMaxRanges = 32u;
constexpr uint32_t kUniMaxCaptures = 10u; // groups 0..9 -> 20 save slots
constexpr uint32_t kUniMaxThreads = 48u;
constexpr uint32_t kUniMaxRewrite = 256u;

enum UniOpMode : uint8_t {
    kUniModeMatches = 0u,
    kUniModeFullMatch = 1u,
    kUniModeExtract = 2u,
    kUniModeReplace = 3u,
    kUniModeExtractAllLen = 4u,
    kUniModeExtractAllExtract = 5u,
    kUniModeSplitRegexLen = 6u,
    kUniModeSplitRegexExtract = 7u
};

enum UniInstOp : uint8_t {
    kUiMatch = 0u,
    kUiChar = 1u,       // exact Unicode codepoint `cp` (case-folded if ci)
    kUiAny = 2u,        // any UTF-8 codepoint (except '\n' unless dot_nl)
    kUiClass = 3u,      // Unicode char class index `cls_idx`
    kUiSplit = 4u,      // branch to `out1` (preferred) and `out2`
    kUiJmp = 5u,        // jump to `out1`
    kUiSave = 6u,       // save byte pos in slot `slot` (0..19)
    kUiBol = 7u,        // '^' (start of string, or after '\n' if multiline)
    kUiEol = 8u,        // '$' (end of string, or before '\n' if multiline)
    kUiBot = 9u,        // '\A'
    kUiEot = 10u,       // '\z'
    kUiWordB = 11u,     // '\b'
    kUiNotWordB = 12u   // '\B'
};

struct UniCpRange {
    uint32_t lo;
    uint32_t hi;
};

struct UniCharClass {
    uint8_t negated;
    uint8_t num_ranges;
    uint8_t ascii_flags; // bit0=\d, bit1=\w, bit2=\s, bit3=\D, bit4=\W, bit5=\S
    uint8_t pad;
    UniCpRange ranges[kUniMaxRanges];
};

struct UniInst {
    uint8_t op;
    uint8_t out1;
    uint8_t out2;
    uint8_t arg; // cls_idx or save slot
    uint32_t cp; // for kUiChar
};

struct UniRegexProg {
    uint16_t num_inst;
    uint8_t num_classes;
    uint8_t num_groups; // total groups incl. group 0 (1..10)
    uint8_t op_mode;    // UniOpMode
    uint8_t sub_op;     // for EXTRACT_ALL_EXTRACT / SPLIT_REGEX_EXTRACT: 0=idx, 1=first, 2=last
    uint8_t global_rep; // 'g'
    uint8_t ci;         // 'i'
    uint8_t dot_nl;     // 's'
    uint8_t multiline;  // 'm'
    uint8_t empty_pat;  // 1 iff original pattern was ""
    uint8_t group_idx;  // extract group 0..9
    uint16_t rewrite_len;
    uint16_t pad;
    UniInst inst[kUniMaxInst];
    UniCharClass classes[kUniMaxClasses];
    uint8_t rewrite[kUniMaxRewrite];
};

// Host + Device helpers for UTF-8 decoding & Unicode case folding.
__host__ __device__ __forceinline__ uint32_t FoldUniLower(uint32_t cp) {
    if (cp >= 'A' && cp <= 'Z') return cp + 32u;
    if (cp >= 0x00C0u && cp <= 0x00DEu && cp != 0x00D7u) return cp + 32u;
    if (cp >= 0x0391u && cp <= 0x03A9u && cp != 0x03A2u) return cp + 32u;
    if (cp >= 0x0410u && cp <= 0x042Fu) return cp + 32u; // Cyrillic А-Я -> а-я
    if (cp == 0x0401u) return 0x0451u;                   // Cyrillic Ё -> ё
    if (cp >= 0x0400u && cp <= 0x040Fu) return cp + 80u;
    return cp;
}

__host__ __device__ __forceinline__ uint32_t FoldUniUpper(uint32_t cp) {
    if (cp >= 'a' && cp <= 'z') return cp - 32u;
    if (cp >= 0x00E0u && cp <= 0x00FEu && cp != 0x00F7u) return cp - 32u;
    if (cp >= 0x03B1u && cp <= 0x03C9u && cp != 0x03C2u) return cp - 32u;
    if (cp >= 0x0430u && cp <= 0x044Fu) return cp - 32u; // Cyrillic а-я -> А-Я
    if (cp == 0x0451u) return 0x0401u;                   // Cyrillic ё -> Ё
    if (cp >= 0x0450u && cp <= 0x045Fu) return cp - 80u;
    return cp;
}

__host__ __device__ __forceinline__ uint32_t DecodeUtf8Step(const uint8_t *p, uint32_t pos,
                                                            uint32_t len, uint32_t &step_out) {
    const uint8_t b0 = p[pos];
    if (b0 < 0x80u) {
        step_out = 1u;
        return static_cast<uint32_t>(b0);
    }
    if ((b0 & 0xE0u) == 0xC0u && pos + 1u < len && (p[pos + 1u] & 0xC0u) == 0x80u) {
        step_out = 2u;
        return ((static_cast<uint32_t>(b0 & 0x1Fu) << 6u) |
                static_cast<uint32_t>(p[pos + 1u] & 0x3Fu));
    }
    if ((b0 & 0xF0u) == 0xE0u && pos + 2u < len && (p[pos + 1u] & 0xC0u) == 0x80u &&
        (p[pos + 2u] & 0xC0u) == 0x80u) {
        step_out = 3u;
        return ((static_cast<uint32_t>(b0 & 0x0Fu) << 12u) |
                (static_cast<uint32_t>(p[pos + 1u] & 0x3Fu) << 6u) |
                static_cast<uint32_t>(p[pos + 2u] & 0x3Fu));
    }
    if ((b0 & 0xF8u) == 0xF0u && pos + 3u < len && (p[pos + 1u] & 0xC0u) == 0x80u &&
        (p[pos + 2u] & 0xC0u) == 0x80u && (p[pos + 3u] & 0xC0u) == 0x80u) {
        step_out = 4u;
        return ((static_cast<uint32_t>(b0 & 0x07u) << 18u) |
                (static_cast<uint32_t>(p[pos + 1u] & 0x3Fu) << 12u) |
                (static_cast<uint32_t>(p[pos + 2u] & 0x3Fu) << 6u) |
                static_cast<uint32_t>(p[pos + 3u] & 0x3Fu));
    }
    step_out = 1u;
    return static_cast<uint32_t>(b0);
}

__device__ __forceinline__ bool IsAsciiWordCharDev(uint32_t cp) {
    return (cp >= '0' && cp <= '9') || (cp >= 'A' && cp <= 'Z') ||
           (cp >= 'a' && cp <= 'z') || cp == '_';
}

__device__ __forceinline__ bool IsAsciiSpaceCpDev(uint32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\f' || cp == '\v';
}

__device__ __forceinline__ bool MatchUniClassDev(const UniCharClass &cls, uint32_t cp, uint8_t ci) {
    bool hit = false;
    const uint32_t lcp = (ci != 0u) ? FoldUniLower(cp) : cp;
    const uint32_t ucp = (ci != 0u) ? FoldUniUpper(cp) : cp;
    if (cls.ascii_flags != 0u) {
        const bool is_d = (cp >= '0' && cp <= '9');
        const bool is_w = IsAsciiWordCharDev(cp);
        const bool is_s = IsAsciiSpaceCpDev(cp);
        if ((cls.ascii_flags & 1u) && is_d) hit = true;
        if ((cls.ascii_flags & 2u) && is_w) hit = true;
        if ((cls.ascii_flags & 4u) && is_s) hit = true;
        if ((cls.ascii_flags & 8u) && !is_d) hit = true;
        if ((cls.ascii_flags & 16u) && !is_w) hit = true;
        if ((cls.ascii_flags & 32u) && !is_s) hit = true;
    }
    for (uint8_t i = 0u; !hit && i < cls.num_ranges; ++i) {
        const uint32_t lo = cls.ranges[i].lo;
        const uint32_t hi = cls.ranges[i].hi;
        if ((cp >= lo && cp <= hi) ||
            (ci != 0u && ((lcp >= lo && lcp <= hi) || (ucp >= lo && ucp <= hi)))) {
            hit = true;
        }
    }
    return (cls.negated != 0u) ? !hit : hit;
}

// ---------------------------------------------------------------------------
// Host Recursive-Descent Regex Compiler -> UniRegexProg
// ---------------------------------------------------------------------------

struct UniCompiler {
    const uint8_t *pat;
    uint32_t len;
    uint32_t pos;
    UniRegexProg &prog;
    bool ok;
    uint8_t next_group;
    bool literal_mode;

    UniCompiler(const uint8_t *p, uint32_t l, UniRegexProg &pr, bool lit)
        : pat(p), len(l), pos(0u), prog(pr), ok(true), next_group(1u), literal_mode(lit) {}

    struct Frag {
        uint8_t start;
        uint8_t out_patch[32];
        uint8_t out_which[32]; // 1 = out1, 2 = out2
        uint8_t num_out;
    };

    uint8_t Emit(uint8_t op, uint8_t o1 = 255u, uint8_t o2 = 255u, uint8_t arg = 0u,
                 uint32_t cp = 0u) {
        if (!ok || prog.num_inst >= kUniMaxInst) {
            ok = false;
            return 0u;
        }
        const uint8_t idx = static_cast<uint8_t>(prog.num_inst++);
        prog.inst[idx] = UniInst{op, o1, o2, arg, cp};
        return idx;
    }

    void Patch(const Frag &f, uint8_t target) {
        for (uint8_t i = 0u; i < f.num_out; ++i) {
            if (f.out_which[i] == 1u) prog.inst[f.out_patch[i]].out1 = target;
            else prog.inst[f.out_patch[i]].out2 = target;
        }
    }

    Frag AppendOut(Frag a, const Frag &b) {
        for (uint8_t i = 0u; i < b.num_out; ++i) {
            if (a.num_out >= 32u) { ok = false; break; }
            a.out_patch[a.num_out] = b.out_patch[i];
            a.out_which[a.num_out] = b.out_which[i];
            ++a.num_out;
        }
        return a;
    }

    Frag MakeSingle(uint8_t pc) {
        Frag f{};
        f.start = pc;
        f.out_patch[0] = pc;
        f.out_which[0] = 1u;
        f.num_out = 1u;
        return f;
    }

    Frag Concat(Frag a, const Frag &b) {
        if (!ok) return a;
        if (a.num_out == 0u) return b;
        Patch(a, b.start);
        Frag r = b;
        r.start = a.start;
        return r;
    }

    int AddClass(const UniCharClass &cls) {
        if (prog.num_classes >= kUniMaxClasses) { ok = false; return 0; }
        const int idx = prog.num_classes++;
        prog.classes[idx] = cls;
        return idx;
    }

    uint32_t ParseEscapeCp(bool &is_special_cls, uint8_t &cls_flag, bool &is_assert,
                           uint8_t &assert_op) {
        is_special_cls = false;
        is_assert = false;
        cls_flag = 0u;
        assert_op = 0u;
        if (pos >= len) { ok = false; return 0u; }
        const uint8_t c = pat[pos++];
        switch (c) {
        case 'd': is_special_cls = true; cls_flag = 1u; return 0u;
        case 'w': is_special_cls = true; cls_flag = 2u; return 0u;
        case 's': is_special_cls = true; cls_flag = 4u; return 0u;
        case 'D': is_special_cls = true; cls_flag = 8u; return 0u;
        case 'W': is_special_cls = true; cls_flag = 16u; return 0u;
        case 'S': is_special_cls = true; cls_flag = 32u; return 0u;
        case 'n': return '\n';
        case 'r': return '\r';
        case 't': return '\t';
        case 'f': return '\f';
        case 'v': return '\v';
        case 'A': is_assert = true; assert_op = kUiBot; return 0u;
        case 'z': is_assert = true; assert_op = kUiEot; return 0u;
        case 'b': is_assert = true; assert_op = kUiWordB; return 0u;
        case 'B': is_assert = true; assert_op = kUiNotWordB; return 0u;
        case 'p': case 'P': ok = false; return 0u;
        case 'x': {
            if (pos + 2u > len) { ok = false; return 0u; }
            auto hv = [](uint8_t ch) -> int {
                if (ch >= '0' && ch <= '9') return ch - '0';
                if (ch >= 'a' && ch <= 'f') return ch - 'a' + 10;
                if (ch >= 'A' && ch <= 'F') return ch - 'A' + 10;
                return -1;
            };
            const int h0 = hv(pat[pos]), h1 = hv(pat[pos + 1u]);
            if (h0 < 0 || h1 < 0) { ok = false; return 0u; }
            pos += 2u;
            return static_cast<uint32_t>((h0 << 4) | h1);
        }
        default:
            if (c >= '1' && c <= '9') { ok = false; return 0u; } // backrefs unsupported
            if (c >= 0x80u) {
                --pos;
                uint32_t st = 0u;
                const uint32_t cp = DecodeUtf8Step(pat, pos, len, st);
                pos += st;
                return cp;
            }
            return static_cast<uint32_t>(c);
        }
    }

    Frag ParseCharClass() {
        UniCharClass cls{};
        if (pos < len && pat[pos] == '^') {
            cls.negated = 1u;
            ++pos;
        }
        bool first = true;
        auto push_range = [&](uint32_t lo, uint32_t hi) {
            if (lo > hi || cls.num_ranges >= kUniMaxRanges) { ok = false; return; }
            cls.ranges[cls.num_ranges++] = UniCpRange{lo, hi};
        };
        while (ok && pos < len) {
            if (pat[pos] == ']' && !first) {
                ++pos;
                const int cidx = AddClass(cls);
                return MakeSingle(Emit(kUiClass, 255u, 255u, static_cast<uint8_t>(cidx)));
            }
            first = false;
            // POSIX class [:alpha:] etc.
            if (pat[pos] == '[' && pos + 1u < len && pat[pos + 1u] == ':') {
                uint32_t end_p = pos + 2u;
                while (end_p + 1u < len && !(pat[end_p] == ':' && pat[end_p + 1u] == ']')) ++end_p;
                if (end_p + 1u >= len) { ok = false; break; }
                const uint32_t nlen = end_p - (pos + 2u);
                const char *nm = reinterpret_cast<const char *>(pat + pos + 2u);
                auto eq = [&](const char *s, uint32_t sl) {
                    return nlen == sl && std::memcmp(nm, s, sl) == 0;
                };
                if (eq("digit", 5u)) cls.ascii_flags |= 1u;
                else if (eq("space", 5u)) cls.ascii_flags |= 4u;
                else if (eq("word", 4u)) cls.ascii_flags |= 2u;
                else if (eq("lower", 5u)) push_range('a', 'z');
                else if (eq("upper", 5u)) push_range('A', 'Z');
                else if (eq("alpha", 5u)) { push_range('A', 'Z'); push_range('a', 'z'); }
                else if (eq("alnum", 5u)) { push_range('0', '9'); push_range('A', 'Z'); push_range('a', 'z'); }
                else if (eq("xdigit", 6u)) { push_range('0', '9'); push_range('A', 'F'); push_range('a', 'f'); }
                else { ok = false; break; }
                pos = end_p + 2u;
                continue;
            }
            bool is_cls = false, is_ass = false;
            uint8_t cfl = 0u, aop = 0u;
            uint32_t cp1 = 0u;
            if (pat[pos] == '\\') {
                ++pos;
                cp1 = ParseEscapeCp(is_cls, cfl, is_ass, aop);
                if (!ok || is_ass) { ok = false; break; }
                if (is_cls) { cls.ascii_flags |= cfl; continue; }
            } else {
                uint32_t st = 0u;
                cp1 = DecodeUtf8Step(pat, pos, len, st);
                pos += st;
            }
            if (pos + 1u < len && pat[pos] == '-' && pat[pos + 1u] != ']') {
                ++pos;
                bool is_cls2 = false, is_ass2 = false;
                uint8_t cfl2 = 0u, aop2 = 0u;
                uint32_t cp2 = 0u;
                if (pat[pos] == '\\') {
                    ++pos;
                    cp2 = ParseEscapeCp(is_cls2, cfl2, is_ass2, aop2);
                    if (!ok || is_cls2 || is_ass2) { ok = false; break; }
                } else {
                    uint32_t st = 0u;
                    cp2 = DecodeUtf8Step(pat, pos, len, st);
                    pos += st;
                }
                push_range(cp1, cp2);
            } else {
                push_range(cp1, cp1);
            }
        }
        ok = false;
        return Frag{};
    }

    Frag CloneFrag(uint8_t orig_start, uint8_t orig_end, const Frag &orig) {
        // Clones instruction range [orig_start, orig_end) for bounded {m,n} repetition.
        const uint8_t count = static_cast<uint8_t>(orig_end - orig_start);
        if (!ok || prog.num_inst + count > kUniMaxInst) { ok = false; return Frag{}; }
        const uint8_t base = static_cast<uint8_t>(prog.num_inst);
        const int32_t delta = static_cast<int32_t>(base) - static_cast<int32_t>(orig_start);
        for (uint8_t i = 0u; i < count; ++i) {
            UniInst ins = prog.inst[orig_start + i];
            if (ins.out1 != 255u && ins.out1 >= orig_start && ins.out1 < orig_end) {
                ins.out1 = static_cast<uint8_t>(static_cast<int32_t>(ins.out1) + delta);
            }
            if (ins.out2 != 255u && ins.out2 >= orig_start && ins.out2 < orig_end) {
                ins.out2 = static_cast<uint8_t>(static_cast<int32_t>(ins.out2) + delta);
            }
            prog.inst[prog.num_inst++] = ins;
        }
        Frag nf{};
        nf.start = static_cast<uint8_t>(static_cast<int32_t>(orig.start) + delta);
        nf.num_out = orig.num_out;
        for (uint8_t i = 0u; i < orig.num_out; ++i) {
            nf.out_patch[i] = static_cast<uint8_t>(static_cast<int32_t>(orig.out_patch[i]) + delta);
            nf.out_which[i] = orig.out_which[i];
        }
        return nf;
    }

    Frag ParseAtom() {
        if (!ok || pos >= len) return Frag{};
        const uint8_t c = pat[pos];
        if (c == '(') {
            ++pos;
            bool capturing = true;
            if (pos < len && pat[pos] == '?') {
                if (pos + 1u < len && pat[pos + 1u] == ':') {
                    capturing = false;
                    pos += 2u;
                } else {
                    ok = false;
                    return Frag{};
                }
            }
            uint8_t gid = 0u;
            if (capturing) {
                if (next_group >= kUniMaxCaptures) { ok = false; return Frag{}; }
                gid = next_group++;
            }
            Frag inner = ParseAlt();
            if (!ok || pos >= len || pat[pos] != ')') { ok = false; return Frag{}; }
            ++pos;
            if (!capturing) return inner;
            const uint8_t s_open = Emit(kUiSave, 255u, 255u, static_cast<uint8_t>(gid * 2u));
            const uint8_t s_close = Emit(kUiSave, 255u, 255u, static_cast<uint8_t>(gid * 2u + 1u));
            if (!ok) return Frag{};
            if (inner.num_out == 0u) {
                prog.inst[s_open].out1 = s_close;
                Frag r = MakeSingle(s_close);
                r.start = s_open;
                return r;
            }
            prog.inst[s_open].out1 = inner.start;
            Patch(inner, s_close);
            Frag r = MakeSingle(s_close);
            r.start = s_open;
            return r;
        }
        if (c == '[') {
            ++pos;
            return ParseCharClass();
        }
        if (c == '.') {
            ++pos;
            return MakeSingle(Emit(kUiAny));
        }
        if (c == '^') {
            ++pos;
            return MakeSingle(Emit(kUiBol));
        }
        if (c == '$') {
            ++pos;
            return MakeSingle(Emit(kUiEol));
        }
        if (c == '\\') {
            ++pos;
            bool is_cls = false, is_ass = false;
            uint8_t cfl = 0u, aop = 0u;
            const uint32_t cp = ParseEscapeCp(is_cls, cfl, is_ass, aop);
            if (!ok) return Frag{};
            if (is_ass) return MakeSingle(Emit(aop));
            if (is_cls) {
                UniCharClass cls{};
                cls.ascii_flags = cfl;
                const int cidx = AddClass(cls);
                return MakeSingle(Emit(kUiClass, 255u, 255u, static_cast<uint8_t>(cidx)));
            }
            return MakeSingle(Emit(kUiChar, 255u, 255u, 0u, prog.ci ? FoldUniLower(cp) : cp));
        }
        uint32_t st = 0u;
        const uint32_t cp = DecodeUtf8Step(pat, pos, len, st);
        pos += st;
        return MakeSingle(Emit(kUiChar, 255u, 255u, 0u, prog.ci ? FoldUniLower(cp) : cp));
    }

    Frag ParseQuant() {
        const uint8_t inst_before = static_cast<uint8_t>(prog.num_inst);
        Frag f = ParseAtom();
        if (!ok || f.num_out == 0u) return f;
        const uint8_t inst_after = static_cast<uint8_t>(prog.num_inst);
        if (pos >= len) return f;
        const uint8_t q = pat[pos];
        if (q == '*' || q == '+' || q == '?') {
            ++pos;
            bool lazy = false;
            if (pos < len && pat[pos] == '?') { lazy = true; ++pos; }
            if (q == '?') {
                const uint8_t sp = Emit(kUiSplit, lazy ? 255u : f.start, lazy ? f.start : 255u);
                Frag r{};
                r.start = sp;
                r.out_patch[0] = sp;
                r.out_which[0] = lazy ? 1u : 2u;
                r.num_out = 1u;
                return AppendOut(r, f);
            }
            if (q == '*') {
                const uint8_t sp = Emit(kUiSplit, lazy ? 255u : f.start, lazy ? f.start : 255u);
                Patch(f, sp);
                Frag r{};
                r.start = sp;
                r.out_patch[0] = sp;
                r.out_which[0] = lazy ? 1u : 2u;
                r.num_out = 1u;
                return r;
            }
            // '+'
            const uint8_t sp = Emit(kUiSplit, lazy ? 255u : f.start, lazy ? f.start : 255u);
            Patch(f, sp);
            Frag r{};
            r.start = f.start;
            r.out_patch[0] = sp;
            r.out_which[0] = lazy ? 1u : 2u;
            r.num_out = 1u;
            return r;
        }
        if (q == '{') {
            const uint32_t save_p = pos++;
            uint32_t mn = 0u, mx = 0u;
            bool has_min = false, has_comma = false, has_max = false;
            while (pos < len && pat[pos] >= '0' && pat[pos] <= '9') {
                mn = mn * 10u + static_cast<uint32_t>(pat[pos++] - '0');
                has_min = true;
                if (mn > 16u) { ok = false; return Frag{}; }
            }
            if (pos < len && pat[pos] == ',') {
                has_comma = true;
                ++pos;
                while (pos < len && pat[pos] >= '0' && pat[pos] <= '9') {
                    mx = mx * 10u + static_cast<uint32_t>(pat[pos++] - '0');
                    has_max = true;
                    if (mx > 16u) { ok = false; return Frag{}; }
                }
            }
            if (!has_min || pos >= len || pat[pos] != '}') {
                pos = save_p;
                return f;
            }
            ++pos;
            bool lazy = false;
            if (pos < len && pat[pos] == '?') { lazy = true; ++pos; }
            if (!has_comma) { has_max = true; mx = mn; }
            if (has_max && mx < mn) { ok = false; return Frag{}; }
            if (mn == 0u && has_max && mx == 0u) {
                prog.num_inst = inst_before;
                return Frag{};
            }
            Frag res{};
            uint32_t built = 0u;
            if (mn > 0u) {
                res = f;
                built = 1u;
                for (uint32_t k = 1u; ok && k < mn; ++k) {
                    res = Concat(res, CloneFrag(inst_before, inst_after, f));
                    ++built;
                }
            }
            if (!has_max) {
                Frag tail = (built == 0u) ? f : CloneFrag(inst_before, inst_after, f);
                const uint8_t sp = Emit(kUiSplit, lazy ? 255u : tail.start,
                                        lazy ? tail.start : 255u);
                Patch(tail, sp);
                Frag star{};
                star.start = sp;
                star.out_patch[0] = sp;
                star.out_which[0] = lazy ? 1u : 2u;
                star.num_out = 1u;
                res = (built == 0u) ? star : Concat(res, star);
            } else {
                for (uint32_t k = mn; ok && k < mx; ++k) {
                    Frag opt = (built == 0u && k == 0u) ? f : CloneFrag(inst_before, inst_after, f);
                    ++built;
                    const uint8_t sp = Emit(kUiSplit, lazy ? 255u : opt.start,
                                            lazy ? opt.start : 255u);
                    Frag qf{};
                    qf.start = sp;
                    qf.out_patch[0] = sp;
                    qf.out_which[0] = lazy ? 1u : 2u;
                    qf.num_out = 1u;
                    qf = AppendOut(qf, opt);
                    res = (res.num_out == 0u) ? qf : Concat(res, qf);
                }
            }
            return res;
        }
        return f;
    }

    Frag ParseSeq() {
        Frag acc{};
        while (ok && pos < len && pat[pos] != '|' && pat[pos] != ')') {
            Frag item = ParseQuant();
            if (!ok) return Frag{};
            if (item.num_out != 0u) acc = Concat(acc, item);
        }
        return acc;
    }

    Frag ParseAlt() {
        Frag left = ParseSeq();
        while (ok && pos < len && pat[pos] == '|') {
            ++pos;
            Frag right = ParseSeq();
            if (!ok) return Frag{};
            if (left.num_out == 0u) {
                const uint8_t nop = Emit(kUiJmp, 255u);
                left = MakeSingle(nop);
            }
            if (right.num_out == 0u) {
                const uint8_t nop = Emit(kUiJmp, 255u);
                right = MakeSingle(nop);
            }
            const uint8_t sp = Emit(kUiSplit, left.start, right.start);
            Frag comb = AppendOut(left, right);
            comb.start = sp;
            left = comb;
        }
        return left;
    }

    bool Compile() {
        if (literal_mode) {
            const uint8_t s0 = Emit(kUiSave, 255u, 255u, 0u);
            Frag acc = MakeSingle(s0);
            uint32_t p = 0u;
            while (ok && p < len) {
                uint32_t st = 0u;
                const uint32_t cp = DecodeUtf8Step(pat, p, len, st);
                p += st;
                acc = Concat(acc, MakeSingle(Emit(kUiChar, 255u, 255u, 0u,
                                                  prog.ci ? FoldUniLower(cp) : cp)));
            }
            const uint8_t s1 = Emit(kUiSave, 255u, 255u, 1u);
            const uint8_t m = Emit(kUiMatch);
            prog.inst[s1].out1 = m;
            Patch(acc, s1);
            prog.num_groups = 1u;
            return ok;
        }
        const uint8_t s0 = Emit(kUiSave, 255u, 255u, 0u);
        Frag body = ParseAlt();
        if (!ok || pos != len) return false;
        const uint8_t s1 = Emit(kUiSave, 255u, 255u, 1u);
        const uint8_t m = Emit(kUiMatch);
        prog.inst[s1].out1 = m;
        if (body.num_out == 0u) {
            prog.inst[s0].out1 = s1;
        } else {
            prog.inst[s0].out1 = body.start;
            Patch(body, s1);
        }
        prog.num_groups = next_group;
        return ok;
    }
};

inline bool CompileUniRegexHost(const char *pat, uint32_t pat_len, const char *opts,
                                uint32_t opts_len, const char *rew, uint32_t rew_len,
                                uint8_t op_mode, uint8_t sub_op, uint8_t group_idx,
                                UniRegexProg &prog_out) {
    prog_out = UniRegexProg{};
    prog_out.op_mode = op_mode;
    prog_out.sub_op = sub_op;
    prog_out.group_idx = group_idx;
    prog_out.empty_pat = (pat_len == 0u) ? 1u : 0u;
    bool lit_mode = false;
    for (uint32_t i = 0u; i < opts_len; ++i) {
        const char ch = opts[i];
        if (ch == 'i') prog_out.ci = 1u;
        else if (ch == 'c') prog_out.ci = 0u;
        else if (ch == 's') prog_out.dot_nl = 1u;
        else if (ch == 'p' || ch == 'm' || ch == 'n') prog_out.dot_nl = 0u;
        else if (ch == 'g') prog_out.global_rep = 1u;
        else if (ch == 'l') lit_mode = true;
        else return false;
    }
    if (rew_len > kUniMaxRewrite) return false;
    prog_out.rewrite_len = static_cast<uint16_t>(rew_len);
    if (rew_len > 0u && rew != nullptr) {
        std::memcpy(prog_out.rewrite, rew, rew_len);
    }
    UniCompiler comp(reinterpret_cast<const uint8_t *>(pat), pat_len, prog_out, lit_mode);
    if (!comp.Compile()) return false;
    if (group_idx >= kUniMaxCaptures) return false;
    return true;
}

// ---------------------------------------------------------------------------
// Device PikeVM Execution Engine (Leftmost-First + Capture Slots)
// ---------------------------------------------------------------------------

template <uint32_t kMaxSlots>
struct UniThreadT {
    uint8_t pc;
    int32_t slots[kMaxSlots];
};

__device__ __forceinline__ bool EvalAssertDev(uint8_t op, const uint8_t *s, uint32_t pos,
                                              uint32_t len, uint8_t multiline) {
    if (op == kUiBot) return pos == 0u;
    if (op == kUiEot) return pos == len;
    if (op == kUiBol) return pos == 0u || (multiline != 0u && s[pos - 1u] == '\n');
    if (op == kUiEol) return pos == len || (multiline != 0u && s[pos] == '\n');
    const bool prev_w = (pos > 0u) && IsAsciiWordCharDev(s[pos - 1u]);
    const bool next_w = (pos < len) && IsAsciiWordCharDev(s[pos]);
    return (op == kUiWordB) ? (prev_w != next_w) : (prev_w == next_w);
}

template <uint32_t kMaxSlots>
__device__ __forceinline__ void AddUniThreadDev(const UniRegexProg &prog, const uint8_t *s,
                                                uint32_t pos, uint32_t len, uint8_t start_pc,
                                                const int32_t *base_slots, uint32_t nslots,
                                                UniThreadT<kMaxSlots> *list, uint32_t &count,
                                                uint64_t visited[2], bool &ovf) {
    // Iterative epsilon-closure DFS (preserves exact leftmost-first priority order).
    uint8_t stk_pc[64];
    int8_t stk_save_slot[64];
    int32_t stk_save_old[64];
    uint32_t sp = 0u;
    int32_t cur_slots[kMaxSlots];
    for (uint32_t i = 0u; i < nslots; ++i) cur_slots[i] = base_slots[i];

    stk_pc[sp] = start_pc;
    stk_save_slot[sp] = -1;
    stk_save_old[sp] = -1;
    ++sp;

    while (sp > 0u) {
        --sp;
        const int8_t undo_slot = stk_save_slot[sp];
        if (undo_slot >= 0) {
            cur_slots[undo_slot] = stk_save_old[sp];
            continue;
        }
        const uint8_t pc = stk_pc[sp];
        if (pc >= prog.num_inst) continue;
        const uint32_t w = pc >> 6u;
        const uint64_t bit = 1ULL << (pc & 63u);
        if ((visited[w] & bit) != 0ULL) continue;
        visited[w] |= bit;

        const UniInst ins = prog.inst[pc];
        if (ins.op == kUiJmp) {
            if (sp < 64u) {
                stk_pc[sp] = ins.out1; stk_save_slot[sp] = -1; stk_save_old[sp] = -1; ++sp;
            } else { ovf = true; }
        } else if (ins.op == kUiSplit) {
            // Push out2 first so out1 pops first (leftmost-first priority).
            if (sp + 2u <= 64u) {
                stk_pc[sp] = ins.out2; stk_save_slot[sp] = -1; stk_save_old[sp] = -1; ++sp;
                stk_pc[sp] = ins.out1; stk_save_slot[sp] = -1; stk_save_old[sp] = -1; ++sp;
            } else { ovf = true; }
        } else if (ins.op == kUiSave) {
            if (sp + 2u <= 64u) {
                const uint8_t sl = ins.arg;
                if (sl < nslots) {
                    stk_pc[sp] = 0u; stk_save_slot[sp] = static_cast<int8_t>(sl);
                    stk_save_old[sp] = cur_slots[sl]; ++sp;
                    cur_slots[sl] = static_cast<int32_t>(pos);
                }
                stk_pc[sp] = ins.out1; stk_save_slot[sp] = -1; stk_save_old[sp] = -1; ++sp;
            } else { ovf = true; }
        } else if (ins.op >= kUiBol && ins.op <= kUiNotWordB) {
            if (EvalAssertDev(ins.op, s, pos, len, prog.multiline)) {
                if (sp < 64u) {
                    stk_pc[sp] = ins.out1; stk_save_slot[sp] = -1; stk_save_old[sp] = -1; ++sp;
                } else { ovf = true; }
            }
        } else {
            if (count < kUniMaxThreads) {
                list[count].pc = pc;
                for (uint32_t i = 0u; i < nslots; ++i) list[count].slots[i] = cur_slots[i];
                ++count;
            } else {
                ovf = true;
            }
        }
    }
}

// Finds leftmost-first match starting at or after `search_from` (or anchored at 0 if full_match).
template <uint32_t kMaxSlots = kUniMaxCaptures * 2u>
__device__ __noinline__ bool FindUniRegexMatchDev(const UniRegexProg &prog, const uint8_t *s,
                                                  uint32_t len, uint32_t search_from,
                                                  bool full_match, int32_t *out_slots,
                                                  uint32_t nslots, bool &ovf) {
    UniThreadT<kMaxSlots> cur[kUniMaxThreads];
    UniThreadT<kMaxSlots> nxt[kUniMaxThreads];
    uint32_t cur_n = 0u;
    int32_t init_slots[kMaxSlots];
    for (uint32_t i = 0u; i < nslots; ++i) init_slots[i] = -1;

    bool found = false;
    uint32_t pos = search_from;
    uint64_t vis[2] = {0ULL, 0ULL};
    AddUniThreadDev<kMaxSlots>(prog, s, pos, len, 0u, init_slots, nslots, cur, cur_n, vis, ovf);

    while (true) {
        uint32_t step = 0u;
        uint32_t cp = 0u;
        const bool at_end = (pos >= len);
        if (!at_end) cp = DecodeUtf8Step(s, pos, len, step);

        uint32_t nxt_n = 0u;
        uint64_t nvis[2] = {0ULL, 0ULL};
        for (uint32_t t = 0u; t < cur_n; ++t) {
            const UniInst ins = prog.inst[cur[t].pc];
            if (ins.op == kUiMatch) {
                if (!full_match || at_end) {
                    for (uint32_t i = 0u; i < nslots; ++i) out_slots[i] = cur[t].slots[i];
                    found = true;
                    break; // Leftmost-first: discard lower-priority threads at/after this match!
                }
                continue;
            }
            if (at_end) continue;
            bool ok_ch = false;
            if (ins.op == kUiChar) {
                const uint32_t mcp = (prog.ci != 0u) ? FoldUniLower(cp) : cp;
                ok_ch = (mcp == ins.cp);
            } else if (ins.op == kUiAny) {
                ok_ch = (prog.dot_nl != 0u) || (cp != '\n');
            } else if (ins.op == kUiClass) {
                ok_ch = MatchUniClassDev(prog.classes[ins.arg], cp, prog.ci);
            }
            if (ok_ch) {
                AddUniThreadDev<kMaxSlots>(prog, s, pos + step, len, ins.out1, cur[t].slots, nslots,
                                           nxt, nxt_n, nvis, ovf);
            }
        }
        if (at_end) break;
        if (!full_match && !found) {
            // Spawn unanchored start at next codepoint position (lower priority than existing).
            AddUniThreadDev<kMaxSlots>(prog, s, pos + step, len, 0u, init_slots, nslots, nxt, nxt_n,
                                       nvis, ovf);
        }
        pos += step;
        cur_n = nxt_n;
        for (uint32_t t = 0u; t < cur_n; ++t) cur[t] = nxt[t];
        if (cur_n == 0u) break;
    }
    return found;
}

__device__ __forceinline__ uint32_t WriteUniRewriteDev(const UniRegexProg &prog, const uint8_t *s,
                                                       const int32_t *slots, uint32_t nslots,
                                                       uint8_t *dst_or_null) {
    uint32_t out = 0u;
    for (uint32_t i = 0u; i < prog.rewrite_len; ++i) {
        const uint8_t c = prog.rewrite[i];
        if (c == '\\' && i + 1u < prog.rewrite_len) {
            const uint8_t nx = prog.rewrite[i + 1u];
            if (nx == '\\') {
                if (dst_or_null) dst_or_null[out] = '\\';
                ++out;
                ++i;
                continue;
            }
            if (nx >= '0' && nx <= '9') {
                const uint32_t g = static_cast<uint32_t>(nx - '0');
                if (g * 2u + 1u < nslots && slots[g * 2u] >= 0 &&
                    slots[g * 2u + 1u] >= slots[g * 2u]) {
                    const uint32_t gs = static_cast<uint32_t>(slots[g * 2u]);
                    const uint32_t ge = static_cast<uint32_t>(slots[g * 2u + 1u]);
                    if (dst_or_null) {
                        for (uint32_t k = gs; k < ge; ++k) dst_or_null[out + (k - gs)] = s[k];
                    }
                    out += (ge - gs);
                }
                ++i;
                continue;
            }
        }
        if (dst_or_null) dst_or_null[out] = c;
        ++out;
    }
    return out;
}

__device__ __forceinline__ uint32_t EvalUniReplaceRowDev(const UniRegexProg &prog, const uint8_t *s,
                                                         uint32_t len, uint8_t *dst_or_null,
                                                         bool &ovf) {
    const uint32_t nslots = static_cast<uint32_t>(prog.num_groups) * 2u;
    int32_t slots[kUniMaxCaptures * 2u];
    uint32_t out = 0u;
    uint32_t last_end = 0u;
    uint32_t search_pos = 0u;
    while (search_pos <= len) {
        if (!FindUniRegexMatchDev(prog, s, len, search_pos, false, slots, nslots, ovf)) break;
        if (ovf) break;
        const uint32_t ms = static_cast<uint32_t>(slots[0]);
        const uint32_t me = static_cast<uint32_t>(slots[1]);
        if (dst_or_null) {
            for (uint32_t k = last_end; k < ms; ++k) dst_or_null[out++] = s[k];
        } else {
            out += (ms - last_end);
        }
        out += WriteUniRewriteDev(prog, s, slots, nslots,
                                  dst_or_null ? (dst_or_null + out) : nullptr);
        last_end = me;
        if (prog.global_rep == 0u) break;
        if (me > search_pos) {
            search_pos = me;
        } else {
            if (me >= len) break;
            uint32_t st = 0u;
            (void)DecodeUtf8Step(s, me, len, st);
            if (dst_or_null) {
                for (uint32_t k = 0u; k < st; ++k) dst_or_null[out++] = s[me + k];
            } else {
                out += st;
            }
            last_end = me + st;
            search_pos = me + st;
        }
    }
    if (last_end < len) {
        if (dst_or_null) {
            for (uint32_t k = last_end; k < len; ++k) dst_or_null[out++] = s[k];
        } else {
            out += (len - last_end);
        }
    }
    return out;
}

__device__ __forceinline__ int64_t CountExtractAllOrSplitDev(const UniRegexProg &prog,
                                                             const uint8_t *s, uint32_t len,
                                                             bool is_split, bool &ovf) {
    if (is_split && prog.empty_pat != 0u) {
        if (len == 0u) return 1LL;
        int64_t c = 0LL;
        uint32_t p = 0u;
        while (p < len) {
            uint32_t st = 1u;
            while (p + st < len && (s[p + st] & 0xC0u) == 0x80u) ++st;
            p += st;
            ++c;
        }
        return c;
    }
    int32_t slots[2];
    int64_t count = 0LL;
    if (is_split) {
        // Exact DuckDB StringSplitter::Split semantics (matches string_split.cpp:76-103).
        uint32_t cur = 0u;
        while (cur < len) {
            if (!FindUniRegexMatchDev<2u>(prog, s + cur, len - cur, 0u, false, slots, 2u, ovf) ||
                ovf) {
                break;
            }
            uint32_t pos = static_cast<uint32_t>(slots[0]);
            const uint32_t mlen = static_cast<uint32_t>(slots[1] - slots[0]);
            if (mlen == 0u && pos == 0u) {
                uint32_t st = 1u;
                while (st < len - cur && (s[cur + st] & 0xC0u) == 0x80u) ++st;
                pos = st;
                if (pos >= len - cur) break;
            }
            ++count;
            cur += pos + mlen;
        }
        ++count; // final tail token
        return count;
    }
    uint32_t search_pos = 0u;
    while (search_pos <= len) {
        if (!FindUniRegexMatchDev<2u>(prog, s, len, search_pos, false, slots, 2u, ovf) || ovf) {
            break;
        }
        const uint32_t me = static_cast<uint32_t>(slots[1]);
        ++count;
        if (me > search_pos) {
            search_pos = me;
        } else {
            if (me >= len) break;
            uint32_t st = 0u;
            (void)DecodeUtf8Step(s, me, len, st);
            search_pos = me + st;
        }
    }
    return count;
}

__device__ __forceinline__ bool ExtractListItemRegexDev(const UniRegexProg &prog, const uint8_t *s,
                                                        uint32_t len, bool is_split,
                                                        int64_t idx_1based, uint32_t &rel_off,
                                                        uint32_t &out_len, bool &ovf) {
    rel_off = 0u;
    out_len = 0u;
    if (idx_1based == 0LL) return false;
    int64_t target0 = idx_1based - 1LL;
    if (idx_1based < 0LL) {
        const int64_t total = CountExtractAllOrSplitDev(prog, s, len, is_split, ovf);
        if (ovf || idx_1based < -total) return false;
        target0 = total + idx_1based;
        if (target0 < 0LL || target0 >= total) return false;
    }
    if (is_split && prog.empty_pat != 0u) {
        if (len == 0u) {
            if (target0 == 0LL) { rel_off = 0u; out_len = 0u; return true; }
            return false;
        }
        int64_t c = 0LL;
        uint32_t p = 0u;
        while (p < len) {
            uint32_t st = 1u;
            while (p + st < len && (s[p + st] & 0xC0u) == 0x80u) ++st;
            if (c == target0) { rel_off = p; out_len = st; return true; }
            p += st;
            ++c;
        }
        return false;
    }
    const uint32_t nslots = static_cast<uint32_t>(prog.num_groups) * 2u;
    int32_t slots[kUniMaxCaptures * 2u];
    int64_t cur_idx = 0LL;
    if (is_split) {
        uint32_t cur = 0u;
        while (cur < len) {
            if (!FindUniRegexMatchDev(prog, s + cur, len - cur, 0u, false, slots, nslots, ovf) ||
                ovf) {
                break;
            }
            uint32_t pos = static_cast<uint32_t>(slots[0]);
            const uint32_t mlen = static_cast<uint32_t>(slots[1] - slots[0]);
            if (mlen == 0u && pos == 0u) {
                uint32_t st = 1u;
                while (st < len - cur && (s[cur + st] & 0xC0u) == 0x80u) ++st;
                pos = st;
                if (pos >= len - cur) break;
            }
            if (cur_idx == target0) {
                rel_off = cur;
                out_len = pos;
                return true;
            }
            ++cur_idx;
            cur += pos + mlen;
        }
        if (cur_idx == target0) {
            rel_off = cur;
            out_len = len - cur;
            return true;
        }
        return false;
    }
    uint32_t search_pos = 0u;
    while (search_pos <= len) {
        if (!FindUniRegexMatchDev(prog, s, len, search_pos, false, slots, nslots, ovf) || ovf) {
            break;
        }
        const uint32_t me = static_cast<uint32_t>(slots[1]);
        if (cur_idx == target0) {
            const uint32_t g = prog.group_idx;
            if (g * 2u + 1u < nslots && slots[g * 2u] >= 0 &&
                slots[g * 2u + 1u] >= slots[g * 2u]) {
                rel_off = static_cast<uint32_t>(slots[g * 2u]);
                out_len = static_cast<uint32_t>(slots[g * 2u + 1u] - slots[g * 2u]);
                return true;
            }
            return false; // NULL for unmatched optional capture group in regexp_extract_all
        }
        ++cur_idx;
        if (me > search_pos) {
            search_pos = me;
        } else {
            if (me >= len) break;
            uint32_t st = 0u;
            (void)DecodeUtf8Step(s, me, len, st);
            search_pos = me + st;
        }
    }
    return false;
}

// ---------------------------------------------------------------------------
// GPU Kernels & Host Entrypoint for TENZZA_STR_DYN_REGEXP_UNICODE
// ---------------------------------------------------------------------------

template <bool SrcFsst>
__global__ void UniRegexScalarKernel(ExtStrInputDev src, const UniRegexProg *__restrict__ d_prog,
                                     const uint64_t *__restrict__ d_fb, uint64_t row_count,
                                     void *__restrict__ dst_out, uint64_t *__restrict__ dst_valid,
                                     uint32_t *__restrict__ d_flags) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ BlockVNativeSegCache s_src_cache;
    const UniRegexProg &prog = *d_prog;
    const uint32_t tid = threadIdx.x;
    uint32_t l_null = 0u, l_err = 0u;
    const bool cache_src = (src.row_count > 1ULL);
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        if (cache_src) LoadBlockVNativeSegCache(src, br, row_count, s_src_cache);
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        if (row < row_count) {
            const bool active = (d_fb == nullptr) || tenzza::runtime::prim::BitmaskRowValid(d_fb, row);
            ExtStrRowRawOrFsst sp{};
            if (!active || !ReadExtStrRowSpanCachedDev(src, row, cache_src ? &s_src_cache : nullptr, sp)) {
                l_null = 1u;
                if (prog.op_mode <= kUniModeFullMatch) static_cast<uint8_t *>(dst_out)[row] = 0u;
                else static_cast<int64_t *>(dst_out)[row] = 0LL;
            } else {
                uint8_t sbuf[SrcFsst ? kFsstStackBufBytes : 1u];
                const uint8_t *ptr = nullptr;
                uint32_t slen = 0u;
                if (!DecodeRawOrFsstToBufDev(sp, SrcFsst ? sbuf : nullptr,
                                             SrcFsst ? kFsstStackBufBytes : 0u, ptr, slen)) {
                    l_err |= kExtFlagUnsup;
                    l_null = 1u;
                } else {
                    bool ovf = false;
                    vf = 1u;
                    if (prog.op_mode == kUniModeMatches || prog.op_mode == kUniModeFullMatch) {
                        int32_t slots[2];
                        const bool m = FindUniRegexMatchDev<2u>(prog, ptr, slen, 0u,
                                                                prog.op_mode == kUniModeFullMatch,
                                                                slots, 2u, ovf);
                        static_cast<uint8_t *>(dst_out)[row] = m ? 1u : 0u;
                    } else {
                        const bool is_sp = (prog.op_mode == kUniModeSplitRegexLen);
                        const int64_t cnt = CountExtractAllOrSplitDev(prog, ptr, slen, is_sp, ovf);
                        static_cast<int64_t *>(dst_out)[row] = cnt;
                    }
                    if (ovf) l_err |= kExtFlagUnsup;
                }
            }
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }
    if (l_null) atomicOr(&d_flags[0], 1u);
    if (l_err) atomicOr(&d_flags[1], l_err);
}

template <bool SrcFsst>
__global__ void UniRegexStrMeasureKernel(ExtStrInputDev src, DynIntInputDev idx_in,
                                         const UniRegexProg *__restrict__ d_prog,
                                         const uint64_t *__restrict__ d_fb, uint64_t row_count,
                                         uint32_t *__restrict__ d_rel_off,
                                         uint32_t *__restrict__ d_row_len,
                                         uint32_t *__restrict__ dst_offsets,
                                         uint64_t *__restrict__ dst_valid,
                                         uint32_t *__restrict__ d_flags,
                                         unsigned long long *__restrict__ d_total_bytes) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ uint64_t s_bytes[kBlockThreads];
    __shared__ BlockVNativeSegCache s_src_cache;
    const UniRegexProg &prog = *d_prog;
    const uint32_t tid = threadIdx.x;
    if (blockIdx.x == 0u && tid == 0u) dst_offsets[0] = 0u;
    uint32_t l_null = 0u, l_err = 0u;
    uint64_t tbytes = 0ULL;
    const bool cache_src = (src.row_count > 1ULL);
    const bool need_idx = ((prog.op_mode == kUniModeExtractAllExtract ||
                            prog.op_mode == kUniModeSplitRegexExtract) &&
                           prog.sub_op == 0u);
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        if (cache_src) LoadBlockVNativeSegCache(src, br, row_count, s_src_cache);
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        uint32_t rel_off = 0u, out_len = 0u;
        if (row < row_count) {
            const bool active = (d_fb == nullptr) || tenzza::runtime::prim::BitmaskRowValid(d_fb, row);
            ExtStrRowRawOrFsst sp{};
            int64_t idx_val = (prog.sub_op == 1u) ? 1LL : ((prog.sub_op == 2u) ? -1LL : 0LL);
            bool hi_ovf = false;
            const bool idx_ok = !need_idx || ReadDynIntRowDev(idx_in, row, idx_val, hi_ovf);
            if (!active || !idx_ok || hi_ovf ||
                !ReadExtStrRowSpanCachedDev(src, row, cache_src ? &s_src_cache : nullptr, sp)) {
                l_null = 1u;
            } else {
                uint8_t sbuf[SrcFsst ? kFsstStackBufBytes : 1u];
                const uint8_t *ptr = nullptr;
                uint32_t slen = 0u;
                if (!DecodeRawOrFsstToBufDev(sp, SrcFsst ? sbuf : nullptr,
                                             SrcFsst ? kFsstStackBufBytes : 0u, ptr, slen)) {
                    l_err |= kExtFlagUnsup;
                    l_null = 1u;
                } else {
                    bool ovf = false;
                    if (prog.op_mode == kUniModeExtract) {
                        vf = 1u;
                        const uint32_t nslots = static_cast<uint32_t>(prog.num_groups) * 2u;
                        int32_t slots[kUniMaxCaptures * 2u];
                        if (FindUniRegexMatchDev(prog, ptr, slen, 0u, false, slots, nslots, ovf)) {
                            const uint32_t g = prog.group_idx;
                            if (g * 2u + 1u < nslots && slots[g * 2u] >= 0 &&
                                slots[g * 2u + 1u] >= slots[g * 2u]) {
                                rel_off = static_cast<uint32_t>(slots[g * 2u]);
                                out_len = static_cast<uint32_t>(slots[g * 2u + 1u] - slots[g * 2u]);
                            }
                        }
                    } else if (prog.op_mode == kUniModeReplace) {
                        vf = 1u;
                        out_len = EvalUniReplaceRowDev(prog, ptr, slen, nullptr, ovf);
                    } else {
                        const bool is_sp = (prog.op_mode == kUniModeSplitRegexExtract);
                        if (ExtractListItemRegexDev(prog, ptr, slen, is_sp, idx_val, rel_off,
                                                    out_len, ovf)) {
                            vf = 1u;
                        } else {
                            l_null = 1u;
                        }
                    }
                    if (ovf) l_err |= kExtFlagUnsup;
                }
            }
            if (d_rel_off != nullptr) d_rel_off[row] = rel_off;
            d_row_len[row] = out_len;
            tbytes += static_cast<uint64_t>(out_len);
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }
    BlockAccumBytes(s_bytes, tbytes, d_total_bytes);
    if (l_null) atomicOr(&d_flags[0], 1u);
    if (l_err) atomicOr(&d_flags[1], l_err);
}

template <bool SrcFsst>
__global__ void UniRegexReplaceWriteKernel(ExtStrInputDev src,
                                           const UniRegexProg *__restrict__ d_prog,
                                           const uint32_t *__restrict__ dst_offsets,
                                           const uint32_t *__restrict__ d_row_len,
                                           uint64_t row_count, uint8_t *__restrict__ dst_chars) {
    __shared__ BlockVNativeSegCache s_src_cache;
    const UniRegexProg &prog = *d_prog;
    const uint32_t tid = threadIdx.x;
    const bool cache_src = (src.row_count > 1ULL);
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        if (cache_src) LoadBlockVNativeSegCache(src, br, row_count, s_src_cache);
        const uint64_t row = br + tid;
        if (row < row_count && d_row_len[row] > 0u) {
            ExtStrRowRawOrFsst sp{};
            if (ReadExtStrRowSpanCachedDev(src, row, cache_src ? &s_src_cache : nullptr, sp)) {
                uint8_t sbuf[SrcFsst ? kFsstStackBufBytes : 1u];
                const uint8_t *ptr = nullptr;
                uint32_t slen = 0u;
                if (DecodeRawOrFsstToBufDev(sp, SrcFsst ? sbuf : nullptr,
                                            SrcFsst ? kFsstStackBufBytes : 0u, ptr, slen)) {
                    bool ovf = false;
                    (void)EvalUniReplaceRowDev(prog, ptr, slen, dst_chars + dst_offsets[row], ovf);
                }
            }
        }
    }
}

__device__ __noinline__ bool EvalUniRegexDictBoolSlowDev(const UniRegexProg *d_prog,
                                                         const ExtStrRowRawOrFsst &sp,
                                                         uint8_t &out_v, uint8_t &err_m) {
    uint8_t sbuf[kFsstStackBufBytes];
    const uint8_t *ptr = nullptr;
    uint32_t slen = 0u;
    if (!DecodeRawOrFsstToBufDev(sp, sbuf, kFsstStackBufBytes, ptr, slen)) {
        err_m |= static_cast<uint8_t>(kExtFlagUnsup);
        return false;
    }
    const UniRegexProg &prog = *d_prog;
    bool ovf = false;
    int32_t slots[2];
    const bool m = FindUniRegexMatchDev<2u>(prog, ptr, slen, 0u,
                                            prog.op_mode == kUniModeFullMatch, slots, 2u, ovf);
    if (ovf) err_m |= static_cast<uint8_t>(kExtFlagUnsup);
    out_v = m ? 1u : 0u;
    return true;
}

__device__ __noinline__ bool EvalUniRegexDictI64SlowDev(const UniRegexProg *d_prog,
                                                        const ExtStrRowRawOrFsst &sp,
                                                        int64_t &out_v, uint8_t &err_m) {
    uint8_t sbuf[kFsstStackBufBytes];
    const uint8_t *ptr = nullptr;
    uint32_t slen = 0u;
    if (!DecodeRawOrFsstToBufDev(sp, sbuf, kFsstStackBufBytes, ptr, slen)) {
        err_m |= static_cast<uint8_t>(kExtFlagUnsup);
        return false;
    }
    const UniRegexProg &prog = *d_prog;
    bool ovf = false;
    out_v = CountExtractAllOrSplitDev(prog, ptr, slen, prog.op_mode == kUniModeSplitRegexLen, ovf);
    if (ovf) err_m |= static_cast<uint8_t>(kExtFlagUnsup);
    return true;
}

struct UniRegexDictBoolOp {
    const UniRegexProg *d_prog;
    __device__ __forceinline__ bool operator()(const ExtStrRowRawOrFsst &sp, uint8_t &out_v,
                                               uint8_t &err_m) const {
        uint8_t sbuf[512];
        const uint8_t *ptr = nullptr;
        uint32_t slen = 0u;
        if (!DecodeRawOrFsstToBufDev(sp, sbuf, 512u, ptr, slen)) {
            return EvalUniRegexDictBoolSlowDev(d_prog, sp, out_v, err_m);
        }
        const UniRegexProg &prog = *d_prog;
        bool ovf = false;
        int32_t slots[2];
        const bool m = FindUniRegexMatchDev<2u>(prog, ptr, slen, 0u,
                                                prog.op_mode == kUniModeFullMatch, slots, 2u, ovf);
        if (ovf) err_m |= static_cast<uint8_t>(kExtFlagUnsup);
        out_v = m ? 1u : 0u;
        return true;
    }
};

struct UniRegexDictI64Op {
    const UniRegexProg *d_prog;
    __device__ __forceinline__ bool operator()(const ExtStrRowRawOrFsst &sp, int64_t &out_v,
                                               uint8_t &err_m) const {
        uint8_t sbuf[512];
        const uint8_t *ptr = nullptr;
        uint32_t slen = 0u;
        if (!DecodeRawOrFsstToBufDev(sp, sbuf, 512u, ptr, slen)) {
            return EvalUniRegexDictI64SlowDev(d_prog, sp, out_v, err_m);
        }
        const UniRegexProg &prog = *d_prog;
        bool ovf = false;
        out_v = CountExtractAllOrSplitDev(prog, ptr, slen, prog.op_mode == kUniModeSplitRegexLen,
                                          ovf);
        if (ovf) err_m |= static_cast<uint8_t>(kExtFlagUnsup);
        return true;
    }
};

// Payload format in h_sep_or_null (total length `sep_len`):
//   byte 0: op_mode (UniOpMode)
//   byte 1: sub_op (0=idx, 1=first, 2=last)
//   byte 2: group_idx (0..9)
//   byte 3: opts_len
//   bytes 4..5 (u16 LE): pat_len
//   bytes 6..7 (u16 LE): rew_len
//   followed by: pat[pat_len], opts[opts_len], rew[rew_len]
inline int32_t EvalUnicodeRegexOpsHost(const TenzzaColumnView *inputs, uint32_t num_inputs,
                                       const char *h_payload, uint32_t payload_len,
                                       uint8_t sep_is_null, TenzzaColumnView *dst_out,
                                       int32_t device_id) {
    if (!inputs || num_inputs == 0u || !h_payload || payload_len < 8u) {
        return TENZZA_STRING_ERR_INVALID_ARG;
    }
    const uint8_t *hb = reinterpret_cast<const uint8_t *>(h_payload);
    const uint8_t op_mode = hb[0];
    const uint8_t sub_op = hb[1];
    const uint8_t group_idx = hb[2];
    const uint32_t opts_len = hb[3];
    const uint32_t pat_len = static_cast<uint32_t>(hb[4]) | (static_cast<uint32_t>(hb[5]) << 8u);
    const uint32_t rew_len = static_cast<uint32_t>(hb[6]) | (static_cast<uint32_t>(hb[7]) << 8u);
    if (8u + pat_len + opts_len + rew_len > payload_len) return TENZZA_STRING_ERR_INVALID_ARG;

    UniRegexProg prog{};
    if (!CompileUniRegexHost(h_payload + 8u, pat_len, h_payload + 8u + pat_len, opts_len,
                             h_payload + 8u + pat_len + opts_len, rew_len, op_mode, sub_op,
                             group_idx, prog)) {
        return TENZZA_STRING_ERR_UNSUPPORTED_OP;
    }

    const bool has_fv = (sep_is_null != 0u);
    if (has_fv && num_inputs < 2u) return TENZZA_STRING_ERR_INVALID_ARG;
    const uint32_t op_in = has_fv ? (num_inputs - 1u) : num_inputs;
    const uint64_t *d_fb = has_fv ? inputs[num_inputs - 1u].d_valid_bits : nullptr;
    const uint64_t fr = has_fv ? inputs[num_inputs - 1u].row_count : 0ULL;
    const int32_t drc = ValidateDevice(device_id);
    if (drc != TENZZA_STRING_OK) return drc;

    std::vector<std::shared_ptr<GpuColEntry>> pinned;
    std::shared_ptr<GpuVarcharNativeCompCol> vnative;
    std::shared_ptr<GpuVarcharDictCol> vdict;
    ExtStrInputDev src{};
    const int32_t s_rc = ResolveStringInput(inputs[0], src, pinned, &vnative, &vdict);
    if (s_rc != TENZZA_STRING_OK) return s_rc;
    uint64_t nrows = src.row_count;
    bool any_zero = (src.row_count == 0ULL);

    const bool is_scalar = (op_mode == kUniModeMatches || op_mode == kUniModeFullMatch ||
                            op_mode == kUniModeExtractAllLen || op_mode == kUniModeSplitRegexLen);
    if (is_scalar) {
        const int32_t out_dt = (op_mode <= kUniModeFullMatch) ? TENZZA_DTYPE_BOOL : TENZZA_DTYPE_I64;
        ResetOutView(dst_out, out_dt);
        if (op_in != 1u) return TENZZA_STRING_ERR_INVALID_ARG;
        if (has_fv && fr > nrows) nrows = fr;
        if (any_zero || nrows == 0ULL) return TENZZA_STRING_OK;
        const size_t need = AlignUp(sizeof(DynStringMeasureMeta)) + AlignUp(sizeof(UniRegexProg));
        DefaultStreamFence fence;
        auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(need), need, device_id);
        if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
        hipStream_t stream = sc.stream();
        ScopedDeviceBuf b_data(device_id), b_valid(device_id);
        StreamSyncGuard guard(stream);
        if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        BumpAlloc ba(sc.d_base(), sc.d_cap());
        auto *d_meta = ba.Alloc<DynStringMeasureMeta>(1u);
        auto *d_prog = ba.Alloc<UniRegexProg>(1u);
        if (!d_meta || !d_prog) return TENZZA_STRING_ERR_DEVICE_ALLOC;
        guard.dirty = true;
        if (HipFail(hipMemsetAsync(d_meta, 0, sizeof(*d_meta), stream)) ||
            HipFail(hipMemcpyAsync(d_prog, &prog, sizeof(prog), hipMemcpyHostToDevice, stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        uint32_t dict_err = 0u;
        const int32_t drc_dict =
            (out_dt == TENZZA_DTYPE_BOOL)
                ? TryEvalUnaryFixedOpOnVNativeDict<uint8_t>(
                      src, vnative, vdict, d_fb, nrows, UniRegexDictBoolOp{d_prog}, dict_err,
                      dst_out, device_id, stream)
                : TryEvalUnaryFixedOpOnVNativeDict<int64_t>(
                      src, vnative, vdict, d_fb, nrows, UniRegexDictI64Op{d_prog}, dict_err,
                      dst_out, device_id, stream);
        if (drc_dict != kDictPushdownFallback) {
            guard.dirty = false;
            if (drc_dict != TENZZA_STRING_OK) return drc_dict;
            if ((dict_err & kExtFlagUnsup) != 0u) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
            return TENZZA_STRING_OK;
        }
        const size_t esz = (out_dt == TENZZA_DTYPE_I64) ? sizeof(int64_t) : sizeof(uint8_t);
        if (!b_data.Alloc(nrows * esz) || !b_valid.Alloc(NumBitmaskWords(nrows) * sizeof(uint64_t))) {
            return TENZZA_STRING_ERR_DEVICE_ALLOC;
        }
        const uint32_t grid = GridBlocksFor(nrows);
        if (src.kind == kInVNativeFsst) {
            UniRegexScalarKernel<true><<<grid, kBlockThreads, 0, stream>>>(
                src, d_prog, d_fb, nrows, b_data.ptr, b_valid.As<uint64_t>(), d_meta->flags);
        } else {
            UniRegexScalarKernel<false><<<grid, kBlockThreads, 0, stream>>>(
                src, d_prog, d_fb, nrows, b_data.ptr, b_valid.As<uint64_t>(), d_meta->flags);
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

    // VARCHAR output: EXTRACT / REPLACE / EXTRACT_ALL_EXTRACT / SPLIT_REGEX_EXTRACT
    ResetOutView(dst_out, TENZZA_DTYPE_VARCHAR);
    DynIntInputDev idx_in{};
    const bool need_idx = ((op_mode == kUniModeExtractAllExtract ||
                            op_mode == kUniModeSplitRegexExtract) &&
                           sub_op == 0u);
    if (need_idx) {
        if (op_in != 2u) return TENZZA_STRING_ERR_INVALID_ARG;
        const int32_t irc = ResolveIntInput(inputs[1], idx_in);
        if (irc != TENZZA_STRING_OK) return irc;
        if (idx_in.row_count == 0ULL) any_zero = true;
        if (idx_in.row_count > nrows) nrows = idx_in.row_count;
    } else if (op_in != 1u) {
        return TENZZA_STRING_ERR_INVALID_ARG;
    }
    if (has_fv && fr > nrows) nrows = fr;
    if (any_zero || nrows == 0ULL) return TENZZA_STRING_OK;

    const bool is_slice_out = (op_mode != kUniModeReplace);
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
    const size_t need = AlignUp(sizeof(DynStringMeasureMeta)) + AlignUp(sizeof(UniRegexProg)) +
                        (is_slice_out ? AlignUp(scan_count * sizeof(uint32_t)) : 0u) +
                        AlignUp(temp_bytes == 0u ? kScratchAlign : temp_bytes);
    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(need), need, device_id);
    if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    StreamSyncGuard guard(stream);
    if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    BumpAlloc ba(sc.d_base(), sc.d_cap());
    auto *d_meta = ba.Alloc<DynStringMeasureMeta>(1u);
    auto *d_prog = ba.Alloc<UniRegexProg>(1u);
    uint32_t *d_rel = is_slice_out ? ba.Alloc<uint32_t>(scan_count) : nullptr;
    void *d_temp = ba.AllocBytes(temp_bytes == 0u ? kScratchAlign : temp_bytes);
    if (!d_meta || !d_prog || (is_slice_out && !d_rel) || !d_temp) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }
    guard.dirty = true;
    if (HipFail(hipMemsetAsync(d_meta, 0, sizeof(*d_meta), stream)) ||
        HipFail(hipMemcpyAsync(d_prog, &prog, sizeof(prog), hipMemcpyHostToDevice, stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    const uint32_t grid = GridBlocksFor(nrows);
    const bool has_fsst = (src.kind == kInVNativeFsst);
    if (has_fsst) {
        UniRegexStrMeasureKernel<true><<<grid, kBlockThreads, 0, stream>>>(
            src, idx_in, d_prog, d_fb, nrows, d_rel, b_lens.As<uint32_t>(), b_offs.As<uint32_t>(),
            b_valid.As<uint64_t>(), d_meta->flags, &d_meta->total_bytes);
    } else {
        UniRegexStrMeasureKernel<false><<<grid, kBlockThreads, 0, stream>>>(
            src, idx_in, d_prog, d_fb, nrows, d_rel, b_lens.As<uint32_t>(), b_offs.As<uint32_t>(),
            b_valid.As<uint64_t>(), d_meta->flags, &d_meta->total_bytes);
    }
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
        if (is_slice_out) {
            DynamicSliceCopyKernel<<<grid, kBlockThreads, 0, stream>>>(
                src, d_rel, b_offs.As<uint32_t>(), b_lens.As<uint32_t>(), nrows,
                b_data.As<uint8_t>());
        } else if (has_fsst) {
            UniRegexReplaceWriteKernel<true><<<grid, kBlockThreads, 0, stream>>>(
                src, d_prog, b_offs.As<uint32_t>(), b_lens.As<uint32_t>(), nrows,
                b_data.As<uint8_t>());
        } else {
            UniRegexReplaceWriteKernel<false><<<grid, kBlockThreads, 0, stream>>>(
                src, d_prog, b_offs.As<uint32_t>(), b_lens.As<uint32_t>(), nrows,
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

} // namespace r8_regex_uni
} // namespace tenzza::string::ext
