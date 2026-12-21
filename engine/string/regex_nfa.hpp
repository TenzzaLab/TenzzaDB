// SPDX-License-Identifier: Apache-2.0
// Unified Tier-1 General GPU NFA Regex Compiler, Rewrite Parser & Thompson/PikeVM Engine.
// Supports standard RE2/POSIX/DuckDB regex syntax in <= 256 NFA instructions and up to 10
// capture groups (\0..\9 = 20 Save slots), with automatic SWAR literal prefiltering and
// exact Perl/RE2 leftmost-first semantics.
// Portable across NVIDIA CUDA, AMD ROCm HIP (wave32/wave64), and C++20 host.
#pragma once

#include "tenzza_string_api.h"
#include "string/regex_swar_prefilter.hpp"
#include "string/string_unicode_case_lut.hpp"

#include <cstdint>
#include <cstring>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define TENZZA_NFA_HD __host__ __device__ __forceinline__
#else
#define TENZZA_NFA_HD inline
#endif

namespace tenzza::string::nfa {

constexpr uint32_t kNfaMaxClasses = 32u;
constexpr uint32_t kNfaMaxGroups = 9u;
constexpr uint32_t kNfaMaxSlots = 20u;
constexpr uint32_t kNfaMaxRepeatBound = 64u;
constexpr uint32_t kNfaMaxParenDepth = 32u;
constexpr uint32_t kNfaMaxRewritePieces = 64u;
constexpr uint32_t kNfaMaxRewriteLitBytes = 512u;
constexpr uint32_t kNfaNoLastEnd = 0xFFFFFFFFu;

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

TENZZA_NFA_HD uint8_t NfaAsciiLower(uint8_t c) {
    return (c >= static_cast<uint8_t>('A') && c <= static_cast<uint8_t>('Z'))
               ? static_cast<uint8_t>(c | 0x20u)
               : c;
}

TENZZA_NFA_HD bool NfaIsWordByte(uint8_t c) {
    return (c >= static_cast<uint8_t>('0') && c <= static_cast<uint8_t>('9')) ||
           (c >= static_cast<uint8_t>('A') && c <= static_cast<uint8_t>('Z')) ||
           (c >= static_cast<uint8_t>('a') && c <= static_cast<uint8_t>('z')) ||
           (c == static_cast<uint8_t>('_'));
}

// Decodes one UTF-8 codepoint at text[pos..len-1], falling back to 1 byte on malformed bytes.
TENZZA_NFA_HD void NfaDecodeUtf8Next(const uint8_t *text, uint32_t len, uint32_t pos,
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

TENZZA_NFA_HD uint32_t NfaCountUtf8Cps(const uint8_t *p, uint32_t len) {
    uint32_t cnt = 0u;
    for (uint32_t i = 0u; i < len; ++i) {
        if ((p[i] & 0xC0u) != 0x80u) ++cnt;
    }
    return cnt;
}

// ---------------------------------------------------------------------------
// Host Options Parser, Rewrite Template Parser & Contiguous-Fragment NFA Compiler
// ---------------------------------------------------------------------------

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
        if (i >= rew_len) return false; // trailing lone backslash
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
            return false; // fail closed on unknown rewrite escape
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
        // Exact RE2 / DuckDB 1.3.0 \s = [\t\n\f\r ]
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
    if (len > 0u && name[0] == static_cast<uint8_t>('^')) {
        neg = true;
        ++name;
        --len;
    }
    auto eq = [&](const char *lit) -> bool {
        const size_t n = std::strlen(lit);
        return len == static_cast<uint32_t>(n) && std::memcmp(name, lit, n) == 0;
    };
    NfaCharClass tmp{};
    if (eq("alpha")) {
        NfaClassSetRange(tmp, 'A', 'Z', false);
        NfaClassSetRange(tmp, 'a', 'z', false);
    } else if (eq("digit")) {
        NfaClassSetRange(tmp, '0', '9', false);
    } else if (eq("alnum")) {
        NfaClassSetRange(tmp, '0', '9', false);
        NfaClassSetRange(tmp, 'A', 'Z', false);
        NfaClassSetRange(tmp, 'a', 'z', false);
    } else if (eq("space")) {
        NfaClassSetBit(tmp, '\t', false);
        NfaClassSetBit(tmp, '\n', false);
        NfaClassSetBit(tmp, '\v', false);
        NfaClassSetBit(tmp, '\f', false);
        NfaClassSetBit(tmp, '\r', false);
        NfaClassSetBit(tmp, ' ', false);
    } else if (eq("upper")) {
        NfaClassSetRange(tmp, 'A', 'Z', icase);
    } else if (eq("lower")) {
        NfaClassSetRange(tmp, 'a', 'z', icase);
    } else if (eq("xdigit")) {
        NfaClassSetRange(tmp, '0', '9', false);
        NfaClassSetRange(tmp, 'A', 'F', false);
        NfaClassSetRange(tmp, 'a', 'f', false);
    } else if (eq("blank")) {
        NfaClassSetBit(tmp, '\t', false);
        NfaClassSetBit(tmp, ' ', false);
    } else if (eq("word")) {
        NfaClassSetRange(tmp, '0', '9', false);
        NfaClassSetRange(tmp, 'A', 'Z', false);
        NfaClassSetRange(tmp, 'a', 'z', false);
        NfaClassSetBit(tmp, '_', false);
    } else if (eq("ascii")) {
        NfaClassSetRange(tmp, 0x00u, 0x7Fu, false);
    } else if (eq("cntrl")) {
        NfaClassSetRange(tmp, 0x00u, 0x1Fu, false);
        NfaClassSetBit(tmp, 0x7Fu, false);
    } else if (eq("graph")) {
        NfaClassSetRange(tmp, 0x21u, 0x7Eu, false);
    } else if (eq("print")) {
        NfaClassSetRange(tmp, 0x20u, 0x7Eu, false);
    } else if (eq("punct")) {
        NfaClassSetRange(tmp, 0x21u, 0x2Fu, false);
        NfaClassSetRange(tmp, 0x3Au, 0x40u, false);
        NfaClassSetRange(tmp, 0x5Bu, 0x60u, false);
        NfaClassSetRange(tmp, 0x7Bu, 0x7Eu, false);
    } else {
        return false;
    }
    if (neg) {
        cc.lo |= ~tmp.lo;
        cc.hi |= ~tmp.hi;
        cc.match_non_ascii = 1u;
    } else {
        cc.lo |= tmp.lo;
        cc.hi |= tmp.hi;
    }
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

        // Reserve space for trailing AnchorTextEnd + Save(1) + Match.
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

        // Detect deterministic text-start anchoring (\A or non-multiline ^ or full_match).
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
            const uint32_t lo = tenzza::string::utf8_case::LookupUnicodeCase<false>(cp);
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
        // Build right-nested alternation chain cleanly using contiguous fragments.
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
        if (c >= 0x80u) return false; // non-ASCII inside [...] fails closed
        if (c != static_cast<uint8_t>('\\')) {
            byte_out = c;
            return true;
        }
        if (pos_ >= len_) return false;
        const uint8_t e = pat_[pos_++];
        switch (e) {
        case 'd':
        case 'D':
        case 'w':
        case 'W':
        case 's':
        case 'S':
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
            // Fail closed on backreferences, \p/\P, anchors, or unknown letter escapes.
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
        ++pos_; // consume '['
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
                if (cid < 0) return false;
                if (!EmitSimple(kNfaOpClass, static_cast<uint32_t>(cid), 0u)) return false;
                out_f = Frag{start, static_cast<uint16_t>(out_.num_insts), true};
                return true;
            }
            first = false;
            // Check POSIX class [:name:]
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
                ++pos_; // consume '-'
                uint8_t b1 = 0u;
                bool is_predef1 = false;
                char pch1 = 0;
                if (!ParseClassAtom(b1, is_predef1, pch1) || is_predef1 || b1 < b0) return false;
                NfaClassSetRange(cc, b0, b1, icase_);
            } else {
                NfaClassSetBit(cc, b0, icase_);
            }
        }
        return false; // unclosed '['
    }

    bool ParseGroup(Frag &out_f) {
        if (depth_ >= kNfaMaxParenDepth) return false;
        ++depth_;
        ++pos_; // consume '('
        const bool saved_icase = icase_;
        const bool saved_dotall = dotall_;
        const bool saved_multiline = multiline_;
        const bool saved_ignore_ws = ignore_ws_;
        const bool saved_ungreedy = ungreedy_;

        if (pos_ < len_ && pat_[pos_] == static_cast<uint8_t>('?')) {
            ++pos_;
            if (pos_ >= len_) {
                --depth_;
                return false;
            }
            const uint8_t tag = pat_[pos_];
            // Fail closed on lookaround (?= / (?! / (?<= / (?<!) and atomic (?>).
            if (tag == '=' || tag == '!' || tag == '<' || tag == '>') {
                --depth_;
                return false;
            }
            if (tag == ':') {
                ++pos_;
                Frag body{};
                const bool ok = ParseAlt(body);
                SkipIgnorableWs();
                const bool closed = ok && pos_ < len_ && pat_[pos_] == static_cast<uint8_t>(')');
                if (closed) ++pos_;
                icase_ = saved_icase;
                dotall_ = saved_dotall;
                multiline_ = saved_multiline;
                ignore_ws_ = saved_ignore_ws;
                ungreedy_ = saved_ungreedy;
                --depth_;
                if (!closed) return false;
                out_f = Frag{body.start, body.end, true};
                return true;
            }
            // Inline flags (?imsxU-imsxU) or scoped (?imsxU-imsxU:...)
            bool clearing = false;
            bool saw_flag = false;
            bool n_icase = icase_;
            bool n_dotall = dotall_;
            bool n_multiline = multiline_;
            bool n_ignore_ws = ignore_ws_;
            bool n_ungreedy = ungreedy_;
            while (pos_ < len_) {
                const uint8_t fc = pat_[pos_];
                if (fc == static_cast<uint8_t>(')') || fc == static_cast<uint8_t>(':')) break;
                if (fc == static_cast<uint8_t>('-')) {
                    if (clearing) {
                        --depth_;
                        return false;
                    }
                    clearing = true;
                    ++pos_;
                    continue;
                }
                if (fc == 'i') n_icase = !clearing;
                else if (fc == 's') n_dotall = !clearing;
                else if (fc == 'm') n_multiline = !clearing;
                else if (fc == 'x') n_ignore_ws = !clearing;
                else if (fc == 'U') n_ungreedy = !clearing;
                else {
                    --depth_;
                    return false;
                }
                saw_flag = true;
                ++pos_;
            }
            if (!saw_flag || pos_ >= len_) {
                --depth_;
                return false;
            }
            if (pat_[pos_] == static_cast<uint8_t>(')')) {
                ++pos_;
                icase_ = n_icase;
                dotall_ = n_dotall;
                multiline_ = n_multiline;
                ignore_ws_ = n_ignore_ws;
                ungreedy_ = n_ungreedy;
                --depth_;
                out_f = Frag{static_cast<uint16_t>(out_.num_insts),
                             static_cast<uint16_t>(out_.num_insts), false};
                return true;
            }
            // Scoped (?flags:expr)
            ++pos_; // consume ':'
            icase_ = n_icase;
            dotall_ = n_dotall;
            multiline_ = n_multiline;
            ignore_ws_ = n_ignore_ws;
            ungreedy_ = n_ungreedy;
            Frag body{};
            const bool ok = ParseAlt(body);
            SkipIgnorableWs();
            const bool closed = ok && pos_ < len_ && pat_[pos_] == static_cast<uint8_t>(')');
            if (closed) ++pos_;
            icase_ = saved_icase;
            dotall_ = saved_dotall;
            multiline_ = saved_multiline;
            ignore_ws_ = saved_ignore_ws;
            ungreedy_ = saved_ungreedy;
            --depth_;
            if (!closed) return false;
            out_f = Frag{body.start, body.end, true};
            return true;
        }

        // Capturing group (...)
        if (num_groups_ >= kNfaMaxGroups) {
            --depth_;
            return false;
        }
        const uint32_t gid = ++num_groups_;
        const uint16_t start = static_cast<uint16_t>(out_.num_insts);
        const uint8_t pair = (emit_saves_ && gid <= kNfaMaxGroups) ? group_slot_map_[gid] : 0xFFu;
        if (pair != 0xFFu) {
            if (!EmitSimple(kNfaOpSave, 0u, static_cast<uint8_t>(pair * 2u))) {
                --depth_;
                return false;
            }
        }
        Frag body{};
        const bool ok = ParseAlt(body);
        SkipIgnorableWs();
        const bool closed = ok && pos_ < len_ && pat_[pos_] == static_cast<uint8_t>(')');
        if (closed) ++pos_;
        icase_ = saved_icase;
        dotall_ = saved_dotall;
        multiline_ = saved_multiline;
        ignore_ws_ = saved_ignore_ws;
        ungreedy_ = saved_ungreedy;
        --depth_;
        if (!closed) return false;
        if (pair != 0xFFu) {
            if (!EmitSimple(kNfaOpSave, 0u, static_cast<uint8_t>(pair * 2u + 1u))) return false;
        }
        out_f = Frag{start, static_cast<uint16_t>(out_.num_insts), true};
        return true;
    }

    bool ParseAtom(Frag &out_f) {
        const uint16_t start = static_cast<uint16_t>(out_.num_insts);
        const uint8_t c = pat_[pos_];
        if (c == '*' || c == '+' || c == '?') return false; // stray quantifier
        if (c == '(') return ParseGroup(out_f);
        if (c == '[') return ParseCharClass(out_f);
        if (c == '.') {
            ++pos_;
            if (!EmitSimple(dotall_ ? kNfaOpAnyNl : kNfaOpAnyNoNl, 0u, 0u)) return false;
            out_f = Frag{start, static_cast<uint16_t>(out_.num_insts), true};
            return true;
        }
        if (c == '^') {
            ++pos_;
            if (!EmitSimple(multiline_ ? kNfaOpAnchorLineStart : kNfaOpAnchorTextStart, 0u, 0u)) {
                return false;
            }
            out_f = Frag{start, static_cast<uint16_t>(out_.num_insts), false};
            return true;
        }
        if (c == '$') {
            ++pos_;
            if (!EmitSimple(multiline_ ? kNfaOpAnchorLineEnd : kNfaOpAnchorTextEnd, 0u, 0u)) {
                return false;
            }
            out_f = Frag{start, static_cast<uint16_t>(out_.num_insts), false};
            return true;
        }
        if (c == '\\') {
            ++pos_;
            if (pos_ >= len_) return false;
            const uint8_t e = pat_[pos_++];
            switch (e) {
            case 'd':
            case 'D':
            case 'w':
            case 'W':
            case 's':
            case 'S': {
                NfaCharClass cc{};
                NfaClassAddPredef(cc, static_cast<char>(e));
                const int32_t cid = InternClass(cc);
                if (cid < 0 || !EmitSimple(kNfaOpClass, static_cast<uint32_t>(cid), 0u)) {
                    return false;
                }
                out_f = Frag{start, static_cast<uint16_t>(out_.num_insts), true};
                return true;
            }
            case 'A':
                if (!EmitSimple(kNfaOpAnchorTextStart, 0u, 0u)) return false;
                out_f = Frag{start, static_cast<uint16_t>(out_.num_insts), false};
                return true;
            case 'z':
                if (!EmitSimple(kNfaOpAnchorTextEnd, 0u, 0u)) return false;
                out_f = Frag{start, static_cast<uint16_t>(out_.num_insts), false};
                return true;
            case 'b':
                if (!EmitSimple(kNfaOpWordBoundary, 0u, 0u)) return false;
                out_f = Frag{start, static_cast<uint16_t>(out_.num_insts), false};
                return true;
            case 'B':
                if (!EmitSimple(kNfaOpNotWordBoundary, 0u, 0u)) return false;
                out_f = Frag{start, static_cast<uint16_t>(out_.num_insts), false};
                return true;
            case 'n':
                if (!EmitCodepointLit('\n')) return false;
                out_f = Frag{start, static_cast<uint16_t>(out_.num_insts), true};
                return true;
            case 'r':
                if (!EmitCodepointLit('\r')) return false;
                out_f = Frag{start, static_cast<uint16_t>(out_.num_insts), true};
                return true;
            case 't':
                if (!EmitCodepointLit('\t')) return false;
                out_f = Frag{start, static_cast<uint16_t>(out_.num_insts), true};
                return true;
            case 'f':
                if (!EmitCodepointLit('\f')) return false;
                out_f = Frag{start, static_cast<uint16_t>(out_.num_insts), true};
                return true;
            case 'v':
                if (!EmitCodepointLit('\v')) return false;
                out_f = Frag{start, static_cast<uint16_t>(out_.num_insts), true};
                return true;
            case 'a':
                if (!EmitCodepointLit('\a')) return false;
                out_f = Frag{start, static_cast<uint16_t>(out_.num_insts), true};
                return true;
            case 'x': {
                uint32_t cp = 0u;
                if (!ParseHexEscape(cp) || !EmitCodepointLit(cp)) return false;
                out_f = Frag{start, static_cast<uint16_t>(out_.num_insts), true};
                return true;
            }
            default:
                // Fail closed on backreferences \1..\9, \0, Unicode \p/\P, or unknown letter escapes.
                if ((e >= '0' && e <= '9') || (e >= 'a' && e <= 'z') || (e >= 'A' && e <= 'Z') ||
                    e >= 0x80u) {
                    return false;
                }
                if (!EmitCodepointLit(static_cast<uint32_t>(e))) return false;
                out_f = Frag{start, static_cast<uint16_t>(out_.num_insts), true};
                return true;
            }
        }
        uint32_t cp = 0u;
        uint32_t step = 0u;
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
            return true; // literal '{' (RE2 rule)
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
        uint32_t rep_min = 1u;
        uint32_t rep_max = 1u;
        bool rep_unbounded = false;
        bool is_brace = false;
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

        // Reject double quantifiers (e.g. a**, a++).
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

        // Bounded repetition {m}, {m,}, {m,n}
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
        // rep_min >= 1: copy #1 is already at [orig_s, orig_e).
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

// Unified host validator + compiler shared by tenzza_string_regex_nfa_validate & _eval.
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

// ---------------------------------------------------------------------------
// Device/Host Bounded-State Thompson Bitset NFA & Leftmost-First PikeVM
// ---------------------------------------------------------------------------

TENZZA_NFA_HD bool NfaCheckZeroWidth(uint8_t op, const uint8_t *text, uint32_t len, uint32_t pos) {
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

TENZZA_NFA_HD bool NfaInstMatchesCp(const NfaProgramDev &prog, const NfaInst &ins, uint32_t cp) {
    switch (ins.op) {
    case kNfaOpByte:
        return cp == ins.arg;
    case kNfaOpByteIcase:
        return (cp < 0x80u) && (NfaAsciiLower(static_cast<uint8_t>(cp)) ==
                                static_cast<uint8_t>(ins.arg));
    case kNfaOpUtf8Lit:
        return cp == ins.arg;
    case kNfaOpUtf8LitIcase:
        return (cp == ins.arg) ||
               (tenzza::string::utf8_case::LookupUnicodeCase<false>(cp) == ins.arg);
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

TENZZA_NFA_HD void NfaBitsetAddClosure(const NfaProgramDev &prog, uint64_t state[4],
                                       uint32_t entry_pc, const uint8_t *text, uint32_t len,
                                       uint32_t pos) {
    uint64_t vis[4] = {state[0], state[1], state[2], state[3]};
    uint16_t stk[kNfaMaxInsts];
    uint32_t sp = 0u;
    if (entry_pc < prog.num_insts) {
        const uint64_t b = 1ULL << (entry_pc & 63u);
        if ((vis[entry_pc >> 6u] & b) == 0ULL) {
            vis[entry_pc >> 6u] |= b;
            stk[sp++] = static_cast<uint16_t>(entry_pc);
        }
    }
    while (sp > 0u) {
        const uint32_t pc = static_cast<uint32_t>(stk[--sp]);
        const NfaInst &ins = prog.insts[pc];
        switch (ins.op) {
        case kNfaOpJmp:
        case kNfaOpSave:
            if (ins.out0 < prog.num_insts) {
                const uint64_t b = 1ULL << (ins.out0 & 63u);
                if ((vis[ins.out0 >> 6u] & b) == 0ULL) {
                    vis[ins.out0 >> 6u] |= b;
                    if (sp < kNfaMaxInsts) stk[sp++] = ins.out0;
                }
            }
            break;
        case kNfaOpSplit: {
            const uint16_t t[2] = {ins.out1, ins.out0};
            for (uint32_t i = 0u; i < 2u; ++i) {
                const uint32_t v = static_cast<uint32_t>(t[i]);
                if (v < prog.num_insts) {
                    const uint64_t b = 1ULL << (v & 63u);
                    if ((vis[v >> 6u] & b) == 0ULL) {
                        vis[v >> 6u] |= b;
                        if (sp < kNfaMaxInsts) stk[sp++] = static_cast<uint16_t>(v);
                    }
                }
            }
            break;
        }
        case kNfaOpAnchorTextStart:
        case kNfaOpAnchorTextEnd:
        case kNfaOpAnchorLineStart:
        case kNfaOpAnchorLineEnd:
        case kNfaOpWordBoundary:
        case kNfaOpNotWordBoundary:
            if (NfaCheckZeroWidth(ins.op, text, len, pos) && ins.out0 < prog.num_insts) {
                const uint64_t b = 1ULL << (ins.out0 & 63u);
                if ((vis[ins.out0 >> 6u] & b) == 0ULL) {
                    vis[ins.out0 >> 6u] |= b;
                    if (sp < kNfaMaxInsts) stk[sp++] = ins.out0;
                }
            }
            break;
        default:
            state[pc >> 6u] |= (1ULL << (pc & 63u));
            break;
        }
    }
}

// Fast 256-bit register-only Thompson NFA for REGEXP_MATCHES / REGEXP_FULL_MATCH.
TENZZA_NFA_HD bool EvalNfaBoolDev(const NfaProgramDev &prog, const uint8_t *text, uint32_t len) {
    if (!SwarPrefilterMayMatchDev(prog.prefilter, text, len, 0u)) return false;
    uint32_t pos = SwarFindFirstMatchStartDev(prog.prefilter, text, len, 0u);
    if (pos > len) return false;

    const bool anchored = (prog.full_match != 0u) || (prog.anchored_start != 0u);
    if (anchored && pos > 0u) return false;

    uint64_t curr[4]{};
    const uint32_t m_word = prog.match_pc >> 6u;
    const uint64_t m_bit = 1ULL << (prog.match_pc & 63u);

    while (pos <= len) {
        if (pos == 0u || !anchored) {
            if ((curr[0] | curr[1] | curr[2] | curr[3]) == 0ULL &&
                prog.prefilter.is_match_start != 0u) {
                pos = SwarFindFirstMatchStartDev(prog.prefilter, text, len, pos);
                if (pos > len) return false;
            }
            NfaBitsetAddClosure(prog, curr, prog.start_pc, text, len, pos);
        }
        if ((curr[m_word] & m_bit) != 0ULL) return true;
        if (pos == len) break;

        uint32_t cp = 0u;
        uint32_t step = 1u;
        NfaDecodeUtf8Next(text, len, pos, cp, step);
        const uint32_t next_pos = pos + step;

        uint64_t next[4]{};
        for (uint32_t w = 0u; w < 4u; ++w) {
            uint64_t bits = curr[w];
            while (bits != 0ULL) {
                const uint32_t b = SwarCtz64(bits);
                bits &= (bits - 1ULL);
                const uint32_t pc = (w << 6u) + b;
                const NfaInst &ins = prog.insts[pc];
                if (NfaInstMatchesCp(prog, ins, cp)) {
                    NfaBitsetAddClosure(prog, next, ins.out0, text, len, next_pos);
                }
            }
        }
        curr[0] = next[0];
        curr[1] = next[1];
        curr[2] = next[2];
        curr[3] = next[3];
        pos = next_pos;
        if (anchored && (curr[0] | curr[1] | curr[2] | curr[3]) == 0ULL) return false;
    }
    return false;
}

template <uint32_t MaxSlots>
struct NfaPikeThread {
    uint16_t pc;
    uint16_t _pad;
    int32_t cap[MaxSlots];
};

template <uint32_t MaxSlots, uint32_t MaxThreads>
TENZZA_NFA_HD void PikeAddThread(const NfaProgramDev &prog, NfaPikeThread<MaxSlots> *list,
                                 uint32_t &list_n, uint64_t vis[4], uint32_t entry_pc,
                                 const int32_t init_cap[MaxSlots], const uint8_t *text,
                                 uint32_t len, uint32_t pos, bool &overflow_out) {
    constexpr uint16_t kUndoBit = 0x8000u;
    uint16_t stk[512];
    int32_t undo_vals[kNfaMaxInsts];
    uint32_t sp = 0u;
    uint32_t up = 0u;
    int32_t work_cap[MaxSlots];
    for (uint32_t k = 0u; k < MaxSlots; ++k) work_cap[k] = init_cap[k];

    stk[sp++] = static_cast<uint16_t>(entry_pc);
    while (sp > 0u) {
        const uint16_t tok = stk[--sp];
        if ((tok & kUndoBit) != 0u) {
            const uint32_t slot = static_cast<uint32_t>(tok & 0xFFu);
            if (up > 0u && slot < MaxSlots) work_cap[slot] = undo_vals[--up];
            continue;
        }
        const uint32_t pc = static_cast<uint32_t>(tok);
        if (pc >= prog.num_insts) continue;
        const uint64_t bit = 1ULL << (pc & 63u);
        if ((vis[pc >> 6u] & bit) != 0ULL) continue;
        vis[pc >> 6u] |= bit;

        const NfaInst &ins = prog.insts[pc];
        switch (ins.op) {
        case kNfaOpJmp:
            if (sp < 512u) stk[sp++] = ins.out0;
            break;
        case kNfaOpSplit:
            if (sp + 2u <= 512u) {
                stk[sp++] = ins.out1;
                stk[sp++] = ins.out0;
            }
            break;
        case kNfaOpSave:
            if (ins.slot < MaxSlots) {
                if (sp + 2u <= 512u && up < kNfaMaxInsts) {
                    undo_vals[up++] = work_cap[ins.slot];
                    stk[sp++] = static_cast<uint16_t>(kUndoBit | ins.slot);
                    work_cap[ins.slot] = static_cast<int32_t>(pos);
                    stk[sp++] = ins.out0;
                }
            } else if (sp < 512u) {
                stk[sp++] = ins.out0;
            }
            break;
        case kNfaOpAnchorTextStart:
        case kNfaOpAnchorTextEnd:
        case kNfaOpAnchorLineStart:
        case kNfaOpAnchorLineEnd:
        case kNfaOpWordBoundary:
        case kNfaOpNotWordBoundary:
            if (NfaCheckZeroWidth(ins.op, text, len, pos) && sp < 512u) {
                stk[sp++] = ins.out0;
            }
            break;
        default:
            if (list_n >= MaxThreads) {
                overflow_out = true;
                return;
            }
            list[list_n].pc = static_cast<uint16_t>(pc);
            for (uint32_t k = 0u; k < MaxSlots; ++k) list[list_n].cap[k] = work_cap[k];
            ++list_n;
            break;
        }
    }
}

// Leftmost-first bounded-state PikeVM finding the first match at or after search_start.
template <uint32_t MaxSlots, uint32_t MaxThreads>
TENZZA_NFA_HD bool EvalNfaPikeFindDev(const NfaProgramDev &prog, const uint8_t *text, uint32_t len,
                                      uint32_t search_start, int32_t cap_out[MaxSlots],
                                      bool &overflow_out) {
    overflow_out = false;
    if (search_start > len) return false;
    const bool anchored = (prog.full_match != 0u) || (prog.anchored_start != 0u);
    if (anchored && search_start > 0u) return false;
    if (!SwarPrefilterMayMatchDev(prog.prefilter, text, len, search_start)) return false;

    uint32_t pos = SwarFindFirstMatchStartDev(prog.prefilter, text, len, search_start);
    if (pos > len) return false;
    if (anchored && pos > 0u) return false;

    NfaPikeThread<MaxSlots> bufs[2][MaxThreads];
    uint32_t cur_idx = 0u;
    uint32_t curr_n = 0u;
    uint64_t vis_curr[4]{};
    bool best_matched = false;
    int32_t best_cap[MaxSlots];
    int32_t init_cap[MaxSlots];
    for (uint32_t k = 0u; k < MaxSlots; ++k) {
        best_cap[k] = -1;
        init_cap[k] = -1;
    }

    while (pos <= len) {
        if (!best_matched && (pos == 0u || !anchored)) {
            if (curr_n == 0u && prog.prefilter.is_match_start != 0u) {
                pos = SwarFindFirstMatchStartDev(prog.prefilter, text, len, pos);
                if (pos > len) break;
            }
            PikeAddThread<MaxSlots, MaxThreads>(prog, bufs[cur_idx], curr_n, vis_curr,
                                                prog.start_pc, init_cap, text, len, pos,
                                                overflow_out);
            if (overflow_out) return false;
        }

        if (curr_n == 0u) {
            if (best_matched || anchored || pos == len) break;
            vis_curr[0] = vis_curr[1] = vis_curr[2] = vis_curr[3] = 0ULL;
            uint32_t skip_cp = 0u;
            uint32_t skip_step = 1u;
            NfaDecodeUtf8Next(text, len, pos, skip_cp, skip_step);
            pos += skip_step;
            continue;
        }

        const uint32_t nxt_idx = cur_idx ^ 1u;
        uint32_t next_n = 0u;
        uint64_t vis_next[4]{};
        uint32_t cp = 0u;
        uint32_t step = 1u;
        if (pos < len) NfaDecodeUtf8Next(text, len, pos, cp, step);
        const uint32_t next_pos = pos + step;

        for (uint32_t ti = 0u; ti < curr_n; ++ti) {
            const NfaPikeThread<MaxSlots> &th = bufs[cur_idx][ti];
            const NfaInst &ins = prog.insts[th.pc];
            if (ins.op == kNfaOpMatch) {
                best_matched = true;
                for (uint32_t k = 0u; k < MaxSlots; ++k) best_cap[k] = th.cap[k];
                break; // Prune all lower-priority threads in curr.
            }
            if (pos < len && NfaInstMatchesCp(prog, ins, cp)) {
                PikeAddThread<MaxSlots, MaxThreads>(prog, bufs[nxt_idx], next_n, vis_next, ins.out0,
                                                    th.cap, text, len, next_pos, overflow_out);
                if (overflow_out) return false;
            }
        }

        cur_idx = nxt_idx;
        curr_n = next_n;
        vis_curr[0] = vis_next[0];
        vis_curr[1] = vis_next[1];
        vis_curr[2] = vis_next[2];
        vis_curr[3] = vis_next[3];

        if (pos == len) break;
        pos = next_pos;
    }

    if (best_matched) {
        for (uint32_t k = 0u; k < MaxSlots; ++k) cap_out[k] = best_cap[k];
        return true;
    }
    return false;
}

// Evaluates REGEXP_REPLACE (single or 'g' global, exact RE2::GlobalReplace empty-match semantics).
// When WriteOut == false, measures exact output byte length (and UTF-8 cp length when CountUtf8).
// When WriteOut == true, writes replaced bytes directly into dst_out.
template <bool WriteOut, bool CountUtf8, uint32_t MaxSlots, uint32_t MaxThreads>
TENZZA_NFA_HD bool EvalNfaReplaceCoreDev(const NfaProgramDev &prog, const NfaRewriteDev &rew,
                                         const uint8_t *text, uint32_t len, uint8_t *dst_out,
                                         uint64_t &out_len_or_cps, bool &unsup_out) {
    unsup_out = false;
    out_len_or_cps = 0ULL;
    uint32_t out_pos = 0u;

    auto emit_bytes = [&](const uint8_t *src, uint32_t n) {
        if (n == 0u) return;
        if constexpr (WriteOut) {
            for (uint32_t i = 0u; i < n; ++i) dst_out[out_pos + i] = src[i];
            out_pos += n;
        } else if constexpr (CountUtf8) {
            out_len_or_cps += static_cast<uint64_t>(NfaCountUtf8Cps(src, n));
        } else {
            out_len_or_cps += static_cast<uint64_t>(n);
        }
    };

    if (!SwarPrefilterMayMatchDev(prog.prefilter, text, len, 0u)) {
        emit_bytes(text, len);
        if constexpr (WriteOut) out_len_or_cps = static_cast<uint64_t>(out_pos);
        return true;
    }

    uint32_t p = 0u;
    uint32_t last_end = kNfaNoLastEnd;
    int32_t cap[MaxSlots];

    while (p <= len) {
        bool ovf = false;
        const bool found =
            EvalNfaPikeFindDev<MaxSlots, MaxThreads>(prog, text, len, p, cap, ovf);
        if (ovf) {
            unsup_out = true;
            return false;
        }
        if (!found) break;

        const uint32_t m0 = (cap[0] >= 0) ? static_cast<uint32_t>(cap[0]) : p;
        const uint32_t m1 = (cap[1] >= 0) ? static_cast<uint32_t>(cap[1]) : m0;
        if (p < m0) emit_bytes(text + p, m0 - p);

        if (m0 == last_end && m0 == m1) {
            // Exact RE2::GlobalReplace rule: disallow empty match immediately at last_end.
            if (p < len) {
                uint32_t skip_cp = 0u;
                uint32_t skip_step = 1u;
                NfaDecodeUtf8Next(text, len, p, skip_cp, skip_step);
                emit_bytes(text + p, skip_step);
                p += skip_step;
                continue;
            }
            break;
        }

        // Emit rewrite template pieces (\0..\9, \&, literals).
        if constexpr (!WriteOut && !CountUtf8) {
            out_len_or_cps += static_cast<uint64_t>(rew.lit_total_bytes);
            if (rew.has_group_ref != 0u) {
                for (uint32_t pi = 0u; pi < rew.num_pieces; ++pi) {
                    const NfaRewritePiece &pc = rew.pieces[pi];
                    if (pc.is_group != 0u) {
                        const uint32_t s_idx = static_cast<uint32_t>(pc.slot_pair) * 2u;
                        if (s_idx + 1u < MaxSlots && cap[s_idx] >= 0 && cap[s_idx + 1u] >= cap[s_idx]) {
                            out_len_or_cps += static_cast<uint64_t>(cap[s_idx + 1u] - cap[s_idx]);
                        }
                    }
                }
            }
        } else if constexpr (!WriteOut && CountUtf8) {
            out_len_or_cps += static_cast<uint64_t>(rew.lit_total_cps);
            if (rew.has_group_ref != 0u) {
                for (uint32_t pi = 0u; pi < rew.num_pieces; ++pi) {
                    const NfaRewritePiece &pc = rew.pieces[pi];
                    if (pc.is_group != 0u) {
                        const uint32_t s_idx = static_cast<uint32_t>(pc.slot_pair) * 2u;
                        if (s_idx + 1u < MaxSlots && cap[s_idx] >= 0 && cap[s_idx + 1u] >= cap[s_idx]) {
                            out_len_or_cps += static_cast<uint64_t>(
                                NfaCountUtf8Cps(text + cap[s_idx],
                                                static_cast<uint32_t>(cap[s_idx + 1u] - cap[s_idx])));
                        }
                    }
                }
            }
        } else {
            for (uint32_t pi = 0u; pi < rew.num_pieces; ++pi) {
                const NfaRewritePiece &pc = rew.pieces[pi];
                if (pc.is_group == 0u) {
                    emit_bytes(rew.lit_buf + pc.lit_off, pc.lit_len);
                } else {
                    const uint32_t s_idx = static_cast<uint32_t>(pc.slot_pair) * 2u;
                    if (s_idx + 1u < MaxSlots && cap[s_idx] >= 0 && cap[s_idx + 1u] >= cap[s_idx]) {
                        emit_bytes(text + cap[s_idx],
                                   static_cast<uint32_t>(cap[s_idx + 1u] - cap[s_idx]));
                    }
                }
            }
        }

        p = m1;
        last_end = m1;
        if (rew.global_replace == 0u) break;
    }

    if (p < len) emit_bytes(text + p, len - p);
    if constexpr (WriteOut) out_len_or_cps = static_cast<uint64_t>(out_pos);
    return true;
}

// Internal entry point supporting contiguous row slices and fused LENGTH(REGEXP_REPLACE) modes
// for string_extended_ops.hip fallback integration (implemented in regex_nfa.hip).
int32_t EvalRegexNfaInternal(const TenzzaColumnView *src_col, const TenzzaRegexNfaSpec *spec,
                             uint64_t slice_row_offset, uint64_t slice_row_count,
                             uint32_t replace_out_mode, TenzzaColumnView *dst_out,
                             int32_t device_id);

} // namespace tenzza::string::nfa
