// SPDX-License-Identifier: Apache-2.0
// Bounded Thompson-NFA & RE2-Exact PikeVM GPU Regex Engine (MATCHES, FULL_MATCH, EXTRACT,
// and General REGEXP_REPLACE with \0..\9 capture rewrites, 'g' global replace, and O(|dict|)
// LocalDict/GlobalDict pushdown). Portable across NVIDIA CUDA & AMD ROCm HIP (wave32/wave64 safe).
#pragma once

#include "string_engine/string_dict_ops.hpp"

#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

namespace tqex_string_ext {

constexpr uint32_t kRegexMaxStates = 128u;
constexpr uint32_t kRegexMaxClasses = 32u;
constexpr uint32_t kRegexMaxPikeThreads = 64u;
constexpr uint32_t kRegexMaxGroups = 9u;
constexpr uint32_t kRegexMaxRepeatBound = 32u;
constexpr uint32_t kRegexNoCap = 0xFFFFFFFFu;
constexpr uint32_t kRegexMaxRewriteTokens = 64u;
constexpr uint32_t kRegexMaxRewriteLitBytes = 256u;

enum RegexOp : uint8_t {
    RX_CHAR = 0u,
    RX_UTF8_LIT = 1u,
    RX_ANY = 2u,
    RX_CLASS = 3u,
    RX_ANCHOR_START = 4u,
    RX_ANCHOR_END = 5u,
    RX_SPLIT = 6u,
    RX_JMP = 7u,
    RX_SAVE = 8u,
    RX_MATCH = 9u,
};

struct RegexInst {
    uint8_t op = RX_MATCH;
    uint8_t out1 = 0u;
    uint8_t out2 = 0u;
    uint8_t slot = 0u;
    uint32_t arg = 0u; // byte literal, UTF-8 cp, or class index
};

struct RegexCharClass {
    uint64_t lo = 0ULL; // ASCII 0..63
    uint64_t hi = 0ULL; // ASCII 64..127
    uint8_t match_non_ascii = 0u;
    uint8_t _pad[7]{};
};

struct RegexProgramDev {
    uint32_t num_insts = 0u;
    uint32_t num_classes = 0u;
    uint32_t start_pc = 0u;
    uint32_t accept_pc = 0u;
    uint32_t num_groups = 0u;
    uint8_t case_insensitive = 0u;
    uint8_t dotall = 0u;
    uint8_t anchored_start = 0u;
    uint8_t full_match = 0u;
    RegexInst insts[kRegexMaxStates]{};
    RegexCharClass classes[kRegexMaxClasses]{};
};

struct RegexRewriteToken {
    uint8_t is_group = 0u; // 0 = literal span in lit_buf, 1 = capture slot pair index
    uint8_t slot_pair = 0u;
    uint16_t lit_off = 0u;
    uint16_t lit_len = 0u;
    uint16_t _pad = 0u;
};

struct RegexRewriteDev {
    uint32_t num_tokens = 0u;
    uint32_t num_cap_pairs = 1u; // always includes group 0 at pair 0
    uint8_t global_replace = 0u;
    uint8_t _pad[3]{};
    RegexRewriteToken tokens[kRegexMaxRewriteTokens]{};
    uint8_t lit_buf[kRegexMaxRewriteLitBytes]{};
};

__host__ __device__ __forceinline__ uint8_t RxAsciiLower(uint8_t c) {
    return (c >= static_cast<uint8_t>('A') && c <= static_cast<uint8_t>('Z'))
               ? static_cast<uint8_t>(c | 0x20u)
               : c;
}

inline void ClassSetBit(RegexCharClass &cc, uint8_t c, bool ci) {
    auto set1 = [&](uint8_t b) {
        if (b < 64u) cc.lo |= (1ULL << b);
        else if (b < 128u) cc.hi |= (1ULL << (b - 64u));
    };
    set1(c);
    if (ci) {
        if (c >= 'a' && c <= 'z') set1(static_cast<uint8_t>(c ^ 0x20u));
        else if (c >= 'A' && c <= 'Z') set1(static_cast<uint8_t>(c | 0x20u));
    }
}

inline void ClassSetRange(RegexCharClass &cc, uint8_t a, uint8_t b, bool ci) {
    for (uint32_t c = a; c <= b; ++c) ClassSetBit(cc, static_cast<uint8_t>(c), ci);
}

inline void ClassAddPredef(RegexCharClass &cc, char esc) {
    RegexCharClass tmp{};
    if (esc == 'd' || esc == 'D') {
        ClassSetRange(tmp, '0', '9', false);
    } else if (esc == 'w' || esc == 'W') {
        ClassSetRange(tmp, '0', '9', false);
        ClassSetRange(tmp, 'A', 'Z', false);
        ClassSetRange(tmp, 'a', 'z', false);
        ClassSetBit(tmp, '_', false);
    } else if (esc == 's' || esc == 'S') {
        // Exact RE2 / DuckDB 1.3.0 \s: \t, \n, \f, \r, ' ' (excludes \v).
        ClassSetBit(tmp, '\t', false);
        ClassSetBit(tmp, '\n', false);
        ClassSetBit(tmp, '\f', false);
        ClassSetBit(tmp, '\r', false);
        ClassSetBit(tmp, ' ', false);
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

// Parses RE2 rewrite string into compact literal/capture tokens and group->slot_pair map.
// Group 0 is always mapped to pair 0 (slots 0..1) so match bounds [m0, m1) are always tracked.
inline bool ParseRegexRewriteHost(const uint8_t *rew, uint32_t rew_len, bool global_replace,
                                  RegexRewriteDev &out_rew, uint8_t group_slot_map[kRegexMaxGroups + 1u],
                                  uint32_t &max_group_ref_out) {
    out_rew = RegexRewriteDev{};
    out_rew.global_replace = global_replace ? 1u : 0u;
    out_rew.num_cap_pairs = 1u;
    for (uint32_t g = 0u; g <= kRegexMaxGroups; ++g) group_slot_map[g] = 0xFFu;
    group_slot_map[0] = 0u;
    max_group_ref_out = 0u;

    uint32_t lit_pos = 0u;
    uint32_t cur_lit_start = 0u;
    uint32_t cur_lit_len = 0u;

    auto flush_lit = [&]() -> bool {
        if (cur_lit_len == 0u) return true;
        if (out_rew.num_tokens >= kRegexMaxRewriteTokens) return false;
        RegexRewriteToken tok{};
        tok.is_group = 0u;
        tok.lit_off = static_cast<uint16_t>(cur_lit_start);
        tok.lit_len = static_cast<uint16_t>(cur_lit_len);
        out_rew.tokens[out_rew.num_tokens++] = tok;
        cur_lit_start = lit_pos;
        cur_lit_len = 0u;
        return true;
    };

    for (uint32_t i = 0u; i < rew_len;) {
        const uint8_t c = rew[i];
        if (c == static_cast<uint8_t>('\\')) {
            if (i + 1u >= rew_len) return false; // trailing lone backslash
            const uint8_t nxt = rew[i + 1u];
            if (nxt == static_cast<uint8_t>('\\')) {
                if (lit_pos >= kRegexMaxRewriteLitBytes) return false;
                out_rew.lit_buf[lit_pos++] = static_cast<uint8_t>('\\');
                ++cur_lit_len;
                i += 2u;
                continue;
            }
            if (nxt >= static_cast<uint8_t>('0') && nxt <= static_cast<uint8_t>('9')) {
                if (!flush_lit()) return false;
                const uint32_t gid = static_cast<uint32_t>(nxt - static_cast<uint8_t>('0'));
                if (gid > max_group_ref_out) max_group_ref_out = gid;
                uint8_t sp = group_slot_map[gid];
                if (sp == 0xFFu) {
                    if (out_rew.num_cap_pairs >= (kRegexMaxGroups + 1u)) return false;
                    sp = static_cast<uint8_t>(out_rew.num_cap_pairs++);
                    group_slot_map[gid] = sp;
                }
                if (out_rew.num_tokens >= kRegexMaxRewriteTokens) return false;
                RegexRewriteToken tok{};
                tok.is_group = 1u;
                tok.slot_pair = sp;
                out_rew.tokens[out_rew.num_tokens++] = tok;
                i += 2u;
                continue;
            }
            return false; // unknown escape (e.g. \g<...>, \n) -> fail closed
        }
        if (lit_pos >= kRegexMaxRewriteLitBytes) return false;
        out_rew.lit_buf[lit_pos++] = c;
        ++cur_lit_len;
        ++i;
    }
    return flush_lit();
}

class RegexHostCompiler {
public:
    RegexHostCompiler(const uint8_t *pat, uint32_t len, bool ci, bool dotall, bool extract_mode,
                      int32_t target_group, RegexProgramDev &out)
        : pat_(pat),
          len_(len),
          ci_(ci),
          dotall_(dotall),
          extract_(extract_mode),
          prog_(out) {
        for (uint32_t g = 0u; g <= kRegexMaxGroups; ++g) group_slot_map_[g] = 0xFFu;
        if (extract_mode && target_group >= 0 && target_group <= static_cast<int32_t>(kRegexMaxGroups)) {
            group_slot_map_[static_cast<uint32_t>(target_group)] = 0u;
        }
    }

    RegexHostCompiler(const uint8_t *pat, uint32_t len, bool ci, bool dotall,
                      const uint8_t group_slot_map[kRegexMaxGroups + 1u], RegexProgramDev &out)
        : pat_(pat),
          len_(len),
          ci_(ci),
          dotall_(dotall),
          extract_(true),
          prog_(out) {
        for (uint32_t g = 0u; g <= kRegexMaxGroups; ++g) group_slot_map_[g] = group_slot_map[g];
    }

    bool Compile() {
        prog_ = RegexProgramDev{};
        prog_.case_insensitive = ci_ ? 1u : 0u;
        prog_.dotall = dotall_ ? 1u : 0u;

        // Fail closed on non-ASCII bytes in pattern when case-insensitive 'i' is requested.
        if (ci_) {
            for (uint32_t i = 0u; i < len_; ++i) {
                if (pat_[i] >= 0x80u) return false;
            }
        }

        const bool wrap_g0 = extract_ && (group_slot_map_[0] != 0xFFu);
        const uint8_t g0_slot_s = wrap_g0 ? static_cast<uint8_t>(group_slot_map_[0] * 2u) : 0u;
        const uint8_t g0_slot_e = wrap_g0 ? static_cast<uint8_t>(g0_slot_s + 1u) : 0u;
        uint8_t save0 = 0u;
        if (wrap_g0) {
            if (!Emit(RegexInst{RX_SAVE, 0u, 0u, g0_slot_s, 0u}, save0)) return false;
        }

        Frag body{};
        if (!ParseAlt(body)) return false;
        if (pos_ != len_) return false;

        uint8_t end_pc = 0u;
        if (wrap_g0) {
            uint8_t save1 = 0u;
            if (!Emit(RegexInst{RX_SAVE, 0u, 0u, g0_slot_e, 0u}, save1)) return false;
            if (!Emit(RegexInst{RX_MATCH, 0u, 0u, 0u, 0u}, end_pc)) return false;
            prog_.insts[save1].out1 = end_pc;
            Patch(body.outs, save1);
            prog_.insts[save0].out1 = body.start;
            prog_.start_pc = save0;
        } else {
            if (!Emit(RegexInst{RX_MATCH, 0u, 0u, 0u, 0u}, end_pc)) return false;
            Patch(body.outs, end_pc);
            prog_.start_pc = body.start;
        }
        prog_.accept_pc = end_pc;
        prog_.num_groups = group_counter_;

        // Count consuming + match states for PikeVM bounded thread-list guarantee.
        if (extract_) {
            uint32_t active_cap = 0u;
            for (uint32_t i = 0u; i < prog_.num_insts; ++i) {
                const uint8_t op = prog_.insts[i].op;
                if (op == RX_CHAR || op == RX_UTF8_LIT || op == RX_ANY || op == RX_CLASS ||
                    op == RX_MATCH) {
                    ++active_cap;
                }
            }
            if (active_cap > kRegexMaxPikeThreads) return false;
        }

        // Detect top-level unconditional start anchor '^' for unanchored fast path.
        prog_.anchored_start = (prog_.insts[body.start].op == RX_ANCHOR_START) ? 1u : 0u;
        return true;
    }

private:
    struct OutRef {
        uint8_t pc;
        uint8_t is_out2;
    };
    struct OutList {
        OutRef items[kRegexMaxStates * 2u]{};
        uint32_t count = 0u;
        void Clear() { count = 0u; }
        bool Push(uint8_t pc, uint8_t is_out2) {
            if (count >= kRegexMaxStates * 2u) return false;
            items[count++] = OutRef{pc, is_out2};
            return true;
        }
        bool Append(const OutList &other) {
            if (count + other.count > kRegexMaxStates * 2u) return false;
            for (uint32_t i = 0u; i < other.count; ++i) items[count++] = other.items[i];
            return true;
        }
    };
    struct Frag {
        uint8_t start = 0u;
        uint32_t inst_lo = 0u;
        uint32_t inst_hi = 0u;
        OutList outs{};
    };

    static Frag MakeSingleFrag(uint8_t pc, uint32_t lo, uint32_t hi, uint8_t out_pc,
                               uint8_t is_out2) {
        Frag f{};
        f.start = pc;
        f.inst_lo = lo;
        f.inst_hi = hi;
        f.outs.Push(out_pc, is_out2);
        return f;
    }

    const uint8_t *pat_;
    uint32_t len_;
    uint32_t pos_ = 0u;
    uint32_t depth_ = 0u;
    uint32_t group_counter_ = 0u;
    bool ci_;
    bool dotall_;
    bool extract_;
    uint8_t group_slot_map_[kRegexMaxGroups + 1u]{};
    RegexProgramDev &prog_;

    bool Emit(const RegexInst &inst, uint8_t &pc_out) {
        if (prog_.num_insts >= kRegexMaxStates) return false;
        pc_out = static_cast<uint8_t>(prog_.num_insts);
        prog_.insts[prog_.num_insts++] = inst;
        return true;
    }

    bool AddClass(const RegexCharClass &cc, uint32_t &idx_out) {
        if (prog_.num_classes >= kRegexMaxClasses) return false;
        idx_out = prog_.num_classes;
        prog_.classes[prog_.num_classes++] = cc;
        return true;
    }

    void Patch(const OutList &outs, uint8_t target) {
        for (uint32_t i = 0u; i < outs.count; ++i) {
            const OutRef &o = outs.items[i];
            if (o.is_out2) prog_.insts[o.pc].out2 = target;
            else prog_.insts[o.pc].out1 = target;
        }
    }

    bool CloneFrag(const Frag &src, Frag &dst) {
        const uint32_t cnt = src.inst_hi - src.inst_lo;
        if (cnt == 0u || prog_.num_insts + cnt > kRegexMaxStates) return false;
        const uint32_t new_lo = prog_.num_insts;
        const int32_t delta = static_cast<int32_t>(new_lo) - static_cast<int32_t>(src.inst_lo);
        for (uint32_t i = 0u; i < cnt; ++i) {
            RegexInst inst = prog_.insts[src.inst_lo + i];
            auto shift = [&](uint8_t &target) {
                if (target >= src.inst_lo && target < src.inst_hi) {
                    target = static_cast<uint8_t>(static_cast<int32_t>(target) + delta);
                }
            };
            if (inst.op == RX_CHAR || inst.op == RX_UTF8_LIT || inst.op == RX_ANY ||
                inst.op == RX_CLASS || inst.op == RX_ANCHOR_START || inst.op == RX_ANCHOR_END ||
                inst.op == RX_JMP || inst.op == RX_SAVE) {
                shift(inst.out1);
            } else if (inst.op == RX_SPLIT) {
                shift(inst.out1);
                shift(inst.out2);
            }
            prog_.insts[prog_.num_insts++] = inst;
        }
        dst.start = static_cast<uint8_t>(static_cast<int32_t>(src.start) + delta);
        dst.inst_lo = new_lo;
        dst.inst_hi = prog_.num_insts;
        dst.outs.Clear();
        for (uint32_t i = 0u; i < src.outs.count; ++i) {
            const OutRef &o = src.outs.items[i];
            const uint8_t npc = static_cast<uint8_t>(static_cast<int32_t>(o.pc) + delta);
            if (!dst.outs.Push(npc, o.is_out2)) return false;
            if (o.is_out2) prog_.insts[npc].out2 = 0u;
            else prog_.insts[npc].out1 = 0u;
        }
        return true;
    }

    bool ParseAlt(Frag &out) {
        if (++depth_ > 32u) return false;
        Frag lhs{};
        if (!ParseConcat(lhs)) return false;
        while (pos_ < len_ && pat_[pos_] == static_cast<uint8_t>('|')) {
            ++pos_;
            Frag rhs{};
            if (!ParseConcat(rhs)) return false;
            uint8_t sp = 0u;
            if (!Emit(RegexInst{RX_SPLIT, lhs.start, rhs.start, 0u, 0u}, sp)) return false;
            Frag combined{};
            combined.start = sp;
            combined.inst_lo = lhs.inst_lo;
            combined.inst_hi = prog_.num_insts;
            combined.outs = lhs.outs;
            if (!combined.outs.Append(rhs.outs)) return false;
            lhs = combined;
        }
        --depth_;
        out = lhs;
        return true;
    }

    bool ParseConcat(Frag &out) {
        bool has_any = false;
        Frag acc{};
        while (pos_ < len_) {
            const uint8_t ch = pat_[pos_];
            if (ch == static_cast<uint8_t>('|') || ch == static_cast<uint8_t>(')')) break;
            Frag item{};
            if (!ParseQuantified(item)) return false;
            if (!has_any) {
                acc = item;
                has_any = true;
            } else {
                Patch(acc.outs, item.start);
                acc.outs = item.outs;
                acc.inst_hi = item.inst_hi;
            }
        }
        if (!has_any) {
            uint8_t j = 0u;
            const uint32_t lo = prog_.num_insts;
            if (!Emit(RegexInst{RX_JMP, 0u, 0u, 0u, 0u}, j)) return false;
            out = MakeSingleFrag(j, lo, prog_.num_insts, j, 0u);
            return true;
        }
        out = acc;
        return true;
    }

    bool ParseQuantified(Frag &out) {
        Frag atom{};
        if (!ParseAtom(atom)) return false;
        if (pos_ >= len_) {
            out = atom;
            return true;
        }
        const uint8_t q = pat_[pos_];
        if (q == static_cast<uint8_t>('*') || q == static_cast<uint8_t>('+') ||
            q == static_cast<uint8_t>('?')) {
            ++pos_;
            bool lazy = false;
            if (pos_ < len_ && pat_[pos_] == static_cast<uint8_t>('?')) {
                lazy = true;
                ++pos_;
            }
            if (pos_ < len_ &&
                (pat_[pos_] == static_cast<uint8_t>('*') ||
                 pat_[pos_] == static_cast<uint8_t>('+') ||
                 pat_[pos_] == static_cast<uint8_t>('?') ||
                 pat_[pos_] == static_cast<uint8_t>('{'))) {
                return false;
            }
            uint8_t sp = 0u;
            if (q == static_cast<uint8_t>('*')) {
                if (!Emit(RegexInst{RX_SPLIT, 0u, 0u, 0u, 0u}, sp)) return false;
                Patch(atom.outs, sp);
                if (!lazy) {
                    prog_.insts[sp].out1 = atom.start;
                    out = MakeSingleFrag(sp, atom.inst_lo, prog_.num_insts, sp, 1u);
                } else {
                    prog_.insts[sp].out2 = atom.start;
                    out = MakeSingleFrag(sp, atom.inst_lo, prog_.num_insts, sp, 0u);
                }
                return true;
            }
            if (q == static_cast<uint8_t>('+')) {
                if (!Emit(RegexInst{RX_SPLIT, 0u, 0u, 0u, 0u}, sp)) return false;
                Patch(atom.outs, sp);
                if (!lazy) {
                    prog_.insts[sp].out1 = atom.start;
                    out = MakeSingleFrag(atom.start, atom.inst_lo, prog_.num_insts, sp, 1u);
                } else {
                    prog_.insts[sp].out2 = atom.start;
                    out = MakeSingleFrag(atom.start, atom.inst_lo, prog_.num_insts, sp, 0u);
                }
                return true;
            }
            if (!Emit(RegexInst{RX_SPLIT, 0u, 0u, 0u, 0u}, sp)) return false;
            out.start = sp;
            out.inst_lo = atom.inst_lo;
            out.inst_hi = prog_.num_insts;
            out.outs = atom.outs;
            if (!lazy) {
                prog_.insts[sp].out1 = atom.start;
                if (!out.outs.Push(sp, 1u)) return false;
            } else {
                prog_.insts[sp].out2 = atom.start;
                if (!out.outs.Push(sp, 0u)) return false;
            }
            return true;
        }
        if (q == static_cast<uint8_t>('{')) {
            ++pos_;
            uint32_t m = 0u, n = 0u;
            bool has_m = false, has_comma = false, has_n = false;
            while (pos_ < len_ && pat_[pos_] >= '0' && pat_[pos_] <= '9') {
                has_m = true;
                m = m * 10u + static_cast<uint32_t>(pat_[pos_] - '0');
                if (m > kRegexMaxRepeatBound) return false;
                ++pos_;
            }
            if (!has_m) return false;
            if (pos_ < len_ && pat_[pos_] == static_cast<uint8_t>(',')) {
                has_comma = true;
                ++pos_;
                while (pos_ < len_ && pat_[pos_] >= '0' && pat_[pos_] <= '9') {
                    has_n = true;
                    n = n * 10u + static_cast<uint32_t>(pat_[pos_] - '0');
                    if (n > kRegexMaxRepeatBound) return false;
                    ++pos_;
                }
            }
            if (pos_ >= len_ || pat_[pos_] != static_cast<uint8_t>('}')) return false;
            ++pos_;
            bool lazy = false;
            if (pos_ < len_ && pat_[pos_] == static_cast<uint8_t>('?')) {
                lazy = true;
                ++pos_;
            }
            if (pos_ < len_ &&
                (pat_[pos_] == static_cast<uint8_t>('*') ||
                 pat_[pos_] == static_cast<uint8_t>('+') ||
                 pat_[pos_] == static_cast<uint8_t>('?') ||
                 pat_[pos_] == static_cast<uint8_t>('{'))) {
                return false;
            }
            if (!has_comma) n = m;
            if (has_comma && has_n && n < m) return false;
            if (m == 0u && has_comma && has_n && n == 0u) {
                uint8_t j = 0u;
                const uint32_t lo = prog_.num_insts;
                if (!Emit(RegexInst{RX_JMP, 0u, 0u, 0u, 0u}, j)) return false;
                out = MakeSingleFrag(j, lo, prog_.num_insts, j, 0u);
                return true;
            }
            const Frag proto = atom;
            bool started = false;
            Frag acc{};
            auto append_frag = [&](const Frag &f) {
                if (!started) {
                    acc = f;
                    started = true;
                } else {
                    Patch(acc.outs, f.start);
                    acc.outs = f.outs;
                    acc.inst_hi = f.inst_hi;
                }
            };
            for (uint32_t i = 0u; i < m; ++i) {
                if (i == 0u) {
                    append_frag(atom);
                } else {
                    Frag c{};
                    if (!CloneFrag(proto, c)) return false;
                    append_frag(c);
                }
            }
            if (has_comma && !has_n) {
                Frag tail{};
                if (m == 0u) tail = atom;
                else if (!CloneFrag(proto, tail)) return false;
                uint8_t sp = 0u;
                if (!Emit(RegexInst{RX_SPLIT, 0u, 0u, 0u, 0u}, sp)) return false;
                Patch(tail.outs, sp);
                Frag star{};
                if (!lazy) {
                    prog_.insts[sp].out1 = tail.start;
                    star = MakeSingleFrag(sp, tail.inst_lo, prog_.num_insts, sp, 1u);
                } else {
                    prog_.insts[sp].out2 = tail.start;
                    star = MakeSingleFrag(sp, tail.inst_lo, prog_.num_insts, sp, 0u);
                }
                append_frag(star);
            } else if (has_comma && has_n) {
                for (uint32_t i = m; i < n; ++i) {
                    Frag opt_body{};
                    if (m == 0u && i == 0u) opt_body = atom;
                    else if (!CloneFrag(proto, opt_body)) return false;
                    uint8_t sp = 0u;
                    if (!Emit(RegexInst{RX_SPLIT, 0u, 0u, 0u, 0u}, sp)) return false;
                    Frag opt{};
                    opt.start = sp;
                    opt.inst_lo = opt_body.inst_lo;
                    opt.inst_hi = prog_.num_insts;
                    opt.outs = opt_body.outs;
                    if (!lazy) {
                        prog_.insts[sp].out1 = opt_body.start;
                        if (!opt.outs.Push(sp, 1u)) return false;
                    } else {
                        prog_.insts[sp].out2 = opt_body.start;
                        if (!opt.outs.Push(sp, 0u)) return false;
                    }
                    append_frag(opt);
                }
            }
            out = acc;
            return true;
        }
        out = atom;
        return true;
    }

    bool ParseAtom(Frag &out) {
        if (pos_ >= len_) return false;
        const uint8_t ch = pat_[pos_];
        const uint32_t lo = prog_.num_insts;
        if (ch == static_cast<uint8_t>('*') || ch == static_cast<uint8_t>('+') ||
            ch == static_cast<uint8_t>('?') || ch == static_cast<uint8_t>('{') ||
            ch == static_cast<uint8_t>(')') || ch == static_cast<uint8_t>('|')) {
            return false;
        }
        if (ch == static_cast<uint8_t>('(')) {
            ++pos_;
            bool capturing = true;
            if (pos_ < len_ && pat_[pos_] == static_cast<uint8_t>('?')) {
                if (pos_ + 1u < len_ && pat_[pos_ + 1u] == static_cast<uint8_t>(':')) {
                    capturing = false;
                    pos_ += 2u;
                } else {
                    return false; // Reject lookarounds & inline flags (?i), (?m), etc.
                }
            }
            uint8_t pair_idx = 0xFFu;
            if (capturing) {
                ++group_counter_;
                if (group_counter_ > kRegexMaxGroups) return false;
                if (extract_) pair_idx = group_slot_map_[group_counter_];
            }
            const bool emit_save = (pair_idx != 0xFFu);
            uint8_t s0 = 0u;
            if (emit_save &&
                !Emit(RegexInst{RX_SAVE, 0u, 0u, static_cast<uint8_t>(pair_idx * 2u), 0u}, s0)) {
                return false;
            }
            Frag inner{};
            if (!ParseAlt(inner)) return false;
            if (pos_ >= len_ || pat_[pos_] != static_cast<uint8_t>(')')) return false;
            ++pos_;
            if (emit_save) {
                uint8_t s1 = 0u;
                if (!Emit(RegexInst{RX_SAVE, 0u, 0u, static_cast<uint8_t>(pair_idx * 2u + 1u), 0u},
                          s1)) {
                    return false;
                }
                prog_.insts[s0].out1 = inner.start;
                Patch(inner.outs, s1);
                out = MakeSingleFrag(s0, lo, prog_.num_insts, s1, 0u);
            } else {
                out = inner;
                out.inst_lo = lo;
            }
            return true;
        }
        if (ch == static_cast<uint8_t>('[')) return ParseCharClass(out);
        if (ch == static_cast<uint8_t>('^')) {
            ++pos_;
            uint8_t pc = 0u;
            if (!Emit(RegexInst{RX_ANCHOR_START, 0u, 0u, 0u, 0u}, pc)) return false;
            out = MakeSingleFrag(pc, lo, prog_.num_insts, pc, 0u);
            return true;
        }
        if (ch == static_cast<uint8_t>('$')) {
            ++pos_;
            uint8_t pc = 0u;
            if (!Emit(RegexInst{RX_ANCHOR_END, 0u, 0u, 0u, 0u}, pc)) return false;
            out = MakeSingleFrag(pc, lo, prog_.num_insts, pc, 0u);
            return true;
        }
        if (ch == static_cast<uint8_t>('.')) {
            ++pos_;
            uint8_t pc = 0u;
            if (!Emit(RegexInst{RX_ANY, 0u, 0u, 0u, 0u}, pc)) return false;
            out = MakeSingleFrag(pc, lo, prog_.num_insts, pc, 0u);
            return true;
        }
        if (ch == static_cast<uint8_t>('\\')) {
            ++pos_;
            if (pos_ >= len_) return false;
            const uint8_t esc = pat_[pos_++];
            if (esc == 'd' || esc == 'D' || esc == 'w' || esc == 'W' || esc == 's' || esc == 'S') {
                RegexCharClass cc{};
                ClassAddPredef(cc, static_cast<char>(esc));
                uint32_t cidx = 0u;
                if (!AddClass(cc, cidx)) return false;
                uint8_t pc = 0u;
                if (!Emit(RegexInst{RX_CLASS, 0u, 0u, 0u, cidx}, pc)) return false;
                out = MakeSingleFrag(pc, lo, prog_.num_insts, pc, 0u);
                return true;
            }
            uint8_t lit = 0u;
            if (esc == 'n') lit = '\n';
            else if (esc == 'r') lit = '\r';
            else if (esc == 't') lit = '\t';
            else if (esc == 'f') lit = '\f';
            else if (esc == 'v') lit = '\v';
            else if (esc >= 0x20u && esc < 0x7Fu &&
                     !((esc >= '0' && esc <= '9') || (esc >= 'A' && esc <= 'Z') ||
                       (esc >= 'a' && esc <= 'z'))) {
                lit = esc;
            } else {
                return false; // Reject pattern backrefs \1..\9, \p{...}, \b, etc.
            }
            uint8_t pc = 0u;
            const uint8_t eff = ci_ ? RxAsciiLower(lit) : lit;
            if (!Emit(RegexInst{RX_CHAR, 0u, 0u, 0u, static_cast<uint32_t>(eff)}, pc)) return false;
            out = MakeSingleFrag(pc, lo, prog_.num_insts, pc, 0u);
            return true;
        }
        if (ch < 0x80u) {
            ++pos_;
            uint8_t pc = 0u;
            const uint8_t eff = ci_ ? RxAsciiLower(ch) : ch;
            if (!Emit(RegexInst{RX_CHAR, 0u, 0u, 0u, static_cast<uint32_t>(eff)}, pc)) return false;
            out = MakeSingleFrag(pc, lo, prog_.num_insts, pc, 0u);
            return true;
        }
        uint32_t cp = 0u;
        const uint32_t step = tqex_utf8_case::DecodeUtf8CodepointForward(pat_ + pos_, len_ - pos_, cp);
        if (step < 2u) return false;
        pos_ += step;
        uint8_t pc = 0u;
        if (!Emit(RegexInst{RX_UTF8_LIT, 0u, 0u, 0u, cp}, pc)) return false;
        out = MakeSingleFrag(pc, lo, prog_.num_insts, pc, 0u);
        return true;
    }

    bool ReadClassChar(uint8_t &out_ch, bool &is_predef, char &predef_ch) {
        is_predef = false;
        predef_ch = 0;
        if (pos_ >= len_) return false;
        const uint8_t c = pat_[pos_++];
        if (c >= 0x80u) return false; // Fail closed on non-ASCII inside [...]
        if (c != static_cast<uint8_t>('\\')) {
            out_ch = c;
            return true;
        }
        if (pos_ >= len_) return false;
        const uint8_t esc = pat_[pos_++];
        if (esc == 'd' || esc == 'D' || esc == 'w' || esc == 'W' || esc == 's' || esc == 'S') {
            is_predef = true;
            predef_ch = static_cast<char>(esc);
            return true;
        }
        if (esc == 'n') { out_ch = '\n'; return true; }
        if (esc == 'r') { out_ch = '\r'; return true; }
        if (esc == 't') { out_ch = '\t'; return true; }
        if (esc == 'f') { out_ch = '\f'; return true; }
        if (esc == 'v') { out_ch = '\v'; return true; }
        if (esc >= 0x20u && esc < 0x7Fu &&
            !((esc >= '0' && esc <= '9') || (esc >= 'A' && esc <= 'Z') ||
              (esc >= 'a' && esc <= 'z'))) {
            out_ch = esc;
            return true;
        }
        return false;
    }

    bool ParseCharClass(Frag &out) {
        const uint32_t lo = prog_.num_insts;
        ++pos_;
        if (pos_ >= len_) return false;
        bool negated = false;
        if (pat_[pos_] == static_cast<uint8_t>('^')) {
            negated = true;
            ++pos_;
        }
        RegexCharClass cc{};
        bool first = true;
        bool closed = false;
        while (pos_ < len_) {
            if (!first && pat_[pos_] == static_cast<uint8_t>(']')) {
                ++pos_;
                closed = true;
                break;
            }
            if (pat_[pos_] == static_cast<uint8_t>('[') && pos_ + 1u < len_ &&
                pat_[pos_ + 1u] == static_cast<uint8_t>(':')) {
                return false;
            }
            first = false;
            uint8_t c1 = 0u;
            bool p1 = false;
            char pc1 = 0;
            if (!ReadClassChar(c1, p1, pc1)) return false;
            if (p1) {
                if (pos_ + 1u < len_ && pat_[pos_] == static_cast<uint8_t>('-') &&
                    pat_[pos_ + 1u] != static_cast<uint8_t>(']')) {
                    return false;
                }
                ClassAddPredef(cc, pc1);
                continue;
            }
            if (pos_ + 1u < len_ && pat_[pos_] == static_cast<uint8_t>('-') &&
                pat_[pos_ + 1u] != static_cast<uint8_t>(']')) {
                ++pos_;
                uint8_t c2 = 0u;
                bool p2 = false;
                char pc2 = 0;
                if (!ReadClassChar(c2, p2, pc2)) return false;
                if (p2 || c2 < c1) return false;
                ClassSetRange(cc, c1, c2, ci_);
            } else {
                ClassSetBit(cc, c1, ci_);
            }
        }
        if (!closed) return false;
        if (negated) {
            cc.lo = ~cc.lo;
            cc.hi = ~cc.hi;
            cc.match_non_ascii = static_cast<uint8_t>(cc.match_non_ascii ^ 1u);
        }
        uint32_t cidx = 0u;
        if (!AddClass(cc, cidx)) return false;
        uint8_t pc = 0u;
        if (!Emit(RegexInst{RX_CLASS, 0u, 0u, 0u, cidx}, pc)) return false;
        out = MakeSingleFrag(pc, lo, prog_.num_insts, pc, 0u);
        return true;
    }
};

// ---------------------------------------------------------------------------
// Shared Device Thompson-NFA & PikeVM Helpers
// ---------------------------------------------------------------------------

__device__ __forceinline__ void BitsetSet(uint64_t &lo, uint64_t &hi, uint32_t b) {
    if (b < 64u) lo |= (1ULL << b);
    else hi |= (1ULL << (b - 64u));
}

__device__ __forceinline__ bool BitsetTest(uint64_t lo, uint64_t hi, uint32_t b) {
    return (b < 64u) ? (((lo >> b) & 1ULL) != 0ULL) : (((hi >> (b - 64u)) & 1ULL) != 0ULL);
}

__device__ __forceinline__ bool InstMatchesCp(const RegexProgramDev &prog, const RegexInst &inst,
                                              uint32_t cp, bool valid_utf8) {
    if (inst.op == RX_CHAR) {
        if (cp >= 128u) return false;
        const uint8_t b = prog.case_insensitive ? RxAsciiLower(static_cast<uint8_t>(cp))
                                                : static_cast<uint8_t>(cp);
        return static_cast<uint32_t>(b) == inst.arg;
    }
    if (inst.op == RX_UTF8_LIT) return valid_utf8 && cp == inst.arg;
    if (inst.op == RX_ANY) {
        if (!valid_utf8) return false;
        return (prog.dotall != 0u) ? true : (cp != static_cast<uint32_t>('\n'));
    }
    if (inst.op == RX_CLASS) {
        if (!valid_utf8) return false;
        const RegexCharClass &cc = prog.classes[inst.arg];
        if (cp < 64u) return ((cc.lo >> cp) & 1ULL) != 0ULL;
        if (cp < 128u) return ((cc.hi >> (cp - 64u)) & 1ULL) != 0ULL;
        return cc.match_non_ascii != 0u;
    }
    return false;
}

__device__ __forceinline__ void EpsilonClosureBool(const RegexProgramDev &prog, uint32_t pos,
                                                   uint32_t len, uint64_t &lo, uint64_t &hi) {
    uint64_t pend_lo = lo;
    uint64_t pend_hi = hi;
    while (pend_lo != 0ULL || pend_hi != 0ULL) {
        uint32_t pc = 0u;
        if (pend_lo != 0ULL) {
            pc = static_cast<uint32_t>(__ffsll(static_cast<long long>(pend_lo)) - 1);
            pend_lo &= (pend_lo - 1ULL);
        } else {
            pc = 64u + static_cast<uint32_t>(__ffsll(static_cast<long long>(pend_hi)) - 1);
            pend_hi &= (pend_hi - 1ULL);
        }
        const RegexInst &inst = prog.insts[pc];
        auto push = [&](uint8_t nxt) {
            if (!BitsetTest(lo, hi, nxt)) {
                BitsetSet(lo, hi, nxt);
                BitsetSet(pend_lo, pend_hi, nxt);
            }
        };
        if (inst.op == RX_JMP || inst.op == RX_SAVE) {
            push(inst.out1);
        } else if (inst.op == RX_SPLIT) {
            push(inst.out1);
            push(inst.out2);
        } else if (inst.op == RX_ANCHOR_START) {
            if (pos == 0u) push(inst.out1);
        } else if (inst.op == RX_ANCHOR_END) {
            if (pos == len) push(inst.out1);
        }
    }
}

__device__ __forceinline__ bool EvalRegexBoolDev(const RegexProgramDev &prog, const uint8_t *p,
                                                 uint32_t len, bool &unsup_out) {
    unsup_out = false;
    uint64_t cur_lo = 0ULL, cur_hi = 0ULL;
    BitsetSet(cur_lo, cur_hi, prog.start_pc);
    const bool allow_restart = (prog.full_match == 0u) && (prog.anchored_start == 0u);

    uint32_t pos = 0u;
    for (;;) {
        EpsilonClosureBool(prog, pos, len, cur_lo, cur_hi);
        if (BitsetTest(cur_lo, cur_hi, prog.accept_pc)) {
            if (prog.full_match == 0u || pos == len) return true;
        }
        if (pos >= len) return false;

        uint32_t cp = 0u;
        uint32_t step = tqex_utf8_case::DecodeUtf8CodepointForward(p + pos, len - pos, cp);
        const bool valid_utf8 = (step > 0u);
        if (!valid_utf8) {
            cp = static_cast<uint32_t>(p[pos]);
            step = 1u;
        }
        if (prog.case_insensitive != 0u && (cp == 0x017Fu || cp == 0x212Au)) {
            unsup_out = true;
            return false;
        }

        uint64_t nxt_lo = 0ULL, nxt_hi = 0ULL;
        uint64_t scan_lo = cur_lo, scan_hi = cur_hi;
        while (scan_lo != 0ULL || scan_hi != 0ULL) {
            uint32_t pc = 0u;
            if (scan_lo != 0ULL) {
                pc = static_cast<uint32_t>(__ffsll(static_cast<long long>(scan_lo)) - 1);
                scan_lo &= (scan_lo - 1ULL);
            } else {
                pc = 64u + static_cast<uint32_t>(__ffsll(static_cast<long long>(scan_hi)) - 1);
                scan_hi &= (scan_hi - 1ULL);
            }
            const RegexInst &inst = prog.insts[pc];
            if (inst.op <= RX_CLASS && InstMatchesCp(prog, inst, cp, valid_utf8)) {
                BitsetSet(nxt_lo, nxt_hi, inst.out1);
            }
        }
        pos += step;
        if (allow_restart) BitsetSet(nxt_lo, nxt_hi, prog.start_pc);
        if (nxt_lo == 0ULL && nxt_hi == 0ULL) return false;
        cur_lo = nxt_lo;
        cur_hi = nxt_hi;
    }
}

struct PikeThread {
    uint8_t pc;
    uint32_t cap_s;
    uint32_t cap_e;
};

__device__ __forceinline__ void PikeAddThread(const RegexProgramDev &prog, uint32_t pos,
                                              uint32_t len, uint8_t init_pc, uint32_t init_s,
                                              uint32_t init_e, uint64_t &vis_lo, uint64_t &vis_hi,
                                              PikeThread *list, uint32_t &list_n) {
    uint8_t stk_pc[256];
    uint32_t stk_s[256];
    uint32_t stk_e[256];
    uint32_t sp = 0u;
    stk_pc[sp] = init_pc;
    stk_s[sp] = init_s;
    stk_e[sp] = init_e;
    ++sp;

    while (sp > 0u) {
        --sp;
        const uint8_t pc = stk_pc[sp];
        uint32_t cs = stk_s[sp];
        uint32_t ce = stk_e[sp];
        if (BitsetTest(vis_lo, vis_hi, pc)) continue;
        BitsetSet(vis_lo, vis_hi, pc);

        const RegexInst &inst = prog.insts[pc];
        if (inst.op == RX_JMP) {
            if (sp < 256u) {
                stk_pc[sp] = inst.out1;
                stk_s[sp] = cs;
                stk_e[sp] = ce;
                ++sp;
            }
        } else if (inst.op == RX_SPLIT) {
            if (sp + 1u < 256u) {
                stk_pc[sp] = inst.out2;
                stk_s[sp] = cs;
                stk_e[sp] = ce;
                ++sp;
                stk_pc[sp] = inst.out1;
                stk_s[sp] = cs;
                stk_e[sp] = ce;
                ++sp;
            }
        } else if (inst.op == RX_SAVE) {
            if (inst.slot == 0u) cs = pos;
            else ce = pos;
            if (sp < 256u) {
                stk_pc[sp] = inst.out1;
                stk_s[sp] = cs;
                stk_e[sp] = ce;
                ++sp;
            }
        } else if (inst.op == RX_ANCHOR_START) {
            if (pos == 0u && sp < 256u) {
                stk_pc[sp] = inst.out1;
                stk_s[sp] = cs;
                stk_e[sp] = ce;
                ++sp;
            }
        } else if (inst.op == RX_ANCHOR_END) {
            if (pos == len && sp < 256u) {
                stk_pc[sp] = inst.out1;
                stk_s[sp] = cs;
                stk_e[sp] = ce;
                ++sp;
            }
        } else if (list_n < kRegexMaxPikeThreads) {
            list[list_n++] = PikeThread{pc, cs, ce};
        }
    }
}

__device__ __forceinline__ void EvalRegexExtractDev(const RegexProgramDev &prog, const uint8_t *p,
                                                    uint32_t len, uint32_t &rel_off,
                                                    uint32_t &out_len, bool &unsup_out) {
    rel_off = 0u;
    out_len = 0u;
    unsup_out = false;

    PikeThread cur[kRegexMaxPikeThreads];
    PikeThread nxt[kRegexMaxPikeThreads];
    uint32_t cur_n = 0u;
    uint64_t vis_lo = 0ULL, vis_hi = 0ULL;
    PikeAddThread(prog, 0u, len, static_cast<uint8_t>(prog.start_pc), kRegexNoCap, kRegexNoCap,
                  vis_lo, vis_hi, cur, cur_n);

    bool matched = false;
    uint32_t best_s = kRegexNoCap;
    uint32_t best_e = kRegexNoCap;
    const bool allow_restart = (prog.anchored_start == 0u);

    uint32_t pos = 0u;
    for (;;) {
        uint32_t cp = 0u;
        uint32_t step = 0u;
        bool valid_utf8 = false;
        if (pos < len) {
            step = tqex_utf8_case::DecodeUtf8CodepointForward(p + pos, len - pos, cp);
            valid_utf8 = (step > 0u);
            if (!valid_utf8) {
                cp = static_cast<uint32_t>(p[pos]);
                step = 1u;
            }
            if (prog.case_insensitive != 0u && (cp == 0x017Fu || cp == 0x212Au)) {
                unsup_out = true;
                return;
            }
        }

        uint32_t nxt_n = 0u;
        uint64_t nvis_lo = 0ULL, nvis_hi = 0ULL;
        const uint32_t next_pos = pos + step;
        for (uint32_t ti = 0u; ti < cur_n; ++ti) {
            const PikeThread th = cur[ti];
            const RegexInst &inst = prog.insts[th.pc];
            if (inst.op == RX_MATCH) {
                matched = true;
                best_s = th.cap_s;
                best_e = th.cap_e;
                break;
            }
            if (pos < len && inst.op <= RX_CLASS && InstMatchesCp(prog, inst, cp, valid_utf8)) {
                PikeAddThread(prog, next_pos, len, inst.out1, th.cap_s, th.cap_e, nvis_lo, nvis_hi,
                              nxt, nxt_n);
            }
        }

        if (pos >= len) break;
        if (!matched && allow_restart) {
            PikeAddThread(prog, next_pos, len, static_cast<uint8_t>(prog.start_pc), kRegexNoCap,
                          kRegexNoCap, nvis_lo, nvis_hi, nxt, nxt_n);
        } else if (nxt_n == 0u) {
            break;
        }
        for (uint32_t i = 0u; i < nxt_n; ++i) cur[i] = nxt[i];
        cur_n = nxt_n;
        pos = next_pos;
    }

    if (matched && best_s != kRegexNoCap && best_e != kRegexNoCap && best_e >= best_s &&
        best_e <= len) {
        rel_off = best_s;
        out_len = best_e - best_s;
    }
}

// ---------------------------------------------------------------------------
// O(|dict|) Kernels for REGEXP_MATCHES / FULL_MATCH / EXTRACT (Global & LocalDict)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void LoadRegexProgToShared(const RegexProgramDev *__restrict__ d_prog,
                                                      RegexProgramDev &s_prog) {
    const uint32_t tid = threadIdx.x;
    for (size_t off = static_cast<size_t>(tid) * 4u; off < sizeof(RegexProgramDev);
         off += static_cast<size_t>(kBlockThreads) * 4u) {
        const size_t rem = sizeof(RegexProgramDev) - off;
        if (rem >= 4u) {
            uint32_t w = 0u;
            __builtin_memcpy(&w, reinterpret_cast<const uint8_t *>(d_prog) + off, 4u);
            __builtin_memcpy(reinterpret_cast<uint8_t *>(&s_prog) + off, &w, 4u);
        } else {
            for (size_t k = 0u; k < rem; ++k) {
                reinterpret_cast<uint8_t *>(&s_prog)[off + k] =
                    reinterpret_cast<const uint8_t *>(d_prog)[off + k];
            }
        }
    }
    __syncthreads();
}

__global__ void RegexBoolDictEntryKernel(DictPushdownDev dp,
                                         const RegexProgramDev *__restrict__ d_prog,
                                         uint8_t *__restrict__ d_entry_match,
                                         uint32_t *__restrict__ d_unsup) {
    __shared__ RegexProgramDev s_prog;
    LoadRegexProgToShared(d_prog, s_prog);
    uint32_t l_unsup = 0u;
    const uint32_t n = dp.total_entries;
    for (uint32_t eid = blockIdx.x * kBlockThreads + threadIdx.x; eid < n;
         eid += gridDim.x * kBlockThreads) {
        const uint8_t *ptr = nullptr;
        uint32_t len = 0u;
        if (ReadDictEntryDev(dp, eid, ptr, len)) {
            bool u = false;
            d_entry_match[eid] = EvalRegexBoolDev(s_prog, ptr, len, u) ? 1u : 0u;
            if (u) l_unsup = 1u;
        } else {
            d_entry_match[eid] = 0u;
        }
    }
    if (l_unsup != 0u) atomicOr(d_unsup, 1u);
}

__global__ void RegexExtractDictMeasureKernel(DictPushdownDev dp,
                                              const RegexProgramDev *__restrict__ d_prog,
                                              uint32_t *__restrict__ d_entry_rel,
                                              uint32_t *__restrict__ d_entry_len,
                                              uint32_t *__restrict__ d_entry_off,
                                              uint32_t *__restrict__ d_flags,
                                              unsigned long long *__restrict__ d_total_bytes) {
    __shared__ RegexProgramDev s_prog;
    __shared__ uint64_t s_bytes[kBlockThreads];
    LoadRegexProgToShared(d_prog, s_prog);
    const uint32_t tid = threadIdx.x;
    if (blockIdx.x == 0u && tid == 0u) d_entry_off[0] = 0u;
    uint32_t l_unsup = 0u;
    uint64_t l_bytes = 0ULL;
    const uint32_t n = dp.total_entries;
    for (uint32_t eid = blockIdx.x * kBlockThreads + tid; eid < n;
         eid += gridDim.x * kBlockThreads) {
        const uint8_t *ptr = nullptr;
        uint32_t len = 0u;
        uint32_t rel = 0u;
        uint32_t olen = 0u;
        if (ReadDictEntryDev(dp, eid, ptr, len)) {
            bool u = false;
            EvalRegexExtractDev(s_prog, ptr, len, rel, olen, u);
            if (u) l_unsup = 1u;
        }
        d_entry_rel[eid] = rel;
        d_entry_len[eid] = olen;
        l_bytes += olen;
    }
    if (l_unsup != 0u) atomicOr(&d_flags[1], 1u);
    BlockAccumBytes(s_bytes, l_bytes, d_total_bytes);
}

__global__ void RegexExtractDictWriteKernel(DictPushdownDev dp,
                                            const uint32_t *__restrict__ d_entry_rel,
                                            const uint32_t *__restrict__ d_entry_len,
                                            const uint32_t *__restrict__ d_entry_off,
                                            uint8_t *__restrict__ d_entry_bytes) {
    const uint32_t n = dp.total_entries;
    for (uint32_t eid = blockIdx.x * kBlockThreads + threadIdx.x; eid < n;
         eid += gridDim.x * kBlockThreads) {
        const uint32_t olen = d_entry_len[eid];
        if (olen == 0u) continue;
        const uint8_t *ptr = nullptr;
        uint32_t len = 0u;
        if (!ReadDictEntryDev(dp, eid, ptr, len)) continue;
        CopyBytesSimple(d_entry_bytes + d_entry_off[eid], ptr + d_entry_rel[eid], olen);
    }
}

// ---------------------------------------------------------------------------
// General Multi-Group PikeVM REGEXP_REPLACE (Exact RE2 Replace & GlobalReplace)
// ---------------------------------------------------------------------------

template <uint32_t MaxSlots>
struct PikeRepThread {
    uint8_t pc;
    uint32_t caps[MaxSlots];
};

template <uint32_t MaxSlots>
__device__ __forceinline__ void PikeRepAddThread(const RegexProgramDev &prog, uint32_t pos,
                                                 uint32_t len, uint8_t init_pc,
                                                 const uint32_t init_caps[MaxSlots],
                                                 uint64_t &vis_lo, uint64_t &vis_hi,
                                                 PikeRepThread<MaxSlots> *list, uint32_t &list_n,
                                                 bool &unsup_out) {
    constexpr uint32_t kDfsStack = (MaxSlots <= 6u) ? 128u : 64u;
    uint8_t stk_pc[kDfsStack];
    uint32_t stk_caps[kDfsStack][MaxSlots];
    uint32_t sp = 0u;
    stk_pc[0] = init_pc;
    for (uint32_t k = 0u; k < MaxSlots; ++k) stk_caps[0][k] = init_caps[k];
    sp = 1u;

    while (sp > 0u) {
        --sp;
        const uint8_t pc = stk_pc[sp];
        uint32_t caps[MaxSlots];
        for (uint32_t k = 0u; k < MaxSlots; ++k) caps[k] = stk_caps[sp][k];
        if (BitsetTest(vis_lo, vis_hi, pc)) continue;
        BitsetSet(vis_lo, vis_hi, pc);

        const RegexInst &inst = prog.insts[pc];
        auto push_frame = [&](uint8_t next_pc) {
            if (sp >= kDfsStack) {
                unsup_out = true;
                return;
            }
            stk_pc[sp] = next_pc;
            for (uint32_t k = 0u; k < MaxSlots; ++k) stk_caps[sp][k] = caps[k];
            ++sp;
        };

        if (inst.op == RX_JMP) {
            push_frame(inst.out1);
        } else if (inst.op == RX_SPLIT) {
            // Push out2 first so out1 pops first (RE2 leftmost-first).
            push_frame(inst.out2);
            push_frame(inst.out1);
        } else if (inst.op == RX_SAVE) {
            if (inst.slot < MaxSlots) caps[inst.slot] = pos;
            push_frame(inst.out1);
        } else if (inst.op == RX_ANCHOR_START) {
            if (pos == 0u) push_frame(inst.out1);
        } else if (inst.op == RX_ANCHOR_END) {
            if (pos == len) push_frame(inst.out1);
        } else if (list_n < kRegexMaxPikeThreads) {
            list[list_n].pc = pc;
            for (uint32_t k = 0u; k < MaxSlots; ++k) list[list_n].caps[k] = caps[k];
            ++list_n;
        }
    }
}

template <uint32_t MaxSlots>
__device__ __forceinline__ bool EvalRegexFindNextMatchDev(const RegexProgramDev &prog,
                                                          const uint8_t *p, uint32_t len,
                                                          uint32_t search_pos,
                                                          uint32_t best_caps[MaxSlots],
                                                          bool &unsup_out) {
    if (prog.anchored_start != 0u && search_pos > 0u) return false;

    uint32_t empty_caps[MaxSlots];
    for (uint32_t k = 0u; k < MaxSlots; ++k) empty_caps[k] = kRegexNoCap;

    PikeRepThread<MaxSlots> cur[kRegexMaxPikeThreads];
    PikeRepThread<MaxSlots> nxt[kRegexMaxPikeThreads];
    uint32_t cur_n = 0u;
    uint64_t vis_lo = 0ULL, vis_hi = 0ULL;
    PikeRepAddThread<MaxSlots>(prog, search_pos, len, static_cast<uint8_t>(prog.start_pc),
                               empty_caps, vis_lo, vis_hi, cur, cur_n, unsup_out);
    if (unsup_out) return false;

    bool matched = false;
    const bool allow_restart = (prog.anchored_start == 0u);
    uint32_t pos = search_pos;
    for (;;) {
        uint32_t cp = 0u;
        uint32_t step = 0u;
        bool valid_utf8 = false;
        if (pos < len) {
            step = tqex_utf8_case::DecodeUtf8CodepointForward(p + pos, len - pos, cp);
            valid_utf8 = (step > 0u);
            if (!valid_utf8) {
                cp = static_cast<uint32_t>(p[pos]);
                step = 1u;
            }
            if (prog.case_insensitive != 0u && (cp == 0x017Fu || cp == 0x212Au)) {
                unsup_out = true;
                return false;
            }
        }

        uint32_t nxt_n = 0u;
        uint64_t nvis_lo = 0ULL, nvis_hi = 0ULL;
        const uint32_t next_pos = pos + step;
        for (uint32_t ti = 0u; ti < cur_n; ++ti) {
            const uint8_t tpc = cur[ti].pc;
            const RegexInst &inst = prog.insts[tpc];
            if (inst.op == RX_MATCH) {
                matched = true;
                for (uint32_t k = 0u; k < MaxSlots; ++k) best_caps[k] = cur[ti].caps[k];
                break; // RE2 leftmost-first: discard lower-priority threads
            }
            if (pos < len && inst.op <= RX_CLASS && InstMatchesCp(prog, inst, cp, valid_utf8)) {
                PikeRepAddThread<MaxSlots>(prog, next_pos, len, inst.out1, cur[ti].caps, nvis_lo,
                                           nvis_hi, nxt, nxt_n, unsup_out);
                if (unsup_out) return false;
            }
        }

        if (pos >= len) break;
        if (!matched && allow_restart) {
            PikeRepAddThread<MaxSlots>(prog, next_pos, len, static_cast<uint8_t>(prog.start_pc),
                                       empty_caps, nvis_lo, nvis_hi, nxt, nxt_n, unsup_out);
            if (unsup_out) return false;
        } else if (nxt_n == 0u) {
            break;
        }
        for (uint32_t i = 0u; i < nxt_n; ++i) cur[i] = nxt[i];
        cur_n = nxt_n;
        pos = next_pos;
    }

    return matched && best_caps[0] != kRegexNoCap && best_caps[1] != kRegexNoCap &&
           best_caps[1] >= best_caps[0] && best_caps[1] <= len;
}

template <bool Write, uint32_t MaxSlots>
__device__ __forceinline__ bool EvalRegexReplaceSpanDev(const RegexProgramDev &prog,
                                                        const RegexRewriteDev &rew,
                                                        const uint8_t *p, uint32_t len,
                                                        uint8_t *dst, uint32_t &out_len,
                                                        bool &unsup_out, bool &ovf_out) {
    out_len = 0u;
    unsup_out = false;
    ovf_out = false;
    uint64_t acc = 0ULL;

    auto emit_bytes = [&](const uint8_t *src_b, uint32_t nbytes) -> bool {
        if (nbytes == 0u) return true;
        if (acc + nbytes > kMaxU32) {
            ovf_out = true;
            return false;
        }
        if constexpr (Write) CopyBytesSimple(dst + acc, src_b, nbytes);
        acc += nbytes;
        return true;
    };

    uint32_t search_pos = 0u;
    uint32_t last_emit = 0u;
    uint32_t last_match_end = kRegexNoCap;
    const bool global = (rew.global_replace != 0u);

    while (search_pos <= len) {
        uint32_t caps[MaxSlots];
        const bool hit =
            EvalRegexFindNextMatchDev<MaxSlots>(prog, p, len, search_pos, caps, unsup_out);
        if (unsup_out) return false;
        if (!hit) break;

        const uint32_t m0 = caps[0];
        const uint32_t m1 = caps[1];
        if (m0 == m1 && m0 == last_match_end) {
            // Exact RE2 GlobalReplace rule: skip empty match immediately after prior match end.
            if (search_pos >= len) break;
            uint32_t cp_dummy = 0u;
            uint32_t adv = tqex_utf8_case::DecodeUtf8CodepointForward(
                p + search_pos, len - search_pos, cp_dummy);
            if (adv == 0u) adv = 1u;
            search_pos += adv;
            continue;
        }

        if (m0 > last_emit && !emit_bytes(p + last_emit, m0 - last_emit)) return false;

        for (uint32_t ti = 0u; ti < rew.num_tokens; ++ti) {
            const RegexRewriteToken &tok = rew.tokens[ti];
            if (tok.is_group == 0u) {
                if (!emit_bytes(rew.lit_buf + tok.lit_off, tok.lit_len)) return false;
            } else {
                const uint32_t si = static_cast<uint32_t>(tok.slot_pair) * 2u;
                if (si + 1u < MaxSlots) {
                    const uint32_t cs = caps[si];
                    const uint32_t ce = caps[si + 1u];
                    if (cs != kRegexNoCap && ce != kRegexNoCap && ce >= cs && ce <= len) {
                        if (!emit_bytes(p + cs, ce - cs)) return false;
                    }
                }
            }
        }

        last_emit = m1;
        last_match_end = m1;
        if (!global) break;
        if (m0 == m1) {
            if (m1 >= len) break;
            uint32_t cp_dummy = 0u;
            uint32_t adv = tqex_utf8_case::DecodeUtf8CodepointForward(p + m1, len - m1, cp_dummy);
            if (adv == 0u) adv = 1u;
            search_pos = m1 + adv;
        } else {
            search_pos = m1;
        }
    }

    if (last_emit < len && !emit_bytes(p + last_emit, len - last_emit)) return false;
    out_len = static_cast<uint32_t>(acc);
    return true;
}

template <uint32_t MaxSlots>
__global__ void RegexReplaceDictMeasureKernel(DictPushdownDev dp,
                                              const RegexProgramDev *__restrict__ d_prog,
                                              const RegexRewriteDev *__restrict__ d_rew,
                                              uint32_t *__restrict__ d_entry_len,
                                              uint32_t *__restrict__ d_entry_off,
                                              uint32_t *__restrict__ d_flags,
                                              unsigned long long *__restrict__ d_total_bytes) {
    __shared__ RegexProgramDev s_prog;
    __shared__ RegexRewriteDev s_rew;
    __shared__ uint64_t s_bytes[kBlockThreads];
    LoadRegexProgToShared(d_prog, s_prog);
    if (threadIdx.x == 0u) s_rew = *d_rew;
    __syncthreads();
    const uint32_t tid = threadIdx.x;
    if (blockIdx.x == 0u && tid == 0u) d_entry_off[0] = 0u;
    uint32_t l_err = 0u;
    uint64_t l_bytes = 0ULL;
    const uint32_t n = dp.total_entries;
    for (uint32_t eid = blockIdx.x * kBlockThreads + tid; eid < n;
         eid += gridDim.x * kBlockThreads) {
        const uint8_t *ptr = nullptr;
        uint32_t len = 0u;
        if (ReadDictEntryDev(dp, eid, ptr, len)) {
            uint32_t olen = 0u;
            bool unsup = false;
            bool ovf = false;
            (void)EvalRegexReplaceSpanDev<false, MaxSlots>(s_prog, s_rew, ptr, len, nullptr, olen,
                                                           unsup, ovf);
            if (unsup) l_err |= 1u;
            if (ovf) l_err |= 2u;
            d_entry_len[eid] = olen;
            l_bytes += olen;
        } else {
            d_entry_len[eid] = 0u;
        }
    }
    if (l_err != 0u) atomicOr(&d_flags[1], l_err);
    BlockAccumBytes(s_bytes, l_bytes, d_total_bytes);
}

template <uint32_t MaxSlots>
__global__ void RegexReplaceDictWriteKernel(DictPushdownDev dp,
                                            const RegexProgramDev *__restrict__ d_prog,
                                            const RegexRewriteDev *__restrict__ d_rew,
                                            const uint32_t *__restrict__ d_entry_off,
                                            uint8_t *__restrict__ d_entry_bytes) {
    __shared__ RegexProgramDev s_prog;
    __shared__ RegexRewriteDev s_rew;
    LoadRegexProgToShared(d_prog, s_prog);
    if (threadIdx.x == 0u) s_rew = *d_rew;
    __syncthreads();
    const uint32_t n = dp.total_entries;
    for (uint32_t eid = blockIdx.x * kBlockThreads + threadIdx.x; eid < n;
         eid += gridDim.x * kBlockThreads) {
        const uint8_t *ptr = nullptr;
        uint32_t len = 0u;
        if (!ReadDictEntryDev(dp, eid, ptr, len)) continue;
        uint32_t olen = 0u;
        bool unsup = false;
        bool ovf = false;
        (void)EvalRegexReplaceSpanDev<true, MaxSlots>(
            s_prog, s_rew, ptr, len, d_entry_bytes + d_entry_off[eid], olen, unsup, ovf);
    }
}

template <bool AllowFsst, uint32_t MaxSlots>
__global__ void RegexReplaceRowMeasureKernel(ExtStrInputDev src,
                                             const RegexProgramDev *__restrict__ d_prog,
                                             const RegexRewriteDev *__restrict__ d_rew,
                                             uint64_t row_count,
                                             uint32_t *__restrict__ d_row_len,
                                             uint32_t *__restrict__ dst_offsets,
                                             uint64_t *__restrict__ dst_valid,
                                             uint32_t *__restrict__ d_flags,
                                             unsigned long long *__restrict__ d_total_bytes) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ uint64_t s_bytes[kBlockThreads];
    __shared__ RegexProgramDev s_prog;
    __shared__ RegexRewriteDev s_rew;
    __shared__ BlockVNativeSegCache s_cache;
    LoadRegexProgToShared(d_prog, s_prog);
    if (threadIdx.x == 0u) s_rew = *d_rew;
    __syncthreads();

    const uint32_t tid = threadIdx.x;
    if (blockIdx.x == 0u && tid == 0u) dst_offsets[0] = 0u;
    uint32_t l_null = 0u;
    uint32_t l_err = 0u;
    uint64_t l_bytes = 0ULL;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += static_cast<uint64_t>(gridDim.x) * kBlockThreads) {
        LoadBlockVNativeSegCache(src, br, row_count, s_cache);
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        if (row < row_count) {
            ExtStrRowRawOrFsst sp{};
            if (ReadExtStrRowSpanCachedDev(src, row, &s_cache, sp)) {
                vf = 1u;
                uint32_t olen = 0u;
                bool unsup = false;
                bool ovf = false;
                if (!sp.is_fsst) {
                    (void)EvalRegexReplaceSpanDev<false, MaxSlots>(
                        s_prog, s_rew, sp.ptr, sp.len, nullptr, olen, unsup, ovf);
                } else if constexpr (AllowFsst) {
                    const uint64_t dlen = ExtFsstMeasureLen64(sp.ptr, sp.len, sp.fsst_slens);
                    if (dlen <= kFsstStackBufBytes) {
                        uint8_t dec[kFsstStackBufBytes];
                        const uint32_t dl = tqex_tl::FsstDecompressTo(
                            sp.ptr, 0u, sp.len, sp.fsst_syms, sp.fsst_slens, dec, 0u);
                        (void)EvalRegexReplaceSpanDev<false, MaxSlots>(
                            s_prog, s_rew, dec, dl, nullptr, olen, unsup, ovf);
                    } else {
                        unsup = true;
                    }
                } else {
                    unsup = true;
                }
                if (unsup) l_err |= 1u;
                if (ovf) l_err |= 2u;
                d_row_len[row] = olen;
                l_bytes += olen;
            } else {
                d_row_len[row] = 0u;
                l_null = 1u;
            }
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }
    if (l_null != 0u) atomicOr(&d_flags[0], 1u);
    if (l_err != 0u) atomicOr(&d_flags[1], l_err);
    BlockAccumBytes(s_bytes, l_bytes, d_total_bytes);
}

template <bool AllowFsst, uint32_t MaxSlots>
__global__ void RegexReplaceRowWriteKernel(ExtStrInputDev src,
                                           const RegexProgramDev *__restrict__ d_prog,
                                           const RegexRewriteDev *__restrict__ d_rew,
                                           uint64_t row_count,
                                           const uint32_t *__restrict__ dst_offsets,
                                           uint8_t *__restrict__ dst_bytes) {
    __shared__ RegexProgramDev s_prog;
    __shared__ RegexRewriteDev s_rew;
    __shared__ BlockVNativeSegCache s_cache;
    LoadRegexProgToShared(d_prog, s_prog);
    if (threadIdx.x == 0u) s_rew = *d_rew;
    __syncthreads();

    const uint32_t tid = threadIdx.x;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += static_cast<uint64_t>(gridDim.x) * kBlockThreads) {
        LoadBlockVNativeSegCache(src, br, row_count, s_cache);
        const uint64_t row = br + tid;
        if (row >= row_count) continue;
        ExtStrRowRawOrFsst sp{};
        if (!ReadExtStrRowSpanCachedDev(src, row, &s_cache, sp)) continue;
        uint8_t *dst = dst_bytes + dst_offsets[row];
        uint32_t olen = 0u;
        bool unsup = false;
        bool ovf = false;
        if (!sp.is_fsst) {
            (void)EvalRegexReplaceSpanDev<true, MaxSlots>(s_prog, s_rew, sp.ptr, sp.len, dst, olen,
                                                          unsup, ovf);
        } else if constexpr (AllowFsst) {
            const uint64_t dlen = ExtFsstMeasureLen64(sp.ptr, sp.len, sp.fsst_slens);
            if (dlen <= kFsstStackBufBytes) {
                uint8_t dec[kFsstStackBufBytes];
                const uint32_t dl = tqex_tl::FsstDecompressTo(sp.ptr, 0u, sp.len, sp.fsst_syms,
                                                              sp.fsst_slens, dec, 0u);
                (void)EvalRegexReplaceSpanDev<true, MaxSlots>(s_prog, s_rew, dec, dl, dst, olen,
                                                              unsup, ovf);
            }
        }
    }
}

template <uint32_t MaxSlots>
inline int32_t LaunchRegexReplaceTyped(const ExtStrInputDev &src, const DictPushdownHost &dph,
                                       bool use_dict, const RegexProgramDev *d_prog,
                                       const RegexRewriteDev *d_rew, uint64_t row_count,
                                       TqexTcrColumnView *dst_out, int32_t device_id,
                                       hipStream_t stream) {
    if (use_dict) {
        const uint32_t n_ent = dph.dev.total_entries;
        ScopedTcrBuf b_elen(device_id), b_eoff(device_id), b_emeta(device_id),
            b_escan(device_id), b_ebytes(device_id);
        if (b_elen.Alloc(static_cast<uint64_t>(n_ent) * sizeof(uint32_t)) &&
            b_eoff.Alloc((static_cast<uint64_t>(n_ent) + 1ULL) * sizeof(uint32_t)) &&
            b_emeta.Alloc(16u) &&
            !HipFail(hipMemsetAsync(b_emeta.ptr, 0, 16u, stream))) {
            auto *d_eflags = b_emeta.As<uint32_t>();
            auto *d_etotal = reinterpret_cast<unsigned long long *>(d_eflags + 2);
            size_t escan_bytes = 0u;
            if (!HipFail(tqex_tcr_prim::InclusiveSum(nullptr, escan_bytes, b_elen.As<uint32_t>(),
                                                     b_eoff.As<uint32_t>() + 1, n_ent, stream)) &&
                b_escan.Alloc(escan_bytes)) {
                const uint32_t egrid = GridBlocksFor(n_ent);
                RegexReplaceDictMeasureKernel<MaxSlots><<<egrid, kBlockThreads, 0, stream>>>(
                    dph.dev, d_prog, d_rew, b_elen.As<uint32_t>(), b_eoff.As<uint32_t>(), d_eflags,
                    d_etotal);
                struct MetaPod {
                    uint32_t flags[2];
                    unsigned long long total_bytes;
                } h_emeta{};
                if (!HipFail(hipGetLastError()) &&
                    !HipFail(tqex_tcr_prim::InclusiveSum(b_escan.ptr, escan_bytes,
                                                         b_elen.As<uint32_t>(),
                                                         b_eoff.As<uint32_t>() + 1, n_ent,
                                                         stream)) &&
                    !HipFail(hipMemcpyAsync(&h_emeta, b_emeta.ptr, sizeof(h_emeta),
                                            hipMemcpyDeviceToHost, stream)) &&
                    !HipFail(hipStreamSynchronize(stream))) {
                    if ((h_emeta.flags[1] & 1u) != 0u) return TQEX_STRING_ERR_UNSUPPORTED_OP;
                    if ((h_emeta.flags[1] & 2u) != 0u) return TQEX_STRING_ERR_BUFFER_TOO_SMALL;
                    const uint64_t dict_bytes = static_cast<uint64_t>(h_emeta.total_bytes);
                    if (dict_bytes <= MaxDictMaterializeBytes(device_id) &&
                        dict_bytes <= kMaxExtOutBytes) {
                        bool dict_ok = true;
                        if (dict_bytes > 0ULL) {
                            if (!b_ebytes.Alloc(dict_bytes)) {
                                dict_ok = false;
                            } else {
                                RegexReplaceDictWriteKernel<MaxSlots>
                                    <<<egrid, kBlockThreads, 0, stream>>>(
                                        dph.dev, d_prog, d_rew, b_eoff.As<uint32_t>(),
                                        b_ebytes.As<uint8_t>());
                                if (HipFail(hipGetLastError()) ||
                                    HipFail(hipStreamSynchronize(stream))) {
                                    return TQEX_STRING_ERR_KERNEL_LAUNCH;
                                }
                            }
                        }
                        if (dict_ok) {
                            return BroadcastDictVarcharOutput(
                                dph.dev, b_ebytes.As<uint8_t>(), b_eoff.As<uint32_t>(),
                                b_elen.As<uint32_t>(), row_count, dst_out, device_id, stream);
                        }
                    }
                }
            }
        }
    }

    const uint64_t valid_words = (row_count + 63ULL) / 64ULL;
    ScopedTcrBuf b_off(device_id), b_len(device_id), b_val(device_id), b_data(device_id),
        b_scan_tmp(device_id), b_meta(device_id);
    if (!b_off.Alloc((row_count + 1ULL) * sizeof(uint32_t)) ||
        !b_len.Alloc(row_count * sizeof(uint32_t)) ||
        !b_val.Alloc(valid_words * sizeof(uint64_t)) ||
        !b_meta.Alloc(16u)) {
        return TQEX_STRING_ERR_DEVICE_ALLOC;
    }
    if (HipFail(hipMemsetAsync(b_meta.ptr, 0, 16u, stream))) return TQEX_STRING_ERR_KERNEL_LAUNCH;
    auto *d_flags = b_meta.As<uint32_t>();
    auto *d_total = reinterpret_cast<unsigned long long *>(d_flags + 2);

    size_t scan_tmp_bytes = 0u;
    if (HipFail(tqex_tcr_prim::InclusiveSum(nullptr, scan_tmp_bytes, b_len.As<uint32_t>(),
                                            b_off.As<uint32_t>() + 1, static_cast<size_t>(row_count),
                                            stream))) {
        return TQEX_STRING_ERR_KERNEL_LAUNCH;
    }
    if (!b_scan_tmp.Alloc(scan_tmp_bytes)) return TQEX_STRING_ERR_DEVICE_ALLOC;

    const uint32_t grid = GridBlocksFor(row_count);
    if (src.kind == kInVNativeFsst) {
        RegexReplaceRowMeasureKernel<true, MaxSlots><<<grid, kBlockThreads, 0, stream>>>(
            src, d_prog, d_rew, row_count, b_len.As<uint32_t>(), b_off.As<uint32_t>(),
            b_val.As<uint64_t>(), d_flags, d_total);
    } else {
        RegexReplaceRowMeasureKernel<false, MaxSlots><<<grid, kBlockThreads, 0, stream>>>(
            src, d_prog, d_rew, row_count, b_len.As<uint32_t>(), b_off.As<uint32_t>(),
            b_val.As<uint64_t>(), d_flags, d_total);
    }

    struct MetaPod {
        uint32_t flags[2];
        unsigned long long total_bytes;
    } h_meta{};
    if (HipFail(hipGetLastError()) ||
        HipFail(tqex_tcr_prim::InclusiveSum(b_scan_tmp.ptr, scan_tmp_bytes, b_len.As<uint32_t>(),
                                            b_off.As<uint32_t>() + 1, static_cast<size_t>(row_count),
                                            stream)) ||
        HipFail(hipMemcpyAsync(&h_meta, b_meta.ptr, sizeof(h_meta), hipMemcpyDeviceToHost,
                               stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TQEX_STRING_ERR_KERNEL_LAUNCH;
    }
    if ((h_meta.flags[1] & 1u) != 0u) return TQEX_STRING_ERR_UNSUPPORTED_OP;
    if ((h_meta.flags[1] & 2u) != 0u) return TQEX_STRING_ERR_BUFFER_TOO_SMALL;
    const uint64_t total_bytes = static_cast<uint64_t>(h_meta.total_bytes);
    if (total_bytes > kMaxExtOutBytes) return TQEX_STRING_ERR_BUFFER_TOO_SMALL;

    if (total_bytes > 0ULL) {
        if (!b_data.Alloc(total_bytes)) {
            return TQEX_STRING_ERR_DEVICE_ALLOC;
        }
        if (src.kind == kInVNativeFsst) {
            RegexReplaceRowWriteKernel<true, MaxSlots><<<grid, kBlockThreads, 0, stream>>>(
                src, d_prog, d_rew, row_count, b_off.As<uint32_t>(), b_data.As<uint8_t>());
        } else {
            RegexReplaceRowWriteKernel<false, MaxSlots><<<grid, kBlockThreads, 0, stream>>>(
                src, d_prog, d_rew, row_count, b_off.As<uint32_t>(), b_data.As<uint8_t>());
        }
        if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) {
            return TQEX_STRING_ERR_KERNEL_LAUNCH;
        }
    }

    dst_out->dtype = TQEX_TCR_VARCHAR;
    dst_out->storage_kind = TQEX_TCR_STORAGE_FLAT;
    dst_out->row_count = row_count;
    dst_out->byte_count = total_bytes;
    dst_out->data = b_data.Release();
    dst_out->offsets = static_cast<uint32_t *>(b_off.Release());
    dst_out->lengths = static_cast<uint32_t *>(b_len.Release());
    if (h_meta.flags[0] != 0u) {
        dst_out->valid_bits = static_cast<uint64_t *>(b_val.Release());
        dst_out->has_nulls = 1u;
    } else {
        dst_out->valid_bits = nullptr;
        dst_out->has_nulls = 0u;
    }
    return TQEX_STRING_OK;
}

inline int32_t EvalRegexReplaceHost(const TqexTcrColumnView *src_col, const char *h_pattern,
                                    uint32_t pattern_len, const char *h_rewrite,
                                    uint32_t rewrite_len, const char *h_options_or_null,
                                    uint32_t options_len, uint64_t slice_row_offset,
                                    uint64_t slice_row_count, TqexTcrColumnView *dst_out,
                                    int32_t device_id) {
    if (!src_col || !dst_out) return TQEX_STRING_ERR_INVALID_ARG;
    if (pattern_len > 0u && !h_pattern) return TQEX_STRING_ERR_INVALID_ARG;
    if (rewrite_len > 0u && !h_rewrite) return TQEX_STRING_ERR_INVALID_ARG;
    if (options_len > 0u && !h_options_or_null) return TQEX_STRING_ERR_INVALID_ARG;

    bool ci = false;
    bool dotall = false;
    bool global = false;
    for (uint32_t i = 0u; i < options_len; ++i) {
        const char o = h_options_or_null[i];
        if (o == 'i') ci = true;
        else if (o == 'c') ci = false;
        else if (o == 'g') global = true;
        else if (o == 's') dotall = true;
        else if (o == 'p') dotall = false;
        else return TQEX_STRING_ERR_UNSUPPORTED_OP;
    }

    RegexRewriteDev h_rew{};
    uint8_t group_slot_map[kRegexMaxGroups + 1u]{};
    uint32_t max_group_ref = 0u;
    if (!ParseRegexRewriteHost(reinterpret_cast<const uint8_t *>(h_rewrite), rewrite_len, global,
                               h_rew, group_slot_map, max_group_ref)) {
        return TQEX_STRING_ERR_UNSUPPORTED_OP;
    }

    RegexProgramDev h_prog{};
    RegexHostCompiler comp(reinterpret_cast<const uint8_t *>(h_pattern), pattern_len, ci, dotall,
                           group_slot_map, h_prog);
    if (!comp.Compile()) return TQEX_STRING_ERR_UNSUPPORTED_OP;
    if (max_group_ref > h_prog.num_groups) return TQEX_STRING_ERR_UNSUPPORTED_OP;

    const int32_t dev_rc = ValidateDevice(device_id);
    if (dev_rc != TQEX_STRING_OK) return dev_rc;

    std::vector<std::shared_ptr<GpuColEntry>> pinned;
    std::shared_ptr<GpuVarcharNativeCompCol> vnative;
    std::shared_ptr<GpuVarcharDictCol> vdict;
    ExtStrInputDev src{};
    const int32_t res_rc = ResolveStringInput(*src_col, src, pinned, &vnative, &vdict);
    if (res_rc != TQEX_STRING_OK) return res_rc;

    uint64_t row_count = 0ULL;
    const int32_t sl_rc =
        ApplySliceToExtStrInput(src, slice_row_offset, slice_row_count, row_count);
    if (sl_rc != TQEX_STRING_OK) return sl_rc;

    std::memset(dst_out, 0, sizeof(*dst_out));
    if (row_count == 0ULL) {
        dst_out->dtype = TQEX_TCR_VARCHAR;
        dst_out->storage_kind = TQEX_TCR_STORAGE_FLAT;
        return TQEX_STRING_OK;
    }

    hipStream_t stream = nullptr;
    ScopedTcrBuf b_prog(device_id), b_rew(device_id);
    if (!b_prog.Alloc(sizeof(RegexProgramDev)) || !b_rew.Alloc(sizeof(RegexRewriteDev))) {
        return TQEX_STRING_ERR_DEVICE_ALLOC;
    }
    if (HipFail(hipMemcpyAsync(b_prog.ptr, &h_prog, sizeof(RegexProgramDev), hipMemcpyHostToDevice,
                               stream)) ||
        HipFail(hipMemcpyAsync(b_rew.ptr, &h_rew, sizeof(RegexRewriteDev), hipMemcpyHostToDevice,
                               stream))) {
        return TQEX_STRING_ERR_KERNEL_LAUNCH;
    }

    DictPushdownHost dph(device_id);
    const bool use_dict = PrepareDictPushdownHost(src, vnative, vdict, row_count, true, device_id,
                                                  stream, dph);

    if (h_rew.num_cap_pairs <= 1u) {
        return LaunchRegexReplaceTyped<2u>(src, dph, use_dict, b_prog.As<RegexProgramDev>(),
                                           b_rew.As<RegexRewriteDev>(), row_count, dst_out,
                                           device_id, stream);
    }
    if (h_rew.num_cap_pairs <= 3u) {
        return LaunchRegexReplaceTyped<6u>(src, dph, use_dict, b_prog.As<RegexProgramDev>(),
                                           b_rew.As<RegexRewriteDev>(), row_count, dst_out,
                                           device_id, stream);
    }
    return LaunchRegexReplaceTyped<20u>(src, dph, use_dict, b_prog.As<RegexProgramDev>(),
                                        b_rew.As<RegexRewriteDev>(), row_count, dst_out, device_id,
                                        stream);
}

// O(|dict|) LocalDict + GlobalDict pushdown for REGEXP_MATCHES / REGEXP_FULL_MATCH.
inline int32_t TryRunDictRegexpBoolHost(const ExtStrInputDev &src,
                                        const std::shared_ptr<GpuVarcharNativeCompCol> &vnative,
                                        const std::shared_ptr<GpuVarcharDictCol> &vdict,
                                        const RegexProgramDev &h_prog, uint64_t rows,
                                        TqexTcrColumnView *dst_out, int32_t device_id) {
    hipStream_t stream = nullptr;
    DictPushdownHost dph(device_id);
    if (!PrepareDictPushdownHost(src, vnative, vdict, rows, false, device_id, stream, dph)) {
        return kDictPushdownFallback;
    }
    const uint64_t valid_words = NumBitmaskWords(rows);
    ScopedTcrBuf b_data(device_id), b_valid(device_id), b_prog(device_id), b_epred(device_id),
        b_flags(device_id);
    if (!b_data.Alloc(rows) || !b_valid.Alloc(valid_words * sizeof(uint64_t)) ||
        !b_prog.Alloc(sizeof(RegexProgramDev)) ||
        !b_epred.Alloc(static_cast<uint64_t>(dph.dev.total_entries)) || !b_flags.Alloc(8u)) {
        return TQEX_STRING_ERR_DEVICE_ALLOC;
    }
    if (HipFail(hipMemsetAsync(b_flags.ptr, 0, 8u, stream)) ||
        HipFail(hipMemcpyAsync(b_prog.ptr, &h_prog, sizeof(RegexProgramDev), hipMemcpyHostToDevice,
                               stream))) {
        return TQEX_STRING_ERR_KERNEL_LAUNCH;
    }
    auto *d_flags = b_flags.As<uint32_t>();
    RegexBoolDictEntryKernel<<<GridBlocksFor(dph.dev.total_entries), kBlockThreads, 0, stream>>>(
        dph.dev, b_prog.As<RegexProgramDev>(), b_epred.As<uint8_t>(), d_flags + 1);
    DictBroadcastBoolKernel<<<GridBlocksFor(rows), kBlockThreads, 0, stream>>>(
        dph.dev, b_epred.As<uint8_t>(), rows, b_data.As<uint8_t>(), b_valid.As<uint64_t>(),
        d_flags);
    uint32_t h_flags[2]{0u, 0u};
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(h_flags, d_flags, 8u, hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TQEX_STRING_ERR_KERNEL_LAUNCH;
    }
    if (h_flags[1] != 0u) return TQEX_STRING_ERR_UNSUPPORTED_OP;
    dst_out->data = b_data.Release();
    if (h_flags[0] != 0u) {
        dst_out->valid_bits = static_cast<uint64_t *>(b_valid.Release());
        dst_out->has_nulls = 1u;
    } else {
        dst_out->valid_bits = nullptr;
        dst_out->has_nulls = 0u;
    }
    dst_out->row_count = rows;
    dst_out->byte_count = rows;
    return TQEX_STRING_OK;
}

// O(|dict|) LocalDict + GlobalDict pushdown for REGEXP_EXTRACT.
inline int32_t TryRunDictRegexpExtractHost(const ExtStrInputDev &src,
                                           const std::shared_ptr<GpuVarcharNativeCompCol> &vnative,
                                           const std::shared_ptr<GpuVarcharDictCol> &vdict,
                                           const RegexProgramDev &h_prog, uint64_t rows,
                                           TqexTcrColumnView *dst_out, int32_t device_id) {
    hipStream_t stream = nullptr;
    DictPushdownHost dph(device_id);
    if (!PrepareDictPushdownHost(src, vnative, vdict, rows, true, device_id, stream, dph)) {
        return kDictPushdownFallback;
    }
    const uint32_t n_ent = dph.dev.total_entries;
    ScopedTcrBuf b_prog(device_id), b_erel(device_id), b_elen(device_id), b_eoff(device_id),
        b_emeta(device_id), b_escan(device_id), b_ebytes(device_id);
    if (!b_prog.Alloc(sizeof(RegexProgramDev)) ||
        !b_erel.Alloc(static_cast<uint64_t>(n_ent) * sizeof(uint32_t)) ||
        !b_elen.Alloc(static_cast<uint64_t>(n_ent) * sizeof(uint32_t)) ||
        !b_eoff.Alloc((static_cast<uint64_t>(n_ent) + 1ULL) * sizeof(uint32_t)) ||
        !b_emeta.Alloc(16u)) {
        return kDictPushdownFallback;
    }
    if (HipFail(hipMemsetAsync(b_emeta.ptr, 0, 16u, stream)) ||
        HipFail(hipMemcpyAsync(b_prog.ptr, &h_prog, sizeof(RegexProgramDev), hipMemcpyHostToDevice,
                               stream))) {
        return TQEX_STRING_ERR_KERNEL_LAUNCH;
    }
    auto *d_eflags = b_emeta.As<uint32_t>();
    auto *d_etotal = reinterpret_cast<unsigned long long *>(d_eflags + 2);
    size_t escan_bytes = 0u;
    if (HipFail(tqex_tcr_prim::InclusiveSum(nullptr, escan_bytes, b_elen.As<uint32_t>(),
                                            b_eoff.As<uint32_t>() + 1, n_ent, stream)) ||
        !b_escan.Alloc(escan_bytes)) {
        return kDictPushdownFallback;
    }
    const uint32_t egrid = GridBlocksFor(n_ent);
    RegexExtractDictMeasureKernel<<<egrid, kBlockThreads, 0, stream>>>(
        dph.dev, b_prog.As<RegexProgramDev>(), b_erel.As<uint32_t>(), b_elen.As<uint32_t>(),
        b_eoff.As<uint32_t>(), d_eflags, d_etotal);
    struct MetaPod {
        uint32_t flags[2];
        unsigned long long total_bytes;
    } h_emeta{};
    if (HipFail(hipGetLastError()) ||
        HipFail(tqex_tcr_prim::InclusiveSum(b_escan.ptr, escan_bytes, b_elen.As<uint32_t>(),
                                            b_eoff.As<uint32_t>() + 1, n_ent, stream)) ||
        HipFail(hipMemcpyAsync(&h_emeta, b_emeta.ptr, sizeof(h_emeta), hipMemcpyDeviceToHost,
                               stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TQEX_STRING_ERR_KERNEL_LAUNCH;
    }
    if (h_emeta.flags[1] != 0u) return TQEX_STRING_ERR_UNSUPPORTED_OP;
    const uint64_t dict_bytes = static_cast<uint64_t>(h_emeta.total_bytes);
    if (dict_bytes > MaxDictMaterializeBytes(device_id) || dict_bytes > kMaxExtOutBytes) {
        return kDictPushdownFallback;
    }
    if (dict_bytes > 0ULL) {
        if (!b_ebytes.Alloc(dict_bytes)) return kDictPushdownFallback;
        RegexExtractDictWriteKernel<<<egrid, kBlockThreads, 0, stream>>>(
            dph.dev, b_erel.As<uint32_t>(), b_elen.As<uint32_t>(), b_eoff.As<uint32_t>(),
            b_ebytes.As<uint8_t>());
        if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) {
            return TQEX_STRING_ERR_KERNEL_LAUNCH;
        }
    }
    return BroadcastDictVarcharOutput(dph.dev, b_ebytes.As<uint8_t>(), b_eoff.As<uint32_t>(),
                                      b_elen.As<uint32_t>(), rows, dst_out, device_id, stream);
}

} // namespace tqex_string_ext
