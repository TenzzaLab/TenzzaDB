// SPDX-License-Identifier: Apache-2.0
// Bounded Thompson-NFA & RE2-Exact PikeVM GPU Regex Engine (MATCHES, FULL_MATCH, EXTRACT,
// and General REGEXP_REPLACE with \0..\9 capture rewrites, 'g' global replace, and O(|dict|)
// LocalDict/GlobalDict pushdown). Portable across NVIDIA CUDA & AMD ROCm HIP (wave32/wave64 safe).
#pragma once

#include "string/string_dict_ops.hpp"

#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

namespace tenzza::string::ext {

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
    uint8_t fast_class_plus = 0u;       // 1 iff pure greedy <RX_CLASS>+
    uint8_t fast_class_idx = 0u;        // class index for fast_class_plus
    uint8_t has_first_mask = 0u;        // 1 iff 128-bit ASCII first-byte skip mask valid
    uint8_t first_match_non_ascii = 0u; // 1 iff first token can match non-ASCII
    uint8_t req_lit_len = 0u;           // 3..16 iff mandatory ASCII literal pre-filter valid
    uint8_t req_lit_ci = 0u;            // 1 iff ASCII case-insensitive pre-filter
    uint8_t _pad_req[2]{};
    uint8_t req_lit[16]{};
    uint64_t first_mask_lo = 0ULL;
    uint64_t first_mask_hi = 0ULL;
    RegexInst insts[kRegexMaxStates]{};
    RegexCharClass classes[kRegexMaxClasses]{};
};

struct RegexRewriteToken {
    uint8_t is_group = 0u; // 0 = literal span in lit_buf, 1 = capture slot pair index
    uint8_t slot_pair = 0u;
    uint16_t lit_off = 0u;
    uint16_t lit_len = 0u;
    uint16_t lit_cp_len = 0u;
};

struct RegexRewriteDev {
    uint32_t num_tokens = 0u;
    uint32_t num_cap_pairs = 1u; // always includes group 0 at pair 0
    uint8_t global_replace = 0u;
    uint8_t has_group_ref = 0u;
    uint8_t _pad[2]{};
    uint32_t lit_total_bytes = 0u;
    uint32_t lit_total_cps = 0u;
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
        uint32_t cps = 0u;
        for (uint32_t k = 0u; k < cur_lit_len; ++k) {
            if ((out_rew.lit_buf[cur_lit_start + k] & 0xC0u) != 0x80u) ++cps;
        }
        RegexRewriteToken tok{};
        tok.is_group = 0u;
        tok.lit_off = static_cast<uint16_t>(cur_lit_start);
        tok.lit_len = static_cast<uint16_t>(cur_lit_len);
        tok.lit_cp_len = static_cast<uint16_t>(cps);
        out_rew.tokens[out_rew.num_tokens++] = tok;
        out_rew.lit_total_bytes += cur_lit_len;
        out_rew.lit_total_cps += cps;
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
                out_rew.has_group_ref = 1u;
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

        // Fast-path 1: single greedy char-class '+' (e.g. [0-9]+, \d+, \s+, \w+, [a-z]+).
        auto skip_eps = [&](uint8_t pc) -> uint8_t {
            for (uint32_t steps = 0u; steps < prog_.num_insts && pc < prog_.num_insts; ++steps) {
                const uint8_t op = prog_.insts[pc].op;
                if (op == RX_SAVE || op == RX_JMP) {
                    pc = prog_.insts[pc].out1;
                } else {
                    break;
                }
            }
            return pc;
        };
        const uint8_t c_pc = skip_eps(static_cast<uint8_t>(prog_.start_pc));
        if (c_pc < prog_.num_insts && prog_.insts[c_pc].op == RX_CLASS &&
            prog_.insts[c_pc].arg < prog_.num_classes) {
            const uint8_t s_pc = prog_.insts[c_pc].out1;
            if (s_pc < prog_.num_insts && prog_.insts[s_pc].op == RX_SPLIT &&
                prog_.insts[s_pc].out1 == c_pc) {
                const uint8_t e_pc = skip_eps(prog_.insts[s_pc].out2);
                if (e_pc < prog_.num_insts && prog_.insts[e_pc].op == RX_MATCH) {
                    prog_.fast_class_plus = 1u;
                    prog_.fast_class_idx = static_cast<uint8_t>(prog_.insts[c_pc].arg);
                }
            }
        }

        // Fast-path 2: 128-bit ASCII first-byte mask for quick-skipping non-matching positions.
        bool vis[kRegexMaxStates]{};
        uint8_t q[kRegexMaxStates]{};
        uint32_t qh = 0u, qt = 0u;
        if (prog_.start_pc < prog_.num_insts) {
            vis[prog_.start_pc] = true;
            q[qt++] = static_cast<uint8_t>(prog_.start_pc);
        }
        bool can_empty = false;
        uint64_t f_lo = 0ULL, f_hi = 0ULL;
        uint8_t f_non_ascii = 0u;
        auto q_push = [&](uint8_t npc) {
            if (npc < prog_.num_insts && !vis[npc] && qt < kRegexMaxStates) {
                vis[npc] = true;
                q[qt++] = npc;
            }
        };
        while (qh < qt) {
            const RegexInst &ins = prog_.insts[q[qh++]];
            if (ins.op == RX_JMP || ins.op == RX_SAVE || ins.op == RX_ANCHOR_START) {
                q_push(ins.out1);
            } else if (ins.op == RX_SPLIT) {
                q_push(ins.out1);
                q_push(ins.out2);
            } else if (ins.op == RX_MATCH || ins.op == RX_ANCHOR_END) {
                can_empty = true;
                break;
            } else if (ins.op == RX_CHAR) {
                RegexCharClass tmp{};
                ClassSetBit(tmp, static_cast<uint8_t>(ins.arg), ci_);
                f_lo |= tmp.lo;
                f_hi |= tmp.hi;
            } else if (ins.op == RX_UTF8_LIT) {
                f_non_ascii = 1u;
            } else if (ins.op == RX_ANY) {
                f_lo |= dotall_ ? ~0ULL : (~(1ULL << static_cast<uint32_t>('\n')));
                f_hi = ~0ULL;
                f_non_ascii = 1u;
            } else if (ins.op == RX_CLASS && ins.arg < prog_.num_classes) {
                const RegexCharClass &cc = prog_.classes[ins.arg];
                f_lo |= cc.lo;
                f_hi |= cc.hi;
                f_non_ascii |= cc.match_non_ascii;
            }
        }
        if (!can_empty && !(f_lo == ~0ULL && f_hi == ~0ULL && f_non_ascii != 0u)) {
            prog_.has_first_mask = 1u;
            prog_.first_match_non_ascii = f_non_ascii;
            prog_.first_mask_lo = f_lo;
            prog_.first_mask_hi = f_hi;
        }

        // Fast-path 3: mandatory contiguous ASCII literal substring (dominator of accept_pc).
        auto reaches_accept = [&](uint32_t skip_pc) -> bool {
            uint64_t v0 = 0ULL, v1 = 0ULL;
            uint8_t st[kRegexMaxStates];
            uint32_t sp = 0u;
            auto push = [&](uint8_t pc) {
                if (pc >= prog_.num_insts || pc == skip_pc) return;
                uint64_t &w = (pc < 64u) ? v0 : v1;
                const uint64_t bit = 1ULL << (pc & 63u);
                if ((w & bit) == 0ULL) { w |= bit; st[sp++] = pc; }
            };
            push(static_cast<uint8_t>(prog_.start_pc));
            while (sp > 0u) {
                const uint8_t pc = st[--sp];
                if (pc == prog_.accept_pc) return true;
                const RegexInst &ins = prog_.insts[pc];
                if (ins.op == RX_SPLIT) { push(ins.out1); push(ins.out2); }
                else if (ins.op != RX_MATCH) { push(ins.out1); }
            }
            return false;
        };
        if (reaches_accept(kRegexMaxStates)) {
            for (uint32_t s = 0u; s < prog_.num_insts; ++s) {
                if (prog_.insts[s].op != RX_CHAR || reaches_accept(s)) continue;
                uint8_t run[16];
                uint32_t rlen = 0u, cur = s;
                while (rlen < 16u && cur < prog_.num_insts && prog_.insts[cur].op == RX_CHAR) {
                    run[rlen++] = static_cast<uint8_t>(prog_.insts[cur].arg);
                    cur = skip_eps(prog_.insts[cur].out1);
                }
                if (rlen >= 3u && rlen >= prog_.req_lit_len) {
                    prog_.req_lit_len = static_cast<uint8_t>(rlen);
                    prog_.req_lit_ci = prog_.case_insensitive;
                    std::memcpy(prog_.req_lit, run, rlen);
                }
            }
        }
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
            if (!Emit(RegexInst{RX_SPLIT, 0u, 0u, 0u, 0u}, sp)) return false;
            if (!lazy) prog_.insts[sp].out1 = atom.start;
            else prog_.insts[sp].out2 = atom.start;
            const uint8_t exit_slot = lazy ? 0u : 1u;
            if (q == static_cast<uint8_t>('*') || q == static_cast<uint8_t>('+')) {
                Patch(atom.outs, sp);
                out = MakeSingleFrag(q == static_cast<uint8_t>('+') ? atom.start : sp,
                                     atom.inst_lo, prog_.num_insts, sp, exit_slot);
                return true;
            }
            out = Frag{sp, atom.inst_lo, prog_.num_insts, atom.outs};
            return out.outs.Push(sp, exit_slot);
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
            const uint8_t exit_slot = lazy ? 0u : 1u;
            if (has_comma && !has_n) {
                Frag tail{};
                if (m == 0u) tail = atom;
                else if (!CloneFrag(proto, tail)) return false;
                uint8_t sp = 0u;
                if (!Emit(RegexInst{RX_SPLIT, 0u, 0u, 0u, 0u}, sp)) return false;
                Patch(tail.outs, sp);
                if (!lazy) prog_.insts[sp].out1 = tail.start;
                else prog_.insts[sp].out2 = tail.start;
                append_frag(MakeSingleFrag(sp, tail.inst_lo, prog_.num_insts, sp, exit_slot));
            } else if (has_comma && has_n) {
                for (uint32_t i = m; i < n; ++i) {
                    Frag opt_body{};
                    if (m == 0u && i == 0u) opt_body = atom;
                    else if (!CloneFrag(proto, opt_body)) return false;
                    uint8_t sp = 0u;
                    if (!Emit(RegexInst{RX_SPLIT, 0u, 0u, 0u, 0u}, sp)) return false;
                    if (!lazy) prog_.insts[sp].out1 = opt_body.start;
                    else prog_.insts[sp].out2 = opt_body.start;
                    Frag opt{sp, opt_body.inst_lo, prog_.num_insts, opt_body.outs};
                    if (!opt.outs.Push(sp, exit_slot)) return false;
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
        if (ch == '^' || ch == '$' || ch == '.') {
            ++pos_;
            const uint8_t op = (ch == '^') ? RX_ANCHOR_START : ((ch == '$') ? RX_ANCHOR_END : RX_ANY);
            uint8_t pc = 0u;
            if (!Emit(RegexInst{op, 0u, 0u, 0u, 0u}, pc)) return false;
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
        const uint32_t step = tenzza::string::utf8_case::DecodeUtf8CodepointForward(pat_ + pos_, len_ - pos_, cp);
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

__device__ __forceinline__ uint32_t FirstMaskSkipPosDev(const RegexProgramDev &prog,
                                                        const uint8_t *p, uint32_t len,
                                                        uint32_t pos) {
    const bool skip_non_ascii = (prog.first_match_non_ascii == 0u && prog.case_insensitive == 0u);
    while (pos < len) {
        const uint8_t b = p[pos];
        if (b < 0x80u) {
            const bool hit = (b < 64u) ? (((prog.first_mask_lo >> b) & 1ULL) != 0ULL)
                                       : (((prog.first_mask_hi >> (b - 64u)) & 1ULL) != 0ULL);
            if (hit) break;
            ++pos;
        } else if (skip_non_ascii) {
            ++pos;
        } else {
            break;
        }
    }
    return pos;
}

__device__ __forceinline__ bool HasReqLitDev(const RegexProgramDev &prog, const uint8_t *p,
                                             uint32_t len) {
    const uint32_t rlen = static_cast<uint32_t>(prog.req_lit_len);
    if (rlen < 3u) return true;
    if (len < rlen) {
        if (prog.req_lit_ci != 0u) {
            for (uint32_t k = 0u; k < len; ++k) {
                if (p[k] == 0xC5u || p[k] == 0xE2u) return true;
            }
        }
        return false;
    }
    const uint8_t f = prog.req_lit[0], l = prog.req_lit[rlen - 1u];
    const uint32_t last_off = rlen - 1u, limit = len - rlen;
    if (prog.req_lit_ci == 0u) {
        for (uint32_t i = 0u; i <= limit; ++i) {
            if (p[i] == f && p[i + last_off] == l) {
                uint32_t k = 1u;
                while (k < last_off && p[i + k] == prog.req_lit[k]) ++k;
                if (k == last_off) return true;
            }
        }
        return false;
    }
    for (uint32_t i = 0u; i <= limit; ++i) {
        const uint8_t b0 = p[i];
        if (b0 == 0xC5u || b0 == 0xE2u) return true;
        if (RxAsciiLower(b0) == f && RxAsciiLower(p[i + last_off]) == l) {
            uint32_t k = 1u;
            while (k < last_off && RxAsciiLower(p[i + k]) == prog.req_lit[k]) ++k;
            if (k == last_off) return true;
        }
    }
    for (uint32_t i = limit + 1u; i < len; ++i) {
        if (p[i] == 0xC5u || p[i] == 0xE2u) return true;
    }
    return false;
}

__device__ __forceinline__ bool EvalRegexBoolDev(const RegexProgramDev &prog, const uint8_t *p,
                                                 uint32_t len, bool &unsup_out) {
    unsup_out = false;
    if (prog.req_lit_len >= 3u && !HasReqLitDev(prog, p, len)) return false;
    uint64_t cur_lo = 0ULL, cur_hi = 0ULL;
    BitsetSet(cur_lo, cur_hi, prog.start_pc);
    const bool allow_restart = (prog.full_match == 0u) && (prog.anchored_start == 0u);

    uint32_t pos = 0u;
    if (prog.has_first_mask != 0u && allow_restart) {
        pos = FirstMaskSkipPosDev(prog, p, len, 0u);
        if (pos >= len) return false;
    }
    for (;;) {
        EpsilonClosureBool(prog, pos, len, cur_lo, cur_hi);
        if (BitsetTest(cur_lo, cur_hi, prog.accept_pc)) {
            if (prog.full_match == 0u || pos == len) return true;
        }
        if (pos >= len) return false;

        uint32_t cp = 0u;
        uint32_t step = tenzza::string::utf8_case::DecodeUtf8CodepointForward(p + pos, len - pos, cp);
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
        if (allow_restart) {
            if (nxt_lo == 0ULL && nxt_hi == 0ULL && prog.has_first_mask != 0u) {
                pos = FirstMaskSkipPosDev(prog, p, len, pos);
                if (pos >= len) return false;
            }
            BitsetSet(nxt_lo, nxt_hi, prog.start_pc);
        }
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
        auto push_f = [&](uint8_t npc) {
            if (sp < 256u) { stk_pc[sp] = npc; stk_s[sp] = cs; stk_e[sp] = ce; ++sp; }
        };
        if (inst.op == RX_JMP) {
            push_f(inst.out1);
        } else if (inst.op == RX_SPLIT) {
            if (sp + 1u < 256u) { push_f(inst.out2); push_f(inst.out1); }
        } else if (inst.op == RX_SAVE) {
            if (inst.slot == 0u) cs = pos;
            else ce = pos;
            push_f(inst.out1);
        } else if (inst.op == RX_ANCHOR_START) {
            if (pos == 0u) push_f(inst.out1);
        } else if (inst.op == RX_ANCHOR_END) {
            if (pos == len) push_f(inst.out1);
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
    if (prog.req_lit_len >= 3u && !HasReqLitDev(prog, p, len)) return;

    const bool allow_restart = (prog.anchored_start == 0u);
    uint32_t pos = 0u;
    if (prog.has_first_mask != 0u && allow_restart) {
        pos = FirstMaskSkipPosDev(prog, p, len, 0u);
        if (pos >= len) return;
    }
    PikeThread cur[kRegexMaxPikeThreads];
    PikeThread nxt[kRegexMaxPikeThreads];
    uint32_t cur_n = 0u;
    uint64_t vis_lo = 0ULL, vis_hi = 0ULL;
    PikeAddThread(prog, pos, len, static_cast<uint8_t>(prog.start_pc), kRegexNoCap, kRegexNoCap,
                  vis_lo, vis_hi, cur, cur_n);

    bool matched = false;
    uint32_t best_s = kRegexNoCap;
    uint32_t best_e = kRegexNoCap;
    for (;;) {
        uint32_t cp = 0u;
        uint32_t step = 0u;
        bool valid_utf8 = false;
        if (pos < len) {
            step = tenzza::string::utf8_case::DecodeUtf8CodepointForward(p + pos, len - pos, cp);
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
        uint32_t adv_pos = next_pos;
        if (!matched && allow_restart) {
            if (nxt_n == 0u && prog.has_first_mask != 0u) {
                adv_pos = FirstMaskSkipPosDev(prog, p, len, adv_pos);
                if (adv_pos >= len) break;
            }
            PikeAddThread(prog, adv_pos, len, static_cast<uint8_t>(prog.start_pc), kRegexNoCap,
                          kRegexNoCap, nvis_lo, nvis_hi, nxt, nxt_n);
        } else if (nxt_n == 0u) {
            break;
        }
        for (uint32_t i = 0u; i < nxt_n; ++i) cur[i] = nxt[i];
        cur_n = nxt_n;
        pos = adv_pos;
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

struct RegexBoolHybridOp {
    using HostArgs = const RegexProgramDev *;
    struct Shared { RegexProgramDev prog; };
    static __device__ __forceinline__ void LoadShared(HostArgs d_prog, Shared &s) {
        LoadRegexProgToShared(d_prog, s.prog);
    }
    static __device__ __forceinline__ bool EvalBool(const Shared &s, const uint8_t *p,
                                                    uint32_t len, bool &unsup) {
        return EvalRegexBoolDev(s.prog, p, len, unsup);
    }
};

__global__ void RegexBoolDictEntryKernel(DictPushdownDev dp,
                                         const RegexProgramDev *__restrict__ d_prog,
                                         uint8_t *__restrict__ d_entry_match) {
    __shared__ RegexProgramDev s_prog;
    LoadRegexProgToShared(d_prog, s_prog);
    const uint32_t n = dp.total_entries;
    for (uint32_t eid = blockIdx.x * kBlockThreads + threadIdx.x; eid < n;
         eid += gridDim.x * kBlockThreads) {
        const uint8_t *ptr = nullptr;
        uint32_t len = 0u;
        if (ReadDictEntryDev(dp, eid, ptr, len)) {
            bool u = false;
            const bool hit = EvalRegexBoolDev(s_prog, ptr, len, u);
            d_entry_match[eid] = u ? kHybridEntryUnsupBool : (hit ? 1u : 0u);
        } else {
            d_entry_match[eid] = 0u;
        }
    }
}

__global__ void RegexExtractDictMeasureKernel(DictPushdownDev dp,
                                              const RegexProgramDev *__restrict__ d_prog,
                                              uint32_t *__restrict__ d_entry_rel,
                                              uint32_t *__restrict__ d_entry_len,
                                              uint8_t *__restrict__ d_entry_err,
                                              uint32_t *__restrict__ d_entry_off,
                                              unsigned long long *__restrict__ d_total_bytes) {
    __shared__ RegexProgramDev s_prog;
    __shared__ uint64_t s_bytes[kBlockThreads];
    LoadRegexProgToShared(d_prog, s_prog);
    const uint32_t tid = threadIdx.x;
    if (blockIdx.x == 0u && tid == 0u) d_entry_off[0] = 0u;
    uint64_t l_bytes = 0ULL;
    const uint32_t n = dp.total_entries;
    for (uint32_t eid = blockIdx.x * kBlockThreads + tid; eid < n;
         eid += gridDim.x * kBlockThreads) {
        const uint8_t *ptr = nullptr;
        uint32_t len = 0u;
        uint32_t rel = 0u;
        uint32_t olen = 0u;
        uint8_t err = 0u;
        if (ReadDictEntryDev(dp, eid, ptr, len)) {
            bool u = false;
            EvalRegexExtractDev(s_prog, ptr, len, rel, olen, u);
            if (u) {
                err = kHybridErrUnsup;
                olen = 0u;
            }
        }
        d_entry_rel[eid] = rel;
        d_entry_len[eid] = olen;
        d_entry_err[eid] = err;
        l_bytes += olen;
    }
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
    if (prog.req_lit_len >= 3u && !HasReqLitDev(prog, p + search_pos, len - search_pos)) {
        return false;
    }

    const bool allow_restart = (prog.anchored_start == 0u);
    uint32_t pos = search_pos;
    if (prog.has_first_mask != 0u && allow_restart) {
        pos = FirstMaskSkipPosDev(prog, p, len, pos);
        if (pos >= len) return false;
    }

    uint32_t empty_caps[MaxSlots];
    for (uint32_t k = 0u; k < MaxSlots; ++k) empty_caps[k] = kRegexNoCap;

    PikeRepThread<MaxSlots> cur[kRegexMaxPikeThreads];
    PikeRepThread<MaxSlots> nxt[kRegexMaxPikeThreads];
    uint32_t cur_n = 0u;
    uint64_t vis_lo = 0ULL, vis_hi = 0ULL;
    PikeRepAddThread<MaxSlots>(prog, pos, len, static_cast<uint8_t>(prog.start_pc),
                               empty_caps, vis_lo, vis_hi, cur, cur_n, unsup_out);
    if (unsup_out) return false;

    bool matched = false;
    for (;;) {
        uint32_t cp = 0u;
        uint32_t step = 0u;
        bool valid_utf8 = false;
        if (pos < len) {
            step = tenzza::string::utf8_case::DecodeUtf8CodepointForward(p + pos, len - pos, cp);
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
        uint32_t adv_pos = next_pos;
        if (!matched && allow_restart) {
            if (nxt_n == 0u && prog.has_first_mask != 0u) {
                adv_pos = FirstMaskSkipPosDev(prog, p, len, adv_pos);
                if (adv_pos >= len) break;
            }
            PikeRepAddThread<MaxSlots>(prog, adv_pos, len, static_cast<uint8_t>(prog.start_pc),
                                       empty_caps, nvis_lo, nvis_hi, nxt, nxt_n, unsup_out);
            if (unsup_out) return false;
        } else if (nxt_n == 0u) {
            break;
        }
        for (uint32_t i = 0u; i < nxt_n; ++i) cur[i] = nxt[i];
        cur_n = nxt_n;
        pos = adv_pos;
    }

    return matched && best_caps[0] != kRegexNoCap && best_caps[1] != kRegexNoCap &&
           best_caps[1] >= best_caps[0] && best_caps[1] <= len;
}

__device__ __forceinline__ bool FastClassMatchesAtDev(const RegexCharClass &cc,
                                                      uint8_t case_insensitive,
                                                      const uint8_t *p, uint32_t len,
                                                      uint32_t pos, uint32_t &step_out,
                                                      bool &unsup_out) {
    const uint8_t b = p[pos];
    if (b < 0x80u) {
        step_out = 1u;
        return (b < 64u) ? (((cc.lo >> b) & 1ULL) != 0ULL)
                         : (((cc.hi >> (b - 64u)) & 1ULL) != 0ULL);
    }
    if (cc.match_non_ascii == 0u && case_insensitive == 0u) {
        step_out = 1u;
        return false;
    }
    uint32_t cp = 0u;
    const uint32_t adv = tenzza::string::utf8_case::DecodeUtf8CodepointForward(p + pos, len - pos, cp);
    if (adv == 0u) {
        step_out = 1u;
        return false;
    }
    if (case_insensitive != 0u && (cp == 0x017Fu || cp == 0x212Au)) {
        unsup_out = true;
        step_out = adv;
        return false;
    }
    step_out = adv;
    return cc.match_non_ascii != 0u;
}

enum RegexRepMode : uint8_t {
    kRepMeasure = 0u,
    kRepWrite = 1u,
    kRepLenBytes = 2u,
    kRepLenUtf8 = 3u,
};

template <RegexRepMode Mode>
__device__ __forceinline__ bool EvalFastClassPlusCoreDev(
    const RegexProgramDev &prog, const RegexRewriteDev &rew, const uint8_t *p, uint32_t len,
    uint8_t *dst, uint64_t &acc_out, bool &unsup_out, bool &ovf_out) {
    acc_out = 0ULL;
    unsup_out = false;
    ovf_out = false;
    const RegexCharClass cc = prog.classes[prog.fast_class_idx];
    (void)dst;
    const uint32_t rlen = rew.lit_total_bytes;
    const bool global = (rew.global_replace != 0u);
    uint64_t acc = 0ULL;
    uint32_t i = 0u;
    while (i < len) {
        uint32_t step = 1u;
        const bool hit = FastClassMatchesAtDev(cc, prog.case_insensitive, p, len, i, step, unsup_out);
        if (unsup_out) return false;
        if (!hit) {
            if constexpr (Mode == kRepLenUtf8) {
                acc += (step > 1u || (p[i] & 0xC0u) != 0x80u) ? 1ULL : 0ULL;
            } else if constexpr (Mode == kRepLenBytes) {
                acc += step;
            } else {
                if (acc + step > kMaxU32) { ovf_out = true; return false; }
                if constexpr (Mode == kRepWrite) {
                    for (uint32_t k = 0u; k < step; ++k) dst[acc + k] = p[i + k];
                }
                acc += step;
            }
            i += step;
            continue;
        }
        i += step;
        while (i < len) {
            uint32_t s2 = 1u;
            const bool h2 = FastClassMatchesAtDev(cc, prog.case_insensitive, p, len, i, s2, unsup_out);
            if (unsup_out) return false;
            if (!h2) break;
            i += s2;
        }
        if constexpr (Mode == kRepLenUtf8) {
            acc += static_cast<uint64_t>(rew.lit_total_cps);
        } else if constexpr (Mode == kRepLenBytes) {
            acc += static_cast<uint64_t>(rlen);
        } else if (rlen > 0u) {
            if (acc + rlen > kMaxU32) { ovf_out = true; return false; }
            if constexpr (Mode == kRepWrite) CopyBytesSimple(dst + acc, rew.lit_buf, rlen);
            acc += rlen;
        }
        if (!global) {
            const uint32_t rem = len - i;
            if (rem > 0u) {
                if constexpr (Mode == kRepLenUtf8) {
                    acc += static_cast<uint64_t>(CountUtf8CpsDev(p + i, rem));
                } else if constexpr (Mode == kRepLenBytes) {
                    acc += rem;
                } else {
                    if (acc + rem > kMaxU32) { ovf_out = true; return false; }
                    if constexpr (Mode == kRepWrite) CopyBytesSimple(dst + acc, p + i, rem);
                    acc += rem;
                }
            }
            break;
        }
    }
    acc_out = acc;
    return true;
}

template <RegexRepMode Mode, uint32_t MaxSlots>
__device__ __forceinline__ bool EvalRegexReplaceCoreDev(const RegexProgramDev &prog,
                                                        const RegexRewriteDev &rew,
                                                        const uint8_t *p, uint32_t len,
                                                        uint8_t *dst, uint64_t &acc_out,
                                                        bool &unsup_out, bool &ovf_out) {
    if (prog.fast_class_plus != 0u && rew.has_group_ref == 0u) {
        return EvalFastClassPlusCoreDev<Mode>(prog, rew, p, len, dst, acc_out, unsup_out, ovf_out);
    }
    (void)dst;
    acc_out = 0ULL;
    unsup_out = false;
    ovf_out = false;
    uint64_t acc = 0ULL;

    auto emit_span = [&](const uint8_t *src_b, uint32_t nbytes) -> bool {
        if (nbytes == 0u) return true;
        if constexpr (Mode == kRepLenUtf8) {
            acc += static_cast<uint64_t>(CountUtf8CpsDev(src_b, nbytes));
            return true;
        } else if constexpr (Mode == kRepLenBytes) {
            acc += static_cast<uint64_t>(nbytes);
            return true;
        } else {
            if (acc + nbytes > kMaxU32) { ovf_out = true; return false; }
            if constexpr (Mode == kRepWrite) CopyBytesSimple(dst + acc, src_b, nbytes);
            acc += nbytes;
            return true;
        }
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
            uint32_t adv = tenzza::string::utf8_case::DecodeUtf8CodepointForward(
                p + search_pos, len - search_pos, cp_dummy);
            search_pos += (adv == 0u) ? 1u : adv;
            continue;
        }

        if (m0 > last_emit && !emit_span(p + last_emit, m0 - last_emit)) return false;

        for (uint32_t ti = 0u; ti < rew.num_tokens; ++ti) {
            const RegexRewriteToken &tok = rew.tokens[ti];
            if (tok.is_group == 0u) {
                if constexpr (Mode == kRepLenUtf8) {
                    acc += static_cast<uint64_t>(tok.lit_cp_len);
                } else if constexpr (Mode == kRepLenBytes) {
                    acc += static_cast<uint64_t>(tok.lit_len);
                } else if (!emit_span(rew.lit_buf + tok.lit_off, tok.lit_len)) {
                    return false;
                }
            } else {
                const uint32_t si = static_cast<uint32_t>(tok.slot_pair) * 2u;
                if (si + 1u < MaxSlots) {
                    const uint32_t cs = caps[si];
                    const uint32_t ce = caps[si + 1u];
                    if (cs != kRegexNoCap && ce != kRegexNoCap && ce >= cs && ce <= len) {
                        if (!emit_span(p + cs, ce - cs)) return false;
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
            uint32_t adv = tenzza::string::utf8_case::DecodeUtf8CodepointForward(p + m1, len - m1, cp_dummy);
            search_pos = m1 + ((adv == 0u) ? 1u : adv);
        } else {
            search_pos = m1;
        }
    }

    if (last_emit < len && !emit_span(p + last_emit, len - last_emit)) return false;
    acc_out = acc;
    return true;
}

template <bool CountUtf8, uint32_t MaxSlots>
__device__ __forceinline__ int64_t EvalRegexReplaceLenDev(const RegexProgramDev &prog,
                                                          const RegexRewriteDev &rew,
                                                          const uint8_t *p, uint32_t len,
                                                          bool &unsup_out) {
    uint64_t acc = 0ULL;
    bool ovf_dummy = false;
    constexpr RegexRepMode kMode = CountUtf8 ? kRepLenUtf8 : kRepLenBytes;
    (void)EvalRegexReplaceCoreDev<kMode, MaxSlots>(prog, rew, p, len, nullptr, acc, unsup_out,
                                                   ovf_dummy);
    return static_cast<int64_t>(acc);
}

template <bool Write, uint32_t MaxSlots>
__device__ __forceinline__ bool EvalRegexReplaceSpanDev(const RegexProgramDev &prog,
                                                        const RegexRewriteDev &rew,
                                                        const uint8_t *p, uint32_t len,
                                                        uint8_t *dst, uint32_t &out_len,
                                                        bool &unsup_out, bool &ovf_out) {
    uint64_t acc = 0ULL;
    constexpr RegexRepMode kMode = Write ? kRepWrite : kRepMeasure;
    const bool ok =
        EvalRegexReplaceCoreDev<kMode, MaxSlots>(prog, rew, p, len, dst, acc, unsup_out, ovf_out);
    out_len = ok ? static_cast<uint32_t>(acc) : 0u;
    return ok;
}

struct RegexReplaceDevArgs {
    const RegexProgramDev *d_prog = nullptr;
    const RegexRewriteDev *d_rew = nullptr;
};

__device__ __forceinline__ void LoadRegexProgAndRew(const RegexProgramDev *__restrict__ d_prog,
                                                    const RegexRewriteDev *__restrict__ d_rew,
                                                    RegexProgramDev &s_prog,
                                                    RegexRewriteDev &s_rew) {
    LoadRegexProgToShared(d_prog, s_prog);
    if (threadIdx.x == 0u) s_rew = *d_rew;
    __syncthreads();
}

template <bool AllowFsst, typename Fn>
__device__ __forceinline__ void WithExtStrBytesDev(const ExtStrRowRawOrFsst &sp, Fn &&fn,
                                                   bool &unsup_out) {
    if (!sp.is_fsst) {
        fn(sp.ptr, sp.len);
    } else if constexpr (AllowFsst) {
        uint8_t dec[kFsstStackBufBytes];
        uint32_t dl = 0u;
        if (FsstDecompressBoundedDev(sp.ptr, sp.len, sp.fsst_syms, sp.fsst_slens, dec,
                                     kFsstStackBufBytes, dl)) {
            fn(dec, dl);
        } else {
            unsup_out = true;
        }
    } else {
        unsup_out = true;
    }
}

template <uint32_t MaxSlots, bool CountUtf8>
struct RegexReplaceHybridOp {
    using HostArgs = RegexReplaceDevArgs;
    struct Shared {
        RegexProgramDev prog;
        RegexRewriteDev rew;
    };
    static __device__ __forceinline__ void LoadShared(HostArgs args, Shared &s) {
        LoadRegexProgAndRew(args.d_prog, args.d_rew, s.prog, s.rew);
    }
    static __device__ __forceinline__ int64_t EvalI64(const Shared &s, const uint8_t *p,
                                                      uint32_t len, bool &unsup) {
        return EvalRegexReplaceLenDev<CountUtf8, MaxSlots>(s.prog, s.rew, p, len, unsup);
    }
    static __device__ __forceinline__ void EvalVarcharMeasure(const Shared &s, const uint8_t *p,
                                                              uint32_t len, uint32_t &out_len,
                                                              bool &unsup, bool &ovf) {
        (void)EvalRegexReplaceSpanDev<false, MaxSlots>(s.prog, s.rew, p, len, nullptr, out_len,
                                                       unsup, ovf);
    }
    static __device__ __forceinline__ void EvalVarcharWrite(const Shared &s, const uint8_t *p,
                                                            uint32_t len, uint8_t *dst) {
        uint32_t olen = 0u;
        bool unsup = false, ovf = false;
        (void)EvalRegexReplaceSpanDev<true, MaxSlots>(s.prog, s.rew, p, len, dst, olen, unsup, ovf);
    }
};

template <bool CountUtf8, uint32_t MaxSlots>
__global__ void RegexReplaceDictI64Kernel(DictPushdownDev dp,
                                          const RegexProgramDev *__restrict__ d_prog,
                                          const RegexRewriteDev *__restrict__ d_rew,
                                          int64_t *__restrict__ d_entry_res) {
    __shared__ RegexProgramDev s_prog;
    __shared__ RegexRewriteDev s_rew;
    LoadRegexProgAndRew(d_prog, d_rew, s_prog, s_rew);
    for (uint32_t eid = blockIdx.x * kBlockThreads + threadIdx.x; eid < dp.total_entries;
         eid += gridDim.x * kBlockThreads) {
        const uint8_t *ptr = nullptr;
        uint32_t len = 0u;
        if (ReadDictEntryDev(dp, eid, ptr, len)) {
            bool u = false;
            const int64_t v = EvalRegexReplaceLenDev<CountUtf8, MaxSlots>(s_prog, s_rew, ptr, len, u);
            d_entry_res[eid] = u ? kHybridEntryUnsupI64 : v;
        } else {
            d_entry_res[eid] = 0LL;
        }
    }
}

template <bool AllowFsst, bool CountUtf8, uint32_t MaxSlots>
__global__ void RegexReplaceRowI64Kernel(ExtStrInputDev src,
                                         const RegexProgramDev *__restrict__ d_prog,
                                         const RegexRewriteDev *__restrict__ d_rew,
                                         uint64_t row_count, int64_t *__restrict__ dst_i64,
                                         uint64_t *__restrict__ dst_valid,
                                         uint32_t *__restrict__ d_flags) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ RegexProgramDev s_prog;
    __shared__ RegexRewriteDev s_rew;
    __shared__ BlockVNativeSegCache s_cache;
    LoadRegexProgAndRew(d_prog, d_rew, s_prog, s_rew);
    const uint32_t tid = threadIdx.x;
    uint32_t l_null = 0u, l_unsup = 0u;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += static_cast<uint64_t>(gridDim.x) * kBlockThreads) {
        LoadBlockVNativeSegCache(src, br, row_count, s_cache);
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        if (row < row_count) {
            ExtStrRowRawOrFsst sp{};
            int64_t val = 0LL;
            if (ReadExtStrRowSpanCachedDev(src, row, &s_cache, sp)) {
                vf = 1u;
                bool u = false;
                WithExtStrBytesDev<AllowFsst>(sp, [&](const uint8_t *bp, uint32_t bl) {
                    val = EvalRegexReplaceLenDev<CountUtf8, MaxSlots>(s_prog, s_rew, bp, bl, u);
                }, u);
                if (u) l_unsup = 1u;
            } else {
                l_null = 1u;
            }
            dst_i64[row] = val;
        }
        PackBlockValidBits(s_valid, vf, br, row_count, dst_valid);
    }
    if (l_null != 0u) atomicOr(&d_flags[0], 1u);
    if (l_unsup != 0u) atomicOr(&d_flags[1], 1u);
}

template <uint32_t MaxSlots>
__global__ void RegexReplaceDictMeasureKernel(DictPushdownDev dp,
                                              const RegexProgramDev *__restrict__ d_prog,
                                              const RegexRewriteDev *__restrict__ d_rew,
                                              uint32_t *__restrict__ d_entry_len,
                                              uint8_t *__restrict__ d_entry_err,
                                              uint32_t *__restrict__ d_entry_off,
                                              unsigned long long *__restrict__ d_total_bytes) {
    __shared__ RegexProgramDev s_prog;
    __shared__ RegexRewriteDev s_rew;
    __shared__ uint64_t s_bytes[kBlockThreads];
    LoadRegexProgAndRew(d_prog, d_rew, s_prog, s_rew);
    const uint32_t tid = threadIdx.x;
    if (blockIdx.x == 0u && tid == 0u) d_entry_off[0] = 0u;
    uint64_t l_bytes = 0ULL;
    for (uint32_t eid = blockIdx.x * kBlockThreads + tid; eid < dp.total_entries;
         eid += gridDim.x * kBlockThreads) {
        const uint8_t *ptr = nullptr;
        uint32_t len = 0u, olen = 0u;
        uint8_t err = 0u;
        if (ReadDictEntryDev(dp, eid, ptr, len)) {
            bool unsup = false, ovf = false;
            (void)EvalRegexReplaceSpanDev<false, MaxSlots>(s_prog, s_rew, ptr, len, nullptr, olen,
                                                           unsup, ovf);
            err = (unsup ? kHybridErrUnsup : 0u) | (ovf ? kHybridErrOvf : 0u);
            if (err != 0u) olen = 0u;
        }
        d_entry_err[eid] = err;
        d_entry_len[eid] = olen;
        l_bytes += olen;
    }
    BlockAccumBytes(s_bytes, l_bytes, d_total_bytes);
}

template <uint32_t MaxSlots>
__global__ void RegexReplaceDictWriteKernel(DictPushdownDev dp,
                                            const RegexProgramDev *__restrict__ d_prog,
                                            const RegexRewriteDev *__restrict__ d_rew,
                                            const uint8_t *__restrict__ d_entry_err,
                                            const uint32_t *__restrict__ d_entry_off,
                                            uint8_t *__restrict__ d_entry_bytes) {
    __shared__ RegexProgramDev s_prog;
    __shared__ RegexRewriteDev s_rew;
    LoadRegexProgAndRew(d_prog, d_rew, s_prog, s_rew);
    for (uint32_t eid = blockIdx.x * kBlockThreads + threadIdx.x; eid < dp.total_entries;
         eid += gridDim.x * kBlockThreads) {
        if (d_entry_err != nullptr && d_entry_err[eid] != 0u) continue;
        const uint8_t *ptr = nullptr;
        uint32_t len = 0u, olen = 0u;
        if (!ReadDictEntryDev(dp, eid, ptr, len)) continue;
        bool unsup = false, ovf = false;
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
    LoadRegexProgAndRew(d_prog, d_rew, s_prog, s_rew);
    const uint32_t tid = threadIdx.x;
    if (blockIdx.x == 0u && tid == 0u) dst_offsets[0] = 0u;
    uint32_t l_null = 0u, l_err = 0u;
    uint64_t l_bytes = 0ULL;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += static_cast<uint64_t>(gridDim.x) * kBlockThreads) {
        LoadBlockVNativeSegCache(src, br, row_count, s_cache);
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        if (row < row_count) {
            ExtStrRowRawOrFsst sp{};
            uint32_t olen = 0u;
            if (ReadExtStrRowSpanCachedDev(src, row, &s_cache, sp)) {
                vf = 1u;
                bool unsup = false, ovf = false;
                WithExtStrBytesDev<AllowFsst>(sp, [&](const uint8_t *bp, uint32_t bl) {
                    (void)EvalRegexReplaceSpanDev<false, MaxSlots>(
                        s_prog, s_rew, bp, bl, nullptr, olen, unsup, ovf);
                }, unsup);
                if (unsup) l_err |= 1u;
                if (ovf) l_err |= 2u;
                l_bytes += olen;
            } else {
                l_null = 1u;
            }
            d_row_len[row] = olen;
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
    LoadRegexProgAndRew(d_prog, d_rew, s_prog, s_rew);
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
        bool unsup = false, ovf = false;
        WithExtStrBytesDev<AllowFsst>(sp, [&](const uint8_t *bp, uint32_t bl) {
            (void)EvalRegexReplaceSpanDev<true, MaxSlots>(s_prog, s_rew, bp, bl, dst, olen, unsup, ovf);
        }, unsup);
    }
}

template <bool CountUtf8, uint32_t MaxSlots>
inline int32_t LaunchRegexReplaceLenTyped(
    const ExtStrInputDev &src, const std::shared_ptr<GpuVarcharNativeCompCol> &vnative,
    const DictPushdownHost &dph, bool use_dict, const RegexProgramDev *d_prog,
    const RegexRewriteDev *d_rew, uint64_t row_count, TenzzaColumnView *dst_out, int32_t device_id,
    hipStream_t stream) {
    if ((src.kind == kInVNativeNoFsst || src.kind == kInVNativeFsst) && vnative) {
        const int32_t hrc = RunHybridVNativeI64Host<RegexReplaceHybridOp<MaxSlots, CountUtf8>>(
            src, vnative, RegexReplaceDevArgs{d_prog, d_rew}, row_count, dst_out, device_id,
            stream);
        if (hrc != 1) return hrc;
    }

    const uint64_t valid_words = (row_count + 63ULL) / 64ULL;
    ScopedDeviceBuf b_data(device_id), b_val(device_id), b_flags(device_id), b_eres(device_id);
    uint32_t h_flags[2]{0u, 0u};
    StreamSyncGuard guard(stream);
    if (!b_data.Alloc(row_count * sizeof(int64_t)) ||
        !b_val.Alloc(valid_words * sizeof(uint64_t)) || !b_flags.Alloc(8u)) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }
    guard.dirty = true;
    if (HipFail(hipMemsetAsync(b_flags.ptr, 0, 8u, stream))) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    auto *d_flags = b_flags.As<uint32_t>();

    if (use_dict) {
        if (!b_eres.Alloc(static_cast<uint64_t>(dph.dev.total_entries) * sizeof(int64_t))) {
            return TENZZA_STRING_ERR_DEVICE_ALLOC;
        }
        RegexReplaceDictI64Kernel<CountUtf8, MaxSlots>
            <<<GridBlocksFor(dph.dev.total_entries), kBlockThreads, 0, stream>>>(
                dph.dev, d_prog, d_rew, b_eres.As<int64_t>());
        DictBroadcastI64Kernel<<<GridBlocksFor(row_count), kBlockThreads, 0, stream>>>(
            dph.dev, b_eres.As<int64_t>(), row_count, b_data.As<int64_t>(), b_val.As<uint64_t>(),
            d_flags);
    } else {
        const uint32_t grid = GridBlocksFor(row_count);
        if (src.kind == kInVNativeFsst)
            RegexReplaceRowI64Kernel<true, CountUtf8, MaxSlots><<<grid, kBlockThreads, 0, stream>>>(
                src, d_prog, d_rew, row_count, b_data.As<int64_t>(), b_val.As<uint64_t>(), d_flags);
        else
            RegexReplaceRowI64Kernel<false, CountUtf8, MaxSlots><<<grid, kBlockThreads, 0, stream>>>(
                src, d_prog, d_rew, row_count, b_data.As<int64_t>(), b_val.As<uint64_t>(), d_flags);
    }
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(h_flags, d_flags, 8u, hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    guard.dirty = false;
    if (h_flags[1] != 0u) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
    dst_out->dtype = TENZZA_DTYPE_I64;
    dst_out->storage_kind = TENZZA_STORAGE_FLAT;
    dst_out->row_count = row_count;
    dst_out->byte_count = row_count * sizeof(int64_t);
    dst_out->d_data = b_data.Release();
    dst_out->d_valid_bits = (h_flags[0] != 0u) ? static_cast<uint64_t *>(b_val.Release()) : nullptr;
    dst_out->has_nulls = (h_flags[0] != 0u) ? 1u : 0u;
    return TENZZA_STRING_OK;
}

template <uint32_t MaxSlots>
inline int32_t TryDictRegexReplaceTyped(const DictPushdownHost &dph,
                                        const RegexProgramDev *d_prog,
                                        const RegexRewriteDev *d_rew, uint64_t row_count,
                                        TenzzaColumnView *dst_out, int32_t device_id,
                                        hipStream_t stream) {
    const uint32_t n_ent = dph.dev.total_entries;
    ScopedDeviceBuf b_elen(device_id), b_eerr(device_id), b_eoff(device_id), b_etotal(device_id),
        b_escan(device_id), b_ebytes(device_id);
    unsigned long long h_etotal = 0ULL;
    StreamSyncGuard guard(stream);
    if (!b_elen.Alloc(static_cast<uint64_t>(n_ent) * sizeof(uint32_t)) ||
        !b_eerr.Alloc(static_cast<uint64_t>(n_ent)) ||
        !b_eoff.Alloc((static_cast<uint64_t>(n_ent) + 1ULL) * sizeof(uint32_t)) ||
        !b_etotal.Alloc(sizeof(unsigned long long))) {
        return kDictPushdownFallback;
    }
    guard.dirty = true;
    size_t escan_bytes = 0u;
    if (HipFail(hipMemsetAsync(b_etotal.ptr, 0, sizeof(unsigned long long), stream)) ||
        HipFail(tenzza::runtime::prim::InclusiveSum(nullptr, escan_bytes, b_elen.As<uint32_t>(),
                                            b_eoff.As<uint32_t>() + 1, n_ent, stream)) ||
        !b_escan.Alloc(escan_bytes)) {
        return kDictPushdownFallback;
    }
    const uint32_t egrid = GridBlocksFor(n_ent);
    auto *d_etotal = b_etotal.As<unsigned long long>();
    RegexReplaceDictMeasureKernel<MaxSlots><<<egrid, kBlockThreads, 0, stream>>>(
        dph.dev, d_prog, d_rew, b_elen.As<uint32_t>(), b_eerr.As<uint8_t>(), b_eoff.As<uint32_t>(),
        d_etotal);
    if (HipFail(hipGetLastError()) ||
        HipFail(tenzza::runtime::prim::InclusiveSum(b_escan.ptr, escan_bytes, b_elen.As<uint32_t>(),
                                            b_eoff.As<uint32_t>() + 1, n_ent, stream)) ||
        HipFail(hipMemcpyAsync(&h_etotal, d_etotal, sizeof(unsigned long long),
                               hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return kDictPushdownFallback;
    }
    guard.dirty = false;
    const uint64_t dict_bytes = static_cast<uint64_t>(h_etotal);
    if (dict_bytes > MaxDictMaterializeBytes(device_id) || dict_bytes > kMaxExtOutBytes) {
        return kDictPushdownFallback;
    }
    if (dict_bytes > 0ULL) {
        if (!b_ebytes.Alloc(dict_bytes)) return kDictPushdownFallback;
        guard.dirty = true;
        RegexReplaceDictWriteKernel<MaxSlots><<<egrid, kBlockThreads, 0, stream>>>(
            dph.dev, d_prog, d_rew, b_eerr.As<uint8_t>(), b_eoff.As<uint32_t>(),
            b_ebytes.As<uint8_t>());
        if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        guard.dirty = false;
    }
    return BroadcastDictVarcharOutput(dph.dev, b_ebytes.As<uint8_t>(), b_eoff.As<uint32_t>(),
                                      b_elen.As<uint32_t>(), row_count, dst_out, device_id, stream,
                                      b_eerr.As<uint8_t>());
}

template <uint32_t MaxSlots>
inline int32_t LaunchRegexReplaceTyped(
    const ExtStrInputDev &src, const std::shared_ptr<GpuVarcharNativeCompCol> &vnative,
    const DictPushdownHost &dph, bool use_dict, const RegexProgramDev *d_prog,
    const RegexRewriteDev *d_rew, uint64_t row_count, TenzzaColumnView *dst_out, int32_t device_id,
    hipStream_t stream) {
    if ((src.kind == kInVNativeNoFsst || src.kind == kInVNativeFsst) && vnative) {
        const int32_t hrc = RunHybridVNativeVarcharHost<RegexReplaceHybridOp<MaxSlots, false>>(
            src, vnative, RegexReplaceDevArgs{d_prog, d_rew}, row_count, dst_out, device_id,
            stream);
        if (hrc != 1) return hrc;
    }
    if (use_dict) {
        const int32_t drc =
            TryDictRegexReplaceTyped<MaxSlots>(dph, d_prog, d_rew, row_count, dst_out, device_id, stream);
        if (drc != kDictPushdownFallback) return drc;
    }

    const uint64_t valid_words = (row_count + 63ULL) / 64ULL;
    ScopedDeviceBuf b_off(device_id), b_len(device_id), b_val(device_id), b_data(device_id),
        b_scan_tmp(device_id), b_meta(device_id);
    struct MetaPod { uint32_t flags[2]; unsigned long long total_bytes; } h_meta{};
    StreamSyncGuard guard(stream);
    if (!b_off.Alloc((row_count + 1ULL) * sizeof(uint32_t)) ||
        !b_len.Alloc(row_count * sizeof(uint32_t)) ||
        !b_val.Alloc(valid_words * sizeof(uint64_t)) || !b_meta.Alloc(16u)) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }
    guard.dirty = true;
    if (HipFail(hipMemsetAsync(b_meta.ptr, 0, 16u, stream))) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    auto *d_flags = b_meta.As<uint32_t>();
    auto *d_total = reinterpret_cast<unsigned long long *>(d_flags + 2);

    size_t scan_tmp_bytes = 0u;
    if (HipFail(tenzza::runtime::prim::InclusiveSum(nullptr, scan_tmp_bytes, b_len.As<uint32_t>(),
                                            b_off.As<uint32_t>() + 1,
                                            static_cast<size_t>(row_count), stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    if (!b_scan_tmp.Alloc(scan_tmp_bytes)) return TENZZA_STRING_ERR_DEVICE_ALLOC;

    const uint32_t grid = GridBlocksFor(row_count);
    if (src.kind == kInVNativeFsst)
        RegexReplaceRowMeasureKernel<true, MaxSlots><<<grid, kBlockThreads, 0, stream>>>(
            src, d_prog, d_rew, row_count, b_len.As<uint32_t>(), b_off.As<uint32_t>(),
            b_val.As<uint64_t>(), d_flags, d_total);
    else
        RegexReplaceRowMeasureKernel<false, MaxSlots><<<grid, kBlockThreads, 0, stream>>>(
            src, d_prog, d_rew, row_count, b_len.As<uint32_t>(), b_off.As<uint32_t>(),
            b_val.As<uint64_t>(), d_flags, d_total);
    if (HipFail(hipGetLastError()) ||
        HipFail(tenzza::runtime::prim::InclusiveSum(b_scan_tmp.ptr, scan_tmp_bytes, b_len.As<uint32_t>(),
                                            b_off.As<uint32_t>() + 1,
                                            static_cast<size_t>(row_count), stream)) ||
        HipFail(hipMemcpyAsync(&h_meta, b_meta.ptr, sizeof(h_meta), hipMemcpyDeviceToHost, stream)) ||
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
        if (src.kind == kInVNativeFsst)
            RegexReplaceRowWriteKernel<true, MaxSlots><<<grid, kBlockThreads, 0, stream>>>(
                src, d_prog, d_rew, row_count, b_off.As<uint32_t>(), b_data.As<uint8_t>());
        else
            RegexReplaceRowWriteKernel<false, MaxSlots><<<grid, kBlockThreads, 0, stream>>>(
                src, d_prog, d_rew, row_count, b_off.As<uint32_t>(), b_data.As<uint8_t>());
        if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        guard.dirty = false;
    }

    dst_out->dtype = TENZZA_DTYPE_VARCHAR;
    dst_out->storage_kind = TENZZA_STORAGE_FLAT;
    dst_out->row_count = row_count;
    dst_out->byte_count = total_bytes;
    dst_out->d_data = b_data.Release();
    dst_out->d_offs = static_cast<uint32_t *>(b_off.Release());
    dst_out->d_lens = static_cast<uint32_t *>(b_len.Release());
    dst_out->d_valid_bits = (h_meta.flags[0] != 0u) ? static_cast<uint64_t *>(b_val.Release()) : nullptr;
    dst_out->has_nulls = (h_meta.flags[0] != 0u) ? 1u : 0u;
    return TENZZA_STRING_OK;
}

template <uint32_t MaxSlots>
inline int32_t DispatchRegexReplaceMode(
    uint32_t out_mode, const ExtStrInputDev &src,
    const std::shared_ptr<GpuVarcharNativeCompCol> &vnative, const DictPushdownHost &dph,
    bool use_dict, const RegexProgramDev *d_prog, const RegexRewriteDev *d_rew, uint64_t row_count,
    TenzzaColumnView *dst_out, int32_t device_id, hipStream_t stream) {
    if (out_mode == TENZZA_RXREP_OUT_LENGTH_UTF8) {
        return LaunchRegexReplaceLenTyped<true, MaxSlots>(
            src, vnative, dph, use_dict, d_prog, d_rew, row_count, dst_out, device_id, stream);
    }
    if (out_mode == TENZZA_RXREP_OUT_LENGTH_BYTES) {
        return LaunchRegexReplaceLenTyped<false, MaxSlots>(
            src, vnative, dph, use_dict, d_prog, d_rew, row_count, dst_out, device_id, stream);
    }
    return LaunchRegexReplaceTyped<MaxSlots>(
        src, vnative, dph, use_dict, d_prog, d_rew, row_count, dst_out, device_id, stream);
}

inline int32_t EvalRegexReplaceHost(const TenzzaColumnView *src_col, const char *h_pattern,
                                    uint32_t pattern_len, const char *h_rewrite,
                                    uint32_t rewrite_len, const char *h_options_or_null,
                                    uint32_t options_len, uint64_t slice_row_offset,
                                    uint64_t slice_row_count, TenzzaColumnView *dst_out,
                                    int32_t device_id) {
    if (!src_col || !dst_out) return TENZZA_STRING_ERR_INVALID_ARG;
    if (pattern_len > 0u && !h_pattern) return TENZZA_STRING_ERR_INVALID_ARG;
    if (rewrite_len > 0u && !h_rewrite) return TENZZA_STRING_ERR_INVALID_ARG;
    if (options_len > 0u && !h_options_or_null) return TENZZA_STRING_ERR_INVALID_ARG;

    uint32_t out_mode = TENZZA_RXREP_OUT_VARCHAR;
    if (dst_out->dtype == TENZZA_DTYPE_I64 && dst_out->store_table_hash == TENZZA_RXREP_OUT_MODE_MAGIC &&
        (dst_out->store_col_idx == TENZZA_RXREP_OUT_LENGTH_UTF8 ||
         dst_out->store_col_idx == TENZZA_RXREP_OUT_LENGTH_BYTES)) {
        out_mode = dst_out->store_col_idx;
    }

    bool ci = false, dotall = false, global = false;
    for (uint32_t i = 0u; i < options_len; ++i) {
        const char o = h_options_or_null[i];
        if (o == 'i') ci = true;
        else if (o == 'c') ci = false;
        else if (o == 'g') global = true;
        else if (o == 's') dotall = true;
        else if (o == 'p') dotall = false;
        else return TENZZA_STRING_ERR_UNSUPPORTED_OP;
    }

    RegexRewriteDev h_rew{};
    uint8_t group_slot_map[kRegexMaxGroups + 1u]{};
    uint32_t max_group_ref = 0u;
    if (!ParseRegexRewriteHost(reinterpret_cast<const uint8_t *>(h_rewrite), rewrite_len, global,
                               h_rew, group_slot_map, max_group_ref)) {
        return TENZZA_STRING_ERR_UNSUPPORTED_OP;
    }

    RegexProgramDev h_prog{};
    RegexHostCompiler comp(reinterpret_cast<const uint8_t *>(h_pattern), pattern_len, ci, dotall,
                           group_slot_map, h_prog);
    if (!comp.Compile() || max_group_ref > h_prog.num_groups) {
        return TENZZA_STRING_ERR_UNSUPPORTED_OP;
    }

    const int32_t dev_rc = ValidateDevice(device_id);
    if (dev_rc != TENZZA_STRING_OK) return dev_rc;

    std::vector<std::shared_ptr<GpuColEntry>> pinned;
    std::shared_ptr<GpuVarcharNativeCompCol> vnative;
    std::shared_ptr<GpuVarcharDictCol> vdict;
    ExtStrInputDev src{};
    const int32_t res_rc = ResolveStringInput(*src_col, src, pinned, &vnative, &vdict);
    if (res_rc != TENZZA_STRING_OK) return res_rc;

    uint64_t row_count = 0ULL;
    const int32_t sl_rc = ApplySliceToExtStrInput(src, slice_row_offset, slice_row_count, row_count);
    if (sl_rc != TENZZA_STRING_OK) return sl_rc;

    std::memset(dst_out, 0, sizeof(*dst_out));
    if (row_count == 0ULL) {
        dst_out->dtype = (out_mode == TENZZA_RXREP_OUT_VARCHAR) ? TENZZA_DTYPE_VARCHAR : TENZZA_DTYPE_I64;
        dst_out->storage_kind = TENZZA_STORAGE_FLAT;
        return TENZZA_STRING_OK;
    }

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST, kScratchAlign, device_id);
    if (!sc || !sc.Ensure(kScratchAlign, kScratchAlign, device_id)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;

    ScopedDeviceBuf b_prog(device_id), b_rew(device_id);
    DictPushdownHost dph(device_id);
    StreamSyncGuard guard(stream);

    if (!b_prog.Alloc(sizeof(RegexProgramDev)) || !b_rew.Alloc(sizeof(RegexRewriteDev))) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }
    guard.dirty = true;
    if (HipFail(hipMemcpyAsync(b_prog.ptr, &h_prog, sizeof(RegexProgramDev), hipMemcpyHostToDevice,
                               stream)) ||
        HipFail(hipMemcpyAsync(b_rew.ptr, &h_rew, sizeof(RegexRewriteDev), hipMemcpyHostToDevice,
                               stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }

    const bool use_dict =
        (src.kind == kInGlobalDict)
            ? PrepareDictPushdownHost(src, vnative, vdict, row_count,
                                      out_mode == TENZZA_RXREP_OUT_VARCHAR, device_id, stream, dph)
            : false;

    const auto *d_prog = b_prog.As<RegexProgramDev>();
    const auto *d_rew = b_rew.As<RegexRewriteDev>();
    int32_t rc = TENZZA_STRING_ERR_UNSUPPORTED_OP;
    if (h_rew.num_cap_pairs <= 1u) {
        rc = DispatchRegexReplaceMode<2u>(out_mode, src, vnative, dph, use_dict, d_prog, d_rew,
                                          row_count, dst_out, device_id, stream);
    } else if (h_rew.num_cap_pairs <= 3u) {
        rc = DispatchRegexReplaceMode<6u>(out_mode, src, vnative, dph, use_dict, d_prog, d_rew,
                                          row_count, dst_out, device_id, stream);
    } else {
        rc = DispatchRegexReplaceMode<20u>(out_mode, src, vnative, dph, use_dict, d_prog, d_rew,
                                           row_count, dst_out, device_id, stream);
    }
    if (rc == TENZZA_STRING_OK) guard.dirty = false;
    return rc;
}

// Hybrid VNative (LocalDict + SMEM FSST + Uncomp) + GlobalDict pushdown for REGEXP_MATCHES/FULL_MATCH.
inline int32_t TryRunDictRegexpBoolHost(const ExtStrInputDev &src,
                                        const std::shared_ptr<GpuVarcharNativeCompCol> &vnative,
                                        const std::shared_ptr<GpuVarcharDictCol> &vdict,
                                        const RegexProgramDev &h_prog, uint64_t rows,
                                        TenzzaColumnView *dst_out, int32_t device_id) {
    const bool is_vnative =
        (src.kind == kInVNativeNoFsst || src.kind == kInVNativeFsst) && vnative;
    if (!is_vnative && src.kind != kInGlobalDict) return kDictPushdownFallback;

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST, kScratchAlign, device_id);
    if (!sc || !sc.Ensure(kScratchAlign, kScratchAlign, device_id)) return kDictPushdownFallback;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;

    ScopedDeviceBuf b_prog(device_id), b_data(device_id), b_valid(device_id), b_epred(device_id),
        b_flags(device_id);
    DictPushdownHost dph(device_id);
    uint32_t h_flags[2]{0u, 0u};
    StreamSyncGuard guard(stream);

    if (!b_prog.Alloc(sizeof(RegexProgramDev))) return kDictPushdownFallback;
    guard.dirty = true;
    if (HipFail(hipMemcpyAsync(b_prog.ptr, &h_prog, sizeof(RegexProgramDev), hipMemcpyHostToDevice,
                               stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }

    if (is_vnative) {
        const int32_t hrc = RunHybridVNativeBoolHost<RegexBoolHybridOp>(
            src, vnative, b_prog.As<RegexProgramDev>(), rows, dst_out, device_id, stream);
        if (hrc != 1) {
            if (hrc == TENZZA_STRING_OK) guard.dirty = false;
            return hrc;
        }
    }

    if (!PrepareDictPushdownHost(src, vnative, vdict, rows, false, device_id, stream, dph)) {
        return kDictPushdownFallback;
    }
    const uint64_t valid_words = NumBitmaskWords(rows);
    if (!b_data.Alloc(rows) || !b_valid.Alloc(valid_words * sizeof(uint64_t)) ||
        !b_epred.Alloc(static_cast<uint64_t>(dph.dev.total_entries)) || !b_flags.Alloc(8u)) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }
    if (HipFail(hipMemsetAsync(b_flags.ptr, 0, 8u, stream))) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    auto *d_flags = b_flags.As<uint32_t>();
    RegexBoolDictEntryKernel<<<GridBlocksFor(dph.dev.total_entries), kBlockThreads, 0, stream>>>(
        dph.dev, b_prog.As<RegexProgramDev>(), b_epred.As<uint8_t>());
    DictBroadcastBoolKernel<<<GridBlocksFor(rows), kBlockThreads, 0, stream>>>(
        dph.dev, b_epred.As<uint8_t>(), rows, b_data.As<uint8_t>(), b_valid.As<uint64_t>(),
        d_flags);
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(h_flags, d_flags, 8u, hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    guard.dirty = false;
    if (h_flags[1] != 0u) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
    dst_out->d_data = b_data.Release();
    dst_out->d_valid_bits = (h_flags[0] != 0u) ? static_cast<uint64_t *>(b_valid.Release()) : nullptr;
    dst_out->has_nulls = (h_flags[0] != 0u) ? 1u : 0u;
    dst_out->row_count = rows;
    dst_out->byte_count = rows;
    return TENZZA_STRING_OK;
}

// O(|dict|) LocalDict + GlobalDict pushdown for REGEXP_EXTRACT.
inline int32_t TryRunDictRegexpExtractHost(const ExtStrInputDev &src,
                                           const std::shared_ptr<GpuVarcharNativeCompCol> &vnative,
                                           const std::shared_ptr<GpuVarcharDictCol> &vdict,
                                           const RegexProgramDev &h_prog, uint64_t rows,
                                           TenzzaColumnView *dst_out, int32_t device_id) {
    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST, kScratchAlign, device_id);
    if (!sc || !sc.Ensure(kScratchAlign, kScratchAlign, device_id)) return kDictPushdownFallback;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;

    DictPushdownHost dph(device_id);
    ScopedDeviceBuf b_prog(device_id), b_erel(device_id), b_elen(device_id), b_eerr(device_id),
        b_eoff(device_id), b_etotal(device_id), b_escan(device_id), b_ebytes(device_id);
    unsigned long long h_etotal = 0ULL;
    StreamSyncGuard guard(stream);

    if (!PrepareDictPushdownHost(src, vnative, vdict, rows, true, device_id, stream, dph)) {
        return kDictPushdownFallback;
    }
    guard.dirty = true;
    const uint32_t n_ent = dph.dev.total_entries;
    const uint64_t n64 = static_cast<uint64_t>(n_ent);
    if (!b_prog.Alloc(sizeof(RegexProgramDev)) || !b_erel.Alloc(n64 * sizeof(uint32_t)) ||
        !b_elen.Alloc(n64 * sizeof(uint32_t)) || !b_eerr.Alloc(n64) ||
        !b_eoff.Alloc((n64 + 1ULL) * sizeof(uint32_t)) || !b_etotal.Alloc(sizeof(unsigned long long))) {
        return kDictPushdownFallback;
    }
    if (HipFail(hipMemsetAsync(b_etotal.ptr, 0, sizeof(unsigned long long), stream)) ||
        HipFail(hipMemcpyAsync(b_prog.ptr, &h_prog, sizeof(RegexProgramDev), hipMemcpyHostToDevice,
                               stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    auto *d_etotal = b_etotal.As<unsigned long long>();
    size_t escan_bytes = 0u;
    if (HipFail(tenzza::runtime::prim::InclusiveSum(nullptr, escan_bytes, b_elen.As<uint32_t>(),
                                            b_eoff.As<uint32_t>() + 1, n_ent, stream)) ||
        !b_escan.Alloc(escan_bytes)) {
        return kDictPushdownFallback;
    }
    const uint32_t egrid = GridBlocksFor(n_ent);
    RegexExtractDictMeasureKernel<<<egrid, kBlockThreads, 0, stream>>>(
        dph.dev, b_prog.As<RegexProgramDev>(), b_erel.As<uint32_t>(), b_elen.As<uint32_t>(),
        b_eerr.As<uint8_t>(), b_eoff.As<uint32_t>(), d_etotal);
    if (HipFail(hipGetLastError()) ||
        HipFail(tenzza::runtime::prim::InclusiveSum(b_escan.ptr, escan_bytes, b_elen.As<uint32_t>(),
                                            b_eoff.As<uint32_t>() + 1, n_ent, stream)) ||
        HipFail(hipMemcpyAsync(&h_etotal, d_etotal, sizeof(unsigned long long),
                               hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    guard.dirty = false;
    const uint64_t dict_bytes = static_cast<uint64_t>(h_etotal);
    if (dict_bytes > MaxDictMaterializeBytes(device_id) || dict_bytes > kMaxExtOutBytes) {
        return kDictPushdownFallback;
    }
    if (dict_bytes > 0ULL) {
        if (!b_ebytes.Alloc(dict_bytes)) return kDictPushdownFallback;
        guard.dirty = true;
        RegexExtractDictWriteKernel<<<egrid, kBlockThreads, 0, stream>>>(
            dph.dev, b_erel.As<uint32_t>(), b_elen.As<uint32_t>(), b_eoff.As<uint32_t>(),
            b_ebytes.As<uint8_t>());
        if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        guard.dirty = false;
    }
    return BroadcastDictVarcharOutput(dph.dev, b_ebytes.As<uint8_t>(), b_eoff.As<uint32_t>(),
                                      b_elen.As<uint32_t>(), rows, dst_out, device_id, stream,
                                      b_eerr.As<uint8_t>());
}

} // namespace tenzza::string::ext
