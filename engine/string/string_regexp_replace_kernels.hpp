// SPDX-License-Identifier: Apache-2.0
// GPU device Thompson-NFA / PikeVM evaluators, hybrid segment op traits, and
// row-level REGEXP_REPLACE kernels. Included by engine/string/string_regexp_replace.hpp.
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).
#if !defined(__CUDACC__) && !defined(__HIPCC__)
#error "string_regexp_replace_kernels.hpp is device-TU-only; never include from host .cpp!"
#endif

#pragma once

namespace tenzza::string::ext {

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
        if (cp < 128u) {
            const uint8_t b = prog.case_insensitive ? RxAsciiLower(static_cast<uint8_t>(cp))
                                                    : static_cast<uint8_t>(cp);
            return static_cast<uint32_t>(b) == inst.arg;
        }
        if (prog.case_insensitive != 0u && valid_utf8) {
            return (cp == 0x017Fu && inst.arg == static_cast<uint32_t>('s')) ||
                   (cp == 0x212Au && inst.arg == static_cast<uint32_t>('k'));
        }
        return false;
    }
    if (inst.op == RX_UTF8_LIT) {
        if (!valid_utf8) return false;
        return (prog.case_insensitive != 0u)
                   ? (tenzza::common::text::utf8_case::Re2CaseFoldCanon(cp) == inst.arg)
                   : (cp == inst.arg);
    }
    if (inst.op == RX_ANY) {
        if (!valid_utf8) return false;
        return (prog.dotall != 0u) ? true : (cp != static_cast<uint32_t>('\n'));
    }
    if (inst.op == RX_CLASS) {
        if (!valid_utf8) return false;
        const RegexCharClass &cc = prog.classes[inst.arg];
        if (cp < 64u) return ((cc.lo >> cp) & 1ULL) != 0ULL;
        if (cp < 128u) return ((cc.hi >> (cp - 64u)) & 1ULL) != 0ULL;
        if (prog.case_insensitive != 0u) {
            if (cp == 0x017Fu) return ((cc.hi >> (static_cast<uint32_t>('s') - 64u)) & 1ULL) != 0ULL;
            if (cp == 0x212Au) return ((cc.hi >> (static_cast<uint32_t>('k') - 64u)) & 1ULL) != 0ULL;
        }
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
    (void)unsup_out;
    step_out = adv;
    if (case_insensitive != 0u) {
        if (cp == 0x017Fu) return ((cc.hi >> (static_cast<uint32_t>('s') - 64u)) & 1ULL) != 0ULL;
        if (cp == 0x212Au) return ((cc.hi >> (static_cast<uint32_t>('k') - 64u)) & 1ULL) != 0ULL;
    }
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
    WithFsstFastOrColdDev<AllowFsst>(sp.ptr, sp.len, sp.is_fsst, sp.fsst_syms, sp.fsst_slens, fn,
                                     unsup_out);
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

} // namespace tenzza::string::ext
