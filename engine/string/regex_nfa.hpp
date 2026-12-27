// SPDX-License-Identifier: Apache-2.0
// Unified Tier-1 General GPU NFA Regex Engine: bounded-state Thompson Bitset NFA and
// leftmost-first PikeVM evaluators layered over single-source IR/compiler/SWAR prefilter
// from engine/common/text_and_format/regex_nfa_ir.hpp (via string/regex_swar_prefilter.hpp).
// Portable across NVIDIA CUDA, AMD ROCm HIP (wave32/wave64), and C++20 host.
#pragma once

#include "tenzza_string_api.h"
#include "common/port/gpu_qualifiers.hpp"
#include "string/regex_swar_prefilter.hpp"

#include <cstdint>

namespace tenzza::string::nfa {

// ---------------------------------------------------------------------------
// Device/Host Bounded-State Thompson Bitset NFA & Leftmost-First PikeVM
// ---------------------------------------------------------------------------

TENZZA_HD TENZZA_FORCEINLINE void NfaBitsetAddClosure(const NfaProgramDev &prog, uint64_t state[4],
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
TENZZA_HD TENZZA_FORCEINLINE bool EvalNfaBoolDev(const NfaProgramDev &prog, const uint8_t *text, uint32_t len) {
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
TENZZA_HD TENZZA_FORCEINLINE void PikeAddThread(const NfaProgramDev &prog, NfaPikeThread<MaxSlots> *list,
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
TENZZA_HD TENZZA_FORCEINLINE bool EvalNfaPikeFindDev(const NfaProgramDev &prog, const uint8_t *text, uint32_t len,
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
TENZZA_HD TENZZA_FORCEINLINE bool EvalNfaReplaceCoreDev(const NfaProgramDev &prog, const NfaRewriteDev &rew,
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
