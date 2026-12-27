// SPDX-License-Identifier: Apache-2.0
// Thin adapter re-exporting single-source SWAR literal prefilter & NFA bytecode IR
// from engine/common/text_and_format/regex_nfa_ir.hpp into tenzza::string::nfa.
// 100% NVIDIA CUDA and AMD ROCm HIP portable (wave32/wave64 safe, zero warp-mask intrinsics).
#pragma once

#include "common/port/gpu_qualifiers.hpp"
#include "common/text_and_format/regex_nfa_ir.hpp"

#include <cstdint>

namespace tenzza::string::nfa {

using namespace tenzza::common::text::nfa;

// Fast whole-row rejection test. Guaranteed zero false negatives when pf was extracted
// from the compiled NFA by ExtractSwarPrefilterFromNfa.
TENZZA_HD TENZZA_FORCEINLINE bool SwarPrefilterMayMatchDev(const SwarPrefilterDesc &pf,
                                                           const uint8_t *text, uint32_t len,
                                                           uint32_t start_pos = 0u) {
    return tenzza::common::text::nfa::SwarPrefilterMayMatch(pf, text, len, start_pos);
}

// Returns earliest byte position >= start_pos where a match can begin when pf.is_match_start != 0.
// Returns len + 1u if no match is possible.
TENZZA_HD TENZZA_FORCEINLINE uint32_t SwarFindFirstMatchStartDev(const SwarPrefilterDesc &pf,
                                                                 const uint8_t *text,
                                                                 uint32_t len,
                                                                 uint32_t start_pos) {
    return tenzza::common::text::nfa::SwarFindFirstMatchStart(pf, text, len, start_pos);
}

} // namespace tenzza::string::nfa
