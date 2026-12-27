// SPDX-License-Identifier: LicenseRef-MITNAR-1.0
#pragma once

#include "common/port/gpu_qualifiers.hpp"
#include "common/text_and_format/unicode_case_strip_lut.hpp"

#include <cstdint>

namespace tenzza::common::text {

// Byte captures can cut a UTF-8 sequence. An incomplete sequence takes
// one search step but cannot satisfy a rune instruction, even a negated
// class or dot. A literal U+FFFD remains a regular three-byte character.
inline constexpr uint32_t kInvalidRegexRune = UINT32_MAX;

TENZZA_HD TENZZA_FORCEINLINE uint32_t DecodeRegexRune(const uint8_t *s, uint32_t pos,
                                                       uint32_t len, uint32_t &step) {
    uint32_t cp = 0u;
    step = utf8_case::DecodeUtf8CodepointForward(s + pos, len - pos, cp);
    if (step) return cp;
    step = 1u;
    return kInvalidRegexRune;
}

// RE2 uses ASCII word boundaries. Case-insensitive character classes
// additionally match the two non-ASCII folds that become ASCII letters.
TENZZA_HD TENZZA_FORCEINLINE bool RegexWord(uint32_t cp, bool fold = false) {
    return (cp >= '0' && cp <= '9') || (cp >= 'A' && cp <= 'Z') ||
           (cp >= 'a' && cp <= 'z') || cp == '_' ||
           (fold && (cp == 0x017Fu || cp == 0x212Au));
}

TENZZA_HD TENZZA_FORCEINLINE bool RegexSpace(uint32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\f';
}

// A program containing \C advances one byte per round. A matched rune
// keeps its position in the priority queue until all of its bytes have
// passed. Only then can its successor save captures or test assertions.
template <class Thread, unsigned Capacity>
TENZZA_HD TENZZA_FORCEINLINE bool HoldRegexRune(const Thread &active, uint32_t width,
                                                Thread (&next)[Capacity], uint32_t &count, bool &overflow) {
    const uint32_t remaining = active.remaining ? active.remaining : width;
    if (remaining <= 1u) return false;
    if (count >= Capacity) {
        overflow = true;
        return true;
    }
    next[count] = active;
    next[count++].remaining = static_cast<uint8_t>(remaining - 1u);
    return true;
}

// DuckDB 1.3 ExtractAll advances from the previous search offset. An
// assertion found after that offset is returned again at the new offset.
// With zero progress, move past the rest of the UTF-8 codepoint, including
// when an ASCII word assertion matched at a continuation byte.
TENZZA_HD TENZZA_FORCEINLINE bool AdvanceExtractAll(const uint8_t *s, uint32_t len,
                                                    uint32_t end, uint32_t &offset) {
    if (end > offset) {
        offset = end;
        return true;
    }
    if (offset >= len) return false;
    do { ++offset; } while (offset < len && (s[offset] & 0xC0u) == 0x80u);
    return true;
}

// RE2 validates references against the complete pattern before matching.
// A missing group leaves the input unchanged. A malformed escape aborts
// Replace, while GlobalReplace keeps the prefix written before that escape.
template <unsigned Capacity>
inline void PrepareRegexRewrite(uint8_t (&rewrite)[Capacity], uint16_t &length,
                                uint32_t groups_including_match, bool global) {
    static_assert(Capacity >= 2);
    uint16_t prefix = length;
    for (uint32_t i = 0; i < length; ++i) {
        if (rewrite[i] != '\\') continue;
        const uint32_t escape = i++;
        if (i < length && rewrite[i] == '\\') continue;
        if (i < length && rewrite[i] >= '0' && rewrite[i] <= '9') {
            if (static_cast<uint32_t>(rewrite[i] - '0') < groups_including_match) continue;
        } else if (global) {
            if (escape < prefix) prefix = static_cast<uint16_t>(escape);
            continue;
        }
        rewrite[0] = '\\';
        rewrite[1] = '0';
        length = 2;
        return;
    }
    length = prefix;
}

// The matcher supplies absolute byte positions, including partial UTF-8 captures.
// The same cursor drives measurement and writing, including dictionary entries.
struct RegexReplaceWriter {
    const uint8_t *input;
    uint32_t size;
    uint8_t *output;
    uint64_t written = 0;
    uint32_t pos = 0;
    bool after_nonempty = false;

    TENZZA_HD TENZZA_FORCEINLINE void Copy(uint32_t first, uint32_t end) {
        if (output) {
            for (uint32_t i = first; i < end; ++i) output[written + i - first] = input[i];
        }
        written += end - first;
    }

    TENZZA_HD TENZZA_FORCEINLINE bool Consume(const int32_t *slots, const uint8_t *rewrite,
                                              uint32_t length, bool global) {
        const uint32_t begin = static_cast<uint32_t>(slots[0]);
        const uint32_t end = static_cast<uint32_t>(slots[1]);
        Copy(pos, begin);
        // An empty match immediately following a consumed match is suppressed.
        // The initial empty match and empty matches found after a gap are valid.
        if (!(begin == end && begin == pos && after_nonempty)) {
            for (uint32_t i = 0; i < length; ++i) {
                uint8_t c = rewrite[i];
                if (c == '\\') {
                    c = rewrite[++i]; // validated by PrepareRegexRewrite
                    if (c != '\\') {
                        const uint32_t g = 2u * (c - '0');
                        if (slots[g] >= 0 && slots[g + 1u] > slots[g])
                            Copy(static_cast<uint32_t>(slots[g]), static_cast<uint32_t>(slots[g + 1u]));
                        continue;
                    }
                }
                if (output) output[written] = c;
                ++written;
            }
        }
        pos = end;
        if (!global || written > UINT32_MAX) return false;
        after_nonempty = begin != end;
        if (!after_nonempty) {
            if (pos == size) return false;
            // GlobalReplace copies a full rune or one malformed byte.
            // ExtractAll and split have independent zero-progress rules.
            uint32_t step = 0u;
            (void)DecodeRegexRune(input, end, size, step);
            pos += step;
            Copy(end, pos);
        }
        return true;
    }

    TENZZA_HD TENZZA_FORCEINLINE uint64_t Finish() {
        Copy(pos, size);
        return written;
    }
};

} // namespace tenzza::common::text
