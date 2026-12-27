// SPDX-License-Identifier: LicenseRef-MITNAR-1.0
#pragma once

#include "common/port/gpu_qualifiers.hpp"

#include <cstdint>

namespace tenzza::common::text {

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

// The matcher supplies absolute byte positions in a valid UTF-8 string.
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
            // A repeat at this exact position would be another empty match.
            // Preserve one complete code point and resume at its boundary.
            ++pos;
            while (pos < size && (input[pos] & 0xC0u) == 0x80u) ++pos;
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
