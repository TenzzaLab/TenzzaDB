// SPDX-License-Identifier: Apache-2.0
// One traversal for both output sizing and writing. A copy of the input cursor
// provides lookahead across compressed symbols without a pattern-sized buffer.
#pragma once
#include "tenzza_string_api.h"

namespace tenzza::string::ext {

#if defined(__CUDACC__) || defined(__HIPCC__)
#define TENZZA_LITERAL_INLINE __device__ __forceinline__
#else
#define TENZZA_LITERAL_INLINE inline
#endif

template <bool Write, typename Cursor>
TENZZA_LITERAL_INLINE bool ReplaceLiteral(Cursor src, uint8_t mode, const uint8_t *pattern,
                                        uint32_t size, const uint8_t *replacement,
                                        uint32_t replacement_size, uint8_t *dst, uint32_t &length) {
    const bool global = mode == TENZZA_REPLACE_LITERAL_GLOBAL;
    const bool prefix = mode == TENZZA_REPLACE_LITERAL_PREFIX || mode == TENZZA_REPLACE_LITERAL_WHOLE;
    const bool suffix = mode == TENZZA_REPLACE_LITERAL_SUFFIX || mode == TENZZA_REPLACE_LITERAL_WHOLE;
    length = 0u;
    auto append = [&]() {
        if (replacement_size > UINT32_MAX - length) return false;
        if constexpr (Write) {
            for (uint32_t j = 0; j < replacement_size; ++j) dst[length + j] = replacement[j];
        }
        length += replacement_size;
        return true;
    };
    bool first = true;
    bool done = false;
    uint8_t byte = 0u;
    while (src.Next(byte)) {
        if (size == 0u) {
            if (!suffix && (first || (global && (byte & 0xC0u) != 0x80u)) && !append()) return false;
        } else if (!done && (!prefix || first) && byte == pattern[0]) {
            Cursor probe = src;
            uint8_t next = 0u;
            uint32_t j = 1u;
            while (j < size && probe.Next(next) && next == pattern[j]) ++j;
            if (j == size && (!suffix || !probe.Next(next))) {
                if (!append()) return false;
                src = probe;
                first = false;
                done = !global;
                continue;
            }
        }
        if (length == UINT32_MAX) return false;
        if constexpr (Write) dst[length] = byte;
        ++length;
        first = false;
    }
    if (size == 0u && (first || global || mode == TENZZA_REPLACE_LITERAL_SUFFIX)) return append();
    return true;
}

#undef TENZZA_LITERAL_INLINE
} // namespace tenzza::string::ext
