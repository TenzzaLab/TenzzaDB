// SPDX-License-Identifier: Apache-2.0 AND LicenseRef-MITNAR-1.0
// Original Hangul composition: Apache-2.0. Shared writer and NUL rules: MITNAR-1.0.
#pragma once

#include "common/text_and_format/unicode_case_strip_lut.hpp"

namespace tenzza::common::text::strip_accents {

// DuckDB 1.3 returns an ASCII row verbatim. For any non-ASCII row it
// constructs the normalized result from a NUL-terminated UTF-8 string.
// A streaming decoder may only discover the non-ASCII byte after a NUL.
// Measure that prefix first and bound the writing pass by the measured size.
struct Writer {
    uint8_t *dst;
    uint32_t capacity;
    uint32_t written = 0;
    uint32_t pending = 0;
    uint32_t first_nul = UINT32_MAX;
    bool unicode = false;

    TENZZA_HD TENZZA_FORCEINLINE void Emit(uint32_t cp) {
        if (dst) written += utf8_case::WriteUtf8Codepoint(dst + written, cp);
        else written += utf8_case::Utf8CodepointBytes(cp);
    }

    TENZZA_HD TENZZA_FORCEINLINE void Flush() {
        if (pending) Emit(pending);
        pending = 0;
    }

    TENZZA_HD TENZZA_FORCEINLINE bool Byte(uint8_t byte) {
        Flush();
        if (written >= capacity) return false;
        if (!byte) {
            if (unicode) return false;
            if (first_nul == UINT32_MAX) first_nul = written;
        }
        if (dst) dst[written] = byte;
        ++written;
        return true;
    }

    TENZZA_HD TENZZA_FORCEINLINE bool NonAscii(uint32_t cp) {
        if (first_nul != UINT32_MAX) {
            written = first_nul;
            return false;
        }
        unicode = true;
        bool unsupported = false;
        const uint32_t mapped = StripAccentCp(cp, unsupported);
        if (!mapped) return true;
        if (pending >= 0x1100u && pending <= 0x1112u && mapped >= 0x1161u && mapped <= 0x1175u) {
            pending = 0xAC00u + ((pending - 0x1100u) * 21u + mapped - 0x1161u) * 28u;
            return true;
        }
        if (pending >= 0xAC00u && mapped >= 0x11A8u && mapped <= 0x11C2u) {
            Emit(pending + (mapped - 0x11A7u));
            pending = 0;
            return true;
        }
        Flush();
        if ((mapped >= 0x1100u && mapped <= 0x1112u) ||
            (mapped >= 0xAC00u && mapped <= 0xD7A3u && (mapped - 0xAC00u) % 28u == 0u)) {
            pending = mapped;
        } else {
            Emit(mapped);
        }
        return true;
    }

    TENZZA_HD TENZZA_FORCEINLINE uint32_t Finish() {
        Flush();
        return written;
    }
};

} // namespace tenzza::common::text::strip_accents
