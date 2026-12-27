// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "common/port/gpu_qualifiers.hpp"

#include <cstdint>

namespace tenzza::common::text::utc_offset {

TENZZA_HD TENZZA_FORCEINLINE bool ReadPair(const uint8_t *p, uint32_t pos, uint32_t end,
                                          int32_t &out) {
    if (pos >= end || end - pos < 2u || p[pos] < '0' || p[pos] > '9' ||
        p[pos + 1u] < '0' || p[pos + 1u] > '9') return false;
    out = (p[pos] - '0') * 10 + (p[pos + 1u] - '0');
    return true;
}

// DuckDB 1.3 Timestamp::TryParseUTCOffset reads a signed two-digit hour,
// optional MM or :MM, and seconds only in :MM:SS. The caller owns any
// trailing input and type-specific range checks. A literal Z is handled
// separately by timestamp casts and is not a numeric %z offset.
TENZZA_HD TENZZA_FORCEINLINE bool ParseUtcOffset(const uint8_t *text, uint32_t len, uint32_t &pos,
                                                 int32_t &seconds) {
    if (pos >= len || (text[pos] != '+' && text[pos] != '-')) return false;
    const int sign = text[pos] == '-' ? -1 : 1;
    int32_t hours = 0, minutes = 0, secs = 0;
    if (!ReadPair(text, pos + 1u, len, hours)) return false;
    pos += 3u;
    const bool colon = pos < len && text[pos] == ':';
    if (colon) ++pos;
    if (ReadPair(text, pos, len, minutes)) {
        pos += 2u;
        if (colon && pos < len && text[pos] == ':') {
            ++pos;
            if (ReadPair(text, pos, len, secs)) pos += 2u;
        }
    }
    seconds = sign * (hours * 3600 + minutes * 60 + secs);
    return true;
}

} // namespace tenzza::common::text::utc_offset
