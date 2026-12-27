// SPDX-License-Identifier: Apache-2.0 AND LicenseRef-MITNAR-1.0
// Original spec descriptors and format parsing from printf_and_cast_rules.hpp (Apache-2.0).
// Integer length and prefix parsing changes licensed under MITNAR-1.0, TenzzaLab 2026.
#pragma once

#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#include "../port/gpu_qualifiers.hpp"
#define TENZZA_FMT_INLINE TENZZA_HD TENZZA_FORCEINLINE
#else
#define TENZZA_FMT_INLINE inline
#endif

// The same packed spec is read by the C++11 planner and C++20 backends.
namespace tenzza {
namespace common {
namespace text {
namespace printf_cast {

constexpr uint8_t kFmtFlagZeroPad = 0x01u;
constexpr uint8_t kFmtFlagPlus = 0x02u;
constexpr uint8_t kFmtFlagSpace = 0x04u;
constexpr uint8_t kFmtFlagAlt = 0x08u;
constexpr uint8_t kFmtFlagHasPrec = 0x10u;
constexpr uint8_t kFmtFlagUnsignedIn = 0x20u;

constexpr uint8_t kFmtAlignDefault = 0u;
constexpr uint8_t kFmtAlignLeft = 1u;
constexpr uint8_t kFmtAlignRight = 2u;
constexpr uint8_t kFmtAlignCenter = 3u;

// Packed 8-byte descriptor matching TENZZA_STR_DYN_PRINTF_FMT ABI layout.
struct FmtSpecDesc {
    uint8_t is_fmt;  // 0 = printf (%...), 1 = format ({:...})
    uint8_t conv;    // 'd','u','x','X','o','b','f','F','e','E','g','G','s'
    uint8_t align;   // 0=default, 1='<', 2='>', 3='^'
    uint8_t fill_ch; // ASCII fill character (default ' ')
    uint8_t flags;   // bit0=zero_pad, bit1=plus, bit2=space, bit3=alt(#), bit4=has_prec, bit5=unsigned_in
    uint8_t width;   // 0..255
    uint8_t prec;    // 0..64
    uint8_t int_bits; // 0 = full width, 8 = hh, 16 = h
};
static_assert(sizeof(FmtSpecDesc) == 8u, "FmtSpecDesc must be 8 bytes");

TENZZA_FMT_INLINE bool IsSupportedFmtConv(uint8_t ch) {
    return ch == 'd' || ch == 'u' || ch == 'x' || ch == 'X' || ch == 'o' || ch == 'b' || ch == 'B' ||
           ch == 'f' || ch == 'F' || ch == 'e' || ch == 'E' || ch == 'g' || ch == 'G' || ch == 's';
}

constexpr uint8_t kFmtFlagThousands = 0x40u;

TENZZA_FMT_INLINE bool IsFloatConv(uint8_t ch) {
    return ch == 'f' || ch == 'F' || ch == 'e' || ch == 'E' || ch == 'g' || ch == 'G';
}

// Consume exactly one conversion in a larger constant printf format string.
TENZZA_FMT_INLINE bool ReadPrintfSpec(const uint8_t *pat, uint32_t len, uint32_t &p, FmtSpecDesc &out) {
    out = FmtSpecDesc{0u, 0u, kFmtAlignDefault, ' ', 0u, 0u, 0u, 0u};
    if (!pat || p >= len || pat[p++] != '%') return false;
    while (p < len) {
        const uint8_t c = pat[p];
        if (c == '-') out.align = kFmtAlignLeft;
        else if (c == '+' || c == ' ') {
            out.flags &= static_cast<uint8_t>(~(kFmtFlagSpace | kFmtFlagPlus));
            out.flags |= c == '+' ? kFmtFlagPlus : kFmtFlagSpace;
        } else if (c == '#') out.flags |= kFmtFlagAlt;
        else if (c == '0') out.flags |= kFmtFlagZeroPad;
        else break;
        ++p;
    }
    uint32_t w = 0u;
    while (p < len && pat[p] >= '0' && pat[p] <= '9') {
        w = w * 10u + pat[p++] - '0';
        if (w > 255u) return false;
    }
    out.width = static_cast<uint8_t>(w);
    bool empty_precision = false;
    if (p < len && pat[p] == '.') {
        const uint32_t start = ++p;
        out.flags |= kFmtFlagHasPrec;
        uint32_t pr = 0u;
        while (p < len && pat[p] >= '0' && pat[p] <= '9') {
            pr = pr * 10u + pat[p++] - '0';
            if (pr > 64u) return false;
        }
        empty_precision = p == start;
        out.prec = static_cast<uint8_t>(pr);
    }
    if (p >= len) return false;
    const uint32_t modifier = p;
    if (pat[p] == 'h' || pat[p] == 'l') {
        const uint8_t m = pat[p++];
        const bool twice = p < len && pat[p] == m;
        if (twice) ++p;
        if (m == 'h') out.int_bits = twice ? 8u : 16u;
    } else if (pat[p] == 'j' || pat[p] == 'z' || pat[p] == 't') {
        ++p;
    }
    if (p >= len) return false;
    out.conv = pat[p] == 'i' ? 'd' : pat[p];
    if (!IsSupportedFmtConv(out.conv) || (out.conv == 's' && p != modifier)) return false;
    if (IsFloatConv(out.conv) && p != modifier && pat[modifier] != 'l') return false;
    // DuckDB's fmt selects numeric padding after parsing the alignment flags.
    if (out.conv != 's' && (out.flags & kFmtFlagZeroPad)) out.align = kFmtAlignDefault;
    if (empty_precision && (out.conv == 'd' || out.conv == 'u')) out.flags |= kFmtFlagThousands;
    ++p;
    return true;
}

TENZZA_FMT_INLINE bool ParsePrintfSpec(const uint8_t *pat, uint32_t len, FmtSpecDesc &out) {
    uint32_t p = 0u;
    return ReadPrintfSpec(pat, len, p, out) && p == len;
}

// Parses a single fmt-style format specifier `{:[fill][align][sign][#][0][width][.prec][conv]}`.
TENZZA_FMT_INLINE bool ParseFormatSpec(const uint8_t *pat, uint32_t len,
                                                  uint8_t default_conv, FmtSpecDesc &out) {
    out = FmtSpecDesc{1u, default_conv, kFmtAlignDefault, static_cast<uint8_t>(' '), 0u, 0u, 0u, 0u};
    if (!pat && len > 0u) return false;
    uint32_t p = 0u, end = len;
    if (len >= 2u && pat[0] == static_cast<uint8_t>('{') && pat[len - 1u] == static_cast<uint8_t>('}')) {
        p = 1u; end = len - 1u;
        if (p < end && pat[p] == static_cast<uint8_t>(':')) { ++p; } else if (p != end) { return false; }
    }
    auto decode_align = [](uint8_t c) -> uint8_t {
        if (c == static_cast<uint8_t>('<')) return kFmtAlignLeft;
        if (c == static_cast<uint8_t>('>')) return kFmtAlignRight;
        return (c == static_cast<uint8_t>('^')) ? kFmtAlignCenter : 0u;
    };
    if (p + 1u < end && pat[p] < 0x80u && decode_align(pat[p + 1u]) != 0u) {
        out.fill_ch = pat[p]; out.align = decode_align(pat[p + 1u]); p += 2u;
    } else if (p < end && decode_align(pat[p]) != 0u) {
        out.align = decode_align(pat[p++]);
    }
    if (p < end) {
        if (pat[p] == static_cast<uint8_t>('+')) { out.flags |= kFmtFlagPlus; ++p; }
        else if (pat[p] == static_cast<uint8_t>(' ')) { out.flags |= kFmtFlagSpace; ++p; }
        else if (pat[p] == static_cast<uint8_t>('-')) { ++p; }
    }
    if (p < end && pat[p] == static_cast<uint8_t>('#')) { out.flags |= kFmtFlagAlt; ++p; }
    if (p < end && pat[p] == static_cast<uint8_t>('0')) { out.flags |= kFmtFlagZeroPad; ++p; }
    uint32_t w = 0u;
    while (p < end && pat[p] >= static_cast<uint8_t>('0') && pat[p] <= static_cast<uint8_t>('9')) {
        w = w * 10u + static_cast<uint32_t>(pat[p++] - static_cast<uint8_t>('0'));
        if (w > 255u) return false;
    }
    out.width = static_cast<uint8_t>(w);
    if (p < end && pat[p] == static_cast<uint8_t>('.')) {
        ++p; out.flags |= kFmtFlagHasPrec;
        if (p >= end || pat[p] < static_cast<uint8_t>('0') || pat[p] > static_cast<uint8_t>('9')) return false;
        uint32_t pr = 0u;
        while (p < end && pat[p] >= static_cast<uint8_t>('0') && pat[p] <= static_cast<uint8_t>('9')) {
            pr = pr * 10u + static_cast<uint32_t>(pat[p++] - static_cast<uint8_t>('0'));
            if (pr > 64u) return false;
        }
        out.prec = static_cast<uint8_t>(pr);
    }
    if (p < end) {
        if (p + 1u != end || !IsSupportedFmtConv(pat[p])) return false;
        out.conv = pat[p];
    }
    return IsSupportedFmtConv(out.conv);
}

} // namespace printf_cast
} // namespace text
} // namespace common
} // namespace tenzza

#undef TENZZA_FMT_INLINE
