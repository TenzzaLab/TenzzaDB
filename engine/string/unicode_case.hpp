// SPDX-License-Identifier: Apache-2.0
// Full 2-Pass Variable-Length Unicode UPPER/LOWER Device & Host Helpers.
// Exact DuckDB 1.3.0 (utf8proc) parity across all 1,114,112 Unicode codepoints,
// including all 57 variable-UTF-8-byte-length expansions/contractions (e.g.
// U+00DF 2B -> U+1E9E 3B, U+0130 2B -> 'i' 1B, U+0131 2B -> 'I' 1B,
// U+017F 2B -> 'S' 1B, U+212A 3B -> 'k' 1B, U+023A/023E 2B -> U+2C65/2C66 3B),
// with 8-byte SWAR ASCII fast path and zero-allocation streaming FSST support.
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).
#pragma once

#include "tenzza_string_api.h"
#include "string/string_unicode_case_lut.hpp"

#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#include "string/string_extended_ops_common.hpp"
#endif

namespace tenzza::string::ucase {

// 8-byte branchless SWAR ASCII case fold (precondition: all 8 bytes < 0x80).
template <bool ToUpper>
TENZZA_UTF8_HD uint64_t FoldAsciiWord8(uint64_t w) {
    if constexpr (ToUpper) {
        const uint64_t a_ge = (w + 0x1F1F1F1F1F1F1F1FULL) & 0x8080808080808080ULL;
        const uint64_t z_gt = (w + 0x0505050505050505ULL) & 0x8080808080808080ULL;
        const uint64_t is_lower = a_ge & ~z_gt;
        return w ^ (is_lower >> 2u);
    } else {
        const uint64_t a_ge = (w + 0x3F3F3F3F3F3F3F3FULL) & 0x8080808080808080ULL;
        const uint64_t z_gt = (w + 0x2525252525252525ULL) & 0x8080808080808080ULL;
        const uint64_t is_upper = a_ge & ~z_gt;
        return w | (is_upper >> 2u);
    }
}

// Fast Pass-2 writer for validated UTF-8 raw spans with 8-byte SWAR ASCII burst loop
// and full-Unicode variable-byte-length LUT conversion.
template <bool ToUpper>
TENZZA_UTF8_HD void CopyUtf8CaseSpanFast(uint8_t *__restrict__ dp,
                                         const uint8_t *__restrict__ sp, uint32_t src_len) {
    uint32_t si = 0u;
    uint32_t di = 0u;
    while (si < src_len) {
        const uint8_t b0 = sp[si];
        if (b0 < 0x80u) {
            while (si + 8u <= src_len) {
                uint64_t w = 0ULL;
                __builtin_memcpy(&w, sp + si, 8u);
                if ((w & 0x8080808080808080ULL) != 0ULL) break;
                w = FoldAsciiWord8<ToUpper>(w);
                __builtin_memcpy(dp + di, &w, 8u);
                si += 8u;
                di += 8u;
            }
            if (si >= src_len || sp[si] >= 0x80u) continue;
            const uint8_t c = sp[si++];
            if constexpr (ToUpper) {
                dp[di++] = (c >= static_cast<uint8_t>('a') && c <= static_cast<uint8_t>('z'))
                               ? static_cast<uint8_t>(c ^ 0x20u)
                               : c;
            } else {
                dp[di++] = (c >= static_cast<uint8_t>('A') && c <= static_cast<uint8_t>('Z'))
                               ? static_cast<uint8_t>(c | 0x20u)
                               : c;
            }
            continue;
        }
        uint32_t cp = 0u;
        if (b0 >= 0xC2u && b0 <= 0xDFu) {
            cp = (static_cast<uint32_t>(b0 & 0x1Fu) << 6u) |
                 static_cast<uint32_t>(sp[si + 1u] & 0x3Fu);
            si += 2u;
        } else if (b0 >= 0xE0u && b0 <= 0xEFu) {
            cp = (static_cast<uint32_t>(b0 & 0x0Fu) << 12u) |
                 (static_cast<uint32_t>(sp[si + 1u] & 0x3Fu) << 6u) |
                 static_cast<uint32_t>(sp[si + 2u] & 0x3Fu);
            si += 3u;
        } else if (b0 >= 0xF0u && b0 <= 0xF4u) {
            cp = (static_cast<uint32_t>(b0 & 0x07u) << 18u) |
                 (static_cast<uint32_t>(sp[si + 1u] & 0x3Fu) << 12u) |
                 (static_cast<uint32_t>(sp[si + 2u] & 0x3Fu) << 6u) |
                 static_cast<uint32_t>(sp[si + 3u] & 0x3Fu);
            si += 4u;
        } else {
            dp[di++] = b0;
            ++si;
            continue;
        }
        const uint32_t mapped = tenzza::string::utf8_case::LookupUnicodeCase<ToUpper>(cp);
        di += tenzza::string::utf8_case::WriteUtf8Codepoint(dp + di, mapped);
    }
}

#if defined(__CUDACC__) || defined(__HIPCC__)

// Zero-allocation streaming FSST Pass-1 byte-length measurement and UTF-8 validation.
// Handles arbitrarily long FSST rows in O(1) registers without stack buffers.
template <bool ToUpper>
__device__ __forceinline__ bool MeasureUtf8CaseFsst(const tenzza::string::ext::ExtStrRowRawOrFsst &sp,
                                                    uint32_t &out_len, bool &ovf_out) {
    ovf_out = false;
    tenzza::string::ext::ExtFsstCursor cur{};
    uint64_t acc = 0ULL;
    uint8_t b0 = 0u;
    while (cur.NextByte(sp.ptr, sp.len, sp.fsst_syms, sp.fsst_slens, b0)) {
        if (b0 < 0x80u) {
            ++acc;
        } else if (b0 >= 0xC2u && b0 <= 0xDFu) {
            uint8_t b1 = 0u;
            if (!cur.NextByte(sp.ptr, sp.len, sp.fsst_syms, sp.fsst_slens, b1) ||
                (b1 & 0xC0u) != 0x80u) {
                out_len = 0u;
                return false;
            }
            const uint32_t cp =
                (static_cast<uint32_t>(b0 & 0x1Fu) << 6u) | static_cast<uint32_t>(b1 & 0x3Fu);
            const uint32_t mapped = tenzza::string::utf8_case::LookupUnicodeCase<ToUpper>(cp);
            acc += static_cast<uint64_t>(tenzza::string::utf8_case::Utf8CodepointBytes(mapped));
        } else if (b0 >= 0xE0u && b0 <= 0xEFu) {
            uint8_t b1 = 0u;
            uint8_t b2 = 0u;
            if (!cur.NextByte(sp.ptr, sp.len, sp.fsst_syms, sp.fsst_slens, b1) ||
                !cur.NextByte(sp.ptr, sp.len, sp.fsst_syms, sp.fsst_slens, b2) ||
                (b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u ||
                (b0 == 0xE0u && b1 < 0xA0u) || (b0 == 0xEDu && b1 >= 0xA0u)) {
                out_len = 0u;
                return false;
            }
            const uint32_t cp = (static_cast<uint32_t>(b0 & 0x0Fu) << 12u) |
                                (static_cast<uint32_t>(b1 & 0x3Fu) << 6u) |
                                static_cast<uint32_t>(b2 & 0x3Fu);
            const uint32_t mapped = tenzza::string::utf8_case::LookupUnicodeCase<ToUpper>(cp);
            acc += static_cast<uint64_t>(tenzza::string::utf8_case::Utf8CodepointBytes(mapped));
        } else if (b0 >= 0xF0u && b0 <= 0xF4u) {
            uint8_t b1 = 0u;
            uint8_t b2 = 0u;
            uint8_t b3 = 0u;
            if (!cur.NextByte(sp.ptr, sp.len, sp.fsst_syms, sp.fsst_slens, b1) ||
                !cur.NextByte(sp.ptr, sp.len, sp.fsst_syms, sp.fsst_slens, b2) ||
                !cur.NextByte(sp.ptr, sp.len, sp.fsst_syms, sp.fsst_slens, b3) ||
                (b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u ||
                (b0 == 0xF0u && b1 < 0x90u) || (b0 == 0xF4u && b1 >= 0x90u)) {
                out_len = 0u;
                return false;
            }
            // All valid 4-byte supplementary codepoints remain 4 bytes under DuckDB utf8proc.
            acc += 4ULL;
        } else {
            out_len = 0u;
            return false;
        }
        if (acc > tenzza::string::ext::kMaxU32) {
            ovf_out = true;
            out_len = 0u;
            return false;
        }
    }
    out_len = static_cast<uint32_t>(acc);
    return true;
}

// Zero-allocation streaming FSST Pass-2 UTF-8 case writer.
template <bool ToUpper>
__device__ __forceinline__ void CopyUtf8CaseFsst(uint8_t *__restrict__ dp,
                                                 const tenzza::string::ext::ExtStrRowRawOrFsst &sp) {
    tenzza::string::ext::ExtFsstCursor cur{};
    uint32_t di = 0u;
    uint8_t b0 = 0u;
    while (cur.NextByte(sp.ptr, sp.len, sp.fsst_syms, sp.fsst_slens, b0)) {
        if (b0 < 0x80u) {
            if constexpr (ToUpper) {
                dp[di++] = (b0 >= static_cast<uint8_t>('a') && b0 <= static_cast<uint8_t>('z'))
                               ? static_cast<uint8_t>(b0 ^ 0x20u)
                               : b0;
            } else {
                dp[di++] = (b0 >= static_cast<uint8_t>('A') && b0 <= static_cast<uint8_t>('Z'))
                               ? static_cast<uint8_t>(b0 | 0x20u)
                               : b0;
            }
            continue;
        }
        uint32_t cp = 0u;
        if (b0 >= 0xC2u && b0 <= 0xDFu) {
            uint8_t b1 = 0u;
            if (!cur.NextByte(sp.ptr, sp.len, sp.fsst_syms, sp.fsst_slens, b1)) break;
            cp = (static_cast<uint32_t>(b0 & 0x1Fu) << 6u) | static_cast<uint32_t>(b1 & 0x3Fu);
        } else if (b0 >= 0xE0u && b0 <= 0xEFu) {
            uint8_t b1 = 0u;
            uint8_t b2 = 0u;
            if (!cur.NextByte(sp.ptr, sp.len, sp.fsst_syms, sp.fsst_slens, b1) ||
                !cur.NextByte(sp.ptr, sp.len, sp.fsst_syms, sp.fsst_slens, b2)) {
                break;
            }
            cp = (static_cast<uint32_t>(b0 & 0x0Fu) << 12u) |
                 (static_cast<uint32_t>(b1 & 0x3Fu) << 6u) | static_cast<uint32_t>(b2 & 0x3Fu);
        } else if (b0 >= 0xF0u && b0 <= 0xF4u) {
            uint8_t b1 = 0u;
            uint8_t b2 = 0u;
            uint8_t b3 = 0u;
            if (!cur.NextByte(sp.ptr, sp.len, sp.fsst_syms, sp.fsst_slens, b1) ||
                !cur.NextByte(sp.ptr, sp.len, sp.fsst_syms, sp.fsst_slens, b2) ||
                !cur.NextByte(sp.ptr, sp.len, sp.fsst_syms, sp.fsst_slens, b3)) {
                break;
            }
            cp = (static_cast<uint32_t>(b0 & 0x07u) << 18u) |
                 (static_cast<uint32_t>(b1 & 0x3Fu) << 12u) |
                 (static_cast<uint32_t>(b2 & 0x3Fu) << 6u) | static_cast<uint32_t>(b3 & 0x3Fu);
        } else {
            dp[di++] = b0;
            continue;
        }
        const uint32_t mapped = tenzza::string::utf8_case::LookupUnicodeCase<ToUpper>(cp);
        di += tenzza::string::utf8_case::WriteUtf8Codepoint(dp + di, mapped);
    }
}

#endif // defined(__CUDACC__) || defined(__HIPCC__)

} // namespace tenzza::string::ucase
