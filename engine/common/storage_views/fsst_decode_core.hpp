// SPDX-License-Identifier: Apache-2.0
// Pure backend-agnostic FSST symbol-table POD layout and 4-way unrolled FSST decode,
// length-measurement, equality, and comparison primitives.
// Zero block-barrier intrinsics, zero backend GPU runtime headers; portable across pure C++20/C++23
// host, NVIDIA CUDA, AMD ROCm HIP (wave32/wave64), and Apple Metal host code.
#pragma once

#include "common/port/gpu_qualifiers.hpp"

#include <cstdint>
#include <cstring>
#include <type_traits>

namespace tenzza::common::storage_views {

inline constexpr uint32_t kFsstSymTableSize = 256u;
inline constexpr uint8_t kFsstEscapeCode = 255u;
inline constexpr uint32_t kFsstUnloadedSeg = 0xFFFFFFFFu;
inline constexpr uint32_t kFsstClearedSeg = 0xFFFFFFFEu;

// Trivial, standard-layout POD symbol table (2,304 bytes) suitable for SMEM / unions.
struct FsstSymTablePod {
    uint64_t sym[kFsstSymTableSize];
    uint8_t slen[kFsstSymTableSize];
};
static_assert(std::is_trivial_v<FsstSymTablePod> && std::is_standard_layout_v<FsstSymTablePod>,
              "FsstSymTablePod must remain trivial standard-layout POD");

// Trivial, standard-layout POD length-only table (256 bytes) suitable for SMEM / unions.
struct FsstLenTablePod {
    uint8_t slen[kFsstSymTableSize];
};
static_assert(std::is_trivial_v<FsstLenTablePod> && std::is_standard_layout_v<FsstLenTablePod>,
              "FsstLenTablePod must remain trivial standard-layout POD");

TENZZA_HD TENZZA_FORCEINLINE void EmitFsstWordBytes(uint8_t *dst, uint64_t w, uint32_t len) {
    for (uint32_t k = 0u; k < len; ++k) {
        dst[k] = static_cast<uint8_t>(w & 0xFFu);
        w >>= 8u;
    }
}

// 4-way unrolled pure FSST decompressed byte-length measurement.
TENZZA_HD TENZZA_FORCEINLINE uint32_t FsstMeasureLen(const uint8_t *cptr, uint32_t clen,
                                                     const uint8_t *slen) {
    uint32_t out = 0u;
    uint32_t i = 0u;
    while (i + 4u <= clen) {
        const uint8_t c0 = cptr[i];
        const uint8_t c1 = cptr[i + 1u];
        const uint8_t c2 = cptr[i + 2u];
        const uint8_t c3 = cptr[i + 3u];
        if (c0 != kFsstEscapeCode && c1 != kFsstEscapeCode && c2 != kFsstEscapeCode &&
            c3 != kFsstEscapeCode) {
            out += static_cast<uint32_t>(slen[c0]) + static_cast<uint32_t>(slen[c1]) +
                   static_cast<uint32_t>(slen[c2]) + static_cast<uint32_t>(slen[c3]);
            i += 4u;
            continue;
        }
        if (c0 == kFsstEscapeCode) {
            out += 1u;
            i += 2u;
        } else {
            out += static_cast<uint32_t>(slen[c0]);
            i += 1u;
        }
    }
    while (i < clen) {
        const uint8_t c = cptr[i];
        if (c == kFsstEscapeCode) {
            if (i + 1u < clen) out += 1u;
            i += 2u;
        } else {
            out += static_cast<uint32_t>(slen[c]);
            i += 1u;
        }
    }
    return out;
}

// 4-way unrolled pure FSST UTF-8 codepoint count (using per-symbol UTF-8 lead-byte LUT).
TENZZA_HD TENZZA_FORCEINLINE uint32_t FsstMeasureUtf8Len(const uint8_t *cptr, uint32_t clen,
                                                         const uint8_t *sym_utf8_len) {
    uint32_t out = 0u;
    uint32_t i = 0u;
    while (i + 4u <= clen) {
        const uint8_t c0 = cptr[i];
        const uint8_t c1 = cptr[i + 1u];
        const uint8_t c2 = cptr[i + 2u];
        const uint8_t c3 = cptr[i + 3u];
        if (c0 != kFsstEscapeCode && c1 != kFsstEscapeCode && c2 != kFsstEscapeCode &&
            c3 != kFsstEscapeCode) {
            out += static_cast<uint32_t>(sym_utf8_len[c0]) +
                   static_cast<uint32_t>(sym_utf8_len[c1]) +
                   static_cast<uint32_t>(sym_utf8_len[c2]) +
                   static_cast<uint32_t>(sym_utf8_len[c3]);
            i += 4u;
            continue;
        }
        if (c0 == kFsstEscapeCode) {
            const uint8_t x = cptr[i + 1u];
            out += ((x & 0xC0u) != 0x80u) ? 1u : 0u;
            i += 2u;
        } else {
            out += static_cast<uint32_t>(sym_utf8_len[c0]);
            i += 1u;
        }
    }
    while (i < clen) {
        const uint8_t c = cptr[i];
        if (c == kFsstEscapeCode) {
            if (i + 1u < clen) {
                const uint8_t x = cptr[i + 1u];
                out += ((x & 0xC0u) != 0x80u) ? 1u : 0u;
            }
            i += 2u;
        } else {
            out += static_cast<uint32_t>(sym_utf8_len[c]);
            i += 1u;
        }
    }
    return out;
}

// Overflow-safe 4-way unrolled bounded FSST decoder.
// Returns true and writes decoded byte length to `out_len` iff output fits in `cap` bytes.
TENZZA_HD TENZZA_FORCEINLINE bool FsstDecompressBounded(const uint8_t *cptr, uint32_t clen,
                                                        const uint64_t *sym, const uint8_t *slen,
                                                        uint8_t *dst, uint32_t cap,
                                                        uint32_t &out_len) {
    uint32_t out = 0u;
    uint32_t i = 0u;
    while (i + 4u <= clen) {
        const uint8_t c0 = cptr[i];
        const uint8_t c1 = cptr[i + 1u];
        const uint8_t c2 = cptr[i + 2u];
        const uint8_t c3 = cptr[i + 3u];
        if (c0 != kFsstEscapeCode && c1 != kFsstEscapeCode && c2 != kFsstEscapeCode &&
            c3 != kFsstEscapeCode) {
            const uint32_t l0 = static_cast<uint32_t>(slen[c0]);
            const uint32_t l1 = static_cast<uint32_t>(slen[c1]);
            const uint32_t l2 = static_cast<uint32_t>(slen[c2]);
            const uint32_t l3 = static_cast<uint32_t>(slen[c3]);
            const uint32_t tot = l0 + l1 + l2 + l3;
            if (tot <= cap - out) {
                const uint64_t w0 = sym[c0];
                const uint64_t w1 = sym[c1];
                const uint64_t w2 = sym[c2];
                const uint64_t w3 = sym[c3];
                EmitFsstWordBytes(dst + out, w0, l0);
                out += l0;
                EmitFsstWordBytes(dst + out, w1, l1);
                out += l1;
                EmitFsstWordBytes(dst + out, w2, l2);
                out += l2;
                EmitFsstWordBytes(dst + out, w3, l3);
                out += l3;
                i += 4u;
                continue;
            }
            return false;
        }
        if (c0 == kFsstEscapeCode) {
            if (out >= cap) return false;
            dst[out++] = cptr[i + 1u];
            i += 2u;
        } else {
            const uint32_t L = static_cast<uint32_t>(slen[c0]);
            if (L > cap || out > cap - L) return false;
            EmitFsstWordBytes(dst + out, sym[c0], L);
            out += L;
            i += 1u;
        }
    }
    while (i < clen) {
        const uint8_t c = cptr[i];
        if (c == kFsstEscapeCode) {
            if (i + 1u < clen) {
                if (out >= cap) return false;
                dst[out++] = cptr[i + 1u];
            }
            i += 2u;
        } else {
            const uint32_t L = static_cast<uint32_t>(slen[c]);
            if (L > cap || out > cap - L) return false;
            EmitFsstWordBytes(dst + out, sym[c], L);
            out += L;
            i += 1u;
        }
    }
    out_len = out;
    return true;
}

// Unbounded 4-way unrolled FSST decoder into caller-sized buffer `dst`.
TENZZA_HD TENZZA_FORCEINLINE uint32_t FsstDecompressTo(const uint8_t *cptr, uint32_t clen,
                                                       const uint64_t *sym, const uint8_t *slen,
                                                       uint8_t *dst) {
    uint32_t out = 0u;
    uint32_t i = 0u;
    while (i + 4u <= clen) {
        const uint8_t c0 = cptr[i];
        const uint8_t c1 = cptr[i + 1u];
        const uint8_t c2 = cptr[i + 2u];
        const uint8_t c3 = cptr[i + 3u];
        if (c0 != kFsstEscapeCode && c1 != kFsstEscapeCode && c2 != kFsstEscapeCode &&
            c3 != kFsstEscapeCode) {
            const uint32_t l0 = static_cast<uint32_t>(slen[c0]);
            const uint32_t l1 = static_cast<uint32_t>(slen[c1]);
            const uint32_t l2 = static_cast<uint32_t>(slen[c2]);
            const uint32_t l3 = static_cast<uint32_t>(slen[c3]);
            const uint64_t w0 = sym[c0];
            const uint64_t w1 = sym[c1];
            const uint64_t w2 = sym[c2];
            const uint64_t w3 = sym[c3];
            EmitFsstWordBytes(dst + out, w0, l0);
            out += l0;
            EmitFsstWordBytes(dst + out, w1, l1);
            out += l1;
            EmitFsstWordBytes(dst + out, w2, l2);
            out += l2;
            EmitFsstWordBytes(dst + out, w3, l3);
            out += l3;
            i += 4u;
            continue;
        }
        if (c0 == kFsstEscapeCode) {
            dst[out++] = cptr[i + 1u];
            i += 2u;
        } else {
            const uint32_t L = static_cast<uint32_t>(slen[c0]);
            EmitFsstWordBytes(dst + out, sym[c0], L);
            out += L;
            i += 1u;
        }
    }
    while (i < clen) {
        const uint8_t c = cptr[i];
        if (c == kFsstEscapeCode) {
            if (i + 1u < clen) dst[out++] = cptr[i + 1u];
            i += 2u;
        } else {
            const uint32_t L = static_cast<uint32_t>(slen[c]);
            EmitFsstWordBytes(dst + out, sym[c], L);
            out += L;
            i += 1u;
        }
    }
    return out;
}

// Register-only streaming equality between an FSST-compressed slice and a flat byte slice.
TENZZA_HD TENZZA_FORCEINLINE bool FsstEqualsFlat(const uint8_t *cptr, uint32_t clen,
                                                 const uint64_t *sym, const uint8_t *slen,
                                                 const uint8_t *flat, uint32_t flat_len) {
    uint32_t pos = 0u;
    for (uint32_t i = 0u; i < clen;) {
        const uint8_t c = cptr[i];
        if (c == kFsstEscapeCode) {
            if (i + 1u < clen) {
                if (pos >= flat_len || flat[pos] != cptr[i + 1u]) return false;
                ++pos;
            }
            i += 2u;
        } else {
            const uint32_t L = static_cast<uint32_t>(slen[c]);
            if (L > flat_len || pos > flat_len - L) return false;
            uint64_t w = sym[c];
            for (uint32_t k = 0u; k < L; ++k) {
                if (flat[pos + k] != static_cast<uint8_t>(w & 0xFFu)) return false;
                w >>= 8u;
            }
            pos += L;
            i += 1u;
        }
    }
    return pos == flat_len;
}

// Register-only streaming lexicographical comparison: FSST slice vs flat byte slice.
TENZZA_HD TENZZA_FORCEINLINE int FsstCompareFlat(const uint8_t *cptr, uint32_t clen,
                                                 const uint64_t *sym, const uint8_t *slen,
                                                 const uint8_t *flat, uint32_t flat_len) {
    uint32_t pos = 0u;
    for (uint32_t i = 0u; i < clen;) {
        const uint8_t c = cptr[i];
        if (c == kFsstEscapeCode) {
            if (i + 1u < clen) {
                if (pos >= flat_len) return 1;
                const uint8_t b = cptr[i + 1u];
                if (b != flat[pos]) return static_cast<int>(b) - static_cast<int>(flat[pos]);
                ++pos;
            }
            i += 2u;
        } else {
            const uint32_t L = static_cast<uint32_t>(slen[c]);
            uint64_t w = sym[c];
            for (uint32_t k = 0u; k < L; ++k) {
                if (pos >= flat_len) return 1;
                const uint8_t b = static_cast<uint8_t>(w & 0xFFu);
                if (b != flat[pos]) return static_cast<int>(b) - static_cast<int>(flat[pos]);
                w >>= 8u;
                ++pos;
            }
            i += 1u;
        }
    }
    return (pos < flat_len) ? -1 : 0;
}

// Register-only streaming lexicographical comparison: FSST slice A vs FSST slice B.
TENZZA_HD TENZZA_FORCEINLINE int FsstCompareFsst(const uint8_t *pa, uint32_t len_a,
                                                 const uint64_t *sym_a, const uint8_t *slen_a,
                                                 const uint8_t *pb, uint32_t len_b,
                                                 const uint64_t *sym_b, const uint8_t *slen_b) {
    uint32_t ia = 0u, ib = 0u;
    uint64_t qa = 0ULL, qb = 0ULL;
    uint32_t na = 0u, nb = 0u;
    while (true) {
        while (na == 0u && ia < len_a) {
            const uint8_t c = pa[ia];
            if (c == kFsstEscapeCode) {
                if (ia + 1u < len_a) {
                    qa = static_cast<uint64_t>(pa[ia + 1u]);
                    na = 1u;
                }
                ia += 2u;
            } else {
                qa = sym_a[c];
                na = static_cast<uint32_t>(slen_a[c]);
                ia += 1u;
            }
        }
        while (nb == 0u && ib < len_b) {
            const uint8_t c = pb[ib];
            if (c == kFsstEscapeCode) {
                if (ib + 1u < len_b) {
                    qb = static_cast<uint64_t>(pb[ib + 1u]);
                    nb = 1u;
                }
                ib += 2u;
            } else {
                qb = sym_b[c];
                nb = static_cast<uint32_t>(slen_b[c]);
                ib += 1u;
            }
        }
        if (na == 0u || nb == 0u) return (na > nb) - (na < nb);
        const uint32_t step = (na < nb) ? na : nb;
        for (uint32_t k = 0u; k < step; ++k) {
            const uint8_t ba = static_cast<uint8_t>(qa & 0xFFu);
            const uint8_t bb = static_cast<uint8_t>(qb & 0xFFu);
            if (ba != bb) return static_cast<int>(ba) - static_cast<int>(bb);
            qa >>= 8u;
            qb >>= 8u;
        }
        na -= step;
        nb -= step;
    }
}

// Extracts the first 8 decoded bytes of an FSST string into a big-endian uint64_t prefix.
TENZZA_HD TENZZA_FORCEINLINE uint64_t FsstPrefix64(const uint8_t *cptr, uint32_t clen,
                                                   const uint64_t *sym, const uint8_t *slen) {
    uint64_t out = 0ULL;
    uint32_t filled = 0u;
    for (uint32_t i = 0u; i < clen && filled < 8u;) {
        const uint8_t c = cptr[i];
        if (c == kFsstEscapeCode) {
            if (i + 1u < clen) {
                out |= static_cast<uint64_t>(cptr[i + 1u]) << (56u - (filled * 8u));
                ++filled;
            }
            i += 2u;
        } else {
            uint64_t w = sym[c];
            const uint32_t L = static_cast<uint32_t>(slen[c]);
            for (uint32_t k = 0u; k < L && filled < 8u; ++k) {
                out |= static_cast<uint64_t>(w & 0xFFu) << (56u - (filled * 8u));
                w >>= 8u;
                ++filled;
            }
            i += 1u;
        }
    }
    return out;
}

} // namespace tenzza::common::storage_views
