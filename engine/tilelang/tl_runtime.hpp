// SPDX-License-Identifier: Apache-2.0
// Portable CUDA + AMD ROCm HIP device runtime shim for AOT-generated TileLang kernels.
// Keeps native C++ builds completely free of runtime Python/TVM/TileLang dependencies.
#ifndef TENZZA_TL_RUNTIME_HPP
#define TENZZA_TL_RUNTIME_HPP
#pragma once

#include "runtime/gpu_compat.hpp"
#include "tenzza_string_api.h"
#include <cstdint>
#include <limits>

using uchar = unsigned char;
using ushort = unsigned short;
using uint = unsigned int;

namespace tenzza::tl {

__device__ __forceinline__ uint32_t MixU64To32(uint64_t x) {
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBULL;
    return static_cast<uint32_t>(x ^ (x >> 31));
}

__device__ __forceinline__ uint32_t MixPairHash1(int64_t k0, int64_t k1, uint32_t kv) {
    uint64_t x = static_cast<uint64_t>(k0);
    uint64_t y = static_cast<uint64_t>(k1) ^ (static_cast<uint64_t>(kv & 3u) * 0x9E3779B97F4A7C15ULL);
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27;
    y ^= y >> 30;
    y *= 0x94D049BB133111EBULL;
    x = (x ^ y) * 0x94D049BB133111EBULL;
    return static_cast<uint32_t>(x ^ (x >> 31));
}

__device__ __forceinline__ uint32_t MixPairHash2(int64_t k0, int64_t k1, uint32_t kv) {
    uint64_t x = static_cast<uint64_t>(k0);
    uint64_t y = static_cast<uint64_t>(k1);
    uint64_t h = (y ^ 0x9E3779B97F4A7C15ULL) ^ (x >> 29) ^ (static_cast<uint64_t>(kv & 3u) << 50);
    h *= 0xD6E8FEB86659FD93ULL;
    h ^= h >> 32;
    h = (h ^ x ^ (y >> 27)) * 0xCFEE444D8B59A89BULL;
    return static_cast<uint32_t>(h ^ (h >> 32));
}

__device__ __forceinline__ uint32_t AtomicAdd(uint32_t *addr, uint32_t val, int = 0) {
    return atomicAdd(addr, val);
}

__device__ __forceinline__ int32_t AtomicAdd(int32_t *addr, int32_t val, int = 0) {
    return atomicAdd(addr, val);
}

__device__ __forceinline__ unsigned long long AtomicAdd(unsigned long long *addr,
                                                        unsigned long long val,
                                                        int = 0) {
    return atomicAdd(addr, val);
}

__device__ __forceinline__ int64_t AtomicAdd(int64_t *addr, int64_t val, int = 0) {
    return static_cast<int64_t>(
        atomicAdd(reinterpret_cast<unsigned long long *>(addr),
                  static_cast<unsigned long long>(val)));
}

__device__ __forceinline__ uint64_t AtomicAdd(uint64_t *addr, uint64_t val, int = 0) {
    return static_cast<uint64_t>(
        atomicAdd(reinterpret_cast<unsigned long long *>(addr),
                  static_cast<unsigned long long>(val)));
}

__device__ __forceinline__ double AtomicAdd(double *addr, double val, int = 0) {
    return atomicAdd(addr, val);
}

__device__ __forceinline__ int64_t AtomicMin(int64_t *addr, int64_t val, int = 0) {
    return static_cast<int64_t>(
        atomicMin(reinterpret_cast<long long *>(addr), static_cast<long long>(val)));
}

__device__ __forceinline__ int64_t AtomicMax(int64_t *addr, int64_t val, int = 0) {
    return static_cast<int64_t>(
        atomicMax(reinterpret_cast<long long *>(addr), static_cast<long long>(val)));
}

__device__ __forceinline__ int32_t AtomicMin(int32_t *addr, int32_t val, int = 0) {
    return atomicMin(addr, val);
}

__device__ __forceinline__ int32_t AtomicMax(int32_t *addr, int32_t val, int = 0) {
    return atomicMax(addr, val);
}

__device__ __forceinline__ uint32_t AtomicOr(uint32_t *addr, uint32_t val) {
    return atomicOr(addr, val);
}

__device__ __forceinline__ uint32_t AtomicCAS(uint32_t *addr, uint32_t cmp, uint32_t val) {
    return atomicCAS(addr, cmp, val);
}

__device__ __forceinline__ uint64_t AtomicCAS(uint64_t *addr, uint64_t cmp, uint64_t val) {
    return static_cast<uint64_t>(
        atomicCAS(reinterpret_cast<unsigned long long *>(addr),
                  static_cast<unsigned long long>(cmp),
                  static_cast<unsigned long long>(val)));
}

__device__ __forceinline__ int64_t AtomicCAS(int64_t *addr, int64_t cmp, int64_t val) {
    return static_cast<int64_t>(
        atomicCAS(reinterpret_cast<unsigned long long *>(addr),
                  static_cast<unsigned long long>(cmp),
                  static_cast<unsigned long long>(val)));
}

__device__ __forceinline__ uint32_t AtomicExch(uint32_t *addr, uint32_t val) {
    return atomicExch(addr, val);
}

__device__ __forceinline__ uint64_t AtomicCASAt(uint64_t *base, uint32_t idx, uint64_t cmp, uint64_t val) {
    return AtomicCAS(base + idx, cmp, val);
}

__device__ __forceinline__ uint32_t AtomicCASAt32(uint32_t *base, uint32_t idx, uint32_t cmp, uint32_t val) {
    return AtomicCAS(base + idx, cmp, val);
}

__device__ __forceinline__ uint32_t AtomicOrAt(uint32_t *base, uint32_t idx, uint32_t val) {
    return AtomicOr(base + idx, val);
}

__device__ __forceinline__ uint32_t AtomicExchAt(uint32_t *base, uint32_t idx, uint32_t val) {
    return AtomicExch(base + idx, val);
}

__device__ __forceinline__ uint32_t AtomicAddAt32(uint32_t *base, uint32_t idx, uint32_t val) {
    return AtomicAdd(base + idx, val);
}

__device__ __forceinline__ uint64_t HashBytes64(const uchar *bytes, uint32_t begin, uint32_t end) {
    const uint32_t len = end - begin;
    uint64_t h = 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(len) * 0xBF58476D1CE4E5B9ULL);
    uint32_t pos = begin;
    while (pos + 8u <= end) {
        uint64_t w = 0;
        w = static_cast<uint64_t>(bytes[pos]) |
            (static_cast<uint64_t>(bytes[pos + 1]) << 8) |
            (static_cast<uint64_t>(bytes[pos + 2]) << 16) |
            (static_cast<uint64_t>(bytes[pos + 3]) << 24) |
            (static_cast<uint64_t>(bytes[pos + 4]) << 32) |
            (static_cast<uint64_t>(bytes[pos + 5]) << 40) |
            (static_cast<uint64_t>(bytes[pos + 6]) << 48) |
            (static_cast<uint64_t>(bytes[pos + 7]) << 56);
        h ^= w;
        h *= 0x9E3779B185EBCA87ULL;
        h ^= h >> 31;
        pos += 8u;
    }
    uint64_t tail = 0;
    for (uint32_t shift = 0; pos < end; ++pos, shift += 8u) {
        tail |= static_cast<uint64_t>(bytes[pos]) << shift;
    }
    h ^= tail;
    h *= 0xFF51AFD7ED558CCDULL;
    h ^= h >> 33;
    h *= 0xC4CEB9FE1A85EC53ULL;
    h ^= h >> 33;
    return h ? h : 1ULL;
}

__host__ __device__ __forceinline__ uint64_t Fnv1aMixByte(uint64_t h, uint8_t b) {
    h ^= static_cast<uint64_t>(b);
    return h * 1099511628211ULL;
}

__host__ __device__ __forceinline__ void BuildStopCharMask128(
    const ::TenzzaDelimitedCaptureSpec &spec, bool &use_stop_set, uchar &single_stop,
    uint64_t &stop_lo, uint64_t &stop_hi) {
    use_stop_set = (spec.flags & TENZZA_CAPTURE_FLAG_STOP_SET_IN_PREFIX3) != 0u;
    single_stop = static_cast<uchar>(spec.stop_char);
    stop_lo = 0ULL;
    stop_hi = 0ULL;
    if (use_stop_set) {
        const uint32_t slen = (spec.prefix_lens[3] <= 32u) ? spec.prefix_lens[3] : 32u;
        for (uint32_t s = 0u; s < slen; ++s) {
            const uchar c = static_cast<uchar>(spec.prefixes[3][s]);
            if (c < 64u) {
                stop_lo |= (1ULL << c);
            } else if (c < 128u) {
                stop_hi |= (1ULL << (c - 64u));
            }
        }
    }
}

__host__ __device__ __forceinline__ bool IsCaptureStopByte(
    uchar b, bool use_stop_set, uchar single_stop, uint64_t stop_lo, uint64_t stop_hi) {
    if (!use_stop_set) return b == single_stop;
    if (b < 64u) return ((stop_lo >> b) & 1ULL) != 0ULL;
    if (b < 128u) return ((stop_hi >> (b - 64u)) & 1ULL) != 0ULL;
    return false;
}

__host__ __device__ __forceinline__ bool IsValidDelimitedCaptureSpec(
    const ::TenzzaDelimitedCaptureSpec &spec) {
    if ((spec.flags & ~static_cast<uint8_t>(TENZZA_CAPTURE_FLAG_STOP_SET_IN_PREFIX3 |
                                            TENZZA_CAPTURE_FLAG_DELIM_OPTIONAL)) != 0u) {
        return false;
    }
    const bool use_stop_set = (spec.flags & TENZZA_CAPTURE_FLAG_STOP_SET_IN_PREFIX3) != 0u;
    if (use_stop_set) {
        if (spec.num_prefixes < 1u || spec.num_prefixes > 3u) return false;
        const uint8_t slen = spec.prefix_lens[3];
        if (slen < 1u || slen > 32u) return false;
        for (uint8_t s = 0u; s < slen; ++s) {
            const uint8_t sc = spec.prefixes[3][s];
            if (sc == 0u || sc > 0x7Fu || sc == static_cast<uint8_t>('\n')) return false;
        }
    } else {
        if (spec.num_prefixes < 1u || spec.num_prefixes > 4u) return false;
        if (spec.stop_char == 0u || spec.stop_char > 0x7Fu ||
            spec.stop_char == static_cast<uint8_t>('\n')) {
            return false;
        }
    }
    if (spec.opt_prefix_len > 16u) return false;
    for (uint8_t p = 0u; p < spec.num_prefixes; ++p) {
        if (spec.prefix_lens[p] > 32u) return false;
    }
    bool uss = false;
    uchar ss = 0u;
    uint64_t slo = 0ULL;
    uint64_t shi = 0ULL;
    BuildStopCharMask128(spec, uss, ss, slo, shi);
    for (uint8_t k = 0u; k < spec.opt_prefix_len; ++k) {
        const uchar ob = static_cast<uchar>(spec.opt_prefix[k]);
        if (ob == static_cast<uchar>('\n') || IsCaptureStopByte(ob, uss, ss, slo, shi)) {
            return false;
        }
    }
    return true;
}

// Deterministic non-zero 64-bit FNV-1a fingerprint over active semantic fields of the capture spec.
__host__ __device__ __forceinline__ uint64_t CaptureSpecFingerprint64(
    const ::TenzzaDelimitedCaptureSpec &spec) {
    uint64_t h = 14695981039346656037ULL;
    const bool use_stop_set = (spec.flags & TENZZA_CAPTURE_FLAG_STOP_SET_IN_PREFIX3) != 0u;
    const uint8_t max_np = use_stop_set ? 3u : 4u;
    const uint8_t np = (spec.num_prefixes <= max_np) ? spec.num_prefixes : max_np;
    h = Fnv1aMixByte(h, np);
    for (uint8_t p = 0u; p < np; ++p) {
        const uint8_t plen = (spec.prefix_lens[p] <= 32u) ? spec.prefix_lens[p] : 32u;
        h = Fnv1aMixByte(h, plen);
        for (uint8_t k = 0u; k < plen; ++k) {
            h = Fnv1aMixByte(h, spec.prefixes[p][k]);
        }
    }
    const uint8_t olen = (spec.opt_prefix_len <= 16u) ? spec.opt_prefix_len : 16u;
    h = Fnv1aMixByte(h, olen);
    for (uint8_t k = 0u; k < olen; ++k) {
        h = Fnv1aMixByte(h, spec.opt_prefix[k]);
    }
    if (use_stop_set) {
        const uint8_t slen = (spec.prefix_lens[3] <= 32u) ? spec.prefix_lens[3] : 32u;
        h = Fnv1aMixByte(h, slen);
        for (uint8_t s = 0u; s < slen; ++s) {
            h = Fnv1aMixByte(h, spec.prefixes[3][s]);
        }
    } else {
        h = Fnv1aMixByte(h, spec.stop_char);
    }
    h = Fnv1aMixByte(h, spec.flags);
    return h ? h : 1ULL;
}

// Parameterized anchored delimited capture span extractor with exact RE2 leftmost-greedy prefix
// iteration and bounded backtracking across spec.prefixes[0..num_prefixes-1].
// Returns (uint64_t(cap_begin) << 32) | uint64_t(cap_end), or (begin << 32) | end on non-match.
__host__ __device__ __forceinline__ uint64_t ExtractDelimitedCaptureSpanWithMatch(
    const uchar *bytes, uint32_t begin, uint32_t end,
    const ::TenzzaDelimitedCaptureSpec &spec, bool &out_matched) {
    out_matched = false;
    const uint32_t len = end - begin;
    bool use_stop_set = false;
    uchar stop = 0u;
    uint64_t stop_lo = 0ULL;
    uint64_t stop_hi = 0ULL;
    BuildStopCharMask128(spec, use_stop_set, stop, stop_lo, stop_hi);
    const bool delim_optional = (spec.flags & TENZZA_CAPTURE_FLAG_DELIM_OPTIONAL) != 0u;
    const uint8_t max_np = use_stop_set ? 3u : 4u;
    const uint8_t np = (spec.num_prefixes <= max_np) ? spec.num_prefixes : max_np;
    const uint32_t opt_len = (spec.opt_prefix_len <= 16u) ? spec.opt_prefix_len : 0u;
    for (uint8_t p = 0u; p < np; ++p) {
        const uint32_t plen = (spec.prefix_lens[p] <= 32u) ? spec.prefix_lens[p] : 32u;
        if (len < plen) continue;
        bool pmatch = true;
        for (uint32_t k = 0u; k < plen; ++k) {
            if (bytes[begin + k] != static_cast<uchar>(spec.prefixes[p][k])) {
                pmatch = false;
                break;
            }
        }
        if (!pmatch) continue;
        const uint32_t first = begin + plen;
        uint32_t delim = first;
        while (delim < end &&
               !IsCaptureStopByte(bytes[delim], use_stop_set, stop, stop_lo, stop_hi)) {
            ++delim;
        }
        if (delim > first && (delim < end || delim_optional)) {
            uint32_t path = (delim < end) ? (delim + 1u) : end;
            while (path < end && bytes[path] != '\n') {
                ++path;
            }
            if (path == end) {
                uint32_t cap_begin = first;
                if (opt_len > 0u && (delim - first) > opt_len) {
                    bool omatch = true;
                    for (uint32_t k = 0u; k < opt_len; ++k) {
                        if (bytes[first + k] != static_cast<uchar>(spec.opt_prefix[k])) {
                            omatch = false;
                            break;
                        }
                    }
                    if (omatch) {
                        cap_begin = first + opt_len;
                    }
                }
                out_matched = true;
                return (static_cast<uint64_t>(cap_begin) << 32u) | static_cast<uint64_t>(delim);
            }
        }
    }
    return (static_cast<uint64_t>(begin) << 32u) | static_cast<uint64_t>(end);
}

__host__ __device__ __forceinline__ uint64_t ExtractDelimitedCaptureSpan(
    const uchar *bytes, uint32_t begin, uint32_t end,
    const ::TenzzaDelimitedCaptureSpec &spec) {
    bool matched = false;
    return ExtractDelimitedCaptureSpanWithMatch(bytes, begin, end, spec, matched);
}

// Parameterized raw-buffer wrapper for TileLang AOT kernels taking CapSpec as uint8[152].
__device__ __forceinline__ uint64_t ExtractDelimitedCaptureSpanRaw(
    const uchar *bytes, uint32_t begin, uint32_t end, const uchar *spec_bytes) {
    static_assert(sizeof(::TenzzaDelimitedCaptureSpec) == 152u,
                  "TenzzaDelimitedCaptureSpec size must match TileLang CapSpec tensor");
    static_assert(alignof(::TenzzaDelimitedCaptureSpec) == 1u,
                  "TenzzaDelimitedCaptureSpec must be byte-aligned");
    if (spec_bytes == nullptr) {
        return (static_cast<uint64_t>(begin) << 32u) | static_cast<uint64_t>(end);
    }
    return ExtractDelimitedCaptureSpan(
        bytes, begin, end, *reinterpret_cast<const ::TenzzaDelimitedCaptureSpec *>(spec_bytes));
}

__device__ __forceinline__ uint32_t CountUtf8Codepoints(const uchar *bytes, uint32_t begin, uint32_t end) {
    uint32_t cnt = 0;
    for (uint32_t i = begin; i < end; ++i) {
        cnt += (bytes[i] & 0xC0u) != 0x80u;
    }
    return cnt;
}

__device__ __forceinline__ uint64_t LoadBigEndianPrefix64(const uchar *bytes, uint32_t begin, uint32_t end) {
    uint64_t pfx = 0;
    const uint32_t len = end - begin;
    const uint32_t take = len < 8u ? len : 8u;
    for (uint32_t i = 0; i < take; ++i) {
        pfx |= static_cast<uint64_t>(bytes[begin + i]) << (56u - (i << 3));
    }
    return pfx;
}

// Horspool low-nibble-skip literal substring check.
// pat (length pat_len <= 64) and shift (16 bytes) typically reside in block shared memory.
__device__ __forceinline__ uint32_t ContainsLiteralSpan(const uchar *bytes, uint32_t begin, uint32_t end,
                                                        const uchar *pat, const uchar *shift, int pat_len) {
    const uint32_t slen = end - begin;
    const uint32_t plen = static_cast<uint32_t>(pat_len);
    if (plen == 0u) return 1u;
    if (slen < plen) return 0u;
    const uchar *data = bytes + begin;
    const uchar last = pat[plen - 1u];
    for (uint32_t pos = plen - 1u; pos < slen;) {
        const uchar tail = data[pos];
        if (tail == last) {
            uint32_t i = 0;
            const uint32_t first = pos + 1u - plen;
            while (i + 1u < plen && data[first + i] == pat[i]) ++i;
            if (i + 1u == plen) return 1u;
        }
        pos += shift[tail & 15u];
    }
    return 0u;
}

// Compute exact decompressed byte length of an FSST-compressed string using shared slen[255].
__device__ __forceinline__ uint32_t FsstMeasureLen(const uchar *cbytes, uint32_t coff, uint32_t clen,
                                                   const uchar *slen) {
    uint32_t out = 0;
    const uchar *p = cbytes + coff;
    for (uint32_t i = 0; i < clen;) {
        const uchar c = p[i];
        if (c == 255u) {
            if (i + 1u < clen) out += 1u;
            i += 2u;
        } else {
            out += static_cast<uint32_t>(slen[c]);
            i += 1u;
        }
    }
    return out;
}

// Decompress an FSST-compressed string into dst + dst_off using shared sym[255], slen[255].
__device__ __forceinline__ uint32_t FsstDecompressTo(const uchar *cbytes, uint32_t coff, uint32_t clen,
                                                     const uint64_t *sym, const uchar *slen,
                                                     uchar *dst, uint32_t dst_off) {
    const uchar *p = cbytes + coff;
    uchar *out = dst + dst_off;
    uint32_t pos = 0;
    for (uint32_t i = 0; i < clen;) {
        const uchar c = p[i];
        if (c == 255u) {
            if (i + 1u < clen) out[pos++] = p[i + 1u];
            i += 2u;
        } else {
            uint64_t w = sym[c];
            const uint32_t L = static_cast<uint32_t>(slen[c]);
            for (uint32_t k = 0; k < L; ++k) {
                out[pos++] = static_cast<uchar>(w & 0xFFu);
                w >>= 8u;
            }
            i += 1u;
        }
    }
    return pos;
}

// Streaming FSST decode + Horspool substring search in a 128B local window (zero global writes, early exit).
__device__ __forceinline__ uint32_t FsstContainsLiteral(const uchar *cbytes, uint32_t coff, uint32_t clen,
                                                        const uint64_t *sym, const uchar *slen,
                                                        const uchar *pat, const uchar *shift, int pat_len) {
    const uint32_t plen = static_cast<uint32_t>(pat_len);
    if (plen == 0u) return 1u;
    if (clen == 0u) return 0u;
    uchar buf[128];
    uint32_t pos = 0;
    const uchar *p = cbytes + coff;
    for (uint32_t i = 0; i < clen;) {
        const uchar c = p[i];
        if (c == 255u) {
            if (i + 1u < clen) buf[pos++] = p[i + 1u];
            i += 2u;
        } else {
            uint64_t w = sym[c];
            const uint32_t L = static_cast<uint32_t>(slen[c]);
            for (uint32_t k = 0; k < L; ++k) {
                buf[pos++] = static_cast<uchar>(w & 0xFFu);
                w >>= 8u;
            }
            i += 1u;
        }
        if (pos >= 116u) {
            if (ContainsLiteralSpan(buf, 0u, pos, pat, shift, pat_len)) return 1u;
            const uint32_t keep = plen > 1u ? (plen - 1u) : 0u;
            const uint32_t start = pos - keep;
            for (uint32_t k = 0; k < keep; ++k) buf[k] = buf[start + k];
            pos = keep;
        }
    }
    if (pos >= plen && ContainsLiteralSpan(buf, 0u, pos, pat, shift, pat_len)) return 1u;
    return 0u;
}

// Full 256-entry Boyer-Moore-Horspool substring search on flat dictionary bytes (zero hash collision).
__device__ __forceinline__ uint32_t DictContains256(const uchar *bytes, uint32_t off, uint32_t len,
                                                    const uchar *pat, const uchar *shift256,
                                                    int pat_len) {
    const uint32_t m = static_cast<uint32_t>(pat_len);
    if (m == 0u) return 1u;
    if (len < m) return 0u;
    const uchar *s = bytes + off;
    const uchar last = pat[m - 1u];
    const uchar first = pat[0];
    uint32_t i = 0u;
    const uint32_t limit = len - m;
    while (i <= limit) {
        const uchar c = s[i + m - 1u];
        if (c == last && s[i] == first) {
            bool ok = true;
            for (uint32_t j = 1u; j + 1u < m; ++j) {
                if (s[i + j] != pat[j]) {
                    ok = false;
                    break;
                }
            }
            if (ok) return 1u;
        }
        i += static_cast<uint32_t>(shift256[c]);
    }
    return 0u;
}

// ============================================================================
// Native Compressed VARCHAR (LocalDict / FSST / Backwards-Uncompressed / Flat)
// Register-Only & Wave32/Wave64-Portable Device Helpers
// ============================================================================
constexpr int32_t kVNativeEncLocalDict = 0;
constexpr int32_t kVNativeEncFsst = 1;
constexpr int32_t kVNativeEncUncompInblock = 2;
constexpr int32_t kVNativeEncFallbackFlat = 3;
constexpr int32_t kVNativeEncDictFsst = 4;

constexpr uint8_t kVNativeValidAllValid = 0u;
constexpr uint8_t kVNativeValidAllNull = 1u;
constexpr uint8_t kVNativeValidBitmask = 2u;

struct VarcharNativeRowSpan {
    const uchar *ptr; // raw flat bytes (is_fsst == 0) or FSST compressed bytes (is_fsst == 1)
    uint32_t len;     // raw byte length (is_fsst == 0) or compressed length (is_fsst == 1)
    uint8_t is_null;  // 1 if SQL NULL, 0 otherwise
    uint8_t is_fsst;  // 1 if FSST compressed payload, 0 if uncompressed bytes
    uint16_t _pad;
};

__device__ __forceinline__ uint32_t ReadU32Unaligned(const uchar *p) {
    uint32_t w = 0u;
    __builtin_memcpy(&w, p, 4u);
    return w;
}

// Unpacks one uint32_t value at index `row_in_seg` from a 32-element LSB-first bitpacked stream.
// Alignment-safe and shift-UB-free for all bit_width in [0..32].
__device__ __forceinline__ uint32_t UnpackBitpackedU32(const uchar *packed, uint32_t row_in_seg,
                                                       uint8_t bit_width) {
    if (bit_width == 0u) return 0u;
    const uint32_t w = static_cast<uint32_t>(bit_width);
    if (w >= 32u) {
        return ReadU32Unaligned(packed + static_cast<uint64_t>(row_in_seg) * 4ULL);
    }
    const uint64_t bit_pos = static_cast<uint64_t>(row_in_seg) * static_cast<uint64_t>(w);
    const uint64_t word_idx = bit_pos >> 5u;
    const uint32_t bit_in_word = static_cast<uint32_t>(bit_pos & 31ULL);
    const uint32_t w0 = ReadU32Unaligned(packed + (word_idx << 2u));
    const uint32_t mask = (1u << w) - 1u;
    if (bit_in_word + w <= 32u) {
        return (w0 >> bit_in_word) & mask;
    }
    const uint32_t w1 = ReadU32Unaligned(packed + ((word_idx + 1ULL) << 2u));
    return ((w0 >> bit_in_word) | (w1 << (32u - bit_in_word))) & mask;
}

__device__ __forceinline__ bool ValidityBitIsValid(uint8_t valid_kind,
                                                   const uint64_t *valid_words,
                                                   uint32_t row_in_seg) {
    if (valid_kind == kVNativeValidAllValid) return true;
    if (valid_kind == kVNativeValidAllNull) return false;
    if (!valid_words) return true;
    const uint64_t word = valid_words[row_in_seg >> 6u];
    return ((word >> (row_in_seg & 63u)) & 1ULL) != 0ULL;
}

// Entry-level backwards-pool reader for LOCAL_DICT segments (code 0 == NULL).
__device__ __forceinline__ VarcharNativeRowSpan VarcharNativeReadLocalDictEntry(
    uint32_t entry_code, uint32_t num_entries, uint32_t empty_code, uint32_t bytes_len,
    const uint32_t *idx_buf, const uchar *seg_bytes) {
    VarcharNativeRowSpan out{};
    if (entry_code == 0u || entry_code >= num_entries) {
        out.is_null = 1u;
        return out;
    }
    if (entry_code == empty_code) {
        return out; // non-null empty string ""
    }
    const uint32_t end_off = idx_buf[entry_code];
    const uint32_t prev_off = idx_buf[entry_code - 1u];
    const uint32_t len = (end_off >= prev_off) ? (end_off - prev_off) : 0u;
    out.len = len;
    out.ptr = (len > 0u && end_off <= bytes_len) ? (seg_bytes + (bytes_len - end_off)) : nullptr;
    return out;
}

// Unified native compressed VARCHAR row reader:
// - LOCAL_DICT (0): backwards pool at seg_bytes + bytes_len - idx_buf[code]
// - FSST (1): compressed slice at seg_bytes + fsst_coffs[row_in_seg] of length fsst_clens[row_in_seg]
// - UNCOMPRESSED_INBLOCK (2): BACKWARDS pool at seg_bytes + bytes_len - idx_buf[row_in_seg]
// - FALLBACK_FLAT (3): forward pool at seg_bytes + idx_buf[row_in_seg]
// Enforces validity (ALL_VALID / ALL_NULL / BITMASK) and exact NULL vs "" distinction.
__device__ __forceinline__ VarcharNativeRowSpan VarcharNativeReadBackwards(
    int32_t encoding, uint8_t bit_width, uint8_t has_symtable, uint8_t valid_kind,
    uint32_t num_entries, uint32_t empty_code, uint32_t bytes_len,
    const uchar *packed, const uint32_t *idx_buf, const uchar *seg_bytes,
    const uint32_t *fsst_coffs, const uint32_t *fsst_clens,
    const uint64_t *valid_words, uint32_t row_in_seg) {
    VarcharNativeRowSpan out{};
    if (!ValidityBitIsValid(valid_kind, valid_words, row_in_seg)) {
        out.is_null = 1u;
        return out;
    }
    if (encoding == kVNativeEncLocalDict || encoding == kVNativeEncDictFsst) {
        const uint32_t code = UnpackBitpackedU32(packed, row_in_seg, bit_width);
        VarcharNativeRowSpan sp = VarcharNativeReadLocalDictEntry(
            code, num_entries, empty_code, bytes_len, idx_buf, seg_bytes);
        if (encoding == kVNativeEncDictFsst && sp.is_null == 0u && sp.len > 0u &&
            has_symtable != 0u) {
            sp.is_fsst = 1u;
        }
        return sp;
    }
    if (encoding == kVNativeEncFsst) {
        if (!has_symtable || !fsst_coffs || !fsst_clens) {
            return out; // valid empty string ""
        }
        const uint32_t clen = fsst_clens[row_in_seg];
        if (clen == 0u) {
            return out; // valid empty string ""
        }
        const uint32_t coff = fsst_coffs[row_in_seg];
        out.ptr = seg_bytes + coff;
        out.len = clen;
        out.is_fsst = 1u;
        return out;
    }
    if (encoding == kVNativeEncUncompInblock) {
        const uint32_t end_off = idx_buf[row_in_seg];
        const uint32_t prev_off = (row_in_seg > 0u) ? idx_buf[row_in_seg - 1u] : 0u;
        const uint32_t len = (end_off >= prev_off) ? (end_off - prev_off) : 0u;
        out.len = len;
        out.ptr = (len > 0u && end_off <= bytes_len) ? (seg_bytes + (bytes_len - end_off)) : nullptr;
        return out;
    }
    // FALLBACK_FLAT (forward offsets ends[row_in_seg]..ends[row_in_seg + 1])
    const uint32_t b0 = idx_buf[row_in_seg];
    const uint32_t b1 = idx_buf[row_in_seg + 1u];
    const uint32_t len = (b1 >= b0) ? (b1 - b0) : 0u;
    out.len = len;
    out.ptr = (len > 0u && b1 <= bytes_len) ? (seg_bytes + b0) : nullptr;
    return out;
}

// Compute exact UTF-8 codepoint count (LENGTH) of an FSST-compressed string without decompression.
// Sums sym_utf8_len[c] for symbols; for escape 255 + literal byte x, counts 1 iff (x & 0xC0) != 0x80.
__device__ __forceinline__ uint32_t FsstMeasureUtf8Len(const uchar *cbytes, uint32_t coff,
                                                       uint32_t clen, const uchar *sym_utf8_len) {
    uint32_t out = 0u;
    const uchar *p = cbytes + coff;
    for (uint32_t i = 0u; i < clen;) {
        const uchar c = p[i];
        if (c == 255u) {
            if (i + 1u < clen) {
                const uchar x = p[i + 1u];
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

// Builds 256-entry 64-bit Shift-And (Bitap) character mask for patterns of length 1..64.
// Supports both exact and ASCII case-insensitive matching with zero runtime branch overhead.
__host__ __device__ __forceinline__ void BuildShiftAndMask64(const uchar *pat, uint32_t pat_len,
                                                             bool case_insensitive,
                                                             uint64_t out_mask[256]) {
    for (uint32_t b = 0u; b < 256u; ++b) out_mask[b] = 0ULL;
    const uint32_t m = pat_len <= 64u ? pat_len : 64u;
    for (uint32_t j = 0u; j < m; ++j) {
        const uchar ch = pat[j];
        const uint64_t bit = 1ULL << j;
        out_mask[ch] |= bit;
        if (case_insensitive) {
            if (ch >= 'a' && ch <= 'z') {
                out_mask[ch - ('a' - 'A')] |= bit;
            } else if (ch >= 'A' && ch <= 'Z') {
                out_mask[ch + ('a' - 'A')] |= bit;
            }
        }
    }
}

// Register-only Shift-And substring match on uncompressed bytes (supports exact & case-insensitive).
__device__ __forceinline__ uint32_t ContainsShiftAndSpan(const uchar *bytes, uint32_t len,
                                                         const uint64_t *char_mask, int pat_len) {
    if (pat_len <= 0) return 1u;
    if (pat_len > 64 || len < static_cast<uint32_t>(pat_len)) return 0u;
    const uint64_t accept = 1ULL << static_cast<uint32_t>(pat_len - 1);
    uint64_t state = 0ULL;
    for (uint32_t i = 0u; i < len; ++i) {
        state = ((state << 1u) | 1ULL) & char_mask[bytes[i]];
        if (state & accept) return 1u;
    }
    return 0u;
}

// Register-only Shift-And substring match directly over FSST bytes (zero local array, zero decode).
__device__ __forceinline__ uint32_t FsstContainsRegOnly(const uchar *cbytes, uint32_t coff,
                                                        uint32_t clen, const uint64_t *sym,
                                                        const uchar *slen,
                                                        const uint64_t *char_mask, int pat_len) {
    if (pat_len <= 0) return 1u;
    if (clen == 0u || pat_len > 64) return 0u;
    const uint64_t accept = 1ULL << static_cast<uint32_t>(pat_len - 1);
    uint64_t state = 0ULL;
    const uchar *p = cbytes + coff;
    for (uint32_t i = 0u; i < clen;) {
        const uchar c = p[i];
        if (c == 255u) {
            if (i + 1u < clen) {
                state = ((state << 1u) | 1ULL) & char_mask[p[i + 1u]];
                if (state & accept) return 1u;
            }
            i += 2u;
        } else {
            uint64_t w = sym[c];
            const uint32_t L = static_cast<uint32_t>(slen[c]);
            for (uint32_t k = 0u; k < L; ++k) {
                state = ((state << 1u) | 1ULL) & char_mask[static_cast<uchar>(w & 0xFFu)];
                if (state & accept) return 1u;
                w >>= 8u;
            }
            i += 1u;
        }
    }
    return 0u;
}

// Precomputes the exact affine Shift-And state transition for one FSST symbol (L <= 8 bytes):
//   state_next = ((state << L) & A) | B
//   matched    = self_hit || ((state & H) != 0)
__device__ __forceinline__ void FsstBuildShiftAndSymEntry(uint64_t sym_word, uint32_t sym_len,
                                                          const uint64_t *char_mask, int pat_len,
                                                          uint64_t &out_A, uint64_t &out_B,
                                                          uint64_t &out_H, uint32_t &out_self_hit) {
    const uint64_t accept =
        (pat_len > 0 && pat_len <= 64) ? (1ULL << static_cast<uint32_t>(pat_len - 1)) : 0ULL;
    uint64_t A = ~0ULL;
    uint64_t B = 0ULL;
    uint64_t H = 0ULL;
    uint32_t self_hit = 0u;
    uint64_t w = sym_word;
    const uint32_t m = static_cast<uint32_t>(pat_len);
    for (uint32_t k = 0u; k < sym_len; ++k) {
        const uint64_t cm = char_mask[static_cast<uchar>(w & 0xFFu)];
        w >>= 8u;
        A = (A << 1u) & cm;
        B = ((B << 1u) | 1ULL) & cm;
        if (B & accept) self_hit = 1u;
        if ((A & accept) && (k + 1u < m)) {
            H |= (accept >> (k + 1u));
        }
    }
    out_A = A;
    out_B = B;
    out_H = H;
    out_self_hit = self_hit;
}

// Compressed-domain register-only FSST substring match: 1 iteration per compressed byte!
__device__ __forceinline__ uint32_t FsstContainsPrecompRegOnly(
    const uchar *cbytes, uint32_t coff, uint32_t clen,
    const uchar *slen, const uint64_t *sym_A, const uint64_t *sym_B,
    const uint64_t *sym_H, const uint64_t *sym_self_bits,
    const uint64_t *char_mask, int pat_len) {
    if (pat_len <= 0) return 1u;
    if (clen == 0u || pat_len > 64) return 0u;
    const uint64_t accept = 1ULL << static_cast<uint32_t>(pat_len - 1);
    uint64_t state = 0ULL;
    const uchar *p = cbytes + coff;
    for (uint32_t i = 0u; i < clen;) {
        const uchar c = p[i];
        if (c == 255u) {
            if (i + 1u < clen) {
                state = ((state << 1u) | 1ULL) & char_mask[p[i + 1u]];
                if (state & accept) return 1u;
            }
            i += 2u;
        } else {
            if (((sym_self_bits[c >> 6u] >> (c & 63u)) & 1ULL) != 0ULL) return 1u;
            if ((state & sym_H[c]) != 0ULL) return 1u;
            const uint32_t L = static_cast<uint32_t>(slen[c]);
            state = ((state << L) & sym_A[c]) | sym_B[c];
            i += 1u;
        }
    }
    return 0u;
}

// Streaming FSST delimited capture core matching ExtractDelimitedCaptureSpan bit-for-bit across
// 1..4 prefixes, bounded RE2 backtracking, optional-prefix stripping, multi-byte FSST symbols,
// newlines before/after stop_char, and zero-decode compressed tail scanning via sym_has_nl[4].
template <bool FillHostBuf, bool NeedLenAndPfx>
__device__ __forceinline__ int FsstDelimitedCaptureCore(
    const uchar *cbytes, uint32_t coff, uint32_t clen,
    const uint64_t *sym, const uchar *slen, const uchar *len_lut,
    const uint64_t *sym_has_nl, int byte_length,
    const ::TenzzaDelimitedCaptureSpec &spec,
    uchar *host_buf, uint32_t host_cap,
    uint32_t &out_cap_begin, uint32_t &out_cap_len,
    uint32_t &out_dec_bytes, uint32_t &out_str_len, uint64_t &out_str_pfx64) {
    out_cap_begin = 0u;
    out_cap_len = 0u;
    out_dec_bytes = 0u;
    out_str_len = 0u;
    out_str_pfx64 = 0ULL;
    if (clen == 0u) return 0;

    bool use_stop_set = false;
    uchar stop = 0u;
    uint64_t stop_lo = 0ULL;
    uint64_t stop_hi = 0ULL;
    BuildStopCharMask128(spec, use_stop_set, stop, stop_lo, stop_hi);
    const uint8_t max_np = use_stop_set ? 3u : 4u;
    const uint8_t np = (spec.num_prefixes <= max_np) ? spec.num_prefixes : max_np;
    const uint32_t opt_len = (spec.opt_prefix_len <= 16u) ? spec.opt_prefix_len : 0u;
    uint32_t max_plen = 0u;
    for (uint8_t pidx = 0u; pidx < np; ++pidx) {
        const uint32_t pl = (spec.prefix_lens[pidx] <= 32u) ? spec.prefix_lens[pidx] : 32u;
        if (pl > max_plen) max_plen = pl;
    }
    const uint32_t head_need = max_plen + opt_len; // <= 48 bytes
    const uint32_t exit_min_bpos =
        NeedLenAndPfx ? ((head_need > 8u) ? head_need : 8u) : head_need;

    (void)len_lut;
    (void)byte_length;
    (void)host_buf;
    (void)host_cap;
    uchar head_buf[48];
    uint32_t bpos = 0u;
    uint32_t total_len = 0u;
    uint64_t pfx64 = 0ULL;
    (void)total_len;
    (void)pfx64;
    uint32_t first_stop_ge_max = 0xFFFFFFFFu;
    uint32_t last_nl_pos = 0xFFFFFFFFu;
    bool pfx_checked = false;
    bool any_pfx_match = false;
    bool need_stop_after_max = false;

    const uchar *p = cbytes + coff;
    uint32_t i = 0u;
    while (i < clen) {
        const uchar c = p[i];
        if (c == 255u) {
            if (i + 1u < clen) {
                const uchar x = p[i + 1u];
                if constexpr (NeedLenAndPfx) {
                    total_len += byte_length ? 1u : (((x & 0xC0u) != 0x80u) ? 1u : 0u);
                    if (bpos < 8u) {
                        pfx64 |= static_cast<uint64_t>(x) << (56u - (bpos << 3u));
                    }
                }
                if (bpos < head_need) head_buf[bpos] = x;
                if constexpr (FillHostBuf) {
                    if (bpos < host_cap) host_buf[bpos] = x;
                }
                if (bpos >= max_plen &&
                    IsCaptureStopByte(x, use_stop_set, stop, stop_lo, stop_hi) &&
                    first_stop_ge_max == 0xFFFFFFFFu) {
                    first_stop_ge_max = bpos;
                }
                if (x == '\n') last_nl_pos = bpos;
                ++bpos;
            }
            i += 2u;
        } else {
            uint64_t w = sym[c];
            const uint32_t L = static_cast<uint32_t>(slen[c]);
            if constexpr (NeedLenAndPfx) {
                total_len += static_cast<uint32_t>(len_lut[c]);
            }
            for (uint32_t k = 0u; k < L; ++k) {
                const uchar b = static_cast<uchar>(w & 0xFFu);
                w >>= 8u;
                if constexpr (NeedLenAndPfx) {
                    if (bpos < 8u) {
                        pfx64 |= static_cast<uint64_t>(b) << (56u - (bpos << 3u));
                    }
                }
                if (bpos < head_need) head_buf[bpos] = b;
                if constexpr (FillHostBuf) {
                    if (bpos < host_cap) host_buf[bpos] = b;
                }
                if (bpos >= max_plen &&
                    IsCaptureStopByte(b, use_stop_set, stop, stop_lo, stop_hi) &&
                    first_stop_ge_max == 0xFFFFFFFFu) {
                    first_stop_ge_max = bpos;
                }
                if (b == '\n') last_nl_pos = bpos;
                ++bpos;
            }
            i += 1u;
        }
        if (!pfx_checked && bpos >= max_plen) {
            pfx_checked = true;
            for (uint8_t idx = 0u; idx < np; ++idx) {
                const uint32_t pl =
                    (spec.prefix_lens[idx] <= 32u) ? spec.prefix_lens[idx] : 32u;
                bool ok = true;
                for (uint32_t k = 0u; k < pl; ++k) {
                    if (head_buf[k] != static_cast<uchar>(spec.prefixes[idx][k])) {
                        ok = false;
                        break;
                    }
                }
                if (!ok) continue;
                any_pfx_match = true;
                bool found_in_pfx = false;
                for (uint32_t j = pl; j < max_plen; ++j) {
                    if (IsCaptureStopByte(head_buf[j], use_stop_set, stop, stop_lo, stop_hi)) {
                        found_in_pfx = true;
                        break;
                    }
                }
                if (!found_in_pfx) need_stop_after_max = true;
            }
        }
        if (pfx_checked && bpos >= exit_min_bpos) {
            if (!any_pfx_match || !need_stop_after_max || first_stop_ge_max != 0xFFFFFFFFu) {
                break;
            }
        }
    }

    // Zero-decode compressed tail scan using sym_has_nl[4].
    uint32_t dec_bytes = bpos;
    bool tail_has_nl = false;
    const bool check_tail_nl = any_pfx_match;
    while (i < clen) {
        const uchar c = p[i];
        if (c == 255u) {
            if (i + 1u < clen) {
                const uchar x = p[i + 1u];
                if (check_tail_nl && x == '\n') tail_has_nl = true;
                if constexpr (NeedLenAndPfx) {
                    total_len += byte_length ? 1u : (((x & 0xC0u) != 0x80u) ? 1u : 0u);
                }
                ++dec_bytes;
            }
            i += 2u;
        } else {
            if (check_tail_nl && ((sym_has_nl[c >> 6u] >> (c & 63u)) & 1ULL) != 0ULL) {
                tail_has_nl = true;
            }
            if constexpr (NeedLenAndPfx) {
                total_len += static_cast<uint32_t>(len_lut[c]);
            }
            dec_bytes += static_cast<uint32_t>(slen[c]);
            i += 1u;
        }
    }

    out_dec_bytes = dec_bytes;
    if constexpr (NeedLenAndPfx) {
        out_str_len = total_len;
        out_str_pfx64 = pfx64;
    }

    if (tail_has_nl) {
        out_cap_begin = 0u;
        out_cap_len = dec_bytes;
        return 0;
    }

    const uint32_t pfx_avail = (dec_bytes < max_plen) ? dec_bytes : max_plen;
    for (uint8_t idx = 0u; idx < np; ++idx) {
        const uint32_t pl = (spec.prefix_lens[idx] <= 32u) ? spec.prefix_lens[idx] : 32u;
        if (dec_bytes < pl) continue;
        bool ok = true;
        for (uint32_t k = 0u; k < pl; ++k) {
            if (head_buf[k] != static_cast<uchar>(spec.prefixes[idx][k])) {
                ok = false;
                break;
            }
        }
        if (!ok) continue;
        uint32_t delim = 0xFFFFFFFFu;
        for (uint32_t j = pl; j < pfx_avail; ++j) {
            if (IsCaptureStopByte(head_buf[j], use_stop_set, stop, stop_lo, stop_hi)) {
                delim = j;
                break;
            }
        }
        const bool delim_optional = (spec.flags & TENZZA_CAPTURE_FLAG_DELIM_OPTIONAL) != 0u;
        if (delim == 0xFFFFFFFFu) {
            delim = first_stop_ge_max;
        }
        if (delim == 0xFFFFFFFFu && delim_optional) {
            delim = dec_bytes;
        }
        if (delim > pl && (delim < dec_bytes || (delim_optional && delim == dec_bytes))) {
            if (last_nl_pos == 0xFFFFFFFFu || last_nl_pos <= delim) {
                uint32_t cap_begin = pl;
                if (opt_len > 0u && (delim - pl) > opt_len) {
                    bool omatch = true;
                    for (uint32_t k = 0u; k < opt_len; ++k) {
                        if (head_buf[pl + k] != static_cast<uchar>(spec.opt_prefix[k])) {
                            omatch = false;
                            break;
                        }
                    }
                    if (omatch) {
                        cap_begin = pl + opt_len;
                    }
                }
                if constexpr (FillHostBuf) {
                    if (delim > host_cap) {
                        return -1;
                    }
                }
                out_cap_begin = cap_begin;
                out_cap_len = delim - cap_begin;
                return 1;
            }
        }
    }

    out_cap_begin = 0u;
    out_cap_len = dec_bytes;
    return 0;
}

// Parameterized FSST delimited capture extractor with early-exit compressed tail scan.
// Returns:
//   1: matched; captured bytes reside in host_buf[out_host_off .. out_host_off + out_host_len)
//   0: capture did not match (full original string is the key)
//  -1: matched capture end exceeded host_cap (caller uses streaming/decoded exact fallback)
__device__ __forceinline__ int FsstExtractDelimitedCaptureEarlyExit(
    const uchar *cbytes, uint32_t coff, uint32_t clen,
    const uint64_t *sym, const uchar *slen, const uchar *len_lut,
    const uint64_t *sym_has_nl, int byte_length,
    const ::TenzzaDelimitedCaptureSpec &spec,
    uchar *host_buf, uint32_t host_cap,
    uint32_t &out_host_off, uint32_t &out_host_len,
    uint32_t &out_str_len, uint64_t &out_str_pfx64) {
    uint32_t dec_bytes_unused = 0u;
    return FsstDelimitedCaptureCore<true, true>(
        cbytes, coff, clen, sym, slen, len_lut, sym_has_nl, byte_length, spec, host_buf, host_cap,
        out_host_off, out_host_len, dec_bytes_unused, out_str_len, out_str_pfx64);
}

// Unbounded streaming FSST slice finder for any TenzzaDelimitedCaptureSpec (no host_cap limit).
// Sets (out_begin, out_len) to the captured byte slice on match, or (0, dec_bytes) on non-match.
// Returns 1 if matched, 0 otherwise.
__device__ __forceinline__ int FsstFindDelimitedCaptureSlice(
    const uchar *cbytes, uint32_t coff, uint32_t clen,
    const uint64_t *sym, const uchar *slen, const uint64_t *sym_has_nl,
    const ::TenzzaDelimitedCaptureSpec &spec,
    uint32_t &out_begin, uint32_t &out_len, uint32_t &out_dec_bytes) {
    uint32_t str_len_unused = 0u;
    uint64_t pfx_unused = 0ULL;
    return FsstDelimitedCaptureCore<false, false>(
        cbytes, coff, clen, sym, slen, slen, sym_has_nl, 1, spec, nullptr, 0u,
        out_begin, out_len, out_dec_bytes, str_len_unused, pfx_unused);
}

// Register-only big-endian 8-byte prefix extractor for FSST strings (stops after 8 decoded bytes).
__device__ __forceinline__ uint64_t FsstPrefix64(const uchar *cbytes, uint32_t coff, uint32_t clen,
                                                 const uint64_t *sym, const uchar *slen) {
    uint64_t pfx = 0ULL;
    uint32_t pos = 0u;
    const uchar *p = cbytes + coff;
    for (uint32_t i = 0u; i < clen && pos < 8u;) {
        const uchar c = p[i];
        if (c == 255u) {
            if (i + 1u < clen) {
                pfx |= static_cast<uint64_t>(p[i + 1u]) << (56u - (pos << 3u));
                ++pos;
            }
            i += 2u;
        } else {
            uint64_t w = sym[c];
            const uint32_t L = static_cast<uint32_t>(slen[c]);
            for (uint32_t k = 0u; k < L && pos < 8u; ++k) {
                pfx |= static_cast<uint64_t>(w & 0xFFu) << (56u - (pos << 3u));
                w >>= 8u;
                ++pos;
            }
            i += 1u;
        }
    }
    return pfx;
}

// Register-only big-endian 8-byte slice at arbitrary byte_offset (for deep prefix tie refinement).
__device__ __forceinline__ uint64_t FsstPrefix64At(const uchar *cbytes, uint32_t coff,
                                                   uint32_t clen, const uint64_t *sym,
                                                   const uchar *slen, uint32_t byte_offset) {
    uint64_t pfx = 0ULL;
    uint32_t pos = 0u;
    const uint32_t stop = byte_offset + 8u;
    const uchar *p = cbytes + coff;
    for (uint32_t i = 0u; i < clen && pos < stop;) {
        const uchar c = p[i];
        if (c == 255u) {
            if (i + 1u < clen) {
                if (pos >= byte_offset) {
                    const uint32_t d = pos - byte_offset;
                    pfx |= static_cast<uint64_t>(p[i + 1u]) << (56u - (d << 3u));
                }
                ++pos;
            }
            i += 2u;
        } else {
            const uint32_t L = static_cast<uint32_t>(slen[c]);
            if (pos + L <= byte_offset) {
                pos += L;
            } else {
                uint64_t w = sym[c];
                for (uint32_t k = 0u; k < L && pos < stop; ++k) {
                    if (pos >= byte_offset) {
                        const uint32_t d = pos - byte_offset;
                        pfx |= static_cast<uint64_t>(w & 0xFFu) << (56u - (d << 3u));
                    }
                    w >>= 8u;
                    ++pos;
                }
            }
            i += 1u;
        }
    }
    return pfx;
}

__device__ __forceinline__ uint64_t LoadBigEndianPrefix64At(const uchar *bytes, uint32_t len,
                                                            uint32_t byte_offset) {
    if (byte_offset >= len) return 0ULL;
    uint64_t pfx = 0ULL;
    const uint32_t rem = len - byte_offset;
    const uint32_t take = rem < 8u ? rem : 8u;
    for (uint32_t i = 0u; i < take; ++i) {
        pfx |= static_cast<uint64_t>(bytes[byte_offset + i]) << (56u - (i << 3u));
    }
    return pfx;
}

// Register-only FSST 64-bit hash producing bit-exact equality with HashBytes64(decoded_bytes).
__device__ __forceinline__ uint64_t FsstHashBytes64WithLen(const uchar *cbytes, uint32_t coff,
                                                           uint32_t clen, const uint64_t *sym,
                                                           const uchar *slen, uint32_t dec_len) {
    uint64_t h = 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(dec_len) * 0xBF58476D1CE4E5B9ULL);
    uint64_t acc = 0ULL;
    uint32_t acc_bytes = 0u;
    const uchar *p = cbytes + coff;
    for (uint32_t i = 0u; i < clen;) {
        uint64_t w = 0ULL;
        uint32_t L = 0u;
        const uchar c = p[i];
        if (c == 255u) {
            if (i + 1u < clen) {
                w = static_cast<uint64_t>(p[i + 1u]);
                L = 1u;
            }
            i += 2u;
        } else {
            L = static_cast<uint32_t>(slen[c]);
            w = sym[c];
            if (L < 8u) {
                w &= (1ULL << (L << 3u)) - 1ULL;
            }
            i += 1u;
        }
        if (L == 0u) continue;
        acc |= (w << (acc_bytes << 3u));
        if (acc_bytes + L >= 8u) {
            h ^= acc;
            h *= 0x9E3779B185EBCA87ULL;
            h ^= h >> 31u;
            const uint32_t consumed = 8u - acc_bytes;
            acc = (consumed < 8u && consumed < L) ? (w >> (consumed << 3u)) : 0ULL;
            acc_bytes = L - consumed;
        } else {
            acc_bytes += L;
        }
    }
    h ^= acc;
    h *= 0xFF51AFD7ED558CCDULL;
    h ^= h >> 33u;
    h *= 0xC4CEB9FE1A85EC53ULL;
    h ^= h >> 33u;
    return h ? h : 1ULL;
}

__device__ __forceinline__ uint64_t FsstHashBytes64(const uchar *cbytes, uint32_t coff,
                                                    uint32_t clen, const uint64_t *sym,
                                                    const uchar *slen) {
    const uint32_t dec_len = FsstMeasureLen(cbytes, coff, clen, slen);
    return FsstHashBytes64WithLen(cbytes, coff, clen, sym, slen, dec_len);
}

// Register-only streaming equality: FSST string vs volatile uncompressed byte slice (L1-bypass safe).
__device__ __forceinline__ bool FsstEqualsVolatileFlat(const uchar *cbytes, uint32_t coff,
                                                       uint32_t clen, const uint64_t *sym,
                                                       const uchar *slen,
                                                       const volatile uchar *flat,
                                                       uint32_t flat_len) {
    uint32_t pos = 0u;
    const uchar *p = cbytes + coff;
    for (uint32_t i = 0u; i < clen;) {
        const uchar c = p[i];
        if (c == 255u) {
            if (i + 1u < clen) {
                if (pos >= flat_len || flat[pos] != p[i + 1u]) return false;
                ++pos;
            }
            i += 2u;
        } else {
            uint64_t w = sym[c];
            const uint32_t L = static_cast<uint32_t>(slen[c]);
            if (pos + L > flat_len) return false;
            for (uint32_t k = 0u; k < L; ++k) {
                if (flat[pos + k] != static_cast<uchar>(w & 0xFFu)) return false;
                w >>= 8u;
            }
            pos += L;
            i += 1u;
        }
    }
    return pos == flat_len;
}

// Register-only streaming equality: FSST string vs uncompressed byte slice (zero decode buffer).
__device__ __forceinline__ bool FsstEqualsFlat(const uchar *cbytes, uint32_t coff, uint32_t clen,
                                               const uint64_t *sym, const uchar *slen,
                                               const uchar *flat, uint32_t flat_len) {
    uint32_t pos = 0u;
    const uchar *p = cbytes + coff;
    for (uint32_t i = 0u; i < clen;) {
        const uchar c = p[i];
        if (c == 255u) {
            if (i + 1u < clen) {
                if (pos >= flat_len || flat[pos] != p[i + 1u]) return false;
                ++pos;
            }
            i += 2u;
        } else {
            uint64_t w = sym[c];
            const uint32_t L = static_cast<uint32_t>(slen[c]);
            if (pos + L > flat_len) return false;
            for (uint32_t k = 0u; k < L; ++k) {
                if (flat[pos + k] != static_cast<uchar>(w & 0xFFu)) return false;
                w >>= 8u;
            }
            pos += L;
            i += 1u;
        }
    }
    return pos == flat_len;
}

// Register-only streaming lexicographical compare: FSST string vs uncompressed bytes (early exit).
__device__ __forceinline__ int FsstCompareFlat(const uchar *cbytes, uint32_t coff, uint32_t clen,
                                               const uint64_t *sym, const uchar *slen,
                                               const uchar *flat, uint32_t flat_len) {
    uint32_t pos = 0u;
    const uchar *p = cbytes + coff;
    for (uint32_t i = 0u; i < clen;) {
        const uchar c = p[i];
        if (c == 255u) {
            if (i + 1u < clen) {
                if (pos >= flat_len) return 1;
                const uchar a = p[i + 1u];
                const uchar b = flat[pos];
                if (a != b) return static_cast<int>(a) - static_cast<int>(b);
                ++pos;
            }
            i += 2u;
        } else {
            uint64_t w = sym[c];
            const uint32_t L = static_cast<uint32_t>(slen[c]);
            for (uint32_t k = 0u; k < L; ++k) {
                if (pos >= flat_len) return 1;
                const uchar a = static_cast<uchar>(w & 0xFFu);
                const uchar b = flat[pos];
                if (a != b) return static_cast<int>(a) - static_cast<int>(b);
                w >>= 8u;
                ++pos;
            }
            i += 1u;
        }
    }
    return (pos < flat_len) ? -1 : 0;
}

// Register-only dual-queue streaming lexicographical compare: FSST vs FSST (early exit).
__device__ __forceinline__ int FsstCompareFsst(const uchar *ca, uint32_t off_a, uint32_t len_a,
                                               const uint64_t *sym_a, const uchar *slen_a,
                                               const uchar *cb, uint32_t off_b, uint32_t len_b,
                                               const uint64_t *sym_b, const uchar *slen_b) {
    const uchar *pa = ca + off_a;
    const uchar *pb = cb + off_b;
    uint32_t ia = 0u, ib = 0u;
    uint64_t qa = 0ULL, qb = 0ULL;
    uint32_t na = 0u, nb = 0u;
    while (true) {
        while (na == 0u && ia < len_a) {
            const uchar c = pa[ia];
            if (c == 255u) {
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
            const uchar c = pb[ib];
            if (c == 255u) {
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
        if (na == 0u || nb == 0u) {
            return (na > nb) - (na < nb);
        }
        const uint32_t step = na < nb ? na : nb;
        for (uint32_t k = 0u; k < step; ++k) {
            const uchar ba = static_cast<uchar>(qa & 0xFFu);
            const uchar bb = static_cast<uchar>(qb & 0xFFu);
            if (ba != bb) return static_cast<int>(ba) - static_cast<int>(bb);
            qa >>= 8u;
            qb >>= 8u;
        }
        na -= step;
        nb -= step;
    }
}

// Unified register-only lexicographical row comparator across any pair of VarcharNativeRowSpan.
// Non-null values compare before NULL (NULLS LAST).
__device__ __forceinline__ int FsstCompareRow(const VarcharNativeRowSpan &a,
                                              const uint64_t *sym_a, const uchar *slen_a,
                                              const VarcharNativeRowSpan &b,
                                              const uint64_t *sym_b, const uchar *slen_b) {
    if (a.is_null != b.is_null) return a.is_null ? 1 : -1;
    if (a.is_null) return 0;
    if (!a.is_fsst && !b.is_fsst) {
        const uint32_t common = a.len < b.len ? a.len : b.len;
        for (uint32_t i = 0u; i < common; ++i) {
            if (a.ptr[i] != b.ptr[i]) return static_cast<int>(a.ptr[i]) - static_cast<int>(b.ptr[i]);
        }
        return (a.len > b.len) - (a.len < b.len);
    }
    if (a.is_fsst && !b.is_fsst) {
        return FsstCompareFlat(a.ptr, 0u, a.len, sym_a, slen_a, b.ptr, b.len);
    }
    if (!a.is_fsst && b.is_fsst) {
        return -FsstCompareFlat(b.ptr, 0u, b.len, sym_b, slen_b, a.ptr, a.len);
    }
    return FsstCompareFsst(a.ptr, 0u, a.len, sym_a, slen_a, b.ptr, 0u, b.len, sym_b, slen_b);
}

} // namespace tenzza::tl

// TileLang generated code calls unqualified AtomicAdd / AtomicMin / AtomicMax
using tenzza::tl::AtomicAdd;
using tenzza::tl::AtomicAddAt32;
using tenzza::tl::AtomicCAS;
using tenzza::tl::AtomicCASAt;
using tenzza::tl::AtomicCASAt32;
using tenzza::tl::AtomicExch;
using tenzza::tl::AtomicExchAt;
using tenzza::tl::AtomicMax;
using tenzza::tl::AtomicMin;
using tenzza::tl::AtomicOr;
using tenzza::tl::AtomicOrAt;
using tenzza::tl::BuildShiftAndMask64;
using tenzza::tl::ContainsLiteralSpan;
using tenzza::tl::ContainsShiftAndSpan;
using tenzza::tl::CountUtf8Codepoints;
using tenzza::tl::DictContains256;
using tenzza::tl::CaptureSpecFingerprint64;
using tenzza::tl::ExtractDelimitedCaptureSpan;
using tenzza::tl::ExtractDelimitedCaptureSpanRaw;
using tenzza::tl::ExtractDelimitedCaptureSpanWithMatch;
using tenzza::tl::FsstDelimitedCaptureCore;
using tenzza::tl::FsstExtractDelimitedCaptureEarlyExit;
using tenzza::tl::FsstFindDelimitedCaptureSlice;
using tenzza::tl::IsValidDelimitedCaptureSpec;
using tenzza::tl::FsstBuildShiftAndSymEntry;
using tenzza::tl::FsstCompareFlat;
using tenzza::tl::FsstCompareFsst;
using tenzza::tl::FsstCompareRow;
using tenzza::tl::FsstContainsLiteral;
using tenzza::tl::FsstContainsPrecompRegOnly;
using tenzza::tl::FsstContainsRegOnly;
using tenzza::tl::FsstDecompressTo;
using tenzza::tl::FsstEqualsFlat;
using tenzza::tl::FsstEqualsVolatileFlat;
using tenzza::tl::FsstHashBytes64;
using tenzza::tl::FsstHashBytes64WithLen;
using tenzza::tl::FsstMeasureLen;
using tenzza::tl::FsstMeasureUtf8Len;
using tenzza::tl::FsstPrefix64;
using tenzza::tl::FsstPrefix64At;
using tenzza::tl::HashBytes64;
using tenzza::tl::LoadBigEndianPrefix64;
using tenzza::tl::LoadBigEndianPrefix64At;
using tenzza::tl::MixPairHash1;
using tenzza::tl::MixPairHash2;
using tenzza::tl::MixU64To32;
using tenzza::tl::UnpackBitpackedU32;
using tenzza::tl::ValidityBitIsValid;
using tenzza::tl::VarcharNativeReadBackwards;
using tenzza::tl::VarcharNativeReadLocalDictEntry;
using tenzza::tl::VarcharNativeRowSpan;

#endif // TENZZA_TL_RUNTIME_HPP
