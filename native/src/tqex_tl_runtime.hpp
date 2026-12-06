// SPDX-License-Identifier: Apache-2.0
// Portable CUDA + AMD ROCm HIP device runtime shim for AOT-generated TileLang TCR kernels.
// Keeps native C++ builds completely free of runtime Python/TVM/TileLang dependencies.
#pragma once

#include "tqex_gpu_compat.hpp"
#include <cstdint>
#include <limits>

using uchar = unsigned char;
using ushort = unsigned short;
using uint = unsigned int;

namespace tqex_tl {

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

// Exact ClickBench REGEXP_REPLACE(s, '^https?://(?:www\.)?([^/]+)/.*$', '\1') span extractor.
// Returns (uint64_t(host_begin) << 32) | uint64_t(host_end).
__device__ __forceinline__ uint64_t ExtractHostSpan(const uchar *bytes, uint32_t begin, uint32_t end) {
    uint32_t host = begin;
    uint32_t host_end = end;
    if (end - begin >= 7u && bytes[begin] == 'h' && bytes[begin + 1] == 't' &&
        bytes[begin + 2] == 't' && bytes[begin + 3] == 'p') {
        uint32_t colon = begin + 4u;
        if (bytes[colon] == 's') {
            ++colon;
        }
        if (end - colon >= 3u && bytes[colon] == ':' &&
            bytes[colon + 1] == '/' && bytes[colon + 2] == '/') {
            const uint32_t first = colon + 3u;
            uint32_t slash = first;
            while (slash < end && bytes[slash] != '/') {
                ++slash;
            }
            if (slash > first && slash < end) {
                uint32_t path = slash + 1u;
                while (path < end && bytes[path] != '\n') {
                    ++path;
                }
                if (path == end) {
                    host = first;
                    host_end = slash;
                    if (slash - first > 4u && bytes[first] == 'w' &&
                        bytes[first + 1] == 'w' && bytes[first + 2] == 'w' &&
                        bytes[first + 3] == '.') {
                        host += 4u;
                    }
                }
            }
        }
    }
    return (static_cast<uint64_t>(host) << 32) | static_cast<uint64_t>(host_end);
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

// Horspool low-nibble-skip literal substring check (exact match to tqex_literal::Contains).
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

} // namespace tqex_tl

// TileLang generated code calls unqualified AtomicAdd / AtomicMin / AtomicMax
using tqex_tl::AtomicAdd;
using tqex_tl::AtomicAddAt32;
using tqex_tl::AtomicCAS;
using tqex_tl::AtomicCASAt;
using tqex_tl::AtomicCASAt32;
using tqex_tl::AtomicExch;
using tqex_tl::AtomicExchAt;
using tqex_tl::AtomicMax;
using tqex_tl::AtomicMin;
using tqex_tl::AtomicOr;
using tqex_tl::AtomicOrAt;
using tqex_tl::ContainsLiteralSpan;
using tqex_tl::CountUtf8Codepoints;
using tqex_tl::DictContains256;
using tqex_tl::ExtractHostSpan;
using tqex_tl::FsstContainsLiteral;
using tqex_tl::FsstDecompressTo;
using tqex_tl::FsstMeasureLen;
using tqex_tl::HashBytes64;
using tqex_tl::LoadBigEndianPrefix64;
using tqex_tl::MixPairHash1;
using tqex_tl::MixPairHash2;
using tqex_tl::MixU64To32;
