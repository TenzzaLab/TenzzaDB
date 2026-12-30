// SPDX-License-Identifier: Apache-2.0
// Unified 16-byte GPU German String view (Umbra/DuckDB inline-12B + 4B-prefix layout)
// for non-dictionary variable-length strings across Sort/Top-K and Hash Join.
// Portable across NVIDIA CUDA, AMD ROCm HIP (wave32/wave64), and host C++20/C++23.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#if defined(__CUDACC__) || defined(__HIPCC__)
#include "runtime/gpu_compat.hpp"
#include "storage/column_store_internal.hpp"
#define TENZZA_GSTR_HD __host__ __device__
#define TENZZA_GSTR_DEV __device__
#else
#define TENZZA_GSTR_HD
#define TENZZA_GSTR_DEV
#endif

namespace tenzza::string::german {

inline constexpr uint32_t kGermanStrInlineMax = 12u;
inline constexpr uint32_t kGermanStrPrefixBytes = 4u;
inline constexpr uint32_t kGermanStrNullLen = 0xFFFFFFFFu;

// Exact 16-byte alignas(16) layout for single 128-bit GPU load/store (LDG.E.128 / dwordx4):
//   bytes [0..3]  : uint32_t len (0..12 inline, >12 out-of-line, 0xFFFFFFFF = SQL NULL)
//   bytes [4..7]  : uint8_t prefix[4] (first 4 string bytes, zero-padded if len < 4)
//   bytes [8..15] : uint8_t inl_tail[8] (bytes 4..11 zero-padded if len <= 12) OR
//                   const uint8_t *ptr (direct pointer to byte 0 in backing arena if len > 12)
// Placing ptr at natural 8-byte offset 8 guarantees zero padding, zero unaligned access,
// and exact 16-byte size/alignment on all 64-bit CUDA, ROCm HIP, and host compilers.
struct alignas(16) TenzzaGermanStr16 {
    uint32_t len;
    uint8_t prefix[4];
    union {
        uint8_t inl_tail[8];
        const uint8_t *ptr;
    } u;
};

static_assert(sizeof(const uint8_t *) == 8u, "TenzzaGermanStr16 requires 64-bit pointers");
static_assert(sizeof(TenzzaGermanStr16) == 16u && alignof(TenzzaGermanStr16) == 16u,
              "TenzzaGermanStr16 must be 16B aligned");
static_assert(offsetof(TenzzaGermanStr16, len) == 0u, "len must sit at offset 0");
static_assert(offsetof(TenzzaGermanStr16, prefix) == 4u, "prefix must sit at offset 4");
static_assert(offsetof(TenzzaGermanStr16, u) == 8u, "union payload must sit at offset 8");
static_assert(std::is_trivially_copyable_v<TenzzaGermanStr16>,
              "TenzzaGermanStr16 must be trivially copyable");

struct alignas(16) GermanStrWords4 {
    uint32_t x;
    uint32_t y;
    uint32_t z;
    uint32_t w;
};
static_assert(sizeof(GermanStrWords4) == 16u, "GermanStrWords4 must be 16 bytes");

TENZZA_GSTR_HD inline GermanStrWords4 UnpackGermanStrWords(const TenzzaGermanStr16 &s) {
    GermanStrWords4 w{};
    memcpy(&w, &s, sizeof(w));
    return w;
}

TENZZA_GSTR_HD inline uint32_t GermanStrByteSwap32(uint32_t v) {
#if defined(TENZZA_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__)
    return __byte_perm(v, 0u, 0x0123u);
#elif defined(__HIP_DEVICE_COMPILE__) || defined(__GNUC__) || defined(__clang__)
    return __builtin_bswap32(v);
#else
    return ((v & 0x000000FFu) << 24u) | ((v & 0x0000FF00u) << 8u) |
           ((v & 0x00FF0000u) >> 8u) | ((v & 0xFF000000u) >> 24u);
#endif
}

TENZZA_GSTR_HD inline uint64_t GermanStrByteSwap64(uint64_t v) {
#if defined(TENZZA_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__)
    const uint32_t lo = __byte_perm(static_cast<uint32_t>(v), 0u, 0x0123u);
    const uint32_t hi = __byte_perm(static_cast<uint32_t>(v >> 32u), 0u, 0x0123u);
    return (static_cast<uint64_t>(lo) << 32u) | static_cast<uint64_t>(hi);
#elif defined(__HIP_DEVICE_COMPILE__) || defined(__GNUC__) || defined(__clang__)
    return __builtin_bswap64(v);
#else
    return ((v & 0x00000000000000FFULL) << 56u) | ((v & 0x000000000000FF00ULL) << 40u) |
           ((v & 0x0000000000FF0000ULL) << 24u) | ((v & 0x00000000FF000000ULL) << 8u) |
           ((v & 0x000000FF00000000ULL) >> 8u) | ((v & 0x0000FF0000000000ULL) >> 24u) |
           ((v & 0x00FF000000000000ULL) >> 40u) | ((v & 0xFF00000000000000ULL) >> 56u);
#endif
}

TENZZA_GSTR_HD inline uint64_t GermanStrSplitMix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27u)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31u);
}

TENZZA_GSTR_HD inline TenzzaGermanStr16 MakeGermanStrNull() {
    TenzzaGermanStr16 out{};
    out.len = kGermanStrNullLen;
    return out;
}

TENZZA_GSTR_HD inline bool GermanStrIsNull(const TenzzaGermanStr16 &s) {
    return s.len == kGermanStrNullLen;
}

TENZZA_GSTR_HD inline TenzzaGermanStr16 MakeGermanStr16(const uint8_t *bytes, uint32_t len) {
    TenzzaGermanStr16 out{};
    if (len == kGermanStrNullLen) {
        out.len = kGermanStrNullLen;
        return out;
    }
    if (len == 0u || bytes == nullptr) {
        return out;
    }
    out.len = len;
    if (len <= kGermanStrInlineMax) {
        const uint32_t p = (len < 4u) ? len : 4u;
        for (uint32_t i = 0u; i < p; ++i) {
            out.prefix[i] = bytes[i];
        }
        for (uint32_t i = 4u; i < len; ++i) {
            out.u.inl_tail[i - 4u] = bytes[i];
        }
    } else {
        out.prefix[0] = bytes[0];
        out.prefix[1] = bytes[1];
        out.prefix[2] = bytes[2];
        out.prefix[3] = bytes[3];
        out.u.ptr = bytes;
    }
    return out;
}

// Single 128-bit vectorized GPU load (LDG.E.128 on CUDA / global_load_dwordx4 on ROCm),
// unpacked via memcpy for strict-aliasing safety.
TENZZA_GSTR_HD inline TenzzaGermanStr16 LoadGermanStr16(const TenzzaGermanStr16 *arr,
                                                        uint64_t idx) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    const uint4 raw = reinterpret_cast<const uint4 *>(arr)[idx];
    TenzzaGermanStr16 out{};
    memcpy(&out, &raw, sizeof(out));
    return out;
#else
    return arr[idx];
#endif
}

// Single 128-bit vectorized GPU store (STG.E.128 on CUDA / global_store_dwordx4 on ROCm).
TENZZA_GSTR_HD inline void StoreGermanStr16(TenzzaGermanStr16 *arr, uint64_t idx,
                                            const TenzzaGermanStr16 &val) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    uint4 raw{};
    memcpy(&raw, &val, sizeof(raw));
    reinterpret_cast<uint4 *>(arr)[idx] = raw;
#else
    arr[idx] = val;
#endif
}

// Big-endian uint32_t of bytes [0..3] (zero-padded if len < 4) for 1-instruction
// ordering and prefix inequality rejection.
TENZZA_GSTR_HD inline uint32_t GermanStrPrefixBE32(const TenzzaGermanStr16 &s) {
    uint32_t le = 0u;
    memcpy(&le, s.prefix, 4u);
    return GermanStrByteSwap32(le);
}

// Exact byte equality for non-null TenzzaGermanStr16 values.
// Returns false if either operand is NULL (callers check GermanStrIsNull for NDF).
TENZZA_GSTR_HD inline bool GermanStrEqual(const TenzzaGermanStr16 &a,
                                          const TenzzaGermanStr16 &b) {
    if (a.len != b.len) return false;
    if (a.len == kGermanStrNullLen) return false;
    const GermanStrWords4 wa = UnpackGermanStrWords(a);
    const GermanStrWords4 wb = UnpackGermanStrWords(b);
    if (a.len <= kGermanStrInlineMax) {
        return (wa.y == wb.y) && (wa.z == wb.z) && (wa.w == wb.w);
    }
    if (wa.y != wb.y) return false;
    const uint8_t *pa = a.u.ptr;
    const uint8_t *pb = b.u.ptr;
    if (pa == pb) return true;
    if (pa == nullptr || pb == nullptr) return false;
    uint32_t i = 4u;
    const uint32_t len = a.len;
    for (; i + 8u <= len; i += 8u) {
        uint64_t va = 0ULL;
        uint64_t vb = 0ULL;
        memcpy(&va, pa + i, 8u);
        memcpy(&vb, pb + i, 8u);
        if (va != vb) return false;
    }
    for (; i < len; ++i) {
        if (pa[i] != pb[i]) return false;
    }
    return true;
}

// Compare a non-null TenzzaGermanStr16 against a raw uncompressed byte span (ptr, len).
// Rejects on len or prefix4 in registers before ever chasing a.u.ptr.
TENZZA_GSTR_HD inline bool GermanStrEqualsSpan(const TenzzaGermanStr16 &a,
                                               const uint8_t *ptr, uint32_t len) {
    if (a.len != len || a.len == kGermanStrNullLen) return false;
    if (len == 0u) return true;
    if (ptr == nullptr) return false;
    if (len <= kGermanStrInlineMax) {
        const uint32_t p = (len < 4u) ? len : 4u;
        for (uint32_t i = 0u; i < p; ++i) {
            if (a.prefix[i] != ptr[i]) return false;
        }
        for (uint32_t i = 4u; i < len; ++i) {
            if (a.u.inl_tail[i - 4u] != ptr[i]) return false;
        }
        return true;
    }
    uint32_t ap = 0u;
    uint32_t bp = 0u;
    memcpy(&ap, a.prefix, 4u);
    memcpy(&bp, ptr, 4u);
    if (ap != bp) return false;
    const uint8_t *pa = a.u.ptr;
    if (pa == ptr) return true;
    if (pa == nullptr) return false;
    uint32_t i = 4u;
    for (; i + 8u <= len; i += 8u) {
        uint64_t va = 0ULL;
        uint64_t vb = 0ULL;
        memcpy(&va, pa + i, 8u);
        memcpy(&vb, ptr + i, 8u);
        if (va != vb) return false;
    }
    for (; i < len; ++i) {
        if (pa[i] != ptr[i]) return false;
    }
    return true;
}

// Unsigned-byte lexicographic comparison (<0, 0, >0) matching DuckDB binary collation
// (including empty strings and embedded NUL bytes). Callers handle SQL NULL ordering.
TENZZA_GSTR_HD inline int GermanStrCompare(const TenzzaGermanStr16 &a,
                                           const TenzzaGermanStr16 &b) {
    if (a.len == kGermanStrNullLen || b.len == kGermanStrNullLen) {
        if (a.len == b.len) return 0;
        return (a.len == kGermanStrNullLen) ? -1 : 1;
    }
    const uint32_t pa_be = GermanStrPrefixBE32(a);
    const uint32_t pb_be = GermanStrPrefixBE32(b);
    if (pa_be != pb_be) {
        return (pa_be < pb_be) ? -1 : 1;
    }
    const uint32_t la = a.len;
    const uint32_t lb = b.len;
    if (la <= kGermanStrInlineMax && lb <= kGermanStrInlineMax) {
        uint64_t ta = 0ULL;
        uint64_t tb = 0ULL;
        memcpy(&ta, a.u.inl_tail, 8u);
        memcpy(&tb, b.u.inl_tail, 8u);
        if (ta != tb) {
            const uint64_t ta_be = GermanStrByteSwap64(ta);
            const uint64_t tb_be = GermanStrByteSwap64(tb);
            return (ta_be < tb_be) ? -1 : 1;
        }
        return (la < lb) ? -1 : ((la > lb) ? 1 : 0);
    }
    // At least one string has len > 12 and bytes [0..3] (zero-padded) matched.
    if (la <= 4u) return -1; // lb > 12 and a[0..la-1] == b[0..la-1], so a is strict prefix of b
    if (lb <= 4u) return 1;  // la > 12 and b[0..lb-1] == a[0..lb-1], so b is strict prefix of a
    if (la <= kGermanStrInlineMax) {
        const uint8_t *pb = b.u.ptr;
        if (pb != nullptr) {
            uint64_t ta = 0ULL;
            uint64_t tb = 0ULL;
            memcpy(&ta, a.u.inl_tail, 8u);
            memcpy(&tb, pb + 4u, 8u); // safe: lb > 12 guarantees >= 9 bytes at pb + 4
            const uint64_t mask = (~0ULL) << ((kGermanStrInlineMax - la) * 8u);
            const uint64_t ta_be = GermanStrByteSwap64(ta) & mask;
            const uint64_t tb_be = GermanStrByteSwap64(tb) & mask;
            if (ta_be != tb_be) return (ta_be < tb_be) ? -1 : 1;
        }
        return -1; // la <= 12 < lb and bytes [0..la-1] matched
    }
    if (lb <= kGermanStrInlineMax) {
        const uint8_t *pa = a.u.ptr;
        if (pa != nullptr) {
            uint64_t ta = 0ULL;
            uint64_t tb = 0ULL;
            memcpy(&ta, pa + 4u, 8u); // safe: la > 12 guarantees >= 9 bytes at pa + 4
            memcpy(&tb, b.u.inl_tail, 8u);
            const uint64_t mask = (~0ULL) << ((kGermanStrInlineMax - lb) * 8u);
            const uint64_t ta_be = GermanStrByteSwap64(ta) & mask;
            const uint64_t tb_be = GermanStrByteSwap64(tb) & mask;
            if (ta_be != tb_be) return (ta_be < tb_be) ? -1 : 1;
        }
        return 1; // lb <= 12 < la and bytes [0..lb-1] matched
    }
    // Both la > 12 and lb > 12.
    const uint8_t *pa = a.u.ptr;
    const uint8_t *pb = b.u.ptr;
    if (pa == pb) {
        return (la < lb) ? -1 : ((la > lb) ? 1 : 0);
    }
    if (pa == nullptr || pb == nullptr) {
        return (pa == nullptr) ? -1 : 1;
    }
    const uint32_t min_len = (la < lb) ? la : lb;
    uint32_t i = 4u;
    for (; i + 8u <= min_len; i += 8u) {
        uint64_t va = 0ULL;
        uint64_t vb = 0ULL;
        memcpy(&va, pa + i, 8u);
        memcpy(&vb, pb + i, 8u);
        if (va != vb) {
            const uint64_t ba = GermanStrByteSwap64(va);
            const uint64_t bb = GermanStrByteSwap64(vb);
            return (ba < bb) ? -1 : 1;
        }
    }
    if (i + 4u <= min_len) {
        uint32_t va4 = 0u;
        uint32_t vb4 = 0u;
        memcpy(&va4, pa + i, 4u);
        memcpy(&vb4, pb + i, 4u);
        if (va4 != vb4) {
            const uint32_t ba4 = GermanStrByteSwap32(va4);
            const uint32_t bb4 = GermanStrByteSwap32(vb4);
            return (ba4 < bb4) ? -1 : 1;
        }
        i += 4u;
    }
    for (; i < min_len; ++i) {
        if (pa[i] != pb[i]) return (pa[i] < pb[i]) ? -1 : 1;
    }
    return (la < lb) ? -1 : ((la > lb) ? 1 : 0);
}

// Canonical 64-bit FNV-1a + SplitMix64 hash, bit-identical to join_key_codec's
// HashAndPrefixStringSpan. Computes purely from inline register words for len <= 12.
TENZZA_GSTR_HD inline uint64_t GermanStrHash64(const TenzzaGermanStr16 &s) {
    if (s.len == kGermanStrNullLen) {
        return GermanStrSplitMix64(0xCBF29CE484222325ULL);
    }
    uint64_t h = 0xCBF29CE484222325ULL;
    const GermanStrWords4 w = UnpackGermanStrWords(s);
    const uint32_t len = s.len;
    if (len <= kGermanStrInlineMax) {
        uint32_t w0 = w.y;
        const uint32_t n0 = (len < 4u) ? len : 4u;
        for (uint32_t i = 0u; i < n0; ++i) {
            h ^= static_cast<uint64_t>(w0 & 0xFFu);
            h *= 0x100000001B3ULL;
            w0 >>= 8u;
        }
        if (len > 4u) {
            uint32_t w1 = w.z;
            const uint32_t n1 = (len < 8u) ? (len - 4u) : 4u;
            for (uint32_t i = 0u; i < n1; ++i) {
                h ^= static_cast<uint64_t>(w1 & 0xFFu);
                h *= 0x100000001B3ULL;
                w1 >>= 8u;
            }
        }
        if (len > 8u) {
            uint32_t w2 = w.w;
            const uint32_t n2 = len - 8u;
            for (uint32_t i = 0u; i < n2; ++i) {
                h ^= static_cast<uint64_t>(w2 & 0xFFu);
                h *= 0x100000001B3ULL;
                w2 >>= 8u;
            }
        }
    } else if (s.u.ptr != nullptr) {
        uint32_t w0 = w.y;
        for (uint32_t i = 0u; i < 4u; ++i) {
            h ^= static_cast<uint64_t>(w0 & 0xFFu);
            h *= 0x100000001B3ULL;
            w0 >>= 8u;
        }
        const uint8_t *p = s.u.ptr;
        uint32_t i = 4u;
        for (; i + 8u <= len; i += 8u) {
            uint64_t chunk = 0ULL;
            memcpy(&chunk, p + i, 8u);
            for (uint32_t k = 0u; k < 8u; ++k) {
                h ^= (chunk & 0xFFULL);
                h *= 0x100000001B3ULL;
                chunk >>= 8u;
            }
        }
        for (; i < len; ++i) {
            h ^= static_cast<uint64_t>(p[i]);
            h *= 0x100000001B3ULL;
        }
    }
    return GermanStrSplitMix64(h ^ (static_cast<uint64_t>(len) << 32u));
}

// Register-only prefix check for LIKE 'abc%' predicates (zero global deref for <= 12B).
TENZZA_GSTR_HD inline bool GermanStrStartsWith(const TenzzaGermanStr16 &s, uint32_t pat_len,
                                               uint32_t pat_prefix_be,
                                               const uint8_t *pat_bytes) {
    if (s.len == kGermanStrNullLen) return false;
    if (pat_len == 0u) return true;
    if (s.len < pat_len) return false;
    const uint32_t s_be = GermanStrPrefixBE32(s);
    if (pat_len < 4u) {
        const uint32_t mask = ~0u << ((4u - pat_len) * 8u);
        return (s_be & mask) == (pat_prefix_be & mask);
    }
    if (s_be != pat_prefix_be) return false;
    if (pat_len == 4u) return true;
    if (pat_bytes == nullptr) return false;
    if (s.len <= kGermanStrInlineMax) {
        for (uint32_t i = 4u; i < pat_len; ++i) {
            if (s.u.inl_tail[i - 4u] != pat_bytes[i]) return false;
        }
        return true;
    }
    const uint8_t *p = s.u.ptr;
    if (p == nullptr) return false;
    for (uint32_t i = 4u; i < pat_len; ++i) {
        if (p[i] != pat_bytes[i]) return false;
    }
    return true;
}

// Base-257 7-byte order-preserving key of bytes [0..6] directly from TenzzaGermanStr16
// (0 global derefs for len <= 12; only reads ptr[4..6] for len > 12).
TENZZA_GSTR_HD inline uint64_t GermanStrEncodeRadix257Prefix7(const TenzzaGermanStr16 &s) {
    constexpr uint64_t kBase = 257ULL;
    if (s.len == 0u || s.len == kGermanStrNullLen) return 0ULL;
    const uint32_t len = s.len;
    uint64_t key = 0ULL;
    if (len <= kGermanStrInlineMax) {
        for (uint32_t i = 0u; i < 4u; ++i) {
            key = key * kBase + ((i < len) ? (static_cast<uint64_t>(s.prefix[i]) + 1ULL) : 0ULL);
        }
        for (uint32_t i = 4u; i < 7u; ++i) {
            key = key * kBase +
                  ((i < len) ? (static_cast<uint64_t>(s.u.inl_tail[i - 4u]) + 1ULL) : 0ULL);
        }
        return key;
    }
    for (uint32_t i = 0u; i < 4u; ++i) {
        key = key * kBase + (static_cast<uint64_t>(s.prefix[i]) + 1ULL);
    }
    const uint8_t *p = s.u.ptr;
    for (uint32_t i = 4u; i < 7u; ++i) {
        key = key * kBase + ((p != nullptr) ? (static_cast<uint64_t>(p[i]) + 1ULL) : 0ULL);
    }
    return key;
}

// Base-257 5-byte order-preserving key of bytes [7..11] directly from TenzzaGermanStr16
// (0 global derefs for len <= 12; fits in 41 bits < kValMask62).
TENZZA_GSTR_HD inline uint64_t GermanStrEncodeRadix257Suffix5(const TenzzaGermanStr16 &s) {
    constexpr uint64_t kBase = 257ULL;
    if (s.len <= 7u || s.len == kGermanStrNullLen) return 0ULL;
    const uint32_t len = s.len;
    uint64_t key = 0ULL;
    if (len <= kGermanStrInlineMax) {
        for (uint32_t i = 7u; i < 12u; ++i) {
            key = key * kBase +
                  ((i < len) ? (static_cast<uint64_t>(s.u.inl_tail[i - 4u]) + 1ULL) : 0ULL);
        }
        return key;
    }
    const uint8_t *p = s.u.ptr;
    for (uint32_t i = 7u; i < 12u; ++i) {
        key = key * kBase + ((p != nullptr) ? (static_cast<uint64_t>(p[i]) + 1ULL) : 0ULL);
    }
    return key;
}

// Fast 12-byte prefix equality check for post-12B-radix sort run boundary detection.
TENZZA_GSTR_HD inline bool GermanStrEqualPrefix12(const TenzzaGermanStr16 &a,
                                                  const TenzzaGermanStr16 &b) {
    if (a.len < kGermanStrInlineMax || b.len < kGermanStrInlineMax ||
        a.len == kGermanStrNullLen || b.len == kGermanStrNullLen) {
        return false;
    }
    const GermanStrWords4 wa = UnpackGermanStrWords(a);
    const GermanStrWords4 wb = UnpackGermanStrWords(b);
    if (wa.y != wb.y) return false;
    uint64_t ta = 0ULL;
    uint64_t tb = 0ULL;
    if (a.len == kGermanStrInlineMax) {
        memcpy(&ta, a.u.inl_tail, 8u);
    } else if (a.u.ptr != nullptr) {
        memcpy(&ta, a.u.ptr + 4u, 8u);
    }
    if (b.len == kGermanStrInlineMax) {
        memcpy(&tb, b.u.inl_tail, 8u);
    } else if (b.u.ptr != nullptr) {
        memcpy(&tb, b.u.ptr + 4u, 8u);
    }
    return ta == tb;
}

#if defined(__CUDACC__) || defined(__HIPCC__)

// Unified GPU source descriptor for single-pass coalesced TenzzaGermanStr16 view building:
//   source_kind == 0 : FLAT (d_chars + d_offsets + optional d_lengths + optional d_valid_bits)
//   source_kind == 1 : FlexStrColDev (VARCHAR_DICT or VARCHAR_NATIVE_REF uncompressed/local-dict)
struct GermanStrBuildInputDev {
    int32_t source_kind = 0;
    uint8_t has_nulls = 0u;
    uint8_t _pad[3] = {0u, 0u, 0u};
    const uint8_t *d_chars = nullptr;
    const uint32_t *d_offsets = nullptr;
    const uint32_t *d_lengths = nullptr;
    const uint64_t *d_valid_bits = nullptr;
    const uint32_t *d_compact_to_row = nullptr;
    tenzza::storage::internal::FlexStrColDev flex{};
};

// Build TenzzaGermanStr16[num_rows] in 1 coalesced pass from FLAT, VARCHAR_DICT, or
// VARCHAR_NATIVE_REF (uncompressed/local-dict). Cleanly sets out_supported=false if any
// VNative segment uses FSST (requiring decode buffer) so callers fall back safely.
hipError_t BuildGermanStringView(const GermanStrBuildInputDev &src, uint64_t num_rows,
                                 TenzzaGermanStr16 *d_out, bool &out_supported,
                                 hipStream_t stream = nullptr,
                                 uint32_t *d_scratch_flag_or_null = nullptr);

hipError_t BuildGermanStringViewFromFlex(const tenzza::storage::internal::FlexStrColDev &flex,
                                         uint64_t num_rows, TenzzaGermanStr16 *d_out,
                                         bool &out_supported, hipStream_t stream = nullptr,
                                         const uint32_t *d_compact_to_row = nullptr,
                                         uint32_t *d_scratch_flag_or_null = nullptr);

hipError_t BuildGermanStringViewFromFlat(const uint8_t *d_chars, const uint32_t *d_offsets,
                                         const uint32_t *d_lengths, const uint64_t *d_valid_bits,
                                         uint8_t has_nulls, uint64_t num_rows,
                                         TenzzaGermanStr16 *d_out, hipStream_t stream = nullptr,
                                         const uint32_t *d_compact_to_row = nullptr);

#endif

} // namespace tenzza::string::german
