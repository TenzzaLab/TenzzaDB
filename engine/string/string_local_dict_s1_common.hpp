// SPDX-License-Identifier: Apache-2.0
// Shared constants, SMEM structures, and portable hashing/atomic/min-max device
// helpers for S1 LocalDict zero-copy slice grouped aggregation.
#pragma once

#include "string/string_compressed_common.hpp"

namespace tenzza::string::s1 {

constexpr uint64_t kEmptySliceDesc = 0xFFFFFFFFFFFFFFFFULL;
constexpr uint64_t kEmptyStringDesc = 0ULL;
constexpr uint64_t kSliceOffMask = (1ULL << 40u) - 1ULL;
constexpr uint32_t kMaxSliceLen = 0xFFFFFEu;

__device__ __forceinline__ uint32_t ReadOnlyLoadU32(const uint32_t *ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
    return __ldg(ptr);
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint32_t VolatileLoadU32(const uint32_t *ptr) {
    return *reinterpret_cast<const volatile uint32_t *>(ptr);
}

__device__ __forceinline__ uint64_t ReadOnlyLoadU64(const uint64_t *ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
    return __ldg(ptr);
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint64_t AtomicLoadU64(const uint64_t *ptr) {
    return __hip_atomic_load(ptr, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
}

__device__ __forceinline__ uint64_t AtomicAddU64(uint64_t *addr, uint64_t val) {
    return static_cast<uint64_t>(atomicAdd(reinterpret_cast<unsigned long long *>(addr),
                                           static_cast<unsigned long long>(val)));
}

__device__ __forceinline__ uint64_t AtomicCasU64(uint64_t *addr, uint64_t expected,
                                                 uint64_t desired) {
    return static_cast<uint64_t>(atomicCAS(reinterpret_cast<unsigned long long *>(addr),
                                           static_cast<unsigned long long>(expected),
                                           static_cast<unsigned long long>(desired)));
}

__device__ __forceinline__ void AtomicMinU64(uint64_t *addr, uint64_t val) {
    auto *uaddr = reinterpret_cast<unsigned long long *>(addr);
    if (val >= static_cast<uint64_t>(*reinterpret_cast<const volatile unsigned long long *>(uaddr))) {
        return;
    }
#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350) || defined(__HIP_DEVICE_COMPILE__)
    atomicMin(uaddr, static_cast<unsigned long long>(val));
#else
    unsigned long long old = *uaddr;
    while (val < static_cast<uint64_t>(old)) {
        const unsigned long long prev =
            atomicCAS(uaddr, old, static_cast<unsigned long long>(val));
        if (prev == old) break;
        old = prev;
    }
#endif
}

__device__ __forceinline__ void AtomicMaxU64(uint64_t *addr, uint64_t val) {
    auto *uaddr = reinterpret_cast<unsigned long long *>(addr);
    if (val <= static_cast<uint64_t>(*reinterpret_cast<const volatile unsigned long long *>(uaddr))) {
        return;
    }
#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350) || defined(__HIP_DEVICE_COMPILE__)
    atomicMax(uaddr, static_cast<unsigned long long>(val));
#else
    unsigned long long old = *uaddr;
    while (val > static_cast<uint64_t>(old)) {
        const unsigned long long prev =
            atomicCAS(uaddr, old, static_cast<unsigned long long>(val));
        if (prev == old) break;
        old = prev;
    }
#endif
}

__device__ __forceinline__ uint64_t PackSliceDesc(uint64_t abs_off, uint32_t len) {
    if (len == 0u) return kEmptyStringDesc;
    return (static_cast<uint64_t>(len) << 40u) | (abs_off & kSliceOffMask);
}

__device__ __forceinline__ uint64_t UnpackSliceOff(uint64_t desc) {
    return desc & kSliceOffMask;
}

__device__ __forceinline__ uint32_t UnpackSliceLen(uint64_t desc) {
    return static_cast<uint32_t>(desc >> 40u);
}

__device__ __forceinline__ uint64_t Bswap64Dev(uint64_t x) {
    x = ((x & 0x00FF00FF00FF00FFULL) << 8u) | ((x >> 8u) & 0x00FF00FF00FF00FFULL);
    x = ((x & 0x0000FFFF0000FFFFULL) << 16u) | ((x >> 16u) & 0x0000FFFF0000FFFFULL);
    return (x << 32u) | (x >> 32u);
}

__device__ __forceinline__ uint64_t ReadBe64Prefix(const uint8_t *p, uint32_t len) {
    if (len >= 8u) return Bswap64Dev(LoadU64Unaligned(p));
    uint64_t v = 0ULL;
    for (uint32_t i = 0u; i < len; ++i) {
        v |= static_cast<uint64_t>(p[i]) << (56u - (i << 3u));
    }
    return v;
}

__device__ __forceinline__ bool BytesEqFast8(const uint8_t *a, const uint8_t *b, uint32_t len) {
    if (len == 0u) return true;
    if (a[0] != b[0]) return false;
    uint32_t k = 0u;
    for (; k + 8u <= len; k += 8u) {
        if (LoadU64Unaligned(a + k) != LoadU64Unaligned(b + k)) return false;
    }
    if (k + 4u <= len) {
        if (LoadU32Unaligned(a + k) != LoadU32Unaligned(b + k)) return false;
        k += 4u;
    }
    for (; k < len; ++k) {
        if (a[k] != b[k]) return false;
    }
    return true;
}

__device__ __forceinline__ int CompareBytesFast(const uint8_t *a, uint32_t la,
                                                const uint8_t *b, uint32_t lb) {
    const uint32_t common = (la < lb) ? la : lb;
    uint32_t i = 0u;
    for (; i + 8u <= common; i += 8u) {
        const uint64_t wa = LoadU64Unaligned(a + i);
        const uint64_t wb = LoadU64Unaligned(b + i);
        if (wa != wb) {
            const uint64_t ba = Bswap64Dev(wa);
            const uint64_t bb = Bswap64Dev(wb);
            return (ba < bb) ? -1 : 1;
        }
    }
    for (; i < common; ++i) {
        if (a[i] != b[i]) return (a[i] < b[i]) ? -1 : 1;
    }
    return (la < lb) ? -1 : ((la > lb) ? 1 : 0);
}

__device__ __forceinline__ uint64_t Mix64Dev(uint64_t x) {
    x ^= x >> 30u;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27u;
    x *= 0x94D049BB133111EBULL;
    x ^= x >> 31u;
    return x;
}

__device__ __forceinline__ uint64_t HashBytes64(const uint8_t *p, uint32_t len) {
    uint64_t h = 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(len) * 0xBF58476D1CE4E5B9ULL);
    uint32_t i = 0u;
    for (; i + 8u <= len; i += 8u) {
        const uint64_t w = LoadU64Unaligned(p + i);
        h ^= w * 0x9E3779B97F4A7C15ULL;
        h = (h << 31u) | (h >> 33u);
        h *= 0x94D049BB133111EBULL;
    }
    if (i < len) {
        uint64_t tail = 0ULL;
        const uint32_t rem = len - i;
        if (rem >= 4u) {
            tail = static_cast<uint64_t>(LoadU32Unaligned(p + i));
            i += 4u;
            uint32_t sh = 32u;
            while (i < len) {
                tail |= static_cast<uint64_t>(p[i++]) << sh;
                sh += 8u;
            }
        } else {
            uint32_t sh = 0u;
            while (i < len) {
                tail |= static_cast<uint64_t>(p[i++]) << sh;
                sh += 8u;
            }
        }
        h ^= tail * 0x9E3779B97F4A7C15ULL;
        h = (h << 27u) | (h >> 37u);
        h *= 0xBF58476D1CE4E5B9ULL;
    }
    return Mix64Dev(h);
}

// Branchless 32-bit funnel-shift SMEM slice hash, 100% bit-exact with HashBytes64
// (requires s_bytes alignas(16) with >= 16 B padding past off + len).
__device__ __forceinline__ uint64_t HashSmemBytes64Exact(const uint8_t *s_bytes, uint32_t off,
                                                         uint32_t len) {
    uint64_t h = 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(len) * 0xBF58476D1CE4E5B9ULL);
    if (len == 0u) return Mix64Dev(h);
    const uint32_t *s32 = reinterpret_cast<const uint32_t *>(s_bytes);
    uint32_t widx = off >> 2u;
    const uint32_t sh = (off & 3u) << 3u;
    uint32_t n64 = len >> 3u;
    if (n64 > 0u) {
        uint32_t cur = s32[widx];
#pragma unroll 1
        while (n64-- > 0u) {
            const uint32_t mid = s32[widx + 1u];
            const uint32_t nxt = s32[widx + 2u];
            widx += 2u;
            const uint32_t lo32 = FunnelShiftR32(cur, mid, sh);
            const uint32_t hi32 = FunnelShiftR32(mid, nxt, sh);
            cur = nxt;
            const uint64_t w = static_cast<uint64_t>(lo32) | (static_cast<uint64_t>(hi32) << 32u);
            h ^= w * 0x9E3779B97F4A7C15ULL;
            h = (h << 31u) | (h >> 33u);
            h *= 0x94D049BB133111EBULL;
        }
    }
    const uint32_t rem = len & 7u;
    if (rem > 0u) {
        uint64_t tail = 0ULL;
        uint32_t pos = len & ~7u;
        uint32_t tsh = 0u;
        if (rem >= 4u) {
            tail = static_cast<uint64_t>(FunnelShiftR32(s32[widx], s32[widx + 1u], sh));
            pos += 4u;
            tsh = 32u;
        }
#pragma unroll 1
        while (pos < len) {
            tail |= static_cast<uint64_t>(s_bytes[off + pos]) << tsh;
            ++pos;
            tsh += 8u;
        }
        h ^= tail * 0x9E3779B97F4A7C15ULL;
        h = (h << 27u) | (h >> 37u);
        h *= 0xBF58476D1CE4E5B9ULL;
    }
    return Mix64Dev(h);
}

__device__ __forceinline__ void ReadKeyPrefix16(const uint8_t *p, uint32_t len,
                                                uint64_t &k0, uint64_t &k1) {
    k0 = 0ULL;
    k1 = 0ULL;
    if (len >= 8u) {
        k0 = LoadU64Unaligned(p);
        if (len >= 16u) {
            k1 = LoadU64Unaligned(p + 8u);
        } else {
            uint32_t i = 8u, sh = 0u;
            if (len >= 12u) {
                k1 = static_cast<uint64_t>(LoadU32Unaligned(p + 8u));
                i = 12u;
                sh = 32u;
            }
            while (i < len) {
                k1 |= static_cast<uint64_t>(p[i++]) << sh;
                sh += 8u;
            }
        }
    } else {
        uint32_t i = 0u, sh = 0u;
        if (len >= 4u) {
            k0 = static_cast<uint64_t>(LoadU32Unaligned(p));
            i = 4u;
            sh = 32u;
        }
        while (i < len) {
            k0 |= static_cast<uint64_t>(p[i++]) << sh;
            sh += 8u;
        }
    }
}

__device__ __forceinline__ int ComparePrefixedBytes(uint64_t cand_pref0, uint64_t cand_pref1,
                                                    const uint8_t *cand_ptr, uint32_t cand_len,
                                                    const uint8_t *cur_ptr, uint32_t cur_len) {
    const uint64_t cur_p0 = ReadBe64Prefix(cur_ptr, cur_len);
    if (cand_pref0 != cur_p0) return (cand_pref0 < cur_p0) ? -1 : 1;
    const uint64_t cur_p1 = (cur_len > 8u) ? ReadBe64Prefix(cur_ptr + 8u, cur_len - 8u) : 0ULL;
    if (cand_pref1 != cur_p1) return (cand_pref1 < cur_p1) ? -1 : 1;
    const int cmp = CompareBytesFast(
        (cand_len > 16u) ? (cand_ptr + 16u) : nullptr, (cand_len > 16u) ? (cand_len - 16u) : 0u,
        (cur_len > 16u) ? (cur_ptr + 16u) : nullptr, (cur_len > 16u) ? (cur_len - 16u) : 0u);
    if (cmp != 0) return cmp;
    return (cand_len < cur_len) ? -1 : ((cand_len > cur_len) ? 1 : 0);
}

template <bool IsMin>
__device__ __forceinline__ void AtomicMinMaxSlice(uint64_t *__restrict__ best_desc_ptr,
                                                  uint64_t *__restrict__ best_pref_ptr,
                                                  uint64_t cand_desc, uint64_t cand_pref0,
                                                  uint64_t cand_pref1,
                                                  const uint8_t *__restrict__ d_bytes,
                                                  const uint8_t *cand_ptr, uint32_t cand_len) {
    const uint64_t pref0 = ReadOnlyLoadU64(best_pref_ptr);
    if (IsMin ? (cand_pref0 > pref0) : (cand_pref0 < pref0)) return;
    uint64_t cur = AtomicLoadU64(best_desc_ptr);
    for (;;) {
        if (cur != kEmptySliceDesc) {
            if (cur == cand_desc) break;
            const uint64_t cur_pref =
                *reinterpret_cast<const volatile uint64_t *>(best_pref_ptr);
            if (IsMin ? (cand_pref0 > cur_pref) : (cand_pref0 < cur_pref)) return;
            const uint32_t cur_len = UnpackSliceLen(cur);
            const uint8_t *cur_ptr = (cur_len > 0u) ? (d_bytes + UnpackSliceOff(cur)) : nullptr;
            const int cmp =
                ComparePrefixedBytes(cand_pref0, cand_pref1, cand_ptr, cand_len, cur_ptr, cur_len);
            if (IsMin ? (cmp >= 0) : (cmp <= 0)) break;
        }
        const uint64_t prev = AtomicCasU64(best_desc_ptr, cur, cand_desc);
        if (prev == cur) {
            if (IsMin) AtomicMinU64(best_pref_ptr, cand_pref0);
            else AtomicMaxU64(best_pref_ptr, cand_pref0);
            break;
        }
        cur = prev;
    }
}

template <bool IsMin>
__device__ __forceinline__ bool AtomicMinMaxSliceSmem(uint64_t *s_best_desc, uint64_t cand_desc,
                                                      uint64_t cand_pref0, uint64_t cand_pref1,
                                                      const uint8_t *__restrict__ d_bytes,
                                                      const uint8_t *cand_ptr, uint32_t cand_len) {
    uint64_t cur = *reinterpret_cast<const volatile uint64_t *>(s_best_desc);
    for (;;) {
        if (cur != kEmptySliceDesc) {
            if (cur == cand_desc) return false;
            const uint32_t cur_len = UnpackSliceLen(cur);
            const uint8_t *cur_ptr = (cur_len > 0u) ? (d_bytes + UnpackSliceOff(cur)) : nullptr;
            const int cmp =
                ComparePrefixedBytes(cand_pref0, cand_pref1, cand_ptr, cand_len, cur_ptr, cur_len);
            if (IsMin ? (cmp >= 0) : (cmp <= 0)) return false;
        }
        const uint64_t prev = AtomicCasU64(s_best_desc, cur, cand_desc);
        if (prev == cur) return true;
        cur = prev;
    }
}

struct CompactMetaDev {
    unsigned long long num_groups;
    unsigned long long total_key_bytes;
    unsigned long long total_min_bytes;
    unsigned long long total_max_bytes;
    uint32_t has_null_group;
    uint32_t _pad;
};

constexpr uint32_t kAggSmemTileBytes = 8192u;
constexpr uint32_t kAggSmemCombSlots = 64u;
constexpr uint32_t kAggSmemCombMask = kAggSmemCombSlots - 1u;
constexpr uint32_t kAggSmemEmptySlot = 0xFFFFFFFFu;

constexpr uint64_t kCmsMinGroupCount = 4ULL;
constexpr uint64_t kCmsMinActiveEntries = 262144ULL;
constexpr uint64_t kCmsCacheMaxEntries = 67108864ULL;
constexpr uint32_t kCmsMaxThresh = 4096u;
constexpr uint32_t kCmsCompactHtCap = 262144u;
constexpr uint32_t kCmsSmemTileBytes = 22528u;
constexpr uint32_t kCmsSmemSlots = 128u;
constexpr uint32_t kCmsSmemMask = kCmsSmemSlots - 1u;
constexpr uint32_t kCmsEmpty32 = 0xFFFFFFFFu;
constexpr uint32_t kCmsSpanMaxRelOff = 0xFFFEu;
constexpr uint32_t kCmsSpanMaxLen = 0xFFFFu;
constexpr uint32_t kCmsSpanUnsupported = 0xFFFFFFFCu;
constexpr uint32_t kCmsSpanNull = 0xFFFFFFFDu;
constexpr uint32_t kCmsSpanSkip = 0xFFFFFFFEu;
constexpr uint32_t kCmsSpanRecompute = 0xFFFFFFFFu;

struct AggSmemEmpty { uint32_t _unused; };
template <uint32_t Slots>
struct AggSmemSumT { uint64_t sum[Slots]; };
using AggSmemSum = AggSmemSumT<kAggSmemCombSlots>;
struct AggSmemMinMax {
    uint64_t src[kAggSmemCombSlots];
    uint64_t pref0[kAggSmemCombSlots];
    uint64_t pref1[kAggSmemCombSlots];
    uint8_t dirty[kAggSmemCombSlots];
};

// ---------------------------------------------------------------------------
// Cross-TU CMS Pass-1 & Cached Pass-2 Launchers (string_local_dict_s1_cms.hip)
// ---------------------------------------------------------------------------

int32_t LaunchLocalDictSliceCmsPass1Async(
    bool use_cms_cache, uint32_t cms_grid, const NativeS1View &nv, const SegTile *d_agg_tiles,
    uint32_t num_tiles, int32_t xform_op_kind, const SliceParamsDev &sp_desc,
    uint8_t filter_neq_empty, const uint8_t *d_epred, uint32_t cms_buckets, uint32_t cms_mask,
    uint32_t cms_thresh, uint32_t *d_cms, uint64_t *d_entry_h64, uint32_t *d_entry_span,
    hipStream_t stream);

void LaunchLocalDictSliceAggFromCmsCacheAsync(
    int sum_len_mode, bool want_min, bool want_max, uint32_t cms_grid, const NativeS1View &nv,
    const SegTile *d_agg_tiles, uint32_t num_tiles, int32_t xform_op_kind,
    const SliceParamsDev &sp_desc, uint8_t filter_neq_empty, const uint8_t *d_epred,
    uint64_t extra_all_null_rows, uint32_t ht_cap, uint64_t *d_ht_slice, uint64_t *d_ht_counts,
    uint64_t *d_ht_sum_len, uint64_t *d_ht_min_src, uint64_t *d_ht_min_pref,
    uint64_t *d_ht_max_src, uint64_t *d_ht_max_pref, uint32_t *d_overflow,
    const uint32_t *d_cms, uint32_t cms_mask, uint32_t cms_thresh, const uint64_t *d_entry_h64,
    const uint32_t *d_entry_span, hipStream_t stream);

// ---------------------------------------------------------------------------
// DICT_FSST S1 Slice Group-Agg Helpers & Kernels (FSST-Dict Slice Fast Path)
// ---------------------------------------------------------------------------
// Key slice descriptor: bits [0..27] = eid (< 2^28), [28..45] = rel_off (< 2^18),
// [46..63] = key_len (< 2^18). Empty string "" encodes as 0ULL; empty slot is ~0ULL.
// Min/Max source descriptor: bits [0..31] = eid, [32..63] = decoded byte length.

constexpr uint32_t kDfPass1FastBytes = 52u;     // 256 * 52 = 13,312B SMEM, gcd(13,32)=1
constexpr uint32_t kDfAggTailStride = 36u;      // 32B key tail + 4B pad, gcd(9,32)=1
constexpr uint32_t kDfAggFastMaxKeyLen = 48u;   // 16B in (k0,k1) regs + 32B in SMEM tail
constexpr uint32_t kDfAggSmemCombSlots = 128u;
constexpr uint32_t kDfAggSmemCombMask = kDfAggSmemCombSlots - 1u;
constexpr uint32_t kDfColdSmemDecBytes = 4096u;
constexpr uint32_t kDfMaxEid = 0x0FFFFFFEu;
constexpr uint32_t kDfMaxSliceField = 0x3FFFEu;

struct DfAggSmemSum {
    uint64_t sum[kDfAggSmemCombSlots];
};

struct DfAggSmemMinMax {
    uint64_t src[kDfAggSmemCombSlots];
    uint64_t pref0[kDfAggSmemCombSlots];
    uint64_t pref1[kDfAggSmemCombSlots];
    uint64_t pref2[kDfAggSmemCombSlots];
    uint64_t pref3[kDfAggSmemCombSlots];
    uint32_t dirty[kDfAggSmemCombSlots];
};

__device__ __forceinline__ int ComparePref256(uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3,
                                              uint64_t b0, uint64_t b1, uint64_t b2, uint64_t b3) {
    if (a0 != b0) return (a0 < b0) ? -1 : 1;
    if (a1 != b1) return (a1 < b1) ? -1 : 1;
    if (a2 != b2) return (a2 < b2) ? -1 : 1;
    if (a3 != b3) return (a3 < b3) ? -1 : 1;
    return 0;
}

__device__ __forceinline__ uint64_t PackDfSliceDesc(uint32_t eid, uint32_t rel_off,
                                                    uint32_t key_len) {
    if (key_len == 0u) return kEmptyStringDesc;
    return (static_cast<uint64_t>(key_len) << 46u) | (static_cast<uint64_t>(rel_off) << 28u) |
           static_cast<uint64_t>(eid & 0x0FFFFFFFu);
}

__device__ __forceinline__ uint32_t UnpackDfEid(uint64_t desc) {
    return static_cast<uint32_t>(desc & 0x0FFFFFFFu);
}

__device__ __forceinline__ uint32_t UnpackDfRelOff(uint64_t desc) {
    return static_cast<uint32_t>((desc >> 28u) & 0x3FFFFu);
}

__device__ __forceinline__ uint32_t UnpackDfKeyLen(uint64_t desc) {
    return static_cast<uint32_t>(desc >> 46u);
}

__device__ __forceinline__ uint64_t PackDfSrcDesc(uint32_t eid, uint32_t dec_len) {
    return (static_cast<uint64_t>(dec_len) << 32u) | static_cast<uint64_t>(eid);
}

__device__ __forceinline__ uint32_t UnpackDfSrcEid(uint64_t desc) {
    return static_cast<uint32_t>(desc & 0xFFFFFFFFULL);
}

__device__ __forceinline__ uint32_t UnpackDfSrcLen(uint64_t desc) {
    return static_cast<uint32_t>(desc >> 32u);
}

__device__ __forceinline__ uint32_t FindSegByEidDf(const NativeS1View &v, uint32_t eid,
                                                   uint32_t &code_out) {
    if (v.num_segs == 1u) {
        code_out = eid;
        return 0u;
    }
    uint32_t lo = 0u;
    uint32_t hi = v.num_segs;
    while (lo + 1u < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        if (v.d_segs[mid].weights_off <= static_cast<uint64_t>(eid)) lo = mid;
        else hi = mid;
    }
    code_out = static_cast<uint32_t>(static_cast<uint64_t>(eid) - v.d_segs[lo].weights_off);
    return lo;
}

__device__ __forceinline__ VarcharNativeRowSpan ReadDfEntryByEid(
    const NativeS1View &v, uint32_t eid, uint32_t cur_seg_idx, const uint64_t *s_sym,
    const uint8_t *s_slen, const uint64_t *&sym_out, const uint8_t *&slen_out) {
    sym_out = nullptr;
    slen_out = nullptr;
    uint32_t code = 0u;
    const uint32_t sidx = FindSegByEidDf(v, eid, code);
    const auto seg = v.d_segs[sidx];
    const uint32_t *idx = v.d_idx ? (v.d_idx + seg.idx_off) : nullptr;
    const uint8_t *seg_bytes = v.d_bytes ? (v.d_bytes + seg.bytes_off) : nullptr;
    auto sp = VarcharNativeReadLocalDictEntry(code, seg.num_entries, seg.empty_code, seg.bytes_len,
                                              idx, seg_bytes);
    if (seg.encoding == TENZZA_VNATIVE_SEG_DICT_FSST && seg.has_symtable && sp.is_null == 0u &&
        sp.len > 0u && sp.ptr != nullptr) {
        sp.is_fsst = 1u;
        if (sidx == cur_seg_idx && s_sym != nullptr && s_slen != nullptr) {
            sym_out = s_sym;
            slen_out = s_slen;
        } else {
            const size_t fbase = static_cast<size_t>(seg.fsst_seg_id) * 256u;
            sym_out = v.d_fsst_syms + fbase;
            slen_out = v.d_fsst_slens + fbase;
        }
    }
    return sp;
}

__device__ __forceinline__ bool DfSliceEqualsFlat(const NativeS1View &v, uint64_t desc,
                                                  const uint8_t *flat_ptr, uint32_t cmp_len,
                                                  uint32_t skip_first, uint32_t cur_seg_idx,
                                                  const uint64_t *s_sym, const uint8_t *s_slen) {
    if (cmp_len == 0u) return true;
    const uint32_t eid = UnpackDfEid(desc);
    const uint32_t rel = UnpackDfRelOff(desc) + skip_first;
    const uint64_t *sym = nullptr;
    const uint8_t *slen = nullptr;
    const auto sp = ReadDfEntryByEid(v, eid, cur_seg_idx, s_sym, s_slen, sym, slen);
    if (sp.is_null != 0u || sp.ptr == nullptr) return false;
    if (sp.is_fsst == 0u) {
        if (rel + cmp_len > sp.len) return false;
        return BytesEqFast8(sp.ptr + rel, flat_ptr, cmp_len);
    }
    uint32_t dec_pos = 0u;
    uint32_t matched = 0u;
    for (uint32_t i = 0u; i < sp.len && matched < cmp_len;) {
        const uint8_t c = sp.ptr[i];
        if (c == 255u) {
            if (i + 1u >= sp.len) break;
            if (dec_pos >= rel) {
                if (sp.ptr[i + 1u] != flat_ptr[matched]) return false;
                ++matched;
            }
            ++dec_pos;
            i += 2u;
        } else {
            const uint32_t L = static_cast<uint32_t>(slen[c]);
            if (dec_pos + L <= rel) {
                dec_pos += L;
            } else {
                uint64_t w = sym[c];
                for (uint32_t b = 0u; b < L && matched < cmp_len; ++b) {
                    if (dec_pos >= rel) {
                        if (static_cast<uint8_t>(w & 0xFFu) != flat_ptr[matched]) return false;
                        ++matched;
                    }
                    w >>= 8u;
                    ++dec_pos;
                }
            }
            ++i;
        }
    }
    return matched == cmp_len;
}

__device__ __forceinline__ bool DfSliceEqualsK16Tail(
    const NativeS1View &v, uint64_t desc, uint64_t k0, uint64_t k1, const uint8_t *tail_ptr,
    uint32_t key_len, uint32_t cur_seg_idx, const uint64_t *s_sym, const uint8_t *s_slen) {
    if (key_len == 0u) return true;
    const uint32_t eid = UnpackDfEid(desc);
    const uint32_t rel = UnpackDfRelOff(desc);
    const uint64_t *sym = nullptr;
    const uint8_t *slen = nullptr;
    const auto sp = ReadDfEntryByEid(v, eid, cur_seg_idx, s_sym, s_slen, sym, slen);
    if (sp.is_null != 0u || sp.ptr == nullptr) return false;
    if (sp.is_fsst == 0u) {
        if (rel + key_len > sp.len) return false;
        uint64_t ek0 = 0ULL, ek1 = 0ULL;
        ReadKeyPrefix16(sp.ptr + rel, key_len, ek0, ek1);
        if (ek0 != k0 || ek1 != k1) return false;
        if (key_len <= 16u) return true;
        return BytesEqFast8(sp.ptr + rel + 16u, tail_ptr, key_len - 16u);
    }
    uint32_t dec_pos = 0u;
    uint32_t matched = 0u;
    for (uint32_t i = 0u; i < sp.len && matched < key_len;) {
        const uint8_t c = sp.ptr[i];
        if (c == 255u) {
            if (i + 1u >= sp.len) break;
            if (dec_pos >= rel) {
                const uint8_t expect =
                    (matched < 8u)
                        ? static_cast<uint8_t>((k0 >> (matched << 3u)) & 0xFFu)
                        : ((matched < 16u)
                               ? static_cast<uint8_t>((k1 >> ((matched - 8u) << 3u)) & 0xFFu)
                               : tail_ptr[matched - 16u]);
                if (sp.ptr[i + 1u] != expect) return false;
                ++matched;
            }
            ++dec_pos;
            i += 2u;
        } else {
            const uint32_t L = static_cast<uint32_t>(slen[c]);
            if (dec_pos + L <= rel) {
                dec_pos += L;
            } else {
                uint64_t w = sym[c];
                for (uint32_t b = 0u; b < L && matched < key_len; ++b) {
                    if (dec_pos >= rel) {
                        const uint8_t expect =
                            (matched < 8u)
                                ? static_cast<uint8_t>((k0 >> (matched << 3u)) & 0xFFu)
                                : ((matched < 16u)
                                       ? static_cast<uint8_t>((k1 >> ((matched - 8u) << 3u)) & 0xFFu)
                                       : tail_ptr[matched - 16u]);
                        if (static_cast<uint8_t>(w & 0xFFu) != expect) return false;
                        ++matched;
                    }
                    w >>= 8u;
                    ++dec_pos;
                }
            }
            ++i;
        }
    }
    return matched == key_len;
}

__device__ __forceinline__ void DfSrcReadBe256Prefix(
    const NativeS1View &v, uint64_t src_desc, uint32_t cur_seg_idx, const uint64_t *s_sym,
    const uint8_t *s_slen, uint64_t &p0_out, uint64_t &p1_out, uint64_t &p2_out,
    uint64_t &p3_out) {
    p0_out = 0ULL;
    p1_out = 0ULL;
    p2_out = 0ULL;
    p3_out = 0ULL;
    const uint32_t dlen = UnpackDfSrcLen(src_desc);
    if (dlen == 0u) return;
    const uint64_t *sym = nullptr;
    const uint8_t *slen = nullptr;
    const auto sp =
        ReadDfEntryByEid(v, UnpackDfSrcEid(src_desc), cur_seg_idx, s_sym, s_slen, sym, slen);
    if (sp.is_null != 0u || sp.ptr == nullptr || sp.len == 0u) return;
    if (sp.is_fsst == 0u) {
        p0_out = ReadBe64Prefix(sp.ptr, sp.len);
        p1_out = (sp.len > 8u) ? ReadBe64Prefix(sp.ptr + 8u, sp.len - 8u) : 0ULL;
        p2_out = (sp.len > 16u) ? ReadBe64Prefix(sp.ptr + 16u, sp.len - 16u) : 0ULL;
        p3_out = (sp.len > 24u) ? ReadBe64Prefix(sp.ptr + 24u, sp.len - 24u) : 0ULL;
        return;
    }
    uint32_t pos = 0u;
    for (uint32_t i = 0u; i < sp.len && pos < 32u;) {
        const uint8_t c = sp.ptr[i];
        if (c == 255u) {
            if (i + 1u >= sp.len) break;
            const uint64_t b = static_cast<uint64_t>(sp.ptr[i + 1u]);
            const uint32_t sh = 56u - ((pos & 7u) << 3u);
            if (pos < 8u) p0_out |= b << sh;
            else if (pos < 16u) p1_out |= b << sh;
            else if (pos < 24u) p2_out |= b << sh;
            else p3_out |= b << sh;
            ++pos;
            i += 2u;
        } else {
            const uint32_t L = static_cast<uint32_t>(slen[c]);
            uint64_t w = sym[c];
            for (uint32_t k = 0u; k < L && pos < 32u; ++k) {
                const uint64_t b = w & 0xFFULL;
                const uint32_t sh = 56u - ((pos & 7u) << 3u);
                if (pos < 8u) p0_out |= b << sh;
                else if (pos < 16u) p1_out |= b << sh;
                else if (pos < 24u) p2_out |= b << sh;
                else p3_out |= b << sh;
                w >>= 8u;
                ++pos;
            }
            ++i;
        }
    }
}

__device__ __forceinline__ int DfSrcCompareFlat(const NativeS1View &v, uint64_t cur_desc,
                                                uint64_t cand_pref0, uint64_t cand_pref1,
                                                const uint8_t *cand_ptr, uint32_t cand_len,
                                                uint32_t cur_seg_idx, const uint64_t *s_sym,
                                                const uint8_t *s_slen) {
    const uint64_t *sym = nullptr;
    const uint8_t *slen = nullptr;
    const auto sp =
        ReadDfEntryByEid(v, UnpackDfSrcEid(cur_desc), cur_seg_idx, s_sym, s_slen, sym, slen);
    if (sp.is_null != 0u || sp.len == 0u || sp.ptr == nullptr) {
        return (cand_len > 0u) ? 1 : 0;
    }
    if (sp.is_fsst == 0u) {
        return ComparePrefixedBytes(cand_pref0, cand_pref1, cand_ptr, cand_len, sp.ptr, sp.len);
    }
    return -tenzza::tl::FsstCompareFlat(sp.ptr, 0u, sp.len, sym, slen, cand_ptr, cand_len);
}

__device__ __forceinline__ int DfCompareTwoSrcDescs(const NativeS1View &v, uint64_t cand_desc,
                                                    uint64_t cur_desc,
                                                    uint32_t cur_seg_idx = 0xFFFFFFFFu,
                                                    const uint64_t *s_sym = nullptr,
                                                    const uint8_t *s_slen = nullptr) {
    const uint64_t *sym_a = nullptr, *sym_b = nullptr;
    const uint8_t *slen_a = nullptr, *slen_b = nullptr;
    const auto sp_a = ReadDfEntryByEid(v, UnpackDfSrcEid(cand_desc), cur_seg_idx, s_sym, s_slen,
                                       sym_a, slen_a);
    const auto sp_b = ReadDfEntryByEid(v, UnpackDfSrcEid(cur_desc), cur_seg_idx, s_sym, s_slen,
                                       sym_b, slen_b);
    return tenzza::tl::FsstCompareRow(sp_a, sym_a, slen_a, sp_b, sym_b, slen_b);
}

template <bool IsMin>
__device__ __forceinline__ void DfAtomicMinMaxSrcFlat(
    uint64_t *__restrict__ best_desc_ptr, uint64_t *__restrict__ best_pref_ptr, uint64_t cand_desc,
    uint64_t cand_pref0, uint64_t cand_pref1, const NativeS1View &v, const uint8_t *cand_ptr,
    uint32_t cand_len, uint32_t cur_seg_idx, const uint64_t *s_sym, const uint8_t *s_slen) {
    const uint64_t pref0 = ReadOnlyLoadU64(best_pref_ptr);
    if (IsMin ? (cand_pref0 > pref0) : (cand_pref0 < pref0)) return;
    uint64_t cur = AtomicLoadU64(best_desc_ptr);
    for (;;) {
        if (cur != kEmptySliceDesc) {
            if (cur == cand_desc) break;
            const uint64_t cur_pref =
                *reinterpret_cast<const volatile uint64_t *>(best_pref_ptr);
            if (IsMin ? (cand_pref0 > cur_pref) : (cand_pref0 < cur_pref)) return;
            const int cmp = (cand_ptr != nullptr)
                                ? DfSrcCompareFlat(v, cur, cand_pref0, cand_pref1, cand_ptr,
                                                   cand_len, cur_seg_idx, s_sym, s_slen)
                                : DfCompareTwoSrcDescs(v, cand_desc, cur, cur_seg_idx, s_sym,
                                                       s_slen);
            if (IsMin ? (cmp >= 0) : (cmp <= 0)) break;
        }
        const uint64_t prev = AtomicCasU64(best_desc_ptr, cur, cand_desc);
        if (prev == cur) {
            if (IsMin) AtomicMinU64(best_pref_ptr, cand_pref0);
            else AtomicMaxU64(best_pref_ptr, cand_pref0);
            break;
        }
        cur = prev;
    }
}

template <bool IsMin>
__device__ __forceinline__ bool DfAtomicMinMaxSrcSmem(
    uint64_t *s_best_desc, uint64_t cand_desc, uint64_t cand_pref0, uint64_t cand_pref1,
    const NativeS1View &v, const uint8_t *cand_ptr, uint32_t cand_len, uint32_t cur_seg_idx,
    const uint64_t *s_sym, const uint8_t *s_slen) {
    uint64_t cur = *reinterpret_cast<const volatile uint64_t *>(s_best_desc);
    for (;;) {
        if (cur != kEmptySliceDesc) {
            if (cur == cand_desc) return false;
            const int cmp = (cand_ptr != nullptr)
                                ? DfSrcCompareFlat(v, cur, cand_pref0, cand_pref1, cand_ptr,
                                                   cand_len, cur_seg_idx, s_sym, s_slen)
                                : DfCompareTwoSrcDescs(v, cand_desc, cur, cur_seg_idx, s_sym,
                                                       s_slen);
            if (IsMin ? (cmp >= 0) : (cmp <= 0)) return false;
        }
        const uint64_t prev = AtomicCasU64(s_best_desc, cur, cand_desc);
        if (prev == cur) return true;
        cur = prev;
    }
}

template <bool IsMin>
__device__ __forceinline__ void DfAtomicMinMaxSrcByDesc(uint64_t *__restrict__ best_desc_ptr,
                                                        uint64_t *__restrict__ best_pref_ptr,
                                                        uint64_t cand_desc, uint64_t cand_pref0,
                                                        const NativeS1View &v) {
    const uint64_t pref0 = ReadOnlyLoadU64(best_pref_ptr);
    if (IsMin ? (cand_pref0 > pref0) : (cand_pref0 < pref0)) return;
    uint64_t cur = AtomicLoadU64(best_desc_ptr);
    for (;;) {
        if (cur != kEmptySliceDesc) {
            if (cur == cand_desc) break;
            const uint64_t cur_pref =
                *reinterpret_cast<const volatile uint64_t *>(best_pref_ptr);
            if (IsMin ? (cand_pref0 > cur_pref) : (cand_pref0 < cur_pref)) return;
            const int cmp = DfCompareTwoSrcDescs(v, cand_desc, cur);
            if (IsMin ? (cmp >= 0) : (cmp <= 0)) break;
        }
        const uint64_t prev = AtomicCasU64(best_desc_ptr, cur, cand_desc);
        if (prev == cur) {
            if (IsMin) AtomicMinU64(best_pref_ptr, cand_pref0);
            else AtomicMaxU64(best_pref_ptr, cand_pref0);
            break;
        }
        cur = prev;
    }
}

// Streaming FSST decode up to `cap` bytes into `dec`: returns true if the full entry fit
// within `cap` bytes (setting `dlen_out`).
__device__ __forceinline__ bool FsstDecodePrefixCapped(const uint8_t *p, uint32_t clen,
                                                       const uint64_t *s_sym, const uint8_t *s_slen,
                                                       uint8_t *dec, uint32_t cap,
                                                       uint32_t &dlen_out) {
    uint32_t out = 0u;
    for (uint32_t i = 0u; i < clen;) {
        const uint8_t c = p[i];
        if (c == 255u) {
            if (i + 1u >= clen) break;
            if (out >= cap) {
                dlen_out = out;
                return false;
            }
            dec[out++] = p[i + 1u];
            i += 2u;
        } else {
            const uint32_t L = static_cast<uint32_t>(s_slen[c]);
            if (out + L > cap) {
                dlen_out = out;
                return false;
            }
            uint64_t sym = s_sym[c];
            for (uint32_t b = 0u; b < L; ++b) {
                dec[out++] = static_cast<uint8_t>(sym & 0xFFu);
                sym >>= 8u;
            }
            ++i;
        }
    }
    dlen_out = out;
    return true;
}

// Bit-exact streaming HashBytes64 directly over FSST decoded bytes [rel_off .. rel_off + key_len).
// Zero stack / SMEM scratch buffers; uses branchless whole-symbol 64-bit register packing.
__device__ __forceinline__ uint64_t FsstStreamHashSlice(
    const uint8_t *p, uint32_t clen, const uint64_t *s_sym, const uint8_t *s_slen,
    uint32_t rel_off, uint32_t key_len) {
    uint64_t h = 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(key_len) * 0xBF58476D1CE4E5B9ULL);
    if (key_len == 0u) return Mix64Dev(h);
    uint64_t acc = 0ULL;
    uint32_t acc_n = 0u;
    uint32_t dec_pos = 0u;
    uint32_t emitted = 0u;
    auto push_byte = [&](uint8_t b) {
        acc |= static_cast<uint64_t>(b) << (acc_n << 3u);
        ++acc_n;
        if (acc_n == 8u) {
            h ^= acc * 0x9E3779B97F4A7C15ULL;
            h = (h << 31u) | (h >> 33u);
            h *= 0x94D049BB133111EBULL;
            acc = 0ULL;
            acc_n = 0u;
        }
        ++emitted;
    };
    for (uint32_t i = 0u; i < clen && emitted < key_len;) {
        const uint8_t c = p[i];
        if (c == 255u) {
            if (i + 1u >= clen) break;
            if (dec_pos >= rel_off) push_byte(p[i + 1u]);
            ++dec_pos;
            i += 2u;
        } else {
            const uint32_t L = static_cast<uint32_t>(s_slen[c]);
            if (dec_pos + L <= rel_off) {
                dec_pos += L;
            } else if (dec_pos >= rel_off && emitted + L <= key_len) {
                const uint64_t mask = (L == 8u) ? ~0ULL : ((1ULL << (L << 3u)) - 1ULL);
                const uint64_t sym_m = s_sym[c] & mask;
                const uint32_t space = 8u - acc_n;
                acc |= sym_m << (acc_n << 3u);
                if (L >= space) {
                    h ^= acc * 0x9E3779B97F4A7C15ULL;
                    h = (h << 31u) | (h >> 33u);
                    h *= 0x94D049BB133111EBULL;
                    acc_n = L - space;
                    acc = (space < 8u) ? (sym_m >> (space << 3u)) : 0ULL;
                } else {
                    acc_n += L;
                }
                emitted += L;
                dec_pos += L;
            } else {
                uint64_t sym = s_sym[c];
                for (uint32_t b = 0u; b < L && emitted < key_len; ++b) {
                    if (dec_pos >= rel_off) push_byte(static_cast<uint8_t>(sym & 0xFFu));
                    sym >>= 8u;
                    ++dec_pos;
                }
            }
            ++i;
        }
    }
    if (acc_n > 0u) {
        h ^= acc * 0x9E3779B97F4A7C15ULL;
        h = (h << 27u) | (h >> 37u);
        h *= 0xBF58476D1CE4E5B9ULL;
    }
    return Mix64Dev(h);
}

// Complete streaming FSST HOST_EXTRACT + HashBytes64 for single-char delimiter (e.g. '/'):
// handles short hosts, arbitrary-length long hosts, non-matching URLs, and arbitrary tail lengths
// without hitting cold SMEM decompression. Returns false only if an overlapping secondary prefix
// requires full multi-prefix re-evaluation.
__device__ __forceinline__ bool FsstHostExtractAndHash(
    const uint8_t *p, uint32_t clen, const uint64_t *s_sym, const uint8_t *s_slen,
    const uint64_t *s_has_nl, bool seg_has_nl_sym, const SliceParamsDev &sp, uint8_t *dec,
    uint32_t dec_cap, uint32_t &rel_off, uint32_t &key_len, uint64_t &hash_out,
    uint32_t &dlen_out) {
    const uint8_t np = sp.cap_np;
    if (np == 0u || sp.cap_use_stop_set != 0u || s_has_nl == nullptr) return false;
    uint32_t max_plen = 0u;
    for (uint8_t k = 0u; k < np; ++k) {
        const uint32_t pl = (sp.capture.prefix_lens[k] <= 32u)
                                ? static_cast<uint32_t>(sp.capture.prefix_lens[k])
                                : 32u;
        if (pl > max_plen) max_plen = pl;
    }
    const uint32_t opt_len = static_cast<uint32_t>(sp.cap_opt_len);
    const uint32_t head_need = max_plen + opt_len;
    if (head_need > dec_cap) return false;

    uint32_t out = 0u;
    uint32_t ci = 0u;
    bool in_dec = true;
    while (ci < clen && out < head_need) {
        const uint8_t c = p[ci];
        if (c == 255u) {
            if (ci + 1u >= clen) break;
            if (out < dec_cap) dec[out] = p[ci + 1u];
            else in_dec = false;
            ++out;
            ci += 2u;
        } else {
            const uint32_t L = static_cast<uint32_t>(s_slen[c]);
            uint64_t sym = s_sym[c];
            for (uint32_t b = 0u; b < L; ++b) {
                if (out < dec_cap) dec[out] = static_cast<uint8_t>(sym & 0xFFu);
                else in_dec = false;
                ++out;
                sym >>= 8u;
            }
            ++ci;
        }
    }
    const uint32_t dec_valid = (out < dec_cap) ? out : dec_cap;

    uint32_t matched_plen = 0u;
    uint8_t matched_k = np;
    for (uint8_t k = 0u; k < np; ++k) {
        const uint32_t pl = (sp.capture.prefix_lens[k] <= 32u)
                                ? static_cast<uint32_t>(sp.capture.prefix_lens[k])
                                : 32u;
        if (out >= pl && (pl == 0u || BytesEqFast(dec, sp.capture.prefixes[k], pl))) {
            matched_plen = pl;
            matched_k = k;
            break;
        }
    }

    bool ci_desynced = false;
    auto emit_no_match = [&]() {
        uint32_t dlen = 0u;
        if (ci_desynced) {
            dlen = tenzza::tl::FsstMeasureLen(p, 0u, clen, s_slen);
        } else {
            dlen = out;
            while (ci < clen) {
                const uint8_t c = p[ci];
                if (c == 255u) {
                    if (ci + 1u >= clen) break;
                    ++dlen;
                    ci += 2u;
                } else {
                    dlen += static_cast<uint32_t>(s_slen[c]);
                    ++ci;
                }
            }
        }
        dlen_out = dlen;
        rel_off = 0u;
        key_len = dlen;
        hash_out = (!ci_desynced && in_dec && dlen <= dec_valid)
                       ? HashBytes64((dlen > 0u) ? dec : nullptr, dlen)
                       : FsstStreamHashSlice(p, clen, s_sym, s_slen, 0u, dlen);
        return true;
    };

    if (matched_k == np) {
        return emit_no_match();
    }

    const uint8_t stop_ch = sp.cap_stop_char;
    uint32_t scan = matched_plen;
    uint32_t delim = 0xFFFFFFFFu;
    bool has_nl = false;

    while (scan < dec_valid) {
        if (dec[scan] == stop_ch) {
            delim = scan;
            break;
        }
        ++scan;
    }
    if (delim != 0xFFFFFFFFu) {
        for (uint32_t q = delim + 1u; q < dec_valid; ++q) {
            if (dec[q] == static_cast<uint8_t>('\n')) {
                has_nl = true;
                break;
            }
        }
        // Also check any bytes spilled past dec_cap inside the last symbol of head decode.
        if (!has_nl && out > dec_valid) {
            // Rare (only when head_need > dec_cap - 7): fall back cleanly.
            return false;
        }
    } else if (out > dec_valid) {
        return false;
    } else {
        while (ci < clen && delim == 0xFFFFFFFFu) {
            const uint8_t c = p[ci];
            if (c == 255u) {
                if (ci + 1u >= clen) break;
                const uint8_t lit = p[ci + 1u];
                if (lit == stop_ch) {
                    delim = out;
                }
                if (in_dec) {
                    if (out < dec_cap) dec[out] = lit;
                    else in_dec = false;
                }
                ++out;
                ci += 2u;
            } else {
                const uint32_t L = static_cast<uint32_t>(s_slen[c]);
                uint64_t sym = s_sym[c];
                if (in_dec && out + L <= dec_cap) {
                    for (uint32_t b = 0u; b < L; ++b) {
                        const uint8_t ch = static_cast<uint8_t>(sym & 0xFFu);
                        dec[out] = ch;
                        if (delim == 0xFFFFFFFFu) {
                            if (ch == stop_ch) delim = out;
                        } else if (ch == static_cast<uint8_t>('\n')) {
                            has_nl = true;
                        }
                        ++out;
                        sym >>= 8u;
                    }
                } else {
                    in_dec = false;
                    for (uint32_t b = 0u; b < L; ++b) {
                        const uint8_t ch = static_cast<uint8_t>(sym & 0xFFu);
                        if (delim == 0xFFFFFFFFu) {
                            if (ch == stop_ch) delim = out;
                        } else if (ch == static_cast<uint8_t>('\n')) {
                            has_nl = true;
                        }
                        ++out;
                        sym >>= 8u;
                    }
                }
                ++ci;
            }
        }
    }

    const bool delim_opt = (sp.capture.flags & TENZZA_CAPTURE_FLAG_DELIM_OPTIONAL) != 0u;
    bool matched_ok = false;
    if (delim == 0xFFFFFFFFu) {
        if (delim_opt && out > matched_plen) {
            delim = out;
            matched_ok = true;
        }
    } else if (delim > matched_plen) {
        if (!has_nl) {
            ci_desynced = true;
            if (!seg_has_nl_sym) {
                while (ci + 8u <= clen) {
                    if (SwarEqZeroMask(LoadU64Unaligned(p + ci) ^ 0xFFFFFFFFFFFFFFFFULL) != 0ULL) {
                        break;
                    }
                    ci += 8u;
                }
            }
            while (ci < clen) {
                const uint8_t c = p[ci];
                if (c == 255u) {
                    if (ci + 1u >= clen) break;
                    if (p[ci + 1u] == static_cast<uint8_t>('\n')) {
                        has_nl = true;
                        break;
                    }
                    ci += 2u;
                    if (!seg_has_nl_sym) {
                        while (ci + 8u <= clen) {
                            if (SwarEqZeroMask(LoadU64Unaligned(p + ci) ^
                                               0xFFFFFFFFFFFFFFFFULL) != 0ULL) {
                                break;
                            }
                            ci += 8u;
                        }
                    }
                } else {
                    if (seg_has_nl_sym &&
                        (((s_has_nl[c >> 6u] >> (c & 63u)) & 1ULL) != 0ULL)) {
                        has_nl = true;
                        break;
                    }
                    ++ci;
                }
            }
        }
        matched_ok = !has_nl;
    }

    if (matched_ok) {
        uint32_t cap_begin = matched_plen;
        if (opt_len > 0u && (delim - matched_plen) > opt_len &&
            BytesEqFast(dec + matched_plen, sp.capture.opt_prefix, opt_len)) {
            cap_begin = matched_plen + opt_len;
        }
        rel_off = cap_begin;
        key_len = delim - cap_begin;
        dlen_out = 1u; // non-empty
        hash_out = (in_dec && delim <= dec_cap)
                       ? HashBytes64((key_len > 0u) ? (dec + rel_off) : nullptr, key_len)
                       : FsstStreamHashSlice(p, clen, s_sym, s_slen, rel_off, key_len);
        return true;
    }

    // Check if any subsequent prefix k' > matched_k also matches dec[0..dec_valid).
    for (uint8_t k = static_cast<uint8_t>(matched_k + 1u); k < np; ++k) {
        const uint32_t pl = (sp.capture.prefix_lens[k] <= 32u)
                                ? static_cast<uint32_t>(sp.capture.prefix_lens[k])
                                : 32u;
        if (out >= pl && (pl == 0u || BytesEqFast(dec, sp.capture.prefixes[k], pl))) {
            return false;
        }
    }
    return emit_no_match();
}

} // namespace tenzza::string::s1
