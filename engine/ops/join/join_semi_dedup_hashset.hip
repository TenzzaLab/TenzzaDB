// SPDX-License-Identifier: Apache-2.0
// Two-tier L2-resident build-side deduplicated hash-set fast path for pure-equality
// SEMI / ANTI / MARK joins on 1-key or 2-key fixed (int/bool/float/double) and
// 1-key VARCHAR keys:
//   - Tier 1 (NDV <= 131K): single-table L2-resident open-addressed hash set with
//     512-slot SMEM pre-dedup filter per CTA.
//   - Tier 2 (high NDV, 131K..64M+): 256..1024-partition L2-batched deduplicated
//     hash set storing inline 64-bit keys directly (zero build-key DRAM pointer
//     chasing!) with build-Bloom fast-accept/reject during probe partitioning and
//     guaranteed sub-wave exact fallback on skewed partition overflow.
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).

#include "ops/join/join_semi_dedup_hashset.hpp"
#include "runtime/cancellation.hpp"
#include "runtime/duckdb_semantics.hpp"
#include "runtime/gpu_compat.hpp"
#include "runtime/gpu_device_profile.hpp"
#include "runtime/prim_compat.hpp"
#include "runtime/scratch_arena_pool.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

namespace tenzza::join::dedup {
namespace {

using U64 = unsigned long long;
using tenzza::join::codec::BloomBlockTest;
using tenzza::join::codec::CombineHash64;
using tenzza::join::codec::HashSingleVarcharSpanJoin;
using tenzza::join::codec::IsSelfValidatingJoinString;
using tenzza::join::codec::JoinKeyColumnDevice;
using tenzza::join::codec::KeyRowIsValid;
using tenzza::join::codec::ReadSignedNarrowI64;
using tenzza::join::codec::ResolveJoinStringSpan;
using tenzza::join::codec::RowIsValid;
using tenzza::join::codec::SplitMix64;
using tenzza::join::codec::StringsEqualExact;

constexpr uint32_t kBlockThreads = 256u;
constexpr uint32_t kBlockScanSmemLen = kBlockThreads + 17u;
constexpr uint32_t kMaxGridBlocks = 65535u;
constexpr size_t kScratchAlign = 256u;

constexpr uint64_t kMinBuildRowsForDedup = 4096ULL;
constexpr uint32_t kSampleRows = 4096u;
constexpr uint32_t kSampleHtCap = 8192u;
constexpr uint32_t kSampleHtMask = kSampleHtCap - 1u;
constexpr uint32_t kSmemFiltCap = 512u;
constexpr uint32_t kSmemFiltMask = kSmemFiltCap - 1u;
constexpr uint32_t kSmemFiltSteps = 4u;
constexpr uint32_t kMaxGlobalProbe = 128u;
constexpr uint64_t kMinHtCap = 8192ULL;
constexpr uint64_t kMaxHtCap = 262144ULL;

constexpr uint32_t kMaxPartBits = 10u;
constexpr uint32_t kMaxParts = 1u << kMaxPartBits; // 1024 (4 KiB SMEM histogram)
constexpr uint32_t kPartBuildMaxProbe = 128u;

constexpr uint8_t kImmPartitioned = 0u;
constexpr uint8_t kImmSkip = 1u;
constexpr uint8_t kImmMatched = 2u;
constexpr uint8_t kImmUnmatchedNonNull = 3u;
constexpr uint8_t kImmNullProbe = 4u;

struct alignas(16) DedupSlot128 {
    uint64_t k0;
    uint64_t k1;
};
static_assert(sizeof(DedupSlot128) == 16u, "DedupSlot128 must be 16 bytes");

struct alignas(8) PartRowEntry {
    uint32_t hash32;
    uint32_t row_id;
};
static_assert(sizeof(PartRowEntry) == 8u, "PartRowEntry must be 8 bytes");

struct PartWaveDesc {
    uint32_t b_start;
    uint32_t b_count;
    uint32_t p_start;
    uint32_t p_count;
    uint64_t ht_slot_off;
    uint32_t ht_mask;
    uint32_t max_unique;
    uint32_t build_blk_start;
    uint32_t build_blk_end;
    uint32_t probe_blk_start;
    uint32_t probe_blk_end;
};

struct DedupKeyView {
    const void *data;
    const uint64_t *valid_bits;
    const uint8_t *valid_u8;
    int32_t dtype;
    uint8_t has_nulls;
    uint8_t fixed_width;
    uint8_t valid_is_u8;
    uint8_t kind; // 0..3: i8..i64, 4..8: u8..u64/bool, 9: narrow u/bool, 10: f32, 11: f64
};

struct DedupKeyPlan {
    DedupKeyView bk0;
    DedupKeyView bk1;
    DedupKeyView pk0;
    DedupKeyView pk1;
    const JoinKeyColumnDevice *d_bcol_str; // non-null iff pack_mode == 3 (VARCHAR)
    const JoinKeyColumnDevice *d_pcol_str; // non-null iff pack_mode == 3 (VARCHAR)
    uint64_t mask0;
    uint64_t mask1;
    uint32_t shift0;
    uint8_t num_keys;   // 1 or 2
    uint8_t pack_mode;  // 0=1-key 64b, 1=2-key packed 64b, 2=2-key 128b, 3=1-key VARCHAR, 4=2-key NDF 62b+2b
    uint8_t ndf_mode;   // 0=standard EQ, 1=1-key NDF (NULL==NULL), 2=2-key NDF
    uint8_t _pad;
};

struct DedupBloomDev {
    const uint32_t *d_words;
    uint64_t num_blocks;
    uint64_t build_row_count;
    int64_t min_i64;
    int64_t max_i64;
    uint8_t enabled;
    uint8_t has_zonemap;
    uint8_t zm_signed;
    uint8_t _pad[5];
};

inline size_t AlignUp(size_t n, size_t a = kScratchAlign) { return (n + a - 1u) & ~(a - 1u); }

inline bool MulOvf(size_t a, size_t b, size_t *out) {
    if (a != 0u && b > (std::numeric_limits<size_t>::max() / a)) return true;
    *out = a * b;
    return false;
}

inline bool AddAligned(size_t &tot, size_t cnt, size_t elem) {
    size_t r = 0u;
    if (MulOvf(cnt, elem, &r)) return false;
    const size_t mr = (r == 0u) ? kScratchAlign : r;
    if (mr > std::numeric_limits<size_t>::max() - (kScratchAlign - 1u)) return false;
    const size_t al = AlignUp(mr);
    if (al > std::numeric_limits<size_t>::max() - tot) return false;
    tot += al;
    return true;
}

inline bool HipFail(hipError_t e) {
    if (e == hipSuccess) return false;
    (void)hipGetLastError();
    return true;
}

inline uint32_t GridFor(uint64_t n) {
    if (n == 0ULL) return 0u;
    const uint64_t b = (n + kBlockThreads - 1ULL) / kBlockThreads;
    return static_cast<uint32_t>(b > kMaxGridBlocks ? kMaxGridBlocks : b);
}

inline uint64_t NextPow2Capped(uint64_t x, uint64_t lo) {
    uint64_t p = lo;
    while (p < x && p < kMaxHtCap) p <<= 1u;
    return p;
}

inline uint64_t NextPow2Unbounded(uint64_t x, uint64_t lo = 64ULL) {
    uint64_t p = lo;
    while (p < x && p < (1ULL << 62u)) p <<= 1u;
    return p;
}

__host__ __device__ __forceinline__ uint64_t BitWords(uint64_t n) { return (n + 63ULL) >> 6u; }

inline tenzza::runtime::arena_pool::ExecLane LaneFor(size_t need) {
    return (need <= tenzza::runtime::arena_pool::kFastSlotMaxResidentBytes)
               ? tenzza::runtime::arena_pool::ExecLane::FAST
               : tenzza::runtime::arena_pool::ExecLane::HEAVY;
}

template <typename T>
inline bool H2DAsync(T *dst, const T *src, size_t cnt, hipStream_t st) {
    return cnt == 0u || !HipFail(hipMemcpyAsync(dst, src, cnt * sizeof(T), hipMemcpyHostToDevice, st));
}

template <typename T>
inline bool ZeroAsync(T *dst, size_t cnt, hipStream_t st) {
    return cnt == 0u || !HipFail(hipMemsetAsync(dst, 0, cnt * sizeof(T), st));
}

struct DefaultStreamFence {
    hipEvent_t ev = nullptr;
    bool Wait(hipStream_t s) {
        return !HipFail(hipEventCreateWithFlags(&ev, hipEventDisableTiming)) &&
               !HipFail(hipEventRecord(ev, nullptr)) && !HipFail(hipStreamWaitEvent(s, ev, 0u));
    }
    ~DefaultStreamFence() {
        if (ev) (void)hipEventDestroy(ev);
    }
};

struct StreamSyncGuard {
    hipStream_t s = nullptr;
    bool dirty = false;
    explicit StreamSyncGuard(hipStream_t st) : s(st) {}
    ~StreamSyncGuard() {
        if (dirty && s) (void)hipStreamSynchronize(s);
    }
};

struct BumpAlloc {
    uint8_t *base = nullptr;
    size_t cap = 0u, off = 0u;
    BumpAlloc(uint8_t *p, size_t c) : base(p), cap(c) {}
    void *AllocBytes(size_t b) {
        const size_t al = AlignUp(b == 0u ? kScratchAlign : b);
        if (off > cap || al > cap - off) return nullptr;
        void *out = base + off;
        off += al;
        return out;
    }
    template <typename T>
    T *Alloc(size_t n) {
        size_t b = 0u;
        return MulOvf(n, sizeof(T), &b) ? nullptr : static_cast<T *>(AllocBytes(b));
    }
};

inline bool IsFixedDedupDType(int32_t dt) {
    return (dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_U64) || dt == TENZZA_DTYPE_BOOL ||
           dt == TENZZA_DTYPE_F32 || dt == TENZZA_DTYPE_F64;
}

inline uint32_t FixedBitWidth(int32_t dt) {
    switch (dt) {
    case TENZZA_DTYPE_I8:
    case TENZZA_DTYPE_U8:
    case TENZZA_DTYPE_BOOL: return 8u;
    case TENZZA_DTYPE_I16:
    case TENZZA_DTYPE_U16:  return 16u;
    case TENZZA_DTYPE_I32:
    case TENZZA_DTYPE_U32:
    case TENZZA_DTYPE_F32:  return 32u;
    case TENZZA_DTYPE_I64:
    case TENZZA_DTYPE_U64:
    case TENZZA_DTYPE_F64:  return 64u;
    default:                return 0u;
    }
}

inline DedupKeyView MakeDedupKeyView(const JoinKeyColumnDevice &col) {
    DedupKeyView v{};
    v.data = col.data;
    v.valid_bits = col.valid_bits;
    v.valid_u8 = col.valid_u8;
    v.dtype = col.dtype;
    v.has_nulls = col.has_nulls;
    v.fixed_width = col.fixed_width;
    v.valid_is_u8 = col.valid_is_u8;
    if (col.dtype == TENZZA_DTYPE_F32) {
        v.kind = 10u;
    } else if (col.dtype == TENZZA_DTYPE_F64) {
        v.kind = 11u;
    } else if (col.dtype == TENZZA_DTYPE_I8 || col.dtype == TENZZA_DTYPE_I16 ||
               col.dtype == TENZZA_DTYPE_I32 || col.dtype == TENZZA_DTYPE_I64) {
        const uint8_t w = (col.fixed_width != 0u)
                              ? col.fixed_width
                              : (col.dtype == TENZZA_DTYPE_I8 ? 1u
                                 : (col.dtype == TENZZA_DTYPE_I16 ? 2u
                                    : (col.dtype == TENZZA_DTYPE_I32 ? 4u : 8u)));
        v.kind = (w == 1u) ? 0u : ((w == 2u) ? 1u : ((w == 4u) ? 2u : 3u));
    } else if (col.fixed_width != 0u) {
        v.kind = 9u;
    } else {
        switch (col.dtype) {
        case TENZZA_DTYPE_U8:   v.kind = 4u; break;
        case TENZZA_DTYPE_U16:  v.kind = 5u; break;
        case TENZZA_DTYPE_U32:  v.kind = 6u; break;
        case TENZZA_DTYPE_U64:  v.kind = 7u; break;
        case TENZZA_DTYPE_BOOL: v.kind = 8u; break;
        default:                v.kind = 7u; break;
        }
    }
    return v;
}

inline DedupBloomDev MakeDedupBloom(const TenzzaJoinBloomFilterHandle *bh,
                                    uint32_t num_keys, int32_t dt0) {
    DedupBloomDev b{};
    if (!bh || bh->bloom_fp_pct > 50u) return b;
    b.d_words = static_cast<const uint32_t *>(bh->d_bloom_words);
    b.num_blocks = bh->num_blocks;
    b.build_row_count = bh->build_row_count;
    b.min_i64 = bh->min_i64;
    b.max_i64 = bh->max_i64;
    b.has_zonemap = bh->has_i64_zonemap ? 1u : 0u;
    const bool is_si = (dt0 == TENZZA_DTYPE_I8 || dt0 == TENZZA_DTYPE_I16 ||
                        dt0 == TENZZA_DTYPE_I32 || dt0 == TENZZA_DTYPE_I64);
    b.zm_signed = (b.has_zonemap != 0u && num_keys == 1u && is_si) ? 1u : 0u;
    b.enabled = ((b.d_words != nullptr && b.num_blocks > 0ULL) || b.has_zonemap != 0u) ? 1u : 0u;
    return b;
}

__device__ __forceinline__ uint64_t LoadKeyCanon64(const DedupKeyView &v, uint64_t row) {
    switch (v.kind) {
    case 0u: return static_cast<uint64_t>(static_cast<int64_t>(static_cast<const int8_t *>(v.data)[row]));
    case 1u: return static_cast<uint64_t>(static_cast<int64_t>(static_cast<const int16_t *>(v.data)[row]));
    case 2u: return static_cast<uint64_t>(static_cast<int64_t>(static_cast<const int32_t *>(v.data)[row]));
    case 3u: return static_cast<uint64_t>(static_cast<const int64_t *>(v.data)[row]);
    case 4u: return static_cast<uint64_t>(static_cast<const uint8_t *>(v.data)[row]);
    case 5u: return static_cast<uint64_t>(static_cast<const uint16_t *>(v.data)[row]);
    case 6u: return static_cast<uint64_t>(static_cast<const uint32_t *>(v.data)[row]);
    case 7u: return static_cast<const uint64_t *>(v.data)[row];
    case 8u: return (static_cast<const uint8_t *>(v.data)[row] != 0u) ? 1ULL : 0ULL;
    case 10u:
        return static_cast<uint64_t>(
            tenzza::runtime::semantics::FloatTotalOrderKey(static_cast<const float *>(v.data)[row]));
    case 11u:
        return tenzza::runtime::semantics::DoubleTotalOrderKey(
            static_cast<const double *>(v.data)[row]);
    default: {
        const int64_t sv = ReadSignedNarrowI64(v.data, v.fixed_width, row);
        switch (v.dtype) {
        case TENZZA_DTYPE_U8:   return static_cast<uint64_t>(sv) & 0xFFULL;
        case TENZZA_DTYPE_U16:  return static_cast<uint64_t>(sv) & 0xFFFFULL;
        case TENZZA_DTYPE_U32:  return static_cast<uint64_t>(sv) & 0xFFFFFFFFULL;
        case TENZZA_DTYPE_BOOL: return (sv != 0LL) ? 1ULL : 0ULL;
        default:                return static_cast<uint64_t>(sv);
        }
    }
    }
}

__device__ __forceinline__ bool KeyViewRowValid(const DedupKeyView &v, uint64_t row) {
    if (v.has_nulls == 0u) return true;
    if (v.valid_is_u8 != 0u) return (v.valid_u8 == nullptr) || (v.valid_u8[row] != 0u);
    return RowIsValid(v.valid_bits, row);
}

__device__ __forceinline__ uint64_t ReadKeyCanon64(const DedupKeyView &v, uint64_t row,
                                                   bool &is_null) {
    if (v.has_nulls != 0u && !KeyViewRowValid(v, row)) {
        is_null = true;
        return 0ULL;
    }
    is_null = false;
    return LoadKeyCanon64(v, row);
}

__device__ __forceinline__ uint64_t Hash128(uint64_t k0, uint64_t k1) {
    const uint64_t h = CombineHash64(SplitMix64(k0), SplitMix64(k1));
    return (h == 0ULL) ? 1ULL : h;
}

__device__ __forceinline__ uint64_t BloomHashFixed(uint8_t num_keys, uint64_t k0, uint64_t k1) {
    uint64_t h = CombineHash64(0x243F6A8885A308D3ULL, SplitMix64(k0));
    if (num_keys == 2u) h = CombineHash64(h, SplitMix64(k1));
    return (h == 0ULL) ? 1ULL : h;
}

__device__ __forceinline__ bool DedupBloomPassFixed(const DedupBloomDev &bl, uint8_t num_keys,
                                                    uint64_t k0, uint64_t k1) {
    if (bl.enabled == 0u) return true;
    if (bl.has_zonemap != 0u && bl.build_row_count == 0ULL) return false;
    if (bl.zm_signed != 0u &&
        (static_cast<int64_t>(k0) < bl.min_i64 || static_cast<int64_t>(k0) > bl.max_i64)) {
        return false;
    }
    if (bl.d_words != nullptr && bl.num_blocks > 0ULL) {
        return BloomBlockTest(bl.d_words, bl.num_blocks, BloomHashFixed(num_keys, k0, k1));
    }
    return true;
}

__device__ __forceinline__ uint64_t HashSingleVarcharDedup(const JoinKeyColumnDevice &col,
                                                           uint64_t row, bool &is_null) {
    if (col.str.german_view != nullptr) {
        const auto g = tenzza::string::german::LoadGermanStr16(col.str.german_view, row);
        if (tenzza::string::german::GermanStrIsNull(g)) {
            is_null = true;
            return 0ULL;
        }
        is_null = false;
        const uint64_t h0 =
            CombineHash64(0x243F6A8885A308D3ULL, tenzza::string::german::GermanStrHash64(g));
        return (h0 == 0ULL) ? 1ULL : h0;
    }
    const uint8_t *ptr = nullptr;
    uint32_t len = 0u;
    const uint64_t *syms = nullptr;
    const uint8_t *lens = nullptr;
    bool is_fsst = false;
    bool row_null =
        IsSelfValidatingJoinString(col.str.encoding_kind) ? false : !KeyRowIsValid(col, row);
    if (!row_null) {
        ResolveJoinStringSpan(col.str, row, ptr, len, syms, lens, is_fsst, row_null);
    }
    if (row_null) {
        is_null = true;
        return 0ULL;
    }
    is_null = false;
    return HashSingleVarcharSpanJoin(ptr, len, syms, lens, is_fsst);
}

__device__ __forceinline__ uint32_t NonZeroHash32(uint64_t h) {
    const uint32_t h32 = static_cast<uint32_t>(h);
    return (h32 == 0u) ? 1u : h32;
}

__device__ __forceinline__ uint64_t ReadPacked64AndRaw(
    const DedupKeyView &v0, const DedupKeyView &v1,
    uint64_t m0, uint64_t m1, uint32_t sh0, uint8_t pack_mode,
    uint64_t row, uint64_t &raw0_out, uint64_t &raw1_out, bool &is_null) {
    if (pack_mode == 0u) {
        raw0_out = ReadKeyCanon64(v0, row, is_null);
        raw1_out = 0ULL;
        return raw0_out;
    }
    if (pack_mode == 4u) {
        bool n0 = false, n1 = false;
        const uint64_t a = ReadKeyCanon64(v0, row, n0);
        const uint64_t b = ReadKeyCanon64(v1, row, n1);
        is_null = false;
        raw0_out = a;
        raw1_out = b;
        const uint64_t nb = (n0 ? 2ULL : 0ULL) | (n1 ? 1ULL : 0ULL);
        return ((((n0 ? 0ULL : (a & m0)) << sh0) | (n1 ? 0ULL : (b & m1))) << 2u) | nb;
    }
    bool n0 = false, n1 = false;
    const uint64_t a = ReadKeyCanon64(v0, row, n0);
    if (n0) { is_null = true; raw0_out = 0ULL; raw1_out = 0ULL; return 0ULL; }
    const uint64_t b = ReadKeyCanon64(v1, row, n1);
    if (n1) { is_null = true; raw0_out = 0ULL; raw1_out = 0ULL; return 0ULL; }
    is_null = false;
    raw0_out = a;
    raw1_out = b;
    return ((a & m0) << sh0) | (b & m1);
}

__device__ __forceinline__ uint64_t ReadPacked64(
    const DedupKeyView &v0, const DedupKeyView &v1,
    uint64_t m0, uint64_t m1, uint32_t sh0, uint8_t pack_mode,
    uint64_t row, bool &is_null) {
    uint64_t r0 = 0ULL, r1 = 0ULL;
    return ReadPacked64AndRaw(v0, v1, m0, m1, sh0, pack_mode, row, r0, r1, is_null);
}

__device__ __forceinline__ void ReadKey128(
    const DedupKeyView &v0, const DedupKeyView &v1,
    uint64_t row, uint64_t &out0, uint64_t &out1, bool &is_null) {
    bool n0 = false, n1 = false;
    const uint64_t a = ReadKeyCanon64(v0, row, n0);
    if (n0) { is_null = true; out0 = 0ULL; out1 = 0ULL; return; }
    const uint64_t b = ReadKeyCanon64(v1, row, n1);
    if (n1) { is_null = true; out0 = 0ULL; out1 = 0ULL; return; }
    is_null = false;
    out0 = a;
    out1 = b;
}

__device__ __forceinline__ uint32_t BlockExclScan256(uint32_t v, uint32_t *s, uint32_t &tot) {
    const uint32_t t = threadIdx.x;
    s[t] = v;
    __syncthreads();
    if (t < 16u) {
        const uint32_t base = t << 4u;
        uint32_t sum = 0u;
        #pragma unroll
        for (uint32_t k = 0u; k < 16u; ++k) {
            const uint32_t x = s[base + k];
            s[base + k] = sum;
            sum += x;
        }
        s[kBlockThreads + t] = sum;
    }
    __syncthreads();
    if (t == 0u) {
        uint32_t gsum = 0u;
        #pragma unroll
        for (uint32_t g = 0u; g < 16u; ++g) {
            const uint32_t x = s[kBlockThreads + g];
            s[kBlockThreads + g] = gsum;
            gsum += x;
        }
        s[kBlockThreads + 16u] = gsum;
    }
    __syncthreads();
    tot = s[kBlockThreads + 16u];
    const uint32_t ex = s[t] + s[kBlockThreads + (t >> 4u)];
    __syncthreads();
    return ex;
}

__device__ __forceinline__ uint64_t BlockReduceSum256U64(uint64_t v, uint64_t *s) {
    const uint32_t t = threadIdx.x;
    s[t] = v;
    __syncthreads();
    for (uint32_t st = kBlockThreads >> 1u; st > 0u; st >>= 1u) {
        if (t < st) s[t] += s[t + st];
        __syncthreads();
    }
    const uint64_t out = s[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ uint64_t Pack256BoolTileToBitmask(
    bool bit_val, uint64_t bb, uint64_t probe_rows,
    uint8_t *s_pass, uint8_t *s_packed, uint64_t *d_bits_out) {
    const uint32_t tid = threadIdx.x;
    s_pass[tid] = bit_val ? 1u : 0u;
    __syncthreads();
    if (tid < 32u) {
        const uint32_t bt = tid << 3u;
        uint32_t b = 0u;
        #pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) b |= static_cast<uint32_t>(s_pass[bt + k]) << k;
        s_packed[tid] = static_cast<uint8_t>(b);
    }
    __syncthreads();
    uint64_t pop = 0ULL;
    if (tid < 4u) {
        const uint64_t w_idx = (bb >> 6u) + static_cast<uint64_t>(tid);
        if (w_idx < BitWords(probe_rows)) {
            const uint32_t bb_off = tid << 3u;
            uint64_t word = 0ULL;
            #pragma unroll
            for (uint32_t k = 0u; k < 8u; ++k) {
                word |= static_cast<uint64_t>(s_packed[bb_off + k]) << (k << 3u);
            }
            d_bits_out[w_idx] = word;
            pop = static_cast<uint64_t>(__popcll(static_cast<U64>(word)));
        }
    }
    __syncthreads();
    return pop;
}

// ---------------------------------------------------------------------------
// 1. Single-CTA 4,096-Row Strided Build-Side NDV Sampler (35 KiB SMEM)
// ---------------------------------------------------------------------------

__global__ void SampleBuildNdvKernel(DedupKeyPlan kp, uint64_t build_rows, uint32_t *d_out) {
    __shared__ uint32_t s_ht[kSampleHtCap];
    __shared__ uint32_t s_dist[kBlockThreads];
    __shared__ uint32_t s_valid[kBlockThreads];
    __shared__ uint32_t s_null[kBlockThreads];

    const uint32_t tid = threadIdx.x;
    for (uint32_t i = tid; i < kSampleHtCap; i += kBlockThreads) s_ht[i] = 0u;
    __syncthreads();

    volatile uint32_t *vs_ht = s_ht;
    uint32_t l_dist = 0u, l_valid = 0u, l_null = 0u;
    #pragma unroll 1
    for (uint32_t idx = tid; idx < kSampleRows; idx += kBlockThreads) {
        const uint64_t row = (static_cast<uint64_t>(idx) * build_rows) / kSampleRows;
        bool is_null = false;
        uint64_t h = 0ULL;
        if (kp.pack_mode <= 1u || kp.pack_mode == 4u) {
            const uint64_t k = ReadPacked64(
                kp.bk0, kp.bk1, kp.mask0, kp.mask1, kp.shift0, kp.pack_mode, row, is_null);
            if (!is_null) h = SplitMix64(k);
        } else if (kp.pack_mode == 2u) {
            uint64_t k0 = 0ULL, k1 = 0ULL;
            ReadKey128(kp.bk0, kp.bk1, row, k0, k1, is_null);
            if (!is_null) h = Hash128(k0, k1);
        } else {
            h = HashSingleVarcharDedup(*kp.d_bcol_str, row, is_null);
        }
        if (is_null) {
            ++l_null;
            continue;
        }
        ++l_valid;
        const uint32_t fp = static_cast<uint32_t>(h ^ (h >> 32u)) | 1u;
        uint32_t p = fp & kSampleHtMask;
        #pragma unroll 1
        for (uint32_t step = 0u; step < 64u; ++step) {
            const uint32_t cur = vs_ht[p];
            if (cur == fp) break;
            if (cur == 0u) {
                const uint32_t old = atomicCAS(&s_ht[p], 0u, fp);
                if (old == 0u) { ++l_dist; break; }
                if (old == fp) break;
            }
            p = (p + 1u) & kSampleHtMask;
        }
    }

    s_dist[tid] = l_dist;
    s_valid[tid] = l_valid;
    s_null[tid] = l_null;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) {
            s_dist[tid] += s_dist[tid + s];
            s_valid[tid] += s_valid[tid + s];
            s_null[tid] += s_null[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0u) {
        d_out[0] = s_dist[0];
        d_out[1] = s_valid[0];
        d_out[2] = s_null[0];
    }
}

// ---------------------------------------------------------------------------
// 2. Tier 1: Single-Table L2 Deduplicated Hash Set (kKeyMode: 0=64b, 1=128b, 2=VARCHAR)
//    d_meta: [0]=unique_cnt, [1]=overflow, [2]=has_zero_key, [3]=build_has_null
// ---------------------------------------------------------------------------

template <int kKeyMode>
__global__ void BuildDedupHashSetKernel(DedupKeyPlan kp, uint64_t build_rows,
                                        uint64_t *d_ht, uint64_t ht_mask,
                                        uint32_t max_unique, uint32_t *d_meta) {
    __shared__ uint64_t s_filt[kSmemFiltCap];
    __shared__ uint32_t s_flags; // bit0=has_zero, bit1=has_null

    const uint32_t tid = threadIdx.x;
    for (uint32_t i = tid; i < kSmemFiltCap; i += kBlockThreads) s_filt[i] = 0ULL;
    if (tid == 0u) s_flags = 0u;
    __syncthreads();

    volatile uint64_t *vs_filt = s_filt;
    volatile uint32_t *vs_flags = &s_flags;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;

    for (uint64_t b = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + tid; b < build_rows;
         b += stride) {
        bool is_null = false;
        uint64_t key = 0ULL, k0 = 0ULL, k1 = 0ULL, h = 0ULL;
        if constexpr (kKeyMode == 0) {
            key = ReadPacked64(
                kp.bk0, kp.bk1, kp.mask0, kp.mask1, kp.shift0, kp.pack_mode, b, is_null);
            if (is_null) {
                if ((*vs_flags & 2u) == 0u) atomicOr(&s_flags, 2u);
                continue;
            }
            if (key == 0ULL) {
                if ((*vs_flags & 1u) == 0u) atomicOr(&s_flags, 1u);
                continue;
            }
            h = SplitMix64(key);
        } else if constexpr (kKeyMode == 1) {
            ReadKey128(kp.bk0, kp.bk1, b, k0, k1, is_null);
            if (is_null) {
                if ((*vs_flags & 2u) == 0u) atomicOr(&s_flags, 2u);
                continue;
            }
            if (k0 == 0ULL && k1 == 0ULL) {
                if ((*vs_flags & 1u) == 0u) atomicOr(&s_flags, 1u);
                continue;
            }
            h = Hash128(k0, k1);
        } else {
            h = HashSingleVarcharDedup(*kp.d_bcol_str, b, is_null);
            if (is_null) {
                if ((*vs_flags & 2u) == 0u) atomicOr(&s_flags, 2u);
                continue;
            }
        }

        const uint32_t tag32 = static_cast<uint32_t>(h >> 32u);
        const U64 claim = (kKeyMode == 0)
            ? static_cast<U64>(key)
            : ((static_cast<U64>(tag32) << 32u) | static_cast<U64>(static_cast<uint32_t>(b) + 1u));

        uint32_t sp = static_cast<uint32_t>(h) & kSmemFiltMask;
        bool smem_hit = false;
        #pragma unroll 1
        for (uint32_t s = 0u; s < kSmemFiltSteps; ++s) {
            U64 sv = static_cast<U64>(vs_filt[sp]);
            if constexpr (kKeyMode == 0) {
                if (sv == claim) { smem_hit = true; break; }
                if (sv == 0ULL) {
                    const U64 old = atomicCAS(reinterpret_cast<U64 *>(&s_filt[sp]), 0ULL, claim);
                    if (old == claim) smem_hit = true;
                    if (old == 0ULL || old == claim) break;
                }
            } else {
                if (sv == 0ULL) {
                    const U64 old = atomicCAS(reinterpret_cast<U64 *>(&s_filt[sp]), 0ULL, claim);
                    if (old == 0ULL) break;
                    sv = old;
                }
                if (static_cast<uint32_t>(sv >> 32u) == tag32) {
                    const uint32_t rep = static_cast<uint32_t>(sv) - 1u;
                    const bool eq = (kKeyMode == 2)
                        ? StringsEqualExact(kp.d_bcol_str->str, rep, kp.d_bcol_str->str, b)
                        : (LoadKeyCanon64(kp.bk0, rep) == k0 && LoadKeyCanon64(kp.bk1, rep) == k1);
                    if (eq) { smem_hit = true; break; }
                }
            }
            sp = (sp + 1u) & kSmemFiltMask;
        }
        if (smem_hit) continue;

        if (__hip_atomic_load(&d_meta[1], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != 0u) break;
        uint64_t pos = h & ht_mask;
        bool placed = false;
        #pragma unroll 1
        for (uint32_t step = 0u; step < kMaxGlobalProbe; ++step) {
            U64 cur = __hip_atomic_load(
                reinterpret_cast<const U64 *>(&d_ht[pos]), __ATOMIC_RELAXED,
                __HIP_MEMORY_SCOPE_AGENT);
            if constexpr (kKeyMode == 0) {
                if (cur == claim) { placed = true; break; }
                if (cur == 0ULL) {
                    const U64 old = atomicCAS(reinterpret_cast<U64 *>(&d_ht[pos]), 0ULL, claim);
                    if (old == 0ULL) {
                        const uint32_t cnt = atomicAdd(&d_meta[0], 1u) + 1u;
                        if (cnt > max_unique) atomicOr(&d_meta[1], 1u);
                        placed = true;
                        break;
                    }
                    if (old == claim) { placed = true; break; }
                }
            } else {
                if (cur == 0ULL) {
                    const U64 old = atomicCAS(reinterpret_cast<U64 *>(&d_ht[pos]), 0ULL, claim);
                    if (old == 0ULL) {
                        const uint32_t cnt = atomicAdd(&d_meta[0], 1u) + 1u;
                        if (cnt > max_unique) atomicOr(&d_meta[1], 1u);
                        placed = true;
                        break;
                    }
                    cur = old;
                }
                if (static_cast<uint32_t>(cur >> 32u) == tag32) {
                    const uint32_t rep = static_cast<uint32_t>(cur) - 1u;
                    const bool eq = (kKeyMode == 2)
                        ? StringsEqualExact(kp.d_bcol_str->str, rep, kp.d_bcol_str->str, b)
                        : (LoadKeyCanon64(kp.bk0, rep) == k0 && LoadKeyCanon64(kp.bk1, rep) == k1);
                    if (eq) { placed = true; break; }
                }
            }
            pos = (pos + 1ULL) & ht_mask;
        }
        if (!placed) atomicOr(&d_meta[1], 1u);
    }

    __syncthreads();
    if (tid == 0u) {
        const uint32_t fl = s_flags;
        if ((fl & 1u) != 0u && d_meta[2] == 0u) atomicOr(&d_meta[2], 1u);
        if ((fl & 2u) != 0u && d_meta[3] == 0u) atomicOr(&d_meta[3], 1u);
    }
}

__global__ void FinalizeDedup128Kernel(DedupKeyPlan kp, const uint64_t *d_ht_idx,
                                       uint64_t ht_cap, DedupSlot128 *d_slots128) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         i < ht_cap; i += stride) {
        const uint64_t packed = d_ht_idx[i];
        if (packed == 0ULL) {
            d_slots128[i] = DedupSlot128{0ULL, 0ULL};
        } else {
            const uint32_t rep = static_cast<uint32_t>(packed) - 1u;
            d_slots128[i] =
                DedupSlot128{LoadKeyCanon64(kp.bk0, rep), LoadKeyCanon64(kp.bk1, rep)};
        }
    }
}

__device__ __forceinline__ bool LookupDedup64(const uint64_t *d_ht, uint64_t ht_mask,
                                              uint8_t has_zero, uint64_t key) {
    if (key == 0ULL) return has_zero != 0u;
    uint64_t pos = SplitMix64(key) & ht_mask;
    #pragma unroll 1
    for (uint32_t step = 0u; step < kMaxGlobalProbe; ++step) {
        const uint64_t cur = d_ht[pos];
        if (cur == 0ULL) return false;
        if (cur == key) return true;
        pos = (pos + 1ULL) & ht_mask;
    }
    return false;
}

__device__ __forceinline__ bool LookupDedup128(const DedupSlot128 *d_slots, uint64_t ht_mask,
                                               uint8_t has_zero, uint64_t k0, uint64_t k1) {
    if (k0 == 0ULL && k1 == 0ULL) return has_zero != 0u;
    uint64_t pos = Hash128(k0, k1) & ht_mask;
    #pragma unroll 1
    for (uint32_t step = 0u; step < kMaxGlobalProbe; ++step) {
        const DedupSlot128 sl = d_slots[pos];
        if (sl.k0 == 0ULL && sl.k1 == 0ULL) return false;
        if (sl.k0 == k0 && sl.k1 == k1) return true;
        pos = (pos + 1ULL) & ht_mask;
    }
    return false;
}

__device__ __forceinline__ bool LookupDedupVarchar(const DedupKeyPlan &kp, const uint64_t *d_ht_idx,
                                                   uint64_t ht_mask, uint64_t h, uint64_t prow) {
    const uint32_t tag32 = static_cast<uint32_t>(h >> 32u);
    uint64_t pos = h & ht_mask;
    #pragma unroll 1
    for (uint32_t step = 0u; step < kMaxGlobalProbe; ++step) {
        const uint64_t cur = d_ht_idx[pos];
        if (cur == 0ULL) return false;
        if (static_cast<uint32_t>(cur >> 32u) == tag32) {
            const uint32_t rep = static_cast<uint32_t>(cur) - 1u;
            if (StringsEqualExact(kp.d_bcol_str->str, rep, kp.d_pcol_str->str, prow)) return true;
        }
        pos = (pos + 1ULL) & ht_mask;
    }
    return false;
}

// kKeyMode: 0=64b inline, 1=128b, 2=VARCHAR; kOutMode: 0=BITMASK, 1=ROW_ID, 2=MARK, 3=COUNT_ONLY
template <int kKeyMode, int kOutMode>
__global__ void ProbeDedupHashSetKernel(
    DedupKeyPlan kp, const uint64_t *d_ht64, const DedupSlot128 *d_ht128,
    uint64_t ht_mask, uint8_t has_zero, uint8_t b_has_null, int32_t join_kind,
    DedupBloomDev bl, uint64_t probe_rows, uint64_t max_cap, const uint64_t *d_probe_fmask,
    uint64_t *d_bitmask_out, int32_t *d_probe_out, int32_t *d_build_out,
    uint8_t *d_mark_vals, uint64_t *d_mark_valid, U64 *d_out_cnt, U64 *d_pruned_cnt,
    const volatile uint32_t *d_abort_flag) {
    __shared__ uint8_t s_pass[(kOutMode == 1 || kOutMode == 3) ? 1u : kBlockThreads];
    __shared__ uint8_t s_packed[(kOutMode == 1 || kOutMode == 3) ? 1u : 32u];
    __shared__ uint64_t s_red[kBlockThreads];
    __shared__ uint32_t s_scan[(kOutMode == 1) ? kBlockScanSmemLen : 1u];
    __shared__ uint64_t s_base;
    __shared__ uint32_t s_aborted;

    const uint32_t tid = threadIdx.x;
    const uint64_t alim = ((probe_rows + kBlockThreads - 1ULL) / kBlockThreads) * kBlockThreads;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    const bool is_semi = (join_kind == TENZZA_JOIN_SEMI);
    uint64_t my_out_cnt = 0ULL;
    uint64_t my_pruned_cnt = 0ULL;
    uint32_t cancel_iter = 0u;

    for (uint64_t bb = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; bb < alim;
         bb += block_stride, ++cancel_iter) {
        if (d_abort_flag != nullptr && cancel_iter > 0u && (cancel_iter & 255u) == 0u) {
            if (tid == 0u) {
                s_aborted = tenzza::runtime::DeviceCancelFlagTripped(d_abort_flag) ? 1u : 0u;
            }
            __syncthreads();
            if (s_aborted != 0u) return;
        }
        const uint64_t p = bb + tid;
        const bool in_range = (p < probe_rows);
        const bool row_alive =
            in_range && (d_probe_fmask == nullptr || RowIsValid(d_probe_fmask, p));

        bool matched = false;
        bool p_is_null = false;
        if (row_alive) {
            if constexpr (kKeyMode == 0) {
                uint64_t raw0 = 0ULL, raw1 = 0ULL;
                const uint64_t key = ReadPacked64AndRaw(
                    kp.pk0, kp.pk1, kp.mask0, kp.mask1, kp.shift0, kp.pack_mode,
                    p, raw0, raw1, p_is_null);
                if (p_is_null) {
                    if (kp.ndf_mode == 1u) matched = (b_has_null != 0u);
                } else {
                    if (bl.zm_signed != 0u &&
                        (static_cast<int64_t>(raw0) < bl.min_i64 ||
                         static_cast<int64_t>(raw0) > bl.max_i64)) {
                        ++my_pruned_cnt;
                    } else {
                        matched = LookupDedup64(d_ht64, ht_mask, has_zero, key);
                    }
                }
            } else if constexpr (kKeyMode == 1) {
                uint64_t k0 = 0ULL, k1 = 0ULL;
                ReadKey128(kp.pk0, kp.pk1, p, k0, k1, p_is_null);
                if (!p_is_null) matched = LookupDedup128(d_ht128, ht_mask, has_zero, k0, k1);
            } else {
                const uint64_t h = HashSingleVarcharDedup(*kp.d_pcol_str, p, p_is_null);
                if (p_is_null) {
                    if (kp.ndf_mode == 1u) matched = (b_has_null != 0u);
                } else {
                    matched = LookupDedupVarchar(kp, d_ht64, ht_mask, h, p);
                }
            }
        }

        if constexpr (kOutMode == 0) {
            const bool keep = row_alive && (is_semi ? matched : !matched);
            my_out_cnt +=
                Pack256BoolTileToBitmask(keep, bb, probe_rows, s_pass, s_packed, d_bitmask_out);
        } else if constexpr (kOutMode == 3) {
            if (row_alive && (is_semi ? matched : !matched)) ++my_out_cnt;
        } else if constexpr (kOutMode == 1) {
            const bool keep = row_alive && (is_semi ? matched : !matched);
            uint32_t bt = 0u;
            const uint32_t mo = BlockExclScan256(keep ? 1u : 0u, s_scan, bt);
            if (tid == 0u) s_base = bt ? static_cast<uint64_t>(atomicAdd(d_out_cnt, bt)) : 0ULL;
            __syncthreads();
            if (keep && s_base + mo < max_cap) {
                d_probe_out[s_base + mo] = static_cast<int32_t>(p);
                if (d_build_out != nullptr) d_build_out[s_base + mo] = -1;
            }
            __syncthreads();
        } else {
            bool mark_valid = false;
            if (in_range) {
                if (row_alive) {
                    d_mark_vals[p] = matched ? 1u : 0u;
                    mark_valid = (kp.ndf_mode != 0u)
                                     ? true
                                     : (matched || !(p_is_null || (b_has_null != 0u)));
                } else {
                    d_mark_vals[p] = 0u;
                    mark_valid = false;
                }
            }
            if (d_mark_valid != nullptr) {
                (void)Pack256BoolTileToBitmask(
                    mark_valid, bb, probe_rows, s_pass, s_packed, d_mark_valid);
            }
        }
    }

    if constexpr (kOutMode == 0 || kOutMode == 3) {
        const uint64_t bm = BlockReduceSum256U64(my_out_cnt, s_red);
        if (tid == 0u && bm > 0ULL) atomicAdd(d_out_cnt, static_cast<U64>(bm));
    }
    if (d_pruned_cnt != nullptr) {
        const uint64_t bp = BlockReduceSum256U64(my_pruned_cnt, s_red);
        if (tid == 0u && bp > 0ULL) atomicAdd(d_pruned_cnt, static_cast<U64>(bp));
    }
}

inline bool WriteCountOnlyAggResult(const TenzzaJoinPlanDesc *plan,
                                    TenzzaJoinResultDesc *result_inout,
                                    uint64_t count_val,
                                    hipStream_t st) {
    const TenzzaAggPlanDesc *ap = plan->chained_agg_plan_or_null;
    TenzzaAggResultDesc *ar = result_inout->chained_agg_result_or_null;
    if (!ap || !ar || !ar->out_agg_cols || ap->num_aggs == 0u) return false;
    const uint64_t valid_one = 1ULL;
    for (uint32_t a = 0u; a < ap->num_aggs; ++a) {
        TenzzaColumnView &oac = ar->out_agg_cols[a];
        if (!oac.d_data) return false;
        if (HipFail(hipMemcpyAsync(oac.d_data, &count_val, sizeof(uint64_t),
                                   hipMemcpyHostToDevice, st))) {
            return false;
        }
        if (oac.d_valid_bits != nullptr &&
            HipFail(hipMemcpyAsync(oac.d_valid_bits, &valid_one, sizeof(uint64_t),
                                   hipMemcpyHostToDevice, st))) {
            return false;
        }
        oac.row_count = 1ULL;
        oac.has_nulls = 0u;
    }
    if (HipFail(hipStreamSynchronize(st))) return false;
    ar->out_num_groups = 1ULL;
    ar->executed_variant = TENZZA_AGG_VARIANT_A0_TREE_RLE;
    ar->spill_triggered = 0u;
    ar->partitions_processed = 1u;
    return true;
}

template <int kKeyMode>
inline void LaunchTier1ProbeKM(
    int out_mode, uint32_t pgrid, hipStream_t st, DedupKeyPlan kp,
    const uint64_t *d_ht64, const DedupSlot128 *d_ht128, uint64_t ht_mask,
    uint8_t has_zero, uint8_t b_has_null, int32_t jk, DedupBloomDev bl,
    uint64_t probe_rows, uint64_t max_cap, const uint64_t *d_probe_fmask,
    uint64_t *d_bm, int32_t *d_po, int32_t *d_bo, uint8_t *d_mv, uint64_t *d_mvb,
    U64 *d_u64, const volatile uint32_t *d_abort) {
    const uint64_t *ht64_arg = (kKeyMode == 1) ? nullptr : d_ht64;
    const DedupSlot128 *ht128_arg = (kKeyMode == 1) ? d_ht128 : nullptr;
    if (out_mode == 0) {
        ProbeDedupHashSetKernel<kKeyMode, 0><<<pgrid, kBlockThreads, 0, st>>>(
            kp, ht64_arg, ht128_arg, ht_mask, has_zero, b_has_null, jk, bl, probe_rows, max_cap,
            d_probe_fmask, d_bm, nullptr, nullptr, nullptr, nullptr, d_u64, d_u64 + 1u, d_abort);
    } else if (out_mode == 3) {
        ProbeDedupHashSetKernel<kKeyMode, 3><<<pgrid, kBlockThreads, 0, st>>>(
            kp, ht64_arg, ht128_arg, ht_mask, has_zero, b_has_null, jk, bl, probe_rows, max_cap,
            d_probe_fmask, nullptr, nullptr, nullptr, nullptr, nullptr, d_u64, d_u64 + 1u, d_abort);
    } else if (out_mode == 2) {
        ProbeDedupHashSetKernel<kKeyMode, 2><<<pgrid, kBlockThreads, 0, st>>>(
            kp, ht64_arg, ht128_arg, ht_mask, has_zero, b_has_null, jk, bl, probe_rows, max_cap,
            d_probe_fmask, nullptr, nullptr, nullptr, d_mv, d_mvb, d_u64, d_u64 + 1u, d_abort);
    } else {
        ProbeDedupHashSetKernel<kKeyMode, 1><<<pgrid, kBlockThreads, 0, st>>>(
            kp, ht64_arg, ht128_arg, ht_mask, has_zero, b_has_null, jk, bl, probe_rows, max_cap,
            d_probe_fmask, nullptr, d_po, d_bo, nullptr, nullptr, d_u64, d_u64 + 1u, d_abort);
    }
}


#include "ops/join/join_semi_dedup_partitioned.hpp"

} // namespace

bool TryExecuteSemiDedupHashSet(
    const TenzzaJoinPlanDesc *plan,
    int32_t executed_variant,
    uint64_t build_rows,
    uint64_t probe_rows,
    uint64_t max_cap,
    const JoinKeyColumnDevice *h_bkeys,
    const JoinKeyColumnDevice *h_pkeys,
    uint32_t num_keys,
    const uint64_t *d_probe_fmask,
    bool bitmask_out,
    TenzzaJoinResultDesc *result_inout,
    int32_t device_id,
    int32_t *status_out) {
    if (!plan || !h_bkeys || !h_pkeys || !result_inout || !status_out) return false;
    const int32_t jk = plan->join_kind;
    if (jk != TENZZA_JOIN_SEMI && jk != TENZZA_JOIN_ANTI && jk != TENZZA_JOIN_MARK) return false;
    if (plan->residual_expr_or_null != nullptr) return false;
    const bool count_only = (plan->enable_zero_mat_agg_sink != 0u);
    if (count_only) {
        if (bitmask_out || (jk != TENZZA_JOIN_SEMI && jk != TENZZA_JOIN_ANTI)) return false;
        const TenzzaAggPlanDesc *ap = plan->chained_agg_plan_or_null;
        const TenzzaAggResultDesc *ar = result_inout->chained_agg_result_or_null;
        if (!ap || !ar || ap->num_keys != 0u || ap->num_aggs == 0u || !ap->aggs ||
            !ar->out_agg_cols) {
            return false;
        }
        for (uint32_t a = 0u; a < ap->num_aggs; ++a) {
            if (ap->aggs[a].agg_op != TENZZA_AGG_OP_COUNT_STAR || ap->aggs[a].has_filter_mask != 0u) {
                return false;
            }
            const int32_t odt = ar->out_agg_cols[a].dtype;
            if ((odt != TENZZA_DTYPE_I64 && odt != TENZZA_DTYPE_U64) || !ar->out_agg_cols[a].d_data) {
                return false;
            }
        }
    }
    if (build_rows < kMinBuildRowsForDedup || probe_rows == 0ULL) return false;
    if (build_rows > static_cast<uint64_t>(INT32_MAX) ||
        probe_rows > static_cast<uint64_t>(INT32_MAX)) return false;
    if (num_keys == 0u || num_keys > 2u) return false;
    if (!count_only && jk == TENZZA_JOIN_SEMI && !bitmask_out &&
        result_inout->d_build_row_ids_out != nullptr) {
        return false;
    }

    for (uint32_t k = 0u; k < num_keys; ++k) {
        if (h_bkeys[k].dtype != h_pkeys[k].dtype) {
            return false;
        }
    }

    const bool ndf0 = (h_bkeys[0].is_not_distinct_from != 0u) ||
                      (h_pkeys[0].is_not_distinct_from != 0u) ||
                      ((plan->is_not_distinct_from_mask & 1u) != 0u);
    const bool ndf1 = (num_keys == 2u) &&
                      ((h_bkeys[1].is_not_distinct_from != 0u) ||
                       (h_pkeys[1].is_not_distinct_from != 0u) ||
                       ((plan->is_not_distinct_from_mask & 2u) != 0u));

    const bool is_varchar = (num_keys == 1u && h_bkeys[0].dtype == TENZZA_DTYPE_VARCHAR);
    if (!is_varchar) {
        for (uint32_t k = 0u; k < num_keys; ++k) {
            if (!IsFixedDedupDType(h_bkeys[k].dtype)) return false;
        }
    }

    DedupKeyPlan kp{};
    kp.num_keys = static_cast<uint8_t>(num_keys);
    bool disable_bloom = false;
    if (is_varchar) {
        kp.pack_mode = 3u;
        kp.ndf_mode = ndf0 ? 1u : 0u;
    } else {
        kp.bk0 = MakeDedupKeyView(h_bkeys[0]);
        kp.pk0 = MakeDedupKeyView(h_pkeys[0]);
        if (num_keys == 1u) {
            kp.pack_mode = 0u;
            kp.ndf_mode = ndf0 ? 1u : 0u;
        } else {
            kp.bk1 = MakeDedupKeyView(h_bkeys[1]);
            kp.pk1 = MakeDedupKeyView(h_pkeys[1]);
            const uint32_t w0 = FixedBitWidth(h_bkeys[0].dtype);
            const uint32_t w1 = FixedBitWidth(h_bkeys[1].dtype);
            if (w0 == 0u || w1 == 0u) return false;
            const bool any_ndf = ndf0 || ndf1;
            const bool any_ndf_nulls =
                (ndf0 && (h_bkeys[0].has_nulls != 0u || h_pkeys[0].has_nulls != 0u)) ||
                (ndf1 && (h_bkeys[1].has_nulls != 0u || h_pkeys[1].has_nulls != 0u));
            if (any_ndf && any_ndf_nulls) {
                if (ndf0 && ndf1 && (w0 + w1 <= 62u)) {
                    kp.pack_mode = 4u;
                    kp.ndf_mode = 2u;
                    kp.mask0 = (1ULL << w0) - 1ULL;
                    kp.mask1 = (1ULL << w1) - 1ULL;
                    kp.shift0 = w1;
                    disable_bloom = true;
                } else {
                    return false;
                }
            } else {
                if (any_ndf && jk == TENZZA_JOIN_MARK && !(ndf0 && ndf1)) return false;
                kp.ndf_mode = (ndf0 && ndf1) ? 2u : 0u;
                if (w0 + w1 <= 64u) {
                    kp.pack_mode = 1u;
                    kp.mask0 = (w0 == 64u) ? ~0ULL : ((1ULL << w0) - 1ULL);
                    kp.mask1 = (w1 == 64u) ? ~0ULL : ((1ULL << w1) - 1ULL);
                    kp.shift0 = w1;
                } else {
                    kp.pack_mode = 2u;
                }
            }
        }
    }

    if (jk == TENZZA_JOIN_MARK && !result_inout->d_mark_values_out) {
        *status_out = TENZZA_JOIN_ERR_INVALID_ARG;
        return true;
    }
    if (bitmask_out && !result_inout->d_mark_valid_bits_out) {
        *status_out = TENZZA_JOIN_ERR_INVALID_ARG;
        return true;
    }
    if (!count_only && !bitmask_out && jk != TENZZA_JOIN_MARK && max_cap > 0ULL &&
        !result_inout->d_probe_row_ids_out) {
        *status_out = TENZZA_JOIN_ERR_INVALID_ARG;
        return true;
    }
    if (tenzza::runtime::IsActiveThreadCancelled()) {
        *status_out = TENZZA_ERR_CANCELLED;
        return true;
    }

    const int key_mode = (kp.pack_mode <= 1u || kp.pack_mode == 4u) ? 0 : ((kp.pack_mode == 2u) ? 1 : 2);
    const int out_mode = count_only ? 3 : (bitmask_out ? 0 : ((jk == TENZZA_JOIN_MARK) ? 2 : 1));
    const DedupBloomDev bl =
        disable_bloom ? DedupBloomDev{} : MakeDedupBloom(plan->bloom_pushdown_or_null, num_keys, h_bkeys[0].dtype);
    const bool is_128 = (key_mode == 1);

    size_t max_need = kScratchAlign * 4u;
    if (is_varchar && !AddAligned(max_need, 2u, sizeof(JoinKeyColumnDevice))) return false;
    if (!AddAligned(max_need, kMaxHtCap, sizeof(uint64_t)) ||
        (is_128 && !AddAligned(max_need, kMaxHtCap, sizeof(DedupSlot128)))) {
        return false;
    }
    if (plan->vram_budget_bytes > 0ULL && max_need > plan->vram_budget_bytes) return false;

    uint64_t est_ndv = 64ULL;
    bool try_tier1 = true;

    // Step 1: Sample build NDV (4,096 strided rows) and try Tier 1 single-table L2 dedup HT.
    {
        DefaultStreamFence fence;
        auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(
            LaneFor(max_need), max_need, device_id);
        if (!sc || !sc.Ensure(max_need, 64u, device_id)) return false;
        hipStream_t st = sc.stream();
        StreamSyncGuard guard(st);
        if (!fence.Wait(st)) return false;
        guard.dirty = true;

        BumpAlloc ba(sc.d_base(), sc.d_cap());
        auto *d_ctrl = ba.Alloc<uint32_t>(8u);
        auto *d_u64 = ba.Alloc<U64>(2u);
        if (!d_ctrl || !d_u64) return false;

        if (is_varchar) {
            auto *d_str_cols = ba.Alloc<JoinKeyColumnDevice>(2u);
            if (!d_str_cols ||
                !H2DAsync(&d_str_cols[0], &h_bkeys[0], 1u, st) ||
                !H2DAsync(&d_str_cols[1], &h_pkeys[0], 1u, st)) {
                return false;
            }
            kp.d_bcol_str = &d_str_cols[0];
            kp.d_pcol_str = &d_str_cols[1];
        }

        SampleBuildNdvKernel<<<1u, kBlockThreads, 0, st>>>(kp, build_rows, d_ctrl);
        auto *h_ctrl = reinterpret_cast<uint32_t *>(sc.h_meta());
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(h_ctrl, d_ctrl, sizeof(uint32_t) * 3u,
                                   hipMemcpyDeviceToHost, st)) ||
            HipFail(hipStreamSynchronize(st))) {
            guard.dirty = false;
            return false;
        }
        const uint32_t samp_dist = h_ctrl[0];
        const uint32_t samp_valid = h_ctrl[1];

        if (samp_valid > 0u) {
            const double ratio = static_cast<double>(samp_dist) / static_cast<double>(samp_valid);
            if (samp_valid >= 256u && ratio >= 0.972) {
                est_ndv = build_rows;
                try_tier1 = false;
            } else {
                if (ratio <= 0.5) {
                    est_ndv = static_cast<uint64_t>(samp_dist) * 2ULL;
                } else {
                    const double denom = std::max(0.02, 2.0 * (1.0 - ratio));
                    est_ndv = static_cast<uint64_t>(static_cast<double>(samp_valid) / denom);
                }
                est_ndv = std::min<uint64_t>(std::max<uint64_t>(est_ndv, samp_dist), build_rows);
                if (est_ndv > (kMaxHtCap * 6ULL) / 10ULL) try_tier1 = false;
            }
        }

        if (try_tier1) {
            uint64_t ht_cap = NextPow2Capped(std::max<uint64_t>(kMinHtCap, est_ndv * 4ULL), kMinHtCap);
            if (ht_cap > kMaxHtCap) ht_cap = kMaxHtCap;
            const uint64_t ht_mask = ht_cap - 1ULL;
            const uint32_t max_unique = static_cast<uint32_t>((ht_cap * 7ULL) / 10ULL);

            auto *d_ht64 = ba.Alloc<uint64_t>(static_cast<size_t>(ht_cap));
            auto *d_ht128 = is_128 ? ba.Alloc<DedupSlot128>(static_cast<size_t>(ht_cap)) : nullptr;
            if (!d_ht64 || (is_128 && !d_ht128)) {
                guard.dirty = false;
                return false;
            }

            uint32_t *d_bmeta = d_ctrl + 4u;
            if (!ZeroAsync(d_ht64, static_cast<size_t>(ht_cap), st) ||
                !ZeroAsync(d_bmeta, 4u, st) || !ZeroAsync(d_u64, 2u, st)) {
                return false;
            }

            const auto &prof = tenzza::runtime::hw::GetGpuDeviceProfile(device_id);
            const uint32_t max_persist_grid = std::max<uint32_t>(1u, prof.multiprocessor_count * 8u);
            const uint32_t bgrid = std::min<uint32_t>(GridFor(build_rows), max_persist_grid);
            if (key_mode == 0) {
                BuildDedupHashSetKernel<0><<<bgrid, kBlockThreads, 0, st>>>(
                    kp, build_rows, d_ht64, ht_mask, max_unique, d_bmeta);
            } else if (key_mode == 1) {
                BuildDedupHashSetKernel<1><<<bgrid, kBlockThreads, 0, st>>>(
                    kp, build_rows, d_ht64, ht_mask, max_unique, d_bmeta);
            } else {
                BuildDedupHashSetKernel<2><<<bgrid, kBlockThreads, 0, st>>>(
                    kp, build_rows, d_ht64, ht_mask, max_unique, d_bmeta);
            }
            if (HipFail(hipGetLastError()) ||
                HipFail(hipMemcpyAsync(h_ctrl, d_bmeta, sizeof(uint32_t) * 4u,
                                       hipMemcpyDeviceToHost, st)) ||
                HipFail(hipStreamSynchronize(st))) {
                guard.dirty = false;
                return false;
            }

            if (h_ctrl[1] == 0u) {
                const uint32_t unique_cnt = h_ctrl[0];
                const uint8_t has_zero = (h_ctrl[2] != 0u) ? 1u : 0u;
                const uint8_t b_has_null = (h_ctrl[3] != 0u) ? 1u : 0u;

                if (is_128) {
                    FinalizeDedup128Kernel<<<GridFor(ht_cap), kBlockThreads, 0, st>>>(
                        kp, d_ht64, ht_cap, d_ht128);
                    if (HipFail(hipGetLastError())) {
                        *status_out = TENZZA_JOIN_ERR_KERNEL_LAUNCH;
                        return true;
                    }
                }

                const uint32_t pgrid = std::min<uint32_t>(GridFor(probe_rows), max_persist_grid);
                const volatile uint32_t *d_abort = tenzza::runtime::GetActiveThreadCancelFlag();
                uint64_t *d_bm_out = bitmask_out ? result_inout->d_mark_valid_bits_out : nullptr;
                int32_t *d_p_out = (!bitmask_out && jk != TENZZA_JOIN_MARK)
                                       ? result_inout->d_probe_row_ids_out
                                       : nullptr;
                int32_t *d_b_out = (!bitmask_out && jk == TENZZA_JOIN_ANTI)
                                       ? result_inout->d_build_row_ids_out
                                       : nullptr;
                uint8_t *d_m_vals =
                    (jk == TENZZA_JOIN_MARK) ? result_inout->d_mark_values_out : nullptr;
                uint64_t *d_m_valid =
                    (jk == TENZZA_JOIN_MARK) ? result_inout->d_mark_valid_bits_out : nullptr;

                if (key_mode == 0) {
                    LaunchTier1ProbeKM<0>(out_mode, pgrid, st, kp, d_ht64, d_ht128, ht_mask,
                                          has_zero, b_has_null, jk, bl, probe_rows, max_cap,
                                          d_probe_fmask, d_bm_out, d_p_out, d_b_out, d_m_vals,
                                          d_m_valid, d_u64, d_abort);
                } else if (key_mode == 1) {
                    LaunchTier1ProbeKM<1>(out_mode, pgrid, st, kp, d_ht64, d_ht128, ht_mask,
                                          has_zero, b_has_null, jk, bl, probe_rows, max_cap,
                                          d_probe_fmask, d_bm_out, d_p_out, d_b_out, d_m_vals,
                                          d_m_valid, d_u64, d_abort);
                } else {
                    LaunchTier1ProbeKM<2>(out_mode, pgrid, st, kp, d_ht64, d_ht128, ht_mask,
                                          has_zero, b_has_null, jk, bl, probe_rows, max_cap,
                                          d_probe_fmask, d_bm_out, d_p_out, d_b_out, d_m_vals,
                                          d_m_valid, d_u64, d_abort);
                }

                auto *h_u64 = reinterpret_cast<U64 *>(sc.h_meta());
                h_u64[0] = 0ULL;
                h_u64[1] = 0ULL;
                if (HipFail(hipGetLastError()) ||
                    HipFail(hipMemcpyAsync(h_u64, d_u64, sizeof(U64) * 2u,
                                           hipMemcpyDeviceToHost, st)) ||
                    HipFail(hipStreamSynchronize(st))) {
                    *status_out = TENZZA_JOIN_ERR_KERNEL_LAUNCH;
                    return true;
                }
                if (count_only) {
                    if (!WriteCountOnlyAggResult(plan, result_inout, static_cast<uint64_t>(h_u64[0]), st)) {
                        *status_out = TENZZA_JOIN_ERR_KERNEL_LAUNCH;
                        return true;
                    }
                }
                guard.dirty = false;
                if (tenzza::runtime::IsActiveThreadCancelled()) {
                    *status_out = TENZZA_ERR_CANCELLED;
                    return true;
                }

                result_inout->executed_variant = executed_variant;
                result_inout->max_chain_len_observed =
                    (unique_cnt > 0u || has_zero != 0u) ? 1u : 0u;
                result_inout->bloom_pruned_rows = static_cast<uint64_t>(h_u64[1]);
                result_inout->out_match_count =
                    (jk == TENZZA_JOIN_MARK) ? probe_rows : static_cast<uint64_t>(h_u64[0]);

                if (!count_only && !bitmask_out && jk != TENZZA_JOIN_MARK &&
                    result_inout->out_match_count > max_cap) {
                    *status_out = TENZZA_JOIN_ERR_BUFFER_TOO_SMALL;
                    return true;
                }
                *status_out = TENZZA_JOIN_OK;
                return true;
            }
            est_ndv = std::max<uint64_t>(est_ndv, kMaxHtCap);
        }
        guard.dirty = false;
    }

    // Step 2: High-NDV Tier 2 L2-Partitioned Dedup HashSet (256..1024 partitions).
    kp.d_bcol_str = nullptr;
    kp.d_pcol_str = nullptr;
    return ExecutePartitionedDedupHashSet(
        plan, executed_variant, kp, is_varchar ? &h_bkeys[0] : nullptr,
        is_varchar ? &h_pkeys[0] : nullptr, bl, build_rows, probe_rows, max_cap, est_ndv,
        d_probe_fmask, bitmask_out, result_inout, device_id, status_out);
}

} // namespace tenzza::join::dedup
