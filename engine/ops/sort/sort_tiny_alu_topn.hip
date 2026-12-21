// SPDX-License-Identifier: Apache-2.0
// Zero-Materialization TinyAlu V2 Inline Sort-Key + Bounded Top-N GPU Engine.
// Exports: tenzza_sort_tiny_alu_topn
// Supports 1..16 mixed keys (TinyAluProgV2 expressions, direct FIXED_COMP/FLAT columns,
// exact-lex dictionary columns, and ShortStrKey128 / arbitrary VARCHAR tie-breakers)
// with per-key ASC/DESC, NULLS FIRST/NULLS LAST, LIMIT/OFFSET, and stable tiebreak.
// Portable across NVIDIA CUDA & AMD ROCm HIP (wave32/wave64 safe, zero <cub>/<rocprim>).

#include "tenzza_sort_api.h"
#include "expr/tiny_alu_device.hpp"
#include "ops/fusion_axes.hpp"
#include "runtime/cancellation.hpp"
#include "runtime/prim_compat.hpp"
#include "runtime/scratch_arena_pool.hpp"
#include "string/string_extended_ops_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

namespace tenzza::sort::tiny_topn {

constexpr uint32_t kBlockThreads = 256u;
constexpr uint32_t kMaxGridBlocks = 65535u;
constexpr size_t kScratchAlign = 256u;
constexpr uint32_t kSampleSize = 65536u;
constexpr uint64_t kTopNMaxTargetK = 65536ULL;
constexpr uint64_t kSmallRegimeMax = 524288ULL;
constexpr uint32_t kCompactCap = 524288u;
constexpr uint64_t kMedRadixMax = 4194304ULL;
constexpr uint32_t kBlkStageCap = 256u;

enum TopNKeyKind : uint8_t {
    kKeyKindExpr = 0u,
    kKeyKindDirectFixed = 1u,
    kKeyKindExactLexDict = 2u,
    kKeyKindVarchar = 3u
};

struct EmptyPlaceholder {
    uint32_t unused;
};

struct TopNBound128 {
    uint8_t tier; // 0 = first rank tier, 1 = second rank tier, 2 = accept-all sentinel
    uint8_t _pad[7];
    uint64_t hi;
    uint64_t lo;
};

struct SampleEntry {
    uint64_t hi;
    uint64_t lo;
    uint8_t active;
    uint8_t tier;
    uint8_t _pad[6];
};

struct ExactLexDictDev {
    uint8_t is_transient = 0u;
    uint8_t _pad[3]{};
    uint32_t cardinality = 0u;
    const uint32_t *codes = nullptr;
    const uint64_t *valid_bits = nullptr;
    const uint64_t *dict_valid_bits = nullptr;
    const int32_t *indexed_row_ids = nullptr;
};

struct TopNKeyDev {
    uint8_t kind = kKeyKindDirectFixed;
    uint8_t dtype = TENZZA_DTYPE_I64;
    uint8_t descending = 0u;
    uint8_t nulls_last = 0u;
    uint8_t has_comp = 0u;
    uint8_t expr_slot = 0xFFu;
    uint8_t _pad[2]{};
    tenzza::expr::CompressedFixedColDev fixed_col{};
    ExactLexDictDev lex_dict{};
    tenzza::string::ext::ExtStrInputDev str_in{};
    const int32_t *str_ext_row_ids = nullptr;
};

struct TopNKeyEvalArrays {
    uint8_t kind = kKeyKindDirectFixed;
    uint8_t descending = 0u;
    uint8_t nulls_last = 0u;
    uint8_t use_short_str = 0u;
    const uint8_t *tiers = nullptr;
    const uint64_t *hi = nullptr;
    const uint64_t *lo = nullptr;
    tenzza::string::ext::ExtStrInputDev str_in{};
    const int32_t *str_ext_row_ids = nullptr;
};

__host__ __device__ __forceinline__ int CompareBound128(uint8_t ta, uint64_t hia, uint64_t loa,
                                                        const TopNBound128 &b) {
    if (ta != b.tier) return (ta < b.tier) ? -1 : 1;
    if (hia != b.hi) return (hia < b.hi) ? -1 : 1;
    if (loa != b.lo) return (loa < b.lo) ? -1 : 1;
    return 0;
}

__host__ __device__ __forceinline__ uint64_t CanonicalOrderFromScalar64(uint64_t raw,
                                                                        uint8_t dtype) {
    switch (dtype) {
    case TENZZA_DTYPE_F32:
        return static_cast<uint64_t>(tenzza::runtime::semantics::FloatTotalOrderKey(
            tenzza::runtime::semantics::BitsToFloat(static_cast<uint32_t>(raw))));
    case TENZZA_DTYPE_F64:
        return tenzza::runtime::semantics::DoubleTotalOrderKey(
            tenzza::runtime::semantics::BitsToDouble(raw));
    case TENZZA_DTYPE_I8:
        return static_cast<uint64_t>(static_cast<uint8_t>(static_cast<int8_t>(raw)) ^ 0x80u);
    case TENZZA_DTYPE_I16:
        return static_cast<uint64_t>(static_cast<uint16_t>(static_cast<int16_t>(raw)) ^ 0x8000u);
    case TENZZA_DTYPE_I32:
        return static_cast<uint64_t>(static_cast<uint32_t>(static_cast<int32_t>(raw)) ^
                                     0x80000000u);
    case TENZZA_DTYPE_I64:
        return raw ^ 0x8000000000000000ULL;
    case TENZZA_DTYPE_U8:
        return raw & 0xFFULL;
    case TENZZA_DTYPE_U16:
        return raw & 0xFFFFULL;
    case TENZZA_DTYPE_U32:
        return raw & 0xFFFFFFFFULL;
    case TENZZA_DTYPE_U64:
        return raw;
    case TENZZA_DTYPE_BOOL:
        return (raw != 0ULL) ? 1ULL : 0ULL;
    default:
        return 0ULL;
    }
}

__device__ __forceinline__ bool NextStrByteDev(
    const tenzza::string::ext::ExtStrRowRawOrFsst &sp,
    tenzza::string::ext::ExtFsstCursor &cur, uint32_t &raw_idx, uint8_t &out_b) {
    if (sp.is_fsst != 0u) {
        return cur.NextByte(sp.ptr, sp.len, sp.fsst_syms, sp.fsst_slens, out_b);
    }
    if (raw_idx >= sp.len) return false;
    out_b = sp.ptr[raw_idx++];
    return true;
}

__device__ __forceinline__ int CompareExtStrRowDev(
    const tenzza::string::ext::ExtStrInputDev &in, const int32_t *ext_row_ids,
    uint8_t descending, uint8_t nulls_last, uint32_t row_a, uint32_t row_b) {
    bool act_a = true;
    uint64_t eff_a = static_cast<uint64_t>(row_a);
    if (ext_row_ids != nullptr) {
        const int32_t ma = ext_row_ids[row_a];
        if (ma < 0) act_a = false;
        else eff_a = static_cast<uint64_t>(ma);
    }
    bool act_b = true;
    uint64_t eff_b = static_cast<uint64_t>(row_b);
    if (ext_row_ids != nullptr) {
        const int32_t mb = ext_row_ids[row_b];
        if (mb < 0) act_b = false;
        else eff_b = static_cast<uint64_t>(mb);
    }
    tenzza::string::ext::ExtStrRowRawOrFsst sa{};
    tenzza::string::ext::ExtStrRowRawOrFsst sb{};
    const bool va = act_a && tenzza::string::ext::ReadExtStrRowSpanDev(in, eff_a, sa);
    const bool vb = act_b && tenzza::string::ext::ReadExtStrRowSpanDev(in, eff_b, sb);
    if (!va || !vb) {
        if (va == vb) return 0;
        const bool a_before = va ? (nulls_last != 0u) : (nulls_last == 0u);
        return a_before ? -1 : 1;
    }
    tenzza::string::ext::ExtFsstCursor ca{};
    tenzza::string::ext::ExtFsstCursor cb{};
    uint32_t ia = 0u;
    uint32_t ib = 0u;
    while (true) {
        uint8_t ba = 0u;
        uint8_t bb = 0u;
        const bool ha = NextStrByteDev(sa, ca, ia, ba);
        const bool hb = NextStrByteDev(sb, cb, ib, bb);
        if (!ha || !hb) {
            if (ha == hb) return 0;
            const int cmp = ha ? 1 : -1;
            return (descending != 0u) ? -cmp : cmp;
        }
        if (ba != bb) {
            const int cmp = (ba < bb) ? -1 : 1;
            return (descending != 0u) ? -cmp : cmp;
        }
    }
}

// External-linkage comparator for MergeSortPairs (required by CUDA & ROCm HIP).
struct TinyTopNCandCompare {
    const TopNKeyEvalArrays *keys;
    const uint32_t *orig_rows;
    uint32_t num_keys;
    uint8_t stable_tiebreak;

    __device__ __forceinline__ bool operator()(uint32_t ia, uint32_t ib) const {
        for (uint32_t k = 0u; k < num_keys; ++k) {
            const TopNKeyEvalArrays &ka = keys[k];
            if (ka.kind == kKeyKindVarchar && ka.use_short_str == 0u) {
                const int cmp = CompareExtStrRowDev(ka.str_in, ka.str_ext_row_ids, ka.descending,
                                                    ka.nulls_last, orig_rows[ia], orig_rows[ib]);
                if (cmp != 0) return cmp < 0;
                continue;
            }
            const uint8_t ta = ka.tiers[ia];
            const uint8_t tb = ka.tiers[ib];
            if (ta != tb) return ta < tb;
            const uint64_t hia = ka.hi[ia];
            const uint64_t hib = ka.hi[ib];
            if (hia != hib) return hia < hib;
            if (ka.lo != nullptr) {
                const uint64_t loa = ka.lo[ia];
                const uint64_t lob = ka.lo[ib];
                if (loa != lob) return loa < lob;
            }
        }
        if (stable_tiebreak != 0u) {
            return orig_rows[ia] < orig_rows[ib];
        }
        return false;
    }
};

namespace {

inline size_t AlignUp(size_t n, size_t align = kScratchAlign) {
    return (n + align - 1u) & ~(align - 1u);
}

inline bool MulOverflow(size_t a, size_t b, size_t *out) {
    if (a != 0u && b > (std::numeric_limits<size_t>::max() / a)) return true;
    *out = a * b;
    return false;
}

inline bool AddOverflow(size_t a, size_t b, size_t *out) {
    if (b > (std::numeric_limits<size_t>::max() - a)) return true;
    *out = a + b;
    return false;
}

inline bool HipFail(hipError_t err) {
    if (err == hipSuccess) return false;
    (void)hipGetLastError();
    return true;
}

inline uint32_t GridBlocksFor(uint64_t items) {
    if (items == 0ULL) return 0u;
    const uint64_t blocks = (items + kBlockThreads - 1ULL) / kBlockThreads;
    return static_cast<uint32_t>(blocks > kMaxGridBlocks ? kMaxGridBlocks : blocks);
}

inline tenzza::runtime::arena_pool::ExecLane LaneForBytes(size_t need) {
    return (need <= tenzza::runtime::arena_pool::kFastSlotMaxResidentBytes)
               ? tenzza::runtime::arena_pool::ExecLane::FAST
               : tenzza::runtime::arena_pool::ExecLane::HEAVY;
}

inline int32_t ValidateDevice(int32_t device_id) {
    int count = 0;
    if (HipFail(hipGetDeviceCount(&count)) || count <= 0 || device_id < 0 || device_id >= count) {
        return TENZZA_SORT_ERR_INVALID_ARG;
    }
    int cur = -1;
    if (hipGetDevice(&cur) != hipSuccess || cur != device_id) {
        if (HipFail(hipSetDevice(device_id))) return TENZZA_SORT_ERR_INVALID_ARG;
    }
    return TENZZA_SORT_OK;
}

struct DefaultStreamFence {
    hipEvent_t ev = nullptr;
    bool Wait(hipStream_t stream) {
        return !HipFail(hipEventCreateWithFlags(&ev, hipEventDisableTiming)) &&
               !HipFail(hipEventRecord(ev, nullptr)) &&
               !HipFail(hipStreamWaitEvent(stream, ev, 0u));
    }
    ~DefaultStreamFence() {
        if (ev != nullptr) (void)hipEventDestroy(ev);
    }
};

struct StreamSyncGuard {
    hipStream_t stream = nullptr;
    bool dirty = false;
    explicit StreamSyncGuard(hipStream_t st) : stream(st) {}
    ~StreamSyncGuard() {
        if (dirty && stream != nullptr) (void)hipStreamSynchronize(stream);
    }
};

struct BumpAlloc {
    uint8_t *base = nullptr;
    size_t cap = 0u;
    size_t off = 0u;
    BumpAlloc(uint8_t *p, size_t c) : base(p), cap(c) {}
    void *AllocBytes(size_t bytes) {
        const size_t aligned = AlignUp(bytes == 0u ? kScratchAlign : bytes);
        if (off > cap || aligned > cap - off) return nullptr;
        void *out = base + off;
        off += aligned;
        return out;
    }
    template <typename T>
    T *Alloc(size_t count) {
        size_t bytes = 0u;
        return MulOverflow(count, sizeof(T), &bytes) ? nullptr
                                                     : static_cast<T *>(AllocBytes(bytes));
    }
};

__host__ __device__ __forceinline__ uint64_t BitmaskTailMask(uint64_t n) {
    const uint32_t rem = static_cast<uint32_t>(n & 63ULL);
    return (rem == 0u) ? ~0ULL : ((1ULL << rem) - 1ULL);
}

__device__ __forceinline__ void CopyTinyProgV2ToShared(
    const tenzza::expr::tiny::TinyAluProgV2 *__restrict__ src,
    tenzza::expr::tiny::TinyAluProgV2 &dst) {
    const auto *s4 = reinterpret_cast<const uint4 *>(src);
    auto *d4 = reinterpret_cast<uint4 *>(&dst);
    constexpr uint32_t kWords4 =
        static_cast<uint32_t>(sizeof(tenzza::expr::tiny::TinyAluProgV2) / sizeof(uint4));
    for (uint32_t i = threadIdx.x; i < kWords4; i += kBlockThreads) {
        d4[i] = s4[i];
    }
    __syncthreads();
}

__device__ __forceinline__ void MakeScalarRank(uint8_t descending, uint8_t nulls_last,
                                               uint8_t dtype, uint64_t val, bool valid,
                                               uint8_t &tier_out, uint64_t &hi_out,
                                               uint64_t &lo_out) {
    lo_out = 0ULL;
    if (!valid) {
        tier_out = (nulls_last != 0u) ? 1u : 0u;
        hi_out = 0ULL;
        return;
    }
    tier_out = (nulls_last != 0u) ? 0u : 1u;
    const uint64_t canon = CanonicalOrderFromScalar64(val, dtype);
    hi_out = (descending != 0u) ? ~canon : canon;
}

__device__ __forceinline__ void EvalExactLexDictDev(const ExactLexDictDev &ld, uint8_t descending,
                                                    uint8_t nulls_last, uint64_t row,
                                                    uint8_t &tier_out, uint64_t &hi_out,
                                                    uint64_t &lo_out) {
    lo_out = 0ULL;
    bool valid = true;
    uint32_t code = 0u;
    if (ld.is_transient != 0u) {
        uint64_t src_r = row;
        if (ld.indexed_row_ids != nullptr) {
            const int32_t mapped = ld.indexed_row_ids[row];
            if (mapped < 0) valid = false;
            else src_r = static_cast<uint64_t>(mapped);
        }
        if (valid && !tenzza::runtime::prim::BitmaskRowValid(ld.valid_bits, src_r)) {
            valid = false;
        }
        if (valid) {
            code = ld.codes[src_r];
            if (code == 0xFFFFFFFFu || code >= ld.cardinality ||
                !tenzza::runtime::prim::BitmaskRowValid(ld.dict_valid_bits, code)) {
                valid = false;
            }
        }
    } else {
        if (!tenzza::runtime::prim::BitmaskRowValid(ld.valid_bits, row)) {
            valid = false;
        } else {
            code = ld.codes[row];
        }
    }
    if (!valid) {
        tier_out = (nulls_last != 0u) ? 1u : 0u;
        hi_out = 0ULL;
        return;
    }
    tier_out = (nulls_last != 0u) ? 0u : 1u;
    const uint64_t c64 = static_cast<uint64_t>(code);
    hi_out = (descending != 0u) ? ~c64 : c64;
}

__device__ __forceinline__ void EvalShortStrKeyDev(
    const tenzza::string::ext::ExtStrInputDev &in, const int32_t *ext_row_ids,
    uint8_t descending, uint8_t nulls_last, uint64_t row, uint8_t &tier_out, uint64_t &hi_out,
    uint64_t &lo_out, bool &exceeded_out) {
    uint64_t eff_row = row;
    if (ext_row_ids != nullptr) {
        const int32_t mapped = ext_row_ids[row];
        if (mapped < 0) {
            tier_out = (nulls_last != 0u) ? 1u : 0u;
            hi_out = 0ULL;
            lo_out = 0ULL;
            return;
        }
        eff_row = static_cast<uint64_t>(mapped);
    }
    tenzza::string::ext::ExtStrRowRawOrFsst sp{};
    if (!tenzza::string::ext::ReadExtStrRowSpanDev(in, eff_row, sp)) {
        tier_out = (nulls_last != 0u) ? 1u : 0u;
        hi_out = 0ULL;
        lo_out = 0ULL;
        return;
    }
    tenzza::fusion::ShortStrKey128 key{};
    if (sp.is_fsst != 0u) {
        uint8_t dec[16];
        uint32_t len = 0u;
        tenzza::string::ext::ExtFsstCursor cur{};
        uint8_t b = 0u;
        while (cur.NextByte(sp.ptr, sp.len, sp.fsst_syms, sp.fsst_slens, b)) {
            if (len < tenzza::fusion::kShortStrMaxBytes) {
                dec[len++] = b;
            } else {
                exceeded_out = true;
                tier_out = 0u;
                hi_out = 0ULL;
                lo_out = 0ULL;
                return;
            }
        }
        (void)tenzza::fusion::PackShortStrKey128(dec, len, true, key);
    } else if (sp.len > tenzza::fusion::kShortStrMaxBytes) {
        exceeded_out = true;
        tier_out = 0u;
        hi_out = 0ULL;
        lo_out = 0ULL;
        return;
    } else {
        (void)tenzza::fusion::PackShortStrKey128(sp.ptr, sp.len, true, key);
    }
    tier_out = (nulls_last != 0u) ? 0u : 1u;
    hi_out = (descending != 0u) ? ~key.hi : key.hi;
    lo_out = (descending != 0u) ? ~key.lo : key.lo;
}

template <uint8_t kMode>
__device__ __forceinline__ void EvalKeyRowModeDev(
    const TopNKeyDev &key, const tenzza::expr::tiny::TinyAluProgV2 *prog_ptr,
    const tenzza::expr::BlockFixedSegCache *cache_ptr, uint64_t row, uint8_t &tier_out,
    uint64_t &hi_out, uint64_t &lo_out, bool &ovf_out, bool &fb_out, bool &exceeded_out) {
    if constexpr (kMode == kKeyKindExpr) {
        uint64_t val = 0ULL;
        bool valid = false;
        (void)tenzza::expr::tiny::EvalTinyAluProgV2Dev(
            *prog_ptr, row, cache_ptr, val, valid, ovf_out, fb_out);
        if (ovf_out || fb_out) {
            tier_out = 0u;
            hi_out = 0ULL;
            lo_out = 0ULL;
            return;
        }
        MakeScalarRank(key.descending, key.nulls_last, key.dtype, val, valid, tier_out, hi_out,
                       lo_out);
    } else if constexpr (kMode == kKeyKindDirectFixed) {
        uint64_t val = 0ULL;
        bool valid = false;
        tenzza::expr::LoadCompressedFixedScalar64Dev(key.fixed_col, 0u, row, cache_ptr, val, valid,
                                                     fb_out);
        if (fb_out) {
            tier_out = 0u;
            hi_out = 0ULL;
            lo_out = 0ULL;
            return;
        }
        MakeScalarRank(key.descending, key.nulls_last, key.dtype, val, valid, tier_out, hi_out,
                       lo_out);
    } else if constexpr (kMode == kKeyKindExactLexDict) {
        EvalExactLexDictDev(key.lex_dict, key.descending, key.nulls_last, row, tier_out, hi_out,
                            lo_out);
    } else {
        EvalShortStrKeyDev(key.str_in, key.str_ext_row_ids, key.descending, key.nulls_last, row,
                           tier_out, hi_out, lo_out, exceeded_out);
    }
}

__device__ __forceinline__ void StageHitDev(uint32_t row_val, uint32_t cap, uint32_t *s_buf,
                                            uint32_t *s_cnt, uint32_t *d_out, uint32_t *d_written,
                                            bool &capped) {
    if (capped) return;
    const uint32_t sp = atomicAdd(s_cnt, 1u);
    if (sp < kBlkStageCap) {
        s_buf[sp] = row_val;
    } else {
        const uint32_t gp = atomicAdd(d_written, 1u);
        if (gp < cap) d_out[gp] = row_val;
        else capped = true;
    }
}

__device__ __forceinline__ void FlushStagedDev(uint32_t cap, const uint32_t *s_buf, uint32_t s_cnt,
                                               uint32_t &s_base, uint32_t *d_out,
                                               uint32_t *d_written) {
    const uint32_t tid = threadIdx.x;
    const uint32_t flush_n = (s_cnt < kBlkStageCap) ? s_cnt : kBlkStageCap;
    if (flush_n == 0u) return;
    if (tid == 0u) s_base = atomicAdd(d_written, flush_n);
    __syncthreads();
    const uint32_t base = s_base;
    if (base < cap) {
        for (uint32_t i = tid; i < flush_n; i += kBlockThreads) {
            const uint32_t gp = base + i;
            if (gp < cap) d_out[gp] = s_buf[i];
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void BlockReduceU64ToGlobal(uint64_t val, uint64_t *s_red,
                                                       unsigned long long *d_dst) {
    const uint32_t tid = threadIdx.x;
    s_red[tid] = val;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) s_red[tid] += s_red[tid + s];
        __syncthreads();
    }
    if (tid == 0u && s_red[0] > 0ULL) {
        atomicAdd(d_dst, static_cast<unsigned long long>(s_red[0]));
    }
    __syncthreads();
}

// ---------------------------------------------------------------------------
// Kernels: Utility, Stratified Sample, Single-Pass Threshold Scan, Candidate Eval
// ---------------------------------------------------------------------------

__global__ void FillArangeU32Kernel(uint32_t *d_out, uint64_t n) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; i < n;
         i += stride) {
        d_out[i] = static_cast<uint32_t>(i);
    }
}

__global__ void BitmaskWordCountsKernel(const uint64_t *d_filter, uint64_t n, uint64_t num_words,
                                        uint32_t *d_word_counts) {
    const uint64_t last_word = num_words - 1ULL;
    const uint64_t tail_mask = BitmaskTailMask(n);
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t w = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         w < num_words; w += stride) {
        uint64_t word = d_filter[w];
        if (w == last_word) word &= tail_mask;
        d_word_counts[w] = static_cast<uint32_t>(__popcll(static_cast<unsigned long long>(word)));
    }
}

__global__ void BitmaskExpandToRowsKernel(const uint64_t *d_filter, uint64_t n, uint64_t num_words,
                                          const uint32_t *d_word_offs, uint32_t *d_out_rows) {
    const uint64_t last_word = num_words - 1ULL;
    const uint64_t tail_mask = BitmaskTailMask(n);
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t w = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         w < num_words; w += stride) {
        uint64_t word = d_filter[w];
        if (w == last_word) word &= tail_mask;
        if (word == 0ULL) continue;
        uint32_t out_pos = d_word_offs[w];
        const uint64_t base_row = w << 6u;
        while (word != 0ULL) {
            const uint32_t bit = static_cast<uint32_t>(__ffsll(static_cast<long long>(word)) - 1);
            word &= (word - 1ULL);
            d_out_rows[out_pos++] = static_cast<uint32_t>(base_row + static_cast<uint64_t>(bit));
        }
    }
}

template <uint8_t kMode>
__launch_bounds__(256, 2)
__global__ void SampleKey0Kernel(TopNKeyDev key0,
                                 const tenzza::expr::tiny::TinyAluProgV2 *__restrict__ d_prog0,
                                 const uint64_t *__restrict__ d_filter_bits, uint64_t n,
                                 uint32_t sample_n, SampleEntry *__restrict__ d_samples,
                                 uint32_t *__restrict__ d_flags) {
    __shared__ std::conditional_t<kMode == kKeyKindExpr, tenzza::expr::tiny::TinyAluProgV2,
                                  EmptyPlaceholder>
        s_prog;
    const tenzza::expr::tiny::TinyAluProgV2 *prog_ptr = nullptr;
    if constexpr (kMode == kKeyKindExpr) {
        CopyTinyProgV2ToShared(d_prog0, s_prog);
        prog_ptr = &s_prog;
    }

    const uint32_t idx = blockIdx.x * kBlockThreads + threadIdx.x;
    if (idx >= sample_n) return;

    const uint64_t lo = (static_cast<uint64_t>(idx) * n) / sample_n;
    const uint64_t hi = (static_cast<uint64_t>(idx + 1u) * n) / sample_n;
    uint64_t h = static_cast<uint64_t>(idx) * 0x9E3779B97F4A7C15ULL;
    h = (h ^ (h >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    const uint64_t row = lo + ((h ^ (h >> 27u)) % ((hi > lo) ? (hi - lo) : 1ULL));

    SampleEntry se{};
    if (d_filter_bits != nullptr && !tenzza::expr::BitmaskValid(d_filter_bits, row)) {
        se.active = 0u;
        d_samples[idx] = se;
        return;
    }

    uint8_t tier = 0u;
    uint64_t khi = 0ULL;
    uint64_t klo = 0ULL;
    bool ovf = false;
    bool fb = false;
    bool exc = false;
    EvalKeyRowModeDev<kMode>(key0, prog_ptr, nullptr, row, tier, khi, klo, ovf, fb, exc);
    if (ovf) atomicOr(&d_flags[0], 1u);
    if (fb) atomicOr(&d_flags[1], 1u);
    if (exc) atomicOr(&d_flags[2], 1u);
    se.active = (ovf || fb || exc) ? 0u : 1u;
    se.tier = tier;
    se.hi = khi;
    se.lo = klo;
    d_samples[idx] = se;
}

template <uint8_t kMode, bool kHasComp>
__launch_bounds__(256, 2)
__global__ void ScanFilterKey0Kernel(TopNKeyDev key0,
                                     const tenzza::expr::tiny::TinyAluProgV2 *__restrict__ d_prog0,
                                     const uint64_t *__restrict__ d_filter_bits, uint64_t n,
                                     TopNBound128 thresh, uint32_t compact_cap,
                                     uint32_t *__restrict__ d_lt_rows,
                                     uint32_t *__restrict__ d_eq_rows,
                                     uint32_t *__restrict__ d_written_lt_eq,
                                     unsigned long long *__restrict__ d_counters,
                                     uint32_t *__restrict__ d_flags,
                                     const volatile uint32_t *d_abort_flag) {
    __shared__ std::conditional_t<kMode == kKeyKindExpr, tenzza::expr::tiny::TinyAluProgV2,
                                  EmptyPlaceholder>
        s_prog;
    __shared__ std::conditional_t<kHasComp, tenzza::expr::BlockFixedSegCache, EmptyPlaceholder>
        s_cache;
    __shared__ uint32_t s_lt_buf[kBlkStageCap];
    __shared__ uint32_t s_eq_buf[kBlkStageCap];
    __shared__ uint32_t s_lt_cnt;
    __shared__ uint32_t s_eq_cnt;
    __shared__ uint32_t s_base;
    __shared__ uint32_t s_cancel;
    __shared__ uint64_t s_red[kBlockThreads];

    const uint32_t tid = threadIdx.x;
    if (tid == 0u) {
        s_lt_cnt = 0u;
        s_eq_cnt = 0u;
        s_cancel = 0u;
    }
    const tenzza::expr::tiny::TinyAluProgV2 *prog_ptr = nullptr;
    if constexpr (kMode == kKeyKindExpr) {
        CopyTinyProgV2ToShared(d_prog0, s_prog);
        prog_ptr = &s_prog;
    } else {
        __syncthreads();
    }

    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint64_t local_act = 0ULL;
    uint64_t local_lt = 0ULL;
    uint64_t local_eq = 0ULL;
    bool lt_capped = false;
    bool eq_capped = false;
    uint32_t local_ovf = 0u;
    uint32_t local_fb = 0u;
    uint32_t local_exc = 0u;
    uint32_t iter = 0u;

    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < n; block_row += block_stride, ++iter) {
        if ((iter & 255u) == 0u) {
            if (tid == 0u && tenzza::runtime::DeviceCancelFlagTripped(d_abort_flag)) {
                s_cancel = 1u;
            }
            __syncthreads();
            if (s_cancel != 0u) break;
        }

        const tenzza::expr::BlockFixedSegCache *cache_ptr = nullptr;
        if constexpr (kHasComp) {
            const uint64_t block_end =
                (block_row + kBlockThreads < n) ? (block_row + kBlockThreads) : n;
            if constexpr (kMode == kKeyKindExpr) {
                tenzza::expr::LoadBlockFixedSegCache(s_prog.cols, s_prog.num_inputs, block_row,
                                                     block_end - 1ULL, s_cache);
            } else if constexpr (kMode == kKeyKindDirectFixed) {
                tenzza::expr::LoadBlockFixedSegCache(&key0.fixed_col, 1u, block_row,
                                                     block_end - 1ULL, s_cache);
            }
            cache_ptr = &s_cache;
        }

        const uint64_t row = block_row + tid;
        if (row < n) {
            const bool active =
                (d_filter_bits == nullptr) || tenzza::expr::BitmaskValid(d_filter_bits, row);
            if (active) {
                ++local_act;
                uint8_t tier = 0u;
                uint64_t khi = 0ULL;
                uint64_t klo = 0ULL;
                bool ovf = false;
                bool fb = false;
                bool exc = false;
                EvalKeyRowModeDev<kMode>(key0, prog_ptr, cache_ptr, row, tier, khi, klo, ovf, fb,
                                         exc);
                if (ovf) {
                    local_ovf = 1u;
                } else if (fb) {
                    local_fb = 1u;
                } else if (exc) {
                    local_exc = 1u;
                } else {
                    const int cmp = CompareBound128(tier, khi, klo, thresh);
                    if (cmp < 0) {
                        ++local_lt;
                        StageHitDev(static_cast<uint32_t>(row), compact_cap, s_lt_buf, &s_lt_cnt,
                                    d_lt_rows, &d_written_lt_eq[0], lt_capped);
                    } else if (cmp == 0) {
                        ++local_eq;
                        StageHitDev(static_cast<uint32_t>(row), compact_cap, s_eq_buf, &s_eq_cnt,
                                    d_eq_rows, &d_written_lt_eq[1], eq_capped);
                    }
                }
            }
        }

        if constexpr (kHasComp) {
            __syncthreads();
        }
    }

    __syncthreads();
    FlushStagedDev(compact_cap, s_lt_buf, s_lt_cnt, s_base, d_lt_rows, &d_written_lt_eq[0]);
    FlushStagedDev(compact_cap, s_eq_buf, s_eq_cnt, s_base, d_eq_rows, &d_written_lt_eq[1]);
    BlockReduceU64ToGlobal(local_act, s_red, &d_counters[0]);
    BlockReduceU64ToGlobal(local_lt, s_red, &d_counters[1]);
    BlockReduceU64ToGlobal(local_eq, s_red, &d_counters[2]);
    if (local_ovf != 0u) atomicOr(&d_flags[0], 1u);
    if (local_fb != 0u) atomicOr(&d_flags[1], 1u);
    if (local_exc != 0u) atomicOr(&d_flags[2], 1u);
}

template <uint8_t kMode>
__launch_bounds__(256, 2)
__global__ void EvalKeyOnCandidatesKernel(
    TopNKeyDev key, const tenzza::expr::tiny::TinyAluProgV2 *__restrict__ d_prog,
    const uint32_t *__restrict__ d_cand_rows, uint32_t cand_cnt, uint8_t *__restrict__ d_tiers,
    uint64_t *__restrict__ d_hi, uint64_t *__restrict__ d_lo, uint32_t *__restrict__ d_flags) {
    __shared__ std::conditional_t<kMode == kKeyKindExpr, tenzza::expr::tiny::TinyAluProgV2,
                                  EmptyPlaceholder>
        s_prog;
    const tenzza::expr::tiny::TinyAluProgV2 *prog_ptr = nullptr;
    if constexpr (kMode == kKeyKindExpr) {
        CopyTinyProgV2ToShared(d_prog, s_prog);
        prog_ptr = &s_prog;
    }

    uint32_t local_ovf = 0u;
    uint32_t local_fb = 0u;
    uint32_t local_exc = 0u;
    const uint32_t stride = gridDim.x * kBlockThreads;
    for (uint32_t i = blockIdx.x * kBlockThreads + threadIdx.x; i < cand_cnt; i += stride) {
        const uint64_t row = static_cast<uint64_t>(d_cand_rows[i]);
        uint8_t tier = 0u;
        uint64_t khi = 0ULL;
        uint64_t klo = 0ULL;
        bool ovf = false;
        bool fb = false;
        bool exc = false;
        EvalKeyRowModeDev<kMode>(key, prog_ptr, nullptr, row, tier, khi, klo, ovf, fb, exc);
        if (ovf) local_ovf = 1u;
        if (fb) local_fb = 1u;
        if (exc) local_exc = 1u;
        d_tiers[i] = tier;
        d_hi[i] = khi;
        if (d_lo != nullptr) d_lo[i] = klo;
    }
    if (local_ovf != 0u) atomicOr(&d_flags[0], 1u);
    if (local_fb != 0u) atomicOr(&d_flags[1], 1u);
    if (local_exc != 0u) atomicOr(&d_flags[2], 1u);
}

template <uint8_t kMode, bool kHasComp>
__launch_bounds__(256, 2)
__global__ void EvalSingleKeyActiveRowsKernel(
    TopNKeyDev key0, const tenzza::expr::tiny::TinyAluProgV2 *__restrict__ d_prog0,
    const uint32_t *__restrict__ d_active_rows_or_null, uint64_t active_cnt,
    uint64_t *__restrict__ d_ord_out, uint8_t *__restrict__ d_valid_flag,
    uint8_t *__restrict__ d_null_flag, uint32_t *__restrict__ d_flags) {
    __shared__ std::conditional_t<kMode == kKeyKindExpr, tenzza::expr::tiny::TinyAluProgV2,
                                  EmptyPlaceholder>
        s_prog;
    __shared__ std::conditional_t<kHasComp, tenzza::expr::BlockFixedSegCache, EmptyPlaceholder>
        s_cache;
    const tenzza::expr::tiny::TinyAluProgV2 *prog_ptr = nullptr;
    if constexpr (kMode == kKeyKindExpr) {
        CopyTinyProgV2ToShared(d_prog0, s_prog);
        prog_ptr = &s_prog;
    }

    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    const uint8_t valid_tier = (key0.nulls_last != 0u) ? 0u : 1u;
    uint32_t local_ovf = 0u;
    uint32_t local_fb = 0u;
    uint32_t local_null = 0u;

    for (uint64_t block_i = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_i < active_cnt; block_i += block_stride) {
        const tenzza::expr::BlockFixedSegCache *cache_ptr = nullptr;
        if constexpr (kHasComp) {
            if (d_active_rows_or_null == nullptr) {
                const uint64_t block_end =
                    (block_i + kBlockThreads < active_cnt) ? (block_i + kBlockThreads) : active_cnt;
                if constexpr (kMode == kKeyKindExpr) {
                    tenzza::expr::LoadBlockFixedSegCache(s_prog.cols, s_prog.num_inputs, block_i,
                                                         block_end - 1ULL, s_cache);
                } else if constexpr (kMode == kKeyKindDirectFixed) {
                    tenzza::expr::LoadBlockFixedSegCache(&key0.fixed_col, 1u, block_i,
                                                         block_end - 1ULL, s_cache);
                }
                cache_ptr = &s_cache;
            }
        }

        const uint64_t i = block_i + tid;
        if (i < active_cnt) {
            const uint64_t row = (d_active_rows_or_null != nullptr)
                                     ? static_cast<uint64_t>(d_active_rows_or_null[i])
                                     : i;
            uint8_t tier = 0u;
            uint64_t khi = 0ULL;
            uint64_t klo = 0ULL;
            bool ovf = false;
            bool fb = false;
            bool exc = false;
            EvalKeyRowModeDev<kMode>(key0, prog_ptr, cache_ptr, row, tier, khi, klo, ovf, fb, exc);
            if (ovf) local_ovf = 1u;
            if (fb) local_fb = 1u;
            const bool is_valid = (!ovf && !fb && tier == valid_tier);
            if (!is_valid) local_null = 1u;
            d_ord_out[i] = is_valid ? khi : 0ULL;
            d_valid_flag[i] = is_valid ? 1u : 0u;
            d_null_flag[i] = is_valid ? 0u : 1u;
        }

        if constexpr (kHasComp) {
            if (d_active_rows_or_null == nullptr) __syncthreads();
        }
    }

    if (local_ovf != 0u) atomicOr(&d_flags[0], 1u);
    if (local_fb != 0u) atomicOr(&d_flags[1], 1u);
    if (local_null != 0u) atomicOr(&d_flags[2], 1u);
}

// ---------------------------------------------------------------------------
// Host Helpers: TinyAlu V2 Compat Compiler, Bitmask Compact, Candidate Sorter
// ---------------------------------------------------------------------------

inline bool NormalizeCompiledDecDiv(const TenzzaExprProgramDesc &src,
                                    tenzza::expr::tiny::TinyAluProgV2 &compiled) {
    for (uint16_t pc = 0u; pc < src.num_instructions; ++pc) {
        const TenzzaExprInstr &ins = src.instructions[pc];
        if (ins.opcode != TENZZA_EOP_DECIMAL_DIV) continue;
        if (ins.imm_i64 < 0LL || ins.imm_i64 > 18LL) return false;
        const uint8_t dt = ins.result_type;
        const uint32_t def_w = (dt == TENZZA_DTYPE_I32) ? 9u : 18u;
        const uint32_t w = (ins.aux_u8 != 0u && ins.aux_u8 <= def_w)
                               ? static_cast<uint32_t>(ins.aux_u8)
                               : def_w;
        uint64_t ma = tenzza::runtime::semantics::Pow10U64(w) - 1ULL;
        if (dt == TENZZA_DTYPE_I32 && ma > static_cast<uint64_t>(INT32_MAX)) {
            ma = static_cast<uint64_t>(INT32_MAX);
        }
        compiled.instrs[pc].aux = static_cast<uint8_t>(ins.imm_i64);
        compiled.instrs[pc].imm = ma;
    }
    return true;
}

inline bool HasUnsupportedV2Opcode(const TenzzaExprProgramDesc &src) {
    for (uint16_t pc = 0u; pc < src.num_instructions; ++pc) {
        const TenzzaExprInstr &ins = src.instructions[pc];
        if (ins.opcode == TENZZA_EOP_EPOCH_MS) return true;
        if (ins.opcode == TENZZA_EOP_TRY_CAST && ins.aux_u8 != 0u) return true;
    }
    return false;
}

inline bool CompileTinyAluV2Compat(const TenzzaExprProgramDesc &prog,
                                   const TenzzaColumnView *inputs, uint32_t num_inputs,
                                   uint64_t row_count, int32_t device_id,
                                   std::vector<std::shared_ptr<void>> &pins,
                                   tenzza::expr::tiny::TinyAluProgV2 &out, bool &used_comp_out) {
    if (HasUnsupportedV2Opcode(prog)) return false;
    if (tenzza::expr::tiny::TryCompileTinyAluProgV2(prog, inputs, num_inputs, row_count, device_id,
                                                    pins, out, used_comp_out)) {
        return NormalizeCompiledDecDiv(prog, out);
    }
    if (row_count == 0ULL || num_inputs > tenzza::expr::tiny::kTinyV2MaxInputs) {
        return false;
    }
    TenzzaColumnView zero_inputs[tenzza::expr::tiny::kTinyV2MaxInputs]{};
    for (uint32_t c = 0u; c < num_inputs; ++c) {
        if (inputs[c].row_count != row_count) return false;
        if (inputs[c].dtype > TENZZA_DTYPE_BOOL) return false;
        if (inputs[c].storage_kind == TENZZA_STORAGE_FLAT && inputs[c].d_data == nullptr) {
            return false;
        }
        zero_inputs[c] = inputs[c];
        zero_inputs[c].row_count = 0ULL;
    }
    std::vector<std::shared_ptr<void>> dummy_pins;
    bool dummy_comp = false;
    if (!tenzza::expr::tiny::TryCompileTinyAluProgV2(prog, zero_inputs, num_inputs, 0ULL, device_id,
                                                     dummy_pins, out, dummy_comp)) {
        return false;
    }
    std::vector<std::shared_ptr<void>> local_pins;
    local_pins.reserve(num_inputs);
    bool any_comp = false;
    for (uint32_t c = 0u; c < num_inputs; ++c) {
        bool col_comp = false;
        if (tenzza::expr::ResolveCompressedOrFlatCol(inputs[c], row_count, device_id, local_pins,
                                                     out.cols[c], col_comp) != TENZZA_EXPR_OK) {
            return false;
        }
        if (col_comp) any_comp = true;
    }
    out.has_compressed = any_comp ? 1u : 0u;
    used_comp_out = any_comp;
    if (!NormalizeCompiledDecDiv(prog, out)) return false;
    for (auto &p_ref : local_pins) pins.push_back(std::move(p_ref));
    return true;
}

inline int32_t ResolveAllTopNKeys(const TenzzaTableDesc *input_table,
                                  const TenzzaSortPlanDesc *plan,
                                  const TenzzaExprProgramDesc *const *key_expr_progs_or_null,
                                  int32_t device_id, std::vector<std::shared_ptr<void>> &pins,
                                  std::vector<std::shared_ptr<tenzza::string::ext::GpuColEntry>> &str_pins,
                                  TopNKeyDev keys_host[TENZZA_SORT_MAX_KEYS],
                                  std::vector<tenzza::expr::tiny::TinyAluProgV2> &expr_progs) {
    const uint64_t n = input_table->row_count;
    expr_progs.clear();
    expr_progs.reserve(plan->num_keys);

    for (uint32_t k = 0u; k < plan->num_keys; ++k) {
        const TenzzaSortKeySpec &ks = plan->keys[k];
        const TenzzaExprProgramDesc *src_prog =
            (key_expr_progs_or_null != nullptr) ? key_expr_progs_or_null[k] : nullptr;

        TopNKeyDev kd{};
        kd.descending = ((ks.order_flags & TENZZA_ORDER_DESC) != 0u) ? 1u : 0u;
        kd.nulls_last = ((ks.order_flags & TENZZA_ORDER_NULLS_LAST) != 0u) ? 1u : 0u;

        if (src_prog != nullptr) {
            if (ks.collation_is_non_binary != 0u || src_prog->collation_is_non_binary != 0u) {
                return TENZZA_SORT_ERR_NON_BINARY_COLLATION;
            }
            if (ks.use_exact_lex_dict != 0u) return TENZZA_SORT_ERR_UNSUPPORTED;
            if (src_prog->num_instructions == 0u ||
                src_prog->num_instructions > TENZZA_EXPR_MAX_INSTRUCTIONS ||
                src_prog->num_inputs > input_table->num_cols) {
                return TENZZA_SORT_ERR_INVALID_ARG;
            }
            if (src_prog->output_dtype > TENZZA_DTYPE_BOOL) {
                return TENZZA_SORT_ERR_UNSUPPORTED;
            }

            // Remap referenced input columns densely into 0..num_used-1 (<= 8 inputs).
            TenzzaExprProgramDesc remapped = *src_prog;
            uint32_t used_orig[tenzza::expr::tiny::kTinyV2MaxInputs]{};
            TenzzaColumnView used_views[tenzza::expr::tiny::kTinyV2MaxInputs]{};
            uint32_t num_used = 0u;
            const uint32_t max_col =
                (src_prog->num_inputs > 0u) ? static_cast<uint32_t>(src_prog->num_inputs)
                                            : input_table->num_cols;
            for (uint16_t pc = 0u; pc < remapped.num_instructions; ++pc) {
                TenzzaExprInstr &ins = remapped.instructions[pc];
                if (ins.opcode != TENZZA_EOP_COLUMN) continue;
                const uint32_t orig_c = ins.src0_reg;
                if (orig_c >= max_col || orig_c >= input_table->num_cols) {
                    return TENZZA_SORT_ERR_INVALID_ARG;
                }
                uint32_t dense = num_used;
                for (uint32_t s = 0u; s < num_used; ++s) {
                    if (used_orig[s] == orig_c) {
                        dense = s;
                        break;
                    }
                }
                if (dense == num_used) {
                    if (num_used >= tenzza::expr::tiny::kTinyV2MaxInputs) {
                        return TENZZA_SORT_ERR_UNSUPPORTED;
                    }
                    if (input_table->cols[orig_c].d_indexed_row_ids != nullptr) {
                        return TENZZA_SORT_ERR_UNSUPPORTED;
                    }
                    used_orig[num_used] = orig_c;
                    used_views[num_used] = input_table->cols[orig_c];
                    ++num_used;
                }
                ins.src0_reg = static_cast<uint8_t>(dense);
            }
            remapped.num_inputs = static_cast<uint8_t>(num_used);

            tenzza::expr::tiny::TinyAluProgV2 compiled{};
            bool used_comp = false;
            if (!CompileTinyAluV2Compat(remapped, (num_used > 0u) ? used_views : nullptr, num_used,
                                        n, device_id, pins, compiled, used_comp)) {
                return TENZZA_SORT_ERR_UNSUPPORTED;
            }
            kd.kind = kKeyKindExpr;
            kd.dtype = remapped.output_dtype;
            kd.has_comp = used_comp ? 1u : 0u;
            kd.expr_slot = static_cast<uint8_t>(expr_progs.size());
            expr_progs.push_back(compiled);
            keys_host[k] = kd;
            continue;
        }

        if (input_table->num_cols == 0u || ks.col_idx >= input_table->num_cols) {
            return TENZZA_SORT_ERR_INVALID_ARG;
        }
        const TenzzaColumnView &v = input_table->cols[ks.col_idx];
        if (v.row_count != n) return TENZZA_SORT_ERR_INVALID_ARG;
        if (v.dtype == TENZZA_DTYPE_VARCHAR && ks.collation_is_non_binary != 0u) {
            return TENZZA_SORT_ERR_NON_BINARY_COLLATION;
        }
        if (v.dtype == TENZZA_DTYPE_I128 || v.dtype > TENZZA_DTYPE_VARCHAR) {
            return TENZZA_SORT_ERR_UNSUPPORTED;
        }

        const bool is_flat_lex_dict =
            (ks.use_exact_lex_dict != 0u && v.storage_kind == TENZZA_STORAGE_FLAT);
        const bool is_trans_lex_dict =
            (v.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT &&
             v.dtype == TENZZA_DTYPE_VARCHAR && v.dict_is_canonical != 0u &&
             v.dict_is_sorted_lex != 0u);

        if (is_flat_lex_dict) {
            if (v.d_indexed_row_ids != nullptr) return TENZZA_SORT_ERR_UNSUPPORTED;
            if (v.dtype != TENZZA_DTYPE_VARCHAR && v.dtype != TENZZA_DTYPE_U32 &&
                v.dtype != TENZZA_DTYPE_I32) {
                return TENZZA_SORT_ERR_INVALID_ARG;
            }
            if (n > 0ULL && !v.d_data) return TENZZA_SORT_ERR_INVALID_ARG;
            kd.kind = kKeyKindExactLexDict;
            kd.dtype = TENZZA_DTYPE_U32;
            kd.lex_dict.is_transient = 0u;
            kd.lex_dict.codes = static_cast<const uint32_t *>(v.d_data);
            kd.lex_dict.valid_bits = v.d_valid_bits;
            keys_host[k] = kd;
        } else if (is_trans_lex_dict) {
            if (n > 0ULL && !v.d_dict_codes) return TENZZA_SORT_ERR_INVALID_ARG;
            kd.kind = kKeyKindExactLexDict;
            kd.dtype = TENZZA_DTYPE_U32;
            kd.lex_dict.is_transient = 1u;
            kd.lex_dict.cardinality = v.dict_cardinality;
            kd.lex_dict.codes = v.d_dict_codes;
            kd.lex_dict.valid_bits = v.d_valid_bits;
            kd.lex_dict.dict_valid_bits = v.d_dict_valid_bits;
            kd.lex_dict.indexed_row_ids = v.d_indexed_row_ids;
            keys_host[k] = kd;
        } else if (v.dtype == TENZZA_DTYPE_VARCHAR) {
            if (ks.use_exact_lex_dict != 0u) return TENZZA_SORT_ERR_UNSUPPORTED;
            if ((v.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF ||
                 v.storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF) &&
                device_id != 0) {
                return TENZZA_SORT_ERR_UNSUPPORTED;
            }
            TenzzaColumnView col_resolve = v;
            if ((col_resolve.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF ||
                 col_resolve.storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF) &&
                col_resolve.d_indexed_row_ids != nullptr && col_resolve.store_table_rows != 0ULL) {
                col_resolve.row_count = col_resolve.store_table_rows;
            }
            const int32_t rrc =
                tenzza::string::ext::ResolveStringInput(col_resolve, kd.str_in, str_pins);
            if (rrc != TENZZA_STRING_OK) return TENZZA_SORT_ERR_UNSUPPORTED;
            kd.kind = kKeyKindVarchar;
            kd.dtype = TENZZA_DTYPE_VARCHAR;
            kd.str_ext_row_ids = (v.storage_kind != TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT)
                                     ? v.d_indexed_row_ids
                                     : nullptr;
            keys_host[k] = kd;
        } else {
            if (ks.use_exact_lex_dict != 0u || v.d_indexed_row_ids != nullptr) {
                return TENZZA_SORT_ERR_UNSUPPORTED;
            }
            if (n > 0ULL) {
                bool col_comp = false;
                const int32_t rrc = tenzza::expr::ResolveCompressedOrFlatCol(
                    v, n, device_id, pins, kd.fixed_col, col_comp);
                if (rrc == TENZZA_EXPR_ERR_UNSUPPORTED) return TENZZA_SORT_ERR_UNSUPPORTED;
                if (rrc != TENZZA_EXPR_OK) return TENZZA_SORT_ERR_INVALID_ARG;
                kd.has_comp = col_comp ? 1u : 0u;
            }
            kd.kind = kKeyKindDirectFixed;
            kd.dtype = static_cast<uint8_t>(v.dtype);
            keys_host[k] = kd;
        }
    }
    return TENZZA_SORT_OK;
}

inline int32_t CompactActiveBitmaskRowsInPlace(const uint64_t *d_filter, uint64_t n,
                                               uint32_t *d_out_rows, BumpAlloc &ba,
                                               size_t temp_alloc, uint8_t *h_meta,
                                               hipStream_t st, uint64_t &active_cnt_out) {
    active_cnt_out = 0ULL;
    const size_t num_words = static_cast<size_t>((n + 63ULL) >> 6u);
    if (num_words == 0u) return TENZZA_SORT_OK;

    auto *d_wc = ba.Alloc<uint32_t>(num_words);
    auto *d_wo = ba.Alloc<uint32_t>(num_words);
    void *d_temp = ba.AllocBytes(temp_alloc);
    if (!d_wc || !d_wo || !d_temp) return TENZZA_SORT_ERR_DEVICE_ALLOC;

    const uint32_t grid = GridBlocksFor(num_words);
    BitmaskWordCountsKernel<<<grid, kBlockThreads, 0, st>>>(d_filter, n, num_words, d_wc);
    if (HipFail(hipGetLastError())) return TENZZA_SORT_ERR_KERNEL_LAUNCH;

    size_t exec_scan = temp_alloc;
    if (HipFail(tenzza::runtime::prim::ExclusiveSum(d_temp, exec_scan, d_wc, d_wo, num_words,
                                                    st))) {
        return TENZZA_SORT_ERR_KERNEL_LAUNCH;
    }
    auto *h_last = reinterpret_cast<uint32_t *>(h_meta);
    if (HipFail(hipMemcpyAsync(h_last, d_wo + (num_words - 1u), sizeof(uint32_t),
                               hipMemcpyDeviceToHost, st)) ||
        HipFail(hipMemcpyAsync(h_last + 1, d_wc + (num_words - 1u), sizeof(uint32_t),
                               hipMemcpyDeviceToHost, st)) ||
        HipFail(hipStreamSynchronize(st))) {
        return TENZZA_SORT_ERR_KERNEL_LAUNCH;
    }
    active_cnt_out = static_cast<uint64_t>(h_last[0]) + static_cast<uint64_t>(h_last[1]);
    if (active_cnt_out > 0ULL && d_out_rows != nullptr) {
        BitmaskExpandToRowsKernel<<<grid, kBlockThreads, 0, st>>>(d_filter, n, num_words, d_wo,
                                                                  d_out_rows);
        if (HipFail(hipGetLastError())) return TENZZA_SORT_ERR_KERNEL_LAUNCH;
    }
    return TENZZA_SORT_OK;
}

inline int32_t SortCandidatesAndSlice(
    const TopNKeyDev keys_host[TENZZA_SORT_MAX_KEYS], uint32_t num_keys,
    const std::vector<tenzza::expr::tiny::TinyAluProgV2> &expr_progs,
    const uint32_t *d_cand_rows_in, uint32_t cand_cnt, uint64_t offset_m, uint64_t slice_count,
    uint8_t stable_tiebreak, uint32_t *d_out_row_ids, int32_t device_id) {
    if (slice_count == 0ULL) return TENZZA_SORT_OK;
    if (!d_out_row_ids) return TENZZA_SORT_ERR_INVALID_ARG;
    if (offset_m >= static_cast<uint64_t>(cand_cnt) ||
        slice_count > static_cast<uint64_t>(cand_cnt) - offset_m) {
        return TENZZA_SORT_ERR_UNSUPPORTED;
    }

    size_t merge_temp = 0u;
    TinyTopNCandCompare dummy_cmp{nullptr, nullptr, num_keys, stable_tiebreak};
    if (HipFail(tenzza::runtime::prim::MergeSortPairs(
            nullptr, merge_temp, static_cast<uint32_t *>(nullptr),
            static_cast<uint32_t *>(nullptr), static_cast<size_t>(cand_cnt), dummy_cmp,
            nullptr))) {
        return TENZZA_SORT_ERR_KERNEL_LAUNCH;
    }
    const size_t merge_alloc = AlignUp(std::max<size_t>(merge_temp, kScratchAlign));

    uint32_t num_pre_eval_64 = 0u;
    uint32_t num_pre_eval_lo = 0u;
    for (uint32_t k = 0u; k < num_keys; ++k) {
        if (keys_host[k].kind != kKeyKindVarchar) {
            ++num_pre_eval_64;
        } else if (k == 0u) {
            ++num_pre_eval_64;
            ++num_pre_eval_lo;
        }
    }

    size_t need_dev = merge_alloc + kScratchAlign * 4u;
    size_t tmp = 0u;
    if (MulOverflow(expr_progs.size(), sizeof(tenzza::expr::tiny::TinyAluProgV2), &tmp) ||
        AddOverflow(need_dev, AlignUp(tmp), &need_dev)) {
        return TENZZA_SORT_ERR_DEVICE_ALLOC;
    }
    if (AddOverflow(need_dev, AlignUp(num_keys * sizeof(TopNKeyEvalArrays)), &need_dev)) {
        return TENZZA_SORT_ERR_DEVICE_ALLOC;
    }
    const size_t row_arr_b = AlignUp(static_cast<size_t>(cand_cnt) * sizeof(uint32_t));
    const size_t tier_arr_b = AlignUp(static_cast<size_t>(cand_cnt) * sizeof(uint8_t));
    const size_t u64_arr_b = AlignUp(static_cast<size_t>(cand_cnt) * sizeof(uint64_t));
    if (AddOverflow(need_dev, row_arr_b * 2u, &need_dev) ||
        AddOverflow(need_dev, (tier_arr_b + u64_arr_b) * num_pre_eval_64, &need_dev) ||
        AddOverflow(need_dev, u64_arr_b * num_pre_eval_lo, &need_dev)) {
        return TENZZA_SORT_ERR_DEVICE_ALLOC;
    }

    const size_t need_host =
        AlignUp(expr_progs.size() * sizeof(tenzza::expr::tiny::TinyAluProgV2) + 64u, 64u) +
        AlignUp(num_keys * sizeof(TopNKeyEvalArrays) + 64u, 64u) + 64u;

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(need_dev), need_dev,
                                                               device_id);
    if (!sc || !sc.Ensure(need_dev, need_host, device_id)) return TENZZA_SORT_ERR_DEVICE_ALLOC;
    hipStream_t st = sc.stream();
    StreamSyncGuard guard(st);
    if (!fence.Wait(st)) return TENZZA_SORT_ERR_KERNEL_LAUNCH;
    guard.dirty = true;

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    auto *d_flags = ba.Alloc<uint32_t>(4u);
    auto *d_sort_idx = ba.Alloc<uint32_t>(cand_cnt);
    auto *d_sort_rows = ba.Alloc<uint32_t>(cand_cnt);
    auto *d_key_evals = ba.Alloc<TopNKeyEvalArrays>(num_keys);
    tenzza::expr::tiny::TinyAluProgV2 *d_expr_progs =
        (!expr_progs.empty())
            ? ba.Alloc<tenzza::expr::tiny::TinyAluProgV2>(expr_progs.size())
            : nullptr;
    void *d_merge_temp = ba.AllocBytes(merge_alloc);
    if (!d_flags || !d_sort_idx || !d_sort_rows || !d_key_evals || !d_merge_temp ||
        (!expr_progs.empty() && !d_expr_progs)) {
        return TENZZA_SORT_ERR_DEVICE_ALLOC;
    }

    if (HipFail(hipMemsetAsync(d_flags, 0, sizeof(uint32_t) * 4u, st))) {
        return TENZZA_SORT_ERR_KERNEL_LAUNCH;
    }
    if (!expr_progs.empty()) {
        std::memcpy(sc.h_meta(), expr_progs.data(),
                    expr_progs.size() * sizeof(tenzza::expr::tiny::TinyAluProgV2));
        if (HipFail(hipMemcpyAsync(d_expr_progs, sc.h_meta(),
                                   expr_progs.size() * sizeof(tenzza::expr::tiny::TinyAluProgV2),
                                   hipMemcpyHostToDevice, st))) {
            return TENZZA_SORT_ERR_KERNEL_LAUNCH;
        }
    }

    TopNKeyEvalArrays h_evals[TENZZA_SORT_MAX_KEYS]{};
    const uint32_t eval_grid = GridBlocksFor(cand_cnt);
    for (uint32_t k = 0u; k < num_keys; ++k) {
        const TopNKeyDev &kd = keys_host[k];
        h_evals[k].kind = kd.kind;
        h_evals[k].descending = kd.descending;
        h_evals[k].nulls_last = kd.nulls_last;
        h_evals[k].str_in = kd.str_in;
        h_evals[k].str_ext_row_ids = kd.str_ext_row_ids;

        if (kd.kind == kKeyKindVarchar && k > 0u) {
            // Tie-breaker VARCHAR keys compare exact bytes/FSST on demand in comparator.
            h_evals[k].use_short_str = 0u;
            continue;
        }
        auto *d_t = ba.Alloc<uint8_t>(cand_cnt);
        auto *d_h = ba.Alloc<uint64_t>(cand_cnt);
        uint64_t *d_l = (kd.kind == kKeyKindVarchar) ? ba.Alloc<uint64_t>(cand_cnt) : nullptr;
        if (!d_t || !d_h || (kd.kind == kKeyKindVarchar && !d_l)) {
            return TENZZA_SORT_ERR_DEVICE_ALLOC;
        }
        h_evals[k].tiers = d_t;
        h_evals[k].hi = d_h;
        h_evals[k].lo = d_l;
        h_evals[k].use_short_str = (kd.kind == kKeyKindVarchar) ? 1u : 0u;

        if (kd.kind == kKeyKindExpr) {
            EvalKeyOnCandidatesKernel<kKeyKindExpr><<<eval_grid, kBlockThreads, 0, st>>>(
                kd, d_expr_progs + kd.expr_slot, d_cand_rows_in, cand_cnt, d_t, d_h, d_l, d_flags);
        } else if (kd.kind == kKeyKindDirectFixed) {
            EvalKeyOnCandidatesKernel<kKeyKindDirectFixed><<<eval_grid, kBlockThreads, 0, st>>>(
                kd, nullptr, d_cand_rows_in, cand_cnt, d_t, d_h, d_l, d_flags);
        } else if (kd.kind == kKeyKindExactLexDict) {
            EvalKeyOnCandidatesKernel<kKeyKindExactLexDict><<<eval_grid, kBlockThreads, 0, st>>>(
                kd, nullptr, d_cand_rows_in, cand_cnt, d_t, d_h, d_l, d_flags);
        } else {
            EvalKeyOnCandidatesKernel<kKeyKindVarchar><<<eval_grid, kBlockThreads, 0, st>>>(
                kd, nullptr, d_cand_rows_in, cand_cnt, d_t, d_h, d_l, d_flags);
        }
        if (HipFail(hipGetLastError())) return TENZZA_SORT_ERR_KERNEL_LAUNCH;
    }

    const size_t eval_meta_off =
        AlignUp(expr_progs.size() * sizeof(tenzza::expr::tiny::TinyAluProgV2) + 64u, 64u);
    std::memcpy(sc.h_meta() + eval_meta_off, h_evals, num_keys * sizeof(TopNKeyEvalArrays));
    if (HipFail(hipMemcpyAsync(d_key_evals, sc.h_meta() + eval_meta_off,
                               num_keys * sizeof(TopNKeyEvalArrays), hipMemcpyHostToDevice, st))) {
        return TENZZA_SORT_ERR_KERNEL_LAUNCH;
    }

    FillArangeU32Kernel<<<eval_grid, kBlockThreads, 0, st>>>(d_sort_idx, cand_cnt);
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(d_sort_rows, d_cand_rows_in,
                               static_cast<size_t>(cand_cnt) * sizeof(uint32_t),
                               hipMemcpyDeviceToDevice, st))) {
        return TENZZA_SORT_ERR_KERNEL_LAUNCH;
    }

    TinyTopNCandCompare cmp{d_key_evals, d_cand_rows_in, num_keys, stable_tiebreak};
    size_t exec_merge = merge_alloc;
    if (HipFail(tenzza::runtime::prim::MergeSortPairs(d_merge_temp, exec_merge, d_sort_idx,
                                                      d_sort_rows, static_cast<size_t>(cand_cnt),
                                                      cmp, st))) {
        return TENZZA_SORT_ERR_KERNEL_LAUNCH;
    }

    const size_t flag_off =
        eval_meta_off + AlignUp(num_keys * sizeof(TopNKeyEvalArrays) + 64u, 64u);
    auto *h_flags = reinterpret_cast<uint32_t *>(sc.h_meta() + flag_off);
    if (HipFail(hipMemcpyAsync(h_flags, d_flags, sizeof(uint32_t) * 3u, hipMemcpyDeviceToHost,
                               st)) ||
        HipFail(hipStreamSynchronize(st))) {
        return TENZZA_SORT_ERR_KERNEL_LAUNCH;
    }
    if (h_flags[0] != 0u || h_flags[1] != 0u || h_flags[2] != 0u) {
        guard.dirty = false;
        return TENZZA_SORT_ERR_UNSUPPORTED;
    }

    if (HipFail(hipMemcpyAsync(d_out_row_ids, d_sort_rows + offset_m,
                               static_cast<size_t>(slice_count) * sizeof(uint32_t),
                               hipMemcpyDeviceToDevice, st)) ||
        HipFail(hipStreamSynchronize(st))) {
        return TENZZA_SORT_ERR_KERNEL_LAUNCH;
    }
    guard.dirty = false;
    return TENZZA_SORT_OK;
}

inline int32_t RunSingleKeyRadixRegime(
    const TopNKeyDev &key0, const tenzza::expr::tiny::TinyAluProgV2 *h_prog0, uint64_t n,
    const uint64_t *d_filter_bits, uint64_t offset_m, uint64_t limit_k, uint32_t *d_out_row_ids,
    uint64_t *h_out_count, int32_t device_id) {
    uint64_t active_cnt = n;
    const size_t num_words = (d_filter_bits != nullptr) ? static_cast<size_t>((n + 63ULL) >> 6u) : 0u;
    size_t scan_temp = 0u;
    if (num_words > 0u) {
        if (HipFail(tenzza::runtime::prim::ExclusiveSum(
                nullptr, scan_temp, static_cast<const uint32_t *>(nullptr),
                static_cast<uint32_t *>(nullptr), num_words, nullptr))) {
            return TENZZA_SORT_ERR_KERNEL_LAUNCH;
        }
    }
    const size_t scan_alloc = (num_words > 0u) ? AlignUp(std::max<size_t>(scan_temp, kScratchAlign)) : 0u;
    const size_t wc_bytes = (num_words > 0u) ? AlignUp(num_words * sizeof(uint32_t)) : 0u;
    const size_t filter_rows_bytes =
        (d_filter_bits != nullptr)
            ? (AlignUp(static_cast<size_t>(n) * 4u) + wc_bytes * 2u + scan_alloc)
            : 0u;

    size_t radix_temp = 0u;
    size_t sel_temp = 0u;
    if (HipFail(tenzza::runtime::prim::RadixSortPairs(
            nullptr, radix_temp, static_cast<const uint64_t *>(nullptr),
            static_cast<uint64_t *>(nullptr), static_cast<const uint32_t *>(nullptr),
            static_cast<uint32_t *>(nullptr), static_cast<size_t>(n), false, nullptr)) ||
        HipFail(tenzza::runtime::prim::SelectFlagged(
            nullptr, sel_temp, static_cast<const uint32_t *>(nullptr),
            static_cast<const uint8_t *>(nullptr), static_cast<uint32_t *>(nullptr),
            static_cast<uint32_t *>(nullptr), static_cast<size_t>(n), nullptr))) {
        return TENZZA_SORT_ERR_KERNEL_LAUNCH;
    }
    const size_t prim_temp = AlignUp(std::max<size_t>({radix_temp, sel_temp, kScratchAlign}));
    const size_t u64_b = AlignUp(static_cast<size_t>(n) * sizeof(uint64_t));
    const size_t u32_b = AlignUp(static_cast<size_t>(n) * sizeof(uint32_t));
    const size_t u8_b = AlignUp(static_cast<size_t>(n) * sizeof(uint8_t));
    const size_t prog_b = (h_prog0 != nullptr) ? AlignUp(sizeof(*h_prog0)) : 0u;
    const size_t need_dev =
        filter_rows_bytes + u64_b * 2u + u32_b * 3u + u8_b * 2u + prog_b + prim_temp +
        kScratchAlign * 4u;
    const size_t need_host = AlignUp(prog_b + 64u, 64u) + 64u;

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(need_dev), need_dev,
                                                               device_id);
    if (!sc || !sc.Ensure(need_dev, need_host, device_id)) return TENZZA_SORT_ERR_DEVICE_ALLOC;
    hipStream_t st = sc.stream();
    StreamSyncGuard guard(st);
    if (!fence.Wait(st)) return TENZZA_SORT_ERR_KERNEL_LAUNCH;
    guard.dirty = true;

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    uint32_t *d_act_rows =
        (d_filter_bits != nullptr) ? ba.Alloc<uint32_t>(static_cast<size_t>(n)) : nullptr;
    auto *d_ord_a = ba.Alloc<uint64_t>(static_cast<size_t>(n));
    auto *d_ord_b = ba.Alloc<uint64_t>(static_cast<size_t>(n));
    auto *d_rows_a = ba.Alloc<uint32_t>(static_cast<size_t>(n));
    auto *d_rows_b = ba.Alloc<uint32_t>(static_cast<size_t>(n));
    auto *d_null_rows = ba.Alloc<uint32_t>(static_cast<size_t>(n));
    auto *d_vflag = ba.Alloc<uint8_t>(static_cast<size_t>(n));
    auto *d_nflag = ba.Alloc<uint8_t>(static_cast<size_t>(n));
    auto *d_flags = ba.Alloc<uint32_t>(4u);
    auto *d_sel_cnt = ba.Alloc<uint32_t>(2u);
    tenzza::expr::tiny::TinyAluProgV2 *d_prog0 =
        (h_prog0 != nullptr) ? ba.Alloc<tenzza::expr::tiny::TinyAluProgV2>(1u) : nullptr;
    void *d_temp = ba.AllocBytes(prim_temp);
    if (!d_ord_a || !d_ord_b || !d_rows_a || !d_rows_b || !d_null_rows || !d_vflag || !d_nflag ||
        !d_flags || !d_sel_cnt || !d_temp || (h_prog0 != nullptr && !d_prog0) ||
        (d_filter_bits != nullptr && !d_act_rows)) {
        return TENZZA_SORT_ERR_DEVICE_ALLOC;
    }

    if (d_filter_bits != nullptr) {
        const int32_t crc = CompactActiveBitmaskRowsInPlace(
            d_filter_bits, n, d_act_rows, ba, scan_alloc, sc.h_meta(), st, active_cnt);
        if (crc != TENZZA_SORT_OK) return crc;
    }
    if (offset_m >= active_cnt) {
        guard.dirty = false;
        *h_out_count = 0ULL;
        return TENZZA_SORT_OK;
    }
    const uint64_t slice_count = std::min<uint64_t>(limit_k, active_cnt - offset_m);
    if (!d_out_row_ids) return TENZZA_SORT_ERR_INVALID_ARG;

    if (HipFail(hipMemsetAsync(d_flags, 0, sizeof(uint32_t) * 4u, st))) {
        return TENZZA_SORT_ERR_KERNEL_LAUNCH;
    }
    if (h_prog0 != nullptr) {
        std::memcpy(sc.h_meta(), h_prog0, sizeof(*h_prog0));
        if (HipFail(hipMemcpyAsync(d_prog0, sc.h_meta(), sizeof(*h_prog0), hipMemcpyHostToDevice,
                                   st))) {
            return TENZZA_SORT_ERR_KERNEL_LAUNCH;
        }
    }

    const uint32_t grid = GridBlocksFor(active_cnt);
    if (key0.kind == kKeyKindExpr) {
        if (key0.has_comp != 0u) {
            EvalSingleKeyActiveRowsKernel<kKeyKindExpr, true><<<grid, kBlockThreads, 0, st>>>(
                key0, d_prog0, d_act_rows, active_cnt, d_ord_a, d_vflag, d_nflag, d_flags);
        } else {
            EvalSingleKeyActiveRowsKernel<kKeyKindExpr, false><<<grid, kBlockThreads, 0, st>>>(
                key0, d_prog0, d_act_rows, active_cnt, d_ord_a, d_vflag, d_nflag, d_flags);
        }
    } else if (key0.kind == kKeyKindDirectFixed) {
        if (key0.has_comp != 0u) {
            EvalSingleKeyActiveRowsKernel<kKeyKindDirectFixed, true>
                <<<grid, kBlockThreads, 0, st>>>(key0, nullptr, d_act_rows, active_cnt, d_ord_a,
                                                 d_vflag, d_nflag, d_flags);
        } else {
            EvalSingleKeyActiveRowsKernel<kKeyKindDirectFixed, false>
                <<<grid, kBlockThreads, 0, st>>>(key0, nullptr, d_act_rows, active_cnt, d_ord_a,
                                                 d_vflag, d_nflag, d_flags);
        }
    } else {
        EvalSingleKeyActiveRowsKernel<kKeyKindExactLexDict, false><<<grid, kBlockThreads, 0, st>>>(
            key0, nullptr, d_act_rows, active_cnt, d_ord_a, d_vflag, d_nflag, d_flags);
    }
    if (HipFail(hipGetLastError())) return TENZZA_SORT_ERR_KERNEL_LAUNCH;

    const size_t flag_off = AlignUp(prog_b + 64u, 64u);
    auto *h_flags = reinterpret_cast<uint32_t *>(sc.h_meta() + flag_off);
    if (HipFail(hipMemcpyAsync(h_flags, d_flags, sizeof(uint32_t) * 3u, hipMemcpyDeviceToHost,
                               st)) ||
        HipFail(hipStreamSynchronize(st))) {
        return TENZZA_SORT_ERR_KERNEL_LAUNCH;
    }
    if (h_flags[0] != 0u || h_flags[1] != 0u) {
        guard.dirty = false;
        return TENZZA_SORT_ERR_UNSUPPORTED;
    }

    const uint32_t *d_src_rows = d_act_rows;
    if (d_src_rows == nullptr) {
        FillArangeU32Kernel<<<grid, kBlockThreads, 0, st>>>(d_rows_a, active_cnt);
        if (HipFail(hipGetLastError())) return TENZZA_SORT_ERR_KERNEL_LAUNCH;
        d_src_rows = d_rows_a;
    }

    if (h_flags[2] == 0u) {
        // Zero NULLs fast path: single RadixSortPairs + slice.
        size_t exec_r = prim_temp;
        if (HipFail(tenzza::runtime::prim::RadixSortPairs(d_temp, exec_r, d_ord_a, d_ord_b,
                                                          d_src_rows, d_rows_b,
                                                          static_cast<size_t>(active_cnt), false,
                                                          st)) ||
            HipFail(hipMemcpyAsync(d_out_row_ids, d_rows_b + offset_m,
                                   static_cast<size_t>(slice_count) * sizeof(uint32_t),
                                   hipMemcpyDeviceToDevice, st)) ||
            HipFail(hipStreamSynchronize(st))) {
            return TENZZA_SORT_ERR_KERNEL_LAUNCH;
        }
        guard.dirty = false;
        *h_out_count = slice_count;
        return TENZZA_SORT_OK;
    }

    // Nullable path: partition valid and NULL rows preserving ascending row order, sort valid only.
    size_t exec_s = prim_temp;
    if (HipFail(tenzza::runtime::prim::SelectFlagged(d_temp, exec_s, d_ord_a, d_vflag, d_ord_b,
                                                     &d_sel_cnt[0],
                                                     static_cast<size_t>(active_cnt), st))) {
        return TENZZA_SORT_ERR_KERNEL_LAUNCH;
    }
    exec_s = prim_temp;
    if (HipFail(tenzza::runtime::prim::SelectFlagged(d_temp, exec_s, d_src_rows, d_vflag, d_rows_b,
                                                     &d_sel_cnt[0],
                                                     static_cast<size_t>(active_cnt), st))) {
        return TENZZA_SORT_ERR_KERNEL_LAUNCH;
    }
    exec_s = prim_temp;
    if (HipFail(tenzza::runtime::prim::SelectFlagged(d_temp, exec_s, d_src_rows, d_nflag,
                                                     d_null_rows, &d_sel_cnt[1],
                                                     static_cast<size_t>(active_cnt), st)) ||
        HipFail(hipMemcpyAsync(h_flags, d_sel_cnt, sizeof(uint32_t) * 2u, hipMemcpyDeviceToHost,
                               st)) ||
        HipFail(hipStreamSynchronize(st))) {
        return TENZZA_SORT_ERR_KERNEL_LAUNCH;
    }
    const uint64_t valid_cnt = static_cast<uint64_t>(h_flags[0]);
    const uint64_t null_cnt = static_cast<uint64_t>(h_flags[1]);

    if (valid_cnt > 0ULL) {
        size_t exec_r = prim_temp;
        if (HipFail(tenzza::runtime::prim::RadixSortPairs(d_temp, exec_r, d_ord_b, d_ord_a,
                                                          d_rows_b, d_rows_a,
                                                          static_cast<size_t>(valid_cnt), false,
                                                          st))) {
            return TENZZA_SORT_ERR_KERNEL_LAUNCH;
        }
    }

    const uint32_t *first_buf = (key0.nulls_last != 0u) ? d_rows_a : d_null_rows;
    const uint64_t first_cnt = (key0.nulls_last != 0u) ? valid_cnt : null_cnt;
    const uint32_t *second_buf = (key0.nulls_last != 0u) ? d_null_rows : d_rows_a;

    uint64_t copied = 0ULL;
    if (offset_m < first_cnt) {
        const uint64_t take = std::min<uint64_t>(slice_count, first_cnt - offset_m);
        if (HipFail(hipMemcpyAsync(d_out_row_ids, first_buf + offset_m,
                                   static_cast<size_t>(take) * sizeof(uint32_t),
                                   hipMemcpyDeviceToDevice, st))) {
            return TENZZA_SORT_ERR_KERNEL_LAUNCH;
        }
        copied += take;
    }
    if (copied < slice_count) {
        const uint64_t rem = slice_count - copied;
        const uint64_t sec_off = (offset_m > first_cnt) ? (offset_m - first_cnt) : 0ULL;
        if (HipFail(hipMemcpyAsync(d_out_row_ids + copied, second_buf + sec_off,
                                   static_cast<size_t>(rem) * sizeof(uint32_t),
                                   hipMemcpyDeviceToDevice, st))) {
            return TENZZA_SORT_ERR_KERNEL_LAUNCH;
        }
    }
    if (HipFail(hipStreamSynchronize(st))) return TENZZA_SORT_ERR_KERNEL_LAUNCH;
    guard.dirty = false;
    *h_out_count = slice_count;
    return TENZZA_SORT_OK;
}

} // namespace
} // namespace tenzza::sort::tiny_topn

extern "C" int32_t tenzza_sort_tiny_alu_topn(
    const TenzzaTableDesc *input_table, const TenzzaSortPlanDesc *plan,
    const TenzzaExprProgramDesc *const *key_expr_progs_or_null,
    const uint64_t *d_filter_bitmask_or_null, uint32_t *d_out_row_ids, uint64_t *h_out_count,
    int32_t device_id) {
    using namespace tenzza::sort::tiny_topn;
    if (!input_table || !plan || !h_out_count) return TENZZA_SORT_ERR_INVALID_ARG;
    *h_out_count = 0ULL;

    if (plan->num_keys == 0u || plan->num_keys > TENZZA_SORT_MAX_KEYS || !plan->keys) {
        return TENZZA_SORT_ERR_INVALID_ARG;
    }
    if (input_table->num_cols > 0u && !input_table->cols) return TENZZA_SORT_ERR_INVALID_ARG;
    if (plan->has_limit == 0u || plan->limit_k == 0ULL) return TENZZA_SORT_ERR_UNSUPPORTED;

    const uint64_t n = input_table->row_count;
    if (n > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return TENZZA_SORT_ERR_UNSUPPORTED;
    }
    if (tenzza::runtime::IsActiveThreadCancelled()) return TENZZA_ERR_CANCELLED;

    const int32_t drc = ValidateDevice(device_id);
    if (drc != TENZZA_SORT_OK) return drc;

    std::vector<std::shared_ptr<void>> pins;
    std::vector<std::shared_ptr<tenzza::string::ext::GpuColEntry>> str_pins;
    TopNKeyDev keys_host[TENZZA_SORT_MAX_KEYS]{};
    std::vector<tenzza::expr::tiny::TinyAluProgV2> expr_progs;
    const int32_t krc = ResolveAllTopNKeys(input_table, plan, key_expr_progs_or_null, device_id,
                                           pins, str_pins, keys_host, expr_progs);
    if (krc != TENZZA_SORT_OK) return krc;

    if (n == 0ULL) {
        *h_out_count = 0ULL;
        return TENZZA_SORT_OK;
    }

    const bool target_window_ok =
        (plan->offset_m <= kTopNMaxTargetK) &&
        (plan->limit_k <= kTopNMaxTargetK - plan->offset_m);

    // Regime B: Small N (<= 524,288) — compact active rows and exact multi-key MergeSortPairs.
    if (n <= kSmallRegimeMax) {
        tenzza::string::ext::ScopedDeviceBuf cand_buf(device_id);
        if (!cand_buf.Alloc(n * sizeof(uint32_t))) return TENZZA_SORT_ERR_DEVICE_ALLOC;
        auto *d_cand_rows = cand_buf.As<uint32_t>();
        uint64_t active_cnt = n;
        {
            const size_t num_words =
                (d_filter_bitmask_or_null != nullptr) ? static_cast<size_t>((n + 63ULL) >> 6u) : 0u;
            size_t scan_temp = 0u;
            if (num_words > 0u) {
                if (HipFail(tenzza::runtime::prim::ExclusiveSum(
                        nullptr, scan_temp, static_cast<const uint32_t *>(nullptr),
                        static_cast<uint32_t *>(nullptr), num_words, nullptr))) {
                    return TENZZA_SORT_ERR_KERNEL_LAUNCH;
                }
            }
            const size_t scan_alloc =
                (num_words > 0u) ? AlignUp(std::max<size_t>(scan_temp, kScratchAlign)) : 0u;
            const size_t need_dev =
                (num_words > 0u)
                    ? (AlignUp(num_words * sizeof(uint32_t)) * 2u + scan_alloc + kScratchAlign)
                    : kScratchAlign;
            DefaultStreamFence fence;
            auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(
                LaneForBytes(need_dev), need_dev, device_id);
            if (!sc || !sc.Ensure(need_dev, 64u, device_id)) return TENZZA_SORT_ERR_DEVICE_ALLOC;
            hipStream_t st = sc.stream();
            StreamSyncGuard guard(st);
            if (!fence.Wait(st)) return TENZZA_SORT_ERR_KERNEL_LAUNCH;
            guard.dirty = true;

            if (d_filter_bitmask_or_null != nullptr) {
                BumpAlloc ba(sc.d_base(), sc.d_cap());
                const int32_t crc = CompactActiveBitmaskRowsInPlace(
                    d_filter_bitmask_or_null, n, d_cand_rows, ba, scan_alloc, sc.h_meta(), st,
                    active_cnt);
                if (crc != TENZZA_SORT_OK) return crc;
            } else {
                FillArangeU32Kernel<<<GridBlocksFor(n), kBlockThreads, 0, st>>>(d_cand_rows, n);
                if (HipFail(hipGetLastError())) return TENZZA_SORT_ERR_KERNEL_LAUNCH;
            }
            if (HipFail(hipStreamSynchronize(st))) return TENZZA_SORT_ERR_KERNEL_LAUNCH;
            guard.dirty = false;
        }
        if (plan->offset_m >= active_cnt) {
            *h_out_count = 0ULL;
            return TENZZA_SORT_OK;
        }
        const uint64_t slice_count =
            std::min<uint64_t>(plan->limit_k, active_cnt - plan->offset_m);
        const int32_t src = SortCandidatesAndSlice(
            keys_host, plan->num_keys, expr_progs, d_cand_rows, static_cast<uint32_t>(active_cnt),
            plan->offset_m, slice_count, plan->stable_tiebreak, d_out_row_ids, device_id);
        if (src != TENZZA_SORT_OK) return src;
        *h_out_count = slice_count;
        return TENZZA_SORT_OK;
    }

    // Regime C: Medium N (524K..4M) with large LIMIT/OFFSET and single non-VARCHAR key -> RadixSort.
    if (!target_window_ok) {
        if (n <= kMedRadixMax && plan->num_keys == 1u && keys_host[0].kind != kKeyKindVarchar) {
            const tenzza::expr::tiny::TinyAluProgV2 *hp0 =
                (keys_host[0].kind == kKeyKindExpr) ? &expr_progs[keys_host[0].expr_slot] : nullptr;
            return RunSingleKeyRadixRegime(keys_host[0], hp0, n, d_filter_bitmask_or_null,
                                           plan->offset_m, plan->limit_k, d_out_row_ids,
                                           h_out_count, device_id);
        }
        return TENZZA_SORT_ERR_UNSUPPORTED;
    }

    // Regime A: Large N (> 524,288) with bounded Top-N (offset + limit <= 65,536).
    const uint64_t target_k = plan->offset_m + plan->limit_k;
    const TopNKeyDev &k0 = keys_host[0];
    const tenzza::expr::tiny::TinyAluProgV2 *h_prog0 =
        (k0.kind == kKeyKindExpr) ? &expr_progs[k0.expr_slot] : nullptr;

    tenzza::string::ext::ScopedDeviceBuf cand_buf(device_id);
    uint32_t cand_cnt = 0u;
    uint64_t slice_count = 0ULL;

    {
        const size_t prog0_b = (h_prog0 != nullptr) ? AlignUp(sizeof(*h_prog0)) : 0u;
        const size_t samp_b = AlignUp(static_cast<size_t>(kSampleSize) * sizeof(SampleEntry));
        const size_t lt_b = AlignUp(static_cast<size_t>(kCompactCap) * sizeof(uint32_t));
        const size_t eq_b = AlignUp(static_cast<size_t>(kCompactCap) * sizeof(uint32_t));
        const size_t need_dev = prog0_b + samp_b + lt_b + eq_b + kScratchAlign * 4u;
        const size_t need_host = AlignUp(prog0_b + 64u, 64u) + AlignUp(samp_b + 64u, 64u) + 128u;

        DefaultStreamFence fence;
        auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(need_dev), need_dev,
                                                                   device_id);
        if (!sc || !sc.Ensure(need_dev, need_host, device_id)) return TENZZA_SORT_ERR_DEVICE_ALLOC;
        hipStream_t st = sc.stream();
        StreamSyncGuard guard(st);
        if (!fence.Wait(st)) return TENZZA_SORT_ERR_KERNEL_LAUNCH;
        guard.dirty = true;

        BumpAlloc ba(sc.d_base(), sc.d_cap());
        tenzza::expr::tiny::TinyAluProgV2 *d_prog0 =
            (h_prog0 != nullptr) ? ba.Alloc<tenzza::expr::tiny::TinyAluProgV2>(1u) : nullptr;
        auto *d_samples = ba.Alloc<SampleEntry>(kSampleSize);
        auto *d_lt_rows = ba.Alloc<uint32_t>(kCompactCap);
        auto *d_eq_rows = ba.Alloc<uint32_t>(kCompactCap);
        auto *d_written = ba.Alloc<uint32_t>(2u);
        auto *d_counters = ba.Alloc<unsigned long long>(3u);
        auto *d_flags = ba.Alloc<uint32_t>(4u);
        if (!d_samples || !d_lt_rows || !d_eq_rows || !d_written || !d_counters || !d_flags ||
            (h_prog0 != nullptr && !d_prog0)) {
            return TENZZA_SORT_ERR_DEVICE_ALLOC;
        }

        if (h_prog0 != nullptr) {
            std::memcpy(sc.h_meta(), h_prog0, sizeof(*h_prog0));
            if (HipFail(hipMemcpyAsync(d_prog0, sc.h_meta(), sizeof(*h_prog0),
                                       hipMemcpyHostToDevice, st))) {
                return TENZZA_SORT_ERR_KERNEL_LAUNCH;
            }
        }
        if (HipFail(hipMemsetAsync(d_flags, 0, sizeof(uint32_t) * 4u, st))) {
            return TENZZA_SORT_ERR_KERNEL_LAUNCH;
        }

        // Pass 0: Stratified sample over key 0.
        const uint32_t samp_grid = GridBlocksFor(kSampleSize);
        if (k0.kind == kKeyKindExpr) {
            SampleKey0Kernel<kKeyKindExpr><<<samp_grid, kBlockThreads, 0, st>>>(
                k0, d_prog0, d_filter_bitmask_or_null, n, kSampleSize, d_samples, d_flags);
        } else if (k0.kind == kKeyKindDirectFixed) {
            SampleKey0Kernel<kKeyKindDirectFixed><<<samp_grid, kBlockThreads, 0, st>>>(
                k0, nullptr, d_filter_bitmask_or_null, n, kSampleSize, d_samples, d_flags);
        } else if (k0.kind == kKeyKindExactLexDict) {
            SampleKey0Kernel<kKeyKindExactLexDict><<<samp_grid, kBlockThreads, 0, st>>>(
                k0, nullptr, d_filter_bitmask_or_null, n, kSampleSize, d_samples, d_flags);
        } else {
            SampleKey0Kernel<kKeyKindVarchar><<<samp_grid, kBlockThreads, 0, st>>>(
                k0, nullptr, d_filter_bitmask_or_null, n, kSampleSize, d_samples, d_flags);
        }
        if (HipFail(hipGetLastError())) return TENZZA_SORT_ERR_KERNEL_LAUNCH;

        const size_t samp_host_off = AlignUp(prog0_b + 64u, 64u);
        const size_t stat_host_off = samp_host_off + AlignUp(samp_b + 64u, 64u);
        auto *h_samples = reinterpret_cast<SampleEntry *>(sc.h_meta() + samp_host_off);
        auto *h_flags = reinterpret_cast<uint32_t *>(sc.h_meta() + stat_host_off);

        if (HipFail(hipMemcpyAsync(h_samples, d_samples, kSampleSize * sizeof(SampleEntry),
                                   hipMemcpyDeviceToHost, st)) ||
            HipFail(hipMemcpyAsync(h_flags, d_flags, sizeof(uint32_t) * 3u, hipMemcpyDeviceToHost,
                                   st)) ||
            HipFail(hipStreamSynchronize(st))) {
            return TENZZA_SORT_ERR_KERNEL_LAUNCH;
        }
        if (h_flags[0] != 0u || h_flags[1] != 0u || h_flags[2] != 0u) {
            guard.dirty = false;
            return TENZZA_SORT_ERR_UNSUPPORTED;
        }

        // Compute conservative sample threshold on host.
        std::vector<TopNBound128> active_samp;
        active_samp.reserve(kSampleSize);
        for (uint32_t i = 0u; i < kSampleSize; ++i) {
            if (h_samples[i].active != 0u) {
                TopNBound128 b{};
                b.tier = h_samples[i].tier;
                b.hi = h_samples[i].hi;
                b.lo = h_samples[i].lo;
                active_samp.push_back(b);
            }
        }

        TopNBound128 thresh{};
        thresh.tier = 2u; // AcceptAll sentinel
        if (!active_samp.empty()) {
            const double expected =
                (static_cast<double>(target_k) * static_cast<double>(kSampleSize)) /
                static_cast<double>(n);
            const uint32_t slack = static_cast<uint32_t>(
                std::ceil(expected + 6.0 * std::sqrt(expected + 1.0) + 20.0));
            if (slack < active_samp.size()) {
                auto bound_less = [](const TopNBound128 &a, const TopNBound128 &b) {
                    return CompareBound128(a.tier, a.hi, a.lo, b) < 0;
                };
                std::nth_element(active_samp.begin(), active_samp.begin() + slack,
                                 active_samp.end(), bound_less);
                thresh = active_samp[slack];
            }
        }

        // Pass 1: Zero-materialization single-pass scan & compact against threshold.
        if (HipFail(hipMemsetAsync(d_written, 0, sizeof(uint32_t) * 2u, st)) ||
            HipFail(hipMemsetAsync(d_counters, 0, sizeof(unsigned long long) * 3u, st)) ||
            HipFail(hipMemsetAsync(d_flags, 0, sizeof(uint32_t) * 4u, st))) {
            return TENZZA_SORT_ERR_KERNEL_LAUNCH;
        }
        const volatile uint32_t *d_abort = tenzza::runtime::GetActiveThreadCancelFlag();
        const uint32_t scan_grid = GridBlocksFor(n);
        if (k0.kind == kKeyKindExpr) {
            if (k0.has_comp != 0u) {
                ScanFilterKey0Kernel<kKeyKindExpr, true><<<scan_grid, kBlockThreads, 0, st>>>(
                    k0, d_prog0, d_filter_bitmask_or_null, n, thresh, kCompactCap, d_lt_rows,
                    d_eq_rows, d_written, d_counters, d_flags, d_abort);
            } else {
                ScanFilterKey0Kernel<kKeyKindExpr, false><<<scan_grid, kBlockThreads, 0, st>>>(
                    k0, d_prog0, d_filter_bitmask_or_null, n, thresh, kCompactCap, d_lt_rows,
                    d_eq_rows, d_written, d_counters, d_flags, d_abort);
            }
        } else if (k0.kind == kKeyKindDirectFixed) {
            if (k0.has_comp != 0u) {
                ScanFilterKey0Kernel<kKeyKindDirectFixed, true>
                    <<<scan_grid, kBlockThreads, 0, st>>>(
                        k0, nullptr, d_filter_bitmask_or_null, n, thresh, kCompactCap, d_lt_rows,
                        d_eq_rows, d_written, d_counters, d_flags, d_abort);
            } else {
                ScanFilterKey0Kernel<kKeyKindDirectFixed, false>
                    <<<scan_grid, kBlockThreads, 0, st>>>(
                        k0, nullptr, d_filter_bitmask_or_null, n, thresh, kCompactCap, d_lt_rows,
                        d_eq_rows, d_written, d_counters, d_flags, d_abort);
            }
        } else if (k0.kind == kKeyKindExactLexDict) {
            ScanFilterKey0Kernel<kKeyKindExactLexDict, false><<<scan_grid, kBlockThreads, 0, st>>>(
                k0, nullptr, d_filter_bitmask_or_null, n, thresh, kCompactCap, d_lt_rows, d_eq_rows,
                d_written, d_counters, d_flags, d_abort);
        } else {
            ScanFilterKey0Kernel<kKeyKindVarchar, false><<<scan_grid, kBlockThreads, 0, st>>>(
                k0, nullptr, d_filter_bitmask_or_null, n, thresh, kCompactCap, d_lt_rows, d_eq_rows,
                d_written, d_counters, d_flags, d_abort);
        }
        if (HipFail(hipGetLastError())) return TENZZA_SORT_ERR_KERNEL_LAUNCH;

        auto *h_counters = reinterpret_cast<unsigned long long *>(sc.h_meta() + stat_host_off);
        auto *h_written = reinterpret_cast<uint32_t *>(sc.h_meta() + stat_host_off + 32u);
        auto *h_scan_flags = reinterpret_cast<uint32_t *>(sc.h_meta() + stat_host_off + 48u);
        if (HipFail(hipMemcpyAsync(h_counters, d_counters, sizeof(unsigned long long) * 3u,
                                   hipMemcpyDeviceToHost, st)) ||
            HipFail(hipMemcpyAsync(h_written, d_written, sizeof(uint32_t) * 2u,
                                   hipMemcpyDeviceToHost, st)) ||
            HipFail(hipMemcpyAsync(h_scan_flags, d_flags, sizeof(uint32_t) * 3u,
                                   hipMemcpyDeviceToHost, st)) ||
            HipFail(hipStreamSynchronize(st))) {
            return TENZZA_SORT_ERR_KERNEL_LAUNCH;
        }
        if (tenzza::runtime::IsActiveThreadCancelled()) {
            guard.dirty = false;
            return TENZZA_ERR_CANCELLED;
        }
        if (h_scan_flags[0] != 0u || h_scan_flags[1] != 0u || h_scan_flags[2] != 0u) {
            guard.dirty = false;
            return TENZZA_SORT_ERR_UNSUPPORTED;
        }

        const uint64_t active_cnt = static_cast<uint64_t>(h_counters[0]);
        const uint64_t strict_lt = static_cast<uint64_t>(h_counters[1]);
        const uint64_t eq_cnt = static_cast<uint64_t>(h_counters[2]);
        const uint64_t lt_written = static_cast<uint64_t>(h_written[0]);
        const uint64_t eq_written = static_cast<uint64_t>(h_written[1]);

        if (plan->offset_m >= active_cnt) {
            guard.dirty = false;
            *h_out_count = 0ULL;
            return TENZZA_SORT_OK;
        }
        slice_count = std::min<uint64_t>(plan->limit_k, active_cnt - plan->offset_m);

        // Exact completeness verification and copy of surviving candidates out of scratch lease.
        bool take_eq = false;
        if (thresh.tier == 2u) {
            if (active_cnt > kCompactCap || lt_written != active_cnt) {
                guard.dirty = false;
                return TENZZA_SORT_ERR_UNSUPPORTED;
            }
            cand_cnt = static_cast<uint32_t>(active_cnt);
        } else if (strict_lt >= target_k && strict_lt <= kCompactCap && lt_written == strict_lt) {
            cand_cnt = static_cast<uint32_t>(strict_lt);
        } else if (strict_lt + eq_cnt >= target_k && (strict_lt + eq_cnt) <= kCompactCap &&
                   lt_written == strict_lt && eq_written == eq_cnt) {
            cand_cnt = static_cast<uint32_t>(strict_lt + eq_cnt);
            take_eq = (eq_cnt > 0ULL);
        } else if (strict_lt == active_cnt && active_cnt <= kCompactCap &&
                   lt_written == active_cnt) {
            cand_cnt = static_cast<uint32_t>(active_cnt);
        } else if (strict_lt + eq_cnt == active_cnt && active_cnt <= kCompactCap &&
                   lt_written == strict_lt && eq_written == eq_cnt) {
            cand_cnt = static_cast<uint32_t>(active_cnt);
            take_eq = (eq_cnt > 0ULL);
        } else {
            guard.dirty = false;
            return TENZZA_SORT_ERR_UNSUPPORTED;
        }

        if (!cand_buf.Alloc(static_cast<uint64_t>(cand_cnt) * sizeof(uint32_t))) {
            guard.dirty = false;
            return TENZZA_SORT_ERR_DEVICE_ALLOC;
        }
        auto *d_cands_dst = cand_buf.As<uint32_t>();
        const uint64_t lt_copy = take_eq ? strict_lt : static_cast<uint64_t>(cand_cnt);
        if (lt_copy > 0ULL &&
            HipFail(hipMemcpyAsync(d_cands_dst, d_lt_rows,
                                   static_cast<size_t>(lt_copy) * sizeof(uint32_t),
                                   hipMemcpyDeviceToDevice, st))) {
            return TENZZA_SORT_ERR_KERNEL_LAUNCH;
        }
        if (take_eq &&
            HipFail(hipMemcpyAsync(d_cands_dst + strict_lt, d_eq_rows,
                                   static_cast<size_t>(eq_cnt) * sizeof(uint32_t),
                                   hipMemcpyDeviceToDevice, st))) {
            return TENZZA_SORT_ERR_KERNEL_LAUNCH;
        }
        if (HipFail(hipStreamSynchronize(st))) return TENZZA_SORT_ERR_KERNEL_LAUNCH;
        guard.dirty = false;
    }

    // Pass 2: Evaluate all K keys on surviving candidates and resolve exact multi-key Top-N.
    const int32_t src = SortCandidatesAndSlice(
        keys_host, plan->num_keys, expr_progs, cand_buf.As<uint32_t>(), cand_cnt, plan->offset_m,
        slice_count, plan->stable_tiebreak, d_out_row_ids, device_id);
    if (src != TENZZA_SORT_OK) return src;
    *h_out_count = slice_count;
    return TENZZA_SORT_OK;
}
