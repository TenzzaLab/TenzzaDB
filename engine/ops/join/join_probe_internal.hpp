// SPDX-License-Identifier: Apache-2.0
// Shared CoreProbeParams, device candidate helpers, ZeroMat device accumulators,
// J3 host sizing utilities, and cross-TU probe launch declarations.
#pragma once

#include "ops/join/join_build_probe_internal.hpp"
#include "runtime/cancellation.hpp"

namespace tenzza::join::core {

#include "ops/join/join_zeromat_agg.hpp"

struct CoreProbeParams {
    const JoinKeyColumnDevice *bkeys, *pkeys;
    uint32_t nk, ndf_mask;
    int32_t join_kind;
    uint64_t build_rows, probe_rows, cap_mask, max_out_cap;
    const JoinHashSlot16 *slots;
    const uint32_t *dup_next;
    const uint64_t *dir_hashes;
    uint32_t *bmatched_bits;
    const uint32_t *b_has_null;
    JoinBloomDev bloom;
    const InlineExprBundle *res_expr;
    const MultiTableColDev *cols;
    const uint32_t *prow_map, *brow_map;
    int32_t *p_out, *b_out;
    uint8_t *mark_vals, *mark_vb;
    U64 *write_pos, *bloom_pruned;
    uint32_t *single_err, *ovf_flag;
    ZeroMatAggCtxDev agg;
    const uint8_t *tail_ops;
    uint32_t tail_count;
    const uint64_t *probe_fmask;
    uint64_t *bitmask_out;
    const volatile uint32_t *d_abort_flag;
    uint8_t inline_key_mode; // 0=hash64, 1=<=32b tagged inline key, 2=64b inline key + side-slot sl[cap]
    uint8_t _inline_pad[7];
};

__host__ __device__ __forceinline__ bool IsInline32JoinKeyDType(int32_t dt) {
    return dt == TENZZA_DTYPE_I8 || dt == TENZZA_DTYPE_I16 || dt == TENZZA_DTYPE_I32 ||
           dt == TENZZA_DTYPE_U8 || dt == TENZZA_DTYPE_U16 || dt == TENZZA_DTYPE_U32 ||
           dt == TENZZA_DTYPE_BOOL || dt == TENZZA_DTYPE_F32;
}

__host__ __device__ __forceinline__ uint8_t SelectInlineKeyMode(int32_t dt) {
    if (!IsFixed64JoinKeyDType(dt)) return 0u;
    return IsInline32JoinKeyDType(dt) ? 1u : 2u;
}

__device__ __forceinline__ uint64_t EncodeInlineKeyTag(uint8_t inline_mode, uint64_t canon_k0) {
    return (inline_mode == 1u) ? (0x100000000ULL | (canon_k0 & 0xFFFFFFFFULL)) : canon_k0;
}

__device__ __forceinline__ uint32_t LookupInlineOpenAddr(const JoinHashSlot16 *ht,
                                                         uint64_t mask, uint8_t inline_mode,
                                                         uint64_t pk0, uint64_t ph,
                                                         uint32_t &snext) {
    if (inline_mode == 2u && pk0 == 0ULL) {
        const JoinHashSlot16 z = ht[mask + 1ULL];
        snext = z.next_dup;
        return z.build_row_id;
    }
    const uint64_t tag = (inline_mode == 0u) ? ph : EncodeInlineKeyTag(inline_mode, pk0);
    for (uint64_t pos = ph & mask;; pos = (pos + 1ULL) & mask) {
        const JoinHashSlot16 s = ht[pos];
        if (s.hash64 == 0ULL) { snext = kNoNextDup; return kEmptyRowId; }
        if (s.hash64 == tag) { snext = s.next_dup; return s.build_row_id; }
    }
}

// ROCm wave32/wave64 & CUDA warp-shuffle / wave-ballot primitives.
#if defined(TENZZA_GPU_BACKEND_ROCM) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
using JoinWaveMask = unsigned long long;
__device__ __forceinline__ uint32_t JoinWarpSize() { return static_cast<uint32_t>(warpSize); }
__device__ __forceinline__ JoinWaveMask JoinWarpBallot(bool pred) {
    return static_cast<JoinWaveMask>(__ballot(pred));
}
__device__ __forceinline__ uint32_t JoinWarpInclScanU32(uint32_t v, uint32_t lane, uint32_t ws) {
    for (uint32_t off = 1u; off < ws; off <<= 1u) {
        const uint32_t up =
            static_cast<uint32_t>(__shfl_up(static_cast<int>(v), static_cast<int>(off)));
        if (lane >= off) v += up;
    }
    return v;
}
__device__ __forceinline__ uint32_t JoinWarpOrU32(uint32_t v, uint32_t ws) {
    for (uint32_t off = ws >> 1u; off > 0u; off >>= 1u) {
        v |= static_cast<uint32_t>(__shfl_xor(static_cast<int>(v), static_cast<int>(off)));
    }
    return v;
}
#else
using JoinWaveMask = unsigned int;
__device__ __forceinline__ uint32_t JoinWarpSize() { return 32u; }
__device__ __forceinline__ JoinWaveMask JoinWarpBallot(bool pred) {
    return __ballot_sync(0xFFFFFFFFu, pred);
}
__device__ __forceinline__ uint32_t JoinWarpInclScanU32(uint32_t v, uint32_t lane,
                                                        uint32_t /*ws*/) {
    #pragma unroll
    for (uint32_t off = 1u; off < 32u; off <<= 1u) {
        const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, v, off);
        if (lane >= off) v += up;
    }
    return v;
}
__device__ __forceinline__ uint32_t JoinWarpOrU32(uint32_t v, uint32_t /*ws*/) {
    #pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1u) {
        v |= __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}
#endif

// Double-buffered SMEM layout for 2-barrier warp-shuffle block exclusive scan + flag OR + reserve.
struct JoinBlockScanSmem {
    uint32_t wsum[2][8];
    uint32_t wflags[2][8];
    uint64_t base[2];
    uint32_t total[2];
    uint32_t or_flags[2];
};

__device__ __forceinline__ uint32_t BlockExclScan256Reserve(
    uint32_t my_sum, uint32_t my_flags, uint32_t buf_idx, JoinBlockScanSmem &s,
    U64 *write_pos, uint32_t &bt_out, uint32_t &or_flags_out, uint64_t &base_out) {
    const uint32_t tid = threadIdx.x;
    const uint32_t ws = JoinWarpSize();
    const uint32_t lane = tid & (ws - 1u);
    const uint32_t wid = tid / ws;
    const uint32_t nwarps = kBlockThreads / ws;
    const uint32_t inc = JoinWarpInclScanU32(my_sum, lane, ws);
    const uint32_t w_or = JoinWarpOrU32(my_flags, ws);
    if (lane == ws - 1u) {
        s.wsum[buf_idx][wid] = inc;
        s.wflags[buf_idx][wid] = w_or;
    }
    __syncthreads();
    if (tid == 0u) {
        uint32_t running = 0u;
        uint32_t acc_flags = 0u;
        for (uint32_t w = 0u; w < nwarps; ++w) {
            const uint32_t x = s.wsum[buf_idx][w];
            s.wsum[buf_idx][w] = running;
            running += x;
            acc_flags |= s.wflags[buf_idx][w];
        }
        s.total[buf_idx] = running;
        s.or_flags[buf_idx] = acc_flags;
        s.base[buf_idx] =
            running ? static_cast<uint64_t>(atomicAdd(write_pos, static_cast<U64>(running))) : 0ULL;
    }
    __syncthreads();
    bt_out = s.total[buf_idx];
    or_flags_out = s.or_flags[buf_idx];
    base_out = s.base[buf_idx];
    return (inc - my_sum) + s.wsum[buf_idx][wid];
}

__device__ __forceinline__ uint64_t PackBlockMaskBits256(bool keep, uint64_t block_base_row,
                                                         uint64_t total_rows, uint32_t *s_w32,
                                                         uint64_t *bitmask_out) {
    const uint32_t tid = threadIdx.x;
    const uint32_t ws = JoinWarpSize();
    const uint32_t lane = tid & (ws - 1u);
    const uint32_t wid = tid / ws;
    const JoinWaveMask bm = JoinWarpBallot(keep);
    if (ws == 64u) {
        uint64_t cnt = 0ULL;
        if (lane == 0u) {
            const uint64_t w_idx = (block_base_row >> 6u) + static_cast<uint64_t>(wid);
            if (w_idx < BitWords(total_rows)) {
                const uint64_t word = static_cast<uint64_t>(bm);
                bitmask_out[w_idx] = word;
                cnt = static_cast<uint64_t>(__popcll(static_cast<U64>(word)));
            }
        }
        return cnt;
    }
    if (lane == 0u) s_w32[wid] = static_cast<uint32_t>(bm);
    __syncthreads();
    uint64_t cnt = 0ULL;
    if (tid < 4u) {
        const uint64_t w_idx = (block_base_row >> 6u) + static_cast<uint64_t>(tid);
        if (w_idx < BitWords(total_rows)) {
            const uint64_t lo = static_cast<uint64_t>(s_w32[tid * 2u]);
            const uint64_t hi = static_cast<uint64_t>(s_w32[tid * 2u + 1u]);
            const uint64_t word = lo | (hi << 32u);
            bitmask_out[w_idx] = word;
            cnt = static_cast<uint64_t>(__popcll(static_cast<U64>(word)));
        }
    }
    __syncthreads();
    return cnt;
}

__device__ inline uint32_t LookupOpenAddr(const JoinHashSlot16 *sl, uint64_t mask, uint64_t h,
                                          uint32_t &snext) {
    for (uint64_t pos = h & mask;; pos = (pos + 1ULL) & mask) {
        const JoinHashSlot16 s = sl[pos];
        if (s.hash64 == 0ULL) { snext = kNoNextDup; return kEmptyRowId; }
        if (s.hash64 == h) { snext = s.next_dup; return s.build_row_id; }
    }
}
// Only equality keys participate in the hash. Test every other comparison
// before publishing a match, marking an outer row, or stopping a SEMI probe.
inline __device__ __noinline__ bool MatchJoinKeyTail(const CoreProbeParams &pm, uint64_t brow, uint64_t prow) {
    for (uint32_t i = 0u; i < pm.tail_count; ++i) {
        const auto &b = pm.bkeys[pm.nk + i];
        const auto &p = pm.pkeys[pm.nk + i];
        if (CompareKeyPair3Val(b, brow, p, prow, pm.tail_ops[i], b.is_not_distinct_from != 0u) != 1) return false;
    }
    return true;
}

template <bool kDirBkt>
__device__ inline int CheckCandidate(const CoreProbeParams &pm, uint32_t cur, uint64_t ph,
                                     uint64_t prow, bool single_fixed,
                                     const JoinFixedKeyView &bkey0, uint64_t probe_k0,
                                     uint64_t &bo) {
    if constexpr (kDirBkt) {
        if (pm.inline_key_mode != 0u) {
            if (pm.dir_hashes[cur] != probe_k0) return 0;
        } else if (pm.dir_hashes[cur] != ph) {
            return 0;
        }
    }
    bo = pm.brow_map ? static_cast<uint64_t>(pm.brow_map[cur]) : static_cast<uint64_t>(cur);
    if (pm.inline_key_mode == 0u) {
        if (single_fixed) {
            if (LoadCanonicalFixedKey64Fast(bkey0, bo) != probe_k0) return 0;
        } else if (!VerifyJoinRowPairExactCold(pm.bkeys, bo, pm.pkeys, prow, pm.nk, pm.ndf_mask)) {
            return 0;
        }
    }
    if (pm.tail_count && !MatchJoinKeyTail(pm, bo, prow)) return 0;
    const int32_t rids[2] = {static_cast<int32_t>(bo), static_cast<int32_t>(prow)};
    return EvalResidual3Valued(pm.res_expr, pm.cols, rids, pm.ovf_flag);
}

inline constexpr uint32_t kJ3MaxParts = 1u << kMaxJ3PartBits; // 1024 (4 KiB SMEM histogram)

struct alignas(8) J3PartEntry {
    uint32_t hash32;
    uint32_t row_id;
};
static_assert(sizeof(J3PartEntry) == 8u, "J3PartEntry must be 8 bytes");

struct alignas(8) J3ChainSlot8 {
    uint32_t hash32;
    uint32_t head;
};
static_assert(sizeof(J3ChainSlot8) == 8u, "J3ChainSlot8 must be 8 bytes");

struct J3WavePartDesc {
    uint32_t b_start;
    uint32_t b_count;
    uint32_t p_start;
    uint32_t p_count;
    uint64_t ht_slot_off;
    uint32_t ht_mask;
    uint32_t dup_off;
    uint32_t build_blk_start;
    uint32_t build_blk_end;
    uint32_t probe_blk_start;
    uint32_t probe_blk_end;
};

__device__ __forceinline__ uint32_t J3Hash32FromHash64(uint64_t h) {
    const uint32_t h32 = static_cast<uint32_t>(h);
    return (h32 == 0u) ? 1u : h32;
}

__device__ __forceinline__ uint32_t J3HashKey32(uint32_t k) {
    uint32_t x = k + 0x9E3779B9u;
    x = (x ^ (x >> 16u)) * 0x85EBCA6Bu;
    x = (x ^ (x >> 13u)) * 0xC2B2AE35u;
    return x ^ (x >> 16u);
}

inline uint8_t ChooseJ3InlineKeyMode(const TenzzaJoinPlanDesc *plan,
                                     const std::vector<JoinKeyColumnDevice> &hb,
                                     const std::vector<JoinKeyColumnDevice> &hp,
                                     uint32_t equi_nk, uint32_t tail_count) {
    if (equi_nk != 1u || hb.empty() || hp.empty()) return 0u;
    if ((tail_count ? 0u : plan->is_not_distinct_from_mask) != 0u) return 0u;
    if (hb[0].is_not_distinct_from != 0u || hp[0].is_not_distinct_from != 0u) return 0u;
    if (hb[0].dtype != hp[0].dtype || !IsFixed64JoinKeyDType(hb[0].dtype)) return 0u;
    return IsInline32JoinKeyDType(hb[0].dtype) ? 1u : 2u;
}

__device__ __forceinline__ uint64_t HashDualFixedKeys(uint64_t k0, uint64_t k1) {
    uint64_t h = CombineHash64(0x243F6A8885A308D3ULL, SplitMix64(k0));
    h = CombineHash64(h, SplitMix64(k1));
    return (h == 0ULL) ? 1ULL : h;
}

inline uint64_t J3PartSlotsFor(uint64_t bc) {
    return (bc == 0ULL) ? 0ULL : NextPow2(std::max<uint64_t>(64ULL, bc + (bc >> 1u) + 1ULL));
}

inline bool J3ProbeCanHaveInactive(const TenzzaJoinPlanDesc *plan,
                                   const std::vector<JoinKeyColumnDevice> &hp,
                                   uint32_t equi_nk, uint32_t tail_count) {
    const bool jk_needs =
        (plan->join_kind == TENZZA_JOIN_LEFT || plan->join_kind == TENZZA_JOIN_FULL ||
         plan->join_kind == TENZZA_JOIN_ANTI || plan->join_kind == TENZZA_JOIN_MARK ||
         plan->join_kind == TENZZA_JOIN_SINGLE);
    if (!jk_needs) return false;
    if (MakeBloomDev(plan->bloom_pushdown_or_null).enabled) return true;
    const uint32_t ndfm = tail_count ? 0u : plan->is_not_distinct_from_mask;
    for (uint32_t k = 0u; k < equi_nk; ++k) {
        const bool ndf = (hp[k].is_not_distinct_from != 0u) || IsNotDistinctFromBit(ndfm, k);
        if (!ndf && hp[k].has_nulls != 0u) return true;
    }
    return false;
}

inline bool J3ShouldCacheHashes(const TenzzaJoinPlanDesc *plan,
                                const std::vector<JoinKeyColumnDevice> &hb,
                                const std::vector<JoinKeyColumnDevice> &hp,
                                uint32_t equi_nk, uint64_t brows, uint64_t prows) {
    bool has_wide = false;
    for (uint32_t k = 0u; k < equi_nk; ++k) {
        if (!IsFixed64JoinKeyDType(hb[k].dtype) || !IsFixed64JoinKeyDType(hp[k].dtype)) {
            has_wide = true;
            break;
        }
    }
    if (equi_nk <= 2u && !has_wide) return false;
    const uint64_t max_rows = std::max(brows, prows);
    const uint64_t hash_bytes = max_rows * sizeof(uint64_t);
    if (hash_bytes > (512ULL << 20)) return false;
    if (plan->vram_budget_bytes > 0ULL && hash_bytes * 2ULL > plan->vram_budget_bytes) return false;
    return true;
}

inline uint32_t ChooseJ3PartBits(const TenzzaJoinPlanDesc *p, uint64_t brows, bool dedup_build,
                                 int32_t dev) {
    const auto &prof = tenzza::runtime::hw::GetGpuDeviceProfile(dev);
    const uint32_t max_bits = (prof.max_shared_mem_per_block >= 16384u) ? kMaxJ3PartBits : 8u;
    if (p->partition_bits > 0u) {
        return std::min<uint32_t>(max_bits, std::max<uint32_t>(1u, p->partition_bits));
    }
    const uint64_t l2_target = prof.L2PartitionTargetBytes();
    const uint64_t vram_part_cap = (p->vram_budget_bytes > 0ULL) ? (p->vram_budget_bytes / 4ULL) : 0ULL;
    uint32_t bits = std::min<uint32_t>(max_bits, 6u);
    while (bits < max_bits) {
        const uint64_t p_rows = (brows + (1ULL << bits) - 1ULL) >> bits;
        const uint64_t p_ht = J3PartSlotsFor(p_rows) * sizeof(J3ChainSlot8) +
                              (dedup_build ? 0ULL : p_rows * sizeof(uint32_t));
        const bool fits_l2 = (p_ht <= l2_target);
        const bool fits_vram = (vram_part_cap == 0ULL || p_ht <= vram_part_cap);
        if (fits_l2 && fits_vram) break;
        ++bits;
    }
    return bits;
}

inline uint32_t ChooseJ3HistBlocks(uint64_t rows, int32_t dev) {
    if (rows == 0ULL) return 1u;
    const auto &prof = tenzza::runtime::hw::GetGpuDeviceProfile(dev);
    const uint32_t max_g = std::min<uint32_t>(256u, std::max<uint32_t>(16u, prof.multiprocessor_count * 2u));
    const uint64_t need_g = (rows + 4095ULL) / 4096ULL;
    return static_cast<uint32_t>(std::max<uint64_t>(1ULL, std::min<uint64_t>(need_g, max_g)));
}

__host__ __device__ __forceinline__ uint32_t Align16U32(uint32_t n) { return (n + 15u) & ~15u; }

__host__ __device__ __forceinline__ uint32_t ZeroMatFastSmemBytes(uint32_t slots, uint32_t na) {
    if (slots == 0u) return 0u;
    const uint32_t total = slots + 2u;
    uint32_t off = Align16U32(slots * static_cast<uint32_t>(sizeof(uint64_t)));
    off += Align16U32(total * static_cast<uint32_t>(sizeof(int32_t)));
    off += Align16U32(total * static_cast<uint32_t>(sizeof(int32_t)));
    off += 16u;
    off += Align16U32(total * na * static_cast<uint32_t>(sizeof(ZeroMatAggSlot)));
    return off;
}

// Cross-TU opt-in inline-key HT builder (defined in join_build_core.hip; leaves
// LaunchBuildHashTableAsync in join_build_probe_internal.hpp 100% untouched).
int32_t LaunchBuildHashTableInlineKeyAsync(const JoinFixedKeyView &bkey0, uint64_t brows,
                                           uint64_t ht_cap, bool dedup_build, bool dir_bkt,
                                           uint8_t inline_key_mode, JoinHashSlot16 *d_sl,
                                           uint32_t *d_dn, uint64_t *d_dh,
                                           uint32_t *d_build_null_or_null,
                                           uint32_t *d_max_chain, hipStream_t st);

// Cross-TU entry points implemented in join_probe_fast_grouped.hip,
// join_probe_fast_ungrouped.hip, and join_partitioned_j3.hip.
void LaunchCoreProbeFastZeroMatGrouped(
    bool use_smem, bool dir_bkt, bool dedup_build, uint32_t pg, size_t dyn_smem, hipStream_t st,
    const CoreProbeParams &pm, const JoinFixedKeyView &bkey0, const JoinFixedKeyView &pkey0,
    const JoinFixedKeyView &gkey0, uint8_t gkey0_tbl, uint8_t gkey0_same_as_probe,
    uint32_t zm_smem_slots, uint32_t zm_smem_off);

void LaunchCoreProbeFastZeroMatUngrouped(
    bool use_smem, bool dir_bkt, bool dedup_build, uint32_t pg, size_t dyn_smem, hipStream_t st,
    const CoreProbeParams &pm, const JoinFixedKeyView &bkey0, const JoinFixedKeyView &pkey0,
    const JoinFixedKeyView &gkey0, uint32_t zm_smem_off);

void LaunchCoreProbeFastPairs(bool use_smem, bool dir_bkt, uint32_t pg, size_t dyn_smem,
                              hipStream_t st, const CoreProbeParams &pm,
                              const JoinFixedKeyView &bkey0, const JoinFixedKeyView &pkey0);

size_t ZeroMatFinalizeReserveBytes(const PreparedZeroMatHost &z);

int32_t ExecuteCoreJ3Partitioned(const TenzzaJoinPlanDesc *plan, uint64_t brows, uint64_t prows,
                                 bool dedup_build, bool bitmask_out, bool zero_mat,
                                 bool need_inactive, bool cache_hashes, uint8_t j3_key_mode,
                                 uint32_t pbits, uint32_t b_hist_blks, uint32_t p_hist_blks,
                                 size_t scan_tb, const PreparedZeroMatHost &za,
                                 CoreProbeParams &pm, uint32_t *d_u32, U64 *d_u64,
                                 BumpAlloc &ba, OwnedTempPool &fb, hipStream_t st, int32_t dev);

} // namespace tenzza::join::core
