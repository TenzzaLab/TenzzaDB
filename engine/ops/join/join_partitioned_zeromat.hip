// SPDX-License-Identifier: Apache-2.0
// Partitioned Hash Join & L2-Resident Broadcast Join fused directly into
// Zero-Materialization Aggregation Sink (INNER / LEFT / SEMI / ANTI / MARK).
// Supports direct FIXED_COMP reads, TinyAlu V2 residual/key/agg expressions,
// and order-preserving ShortStrKey128 group keys with zero (probe_id, build_id)
// pair materialization. Hardware-agnostic L2 sizing via DeviceContext.
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).

#include "tenzza_join_api.h"
#include "ops/join/join_probe_internal.hpp"
#include "runtime/gpu_device_profile.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

namespace tenzza::join::core {
namespace {

#include "ops/join/join_zeromat_finalize.hpp"

constexpr uint32_t kPzMaxParts = 512u;
constexpr uint32_t kPzMinPartBits = 4u;
constexpr uint32_t kPzMaxPartBits = 9u;
constexpr uint32_t kPzSmemPreAggBytes = 8192u;

struct PzResidualEvalDev {
    const InlineExprBundle *res_expr;
    const tenzza::expr::tiny::TinyAluProgV2 *tiny_res;
    uint8_t tiny_res_tbl;
    uint8_t _pad[7];
};

__device__ __forceinline__ int EvalPzResidual3Val(const PzResidualEvalDev &re,
                                                  const MultiTableColDev *cols,
                                                  const int32_t *rids, uint32_t *d_ovf) {
    if (re.tiny_res != nullptr) {
        const int32_t r = rids[re.tiny_res_tbl];
        if (r >= 0) {
            uint64_t v = 0ULL;
            bool ok = false, ovf = false, fb = false;
            tenzza::expr::tiny::EvalTinyAluProgV2Dev(*re.tiny_res, static_cast<uint64_t>(r),
                                                     nullptr, v, ok, ovf, fb);
            if (ovf && d_ovf != nullptr) RecordDevOverflow(d_ovf);
            if (!fb) return !ok ? -1 : (v != 0ULL ? 1 : 0);
        }
    }
    return EvalResidual3Valued(re.res_expr, cols, rids, d_ovf);
}

struct PzBroadcastParams {
    const JoinKeyColumnDevice *bkeys;
    const JoinKeyColumnDevice *pkeys;
    uint32_t nk;
    uint32_t ndf_mask;
    int32_t join_kind;
    uint64_t build_rows;
    uint64_t probe_rows;
    uint64_t cap_mask;
    const JoinHashSlot16 *slots;
    const uint32_t *dup_next;
    const uint64_t *dir_hashes;
    const uint32_t *b_has_null;
    JoinBloomDev bloom;
    PzResidualEvalDev res;
    const MultiTableColDev *cols;
    const uint8_t *tail_ops;
    uint32_t tail_count;
    const uint64_t *probe_fmask;
    uint32_t *ovf_flag;
    ZeroMatAggCtxDev agg;
    uint8_t dir_bkt;
    uint8_t dedup_build;
    uint8_t _pad[6];
};

__device__ inline int PzCheckCandidate(const PzBroadcastParams &pm, uint32_t cur, uint64_t ph,
                                       uint64_t prow, bool single_fixed,
                                       const JoinFixedKeyView &bkey0, uint64_t probe_k0,
                                       uint64_t &bo_out) {
    if (pm.dir_bkt != 0u && pm.dir_hashes[cur] != ph) return 0;
    bo_out = static_cast<uint64_t>(cur);
    if (single_fixed) {
        if (LoadCanonicalFixedKey64Fast(bkey0, bo_out) != probe_k0) return 0;
    } else if (!VerifyJoinRowPairExactCold(pm.bkeys, bo_out, pm.pkeys, prow, pm.nk, pm.ndf_mask)) {
        return 0;
    }
    for (uint32_t i = 0u; i < pm.tail_count; ++i) {
        const auto &b = pm.bkeys[pm.nk + i];
        const auto &p = pm.pkeys[pm.nk + i];
        if (CompareKeyPair3Val(b, bo_out, p, prow, pm.tail_ops[i], b.is_not_distinct_from != 0u) != 1) {
            return 0;
        }
    }
    const int32_t rids[2] = {static_cast<int32_t>(bo_out), static_cast<int32_t>(prow)};
    return EvalPzResidual3Val(pm.res, pm.cols, rids, pm.ovf_flag);
}

struct PzCoopBcastCtx {
    const PzBroadcastParams *pm;
    ZeroMatBlockPreAgg *zm_pre;
    uint8_t single_fixed;
};

static __device__ __noinline__ bool PzCoopExpandBroadcastChain(
    ZeroMatWaveMask heavy_mask, const PzCoopBcastCtx *ctx, uint32_t my_cur, uint64_t my_ph,
    uint32_t my_prow, uint64_t my_pk0) {
    bool owner_matched = false;
    for (ZeroMatWaveMask rem = heavy_mask; rem != 0; rem &= (rem - 1)) {
        const uint32_t owner = ZeroMatCtzMask(rem);
        uint32_t c = ZeroMatWaveShflU32(my_cur, static_cast<int>(owner));
        const uint64_t e_ph = ZeroMatWaveShflU64(my_ph, static_cast<int>(owner));
        const uint32_t e_prow = ZeroMatWaveShflU32(my_prow, static_cast<int>(owner));
        const uint64_t e_pk0 = ctx->single_fixed ? ZeroMatWaveShflU64(my_pk0, static_cast<int>(owner)) : 0ULL;
        bool lane_matched = false;
        while (c != kEmptyRowId) {
            uint32_t my_node = kEmptyRowId;
            for (uint32_t step = 0u; step < ZeroMatWaveSize(); ++step) {
                if (ZeroMatLaneId() == step) my_node = c;
                if (c == kEmptyRowId) break;
                c = ctx->pm->dup_next[c];
            }
            if (my_node != kEmptyRowId) {
                const PzBroadcastParams &pm = *ctx->pm;
                const JoinFixedKeyView bk = ctx->single_fixed ? MakeJoinFixedKeyView(pm.bkeys[0]) : JoinFixedKeyView{};
                uint64_t bo = 0ULL;
                if (PzCheckCandidate(pm, my_node, e_ph, e_prow, ctx->single_fixed != 0u, bk, e_pk0, bo) == 1) {
                    const int32_t rids[2] = {static_cast<int32_t>(bo), static_cast<int32_t>(e_prow)};
                    AccumulateZeroMatRow(pm.agg, rids, ctx->zm_pre);
                    lane_matched = true;
                }
            }
        }
        if (ZeroMatWaveBallot(lane_matched) != 0 && ZeroMatLaneId() == owner) owner_matched = true;
    }
    return owner_matched;
}

// ---------------------------------------------------------------------------
// Path 1: L2-Resident Broadcast ZeroMat Kernel (INNER / LEFT / SEMI / ANTI / MARK)
// ---------------------------------------------------------------------------

__global__ void PzBroadcastZeroMatKernel(const PzBroadcastParams *d_pm) {
    extern __shared__ uint8_t s_pre_raw[];
    const PzBroadcastParams &pm = *d_pm;
    ZeroMatBlockPreAgg zm_pre{};
    zm_pre.Init(pm.agg, s_pre_raw, kPzSmemPreAggBytes);

    const bool single_fixed =
        (pm.nk == 1u && IsFixed64JoinKeyDType(pm.bkeys[0].dtype) &&
         IsFixed64JoinKeyDType(pm.pkeys[0].dtype) && pm.ndf_mask == 0u &&
         pm.bkeys[0].is_not_distinct_from == 0u && pm.pkeys[0].is_not_distinct_from == 0u);
    const JoinFixedKeyView bkey0 = single_fixed ? MakeJoinFixedKeyView(pm.bkeys[0]) : JoinFixedKeyView{};
    const int32_t jk = pm.join_kind;
    const bool allow_coop = (pm.dedup_build == 0u) && (jk == TENZZA_JOIN_INNER || jk == TENZZA_JOIN_LEFT);
    const uint64_t alim = ((pm.probe_rows + kBlockThreads - 1ULL) / kBlockThreads) * kBlockThreads;

    for (uint64_t bb = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; bb < alim;
         bb += static_cast<uint64_t>(gridDim.x) * kBlockThreads) {
        const uint64_t prow = bb + threadIdx.x;
        const bool active =
            (prow < pm.probe_rows) && (pm.probe_fmask == nullptr || RowIsValid(pm.probe_fmask, prow));
        bool matched = false;
        int32_t first_brow = -1;
        uint32_t heavy_cur = kEmptyRowId;
        uint64_t pk0 = 0ULL;
        uint64_t ph = 0ULL;

        if (active) {
            bool null_rej = false;
            if (single_fixed) {
                pk0 = ReadCanonicalFixedKey64Fast(MakeJoinFixedKeyView(pm.pkeys[0]), prow, null_rej);
                if (!null_rej) ph = HashSingleFixedKey(pk0);
            } else {
                ph = HashMultiKeyRowCold(pm.pkeys, pm.nk, pm.ndf_mask, prow, null_rej);
            }

            if (!null_rej && BloomPass(pm.bloom, pm.pkeys, pm.nk, prow, ph)) {
                if (pm.dedup_build != 0u) {
                    for (uint64_t pos = ph & pm.cap_mask;; pos = (pos + 1ULL) & pm.cap_mask) {
                        const JoinHashSlot16 s = pm.slots[pos];
                        if (s.hash64 == 0ULL) break;
                        if (s.hash64 != ph || s.build_row_id == kEmptyRowId) continue;
                        uint64_t bo = 0ULL;
                        const int cres = PzCheckCandidate(pm, s.build_row_id, ph, prow, single_fixed,
                                                          bkey0, pk0, bo);
                        if (cres == 1) {
                            first_brow = static_cast<int32_t>(bo);
                            matched = true;
                            break;
                        }
                    }
                } else {
                    uint32_t cur = kEmptyRowId;
                    uint32_t snext = kNoNextDup;
                    if (pm.dir_bkt != 0u) {
                        const JoinHashSlot16 s = pm.slots[ph & pm.cap_mask];
                        cur = s.build_row_id;
                        snext = s.next_dup;
                    } else {
                        cur = LookupOpenAddr(pm.slots, pm.cap_mask, ph, snext);
                    }
                    uint32_t steps = 0u;
                    while (cur != kEmptyRowId) {
                        if (allow_coop && steps >= kZeroMatCoopChainThresh) {
                            heavy_cur = cur;
                            break;
                        }
                        ++steps;
                        uint64_t bo = 0ULL;
                        const int cres = PzCheckCandidate(pm, cur, ph, prow, single_fixed, bkey0, pk0, bo);
                        if (cres == 1) {
                            if (!matched) first_brow = static_cast<int32_t>(bo);
                            matched = true;
                            if (jk == TENZZA_JOIN_INNER || jk == TENZZA_JOIN_LEFT) {
                                const int32_t rids[2] = {static_cast<int32_t>(bo), static_cast<int32_t>(prow)};
                                AccumulateZeroMatRow(pm.agg, rids, &zm_pre);
                            } else if (jk == TENZZA_JOIN_SEMI || jk == TENZZA_JOIN_ANTI ||
                                       jk == TENZZA_JOIN_MARK) {
                                break;
                            }
                        }
                        cur = (snext != kNoNextDup) ? snext : pm.dup_next[cur];
                        snext = kNoNextDup;
                    }
                }
            }
        }

        const ZeroMatWaveMask heavy_mask = ZeroMatWaveBallot(heavy_cur != kEmptyRowId);
        if (heavy_mask != 0) {
            const PzCoopBcastCtx ctx{d_pm, &zm_pre, single_fixed ? uint8_t{1u} : uint8_t{0u}};
            if (PzCoopExpandBroadcastChain(heavy_mask, &ctx, heavy_cur, ph,
                                           static_cast<uint32_t>(prow), pk0)) {
                matched = true;
            }
        }

        if (active) {
            int32_t post_b = -2;
            if (jk == TENZZA_JOIN_SEMI && matched) post_b = first_brow;
            else if ((jk == TENZZA_JOIN_LEFT || jk == TENZZA_JOIN_ANTI) && !matched) post_b = -1;
            else if (jk == TENZZA_JOIN_MARK) post_b = matched ? first_brow : -1;
            if (post_b != -2) {
                const int32_t rids[2] = {post_b, static_cast<int32_t>(prow)};
                AccumulateZeroMatRow(pm.agg, rids, &zm_pre);
            }
        }
    }
    zm_pre.Flush(pm.agg);
}

// ---------------------------------------------------------------------------
// Path 2: Radix-Partitioned Hash Join -> ZeroMat Kernels
// ---------------------------------------------------------------------------

template <bool kScatter, bool kIsBuild>
__global__ void PzRadixPartKernel(const JoinKeyColumnDevice *keys, uint32_t nk, uint32_t ndfm,
                                  uint64_t rows, uint32_t pbits, JoinBloomDev bl,
                                  const uint64_t *d_probe_fmask, int32_t join_kind,
                                  uint32_t *d_hist_or_boff, J3PartEntry *d_out_entries,
                                  uint32_t *d_build_has_null, ZeroMatAggCtxDev agg_for_unm) {
    __shared__ uint32_t s_bins[kPzMaxParts];
    const uint32_t tid = threadIdx.x;
    const uint32_t nparts = 1u << pbits;
    const uint32_t sh = 64u - pbits;
    const uint32_t pmask = nparts - 1u;
    for (uint32_t b = tid; b < nparts; b += kBlockThreads) {
        s_bins[b] = kScatter ? d_hist_or_boff[static_cast<size_t>(b) * gridDim.x + blockIdx.x] : 0u;
    }
    __syncthreads();

    const bool single_fixed =
        (nk == 1u && IsFixed64JoinKeyDType(keys[0].dtype) && ndfm == 0u &&
         keys[0].is_not_distinct_from == 0u);
    const JoinFixedKeyView k0 = single_fixed ? MakeJoinFixedKeyView(keys[0]) : JoinFixedKeyView{};
    const bool emit_unm =
        (!kIsBuild) &&
        (join_kind == TENZZA_JOIN_LEFT || join_kind == TENZZA_JOIN_ANTI ||
         join_kind == TENZZA_JOIN_MARK);

    const uint64_t per_blk = (rows + gridDim.x - 1ULL) / gridDim.x;
    const uint64_t r_beg = static_cast<uint64_t>(blockIdx.x) * per_blk;
    const uint64_t r_end = (r_beg + per_blk < rows) ? (r_beg + per_blk) : rows;

    for (uint64_t r = r_beg + tid; r < r_end; r += kBlockThreads) {
        if constexpr (!kIsBuild) {
            if (d_probe_fmask != nullptr && !RowIsValid(d_probe_fmask, r)) continue;
        }
        bool nr = false;
        uint64_t h = 0ULL;
        if (single_fixed) {
            const uint64_t kv = ReadCanonicalFixedKey64Fast(k0, r, nr);
            if (!nr) h = HashSingleFixedKey(kv);
        } else {
            h = HashMultiKeyRowCold(keys, nk, ndfm, r, nr);
        }
        if (nr) {
            if constexpr (kIsBuild) {
                if (!kScatter && d_build_has_null != nullptr) atomicOr(d_build_has_null, 1u);
            } else {
                // Route NULL-key probe rows directly into ZeroMat sink during scatter pass (zero extra pass).
                if (kScatter && emit_unm) {
                    const int32_t rids[2] = {-1, static_cast<int32_t>(r)};
                    AccumulateZeroMatRow(agg_for_unm, rids, nullptr);
                }
            }
            continue;
        }
        if constexpr (!kIsBuild) {
            if (bl.enabled && !BloomPass(bl, keys, nk, r, h)) {
                if (kScatter && emit_unm) {
                    const int32_t rids[2] = {-1, static_cast<int32_t>(r)};
                    AccumulateZeroMatRow(agg_for_unm, rids, nullptr);
                }
                continue;
            }
        }
        const uint32_t part = static_cast<uint32_t>(h >> sh) & pmask;
        const uint32_t pos = atomicAdd(&s_bins[part], 1u);
        if constexpr (kScatter) {
            d_out_entries[pos] = J3PartEntry{J3Hash32FromHash64(h), static_cast<uint32_t>(r)};
        }
    }
    if constexpr (!kScatter) {
        __syncthreads();
        for (uint32_t b = tid; b < nparts; b += kBlockThreads) {
            d_hist_or_boff[static_cast<size_t>(b) * gridDim.x + blockIdx.x] = s_bins[b];
        }
    }
}

__global__ void PzExtractPartOffKernel(const uint32_t *d_boff, uint32_t nparts, uint32_t blocks,
                                       uint32_t *d_part_off) {
    const uint32_t p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p <= nparts) d_part_off[p] = d_boff[static_cast<size_t>(p) * blocks];
}

__global__ void PzBuildPartitionHtKernel(const J3PartEntry *d_bentries, uint32_t b_start,
                                         uint32_t b_cnt, uint64_t ht_mask,
                                         const JoinKeyColumnDevice *bkeys, uint32_t nk,
                                         uint32_t ndfm, uint8_t dedup_build,
                                         J3ChainSlot8 *d_slots, uint32_t *d_dup_next) {
    const bool single_fixed =
        (nk == 1u && IsFixed64JoinKeyDType(bkeys[0].dtype) && ndfm == 0u &&
         bkeys[0].is_not_distinct_from == 0u);
    const JoinFixedKeyView bk0 = single_fixed ? MakeJoinFixedKeyView(bkeys[0]) : JoinFixedKeyView{};

    TENZZA_HJ_GSTRIDE(li, b_cnt) {
        const J3PartEntry e = d_bentries[b_start + li];
        const uint32_t h32 = e.hash32;
        const uint32_t brow = e.row_id;
        uint64_t bk0_val = 0ULL;
        if (dedup_build != 0u && single_fixed) bk0_val = LoadCanonicalFixedKey64Fast(bk0, brow);

        uint64_t pos = static_cast<uint64_t>(h32) & ht_mask;
        for (uint64_t step = 0ULL; step <= ht_mask; ++step) {
            const uint32_t cur_h = atomicCAS(&d_slots[pos].hash32, 0u, h32);
            if (cur_h == 0u || cur_h == h32) {
                if (dedup_build != 0u) {
                    // Store 1-based build_row_id + 1 so 0 == empty after hipMemsetAsync(..., 0).
                    const uint32_t old_head = atomicCAS(&d_slots[pos].head, 0u, brow + 1u);
                    if (old_head == 0u) {
                        d_dup_next[li] = 0u;
                        break;
                    }
                    const uint32_t existing_brow = old_head - 1u;
                    const bool same = single_fixed
                        ? (LoadCanonicalFixedKey64Fast(bk0, existing_brow) == bk0_val)
                        : VerifyJoinRowPairExactCold(bkeys, existing_brow, bkeys, brow, nk, ndfm);
                    if (same) break;
                } else {
                    // Store 1-based local entry index (li + 1) so 0 == end-of-chain.
                    const uint32_t prev = atomicExch(&d_slots[pos].head, static_cast<uint32_t>(li + 1u));
                    d_dup_next[li] = prev;
                    break;
                }
            }
            pos = (pos + 1ULL) & ht_mask;
        }
    }
}

struct PzPartProbeParams {
    const JoinKeyColumnDevice *bkeys;
    const JoinKeyColumnDevice *pkeys;
    uint32_t nk;
    uint32_t ndf_mask;
    int32_t join_kind;
    const uint8_t *tail_ops;
    uint32_t tail_count;
    PzResidualEvalDev res;
    const MultiTableColDev *cols;
    uint32_t *ovf_flag;
    ZeroMatAggCtxDev agg;
    uint8_t dedup_build;
    uint8_t _pad[7];
};

__device__ inline bool PzCheckPartCandidate(const PzPartProbeParams &pm, uint32_t brow,
                                            uint32_t prow, bool single_fixed,
                                            const JoinFixedKeyView &bk0, uint64_t pk0_val) {
    bool keq = single_fixed
        ? (LoadCanonicalFixedKey64Fast(bk0, brow) == pk0_val)
        : VerifyJoinRowPairExactCold(pm.bkeys, brow, pm.pkeys, prow, pm.nk, pm.ndf_mask);
    if (keq && pm.tail_count > 0u) {
        for (uint32_t ti = 0u; ti < pm.tail_count; ++ti) {
            const auto &b = pm.bkeys[pm.nk + ti];
            const auto &p = pm.pkeys[pm.nk + ti];
            if (CompareKeyPair3Val(b, brow, p, prow, pm.tail_ops[ti],
                                   b.is_not_distinct_from != 0u) != 1) {
                return false;
            }
        }
    }
    if (!keq) return false;
    const int32_t rids[2] = {static_cast<int32_t>(brow), static_cast<int32_t>(prow)};
    return EvalPzResidual3Val(pm.res, pm.cols, rids, pm.ovf_flag) == 1;
}

static __device__ __noinline__ bool PzCoopExpandPartChain(
    ZeroMatWaveMask heavy_mask, const PzPartProbeParams *d_pm, const J3PartEntry *d_bentries,
    const uint32_t *d_dup_next, ZeroMatBlockPreAgg *zm_pre, uint32_t b_start, bool single_fixed,
    uint32_t my_cur, uint32_t my_prow, uint64_t my_pk0) {
    const PzPartProbeParams &pm = *d_pm;
    bool owner_matched = false;
    for (ZeroMatWaveMask rem = heavy_mask; rem != 0; rem &= (rem - 1)) {
        const uint32_t owner = ZeroMatCtzMask(rem);
        uint32_t c = ZeroMatWaveShflU32(my_cur, static_cast<int>(owner));
        const uint32_t e_prow = ZeroMatWaveShflU32(my_prow, static_cast<int>(owner));
        const uint64_t e_pk0 = single_fixed ? ZeroMatWaveShflU64(my_pk0, static_cast<int>(owner)) : 0ULL;
        bool lane_matched = false;
        while (c != 0u) {
            uint32_t my_node = 0u;
            for (uint32_t step = 0u; step < ZeroMatWaveSize(); ++step) {
                if (ZeroMatLaneId() == step) my_node = c;
                if (c == 0u) break;
                c = d_dup_next[c - 1u];
            }
            if (my_node != 0u) {
                const uint32_t brow = d_bentries[b_start + my_node - 1u].row_id;
                const JoinFixedKeyView bk = single_fixed ? MakeJoinFixedKeyView(pm.bkeys[0]) : JoinFixedKeyView{};
                if (PzCheckPartCandidate(pm, brow, e_prow, single_fixed, bk, e_pk0)) {
                    const int32_t rids[2] = {static_cast<int32_t>(brow), static_cast<int32_t>(e_prow)};
                    AccumulateZeroMatRow(pm.agg, rids, zm_pre);
                    lane_matched = true;
                }
            }
        }
        if (ZeroMatWaveBallot(lane_matched) != 0 && ZeroMatLaneId() == owner) owner_matched = true;
    }
    return owner_matched;
}

__global__ void PzProbePartitionZeroMatKernel(const PzPartProbeParams *d_pm,
                                              const J3PartEntry *d_bentries, uint32_t b_start,
                                              const J3PartEntry *d_pentries, uint32_t p_start,
                                              uint32_t p_cnt, uint64_t ht_mask,
                                              const J3ChainSlot8 *d_slots,
                                              const uint32_t *d_dup_next) {
    extern __shared__ uint8_t s_pre_raw[];
    const PzPartProbeParams &pm = *d_pm;
    ZeroMatBlockPreAgg zm_pre{};
    zm_pre.Init(pm.agg, s_pre_raw, kPzSmemPreAggBytes);

    const bool single_fixed =
        (pm.nk == 1u && IsFixed64JoinKeyDType(pm.bkeys[0].dtype) &&
         IsFixed64JoinKeyDType(pm.pkeys[0].dtype) && pm.ndf_mask == 0u &&
         pm.bkeys[0].is_not_distinct_from == 0u && pm.pkeys[0].is_not_distinct_from == 0u);
    const JoinFixedKeyView bk0 = single_fixed ? MakeJoinFixedKeyView(pm.bkeys[0]) : JoinFixedKeyView{};
    const int32_t jk = pm.join_kind;
    const bool allow_coop = (pm.dedup_build == 0u) && (jk == TENZZA_JOIN_INNER || jk == TENZZA_JOIN_LEFT);
    const uint64_t alim = ((static_cast<uint64_t>(p_cnt) + kBlockThreads - 1ULL) / kBlockThreads) * kBlockThreads;

    for (uint64_t bb = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; bb < alim;
         bb += static_cast<uint64_t>(gridDim.x) * kBlockThreads) {
        const uint64_t li = bb + threadIdx.x;
        const bool active = (li < p_cnt);
        uint32_t prow = 0u;
        uint64_t pk0_val = 0ULL;
        bool matched = false;
        int32_t first_brow = -1;
        uint32_t heavy_cur = 0u;

        if (active) {
            const J3PartEntry pe = d_pentries[p_start + li];
            const uint32_t h32 = pe.hash32;
            prow = pe.row_id;
            if (single_fixed) {
                pk0_val = LoadCanonicalFixedKey64Fast(MakeJoinFixedKeyView(pm.pkeys[0]), prow);
            }

            if (d_slots != nullptr) {
                uint64_t pos = static_cast<uint64_t>(h32) & ht_mask;
                for (uint64_t step = 0ULL; step <= ht_mask; ++step) {
                    const J3ChainSlot8 sl = d_slots[pos];
                    if (sl.hash32 == 0u) break;
                    if (sl.hash32 == h32) {
                        if (pm.dedup_build != 0u) {
                            if (sl.head != 0u) {
                                const uint32_t brow = sl.head - 1u;
                                const bool keq = single_fixed
                                    ? (LoadCanonicalFixedKey64Fast(bk0, brow) == pk0_val)
                                    : VerifyJoinRowPairExactCold(pm.bkeys, brow, pm.pkeys, prow, pm.nk, pm.ndf_mask);
                                if (keq) {
                                    first_brow = static_cast<int32_t>(brow);
                                    matched = true;
                                    break;
                                }
                            }
                        } else {
                            uint32_t cur = sl.head;
                            uint32_t steps = 0u;
                            while (cur != 0u) {
                                if (allow_coop && steps >= kZeroMatCoopChainThresh) {
                                    heavy_cur = cur;
                                    break;
                                }
                                ++steps;
                                const uint32_t idx = cur - 1u;
                                const uint32_t brow = d_bentries[b_start + idx].row_id;
                                if (PzCheckPartCandidate(pm, brow, prow, single_fixed, bk0, pk0_val)) {
                                    if (!matched) first_brow = static_cast<int32_t>(brow);
                                    matched = true;
                                    if (jk == TENZZA_JOIN_INNER || jk == TENZZA_JOIN_LEFT) {
                                        const int32_t rids[2] = {static_cast<int32_t>(brow), static_cast<int32_t>(prow)};
                                        AccumulateZeroMatRow(pm.agg, rids, &zm_pre);
                                    } else {
                                        break;
                                    }
                                }
                                cur = d_dup_next[idx];
                            }
                            break;
                        }
                    }
                    pos = (pos + 1ULL) & ht_mask;
                }
            }
        }

        const ZeroMatWaveMask heavy_mask = ZeroMatWaveBallot(heavy_cur != 0u);
        if (heavy_mask != 0) {
            if (PzCoopExpandPartChain(heavy_mask, d_pm, d_bentries, d_dup_next, &zm_pre, b_start,
                                      single_fixed, heavy_cur, prow, pk0_val)) {
                matched = true;
            }
        }

        if (active) {
            int32_t post_b = -2;
            if (jk == TENZZA_JOIN_SEMI && matched) post_b = first_brow;
            else if ((jk == TENZZA_JOIN_LEFT || jk == TENZZA_JOIN_ANTI) && !matched) post_b = -1;
            else if (jk == TENZZA_JOIN_MARK) post_b = matched ? first_brow : -1;
            if (post_b != -2) {
                const int32_t rids[2] = {post_b, static_cast<int32_t>(prow)};
                AccumulateZeroMatRow(pm.agg, rids, &zm_pre);
            }
        }
    }
    zm_pre.Flush(pm.agg);
}

__global__ void PzEmitEmptyBuildUnmatchedKernel(uint64_t probe_rows, const uint64_t *probe_fmask,
                                                 ZeroMatAggCtxDev agg) {
    extern __shared__ uint8_t s_pre_raw[];
    ZeroMatBlockPreAgg zm_pre{};
    zm_pre.Init(agg, s_pre_raw, kPzSmemPreAggBytes);
    TENZZA_HJ_GSTRIDE(prow, probe_rows) {
        if (probe_fmask != nullptr && !RowIsValid(probe_fmask, prow)) continue;
        const int32_t rids[2] = {-1, static_cast<int32_t>(prow)};
        AccumulateZeroMatRow(agg, rids, &zm_pre);
    }
    zm_pre.Flush(agg);
}

inline uint32_t ChoosePzPartBits(const TenzzaJoinPlanDesc *plan, uint64_t brows, int32_t dev) {
    const auto &prof = tenzza::runtime::hw::GetGpuDeviceProfile(dev);
    const uint32_t max_bits = (prof.max_shared_mem_per_block >= 4096u) ? kPzMaxPartBits : 8u;
    if (plan->partition_bits > 0u) {
        return std::min<uint32_t>(max_bits, std::max<uint32_t>(kPzMinPartBits, plan->partition_bits));
    }
    const uint64_t l2_target = prof.L2PartitionTargetBytes();
    uint32_t pbits = kPzMinPartBits;
    while (pbits < max_bits) {
        const uint64_t nparts = 1ULL << pbits;
        const uint64_t p_brows = std::max<uint64_t>(64ULL, (brows + nparts - 1ULL) / nparts);
        const uint64_t p_ht_bytes = NextPow2(p_brows * 2ULL) * sizeof(J3ChainSlot8) + p_brows * sizeof(uint32_t);
        if (p_ht_bytes <= l2_target) break;
        ++pbits;
    }
    return pbits;
}

} // namespace
} // namespace tenzza::join::core

// ============================================================================
// Public C ABI: Partitioned / Broadcast Hash Join -> Zero-Mat Agg Sink
// ============================================================================

extern "C" int32_t tenzza_join_partitioned_zeromat_eval(const TenzzaTableDesc *build_table,
                                                        const TenzzaTableDesc *probe_table,
                                                        const TenzzaJoinPlanDesc *join_plan,
                                                        const TenzzaAggPlanDesc *agg_plan,
                                                        TenzzaAggResultDesc *agg_result_inout,
                                                        int32_t device_id) {
    using namespace tenzza::join::core;

    if (!build_table || !probe_table || !join_plan || !agg_plan || !agg_result_inout) {
        return TENZZA_JOIN_ERR_INVALID_ARG;
    }
    if (join_plan->num_keys == 0u || join_plan->num_keys > TENZZA_JOIN_MAX_KEYS || !join_plan->keys) {
        return TENZZA_JOIN_ERR_INVALID_ARG;
    }
    if ((build_table->num_cols > 0u && !build_table->cols) ||
        (probe_table->num_cols > 0u && !probe_table->cols)) {
        return TENZZA_JOIN_ERR_INVALID_ARG;
    }
    if (join_plan->join_kind != TENZZA_JOIN_INNER && join_plan->join_kind != TENZZA_JOIN_LEFT &&
        join_plan->join_kind != TENZZA_JOIN_SEMI && join_plan->join_kind != TENZZA_JOIN_ANTI &&
        join_plan->join_kind != TENZZA_JOIN_MARK) {
        return TENZZA_ERR_UNSUPPORTED;
    }
    const uint8_t kAllowedPlanFlags = static_cast<uint8_t>(
        TENZZA_JOIN_PLAN_FLAG_BUILD_DEDUP | TENZZA_JOIN_PLAN_FLAG_PARTITIONED_ZEROMAT);
    if ((join_plan->plan_flags & ~kAllowedPlanFlags) != 0u) {
        return TENZZA_JOIN_ERR_UNSUPPORTED;
    }
    if (build_table->row_count > static_cast<uint64_t>(INT32_MAX) ||
        probe_table->row_count > static_cast<uint64_t>(INT32_MAX) ||
        build_table->num_cols > UINT32_MAX - probe_table->num_cols) {
        return TENZZA_ERR_UNSUPPORTED;
    }
    if (tenzza::runtime::IsActiveThreadCancelled()) return TENZZA_ERR_CANCELLED;
    const int32_t vrc = ValidateDevice(device_id);
    if (vrc != TENZZA_JOIN_OK) return vrc;

    OwnedTempPool temp_pool(device_id);
    std::vector<JoinKeyColumnDevice> hb, hp;
    std::vector<uint8_t> ptbl, tail_ops;
    const int32_t krc = PrepareStageKeysHost(
        build_table, 0u, 1u, {0u, build_table->num_cols}, *probe_table, *join_plan, device_id,
        temp_pool, hb, hp, ptbl, &tail_ops);
    if (krc != TENZZA_JOIN_OK) return krc;

    const uint32_t equi_nk = join_plan->num_keys - static_cast<uint32_t>(tail_ops.size());
    if (equi_nk == 0u) return TENZZA_ERR_UNSUPPORTED;

    const uint32_t total_cols = build_table->num_cols + probe_table->num_cols;
    std::vector<uint8_t> ref_mask(total_cols, 0u);
    MarkExprReferencedCols(join_plan->residual_expr_or_null, ref_mask);
    MarkAggReferencedCols(agg_plan, ref_mask);

    std::vector<TenzzaColumnView> cflat;
    std::vector<uint8_t> ctbl;
    std::vector<MultiTableColDev> hcols;
    const int32_t crc =
        BuildCombinedCols(build_table, 1u, *probe_table, &ref_mask, temp_pool, cflat, ctbl, hcols);
    if (crc != TENZZA_JOIN_OK) return crc;

    // Preserve direct FIXED_COMP column views for single-table TinyAlu V2 programs (zero unpack!).
    std::vector<TenzzaColumnView> orig_views(total_cols);
    for (uint32_t c = 0u; c < build_table->num_cols; ++c) orig_views[c] = build_table->cols[c];
    for (uint32_t c = 0u; c < probe_table->num_cols; ++c) {
        orig_views[build_table->num_cols + c] = probe_table->cols[c];
    }

    InlineExprBundle hres{};
    bool has_res = false;
    tenzza::expr::tiny::TinyAluProgV2 h_tiny_res{};
    bool has_tiny_res = false;
    uint8_t tiny_res_tbl = 0u;
    if (join_plan->residual_expr_or_null != nullptr) {
        hres.prog = *join_plan->residual_expr_or_null;
        const int32_t rrc =
            ValidateMultiTableExpr(join_plan->residual_expr_or_null, cflat, TENZZA_DTYPE_BOOL, hres.meta);
        if (rrc != TENZZA_JOIN_OK) return rrc;
        has_res = true;
        has_tiny_res = TryCompileSingleTableZeroMatTinyAlu(
            *join_plan->residual_expr_or_null, orig_views, ctbl, device_id, temp_pool.fixed_pins,
            h_tiny_res, tiny_res_tbl);
    }

    // Prepare ZeroMat agg host plan (automatically compiles single-table TinyAlu V2 & ShortStrKey128!).
    TenzzaJoinPlanDesc zm_jplan = *join_plan;
    zm_jplan.enable_zero_mat_agg_sink = 1u;
    zm_jplan.chained_agg_plan_or_null = agg_plan;
    TenzzaJoinResultDesc zm_jres{};
    zm_jres.chained_agg_result_or_null = agg_result_inout;

    PreparedZeroMatHost za;
    const int32_t zrc = PrepareZeroMatHost(&zm_jplan, &zm_jres, cflat, ctbl, 2u, temp_pool, za);
    if (zrc != TENZZA_JOIN_OK) return zrc;
    if (join_plan->join_kind == TENZZA_JOIN_MARK) {
        // MARK zero-mat does not materialize a 3-valued boolean mark column; only probe-only
        // group keys and aggregate inputs are semantically sound here.
        for (uint32_t k = 0u; k < za.nk; ++k) {
            const uint8_t tbl = za.keys[k].is_expr ? za.keys[k].tiny_tbl_idx : za.rktbl[k];
            if (tbl != 1u) return TENZZA_JOIN_ERR_UNSUPPORTED;
        }
        for (uint32_t a = 0u; a < agg_plan->num_aggs; ++a) {
            const auto &as = agg_plan->aggs[a];
            if (as.agg_op == TENZZA_AGG_OP_COUNT_STAR) continue;
            if (as.has_expr_input != 0u) {
                if (za.aggs[a].tiny_tbl_idx != 1u) return TENZZA_JOIN_ERR_UNSUPPORTED;
            } else if (as.value_col_idx < build_table->num_cols) {
                return TENZZA_JOIN_ERR_UNSUPPORTED;
            }
        }
    }

    // Also upgrade raw FIXED_COMP agg value columns to 1-instruction TinyAlu V2 direct compressed reads.
    for (uint32_t a = 0u; a < agg_plan->num_aggs; ++a) {
        const auto &as = agg_plan->aggs[a];
        if (as.agg_op == TENZZA_AGG_OP_COUNT_STAR || as.has_expr_input != 0u) continue;
        if (as.value_col_idx < total_cols &&
            orig_views[as.value_col_idx].storage_kind == TENZZA_STORAGE_FIXED_COMP_REF &&
            orig_views[as.value_col_idx].d_indexed_row_ids == nullptr &&
            za.a_tiny_idx[a] < 0) {
            TenzzaExprProgramDesc id_prog{};
            id_prog.num_instructions = 1u;
            id_prog.output_reg = 0u;
            id_prog.output_dtype = static_cast<uint8_t>(orig_views[as.value_col_idx].dtype);
            id_prog.num_inputs = 1u;
            id_prog.max_live_regs = 1u;
            id_prog.instructions[0].opcode = TENZZA_EOP_COLUMN;
            id_prog.instructions[0].dst_reg = 0u;
            id_prog.instructions[0].src0_reg = 0u;
            id_prog.instructions[0].result_type = id_prog.output_dtype;
            tenzza::expr::tiny::TinyAluProgV2 tp{};
            bool used_comp = false;
            if (tenzza::expr::tiny::TryCompileTinyAluProgV2(
                    id_prog, &orig_views[as.value_col_idx], 1u,
                    orig_views[as.value_col_idx].row_count, device_id, temp_pool.fixed_pins, tp,
                    used_comp) &&
                used_comp) {
                za.aggs[a].has_expr = 1u;
                za.aggs[a].tiny_tbl_idx = ctbl[as.value_col_idx];
                za.a_tiny_idx[a] = static_cast<int32_t>(za.tiny_aexprs.size());
                za.tiny_aexprs.push_back(tp);
            }
        }
    }

    const uint64_t brows = build_table->row_count;
    const uint64_t prows = probe_table->row_count;
    const uint64_t *probe_fmask = agg_plan->d_global_filter_bitmask_or_null;
    const bool can_dedup =
        (join_plan->join_kind == TENZZA_JOIN_SEMI || join_plan->join_kind == TENZZA_JOIN_ANTI ||
         join_plan->join_kind == TENZZA_JOIN_MARK) &&
        !has_res && tail_ops.empty();

    // --- Handle Empty Build or Empty Probe Cleanly ---
    if (brows == 0ULL || prows == 0ULL) {
        size_t need = 4096u;
        if (!AddAligned(need, hcols.size(), sizeof(MultiTableColDev)) ||
            !AddAligned(need, 4u, sizeof(uint32_t)) || !AddZeroMatScratch(za, need)) {
            return TENZZA_JOIN_ERR_DEVICE_ALLOC;
        }
        DefaultStreamFence fence;
        auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneFor(need), need, device_id);
        if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) return TENZZA_JOIN_ERR_DEVICE_ALLOC;
        hipStream_t st = sc.stream();
        StreamSyncGuard guard(st);
        if (!fence.Wait(st)) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        guard.dirty = true;
        temp_pool.preparing = false;

        BumpAlloc ba(sc.d_base(), sc.d_cap());
        auto *d_cols = hcols.empty() ? nullptr : ba.Alloc<MultiTableColDev>(hcols.size());
        auto *d_ovf = ba.Alloc<uint32_t>(1u);
        if ((!hcols.empty() && !d_cols) || !d_ovf) return TENZZA_JOIN_ERR_DEVICE_ALLOC;
        if ((!hcols.empty() && !H2DAsync(d_cols, hcols.data(), hcols.size(), st)) ||
            !ZeroAsync(d_ovf, 1u, st)) {
            return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        }
        ZeroMatAggCtxDev agg{};
        const int32_t szrc = SetupZeroMatDevice(za, d_cols, d_ovf, ba, st, agg);
        if (szrc != TENZZA_JOIN_OK) return szrc;
        const bool emit_unm_probe =
            (brows == 0ULL && prows > 0ULL) &&
            (join_plan->join_kind == TENZZA_JOIN_LEFT || join_plan->join_kind == TENZZA_JOIN_ANTI ||
             join_plan->join_kind == TENZZA_JOIN_MARK);
        if (emit_unm_probe) {
            PzEmitEmptyBuildUnmatchedKernel<<<GridFor(prows), kBlockThreads, kPzSmemPreAggBytes, st>>>(
                prows, probe_fmask, agg);
            if (HipFail(hipGetLastError())) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        }
        uint32_t hovf = 0u;
        if (HipFail(hipMemcpyAsync(&hovf, d_ovf, sizeof(hovf), hipMemcpyDeviceToHost, st)) ||
            HipFail(hipStreamSynchronize(st))) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        if (hovf != 0u) return TENZZA_JOIN_ERR_EXPR_OVERFLOW;
        const int32_t frc = FinalizeZeroMatHost(za, agg, agg_result_inout, ba, st);
        guard.dirty = false;
        if (frc == TENZZA_JOIN_OK) {
            agg_result_inout->partitions_processed = 1u;
            agg_result_inout->executed_variant = TENZZA_AGG_VARIANT_L2_RADIX;
        }
        return frc;
    }

    // --- Hardware-Agnostic L2 Path Selection (Broadcast vs Partitioned ZeroMat) ---
    const auto &prof = tenzza::runtime::hw::GetGpuDeviceProfile(device_id);
    const uint64_t l2_target = prof.L2PartitionTargetBytes();
    const uint64_t bcast_ht_cap = NextPow2(std::max<uint64_t>(64ULL, brows * 2ULL));
    const uint64_t bcast_ht_bytes =
        bcast_ht_cap * sizeof(JoinHashSlot16) + brows * sizeof(uint32_t);
    const bool force_part =
        ((join_plan->plan_flags & TENZZA_JOIN_PLAN_FLAG_PARTITIONED_ZEROMAT) != 0u) ||
        (join_plan->variant_hint == TENZZA_JOIN_VARIANT_J3_RADIX_PARTITIONED);
    const bool use_broadcast =
        !force_part && (brows <= 65536ULL || bcast_ht_bytes <= l2_target);

    // --- Path 1: L2-Resident Broadcast ZeroMat ---
    if (use_broadcast) {
        const bool dir_bkt = !can_dedup;
        size_t need = 4096u;
        if (!AddCoreKeyRegions(need, join_plan->num_keys) ||
            !AddAligned(need, tail_ops.size(), 1u) ||
            !AddAligned(need, has_res ? 1u : 0u, sizeof(InlineExprBundle)) ||
            !AddAligned(need, has_tiny_res ? 1u : 0u, sizeof(tenzza::expr::tiny::TinyAluProgV2)) ||
            !AddAligned(need, hcols.size(), sizeof(MultiTableColDev)) ||
            !AddAligned(need, bcast_ht_cap, sizeof(JoinHashSlot16)) ||
            !AddAligned(need, brows, sizeof(uint32_t)) ||
            !AddAligned(need, dir_bkt ? brows : 0ULL, sizeof(uint64_t)) ||
            !AddAligned(need, 4u, sizeof(uint32_t)) ||
            !AddAligned(need, 1u, sizeof(PzBroadcastParams)) ||
            !AddZeroMatScratch(za, need)) {
            return TENZZA_JOIN_ERR_DEVICE_ALLOC;
        }
        DefaultStreamFence fence;
        auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneFor(need), need, device_id);
        if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) return TENZZA_JOIN_ERR_DEVICE_ALLOC;
        hipStream_t st = sc.stream();
        StreamSyncGuard guard(st);
        if (!fence.Wait(st)) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        guard.dirty = true;
        temp_pool.preparing = false;

        BumpAlloc ba(sc.d_base(), sc.d_cap());

        auto *d_bk = ba.Alloc<JoinKeyColumnDevice>(join_plan->num_keys);
        auto *d_pk = ba.Alloc<JoinKeyColumnDevice>(join_plan->num_keys);
        auto *d_tail = tail_ops.empty() ? nullptr : ba.Alloc<uint8_t>(tail_ops.size());
        auto *d_re = has_res ? ba.Alloc<InlineExprBundle>(1u) : nullptr;
        auto *d_tre = has_tiny_res ? ba.Alloc<tenzza::expr::tiny::TinyAluProgV2>(1u) : nullptr;
        auto *d_cols = hcols.empty() ? nullptr : ba.Alloc<MultiTableColDev>(hcols.size());
        auto *d_slots = ba.Alloc<JoinHashSlot16>(bcast_ht_cap);
        auto *d_dn = ba.Alloc<uint32_t>(brows);
        auto *d_dh = dir_bkt ? ba.Alloc<uint64_t>(brows) : nullptr;
        auto *d_u32 = ba.Alloc<uint32_t>(4u);
        auto *d_pm = ba.Alloc<PzBroadcastParams>(1u);
        if (!d_bk || !d_pk || !d_slots || !d_dn || !d_u32 || !d_pm ||
            (dir_bkt && !d_dh) || (!hcols.empty() && !d_cols) ||
            (has_res && !d_re) || (has_tiny_res && !d_tre) ||
            (!tail_ops.empty() && !d_tail)) {
            return TENZZA_JOIN_ERR_DEVICE_ALLOC;
        }
        if (!H2DAsync(d_bk, hb.data(), hb.size(), st) || !H2DAsync(d_pk, hp.data(), hp.size(), st) ||
            (!tail_ops.empty() && !H2DAsync(d_tail, tail_ops.data(), tail_ops.size(), st)) ||
            (has_res && !H2DAsync(d_re, &hres, 1u, st)) ||
            (has_tiny_res && !H2DAsync(d_tre, &h_tiny_res, 1u, st)) ||
            (!hcols.empty() && !H2DAsync(d_cols, hcols.data(), hcols.size(), st)) ||
            !ZeroAsync(d_u32, 4u, st)) {
            return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        }
        const uint32_t ndfm = tail_ops.empty() ? join_plan->is_not_distinct_from_mask : 0u;
        const int32_t brc = LaunchBuildHashTableAsync(
            d_bk, equi_nk, ndfm, brows, bcast_ht_cap, can_dedup, dir_bkt, d_slots, d_dn, d_dh,
            d_u32, d_u32 + 1u, st);
        if (brc != TENZZA_JOIN_OK) return brc;

        ZeroMatAggCtxDev agg{};
        const int32_t szrc = SetupZeroMatDevice(za, d_cols, d_u32 + 2u, ba, st, agg);
        if (szrc != TENZZA_JOIN_OK) return szrc;

        PzBroadcastParams hpm{};
        hpm.bkeys = d_bk; hpm.pkeys = d_pk; hpm.nk = equi_nk; hpm.ndf_mask = ndfm;
        hpm.join_kind = join_plan->join_kind; hpm.build_rows = brows; hpm.probe_rows = prows;
        hpm.cap_mask = bcast_ht_cap - 1ULL; hpm.slots = d_slots; hpm.dup_next = d_dn;
        hpm.dir_hashes = d_dh; hpm.b_has_null = d_u32;
        hpm.bloom = MakeBloomDev(join_plan->bloom_pushdown_or_null);
        hpm.res = PzResidualEvalDev{d_re, d_tre, tiny_res_tbl, {0u}};
        hpm.cols = d_cols; hpm.tail_ops = d_tail;
        hpm.tail_count = static_cast<uint32_t>(tail_ops.size());
        hpm.probe_fmask = probe_fmask; hpm.ovf_flag = d_u32 + 2u; hpm.agg = agg;
        hpm.dir_bkt = dir_bkt ? 1u : 0u; hpm.dedup_build = can_dedup ? 1u : 0u;
        if (!H2DAsync(d_pm, &hpm, 1u, st)) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;

        PzBroadcastZeroMatKernel<<<GridFor(prows), kBlockThreads, kPzSmemPreAggBytes, st>>>(d_pm);
        uint32_t hovf = 0u;
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(&hovf, d_u32 + 2u, sizeof(hovf), hipMemcpyDeviceToHost, st)) ||
            HipFail(hipStreamSynchronize(st))) {
            return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        }
        if (hovf != 0u) return TENZZA_JOIN_ERR_EXPR_OVERFLOW;
        const int32_t frc = FinalizeZeroMatHost(za, agg, agg_result_inout, ba, st);
        guard.dirty = false;
        if (frc == TENZZA_JOIN_OK) {
            agg_result_inout->partitions_processed = 1u;
            agg_result_inout->executed_variant = TENZZA_AGG_VARIANT_L2_RADIX;
        }
        return frc;
    }

    // --- Path 2: Radix-Partitioned Hash Join -> ZeroMat ---
    const uint32_t pbits = ChoosePzPartBits(join_plan, brows, device_id);
    const uint32_t nparts = 1u << pbits;
    const uint32_t ndfm = tail_ops.empty() ? join_plan->is_not_distinct_from_mask : 0u;
    const uint32_t sm_cnt = std::max<uint32_t>(1u, prof.multiprocessor_count);
    const uint32_t max_part_blocks = std::clamp<uint32_t>(sm_cnt * 4u, 32u, 1024u);
    const uint32_t b_blocks = std::min<uint32_t>(max_part_blocks, std::max<uint32_t>(1u, GridFor(brows)));
    const uint32_t p_blocks = std::min<uint32_t>(max_part_blocks, std::max<uint32_t>(1u, GridFor(prows)));
    const size_t b_hlen = static_cast<size_t>(nparts) * b_blocks;
    const size_t p_hlen = static_cast<size_t>(nparts) * p_blocks;
    size_t scan_tb = 0u;
    (void)tenzza::runtime::prim::ExclusiveSum(
        nullptr, scan_tb, static_cast<const uint32_t *>(nullptr),
        static_cast<uint32_t *>(nullptr), std::max(b_hlen, p_hlen) + 1u, nullptr);

    // Reserve scratch for metadata + ZeroMat sink + partitioned build/probe entry buffers.
    size_t need = 4096u;
    if (!AddCoreKeyRegions(need, join_plan->num_keys) ||
        !AddAligned(need, tail_ops.size(), 1u) ||
        !AddAligned(need, has_res ? 1u : 0u, sizeof(InlineExprBundle)) ||
        !AddAligned(need, has_tiny_res ? 1u : 0u, sizeof(tenzza::expr::tiny::TinyAluProgV2)) ||
        !AddAligned(need, hcols.size(), sizeof(MultiTableColDev)) ||
        !AddAligned(need, 4u, sizeof(uint32_t)) ||
        !AddAligned(need, 1u, sizeof(PzPartProbeParams)) ||
        !AddAligned(need, std::max(b_hlen, p_hlen) + 1u, sizeof(uint32_t)) ||
        !AddAligned(need, std::max(b_hlen, p_hlen) + 1u, sizeof(uint32_t)) ||
        !AddAligned(need, nparts + 1u, sizeof(uint32_t)) ||
        !AddAligned(need, nparts + 1u, sizeof(uint32_t)) ||
        !AddAligned(need, std::max<size_t>(4096u, scan_tb), 1u) ||
        !AddAligned(need, brows, sizeof(J3PartEntry)) ||
        !AddAligned(need, prows, sizeof(J3PartEntry)) ||
        !AddZeroMatScratch(za, need)) {
        return TENZZA_JOIN_ERR_DEVICE_ALLOC;
    }
    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneFor(need), need, device_id);
    if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) {
        return TENZZA_JOIN_ERR_DEVICE_ALLOC;
    }
    hipStream_t st = sc.stream();
    StreamSyncGuard guard(st);
    if (!fence.Wait(st)) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    guard.dirty = true;
    temp_pool.preparing = false;

    BumpAlloc ba(sc.d_base(), sc.d_cap());

    auto *d_bk = ba.Alloc<JoinKeyColumnDevice>(join_plan->num_keys);
    auto *d_pk = ba.Alloc<JoinKeyColumnDevice>(join_plan->num_keys);
    auto *d_tail = tail_ops.empty() ? nullptr : ba.Alloc<uint8_t>(tail_ops.size());
    auto *d_re = has_res ? ba.Alloc<InlineExprBundle>(1u) : nullptr;
    auto *d_tre = has_tiny_res ? ba.Alloc<tenzza::expr::tiny::TinyAluProgV2>(1u) : nullptr;
    auto *d_cols = hcols.empty() ? nullptr : ba.Alloc<MultiTableColDev>(hcols.size());
    auto *d_u32 = ba.Alloc<uint32_t>(4u);
    auto *d_pm = ba.Alloc<PzPartProbeParams>(1u);
    auto *d_hist = ba.Alloc<uint32_t>(std::max(b_hlen, p_hlen) + 1u);
    auto *d_boff = ba.Alloc<uint32_t>(std::max(b_hlen, p_hlen) + 1u);
    auto *d_bpoff = ba.Alloc<uint32_t>(nparts + 1u);
    auto *d_ppoff = ba.Alloc<uint32_t>(nparts + 1u);
    void *d_stmp = ba.AllocBytes(std::max<size_t>(4096u, scan_tb));
    auto *d_bentries = ba.Alloc<J3PartEntry>(brows);
    auto *d_pentries = ba.Alloc<J3PartEntry>(prows);
    if (!d_bk || !d_pk || !d_u32 || !d_pm || !d_hist || !d_boff || !d_bpoff || !d_ppoff ||
        !d_stmp || !d_bentries || !d_pentries || (!hcols.empty() && !d_cols) ||
        (has_res && !d_re) || (has_tiny_res && !d_tre) || (!tail_ops.empty() && !d_tail)) {
        return TENZZA_JOIN_ERR_DEVICE_ALLOC;
    }
    if (!H2DAsync(d_bk, hb.data(), hb.size(), st) || !H2DAsync(d_pk, hp.data(), hp.size(), st) ||
        (!tail_ops.empty() && !H2DAsync(d_tail, tail_ops.data(), tail_ops.size(), st)) ||
        (has_res && !H2DAsync(d_re, &hres, 1u, st)) ||
        (has_tiny_res && !H2DAsync(d_tre, &h_tiny_res, 1u, st)) ||
        (!hcols.empty() && !H2DAsync(d_cols, hcols.data(), hcols.size(), st)) ||
        !ZeroAsync(d_u32, 4u, st)) {
        return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    }

    ZeroMatAggCtxDev agg{};
    const int32_t szrc = SetupZeroMatDevice(za, d_cols, d_u32 + 2u, ba, st, agg);
    if (szrc != TENZZA_JOIN_OK) return szrc;

    const JoinBloomDev bl = MakeBloomDev(join_plan->bloom_pushdown_or_null);

    // Pass 1: Partition Build Side into P L2-sized buckets.
    if (!ZeroAsync(d_hist + b_hlen, 1u, st)) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    PzRadixPartKernel<false, true><<<b_blocks, kBlockThreads, 0, st>>>(
        d_bk, equi_nk, ndfm, brows, pbits, bl, nullptr, join_plan->join_kind, d_hist, nullptr,
        d_u32, agg);
    size_t st_b = std::max<size_t>(4096u, scan_tb);
    if (HipFail(hipGetLastError()) ||
        HipFail(tenzza::runtime::prim::ExclusiveSum(d_stmp, st_b, d_hist, d_boff, b_hlen + 1u, st))) {
        return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    }
    PzExtractPartOffKernel<<<(nparts + 256u) / 256u, 256u, 0, st>>>(d_boff, nparts, b_blocks, d_bpoff);
    PzRadixPartKernel<true, true><<<b_blocks, kBlockThreads, 0, st>>>(
        d_bk, equi_nk, ndfm, brows, pbits, bl, nullptr, join_plan->join_kind, d_boff, d_bentries,
        d_u32, agg);

    std::vector<uint32_t> h_bpoff(nparts + 1u, 0u);
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(h_bpoff.data(), d_bpoff, (nparts + 1u) * sizeof(uint32_t),
                               hipMemcpyDeviceToHost, st)) ||
        HipFail(hipStreamSynchronize(st))) {
        return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    }

    // Pass 2: Partition Probe Side into P buckets (and immediately sink unmatched NULL/bloom probe rows).
    if (!ZeroAsync(d_hist + p_hlen, 1u, st)) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    PzRadixPartKernel<false, false><<<p_blocks, kBlockThreads, 0, st>>>(
        d_pk, equi_nk, ndfm, prows, pbits, bl, probe_fmask, join_plan->join_kind, d_hist, nullptr,
        nullptr, agg);
    size_t st_p = std::max<size_t>(4096u, scan_tb);
    if (HipFail(hipGetLastError()) ||
        HipFail(tenzza::runtime::prim::ExclusiveSum(d_stmp, st_p, d_hist, d_boff, p_hlen + 1u, st))) {
        return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    }
    PzExtractPartOffKernel<<<(nparts + 256u) / 256u, 256u, 0, st>>>(d_boff, nparts, p_blocks, d_ppoff);
    PzRadixPartKernel<true, false><<<p_blocks, kBlockThreads, 0, st>>>(
        d_pk, equi_nk, ndfm, prows, pbits, bl, probe_fmask, join_plan->join_kind, d_boff,
        d_pentries, nullptr, agg);

    std::vector<uint32_t> h_ppoff(nparts + 1u, 0u);
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(h_ppoff.data(), d_ppoff, (nparts + 1u) * sizeof(uint32_t),
                               hipMemcpyDeviceToHost, st)) ||
        HipFail(hipStreamSynchronize(st))) {
        return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    }

    // Pass 3: Per-Partition L2 Build + Direct ZeroMat Probe (reusing a single L2-sized partition HT buffer).
    uint32_t max_bc = 0u;
    for (uint32_t p = 0u; p < nparts; ++p) {
        const uint32_t bc = h_bpoff[p + 1u] - h_bpoff[p];
        if (bc > max_bc) max_bc = bc;
    }
    const uint64_t max_slots = (max_bc > 0u) ? J3PartSlotsFor(max_bc) : 0ULL;
    J3ChainSlot8 *d_p_slots = nullptr;
    uint32_t *d_p_dup = nullptr;
    if (max_bc > 0u) {
        d_p_slots = static_cast<J3ChainSlot8 *>(temp_pool.AllocBytes(static_cast<size_t>(max_slots) * sizeof(J3ChainSlot8)));
        d_p_dup = static_cast<uint32_t *>(temp_pool.AllocBytes(static_cast<size_t>(max_bc) * sizeof(uint32_t)));
        if (!d_p_slots || !d_p_dup) return TENZZA_JOIN_ERR_DEVICE_ALLOC;
    }

    PzPartProbeParams hpm{};
    hpm.bkeys = d_bk; hpm.pkeys = d_pk; hpm.nk = equi_nk; hpm.ndf_mask = ndfm;
    hpm.join_kind = join_plan->join_kind; hpm.tail_ops = d_tail;
    hpm.tail_count = static_cast<uint32_t>(tail_ops.size());
    hpm.res = PzResidualEvalDev{d_re, d_tre, tiny_res_tbl, {0u}};
    hpm.cols = d_cols; hpm.ovf_flag = d_u32 + 2u; hpm.agg = agg;
    hpm.dedup_build = can_dedup ? 1u : 0u;
    if (!H2DAsync(d_pm, &hpm, 1u, st)) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;

    const bool emit_empty_part_probe =
        (join_plan->join_kind == TENZZA_JOIN_LEFT || join_plan->join_kind == TENZZA_JOIN_ANTI ||
         join_plan->join_kind == TENZZA_JOIN_MARK);
    for (uint32_t p = 0u; p < nparts; ++p) {
        if (tenzza::runtime::IsActiveThreadCancelled()) return TENZZA_ERR_CANCELLED;
        const uint32_t p_start = h_ppoff[p];
        const uint32_t p_cnt = h_ppoff[p + 1u] - p_start;
        if (p_cnt == 0u) continue;
        const uint32_t b_start = h_bpoff[p];
        const uint32_t b_cnt = h_bpoff[p + 1u] - b_start;
        if (b_cnt == 0u) {
            if (!emit_empty_part_probe) continue;
            PzProbePartitionZeroMatKernel<<<GridFor(p_cnt), kBlockThreads, kPzSmemPreAggBytes, st>>>(
                d_pm, d_bentries, b_start, d_pentries, p_start, p_cnt, 0ULL, nullptr, nullptr);
            if (HipFail(hipGetLastError())) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
            continue;
        }
        const uint64_t p_slots = J3PartSlotsFor(b_cnt);
        if (HipFail(hipMemsetAsync(d_p_slots, 0, static_cast<size_t>(p_slots) * sizeof(J3ChainSlot8), st))) {
            return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
        }
        PzBuildPartitionHtKernel<<<GridFor(b_cnt), kBlockThreads, 0, st>>>(
            d_bentries, b_start, b_cnt, p_slots - 1ULL, d_bk, equi_nk, ndfm,
            can_dedup ? 1u : 0u, d_p_slots, d_p_dup);
        PzProbePartitionZeroMatKernel<<<GridFor(p_cnt), kBlockThreads, kPzSmemPreAggBytes, st>>>(
            d_pm, d_bentries, b_start, d_pentries, p_start, p_cnt, p_slots - 1ULL, d_p_slots, d_p_dup);
        if (HipFail(hipGetLastError())) return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    }

    uint32_t hovf = 0u;
    if (HipFail(hipMemcpyAsync(&hovf, d_u32 + 2u, sizeof(hovf), hipMemcpyDeviceToHost, st)) ||
        HipFail(hipStreamSynchronize(st))) {
        return TENZZA_JOIN_ERR_KERNEL_LAUNCH;
    }
    if (hovf != 0u) return TENZZA_JOIN_ERR_EXPR_OVERFLOW;

    // Pass 4: Finalize ZeroMat Agg Output into caller's TenzzaAggResultDesc.
    const int32_t frc = FinalizeZeroMatHost(za, agg, agg_result_inout, ba, st);
    guard.dirty = false;
    if (frc == TENZZA_JOIN_OK) {
        agg_result_inout->partitions_processed = nparts;
        agg_result_inout->executed_variant = TENZZA_AGG_VARIANT_L2_RADIX;
    }
    return frc;
}
