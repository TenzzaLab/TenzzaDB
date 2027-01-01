// SPDX-License-Identifier: Apache-2.0
// Pure native GPU Core GPU Hash Join Probe Engine (J1 SMEM Broadcast, J2 Lock-Free
// Chained Probe, J3 Streaming Radix-Partitioned) and Multi-Way Chained Star/Snowflake
// Pipeline (1..8 builds) with optional zero-materialization Probe->Expr->Agg sink.
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).

#include "ops/join/join_probe_internal.hpp"
#include "runtime/memory_arbitrator.hpp"
#include "storage/block_fsst_sym_cache.hpp"
#include "storage/vnative_dict_view.hpp"
#include "ops/join/join_semi_dedup_hashset.hpp"
#include "ops/join/join_skew_expand.hpp"

namespace tenzza::join::core {
namespace {

// Low-register persistent super-tiled probe kernel for single fixed-width equi-join pair output
// (INNER/LEFT, no residual/tail): 8x fewer global atomics, opt-in inline-key SMEM/L2 lookup,
// 128-bit uint4 coalesced flat non-null i32/i64 probe loads, and 2-barrier warp-shuffle scan.
template <bool kDirBkt>
__device__ __forceinline__ uint32_t FastPairsLookup(const JoinHashSlot16 *ht,
                                                    uint64_t mask, uint8_t inline_mode,
                                                    uint64_t pk0, uint64_t ph, uint32_t &snext) {
    if constexpr (kDirBkt) {
        const JoinHashSlot16 sl = ht[ph & mask];
        snext = sl.next_dup;
        return (sl.build_row_id != kEmptyRowId && snext == kNoNextDup && sl.hash64 != pk0)
                   ? kEmptyRowId
                   : sl.build_row_id;
    }
    return LookupInlineOpenAddr(ht, mask, inline_mode, pk0, ph, snext);
}

template <bool kSmem, bool kDirBkt>
__global__ void CoreProbeFastPairsKernel(CoreProbeParams pm, JoinFixedKeyView bkey0,
                                         JoinFixedKeyView pkey0, uint32_t skew_abort_th = 0u) {
    (void)bkey0;
    if (skew_abort_th != 0u && pm.b_has_null != nullptr && pm.b_has_null[1] > skew_abort_th) return;
    extern __shared__ uint4 s_dyn_raw[];
    __shared__ JoinBlockScanSmem s_scan;
    __shared__ uint64_t s_pruned[kBlockThreads];
    __shared__ uint32_t s_aborted;
    constexpr uint32_t kSuper = 8u;
    const uint32_t tid = threadIdx.x;
    const uint8_t inl_mode = pm.inline_key_mode;
    JoinHashSlot16 *s_slots = kSmem ? reinterpret_cast<JoinHashSlot16 *>(s_dyn_raw) : nullptr;
    if constexpr (kSmem) {
        const uint32_t load_slots = static_cast<uint32_t>(pm.cap_mask + 1ULL) +
                                    ((!kDirBkt && inl_mode == 2u) ? 1u : 0u);
        for (uint32_t i = tid; i < load_slots; i += kBlockThreads) s_slots[i] = pm.slots[i];
        __syncthreads();
    }

    const JoinHashSlot16 *ht = kSmem ? s_slots : pm.slots;
    const bool is_left = (pm.join_kind == TENZZA_JOIN_LEFT);
    const bool bloom_zm_signed =
        pm.bloom.enabled && pm.bloom.has_zonemap &&
        (pkey0.dtype == TENZZA_DTYPE_I8 || pkey0.dtype == TENZZA_DTYPE_I16 ||
         pkey0.dtype == TENZZA_DTYPE_I32 || pkey0.dtype == TENZZA_DTYPE_I64);
    const bool vec_i32_ok =
        (pkey0.has_nulls == 0u) && (pkey0.kind == 2u || pkey0.kind == 6u) &&
        ((reinterpret_cast<uintptr_t>(pkey0.data) & 15u) == 0u);
    const bool vec_i64_ok =
        (pkey0.has_nulls == 0u) && (pkey0.kind == 3u || pkey0.kind == 7u) &&
        ((reinterpret_cast<uintptr_t>(pkey0.data) & 15u) == 0u);
    const bool vec_signed = (pkey0.kind == 2u);
    const uint64_t raw_rpb = (pm.probe_rows + gridDim.x - 1ULL) / gridDim.x;
    const uint64_t rows_per_blk = (raw_rpb + 3ULL) & ~3ULL;
    const uint64_t r_beg_raw = static_cast<uint64_t>(blockIdx.x) * rows_per_blk;
    const uint64_t r_beg = (r_beg_raw < pm.probe_rows) ? r_beg_raw : pm.probe_rows;
    const uint64_t r_end = (r_beg + rows_per_blk < pm.probe_rows) ? (r_beg + rows_per_blk) : pm.probe_rows;
    uint64_t my_pruned = 0ULL;
    uint32_t cancel_iter = 0u;

    auto probe_one = [&](uint64_t pk0, bool p_null, int32_t &first_b_out) -> uint32_t {
        first_b_out = -1;
        uint32_t mcnt = 0u;
        bool skip = p_null || (pm.build_rows == 0ULL);
        uint64_t ph = 0ULL;
        if (!skip) ph = HashSingleFixedKey(pk0);
        if (!skip && pm.bloom.enabled) {
            const bool fail = (pm.bloom.has_zonemap && pm.bloom.build_row_count == 0ULL) ||
                              (bloom_zm_signed && (static_cast<int64_t>(pk0) < pm.bloom.min_i64 ||
                                                   static_cast<int64_t>(pk0) > pm.bloom.max_i64)) ||
                              (pm.bloom.d_words && pm.bloom.num_blocks > 0ULL &&
                               !BloomBlockTest(pm.bloom.d_words, pm.bloom.num_blocks, ph));
            if (fail) { skip = true; ++my_pruned; }
        }
        if (!skip) {
            uint32_t snext = kNoNextDup;
            const uint32_t head = FastPairsLookup<kDirBkt>(ht, pm.cap_mask, inl_mode, pk0, ph, snext);
            if (head != kEmptyRowId) {
                if constexpr (kDirBkt) {
                    if (snext == kNoNextDup) {
                        first_b_out = static_cast<int32_t>(head);
                        mcnt = 1u;
                    } else {
                        for (uint32_t cur = head; cur != kEmptyRowId;
                             cur = (cur == head) ? snext : pm.dup_next[cur]) {
                            if (pm.dir_hashes[cur] == pk0) {
                                if (mcnt == 0u) first_b_out = static_cast<int32_t>(cur);
                                ++mcnt;
                            }
                        }
                    }
                } else {
                    first_b_out = static_cast<int32_t>(head);
                    for (uint32_t cur = head; cur != kEmptyRowId;
                         cur = (cur == head) ? snext : pm.dup_next[cur]) {
                        ++mcnt;
                    }
                }
            }
        }
        return is_left ? (mcnt ? mcnt : 1u) : mcnt;
    };

    for (uint64_t sb = r_beg; sb < r_end;
         sb += static_cast<uint64_t>(kSuper) * kBlockThreads, ++cancel_iter) {
        if (pm.d_abort_flag != nullptr && cancel_iter > 0u && (cancel_iter & 127u) == 0u) {
            if (tid == 0u) {
                s_aborted = tenzza::runtime::DeviceCancelFlagTripped(pm.d_abort_flag) ? 1u : 0u;
            }
            __syncthreads();
            if (s_aborted != 0u) return;
        }
        const uint64_t st_rows =
            (sb + static_cast<uint64_t>(kSuper) * kBlockThreads <= r_end)
                ? (static_cast<uint64_t>(kSuper) * kBlockThreads)
                : (r_end - sb);
        const bool full_tile = (pm.probe_fmask == nullptr) && (st_rows == static_cast<uint64_t>(kSuper) * kBlockThreads);
        const bool use_vec_i32 = full_tile && vec_i32_ok;
        const bool use_vec_i64 = full_tile && vec_i64_ok;

        int32_t r_b[kSuper];
        uint32_t mask_one = 0u, mask_multi = 0u, my_sum = 0u;

        if (use_vec_i32) {
            const uint32_t *base_u32 = static_cast<const uint32_t *>(pkey0.data) + sb;
            const uint4 v0 = reinterpret_cast<const uint4 *>(base_u32)[tid];
            const uint4 v1 = reinterpret_cast<const uint4 *>(base_u32 + 1024u)[tid];
            const uint32_t raw8[kSuper] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
            #pragma unroll
            for (uint32_t u = 0u; u < kSuper; ++u) {
                const uint64_t pk0 =
                    vec_signed ? static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(raw8[u])))
                               : static_cast<uint64_t>(raw8[u]);
                const uint32_t em = probe_one(pk0, false, r_b[u]);
                if (em == 1u) mask_one |= (1u << u);
                else if (em > 1u) mask_multi |= (1u << u);
                my_sum += em;
            }
        } else if (use_vec_i64) {
            const uint64_t *base_u64 = static_cast<const uint64_t *>(pkey0.data) + sb;
            #pragma unroll
            for (uint32_t c = 0u; c < 4u; ++c) {
                const uint4 vc = reinterpret_cast<const uint4 *>(base_u64 + static_cast<uint64_t>(c) * 512ULL)[tid];
                const uint64_t k_lo = static_cast<uint64_t>(vc.x) | (static_cast<uint64_t>(vc.y) << 32u);
                const uint64_t k_hi = static_cast<uint64_t>(vc.z) | (static_cast<uint64_t>(vc.w) << 32u);
                const uint32_t u0 = c * 2u;
                const uint32_t em0 = probe_one(k_lo, false, r_b[u0]);
                if (em0 == 1u) mask_one |= (1u << u0);
                else if (em0 > 1u) mask_multi |= (1u << u0);
                my_sum += em0;
                const uint32_t u1 = u0 + 1u;
                const uint32_t em1 = probe_one(k_hi, false, r_b[u1]);
                if (em1 == 1u) mask_one |= (1u << u1);
                else if (em1 > 1u) mask_multi |= (1u << u1);
                my_sum += em1;
            }
        } else {
            #pragma unroll
            for (uint32_t u = 0u; u < kSuper; ++u) {
                r_b[u] = -1;
                const uint64_t prow = sb + static_cast<uint64_t>(u) * kBlockThreads + tid;
                if (prow >= r_end || (pm.probe_fmask != nullptr && !RowIsValid(pm.probe_fmask, prow))) continue;
                bool nr = false;
                const uint64_t pk0 = (pm.build_rows == 0ULL) ? 0ULL : ReadCanonicalFixedKey64Fast(pkey0, prow, nr);
                const uint32_t em = probe_one(pk0, nr, r_b[u]);
                if (em == 1u) mask_one |= (1u << u);
                else if (em > 1u) mask_multi |= (1u << u);
                my_sum += em;
            }
        }

        uint32_t bt = 0u, has_multi = 0u;
        uint64_t base_out = 0ULL;
        const uint32_t mo = BlockExclScan256Reserve(
            my_sum, mask_multi != 0u ? 1u : 0u, cancel_iter & 1u, s_scan, pm.write_pos, bt,
            has_multi, base_out);
        if (bt != 0u) {
            auto row_for_u = [&](uint32_t u) -> uint64_t {
                if (use_vec_i32) {
                    return sb + (static_cast<uint64_t>(u >> 2u) * 1024ULL) +
                           (static_cast<uint64_t>(tid) << 2u) + static_cast<uint64_t>(u & 3u);
                }
                if (use_vec_i64) {
                    return sb + (static_cast<uint64_t>(u >> 1u) * 512ULL) +
                           (static_cast<uint64_t>(tid) << 1u) + static_cast<uint64_t>(u & 1u);
                }
                return sb + static_cast<uint64_t>(u) * kBlockThreads + tid;
            };
            if (has_multi == 0u && static_cast<uint64_t>(bt) == st_rows) {
                if (use_vec_i32 && (base_out & 3ULL) == 0ULL &&
                    base_out + st_rows <= pm.max_out_cap &&
                    ((reinterpret_cast<uintptr_t>(pm.p_out) & 15u) == 0u) &&
                    (!pm.b_out || ((reinterpret_cast<uintptr_t>(pm.b_out) & 15u) == 0u))) {
                    const uint64_t off0 = static_cast<uint64_t>(tid) << 2u;
                    const int32_t p0 = static_cast<int32_t>(sb + off0);
                    *reinterpret_cast<int4 *>(pm.p_out + base_out + off0) =
                        make_int4(p0, p0 + 1, p0 + 2, p0 + 3);
                    const int32_t p1 = p0 + 1024;
                    *reinterpret_cast<int4 *>(pm.p_out + base_out + 1024ULL + off0) =
                        make_int4(p1, p1 + 1, p1 + 2, p1 + 3);
                    if (pm.b_out) {
                        *reinterpret_cast<int4 *>(pm.b_out + base_out + off0) =
                            make_int4(r_b[0], r_b[1], r_b[2], r_b[3]);
                        *reinterpret_cast<int4 *>(pm.b_out + base_out + 1024ULL + off0) =
                            make_int4(r_b[4], r_b[5], r_b[6], r_b[7]);
                    }
                } else {
                    #pragma unroll
                    for (uint32_t u = 0u; u < kSuper; ++u) {
                        const uint64_t prow = row_for_u(u);
                        const uint64_t off = prow - sb;
                        if (off < st_rows && base_out + off < pm.max_out_cap) {
                            pm.p_out[base_out + off] = static_cast<int32_t>(prow);
                            if (pm.b_out) pm.b_out[base_out + off] = r_b[u];
                        }
                    }
                }
            } else {
                uint64_t d = base_out + mo;
                for (uint32_t u = 0u; u < kSuper; ++u) {
                    const uint64_t prow = row_for_u(u);
                    if ((mask_one >> u) & 1u) {
                        if (d < pm.max_out_cap) {
                            pm.p_out[d] = static_cast<int32_t>(prow);
                            if (pm.b_out) pm.b_out[d] = r_b[u];
                        }
                        ++d;
                    } else if ((mask_multi >> u) & 1u) {
                        bool nr = false;
                        const uint64_t pk0 = ReadCanonicalFixedKey64Fast(pkey0, prow, nr);
                        const uint64_t ph = HashSingleFixedKey(pk0);
                        uint32_t snext = kNoNextDup;
                        const uint32_t head = FastPairsLookup<kDirBkt>(
                            ht, pm.cap_mask, inl_mode, pk0, ph, snext);
                        for (uint32_t cur = head; cur != kEmptyRowId;
                             cur = (cur == head) ? snext : pm.dup_next[cur]) {
                            if constexpr (kDirBkt) {
                                if (pm.dir_hashes[cur] != pk0) continue;
                            }
                            if (d < pm.max_out_cap) {
                                pm.p_out[d] = static_cast<int32_t>(prow);
                                if (pm.b_out) pm.b_out[d] = static_cast<int32_t>(cur);
                            }
                            ++d;
                        }
                    }
                }
            }
        }
    }
    if (pm.bloom.enabled && pm.bloom_pruned) {
        const uint64_t bp = BlockReduceSum256U64(my_pruned, s_pruned);
        if (tid == 0u && bp > 0ULL) atomicAdd(pm.bloom_pruned, static_cast<U64>(bp));
    }
}

inline void LaunchCoreProbeFastPairs(bool use_smem, bool dir_bkt, uint32_t pg, size_t dyn_smem,
                                     hipStream_t st, const CoreProbeParams &pm,
                                     const JoinFixedKeyView &bkey0,
                                     const JoinFixedKeyView &pkey0,
                                     uint32_t skew_abort_th = 0u) {
    if (use_smem && dir_bkt) {
        CoreProbeFastPairsKernel<true, true><<<pg, kBlockThreads, dyn_smem, st>>>(pm, bkey0, pkey0, 0u);
    } else if (use_smem) {
        CoreProbeFastPairsKernel<true, false><<<pg, kBlockThreads, dyn_smem, st>>>(pm, bkey0, pkey0, 0u);
    } else {
        CoreProbeFastPairsKernel<false, false><<<pg, kBlockThreads, 0, st>>>(pm, bkey0, pkey0, skew_abort_th);
    }
}

__device__ __forceinline__ bool BuildRowMatchesVarcharSpan(
    const JoinKeyColumnDevice &bcol, uint64_t bo, const uint8_t *ep, uint32_t elen,
    const uint64_t *esym, const uint8_t *eslen, bool e_fsst) {
    if (bcol.str.german_view != nullptr) {
        const auto bg = tenzza::string::german::LoadGermanStr16(bcol.str.german_view, bo);
        return GermanStrEqualsResolvedSpan(bg, ep, elen, esym, eslen, e_fsst);
    }
    const uint8_t *bp = nullptr;
    uint32_t bl = 0u;
    const uint64_t *bsym = nullptr;
    const uint8_t *blen = nullptr;
    bool b_fsst = false;
    bool b_null = IsSelfValidatingJoinString(bcol.str.encoding_kind) ? false : !KeyRowIsValid(bcol, bo);
    if (!b_null) ResolveJoinStringSpan(bcol.str, bo, bp, bl, bsym, blen, b_fsst, b_null);
    if (b_null) return false;
    return StringSpansEqualExact(bp, bl, bsym, blen, b_fsst, ep, elen, esym, eslen, e_fsst);
}

template <bool kDirBkt>
__device__ inline int CheckCandidateGerman(
    const CoreProbeParams &pm, uint32_t cur, uint64_t ph, uint64_t prow,
    const tenzza::string::german::TenzzaGermanStr16 *b_german,
    const tenzza::string::german::TenzzaGermanStr16 &probe_gstr, uint64_t &bo) {
    if constexpr (kDirBkt) if (pm.dir_hashes[cur] != ph) return 0;
    bo = pm.brow_map ? static_cast<uint64_t>(pm.brow_map[cur]) : static_cast<uint64_t>(cur);
    const auto bg = tenzza::string::german::LoadGermanStr16(b_german, bo);
    if (!tenzza::string::german::GermanStrEqual(bg, probe_gstr)) return 0;
    if (pm.tail_count && !MatchJoinKeyTail(pm, bo, prow)) return 0;
    const int32_t rids[2] = {static_cast<int32_t>(bo), static_cast<int32_t>(prow)};
    return EvalResidual3Valued(pm.res_expr, pm.cols, rids, pm.ovf_flag);
}

template <bool kDirBkt>
__device__ inline int CheckCandidateDualFixed(
    const CoreProbeParams &pm, uint32_t cur, uint64_t ph, uint64_t prow,
    const JoinFixedKeyView &bkey0, const JoinFixedKeyView &bkey1,
    uint64_t probe_k0, uint64_t probe_k1, uint64_t &bo) {
    if constexpr (kDirBkt) if (pm.dir_hashes[cur] != ph) return 0;
    bo = pm.brow_map ? static_cast<uint64_t>(pm.brow_map[cur]) : static_cast<uint64_t>(cur);
    if (LoadCanonicalFixedKey64Fast(bkey0, bo) != probe_k0 ||
        LoadCanonicalFixedKey64Fast(bkey1, bo) != probe_k1) return 0;
    if (pm.tail_count && !MatchJoinKeyTail(pm, bo, prow)) return 0;
    const int32_t rids[2] = {static_cast<int32_t>(bo), static_cast<int32_t>(prow)};
    return EvalResidual3Valued(pm.res_expr, pm.cols, rids, pm.ovf_flag);
}

__global__ void BuildInlineAntiBloomKernel(const JoinKeyColumnDevice *d_bkeys, uint32_t nk,
                                           uint64_t brows, uint32_t *d_bloom_words,
                                           uint64_t num_blocks) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    const bool single_fixed = (nk == 1u && IsFixed64JoinKeyDType(d_bkeys[0].dtype));
    const bool dual_fixed =
        (nk == 2u && IsFixed64JoinKeyDType(d_bkeys[0].dtype) && IsFixed64JoinKeyDType(d_bkeys[1].dtype));
    const JoinFixedKeyView bk0 =
        (single_fixed || dual_fixed) ? MakeJoinFixedKeyView(d_bkeys[0]) : JoinFixedKeyView{};
    const JoinFixedKeyView bk1 = dual_fixed ? MakeJoinFixedKeyView(d_bkeys[1]) : JoinFixedKeyView{};
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; r < brows;
         r += stride) {
        bool nr = false;
        uint64_t h = 0ULL;
        if (single_fixed) {
            const uint64_t k0 = ReadCanonicalFixedKey64Fast(bk0, r, nr);
            if (!nr) h = HashSingleFixedKey(k0);
        } else if (dual_fixed) {
            bool nr1 = false;
            const uint64_t k0 = ReadCanonicalFixedKey64Fast(bk0, r, nr);
            const uint64_t k1 = nr ? 0ULL : ReadCanonicalFixedKey64Fast(bk1, r, nr1);
            nr = nr || nr1;
            if (!nr) h = HashDualFixedKeys(k0, k1);
        } else {
            h = HashMultiKeyRowCold(d_bkeys, nk, 0u, r, nr);
        }
        if (!nr) {
            BloomBlockInsertDevice(d_bloom_words, num_blocks, h);
        }
    }
}

__global__ void BuildSmallVarcharFilterKernel(const JoinKeyColumnDevice *d_bkeys, uint64_t brows,
                                              SmallVarcharBuildFilter *d_out) {
    __shared__ uint32_t s_min[kBlockThreads];
    __shared__ uint32_t s_max[kBlockThreads];
    __shared__ uint64_t s_mask[kBlockThreads];
    __shared__ uint32_t s_flags[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    uint32_t l_min = UINT32_MAX, l_max = 0u, l_flags = 0u;
    uint64_t l_mask = 0ULL;
    if (static_cast<uint64_t>(tid) < brows) {
        const JoinKeyColumnDevice &bcol = d_bkeys[0];
        const uint8_t *bp = nullptr;
        uint32_t bl = 0u;
        const uint64_t *bsym = nullptr;
        const uint8_t *blen = nullptr;
        bool b_fsst = false;
        bool b_null = IsSelfValidatingJoinString(bcol.str.encoding_kind) ? false : !KeyRowIsValid(bcol, tid);
        if (!b_null) ResolveJoinStringSpan(bcol.str, tid, bp, bl, bsym, blen, b_fsst, b_null);
        if (!b_null) {
            const uint32_t dlen = b_fsst ? tenzza::tl::FsstMeasureLen(bp, 0u, bl, blen) : bl;
            l_flags = 1u | ((dlen == 0u) ? 2u : 0u);
            l_min = dlen;
            l_max = dlen;
            if (dlen < 64u) l_mask = (1ULL << dlen);
        }
    }
    s_min[tid] = l_min;
    s_max[tid] = l_max;
    s_mask[tid] = l_mask;
    s_flags[tid] = l_flags;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) {
            if (s_min[tid + s] < s_min[tid]) s_min[tid] = s_min[tid + s];
            if (s_max[tid + s] > s_max[tid]) s_max[tid] = s_max[tid + s];
            s_mask[tid] |= s_mask[tid + s];
            s_flags[tid] |= s_flags[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0u) {
        SmallVarcharBuildFilter f{};
        f.len_mask = s_mask[0];
        f.min_len = s_min[0];
        f.max_len = s_max[0];
        f.has_valid = (s_flags[0] & 1u) ? 1u : 0u;
        f.has_empty = (s_flags[0] & 2u) ? 1u : 0u;
        f.enabled = 1u;
        *d_out = f;
    }
}

__global__ void ScanVNativeLocalDictPrefixKernel(tenzza::storage::internal::VNativeColView vn,
                                                 uint32_t max_entries,
                                                 uint32_t *d_ld_prefix, uint32_t *d_total_out,
                                                 uint32_t *d_all_dict_out) {
    if (blockIdx.x != 0u || threadIdx.x != 0u) return;
    uint32_t tot = 0u;
    bool ovf = false;
    uint32_t all_dict = 1u;
    for (uint32_t s = 0u; s < vn.num_segs; ++s) {
        d_ld_prefix[s] = tot;
        const auto &seg = vn.d_segs[s];
        const bool is_dict_seg =
            tenzza::storage::IsDecodableDictSeg(seg, vn.d_fsst_syms, vn.d_fsst_slens);
        if (is_dict_seg) {
            if (seg.num_entries > max_entries - tot) {
                ovf = true;
                break;
            }
            tot += seg.num_entries;
        } else if (seg.valid_kind != TENZZA_VALID_ALL_NULL) {
            all_dict = 0u;
        }
    }
    d_ld_prefix[vn.num_segs] = ovf ? 0u : tot;
    *d_total_out = ovf ? 0xFFFFFFFFu : tot;
    if (d_all_dict_out != nullptr) *d_all_dict_out = ovf ? 0u : all_dict;
}

// Compact O(D_fact) exact cross-table dictionary-remap lookup descriptor.
// d_first_b[e] encodes:
//   -2 : dict entry e itself is SQL NULL (for 3-valued MARK join)
//   -1 : non-null entry e has 0 matching build rows
//   >=0 && d_cnt[e] == 1 : exact single matching build_row_id
//   >=0 && d_cnt[e] >= 2 : CSR start offset into d_csr_brows[off .. off + cnt - 1]
struct ExactDictRemapDesc {
    const uint32_t *d_cnt;
    const int32_t *d_first_b;
    const int32_t *d_csr_brows;
    const uint32_t *d_ld_prefix;
    uint32_t *d_dict_hit_bits;
    uint32_t dict_len;
    uint8_t dict_mode;
    uint8_t _pad[3];
};

__device__ __forceinline__ void ResolvePreprobeDictEntrySpan(
    const JoinKeyColumnDevice &pcol, uint8_t dict_mode, uint32_t e, const uint32_t *d_ld_prefix,
    uint32_t s_same_seg, uint32_t s_seg_idx, uint32_t s_seg_pfx, uint32_t loaded_fsst_seg,
    const tenzza::storage::BlockFsstSymCache &s_fsst, const uint8_t *&ep, uint32_t &elen,
    const uint64_t *&esym, const uint8_t *&eslen, bool &e_fsst, bool &e_null, uint32_t &dlen) {
    ep = nullptr; elen = 0u; esym = nullptr; eslen = nullptr; e_fsst = false; e_null = false; dlen = 0u;
    if (dict_mode == 1u) {
        if (e > 0u) {
            const uint32_t off = pcol.str.offsets[e];
            elen = pcol.str.lengths ? pcol.str.lengths[e] : (pcol.str.offsets[e + 1u] - off);
            ep = (elen > 0u && pcol.str.char_arr) ? (pcol.str.char_arr + off) : nullptr;
        }
        dlen = elen;
    } else if (dict_mode == 2u) {
        if (e > 0u) {
            const auto &fl = pcol.str.flex;
            elen = fl.d_dict_len[e];
            ep = (elen > 0u) ? (fl.d_dict_bytes + fl.d_dict_off[e]) : nullptr;
        }
        dlen = elen;
    } else if (dict_mode == 3u) {
        if (pcol.str.dict_valid_bits != nullptr && !RowIsValid(pcol.str.dict_valid_bits, e)) {
            e_null = true;
        } else {
            const uint32_t off = pcol.str.offsets[e];
            elen = pcol.str.lengths ? pcol.str.lengths[e] : (pcol.str.offsets[e + 1u] - off);
            ep = (elen > 0u && pcol.str.char_arr) ? (pcol.str.char_arr + off) : nullptr;
            dlen = elen;
        }
    } else if (dict_mode == 4u) {
        const auto &vn = pcol.str.flex.vn;
        uint32_t lo = 0u, code = 0u;
        if (s_same_seg != 0u) {
            lo = s_seg_idx; code = e - s_seg_pfx;
        } else {
            uint32_t hi = vn.num_segs;
            while (lo + 1u < hi) {
                const uint32_t mid = lo + ((hi - lo) >> 1u);
                if (d_ld_prefix[mid] <= e) lo = mid;
                else hi = mid;
            }
            code = e - d_ld_prefix[lo];
        }
        const auto &seg = vn.d_segs[lo];
        const auto sv = tenzza::storage::VNativeDictSegView::FromColView(vn, seg);
        if (sv.IsNullCode(code)) {
            e_null = true;
        } else {
            const auto sp = sv.ReadEntryRaw(code);
            if (sp.is_null != 0u) {
                e_null = true;
            } else {
                ep = sp.ptr; elen = sp.len;
                if (sp.is_fsst != 0u && elen > 0u && ep != nullptr && sv.HasGlobalFsstTables()) {
                    const bool use_smem =
                        (s_same_seg != 0u &&
                         loaded_fsst_seg < tenzza::storage::BlockFsstSymCache::kClearedSeg &&
                         loaded_fsst_seg == sv.fsst_seg_id);
                    const auto *cache = use_smem ? &s_fsst : nullptr;
                    esym = sv.FsstSyms(cache); eslen = sv.FsstSlens(cache);
                    e_fsst = true;
                    dlen = tenzza::tl::FsstMeasureLen(ep, 0u, elen, eslen);
                } else {
                    dlen = elen;
                }
            }
        }
    }
}

__device__ __forceinline__ void PrepareDictMode4TileSmem(
    const JoinKeyColumnDevice &pcol, uint32_t dict_len, const uint32_t *d_ld_prefix, uint64_t base,
    uint32_t &s_same_seg, uint32_t &s_seg_idx, uint32_t &s_seg_pfx, uint32_t &loaded_fsst_seg,
    tenzza::storage::BlockFsstSymCache &s_fsst) {
    const auto &vn = pcol.str.flex.vn;
    __syncthreads();
    if (threadIdx.x == 0u) {
        uint32_t lo = 0u, hi = vn.num_segs;
        const uint32_t e0 = static_cast<uint32_t>(base);
        while (lo + 1u < hi) {
            const uint32_t mid = lo + ((hi - lo) >> 1u);
            if (d_ld_prefix[mid] <= e0) lo = mid;
            else hi = mid;
        }
        const uint32_t end_e =
            (static_cast<uint64_t>(dict_len) - base < static_cast<uint64_t>(blockDim.x))
                ? dict_len
                : static_cast<uint32_t>(base + blockDim.x);
        if (end_e <= d_ld_prefix[lo + 1u]) {
            s_same_seg = 1u; s_seg_idx = lo; s_seg_pfx = d_ld_prefix[lo];
        } else {
            s_same_seg = 0u;
        }
    }
    __syncthreads();
    if (s_same_seg != 0u) {
        const auto &seg0 = vn.d_segs[s_seg_idx];
        if (tenzza::storage::HasDictFsstSymtable(seg0, vn.d_fsst_syms, vn.d_fsst_slens)) {
            s_fsst.Load(vn.d_fsst_syms, vn.d_fsst_slens, seg0.fsst_seg_id, loaded_fsst_seg);
        }
    }
}

// Step 2a (O(D_fact) threads): exact match count + 1:1 build_row_id (or head/snext/h64 for fallback).
template <bool kDirBkt, bool kDedup>
__global__ void PreprobeDictRemapCountKernel(
    const JoinKeyColumnDevice *d_bkeys, const JoinKeyColumnDevice *d_pkeys, uint8_t dict_mode,
    uint32_t dict_len, const uint32_t *d_ld_prefix, const JoinHashSlot16 *d_slots,
    uint64_t cap_mask, const uint32_t *d_dup_next, const uint64_t *d_dir_hashes,
    const SmallVarcharBuildFilter *d_svf_or_null, uint32_t *d_cnt, int32_t *d_first_b,
    U64 *d_multi_tot, int32_t *d_dict_head_opt, uint32_t *d_dict_snext_opt,
    uint64_t *d_dict_h64_opt) {
    __shared__ tenzza::storage::BlockFsstSymCache s_fsst;
    __shared__ uint32_t s_same_seg, s_seg_idx, s_seg_pfx;
    const uint32_t tid = threadIdx.x;
    uint32_t loaded_fsst_seg = tenzza::storage::BlockFsstSymCache::kUnloadedSeg;
    if (tid == 0u) { s_same_seg = 0u; s_seg_idx = 0u; s_seg_pfx = 0u; }
    __syncthreads();
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    const JoinKeyColumnDevice &bcol = d_bkeys[0], &pcol = d_pkeys[0];
    for (uint64_t base = static_cast<uint64_t>(blockIdx.x) * blockDim.x; base < dict_len; base += stride) {
        if (dict_mode == 4u) {
            PrepareDictMode4TileSmem(pcol, dict_len, d_ld_prefix, base, s_same_seg, s_seg_idx,
                                     s_seg_pfx, loaded_fsst_seg, s_fsst);
        }
        const uint64_t e64 = base + tid;
        if (e64 >= dict_len) continue;
        const uint32_t e = static_cast<uint32_t>(e64);
        const uint8_t *ep = nullptr; uint32_t elen = 0u, dlen = 0u;
        const uint64_t *esym = nullptr; const uint8_t *eslen = nullptr;
        bool e_fsst = false, e_null = false;
        ResolvePreprobeDictEntrySpan(pcol, dict_mode, e, d_ld_prefix, s_same_seg, s_seg_idx,
                                     s_seg_pfx, loaded_fsst_seg, s_fsst, ep, elen, esym, eslen,
                                     e_fsst, e_null, dlen);
        if (e_null) {
            d_cnt[e] = 0u; d_first_b[e] = -2;
            if (d_dict_head_opt) d_dict_head_opt[e] = -1;
            continue;
        }
        if (d_svf_or_null != nullptr && d_svf_or_null->enabled != 0u &&
            SmallVarcharFilterRejects(*d_svf_or_null, dlen, false)) {
            d_cnt[e] = 0u; d_first_b[e] = -1;
            if (d_dict_head_opt) d_dict_head_opt[e] = -1;
            continue;
        }
        const uint64_t h64 = HashSingleVarcharSpanJoin(ep, elen, esym, eslen, e_fsst);
        if constexpr (kDedup) {
            int32_t match_b = -1;
            for (uint64_t pos = h64 & cap_mask;; pos = (pos + 1ULL) & cap_mask) {
                const JoinHashSlot16 sl = d_slots[pos];
                if (sl.hash64 == 0ULL) break;
                if (sl.hash64 == h64 &&
                    BuildRowMatchesVarcharSpan(bcol, sl.build_row_id, ep, elen, esym, eslen, e_fsst)) {
                    match_b = static_cast<int32_t>(sl.build_row_id);
                    break;
                }
            }
            d_cnt[e] = (match_b >= 0) ? 1u : 0u; d_first_b[e] = match_b;
            if (d_dict_head_opt) d_dict_head_opt[e] = match_b;
        } else {
            uint32_t head = kEmptyRowId, snext = kNoNextDup;
            if constexpr (kDirBkt) {
                const JoinHashSlot16 sl = d_slots[h64 & cap_mask];
                head = sl.build_row_id; snext = sl.next_dup;
                if (head != kEmptyRowId && snext == kNoNextDup && sl.hash64 != h64) head = kEmptyRowId;
            } else {
                head = LookupOpenAddr(d_slots, cap_mask, h64, snext);
            }
            uint32_t mcnt = 0u; int32_t first_b = -1;
            for (uint32_t cur = head; cur != kEmptyRowId; cur = (cur == head) ? snext : d_dup_next[cur]) {
                if constexpr (kDirBkt) { if (d_dir_hashes[cur] != h64) continue; }
                if (BuildRowMatchesVarcharSpan(bcol, cur, ep, elen, esym, eslen, e_fsst)) {
                    if (mcnt == 0u) first_b = static_cast<int32_t>(cur);
                    ++mcnt;
                }
            }
            d_cnt[e] = mcnt; d_first_b[e] = (mcnt == 1u) ? first_b : -1;
            if (mcnt >= 2u && d_multi_tot != nullptr) {
                atomicAdd(d_multi_tot, static_cast<U64>(mcnt));
            }
            if (d_dict_head_opt) {
                d_dict_head_opt[e] = (mcnt > 0u) ? static_cast<int32_t>(head) : -1;
                if (mcnt > 0u) { d_dict_snext_opt[e] = snext; d_dict_h64_opt[e] = h64; }
            }
        }
    }
}

// Step 2b (O(D_fact) threads, launched ONLY if 1:N duplicate matches exist): populates CSR build rows.
template <bool kDirBkt>
__global__ void PreprobeDictRemapFillCsrKernel(
    const JoinKeyColumnDevice *d_bkeys, const JoinKeyColumnDevice *d_pkeys, uint8_t dict_mode,
    uint32_t dict_len, const uint32_t *d_ld_prefix, const JoinHashSlot16 *d_slots,
    uint64_t cap_mask, const uint32_t *d_dup_next, const uint64_t *d_dir_hashes,
    const uint32_t *d_cnt, int32_t *d_first_b, int32_t *d_csr_brows, uint32_t *d_csr_cursor) {
    __shared__ tenzza::storage::BlockFsstSymCache s_fsst;
    __shared__ uint32_t s_same_seg, s_seg_idx, s_seg_pfx;
    const uint32_t tid = threadIdx.x;
    uint32_t loaded_fsst_seg = tenzza::storage::BlockFsstSymCache::kUnloadedSeg;
    if (tid == 0u) { s_same_seg = 0u; s_seg_idx = 0u; s_seg_pfx = 0u; }
    __syncthreads();
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    const JoinKeyColumnDevice &bcol = d_bkeys[0], &pcol = d_pkeys[0];
    for (uint64_t base = static_cast<uint64_t>(blockIdx.x) * blockDim.x; base < dict_len; base += stride) {
        if (dict_mode == 4u) {
            PrepareDictMode4TileSmem(pcol, dict_len, d_ld_prefix, base, s_same_seg, s_seg_idx,
                                     s_seg_pfx, loaded_fsst_seg, s_fsst);
        }
        const uint64_t e64 = base + tid;
        if (e64 >= dict_len) continue;
        const uint32_t e = static_cast<uint32_t>(e64), mcnt = d_cnt[e];
        if (mcnt < 2u) continue;
        const uint8_t *ep = nullptr; uint32_t elen = 0u, dlen = 0u;
        const uint64_t *esym = nullptr; const uint8_t *eslen = nullptr;
        bool e_fsst = false, e_null = false;
        ResolvePreprobeDictEntrySpan(pcol, dict_mode, e, d_ld_prefix, s_same_seg, s_seg_idx,
                                     s_seg_pfx, loaded_fsst_seg, s_fsst, ep, elen, esym, eslen,
                                     e_fsst, e_null, dlen);
        const uint64_t h64 = HashSingleVarcharSpanJoin(ep, elen, esym, eslen, e_fsst);
        uint32_t head = kEmptyRowId, snext = kNoNextDup;
        if constexpr (kDirBkt) {
            const JoinHashSlot16 sl = d_slots[h64 & cap_mask];
            head = sl.build_row_id; snext = sl.next_dup;
            if (head != kEmptyRowId && snext == kNoNextDup && sl.hash64 != h64) head = kEmptyRowId;
        } else {
            head = LookupOpenAddr(d_slots, cap_mask, h64, snext);
        }
        const uint32_t off = atomicAdd(d_csr_cursor, mcnt);
        d_first_b[e] = static_cast<int32_t>(off);
        uint32_t w = 0u;
        for (uint32_t cur = head; cur != kEmptyRowId && w < mcnt;
             cur = (cur == head) ? snext : d_dup_next[cur]) {
            if constexpr (kDirBkt) { if (d_dir_hashes[cur] != h64) continue; }
            if (BuildRowMatchesVarcharSpan(bcol, cur, ep, elen, esym, eslen, e_fsst)) {
                d_csr_brows[off + w++] = static_cast<int32_t>(cur);
            }
        }
    }
}

// O(D_fact) post-probe pass for RIGHT/FULL joins: expands hit dict entries into build-matched bitset.
__global__ void MarkBuildMatchedFromDictHitsKernel(ExactDictRemapDesc rm, uint32_t *d_bm) {
    TENZZA_HJ_GSTRIDE(e64, static_cast<uint64_t>(rm.dict_len)) {
        const uint32_t e = static_cast<uint32_t>(e64);
        if (((rm.d_dict_hit_bits[e >> 5u] >> (e & 31u)) & 1u) == 0u) continue;
        const uint32_t cnt = rm.d_cnt[e];
        const int32_t fb = rm.d_first_b[e];
        if (cnt == 1u && fb >= 0) {
            const uint32_t b = static_cast<uint32_t>(fb);
            atomicOr(&d_bm[b >> 5u], 1u << (b & 31u));
        } else if (cnt >= 2u && fb >= 0 && rm.d_csr_brows != nullptr) {
            const uint32_t base = static_cast<uint32_t>(fb);
            for (uint32_t j = 0u; j < cnt; ++j) {
                const uint32_t b = static_cast<uint32_t>(rm.d_csr_brows[base + j]);
                atomicOr(&d_bm[b >> 5u], 1u << (b & 31u));
            }
        }
    }
}

struct DictRemapSegCursor { uint32_t seg_idx = 0xFFFFFFFFu, pfx = 0u; uint64_t rstart = 0ULL, rend = 0ULL; };

__device__ __forceinline__ bool ReadProbeDictIdxWithCursor(
    const JoinKeyColumnDevice &pk0, const ExactDictRemapDesc &rm, uint64_t prow,
    DictRemapSegCursor &cur, uint32_t &d_idx_out) {
    if (rm.dict_mode == 1u) {
        const uint32_t c = pk0.str.dict_codes[prow]; d_idx_out = (c < rm.dict_len) ? c : 0u; return true;
    }
    if (rm.dict_mode == 2u) {
        uint64_t r_id = prow;
        if (pk0.str.flex.d_row_ids != nullptr) {
            const int32_t m = pk0.str.flex.d_row_ids[prow];
            if (m < 0) return false;
            r_id = static_cast<uint64_t>(m);
        }
        const uint32_t c = pk0.str.flex.d_dict_codes[r_id];
        if (c == 0xFFFFFFFFu) return false;
        d_idx_out = (c < rm.dict_len) ? c : 0u; return true;
    }
    if (rm.dict_mode == 3u) {
        if (pk0.str.row_valid_bits != nullptr && !RowIsValid(pk0.str.row_valid_bits, prow)) return false;
        uint64_t r_id = prow;
        if (pk0.str.indexed_row_ids != nullptr) {
            const int32_t m = pk0.str.indexed_row_ids[prow];
            if (m < 0) return false;
            r_id = static_cast<uint64_t>(m);
        }
        const uint32_t c = pk0.str.dict_codes[r_id];
        if (c == 0xFFFFFFFFu || c >= rm.dict_len) return false;
        d_idx_out = c; return true;
    }
    uint64_t r_id = prow;
    if (pk0.str.flex.d_row_ids != nullptr) {
        const int32_t m = pk0.str.flex.d_row_ids[prow];
        if (m < 0) return false;
        r_id = static_cast<uint64_t>(m);
    }
    const auto &vn = pk0.str.flex.vn;
    uint32_t sidx = cur.seg_idx;
    if (sidx == 0xFFFFFFFFu || r_id < cur.rstart || r_id >= cur.rend) {
        uint32_t dummy = 0u;
        if (sidx != 0xFFFFFFFFu && sidx + 1u < vn.num_segs && r_id >= cur.rend &&
            r_id >= vn.d_segs[sidx + 1u].row_start &&
            r_id < vn.d_segs[sidx + 1u].row_start + static_cast<uint64_t>(vn.d_segs[sidx + 1u].row_count)) {
            sidx = sidx + 1u;
        } else {
            sidx = tenzza::storage::internal::FindVNativeSegDev(vn, r_id, dummy);
        }
        if (sidx == 0xFFFFFFFFu) return false;
        const auto &seg = vn.d_segs[sidx];
        cur.seg_idx = sidx; cur.rstart = seg.row_start;
        cur.rend = seg.row_start + static_cast<uint64_t>(seg.row_count); cur.pfx = rm.d_ld_prefix[sidx];
    }
    const auto &seg = vn.d_segs[sidx];
    if (seg.valid_kind == TENZZA_VALID_ALL_NULL) return false;
    const uint32_t code = tenzza::storage::VNativeDictSegView::FromColView(vn, seg)
                              .ReadCode(static_cast<uint32_t>(r_id - cur.rstart));
    if (code == 0u) return false;
    d_idx_out = cur.pfx + code;
    return d_idx_out < rm.dict_len;
}

// Step 3 (O(N_fact) pure integer-only probe): ZERO string hashing, ZERO string byte reads.
template <bool kSmemRemap, bool kBitmaskOut>
__global__ void CoreProbeDictRemapFastKernel(CoreProbeParams pm, ExactDictRemapDesc rm,
                                             uint64_t *mark_valid_bits_out) {
    extern __shared__ uint4 s_dyn_raw[];
    __shared__ JoinBlockScanSmem s_scan;
    __shared__ uint32_t s_w32[8u], s_aborted;
    __shared__ uint64_t s_red[kBlockThreads];
    const uint32_t tid = threadIdx.x, dlen = rm.dict_len, hit_words = (dlen + 31u) >> 5u;
    const bool track_hit = (rm.d_dict_hit_bits != nullptr) &&
                           (pm.join_kind == TENZZA_JOIN_RIGHT || pm.join_kind == TENZZA_JOIN_FULL);
    const bool smem_hit = track_hit && kSmemRemap;
    uint32_t *s_cnt = kSmemRemap ? reinterpret_cast<uint32_t *>(s_dyn_raw) : nullptr;
    int32_t *s_first = kSmemRemap ? reinterpret_cast<int32_t *>(s_cnt + dlen) : nullptr;
    uint32_t *s_hit = smem_hit ? reinterpret_cast<uint32_t *>(s_first + dlen) : nullptr;
    if constexpr (kSmemRemap) {
        for (uint32_t i = tid; i < dlen; i += kBlockThreads) { s_cnt[i] = rm.d_cnt[i]; s_first[i] = rm.d_first_b[i]; }
        if (smem_hit) for (uint32_t i = tid; i < hit_words; i += kBlockThreads) s_hit[i] = 0u;
        __syncthreads();
    }
    const uint32_t *r_cnt = kSmemRemap ? s_cnt : rm.d_cnt;
    const int32_t *r_first = kSmemRemap ? s_first : rm.d_first_b;
    const JoinKeyColumnDevice &pk0 = pm.pkeys[0];
    const bool b_null = pm.b_has_null && (*pm.b_has_null != 0u);
    DictRemapSegCursor seg_cur{};

    if constexpr (kBitmaskOut) {
        const uint64_t alim = ((pm.probe_rows + kBlockThreads - 1ULL) / kBlockThreads) * kBlockThreads;
        uint64_t my_out = 0ULL; uint32_t iter = 0u;
        for (uint64_t bb = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; bb < alim;
             bb += static_cast<uint64_t>(gridDim.x) * kBlockThreads, ++iter) {
            if (pm.d_abort_flag != nullptr && iter > 0u && (iter & 255u) == 0u) {
                if (tid == 0u) s_aborted = tenzza::runtime::DeviceCancelFlagTripped(pm.d_abort_flag) ? 1u : 0u;
                __syncthreads();
                if (s_aborted != 0u) return;
            }
            const uint64_t prow = bb + tid;
            bool keep = false;
            if (prow < pm.probe_rows && (pm.probe_fmask == nullptr || RowIsValid(pm.probe_fmask, prow))) {
                uint32_t d_idx = 0u;
                const uint32_t mcnt = ReadProbeDictIdxWithCursor(pk0, rm, prow, seg_cur, d_idx) ? r_cnt[d_idx] : 0u;
                keep = (pm.join_kind == TENZZA_JOIN_SEMI) ? (mcnt > 0u) : (mcnt == 0u);
            }
            my_out += PackBlockMaskBits256(keep, bb, pm.probe_rows, s_w32, pm.bitmask_out);
        }
        const uint64_t tot = BlockReduceSum256U64(my_out, s_red);
        if (tid == 0u && tot > 0ULL) atomicAdd(pm.write_pos, static_cast<U64>(tot));
        return;
    }
    if (pm.join_kind == TENZZA_JOIN_MARK) {
        const uint64_t alim = ((pm.probe_rows + kBlockThreads - 1ULL) / kBlockThreads) * kBlockThreads;
        uint32_t iter = 0u;
        for (uint64_t bb = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; bb < alim;
             bb += static_cast<uint64_t>(gridDim.x) * kBlockThreads, ++iter) {
            if (pm.d_abort_flag != nullptr && iter > 0u && (iter & 255u) == 0u) {
                if (tid == 0u) s_aborted = tenzza::runtime::DeviceCancelFlagTripped(pm.d_abort_flag) ? 1u : 0u;
                __syncthreads();
                if (s_aborted != 0u) return;
            }
            const uint64_t prow = bb + tid;
            bool mark_valid = false;
            if (prow < pm.probe_rows) {
                if (pm.probe_fmask != nullptr && !RowIsValid(pm.probe_fmask, prow)) {
                    pm.mark_vals[prow] = 0u; if (pm.mark_vb) pm.mark_vb[prow] = 0u;
                } else {
                    uint32_t d_idx = 0u;
                    const bool ok = ReadProbeDictIdxWithCursor(pk0, rm, prow, seg_cur, d_idx);
                    const uint32_t mcnt = ok ? r_cnt[d_idx] : 0u;
                    const bool nr = !ok || (mcnt == 0u && r_first[d_idx] == -2);
                    pm.mark_vals[prow] = (pm.build_rows > 0ULL && mcnt > 0u) ? 1u : 0u;
                    mark_valid = (pm.build_rows == 0ULL || mcnt > 0u || !(nr || b_null));
                    if (pm.mark_vb) pm.mark_vb[prow] = mark_valid ? 1u : 0u;
                }
            }
            if (mark_valid_bits_out != nullptr) {
                (void)PackBlockMaskBits256(mark_valid, bb, pm.probe_rows, s_w32, mark_valid_bits_out);
            }
        }
        return;
    }

    constexpr uint32_t kSuper = 8u;
    const uint32_t *flat_codes = (rm.dict_mode == 1u) ? pk0.str.dict_codes
        : ((rm.dict_mode == 2u && pk0.str.flex.d_row_ids == nullptr) ? pk0.str.flex.d_dict_codes
        : ((rm.dict_mode == 3u && pk0.str.indexed_row_ids == nullptr && pk0.str.row_valid_bits == nullptr)
               ? pk0.str.dict_codes : nullptr));
    const bool vec_codes_ok = (flat_codes != nullptr) && ((reinterpret_cast<uintptr_t>(flat_codes) & 15u) == 0u);
    const uint64_t rows_per_blk = (((pm.probe_rows + gridDim.x - 1ULL) / gridDim.x) + 3ULL) & ~3ULL;
    const uint64_t r_beg = (static_cast<uint64_t>(blockIdx.x) * rows_per_blk < pm.probe_rows)
                               ? (static_cast<uint64_t>(blockIdx.x) * rows_per_blk) : pm.probe_rows;
    const uint64_t r_end = (r_beg + rows_per_blk < pm.probe_rows) ? (r_beg + rows_per_blk) : pm.probe_rows;
    const int32_t jk = pm.join_kind;

    auto eval_code = [&](uint32_t d_idx, bool valid_code, int32_t &out_b, uint32_t &out_cnt) -> uint32_t {
        out_b = -1; out_cnt = 0u;
        uint32_t mcnt = 0u; int32_t fb = -1;
        if (valid_code) {
            mcnt = r_cnt[d_idx];
            if (mcnt > 0u) {
                fb = r_first[d_idx];
                if (track_hit) {
                    uint32_t *dst = smem_hit ? s_hit : rm.d_dict_hit_bits;
                    const uint32_t w = d_idx >> 5u, bit = 1u << (d_idx & 31u);
                    if ((dst[w] & bit) == 0u) atomicOr(&dst[w], bit);
                }
            }
        }
        out_cnt = mcnt;
        if (jk == TENZZA_JOIN_INNER || jk == TENZZA_JOIN_RIGHT) { out_b = (mcnt > 0u) ? fb : -1; return mcnt; }
        if (jk == TENZZA_JOIN_LEFT || jk == TENZZA_JOIN_FULL) { out_b = (mcnt > 0u) ? fb : -1; return mcnt ? mcnt : 1u; }
        if (jk == TENZZA_JOIN_SEMI) {
            out_b = (mcnt == 1u) ? fb : ((mcnt >= 2u && rm.d_csr_brows) ? rm.d_csr_brows[fb] : -1);
            return mcnt ? 1u : 0u;
        }
        if (jk == TENZZA_JOIN_ANTI) { out_b = -1; return mcnt ? 0u : 1u; }
        if (mcnt > 1u) { atomicOr(pm.single_err, 1u); return 0u; }
        out_b = (mcnt == 1u) ? fb : -1;
        return 1u;
    };

    uint32_t iter = 0u;
    for (uint64_t sb = r_beg; sb < r_end; sb += static_cast<uint64_t>(kSuper) * kBlockThreads, ++iter) {
        if (pm.d_abort_flag != nullptr && iter > 0u && (iter & 127u) == 0u) {
            if (tid == 0u) s_aborted = tenzza::runtime::DeviceCancelFlagTripped(pm.d_abort_flag) ? 1u : 0u;
            __syncthreads();
            if (s_aborted != 0u) break;
        }
        const uint64_t st_rows = (sb + static_cast<uint64_t>(kSuper) * kBlockThreads <= r_end)
                                     ? (static_cast<uint64_t>(kSuper) * kBlockThreads) : (r_end - sb);
        const bool use_vec = vec_codes_ok && (pm.probe_fmask == nullptr) &&
                             (st_rows == static_cast<uint64_t>(kSuper) * kBlockThreads);
        int32_t r_b[kSuper]; uint32_t r_c[kSuper];
        uint32_t mask_one = 0u, mask_multi = 0u, my_sum = 0u;
        if (use_vec) {
            const uint32_t *base_c = flat_codes + sb;
            const uint4 v0 = reinterpret_cast<const uint4 *>(base_c)[tid];
            const uint4 v1 = reinterpret_cast<const uint4 *>(base_c + 1024u)[tid];
            const uint32_t raw8[kSuper] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
            #pragma unroll
            for (uint32_t u = 0u; u < kSuper; ++u) {
                uint32_t c = raw8[u]; bool ok = true;
                if (rm.dict_mode == 1u) { if (c >= dlen) c = 0u; }
                else if (rm.dict_mode == 2u) { if (c == 0xFFFFFFFFu) ok = false; else if (c >= dlen) c = 0u; }
                else if (c == 0xFFFFFFFFu || c >= dlen) ok = false;
                const uint32_t em = eval_code(c, ok, r_b[u], r_c[u]);
                if (em == 1u) mask_one |= (1u << u);
                else if (em > 1u) mask_multi |= (1u << u);
                my_sum += em;
            }
        } else {
            #pragma unroll
            for (uint32_t u = 0u; u < kSuper; ++u) {
                r_b[u] = -1; r_c[u] = 0u;
                const uint64_t prow = sb + static_cast<uint64_t>(u) * kBlockThreads + tid;
                if (prow >= r_end || (pm.probe_fmask != nullptr && !RowIsValid(pm.probe_fmask, prow))) continue;
                uint32_t d_idx = 0u;
                const bool ok = ReadProbeDictIdxWithCursor(pk0, rm, prow, seg_cur, d_idx);
                const uint32_t em = eval_code(d_idx, ok, r_b[u], r_c[u]);
                if (em == 1u) mask_one |= (1u << u);
                else if (em > 1u) mask_multi |= (1u << u);
                my_sum += em;
            }
        }
        uint32_t bt = 0u, has_multi = 0u; uint64_t base_out = 0ULL;
        const uint32_t mo = BlockExclScan256Reserve(
            my_sum, mask_multi != 0u ? 1u : 0u, iter & 1u, s_scan, pm.write_pos, bt, has_multi, base_out);
        if (bt != 0u) {
            auto row_for_u = [&](uint32_t u) -> uint64_t {
                return use_vec
                    ? (sb + (static_cast<uint64_t>(u >> 2u) * 1024ULL) +
                       (static_cast<uint64_t>(tid) << 2u) + static_cast<uint64_t>(u & 3u))
                    : (sb + static_cast<uint64_t>(u) * kBlockThreads + tid);
            };
            if (has_multi == 0u && static_cast<uint64_t>(bt) == st_rows) {
                if (use_vec && (base_out & 3ULL) == 0ULL && base_out + st_rows <= pm.max_out_cap &&
                    ((reinterpret_cast<uintptr_t>(pm.p_out) & 15u) == 0u) &&
                    (!pm.b_out || ((reinterpret_cast<uintptr_t>(pm.b_out) & 15u) == 0u))) {
                    const uint64_t off0 = static_cast<uint64_t>(tid) << 2u;
                    const int32_t p0 = static_cast<int32_t>(sb + off0), p1 = p0 + 1024;
                    *reinterpret_cast<int4 *>(pm.p_out + base_out + off0) = make_int4(p0, p0 + 1, p0 + 2, p0 + 3);
                    *reinterpret_cast<int4 *>(pm.p_out + base_out + 1024ULL + off0) = make_int4(p1, p1 + 1, p1 + 2, p1 + 3);
                    if (pm.b_out) {
                        *reinterpret_cast<int4 *>(pm.b_out + base_out + off0) = make_int4(r_b[0], r_b[1], r_b[2], r_b[3]);
                        *reinterpret_cast<int4 *>(pm.b_out + base_out + 1024ULL + off0) = make_int4(r_b[4], r_b[5], r_b[6], r_b[7]);
                    }
                } else {
                    #pragma unroll
                    for (uint32_t u = 0u; u < kSuper; ++u) {
                        const uint64_t prow = row_for_u(u), off = prow - sb;
                        if (off < st_rows && base_out + off < pm.max_out_cap) {
                            pm.p_out[base_out + off] = static_cast<int32_t>(prow);
                            if (pm.b_out) pm.b_out[base_out + off] = r_b[u];
                        }
                    }
                }
            } else {
                uint64_t d = base_out + mo;
                for (uint32_t u = 0u; u < kSuper; ++u) {
                    const uint64_t prow = row_for_u(u);
                    if ((mask_one >> u) & 1u) {
                        if (d < pm.max_out_cap) { pm.p_out[d] = static_cast<int32_t>(prow); if (pm.b_out) pm.b_out[d] = r_b[u]; }
                        ++d;
                    } else if ((mask_multi >> u) & 1u) {
                        const uint32_t cnt = r_c[u], csr_off = static_cast<uint32_t>(r_b[u]);
                        for (uint32_t j = 0u; j < cnt; ++j, ++d) {
                            if (d < pm.max_out_cap) {
                                pm.p_out[d] = static_cast<int32_t>(prow);
                                if (pm.b_out) pm.b_out[d] = rm.d_csr_brows[csr_off + j];
                            }
                        }
                    }
                }
            }
        }
    }
    if (smem_hit) {
        __syncthreads();
        for (uint32_t i = tid; i < hit_words; i += kBlockThreads) {
            if (s_hit[i] != 0u) atomicOr(&rm.d_dict_hit_bits[i], s_hit[i]);
        }
    }
}

template <bool kSmem, bool kDirBkt, bool kDedup, bool kBitmaskOut>
__global__ void CoreProbeKernel(CoreProbeParams pm, const SmallVarcharBuildFilter *svf_or_null,
                                VarcharDictPreprobeDesc dict_pp, uint64_t *mark_valid_bits_out,
                                uint32_t skew_abort_th = 0u) {
    if (skew_abort_th != 0u && pm.b_has_null != nullptr && pm.b_has_null[1] > skew_abort_th) return;
    extern __shared__ uint4 s_dyn_raw[];
    __shared__ JoinBlockScanSmem s_scan;
    __shared__ uint32_t s_w32[8u];
    __shared__ SmallVarcharBuildFilter s_svf;
    __shared__ uint64_t s_pruned[kBlockThreads];
    __shared__ uint32_t s_aborted;
    const uint8_t inl_mode = pm.inline_key_mode;
    JoinHashSlot16 *s_slots = kSmem ? reinterpret_cast<JoinHashSlot16 *>(s_dyn_raw) : nullptr;
    if (threadIdx.x == 0u) {
        if (svf_or_null != nullptr) s_svf = *svf_or_null;
        else s_svf = SmallVarcharBuildFilter{};
    }
    const uint32_t smem_ht_slots =
        kSmem ? (static_cast<uint32_t>(pm.cap_mask + 1ULL) +
                 ((!kDirBkt && inl_mode == 2u) ? 1u : 0u))
              : 0u;
    if constexpr (kSmem) {
        for (uint32_t i = threadIdx.x; i < smem_ht_slots; i += kBlockThreads) s_slots[i] = pm.slots[i];
    }
    __syncthreads();
    const bool svf_on = (s_svf.enabled != 0u);
    const bool single_fixed =
        (pm.nk == 1u && IsFixed64JoinKeyDType(pm.pkeys[0].dtype) && pm.ndf_mask == 0u &&
         pm.pkeys[0].is_not_distinct_from == 0u && pm.bkeys[0].is_not_distinct_from == 0u);
    const bool dual_fixed =
        (pm.nk == 2u && pm.ndf_mask == 0u &&
         IsFixed64JoinKeyDType(pm.pkeys[0].dtype) && pm.pkeys[0].dtype == pm.bkeys[0].dtype &&
         IsFixed64JoinKeyDType(pm.pkeys[1].dtype) && pm.pkeys[1].dtype == pm.bkeys[1].dtype &&
         pm.pkeys[0].is_not_distinct_from == 0u && pm.bkeys[0].is_not_distinct_from == 0u &&
         pm.pkeys[1].is_not_distinct_from == 0u && pm.bkeys[1].is_not_distinct_from == 0u);
    const bool single_varchar =
        (pm.nk == 1u && pm.pkeys[0].dtype == TENZZA_DTYPE_VARCHAR &&
         pm.bkeys[0].dtype == TENZZA_DTYPE_VARCHAR && pm.ndf_mask == 0u &&
         pm.pkeys[0].is_not_distinct_from == 0u && pm.bkeys[0].is_not_distinct_from == 0u);
    const tenzza::string::german::TenzzaGermanStr16 *b_german0 =
        single_varchar ? pm.bkeys[0].str.german_view : nullptr;
    const JoinFixedKeyView pkey0 =
        (single_fixed || dual_fixed) ? MakeJoinFixedKeyView(pm.pkeys[0]) : JoinFixedKeyView{};
    const JoinFixedKeyView bkey0 =
        (single_fixed || dual_fixed) ? MakeJoinFixedKeyView(pm.bkeys[0]) : JoinFixedKeyView{};
    const JoinFixedKeyView pkey1 =
        dual_fixed ? MakeJoinFixedKeyView(pm.pkeys[1]) : JoinFixedKeyView{};
    const JoinFixedKeyView bkey1 =
        dual_fixed ? MakeJoinFixedKeyView(pm.bkeys[1]) : JoinFixedKeyView{};
    const bool bloom_zm_signed =
        pm.bloom.enabled && pm.bloom.has_zonemap && single_fixed &&
        (pkey0.dtype == TENZZA_DTYPE_I8 || pkey0.dtype == TENZZA_DTYPE_I16 ||
         pkey0.dtype == TENZZA_DTYPE_I32 || pkey0.dtype == TENZZA_DTYPE_I64);
    const JoinHashSlot16 *ht = kSmem ? s_slots : pm.slots;
    const bool b_null = pm.b_has_null && (*pm.b_has_null != 0u);
    const uint64_t *eff_fmask = pm.probe_fmask;
    const uint64_t alim = ((pm.probe_rows + kBlockThreads - 1ULL) / kBlockThreads) * kBlockThreads;
    uint64_t my_out_cnt = 0ULL;
    uint64_t my_pruned_cnt = 0ULL;
    uint32_t cancel_iter = 0u;
    for (uint64_t bb = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; bb < alim;
         bb += static_cast<uint64_t>(gridDim.x) * kBlockThreads, ++cancel_iter) {
        if (pm.d_abort_flag != nullptr && cancel_iter > 0u && (cancel_iter & 255u) == 0u) {
            if (threadIdx.x == 0u) {
                s_aborted = tenzza::runtime::DeviceCancelFlagTripped(pm.d_abort_flag) ? 1u : 0u;
            }
            __syncthreads();
            if (s_aborted != 0u) return;
        }
        const uint64_t idx = bb + threadIdx.x;
        const bool act = (idx < pm.probe_rows);
        const uint64_t prow = act ? (pm.prow_map ? static_cast<uint64_t>(pm.prow_map[idx]) : idx) : 0ULL;
        const bool row_alive = act && (eff_fmask == nullptr || RowIsValid(eff_fmask, prow));
        uint32_t emit = 0u, head = kEmptyRowId, snext = kNoNextDup;
        int32_t first_b = -1; uint64_t ph = 0ULL, probe_k0 = 0ULL, probe_k1 = 0ULL;
        tenzza::string::german::TenzzaGermanStr16 probe_gstr{};
        bool has_probe_gstr = false;
        bool keep = false;
        bool mark_valid = false;

        if (row_alive) {
            bool nr = false, saw_rnull = false; uint32_t mcnt = 0u;
            bool skip = (pm.build_rows == 0ULL);
            bool used_dict_pp = false;
            int32_t dict_head_val = -1;
            uint32_t dict_snext_val = kNoNextDup;
            if (!skip) {
                if (single_fixed) {
                    probe_k0 = ReadCanonicalFixedKey64Fast(pkey0, prow, nr);
                    if (nr) skip = true;
                    else ph = HashSingleFixedKey(probe_k0);
                } else if (dual_fixed) {
                    bool nr1 = false;
                    probe_k0 = ReadCanonicalFixedKey64Fast(pkey0, prow, nr);
                    probe_k1 = nr ? 0ULL : ReadCanonicalFixedKey64Fast(pkey1, prow, nr1);
                    nr = nr || nr1;
                    if (nr) skip = true;
                    else ph = HashDualFixedKeys(probe_k0, probe_k1);
                } else if (single_varchar) {
                    const JoinKeyColumnDevice &pk0 = pm.pkeys[0];
                    if (dict_pp.dict_mode != 0u) {
                        uint32_t d_idx = 0u;
                        bool d_ok = false;
                        if (dict_pp.dict_mode == 1u) {
                            const uint32_t code = pk0.str.dict_codes[prow];
                            d_idx = (code < dict_pp.dict_len) ? code : 0u;
                            d_ok = true;
                        } else if (dict_pp.dict_mode == 2u) {
                            uint64_t r_id = prow;
                            if (pk0.str.flex.d_row_ids != nullptr) {
                                const int32_t m = pk0.str.flex.d_row_ids[prow];
                                if (m < 0) { nr = true; skip = true; }
                                else r_id = static_cast<uint64_t>(m);
                            }
                            if (!skip) {
                                const uint32_t code = pk0.str.flex.d_dict_codes[r_id];
                                if (code == 0xFFFFFFFFu) { nr = true; skip = true; }
                                else { d_idx = (code < dict_pp.dict_len) ? code : 0u; d_ok = true; }
                            }
                        } else if (dict_pp.dict_mode == 3u) {
                            uint32_t code = 0u;
                            if (!ResolveTransientDictCodeJoin(pk0.str, prow, code)) { nr = true; skip = true; }
                            else if (code < dict_pp.dict_len) { d_idx = code; d_ok = true; }
                        } else if (dict_pp.dict_mode == 4u) {
                            uint64_t r_id = prow;
                            if (pk0.str.flex.d_row_ids != nullptr) {
                                const int32_t m = pk0.str.flex.d_row_ids[prow];
                                if (m < 0) { nr = true; skip = true; }
                                else r_id = static_cast<uint64_t>(m);
                            }
                            if (!skip) {
                                const auto &vn = pk0.str.flex.vn;
                                uint32_t r_in_seg = 0u;
                                const uint32_t seg_idx = tenzza::storage::internal::FindVNativeSegDev(vn, r_id, r_in_seg);
                                if (seg_idx == 0xFFFFFFFFu) {
                                    nr = true; skip = true;
                                } else {
                                    const auto &seg = vn.d_segs[seg_idx];
                                    const bool is_dict_seg =
                                        tenzza::storage::IsDecodableDictSeg(
                                            seg, vn.d_fsst_syms, vn.d_fsst_slens);
                                    if (is_dict_seg) {
                                        const uint64_t *vw = (seg.valid_kind == TENZZA_VALID_BITMASK && vn.d_valid_bits)
                                                                 ? (vn.d_valid_bits + (seg.valid_off >> 3u))
                                                                 : nullptr;
                                        if (!tenzza::tl::ValidityBitIsValid(seg.valid_kind, vw, r_in_seg)) {
                                            nr = true; skip = true;
                                        } else {
                                            const uint32_t code = tenzza::tl::UnpackBitpackedU32(
                                                vn.d_packed + seg.packed_off, r_in_seg, seg.bit_width);
                                            if (code == 0u || code >= seg.num_entries) {
                                                nr = true; skip = true;
                                            } else {
                                                d_idx = dict_pp.d_ld_prefix[seg_idx] + code;
                                                d_ok = (d_idx < dict_pp.dict_len);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        if (d_ok && !skip) {
                            used_dict_pp = true;
                            dict_head_val = dict_pp.d_dict_head[d_idx];
                            if (dict_head_val < 0) {
                                skip = true;
                            } else if constexpr (!kDedup) {
                                dict_snext_val = dict_pp.d_dict_snext[d_idx];
                                ph = dict_pp.d_dict_h64[d_idx];
                            }
                        }
                    }
                    if (!used_dict_pp && !skip) {
                        const uint8_t *pp = nullptr;
                        uint32_t plen = 0u;
                        const uint64_t *psym = nullptr;
                        const uint8_t *plen_arr = nullptr;
                        bool p_fsst = false;
                        bool p_null = IsSelfValidatingJoinString(pk0.str.encoding_kind)
                                          ? false
                                          : !KeyRowIsValid(pk0, prow);
                        if (!p_null) {
                            ResolveJoinStringSpan(pk0.str, prow, pp, plen, psym, plen_arr, p_fsst, p_null);
                        }
                        if (p_null) {
                            nr = true;
                            skip = true;
                        } else if (svf_on && SmallVarcharFilterRejects(s_svf, plen, p_fsst)) {
                            skip = true;
                        } else if (!p_fsst && b_german0 != nullptr) {
                            probe_gstr = tenzza::string::german::MakeGermanStr16(pp, plen);
                            has_probe_gstr = true;
                            const uint64_t h0 = CombineHash64(
                                0x243F6A8885A308D3ULL,
                                tenzza::string::german::GermanStrHash64(probe_gstr));
                            ph = (h0 == 0ULL) ? 1ULL : h0;
                        } else {
                            ph = HashSingleVarcharSpanJoin(pp, plen, psym, plen_arr, p_fsst);
                        }
                    }
                } else {
                    ph = HashMultiKeyRowCold(pm.pkeys, pm.nk, pm.ndf_mask, prow, nr);
                    if (nr) skip = true;
                }
            }
            if (!skip && pm.bloom.enabled && !used_dict_pp) {
                bool bpass = true;
                if (single_fixed) {
                    if (pm.bloom.has_zonemap && pm.bloom.build_row_count == 0ULL) {
                        bpass = false;
                    } else if (bloom_zm_signed &&
                               (static_cast<int64_t>(probe_k0) < pm.bloom.min_i64 ||
                                static_cast<int64_t>(probe_k0) > pm.bloom.max_i64)) {
                        bpass = false;
                    } else if (pm.bloom.d_words && pm.bloom.num_blocks > 0ULL &&
                               !BloomBlockTest(pm.bloom.d_words, pm.bloom.num_blocks, ph)) {
                        bpass = false;
                    }
                } else {
                    bpass = BloomPass(pm.bloom, pm.pkeys, pm.nk, prow, ph);
                }
                if (!bpass) { skip = true; ++my_pruned_cnt; }
            }
            if (!skip) {
                if constexpr (kDedup) {
                    if (used_dict_pp) {
                        first_b = dict_head_val;
                        mcnt = 1u;
                    } else if (inl_mode != 0u) {
                        uint32_t snext_unused = kNoNextDup;
                        const uint32_t hd = LookupInlineOpenAddr(ht, pm.cap_mask, inl_mode,
                                                                 probe_k0, ph, snext_unused);
                        if (hd != kEmptyRowId) {
                            first_b = static_cast<int32_t>(hd);
                            mcnt = 1u;
                        }
                    } else {
                        for (uint64_t pos = ph & pm.cap_mask;; pos = (pos + 1ULL) & pm.cap_mask) {
                            const JoinHashSlot16 sl = ht[pos];
                            if (sl.hash64 == 0ULL) break;
                            if (sl.hash64 == ph) {
                                const uint64_t bo = static_cast<uint64_t>(sl.build_row_id);
                                const bool eq = single_fixed
                                    ? (LoadCanonicalFixedKey64Fast(bkey0, bo) == probe_k0)
                                    : (dual_fixed
                                           ? (LoadCanonicalFixedKey64Fast(bkey0, bo) == probe_k0 &&
                                              LoadCanonicalFixedKey64Fast(bkey1, bo) == probe_k1)
                                           : (has_probe_gstr
                                                  ? tenzza::string::german::GermanStrEqual(
                                                        tenzza::string::german::LoadGermanStr16(b_german0, bo),
                                                        probe_gstr)
                                                  : VerifyJoinRowPairExactCold(pm.bkeys, bo, pm.pkeys, prow,
                                                                               pm.nk, pm.ndf_mask)));
                                if (eq) {
                                    first_b = static_cast<int32_t>(bo);
                                    mcnt = 1u;
                                    break;
                                }
                            }
                        }
                    }
                } else {
                    if (used_dict_pp) {
                        head = static_cast<uint32_t>(dict_head_val);
                        snext = dict_snext_val;
                    } else if constexpr (kDirBkt) {
                        const JoinHashSlot16 sl = ht[ph & pm.cap_mask];
                        head = sl.build_row_id; snext = sl.next_dup;
                        const uint64_t cmp = (inl_mode != 0u) ? probe_k0 : ph;
                        if (head != kEmptyRowId && snext == kNoNextDup && sl.hash64 != cmp) head = kEmptyRowId;
                    } else {
                        head = LookupInlineOpenAddr(ht, pm.cap_mask, inl_mode, probe_k0, ph, snext);
                    }
                    for (uint32_t cur = head; cur != kEmptyRowId; cur = (cur == head) ? snext : pm.dup_next[cur]) {
                        uint64_t bo = 0ULL;
                        const int rv = dual_fixed
                            ? CheckCandidateDualFixed<kDirBkt>(pm, cur, ph, prow, bkey0, bkey1, probe_k0, probe_k1, bo)
                            : (has_probe_gstr
                                   ? CheckCandidateGerman<kDirBkt>(pm, cur, ph, prow, b_german0, probe_gstr, bo)
                                   : CheckCandidate<kDirBkt>(pm, cur, ph, prow, single_fixed, bkey0, probe_k0, bo));
                        if (rv == 1) {
                            if (mcnt == 0u) first_b = static_cast<int32_t>(bo);
                            ++mcnt;
                            if (pm.bmatched_bits && (pm.join_kind == TENZZA_JOIN_RIGHT || pm.join_kind == TENZZA_JOIN_FULL)) {
                                const uint64_t word_idx = bo >> 5u;
                                const uint32_t bit = 1u << (static_cast<uint32_t>(bo) & 31u);
                                if ((pm.bmatched_bits[word_idx] & bit) == 0u) {
                                    atomicOr(&pm.bmatched_bits[word_idx], bit);
                                }
                            }
                            if (pm.join_kind == TENZZA_JOIN_SEMI || pm.join_kind == TENZZA_JOIN_ANTI || pm.join_kind == TENZZA_JOIN_MARK) break;
                            if (pm.join_kind == TENZZA_JOIN_SINGLE && mcnt > 1u) { atomicOr(pm.single_err, 1u); break; }
                        } else if (rv < 0) saw_rnull = true;
                    }
                }
            }
            if (pm.join_kind == TENZZA_JOIN_MARK) {
                pm.mark_vals[prow] = (pm.build_rows > 0ULL && mcnt > 0u) ? 1u : 0u;
                mark_valid = (pm.build_rows == 0ULL || mcnt > 0u || !(nr || b_null || saw_rnull));
                if (pm.mark_vb) pm.mark_vb[prow] = mark_valid ? 1u : 0u;
            } else if constexpr (kBitmaskOut) {
                keep = (pm.join_kind == TENZZA_JOIN_SEMI) ? (mcnt > 0u) : (mcnt == 0u);
            } else {
                emit = (pm.join_kind == TENZZA_JOIN_INNER || pm.join_kind == TENZZA_JOIN_RIGHT) ? mcnt
                     : (pm.join_kind == TENZZA_JOIN_LEFT || pm.join_kind == TENZZA_JOIN_FULL)   ? (mcnt ? mcnt : 1u)
                     : (pm.join_kind == TENZZA_JOIN_SEMI)                                     ? (mcnt ? 1u : 0u)
                     : (pm.join_kind == TENZZA_JOIN_ANTI)                                     ? (mcnt ? 0u : 1u)
                                                                                            : ((mcnt <= 1u) ? 1u : 0u);
            }
        } else if (act && pm.join_kind == TENZZA_JOIN_MARK) {
            pm.mark_vals[prow] = 0u;
            mark_valid = false;
            if (pm.mark_vb) pm.mark_vb[prow] = 0u;
        }
        if constexpr (kBitmaskOut) {
            my_out_cnt += PackBlockMaskBits256(keep, bb, pm.probe_rows, s_w32, pm.bitmask_out);
        } else {
            if (pm.join_kind == TENZZA_JOIN_MARK) {
                if (mark_valid_bits_out != nullptr && pm.prow_map == nullptr) {
                    (void)PackBlockMaskBits256(mark_valid, bb, pm.probe_rows, s_w32,
                                               mark_valid_bits_out);
                }
            } else {
                uint32_t bt = 0u, flags_unused = 0u;
                uint64_t base_out = 0ULL;
                const uint32_t mo = BlockExclScan256Reserve(
                    emit, 0u, cancel_iter & 1u, s_scan, pm.write_pos, bt, flags_unused, base_out);
                if (emit == 1u && base_out + mo < pm.max_out_cap) {
                    pm.p_out[base_out + mo] = static_cast<int32_t>(prow);
                    if (pm.b_out) pm.b_out[base_out + mo] = (pm.join_kind == TENZZA_JOIN_ANTI) ? -1 : first_b;
                } else if constexpr (!kDedup) {
                    if (emit > 1u) {
                        uint64_t d = base_out + mo;
                        for (uint32_t cur = head; cur != kEmptyRowId; cur = (cur == head) ? snext : pm.dup_next[cur]) {
                            uint64_t bo = 0ULL;
                            const int rv = dual_fixed
                                ? CheckCandidateDualFixed<kDirBkt>(pm, cur, ph, prow, bkey0, bkey1, probe_k0, probe_k1, bo)
                                : (has_probe_gstr
                                       ? CheckCandidateGerman<kDirBkt>(pm, cur, ph, prow, b_german0, probe_gstr, bo)
                                       : CheckCandidate<kDirBkt>(pm, cur, ph, prow, single_fixed, bkey0, probe_k0, bo));
                            if (rv == 1) {
                                if (d < pm.max_out_cap) {
                                    pm.p_out[d] = static_cast<int32_t>(prow);
                                    if (pm.b_out) pm.b_out[d] = static_cast<int32_t>(bo);
                                }
                                ++d;
                            }
                        }
                    }
                }
            }
        }
    }
    if constexpr (kBitmaskOut) {
        const uint64_t bm = BlockReduceSum256U64(my_out_cnt, s_pruned);
        if (threadIdx.x == 0u && bm > 0ULL) atomicAdd(pm.write_pos, static_cast<U64>(bm));
    }
    if (pm.bloom.enabled && pm.bloom_pruned) {
        const uint64_t bp = BlockReduceSum256U64(my_pruned_cnt, s_pruned);
        if (threadIdx.x == 0u && bp > 0ULL) atomicAdd(pm.bloom_pruned, static_cast<U64>(bp));
    }
}

__global__ void UnmatchedBuildKernel(const uint32_t *bm, uint64_t brows, uint64_t cap,
                                     int32_t *po, int32_t *bo, U64 *wp) {
    __shared__ uint32_t s_scan[kBlockScanSmemLen];
    __shared__ uint64_t s_base;
    const uint64_t alim = ((brows + kBlockThreads - 1ULL) / kBlockThreads) * kBlockThreads;
    for (uint64_t bb = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; bb < alim;
         bb += static_cast<uint64_t>(gridDim.x) * kBlockThreads) {
        const uint64_t b = bb + threadIdx.x;
        const bool um = (b < brows) && (((bm[b >> 5u] >> (b & 31u)) & 1u) == 0u);
        uint32_t bt = 0u;
        const uint32_t mo = BlockExclScan256(um ? 1u : 0u, s_scan, bt);
        if (threadIdx.x == 0u) s_base = bt ? static_cast<uint64_t>(atomicAdd(wp, bt)) : 0ULL;
        __syncthreads();
        if (um && s_base + mo < cap) { po[s_base + mo] = -1; bo[s_base + mo] = static_cast<int32_t>(b); }
        __syncthreads();
    }
}

__global__ void AllUnmatchedSideKernel(uint64_t n, bool is_probe, const uint64_t *fmask,
                                       uint64_t max_cap, int32_t *po, int32_t *bo, U64 *wp) {
    __shared__ uint32_t s_scan[kBlockScanSmemLen];
    __shared__ uint64_t s_base;
    const uint64_t alim = ((n + kBlockThreads - 1ULL) / kBlockThreads) * kBlockThreads;
    for (uint64_t bb = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; bb < alim;
         bb += static_cast<uint64_t>(gridDim.x) * kBlockThreads) {
        const uint64_t i = bb + threadIdx.x;
        const bool alive = (i < n) && (fmask == nullptr || RowIsValid(fmask, i));
        const int32_t bi = is_probe ? -1 : static_cast<int32_t>(i);
        const int32_t pi = is_probe ? static_cast<int32_t>(i) : -1;
        if (fmask == nullptr) {
            if (alive && i < max_cap) {
                po[i] = pi;
                if (bo) bo[i] = bi;
            }
        } else {
            uint32_t bt = 0u;
            const uint32_t mo = BlockExclScan256(alive ? 1u : 0u, s_scan, bt);
            if (threadIdx.x == 0u) s_base = bt ? static_cast<uint64_t>(atomicAdd(wp, bt)) : 0ULL;
            __syncthreads();
            if (alive && s_base + mo < max_cap) {
                po[s_base + mo] = pi;
                if (bo) bo[s_base + mo] = bi;
            }
            __syncthreads();
        }
    }
}
__global__ void PopcountBitmaskKernel(const uint64_t *bits, uint64_t rows, U64 *out_cnt) {
    __shared__ uint64_t s_red[kBlockThreads];
    const uint64_t nw = BitWords(rows);
    uint64_t local = 0ULL;
    TENZZA_HJ_GSTRIDE(w, nw) {
        uint64_t word = bits[w];
        const uint64_t rem = rows - (w << 6u);
        if (rem < 64ULL) word &= ((1ULL << rem) - 1ULL);
        local += static_cast<uint64_t>(__popcll(static_cast<U64>(word)));
    }
    const uint64_t tot = BlockReduceSum256U64(local, s_red);
    if (threadIdx.x == 0u && tot > 0ULL) atomicAdd(out_cnt, static_cast<U64>(tot));
}
__global__ void FillAllValidBitsKernel(uint64_t rows, uint64_t *vb) {
    TENZZA_HJ_GSTRIDE(w, BitWords(rows)) {
        const uint64_t rem = rows - (w << 6u);
        vb[w] = (rem >= 64ULL) ? ~0ULL : ((1ULL << rem) - 1ULL);
    }
}


// ---------------------------------------------------------------------------
// 8. Multi-Way Chained Star/Snowflake Pipeline (1..8 Builds, Iterative DFS)
// ---------------------------------------------------------------------------

struct ChainedStageDev {
    const JoinKeyColumnDevice *bkeys, *pkeys;
    const uint8_t *ptbl_idx;
    const JoinHashSlot16 *slots;
    const uint32_t *dup_next;
    uint64_t cap_mask, build_rows;
    uint32_t nk, ndf_mask;
    int32_t join_kind;
    JoinBloomDev bloom;
    const InlineExprBundle *res_expr;
};
__device__ inline uint64_t HashChainedStage(const ChainedStageDev &st, const int32_t *rids, bool &nr) {
    uint64_t h = 0x243F6A8885A308D3ULL; nr = false;
    for (uint32_t k = 0u; k < st.nk; ++k) {
        const auto &kc = st.pkeys[k]; const int32_t r = rids[st.ptbl_idx[k]];
        const bool ok = (r >= 0) && KeyRowIsValid(kc, static_cast<uint64_t>(r));
        if (!ok) {
            if (!(kc.is_not_distinct_from || IsNotDistinctFromBit(st.ndf_mask, k))) { nr = true; return 0ULL; }
            h = CombineHash64(h, 0xD1B54A32D192ED03ULL ^ k);
        } else h = CombineHash64(h, HashSingleKeyValue(kc, static_cast<uint64_t>(r)));
    }
    return (h == 0ULL) ? 1ULL : h;
}
__device__ inline bool VerifyChainedStage(const ChainedStageDev &st, uint64_t brow, const int32_t *rids) {
    for (uint32_t k = 0u; k < st.nk; ++k) {
        const auto &bc = st.bkeys[k], &pc = st.pkeys[k]; const int32_t pr = rids[st.ptbl_idx[k]];
        const bool bv = KeyRowIsValid(bc, brow);
        const bool pv = (pr >= 0) && KeyRowIsValid(pc, static_cast<uint64_t>(pr));
        if (!bv || !pv) {
            if ((bc.is_not_distinct_from || pc.is_not_distinct_from || IsNotDistinctFromBit(st.ndf_mask, k)) && !bv && !pv) continue;
            return false;
        }
        if (bc.dtype == TENZZA_DTYPE_VARCHAR
                ? !StringsEqualExact(bc.str, brow, pc.str, static_cast<uint64_t>(pr))
                : !FixedKeyValuesEqual(bc, brow, pc, static_cast<uint64_t>(pr))) return false;
    }
    return true;
}

__global__ void ChainedStarProbeKernel(const ChainedStageDev *stages, uint32_t nstages,
                                       uint64_t probe_rows, const MultiTableColDev *cols,
                                       uint64_t max_cap, int32_t *po, int32_t *bo, U64 *wp,
                                       U64 *bpruned, uint32_t *serr, uint32_t *ovf,
                                       const volatile uint32_t *d_abort_flag = nullptr) {
    __shared__ uint64_t s_p[kBlockThreads];
    __shared__ uint32_t s_aborted;
    const uint64_t alim = ((probe_rows + kBlockThreads - 1ULL) / kBlockThreads) * kBlockThreads;
    uint64_t my_pruned_cnt = 0ULL;
    uint32_t cancel_iter = 0u;
    for (uint64_t bb = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; bb < alim;
         bb += static_cast<uint64_t>(gridDim.x) * kBlockThreads, ++cancel_iter) {
        if (d_abort_flag != nullptr && cancel_iter > 0u && (cancel_iter & 255u) == 0u) {
            if (threadIdx.x == 0u) {
                s_aborted = tenzza::runtime::DeviceCancelFlagTripped(d_abort_flag) ? 1u : 0u;
            }
            __syncthreads();
            if (s_aborted != 0u) return;
        }
        const uint64_t prow = bb + threadIdx.x;
        if (prow < probe_rows) {
            int32_t rids[kMaxTablesInChain];
            for (uint32_t i = 0u; i < kMaxTablesInChain; ++i) rids[i] = -1;
            rids[nstages] = static_cast<int32_t>(prow);
            uint32_t hd[kMaxChainStages], sn[kMaxChainStages], cu[kMaxChainStages], mc[kMaxChainStages];
            uint8_t ent[kMaxChainStages]{};
            auto emit_leaf = [&]() {
                const uint64_t d = static_cast<uint64_t>(atomicAdd(wp, 1ULL));
                if (d < max_cap) { po[d] = static_cast<int32_t>(prow); bo[d] = rids[nstages - 1u]; }
            };
            int32_t s = 0;
            while (s >= 0) {
                const auto &st = stages[s];
                if (!ent[s]) {
                    ent[s] = 1u; mc[s] = 0u; hd[s] = kEmptyRowId; sn[s] = kNoNextDup;
                    bool nr = false;
                    const uint64_t h = HashChainedStage(st, rids, nr);
                    if (!nr && st.build_rows > 0ULL) {
                        const int32_t pr0 = rids[st.ptbl_idx[0]];
                        if (st.bloom.enabled && pr0 >= 0 && !BloomPass(st.bloom, st.pkeys, st.nk, static_cast<uint64_t>(pr0), h)) ++my_pruned_cnt;
                        else hd[s] = LookupOpenAddr(st.slots, st.cap_mask, h, sn[s]);
                    }
                    cu[s] = hd[s];
                }
                bool desc = false, anti_kill = false;
                while (cu[s] != kEmptyRowId) {
                    const uint32_t b = cu[s];
                    cu[s] = (b == hd[s]) ? sn[s] : st.dup_next[b];
                    if (!VerifyChainedStage(st, b, rids)) continue;
                    rids[s] = static_cast<int32_t>(b);
                    if (st.res_expr && EvalResidual3Valued(st.res_expr, cols, rids, ovf) != 1) continue;
                    ++mc[s];
                    if (st.join_kind == TENZZA_JOIN_ANTI) { anti_kill = true; break; }
                    if (st.join_kind == TENZZA_JOIN_SINGLE && mc[s] > 1u) { atomicOr(serr, 1u); s = -1; desc = true; break; }
                    if (st.join_kind == TENZZA_JOIN_SEMI) cu[s] = kEmptyRowId;
                    if (static_cast<uint32_t>(s + 1) < nstages) { ++s; ent[s] = 0u; desc = true; break; }
                    emit_leaf();
                }
                if (s < 0) break;
                if (desc) continue;
                if (!anti_kill && mc[s] == 0u &&
                    (st.join_kind == TENZZA_JOIN_LEFT || st.join_kind == TENZZA_JOIN_ANTI || st.join_kind == TENZZA_JOIN_SINGLE)) {
                    mc[s] = 1u; rids[s] = -1;
                    if (static_cast<uint32_t>(s + 1) < nstages) { ++s; ent[s] = 0u; continue; }
                    emit_leaf();
                }
                rids[s] = -1; ent[s] = 0u; --s;
            }
        }
    }
    if (bpruned) {
        const uint64_t bp = BlockReduceSum256U64(my_pruned_cnt, s_p);
        if (threadIdx.x == 0u && bp > 0ULL) atomicAdd(bpruned, static_cast<U64>(bp));
    }
}

int32_t FinishCorePostProbe(const TenzzaJoinPlanDesc *plan, uint64_t brows, uint64_t prows, uint64_t max_cap,
                            bool track_b, bool need_mvb, const uint32_t *d_bm, const uint8_t *d_mvb,
                            uint32_t *d_u32, U64 *d_u64, TenzzaJoinResultDesc *res, hipStream_t st) {
    if (track_b) {
        UnmatchedBuildKernel<<<GridFor(brows), kBlockThreads, 0, st>>>(
            d_bm, brows, max_cap, res->d_probe_row_ids_out, res->d_build_row_ids_out, d_u64);
    }
    if (need_mvb) LaunchPackValidNotEqU8Async(d_mvb, prows, res->d_mark_valid_bits_out, st);
    uint32_t hf[4]{}; U64 hc[2]{};
    TENZZA_HJ_CHK(HipFail(hipGetLastError()) || HipFail(hipMemcpyAsync(hf, d_u32, sizeof(hf), hipMemcpyDeviceToHost, st)) ||
                HipFail(hipMemcpyAsync(hc, d_u64, sizeof(hc), hipMemcpyDeviceToHost, st)) || HipFail(hipStreamSynchronize(st)),
                TENZZA_JOIN_ERR_KERNEL_LAUNCH);
    if (tenzza::runtime::IsActiveThreadCancelled()) return TENZZA_ERR_CANCELLED;
    const bool bitmask_out = (plan->plan_flags & TENZZA_JOIN_PLAN_FLAG_BITMASK_OUT) != 0u;
    res->max_chain_len_observed = hf[1];
    res->bloom_pruned_rows = static_cast<uint64_t>(hc[1]);
    res->out_match_count = (plan->join_kind == TENZZA_JOIN_MARK) ? prows : static_cast<uint64_t>(hc[0]);
    TENZZA_HJ_CHK(hf[3] != 0u, TENZZA_JOIN_ERR_EXPR_OVERFLOW);
    TENZZA_HJ_CHK(hf[2] != 0u, TENZZA_JOIN_SINGLE_MULTI_MATCH);
    TENZZA_HJ_CHK(!bitmask_out && plan->join_kind != TENZZA_JOIN_MARK && res->out_match_count > max_cap,
                TENZZA_JOIN_ERR_BUFFER_TOO_SMALL);
    return TENZZA_JOIN_OK;
}

inline const uint64_t *ResolveProbeFilterMask(const TenzzaJoinPlanDesc *plan,
                                              const TenzzaJoinResultDesc *res) {
    if ((plan->plan_flags & TENZZA_JOIN_PLAN_FLAG_PROBE_FILTER_MASK) == 0u) return nullptr;
    return (plan->join_kind == TENZZA_JOIN_MARK)
               ? reinterpret_cast<const uint64_t *>(res->d_probe_row_ids_out)
               : res->d_mark_valid_bits_out;
}

int32_t RunEmptyCoreJoin(int32_t variant, const TenzzaJoinPlanDesc *plan, uint64_t brows, uint64_t prows,
                         uint64_t max_cap, TenzzaJoinResultDesc *res, int32_t dev) {
    res->executed_variant = variant;
    const int32_t jk = plan->join_kind;
    const bool bitmask_out = (plan->plan_flags & TENZZA_JOIN_PLAN_FLAG_BITMASK_OUT) != 0u;
    const uint64_t *probe_fmask = ResolveProbeFilterMask(plan, res);
    uint64_t *out_bitmask = bitmask_out ? res->d_mark_valid_bits_out : nullptr;
    const size_t need = kScratchAlign * 4u;
    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneFor(need), need, dev);
    TENZZA_HJ_CHK(!sc || !sc.Ensure(need, kScratchAlign, dev), TENZZA_JOIN_ERR_DEVICE_ALLOC);
    hipStream_t st = sc.stream(); StreamSyncGuard guard(st);
    TENZZA_HJ_CHK(!fence.Wait(st), TENZZA_JOIN_ERR_KERNEL_LAUNCH);
    guard.dirty = true;
    BumpAlloc ba(sc.d_base(), sc.d_cap());
    auto *d_cnt = ba.Alloc<U64>(1u);
    TENZZA_HJ_CHK(!d_cnt, TENZZA_JOIN_ERR_DEVICE_ALLOC);
    TENZZA_HJ_CHK(!ZeroAsync(d_cnt, 1u, st), TENZZA_JOIN_ERR_KERNEL_LAUNCH);

    bool read_d_cnt = false;
    auto emit_side = [&](uint64_t cnt, bool is_probe) -> int32_t {
        const uint64_t *fm = is_probe ? probe_fmask : nullptr;
        const bool need_b = (jk != TENZZA_JOIN_SEMI && jk != TENZZA_JOIN_ANTI);
        if (fm == nullptr) {
            res->out_match_count = cnt;
            TENZZA_HJ_CHK(cnt > max_cap, TENZZA_JOIN_ERR_BUFFER_TOO_SMALL);
            TENZZA_HJ_CHK(!res->d_probe_row_ids_out || (need_b && !res->d_build_row_ids_out), TENZZA_JOIN_ERR_INVALID_ARG);
        } else {
            TENZZA_HJ_CHK(max_cap > 0ULL && (!res->d_probe_row_ids_out || (need_b && !res->d_build_row_ids_out)),
                        TENZZA_JOIN_ERR_INVALID_ARG);
            read_d_cnt = true;
        }
        AllUnmatchedSideKernel<<<GridFor(cnt), kBlockThreads, 0, st>>>(
            cnt, is_probe, fm, max_cap, res->d_probe_row_ids_out, res->d_build_row_ids_out, d_cnt);
        return TENZZA_JOIN_OK;
    };
    if (brows == 0ULL && prows > 0ULL) {
        if (jk == TENZZA_JOIN_MARK) {
            TENZZA_HJ_CHK(!res->d_mark_values_out, TENZZA_JOIN_ERR_INVALID_ARG);
            TENZZA_HJ_CHK(!ZeroAsync(res->d_mark_values_out, prows, st), TENZZA_JOIN_ERR_KERNEL_LAUNCH);
            if (res->d_mark_valid_bits_out) FillAllValidBitsKernel<<<GridFor(BitWords(prows)), kBlockThreads, 0, st>>>(prows, res->d_mark_valid_bits_out);
            res->out_match_count = prows;
        } else if (bitmask_out) {
            if (jk == TENZZA_JOIN_SEMI) {
                TENZZA_HJ_CHK(!ZeroAsync(out_bitmask, BitWords(prows), st), TENZZA_JOIN_ERR_KERNEL_LAUNCH);
                res->out_match_count = 0ULL;
            } else if (probe_fmask != nullptr) {
                PopcountBitmaskKernel<<<GridFor(BitWords(prows)), kBlockThreads, 0, st>>>(out_bitmask, prows, d_cnt);
                read_d_cnt = true;
            } else {
                FillAllValidBitsKernel<<<GridFor(BitWords(prows)), kBlockThreads, 0, st>>>(prows, out_bitmask);
                res->out_match_count = prows;
            }
        } else if (jk == TENZZA_JOIN_LEFT || jk == TENZZA_JOIN_FULL || jk == TENZZA_JOIN_ANTI || jk == TENZZA_JOIN_SINGLE) {
            const int32_t rc = emit_side(prows, true); if (rc != TENZZA_JOIN_OK) return rc;
        }
    } else if (prows == 0ULL && brows > 0ULL && (jk == TENZZA_JOIN_RIGHT || jk == TENZZA_JOIN_FULL)) {
        const int32_t rc = emit_side(brows, false); if (rc != TENZZA_JOIN_OK) return rc;
    }
    U64 hcnt = 0ULL;
    TENZZA_HJ_CHK(HipFail(hipGetLastError()) ||
                (read_d_cnt && HipFail(hipMemcpyAsync(&hcnt, d_cnt, sizeof(U64), hipMemcpyDeviceToHost, st))) ||
                HipFail(hipStreamSynchronize(st)), TENZZA_JOIN_ERR_KERNEL_LAUNCH);
    if (read_d_cnt) res->out_match_count = static_cast<uint64_t>(hcnt);
    TENZZA_HJ_CHK(!bitmask_out && jk != TENZZA_JOIN_MARK && res->out_match_count > max_cap,
                TENZZA_JOIN_ERR_BUFFER_TOO_SMALL);
    guard.dirty = false;
    return TENZZA_JOIN_OK;
}

int32_t ExecuteCoreJ1J2J3(int32_t variant, const TenzzaJoinPlanDesc *plan, uint64_t brows, uint64_t prows,
                          uint64_t max_cap, const std::vector<JoinKeyColumnDevice> &hb,
                          const std::vector<JoinKeyColumnDevice> &hp, const std::vector<uint8_t> &tail_ops,
                          const InlineExprBundle *hres,
                          const std::vector<MultiTableColDev> &hcols,
                          TenzzaJoinResultDesc *res, int32_t dev) {
    res->executed_variant = variant;
    if (tenzza::runtime::IsActiveThreadCancelled()) return TENZZA_ERR_CANCELLED;
    TENZZA_HJ_CHK(tail_ops.size() >= plan->num_keys, TENZZA_JOIN_ERR_INVALID_ARG);
    const uint32_t tail_count = static_cast<uint32_t>(tail_ops.size());
    const bool is_j3 = (variant == TENZZA_JOIN_VARIANT_J3_RADIX_PARTITIONED);
    const bool use_smem = (variant == TENZZA_JOIN_VARIANT_J1_SMEM_BROADCAST);
    const bool dir_bkt = use_smem && (brows > kJ1OpenAddrMaxRows);
    const bool can_dedup_kind =
        (plan->join_kind == TENZZA_JOIN_SEMI || plan->join_kind == TENZZA_JOIN_ANTI ||
         plan->join_kind == TENZZA_JOIN_MARK);
    const bool dedup_build = can_dedup_kind && !hres && tail_count == 0u && !dir_bkt;
    const bool bitmask_out = (plan->plan_flags & TENZZA_JOIN_PLAN_FLAG_BITMASK_OUT) != 0u;
    const bool has_probe_fmask = (plan->plan_flags & TENZZA_JOIN_PLAN_FLAG_PROBE_FILTER_MASK) != 0u;
    const uint64_t *probe_fmask = ResolveProbeFilterMask(plan, res);
    uint64_t *out_bitmask = bitmask_out ? res->d_mark_valid_bits_out : nullptr;
    const bool track_b = (plan->join_kind == TENZZA_JOIN_RIGHT || plan->join_kind == TENZZA_JOIN_FULL);
    const size_t bbw = track_b ? static_cast<size_t>((brows + 31ULL) >> 5u) : 0u;
    // Non-J3 packs mark_valid_bits directly inside CoreProbeKernel (0 d_mvb alloc/pack pass).
    const bool need_mvb = is_j3 && (plan->join_kind == TENZZA_JOIN_MARK && res->d_mark_valid_bits_out != nullptr);
    const uint32_t equi_nk = plan->num_keys - tail_count;
    const bool single_varchar_host =
        (equi_nk == 1u && hb[0].dtype == TENZZA_DTYPE_VARCHAR && hp[0].dtype == TENZZA_DTYPE_VARCHAR &&
         (tail_count ? 0u : plan->is_not_distinct_from_mask) == 0u &&
         hb[0].is_not_distinct_from == 0u && hp[0].is_not_distinct_from == 0u);
    const bool want_svf = !is_j3 && single_varchar_host && brows <= 256ULL;
    uint8_t b_dict_mode = 0u;
    uint32_t b_dict_len = 0u;
    if (!is_j3 && single_varchar_host && brows >= 256ULL) {
        const auto &bs = hb[0].str;
        if (bs.encoding_kind == 1u && bs.dict_cardinality > 0u && bs.dict_cardinality <= 2097152u) {
            b_dict_mode = 1u; b_dict_len = bs.dict_cardinality + 1u;
        } else if (bs.encoding_kind == 4u && bs.flex.kind == 2 &&
                   bs.flex.dict_num_unique > 0u && bs.flex.dict_num_unique <= 2097152u) {
            b_dict_mode = 2u; b_dict_len = bs.flex.dict_num_unique + 1u;
        } else if (bs.encoding_kind == 5u && bs.dict_cardinality > 0u && bs.dict_cardinality <= 2097152u) {
            b_dict_mode = 3u; b_dict_len = bs.dict_cardinality;
        }
        if (b_dict_mode != 0u && static_cast<uint64_t>(b_dict_len) * 2ULL >= brows) {
            b_dict_mode = 0u; b_dict_len = 0u;
        }
    }
    uint8_t dict_pp_mode = 0u;
    uint32_t dict_pp_len = 0u;
    if (!is_j3 && single_varchar_host && brows <= 16777216ULL && tail_count == 0u && prows >= 256ULL) {
        const auto &ps = hp[0].str;
        if (ps.encoding_kind == 1u && ps.dict_cardinality > 0u && ps.dict_cardinality <= 2097152u) {
            dict_pp_mode = 1u; dict_pp_len = ps.dict_cardinality + 1u;
        } else if (ps.encoding_kind == 4u && ps.flex.kind == 2 &&
                   ps.flex.dict_num_unique > 0u && ps.flex.dict_num_unique <= 2097152u) {
            dict_pp_mode = 2u; dict_pp_len = ps.flex.dict_num_unique + 1u;
        } else if (ps.encoding_kind == 5u && ps.dict_cardinality > 0u && ps.dict_cardinality <= 2097152u) {
            dict_pp_mode = 3u; dict_pp_len = ps.dict_cardinality;
        } else if (ps.encoding_kind == 4u && ps.flex.kind == 1 && ps.flex.vn.num_segs > 0u &&
                   ps.flex.vn.num_segs <= 8192u && prows >= 4096ULL) {
            dict_pp_mode = 4u;
        }
        if (dict_pp_mode >= 1u && dict_pp_mode <= 3u &&
            dict_pp_len > 65536u && static_cast<uint64_t>(dict_pp_len) * 2ULL >= prows) {
            dict_pp_mode = 0u; dict_pp_len = 0u;
        }
    }
    const auto &german_prof = tenzza::runtime::hw::GetGpuDeviceProfile(dev);
    bool anti_equi_no_ndf = (equi_nk >= 1u && (tail_count ? 0u : plan->is_not_distinct_from_mask) == 0u);
    for (uint32_t k = 0u; anti_equi_no_ndf && k < equi_nk; ++k) {
        if (hb[k].is_not_distinct_from != 0u || hp[k].is_not_distinct_from != 0u) {
            anti_equi_no_ndf = false;
        }
    }
    const uint64_t anti_max_blks = std::max<uint64_t>(1ULL, german_prof.SipBloomMaxBytes() / 64ULL);
    const uint64_t anti_want_blks = std::max<uint64_t>(1ULL, (brows * 10ULL + 511ULL) / 512ULL);
    const uint64_t anti_bl_blocks = std::min<uint64_t>(anti_want_blks, anti_max_blks);
    const bool want_inline_anti_bloom_shape =
        (plan->join_kind == TENZZA_JOIN_ANTI) && (plan->bloom_pushdown_or_null == nullptr) &&
        (plan->variant_hint == TENZZA_JOIN_VARIANT_AUTO) && !use_smem && anti_equi_no_ndf &&
        (brows > 4096ULL) && (prows >= 32768ULL) && (brows * 10ULL <= prows * 7ULL) &&
        (brows <= anti_bl_blocks * 48ULL);
    const bool need_vram_query =
        is_j3 ||
        (single_varchar_host && (dict_pp_mode != 0u || (hb[0].str.encoding_kind == 0u && brows > 0ULL))) ||
        want_inline_anti_bloom_shape;
    uint64_t arb_rem = UINT64_MAX;
    const uint64_t eff_free =
        need_vram_query ? tenzza::runtime::QueryEffectiveFreeVramBytes(dev, &arb_rem) : 0ULL;
    const bool tight_arb = need_vram_query && ((arb_rem < (4ULL << 30)) || (eff_free < (4ULL << 30)));
    const uint64_t german_b_bytes =
        brows * static_cast<uint64_t>(sizeof(tenzza::string::german::TenzzaGermanStr16));
    const uint64_t german_vram_cap =
        (eff_free == 0ULL)
            ? 0ULL
            : std::min<uint64_t>(eff_free / 8ULL, tight_arb ? (32ULL << 20) : (256ULL << 20));
    const bool want_build_german =
        single_varchar_host && (dict_pp_mode == 0u) && (hb[0].str.encoding_kind == 0u) &&
        (brows > 0ULL) && (german_b_bytes <= german_vram_cap) &&
        (plan->vram_budget_bytes == 0ULL || german_b_bytes * 4ULL <= plan->vram_budget_bytes);
    // Ephemeral L2-resident Bloom fast-accept pass for ANTI joins lacking a caller Bloom:
    // probe rows missing the Bloom are guaranteed unmatched and survive without touching the HT!
    const bool use_inline_anti_bloom =
        want_inline_anti_bloom_shape &&
        (eff_free > 0ULL && anti_bl_blocks * 64ULL * 4ULL <= eff_free) &&
        (plan->vram_budget_bytes == 0ULL || anti_bl_blocks * 64ULL * 4ULL <= plan->vram_budget_bytes);
    uint32_t pbits = is_j3 ? ChooseJ3PartBits(plan, brows, dedup_build, dev) : 0u;
    if (is_j3 && tight_arb && plan->partition_bits == 0u) {
        const uint32_t max_j3_bits =
            (german_prof.max_shared_mem_per_block >= 16384u) ? kMaxJ3PartBits : 8u;
        const uint64_t tight_part_cap = std::max<uint64_t>(2ULL << 20, eff_free / 128ULL);
        while (pbits < max_j3_bits) {
            const uint64_t p_rows = (brows + (1ULL << pbits) - 1ULL) >> pbits;
            const uint64_t p_ht = J3PartSlotsFor(p_rows) * sizeof(J3ChainSlot8) +
                                  (dedup_build ? 0ULL : p_rows * sizeof(uint32_t));
            if (p_ht <= tight_part_cap) break;
            ++pbits;
        }
    }
    const uint32_t nparts = is_j3 ? (1u << pbits) : 0u;
    const uint32_t b_hist_blks = is_j3 ? ChooseJ3HistBlocks(brows, dev) : 0u;
    const uint32_t p_hist_blks = is_j3 ? ChooseJ3HistBlocks(prows, dev) : 0u;
    const size_t b_hist_n = is_j3 ? (static_cast<size_t>(nparts) * b_hist_blks + 1u) : 0u;
    const size_t p_hist_n = is_j3 ? (static_cast<size_t>(nparts) * p_hist_blks + 1u) : 0u;
    const size_t max_hist_n = std::max(b_hist_n, p_hist_n);
    const bool j3_need_inactive =
        is_j3 && (J3ProbeCanHaveInactive(plan, hp, equi_nk, tail_count) || use_inline_anti_bloom);
    const bool j3_cache_hashes =
        is_j3 && !tight_arb &&
        J3ShouldCacheHashes(plan, hb, hp, equi_nk, brows, prows) &&
        (eff_free > 0ULL && std::max(brows, prows) * sizeof(uint64_t) * 4ULL <= eff_free);
    uint8_t j3_key_mode = is_j3 ? ChooseJ3InlineKeyMode(plan, hb, hp, equi_nk, tail_count) : 0u;
    if (j3_key_mode == 2u) {
        const uint64_t extra_k64 = (brows + prows) * sizeof(uint64_t);
        const bool build_k64_exceeds_l2 = (brows * sizeof(uint64_t) > german_prof.l2_cache_bytes);
        if (!build_k64_exceeds_l2 || tight_arb || eff_free == 0ULL || extra_k64 * 4ULL > eff_free ||
            (plan->vram_budget_bytes > 0ULL && extra_k64 * 3ULL > plan->vram_budget_bytes)) {
            j3_key_mode = 0u;
        }
    }
    const bool j3_bloom_mask =
        is_j3 && !j3_need_inactive && !j3_cache_hashes &&
        (use_inline_anti_bloom || MakeBloomDev(plan->bloom_pushdown_or_null).enabled);
    const uint8_t inline_key_mode_cand =
        (!is_j3 && equi_nk == 1u && (tail_count ? 0u : plan->is_not_distinct_from_mask) == 0u &&
         hb[0].is_not_distinct_from == 0u && hp[0].is_not_distinct_from == 0u &&
         IsFixed64JoinKeyDType(hb[0].dtype) && hb[0].dtype == hp[0].dtype)
            ? SelectInlineKeyMode(hb[0].dtype)
            : 0u;
    const uint64_t ht_cap = is_j3 ? 0ULL : (dir_bkt ? static_cast<uint64_t>(kJ1SmemSlots) : NextPow2(brows * 2ULL));
    const uint64_t ht_alloc_slots =
        (!is_j3 && !dir_bkt && inline_key_mode_cand == 2u) ? (ht_cap + 1ULL) : ht_cap;
    size_t scan_tb = 0u;
    if (is_j3) {
        size_t scan_tb_b = 0u, scan_tb_p = 0u;
        TENZZA_HJ_CHK(HipFail(tenzza::runtime::prim::ExclusiveSum(nullptr, scan_tb_b, static_cast<const uint32_t *>(nullptr),
                                                        static_cast<uint32_t *>(nullptr), b_hist_n, nullptr)) ||
                    HipFail(tenzza::runtime::prim::ExclusiveSum(nullptr, scan_tb_p, static_cast<const uint32_t *>(nullptr),
                                                        static_cast<uint32_t *>(nullptr), p_hist_n, nullptr)),
                    TENZZA_JOIN_ERR_KERNEL_LAUNCH);
        scan_tb = std::max<size_t>(256u, std::max(scan_tb_b, scan_tb_p));
    }
    size_t need = kScratchAlign * 18u;
    TENZZA_HJ_CHK(!AddCoreKeyRegions(need, plan->num_keys) ||
                (tail_count && !AddAligned(need, tail_count, sizeof(uint8_t))) ||
                (track_b && !AddAligned(need, bbw, sizeof(uint32_t))) ||
                (hres && !AddAligned(need, 1u, sizeof(InlineExprBundle))) ||
                !AddAligned(need, hcols.size(), sizeof(MultiTableColDev)) ||
                (need_mvb && !AddAligned(need, prows, 1u)) ||
                (want_svf && !AddAligned(need, 1u, sizeof(SmallVarcharBuildFilter))) ||
                (want_build_german && !AddAligned(need, brows, sizeof(tenzza::string::german::TenzzaGermanStr16))) ||
                (use_inline_anti_bloom && !AddAligned(need, static_cast<size_t>(anti_bl_blocks * kBloomBlockWords), sizeof(uint32_t))),
                TENZZA_JOIN_ERR_DEVICE_ALLOC);
    if (!is_j3) {
        TENZZA_HJ_CHK(!AddAligned(need, ht_alloc_slots, sizeof(JoinHashSlot16)) ||
                    (!dedup_build && !AddAligned(need, brows, sizeof(uint32_t))) ||
                    (dir_bkt && !AddAligned(need, brows, sizeof(uint64_t))),
                    TENZZA_JOIN_ERR_DEVICE_ALLOC);
    } else {
        const auto &prof = tenzza::runtime::hw::GetGpuDeviceProfile(dev);
        const uint64_t avg_part_slots = J3PartSlotsFor((brows + nparts - 1ULL) / nparts) + 1ULL;
        const size_t wave_hint = static_cast<size_t>(std::min<uint64_t>(
            std::max<uint64_t>(avg_part_slots * sizeof(J3ChainSlot8) * 4ULL, prof.L2PartitionTargetBytes()),
            static_cast<uint64_t>(brows) * 16ULL + (16ULL << 20)));
        size_t phase1_tmp = 0u;
        TENZZA_HJ_CHK(!AddAligned(phase1_tmp, max_hist_n, sizeof(uint32_t)) ||
                    !AddAligned(phase1_tmp, max_hist_n, sizeof(uint32_t)) ||
                    !AddAligned(phase1_tmp, nparts + 1u, sizeof(uint32_t)) ||
                    !AddAligned(phase1_tmp, nparts + 1u, sizeof(uint32_t)) ||
                    !AddAligned(phase1_tmp, scan_tb, 1u) ||
                    (j3_bloom_mask && !AddAligned(phase1_tmp, static_cast<size_t>(BitWords(prows)), sizeof(uint64_t))) ||
                    (j3_cache_hashes &&
                     !AddAligned(phase1_tmp, static_cast<size_t>(std::max(brows, prows)), sizeof(uint64_t))),
                    TENZZA_JOIN_ERR_DEVICE_ALLOC);
        TENZZA_HJ_CHK(!AddAligned(need, brows, sizeof(J3PartEntry)) ||
                    !AddAligned(need, prows, sizeof(J3PartEntry)) ||
                    (j3_key_mode == 2u && !AddAligned(need, brows, sizeof(uint64_t))) ||
                    (j3_key_mode == 2u && !AddAligned(need, prows, sizeof(uint64_t))) ||
                    (j3_need_inactive && !AddAligned(need, prows, 1u)) ||
                    !AddAligned(need, nparts, sizeof(J3WavePartDesc)) ||
                    (j3_need_inactive && !AddAligned(need, 4u, sizeof(uint32_t))) ||
                    !AddAligned(need, std::max(phase1_tmp, wave_hint), 1u),
                    TENZZA_JOIN_ERR_DEVICE_ALLOC);
    }

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneFor(need), need, dev);
    TENZZA_HJ_CHK(!sc || !sc.Ensure(need, kScratchAlign, dev), TENZZA_JOIN_ERR_DEVICE_ALLOC);
    OwnedTempPool fb(dev); // Outlive the consuming stream guard even on error.
    hipStream_t st = sc.stream(); StreamSyncGuard guard(st);
    TENZZA_HJ_CHK(!fence.Wait(st), TENZZA_JOIN_ERR_KERNEL_LAUNCH);
    guard.dirty = true;

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    auto *d_bk = ba.Alloc<JoinKeyColumnDevice>(plan->num_keys), *d_pk = ba.Alloc<JoinKeyColumnDevice>(plan->num_keys);
    auto *d_tail_ops = tail_count ? ba.Alloc<uint8_t>(tail_count) : nullptr;
    TENZZA_HJ_CHK(tail_count && !d_tail_ops, TENZZA_JOIN_ERR_DEVICE_ALLOC);
    auto *d_bm = track_b ? ba.Alloc<uint32_t>(bbw) : nullptr;
    auto *d_re = hres ? ba.Alloc<InlineExprBundle>(1u) : nullptr;
    auto *d_cols = hcols.empty() ? nullptr : ba.Alloc<MultiTableColDev>(hcols.size());
    auto *d_mvb = need_mvb ? ba.Alloc<uint8_t>(prows) : nullptr;
    auto *d_svf = want_svf ? ba.Alloc<SmallVarcharBuildFilter>(1u) : nullptr;
    auto *d_build_german =
        want_build_german ? ba.Alloc<tenzza::string::german::TenzzaGermanStr16>(brows) : nullptr;
    auto *d_anti_bloom =
        use_inline_anti_bloom
            ? ba.Alloc<uint32_t>(static_cast<size_t>(anti_bl_blocks * kBloomBlockWords))
            : nullptr;
    auto *d_u32 = ba.Alloc<uint32_t>(4u); auto *d_u64 = ba.Alloc<U64>(2u);
    TENZZA_HJ_CHK(!d_bk || !d_pk || !d_u32 || !d_u64 || (track_b && !d_bm) || (hres && !d_re) ||
                (!hcols.empty() && !d_cols) || (need_mvb && !d_mvb) || (want_svf && !d_svf) ||
                (want_build_german && !d_build_german) || (use_inline_anti_bloom && !d_anti_bloom),
                TENZZA_JOIN_ERR_DEVICE_ALLOC);
    std::vector<JoinKeyColumnDevice> hb_eff = hb;
    if (d_build_german != nullptr) {
        TENZZA_HJ_CHK(HipFail(tenzza::string::german::BuildGermanStringViewFromFlat(
                          hb[0].str.char_arr, hb[0].str.offsets, hb[0].str.lengths,
                          hb[0].valid_bits, hb[0].has_nulls, brows, d_build_german, st)),
                      TENZZA_JOIN_ERR_KERNEL_LAUNCH);
        hb_eff[0].str.german_view = d_build_german;
    }
    TENZZA_HJ_CHK(!H2DAsync(d_bk, hb_eff.data(), plan->num_keys, st) || !H2DAsync(d_pk, hp.data(), plan->num_keys, st) ||
                !H2DAsync(d_tail_ops, tail_ops.data(), tail_count, st) ||
                (hres && !H2DAsync(d_re, hres, 1u, st)) || !H2DAsync(d_cols, hcols.data(), hcols.size(), st) ||
                !ZeroAsync(d_u32, 4u, st) || !ZeroAsync(d_u64, 2u, st) || (track_b && !ZeroAsync(d_bm, bbw, st)) ||
                (need_mvb && has_probe_fmask && !ZeroAsync(d_mvb, prows, st)),
                TENZZA_JOIN_ERR_KERNEL_LAUNCH);

    CoreProbeParams pm{d_bk, d_pk, plan->num_keys - tail_count, tail_count ? 0u : plan->is_not_distinct_from_mask, plan->join_kind,
                       brows, prows, 0ULL, max_cap, nullptr, nullptr, nullptr, d_bm, d_u32,
                       MakeBloomDev(plan->bloom_pushdown_or_null), d_re, d_cols, nullptr, nullptr,
                       res->d_probe_row_ids_out, res->d_build_row_ids_out, res->d_mark_values_out,
                       d_mvb, d_u64, d_u64 + 1u, d_u32 + 2u, d_u32 + 3u, d_tail_ops, tail_count,
                       probe_fmask, out_bitmask, tenzza::runtime::GetActiveThreadCancelFlag(),
                       0u, {}};
    if (d_anti_bloom != nullptr) {
        TENZZA_HJ_CHK(!ZeroAsync(d_anti_bloom, static_cast<size_t>(anti_bl_blocks * kBloomBlockWords), st),
                      TENZZA_JOIN_ERR_KERNEL_LAUNCH);
        BuildInlineAntiBloomKernel<<<GridFor(brows), kBlockThreads, 0, st>>>(
            d_bk, pm.nk, brows, d_anti_bloom, anti_bl_blocks);
        TENZZA_HJ_CHK(HipFail(hipGetLastError()), TENZZA_JOIN_ERR_KERNEL_LAUNCH);
        pm.bloom.d_words = d_anti_bloom;
        pm.bloom.num_blocks = anti_bl_blocks;
        pm.bloom.build_row_count = brows;
        pm.bloom.has_zonemap = 0u;
        pm.bloom.enabled = 1u;
    }
    if (!is_j3) {
        const uint8_t eff_inline_mode = inline_key_mode_cand;
        auto *d_sl = ba.Alloc<JoinHashSlot16>(ht_alloc_slots);
        auto *d_dn = dedup_build ? nullptr : ba.Alloc<uint32_t>(brows);
        auto *d_dh = dir_bkt ? ba.Alloc<uint64_t>(brows) : nullptr;
        TENZZA_HJ_CHK(!d_sl || (!dedup_build && !d_dn) || (dir_bkt && !d_dh), TENZZA_JOIN_ERR_DEVICE_ALLOC);
        const uint64_t bdict_bytes = static_cast<uint64_t>(b_dict_len) * sizeof(uint64_t);
        const bool bdict_budget_ok =
            (b_dict_mode != 0u && b_dict_len > 0u && eff_free > 0ULL &&
             bdict_bytes * 4ULL <= eff_free &&
             (plan->vram_budget_bytes == 0ULL || bdict_bytes * 4ULL <= plan->vram_budget_bytes));
        uint64_t *d_bdict_h64 = bdict_budget_ok ? fb.Alloc<uint64_t>(b_dict_len) : nullptr;
        const int32_t brc = (eff_inline_mode != 0u)
            ? LaunchBuildHashTableInlineKeyAsync(
                  MakeJoinFixedKeyView(hb[0]), brows, ht_cap, dedup_build, dir_bkt,
                  eff_inline_mode, d_sl, d_dn, d_dh, d_u32, d_u32 + 1u, st)
            : ((d_bdict_h64 != nullptr)
                   ? LaunchBuildHashTableDictVarcharAsync(
                         d_bk, b_dict_mode, b_dict_len, brows, ht_cap, dedup_build, dir_bkt,
                         d_bdict_h64, d_sl, d_dn, d_dh, d_u32, d_u32 + 1u, st)
                   : LaunchBuildHashTableAsync(
                         d_bk, pm.nk, pm.ndf_mask, brows, ht_cap, dedup_build, dir_bkt,
                         d_sl, d_dn, d_dh, d_u32, d_u32 + 1u, st));
        if (brc != TENZZA_JOIN_OK) return brc;
        pm.slots = d_sl; pm.cap_mask = ht_cap - 1ULL; pm.dup_next = d_dn; pm.dir_hashes = d_dh;
        pm.inline_key_mode = eff_inline_mode;

        const uint32_t skew_th = (plan->skew_chain_threshold > 0u)
            ? plan->skew_chain_threshold : tenzza::join::skew_expand::kDefaultSkewMergePathThreshold;
        const bool elig_j2_skew = !use_smem && !dedup_build && !bitmask_out && prows > 0ULL &&
            brows > skew_th && (plan->join_kind == TENZZA_JOIN_INNER || plan->join_kind == TENZZA_JOIN_LEFT ||
            plan->join_kind == TENZZA_JOIN_RIGHT || plan->join_kind == TENZZA_JOIN_FULL);
        const bool defer_j2_skew = elig_j2_skew && !track_b && (dict_pp_mode == 0u);
        const uint32_t probe_skew_abort = defer_j2_skew ? skew_th : 0u;
        bool skew_handled = false;
        if (elig_j2_skew && !defer_j2_skew) {
            uint32_t h_max_chain = 0u;
            if (!HipFail(hipMemcpyAsync(&h_max_chain, d_u32 + 1u, sizeof(uint32_t),
                                        hipMemcpyDeviceToHost, st)) &&
                !HipFail(hipStreamSynchronize(st)) && h_max_chain > skew_th) {
                const int32_t src = tenzza::join::skew_expand::ExecuteCoreJ2SkewMergePath(
                    plan, pm, hb, hp, brows, prows, ht_cap, ht_alloc_slots, max_cap, track_b,
                    h_max_chain, d_u32, d_u64, res, st, dev, skew_handled);
                if (skew_handled && src != TENZZA_JOIN_OK) return src;
            }
        }
        if (!skew_handled) {
        if (want_svf) {
            BuildSmallVarcharFilterKernel<<<1u, kBlockThreads, 0, st>>>(d_bk, brows, d_svf);
            TENZZA_HJ_CHK(HipFail(hipGetLastError()), TENZZA_JOIN_ERR_KERNEL_LAUNCH);
        }
        VarcharDictPreprobeDesc dict_pp{};
        ExactDictRemapDesc dict_rm{};
        bool use_exact_dict_remap = false;
        if (dict_pp_mode != 0u) {
            uint32_t *d_ld_pfx = nullptr;
            bool vn_all_dict = true;
            const uint64_t pp_entry_bytes = dedup_build ? 8ULL : 24ULL;
            if (dict_pp_mode == 4u) {
                const auto &vn = hp[0].str.flex.vn;
                const uint32_t max_pp_entries = 50331648u;
                d_ld_pfx = fb.Alloc<uint32_t>(static_cast<size_t>(vn.num_segs) + 1u);
                auto *d_tot = fb.Alloc<uint32_t>(2u);
                if (d_ld_pfx && d_tot) {
                    ScanVNativeLocalDictPrefixKernel<<<1u, 1u, 0, st>>>(
                        vn, max_pp_entries, d_ld_pfx, d_tot, d_tot + 1u);
                    uint32_t h_scan[2] = {0u, 0u};
                    if (!HipFail(hipGetLastError()) &&
                        !HipFail(hipMemcpyAsync(h_scan, d_tot, sizeof(h_scan), hipMemcpyDeviceToHost, st)) &&
                        !HipFail(hipStreamSynchronize(st)) &&
                        h_scan[0] > 0u && h_scan[0] <= max_pp_entries &&
                        (eff_free > 0ULL &&
                         static_cast<uint64_t>(h_scan[0]) * pp_entry_bytes * 4ULL <= eff_free) &&
                        (plan->vram_budget_bytes == 0ULL ||
                         static_cast<uint64_t>(h_scan[0]) * pp_entry_bytes * 4ULL <=
                             plan->vram_budget_bytes) &&
                        (h_scan[0] <= 65536u || static_cast<uint64_t>(h_scan[0]) * 2ULL < prows)) {
                        dict_pp_len = h_scan[0];
                        vn_all_dict = (h_scan[1] != 0u);
                    } else {
                        dict_pp_mode = 0u;
                    }
                } else {
                    dict_pp_mode = 0u;
                }
            }
            if (dict_pp_mode != 0u && dict_pp_len > 0u &&
                (eff_free == 0ULL ||
                 static_cast<uint64_t>(dict_pp_len) * pp_entry_bytes * 4ULL > eff_free ||
                 (plan->vram_budget_bytes != 0ULL &&
                  static_cast<uint64_t>(dict_pp_len) * pp_entry_bytes * 4ULL >
                      plan->vram_budget_bytes))) {
                dict_pp_mode = 0u;
            }
            if (dict_pp_mode != 0u && dict_pp_len > 0u) {
                bool want_fast_remap = (!hres && (dict_pp_mode != 4u || vn_all_dict));
                auto *d_rm_cnt = fb.Alloc<uint32_t>(dict_pp_len);
                auto *d_rm_fb = fb.Alloc<int32_t>(dict_pp_len);
                auto *d_multi_tot = (!dedup_build && want_fast_remap) ? fb.Alloc<U64>(1u) : nullptr;
                auto *d_csr_cursor = (!dedup_build && want_fast_remap) ? fb.Alloc<uint32_t>(1u) : nullptr;
                if (!dedup_build && want_fast_remap && (!d_multi_tot || !d_csr_cursor)) {
                    want_fast_remap = false;
                }
                auto *d_dh_out = (!want_fast_remap || !dedup_build) ? fb.Alloc<int32_t>(dict_pp_len) : nullptr;
                auto *d_ds_out = (!dedup_build && d_dh_out) ? fb.Alloc<uint32_t>(dict_pp_len) : nullptr;
                auto *d_d64_out = (!dedup_build && d_dh_out) ? fb.Alloc<uint64_t>(dict_pp_len) : nullptr;
                if (!dedup_build && (!d_ds_out || !d_d64_out)) {
                    d_dh_out = nullptr; d_ds_out = nullptr; d_d64_out = nullptr;
                }
                const bool multi_zero_ok =
                    dedup_build || !want_fast_remap ||
                    (ZeroAsync(d_multi_tot, 1u, st) && ZeroAsync(d_csr_cursor, 1u, st));
                if (d_rm_cnt && d_rm_fb && multi_zero_ok) {
                    const uint32_t dg = GridFor(dict_pp_len);
                    U64 *d_multi_arg = (want_fast_remap && !dedup_build) ? d_multi_tot : nullptr;
                    if (dedup_build) {
                        PreprobeDictRemapCountKernel<false, true><<<dg, kBlockThreads, 0, st>>>(
                            d_bk, d_pk, dict_pp_mode, dict_pp_len, d_ld_pfx, d_sl, pm.cap_mask,
                            d_dn, d_dh, d_svf, d_rm_cnt, d_rm_fb, nullptr, d_dh_out, nullptr, nullptr);
                    } else if (dir_bkt) {
                        PreprobeDictRemapCountKernel<true, false><<<dg, kBlockThreads, 0, st>>>(
                            d_bk, d_pk, dict_pp_mode, dict_pp_len, d_ld_pfx, d_sl, pm.cap_mask,
                            d_dn, d_dh, d_svf, d_rm_cnt, d_rm_fb, d_multi_arg, d_dh_out, d_ds_out, d_d64_out);
                    } else {
                        PreprobeDictRemapCountKernel<false, false><<<dg, kBlockThreads, 0, st>>>(
                            d_bk, d_pk, dict_pp_mode, dict_pp_len, d_ld_pfx, d_sl, pm.cap_mask,
                            d_dn, d_dh, d_svf, d_rm_cnt, d_rm_fb, d_multi_arg, d_dh_out, d_ds_out, d_d64_out);
                    }
                    TENZZA_HJ_CHK(HipFail(hipGetLastError()), TENZZA_JOIN_ERR_KERNEL_LAUNCH);
                    bool csr_ok = dedup_build || (d_multi_tot != nullptr && d_csr_cursor != nullptr);
                    int32_t *d_csr_brows = nullptr;
                    if (want_fast_remap && !dedup_build && csr_ok) {
                        uint64_t h_multi_tot = 0ULL;
                        TENZZA_HJ_CHK(
                            HipFail(hipMemcpyAsync(&h_multi_tot, d_multi_tot, sizeof(uint64_t),
                                                   hipMemcpyDeviceToHost, st)) ||
                            HipFail(hipStreamSynchronize(st)),
                            TENZZA_JOIN_ERR_KERNEL_LAUNCH);
                        if (h_multi_tot > 0ULL) {
                            const uint64_t csr_bytes = h_multi_tot * sizeof(int32_t);
                            if (h_multi_tot <= 16777216ULL && csr_bytes * 4ULL <= eff_free &&
                                (plan->vram_budget_bytes == 0ULL || csr_bytes * 4ULL <= plan->vram_budget_bytes)) {
                                d_csr_brows = fb.Alloc<int32_t>(static_cast<size_t>(h_multi_tot));
                            }
                            if (d_csr_brows != nullptr) {
                                if (dir_bkt) {
                                    PreprobeDictRemapFillCsrKernel<true><<<dg, kBlockThreads, 0, st>>>(
                                        d_bk, d_pk, dict_pp_mode, dict_pp_len, d_ld_pfx, d_sl,
                                        pm.cap_mask, d_dn, d_dh, d_rm_cnt, d_rm_fb, d_csr_brows,
                                        d_csr_cursor);
                                } else {
                                    PreprobeDictRemapFillCsrKernel<false><<<dg, kBlockThreads, 0, st>>>(
                                        d_bk, d_pk, dict_pp_mode, dict_pp_len, d_ld_pfx, d_sl,
                                        pm.cap_mask, d_dn, d_dh, d_rm_cnt, d_rm_fb, d_csr_brows,
                                        d_csr_cursor);
                                }
                                TENZZA_HJ_CHK(HipFail(hipGetLastError()), TENZZA_JOIN_ERR_KERNEL_LAUNCH);
                            } else {
                                csr_ok = false;
                            }
                        }
                    }
                    if (want_fast_remap && csr_ok) {
                        uint32_t *d_hit_bits = nullptr;
                        if (track_b) {
                            const size_t hw = (static_cast<size_t>(dict_pp_len) + 31u) >> 5u;
                            d_hit_bits = fb.Alloc<uint32_t>(hw);
                            if (!d_hit_bits || !ZeroAsync(d_hit_bits, hw, st)) csr_ok = false;
                        }
                        if (csr_ok) {
                            dict_rm.d_cnt = d_rm_cnt;
                            dict_rm.d_first_b = d_rm_fb;
                            dict_rm.d_csr_brows = d_csr_brows;
                            dict_rm.d_ld_prefix = d_ld_pfx;
                            dict_rm.d_dict_hit_bits = d_hit_bits;
                            dict_rm.dict_len = dict_pp_len;
                            dict_rm.dict_mode = dict_pp_mode;
                            use_exact_dict_remap = true;
                        }
                    }
                    if (!use_exact_dict_remap && d_dh_out && (dedup_build || (d_ds_out && d_d64_out))) {
                        dict_pp.d_dict_head = d_dh_out;
                        dict_pp.d_dict_snext = d_ds_out;
                        dict_pp.d_dict_h64 = d_d64_out;
                        dict_pp.d_ld_prefix = d_ld_pfx;
                        dict_pp.dict_len = dict_pp_len;
                        dict_pp.dict_mode = dict_pp_mode;
                    }
                }
            }
        }
        uint64_t *mark_vbits_out =
            (plan->join_kind == TENZZA_JOIN_MARK) ? res->d_mark_valid_bits_out : nullptr;
        const auto &core_prof = tenzza::runtime::hw::GetGpuDeviceProfile(dev);
        const uint32_t pg = GridFor(prows);
        const uint64_t ht_smem_slots =
            (!dir_bkt && eff_inline_mode == 2u) ? (ht_cap + 1ULL) : ht_cap;
        const size_t ht_smem_bytes =
            use_smem ? static_cast<size_t>(ht_smem_slots) * sizeof(JoinHashSlot16) : 0u;
        const size_t core_dyn_smem = ht_smem_bytes;

        if (use_exact_dict_remap && prows > 0ULL) {
            const bool smem_remap = (dict_rm.dict_len <= 2048u);
            const size_t hit_b = track_b ? (((static_cast<size_t>(dict_rm.dict_len) + 31u) >> 5u) * sizeof(uint32_t)) : 0u;
            const size_t rm_smem = smem_remap ? (static_cast<size_t>(dict_rm.dict_len) * 8u + hit_b) : 0u;
            const uint32_t rm_pg = (bitmask_out || plan->join_kind == TENZZA_JOIN_MARK)
                ? pg
                : std::min<uint32_t>(std::max<uint32_t>(1u, static_cast<uint32_t>((prows + 2047ULL) / 2048ULL)),
                                     std::max<uint32_t>(1u, core_prof.multiprocessor_count * 8u));
            if (smem_remap) {
                if (bitmask_out) CoreProbeDictRemapFastKernel<true, true><<<rm_pg, kBlockThreads, rm_smem, st>>>(pm, dict_rm, mark_vbits_out);
                else CoreProbeDictRemapFastKernel<true, false><<<rm_pg, kBlockThreads, rm_smem, st>>>(pm, dict_rm, mark_vbits_out);
            } else {
                if (bitmask_out) CoreProbeDictRemapFastKernel<false, true><<<rm_pg, kBlockThreads, 0, st>>>(pm, dict_rm, mark_vbits_out);
                else CoreProbeDictRemapFastKernel<false, false><<<rm_pg, kBlockThreads, 0, st>>>(pm, dict_rm, mark_vbits_out);
            }
            TENZZA_HJ_CHK(HipFail(hipGetLastError()), TENZZA_JOIN_ERR_KERNEL_LAUNCH);
            if (track_b) {
                MarkBuildMatchedFromDictHitsKernel<<<GridFor(dict_rm.dict_len), kBlockThreads, 0, st>>>(dict_rm, d_bm);
                TENZZA_HJ_CHK(HipFail(hipGetLastError()), TENZZA_JOIN_ERR_KERNEL_LAUNCH);
            }
        } else if (prows > 0ULL && eff_inline_mode != 0u && !bitmask_out &&
            !dedup_build && !hres && tail_count == 0u &&
            pm.nk == 1u && pm.ndf_mask == 0u && !pm.prow_map && !pm.brow_map &&
            hb[0].is_not_distinct_from == 0u && hp[0].is_not_distinct_from == 0u &&
            IsFixed64JoinKeyDType(hb[0].dtype) && hb[0].dtype == hp[0].dtype &&
            (plan->join_kind == TENZZA_JOIN_INNER || plan->join_kind == TENZZA_JOIN_LEFT)) {
            const JoinFixedKeyView bkey0 = MakeJoinFixedKeyView(hb[0]), pkey0 = MakeJoinFixedKeyView(hp[0]);
            const uint32_t super_blocks = static_cast<uint32_t>((prows + 2047ULL) / 2048ULL);
            const uint32_t fast_pgrid = std::min<uint32_t>(std::max<uint32_t>(1u, super_blocks), std::max<uint32_t>(1u, core_prof.multiprocessor_count * 8u));
            LaunchCoreProbeFastPairs(use_smem, dir_bkt, fast_pgrid, ht_smem_bytes, st, pm, bkey0,
                                     pkey0, probe_skew_abort);
        } else if (dedup_build) {
            const uint32_t pg_eff = (!bitmask_out && prows <= 2048ULL) ? 1u : pg;
            if (use_smem) {
                if (bitmask_out) CoreProbeKernel<true, false, true, true><<<pg, kBlockThreads, core_dyn_smem, st>>>(pm, d_svf, dict_pp, mark_vbits_out);
                else CoreProbeKernel<true, false, true, false><<<pg_eff, kBlockThreads, core_dyn_smem, st>>>(pm, d_svf, dict_pp, mark_vbits_out);
            } else {
                if (bitmask_out) CoreProbeKernel<false, false, true, true><<<pg, kBlockThreads, core_dyn_smem, st>>>(pm, d_svf, dict_pp, mark_vbits_out);
                else CoreProbeKernel<false, false, true, false><<<pg_eff, kBlockThreads, core_dyn_smem, st>>>(pm, d_svf, dict_pp, mark_vbits_out);
            }
        } else if (use_smem && dir_bkt) {
            const uint32_t pg_eff = (!bitmask_out && prows <= 2048ULL) ? 1u : pg;
            if (bitmask_out) CoreProbeKernel<true, true, false, true><<<pg, kBlockThreads, core_dyn_smem, st>>>(pm, d_svf, dict_pp, mark_vbits_out);
            else CoreProbeKernel<true, true, false, false><<<pg_eff, kBlockThreads, core_dyn_smem, st>>>(pm, d_svf, dict_pp, mark_vbits_out);
        } else if (use_smem) {
            const uint32_t pg_eff = (!bitmask_out && prows <= 2048ULL) ? 1u : pg;
            if (bitmask_out) CoreProbeKernel<true, false, false, true><<<pg, kBlockThreads, core_dyn_smem, st>>>(pm, d_svf, dict_pp, mark_vbits_out);
            else CoreProbeKernel<true, false, false, false><<<pg_eff, kBlockThreads, core_dyn_smem, st>>>(pm, d_svf, dict_pp, mark_vbits_out);
        } else {
            const uint32_t pg_eff = (!bitmask_out && prows <= 2048ULL) ? 1u : pg;
            if (bitmask_out) CoreProbeKernel<false, false, false, true><<<pg, kBlockThreads, core_dyn_smem, st>>>(pm, d_svf, dict_pp, mark_vbits_out);
            else CoreProbeKernel<false, false, false, false><<<pg_eff, kBlockThreads, core_dyn_smem, st>>>(pm, d_svf, dict_pp, mark_vbits_out, probe_skew_abort);
        }
        } // !skew_handled
    } else {
        const int32_t j3rc = ExecuteCoreJ3Partitioned(
            plan, brows, prows, dedup_build, bitmask_out, j3_need_inactive,
            j3_cache_hashes, j3_key_mode, pbits, b_hist_blks, p_hist_blks, scan_tb, pm, d_u32,
            d_u64, ba, fb, st, dev);
        if (j3rc != TENZZA_JOIN_OK) {
            if (j3rc == TENZZA_JOIN_ERR_BUFFER_TOO_SMALL || j3rc == TENZZA_JOIN_ERR_DEVICE_ALLOC) {
                uint32_t h_mc = 0u; U64 h_out = 0ULL;
                if (!HipFail(hipMemcpyAsync(&h_mc, d_u32 + 1u, sizeof(uint32_t), hipMemcpyDeviceToHost, st)) &&
                    !HipFail(hipMemcpyAsync(&h_out, d_u64, sizeof(U64), hipMemcpyDeviceToHost, st)) &&
                    !HipFail(hipStreamSynchronize(st))) {
                    res->max_chain_len_observed = h_mc;
                    res->out_match_count = (plan->vram_budget_bytes > 0ULL) ? 0ULL : static_cast<uint64_t>(h_out);
                }
            }
            return j3rc;
        }
    }
    int32_t frc = FinishCorePostProbe(plan, brows, prows, max_cap, track_b, need_mvb, d_bm, d_mvb, d_u32, d_u64, res, st);
    const uint32_t post_skew_th = (plan->skew_chain_threshold > 0u)
        ? plan->skew_chain_threshold : tenzza::join::skew_expand::kDefaultSkewMergePathThreshold;
    if (!is_j3 && !use_smem && !dedup_build && !bitmask_out && !track_b && dict_pp_mode == 0u &&
        prows > 0ULL && brows > post_skew_th &&
        (plan->join_kind == TENZZA_JOIN_INNER || plan->join_kind == TENZZA_JOIN_LEFT) &&
        frc == TENZZA_JOIN_OK && res->max_chain_len_observed > post_skew_th && res->out_match_count == 0ULL) {
        bool mp_handled = false;
        const int32_t mrc = tenzza::join::skew_expand::ExecuteCoreJ2SkewMergePath(
            plan, pm, hb, hp, brows, prows, ht_cap, ht_alloc_slots, max_cap, track_b,
            res->max_chain_len_observed, d_u32, d_u64, res, st, dev, mp_handled);
        if (mp_handled) {
            if (mrc != TENZZA_JOIN_OK) return mrc;
        } else {
            CoreProbeKernel<false, false, false, false><<<GridFor(prows), kBlockThreads, 0, st>>>(
                pm, d_svf, VarcharDictPreprobeDesc{}, nullptr, 0u);
            TENZZA_HJ_CHK(HipFail(hipGetLastError()), TENZZA_JOIN_ERR_KERNEL_LAUNCH);
        }
        frc = FinishCorePostProbe(plan, brows, prows, max_cap, track_b, need_mvb, d_bm, d_mvb, d_u32, d_u64, res, st);
    }
    if (frc == TENZZA_JOIN_ERR_BUFFER_TOO_SMALL && res->max_chain_len_observed > post_skew_th &&
        !tenzza::join::skew_expand::CheckSkewOutputVramBudget(
            res->out_match_count, 8ULL, plan->vram_budget_bytes, false, dev)) {
        guard.dirty = false;
        if (plan->vram_budget_bytes > 0ULL) { res->out_match_count = 0ULL; return TENZZA_JOIN_ERR_BUFFER_TOO_SMALL; }
        return TENZZA_JOIN_ERR_DEVICE_ALLOC;
    }
    guard.dirty = frc != TENZZA_JOIN_OK;
    return frc;
}

} // namespace
} // namespace tenzza::join::core

// ===========================================================================
// Exported Pure-C ABI Entry Points (core_eval, chained_probe)
// ===========================================================================

extern "C" {

int32_t tenzza_join_core_eval(const TenzzaTableDesc *build_table,
                                       const TenzzaTableDesc *probe_table,
                                       const TenzzaJoinPlanDesc *plan,
                                       TenzzaJoinResultDesc *result_inout, int32_t device_id) {
    using namespace tenzza::join::core;
    TENZZA_HJ_CHK(!build_table || !probe_table || !plan || !result_inout ||
                plan->join_kind < TENZZA_JOIN_INNER || plan->join_kind > TENZZA_JOIN_SINGLE, TENZZA_JOIN_ERR_INVALID_ARG);
    const uint8_t known_flags = TENZZA_JOIN_PLAN_FLAG_BITMASK_OUT |
                                TENZZA_JOIN_PLAN_FLAG_PROBE_FILTER_MASK |
                                TENZZA_JOIN_PLAN_FLAG_BUILD_DEDUP;
    TENZZA_HJ_CHK((plan->plan_flags & ~known_flags) != 0u, TENZZA_JOIN_ERR_UNSUPPORTED);
    const bool bitmask_out = (plan->plan_flags & TENZZA_JOIN_PLAN_FLAG_BITMASK_OUT) != 0u;
    const bool has_probe_fmask = (plan->plan_flags & TENZZA_JOIN_PLAN_FLAG_PROBE_FILTER_MASK) != 0u;
    TENZZA_HJ_CHK(bitmask_out && (plan->enable_zero_mat_agg_sink != 0u ||
                (plan->join_kind != TENZZA_JOIN_SEMI && plan->join_kind != TENZZA_JOIN_ANTI)),
                TENZZA_JOIN_ERR_UNSUPPORTED);
    TENZZA_HJ_CHK(has_probe_fmask && plan->enable_zero_mat_agg_sink != 0u,
                TENZZA_JOIN_ERR_UNSUPPORTED);
    TENZZA_HJ_CHK(bitmask_out && probe_table->row_count > 0ULL &&
                !result_inout->d_mark_valid_bits_out, TENZZA_JOIN_ERR_INVALID_ARG);
    TENZZA_HJ_CHK(has_probe_fmask && probe_table->row_count > 0ULL &&
                (plan->join_kind == TENZZA_JOIN_MARK ? !result_inout->d_probe_row_ids_out
                                                     : !result_inout->d_mark_valid_bits_out),
                TENZZA_JOIN_ERR_INVALID_ARG);
    TENZZA_HJ_CHK(plan->enable_zero_mat_agg_sink != 0u &&
                plan->join_kind != TENZZA_JOIN_INNER && plan->join_kind != TENZZA_JOIN_SEMI &&
                plan->join_kind != TENZZA_JOIN_ANTI && plan->join_kind != TENZZA_JOIN_LEFT,
                TENZZA_JOIN_ERR_UNSUPPORTED);
    TENZZA_HJ_CHK(build_table->row_count > static_cast<uint64_t>(INT32_MAX) ||
                probe_table->row_count > static_cast<uint64_t>(INT32_MAX), TENZZA_JOIN_ERR_UNSUPPORTED);
    result_inout->out_match_count = 0ULL; result_inout->max_chain_len_observed = 0u; result_inout->bloom_pruned_rows = 0ULL;
    if (tenzza::runtime::IsActiveThreadCancelled()) return TENZZA_ERR_CANCELLED;
    const int32_t drc = ValidateDevice(device_id);
    if (drc != TENZZA_JOIN_OK) return drc;

    if (plan->enable_zero_mat_agg_sink != 0u) {
        const bool can_dedup =
            (plan->join_kind == TENZZA_JOIN_SEMI || plan->join_kind == TENZZA_JOIN_ANTI) &&
            !plan->residual_expr_or_null;
        const int32_t variant = SelectCoreVariant(plan, build_table->row_count, can_dedup, device_id);
        if (variant < 0) return variant;
        result_inout->executed_variant = variant;
        return ExecuteJoinZeroMatAggSink(build_table, 1u, probe_table, plan,
                                         plan->chained_agg_plan_or_null,
                                         result_inout->chained_agg_result_or_null,
                                         result_inout, device_id);
    }

    OwnedTempPool temp_pool(device_id);
    std::vector<JoinKeyColumnDevice> hb, hp; std::vector<uint8_t> ptbl, tail_ops;
    const int32_t krc = PrepareStageKeysHost(build_table, 0u, 1u, {0u, build_table->num_cols},
                                             *probe_table, *plan, device_id, temp_pool, hb, hp, ptbl, &tail_ops);
    if (krc != TENZZA_JOIN_OK) return krc;
    const bool can_dedup =
        (plan->join_kind == TENZZA_JOIN_SEMI || plan->join_kind == TENZZA_JOIN_ANTI ||
         plan->join_kind == TENZZA_JOIN_MARK) &&
        !plan->residual_expr_or_null && tail_ops.empty();
    const int32_t variant = SelectCoreVariant(plan, build_table->row_count, can_dedup, device_id);
    if (variant < 0) return variant;

    std::vector<TenzzaColumnView> cflat; std::vector<uint8_t> ctbl; std::vector<MultiTableColDev> hcols;
    if (plan->residual_expr_or_null) {
        TENZZA_HJ_CHK(build_table->num_cols > UINT32_MAX - probe_table->num_cols,
                    TENZZA_JOIN_ERR_UNSUPPORTED);
        std::vector<uint8_t> ref_mask(
            static_cast<size_t>(build_table->num_cols) + static_cast<size_t>(probe_table->num_cols), 0u);
        MarkExprReferencedCols(plan->residual_expr_or_null, ref_mask);
        const int32_t crc = BuildCombinedCols(build_table, 1u, *probe_table, &ref_mask, temp_pool, cflat, ctbl, hcols);
        if (crc != TENZZA_JOIN_OK) return crc;
    }
    InlineExprBundle hres{}; const InlineExprBundle *hres_p = nullptr;
    if (plan->residual_expr_or_null) {
        hres.prog = *plan->residual_expr_or_null;
        const int32_t rrc = ValidateMultiTableExpr(plan->residual_expr_or_null, cflat, TENZZA_DTYPE_BOOL, hres.meta);
        if (rrc != TENZZA_JOIN_OK) return rrc;
        hres_p = &hres;
    }

    const uint64_t max_cap = plan->max_output_pairs ? std::min(plan->max_output_pairs, result_inout->capacity_pairs) : result_inout->capacity_pairs;
    if (!bitmask_out) {
        TENZZA_HJ_CHK(plan->join_kind == TENZZA_JOIN_MARK && probe_table->row_count > 0ULL && !result_inout->d_mark_values_out, TENZZA_JOIN_ERR_INVALID_ARG);
        const bool need_b_out = (plan->join_kind != TENZZA_JOIN_SEMI && plan->join_kind != TENZZA_JOIN_ANTI);
        TENZZA_HJ_CHK(plan->join_kind != TENZZA_JOIN_MARK && max_cap > 0ULL &&
                    (!result_inout->d_probe_row_ids_out || (need_b_out && !result_inout->d_build_row_ids_out)),
                    TENZZA_JOIN_ERR_INVALID_ARG);
    }
    const bool probe_is_dict_varchar_1k =
        (plan->num_keys == 1u && hb[0].dtype == TENZZA_DTYPE_VARCHAR &&
         hp[0].dtype == TENZZA_DTYPE_VARCHAR &&
         (hp[0].str.encoding_kind == 1u || hp[0].str.encoding_kind == 5u ||
          (hp[0].str.encoding_kind == 4u &&
           (hp[0].str.flex.kind == 2 || hp[0].str.flex.kind == 1))));
    if (plan->variant_hint == TENZZA_JOIN_VARIANT_AUTO && !probe_is_dict_varchar_1k &&
        !hres_p && tail_ops.empty() && build_table->row_count >= 4096ULL &&
        probe_table->row_count > 0ULL) {
        const uint64_t *dedup_fmask = ResolveProbeFilterMask(plan, result_inout);
        int32_t dedup_rc = TENZZA_JOIN_OK;
        if (tenzza::join::dedup::TryExecuteSemiDedupHashSet(
                plan, variant, build_table->row_count, probe_table->row_count, max_cap,
                hb.data(), hp.data(), plan->num_keys, dedup_fmask,
                bitmask_out, result_inout, device_id, &dedup_rc)) {
            if (dedup_rc == TENZZA_JOIN_OK) temp_pool.preparing = false;
            return dedup_rc;
        }
    }
    const int32_t rc = (build_table->row_count == 0ULL || probe_table->row_count == 0ULL)
               ? RunEmptyCoreJoin(variant, plan, build_table->row_count, probe_table->row_count, max_cap, result_inout, device_id)
               : ExecuteCoreJ1J2J3(variant, plan, build_table->row_count, probe_table->row_count, max_cap,
                                   hb, hp, tail_ops, hres_p, hcols, result_inout, device_id);
    if (rc == TENZZA_JOIN_OK) temp_pool.preparing = false;
    return rc;
}

int32_t tenzza_join_chained_probe(const TenzzaTableDesc *build_tables,
                                           uint32_t num_build_tables,
                                           const TenzzaTableDesc *probe_table,
                                           const TenzzaJoinPlanDesc *stage_plans,
                                           TenzzaJoinResultDesc *result_inout, int32_t device_id) {
    using namespace tenzza::join::core;
    TENZZA_HJ_CHK(!build_tables || !probe_table || !stage_plans || !result_inout ||
                num_build_tables == 0u || num_build_tables > kMaxChainStages, TENZZA_JOIN_ERR_INVALID_ARG);
    if (num_build_tables == 1u) {
        return tenzza_join_core_eval(&build_tables[0], probe_table, &stage_plans[0], result_inout, device_id);
    }
    TENZZA_HJ_CHK(probe_table->row_count > static_cast<uint64_t>(INT32_MAX), TENZZA_JOIN_ERR_UNSUPPORTED);
    result_inout->out_match_count = 0ULL; result_inout->max_chain_len_observed = 0u;
    result_inout->bloom_pruned_rows = 0ULL; result_inout->executed_variant = TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE;
    if (tenzza::runtime::IsActiveThreadCancelled()) return TENZZA_ERR_CANCELLED;
    const int32_t drc = ValidateDevice(device_id);
    if (drc != TENZZA_JOIN_OK) return drc;

    const TenzzaJoinPlanDesc *agg_sp = &stage_plans[num_build_tables - 1u];
    if (!agg_sp->enable_zero_mat_agg_sink) {
        for (uint32_t s = 0u; s < num_build_tables; ++s) if (stage_plans[s].enable_zero_mat_agg_sink) { agg_sp = &stage_plans[s]; break; }
    }
    if (agg_sp->enable_zero_mat_agg_sink != 0u) {
        for (uint32_t s = 0u; s < num_build_tables; ++s) {
            const int32_t sjk = stage_plans[s].join_kind;
            TENZZA_HJ_CHK((sjk != TENZZA_JOIN_INNER && sjk != TENZZA_JOIN_SEMI &&
                           sjk != TENZZA_JOIN_ANTI && sjk != TENZZA_JOIN_LEFT) ||
                          build_tables[s].row_count > static_cast<uint64_t>(INT32_MAX),
                          TENZZA_JOIN_ERR_UNSUPPORTED);
        }
        return ExecuteJoinZeroMatAggSink(build_tables, num_build_tables, probe_table, stage_plans,
                                         agg_sp->chained_agg_plan_or_null,
                                         result_inout->chained_agg_result_or_null,
                                         result_inout, device_id);
    }

    OwnedTempPool temp_pool(device_id);
    std::vector<uint32_t> bbase(num_build_tables + 1u, 0u);
    for (uint32_t s = 0u; s < num_build_tables; ++s) {
        TENZZA_HJ_CHK(build_tables[s].num_cols > UINT32_MAX - bbase[s], TENZZA_JOIN_ERR_UNSUPPORTED);
        bbase[s + 1u] = bbase[s] + build_tables[s].num_cols;
    }
    TENZZA_HJ_CHK(probe_table->num_cols > UINT32_MAX - bbase[num_build_tables], TENZZA_JOIN_ERR_UNSUPPORTED);
    std::vector<uint8_t> ref_mask(
        static_cast<size_t>(bbase[num_build_tables]) + static_cast<size_t>(probe_table->num_cols), 0u);
    for (uint32_t s = 0u; s < num_build_tables; ++s) {
        MarkExprReferencedCols(stage_plans[s].residual_expr_or_null, ref_mask);
    }
    std::vector<TenzzaColumnView> cflat; std::vector<uint8_t> ctbl; std::vector<MultiTableColDev> hcols;
    const int32_t crc = BuildCombinedCols(build_tables, num_build_tables, *probe_table, &ref_mask, temp_pool, cflat, ctbl, hcols);
    if (crc != TENZZA_JOIN_OK) return crc;

    std::vector<std::vector<JoinKeyColumnDevice>> sbk(num_build_tables), spk(num_build_tables);
    std::vector<std::vector<uint8_t>> spt(num_build_tables);
    std::vector<InlineExprBundle> sres; std::vector<int32_t> sres_idx(num_build_tables, -1);
    for (uint32_t s = 0u; s < num_build_tables; ++s) {
        const auto &sp = stage_plans[s];
        TENZZA_HJ_CHK((sp.join_kind != TENZZA_JOIN_INNER && sp.join_kind != TENZZA_JOIN_LEFT && sp.join_kind != TENZZA_JOIN_SEMI &&
                     sp.join_kind != TENZZA_JOIN_ANTI && sp.join_kind != TENZZA_JOIN_SINGLE) ||
                    build_tables[s].row_count > static_cast<uint64_t>(INT32_MAX), TENZZA_JOIN_ERR_UNSUPPORTED);
        const int32_t krc = PrepareStageKeysHost(build_tables, s, num_build_tables, bbase, *probe_table, sp, device_id, temp_pool, sbk[s], spk[s], spt[s]);
        if (krc != TENZZA_JOIN_OK) return krc;
        if (sp.residual_expr_or_null) {
            InlineExprBundle b{}; b.prog = *sp.residual_expr_or_null;
            const int32_t rrc = ValidateMultiTableExpr(sp.residual_expr_or_null, cflat, TENZZA_DTYPE_BOOL, b.meta);
            if (rrc != TENZZA_JOIN_OK) return rrc;
            sres_idx[s] = static_cast<int32_t>(sres.size()); sres.push_back(b);
        }
    }
    const uint64_t max_cap = agg_sp->max_output_pairs ? std::min(agg_sp->max_output_pairs, result_inout->capacity_pairs) : result_inout->capacity_pairs;
    TENZZA_HJ_CHK(max_cap > 0ULL && (!result_inout->d_probe_row_ids_out || !result_inout->d_build_row_ids_out), TENZZA_JOIN_ERR_INVALID_ARG);

    std::vector<uint64_t> hcaps(num_build_tables, 64ULL);
    size_t need = kScratchAlign * 12u;
    TENZZA_HJ_CHK(!AddAligned(need, num_build_tables, sizeof(ChainedStageDev)) || !AddAligned(need, hcols.size(), sizeof(MultiTableColDev)) ||
                !AddAligned(need, sres.size(), sizeof(InlineExprBundle)), TENZZA_JOIN_ERR_DEVICE_ALLOC);
    for (uint32_t s = 0u; s < num_build_tables; ++s) {
        const uint64_t br = build_tables[s].row_count; hcaps[s] = br ? NextPow2(br * 2ULL) : 64ULL;
        TENZZA_HJ_CHK(!AddCoreKeyRegions(need, sbk[s].size()) || !AddAligned(need, spt[s].size(), 1u) ||
                    !AddAligned(need, hcaps[s], sizeof(JoinHashSlot16)) || !AddAligned(need, std::max<uint64_t>(1ULL, br), sizeof(uint32_t)),
                    TENZZA_JOIN_ERR_DEVICE_ALLOC);
    }

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneFor(need), need, device_id);
    TENZZA_HJ_CHK(!sc || !sc.Ensure(need, kScratchAlign, device_id), TENZZA_JOIN_ERR_DEVICE_ALLOC);
    hipStream_t st = sc.stream(); StreamSyncGuard guard(st);
    TENZZA_HJ_CHK(!fence.Wait(st), TENZZA_JOIN_ERR_KERNEL_LAUNCH);
    guard.dirty = true;

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    auto *d_st = ba.Alloc<ChainedStageDev>(num_build_tables);
    auto *d_cols = hcols.empty() ? nullptr : ba.Alloc<MultiTableColDev>(hcols.size());
    auto *d_res = sres.empty() ? nullptr : ba.Alloc<InlineExprBundle>(sres.size());
    auto *d_u32 = ba.Alloc<uint32_t>(4u); auto *d_u64 = ba.Alloc<U64>(2u);
    TENZZA_HJ_CHK(!d_st || !d_u32 || !d_u64 || (!hcols.empty() && !d_cols) || (!sres.empty() && !d_res), TENZZA_JOIN_ERR_DEVICE_ALLOC);
    TENZZA_HJ_CHK(!H2DAsync(d_cols, hcols.data(), hcols.size(), st) || !H2DAsync(d_res, sres.data(), sres.size(), st) ||
                !ZeroAsync(d_u32, 4u, st) || !ZeroAsync(d_u64, 2u, st), TENZZA_JOIN_ERR_KERNEL_LAUNCH);

    std::vector<ChainedStageDev> hst(num_build_tables);
    for (uint32_t s = 0u; s < num_build_tables; ++s) {
        if (tenzza::runtime::IsActiveThreadCancelled()) return TENZZA_ERR_CANCELLED;
        const uint64_t br = build_tables[s].row_count; const uint32_t nk = stage_plans[s].num_keys;
        auto *dbk = ba.Alloc<JoinKeyColumnDevice>(nk), *dpk = ba.Alloc<JoinKeyColumnDevice>(nk);
        auto *dpt = ba.Alloc<uint8_t>(nk); auto *dsl = ba.Alloc<JoinHashSlot16>(hcaps[s]);
        auto *ddn = ba.Alloc<uint32_t>(std::max<uint64_t>(1ULL, br));
        TENZZA_HJ_CHK(!dbk || !dpk || !dpt || !dsl || !ddn, TENZZA_JOIN_ERR_DEVICE_ALLOC);
        TENZZA_HJ_CHK(!H2DAsync(dbk, sbk[s].data(), nk, st) || !H2DAsync(dpk, spk[s].data(), nk, st) ||
                    !H2DAsync(dpt, spt[s].data(), nk, st), TENZZA_JOIN_ERR_KERNEL_LAUNCH);
        const int32_t brc = LaunchBuildHashTableAsync(
            dbk, nk, stage_plans[s].is_not_distinct_from_mask, br, hcaps[s], false, false,
            dsl, ddn, nullptr, nullptr, d_u32 + 1u, st);
        if (brc != TENZZA_JOIN_OK) return brc;
        hst[s] = {dbk, dpk, dpt, dsl, ddn, hcaps[s] - 1ULL, br, nk, stage_plans[s].is_not_distinct_from_mask,
                  stage_plans[s].join_kind, MakeBloomDev(stage_plans[s].bloom_pushdown_or_null),
                  (sres_idx[s] >= 0) ? (d_res + sres_idx[s]) : nullptr};
    }
    TENZZA_HJ_CHK(!H2DAsync(d_st, hst.data(), num_build_tables, st), TENZZA_JOIN_ERR_KERNEL_LAUNCH);
    if (probe_table->row_count > 0ULL) {
        const uint32_t pg = GridFor(probe_table->row_count);
        const volatile uint32_t *d_cancel_flag = tenzza::runtime::GetActiveThreadCancelFlag();
        ChainedStarProbeKernel<<<pg, kBlockThreads, 0, st>>>(
            d_st, num_build_tables, probe_table->row_count, d_cols, max_cap,
            result_inout->d_probe_row_ids_out, result_inout->d_build_row_ids_out, d_u64, d_u64 + 1u,
            d_u32 + 2u, d_u32 + 3u, d_cancel_flag);
    }
    const int32_t frc = FinishCorePostProbe(agg_sp, 0ULL, probe_table->row_count, max_cap, false, false,
                                            nullptr, nullptr, d_u32, d_u64, result_inout, st);
    guard.dirty = frc != TENZZA_JOIN_OK;
    if (!guard.dirty) temp_pool.preparing = false;
    return frc;
}

} // extern "C"
