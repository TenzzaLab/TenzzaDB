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

namespace tenzza::join::core {
namespace {

#include "ops/join/join_zeromat_finalize.hpp"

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
                                                 uint32_t *d_ld_prefix, uint32_t *d_total_out) {
    if (blockIdx.x != 0u || threadIdx.x != 0u) return;
    uint32_t tot = 0u;
    bool ovf = false;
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
        }
    }
    d_ld_prefix[vn.num_segs] = ovf ? 0u : tot;
    *d_total_out = ovf ? 0xFFFFFFFFu : tot;
}

template <bool kDirBkt, bool kDedup>
__global__ void PreprobeVarcharDictKernel(const JoinKeyColumnDevice *d_bkeys,
                                          const JoinKeyColumnDevice *d_pkeys, uint8_t dict_mode,
                                          uint32_t dict_len, const uint32_t *d_ld_prefix,
                                          const JoinHashSlot16 *d_slots, uint64_t cap_mask,
                                          const uint32_t *d_dup_next, const uint64_t *d_dir_hashes,
                                          const SmallVarcharBuildFilter *d_svf_or_null,
                                          int32_t *d_dict_head, uint32_t *d_dict_snext,
                                          uint64_t *d_dict_h64) {
    __shared__ tenzza::storage::BlockFsstSymCache s_fsst;
    __shared__ uint32_t s_same_seg;
    __shared__ uint32_t s_seg_idx;
    __shared__ uint32_t s_seg_pfx;
    const uint32_t tid = threadIdx.x;
    uint32_t loaded_fsst_seg = tenzza::storage::BlockFsstSymCache::kUnloadedSeg;
    if (tid == 0u) {
        s_same_seg = 0u;
        s_seg_idx = 0u;
        s_seg_pfx = 0u;
    }
    __syncthreads();
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    const JoinKeyColumnDevice &bcol = d_bkeys[0];
    const JoinKeyColumnDevice &pcol = d_pkeys[0];
    for (uint64_t base = static_cast<uint64_t>(blockIdx.x) * blockDim.x; base < dict_len;
         base += stride) {
        if (dict_mode == 4u) {
            const auto &vn = pcol.str.flex.vn;
            __syncthreads();
            if (tid == 0u) {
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
                    s_same_seg = 1u;
                    s_seg_idx = lo;
                    s_seg_pfx = d_ld_prefix[lo];
                } else {
                    s_same_seg = 0u;
                }
            }
            __syncthreads();
            if (s_same_seg != 0u) {
                const auto &seg0 = vn.d_segs[s_seg_idx];
                if (tenzza::storage::HasDictFsstSymtable(seg0, vn.d_fsst_syms,
                                                         vn.d_fsst_slens)) {
                    s_fsst.Load(vn.d_fsst_syms, vn.d_fsst_slens, seg0.fsst_seg_id,
                                loaded_fsst_seg);
                }
            }
        }
        const uint64_t e64 = base + tid;
        if (e64 >= dict_len) continue;
        const uint32_t e = static_cast<uint32_t>(e64);
        const uint8_t *ep = nullptr;
        uint32_t elen = 0u;
        const uint64_t *esym = nullptr;
        const uint8_t *eslen = nullptr;
        bool e_fsst = false;
        bool e_null = false;
        uint32_t dlen = 0u;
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
            const uint32_t off = pcol.str.offsets[e];
            elen = pcol.str.lengths ? pcol.str.lengths[e] : (pcol.str.offsets[e + 1u] - off);
            ep = (elen > 0u && pcol.str.char_arr) ? (pcol.str.char_arr + off) : nullptr;
            dlen = elen;
        } else if (dict_mode == 4u) {
            const auto &vn = pcol.str.flex.vn;
            uint32_t lo = 0u;
            uint32_t code = 0u;
            if (s_same_seg != 0u) {
                lo = s_seg_idx;
                code = e - s_seg_pfx;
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
                    ep = sp.ptr;
                    elen = sp.len;
                    if (sp.is_fsst != 0u && elen > 0u && ep != nullptr &&
                        sv.HasGlobalFsstTables()) {
                        const bool use_smem =
                            (s_same_seg != 0u &&
                             loaded_fsst_seg < tenzza::storage::BlockFsstSymCache::kClearedSeg &&
                             loaded_fsst_seg == sv.fsst_seg_id);
                        const auto *cache = use_smem ? &s_fsst : nullptr;
                        esym = sv.FsstSyms(cache);
                        eslen = sv.FsstSlens(cache);
                        e_fsst = true;
                        dlen = tenzza::tl::FsstMeasureLen(ep, 0u, elen, eslen);
                    } else {
                        dlen = elen;
                    }
                }
            }
        }
        if (e_null) {
            d_dict_head[e] = -1;
            continue;
        }
        if (d_svf_or_null != nullptr && d_svf_or_null->enabled != 0u &&
            SmallVarcharFilterRejects(*d_svf_or_null, dlen, false)) {
            d_dict_head[e] = -1;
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
            d_dict_head[e] = match_b;
        } else {
            uint32_t head = kEmptyRowId, snext = kNoNextDup;
            if constexpr (kDirBkt) {
                const JoinHashSlot16 sl = d_slots[h64 & cap_mask];
                head = sl.build_row_id;
                snext = sl.next_dup;
                if (head != kEmptyRowId && snext == kNoNextDup && sl.hash64 != h64) head = kEmptyRowId;
            } else {
                head = LookupOpenAddr(d_slots, cap_mask, h64, snext);
            }
            bool any_eq = false;
            for (uint32_t cur = head; cur != kEmptyRowId; cur = (cur == head) ? snext : d_dup_next[cur]) {
                if constexpr (kDirBkt) {
                    if (d_dir_hashes[cur] != h64) continue;
                }
                if (BuildRowMatchesVarcharSpan(bcol, cur, ep, elen, esym, eslen, e_fsst)) {
                    any_eq = true;
                    break;
                }
            }
            if (any_eq) {
                d_dict_head[e] = static_cast<int32_t>(head);
                d_dict_snext[e] = snext;
                d_dict_h64[e] = h64;
            } else {
                d_dict_head[e] = -1;
            }
        }
    }
}

template <bool kSmem, bool kDirBkt, bool kDedup, bool kBitmaskOut, bool kZeroMat>
__global__ void CoreProbeKernel(CoreProbeParams pm, const SmallVarcharBuildFilter *svf_or_null,
                                VarcharDictPreprobeDesc dict_pp, uint64_t *mark_valid_bits_out) {
    extern __shared__ uint4 s_dyn_raw[];
    __shared__ uint32_t s_scan[(!kZeroMat && !kBitmaskOut) ? kBlockScanSmemLen : 1u];
    __shared__ uint8_t s_pass[(kBitmaskOut || !kZeroMat) ? kBlockThreads : 1u];
    __shared__ uint8_t s_packed[(kBitmaskOut || !kZeroMat) ? 32u : 1u];
    __shared__ uint32_t s_mark_w32[(!kZeroMat && !kBitmaskOut) ? 8u : 1u];
    __shared__ SmallVarcharBuildFilter s_svf;
    __shared__ uint64_t s_pruned[kBlockThreads];
    __shared__ uint64_t s_base;
    __shared__ uint32_t s_aborted;
    JoinHashSlot16 *s_slots = kSmem ? reinterpret_cast<JoinHashSlot16 *>(s_dyn_raw) : nullptr;
    if (threadIdx.x == 0u) {
        if (svf_or_null != nullptr) s_svf = *svf_or_null;
        else s_svf = SmallVarcharBuildFilter{};
    }
    if constexpr (kSmem) {
        const uint32_t cap = static_cast<uint32_t>(pm.cap_mask + 1ULL);
        for (uint32_t i = threadIdx.x; i < cap; i += kBlockThreads) s_slots[i] = pm.slots[i];
    }
    __syncthreads();
    const bool svf_on = (s_svf.enabled != 0u);
    ZeroMatBlockPreAgg zm_pre{};
    if constexpr (kZeroMat) {
        uint8_t *s_zm_raw =
            reinterpret_cast<uint8_t *>(s_dyn_raw) +
            (kSmem ? static_cast<size_t>(pm.cap_mask + 1ULL) * sizeof(JoinHashSlot16) : 0u);
        zm_pre.Init(pm.agg, s_zm_raw, kSmem ? kZeroMatSmemCacheBytesJ1 : kZeroMatSmemCacheBytesJ2);
    }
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
    const uint64_t *eff_fmask = kZeroMat ? pm.agg.global_fmask : pm.probe_fmask;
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
                        if constexpr (kZeroMat) {
                            if (pm.join_kind != TENZZA_JOIN_ANTI && pm.join_kind != TENZZA_JOIN_MARK &&
                                pm.join_kind != TENZZA_JOIN_SINGLE) {
                                const int32_t rids[2] = {first_b, static_cast<int32_t>(prow)};
                                AccumulateZeroMatRow(pm.agg, rids, &zm_pre);
                                ++my_out_cnt;
                            }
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
                                    if constexpr (kZeroMat) {
                                        if (pm.join_kind != TENZZA_JOIN_ANTI && pm.join_kind != TENZZA_JOIN_MARK &&
                                            pm.join_kind != TENZZA_JOIN_SINGLE) {
                                            const int32_t rids[2] = {first_b, static_cast<int32_t>(prow)};
                                            AccumulateZeroMatRow(pm.agg, rids, &zm_pre);
                                            ++my_out_cnt;
                                        }
                                    }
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
                        if (head != kEmptyRowId && snext == kNoNextDup && sl.hash64 != ph) head = kEmptyRowId;
                    } else {
                        head = LookupOpenAddr(ht, pm.cap_mask, ph, snext);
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
                            if constexpr (kZeroMat) {
                                if (pm.join_kind != TENZZA_JOIN_ANTI && pm.join_kind != TENZZA_JOIN_MARK && pm.join_kind != TENZZA_JOIN_SINGLE) {
                                    const int32_t rids[2] = {static_cast<int32_t>(bo), static_cast<int32_t>(prow)};
                                    AccumulateZeroMatRow(pm.agg, rids, &zm_pre);
                                    ++my_out_cnt;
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
            } else if constexpr (kZeroMat) {
                if ((pm.join_kind == TENZZA_JOIN_SINGLE && mcnt == 1u) ||
                    (mcnt == 0u && (pm.join_kind == TENZZA_JOIN_LEFT || pm.join_kind == TENZZA_JOIN_FULL ||
                                    pm.join_kind == TENZZA_JOIN_ANTI || pm.join_kind == TENZZA_JOIN_SINGLE))) {
                    const int32_t rids[2] = {(mcnt == 1u) ? first_b : -1, static_cast<int32_t>(prow)};
                    AccumulateZeroMatRow(pm.agg, rids, &zm_pre);
                    ++my_out_cnt;
                }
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
            s_pass[threadIdx.x] = keep ? 1u : 0u;
            __syncthreads();
            if (threadIdx.x < 32u) {
                const uint32_t base_t = threadIdx.x << 3u;
                uint32_t b = 0u;
                #pragma unroll
                for (uint32_t k = 0u; k < 8u; ++k) {
                    b |= static_cast<uint32_t>(s_pass[base_t + k]) << k;
                }
                s_packed[threadIdx.x] = static_cast<uint8_t>(b);
            }
            __syncthreads();
            if (threadIdx.x < 4u) {
                const uint64_t w_idx = (bb >> 6u) + static_cast<uint64_t>(threadIdx.x);
                if (w_idx < BitWords(pm.probe_rows)) {
                    const uint32_t base_b = threadIdx.x << 3u;
                    uint64_t word = 0ULL;
                    #pragma unroll
                    for (uint32_t k = 0u; k < 8u; ++k) {
                        word |= static_cast<uint64_t>(s_packed[base_b + k]) << (k << 3u);
                    }
                    pm.bitmask_out[w_idx] = word;
                    my_out_cnt += static_cast<uint64_t>(__popcll(static_cast<U64>(word)));
                }
            }
            __syncthreads();
        } else if constexpr (!kZeroMat) {
            if (pm.join_kind == TENZZA_JOIN_MARK) {
                if (mark_valid_bits_out != nullptr && pm.prow_map == nullptr) {
#if defined(TENZZA_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                    const uint32_t wmask = __ballot_sync(0xFFFFFFFFu, mark_valid);
                    if ((threadIdx.x & 31u) == 0u) s_mark_w32[threadIdx.x >> 5u] = wmask;
                    __syncthreads();
                    if (threadIdx.x < 4u) {
                        const uint64_t w_idx = (bb >> 6u) + static_cast<uint64_t>(threadIdx.x);
                        if (w_idx < BitWords(pm.probe_rows)) {
                            const uint64_t lo = static_cast<uint64_t>(s_mark_w32[threadIdx.x * 2u]);
                            const uint64_t hi = static_cast<uint64_t>(s_mark_w32[threadIdx.x * 2u + 1u]);
                            mark_valid_bits_out[w_idx] = lo | (hi << 32u);
                        }
                    }
                    __syncthreads();
#else
                    s_pass[threadIdx.x] = mark_valid ? 1u : 0u;
                    __syncthreads();
                    if (threadIdx.x < 32u) {
                        const uint32_t base_t = threadIdx.x << 3u;
                        uint32_t b = 0u;
                        #pragma unroll
                        for (uint32_t k = 0u; k < 8u; ++k) {
                            b |= static_cast<uint32_t>(s_pass[base_t + k]) << k;
                        }
                        s_packed[threadIdx.x] = static_cast<uint8_t>(b);
                    }
                    __syncthreads();
                    if (threadIdx.x < 4u) {
                        const uint64_t w_idx = (bb >> 6u) + static_cast<uint64_t>(threadIdx.x);
                        if (w_idx < BitWords(pm.probe_rows)) {
                            const uint32_t base_b = threadIdx.x << 3u;
                            uint64_t word = 0ULL;
                            #pragma unroll
                            for (uint32_t k = 0u; k < 8u; ++k) {
                                word |= static_cast<uint64_t>(s_packed[base_b + k]) << (k << 3u);
                            }
                            mark_valid_bits_out[w_idx] = word;
                        }
                    }
                    __syncthreads();
#endif
                }
            } else {
                uint32_t bt = 0u;
                const uint32_t mo = BlockExclScan256(emit, s_scan, bt);
                if (threadIdx.x == 0u) s_base = bt ? static_cast<uint64_t>(atomicAdd(pm.write_pos, bt)) : 0ULL;
                __syncthreads();
                if (emit == 1u && s_base + mo < pm.max_out_cap) {
                    pm.p_out[s_base + mo] = static_cast<int32_t>(prow);
                    if (pm.b_out) pm.b_out[s_base + mo] = (pm.join_kind == TENZZA_JOIN_ANTI) ? -1 : first_b;
                } else if constexpr (!kDedup) {
                    if (emit > 1u) {
                        uint64_t d = s_base + mo;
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
                __syncthreads();
            }
        }
    }
    if constexpr (kZeroMat) {
        zm_pre.Flush(pm.agg);
    }
    if constexpr (kZeroMat || kBitmaskOut) {
        const uint64_t bm = BlockReduceSum256U64(my_out_cnt, s_pruned);
        if (threadIdx.x == 0u && bm > 0ULL) atomicAdd(pm.write_pos, static_cast<U64>(bm));
    }
    if (pm.bloom.enabled && pm.bloom_pruned) {
        const uint64_t bp = BlockReduceSum256U64(my_pruned_cnt, s_pruned);
        if (threadIdx.x == 0u && bp > 0ULL) atomicAdd(pm.bloom_pruned, static_cast<U64>(bp));
    }
}


template <bool kZeroMat>
__global__ void UnmatchedBuildKernel(const uint32_t *bm, uint64_t brows, uint64_t cap,
                                     int32_t *po, int32_t *bo, U64 *wp, ZeroMatAggCtxDev agg) {
    __shared__ uint32_t s_scan[kZeroMat ? 1u : kBlockScanSmemLen]; __shared__ uint64_t s_base;
    __shared__ uint64_t s_red[kZeroMat ? kBlockThreads : 1u];
    __shared__ alignas(16) uint8_t s_zm_raw[kZeroMat ? kZeroMatSmemCacheBytesJ2 : 16u];
    ZeroMatBlockPreAgg zm_pre{};
    if constexpr (kZeroMat) zm_pre.Init(agg, s_zm_raw, kZeroMatSmemCacheBytesJ2);
    uint64_t my_cnt = 0ULL;
    const uint64_t alim = ((brows + kBlockThreads - 1ULL) / kBlockThreads) * kBlockThreads;
    for (uint64_t bb = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; bb < alim;
         bb += static_cast<uint64_t>(gridDim.x) * kBlockThreads) {
        const uint64_t b = bb + threadIdx.x;
        const bool um = (b < brows) && (((bm[b >> 5u] >> (b & 31u)) & 1u) == 0u);
        if constexpr (kZeroMat) {
            if (um) { const int32_t rids[2] = {static_cast<int32_t>(b), -1}; AccumulateZeroMatRow(agg, rids, &zm_pre); ++my_cnt; }
        } else {
            uint32_t bt = 0u;
            const uint32_t mo = BlockExclScan256(um ? 1u : 0u, s_scan, bt);
            if (threadIdx.x == 0u) s_base = bt ? static_cast<uint64_t>(atomicAdd(wp, bt)) : 0ULL;
            __syncthreads();
            if (um && s_base + mo < cap) { po[s_base + mo] = -1; bo[s_base + mo] = static_cast<int32_t>(b); }
            __syncthreads();
        }
    }
    if constexpr (kZeroMat) {
        zm_pre.Flush(agg);
        const uint64_t bm_tot = BlockReduceSum256U64(my_cnt, s_red);
        if (threadIdx.x == 0u && bm_tot > 0ULL) atomicAdd(wp, static_cast<U64>(bm_tot));
    }
}
template <bool kZeroMat>
__global__ void AllUnmatchedSideKernel(uint64_t n, bool is_probe, const uint64_t *fmask,
                                       uint64_t max_cap, int32_t *po, int32_t *bo, U64 *wp,
                                       ZeroMatAggCtxDev agg) {
    __shared__ uint32_t s_scan[kZeroMat ? 1u : kBlockScanSmemLen];
    __shared__ uint64_t s_red[kZeroMat ? kBlockThreads : 1u];
    __shared__ uint64_t s_base;
    __shared__ alignas(16) uint8_t s_zm_raw[kZeroMat ? kZeroMatSmemCacheBytesJ2 : 16u];
    ZeroMatBlockPreAgg zm_pre{};
    if constexpr (kZeroMat) zm_pre.Init(agg, s_zm_raw, kZeroMatSmemCacheBytesJ2);
    const uint64_t *eff_mask = kZeroMat ? (is_probe ? agg.global_fmask : nullptr) : fmask;
    uint64_t my_cnt = 0ULL;
    const uint64_t alim = ((n + kBlockThreads - 1ULL) / kBlockThreads) * kBlockThreads;
    for (uint64_t bb = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; bb < alim;
         bb += static_cast<uint64_t>(gridDim.x) * kBlockThreads) {
        const uint64_t i = bb + threadIdx.x;
        const bool alive = (i < n) && (eff_mask == nullptr || RowIsValid(eff_mask, i));
        const int32_t bi = is_probe ? -1 : static_cast<int32_t>(i);
        const int32_t pi = is_probe ? static_cast<int32_t>(i) : -1;
        if constexpr (kZeroMat) {
            if (alive) {
                const int32_t rids[2] = {bi, pi};
                AccumulateZeroMatRow(agg, rids, &zm_pre);
                ++my_cnt;
            }
        } else if (eff_mask == nullptr) {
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
    if constexpr (kZeroMat) {
        zm_pre.Flush(agg);
        const uint64_t tot = BlockReduceSum256U64(my_cnt, s_red);
        if (threadIdx.x == 0u && tot > 0ULL) atomicAdd(wp, static_cast<U64>(tot));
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

template <bool kZeroMat>
__global__ void ChainedStarProbeKernel(const ChainedStageDev *stages, uint32_t nstages,
                                       uint64_t probe_rows, const MultiTableColDev *cols,
                                       uint64_t max_cap, int32_t *po, int32_t *bo, U64 *wp,
                                       U64 *bpruned, uint32_t *serr, uint32_t *ovf, ZeroMatAggCtxDev agg,
                                       const volatile uint32_t *d_abort_flag = nullptr) {
    __shared__ uint64_t s_p[kBlockThreads];
    __shared__ uint32_t s_aborted;
    __shared__ alignas(16) uint8_t s_zm_raw[kZeroMat ? kZeroMatSmemCacheBytesJ2 : 16u];
    ZeroMatBlockPreAgg zm_pre{};
    if constexpr (kZeroMat) {
        zm_pre.Init(agg, s_zm_raw, kZeroMatSmemCacheBytesJ2);
    }
    const uint64_t alim = ((probe_rows + kBlockThreads - 1ULL) / kBlockThreads) * kBlockThreads;
    uint64_t my_zm_matches = 0ULL;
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
        bool row_active = (prow < probe_rows);
        if constexpr (kZeroMat) {
            if (row_active && agg.global_fmask != nullptr && !RowIsValid(agg.global_fmask, prow)) {
                row_active = false;
            }
        }
        if (row_active) {
            int32_t rids[kMaxTablesInChain];
            for (uint32_t i = 0u; i < kMaxTablesInChain; ++i) rids[i] = -1;
            rids[nstages] = static_cast<int32_t>(prow);
            uint32_t hd[kMaxChainStages], sn[kMaxChainStages], cu[kMaxChainStages], mc[kMaxChainStages];
            uint8_t ent[kMaxChainStages]{};
            auto emit_leaf = [&]() {
                if constexpr (kZeroMat) {
                    AccumulateZeroMatRow(agg, rids, &zm_pre);
                    ++my_zm_matches;
                } else {
                    const uint64_t d = static_cast<uint64_t>(atomicAdd(wp, 1ULL));
                    if (d < max_cap) { po[d] = static_cast<int32_t>(prow); bo[d] = rids[nstages - 1u]; }
                }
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
    if constexpr (kZeroMat) {
        zm_pre.Flush(agg);
        const uint64_t bm = BlockReduceSum256U64(my_zm_matches, s_p);
        if (threadIdx.x == 0u && bm > 0ULL) atomicAdd(wp, static_cast<U64>(bm));
    }
    if (bpruned) {
        const uint64_t bp = BlockReduceSum256U64(my_pruned_cnt, s_p);
        if (threadIdx.x == 0u && bp > 0ULL) atomicAdd(bpruned, static_cast<U64>(bp));
    }
}

int32_t FinishCorePostProbe(const TenzzaJoinPlanDesc *plan, uint64_t brows, uint64_t prows, uint64_t max_cap,
                            bool track_b, bool need_mvb, const uint32_t *d_bm, const uint8_t *d_mvb,
                            uint32_t *d_u32, U64 *d_u64, const PreparedZeroMatHost &za,
                            const ZeroMatAggCtxDev &agg, TenzzaJoinResultDesc *res, BumpAlloc &ba, hipStream_t st) {
    if (track_b) {
        if (za.enabled) UnmatchedBuildKernel<true><<<GridFor(brows), kBlockThreads, 0, st>>>(d_bm, brows, max_cap, nullptr, nullptr, d_u64, agg);
        else UnmatchedBuildKernel<false><<<GridFor(brows), kBlockThreads, 0, st>>>(d_bm, brows, max_cap, res->d_probe_row_ids_out, res->d_build_row_ids_out, d_u64, agg);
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
    TENZZA_HJ_CHK(!za.enabled && !bitmask_out && plan->join_kind != TENZZA_JOIN_MARK && res->out_match_count > max_cap,
                TENZZA_JOIN_ERR_BUFFER_TOO_SMALL);
    return za.enabled ? FinalizeZeroMatHost(za, agg, res->chained_agg_result_or_null, ba, st) : TENZZA_JOIN_OK;
}

inline const uint64_t *ResolveProbeFilterMask(const TenzzaJoinPlanDesc *plan,
                                              const TenzzaJoinResultDesc *res) {
    if ((plan->plan_flags & TENZZA_JOIN_PLAN_FLAG_PROBE_FILTER_MASK) == 0u) return nullptr;
    return (plan->join_kind == TENZZA_JOIN_MARK)
               ? reinterpret_cast<const uint64_t *>(res->d_probe_row_ids_out)
               : res->d_mark_valid_bits_out;
}

int32_t RunEmptyCoreJoin(int32_t variant, const TenzzaJoinPlanDesc *plan, uint64_t brows, uint64_t prows,
                         uint64_t max_cap, const std::vector<MultiTableColDev> &hcols,
                         PreparedZeroMatHost &za, TenzzaJoinResultDesc *res, int32_t dev) {
    res->executed_variant = variant;
    const int32_t jk = plan->join_kind;
    const bool bitmask_out = (plan->plan_flags & TENZZA_JOIN_PLAN_FLAG_BITMASK_OUT) != 0u;
    const uint64_t *probe_fmask = ResolveProbeFilterMask(plan, res);
    uint64_t *out_bitmask = bitmask_out ? res->d_mark_valid_bits_out : nullptr;
    size_t need = kScratchAlign * 5u;
    TENZZA_HJ_CHK(!AddAligned(need, hcols.size(), sizeof(MultiTableColDev)) || !AddZeroMatScratch(za, need), TENZZA_JOIN_ERR_DEVICE_ALLOC);
    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneFor(need), need, dev);
    TENZZA_HJ_CHK(!sc || !sc.Ensure(need, kScratchAlign, dev), TENZZA_JOIN_ERR_DEVICE_ALLOC);
    hipStream_t st = sc.stream(); StreamSyncGuard guard(st);
    TENZZA_HJ_CHK(!fence.Wait(st), TENZZA_JOIN_ERR_KERNEL_LAUNCH);
    guard.dirty = true;
    BumpAlloc ba(sc.d_base(), sc.d_cap());
    auto *d_cols = hcols.empty() ? nullptr : ba.Alloc<MultiTableColDev>(hcols.size());
    auto *d_ovf = ba.Alloc<uint32_t>(1u);
    auto *d_cnt = ba.Alloc<U64>(1u);
    TENZZA_HJ_CHK((!hcols.empty() && !d_cols) || !d_ovf || !d_cnt, TENZZA_JOIN_ERR_DEVICE_ALLOC);
    TENZZA_HJ_CHK(!H2DAsync(d_cols, hcols.data(), hcols.size(), st) || !ZeroAsync(d_ovf, 1u, st) ||
                !ZeroAsync(d_cnt, 1u, st), TENZZA_JOIN_ERR_KERNEL_LAUNCH);
    ZeroMatAggCtxDev agg{};
    const int32_t zrc = SetupZeroMatDevice(za, d_cols, d_ovf, ba, st, agg);
    if (zrc != TENZZA_JOIN_OK) return zrc;

    bool read_d_cnt = false;
    auto emit_side = [&](uint64_t cnt, bool is_probe) -> int32_t {
        if (za.enabled) {
            AllUnmatchedSideKernel<true><<<GridFor(cnt), kBlockThreads, 0, st>>>(
                cnt, is_probe, nullptr, 0ULL, nullptr, nullptr, d_cnt, agg);
            read_d_cnt = true;
        } else {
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
            AllUnmatchedSideKernel<false><<<GridFor(cnt), kBlockThreads, 0, st>>>(
                cnt, is_probe, fm, max_cap, res->d_probe_row_ids_out, res->d_build_row_ids_out, d_cnt, agg);
        }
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
    uint32_t hovf = 0u;
    U64 hcnt = 0ULL;
    TENZZA_HJ_CHK(HipFail(hipGetLastError()) ||
                HipFail(hipMemcpyAsync(&hovf, d_ovf, sizeof(uint32_t), hipMemcpyDeviceToHost, st)) ||
                (read_d_cnt && HipFail(hipMemcpyAsync(&hcnt, d_cnt, sizeof(U64), hipMemcpyDeviceToHost, st))) ||
                HipFail(hipStreamSynchronize(st)), TENZZA_JOIN_ERR_KERNEL_LAUNCH);
    if (read_d_cnt) res->out_match_count = static_cast<uint64_t>(hcnt);
    TENZZA_HJ_CHK(hovf != 0u, TENZZA_JOIN_ERR_EXPR_OVERFLOW);
    TENZZA_HJ_CHK(!za.enabled && !bitmask_out && jk != TENZZA_JOIN_MARK && res->out_match_count > max_cap,
                TENZZA_JOIN_ERR_BUFFER_TOO_SMALL);
    const int32_t frc = za.enabled ? FinalizeZeroMatHost(za, agg, res->chained_agg_result_or_null, ba, st) : TENZZA_JOIN_OK;
    guard.dirty = frc != TENZZA_JOIN_OK;
    return frc;
}

#include "ops/join/join_probe_reduce.hpp"

int32_t ExecuteCoreJ1J2J3(int32_t variant, const TenzzaJoinPlanDesc *plan, uint64_t brows, uint64_t prows,
                          uint64_t max_cap, const std::vector<JoinKeyColumnDevice> &hb,
                          const std::vector<JoinKeyColumnDevice> &hp, const std::vector<uint8_t> &tail_ops,
                          const InlineExprBundle *hres,
                          const std::vector<MultiTableColDev> &hcols, PreparedZeroMatHost &za,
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
    uint8_t dict_pp_mode = 0u;
    uint32_t dict_pp_len = 0u;
    if (!is_j3 && single_varchar_host && brows <= 65536ULL && tail_count == 0u && prows >= 4096ULL) {
        const auto &ps = hp[0].str;
        if (ps.encoding_kind == 1u && ps.dict_cardinality > 0u && ps.dict_cardinality <= 2097152u) {
            dict_pp_mode = 1u; dict_pp_len = ps.dict_cardinality + 1u;
        } else if (ps.encoding_kind == 4u && ps.flex.kind == 2 &&
                   ps.flex.dict_num_unique > 0u && ps.flex.dict_num_unique <= 2097152u) {
            dict_pp_mode = 2u; dict_pp_len = ps.flex.dict_num_unique + 1u;
        } else if (ps.encoding_kind == 5u && ps.dict_cardinality > 0u && ps.dict_cardinality <= 2097152u) {
            dict_pp_mode = 3u; dict_pp_len = ps.dict_cardinality;
        } else if (ps.encoding_kind == 4u && ps.flex.kind == 1 && ps.flex.vn.num_segs > 0u &&
                   ps.flex.vn.num_segs <= 8192u && prows >= 16384ULL) {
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
    const uint64_t ht_cap = is_j3 ? 0ULL : (dir_bkt ? static_cast<uint64_t>(kJ1SmemSlots) : NextPow2(brows * 2ULL));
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
    size_t need = kScratchAlign * 16u;
    TENZZA_HJ_CHK(!AddCoreKeyRegions(need, plan->num_keys) ||
                (tail_count && !AddAligned(need, tail_count, sizeof(uint8_t))) ||
                (track_b && !AddAligned(need, bbw, sizeof(uint32_t))) ||
                (hres && !AddAligned(need, 1u, sizeof(InlineExprBundle))) ||
                !AddAligned(need, hcols.size(), sizeof(MultiTableColDev)) ||
                (need_mvb && !AddAligned(need, prows, 1u)) ||
                (want_svf && !AddAligned(need, 1u, sizeof(SmallVarcharBuildFilter))) ||
                (want_build_german && !AddAligned(need, brows, sizeof(tenzza::string::german::TenzzaGermanStr16))) ||
                (use_inline_anti_bloom && !AddAligned(need, static_cast<size_t>(anti_bl_blocks * kBloomBlockWords), sizeof(uint32_t))) ||
                !AddZeroMatScratch(za, need),
                TENZZA_JOIN_ERR_DEVICE_ALLOC);
    if (!is_j3) {
        TENZZA_HJ_CHK(!AddAligned(need, ht_cap, sizeof(JoinHashSlot16)) ||
                    (!dedup_build && !AddAligned(need, brows, sizeof(uint32_t))) ||
                    (dir_bkt && !AddAligned(need, brows, sizeof(uint64_t))),
                    TENZZA_JOIN_ERR_DEVICE_ALLOC);
    } else {
        const auto &prof = tenzza::runtime::hw::GetGpuDeviceProfile(dev);
        const uint64_t avg_part_slots = J3PartSlotsFor((brows + nparts - 1ULL) / nparts);
        const size_t wave_hint = static_cast<size_t>(std::min<uint64_t>(
            std::max<uint64_t>(avg_part_slots * sizeof(J3ChainSlot8) * 4ULL, prof.L2PartitionTargetBytes()),
            static_cast<uint64_t>(brows) * 16ULL + (16ULL << 20)));
        size_t phase1_tmp = 0u;
        TENZZA_HJ_CHK(!AddAligned(phase1_tmp, max_hist_n, sizeof(uint32_t)) ||
                    !AddAligned(phase1_tmp, max_hist_n, sizeof(uint32_t)) ||
                    !AddAligned(phase1_tmp, nparts + 1u, sizeof(uint32_t)) ||
                    !AddAligned(phase1_tmp, nparts + 1u, sizeof(uint32_t)) ||
                    !AddAligned(phase1_tmp, scan_tb, 1u) ||
                    (j3_cache_hashes &&
                     !AddAligned(phase1_tmp, static_cast<size_t>(std::max(brows, prows)), sizeof(uint64_t))),
                    TENZZA_JOIN_ERR_DEVICE_ALLOC);
        TENZZA_HJ_CHK(!AddAligned(need, brows, sizeof(J3PartEntry)) ||
                    !AddAligned(need, prows, sizeof(J3PartEntry)) ||
                    (j3_need_inactive && !AddAligned(need, prows, 1u)) ||
                    !AddAligned(need, nparts, sizeof(J3WavePartDesc)) ||
                    (j3_need_inactive && !AddAligned(need, 1u, sizeof(uint32_t))) ||
                    !AddAligned(need, std::max(phase1_tmp, wave_hint), 1u),
                    TENZZA_JOIN_ERR_DEVICE_ALLOC);
    }

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneFor(need), need, dev);
    TENZZA_HJ_CHK(!sc, TENZZA_JOIN_ERR_DEVICE_ALLOC);
    const size_t base_need = need;
    auto reduction = (tail_count || is_j3 || bitmask_out || has_probe_fmask || dedup_build) ? ProbeReduction{} :
        PlanProbeReduction(variant, *plan, *res, za, hcols, hb, brows, prows, ht_cap,
                           JoinLimitsForDevice(dev), dev, sc.d_cap(), need);
    // Optional growth may race another user of the device. Re-establish the
    // original workspace and run ordinary exact probing if it is unavailable.
    if (need > sc.d_cap() && !sc.Ensure(need, kScratchAlign, dev)) {
        reduction = {};
        need = base_need;
    }
    TENZZA_HJ_CHK(!sc.Ensure(need, kScratchAlign, dev), TENZZA_JOIN_ERR_DEVICE_ALLOC);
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
    ZeroMatAggCtxDev agg{};
    const int32_t zrc = SetupZeroMatDevice(za, d_cols, d_u32 + 3u, ba, st, agg);
    if (zrc != TENZZA_JOIN_OK) return zrc;

    CoreProbeParams pm{d_bk, d_pk, plan->num_keys - tail_count, tail_count ? 0u : plan->is_not_distinct_from_mask, plan->join_kind,
                       brows, prows, 0ULL, max_cap, nullptr, nullptr, nullptr, d_bm, d_u32,
                       MakeBloomDev(plan->bloom_pushdown_or_null), d_re, d_cols, nullptr, nullptr,
                       res->d_probe_row_ids_out, res->d_build_row_ids_out, res->d_mark_values_out,
                       d_mvb, d_u64, d_u64 + 1u, d_u32 + 2u, d_u32 + 3u, agg, d_tail_ops, tail_count,
                       probe_fmask, out_bitmask, tenzza::runtime::GetActiveThreadCancelFlag()};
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
        auto *d_sl = ba.Alloc<JoinHashSlot16>(ht_cap);
        auto *d_dn = dedup_build ? nullptr : ba.Alloc<uint32_t>(brows);
        auto *d_dh = dir_bkt ? ba.Alloc<uint64_t>(brows) : nullptr;
        TENZZA_HJ_CHK(!d_sl || (!dedup_build && !d_dn) || (dir_bkt && !d_dh), TENZZA_JOIN_ERR_DEVICE_ALLOC);
        const int32_t brc = LaunchBuildHashTableAsync(
            d_bk, pm.nk, pm.ndf_mask, brows, ht_cap, dedup_build, dir_bkt,
            d_sl, d_dn, d_dh, d_u32, d_u32 + 1u, st);
        if (brc != TENZZA_JOIN_OK) return brc;
        pm.slots = d_sl; pm.cap_mask = ht_cap - 1ULL; pm.dup_next = d_dn; pm.dir_hashes = d_dh;

        if (want_svf) {
            BuildSmallVarcharFilterKernel<<<1u, kBlockThreads, 0, st>>>(d_bk, brows, d_svf);
            TENZZA_HJ_CHK(HipFail(hipGetLastError()), TENZZA_JOIN_ERR_KERNEL_LAUNCH);
        }
        VarcharDictPreprobeDesc dict_pp{};
        if (dict_pp_mode != 0u) {
            uint32_t *d_ld_pfx = nullptr;
            const uint64_t pp_entry_bytes = dedup_build ? 4ULL : 16ULL;
            if (dict_pp_mode == 4u) {
                const auto &vn = hp[0].str.flex.vn;
                const uint32_t max_pp_entries = 50331648u;
                d_ld_pfx = fb.Alloc<uint32_t>(static_cast<size_t>(vn.num_segs) + 1u);
                auto *d_tot = fb.Alloc<uint32_t>(1u);
                if (d_ld_pfx && d_tot) {
                    ScanVNativeLocalDictPrefixKernel<<<1u, 1u, 0, st>>>(
                        vn, max_pp_entries, d_ld_pfx, d_tot);
                    uint32_t h_tot = 0u;
                    if (!HipFail(hipGetLastError()) &&
                        !HipFail(hipMemcpyAsync(&h_tot, d_tot, sizeof(uint32_t), hipMemcpyDeviceToHost, st)) &&
                        !HipFail(hipStreamSynchronize(st)) &&
                        h_tot > 0u && h_tot <= max_pp_entries &&
                        (eff_free > 0ULL &&
                         static_cast<uint64_t>(h_tot) * pp_entry_bytes * 4ULL <= eff_free) &&
                        (plan->vram_budget_bytes == 0ULL ||
                         static_cast<uint64_t>(h_tot) * pp_entry_bytes * 4ULL <=
                             plan->vram_budget_bytes) &&
                        (h_tot <= 65536u || static_cast<uint64_t>(h_tot) * 2ULL < prows)) {
                        dict_pp_len = h_tot;
                    } else {
                        dict_pp_mode = 0u;
                    }
                } else {
                    dict_pp_mode = 0u;
                }
            }
            if (dict_pp_mode != 0u && dict_pp_len > 0u &&
                (eff_free == 0ULL ||
                 static_cast<uint64_t>(dict_pp_len) * pp_entry_bytes * 4ULL > eff_free)) {
                dict_pp_mode = 0u;
            }
            if (dict_pp_mode != 0u && dict_pp_len > 0u) {
                auto *d_dh_out = fb.Alloc<int32_t>(dict_pp_len);
                auto *d_ds_out = dedup_build ? nullptr : fb.Alloc<uint32_t>(dict_pp_len);
                auto *d_d64_out = dedup_build ? nullptr : fb.Alloc<uint64_t>(dict_pp_len);
                if (d_dh_out && (dedup_build || (d_ds_out && d_d64_out))) {
                    const uint32_t dg = GridFor(dict_pp_len);
                    if (dedup_build) {
                        PreprobeVarcharDictKernel<false, true><<<dg, kBlockThreads, 0, st>>>(
                            d_bk, d_pk, dict_pp_mode, dict_pp_len, d_ld_pfx, d_sl, pm.cap_mask,
                            d_dn, d_dh, d_svf, d_dh_out, d_ds_out, d_d64_out);
                    } else if (dir_bkt) {
                        PreprobeVarcharDictKernel<true, false><<<dg, kBlockThreads, 0, st>>>(
                            d_bk, d_pk, dict_pp_mode, dict_pp_len, d_ld_pfx, d_sl, pm.cap_mask,
                            d_dn, d_dh, d_svf, d_dh_out, d_ds_out, d_d64_out);
                    } else {
                        PreprobeVarcharDictKernel<false, false><<<dg, kBlockThreads, 0, st>>>(
                            d_bk, d_pk, dict_pp_mode, dict_pp_len, d_ld_pfx, d_sl, pm.cap_mask,
                            d_dn, d_dh, d_svf, d_dh_out, d_ds_out, d_d64_out);
                    }
                    TENZZA_HJ_CHK(HipFail(hipGetLastError()), TENZZA_JOIN_ERR_KERNEL_LAUNCH);
                    dict_pp.d_dict_head = d_dh_out;
                    dict_pp.d_dict_snext = d_ds_out;
                    dict_pp.d_dict_h64 = d_d64_out;
                    dict_pp.d_ld_prefix = d_ld_pfx;
                    dict_pp.dict_len = dict_pp_len;
                    dict_pp.dict_mode = dict_pp_mode;
                }
            }
        }
        uint64_t *mark_vbits_out =
            (plan->join_kind == TENZZA_JOIN_MARK) ? res->d_mark_valid_bits_out : nullptr;
        const auto &core_prof = tenzza::runtime::hw::GetGpuDeviceProfile(dev);
        const auto &core_lim = JoinLimitsForDevice(dev);
        const uint32_t persist_grid = std::max<uint32_t>(1u, core_prof.multiprocessor_count * 4u);
        const uint32_t pg = za.enabled ? std::min<uint32_t>(GridFor(prows), persist_grid) : GridFor(prows);
        const size_t ht_smem_bytes = use_smem ? static_cast<size_t>(ht_cap) * sizeof(JoinHashSlot16) : 0u;
        const size_t core_dyn_smem =
            ht_smem_bytes + (za.enabled ? static_cast<size_t>(use_smem ? kZeroMatSmemCacheBytesJ1 : kZeroMatSmemCacheBytesJ2) : 0u);

        bool can_fast_zm = false;
        if (!reduction.stripes && za.enabled && pm.nk == 1u && tail_count == 0u && !hres &&
            pm.ndf_mask == 0u && hb[0].is_not_distinct_from == 0u && hp[0].is_not_distinct_from == 0u &&
            IsFixed64JoinKeyDType(hb[0].dtype) && IsFixed64JoinKeyDType(hp[0].dtype) &&
            (plan->join_kind == TENZZA_JOIN_INNER || plan->join_kind == TENZZA_JOIN_SEMI ||
             plan->join_kind == TENZZA_JOIN_ANTI || plan->join_kind == TENZZA_JOIN_LEFT) &&
            za.nk <= 1u && za.na >= 1u && za.na <= 4u &&
            (za.nk == 0u || (za.keys[0].is_expr == 0u && IsFixed64JoinKeyDType(za.rkcols[0].dtype)))) {
            can_fast_zm = true;
            for (uint32_t a = 0u; a < za.na; ++a) {
                const auto &as = za.aggs[a];
                if (as.has_fmask != 0u) { can_fast_zm = false; break; }
                if (as.agg_op != TENZZA_AGG_OP_COUNT_STAR) {
                    if (as.in_dt == TENZZA_DTYPE_I128 || as.in_dt == TENZZA_DTYPE_VARCHAR) {
                        can_fast_zm = false; break;
                    }
                    if (as.has_expr != 0u && as.fast_expr_kind == kZmFastExprNone) {
                        can_fast_zm = false; break;
                    }
                }
            }
        }

        if (reduction.stripes) {
            const int32_t rc = RunProbeReduction(pm, reduction, use_smem, ba, st);
            if (rc != TENZZA_JOIN_OK) return rc;
        } else if (can_fast_zm) {
            const JoinFixedKeyView bkey0 = MakeJoinFixedKeyView(hb[0]);
            const JoinFixedKeyView pkey0 = MakeJoinFixedKeyView(hp[0]);
            const JoinFixedKeyView gkey0 =
                (za.nk == 1u) ? MakeJoinFixedKeyView(za.rkcols[0]) : JoinFixedKeyView{};
            const uint8_t gkey0_tbl = (za.nk == 1u) ? za.rktbl[0] : 0u;
            const uint8_t gkey0_same_as_probe =
                (za.nk == 1u && gkey0_tbl == 1u &&
                 za.rkcols[0].data == hp[0].data && za.rkcols[0].dtype == hp[0].dtype &&
                 za.rkcols[0].fixed_width == hp[0].fixed_width &&
                 za.rkcols[0].valid_bits == hp[0].valid_bits &&
                 za.rkcols[0].valid_u8 == hp[0].valid_u8 &&
                 za.rkcols[0].valid_is_u8 == hp[0].valid_is_u8) ? 1u : 0u;
            const uint32_t smem_cap = core_lim.shared_per_block ? core_lim.shared_per_block : 49152u;
            const uint32_t zm_off = Align16U32(static_cast<uint32_t>(ht_smem_bytes));
            uint32_t zm_slots = 0u;
            size_t fast_dyn_smem = 0u;
            if (za.nk == 1u) {
                const uint32_t max_avail = (smem_cap > zm_off + 256u) ? (smem_cap - zm_off - 256u) : 0u;
                const uint32_t pref_cap = use_smem ? 8192u : 12288u;
                const uint32_t budget = std::min(max_avail, pref_cap);
                for (uint32_t s = 128u; s >= 16u; s >>= 1u) {
                    if (ZeroMatFastSmemBytes(s, za.na) <= budget) { zm_slots = s; break; }
                }
                fast_dyn_smem = std::max<size_t>(
                    static_cast<size_t>(zm_off) + ZeroMatFastSmemBytes(zm_slots, za.na),
                    kBlockThreads * sizeof(uint64_t));
            } else {
                fast_dyn_smem = std::max<size_t>(ht_smem_bytes, kBlockThreads * 2u * sizeof(uint64_t));
            }
            const uint32_t fast_grid =
                std::min<uint32_t>(GridFor(prows), std::max<uint32_t>(1u, core_prof.multiprocessor_count * 8u));
            if (za.nk == 1u) {
                LaunchCoreProbeFastZeroMatGrouped(use_smem, dir_bkt, dedup_build, fast_grid,
                                                  fast_dyn_smem, st, pm, bkey0, pkey0, gkey0,
                                                  gkey0_tbl, gkey0_same_as_probe, zm_slots, zm_off);
            } else {
                LaunchCoreProbeFastZeroMatUngrouped(use_smem, dir_bkt, dedup_build, fast_grid,
                                                    fast_dyn_smem, st, pm, bkey0, pkey0, gkey0,
                                                    zm_off);
            }
        } else if (prows > 0ULL && !za.enabled && !bitmask_out && !dedup_build && !hres && tail_count == 0u &&
                   pm.nk == 1u && pm.ndf_mask == 0u && !pm.prow_map && !pm.brow_map &&
                   hb[0].is_not_distinct_from == 0u && hp[0].is_not_distinct_from == 0u &&
                   IsFixed64JoinKeyDType(hb[0].dtype) && hb[0].dtype == hp[0].dtype &&
                   (plan->join_kind == TENZZA_JOIN_INNER || plan->join_kind == TENZZA_JOIN_LEFT)) {
            const JoinFixedKeyView bkey0 = MakeJoinFixedKeyView(hb[0]), pkey0 = MakeJoinFixedKeyView(hp[0]);
            const uint32_t super_blocks = static_cast<uint32_t>((prows + 2047ULL) / 2048ULL);
            const uint32_t fast_pgrid = std::min<uint32_t>(std::max<uint32_t>(1u, super_blocks), std::max<uint32_t>(1u, core_prof.multiprocessor_count * 8u));
            LaunchCoreProbeFastPairs(use_smem, dir_bkt, fast_pgrid, ht_smem_bytes, st, pm, bkey0,
                                     pkey0);
        } else if (dedup_build) {
            const uint32_t pg_eff = (!za.enabled && !bitmask_out && prows <= 2048ULL) ? 1u : pg;
            if (use_smem) {
                if (za.enabled) CoreProbeKernel<true, false, true, false, true><<<pg, kBlockThreads, core_dyn_smem, st>>>(pm, d_svf, dict_pp, mark_vbits_out);
                else if (bitmask_out) CoreProbeKernel<true, false, true, true, false><<<pg, kBlockThreads, core_dyn_smem, st>>>(pm, d_svf, dict_pp, mark_vbits_out);
                else CoreProbeKernel<true, false, true, false, false><<<pg_eff, kBlockThreads, core_dyn_smem, st>>>(pm, d_svf, dict_pp, mark_vbits_out);
            } else {
                if (za.enabled) CoreProbeKernel<false, false, true, false, true><<<pg, kBlockThreads, core_dyn_smem, st>>>(pm, d_svf, dict_pp, mark_vbits_out);
                else if (bitmask_out) CoreProbeKernel<false, false, true, true, false><<<pg, kBlockThreads, core_dyn_smem, st>>>(pm, d_svf, dict_pp, mark_vbits_out);
                else CoreProbeKernel<false, false, true, false, false><<<pg_eff, kBlockThreads, core_dyn_smem, st>>>(pm, d_svf, dict_pp, mark_vbits_out);
            }
        } else if (use_smem && dir_bkt) {
            const uint32_t pg_eff = (!za.enabled && !bitmask_out && prows <= 2048ULL) ? 1u : pg;
            if (za.enabled) CoreProbeKernel<true, true, false, false, true><<<pg, kBlockThreads, core_dyn_smem, st>>>(pm, d_svf, dict_pp, mark_vbits_out);
            else if (bitmask_out) CoreProbeKernel<true, true, false, true, false><<<pg, kBlockThreads, core_dyn_smem, st>>>(pm, d_svf, dict_pp, mark_vbits_out);
            else CoreProbeKernel<true, true, false, false, false><<<pg_eff, kBlockThreads, core_dyn_smem, st>>>(pm, d_svf, dict_pp, mark_vbits_out);
        } else if (use_smem) {
            const uint32_t pg_eff = (!za.enabled && !bitmask_out && prows <= 2048ULL) ? 1u : pg;
            if (za.enabled) CoreProbeKernel<true, false, false, false, true><<<pg, kBlockThreads, core_dyn_smem, st>>>(pm, d_svf, dict_pp, mark_vbits_out);
            else if (bitmask_out) CoreProbeKernel<true, false, false, true, false><<<pg, kBlockThreads, core_dyn_smem, st>>>(pm, d_svf, dict_pp, mark_vbits_out);
            else CoreProbeKernel<true, false, false, false, false><<<pg_eff, kBlockThreads, core_dyn_smem, st>>>(pm, d_svf, dict_pp, mark_vbits_out);
        } else {
            const uint32_t pg_eff = (!za.enabled && !bitmask_out && prows <= 2048ULL) ? 1u : pg;
            if (za.enabled) CoreProbeKernel<false, false, false, false, true><<<pg, kBlockThreads, core_dyn_smem, st>>>(pm, d_svf, dict_pp, mark_vbits_out);
            else if (bitmask_out) CoreProbeKernel<false, false, false, true, false><<<pg, kBlockThreads, core_dyn_smem, st>>>(pm, d_svf, dict_pp, mark_vbits_out);
            else CoreProbeKernel<false, false, false, false, false><<<pg_eff, kBlockThreads, core_dyn_smem, st>>>(pm, d_svf, dict_pp, mark_vbits_out);
        }
    } else {
        const int32_t j3rc = ExecuteCoreJ3Partitioned(
            plan, brows, prows, dedup_build, bitmask_out, za.enabled, j3_need_inactive,
            j3_cache_hashes, pbits, b_hist_blks, p_hist_blks, scan_tb, za, pm, d_u32, d_u64,
            ba, fb, st, dev);
        if (j3rc != TENZZA_JOIN_OK) return j3rc;
    }
    const int32_t frc = FinishCorePostProbe(plan, brows, prows, max_cap, track_b, need_mvb, d_bm, d_mvb, d_u32, d_u64, za, agg, res, ba, st);
    guard.dirty = frc != TENZZA_JOIN_OK;
    return frc;
}

} // namespace

size_t ZeroMatFinalizeReserveBytes(const PreparedZeroMatHost &z) {
    if (!z.enabled) return 0u;
    size_t sb = 0u;
    (void)tenzza::runtime::prim::ExclusiveSum(nullptr, sb, static_cast<const uint32_t *>(nullptr),
                                      static_cast<uint32_t *>(nullptr), static_cast<size_t>(z.gcap) + 1u, nullptr);
    size_t res = 0u;
    (void)AddAligned(res, 1u, sizeof(U64));
    (void)AddAligned(res, z.gcap + 1ULL, sizeof(uint32_t));
    (void)AddAligned(res, std::max<size_t>(4096u, sb), 1u);
    return res;
}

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
    if (plan->residual_expr_or_null || plan->enable_zero_mat_agg_sink) {
        TENZZA_HJ_CHK(build_table->num_cols > UINT32_MAX - probe_table->num_cols,
                    TENZZA_JOIN_ERR_UNSUPPORTED);
        std::vector<uint8_t> ref_mask(
            static_cast<size_t>(build_table->num_cols) + static_cast<size_t>(probe_table->num_cols), 0u);
        MarkExprReferencedCols(plan->residual_expr_or_null, ref_mask);
        if (plan->enable_zero_mat_agg_sink != 0u) {
            MarkAggReferencedCols(plan->chained_agg_plan_or_null, ref_mask);
        }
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
    PreparedZeroMatHost za;
    const int32_t zrc = PrepareZeroMatHost(plan, result_inout, cflat, ctbl, 2u, temp_pool, za);
    if (zrc != TENZZA_JOIN_OK) return zrc;

    const uint64_t max_cap = plan->max_output_pairs ? std::min(plan->max_output_pairs, result_inout->capacity_pairs) : result_inout->capacity_pairs;
    if (!za.enabled && !bitmask_out) {
        TENZZA_HJ_CHK(plan->join_kind == TENZZA_JOIN_MARK && probe_table->row_count > 0ULL && !result_inout->d_mark_values_out, TENZZA_JOIN_ERR_INVALID_ARG);
        const bool need_b_out = (plan->join_kind != TENZZA_JOIN_SEMI && plan->join_kind != TENZZA_JOIN_ANTI);
        TENZZA_HJ_CHK(plan->join_kind != TENZZA_JOIN_MARK && max_cap > 0ULL &&
                    (!result_inout->d_probe_row_ids_out || (need_b_out && !result_inout->d_build_row_ids_out)),
                    TENZZA_JOIN_ERR_INVALID_ARG);
    }
    const bool za_count_star_only = [&]() {
        if (!za.enabled || za.nk != 0u || za.na == 0u) return false;
        for (uint32_t a = 0u; a < za.na; ++a) {
            if (za.aggs[a].agg_op != TENZZA_AGG_OP_COUNT_STAR || za.aggs[a].has_fmask != 0u) {
                return false;
            }
        }
        return true;
    }();
    if (plan->variant_hint == TENZZA_JOIN_VARIANT_AUTO && (!za.enabled || za_count_star_only) &&
        !hres_p && tail_ops.empty() && build_table->row_count >= 4096ULL &&
        probe_table->row_count > 0ULL) {
        const uint64_t *dedup_fmask =
            za.enabled ? za.gfmask : ResolveProbeFilterMask(plan, result_inout);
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
               ? RunEmptyCoreJoin(variant, plan, build_table->row_count, probe_table->row_count, max_cap, hcols, za, result_inout, device_id)
               : ExecuteCoreJ1J2J3(variant, plan, build_table->row_count, probe_table->row_count, max_cap,
                                   hb, hp, tail_ops, hres_p, hcols, za, result_inout, device_id);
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
            TENZZA_HJ_CHK(sjk != TENZZA_JOIN_INNER && sjk != TENZZA_JOIN_SEMI &&
                        sjk != TENZZA_JOIN_ANTI && sjk != TENZZA_JOIN_LEFT,
                        TENZZA_JOIN_ERR_UNSUPPORTED);
        }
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
    if (agg_sp->enable_zero_mat_agg_sink != 0u) {
        MarkAggReferencedCols(agg_sp->chained_agg_plan_or_null, ref_mask);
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
    PreparedZeroMatHost za;
    const int32_t zrc = PrepareZeroMatHost(agg_sp, result_inout, cflat, ctbl, num_build_tables + 1u, temp_pool, za);
    if (zrc != TENZZA_JOIN_OK) return zrc;
    const uint64_t max_cap = agg_sp->max_output_pairs ? std::min(agg_sp->max_output_pairs, result_inout->capacity_pairs) : result_inout->capacity_pairs;
    TENZZA_HJ_CHK(!za.enabled && max_cap > 0ULL && (!result_inout->d_probe_row_ids_out || !result_inout->d_build_row_ids_out), TENZZA_JOIN_ERR_INVALID_ARG);

    bool any_empty_inner = (probe_table->row_count == 0ULL);
    if (za.enabled && !any_empty_inner) {
        for (uint32_t s = 0u; s < num_build_tables; ++s) {
            const int32_t sjk = stage_plans[s].join_kind;
            if (build_tables[s].row_count == 0ULL &&
                (sjk == TENZZA_JOIN_INNER || sjk == TENZZA_JOIN_SEMI)) {
                any_empty_inner = true;
                break;
            }
        }
    }
    if (za.enabled && any_empty_inner) {
        size_t need_empty = kScratchAlign * 4u;
        TENZZA_HJ_CHK(!AddAligned(need_empty, hcols.size(), sizeof(MultiTableColDev)) ||
                    !AddZeroMatScratch(za, need_empty), TENZZA_JOIN_ERR_DEVICE_ALLOC);
        DefaultStreamFence fence;
        auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneFor(need_empty), need_empty, device_id);
        TENZZA_HJ_CHK(!sc || !sc.Ensure(need_empty, kScratchAlign, device_id), TENZZA_JOIN_ERR_DEVICE_ALLOC);
        hipStream_t st = sc.stream(); StreamSyncGuard guard(st);
        TENZZA_HJ_CHK(!fence.Wait(st), TENZZA_JOIN_ERR_KERNEL_LAUNCH);
        guard.dirty = true;
        BumpAlloc ba(sc.d_base(), sc.d_cap());
        auto *d_cols = hcols.empty() ? nullptr : ba.Alloc<MultiTableColDev>(hcols.size());
        auto *d_ovf = ba.Alloc<uint32_t>(1u);
        TENZZA_HJ_CHK((!hcols.empty() && !d_cols) || !d_ovf, TENZZA_JOIN_ERR_DEVICE_ALLOC);
        TENZZA_HJ_CHK(!H2DAsync(d_cols, hcols.data(), hcols.size(), st) || !ZeroAsync(d_ovf, 1u, st),
                    TENZZA_JOIN_ERR_KERNEL_LAUNCH);
        ZeroMatAggCtxDev agg{};
        const int32_t szrc = SetupZeroMatDevice(za, d_cols, d_ovf, ba, st, agg);
        if (szrc != TENZZA_JOIN_OK) return szrc;
        const int32_t frc = FinalizeZeroMatHost(za, agg, result_inout->chained_agg_result_or_null, ba, st);
        guard.dirty = frc != TENZZA_JOIN_OK;
        if (!guard.dirty) temp_pool.preparing = false;
        return frc;
    }

    std::vector<uint64_t> hcaps(num_build_tables, 64ULL);
    size_t need = kScratchAlign * 12u;
    TENZZA_HJ_CHK(!AddAligned(need, num_build_tables, sizeof(ChainedStageDev)) || !AddAligned(need, hcols.size(), sizeof(MultiTableColDev)) ||
                !AddAligned(need, sres.size(), sizeof(InlineExprBundle)) || !AddZeroMatScratch(za, need), TENZZA_JOIN_ERR_DEVICE_ALLOC);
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
    ZeroMatAggCtxDev agg{};
    const int32_t szrc = SetupZeroMatDevice(za, d_cols, d_u32 + 3u, ba, st, agg);
    if (szrc != TENZZA_JOIN_OK) return szrc;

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
        const auto &chain_prof = tenzza::runtime::hw::GetGpuDeviceProfile(device_id);
        const uint32_t persist_grid = std::max<uint32_t>(1u, chain_prof.multiprocessor_count * 4u);
        const uint32_t pg = za.enabled
                                ? std::min<uint32_t>(GridFor(probe_table->row_count), persist_grid)
                                : GridFor(probe_table->row_count);
        const volatile uint32_t *d_cancel_flag = tenzza::runtime::GetActiveThreadCancelFlag();
        if (za.enabled) {
            ChainedStarProbeKernel<true><<<pg, kBlockThreads, 0, st>>>(
                d_st, num_build_tables, probe_table->row_count, d_cols, max_cap, nullptr, nullptr, d_u64, d_u64 + 1u, d_u32 + 2u, d_u32 + 3u, agg, d_cancel_flag);
        } else {
            ChainedStarProbeKernel<false><<<pg, kBlockThreads, 0, st>>>(
                d_st, num_build_tables, probe_table->row_count, d_cols, max_cap, result_inout->d_probe_row_ids_out, result_inout->d_build_row_ids_out, d_u64, d_u64 + 1u, d_u32 + 2u, d_u32 + 3u, agg, d_cancel_flag);
        }
    }
    const int32_t frc = FinishCorePostProbe(agg_sp, 0ULL, probe_table->row_count, max_cap, false, false,
                                            nullptr, nullptr, d_u32, d_u64, za, agg, result_inout, ba, st);
    guard.dirty = frc != TENZZA_JOIN_OK;
    if (!guard.dirty) temp_pool.preparing = false;
    return frc;
}

} // extern "C"
