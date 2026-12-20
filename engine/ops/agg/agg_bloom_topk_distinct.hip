// SPDX-License-Identifier: Apache-2.0
// Variant A7 deferred Top-K COUNT(DISTINCT) kernels and drivers.

#include "ops/agg/grouped_agg_internal.hpp"

namespace tenzza::agg {
namespace {

__global__ void A7BuildOldToNewGidKernel(const uint32_t *d_sel_gids, uint64_t out_groups,
                                         uint32_t *d_old_to_new) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t j = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; j < out_groups;
         j += stride) {
        d_old_to_new[d_sel_gids[j]] = static_cast<uint32_t>(j);
    }
}

__global__ void A7RemapRowGidsAndCountKernel(uint32_t *d_row_gids, uint64_t num_rows,
                                             const uint32_t *d_old_to_new,
                                             uint64_t old_num_groups, uint64_t *d_win_rows_out) {
    __shared__ uint64_t s_cnt[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    uint64_t local_cnt = 0ULL;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; i < num_rows;
         i += stride) {
        const uint32_t g = d_row_gids[i];
        uint32_t ng = kInvalidGroupId;
        if (static_cast<uint64_t>(g) < old_num_groups) {
            ng = ReadOnlyLoadU32(&d_old_to_new[g]);
            if (ng != kInvalidGroupId) ++local_cnt;
        }
        d_row_gids[i] = ng;
    }
    s_cnt[tid] = local_cnt;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) s_cnt[tid] += s_cnt[tid + s];
        __syncthreads();
    }
    if (tid == 0u && s_cnt[0] != 0ULL) AtomicAddU64(d_win_rows_out, s_cnt[0]);
}

__launch_bounds__(256)
__global__ void A7CompactWinRowGidsKernel(const uint32_t *__restrict__ d_in_rows_or_null,
                                          const uint32_t *__restrict__ d_in_gids,
                                          uint64_t num_rows, uint32_t *__restrict__ d_out_rows,
                                          uint32_t *__restrict__ d_out_gids,
                                          uint32_t *__restrict__ d_out_cnt) {
    __shared__ uint32_t s_tile_cnt;
    __shared__ uint32_t s_tile_base;
    const uint32_t tid = threadIdx.x;
    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);
    for (uint64_t base = row_begin; base < row_end; base += kBlockThreads) {
        if (tid == 0u) s_tile_cnt = 0u;
        __syncthreads();
        const uint64_t idx = base + tid;
        bool keep = false;
        uint32_t r_keep = 0u;
        uint32_t g_keep = kInvalidGroupId;
        uint32_t local_off = 0u;
        if (idx < row_end) {
            const uint32_t g = d_in_gids[idx];
            if (g != kInvalidGroupId) {
                keep = true;
                g_keep = g;
                r_keep = d_in_rows_or_null ? d_in_rows_or_null[idx] : static_cast<uint32_t>(idx);
            }
        }
#if defined(TENZZA_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        {
            const uint32_t keep_mask = __ballot_sync(0xFFFFFFFFu, keep);
            const uint32_t warp_cnt = static_cast<uint32_t>(__popc(keep_mask));
            uint32_t warp_base = 0u;
            if ((tid & 31u) == 0u && warp_cnt != 0u) {
                warp_base = atomicAdd(&s_tile_cnt, warp_cnt);
            }
            warp_base = __shfl_sync(0xFFFFFFFFu, warp_base, 0);
            if (keep) {
                const uint32_t lane_mask = (1u << (tid & 31u)) - 1u;
                local_off = warp_base + static_cast<uint32_t>(__popc(keep_mask & lane_mask));
            }
        }
#else
        if (keep) {
            local_off = atomicAdd(&s_tile_cnt, 1u);
        }
#endif
        __syncthreads();
        if (tid == 0u && s_tile_cnt != 0u) {
            s_tile_base = atomicAdd(d_out_cnt, s_tile_cnt);
        }
        __syncthreads();
        const uint32_t tile_base = s_tile_base;
        if (keep) {
            d_out_rows[tile_base + local_off] = r_keep;
            d_out_gids[tile_base + local_off] = g_keep;
        }
    }
}

__global__ void A7ScatterU64ByGidsKernel(const uint64_t *d_src, const uint32_t *d_dst_gids,
                                         uint64_t out_groups, uint64_t *d_dst) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t j = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; j < out_groups;
         j += stride) {
        d_dst[d_dst_gids[j]] = d_src[j];
    }
}

// Zero-d_row_slots deferred Top-K (sel_groups <= 256) COUNT(DISTINCT fixed64) kernel:
// Loads the <= 256 winning inline64 group keys (plus sentinel kEmptyInlineKey) into a read-only
// 512-slot SMEM open-addressing hash table once per block, streams input keys without touching
// non-winning distinct values, and inserts ONLY winning (win_idx, val_ord) pairs into a 4-slot
// cacheline-probed DistinctSlot128 hash table with acquire/release publish (0 __threadfence()).
template <bool kPair32, bool kDirectU64, bool kPartitioned = false>
__launch_bounds__(256, 4)
__global__ void A7TopKInline64DistinctFixed64Kernel(
    GaggKeySet keys, GaggAggDesc ad, const uint64_t *global_filter,
    const uint32_t *d_row_ids_or_null, uint64_t num_rows, const uint32_t *d_win_reps,
    uint32_t sel_groups, DistinctSlot128 *d_entries, uint64_t cap_mask, uint64_t max_probe,
    uint64_t *d_counts_out, uint32_t *d_need_grow, uint32_t part_mask = 0u, uint32_t part_id = 0u) {
    constexpr uint32_t kWinTabSlots = 512u;
    constexpr uint32_t kWinTabMask = kWinTabSlots - 1u;
    constexpr uint32_t kSnapSlots = 512u;
    constexpr uint32_t kSnapMask = kSnapSlots - 1u;
    constexpr uint32_t kSnapWarmupTiles = 16u;

    __shared__ uint64_t s_win_key[kWinTabSlots];
    __shared__ uint32_t s_win_idx[kWinTabSlots];
    __shared__ uint32_t s_sent_win_idx;
    __shared__ uint64_t s_cnt[kBlockThreads];
    __shared__ uint32_t s_snap_gid[kSnapSlots];
    __shared__ uint64_t s_snap_val[kSnapSlots];
    __shared__ uint32_t s_abort;

    const uint32_t tid = threadIdx.x;
    (void)part_mask;
    (void)part_id;
    s_cnt[tid] = 0ULL;
    for (uint32_t k = tid; k < kWinTabSlots; k += kBlockThreads) {
        s_win_key[k] = kEmptyInlineKey;
        s_win_idx[k] = kInvalidGroupId;
    }
    for (uint32_t k = tid; k < kSnapSlots; k += kBlockThreads) {
        s_snap_gid[k] = kInvalidGroupId;
    }
    if (tid == 0u) {
        s_sent_win_idx = kInvalidGroupId;
        s_abort = 0u;
    }
    __syncthreads();

    if (tid < sel_groups) {
        const uint32_t rep_r = d_win_reps[tid];
        const uint64_t wk = LoadInlineFixed64Key(keys, rep_r, kPair32);
        if (wk == kEmptyInlineKey) {
            s_sent_win_idx = tid;
        } else {
            uint32_t sl = static_cast<uint32_t>(SplitMix64(wk)) & kWinTabMask;
            for (uint32_t st = 0u; st < kWinTabSlots; ++st) {
                const uint64_t prev = AtomicCasU64(&s_win_key[sl], kEmptyInlineKey, wk);
                if (prev == kEmptyInlineKey) {
                    s_win_idx[sl] = tid;
                    break;
                }
                if (prev == wk) break;
                sl = (sl + 1u) & kWinTabMask;
            }
        }
    }
    __syncthreads();

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);

    const GaggDeviceCol &kcol0 = keys.cols[0];
    const GaggDeviceCol &kcol1 = keys.cols[kPair32 ? 1u : 0u];
    (void)kcol1;
    const GaggDeviceCol &vcol = ad.val_col;
    const uint64_t *raw64 = static_cast<const uint64_t *>(vcol.data);
    const uint64_t bucket_mask = cap_mask >> 2u;
    const uint64_t max_bstep = (max_probe + 3ULL) >> 2u;
    const uint32_t sent_win_idx = s_sent_win_idx;

    bool has_prev_k = false;
    uint64_t prev_k = 0ULL;
    uint32_t prev_k_gid = kInvalidGroupId;
    bool has_prev0 = false;
    bool has_prev1 = false;
    uint32_t prev_gid0 = 0u;
    uint32_t prev_gid1 = 0u;
    uint64_t prev_ord0 = 0ULL;
    uint64_t prev_ord1 = 0ULL;
    uint32_t tile_iter = 0u;
    bool warmup_aborted = false;

    for (uint64_t base = row_begin; base < row_end; base += kBlockThreads, ++tile_iter) {
        if (tile_iter == kSnapWarmupTiles) {
            __syncthreads();
            if (tid == 0u) {
                s_abort = *reinterpret_cast<const volatile uint32_t *>(d_need_grow);
            }
            __syncthreads();
            const uint32_t abort_now = s_abort;
            if (abort_now != 0u) break;
        } else if (tile_iter > kSnapWarmupTiles) {
            if ((tile_iter & 63u) == 0u) {
                uint32_t ab = *reinterpret_cast<const volatile uint32_t *>(d_need_grow);
#if defined(TENZZA_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                ab = __any_sync(0xFFFFFFFFu, ab != 0u) ? 1u : 0u;
#endif
                if (ab != 0u) break;
            }
        } else if ((tile_iter & 3u) == 0u &&
                   *reinterpret_cast<const volatile uint32_t *>(d_need_grow) != 0u) {
            warmup_aborted = true;
        }
        const bool snap_ready = (tile_iter >= kSnapWarmupTiles);

        const uint64_t i = base + tid;
        uint32_t gid = kInvalidGroupId;
        bool active = false;
        uint32_t r = 0u;
        uint64_t val_ord = 0ULL;
        if (i < row_end && !warmup_aborted) {
            r = d_row_ids_or_null ? StreamLoadU32(&d_row_ids_or_null[i]) : static_cast<uint32_t>(i);
            if (RowPassesFilter(global_filter, ad.has_filter ? ad.filter_bits : nullptr, r)) {
                uint64_t key = 0ULL;
                if constexpr (!kPair32) {
                    key = FastStreamEncodeKey64(kcol0, r);
                } else {
                    const uint64_t hi =
                        static_cast<uint64_t>(static_cast<uint32_t>(FastStreamEncodeKey64(kcol0, r)));
                    const uint64_t lo =
                        static_cast<uint64_t>(static_cast<uint32_t>(FastStreamEncodeKey64(kcol1, r)));
                    key = (hi << 32u) | lo;
                }
                if (has_prev_k && key == prev_k) {
                    gid = prev_k_gid;
                } else {
                    if (key == kEmptyInlineKey) {
                        gid = sent_win_idx;
                    } else {
                        uint32_t sl = static_cast<uint32_t>(SplitMix64(key)) & kWinTabMask;
                        for (uint32_t st = 0u; st < kWinTabSlots; ++st) {
                            const uint64_t cur_k = s_win_key[sl];
                            if (cur_k == key) {
                                gid = s_win_idx[sl];
                                break;
                            }
                            if (cur_k == kEmptyInlineKey) break;
                            sl = (sl + 1u) & kWinTabMask;
                        }
                    }
                    has_prev_k = true;
                    prev_k = key;
                    prev_k_gid = gid;
                }
                active = (gid < sel_groups);
                if constexpr (!kDirectU64) {
                    if (active && !ColRowValidFixed(vcol, r)) active = false;
                }
            }
            if (active) {
                val_ord = kDirectU64 ? StreamLoadU64(raw64 + r) : EncodeTotalOrderKey64Fixed(vcol, r);
                const bool hit_prev = (has_prev0 && gid == prev_gid0 && val_ord == prev_ord0) ||
                                      (has_prev1 && gid == prev_gid1 && val_ord == prev_ord1);
                if (hit_prev) {
                    active = false;
                } else {
                    prev_gid1 = prev_gid0;
                    prev_ord1 = prev_ord0;
                    has_prev1 = has_prev0;
                    prev_gid0 = gid;
                    prev_ord0 = val_ord;
                    has_prev0 = true;
                }
            }
        }

        bool warp_had_dup = false;
#if defined(TENZZA_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        {
            const uint32_t active_mask = __ballot_sync(0xFFFFFFFFu, active);
            if (active) {
                const uint32_t match_val = __match_any_sync(active_mask, val_ord);
                const uint32_t match_gid = __match_any_sync(active_mask, gid);
                const uint32_t match_both = match_val & match_gid;
                const uint32_t leader =
                    static_cast<uint32_t>(__ffs(static_cast<int>(match_both)) - 1);
                if ((tid & 31u) != leader) {
                    active = false;
                } else if ((match_both & (match_both - 1u)) != 0u) {
                    warp_had_dup = true;
                }
            }
        }
#endif

        if (active) {
            const uint64_t h64 =
                SplitMix64(val_ord ^ (static_cast<uint64_t>(gid) * 0x9E3779B97F4A7C15ULL));
            bool in_part = true;
            if constexpr (kPartitioned) {
                in_part = ((static_cast<uint32_t>(h64 >> 40u) & part_mask) == part_id);
            }
            const uint32_t hs = static_cast<uint32_t>(h64) & kSnapMask;
            const bool hit_snap =
                in_part && snap_ready && (s_snap_gid[hs] == gid) && (s_snap_val[hs] == val_ord);
            if (in_part && !hit_snap) {
                const uint32_t tag15 = static_cast<uint32_t>(h64 >> 49u);
                const uint32_t pending_hi32 = (tag15 << 17u) | (gid & 0xFFFFu);
                const uint32_t ready_hi32 = pending_hi32 | (1u << 16u);
                const uint64_t desired_pending =
                    (static_cast<uint64_t>(pending_hi32) << 32u) | static_cast<uint64_t>(r);
                const uint64_t desired_ready =
                    (static_cast<uint64_t>(ready_hi32) << 32u) | static_cast<uint64_t>(r);

                uint64_t bucket = (h64 >> 2u) & bucket_mask;
                const uint32_t lane0 = static_cast<uint32_t>(h64) & 3u;
                bool done = false;
                bool is_dup = false;
                for (uint64_t bstep = 0ULL; bstep < max_bstep && !done; ++bstep) {
                    const uint64_t bbase = bucket << 2u;
#pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        const uint64_t sl = bbase | static_cast<uint64_t>((lane0 + j) & 3u);
                        uint64_t cur = AtomicLoadU64(&d_entries[sl].meta);
                        if (cur == kEmptyEntryU64) {
                            const uint64_t prev =
                                AtomicCasU64(&d_entries[sl].meta, kEmptyEntryU64, desired_pending);
                            if (prev == kEmptyEntryU64) {
                                d_entries[sl].val = val_ord;
                                AtomicStoreReleaseU64(&d_entries[sl].meta, desired_ready);
                                AtomicAddU64(&s_cnt[gid], 1ULL);
                                done = true;
                                break;
                            }
                            cur = prev;
                        }
                        const uint32_t cur_hi32 = static_cast<uint32_t>(cur >> 32u);
                        if (cur_hi32 == ready_hi32) {
                            if (*reinterpret_cast<const volatile uint64_t *>(&d_entries[sl].val) ==
                                val_ord) {
                                done = true;
                                is_dup = true;
                                break;
                            }
                        } else if (cur_hi32 == pending_hi32) {
                            const uint32_t crow = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
                            const uint64_t cval = kDirectU64
                                                      ? ReadOnlyLoadU64(raw64 + crow)
                                                      : EncodeTotalOrderKey64Fixed(vcol, crow);
                            if (cval == val_ord) {
                                done = true;
                                is_dup = true;
                                break;
                            }
                        }
                    }
                    bucket = (bucket + bstep + 1ULL) & bucket_mask;
                }
                if (!done) {
                    atomicOr(d_need_grow, 1u);
                } else if ((is_dup || warp_had_dup) && !snap_ready) {
                    if (atomicCAS(&s_snap_gid[hs], kInvalidGroupId, gid) == kInvalidGroupId) {
                        s_snap_val[hs] = val_ord;
                    }
                }
            }
        }
    }

    __syncthreads();
    if (*reinterpret_cast<const volatile uint32_t *>(d_need_grow) == 0u) {
        if (tid < sel_groups && s_cnt[tid] != 0ULL) {
            AtomicAddU64(&d_counts_out[tid], s_cnt[tid]);
        }
    }
}

// Fail-safe exact compaction helper for Zero-d_row_slots deferred Top-K distinct:
// When d_out_rows == nullptr, counts rows matching the <= 256 winning inline64 keys; otherwise
// compacts matching (row_id, win_idx) pairs for exact Tier 2/3 ComputeCountDistinctForGroups.
template <bool kPair32>
__launch_bounds__(256)
__global__ void A7CompactWinRowsFromInline64Kernel(
    GaggKeySet keys, const uint64_t *global_filter, const uint32_t *d_row_ids_or_null,
    uint64_t num_rows, const uint32_t *d_win_reps, uint32_t sel_groups, uint32_t *d_out_rows,
    uint32_t *d_out_gids, uint32_t *d_out_cnt) {
    constexpr uint32_t kWinTabSlots = 512u;
    constexpr uint32_t kWinTabMask = kWinTabSlots - 1u;
    __shared__ uint64_t s_win_key[kWinTabSlots];
    __shared__ uint32_t s_win_idx[kWinTabSlots];
    __shared__ uint32_t s_sent_win_idx;
    __shared__ uint32_t s_tile_cnt;
    __shared__ uint32_t s_tile_base;
    const uint32_t tid = threadIdx.x;

    for (uint32_t k = tid; k < kWinTabSlots; k += kBlockThreads) {
        s_win_key[k] = kEmptyInlineKey;
        s_win_idx[k] = kInvalidGroupId;
    }
    if (tid == 0u) s_sent_win_idx = kInvalidGroupId;
    __syncthreads();

    if (tid < sel_groups) {
        const uint32_t rep_r = d_win_reps[tid];
        const uint64_t wk = LoadInlineFixed64Key(keys, rep_r, kPair32);
        if (wk == kEmptyInlineKey) {
            s_sent_win_idx = tid;
        } else {
            uint32_t sl = static_cast<uint32_t>(SplitMix64(wk)) & kWinTabMask;
            for (uint32_t st = 0u; st < kWinTabSlots; ++st) {
                const uint64_t prev = AtomicCasU64(&s_win_key[sl], kEmptyInlineKey, wk);
                if (prev == kEmptyInlineKey) {
                    s_win_idx[sl] = tid;
                    break;
                }
                if (prev == wk) break;
                sl = (sl + 1u) & kWinTabMask;
            }
        }
    }
    __syncthreads();

    const uint32_t sent_win_idx = s_sent_win_idx;
    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);
    for (uint64_t base = row_begin; base < row_end; base += kBlockThreads) {
        if (tid == 0u) s_tile_cnt = 0u;
        __syncthreads();
        const uint64_t idx = base + tid;
        bool keep = false;
        uint32_t r_keep = 0u;
        uint32_t g_keep = kInvalidGroupId;
        uint32_t local_off = 0u;
        if (idx < row_end) {
            const uint32_t r =
                d_row_ids_or_null ? StreamLoadU32(&d_row_ids_or_null[idx]) : static_cast<uint32_t>(idx);
            if (global_filter == nullptr || RowIsValid(global_filter, r)) {
                const uint64_t key = LoadInlineFixed64Key(keys, r, kPair32);
                uint32_t g = kInvalidGroupId;
                if (key == kEmptyInlineKey) {
                    g = sent_win_idx;
                } else {
                    uint32_t sl = static_cast<uint32_t>(SplitMix64(key)) & kWinTabMask;
                    for (uint32_t st = 0u; st < kWinTabSlots; ++st) {
                        const uint64_t cur_k = s_win_key[sl];
                        if (cur_k == key) {
                            g = s_win_idx[sl];
                            break;
                        }
                        if (cur_k == kEmptyInlineKey) break;
                        sl = (sl + 1u) & kWinTabMask;
                    }
                }
                if (g < sel_groups) {
                    keep = true;
                    r_keep = r;
                    g_keep = g;
                }
            }
        }
#if defined(TENZZA_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        {
            const uint32_t keep_mask = __ballot_sync(0xFFFFFFFFu, keep);
            const uint32_t warp_cnt = static_cast<uint32_t>(__popc(keep_mask));
            uint32_t warp_base = 0u;
            if ((tid & 31u) == 0u && warp_cnt != 0u) {
                warp_base = atomicAdd(&s_tile_cnt, warp_cnt);
            }
            warp_base = __shfl_sync(0xFFFFFFFFu, warp_base, 0);
            if (keep) {
                const uint32_t lane_mask = (1u << (tid & 31u)) - 1u;
                local_off = warp_base + static_cast<uint32_t>(__popc(keep_mask & lane_mask));
            }
        }
#else
        if (keep) {
            local_off = atomicAdd(&s_tile_cnt, 1u);
        }
#endif
        __syncthreads();
        if (tid == 0u && s_tile_cnt != 0u) {
            s_tile_base = atomicAdd(d_out_cnt, s_tile_cnt);
        }
        __syncthreads();
        if (keep && d_out_rows != nullptr) {
            const uint32_t pos = s_tile_base + local_off;
            d_out_rows[pos] = r_keep;
            d_out_gids[pos] = g_keep;
        }
    }
}

// Helper: Computes deferred COUNT(DISTINCT fixed64) directly for <= 256 winning inline64 groups
// WITHOUT allocating d_row_slots in Pass 1 and WITHOUT LocalMapSlotsToGids / A7RemapRowGids!
// Falls back seamlessly to compacted exact ComputeCountDistinctForGroups on overflow/tight budget.

} // namespace

int32_t ComputeDeferredTopKInline64Distinct(
    hipStream_t stream, uint8_t *h_meta, uint8_t *d_sc_stage, size_t d_sc_stage_cap,
    const GaggResolvedContext &ctx, bool key_pair32, const uint64_t *d_global_filter,
    const uint32_t *d_row_ids_or_null, uint64_t num_rows, const uint32_t *d_sel_gids,
    const uint32_t *d_win_reps, uint64_t sel_groups, bool scatter_into_old_soa,
    AggSoaSet &dst_soa, ScratchBudgetTracker &tracker) {
    if (sel_groups == 0ULL) return TENZZA_AGG_OK;
    if (sel_groups > 256ULL) return TENZZA_AGG_ERR_INVALID_ARG;
    if (num_rows == 0ULL) {
        if (!scatter_into_old_soa) {
            for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
                if (ctx.aggs.aggs[a].agg_op != TENZZA_AGG_OP_COUNT_DISTINCT) continue;
                if (HipFail(hipMemsetAsync(dst_soa.ptrs[a].u64_a, 0,
                                           static_cast<size_t>(sel_groups) * sizeof(uint64_t),
                                           stream))) {
                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                }
            }
        }
        return TENZZA_AGG_OK;
    }

    DeviceBuf d_def_cnt;
    DeviceBuf d_ctrl;
    DeviceBuf d_entries;
    DeviceBuf d_comp_rows;
    DeviceBuf d_comp_gids;
    DeviceBuf d_comp_cnt_buf;
    StreamSyncGuard sync_guard;

    if (scatter_into_old_soa) {
        if (!d_def_cnt.Alloc(static_cast<size_t>(sel_groups) * sizeof(uint64_t), &tracker)) {
            return TENZZA_AGG_ERR_DEVICE_ALLOC;
        }
    }

    const uint64_t total_b = CachedDeviceTotalVramBytes();
    uint64_t max_ht_bytes = 0ULL;
    if (tracker.budget_bytes > 0ULL) {
        max_ht_bytes = (tracker.budget_bytes > tracker.current_bytes)
                           ? ((tracker.budget_bytes - tracker.current_bytes) * 3ULL) / 4ULL
                           : 0ULL;
    } else {
        max_ht_bytes = (total_b > 0ULL) ? (total_b / 3ULL) : (2ULL << 30);
    }
    const uint64_t pool_safe_bytes =
        (total_b >= (40ULL << 30)) ? (1024ULL << 20) : (512ULL << 20);
    const uint64_t capped_ht_bytes = std::min<uint64_t>(max_ht_bytes, pool_safe_bytes);
    const size_t slot_bytes = sizeof(DistinctSlot128);
    const uint32_t dgrid =
        std::min<uint32_t>(kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(num_rows)));

    bool comp_ready = false;
    uint32_t comp_win_rows = 0u;
    auto ensure_compacted_fallback = [&]() -> bool {
        if (comp_ready) return true;
        uint32_t *d_cnt_ptr = nullptr;
        if (d_sc_stage != nullptr && d_sc_stage_cap >= sizeof(uint32_t)) {
            d_cnt_ptr = reinterpret_cast<uint32_t *>(d_sc_stage);
        } else {
            if (!d_comp_cnt_buf.Alloc(sizeof(uint32_t), &tracker)) return false;
            d_cnt_ptr = d_comp_cnt_buf.As<uint32_t>();
        }
        if (HipFail(hipMemsetAsync(d_cnt_ptr, 0, sizeof(uint32_t), stream))) return false;
        sync_guard.Arm(stream);
        if (key_pair32) {
            A7CompactWinRowsFromInline64Kernel<true><<<dgrid, kBlockThreads, 0, stream>>>(
                ctx.keys, d_global_filter, d_row_ids_or_null, num_rows, d_win_reps,
                static_cast<uint32_t>(sel_groups), nullptr, nullptr, d_cnt_ptr);
        } else {
            A7CompactWinRowsFromInline64Kernel<false><<<dgrid, kBlockThreads, 0, stream>>>(
                ctx.keys, d_global_filter, d_row_ids_or_null, num_rows, d_win_reps,
                static_cast<uint32_t>(sel_groups), nullptr, nullptr, d_cnt_ptr);
        }
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(h_meta, d_cnt_ptr, sizeof(uint32_t), hipMemcpyDeviceToHost,
                                   stream)) ||
            !SyncStream(stream)) {
            return false;
        }
        sync_guard.Disarm();
        std::memcpy(&comp_win_rows, h_meta, sizeof(uint32_t));
        if (comp_win_rows == 0u) {
            comp_ready = true;
            return true;
        }
        const size_t cb = static_cast<size_t>(comp_win_rows) * sizeof(uint32_t);
        if (!d_comp_rows.Alloc(cb, &tracker) || !d_comp_gids.Alloc(cb, &tracker) ||
            HipFail(hipMemsetAsync(d_cnt_ptr, 0, sizeof(uint32_t), stream))) {
            return false;
        }
        sync_guard.Arm(stream);
        if (key_pair32) {
            A7CompactWinRowsFromInline64Kernel<true><<<dgrid, kBlockThreads, 0, stream>>>(
                ctx.keys, d_global_filter, d_row_ids_or_null, num_rows, d_win_reps,
                static_cast<uint32_t>(sel_groups), d_comp_rows.As<uint32_t>(),
                d_comp_gids.As<uint32_t>(), d_cnt_ptr);
        } else {
            A7CompactWinRowsFromInline64Kernel<false><<<dgrid, kBlockThreads, 0, stream>>>(
                ctx.keys, d_global_filter, d_row_ids_or_null, num_rows, d_win_reps,
                static_cast<uint32_t>(sel_groups), d_comp_rows.As<uint32_t>(),
                d_comp_gids.As<uint32_t>(), d_cnt_ptr);
        }
        if (HipFail(hipGetLastError()) || !SyncStream(stream)) return false;
        sync_guard.Disarm();
        comp_ready = true;
        return true;
    };

    bool any_scatter_pending = false;
    for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
        const GaggAggDesc &ad = ctx.aggs.aggs[a];
        if (ad.agg_op != TENZZA_AGG_OP_COUNT_DISTINCT) continue;
        uint64_t *dst_cnt =
            scatter_into_old_soa ? d_def_cnt.As<uint64_t>() : dst_soa.ptrs[a].u64_a;
        const bool direct_u64 =
            (ad.val_col.has_nulls == 0u) &&
            (ad.val_col.dtype == TENZZA_DTYPE_I64 || ad.val_col.dtype == TENZZA_DTYPE_U64) &&
            (ad.val_col.fixed_width == 0u || ad.val_col.fixed_width == 8u);

        auto launch_topk_distinct = [&](bool partitioned, uint64_t ht_cap, uint64_t max_probe,
                                        uint32_t part_mask, uint32_t part_id) {
            if (!partitioned) {
                if (key_pair32) {
                    if (direct_u64) {
                        A7TopKInline64DistinctFixed64Kernel<true, true, false>
                            <<<dgrid, kBlockThreads, 0, stream>>>(
                                ctx.keys, ad, d_global_filter, d_row_ids_or_null, num_rows,
                                d_win_reps, static_cast<uint32_t>(sel_groups),
                                d_entries.As<DistinctSlot128>(), ht_cap - 1ULL, max_probe, dst_cnt,
                                d_ctrl.As<uint32_t>());
                    } else {
                        A7TopKInline64DistinctFixed64Kernel<true, false, false>
                            <<<dgrid, kBlockThreads, 0, stream>>>(
                                ctx.keys, ad, d_global_filter, d_row_ids_or_null, num_rows,
                                d_win_reps, static_cast<uint32_t>(sel_groups),
                                d_entries.As<DistinctSlot128>(), ht_cap - 1ULL, max_probe, dst_cnt,
                                d_ctrl.As<uint32_t>());
                    }
                } else {
                    if (direct_u64) {
                        A7TopKInline64DistinctFixed64Kernel<false, true, false>
                            <<<dgrid, kBlockThreads, 0, stream>>>(
                                ctx.keys, ad, d_global_filter, d_row_ids_or_null, num_rows,
                                d_win_reps, static_cast<uint32_t>(sel_groups),
                                d_entries.As<DistinctSlot128>(), ht_cap - 1ULL, max_probe, dst_cnt,
                                d_ctrl.As<uint32_t>());
                    } else {
                        A7TopKInline64DistinctFixed64Kernel<false, false, false>
                            <<<dgrid, kBlockThreads, 0, stream>>>(
                                ctx.keys, ad, d_global_filter, d_row_ids_or_null, num_rows,
                                d_win_reps, static_cast<uint32_t>(sel_groups),
                                d_entries.As<DistinctSlot128>(), ht_cap - 1ULL, max_probe, dst_cnt,
                                d_ctrl.As<uint32_t>());
                    }
                }
            } else {
                if (key_pair32) {
                    if (direct_u64) {
                        A7TopKInline64DistinctFixed64Kernel<true, true, true>
                            <<<dgrid, kBlockThreads, 0, stream>>>(
                                ctx.keys, ad, d_global_filter, d_row_ids_or_null, num_rows,
                                d_win_reps, static_cast<uint32_t>(sel_groups),
                                d_entries.As<DistinctSlot128>(), ht_cap - 1ULL, max_probe, dst_cnt,
                                d_ctrl.As<uint32_t>(), part_mask, part_id);
                    } else {
                        A7TopKInline64DistinctFixed64Kernel<true, false, true>
                            <<<dgrid, kBlockThreads, 0, stream>>>(
                                ctx.keys, ad, d_global_filter, d_row_ids_or_null, num_rows,
                                d_win_reps, static_cast<uint32_t>(sel_groups),
                                d_entries.As<DistinctSlot128>(), ht_cap - 1ULL, max_probe, dst_cnt,
                                d_ctrl.As<uint32_t>(), part_mask, part_id);
                    }
                } else {
                    if (direct_u64) {
                        A7TopKInline64DistinctFixed64Kernel<false, true, true>
                            <<<dgrid, kBlockThreads, 0, stream>>>(
                                ctx.keys, ad, d_global_filter, d_row_ids_or_null, num_rows,
                                d_win_reps, static_cast<uint32_t>(sel_groups),
                                d_entries.As<DistinctSlot128>(), ht_cap - 1ULL, max_probe, dst_cnt,
                                d_ctrl.As<uint32_t>(), part_mask, part_id);
                    } else {
                        A7TopKInline64DistinctFixed64Kernel<false, false, true>
                            <<<dgrid, kBlockThreads, 0, stream>>>(
                                ctx.keys, ad, d_global_filter, d_row_ids_or_null, num_rows,
                                d_win_reps, static_cast<uint32_t>(sel_groups),
                                d_entries.As<DistinctSlot128>(), ht_cap - 1ULL, max_probe, dst_cnt,
                                d_ctrl.As<uint32_t>(), part_mask, part_id);
                    }
                }
            }
        };

        const uint64_t max_needed_cap =
            std::min<uint64_t>(134217728ULL, NextPow2(std::max<uint64_t>(4096ULL, num_rows * 2ULL)));
        const uint64_t init_target =
            std::max<uint64_t>(std::max<uint64_t>(4096ULL, num_rows / 4ULL), sel_groups * 2ULL);
        uint64_t ht_cap = NextPow2(std::min<uint64_t>(init_target, 16777216ULL));
        while (ht_cap > 4096ULL &&
               (ht_cap * slot_bytes > capped_ht_bytes ||
                !tracker.CanReserve(ht_cap * slot_bytes + 4096ULL))) {
            ht_cap >>= 1u;
        }

        bool direct_ok = false;
        if (!d_ctrl.ptr) {
            (void)d_ctrl.Alloc(sizeof(uint32_t) * 2u, &tracker);
        }
        if (d_ctrl.ptr != nullptr && capped_ht_bytes >= ht_cap * slot_bytes &&
            tracker.CanReserve(ht_cap * slot_bytes + 4096ULL)) {
            while (ht_cap <= max_needed_cap && ht_cap * slot_bytes <= capped_ht_bytes) {
                const size_t need_b = static_cast<size_t>(ht_cap) * slot_bytes;
                if (d_entries.bytes < need_b) {
                    d_entries.Reset();
                    if (!tracker.CanReserve(need_b) || !d_entries.Alloc(need_b, &tracker)) break;
                }
                if (HipFail(hipMemsetAsync(d_entries.ptr, 0xFF, need_b, stream)) ||
                    HipFail(hipMemsetAsync(d_ctrl.ptr, 0, sizeof(uint32_t) * 2u, stream)) ||
                    HipFail(hipMemsetAsync(dst_cnt, 0,
                                           static_cast<size_t>(sel_groups) * sizeof(uint64_t),
                                           stream))) {
                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                }
                const bool is_last_try =
                    (ht_cap >= max_needed_cap) || ((ht_cap << 1u) > max_needed_cap) ||
                    ((ht_cap << 1u) * slot_bytes > capped_ht_bytes);
                const uint64_t max_probe =
                    is_last_try ? std::min<uint64_t>(ht_cap, 512ULL)
                                : std::min<uint64_t>(ht_cap, 256ULL);
                sync_guard.Arm(stream);
                launch_topk_distinct(false, ht_cap, max_probe, 0u, 0u);
                uint32_t grow = 0u;
                if (HipFail(hipGetLastError()) ||
                    HipFail(hipMemcpyAsync(h_meta, d_ctrl.ptr, sizeof(uint32_t),
                                           hipMemcpyDeviceToHost, stream)) ||
                    !SyncStream(stream)) {
                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                }
                sync_guard.Disarm();
                std::memcpy(&grow, h_meta, sizeof(uint32_t));
                if (grow == 0u) {
                    direct_ok = true;
                    break;
                }
                if (is_last_try) {
                    for (uint32_t num_parts : {2u, 4u}) {
                        if (HipFail(hipMemsetAsync(
                                dst_cnt, 0, static_cast<size_t>(sel_groups) * sizeof(uint64_t),
                                stream))) {
                            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                        }
                        bool parts_ok = true;
                        for (uint32_t pid = 0u; pid < num_parts; ++pid) {
                            if (HipFail(hipMemsetAsync(d_entries.ptr, 0xFF, need_b, stream)) ||
                                HipFail(hipMemsetAsync(d_ctrl.ptr, 0, sizeof(uint32_t) * 2u,
                                                       stream))) {
                                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                            }
                            sync_guard.Arm(stream);
                            launch_topk_distinct(true, ht_cap, std::min<uint64_t>(ht_cap, 512ULL),
                                                 num_parts - 1u, pid);
                            uint32_t pgrow = 0u;
                            if (HipFail(hipGetLastError()) ||
                                HipFail(hipMemcpyAsync(h_meta, d_ctrl.ptr, sizeof(uint32_t),
                                                       hipMemcpyDeviceToHost, stream)) ||
                                !SyncStream(stream)) {
                                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                            }
                            sync_guard.Disarm();
                            std::memcpy(&pgrow, h_meta, sizeof(uint32_t));
                            if (pgrow != 0u) {
                                parts_ok = false;
                                break;
                            }
                        }
                        if (parts_ok) {
                            direct_ok = true;
                            break;
                        }
                    }
                    break;
                }
                const uint64_t next_cap = ht_cap << 1u;
                if (next_cap <= ht_cap) break;
                ht_cap = next_cap;
            }
        }

        d_entries.Reset();
        if (!direct_ok) {
            if (!ensure_compacted_fallback()) return TENZZA_AGG_ERR_DEVICE_ALLOC;
            const int32_t drc = ComputeCountDistinctForGroups(
                stream, h_meta, ad, nullptr, comp_win_rows > 0u ? d_comp_rows.As<uint32_t>() : nullptr,
                comp_win_rows > 0u ? d_comp_gids.As<uint32_t>() : nullptr,
                static_cast<uint64_t>(comp_win_rows), sel_groups, dst_cnt, tracker);
            if (drc != TENZZA_AGG_OK) return drc;
        }

        if (scatter_into_old_soa) {
            A7ScatterU64ByGidsKernel<<<std::max<uint32_t>(1u, GridBlocksFor(sel_groups)),
                                       kBlockThreads, 0, stream>>>(
                d_def_cnt.As<uint64_t>(), d_sel_gids, sel_groups, dst_soa.ptrs[a].u64_a);
            if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            sync_guard.Arm(stream);
            any_scatter_pending = true;
        }
    }
    if (any_scatter_pending) {
        if (!SyncStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    sync_guard.Disarm();
    return TENZZA_AGG_OK;
}

// Helper: Computes deferred non-ordering COUNT(DISTINCT) aggregates ONLY for the `sel_groups`
// selected group IDs (`d_sel_gids[0..sel_groups-1]` in `[0, old_total_groups)`).
// Mutates `d_row_gids` in place when remapping old group IDs to dense `[0..sel_groups)`.
int32_t ComputeDeferredDistinctForSelectedGroups(
    hipStream_t stream, uint8_t *h_meta, uint8_t *d_sc_stage, size_t d_sc_stage_cap,
    const GaggResolvedContext &ctx, const uint64_t *d_global_filter,
    const uint32_t *d_row_ids_or_null, uint32_t *d_row_gids, uint64_t num_rows,
    uint64_t old_total_groups, const uint32_t *d_sel_gids, uint64_t sel_groups,
    bool scatter_into_old_soa, AggSoaSet &dst_soa, ScratchBudgetTracker &tracker) {
    if (sel_groups == 0ULL || num_rows == 0ULL) return TENZZA_AGG_OK;

    // If no groups were pruned (sel_groups == old_total_groups) and writing into old SoA, compute
    // directly with zero remap overhead.
    if (scatter_into_old_soa && sel_groups == old_total_groups) {
        for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
            if (ctx.aggs.aggs[a].agg_op != TENZZA_AGG_OP_COUNT_DISTINCT) continue;
            const int32_t drc = ComputeCountDistinctForGroups(
                stream, h_meta, ctx.aggs.aggs[a], d_global_filter, d_row_ids_or_null, d_row_gids,
                num_rows, old_total_groups, dst_soa.ptrs[a].u64_a, tracker);
            if (drc != TENZZA_AGG_OK) return drc;
        }
        return TENZZA_AGG_OK;
    }

    DeviceBuf d_old_to_new;
    DeviceBuf d_win_cnt_buf;
    DeviceBuf d_comp_rows;
    DeviceBuf d_comp_gids;
    DeviceBuf d_comp_cnt_buf;
    DeviceBuf d_def_cnt;
    StreamSyncGuard sync_guard;

    const size_t lut_bytes = static_cast<size_t>(old_total_groups) * sizeof(uint32_t);
    if (!tracker.CanReserve(lut_bytes + 4096u) || !d_old_to_new.Alloc(lut_bytes, &tracker)) {
        if (!scatter_into_old_soa) return TENZZA_AGG_ERR_DEVICE_ALLOC;
        for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
            if (ctx.aggs.aggs[a].agg_op != TENZZA_AGG_OP_COUNT_DISTINCT) continue;
            const int32_t drc = ComputeCountDistinctForGroups(
                stream, h_meta, ctx.aggs.aggs[a], d_global_filter, d_row_ids_or_null, d_row_gids,
                num_rows, old_total_groups, dst_soa.ptrs[a].u64_a, tracker);
            if (drc != TENZZA_AGG_OK) return drc;
        }
        return TENZZA_AGG_OK;
    }

    uint64_t *d_win_cnt_ptr = nullptr;
    if (d_sc_stage != nullptr && d_sc_stage_cap >= sizeof(uint64_t)) {
        d_win_cnt_ptr = reinterpret_cast<uint64_t *>(d_sc_stage);
    } else {
        if (!d_win_cnt_buf.Alloc(sizeof(uint64_t), &tracker)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
        d_win_cnt_ptr = d_win_cnt_buf.As<uint64_t>();
    }

    if (HipFail(hipMemsetAsync(d_old_to_new.ptr, 0xFF, lut_bytes, stream)) ||
        HipFail(hipMemsetAsync(d_win_cnt_ptr, 0, sizeof(uint64_t), stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    sync_guard.Arm(stream);
    A7BuildOldToNewGidKernel<<<std::max<uint32_t>(1u, GridBlocksFor(sel_groups)), kBlockThreads, 0,
                               stream>>>(d_sel_gids, sel_groups, d_old_to_new.As<uint32_t>());
    const uint32_t rgrid =
        std::min<uint32_t>(kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(num_rows)));
    A7RemapRowGidsAndCountKernel<<<rgrid, kBlockThreads, 0, stream>>>(
        d_row_gids, num_rows, d_old_to_new.As<uint32_t>(), old_total_groups, d_win_cnt_ptr);
    uint64_t win_rows = 0ULL;
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(h_meta, d_win_cnt_ptr, sizeof(uint64_t), hipMemcpyDeviceToHost,
                               stream)) ||
        !SyncStream(stream)) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    sync_guard.Disarm();
    std::memcpy(&win_rows, h_meta, sizeof(uint64_t));
    d_old_to_new.Reset();
    d_win_cnt_buf.Reset();
    if (win_rows == 0ULL) return TENZZA_AGG_OK;

    const uint32_t *use_row_ids = d_row_ids_or_null;
    const uint32_t *use_row_gids = d_row_gids;
    uint64_t use_num_rows = num_rows;

    // Compact surviving winning rows when sparse (<= 25% of input rows) so ComputeCountDistinctForGroups
    // sizes its hash table for win_rows and avoids scanning dead rows.
    if (win_rows * 4ULL <= num_rows && num_rows >= 65536ULL && win_rows <= 0xFFFFFFFFULL) {
        const size_t comp_bytes = static_cast<size_t>(win_rows) * sizeof(uint32_t);
        if (tracker.CanReserve(comp_bytes * 2u + 4096u) &&
            d_comp_rows.Alloc(comp_bytes, &tracker) && d_comp_gids.Alloc(comp_bytes, &tracker)) {
            uint32_t *d_comp_cnt_ptr = nullptr;
            if (d_sc_stage != nullptr && d_sc_stage_cap >= sizeof(uint32_t)) {
                d_comp_cnt_ptr = reinterpret_cast<uint32_t *>(d_sc_stage);
            } else if (d_comp_cnt_buf.Alloc(sizeof(uint32_t), &tracker)) {
                d_comp_cnt_ptr = d_comp_cnt_buf.As<uint32_t>();
            }
            if (d_comp_cnt_ptr != nullptr &&
                !HipFail(hipMemsetAsync(d_comp_cnt_ptr, 0, sizeof(uint32_t), stream))) {
                sync_guard.Arm(stream);
                A7CompactWinRowGidsKernel<<<rgrid, kBlockThreads, 0, stream>>>(
                    d_row_ids_or_null, d_row_gids, num_rows, d_comp_rows.As<uint32_t>(),
                    d_comp_gids.As<uint32_t>(), d_comp_cnt_ptr);
                if (!HipFail(hipGetLastError())) {
                    use_row_ids = d_comp_rows.As<uint32_t>();
                    use_row_gids = d_comp_gids.As<uint32_t>();
                    use_num_rows = win_rows;
                } else {
                    (void)SyncStream(stream);
                    sync_guard.Disarm();
                    d_comp_rows.Reset();
                    d_comp_gids.Reset();
                    d_comp_cnt_buf.Reset();
                }
            } else {
                d_comp_rows.Reset();
                d_comp_gids.Reset();
                d_comp_cnt_buf.Reset();
            }
        }
    }

    if (scatter_into_old_soa) {
        if (!d_def_cnt.Alloc(static_cast<size_t>(sel_groups) * sizeof(uint64_t), &tracker)) {
            return TENZZA_AGG_ERR_DEVICE_ALLOC;
        }
    }

    bool any_scatter_pending = false;
    for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
        if (ctx.aggs.aggs[a].agg_op != TENZZA_AGG_OP_COUNT_DISTINCT) continue;
        uint64_t *dst_cnt =
            scatter_into_old_soa ? d_def_cnt.As<uint64_t>() : dst_soa.ptrs[a].u64_a;
        const int32_t drc = ComputeCountDistinctForGroups(
            stream, h_meta, ctx.aggs.aggs[a], d_global_filter, use_row_ids, use_row_gids,
            use_num_rows, sel_groups, dst_cnt, tracker);
        if (drc != TENZZA_AGG_OK) return drc;
        if (scatter_into_old_soa) {
            A7ScatterU64ByGidsKernel<<<std::max<uint32_t>(1u, GridBlocksFor(sel_groups)),
                                       kBlockThreads, 0, stream>>>(
                d_def_cnt.As<uint64_t>(), d_sel_gids, sel_groups, dst_soa.ptrs[a].u64_a);
            if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            sync_guard.Arm(stream);
            any_scatter_pending = true;
        }
    }
    if (any_scatter_pending) {
        if (!SyncStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    sync_guard.Disarm();
    return TENZZA_AGG_OK;
}

// Fast zero-`d_row_slots` direct fixed64 COUNT(DISTINCT) over inline64 group keys:
// resolves each row's dense group ID directly via L2-resident (d_inline_keys, d_slot_gid),
// eliminating the 384 MiB d_row_slots/d_row_gids buffer and LocalMapSlotsToGidsKernel.
// Returns TENZZA_AGG_OK on exact completion, or TENZZA_AGG_ERR_UNSUPPORTED to fall back to
// on-demand d_row_gids materialization + ComputeCountDistinctForGroups.

} // namespace tenzza::agg
