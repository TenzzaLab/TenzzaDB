// SPDX-License-Identifier: Apache-2.0
// GPU device kernels and comparators for 3-tier exact COUNT(DISTINCT).
// Included exclusively by engine/ops/agg/agg_distinct_tiers.hip.
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).
#pragma once

#include "ops/agg/agg_distinct_hash_helpers.hpp"

namespace tenzza::agg {

// Placed in named namespace tenzza::agg so CUB/rocPRIM functors avoid internal-linkage warnings.
struct DistinctCompositeLess {
    GaggDeviceCol col;
    const uint32_t *d_val_rows;
    const uint32_t *d_val_gids;

    __host__ __device__ __noinline__ bool Compare(uint32_t a, uint32_t b) const {
        const uint32_t ga = d_val_gids[a];
        const uint32_t gb = d_val_gids[b];
        if (ga != gb) return ga < gb;
        return CompareSingleValuesNonNull(col, d_val_rows[a], d_val_rows[b]) < 0;
    }

    __host__ __device__ inline bool operator()(uint32_t a, uint32_t b) const {
        return Compare(a, b);
    }
};

namespace {

// ---------------------------------------------------------------------------
// 3-Tier COUNT(DISTINCT) Kernels (Strictly Excludes NULLs, NaN == NaN)
// ---------------------------------------------------------------------------

__global__ void DistinctFindIntDomainKernel(GaggAggDesc ad, const uint64_t *global_filter,
                                            const uint32_t *d_row_ids_or_null,
                                            const uint32_t *d_row_gids_or_null, uint64_t num_rows,
                                            uint64_t *d_min_ord, uint64_t *d_max_ord,
                                            uint32_t *d_has_any,
                                            const uint32_t *d_slot_gid_or_null = nullptr) {
    __shared__ uint64_t s_min[kBlockThreads];
    __shared__ uint64_t s_max[kBlockThreads];
    __shared__ uint32_t s_any[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    uint64_t lmin = 0xFFFFFFFFFFFFFFFFULL;
    uint64_t lmax = 0ULL;
    uint32_t lany = 0u;

    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; i < num_rows;
         i += stride) {
        if (d_row_gids_or_null != nullptr &&
            ResolveDistinctRowGid(d_row_gids_or_null, d_slot_gid_or_null, i) == kInvalidGroupId) {
            continue;
        }
        const uint32_t r = d_row_ids_or_null ? d_row_ids_or_null[i] : static_cast<uint32_t>(i);
        if (!RowPassesFilter(global_filter, ad.has_filter ? ad.filter_bits : nullptr, r)) continue;
        if (!ColRowValid(ad.val_col, r)) continue;
        const uint64_t ok = EncodeTotalOrderKey64(ad.val_col, r);
        if (ok < lmin) lmin = ok;
        if (ok > lmax) lmax = ok;
        lany = 1u;
    }

    s_min[tid] = lmin;
    s_max[tid] = lmax;
    s_any[tid] = lany;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) {
            if (s_min[tid + s] < s_min[tid]) s_min[tid] = s_min[tid + s];
            if (s_max[tid + s] > s_max[tid]) s_max[tid] = s_max[tid + s];
            s_any[tid] |= s_any[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0u && s_any[0] != 0u) {
        AtomicMinU64(d_min_ord, s_min[0]);
        AtomicMaxU64(d_max_ord, s_max[0]);
        atomicOr(d_has_any, 1u);
    }
}

__global__ void DistinctBitsetSetKernel(GaggAggDesc ad, const uint64_t *global_filter,
                                        const uint32_t *d_row_ids_or_null,
                                        const uint32_t *d_row_gids_or_null, uint64_t num_rows,
                                        uint64_t min_ord, uint64_t words_per_group,
                                        uint32_t *d_bitset,
                                        const uint32_t *d_slot_gid_or_null = nullptr) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < num_rows;
         i += stride) {
        const uint32_t gid = ResolveDistinctRowGid(d_row_gids_or_null, d_slot_gid_or_null, i);
        if (gid == kInvalidGroupId) continue;
        const uint32_t r = d_row_ids_or_null ? d_row_ids_or_null[i] : static_cast<uint32_t>(i);
        if (!RowPassesFilter(global_filter, ad.has_filter ? ad.filter_bits : nullptr, r)) continue;
        if (!ColRowValid(ad.val_col, r)) continue;
        const uint64_t bit = EncodeTotalOrderKey64(ad.val_col, r) - min_ord;
        const uint64_t word_off = static_cast<uint64_t>(gid) * words_per_group + (bit >> 5u);
        atomicOr(&d_bitset[word_off], 1u << (bit & 31u));
    }
}

__global__ void DistinctDictBitsetSetKernel(GaggAggDesc ad, const uint64_t *global_filter,
                                            const uint32_t *d_row_ids_or_null,
                                            const uint32_t *d_row_gids_or_null, uint64_t num_rows,
                                            uint64_t words_per_group, uint32_t *d_bitset,
                                            const uint32_t *d_slot_gid_or_null = nullptr) {
    const auto &fref = *ad.val_col.d_flex;
    const auto &fc = fref.flex;
    if (fc.d_dict_codes == nullptr) return;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < num_rows;
         i += stride) {
        const uint32_t gid = ResolveDistinctRowGid(d_row_gids_or_null, d_slot_gid_or_null, i);
        if (gid == kInvalidGroupId) continue;
        const uint32_t r = d_row_ids_or_null ? d_row_ids_or_null[i] : static_cast<uint32_t>(i);
        if (!RowPassesFilter(global_filter, ad.has_filter ? ad.filter_bits : nullptr, r)) continue;
        const uint32_t code = NormGaggDictCode(fref, r);
        if (code == 0xFFFFFFFFu) continue;
        const uint64_t bit = static_cast<uint64_t>(code);
        const uint64_t word_off = static_cast<uint64_t>(gid) * words_per_group + (bit >> 5u);
        atomicOr(&d_bitset[word_off], 1u << (bit & 31u));
    }
}

__global__ void DistinctBitsetPopcountKernel(const uint32_t *d_bitset, uint64_t num_groups,
                                             uint64_t words_per_group, uint64_t *d_counts_out) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t g = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; g < num_groups;
         g += stride) {
        uint64_t cnt = 0ULL;
        const uint32_t *base = d_bitset + g * words_per_group;
        for (uint64_t w = 0ULL; w < words_per_group; ++w) {
            cnt += static_cast<uint64_t>(__popc(base[w]));
        }
        d_counts_out[g] = cnt;
    }
}

template <bool kFixedDirect>
__launch_bounds__(256, 4)
__global__ void DistinctBitmask64SetKernel(GaggAggDesc ad, const uint64_t *global_filter,
                                           const uint32_t *d_row_ids_or_null,
                                           const uint32_t *d_row_gids_or_null, uint64_t num_rows,
                                           uint32_t num_groups, uint64_t min_ord,
                                           uint64_t *d_mask,
                                           const uint32_t *d_slot_gid_or_null = nullptr) {
    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);

    const uint64_t *lfilt = ad.has_filter ? ad.filter_bits : nullptr;
    uint32_t prev_gid = kInvalidGroupId;
    uint64_t reg_mask = 0ULL;

    auto flush_prev = [&]() {
        if (prev_gid != kInvalidGroupId && reg_mask != 0ULL) {
            const uint64_t cur = *reinterpret_cast<const volatile uint64_t *>(&d_mask[prev_gid]);
            if ((cur & reg_mask) != reg_mask) {
                AtomicOrU64(&d_mask[prev_gid], reg_mask);
            }
            reg_mask = 0ULL;
        }
    };

    for (uint64_t i = row_begin + threadIdx.x; i < row_end; i += kBlockThreads) {
        const uint32_t gid = ResolveDistinctRowGid(d_row_gids_or_null, d_slot_gid_or_null, i);
        if (gid >= num_groups) continue;
        const uint32_t r =
            d_row_ids_or_null ? StreamLoadU32(&d_row_ids_or_null[i]) : static_cast<uint32_t>(i);
        if (!RowPassesFilter(global_filter, lfilt, r)) continue;
        uint64_t ord = 0ULL;
        if constexpr (kFixedDirect) {
            if (!ColRowValidFixed(ad.val_col, r)) continue;
            ord = EncodeTotalOrderKey64Fixed(ad.val_col, r);
        } else {
            if (!ColRowValid(ad.val_col, r)) continue;
            ord = EncodeTotalOrderKey64(ad.val_col, r);
        }
        const uint32_t bit = static_cast<uint32_t>(ord - min_ord);
        const uint64_t bmask = 1ULL << bit;
        if (gid == prev_gid) {
            reg_mask |= bmask;
        } else {
            flush_prev();
            prev_gid = gid;
            reg_mask = bmask;
        }
    }
    flush_prev();
}

__global__ void DistinctBitmask64PopcountKernel(const uint64_t *d_mask, uint64_t num_groups,
                                                uint64_t *d_counts_out) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t g = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; g < num_groups;
         g += stride) {
        d_counts_out[g] =
            static_cast<uint64_t>(__popcll(static_cast<unsigned long long>(d_mask[g])));
    }
}

template <bool kFixedDirect>
__launch_bounds__(256, 4)
__global__ void DistinctBitmask256SetKernel(GaggAggDesc ad, const uint64_t *global_filter,
                                            const uint32_t *d_row_ids_or_null,
                                            const uint32_t *d_row_gids_or_null, uint64_t num_rows,
                                            uint32_t num_groups, uint64_t min_ord,
                                            uint64_t *d_mask,
                                            const uint32_t *d_slot_gid_or_null = nullptr) {
    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);

    const uint64_t *lfilt = ad.has_filter ? ad.filter_bits : nullptr;
    uint64_t prev_idx = 0xFFFFFFFFFFFFFFFFULL;
    uint64_t reg_mask = 0ULL;

    auto flush_prev = [&]() {
        if (prev_idx != 0xFFFFFFFFFFFFFFFFULL && reg_mask != 0ULL) {
            const uint64_t cur = *reinterpret_cast<const volatile uint64_t *>(&d_mask[prev_idx]);
            if ((cur & reg_mask) != reg_mask) {
                AtomicOrU64(&d_mask[prev_idx], reg_mask);
            }
            reg_mask = 0ULL;
        }
    };

    for (uint64_t i = row_begin + threadIdx.x; i < row_end; i += kBlockThreads) {
        const uint32_t gid = ResolveDistinctRowGid(d_row_gids_or_null, d_slot_gid_or_null, i);
        if (gid >= num_groups) continue;
        const uint32_t r =
            d_row_ids_or_null ? StreamLoadU32(&d_row_ids_or_null[i]) : static_cast<uint32_t>(i);
        if (!RowPassesFilter(global_filter, lfilt, r)) continue;
        uint64_t ord = 0ULL;
        if constexpr (kFixedDirect) {
            if (!ColRowValidFixed(ad.val_col, r)) continue;
            ord = EncodeTotalOrderKey64Fixed(ad.val_col, r);
        } else {
            if (!ColRowValid(ad.val_col, r)) continue;
            ord = EncodeTotalOrderKey64(ad.val_col, r);
        }
        const uint32_t bit = static_cast<uint32_t>(ord - min_ord);
        const uint64_t widx = static_cast<uint64_t>(gid) * 4ULL + static_cast<uint64_t>(bit >> 6u);
        const uint64_t bmask = 1ULL << (bit & 63u);
        if (widx == prev_idx) {
            reg_mask |= bmask;
        } else {
            flush_prev();
            prev_idx = widx;
            reg_mask = bmask;
        }
    }
    flush_prev();
}

__global__ void DistinctBitmask256PopcountKernel(const uint64_t *d_mask, uint64_t num_groups,
                                                 uint64_t *d_counts_out) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t g = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; g < num_groups;
         g += stride) {
        const uint64_t *p = d_mask + g * 4ULL;
        const uint64_t cnt =
            static_cast<uint64_t>(__popcll(static_cast<unsigned long long>(p[0]))) +
            static_cast<uint64_t>(__popcll(static_cast<unsigned long long>(p[1]))) +
            static_cast<uint64_t>(__popcll(static_cast<unsigned long long>(p[2]))) +
            static_cast<uint64_t>(__popcll(static_cast<unsigned long long>(p[3])));
        d_counts_out[g] = cnt;
    }
}

// Leaf 1-pass inline 64-bit hash-set for single-group COUNT(DISTINCT) on fixed <= 64-bit values:
// converged warp-level deduplication + 2-entry thread cache + 2048-slot (16 KiB) persistent
// read-only SMEM pre-filter (zero barriers after warmup; d_ctrl[0] = overflow, d_ctrl[1] = sentinel).
template <bool kDirectU64>
__launch_bounds__(kBlockThreads, tenzza::runtime::workspace::DistinctBlockHint(kBlockThreads, 6))
__global__ void DistinctInline64SingleGroupKernel(GaggAggDesc ad, const uint64_t *global_filter,
                                                  const uint32_t *d_row_ids_or_null,
                                                  const uint32_t *d_row_gids_or_null,
                                                  uint64_t num_rows, uint64_t *d_keys,
                                                  uint64_t cap_mask, uint64_t max_probe,
                                                  uint64_t *d_counts_out, uint32_t *d_ctrl,
                                                  const uint32_t *d_slot_gid_or_null = nullptr) {
    constexpr uint32_t kSnapSlots = 2048u;
    constexpr uint32_t kSnapMask = kSnapSlots - 1u;
    constexpr uint32_t kSnapWarmupTiles = 16u;
    __shared__ uint64_t s_snap[kSnapSlots];
    __shared__ uint32_t s_abort;
    const uint32_t tid = threadIdx.x;
    for (uint32_t k = tid; k < kSnapSlots; k += kBlockThreads) {
        s_snap[k] = kEmptyInlineKey;
    }
    if (tid == 0u) s_abort = 0u;
    __syncthreads();

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);

    const GaggDeviceCol &col = ad.val_col;
    const uint64_t *raw64 = static_cast<const uint64_t *>(col.data);
    uint64_t local_new = 0ULL;
    bool has_prev0 = false;
    bool has_prev1 = false;
    uint64_t prev_key0 = 0ULL;
    uint64_t prev_key1 = 0ULL;
    uint32_t tile_iter = 0u;
    bool warmup_aborted = false;

    for (uint64_t base = row_begin; base < row_end; base += kBlockThreads, ++tile_iter) {
        if (tile_iter == kSnapWarmupTiles) {
            __syncthreads();
            if (tid == 0u) {
                s_abort = *reinterpret_cast<const volatile uint32_t *>(&d_ctrl[0]);
            }
            __syncthreads();
            const uint32_t abort_now = s_abort;
            if (abort_now != 0u) break;
        } else if (tile_iter > kSnapWarmupTiles) {
            if ((tile_iter & 63u) == 0u) {
                uint32_t ab = *reinterpret_cast<const volatile uint32_t *>(&d_ctrl[0]);
#if defined(TENZZA_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                ab = __any_sync(0xFFFFFFFFu, ab != 0u) ? 1u : 0u;
#endif
                if (ab != 0u) break;
            }
        } else if ((tile_iter & 3u) == 0u &&
                   *reinterpret_cast<const volatile uint32_t *>(&d_ctrl[0]) != 0u) {
            warmup_aborted = true;
        }
        const bool snap_ready = (tile_iter >= kSnapWarmupTiles);

        const uint64_t i = base + tid;
        bool active = (i < row_end) && !warmup_aborted;
        uint32_t r = 0u;
        if (active) {
            if (d_row_gids_or_null != nullptr &&
                ResolveDistinctRowGid(d_row_gids_or_null, d_slot_gid_or_null, i) ==
                    kInvalidGroupId) {
                active = false;
            } else {
                r = d_row_ids_or_null ? d_row_ids_or_null[i] : static_cast<uint32_t>(i);
                active =
                    RowPassesFilter(global_filter, ad.has_filter ? ad.filter_bits : nullptr, r);
                if constexpr (!kDirectU64) {
                    if (active && !ColRowValidFixed(col, r)) active = false;
                }
            }
        }

        uint64_t key = 0ULL;
        if (active) {
            key = kDirectU64 ? StreamLoadU64(raw64 + r) : EncodeTotalOrderKey64Fixed(col, r);
            if ((has_prev0 && key == prev_key0) || (has_prev1 && key == prev_key1)) {
                active = false;
            } else {
                prev_key1 = prev_key0;
                has_prev1 = has_prev0;
                prev_key0 = key;
                has_prev0 = true;
            }
        }

        bool warp_had_dup = false;
#if defined(TENZZA_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        {
            const uint32_t active_mask = __ballot_sync(0xFFFFFFFFu, active);
            if (active) {
                const uint32_t match_mask = __match_any_sync(active_mask, key);
                const uint32_t leader =
                    static_cast<uint32_t>(__ffs(static_cast<int>(match_mask)) - 1);
                if ((tid & 31u) != leader) {
                    active = false;
                } else if ((match_mask & (match_mask - 1u)) != 0u) {
                    warp_had_dup = true;
                }
            }
        }
#endif

        if (active) {
            if (key == kEmptyInlineKey) {
                if (*reinterpret_cast<const volatile uint32_t *>(&d_ctrl[1]) == 0u) {
                    if (atomicCAS(&d_ctrl[1], 0u, 1u) == 0u) ++local_new;
                }
            } else {
                const uint64_t h64 = SplitMix64(key);
                const uint32_t hs = static_cast<uint32_t>(h64) & kSnapMask;
                if (!(snap_ready && s_snap[hs] == key)) {
                    uint64_t sl = h64 & cap_mask;
                    bool done = false;
                    bool is_dup = false;
                    for (uint64_t step = 0ULL; step < max_probe; ++step) {
                        const uint64_t cur = LoadL2OnlyU64(&d_keys[sl]);
                        if (cur == key) {
                            done = true;
                            is_dup = true;
                            break;
                        }
                        if (cur == kEmptyInlineKey) {
                            const uint64_t prev = AtomicCasU64(&d_keys[sl], kEmptyInlineKey, key);
                            if (prev == kEmptyInlineKey) {
                                ++local_new;
                                done = true;
                                break;
                            }
                            if (prev == key) {
                                done = true;
                                is_dup = true;
                                break;
                            }
                        }
                        sl = (sl + 1ULL) & cap_mask;
                    }
                    if (!done) {
                        atomicOr(&d_ctrl[0], 1u);
                    } else if ((is_dup || warp_had_dup) && !snap_ready) {
                        if (*reinterpret_cast<const volatile uint64_t *>(&s_snap[hs]) ==
                            kEmptyInlineKey) {
                            (void)AtomicCasU64(&s_snap[hs], kEmptyInlineKey, key);
                        }
                    }
                }
            }
        }
    }

    __syncthreads();
    s_snap[tid] = local_new;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) s_snap[tid] += s_snap[tid + s];
        __syncthreads();
    }
    if (tid == 0u && s_snap[0] != 0ULL) AtomicAddU64(&d_counts_out[0], s_snap[0]);
}

// Leaf 1-pass inline 64-bit hash-set for multi-group (<= 65536) COUNT(DISTINCT) on <= 32-bit
// or narrowed fixed values: packs (gid16 << 32) | val32 (< kEmptyInlineKey) with zero random reads.
__global__ void DistinctInline64GroupVal32Kernel(GaggAggDesc ad, const uint64_t *global_filter,
                                                 const uint32_t *d_row_ids_or_null,
                                                 const uint32_t *d_row_gids_or_null,
                                                 uint64_t num_rows, uint32_t num_groups,
                                                 uint64_t *d_keys, uint64_t cap_mask,
                                                 uint64_t max_probe, uint64_t *d_counts_out,
                                                 uint32_t *d_need_grow,
                                                 const uint32_t *d_slot_gid_or_null = nullptr) {
    __shared__ uint64_t s_cnt[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const bool use_smem_groups = (num_groups <= kBlockThreads);
    if (use_smem_groups && tid < num_groups) s_cnt[tid] = 0ULL;
    if (use_smem_groups) __syncthreads();

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);

    const GaggDeviceCol &col = ad.val_col;
    bool has_prev = false;
    uint64_t prev_key = 0ULL;
    uint32_t iter = 0u;

    for (uint64_t i = row_begin + tid; i < row_end; i += kBlockThreads, ++iter) {
        if ((iter & 15u) == 0u &&
            *reinterpret_cast<const volatile uint32_t *>(d_need_grow) != 0u) {
            break;
        }
        const uint32_t gid = ResolveDistinctRowGid(d_row_gids_or_null, d_slot_gid_or_null, i);
        if (gid >= num_groups) continue;
        const uint32_t r = d_row_ids_or_null ? d_row_ids_or_null[i] : static_cast<uint32_t>(i);
        if (!RowPassesFilter(global_filter, ad.has_filter ? ad.filter_bits : nullptr, r)) continue;
        if (!ColRowValidFixed(col, r)) continue;

        const uint32_t val32 = static_cast<uint32_t>(EncodeTotalOrderKey64Fixed(col, r));
        const uint64_t key = (static_cast<uint64_t>(gid) << 32u) | static_cast<uint64_t>(val32);
        if (has_prev && key == prev_key) continue;
        has_prev = true;
        prev_key = key;

        const uint64_t h64 = SplitMix64(key);
        uint64_t sl = h64 & cap_mask;
        bool done = false;
        for (uint64_t step = 0ULL; step < max_probe; ++step) {
            const uint64_t cur = d_keys[sl];
            if (cur == key) {
                done = true;
                break;
            }
            if (cur == kEmptyInlineKey) {
                const uint64_t prev = AtomicCasU64(&d_keys[sl], kEmptyInlineKey, key);
                if (prev == kEmptyInlineKey) {
                    if (use_smem_groups) {
                        AtomicAddU64(&s_cnt[gid], 1ULL);
                    } else {
                        AtomicAddU64(&d_counts_out[gid], 1ULL);
                    }
                    done = true;
                    break;
                }
                if (prev == key) {
                    done = true;
                    break;
                }
            }
            sl = (sl + 1ULL) & cap_mask;
        }
        if (!done) {
            atomicOr(d_need_grow, 1u);
            break;
        }
    }

    if (use_smem_groups) {
        __syncthreads();
        if (tid < num_groups && s_cnt[tid] != 0ULL) AtomicAddU64(&d_counts_out[tid], s_cnt[tid]);
    }
}

// Wait-free 16-byte AoS slot for multi-group 64-bit COUNT(DISTINCT): stores both metadata and the
// 64-bit value in the same cache line, eliminating the 800 MiB random raw64[crow] DRAM chase on
// every duplicate probe. `meta` layout:
//   bits 49..63: tag15, bit 48: ready (0=pending, 1=ready), bits 32..47: gid16, bits 0..31: row32.

__global__ void MaterializeInlineKeyGidsKernel(InlineKeyGidLookup lk,
                                               const uint64_t *global_filter,
                                               const uint32_t *d_row_ids_or_null, uint64_t num_rows,
                                               uint32_t *d_row_gids_out) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    bool has_prev = false;
    uint64_t prev_key = 0ULL;
    uint32_t prev_gid = kInvalidGroupId;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < num_rows;
         i += stride) {
        const uint32_t r = d_row_ids_or_null ? d_row_ids_or_null[i] : static_cast<uint32_t>(i);
        if (global_filter != nullptr && !RowIsValid(global_filter, r)) {
            d_row_gids_out[i] = kInvalidGroupId;
            continue;
        }
        const uint64_t key = LoadInlineFixed64Key(lk.keys, r, lk.pair32 != 0u);
        uint32_t gid = kInvalidGroupId;
        if (has_prev && key == prev_key) {
            gid = prev_gid;
        } else {
            gid = ResolveInlineKeyGid(lk, key);
            prev_key = key;
            prev_gid = gid;
            has_prev = true;
        }
        d_row_gids_out[i] = gid;
    }
}

// Leaf 1-pass (or hash-bit-partitioned multi-pass) open-addressing hash-set for multi-group
// (<= 65536) COUNT(DISTINCT) on 64-bit fixed values: wait-free 16B AoS slots with 4-slot
// cacheline-local + triangular bucket probing + acquire/release publish (zero __threadfence()) +
// streaming input loads (__ldcs) + 2-entry thread cache + converged warp-level (gid, val) dedup +
// 1024-slot (15.4 KiB SMEM) duplicate-biased persistent read-only SMEM cache + SMEM count combiner.
template <bool kDirectU64, bool kPartitioned = false, bool kInlineKeyGid = false>
__launch_bounds__(kBlockThreads, tenzza::runtime::workspace::DistinctBlockHint(kBlockThreads, kDirectU64 ? 6 : 5))
__global__ void DistinctDirectFixed64HashKernel(GaggAggDesc ad, const uint64_t *global_filter,
                                                const uint32_t *d_row_ids_or_null,
                                                const uint32_t *d_row_gids_or_null,
                                                uint64_t num_rows, uint32_t num_groups,
                                                DistinctSlot128 *d_entries, uint64_t cap_mask,
                                                uint64_t max_probe, uint64_t *d_counts_out,
                                                uint32_t *d_need_grow, uint32_t part_mask = 0u,
                                                uint32_t part_id = 0u,
                                                InlineKeyGidLookup inline_lk = {},
                                                const uint32_t *d_slot_gid_or_null = nullptr) {
    constexpr uint32_t kSnapSlots = 1024u;
    constexpr uint32_t kSnapMask = kSnapSlots - 1u;
    constexpr uint32_t kSnapWarmupTiles = 16u;
    __shared__ uint64_t s_cnt[kBlockThreads];
    __shared__ uint32_t s_gid[kBlockThreads];
    __shared__ uint32_t s_snap_gid[kSnapSlots];
    __shared__ uint64_t s_snap_val[kSnapSlots];
    __shared__ uint32_t s_abort;
    __shared__ const void *s_gk_data;
    __shared__ uint8_t s_gk_kind; // 1=I64(4B), 2=I32(4B), 3=I64(8B), 4=U64(8B), 5=I64(2B), 6=I64(1B), 0=generic
    const uint32_t tid = threadIdx.x;
    const bool use_direct_smem = (num_groups <= kBlockThreads);
    (void)part_mask;
    (void)part_id;
    s_cnt[tid] = 0ULL;
    s_gid[tid] = kInvalidGroupId;
    for (uint32_t k = tid; k < kSnapSlots; k += kBlockThreads) {
        s_snap_gid[k] = kInvalidGroupId;
    }
    if (tid == 0u) {
        s_abort = 0u;
        s_gk_data = nullptr;
        s_gk_kind = 0u;
        if constexpr (kInlineKeyGid) {
            const GaggDeviceCol &c0 = inline_lk.keys.cols[0];
            if (inline_lk.pair32 == 0u && c0.has_nulls == 0u && c0.data != nullptr) {
                s_gk_data = c0.data;
                if (c0.dtype == TENZZA_DTYPE_I64 && c0.fixed_width == 4u) s_gk_kind = 1u;
                else if (c0.dtype == TENZZA_DTYPE_I32 && (c0.fixed_width == 0u || c0.fixed_width == 4u)) s_gk_kind = 2u;
                else if (c0.dtype == TENZZA_DTYPE_I64 && (c0.fixed_width == 0u || c0.fixed_width == 8u)) s_gk_kind = 3u;
                else if (c0.dtype == TENZZA_DTYPE_U64 && (c0.fixed_width == 0u || c0.fixed_width == 8u)) s_gk_kind = 4u;
                else if (c0.dtype == TENZZA_DTYPE_I64 && c0.fixed_width == 2u) s_gk_kind = 5u;
                else if (c0.dtype == TENZZA_DTYPE_I64 && c0.fixed_width == 1u) s_gk_kind = 6u;
            }
        }
    }
    __syncthreads();

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);

    const GaggDeviceCol &col = ad.val_col;
    const uint64_t *raw64 = static_cast<const uint64_t *>(col.data);
    const uint64_t bucket_mask = cap_mask >> 2u;
    const uint64_t max_bstep = (max_probe + 3ULL) >> 2u;
    bool has_prev0 = false;
    bool has_prev1 = false;
    uint32_t prev_gid0 = 0u;
    uint32_t prev_gid1 = 0u;
    uint64_t prev_ord0 = 0ULL;
    uint64_t prev_ord1 = 0ULL;
    uint64_t prev_gk = 0ULL;
    uint32_t prev_gk_gid = kInvalidGroupId;
    (void)prev_gk;
    (void)prev_gk_gid;
    (void)inline_lk;
    uint32_t tile_iter = 0u;
    bool warmup_aborted = false;

    for (uint64_t base = row_begin; base < row_end; base += kBlockThreads, ++tile_iter) {
        // Single uniform barrier at tile_iter == 16 finalizes the duplicate-biased SMEM warmup
        // snapshot; all subsequent tiles run barrier-free to eliminate warp synchronization stalls.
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
            if constexpr (kInlineKeyGid) {
                r = d_row_ids_or_null ? StreamLoadU32(&d_row_ids_or_null[i])
                                      : static_cast<uint32_t>(i);
                active =
                    RowPassesFilter(global_filter, ad.has_filter ? ad.filter_bits : nullptr, r);
                if constexpr (!kDirectU64) {
                    if (active && !ColRowValidFixed(col, r)) active = false;
                }
                if (active) {
                    uint64_t gkey = 0ULL;
                    const uint8_t gkk = s_gk_kind;
                    if (gkk == 1u) {
                        const uint32_t raw =
                            StreamLoadU32(static_cast<const uint32_t *>(s_gk_data) + r);
                        gkey = static_cast<uint64_t>(static_cast<int64_t>(
                                   static_cast<int32_t>(raw))) ^
                               0x8000000000000000ULL;
                    } else if (gkk == 2u) {
                        gkey = static_cast<uint64_t>(
                            StreamLoadU32(static_cast<const uint32_t *>(s_gk_data) + r) ^
                            0x80000000u);
                    } else if (gkk == 3u) {
                        gkey = StreamLoadU64(static_cast<const uint64_t *>(s_gk_data) + r) ^
                               0x8000000000000000ULL;
                    } else if (gkk == 4u) {
                        gkey = StreamLoadU64(static_cast<const uint64_t *>(s_gk_data) + r);
                    } else if (gkk == 5u) {
                        const uint16_t raw = static_cast<const uint16_t *>(s_gk_data)[r];
                        gkey = static_cast<uint64_t>(static_cast<int64_t>(
                                   static_cast<int16_t>(raw))) ^
                               0x8000000000000000ULL;
                    } else if (gkk == 6u) {
                        const uint8_t raw = static_cast<const uint8_t *>(s_gk_data)[r];
                        gkey = static_cast<uint64_t>(static_cast<int64_t>(
                                   static_cast<int8_t>(raw))) ^
                               0x8000000000000000ULL;
                    } else {
                        gkey = LoadInlineFixed64Key(inline_lk.keys, r, inline_lk.pair32 != 0u);
                    }
                    if (prev_gk_gid != kInvalidGroupId && gkey == prev_gk) {
                        gid = prev_gk_gid;
                    } else {
                        gid = ResolveInlineKeyGid(inline_lk, gkey);
                        prev_gk = gkey;
                        prev_gk_gid = gid;
                    }
                    active = (gid < num_groups);
                }
            } else {
                gid = ResolveDistinctRowGid(d_row_gids_or_null, d_slot_gid_or_null, i);
                active = (gid < num_groups);
                if (active) {
                    r = d_row_ids_or_null ? StreamLoadU32(&d_row_ids_or_null[i])
                                          : static_cast<uint32_t>(i);
                    active =
                        RowPassesFilter(global_filter, ad.has_filter ? ad.filter_bits : nullptr, r);
                    if constexpr (!kDirectU64) {
                        if (active && !ColRowValidFixed(col, r)) active = false;
                    }
                }
            }
            if (active) {
                val_ord = kDirectU64 ? StreamLoadU64(raw64 + r) : EncodeTotalOrderKey64Fixed(col, r);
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
                                if (use_direct_smem) {
                                    AtomicAddU64(&s_cnt[gid], 1ULL);
                                } else {
                                    const uint32_t cs = (gid ^ (gid >> 8u)) & (kBlockThreads - 1u);
                                    uint32_t cur_g =
                                        *reinterpret_cast<const volatile uint32_t *>(&s_gid[cs]);
                                    if (cur_g == kInvalidGroupId) {
                                        const uint32_t prev_g =
                                            atomicCAS(&s_gid[cs], kInvalidGroupId, gid);
                                        cur_g = (prev_g == kInvalidGroupId) ? gid : prev_g;
                                    }
                                    if (cur_g == gid) {
                                        AtomicAddU64(&s_cnt[cs], 1ULL);
                                    } else {
                                        AtomicAddU64(&d_counts_out[gid], 1ULL);
                                    }
                                }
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
                            const uint64_t cval = kDirectU64 ? ReadOnlyLoadU64(raw64 + crow)
                                                             : EncodeTotalOrderKey64Fixed(col, crow);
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
        if (use_direct_smem) {
            if (tid < num_groups && s_cnt[tid] != 0ULL) AtomicAddU64(&d_counts_out[tid], s_cnt[tid]);
        } else {
            const uint32_t g = s_gid[tid];
            if (g != kInvalidGroupId && s_cnt[tid] != 0ULL) {
                AtomicAddU64(&d_counts_out[g], s_cnt[tid]);
            }
        }
    }
}

// Single-group COUNT(DISTINCT) directly over weighted LocalDict entries across all segments of an
// all-LocalDict TENZZA_COL_VARCHAR_NATIVE_COMP column (~50x fewer items than scanning all rows!).

// 1-pass streaming GPU open-addressing hash-set distinct counter for ungrouped / grouped
// (num_groups <= 65536) VARCHAR values: packs (tag32 << 32) | row_id32 for single-group or
// (tag16 << 48) | (gid16 << 32) | row_id32 for multi-group with segment cursor & 1-entry cache.
__global__ void DistinctDirectLowGHashKernel(GaggAggDesc ad, const uint64_t *global_filter,
                                             const uint32_t *d_row_ids_or_null,
                                             const uint32_t *d_row_gids_or_null, uint64_t num_rows,
                                             uint32_t num_groups, uint64_t *d_entries,
                                             uint64_t cap_mask, uint64_t max_probe,
                                             uint64_t *d_counts_out, uint32_t *d_need_grow,
                                             const uint32_t *d_slot_gid_or_null = nullptr) {
    __shared__ uint64_t s_cnt[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const bool single_group = (num_groups == 1u);
    const bool use_smem_groups = (!single_group && num_groups <= kBlockThreads);
    if (use_smem_groups && tid < num_groups) s_cnt[tid] = 0ULL;
    if (use_smem_groups) __syncthreads();

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);

    uint64_t local_new = 0ULL;
    const GaggDeviceCol &col = ad.val_col;

    // Per-thread VNative segment cursor & 1-entry register dedup cache.
    uint32_t vn_seg_idx = 0xFFFFFFFFu;
    uint32_t vn_seg_base = 0xFFFFFFFFu;
    uint64_t vn_row_start = 0ULL;
    uint64_t vn_row_end = 0ULL;
    uint32_t vn_num_entries = 0u;
    uint8_t vn_bit_width = 0u;
    uint8_t vn_valid_kind = 0u;
    uint8_t vn_is_local_dict = 0u;
    const uint8_t *vn_packed = nullptr;
    const uint64_t *vn_vwords = nullptr;

    bool has_prev = false;
    uint32_t prev_gid = 0u;
    uint64_t prev_hash = 0ULL;
    uint32_t prev_row = kEmptyRowId;
    uint32_t prev_dict_code = 0xFFFFFFFFu;
    uint32_t iter = 0u;

    for (uint64_t i = row_begin + tid; i < row_end; i += kBlockThreads, ++iter) {
        if ((iter & 15u) == 0u &&
            *reinterpret_cast<const volatile uint32_t *>(d_need_grow) != 0u) {
            break;
        }
        const uint32_t gid = ResolveDistinctRowGid(d_row_gids_or_null, d_slot_gid_or_null, i);
        if (gid >= num_groups) continue;
        const uint32_t r = d_row_ids_or_null ? d_row_ids_or_null[i] : static_cast<uint32_t>(i);
        if (!RowPassesFilter(global_filter, ad.has_filter ? ad.filter_bits : nullptr, r)) continue;

        uint64_t val_hash = 0ULL;
        uint32_t dict_code_r = 0xFFFFFFFFu;
        bool is_flex_dict = false;
        if (col.is_flex_varchar != 0u) {
            const auto &fref = *col.d_flex;
            const auto &fc = fref.flex;
            if (fc.kind == 2 && fc.d_dict_codes != nullptr) {
                dict_code_r = NormGaggDictCode(fref, r);
                if (dict_code_r == 0xFFFFFFFFu) continue;
                is_flex_dict = true;
                val_hash = SplitMix64(static_cast<uint64_t>(dict_code_r));
            } else if (fc.kind == 1) {
                uint64_t r64 = static_cast<uint64_t>(r);
                if (!RemapFlexStrRow(fc, r64)) continue;
                if (vn_seg_idx == 0xFFFFFFFFu || r64 < vn_row_start || r64 >= vn_row_end) {
                    uint32_t r_in_seg_tmp = 0u;
                    const uint32_t sidx =
                        tenzza::storage::internal::FindVNativeSegDev(fc.vn, r64, r_in_seg_tmp);
                    if (sidx == 0xFFFFFFFFu) continue;
                    const auto &seg = fc.vn.d_segs[sidx];
                    vn_seg_idx = sidx;
                    vn_row_start = seg.row_start;
                    vn_row_end = seg.row_start + static_cast<uint64_t>(seg.row_count);
                    vn_seg_base =
                        (fref.d_ephemeral_dict_h64 != nullptr && sidx < fref.ephemeral_num_segs)
                            ? fref.d_ephemeral_seg_dict_base[sidx]
                            : 0xFFFFFFFFu;
                    vn_is_local_dict =
                        tenzza::storage::IsSingleSegDictFsst(fc.vn.num_segs, seg)
                            ? 2u
                            : (tenzza::storage::IsDictSeg(seg) ? 1u : 0u);
                    vn_bit_width = seg.bit_width;
                    vn_valid_kind = seg.valid_kind;
                    vn_num_entries = seg.num_entries;
                    vn_packed = fc.vn.d_packed ? (fc.vn.d_packed + seg.packed_off) : nullptr;
                    vn_vwords = (seg.valid_kind == TENZZA_VALID_BITMASK &&
                                 fc.vn.d_valid_bits != nullptr)
                                    ? (fc.vn.d_valid_bits + (seg.valid_off >> 3u))
                                    : nullptr;
                }
                const uint32_t r_in_seg = static_cast<uint32_t>(r64 - vn_row_start);
                if (vn_is_local_dict == 2u) {
                    if (!tenzza::tl::ValidityBitIsValid(vn_valid_kind, vn_vwords, r_in_seg)) continue;
                    const uint32_t code =
                        tenzza::tl::UnpackBitpackedU32(vn_packed, r_in_seg, vn_bit_width);
                    if (code == 0u || code >= vn_num_entries) continue;
                    val_hash = SplitMix64(static_cast<uint64_t>(code));
                } else if (vn_is_local_dict != 0u && vn_seg_base != 0xFFFFFFFFu) {
                    if (!tenzza::tl::ValidityBitIsValid(vn_valid_kind, vn_vwords, r_in_seg)) continue;
                    const uint32_t code =
                        tenzza::tl::UnpackBitpackedU32(vn_packed, r_in_seg, vn_bit_width);
                    if (code == 0u || code >= vn_num_entries) continue;
                    val_hash = fref.d_ephemeral_dict_h64[vn_seg_base + code];
                } else {
                    const uint64_t *sym_r = nullptr;
                    const uint8_t *slen_r = nullptr;
                    const auto sp_r = tenzza::storage::internal::ReadVNativeSegRowDev(
                        fc.vn, vn_seg_idx, r_in_seg, sym_r, slen_r);
                    if (sp_r.is_null != 0u) continue;
                    val_hash = tenzza::storage::internal::VNativeRowHash64Dev(sp_r, sym_r, slen_r);
                }
            } else {
                const uint64_t *sym_r = nullptr;
                const uint8_t *slen_r = nullptr;
                const auto sp_r = ReadGaggFlexStrRowDev(fref, r, sym_r, slen_r);
                if (sp_r.is_null != 0u) continue;
                val_hash = tenzza::storage::internal::VNativeRowHash64Dev(sp_r, sym_r, slen_r);
            }
        } else {
            if (!ColRowValid(col, r)) continue;
            val_hash = HashSingleValue(col, r);
        }

        if (has_prev && gid == prev_gid) {
            if (is_flex_dict) {
                if (dict_code_r == prev_dict_code) continue;
            } else if (val_hash == prev_hash &&
                       ((col.is_flex_varchar != 0u) ? VarcharRowsEqual(col, prev_row, r)
                                                    : SingleValuesEqual(col, prev_row, r))) {
                continue;
            }
        }
        has_prev = true;
        prev_gid = gid;
        prev_hash = val_hash;
        prev_row = r;
        prev_dict_code = dict_code_r;

        const uint64_t h64 =
            single_group ? val_hash
                         : CombineHash64(SplitMix64(static_cast<uint64_t>(gid)), val_hash);
        const uint32_t expected_hi32 =
            single_group ? static_cast<uint32_t>(h64 >> 32u)
                         : ((static_cast<uint32_t>(h64 >> 48u) << 16u) | (gid & 0xFFFFu));
        const uint64_t desired =
            (static_cast<uint64_t>(expected_hi32) << 32u) | static_cast<uint64_t>(r);

        uint64_t sl = h64 & cap_mask;
        bool done = false;
        for (uint64_t step = 0ULL; step < max_probe; ++step) {
            uint64_t cur = d_entries[sl];
            if (cur == kEmptyEntryU64) {
                const uint64_t prev = AtomicCasU64(&d_entries[sl], kEmptyEntryU64, desired);
                if (prev == kEmptyEntryU64) {
                    if (single_group) {
                        ++local_new;
                    } else if (use_smem_groups) {
                        AtomicAddU64(&s_cnt[gid], 1ULL);
                    } else {
                        AtomicAddU64(&d_counts_out[gid], 1ULL);
                    }
                    done = true;
                    break;
                }
                cur = prev;
            }
            if (static_cast<uint32_t>(cur >> 32u) == expected_hi32) {
                const uint32_t crow = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
                bool eq = false;
                if (is_flex_dict) {
                    eq = (NormGaggDictCode(*col.d_flex, crow) == dict_code_r);
                } else if (col.is_flex_varchar != 0u) {
                    eq = VarcharRowsEqual(col, crow, r);
                } else {
                    eq = SingleValuesEqual(col, crow, r);
                }
                if (eq) {
                    done = true;
                    break;
                }
            }
            sl = (sl + 1ULL) & cap_mask;
        }
        if (!done) {
            atomicOr(d_need_grow, 1u);
            break;
        }
    }

    if (single_group) {
        s_cnt[tid] = local_new;
        __syncthreads();
        for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
            if (tid < s) s_cnt[tid] += s_cnt[tid + s];
            __syncthreads();
        }
        if (tid == 0u && s_cnt[0] != 0ULL) AtomicAddU64(&d_counts_out[0], s_cnt[0]);
    } else if (use_smem_groups) {
        __syncthreads();
        if (tid < num_groups && s_cnt[tid] != 0ULL) AtomicAddU64(&d_counts_out[tid], s_cnt[tid]);
    }
}

__global__ void DistinctCompactValidKernel(GaggAggDesc ad, const uint64_t *global_filter,
                                           const uint32_t *d_row_ids_or_null,
                                           const uint32_t *d_row_gids_or_null, uint64_t num_rows,
                                           uint32_t *d_out_rows, uint32_t *d_out_gids,
                                           uint32_t *d_out_cnt,
                                           const uint32_t *d_slot_gid_or_null = nullptr) {
    __shared__ uint32_t s_scan[kBlockThreads];
    __shared__ uint32_t s_chunk[17];
    __shared__ uint32_t s_base;
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    const uint64_t *lfilt = ad.has_filter ? ad.filter_bits : nullptr;
    for (uint64_t base = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; base < num_rows;
         base += block_stride) {
        const uint64_t i = base + tid;
        uint32_t r = 0u;
        uint32_t gid = kInvalidGroupId;
        bool active = false;
        if (i < num_rows) {
            gid = ResolveDistinctRowGid(d_row_gids_or_null, d_slot_gid_or_null, i);
            if (gid != kInvalidGroupId) {
                r = d_row_ids_or_null ? d_row_ids_or_null[i] : static_cast<uint32_t>(i);
                active = RowPassesFilter(global_filter, lfilt, r) && ColRowValid(ad.val_col, r);
            }
        }
        const uint32_t pos =
            BlockCompactAlloc256(active ? 1u : 0u, d_out_cnt, s_scan, s_chunk, s_base);
        if (active) {
            d_out_rows[pos] = r;
            d_out_gids[pos] = gid;
        }
    }
}

__global__ void DistinctCountSortedKernel(GaggDeviceCol col, const uint32_t *d_val_rows,
                                          const uint32_t *d_val_gids, const uint32_t *d_sorted_idx,
                                          uint64_t n, uint64_t num_groups, uint64_t *d_counts_out) {
    __shared__ uint64_t s_cnt[kBlockThreads];
    __shared__ uint32_t s_gid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const bool single_g = (num_groups == 1ULL);
    const bool direct_smem = !single_g && (num_groups <= kBlockThreads);
    s_cnt[tid] = 0ULL;
    s_gid[tid] = kInvalidGroupId;
    __syncthreads();

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(n, row_begin, row_end);
    uint64_t local_single = 0ULL;
    uint32_t prev_gid = kInvalidGroupId;
    uint64_t prev_cnt = 0ULL;
    auto flush_gid = [&](uint32_t g, uint64_t c) {
        if (c == 0ULL) return;
        if (direct_smem) {
            AtomicAddU64(&s_cnt[g], c);
        } else {
            const uint32_t cs = (g ^ (g >> 8u)) & (kBlockThreads - 1u);
            uint32_t cg = *reinterpret_cast<const volatile uint32_t *>(&s_gid[cs]);
            if (cg == kInvalidGroupId) {
                const uint32_t pg = atomicCAS(&s_gid[cs], kInvalidGroupId, g);
                cg = (pg == kInvalidGroupId) ? g : pg;
            }
            if (cg == g) AtomicAddU64(&s_cnt[cs], c);
            else AtomicAddU64(&d_counts_out[g], c);
        }
    };

    for (uint64_t i = row_begin + tid; i < row_end; i += kBlockThreads) {
        const uint32_t cur_i = d_sorted_idx[i];
        const uint32_t gid = single_g ? 0u : d_val_gids[cur_i];
        bool is_new = (i == 0ULL);
        if (!is_new) {
            const uint32_t prev_i = d_sorted_idx[i - 1ULL];
            if ((!single_g && d_val_gids[prev_i] != gid) ||
                !SingleValuesEqual(col, d_val_rows[prev_i], d_val_rows[cur_i])) {
                is_new = true;
            }
        }
        if (is_new) {
            if (single_g) {
                ++local_single;
            } else if (gid == prev_gid) {
                ++prev_cnt;
            } else {
                flush_gid(prev_gid, prev_cnt);
                prev_gid = gid;
                prev_cnt = 1ULL;
            }
        }
    }
    if (single_g) s_cnt[tid] = local_single;
    else flush_gid(prev_gid, prev_cnt);
    __syncthreads();

    if (single_g) {
        for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
            if (tid < s) s_cnt[tid] += s_cnt[tid + s];
            __syncthreads();
        }
        if (tid == 0u && s_cnt[0] != 0ULL) AtomicAddU64(&d_counts_out[0], s_cnt[0]);
    } else if (direct_smem) {
        if (tid < num_groups && s_cnt[tid] != 0ULL) AtomicAddU64(&d_counts_out[tid], s_cnt[tid]);
    } else {
        const uint32_t g = s_gid[tid];
        if (g != kInvalidGroupId && s_cnt[tid] != 0ULL) AtomicAddU64(&d_counts_out[g], s_cnt[tid]);
    }
}

__global__ void DistinctGroupHashKernel(GaggDeviceCol col, const uint32_t *d_val_rows,
                                        const uint32_t *d_val_gids, uint64_t num_valid,
                                        uint64_t *d_entries, uint64_t cap_mask, uint64_t max_probe,
                                        uint64_t *d_counts_out, uint32_t *d_need_grow) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < num_valid;
         i += stride) {
        if (*reinterpret_cast<const volatile uint32_t *>(d_need_grow) != 0u) return;
        const uint32_t r = d_val_rows[i];
        const uint32_t gid = d_val_gids[i];
        const uint64_t h64 =
            CombineHash64(SplitMix64(static_cast<uint64_t>(gid)), HashSingleValue(col, r));
        const uint32_t tag = static_cast<uint32_t>(h64 >> 32u);
        const uint64_t desired = (static_cast<uint64_t>(tag) << 32u) | static_cast<uint64_t>(i);

        bool done = false;
        for (uint64_t step = 0ULL; step < max_probe; ++step) {
            const uint64_t sl = (h64 + step) & cap_mask;
            uint64_t cur = AtomicLoadU64(&d_entries[sl]);
            if (cur == kEmptyEntryU64) {
                const uint64_t prev = AtomicCasU64(&d_entries[sl], kEmptyEntryU64, desired);
                if (prev == kEmptyEntryU64) {
                    AtomicAddU64(&d_counts_out[gid], 1ULL);
                    done = true;
                    break;
                }
                cur = prev;
            }
            const uint32_t ctag = static_cast<uint32_t>(cur >> 32u);
            const uint32_t cidx = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
            if (ctag == tag && d_val_gids[cidx] == gid &&
                SingleValuesEqual(col, d_val_rows[cidx], r)) {
                done = true;
                break;
            }
        }
        if (!done) {
            atomicOr(d_need_grow, 1u);
            return;
        }
    }
}

__global__ void DistinctExtractOrdKeysKernel(GaggDeviceCol col, const uint32_t *d_val_rows,
                                             uint64_t n, uint64_t *d_ord_out,
                                             uint32_t *d_idx_out) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += stride) {
        d_ord_out[i] = EncodeTotalOrderKey64(col, d_val_rows[i]);
        d_idx_out[i] = static_cast<uint32_t>(i);
    }
}

__global__ void GatherU32Kernel(const uint32_t *src, const uint32_t *idx, uint64_t n,
                                uint32_t *dst) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += stride) {
        dst[i] = src[idx[i]];
    }
}

__global__ void FillArangeU32Kernel(uint32_t *dst, uint64_t n) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += stride) {
        dst[i] = static_cast<uint32_t>(i);
    }
}


__global__ void DistinctCountPositiveWeightsKernel(const uint32_t *__restrict__ d_w,
                                                   uint32_t num_entries, uint64_t *d_out) {
    __shared__ uint64_t s_cnt[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    uint64_t b0 = 0ULL, b1 = 0ULL;
    ComputeBlockRowChunk(static_cast<uint64_t>(num_entries - 1u), b0, b1);
    uint64_t loc = 0ULL;
    for (uint64_t i = b0 + tid; i < b1; i += kBlockThreads) {
        if (StreamLoadU32(&d_w[i + 1ULL]) > 0u) ++loc;
    }
    s_cnt[tid] = loc;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) s_cnt[tid] += s_cnt[tid + s];
        __syncthreads();
    }
    if (tid == 0u && s_cnt[0] != 0ULL) AtomicAddU64(d_out, s_cnt[0]);
}


} // namespace
} // namespace tenzza::agg
