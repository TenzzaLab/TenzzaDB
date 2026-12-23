// SPDX-License-Identifier: Apache-2.0
// 3-tier exact COUNT(DISTINCT) kernels, inline-key direct-fixed64 fast path, and orchestrator.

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
                                            uint32_t *d_has_any) {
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
        if (d_row_gids_or_null != nullptr && d_row_gids_or_null[i] == kInvalidGroupId) continue;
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
                                        uint32_t *d_bitset) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < num_rows;
         i += stride) {
        const uint32_t gid = d_row_gids_or_null ? d_row_gids_or_null[i] : 0u;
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
                                            uint64_t words_per_group, uint32_t *d_bitset) {
    const auto &fref = *ad.val_col.d_flex;
    const auto &fc = fref.flex;
    if (fc.d_dict_codes == nullptr) return;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < num_rows;
         i += stride) {
        const uint32_t gid = d_row_gids_or_null ? d_row_gids_or_null[i] : 0u;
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
                                           uint64_t *d_mask) {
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
        const uint32_t gid =
            d_row_gids_or_null ? StreamLoadU32(&d_row_gids_or_null[i]) : 0u;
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
                                            uint64_t *d_mask) {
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
        const uint32_t gid =
            d_row_gids_or_null ? StreamLoadU32(&d_row_gids_or_null[i]) : 0u;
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
                                                  uint64_t *d_counts_out, uint32_t *d_ctrl) {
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
            if (d_row_gids_or_null != nullptr && d_row_gids_or_null[i] == kInvalidGroupId) {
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
                                                 uint32_t *d_need_grow) {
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
        const uint32_t gid = d_row_gids_or_null ? d_row_gids_or_null[i] : 0u;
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
                                                InlineKeyGidLookup inline_lk = {}) {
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
                gid = d_row_gids_or_null ? StreamLoadU32(&d_row_gids_or_null[i]) : 0u;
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
__global__ void DistinctLocalDictEntriesKernel(
    tenzza::storage::internal::VNativeColView vn, const uint32_t *d_local_weights,
    const uint32_t *d_ld_prefix, uint32_t num_segs, uint32_t total_entries, uint64_t *d_entries,
    uint64_t cap_mask, uint64_t max_probe, uint64_t *d_counts_out, uint32_t *d_ctrl) {
    // d_ctrl[0] = need_grow flag, d_ctrl[1] = empty-string "" seen flag
    __shared__ uint64_t s_cnt[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    uint64_t entry_begin = 0ULL;
    uint64_t entry_end = 0ULL;
    ComputeBlockRowChunk(static_cast<uint64_t>(total_entries), entry_begin, entry_end);

    uint64_t local_new = 0ULL;
    uint32_t cur_s = 0xFFFFFFFFu;
    uint32_t cur_base = 0u;
    uint32_t cur_end = 0u;
    uint32_t cur_num_entries = 0u;
    uint32_t cur_empty_code = 0xFFFFFFFFu;
    uint32_t cur_bytes_len = 0u;
    uint64_t cur_weights_off = 0ULL;
    const uint32_t *cur_idx_buf = nullptr;
    const uint8_t *cur_seg_bytes = nullptr;
    uint32_t iter = 0u;

    for (uint64_t e64 = entry_begin + tid; e64 < entry_end; e64 += kBlockThreads, ++iter) {
        if ((iter & 15u) == 0u &&
            *reinterpret_cast<const volatile uint32_t *>(&d_ctrl[0]) != 0u) {
            break;
        }
        const uint32_t eid = static_cast<uint32_t>(e64);
        if (cur_s == 0xFFFFFFFFu || eid < cur_base || eid >= cur_end) {
            uint32_t s = 0u;
            if (cur_s != 0xFFFFFFFFu && cur_s + 1u < num_segs && eid >= cur_end &&
                eid < d_ld_prefix[cur_s + 2u]) {
                s = cur_s + 1u;
            } else {
                uint32_t lo = 0u;
                uint32_t hi = num_segs;
                while (lo + 1u < hi) {
                    const uint32_t mid = lo + ((hi - lo) >> 1u);
                    if (d_ld_prefix[mid] <= eid) lo = mid;
                    else hi = mid;
                }
                s = lo;
            }
            cur_s = s;
            cur_base = d_ld_prefix[s];
            cur_end = d_ld_prefix[s + 1u];
            const auto &seg = vn.d_segs[s];
            cur_num_entries = seg.num_entries;
            cur_empty_code = seg.empty_code;
            cur_bytes_len = seg.bytes_len;
            cur_weights_off = seg.weights_off;
            cur_idx_buf = vn.d_idx ? (vn.d_idx + seg.idx_off) : nullptr;
            cur_seg_bytes = vn.d_bytes ? (vn.d_bytes + seg.bytes_off) : nullptr;
        }
        const uint32_t code = eid - cur_base;
        if (code == 0u || code >= cur_num_entries) continue; // code 0 is NULL
        if (d_local_weights[cur_weights_off + code] == 0u) continue; // unreferenced entry

        const auto sp = tenzza::tl::VarcharNativeReadLocalDictEntry(
            code, cur_num_entries, cur_empty_code, cur_bytes_len, cur_idx_buf, cur_seg_bytes);
        if (sp.is_null != 0u) continue;
        if (sp.len == 0u) {
            if (*reinterpret_cast<const volatile uint32_t *>(&d_ctrl[1]) == 0u) {
                if (atomicCAS(&d_ctrl[1], 0u, 1u) == 0u) ++local_new;
            }
            continue;
        }

        const uint64_t h64 = FastHashBytes64Exact(sp.ptr, sp.len);
        const uint32_t tag32 = static_cast<uint32_t>(h64 >> 32u);
        const uint64_t desired = (static_cast<uint64_t>(tag32) << 32u) | static_cast<uint64_t>(eid);

        uint64_t sl = h64 & cap_mask;
        bool done = false;
        for (uint64_t step = 0ULL; step < max_probe; ++step) {
            uint64_t cur = d_entries[sl];
            if (cur == kEmptyEntryU64) {
                const uint64_t prev = AtomicCasU64(&d_entries[sl], kEmptyEntryU64, desired);
                if (prev == kEmptyEntryU64) {
                    ++local_new;
                    done = true;
                    break;
                }
                cur = prev;
            }
            if (static_cast<uint32_t>(cur >> 32u) == tag32) {
                const uint32_t ceid = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
                if (ceid == eid) {
                    done = true;
                    break;
                }
                uint32_t cs = cur_s;
                if (ceid < cur_base || ceid >= cur_end) {
                    uint32_t lo = 0u;
                    uint32_t hi = num_segs;
                    while (lo + 1u < hi) {
                        const uint32_t mid = lo + ((hi - lo) >> 1u);
                        if (d_ld_prefix[mid] <= ceid) lo = mid;
                        else hi = mid;
                    }
                    cs = lo;
                }
                const uint32_t ccode = ceid - d_ld_prefix[cs];
                const auto csp = ReadVNativeLocalDictSpanByCode(vn, cs, ccode);
                if (csp.len == sp.len) {
                    bool eq = true;
                    const uint8_t *pa = csp.ptr;
                    const uint8_t *pb = sp.ptr;
                    for (uint32_t bi = 0u; bi < sp.len; ++bi) {
                        if (pa[bi] != pb[bi]) {
                            eq = false;
                            break;
                        }
                    }
                    if (eq) {
                        done = true;
                        break;
                    }
                }
            }
            sl = (sl + 1ULL) & cap_mask;
        }
        if (!done) {
            atomicOr(&d_ctrl[0], 1u);
            break;
        }
    }

    s_cnt[tid] = local_new;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) s_cnt[tid] += s_cnt[tid + s];
        __syncthreads();
    }
    if (tid == 0u && s_cnt[0] != 0ULL) AtomicAddU64(&d_counts_out[0], s_cnt[0]);
}

// 1-pass streaming GPU open-addressing hash-set distinct counter for ungrouped / grouped
// (num_groups <= 65536) VARCHAR values: packs (tag32 << 32) | row_id32 for single-group or
// (tag16 << 48) | (gid16 << 32) | row_id32 for multi-group with segment cursor & 1-entry cache.
__global__ void DistinctDirectLowGHashKernel(GaggAggDesc ad, const uint64_t *global_filter,
                                             const uint32_t *d_row_ids_or_null,
                                             const uint32_t *d_row_gids_or_null, uint64_t num_rows,
                                             uint32_t num_groups, uint64_t *d_entries,
                                             uint64_t cap_mask, uint64_t max_probe,
                                             uint64_t *d_counts_out, uint32_t *d_need_grow) {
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
        const uint32_t gid = d_row_gids_or_null ? d_row_gids_or_null[i] : 0u;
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
                        (seg.encoding == TENZZA_VNATIVE_SEG_DICT_FSST && fc.vn.num_segs == 1u)
                            ? 2u
                            : ((seg.encoding == TENZZA_VNATIVE_SEG_LOCAL_DICT) ? 1u : 0u);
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
                                           uint32_t *d_out_cnt) {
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
            gid = d_row_gids_or_null ? d_row_gids_or_null[i] : 0u;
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

} // namespace

int32_t TryComputeDistinctDirectFixed64InlineKey(
    hipStream_t stream, uint8_t *h_meta, const GaggAggDesc &agg, const uint64_t *d_global_filter,
    const uint32_t *d_row_ids_or_null, const InlineKeyGidLookup &inline_lk, uint64_t num_rows,
    uint64_t num_groups, uint64_t *d_distinct_counts_out, ScratchBudgetTracker &tracker) {
    if (agg.distinct_tier_hint == TENZZA_AGG_DISTINCT_SORT_DEDUP || num_groups <= 1ULL ||
        num_groups > 65536ULL || num_rows < 65536ULL || num_rows >= 0xFFFFFFFFULL ||
        agg.val_col.dtype == TENZZA_DTYPE_I128 || agg.val_transform != TENZZA_AGG_VAL_IDENTITY ||
        agg.val_col.is_flex_varchar != 0u || agg.val_col.data == nullptr ||
        !IsFixed64EncodableDType(agg.val_col.dtype) || CanPackDistinctValAsU32(agg.val_col)) {
        return TENZZA_AGG_ERR_UNSUPPORTED;
    }

    uint64_t max_ht_bytes = 0ULL;
    const uint64_t total_b = tenzza::runtime::hw::GetGpuDeviceProfile(-1).total_vram_bytes;
    if (tracker.budget_bytes > 0ULL) {
        max_ht_bytes = (tracker.budget_bytes > tracker.current_bytes)
                           ? ((tracker.budget_bytes - tracker.current_bytes) * 3ULL) / 4ULL
                           : 0ULL;
    } else {
        max_ht_bytes = (total_b > 0ULL) ? (total_b / 3ULL) : (2ULL << 30);
    }
    const uint64_t pool_safe_bytes =
        std::min<uint64_t>(1024ULL << 20, std::max<uint64_t>(256ULL << 20, total_b / 24ULL));
    const uint64_t capped_ht_bytes = std::min<uint64_t>(max_ht_bytes, pool_safe_bytes);
    constexpr size_t kSlotBytes = sizeof(DistinctSlot128);
    constexpr uint64_t kMaxDirectDistinctCap = 134217728ULL;
    const uint64_t max_needed_cap =
        std::min<uint64_t>(kMaxDirectDistinctCap,
                           NextPow2(std::max<uint64_t>(4096ULL, num_rows * 2ULL)));
    const uint64_t init_target =
        std::max<uint64_t>(std::max<uint64_t>(4096ULL, num_rows / 4ULL), num_groups * 2ULL);
    uint64_t ht_cap = NextPow2(std::min<uint64_t>(init_target, 33554432ULL));
    while (ht_cap > 4096ULL &&
           (ht_cap * kSlotBytes > capped_ht_bytes ||
            !tracker.CanReserve(ht_cap * kSlotBytes + 4096ULL))) {
        ht_cap >>= 1u;
    }

    DeviceBuf d_ctrl;
    if (capped_ht_bytes < ht_cap * kSlotBytes ||
        !tracker.CanReserve(ht_cap * kSlotBytes + 4096ULL) ||
        !d_ctrl.Alloc(sizeof(uint32_t) * 2u, &tracker)) {
        return TENZZA_AGG_ERR_UNSUPPORTED;
    }

    DeviceBuf d_entries;
    const uint32_t dgrid = std::min<uint32_t>(
        kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(num_rows)));
    const bool direct_u64 =
        (agg.val_col.has_nulls == 0u) &&
        (agg.val_col.dtype == TENZZA_DTYPE_I64 || agg.val_col.dtype == TENZZA_DTYPE_U64) &&
        (agg.val_col.fixed_width == 0u || agg.val_col.fixed_width == 8u);
    while (ht_cap <= max_needed_cap && ht_cap * kSlotBytes <= capped_ht_bytes &&
           tracker.CanReserve(ht_cap * kSlotBytes)) {
        if (!d_entries.Alloc(static_cast<size_t>(ht_cap) * kSlotBytes, &tracker)) {
            break;
        }
        if (HipFail(hipMemsetAsync(d_entries.ptr, 0xFF, static_cast<size_t>(ht_cap) * kSlotBytes,
                                   stream)) ||
            HipFail(hipMemsetAsync(d_ctrl.ptr, 0, sizeof(uint32_t) * 2u, stream)) ||
            HipFail(hipMemsetAsync(d_distinct_counts_out, 0,
                                   static_cast<size_t>(num_groups) * sizeof(uint64_t), stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        const bool is_last_try = (ht_cap >= max_needed_cap) ||
                                 ((ht_cap << 1u) > max_needed_cap) ||
                                 ((ht_cap << 1u) * kSlotBytes > capped_ht_bytes);
        const uint64_t max_probe =
            is_last_try ? std::min<uint64_t>(ht_cap, 512ULL) : std::min<uint64_t>(ht_cap, 256ULL);
        if (direct_u64) {
            DistinctDirectFixed64HashKernel<true, false, true>
                <<<dgrid, kBlockThreads, 0, stream>>>(
                    agg, d_global_filter, d_row_ids_or_null, nullptr, num_rows,
                    static_cast<uint32_t>(num_groups), d_entries.As<DistinctSlot128>(),
                    ht_cap - 1ULL, max_probe, d_distinct_counts_out, d_ctrl.As<uint32_t>(), 0u, 0u,
                    inline_lk);
        } else {
            DistinctDirectFixed64HashKernel<false, false, true>
                <<<dgrid, kBlockThreads, 0, stream>>>(
                    agg, d_global_filter, d_row_ids_or_null, nullptr, num_rows,
                    static_cast<uint32_t>(num_groups), d_entries.As<DistinctSlot128>(),
                    ht_cap - 1ULL, max_probe, d_distinct_counts_out, d_ctrl.As<uint32_t>(), 0u, 0u,
                    inline_lk);
        }
        uint32_t grow = 0u;
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(h_meta, d_ctrl.ptr, sizeof(uint32_t), hipMemcpyDeviceToHost,
                                   stream)) ||
            !SyncStream(stream)) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        std::memcpy(&grow, h_meta, sizeof(uint32_t));
        if (grow == 0u) return TENZZA_AGG_OK;
        if (is_last_try) {
            for (uint32_t num_parts : {2u, 4u}) {
                if (HipFail(hipMemsetAsync(d_distinct_counts_out, 0,
                                           static_cast<size_t>(num_groups) * sizeof(uint64_t),
                                           stream))) {
                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                }
                bool parts_ok = true;
                for (uint32_t pid = 0u; pid < num_parts; ++pid) {
                    if (HipFail(hipMemsetAsync(d_entries.ptr, 0xFF,
                                               static_cast<size_t>(ht_cap) * kSlotBytes, stream)) ||
                        HipFail(hipMemsetAsync(d_ctrl.ptr, 0, sizeof(uint32_t) * 2u, stream))) {
                        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                    }
                    if (direct_u64) {
                        DistinctDirectFixed64HashKernel<true, true, true>
                            <<<dgrid, kBlockThreads, 0, stream>>>(
                                agg, d_global_filter, d_row_ids_or_null, nullptr, num_rows,
                                static_cast<uint32_t>(num_groups), d_entries.As<DistinctSlot128>(),
                                ht_cap - 1ULL, std::min<uint64_t>(ht_cap, 512ULL),
                                d_distinct_counts_out, d_ctrl.As<uint32_t>(), num_parts - 1u, pid,
                                inline_lk);
                    } else {
                        DistinctDirectFixed64HashKernel<false, true, true>
                            <<<dgrid, kBlockThreads, 0, stream>>>(
                                agg, d_global_filter, d_row_ids_or_null, nullptr, num_rows,
                                static_cast<uint32_t>(num_groups), d_entries.As<DistinctSlot128>(),
                                ht_cap - 1ULL, std::min<uint64_t>(ht_cap, 512ULL),
                                d_distinct_counts_out, d_ctrl.As<uint32_t>(), num_parts - 1u, pid,
                                inline_lk);
                    }
                    uint32_t pgrow = 0u;
                    if (HipFail(hipGetLastError()) ||
                        HipFail(hipMemcpyAsync(h_meta, d_ctrl.ptr, sizeof(uint32_t),
                                               hipMemcpyDeviceToHost, stream)) ||
                        !SyncStream(stream)) {
                        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                    }
                    std::memcpy(&pgrow, h_meta, sizeof(uint32_t));
                    if (pgrow != 0u) {
                        parts_ok = false;
                        break;
                    }
                }
                if (parts_ok) return TENZZA_AGG_OK;
            }
            break;
        }
        d_entries.Reset();
        const uint64_t next_cap = ht_cap << 1u;
        if (next_cap <= ht_cap) break;
        ht_cap = next_cap;
    }
    return TENZZA_AGG_ERR_UNSUPPORTED;
}

// Helper: Runs exact hash aggregation on a row subset (or full table) for A7.

// ---------------------------------------------------------------------------
// 3-Tier COUNT(DISTINCT) Orchestrator
// ---------------------------------------------------------------------------

namespace {

// Converts verified column [mn, mx] integer bounds into exact EncodeTotalOrderKey64Fixed
// order-key bounds [min_ord_out, max_ord_out] with zero signed/unsigned wraparound or overflow.
bool TryEncodeExactIntDomainOrd(int32_t dtype, int64_t mn, int64_t mx, uint64_t &min_ord_out,
                                uint64_t &max_ord_out) {
    if (mn > mx) return false;
    switch (dtype) {
    case TENZZA_DTYPE_BOOL:
        min_ord_out = 0ULL;
        max_ord_out = 1ULL;
        return true;
    case TENZZA_DTYPE_I8:
        if (mn < -128LL || mx > 127LL) return false;
        min_ord_out = tenzza::expr::inlined::SignedOrderBits<uint8_t>(mn);
        max_ord_out = tenzza::expr::inlined::SignedOrderBits<uint8_t>(mx);
        return min_ord_out <= max_ord_out;
    case TENZZA_DTYPE_I16:
        if (mn < -32768LL || mx > 32767LL) return false;
        min_ord_out = tenzza::expr::inlined::SignedOrderBits<uint16_t>(mn);
        max_ord_out = tenzza::expr::inlined::SignedOrderBits<uint16_t>(mx);
        return min_ord_out <= max_ord_out;
    case TENZZA_DTYPE_I32:
        if (mn < static_cast<int64_t>(INT32_MIN) || mx > static_cast<int64_t>(INT32_MAX)) {
            return false;
        }
        min_ord_out = tenzza::expr::inlined::SignedOrderBits<uint32_t>(mn);
        max_ord_out = tenzza::expr::inlined::SignedOrderBits<uint32_t>(mx);
        return min_ord_out <= max_ord_out;
    case TENZZA_DTYPE_I64:
        min_ord_out = tenzza::expr::inlined::SignedOrderBits<uint64_t>(mn);
        max_ord_out = tenzza::expr::inlined::SignedOrderBits<uint64_t>(mx);
        return min_ord_out <= max_ord_out;
    case TENZZA_DTYPE_U8:
        if (mn < 0LL || mx > 255LL) return false;
        min_ord_out = static_cast<uint64_t>(mn);
        max_ord_out = static_cast<uint64_t>(mx);
        return true;
    case TENZZA_DTYPE_U16:
        if (mn < 0LL || mx > 65535LL) return false;
        min_ord_out = static_cast<uint64_t>(mn);
        max_ord_out = static_cast<uint64_t>(mx);
        return true;
    case TENZZA_DTYPE_U32:
        if (mn < 0LL || mx > 0xFFFFFFFFLL) return false;
        min_ord_out = static_cast<uint64_t>(mn);
        max_ord_out = static_cast<uint64_t>(mx);
        return true;
    case TENZZA_DTYPE_U64:
        if (mn < 0LL) return false;
        min_ord_out = static_cast<uint64_t>(mn);
        max_ord_out = static_cast<uint64_t>(mx);
        return true;
    default:
        return false;
    }
}

// Resolves exact column-wide order-key domain [min_ord, max_ord] from resident GpuFixedCompCol /
// GpuFixedCol metadata (or BOOL type domain) to short-circuit DistinctFindIntDomainKernel.
bool TryLookupResidentIntDomainOrd(const GaggAggDesc &agg, uint64_t &min_ord_out,
                                   uint64_t &max_ord_out, bool &all_null_out,
                                   uint64_t &col_rows_out) {
    min_ord_out = 0ULL;
    max_ord_out = 0ULL;
    all_null_out = false;
    col_rows_out = 0ULL;
    if (agg.val_transform != TENZZA_AGG_VAL_IDENTITY ||
        agg.val_col.val_transform != TENZZA_AGG_VAL_IDENTITY ||
        agg.val_col.is_flex_varchar != 0u) {
        return false;
    }
    if (agg.val_col.dtype == TENZZA_DTYPE_BOOL) {
        min_ord_out = 0ULL;
        max_ord_out = 1ULL;
        col_rows_out = agg.val_col.row_count;
        return true;
    }
    if (agg.val_col.fixed_width == 0u || agg.val_col.data == nullptr ||
        !IsIntegerDType(agg.val_col.dtype)) {
        return false;
    }
    auto &store = tenzza::storage::internal::Store();
    tenzza::runtime::lock_order::ScopedLockLevel lock_guard(
        tenzza::runtime::lock_order::kStoreMu);
    std::lock_guard<std::mutex> lk(store.mu);
    for (const auto &kv : store.cols) {
        const auto &entry = kv.second;
        if (!entry) continue;
        if (entry->layout == TENZZA_COL_FIXED_COMP && entry->fixed_comp &&
            entry->fixed_comp->total_rows >= agg.val_col.row_count &&
            (entry->fixed_comp->d_payload == agg.val_col.data ||
             (entry->fixed_comp->lazy_flat &&
              entry->fixed_comp->lazy_flat->d_data == agg.val_col.data))) {
            const auto &fc = *entry->fixed_comp;
            if (fc.num_segs > 0u && fc.h_segs.size() == fc.num_segs) {
                bool all_null = true;
                for (const auto &seg : fc.h_segs) {
                    if (seg.encoding != TENZZA_FIXED_SEG_CONST_ALL_NULL &&
                        seg.valid_kind != TENZZA_VALID_ALL_NULL) {
                        all_null = false;
                        break;
                    }
                }
                if (all_null) {
                    all_null_out = true;
                    col_rows_out = fc.total_rows;
                    return true;
                }
            }
            if (fc.has_minmax &&
                TryEncodeExactIntDomainOrd(agg.val_col.dtype, fc.min_val, fc.max_val, min_ord_out,
                                           max_ord_out)) {
                col_rows_out = fc.total_rows;
                return true;
            }
            return false;
        }
        if (entry->layout == TENZZA_COL_FIXED && entry->fixed &&
            entry->fixed->d_data == agg.val_col.data &&
            entry->fixed->rows >= agg.val_col.row_count) {
            const auto &fg = *entry->fixed;
            if (TryEncodeExactIntDomainOrd(agg.val_col.dtype, fg.min_val, fg.max_val, min_ord_out,
                                           max_ord_out)) {
                col_rows_out = fg.rows;
                return true;
            }
            return false;
        }
    }
    return false;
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

int32_t ComputeCountDistinctForGroups(hipStream_t stream, uint8_t *h_meta, const GaggAggDesc &agg,
                                      const uint64_t *d_global_filter,
                                      const uint32_t *d_row_ids_or_null,
                                      const uint32_t *d_row_gids, uint64_t num_rows,
                                      uint64_t num_groups, uint64_t *d_distinct_counts_out,
                                      ScratchBudgetTracker &tracker) {
    if (num_groups == 0ULL) return TENZZA_AGG_OK;
    if (HipFail(hipMemsetAsync(d_distinct_counts_out, 0,
                               static_cast<size_t>(num_groups) * sizeof(uint64_t), stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    if (num_rows == 0ULL) return TENZZA_AGG_OK;

    const int32_t hint = agg.distinct_tier_hint;
    const bool is_int_or_bool =
        IsIntegerDType(agg.val_col.dtype) || agg.val_col.dtype == TENZZA_DTYPE_BOOL ||
        agg.val_col.val_transform != TENZZA_AGG_VAL_IDENTITY;

    // Tier 0: Single-group LocalDict-only COUNT(DISTINCT) over weighted dictionary entries of an
    // all-LocalDict TENZZA_COL_VARCHAR_NATIVE_COMP column (avoids scanning 100M rows when ~1-2M entries!).
    if (num_groups == 1ULL && d_global_filter == nullptr && d_row_ids_or_null == nullptr &&
        d_row_gids == nullptr && agg.has_filter == 0u &&
        agg.val_transform == TENZZA_AGG_VAL_IDENTITY && hint != TENZZA_AGG_DISTINCT_SORT_DEDUP &&
        agg.val_col.is_flex_varchar == 1u && agg.host_vnative != nullptr &&
        agg.host_vnative->d_local_weights != nullptr && agg.host_vnative->num_segs > 0u &&
        agg.host_vnative->h_segs.size() == agg.host_vnative->num_segs &&
        agg.host_vnative->total_rows == num_rows) {
        const auto *vn = agg.host_vnative;
        if (vn->num_segs == 1u && vn->h_segs[0].encoding == TENZZA_VNATIVE_SEG_DICT_FSST) {
            const auto &seg0 = vn->h_segs[0];
            if (seg0.valid_kind != TENZZA_VALID_ALL_NULL && seg0.num_entries > 1u) {
                const uint32_t g = std::min<uint32_t>(
                    kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(seg0.num_entries - 1u)));
                DistinctCountPositiveWeightsKernel<<<g, kBlockThreads, 0, stream>>>(
                    vn->d_local_weights + seg0.weights_off, seg0.num_entries, d_distinct_counts_out);
                if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            return TENZZA_AGG_OK;
        }
        bool all_ld = true;
        uint64_t total_entries = 0ULL;
        std::vector<uint32_t> h_ld_prefix;
        h_ld_prefix.reserve(static_cast<size_t>(vn->num_segs) + 1u);
        h_ld_prefix.push_back(0u);
        for (uint32_t s = 0u; s < vn->num_segs; ++s) {
            const auto &seg = vn->h_segs[s];
            if (seg.encoding != TENZZA_VNATIVE_SEG_LOCAL_DICT) {
                all_ld = false;
                break;
            }
            if (total_entries > 0x7FFFFFFFULL - static_cast<uint64_t>(seg.num_entries)) {
                all_ld = false;
                break;
            }
            total_entries += static_cast<uint64_t>(seg.num_entries);
            h_ld_prefix.push_back(static_cast<uint32_t>(total_entries));
        }
        if (all_ld && total_entries <= 67108864ULL) {
            if (total_entries == 0ULL) {
                return TENZZA_AGG_OK;
            }
            uint64_t max_ld_bytes = 0ULL;
            if (tracker.budget_bytes > 0ULL) {
                max_ld_bytes = (tracker.budget_bytes > tracker.current_bytes)
                                   ? ((tracker.budget_bytes - tracker.current_bytes) * 3ULL) / 4ULL
                                   : 0ULL;
            } else {
                const uint64_t total_b = tenzza::runtime::hw::GetGpuDeviceProfile(-1).total_vram_bytes;
                max_ld_bytes = (total_b > 0ULL) ? (total_b / 3ULL) : (2ULL << 30);
            }
            const uint64_t max_ld_cap =
                std::min<uint64_t>(134217728ULL, NextPow2(std::max<uint64_t>(256ULL, total_entries * 4ULL)));
            uint64_t ht_cap = NextPow2(std::max<uint64_t>(256ULL, total_entries * 2ULL));
            while (ht_cap > 256ULL &&
                   (ht_cap * sizeof(uint64_t) > max_ld_bytes ||
                    !tracker.CanReserve(ht_cap * sizeof(uint64_t) + 8192ULL))) {
                ht_cap >>= 1u;
            }
            DeviceBuf d_ld_prefix;
            DeviceBuf d_ctrl;
            const size_t pfx_bytes = h_ld_prefix.size() * sizeof(uint32_t);
            if (ht_cap * sizeof(uint64_t) <= max_ld_bytes &&
                tracker.CanReserve(ht_cap * sizeof(uint64_t) + AlignUp(pfx_bytes) + 4096ULL) &&
                d_ld_prefix.Alloc(pfx_bytes, &tracker) &&
                d_ctrl.Alloc(sizeof(uint32_t) * 2u, &tracker) &&
                StageH2DAsync(d_ld_prefix.ptr, h_ld_prefix.data(), pfx_bytes, stream)) {
                DeviceBuf d_entries;
                const auto vn_view = tenzza::storage::internal::MakeVNativeColView(*vn);
                const uint32_t ldgrid = std::min<uint32_t>(
                    kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(total_entries)));
                while (ht_cap <= max_ld_cap && ht_cap * sizeof(uint64_t) <= max_ld_bytes &&
                       tracker.CanReserve(ht_cap * sizeof(uint64_t))) {
                    if (!d_entries.Alloc(static_cast<size_t>(ht_cap) * sizeof(uint64_t), &tracker)) {
                        break;
                    }
                    if (HipFail(hipMemsetAsync(d_entries.ptr, 0xFF,
                                               static_cast<size_t>(ht_cap) * sizeof(uint64_t),
                                               stream)) ||
                        HipFail(hipMemsetAsync(d_ctrl.ptr, 0, sizeof(uint32_t) * 2u, stream)) ||
                        HipFail(hipMemsetAsync(d_distinct_counts_out, 0, sizeof(uint64_t), stream))) {
                        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                    }
                    const bool is_last = (ht_cap >= max_ld_cap) || ((ht_cap << 1u) > max_ld_cap) ||
                                         ((ht_cap << 1u) * sizeof(uint64_t) > max_ld_bytes);
                    const uint64_t max_probe =
                        is_last ? std::min<uint64_t>(ht_cap, 512ULL)
                                : std::min<uint64_t>(ht_cap, 128ULL);
                    DistinctLocalDictEntriesKernel<<<ldgrid, kBlockThreads, 0, stream>>>(
                        vn_view, vn->d_local_weights, d_ld_prefix.As<uint32_t>(), vn->num_segs,
                        static_cast<uint32_t>(total_entries), d_entries.As<uint64_t>(),
                        ht_cap - 1ULL, max_probe, d_distinct_counts_out, d_ctrl.As<uint32_t>());
                    uint32_t grow = 0u;
                    if (HipFail(hipGetLastError()) ||
                        HipFail(hipMemcpyAsync(h_meta, d_ctrl.ptr, sizeof(uint32_t),
                                               hipMemcpyDeviceToHost, stream)) ||
                        !SyncStream(stream)) {
                        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                    }
                    std::memcpy(&grow, h_meta, sizeof(uint32_t));
                    if (grow == 0u) return TENZZA_AGG_OK;
                    d_entries.Reset();
                    if (is_last) break;
                    ht_cap <<= 1u;
                }
                d_entries.Reset();
                if (HipFail(hipMemsetAsync(d_distinct_counts_out, 0, sizeof(uint64_t), stream))) {
                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                }
            }
        }
    }

    // Tier 0b: Filtered (G == 1) & Small-G (2 <= G <= 64) LocalDict active-entry dedup.
    if (num_groups <= 64ULL && agg.val_col.is_flex_varchar == 1u && agg.host_vnative != nullptr &&
        agg.val_transform == TENZZA_AGG_VAL_IDENTITY && hint != TENZZA_AGG_DISTINCT_SORT_DEDUP) {
        alignas(64) uint8_t ld_h_meta[1024];
        bool ld_done = false;
        const int32_t ld_rc = TryRunLocalDictBitsetDistinct(
            stream, ld_h_meta, agg, d_global_filter, d_row_ids_or_null, d_row_gids, num_rows,
            num_groups, d_distinct_counts_out, tracker, ld_done);
        if (ld_rc != TENZZA_AGG_OK) {
            (void)hipStreamSynchronize(stream);
            return ld_rc;
        }
        if (ld_done) return TENZZA_AGG_OK;
    }

    // Tier 1: Universal Small-Domain Bitmask (64-bit / 256-bit) & General Dense Bitset.
    // Short-circuit the full-column DistinctFindIntDomainKernel scan whenever resident
    // GpuFixedCompCol / GpuFixedCol metadata (or BOOL type) already provides exact [min_ord, max_ord].
    if (is_int_or_bool &&
        (hint == TENZZA_AGG_DISTINCT_BITSET || hint == TENZZA_AGG_DISTINCT_AUTO)) {
        const uint64_t max_dom = (hint == TENZZA_AGG_DISTINCT_BITSET) ? 262144ULL : 16384ULL;
        struct DomOut {
            uint64_t min_ord;
            uint64_t max_ord;
            uint32_t has_any;
        };
        DomOut h_dom{};
        bool have_dom = false;
        bool skip_tier1 = false;

        uint64_t meta_min = 0ULL;
        uint64_t meta_max = 0ULL;
        uint64_t meta_col_rows = 0ULL;
        bool meta_all_null = false;
        if (TryLookupResidentIntDomainOrd(agg, meta_min, meta_max, meta_all_null, meta_col_rows)) {
            if (meta_all_null) return TENZZA_AGG_OK;
            const uint64_t meta_diff = meta_max - meta_min;
            if (meta_diff < max_dom) {
                h_dom.min_ord = meta_min;
                h_dom.max_ord = meta_max;
                h_dom.has_any = 1u;
                have_dom = true;
            } else if (d_global_filter == nullptr && agg.has_filter == 0u &&
                       d_row_ids_or_null == nullptr && d_row_gids == nullptr &&
                       meta_col_rows == num_rows) {
                skip_tier1 = true;
            }
        }
        if (!have_dom && !skip_tier1) {
            // Skip wasted domain scan in AUTO mode only on compressed 8-byte integer columns
            // (fixed_width == 8 is already proven wider than 32-bit by the column store).
            const bool skip_auto_bitset_domain =
                (hint == TENZZA_AGG_DISTINCT_AUTO) && (num_rows >= 65536ULL) &&
                (agg.val_col.fixed_width == 8u);
            if (skip_auto_bitset_domain) {
                skip_tier1 = true;
            }
        }
        if (!have_dom && !skip_tier1) {
            DeviceBuf d_dom;
            if (!d_dom.Alloc(sizeof(uint64_t) * 2u + sizeof(uint32_t), &tracker)) {
                return TENZZA_AGG_ERR_DEVICE_ALLOC;
            }
            auto *d_min = d_dom.As<uint64_t>();
            auto *d_max = d_min + 1u;
            auto *d_any = reinterpret_cast<uint32_t *>(d_min + 2u);
            if (HipFail(hipMemsetAsync(d_min, 0xFF, sizeof(uint64_t), stream)) ||
                HipFail(hipMemsetAsync(d_max, 0x00, sizeof(uint64_t) + sizeof(uint32_t), stream))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            const uint32_t grid =
                std::min<uint32_t>(1024u, std::max<uint32_t>(1u, GridBlocksFor(num_rows)));
            DistinctFindIntDomainKernel<<<grid, kBlockThreads, 0, stream>>>(
                agg, d_global_filter, d_row_ids_or_null, d_row_gids, num_rows, d_min, d_max, d_any);
            if (HipFail(hipGetLastError()) ||
                HipFail(hipMemcpyAsync(h_meta, d_min, sizeof(uint64_t) * 2u + sizeof(uint32_t),
                                       hipMemcpyDeviceToHost, stream)) ||
                !SyncStream(stream)) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            std::memcpy(&h_dom.min_ord, h_meta, sizeof(uint64_t));
            std::memcpy(&h_dom.max_ord, h_meta + sizeof(uint64_t), sizeof(uint64_t));
            std::memcpy(&h_dom.has_any, h_meta + sizeof(uint64_t) * 2u, sizeof(uint32_t));
            if (h_dom.has_any == 0u) return TENZZA_AGG_OK;
            d_dom.Reset();
            have_dom = true;
        }

        const uint64_t diff = have_dom ? (h_dom.max_ord - h_dom.min_ord) : UINT64_MAX;
        // Universal 64-bit (span <= 63) & 256-bit (span <= 255) coalesced atomicOr bitmask paths:
        // handles arbitrary group counts (including tens of millions of groups) in 1 coalesced scan
        // + 1 __popcll finalize without radix partitioning or hash tables.
        if (have_dom && diff <= 255ULL && num_groups <= static_cast<uint64_t>(kInvalidGroupId)) {
            const auto &prof = tenzza::runtime::hw::GetGpuDeviceProfile(-1);
            size_t free_b = 0u;
            size_t total_b = 0u;
            uint64_t scratch_cap =
                (prof.total_vram_bytes > 0ULL) ? (prof.total_vram_bytes / 2ULL) : (2ULL << 30);
            if (!HipFail(hipMemGetInfo(&free_b, &total_b)) && free_b > 0u) {
                scratch_cap = prof.ScratchSoftCapBytes(static_cast<uint64_t>(free_b));
            }
            if (tracker.budget_bytes > 0ULL) {
                const uint64_t rem = (tracker.budget_bytes > tracker.current_bytes)
                                         ? (tracker.budget_bytes - tracker.current_bytes)
                                         : 0ULL;
                scratch_cap = std::min<uint64_t>(scratch_cap, rem);
            }
            const uint64_t bitmask_budget = std::min<uint64_t>(scratch_cap / 2ULL, 512ULL << 20);
            const bool fixed_direct =
                (agg.val_transform == TENZZA_AGG_VAL_IDENTITY &&
                 agg.val_col.val_transform == TENZZA_AGG_VAL_IDENTITY &&
                 agg.val_col.is_flex_varchar == 0u);
            const uint32_t ng32 = static_cast<uint32_t>(num_groups);
            const uint32_t sgrid = std::min<uint32_t>(
                kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(num_rows)));
            const uint32_t pgrid = std::max<uint32_t>(1u, GridBlocksFor(num_groups));
            if (diff <= 63ULL) {
                size_t mask_bytes = 0u;
                if (CheckedMul(static_cast<size_t>(num_groups), sizeof(uint64_t), mask_bytes) &&
                    mask_bytes <= bitmask_budget && tracker.CanReserve(mask_bytes)) {
                    DeviceBuf d_mask;
                    StreamSyncGuard dmask_guard;
                    if (d_mask.Alloc(mask_bytes, &tracker)) {
                        dmask_guard.Arm(stream);
                        if (HipFail(hipMemsetAsync(d_mask.ptr, 0, mask_bytes, stream))) {
                            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                        }
                        if (fixed_direct) {
                            DistinctBitmask64SetKernel<true><<<sgrid, kBlockThreads, 0, stream>>>(
                                agg, d_global_filter, d_row_ids_or_null, d_row_gids, num_rows, ng32,
                                h_dom.min_ord, d_mask.As<uint64_t>());
                        } else {
                            DistinctBitmask64SetKernel<false><<<sgrid, kBlockThreads, 0, stream>>>(
                                agg, d_global_filter, d_row_ids_or_null, d_row_gids, num_rows, ng32,
                                h_dom.min_ord, d_mask.As<uint64_t>());
                        }
                        DistinctBitmask64PopcountKernel<<<pgrid, kBlockThreads, 0, stream>>>(
                            d_mask.As<uint64_t>(), num_groups, d_distinct_counts_out);
                        if (HipFail(hipGetLastError()) || !SyncStream(stream)) {
                            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                        }
                        dmask_guard.Disarm();
                        return TENZZA_AGG_OK;
                    }
                }
            } else {
                size_t mask_bytes = 0u;
                if (CheckedMul(static_cast<size_t>(num_groups), 4u * sizeof(uint64_t), mask_bytes) &&
                    mask_bytes <= bitmask_budget && tracker.CanReserve(mask_bytes)) {
                    DeviceBuf d_mask;
                    StreamSyncGuard dmask_guard;
                    if (d_mask.Alloc(mask_bytes, &tracker)) {
                        dmask_guard.Arm(stream);
                        if (HipFail(hipMemsetAsync(d_mask.ptr, 0, mask_bytes, stream))) {
                            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                        }
                        if (fixed_direct) {
                            DistinctBitmask256SetKernel<true><<<sgrid, kBlockThreads, 0, stream>>>(
                                agg, d_global_filter, d_row_ids_or_null, d_row_gids, num_rows, ng32,
                                h_dom.min_ord, d_mask.As<uint64_t>());
                        } else {
                            DistinctBitmask256SetKernel<false><<<sgrid, kBlockThreads, 0, stream>>>(
                                agg, d_global_filter, d_row_ids_or_null, d_row_gids, num_rows, ng32,
                                h_dom.min_ord, d_mask.As<uint64_t>());
                        }
                        DistinctBitmask256PopcountKernel<<<pgrid, kBlockThreads, 0, stream>>>(
                            d_mask.As<uint64_t>(), num_groups, d_distinct_counts_out);
                        if (HipFail(hipGetLastError()) || !SyncStream(stream)) {
                            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                        }
                        dmask_guard.Disarm();
                        return TENZZA_AGG_OK;
                    }
                }
            }
        }

        const uint64_t max_bytes =
            (hint == TENZZA_AGG_DISTINCT_BITSET) ? (64ULL << 20) : (8ULL << 20);
        if (have_dom && diff < max_dom) {
            const uint64_t domain = diff + 1ULL;
            const uint64_t wpg = (domain + 31ULL) >> 5u;
            size_t bit_bytes = 0u;
            if (CheckedMul(static_cast<size_t>(num_groups), static_cast<size_t>(wpg * 4ULL),
                           bit_bytes) &&
                bit_bytes <= max_bytes && tracker.CanReserve(bit_bytes)) {
                DeviceBuf d_bitset;
                if (d_bitset.Alloc(bit_bytes, &tracker)) {
                    if (HipFail(hipMemsetAsync(d_bitset.ptr, 0, bit_bytes, stream))) {
                        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                    }
                    DistinctBitsetSetKernel<<<std::max<uint32_t>(1u, GridBlocksFor(num_rows)),
                                              kBlockThreads, 0, stream>>>(
                        agg, d_global_filter, d_row_ids_or_null, d_row_gids, num_rows,
                        h_dom.min_ord, wpg, d_bitset.As<uint32_t>());
                    DistinctBitsetPopcountKernel<<<std::max<uint32_t>(1u, GridBlocksFor(num_groups)),
                                                   kBlockThreads, 0, stream>>>(
                        d_bitset.As<uint32_t>(), num_groups, wpg, d_distinct_counts_out);
                    if (HipFail(hipGetLastError()) || !SyncStream(stream)) {
                        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                    }
                    return TENZZA_AGG_OK;
                }
            }
        }
    }

    // Tier 1b: Global-Dictionary Bitset for TENZZA_COL_VARCHAR_DICT (O(1) code bitset, zero string reads!)
    if (agg.val_col.is_flex_varchar == 2u && agg.val_transform == TENZZA_AGG_VAL_IDENTITY &&
        hint != TENZZA_AGG_DISTINCT_SORT_DEDUP) {
        const uint64_t domain = agg.val_col.byte_count + 1ULL;
        const uint64_t wpg = (domain + 31ULL) >> 5u;
        size_t bit_bytes = 0u;
        if (CheckedMul(static_cast<size_t>(num_groups), static_cast<size_t>(wpg * 4ULL), bit_bytes) &&
            bit_bytes <= (64ULL << 20) && tracker.CanReserve(bit_bytes)) {
            DeviceBuf d_bitset;
            if (d_bitset.Alloc(bit_bytes, &tracker)) {
                if (HipFail(hipMemsetAsync(d_bitset.ptr, 0, bit_bytes, stream))) {
                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                }
                DistinctDictBitsetSetKernel<<<std::max<uint32_t>(1u, GridBlocksFor(num_rows)),
                                              kBlockThreads, 0, stream>>>(
                    agg, d_global_filter, d_row_ids_or_null, d_row_gids, num_rows, wpg,
                    d_bitset.As<uint32_t>());
                DistinctBitsetPopcountKernel<<<std::max<uint32_t>(1u, GridBlocksFor(num_groups)),
                                               kBlockThreads, 0, stream>>>(
                    d_bitset.As<uint32_t>(), num_groups, wpg, d_distinct_counts_out);
                if (HipFail(hipGetLastError()) || !SyncStream(stream)) {
                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                }
                return TENZZA_AGG_OK;
            }
        }
    }

    // Fast 1-pass L2/DRAM open-addressing hash-set distinct counter for small/medium group counts
    // (num_groups <= 65536). Overflow or G > 65536 / VARCHAR / I128 routes directly to our single-
    // scatter P-way L2-resident partitioned hash-distinct engine (zero aborted multi-scan loops).
    const bool many_groups = (num_groups > 65536ULL);
    if (hint != TENZZA_AGG_DISTINCT_SORT_DEDUP && !many_groups &&
        num_rows >= 65536ULL && num_rows < 0xFFFFFFFFULL &&
        agg.val_col.dtype != TENZZA_DTYPE_I128 &&
        agg.val_transform == TENZZA_AGG_VAL_IDENTITY) {
        const bool is_fixed64_val =
            (agg.val_col.is_flex_varchar == 0u) && (agg.val_col.data != nullptr) &&
            IsFixed64EncodableDType(agg.val_col.dtype);
        const bool use_inline_single = (num_groups == 1ULL) && is_fixed64_val;
        const bool use_inline_pair32 =
            (num_groups > 1ULL) && CanPackDistinctValAsU32(agg.val_col);
        const bool use_direct_fixed64 =
            !use_inline_single && !use_inline_pair32 && is_fixed64_val;

        const auto &prof = tenzza::runtime::hw::GetGpuDeviceProfile(-1);
        const uint64_t total_b = prof.total_vram_bytes;
        uint64_t max_ht_bytes = 0ULL;
        if (tracker.budget_bytes > 0ULL) {
            max_ht_bytes = (tracker.budget_bytes > tracker.current_bytes)
                               ? ((tracker.budget_bytes - tracker.current_bytes) * 3ULL) / 4ULL
                               : 0ULL;
        } else {
            max_ht_bytes = (total_b > 0ULL) ? (total_b / 3ULL) : (2ULL << 30);
        }
        const uint64_t pool_safe_bytes =
            std::min<uint64_t>(1024ULL << 20, std::max<uint64_t>(256ULL << 20, total_b / 24ULL));
        // For general VARCHAR (non-fixed64), limit 1-pass direct probe to an L2-resident table so
        // low-NDV strings finish in 1 pass while high-NDV strings fail fast into Mode-3 partitioned!
        const uint64_t capped_ht_bytes =
            is_fixed64_val ? std::min<uint64_t>(max_ht_bytes, pool_safe_bytes)
                           : std::min<uint64_t>(max_ht_bytes, prof.L2PartitionTargetBytes());
        const size_t slot_bytes = use_direct_fixed64 ? sizeof(DistinctSlot128) : sizeof(uint64_t);
        const uint64_t kMaxDirectDistinctCap =
            use_direct_fixed64 ? 134217728ULL : 268435456ULL;
        const uint64_t max_needed_cap =
            std::min<uint64_t>(kMaxDirectDistinctCap,
                               NextPow2(std::max<uint64_t>(4096ULL, num_rows * 2ULL)));
        // Skip doomed tiny 1-pass direct hash scan on large VARCHAR columns that already
        // declined Tier 0/0b (high-NDV / large dict / FSST) and route directly to Mode-3
        // partitioned. Keep low-cardinality global-dict and pure LocalDict columns on fast paths.
        bool vnative_has_fsst = false;
        if (agg.val_col.is_flex_varchar == 1u && agg.host_vnative != nullptr &&
            agg.host_vnative->h_segs.size() == agg.host_vnative->num_segs) {
            const bool low_ndv_single_df =
                (agg.host_vnative->num_segs == 1u &&
                 agg.host_vnative->h_segs[0].encoding == TENZZA_VNATIVE_SEG_DICT_FSST &&
                 agg.host_vnative->h_segs[0].num_entries <= 262144u);
            for (uint32_t s = 0u; s < agg.host_vnative->num_segs && !low_ndv_single_df; ++s) {
                const int32_t senc = agg.host_vnative->h_segs[s].encoding;
                if (senc == TENZZA_VNATIVE_SEG_FSST || senc == TENZZA_VNATIVE_SEG_DICT_FSST) {
                    vnative_has_fsst = true;
                    break;
                }
            }
        }
        const bool skip_direct_varchar_scan =
            !is_fixed64_val && (num_rows >= 1000000ULL) &&
            ((agg.val_col.is_flex_varchar == 1u && agg.host_vnative != nullptr &&
              (num_groups <= 64ULL || (vnative_has_fsst && num_rows >= 4000000ULL))) ||
             (capped_ht_bytes < (1ULL << 20)));
        bool skip_direct_fixed64_scan = false;
        uint64_t sampled_fixed64_ndv = 0ULL;
        bool have_fixed64_sample = false;
        if (is_fixed64_val && num_rows >= 2000000ULL) {
            Fixed64NdvSampleResult ndv_sample{};
            if (SampleFixed64DistinctNdv(stream, h_meta, agg, d_global_filter, d_row_ids_or_null,
                                         d_row_gids, num_rows, num_groups, tracker, ndv_sample)) {
                const uint64_t l2_direct_slots =
                    std::max<uint64_t>(262144ULL, prof.L2PartitionTargetBytes() / slot_bytes);
                if (ndv_sample.saturated != 0u ||
                    (ndv_sample.valid_count >= 256u &&
                     ndv_sample.unique_count * 5u >= ndv_sample.valid_count) ||
                    ndv_sample.est_ndv * 2ULL > l2_direct_slots) {
                    skip_direct_fixed64_scan = true;
                } else if (ndv_sample.valid_count >= 256u && ndv_sample.est_ndv > 0ULL) {
                    have_fixed64_sample = true;
                    sampled_fixed64_ndv = ndv_sample.est_ndv;
                }
            }
        }
        const uint64_t vc_cap_floor =
            (num_rows >= 1000000ULL) ? std::min<uint64_t>(num_rows / 8ULL, 2097152ULL) : 4096ULL;
        const uint64_t fixed64_init_target =
            have_fixed64_sample
                ? std::max<uint64_t>(
                      std::max<uint64_t>(4096ULL, num_groups * 2ULL),
                      std::min<uint64_t>(num_rows / 4ULL, sampled_fixed64_ndv * 4ULL))
                : std::max<uint64_t>(std::max<uint64_t>(4096ULL, num_rows / 4ULL), num_groups * 2ULL);
        const uint64_t init_target =
            is_fixed64_val
                ? fixed64_init_target
                : std::min<uint64_t>(capped_ht_bytes / slot_bytes,
                                     std::max<uint64_t>(vc_cap_floor, num_groups * 64ULL));
        uint64_t ht_cap = NextPow2(std::min<uint64_t>(init_target, 33554432ULL));
        while (ht_cap > 4096ULL &&
               (ht_cap * slot_bytes > capped_ht_bytes ||
                !tracker.CanReserve(ht_cap * slot_bytes + 4096ULL))) {
            ht_cap >>= 1u;
        }

        DeviceBuf d_ctrl;
        if (!skip_direct_varchar_scan && !skip_direct_fixed64_scan &&
            capped_ht_bytes >= ht_cap * slot_bytes &&
            tracker.CanReserve(ht_cap * slot_bytes + 4096ULL) &&
            d_ctrl.Alloc(sizeof(uint32_t) * 2u, &tracker)) {
            DeviceBuf d_entries;
            const uint32_t dgrid = std::min<uint32_t>(
                kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(num_rows)));
            const bool direct_u64 =
                (agg.val_col.has_nulls == 0u) &&
                (agg.val_col.dtype == TENZZA_DTYPE_I64 || agg.val_col.dtype == TENZZA_DTYPE_U64) &&
                (agg.val_col.fixed_width == 0u || agg.val_col.fixed_width == 8u);
            while (ht_cap <= max_needed_cap && ht_cap * slot_bytes <= capped_ht_bytes &&
                   tracker.CanReserve(ht_cap * slot_bytes)) {
                if (!d_entries.Alloc(static_cast<size_t>(ht_cap) * slot_bytes, &tracker)) {
                    break;
                }
                if (HipFail(hipMemsetAsync(d_entries.ptr, 0xFF,
                                           static_cast<size_t>(ht_cap) * slot_bytes,
                                           stream)) ||
                    HipFail(hipMemsetAsync(d_ctrl.ptr, 0, sizeof(uint32_t) * 2u, stream)) ||
                    HipFail(hipMemsetAsync(d_distinct_counts_out, 0,
                                           static_cast<size_t>(num_groups) * sizeof(uint64_t),
                                           stream))) {
                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                }
                const bool is_last_try =
                    !is_fixed64_val || (ht_cap >= max_needed_cap) ||
                    ((ht_cap << 1u) > max_needed_cap) ||
                    ((ht_cap << 1u) * slot_bytes > capped_ht_bytes);
                const uint64_t max_probe =
                    (use_direct_fixed64 || use_inline_single)
                        ? (is_last_try ? std::min<uint64_t>(ht_cap, 512ULL)
                                       : std::min<uint64_t>(ht_cap, 256ULL))
                        : std::min<uint64_t>(ht_cap, 128ULL);
                if (use_inline_single) {
                    if (direct_u64) {
                        DistinctInline64SingleGroupKernel<true><<<dgrid, kBlockThreads, 0, stream>>>(
                            agg, d_global_filter, d_row_ids_or_null, d_row_gids, num_rows,
                            d_entries.As<uint64_t>(), ht_cap - 1ULL, max_probe,
                            d_distinct_counts_out, d_ctrl.As<uint32_t>());
                    } else {
                        DistinctInline64SingleGroupKernel<false><<<dgrid, kBlockThreads, 0, stream>>>(
                            agg, d_global_filter, d_row_ids_or_null, d_row_gids, num_rows,
                            d_entries.As<uint64_t>(), ht_cap - 1ULL, max_probe,
                            d_distinct_counts_out, d_ctrl.As<uint32_t>());
                    }
                } else if (use_inline_pair32) {
                    DistinctInline64GroupVal32Kernel<<<dgrid, kBlockThreads, 0, stream>>>(
                        agg, d_global_filter, d_row_ids_or_null, d_row_gids, num_rows,
                        static_cast<uint32_t>(num_groups), d_entries.As<uint64_t>(), ht_cap - 1ULL,
                        max_probe, d_distinct_counts_out, d_ctrl.As<uint32_t>());
                } else if (use_direct_fixed64) {
                    if (direct_u64) {
                        DistinctDirectFixed64HashKernel<true, false>
                            <<<dgrid, kBlockThreads, 0, stream>>>(
                                agg, d_global_filter, d_row_ids_or_null, d_row_gids, num_rows,
                                static_cast<uint32_t>(num_groups), d_entries.As<DistinctSlot128>(),
                                ht_cap - 1ULL, max_probe, d_distinct_counts_out,
                                d_ctrl.As<uint32_t>());
                    } else {
                        DistinctDirectFixed64HashKernel<false, false>
                            <<<dgrid, kBlockThreads, 0, stream>>>(
                                agg, d_global_filter, d_row_ids_or_null, d_row_gids, num_rows,
                                static_cast<uint32_t>(num_groups), d_entries.As<DistinctSlot128>(),
                                ht_cap - 1ULL, max_probe, d_distinct_counts_out,
                                d_ctrl.As<uint32_t>());
                    }
                } else {
                    DistinctDirectLowGHashKernel<<<dgrid, kBlockThreads, 0, stream>>>(
                        agg, d_global_filter, d_row_ids_or_null, d_row_gids, num_rows,
                        static_cast<uint32_t>(num_groups), d_entries.As<uint64_t>(), ht_cap - 1ULL,
                        max_probe, d_distinct_counts_out, d_ctrl.As<uint32_t>());
                }
                uint32_t grow = 0u;
                if (HipFail(hipGetLastError()) ||
                    HipFail(hipMemcpyAsync(h_meta, d_ctrl.ptr, sizeof(uint32_t),
                                           hipMemcpyDeviceToHost, stream)) ||
                    !SyncStream(stream)) {
                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                }
                std::memcpy(&grow, h_meta, sizeof(uint32_t));
                if (grow == 0u) return TENZZA_AGG_OK;
                if (is_last_try) {
                    // For direct fixed64, reuse the pooled buffer across 2 (or 4) independent
                    // hash-bit partitions instead of spilling or allocating > pool cap.
                    if (use_direct_fixed64 && d_entries.ptr != nullptr) {
                        for (uint32_t num_parts : {2u, 4u}) {
                            if (HipFail(hipMemsetAsync(
                                    d_distinct_counts_out, 0,
                                    static_cast<size_t>(num_groups) * sizeof(uint64_t), stream))) {
                                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                            }
                            bool parts_ok = true;
                            for (uint32_t pid = 0u; pid < num_parts; ++pid) {
                                if (HipFail(hipMemsetAsync(d_entries.ptr, 0xFF,
                                                           static_cast<size_t>(ht_cap) * slot_bytes,
                                                           stream)) ||
                                    HipFail(hipMemsetAsync(d_ctrl.ptr, 0, sizeof(uint32_t) * 2u,
                                                           stream))) {
                                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                                }
                                if (direct_u64) {
                                    DistinctDirectFixed64HashKernel<true, true>
                                        <<<dgrid, kBlockThreads, 0, stream>>>(
                                            agg, d_global_filter, d_row_ids_or_null, d_row_gids,
                                            num_rows, static_cast<uint32_t>(num_groups),
                                            d_entries.As<DistinctSlot128>(), ht_cap - 1ULL,
                                            std::min<uint64_t>(ht_cap, 512ULL),
                                            d_distinct_counts_out, d_ctrl.As<uint32_t>(),
                                            num_parts - 1u, pid);
                                } else {
                                    DistinctDirectFixed64HashKernel<false, true>
                                        <<<dgrid, kBlockThreads, 0, stream>>>(
                                            agg, d_global_filter, d_row_ids_or_null, d_row_gids,
                                            num_rows, static_cast<uint32_t>(num_groups),
                                            d_entries.As<DistinctSlot128>(), ht_cap - 1ULL,
                                            std::min<uint64_t>(ht_cap, 512ULL),
                                            d_distinct_counts_out, d_ctrl.As<uint32_t>(),
                                            num_parts - 1u, pid);
                                }
                                uint32_t pgrow = 0u;
                                if (HipFail(hipGetLastError()) ||
                                    HipFail(hipMemcpyAsync(h_meta, d_ctrl.ptr, sizeof(uint32_t),
                                                           hipMemcpyDeviceToHost, stream)) ||
                                    !SyncStream(stream)) {
                                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                                }
                                std::memcpy(&pgrow, h_meta, sizeof(uint32_t));
                                if (pgrow != 0u) {
                                    parts_ok = false;
                                    break;
                                }
                            }
                            if (parts_ok) return TENZZA_AGG_OK;
                        }
                    }
                    d_entries.Reset();
                    break;
                }
                d_entries.Reset();
                const uint64_t next_cap = ht_cap << 1u;
                if (next_cap <= ht_cap) break;
                ht_cap = next_cap;
            }
            d_entries.Reset();
            if (HipFail(hipMemsetAsync(d_distinct_counts_out, 0,
                                       static_cast<size_t>(num_groups) * sizeof(uint64_t),
                                       stream))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
        }
    }

    if (hint != TENZZA_AGG_DISTINCT_SORT_DEDUP && num_rows >= 16384ULL) {
        bool done = false;
        const int32_t rc = TryRunFastPartitionedDistinct(
            stream, h_meta, agg, d_global_filter, d_row_ids_or_null, d_row_gids, num_rows,
            num_groups, d_distinct_counts_out, tracker, done);
        if (rc != TENZZA_AGG_OK || done) return rc;
    }
    DeviceBuf d_val_rows;
    DeviceBuf d_val_gids;
    DeviceBuf d_val_cnt;
    if (!d_val_rows.Alloc(static_cast<size_t>(num_rows) * sizeof(uint32_t), &tracker) ||
        !d_val_gids.Alloc(static_cast<size_t>(num_rows) * sizeof(uint32_t), &tracker) ||
        !d_val_cnt.Alloc(sizeof(uint32_t), &tracker)) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    if (HipFail(hipMemsetAsync(d_val_cnt.ptr, 0, sizeof(uint32_t), stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    DistinctCompactValidKernel<<<std::max<uint32_t>(1u, GridBlocksFor(num_rows)), kBlockThreads, 0,
                                 stream>>>(
        agg, d_global_filter, d_row_ids_or_null, d_row_gids, num_rows, d_val_rows.As<uint32_t>(),
        d_val_gids.As<uint32_t>(), d_val_cnt.As<uint32_t>());
    uint32_t vcnt = 0u;
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(h_meta, d_val_cnt.ptr, sizeof(uint32_t), hipMemcpyDeviceToHost,
                               stream)) ||
        !SyncStream(stream)) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    std::memcpy(&vcnt, h_meta, sizeof(uint32_t));
    if (vcnt == 0u) return TENZZA_AGG_OK;

    const bool use_sort =
        (hint == TENZZA_AGG_DISTINCT_SORT_DEDUP) ||
        (hint == TENZZA_AGG_DISTINCT_AUTO && static_cast<uint64_t>(vcnt) > 2000000ULL);

    // Tier 2: Per-Group Lock-Free Composite Hash (GROUP_HASH)
    if (!use_sort) {
        uint64_t ht_cap = NextPow2(std::max<uint64_t>(64ULL, static_cast<uint64_t>(vcnt) * 2ULL));
        DeviceBuf d_entries;
        DeviceBuf d_grow;
        if (!d_grow.Alloc(sizeof(uint32_t), &tracker)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
        for (;;) {
            if (!d_entries.Alloc(static_cast<size_t>(ht_cap) * sizeof(uint64_t), &tracker)) {
                return TENZZA_AGG_ERR_DEVICE_ALLOC;
            }
            if (HipFail(hipMemsetAsync(d_entries.ptr, 0xFF,
                                       static_cast<size_t>(ht_cap) * sizeof(uint64_t), stream)) ||
                HipFail(hipMemsetAsync(d_grow.ptr, 0, sizeof(uint32_t), stream)) ||
                HipFail(hipMemsetAsync(d_distinct_counts_out, 0,
                                       static_cast<size_t>(num_groups) * sizeof(uint64_t),
                                       stream))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            const uint64_t max_probe = std::min<uint64_t>(ht_cap, 256ULL);
            DistinctGroupHashKernel<<<std::max<uint32_t>(1u, GridBlocksFor(vcnt)), kBlockThreads, 0,
                                      stream>>>(
                agg.val_col, d_val_rows.As<uint32_t>(), d_val_gids.As<uint32_t>(), vcnt,
                d_entries.As<uint64_t>(), ht_cap - 1ULL, max_probe, d_distinct_counts_out,
                d_grow.As<uint32_t>());
            uint32_t grow = 0u;
            if (HipFail(hipGetLastError()) ||
                HipFail(hipMemcpyAsync(h_meta, d_grow.ptr, sizeof(uint32_t), hipMemcpyDeviceToHost,
                                       stream)) ||
                !SyncStream(stream)) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            std::memcpy(&grow, h_meta, sizeof(uint32_t));
            if (grow == 0u) return TENZZA_AGG_OK;
            d_entries.Reset();
            ht_cap <<= 1u;
        }
    }

    // Tier 3: Composite (group_id, canonical_value) Sort-Dedup (SORT_DEDUP)
    const size_t vn = static_cast<size_t>(vcnt);
    DeviceBuf d_sorted_idx;
    if (!d_sorted_idx.Alloc(vn * sizeof(uint32_t), &tracker)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
    const uint32_t vgrid = std::max<uint32_t>(1u, GridBlocksFor(vn));

    if (!IsRowIdMinMaxCol(agg.val_col)) {
        // Same stream: skip pass-2 RadixSortPairs on d_gid_mid completely when num_groups == 1.
        DeviceBuf d_ord_in, d_ord_out, d_idx_mid;
        size_t t1 = 0u, t2 = 0u;
        if (HipFail(tenzza::runtime::prim::RadixSortPairs(
                nullptr, t1, static_cast<const uint64_t *>(nullptr),
                static_cast<uint64_t *>(nullptr), static_cast<const uint32_t *>(nullptr),
                static_cast<uint32_t *>(nullptr), vn, false, nullptr)) ||
            (num_groups > 1ULL &&
             HipFail(tenzza::runtime::prim::RadixSortPairs(
                 nullptr, t2, static_cast<const uint32_t *>(nullptr),
                 static_cast<uint32_t *>(nullptr), static_cast<const uint32_t *>(nullptr),
                 static_cast<uint32_t *>(nullptr), vn, false, nullptr)))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        DeviceBuf d_tmp;
        if (!d_ord_in.Alloc(vn * sizeof(uint64_t), &tracker) ||
            !d_ord_out.Alloc(vn * sizeof(uint64_t), &tracker) ||
            !d_idx_mid.Alloc(vn * sizeof(uint32_t), &tracker) ||
            !d_tmp.Alloc(std::max<size_t>(kScratchAlign, std::max(t1, t2)), &tracker)) {
            return TENZZA_AGG_ERR_DEVICE_ALLOC;
        }
        if (num_groups == 1ULL) {
            DistinctExtractOrdKeysKernel<<<vgrid, kBlockThreads, 0, stream>>>(
                agg.val_col, d_val_rows.As<uint32_t>(), vn, d_ord_in.As<uint64_t>(),
                d_idx_mid.As<uint32_t>());
            size_t st1 = d_tmp.bytes;
            if (HipFail(tenzza::runtime::prim::RadixSortPairs(
                    d_tmp.ptr, st1, d_ord_in.As<uint64_t>(), d_ord_out.As<uint64_t>(),
                    d_idx_mid.As<uint32_t>(), d_sorted_idx.As<uint32_t>(), vn, false, stream))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
        } else {
            DistinctExtractOrdKeysKernel<<<vgrid, kBlockThreads, 0, stream>>>(
                agg.val_col, d_val_rows.As<uint32_t>(), vn, d_ord_in.As<uint64_t>(),
                d_sorted_idx.As<uint32_t>());
            size_t st1 = d_tmp.bytes;
            if (HipFail(tenzza::runtime::prim::RadixSortPairs(
                    d_tmp.ptr, st1, d_ord_in.As<uint64_t>(), d_ord_out.As<uint64_t>(),
                    d_sorted_idx.As<uint32_t>(), d_idx_mid.As<uint32_t>(), vn, false, stream))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            GatherU32Kernel<<<vgrid, kBlockThreads, 0, stream>>>(
                d_val_gids.As<uint32_t>(), d_idx_mid.As<uint32_t>(), vn, d_ord_in.As<uint32_t>());
            size_t st2 = d_tmp.bytes;
            if (HipFail(tenzza::runtime::prim::RadixSortPairs(
                    d_tmp.ptr, st2, d_ord_in.As<uint32_t>(), d_ord_out.As<uint32_t>(),
                    d_idx_mid.As<uint32_t>(), d_sorted_idx.As<uint32_t>(), vn, false, stream))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
        }
    } else {
        // I128 / VARCHAR composite merge sort.
        FillArangeU32Kernel<<<vgrid, kBlockThreads, 0, stream>>>(d_sorted_idx.As<uint32_t>(), vn);
        DeviceBuf d_dummy;
        if (!d_dummy.Alloc(vn * sizeof(uint8_t), &tracker)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
        DistinctCompositeLess cmp{agg.val_col, d_val_rows.As<uint32_t>(), d_val_gids.As<uint32_t>()};
        size_t tmp_b = 0u;
        if (HipFail(tenzza::runtime::prim::MergeSortPairs(nullptr, tmp_b, d_sorted_idx.As<uint32_t>(),
                                                  d_dummy.As<uint8_t>(), vn, cmp, nullptr))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        DeviceBuf d_tmp;
        if (!d_tmp.Alloc(std::max<size_t>(kScratchAlign, tmp_b), &tracker)) {
            return TENZZA_AGG_ERR_DEVICE_ALLOC;
        }
        size_t exec_b = d_tmp.bytes;
        if (HipFail(tenzza::runtime::prim::MergeSortPairs(d_tmp.ptr, exec_b, d_sorted_idx.As<uint32_t>(),
                                                  d_dummy.As<uint8_t>(), vn, cmp, stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
    }

    const uint32_t cgrid = std::min<uint32_t>(kInsertMaxBlocks, vgrid);
    DistinctCountSortedKernel<<<cgrid, kBlockThreads, 0, stream>>>(
        agg.val_col, d_val_rows.As<uint32_t>(), d_val_gids.As<uint32_t>(),
        d_sorted_idx.As<uint32_t>(), vn, num_groups, d_distinct_counts_out);
    if (HipFail(hipGetLastError()) || !SyncStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    return TENZZA_AGG_OK;
}


bool LaunchMaterializeInlineKeyGids(hipStream_t stream, uint32_t grid,
                                    const InlineKeyGidLookup &lk, const uint64_t *global_filter,
                                    const uint32_t *d_row_ids_or_null, uint64_t num_rows,
                                    uint32_t *d_row_gids_out) {
    MaterializeInlineKeyGidsKernel<<<grid, kBlockThreads, 0, stream>>>(
        lk, global_filter, d_row_ids_or_null, num_rows, d_row_gids_out);
    return !HipFail(hipGetLastError());
}

bool LaunchFillArangeU32(hipStream_t stream, uint32_t grid, uint32_t *dst, uint64_t n) {
    FillArangeU32Kernel<<<grid, kBlockThreads, 0, stream>>>(dst, n);
    return !HipFail(hipGetLastError());
}

bool LaunchGatherU32(hipStream_t stream, uint32_t grid, const uint32_t *src, const uint32_t *idx,
                     uint64_t n, uint32_t *dst) {
    GatherU32Kernel<<<grid, kBlockThreads, 0, stream>>>(src, idx, n, dst);
    return !HipFail(hipGetLastError());
}

} // namespace tenzza::agg
