// SPDX-License-Identifier: Apache-2.0
// Zero-LibTorch Multi-Variant GPU Grouped Aggregation Engine:
//   - 3-Tier COUNT(DISTINCT): Tier 1 Bitset, Tier 2 Per-Group Hash, Tier 3 Sort-Dedup
//   - Variant A6 (A6_SORT_RADIX257): Sort + Base-257 / Canonical Total-Order + Segment Reduce
//   - Variant A7 (A7_BLOOM_TOPK): L2 Blocked Bloom Heavy-Hitter + Exact Verification + Top-K
//   - Variant A8 (A8_UNORDERED_LIMIT): 2-Path Exact Unordered LIMIT (Early Stop + Exact Probe)
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe, zero spin-locks).

#include "kernels/grouped_agg/grouped_agg_partition_distinct.hpp"

namespace tqex_gagg {

// Placed in named namespace tqex_gagg so CUB/rocPRIM functors avoid internal-linkage warnings.
struct DistinctCompositeLess {
    GaggDeviceCol col;
    const uint32_t *d_val_rows;
    const uint32_t *d_val_gids;

    __host__ __device__ inline bool operator()(uint32_t a, uint32_t b) const {
        const uint32_t ga = d_val_gids[a];
        const uint32_t gb = d_val_gids[b];
        if (ga != gb) return ga < gb;
        return CompareSingleValuesNonNull(col, d_val_rows[a], d_val_rows[b]) < 0;
    }
};

struct KeyTupleLess {
    GaggKeySet keys;

    __host__ __device__ inline bool operator()(uint32_t row_a, uint32_t row_b) const {
        return CompareKeyTuples(keys, row_a, row_b) < 0;
    }
};

struct A6PartialCombineOp {
    GaggAggDesc ad;

    __host__ __device__ inline GaggPartialAggState operator()(const GaggPartialAggState &a,
                                                              const GaggPartialAggState &b) const {
        GaggPartialAggState dst = a;
        CombinePartialInPlace(ad, dst, b, nullptr);
        return dst;
    }
};

// DuckDB 1.3.0 ORDER BY comparator for A7 Top-K: NULLS LAST for BOTH ASC and DESC, NaN > +Inf!
struct A7GroupOrderLess {
    GaggAggDesc ad;
    AggSoaPtrs p;
    uint8_t order_desc;

    __host__ __device__ inline bool EvalGroupF64(uint32_t g, double &val_out) const {
        switch (ad.agg_op) {
        case TQEX_GAGG_OP_SUM_F64:
            if (p.u64_b[g] == 0ULL) return false;
            val_out = p.f64_a[g];
            return true;
        case TQEX_GAGG_OP_AVG:
            if (ad.is_int_avg != 0u) {
                if (p.u64_d[g] == 0ULL) return false;
                const tqex_semantics::SignedI128 sv{p.u64_a[g], static_cast<int64_t>(p.u64_b[g])};
                val_out = SignedI128ToDouble(sv) / static_cast<double>(p.u64_d[g]);
                return true;
            }
            if (p.u64_b[g] == 0ULL) return false;
            val_out = p.f64_a[g] / static_cast<double>(p.u64_b[g]);
            return true;
        case TQEX_GAGG_OP_VAR_SAMP:
        case TQEX_GAGG_OP_VAR_POP:
        case TQEX_GAGG_OP_STDDEV_SAMP:
        case TQEX_GAGG_OP_STDDEV_POP: {
            const auto st = FinishTwoPassVariance(p.u64_b[g], p.f64_a[g], p.f64_b[g], p.f64_c[g]);
            return FinalizeVarianceOp(ad.agg_op, st.count, st.m2, val_out);
        }
        default:
            return false;
        }
    }

    __host__ __device__ inline bool operator()(uint32_t ga, uint32_t gb) const {
        int cmp = 0;
        bool va = true;
        bool vb = true;

        switch (ad.agg_op) {
        case TQEX_GAGG_OP_COUNT_STAR:
        case TQEX_GAGG_OP_COUNT:
        case TQEX_GAGG_OP_COUNT_DISTINCT: {
            const uint64_t a = p.u64_a[ga];
            const uint64_t b = p.u64_a[gb];
            cmp = (a < b) ? -1 : ((a > b) ? 1 : 0);
            break;
        }
        case TQEX_GAGG_OP_SUM_I128: {
            va = (p.u64_d[ga] > 0ULL);
            vb = (p.u64_d[gb] > 0ULL);
            if (va && vb) {
                cmp = tqex_semantics::CmpI128(
                    tqex_semantics::SignedI128{p.u64_a[ga], static_cast<int64_t>(p.u64_b[ga])},
                    tqex_semantics::SignedI128{p.u64_a[gb], static_cast<int64_t>(p.u64_b[gb])});
            }
            break;
        }
        case TQEX_GAGG_OP_MIN:
        case TQEX_GAGG_OP_MAX: {
            if (IsRowIdMinMaxCol(ad.val_col)) {
                const uint32_t ra = p.row_id[ga];
                const uint32_t rb = p.row_id[gb];
                va = (ra != kEmptyRowId);
                vb = (rb != kEmptyRowId);
                if (va && vb) cmp = CompareSingleValuesNonNull(ad.val_col, ra, rb);
            } else {
                va = (p.u64_b[ga] > 0ULL);
                vb = (p.u64_b[gb] > 0ULL);
                if (va && vb) {
                    const uint64_t ka = p.u64_a[ga];
                    const uint64_t kb = p.u64_a[gb];
                    cmp = (ka < kb) ? -1 : ((ka > kb) ? 1 : 0);
                }
            }
            break;
        }
        default: {
            double da = 0.0;
            double db = 0.0;
            va = EvalGroupF64(ga, da);
            vb = EvalGroupF64(gb, db);
            if (va && vb) {
                const uint64_t ka = tqex_semantics::DoubleTotalOrderKey(da);
                const uint64_t kb = tqex_semantics::DoubleTotalOrderKey(db);
                cmp = (ka < kb) ? -1 : ((ka > kb) ? 1 : 0);
            }
            break;
        }
        }

        // NULLS LAST for BOTH ASC and DESC!
        if (va != vb) return va;
        if (!va && !vb) return ga < gb;
        if (cmp != 0) return (order_desc != 0u) ? (cmp > 0) : (cmp < 0);
        return ga < gb;
    }
};

namespace {

inline bool SyncStream(hipStream_t stream) { return !HipFail(hipStreamSynchronize(stream)); }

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
    const auto &fc = ad.val_col.d_flex->flex;
    if (fc.d_dict_codes == nullptr) return;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < num_rows;
         i += stride) {
        const uint32_t gid = d_row_gids_or_null ? d_row_gids_or_null[i] : 0u;
        if (gid == kInvalidGroupId) continue;
        const uint32_t r = d_row_ids_or_null ? d_row_ids_or_null[i] : static_cast<uint32_t>(i);
        if (!RowPassesFilter(global_filter, ad.has_filter ? ad.filter_bits : nullptr, r)) continue;
        const uint32_t code = NormFlexDictCode(fc, r);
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
__launch_bounds__(kBlockThreads, tqex_workspace::DistinctBlockHint(kBlockThreads, 6))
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
#if defined(TQEX_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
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
#if defined(TQEX_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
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
// Neither pending (bit 48 == 0) nor ready (row32 < 0xFFFFFFFFu) can equal kEmptyEntryU64.
struct alignas(16) DistinctSlot128 {
    uint64_t meta;
    uint64_t val;
};

struct InlineKeyGidLookup {
    GaggKeySet keys{};
    const uint64_t *d_inline_keys = nullptr;
    const uint32_t *d_slot_gid = nullptr;
    uint64_t ht_cap = 0ULL;
    uint8_t pair32 = 0u;
};

__device__ __forceinline__ uint32_t ResolveInlineKeyGid(const InlineKeyGidLookup &lk,
                                                        uint64_t key) {
    if (key == kEmptyInlineKey) {
        return ReadOnlyLoadU32(&lk.d_slot_gid[lk.ht_cap]);
    }
    const uint64_t cap_mask = lk.ht_cap - 1ULL;
    uint64_t sl = SplitMix64(key) & cap_mask;
    for (uint64_t step = 0ULL; step < lk.ht_cap; ++step) {
        const uint64_t cur = ReadOnlyLoadU64(&lk.d_inline_keys[sl]);
        if (cur == key) return ReadOnlyLoadU32(&lk.d_slot_gid[sl]);
        if (cur == kEmptyInlineKey) return kInvalidGroupId;
        sl = (sl + 1ULL) & cap_mask;
    }
    return kInvalidGroupId;
}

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
__launch_bounds__(kBlockThreads, tqex_workspace::DistinctBlockHint(kBlockThreads, kDirectU64 ? 6 : 5))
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
                if (c0.dtype == TQEX_TCR_I64 && c0.fixed_width == 4u) s_gk_kind = 1u;
                else if (c0.dtype == TQEX_TCR_I32 && (c0.fixed_width == 0u || c0.fixed_width == 4u)) s_gk_kind = 2u;
                else if (c0.dtype == TQEX_TCR_I64 && (c0.fixed_width == 0u || c0.fixed_width == 8u)) s_gk_kind = 3u;
                else if (c0.dtype == TQEX_TCR_U64 && (c0.fixed_width == 0u || c0.fixed_width == 8u)) s_gk_kind = 4u;
                else if (c0.dtype == TQEX_TCR_I64 && c0.fixed_width == 2u) s_gk_kind = 5u;
                else if (c0.dtype == TQEX_TCR_I64 && c0.fixed_width == 1u) s_gk_kind = 6u;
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
#if defined(TQEX_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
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
#if defined(TQEX_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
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
// all-LocalDict COL_VARCHAR_NATIVE_COMP column (~50x fewer items than scanning all rows!).
__global__ void DistinctLocalDictEntriesKernel(
    tqex_gpu_store_internal::VNativeColView vn, const uint32_t *d_local_weights,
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

        const auto sp = tqex_tl::VarcharNativeReadLocalDictEntry(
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
                dict_code_r = NormFlexDictCode(fc, r);
                if (dict_code_r == 0xFFFFFFFFu) continue;
                is_flex_dict = true;
                val_hash = SplitMix64(static_cast<uint64_t>(dict_code_r));
            } else if (fc.kind == 1) {
                uint64_t r64 = static_cast<uint64_t>(r);
                if (!RemapFlexStrRow(fc, r64)) continue;
                if (vn_seg_idx == 0xFFFFFFFFu || r64 < vn_row_start || r64 >= vn_row_end) {
                    uint32_t r_in_seg_tmp = 0u;
                    const uint32_t sidx =
                        tqex_gpu_store_internal::FindVNativeSegDev(fc.vn, r64, r_in_seg_tmp);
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
                        (seg.encoding == tqex_gpu_store::TQEX_VNATIVE_SEG_LOCAL_DICT) ? 1u : 0u;
                    vn_bit_width = seg.bit_width;
                    vn_valid_kind = seg.valid_kind;
                    vn_num_entries = seg.num_entries;
                    vn_packed = fc.vn.d_packed ? (fc.vn.d_packed + seg.packed_off) : nullptr;
                    vn_vwords = (seg.valid_kind == tqex_gpu_store::TQEX_VALID_BITMASK &&
                                 fc.vn.d_valid_bits != nullptr)
                                    ? (fc.vn.d_valid_bits + (seg.valid_off >> 3u))
                                    : nullptr;
                }
                const uint32_t r_in_seg = static_cast<uint32_t>(r64 - vn_row_start);
                if (vn_is_local_dict != 0u && vn_seg_base != 0xFFFFFFFFu) {
                    if (!tqex_tl::ValidityBitIsValid(vn_valid_kind, vn_vwords, r_in_seg)) continue;
                    const uint32_t code =
                        tqex_tl::UnpackBitpackedU32(vn_packed, r_in_seg, vn_bit_width);
                    if (code == 0u || code >= vn_num_entries) continue;
                    val_hash = fref.d_ephemeral_dict_h64[vn_seg_base + code];
                } else {
                    const uint64_t *sym_r = nullptr;
                    const uint8_t *slen_r = nullptr;
                    const auto sp_r = tqex_gpu_store_internal::ReadVNativeSegRowDev(
                        fc.vn, vn_seg_idx, r_in_seg, sym_r, slen_r);
                    if (sp_r.is_null != 0u) continue;
                    val_hash = tqex_gpu_store_internal::VNativeRowHash64Dev(sp_r, sym_r, slen_r);
                }
            } else {
                const uint64_t *sym_r = nullptr;
                const uint8_t *slen_r = nullptr;
                const auto sp_r = tqex_gpu_store_internal::ReadFlexStrRowDev(fc, r, sym_r, slen_r);
                if (sp_r.is_null != 0u) continue;
                val_hash = tqex_gpu_store_internal::VNativeRowHash64Dev(sp_r, sym_r, slen_r);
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
                    eq = (NormFlexDictCode(col.d_flex->flex, crow) == dict_code_r);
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

// DistinctCompactValidKernel and DistinctCountSortedKernel live in grouped_agg_distinct_fast.hpp.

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

// ---------------------------------------------------------------------------
// Variant A6: Sort + Base-257 / Canonical Total Order + Segment Reduce Kernels
// ---------------------------------------------------------------------------

__global__ void CompactPassingRowsKernel(const uint64_t *global_filter, uint64_t row_count,
                                         uint32_t *d_rows_out, uint32_t *d_cnt) {
    __shared__ uint32_t s_scan[kBlockThreads];
    __shared__ uint32_t s_chunk[17];
    __shared__ uint32_t s_base;
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t base = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; base < row_count;
         base += block_stride) {
        const uint64_t r = base + tid;
        const bool active =
            (r < row_count) && (global_filter == nullptr || RowIsValid(global_filter, r));
        const uint32_t pos = BlockCompactAlloc256(active ? 1u : 0u, d_cnt, s_scan, s_chunk, s_base);
        if (active) d_rows_out[pos] = static_cast<uint32_t>(r);
    }
}

__global__ void A6EncodePrimaryKey64Kernel(GaggDeviceCol col, const uint32_t *d_rows, uint64_t n,
                                           uint64_t *d_keys_out, uint32_t *d_has_long_str) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += stride) {
        const uint32_t r = d_rows[i];
        if (col.dtype == TQEX_TCR_VARCHAR) {
            uint32_t len = 0u;
            d_keys_out[i] = EncodeVarcharBase257Key(col, r, &len);
            if (len > 7u && d_has_long_str != nullptr) atomicOr(d_has_long_str, 1u);
        } else if (col.dtype == TQEX_TCR_I128) {
            if (!ColRowValid(col, r)) {
                d_keys_out[i] = 0ULL;
            } else {
                const auto sv = LoadNumericAsI128(col, r);
                d_keys_out[i] = static_cast<uint64_t>(sv.hi) ^ 0x8000000000000000ULL;
            }
        } else {
            d_keys_out[i] = ColRowValid(col, r) ? EncodeTotalOrderKey64(col, r) : 0ULL;
        }
    }
}

__global__ void A6EncodeNullFlagKernel(GaggDeviceCol col, const uint32_t *d_rows, uint64_t n,
                                       uint8_t *d_null_flag) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += stride) {
        d_null_flag[i] = ColRowValid(col, d_rows[i]) ? 1u : 0u; // NULLs = 0 sort first
    }
}

__global__ void A6CheckVarcharPrefixTiesKernel(const uint64_t *d_sorted_b257, uint64_t n,
                                               uint32_t *d_has_tie) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x + 1ULL; i < n;
         i += stride) {
        if (d_sorted_b257[i] == d_sorted_b257[i - 1ULL] && d_sorted_b257[i] != 0ULL) {
            atomicOr(d_has_tie, 1u);
        }
    }
}

__global__ void A6MarkGroupHeadsKernel(GaggKeySet keys, const uint32_t *d_sorted_rows, uint64_t n,
                                       uint32_t *d_heads) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += stride) {
        d_heads[i] = (i == 0ULL || !KeyTuplesEqual(keys, d_sorted_rows[i - 1ULL], d_sorted_rows[i]))
                         ? 1u
                         : 0u;
    }
}

__global__ void A6FinalizeSegIdsAndRepsKernel(const uint32_t *d_heads, const uint32_t *d_sorted_rows,
                                              uint64_t n, uint32_t *d_seg_ids,
                                              uint32_t *d_rep_rows) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += stride) {
        const uint32_t g = d_seg_ids[i] - 1u;
        d_seg_ids[i] = g;
        if (d_heads[i] != 0u) d_rep_rows[g] = d_sorted_rows[i];
    }
}

__global__ void A6BuildRowPartialsKernel(GaggAggDesc ad, const uint32_t *d_sorted_rows, uint64_t n,
                                         GaggPartialAggState *d_out) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += stride) {
        const uint32_t r = d_sorted_rows[i];
        GaggPartialAggState st{};
        if (ad.agg_op == TQEX_GAGG_OP_MIN) {
            st.u0 = IsRowIdMinMaxCol(ad.val_col) ? static_cast<uint64_t>(kEmptyRowId)
                                                 : 0xFFFFFFFFFFFFFFFFULL;
        } else if (ad.agg_op == TQEX_GAGG_OP_MAX) {
            st.u0 = IsRowIdMinMaxCol(ad.val_col) ? static_cast<uint64_t>(kEmptyRowId) : 0ULL;
        }
        const bool pass = (ad.has_filter == 0u) || RowIsValid(ad.filter_bits, r);
        if (pass) {
            if (ad.agg_op == TQEX_GAGG_OP_COUNT_STAR) {
                st.u0 = 1ULL;
            } else if (ColRowValid(ad.val_col, r)) {
                switch (ad.agg_op) {
                case TQEX_GAGG_OP_COUNT:
                    st.u0 = 1ULL;
                    break;
                case TQEX_GAGG_OP_SUM_I128: {
                    const auto sv = LoadNumericAsI128(ad.val_col, r);
                    st.u0 = sv.lo;
                    st.u1 = static_cast<uint64_t>(sv.hi);
                    st.u2 = (sv.hi < 0) ? ~0ULL : 0ULL;
                    st.u3 = 1ULL;
                    break;
                }
                case TQEX_GAGG_OP_SUM_F64:
                    st.d0 = LoadNumericAsDouble(ad.val_col, r);
                    st.u3 = 1ULL;
                    break;
                case TQEX_GAGG_OP_AVG:
                    if (ad.is_int_avg != 0u) {
                        const auto sv = LoadNumericAsI128(ad.val_col, r);
                        st.u0 = sv.lo;
                        st.u1 = static_cast<uint64_t>(sv.hi);
                        st.u2 = (sv.hi < 0) ? ~0ULL : 0ULL;
                    } else {
                        st.d0 = LoadNumericAsDouble(ad.val_col, r);
                    }
                    st.u3 = 1ULL;
                    break;
                case TQEX_GAGG_OP_MIN:
                case TQEX_GAGG_OP_MAX:
                    if (IsRowIdMinMaxCol(ad.val_col)) {
                        st.u0 = static_cast<uint64_t>(r);
                    } else {
                        st.u0 = EncodeTotalOrderKey64(ad.val_col, r);
                        st.u3 = 1ULL;
                    }
                    break;
                case TQEX_GAGG_OP_VAR_SAMP:
                case TQEX_GAGG_OP_VAR_POP:
                case TQEX_GAGG_OP_STDDEV_SAMP:
                case TQEX_GAGG_OP_STDDEV_POP:
                    st.u3 = 1ULL;
                    st.d0 = LoadNumericAsDouble(ad.val_col, r);
                    st.d1 = 0.0;
                    break;
                default:
                    break;
                }
            }
        }
        d_out[i] = st;
    }
}

__global__ void A6UnpackPartialsToSoaKernel(GaggAggDesc ad, const GaggPartialAggState *d_in,
                                            uint64_t out_groups, AggSoaPtrs dst) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t g = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; g < out_groups;
         g += stride) {
        UnpackPartialToSoaSlot(ad, d_in[g], g, dst);
    }
}

// ---------------------------------------------------------------------------
// Variant A7: Exact Count-Min Sketch Heavy-Hitter Pruner + Scalable 64-Byte
//             Blocked Bloom Heavy-Hitter + Radix Top-K Kernels
// ---------------------------------------------------------------------------

constexpr uint32_t kBloomMinWords = 32768u;             // 32K * 8B = 256 KiB per level baseline
constexpr uint32_t kBloomMaxWords = 1u << 21u;          // 2M * 8B = 16 MiB/level symmetric cap (32 MiB total)
constexpr uint32_t kBloomLargeL1Words = 1u << 22u;      // 4M * 8B = 32 MiB L1 (uint64 atomicOr, L2-resident)
constexpr uint32_t kBloomLargeL2Words = 1u << 21u;      // 2M * 8B = 16 MiB L2 (48 MiB total, L2-resident)
constexpr uint32_t kBloomStage2HashCacheCap = 1u << 24u; // 16M * 4B = 64 MiB Stage-2 hash cache cap
constexpr uint64_t kA7RadixMaxCands = 32768ULL;
constexpr uint32_t kCms1WidthLarge = 1u << 22u;  // 4M * 4B = 16 MiB single-array L2-hot CMS
constexpr uint32_t kCms1WidthMed = 1u << 22u;    // 4M * 4B = 16 MiB single-array CMS
constexpr uint32_t kCms1WidthSmall = 1u << 21u;  // 2M * 4B = 8 MiB single-array CMS
constexpr uint32_t kCmsHhCap = 4096u;
constexpr uint32_t kCmsHhMask = kCmsHhCap - 1u;
constexpr uint32_t kCmsSmemSlots = 512u;         // 512-slot (8 KiB) wait-free SMEM combiner with reset
constexpr uint32_t kCmsSmemMask = kCmsSmemSlots - 1u;
constexpr uint32_t kCmsSmemResetThresh = 320u;
constexpr uint64_t kBloomStage2Seed = 0x9E3779B97F4A7C15ULL;
constexpr uint32_t kA7SkewSampleRows = 131072u;
constexpr uint32_t kA7SkewTableCap = 262144u;
constexpr uint32_t kA7SkewTableMask = kA7SkewTableCap - 1u;
constexpr uint32_t kA7ProbeTableCap = 512u;
constexpr uint32_t kA7ProbeTableMask = kA7ProbeTableCap - 1u;

__device__ __forceinline__ uint32_t Cms1IndexFromHash(uint64_t h, uint32_t cms_mask) {
    return (static_cast<uint32_t>(h) ^ static_cast<uint32_t>(h >> 32u)) & cms_mask;
}

// 128K-row L2-resident skew & cardinality detector: samples evenly-strided active rows into a
// 262144-slot 64-bit hash-matched counter table so uniform/nearly-unique inputs skip CMS cleanly
// and low-NDV fixed-key inputs bypass both CMS and Bloom directly into 1-pass hash aggregation.
// d_stats[0] = max_sample_cnt, d_stats[1] = sample_distinct, d_stats[2] = sample_ge2,
// d_stats[3] = sample_valid.
template <int kHashMode>
__global__ void A7SampleSkewKernel(GaggKeySet keys, const uint64_t *global_filter,
                                   const uint32_t *d_active_rows_or_null, uint64_t num_rows,
                                   uint64_t step, GaggDeviceCol ord_col, uint8_t filter_ord_null,
                                   uint64_t *d_sample_hash, uint32_t *d_sample_cnt,
                                   uint32_t *d_stats) {
    __shared__ uint32_t s_max[kBlockThreads];
    __shared__ uint32_t s_dist[kBlockThreads];
    __shared__ uint32_t s_ge2[kBlockThreads];
    __shared__ uint32_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint32_t s_idx = blockIdx.x * kBlockThreads + tid;
    uint32_t local_max = 0u;
    uint32_t local_dist = 0u;
    uint32_t local_ge2 = 0u;
    uint32_t local_valid = 0u;
    if (s_idx < kA7SkewSampleRows) {
        const uint64_t idx = static_cast<uint64_t>(s_idx) * step;
        if (idx < num_rows) {
            const uint32_t r =
                d_active_rows_or_null ? d_active_rows_or_null[idx] : static_cast<uint32_t>(idx);
            if ((global_filter == nullptr || RowIsValid(global_filter, r)) &&
                (filter_ord_null == 0u || ColRowValid(ord_col, r))) {
                local_valid = 1u;
                uint64_t h64 = 0ULL;
                if constexpr (kHashMode == 1) {
                    h64 = SplitMix64(LoadInlineFixed64Key(keys, r, false));
                } else if constexpr (kHashMode == 2) {
                    h64 = SplitMix64(LoadInlineFixed64Key(keys, r, true));
                } else if constexpr (kHashMode == 3) {
                    h64 = HashInlineFixed2Key128(keys, r);
                } else {
                    h64 = HashKeyTuple(keys, r);
                }
                if (h64 == 0ULL) h64 = 1ULL;
                uint32_t sl = static_cast<uint32_t>(h64) & kA7SkewTableMask;
                for (uint32_t p = 0u; p < 2u; ++p) {
                    uint64_t cur = AtomicLoadU64(&d_sample_hash[sl]);
                    if (cur == 0ULL) {
                        const uint64_t prev = AtomicCasU64(&d_sample_hash[sl], 0ULL, h64);
                        if (prev == 0ULL) {
                            local_dist = 1u;
                            cur = h64;
                        } else {
                            cur = prev;
                        }
                    }
                    if (cur == h64) {
                        const uint32_t c = atomicAdd(&d_sample_cnt[sl], 1u) + 1u;
                        if (c == 2u) local_ge2 = 1u;
                        if (c > local_max) local_max = c;
                        break;
                    }
                    sl = (sl + 1u) & kA7SkewTableMask;
                }
            }
        }
    }
    s_max[tid] = local_max;
    s_dist[tid] = local_dist;
    s_ge2[tid] = local_ge2;
    s_valid[tid] = local_valid;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) {
            if (s_max[tid + s] > s_max[tid]) s_max[tid] = s_max[tid + s];
            s_dist[tid] += s_dist[tid + s];
            s_ge2[tid] += s_ge2[tid + s];
            s_valid[tid] += s_valid[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0u) {
        if (s_max[0] > 0u) atomicMax(&d_stats[0], s_max[0]);
        if (s_dist[0] > 0u) atomicAdd(&d_stats[1], s_dist[0]);
        if (s_ge2[0] > 0u) atomicAdd(&d_stats[2], s_ge2[0]);
        if (s_valid[0] > 0u) atomicAdd(&d_stats[3], s_valid[0]);
    }
}

struct A7CmsHhCtx {
    uint64_t *d_hh_hash;
    uint32_t *d_hh_rep;
    uint32_t *d_hh_lb;
    uint32_t *d_hh_occupied;
};

// Lightweight 64-bit-hash heavy-hitter lower-bound tracker for Pass 1 CMS pruning.
// Exactness is always post-verified by A7CountGeThreshGroupsKernel over exact Pass 2 counts,
// so avoiding KeyTuplesEqual/VarcharRowsEqual inside the 100M-row Pass 1 kernel eliminates
// 3-deep nested call spills and doubles Pass 1 occupancy (2 -> 4 blocks/SM on sm_89).
static __device__ __noinline__ void A7CmsTrackHhHash64(const A7CmsHhCtx *ctx, uint64_t fh,
                                                       uint32_t frow, uint32_t frun) {
    const uint64_t h_nz = (fh == 0ULL) ? 1ULL : fh;
    uint64_t *d_hh_hash = ctx->d_hh_hash;
    uint32_t *d_hh_rep = ctx->d_hh_rep;
    uint32_t *d_hh_lb = ctx->d_hh_lb;
    uint32_t *d_hh_occupied = ctx->d_hh_occupied;
    uint32_t sl = static_cast<uint32_t>(h_nz) & kCmsHhMask;
    for (uint32_t step = 0u; step < 16u; ++step) {
        const uint64_t cur = d_hh_hash[sl];
        if (cur == h_nz) {
            atomicAdd(&d_hh_lb[sl], frun);
            return;
        }
        if (cur == 0ULL) {
            if (*reinterpret_cast<const volatile uint32_t *>(d_hh_occupied) >= 2048u) return;
            const uint64_t prev = AtomicCasU64(&d_hh_hash[sl], 0ULL, h_nz);
            if (prev == 0ULL) {
                d_hh_rep[sl] = frow;
                atomicAdd(d_hh_occupied, 1u);
                atomicAdd(&d_hh_lb[sl], frun);
                return;
            }
            if (prev == h_nz) {
                atomicAdd(&d_hh_lb[sl], frun);
                return;
            }
        }
        sl = (sl + 1u) & kCmsHhMask;
    }
}

// Block-shared POD segment + key descriptor for 1..4-key fixed + optional VNative LocalDict
// ephemeral-hash lookup (reloaded once per ~64K-row segment on tid == 0, zero per-row binary
// searches and zero __noinline__ HashKeyTuple calls on multi-key fixed+VARCHAR tuples).
struct VNativeSegSmemPod {
    uint32_t seg_idx;
    uint32_t seg_base;
    uint64_t row_start;
    uint64_t row_end;
    uint32_t num_entries;
    uint32_t empty_code;
    uint32_t flags;
    const uint8_t *packed;
    const uint64_t *vwords;
    uint8_t num_keys;
    uint8_t fast_multi;
    uint8_t vn_key_idx;
    uint8_t _pad0;
    GaggDeviceCol cols[4];
};

static __device__ __noinline__ void ReloadVNativeSegSmemPodDev(const GaggFlexVarcharRef *fref,
                                                               uint64_t row,
                                                               VNativeSegSmemPod *dst) {
    VNativeSegSlot tmp{};
    tmp.seg_idx = dst->seg_idx;
    tmp.row_start = dst->row_start;
    tmp.row_end = dst->row_end;
    if (!ReloadVNativeSegSlotDev(*fref, row, tmp)) {
        dst->seg_idx = 0xFFFFFFFFu;
        dst->seg_base = 0xFFFFFFFFu;
        dst->row_start = 0ULL;
        dst->row_end = 0ULL;
        dst->num_entries = 0u;
        dst->empty_code = 0xFFFFFFFFu;
        dst->flags = 0u;
        dst->packed = nullptr;
        dst->vwords = nullptr;
        return;
    }
    dst->seg_idx = tmp.seg_idx;
    dst->seg_base = tmp.seg_base;
    dst->row_start = tmp.row_start;
    dst->row_end = tmp.row_end;
    dst->num_entries = tmp.num_entries;
    dst->empty_code =
        (tmp.seg_idx < fref->flex.vn.num_segs) ? fref->flex.vn.d_segs[tmp.seg_idx].empty_code
                                               : 0xFFFFFFFFu;
    dst->flags = tmp.flags;
    dst->packed = tmp.packed;
    dst->vwords = tmp.vwords;
}

__device__ inline void InitSharedVNativeSegPod(const GaggKeySet *d_keys,
                                               const GaggFlexVarcharRef *&s_vn1_fref,
                                               VNativeSegSmemPod &s_vn1) {
    const GaggFlexVarcharRef *fref = nullptr;
    s_vn1.seg_idx = 0xFFFFFFFFu;
    s_vn1.seg_base = 0xFFFFFFFFu;
    s_vn1.row_start = 0ULL;
    s_vn1.row_end = 0ULL;
    s_vn1.num_entries = 0u;
    s_vn1.empty_code = 0xFFFFFFFFu;
    s_vn1.flags = 0u;
    s_vn1.packed = nullptr;
    s_vn1.vwords = nullptr;
    s_vn1.num_keys = 0u;
    s_vn1.fast_multi = 0u;
    s_vn1.vn_key_idx = 0xFFu;
    s_vn1._pad0 = 0u;
    if (d_keys->num_keys >= 1u && d_keys->num_keys <= 4u) {
        bool ok = true;
        uint8_t vn_idx = 0xFFu;
        for (uint32_t k = 0u; k < d_keys->num_keys; ++k) {
            const GaggDeviceCol &col = d_keys->cols[k];
            if (col.is_flex_varchar != 0u) {
                if (vn_idx != 0xFFu || col.d_flex == nullptr || col.d_flex->flex.kind != 1 ||
                    col.d_flex->flex.d_row_ids != nullptr ||
                    col.d_flex->d_ephemeral_dict_h64 == nullptr) {
                    ok = false;
                    break;
                }
                vn_idx = static_cast<uint8_t>(k);
                fref = col.d_flex;
            } else if (col.dtype == TQEX_TCR_VARCHAR || col.dtype == TQEX_TCR_I128 ||
                       col.val_transform != TQEX_GAGG_VAL_IDENTITY) {
                ok = false;
                break;
            } else {
                s_vn1.cols[k] = col;
            }
        }
        if (ok) {
            s_vn1.num_keys = static_cast<uint8_t>(d_keys->num_keys);
            s_vn1.fast_multi = 1u;
            s_vn1.vn_key_idx = vn_idx;
        } else {
            fref = nullptr;
        }
    }
    s_vn1_fref = fref;
}

__device__ inline void MaybeReloadSharedVNativeSegPod(const GaggFlexVarcharRef *vn1_fref,
                                                      const uint32_t *d_active_rows_or_null,
                                                      uint64_t base, uint32_t tid,
                                                      VNativeSegSmemPod &s_vn1) {
    if (vn1_fref == nullptr) return;
    const uint32_t r0 =
        d_active_rows_or_null ? d_active_rows_or_null[base] : static_cast<uint32_t>(base);
    if (s_vn1.seg_idx == 0xFFFFFFFFu || r0 < s_vn1.row_start || r0 >= s_vn1.row_end) {
        __syncthreads();
        if (tid == 0u) {
            ReloadVNativeSegSmemPodDev(vn1_fref, r0, &s_vn1);
        }
        __syncthreads();
    }
}

template <typename T>
__device__ __forceinline__ T CmsReadOnlyLoadT(const T *ptr) {
#if defined(TQEX_GPU_BACKEND_ROCM) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
    return *ptr;
#else
    return __ldg(ptr);
#endif
}

__device__ inline uint64_t HashRowWithSharedVNativeSegPod(const GaggKeySet *d_keys,
                                                          const GaggFlexVarcharRef *vn1_fref,
                                                          const VNativeSegSmemPod &s_vn1,
                                                          uint32_t r) {
    if (s_vn1.fast_multi != 0u) {
        if (vn1_fref != nullptr &&
            (s_vn1.seg_idx == 0xFFFFFFFFu || r < s_vn1.row_start || r >= s_vn1.row_end ||
             ((s_vn1.flags >> 24u) & 1u) == 0u || s_vn1.seg_base == 0xFFFFFFFFu)) {
            return HashKeyTuple(*d_keys, r);
        }
        uint64_t h = 0x243F6A8885A308D3ULL;
#pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            if (k >= s_vn1.num_keys) break;
            if (k == s_vn1.vn_key_idx) {
                const uint32_t row_in_seg = static_cast<uint32_t>(r - s_vn1.row_start);
                const uint8_t valid_kind = static_cast<uint8_t>((s_vn1.flags >> 16u) & 0xFFu);
                uint64_t term = 0xD1B54A32D192ED03ULL ^ static_cast<uint64_t>(k);
                if (tqex_tl::ValidityBitIsValid(valid_kind, s_vn1.vwords, row_in_seg)) {
                    const uint8_t bit_width = static_cast<uint8_t>((s_vn1.flags >> 8u) & 0xFFu);
                    uint32_t code = 0u;
                    if (bit_width == 8u) {
                        code = static_cast<uint32_t>(CmsReadOnlyLoadT(s_vn1.packed + row_in_seg));
                    } else if (bit_width == 16u &&
                               (reinterpret_cast<uintptr_t>(s_vn1.packed) & 1u) == 0u) {
                        code = static_cast<uint32_t>(CmsReadOnlyLoadT(
                            reinterpret_cast<const uint16_t *>(s_vn1.packed) + row_in_seg));
                    } else {
                        code = tqex_tl::UnpackBitpackedU32(s_vn1.packed, row_in_seg, bit_width);
                    }
                    if (code != 0u && code < s_vn1.num_entries) {
                        term = (code == s_vn1.empty_code)
                                   ? 0xBF58476D1CE4E5B9ULL
                                   : ReadOnlyLoadU64(
                                         &vn1_fref->d_ephemeral_dict_h64[s_vn1.seg_base + code]);
                    }
                }
                h = CombineHash64(h, term);
            } else {
                const GaggDeviceCol &col = s_vn1.cols[k];
                if (col.has_nulls != 0u && !ColRowValidFixed(col, r)) {
                    h = CombineHash64(h, 0xD1B54A32D192ED03ULL ^ static_cast<uint64_t>(k));
                } else {
                    uint64_t ord = 0ULL;
                    if (col.data != nullptr && (col.fixed_width == 0u || col.fixed_width == 8u) &&
                        col.dtype == TQEX_TCR_I64) {
                        ord = StreamLoadU64(static_cast<const uint64_t *>(col.data) + r) ^
                              0x8000000000000000ULL;
                    } else if (col.data != nullptr &&
                               (col.fixed_width == 0u || col.fixed_width == 4u) &&
                               col.dtype == TQEX_TCR_I32) {
                        ord = static_cast<uint64_t>(
                            StreamLoadU32(static_cast<const uint32_t *>(col.data) + r) ^
                            0x80000000u);
                    } else if (col.data != nullptr && col.fixed_width == 4u &&
                               col.dtype == TQEX_TCR_I64) {
                        const uint64_t sx = static_cast<uint64_t>(static_cast<int64_t>(
                            static_cast<int32_t>(
                                StreamLoadU32(static_cast<const uint32_t *>(col.data) + r))));
                        ord = sx ^ 0x8000000000000000ULL;
                    } else if (col.data != nullptr &&
                               (col.fixed_width == 0u || col.fixed_width == 1u) &&
                               col.dtype == TQEX_TCR_U8) {
                        ord = static_cast<uint64_t>(static_cast<const uint8_t *>(col.data)[r]);
                    } else if (col.data != nullptr && col.fixed_width == 1u &&
                               col.dtype == TQEX_TCR_I64) {
                        const uint64_t sx = static_cast<uint64_t>(static_cast<int64_t>(
                            static_cast<int8_t>(static_cast<const uint8_t *>(col.data)[r])));
                        ord = sx ^ 0x8000000000000000ULL;
                    } else {
                        ord = EncodeTotalOrderKey64Fixed(col, r);
                    }
                    h = CombineHash64(h, SplitMix64(ord));
                }
            }
        }
        return (h == 0ULL) ? 1ULL : h;
    }
    return HashKeyTuple(*d_keys, r);
}

// Register-hoisted non-null fixed-key decoder for CMS Pass 1 & Pass 2 loops (bit-exact with
// EncodeTotalOrderKey64Fixed / FastStreamEncodeKey64, eliminating per-row SMEM reloads/switches).
struct CmsFastFixedCol {
    const void *data;
    uint8_t fast_kind; // 1=I64(8B), 2=U64(8B), 3=I32(4B), 4=U32(4B), 5=I64(4B), 6=U64(4B), 0=generic
};

__device__ __forceinline__ CmsFastFixedCol MakeCmsFastFixedCol(const GaggDeviceCol &col) {
    CmsFastFixedCol fc{col.data, 0u};
    if (col.has_nulls != 0u || col.data == nullptr) return fc;
    if (col.fixed_width == 0u || col.fixed_width == 8u) {
        if (col.dtype == TQEX_TCR_I64) fc.fast_kind = 1u;
        else if (col.dtype == TQEX_TCR_U64) fc.fast_kind = 2u;
    }
    if (fc.fast_kind == 0u && (col.fixed_width == 0u || col.fixed_width == 4u)) {
        if (col.dtype == TQEX_TCR_I32) fc.fast_kind = 3u;
        else if (col.dtype == TQEX_TCR_U32) fc.fast_kind = 4u;
    }
    if (fc.fast_kind == 0u && col.fixed_width == 4u) {
        if (col.dtype == TQEX_TCR_I64) fc.fast_kind = 5u;
        else if (col.dtype == TQEX_TCR_U64) fc.fast_kind = 6u;
    }
    return fc;
}

__device__ __forceinline__ uint64_t CmsLoadFastKey64(const CmsFastFixedCol &fc,
                                                     const GaggDeviceCol &col, uint32_t r) {
    if (fc.fast_kind == 1u) {
        return StreamLoadU64(static_cast<const uint64_t *>(fc.data) + r) ^ 0x8000000000000000ULL;
    }
    if (fc.fast_kind == 2u) {
        return StreamLoadU64(static_cast<const uint64_t *>(fc.data) + r);
    }
    if (fc.fast_kind == 3u) {
        return static_cast<uint64_t>(StreamLoadU32(static_cast<const uint32_t *>(fc.data) + r) ^
                                     0x80000000u);
    }
    if (fc.fast_kind == 4u) {
        return static_cast<uint64_t>(StreamLoadU32(static_cast<const uint32_t *>(fc.data) + r));
    }
    if (fc.fast_kind == 5u) {
        const uint64_t sx = static_cast<uint64_t>(static_cast<int64_t>(
            static_cast<int32_t>(StreamLoadU32(static_cast<const uint32_t *>(fc.data) + r))));
        return sx ^ 0x8000000000000000ULL;
    }
    if (fc.fast_kind == 6u) {
        return static_cast<uint64_t>(StreamLoadU32(static_cast<const uint32_t *>(fc.data) + r));
    }
    return EncodeTotalOrderKey64Fixed(col, r);
}

// Dedicated ultra-lean vectorized uint4 CMS Pass 1 kernel for dense non-null 8-byte integer keys
// (I64/U64). Kept as a separate small kernel to guarantee <= 48 regs (0 spills, 4+ blocks/SM).
__launch_bounds__(256, 4)
__global__ void A7CmsPass1Dense8bKernel(const uint64_t *__restrict__ src64, uint64_t xor_mask,
                                        uint64_t num_rows, uint32_t hh_thresh,
                                        uint32_t *__restrict__ d_cms, uint32_t cms_mask,
                                        uint64_t *__restrict__ d_hh_hash,
                                        uint32_t *__restrict__ d_hh_rep,
                                        uint32_t *__restrict__ d_hh_lb,
                                        uint32_t *__restrict__ d_hh_occupied) {
    __shared__ uint64_t s_h[kCmsSmemSlots];
    __shared__ uint32_t s_cnt[kCmsSmemSlots];
    __shared__ uint32_t s_rep[kCmsSmemSlots];
    __shared__ uint32_t s_occ;
    __shared__ A7CmsHhCtx s_hh_ctx;
    const uint32_t tid = threadIdx.x;
    for (uint32_t s = tid; s < kCmsSmemSlots; s += kBlockThreads) {
        s_h[s] = 0ULL;
        s_cnt[s] = 0u;
        s_rep[s] = kEmptyRowId;
    }
    if (tid == 0u) {
        s_occ = 0u;
        s_hh_ctx.d_hh_hash = d_hh_hash;
        s_hh_ctx.d_hh_rep = d_hh_rep;
        s_hh_ctx.d_hh_lb = d_hh_lb;
        s_hh_ctx.d_hh_occupied = d_hh_occupied;
    }
    __syncthreads();

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);

    auto flush_global = [&](uint64_t fh, uint32_t frow, uint32_t frun) {
        const uint32_t i0 = Cms1IndexFromHash(fh, cms_mask);
        const uint32_t c0 = atomicAdd(&d_cms[i0], frun) + frun;
        if (c0 < hh_thresh) return;
        A7CmsTrackHhHash64(&s_hh_ctx, fh, frow, frun);
    };

    auto combine_or_flush = [&](uint64_t fh, uint32_t frow, uint32_t frun) {
        if (fh == 0ULL) {
            flush_global(fh, frow, frun);
            return;
        }
        const uint32_t s0 =
            (static_cast<uint32_t>(fh) ^ static_cast<uint32_t>(fh >> 16u)) & kCmsSmemMask;
        const uint64_t c0 = *reinterpret_cast<const volatile uint64_t *>(&s_h[s0]);
        if (c0 == fh) {
            atomicAdd(&s_cnt[s0], frun);
            return;
        }
        if (c0 == 0ULL &&
            *reinterpret_cast<const volatile uint32_t *>(&s_occ) < kCmsSmemResetThresh) {
            const uint64_t old = AtomicCasU64(&s_h[s0], 0ULL, fh);
            if (old == 0ULL) {
                s_rep[s0] = frow;
                atomicAdd(&s_cnt[s0], frun);
                atomicAdd(&s_occ, 1u);
                return;
            }
            if (old == fh) {
                atomicAdd(&s_cnt[s0], frun);
                return;
            }
        }
        flush_global(fh, frow, frun);
    };

    auto flush_smem_all = [&]() {
        for (uint32_t slot = tid; slot < kCmsSmemSlots; slot += kBlockThreads) {
            const uint32_t fcnt = s_cnt[slot];
            if (fcnt > 0u) {
                flush_global(s_h[slot], s_rep[slot], fcnt);
            }
        }
    };

    uint64_t p0_k = 0ULL;
    uint32_t p0_row = kEmptyRowId;
    uint32_t p0_run = 0u;
    uint64_t p1_k = 0ULL;
    uint32_t p1_row = kEmptyRowId;
    uint32_t p1_run = 0u;

    auto push_key = [&](uint64_t k0, uint32_t r) {
        if (p0_run != 0u && k0 == p0_k) {
            ++p0_run;
            return;
        }
        if (p1_run != 0u && k0 == p1_k) {
            ++p1_run;
            return;
        }
        if (p0_run == 0u) {
            p0_k = k0;
            p0_row = r;
            p0_run = 1u;
            return;
        }
        if (p1_run == 0u) {
            p1_k = k0;
            p1_row = r;
            p1_run = 1u;
            return;
        }
        if (p0_run <= p1_run) {
            combine_or_flush(SplitMix64(p0_k), p0_row, p0_run);
            p0_k = k0;
            p0_row = r;
            p0_run = 1u;
        } else {
            combine_or_flush(SplitMix64(p1_k), p1_row, p1_run);
            p1_k = k0;
            p1_row = r;
            p1_run = 1u;
        }
    };

    const uint64_t v_begin = (row_begin + 1ULL) >> 1u;
    const uint64_t v_end = row_end >> 1u;
    const uint64_t lead_end = (v_begin << 1u < row_end) ? (v_begin << 1u) : row_end;
    if (row_begin + tid < lead_end) {
        const uint32_t r = static_cast<uint32_t>(row_begin + tid);
        push_key(StreamLoadU64(&src64[r]) ^ xor_mask, r);
    }
    const uint4 *__restrict__ src4 = reinterpret_cast<const uint4 *>(src64);
    uint32_t tile_iter = 0u;
    for (uint64_t vb = v_begin; vb < v_end; vb += kBlockThreads, ++tile_iter) {
        const uint64_t vi = vb + tid;
        if (vi < v_end) {
            const uint4 v = StreamLoadU4(&src4[vi]);
            const uint32_t r0 = static_cast<uint32_t>(vi << 1u);
            const uint64_t q0 = static_cast<uint64_t>(v.x) | (static_cast<uint64_t>(v.y) << 32u);
            const uint64_t q1 = static_cast<uint64_t>(v.z) | (static_cast<uint64_t>(v.w) << 32u);
            push_key(q0 ^ xor_mask, r0);
            push_key(q1 ^ xor_mask, r0 + 1u);
        }
        if ((tile_iter & 63u) == 63u) {
            __syncthreads();
            if (s_occ >= kCmsSmemResetThresh) {
                __syncthreads();
                flush_smem_all();
                for (uint32_t s = tid; s < kCmsSmemSlots; s += kBlockThreads) {
                    s_h[s] = 0ULL;
                    s_cnt[s] = 0u;
                    s_rep[s] = kEmptyRowId;
                }
                if (tid == 0u) s_occ = 0u;
                __syncthreads();
            }
        }
    }
    const uint64_t tail_start = (v_end > v_begin) ? (v_end << 1u) : lead_end;
    if (tail_start + tid < row_end) {
        const uint32_t r = static_cast<uint32_t>(tail_start + tid);
        push_key(StreamLoadU64(&src64[r]) ^ xor_mask, r);
    }
    if (p0_run > 0u) combine_or_flush(SplitMix64(p0_k), p0_row, p0_run);
    if (p1_run > 0u) combine_or_flush(SplitMix64(p1_k), p1_row, p1_run);

    __syncthreads();
    flush_smem_all();
}

// Pass 1 of exact CMS Heavy-Hitter Lower-Bound Pruner:
// - Uses a lightweight 128-slot (2 KiB) wait-free block SMEM pre-combiner (reset_thresh = 80)
//   plus per-thread register run-coalescing (all modes 0..3) into an L2-hot single-array
//   (up to 8M * 4B = 32 MiB) conservative CMS (1 global L2 atomic per flush, 0 false negatives).
// - Uses lightweight 64-bit hash heavy-hitter tracking (exactness post-verified over exact
//   Pass 2 counts) so all 4 modes compile at <= 64 regs (4 blocks/SM on sm_89, 0 spills).
// - Hoists fixed key decoders into registers and skips all-zero 256-row filter tiles uniformly.
// kHashMode: 0 = generic/VNative hash, 1 = single fixed64, 2 = packed pair32, 3 = 2-key fixed128.
template <int kHashMode>
__launch_bounds__(256, 4)
__global__ void A7CmsPass1Kernel(const GaggKeySet *__restrict__ d_keys,
                                 const uint64_t *__restrict__ global_filter,
                                 const uint32_t *__restrict__ d_active_rows_or_null,
                                 uint64_t num_rows, GaggDeviceCol ord_col, uint8_t filter_ord_null,
                                 uint32_t hh_thresh, uint32_t *__restrict__ d_cms,
                                 uint32_t cms_mask, uint64_t *__restrict__ d_hh_slots,
                                 uint64_t *__restrict__ d_hh_hash, uint32_t *__restrict__ d_hh_rep,
                                 uint32_t *__restrict__ d_hh_lb,
                                 uint32_t *__restrict__ d_hh_occupied) {
    (void)d_hh_slots;
    __shared__ uint64_t s_h[kCmsSmemSlots];
    __shared__ uint32_t s_cnt[kCmsSmemSlots];
    __shared__ uint32_t s_rep[kCmsSmemSlots];
    __shared__ uint32_t s_occ;
    __shared__ A7CmsHhCtx s_hh_ctx;
    __shared__ std::conditional_t<kHashMode == 0, VNativeSegSmemPod, uint32_t> s_vn1;
    __shared__ const GaggFlexVarcharRef *s_vn1_fref;
    __shared__ std::conditional_t<kHashMode != 0, GaggDeviceCol, uint32_t> s_kcol0;
    __shared__ std::conditional_t<(kHashMode == 2 || kHashMode == 3), GaggDeviceCol, uint32_t>
        s_kcol1;
    const uint32_t tid = threadIdx.x;
    for (uint32_t s = tid; s < kCmsSmemSlots; s += kBlockThreads) {
        s_h[s] = 0ULL;
        s_cnt[s] = 0u;
        s_rep[s] = kEmptyRowId;
    }
    if (tid == 0u) {
        s_occ = 0u;
        s_hh_ctx.d_hh_hash = d_hh_hash;
        s_hh_ctx.d_hh_rep = d_hh_rep;
        s_hh_ctx.d_hh_lb = d_hh_lb;
        s_hh_ctx.d_hh_occupied = d_hh_occupied;
        if constexpr (kHashMode == 0) {
            InitSharedVNativeSegPod(d_keys, s_vn1_fref, s_vn1);
        } else {
            s_vn1_fref = nullptr;
            s_kcol0 = d_keys->cols[0];
            if constexpr (kHashMode == 2 || kHashMode == 3) {
                s_kcol1 = d_keys->cols[1];
            }
        }
    }
    __syncthreads();
    (void)s_vn1;
    (void)s_vn1_fref;
    (void)s_kcol0;
    (void)s_kcol1;

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);

    auto flush_global = [&](uint64_t fh, uint32_t frow, uint32_t frun) {
        const uint32_t i0 = Cms1IndexFromHash(fh, cms_mask);
        const uint32_t c0 = atomicAdd(&d_cms[i0], frun) + frun;
        if (c0 < hh_thresh) return;
        A7CmsTrackHhHash64(&s_hh_ctx, fh, frow, frun);
    };

    auto combine_or_flush = [&](uint64_t fh, uint32_t frow, uint32_t frun) {
        if (fh == 0ULL) {
            flush_global(fh, frow, frun);
            return;
        }
        const uint32_t s0 =
            (static_cast<uint32_t>(fh) ^ static_cast<uint32_t>(fh >> 16u)) & kCmsSmemMask;
        const uint64_t c0 = *reinterpret_cast<const volatile uint64_t *>(&s_h[s0]);
        if (c0 == fh) {
            atomicAdd(&s_cnt[s0], frun);
            return;
        }
        if (c0 == 0ULL && *reinterpret_cast<const volatile uint32_t *>(&s_occ) < kCmsSmemResetThresh) {
            const uint64_t old = AtomicCasU64(&s_h[s0], 0ULL, fh);
            if (old == 0ULL) {
                s_rep[s0] = frow;
                atomicAdd(&s_cnt[s0], frun);
                atomicAdd(&s_occ, 1u);
                return;
            }
            if (old == fh) {
                atomicAdd(&s_cnt[s0], frun);
                return;
            }
        }
        flush_global(fh, frow, frun);
    };

    auto flush_smem_all = [&]() {
        for (uint32_t slot = tid; slot < kCmsSmemSlots; slot += kBlockThreads) {
            const uint32_t fcnt = s_cnt[slot];
            if (fcnt > 0u) {
                flush_global(s_h[slot], s_rep[slot], fcnt);
            }
        }
    };

    auto maybe_reset_smem = [&](uint32_t iter) {
        if ((iter & 63u) == 63u) {
            __syncthreads();
            const bool do_reset = (s_occ >= kCmsSmemResetThresh);
            if (do_reset) {
                __syncthreads();
                flush_smem_all();
                for (uint32_t s = tid; s < kCmsSmemSlots; s += kBlockThreads) {
                    s_h[s] = 0ULL;
                    s_cnt[s] = 0u;
                    s_rep[s] = kEmptyRowId;
                }
                if (tid == 0u) s_occ = 0u;
                __syncthreads();
            }
        }
    };

    const bool fast_filter_skip = (global_filter != nullptr && d_active_rows_or_null == nullptr);
    auto tile_filter_empty = [&](uint64_t base) -> bool {
        if (!fast_filter_skip) return false;
        const uint64_t b1 = (base + kBlockThreads < row_end) ? (base + kBlockThreads) : row_end;
        const uint64_t w0 = base >> 6u;
        const uint64_t w1 = (b1 + 63ULL) >> 6u;
        uint64_t any_w = 0ULL;
        for (uint64_t w = w0; w < w1; ++w) {
            any_w |= ReadOnlyLoadU64(&global_filter[w]);
        }
        return any_w == 0ULL;
    };

    if constexpr (kHashMode == 0) {
        uint64_t prev_h64 = 0ULL;
        uint32_t prev_row = kEmptyRowId;
        uint32_t prev_run = 0u;
        uint32_t tile_iter = 0u;
        for (uint64_t base = row_begin; base < row_end; base += kBlockThreads) {
            if (tile_filter_empty(base)) continue;
            MaybeReloadSharedVNativeSegPod(s_vn1_fref, d_active_rows_or_null, base, tid, s_vn1);
            const uint64_t i = base + tid;
            if (i < row_end) {
                const uint32_t r =
                    d_active_rows_or_null ? d_active_rows_or_null[i] : static_cast<uint32_t>(i);
                if ((global_filter == nullptr || RowIsValid(global_filter, r)) &&
                    (filter_ord_null == 0u || ColRowValid(ord_col, r))) {
                    const uint64_t h64 =
                        HashRowWithSharedVNativeSegPod(d_keys, s_vn1_fref, s_vn1, r);
                    if (prev_run != 0u && h64 == prev_h64) {
                        ++prev_run;
                    } else {
                        if (prev_run != 0u) {
                            combine_or_flush(prev_h64, prev_row, prev_run);
                        }
                        prev_h64 = h64;
                        prev_row = r;
                        prev_run = 1u;
                    }
                }
            }
            maybe_reset_smem(tile_iter++);
        }
        if (prev_run != 0u) {
            combine_or_flush(prev_h64, prev_row, prev_run);
        }
    } else if constexpr (kHashMode == 1 || kHashMode == 2) {
        // 2-entry register Space-Saving run-coalescer: pins hottest key + catches alternating runs
        // in registers with zero SplitMix64, SMEM, or global atomic traffic on hits.
        uint64_t p0_k = 0ULL;
        uint32_t p0_row = kEmptyRowId;
        uint32_t p0_run = 0u;
        uint64_t p1_k = 0ULL;
        uint32_t p1_row = kEmptyRowId;
        uint32_t p1_run = 0u;

        auto push_key = [&](uint64_t k0, uint32_t r) {
            if (p0_run != 0u && k0 == p0_k) {
                ++p0_run;
                return;
            }
            if (p1_run != 0u && k0 == p1_k) {
                ++p1_run;
                return;
            }
            if (p0_run == 0u) {
                p0_k = k0;
                p0_row = r;
                p0_run = 1u;
                return;
            }
            if (p1_run == 0u) {
                p1_k = k0;
                p1_row = r;
                p1_run = 1u;
                return;
            }
            if (p0_run <= p1_run) {
                combine_or_flush(SplitMix64(p0_k), p0_row, p0_run);
                p0_k = k0;
                p0_row = r;
                p0_run = 1u;
            } else {
                combine_or_flush(SplitMix64(p1_k), p1_row, p1_run);
                p1_k = k0;
                p1_row = r;
                p1_run = 1u;
            }
        };

        bool handled_fast_u4 = false;
        if constexpr (kHashMode == 1) {
            const bool is_4b_int =
                (global_filter == nullptr && d_active_rows_or_null == nullptr &&
                 filter_ord_null == 0u && s_kcol0.has_nulls == 0u &&
                 ((reinterpret_cast<uintptr_t>(s_kcol0.data) & 15u) == 0u) &&
                 ((s_kcol0.fixed_width == 4u &&
                   (s_kcol0.dtype == TQEX_TCR_I32 || s_kcol0.dtype == TQEX_TCR_U32 ||
                    s_kcol0.dtype == TQEX_TCR_I64 || s_kcol0.dtype == TQEX_TCR_U64)) ||
                  (s_kcol0.fixed_width == 0u &&
                   (s_kcol0.dtype == TQEX_TCR_I32 || s_kcol0.dtype == TQEX_TCR_U32))));
            if (is_4b_int) {
                handled_fast_u4 = true;
                const uint32_t *__restrict__ src32 =
                    static_cast<const uint32_t *>(s_kcol0.data);
                const int32_t dt = s_kcol0.dtype;
                auto enc32 = [dt](uint32_t raw) -> uint64_t {
                    if (dt == TQEX_TCR_I32) return static_cast<uint64_t>(raw ^ 0x80000000u);
                    if (dt == TQEX_TCR_U32) return static_cast<uint64_t>(raw);
                    const uint64_t sx = static_cast<uint64_t>(
                        static_cast<int64_t>(static_cast<int32_t>(raw)));
                    return (dt == TQEX_TCR_I64) ? (sx ^ 0x8000000000000000ULL) : sx;
                };
                const uint64_t v_begin = (row_begin + 3ULL) >> 2u;
                const uint64_t v_end = row_end >> 2u;
                const uint64_t lead_end = (v_begin << 2u < row_end) ? (v_begin << 2u) : row_end;
                if (row_begin + tid < lead_end) {
                    const uint32_t r = static_cast<uint32_t>(row_begin + tid);
                    push_key(enc32(StreamLoadU32(&src32[r])), r);
                }
                const uint4 *__restrict__ src4 = reinterpret_cast<const uint4 *>(src32);
                uint32_t tile_iter = 0u;
                for (uint64_t vb = v_begin; vb < v_end; vb += kBlockThreads, ++tile_iter) {
                    const uint64_t vi = vb + tid;
                    if (vi < v_end) {
                        const uint4 v = StreamLoadU4(&src4[vi]);
                        const uint32_t r0 = static_cast<uint32_t>(vi << 2u);
#pragma unroll 1
                        for (uint32_t lane = 0u; lane < 4u; ++lane) {
                            const uint32_t raw =
                                (lane == 0u) ? v.x : ((lane == 1u) ? v.y : ((lane == 2u) ? v.z : v.w));
                            push_key(enc32(raw), r0 + lane);
                        }
                    }
                    maybe_reset_smem(tile_iter);
                }
                const uint64_t tail_start = (v_end > v_begin) ? (v_end << 2u) : lead_end;
                if (tail_start + tid < row_end) {
                    const uint32_t r = static_cast<uint32_t>(tail_start + tid);
                    push_key(enc32(StreamLoadU32(&src32[r])), r);
                }
            }
        }
        if (!handled_fast_u4) {
            const CmsFastFixedCol fc0 = MakeCmsFastFixedCol(s_kcol0);
            CmsFastFixedCol fc1{nullptr, 0u};
            if constexpr (kHashMode == 2) {
                fc1 = MakeCmsFastFixedCol(s_kcol1);
            }
            uint32_t tile_iter = 0u;
            for (uint64_t base = row_begin; base < row_end; base += kBlockThreads) {
                if (tile_filter_empty(base)) continue;
                const uint64_t i = base + tid;
                if (i < row_end) {
                    const uint32_t r =
                        d_active_rows_or_null ? d_active_rows_or_null[i] : static_cast<uint32_t>(i);
                    if ((global_filter == nullptr || RowIsValid(global_filter, r)) &&
                        (filter_ord_null == 0u || ColRowValid(ord_col, r))) {
                        uint64_t k0 = 0ULL;
                        if constexpr (kHashMode == 1) {
                            k0 = CmsLoadFastKey64(fc0, s_kcol0, r);
                        } else {
                            const uint64_t hi = static_cast<uint64_t>(
                                static_cast<uint32_t>(CmsLoadFastKey64(fc0, s_kcol0, r)));
                            const uint64_t lo = static_cast<uint64_t>(
                                static_cast<uint32_t>(CmsLoadFastKey64(fc1, s_kcol1, r)));
                            k0 = (hi << 32u) | lo;
                        }
                        push_key(k0, r);
                    }
                }
                maybe_reset_smem(tile_iter++);
            }
        }
        if (p0_run > 0u) combine_or_flush(SplitMix64(p0_k), p0_row, p0_run);
        if (p1_run > 0u) combine_or_flush(SplitMix64(p1_k), p1_row, p1_run);
    } else {
        // kHashMode == 3: 2-key 128-bit fixed tuple with 1-entry register run-coalescer.
        const CmsFastFixedCol fc0 = MakeCmsFastFixedCol(s_kcol0);
        const CmsFastFixedCol fc1 = MakeCmsFastFixedCol(s_kcol1);
        uint64_t prev_k0 = 0ULL;
        uint64_t prev_k1 = 0ULL;
        uint32_t prev_row = kEmptyRowId;
        uint32_t prev_run = 0u;
        uint32_t tile_iter = 0u;
        for (uint64_t base = row_begin; base < row_end; base += kBlockThreads) {
            if (tile_filter_empty(base)) continue;
            const uint64_t i = base + tid;
            if (i < row_end) {
                const uint32_t r =
                    d_active_rows_or_null ? d_active_rows_or_null[i] : static_cast<uint32_t>(i);
                if ((global_filter == nullptr || RowIsValid(global_filter, r)) &&
                    (filter_ord_null == 0u || ColRowValid(ord_col, r))) {
                    const uint64_t k0 = CmsLoadFastKey64(fc0, s_kcol0, r);
                    const uint64_t k1 = CmsLoadFastKey64(fc1, s_kcol1, r);
                    if (prev_run != 0u && k0 == prev_k0 && k1 == prev_k1) {
                        ++prev_run;
                    } else {
                        if (prev_run != 0u) {
                            uint64_t ph = CombineHash64(0x243F6A8885A308D3ULL, SplitMix64(prev_k0));
                            ph = CombineHash64(ph, SplitMix64(prev_k1));
                            if (ph == 0ULL) ph = 1ULL;
                            combine_or_flush(ph, prev_row, prev_run);
                        }
                        prev_k0 = k0;
                        prev_k1 = k1;
                        prev_row = r;
                        prev_run = 1u;
                    }
                }
            }
            maybe_reset_smem(tile_iter++);
        }
        if (prev_run > 0u) {
            uint64_t ph = CombineHash64(0x243F6A8885A308D3ULL, SplitMix64(prev_k0));
            ph = CombineHash64(ph, SplitMix64(prev_k1));
            if (ph == 0ULL) ph = 1ULL;
            combine_or_flush(ph, prev_row, prev_run);
        }
    }

    __syncthreads();
    flush_smem_all();
}

// ---------------------------------------------------------------------------
// Weighted LocalDict-Entry Exact Top-K Fast Path Helpers & Kernels
// ---------------------------------------------------------------------------

// Early-exit check verifying whether every row in `col` equals row 0 (including all-NULL).
__global__ void CheckColAllEqualKernel(GaggDeviceCol col, uint64_t num_rows,
                                       uint32_t *d_not_const) {
    if (num_rows <= 1ULL) return;
    const bool v0 = ColRowValid(col, 0ULL);
    const bool is_flat_varchar = (col.dtype == TQEX_TCR_VARCHAR && col.is_flex_varchar == 0u);
    const uint64_t k0 = (!is_flat_varchar && v0) ? EncodeTotalOrderKey64Fixed(col, 0ULL) : 0ULL;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    uint32_t iter = 0u;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; r < num_rows;
         r += stride, ++iter) {
        if ((iter & 15u) == 0u &&
            *reinterpret_cast<const volatile uint32_t *>(d_not_const) != 0u) {
            return;
        }
        const bool vr = ColRowValid(col, r);
        if (vr != v0) {
            atomicOr(d_not_const, 1u);
            return;
        }
        if (vr) {
            const bool eq = is_flat_varchar ? VarcharRowsEqual(col, 0ULL, r)
                                            : (EncodeTotalOrderKey64Fixed(col, r) == k0);
            if (!eq) {
                atomicOr(d_not_const, 1u);
                return;
            }
        }
    }
}

__device__ inline uint32_t VNativeLocalDictFindSegDev(const uint32_t *d_ld_prefix,
                                                      uint32_t num_segs, uint32_t eid) {
    uint32_t lo = 0u;
    uint32_t hi = num_segs;
    while (lo + 1u < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        if (d_ld_prefix[mid] <= eid) lo = mid;
        else hi = mid;
    }
    return lo;
}

__device__ inline bool VNativeLocalDictEntriesEqualRawDev(
    const tqex_gpu_store_internal::VarcharNativeSegDesc *d_segs, const uint32_t *d_idx,
    const uint8_t *d_bytes, const uint32_t *d_ld_prefix, uint32_t num_segs, uint32_t eid_a,
    uint32_t eid_b) {
    if (eid_a == eid_b) return true;
    const uint32_t seg_a = VNativeLocalDictFindSegDev(d_ld_prefix, num_segs, eid_a);
    const uint32_t seg_b = VNativeLocalDictFindSegDev(d_ld_prefix, num_segs, eid_b);
    const uint32_t code_a = eid_a - d_ld_prefix[seg_a];
    const uint32_t code_b = eid_b - d_ld_prefix[seg_b];
    if (seg_a == seg_b && code_a == code_b) return true;
    const auto &sa = d_segs[seg_a];
    const auto &sb = d_segs[seg_b];
    const auto sp_a = tqex_tl::VarcharNativeReadLocalDictEntry(
        code_a, sa.num_entries, sa.empty_code, sa.bytes_len, d_idx ? (d_idx + sa.idx_off) : nullptr,
        d_bytes ? (d_bytes + sa.bytes_off) : nullptr);
    const auto sp_b = tqex_tl::VarcharNativeReadLocalDictEntry(
        code_b, sb.num_entries, sb.empty_code, sb.bytes_len, d_idx ? (d_idx + sb.idx_off) : nullptr,
        d_bytes ? (d_bytes + sb.bytes_off) : nullptr);
    return tqex_gpu_store_internal::VNativeSpansEqualDev(sp_a, nullptr, nullptr, sp_b, nullptr,
                                                         nullptr);
}

__device__ inline bool VNativeLocalDictEntriesEqualDev(
    const tqex_gpu_store_internal::VNativeColView &vn, const uint32_t *d_ld_prefix,
    uint32_t num_segs, uint32_t eid_a, uint32_t eid_b) {
    return VNativeLocalDictEntriesEqualRawDev(vn.d_segs, vn.d_idx, vn.d_bytes, d_ld_prefix,
                                              num_segs, eid_a, eid_b);
}

struct A7LocalDictHhCtx {
    const tqex_gpu_store_internal::VarcharNativeSegDesc *d_segs;
    const uint32_t *d_idx;
    const uint8_t *d_bytes;
    const uint32_t *d_ld_prefix;
    uint64_t *d_hh_slots;
    uint64_t *d_hh_hash;
    uint32_t *d_hh_lb;
    uint32_t *d_hh_occupied;
    uint32_t num_segs;
};

struct A7LocalDictSegSmemPod {
    uint32_t cur_s;
    uint32_t base;
    uint32_t end;
    uint32_t num_entries;
    uint32_t empty_code;
    uint32_t bytes_len;
    uint64_t weights_off;
    const uint32_t *idx_buf;
    const uint8_t *seg_bytes;
};

static __device__ __noinline__ void LoadLocalDictSegMetaDev(
    const A7LocalDictHhCtx *ctx, uint32_t pos32, A7LocalDictSegSmemPod *s_seg) {
    uint32_t s = 0u;
    if (s_seg->cur_s != 0xFFFFFFFFu && s_seg->cur_s + 1u < ctx->num_segs &&
        pos32 >= s_seg->end && pos32 < ctx->d_ld_prefix[s_seg->cur_s + 2u]) {
        s = s_seg->cur_s + 1u;
    } else {
        s = VNativeLocalDictFindSegDev(ctx->d_ld_prefix, ctx->num_segs, pos32);
    }
    s_seg->cur_s = s;
    s_seg->base = ctx->d_ld_prefix[s];
    s_seg->end = ctx->d_ld_prefix[s + 1u];
    const auto &seg = ctx->d_segs[s];
    s_seg->num_entries = seg.num_entries;
    s_seg->empty_code = seg.empty_code;
    s_seg->bytes_len = seg.bytes_len;
    s_seg->weights_off = seg.weights_off;
    s_seg->idx_buf = ctx->d_idx ? (ctx->d_idx + seg.idx_off) : nullptr;
    s_seg->seg_bytes = ctx->d_bytes ? (ctx->d_bytes + seg.bytes_off) : nullptr;
}

static __device__ __noinline__ uint32_t CheckLocalDictSpecialDev(const A7LocalDictSegSmemPod *s_seg,
                                                                 uint32_t code) {
    const auto sp = tqex_tl::VarcharNativeReadLocalDictEntry(
        code, s_seg->num_entries, s_seg->empty_code, s_seg->bytes_len, s_seg->idx_buf,
        s_seg->seg_bytes);
    if (sp.is_null != 0u) return 1u;
    if (sp.len == 0u) return 2u;
    return 0u;
}

static __device__ __noinline__ void A7LocalDictTrackHh(const A7LocalDictHhCtx *ctx, uint64_t fh,
                                                       uint32_t feid, uint32_t fw) {
    (void)feid;
    const uint64_t h_nz = (fh == 0ULL) ? 1ULL : fh;
    uint64_t *d_hh_hash = ctx->d_hh_hash;
    uint32_t *d_hh_lb = ctx->d_hh_lb;
    uint32_t *d_hh_occupied = ctx->d_hh_occupied;
    uint32_t sl = static_cast<uint32_t>(h_nz) & kCmsHhMask;
    for (uint32_t step = 0u; step < 16u; ++step) {
        const uint64_t cur = d_hh_hash[sl];
        if (cur == h_nz) {
            atomicAdd(&d_hh_lb[sl], fw);
            return;
        }
        if (cur == 0ULL) {
            if (*reinterpret_cast<const volatile uint32_t *>(d_hh_occupied) >= 2048u) return;
            const uint64_t prev = AtomicCasU64(&d_hh_hash[sl], 0ULL, h_nz);
            if (prev == 0ULL) {
                atomicAdd(d_hh_occupied, 1u);
                atomicAdd(&d_hh_lb[sl], fw);
                return;
            }
            if (prev == h_nz) {
                atomicAdd(&d_hh_lb[sl], fw);
                return;
            }
        }
        sl = (sl + 1u) & kCmsHhMask;
    }
}

// Ultra-lean weighted CMS Pass 1 over pre-hashed LocalDict entries (d_dict_h64 + d_local_weights).
// Decoupled from ComputeEphemeralLocalDictHashesKernel so HBM string streaming runs at full
// bandwidth (~900 GB/s), while this pure-integer pass runs with <= 32 regs, 0 stack, 0 spills,
// block-shared segment metadata, and zero per-tile barriers inside each segment.
// d_special[0] = null_total, [1] = empty_total, [2] = null_eid, [3] = empty_eid.
__launch_bounds__(256)
__global__ void A7LocalDictWeightedCmsFromHashesKernel(
    tqex_gpu_store_internal::VNativeColView vn, const uint32_t *d_local_weights,
    const uint64_t *d_dict_h64, const uint32_t *d_ld_prefix, uint32_t num_segs,
    uint32_t total_entries, uint32_t hh_thresh, uint32_t *d_cms, uint32_t cms_mask,
    uint64_t *d_hh_slots, uint64_t *d_hh_hash, uint32_t *d_hh_lb, uint32_t *d_hh_occupied,
    uint64_t *d_special) {
    __shared__ A7LocalDictHhCtx s_hh_ctx;
    __shared__ A7LocalDictSegSmemPod s_seg;
    const uint32_t tid = threadIdx.x;
    if (tid == 0u) {
        s_hh_ctx.d_segs = vn.d_segs;
        s_hh_ctx.d_idx = vn.d_idx;
        s_hh_ctx.d_bytes = vn.d_bytes;
        s_hh_ctx.d_ld_prefix = d_ld_prefix;
        s_hh_ctx.d_hh_slots = d_hh_slots;
        s_hh_ctx.d_hh_hash = d_hh_hash;
        s_hh_ctx.d_hh_lb = d_hh_lb;
        s_hh_ctx.d_hh_occupied = d_hh_occupied;
        s_hh_ctx.num_segs = num_segs;
        s_seg.cur_s = 0xFFFFFFFFu;
        s_seg.base = 0u;
        s_seg.end = 0u;
        s_seg.num_entries = 0u;
        s_seg.empty_code = 0xFFFFFFFFu;
        s_seg.bytes_len = 0u;
        s_seg.weights_off = 0ULL;
        s_seg.idx_buf = nullptr;
        s_seg.seg_bytes = nullptr;
    }
    __syncthreads();

    uint64_t entry_begin = 0ULL;
    uint64_t entry_end = 0ULL;
    ComputeBlockRowChunk(static_cast<uint64_t>(total_entries), entry_begin, entry_end);

    uint64_t local_null_w = 0ULL;
    uint64_t local_empty_w = 0ULL;
    uint32_t local_null_eid = kEmptyRowId;
    uint32_t local_empty_eid = kEmptyRowId;

    uint64_t pos = entry_begin;
    while (pos < entry_end) {
        const uint32_t pos32 = static_cast<uint32_t>(pos);
        if (tid == 0u) {
            LoadLocalDictSegMetaDev(&s_hh_ctx, pos32, &s_seg);
        }
        __syncthreads();

        const uint64_t seg_limit = (entry_end < static_cast<uint64_t>(s_seg.end))
                                       ? entry_end
                                       : static_cast<uint64_t>(s_seg.end);
        const uint32_t seg_base = s_seg.base;
        const uint32_t seg_num_entries = s_seg.num_entries;
        const uint32_t seg_empty_code = s_seg.empty_code;
        const uint32_t *seg_weights = d_local_weights + s_seg.weights_off;

        for (uint64_t e64 = pos + tid; e64 < seg_limit; e64 += kBlockThreads) {
            const uint32_t eid = static_cast<uint32_t>(e64);
            const uint32_t code = eid - seg_base;
            if (code >= seg_num_entries) continue;
            const uint32_t w = StreamLoadU32(&seg_weights[code]);
            if (w == 0u) continue;
            if (code == 0u) {
                local_null_w += static_cast<uint64_t>(w);
                if (local_null_eid == kEmptyRowId) local_null_eid = eid;
                continue;
            }
            if (code == seg_empty_code) {
                local_empty_w += static_cast<uint64_t>(w);
                if (local_empty_eid == kEmptyRowId) local_empty_eid = eid;
                continue;
            }
            const uint64_t h64 = StreamLoadU64(&d_dict_h64[eid]);
            if (h64 == 0xBF58476D1CE4E5B9ULL) {
                const uint32_t sp_cls = CheckLocalDictSpecialDev(&s_seg, code);
                if (sp_cls == 1u) {
                    local_null_w += static_cast<uint64_t>(w);
                    if (local_null_eid == kEmptyRowId) local_null_eid = eid;
                    continue;
                }
                if (sp_cls == 2u) {
                    local_empty_w += static_cast<uint64_t>(w);
                    if (local_empty_eid == kEmptyRowId) local_empty_eid = eid;
                    continue;
                }
            }
            const uint32_t i0 = Cms1IndexFromHash(h64, cms_mask);
            const uint32_t est = atomicAdd(&d_cms[i0], w) + w;
            if (est >= hh_thresh) {
                A7LocalDictTrackHh(&s_hh_ctx, h64, eid, w);
            }
        }
        __syncthreads();
        pos = seg_limit;
    }

    if (local_null_w != 0ULL) {
        AtomicAddU64(&d_special[0], local_null_w);
        if (local_null_eid != kEmptyRowId) {
            AtomicCasU64(&d_special[2], kEmptyEntryU64, static_cast<uint64_t>(local_null_eid));
        }
    }
    if (local_empty_w != 0ULL) {
        AtomicAddU64(&d_special[1], local_empty_w);
        if (local_empty_eid != kEmptyRowId) {
            AtomicCasU64(&d_special[3], kEmptyEntryU64, static_cast<uint64_t>(local_empty_eid));
        }
    }
}

__global__ void A7LocalDictFilterCandidatesKernel(
    tqex_gpu_store_internal::VNativeColView vn, const uint32_t *d_local_weights,
    const uint64_t *d_dict_h64, const uint32_t *d_ld_prefix, uint32_t num_segs,
    uint32_t total_entries, uint32_t t_lb, const uint32_t *d_cms, uint32_t cms_mask,
    uint32_t max_out, uint32_t *d_cand_eids, uint32_t *d_cand_weights, uint32_t *d_cand_cnt) {
    __shared__ uint32_t s_tile_cnt;
    __shared__ uint32_t s_tile_base;
    uint64_t entry_begin = 0ULL;
    uint64_t entry_end = 0ULL;
    ComputeBlockRowChunk(static_cast<uint64_t>(total_entries), entry_begin, entry_end);
    const uint32_t tid = threadIdx.x;

    uint32_t cur_s = 0xFFFFFFFFu;
    uint32_t cur_base = 0u;
    uint32_t cur_end = 0u;
    uint32_t cur_num_entries = 0u;
    uint32_t cur_empty_code = 0xFFFFFFFFu;
    uint32_t cur_bytes_len = 0u;
    uint64_t cur_weights_off = 0ULL;
    const uint32_t *cur_idx_buf = nullptr;
    const uint8_t *cur_seg_bytes = nullptr;

    for (uint64_t base = entry_begin; base < entry_end; base += kBlockThreads) {
        if (tid == 0u) s_tile_cnt = 0u;
        __syncthreads();
        const uint64_t e64 = base + tid;
        bool keep = false;
        uint32_t eid_keep = 0u;
        uint32_t w_keep = 0u;
        uint32_t local_off = 0u;
        if (e64 < entry_end) {
            const uint32_t eid = static_cast<uint32_t>(e64);
            if (cur_s == 0xFFFFFFFFu || eid < cur_base || eid >= cur_end) {
                uint32_t s = 0u;
                if (cur_s != 0xFFFFFFFFu && cur_s + 1u < num_segs && eid >= cur_end &&
                    eid < d_ld_prefix[cur_s + 2u]) {
                    s = cur_s + 1u;
                } else {
                    s = VNativeLocalDictFindSegDev(d_ld_prefix, num_segs, eid);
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
            if (code > 0u && code < cur_num_entries) {
                const uint32_t w = StreamLoadU32(&d_local_weights[cur_weights_off + code]);
                if (w > 0u) {
                    const uint64_t h64 = StreamLoadU64(&d_dict_h64[eid]);
                    bool skip_special = false;
                    if (code == cur_empty_code || h64 == 0xBF58476D1CE4E5B9ULL) {
                        const auto sp = tqex_tl::VarcharNativeReadLocalDictEntry(
                            code, cur_num_entries, cur_empty_code, cur_bytes_len, cur_idx_buf,
                            cur_seg_bytes);
                        if (sp.is_null != 0u || sp.len == 0u) skip_special = true;
                    }
                    if (!skip_special) {
                        const uint32_t i0 = Cms1IndexFromHash(h64, cms_mask);
                        if (ReadOnlyLoadU32(&d_cms[i0]) >= t_lb) {
                            keep = true;
                            eid_keep = eid;
                            w_keep = w;
                            local_off = atomicAdd(&s_tile_cnt, 1u);
                        }
                    }
                }
            }
        }
        __syncthreads();
        if (tid == 0u && s_tile_cnt != 0u) {
            s_tile_base = atomicAdd(d_cand_cnt, s_tile_cnt);
        }
        __syncthreads();
        if (keep) {
            const uint32_t pos = s_tile_base + local_off;
            if (pos < max_out) {
                d_cand_eids[pos] = eid_keep;
                d_cand_weights[pos] = w_keep;
            }
        }
    }
}

__global__ void A7LocalDictAggCandsKernel(
    tqex_gpu_store_internal::VNativeColView vn, const uint64_t *d_dict_h64,
    const uint32_t *d_ld_prefix, uint32_t num_segs, const uint32_t *d_cand_eids,
    const uint32_t *d_cand_weights, uint64_t cand_cnt, uint64_t *d_entries, uint64_t *d_slot_cnt,
    uint64_t cap_mask, uint64_t max_probe, uint32_t *d_need_grow) {
    __shared__ uint32_t s_comb_slot[kFusedCountCombSlots];
    __shared__ uint64_t s_comb_cnt[kFusedCountCombSlots];
    FusedCountCombInit(s_comb_slot, s_comb_cnt);

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(cand_cnt, row_begin, row_end);
    bool aborted = false;

    for (uint64_t i = row_begin + threadIdx.x; i < row_end; i += kBlockThreads) {
        if (*reinterpret_cast<const volatile uint32_t *>(d_need_grow) != 0u) {
            aborted = true;
            break;
        }
        const uint32_t eid = d_cand_eids[i];
        const uint64_t w = static_cast<uint64_t>(d_cand_weights[i]);
        const uint64_t h64 = ReadOnlyLoadU64(&d_dict_h64[eid]);
        const uint32_t tag = static_cast<uint32_t>(h64 >> 32u);
        const uint64_t desired = (static_cast<uint64_t>(tag) << 32u) | static_cast<uint64_t>(eid);
        uint32_t matched = kEmptyRowId;
        for (uint64_t step = 0ULL; step < max_probe; ++step) {
            const uint64_t sl = (h64 + step) & cap_mask;
            uint64_t cur = AtomicLoadU64(&d_entries[sl]);
            if (cur == kEmptyEntryU64) {
                const uint64_t prev = AtomicCasU64(&d_entries[sl], kEmptyEntryU64, desired);
                if (prev == kEmptyEntryU64) {
                    matched = static_cast<uint32_t>(sl);
                    break;
                }
                cur = prev;
            }
            const uint32_t ctag = static_cast<uint32_t>(cur >> 32u);
            const uint32_t ceid = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
            if (ctag == tag && VNativeLocalDictEntriesEqualDev(vn, d_ld_prefix, num_segs, ceid, eid)) {
                matched = static_cast<uint32_t>(sl);
                break;
            }
        }
        if (matched == kEmptyRowId) {
            atomicOr(d_need_grow, 1u);
            aborted = true;
            break;
        }
        FusedCountCombAdd(s_comb_slot, s_comb_cnt, d_slot_cnt, matched, w);
    }
    if (!aborted) {
        FusedCountCombFlush(s_comb_slot, s_comb_cnt, d_slot_cnt, d_need_grow);
    } else {
        __syncthreads();
    }
}

__global__ void A7CollectGeThreshGidsKernel(const uint64_t *d_counts, uint64_t num_groups,
                                            uint64_t thresh, uint32_t max_out, uint32_t *d_gids,
                                            uint32_t *d_cursor) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t g = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; g < num_groups;
         g += stride) {
        if (d_counts[g] >= thresh) {
            const uint32_t pos = atomicAdd(d_cursor, 1u);
            if (pos < max_out) d_gids[pos] = static_cast<uint32_t>(g);
        }
    }
}

__global__ void A7GatherWinEidsAndCntsKernel(const uint32_t *d_grp_eids, const uint64_t *d_grp_cnts,
                                             const uint32_t *d_sel_gids, uint64_t out_groups,
                                             uint32_t *d_win_eids, uint64_t *d_win_cnts) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t j = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; j < out_groups;
         j += stride) {
        const uint32_t g = d_sel_gids[j];
        d_win_eids[j] = d_grp_eids[g];
        d_win_cnts[j] = d_grp_cnts[g];
    }
}

// Finds one exact real input row ID inside the winning LocalDict segment for each winning group.
// Launches 1 block per winning group (<= 2048); stops as soon as the first matching row is found.
__global__ void A7LocalDictFindRepRowsKernel(
    tqex_gpu_store_internal::VNativeColView vn, const uint32_t *d_ld_prefix, uint32_t num_segs,
    const uint32_t *d_win_eids, uint32_t out_groups, uint32_t *d_sel_reps, uint32_t *d_miss_flag) {
    __shared__ uint32_t s_found;
    const uint32_t j = blockIdx.x;
    if (j >= out_groups) return;
    const uint32_t tid = threadIdx.x;
    if (tid == 0u) s_found = kEmptyRowId;
    __syncthreads();

    const uint32_t eid = d_win_eids[j];
    const uint32_t s = VNativeLocalDictFindSegDev(d_ld_prefix, num_segs, eid);
    const uint32_t target_code = eid - d_ld_prefix[s];
    const auto &seg = vn.d_segs[s];
    const uint8_t *packed = vn.d_packed ? (vn.d_packed + seg.packed_off) : nullptr;
    const uint64_t *vwords =
        (seg.valid_kind == tqex_gpu_store::TQEX_VALID_BITMASK && vn.d_valid_bits != nullptr)
            ? (vn.d_valid_bits + (seg.valid_off >> 3u))
            : nullptr;

    for (uint32_t r = tid; r < seg.row_count; r += kBlockThreads) {
        if (*reinterpret_cast<const volatile uint32_t *>(&s_found) != kEmptyRowId) break;
        const bool is_valid = tqex_tl::ValidityBitIsValid(seg.valid_kind, vwords, r);
        uint32_t c = is_valid ? tqex_tl::UnpackBitpackedU32(packed, r, seg.bit_width) : 0u;
        if (c >= seg.num_entries) c = 0u;
        if (c == target_code) {
            atomicCAS(&s_found, kEmptyRowId, static_cast<uint32_t>(seg.row_start + r));
            break;
        }
    }
    __syncthreads();
    if (tid == 0u) {
        d_sel_reps[j] = s_found;
        if (s_found == kEmptyRowId) atomicOr(d_miss_flag, 1u);
    }
}

// Builds a 512-slot read-only hash probe table for P <= 256 distinct heavy-hitter candidate groups
// used to obtain an exact lower bound T_d on COUNT(DISTINCT val) before CMS pruning.
template <int kHashMode>
__global__ void A7BuildProbeTableKernel(GaggKeySet keys, const uint32_t *d_probe_reps,
                                        uint32_t num_probes, uint64_t *d_ptab_hash,
                                        uint32_t *d_ptab_rep, uint32_t *d_ptab_gid,
                                        uint64_t *d_ptab_k0, uint64_t *d_ptab_k1) {
    const uint32_t tid = threadIdx.x;
    for (uint32_t i = tid; i < kA7ProbeTableCap; i += kBlockThreads) {
        d_ptab_hash[i] = 0ULL;
        d_ptab_rep[i] = kEmptyRowId;
        d_ptab_gid[i] = kInvalidGroupId;
        if (d_ptab_k0 != nullptr) d_ptab_k0[i] = 0ULL;
        if (d_ptab_k1 != nullptr) d_ptab_k1[i] = 0ULL;
    }
    __syncthreads();
    if (tid < num_probes) {
        const uint32_t r = d_probe_reps[tid];
        uint64_t h64 = 0ULL;
        uint64_t k0 = 0ULL;
        uint64_t k1 = 0ULL;
        if constexpr (kHashMode == 1) {
            k0 = LoadInlineFixed64Key(keys, r, false);
            h64 = SplitMix64(k0);
        } else if constexpr (kHashMode == 2) {
            k0 = LoadInlineFixed64Key(keys, r, true);
            h64 = SplitMix64(k0);
        } else if constexpr (kHashMode == 3) {
            k0 = EncodeTotalOrderKey64Fixed(keys.cols[0], r);
            k1 = EncodeTotalOrderKey64Fixed(keys.cols[1], r);
            h64 = CombineHash64(0x243F6A8885A308D3ULL, SplitMix64(k0));
            h64 = CombineHash64(h64, SplitMix64(k1));
        } else {
            h64 = HashKeyTuple(keys, r);
        }
        if (h64 == 0ULL) h64 = 1ULL;
        uint32_t sl = static_cast<uint32_t>(h64) & kA7ProbeTableMask;
#pragma unroll 1
        for (uint32_t step = 0u; step < kA7ProbeTableCap; ++step) {
            const uint64_t prev = AtomicCasU64(&d_ptab_hash[sl], 0ULL, h64);
            if (prev == 0ULL) {
                d_ptab_rep[sl] = r;
                d_ptab_gid[sl] = tid;
                if constexpr (kHashMode == 1 || kHashMode == 2) d_ptab_k0[sl] = k0;
                if constexpr (kHashMode == 3) {
                    d_ptab_k0[sl] = k0;
                    d_ptab_k1[sl] = k1;
                }
                break;
            }
            sl = (sl + 1u) & kA7ProbeTableMask;
        }
    }
}

// Filters active rows matching any of P <= 256 heavy-hitter probe groups (512-slot SMEM table),
// capping collected rows per group at `cap_per_group` so memory/time stay strictly bounded while
// preserving a 100% exact lower bound: COUNT(DISTINCT on subset) <= COUNT(DISTINCT on full group).
template <int kHashMode>
__global__ void A7FilterProbeGroupsKernel(
    GaggKeySet keys, const uint64_t *global_filter, const uint32_t *d_active_rows_or_null,
    uint64_t num_rows, GaggDeviceCol ord_col, uint8_t filter_ord_null,
    const uint64_t *d_ptab_hash, const uint32_t *d_ptab_rep, const uint32_t *d_ptab_gid,
    const uint64_t *d_ptab_k0, const uint64_t *d_ptab_k1, uint32_t cap_per_group,
    uint32_t *d_probe_gcnt, uint32_t *d_probe_rows, uint32_t *d_probe_gids, uint32_t *d_probe_cnt) {
    __shared__ uint64_t s_hash[kA7ProbeTableCap];
    __shared__ uint32_t s_rep[kA7ProbeTableCap];
    __shared__ uint32_t s_gid[kA7ProbeTableCap];
    __shared__ uint64_t s_k0[(kHashMode == 1 || kHashMode == 2 || kHashMode == 3) ? kA7ProbeTableCap
                                                                                  : 1u];
    __shared__ uint64_t s_k1[(kHashMode == 3) ? kA7ProbeTableCap : 1u];
    __shared__ uint32_t s_tile_cnt;
    __shared__ uint32_t s_tile_base;

    const uint32_t tid = threadIdx.x;
    for (uint32_t i = tid; i < kA7ProbeTableCap; i += kBlockThreads) {
        s_hash[i] = d_ptab_hash[i];
        s_rep[i] = d_ptab_rep[i];
        s_gid[i] = d_ptab_gid[i];
        if constexpr (kHashMode == 1 || kHashMode == 2 || kHashMode == 3) {
            s_k0[i] = d_ptab_k0[i];
        }
        if constexpr (kHashMode == 3) {
            s_k1[i] = d_ptab_k1[i];
        }
    }
    __syncthreads();

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);
    std::conditional_t<kHashMode == 0, VNativeSegCursor, uint8_t> seg_cur{};
    (void)seg_cur;

    for (uint64_t base = row_begin; base < row_end; base += kBlockThreads) {
        if (tid == 0u) s_tile_cnt = 0u;
        __syncthreads();
        const uint64_t idx = base + tid;
        bool keep = false;
        uint32_t r_keep = 0u;
        uint32_t gid_keep = kInvalidGroupId;
        uint32_t local_off = 0u;
        if (idx < row_end) {
            const uint32_t r =
                d_active_rows_or_null ? d_active_rows_or_null[idx] : static_cast<uint32_t>(idx);
            if (global_filter == nullptr || RowIsValid(global_filter, r)) {
                uint64_t h64 = 0ULL;
                uint64_t k0 = 0ULL;
                uint64_t k1 = 0ULL;
                if constexpr (kHashMode == 1) {
                    k0 = LoadInlineFixed64Key(keys, r, false);
                    h64 = SplitMix64(k0);
                } else if constexpr (kHashMode == 2) {
                    k0 = LoadInlineFixed64Key(keys, r, true);
                    h64 = SplitMix64(k0);
                } else if constexpr (kHashMode == 3) {
                    k0 = EncodeTotalOrderKey64Fixed(keys.cols[0], r);
                    k1 = EncodeTotalOrderKey64Fixed(keys.cols[1], r);
                    h64 = CombineHash64(0x243F6A8885A308D3ULL, SplitMix64(k0));
                    h64 = CombineHash64(h64, SplitMix64(k1));
                } else {
                    h64 = FastHashKeyWithCursor(keys, r, seg_cur);
                }
                if (h64 == 0ULL) h64 = 1ULL;
                uint32_t sl = static_cast<uint32_t>(h64) & kA7ProbeTableMask;
#pragma unroll 1
                for (uint32_t step = 0u; step < kA7ProbeTableCap; ++step) {
                    const uint64_t sh = s_hash[sl];
                    if (sh == 0ULL) break;
                    if (sh == h64) {
                        bool eq = false;
                        if constexpr (kHashMode == 1 || kHashMode == 2) {
                            eq = (s_k0[sl] == k0);
                        } else if constexpr (kHashMode == 3) {
                            eq = (s_k0[sl] == k0 && s_k1[sl] == k1);
                        } else {
                            eq = KeyTuplesEqual(keys, s_rep[sl], r);
                        }
                        if (eq) {
                            gid_keep = s_gid[sl];
                            break;
                        }
                    }
                    sl = (sl + 1u) & kA7ProbeTableMask;
                }
                if (gid_keep != kInvalidGroupId &&
                    *reinterpret_cast<const volatile uint32_t *>(&d_probe_gcnt[gid_keep]) <
                        cap_per_group &&
                    (filter_ord_null == 0u || ColRowValid(ord_col, r))) {
                    if (atomicAdd(&d_probe_gcnt[gid_keep], 1u) < cap_per_group) {
                        keep = true;
                        r_keep = r;
                        local_off = atomicAdd(&s_tile_cnt, 1u);
                    }
                }
            }
        }
        __syncthreads();
        if (tid == 0u && s_tile_cnt != 0u) {
            s_tile_base = atomicAdd(d_probe_cnt, s_tile_cnt);
        }
        __syncthreads();
        if (keep) {
            const uint32_t pos = s_tile_base + local_off;
            d_probe_rows[pos] = r_keep;
            d_probe_gids[pos] = gid_keep;
        }
    }
}

// Streaming non-L2-polluting key encoder for 4B/8B non-null integer columns (keeps L2-hot
// Bloom/CMS arrays resident in L2 while scanning large input columns).
__device__ __forceinline__ uint64_t FastStreamEncodeKey64(const GaggDeviceCol &col, uint32_t r) {
    if (col.fixed_width == 0u || col.fixed_width == 8u) {
        if (col.dtype == TQEX_TCR_I64) {
            return StreamLoadU64(static_cast<const uint64_t *>(col.data) + r) ^
                   0x8000000000000000ULL;
        }
        if (col.dtype == TQEX_TCR_U64) {
            return StreamLoadU64(static_cast<const uint64_t *>(col.data) + r);
        }
    }
    if (col.fixed_width == 0u || col.fixed_width == 4u) {
        if (col.dtype == TQEX_TCR_I32) {
            return static_cast<uint64_t>(
                StreamLoadU32(static_cast<const uint32_t *>(col.data) + r) ^ 0x80000000u);
        }
        if (col.dtype == TQEX_TCR_U32) {
            return static_cast<uint64_t>(
                StreamLoadU32(static_cast<const uint32_t *>(col.data) + r));
        }
    }
    return EncodeTotalOrderKey64Fixed(col, r);
}

// Pass 2 of exact single-array CMS Heavy-Hitter Pruner: retains ALL active rows (including NULL
// ord_col rows so sibling aggregates stay 100% exact!) whose key has d_cms[i0] >= t_lb.
// Processes 1024-row blocks (4 rows/thread) with register-hoisted key decoders, uniform bitmask
// zero-word skipping, and __syncthreads_or zero-hit fast-skip (4x-12x fewer block barriers).
template <int kHashMode>
__launch_bounds__(256, 4)
__global__ void A7CmsFilterCandidatesKernel(const GaggKeySet *__restrict__ d_keys,
                                            const uint64_t *__restrict__ global_filter,
                                            const uint32_t *__restrict__ d_active_rows_or_null,
                                            uint64_t num_rows, uint32_t t_lb,
                                            const uint32_t *__restrict__ d_cms, uint32_t cms_mask,
                                            uint32_t max_out, uint32_t *__restrict__ d_cand_rows,
                                            uint32_t *__restrict__ d_cand_cnt) {
    __shared__ uint32_t s_tile_base;
#if defined(TQEX_GPU_BACKEND_ROCM) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
    using CmsBlockScanT = rocprim::block_scan<uint32_t, kBlockThreads>;
    __shared__ typename CmsBlockScanT::storage_type s_scan_tmp;
#else
    using CmsBlockScanT = cub::BlockScan<uint32_t, kBlockThreads>;
    __shared__ typename CmsBlockScanT::TempStorage s_scan_tmp;
#endif
    __shared__ std::conditional_t<kHashMode == 0, VNativeSegSmemPod, uint32_t> s_vn1;
    __shared__ const GaggFlexVarcharRef *s_vn1_fref;
    __shared__ std::conditional_t<kHashMode != 0, GaggDeviceCol, uint32_t> s_kcol0;
    __shared__ std::conditional_t<(kHashMode == 2 || kHashMode == 3), GaggDeviceCol, uint32_t>
        s_kcol1;
    const uint32_t tid = threadIdx.x;
    if (tid == 0u) {
        if constexpr (kHashMode == 0) {
            InitSharedVNativeSegPod(d_keys, s_vn1_fref, s_vn1);
        } else {
            s_vn1_fref = nullptr;
            s_kcol0 = d_keys->cols[0];
            if constexpr (kHashMode == 2 || kHashMode == 3) {
                s_kcol1 = d_keys->cols[1];
            }
        }
    }
    __syncthreads();
    (void)s_vn1;
    (void)s_vn1_fref;
    (void)s_kcol0;
    (void)s_kcol1;

    CmsFastFixedCol fc0{nullptr, 0u};
    CmsFastFixedCol fc1{nullptr, 0u};
    if constexpr (kHashMode != 0) {
        fc0 = MakeCmsFastFixedCol(s_kcol0);
        if constexpr (kHashMode == 2 || kHashMode == 3) {
            fc1 = MakeCmsFastFixedCol(s_kcol1);
        }
    }
    (void)fc0;
    (void)fc1;

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);
    if (row_begin >= row_end) return;

    const bool fast_filter_skip = (global_filter != nullptr && d_active_rows_or_null == nullptr);
    constexpr uint64_t kTileRows = static_cast<uint64_t>(kBlockThreads) * 4ULL;
    for (uint64_t base = row_begin; base < row_end; base += kTileRows) {
        if (fast_filter_skip) {
            const uint64_t b1 = (base + kTileRows < row_end) ? (base + kTileRows) : row_end;
            const uint64_t w0 = base >> 6u;
            const uint64_t w1 = (b1 + 63ULL) >> 6u;
            uint64_t any_w = 0ULL;
            for (uint64_t w = w0; w < w1; ++w) {
                any_w |= ReadOnlyLoadU64(&global_filter[w]);
            }
            if (any_w == 0ULL) continue;
        }
        uint32_t kr0 = 0u;
        uint32_t kr1 = 0u;
        uint32_t kr2 = 0u;
        uint32_t kr3 = 0u;
        uint32_t keep_n = 0u;
        for (uint32_t sub = 0u; sub < 4u; ++sub) {
            const uint64_t sub_base = base + static_cast<uint64_t>(sub) * kBlockThreads;
            if (sub_base >= row_end) break;
            if (fast_filter_skip) {
                const uint64_t sb1 =
                    (sub_base + kBlockThreads < row_end) ? (sub_base + kBlockThreads) : row_end;
                const uint64_t sw0 = sub_base >> 6u;
                const uint64_t sw1 = (sb1 + 63ULL) >> 6u;
                uint64_t sub_any = 0ULL;
                for (uint64_t w = sw0; w < sw1; ++w) {
                    sub_any |= ReadOnlyLoadU64(&global_filter[w]);
                }
                if (sub_any == 0ULL) continue;
            }
            if constexpr (kHashMode == 0) {
                MaybeReloadSharedVNativeSegPod(s_vn1_fref, d_active_rows_or_null, sub_base, tid,
                                               s_vn1);
            }
            const uint64_t idx = sub_base + tid;
            if (idx < row_end) {
                const uint32_t r =
                    d_active_rows_or_null ? d_active_rows_or_null[idx] : static_cast<uint32_t>(idx);
                if (global_filter == nullptr || RowIsValid(global_filter, r)) {
                    uint64_t h64 = 0ULL;
                    if constexpr (kHashMode == 1) {
                        h64 = SplitMix64(CmsLoadFastKey64(fc0, s_kcol0, r));
                    } else if constexpr (kHashMode == 2) {
                        const uint64_t hi = static_cast<uint64_t>(
                            static_cast<uint32_t>(CmsLoadFastKey64(fc0, s_kcol0, r)));
                        const uint64_t lo = static_cast<uint64_t>(
                            static_cast<uint32_t>(CmsLoadFastKey64(fc1, s_kcol1, r)));
                        h64 = SplitMix64((hi << 32u) | lo);
                    } else if constexpr (kHashMode == 3) {
                        uint64_t h = 0x243F6A8885A308D3ULL;
                        h = CombineHash64(h, SplitMix64(CmsLoadFastKey64(fc0, s_kcol0, r)));
                        h = CombineHash64(h, SplitMix64(CmsLoadFastKey64(fc1, s_kcol1, r)));
                        h64 = (h == 0ULL) ? 1ULL : h;
                    } else {
                        h64 = HashRowWithSharedVNativeSegPod(d_keys, s_vn1_fref, s_vn1, r);
                    }
                    const uint32_t i0 = Cms1IndexFromHash(h64, cms_mask);
                    if (ReadOnlyLoadU32(&d_cms[i0]) >= t_lb) {
                        if (keep_n == 0u) kr0 = r;
                        else if (keep_n == 1u) kr1 = r;
                        else if (keep_n == 2u) kr2 = r;
                        else kr3 = r;
                        ++keep_n;
                    }
                }
            }
        }
        if (!__syncthreads_or(keep_n != 0u)) continue;
        uint32_t local_off = 0u;
        uint32_t block_total = 0u;
#if defined(TQEX_GPU_BACKEND_ROCM) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
        CmsBlockScanT().exclusive_scan(keep_n, local_off, 0u, block_total, s_scan_tmp);
#else
        CmsBlockScanT(s_scan_tmp).ExclusiveSum(keep_n, local_off, block_total);
#endif
        if (tid == 0u) {
            s_tile_base = (block_total != 0u) ? atomicAdd(d_cand_cnt, block_total) : 0u;
        }
        __syncthreads();
        const uint32_t out_off = s_tile_base + local_off;
        if (keep_n > 0u && out_off < max_out) d_cand_rows[out_off] = kr0;
        if (keep_n > 1u && out_off + 1u < max_out) d_cand_rows[out_off + 1u] = kr1;
        if (keep_n > 2u && out_off + 2u < max_out) d_cand_rows[out_off + 2u] = kr2;
        if (keep_n > 3u && out_off + 3u < max_out) d_cand_rows[out_off + 3u] = kr3;
    }
}

__device__ __forceinline__ void BloomStreamStoreU32(uint32_t *ptr, uint32_t val) {
#if defined(TQEX_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
    __stcs(ptr, val);
#else
    *ptr = val;
#endif
}

// Register-hoisted fixed-key column reader for Bloom loops (avoids per-row SMEM descriptor
// reloads across global atomicOr instructions while keeping full generic fallback).
struct BloomFastFixedCol {
    const void *data;
    uint8_t fast_kind; // 1=I64(8B), 2=U64(8B), 3=I32(4B), 4=U32(4B), 5=I64(4B), 6=U64(4B), 7=I64(2B), 8=I64(1B), 0=generic
};

__device__ __forceinline__ BloomFastFixedCol MakeBloomFastFixedCol(const GaggDeviceCol &col) {
    BloomFastFixedCol fc{col.data, 0u};
    if (col.has_nulls != 0u || col.data == nullptr) return fc;
    if (col.fixed_width == 0u || col.fixed_width == 8u) {
        if (col.dtype == TQEX_TCR_I64) fc.fast_kind = 1u;
        else if (col.dtype == TQEX_TCR_U64) fc.fast_kind = 2u;
    }
    if (fc.fast_kind == 0u && (col.fixed_width == 0u || col.fixed_width == 4u)) {
        if (col.dtype == TQEX_TCR_I32) fc.fast_kind = 3u;
        else if (col.dtype == TQEX_TCR_U32) fc.fast_kind = 4u;
        else if (col.dtype == TQEX_TCR_I64 && col.fixed_width == 4u) fc.fast_kind = 5u;
        else if (col.dtype == TQEX_TCR_U64 && col.fixed_width == 4u) fc.fast_kind = 6u;
    }
    if (fc.fast_kind == 0u && col.dtype == TQEX_TCR_I64) {
        if (col.fixed_width == 2u) fc.fast_kind = 7u;
        else if (col.fixed_width == 1u) fc.fast_kind = 8u;
    }
    return fc;
}

__device__ __forceinline__ uint64_t BloomLoadFastKey64(const BloomFastFixedCol &fc,
                                                       const GaggDeviceCol &col, uint32_t r) {
    if (fc.fast_kind == 1u) {
        return StreamLoadU64(static_cast<const uint64_t *>(fc.data) + r) ^ 0x8000000000000000ULL;
    }
    if (fc.fast_kind == 2u) {
        return StreamLoadU64(static_cast<const uint64_t *>(fc.data) + r);
    }
    if (fc.fast_kind == 3u) {
        return static_cast<uint64_t>(StreamLoadU32(static_cast<const uint32_t *>(fc.data) + r) ^
                                     0x80000000u);
    }
    if (fc.fast_kind == 4u) {
        return static_cast<uint64_t>(StreamLoadU32(static_cast<const uint32_t *>(fc.data) + r));
    }
    if (fc.fast_kind == 5u) {
        const uint32_t raw = StreamLoadU32(static_cast<const uint32_t *>(fc.data) + r);
        return static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(raw))) ^
               0x8000000000000000ULL;
    }
    if (fc.fast_kind == 6u) {
        return static_cast<uint64_t>(StreamLoadU32(static_cast<const uint32_t *>(fc.data) + r));
    }
    if (fc.fast_kind == 7u) {
        const uint16_t raw = static_cast<const uint16_t *>(fc.data)[r];
        return static_cast<uint64_t>(static_cast<int64_t>(static_cast<int16_t>(raw))) ^
               0x8000000000000000ULL;
    }
    if (fc.fast_kind == 8u) {
        const uint8_t raw = static_cast<const uint8_t *>(fc.data)[r];
        return static_cast<uint64_t>(static_cast<int64_t>(static_cast<int8_t>(raw))) ^
               0x8000000000000000ULL;
    }
    return EncodeTotalOrderKey64Fixed(col, r);
}

// Branchless single-word 64-bit blocked Bloom bit-mask generators (zero bit overlap with up to
// 22-bit word index for 32 MiB L1 / 16 MiB L2 = 48 MiB L2-resident footprint):
// - L1 Stage 1: k=3 bits in ONE 64-bit word (optimal near-minimum FP rate at ~2.7 bits/key).
// - L2 (and Stage 2 cascade): 4 partitioned 16-bit sectors in ONE 64-bit word (4 guaranteed
//   distinct bits across [0..63], 0 false negatives for every key appearing >= 2x).
__device__ __forceinline__ void BloomWordAndMaskL1(uint64_t h64, uint32_t word_mask,
                                                   uint32_t &word_idx_out, uint64_t &mask_out) {
    word_idx_out = static_cast<uint32_t>(h64) & word_mask;
    const uint32_t b0 = static_cast<uint32_t>(h64 >> 22u) & 63u;
    const uint32_t b1 = static_cast<uint32_t>(h64 >> 28u) & 63u;
    const uint32_t b2 = static_cast<uint32_t>(h64 >> 34u) & 63u;
    mask_out = (1ULL << b0) | (1ULL << b1) | (1ULL << b2);
}

__device__ __forceinline__ void BloomWordAndMaskL2Part4(uint64_t h64, uint32_t word_mask,
                                                        uint32_t &word_idx_out,
                                                        uint64_t &mask_out) {
    word_idx_out = static_cast<uint32_t>(h64) & word_mask;
    const uint32_t b0 = static_cast<uint32_t>(h64 >> 22u) & 15u;
    const uint32_t b1 = 16u + (static_cast<uint32_t>(h64 >> 26u) & 15u);
    const uint32_t b2 = 32u + (static_cast<uint32_t>(h64 >> 30u) & 15u);
    const uint32_t b3 = 48u + (static_cast<uint32_t>(h64 >> 34u) & 15u);
    mask_out = (1ULL << b0) | (1ULL << b1) | (1ULL << b2) | (1ULL << b3);
}

__device__ __forceinline__ uint64_t BloomLevel2Hash(uint64_t h64) {
    return SplitMix64(h64 ^ 0xD6E8FEB86659FD93ULL);
}

template <int kHashMode, bool kStage2>
__device__ __forceinline__ uint64_t BloomHashFixedRow(const BloomFastFixedCol &fc0,
                                                      const GaggDeviceCol &col0,
                                                      const BloomFastFixedCol &fc1,
                                                      const GaggDeviceCol &col1, uint32_t r) {
    uint64_t h64 = 0ULL;
    if constexpr (kHashMode == 1) {
        h64 = SplitMix64(BloomLoadFastKey64(fc0, col0, r));
    } else if constexpr (kHashMode == 2) {
        const uint64_t hi =
            static_cast<uint64_t>(static_cast<uint32_t>(BloomLoadFastKey64(fc0, col0, r)));
        const uint64_t lo =
            static_cast<uint64_t>(static_cast<uint32_t>(BloomLoadFastKey64(fc1, col1, r)));
        h64 = SplitMix64((hi << 32u) | lo);
    } else {
        const uint64_t k0 = BloomLoadFastKey64(fc0, col0, r);
        const uint64_t k1 = BloomLoadFastKey64(fc1, col1, r);
        h64 = SplitMix64(k0 ^ (k1 * 0x9E3779B97F4A7C15ULL));
    }
    if constexpr (kStage2) {
        h64 = SplitMix64(h64 ^ kBloomStage2Seed);
    }
    return h64;
}

// Single-word 64-bit AtomicOrU64 guarantees ZERO false negatives for every key appearing >= 2x!
// Uses streaming column loads (__ldcs), register-hoisted key pointers, and 2x-unrolled atomic
// MLP for fixed keys while keeping the 32+16 MiB (48 MiB) Bloom buffers comfortably L2-resident.
// kHashMode: 0 = generic cursor hash, 1 = single fixed64, 2 = packed pair32, 3 = 2-key fixed128.
template <int kHashMode, bool kStage2 = false>
__launch_bounds__(256)
__global__ void A7BloomBuild2LevelKernel(const GaggKeySet *__restrict__ d_keys,
                                         const uint64_t *__restrict__ global_filter,
                                         const uint32_t *__restrict__ d_active_rows_or_null,
                                         uint64_t num_rows, uint32_t l1_word_mask,
                                         uint32_t l2_word_mask, uint8_t skip_l2_precheck,
                                         uint64_t *__restrict__ d_bloom1,
                                         uint64_t *__restrict__ d_bloom2) {
    __shared__ std::conditional_t<kHashMode == 0, VNativeSegSmemPod, uint32_t> s_vn1;
    __shared__ const GaggFlexVarcharRef *s_vn1_fref;
    __shared__ std::conditional_t<kHashMode != 0, GaggDeviceCol, uint32_t> s_kcol0;
    __shared__ std::conditional_t<(kHashMode == 2 || kHashMode == 3), GaggDeviceCol, uint32_t>
        s_kcol1;
    const uint32_t tid = threadIdx.x;
    if (tid == 0u) {
        if constexpr (kHashMode == 0) {
            InitSharedVNativeSegPod(d_keys, s_vn1_fref, s_vn1);
        } else {
            s_vn1_fref = nullptr;
            s_kcol0 = d_keys->cols[0];
            if constexpr (kHashMode == 2 || kHashMode == 3) {
                s_kcol1 = d_keys->cols[1];
            }
        }
    }
    __syncthreads();
    (void)s_vn1;
    (void)s_vn1_fref;
    (void)s_kcol0;
    (void)s_kcol1;

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);

    if constexpr (kHashMode != 0) {
        const BloomFastFixedCol fc0 = MakeBloomFastFixedCol(s_kcol0);
        BloomFastFixedCol fc1{nullptr, 0u};
        const GaggDeviceCol *col1_ptr = &s_kcol0;
        if constexpr (kHashMode == 2 || kHashMode == 3) {
            fc1 = MakeBloomFastFixedCol(s_kcol1);
            col1_ptr = &s_kcol1;
        }
        const GaggDeviceCol &col1_ref = *col1_ptr;
        if (skip_l2_precheck != 0u && global_filter == nullptr &&
            d_active_rows_or_null == nullptr) {
            constexpr uint64_t kStep4 = static_cast<uint64_t>(kBlockThreads) * 4ULL;
            for (uint64_t base = row_begin; base < row_end; base += kStep4) {
                uint64_t h[4];
                uint32_t w1[4];
                uint64_t m1[4];
                bool v[4];
#pragma unroll
                for (uint32_t u = 0u; u < 4u; ++u) {
                    const uint64_t i = base + static_cast<uint64_t>(u) * kBlockThreads + tid;
                    v[u] = (i < row_end);
                    h[u] = 0ULL;
                    w1[u] = 0u;
                    m1[u] = 0ULL;
                    if (v[u]) {
                        h[u] = BloomHashFixedRow<kHashMode, kStage2>(
                            fc0, s_kcol0, fc1, col1_ref, static_cast<uint32_t>(i));
                        if constexpr (kStage2) {
                            BloomWordAndMaskL2Part4(h[u], l1_word_mask, w1[u], m1[u]);
                        } else {
                            BloomWordAndMaskL1(h[u], l1_word_mask, w1[u], m1[u]);
                        }
                    }
                }
                uint64_t oldv[4] = {0ULL, 0ULL, 0ULL, 0ULL};
#pragma unroll
                for (uint32_t u = 0u; u < 4u; ++u) {
                    if (v[u]) oldv[u] = AtomicOrU64(&d_bloom1[w1[u]], m1[u]);
                }
#pragma unroll
                for (uint32_t u = 0u; u < 4u; ++u) {
                    if (v[u] && (oldv[u] & m1[u]) == m1[u]) {
                        uint32_t w2 = 0u;
                        uint64_t m2 = 0ULL;
                        BloomWordAndMaskL2Part4(BloomLevel2Hash(h[u]), l2_word_mask, w2, m2);
                        (void)AtomicOrU64(&d_bloom2[w2], m2);
                    }
                }
            }
            return;
        }
        constexpr uint64_t kStep2 = static_cast<uint64_t>(kBlockThreads) * 2ULL;
        for (uint64_t base = row_begin; base < row_end; base += kStep2) {
            const uint64_t i0 = base + tid;
            const uint64_t i1 = i0 + kBlockThreads;
            bool v0 = (i0 < row_end);
            bool v1 = (i1 < row_end);
            uint32_t r0 = 0u;
            uint32_t r1 = 0u;
            if (v0) {
                r0 = d_active_rows_or_null ? StreamLoadU32(&d_active_rows_or_null[i0])
                                           : static_cast<uint32_t>(i0);
                if (global_filter != nullptr && !RowIsValid(global_filter, r0)) v0 = false;
            }
            if (v1) {
                r1 = d_active_rows_or_null ? StreamLoadU32(&d_active_rows_or_null[i1])
                                           : static_cast<uint32_t>(i1);
                if (global_filter != nullptr && !RowIsValid(global_filter, r1)) v1 = false;
            }
            uint64_t h0 = 0ULL;
            uint64_t h1 = 0ULL;
            uint32_t w1_0 = 0u;
            uint32_t w1_1 = 0u;
            uint64_t m1_0 = 0ULL;
            uint64_t m1_1 = 0ULL;
            if (v0) {
                h0 = BloomHashFixedRow<kHashMode, kStage2>(fc0, s_kcol0, fc1, col1_ref, r0);
                if constexpr (kStage2) {
                    BloomWordAndMaskL2Part4(h0, l1_word_mask, w1_0, m1_0);
                } else {
                    BloomWordAndMaskL1(h0, l1_word_mask, w1_0, m1_0);
                }
            }
            if (v1) {
                h1 = BloomHashFixedRow<kHashMode, kStage2>(fc0, s_kcol0, fc1, col1_ref, r1);
                if constexpr (kStage2) {
                    BloomWordAndMaskL2Part4(h1, l1_word_mask, w1_1, m1_1);
                } else {
                    BloomWordAndMaskL1(h1, l1_word_mask, w1_1, m1_1);
                }
            }
            if (skip_l2_precheck != 0u) {
                uint64_t old0 = 0ULL;
                uint64_t old1 = 0ULL;
                if (v0) old0 = AtomicOrU64(&d_bloom1[w1_0], m1_0);
                if (v1) old1 = AtomicOrU64(&d_bloom1[w1_1], m1_1);
                if (v0 && (old0 & m1_0) == m1_0) {
                    uint32_t w2 = 0u;
                    uint64_t m2 = 0ULL;
                    BloomWordAndMaskL2Part4(BloomLevel2Hash(h0), l2_word_mask, w2, m2);
                    (void)AtomicOrU64(&d_bloom2[w2], m2);
                }
                if (v1 && (old1 & m1_1) == m1_1) {
                    uint32_t w2 = 0u;
                    uint64_t m2 = 0ULL;
                    BloomWordAndMaskL2Part4(BloomLevel2Hash(h1), l2_word_mask, w2, m2);
                    (void)AtomicOrU64(&d_bloom2[w2], m2);
                }
            } else {
                if (v0) {
                    bool seen0 = ((d_bloom1[w1_0] & m1_0) == m1_0);
                    if (!seen0) seen0 = ((AtomicOrU64(&d_bloom1[w1_0], m1_0) & m1_0) == m1_0);
                    if (seen0) {
                        uint32_t w2 = 0u;
                        uint64_t m2 = 0ULL;
                        BloomWordAndMaskL2Part4(BloomLevel2Hash(h0), l2_word_mask, w2, m2);
                        if ((d_bloom2[w2] & m2) != m2) (void)AtomicOrU64(&d_bloom2[w2], m2);
                    }
                }
                if (v1) {
                    bool seen1 = ((d_bloom1[w1_1] & m1_1) == m1_1);
                    if (!seen1) seen1 = ((AtomicOrU64(&d_bloom1[w1_1], m1_1) & m1_1) == m1_1);
                    if (seen1) {
                        uint32_t w2 = 0u;
                        uint64_t m2 = 0ULL;
                        BloomWordAndMaskL2Part4(BloomLevel2Hash(h1), l2_word_mask, w2, m2);
                        if ((d_bloom2[w2] & m2) != m2) (void)AtomicOrU64(&d_bloom2[w2], m2);
                    }
                }
            }
        }
    } else {
        for (uint64_t base = row_begin; base < row_end; base += kBlockThreads) {
            MaybeReloadSharedVNativeSegPod(s_vn1_fref, d_active_rows_or_null, base, tid, s_vn1);
            const uint64_t i = base + tid;
            if (i >= row_end) continue;
            const uint32_t r = d_active_rows_or_null ? StreamLoadU32(&d_active_rows_or_null[i])
                                                     : static_cast<uint32_t>(i);
            if (global_filter != nullptr && !RowIsValid(global_filter, r)) continue;
            uint64_t h64 = HashRowWithSharedVNativeSegPod(d_keys, s_vn1_fref, s_vn1, r);
            if constexpr (kStage2) {
                h64 = SplitMix64(h64 ^ kBloomStage2Seed);
            }
            uint32_t w1 = 0u;
            uint64_t m1 = 0ULL;
            if constexpr (kStage2) {
                BloomWordAndMaskL2Part4(h64, l1_word_mask, w1, m1);
            } else {
                BloomWordAndMaskL1(h64, l1_word_mask, w1, m1);
            }
            bool seen_in_l1 = false;
            if (skip_l2_precheck == 0u && (d_bloom1[w1] & m1) == m1) {
                seen_in_l1 = true;
            } else {
                const uint64_t old = AtomicOrU64(&d_bloom1[w1], m1);
                seen_in_l1 = ((old & m1) == m1);
            }
            if (seen_in_l1) {
                uint32_t w2 = 0u;
                uint64_t m2 = 0ULL;
                BloomWordAndMaskL2Part4(BloomLevel2Hash(h64), l2_word_mask, w2, m2);
                if (skip_l2_precheck != 0u || (d_bloom2[w2] & m2) != m2) {
                    (void)AtomicOrU64(&d_bloom2[w2], m2);
                }
            }
        }
    }
}

template <int kHashMode, bool kStage2 = false>
__launch_bounds__(256)
__global__ void A7BloomFilterCandidatesKernel(const GaggKeySet *__restrict__ d_keys,
                                              const uint64_t *__restrict__ global_filter,
                                              const uint32_t *__restrict__ d_active_rows_or_null,
                                              uint64_t num_rows, uint32_t l2_word_mask,
                                              const uint64_t *__restrict__ d_bloom2,
                                              uint32_t *__restrict__ d_cand_rows,
                                              uint32_t cand_rows_cap,
                                              uint32_t *__restrict__ d_cand_hashes_or_null,
                                              uint32_t hash_cache_cap,
                                              uint32_t *__restrict__ d_cand_cnt) {
    __shared__ uint32_t s_tile_cnt;
    __shared__ uint32_t s_tile_base;
    __shared__ std::conditional_t<kHashMode == 0, VNativeSegSmemPod, uint32_t> s_vn1;
    __shared__ const GaggFlexVarcharRef *s_vn1_fref;
    __shared__ std::conditional_t<kHashMode != 0, GaggDeviceCol, uint32_t> s_kcol0;
    __shared__ std::conditional_t<(kHashMode == 2 || kHashMode == 3), GaggDeviceCol, uint32_t>
        s_kcol1;
    const uint32_t tid = threadIdx.x;
    if (tid == 0u) {
        if constexpr (kHashMode == 0) {
            InitSharedVNativeSegPod(d_keys, s_vn1_fref, s_vn1);
        } else {
            s_vn1_fref = nullptr;
            s_kcol0 = d_keys->cols[0];
            if constexpr (kHashMode == 2 || kHashMode == 3) {
                s_kcol1 = d_keys->cols[1];
            }
        }
    }
    __syncthreads();
    (void)s_tile_cnt;
    (void)s_tile_base;
    (void)s_vn1;
    (void)s_vn1_fref;
    (void)s_kcol0;
    (void)s_kcol1;

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);
    constexpr bool kWarpDirectCompact =
#if defined(TQEX_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        (kHashMode != 0);
#else
        false;
#endif
    if constexpr (kWarpDirectCompact) {
#if defined(TQEX_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        const BloomFastFixedCol fc0 = MakeBloomFastFixedCol(s_kcol0);
        BloomFastFixedCol fc1{nullptr, 0u};
        const GaggDeviceCol *col1_ptr = &s_kcol0;
        if constexpr (kHashMode == 2 || kHashMode == 3) {
            fc1 = MakeBloomFastFixedCol(s_kcol1);
            col1_ptr = &s_kcol1;
        }
        const GaggDeviceCol &col1_ref = *col1_ptr;
        const uint32_t lane = tid & 31u;
        const uint32_t lane_mask = (1u << lane) - 1u;
        constexpr uint64_t kStep2 = static_cast<uint64_t>(kBlockThreads) * 2ULL;
        // Barrier-free 2x-unrolled warp-ballot compaction with streaming candidate stores.
        for (uint64_t base = row_begin; base < row_end; base += kStep2) {
            const uint64_t idx0 = base + tid;
            const uint64_t idx1 = idx0 + kBlockThreads;
            bool v0 = (idx0 < row_end);
            bool v1 = (idx1 < row_end);
            uint32_t r0 = 0u;
            uint32_t r1 = 0u;
            if (v0) {
                r0 = d_active_rows_or_null ? StreamLoadU32(&d_active_rows_or_null[idx0])
                                           : static_cast<uint32_t>(idx0);
                if (global_filter != nullptr && !RowIsValid(global_filter, r0)) v0 = false;
            }
            if (v1) {
                r1 = d_active_rows_or_null ? StreamLoadU32(&d_active_rows_or_null[idx1])
                                           : static_cast<uint32_t>(idx1);
                if (global_filter != nullptr && !RowIsValid(global_filter, r1)) v1 = false;
            }
            uint64_t h0 = 0ULL;
            uint64_t h1 = 0ULL;
            uint32_t w2_0 = 0u;
            uint32_t w2_1 = 0u;
            uint64_t m2_0 = 0ULL;
            uint64_t m2_1 = 0ULL;
            if (v0) {
                h0 = BloomHashFixedRow<kHashMode, kStage2>(fc0, s_kcol0, fc1, col1_ref, r0);
                BloomWordAndMaskL2Part4(BloomLevel2Hash(h0), l2_word_mask, w2_0, m2_0);
            }
            if (v1) {
                h1 = BloomHashFixedRow<kHashMode, kStage2>(fc0, s_kcol0, fc1, col1_ref, r1);
                BloomWordAndMaskL2Part4(BloomLevel2Hash(h1), l2_word_mask, w2_1, m2_1);
            }
            const uint64_t b2_0 = v0 ? ReadOnlyLoadU64(&d_bloom2[w2_0]) : 0ULL;
            const uint64_t b2_1 = v1 ? ReadOnlyLoadU64(&d_bloom2[w2_1]) : 0ULL;
            const bool keep0 = v0 && ((b2_0 & m2_0) == m2_0);
            const bool keep1 = v1 && ((b2_1 & m2_1) == m2_1);

            const uint32_t km0 = __ballot_sync(0xFFFFFFFFu, keep0);
            const uint32_t km1 = __ballot_sync(0xFFFFFFFFu, keep1);
            const uint32_t wc0 = static_cast<uint32_t>(__popc(km0));
            const uint32_t wc1 = static_cast<uint32_t>(__popc(km1));
            const uint32_t wc_tot = wc0 + wc1;
            if (wc_tot != 0u) {
                uint32_t warp_base = 0u;
                if (lane == 0u) {
                    warp_base = atomicAdd(d_cand_cnt, wc_tot);
                }
                warp_base = __shfl_sync(0xFFFFFFFFu, warp_base, 0);
                if (keep0) {
                    const uint32_t pos =
                        warp_base + static_cast<uint32_t>(__popc(km0 & lane_mask));
                    if (pos < cand_rows_cap) BloomStreamStoreU32(&d_cand_rows[pos], r0);
                    if constexpr (!kStage2) {
                        if (d_cand_hashes_or_null != nullptr && pos < hash_cache_cap) {
                            BloomStreamStoreU32(
                                &d_cand_hashes_or_null[pos],
                                static_cast<uint32_t>(SplitMix64(h0 ^ kBloomStage2Seed)));
                        }
                    }
                }
                if (keep1) {
                    const uint32_t pos =
                        warp_base + wc0 + static_cast<uint32_t>(__popc(km1 & lane_mask));
                    if (pos < cand_rows_cap) BloomStreamStoreU32(&d_cand_rows[pos], r1);
                    if constexpr (!kStage2) {
                        if (d_cand_hashes_or_null != nullptr && pos < hash_cache_cap) {
                            BloomStreamStoreU32(
                                &d_cand_hashes_or_null[pos],
                                static_cast<uint32_t>(SplitMix64(h1 ^ kBloomStage2Seed)));
                        }
                    }
                }
            }
        }
#endif
    } else {
        for (uint64_t base = row_begin; base < row_end; base += kBlockThreads) {
            if constexpr (kHashMode == 0) {
                MaybeReloadSharedVNativeSegPod(s_vn1_fref, d_active_rows_or_null, base, tid, s_vn1);
            }
            if (tid == 0u) s_tile_cnt = 0u;
            __syncthreads();
            const uint64_t idx = base + tid;
            bool keep = false;
            uint32_t r_keep = 0u;
            uint64_t h_keep = 0ULL;
            uint32_t local_off = 0u;
            if (idx < row_end) {
                const uint32_t r = d_active_rows_or_null ? StreamLoadU32(&d_active_rows_or_null[idx])
                                                         : static_cast<uint32_t>(idx);
                if (global_filter == nullptr || RowIsValid(global_filter, r)) {
                    uint64_t h64 = 0ULL;
                    if constexpr (kHashMode == 1) {
                        h64 = SplitMix64(FastStreamEncodeKey64(s_kcol0, r));
                    } else if constexpr (kHashMode == 2) {
                        const uint64_t hi = static_cast<uint64_t>(
                            static_cast<uint32_t>(FastStreamEncodeKey64(s_kcol0, r)));
                        const uint64_t lo = static_cast<uint64_t>(
                            static_cast<uint32_t>(FastStreamEncodeKey64(s_kcol1, r)));
                        h64 = SplitMix64((hi << 32u) | lo);
                    } else if constexpr (kHashMode == 3) {
                        const uint64_t k0 = FastStreamEncodeKey64(s_kcol0, r);
                        const uint64_t k1 = FastStreamEncodeKey64(s_kcol1, r);
                        h64 = SplitMix64(k0 ^ (k1 * 0x9E3779B97F4A7C15ULL));
                    } else {
                        h64 = HashRowWithSharedVNativeSegPod(d_keys, s_vn1_fref, s_vn1, r);
                    }
                    if constexpr (kStage2) {
                        h64 = SplitMix64(h64 ^ kBloomStage2Seed);
                    }
                    uint32_t w2 = 0u;
                    uint64_t m2 = 0ULL;
                    BloomWordAndMaskL2Part4(BloomLevel2Hash(h64), l2_word_mask, w2, m2);
                    if ((ReadOnlyLoadU64(&d_bloom2[w2]) & m2) == m2) {
                        keep = true;
                        r_keep = r;
                        h_keep = h64;
                    }
                }
            }
#if defined(TQEX_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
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
                s_tile_base = atomicAdd(d_cand_cnt, s_tile_cnt);
            }
            __syncthreads();
            const uint32_t tile_base = s_tile_base;
            if (keep) {
                const uint32_t pos = tile_base + local_off;
                if (pos < cand_rows_cap) BloomStreamStoreU32(&d_cand_rows[pos], r_keep);
                if constexpr (!kStage2) {
                    if (d_cand_hashes_or_null != nullptr && pos < hash_cache_cap) {
                        BloomStreamStoreU32(
                            &d_cand_hashes_or_null[pos],
                            static_cast<uint32_t>(SplitMix64(h_keep ^ kBloomStage2Seed)));
                    }
                }
            }
        }
    }
}

// Stage-2 hash-cached Bloom Build/Filter kernels: consume the compact sequential 32-bit Stage-2
// hash cache produced by Stage-1 Filter with ZERO key-column random gathers (0 false negatives).
__launch_bounds__(256)
__global__ void A7BloomBuildHashOnlyKernel(const uint32_t *__restrict__ d_cand_hashes,
                                           uint64_t num_cands, uint32_t l1_word_mask,
                                           uint32_t l2_word_mask, uint8_t skip_l2_precheck,
                                           uint64_t *__restrict__ d_bloom1,
                                           uint64_t *__restrict__ d_bloom2) {
    const uint32_t tid = threadIdx.x;
    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_cands, row_begin, row_end);
    constexpr uint64_t kStep2 = static_cast<uint64_t>(kBlockThreads) * 2ULL;
    for (uint64_t base = row_begin; base < row_end; base += kStep2) {
        const uint64_t i0 = base + tid;
        const uint64_t i1 = i0 + kBlockThreads;
        const bool v0 = (i0 < row_end);
        const bool v1 = (i1 < row_end);
        uint64_t h0 = 0ULL;
        uint64_t h1 = 0ULL;
        uint32_t w1_0 = 0u;
        uint32_t w1_1 = 0u;
        uint64_t m1_0 = 0ULL;
        uint64_t m1_1 = 0ULL;
        if (v0) {
            h0 = SplitMix64(static_cast<uint64_t>(StreamLoadU32(&d_cand_hashes[i0])) ^
                            kBloomStage2Seed);
            BloomWordAndMaskL2Part4(h0, l1_word_mask, w1_0, m1_0);
        }
        if (v1) {
            h1 = SplitMix64(static_cast<uint64_t>(StreamLoadU32(&d_cand_hashes[i1])) ^
                            kBloomStage2Seed);
            BloomWordAndMaskL2Part4(h1, l1_word_mask, w1_1, m1_1);
        }
        if (skip_l2_precheck != 0u) {
            uint64_t old0 = 0ULL;
            uint64_t old1 = 0ULL;
            if (v0) old0 = AtomicOrU64(&d_bloom1[w1_0], m1_0);
            if (v1) old1 = AtomicOrU64(&d_bloom1[w1_1], m1_1);
            if (v0 && (old0 & m1_0) == m1_0) {
                uint32_t w2 = 0u;
                uint64_t m2 = 0ULL;
                BloomWordAndMaskL2Part4(BloomLevel2Hash(h0), l2_word_mask, w2, m2);
                (void)AtomicOrU64(&d_bloom2[w2], m2);
            }
            if (v1 && (old1 & m1_1) == m1_1) {
                uint32_t w2 = 0u;
                uint64_t m2 = 0ULL;
                BloomWordAndMaskL2Part4(BloomLevel2Hash(h1), l2_word_mask, w2, m2);
                (void)AtomicOrU64(&d_bloom2[w2], m2);
            }
        } else {
            if (v0) {
                bool seen0 = ((d_bloom1[w1_0] & m1_0) == m1_0);
                if (!seen0) seen0 = ((AtomicOrU64(&d_bloom1[w1_0], m1_0) & m1_0) == m1_0);
                if (seen0) {
                    uint32_t w2 = 0u;
                    uint64_t m2 = 0ULL;
                    BloomWordAndMaskL2Part4(BloomLevel2Hash(h0), l2_word_mask, w2, m2);
                    if ((d_bloom2[w2] & m2) != m2) (void)AtomicOrU64(&d_bloom2[w2], m2);
                }
            }
            if (v1) {
                bool seen1 = ((d_bloom1[w1_1] & m1_1) == m1_1);
                if (!seen1) seen1 = ((AtomicOrU64(&d_bloom1[w1_1], m1_1) & m1_1) == m1_1);
                if (seen1) {
                    uint32_t w2 = 0u;
                    uint64_t m2 = 0ULL;
                    BloomWordAndMaskL2Part4(BloomLevel2Hash(h1), l2_word_mask, w2, m2);
                    if ((d_bloom2[w2] & m2) != m2) (void)AtomicOrU64(&d_bloom2[w2], m2);
                }
            }
        }
    }
}

__launch_bounds__(256)
__global__ void A7BloomFilterHashOnlyKernel(const uint32_t *__restrict__ d_in_rows,
                                            const uint32_t *__restrict__ d_cand_hashes,
                                            uint64_t num_cands, uint32_t l2_word_mask,
                                            const uint64_t *__restrict__ d_bloom2,
                                            uint32_t *__restrict__ d_out_rows,
                                            uint32_t *__restrict__ d_out_cnt) {
    const uint32_t tid = threadIdx.x;
#if !(defined(TQEX_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700)
    __shared__ uint32_t s_tile_cnt;
    __shared__ uint32_t s_tile_base;
#endif

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_cands, row_begin, row_end);
#if defined(TQEX_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    const uint32_t lane = tid & 31u;
    const uint32_t lane_mask = (1u << lane) - 1u;
    constexpr uint64_t kStep2 = static_cast<uint64_t>(kBlockThreads) * 2ULL;
    for (uint64_t base = row_begin; base < row_end; base += kStep2) {
        const uint64_t idx0 = base + tid;
        const uint64_t idx1 = idx0 + kBlockThreads;
        const bool v0 = (idx0 < row_end);
        const bool v1 = (idx1 < row_end);
        uint32_t w2_0 = 0u;
        uint32_t w2_1 = 0u;
        uint64_t m2_0 = 0ULL;
        uint64_t m2_1 = 0ULL;
        if (v0) {
            const uint64_t h0 = SplitMix64(
                static_cast<uint64_t>(StreamLoadU32(&d_cand_hashes[idx0])) ^ kBloomStage2Seed);
            BloomWordAndMaskL2Part4(BloomLevel2Hash(h0), l2_word_mask, w2_0, m2_0);
        }
        if (v1) {
            const uint64_t h1 = SplitMix64(
                static_cast<uint64_t>(StreamLoadU32(&d_cand_hashes[idx1])) ^ kBloomStage2Seed);
            BloomWordAndMaskL2Part4(BloomLevel2Hash(h1), l2_word_mask, w2_1, m2_1);
        }
        const uint64_t b2_0 = v0 ? ReadOnlyLoadU64(&d_bloom2[w2_0]) : 0ULL;
        const uint64_t b2_1 = v1 ? ReadOnlyLoadU64(&d_bloom2[w2_1]) : 0ULL;
        const bool keep0 = v0 && ((b2_0 & m2_0) == m2_0);
        const bool keep1 = v1 && ((b2_1 & m2_1) == m2_1);
        const uint32_t km0 = __ballot_sync(0xFFFFFFFFu, keep0);
        const uint32_t km1 = __ballot_sync(0xFFFFFFFFu, keep1);
        const uint32_t wc0 = static_cast<uint32_t>(__popc(km0));
        const uint32_t wc1 = static_cast<uint32_t>(__popc(km1));
        const uint32_t wc_tot = wc0 + wc1;
        if (wc_tot != 0u) {
            uint32_t warp_base = 0u;
            if (lane == 0u) {
                warp_base = atomicAdd(d_out_cnt, wc_tot);
            }
            warp_base = __shfl_sync(0xFFFFFFFFu, warp_base, 0);
            if (keep0) {
                const uint32_t pos = warp_base + static_cast<uint32_t>(__popc(km0 & lane_mask));
                BloomStreamStoreU32(&d_out_rows[pos], StreamLoadU32(&d_in_rows[idx0]));
            }
            if (keep1) {
                const uint32_t pos =
                    warp_base + wc0 + static_cast<uint32_t>(__popc(km1 & lane_mask));
                BloomStreamStoreU32(&d_out_rows[pos], StreamLoadU32(&d_in_rows[idx1]));
            }
        }
    }
#else
    for (uint64_t base = row_begin; base < row_end; base += kBlockThreads) {
        __syncthreads();
        if (tid == 0u) s_tile_cnt = 0u;
        __syncthreads();
        const uint64_t idx = base + tid;
        bool keep = false;
        uint32_t r_keep = 0u;
        uint32_t local_off = 0u;
        if (idx < row_end) {
            const uint64_t h64 = SplitMix64(
                static_cast<uint64_t>(StreamLoadU32(&d_cand_hashes[idx])) ^ kBloomStage2Seed);
            uint32_t w2 = 0u;
            uint64_t m2 = 0ULL;
            BloomWordAndMaskL2Part4(BloomLevel2Hash(h64), l2_word_mask, w2, m2);
            if ((ReadOnlyLoadU64(&d_bloom2[w2]) & m2) == m2) {
                keep = true;
                r_keep = StreamLoadU32(&d_in_rows[idx]);
                local_off = atomicAdd(&s_tile_cnt, 1u);
            }
        }
        __syncthreads();
        if (tid == 0u && s_tile_cnt != 0u) {
            s_tile_base = atomicAdd(d_out_cnt, s_tile_cnt);
        }
        __syncthreads();
        const uint32_t tile_base = s_tile_base;
        if (keep) {
            BloomStreamStoreU32(&d_out_rows[tile_base + local_off], r_keep);
        }
    }
#endif
}

__global__ void A7CountGeThreshGroupsKernel(const uint64_t *d_counts, uint64_t num_groups,
                                            uint64_t thresh, uint32_t *d_ge_cnt) {
    __shared__ uint32_t s_cnt[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    uint32_t acc = 0u;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t g = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; g < num_groups;
         g += stride) {
        if (d_counts[g] >= thresh) ++acc;
    }
    s_cnt[tid] = acc;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) s_cnt[tid] += s_cnt[tid + s];
        __syncthreads();
    }
    if (tid == 0u && s_cnt[0] != 0u) atomicAdd(d_ge_cnt, s_cnt[0]);
}

// Builds a tiny read-only open-addressing probe table of the `ge2` multi-row group keys so
// singleton rows can be collected directly in O(need_singletons) without re-running aggregation.
__global__ void A7BuildGe2ProbeTableKernel(GaggKeySet keys, int key_hash_mode,
                                           const uint32_t *d_rep_rows, const uint32_t *d_ge2_gids,
                                           uint32_t ge2_count, uint64_t *d_ge2_ht,
                                           uint64_t ptab_mask) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t j = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; j < ge2_count;
         j += stride) {
        const uint32_t rep = d_rep_rows[d_ge2_gids[j]];
        uint64_t h64 = 0ULL;
        if (key_hash_mode == 1) {
            h64 = SplitMix64(LoadInlineFixed64Key(keys, rep, false));
        } else if (key_hash_mode == 2) {
            h64 = SplitMix64(LoadInlineFixed64Key(keys, rep, true));
        } else if (key_hash_mode == 3) {
            h64 = HashInlineFixed2Key128(keys, rep);
        } else {
            h64 = HashKeyTuple(keys, rep);
        }
        const uint32_t tag = static_cast<uint32_t>(h64 >> 32u);
        const uint64_t desired = (static_cast<uint64_t>(tag) << 32u) | static_cast<uint64_t>(rep);
        uint64_t sl = h64 & ptab_mask;
        for (uint64_t step = 0ULL; step <= ptab_mask; ++step) {
            if (AtomicCasU64(&d_ge2_ht[sl], kEmptyEntryU64, desired) == kEmptyEntryU64) break;
            sl = (sl + 1ULL) & ptab_mask;
        }
    }
}

// Early-exit collector for up to `need_singletons` exact singleton rows (count == 1) by excluding
// keys present in the tiny `d_ge2_ht` table (eliminates duplicate aggregation + 12.5 MiB bitmask).
__global__ void A7CollectSingletonsExcludeGe2Kernel(
    GaggKeySet keys, int key_hash_mode, const uint64_t *global_filter,
    const uint32_t *d_active_rows_or_null, uint64_t num_rows, const uint64_t *d_ge2_ht_or_null,
    uint64_t ptab_mask, uint32_t need_singletons, uint32_t *d_sing_rows, uint32_t *d_sing_cnt) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < num_rows;
         i += stride) {
        if (*reinterpret_cast<const volatile uint32_t *>(d_sing_cnt) >= need_singletons) return;
        const uint32_t r = d_active_rows_or_null ? d_active_rows_or_null[i] : static_cast<uint32_t>(i);
        if (global_filter != nullptr && !RowIsValid(global_filter, r)) continue;
        if (d_ge2_ht_or_null != nullptr) {
            uint64_t h64 = 0ULL;
            uint64_t k0 = 0ULL;
            uint64_t k1 = 0ULL;
            if (key_hash_mode == 1) {
                k0 = LoadInlineFixed64Key(keys, r, false);
                h64 = SplitMix64(k0);
            } else if (key_hash_mode == 2) {
                k0 = LoadInlineFixed64Key(keys, r, true);
                h64 = SplitMix64(k0);
            } else if (key_hash_mode == 3) {
                k0 = EncodeTotalOrderKey64Fixed(keys.cols[0], r);
                k1 = EncodeTotalOrderKey64Fixed(keys.cols[1], r);
                h64 = CombineHash64(0x243F6A8885A308D3ULL, SplitMix64(k0));
                h64 = CombineHash64(h64, SplitMix64(k1));
                if (h64 == 0ULL) h64 = 1ULL;
            } else {
                h64 = HashKeyTuple(keys, r);
            }
            const uint32_t tag = static_cast<uint32_t>(h64 >> 32u);
            uint64_t sl = h64 & ptab_mask;
            bool is_ge2 = false;
            for (uint64_t step = 0ULL; step <= ptab_mask; ++step) {
                const uint64_t ent = ReadOnlyLoadU64(&d_ge2_ht_or_null[sl]);
                if (ent == kEmptyEntryU64) break;
                if (static_cast<uint32_t>(ent >> 32u) == tag) {
                    const uint32_t crow = static_cast<uint32_t>(ent & 0xFFFFFFFFULL);
                    bool eq = false;
                    if (key_hash_mode == 1) {
                        eq = (LoadInlineFixed64Key(keys, crow, false) == k0);
                    } else if (key_hash_mode == 2) {
                        eq = (LoadInlineFixed64Key(keys, crow, true) == k0);
                    } else if (key_hash_mode == 3) {
                        eq = (EncodeTotalOrderKey64Fixed(keys.cols[0], crow) == k0 &&
                              EncodeTotalOrderKey64Fixed(keys.cols[1], crow) == k1);
                    } else {
                        eq = KeyTuplesEqual(keys, crow, r);
                    }
                    if (eq) {
                        is_ge2 = true;
                        break;
                    }
                }
                sl = (sl + 1ULL) & ptab_mask;
            }
            if (is_ge2) continue;
        }
        const uint32_t pos = atomicAdd(d_sing_cnt, 1u);
        if (pos < need_singletons) {
            d_sing_rows[pos] = r;
        } else {
            return;
        }
    }
}

// Early-exit collector for up to `need_singletons` provably exact singleton rows (count == 1).
__global__ void A7CollectSingletonsKernel(const uint64_t *global_filter,
                                          const uint32_t *d_active_rows_or_null,
                                          const uint64_t *d_is_ge2_row_or_null, uint64_t num_rows,
                                          uint32_t need_singletons, uint32_t *d_sing_rows,
                                          uint32_t *d_sing_cnt) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < num_rows;
         i += stride) {
        if (*reinterpret_cast<const volatile uint32_t *>(d_sing_cnt) >= need_singletons) return;
        const uint32_t r = d_active_rows_or_null ? d_active_rows_or_null[i] : static_cast<uint32_t>(i);
        if (global_filter != nullptr && !RowIsValid(global_filter, r)) continue;
        if (d_is_ge2_row_or_null != nullptr && RowIsValid(d_is_ge2_row_or_null, r)) continue;
        const uint32_t pos = atomicAdd(d_sing_cnt, 1u);
        if (pos < need_singletons) {
            d_sing_rows[pos] = r;
        } else {
            return;
        }
    }
}

__global__ void A7CollectGe2GidsKernel(const uint64_t *d_ord_counts, uint64_t num_groups,
                                       uint32_t max_ge2, uint32_t *d_ge2_gids, uint32_t *d_cursor) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t g = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; g < num_groups;
         g += stride) {
        if (d_ord_counts[g] >= 2ULL) {
            const uint32_t pos = atomicAdd(d_cursor, 1u);
            if (pos < max_ge2) d_ge2_gids[pos] = static_cast<uint32_t>(g);
        }
    }
}

__global__ void A7CopySelectedGroupsSoaKernel(GaggAggSet aggs, const uint32_t *src_rep_rows,
                                              AggSoaSet src_soa, const uint32_t *d_sel_gids,
                                              uint32_t count, uint32_t *dst_rep_rows,
                                              AggSoaSet dst_soa) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t j = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; j < count;
         j += stride) {
        const uint32_t sg = d_sel_gids[j];
        dst_rep_rows[j] = src_rep_rows[sg];
        for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
            const GaggAggDesc &ad = aggs.aggs[a];
            const AggSoaPtrs &sp = src_soa.ptrs[a];
            const AggSoaPtrs &dp = dst_soa.ptrs[a];
            switch (ad.agg_op) {
            case TQEX_GAGG_OP_COUNT_STAR:
            case TQEX_GAGG_OP_COUNT:
            case TQEX_GAGG_OP_COUNT_DISTINCT:
                dp.u64_a[j] = sp.u64_a[sg];
                break;
            case TQEX_GAGG_OP_SUM_I128:
                dp.u64_a[j] = sp.u64_a[sg];
                dp.u64_b[j] = sp.u64_b[sg];
                dp.u64_c[j] = sp.u64_c[sg];
                dp.u64_d[j] = sp.u64_d[sg];
                break;
            case TQEX_GAGG_OP_SUM_F64:
                dp.f64_a[j] = sp.f64_a[sg];
                dp.u64_b[j] = sp.u64_b[sg];
                break;
            case TQEX_GAGG_OP_AVG:
                if (ad.is_int_avg != 0u) {
                    dp.u64_a[j] = sp.u64_a[sg];
                    dp.u64_b[j] = sp.u64_b[sg];
                    dp.u64_c[j] = sp.u64_c[sg];
                    dp.u64_d[j] = sp.u64_d[sg];
                } else {
                    dp.f64_a[j] = sp.f64_a[sg];
                    dp.u64_b[j] = sp.u64_b[sg];
                }
                break;
            case TQEX_GAGG_OP_MIN:
            case TQEX_GAGG_OP_MAX:
                if (IsRowIdMinMaxCol(ad.val_col)) {
                    dp.row_id[j] = sp.row_id[sg];
                    if (IsVarcharMinMaxAgg(ad)) {
                        if (dp.u64_a && sp.u64_a) dp.u64_a[j] = sp.u64_a[sg];
                        if (dp.u64_b && sp.u64_b) dp.u64_b[j] = sp.u64_b[sg];
                        if (dp.u64_c && sp.u64_c) dp.u64_c[j] = sp.u64_c[sg];
                        if (dp.u64_d && sp.u64_d) dp.u64_d[j] = sp.u64_d[sg];
                    }
                } else {
                    dp.u64_a[j] = sp.u64_a[sg];
                    dp.u64_b[j] = sp.u64_b[sg];
                }
                break;
            case TQEX_GAGG_OP_VAR_SAMP:
            case TQEX_GAGG_OP_VAR_POP:
            case TQEX_GAGG_OP_STDDEV_SAMP:
            case TQEX_GAGG_OP_STDDEV_POP:
                dp.u64_b[j] = sp.u64_b[sg];
                dp.f64_a[j] = sp.f64_a[sg];
                dp.f64_b[j] = sp.f64_b[sg];
                dp.f64_c[j] = sp.f64_c[sg];
                break;
            default:
                break;
            }
        }
    }
}

__global__ void A7PopulateSingletonSoaKernel(GaggAggSet aggs, const uint32_t *d_sing_rows,
                                             uint64_t sing_count, uint32_t dst_offset,
                                             uint32_t *dst_rep_rows, AggSoaSet dst_soa) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t j = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; j < sing_count;
         j += stride) {
        const uint32_t r = d_sing_rows[j];
        const uint64_t dst_g = static_cast<uint64_t>(dst_offset) + j;
        dst_rep_rows[dst_g] = r;
        for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
            const GaggAggDesc &ad = aggs.aggs[a];
            const AggSoaPtrs &p = dst_soa.ptrs[a];
            if (ad.has_filter != 0u && !RowIsValid(ad.filter_bits, r)) continue;
            if (ad.agg_op == TQEX_GAGG_OP_COUNT_STAR) {
                p.u64_a[dst_g] = 1ULL;
                continue;
            }
            if (!ColRowValid(ad.val_col, r)) continue;
            switch (ad.agg_op) {
            case TQEX_GAGG_OP_COUNT:
            case TQEX_GAGG_OP_COUNT_DISTINCT:
                p.u64_a[dst_g] = 1ULL;
                break;
            case TQEX_GAGG_OP_SUM_I128: {
                const auto sv = LoadNumericAsI128(ad.val_col, r);
                p.u64_a[dst_g] = sv.lo;
                p.u64_b[dst_g] = static_cast<uint64_t>(sv.hi);
                p.u64_c[dst_g] = (sv.hi < 0) ? ~0ULL : 0ULL;
                p.u64_d[dst_g] = 1ULL;
                break;
            }
            case TQEX_GAGG_OP_SUM_F64:
                p.f64_a[dst_g] = LoadNumericAsDouble(ad.val_col, r);
                p.u64_b[dst_g] = 1ULL;
                break;
            case TQEX_GAGG_OP_AVG:
                if (ad.is_int_avg != 0u) {
                    const auto sv = LoadNumericAsI128(ad.val_col, r);
                    p.u64_a[dst_g] = sv.lo;
                    p.u64_b[dst_g] = static_cast<uint64_t>(sv.hi);
                    p.u64_c[dst_g] = (sv.hi < 0) ? ~0ULL : 0ULL;
                    p.u64_d[dst_g] = 1ULL;
                } else {
                    p.f64_a[dst_g] = LoadNumericAsDouble(ad.val_col, r);
                    p.u64_b[dst_g] = 1ULL;
                }
                break;
            case TQEX_GAGG_OP_MIN:
            case TQEX_GAGG_OP_MAX:
                if (IsRowIdMinMaxCol(ad.val_col)) {
                    p.row_id[dst_g] = r;
                } else {
                    p.u64_a[dst_g] = EncodeTotalOrderKey64(ad.val_col, r);
                    p.u64_b[dst_g] = 1ULL;
                }
                break;
            case TQEX_GAGG_OP_VAR_SAMP:
            case TQEX_GAGG_OP_VAR_POP:
            case TQEX_GAGG_OP_STDDEV_SAMP:
            case TQEX_GAGG_OP_STDDEV_POP:
                p.f64_a[dst_g] = LoadNumericAsDouble(ad.val_col, r);
                p.u64_b[dst_g] = 1ULL;
                p.f64_b[dst_g] = 0.0;
                p.f64_c[dst_g] = 0.0;
                break;
            default:
                break;
            }
        }
    }
}

// Monotonic ascending unsigned order key(s) for numeric A7 ORDER BY columns:
// smaller (k0, k1) ALWAYS sorts earlier (handles ASC/DESC; returns false iff group value is NULL).
__device__ inline bool EvalA7PrimaryOrderKey(const GaggAggDesc &ad, const AggSoaPtrs &p, uint32_t g,
                                             uint8_t order_desc, uint64_t &k0_out,
                                             uint64_t &k1_out) {
    k0_out = 0ULL;
    k1_out = 0ULL;
    switch (ad.agg_op) {
    case TQEX_GAGG_OP_COUNT_STAR:
    case TQEX_GAGG_OP_COUNT:
    case TQEX_GAGG_OP_COUNT_DISTINCT: {
        const uint64_t v = p.u64_a[g];
        k0_out = (order_desc != 0u) ? ~v : v;
        return true;
    }
    case TQEX_GAGG_OP_SUM_I128: {
        if (p.u64_d[g] == 0ULL) return false;
        const uint64_t hi_asc = p.u64_b[g] ^ 0x8000000000000000ULL;
        const uint64_t lo_asc = p.u64_a[g];
        k0_out = (order_desc != 0u) ? ~hi_asc : hi_asc;
        k1_out = (order_desc != 0u) ? ~lo_asc : lo_asc;
        return true;
    }
    case TQEX_GAGG_OP_MIN:
    case TQEX_GAGG_OP_MAX: {
        if (ad.val_col.dtype == TQEX_TCR_I128) {
            const uint32_t r = p.row_id[g];
            if (r == kEmptyRowId) return false;
            const auto sv = LoadNumericAsI128(ad.val_col, r);
            const uint64_t hi_asc = static_cast<uint64_t>(sv.hi) ^ 0x8000000000000000ULL;
            const uint64_t lo_asc = sv.lo;
            k0_out = (order_desc != 0u) ? ~hi_asc : hi_asc;
            k1_out = (order_desc != 0u) ? ~lo_asc : lo_asc;
            return true;
        }
        if (p.u64_b[g] == 0ULL) return false;
        const uint64_t v = p.u64_a[g];
        k0_out = (order_desc != 0u) ? ~v : v;
        return true;
    }
    default: {
        A7GroupOrderLess eval{ad, p, order_desc};
        double dv = 0.0;
        if (!eval.EvalGroupF64(g, dv)) return false;
        const uint64_t v = tqex_semantics::DoubleTotalOrderKey(dv);
        k0_out = (order_desc != 0u) ? ~v : v;
        return true;
    }
    }
}

__global__ void A7RadixHistPassKernel(GaggAggDesc ad, AggSoaPtrs p, uint64_t total_groups,
                                      uint8_t order_desc, uint8_t use_lo_key, uint64_t fixed_k0,
                                      uint64_t prefix_mask, uint64_t prefix_val, uint32_t shift,
                                      uint32_t bin_mask, uint32_t num_bins, uint32_t *d_hist) {
    __shared__ uint32_t s_hist[2048u];
    const uint32_t tid = threadIdx.x;
    for (uint32_t b = tid; b < num_bins; b += kBlockThreads) s_hist[b] = 0u;
    __syncthreads();

    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t g = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; g < total_groups;
         g += stride) {
        uint64_t k0 = 0ULL;
        uint64_t k1 = 0ULL;
        if (!EvalA7PrimaryOrderKey(ad, p, static_cast<uint32_t>(g), order_desc, k0, k1)) continue;
        if (use_lo_key != 0u && k0 != fixed_k0) continue;
        const uint64_t key = (use_lo_key != 0u) ? k1 : k0;
        if (prefix_mask != 0ULL && (key & prefix_mask) != prefix_val) continue;
        const uint32_t bin = static_cast<uint32_t>((key >> shift) & bin_mask);
        atomicAdd(&s_hist[bin], 1u);
    }
    __syncthreads();

    for (uint32_t b = tid; b < num_bins; b += kBlockThreads) {
        const uint32_t c = s_hist[b];
        if (c != 0u) atomicAdd(&d_hist[b], c);
    }
}

__global__ void A7CollectTopKCandsKernel(GaggAggDesc ad, AggSoaPtrs p, uint64_t total_groups,
                                         uint8_t order_desc, uint8_t mode, uint64_t thresh_k0,
                                         uint64_t thresh_k1, uint32_t tie_budget, uint32_t cand_cap,
                                         uint32_t *d_cands, uint32_t *d_ctrl) {
    // d_ctrl[0] = total collected candidates, d_ctrl[1] = tie/null slots consumed
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t g = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; g < total_groups;
         g += stride) {
        uint64_t k0 = 0ULL;
        uint64_t k1 = 0ULL;
        const bool valid =
            EvalA7PrimaryOrderKey(ad, p, static_cast<uint32_t>(g), order_desc, k0, k1);
        bool keep = false;
        if (mode == 0u) {
            if (valid) {
                keep = true;
            } else if (tie_budget > 0u && atomicAdd(&d_ctrl[1], 1u) < tie_budget) {
                keep = true;
            }
        } else if (valid) {
            if (mode == 1u) {
                keep = (k0 <= thresh_k0);
            } else if (mode == 2u) {
                if (k0 < thresh_k0) {
                    keep = true;
                } else if (k0 == thresh_k0 && tie_budget > 0u &&
                           atomicAdd(&d_ctrl[1], 1u) < tie_budget) {
                    keep = true;
                }
            } else if (mode == 3u) {
                keep = (k0 < thresh_k0) || (k0 == thresh_k0 && k1 <= thresh_k1);
            } else if (mode == 4u) {
                if ((k0 < thresh_k0) || (k0 == thresh_k0 && k1 < thresh_k1)) {
                    keep = true;
                } else if (k0 == thresh_k0 && k1 == thresh_k1 && tie_budget > 0u &&
                           atomicAdd(&d_ctrl[1], 1u) < tie_budget) {
                    keep = true;
                }
            }
        }
        if (keep) {
            const uint32_t pos = atomicAdd(&d_ctrl[0], 1u);
            if (pos < cand_cap) d_cands[pos] = static_cast<uint32_t>(g);
        }
    }
}

// Local hash-aggregation kernels shared by A7 candidate/full path and A8.
template <bool kFusedCount>
__global__ void LocalInsertRowsKernel(GaggKeySet keys, const uint64_t *global_filter,
                                      const uint32_t *d_row_ids_or_null, uint64_t num_rows,
                                      uint64_t *d_entries, uint64_t *d_slot_cnt, uint64_t cap_mask,
                                      uint64_t max_probe, uint32_t *d_row_slots,
                                      uint32_t *d_need_grow) {
    __shared__ uint32_t s_comb_slot[kFusedCount ? kFusedCountCombSlots : 1u];
    __shared__ uint64_t s_comb_cnt[kFusedCount ? kFusedCountCombSlots : 1u];
    if constexpr (kFusedCount) {
        FusedCountCombInit(s_comb_slot, s_comb_cnt);
    }

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);

    uint32_t prev_row = kEmptyRowId;
    uint64_t prev_h64 = 0ULL;
    uint32_t prev_slot = kEmptyRowId;
    uint64_t prev_run = 0ULL;
    VNativeSegCursor seg_cur{};
    bool aborted = false;

    for (uint64_t i = row_begin + threadIdx.x; i < row_end; i += kBlockThreads) {
        if (*reinterpret_cast<const volatile uint32_t *>(d_need_grow) != 0u) {
            aborted = true;
            break;
        }
        const uint32_t r = d_row_ids_or_null ? d_row_ids_or_null[i] : static_cast<uint32_t>(i);
        if (global_filter != nullptr && !RowIsValid(global_filter, r)) {
            if constexpr (!kFusedCount) {
                if (d_row_slots != nullptr) d_row_slots[i] = kEmptyRowId;
            }
            continue;
        }
        const uint64_t h64 = FastHashKeyWithCursor(keys, r, seg_cur);
        uint32_t matched = kEmptyRowId;
        if (prev_row != kEmptyRowId && h64 == prev_h64 &&
            FastKeyTuplesEqualWithCursor(keys, prev_row, r, seg_cur)) {
            if constexpr (kFusedCount) {
                ++prev_run;
                continue;
            }
            matched = prev_slot;
        } else {
            if constexpr (kFusedCount) {
                if (prev_run != 0ULL) {
                    FusedCountCombAdd(s_comb_slot, s_comb_cnt, d_slot_cnt, prev_slot, prev_run);
                    prev_run = 0ULL;
                }
            }
            const uint32_t tag = static_cast<uint32_t>(h64 >> 32u);
            const uint64_t desired = (static_cast<uint64_t>(tag) << 32u) | static_cast<uint64_t>(r);
            for (uint64_t step = 0ULL; step < max_probe; ++step) {
                const uint64_t sl = (h64 + step) & cap_mask;
                uint64_t cur = AtomicLoadU64(&d_entries[sl]);
                if (cur == kEmptyEntryU64) {
                    const uint64_t prev = AtomicCasU64(&d_entries[sl], kEmptyEntryU64, desired);
                    if (prev == kEmptyEntryU64) {
                        matched = static_cast<uint32_t>(sl);
                        break;
                    }
                    cur = prev;
                }
                const uint32_t ctag = static_cast<uint32_t>(cur >> 32u);
                const uint32_t crow = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
                if (ctag == tag && KeyTuplesEqual(keys, crow, r)) {
                    matched = static_cast<uint32_t>(sl);
                    break;
                }
            }
            if (matched == kEmptyRowId) {
                atomicOr(d_need_grow, 1u);
                aborted = true;
                break;
            }
            prev_row = r;
            prev_h64 = h64;
            prev_slot = matched;
            if constexpr (kFusedCount) {
                prev_run = 1ULL;
                continue;
            }
        }
        if constexpr (!kFusedCount) {
            if (d_row_slots != nullptr) d_row_slots[i] = matched;
        }
    }

    if constexpr (kFusedCount) {
        if (!aborted && prev_run != 0ULL) {
            FusedCountCombAdd(s_comb_slot, s_comb_cnt, d_slot_cnt, prev_slot, prev_run);
        }
        FusedCountCombFlush(s_comb_slot, s_comb_cnt, d_slot_cnt, d_need_grow);
    }
}

__global__ void LocalCountOccupiedKernel(const uint64_t *d_entries, uint64_t cap,
                                         uint32_t *d_cnt) {
    __shared__ uint32_t s_cnt[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    uint32_t acc = 0u;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t sl = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; sl < cap;
         sl += stride) {
        if (d_entries[sl] != kEmptyEntryU64) ++acc;
    }
    s_cnt[tid] = acc;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) s_cnt[tid] += s_cnt[tid + s];
        __syncthreads();
    }
    if (tid == 0u && s_cnt[0] != 0u) atomicAdd(d_cnt, s_cnt[0]);
}

__global__ void LocalCompactSlotsKernel(const uint64_t *d_entries, uint64_t cap,
                                        uint32_t *d_slot_gid, uint32_t *d_rep_rows,
                                        uint32_t *d_cursor) {
    __shared__ uint32_t s_scan[kBlockThreads];
    __shared__ uint32_t s_chunk[17];
    __shared__ uint32_t s_base;
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t base = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; base < cap;
         base += block_stride) {
        const uint64_t sl = base + tid;
        const uint64_t ent = (sl < cap) ? d_entries[sl] : kEmptyEntryU64;
        const bool active = (sl < cap) && (ent != kEmptyEntryU64);
        const uint32_t g = BlockCompactAlloc256(active ? 1u : 0u, d_cursor, s_scan, s_chunk, s_base);
        if (active) {
            if (d_slot_gid) d_slot_gid[sl] = g;
            d_rep_rows[g] = static_cast<uint32_t>(ent & 0xFFFFFFFFULL);
        }
    }
}

__global__ void LocalCompactSlotsWithCountKernel(const uint64_t *d_entries,
                                                 const uint64_t *d_slot_cnt, uint64_t cap,
                                                 uint32_t *d_rep_rows, uint64_t *d_counts_out,
                                                 uint32_t *d_cursor) {
    __shared__ uint32_t s_scan[kBlockThreads];
    __shared__ uint32_t s_chunk[17];
    __shared__ uint32_t s_base;
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t base = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; base < cap;
         base += block_stride) {
        const uint64_t sl = base + tid;
        const uint64_t ent = (sl < cap) ? d_entries[sl] : kEmptyEntryU64;
        const bool active = (sl < cap) && (ent != kEmptyEntryU64);
        const uint32_t g = BlockCompactAlloc256(active ? 1u : 0u, d_cursor, s_scan, s_chunk, s_base);
        if (active) {
            d_rep_rows[g] = static_cast<uint32_t>(ent & 0xFFFFFFFFULL);
            d_counts_out[g] = d_slot_cnt[sl];
        }
    }
}

// Wait-free inline 128-bit local hash table (zero KeyTuplesEqual, zero __threadfence, zero spin).
template <bool kFusedCount>
__global__ void LocalInsertInline128Kernel(GaggKeySet keys, const uint64_t *global_filter,
                                           const uint32_t *d_row_ids_or_null, uint64_t num_rows,
                                           uint64_t *d_entries, uint64_t *d_k0, uint64_t *d_k1,
                                           uint64_t *d_slot_cnt, uint64_t cap_mask,
                                           uint64_t max_probe, uint32_t *d_row_slots,
                                           uint32_t *d_need_grow) {
    __shared__ uint32_t s_comb_slot[kFusedCount ? kFusedCountCombSlots : 1u];
    __shared__ uint64_t s_comb_cnt[kFusedCount ? kFusedCountCombSlots : 1u];
    if constexpr (kFusedCount) {
        FusedCountCombInit(s_comb_slot, s_comb_cnt);
    }

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);

    bool has_prev = false;
    uint64_t prev_k0 = 0ULL;
    uint64_t prev_k1 = 0ULL;
    uint32_t prev_slot = kEmptyRowId;
    uint64_t prev_run = 0ULL;
    uint32_t iter = 0u;
    bool aborted = false;

    for (uint64_t i = row_begin + threadIdx.x; i < row_end; i += kBlockThreads, ++iter) {
        if ((iter & 15u) == 0u &&
            *reinterpret_cast<const volatile uint32_t *>(d_need_grow) != 0u) {
            aborted = true;
            break;
        }
        const uint32_t r = d_row_ids_or_null ? d_row_ids_or_null[i] : static_cast<uint32_t>(i);
        if (global_filter != nullptr && !RowIsValid(global_filter, r)) {
            if constexpr (!kFusedCount) {
                if (d_row_slots != nullptr) d_row_slots[i] = kEmptyRowId;
            }
            continue;
        }
        uint64_t k0 = 0ULL;
        uint64_t k1 = 0ULL;
        LoadInlineFixed128Key(keys, r, k0, k1);
        uint32_t matched = kEmptyRowId;
        if (has_prev && k0 == prev_k0 && k1 == prev_k1) {
            if constexpr (kFusedCount) {
                ++prev_run;
                continue;
            }
            matched = prev_slot;
        } else {
            if constexpr (kFusedCount) {
                if (prev_run != 0ULL) {
                    FusedCountCombAdd(s_comb_slot, s_comb_cnt, d_slot_cnt, prev_slot, prev_run);
                    prev_run = 0ULL;
                }
            }
            uint64_t h64 = CombineHash64(0x243F6A8885A308D3ULL, SplitMix64(k0));
            h64 = CombineHash64(h64, SplitMix64(k1));
            if (h64 == 0ULL) h64 = 1ULL;
            const uint32_t tag31 = static_cast<uint32_t>(h64 >> 33u);
            const uint64_t desired_pending =
                (static_cast<uint64_t>(tag31) << 33u) | static_cast<uint64_t>(r);
            const uint64_t desired_ready = desired_pending | (1ULL << 32u);

            uint64_t sl = h64 & cap_mask;
            for (uint64_t step = 0ULL; step < max_probe; ++step) {
                uint64_t cur = AtomicLoadAcquireU64(&d_entries[sl]);
                if (cur == kEmptyEntryU64) {
                    const uint64_t prev =
                        AtomicCasU64(&d_entries[sl], kEmptyEntryU64, desired_pending);
                    if (prev == kEmptyEntryU64) {
                        d_k0[sl] = k0;
                        d_k1[sl] = k1;
                        AtomicStoreReleaseU64(&d_entries[sl], desired_ready);
                        matched = static_cast<uint32_t>(sl);
                        break;
                    }
                    cur = (((prev >> 32u) & 1ULL) != 0ULL) ? AtomicLoadAcquireU64(&d_entries[sl])
                                                           : prev;
                }
                if (static_cast<uint32_t>(cur >> 33u) == tag31) {
                    if (((cur >> 32u) & 1ULL) != 0ULL) {
                        if (*reinterpret_cast<const volatile uint64_t *>(&d_k0[sl]) == k0 &&
                            *reinterpret_cast<const volatile uint64_t *>(&d_k1[sl]) == k1) {
                            matched = static_cast<uint32_t>(sl);
                            break;
                        }
                    } else {
                        const uint32_t crow = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
                        uint64_t ck0 = 0ULL;
                        uint64_t ck1 = 0ULL;
                        LoadInlineFixed128Key(keys, crow, ck0, ck1);
                        if (ck0 == k0 && ck1 == k1) {
                            matched = static_cast<uint32_t>(sl);
                            break;
                        }
                    }
                }
                sl = (sl + 1ULL) & cap_mask;
            }
            if (matched == kEmptyRowId) {
                atomicOr(d_need_grow, 1u);
                aborted = true;
                break;
            }
            has_prev = true;
            prev_k0 = k0;
            prev_k1 = k1;
            prev_slot = matched;
            if constexpr (kFusedCount) {
                prev_run = 1ULL;
                continue;
            }
        }
        if constexpr (!kFusedCount) {
            if (d_row_slots != nullptr) d_row_slots[i] = matched;
        }
    }

    if constexpr (kFusedCount) {
        if (!aborted && prev_run != 0ULL) {
            FusedCountCombAdd(s_comb_slot, s_comb_cnt, d_slot_cnt, prev_slot, prev_run);
        }
        FusedCountCombFlush(s_comb_slot, s_comb_cnt, d_slot_cnt, d_need_grow);
    }
}

// Leaf inline fixed-width 64-bit key local hash table kernels (reserved sentinel slot at `cap`).
template <bool kPair32, bool kFusedCount>
__global__ void LocalInsertInline64Kernel(GaggKeySet keys, const uint64_t *global_filter,
                                          const uint32_t *d_row_ids_or_null, uint64_t num_rows,
                                          uint64_t *d_inline_keys, uint32_t *d_inline_rep,
                                          uint64_t *d_inline_cnt, uint64_t cap, uint64_t max_probe,
                                          uint32_t *d_row_slots, uint32_t *d_need_grow) {
    __shared__ uint32_t s_comb_slot[kFusedCount ? kFusedCountCombSlots : 1u];
    __shared__ uint64_t s_comb_cnt[kFusedCount ? kFusedCountCombSlots : 1u];
    if constexpr (kFusedCount) {
        FusedCountCombInit(s_comb_slot, s_comb_cnt);
    }

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);

    const uint64_t cap_mask = cap - 1ULL;
    const uint32_t sentinel_slot = static_cast<uint32_t>(cap);
    bool has_prev = false;
    uint64_t prev_key = 0ULL;
    uint32_t prev_slot = kEmptyRowId;
    uint64_t prev_run = 0ULL;
    uint32_t iter = 0u;
    bool aborted = false;

    for (uint64_t i = row_begin + threadIdx.x; i < row_end; i += kBlockThreads, ++iter) {
        if ((iter & 15u) == 0u &&
            *reinterpret_cast<const volatile uint32_t *>(d_need_grow) != 0u) {
            aborted = true;
            break;
        }
        const uint32_t r = d_row_ids_or_null ? d_row_ids_or_null[i] : static_cast<uint32_t>(i);
        if (global_filter != nullptr && !RowIsValid(global_filter, r)) {
            if constexpr (!kFusedCount) {
                if (d_row_slots != nullptr) d_row_slots[i] = kEmptyRowId;
            }
            continue;
        }
        const uint64_t key = LoadInlineFixed64Key(keys, r, kPair32);
        uint32_t matched = kEmptyRowId;
        if (has_prev && key == prev_key) {
            if constexpr (kFusedCount) {
                ++prev_run;
                continue;
            }
            matched = prev_slot;
        } else {
            if constexpr (kFusedCount) {
                if (prev_run != 0ULL) {
                    FusedCountCombAdd(s_comb_slot, s_comb_cnt, d_inline_cnt, prev_slot, prev_run);
                    prev_run = 0ULL;
                }
            }
            if (key == kEmptyInlineKey) {
                if (d_inline_rep[sentinel_slot] == kEmptyRowId) {
                    (void)atomicCAS(&d_inline_rep[sentinel_slot], kEmptyRowId, r);
                }
                matched = sentinel_slot;
                has_prev = true;
                prev_key = key;
                prev_slot = matched;
            } else {
                const uint64_t h64 = SplitMix64(key);
                uint64_t sl = h64 & cap_mask;
                for (uint64_t step = 0ULL; step < max_probe; ++step) {
                    const uint64_t cur = d_inline_keys[sl];
                    if (cur == key) {
                        matched = static_cast<uint32_t>(sl);
                        break;
                    }
                    if (cur == kEmptyInlineKey) {
                        const uint64_t prev =
                            AtomicCasU64(&d_inline_keys[sl], kEmptyInlineKey, key);
                        if (prev == kEmptyInlineKey) {
                            d_inline_rep[sl] = r;
                            matched = static_cast<uint32_t>(sl);
                            break;
                        }
                        if (prev == key) {
                            matched = static_cast<uint32_t>(sl);
                            break;
                        }
                    }
                    sl = (sl + 1ULL) & cap_mask;
                }
                if (matched == kEmptyRowId) {
                    atomicOr(d_need_grow, 1u);
                    aborted = true;
                    break;
                }
                has_prev = true;
                prev_key = key;
                prev_slot = matched;
            }
            if constexpr (kFusedCount) {
                prev_run = 1ULL;
                continue;
            }
        }
        if constexpr (!kFusedCount) {
            if (d_row_slots != nullptr) d_row_slots[i] = matched;
        }
    }

    if constexpr (kFusedCount) {
        if (!aborted && prev_run != 0ULL) {
            FusedCountCombAdd(s_comb_slot, s_comb_cnt, d_inline_cnt, prev_slot, prev_run);
        }
        FusedCountCombFlush(s_comb_slot, s_comb_cnt, d_inline_cnt, d_need_grow);
    }
}

__global__ void LocalCountOccupiedInline64Kernel(const uint64_t *d_inline_keys,
                                                 const uint32_t *d_inline_rep, uint64_t cap,
                                                 uint32_t *d_cnt) {
    __shared__ uint32_t s_cnt[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    uint32_t acc = 0u;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t sl = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; sl < cap;
         sl += stride) {
        if (d_inline_keys[sl] != kEmptyInlineKey) ++acc;
    }
    if (blockIdx.x == 0u && tid == 0u && d_inline_rep[cap] != kEmptyRowId) {
        ++acc;
    }
    s_cnt[tid] = acc;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) s_cnt[tid] += s_cnt[tid + s];
        __syncthreads();
    }
    if (tid == 0u && s_cnt[0] != 0u) atomicAdd(d_cnt, s_cnt[0]);
}

__global__ void LocalCompactInline64SlotsKernel(const uint64_t *d_inline_keys,
                                                const uint32_t *d_inline_rep, uint64_t cap,
                                                uint32_t *d_slot_gid, uint32_t *d_rep_rows,
                                                uint32_t *d_cursor) {
    __shared__ uint32_t s_scan[kBlockThreads];
    __shared__ uint32_t s_chunk[17];
    __shared__ uint32_t s_base;
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t base = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; base < cap;
         base += block_stride) {
        const uint64_t sl = base + tid;
        const bool active = (sl < cap) && (d_inline_keys[sl] != kEmptyInlineKey);
        const uint32_t g = BlockCompactAlloc256(active ? 1u : 0u, d_cursor, s_scan, s_chunk, s_base);
        if (active) {
            if (d_slot_gid) d_slot_gid[sl] = g;
            d_rep_rows[g] = d_inline_rep[sl];
        }
    }
    if (blockIdx.x == 0u && tid == 0u) {
        const uint32_t srep = d_inline_rep[cap];
        if (srep != kEmptyRowId) {
            const uint32_t g = atomicAdd(d_cursor, 1u);
            if (d_slot_gid) d_slot_gid[cap] = g;
            d_rep_rows[g] = srep;
        }
    }
}

__global__ void LocalCompactInline64WithCountKernel(const uint64_t *d_inline_keys,
                                                    const uint32_t *d_inline_rep,
                                                    const uint64_t *d_inline_cnt, uint64_t cap,
                                                    uint32_t *d_rep_rows, uint64_t *d_counts_out,
                                                    uint32_t *d_cursor) {
    __shared__ uint32_t s_scan[kBlockThreads];
    __shared__ uint32_t s_chunk[17];
    __shared__ uint32_t s_base;
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t base = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; base < cap;
         base += block_stride) {
        const uint64_t sl = base + tid;
        const bool active = (sl < cap) && (d_inline_keys[sl] != kEmptyInlineKey);
        const uint32_t g = BlockCompactAlloc256(active ? 1u : 0u, d_cursor, s_scan, s_chunk, s_base);
        if (active) {
            d_rep_rows[g] = d_inline_rep[sl];
            d_counts_out[g] = d_inline_cnt[sl];
        }
    }
    if (blockIdx.x == 0u && tid == 0u) {
        const uint32_t srep = d_inline_rep[cap];
        if (srep != kEmptyRowId) {
            const uint32_t g = atomicAdd(d_cursor, 1u);
            d_rep_rows[g] = srep;
            d_counts_out[g] = d_inline_cnt[cap];
        }
    }
}

template <bool kPair32, bool kValXform = false, uint32_t kCombSlots = 128u>
__launch_bounds__(256, 4)
__global__ void LocalInsertInline64MultiAggKernel(
    GaggKeySet keys, GaggAggSet aggs, const uint64_t *global_filter,
    const uint32_t *d_row_ids_or_null, uint64_t num_rows, uint64_t *d_inline_keys,
    uint32_t *d_inline_rep, AggSoaSet slot_soa, uint64_t cap, uint64_t max_probe,
    uint32_t *d_row_slots_or_null, uint32_t *d_need_grow) {
    __shared__ uint32_t s_comb_slot[kCombSlots];
    __shared__ SmemWord64 s_comb_pool[kLocalMultiCombPoolWords];
    __shared__ uint16_t s_agg_off[TQEX_GROUPED_AGG_MAX_AGGS];
    __shared__ uint8_t s_agg_mode[TQEX_GROUPED_AGG_MAX_AGGS];
    __shared__ RegCoalPlan s_rp;

    constexpr uint8_t kMaxCoal = kValXform ? 1u : 2u;
    const bool narrow_rows_ok = (num_rows <= kLocalMultiNarrowMaxRows);
    const int8_t first_cstar = LocalFindFirstUnfilteredCstar(aggs);
    if (threadIdx.x == 0u) s_rp = MakeRegCoalPlan(aggs, kMaxCoal);
    const bool comb_on =
        (LocalMultiCombSetup<kCombSlots, kLocalMultiCombPoolWords>(
             aggs, narrow_rows_ok, first_cstar, s_comb_slot, s_comb_pool, s_agg_off, s_agg_mode) !=
         0u);
    const RegCoalPlan &rp = s_rp;

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);

    const uint64_t cap_mask = cap - 1ULL;
    const uint32_t sentinel_slot = static_cast<uint32_t>(cap);
    bool has_prev = false;
    uint64_t prev_key = 0ULL;
    uint32_t prev_slot = kEmptyRowId;
    uint64_t prev_cstar_run = 0ULL;
    RegCoalSlot s0{};
    RegCoalSlot s1{};
    (void)s1;
    uint32_t vlen_seg_hint = 0xFFFFFFFFu;
    uint32_t iter = 0u;
    bool aborted = false;

    for (uint64_t i = row_begin + threadIdx.x; i < row_end; i += kBlockThreads, ++iter) {
        if ((iter & 15u) == 0u &&
            *reinterpret_cast<const volatile uint32_t *>(d_need_grow) != 0u) {
            aborted = true;
            break;
        }
        const uint32_t r = d_row_ids_or_null ? d_row_ids_or_null[i] : static_cast<uint32_t>(i);
        if (global_filter != nullptr && !RowIsValid(global_filter, r)) {
            if (d_row_slots_or_null != nullptr) d_row_slots_or_null[i] = kEmptyRowId;
            continue;
        }
        const uint64_t key = LoadInlineFixed64Key(keys, r, kPair32);
        uint32_t matched = kEmptyRowId;
        if (has_prev && key == prev_key) {
            matched = prev_slot;
        } else {
            if (has_prev) {
                if constexpr (kMaxCoal >= 2u) {
                    LocalMultiCombFlushReg<kCombSlots>(
                        aggs, slot_soa, rp, s_comb_slot, s_comb_pool, s_agg_off, s_agg_mode,
                        comb_on, prev_slot, prev_cstar_run, s0, s1);
                } else {
                    LocalMultiCombFlushRegSingle<kCombSlots>(
                        aggs, slot_soa, rp, s_comb_slot, s_comb_pool, s_agg_off, s_agg_mode,
                        comb_on, prev_slot, prev_cstar_run, s0);
                }
            }
            if (key == kEmptyInlineKey) {
                if (*reinterpret_cast<const volatile uint32_t *>(&d_inline_rep[sentinel_slot]) ==
                    kEmptyRowId) {
                    (void)atomicCAS(&d_inline_rep[sentinel_slot], kEmptyRowId, r);
                }
                matched = sentinel_slot;
            } else {
                const uint64_t h64 = SplitMix64(key);
                uint64_t sl = h64 & cap_mask;
                for (uint64_t step = 0ULL; step < max_probe; ++step) {
                    const uint64_t cur = d_inline_keys[sl];
                    if (cur == key) {
                        matched = static_cast<uint32_t>(sl);
                        break;
                    }
                    if (cur == kEmptyInlineKey) {
                        const uint64_t prev =
                            AtomicCasU64(&d_inline_keys[sl], kEmptyInlineKey, key);
                        if (prev == kEmptyInlineKey) {
                            d_inline_rep[sl] = r;
                            matched = static_cast<uint32_t>(sl);
                            break;
                        }
                        if (prev == key) {
                            matched = static_cast<uint32_t>(sl);
                            break;
                        }
                    }
                    sl = (sl + 1ULL) & cap_mask;
                }
                if (matched == kEmptyRowId) {
                    atomicOr(d_need_grow, 1u);
                    aborted = true;
                    break;
                }
            }
            has_prev = true;
            prev_key = key;
            prev_slot = matched;
        }
        if (d_row_slots_or_null != nullptr) {
            d_row_slots_or_null[i] = matched;
        }
        if (rp.cstar_mask != 0u) ++prev_cstar_run;
        if (rp.num_coal >= 1u) {
            RegCoalAccumSlot<kValXform ? 1 : 0>(aggs.aggs[rp.coal_idx[0]], s0, r, &vlen_seg_hint);
        }
        if constexpr (kMaxCoal >= 2u) {
            if (rp.num_coal >= 2u) {
                RegCoalAccumSlot<0>(aggs.aggs[rp.coal_idx[1]], s1, r, &vlen_seg_hint);
            }
        }
        if (rp.direct_mask != 0u) {
            LocalMultiCombAccumDirectMask<kValXform ? 1 : 0, kCombSlots>(
                aggs, slot_soa, rp.direct_mask, s_comb_slot, s_comb_pool, s_agg_off, s_agg_mode,
                comb_on, matched, r, &vlen_seg_hint);
        }
    }

    if (!aborted && has_prev) {
        if constexpr (kMaxCoal >= 2u) {
            LocalMultiCombFlushReg<kCombSlots>(
                aggs, slot_soa, rp, s_comb_slot, s_comb_pool, s_agg_off, s_agg_mode, comb_on,
                prev_slot, prev_cstar_run, s0, s1);
        } else {
            LocalMultiCombFlushRegSingle<kCombSlots>(
                aggs, slot_soa, rp, s_comb_slot, s_comb_pool, s_agg_off, s_agg_mode, comb_on,
                prev_slot, prev_cstar_run, s0);
        }
    }
    LocalMultiCombFlushToSoa<kCombSlots>(aggs, slot_soa, first_cstar, s_comb_slot, s_comb_pool,
                                         s_agg_off, s_agg_mode, comb_on, d_need_grow);
}

__launch_bounds__(256)
__global__ void LocalInsertInline64MultiAggVarcharKernel(
    GaggKeySet keys, GaggAggSet aggs, const uint64_t *global_filter,
    const uint32_t *d_row_ids_or_null, uint64_t num_rows, uint64_t *d_inline_keys,
    uint32_t *d_inline_rep, AggSoaSet slot_soa, uint64_t cap, uint64_t max_probe,
    uint32_t *d_row_slots_or_null, uint32_t *d_need_grow, uint8_t is_pair32) {
    __shared__ uint32_t s_comb_slot[kFusedMultiCombSlots];
    __shared__ SmemWord64 s_comb_pool[kAggCombPoolWords];
    __shared__ uint16_t s_agg_off[TQEX_GROUPED_AGG_MAX_AGGS];
    __shared__ RegCoalPlan s_rp;
    if (threadIdx.x == 0u) s_rp = MakeRegCoalPlan(aggs, 1u);
    const bool comb_on = (FusedMultiCombSetup(aggs, s_comb_slot, s_comb_pool, s_agg_off) != 0u);
    const RegCoalPlan &rp = s_rp;
    VNativePrefCursor vn_pref_cur{};

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);

    const uint64_t cap_mask = cap - 1ULL;
    const uint32_t sentinel_slot = static_cast<uint32_t>(cap);
    bool has_prev = false;
    uint64_t prev_key = 0ULL;
    uint32_t prev_slot = kEmptyRowId;
    uint64_t prev_cstar_run = 0ULL;
    RegCoalSlot s0{};
    uint32_t vlen_seg_hint = 0xFFFFFFFFu;
    uint32_t iter = 0u;
    bool aborted = false;

    for (uint64_t i = row_begin + threadIdx.x; i < row_end; i += kBlockThreads, ++iter) {
        if ((iter & 15u) == 0u &&
            *reinterpret_cast<const volatile uint32_t *>(d_need_grow) != 0u) {
            aborted = true;
            break;
        }
        const uint32_t r = d_row_ids_or_null ? d_row_ids_or_null[i] : static_cast<uint32_t>(i);
        if (global_filter != nullptr && !RowIsValid(global_filter, r)) {
            if (d_row_slots_or_null != nullptr) d_row_slots_or_null[i] = kEmptyRowId;
            continue;
        }
        const uint64_t key = LoadInlineFixed64Key(keys, r, is_pair32 != 0u);
        uint32_t matched = kEmptyRowId;
        if (has_prev && key == prev_key) {
            matched = prev_slot;
        } else {
            if (has_prev) {
                FusedMultiCombFlushRegSingle(aggs, slot_soa, rp, s_comb_slot, s_comb_pool,
                                             s_agg_off, comb_on, prev_slot, prev_cstar_run, s0);
            }
            if (key == kEmptyInlineKey) {
                if (*reinterpret_cast<const volatile uint32_t *>(&d_inline_rep[sentinel_slot]) ==
                    kEmptyRowId) {
                    (void)atomicCAS(&d_inline_rep[sentinel_slot], kEmptyRowId, r);
                }
                matched = sentinel_slot;
            } else {
                const uint64_t h64 = SplitMix64(key);
                uint64_t sl = h64 & cap_mask;
                for (uint64_t step = 0ULL; step < max_probe; ++step) {
                    const uint64_t cur = d_inline_keys[sl];
                    if (cur == key) {
                        matched = static_cast<uint32_t>(sl);
                        break;
                    }
                    if (cur == kEmptyInlineKey) {
                        const uint64_t prev =
                            AtomicCasU64(&d_inline_keys[sl], kEmptyInlineKey, key);
                        if (prev == kEmptyInlineKey) {
                            d_inline_rep[sl] = r;
                            matched = static_cast<uint32_t>(sl);
                            break;
                        }
                        if (prev == key) {
                            matched = static_cast<uint32_t>(sl);
                            break;
                        }
                    }
                    sl = (sl + 1ULL) & cap_mask;
                }
                if (matched == kEmptyRowId) {
                    atomicOr(d_need_grow, 1u);
                    aborted = true;
                    break;
                }
            }
            has_prev = true;
            prev_key = key;
            prev_slot = matched;
        }
        if (d_row_slots_or_null != nullptr) {
            d_row_slots_or_null[i] = matched;
        }
        if (rp.has_varchar_mm != 0u) {
            AccumulateVarcharMmWithCursor(aggs, slot_soa, rp.first_vn_mm_agg, matched, r,
                                          vn_pref_cur);
        }
        if (rp.cstar_mask != 0u) ++prev_cstar_run;
        if (rp.num_coal >= 1u) {
            RegCoalAccumSlot<1>(aggs.aggs[rp.coal_idx[0]], s0, r, &vlen_seg_hint);
        }
        if (rp.direct_mask != 0u) {
            FusedMultiCombAccumDirectMask<1>(aggs, slot_soa, rp.direct_mask, s_comb_slot,
                                             s_comb_pool, s_agg_off, comb_on, matched, r,
                                             &vlen_seg_hint);
        }
    }

    if (!aborted && has_prev) {
        FusedMultiCombFlushRegSingle(aggs, slot_soa, rp, s_comb_slot, s_comb_pool, s_agg_off,
                                     comb_on, prev_slot, prev_cstar_run, s0);
    }
    FusedMultiCombFlushToSoa(aggs, slot_soa, s_comb_slot, s_comb_pool, s_agg_off, comb_on,
                             d_need_grow);
}

template <bool kValXform = false>
__launch_bounds__(256, 4)
__global__ void LocalInsertInline128MultiAggKernel(
    GaggKeySet keys, GaggAggSet aggs, const uint64_t *global_filter,
    const uint32_t *d_row_ids_or_null, uint64_t num_rows, uint64_t *d_entries, uint64_t *d_k0,
    uint64_t *d_k1, AggSoaSet slot_soa, uint64_t cap_mask, uint64_t max_probe,
    uint32_t *d_row_slots_or_null, uint32_t *d_need_grow) {
    __shared__ uint32_t s_comb_slot[kFusedMultiCombSlots];
    __shared__ SmemWord64 s_comb_pool[kAggCombPoolWords];
    __shared__ uint16_t s_agg_off[TQEX_GROUPED_AGG_MAX_AGGS];
    __shared__ RegCoalPlan s_rp;
    if (threadIdx.x == 0u) s_rp = MakeRegCoalPlan(aggs, 1u);
    const bool comb_on = (FusedMultiCombSetup(aggs, s_comb_slot, s_comb_pool, s_agg_off) != 0u);
    const RegCoalPlan &rp = s_rp;

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);

    bool has_prev = false;
    uint64_t prev_k0 = 0ULL;
    uint64_t prev_k1 = 0ULL;
    uint32_t prev_slot = kEmptyRowId;
    uint64_t prev_cstar_run = 0ULL;
    RegCoalSlot s0{};
    uint32_t vlen_seg_hint = 0xFFFFFFFFu;
    uint32_t iter = 0u;
    bool aborted = false;

    for (uint64_t i = row_begin + threadIdx.x; i < row_end; i += kBlockThreads, ++iter) {
        if ((iter & 15u) == 0u &&
            *reinterpret_cast<const volatile uint32_t *>(d_need_grow) != 0u) {
            aborted = true;
            break;
        }
        const uint32_t r = d_row_ids_or_null ? d_row_ids_or_null[i] : static_cast<uint32_t>(i);
        if (global_filter != nullptr && !RowIsValid(global_filter, r)) {
            if (d_row_slots_or_null != nullptr) d_row_slots_or_null[i] = kEmptyRowId;
            continue;
        }
        uint64_t k0 = 0ULL;
        uint64_t k1 = 0ULL;
        LoadInlineFixed128Key(keys, r, k0, k1);
        uint32_t matched = kEmptyRowId;
        if (has_prev && k0 == prev_k0 && k1 == prev_k1) {
            matched = prev_slot;
        } else {
            if (has_prev) {
                FusedMultiCombFlushRegSingle(aggs, slot_soa, rp, s_comb_slot, s_comb_pool,
                                             s_agg_off, comb_on, prev_slot, prev_cstar_run, s0);
            }
            uint64_t h64 = CombineHash64(0x243F6A8885A308D3ULL, SplitMix64(k0));
            h64 = CombineHash64(h64, SplitMix64(k1));
            if (h64 == 0ULL) h64 = 1ULL;
            const uint32_t tag31 = static_cast<uint32_t>(h64 >> 33u);
            const uint64_t desired_pending =
                (static_cast<uint64_t>(tag31) << 33u) | static_cast<uint64_t>(r);
            const uint64_t desired_ready = desired_pending | (1ULL << 32u);

            uint64_t sl = h64 & cap_mask;
            for (uint64_t step = 0ULL; step < max_probe; ++step) {
                uint64_t cur = AtomicLoadAcquireU64(&d_entries[sl]);
                if (cur == kEmptyEntryU64) {
                    const uint64_t prev =
                        AtomicCasU64(&d_entries[sl], kEmptyEntryU64, desired_pending);
                    if (prev == kEmptyEntryU64) {
                        d_k0[sl] = k0;
                        d_k1[sl] = k1;
                        AtomicStoreReleaseU64(&d_entries[sl], desired_ready);
                        matched = static_cast<uint32_t>(sl);
                        break;
                    }
                    cur = (((prev >> 32u) & 1ULL) != 0ULL) ? AtomicLoadAcquireU64(&d_entries[sl])
                                                           : prev;
                }
                if (static_cast<uint32_t>(cur >> 33u) == tag31) {
                    if (((cur >> 32u) & 1ULL) != 0ULL) {
                        if (*reinterpret_cast<const volatile uint64_t *>(&d_k0[sl]) == k0 &&
                            *reinterpret_cast<const volatile uint64_t *>(&d_k1[sl]) == k1) {
                            matched = static_cast<uint32_t>(sl);
                            break;
                        }
                    } else {
                        const uint32_t crow = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
                        uint64_t ck0 = 0ULL;
                        uint64_t ck1 = 0ULL;
                        LoadInlineFixed128Key(keys, crow, ck0, ck1);
                        if (ck0 == k0 && ck1 == k1) {
                            matched = static_cast<uint32_t>(sl);
                            break;
                        }
                    }
                }
                sl = (sl + 1ULL) & cap_mask;
            }
            if (matched == kEmptyRowId) {
                atomicOr(d_need_grow, 1u);
                aborted = true;
                break;
            }
            has_prev = true;
            prev_k0 = k0;
            prev_k1 = k1;
            prev_slot = matched;
        }
        if (d_row_slots_or_null != nullptr) {
            d_row_slots_or_null[i] = matched;
        }
        if (rp.cstar_mask != 0u) ++prev_cstar_run;
        if (rp.num_coal >= 1u) {
            RegCoalAccumSlot<kValXform ? 1 : 0>(aggs.aggs[rp.coal_idx[0]], s0, r, &vlen_seg_hint);
        }
        if (rp.direct_mask != 0u) {
            FusedMultiCombAccumDirectMask<kValXform ? 1 : 0>(
                aggs, slot_soa, rp.direct_mask, s_comb_slot, s_comb_pool, s_agg_off, comb_on,
                matched, r, &vlen_seg_hint);
        }
    }

    if (!aborted && has_prev) {
        FusedMultiCombFlushRegSingle(aggs, slot_soa, rp, s_comb_slot, s_comb_pool, s_agg_off,
                                     comb_on, prev_slot, prev_cstar_run, s0);
    }
    FusedMultiCombFlushToSoa(aggs, slot_soa, s_comb_slot, s_comb_pool, s_agg_off, comb_on,
                             d_need_grow);
}

__global__ void LocalCompactInline64MultiAggKernel(
    GaggAggSet aggs, const uint64_t *d_inline_keys, const uint32_t *d_inline_rep,
    AggSoaSet slot_soa, uint64_t cap, uint32_t *d_slot_gid_or_null, uint32_t *d_rep_rows,
    AggSoaSet dst_soa, uint32_t *d_cursor) {
    __shared__ uint32_t s_scan[kBlockThreads];
    __shared__ uint32_t s_chunk[17];
    __shared__ uint32_t s_base;
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t base = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; base < cap;
         base += block_stride) {
        const uint64_t sl = base + tid;
        const bool active = (sl < cap) && (d_inline_keys[sl] != kEmptyInlineKey);
        const uint32_t g = BlockCompactAlloc256(active ? 1u : 0u, d_cursor, s_scan, s_chunk, s_base);
        if (active) {
            if (d_slot_gid_or_null != nullptr) d_slot_gid_or_null[sl] = g;
            d_rep_rows[g] = d_inline_rep[sl];
            CopySoaSlotToGroup(aggs, slot_soa, static_cast<uint32_t>(sl), dst_soa, g);
        }
    }
    if (blockIdx.x == 0u && tid == 0u) {
        const uint32_t srep = d_inline_rep[cap];
        if (srep != kEmptyRowId) {
            const uint32_t g = atomicAdd(d_cursor, 1u);
            if (d_slot_gid_or_null != nullptr) d_slot_gid_or_null[cap] = g;
            d_rep_rows[g] = srep;
            CopySoaSlotToGroup(aggs, slot_soa, static_cast<uint32_t>(cap), dst_soa, g);
        }
    }
}

__global__ void LocalCompactSlotsMultiAggKernel(
    GaggAggSet aggs, const uint64_t *d_entries, AggSoaSet slot_soa, uint64_t cap,
    uint32_t *d_slot_gid_or_null, uint32_t *d_rep_rows, AggSoaSet dst_soa, uint32_t *d_cursor) {
    __shared__ uint32_t s_scan[kBlockThreads];
    __shared__ uint32_t s_chunk[17];
    __shared__ uint32_t s_base;
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t base = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; base < cap;
         base += block_stride) {
        const uint64_t sl = base + tid;
        const uint64_t ent = (sl < cap) ? d_entries[sl] : kEmptyEntryU64;
        const bool active = (sl < cap) && (ent != kEmptyEntryU64);
        const uint32_t g = BlockCompactAlloc256(active ? 1u : 0u, d_cursor, s_scan, s_chunk, s_base);
        if (active) {
            if (d_slot_gid_or_null != nullptr) d_slot_gid_or_null[sl] = g;
            d_rep_rows[g] = static_cast<uint32_t>(ent & 0xFFFFFFFFULL);
            CopySoaSlotToGroup(aggs, slot_soa, static_cast<uint32_t>(sl), dst_soa, g);
        }
    }
}

__launch_bounds__(256)
__global__ void LocalAggregateRowsKernel(GaggAggSet aggs, const uint32_t *d_row_ids_or_null,
                                         const uint32_t *d_row_slots, const uint32_t *d_slot_gid,
                                         uint64_t num_rows, uint64_t num_groups, AggSoaSet soa) {
    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);

    // High-group bypass (> 4096 groups): skip the 256-slot SMEM table completely and use
    // barrier-free 1-entry per-thread register coalescing + direct inline typed atomics.
    if (num_groups > static_cast<uint64_t>(kAggCombMaxGroups)) {
        const RegCoalPlan rp = MakeRegCoalPlan(aggs);
        VNativePrefCursor vn_pref_cur{};
        uint32_t prev_gid = kInvalidGroupId;
        uint64_t prev_cstar_run = 0ULL;
        RegCoalSlot s0{};
        RegCoalSlot s1{};
        uint32_t vlen_seg_hint = 0xFFFFFFFFu;

        for (uint64_t i = row_begin + threadIdx.x; i < row_end; i += kBlockThreads) {
            const uint32_t sl = d_row_slots[i];
            if (sl == kEmptyRowId) continue;
            const uint32_t r =
                d_row_ids_or_null ? d_row_ids_or_null[i] : static_cast<uint32_t>(i);
            const uint32_t gid = d_slot_gid[sl];
            if (gid != prev_gid) {
                if (prev_gid != kInvalidGroupId) {
                    RegCoalFlushToSoa(aggs, soa, rp, prev_gid, prev_cstar_run, s0, s1);
                }
                prev_gid = gid;
            }
            if (rp.cstar_mask != 0u) ++prev_cstar_run;
            if (rp.num_coal >= 1u) {
                RegCoalAccumSlot<2>(aggs.aggs[rp.coal_idx[0]], s0, r, &vlen_seg_hint);
            }
            if (rp.num_coal >= 2u) {
                RegCoalAccumSlot<2>(aggs.aggs[rp.coal_idx[1]], s1, r, &vlen_seg_hint);
            }
            if (rp.direct_mask != 0u) {
                uint32_t m = rp.direct_mask;
                while (m != 0u) {
                    const uint32_t a = static_cast<uint32_t>(__ffs(static_cast<int>(m)) - 1);
                    AtomicAccumulateSingleAggToSoa(aggs.aggs[a], soa.ptrs[a], gid, r);
                    m &= (m - 1u);
                }
            }
            if (rp.has_varchar_mm != 0u) {
                AccumulateVarcharMmWithCursor(aggs, soa, rp.first_vn_mm_agg, gid, r, vn_pref_cur);
            }
        }
        if (prev_gid != kInvalidGroupId) {
            RegCoalFlushToSoa(aggs, soa, rp, prev_gid, prev_cstar_run, s0, s1);
        }
        return;
    }

    __shared__ uint32_t s_gid[kAggCombMaxSlots];
    __shared__ SmemWord64 s_pool[kAggCombPoolWords];
    __shared__ uint16_t s_agg_off[TQEX_GROUPED_AGG_MAX_AGGS];
    __shared__ uint32_t s_miss_cnt;
    const uint32_t comb_slots = SmemCombSetup(aggs, s_gid, s_pool, s_agg_off, false);
    if (threadIdx.x == 0u) s_miss_cnt = 0u;
    __syncthreads();

    uint32_t tile_idx = 0u;
    for (uint64_t base = row_begin; base < row_end; base += kBlockThreads, ++tile_idx) {
        const uint64_t i = base + threadIdx.x;
        if (i < row_end) {
            const uint32_t sl = d_row_slots[i];
            if (sl != kEmptyRowId) {
                const uint32_t r =
                    d_row_ids_or_null ? d_row_ids_or_null[i] : static_cast<uint32_t>(i);
                const uint32_t gid = d_slot_gid[sl];
                if (!SmemCombAccumulateRow(aggs, soa, s_gid, s_pool, s_agg_off, comb_slots, gid, r,
                                           false)) {
                    if ((threadIdx.x & 7u) == 0u) atomicAdd(&s_miss_cnt, 1u);
                }
            }
        }
        if (comb_slots != 0u && (tile_idx & 15u) == 15u) {
            __syncthreads();
            if (s_miss_cnt >= kAggCombResetMissThresh) {
                SmemCombFlushToSoaNoSync(aggs, soa, s_gid, s_pool, s_agg_off, comb_slots, false);
                __syncthreads();
                SmemCombResetNoSync(aggs, s_gid, s_pool, s_agg_off, comb_slots, false);
                if (threadIdx.x == 0u) s_miss_cnt = 0u;
                __syncthreads();
            }
        }
    }
    SmemCombFlushToSoa(aggs, soa, s_gid, s_pool, s_agg_off, comb_slots, false);
}

__global__ void LocalVariancePass2Kernel(GaggAggSet aggs, const uint32_t *d_row_ids_or_null,
                                         const uint32_t *d_row_gids, uint64_t num_rows,
                                         AggSoaSet soa) {
    __shared__ uint32_t s_gid[kAggCombMaxSlots];
    __shared__ SmemWord64 s_pool[kAggCombPoolWords];
    __shared__ uint16_t s_var_off[TQEX_GROUPED_AGG_MAX_AGGS];
    const uint32_t comb_slots = SmemVar2Setup(aggs, s_gid, s_pool, s_var_off);

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);

    for (uint64_t i = row_begin + threadIdx.x; i < row_end; i += kBlockThreads) {
        const uint32_t gid = d_row_gids[i];
        if (gid == kInvalidGroupId) continue;
        const uint32_t r = d_row_ids_or_null ? d_row_ids_or_null[i] : static_cast<uint32_t>(i);
        SmemVar2AccumulateRow(aggs, soa, s_gid, s_pool, s_var_off, comb_slots, gid, r);
    }
    SmemVar2FlushToSoa(aggs, soa, s_gid, s_pool, s_var_off, comb_slots);
}

__global__ void LocalMapSlotsToGidsKernel(const uint32_t *d_row_slots, const uint32_t *d_slot_gid,
                                          uint64_t num_rows, uint32_t *d_row_gids) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < num_rows;
         i += stride) {
        const uint32_t sl = d_row_slots[i];
        d_row_gids[i] = (sl == kEmptyRowId) ? kInvalidGroupId : d_slot_gid[sl];
    }
}

// ---------------------------------------------------------------------------
// Variant A8: 2-Path Exact Unordered LIMIT Kernels
// ---------------------------------------------------------------------------

__global__ void A8EarlyStopDiscoverKernel(GaggKeySet keys, const uint64_t *global_filter,
                                          const uint32_t *d_active_rows_or_null, uint64_t start_row,
                                          uint64_t tile_len, uint32_t target, uint64_t *d_entries,
                                          uint64_t cap_mask, uint32_t *d_found_cnt) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < tile_len;
         i += stride) {
        if (AtomicLoadU32(d_found_cnt) >= target) return;
        const uint64_t idx = start_row + i;
        const uint64_t r = d_active_rows_or_null ? static_cast<uint64_t>(d_active_rows_or_null[idx]) : idx;
        if (global_filter != nullptr && !RowIsValid(global_filter, r)) continue;
        const uint64_t h64 = HashKeyTuple(keys, r);
        const uint32_t tag = static_cast<uint32_t>(h64 >> 32u);
        const uint64_t desired = (static_cast<uint64_t>(tag) << 32u) | static_cast<uint64_t>(r);
        for (uint64_t step = 0ULL; step <= cap_mask; ++step) {
            const uint64_t sl = (h64 + step) & cap_mask;
            uint64_t cur = AtomicLoadU64(&d_entries[sl]);
            if (cur == kEmptyEntryU64) {
                if (AtomicLoadU32(d_found_cnt) >= target) return;
                const uint64_t prev = AtomicCasU64(&d_entries[sl], kEmptyEntryU64, desired);
                if (prev == kEmptyEntryU64) {
                    atomicAdd(d_found_cnt, 1u);
                    break;
                }
                cur = prev;
            }
            const uint32_t ctag = static_cast<uint32_t>(cur >> 32u);
            const uint32_t crow = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
            if (ctag == tag && KeyTuplesEqual(keys, crow, r)) break;
        }
    }
}

__global__ void A8BuildReadOnlyProbeKernel(GaggKeySet keys, const uint32_t *d_kept_reps,
                                           uint64_t num_kept, uint64_t *d_ro_entries,
                                           uint32_t *d_ro_gid, uint64_t cap_mask) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t g = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; g < num_kept;
         g += stride) {
        const uint32_t r = d_kept_reps[g];
        const uint64_t h64 = HashKeyTuple(keys, r);
        const uint32_t tag = static_cast<uint32_t>(h64 >> 32u);
        const uint64_t desired = (static_cast<uint64_t>(tag) << 32u) | static_cast<uint64_t>(r);
        for (uint64_t step = 0ULL; step <= cap_mask; ++step) {
            const uint64_t sl = (h64 + step) & cap_mask;
            const uint64_t prev = AtomicCasU64(&d_ro_entries[sl], kEmptyEntryU64, desired);
            if (prev == kEmptyEntryU64) {
                d_ro_gid[sl] = static_cast<uint32_t>(g);
                break;
            }
        }
    }
}

__global__ void A8ProbeAndAggregateKernel(GaggKeySet keys, GaggAggSet aggs,
                                          const uint32_t *d_active_rows_or_null, uint64_t num_rows,
                                          const uint64_t *d_ro_entries, const uint32_t *d_ro_gid,
                                          uint64_t cap_mask, AggSoaSet soa,
                                          uint32_t *d_row_gids_or_null) {
    __shared__ uint32_t s_gid[kAggCombMaxSlots];
    __shared__ SmemWord64 s_pool[kAggCombPoolWords];
    __shared__ uint16_t s_agg_off[TQEX_GROUPED_AGG_MAX_AGGS];
    const uint32_t comb_slots = SmemCombSetup(aggs, s_gid, s_pool, s_agg_off);

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);
    VNativeSegCursor seg_cur{};

    for (uint64_t i = row_begin + threadIdx.x; i < row_end; i += kBlockThreads) {
        const uint64_t r = d_active_rows_or_null ? static_cast<uint64_t>(d_active_rows_or_null[i]) : i;
        if (aggs.global_filter != nullptr && !RowIsValid(aggs.global_filter, r)) {
            if (d_row_gids_or_null) d_row_gids_or_null[i] = kInvalidGroupId;
            continue;
        }
        const uint64_t h64 = FastHashKeyWithCursor(keys, r, seg_cur);
        const uint32_t tag = static_cast<uint32_t>(h64 >> 32u);
        uint32_t matched_gid = kInvalidGroupId;
        for (uint64_t step = 0ULL; step <= cap_mask; ++step) {
            const uint64_t sl = (h64 + step) & cap_mask;
            const uint64_t cur = d_ro_entries[sl];
            if (cur == kEmptyEntryU64) break;
            const uint32_t ctag = static_cast<uint32_t>(cur >> 32u);
            const uint32_t crow = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
            if (ctag == tag && KeyTuplesEqual(keys, crow, r)) {
                matched_gid = d_ro_gid[sl];
                break;
            }
        }
        if (d_row_gids_or_null) d_row_gids_or_null[i] = matched_gid;
        if (matched_gid != kInvalidGroupId) {
            (void)SmemCombAccumulateRow(aggs, soa, s_gid, s_pool, s_agg_off, comb_slots,
                                        matched_gid, static_cast<uint32_t>(r));
        }
    }
    SmemCombFlushToSoa(aggs, soa, s_gid, s_pool, s_agg_off, comb_slots);
}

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
#if defined(TQEX_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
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
#if defined(TQEX_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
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
#if defined(TQEX_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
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
#if defined(TQEX_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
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
int32_t ComputeDeferredTopKInline64Distinct(
    hipStream_t stream, uint8_t *h_meta, uint8_t *d_sc_stage, size_t d_sc_stage_cap,
    const GaggResolvedContext &ctx, bool key_pair32, const uint64_t *d_global_filter,
    const uint32_t *d_row_ids_or_null, uint64_t num_rows, const uint32_t *d_sel_gids,
    const uint32_t *d_win_reps, uint64_t sel_groups, bool scatter_into_old_soa,
    AggSoaSet &dst_soa, ScratchBudgetTracker &tracker) {
    if (sel_groups == 0ULL) return TQEX_GAGG_OK;
    if (sel_groups > 256ULL) return TQEX_GAGG_ERR_INVALID_ARG;
    if (num_rows == 0ULL) {
        if (!scatter_into_old_soa) {
            for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
                if (ctx.aggs.aggs[a].agg_op != TQEX_GAGG_OP_COUNT_DISTINCT) continue;
                if (HipFail(hipMemsetAsync(dst_soa.ptrs[a].u64_a, 0,
                                           static_cast<size_t>(sel_groups) * sizeof(uint64_t),
                                           stream))) {
                    return TQEX_GAGG_ERR_KERNEL_LAUNCH;
                }
            }
        }
        return TQEX_GAGG_OK;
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
            return TQEX_GAGG_ERR_DEVICE_ALLOC;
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
        if (ad.agg_op != TQEX_GAGG_OP_COUNT_DISTINCT) continue;
        uint64_t *dst_cnt =
            scatter_into_old_soa ? d_def_cnt.As<uint64_t>() : dst_soa.ptrs[a].u64_a;
        const bool direct_u64 =
            (ad.val_col.has_nulls == 0u) &&
            (ad.val_col.dtype == TQEX_TCR_I64 || ad.val_col.dtype == TQEX_TCR_U64) &&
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
                    return TQEX_GAGG_ERR_KERNEL_LAUNCH;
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
                    return TQEX_GAGG_ERR_KERNEL_LAUNCH;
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
                            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
                        }
                        bool parts_ok = true;
                        for (uint32_t pid = 0u; pid < num_parts; ++pid) {
                            if (HipFail(hipMemsetAsync(d_entries.ptr, 0xFF, need_b, stream)) ||
                                HipFail(hipMemsetAsync(d_ctrl.ptr, 0, sizeof(uint32_t) * 2u,
                                                       stream))) {
                                return TQEX_GAGG_ERR_KERNEL_LAUNCH;
                            }
                            sync_guard.Arm(stream);
                            launch_topk_distinct(true, ht_cap, std::min<uint64_t>(ht_cap, 512ULL),
                                                 num_parts - 1u, pid);
                            uint32_t pgrow = 0u;
                            if (HipFail(hipGetLastError()) ||
                                HipFail(hipMemcpyAsync(h_meta, d_ctrl.ptr, sizeof(uint32_t),
                                                       hipMemcpyDeviceToHost, stream)) ||
                                !SyncStream(stream)) {
                                return TQEX_GAGG_ERR_KERNEL_LAUNCH;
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
            if (!ensure_compacted_fallback()) return TQEX_GAGG_ERR_DEVICE_ALLOC;
            const int32_t drc = ComputeCountDistinctForGroups(
                stream, h_meta, ad, nullptr, comp_win_rows > 0u ? d_comp_rows.As<uint32_t>() : nullptr,
                comp_win_rows > 0u ? d_comp_gids.As<uint32_t>() : nullptr,
                static_cast<uint64_t>(comp_win_rows), sel_groups, dst_cnt, tracker);
            if (drc != TQEX_GAGG_OK) return drc;
        }

        if (scatter_into_old_soa) {
            A7ScatterU64ByGidsKernel<<<std::max<uint32_t>(1u, GridBlocksFor(sel_groups)),
                                       kBlockThreads, 0, stream>>>(
                d_def_cnt.As<uint64_t>(), d_sel_gids, sel_groups, dst_soa.ptrs[a].u64_a);
            if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            sync_guard.Arm(stream);
            any_scatter_pending = true;
        }
    }
    if (any_scatter_pending) {
        if (!SyncStream(stream)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
    sync_guard.Disarm();
    return TQEX_GAGG_OK;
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
    if (sel_groups == 0ULL || num_rows == 0ULL) return TQEX_GAGG_OK;

    // If no groups were pruned (sel_groups == old_total_groups) and writing into old SoA, compute
    // directly with zero remap overhead.
    if (scatter_into_old_soa && sel_groups == old_total_groups) {
        for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
            if (ctx.aggs.aggs[a].agg_op != TQEX_GAGG_OP_COUNT_DISTINCT) continue;
            const int32_t drc = ComputeCountDistinctForGroups(
                stream, h_meta, ctx.aggs.aggs[a], d_global_filter, d_row_ids_or_null, d_row_gids,
                num_rows, old_total_groups, dst_soa.ptrs[a].u64_a, tracker);
            if (drc != TQEX_GAGG_OK) return drc;
        }
        return TQEX_GAGG_OK;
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
        if (!scatter_into_old_soa) return TQEX_GAGG_ERR_DEVICE_ALLOC;
        for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
            if (ctx.aggs.aggs[a].agg_op != TQEX_GAGG_OP_COUNT_DISTINCT) continue;
            const int32_t drc = ComputeCountDistinctForGroups(
                stream, h_meta, ctx.aggs.aggs[a], d_global_filter, d_row_ids_or_null, d_row_gids,
                num_rows, old_total_groups, dst_soa.ptrs[a].u64_a, tracker);
            if (drc != TQEX_GAGG_OK) return drc;
        }
        return TQEX_GAGG_OK;
    }

    uint64_t *d_win_cnt_ptr = nullptr;
    if (d_sc_stage != nullptr && d_sc_stage_cap >= sizeof(uint64_t)) {
        d_win_cnt_ptr = reinterpret_cast<uint64_t *>(d_sc_stage);
    } else {
        if (!d_win_cnt_buf.Alloc(sizeof(uint64_t), &tracker)) return TQEX_GAGG_ERR_DEVICE_ALLOC;
        d_win_cnt_ptr = d_win_cnt_buf.As<uint64_t>();
    }

    if (HipFail(hipMemsetAsync(d_old_to_new.ptr, 0xFF, lut_bytes, stream)) ||
        HipFail(hipMemsetAsync(d_win_cnt_ptr, 0, sizeof(uint64_t), stream))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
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
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
    sync_guard.Disarm();
    std::memcpy(&win_rows, h_meta, sizeof(uint64_t));
    d_old_to_new.Reset();
    d_win_cnt_buf.Reset();
    if (win_rows == 0ULL) return TQEX_GAGG_OK;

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
            return TQEX_GAGG_ERR_DEVICE_ALLOC;
        }
    }

    bool any_scatter_pending = false;
    for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
        if (ctx.aggs.aggs[a].agg_op != TQEX_GAGG_OP_COUNT_DISTINCT) continue;
        uint64_t *dst_cnt =
            scatter_into_old_soa ? d_def_cnt.As<uint64_t>() : dst_soa.ptrs[a].u64_a;
        const int32_t drc = ComputeCountDistinctForGroups(
            stream, h_meta, ctx.aggs.aggs[a], d_global_filter, use_row_ids, use_row_gids,
            use_num_rows, sel_groups, dst_cnt, tracker);
        if (drc != TQEX_GAGG_OK) return drc;
        if (scatter_into_old_soa) {
            A7ScatterU64ByGidsKernel<<<std::max<uint32_t>(1u, GridBlocksFor(sel_groups)),
                                       kBlockThreads, 0, stream>>>(
                d_def_cnt.As<uint64_t>(), d_sel_gids, sel_groups, dst_soa.ptrs[a].u64_a);
            if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            sync_guard.Arm(stream);
            any_scatter_pending = true;
        }
    }
    if (any_scatter_pending) {
        if (!SyncStream(stream)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
    sync_guard.Disarm();
    return TQEX_GAGG_OK;
}

// Fast zero-`d_row_slots` direct fixed64 COUNT(DISTINCT) over inline64 group keys:
// resolves each row's dense group ID directly via L2-resident (d_inline_keys, d_slot_gid),
// eliminating the 384 MiB d_row_slots/d_row_gids buffer and LocalMapSlotsToGidsKernel.
// Returns TQEX_GAGG_OK on exact completion, or TQEX_GAGG_ERR_UNSUPPORTED to fall back to
// on-demand d_row_gids materialization + ComputeCountDistinctForGroups.
int32_t TryComputeDistinctDirectFixed64InlineKey(
    hipStream_t stream, uint8_t *h_meta, const GaggAggDesc &agg, const uint64_t *d_global_filter,
    const uint32_t *d_row_ids_or_null, const InlineKeyGidLookup &inline_lk, uint64_t num_rows,
    uint64_t num_groups, uint64_t *d_distinct_counts_out, ScratchBudgetTracker &tracker) {
    if (agg.distinct_tier_hint == TQEX_GAGG_DISTINCT_SORT_DEDUP || num_groups <= 1ULL ||
        num_groups > 65536ULL || num_rows < 65536ULL || num_rows >= 0xFFFFFFFFULL ||
        agg.val_col.dtype == TQEX_TCR_I128 || agg.val_transform != TQEX_GAGG_VAL_IDENTITY ||
        agg.val_col.is_flex_varchar != 0u || agg.val_col.data == nullptr ||
        !IsFixed64EncodableDType(agg.val_col.dtype) || CanPackDistinctValAsU32(agg.val_col)) {
        return TQEX_GAGG_ERR_UNSUPPORTED;
    }

    uint64_t max_ht_bytes = 0ULL;
    const uint64_t total_b = tqex_hw::GetGpuDeviceProfile(-1).total_vram_bytes;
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
        return TQEX_GAGG_ERR_UNSUPPORTED;
    }

    DeviceBuf d_entries;
    const uint32_t dgrid = std::min<uint32_t>(
        kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(num_rows)));
    const bool direct_u64 =
        (agg.val_col.has_nulls == 0u) &&
        (agg.val_col.dtype == TQEX_TCR_I64 || agg.val_col.dtype == TQEX_TCR_U64) &&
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
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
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
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        std::memcpy(&grow, h_meta, sizeof(uint32_t));
        if (grow == 0u) return TQEX_GAGG_OK;
        if (is_last_try) {
            for (uint32_t num_parts : {2u, 4u}) {
                if (HipFail(hipMemsetAsync(d_distinct_counts_out, 0,
                                           static_cast<size_t>(num_groups) * sizeof(uint64_t),
                                           stream))) {
                    return TQEX_GAGG_ERR_KERNEL_LAUNCH;
                }
                bool parts_ok = true;
                for (uint32_t pid = 0u; pid < num_parts; ++pid) {
                    if (HipFail(hipMemsetAsync(d_entries.ptr, 0xFF,
                                               static_cast<size_t>(ht_cap) * kSlotBytes, stream)) ||
                        HipFail(hipMemsetAsync(d_ctrl.ptr, 0, sizeof(uint32_t) * 2u, stream))) {
                        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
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
                        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
                    }
                    std::memcpy(&pgrow, h_meta, sizeof(uint32_t));
                    if (pgrow != 0u) {
                        parts_ok = false;
                        break;
                    }
                }
                if (parts_ok) return TQEX_GAGG_OK;
            }
            break;
        }
        d_entries.Reset();
        const uint64_t next_cap = ht_cap << 1u;
        if (next_cap <= ht_cap) break;
        ht_cap = next_cap;
    }
    return TQEX_GAGG_ERR_UNSUPPORTED;
}

// Helper: Runs exact hash aggregation on a row subset (or full table) for A7.
int32_t AggregateRowsIntoSoa(hipStream_t stream, uint8_t *h_meta, const GaggResolvedContext &ctx,
                             const uint32_t *d_row_ids_or_null, uint64_t num_rows,
                             const uint64_t *global_filter_or_null, uint64_t expected_ndv,
                             uint64_t &out_groups, DeviceBuf &d_rep_rows_out,
                             DeviceBuf &d_soa_buf_out, AggSoaSet &soa_out,
                             ScratchBudgetTracker &tracker,
                             DeviceBuf *d_row_gids_out = nullptr,
                             std::vector<DeviceBuf> *deferred_free_or_null = nullptr,
                             bool skip_distinct = false) {
    out_groups = 0ULL;
    if (d_row_gids_out != nullptr) d_row_gids_out->Reset();
    if (num_rows == 0ULL) return TQEX_GAGG_OK;

    bool use_fused_cstar = IsPureFusedCountStar(ctx.aggs) && (d_row_gids_out == nullptr);
    bool inline_pair32 = false;
    bool use_inline64 = CanUseInlineFixed64Key(ctx.keys, inline_pair32);
    bool use_inline128 = !use_inline64 && CanUseInlineFixed2Key128(ctx.keys);
    bool fused_ma_has_vmm = false;
    bool use_fused_multi_agg =
        !use_fused_cstar && (use_inline64 || use_inline128) &&
        CanUseFusedInlineMultiAgg(ctx.aggs, fused_ma_has_vmm) &&
        !(use_inline128 && fused_ma_has_vmm);
    const bool ma_write_slots =
        (ctx.has_any_distinct && !skip_distinct) || (d_row_gids_out != nullptr);
    bool skip_row_slots_inline64_distinct = false;
    if (use_inline64 && !use_fused_cstar && d_row_gids_out == nullptr && !ctx.has_any_var &&
        ctx.has_any_distinct && !skip_distinct && num_rows >= 65536ULL &&
        num_rows < 0xFFFFFFFFULL && (use_fused_multi_agg || !HasAnyNonDistinctAgg(ctx.aggs))) {
        bool all_direct_fixed64 = true;
        for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
            const GaggAggDesc &ad = ctx.aggs.aggs[a];
            if (ad.agg_op != TQEX_GAGG_OP_COUNT_DISTINCT) continue;
            if (ad.distinct_tier_hint == TQEX_GAGG_DISTINCT_SORT_DEDUP ||
                ad.val_col.dtype == TQEX_TCR_I128 ||
                ad.val_transform != TQEX_GAGG_VAL_IDENTITY ||
                ad.val_col.is_flex_varchar != 0u || ad.val_col.data == nullptr ||
                !IsFixed64EncodableDType(ad.val_col.dtype) ||
                CanPackDistinctValAsU32(ad.val_col)) {
                all_direct_fixed64 = false;
                break;
            }
        }
        skip_row_slots_inline64_distinct = all_direct_fixed64;
    }

    DeviceBuf d_row_slots;
    DeviceBuf d_flags;
    if (!d_flags.Alloc(sizeof(uint32_t) * 2u, &tracker)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }
    const bool need_row_slots_init =
        !skip_row_slots_inline64_distinct &&
        ((!use_fused_cstar && !use_fused_multi_agg) || (use_fused_multi_agg && ma_write_slots));
    if (need_row_slots_init) {
        if (!d_row_slots.Alloc(static_cast<size_t>(num_rows) * sizeof(uint32_t), &tracker)) {
            return TQEX_GAGG_ERR_DEVICE_ALLOC;
        }
    }

    const uint64_t init_slot_bytes =
        use_inline64 ? (sizeof(uint64_t) + sizeof(uint32_t) + (use_fused_cstar ? sizeof(uint64_t) : 0u))
                     : (use_inline128 ? (3u * sizeof(uint64_t) + (use_fused_cstar ? sizeof(uint64_t) : 0u))
                                      : (sizeof(uint64_t) + (use_fused_cstar ? sizeof(uint64_t) : 0u)));

    const uint64_t init_ndv = (expected_ndv > 0ULL) ? std::min<uint64_t>(expected_ndv, num_rows)
                                                    : std::min<uint64_t>(num_rows, 65536ULL);
    uint64_t ht_cap = NextPow2(std::max<uint64_t>(64ULL, init_ndv * 2ULL));
    if (tracker.budget_bytes > 0ULL && tracker.budget_bytes > tracker.current_bytes) {
        const uint64_t max_init_cap =
            ((tracker.budget_bytes - tracker.current_bytes) / 2ULL) / init_slot_bytes;
        while (ht_cap > 64ULL && ht_cap > max_init_cap) ht_cap >>= 1u;
    } else if (tracker.budget_bytes == 0ULL) {
        const uint64_t total_b = CachedDeviceTotalVramBytes();
        if (total_b > 0ULL) {
            const uint64_t max_init_cap = (total_b / 8ULL) / init_slot_bytes;
            while (ht_cap > 64ULL && ht_cap > max_init_cap) ht_cap >>= 1u;
        }
    }
    const uint64_t max_ht = NextPow2(std::max<uint64_t>(128ULL, num_rows * 4ULL));
    DeviceBuf d_entries;
    DeviceBuf d_k0;
    DeviceBuf d_k1;
    DeviceBuf d_inline_keys;
    DeviceBuf d_inline_rep;
    DeviceBuf d_slot_cnt;
    DeviceBuf d_slot_soa_buf;
    AggSoaSet slot_soa{};
    uint32_t ng = 0u;
    const uint32_t igrid =
        std::min<uint32_t>(kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(num_rows)));
    for (;;) {
        if (use_inline64) {
            const size_t per_slot = sizeof(uint64_t) + sizeof(uint32_t) +
                                    (use_fused_cstar ? sizeof(uint64_t) : sizeof(uint32_t));
            if (ht_cap >= 0xFFFFFFFFULL) {
                use_inline64 = false;
            } else if (tracker.budget_bytes > 0ULL) {
                size_t need_inline = 0u;
                if (!CheckedMul(static_cast<size_t>(ht_cap), per_slot, need_inline) ||
                    !tracker.CanReserve(need_inline + 65536u)) {
                    use_inline64 = false;
                }
            }
            if (use_inline64) {
                if (!d_inline_keys.Alloc(static_cast<size_t>(ht_cap) * sizeof(uint64_t), &tracker) ||
                    !d_inline_rep.Alloc(static_cast<size_t>(ht_cap + 1ULL) * sizeof(uint32_t),
                                        &tracker)) {
                    d_inline_keys.Reset();
                    d_inline_rep.Reset();
                    use_inline64 = false;
                }
            }
        }
        if (!use_inline64 && skip_row_slots_inline64_distinct) {
            skip_row_slots_inline64_distinct = false;
            if (!d_row_slots.ptr &&
                !d_row_slots.Alloc(static_cast<size_t>(num_rows) * sizeof(uint32_t), &tracker)) {
                return TQEX_GAGG_ERR_DEVICE_ALLOC;
            }
        }
        if (!use_inline64 && use_inline128) {
            const size_t per_slot = 3u * sizeof(uint64_t) +
                                    (use_fused_cstar ? sizeof(uint64_t) : sizeof(uint32_t));
            size_t need_128 = 0u;
            if (ht_cap >= 0xFFFFFFFFULL ||
                !CheckedMul(static_cast<size_t>(ht_cap), per_slot, need_128)) {
                use_inline128 = false;
            } else if (tracker.budget_bytes > 0ULL) {
                if (!tracker.CanReserve(need_128 + 65536u)) use_inline128 = false;
            } else if (need_128 > (64ULL << 20)) {
                const uint64_t total_b = CachedDeviceTotalVramBytes();
                if (total_b > 0ULL && static_cast<uint64_t>(need_128) > total_b / 6ULL) {
                    use_inline128 = false;
                }
            }
            if (use_inline128) {
                if (!d_entries.Alloc(static_cast<size_t>(ht_cap) * sizeof(uint64_t), &tracker) ||
                    !d_k0.Alloc(static_cast<size_t>(ht_cap) * sizeof(uint64_t), &tracker) ||
                    !d_k1.Alloc(static_cast<size_t>(ht_cap) * sizeof(uint64_t), &tracker)) {
                    d_entries.Reset();
                    d_k0.Reset();
                    d_k1.Reset();
                    use_inline128 = false;
                }
            }
        }
        if (!use_inline64 && !use_inline128) {
            if (!d_entries.Alloc(static_cast<size_t>(ht_cap) * sizeof(uint64_t), &tracker)) {
                return TQEX_GAGG_ERR_DEVICE_ALLOC;
            }
        }
        if (use_fused_multi_agg) {
            bool ma_ok = (use_inline64 || (use_inline128 && !fused_ma_has_vmm)) &&
                         (ht_cap <= kFusedMultiAggMaxCap);
            const uint64_t slot_soa_slots = use_inline64 ? (ht_cap + 1ULL) : ht_cap;
            const size_t slot_soa_bytes =
                ma_ok ? EstimateAggSoaBytes(ctx.aggs, slot_soa_slots, /*alloc_welford=*/false,
                                            /*skip_distinct=*/true)
                      : 0u;
            if (ma_ok && static_cast<uint64_t>(slot_soa_bytes) > kFusedMultiAggMaxSoaBytes) {
                ma_ok = false;
            }
            if (ma_ok && tracker.budget_bytes > 0ULL) {
                if (!tracker.CanReserve(static_cast<uint64_t>(slot_soa_bytes) + 65536ULL)) {
                    ma_ok = false;
                }
            } else if (ma_ok && slot_soa_bytes > (64ULL << 20)) {
                const uint64_t total_b = CachedDeviceTotalVramBytes();
                if (total_b > 0ULL && static_cast<uint64_t>(slot_soa_bytes) > total_b / 8ULL) {
                    ma_ok = false;
                }
            }
            if (ma_ok && d_slot_soa_buf.Alloc(slot_soa_bytes, &tracker)) {
                BumpAlloc sba(d_slot_soa_buf.As<uint8_t>(), d_slot_soa_buf.bytes);
                if (!AllocAndInitAggSoa(ctx.aggs, slot_soa_slots, sba, stream, slot_soa,
                                        /*alloc_welford=*/false, /*skip_distinct=*/true)) {
                    d_slot_soa_buf.Reset();
                    ma_ok = false;
                }
            } else {
                d_slot_soa_buf.Reset();
                ma_ok = false;
            }
            if (!ma_ok) {
                use_fused_multi_agg = false;
                if (HasAnyNonDistinctAgg(ctx.aggs)) {
                    skip_row_slots_inline64_distinct = false;
                }
                if (!skip_row_slots_inline64_distinct && !d_row_slots.ptr &&
                    !d_row_slots.Alloc(static_cast<size_t>(num_rows) * sizeof(uint32_t), &tracker)) {
                    return TQEX_GAGG_ERR_DEVICE_ALLOC;
                }
            }
        }
        if (use_fused_cstar) {
            const size_t cnt_slots = static_cast<size_t>(use_inline64 ? (ht_cap + 1ULL) : ht_cap);
            if (!d_slot_cnt.Alloc(cnt_slots * sizeof(uint64_t), &tracker)) {
                use_fused_cstar = false;
                if (!d_row_slots.ptr &&
                    !d_row_slots.Alloc(static_cast<size_t>(num_rows) * sizeof(uint32_t), &tracker)) {
                    return TQEX_GAGG_ERR_DEVICE_ALLOC;
                }
            }
        }
        auto *flags = d_flags.As<uint32_t>();
        const uint64_t max_probe = (ht_cap >= max_ht) ? ht_cap : std::min<uint64_t>(ht_cap, 256ULL);
        if (use_fused_cstar) {
            const size_t cnt_slots = static_cast<size_t>(use_inline64 ? (ht_cap + 1ULL) : ht_cap);
            if (HipFail(hipMemsetAsync(d_slot_cnt.ptr, 0, cnt_slots * sizeof(uint64_t), stream))) {
                return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            }
        }
        if (use_inline64) {
            if (HipFail(hipMemsetAsync(d_inline_keys.ptr, 0xFF,
                                       static_cast<size_t>(ht_cap) * sizeof(uint64_t), stream)) ||
                HipFail(hipMemsetAsync(d_inline_rep.As<uint32_t>() + ht_cap, 0xFF, sizeof(uint32_t),
                                       stream)) ||
                HipFail(hipMemsetAsync(d_flags.ptr, 0, sizeof(uint32_t) * 2u, stream))) {
                return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            }
            if (use_fused_multi_agg) {
                uint32_t *d_rs_ptr = ma_write_slots ? d_row_slots.As<uint32_t>() : nullptr;
                const bool has_vx = HasAnyValTransform(ctx.aggs);
                if (fused_ma_has_vmm) {
                    LocalInsertInline64MultiAggVarcharKernel<<<igrid, kBlockThreads, 0, stream>>>(
                        ctx.keys, ctx.aggs, global_filter_or_null, d_row_ids_or_null, num_rows,
                        d_inline_keys.As<uint64_t>(), d_inline_rep.As<uint32_t>(), slot_soa, ht_cap,
                        max_probe, d_rs_ptr, &flags[0], inline_pair32 ? 1u : 0u);
                } else {
                    const uint32_t comb_wps =
                        LocalCombTotalWords(ctx.aggs, num_rows <= kLocalMultiNarrowMaxRows);
                    auto launch_local_ma = [&](auto p32_tag, auto vx_tag) {
                        constexpr bool kP32 = decltype(p32_tag)::value;
                        constexpr bool kVx = decltype(vx_tag)::value;
                        if (comb_wps > 0u && comb_wps * 512u <= kLocalMultiCombPoolWords) {
                            LocalInsertInline64MultiAggKernel<kP32, kVx, 512u>
                                <<<igrid, kBlockThreads, 0, stream>>>(
                                    ctx.keys, ctx.aggs, global_filter_or_null, d_row_ids_or_null,
                                    num_rows, d_inline_keys.As<uint64_t>(),
                                    d_inline_rep.As<uint32_t>(), slot_soa, ht_cap, max_probe,
                                    d_rs_ptr, &flags[0]);
                        } else if (comb_wps > 0u && comb_wps * 256u <= kLocalMultiCombPoolWords) {
                            LocalInsertInline64MultiAggKernel<kP32, kVx, 256u>
                                <<<igrid, kBlockThreads, 0, stream>>>(
                                    ctx.keys, ctx.aggs, global_filter_or_null, d_row_ids_or_null,
                                    num_rows, d_inline_keys.As<uint64_t>(),
                                    d_inline_rep.As<uint32_t>(), slot_soa, ht_cap, max_probe,
                                    d_rs_ptr, &flags[0]);
                        } else {
                            LocalInsertInline64MultiAggKernel<kP32, kVx, 128u>
                                <<<igrid, kBlockThreads, 0, stream>>>(
                                    ctx.keys, ctx.aggs, global_filter_or_null, d_row_ids_or_null,
                                    num_rows, d_inline_keys.As<uint64_t>(),
                                    d_inline_rep.As<uint32_t>(), slot_soa, ht_cap, max_probe,
                                    d_rs_ptr, &flags[0]);
                        }
                    };
                    if (inline_pair32) {
                        if (has_vx) launch_local_ma(std::true_type{}, std::true_type{});
                        else launch_local_ma(std::true_type{}, std::false_type{});
                    } else {
                        if (has_vx) launch_local_ma(std::false_type{}, std::true_type{});
                        else launch_local_ma(std::false_type{}, std::false_type{});
                    }
                }
            } else if (use_fused_cstar) {
                if (inline_pair32) {
                    LocalInsertInline64Kernel<true, true><<<igrid, kBlockThreads, 0, stream>>>(
                        ctx.keys, global_filter_or_null, d_row_ids_or_null, num_rows,
                        d_inline_keys.As<uint64_t>(), d_inline_rep.As<uint32_t>(),
                        d_slot_cnt.As<uint64_t>(), ht_cap, max_probe, nullptr, &flags[0]);
                } else {
                    LocalInsertInline64Kernel<false, true><<<igrid, kBlockThreads, 0, stream>>>(
                        ctx.keys, global_filter_or_null, d_row_ids_or_null, num_rows,
                        d_inline_keys.As<uint64_t>(), d_inline_rep.As<uint32_t>(),
                        d_slot_cnt.As<uint64_t>(), ht_cap, max_probe, nullptr, &flags[0]);
                }
            } else if (inline_pair32) {
                LocalInsertInline64Kernel<true, false><<<igrid, kBlockThreads, 0, stream>>>(
                    ctx.keys, global_filter_or_null, d_row_ids_or_null, num_rows,
                    d_inline_keys.As<uint64_t>(), d_inline_rep.As<uint32_t>(), nullptr, ht_cap,
                    max_probe, d_row_slots.As<uint32_t>(), &flags[0]);
            } else {
                LocalInsertInline64Kernel<false, false><<<igrid, kBlockThreads, 0, stream>>>(
                    ctx.keys, global_filter_or_null, d_row_ids_or_null, num_rows,
                    d_inline_keys.As<uint64_t>(), d_inline_rep.As<uint32_t>(), nullptr, ht_cap,
                    max_probe, d_row_slots.As<uint32_t>(), &flags[0]);
            }
            LocalCountOccupiedInline64Kernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)),
                                               kBlockThreads, 0, stream>>>(
                d_inline_keys.As<uint64_t>(), d_inline_rep.As<uint32_t>(), ht_cap, &flags[1]);
        } else if (use_inline128) {
            if (HipFail(hipMemsetAsync(d_entries.ptr, 0xFF,
                                       static_cast<size_t>(ht_cap) * sizeof(uint64_t), stream)) ||
                HipFail(hipMemsetAsync(d_flags.ptr, 0, sizeof(uint32_t) * 2u, stream))) {
                return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            }
            if (use_fused_multi_agg) {
                if (HasAnyValTransform(ctx.aggs)) {
                    LocalInsertInline128MultiAggKernel<true><<<igrid, kBlockThreads, 0, stream>>>(
                        ctx.keys, ctx.aggs, global_filter_or_null, d_row_ids_or_null, num_rows,
                        d_entries.As<uint64_t>(), d_k0.As<uint64_t>(), d_k1.As<uint64_t>(),
                        slot_soa, ht_cap - 1ULL, max_probe,
                        ma_write_slots ? d_row_slots.As<uint32_t>() : nullptr, &flags[0]);
                } else {
                    LocalInsertInline128MultiAggKernel<false><<<igrid, kBlockThreads, 0, stream>>>(
                        ctx.keys, ctx.aggs, global_filter_or_null, d_row_ids_or_null, num_rows,
                        d_entries.As<uint64_t>(), d_k0.As<uint64_t>(), d_k1.As<uint64_t>(),
                        slot_soa, ht_cap - 1ULL, max_probe,
                        ma_write_slots ? d_row_slots.As<uint32_t>() : nullptr, &flags[0]);
                }
            } else if (use_fused_cstar) {
                LocalInsertInline128Kernel<true><<<igrid, kBlockThreads, 0, stream>>>(
                    ctx.keys, global_filter_or_null, d_row_ids_or_null, num_rows,
                    d_entries.As<uint64_t>(), d_k0.As<uint64_t>(), d_k1.As<uint64_t>(),
                    d_slot_cnt.As<uint64_t>(), ht_cap - 1ULL, max_probe, nullptr, &flags[0]);
            } else {
                LocalInsertInline128Kernel<false><<<igrid, kBlockThreads, 0, stream>>>(
                    ctx.keys, global_filter_or_null, d_row_ids_or_null, num_rows,
                    d_entries.As<uint64_t>(), d_k0.As<uint64_t>(), d_k1.As<uint64_t>(), nullptr,
                    ht_cap - 1ULL, max_probe, d_row_slots.As<uint32_t>(), &flags[0]);
            }
            LocalCountOccupiedKernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)), kBlockThreads,
                                       0, stream>>>(d_entries.As<uint64_t>(), ht_cap, &flags[1]);
        } else {
            if (HipFail(hipMemsetAsync(d_entries.ptr, 0xFF,
                                       static_cast<size_t>(ht_cap) * sizeof(uint64_t), stream)) ||
                HipFail(hipMemsetAsync(d_flags.ptr, 0, sizeof(uint32_t) * 2u, stream))) {
                return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            }
            if (use_fused_cstar) {
                LocalInsertRowsKernel<true><<<igrid, kBlockThreads, 0, stream>>>(
                    ctx.keys, global_filter_or_null, d_row_ids_or_null, num_rows,
                    d_entries.As<uint64_t>(), d_slot_cnt.As<uint64_t>(), ht_cap - 1ULL, max_probe,
                    nullptr, &flags[0]);
            } else {
                LocalInsertRowsKernel<false><<<igrid, kBlockThreads, 0, stream>>>(
                    ctx.keys, global_filter_or_null, d_row_ids_or_null, num_rows,
                    d_entries.As<uint64_t>(), nullptr, ht_cap - 1ULL, max_probe,
                    d_row_slots.As<uint32_t>(), &flags[0]);
            }
            LocalCountOccupiedKernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)), kBlockThreads,
                                       0, stream>>>(d_entries.As<uint64_t>(), ht_cap, &flags[1]);
        }
        uint32_t h_f[2] = {0u, 0u};
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(h_meta, flags, sizeof(uint32_t) * 2u, hipMemcpyDeviceToHost,
                                   stream)) ||
            !SyncStream(stream)) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        std::memcpy(h_f, h_meta, sizeof(h_f));
        if (h_f[0] != 0u) {
            d_entries.Reset();
            d_k0.Reset();
            d_k1.Reset();
            d_inline_keys.Reset();
            d_inline_rep.Reset();
            d_slot_cnt.Reset();
            d_slot_soa_buf.Reset();
            const uint64_t grow_shift = (ht_cap * 4ULL <= max_ht && ht_cap < num_rows) ? 2u : 1u;
            ht_cap <<= grow_shift;
            if (ht_cap > max_ht) return TQEX_GAGG_ERR_OVERFLOW;
            continue;
        }
        ng = h_f[1];
        break;
    }

    out_groups = ng;
    if (ng == 0u) return TQEX_GAGG_OK;

    if (!d_rep_rows_out.Alloc(static_cast<size_t>(ng) * sizeof(uint32_t), &tracker)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }
    const size_t soa_bytes = EstimateAggSoaBytes(ctx.aggs, ng, /*alloc_welford=*/false);
    if (!d_soa_buf_out.Alloc(soa_bytes, &tracker)) return TQEX_GAGG_ERR_DEVICE_ALLOC;
    BumpAlloc ba(d_soa_buf_out.As<uint8_t>(), d_soa_buf_out.bytes);
    if (!AllocAndInitAggSoa(ctx.aggs, ng, ba, stream, soa_out, /*alloc_welford=*/false)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }

    DeviceBuf d_slot_gid;
    StreamSyncGuard stream_guard;
    auto *flags = d_flags.As<uint32_t>();
    if (HipFail(hipMemsetAsync(flags, 0, sizeof(uint32_t) * 2u, stream))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
    stream_guard.Arm(stream);
    const bool eager_free = (tracker.budget_bytes > 0ULL);
    auto finish_agg_return = [&]() -> int32_t {
        if (deferred_free_or_null != nullptr && !eager_free) {
            auto defer_buf = [&](DeviceBuf &b) {
                if (b.ptr != nullptr) deferred_free_or_null->push_back(std::move(b));
            };
            defer_buf(d_slot_gid);
            defer_buf(d_slot_soa_buf);
            defer_buf(d_slot_cnt);
            defer_buf(d_inline_rep);
            defer_buf(d_inline_keys);
            defer_buf(d_k1);
            defer_buf(d_k0);
            defer_buf(d_entries);
            defer_buf(d_flags);
            defer_buf(d_row_slots);
            stream_guard.Disarm();
            return TQEX_GAGG_OK;
        }
        if (!SyncStream(stream)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        stream_guard.Disarm();
        return TQEX_GAGG_OK;
    };

    auto run_inline64_distinct_all = [&]() -> int32_t {
        InlineKeyGidLookup lk{};
        lk.keys = ctx.keys;
        lk.d_inline_keys = d_inline_keys.As<uint64_t>();
        lk.d_slot_gid = d_slot_gid.As<uint32_t>();
        lk.ht_cap = ht_cap;
        lk.pair32 = inline_pair32 ? 1u : 0u;
        bool gids_materialized = false;
        for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
            if (ctx.aggs.aggs[a].agg_op != TQEX_GAGG_OP_COUNT_DISTINCT) continue;
            if (ng == 1u) {
                const int32_t drc = ComputeCountDistinctForGroups(
                    stream, h_meta, ctx.aggs.aggs[a], global_filter_or_null, d_row_ids_or_null,
                    nullptr, num_rows, ng, soa_out.ptrs[a].u64_a, tracker);
                if (drc != TQEX_GAGG_OK) return drc;
                continue;
            }
            if (!gids_materialized) {
                const int32_t irc = TryComputeDistinctDirectFixed64InlineKey(
                    stream, h_meta, ctx.aggs.aggs[a], global_filter_or_null, d_row_ids_or_null, lk,
                    num_rows, ng, soa_out.ptrs[a].u64_a, tracker);
                if (irc == TQEX_GAGG_OK) continue;
                if (irc != TQEX_GAGG_ERR_UNSUPPORTED) return irc;
                if (!d_row_slots.Alloc(static_cast<size_t>(num_rows) * sizeof(uint32_t),
                                       &tracker)) {
                    return TQEX_GAGG_ERR_DEVICE_ALLOC;
                }
                const uint32_t mgrid = std::min<uint32_t>(
                    kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(num_rows)));
                MaterializeInlineKeyGidsKernel<<<mgrid, kBlockThreads, 0, stream>>>(
                    lk, global_filter_or_null, d_row_ids_or_null, num_rows,
                    d_row_slots.As<uint32_t>());
                if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
                stream_guard.Arm(stream);
                gids_materialized = true;
                if (eager_free) {
                    if (!SyncStream(stream)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
                    stream_guard.Disarm();
                    d_inline_keys.Reset();
                    d_slot_gid.Reset();
                }
            }
            const int32_t drc = ComputeCountDistinctForGroups(
                stream, h_meta, ctx.aggs.aggs[a], global_filter_or_null, d_row_ids_or_null,
                d_row_slots.As<uint32_t>(), num_rows, ng, soa_out.ptrs[a].u64_a, tracker);
            if (drc != TQEX_GAGG_OK) return drc;
        }
        return TQEX_GAGG_OK;
    };

    if (use_fused_multi_agg) {
        if (ctx.has_any_var) {
            const int32_t vrc =
                use_inline64
                    ? LaunchInline64VarPass2(stream, ctx.keys, ctx.aggs, global_filter_or_null,
                                             d_row_ids_or_null, num_rows,
                                             d_inline_keys.As<uint64_t>(), ht_cap, slot_soa)
                    : LaunchInline128VarPass2(stream, ctx.keys, ctx.aggs, global_filter_or_null,
                                              d_row_ids_or_null, num_rows,
                                              d_entries.As<uint64_t>(), d_k0.As<uint64_t>(),
                                              d_k1.As<uint64_t>(), ht_cap, slot_soa);
            if (vrc != TQEX_GAGG_OK) return vrc;
        }
        if (ma_write_slots) {
            const size_t slot_gid_count =
                static_cast<size_t>(use_inline64 ? (ht_cap + 1ULL) : ht_cap);
            if (!d_slot_gid.Alloc(slot_gid_count * sizeof(uint32_t), &tracker)) {
                return TQEX_GAGG_ERR_DEVICE_ALLOC;
            }
            if (skip_row_slots_inline64_distinct &&
                HipFail(hipMemsetAsync(d_slot_gid.ptr, 0xFF, slot_gid_count * sizeof(uint32_t),
                                       stream))) {
                return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            }
        }
        uint32_t *d_sg_ptr = ma_write_slots ? d_slot_gid.As<uint32_t>() : nullptr;
        if (use_inline64) {
            LocalCompactInline64MultiAggKernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)),
                                                 kBlockThreads, 0, stream>>>(
                ctx.aggs, d_inline_keys.As<uint64_t>(), d_inline_rep.As<uint32_t>(), slot_soa,
                ht_cap, d_sg_ptr, d_rep_rows_out.As<uint32_t>(), soa_out, &flags[1]);
        } else {
            LocalCompactSlotsMultiAggKernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)),
                                              kBlockThreads, 0, stream>>>(
                ctx.aggs, d_entries.As<uint64_t>(), slot_soa, ht_cap, d_sg_ptr,
                d_rep_rows_out.As<uint32_t>(), soa_out, &flags[1]);
        }
        if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        if (ma_write_slots) {
            if (skip_row_slots_inline64_distinct) {
                if (eager_free) {
                    if (!SyncStream(stream)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
                    stream_guard.Disarm();
                    d_inline_rep.Reset();
                    d_slot_soa_buf.Reset();
                }
                const int32_t drc = run_inline64_distinct_all();
                if (drc != TQEX_GAGG_OK) return drc;
                return finish_agg_return();
            }
            if (eager_free) {
                if (!SyncStream(stream)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
                stream_guard.Disarm();
                d_inline_keys.Reset();
                d_inline_rep.Reset();
                d_entries.Reset();
                d_k0.Reset();
                d_k1.Reset();
                d_slot_soa_buf.Reset();
            }
            const uint32_t rgrid = std::max<uint32_t>(1u, GridBlocksFor(num_rows));
            LocalMapSlotsToGidsKernel<<<rgrid, kBlockThreads, 0, stream>>>(
                d_row_slots.As<uint32_t>(), d_slot_gid.As<uint32_t>(), num_rows,
                d_row_slots.As<uint32_t>());
            if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            stream_guard.Arm(stream);
            if (eager_free) {
                if (!SyncStream(stream)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
                stream_guard.Disarm();
                d_slot_gid.Reset();
            }
            if (ctx.has_any_distinct && !skip_distinct) {
                for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
                    if (ctx.aggs.aggs[a].agg_op != TQEX_GAGG_OP_COUNT_DISTINCT) continue;
                    const int32_t drc = ComputeCountDistinctForGroups(
                        stream, h_meta, ctx.aggs.aggs[a], global_filter_or_null, d_row_ids_or_null,
                        d_row_slots.As<uint32_t>(), num_rows, ng, soa_out.ptrs[a].u64_a, tracker);
                    if (drc != TQEX_GAGG_OK) return drc;
                }
            }
            if (d_row_gids_out != nullptr) {
                *d_row_gids_out = std::move(d_row_slots);
            }
        }
        return finish_agg_return();
    }

    if (use_fused_cstar) {
        if (use_inline64) {
            LocalCompactInline64WithCountKernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)),
                                                  kBlockThreads, 0, stream>>>(
                d_inline_keys.As<uint64_t>(), d_inline_rep.As<uint32_t>(),
                d_slot_cnt.As<uint64_t>(), ht_cap, d_rep_rows_out.As<uint32_t>(),
                soa_out.ptrs[0].u64_a, &flags[1]);
        } else {
            LocalCompactSlotsWithCountKernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)),
                                               kBlockThreads, 0, stream>>>(
                d_entries.As<uint64_t>(), d_slot_cnt.As<uint64_t>(), ht_cap,
                d_rep_rows_out.As<uint32_t>(), soa_out.ptrs[0].u64_a, &flags[1]);
        }
        if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        return finish_agg_return();
    }

    const size_t slot_gid_count = static_cast<size_t>(use_inline64 ? (ht_cap + 1ULL) : ht_cap);
    if (!d_slot_gid.Alloc(slot_gid_count * sizeof(uint32_t), &tracker)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }
    if (skip_row_slots_inline64_distinct &&
        HipFail(hipMemsetAsync(d_slot_gid.ptr, 0xFF, slot_gid_count * sizeof(uint32_t), stream))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
    if (use_inline64) {
        LocalCompactInline64SlotsKernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)),
                                          kBlockThreads, 0, stream>>>(
            d_inline_keys.As<uint64_t>(), d_inline_rep.As<uint32_t>(), ht_cap,
            d_slot_gid.As<uint32_t>(), d_rep_rows_out.As<uint32_t>(), &flags[1]);
        if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        if (skip_row_slots_inline64_distinct) {
            if (eager_free) {
                if (!SyncStream(stream)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
                stream_guard.Disarm();
                d_inline_rep.Reset();
            }
            const int32_t drc = run_inline64_distinct_all();
            if (drc != TQEX_GAGG_OK) return drc;
            return finish_agg_return();
        }
        if (eager_free) {
            if (!SyncStream(stream)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            stream_guard.Disarm();
            d_inline_keys.Reset();
            d_inline_rep.Reset();
        }
    } else {
        LocalCompactSlotsKernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)), kBlockThreads, 0,
                                  stream>>>(d_entries.As<uint64_t>(), ht_cap,
                                            d_slot_gid.As<uint32_t>(),
                                            d_rep_rows_out.As<uint32_t>(), &flags[1]);
        if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        if (eager_free) {
            if (!SyncStream(stream)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            stream_guard.Disarm();
            d_entries.Reset();
            d_k0.Reset();
            d_k1.Reset();
        }
    }

    const uint32_t rgrid = std::max<uint32_t>(1u, GridBlocksFor(num_rows));
    const uint32_t agrid = std::min<uint32_t>(kAggCombMaxBlocks, rgrid);
    if (HasAnyNonDistinctAgg(ctx.aggs)) {
        LocalAggregateRowsKernel<<<agrid, kBlockThreads, 0, stream>>>(
            ctx.aggs, d_row_ids_or_null, d_row_slots.As<uint32_t>(), d_slot_gid.As<uint32_t>(),
            num_rows, ng, soa_out);
        if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        stream_guard.Arm(stream);
    }

    if (ctx.has_any_var || ctx.has_any_distinct || d_row_gids_out != nullptr) {
        LocalMapSlotsToGidsKernel<<<rgrid, kBlockThreads, 0, stream>>>(
            d_row_slots.As<uint32_t>(), d_slot_gid.As<uint32_t>(), num_rows,
            d_row_slots.As<uint32_t>());
        if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        stream_guard.Arm(stream);
        if (eager_free) {
            if (!SyncStream(stream)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            stream_guard.Disarm();
            d_slot_gid.Reset();
        }
        if (ctx.has_any_var) {
            LocalVariancePass2Kernel<<<agrid, kBlockThreads, 0, stream>>>(
                ctx.aggs, d_row_ids_or_null, d_row_slots.As<uint32_t>(), num_rows, soa_out);
            if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            stream_guard.Arm(stream);
        }
        if (ctx.has_any_distinct && !skip_distinct) {
            for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
                if (ctx.aggs.aggs[a].agg_op != TQEX_GAGG_OP_COUNT_DISTINCT) continue;
                const int32_t drc = ComputeCountDistinctForGroups(
                    stream, h_meta, ctx.aggs.aggs[a], global_filter_or_null, d_row_ids_or_null,
                    d_row_slots.As<uint32_t>(), num_rows, ng, soa_out.ptrs[a].u64_a, tracker);
                if (drc != TQEX_GAGG_OK) return drc;
            }
        }
        if (d_row_gids_out != nullptr) {
            *d_row_gids_out = std::move(d_row_slots);
        }
    }
    return finish_agg_return();
}

} // namespace

// ---------------------------------------------------------------------------
// 3-Tier COUNT(DISTINCT) Orchestrator
// ---------------------------------------------------------------------------

int32_t ComputeCountDistinctForGroups(hipStream_t stream, uint8_t *h_meta, const GaggAggDesc &agg,
                                      const uint64_t *d_global_filter,
                                      const uint32_t *d_row_ids_or_null,
                                      const uint32_t *d_row_gids, uint64_t num_rows,
                                      uint64_t num_groups, uint64_t *d_distinct_counts_out,
                                      ScratchBudgetTracker &tracker) {
    if (num_groups == 0ULL) return TQEX_GAGG_OK;
    if (HipFail(hipMemsetAsync(d_distinct_counts_out, 0,
                               static_cast<size_t>(num_groups) * sizeof(uint64_t), stream))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
    if (num_rows == 0ULL) return TQEX_GAGG_OK;

    const int32_t hint = agg.distinct_tier_hint;
    const bool is_int_or_bool =
        IsIntegerDType(agg.val_col.dtype) || agg.val_col.dtype == TQEX_TCR_BOOL ||
        agg.val_col.val_transform != TQEX_GAGG_VAL_IDENTITY;

    // Tier 0: Single-group LocalDict-only COUNT(DISTINCT) over weighted dictionary entries of an
    // all-LocalDict COL_VARCHAR_NATIVE_COMP column (avoids scanning 100M rows when ~1-2M entries!).
    if (num_groups == 1ULL && d_global_filter == nullptr && d_row_ids_or_null == nullptr &&
        d_row_gids == nullptr && agg.has_filter == 0u &&
        agg.val_transform == TQEX_GAGG_VAL_IDENTITY && hint != TQEX_GAGG_DISTINCT_SORT_DEDUP &&
        agg.val_col.is_flex_varchar == 1u && agg.host_vnative != nullptr &&
        agg.host_vnative->d_local_weights != nullptr && agg.host_vnative->num_segs > 0u &&
        agg.host_vnative->h_segs.size() == agg.host_vnative->num_segs &&
        agg.host_vnative->total_rows == num_rows) {
        const auto *vn = agg.host_vnative;
        bool all_ld = true;
        uint64_t total_entries = 0ULL;
        std::vector<uint32_t> h_ld_prefix;
        h_ld_prefix.reserve(static_cast<size_t>(vn->num_segs) + 1u);
        h_ld_prefix.push_back(0u);
        for (uint32_t s = 0u; s < vn->num_segs; ++s) {
            const auto &seg = vn->h_segs[s];
            if (seg.encoding != tqex_gpu_store::TQEX_VNATIVE_SEG_LOCAL_DICT) {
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
                return TQEX_GAGG_OK;
            }
            uint64_t max_ld_bytes = 0ULL;
            if (tracker.budget_bytes > 0ULL) {
                max_ld_bytes = (tracker.budget_bytes > tracker.current_bytes)
                                   ? ((tracker.budget_bytes - tracker.current_bytes) * 3ULL) / 4ULL
                                   : 0ULL;
            } else {
                const uint64_t total_b = tqex_hw::GetGpuDeviceProfile(-1).total_vram_bytes;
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
                const auto vn_view = tqex_gpu_store_internal::MakeVNativeColView(*vn);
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
                        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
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
                        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
                    }
                    std::memcpy(&grow, h_meta, sizeof(uint32_t));
                    if (grow == 0u) return TQEX_GAGG_OK;
                    d_entries.Reset();
                    if (is_last) break;
                    ht_cap <<= 1u;
                }
                d_entries.Reset();
                if (HipFail(hipMemsetAsync(d_distinct_counts_out, 0, sizeof(uint64_t), stream))) {
                    return TQEX_GAGG_ERR_KERNEL_LAUNCH;
                }
            }
        }
    }

    // Tier 0b: Filtered (G == 1) & Small-G (2 <= G <= 64) LocalDict active-entry dedup.
    if (num_groups <= 64ULL && agg.val_col.is_flex_varchar == 1u && agg.host_vnative != nullptr &&
        agg.val_transform == TQEX_GAGG_VAL_IDENTITY && hint != TQEX_GAGG_DISTINCT_SORT_DEDUP) {
        bool ld_done = false;
        const int32_t ld_rc = TryRunLocalDictBitsetDistinct(
            stream, h_meta, agg, d_global_filter, d_row_ids_or_null, d_row_gids, num_rows,
            num_groups, d_distinct_counts_out, tracker, ld_done);
        if (ld_rc != TQEX_GAGG_OK || ld_done) return ld_rc;
    }

    // Tier 1: Universal Small-Domain Bitmask (64-bit / 256-bit) & General Dense Bitset
    // Skip wasted domain scan in AUTO mode only on compressed 8-byte integer columns
    // (fixed_width == 8 is already proven wider than 32-bit by the column store).
    const bool skip_auto_bitset_domain =
        (hint == TQEX_GAGG_DISTINCT_AUTO) && (num_rows >= 65536ULL) &&
        (agg.val_col.fixed_width == 8u);
    if (is_int_or_bool && !skip_auto_bitset_domain &&
        (hint == TQEX_GAGG_DISTINCT_BITSET || hint == TQEX_GAGG_DISTINCT_AUTO)) {
        DeviceBuf d_dom;
        if (!d_dom.Alloc(sizeof(uint64_t) * 2u + sizeof(uint32_t), &tracker)) {
            return TQEX_GAGG_ERR_DEVICE_ALLOC;
        }
        auto *d_min = d_dom.As<uint64_t>();
        auto *d_max = d_min + 1u;
        auto *d_any = reinterpret_cast<uint32_t *>(d_min + 2u);
        if (HipFail(hipMemsetAsync(d_min, 0xFF, sizeof(uint64_t), stream)) ||
            HipFail(hipMemsetAsync(d_max, 0x00, sizeof(uint64_t) + sizeof(uint32_t), stream))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        const uint32_t grid = std::min<uint32_t>(1024u, std::max<uint32_t>(1u, GridBlocksFor(num_rows)));
        DistinctFindIntDomainKernel<<<grid, kBlockThreads, 0, stream>>>(
            agg, d_global_filter, d_row_ids_or_null, d_row_gids, num_rows, d_min, d_max, d_any);
        struct DomOut {
            uint64_t min_ord;
            uint64_t max_ord;
            uint32_t has_any;
        };
        DomOut h_dom{};
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(h_meta, d_min, sizeof(uint64_t) * 2u + sizeof(uint32_t),
                                   hipMemcpyDeviceToHost, stream)) ||
            !SyncStream(stream)) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        std::memcpy(&h_dom.min_ord, h_meta, sizeof(uint64_t));
        std::memcpy(&h_dom.max_ord, h_meta + sizeof(uint64_t), sizeof(uint64_t));
        std::memcpy(&h_dom.has_any, h_meta + sizeof(uint64_t) * 2u, sizeof(uint32_t));
        if (h_dom.has_any == 0u) return TQEX_GAGG_OK;
        d_dom.Reset();

        const uint64_t diff = h_dom.max_ord - h_dom.min_ord;
        // Universal 64-bit (span <= 63) & 256-bit (span <= 255) coalesced atomicOr bitmask paths:
        // handles arbitrary group counts (including tens of millions of groups) in 1 coalesced scan
        // + 1 __popcll finalize without radix partitioning or hash tables.
        if (diff <= 255ULL && num_groups <= static_cast<uint64_t>(kInvalidGroupId)) {
            const auto &prof = tqex_hw::GetGpuDeviceProfile(-1);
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
                (agg.val_transform == TQEX_GAGG_VAL_IDENTITY &&
                 agg.val_col.val_transform == TQEX_GAGG_VAL_IDENTITY &&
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
                            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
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
                            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
                        }
                        dmask_guard.Disarm();
                        return TQEX_GAGG_OK;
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
                            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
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
                            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
                        }
                        dmask_guard.Disarm();
                        return TQEX_GAGG_OK;
                    }
                }
            }
        }

        const uint64_t max_dom = (hint == TQEX_GAGG_DISTINCT_BITSET) ? 262144ULL : 16384ULL;
        const uint64_t max_bytes =
            (hint == TQEX_GAGG_DISTINCT_BITSET) ? (64ULL << 20) : (8ULL << 20);
        if (diff < max_dom) {
            const uint64_t domain = diff + 1ULL;
            const uint64_t wpg = (domain + 31ULL) >> 5u;
            size_t bit_bytes = 0u;
            if (CheckedMul(static_cast<size_t>(num_groups), static_cast<size_t>(wpg * 4ULL),
                           bit_bytes) &&
                bit_bytes <= max_bytes && tracker.CanReserve(bit_bytes)) {
                DeviceBuf d_bitset;
                if (d_bitset.Alloc(bit_bytes, &tracker)) {
                    if (HipFail(hipMemsetAsync(d_bitset.ptr, 0, bit_bytes, stream))) {
                        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
                    }
                    DistinctBitsetSetKernel<<<std::max<uint32_t>(1u, GridBlocksFor(num_rows)),
                                              kBlockThreads, 0, stream>>>(
                        agg, d_global_filter, d_row_ids_or_null, d_row_gids, num_rows,
                        h_dom.min_ord, wpg, d_bitset.As<uint32_t>());
                    DistinctBitsetPopcountKernel<<<std::max<uint32_t>(1u, GridBlocksFor(num_groups)),
                                                   kBlockThreads, 0, stream>>>(
                        d_bitset.As<uint32_t>(), num_groups, wpg, d_distinct_counts_out);
                    if (HipFail(hipGetLastError()) || !SyncStream(stream)) {
                        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
                    }
                    return TQEX_GAGG_OK;
                }
            }
        }
    }

    // Tier 1b: Global-Dictionary Bitset for COL_VARCHAR_DICT (O(1) code bitset, zero string reads!)
    if (agg.val_col.is_flex_varchar == 2u && agg.val_transform == TQEX_GAGG_VAL_IDENTITY &&
        hint != TQEX_GAGG_DISTINCT_SORT_DEDUP) {
        const uint64_t domain = agg.val_col.byte_count + 1ULL;
        const uint64_t wpg = (domain + 31ULL) >> 5u;
        size_t bit_bytes = 0u;
        if (CheckedMul(static_cast<size_t>(num_groups), static_cast<size_t>(wpg * 4ULL), bit_bytes) &&
            bit_bytes <= (64ULL << 20) && tracker.CanReserve(bit_bytes)) {
            DeviceBuf d_bitset;
            if (d_bitset.Alloc(bit_bytes, &tracker)) {
                if (HipFail(hipMemsetAsync(d_bitset.ptr, 0, bit_bytes, stream))) {
                    return TQEX_GAGG_ERR_KERNEL_LAUNCH;
                }
                DistinctDictBitsetSetKernel<<<std::max<uint32_t>(1u, GridBlocksFor(num_rows)),
                                              kBlockThreads, 0, stream>>>(
                    agg, d_global_filter, d_row_ids_or_null, d_row_gids, num_rows, wpg,
                    d_bitset.As<uint32_t>());
                DistinctBitsetPopcountKernel<<<std::max<uint32_t>(1u, GridBlocksFor(num_groups)),
                                               kBlockThreads, 0, stream>>>(
                    d_bitset.As<uint32_t>(), num_groups, wpg, d_distinct_counts_out);
                if (HipFail(hipGetLastError()) || !SyncStream(stream)) {
                    return TQEX_GAGG_ERR_KERNEL_LAUNCH;
                }
                return TQEX_GAGG_OK;
            }
        }
    }

    // Fast 1-pass L2/DRAM open-addressing hash-set distinct counter for small/medium group counts
    // (num_groups <= 65536). Overflow or G > 65536 / VARCHAR / I128 routes directly to our single-
    // scatter P-way L2-resident partitioned hash-distinct engine (zero aborted multi-scan loops).
    const bool many_groups = (num_groups > 65536ULL);
    if (hint != TQEX_GAGG_DISTINCT_SORT_DEDUP && !many_groups &&
        num_rows >= 65536ULL && num_rows < 0xFFFFFFFFULL &&
        agg.val_col.dtype != TQEX_TCR_I128 &&
        agg.val_transform == TQEX_GAGG_VAL_IDENTITY) {
        const bool is_fixed64_val =
            (agg.val_col.is_flex_varchar == 0u) && (agg.val_col.data != nullptr) &&
            IsFixed64EncodableDType(agg.val_col.dtype);
        const bool use_inline_single = (num_groups == 1ULL) && is_fixed64_val;
        const bool use_inline_pair32 =
            (num_groups > 1ULL) && CanPackDistinctValAsU32(agg.val_col);
        const bool use_direct_fixed64 =
            !use_inline_single && !use_inline_pair32 && is_fixed64_val;

        const auto &prof = tqex_hw::GetGpuDeviceProfile(-1);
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
        // declined Tier 0/0b (high-NDV / large dict) and route directly to Mode-3 partitioned.
        const bool skip_direct_varchar_scan =
            !is_fixed64_val && (num_rows >= 1000000ULL) &&
            ((agg.val_col.is_flex_varchar == 1u && agg.host_vnative != nullptr &&
              num_groups <= 64ULL) ||
             (capped_ht_bytes < (1ULL << 20)));
        const uint64_t vc_cap_floor =
            (num_rows >= 1000000ULL) ? std::min<uint64_t>(num_rows / 8ULL, 2097152ULL) : 4096ULL;
        const uint64_t init_target =
            is_fixed64_val
                ? std::max<uint64_t>(std::max<uint64_t>(4096ULL, num_rows / 4ULL), num_groups * 2ULL)
                : std::min<uint64_t>(capped_ht_bytes / slot_bytes,
                                     std::max<uint64_t>(vc_cap_floor, num_groups * 64ULL));
        uint64_t ht_cap = NextPow2(std::min<uint64_t>(init_target, 33554432ULL));
        while (ht_cap > 4096ULL &&
               (ht_cap * slot_bytes > capped_ht_bytes ||
                !tracker.CanReserve(ht_cap * slot_bytes + 4096ULL))) {
            ht_cap >>= 1u;
        }

        DeviceBuf d_ctrl;
        if (!skip_direct_varchar_scan && capped_ht_bytes >= ht_cap * slot_bytes &&
            tracker.CanReserve(ht_cap * slot_bytes + 4096ULL) &&
            d_ctrl.Alloc(sizeof(uint32_t) * 2u, &tracker)) {
            DeviceBuf d_entries;
            const uint32_t dgrid = std::min<uint32_t>(
                kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(num_rows)));
            const bool direct_u64 =
                (agg.val_col.has_nulls == 0u) &&
                (agg.val_col.dtype == TQEX_TCR_I64 || agg.val_col.dtype == TQEX_TCR_U64) &&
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
                    return TQEX_GAGG_ERR_KERNEL_LAUNCH;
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
                    return TQEX_GAGG_ERR_KERNEL_LAUNCH;
                }
                std::memcpy(&grow, h_meta, sizeof(uint32_t));
                if (grow == 0u) return TQEX_GAGG_OK;
                if (is_last_try) {
                    // For direct fixed64, reuse the pooled buffer across 2 (or 4) independent
                    // hash-bit partitions instead of spilling or allocating > pool cap.
                    if (use_direct_fixed64 && d_entries.ptr != nullptr) {
                        for (uint32_t num_parts : {2u, 4u}) {
                            if (HipFail(hipMemsetAsync(
                                    d_distinct_counts_out, 0,
                                    static_cast<size_t>(num_groups) * sizeof(uint64_t), stream))) {
                                return TQEX_GAGG_ERR_KERNEL_LAUNCH;
                            }
                            bool parts_ok = true;
                            for (uint32_t pid = 0u; pid < num_parts; ++pid) {
                                if (HipFail(hipMemsetAsync(d_entries.ptr, 0xFF,
                                                           static_cast<size_t>(ht_cap) * slot_bytes,
                                                           stream)) ||
                                    HipFail(hipMemsetAsync(d_ctrl.ptr, 0, sizeof(uint32_t) * 2u,
                                                           stream))) {
                                    return TQEX_GAGG_ERR_KERNEL_LAUNCH;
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
                                    return TQEX_GAGG_ERR_KERNEL_LAUNCH;
                                }
                                std::memcpy(&pgrow, h_meta, sizeof(uint32_t));
                                if (pgrow != 0u) {
                                    parts_ok = false;
                                    break;
                                }
                            }
                            if (parts_ok) return TQEX_GAGG_OK;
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
                return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            }
        }
    }

    if (hint != TQEX_GAGG_DISTINCT_SORT_DEDUP && num_rows >= 16384ULL) {
        bool done = false;
        const int32_t rc = TryPartitionedDistinct(
            stream, h_meta, agg, d_global_filter, d_row_ids_or_null, d_row_gids, num_rows,
            num_groups, d_distinct_counts_out, tracker, done);
        if (rc != TQEX_GAGG_OK || done) return rc;
    }
    DeviceBuf d_val_rows;
    DeviceBuf d_val_gids;
    DeviceBuf d_val_cnt;
    if (!d_val_rows.Alloc(static_cast<size_t>(num_rows) * sizeof(uint32_t), &tracker) ||
        !d_val_gids.Alloc(static_cast<size_t>(num_rows) * sizeof(uint32_t), &tracker) ||
        !d_val_cnt.Alloc(sizeof(uint32_t), &tracker)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }
    if (HipFail(hipMemsetAsync(d_val_cnt.ptr, 0, sizeof(uint32_t), stream))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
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
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
    std::memcpy(&vcnt, h_meta, sizeof(uint32_t));
    if (vcnt == 0u) return TQEX_GAGG_OK;

    const bool use_sort =
        (hint == TQEX_GAGG_DISTINCT_SORT_DEDUP) ||
        (hint == TQEX_GAGG_DISTINCT_AUTO && static_cast<uint64_t>(vcnt) > 2000000ULL);

    // Tier 2: Per-Group Lock-Free Composite Hash (GROUP_HASH)
    if (!use_sort) {
        uint64_t ht_cap = NextPow2(std::max<uint64_t>(64ULL, static_cast<uint64_t>(vcnt) * 2ULL));
        DeviceBuf d_entries;
        DeviceBuf d_grow;
        if (!d_grow.Alloc(sizeof(uint32_t), &tracker)) return TQEX_GAGG_ERR_DEVICE_ALLOC;
        for (;;) {
            if (!d_entries.Alloc(static_cast<size_t>(ht_cap) * sizeof(uint64_t), &tracker)) {
                return TQEX_GAGG_ERR_DEVICE_ALLOC;
            }
            if (HipFail(hipMemsetAsync(d_entries.ptr, 0xFF,
                                       static_cast<size_t>(ht_cap) * sizeof(uint64_t), stream)) ||
                HipFail(hipMemsetAsync(d_grow.ptr, 0, sizeof(uint32_t), stream)) ||
                HipFail(hipMemsetAsync(d_distinct_counts_out, 0,
                                       static_cast<size_t>(num_groups) * sizeof(uint64_t),
                                       stream))) {
                return TQEX_GAGG_ERR_KERNEL_LAUNCH;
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
                return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            }
            std::memcpy(&grow, h_meta, sizeof(uint32_t));
            if (grow == 0u) return TQEX_GAGG_OK;
            d_entries.Reset();
            ht_cap <<= 1u;
        }
    }

    // Tier 3: Composite (group_id, canonical_value) Sort-Dedup (SORT_DEDUP)
    const size_t vn = static_cast<size_t>(vcnt);
    DeviceBuf d_sorted_idx;
    if (!d_sorted_idx.Alloc(vn * sizeof(uint32_t), &tracker)) return TQEX_GAGG_ERR_DEVICE_ALLOC;
    const uint32_t vgrid = std::max<uint32_t>(1u, GridBlocksFor(vn));

    if (!IsRowIdMinMaxCol(agg.val_col)) {
        // Same stream: skip pass-2 RadixSortPairs on d_gid_mid completely when num_groups == 1.
        DeviceBuf d_ord_in, d_ord_out, d_idx_mid;
        size_t t1 = 0u, t2 = 0u;
        if (HipFail(tqex_tcr_prim::RadixSortPairs(
                nullptr, t1, static_cast<const uint64_t *>(nullptr),
                static_cast<uint64_t *>(nullptr), static_cast<const uint32_t *>(nullptr),
                static_cast<uint32_t *>(nullptr), vn, false, nullptr)) ||
            (num_groups > 1ULL &&
             HipFail(tqex_tcr_prim::RadixSortPairs(
                 nullptr, t2, static_cast<const uint32_t *>(nullptr),
                 static_cast<uint32_t *>(nullptr), static_cast<const uint32_t *>(nullptr),
                 static_cast<uint32_t *>(nullptr), vn, false, nullptr)))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        DeviceBuf d_tmp;
        if (!d_ord_in.Alloc(vn * sizeof(uint64_t), &tracker) ||
            !d_ord_out.Alloc(vn * sizeof(uint64_t), &tracker) ||
            !d_idx_mid.Alloc(vn * sizeof(uint32_t), &tracker) ||
            !d_tmp.Alloc(std::max<size_t>(kScratchAlign, std::max(t1, t2)), &tracker)) {
            return TQEX_GAGG_ERR_DEVICE_ALLOC;
        }
        if (num_groups == 1ULL) {
            DistinctExtractOrdKeysKernel<<<vgrid, kBlockThreads, 0, stream>>>(
                agg.val_col, d_val_rows.As<uint32_t>(), vn, d_ord_in.As<uint64_t>(),
                d_idx_mid.As<uint32_t>());
            size_t st1 = d_tmp.bytes;
            if (HipFail(tqex_tcr_prim::RadixSortPairs(
                    d_tmp.ptr, st1, d_ord_in.As<uint64_t>(), d_ord_out.As<uint64_t>(),
                    d_idx_mid.As<uint32_t>(), d_sorted_idx.As<uint32_t>(), vn, false, stream))) {
                return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            }
        } else {
            DistinctExtractOrdKeysKernel<<<vgrid, kBlockThreads, 0, stream>>>(
                agg.val_col, d_val_rows.As<uint32_t>(), vn, d_ord_in.As<uint64_t>(),
                d_sorted_idx.As<uint32_t>());
            size_t st1 = d_tmp.bytes;
            if (HipFail(tqex_tcr_prim::RadixSortPairs(
                    d_tmp.ptr, st1, d_ord_in.As<uint64_t>(), d_ord_out.As<uint64_t>(),
                    d_sorted_idx.As<uint32_t>(), d_idx_mid.As<uint32_t>(), vn, false, stream))) {
                return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            }
            GatherU32Kernel<<<vgrid, kBlockThreads, 0, stream>>>(
                d_val_gids.As<uint32_t>(), d_idx_mid.As<uint32_t>(), vn, d_ord_in.As<uint32_t>());
            size_t st2 = d_tmp.bytes;
            if (HipFail(tqex_tcr_prim::RadixSortPairs(
                    d_tmp.ptr, st2, d_ord_in.As<uint32_t>(), d_ord_out.As<uint32_t>(),
                    d_idx_mid.As<uint32_t>(), d_sorted_idx.As<uint32_t>(), vn, false, stream))) {
                return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            }
        }
    } else {
        // I128 / VARCHAR composite merge sort.
        FillArangeU32Kernel<<<vgrid, kBlockThreads, 0, stream>>>(d_sorted_idx.As<uint32_t>(), vn);
        DeviceBuf d_dummy;
        if (!d_dummy.Alloc(vn * sizeof(uint8_t), &tracker)) return TQEX_GAGG_ERR_DEVICE_ALLOC;
        DistinctCompositeLess cmp{agg.val_col, d_val_rows.As<uint32_t>(), d_val_gids.As<uint32_t>()};
        size_t tmp_b = 0u;
        if (HipFail(tqex_tcr_prim::MergeSortPairs(nullptr, tmp_b, d_sorted_idx.As<uint32_t>(),
                                                  d_dummy.As<uint8_t>(), vn, cmp, nullptr))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        DeviceBuf d_tmp;
        if (!d_tmp.Alloc(std::max<size_t>(kScratchAlign, tmp_b), &tracker)) {
            return TQEX_GAGG_ERR_DEVICE_ALLOC;
        }
        size_t exec_b = d_tmp.bytes;
        if (HipFail(tqex_tcr_prim::MergeSortPairs(d_tmp.ptr, exec_b, d_sorted_idx.As<uint32_t>(),
                                                  d_dummy.As<uint8_t>(), vn, cmp, stream))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
    }

    const uint32_t cgrid = std::min<uint32_t>(kInsertMaxBlocks, vgrid);
    DistinctCountSortedKernel<<<cgrid, kBlockThreads, 0, stream>>>(
        agg.val_col, d_val_rows.As<uint32_t>(), d_val_gids.As<uint32_t>(),
        d_sorted_idx.As<uint32_t>(), vn, num_groups, d_distinct_counts_out);
    if (HipFail(hipGetLastError()) || !SyncStream(stream)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    return TQEX_GAGG_OK;
}

// ---------------------------------------------------------------------------
// Variant A6: Sort + Base-257 / Canonical Total Order + Segment Reduction
// ---------------------------------------------------------------------------

int32_t RunA6SortRadix257(const GaggResolvedContext &ctx, const TqexGroupAggPlanDesc *plan,
                          TqexGroupAggResultDesc *result, int32_t device_id,
                          ScratchBudgetTracker &tracker) {
    (void)plan;
    DefaultStreamFence fence;
    auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::FAST, 4096u,
                                                   device_id);
    if (!sc || !sc.Ensure(4096u, 4096u, device_id)) return TQEX_GAGG_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;

    if (ctx.active_row_count == 0ULL) {
        return FinalizeEmptyResult(stream, ctx, TQEX_GAGG_VARIANT_A6_SORT_RADIX257, result);
    }

    // Compact passing rows (reuse already-compacted ctx.d_active_rows when available!).
    DeviceBuf d_rows;
    size_t m = 0u;
    if (ctx.d_active_rows != nullptr) {
        m = static_cast<size_t>(ctx.active_row_count);
        if (!d_rows.Alloc(m * sizeof(uint32_t), &tracker)) return TQEX_GAGG_ERR_DEVICE_ALLOC;
        if (HipFail(hipMemcpyAsync(d_rows.ptr, ctx.d_active_rows, m * sizeof(uint32_t),
                                   hipMemcpyDeviceToDevice, stream))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
    } else {
        DeviceBuf d_cnt;
        if (!d_rows.Alloc(static_cast<size_t>(ctx.row_count) * sizeof(uint32_t), &tracker) ||
            !d_cnt.Alloc(sizeof(uint32_t), &tracker)) {
            return TQEX_GAGG_ERR_DEVICE_ALLOC;
        }
        if (HipFail(hipMemsetAsync(d_cnt.ptr, 0, sizeof(uint32_t), stream))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        CompactPassingRowsKernel<<<std::max<uint32_t>(1u, GridBlocksFor(ctx.row_count)),
                                   kBlockThreads, 0, stream>>>(
            ctx.aggs.global_filter, ctx.row_count, d_rows.As<uint32_t>(), d_cnt.As<uint32_t>());
        uint32_t m_u32 = 0u;
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(sc.h_meta(), d_cnt.ptr, sizeof(uint32_t), hipMemcpyDeviceToHost,
                                   stream)) ||
            !SyncStream(stream)) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        std::memcpy(&m_u32, sc.h_meta(), sizeof(uint32_t));
        m = static_cast<size_t>(m_u32);
    }
    if (m == 0u) return FinalizeEmptyResult(stream, ctx, TQEX_GAGG_VARIANT_A6_SORT_RADIX257, result);

    // Stage 1: Primary Radix Sort (Base-257 for VARCHAR / Canonical 64-bit order for fixed keys).
    DeviceBuf d_k_in;
    DeviceBuf d_k_out;
    DeviceBuf d_rows_sorted;
    DeviceBuf d_flag;
    size_t rtmp = 0u;
    if (HipFail(tqex_tcr_prim::RadixSortPairs(
            nullptr, rtmp, static_cast<const uint64_t *>(nullptr), static_cast<uint64_t *>(nullptr),
            static_cast<const uint32_t *>(nullptr), static_cast<uint32_t *>(nullptr), m, false,
            nullptr))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
    DeviceBuf d_tmp;
    if (!d_k_in.Alloc(m * sizeof(uint64_t), &tracker) ||
        !d_k_out.Alloc(m * sizeof(uint64_t), &tracker) ||
        !d_rows_sorted.Alloc(m * sizeof(uint32_t), &tracker) ||
        !d_flag.Alloc(sizeof(uint32_t) * 2u, &tracker) ||
        !d_tmp.Alloc(std::max<size_t>(kScratchAlign, rtmp), &tracker)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }
    if (HipFail(hipMemsetAsync(d_flag.ptr, 0, sizeof(uint32_t) * 2u, stream))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }

    const uint32_t mgrid = std::max<uint32_t>(1u, GridBlocksFor(m));
    A6EncodePrimaryKey64Kernel<<<mgrid, kBlockThreads, 0, stream>>>(
        ctx.keys.cols[0], d_rows.As<uint32_t>(), m, d_k_in.As<uint64_t>(), d_flag.As<uint32_t>());
    size_t exec_r = d_tmp.bytes;
    if (HipFail(tqex_tcr_prim::RadixSortPairs(
            d_tmp.ptr, exec_r, d_k_in.As<uint64_t>(), d_k_out.As<uint64_t>(), d_rows.As<uint32_t>(),
            d_rows_sorted.As<uint32_t>(), m, false, stream))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }

    bool need_exact_merge = (ctx.keys.num_keys > 1u) || (ctx.keys.cols[0].dtype == TQEX_TCR_I128);
    if (!need_exact_merge && ctx.keys.cols[0].dtype == TQEX_TCR_VARCHAR) {
        A6CheckVarcharPrefixTiesKernel<<<mgrid, kBlockThreads, 0, stream>>>(
            d_k_out.As<uint64_t>(), m, d_flag.As<uint32_t>() + 1u);
        uint32_t h_f[2] = {0u, 0u};
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(sc.h_meta(), d_flag.ptr, sizeof(uint32_t) * 2u,
                                   hipMemcpyDeviceToHost, stream)) ||
            !SyncStream(stream)) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        std::memcpy(h_f, sc.h_meta(), sizeof(h_f));
        if (h_f[0] != 0u && h_f[1] != 0u) need_exact_merge = true;
    } else if (!need_exact_merge && ctx.keys.cols[0].has_nulls != 0u) {
        // Stable radix pass on 1-bit NULL flag so NULLs group cleanly at index 0.
        DeviceBuf d_nf_in;
        DeviceBuf d_nf_out;
        size_t ntmp = 0u;
        if (HipFail(tqex_tcr_prim::RadixSortPairs(
                nullptr, ntmp, static_cast<const uint8_t *>(nullptr),
                static_cast<uint8_t *>(nullptr), static_cast<const uint32_t *>(nullptr),
                static_cast<uint32_t *>(nullptr), m, false, nullptr))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        DeviceBuf d_ntmp;
        if (!d_nf_in.Alloc(m, &tracker) || !d_nf_out.Alloc(m, &tracker) ||
            !d_ntmp.Alloc(std::max<size_t>(kScratchAlign, ntmp), &tracker)) {
            return TQEX_GAGG_ERR_DEVICE_ALLOC;
        }
        A6EncodeNullFlagKernel<<<mgrid, kBlockThreads, 0, stream>>>(
            ctx.keys.cols[0], d_rows_sorted.As<uint32_t>(), m, d_nf_in.As<uint8_t>());
        size_t ex = d_ntmp.bytes;
        if (HipFail(tqex_tcr_prim::RadixSortPairs(
                d_ntmp.ptr, ex, d_nf_in.As<uint8_t>(), d_nf_out.As<uint8_t>(),
                d_rows_sorted.As<uint32_t>(), d_rows.As<uint32_t>(), m, false, stream))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        if (!SyncStream(stream)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        std::swap(d_rows_sorted, d_rows);
    }

    if (need_exact_merge) {
        DeviceBuf d_dummy;
        if (!d_dummy.Alloc(m, &tracker)) return TQEX_GAGG_ERR_DEVICE_ALLOC;
        KeyTupleLess cmp{ctx.keys};
        size_t mtmp = 0u;
        if (HipFail(tqex_tcr_prim::MergeSortPairs(nullptr, mtmp, d_rows_sorted.As<uint32_t>(),
                                                  d_dummy.As<uint8_t>(), m, cmp, nullptr))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        DeviceBuf d_mtmp;
        if (!d_mtmp.Alloc(std::max<size_t>(kScratchAlign, mtmp), &tracker)) {
            return TQEX_GAGG_ERR_DEVICE_ALLOC;
        }
        size_t ex = d_mtmp.bytes;
        if (HipFail(tqex_tcr_prim::MergeSortPairs(d_mtmp.ptr, ex, d_rows_sorted.As<uint32_t>(),
                                                  d_dummy.As<uint8_t>(), m, cmp, stream))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        if (!SyncStream(stream)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }

    const bool a6_eager_free = (tracker.budget_bytes > 0ULL);
    if (a6_eager_free) {
        if (!need_exact_merge && !SyncStream(stream)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        d_k_in.Reset();
        d_k_out.Reset();
        d_rows.Reset();
        d_tmp.Reset();
    }

    // Stage 2: Segment head detection + InclusiveSum -> segment IDs [0..G).
    DeviceBuf d_heads;
    DeviceBuf d_seg_ids;
    size_t stmp = 0u;
    if (HipFail(tqex_tcr_prim::InclusiveSum(nullptr, stmp, static_cast<const uint32_t *>(nullptr),
                                            static_cast<uint32_t *>(nullptr), m, nullptr))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
    DeviceBuf d_stmp;
    if (!d_heads.Alloc(m * sizeof(uint32_t), &tracker) ||
        !d_seg_ids.Alloc(m * sizeof(uint32_t), &tracker) ||
        !d_stmp.Alloc(std::max<size_t>(kScratchAlign, stmp), &tracker)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }
    A6MarkGroupHeadsKernel<<<mgrid, kBlockThreads, 0, stream>>>(
        ctx.keys, d_rows_sorted.As<uint32_t>(), m, d_heads.As<uint32_t>());
    size_t ex_s = d_stmp.bytes;
    if (HipFail(tqex_tcr_prim::InclusiveSum(d_stmp.ptr, ex_s, d_heads.As<uint32_t>(),
                                            d_seg_ids.As<uint32_t>(), m, stream))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
    uint32_t out_groups_u32 = 0u;
    if (HipFail(hipMemcpyAsync(sc.h_meta(), d_seg_ids.As<uint32_t>() + (m - 1u), sizeof(uint32_t),
                               hipMemcpyDeviceToHost, stream)) ||
        !SyncStream(stream)) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
    std::memcpy(&out_groups_u32, sc.h_meta(), sizeof(uint32_t));
    const uint64_t out_groups = out_groups_u32;
    if (out_groups == 0ULL) {
        return FinalizeEmptyResult(stream, ctx, TQEX_GAGG_VARIANT_A6_SORT_RADIX257, result);
    }
    if (out_groups > result->capacity_groups) return TQEX_GAGG_ERR_BUFFER_TOO_SMALL;

    DeviceBuf d_rep_rows;
    if (!d_rep_rows.Alloc(static_cast<size_t>(out_groups) * sizeof(uint32_t), &tracker)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }
    A6FinalizeSegIdsAndRepsKernel<<<mgrid, kBlockThreads, 0, stream>>>(
        d_heads.As<uint32_t>(), d_rows_sorted.As<uint32_t>(), m, d_seg_ids.As<uint32_t>(),
        d_rep_rows.As<uint32_t>());
    if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    if (a6_eager_free) {
        if (!SyncStream(stream)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        d_heads.Reset();
        d_stmp.Reset();
    }

    // Stage 3: Deterministic ReduceByKey segment reduction for each aggregate.
    const size_t soa_bytes = EstimateAggSoaBytes(ctx.aggs, out_groups, /*alloc_welford=*/true);
    DeviceBuf d_soa_buf;
    if (!d_soa_buf.Alloc(soa_bytes, &tracker)) return TQEX_GAGG_ERR_DEVICE_ALLOC;
    BumpAlloc ba(d_soa_buf.As<uint8_t>(), d_soa_buf.bytes);
    AggSoaSet soa{};
    if (!AllocAndInitAggSoa(ctx.aggs, out_groups, ba, stream, soa, /*alloc_welford=*/true)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }

    DeviceBuf d_in_part;
    DeviceBuf d_out_part;
    DeviceBuf d_ukey;
    DeviceBuf d_nruns;
    DeviceBuf d_red_tmp;
    const uint32_t ggrid = std::max<uint32_t>(1u, GridBlocksFor(out_groups));

    for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
        const GaggAggDesc &ad = ctx.aggs.aggs[a];
        if (ad.agg_op == TQEX_GAGG_OP_COUNT_DISTINCT) {
            const int32_t drc = ComputeCountDistinctForGroups(
                stream, sc.h_meta(), ad, nullptr, d_rows_sorted.As<uint32_t>(),
                d_seg_ids.As<uint32_t>(), m, out_groups, soa.ptrs[a].u64_a, tracker);
            if (drc != TQEX_GAGG_OK) return drc;
            continue;
        }
        if (!d_in_part.ptr) {
            if (!d_in_part.Alloc(m * sizeof(GaggPartialAggState), &tracker) ||
                !d_out_part.Alloc(static_cast<size_t>(out_groups) * sizeof(GaggPartialAggState),
                                  &tracker) ||
                !d_ukey.Alloc(static_cast<size_t>(out_groups) * sizeof(uint32_t), &tracker) ||
                !d_nruns.Alloc(sizeof(uint32_t), &tracker)) {
                return TQEX_GAGG_ERR_DEVICE_ALLOC;
            }
        }
        A6BuildRowPartialsKernel<<<mgrid, kBlockThreads, 0, stream>>>(
            ad, d_rows_sorted.As<uint32_t>(), m, d_in_part.As<GaggPartialAggState>());
        A6PartialCombineOp op{ad};
        size_t need_r = 0u;
        if (HipFail(tqex_tcr_prim::ReduceByKey(
                nullptr, need_r, d_seg_ids.As<uint32_t>(), d_ukey.As<uint32_t>(),
                d_in_part.As<GaggPartialAggState>(), d_out_part.As<GaggPartialAggState>(),
                d_nruns.As<uint32_t>(), op, m, nullptr))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        if (d_red_tmp.bytes < std::max<size_t>(kScratchAlign, need_r)) {
            if (d_red_tmp.ptr != nullptr && !SyncStream(stream)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            if (!d_red_tmp.Alloc(std::max<size_t>(kScratchAlign, need_r), &tracker)) {
                return TQEX_GAGG_ERR_DEVICE_ALLOC;
            }
        }
        size_t ex_r = d_red_tmp.bytes;
        if (HipFail(tqex_tcr_prim::ReduceByKey(
                d_red_tmp.ptr, ex_r, d_seg_ids.As<uint32_t>(), d_ukey.As<uint32_t>(),
                d_in_part.As<GaggPartialAggState>(), d_out_part.As<GaggPartialAggState>(),
                d_nruns.As<uint32_t>(), op, m, stream))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        A6UnpackPartialsToSoaKernel<<<ggrid, kBlockThreads, 0, stream>>>(
            ad, d_out_part.As<GaggPartialAggState>(), out_groups, soa.ptrs[a]);
        if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }

    const int32_t mrc = MaterializeFinalOutputs(stream, sc.h_meta(), ctx, out_groups,
                                                d_rep_rows.As<uint32_t>(), soa, nullptr,
                                                /*use_welford_soa=*/true, result, tracker);
    if (mrc != TQEX_GAGG_OK) return mrc;
    result->executed_variant = TQEX_GAGG_VARIANT_A6_SORT_RADIX257;
    result->spill_triggered = 0u;
    result->partitions_processed = 0u;
    return TQEX_GAGG_OK;
}

// ---------------------------------------------------------------------------
// Variant A7: L2 Blocked Bloom Top-K Heavy-Hitter + Exact Verification + LIMIT/OFFSET
// ---------------------------------------------------------------------------

int32_t RunA7BloomTopK(const GaggResolvedContext &ctx, const TqexGroupAggPlanDesc *plan,
                       TqexGroupAggResultDesc *result, int32_t device_id,
                       ScratchBudgetTracker &tracker) {
    const uint32_t order_idx =
        (plan->order_by_agg_idx == UINT32_MAX) ? 0u : plan->order_by_agg_idx;
    if (order_idx >= ctx.aggs.num_aggs) return TQEX_GAGG_ERR_INVALID_ARG;

    DefaultStreamFence fence;
    auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::FAST, 4096u,
                                                   device_id);
    if (!sc || !sc.Ensure(4ULL << 20, 65536u, device_id)) return TQEX_GAGG_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream, ctx.caller_stream)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;

    const uint64_t active_rows = ctx.active_row_count;
    const uint32_t *d_act_rows = ctx.d_active_rows;
    if (active_rows == 0ULL || (plan->has_limit != 0u && plan->limit_k == 0ULL)) {
        return FinalizeEmptyResult(stream, ctx, TQEX_GAGG_VARIANT_A7_BLOOM_TOPK, result);
    }

    uint64_t total_groups = 0ULL;
    DeviceBuf d_rep_rows;
    DeviceBuf d_soa_buf;
    std::vector<DeviceBuf> deferred_agg_bufs;
    DeviceBuf d_sorted_gids;
    DeviceBuf d_sort_dummy;
    DeviceBuf d_sort_tmp;
    DeviceBuf d_sel_reps;
    StreamSyncGuard deferred_sync_guard;
    AggSoaSet soa{};
    bool bloom_verified = false;
    auto flush_deferred_after_sync = [&]() {
        deferred_sync_guard.Disarm();
        deferred_agg_bufs.clear();
    };
    auto sync_and_flush_deferred = [&]() {
        if (!deferred_agg_bufs.empty()) {
            (void)SyncStream(stream);
            flush_deferred_after_sync();
        }
    };
    uint8_t *const d_sc_stage = sc.d_base() + 4096u;
    const size_t d_sc_stage_cap = (sc.d_cap() > 4096u) ? (sc.d_cap() - 4096u) : 0u;

    const int32_t order_op = ctx.aggs.aggs[order_idx].agg_op;
    const bool limit_sum_safe =
        (plan->has_limit != 0u) &&
        (plan->limit_k <= std::numeric_limits<uint64_t>::max() - plan->offset_m);
    const uint64_t needed_window = limit_sum_safe ? (plan->limit_k + plan->offset_m) : 0ULL;
    const GaggAggDesc &ord_ad = ctx.aggs.aggs[order_idx];
    const bool singleton_exact_eligible =
        (ord_ad.has_filter == 0u) &&
        (order_op == TQEX_GAGG_OP_COUNT_STAR ||
         (order_op == TQEX_GAGG_OP_COUNT && ord_ad.val_col.has_nulls == 0u));
    const bool defer_non_order_distinct =
        (plan->has_limit != 0u) && (plan->order_by_agg_idx != UINT32_MAX) &&
        (plan->order_by_agg_idx < ctx.aggs.num_aggs) &&
        (order_op != TQEX_GAGG_OP_COUNT_DISTINCT) && ctx.has_any_distinct;
    bool has_deferred_distinct = false;
    DeviceBuf d_deferred_row_gids;
    DeviceBuf d_deferred_row_ids_owner;
    const uint32_t *d_deferred_row_ids = nullptr;
    const uint64_t *d_deferred_global_filter = nullptr;
    uint64_t deferred_num_rows = 0ULL;

    bool key_pair32 = false;
    int key_hash_mode = 0;
    if (CanUseSimpleFixedInline64Key(ctx.keys, key_pair32)) {
        key_hash_mode = key_pair32 ? 2 : 1;
    } else if (CanUseSimpleFixed2Key128(ctx.keys)) {
        key_hash_mode = 3;
    }

    // Zero-d_row_slots deferred Top-K distinct eligibility: when grouping on inline64 keys with
    // fused multi-agg (no VARCHAR MIN/MAX) and LIMIT+OFFSET <= 256, Pass 1 skips allocating and
    // writing 400 MiB d_row_slots (and skips LocalMapSlotsToGids + A7RemapRowGids); after sorting
    // the groups, A7TopKInline64DistinctFixed64Kernel probes the <= 256 winning keys in SMEM!
    bool fused_ma_vmm_check = false;
    bool defer_inline64_zero_slots =
        defer_non_order_distinct && (key_hash_mode == 1 || key_hash_mode == 2) &&
        limit_sum_safe && (needed_window >= 1ULL) && (needed_window <= 256ULL) &&
        !IsPureFusedCountStar(ctx.aggs) &&
        CanUseFusedInlineMultiAgg(ctx.aggs, fused_ma_vmm_check) && !fused_ma_vmm_check;
    if (defer_inline64_zero_slots) {
        for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
            const GaggAggDesc &ad = ctx.aggs.aggs[a];
            if (ad.agg_op != TQEX_GAGG_OP_COUNT_DISTINCT) continue;
            if (ad.val_col.is_flex_varchar != 0u || ad.val_col.data == nullptr ||
                !IsFixed64EncodableDType(ad.val_col.dtype) || ad.val_col.dtype == TQEX_TCR_I128 ||
                ad.val_transform != TQEX_GAGG_VAL_IDENTITY ||
                ad.distinct_tier_hint == TQEX_GAGG_DISTINCT_SORT_DEDUP) {
                defer_inline64_zero_slots = false;
                break;
            }
        }
    }
    DeviceBuf *const pass1_row_gids_out =
        (defer_non_order_distinct && !defer_inline64_zero_slots) ? &d_deferred_row_gids : nullptr;

    // Stage -1: Weighted LocalDict-Entry Exact Top-K Fast Path.
    // When unfiltered, all aggregates are unfiltered COUNT(*), ORDER BY DESC LIMIT/OFFSET <= 2048,
    // and the grouping keys consist of a single all-LocalDict VARCHAR_NATIVE_REF column (optionally
    // paired with constant-valued sibling keys), aggregate over weighted LocalDict entries directly
    // (skipping the full row-code scan), verify the exact CMS lower bound, and resolve exact input
    // representative row IDs for the <= K winners in O(1) segment scans.
    bool all_unfiltered_cstar = (ctx.aggs.num_aggs > 0u);
    for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
        if (ctx.aggs.aggs[a].agg_op != TQEX_GAGG_OP_COUNT_STAR ||
            ctx.aggs.aggs[a].has_filter != 0u) {
            all_unfiltered_cstar = false;
            break;
        }
    }
    bool deferred_ld_hashes_computed = false;
    if (all_unfiltered_cstar && plan->d_global_filter_bitmask_or_null == nullptr &&
        ctx.aggs.global_filter == nullptr && d_act_rows == nullptr &&
        active_rows == ctx.row_count && limit_sum_safe && needed_window >= 1ULL &&
        needed_window <= 2048ULL && plan->order_desc != 0u && active_rows >= 262144ULL &&
        (plan->vram_budget_bytes == 0ULL || plan->vram_budget_bytes >= (64ULL << 20))) {
        int32_t k_ld = -1;
        bool ld_eligible = (ctx.keys.num_keys >= 1u);
        for (uint32_t k = 0u; k < ctx.keys.num_keys && ld_eligible; ++k) {
            const auto *vn = ctx.key_host_vnative[k];
            if (vn != nullptr && ctx.key_ephemeral_dict_h64[k] != nullptr &&
                ctx.key_ephemeral_ld_prefix[k] != nullptr &&
                ctx.key_ephemeral_total_entries[k] > 0u) {
                if (k_ld >= 0 || vn->d_local_weights == nullptr || vn->total_rows != ctx.row_count ||
                    vn->num_segs == 0u || vn->h_segs.size() != vn->num_segs ||
                    ctx.key_ephemeral_num_ld_segs[k] != vn->num_segs ||
                    static_cast<uint64_t>(ctx.key_ephemeral_total_entries[k]) >= ctx.row_count) {
                    ld_eligible = false;
                    break;
                }
                uint64_t sum_rows = 0ULL;
                for (uint32_t s = 0u; s < vn->num_segs; ++s) {
                    const auto &seg = vn->h_segs[s];
                    if (seg.encoding != tqex_gpu_store::TQEX_VNATIVE_SEG_LOCAL_DICT ||
                        seg.num_entries == 0u) {
                        ld_eligible = false;
                        break;
                    }
                    sum_rows += static_cast<uint64_t>(seg.row_count);
                }
                if (sum_rows != vn->total_rows) {
                    ld_eligible = false;
                    break;
                }
                k_ld = static_cast<int32_t>(k);
            } else {
                const GaggDeviceCol &col = ctx.keys.cols[k];
                const bool can_check_const =
                    ctx.key_is_known_const[k] ||
                    (col.is_flex_varchar == 0u &&
                     ((col.data != nullptr && IsFixed64EncodableDType(col.dtype)) ||
                      col.dtype == TQEX_TCR_VARCHAR));
                if (!can_check_const) {
                    ld_eligible = false;
                    break;
                }
            }
        }
        if (k_ld < 0) ld_eligible = false;

        // Verify any non-metadata-proven sibling keys are truly constant across all rows.
        if (ld_eligible && ctx.keys.num_keys > 1u) {
            bool need_const_buf = false;
            for (uint32_t k = 0u; k < ctx.keys.num_keys; ++k) {
                if (static_cast<int32_t>(k) != k_ld && !ctx.key_is_known_const[k]) {
                    need_const_buf = true;
                    break;
                }
            }
            if (need_const_buf) {
                if (d_sc_stage_cap < sizeof(uint32_t)) {
                    ld_eligible = false;
                } else {
                    auto *d_not_const = reinterpret_cast<uint32_t *>(d_sc_stage);
                    const uint32_t cgrid = std::min<uint32_t>(
                        kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(active_rows)));
                    for (uint32_t k = 0u; k < ctx.keys.num_keys && ld_eligible; ++k) {
                        if (static_cast<int32_t>(k) == k_ld || ctx.key_is_known_const[k]) continue;
                        if (HipFail(hipMemsetAsync(d_not_const, 0, sizeof(uint32_t), stream))) {
                            ld_eligible = false;
                            break;
                        }
                        CheckColAllEqualKernel<<<cgrid, kBlockThreads, 0, stream>>>(
                            ctx.keys.cols[k], active_rows, d_not_const);
                        uint32_t h_nc = 1u;
                        if (HipFail(hipGetLastError()) ||
                            HipFail(hipMemcpyAsync(sc.h_meta(), d_not_const, sizeof(uint32_t),
                                                   hipMemcpyDeviceToHost, stream)) ||
                            !SyncStream(stream)) {
                            ld_eligible = false;
                            break;
                        }
                        std::memcpy(&h_nc, sc.h_meta(), sizeof(uint32_t));
                        if (h_nc != 0u) ld_eligible = false;
                    }
                }
            }
        }

        if (ld_eligible) {
            const uint32_t k_idx = static_cast<uint32_t>(k_ld);
            const auto *vn_host = ctx.key_host_vnative[k_idx];
            const auto vn_view = tqex_gpu_store_internal::MakeVNativeColView(*vn_host);
            const uint32_t num_segs = vn_host->num_segs;
            const uint32_t total_entries = ctx.key_ephemeral_total_entries[k_idx];
            const uint64_t *d_dict_h64 = ctx.key_ephemeral_dict_h64[k_idx];
            const uint32_t *d_ld_prefix = ctx.key_ephemeral_ld_prefix[k_idx];
            const uint32_t *d_local_weights = vn_host->d_local_weights;

            uint32_t cms_width = kCms1WidthSmall;
            if (active_rows >= 32000000ULL &&
                (plan->vram_budget_bytes == 0ULL || plan->vram_budget_bytes >= (128ULL << 20))) {
                cms_width = kCms1WidthLarge;
            } else if (active_rows >= 8000000ULL &&
                       (plan->vram_budget_bytes == 0ULL ||
                        plan->vram_budget_bytes >= (96ULL << 20))) {
                cms_width = kCms1WidthMed;
            }
            const size_t hh_slots_bytes = static_cast<size_t>(kCmsHhCap) * sizeof(uint64_t);
            const size_t hh_hash_bytes = static_cast<size_t>(kCmsHhCap) * sizeof(uint64_t);
            const size_t hh_lb_bytes = static_cast<size_t>(kCmsHhCap) * sizeof(uint32_t);
            const size_t hh_meta_reserve = hh_slots_bytes + hh_hash_bytes + hh_lb_bytes + 8192u;
            while (cms_width > kCms1WidthSmall &&
                   !tracker.CanReserve(static_cast<size_t>(cms_width) * sizeof(uint32_t) +
                                       hh_meta_reserve)) {
                cms_width >>= 1u;
            }
            const size_t cms_bytes = static_cast<size_t>(cms_width) * sizeof(uint32_t);
            const uint32_t cms_mask = cms_width - 1u;
            BumpAlloc st1_ba(d_sc_stage, d_sc_stage_cap);
            auto *d_hh_slots_ptr = st1_ba.Alloc<uint64_t>(kCmsHhCap);
            const size_t st1_z_start = st1_ba.off;
            auto *d_hh_hash_ptr = st1_ba.Alloc<uint64_t>(kCmsHhCap);
            auto *d_hh_lb_ptr = st1_ba.Alloc<uint32_t>(kCmsHhCap);
            auto *d_hh_occ_ptr = st1_ba.Alloc<uint32_t>(1u);
            const size_t st1_z_bytes = st1_ba.off - st1_z_start;
            auto *d_special_ptr = st1_ba.Alloc<uint64_t>(4u);
            DeviceBuf d_cms;
            if (d_hh_slots_ptr && d_hh_hash_ptr && d_hh_lb_ptr && d_hh_occ_ptr && d_special_ptr &&
                tracker.CanReserve(cms_bytes + hh_meta_reserve) &&
                d_cms.Alloc(cms_bytes, &tracker)) {
                uint64_t init_spec[4] = {0ULL, 0ULL, kEmptyEntryU64, kEmptyEntryU64};
                std::memcpy(sc.h_meta(), init_spec, sizeof(init_spec));
                if (!HipFail(hipMemsetAsync(d_cms.ptr, 0, cms_bytes, stream)) &&
                    !HipFail(hipMemsetAsync(d_hh_slots_ptr, 0xFF, hh_slots_bytes, stream)) &&
                    !HipFail(hipMemsetAsync(d_sc_stage + st1_z_start, 0, st1_z_bytes, stream)) &&
                    !HipFail(hipMemcpyAsync(d_special_ptr, sc.h_meta(), sizeof(init_spec),
                                            hipMemcpyHostToDevice, stream))) {
                    const uint32_t egrid = std::min<uint32_t>(
                        kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(total_entries)));
                    uint32_t *d_cms_ptr = d_cms.As<uint32_t>();
                    const uint32_t cms_mean =
                        static_cast<uint32_t>(active_rows / static_cast<uint64_t>(cms_width));
                    const uint32_t hh_thresh =
                        std::min<uint32_t>(128u, std::max<uint32_t>(16u, cms_mean * 2u + 12u));
                    bool ld_hash_ok = true;
                    bool fused_ld_cms_done = false;
                    if (ctx.key_ephemeral_hashes_deferred[k_idx] &&
                        ctx.key_ephemeral_dict_h64_mut[k_idx] != nullptr) {
                        EphemLocalDictCmsParams cms_params{};
                        cms_params.d_local_weights = d_local_weights;
                        cms_params.d_cms = d_cms_ptr;
                        cms_params.d_hh_slots = d_hh_slots_ptr;
                        cms_params.d_hh_hash = d_hh_hash_ptr;
                        cms_params.d_hh_lb = d_hh_lb_ptr;
                        cms_params.d_hh_occupied = d_hh_occ_ptr;
                        cms_params.d_special = d_special_ptr;
                        cms_params.cms_mask = cms_mask;
                        cms_params.hh_thresh = hh_thresh;
                        cms_params.hh_mask = kCmsHhMask;
                        ld_hash_ok =
                            MaterializeDeferredLocalDictHashesAndCms(stream, ctx, k_idx, cms_params);
                        if (ld_hash_ok) {
                            deferred_ld_hashes_computed = true;
                            fused_ld_cms_done = true;
                        }
                    }
                    if (ld_hash_ok && !fused_ld_cms_done) {
                        A7LocalDictWeightedCmsFromHashesKernel<<<egrid, kBlockThreads, 0, stream>>>(
                            vn_view, d_local_weights, d_dict_h64, d_ld_prefix, num_segs,
                            total_entries, hh_thresh, d_cms_ptr, cms_mask, d_hh_slots_ptr,
                            d_hh_hash_ptr, d_hh_lb_ptr, d_hh_occ_ptr, d_special_ptr);
                    }

                    uint64_t h_spec[4] = {0ULL, 0ULL, kEmptyEntryU64, kEmptyEntryU64};
                    if (ld_hash_ok && !HipFail(hipGetLastError()) &&
                        !HipFail(hipMemcpyAsync(sc.h_meta() + 64u, d_hh_lb_ptr, hh_lb_bytes,
                                                hipMemcpyDeviceToHost, stream)) &&
                        !HipFail(hipMemcpyAsync(sc.h_meta(), d_special_ptr, sizeof(h_spec),
                                                hipMemcpyDeviceToHost, stream)) &&
                        SyncStream(stream)) {
                        ctx.pending_default_stream_work = false;
                        std::memcpy(h_spec, sc.h_meta(), sizeof(h_spec));
                        const auto *p_hh_lb = reinterpret_cast<const uint32_t *>(sc.h_meta() + 64u);

                        const uint64_t null_total = h_spec[0];
                        const uint64_t empty_total = h_spec[1];
                        const uint64_t null_eid = h_spec[2];
                        const uint64_t empty_eid = h_spec[3];
                        const bool has_null_grp = (null_total > 0ULL && null_eid != kEmptyEntryU64);
                        const bool has_empty_grp =
                            (empty_total > 0ULL && empty_eid != kEmptyEntryU64);

                        std::vector<uint64_t> lb_vals;
                        lb_vals.reserve(256u);
                        for (uint32_t si = 0u; si < kCmsHhCap; ++si) {
                            const uint32_t v = p_hh_lb[si];
                            if (v > 0u) lb_vals.push_back(static_cast<uint64_t>(v));
                        }
                        if (has_null_grp) lb_vals.push_back(null_total);
                        if (has_empty_grp) lb_vals.push_back(empty_total);

                        uint64_t t_lb64 = 0ULL;
                        if (lb_vals.size() >= static_cast<size_t>(needed_window)) {
                            std::nth_element(lb_vals.begin(),
                                             lb_vals.begin() + static_cast<ptrdiff_t>(needed_window - 1ULL),
                                             lb_vals.end(), std::greater<uint64_t>{});
                            t_lb64 = lb_vals[static_cast<size_t>(needed_window - 1ULL)];
                        }

                        if (t_lb64 >= 8ULL) {
                            const uint32_t t_lb =
                                (t_lb64 > 0xFFFFFFFFULL) ? 0xFFFFFFFFu : static_cast<uint32_t>(t_lb64);
                            uint32_t cand_cap = static_cast<uint32_t>(std::min<uint64_t>(
                                static_cast<uint64_t>(total_entries),
                                std::max<uint64_t>(524288ULL,
                                                   static_cast<uint64_t>(total_entries) / 16ULL)));
                            const size_t cand_bytes =
                                static_cast<size_t>(cand_cap) * sizeof(uint32_t);
                            DeviceBuf d_cand_eids;
                            DeviceBuf d_cand_weights;
                            DeviceBuf d_cand_cnt;
                            if (tracker.CanReserve(cand_bytes * 2u + 4096u) &&
                                d_cand_eids.Alloc(cand_bytes, &tracker) &&
                                d_cand_weights.Alloc(cand_bytes, &tracker) &&
                                d_cand_cnt.Alloc(sizeof(uint32_t), &tracker) &&
                                !HipFail(hipMemsetAsync(d_cand_cnt.ptr, 0, sizeof(uint32_t),
                                                        stream))) {
                                A7LocalDictFilterCandidatesKernel<<<egrid, kBlockThreads, 0,
                                                                    stream>>>(
                                    vn_view, d_local_weights, d_dict_h64, d_ld_prefix, num_segs,
                                    total_entries, t_lb, d_cms_ptr, cms_mask, cand_cap,
                                    d_cand_eids.As<uint32_t>(), d_cand_weights.As<uint32_t>(),
                                    d_cand_cnt.As<uint32_t>());
                                uint32_t cand_cnt = 0u;
                                bool filter_ok =
                                    !HipFail(hipGetLastError()) &&
                                    !HipFail(hipMemcpyAsync(sc.h_meta(), d_cand_cnt.ptr,
                                                            sizeof(uint32_t), hipMemcpyDeviceToHost,
                                                            stream)) &&
                                    SyncStream(stream);
                                if (filter_ok) {
                                    std::memcpy(&cand_cnt, sc.h_meta(), sizeof(uint32_t));
                                    if (cand_cnt > cand_cap) {
                                        const size_t exact_bytes =
                                            static_cast<size_t>(cand_cnt) * sizeof(uint32_t);
                                        d_cand_eids.Reset();
                                        d_cand_weights.Reset();
                                        filter_ok =
                                            tracker.CanReserve(exact_bytes * 2u + 4096u) &&
                                            d_cand_eids.Alloc(exact_bytes, &tracker) &&
                                            d_cand_weights.Alloc(exact_bytes, &tracker) &&
                                            !HipFail(hipMemsetAsync(d_cand_cnt.ptr, 0,
                                                                    sizeof(uint32_t), stream));
                                        if (filter_ok) {
                                            A7LocalDictFilterCandidatesKernel<<<egrid, kBlockThreads,
                                                                                0, stream>>>(
                                                vn_view, d_local_weights, d_dict_h64, d_ld_prefix,
                                                num_segs, total_entries, t_lb, d_cms_ptr, cms_mask,
                                                cand_cnt, d_cand_eids.As<uint32_t>(),
                                                d_cand_weights.As<uint32_t>(),
                                                d_cand_cnt.As<uint32_t>());
                                            filter_ok = !HipFail(hipGetLastError()) &&
                                                        SyncStream(stream);
                                        }
                                    }
                                }
                                if (filter_ok) {
                                    d_cms.Reset();
                                    d_cand_cnt.Reset();

                                    uint64_t ng_reg = 0ULL;
                                    DeviceBuf d_entries;
                                    DeviceBuf d_slot_cnt;
                                    DeviceBuf d_flags;
                                    uint64_t ht_cap = 0ULL;
                                    bool agg_ok = true;
                                    if (cand_cnt > 0u) {
                                        agg_ok = false;
                                        if (d_flags.Alloc(sizeof(uint32_t) * 2u, &tracker)) {
                                            const uint64_t init_ndv = std::min<uint64_t>(
                                                static_cast<uint64_t>(cand_cnt),
                                                std::max<uint64_t>(
                                                    needed_window * 4ULL,
                                                    std::min<uint64_t>(
                                                        65536ULL, (active_rows / t_lb64) * 2ULL)));
                                            ht_cap = NextPow2(std::max<uint64_t>(64ULL, init_ndv * 2ULL));
                                            const uint64_t max_ht = NextPow2(std::max<uint64_t>(
                                                128ULL, static_cast<uint64_t>(cand_cnt) * 4ULL));
                                            const uint32_t agrid = std::min<uint32_t>(
                                                kInsertMaxBlocks,
                                                std::max<uint32_t>(1u, GridBlocksFor(cand_cnt)));
                                            while (ht_cap <= max_ht) {
                                                const size_t eb =
                                                    static_cast<size_t>(ht_cap) * sizeof(uint64_t);
                                                if (!tracker.CanReserve(eb * 2u + 4096u) ||
                                                    !d_entries.Alloc(eb, &tracker) ||
                                                    !d_slot_cnt.Alloc(eb, &tracker)) {
                                                    break;
                                                }
                                                auto *flags = d_flags.As<uint32_t>();
                                                const uint64_t max_probe =
                                                    (ht_cap >= max_ht)
                                                        ? ht_cap
                                                        : std::min<uint64_t>(ht_cap, 256ULL);
                                                if (HipFail(hipMemsetAsync(d_entries.ptr, 0xFF, eb,
                                                                           stream)) ||
                                                    HipFail(hipMemsetAsync(d_slot_cnt.ptr, 0, eb,
                                                                           stream)) ||
                                                    HipFail(hipMemsetAsync(flags, 0,
                                                                           sizeof(uint32_t) * 2u,
                                                                           stream))) {
                                                    break;
                                                }
                                                A7LocalDictAggCandsKernel<<<agrid, kBlockThreads, 0,
                                                                            stream>>>(
                                                    vn_view, d_dict_h64, d_ld_prefix, num_segs,
                                                    d_cand_eids.As<uint32_t>(),
                                                    d_cand_weights.As<uint32_t>(), cand_cnt,
                                                    d_entries.As<uint64_t>(),
                                                    d_slot_cnt.As<uint64_t>(), ht_cap - 1ULL,
                                                    max_probe, &flags[0]);
                                                LocalCountOccupiedKernel<<<
                                                    std::max<uint32_t>(1u, GridBlocksFor(ht_cap)),
                                                    kBlockThreads, 0, stream>>>(
                                                    d_entries.As<uint64_t>(), ht_cap, &flags[1]);
                                                uint32_t hf[2] = {0u, 0u};
                                                if (HipFail(hipGetLastError()) ||
                                                    HipFail(hipMemcpyAsync(sc.h_meta(), flags,
                                                                           sizeof(hf),
                                                                           hipMemcpyDeviceToHost,
                                                                           stream)) ||
                                                    !SyncStream(stream)) {
                                                    break;
                                                }
                                                std::memcpy(hf, sc.h_meta(), sizeof(hf));
                                                if (hf[0] != 0u) {
                                                    d_entries.Reset();
                                                    d_slot_cnt.Reset();
                                                    const uint64_t gsh =
                                                        (ht_cap * 4ULL <= max_ht && ht_cap < cand_cnt)
                                                            ? 2u
                                                            : 1u;
                                                    ht_cap <<= gsh;
                                                    continue;
                                                }
                                                ng_reg = hf[1];
                                                agg_ok = true;
                                                break;
                                            }
                                        }
                                    }
                                    d_cand_eids.Reset();
                                    d_cand_weights.Reset();

                                    const uint64_t num_spec_grps =
                                        (has_empty_grp ? 1ULL : 0ULL) + (has_null_grp ? 1ULL : 0ULL);
                                    const uint64_t total_ld_groups = ng_reg + num_spec_grps;
                                    if (agg_ok && total_ld_groups >= needed_window) {
                                        DeviceBuf d_grp_eids;
                                        DeviceBuf d_grp_cnts;
                                        DeviceBuf d_ge_t;
                                        if (d_grp_eids.Alloc(static_cast<size_t>(total_ld_groups) *
                                                                 sizeof(uint32_t),
                                                             &tracker) &&
                                            d_grp_cnts.Alloc(static_cast<size_t>(total_ld_groups) *
                                                                 sizeof(uint64_t),
                                                             &tracker) &&
                                            d_ge_t.Alloc(sizeof(uint32_t) * 2u, &tracker) &&
                                            !HipFail(hipMemsetAsync(d_ge_t.ptr, 0,
                                                                    sizeof(uint32_t) * 2u,
                                                                    stream))) {
                                            bool compact_ok = true;
                                            if (ng_reg > 0ULL) {
                                                LocalCompactSlotsWithCountKernel<<<
                                                    std::max<uint32_t>(1u, GridBlocksFor(ht_cap)),
                                                    kBlockThreads, 0, stream>>>(
                                                    d_entries.As<uint64_t>(),
                                                    d_slot_cnt.As<uint64_t>(), ht_cap,
                                                    d_grp_eids.As<uint32_t>(),
                                                    d_grp_cnts.As<uint64_t>(),
                                                    d_ge_t.As<uint32_t>() + 1u);
                                                if (HipFail(hipGetLastError())) compact_ok = false;
                                            }
                                            if (compact_ok && num_spec_grps > 0ULL) {
                                                uint32_t spec_eids[2] = {0u, 0u};
                                                uint64_t spec_cnts[2] = {0ULL, 0ULL};
                                                uint32_t si = 0u;
                                                if (has_empty_grp) {
                                                    spec_eids[si] = static_cast<uint32_t>(empty_eid);
                                                    spec_cnts[si] = empty_total;
                                                    ++si;
                                                }
                                                if (has_null_grp) {
                                                    spec_eids[si] = static_cast<uint32_t>(null_eid);
                                                    spec_cnts[si] = null_total;
                                                    ++si;
                                                }
                                                std::memcpy(sc.h_meta(), spec_eids,
                                                            static_cast<size_t>(si) *
                                                                sizeof(uint32_t));
                                                std::memcpy(sc.h_meta() + 16u, spec_cnts,
                                                            static_cast<size_t>(si) *
                                                                sizeof(uint64_t));
                                                if (HipFail(hipMemcpyAsync(
                                                        d_grp_eids.As<uint32_t>() + ng_reg,
                                                        sc.h_meta(),
                                                        static_cast<size_t>(si) * sizeof(uint32_t),
                                                        hipMemcpyHostToDevice, stream)) ||
                                                    HipFail(hipMemcpyAsync(
                                                        d_grp_cnts.As<uint64_t>() + ng_reg,
                                                        sc.h_meta() + 16u,
                                                        static_cast<size_t>(si) * sizeof(uint64_t),
                                                        hipMemcpyHostToDevice, stream))) {
                                                    compact_ok = false;
                                                }
                                            }
                                            if (compact_ok) {
                                                A7CountGeThreshGroupsKernel<<<
                                                    std::max<uint32_t>(
                                                        1u, GridBlocksFor(total_ld_groups)),
                                                    kBlockThreads, 0, stream>>>(
                                                    d_grp_cnts.As<uint64_t>(), total_ld_groups,
                                                    t_lb64, d_ge_t.As<uint32_t>());
                                                uint32_t ge_t = 0u;
                                                if (!HipFail(hipGetLastError()) &&
                                                    !HipFail(hipMemcpyAsync(
                                                        sc.h_meta(), d_ge_t.ptr, sizeof(uint32_t),
                                                        hipMemcpyDeviceToHost, stream)) &&
                                                    SyncStream(stream)) {
                                                    std::memcpy(&ge_t, sc.h_meta(),
                                                                sizeof(uint32_t));
                                                    d_entries.Reset();
                                                    d_slot_cnt.Reset();
                                                    d_flags.Reset();
                                                    if (static_cast<uint64_t>(ge_t) >=
                                                        needed_window) {
                                                        const uint64_t offset = plan->offset_m;
                                                        const uint64_t out_groups = plan->limit_k;
                                                        if (out_groups > result->capacity_groups) {
                                                            result->out_num_groups = out_groups;
                                                            return TQEX_GAGG_ERR_BUFFER_TOO_SMALL;
                                                        }
                                                        DeviceBuf d_sel_ids;
                                                        DeviceBuf d_dummy;
                                                        DeviceBuf d_win_eids;
                                                        DeviceBuf d_win_cnts;
                                                        DeviceBuf d_sel_reps;
                                                        DeviceBuf d_miss;
                                                        if (d_sel_ids.Alloc(
                                                                static_cast<size_t>(ge_t) *
                                                                    sizeof(uint32_t),
                                                                &tracker) &&
                                                            d_dummy.Alloc(static_cast<size_t>(ge_t),
                                                                          &tracker) &&
                                                            d_win_eids.Alloc(
                                                                static_cast<size_t>(out_groups) *
                                                                    sizeof(uint32_t),
                                                                &tracker) &&
                                                            d_win_cnts.Alloc(
                                                                static_cast<size_t>(out_groups) *
                                                                    sizeof(uint64_t),
                                                                &tracker) &&
                                                            d_sel_reps.Alloc(
                                                                static_cast<size_t>(out_groups) *
                                                                    sizeof(uint32_t),
                                                                &tracker) &&
                                                            d_miss.Alloc(sizeof(uint32_t),
                                                                         &tracker) &&
                                                            !HipFail(hipMemsetAsync(
                                                                d_ge_t.ptr, 0, sizeof(uint32_t),
                                                                stream)) &&
                                                            !HipFail(hipMemsetAsync(
                                                                d_miss.ptr, 0, sizeof(uint32_t),
                                                                stream))) {
                                                            A7CollectGeThreshGidsKernel<<<
                                                                std::max<uint32_t>(
                                                                    1u,
                                                                    GridBlocksFor(total_ld_groups)),
                                                                kBlockThreads, 0, stream>>>(
                                                                d_grp_cnts.As<uint64_t>(),
                                                                total_ld_groups, t_lb64, ge_t,
                                                                d_sel_ids.As<uint32_t>(),
                                                                d_ge_t.As<uint32_t>());
                                                            AggSoaPtrs ld_sort_p{};
                                                            ld_sort_p.u64_a =
                                                                d_grp_cnts.As<uint64_t>();
                                                            A7GroupOrderLess ld_cmp{
                                                                ctx.aggs.aggs[order_idx], ld_sort_p,
                                                                1u};
                                                            size_t stmp = 0u;
                                                            bool sort_ok =
                                                                !HipFail(hipGetLastError()) &&
                                                                !HipFail(tqex_tcr_prim::MergeSortPairs(
                                                                    nullptr, stmp,
                                                                    d_sel_ids.As<uint32_t>(),
                                                                    d_dummy.As<uint8_t>(),
                                                                    static_cast<size_t>(ge_t),
                                                                    ld_cmp, nullptr));
                                                            DeviceBuf d_tmp;
                                                            if (sort_ok &&
                                                                d_tmp.Alloc(
                                                                    std::max<size_t>(kScratchAlign,
                                                                                     stmp),
                                                                    &tracker)) {
                                                                size_t ex = d_tmp.bytes;
                                                                sort_ok = !HipFail(
                                                                    tqex_tcr_prim::MergeSortPairs(
                                                                        d_tmp.ptr, ex,
                                                                        d_sel_ids.As<uint32_t>(),
                                                                        d_dummy.As<uint8_t>(),
                                                                        static_cast<size_t>(ge_t),
                                                                        ld_cmp, stream));
                                                            } else {
                                                                sort_ok = false;
                                                            }
                                                            if (sort_ok) {
                                                                const uint32_t og_grid =
                                                                    std::max<uint32_t>(
                                                                        1u,
                                                                        GridBlocksFor(out_groups));
                                                                A7GatherWinEidsAndCntsKernel<<<
                                                                    og_grid, kBlockThreads, 0,
                                                                    stream>>>(
                                                                    d_grp_eids.As<uint32_t>(),
                                                                    d_grp_cnts.As<uint64_t>(),
                                                                    d_sel_ids.As<uint32_t>() +
                                                                        offset,
                                                                    out_groups,
                                                                    d_win_eids.As<uint32_t>(),
                                                                    d_win_cnts.As<uint64_t>());
                                                                A7LocalDictFindRepRowsKernel<<<
                                                                    static_cast<uint32_t>(
                                                                        out_groups),
                                                                    kBlockThreads, 0, stream>>>(
                                                                    vn_view, d_ld_prefix, num_segs,
                                                                    d_win_eids.As<uint32_t>(),
                                                                    static_cast<uint32_t>(
                                                                        out_groups),
                                                                    d_sel_reps.As<uint32_t>(),
                                                                    d_miss.As<uint32_t>());
                                                                uint32_t h_miss = 1u;
                                                                if (!HipFail(hipGetLastError()) &&
                                                                    !HipFail(hipMemcpyAsync(
                                                                        sc.h_meta(), d_miss.ptr,
                                                                        sizeof(uint32_t),
                                                                        hipMemcpyDeviceToHost,
                                                                        stream)) &&
                                                                    SyncStream(stream)) {
                                                                    std::memcpy(&h_miss, sc.h_meta(),
                                                                                sizeof(uint32_t));
                                                                    if (h_miss == 0u) {
                                                                        DeviceBuf d_ld_soa_buf;
                                                                        AggSoaSet ld_soa{};
                                                                        const size_t ld_soa_bytes =
                                                                            EstimateAggSoaBytes(
                                                                                ctx.aggs,
                                                                                out_groups, false);
                                                                        if (d_ld_soa_buf.Alloc(
                                                                                ld_soa_bytes,
                                                                                &tracker)) {
                                                                            BumpAlloc lba(
                                                                                d_ld_soa_buf
                                                                                    .As<uint8_t>(),
                                                                                d_ld_soa_buf.bytes);
                                                                            if (AllocAndInitAggSoa(
                                                                                    ctx.aggs,
                                                                                    out_groups, lba,
                                                                                    stream, ld_soa,
                                                                                    false)) {
                                                                                bool cp_ok = true;
                                                                                for (uint32_t a = 0u;
                                                                                     a <
                                                                                     ctx.aggs
                                                                                         .num_aggs;
                                                                                     ++a) {
                                                                                    if (HipFail(hipMemcpyAsync(
                                                                                            ld_soa
                                                                                                .ptrs[a]
                                                                                                .u64_a,
                                                                                            d_win_cnts
                                                                                                .ptr,
                                                                                            static_cast<
                                                                                                size_t>(
                                                                                                out_groups) *
                                                                                                sizeof(
                                                                                                    uint64_t),
                                                                                            hipMemcpyDeviceToDevice,
                                                                                            stream))) {
                                                                                        cp_ok =
                                                                                            false;
                                                                                        break;
                                                                                    }
                                                                                }
                                                                                if (cp_ok) {
                                                                                    const int32_t
                                                                                        mrc =
                                                                                            MaterializeFinalOutputs(
                                                                                                stream,
                                                                                                sc.h_meta(),
                                                                                                ctx,
                                                                                                out_groups,
                                                                                                d_sel_reps
                                                                                                    .As<uint32_t>(),
                                                                                                ld_soa,
                                                                                                nullptr,
                                                                                                false,
                                                                                                result,
                                                                                                tracker);
                                                                                    if (mrc !=
                                                                                        TQEX_GAGG_OK) {
                                                                                        return mrc;
                                                                                    }
                                                                                    result->executed_variant =
                                                                                        TQEX_GAGG_VARIANT_A7_BLOOM_TOPK;
                                                                                    result->spill_triggered =
                                                                                        0u;
                                                                                    result->partitions_processed =
                                                                                        0u;
                                                                                    return TQEX_GAGG_OK;
                                                                                }
                                                                            }
                                                                        }
                                                                    }
                                                                }
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Fail-safe: if Stage -1 deferred LocalDict hashing and exited before running the fused
    // Pass 1 kernel (e.g., non-constant sibling key or tight budget), materialize hashes now
    // on `stream` so Stage 0/1 and full fallback see 100% populated ephemeral hash tables.
    if (!deferred_ld_hashes_computed) {
        for (uint32_t k = 0u; k < ctx.keys.num_keys; ++k) {
            if (ctx.key_ephemeral_hashes_deferred[k]) {
                if (!MaterializeDeferredLocalDictHashes(stream, ctx, k)) {
                    return TQEX_GAGG_ERR_KERNEL_LAUNCH;
                }
            }
        }
    }

    // Stage 0: 100% Exact Count-Min Sketch (CMS) Heavy-Hitter Lower-Bound Pruner for
    // COUNT(*), COUNT(col), and COUNT(DISTINCT col) DESC Top-K queries.
    // Provably zero false negatives and preserves ALL ties at the K-th boundary:
    //   - On >= 2M rows, a 128K-row L2 skew/cardinality detector skips CMS on uniform/nearly-unique
    //     inputs AND skips both CMS & Bloom on low-NDV fixed keys (going straight to 1-pass hash).
    //   - Pass 1 updates a 2x2M L2-hot CMS (16 MiB; CMS(k) >= COUNT(col) >= COUNT(DISTINCT))
    //     with a 128-slot wait-free block SMEM pre-combiner and tracks up to 2048 distinct exact
    //     heavy keys in a 4096-slot hash-tagged HH table.
    //   - For COUNT(*)/COUNT(col), T_lb is the target_k-th largest d_hh_lb.
    //   - For COUNT(DISTINCT val), we evaluate exact COUNT(DISTINCT) on a bounded row subset of
    //     the top P <= 256 heavy-hitter groups (512-slot SMEM probe table) to obtain a provable
    //     lower bound T_d <= true K-th largest COUNT(DISTINCT); any group with CMS(k) < T_d
    //     satisfies COUNT(DISTINCT val) <= COUNT(val) <= CMS(k) < T_d and cannot enter Top-K!
    //   - Pass 2 keeps ALL active rows with CMS(k) >= T_lb, aggregates ONLY those, and verifies
    //     >= target_k final groups have exact order metric >= T_lb (fail-safe fallback otherwise).
    // Stage ctx.keys once in the first 4 KiB of the resident FAST slot scratch so Stage 0/1 kernels
    // take `const GaggKeySet *d_keys` with zero device allocation and zero stack spill.
    const GaggKeySet *d_keys_ptr = nullptr;
    auto ensure_d_keys = [&]() -> bool {
        if (d_keys_ptr != nullptr) return true;
        static_assert(sizeof(GaggKeySet) <= 4096u, "GaggKeySet exceeds 4 KiB reserved scratch");
        if (!StageH2DAsync(sc.d_base(), &ctx.keys, sizeof(GaggKeySet), stream)) {
            return false;
        }
        d_keys_ptr = reinterpret_cast<const GaggKeySet *>(sc.d_base());
        return true;
    };

    const bool is_count_distinct_order = (order_op == TQEX_GAGG_OP_COUNT_DISTINCT);
    bool skip_bloom = false;
    bool bloom_uniform_keys = false;
    uint64_t low_ndv_hint = 0ULL;
    const bool cms_eligible =
        limit_sum_safe && (needed_window >= 1ULL) &&
        (is_count_distinct_order ? (needed_window <= 256ULL) : (needed_window <= 2048ULL)) &&
        (plan->order_desc != 0u) && (ord_ad.has_filter == 0u) &&
        (order_op == TQEX_GAGG_OP_COUNT_STAR || order_op == TQEX_GAGG_OP_COUNT ||
         is_count_distinct_order) &&
        (active_rows >= 262144ULL) &&
        (plan->vram_budget_bytes == 0ULL || plan->vram_budget_bytes >= (64ULL << 20));
    if (cms_eligible) {
        const uint8_t filter_ord_null =
            (order_op != TQEX_GAGG_OP_COUNT_STAR && ord_ad.val_col.has_nulls != 0u) ? 1u : 0u;
        bool skip_cms = false;

        // 0.10 ms 128K-row L2 skew & cardinality detector: skips CMS on uniform/nearly-unique
        // distributions AND bypasses both CMS & Bloom on low-NDV fixed-key inputs.
        if (active_rows >= 2000000ULL) {
            const size_t shash_bytes = static_cast<size_t>(kA7SkewTableCap) * sizeof(uint64_t);
            const size_t scnt_bytes = static_cast<size_t>(kA7SkewTableCap) * sizeof(uint32_t);
            BumpAlloc skew_ba(d_sc_stage, d_sc_stage_cap);
            auto *d_sample_hash_ptr = skew_ba.Alloc<uint64_t>(kA7SkewTableCap);
            auto *d_sample_cnt_ptr = skew_ba.Alloc<uint32_t>(kA7SkewTableCap);
            auto *d_sample_stats_ptr = skew_ba.Alloc<uint32_t>(4u);
            const size_t skew_clear_bytes = skew_ba.off;
            if (d_sample_hash_ptr && d_sample_cnt_ptr && d_sample_stats_ptr &&
                tracker.CanReserve(shash_bytes + scnt_bytes + 4096u) &&
                !HipFail(hipMemsetAsync(d_sc_stage, 0, skew_clear_bytes, stream))) {
                uint64_t skew_step = active_rows / static_cast<uint64_t>(kA7SkewSampleRows);
                if (skew_step > 1ULL && (skew_step & 1ULL) == 0ULL) --skew_step;
                const uint32_t skew_blocks = kA7SkewSampleRows / kBlockThreads;
                auto launch_skew = [&](auto mode_tag) {
                    constexpr int kMode = decltype(mode_tag)::value;
                    A7SampleSkewKernel<kMode><<<skew_blocks, kBlockThreads, 0, stream>>>(
                        ctx.keys, ctx.aggs.global_filter, d_act_rows, active_rows, skew_step,
                        ord_ad.val_col, filter_ord_null, d_sample_hash_ptr, d_sample_cnt_ptr,
                        d_sample_stats_ptr);
                };
                if (key_hash_mode == 1) launch_skew(std::integral_constant<int, 1>{});
                else if (key_hash_mode == 2) launch_skew(std::integral_constant<int, 2>{});
                else if (key_hash_mode == 3) launch_skew(std::integral_constant<int, 3>{});
                else launch_skew(std::integral_constant<int, 0>{});
                uint32_t h_stats[4] = {0u, 0u, 0u, 0u};
                if (!HipFail(hipGetLastError()) &&
                    !HipFail(hipMemcpyAsync(sc.h_meta(), d_sample_stats_ptr, sizeof(h_stats),
                                            hipMemcpyDeviceToHost, stream)) &&
                    SyncStream(stream)) {
                    ctx.pending_default_stream_work = false;
                    std::memcpy(h_stats, sc.h_meta(), sizeof(h_stats));
                    const uint32_t max_sample_cnt = h_stats[0];
                    const uint32_t sample_distinct = h_stats[1];
                    const uint32_t sample_ge2 = h_stats[2];
                    const uint32_t sample_valid = h_stats[3];
                    const uint32_t sample_singletons =
                        (sample_distinct > sample_ge2) ? (sample_distinct - sample_ge2) : 0u;
                    const bool low_ndv_fixed_direct =
                        (key_hash_mode == 1) && (sample_valid >= 65536u) &&
                        ((is_count_distinct_order && sample_distinct <= 16384u &&
                          sample_singletons <= 8192u) ||
                         (!is_count_distinct_order && sample_distinct <= 16384u &&
                          sample_singletons <= 6144u));
                    const bool low_ndv_cd_skip =
                        is_count_distinct_order && (sample_valid >= 65536u) &&
                        (sample_distinct <= 16384u) && (sample_singletons <= 8192u);
                    if (low_ndv_fixed_direct) {
                        skip_cms = true;
                        skip_bloom = true;
                        low_ndv_hint = std::max<uint64_t>(
                            low_ndv_hint, static_cast<uint64_t>(sample_distinct) * 2ULL);
                    } else if (low_ndv_cd_skip) {
                        skip_cms = true;
                        low_ndv_hint = std::max<uint64_t>(
                            low_ndv_hint, static_cast<uint64_t>(sample_distinct) * 2ULL);
                    } else if (max_sample_cnt < 3u) {
                        skip_cms = true;
                        if (sample_valid >= 65536u) bloom_uniform_keys = true;
                    }
                }
            }
        }

        uint32_t cms_width = kCms1WidthSmall;
        if (active_rows >= 32000000ULL &&
            (plan->vram_budget_bytes == 0ULL || plan->vram_budget_bytes >= (128ULL << 20))) {
            cms_width = kCms1WidthLarge;
        } else if (active_rows >= 8000000ULL &&
                   (plan->vram_budget_bytes == 0ULL || plan->vram_budget_bytes >= (96ULL << 20))) {
            cms_width = kCms1WidthMed;
        }
        const size_t hh_slots_bytes = static_cast<size_t>(kCmsHhCap) * sizeof(uint64_t);
        const size_t hh_hash_bytes = static_cast<size_t>(kCmsHhCap) * sizeof(uint64_t);
        const size_t hh_rep_bytes = static_cast<size_t>(kCmsHhCap + 1u) * sizeof(uint32_t);
        const size_t hh_lb_bytes = static_cast<size_t>(kCmsHhCap + 1u) * sizeof(uint32_t);
        const size_t hh_meta_reserve =
            hh_slots_bytes + hh_hash_bytes + hh_rep_bytes + hh_lb_bytes + 8192u;
        while (cms_width > kCms1WidthSmall &&
               !tracker.CanReserve(static_cast<size_t>(cms_width) * sizeof(uint32_t) +
                                   hh_meta_reserve)) {
            cms_width >>= 1u;
        }
        const size_t cms_bytes = static_cast<size_t>(cms_width) * sizeof(uint32_t);
        const uint32_t cms_mask = cms_width - 1u;
        BumpAlloc cms_hh_ba(d_sc_stage, d_sc_stage_cap);
        auto *d_hh_slots_ptr = cms_hh_ba.Alloc<uint64_t>(kCmsHhCap);
        auto *d_hh_rep_ptr = cms_hh_ba.Alloc<uint32_t>(kCmsHhCap + 1u);
        const size_t cms_ff_bytes = cms_hh_ba.off;
        const size_t cms_z_start = cms_hh_ba.off;
        auto *d_hh_hash_ptr = cms_hh_ba.Alloc<uint64_t>(kCmsHhCap);
        auto *d_hh_lb_ptr = cms_hh_ba.Alloc<uint32_t>(kCmsHhCap + 1u);
        auto *d_hh_occ_ptr = cms_hh_ba.Alloc<uint32_t>(1u);
        const size_t cms_z_bytes = cms_hh_ba.off - cms_z_start;
        DeviceBuf d_cms;
        if (!skip_cms && d_hh_slots_ptr && d_hh_rep_ptr && d_hh_hash_ptr && d_hh_lb_ptr &&
            d_hh_occ_ptr && ensure_d_keys() && tracker.CanReserve(cms_bytes + hh_meta_reserve) &&
            d_cms.Alloc(cms_bytes, &tracker)) {
            if (!HipFail(hipMemsetAsync(d_cms.ptr, 0, cms_bytes, stream)) &&
                !HipFail(hipMemsetAsync(d_sc_stage, 0xFF, cms_ff_bytes, stream)) &&
                !HipFail(hipMemsetAsync(d_sc_stage + cms_z_start, 0, cms_z_bytes, stream))) {
                const uint32_t rgrid = std::max<uint32_t>(1u, GridBlocksFor(active_rows));
                const uint32_t cgrid = std::min<uint32_t>(kInsertMaxBlocks, rgrid);
                uint32_t *d_cms_ptr = d_cms.As<uint32_t>();
                const uint32_t cms_mean =
                    static_cast<uint32_t>(active_rows / static_cast<uint64_t>(cms_width));
                const uint32_t hh_thresh =
                    std::min<uint32_t>(128u, std::max<uint32_t>(16u, cms_mean * 2u + 12u));

                const bool use_dense_8b_cms1 =
                    (key_hash_mode == 1 && ctx.aggs.global_filter == nullptr &&
                     d_act_rows == nullptr && filter_ord_null == 0u &&
                     ctx.keys.cols[0].has_nulls == 0u && ctx.keys.cols[0].data != nullptr &&
                     ((reinterpret_cast<uintptr_t>(ctx.keys.cols[0].data) & 15u) == 0u) &&
                     (ctx.keys.cols[0].fixed_width == 0u || ctx.keys.cols[0].fixed_width == 8u) &&
                     (ctx.keys.cols[0].dtype == TQEX_TCR_I64 ||
                      ctx.keys.cols[0].dtype == TQEX_TCR_U64));
                auto launch_cms1 = [&](auto mode_tag) {
                    constexpr int kMode = decltype(mode_tag)::value;
                    A7CmsPass1Kernel<kMode><<<cgrid, kBlockThreads, 0, stream>>>(
                        d_keys_ptr, ctx.aggs.global_filter, d_act_rows, active_rows, ord_ad.val_col,
                        filter_ord_null, hh_thresh, d_cms_ptr, cms_mask, d_hh_slots_ptr,
                        d_hh_hash_ptr, d_hh_rep_ptr, d_hh_lb_ptr, d_hh_occ_ptr);
                };
                if (use_dense_8b_cms1) {
                    const uint64_t xor_m = (ctx.keys.cols[0].dtype == TQEX_TCR_I64)
                                               ? 0x8000000000000000ULL
                                               : 0ULL;
                    A7CmsPass1Dense8bKernel<<<cgrid, kBlockThreads, 0, stream>>>(
                        static_cast<const uint64_t *>(ctx.keys.cols[0].data), xor_m, active_rows,
                        hh_thresh, d_cms_ptr, cms_mask, d_hh_hash_ptr, d_hh_rep_ptr, d_hh_lb_ptr,
                        d_hh_occ_ptr);
                } else if (key_hash_mode == 1) launch_cms1(std::integral_constant<int, 1>{});
                else if (key_hash_mode == 2) launch_cms1(std::integral_constant<int, 2>{});
                else if (key_hash_mode == 3) launch_cms1(std::integral_constant<int, 3>{});
                else launch_cms1(std::integral_constant<int, 0>{});

                bool hh_copy_ok =
                    !HipFail(hipGetLastError()) &&
                    !HipFail(hipMemcpyAsync(sc.h_meta(), d_hh_lb_ptr, hh_lb_bytes,
                                            hipMemcpyDeviceToHost, stream));
                if (hh_copy_ok && is_count_distinct_order) {
                    hh_copy_ok = !HipFail(hipMemcpyAsync(sc.h_meta() + 20480u, d_hh_rep_ptr,
                                                         hh_rep_bytes, hipMemcpyDeviceToHost,
                                                         stream));
                }
                if (hh_copy_ok && SyncStream(stream)) {
                    ctx.pending_default_stream_work = false;
                    auto *p_hh_lb = reinterpret_cast<uint32_t *>(sc.h_meta());
                    const auto *p_hh_rep =
                        reinterpret_cast<const uint32_t *>(sc.h_meta() + 20480u);

                    uint32_t t_lb = 0u;
                    if (!is_count_distinct_order) {
                        const size_t n_lb = static_cast<size_t>(kCmsHhCap + 1u);
                        std::nth_element(p_hh_lb,
                                         p_hh_lb + static_cast<ptrdiff_t>(needed_window - 1ULL),
                                         p_hh_lb + n_lb, std::greater<uint32_t>{});
                        t_lb = p_hh_lb[static_cast<size_t>(needed_window - 1ULL)];
                    } else {
                        std::vector<std::pair<uint32_t, uint32_t>> cand_hh;
                        cand_hh.reserve(256u);
                        for (size_t s = 0u; s < static_cast<size_t>(kCmsHhCap + 1u); ++s) {
                            if (p_hh_lb[s] > 0u && p_hh_rep[s] != kEmptyRowId) {
                                cand_hh.emplace_back(p_hh_lb[s], p_hh_rep[s]);
                            }
                        }
                        if (cand_hh.size() >= static_cast<size_t>(needed_window)) {
                            std::sort(cand_hh.begin(), cand_hh.end(),
                                      [](const auto &a, const auto &b) {
                                          return (a.first != b.first) ? (a.first > b.first)
                                                                      : (a.second < b.second);
                                      });
                            const size_t max_probes = std::min<size_t>(
                                256u, std::max<size_t>(64u, static_cast<size_t>(needed_window) * 8u));
                            const uint32_t num_probes =
                                static_cast<uint32_t>(std::min<size_t>(cand_hh.size(), max_probes));
                            auto *h_probe_reps_pin = reinterpret_cast<uint32_t *>(sc.h_meta());
                            for (uint32_t pi = 0u; pi < num_probes; ++pi) {
                                h_probe_reps_pin[pi] = cand_hh[pi].second;
                            }

                            const uint64_t max_probe_rows = std::min<uint64_t>(active_rows, 4194304ULL);
                            const uint32_t cap_per_group = std::max<uint32_t>(
                                1u, static_cast<uint32_t>(
                                        max_probe_rows / static_cast<uint64_t>(num_probes)));
                            const uint64_t alloc_probe_rows =
                                static_cast<uint64_t>(cap_per_group) *
                                static_cast<uint64_t>(num_probes);
                            const size_t probe_rows_bytes =
                                static_cast<size_t>(alloc_probe_rows) * sizeof(uint32_t);
                            const size_t ptab_bytes =
                                static_cast<size_t>(kA7ProbeTableCap) *
                                (sizeof(uint64_t) * 3u + sizeof(uint32_t) * 2u);

                            BumpAlloc probe_ba(d_sc_stage, d_sc_stage_cap);
                            auto *d_probe_reps_ptr = probe_ba.Alloc<uint32_t>(num_probes);
                            auto *d_ptab_hash_ptr = probe_ba.Alloc<uint64_t>(kA7ProbeTableCap);
                            auto *d_ptab_rep_ptr = probe_ba.Alloc<uint32_t>(kA7ProbeTableCap);
                            auto *d_ptab_gid_ptr = probe_ba.Alloc<uint32_t>(kA7ProbeTableCap);
                            uint64_t *d_ptab_k0_ptr =
                                (key_hash_mode != 0) ? probe_ba.Alloc<uint64_t>(kA7ProbeTableCap)
                                                     : nullptr;
                            uint64_t *d_ptab_k1_ptr =
                                (key_hash_mode == 3) ? probe_ba.Alloc<uint64_t>(kA7ProbeTableCap)
                                                     : nullptr;
                            const size_t probe_z_start = probe_ba.off;
                            auto *d_probe_gcnt_ptr = probe_ba.Alloc<uint32_t>(num_probes);
                            auto *d_probe_cnt_ptr = probe_ba.Alloc<uint32_t>(1u);
                            const size_t probe_z_bytes = probe_ba.off - probe_z_start;
                            DeviceBuf d_probe_rows;
                            DeviceBuf d_probe_gids;
                            if (d_probe_reps_ptr && d_ptab_hash_ptr && d_ptab_rep_ptr &&
                                d_ptab_gid_ptr && (key_hash_mode == 0 || d_ptab_k0_ptr) &&
                                (key_hash_mode != 3 || d_ptab_k1_ptr) && d_probe_gcnt_ptr &&
                                d_probe_cnt_ptr &&
                                tracker.CanReserve(probe_rows_bytes * 2u + ptab_bytes + 16384u) &&
                                d_probe_rows.Alloc(probe_rows_bytes, &tracker) &&
                                d_probe_gids.Alloc(probe_rows_bytes, &tracker) &&
                                !HipFail(hipMemcpyAsync(d_probe_reps_ptr, h_probe_reps_pin,
                                                        static_cast<size_t>(num_probes) *
                                                            sizeof(uint32_t),
                                                        hipMemcpyHostToDevice, stream)) &&
                                !HipFail(hipMemsetAsync(d_sc_stage + probe_z_start, 0,
                                                        probe_z_bytes, stream))) {
                                auto launch_probe = [&](auto mode_tag) {
                                    constexpr int kMode = decltype(mode_tag)::value;
                                    A7BuildProbeTableKernel<kMode><<<1u, kBlockThreads, 0, stream>>>(
                                        ctx.keys, d_probe_reps_ptr, num_probes, d_ptab_hash_ptr,
                                        d_ptab_rep_ptr, d_ptab_gid_ptr, d_ptab_k0_ptr,
                                        d_ptab_k1_ptr);
                                    A7FilterProbeGroupsKernel<kMode><<<cgrid, kBlockThreads, 0,
                                                                       stream>>>(
                                        ctx.keys, ctx.aggs.global_filter, d_act_rows, active_rows,
                                        ord_ad.val_col, filter_ord_null, d_ptab_hash_ptr,
                                        d_ptab_rep_ptr, d_ptab_gid_ptr, d_ptab_k0_ptr,
                                        d_ptab_k1_ptr, cap_per_group, d_probe_gcnt_ptr,
                                        d_probe_rows.As<uint32_t>(), d_probe_gids.As<uint32_t>(),
                                        d_probe_cnt_ptr);
                                };
                                if (key_hash_mode == 1) launch_probe(std::integral_constant<int, 1>{});
                                else if (key_hash_mode == 2) launch_probe(std::integral_constant<int, 2>{});
                                else if (key_hash_mode == 3) launch_probe(std::integral_constant<int, 3>{});
                                else launch_probe(std::integral_constant<int, 0>{});

                                uint32_t probe_cnt = 0u;
                                if (!HipFail(hipGetLastError()) &&
                                    !HipFail(hipMemcpyAsync(sc.h_meta(), d_probe_cnt_ptr,
                                                            sizeof(uint32_t), hipMemcpyDeviceToHost,
                                                            stream)) &&
                                    SyncStream(stream)) {
                                    std::memcpy(&probe_cnt, sc.h_meta(), sizeof(uint32_t));
                                    if (probe_cnt > 0u) {
                                        DeviceBuf d_probe_distinct;
                                        if (d_probe_distinct.Alloc(
                                                static_cast<size_t>(num_probes) * sizeof(uint64_t),
                                                &tracker)) {
                                            const int32_t drc = ComputeCountDistinctForGroups(
                                                stream, sc.h_meta(), ord_ad, nullptr,
                                                d_probe_rows.As<uint32_t>(),
                                                d_probe_gids.As<uint32_t>(), probe_cnt, num_probes,
                                                d_probe_distinct.As<uint64_t>(), tracker);
                                            d_probe_rows.Reset();
                                            d_probe_gids.Reset();
                                            if (drc == TQEX_GAGG_OK) {
                                                if (!HipFail(hipMemcpyAsync(
                                                        sc.h_meta(), d_probe_distinct.ptr,
                                                        static_cast<size_t>(num_probes) *
                                                            sizeof(uint64_t),
                                                        hipMemcpyDeviceToHost, stream)) &&
                                                    SyncStream(stream)) {
                                                    auto *p_pdist =
                                                        reinterpret_cast<uint64_t *>(sc.h_meta());
                                                    std::nth_element(
                                                        p_pdist,
                                                        p_pdist + static_cast<ptrdiff_t>(
                                                                      needed_window - 1ULL),
                                                        p_pdist + num_probes,
                                                        std::greater<uint64_t>{});
                                                    const uint64_t td64 =
                                                        p_pdist[static_cast<size_t>(needed_window -
                                                                                    1ULL)];
                                                    t_lb = (td64 > 0xFFFFFFFFULL)
                                                               ? 0xFFFFFFFFu
                                                               : static_cast<uint32_t>(td64);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }

                    if (t_lb >= std::max<uint32_t>(8u, cms_mean + 8u)) {
                        DeviceBuf d_cand_rows;
                        auto *d_cand_cnt_ptr = reinterpret_cast<uint32_t *>(d_sc_stage);
                        const uint32_t init_cand_cap = static_cast<uint32_t>(std::min<uint64_t>(
                            active_rows, std::max<uint64_t>(1048576ULL, active_rows / 16ULL)));
                        const size_t cand_bytes =
                            static_cast<size_t>(init_cand_cap) * sizeof(uint32_t);
                        if (d_sc_stage_cap >= sizeof(uint32_t) &&
                            tracker.CanReserve(cand_bytes + 4096u) &&
                            d_cand_rows.Alloc(cand_bytes, &tracker) &&
                            !HipFail(hipMemsetAsync(d_cand_cnt_ptr, 0, sizeof(uint32_t), stream))) {
                            auto launch_cms2 = [&](auto mode_tag, uint32_t max_out) {
                                constexpr int kMode = decltype(mode_tag)::value;
                                A7CmsFilterCandidatesKernel<kMode><<<cgrid, kBlockThreads, 0, stream>>>(
                                    d_keys_ptr, ctx.aggs.global_filter, d_act_rows, active_rows, t_lb,
                                    d_cms_ptr, cms_mask, max_out, d_cand_rows.As<uint32_t>(),
                                    d_cand_cnt_ptr);
                            };
                            auto dispatch_cms2 = [&](uint32_t max_out) {
                                if (key_hash_mode == 1)
                                    launch_cms2(std::integral_constant<int, 1>{}, max_out);
                                else if (key_hash_mode == 2)
                                    launch_cms2(std::integral_constant<int, 2>{}, max_out);
                                else if (key_hash_mode == 3)
                                    launch_cms2(std::integral_constant<int, 3>{}, max_out);
                                else
                                    launch_cms2(std::integral_constant<int, 0>{}, max_out);
                            };
                            dispatch_cms2(init_cand_cap);

                            uint32_t cand_cnt = 0u;
                            bool cms2_ok =
                                !HipFail(hipGetLastError()) &&
                                !HipFail(hipMemcpyAsync(sc.h_meta(), d_cand_cnt_ptr,
                                                        sizeof(uint32_t), hipMemcpyDeviceToHost,
                                                        stream)) &&
                                SyncStream(stream);
                            if (cms2_ok) {
                                std::memcpy(&cand_cnt, sc.h_meta(), sizeof(uint32_t));
                                if (cand_cnt > init_cand_cap) {
                                    const size_t exact_bytes =
                                        static_cast<size_t>(cand_cnt) * sizeof(uint32_t);
                                    d_cand_rows.Reset();
                                    cms2_ok =
                                        tracker.CanReserve(exact_bytes + 4096u) &&
                                        d_cand_rows.Alloc(exact_bytes, &tracker) &&
                                        !HipFail(hipMemsetAsync(d_cand_cnt_ptr, 0, sizeof(uint32_t),
                                                                stream));
                                    if (cms2_ok) {
                                        dispatch_cms2(cand_cnt);
                                        cms2_ok = !HipFail(hipGetLastError()) && SyncStream(stream);
                                    }
                                }
                            }
                            if (cms2_ok) {
                                d_cms.Reset();
                                if (cand_cnt > 0u) {
                                    const bool direct_src =
                                        (static_cast<uint64_t>(cand_cnt) == active_rows) &&
                                        (ctx.aggs.global_filter == nullptr);
                                    if (direct_src) d_cand_rows.Reset();
                                    const uint32_t *agg_rows_ptr =
                                        direct_src ? d_act_rows : d_cand_rows.As<uint32_t>();
                                    const uint64_t cms_ndv_est = std::min<uint64_t>(
                                        static_cast<uint64_t>(cand_cnt),
                                        std::max<uint64_t>(
                                            needed_window * 4ULL,
                                            std::min<uint64_t>(
                                                65536ULL,
                                                (active_rows / static_cast<uint64_t>(t_lb)) * 2ULL)));
                                    const int32_t arc = AggregateRowsIntoSoa(
                                        stream, sc.h_meta(), ctx, agg_rows_ptr, cand_cnt, nullptr,
                                        cms_ndv_est, total_groups, d_rep_rows, d_soa_buf, soa,
                                        tracker, pass1_row_gids_out, &deferred_agg_bufs,
                                        defer_non_order_distinct);
                                    if (!deferred_agg_bufs.empty()) deferred_sync_guard.Arm(stream);
                                    if (arc == TQEX_GAGG_OK && total_groups >= needed_window) {
                                        auto *d_ge_t_ptr = reinterpret_cast<uint32_t *>(d_sc_stage);
                                        if (!HipFail(hipMemsetAsync(d_ge_t_ptr, 0, sizeof(uint32_t),
                                                                    stream))) {
                                            A7CountGeThreshGroupsKernel<<<
                                                std::max<uint32_t>(1u, GridBlocksFor(total_groups)),
                                                kBlockThreads, 0, stream>>>(
                                                soa.ptrs[order_idx].u64_a, total_groups,
                                                static_cast<uint64_t>(t_lb), d_ge_t_ptr);
                                            uint32_t ge_t = 0u;
                                            if (!HipFail(hipGetLastError()) &&
                                                !HipFail(hipMemcpyAsync(sc.h_meta(), d_ge_t_ptr,
                                                                        sizeof(uint32_t),
                                                                        hipMemcpyDeviceToHost,
                                                                        stream)) &&
                                                SyncStream(stream)) {
                                                flush_deferred_after_sync();
                                                std::memcpy(&ge_t, sc.h_meta(), sizeof(uint32_t));
                                                if (static_cast<uint64_t>(ge_t) >= needed_window) {
                                                    bloom_verified = true;
                                                }
                                            }
                                        }
                                    }
                                    sync_and_flush_deferred();
                                    if (bloom_verified && defer_non_order_distinct &&
                                        (d_deferred_row_gids.ptr != nullptr ||
                                         defer_inline64_zero_slots)) {
                                        if (!direct_src) {
                                            d_deferred_row_ids_owner = std::move(d_cand_rows);
                                            d_deferred_row_ids =
                                                d_deferred_row_ids_owner.As<uint32_t>();
                                        } else {
                                            d_deferred_row_ids = d_act_rows;
                                        }
                                        d_deferred_global_filter = nullptr;
                                        deferred_num_rows = static_cast<uint64_t>(cand_cnt);
                                        has_deferred_distinct = true;
                                    } else {
                                        d_cand_rows.Reset();
                                        d_deferred_row_gids.Reset();
                                    }
                                    if (!bloom_verified) {
                                        d_rep_rows.Reset();
                                        d_soa_buf.Reset();
                                        total_groups = 0ULL;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Stage 1: Blocked 64-Bit-Word k=3 2-Level Bloom heavy-hitter candidate identification +
    // exact verification (provably exact when ORDER BY COUNT(*)/COUNT DESC LIMIT K OFFSET M yields
    // >= K+M groups with exact count >= 2, pruning all singleton keys before hash aggregation!).
    // On >= 32M rows (with sufficient VRAM budget), uses L2-resident asymmetric 32 MiB L1 +
    // 16 MiB L2 (48 MiB total) k=3 Bloom with independent L2 hashing (< 1% FP on nearly-unique).
    const bool bloom_eligible =
        !bloom_verified && !skip_bloom && limit_sum_safe && (needed_window > 0ULL) &&
        (plan->order_desc != 0u) &&
        (order_op == TQEX_GAGG_OP_COUNT_STAR || order_op == TQEX_GAGG_OP_COUNT) &&
        (active_rows >= 256ULL);
    if (bloom_eligible) {
        const auto &bprof = tqex_hw::GetGpuDeviceProfile(device_id);
        DeviceBuf d_b1;
        DeviceBuf d_b2;
        DeviceBuf d_cand_rows;
        auto *d_cand_cnt_ptr = reinterpret_cast<uint32_t *>(d_sc_stage);
        uint32_t l1_words = 0u;
        uint32_t l2_words = 0u;
        bool bloom_alloc_ok = false;

        // Hardware-adaptive L2-resident 64-bit-word Bloom sizing (no hardcoded GPU assumptions).
        const uint64_t l2_bloom_cap =
            std::max<uint64_t>(static_cast<uint64_t>(kBloomMinWords) * 16ULL,
                               (bprof.l2_cache_bytes * 2ULL) / 3ULL);
        if (active_rows >= 33554432ULL && d_sc_stage_cap >= sizeof(uint32_t) &&
            (plan->vram_budget_bytes == 0ULL || plan->vram_budget_bytes >= (96ULL << 20))) {
            const uint32_t want_l1_w = kBloomLargeL1Words;
            const uint32_t want_l2_w = kBloomLargeL2Words;
            const size_t l1_bytes = static_cast<size_t>(want_l1_w) * sizeof(uint64_t);
            const size_t l2_bytes = static_cast<size_t>(want_l2_w) * sizeof(uint64_t);
            const bool large_budget_ok =
                (static_cast<uint64_t>(l1_bytes + l2_bytes) <= l2_bloom_cap) &&
                (plan->vram_budget_bytes != 0ULL || bprof.total_vram_bytes == 0ULL ||
                 bprof.total_vram_bytes >= static_cast<uint64_t>(l1_bytes + l2_bytes) * 16ULL);
            const uint32_t init_bloom_cand_cap = static_cast<uint32_t>(
                (active_rows > (32ULL << 20)) ? (32ULL << 20) : active_rows);
            const size_t cand_bytes = static_cast<size_t>(init_bloom_cand_cap) * sizeof(uint32_t);
            if (large_budget_ok && tracker.CanReserve(l1_bytes + l2_bytes + cand_bytes + 4096u) &&
                d_b1.Alloc(l1_bytes, &tracker) && d_b2.Alloc(l2_bytes, &tracker) &&
                d_cand_rows.Alloc(cand_bytes, &tracker)) {
                l1_words = want_l1_w;
                l2_words = want_l2_w;
                bloom_alloc_ok = true;
            } else {
                d_cand_rows.Reset();
                d_b2.Reset();
                d_b1.Reset();
            }
        }

        if (!bloom_alloc_ok && d_sc_stage_cap >= sizeof(uint32_t)) {
            uint64_t max_level_bytes = std::min<uint64_t>(
                static_cast<uint64_t>(kBloomMaxWords) * sizeof(uint64_t),
                std::max<uint64_t>(static_cast<uint64_t>(kBloomMinWords) * sizeof(uint64_t),
                                   l2_bloom_cap / 2ULL));
            if (plan->vram_budget_bytes > 0ULL) {
                max_level_bytes = std::min<uint64_t>(max_level_bytes, plan->vram_budget_bytes / 8ULL);
            } else if (bprof.total_vram_bytes > 0ULL) {
                max_level_bytes = std::min<uint64_t>(max_level_bytes, bprof.total_vram_bytes / 32ULL);
            }
            const uint64_t target_words = NextPow2(std::max<uint64_t>(
                static_cast<uint64_t>(kBloomMinWords), (active_rows * 6ULL + 63ULL) / 64ULL));
            const uint64_t max_words_raw = max_level_bytes / sizeof(uint64_t);
            uint32_t bloom_words = 0u;
            if (max_words_raw >= static_cast<uint64_t>(kBloomMinWords)) {
                uint64_t p2_max = static_cast<uint64_t>(kBloomMinWords);
                while ((p2_max << 1u) <= max_words_raw &&
                       p2_max < static_cast<uint64_t>(kBloomMaxWords)) {
                    p2_max <<= 1u;
                }
                bloom_words = static_cast<uint32_t>(std::min<uint64_t>(target_words, p2_max));
            }
            const uint32_t init_bloom_cand_cap = static_cast<uint32_t>(
                (active_rows > (32ULL << 20)) ? (32ULL << 20) : active_rows);
            while (bloom_words >= kBloomMinWords) {
                if (d_b1.Alloc(static_cast<size_t>(bloom_words) * sizeof(uint64_t), &tracker) &&
                    d_b2.Alloc(static_cast<size_t>(bloom_words) * sizeof(uint64_t), &tracker) &&
                    d_cand_rows.Alloc(static_cast<size_t>(init_bloom_cand_cap) * sizeof(uint32_t),
                                      &tracker)) {
                    l1_words = bloom_words;
                    l2_words = bloom_words;
                    bloom_alloc_ok = true;
                    break;
                }
                d_cand_rows.Reset();
                d_b2.Reset();
                d_b1.Reset();
                if (bloom_words == kBloomMinWords) break;
                bloom_words >>= 1u;
            }
        }

        if (bloom_alloc_ok && ensure_d_keys()) {
            const uint32_t l1_word_mask = l1_words - 1u;
            const uint32_t l2_word_mask = l2_words - 1u;
            const uint32_t bloom_cand_cap = static_cast<uint32_t>(
                (active_rows > (32ULL << 20)) ? (32ULL << 20) : active_rows);
            DeviceBuf d_cand_hashes;
            uint32_t hash_cache_cap = 0u;
            if (active_rows >= 8388608ULL) {
                const uint32_t want_cap = static_cast<uint32_t>(
                    std::min<uint64_t>(active_rows, static_cast<uint64_t>(kBloomStage2HashCacheCap)));
                const size_t hash_bytes = static_cast<size_t>(want_cap) * sizeof(uint32_t);
                if (tracker.CanReserve(hash_bytes + 4096u) &&
                    d_cand_hashes.Alloc(hash_bytes, &tracker)) {
                    hash_cache_cap = want_cap;
                }
            }
            if (!HipFail(hipMemsetAsync(d_b1.ptr, 0,
                                        static_cast<size_t>(l1_words) * sizeof(uint64_t),
                                        stream)) &&
                !HipFail(hipMemsetAsync(d_b2.ptr, 0,
                                        static_cast<size_t>(l2_words) * sizeof(uint64_t),
                                        stream)) &&
                !HipFail(hipMemsetAsync(d_cand_cnt_ptr, 0, sizeof(uint32_t), stream))) {
                const uint32_t rgrid = std::max<uint32_t>(1u, GridBlocksFor(active_rows));
                const uint32_t bgrid = std::min<uint32_t>(kInsertMaxBlocks, rgrid);
                const uint8_t skip_l2_precheck = bloom_uniform_keys ? 1u : 0u;
                auto launch_bloom = [&](auto mode_tag, auto stage2_tag, bool run_build,
                                        const uint64_t *gf, const uint32_t *in_rows, uint64_t in_n,
                                        uint32_t grid_n, uint32_t w1_mask, uint32_t w2_mask,
                                        uint32_t *out_rows, uint32_t out_rows_cap,
                                        uint32_t *out_hashes, uint32_t out_hash_cap) {
                    constexpr int kMode = decltype(mode_tag)::value;
                    constexpr bool kStage2 = decltype(stage2_tag)::value;
                    if (run_build) {
                        A7BloomBuild2LevelKernel<kMode, kStage2>
                            <<<grid_n, kBlockThreads, 0, stream>>>(
                                d_keys_ptr, gf, in_rows, in_n, w1_mask, w2_mask, skip_l2_precheck,
                                d_b1.As<uint64_t>(), d_b2.As<uint64_t>());
                    }
                    A7BloomFilterCandidatesKernel<kMode, kStage2>
                        <<<grid_n, kBlockThreads, 0, stream>>>(
                            d_keys_ptr, gf, in_rows, in_n, w2_mask, d_b2.As<uint64_t>(),
                            out_rows, out_rows_cap, out_hashes, out_hash_cap, d_cand_cnt_ptr);
                };
                auto dispatch_bloom = [&](bool is_stage2, bool run_build, const uint64_t *gf,
                                          const uint32_t *in_rows, uint64_t in_n, uint32_t grid_n,
                                          uint32_t w1_mask, uint32_t w2_mask, uint32_t *out_rows,
                                          uint32_t out_rows_cap, uint32_t *out_hashes,
                                          uint32_t out_hash_cap) {
                    if (!is_stage2) {
                        if (key_hash_mode == 1)
                            launch_bloom(std::integral_constant<int, 1>{}, std::false_type{},
                                         run_build, gf, in_rows, in_n, grid_n, w1_mask, w2_mask,
                                         out_rows, out_rows_cap, out_hashes, out_hash_cap);
                        else if (key_hash_mode == 2)
                            launch_bloom(std::integral_constant<int, 2>{}, std::false_type{},
                                         run_build, gf, in_rows, in_n, grid_n, w1_mask, w2_mask,
                                         out_rows, out_rows_cap, out_hashes, out_hash_cap);
                        else if (key_hash_mode == 3)
                            launch_bloom(std::integral_constant<int, 3>{}, std::false_type{},
                                         run_build, gf, in_rows, in_n, grid_n, w1_mask, w2_mask,
                                         out_rows, out_rows_cap, out_hashes, out_hash_cap);
                        else
                            launch_bloom(std::integral_constant<int, 0>{}, std::false_type{},
                                         run_build, gf, in_rows, in_n, grid_n, w1_mask, w2_mask,
                                         out_rows, out_rows_cap, out_hashes, out_hash_cap);
                    } else {
                        if (key_hash_mode == 1)
                            launch_bloom(std::integral_constant<int, 1>{}, std::true_type{},
                                         run_build, gf, in_rows, in_n, grid_n, w1_mask, w2_mask,
                                         out_rows, out_rows_cap, out_hashes, out_hash_cap);
                        else if (key_hash_mode == 2)
                            launch_bloom(std::integral_constant<int, 2>{}, std::true_type{},
                                         run_build, gf, in_rows, in_n, grid_n, w1_mask, w2_mask,
                                         out_rows, out_rows_cap, out_hashes, out_hash_cap);
                        else if (key_hash_mode == 3)
                            launch_bloom(std::integral_constant<int, 3>{}, std::true_type{},
                                         run_build, gf, in_rows, in_n, grid_n, w1_mask, w2_mask,
                                         out_rows, out_rows_cap, out_hashes, out_hash_cap);
                        else
                            launch_bloom(std::integral_constant<int, 0>{}, std::true_type{},
                                         run_build, gf, in_rows, in_n, grid_n, w1_mask, w2_mask,
                                         out_rows, out_rows_cap, out_hashes, out_hash_cap);
                    }
                };
                dispatch_bloom(/*is_stage2=*/false, /*run_build=*/true, ctx.aggs.global_filter,
                               d_act_rows, active_rows, bgrid, l1_word_mask, l2_word_mask,
                               d_cand_rows.As<uint32_t>(), bloom_cand_cap,
                               d_cand_hashes.ptr ? d_cand_hashes.As<uint32_t>() : nullptr,
                               hash_cache_cap);
                uint32_t cand_cnt = 0u;
                bool bloom1_ok =
                    !HipFail(hipGetLastError()) &&
                    !HipFail(hipMemcpyAsync(sc.h_meta(), d_cand_cnt_ptr, sizeof(uint32_t),
                                            hipMemcpyDeviceToHost, stream)) &&
                    SyncStream(stream);
                if (bloom1_ok) {
                    std::memcpy(&cand_cnt, sc.h_meta(), sizeof(uint32_t));
                    if (cand_cnt > bloom_cand_cap) {
                        const size_t exact_bytes =
                            static_cast<size_t>(cand_cnt) * sizeof(uint32_t);
                        d_cand_rows.Reset();
                        bloom1_ok =
                            tracker.CanReserve(exact_bytes + 4096u) &&
                            d_cand_rows.Alloc(exact_bytes, &tracker) &&
                            !HipFail(hipMemsetAsync(d_cand_cnt_ptr, 0, sizeof(uint32_t), stream));
                        if (bloom1_ok) {
                            dispatch_bloom(/*is_stage2=*/false, /*run_build=*/false,
                                           ctx.aggs.global_filter, d_act_rows, active_rows, bgrid,
                                           l1_word_mask, l2_word_mask, d_cand_rows.As<uint32_t>(),
                                           cand_cnt,
                                           d_cand_hashes.ptr ? d_cand_hashes.As<uint32_t>() : nullptr,
                                           hash_cache_cap);
                            bloom1_ok = !HipFail(hipGetLastError()) && SyncStream(stream);
                        }
                    }
                }
                if (bloom1_ok) {

                    // Stage 2 L2-Resident Bloom Cascade (0 extra Bloom VRAM, 0 false negatives!):
                    // Fires when Stage 1 survivors remain large (> 4M rows and < 65% of input),
                    // reusing a compact prefix of d_b1/d_b2 with an independent 64-bit seed and
                    // k=4 probes. When all Stage 1 survivors fit inside d_cand_hashes, Stage 2
                    // runs directly over the sequential 4B hash cache with ZERO key-column reads.
                    if (cand_cnt > 4000000u &&
                        static_cast<uint64_t>(cand_cnt) * 100ULL < active_rows * 65ULL) {
                        const uint32_t s2_target = static_cast<uint32_t>(NextPow2(std::max<uint64_t>(
                            static_cast<uint64_t>(kBloomMinWords),
                            (static_cast<uint64_t>(cand_cnt) * 6ULL + 63ULL) / 64ULL)));
                        const uint32_t s2_l1_w = std::min<uint32_t>(l1_words, s2_target);
                        const uint32_t s2_l2_w = std::min<uint32_t>(
                            l2_words, std::max<uint32_t>(kBloomMinWords, s2_l1_w >> 1u));
                        const size_t cand2_bytes =
                            static_cast<size_t>(cand_cnt) * sizeof(uint32_t);
                        DeviceBuf d_cand_rows2;
                        if (tracker.CanReserve(cand2_bytes + 4096u) &&
                            d_cand_rows2.Alloc(cand2_bytes, &tracker) &&
                            !HipFail(hipMemsetAsync(d_b1.ptr, 0,
                                                    static_cast<size_t>(s2_l1_w) * sizeof(uint64_t),
                                                    stream)) &&
                            !HipFail(hipMemsetAsync(d_b2.ptr, 0,
                                                    static_cast<size_t>(s2_l2_w) * sizeof(uint64_t),
                                                    stream)) &&
                            !HipFail(hipMemsetAsync(d_cand_cnt_ptr, 0, sizeof(uint32_t), stream))) {
                            const uint32_t bgrid2 = std::min<uint32_t>(
                                kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(cand_cnt)));
                            if (d_cand_hashes.ptr != nullptr && cand_cnt <= hash_cache_cap) {
                                A7BloomBuildHashOnlyKernel<<<bgrid2, kBlockThreads, 0, stream>>>(
                                    d_cand_hashes.As<uint32_t>(), static_cast<uint64_t>(cand_cnt),
                                    s2_l1_w - 1u, s2_l2_w - 1u, skip_l2_precheck,
                                    d_b1.As<uint64_t>(), d_b2.As<uint64_t>());
                                A7BloomFilterHashOnlyKernel<<<bgrid2, kBlockThreads, 0, stream>>>(
                                    d_cand_rows.As<uint32_t>(), d_cand_hashes.As<uint32_t>(),
                                    static_cast<uint64_t>(cand_cnt), s2_l2_w - 1u,
                                    d_b2.As<uint64_t>(), d_cand_rows2.As<uint32_t>(),
                                    d_cand_cnt_ptr);
                            } else {
                                dispatch_bloom(/*is_stage2=*/true, /*run_build=*/true,
                                               /*gf=*/nullptr, d_cand_rows.As<uint32_t>(),
                                               static_cast<uint64_t>(cand_cnt), bgrid2,
                                               s2_l1_w - 1u, s2_l2_w - 1u,
                                               d_cand_rows2.As<uint32_t>(), cand_cnt, nullptr, 0u);
                            }
                            uint32_t cand_cnt2 = 0u;
                            if (!HipFail(hipGetLastError()) &&
                                !HipFail(hipMemcpyAsync(sc.h_meta(), d_cand_cnt_ptr,
                                                        sizeof(uint32_t), hipMemcpyDeviceToHost,
                                                        stream)) &&
                                SyncStream(stream)) {
                                std::memcpy(&cand_cnt2, sc.h_meta(), sizeof(uint32_t));
                                d_cand_rows = std::move(d_cand_rows2);
                                cand_cnt = cand_cnt2;
                            }
                        }
                    }

                    d_cand_hashes.Reset();
                    d_b1.Reset();
                    d_b2.Reset();
                    if (cand_cnt == 0u && singleton_exact_eligible && needed_window <= 1048576ULL) {
                        // Zero multi-row candidates: every passing row is an exact singleton.
                        d_cand_rows.Reset();
                        const uint32_t need_singletons = static_cast<uint32_t>(needed_window);
                        DeviceBuf d_sing_rows;
                        auto *d_sing_cnt_ptr = reinterpret_cast<uint32_t *>(d_sc_stage);
                        if (d_sing_rows.Alloc(static_cast<size_t>(need_singletons) * sizeof(uint32_t),
                                              &tracker) &&
                            !HipFail(hipMemsetAsync(d_sing_cnt_ptr, 0, sizeof(uint32_t), stream))) {
                            const uint32_t sgrid = std::min<uint32_t>(512u, rgrid);
                            A7CollectSingletonsKernel<<<sgrid, kBlockThreads, 0, stream>>>(
                                ctx.aggs.global_filter, d_act_rows, nullptr, active_rows,
                                need_singletons, d_sing_rows.As<uint32_t>(), d_sing_cnt_ptr);
                            uint32_t h_sing_cnt = 0u;
                            if (!HipFail(hipGetLastError()) &&
                                !HipFail(hipMemcpyAsync(sc.h_meta(), d_sing_cnt_ptr,
                                                        sizeof(uint32_t), hipMemcpyDeviceToHost,
                                                        stream)) &&
                                SyncStream(stream)) {
                                std::memcpy(&h_sing_cnt, sc.h_meta(), sizeof(uint32_t));
                                const uint64_t collected = std::min<uint64_t>(
                                    static_cast<uint64_t>(h_sing_cnt), needed_window);
                                if (collected == 0ULL) {
                                    total_groups = 0ULL;
                                    bloom_verified = true;
                                } else {
                                    DeviceBuf d_new_rep;
                                    DeviceBuf d_new_soa;
                                    AggSoaSet new_soa{};
                                    const size_t new_soa_bytes =
                                        EstimateAggSoaBytes(ctx.aggs, collected, false);
                                    if (d_new_rep.Alloc(static_cast<size_t>(collected) *
                                                            sizeof(uint32_t),
                                                        &tracker) &&
                                        d_new_soa.Alloc(new_soa_bytes, &tracker)) {
                                        BumpAlloc nba(d_new_soa.As<uint8_t>(), d_new_soa.bytes);
                                        if (AllocAndInitAggSoa(ctx.aggs, collected, nba, stream,
                                                               new_soa, false)) {
                                            A7PopulateSingletonSoaKernel<<<
                                                std::max<uint32_t>(1u, GridBlocksFor(collected)),
                                                kBlockThreads, 0, stream>>>(
                                                ctx.aggs, d_sing_rows.As<uint32_t>(), collected, 0u,
                                                d_new_rep.As<uint32_t>(), new_soa);
                                            if (!HipFail(hipGetLastError())) {
                                                deferred_agg_bufs.push_back(std::move(d_sing_rows));
                                                deferred_sync_guard.Arm(stream);
                                                d_rep_rows = std::move(d_new_rep);
                                                d_soa_buf = std::move(d_new_soa);
                                                soa = new_soa;
                                                total_groups = collected;
                                                bloom_verified = true;
                                            } else {
                                                (void)SyncStream(stream);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    } else if (cand_cnt > 0u && static_cast<uint64_t>(cand_cnt) < active_rows) {
                        const uint64_t cand_ndv_est =
                            std::min<uint64_t>(static_cast<uint64_t>(cand_cnt), 16777216ULL);
                        // Pass d_row_gids_out = nullptr unless deferring non-ordering distinct so
                        // pure COUNT(*) and fused multi-agg run single-pass without d_row_slots.
                        const int32_t arc = AggregateRowsIntoSoa(
                            stream, sc.h_meta(), ctx, d_cand_rows.As<uint32_t>(), cand_cnt,
                            nullptr, cand_ndv_est, total_groups, d_rep_rows, d_soa_buf, soa,
                            tracker, pass1_row_gids_out, &deferred_agg_bufs,
                            defer_non_order_distinct);
                        if (!deferred_agg_bufs.empty()) deferred_sync_guard.Arm(stream);
                        if (arc == TQEX_GAGG_OK && total_groups > 0ULL) {
                            auto *d_ge2_ptr = reinterpret_cast<uint32_t *>(d_sc_stage);
                            if (d_sc_stage_cap >= sizeof(uint32_t) &&
                                !HipFail(hipMemsetAsync(d_ge2_ptr, 0, sizeof(uint32_t), stream))) {
                                A7CountGeThreshGroupsKernel<<<std::max<uint32_t>(
                                                                  1u, GridBlocksFor(total_groups)),
                                                              kBlockThreads, 0, stream>>>(
                                    soa.ptrs[order_idx].u64_a, total_groups, 2ULL, d_ge2_ptr);
                                uint32_t ge2 = 0u;
                                if (!HipFail(hipGetLastError()) &&
                                    !HipFail(hipMemcpyAsync(sc.h_meta(), d_ge2_ptr, sizeof(uint32_t),
                                                            hipMemcpyDeviceToHost, stream)) &&
                                    SyncStream(stream)) {
                                    flush_deferred_after_sync();
                                    ctx.pending_default_stream_work = false;
                                    std::memcpy(&ge2, sc.h_meta(), sizeof(uint32_t));
                                    if (static_cast<uint64_t>(ge2) >= needed_window) {
                                        bloom_verified = true;
                                        if (defer_non_order_distinct &&
                                            (d_deferred_row_gids.ptr != nullptr ||
                                             defer_inline64_zero_slots)) {
                                            d_deferred_row_ids_owner = std::move(d_cand_rows);
                                            d_deferred_row_ids =
                                                d_deferred_row_ids_owner.As<uint32_t>();
                                            d_deferred_global_filter = nullptr;
                                            deferred_num_rows = static_cast<uint64_t>(cand_cnt);
                                            has_deferred_distinct = true;
                                        }
                                    } else if (singleton_exact_eligible &&
                                               (needed_window - static_cast<uint64_t>(ge2)) <=
                                                   1048576ULL &&
                                               ge2 <= (1u << 20u)) {
                                        // Exact multi-row + singleton path WITHOUT re-running
                                        // AggregateRowsIntoSoa: every multi-row group (count >= 2)
                                        // is already exact in [0..total_groups); build a tiny probe
                                        // table of ONLY the `ge2` keys and collect `need_singletons`
                                        // exact singleton rows (count == 1) in O(need_singletons)!
                                        if (!(defer_non_order_distinct && ge2 > 0u &&
                                              (d_deferred_row_gids.ptr != nullptr ||
                                               defer_inline64_zero_slots))) {
                                            d_cand_rows.Reset();
                                            d_deferred_row_gids.Reset();
                                        }
                                        const uint32_t need_singletons = static_cast<uint32_t>(
                                            needed_window - static_cast<uint64_t>(ge2));
                                        const uint64_t ptab_cap =
                                            (ge2 > 0u)
                                                ? NextPow2(std::max<uint64_t>(
                                                      64ULL, static_cast<uint64_t>(ge2) * 4ULL))
                                                : 0ULL;
                                        const size_t ptab_bytes =
                                            static_cast<size_t>(ptab_cap) * sizeof(uint64_t);
                                        DeviceBuf d_ge2_gids;
                                        DeviceBuf d_ge2_cur;
                                        DeviceBuf d_ge2_ht;
                                        DeviceBuf d_sing_rows;
                                        DeviceBuf d_sing_cnt;
                                        const bool alloc_ok =
                                            (ge2 == 0u ||
                                             (tracker.CanReserve(ptab_bytes + 65536u) &&
                                              d_ge2_gids.Alloc(static_cast<size_t>(ge2) *
                                                                   sizeof(uint32_t),
                                                               &tracker) &&
                                              d_ge2_cur.Alloc(sizeof(uint32_t), &tracker) &&
                                              d_ge2_ht.Alloc(ptab_bytes, &tracker) &&
                                              !HipFail(hipMemsetAsync(d_ge2_cur.ptr, 0,
                                                                      sizeof(uint32_t), stream)) &&
                                              !HipFail(hipMemsetAsync(d_ge2_ht.ptr, 0xFF,
                                                                      ptab_bytes, stream)))) &&
                                            d_sing_rows.Alloc(static_cast<size_t>(need_singletons) *
                                                                  sizeof(uint32_t),
                                                              &tracker) &&
                                            d_sing_cnt.Alloc(sizeof(uint32_t), &tracker) &&
                                            !HipFail(hipMemsetAsync(d_sing_cnt.ptr, 0,
                                                                    sizeof(uint32_t), stream));
                                        if (alloc_ok) {
                                            bool probe_ok = true;
                                            if (ge2 > 0u) {
                                                A7CollectGe2GidsKernel<<<
                                                    std::max<uint32_t>(
                                                        1u, GridBlocksFor(total_groups)),
                                                    kBlockThreads, 0, stream>>>(
                                                    soa.ptrs[order_idx].u64_a, total_groups, ge2,
                                                    d_ge2_gids.As<uint32_t>(),
                                                    d_ge2_cur.As<uint32_t>());
                                                const uint32_t pgrid =
                                                    std::max<uint32_t>(1u, GridBlocksFor(ge2));
                                                A7BuildGe2ProbeTableKernel<<<pgrid, kBlockThreads,
                                                                             0, stream>>>(
                                                    ctx.keys, key_hash_mode,
                                                    d_rep_rows.As<uint32_t>(),
                                                    d_ge2_gids.As<uint32_t>(), ge2,
                                                    d_ge2_ht.As<uint64_t>(), ptab_cap - 1ULL);
                                                if (HipFail(hipGetLastError())) probe_ok = false;
                                            }
                                            if (probe_ok) {
                                                const uint32_t sgrid = std::min<uint32_t>(512u, rgrid);
                                                A7CollectSingletonsExcludeGe2Kernel<<<
                                                    sgrid, kBlockThreads, 0, stream>>>(
                                                    ctx.keys, key_hash_mode, ctx.aggs.global_filter,
                                                    d_act_rows, active_rows,
                                                    d_ge2_ht.ptr ? d_ge2_ht.As<uint64_t>() : nullptr,
                                                    (ptab_cap > 0ULL) ? (ptab_cap - 1ULL) : 0ULL,
                                                    need_singletons, d_sing_rows.As<uint32_t>(),
                                                    d_sing_cnt.As<uint32_t>());
                                                uint32_t h_sing_cnt = 0u;
                                                if (!HipFail(hipGetLastError()) &&
                                                    !HipFail(hipMemcpyAsync(sc.h_meta(),
                                                                            d_sing_cnt.ptr,
                                                                            sizeof(uint32_t),
                                                                            hipMemcpyDeviceToHost,
                                                                            stream)) &&
                                                    SyncStream(stream)) {
                                                    std::memcpy(&h_sing_cnt, sc.h_meta(),
                                                                sizeof(uint32_t));
                                                    d_ge2_ht.Reset();
                                                    d_ge2_cur.Reset();
                                                    const uint64_t collected = std::min<uint64_t>(
                                                        static_cast<uint64_t>(h_sing_cnt),
                                                        static_cast<uint64_t>(need_singletons));
                                                    const uint64_t final_groups =
                                                        static_cast<uint64_t>(ge2) + collected;
                                                    if (final_groups == 0ULL) {
                                                        total_groups = 0ULL;
                                                        bloom_verified = true;
                                                    } else {
                                                        DeviceBuf d_new_rep;
                                                        DeviceBuf d_new_soa;
                                                        AggSoaSet new_soa{};
                                                        const size_t new_soa_bytes =
                                                            EstimateAggSoaBytes(ctx.aggs,
                                                                                final_groups,
                                                                                false);
                                                        const bool out_alloc_ok =
                                                            d_new_rep.Alloc(
                                                                static_cast<size_t>(final_groups) *
                                                                    sizeof(uint32_t),
                                                                &tracker) &&
                                                            d_new_soa.Alloc(new_soa_bytes,
                                                                            &tracker);
                                                        if (out_alloc_ok) {
                                                            BumpAlloc nba(d_new_soa.As<uint8_t>(),
                                                                          d_new_soa.bytes);
                                                            if (AllocAndInitAggSoa(ctx.aggs,
                                                                                   final_groups,
                                                                                   nba, stream,
                                                                                   new_soa,
                                                                                   false)) {
                                                                bool copy_ok = true;
                                                                if (ge2 > 0u) {
                                                                    A7CopySelectedGroupsSoaKernel<<<
                                                                        std::max<uint32_t>(
                                                                            1u, GridBlocksFor(ge2)),
                                                                        kBlockThreads, 0, stream>>>(
                                                                        ctx.aggs,
                                                                        d_rep_rows.As<uint32_t>(),
                                                                        soa,
                                                                        d_ge2_gids.As<uint32_t>(),
                                                                        ge2,
                                                                        d_new_rep.As<uint32_t>(),
                                                                        new_soa);
                                                                    if (HipFail(hipGetLastError())) {
                                                                        copy_ok = false;
                                                                    }
                                                                    if (copy_ok &&
                                                                        defer_non_order_distinct &&
                                                                        (d_deferred_row_gids.ptr !=
                                                                             nullptr ||
                                                                         defer_inline64_zero_slots)) {
                                                                        int32_t drc = TQEX_GAGG_OK;
                                                                        if (defer_inline64_zero_slots &&
                                                                            d_deferred_row_gids.ptr ==
                                                                                nullptr) {
                                                                            drc = ComputeDeferredTopKInline64Distinct(
                                                                                stream, sc.h_meta(),
                                                                                d_sc_stage,
                                                                                d_sc_stage_cap, ctx,
                                                                                key_pair32, nullptr,
                                                                                d_cand_rows
                                                                                    .As<uint32_t>(),
                                                                                static_cast<
                                                                                    uint64_t>(
                                                                                    cand_cnt),
                                                                                d_ge2_gids
                                                                                    .As<uint32_t>(),
                                                                                d_new_rep
                                                                                    .As<uint32_t>(),
                                                                                static_cast<
                                                                                    uint64_t>(ge2),
                                                                                /*scatter_into_old_soa=*/
                                                                                false, new_soa,
                                                                                tracker);
                                                                        } else {
                                                                            drc = ComputeDeferredDistinctForSelectedGroups(
                                                                                stream, sc.h_meta(),
                                                                                d_sc_stage,
                                                                                d_sc_stage_cap, ctx,
                                                                                nullptr,
                                                                                d_cand_rows
                                                                                    .As<uint32_t>(),
                                                                                d_deferred_row_gids
                                                                                    .As<uint32_t>(),
                                                                                static_cast<
                                                                                    uint64_t>(
                                                                                    cand_cnt),
                                                                                total_groups,
                                                                                d_ge2_gids
                                                                                    .As<uint32_t>(),
                                                                                static_cast<
                                                                                    uint64_t>(ge2),
                                                                                /*scatter_into_old_soa=*/
                                                                                false, new_soa,
                                                                                tracker);
                                                                        }
                                                                        d_deferred_row_gids.Reset();
                                                                        d_cand_rows.Reset();
                                                                        if (drc != TQEX_GAGG_OK) {
                                                                            copy_ok = false;
                                                                        }
                                                                    }
                                                                }
                                                                if (copy_ok && collected > 0ULL) {
                                                                    A7PopulateSingletonSoaKernel<<<
                                                                        std::max<uint32_t>(
                                                                            1u, GridBlocksFor(
                                                                                    collected)),
                                                                        kBlockThreads, 0, stream>>>(
                                                                        ctx.aggs,
                                                                        d_sing_rows.As<uint32_t>(),
                                                                        collected, ge2,
                                                                        d_new_rep.As<uint32_t>(),
                                                                        new_soa);
                                                                    if (HipFail(hipGetLastError())) {
                                                                        copy_ok = false;
                                                                    }
                                                                }
                                                                if (copy_ok) {
                                                                    if (d_rep_rows.ptr)
                                                                        deferred_agg_bufs.push_back(
                                                                            std::move(d_rep_rows));
                                                                    if (d_soa_buf.ptr)
                                                                        deferred_agg_bufs.push_back(
                                                                            std::move(d_soa_buf));
                                                                    if (d_ge2_gids.ptr)
                                                                        deferred_agg_bufs.push_back(
                                                                            std::move(d_ge2_gids));
                                                                    if (d_sing_rows.ptr)
                                                                        deferred_agg_bufs.push_back(
                                                                            std::move(d_sing_rows));
                                                                    deferred_sync_guard.Arm(stream);
                                                                    d_rep_rows =
                                                                        std::move(d_new_rep);
                                                                    d_soa_buf =
                                                                        std::move(d_new_soa);
                                                                    soa = new_soa;
                                                                    total_groups = final_groups;
                                                                    bloom_verified = true;
                                                                } else {
                                                                    (void)SyncStream(stream);
                                                                }
                                                            } else {
                                                                (void)SyncStream(stream);
                                                            }
                                                        }
                                                    }
                                                } else {
                                                    (void)SyncStream(stream);
                                                }
                                            } else {
                                                (void)SyncStream(stream);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        if (!bloom_verified) {
                            sync_and_flush_deferred();
                            d_deferred_row_gids.Reset();
                            d_deferred_row_ids_owner.Reset();
                            has_deferred_distinct = false;
                        }
                    }
                }
            }
        }
    }

    if (!bloom_verified) {
        sync_and_flush_deferred();
        d_deferred_row_gids.Reset();
        d_deferred_row_ids_owner.Reset();
        has_deferred_distinct = false;
        d_rep_rows.Reset();
        d_soa_buf.Reset();
        const uint64_t hint_base = (plan->ndv_hint > 0ULL) ? plan->ndv_hint : low_ndv_hint;
        const uint64_t full_ndv_est =
            (hint_base > 0ULL) ? std::min<uint64_t>(hint_base, active_rows) : 0ULL;
        const int32_t arc = AggregateRowsIntoSoa(
            stream, sc.h_meta(), ctx, d_act_rows, active_rows, ctx.aggs.global_filter, full_ndv_est,
            total_groups, d_rep_rows, d_soa_buf, soa, tracker, pass1_row_gids_out,
            &deferred_agg_bufs, defer_non_order_distinct);
        if (!deferred_agg_bufs.empty()) deferred_sync_guard.Arm(stream);
        if (arc != TQEX_GAGG_OK) return arc;
        if (defer_non_order_distinct &&
            (d_deferred_row_gids.ptr != nullptr || defer_inline64_zero_slots)) {
            d_deferred_row_ids = d_act_rows;
            d_deferred_global_filter = ctx.aggs.global_filter;
            deferred_num_rows = active_rows;
            has_deferred_distinct = true;
        }
    }

    if (total_groups == 0ULL) {
        return FinalizeEmptyResult(stream, ctx, TQEX_GAGG_VARIANT_A7_BLOOM_TOPK, result);
    }

    const uint64_t offset = (plan->has_limit != 0u) ? plan->offset_m : 0ULL;
    const uint64_t limit = (plan->has_limit != 0u) ? plan->limit_k : total_groups;
    if (offset >= total_groups || limit == 0ULL) {
        return FinalizeEmptyResult(stream, ctx, TQEX_GAGG_VARIANT_A7_BLOOM_TOPK, result);
    }
    const uint64_t out_groups = std::min<uint64_t>(limit, total_groups - offset);
    if (out_groups > result->capacity_groups) return TQEX_GAGG_ERR_BUFFER_TOO_SMALL;

    // Stage 2: Exact Top-K ordering by order_idx (DESC/ASC, NULLS LAST, NaN > +Inf) + LIMIT/OFFSET.
    // For large total_groups (> 65536) and small bounded window (limit + offset <= 4096) on numeric
    // primary order columns, run GPU MSB radix-select pre-filtering to isolate <= 32768 candidates
    // before exact MergeSortPairs (avoids O(G log G) full sort over millions of groups!).
    A7GroupOrderLess cmp{ctx.aggs.aggs[order_idx], soa.ptrs[order_idx], plan->order_desc};
    const bool is_varchar_order = IsVarcharMinMaxAgg(ctx.aggs.aggs[order_idx]);
    const bool use_radix_prefilter =
        limit_sum_safe && (needed_window > 0ULL) && (needed_window <= 4096ULL) &&
        (total_groups > 65536ULL) && !is_varchar_order;
    bool sorted_ready = false;

    if (use_radix_prefilter) {
        const uint64_t need_k = std::min<uint64_t>(needed_window, total_groups);
        const bool is_i128_order =
            (order_op == TQEX_GAGG_OP_SUM_I128) ||
            (IsMinMaxOp(order_op) && ctx.aggs.aggs[order_idx].val_col.dtype == TQEX_TCR_I128);
        constexpr uint32_t kShifts[6] = {53u, 42u, 31u, 20u, 9u, 0u};
        constexpr uint32_t kBins[6] = {2048u, 2048u, 2048u, 2048u, 2048u, 512u};

        BumpAlloc radix_ba(d_sc_stage, d_sc_stage_cap);
        auto *d_hist_ptr = radix_ba.Alloc<uint32_t>(2048u);
        auto *d_ctrl_ptr = radix_ba.Alloc<uint32_t>(2u);
        if (d_hist_ptr && d_ctrl_ptr) {
            const auto *h_hist = reinterpret_cast<const uint32_t *>(sc.h_meta());
            const uint32_t ggrid = std::max<uint32_t>(1u, GridBlocksFor(total_groups));

            uint8_t collect_mode = 2u;
            uint64_t thresh_k0 = 0ULL;
            uint64_t thresh_k1 = 0ULL;
            uint32_t tie_budget = 0u;
            bool radix_ok = true;

            uint64_t prefix_mask = 0ULL;
            uint64_t prefix_val = 0ULL;
            uint64_t fixed_lt = 0ULL;
            uint64_t rem_k = need_k;
            bool early_done = false;

            for (uint32_t pass = 0u; pass < 6u; ++pass) {
                const uint32_t nb = kBins[pass];
                const uint32_t shift = kShifts[pass];
                const uint32_t bmask = nb - 1u;
                if (HipFail(hipMemsetAsync(d_hist_ptr, 0, static_cast<size_t>(nb) * sizeof(uint32_t),
                                           stream))) {
                    radix_ok = false;
                    break;
                }
                A7RadixHistPassKernel<<<ggrid, kBlockThreads, 0, stream>>>(
                    ctx.aggs.aggs[order_idx], soa.ptrs[order_idx], total_groups, plan->order_desc,
                    0u, 0ULL, prefix_mask, prefix_val, shift, bmask, nb, d_hist_ptr);
                if (HipFail(hipGetLastError()) ||
                    HipFail(hipMemcpyAsync(sc.h_meta(), d_hist_ptr,
                                           static_cast<size_t>(nb) * sizeof(uint32_t),
                                           hipMemcpyDeviceToHost, stream)) ||
                    !SyncStream(stream)) {
                    radix_ok = false;
                    break;
                }
                if (pass == 0u) {
                    flush_deferred_after_sync();
                    uint64_t n_valid = 0ULL;
                    for (uint32_t b = 0u; b < nb; ++b) n_valid += static_cast<uint64_t>(h_hist[b]);
                    if (n_valid < need_k) {
                        collect_mode = 0u;
                        tie_budget = static_cast<uint32_t>(need_k - n_valid);
                        early_done = true;
                        break;
                    }
                }
                uint64_t cum = 0ULL;
                uint32_t hit_b = nb - 1u;
                for (uint32_t b = 0u; b < nb; ++b) {
                    const uint64_t c = static_cast<uint64_t>(h_hist[b]);
                    if (cum + c >= rem_k) {
                        hit_b = b;
                        break;
                    }
                    cum += c;
                }
                const uint64_t bin_cnt = static_cast<uint64_t>(h_hist[hit_b]);
                const uint64_t total_le = fixed_lt + cum + bin_cnt;
                const uint64_t low_ones = (shift == 0u) ? 0ULL : ((1ULL << shift) - 1ULL);
                const uint64_t upper_k0 =
                    prefix_val | (static_cast<uint64_t>(hit_b) << shift) | low_ones;
                if (total_le <= kA7RadixMaxCands) {
                    collect_mode = 1u;
                    thresh_k0 = upper_k0;
                    early_done = true;
                    break;
                }
                fixed_lt += cum;
                rem_k -= cum;
                prefix_val |= (static_cast<uint64_t>(hit_b) << shift);
                prefix_mask |= (static_cast<uint64_t>(bmask) << shift);
            }

            if (radix_ok && !early_done) {
                thresh_k0 = prefix_val;
                if (!is_i128_order) {
                    collect_mode = 2u;
                    tie_budget = static_cast<uint32_t>(need_k - fixed_lt);
                } else {
                    // Refine I128 lower 64 bits among groups tied on upper 64 bits (thresh_k0).
                    uint64_t lo_mask = 0ULL;
                    uint64_t lo_val = 0ULL;
                    uint64_t lo_fixed_lt = 0ULL;
                    uint64_t lo_rem_k = need_k - fixed_lt;
                    bool lo_early = false;
                    for (uint32_t pass = 0u; pass < 6u; ++pass) {
                        const uint32_t nb = kBins[pass];
                        const uint32_t shift = kShifts[pass];
                        const uint32_t bmask = nb - 1u;
                        if (HipFail(hipMemsetAsync(d_hist_ptr, 0,
                                                   static_cast<size_t>(nb) * sizeof(uint32_t),
                                                   stream))) {
                            radix_ok = false;
                            break;
                        }
                        A7RadixHistPassKernel<<<ggrid, kBlockThreads, 0, stream>>>(
                            ctx.aggs.aggs[order_idx], soa.ptrs[order_idx], total_groups,
                            plan->order_desc, 1u, thresh_k0, lo_mask, lo_val, shift, bmask, nb,
                            d_hist_ptr);
                        if (HipFail(hipGetLastError()) ||
                            HipFail(hipMemcpyAsync(sc.h_meta(), d_hist_ptr,
                                                   static_cast<size_t>(nb) * sizeof(uint32_t),
                                                   hipMemcpyDeviceToHost, stream)) ||
                            !SyncStream(stream)) {
                            radix_ok = false;
                            break;
                        }
                        uint64_t cum = 0ULL;
                        uint32_t hit_b = nb - 1u;
                        for (uint32_t b = 0u; b < nb; ++b) {
                            const uint64_t c = static_cast<uint64_t>(h_hist[b]);
                            if (cum + c >= lo_rem_k) {
                                hit_b = b;
                                break;
                            }
                            cum += c;
                        }
                        const uint64_t bin_cnt = static_cast<uint64_t>(h_hist[hit_b]);
                        const uint64_t total_le = fixed_lt + lo_fixed_lt + cum + bin_cnt;
                        const uint64_t low_ones = (shift == 0u) ? 0ULL : ((1ULL << shift) - 1ULL);
                        const uint64_t upper_k1 =
                            lo_val | (static_cast<uint64_t>(hit_b) << shift) | low_ones;
                        if (total_le <= kA7RadixMaxCands) {
                            collect_mode = 3u;
                            thresh_k1 = upper_k1;
                            lo_early = true;
                            break;
                        }
                        lo_fixed_lt += cum;
                        lo_rem_k -= cum;
                        lo_val |= (static_cast<uint64_t>(hit_b) << shift);
                        lo_mask |= (static_cast<uint64_t>(bmask) << shift);
                    }
                    if (radix_ok && !lo_early) {
                        collect_mode = 4u;
                        thresh_k1 = lo_val;
                        tie_budget = static_cast<uint32_t>(need_k - fixed_lt - lo_fixed_lt);
                    }
                }
            }

            if (radix_ok) {
                const uint32_t cand_cap = static_cast<uint32_t>(kA7RadixMaxCands);
                DeviceBuf d_cands;
                if (d_cands.Alloc(static_cast<size_t>(cand_cap) * sizeof(uint32_t), &tracker) &&
                    !HipFail(hipMemsetAsync(d_ctrl_ptr, 0, 2u * sizeof(uint32_t), stream))) {
                    A7CollectTopKCandsKernel<<<ggrid, kBlockThreads, 0, stream>>>(
                        ctx.aggs.aggs[order_idx], soa.ptrs[order_idx], total_groups,
                        plan->order_desc, collect_mode, thresh_k0, thresh_k1, tie_budget, cand_cap,
                        d_cands.As<uint32_t>(), d_ctrl_ptr);
                    uint32_t cand_n = 0u;
                    if (!HipFail(hipGetLastError()) &&
                        !HipFail(hipMemcpyAsync(sc.h_meta(), d_ctrl_ptr, sizeof(uint32_t),
                                                hipMemcpyDeviceToHost, stream)) &&
                        SyncStream(stream)) {
                        std::memcpy(&cand_n, sc.h_meta(), sizeof(uint32_t));
                        if (cand_n >= offset + out_groups && cand_n <= cand_cap) {
                            const size_t cn = static_cast<size_t>(cand_n);
                            size_t stmp = 0u;
                            if (d_sort_dummy.Alloc(cn, &tracker) &&
                                !HipFail(tqex_tcr_prim::MergeSortPairs(
                                    nullptr, stmp, d_cands.As<uint32_t>(),
                                    d_sort_dummy.As<uint8_t>(), cn, cmp, nullptr))) {
                                if (d_sort_tmp.Alloc(std::max<size_t>(kScratchAlign, stmp),
                                                     &tracker)) {
                                    size_t ex = d_sort_tmp.bytes;
                                    if (!HipFail(tqex_tcr_prim::MergeSortPairs(
                                            d_sort_tmp.ptr, ex, d_cands.As<uint32_t>(),
                                            d_sort_dummy.As<uint8_t>(), cn, cmp, stream))) {
                                        deferred_sync_guard.Arm(stream);
                                        d_sorted_gids = std::move(d_cands);
                                        sorted_ready = true;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if (!sorted_ready) {
        const size_t ng = static_cast<size_t>(total_groups);
        if (!d_sorted_gids.Alloc(ng * sizeof(uint32_t), &tracker) ||
            !d_sort_dummy.Alloc(ng, &tracker)) {
            return TQEX_GAGG_ERR_DEVICE_ALLOC;
        }
        FillArangeU32Kernel<<<std::max<uint32_t>(1u, GridBlocksFor(ng)), kBlockThreads, 0,
                              stream>>>(d_sorted_gids.As<uint32_t>(), ng);
        size_t stmp = 0u;
        if (HipFail(tqex_tcr_prim::MergeSortPairs(nullptr, stmp, d_sorted_gids.As<uint32_t>(),
                                                  d_sort_dummy.As<uint8_t>(), ng, cmp, nullptr))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        if (!d_sort_tmp.Alloc(std::max<size_t>(kScratchAlign, stmp), &tracker)) {
            return TQEX_GAGG_ERR_DEVICE_ALLOC;
        }
        size_t ex = d_sort_tmp.bytes;
        if (HipFail(tqex_tcr_prim::MergeSortPairs(d_sort_tmp.ptr, ex, d_sorted_gids.As<uint32_t>(),
                                                  d_sort_dummy.As<uint8_t>(), ng, cmp, stream))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        deferred_sync_guard.Arm(stream);
    }

    if (!d_sel_reps.Alloc(static_cast<size_t>(out_groups) * sizeof(uint32_t), &tracker)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }
    const uint32_t *d_sel_gids = d_sorted_gids.As<uint32_t>() + offset;
    GatherU32Kernel<<<std::max<uint32_t>(1u, GridBlocksFor(out_groups)), kBlockThreads, 0,
                      stream>>>(d_rep_rows.As<uint32_t>(), d_sel_gids, out_groups,
                                d_sel_reps.As<uint32_t>());
    if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;

    if (has_deferred_distinct) {
        int32_t drc = TQEX_GAGG_OK;
        if (defer_inline64_zero_slots && d_deferred_row_gids.ptr == nullptr) {
            drc = ComputeDeferredTopKInline64Distinct(
                stream, sc.h_meta(), d_sc_stage, d_sc_stage_cap, ctx, key_pair32,
                d_deferred_global_filter, d_deferred_row_ids, deferred_num_rows, d_sel_gids,
                d_sel_reps.As<uint32_t>(), out_groups, /*scatter_into_old_soa=*/true, soa, tracker);
            if (drc == TQEX_GAGG_OK) flush_deferred_after_sync();
        } else if (d_deferred_row_gids.ptr != nullptr) {
            drc = ComputeDeferredDistinctForSelectedGroups(
                stream, sc.h_meta(), d_sc_stage, d_sc_stage_cap, ctx, d_deferred_global_filter,
                d_deferred_row_ids, d_deferred_row_gids.As<uint32_t>(), deferred_num_rows,
                total_groups, d_sel_gids, out_groups, /*scatter_into_old_soa=*/true, soa, tracker);
        }
        d_deferred_row_gids.Reset();
        d_deferred_row_ids_owner.Reset();
        if (drc != TQEX_GAGG_OK) return drc;
    }

    const int32_t mrc = MaterializeFinalOutputs(stream, sc.h_meta(), ctx, out_groups,
                                                d_sel_reps.As<uint32_t>(), soa, d_sel_gids,
                                                /*use_welford_soa=*/false, result, tracker);
    if (mrc != TQEX_GAGG_OK) return mrc;
    deferred_sync_guard.Disarm();
    result->executed_variant = TQEX_GAGG_VARIANT_A7_BLOOM_TOPK;
    result->spill_triggered = 0u;
    result->partitions_processed = 0u;
    return TQEX_GAGG_OK;
}

// ---------------------------------------------------------------------------
// Variant A8: 2-Path Exact Unordered LIMIT K (Early-Stop Discovery + Exact Full Probe)
// ---------------------------------------------------------------------------

int32_t RunA8UnorderedLimit(const GaggResolvedContext &ctx, const TqexGroupAggPlanDesc *plan,
                            TqexGroupAggResultDesc *result, int32_t device_id,
                            ScratchBudgetTracker &tracker) {
    DefaultStreamFence fence;
    auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::FAST, 4096u,
                                                   device_id);
    if (!sc || !sc.Ensure(4096u, 4096u, device_id)) return TQEX_GAGG_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream, ctx.caller_stream)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;

    const uint64_t active_rows = ctx.active_row_count;
    const uint32_t *d_act_rows = ctx.d_active_rows;
    if (active_rows == 0ULL || (plan->has_limit != 0u && plan->limit_k == 0ULL)) {
        return FinalizeEmptyResult(stream, ctx, TQEX_GAGG_VARIANT_A8_UNORDERED_LIMIT, result);
    }

    const uint64_t target_u64 =
        (plan->has_limit != 0u) ? (plan->limit_k + plan->offset_m) : result->capacity_groups;
    if (target_u64 == 0ULL) {
        return FinalizeEmptyResult(stream, ctx, TQEX_GAGG_VARIANT_A8_UNORDERED_LIMIT, result);
    }
    const uint32_t target = static_cast<uint32_t>(std::min<uint64_t>(target_u64, active_rows));

    // Path 1: Early-stop group discovery in exponentially growing tiles (stops immediately on
    // high-NDV inputs while bounding driver syncs on low-NDV inputs to O(log N + N/4M)).
    const uint64_t disc_cap = NextPow2(std::max<uint64_t>(64ULL, static_cast<uint64_t>(target) * 4ULL));
    DeviceBuf d_disc_entries;
    if (!d_disc_entries.Alloc(static_cast<size_t>(disc_cap) * sizeof(uint64_t), &tracker)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }
    auto *d_found_cnt_ptr = reinterpret_cast<uint32_t *>(sc.d_base());
    if (HipFail(hipMemsetAsync(d_disc_entries.ptr, 0xFF,
                               static_cast<size_t>(disc_cap) * sizeof(uint64_t), stream)) ||
        HipFail(hipMemsetAsync(d_found_cnt_ptr, 0, sizeof(uint32_t), stream))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }

    uint64_t disc_tile = 4096ULL;
    uint32_t h_found = 0u;
    for (uint64_t start = 0ULL; start < active_rows; ) {
        const uint64_t m = std::min<uint64_t>(disc_tile, active_rows - start);
        A8EarlyStopDiscoverKernel<<<std::max<uint32_t>(1u, GridBlocksFor(m)), kBlockThreads, 0,
                                    stream>>>(ctx.keys, ctx.aggs.global_filter, d_act_rows, start,
                                              m, target, d_disc_entries.As<uint64_t>(),
                                              disc_cap - 1ULL, d_found_cnt_ptr);
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(sc.h_meta(), d_found_cnt_ptr, sizeof(uint32_t),
                                   hipMemcpyDeviceToHost, stream)) ||
            !SyncStream(stream)) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        std::memcpy(&h_found, sc.h_meta(), sizeof(uint32_t));
        if (h_found >= target) break;
        start += m;
        if (disc_tile < 4194304ULL) {
            disc_tile = std::min<uint64_t>(disc_tile * 4ULL, 4194304ULL);
        }
    }

    if (h_found == 0u) {
        return FinalizeEmptyResult(stream, ctx, TQEX_GAGG_VARIANT_A8_UNORDERED_LIMIT, result);
    }

    // Compact discovered representative rows and apply [offset, offset + limit_k).
    DeviceBuf d_all_reps;
    if (!d_all_reps.Alloc(static_cast<size_t>(disc_cap) * sizeof(uint32_t), &tracker)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }
    if (HipFail(hipMemsetAsync(d_found_cnt_ptr, 0, sizeof(uint32_t), stream))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
    LocalCompactSlotsKernel<<<std::max<uint32_t>(1u, GridBlocksFor(disc_cap)), kBlockThreads, 0,
                              stream>>>(d_disc_entries.As<uint64_t>(), disc_cap, nullptr,
                                        d_all_reps.As<uint32_t>(), d_found_cnt_ptr);
    uint32_t actual_found = 0u;
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(sc.h_meta(), d_found_cnt_ptr, sizeof(uint32_t),
                               hipMemcpyDeviceToHost, stream)) ||
        !SyncStream(stream)) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
    std::memcpy(&actual_found, sc.h_meta(), sizeof(uint32_t));
    d_disc_entries.Reset();

    const uint64_t kept_total = std::min<uint64_t>(actual_found, target_u64);
    if (actual_found > kept_total && actual_found <= 4096u) {
        std::vector<uint32_t> h_reps(actual_found);
        if (!HipFail(hipMemcpyAsync(h_reps.data(), d_all_reps.ptr,
                                    static_cast<size_t>(actual_found) * sizeof(uint32_t),
                                    hipMemcpyDeviceToHost, stream)) &&
            SyncStream(stream)) {
            std::sort(h_reps.begin(), h_reps.end());
            (void)hipMemcpyAsync(d_all_reps.ptr, h_reps.data(),
                                 static_cast<size_t>(kept_total) * sizeof(uint32_t),
                                 hipMemcpyHostToDevice, stream);
        }
    }
    const uint64_t offset = (plan->has_limit != 0u) ? plan->offset_m : 0ULL;
    if (offset >= kept_total) {
        return FinalizeEmptyResult(stream, ctx, TQEX_GAGG_VARIANT_A8_UNORDERED_LIMIT, result);
    }
    const uint64_t out_groups =
        (plan->has_limit != 0u) ? std::min<uint64_t>(plan->limit_k, kept_total - offset) : kept_total;
    if (out_groups > result->capacity_groups) return TQEX_GAGG_ERR_BUFFER_TOO_SMALL;

    const uint32_t *d_kept_reps = d_all_reps.As<uint32_t>() + offset;

    // Path 2: Build compact read-only probe table for ONLY those `out_groups` groups and perform
    // 100% exact full-table aggregation!
    const uint64_t ro_cap = NextPow2(std::max<uint64_t>(64ULL, out_groups * 4ULL));
    DeviceBuf d_ro_entries;
    DeviceBuf d_ro_gid;
    if (!d_ro_entries.Alloc(static_cast<size_t>(ro_cap) * sizeof(uint64_t), &tracker) ||
        !d_ro_gid.Alloc(static_cast<size_t>(ro_cap) * sizeof(uint32_t), &tracker)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }
    if (HipFail(hipMemsetAsync(d_ro_entries.ptr, 0xFF,
                               static_cast<size_t>(ro_cap) * sizeof(uint64_t), stream))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
    A8BuildReadOnlyProbeKernel<<<std::max<uint32_t>(1u, GridBlocksFor(out_groups)), kBlockThreads,
                                 0, stream>>>(ctx.keys, d_kept_reps, out_groups,
                                              d_ro_entries.As<uint64_t>(), d_ro_gid.As<uint32_t>(),
                                              ro_cap - 1ULL);
    if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;

    const size_t soa_bytes = EstimateAggSoaBytes(ctx.aggs, out_groups, /*alloc_welford=*/false);
    DeviceBuf d_soa_buf;
    if (!d_soa_buf.Alloc(soa_bytes, &tracker)) return TQEX_GAGG_ERR_DEVICE_ALLOC;
    BumpAlloc ba(d_soa_buf.As<uint8_t>(), d_soa_buf.bytes);
    AggSoaSet soa{};
    if (!AllocAndInitAggSoa(ctx.aggs, out_groups, ba, stream, soa, /*alloc_welford=*/false)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }

    DeviceBuf d_row_gids;
    if (ctx.has_any_var || ctx.has_any_distinct) {
        if (!d_row_gids.Alloc(static_cast<size_t>(active_rows) * sizeof(uint32_t), &tracker)) {
            return TQEX_GAGG_ERR_DEVICE_ALLOC;
        }
    }

    const uint32_t rgrid = std::max<uint32_t>(1u, GridBlocksFor(active_rows));
    const uint32_t agrid = std::min<uint32_t>(kAggCombMaxBlocks, rgrid);
    A8ProbeAndAggregateKernel<<<agrid, kBlockThreads, 0, stream>>>(
        ctx.keys, ctx.aggs, d_act_rows, active_rows, d_ro_entries.As<uint64_t>(),
        d_ro_gid.As<uint32_t>(), ro_cap - 1ULL, soa,
        d_row_gids.ptr ? d_row_gids.As<uint32_t>() : nullptr);
    if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;

    if (ctx.has_any_var) {
        LocalVariancePass2Kernel<<<agrid, kBlockThreads, 0, stream>>>(
            ctx.aggs, d_act_rows, d_row_gids.As<uint32_t>(), active_rows, soa);
        if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
    if (ctx.has_any_distinct) {
        for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
            if (ctx.aggs.aggs[a].agg_op != TQEX_GAGG_OP_COUNT_DISTINCT) continue;
            const int32_t drc = ComputeCountDistinctForGroups(
                stream, sc.h_meta(), ctx.aggs.aggs[a], ctx.aggs.global_filter, d_act_rows,
                d_row_gids.As<uint32_t>(), active_rows, out_groups, soa.ptrs[a].u64_a, tracker);
            if (drc != TQEX_GAGG_OK) return drc;
        }
    }

    const int32_t mrc = MaterializeFinalOutputs(stream, sc.h_meta(), ctx, out_groups, d_kept_reps,
                                                soa, nullptr, /*use_welford_soa=*/false, result,
                                                tracker);
    if (mrc != TQEX_GAGG_OK) return mrc;
    result->executed_variant = TQEX_GAGG_VARIANT_A8_UNORDERED_LIMIT;
    result->spill_triggered = 0u;
    result->partitions_processed = 0u;
    return TQEX_GAGG_OK;
}

} // namespace tqex_gagg
