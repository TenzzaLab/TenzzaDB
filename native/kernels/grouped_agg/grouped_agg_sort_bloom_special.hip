// SPDX-License-Identifier: Apache-2.0
// Zero-LibTorch Multi-Variant GPU Grouped Aggregation Engine:
//   - 3-Tier COUNT(DISTINCT): Tier 1 Bitset, Tier 2 Per-Group Hash, Tier 3 Sort-Dedup
//   - Variant A6 (A6_SORT_RADIX257): Sort + Base-257 / Canonical Total-Order + Segment Reduce
//   - Variant A7 (A7_BLOOM_TOPK): L2 Blocked Bloom Heavy-Hitter + Exact Verification + Top-K
//   - Variant A8 (A8_UNORDERED_LIMIT): 2-Path Exact Unordered LIMIT (Early Stop + Exact Probe)
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe, zero spin-locks).

#include "kernels/grouped_agg/grouped_agg_internal.hpp"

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
            const uint64_t cnt = p.u64_b[g];
            double m2 = 0.0;
            if (cnt >= 2ULL) {
                const double raw_m2 = p.f64_b[g];
                const double corr = p.f64_c[g];
                m2 = IsFiniteF64(raw_m2) && IsFiniteF64(corr)
                         ? (raw_m2 - (corr * corr) / static_cast<double>(cnt))
                         : raw_m2;
            }
            return FinalizeVarianceOp(ad.agg_op, cnt, m2, val_out);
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
            if (IsRowIdMinMaxDType(ad.val_col.dtype)) {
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

// Leaf 1-pass inline 64-bit hash-set for single-group COUNT(DISTINCT) on fixed <= 64-bit values
// (zero random column reads; d_ctrl[0] = overflow flag, d_ctrl[1] = reserved sentinel-key flag).
template <bool kDirectU64>
__global__ void DistinctInline64SingleGroupKernel(GaggAggDesc ad, const uint64_t *global_filter,
                                                  const uint32_t *d_row_ids_or_null,
                                                  const uint32_t *d_row_gids_or_null,
                                                  uint64_t num_rows, uint64_t *d_keys,
                                                  uint64_t cap_mask, uint64_t max_probe,
                                                  uint64_t *d_counts_out, uint32_t *d_ctrl) {
    __shared__ uint64_t s_cnt[kBlockThreads];
    const uint32_t tid = threadIdx.x;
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
    uint32_t iter = 0u;

    for (uint64_t i = row_begin + tid; i < row_end; i += kBlockThreads, ++iter) {
        if ((iter & 15u) == 0u &&
            *reinterpret_cast<const volatile uint32_t *>(&d_ctrl[0]) != 0u) {
            break;
        }
        if (d_row_gids_or_null != nullptr && d_row_gids_or_null[i] == kInvalidGroupId) continue;
        const uint32_t r = d_row_ids_or_null ? d_row_ids_or_null[i] : static_cast<uint32_t>(i);
        if (!RowPassesFilter(global_filter, ad.has_filter ? ad.filter_bits : nullptr, r)) continue;
        if constexpr (!kDirectU64) {
            if (!ColRowValid(col, r)) continue;
        }

        const uint64_t key =
            kDirectU64 ? ReadOnlyLoadU64(raw64 + r) : EncodeTotalOrderKey64(col, r);
        if (has_prev0 && key == prev_key0) continue;
        if (has_prev1 && key == prev_key1) continue;
        prev_key1 = prev_key0;
        has_prev1 = has_prev0;
        prev_key0 = key;
        has_prev0 = true;

        if (key == kEmptyInlineKey) {
            if (d_ctrl[1] == 0u) {
                if (atomicCAS(&d_ctrl[1], 0u, 1u) == 0u) ++local_new;
            }
            continue;
        }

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
                    ++local_new;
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
        if (!ColRowValid(col, r)) continue;

        const uint32_t val32 = static_cast<uint32_t>(EncodeTotalOrderKey64(col, r));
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

// Leaf 1-pass open-addressing hash-set for multi-group (<= 65536) COUNT(DISTINCT) on 64-bit fixed
// values: packs (tag16 << 48) | (gid16 << 32) | row_id32 with 2-entry cache, __ldg, & SMEM combiner.
template <bool kDirectU64>
__global__ void DistinctDirectFixed64HashKernel(GaggAggDesc ad, const uint64_t *global_filter,
                                                const uint32_t *d_row_ids_or_null,
                                                const uint32_t *d_row_gids_or_null,
                                                uint64_t num_rows, uint32_t num_groups,
                                                uint64_t *d_entries, uint64_t cap_mask,
                                                uint64_t max_probe, uint64_t *d_counts_out,
                                                uint32_t *d_need_grow) {
    __shared__ uint64_t s_cnt[kBlockThreads];
    __shared__ uint32_t s_gid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const bool use_direct_smem = (num_groups <= kBlockThreads);
    s_cnt[tid] = 0ULL;
    s_gid[tid] = kInvalidGroupId;
    __syncthreads();

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);

    const GaggDeviceCol &col = ad.val_col;
    const uint64_t *raw64 = static_cast<const uint64_t *>(col.data);
    bool has_prev0 = false;
    bool has_prev1 = false;
    uint32_t prev_gid0 = 0u;
    uint32_t prev_gid1 = 0u;
    uint64_t prev_ord0 = 0ULL;
    uint64_t prev_ord1 = 0ULL;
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
        if constexpr (!kDirectU64) {
            if (!ColRowValid(col, r)) continue;
        }

        const uint64_t val_ord =
            kDirectU64 ? ReadOnlyLoadU64(raw64 + r) : EncodeTotalOrderKey64(col, r);
        if (has_prev0 && gid == prev_gid0 && val_ord == prev_ord0) continue;
        if (has_prev1 && gid == prev_gid1 && val_ord == prev_ord1) continue;
        prev_gid1 = prev_gid0;
        prev_ord1 = prev_ord0;
        has_prev1 = has_prev0;
        prev_gid0 = gid;
        prev_ord0 = val_ord;
        has_prev0 = true;

        const uint64_t val_hash = SplitMix64(val_ord);
        const uint64_t h64 = CombineHash64(SplitMix64(static_cast<uint64_t>(gid)), val_hash);
        const uint32_t expected_hi32 =
            (static_cast<uint32_t>(h64 >> 48u) << 16u) | (gid & 0xFFFFu);
        const uint64_t desired =
            (static_cast<uint64_t>(expected_hi32) << 32u) | static_cast<uint64_t>(r);

        uint64_t sl = h64 & cap_mask;
        bool done = false;
        for (uint64_t step = 0ULL; step < max_probe; ++step) {
            uint64_t cur = d_entries[sl];
            if (cur == kEmptyEntryU64) {
                const uint64_t prev = AtomicCasU64(&d_entries[sl], kEmptyEntryU64, desired);
                if (prev == kEmptyEntryU64) {
                    if (use_direct_smem) {
                        AtomicAddU64(&s_cnt[gid], 1ULL);
                    } else {
                        const uint32_t cs = (gid ^ (gid >> 8u)) & (kBlockThreads - 1u);
                        uint32_t cur_g = *reinterpret_cast<const volatile uint32_t *>(&s_gid[cs]);
                        if (cur_g == kInvalidGroupId) {
                            const uint32_t prev_g = atomicCAS(&s_gid[cs], kInvalidGroupId, gid);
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
            if (static_cast<uint32_t>(cur >> 32u) == expected_hi32) {
                const uint32_t crow = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
                const uint64_t cval =
                    kDirectU64 ? ReadOnlyLoadU64(raw64 + crow) : EncodeTotalOrderKey64(col, crow);
                if (cval == val_ord) {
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
                const uint64_t r64 = static_cast<uint64_t>(r);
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

__global__ void DistinctCompactValidKernel(GaggAggDesc ad, const uint64_t *global_filter,
                                           const uint32_t *d_row_ids_or_null,
                                           const uint32_t *d_row_gids_or_null, uint64_t num_rows,
                                           uint32_t *d_out_rows, uint32_t *d_out_gids,
                                           uint32_t *d_out_cnt) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < num_rows;
         i += stride) {
        const uint32_t gid = d_row_gids_or_null ? d_row_gids_or_null[i] : 0u;
        if (gid == kInvalidGroupId) continue;
        const uint32_t r = d_row_ids_or_null ? d_row_ids_or_null[i] : static_cast<uint32_t>(i);
        if (!RowPassesFilter(global_filter, ad.has_filter ? ad.filter_bits : nullptr, r)) continue;
        if (!ColRowValid(ad.val_col, r)) continue;
        const uint32_t pos = atomicAdd(d_out_cnt, 1u);
        d_out_rows[pos] = r;
        d_out_gids[pos] = gid;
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

__global__ void DistinctCountSortedKernel(GaggDeviceCol col, const uint32_t *d_val_rows,
                                          const uint32_t *d_val_gids, const uint32_t *d_sorted_idx,
                                          uint64_t n, uint64_t *d_counts_out) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += stride) {
        const uint32_t cur_i = d_sorted_idx[i];
        const uint32_t gid = d_val_gids[cur_i];
        bool is_new = (i == 0ULL);
        if (!is_new) {
            const uint32_t prev_i = d_sorted_idx[i - 1ULL];
            if (d_val_gids[prev_i] != gid ||
                !SingleValuesEqual(col, d_val_rows[prev_i], d_val_rows[cur_i])) {
                is_new = true;
            }
        }
        if (is_new) AtomicAddU64(&d_counts_out[gid], 1ULL);
    }
}

// ---------------------------------------------------------------------------
// Variant A6: Sort + Base-257 / Canonical Total Order + Segment Reduce Kernels
// ---------------------------------------------------------------------------

__global__ void CompactPassingRowsKernel(const uint64_t *global_filter, uint64_t row_count,
                                         uint32_t *d_rows_out, uint32_t *d_cnt) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; r < row_count;
         r += stride) {
        if (global_filter != nullptr && !RowIsValid(global_filter, r)) continue;
        const uint32_t pos = atomicAdd(d_cnt, 1u);
        d_rows_out[pos] = static_cast<uint32_t>(r);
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
            st.u0 = IsRowIdMinMaxDType(ad.val_col.dtype) ? static_cast<uint64_t>(kEmptyRowId)
                                                         : 0xFFFFFFFFFFFFFFFFULL;
        } else if (ad.agg_op == TQEX_GAGG_OP_MAX) {
            st.u0 = IsRowIdMinMaxDType(ad.val_col.dtype) ? static_cast<uint64_t>(kEmptyRowId) : 0ULL;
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
                    if (IsRowIdMinMaxDType(ad.val_col.dtype)) {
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

constexpr uint32_t kBloomMinWords = 32768u;    // 32K * 8B = 256 KiB per level baseline
constexpr uint32_t kBloomMaxWords = 1u << 21u; // 2M * 8B = 16 MiB/level symmetric cap (32 MiB total, L2-resident)
constexpr uint32_t kBloomAsymL1Words = 1u << 22u; // 4M * 8B = 32 MiB L1 (L2-resident)
constexpr uint32_t kBloomAsymL2Words = 1u << 21u; // 2M * 8B = 16 MiB L2 (48 MiB total, L2-resident)
constexpr uint64_t kA7RadixMaxCands = 32768ULL;
constexpr uint32_t kCmsWidth = 1u << 22u;      // 4M counters/row * 2 rows * 4B = 32 MiB (L2-resident)
constexpr uint32_t kCmsMask = kCmsWidth - 1u;
constexpr uint32_t kCmsHhCap = 4096u;
constexpr uint32_t kCmsHhMask = kCmsHhCap - 1u;
constexpr uint32_t kCmsSmemSlots = 128u;       // 128-slot (2 KiB) 2-probe wait-free SMEM combiner
constexpr uint32_t kCmsSmemMask = kCmsSmemSlots - 1u;
constexpr uint32_t kA7SkewSampleRows = 131072u;
constexpr uint32_t kA7SkewTableCap = 262144u;
constexpr uint32_t kA7SkewTableMask = kA7SkewTableCap - 1u;
constexpr uint32_t kA7ProbeTableCap = 512u;
constexpr uint32_t kA7ProbeTableMask = kA7ProbeTableCap - 1u;

__device__ inline void CmsIndicesFromHash(uint64_t h, uint32_t &i0, uint32_t &i1) {
    i0 = static_cast<uint32_t>(h) & kCmsMask;
    i1 = static_cast<uint32_t>(h >> 22u) & kCmsMask;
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

static __device__ __noinline__ void A7CmsTrackHhGeneric(
    const GaggKeySet &keys, uint64_t fh, uint32_t frow, uint32_t frun, uint64_t *d_hh_slots,
    uint64_t *d_hh_hash, uint32_t *d_hh_rep, uint32_t *d_hh_lb, uint32_t *d_hh_occupied) {
    const uint64_t h_nz = (fh == 0ULL) ? 1ULL : fh;
    const uint32_t tag = static_cast<uint32_t>(h_nz >> 32u);
    const uint64_t desired = (static_cast<uint64_t>(tag) << 32u) | static_cast<uint64_t>(frow);
    uint32_t sl = static_cast<uint32_t>(h_nz) & kCmsHhMask;
    for (uint32_t step = 0u; step < 16u; ++step) {
        uint64_t cur = AtomicLoadU64(&d_hh_slots[sl]);
        if (cur == kEmptyEntryU64) {
            if (*reinterpret_cast<const volatile uint32_t *>(d_hh_occupied) >= 2048u) return;
            const uint64_t prev = AtomicCasU64(&d_hh_slots[sl], kEmptyEntryU64, desired);
            if (prev == kEmptyEntryU64) {
                AtomicCasU64(&d_hh_hash[sl], 0ULL, h_nz);
                d_hh_rep[sl] = frow;
                atomicAdd(d_hh_occupied, 1u);
                atomicAdd(&d_hh_lb[sl], frun);
                return;
            }
            cur = prev;
        }
        if (static_cast<uint32_t>(cur >> 32u) == tag) {
            const uint64_t ch = AtomicLoadU64(&d_hh_hash[sl]);
            if (ch == 0ULL || ch == h_nz) {
                const uint32_t crow = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
                if (KeyTuplesEqual(keys, crow, frow)) {
                    atomicAdd(&d_hh_lb[sl], frun);
                    return;
                }
            }
        }
        sl = (sl + 1u) & kCmsHhMask;
    }
}

static __device__ __noinline__ void A7CmsTrackHhInline64(
    uint64_t fh, uint64_t fk0, uint32_t frow, uint32_t frun, uint64_t *d_hh_slots,
    uint32_t *d_hh_rep, uint32_t *d_hh_lb, uint32_t *d_hh_occupied) {
    if (fk0 == kEmptyInlineKey) {
        atomicCAS(&d_hh_rep[kCmsHhCap], kEmptyRowId, frow);
        atomicAdd(&d_hh_lb[kCmsHhCap], frun);
        return;
    }
    uint32_t sl = static_cast<uint32_t>(fh) & kCmsHhMask;
    for (uint32_t step = 0u; step < 16u; ++step) {
        const uint64_t cur = AtomicLoadU64(&d_hh_slots[sl]);
        if (cur == fk0) {
            atomicAdd(&d_hh_lb[sl], frun);
            return;
        }
        if (cur == kEmptyInlineKey) {
            if (*reinterpret_cast<const volatile uint32_t *>(d_hh_occupied) >= 2048u) return;
            const uint64_t prev = AtomicCasU64(&d_hh_slots[sl], kEmptyInlineKey, fk0);
            if (prev == kEmptyInlineKey) {
                d_hh_rep[sl] = frow;
                atomicAdd(d_hh_occupied, 1u);
                atomicAdd(&d_hh_lb[sl], frun);
                return;
            }
            if (prev == fk0) {
                atomicAdd(&d_hh_lb[sl], frun);
                return;
            }
        }
        sl = (sl + 1u) & kCmsHhMask;
    }
}

static __device__ __noinline__ void A7CmsTrackHhFixed128(
    const GaggKeySet &keys, uint64_t fh, uint64_t fk0, uint64_t fk1, uint32_t frow, uint32_t frun,
    uint64_t *d_hh_slots, uint64_t *d_hh_hash, uint32_t *d_hh_rep, uint32_t *d_hh_lb,
    uint32_t *d_hh_occupied) {
    const uint64_t h_nz = (fh == 0ULL) ? 1ULL : fh;
    const uint32_t tag = static_cast<uint32_t>(h_nz >> 32u);
    const uint64_t desired = (static_cast<uint64_t>(tag) << 32u) | static_cast<uint64_t>(frow);
    uint32_t sl = static_cast<uint32_t>(h_nz) & kCmsHhMask;
    for (uint32_t step = 0u; step < 16u; ++step) {
        uint64_t cur = AtomicLoadU64(&d_hh_slots[sl]);
        if (cur == kEmptyEntryU64) {
            if (*reinterpret_cast<const volatile uint32_t *>(d_hh_occupied) >= 2048u) return;
            const uint64_t prev = AtomicCasU64(&d_hh_slots[sl], kEmptyEntryU64, desired);
            if (prev == kEmptyEntryU64) {
                AtomicCasU64(&d_hh_hash[sl], 0ULL, h_nz);
                d_hh_rep[sl] = frow;
                atomicAdd(d_hh_occupied, 1u);
                atomicAdd(&d_hh_lb[sl], frun);
                return;
            }
            cur = prev;
        }
        if (static_cast<uint32_t>(cur >> 32u) == tag) {
            const uint64_t ch = AtomicLoadU64(&d_hh_hash[sl]);
            if (ch == 0ULL || ch == h_nz) {
                const uint32_t crow = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
                if (EncodeTotalOrderKey64(keys.cols[0], crow) == fk0 &&
                    EncodeTotalOrderKey64(keys.cols[1], crow) == fk1) {
                    atomicAdd(&d_hh_lb[sl], frun);
                    return;
                }
            }
        }
        sl = (sl + 1u) & kCmsHhMask;
    }
}

// Pass 1 of exact CMS Heavy-Hitter Lower-Bound Pruner:
// - Uses a 128-slot (2 KiB) 2-probe wait-free block SMEM pre-combiner to absorb hot-key atomics
//   before flushing to the 2-row x 4M uint32 CMS (32 MiB L2-resident; exact sum conservation).
// - Maintains 4096-slot lock-free exact-key heavy-hitter table where EVERY slot holds a distinct
//   exact key and d_hh_lb[slot] <= true_count(key) ALWAYS (100% zero false negatives!).
// kHashMode: 0 = generic cursor hash, 1 = single fixed64, 2 = packed pair32, 3 = 2-key fixed128.
template <int kHashMode>
__launch_bounds__(256)
__global__ void A7CmsPass1Kernel(GaggKeySet keys, const uint64_t *global_filter,
                                 const uint32_t *d_active_rows_or_null, uint64_t num_rows,
                                 GaggDeviceCol ord_col, uint8_t filter_ord_null, uint32_t hh_thresh,
                                 uint32_t *d_cms0, uint32_t *d_cms1, uint64_t *d_hh_slots,
                                 uint64_t *d_hh_hash, uint32_t *d_hh_rep, uint32_t *d_hh_lb,
                                 uint32_t *d_hh_occupied) {
    __shared__ uint64_t s_h[kCmsSmemSlots];
    __shared__ uint32_t s_cnt[kCmsSmemSlots];
    __shared__ uint32_t s_rep[kCmsSmemSlots];
    const uint32_t tid = threadIdx.x;
    if (tid < kCmsSmemSlots) {
        s_h[tid] = 0ULL;
        s_cnt[tid] = 0u;
        s_rep[tid] = kEmptyRowId;
    }
    __syncthreads();

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);
    std::conditional_t<kHashMode == 0, VNativeSegCursor, uint8_t> seg_cur{};
    (void)seg_cur;

    bool has_prev = false;
    uint64_t prev_h = 0ULL;
    uint64_t prev_k0 = 0ULL;
    uint64_t prev_k1 = 0ULL;
    uint32_t prev_row = kEmptyRowId;
    uint32_t prev_run = 0u;

    auto flush_global = [&](uint64_t fh, uint64_t fk0, uint64_t fk1, uint32_t frow, uint32_t frun) {
        uint32_t i0 = 0u;
        uint32_t i1 = 0u;
        CmsIndicesFromHash(fh, i0, i1);
        const uint32_t c0 = atomicAdd(&d_cms0[i0], frun) + frun;
        const uint32_t c1 = atomicAdd(&d_cms1[i1], frun) + frun;
        const uint32_t est = (c0 < c1) ? c0 : c1;
        if (est < hh_thresh) return;
        if constexpr (kHashMode == 1 || kHashMode == 2) {
            A7CmsTrackHhInline64(fh, fk0, frow, frun, d_hh_slots, d_hh_rep, d_hh_lb, d_hh_occupied);
        } else if constexpr (kHashMode == 3) {
            A7CmsTrackHhFixed128(keys, fh, fk0, fk1, frow, frun, d_hh_slots, d_hh_hash, d_hh_rep,
                                 d_hh_lb, d_hh_occupied);
        } else {
            A7CmsTrackHhGeneric(keys, fh, frow, frun, d_hh_slots, d_hh_hash, d_hh_rep, d_hh_lb,
                                d_hh_occupied);
        }
    };

    // Wait-free 2-phase SMEM claim (zero spin-locks, zero data races): only the single thread
    // winning atomicCAS(s_h[slot], 0, fh) writes s_rep[slot]; s_rep is only read after block sync.
    auto combine_or_flush = [&](uint64_t fh, uint64_t fk0, uint64_t fk1, uint32_t frow,
                                uint32_t frun) {
        if (fh == 0ULL) {
            flush_global(fh, fk0, fk1, frow, frun);
            return;
        }
        const uint32_t s0 =
            (static_cast<uint32_t>(fh) ^ static_cast<uint32_t>(fh >> 16u)) & kCmsSmemMask;
        const uint32_t s1 = (s0 + 1u) & kCmsSmemMask;
        const uint64_t c0 = *reinterpret_cast<const volatile uint64_t *>(&s_h[s0]);
        if (c0 == fh) {
            atomicAdd(&s_cnt[s0], frun);
            return;
        }
        const uint64_t c1 = *reinterpret_cast<const volatile uint64_t *>(&s_h[s1]);
        if (c1 == fh) {
            atomicAdd(&s_cnt[s1], frun);
            return;
        }
        if (c0 == 0ULL) {
            const uint64_t old = AtomicCasU64(&s_h[s0], 0ULL, fh);
            if (old == 0ULL) {
                s_rep[s0] = frow;
                atomicAdd(&s_cnt[s0], frun);
                return;
            }
            if (old == fh) {
                atomicAdd(&s_cnt[s0], frun);
                return;
            }
        }
        if (c1 == 0ULL) {
            const uint64_t old = AtomicCasU64(&s_h[s1], 0ULL, fh);
            if (old == 0ULL) {
                s_rep[s1] = frow;
                atomicAdd(&s_cnt[s1], frun);
                return;
            }
            if (old == fh) {
                atomicAdd(&s_cnt[s1], frun);
                return;
            }
        }
        flush_global(fh, fk0, fk1, frow, frun);
    };

    for (uint64_t i = row_begin + tid; i < row_end; i += kBlockThreads) {
        const uint32_t r = d_active_rows_or_null ? d_active_rows_or_null[i] : static_cast<uint32_t>(i);
        if (global_filter != nullptr && !RowIsValid(global_filter, r)) continue;
        if (filter_ord_null != 0u && !ColRowValid(ord_col, r)) continue;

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
            k0 = EncodeTotalOrderKey64(keys.cols[0], r);
            k1 = EncodeTotalOrderKey64(keys.cols[1], r);
            h64 = CombineHash64(0x243F6A8885A308D3ULL, SplitMix64(k0));
            h64 = CombineHash64(h64, SplitMix64(k1));
            if (h64 == 0ULL) h64 = 1ULL;
        } else {
            h64 = FastHashKeyWithCursor(keys, r, seg_cur);
        }

        bool same_as_prev = false;
        if (has_prev) {
            if constexpr (kHashMode == 1 || kHashMode == 2) {
                same_as_prev = (k0 == prev_k0);
            } else if constexpr (kHashMode == 3) {
                same_as_prev = (k0 == prev_k0 && k1 == prev_k1);
            } else {
                same_as_prev =
                    (h64 == prev_h && FastKeyTuplesEqualWithCursor(keys, prev_row, r, seg_cur));
            }
        }
        if (same_as_prev) {
            ++prev_run;
        } else {
            if (has_prev) combine_or_flush(prev_h, prev_k0, prev_k1, prev_row, prev_run);
            has_prev = true;
            prev_h = h64;
            prev_k0 = k0;
            prev_k1 = k1;
            prev_row = r;
            prev_run = 1u;
        }
    }
    if (has_prev && prev_run > 0u) {
        combine_or_flush(prev_h, prev_k0, prev_k1, prev_row, prev_run);
    }

    __syncthreads();
    if (tid < kCmsSmemSlots) {
        const uint32_t fcnt = s_cnt[tid];
        if (fcnt > 0u) {
            const uint64_t fh = s_h[tid];
            const uint32_t frow = s_rep[tid];
            uint64_t fk0 = 0ULL;
            uint64_t fk1 = 0ULL;
            if constexpr (kHashMode == 1) {
                fk0 = LoadInlineFixed64Key(keys, frow, false);
            } else if constexpr (kHashMode == 2) {
                fk0 = LoadInlineFixed64Key(keys, frow, true);
            } else if constexpr (kHashMode == 3) {
                fk0 = EncodeTotalOrderKey64(keys.cols[0], frow);
                fk1 = EncodeTotalOrderKey64(keys.cols[1], frow);
            }
            flush_global(fh, fk0, fk1, frow, fcnt);
        }
    }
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
    const uint64_t k0 = (!is_flat_varchar && v0) ? EncodeTotalOrderKey64(col, 0ULL) : 0ULL;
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
                                            : (EncodeTotalOrderKey64(col, r) == k0);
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

__device__ inline bool VNativeLocalDictEntriesEqualDev(
    const tqex_gpu_store_internal::VNativeColView &vn, const uint32_t *d_ld_prefix,
    uint32_t num_segs, uint32_t eid_a, uint32_t eid_b) {
    if (eid_a == eid_b) return true;
    const uint32_t seg_a = VNativeLocalDictFindSegDev(d_ld_prefix, num_segs, eid_a);
    const uint32_t seg_b = VNativeLocalDictFindSegDev(d_ld_prefix, num_segs, eid_b);
    const uint32_t code_a = eid_a - d_ld_prefix[seg_a];
    const uint32_t code_b = eid_b - d_ld_prefix[seg_b];
    if (seg_a == seg_b && code_a == code_b) return true;
    const auto sp_a = ReadVNativeLocalDictSpanByCode(vn, seg_a, code_a);
    const auto sp_b = ReadVNativeLocalDictSpanByCode(vn, seg_b, code_b);
    return tqex_gpu_store_internal::VNativeSpansEqualDev(sp_a, nullptr, nullptr, sp_b, nullptr,
                                                         nullptr);
}

static __device__ __noinline__ void A7LocalDictTrackHh(
    const tqex_gpu_store_internal::VNativeColView &vn, const uint32_t *d_ld_prefix,
    uint32_t num_segs, uint64_t fh, uint32_t feid, uint32_t fw, uint64_t *d_hh_slots,
    uint64_t *d_hh_hash, uint32_t *d_hh_lb, uint32_t *d_hh_occupied) {
    const uint64_t h_nz = (fh == 0ULL) ? 1ULL : fh;
    const uint32_t tag = static_cast<uint32_t>(h_nz >> 32u);
    const uint64_t desired = (static_cast<uint64_t>(tag) << 32u) | static_cast<uint64_t>(feid);
    uint32_t sl = static_cast<uint32_t>(h_nz) & kCmsHhMask;
    for (uint32_t step = 0u; step < 16u; ++step) {
        uint64_t cur = AtomicLoadU64(&d_hh_slots[sl]);
        if (cur == kEmptyEntryU64) {
            if (*reinterpret_cast<const volatile uint32_t *>(d_hh_occupied) >= 2048u) return;
            const uint64_t prev = AtomicCasU64(&d_hh_slots[sl], kEmptyEntryU64, desired);
            if (prev == kEmptyEntryU64) {
                AtomicCasU64(&d_hh_hash[sl], 0ULL, h_nz);
                atomicAdd(d_hh_occupied, 1u);
                atomicAdd(&d_hh_lb[sl], fw);
                return;
            }
            cur = prev;
        }
        if (static_cast<uint32_t>(cur >> 32u) == tag) {
            const uint64_t ch = AtomicLoadU64(&d_hh_hash[sl]);
            if (ch == 0ULL || ch == h_nz) {
                const uint32_t ceid = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
                if (VNativeLocalDictEntriesEqualDev(vn, d_ld_prefix, num_segs, ceid, feid)) {
                    atomicAdd(&d_hh_lb[sl], fw);
                    return;
                }
            }
        }
        sl = (sl + 1u) & kCmsHhMask;
    }
}

// Pass 1 over weighted LocalDict entries (skips 100M row scan; separates exact NULL & "" totals).
// d_special[0] = null_total, [1] = empty_total, [2] = null_eid, [3] = empty_eid.
__launch_bounds__(256)
__global__ void A7LocalDictCmsPass1Kernel(
    tqex_gpu_store_internal::VNativeColView vn, const uint32_t *d_local_weights,
    const uint64_t *d_dict_h64, const uint32_t *d_ld_prefix, uint32_t num_segs,
    uint32_t total_entries, uint32_t hh_thresh, uint32_t *d_cms0, uint32_t *d_cms1,
    uint64_t *d_hh_slots, uint64_t *d_hh_hash, uint32_t *d_hh_lb, uint32_t *d_hh_occupied,
    uint64_t *d_special) {
    __shared__ uint64_t s_h[kCmsSmemSlots];
    __shared__ uint32_t s_cnt[kCmsSmemSlots];
    __shared__ uint32_t s_eid[kCmsSmemSlots];
    const uint32_t tid = threadIdx.x;
    if (tid < kCmsSmemSlots) {
        s_h[tid] = 0ULL;
        s_cnt[tid] = 0u;
        s_eid[tid] = kEmptyRowId;
    }
    __syncthreads();

    uint64_t entry_begin = 0ULL;
    uint64_t entry_end = 0ULL;
    ComputeBlockRowChunk(static_cast<uint64_t>(total_entries), entry_begin, entry_end);

    auto flush_global = [&](uint64_t fh, uint32_t feid, uint32_t fw) {
        uint32_t i0 = 0u;
        uint32_t i1 = 0u;
        CmsIndicesFromHash(fh, i0, i1);
        const uint32_t c0 = atomicAdd(&d_cms0[i0], fw) + fw;
        const uint32_t c1 = atomicAdd(&d_cms1[i1], fw) + fw;
        const uint32_t est = (c0 < c1) ? c0 : c1;
        if (est < hh_thresh) return;
        A7LocalDictTrackHh(vn, d_ld_prefix, num_segs, fh, feid, fw, d_hh_slots, d_hh_hash, d_hh_lb,
                           d_hh_occupied);
    };

    auto combine_or_flush = [&](uint64_t fh, uint32_t feid, uint32_t fw) {
        if (fh == 0ULL) {
            flush_global(fh, feid, fw);
            return;
        }
        const uint32_t s0 =
            (static_cast<uint32_t>(fh) ^ static_cast<uint32_t>(fh >> 16u)) & kCmsSmemMask;
        const uint32_t s1 = (s0 + 1u) & kCmsSmemMask;
        const uint64_t c0 = *reinterpret_cast<const volatile uint64_t *>(&s_h[s0]);
        if (c0 == fh) {
            atomicAdd(&s_cnt[s0], fw);
            return;
        }
        const uint64_t c1 = *reinterpret_cast<const volatile uint64_t *>(&s_h[s1]);
        if (c1 == fh) {
            atomicAdd(&s_cnt[s1], fw);
            return;
        }
        if (c0 == 0ULL) {
            const uint64_t old = AtomicCasU64(&s_h[s0], 0ULL, fh);
            if (old == 0ULL) {
                s_eid[s0] = feid;
                atomicAdd(&s_cnt[s0], fw);
                return;
            }
            if (old == fh) {
                atomicAdd(&s_cnt[s0], fw);
                return;
            }
        }
        if (c1 == 0ULL) {
            const uint64_t old = AtomicCasU64(&s_h[s1], 0ULL, fh);
            if (old == 0ULL) {
                s_eid[s1] = feid;
                atomicAdd(&s_cnt[s1], fw);
                return;
            }
            if (old == fh) {
                atomicAdd(&s_cnt[s1], fw);
                return;
            }
        }
        flush_global(fh, feid, fw);
    };

    uint32_t cur_s = 0xFFFFFFFFu;
    uint32_t cur_base = 0u;
    uint32_t cur_end = 0u;
    uint32_t cur_num_entries = 0u;
    uint32_t cur_empty_code = 0xFFFFFFFFu;
    uint32_t cur_bytes_len = 0u;
    uint64_t cur_weights_off = 0ULL;
    const uint32_t *cur_idx_buf = nullptr;
    const uint8_t *cur_seg_bytes = nullptr;

    uint64_t local_null_w = 0ULL;
    uint64_t local_empty_w = 0ULL;
    uint32_t local_null_eid = kEmptyRowId;
    uint32_t local_empty_eid = kEmptyRowId;

    for (uint64_t e64 = entry_begin + tid; e64 < entry_end; e64 += kBlockThreads) {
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
        if (code >= cur_num_entries) continue;
        const uint32_t w = ReadOnlyLoadU32(&d_local_weights[cur_weights_off + code]);
        if (w == 0u) continue;
        if (code == 0u) {
            local_null_w += static_cast<uint64_t>(w);
            if (local_null_eid == kEmptyRowId) local_null_eid = eid;
            continue;
        }
        const uint64_t h64 = ReadOnlyLoadU64(&d_dict_h64[eid]);
        if (code == cur_empty_code || h64 == 0xBF58476D1CE4E5B9ULL) {
            const auto sp = tqex_tl::VarcharNativeReadLocalDictEntry(
                code, cur_num_entries, cur_empty_code, cur_bytes_len, cur_idx_buf, cur_seg_bytes);
            if (sp.is_null != 0u) {
                local_null_w += static_cast<uint64_t>(w);
                if (local_null_eid == kEmptyRowId) local_null_eid = eid;
                continue;
            }
            if (sp.len == 0u) {
                local_empty_w += static_cast<uint64_t>(w);
                if (local_empty_eid == kEmptyRowId) local_empty_eid = eid;
                continue;
            }
        }
        combine_or_flush(h64, eid, w);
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

    __syncthreads();
    if (tid < kCmsSmemSlots) {
        const uint32_t fcnt = s_cnt[tid];
        if (fcnt > 0u) {
            flush_global(s_h[tid], s_eid[tid], fcnt);
        }
    }
}

static __device__ __noinline__ uint64_t ReadAndHashLocalDictSlowDev(
    uint32_t code, uint32_t num_entries, uint32_t empty_code, uint32_t bytes_len,
    const uint32_t *idx_buf, const uint8_t *seg_bytes, bool &is_null_out, bool &is_empty_out) {
    const auto sp = tqex_tl::VarcharNativeReadLocalDictEntry(code, num_entries, empty_code,
                                                             bytes_len, idx_buf, seg_bytes);
    is_null_out = (sp.is_null != 0u);
    is_empty_out = (!is_null_out && sp.len == 0u);
    return FastVNativeRowHash64Dev(sp, nullptr, nullptr);
}

// Fused Single-Pass SMEM-Tiled Hash + Weighted LocalDict CMS Pass 1:
// Loads dictionary bytes once via 8 KiB coalesced uint4 SMEM tiles, computes bit-exact
// FastHashBytes64Exact in registers, stores d_dict_h64_out[eid] once for Pass 2/fallback,
// and updates the 128-slot SMEM-CMS + global CMS + HH table in the same pass.
__launch_bounds__(256)
__global__ void A7LocalDictFusedHashCmsPass1Kernel(
    tqex_gpu_store_internal::VNativeColView vn, const uint32_t *d_local_weights,
    const uint32_t *d_ld_prefix, uint32_t num_segs, uint32_t total_entries, uint32_t hh_thresh,
    uint64_t *d_dict_h64_out, uint32_t *d_cms0, uint32_t *d_cms1, uint64_t *d_hh_slots,
    uint64_t *d_hh_hash, uint32_t *d_hh_lb, uint32_t *d_hh_occupied, uint64_t *d_special) {
    constexpr uint32_t kSmemTileBytes = 8192u;
    alignas(16) __shared__ uint8_t s_bytes[kSmemTileBytes + 32u];
    __shared__ uint32_t s_off[kBlockThreads + 1u];
    __shared__ uint64_t s_h[kCmsSmemSlots];
    __shared__ uint32_t s_cnt[kCmsSmemSlots];
    __shared__ uint32_t s_eid[kCmsSmemSlots];
    __shared__ uint32_t s_stop;
    __shared__ uint32_t s_seg_idx;

    const uint32_t tid = threadIdx.x;
    if (tid < kCmsSmemSlots) {
        s_h[tid] = 0ULL;
        s_cnt[tid] = 0u;
        s_eid[tid] = kEmptyRowId;
    }
    __syncthreads();

    uint64_t entry_begin = 0ULL;
    uint64_t entry_end = 0ULL;
    ComputeBlockRowChunk(static_cast<uint64_t>(total_entries), entry_begin, entry_end);

    auto flush_global = [&](uint64_t fh, uint32_t feid, uint32_t fw) {
        uint32_t i0 = 0u;
        uint32_t i1 = 0u;
        CmsIndicesFromHash(fh, i0, i1);
        const uint32_t c0 = atomicAdd(&d_cms0[i0], fw) + fw;
        const uint32_t c1 = atomicAdd(&d_cms1[i1], fw) + fw;
        const uint32_t est = (c0 < c1) ? c0 : c1;
        if (est < hh_thresh) return;
        A7LocalDictTrackHh(vn, d_ld_prefix, num_segs, fh, feid, fw, d_hh_slots, d_hh_hash, d_hh_lb,
                           d_hh_occupied);
    };

    auto combine_or_flush = [&](uint64_t fh, uint32_t feid, uint32_t fw) {
        if (fh == 0ULL) {
            flush_global(fh, feid, fw);
            return;
        }
        const uint32_t s0 =
            (static_cast<uint32_t>(fh) ^ static_cast<uint32_t>(fh >> 16u)) & kCmsSmemMask;
        const uint32_t s1 = (s0 + 1u) & kCmsSmemMask;
        const uint64_t c0 = *reinterpret_cast<const volatile uint64_t *>(&s_h[s0]);
        if (c0 == fh) {
            atomicAdd(&s_cnt[s0], fw);
            return;
        }
        const uint64_t c1 = *reinterpret_cast<const volatile uint64_t *>(&s_h[s1]);
        if (c1 == fh) {
            atomicAdd(&s_cnt[s1], fw);
            return;
        }
        if (c0 == 0ULL) {
            const uint64_t old = AtomicCasU64(&s_h[s0], 0ULL, fh);
            if (old == 0ULL) {
                s_eid[s0] = feid;
                atomicAdd(&s_cnt[s0], fw);
                return;
            }
            if (old == fh) {
                atomicAdd(&s_cnt[s0], fw);
                return;
            }
        }
        if (c1 == 0ULL) {
            const uint64_t old = AtomicCasU64(&s_h[s1], 0ULL, fh);
            if (old == 0ULL) {
                s_eid[s1] = feid;
                atomicAdd(&s_cnt[s1], fw);
                return;
            }
            if (old == fh) {
                atomicAdd(&s_cnt[s1], fw);
                return;
            }
        }
        flush_global(fh, feid, fw);
    };

    uint32_t cur_s = 0xFFFFFFFFu;
    uint32_t cur_base = 0u;
    uint32_t cur_end = 0u;
    uint32_t cur_num_entries = 0u;
    uint32_t cur_empty_code = 0xFFFFFFFFu;
    uint32_t cur_bytes_len = 0u;
    uint64_t cur_weights_off = 0ULL;
    const uint32_t *cur_idx_buf = nullptr;
    const uint8_t *cur_seg_bytes = nullptr;

    uint64_t local_null_w = 0ULL;
    uint64_t local_empty_w = 0ULL;
    uint32_t local_null_eid = kEmptyRowId;
    uint32_t local_empty_eid = kEmptyRowId;

    auto emit_entry = [&](uint32_t eid, uint32_t code, uint64_t h, bool is_null, bool is_empty) {
        d_dict_h64_out[eid] = h;
        if (code >= cur_num_entries) return;
        const uint32_t w = ReadOnlyLoadU32(&d_local_weights[cur_weights_off + code]);
        if (w == 0u) return;
        if (is_null) {
            local_null_w += static_cast<uint64_t>(w);
            if (local_null_eid == kEmptyRowId) local_null_eid = eid;
        } else if (is_empty) {
            local_empty_w += static_cast<uint64_t>(w);
            if (local_empty_eid == kEmptyRowId) local_empty_eid = eid;
        } else {
            combine_or_flush(h, eid, w);
        }
    };

    auto emit_entry_slow = [&](uint32_t eid, uint32_t code, uint64_t h, bool is_null,
                               bool is_empty) {
        d_dict_h64_out[eid] = h;
        if (code >= cur_num_entries) return;
        const uint32_t w = ReadOnlyLoadU32(&d_local_weights[cur_weights_off + code]);
        if (w == 0u) return;
        if (is_null) {
            local_null_w += static_cast<uint64_t>(w);
            if (local_null_eid == kEmptyRowId) local_null_eid = eid;
        } else if (is_empty) {
            local_empty_w += static_cast<uint64_t>(w);
            if (local_empty_eid == kEmptyRowId) local_empty_eid = eid;
        } else {
            flush_global(h, eid, w);
        }
    };

    uint64_t pos = entry_begin;
    while (pos < entry_end) {
        const uint32_t pos32 = static_cast<uint32_t>(pos);
        if (cur_s == 0xFFFFFFFFu || pos32 < cur_base || pos32 >= cur_end) {
            __syncthreads();
            if (tid == 0u) {
                uint32_t s = 0u;
                if (cur_s != 0xFFFFFFFFu && cur_s + 1u < num_segs && pos32 >= cur_end &&
                    pos32 < d_ld_prefix[cur_s + 2u]) {
                    s = cur_s + 1u;
                } else {
                    s = VNativeLocalDictFindSegDev(d_ld_prefix, num_segs, pos32);
                }
                s_seg_idx = s;
            }
            __syncthreads();
            cur_s = s_seg_idx;
            cur_base = d_ld_prefix[cur_s];
            cur_end = d_ld_prefix[cur_s + 1u];
            const auto &seg = vn.d_segs[cur_s];
            cur_num_entries = seg.num_entries;
            cur_empty_code = seg.empty_code;
            cur_bytes_len = seg.bytes_len;
            cur_weights_off = seg.weights_off;
            cur_idx_buf = vn.d_idx ? (vn.d_idx + seg.idx_off) : nullptr;
            cur_seg_bytes = vn.d_bytes ? (vn.d_bytes + seg.bytes_off) : nullptr;
        }

        const uint64_t seg_limit = (entry_end < static_cast<uint64_t>(cur_end))
                                       ? entry_end
                                       : static_cast<uint64_t>(cur_end);
        const uint32_t batch = static_cast<uint32_t>(
            (seg_limit - pos > kBlockThreads) ? kBlockThreads : (seg_limit - pos));
        const uint32_t c0 = pos32 - cur_base;

        if (cur_idx_buf == nullptr || cur_seg_bytes == nullptr || cur_bytes_len == 0u) {
            if (tid < batch) {
                const uint32_t code = c0 + tid;
                bool is_null = false;
                bool is_empty = false;
                const uint64_t h = ReadAndHashLocalDictSlowDev(
                    code, cur_num_entries, cur_empty_code, cur_bytes_len, cur_idx_buf,
                    cur_seg_bytes, is_null, is_empty);
                emit_entry_slow(pos32 + tid, code, h, is_null, is_empty);
            }
            pos += static_cast<uint64_t>(batch);
            __syncthreads();
            continue;
        }

        if (tid == 0u) {
            s_off[0] = (c0 > 0u) ? cur_idx_buf[c0 - 1u] : 0u;
        }
        if (tid < batch) {
            const uint32_t code = c0 + tid;
            s_off[tid + 1u] = (code < cur_num_entries) ? cur_idx_buf[code] : cur_bytes_len;
        }
        __syncthreads();

        uint32_t sub_lo = 0u;
        if (c0 == 0u && batch > 0u) {
            if (tid == 0u) {
                emit_entry_slow(pos32, 0u, 0x9E3779B97F4A7C15ULL, true, false);
            }
            sub_lo = 1u;
        }

        while (sub_lo < batch) {
            const uint32_t off_lo = s_off[sub_lo];
            if (tid == 0u) {
                s_stop = (off_lo <= cur_bytes_len) ? batch : sub_lo;
            }
            __syncthreads();
            if (tid >= sub_lo && tid < batch) {
                const uint32_t prev_o = s_off[tid];
                const uint32_t next_o = s_off[tid + 1u];
                const uint32_t code = c0 + tid;
                const bool ok = (code < cur_num_entries) && (next_o >= prev_o) &&
                                (next_o <= cur_bytes_len) && (next_o >= off_lo) &&
                                ((next_o - off_lo) <= kSmemTileBytes);
                if (!ok) {
                    atomicMin(&s_stop, tid);
                }
            }
            __syncthreads();
            const uint32_t sub_hi = s_stop;
            if (sub_hi <= sub_lo) {
                if (tid == 0u) {
                    const uint32_t code = c0 + sub_lo;
                    bool is_null = false;
                    bool is_empty = false;
                    const uint64_t h = ReadAndHashLocalDictSlowDev(
                        code, cur_num_entries, cur_empty_code, cur_bytes_len, cur_idx_buf,
                        cur_seg_bytes, is_null, is_empty);
                    emit_entry_slow(pos32 + sub_lo, code, h, is_null, is_empty);
                }
                __syncthreads();
                sub_lo += 1u;
                continue;
            }

            const uint32_t off_hi = s_off[sub_hi];
            const uint32_t span_bytes = off_hi - off_lo;
            uint32_t pad = 0u;
            if (span_bytes > 0u) {
                const uint8_t *base_ptr = cur_seg_bytes + (cur_bytes_len - off_hi);
                pad = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(base_ptr) & 15u);
                const uint32_t lead_raw = (16u - pad) & 15u;
                const uint32_t lead = (lead_raw < span_bytes) ? lead_raw : span_bytes;
                if (tid < lead) {
                    s_bytes[pad + tid] = base_ptr[tid];
                }
                const uint32_t rem_bytes = span_bytes - lead;
                const uint32_t n16 = rem_bytes >> 4u;
                const uint4 *src16 = reinterpret_cast<const uint4 *>(base_ptr + lead);
                uint4 *dst16 = reinterpret_cast<uint4 *>(s_bytes + pad + lead);
                for (uint32_t w = tid; w < n16; w += kBlockThreads) {
                    dst16[w] = src16[w];
                }
                const uint32_t tail_off = lead + (n16 << 4u);
                const uint32_t tail_len = span_bytes - tail_off;
                if (tid < tail_len) {
                    s_bytes[pad + tail_off + tid] = base_ptr[tail_off + tid];
                }
            }
            __syncthreads();

            const uint32_t k = sub_lo + tid;
            if (k < sub_hi) {
                const uint32_t code = c0 + k;
                uint64_t h = 0xBF58476D1CE4E5B9ULL;
                bool is_null = false;
                bool is_empty = false;
                if (code == 0u || code >= cur_num_entries) {
                    h = 0x9E3779B97F4A7C15ULL;
                    is_null = true;
                } else if (code == cur_empty_code) {
                    is_empty = true;
                } else {
                    const uint32_t prev_o = s_off[k];
                    const uint32_t end_o = s_off[k + 1u];
                    const uint32_t len = (end_o >= prev_o) ? (end_o - prev_o) : 0u;
                    if (len == 0u) {
                        is_empty = true;
                    } else {
                        const uint8_t *sp_smem = s_bytes + pad + (off_hi - end_o);
                        h = FastHashBytes64Exact(sp_smem, len);
                    }
                }
                emit_entry(pos32 + k, code, h, is_null, is_empty);
            }
            __syncthreads();
            sub_lo = sub_hi;
        }

        pos += static_cast<uint64_t>(batch);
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

    __syncthreads();
    if (tid < kCmsSmemSlots) {
        const uint32_t fcnt = s_cnt[tid];
        if (fcnt > 0u) {
            flush_global(s_h[tid], s_eid[tid], fcnt);
        }
    }
}

__global__ void A7LocalDictFilterCandidatesKernel(
    tqex_gpu_store_internal::VNativeColView vn, const uint32_t *d_local_weights,
    const uint64_t *d_dict_h64, const uint32_t *d_ld_prefix, uint32_t num_segs,
    uint32_t total_entries, uint32_t t_lb, const uint32_t *d_cms0, const uint32_t *d_cms1,
    uint32_t *d_cand_eids, uint32_t *d_cand_weights, uint32_t *d_cand_cnt) {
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
                const uint32_t w = ReadOnlyLoadU32(&d_local_weights[cur_weights_off + code]);
                if (w > 0u) {
                    const uint64_t h64 = ReadOnlyLoadU64(&d_dict_h64[eid]);
                    bool skip_special = false;
                    if (code == cur_empty_code || h64 == 0xBF58476D1CE4E5B9ULL) {
                        const auto sp = tqex_tl::VarcharNativeReadLocalDictEntry(
                            code, cur_num_entries, cur_empty_code, cur_bytes_len, cur_idx_buf,
                            cur_seg_bytes);
                        if (sp.is_null != 0u || sp.len == 0u) skip_special = true;
                    }
                    if (!skip_special) {
                        uint32_t i0 = 0u;
                        uint32_t i1 = 0u;
                        CmsIndicesFromHash(h64, i0, i1);
                        if (ReadOnlyLoadU32(&d_cms0[i0]) >= t_lb &&
                            ReadOnlyLoadU32(&d_cms1[i1]) >= t_lb) {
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
            d_cand_eids[pos] = eid_keep;
            d_cand_weights[pos] = w_keep;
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
            k0 = EncodeTotalOrderKey64(keys.cols[0], r);
            k1 = EncodeTotalOrderKey64(keys.cols[1], r);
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
                    k0 = EncodeTotalOrderKey64(keys.cols[0], r);
                    k1 = EncodeTotalOrderKey64(keys.cols[1], r);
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

// Pass 2 of exact CMS Heavy-Hitter Pruner: retains ALL active rows (including NULL ord_col rows so
// sibling aggregates stay 100% exact!) whose key has min(cms0, cms1) >= t_lb.
template <int kHashMode>
__launch_bounds__(256)
__global__ void A7CmsFilterCandidatesKernel(GaggKeySet keys, const uint64_t *global_filter,
                                            const uint32_t *d_active_rows_or_null,
                                            uint64_t num_rows, uint32_t t_lb,
                                            const uint32_t *d_cms0, const uint32_t *d_cms1,
                                            uint32_t *d_cand_rows, uint32_t *d_cand_cnt) {
    __shared__ uint32_t s_tile_cnt;
    __shared__ uint32_t s_tile_base;
    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);
    std::conditional_t<kHashMode == 0, VNativeSegCursor, uint8_t> seg_cur{};
    (void)seg_cur;
    const uint32_t tid = threadIdx.x;
    for (uint64_t base = row_begin; base < row_end; base += kBlockThreads) {
        if (tid == 0u) s_tile_cnt = 0u;
        __syncthreads();
        const uint64_t idx = base + tid;
        bool keep = false;
        uint32_t r_keep = 0u;
        uint32_t local_off = 0u;
        if (idx < row_end) {
            const uint32_t r =
                d_active_rows_or_null ? d_active_rows_or_null[idx] : static_cast<uint32_t>(idx);
            if (global_filter == nullptr || RowIsValid(global_filter, r)) {
                uint64_t h64 = 0ULL;
                if constexpr (kHashMode == 1) {
                    h64 = SplitMix64(LoadInlineFixed64Key(keys, r, false));
                } else if constexpr (kHashMode == 2) {
                    h64 = SplitMix64(LoadInlineFixed64Key(keys, r, true));
                } else if constexpr (kHashMode == 3) {
                    h64 = HashInlineFixed2Key128(keys, r);
                } else {
                    h64 = FastHashKeyWithCursor(keys, r, seg_cur);
                }
                uint32_t i0 = 0u;
                uint32_t i1 = 0u;
                CmsIndicesFromHash(h64, i0, i1);
                if (ReadOnlyLoadU32(&d_cms0[i0]) >= t_lb &&
                    ReadOnlyLoadU32(&d_cms1[i1]) >= t_lb) {
                    keep = true;
                    r_keep = r;
                    local_off = atomicAdd(&s_tile_cnt, 1u);
                }
            }
        }
        __syncthreads();
        if (tid == 0u && s_tile_cnt != 0u) {
            s_tile_base = atomicAdd(d_cand_cnt, s_tile_cnt);
        }
        __syncthreads();
        if (keep) {
            d_cand_rows[s_tile_base + local_off] = r_keep;
        }
    }
}

// Blocked 64-bit-word k=3 Bloom: selects ONE 64-bit word and 3 distinct bits inside that word so
// every row executes a single 64-bit atomicOr in L1 (and a single ReadOnlyLoadU64 in L2 during
// candidate filtering) while cutting false-positive rate dramatically on 100M+ nearly-unique sets.
__device__ inline void BloomWordAndMaskK3(uint64_t h64, uint32_t word_mask, uint32_t &word_idx_out,
                                          uint64_t &mask_out) {
    word_idx_out = static_cast<uint32_t>(h64) & word_mask;
    const uint32_t b0 = static_cast<uint32_t>(h64 >> 23u) & 63u;
    uint32_t b1 = static_cast<uint32_t>(h64 >> 29u) & 63u;
    if (b1 == b0) b1 = (b1 + 1u) & 63u;
    uint32_t b2 = static_cast<uint32_t>(h64 >> 35u) & 63u;
    if (b2 == b0) b2 = (b2 + 1u) & 63u;
    if (b2 == b1) b2 = (b2 + 1u) & 63u;
    if (b2 == b0) b2 = (b2 + 1u) & 63u;
    mask_out = (1ULL << b0) | (1ULL << b1) | (1ULL << b2);
}

__device__ inline uint64_t BloomLevel2Hash(uint64_t h64) {
    return SplitMix64(h64 ^ 0xD6E8FEB86659FD93ULL);
}

// Single-word atomicOr guarantees ZERO false negatives for every key appearing >= 2 times!
// Supports asymmetric L2-resident L1/L2 sizes (32 MiB L1 + 16 MiB L2) with independent L2 hash.
// kHashMode: 0 = generic cursor hash, 1 = single fixed64, 2 = packed pair32, 3 = 2-key fixed128.
template <int kHashMode>
__launch_bounds__(256)
__global__ void A7BloomBuild2LevelKernel(GaggKeySet keys, const uint64_t *global_filter,
                                         const uint32_t *d_active_rows_or_null, uint64_t num_rows,
                                         uint32_t l1_word_mask, uint32_t l2_word_mask,
                                         uint64_t *d_bloom1, uint64_t *d_bloom2) {
    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);
    std::conditional_t<kHashMode == 0, VNativeSegCursor, uint8_t> seg_cur{};
    (void)seg_cur;
    for (uint64_t i = row_begin + threadIdx.x; i < row_end; i += kBlockThreads) {
        const uint32_t r = d_active_rows_or_null ? d_active_rows_or_null[i] : static_cast<uint32_t>(i);
        if (global_filter != nullptr && !RowIsValid(global_filter, r)) continue;
        uint64_t h64 = 0ULL;
        if constexpr (kHashMode == 1) {
            h64 = SplitMix64(LoadInlineFixed64Key(keys, r, false));
        } else if constexpr (kHashMode == 2) {
            h64 = SplitMix64(LoadInlineFixed64Key(keys, r, true));
        } else if constexpr (kHashMode == 3) {
            h64 = HashInlineFixed2Key128(keys, r);
        } else {
            h64 = FastHashKeyWithCursor(keys, r, seg_cur);
        }
        uint32_t w1 = 0u;
        uint64_t m1 = 0ULL;
        BloomWordAndMaskK3(h64, l1_word_mask, w1, m1);
        const uint64_t old = AtomicOrU64(&d_bloom1[w1], m1);
        if ((old & m1) == m1) {
            uint32_t w2 = 0u;
            uint64_t m2 = 0ULL;
            BloomWordAndMaskK3(BloomLevel2Hash(h64), l2_word_mask, w2, m2);
            if ((d_bloom2[w2] & m2) != m2) {
                AtomicOrU64(&d_bloom2[w2], m2);
            }
        }
    }
}

template <int kHashMode>
__launch_bounds__(256)
__global__ void A7BloomFilterCandidatesKernel(GaggKeySet keys, const uint64_t *global_filter,
                                              const uint32_t *d_active_rows_or_null,
                                              uint64_t num_rows, uint32_t l2_word_mask,
                                              const uint64_t *d_bloom2, uint32_t *d_cand_rows,
                                              uint32_t *d_cand_cnt) {
    __shared__ uint32_t s_tile_cnt;
    __shared__ uint32_t s_tile_base;
    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);
    std::conditional_t<kHashMode == 0, VNativeSegCursor, uint8_t> seg_cur{};
    (void)seg_cur;
    const uint32_t tid = threadIdx.x;
    for (uint64_t base = row_begin; base < row_end; base += kBlockThreads) {
        if (tid == 0u) s_tile_cnt = 0u;
        __syncthreads();
        const uint64_t idx = base + tid;
        bool keep = false;
        uint32_t r_keep = 0u;
        uint32_t local_off = 0u;
        if (idx < row_end) {
            const uint32_t r =
                d_active_rows_or_null ? d_active_rows_or_null[idx] : static_cast<uint32_t>(idx);
            if (global_filter == nullptr || RowIsValid(global_filter, r)) {
                uint64_t h64 = 0ULL;
                if constexpr (kHashMode == 1) {
                    h64 = SplitMix64(LoadInlineFixed64Key(keys, r, false));
                } else if constexpr (kHashMode == 2) {
                    h64 = SplitMix64(LoadInlineFixed64Key(keys, r, true));
                } else if constexpr (kHashMode == 3) {
                    h64 = HashInlineFixed2Key128(keys, r);
                } else {
                    h64 = FastHashKeyWithCursor(keys, r, seg_cur);
                }
                uint32_t w2 = 0u;
                uint64_t m2 = 0ULL;
                BloomWordAndMaskK3(BloomLevel2Hash(h64), l2_word_mask, w2, m2);
                if ((ReadOnlyLoadU64(&d_bloom2[w2]) & m2) == m2) {
                    keep = true;
                    r_keep = r;
                    local_off = atomicAdd(&s_tile_cnt, 1u);
                }
            }
        }
        __syncthreads();
        if (tid == 0u && s_tile_cnt != 0u) {
            s_tile_base = atomicAdd(d_cand_cnt, s_tile_cnt);
        }
        __syncthreads();
        if (keep) {
            d_cand_rows[s_tile_base + local_off] = r_keep;
        }
    }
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
                k0 = EncodeTotalOrderKey64(keys.cols[0], r);
                k1 = EncodeTotalOrderKey64(keys.cols[1], r);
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
                        eq = (EncodeTotalOrderKey64(keys.cols[0], crow) == k0 &&
                              EncodeTotalOrderKey64(keys.cols[1], crow) == k1);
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
                if (IsRowIdMinMaxDType(ad.val_col.dtype)) {
                    dp.row_id[j] = sp.row_id[sg];
                    if (ad.val_col.dtype == TQEX_TCR_VARCHAR) {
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
                if (IsRowIdMinMaxDType(ad.val_col.dtype)) {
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
            if constexpr (!kFusedCount) d_row_slots[i] = kEmptyRowId;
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
            d_row_slots[i] = matched;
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
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t sl = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; sl < cap;
         sl += stride) {
        const uint64_t ent = d_entries[sl];
        if (ent != kEmptyEntryU64) {
            const uint32_t g = atomicAdd(d_cursor, 1u);
            if (d_slot_gid) d_slot_gid[sl] = g;
            d_rep_rows[g] = static_cast<uint32_t>(ent & 0xFFFFFFFFULL);
        }
    }
}

__global__ void LocalCompactSlotsWithCountKernel(const uint64_t *d_entries,
                                                 const uint64_t *d_slot_cnt, uint64_t cap,
                                                 uint32_t *d_rep_rows, uint64_t *d_counts_out,
                                                 uint32_t *d_cursor) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t sl = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; sl < cap;
         sl += stride) {
        const uint64_t ent = d_entries[sl];
        if (ent != kEmptyEntryU64) {
            const uint32_t g = atomicAdd(d_cursor, 1u);
            d_rep_rows[g] = static_cast<uint32_t>(ent & 0xFFFFFFFFULL);
            d_counts_out[g] = d_slot_cnt[sl];
        }
    }
}

// Wait-free inline 2-key 128-bit local hash table (zero KeyTuplesEqual / __noinline__, zero spin).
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
            if constexpr (!kFusedCount) d_row_slots[i] = kEmptyRowId;
            continue;
        }
        const uint64_t k0 = EncodeTotalOrderKey64(keys.cols[0], r);
        const uint64_t k1 = EncodeTotalOrderKey64(keys.cols[1], r);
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
                uint64_t cur = AtomicLoadU64(&d_entries[sl]);
                if (cur == kEmptyEntryU64) {
                    const uint64_t prev =
                        AtomicCasU64(&d_entries[sl], kEmptyEntryU64, desired_pending);
                    if (prev == kEmptyEntryU64) {
                        d_k0[sl] = k0;
                        d_k1[sl] = k1;
                        __threadfence();
                        (void)AtomicCasU64(&d_entries[sl], desired_pending, desired_ready);
                        matched = static_cast<uint32_t>(sl);
                        break;
                    }
                    cur = prev;
                }
                if (static_cast<uint32_t>(cur >> 33u) == tag31) {
                    if (((cur >> 32u) & 1ULL) != 0ULL) {
                        if (d_k0[sl] == k0 && d_k1[sl] == k1) {
                            matched = static_cast<uint32_t>(sl);
                            break;
                        }
                    } else {
                        const uint32_t crow = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
                        if (EncodeTotalOrderKey64(keys.cols[0], crow) == k0 &&
                            EncodeTotalOrderKey64(keys.cols[1], crow) == k1) {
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
            d_row_slots[i] = matched;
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
            if constexpr (!kFusedCount) d_row_slots[i] = kEmptyRowId;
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
            d_row_slots[i] = matched;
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
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t sl = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; sl < cap;
         sl += stride) {
        if (d_inline_keys[sl] != kEmptyInlineKey) {
            const uint32_t g = atomicAdd(d_cursor, 1u);
            if (d_slot_gid) d_slot_gid[sl] = g;
            d_rep_rows[g] = d_inline_rep[sl];
        }
    }
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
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
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t sl = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; sl < cap;
         sl += stride) {
        if (d_inline_keys[sl] != kEmptyInlineKey) {
            const uint32_t g = atomicAdd(d_cursor, 1u);
            d_rep_rows[g] = d_inline_rep[sl];
            d_counts_out[g] = d_inline_cnt[sl];
        }
    }
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        const uint32_t srep = d_inline_rep[cap];
        if (srep != kEmptyRowId) {
            const uint32_t g = atomicAdd(d_cursor, 1u);
            d_rep_rows[g] = srep;
            d_counts_out[g] = d_inline_cnt[cap];
        }
    }
}

// Single-pass fused Insert + Multi-Agg kernels for local hash aggregation (inline64 & inline128).
template <bool kPair32>
__launch_bounds__(256)
__global__ void LocalInsertInline64MultiAggKernel(
    GaggKeySet keys, GaggAggSet aggs, const uint64_t *global_filter,
    const uint32_t *d_row_ids_or_null, uint64_t num_rows, uint64_t *d_inline_keys,
    uint32_t *d_inline_rep, AggSoaSet slot_soa, uint64_t cap, uint64_t max_probe,
    uint32_t *d_row_slots_or_null, uint32_t *d_need_grow) {
    __shared__ uint32_t s_comb_slot[kFusedMultiCombSlots];
    __shared__ SmemWord64 s_comb_pool[kAggCombPoolWords];
    __shared__ uint16_t s_agg_off[TQEX_GROUPED_AGG_MAX_AGGS];
    const bool comb_on = (FusedMultiCombSetup(aggs, s_comb_slot, s_comb_pool, s_agg_off) != 0u);
    const RegCoalPlan rp = MakeRegCoalPlan(aggs);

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
                FusedMultiCombFlushReg(aggs, slot_soa, rp, s_comb_slot, s_comb_pool, s_agg_off,
                                       comb_on, prev_slot, prev_cstar_run, s0, s1);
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
        if (rp.num_coal >= 1u) RegCoalAccumSlot(aggs.aggs[rp.coal_idx[0]], s0, r);
        if (rp.num_coal >= 2u) RegCoalAccumSlot(aggs.aggs[rp.coal_idx[1]], s1, r);
        if (rp.direct_mask != 0u) {
            FusedMultiCombAccumDirectMask(aggs, slot_soa, rp.direct_mask, s_comb_slot, s_comb_pool,
                                          s_agg_off, comb_on, matched, r);
        }
    }

    if (!aborted && has_prev) {
        FusedMultiCombFlushReg(aggs, slot_soa, rp, s_comb_slot, s_comb_pool, s_agg_off, comb_on,
                               prev_slot, prev_cstar_run, s0, s1);
    }
    FusedMultiCombFlushToSoa(aggs, slot_soa, s_comb_slot, s_comb_pool, s_agg_off, comb_on,
                             d_need_grow);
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
    const bool comb_on = (FusedMultiCombSetup(aggs, s_comb_slot, s_comb_pool, s_agg_off) != 0u);
    const RegCoalPlan rp = MakeRegCoalPlan(aggs);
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
    RegCoalSlot s1{};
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
                FusedMultiCombFlushReg(aggs, slot_soa, rp, s_comb_slot, s_comb_pool, s_agg_off,
                                       comb_on, prev_slot, prev_cstar_run, s0, s1);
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
        if (rp.num_coal >= 1u) RegCoalAccumSlot(aggs.aggs[rp.coal_idx[0]], s0, r);
        if (rp.num_coal >= 2u) RegCoalAccumSlot(aggs.aggs[rp.coal_idx[1]], s1, r);
        if (rp.direct_mask != 0u) {
            FusedMultiCombAccumDirectMask(aggs, slot_soa, rp.direct_mask, s_comb_slot, s_comb_pool,
                                          s_agg_off, comb_on, matched, r);
        }
    }

    if (!aborted && has_prev) {
        FusedMultiCombFlushReg(aggs, slot_soa, rp, s_comb_slot, s_comb_pool, s_agg_off, comb_on,
                               prev_slot, prev_cstar_run, s0, s1);
    }
    FusedMultiCombFlushToSoa(aggs, slot_soa, s_comb_slot, s_comb_pool, s_agg_off, comb_on,
                             d_need_grow);
}

__launch_bounds__(256)
__global__ void LocalInsertInline128MultiAggKernel(
    GaggKeySet keys, GaggAggSet aggs, const uint64_t *global_filter,
    const uint32_t *d_row_ids_or_null, uint64_t num_rows, uint64_t *d_entries, uint64_t *d_k0,
    uint64_t *d_k1, AggSoaSet slot_soa, uint64_t cap_mask, uint64_t max_probe,
    uint32_t *d_row_slots_or_null, uint32_t *d_need_grow) {
    __shared__ uint32_t s_comb_slot[kFusedMultiCombSlots];
    __shared__ SmemWord64 s_comb_pool[kAggCombPoolWords];
    __shared__ uint16_t s_agg_off[TQEX_GROUPED_AGG_MAX_AGGS];
    const bool comb_on = (FusedMultiCombSetup(aggs, s_comb_slot, s_comb_pool, s_agg_off) != 0u);
    const RegCoalPlan rp = MakeRegCoalPlan(aggs);

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);

    bool has_prev = false;
    uint64_t prev_k0 = 0ULL;
    uint64_t prev_k1 = 0ULL;
    uint32_t prev_slot = kEmptyRowId;
    uint64_t prev_cstar_run = 0ULL;
    RegCoalSlot s0{};
    RegCoalSlot s1{};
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
        const uint64_t k0 = EncodeTotalOrderKey64(keys.cols[0], r);
        const uint64_t k1 = EncodeTotalOrderKey64(keys.cols[1], r);
        uint32_t matched = kEmptyRowId;
        if (has_prev && k0 == prev_k0 && k1 == prev_k1) {
            matched = prev_slot;
        } else {
            if (has_prev) {
                FusedMultiCombFlushReg(aggs, slot_soa, rp, s_comb_slot, s_comb_pool, s_agg_off,
                                       comb_on, prev_slot, prev_cstar_run, s0, s1);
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
                uint64_t cur = AtomicLoadU64(&d_entries[sl]);
                if (cur == kEmptyEntryU64) {
                    const uint64_t prev =
                        AtomicCasU64(&d_entries[sl], kEmptyEntryU64, desired_pending);
                    if (prev == kEmptyEntryU64) {
                        d_k0[sl] = k0;
                        d_k1[sl] = k1;
                        __threadfence();
                        (void)AtomicCasU64(&d_entries[sl], desired_pending, desired_ready);
                        matched = static_cast<uint32_t>(sl);
                        break;
                    }
                    cur = prev;
                }
                if (static_cast<uint32_t>(cur >> 33u) == tag31) {
                    if (((cur >> 32u) & 1ULL) != 0ULL) {
                        if (d_k0[sl] == k0 && d_k1[sl] == k1) {
                            matched = static_cast<uint32_t>(sl);
                            break;
                        }
                    } else {
                        const uint32_t crow = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
                        if (EncodeTotalOrderKey64(keys.cols[0], crow) == k0 &&
                            EncodeTotalOrderKey64(keys.cols[1], crow) == k1) {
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
        if (rp.num_coal >= 1u) RegCoalAccumSlot(aggs.aggs[rp.coal_idx[0]], s0, r);
        if (rp.num_coal >= 2u) RegCoalAccumSlot(aggs.aggs[rp.coal_idx[1]], s1, r);
        if (rp.direct_mask != 0u) {
            FusedMultiCombAccumDirectMask(aggs, slot_soa, rp.direct_mask, s_comb_slot, s_comb_pool,
                                          s_agg_off, comb_on, matched, r);
        }
    }

    if (!aborted && has_prev) {
        FusedMultiCombFlushReg(aggs, slot_soa, rp, s_comb_slot, s_comb_pool, s_agg_off, comb_on,
                               prev_slot, prev_cstar_run, s0, s1);
    }
    FusedMultiCombFlushToSoa(aggs, slot_soa, s_comb_slot, s_comb_pool, s_agg_off, comb_on,
                             d_need_grow);
}

__global__ void LocalCompactInline64MultiAggKernel(
    GaggAggSet aggs, const uint64_t *d_inline_keys, const uint32_t *d_inline_rep,
    AggSoaSet slot_soa, uint64_t cap, uint32_t *d_slot_gid_or_null, uint32_t *d_rep_rows,
    AggSoaSet dst_soa, uint32_t *d_cursor) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t sl = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; sl < cap;
         sl += stride) {
        if (d_inline_keys[sl] != kEmptyInlineKey) {
            const uint32_t g = atomicAdd(d_cursor, 1u);
            if (d_slot_gid_or_null != nullptr) d_slot_gid_or_null[sl] = g;
            d_rep_rows[g] = d_inline_rep[sl];
            CopySoaSlotToGroup(aggs, slot_soa, static_cast<uint32_t>(sl), dst_soa, g);
        }
    }
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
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
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t sl = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; sl < cap;
         sl += stride) {
        const uint64_t ent = d_entries[sl];
        if (ent != kEmptyEntryU64) {
            const uint32_t g = atomicAdd(d_cursor, 1u);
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
            if (rp.num_coal >= 1u) RegCoalAccumSlot(aggs.aggs[rp.coal_idx[0]], s0, r);
            if (rp.num_coal >= 2u) RegCoalAccumSlot(aggs.aggs[rp.coal_idx[1]], s1, r);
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

// Helper: Runs exact hash aggregation on a row subset (or full table) for A7.
int32_t AggregateRowsIntoSoa(hipStream_t stream, uint8_t *h_meta, const GaggResolvedContext &ctx,
                             const uint32_t *d_row_ids_or_null, uint64_t num_rows,
                             const uint64_t *global_filter_or_null, uint64_t expected_ndv,
                             uint64_t &out_groups, DeviceBuf &d_rep_rows_out,
                             DeviceBuf &d_soa_buf_out, AggSoaSet &soa_out,
                             ScratchBudgetTracker &tracker,
                             DeviceBuf *d_row_gids_out = nullptr) {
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
    const bool ma_write_slots = ctx.has_any_distinct || (d_row_gids_out != nullptr);

    DeviceBuf d_row_slots;
    DeviceBuf d_flags;
    if (!d_flags.Alloc(sizeof(uint32_t) * 2u, &tracker)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }
    const bool need_row_slots_init =
        (!use_fused_cstar && !use_fused_multi_agg) || (use_fused_multi_agg && ma_write_slots);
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
        size_t free_b = 0u;
        size_t total_b = 0u;
        if (!HipFail(hipMemGetInfo(&free_b, &total_b)) && free_b > 0u) {
            const uint64_t max_init_cap =
                (static_cast<uint64_t>(free_b) / 4ULL) / init_slot_bytes;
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
        if (!use_inline64 && use_inline128) {
            const size_t per_slot = 3u * sizeof(uint64_t) +
                                    (use_fused_cstar ? sizeof(uint64_t) : sizeof(uint32_t));
            size_t need_128 = 0u;
            if (ht_cap >= 0xFFFFFFFFULL ||
                !CheckedMul(static_cast<size_t>(ht_cap), per_slot, need_128)) {
                use_inline128 = false;
            } else if (tracker.budget_bytes > 0ULL) {
                if (!tracker.CanReserve(need_128 + 65536u)) use_inline128 = false;
            } else {
                size_t free_b = 0u;
                size_t total_b = 0u;
                if (!HipFail(hipMemGetInfo(&free_b, &total_b)) && free_b > 0u &&
                    need_128 > free_b / 3u) {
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
            } else if (ma_ok) {
                size_t free_b = 0u;
                size_t total_b = 0u;
                if (!HipFail(hipMemGetInfo(&free_b, &total_b)) && free_b > 0u &&
                    slot_soa_bytes > free_b / 4u) {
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
                if (!d_row_slots.ptr &&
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
                if (fused_ma_has_vmm) {
                    LocalInsertInline64MultiAggVarcharKernel<<<igrid, kBlockThreads, 0, stream>>>(
                        ctx.keys, ctx.aggs, global_filter_or_null, d_row_ids_or_null, num_rows,
                        d_inline_keys.As<uint64_t>(), d_inline_rep.As<uint32_t>(), slot_soa, ht_cap,
                        max_probe, d_rs_ptr, &flags[0], inline_pair32 ? 1u : 0u);
                } else if (inline_pair32) {
                    LocalInsertInline64MultiAggKernel<true><<<igrid, kBlockThreads, 0, stream>>>(
                        ctx.keys, ctx.aggs, global_filter_or_null, d_row_ids_or_null, num_rows,
                        d_inline_keys.As<uint64_t>(), d_inline_rep.As<uint32_t>(), slot_soa, ht_cap,
                        max_probe, d_rs_ptr, &flags[0]);
                } else {
                    LocalInsertInline64MultiAggKernel<false><<<igrid, kBlockThreads, 0, stream>>>(
                        ctx.keys, ctx.aggs, global_filter_or_null, d_row_ids_or_null, num_rows,
                        d_inline_keys.As<uint64_t>(), d_inline_rep.As<uint32_t>(), slot_soa, ht_cap,
                        max_probe, d_rs_ptr, &flags[0]);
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
                LocalInsertInline128MultiAggKernel<<<igrid, kBlockThreads, 0, stream>>>(
                    ctx.keys, ctx.aggs, global_filter_or_null, d_row_ids_or_null, num_rows,
                    d_entries.As<uint64_t>(), d_k0.As<uint64_t>(), d_k1.As<uint64_t>(), slot_soa,
                    ht_cap - 1ULL, max_probe, ma_write_slots ? d_row_slots.As<uint32_t>() : nullptr,
                    &flags[0]);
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

    if (use_fused_multi_agg) {
        if (ma_write_slots) {
            const size_t slot_gid_count =
                static_cast<size_t>(use_inline64 ? (ht_cap + 1ULL) : ht_cap);
            if (!d_slot_gid.Alloc(slot_gid_count * sizeof(uint32_t), &tracker)) {
                return TQEX_GAGG_ERR_DEVICE_ALLOC;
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
            if (ctx.has_any_distinct) {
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
        if (!SyncStream(stream)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        stream_guard.Disarm();
        return TQEX_GAGG_OK;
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
        if (HipFail(hipGetLastError()) || !SyncStream(stream)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        stream_guard.Disarm();
        return TQEX_GAGG_OK;
    }

    const size_t slot_gid_count = static_cast<size_t>(use_inline64 ? (ht_cap + 1ULL) : ht_cap);
    if (!d_slot_gid.Alloc(slot_gid_count * sizeof(uint32_t), &tracker)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }
    if (use_inline64) {
        LocalCompactInline64SlotsKernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)),
                                          kBlockThreads, 0, stream>>>(
            d_inline_keys.As<uint64_t>(), d_inline_rep.As<uint32_t>(), ht_cap,
            d_slot_gid.As<uint32_t>(), d_rep_rows_out.As<uint32_t>(), &flags[1]);
        if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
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
        if (ctx.has_any_distinct) {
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
    if (!SyncStream(stream)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    stream_guard.Disarm();
    return TQEX_GAGG_OK;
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
    if (num_rows == 0ULL) return SyncStream(stream) ? TQEX_GAGG_OK : TQEX_GAGG_ERR_KERNEL_LAUNCH;

    const int32_t hint = agg.distinct_tier_hint;
    const bool is_int_or_bool =
        IsIntegerDType(agg.val_col.dtype) || agg.val_col.dtype == TQEX_TCR_BOOL;

    // Tier 0: Single-group LocalDict-only COUNT(DISTINCT) over weighted dictionary entries of an
    // all-LocalDict COL_VARCHAR_NATIVE_COMP column (avoids scanning 100M rows when ~1-2M entries!).
    if (num_groups == 1ULL && d_global_filter == nullptr && d_row_ids_or_null == nullptr &&
        d_row_gids == nullptr && agg.has_filter == 0u && hint != TQEX_GAGG_DISTINCT_SORT_DEDUP &&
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
                return SyncStream(stream) ? TQEX_GAGG_OK : TQEX_GAGG_ERR_KERNEL_LAUNCH;
            }
            uint64_t max_ld_bytes = 0ULL;
            if (tracker.budget_bytes > 0ULL) {
                max_ld_bytes = (tracker.budget_bytes > tracker.current_bytes)
                                   ? ((tracker.budget_bytes - tracker.current_bytes) * 3ULL) / 4ULL
                                   : 0ULL;
            } else {
                size_t free_b = 0u;
                size_t total_b = 0u;
                if (!HipFail(hipMemGetInfo(&free_b, &total_b)) && free_b > 0u) {
                    max_ld_bytes = (static_cast<uint64_t>(free_b) * 2ULL) / 3ULL;
                } else {
                    max_ld_bytes = 2ULL << 30;
                }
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
                !HipFail(hipMemcpyAsync(d_ld_prefix.ptr, h_ld_prefix.data(), pfx_bytes,
                                        hipMemcpyHostToDevice, stream))) {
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

    // Tier 1: Dense Bitset (BITSET)
    // Skip wasted domain scan in AUTO mode on full 8-byte integer columns (fixed_width == 8 is
    // already proven wider than 32-bit by the column store; multi-group flat I64/U64 cannot use
    // per-group dense bitsets across large 64-bit domains).
    const bool skip_auto_bitset_domain =
        (hint == TQEX_GAGG_DISTINCT_AUTO) && (num_rows >= 65536ULL) &&
        ((agg.val_col.fixed_width == 8u) ||
         (num_groups > 1ULL &&
          (agg.val_col.dtype == TQEX_TCR_I64 || agg.val_col.dtype == TQEX_TCR_U64) &&
          agg.val_col.fixed_width == 0u));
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
            HipFail(hipMemsetAsync(d_max, 0x00, sizeof(uint64_t), stream)) ||
            HipFail(hipMemsetAsync(d_any, 0x00, sizeof(uint32_t), stream))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        const uint32_t grid = std::min<uint32_t>(256u, std::max<uint32_t>(1u, GridBlocksFor(num_rows)));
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

        const uint64_t diff = h_dom.max_ord - h_dom.min_ord;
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
    if (agg.val_col.is_flex_varchar == 2u && hint != TQEX_GAGG_DISTINCT_SORT_DEDUP) {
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

    // Fast 1-pass GPU open-addressing hash-set distinct counter for ungrouped or grouped
    // (num_groups <= 65536, num_rows >= 65536, non-I128): avoids 800 MiB row/gid compaction
    // and O(N log N) RadixSort / string MergeSort; overflows cleanly to exact Tier 2/3 fallback.
    if (hint != TQEX_GAGG_DISTINCT_SORT_DEDUP && num_groups <= 65536ULL &&
        num_rows >= 65536ULL && num_rows < 0xFFFFFFFFULL &&
        agg.val_col.dtype != TQEX_TCR_I128) {
        const bool is_fixed64_val =
            (agg.val_col.is_flex_varchar == 0u) && (agg.val_col.data != nullptr) &&
            IsFixed64EncodableDType(agg.val_col.dtype);
        const bool use_inline_single = (num_groups == 1ULL) && is_fixed64_val;
        const bool use_inline_pair32 =
            (num_groups > 1ULL) && CanPackDistinctValAsU32(agg.val_col);
        const bool use_direct_fixed64 =
            !use_inline_single && !use_inline_pair32 && is_fixed64_val;

        uint64_t max_ht_bytes = 0ULL;
        if (tracker.budget_bytes > 0ULL) {
            max_ht_bytes = (tracker.budget_bytes > tracker.current_bytes)
                               ? ((tracker.budget_bytes - tracker.current_bytes) * 3ULL) / 4ULL
                               : 0ULL;
        } else {
            size_t free_b = 0u;
            size_t total_b = 0u;
            if (!HipFail(hipMemGetInfo(&free_b, &total_b)) && free_b > 0u) {
                max_ht_bytes = (static_cast<uint64_t>(free_b) * 2ULL) / 3ULL;
            } else {
                max_ht_bytes = 2ULL << 30;
            }
        }
        constexpr uint64_t kMaxDirectDistinctCap = 268435456ULL; // 256M slots = 2 GiB cap
        const uint64_t max_needed_cap =
            std::min<uint64_t>(kMaxDirectDistinctCap,
                               NextPow2(std::max<uint64_t>(4096ULL, num_rows * 2ULL)));
        const uint64_t init_target =
            std::max<uint64_t>(std::max<uint64_t>(4096ULL, num_rows / 2ULL), num_groups * 2ULL);
        uint64_t ht_cap = NextPow2(std::min<uint64_t>(init_target, 67108864ULL));
        while (ht_cap > 4096ULL &&
               (ht_cap * sizeof(uint64_t) > max_ht_bytes ||
                !tracker.CanReserve(ht_cap * sizeof(uint64_t) + 4096ULL))) {
            ht_cap >>= 1u;
        }

        DeviceBuf d_ctrl;
        if (max_ht_bytes >= ht_cap * sizeof(uint64_t) &&
            tracker.CanReserve(ht_cap * sizeof(uint64_t) + 4096ULL) &&
            d_ctrl.Alloc(sizeof(uint32_t) * 2u, &tracker)) {
            DeviceBuf d_entries;
            const uint32_t dgrid = std::min<uint32_t>(
                kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(num_rows)));
            while (ht_cap <= max_needed_cap && ht_cap * sizeof(uint64_t) <= max_ht_bytes &&
                   tracker.CanReserve(ht_cap * sizeof(uint64_t))) {
                if (!d_entries.Alloc(static_cast<size_t>(ht_cap) * sizeof(uint64_t), &tracker)) {
                    break;
                }
                if (HipFail(hipMemsetAsync(d_entries.ptr, 0xFF,
                                           static_cast<size_t>(ht_cap) * sizeof(uint64_t),
                                           stream)) ||
                    HipFail(hipMemsetAsync(d_ctrl.ptr, 0, sizeof(uint32_t) * 2u, stream)) ||
                    HipFail(hipMemsetAsync(d_distinct_counts_out, 0,
                                           static_cast<size_t>(num_groups) * sizeof(uint64_t),
                                           stream))) {
                    return TQEX_GAGG_ERR_KERNEL_LAUNCH;
                }
                const bool is_last_try =
                    (ht_cap >= max_needed_cap) ||
                    ((ht_cap << 1u) > max_needed_cap) ||
                    ((ht_cap << 1u) * sizeof(uint64_t) > max_ht_bytes);
                const uint64_t max_probe =
                    is_fixed64_val
                        ? std::min<uint64_t>(ht_cap, 128ULL)
                        : (is_last_try ? std::min<uint64_t>(ht_cap, 512ULL)
                                       : std::min<uint64_t>(ht_cap, 128ULL));
                const bool direct_u64 =
                    (agg.val_col.has_nulls == 0u) &&
                    (agg.val_col.dtype == TQEX_TCR_I64 || agg.val_col.dtype == TQEX_TCR_U64) &&
                    (agg.val_col.fixed_width == 0u || agg.val_col.fixed_width == 8u);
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
                        DistinctDirectFixed64HashKernel<true><<<dgrid, kBlockThreads, 0, stream>>>(
                            agg, d_global_filter, d_row_ids_or_null, d_row_gids, num_rows,
                            static_cast<uint32_t>(num_groups), d_entries.As<uint64_t>(),
                            ht_cap - 1ULL, max_probe, d_distinct_counts_out, d_ctrl.As<uint32_t>());
                    } else {
                        DistinctDirectFixed64HashKernel<false><<<dgrid, kBlockThreads, 0, stream>>>(
                            agg, d_global_filter, d_row_ids_or_null, d_row_gids, num_rows,
                            static_cast<uint32_t>(num_groups), d_entries.As<uint64_t>(),
                            ht_cap - 1ULL, max_probe, d_distinct_counts_out, d_ctrl.As<uint32_t>());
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
                d_entries.Reset();
                if (is_last_try) break;
                const uint64_t next_cap = ht_cap << 1u;
                if (next_cap <= ht_cap) break;
                ht_cap = next_cap;
            }
            d_entries.Reset();
            // Clear any partial counts written before falling back to exact Tier 2/3.
            if (HipFail(hipMemsetAsync(d_distinct_counts_out, 0,
                                       static_cast<size_t>(num_groups) * sizeof(uint64_t),
                                       stream))) {
                return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            }
        }
    }

    // Compact strictly passing, non-NULL rows for Tier 2 (GROUP_HASH) or Tier 3 (SORT_DEDUP).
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

    if (!IsRowIdMinMaxDType(agg.val_col.dtype)) {
        // 2-pass stable RadixSortPairs: Pass 1 by canonical_val, Pass 2 by group_id.
        DeviceBuf d_ord_in;
        DeviceBuf d_ord_out;
        DeviceBuf d_idx_in;
        DeviceBuf d_idx_mid;
        DeviceBuf d_gid_mid;
        DeviceBuf d_gid_out;
        size_t t1 = 0u;
        size_t t2 = 0u;
        if (HipFail(tqex_tcr_prim::RadixSortPairs(
                nullptr, t1, static_cast<const uint64_t *>(nullptr),
                static_cast<uint64_t *>(nullptr), static_cast<const uint32_t *>(nullptr),
                static_cast<uint32_t *>(nullptr), vn, false, nullptr)) ||
            HipFail(tqex_tcr_prim::RadixSortPairs(
                nullptr, t2, static_cast<const uint32_t *>(nullptr),
                static_cast<uint32_t *>(nullptr), static_cast<const uint32_t *>(nullptr),
                static_cast<uint32_t *>(nullptr), vn, false, nullptr))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        DeviceBuf d_tmp;
        if (!d_ord_in.Alloc(vn * sizeof(uint64_t), &tracker) ||
            !d_ord_out.Alloc(vn * sizeof(uint64_t), &tracker) ||
            !d_idx_in.Alloc(vn * sizeof(uint32_t), &tracker) ||
            !d_idx_mid.Alloc(vn * sizeof(uint32_t), &tracker) ||
            !d_gid_mid.Alloc(vn * sizeof(uint32_t), &tracker) ||
            !d_gid_out.Alloc(vn * sizeof(uint32_t), &tracker) ||
            !d_tmp.Alloc(std::max<size_t>(kScratchAlign, std::max(t1, t2)), &tracker)) {
            return TQEX_GAGG_ERR_DEVICE_ALLOC;
        }
        DistinctExtractOrdKeysKernel<<<vgrid, kBlockThreads, 0, stream>>>(
            agg.val_col, d_val_rows.As<uint32_t>(), vn, d_ord_in.As<uint64_t>(),
            d_idx_in.As<uint32_t>());
        size_t st1 = d_tmp.bytes;
        if (HipFail(tqex_tcr_prim::RadixSortPairs(
                d_tmp.ptr, st1, d_ord_in.As<uint64_t>(), d_ord_out.As<uint64_t>(),
                d_idx_in.As<uint32_t>(), d_idx_mid.As<uint32_t>(), vn, false, stream))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        GatherU32Kernel<<<vgrid, kBlockThreads, 0, stream>>>(
            d_val_gids.As<uint32_t>(), d_idx_mid.As<uint32_t>(), vn, d_gid_mid.As<uint32_t>());
        size_t st2 = d_tmp.bytes;
        if (HipFail(tqex_tcr_prim::RadixSortPairs(
                d_tmp.ptr, st2, d_gid_mid.As<uint32_t>(), d_gid_out.As<uint32_t>(),
                d_idx_mid.As<uint32_t>(), d_sorted_idx.As<uint32_t>(), vn, false, stream))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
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

    DistinctCountSortedKernel<<<vgrid, kBlockThreads, 0, stream>>>(
        agg.val_col, d_val_rows.As<uint32_t>(), d_val_gids.As<uint32_t>(),
        d_sorted_idx.As<uint32_t>(), vn, d_distinct_counts_out);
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

    if (!SyncStream(stream)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    d_k_in.Reset();
    d_k_out.Reset();
    d_rows.Reset();
    d_tmp.Reset();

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
    if (HipFail(hipGetLastError()) || !SyncStream(stream)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    d_heads.Reset();
    d_stmp.Reset();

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
            if (!SyncStream(stream)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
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
        if (HipFail(hipGetLastError()) || !SyncStream(stream)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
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
    if (!sc || !sc.Ensure(4096u, 4096u, device_id)) return TQEX_GAGG_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;

    const uint64_t active_rows = ctx.active_row_count;
    const uint32_t *d_act_rows = ctx.d_active_rows;
    if (active_rows == 0ULL || (plan->has_limit != 0u && plan->limit_k == 0ULL)) {
        return FinalizeEmptyResult(stream, ctx, TQEX_GAGG_VARIANT_A7_BLOOM_TOPK, result);
    }

    uint64_t total_groups = 0ULL;
    DeviceBuf d_rep_rows;
    DeviceBuf d_soa_buf;
    AggSoaSet soa{};
    bool bloom_verified = false;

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

    bool key_pair32 = false;
    int key_hash_mode = 0;
    if (CanUseInlineFixed64Key(ctx.keys, key_pair32)) {
        key_hash_mode = key_pair32 ? 2 : 1;
    } else if (CanUseInlineFixed2Key128(ctx.keys)) {
        key_hash_mode = 3;
    }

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
            DeviceBuf d_not_const;
            bool need_const_buf = false;
            for (uint32_t k = 0u; k < ctx.keys.num_keys; ++k) {
                if (static_cast<int32_t>(k) != k_ld && !ctx.key_is_known_const[k]) {
                    need_const_buf = true;
                    break;
                }
            }
            if (need_const_buf) {
                if (!d_not_const.Alloc(sizeof(uint32_t), &tracker)) {
                    ld_eligible = false;
                } else {
                    const uint32_t cgrid = std::min<uint32_t>(
                        kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(active_rows)));
                    for (uint32_t k = 0u; k < ctx.keys.num_keys && ld_eligible; ++k) {
                        if (static_cast<int32_t>(k) == k_ld || ctx.key_is_known_const[k]) continue;
                        if (HipFail(hipMemsetAsync(d_not_const.ptr, 0, sizeof(uint32_t), stream))) {
                            ld_eligible = false;
                            break;
                        }
                        CheckColAllEqualKernel<<<cgrid, kBlockThreads, 0, stream>>>(
                            ctx.keys.cols[k], active_rows, d_not_const.As<uint32_t>());
                        uint32_t h_nc = 1u;
                        if (HipFail(hipGetLastError()) ||
                            HipFail(hipMemcpyAsync(sc.h_meta(), d_not_const.ptr, sizeof(uint32_t),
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

            const size_t cms_bytes = static_cast<size_t>(kCmsWidth) * 2u * sizeof(uint32_t);
            const size_t hh_slots_bytes = static_cast<size_t>(kCmsHhCap) * sizeof(uint64_t);
            const size_t hh_hash_bytes = static_cast<size_t>(kCmsHhCap) * sizeof(uint64_t);
            const size_t hh_lb_bytes = static_cast<size_t>(kCmsHhCap) * sizeof(uint32_t);
            DeviceBuf d_cms;
            DeviceBuf d_hh_slots;
            DeviceBuf d_hh_hash;
            DeviceBuf d_hh_lb;
            DeviceBuf d_hh_occ;
            DeviceBuf d_special;
            if (tracker.CanReserve(cms_bytes + hh_slots_bytes + hh_hash_bytes + hh_lb_bytes +
                                   8192u) &&
                d_cms.Alloc(cms_bytes, &tracker) && d_hh_slots.Alloc(hh_slots_bytes, &tracker) &&
                d_hh_hash.Alloc(hh_hash_bytes, &tracker) && d_hh_lb.Alloc(hh_lb_bytes, &tracker) &&
                d_hh_occ.Alloc(sizeof(uint32_t), &tracker) &&
                d_special.Alloc(4u * sizeof(uint64_t), &tracker)) {
                uint64_t init_spec[4] = {0ULL, 0ULL, kEmptyEntryU64, kEmptyEntryU64};
                std::memcpy(sc.h_meta(), init_spec, sizeof(init_spec));
                if (!HipFail(hipMemsetAsync(d_cms.ptr, 0, cms_bytes, stream)) &&
                    !HipFail(hipMemsetAsync(d_hh_slots.ptr, 0xFF, hh_slots_bytes, stream)) &&
                    !HipFail(hipMemsetAsync(d_hh_hash.ptr, 0, hh_hash_bytes, stream)) &&
                    !HipFail(hipMemsetAsync(d_hh_lb.ptr, 0, hh_lb_bytes, stream)) &&
                    !HipFail(hipMemsetAsync(d_hh_occ.ptr, 0, sizeof(uint32_t), stream)) &&
                    !HipFail(hipMemcpyAsync(d_special.ptr, sc.h_meta(), sizeof(init_spec),
                                            hipMemcpyHostToDevice, stream))) {
                    const uint32_t egrid = std::min<uint32_t>(
                        kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(total_entries)));
                    uint32_t *d_cms0 = d_cms.As<uint32_t>();
                    uint32_t *d_cms1 = d_cms0 + kCmsWidth;
                    const uint32_t hh_thresh =
                        (active_rows < 2000000ULL)
                            ? 32u
                            : std::max<uint32_t>(
                                  64u, static_cast<uint32_t>(
                                           std::min<uint64_t>(active_rows >> 18u, 16384ULL)));
                    if (ctx.key_ephemeral_hashes_deferred[k_idx] &&
                        ctx.key_ephemeral_dict_h64_mut[k_idx] != nullptr) {
                        A7LocalDictFusedHashCmsPass1Kernel<<<egrid, kBlockThreads, 0, stream>>>(
                            vn_view, d_local_weights, d_ld_prefix, num_segs, total_entries,
                            hh_thresh, ctx.key_ephemeral_dict_h64_mut[k_idx], d_cms0, d_cms1,
                            d_hh_slots.As<uint64_t>(), d_hh_hash.As<uint64_t>(),
                            d_hh_lb.As<uint32_t>(), d_hh_occ.As<uint32_t>(),
                            d_special.As<uint64_t>());
                        deferred_ld_hashes_computed = true;
                    } else {
                        A7LocalDictCmsPass1Kernel<<<egrid, kBlockThreads, 0, stream>>>(
                            vn_view, d_local_weights, d_dict_h64, d_ld_prefix, num_segs,
                            total_entries, hh_thresh, d_cms0, d_cms1, d_hh_slots.As<uint64_t>(),
                            d_hh_hash.As<uint64_t>(), d_hh_lb.As<uint32_t>(),
                            d_hh_occ.As<uint32_t>(), d_special.As<uint64_t>());
                    }

                    std::vector<uint32_t> h_hh_lb(kCmsHhCap, 0u);
                    uint64_t h_spec[4] = {0ULL, 0ULL, kEmptyEntryU64, kEmptyEntryU64};
                    if (!HipFail(hipGetLastError()) &&
                        !HipFail(hipMemcpyAsync(h_hh_lb.data(), d_hh_lb.ptr, hh_lb_bytes,
                                                hipMemcpyDeviceToHost, stream)) &&
                        !HipFail(hipMemcpyAsync(sc.h_meta(), d_special.ptr, sizeof(h_spec),
                                                hipMemcpyDeviceToHost, stream)) &&
                        SyncStream(stream)) {
                        std::memcpy(h_spec, sc.h_meta(), sizeof(h_spec));
                        d_hh_slots.Reset();
                        d_hh_hash.Reset();
                        d_hh_lb.Reset();
                        d_hh_occ.Reset();
                        d_special.Reset();

                        const uint64_t null_total = h_spec[0];
                        const uint64_t empty_total = h_spec[1];
                        const uint64_t null_eid = h_spec[2];
                        const uint64_t empty_eid = h_spec[3];
                        const bool has_null_grp = (null_total > 0ULL && null_eid != kEmptyEntryU64);
                        const bool has_empty_grp =
                            (empty_total > 0ULL && empty_eid != kEmptyEntryU64);

                        std::vector<uint64_t> lb_vals;
                        lb_vals.reserve(256u);
                        for (uint32_t v : h_hh_lb) {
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
                            const size_t cand_bytes =
                                static_cast<size_t>(total_entries) * sizeof(uint32_t);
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
                                    total_entries, t_lb, d_cms0, d_cms1, d_cand_eids.As<uint32_t>(),
                                    d_cand_weights.As<uint32_t>(), d_cand_cnt.As<uint32_t>());
                                uint32_t cand_cnt = 0u;
                                if (!HipFail(hipGetLastError()) &&
                                    !HipFail(hipMemcpyAsync(sc.h_meta(), d_cand_cnt.ptr,
                                                            sizeof(uint32_t), hipMemcpyDeviceToHost,
                                                            stream)) &&
                                    SyncStream(stream)) {
                                    std::memcpy(&cand_cnt, sc.h_meta(), sizeof(uint32_t));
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
    //   - Pass 1 updates a 2x4M L2-resident CMS (32 MiB; CMS(k) >= COUNT(col) >= COUNT(DISTINCT))
    //     with a 128-slot wait-free block SMEM pre-combiner and tracks up to 2048 distinct exact
    //     heavy keys in a 4096-slot hash-tagged HH table.
    //   - For COUNT(*)/COUNT(col), T_lb is the target_k-th largest d_hh_lb.
    //   - For COUNT(DISTINCT val), we evaluate exact COUNT(DISTINCT) on a bounded row subset of
    //     the top P <= 256 heavy-hitter groups (512-slot SMEM probe table) to obtain a provable
    //     lower bound T_d <= true K-th largest COUNT(DISTINCT); any group with CMS(k) < T_d
    //     satisfies COUNT(DISTINCT val) <= COUNT(val) <= CMS(k) < T_d and cannot enter Top-K!
    //   - Pass 2 keeps ALL active rows with CMS(k) >= T_lb, aggregates ONLY those, and verifies
    //     >= target_k final groups have exact order metric >= T_lb (fail-safe fallback otherwise).
    const bool is_count_distinct_order = (order_op == TQEX_GAGG_OP_COUNT_DISTINCT);
    bool skip_bloom = false;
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
            DeviceBuf d_sample_hash;
            DeviceBuf d_sample_cnt;
            DeviceBuf d_sample_stats;
            if (tracker.CanReserve(shash_bytes + scnt_bytes + 4096u) &&
                d_sample_hash.Alloc(shash_bytes, &tracker) &&
                d_sample_cnt.Alloc(scnt_bytes, &tracker) &&
                d_sample_stats.Alloc(4u * sizeof(uint32_t), &tracker) &&
                !HipFail(hipMemsetAsync(d_sample_hash.ptr, 0, shash_bytes, stream)) &&
                !HipFail(hipMemsetAsync(d_sample_cnt.ptr, 0, scnt_bytes, stream)) &&
                !HipFail(hipMemsetAsync(d_sample_stats.ptr, 0, 4u * sizeof(uint32_t), stream))) {
                uint64_t skew_step = active_rows / static_cast<uint64_t>(kA7SkewSampleRows);
                if (skew_step > 1ULL && (skew_step & 1ULL) == 0ULL) --skew_step;
                const uint32_t skew_blocks = kA7SkewSampleRows / kBlockThreads;
                auto launch_skew = [&](auto mode_tag) {
                    constexpr int kMode = decltype(mode_tag)::value;
                    A7SampleSkewKernel<kMode><<<skew_blocks, kBlockThreads, 0, stream>>>(
                        ctx.keys, ctx.aggs.global_filter, d_act_rows, active_rows, skew_step,
                        ord_ad.val_col, filter_ord_null, d_sample_hash.As<uint64_t>(),
                        d_sample_cnt.As<uint32_t>(), d_sample_stats.As<uint32_t>());
                };
                if (key_hash_mode == 1) launch_skew(std::integral_constant<int, 1>{});
                else if (key_hash_mode == 2) launch_skew(std::integral_constant<int, 2>{});
                else if (key_hash_mode == 3) launch_skew(std::integral_constant<int, 3>{});
                else launch_skew(std::integral_constant<int, 0>{});
                uint32_t h_stats[4] = {0u, 0u, 0u, 0u};
                if (!HipFail(hipGetLastError()) &&
                    !HipFail(hipMemcpyAsync(sc.h_meta(), d_sample_stats.ptr, sizeof(h_stats),
                                            hipMemcpyDeviceToHost, stream)) &&
                    SyncStream(stream)) {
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
                    }
                }
            }
        }

        const size_t cms_bytes = static_cast<size_t>(kCmsWidth) * 2u * sizeof(uint32_t);
        const size_t hh_slots_bytes = static_cast<size_t>(kCmsHhCap) * sizeof(uint64_t);
        const size_t hh_hash_bytes = static_cast<size_t>(kCmsHhCap) * sizeof(uint64_t);
        const size_t hh_rep_bytes = static_cast<size_t>(kCmsHhCap + 1u) * sizeof(uint32_t);
        const size_t hh_lb_bytes = static_cast<size_t>(kCmsHhCap + 1u) * sizeof(uint32_t);
        DeviceBuf d_cms;
        DeviceBuf d_hh_slots;
        DeviceBuf d_hh_hash;
        DeviceBuf d_hh_rep;
        DeviceBuf d_hh_lb;
        DeviceBuf d_hh_occ;
        if (!skip_cms &&
            tracker.CanReserve(cms_bytes + hh_slots_bytes + hh_hash_bytes + hh_rep_bytes +
                               hh_lb_bytes + 8192u) &&
            d_cms.Alloc(cms_bytes, &tracker) && d_hh_slots.Alloc(hh_slots_bytes, &tracker) &&
            d_hh_hash.Alloc(hh_hash_bytes, &tracker) && d_hh_rep.Alloc(hh_rep_bytes, &tracker) &&
            d_hh_lb.Alloc(hh_lb_bytes, &tracker) && d_hh_occ.Alloc(sizeof(uint32_t), &tracker)) {
            if (!HipFail(hipMemsetAsync(d_cms.ptr, 0, cms_bytes, stream)) &&
                !HipFail(hipMemsetAsync(d_hh_slots.ptr, 0xFF, hh_slots_bytes, stream)) &&
                !HipFail(hipMemsetAsync(d_hh_hash.ptr, 0, hh_hash_bytes, stream)) &&
                !HipFail(hipMemsetAsync(d_hh_rep.ptr, 0xFF, hh_rep_bytes, stream)) &&
                !HipFail(hipMemsetAsync(d_hh_lb.ptr, 0, hh_lb_bytes, stream)) &&
                !HipFail(hipMemsetAsync(d_hh_occ.ptr, 0, sizeof(uint32_t), stream))) {
                const uint32_t rgrid = std::max<uint32_t>(1u, GridBlocksFor(active_rows));
                const uint32_t cgrid = std::min<uint32_t>(kInsertMaxBlocks, rgrid);
                uint32_t *d_cms0 = d_cms.As<uint32_t>();
                uint32_t *d_cms1 = d_cms0 + kCmsWidth;
                const uint32_t hh_thresh =
                    (active_rows < 2000000ULL)
                        ? 32u
                        : std::max<uint32_t>(
                              64u, static_cast<uint32_t>(
                                       std::min<uint64_t>(active_rows >> 18u, 16384ULL)));

                auto launch_cms1 = [&](auto mode_tag) {
                    constexpr int kMode = decltype(mode_tag)::value;
                    A7CmsPass1Kernel<kMode><<<cgrid, kBlockThreads, 0, stream>>>(
                        ctx.keys, ctx.aggs.global_filter, d_act_rows, active_rows, ord_ad.val_col,
                        filter_ord_null, hh_thresh, d_cms0, d_cms1, d_hh_slots.As<uint64_t>(),
                        d_hh_hash.As<uint64_t>(), d_hh_rep.As<uint32_t>(), d_hh_lb.As<uint32_t>(),
                        d_hh_occ.As<uint32_t>());
                };
                if (key_hash_mode == 1) launch_cms1(std::integral_constant<int, 1>{});
                else if (key_hash_mode == 2) launch_cms1(std::integral_constant<int, 2>{});
                else if (key_hash_mode == 3) launch_cms1(std::integral_constant<int, 3>{});
                else launch_cms1(std::integral_constant<int, 0>{});

                std::vector<uint32_t> h_hh_lb(kCmsHhCap + 1u, 0u);
                std::vector<uint32_t> h_hh_rep;
                if (is_count_distinct_order) h_hh_rep.assign(kCmsHhCap + 1u, kEmptyRowId);
                bool hh_copy_ok =
                    !HipFail(hipGetLastError()) &&
                    !HipFail(hipMemcpyAsync(h_hh_lb.data(), d_hh_lb.ptr, hh_lb_bytes,
                                            hipMemcpyDeviceToHost, stream));
                if (hh_copy_ok && is_count_distinct_order) {
                    hh_copy_ok = !HipFail(hipMemcpyAsync(h_hh_rep.data(), d_hh_rep.ptr,
                                                         hh_rep_bytes, hipMemcpyDeviceToHost,
                                                         stream));
                }
                if (hh_copy_ok && SyncStream(stream)) {
                    d_hh_slots.Reset();
                    d_hh_hash.Reset();
                    d_hh_rep.Reset();
                    d_hh_lb.Reset();
                    d_hh_occ.Reset();

                    uint32_t t_lb = 0u;
                    if (!is_count_distinct_order) {
                        std::sort(h_hh_lb.begin(), h_hh_lb.end(), std::greater<uint32_t>{});
                        t_lb = h_hh_lb[static_cast<size_t>(needed_window - 1ULL)];
                    } else {
                        std::vector<std::pair<uint32_t, uint32_t>> cand_hh;
                        cand_hh.reserve(256u);
                        for (size_t s = 0u; s < h_hh_lb.size(); ++s) {
                            if (h_hh_lb[s] > 0u && h_hh_rep[s] != kEmptyRowId) {
                                cand_hh.emplace_back(h_hh_lb[s], h_hh_rep[s]);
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
                            std::vector<uint32_t> h_probe_reps(num_probes, kEmptyRowId);
                            for (uint32_t pi = 0u; pi < num_probes; ++pi) {
                                h_probe_reps[pi] = cand_hh[pi].second;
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

                            DeviceBuf d_probe_reps;
                            DeviceBuf d_ptab_hash;
                            DeviceBuf d_ptab_rep;
                            DeviceBuf d_ptab_gid;
                            DeviceBuf d_ptab_k0;
                            DeviceBuf d_ptab_k1;
                            DeviceBuf d_probe_gcnt;
                            DeviceBuf d_probe_rows;
                            DeviceBuf d_probe_gids;
                            DeviceBuf d_probe_cnt;
                            if (tracker.CanReserve(probe_rows_bytes * 2u + ptab_bytes + 16384u) &&
                                d_probe_reps.Alloc(static_cast<size_t>(num_probes) * sizeof(uint32_t),
                                                   &tracker) &&
                                d_ptab_hash.Alloc(static_cast<size_t>(kA7ProbeTableCap) *
                                                      sizeof(uint64_t),
                                                  &tracker) &&
                                d_ptab_rep.Alloc(static_cast<size_t>(kA7ProbeTableCap) *
                                                     sizeof(uint32_t),
                                                 &tracker) &&
                                d_ptab_gid.Alloc(static_cast<size_t>(kA7ProbeTableCap) *
                                                     sizeof(uint32_t),
                                                 &tracker) &&
                                (key_hash_mode == 0 ||
                                 d_ptab_k0.Alloc(static_cast<size_t>(kA7ProbeTableCap) *
                                                     sizeof(uint64_t),
                                                 &tracker)) &&
                                (key_hash_mode != 3 ||
                                 d_ptab_k1.Alloc(static_cast<size_t>(kA7ProbeTableCap) *
                                                     sizeof(uint64_t),
                                                 &tracker)) &&
                                d_probe_gcnt.Alloc(static_cast<size_t>(num_probes) * sizeof(uint32_t),
                                                   &tracker) &&
                                d_probe_rows.Alloc(probe_rows_bytes, &tracker) &&
                                d_probe_gids.Alloc(probe_rows_bytes, &tracker) &&
                                d_probe_cnt.Alloc(sizeof(uint32_t), &tracker) &&
                                !HipFail(hipMemcpyAsync(d_probe_reps.ptr, h_probe_reps.data(),
                                                        static_cast<size_t>(num_probes) *
                                                            sizeof(uint32_t),
                                                        hipMemcpyHostToDevice, stream)) &&
                                !HipFail(hipMemsetAsync(d_probe_gcnt.ptr, 0,
                                                        static_cast<size_t>(num_probes) *
                                                            sizeof(uint32_t),
                                                        stream)) &&
                                !HipFail(hipMemsetAsync(d_probe_cnt.ptr, 0, sizeof(uint32_t),
                                                        stream))) {
                                auto launch_probe = [&](auto mode_tag) {
                                    constexpr int kMode = decltype(mode_tag)::value;
                                    A7BuildProbeTableKernel<kMode><<<1u, kBlockThreads, 0, stream>>>(
                                        ctx.keys, d_probe_reps.As<uint32_t>(), num_probes,
                                        d_ptab_hash.As<uint64_t>(), d_ptab_rep.As<uint32_t>(),
                                        d_ptab_gid.As<uint32_t>(),
                                        d_ptab_k0.ptr ? d_ptab_k0.As<uint64_t>() : nullptr,
                                        d_ptab_k1.ptr ? d_ptab_k1.As<uint64_t>() : nullptr);
                                    A7FilterProbeGroupsKernel<kMode><<<cgrid, kBlockThreads, 0,
                                                                       stream>>>(
                                        ctx.keys, ctx.aggs.global_filter, d_act_rows, active_rows,
                                        ord_ad.val_col, filter_ord_null, d_ptab_hash.As<uint64_t>(),
                                        d_ptab_rep.As<uint32_t>(), d_ptab_gid.As<uint32_t>(),
                                        d_ptab_k0.ptr ? d_ptab_k0.As<uint64_t>() : nullptr,
                                        d_ptab_k1.ptr ? d_ptab_k1.As<uint64_t>() : nullptr,
                                        cap_per_group, d_probe_gcnt.As<uint32_t>(),
                                        d_probe_rows.As<uint32_t>(), d_probe_gids.As<uint32_t>(),
                                        d_probe_cnt.As<uint32_t>());
                                };
                                if (key_hash_mode == 1) launch_probe(std::integral_constant<int, 1>{});
                                else if (key_hash_mode == 2) launch_probe(std::integral_constant<int, 2>{});
                                else if (key_hash_mode == 3) launch_probe(std::integral_constant<int, 3>{});
                                else launch_probe(std::integral_constant<int, 0>{});

                                uint32_t probe_cnt = 0u;
                                if (!HipFail(hipGetLastError()) &&
                                    !HipFail(hipMemcpyAsync(sc.h_meta(), d_probe_cnt.ptr,
                                                            sizeof(uint32_t), hipMemcpyDeviceToHost,
                                                            stream)) &&
                                    SyncStream(stream)) {
                                    std::memcpy(&probe_cnt, sc.h_meta(), sizeof(uint32_t));
                                    d_probe_reps.Reset();
                                    d_ptab_hash.Reset();
                                    d_ptab_rep.Reset();
                                    d_ptab_gid.Reset();
                                    d_ptab_k0.Reset();
                                    d_ptab_k1.Reset();
                                    d_probe_gcnt.Reset();
                                    d_probe_cnt.Reset();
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
                                                std::vector<uint64_t> h_pdist(num_probes, 0ULL);
                                                if (!HipFail(hipMemcpyAsync(
                                                        h_pdist.data(), d_probe_distinct.ptr,
                                                        static_cast<size_t>(num_probes) *
                                                            sizeof(uint64_t),
                                                        hipMemcpyDeviceToHost, stream)) &&
                                                    SyncStream(stream)) {
                                                    std::sort(h_pdist.begin(), h_pdist.end(),
                                                              std::greater<uint64_t>{});
                                                    const uint64_t td64 = h_pdist[static_cast<size_t>(
                                                        needed_window - 1ULL)];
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

                    if (t_lb >= 8u) {
                        DeviceBuf d_cand_rows;
                        DeviceBuf d_cand_cnt;
                        const size_t cand_bytes = static_cast<size_t>(active_rows) * sizeof(uint32_t);
                        if (tracker.CanReserve(cand_bytes + 4096u) &&
                            d_cand_rows.Alloc(cand_bytes, &tracker) &&
                            d_cand_cnt.Alloc(sizeof(uint32_t), &tracker) &&
                            !HipFail(hipMemsetAsync(d_cand_cnt.ptr, 0, sizeof(uint32_t), stream))) {
                            auto launch_cms2 = [&](auto mode_tag) {
                                constexpr int kMode = decltype(mode_tag)::value;
                                A7CmsFilterCandidatesKernel<kMode><<<cgrid, kBlockThreads, 0, stream>>>(
                                    ctx.keys, ctx.aggs.global_filter, d_act_rows, active_rows, t_lb,
                                    d_cms0, d_cms1, d_cand_rows.As<uint32_t>(),
                                    d_cand_cnt.As<uint32_t>());
                            };
                            if (key_hash_mode == 1) launch_cms2(std::integral_constant<int, 1>{});
                            else if (key_hash_mode == 2) launch_cms2(std::integral_constant<int, 2>{});
                            else if (key_hash_mode == 3) launch_cms2(std::integral_constant<int, 3>{});
                            else launch_cms2(std::integral_constant<int, 0>{});

                            uint32_t cand_cnt = 0u;
                            if (!HipFail(hipGetLastError()) &&
                                !HipFail(hipMemcpyAsync(sc.h_meta(), d_cand_cnt.ptr,
                                                        sizeof(uint32_t), hipMemcpyDeviceToHost,
                                                        stream)) &&
                                SyncStream(stream)) {
                                std::memcpy(&cand_cnt, sc.h_meta(), sizeof(uint32_t));
                                d_cms.Reset();
                                d_cand_cnt.Reset();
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
                                        tracker, nullptr);
                                    d_cand_rows.Reset();
                                    if (arc == TQEX_GAGG_OK && total_groups >= needed_window) {
                                        DeviceBuf d_ge_t;
                                        if (d_ge_t.Alloc(sizeof(uint32_t), &tracker) &&
                                            !HipFail(hipMemsetAsync(d_ge_t.ptr, 0, sizeof(uint32_t),
                                                                    stream))) {
                                            A7CountGeThreshGroupsKernel<<<
                                                std::max<uint32_t>(1u, GridBlocksFor(total_groups)),
                                                kBlockThreads, 0, stream>>>(
                                                soa.ptrs[order_idx].u64_a, total_groups,
                                                static_cast<uint64_t>(t_lb),
                                                d_ge_t.As<uint32_t>());
                                            uint32_t ge_t = 0u;
                                            if (!HipFail(hipGetLastError()) &&
                                                !HipFail(hipMemcpyAsync(sc.h_meta(), d_ge_t.ptr,
                                                                        sizeof(uint32_t),
                                                                        hipMemcpyDeviceToHost,
                                                                        stream)) &&
                                                SyncStream(stream)) {
                                                std::memcpy(&ge_t, sc.h_meta(), sizeof(uint32_t));
                                                if (static_cast<uint64_t>(ge_t) >= needed_window) {
                                                    bloom_verified = true;
                                                }
                                            }
                                        }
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
        DeviceBuf d_b1;
        DeviceBuf d_b2;
        DeviceBuf d_cand_rows;
        DeviceBuf d_cand_cnt;
        uint32_t l1_words = 0u;
        uint32_t l2_words = 0u;
        bool bloom_alloc_ok = false;

        // L2-resident asymmetric 32 MiB L1 + 16 MiB L2 (48 MiB total) k=3 Bloom for >= 32M rows.
        if (active_rows >= 33554432ULL &&
            (plan->vram_budget_bytes == 0ULL || plan->vram_budget_bytes >= (96ULL << 20))) {
            bool asym_budget_ok = true;
            if (plan->vram_budget_bytes == 0ULL) {
                size_t free_b = 0u;
                size_t total_b = 0u;
                if (!HipFail(hipMemGetInfo(&free_b, &total_b)) && free_b > 0u &&
                    free_b < (640ULL << 20)) {
                    asym_budget_ok = false;
                }
            }
            const size_t l1_bytes = static_cast<size_t>(kBloomAsymL1Words) * sizeof(uint64_t);
            const size_t l2_bytes = static_cast<size_t>(kBloomAsymL2Words) * sizeof(uint64_t);
            const size_t cand_bytes = static_cast<size_t>(active_rows) * sizeof(uint32_t);
            if (asym_budget_ok && tracker.CanReserve(l1_bytes + l2_bytes + cand_bytes + 4096u) &&
                d_b1.Alloc(l1_bytes, &tracker) && d_b2.Alloc(l2_bytes, &tracker) &&
                d_cand_rows.Alloc(cand_bytes, &tracker) &&
                d_cand_cnt.Alloc(sizeof(uint32_t), &tracker)) {
                l1_words = kBloomAsymL1Words;
                l2_words = kBloomAsymL2Words;
                bloom_alloc_ok = true;
            } else {
                d_cand_cnt.Reset();
                d_cand_rows.Reset();
                d_b2.Reset();
                d_b1.Reset();
            }
        }

        if (!bloom_alloc_ok) {
            uint64_t max_level_bytes = static_cast<uint64_t>(kBloomMaxWords) * sizeof(uint64_t);
            if (plan->vram_budget_bytes > 0ULL) {
                max_level_bytes = std::min<uint64_t>(max_level_bytes, plan->vram_budget_bytes / 8ULL);
            } else {
                size_t free_b = 0u;
                size_t total_b = 0u;
                if (!HipFail(hipMemGetInfo(&free_b, &total_b)) && free_b > 0u) {
                    max_level_bytes =
                        std::min<uint64_t>(max_level_bytes, static_cast<uint64_t>(free_b) / 16ULL);
                }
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
            while (bloom_words >= kBloomMinWords) {
                if (d_b1.Alloc(static_cast<size_t>(bloom_words) * sizeof(uint64_t), &tracker) &&
                    d_b2.Alloc(static_cast<size_t>(bloom_words) * sizeof(uint64_t), &tracker) &&
                    d_cand_rows.Alloc(static_cast<size_t>(active_rows) * sizeof(uint32_t),
                                      &tracker) &&
                    d_cand_cnt.Alloc(sizeof(uint32_t), &tracker)) {
                    l1_words = bloom_words;
                    l2_words = bloom_words;
                    bloom_alloc_ok = true;
                    break;
                }
                d_cand_cnt.Reset();
                d_cand_rows.Reset();
                d_b2.Reset();
                d_b1.Reset();
                if (bloom_words == kBloomMinWords) break;
                bloom_words >>= 1u;
            }
        }

        if (bloom_alloc_ok) {
            const uint32_t l1_word_mask = l1_words - 1u;
            const uint32_t l2_word_mask = l2_words - 1u;
            if (!HipFail(hipMemsetAsync(d_b1.ptr, 0,
                                        static_cast<size_t>(l1_words) * sizeof(uint64_t),
                                        stream)) &&
                !HipFail(hipMemsetAsync(d_b2.ptr, 0,
                                        static_cast<size_t>(l2_words) * sizeof(uint64_t),
                                        stream)) &&
                !HipFail(hipMemsetAsync(d_cand_cnt.ptr, 0, sizeof(uint32_t), stream))) {
                const uint32_t rgrid = std::max<uint32_t>(1u, GridBlocksFor(active_rows));
                const uint32_t bgrid = std::min<uint32_t>(kInsertMaxBlocks, rgrid);
                auto launch_bloom = [&](auto mode_tag) {
                    constexpr int kMode = decltype(mode_tag)::value;
                    A7BloomBuild2LevelKernel<kMode><<<bgrid, kBlockThreads, 0, stream>>>(
                        ctx.keys, ctx.aggs.global_filter, d_act_rows, active_rows, l1_word_mask,
                        l2_word_mask, d_b1.As<uint64_t>(), d_b2.As<uint64_t>());
                    A7BloomFilterCandidatesKernel<kMode><<<bgrid, kBlockThreads, 0, stream>>>(
                        ctx.keys, ctx.aggs.global_filter, d_act_rows, active_rows, l2_word_mask,
                        d_b2.As<uint64_t>(), d_cand_rows.As<uint32_t>(), d_cand_cnt.As<uint32_t>());
                };
                if (key_hash_mode == 1) {
                    launch_bloom(std::integral_constant<int, 1>{});
                } else if (key_hash_mode == 2) {
                    launch_bloom(std::integral_constant<int, 2>{});
                } else if (key_hash_mode == 3) {
                    launch_bloom(std::integral_constant<int, 3>{});
                } else {
                    launch_bloom(std::integral_constant<int, 0>{});
                }
                uint32_t cand_cnt = 0u;
                if (!HipFail(hipGetLastError()) &&
                    !HipFail(hipMemcpyAsync(sc.h_meta(), d_cand_cnt.ptr, sizeof(uint32_t),
                                            hipMemcpyDeviceToHost, stream)) &&
                    SyncStream(stream)) {
                    std::memcpy(&cand_cnt, sc.h_meta(), sizeof(uint32_t));
                    d_b1.Reset();
                    d_b2.Reset();
                    if (cand_cnt == 0u && singleton_exact_eligible && needed_window <= 1048576ULL) {
                        // Zero multi-row candidates: every passing row is an exact singleton.
                        d_cand_rows.Reset();
                        d_cand_cnt.Reset();
                        const uint32_t need_singletons = static_cast<uint32_t>(needed_window);
                        DeviceBuf d_sing_rows;
                        DeviceBuf d_sing_cnt;
                        if (d_sing_rows.Alloc(static_cast<size_t>(need_singletons) * sizeof(uint32_t),
                                              &tracker) &&
                            d_sing_cnt.Alloc(sizeof(uint32_t), &tracker) &&
                            !HipFail(hipMemsetAsync(d_sing_cnt.ptr, 0, sizeof(uint32_t), stream))) {
                            const uint32_t sgrid = std::min<uint32_t>(512u, rgrid);
                            A7CollectSingletonsKernel<<<sgrid, kBlockThreads, 0, stream>>>(
                                ctx.aggs.global_filter, d_act_rows, nullptr, active_rows,
                                need_singletons, d_sing_rows.As<uint32_t>(),
                                d_sing_cnt.As<uint32_t>());
                            uint32_t h_sing_cnt = 0u;
                            if (!HipFail(hipGetLastError()) &&
                                !HipFail(hipMemcpyAsync(sc.h_meta(), d_sing_cnt.ptr,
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
                                            if (!HipFail(hipGetLastError()) && SyncStream(stream)) {
                                                d_rep_rows = std::move(d_new_rep);
                                                d_soa_buf = std::move(d_new_soa);
                                                soa = new_soa;
                                                total_groups = collected;
                                                bloom_verified = true;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    } else if (cand_cnt > 0u && static_cast<uint64_t>(cand_cnt) < active_rows) {
                        const uint64_t cand_ndv_est =
                            std::min<uint64_t>(static_cast<uint64_t>(cand_cnt), 16777216ULL);
                        // Pass d_row_gids_out = nullptr so pure COUNT(*) and fused multi-agg run
                        // single-pass without d_row_slots; the ge2 < needed_window singleton path
                        // excludes multi-row groups via a tiny probe table (zero re-aggregation!).
                        const int32_t arc = AggregateRowsIntoSoa(
                            stream, sc.h_meta(), ctx, d_cand_rows.As<uint32_t>(), cand_cnt,
                            nullptr, cand_ndv_est, total_groups, d_rep_rows, d_soa_buf, soa,
                            tracker, nullptr);
                        if (arc == TQEX_GAGG_OK && total_groups > 0ULL) {
                            DeviceBuf d_ge2;
                            if (d_ge2.Alloc(sizeof(uint32_t), &tracker) &&
                                !HipFail(hipMemsetAsync(d_ge2.ptr, 0, sizeof(uint32_t), stream))) {
                                A7CountGeThreshGroupsKernel<<<std::max<uint32_t>(
                                                                  1u, GridBlocksFor(total_groups)),
                                                              kBlockThreads, 0, stream>>>(
                                    soa.ptrs[order_idx].u64_a, total_groups, 2ULL,
                                    d_ge2.As<uint32_t>());
                                uint32_t ge2 = 0u;
                                if (!HipFail(hipGetLastError()) &&
                                    !HipFail(hipMemcpyAsync(sc.h_meta(), d_ge2.ptr, sizeof(uint32_t),
                                                            hipMemcpyDeviceToHost, stream)) &&
                                    SyncStream(stream)) {
                                    std::memcpy(&ge2, sc.h_meta(), sizeof(uint32_t));
                                    if (static_cast<uint64_t>(ge2) >= needed_window) {
                                        bloom_verified = true;
                                    } else if (singleton_exact_eligible &&
                                               (needed_window - static_cast<uint64_t>(ge2)) <=
                                                   1048576ULL &&
                                               ge2 <= (1u << 20u)) {
                                        // Exact multi-row + singleton path WITHOUT re-running
                                        // AggregateRowsIntoSoa: every multi-row group (count >= 2)
                                        // is already exact in [0..total_groups); build a tiny probe
                                        // table of ONLY the `ge2` keys and collect `need_singletons`
                                        // exact singleton rows (count == 1) in O(need_singletons)!
                                        d_cand_rows.Reset();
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
                                                                if (SyncStream(stream) && copy_ok) {
                                                                    d_rep_rows =
                                                                        std::move(d_new_rep);
                                                                    d_soa_buf =
                                                                        std::move(d_new_soa);
                                                                    soa = new_soa;
                                                                    total_groups = final_groups;
                                                                    bloom_verified = true;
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
                    }
                }
            }
        }
    }

    if (!bloom_verified) {
        d_rep_rows.Reset();
        d_soa_buf.Reset();
        const uint64_t hint_base = (plan->ndv_hint > 0ULL) ? plan->ndv_hint : low_ndv_hint;
        const uint64_t full_ndv_est =
            (hint_base > 0ULL) ? std::min<uint64_t>(hint_base, active_rows) : 0ULL;
        const int32_t arc =
            AggregateRowsIntoSoa(stream, sc.h_meta(), ctx, d_act_rows, active_rows,
                                 ctx.aggs.global_filter, full_ndv_est, total_groups, d_rep_rows,
                                 d_soa_buf, soa, tracker);
        if (arc != TQEX_GAGG_OK) return arc;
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
    DeviceBuf d_sorted_gids;
    A7GroupOrderLess cmp{ctx.aggs.aggs[order_idx], soa.ptrs[order_idx], plan->order_desc};
    const bool is_varchar_order =
        IsMinMaxOp(order_op) && (ctx.aggs.aggs[order_idx].val_col.dtype == TQEX_TCR_VARCHAR);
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

        DeviceBuf d_hist;
        DeviceBuf d_ctrl;
        if (d_hist.Alloc(2048u * sizeof(uint32_t), &tracker) &&
            d_ctrl.Alloc(2u * sizeof(uint32_t), &tracker)) {
            std::vector<uint32_t> h_hist(2048u, 0u);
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
                if (HipFail(hipMemsetAsync(d_hist.ptr, 0, static_cast<size_t>(nb) * sizeof(uint32_t),
                                           stream))) {
                    radix_ok = false;
                    break;
                }
                A7RadixHistPassKernel<<<ggrid, kBlockThreads, 0, stream>>>(
                    ctx.aggs.aggs[order_idx], soa.ptrs[order_idx], total_groups, plan->order_desc,
                    0u, 0ULL, prefix_mask, prefix_val, shift, bmask, nb, d_hist.As<uint32_t>());
                if (HipFail(hipGetLastError()) ||
                    HipFail(hipMemcpyAsync(h_hist.data(), d_hist.ptr,
                                           static_cast<size_t>(nb) * sizeof(uint32_t),
                                           hipMemcpyDeviceToHost, stream)) ||
                    !SyncStream(stream)) {
                    radix_ok = false;
                    break;
                }
                if (pass == 0u) {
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
                        if (HipFail(hipMemsetAsync(d_hist.ptr, 0,
                                                   static_cast<size_t>(nb) * sizeof(uint32_t),
                                                   stream))) {
                            radix_ok = false;
                            break;
                        }
                        A7RadixHistPassKernel<<<ggrid, kBlockThreads, 0, stream>>>(
                            ctx.aggs.aggs[order_idx], soa.ptrs[order_idx], total_groups,
                            plan->order_desc, 1u, thresh_k0, lo_mask, lo_val, shift, bmask, nb,
                            d_hist.As<uint32_t>());
                        if (HipFail(hipGetLastError()) ||
                            HipFail(hipMemcpyAsync(h_hist.data(), d_hist.ptr,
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
                    !HipFail(hipMemsetAsync(d_ctrl.ptr, 0, 2u * sizeof(uint32_t), stream))) {
                    A7CollectTopKCandsKernel<<<ggrid, kBlockThreads, 0, stream>>>(
                        ctx.aggs.aggs[order_idx], soa.ptrs[order_idx], total_groups,
                        plan->order_desc, collect_mode, thresh_k0, thresh_k1, tie_budget, cand_cap,
                        d_cands.As<uint32_t>(), d_ctrl.As<uint32_t>());
                    uint32_t cand_n = 0u;
                    if (!HipFail(hipGetLastError()) &&
                        !HipFail(hipMemcpyAsync(sc.h_meta(), d_ctrl.ptr, sizeof(uint32_t),
                                                hipMemcpyDeviceToHost, stream)) &&
                        SyncStream(stream)) {
                        std::memcpy(&cand_n, sc.h_meta(), sizeof(uint32_t));
                        if (cand_n >= offset + out_groups && cand_n <= cand_cap) {
                            const size_t cn = static_cast<size_t>(cand_n);
                            DeviceBuf d_dummy;
                            size_t stmp = 0u;
                            if (d_dummy.Alloc(cn, &tracker) &&
                                !HipFail(tqex_tcr_prim::MergeSortPairs(
                                    nullptr, stmp, d_cands.As<uint32_t>(), d_dummy.As<uint8_t>(),
                                    cn, cmp, nullptr))) {
                                DeviceBuf d_tmp;
                                if (d_tmp.Alloc(std::max<size_t>(kScratchAlign, stmp), &tracker)) {
                                    size_t ex = d_tmp.bytes;
                                    if (!HipFail(tqex_tcr_prim::MergeSortPairs(
                                            d_tmp.ptr, ex, d_cands.As<uint32_t>(),
                                            d_dummy.As<uint8_t>(), cn, cmp, stream)) &&
                                        SyncStream(stream)) {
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
        DeviceBuf d_dummy;
        if (!d_sorted_gids.Alloc(ng * sizeof(uint32_t), &tracker) || !d_dummy.Alloc(ng, &tracker)) {
            return TQEX_GAGG_ERR_DEVICE_ALLOC;
        }
        FillArangeU32Kernel<<<std::max<uint32_t>(1u, GridBlocksFor(ng)), kBlockThreads, 0,
                              stream>>>(d_sorted_gids.As<uint32_t>(), ng);
        size_t stmp = 0u;
        if (HipFail(tqex_tcr_prim::MergeSortPairs(nullptr, stmp, d_sorted_gids.As<uint32_t>(),
                                                  d_dummy.As<uint8_t>(), ng, cmp, nullptr))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        DeviceBuf d_tmp;
        if (!d_tmp.Alloc(std::max<size_t>(kScratchAlign, stmp), &tracker)) {
            return TQEX_GAGG_ERR_DEVICE_ALLOC;
        }
        size_t ex = d_tmp.bytes;
        if (HipFail(tqex_tcr_prim::MergeSortPairs(d_tmp.ptr, ex, d_sorted_gids.As<uint32_t>(),
                                                  d_dummy.As<uint8_t>(), ng, cmp, stream)) ||
            !SyncStream(stream)) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
    }

    DeviceBuf d_sel_reps;
    if (!d_sel_reps.Alloc(static_cast<size_t>(out_groups) * sizeof(uint32_t), &tracker)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }
    const uint32_t *d_sel_gids = d_sorted_gids.As<uint32_t>() + offset;
    GatherU32Kernel<<<std::max<uint32_t>(1u, GridBlocksFor(out_groups)), kBlockThreads, 0,
                      stream>>>(d_rep_rows.As<uint32_t>(), d_sel_gids, out_groups,
                                d_sel_reps.As<uint32_t>());
    if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;

    const int32_t mrc = MaterializeFinalOutputs(stream, sc.h_meta(), ctx, out_groups,
                                                d_sel_reps.As<uint32_t>(), soa, d_sel_gids,
                                                /*use_welford_soa=*/false, result, tracker);
    if (mrc != TQEX_GAGG_OK) return mrc;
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
    if (!fence.Wait(stream)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;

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

    // Path 1: Early-stop group discovery in streaming tiles (stops as soon as `target` groups exist!).
    const uint64_t disc_cap = NextPow2(std::max<uint64_t>(64ULL, static_cast<uint64_t>(target) * 4ULL));
    DeviceBuf d_disc_entries;
    DeviceBuf d_found_cnt;
    if (!d_disc_entries.Alloc(static_cast<size_t>(disc_cap) * sizeof(uint64_t), &tracker) ||
        !d_found_cnt.Alloc(sizeof(uint32_t), &tracker)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }
    if (HipFail(hipMemsetAsync(d_disc_entries.ptr, 0xFF,
                               static_cast<size_t>(disc_cap) * sizeof(uint64_t), stream)) ||
        HipFail(hipMemsetAsync(d_found_cnt.ptr, 0, sizeof(uint32_t), stream))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }

    constexpr uint64_t kDiscTile = 4096ULL;
    uint32_t h_found = 0u;
    for (uint64_t start = 0ULL; start < active_rows; start += kDiscTile) {
        const uint64_t m = std::min<uint64_t>(kDiscTile, active_rows - start);
        A8EarlyStopDiscoverKernel<<<std::max<uint32_t>(1u, GridBlocksFor(m)), kBlockThreads, 0,
                                    stream>>>(ctx.keys, ctx.aggs.global_filter, d_act_rows, start,
                                              m, target, d_disc_entries.As<uint64_t>(),
                                              disc_cap - 1ULL, d_found_cnt.As<uint32_t>());
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(sc.h_meta(), d_found_cnt.ptr, sizeof(uint32_t),
                                   hipMemcpyDeviceToHost, stream)) ||
            !SyncStream(stream)) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        std::memcpy(&h_found, sc.h_meta(), sizeof(uint32_t));
        if (h_found >= target) break;
    }

    if (h_found == 0u) {
        return FinalizeEmptyResult(stream, ctx, TQEX_GAGG_VARIANT_A8_UNORDERED_LIMIT, result);
    }

    // Compact discovered representative rows and apply [offset, offset + limit_k).
    DeviceBuf d_all_reps;
    if (!d_all_reps.Alloc(static_cast<size_t>(disc_cap) * sizeof(uint32_t), &tracker)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }
    if (HipFail(hipMemsetAsync(d_found_cnt.ptr, 0, sizeof(uint32_t), stream))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
    LocalCompactSlotsKernel<<<std::max<uint32_t>(1u, GridBlocksFor(disc_cap)), kBlockThreads, 0,
                              stream>>>(d_disc_entries.As<uint64_t>(), disc_cap, nullptr,
                                        d_all_reps.As<uint32_t>(), d_found_cnt.As<uint32_t>());
    uint32_t actual_found = 0u;
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(sc.h_meta(), d_found_cnt.ptr, sizeof(uint32_t),
                               hipMemcpyDeviceToHost, stream)) ||
        !SyncStream(stream)) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
    std::memcpy(&actual_found, sc.h_meta(), sizeof(uint32_t));
    d_disc_entries.Reset();

    const uint64_t kept_total = std::min<uint64_t>(actual_found, target_u64);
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
