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
                                            const uint32_t *d_row_gids, uint64_t num_rows,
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
        if (d_row_gids[i] == kInvalidGroupId) continue;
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
                                        const uint32_t *d_row_gids, uint64_t num_rows,
                                        uint64_t min_ord, uint64_t words_per_group,
                                        uint32_t *d_bitset) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < num_rows;
         i += stride) {
        const uint32_t gid = d_row_gids[i];
        if (gid == kInvalidGroupId) continue;
        const uint32_t r = d_row_ids_or_null ? d_row_ids_or_null[i] : static_cast<uint32_t>(i);
        if (!RowPassesFilter(global_filter, ad.has_filter ? ad.filter_bits : nullptr, r)) continue;
        if (!ColRowValid(ad.val_col, r)) continue;
        const uint64_t bit = EncodeTotalOrderKey64(ad.val_col, r) - min_ord;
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

__global__ void DistinctCompactValidKernel(GaggAggDesc ad, const uint64_t *global_filter,
                                           const uint32_t *d_row_ids_or_null,
                                           const uint32_t *d_row_gids, uint64_t num_rows,
                                           uint32_t *d_out_rows, uint32_t *d_out_gids,
                                           uint32_t *d_out_cnt) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < num_rows;
         i += stride) {
        const uint32_t gid = d_row_gids[i];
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
// Variant A7: L2 64-Byte Blocked Bloom Heavy-Hitter + Exact Verification Kernels
// ---------------------------------------------------------------------------

constexpr uint32_t kBloomBlocks = 4096u; // 4096 * 64B = 256 KiB (L2 resident)
constexpr uint32_t kBloomWordsPerBlock = 8u; // 8 * uint64_t = 512 bits = 64B cache line

__device__ inline void BloomAddrAndMask(uint64_t h64, uint32_t &word_idx_out, uint64_t &mask4_out) {
    const uint32_t blk = static_cast<uint32_t>(h64) & (kBloomBlocks - 1u);
    const uint32_t w = static_cast<uint32_t>(h64 >> 16u) & (kBloomWordsPerBlock - 1u);
    const uint64_t h2 = SplitMix64(h64 ^ 0xA24BAED4963EE407ULL);
    const uint64_t b0 = 1ULL << (static_cast<uint32_t>(h64 >> 24u) & 63u);
    const uint64_t b1 = 1ULL << (static_cast<uint32_t>(h64 >> 32u) & 63u);
    const uint64_t b2 = 1ULL << (static_cast<uint32_t>(h2) & 63u);
    const uint64_t b3 = 1ULL << (static_cast<uint32_t>(h2 >> 16u) & 63u);
    word_idx_out = blk * kBloomWordsPerBlock + w;
    mask4_out = b0 | b1 | b2 | b3;
}

// Single-word atomicOr guarantees ZERO false negatives for every key appearing >= 2 times!
__global__ void A7BloomBuild2LevelKernel(GaggKeySet keys, const uint64_t *global_filter,
                                         uint64_t row_count, uint64_t *d_bloom1,
                                         uint64_t *d_bloom2) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; r < row_count;
         r += stride) {
        if (global_filter != nullptr && !RowIsValid(global_filter, r)) continue;
        const uint64_t h64 = HashKeyTuple(keys, r);
        uint32_t widx = 0u;
        uint64_t m4 = 0ULL;
        BloomAddrAndMask(h64, widx, m4);
        const uint64_t old = static_cast<uint64_t>(
            atomicOr(reinterpret_cast<unsigned long long *>(&d_bloom1[widx]),
                     static_cast<unsigned long long>(m4)));
        if ((old & m4) == m4) {
            atomicOr(reinterpret_cast<unsigned long long *>(&d_bloom2[widx]),
                     static_cast<unsigned long long>(m4));
        }
    }
}

__global__ void A7BloomFilterCandidatesKernel(GaggKeySet keys, const uint64_t *global_filter,
                                              uint64_t row_count, const uint64_t *d_bloom2,
                                              uint32_t *d_cand_rows, uint32_t *d_cand_cnt) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; r < row_count;
         r += stride) {
        if (global_filter != nullptr && !RowIsValid(global_filter, r)) continue;
        const uint64_t h64 = HashKeyTuple(keys, r);
        uint32_t widx = 0u;
        uint64_t m4 = 0ULL;
        BloomAddrAndMask(h64, widx, m4);
        if ((d_bloom2[widx] & m4) == m4) {
            const uint32_t pos = atomicAdd(d_cand_cnt, 1u);
            d_cand_rows[pos] = static_cast<uint32_t>(r);
        }
    }
}

__global__ void A7CountGe2GroupsKernel(const uint64_t *d_counts, uint64_t num_groups,
                                       uint32_t *d_ge2_cnt) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t g = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; g < num_groups;
         g += stride) {
        if (d_counts[g] >= 2ULL) atomicAdd(d_ge2_cnt, 1u);
    }
}

// Local hash-aggregation kernels shared by A7 candidate/full path and A8.
__global__ void LocalInsertRowsKernel(GaggKeySet keys, const uint64_t *global_filter,
                                      const uint32_t *d_row_ids_or_null, uint64_t num_rows,
                                      uint64_t *d_entries, uint64_t cap_mask, uint64_t max_probe,
                                      uint32_t *d_row_slots, uint32_t *d_need_grow) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < num_rows;
         i += stride) {
        if (*reinterpret_cast<const volatile uint32_t *>(d_need_grow) != 0u) return;
        const uint32_t r = d_row_ids_or_null ? d_row_ids_or_null[i] : static_cast<uint32_t>(i);
        if (global_filter != nullptr && !RowIsValid(global_filter, r)) {
            d_row_slots[i] = kEmptyRowId;
            continue;
        }
        const uint64_t h64 = HashKeyTuple(keys, r);
        const uint32_t tag = static_cast<uint32_t>(h64 >> 32u);
        const uint64_t desired = (static_cast<uint64_t>(tag) << 32u) | static_cast<uint64_t>(r);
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
            const uint32_t crow = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
            if (ctag == tag && KeyTuplesEqual(keys, crow, r)) {
                matched = static_cast<uint32_t>(sl);
                break;
            }
        }
        if (matched == kEmptyRowId) {
            atomicOr(d_need_grow, 1u);
            return;
        }
        d_row_slots[i] = matched;
    }
}

__global__ void LocalCountOccupiedKernel(const uint64_t *d_entries, uint64_t cap,
                                         uint32_t *d_cnt) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t sl = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; sl < cap;
         sl += stride) {
        if (d_entries[sl] != kEmptyEntryU64) atomicAdd(d_cnt, 1u);
    }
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

__global__ void LocalAggregateRowsKernel(GaggAggSet aggs, const uint32_t *d_row_ids_or_null,
                                         const uint32_t *d_row_slots, const uint32_t *d_slot_gid,
                                         uint64_t num_rows, AggSoaSet soa) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < num_rows;
         i += stride) {
        const uint32_t sl = d_row_slots[i];
        if (sl == kEmptyRowId) continue;
        const uint32_t r = d_row_ids_or_null ? d_row_ids_or_null[i] : static_cast<uint32_t>(i);
        AtomicAccumulateRowToSoa(aggs, soa, d_slot_gid[sl], r);
    }
}

__global__ void LocalVariancePass2Kernel(GaggAggSet aggs, const uint32_t *d_row_ids_or_null,
                                         const uint32_t *d_row_gids, uint64_t num_rows,
                                         AggSoaSet soa) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < num_rows;
         i += stride) {
        const uint32_t gid = d_row_gids[i];
        if (gid == kInvalidGroupId) continue;
        const uint32_t r = d_row_ids_or_null ? d_row_ids_or_null[i] : static_cast<uint32_t>(i);
        for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
            const GaggAggDesc &ad = aggs.aggs[a];
            if (!IsVarOrStdOp(ad.agg_op)) continue;
            if (ad.has_filter != 0u && !RowIsValid(ad.filter_bits, r)) continue;
            if (!ColRowValid(ad.val_col, r)) continue;
            const AggSoaPtrs &p = soa.ptrs[a];
            const uint64_t cnt = p.u64_b[gid];
            if (cnt < 2ULL) continue;
            const double mean = p.f64_a[gid] / static_cast<double>(cnt);
            const double d = LoadNumericAsDouble(ad.val_col, r) - mean;
            AtomicAddF64(&p.f64_b[gid], d * d);
            AtomicAddF64(&p.f64_c[gid], d);
        }
    }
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
                                          uint64_t start_row, uint64_t tile_len, uint32_t target,
                                          uint64_t *d_entries, uint64_t cap_mask,
                                          uint32_t *d_found_cnt) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < tile_len;
         i += stride) {
        if (AtomicLoadU32(d_found_cnt) >= target) return;
        const uint64_t r = start_row + i;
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

__global__ void A8ProbeAndAggregateKernel(GaggKeySet keys, GaggAggSet aggs, uint64_t row_count,
                                          const uint64_t *d_ro_entries, const uint32_t *d_ro_gid,
                                          uint64_t cap_mask, AggSoaSet soa,
                                          uint32_t *d_row_gids_or_null) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; r < row_count;
         r += stride) {
        if (aggs.global_filter != nullptr && !RowIsValid(aggs.global_filter, r)) {
            if (d_row_gids_or_null) d_row_gids_or_null[r] = kInvalidGroupId;
            continue;
        }
        const uint64_t h64 = HashKeyTuple(keys, r);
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
        if (d_row_gids_or_null) d_row_gids_or_null[r] = matched_gid;
        if (matched_gid != kInvalidGroupId) {
            AtomicAccumulateRowToSoa(aggs, soa, matched_gid, static_cast<uint32_t>(r));
        }
    }
}

// Helper: Runs exact hash aggregation on a row subset (or full table) for A7.
int32_t AggregateRowsIntoSoa(hipStream_t stream, uint8_t *h_meta, const GaggResolvedContext &ctx,
                             const uint32_t *d_row_ids_or_null, uint64_t num_rows,
                             const uint64_t *global_filter_or_null, uint64_t &out_groups,
                             DeviceBuf &d_rep_rows_out, DeviceBuf &d_soa_buf_out,
                             AggSoaSet &soa_out, ScratchBudgetTracker &tracker) {
    out_groups = 0ULL;
    if (num_rows == 0ULL) return TQEX_GAGG_OK;

    DeviceBuf d_row_slots;
    DeviceBuf d_flags;
    if (!d_row_slots.Alloc(static_cast<size_t>(num_rows) * sizeof(uint32_t), &tracker) ||
        !d_flags.Alloc(sizeof(uint32_t) * 2u, &tracker)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }

    uint64_t ht_cap = NextPow2(std::max<uint64_t>(64ULL, std::min<uint64_t>(num_rows, 65536ULL) * 2ULL));
    DeviceBuf d_entries;
    uint32_t ng = 0u;
    for (;;) {
        if (!d_entries.Alloc(static_cast<size_t>(ht_cap) * sizeof(uint64_t), &tracker)) {
            return TQEX_GAGG_ERR_DEVICE_ALLOC;
        }
        if (HipFail(hipMemsetAsync(d_entries.ptr, 0xFF, static_cast<size_t>(ht_cap) * sizeof(uint64_t),
                                   stream)) ||
            HipFail(hipMemsetAsync(d_flags.ptr, 0, sizeof(uint32_t) * 2u, stream))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        auto *flags = d_flags.As<uint32_t>();
        const uint64_t max_probe = std::min<uint64_t>(ht_cap, 256ULL);
        LocalInsertRowsKernel<<<std::max<uint32_t>(1u, GridBlocksFor(num_rows)), kBlockThreads, 0,
                                stream>>>(ctx.keys, global_filter_or_null, d_row_ids_or_null,
                                          num_rows, d_entries.As<uint64_t>(), ht_cap - 1ULL,
                                          max_probe, d_row_slots.As<uint32_t>(), &flags[0]);
        LocalCountOccupiedKernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)), kBlockThreads, 0,
                                   stream>>>(d_entries.As<uint64_t>(), ht_cap, &flags[1]);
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
            ht_cap <<= 1u;
            continue;
        }
        ng = h_f[1];
        break;
    }

    out_groups = ng;
    if (ng == 0u) return TQEX_GAGG_OK;

    DeviceBuf d_slot_gid;
    if (!d_slot_gid.Alloc(static_cast<size_t>(ht_cap) * sizeof(uint32_t), &tracker) ||
        !d_rep_rows_out.Alloc(static_cast<size_t>(ng) * sizeof(uint32_t), &tracker)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }
    auto *flags = d_flags.As<uint32_t>();
    if (HipFail(hipMemsetAsync(flags, 0, sizeof(uint32_t) * 2u, stream))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
    LocalCompactSlotsKernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)), kBlockThreads, 0,
                              stream>>>(d_entries.As<uint64_t>(), ht_cap, d_slot_gid.As<uint32_t>(),
                                        d_rep_rows_out.As<uint32_t>(), &flags[1]);
    if (HipFail(hipGetLastError()) || !SyncStream(stream)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    d_entries.Reset();

    const size_t soa_bytes = EstimateAggSoaBytes(ctx.aggs, ng, /*alloc_welford=*/false);
    if (!d_soa_buf_out.Alloc(soa_bytes, &tracker)) return TQEX_GAGG_ERR_DEVICE_ALLOC;
    BumpAlloc ba(d_soa_buf_out.As<uint8_t>(), d_soa_buf_out.bytes);
    if (!AllocAndInitAggSoa(ctx.aggs, ng, ba, stream, soa_out, /*alloc_welford=*/false)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }

    const uint32_t rgrid = std::max<uint32_t>(1u, GridBlocksFor(num_rows));
    LocalAggregateRowsKernel<<<rgrid, kBlockThreads, 0, stream>>>(
        ctx.aggs, d_row_ids_or_null, d_row_slots.As<uint32_t>(), d_slot_gid.As<uint32_t>(),
        num_rows, soa_out);
    if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;

    if (ctx.has_any_var || ctx.has_any_distinct) {
        LocalMapSlotsToGidsKernel<<<rgrid, kBlockThreads, 0, stream>>>(
            d_row_slots.As<uint32_t>(), d_slot_gid.As<uint32_t>(), num_rows,
            d_row_slots.As<uint32_t>());
        if (HipFail(hipGetLastError()) || !SyncStream(stream)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        d_slot_gid.Reset();
        if (ctx.has_any_var) {
            LocalVariancePass2Kernel<<<rgrid, kBlockThreads, 0, stream>>>(
                ctx.aggs, d_row_ids_or_null, d_row_slots.As<uint32_t>(), num_rows, soa_out);
            if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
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
    }
    return SyncStream(stream) ? TQEX_GAGG_OK : TQEX_GAGG_ERR_KERNEL_LAUNCH;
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

    // Tier 1: Dense Bitset (BITSET)
    if (is_int_or_bool &&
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

        const uint64_t domain = h_dom.max_ord - h_dom.min_ord + 1ULL;
        const uint64_t max_dom = (hint == TQEX_GAGG_DISTINCT_BITSET) ? 262144ULL : 16384ULL;
        const uint64_t max_bytes =
            (hint == TQEX_GAGG_DISTINCT_BITSET) ? (64ULL << 20) : (8ULL << 20);
        if (domain <= max_dom) {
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

    const bool is_varchar_or_i128 = IsRowIdMinMaxDType(agg.val_col.dtype);
    const bool use_sort =
        (hint == TQEX_GAGG_DISTINCT_SORT_DEDUP) ||
        (hint == TQEX_GAGG_DISTINCT_AUTO && !is_varchar_or_i128 &&
         static_cast<uint64_t>(vcnt) > 2000000ULL) ||
        (hint == TQEX_GAGG_DISTINCT_AUTO && is_varchar_or_i128 &&
         static_cast<uint64_t>(vcnt) > 64000000ULL);

    // Tier 2: Per-Group Lock-Free Composite Hash (GROUP_HASH)
    if (!use_sort) {
        // For high-row VARCHAR/I128 streams, start with a compact L2-friendly hash table and grow
        // only when needed, falling back cleanly to Tier 3 if scratch VRAM headroom is tight.
        uint64_t init_target = static_cast<uint64_t>(vcnt) * 2ULL;
        if (is_varchar_or_i128 && static_cast<uint64_t>(vcnt) > 2000000ULL) {
            init_target = std::max<uint64_t>(262144ULL, static_cast<uint64_t>(vcnt) / 2ULL);
        }
        uint64_t ht_cap = NextPow2(std::max<uint64_t>(64ULL, init_target));
        DeviceBuf d_entries;
        DeviceBuf d_grow;
        if (!d_grow.Alloc(sizeof(uint32_t), &tracker)) return TQEX_GAGG_ERR_DEVICE_ALLOC;
        bool fell_back_to_sort = false;
        for (;;) {
            const size_t need_bytes = static_cast<size_t>(ht_cap) * sizeof(uint64_t);
            if (!tracker.CanReserve(need_bytes) || !d_entries.Alloc(need_bytes, &tracker)) {
                if (hint == TQEX_GAGG_DISTINCT_AUTO) {
                    fell_back_to_sort = true;
                    break;
                }
                return TQEX_GAGG_ERR_DEVICE_ALLOC;
            }
            if (HipFail(hipMemsetAsync(d_entries.ptr, 0xFF, need_bytes, stream)) ||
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
            if (ht_cap > (1ULL << 27)) {
                fell_back_to_sort = true;
                break;
            }
        }
        if (fell_back_to_sort) {
            if (HipFail(hipMemsetAsync(d_distinct_counts_out, 0,
                                       static_cast<size_t>(num_groups) * sizeof(uint64_t),
                                       stream))) {
                return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            }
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

    if (ctx.row_count == 0ULL) {
        return FinalizeEmptyResult(stream, ctx, TQEX_GAGG_VARIANT_A6_SORT_RADIX257, result);
    }

    // Compact passing rows.
    DeviceBuf d_rows;
    DeviceBuf d_cnt;
    if (!d_rows.Alloc(static_cast<size_t>(ctx.row_count) * sizeof(uint32_t), &tracker) ||
        !d_cnt.Alloc(sizeof(uint32_t), &tracker)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }
    if (HipFail(hipMemsetAsync(d_cnt.ptr, 0, sizeof(uint32_t), stream))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
    CompactPassingRowsKernel<<<std::max<uint32_t>(1u, GridBlocksFor(ctx.row_count)), kBlockThreads,
                               0, stream>>>(ctx.aggs.global_filter, ctx.row_count,
                                            d_rows.As<uint32_t>(), d_cnt.As<uint32_t>());
    uint32_t m_u32 = 0u;
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(sc.h_meta(), d_cnt.ptr, sizeof(uint32_t), hipMemcpyDeviceToHost,
                               stream)) ||
        !SyncStream(stream)) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
    std::memcpy(&m_u32, sc.h_meta(), sizeof(uint32_t));
    const size_t m = static_cast<size_t>(m_u32);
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

    if (ctx.row_count == 0ULL || (plan->has_limit != 0u && plan->limit_k == 0ULL)) {
        return FinalizeEmptyResult(stream, ctx, TQEX_GAGG_VARIANT_A7_BLOOM_TOPK, result);
    }

    uint64_t total_groups = 0ULL;
    DeviceBuf d_rep_rows;
    DeviceBuf d_soa_buf;
    AggSoaSet soa{};
    bool bloom_verified = false;

    // Stage 1: L2 Blocked Bloom 2-level heavy-hitter candidate identification + exact verification
    // (provably exact when ORDER BY COUNT(*)/COUNT DESC LIMIT K OFFSET M yields >= K+M groups with
    // exact count >= 2, pruning all singleton keys before hash aggregation!).
    const int32_t order_op = ctx.aggs.aggs[order_idx].agg_op;
    const bool bloom_eligible =
        (plan->has_limit != 0u) && (plan->order_desc != 0u) &&
        (order_op == TQEX_GAGG_OP_COUNT_STAR || order_op == TQEX_GAGG_OP_COUNT) &&
        (ctx.row_count >= 256ULL);
    if (bloom_eligible) {
        const size_t bloom_words = static_cast<size_t>(kBloomBlocks) * kBloomWordsPerBlock;
        DeviceBuf d_b1;
        DeviceBuf d_b2;
        DeviceBuf d_cand_rows;
        DeviceBuf d_cand_cnt;
        if (d_b1.Alloc(bloom_words * sizeof(uint64_t), &tracker) &&
            d_b2.Alloc(bloom_words * sizeof(uint64_t), &tracker) &&
            d_cand_rows.Alloc(static_cast<size_t>(ctx.row_count) * sizeof(uint32_t), &tracker) &&
            d_cand_cnt.Alloc(sizeof(uint32_t), &tracker)) {
            if (!HipFail(hipMemsetAsync(d_b1.ptr, 0, bloom_words * sizeof(uint64_t), stream)) &&
                !HipFail(hipMemsetAsync(d_b2.ptr, 0, bloom_words * sizeof(uint64_t), stream)) &&
                !HipFail(hipMemsetAsync(d_cand_cnt.ptr, 0, sizeof(uint32_t), stream))) {
                const uint32_t rgrid = std::max<uint32_t>(1u, GridBlocksFor(ctx.row_count));
                A7BloomBuild2LevelKernel<<<rgrid, kBlockThreads, 0, stream>>>(
                    ctx.keys, ctx.aggs.global_filter, ctx.row_count, d_b1.As<uint64_t>(),
                    d_b2.As<uint64_t>());
                A7BloomFilterCandidatesKernel<<<rgrid, kBlockThreads, 0, stream>>>(
                    ctx.keys, ctx.aggs.global_filter, ctx.row_count, d_b2.As<uint64_t>(),
                    d_cand_rows.As<uint32_t>(), d_cand_cnt.As<uint32_t>());
                uint32_t cand_cnt = 0u;
                if (!HipFail(hipGetLastError()) &&
                    !HipFail(hipMemcpyAsync(sc.h_meta(), d_cand_cnt.ptr, sizeof(uint32_t),
                                            hipMemcpyDeviceToHost, stream)) &&
                    SyncStream(stream)) {
                    std::memcpy(&cand_cnt, sc.h_meta(), sizeof(uint32_t));
                    if (cand_cnt > 0u && static_cast<uint64_t>(cand_cnt) < ctx.row_count) {
                        d_b1.Reset();
                        d_b2.Reset();
                        const int32_t arc = AggregateRowsIntoSoa(
                            stream, sc.h_meta(), ctx, d_cand_rows.As<uint32_t>(), cand_cnt,
                            nullptr, total_groups, d_rep_rows, d_soa_buf, soa, tracker);
                        if (arc == TQEX_GAGG_OK && total_groups > 0ULL) {
                            DeviceBuf d_ge2;
                            if (d_ge2.Alloc(sizeof(uint32_t), &tracker) &&
                                !HipFail(hipMemsetAsync(d_ge2.ptr, 0, sizeof(uint32_t), stream))) {
                                A7CountGe2GroupsKernel<<<std::max<uint32_t>(1u, GridBlocksFor(total_groups)),
                                                         kBlockThreads, 0, stream>>>(
                                    soa.ptrs[order_idx].u64_a, total_groups, d_ge2.As<uint32_t>());
                                uint32_t ge2 = 0u;
                                if (!HipFail(hipGetLastError()) &&
                                    !HipFail(hipMemcpyAsync(sc.h_meta(), d_ge2.ptr, sizeof(uint32_t),
                                                            hipMemcpyDeviceToHost, stream)) &&
                                    SyncStream(stream)) {
                                    std::memcpy(&ge2, sc.h_meta(), sizeof(uint32_t));
                                    if (static_cast<uint64_t>(ge2) >=
                                        (plan->limit_k + plan->offset_m)) {
                                        bloom_verified = true;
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
        const int32_t arc =
            AggregateRowsIntoSoa(stream, sc.h_meta(), ctx, nullptr, ctx.row_count,
                                 ctx.aggs.global_filter, total_groups, d_rep_rows, d_soa_buf, soa,
                                 tracker);
        if (arc != TQEX_GAGG_OK) return arc;
    }

    if (total_groups == 0ULL) {
        return FinalizeEmptyResult(stream, ctx, TQEX_GAGG_VARIANT_A7_BLOOM_TOPK, result);
    }

    // Stage 2: Exact Top-K ordering by order_idx (DESC/ASC, NULLS LAST, NaN > +Inf) + LIMIT/OFFSET.
    const size_t ng = static_cast<size_t>(total_groups);
    DeviceBuf d_sorted_gids;
    DeviceBuf d_dummy;
    if (!d_sorted_gids.Alloc(ng * sizeof(uint32_t), &tracker) || !d_dummy.Alloc(ng, &tracker)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }
    FillArangeU32Kernel<<<std::max<uint32_t>(1u, GridBlocksFor(ng)), kBlockThreads, 0, stream>>>(
        d_sorted_gids.As<uint32_t>(), ng);
    A7GroupOrderLess cmp{ctx.aggs.aggs[order_idx], soa.ptrs[order_idx], plan->order_desc};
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
                                              d_dummy.As<uint8_t>(), ng, cmp, stream))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }

    const uint64_t offset = (plan->has_limit != 0u) ? plan->offset_m : 0ULL;
    const uint64_t limit = (plan->has_limit != 0u) ? plan->limit_k : total_groups;
    if (offset >= total_groups || limit == 0ULL) {
        return FinalizeEmptyResult(stream, ctx, TQEX_GAGG_VARIANT_A7_BLOOM_TOPK, result);
    }
    const uint64_t out_groups = std::min<uint64_t>(limit, total_groups - offset);
    if (out_groups > result->capacity_groups) return TQEX_GAGG_ERR_BUFFER_TOO_SMALL;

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

    if (ctx.row_count == 0ULL || (plan->has_limit != 0u && plan->limit_k == 0ULL)) {
        return FinalizeEmptyResult(stream, ctx, TQEX_GAGG_VARIANT_A8_UNORDERED_LIMIT, result);
    }

    const uint64_t target_u64 =
        (plan->has_limit != 0u) ? (plan->limit_k + plan->offset_m) : result->capacity_groups;
    if (target_u64 == 0ULL) {
        return FinalizeEmptyResult(stream, ctx, TQEX_GAGG_VARIANT_A8_UNORDERED_LIMIT, result);
    }
    const uint32_t target = static_cast<uint32_t>(std::min<uint64_t>(target_u64, ctx.row_count));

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
    for (uint64_t start = 0ULL; start < ctx.row_count; start += kDiscTile) {
        const uint64_t m = std::min<uint64_t>(kDiscTile, ctx.row_count - start);
        A8EarlyStopDiscoverKernel<<<std::max<uint32_t>(1u, GridBlocksFor(m)), kBlockThreads, 0,
                                    stream>>>(ctx.keys, ctx.aggs.global_filter, start, m, target,
                                              d_disc_entries.As<uint64_t>(), disc_cap - 1ULL,
                                              d_found_cnt.As<uint32_t>());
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
        if (!d_row_gids.Alloc(static_cast<size_t>(ctx.row_count) * sizeof(uint32_t), &tracker)) {
            return TQEX_GAGG_ERR_DEVICE_ALLOC;
        }
    }

    const uint32_t rgrid = std::max<uint32_t>(1u, GridBlocksFor(ctx.row_count));
    A8ProbeAndAggregateKernel<<<rgrid, kBlockThreads, 0, stream>>>(
        ctx.keys, ctx.aggs, ctx.row_count, d_ro_entries.As<uint64_t>(), d_ro_gid.As<uint32_t>(),
        ro_cap - 1ULL, soa, d_row_gids.ptr ? d_row_gids.As<uint32_t>() : nullptr);
    if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;

    if (ctx.has_any_var) {
        LocalVariancePass2Kernel<<<rgrid, kBlockThreads, 0, stream>>>(
            ctx.aggs, nullptr, d_row_gids.As<uint32_t>(), ctx.row_count, soa);
        if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
    if (ctx.has_any_distinct) {
        for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
            if (ctx.aggs.aggs[a].agg_op != TQEX_GAGG_OP_COUNT_DISTINCT) continue;
            const int32_t drc = ComputeCountDistinctForGroups(
                stream, sc.h_meta(), ctx.aggs.aggs[a], ctx.aggs.global_filter, nullptr,
                d_row_gids.As<uint32_t>(), ctx.row_count, out_groups, soa.ptrs[a].u64_a, tracker);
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
