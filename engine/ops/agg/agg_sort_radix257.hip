// SPDX-License-Identifier: Apache-2.0
// Variant A6: Sort + Base-257 / Canonical Total Order + Segment Reduction.

#include "ops/agg/grouped_agg_internal.hpp"

namespace tenzza::agg {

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

namespace {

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
        if (col.dtype == TENZZA_DTYPE_VARCHAR) {
            uint32_t len = 0u;
            d_keys_out[i] = EncodeVarcharBase257Key(col, r, &len);
            if (len > 7u && d_has_long_str != nullptr) atomicOr(d_has_long_str, 1u);
        } else if (col.dtype == TENZZA_DTYPE_I128) {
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
        if (ad.agg_op == TENZZA_AGG_OP_MIN) {
            st.u0 = IsRowIdMinMaxCol(ad.val_col) ? static_cast<uint64_t>(kEmptyRowId)
                                                 : 0xFFFFFFFFFFFFFFFFULL;
        } else if (ad.agg_op == TENZZA_AGG_OP_MAX) {
            st.u0 = IsRowIdMinMaxCol(ad.val_col) ? static_cast<uint64_t>(kEmptyRowId) : 0ULL;
        }
        const bool pass = (ad.has_filter == 0u) || RowIsValid(ad.filter_bits, r);
        if (pass) {
            if (ad.agg_op == TENZZA_AGG_OP_COUNT_STAR) {
                st.u0 = 1ULL;
            } else if (ColRowValid(ad.val_col, r)) {
                switch (ad.agg_op) {
                case TENZZA_AGG_OP_COUNT:
                    st.u0 = 1ULL;
                    break;
                case TENZZA_AGG_OP_SUM_I128: {
                    const auto sv = LoadNumericAsI128(ad.val_col, r);
                    st.u0 = sv.lo;
                    st.u1 = static_cast<uint64_t>(sv.hi);
                    st.u2 = (sv.hi < 0) ? ~0ULL : 0ULL;
                    st.u3 = 1ULL;
                    break;
                }
                case TENZZA_AGG_OP_SUM_F64:
                    st.d0 = LoadNumericAsDouble(ad.val_col, r);
                    st.u3 = 1ULL;
                    break;
                case TENZZA_AGG_OP_AVG:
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
                case TENZZA_AGG_OP_MIN:
                case TENZZA_AGG_OP_MAX:
                    if (IsRowIdMinMaxCol(ad.val_col)) {
                        st.u0 = static_cast<uint64_t>(r);
                    } else {
                        st.u0 = EncodeTotalOrderKey64(ad.val_col, r);
                        st.u3 = EncodeMinMaxRowTag(ad.val_col, r);
                    }
                    break;
                case TENZZA_AGG_OP_VAR_SAMP:
                case TENZZA_AGG_OP_VAR_POP:
                case TENZZA_AGG_OP_STDDEV_SAMP:
                case TENZZA_AGG_OP_STDDEV_POP:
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


} // namespace

// ---------------------------------------------------------------------------
// Variant A6: Sort + Base-257 / Canonical Total Order + Segment Reduction
// ---------------------------------------------------------------------------

int32_t RunA6SortRadix257(const GaggResolvedContext &ctx, const TenzzaAggPlanDesc *plan,
                          TenzzaAggResultDesc *result, int32_t device_id,
                          ScratchBudgetTracker &tracker) {
    (void)plan;
    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST, 4096u,
                                                   device_id);
    if (!sc || !sc.Ensure(4096u, 4096u, device_id)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;

    if (ctx.active_row_count == 0ULL) {
        return FinalizeEmptyResult(stream, ctx, TENZZA_AGG_VARIANT_A6_SORT_RADIX257, result);
    }

    // Compact passing rows (reuse already-compacted ctx.d_active_rows when available!).
    DeviceBuf d_rows;
    size_t m = 0u;
    if (ctx.d_active_rows != nullptr) {
        m = static_cast<size_t>(ctx.active_row_count);
        if (!d_rows.Alloc(m * sizeof(uint32_t), &tracker)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
        if (HipFail(hipMemcpyAsync(d_rows.ptr, ctx.d_active_rows, m * sizeof(uint32_t),
                                   hipMemcpyDeviceToDevice, stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
    } else {
        DeviceBuf d_cnt;
        if (!d_rows.Alloc(static_cast<size_t>(ctx.row_count) * sizeof(uint32_t), &tracker) ||
            !d_cnt.Alloc(sizeof(uint32_t), &tracker)) {
            return TENZZA_AGG_ERR_DEVICE_ALLOC;
        }
        if (HipFail(hipMemsetAsync(d_cnt.ptr, 0, sizeof(uint32_t), stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        CompactPassingRowsKernel<<<std::max<uint32_t>(1u, GridBlocksFor(ctx.row_count)),
                                   kBlockThreads, 0, stream>>>(
            ctx.aggs.global_filter, ctx.row_count, d_rows.As<uint32_t>(), d_cnt.As<uint32_t>());
        uint32_t m_u32 = 0u;
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(sc.h_meta(), d_cnt.ptr, sizeof(uint32_t), hipMemcpyDeviceToHost,
                                   stream)) ||
            !SyncStream(stream)) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        std::memcpy(&m_u32, sc.h_meta(), sizeof(uint32_t));
        m = static_cast<size_t>(m_u32);
    }
    if (m == 0u) return FinalizeEmptyResult(stream, ctx, TENZZA_AGG_VARIANT_A6_SORT_RADIX257, result);

    // Stage 1: Primary Radix Sort (Base-257 for VARCHAR / Canonical 64-bit order for fixed keys).
    DeviceBuf d_k_in;
    DeviceBuf d_k_out;
    DeviceBuf d_rows_sorted;
    DeviceBuf d_flag;
    size_t rtmp = 0u;
    if (HipFail(tenzza::runtime::prim::RadixSortPairs(
            nullptr, rtmp, static_cast<const uint64_t *>(nullptr), static_cast<uint64_t *>(nullptr),
            static_cast<const uint32_t *>(nullptr), static_cast<uint32_t *>(nullptr), m, false,
            nullptr))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    DeviceBuf d_tmp;
    if (!d_k_in.Alloc(m * sizeof(uint64_t), &tracker) ||
        !d_k_out.Alloc(m * sizeof(uint64_t), &tracker) ||
        !d_rows_sorted.Alloc(m * sizeof(uint32_t), &tracker) ||
        !d_flag.Alloc(sizeof(uint32_t) * 2u, &tracker) ||
        !d_tmp.Alloc(std::max<size_t>(kScratchAlign, rtmp), &tracker)) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    if (HipFail(hipMemsetAsync(d_flag.ptr, 0, sizeof(uint32_t) * 2u, stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }

    const uint32_t mgrid = std::max<uint32_t>(1u, GridBlocksFor(m));
    A6EncodePrimaryKey64Kernel<<<mgrid, kBlockThreads, 0, stream>>>(
        ctx.keys.cols[0], d_rows.As<uint32_t>(), m, d_k_in.As<uint64_t>(), d_flag.As<uint32_t>());
    size_t exec_r = d_tmp.bytes;
    if (HipFail(tenzza::runtime::prim::RadixSortPairs(
            d_tmp.ptr, exec_r, d_k_in.As<uint64_t>(), d_k_out.As<uint64_t>(), d_rows.As<uint32_t>(),
            d_rows_sorted.As<uint32_t>(), m, false, stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }

    bool need_exact_merge = (ctx.keys.num_keys > 1u) || (ctx.keys.cols[0].dtype == TENZZA_DTYPE_I128);
    if (!need_exact_merge && ctx.keys.cols[0].dtype == TENZZA_DTYPE_VARCHAR) {
        A6CheckVarcharPrefixTiesKernel<<<mgrid, kBlockThreads, 0, stream>>>(
            d_k_out.As<uint64_t>(), m, d_flag.As<uint32_t>() + 1u);
        uint32_t h_f[2] = {0u, 0u};
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(sc.h_meta(), d_flag.ptr, sizeof(uint32_t) * 2u,
                                   hipMemcpyDeviceToHost, stream)) ||
            !SyncStream(stream)) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        std::memcpy(h_f, sc.h_meta(), sizeof(h_f));
        if (h_f[0] != 0u && h_f[1] != 0u) need_exact_merge = true;
    } else if (!need_exact_merge && ctx.keys.cols[0].has_nulls != 0u) {
        // Stable radix pass on 1-bit NULL flag so NULLs group cleanly at index 0.
        DeviceBuf d_nf_in;
        DeviceBuf d_nf_out;
        size_t ntmp = 0u;
        if (HipFail(tenzza::runtime::prim::RadixSortPairs(
                nullptr, ntmp, static_cast<const uint8_t *>(nullptr),
                static_cast<uint8_t *>(nullptr), static_cast<const uint32_t *>(nullptr),
                static_cast<uint32_t *>(nullptr), m, false, nullptr))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        DeviceBuf d_ntmp;
        if (!d_nf_in.Alloc(m, &tracker) || !d_nf_out.Alloc(m, &tracker) ||
            !d_ntmp.Alloc(std::max<size_t>(kScratchAlign, ntmp), &tracker)) {
            return TENZZA_AGG_ERR_DEVICE_ALLOC;
        }
        A6EncodeNullFlagKernel<<<mgrid, kBlockThreads, 0, stream>>>(
            ctx.keys.cols[0], d_rows_sorted.As<uint32_t>(), m, d_nf_in.As<uint8_t>());
        size_t ex = d_ntmp.bytes;
        if (HipFail(tenzza::runtime::prim::RadixSortPairs(
                d_ntmp.ptr, ex, d_nf_in.As<uint8_t>(), d_nf_out.As<uint8_t>(),
                d_rows_sorted.As<uint32_t>(), d_rows.As<uint32_t>(), m, false, stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        if (!SyncStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        std::swap(d_rows_sorted, d_rows);
    }

    if (need_exact_merge) {
        DeviceBuf d_dummy;
        if (!d_dummy.Alloc(m, &tracker)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
        KeyTupleLess cmp{ctx.keys};
        size_t mtmp = 0u;
        if (HipFail(tenzza::runtime::prim::MergeSortPairs(nullptr, mtmp, d_rows_sorted.As<uint32_t>(),
                                                  d_dummy.As<uint8_t>(), m, cmp, nullptr))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        DeviceBuf d_mtmp;
        if (!d_mtmp.Alloc(std::max<size_t>(kScratchAlign, mtmp), &tracker)) {
            return TENZZA_AGG_ERR_DEVICE_ALLOC;
        }
        size_t ex = d_mtmp.bytes;
        if (HipFail(tenzza::runtime::prim::MergeSortPairs(d_mtmp.ptr, ex, d_rows_sorted.As<uint32_t>(),
                                                  d_dummy.As<uint8_t>(), m, cmp, stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        if (!SyncStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }

    const bool a6_eager_free = (tracker.budget_bytes > 0ULL);
    if (a6_eager_free) {
        if (!need_exact_merge && !SyncStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        d_k_in.Reset();
        d_k_out.Reset();
        d_rows.Reset();
        d_tmp.Reset();
    }

    // Stage 2: Segment head detection + InclusiveSum -> segment IDs [0..G).
    DeviceBuf d_heads;
    DeviceBuf d_seg_ids;
    size_t stmp = 0u;
    if (HipFail(tenzza::runtime::prim::InclusiveSum(nullptr, stmp, static_cast<const uint32_t *>(nullptr),
                                            static_cast<uint32_t *>(nullptr), m, nullptr))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    DeviceBuf d_stmp;
    if (!d_heads.Alloc(m * sizeof(uint32_t), &tracker) ||
        !d_seg_ids.Alloc(m * sizeof(uint32_t), &tracker) ||
        !d_stmp.Alloc(std::max<size_t>(kScratchAlign, stmp), &tracker)) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    A6MarkGroupHeadsKernel<<<mgrid, kBlockThreads, 0, stream>>>(
        ctx.keys, d_rows_sorted.As<uint32_t>(), m, d_heads.As<uint32_t>());
    size_t ex_s = d_stmp.bytes;
    if (HipFail(tenzza::runtime::prim::InclusiveSum(d_stmp.ptr, ex_s, d_heads.As<uint32_t>(),
                                            d_seg_ids.As<uint32_t>(), m, stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    uint32_t out_groups_u32 = 0u;
    if (HipFail(hipMemcpyAsync(sc.h_meta(), d_seg_ids.As<uint32_t>() + (m - 1u), sizeof(uint32_t),
                               hipMemcpyDeviceToHost, stream)) ||
        !SyncStream(stream)) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    std::memcpy(&out_groups_u32, sc.h_meta(), sizeof(uint32_t));
    const uint64_t out_groups = out_groups_u32;
    if (out_groups == 0ULL) {
        return FinalizeEmptyResult(stream, ctx, TENZZA_AGG_VARIANT_A6_SORT_RADIX257, result);
    }
    if (out_groups > result->capacity_groups) return TENZZA_AGG_ERR_BUFFER_TOO_SMALL;

    DeviceBuf d_rep_rows;
    if (!d_rep_rows.Alloc(static_cast<size_t>(out_groups) * sizeof(uint32_t), &tracker)) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    A6FinalizeSegIdsAndRepsKernel<<<mgrid, kBlockThreads, 0, stream>>>(
        d_heads.As<uint32_t>(), d_rows_sorted.As<uint32_t>(), m, d_seg_ids.As<uint32_t>(),
        d_rep_rows.As<uint32_t>());
    if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    if (a6_eager_free) {
        if (!SyncStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        d_heads.Reset();
        d_stmp.Reset();
    }

    // Stage 3: Deterministic ReduceByKey segment reduction for each aggregate.
    const size_t soa_bytes = EstimateAggSoaBytes(ctx.aggs, out_groups, /*alloc_welford=*/true);
    DeviceBuf d_soa_buf;
    if (!d_soa_buf.Alloc(soa_bytes, &tracker)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
    BumpAlloc ba(d_soa_buf.As<uint8_t>(), d_soa_buf.bytes);
    AggSoaSet soa{};
    if (!AllocAndInitAggSoa(ctx.aggs, out_groups, ba, stream, soa, /*alloc_welford=*/true)) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }

    DeviceBuf d_in_part;
    DeviceBuf d_out_part;
    DeviceBuf d_ukey;
    DeviceBuf d_nruns;
    DeviceBuf d_red_tmp;
    const uint32_t ggrid = std::max<uint32_t>(1u, GridBlocksFor(out_groups));

    for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
        const GaggAggDesc &ad = ctx.aggs.aggs[a];
        if (ad.agg_op == TENZZA_AGG_OP_COUNT_DISTINCT) {
            const int32_t drc = ComputeCountDistinctForGroups(
                stream, sc.h_meta(), ad, nullptr, d_rows_sorted.As<uint32_t>(),
                d_seg_ids.As<uint32_t>(), m, out_groups, soa.ptrs[a].u64_a, tracker);
            if (drc != TENZZA_AGG_OK) return drc;
            continue;
        }
        if (!d_in_part.ptr) {
            if (!d_in_part.Alloc(m * sizeof(GaggPartialAggState), &tracker) ||
                !d_out_part.Alloc(static_cast<size_t>(out_groups) * sizeof(GaggPartialAggState),
                                  &tracker) ||
                !d_ukey.Alloc(static_cast<size_t>(out_groups) * sizeof(uint32_t), &tracker) ||
                !d_nruns.Alloc(sizeof(uint32_t), &tracker)) {
                return TENZZA_AGG_ERR_DEVICE_ALLOC;
            }
        }
        A6BuildRowPartialsKernel<<<mgrid, kBlockThreads, 0, stream>>>(
            ad, d_rows_sorted.As<uint32_t>(), m, d_in_part.As<GaggPartialAggState>());
        A6PartialCombineOp op{ad};
        size_t need_r = 0u;
        if (HipFail(tenzza::runtime::prim::ReduceByKey(
                nullptr, need_r, d_seg_ids.As<uint32_t>(), d_ukey.As<uint32_t>(),
                d_in_part.As<GaggPartialAggState>(), d_out_part.As<GaggPartialAggState>(),
                d_nruns.As<uint32_t>(), op, m, nullptr))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        if (d_red_tmp.bytes < std::max<size_t>(kScratchAlign, need_r)) {
            if (d_red_tmp.ptr != nullptr && !SyncStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            if (!d_red_tmp.Alloc(std::max<size_t>(kScratchAlign, need_r), &tracker)) {
                return TENZZA_AGG_ERR_DEVICE_ALLOC;
            }
        }
        size_t ex_r = d_red_tmp.bytes;
        if (HipFail(tenzza::runtime::prim::ReduceByKey(
                d_red_tmp.ptr, ex_r, d_seg_ids.As<uint32_t>(), d_ukey.As<uint32_t>(),
                d_in_part.As<GaggPartialAggState>(), d_out_part.As<GaggPartialAggState>(),
                d_nruns.As<uint32_t>(), op, m, stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        A6UnpackPartialsToSoaKernel<<<ggrid, kBlockThreads, 0, stream>>>(
            ad, d_out_part.As<GaggPartialAggState>(), out_groups, soa.ptrs[a]);
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }

    const int32_t mrc = MaterializeFinalOutputs(stream, sc.h_meta(), ctx, out_groups,
                                                d_rep_rows.As<uint32_t>(), soa, nullptr,
                                                /*use_welford_soa=*/true, result, tracker);
    if (mrc != TENZZA_AGG_OK) return mrc;
    result->executed_variant = TENZZA_AGG_VARIANT_A6_SORT_RADIX257;
    result->spill_triggered = 0u;
    result->partitions_processed = 0u;
    return TENZZA_AGG_OK;
}


} // namespace tenzza::agg
