// SPDX-License-Identifier: Apache-2.0
// Zero-LibTorch Multi-Variant GPU Grouped Aggregation Engine:
//   - Public C ABI entrypoints (tqex_grouped_agg_v2_abi_version_v1 / _eval_v1)
//   - Fail-closed non-binary collation guard & optional ExprProgram resolution
//   - Shared finalizer & VARCHAR/fixed output gather
//   - Variant A0 (A0_TREE_RLE): ungrouped tree reduction
//   - Variant A1 (A1_SMEM_DIRECT): warp-replicated dense SMEM aggregation
//   - Variant A2 (A2_SMEM_SPILL): SMEM heavy-hitter + coalescing + zero-rescan spill
//   - Variant A3 (A3_COMPRESSED_PREAGG): !seg_has_null-gated RLE & LocalDict pre-agg
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).

#include "kernels/grouped_agg/grouped_agg_internal.hpp"

namespace tqex_gagg {
namespace {

// ---------------------------------------------------------------------------
// Shared Column Gather & Output Finalization Kernels
// ---------------------------------------------------------------------------

template <typename T>
__global__ void GatherFixedByRowIdsKernel(GaggDeviceCol src, const uint32_t *row_ids,
                                          uint64_t out_count, T *dst_data, uint64_t *dst_valid,
                                          uint32_t *d_any_null) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;

    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < out_count; block_row += block_stride) {
        const uint64_t i = block_row + tid;
        uint8_t vf = 0u;
        if (i < out_count) {
            const uint32_t r = row_ids[i];
            if (r == kEmptyRowId || !ColRowValid(src, r)) {
                dst_data[i] = T{};
            } else {
                T val = ReadFixedTyped<T>(src, r);
                if constexpr (std::is_same_v<T, float>) {
                    val = tqex_semantics::CanonicalizeF32(val);
                } else if constexpr (std::is_same_v<T, double>) {
                    val = tqex_semantics::CanonicalizeF64(val);
                }
                dst_data[i] = val;
                vf = 1u;
            }
        }
        PackBlockValidBits(s_valid, vf, block_row, out_count, dst_valid, d_any_null);
    }
}

__global__ void GatherVarcharMetaKernel(GaggDeviceCol src, const uint32_t *row_ids,
                                        uint64_t out_count, uint32_t *d_lens, uint32_t *dst_lengths,
                                        uint64_t *dst_valid, uint32_t *d_any_null,
                                        unsigned long long *d_total_bytes) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ uint64_t s_bytes[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint64_t local_bytes = 0ULL;

    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < out_count; block_row += block_stride) {
        const uint64_t i = block_row + tid;
        uint8_t vf = 0u;
        if (i < out_count) {
            const uint32_t r = row_ids[i];
            uint32_t len = 0u;
            if (r != kEmptyRowId && GetVarcharRowLenAndValid(src, r, len)) {
                vf = 1u;
                local_bytes += static_cast<uint64_t>(len);
            }
            d_lens[i] = len;
            if (dst_lengths != nullptr) dst_lengths[i] = len;
        }
        PackBlockValidBits(s_valid, vf, block_row, out_count, dst_valid, d_any_null);
    }
    if (blockIdx.x == 0u && tid == 0u) d_lens[out_count] = 0u;

    s_bytes[tid] = local_bytes;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) s_bytes[tid] += s_bytes[tid + s];
        __syncthreads();
    }
    if (tid == 0u && s_bytes[0] > 0ULL) {
        atomicAdd(d_total_bytes, static_cast<unsigned long long>(s_bytes[0]));
    }
}

__global__ void GatherVarcharCopyKernel(GaggDeviceCol src, const uint32_t *row_ids,
                                        const uint32_t *dst_offsets, const uint32_t *d_lens,
                                        uint64_t out_count, uint8_t *dst_chars) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < out_count;
         i += stride) {
        const uint32_t len = d_lens[i];
        if (len == 0u) continue;
        const uint32_t r = row_ids[i];
        CopyVarcharRowBytes(src, r, dst_chars, dst_offsets[i], len);
    }
}

__global__ void SelectU32ByIdxKernel(const uint32_t *src, const uint32_t *sel, uint64_t count,
                                     uint32_t *dst) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += stride) {
        dst[i] = src[sel[i]];
    }
}

__global__ void FinalizeNonVarcharAggKernel(GaggAggDesc ad, AggSoaPtrs p,
                                            const uint32_t *d_sel_or_null, uint64_t out_groups,
                                            uint8_t use_welford_soa, void *dst_data,
                                            int32_t dst_dtype, uint64_t *dst_valid,
                                            uint32_t *d_any_null, uint32_t *d_overflow) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < out_groups; block_row += block_stride) {
        const uint64_t i = block_row + tid;
        uint8_t vf = 0u;
        if (i < out_groups) {
            const uint32_t g = d_sel_or_null ? d_sel_or_null[i] : static_cast<uint32_t>(i);
            vf = FinalizeSingleAggToDst(ad, p, g, i, use_welford_soa, dst_data, dst_dtype,
                                        d_overflow);
        }
        PackBlockValidBits(s_valid, vf, block_row, out_groups, dst_valid, d_any_null);
    }
}

// ---------------------------------------------------------------------------
// Variant A0: Ungrouped 2-Stage Parallel Tree Reduction Kernels
// ---------------------------------------------------------------------------

__global__ void A0BlockReduceKernel(GaggAggDesc ad, const uint64_t *global_filter,
                                    const uint32_t *d_active_rows_or_null, uint64_t num_rows,
                                    GaggPartialAggState *block_out, uint32_t *d_overflow) {
    __shared__ GaggPartialAggState s_part[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    GaggPartialAggState acc = IdentityPartial(ad);

    if (IsMinMaxOp(ad.agg_op) && ad.val_col.dtype == TQEX_TCR_VARCHAR) {
        const bool is_min = (ad.agg_op == TQEX_GAGG_OP_MIN);
        uint32_t best_row = kEmptyRowId;
        uint64_t best_p0 = is_min ? 0xFFFFFFFFFFFFFFFFULL : 0ULL;
        uint64_t best_p1 = is_min ? 0xFFFFFFFFFFFFFFFFULL : 0ULL;
        VNativePrefCursor vn_cur{};
        uint64_t row_begin = 0ULL;
        uint64_t row_end = 0ULL;
        ComputeBlockRowChunk(num_rows, row_begin, row_end);
        for (uint64_t i = row_begin + tid; i < row_end; i += kBlockThreads) {
            const uint64_t r =
                d_active_rows_or_null ? static_cast<uint64_t>(d_active_rows_or_null[i]) : i;
            if (!RowPassesFilter(global_filter, ad.has_filter ? ad.filter_bits : nullptr, r)) {
                continue;
            }
            uint64_t p0 = 0ULL;
            uint64_t p1 = 0ULL;
            if (!ReadVarcharBe128PrefixWithCursor(ad.val_col, r, vn_cur, p0, p1)) continue;
            if (best_row == kEmptyRowId) {
                best_row = static_cast<uint32_t>(r);
                best_p0 = p0;
                best_p1 = p1;
            } else if (p0 != best_p0) {
                if (is_min ? (p0 < best_p0) : (p0 > best_p0)) {
                    best_row = static_cast<uint32_t>(r);
                    best_p0 = p0;
                    best_p1 = p1;
                }
            } else if (p1 != best_p1) {
                if (is_min ? (p1 < best_p1) : (p1 > best_p1)) {
                    best_row = static_cast<uint32_t>(r);
                    best_p1 = p1;
                }
            } else {
                const int cmp = CompareVarcharRows(ad.val_col, r, best_row);
                if (is_min ? (cmp < 0) : (cmp > 0)) {
                    best_row = static_cast<uint32_t>(r);
                }
            }
        }
        acc.u0 = static_cast<uint64_t>(best_row);
    } else {
        const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
        for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; i < num_rows;
             i += stride) {
            const uint64_t r =
                d_active_rows_or_null ? static_cast<uint64_t>(d_active_rows_or_null[i]) : i;
            if (!RowPassesFilter(global_filter, ad.has_filter ? ad.filter_bits : nullptr, r)) {
                continue;
            }
            if (ad.agg_op == TQEX_GAGG_OP_COUNT_STAR) {
                acc.u0 += 1ULL;
                continue;
            }
            if (!ColRowValid(ad.val_col, r)) continue;

            switch (ad.agg_op) {
            case TQEX_GAGG_OP_COUNT:
                acc.u0 += 1ULL;
                break;
            case TQEX_GAGG_OP_SUM_I128: {
                const auto v = LoadNumericAsI128(ad.val_col, r);
                tqex_semantics::SignedI128 cur{acc.u0, static_cast<int64_t>(acc.u1)};
                tqex_semantics::SignedI128 next{};
                if (!tqex_semantics::CheckedAddI128(cur, v, next)) atomicOr(d_overflow, 1u);
                acc.u0 = next.lo;
                acc.u1 = static_cast<uint64_t>(next.hi);
                acc.u2 = (next.hi < 0) ? ~0ULL : 0ULL;
                acc.u3 += 1ULL;
                break;
            }
            case TQEX_GAGG_OP_SUM_F64: {
                const double x = LoadNumericAsDouble(ad.val_col, r);
                acc.d0 = (acc.u3 == 0ULL) ? x : (acc.d0 + x);
                acc.u3 += 1ULL;
                break;
            }
            case TQEX_GAGG_OP_AVG:
                if (ad.is_int_avg != 0u) {
                    const auto v = LoadNumericAsI128(ad.val_col, r);
                    tqex_semantics::SignedI128 cur{acc.u0, static_cast<int64_t>(acc.u1)};
                    tqex_semantics::SignedI128 next{};
                    (void)tqex_semantics::CheckedAddI128(cur, v, next);
                    acc.u0 = next.lo;
                    acc.u1 = static_cast<uint64_t>(next.hi);
                    acc.u2 = (next.hi < 0) ? ~0ULL : 0ULL;
                } else {
                    const double x = LoadNumericAsDouble(ad.val_col, r);
                    acc.d0 = (acc.u3 == 0ULL) ? x : (acc.d0 + x);
                }
                acc.u3 += 1ULL;
                break;
            case TQEX_GAGG_OP_MIN:
            case TQEX_GAGG_OP_MAX: {
                const bool is_min = (ad.agg_op == TQEX_GAGG_OP_MIN);
                if (IsRowIdMinMaxDType(ad.val_col.dtype)) {
                    const uint32_t cur = static_cast<uint32_t>(acc.u0);
                    if (cur == kEmptyRowId) {
                        acc.u0 = r;
                    } else {
                        const int cmp = CompareSingleValuesNonNull(ad.val_col, r, cur);
                        if (is_min ? (cmp < 0) : (cmp > 0)) acc.u0 = r;
                    }
                } else {
                    const uint64_t ok = EncodeTotalOrderKey64(ad.val_col, r);
                    if (acc.u3 == 0ULL || (is_min ? (ok < acc.u0) : (ok > acc.u0))) acc.u0 = ok;
                    acc.u3 += 1ULL;
                }
                break;
            }
            case TQEX_GAGG_OP_VAR_SAMP:
            case TQEX_GAGG_OP_VAR_POP:
            case TQEX_GAGG_OP_STDDEV_SAMP:
            case TQEX_GAGG_OP_STDDEV_POP: {
                WelfordState wf{acc.u3, acc.d0, acc.d1};
                WelfordAdd(wf, LoadNumericAsDouble(ad.val_col, r));
                acc.u3 = wf.count;
                acc.d0 = wf.mean;
                acc.d1 = wf.m2;
                break;
            }
            default:
                break;
            }
        }
    }

    s_part[tid] = acc;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) CombinePartialInPlace(ad, s_part[tid], s_part[tid + s], d_overflow);
        __syncthreads();
    }
    if (tid == 0u) block_out[blockIdx.x] = s_part[0];
}

__global__ void A0FinalReduceToSoaKernel(GaggAggDesc ad, const GaggPartialAggState *block_in,
                                         uint32_t num_blocks, AggSoaPtrs dst,
                                         uint32_t *d_overflow) {
    __shared__ GaggPartialAggState s_part[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    GaggPartialAggState acc = IdentityPartial(ad);
    for (uint32_t i = tid; i < num_blocks; i += kBlockThreads) {
        CombinePartialInPlace(ad, acc, block_in[i], d_overflow);
    }
    s_part[tid] = acc;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) CombinePartialInPlace(ad, s_part[tid], s_part[tid + s], d_overflow);
        __syncthreads();
    }
    if (tid == 0u) UnpackPartialToSoaSlot(ad, s_part[0], 0ULL, dst);
}

// ---------------------------------------------------------------------------
// Variant A1 & A3-LocalDict: Domain Scan + Dense Direct-Slot SMEM Kernels
// ---------------------------------------------------------------------------

__global__ void FindIntKeyDomainKernel(GaggDeviceCol col, const uint64_t *global_filter,
                                       const uint32_t *d_active_rows_or_null, uint64_t num_rows,
                                       uint64_t *d_min_ord, uint64_t *d_max_ord,
                                       uint32_t *d_has_valid, uint32_t *d_has_null_key) {
    __shared__ uint64_t s_min[kBlockThreads];
    __shared__ uint64_t s_max[kBlockThreads];
    __shared__ uint32_t s_any[kBlockThreads];
    __shared__ uint32_t s_null[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    uint64_t lmin = 0xFFFFFFFFFFFFFFFFULL;
    uint64_t lmax = 0ULL;
    uint32_t lany = 0u;
    uint32_t lnull = 0u;

    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; i < num_rows;
         i += stride) {
        const uint64_t r = d_active_rows_or_null ? static_cast<uint64_t>(d_active_rows_or_null[i]) : i;
        if (global_filter != nullptr && !RowIsValid(global_filter, r)) continue;
        if (!ColRowValid(col, r)) {
            lnull = 1u;
            continue;
        }
        const uint64_t ok = EncodeTotalOrderKey64(col, r);
        if (ok < lmin) lmin = ok;
        if (ok > lmax) lmax = ok;
        lany = 1u;
    }

    s_min[tid] = lmin;
    s_max[tid] = lmax;
    s_any[tid] = lany;
    s_null[tid] = lnull;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) {
            if (s_min[tid + s] < s_min[tid]) s_min[tid] = s_min[tid + s];
            if (s_max[tid + s] > s_max[tid]) s_max[tid] = s_max[tid + s];
            s_any[tid] |= s_any[tid + s];
            s_null[tid] |= s_null[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0u) {
        if (s_any[0] != 0u) {
            AtomicMinU64(d_min_ord, s_min[0]);
            AtomicMaxU64(d_max_ord, s_max[0]);
            atomicOr(d_has_valid, 1u);
        }
        if (s_null[0] != 0u) atomicOr(d_has_null_key, 1u);
    }
}

// Warp-replicated (sub-block 32-lane slices, wave32/wave64 safe) dense SMEM slot aggregation.
__global__ void A1DenseSmemCountAndSlotKernel(GaggDeviceCol key_col, GaggAggSet aggs,
                                              const uint32_t *d_active_rows_or_null,
                                              uint64_t num_rows, uint64_t min_ord,
                                              uint32_t domain_size, uint32_t *d_slot_rep,
                                              AggSoaSet soa) {
    // 8 replicas of 65 dense slots for primary presence + COUNT_STAR / fast path in SMEM.
    constexpr uint32_t kMaxSlots = kA1MaxDomain + 1u;
    constexpr uint32_t kReplicas = 8u;
    __shared__ uint32_t s_rep[kMaxSlots];
    __shared__ uint64_t s_cnt0[kReplicas][kMaxSlots];

    const uint32_t tid = threadIdx.x;
    const uint32_t rep_id = (tid >> 5u) & (kReplicas - 1u);
    const uint32_t num_slots = domain_size + 1u;
    const bool agg0_is_cstar = (aggs.num_aggs > 0u && aggs.aggs[0].agg_op == TQEX_GAGG_OP_COUNT_STAR &&
                                aggs.aggs[0].has_filter == 0u);

    for (uint32_t i = tid; i < num_slots; i += kBlockThreads) s_rep[i] = kEmptyRowId;
    for (uint32_t i = tid; i < kReplicas * num_slots; i += kBlockThreads) {
        s_cnt0[i / num_slots][i % num_slots] = 0ULL;
    }
    __syncthreads();

    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; i < num_rows;
         i += stride) {
        const uint64_t r = d_active_rows_or_null ? static_cast<uint64_t>(d_active_rows_or_null[i]) : i;
        if (aggs.global_filter != nullptr && !RowIsValid(aggs.global_filter, r)) continue;
        const uint32_t slot = ColRowValid(key_col, r)
                                  ? static_cast<uint32_t>(EncodeTotalOrderKey64(key_col, r) - min_ord)
                                  : domain_size;
        atomicMin(&s_rep[slot], static_cast<uint32_t>(r));
        if (agg0_is_cstar) {
            AtomicAddU64(&s_cnt0[rep_id][slot], 1ULL);
        }
        for (uint32_t a = agg0_is_cstar ? 1u : 0u; a < aggs.num_aggs; ++a) {
            AtomicAccumulateSingleAggToSoa(aggs.aggs[a], soa.ptrs[a], slot, static_cast<uint32_t>(r));
        }
    }
    __syncthreads();

    for (uint32_t s = tid; s < num_slots; s += kBlockThreads) {
        if (s_rep[s] != kEmptyRowId) atomicMin(&d_slot_rep[s], s_rep[s]);
        if (agg0_is_cstar) {
            uint64_t total = 0ULL;
            for (uint32_t k = 0u; k < kReplicas; ++k) total += s_cnt0[k][s];
            if (total != 0ULL) AtomicAddU64(&soa.ptrs[0].u64_a[s], total);
        }
    }
}

__global__ void DenseDirectSlotAggKernel(GaggDeviceCol key_col, GaggAggSet aggs,
                                         const uint32_t *d_active_rows_or_null, uint64_t num_rows,
                                         uint64_t min_ord, uint32_t domain_size,
                                         uint32_t *d_slot_rep, AggSoaSet soa) {
    __shared__ uint32_t s_gid[kAggCombMaxSlots];
    __shared__ SmemWord64 s_pool[kAggCombPoolWords];
    __shared__ uint16_t s_agg_off[TQEX_GROUPED_AGG_MAX_AGGS];
    const uint32_t comb_slots = SmemCombSetup(aggs, s_gid, s_pool, s_agg_off);

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);
    const volatile uint32_t *v_slot_rep = d_slot_rep;

    for (uint64_t i = row_begin + threadIdx.x; i < row_end; i += kBlockThreads) {
        const uint64_t r = d_active_rows_or_null ? static_cast<uint64_t>(d_active_rows_or_null[i]) : i;
        if (aggs.global_filter != nullptr && !RowIsValid(aggs.global_filter, r)) continue;
        const uint32_t slot = ColRowValid(key_col, r)
                                  ? static_cast<uint32_t>(EncodeTotalOrderKey64(key_col, r) - min_ord)
                                  : domain_size;
        const uint32_t r32 = static_cast<uint32_t>(r);
        if (r32 < v_slot_rep[slot]) atomicMin(&d_slot_rep[slot], r32);
        (void)SmemCombAccumulateRow(aggs, soa, s_gid, s_pool, s_agg_off, comb_slots, slot, r32);
    }
    SmemCombFlushToSoa(aggs, soa, s_gid, s_pool, s_agg_off, comb_slots);
}

__global__ void DenseVariancePass2Kernel(GaggDeviceCol key_col, GaggAggSet aggs,
                                         const uint32_t *d_active_rows_or_null, uint64_t num_rows,
                                         uint64_t min_ord, uint32_t domain_size, AggSoaSet soa) {
    __shared__ uint32_t s_gid[kAggCombMaxSlots];
    __shared__ SmemWord64 s_pool[kAggCombPoolWords];
    __shared__ uint16_t s_var_off[TQEX_GROUPED_AGG_MAX_AGGS];
    const uint32_t comb_slots = SmemVar2Setup(aggs, s_gid, s_pool, s_var_off);

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);

    for (uint64_t i = row_begin + threadIdx.x; i < row_end; i += kBlockThreads) {
        const uint64_t r = d_active_rows_or_null ? static_cast<uint64_t>(d_active_rows_or_null[i]) : i;
        if (aggs.global_filter != nullptr && !RowIsValid(aggs.global_filter, r)) continue;
        const uint32_t slot = ColRowValid(key_col, r)
                                  ? static_cast<uint32_t>(EncodeTotalOrderKey64(key_col, r) - min_ord)
                                  : domain_size;
        SmemVar2AccumulateRow(aggs, soa, s_gid, s_pool, s_var_off, comb_slots, slot,
                              static_cast<uint32_t>(r));
    }
    SmemVar2FlushToSoa(aggs, soa, s_gid, s_pool, s_var_off, comb_slots);
}

__global__ void MapDenseSlotToGidKernel(GaggDeviceCol key_col, const uint64_t *global_filter,
                                        const uint32_t *d_active_rows_or_null, uint64_t num_rows,
                                        uint64_t min_ord, uint32_t domain_size,
                                        const uint32_t *d_slot_to_gid, uint32_t *d_row_gids) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < num_rows;
         i += stride) {
        const uint64_t r = d_active_rows_or_null ? static_cast<uint64_t>(d_active_rows_or_null[i]) : i;
        if (global_filter != nullptr && !RowIsValid(global_filter, r)) {
            d_row_gids[i] = kInvalidGroupId;
            continue;
        }
        const uint32_t slot = ColRowValid(key_col, r)
                                  ? static_cast<uint32_t>(EncodeTotalOrderKey64(key_col, r) - min_ord)
                                  : domain_size;
        d_row_gids[i] = d_slot_to_gid[slot];
    }
}

// ---------------------------------------------------------------------------
// Variant A2: SMEM Heavy-Hitter + Coalescing + Zero-Rescan Mid-Scan Spill
// ---------------------------------------------------------------------------

__device__ inline void InitPartialBlockSlot(const GaggAggSet &aggs, GaggPartialAggState *slot_aggs,
                                            uint32_t *slot_var_anchor) {
    for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
        const GaggAggDesc &ad = aggs.aggs[a];
        slot_aggs[a] = IdentityPartial(ad);
        slot_var_anchor[a] = kEmptyRowId;
    }
}

__device__ inline void AccumulateRowToBlockPartial(const GaggAggSet &aggs,
                                                   GaggPartialAggState *slot_aggs,
                                                   uint32_t *slot_var_anchor, uint32_t row,
                                                   uint64_t weight) {
    for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
        const GaggAggDesc &ad = aggs.aggs[a];
        if (ad.agg_op == TQEX_GAGG_OP_COUNT_DISTINCT) continue;
        if (ad.has_filter != 0u && !RowIsValid(ad.filter_bits, row)) continue;
        GaggPartialAggState &st = slot_aggs[a];

        if (ad.agg_op == TQEX_GAGG_OP_COUNT_STAR) {
            AtomicAddU64(&st.u0, weight);
            continue;
        }
        if (!ColRowValid(ad.val_col, row)) continue;
        switch (ad.agg_op) {
        case TQEX_GAGG_OP_COUNT:
            AtomicAddU64(&st.u0, weight);
            break;
        case TQEX_GAGG_OP_SUM_I128: {
            const auto v = LoadNumericAsI128(ad.val_col, row);
            AtomicAddI128Checked(&st.u0, &st.u1, &st.u2, v);
            AtomicAddU64(&st.u3, 1ULL);
            break;
        }
        case TQEX_GAGG_OP_SUM_F64:
            AtomicAddF64(&st.d0, LoadNumericAsDouble(ad.val_col, row));
            AtomicAddU64(&st.u3, 1ULL);
            break;
        case TQEX_GAGG_OP_AVG:
            if (ad.is_int_avg != 0u) {
                const auto v = LoadNumericAsI128(ad.val_col, row);
                AtomicAddI128Checked(&st.u0, &st.u1, &st.u2, v);
                AtomicAddU64(&st.u3, 1ULL);
            } else {
                AtomicAddF64(&st.d0, LoadNumericAsDouble(ad.val_col, row));
                AtomicAddU64(&st.u3, 1ULL);
            }
            break;
        case TQEX_GAGG_OP_MIN:
        case TQEX_GAGG_OP_MAX: {
            const bool is_min = (ad.agg_op == TQEX_GAGG_OP_MIN);
            if (IsRowIdMinMaxDType(ad.val_col.dtype)) {
                auto *brow = reinterpret_cast<uint32_t *>(&st.u0);
                AtomicMinMaxRowId(brow, row, ad.val_col, is_min);
            } else {
                const uint64_t ok = EncodeTotalOrderKey64(ad.val_col, row);
                if (is_min) AtomicMinU64(&st.u0, ok);
                else AtomicMaxU64(&st.u0, ok);
                AtomicAddU64(&st.u3, 1ULL);
            }
            break;
        }
        case TQEX_GAGG_OP_VAR_SAMP:
        case TQEX_GAGG_OP_VAR_POP:
        case TQEX_GAGG_OP_STDDEV_SAMP:
        case TQEX_GAGG_OP_STDDEV_POP: {
            uint32_t arow = atomicCAS(&slot_var_anchor[a], kEmptyRowId, row);
            if (arow == kEmptyRowId) arow = row;
            const double anchor = LoadNumericAsDouble(ad.val_col, arow);
            const double x = LoadNumericAsDouble(ad.val_col, row);
            const double d = IsFiniteF64(anchor) ? (x - anchor) : (x - x);
            AtomicAddF64(&st.d0, d);
            AtomicAddF64(&st.d1, d * d);
            AtomicAddU64(&st.u3, 1ULL);
            break;
        }
        default:
            break;
        }
    }
}

__global__ void A2SmemHeavyHitterKernel(
    GaggKeySet keys, GaggAggSet aggs, const uint32_t *d_active_rows_or_null, uint64_t num_rows,
    uint64_t num_tiles, uint32_t tile_rows, uint32_t *d_tile_cursor, uint32_t *d_spill_flag,
    uint8_t *d_tile_done, uint32_t *d_overflow_rows, uint32_t *d_overflow_cnt,
    GaggPartialAggState *d_block_partials, uint32_t *d_block_var_anchors,
    FlushedSmemKey *d_flushed_keys, GaggPartialAggState *d_flushed_aggs, uint32_t *d_flushed_cnt) {
    constexpr uint32_t kMaxLoad = 192u;
    constexpr uint32_t kMask = kA2SmemCap - 1u;

    __shared__ uint64_t s_entries[kA2SmemCap];
    __shared__ uint64_t s_hashes[kA2SmemCap];
    __shared__ uint32_t s_distinct_cnt;
    __shared__ uint32_t s_tile_id;
    __shared__ uint32_t s_stop;
    __shared__ uint64_t s_lane_hash[kBlockThreads];
    __shared__ uint32_t s_lane_row[kBlockThreads];
    __shared__ uint32_t s_lane_slot[kBlockThreads];
    __shared__ uint8_t s_lane_active[kBlockThreads];

    const uint32_t tid = threadIdx.x;
    const uint32_t na = aggs.num_aggs;
    GaggPartialAggState *my_partials = d_block_partials +
                                       static_cast<size_t>(blockIdx.x) * kA2SmemCap * na;
    uint32_t *my_anchors = d_block_var_anchors + static_cast<size_t>(blockIdx.x) * kA2SmemCap * na;

    for (uint32_t s = tid; s < kA2SmemCap; s += kBlockThreads) {
        s_entries[s] = kEmptyEntryU64;
        s_hashes[s] = 0ULL;
        InitPartialBlockSlot(aggs, my_partials + static_cast<size_t>(s) * na,
                             my_anchors + static_cast<size_t>(s) * na);
    }
    if (tid == 0u) {
        s_distinct_cnt = 0u;
        s_stop = 0u;
    }
    __syncthreads();

    const bool pure_cstar = (na == 1u && aggs.aggs[0].agg_op == TQEX_GAGG_OP_COUNT_STAR &&
                             aggs.aggs[0].has_filter == 0u);

    for (;;) {
        if (tid == 0u) {
            if (AtomicLoadU32(d_spill_flag) != 0u) {
                s_stop = 1u;
            } else {
                const uint32_t t = atomicAdd(d_tile_cursor, 1u);
                if (static_cast<uint64_t>(t) >= num_tiles) {
                    s_stop = 1u;
                } else {
                    s_tile_id = t;
                }
            }
        }
        __syncthreads();
        if (s_stop != 0u) break;

        const uint64_t t_start = static_cast<uint64_t>(s_tile_id) * tile_rows;
        const uint64_t t_end = (t_start + tile_rows < num_rows) ? (t_start + tile_rows) : num_rows;

        for (uint64_t base = t_start; base < t_end; base += kBlockThreads) {
            const uint64_t idx = base + tid;
            const bool in_range = (idx < t_end);
            const uint64_t r =
                in_range ? (d_active_rows_or_null ? static_cast<uint64_t>(d_active_rows_or_null[idx]) : idx)
                         : 0ULL;
            const bool active =
                in_range && (aggs.global_filter == nullptr || RowIsValid(aggs.global_filter, r));
            uint64_t h64 = 0ULL;
            if (active) h64 = HashKeyTuple(keys, r);

            s_lane_active[tid] = active ? 1u : 0u;
            s_lane_hash[tid] = h64;
            s_lane_row[tid] = static_cast<uint32_t>(r);
            s_lane_slot[tid] = kEmptyRowId;
            __syncthreads();

            // Wave32/wave64-safe adjacent-lane coalescing inside each 32-lane sub-block.
            bool coalesced_follower = false;
            if (active && (tid & 31u) != 0u && s_lane_active[tid - 1u] != 0u &&
                s_lane_hash[tid - 1u] == h64 &&
                KeyTuplesEqual(keys, r, s_lane_row[tid - 1u])) {
                coalesced_follower = true;
            }

            uint32_t found_slot = kEmptyRowId;
            if (active && !coalesced_follower) {
                const uint32_t tag = static_cast<uint32_t>(h64 >> 32u);
                const uint64_t desired =
                    (static_cast<uint64_t>(tag) << 32u) | static_cast<uint64_t>(r);
                for (uint32_t step = 0u; step < kA2SmemCap; ++step) {
                    const uint32_t sl = (static_cast<uint32_t>(h64) + step) & kMask;
                    uint64_t cur = atomicAdd(reinterpret_cast<unsigned long long *>(&s_entries[sl]),
                                             0ULL);
                    if (cur == kEmptyEntryU64) {
                        if (atomicAdd(&s_distinct_cnt, 0u) >= kMaxLoad) break;
                        const uint64_t prev = AtomicCasU64(&s_entries[sl], kEmptyEntryU64, desired);
                        if (prev == kEmptyEntryU64) {
                            s_hashes[sl] = h64;
                            atomicAdd(&s_distinct_cnt, 1u);
                            found_slot = sl;
                            break;
                        }
                        cur = prev;
                    }
                    const uint32_t ctag = static_cast<uint32_t>(cur >> 32u);
                    const uint32_t crow = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
                    if (ctag == tag && KeyTuplesEqual(keys, crow, r)) {
                        found_slot = sl;
                        break;
                    }
                }
                s_lane_slot[tid] = found_slot;
            }
            __syncthreads();

            // Resolve coalesced followers to their run leader's slot & coalesce pure COUNT(*).
            if (active) {
                uint32_t sl = s_lane_slot[tid];
                if (coalesced_follower) {
                    uint32_t leader = tid;
                    while ((leader & 31u) != 0u && s_lane_active[leader - 1u] != 0u &&
                           s_lane_hash[leader - 1u] == h64 &&
                           KeyTuplesEqual(keys, r, s_lane_row[leader - 1u])) {
                        --leader;
                    }
                    sl = s_lane_slot[leader];
                }
                if (sl != kEmptyRowId) {
                    if (pure_cstar) {
                        if (!coalesced_follower) {
                            uint64_t run_w = 1ULL;
                            uint32_t nxt = tid + 1u;
                            while ((nxt & 31u) != 0u && nxt < kBlockThreads &&
                                   s_lane_active[nxt] != 0u && s_lane_hash[nxt] == h64 &&
                                   KeyTuplesEqual(keys, r, s_lane_row[nxt])) {
                                ++run_w;
                                ++nxt;
                            }
                            AtomicAddU64(&my_partials[static_cast<size_t>(sl) * na].u0, run_w);
                        }
                    } else {
                        AccumulateRowToBlockPartial(aggs, my_partials + static_cast<size_t>(sl) * na,
                                                    my_anchors + static_cast<size_t>(sl) * na,
                                                    static_cast<uint32_t>(r), 1ULL);
                    }
                } else {
                    // SMEM full: append ONLY this unaggregated row to overflow buffer & flag spill.
                    const uint32_t pos = atomicAdd(d_overflow_cnt, 1u);
                    d_overflow_rows[pos] = static_cast<uint32_t>(r);
                    atomicExch(d_spill_flag, 1u);
                }
            }
            __syncthreads();
        }

        if (tid == 0u) d_tile_done[s_tile_id] = 1u;
        __syncthreads();
    }

    // Flush occupied SMEM slots once per block (converting shifted variance to exact WelfordState).
    for (uint32_t sl = tid; sl < kA2SmemCap; sl += kBlockThreads) {
        const uint64_t ent = s_entries[sl];
        if (ent == kEmptyEntryU64) continue;
        const uint32_t owner_row = static_cast<uint32_t>(ent & 0xFFFFFFFFULL);
        const uint32_t out_idx = atomicAdd(d_flushed_cnt, 1u);
        d_flushed_keys[out_idx] = FlushedSmemKey{owner_row, 0u, s_hashes[sl]};
        GaggPartialAggState *src_p = my_partials + static_cast<size_t>(sl) * na;
        uint32_t *src_a = my_anchors + static_cast<size_t>(sl) * na;
        GaggPartialAggState *dst_p = d_flushed_aggs + static_cast<size_t>(out_idx) * na;
        for (uint32_t a = 0u; a < na; ++a) {
            GaggPartialAggState st = src_p[a];
            if (IsVarOrStdOp(aggs.aggs[a].agg_op) && st.u3 > 0ULL) {
                const uint32_t arow = src_a[a];
                const double anchor = LoadNumericAsDouble(aggs.aggs[a].val_col, arow);
                const double n = static_cast<double>(st.u3);
                if (st.u3 == 1ULL) {
                    st.d0 = anchor;
                    st.d1 = 0.0;
                } else if (IsFiniteF64(anchor) && IsFiniteF64(st.d0) && IsFiniteF64(st.d1)) {
                    const double s1 = st.d0;
                    const double s2 = st.d1;
                    st.d0 = anchor + s1 / n;
                    double m2 = s2 - (s1 * s1) / n;
                    if (IsFiniteF64(m2) && m2 < 0.0) m2 = 0.0;
                    st.d1 = m2;
                } else {
                    st.d0 = anchor;
                    st.d1 = tqex_semantics::BitsToDouble(0x7FF8000000000000ULL);
                }
            }
            dst_p[a] = st;
        }
    }
}

// ---------------------------------------------------------------------------
// Variant A3: Strictly !seg_has_null-Gated RLE Run-Length Pre-Aggregation
// ---------------------------------------------------------------------------

__global__ void A3InsertRleRunsKernel(GaggKeySet keys, const uint32_t *d_run_lens,
                                      const uint32_t *d_run_starts_or_null, uint64_t num_runs,
                                      uint64_t *d_entries, uint64_t cap_mask,
                                      uint32_t *d_run_slots, uint32_t *d_need_grow) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; r < num_runs;
         r += stride) {
        if (d_run_lens[r] == 0u) {
            d_run_slots[r] = kEmptyRowId;
            continue;
        }
        const uint32_t key_row =
            d_run_starts_or_null ? d_run_starts_or_null[r] : static_cast<uint32_t>(r);
        const uint64_t h64 = HashKeyTuple(keys, key_row);
        const uint32_t tag = static_cast<uint32_t>(h64 >> 32u);
        const uint64_t desired =
            (static_cast<uint64_t>(tag) << 32u) | static_cast<uint64_t>(key_row);

        uint32_t matched = kEmptyRowId;
        for (uint64_t step = 0ULL; step <= cap_mask; ++step) {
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
            if (ctag == tag && KeyTuplesEqual(keys, crow, key_row)) {
                matched = static_cast<uint32_t>(sl);
                break;
            }
        }
        if (matched == kEmptyRowId) atomicOr(d_need_grow, 1u);
        d_run_slots[r] = matched;
    }
}

__global__ void A3CompactSlotsKernel(const uint64_t *d_entries, uint64_t cap, uint32_t *d_slot_gid,
                                     uint32_t *d_rep_rows, uint32_t *d_num_groups) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t sl = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; sl < cap;
         sl += stride) {
        const uint64_t ent = d_entries[sl];
        if (ent != kEmptyEntryU64) {
            const uint32_t g = atomicAdd(d_num_groups, 1u);
            d_slot_gid[sl] = g;
            d_rep_rows[g] = static_cast<uint32_t>(ent & 0xFFFFFFFFULL);
        }
    }
}

__global__ void A3RleWeightedAggKernel(GaggAggSet aggs, const uint32_t *d_run_lens,
                                       const uint32_t *d_run_starts_or_null, uint64_t num_runs,
                                       const uint32_t *d_run_slots, const uint32_t *d_slot_gid,
                                       AggSoaSet soa, uint32_t *d_overflow) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; r < num_runs;
         r += stride) {
        const uint32_t sl = d_run_slots[r];
        if (sl == kEmptyRowId) continue;
        const uint32_t w = d_run_lens[r];
        if (w == 0u) continue;
        const uint32_t gid = d_slot_gid[sl];
        const uint32_t start_row =
            d_run_starts_or_null ? d_run_starts_or_null[r] : static_cast<uint32_t>(r);

        for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
            const GaggAggDesc &ad = aggs.aggs[a];
            const AggSoaPtrs &p = soa.ptrs[a];
            if (ad.agg_op == TQEX_GAGG_OP_COUNT_STAR) {
                AtomicAddU64(&p.u64_a[gid], static_cast<uint64_t>(w));
                continue;
            }
            const bool val_is_run_array =
                (d_run_starts_or_null == nullptr) || (ad.val_col.row_count == num_runs);
            if (val_is_run_array) {
                const uint32_t vr = static_cast<uint32_t>(r);
                if (!ColRowValid(ad.val_col, vr)) continue;
                switch (ad.agg_op) {
                case TQEX_GAGG_OP_COUNT:
                    AtomicAddU64(&p.u64_a[gid], static_cast<uint64_t>(w));
                    break;
                case TQEX_GAGG_OP_SUM_I128: {
                    const auto base = LoadNumericAsI128(ad.val_col, vr);
                    tqex_semantics::SignedI128 prod{};
                    if (!tqex_semantics::CheckedMulI128(
                            base, tqex_semantics::MakeI128FromI64(static_cast<int64_t>(w)), prod)) {
                        atomicOr(d_overflow, 1u);
                    }
                    AtomicAddI128Checked(&p.u64_a[gid], &p.u64_b[gid], &p.u64_c[gid], prod);
                    AtomicAddU64(&p.u64_d[gid], static_cast<uint64_t>(w));
                    break;
                }
                case TQEX_GAGG_OP_SUM_F64:
                    AtomicAddF64(&p.f64_a[gid],
                                 LoadNumericAsDouble(ad.val_col, vr) * static_cast<double>(w));
                    AtomicAddU64(&p.u64_b[gid], static_cast<uint64_t>(w));
                    break;
                case TQEX_GAGG_OP_AVG:
                    if (ad.is_int_avg != 0u) {
                        const auto base = LoadNumericAsI128(ad.val_col, vr);
                        tqex_semantics::SignedI128 prod{};
                        (void)tqex_semantics::CheckedMulI128(
                            base, tqex_semantics::MakeI128FromI64(static_cast<int64_t>(w)), prod);
                        AtomicAddI128Checked(&p.u64_a[gid], &p.u64_b[gid], &p.u64_c[gid], prod);
                        AtomicAddU64(&p.u64_d[gid], static_cast<uint64_t>(w));
                    } else {
                        AtomicAddF64(&p.f64_a[gid], LoadNumericAsDouble(ad.val_col, vr) *
                                                        static_cast<double>(w));
                        AtomicAddU64(&p.u64_b[gid], static_cast<uint64_t>(w));
                    }
                    break;
                case TQEX_GAGG_OP_MIN:
                case TQEX_GAGG_OP_MAX: {
                    const bool is_min = (ad.agg_op == TQEX_GAGG_OP_MIN);
                    if (ad.val_col.dtype == TQEX_TCR_VARCHAR) {
                        uint64_t p0 = 0ULL;
                        uint64_t p1 = 0ULL;
                        if (ReadVarcharBe128PrefixAndValid(ad.val_col, vr, p0, p1)) {
                            AtomicMinMaxVarcharRowId(&p.row_id[gid],
                                                     p.u64_a ? &p.u64_a[gid] : nullptr,
                                                     p.u64_b ? &p.u64_b[gid] : nullptr,
                                                     p.u64_c ? &p.u64_c[gid] : nullptr,
                                                     p.u64_d ? &p.u64_d[gid] : nullptr, vr, p0, p1,
                                                     ad.val_col, is_min);
                        }
                    } else if (IsRowIdMinMaxDType(ad.val_col.dtype)) {
                        AtomicMinMaxRowId(&p.row_id[gid], vr, ad.val_col, is_min);
                    } else {
                        const uint64_t ok = EncodeTotalOrderKey64(ad.val_col, vr);
                        if (is_min) AtomicMinU64(&p.u64_a[gid], ok);
                        else AtomicMaxU64(&p.u64_a[gid], ok);
                        AtomicAddU64(&p.u64_b[gid], static_cast<uint64_t>(w));
                    }
                    break;
                }
                case TQEX_GAGG_OP_VAR_SAMP:
                case TQEX_GAGG_OP_VAR_POP:
                case TQEX_GAGG_OP_STDDEV_SAMP:
                case TQEX_GAGG_OP_STDDEV_POP:
                    AtomicAddF64(&p.f64_a[gid],
                                 LoadNumericAsDouble(ad.val_col, vr) * static_cast<double>(w));
                    AtomicAddU64(&p.u64_b[gid], static_cast<uint64_t>(w));
                    break;
                default:
                    break;
                }
            } else {
                for (uint32_t k = 0u; k < w; ++k) {
                    AtomicAccumulateSingleAggToSoa(ad, p, gid, start_row + k);
                }
            }
        }
    }
}

__global__ void A3RleVariancePass2Kernel(GaggAggSet aggs, const uint32_t *d_run_lens,
                                         const uint32_t *d_run_starts_or_null, uint64_t num_runs,
                                         const uint32_t *d_run_slots, const uint32_t *d_slot_gid,
                                         AggSoaSet soa) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; r < num_runs;
         r += stride) {
        const uint32_t sl = d_run_slots[r];
        if (sl == kEmptyRowId) continue;
        const uint32_t w = d_run_lens[r];
        if (w == 0u) continue;
        const uint32_t gid = d_slot_gid[sl];
        const uint32_t start_row =
            d_run_starts_or_null ? d_run_starts_or_null[r] : static_cast<uint32_t>(r);

        for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
            const GaggAggDesc &ad = aggs.aggs[a];
            if (!IsVarOrStdOp(ad.agg_op)) continue;
            const AggSoaPtrs &p = soa.ptrs[a];
            const uint64_t cnt = p.u64_b[gid];
            if (cnt < 2ULL) continue;
            const double mean = p.f64_a[gid] / static_cast<double>(cnt);
            const bool val_is_run_array =
                (d_run_starts_or_null == nullptr) || (ad.val_col.row_count == num_runs);
            if (val_is_run_array) {
                if (!ColRowValid(ad.val_col, r)) continue;
                const double d = LoadNumericAsDouble(ad.val_col, r) - mean;
                AtomicAddF64(&p.f64_b[gid], d * d * static_cast<double>(w));
                AtomicAddF64(&p.f64_c[gid], d * static_cast<double>(w));
            } else {
                for (uint32_t k = 0u; k < w; ++k) {
                    const uint32_t row = start_row + k;
                    if (!ColRowValid(ad.val_col, row)) continue;
                    const double d = LoadNumericAsDouble(ad.val_col, row) - mean;
                    AtomicAddF64(&p.f64_b[gid], d * d);
                    AtomicAddF64(&p.f64_c[gid], d);
                }
            }
        }
    }
}

__global__ void SumU32ToU64Kernel(const uint32_t *src, uint64_t n, uint64_t *d_sum) {
    __shared__ uint64_t s_sum[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    uint64_t acc = 0ULL;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; i < n; i += stride) {
        acc += static_cast<uint64_t>(src[i]);
    }
    s_sum[tid] = acc;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) s_sum[tid] += s_sum[tid + s];
        __syncthreads();
    }
    if (tid == 0u && s_sum[0] != 0ULL) AtomicAddU64(d_sum, s_sum[0]);
}

// ---------------------------------------------------------------------------
// Host Orchestrators for A0, A1, A2, A3 & Plan Resolution
// ---------------------------------------------------------------------------

int32_t MapExprStatus(int32_t erc) {
    switch (erc) {
    case TQEX_EXPR_OK: return TQEX_GAGG_OK;
    case TQEX_EXPR_OVERFLOW_OUT_OF_RANGE: return TQEX_GAGG_ERR_OVERFLOW;
    case TQEX_EXPR_ERR_NON_BINARY_COLLATION: return TQEX_GAGG_ERR_NON_BINARY_COLLATION;
    case TQEX_EXPR_ERR_DEVICE_ALLOC: return TQEX_GAGG_ERR_DEVICE_ALLOC;
    case TQEX_EXPR_ERR_INVALID_ARG: return TQEX_GAGG_ERR_INVALID_ARG;
    case TQEX_EXPR_ERR_UNSUPPORTED: return TQEX_GAGG_ERR_UNSUPPORTED;
    default: return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
}

int32_t EvalExprToTempView(const TqexExprProgramDesc *prog, const TqexTcrTableDesc *table,
                           int32_t device_id, GaggResolvedContext &ctx, ScratchBudgetTracker &tracker,
                           TqexTcrColumnView &view_out) {
    if (!prog) return TQEX_GAGG_ERR_INVALID_ARG;
    if (prog->collation_is_non_binary != 0u) return TQEX_GAGG_ERR_NON_BINARY_COLLATION;
    const uint64_t rows = table->row_count;
    const int32_t out_dt = static_cast<int32_t>(prog->output_dtype);

    view_out = TqexTcrColumnView{};
    view_out.row_count = rows;
    view_out.dtype = out_dt;
    view_out.storage_kind = TQEX_TCR_STORAGE_FLAT;

    DeviceBuf data_buf;
    DeviceBuf valid_buf;
    DeviceBuf off_buf;
    DeviceBuf len_buf;
    if (rows > 0ULL) {
        const size_t valid_bytes = static_cast<size_t>(NumBitmaskWords(rows)) * sizeof(uint64_t);
        if (!valid_buf.Alloc(valid_bytes, &tracker)) return TQEX_GAGG_ERR_DEVICE_ALLOC;
        view_out.valid_bits = valid_buf.As<uint64_t>();
        if (out_dt == TQEX_TCR_VARCHAR) {
            if (!off_buf.Alloc(static_cast<size_t>(rows + 1ULL) * sizeof(uint32_t), &tracker) ||
                !len_buf.Alloc(static_cast<size_t>(rows) * sizeof(uint32_t), &tracker)) {
                return TQEX_GAGG_ERR_DEVICE_ALLOC;
            }
            uint64_t est_bytes = rows * 32ULL;
            for (uint32_t c = 0u; c < table->num_cols; ++c) {
                if (table->cols[c].dtype == TQEX_TCR_VARCHAR && table->cols[c].byte_count > est_bytes) {
                    est_bytes = table->cols[c].byte_count;
                }
            }
            if (!data_buf.Alloc(static_cast<size_t>(est_bytes), &tracker)) {
                return TQEX_GAGG_ERR_DEVICE_ALLOC;
            }
            view_out.data = data_buf.ptr;
            view_out.offsets = off_buf.As<uint32_t>();
            view_out.lengths = len_buf.As<uint32_t>();
            view_out.byte_count = est_bytes;
        } else {
            const size_t w = tqex_tcr::TcrDTypeByteWidth(static_cast<TqexTcrDType>(out_dt));
            if (w == 0u) return TQEX_GAGG_ERR_UNSUPPORTED;
            if (!data_buf.Alloc(static_cast<size_t>(rows) * w, &tracker)) {
                return TQEX_GAGG_ERR_DEVICE_ALLOC;
            }
            view_out.data = data_buf.ptr;
        }
    }

    const bool need_microtile =
        (prog->max_live_regs > TQEX_EXPR_MAX_REGISTERS) || ((prog->flags & 1u) != 0u) ||
        (out_dt == TQEX_TCR_I128);
    const int32_t erc =
        need_microtile
            ? tqex_expr_eval_microtile_v1(prog, table->cols, table->num_cols, nullptr, 0u,
                                          &view_out, device_id)
            : tqex_expr_eval_vm_v1(prog, table->cols, table->num_cols, nullptr, 0u, &view_out,
                                   device_id);
    if (erc != TQEX_EXPR_OK) return MapExprStatus(erc);

    if (data_buf.ptr) ctx.owned_expr_bufs.push_back(std::move(data_buf));
    if (valid_buf.ptr) ctx.owned_expr_bufs.push_back(std::move(valid_buf));
    if (off_buf.ptr) ctx.owned_expr_bufs.push_back(std::move(off_buf));
    if (len_buf.ptr) ctx.owned_expr_bufs.push_back(std::move(len_buf));
    return TQEX_GAGG_OK;
}

// Fast 2-kernel active-row compaction for selective global filter bitmasks (< 25% selectivity).
__global__ void CountBitmaskPopcntKernel(const uint64_t *bitmask, uint64_t num_words,
                                         uint64_t row_count, uint64_t *d_total) {
    __shared__ uint64_t s_sum[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    uint64_t acc = 0ULL;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t w = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; w < num_words;
         w += stride) {
        const uint64_t word = bitmask[w] & WordTailMask(w, num_words, row_count);
        acc += static_cast<uint64_t>(__popcll(static_cast<unsigned long long>(word)));
    }
    s_sum[tid] = acc;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) s_sum[tid] += s_sum[tid + s];
        __syncthreads();
    }
    if (tid == 0u && s_sum[0] != 0ULL) AtomicAddU64(d_total, s_sum[0]);
}

__global__ void CompactBitmaskRowsKernel(const uint64_t *bitmask, uint64_t num_words,
                                         uint64_t row_count, uint32_t *d_active_rows,
                                         uint32_t *d_cursor) {
    __shared__ uint32_t s_scan[kBlockThreads];
    __shared__ uint32_t s_tile_base;
    const uint32_t tid = threadIdx.x;
    uint64_t w_begin = 0ULL;
    uint64_t w_end = 0ULL;
    ComputeBlockRowChunk(num_words, w_begin, w_end);
    for (uint64_t base = w_begin; base < w_end; base += kBlockThreads) {
        const uint64_t w = base + tid;
        uint64_t word = 0ULL;
        uint32_t cnt = 0u;
        if (w < w_end) {
            word = bitmask[w] & WordTailMask(w, num_words, row_count);
            cnt = static_cast<uint32_t>(__popcll(static_cast<unsigned long long>(word)));
        }
        s_scan[tid] = cnt;
        __syncthreads();
        for (uint32_t off = 1u; off < kBlockThreads; off <<= 1u) {
            const uint32_t add = (tid >= off) ? s_scan[tid - off] : 0u;
            __syncthreads();
            s_scan[tid] += add;
            __syncthreads();
        }
        const uint32_t excl = s_scan[tid] - cnt;
        if (tid == kBlockThreads - 1u) {
            const uint32_t tile_total = s_scan[tid];
            s_tile_base = (tile_total != 0u) ? atomicAdd(d_cursor, tile_total) : 0u;
        }
        __syncthreads();
        if (word != 0ULL) {
            uint32_t out_pos = s_tile_base + excl;
            const uint32_t row_base = static_cast<uint32_t>(w << 6u);
            while (word != 0ULL) {
                const uint32_t bit =
                    static_cast<uint32_t>(__ffsll(static_cast<long long>(word)) - 1);
                d_active_rows[out_pos++] = row_base + bit;
                word &= (word - 1ULL);
            }
        }
        __syncthreads();
    }
}

// Strictly per-query ephemeral hash table over unique LocalDict entries of a
// COL_VARCHAR_NATIVE_COMP column (SMEM-tiled coalesced 16-byte loads, 100% bit-exact with
// FastHashBytes64Exact / FastVNativeRowHash64Dev).
__launch_bounds__(256)
__global__ void ComputeEphemeralLocalDictHashesKernel(
    tqex_gpu_store_internal::VNativeColView vn, const uint32_t *d_ld_seg_ids,
    const uint32_t *d_ld_prefix, uint32_t num_ld_segs, uint32_t total_entries,
    uint64_t *d_dict_h64) {
    constexpr uint32_t kSmemTileBytes = 8192u;
    alignas(16) __shared__ uint8_t s_bytes[kSmemTileBytes + 32u];
    __shared__ uint32_t s_off[kBlockThreads + 1u];
    __shared__ uint32_t s_stop;
    __shared__ uint32_t s_seg_li;

    uint64_t entry_begin = 0ULL;
    uint64_t entry_end = 0ULL;
    ComputeBlockRowChunk(static_cast<uint64_t>(total_entries), entry_begin, entry_end);
    const uint32_t tid = threadIdx.x;

    uint32_t cur_li = 0xFFFFFFFFu;
    uint32_t cur_base = 0u;
    uint32_t cur_end = 0u;
    uint32_t cur_num_entries = 0u;
    uint32_t cur_empty_code = 0xFFFFFFFFu;
    uint32_t cur_bytes_len = 0u;
    const uint32_t *cur_idx_buf = nullptr;
    const uint8_t *cur_seg_bytes = nullptr;

    uint64_t pos = entry_begin;
    while (pos < entry_end) {
        const uint32_t pos32 = static_cast<uint32_t>(pos);
        if (cur_li == 0xFFFFFFFFu || pos32 < cur_base || pos32 >= cur_end) {
            __syncthreads();
            if (tid == 0u) {
                uint32_t li = 0u;
                if (cur_li != 0xFFFFFFFFu && cur_li + 1u < num_ld_segs &&
                    pos32 >= cur_end && pos32 < d_ld_prefix[cur_li + 2u]) {
                    li = cur_li + 1u;
                } else {
                    uint32_t lo = 0u;
                    uint32_t hi = num_ld_segs;
                    while (lo + 1u < hi) {
                        const uint32_t mid = lo + ((hi - lo) >> 1u);
                        if (d_ld_prefix[mid] <= pos32) lo = mid;
                        else hi = mid;
                    }
                    li = lo;
                }
                s_seg_li = li;
            }
            __syncthreads();
            cur_li = s_seg_li;
            cur_base = d_ld_prefix[cur_li];
            cur_end = d_ld_prefix[cur_li + 1u];
            const auto &seg = vn.d_segs[d_ld_seg_ids[cur_li]];
            cur_num_entries = seg.num_entries;
            cur_empty_code = seg.empty_code;
            cur_bytes_len = seg.bytes_len;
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
                const auto sp = tqex_tl::VarcharNativeReadLocalDictEntry(
                    code, cur_num_entries, cur_empty_code, cur_bytes_len, cur_idx_buf,
                    cur_seg_bytes);
                d_dict_h64[pos32 + tid] = FastVNativeRowHash64Dev(sp, nullptr, nullptr);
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
                d_dict_h64[pos32] = 0x9E3779B97F4A7C15ULL;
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
                    const auto sp = tqex_tl::VarcharNativeReadLocalDictEntry(
                        code, cur_num_entries, cur_empty_code, cur_bytes_len, cur_idx_buf,
                        cur_seg_bytes);
                    d_dict_h64[pos32 + sub_lo] = FastVNativeRowHash64Dev(sp, nullptr, nullptr);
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
                if (code == 0u || code >= cur_num_entries) {
                    h = 0x9E3779B97F4A7C15ULL;
                } else if (code != cur_empty_code) {
                    const uint32_t prev_o = s_off[k];
                    const uint32_t end_o = s_off[k + 1u];
                    const uint32_t len = (end_o >= prev_o) ? (end_o - prev_o) : 0u;
                    if (len > 0u) {
                        const uint8_t *sp_smem = s_bytes + pad + (off_hi - end_o);
                        h = FastHashBytes64Exact(sp_smem, len);
                    }
                }
                d_dict_h64[pos32 + k] = h;
            }
            __syncthreads();
            sub_lo = sub_hi;
        }

        pos += static_cast<uint64_t>(batch);
    }
}

int32_t ResolveInputColumn(
    const TqexTcrColumnView &cv, uint64_t table_rows, int32_t device_id, GaggResolvedContext &ctx,
    std::vector<GaggFlexVarcharRef> &h_flex,
    std::vector<const tqex_gpu_store_internal::GpuVarcharNativeCompCol *> &h_vnative_ptrs,
    std::vector<uint8_t> &h_need_ephemeral_hash, bool need_ephemeral_hash, int32_t &flex_idx_out,
    GaggDeviceCol &col_out, bool *is_known_const_out = nullptr) {
    flex_idx_out = -1;
    if (is_known_const_out != nullptr) *is_known_const_out = false;
    if (cv.dtype < TQEX_TCR_I8 || cv.dtype > TQEX_TCR_I128) return TQEX_GAGG_ERR_UNSUPPORTED;

    if (cv.storage_kind == TQEX_TCR_STORAGE_FLAT) {
        col_out = MakeDeviceCol(cv);
        return TQEX_GAGG_OK;
    }

    if (cv.storage_kind == TQEX_TCR_STORAGE_FIXED_COMP_REF) {
        if (cv.dtype == TQEX_TCR_VARCHAR || cv.dtype == TQEX_TCR_I128) {
            return TQEX_GAGG_ERR_UNSUPPORTED;
        }
        if (table_rows == 0ULL) {
            col_out = GaggDeviceCol{};
            col_out.dtype = cv.dtype;
            col_out.row_count = 0ULL;
            return TQEX_GAGG_OK;
        }
        if (device_id != 0) return TQEX_GAGG_ERR_UNSUPPORTED;
        const uint64_t ref_rows = (cv.ref_table_rows != 0ULL) ? cv.ref_table_rows : table_rows;
        tqex_gpu_store::ColKey ck{cv.ref_table_hash, ref_rows, cv.ref_col_idx, 0u};
        auto entry = tqex_gpu_store_internal::Store().Find(ck);
        if (!entry) return TQEX_GAGG_ERR_INVALID_ARG;
        auto ff = tqex_gpu_store_internal::ResolveFixedColView(ck, entry, nullptr);
        if (!ff || !ff->d_data || ff->rows < table_rows) return TQEX_GAGG_ERR_INVALID_ARG;
        if (ff->width != 1u && ff->width != 2u && ff->width != 4u && ff->width != 8u) {
            return TQEX_GAGG_ERR_UNSUPPORTED;
        }
        if ((cv.dtype == TQEX_TCR_F32 && ff->width != 4u) ||
            (cv.dtype == TQEX_TCR_F64 && ff->width != 8u)) {
            return TQEX_GAGG_ERR_UNSUPPORTED;
        }
        if (is_known_const_out != nullptr && entry->fixed_comp != nullptr &&
            entry->fixed_comp->total_rows >= table_rows) {
            const auto &fc = *entry->fixed_comp;
            if (!fc.has_null && fc.has_minmax && fc.min_val == fc.max_val &&
                cv.dtype != TQEX_TCR_F32 && cv.dtype != TQEX_TCR_F64) {
                *is_known_const_out = true;
            } else if (fc.num_segs > 0u && fc.h_segs.size() == fc.num_segs) {
                bool all_const_val = true;
                bool all_const_null = true;
                const int64_t cv0 = fc.h_segs[0].const_val;
                for (const auto &seg : fc.h_segs) {
                    if (seg.encoding != tqex_gpu_store::TQEX_FIXED_SEG_CONST_VAL ||
                        seg.const_val != cv0 || seg.seg_has_null != 0u) {
                        all_const_val = false;
                    }
                    if (seg.encoding != tqex_gpu_store::TQEX_FIXED_SEG_CONST_ALL_NULL) {
                        all_const_null = false;
                    }
                }
                if (all_const_val || all_const_null) *is_known_const_out = true;
            }
        }
        ctx.pinned_store_refs.push_back(std::move(entry));
        ctx.pinned_store_refs.push_back(ff);

        col_out = GaggDeviceCol{};
        col_out.data = ff->d_data;
        col_out.valid_u8 = (ff->has_null && ff->d_valid != nullptr) ? ff->d_valid : nullptr;
        col_out.row_count = table_rows;
        col_out.dtype = cv.dtype;
        col_out.has_nulls = (col_out.valid_u8 != nullptr) ? 1u : 0u;
        col_out.valid_is_u8 = (col_out.valid_u8 != nullptr) ? 1u : 0u;
        col_out.fixed_width = ff->width;
        return TQEX_GAGG_OK;
    }

    if (cv.storage_kind == TQEX_TCR_STORAGE_VARCHAR_NATIVE_REF ||
        cv.storage_kind == TQEX_TCR_STORAGE_VARCHAR_DICT_REF) {
        if (cv.dtype != TQEX_TCR_VARCHAR) return TQEX_GAGG_ERR_UNSUPPORTED;
        if (table_rows == 0ULL) {
            col_out = GaggDeviceCol{};
            col_out.dtype = TQEX_TCR_VARCHAR;
            col_out.row_count = 0ULL;
            return TQEX_GAGG_OK;
        }
        if (device_id != 0) return TQEX_GAGG_ERR_UNSUPPORTED;
        const uint64_t ref_rows = (cv.ref_table_rows != 0ULL) ? cv.ref_table_rows : table_rows;
        tqex_gpu_store::ColKey ck{cv.ref_table_hash, ref_rows, cv.ref_col_idx, 0u};
        auto entry = tqex_gpu_store_internal::Store().Find(ck);
        if (!entry) return TQEX_GAGG_ERR_INVALID_ARG;
        const auto flex = tqex_gpu_store_internal::MakeFlexStrColDev(entry.get());
        if (flex.kind != 1 && flex.kind != 2) return TQEX_GAGG_ERR_UNSUPPORTED;

        bool has_nulls = false;
        uint64_t aux_meta = 0ULL;
        const tqex_gpu_store_internal::GpuVarcharNativeCompCol *vnative_ptr = nullptr;
        if (flex.kind == 1) {
            if (!entry->vnative || entry->vnative->total_rows < table_rows) {
                return TQEX_GAGG_ERR_INVALID_ARG;
            }
            vnative_ptr = entry->vnative.get();
            has_nulls = entry->vnative->has_null || (entry->vnative->null_rows > 0ULL);
            if (!has_nulls) {
                for (const auto &seg : entry->vnative->h_segs) {
                    if (seg.seg_has_null != 0u ||
                        seg.valid_kind != tqex_gpu_store::TQEX_VALID_ALL_VALID) {
                        has_nulls = true;
                        break;
                    }
                }
            }
        } else {
            if (!entry->vdict || entry->vdict->total_rows < table_rows) {
                return TQEX_GAGG_ERR_INVALID_ARG;
            }
            has_nulls = (entry->vdict->null_rows > 0ULL) || (cv.has_nulls != 0u);
            aux_meta = static_cast<uint64_t>(flex.dict_num_unique);
        }
        ctx.pinned_store_refs.push_back(std::move(entry));
        flex_idx_out = static_cast<int32_t>(h_flex.size());
        GaggFlexVarcharRef fref{};
        fref.flex = flex;
        h_flex.push_back(fref);
        h_vnative_ptrs.push_back(vnative_ptr);
        h_need_ephemeral_hash.push_back(need_ephemeral_hash ? 1u : 0u);

        col_out = GaggDeviceCol{};
        col_out.row_count = table_rows;
        col_out.byte_count = aux_meta;
        col_out.dtype = TQEX_TCR_VARCHAR;
        col_out.has_nulls = has_nulls ? 1u : 0u;
        col_out.is_flex_varchar = static_cast<uint8_t>(flex.kind);
        return TQEX_GAGG_OK;
    }

    return TQEX_GAGG_ERR_UNSUPPORTED;
}

int32_t ValidateAndResolvePlan(const TqexTcrTableDesc *table, const TqexGroupAggPlanDesc *plan,
                               const TqexGroupAggResultDesc *result, int32_t device_id,
                               GaggResolvedContext &ctx, ScratchBudgetTracker &tracker) {
    if (!table || !plan || !result) return TQEX_GAGG_ERR_INVALID_ARG;
    if (plan->num_keys > TQEX_GROUPED_AGG_MAX_KEYS || plan->num_aggs == 0u ||
        plan->num_aggs > TQEX_GROUPED_AGG_MAX_AGGS) {
        return TQEX_GAGG_ERR_INVALID_ARG;
    }
    if (plan->num_keys > 0u && !plan->keys) return TQEX_GAGG_ERR_INVALID_ARG;
    if (!plan->aggs || !result->out_agg_cols) return TQEX_GAGG_ERR_INVALID_ARG;
    if (table->num_cols > 0u && !table->cols) return TQEX_GAGG_ERR_INVALID_ARG;
    if (table->row_count >= static_cast<uint64_t>(kEmptyRowId)) return TQEX_GAGG_ERR_OVERFLOW;
    if (plan->variant_hint < TQEX_GAGG_VARIANT_AUTO ||
        plan->variant_hint > TQEX_GAGG_VARIANT_A8_UNORDERED_LIMIT) {
        return TQEX_GAGG_ERR_INVALID_ARG;
    }

    // Mandatory fail-closed non-binary collation guard (checked before any GPU work).
    for (uint32_t k = 0u; k < plan->num_keys; ++k) {
        if (plan->keys[k].collation_is_non_binary != 0u) return TQEX_GAGG_ERR_NON_BINARY_COLLATION;
        if (plan->keys[k].is_expr != 0u && plan->keys[k].expr_program_or_null != nullptr &&
            plan->keys[k].expr_program_or_null->collation_is_non_binary != 0u) {
            return TQEX_GAGG_ERR_NON_BINARY_COLLATION;
        }
    }
    for (uint32_t a = 0u; a < plan->num_aggs; ++a) {
        if (plan->aggs[a].collation_is_non_binary != 0u) return TQEX_GAGG_ERR_NON_BINARY_COLLATION;
        if (plan->aggs[a].has_expr_input != 0u && plan->aggs[a].expr_input_or_null != nullptr &&
            plan->aggs[a].expr_input_or_null->collation_is_non_binary != 0u) {
            return TQEX_GAGG_ERR_NON_BINARY_COLLATION;
        }
    }

    if (const int32_t drc = ValidateDevice(device_id); drc != TQEX_GAGG_OK) return drc;

    ctx.row_count = table->row_count;
    ctx.d_active_rows = nullptr;
    ctx.active_row_count = table->row_count;
    ctx.global_filter_all_false = false;
    ctx.keys.num_keys = plan->num_keys;
    ctx.aggs.num_aggs = plan->num_aggs;
    ctx.aggs.global_filter = plan->d_global_filter_bitmask_or_null;

    std::vector<GaggFlexVarcharRef> h_flex;
    std::vector<const tqex_gpu_store_internal::GpuVarcharNativeCompCol *> h_vnative_ptrs;
    std::vector<uint8_t> h_need_ephemeral_hash;
    int32_t key_flex_idx[TQEX_GROUPED_AGG_MAX_KEYS];
    int32_t agg_flex_idx[TQEX_GROUPED_AGG_MAX_AGGS];
    for (uint32_t i = 0u; i < TQEX_GROUPED_AGG_MAX_KEYS; ++i) key_flex_idx[i] = -1;
    for (uint32_t i = 0u; i < TQEX_GROUPED_AGG_MAX_AGGS; ++i) agg_flex_idx[i] = -1;

    // Resolve keys (evaluating ExprPrograms & Store() lookups strictly BEFORE acquiring ExecSlotLease).
    for (uint32_t k = 0u; k < plan->num_keys; ++k) {
        const TqexGroupKeySpec &ks = plan->keys[k];
        if (ks.is_expr != 0u) {
            const int32_t rc = EvalExprToTempView(ks.expr_program_or_null, table, device_id, ctx,
                                                  tracker, ctx.key_views[k]);
            if (rc != TQEX_GAGG_OK) return rc;
            ctx.keys.cols[k] = MakeDeviceCol(ctx.key_views[k]);
        } else {
            if (ks.col_idx >= table->num_cols) return TQEX_GAGG_ERR_INVALID_ARG;
            const TqexTcrColumnView &cv = table->cols[ks.col_idx];
            ctx.key_views[k] = cv;
            const int32_t rc = ResolveInputColumn(
                cv, ctx.row_count, device_id, ctx, h_flex, h_vnative_ptrs, h_need_ephemeral_hash,
                /*need_ephemeral_hash=*/true, key_flex_idx[k], ctx.keys.cols[k],
                &ctx.key_is_known_const[k]);
            if (rc != TQEX_GAGG_OK) return rc;
            if (key_flex_idx[k] >= 0) {
                ctx.key_host_vnative[k] = h_vnative_ptrs[static_cast<size_t>(key_flex_idx[k])];
            }
        }
    }

    // Resolve aggregates & optional ExprProgram inputs.
    for (uint32_t a = 0u; a < plan->num_aggs; ++a) {
        const TqexGroupAggSpec &as = plan->aggs[a];
        if (as.agg_op < TQEX_GAGG_OP_COUNT_STAR || as.agg_op > TQEX_GAGG_OP_STDDEV_POP) {
            return TQEX_GAGG_ERR_INVALID_ARG;
        }
        GaggAggDesc &ad = ctx.aggs.aggs[a];
        ad = GaggAggDesc{};
        ad.agg_op = as.agg_op;
        ad.distinct_tier_hint = as.distinct_tier_hint;
        ad.has_filter = (as.has_filter_mask != 0u && as.d_filter_bitmask_or_null != nullptr) ? 1u : 0u;
        ad.filter_bits = ad.has_filter ? as.d_filter_bitmask_or_null : nullptr;

        if (as.agg_op != TQEX_GAGG_OP_COUNT_STAR) {
            if (as.has_expr_input != 0u) {
                const int32_t rc = EvalExprToTempView(as.expr_input_or_null, table, device_id, ctx,
                                                      tracker, ctx.agg_views[a]);
                if (rc != TQEX_GAGG_OK) return rc;
                ad.val_col = MakeDeviceCol(ctx.agg_views[a]);
            } else {
                if (as.value_col_idx >= table->num_cols) return TQEX_GAGG_ERR_INVALID_ARG;
                const TqexTcrColumnView &cv = table->cols[as.value_col_idx];
                ctx.agg_views[a] = cv;
                const bool need_hash = (as.agg_op == TQEX_GAGG_OP_COUNT_DISTINCT);
                const int32_t rc = ResolveInputColumn(
                    cv, ctx.row_count, device_id, ctx, h_flex, h_vnative_ptrs,
                    h_need_ephemeral_hash, need_hash, agg_flex_idx[a], ad.val_col);
                if (rc != TQEX_GAGG_OK) return rc;
                if (agg_flex_idx[a] >= 0) {
                    ad.host_vnative = h_vnative_ptrs[static_cast<size_t>(agg_flex_idx[a])];
                }
            }
            if (as.agg_op == TQEX_GAGG_OP_SUM_I128 || as.agg_op == TQEX_GAGG_OP_SUM_F64 ||
                as.agg_op == TQEX_GAGG_OP_AVG || IsVarOrStdOp(as.agg_op)) {
                if (ad.val_col.dtype == TQEX_TCR_VARCHAR) return TQEX_GAGG_ERR_UNSUPPORTED;
            }
            if (as.agg_op == TQEX_GAGG_OP_AVG &&
                (IsIntegerDType(ad.val_col.dtype) || ad.val_col.dtype == TQEX_TCR_I128 ||
                 ad.val_col.dtype == TQEX_TCR_BOOL)) {
                ad.is_int_avg = 1u;
            }
        }
        if (IsVarOrStdOp(as.agg_op)) ctx.has_any_var = true;
        if (as.agg_op == TQEX_GAGG_OP_COUNT_DISTINCT) ctx.has_any_distinct = true;
    }

    // Internal active-row compaction for selective global filters (< 25% selectivity):
    // counts passing rows in ~0.05 ms and compacts row IDs so all downstream variants run on
    // active_count threads and skip full-dictionary hashing when active_count is small.
    uint64_t effective_active_rows = ctx.row_count;
    if (plan->d_global_filter_bitmask_or_null != nullptr && ctx.row_count >= 262144ULL) {
        const uint64_t num_words = NumBitmaskWords(ctx.row_count);
        DeviceBuf d_pop_cnt;
        if (d_pop_cnt.Alloc(sizeof(uint64_t), &tracker) &&
            !HipFail(hipMemsetAsync(d_pop_cnt.ptr, 0, sizeof(uint64_t), nullptr))) {
            const uint32_t pgrid =
                std::min<uint32_t>(1024u, std::max<uint32_t>(1u, GridBlocksFor(num_words)));
            CountBitmaskPopcntKernel<<<pgrid, kBlockThreads, 0, nullptr>>>(
                plan->d_global_filter_bitmask_or_null, num_words, ctx.row_count,
                d_pop_cnt.As<uint64_t>());
            uint64_t h_pop = 0ULL;
            if (!HipFail(hipGetLastError()) &&
                !HipFail(hipMemcpy(&h_pop, d_pop_cnt.ptr, sizeof(uint64_t),
                                   hipMemcpyDeviceToHost))) {
                effective_active_rows = h_pop;
                if (h_pop == 0ULL) {
                    ctx.global_filter_all_false = true;
                    ctx.active_row_count = 0ULL;
                } else if (h_pop * 4ULL < ctx.row_count) {
                    const size_t act_bytes = static_cast<size_t>(h_pop) * sizeof(uint32_t);
                    if (tracker.CanReserve(static_cast<uint64_t>(AlignUp(act_bytes)) + 4096ULL)) {
                        DeviceBuf d_act;
                        DeviceBuf d_cur;
                        if (d_act.Alloc(act_bytes, &tracker) &&
                            d_cur.Alloc(sizeof(uint32_t), &tracker) &&
                            !HipFail(hipMemsetAsync(d_cur.ptr, 0, sizeof(uint32_t), nullptr))) {
                            const uint32_t cgrid = std::min<uint32_t>(
                                1024u, std::max<uint32_t>(1u, GridBlocksFor(num_words)));
                            CompactBitmaskRowsKernel<<<cgrid, kBlockThreads, 0, nullptr>>>(
                                plan->d_global_filter_bitmask_or_null, num_words, ctx.row_count,
                                d_act.As<uint32_t>(), d_cur.As<uint32_t>());
                            uint32_t h_written = 0u;
                            if (!HipFail(hipGetLastError()) &&
                                !HipFail(hipMemcpy(&h_written, d_cur.ptr, sizeof(uint32_t),
                                                   hipMemcpyDeviceToHost)) &&
                                static_cast<uint64_t>(h_written) == h_pop) {
                                ctx.d_active_rows = d_act.As<uint32_t>();
                                ctx.active_row_count = h_pop;
                                ctx.aggs.global_filter = nullptr;
                                ctx.owned_expr_bufs.push_back(std::move(d_act));
                            }
                        }
                    }
                }
            }
        }
    }

    if (!h_flex.empty()) {
        // Build strictly per-query ephemeral LocalDict entry hashes for hashed native VARCHAR
        // columns (owned by ctx.owned_expr_bufs, destroyed automatically at query exit).
        uint64_t max_eph_bytes = 256ULL << 20;
        if (tracker.budget_bytes > 0ULL) {
            max_eph_bytes = tracker.budget_bytes / 8ULL;
        } else {
            size_t free_b = 0u;
            size_t total_b = 0u;
            if (!HipFail(hipMemGetInfo(&free_b, &total_b)) && free_b > 0u) {
                max_eph_bytes = std::min<uint64_t>(512ULL << 20, static_cast<uint64_t>(free_b) / 8ULL);
            }
        }
        std::vector<const uint32_t *> h_eph_ld_prefix(h_flex.size(), nullptr);
        std::vector<const uint32_t *> h_eph_ld_seg_ids(h_flex.size(), nullptr);
        std::vector<uint64_t *> h_eph_dict_h64_mut(h_flex.size(), nullptr);
        std::vector<uint32_t> h_eph_num_ld_segs(h_flex.size(), 0u);
        std::vector<uint32_t> h_eph_total_entries(h_flex.size(), 0u);
        std::vector<uint8_t> h_eph_deferred(h_flex.size(), 0u);
        bool any_eph_kernel_launched = false;

        // Detect when A7 Stage -1 (weighted LocalDict-entry Top-K) is eligible so we can fuse
        // SMEM-tiled dictionary hashing directly into Pass 1 and skip the standalone hash kernel.
        int32_t defer_ld_fi = -1;
        {
            const bool will_run_a7 =
                (plan->variant_hint == TQEX_GAGG_VARIANT_A7_BLOOM_TOPK) ||
                (plan->variant_hint == TQEX_GAGG_VARIANT_AUTO && plan->num_keys > 0u &&
                 plan->has_limit != 0u && plan->order_by_agg_idx != UINT32_MAX);
            bool all_unfiltered_cstar = (plan->num_aggs > 0u);
            for (uint32_t a = 0u; a < plan->num_aggs; ++a) {
                if (plan->aggs[a].agg_op != TQEX_GAGG_OP_COUNT_STAR ||
                    plan->aggs[a].has_filter_mask != 0u) {
                    all_unfiltered_cstar = false;
                    break;
                }
            }
            const bool limit_sum_safe =
                (plan->has_limit != 0u) &&
                (plan->limit_k <= std::numeric_limits<uint64_t>::max() - plan->offset_m);
            const uint64_t needed_window = limit_sum_safe ? (plan->limit_k + plan->offset_m) : 0ULL;
            if (will_run_a7 && all_unfiltered_cstar &&
                plan->d_global_filter_bitmask_or_null == nullptr &&
                ctx.aggs.global_filter == nullptr && ctx.d_active_rows == nullptr &&
                ctx.active_row_count == ctx.row_count && limit_sum_safe &&
                needed_window >= 1ULL && needed_window <= 2048ULL && plan->order_desc != 0u &&
                ctx.row_count >= 262144ULL &&
                (plan->vram_budget_bytes == 0ULL || plan->vram_budget_bytes >= (64ULL << 20))) {
                int32_t k_ld_cand = -1;
                bool ok = (plan->num_keys >= 1u);
                for (uint32_t k = 0u; k < plan->num_keys && ok; ++k) {
                    if (key_flex_idx[k] >= 0 &&
                        h_flex[static_cast<size_t>(key_flex_idx[k])].flex.kind == 1) {
                        if (k_ld_cand >= 0) {
                            ok = false;
                        } else {
                            k_ld_cand = static_cast<int32_t>(k);
                        }
                    } else {
                        const GaggDeviceCol &col = ctx.keys.cols[k];
                        const bool can_check_const =
                            ctx.key_is_known_const[k] ||
                            (col.is_flex_varchar == 0u &&
                             ((col.data != nullptr && IsFixed64EncodableDType(col.dtype)) ||
                              col.dtype == TQEX_TCR_VARCHAR));
                        if (!can_check_const) ok = false;
                    }
                }
                if (ok && k_ld_cand >= 0) {
                    defer_ld_fi = key_flex_idx[static_cast<size_t>(k_ld_cand)];
                }
            }
        }

        for (size_t fi = 0u; fi < h_flex.size(); ++fi) {
            if (ctx.global_filter_all_false) break;
            if (h_flex[fi].flex.kind != 1 || h_need_ephemeral_hash[fi] == 0u) continue;
            const auto *vn = h_vnative_ptrs[fi];
            if (!vn || vn->num_segs == 0u || vn->h_segs.size() != vn->num_segs ||
                ctx.row_count == 0ULL) {
                continue;
            }
            // Skip ephemeral LocalDict hashing if this column is ONLY used by an ungrouped,
            // unfiltered all-LocalDict COUNT(DISTINCT) handled directly over weighted dict entries.
            if (plan->num_keys == 0u && plan->d_global_filter_bitmask_or_null == nullptr &&
                vn->d_local_weights != nullptr && vn->total_rows == ctx.row_count) {
                bool only_direct_ld_distinct = true;
                for (uint32_t a = 0u; a < plan->num_aggs; ++a) {
                    if (agg_flex_idx[a] == static_cast<int32_t>(fi)) {
                        const TqexGroupAggSpec &as = plan->aggs[a];
                        if (as.agg_op != TQEX_GAGG_OP_COUNT_DISTINCT || as.has_filter_mask != 0u ||
                            as.distinct_tier_hint == TQEX_GAGG_DISTINCT_SORT_DEDUP) {
                            only_direct_ld_distinct = false;
                            break;
                        }
                    }
                }
                if (only_direct_ld_distinct) {
                    bool all_ld = true;
                    for (uint32_t s = 0u; s < vn->num_segs; ++s) {
                        if (vn->h_segs[s].encoding != tqex_gpu_store::TQEX_VNATIVE_SEG_LOCAL_DICT) {
                            all_ld = false;
                            break;
                        }
                    }
                    if (all_ld) continue;
                }
            }
            bool reused = false;
            for (size_t prev = 0u; prev < fi; ++prev) {
                if (h_vnative_ptrs[prev] == vn && h_flex[prev].d_ephemeral_dict_h64 != nullptr) {
                    h_flex[fi].d_ephemeral_dict_h64 = h_flex[prev].d_ephemeral_dict_h64;
                    h_flex[fi].d_ephemeral_seg_dict_base = h_flex[prev].d_ephemeral_seg_dict_base;
                    h_flex[fi].ephemeral_num_segs = h_flex[prev].ephemeral_num_segs;
                    h_eph_ld_prefix[fi] = h_eph_ld_prefix[prev];
                    h_eph_ld_seg_ids[fi] = h_eph_ld_seg_ids[prev];
                    h_eph_dict_h64_mut[fi] = h_eph_dict_h64_mut[prev];
                    h_eph_num_ld_segs[fi] = h_eph_num_ld_segs[prev];
                    h_eph_total_entries[fi] = h_eph_total_entries[prev];
                    h_eph_deferred[fi] = h_eph_deferred[prev];
                    reused = true;
                    break;
                }
            }
            if (reused) continue;

            std::vector<uint32_t> h_seg_meta(vn->num_segs, 0xFFFFFFFFu);
            std::vector<uint32_t> h_ld_seg_ids;
            std::vector<uint32_t> h_ld_prefix;
            h_ld_seg_ids.reserve(vn->num_segs);
            h_ld_prefix.reserve(static_cast<size_t>(vn->num_segs) + 1u);
            h_ld_prefix.push_back(0u);
            uint64_t total_entries = 0ULL;
            uint64_t sum_ld_rows = 0ULL;
            uint32_t local_dict_segs = 0u;
            for (uint32_t s = 0u; s < vn->num_segs; ++s) {
                const auto &seg = vn->h_segs[s];
                if (seg.encoding == tqex_gpu_store::TQEX_VNATIVE_SEG_LOCAL_DICT &&
                    seg.num_entries > 0u) {
                    if (total_entries > 0x7FFFFFFFULL - static_cast<uint64_t>(seg.num_entries)) {
                        total_entries = 0ULL;
                        local_dict_segs = 0u;
                        break;
                    }
                    h_seg_meta[s] = static_cast<uint32_t>(total_entries);
                    h_ld_seg_ids.push_back(s);
                    total_entries += static_cast<uint64_t>(seg.num_entries);
                    sum_ld_rows += static_cast<uint64_t>(seg.row_count);
                    h_ld_prefix.push_back(static_cast<uint32_t>(total_entries));
                    ++local_dict_segs;
                }
            }
            // Skip hashing all LocalDict entries when active surviving rows < total_entries / 2:
            // hashing only the surviving active rows directly is much faster!
            if (local_dict_segs == 0u || total_entries == 0ULL ||
                total_entries > 67108864ULL || total_entries > ctx.row_count ||
                effective_active_rows * 2ULL < total_entries) {
                continue;
            }
            h_seg_meta.insert(h_seg_meta.end(), h_ld_seg_ids.begin(), h_ld_seg_ids.end());
            h_seg_meta.insert(h_seg_meta.end(), h_ld_prefix.begin(), h_ld_prefix.end());
            const size_t seg_meta_bytes = h_seg_meta.size() * sizeof(uint32_t);
            const size_t hash_bytes = static_cast<size_t>(total_entries) * sizeof(uint64_t);
            const uint64_t need_bytes =
                static_cast<uint64_t>(AlignUp(seg_meta_bytes) + AlignUp(hash_bytes));
            if (need_bytes > max_eph_bytes || !tracker.CanReserve(need_bytes)) continue;

            DeviceBuf d_seg_base_buf;
            DeviceBuf d_dict_h64_buf;
            if (!d_seg_base_buf.Alloc(seg_meta_bytes, &tracker) ||
                !d_dict_h64_buf.Alloc(hash_bytes, &tracker)) {
                continue;
            }
            if (HipFail(hipMemcpy(d_seg_base_buf.ptr, h_seg_meta.data(), seg_meta_bytes,
                                  hipMemcpyHostToDevice))) {
                continue;
            }
            const uint32_t *d_ld_seg_ids = d_seg_base_buf.As<uint32_t>() + vn->num_segs;
            const uint32_t *d_ld_prefix = d_ld_seg_ids + local_dict_segs;
            const bool defer_hash =
                (defer_ld_fi >= 0 && static_cast<int32_t>(fi) == defer_ld_fi &&
                 vn->d_local_weights != nullptr && vn->total_rows == ctx.row_count &&
                 local_dict_segs == vn->num_segs && sum_ld_rows == vn->total_rows &&
                 total_entries < ctx.row_count);
            if (!defer_hash) {
                const uint32_t sgrid = std::min<uint32_t>(
                    kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(total_entries)));
                ComputeEphemeralLocalDictHashesKernel<<<sgrid, kBlockThreads, 0, nullptr>>>(
                    h_flex[fi].flex.vn, d_ld_seg_ids, d_ld_prefix, local_dict_segs,
                    static_cast<uint32_t>(total_entries), d_dict_h64_buf.As<uint64_t>());
                if (HipFail(hipGetLastError())) continue;
                any_eph_kernel_launched = true;
            }

            h_flex[fi].d_ephemeral_dict_h64 = d_dict_h64_buf.As<uint64_t>();
            h_flex[fi].d_ephemeral_seg_dict_base = d_seg_base_buf.As<uint32_t>();
            h_flex[fi].ephemeral_num_segs = vn->num_segs;
            h_eph_ld_prefix[fi] = d_ld_prefix;
            h_eph_ld_seg_ids[fi] = d_ld_seg_ids;
            h_eph_dict_h64_mut[fi] = d_dict_h64_buf.As<uint64_t>();
            h_eph_num_ld_segs[fi] = local_dict_segs;
            h_eph_total_entries[fi] = static_cast<uint32_t>(total_entries);
            h_eph_deferred[fi] = defer_hash ? 1u : 0u;
            ctx.owned_expr_bufs.push_back(std::move(d_seg_base_buf));
            ctx.owned_expr_bufs.push_back(std::move(d_dict_h64_buf));
        }

        DeviceBuf flex_buf;
        const size_t nbytes = h_flex.size() * sizeof(GaggFlexVarcharRef);
        if (!flex_buf.Alloc(nbytes, &tracker)) return TQEX_GAGG_ERR_DEVICE_ALLOC;
        if (HipFail(hipMemcpy(flex_buf.ptr, h_flex.data(), nbytes, hipMemcpyHostToDevice)) ||
            (any_eph_kernel_launched && HipFail(hipStreamSynchronize(nullptr)))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        const auto *d_base = flex_buf.As<GaggFlexVarcharRef>();
        for (uint32_t k = 0u; k < plan->num_keys; ++k) {
            if (key_flex_idx[k] >= 0) {
                const size_t fi = static_cast<size_t>(key_flex_idx[k]);
                ctx.keys.cols[k].d_flex = d_base + fi;
                ctx.key_ephemeral_dict_h64[k] = h_flex[fi].d_ephemeral_dict_h64;
                ctx.key_ephemeral_dict_h64_mut[k] = h_eph_dict_h64_mut[fi];
                ctx.key_ephemeral_ld_seg_ids[k] = h_eph_ld_seg_ids[fi];
                ctx.key_ephemeral_ld_prefix[k] = h_eph_ld_prefix[fi];
                ctx.key_ephemeral_num_ld_segs[k] = h_eph_num_ld_segs[fi];
                ctx.key_ephemeral_total_entries[k] = h_eph_total_entries[fi];
                ctx.key_ephemeral_hashes_deferred[k] = (h_eph_deferred[fi] != 0u);
            }
        }
        for (uint32_t a = 0u; a < plan->num_aggs; ++a) {
            if (agg_flex_idx[a] >= 0) ctx.aggs.aggs[a].val_col.d_flex = d_base + agg_flex_idx[a];
        }
        ctx.owned_expr_bufs.push_back(std::move(flex_buf));
    }

    return TQEX_GAGG_OK;
}

int32_t RunA0Ungrouped(const GaggResolvedContext &ctx, TqexGroupAggResultDesc *result,
                       int32_t device_id, ScratchBudgetTracker &tracker) {
    if (result->capacity_groups < 1ULL) {
        result->out_num_groups = 1ULL;
        return TQEX_GAGG_ERR_BUFFER_TOO_SMALL;
    }

    DefaultStreamFence fence;
    const uint64_t eff_rows = ctx.active_row_count;
    const size_t soa_bytes = EstimateAggSoaBytes(ctx.aggs, 1ULL, /*alloc_welford=*/true);
    const uint32_t max_a0_blocks = (eff_rows >= 1000000ULL) ? 1024u : 256u;
    const uint32_t nblocks =
        (eff_rows > 0ULL)
            ? std::min<uint32_t>(max_a0_blocks, std::max<uint32_t>(1u, GridBlocksFor(eff_rows)))
            : 1u;
    const size_t part_bytes = AlignUp(static_cast<size_t>(nblocks) * sizeof(GaggPartialAggState));
    const size_t need_dev = soa_bytes + part_bytes + kScratchAlign * 4u;

    auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::FAST, need_dev,
                                                   device_id);
    if (!sc || !sc.Ensure(need_dev, 4096u, device_id)) return TQEX_GAGG_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    tracker.RecordUsed(tracker.current_bytes + need_dev);

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    AggSoaSet soa{};
    if (!AllocAndInitAggSoa(ctx.aggs, 1ULL, ba, stream, soa, /*alloc_welford=*/true)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }
    auto *d_part = ba.Alloc<GaggPartialAggState>(nblocks);
    auto *d_overflow = ba.Alloc<uint32_t>(1u);
    auto *d_rep = ba.Alloc<uint32_t>(1u);
    if (!d_part || !d_overflow || !d_rep) return TQEX_GAGG_ERR_DEVICE_ALLOC;
    if (HipFail(hipMemsetAsync(d_overflow, 0, sizeof(uint32_t), stream)) ||
        HipFail(hipMemsetAsync(d_rep, 0xFF, sizeof(uint32_t), stream))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }

    if (eff_rows > 0ULL) {
        for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
            const GaggAggDesc &ad = ctx.aggs.aggs[a];
            if (ad.agg_op == TQEX_GAGG_OP_COUNT_DISTINCT) {
                const int32_t drc = ComputeCountDistinctForGroups(
                    stream, sc.h_meta(), ad, ctx.aggs.global_filter, ctx.d_active_rows, nullptr,
                    eff_rows, 1ULL, soa.ptrs[a].u64_a, tracker);
                if (drc != TQEX_GAGG_OK) return drc;
                continue;
            }
            A0BlockReduceKernel<<<nblocks, kBlockThreads, 0, stream>>>(
                ad, ctx.aggs.global_filter, ctx.d_active_rows, eff_rows, d_part, d_overflow);
            if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            A0FinalReduceToSoaKernel<<<1u, kBlockThreads, 0, stream>>>(
                ad, d_part, nblocks, soa.ptrs[a], d_overflow);
            if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
    }

    uint32_t h_ovf = 0u;
    if (HipFail(hipMemcpyAsync(sc.h_meta(), d_overflow, sizeof(uint32_t), hipMemcpyDeviceToHost,
                               stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
    std::memcpy(&h_ovf, sc.h_meta(), sizeof(uint32_t));
    if (h_ovf != 0u) return TQEX_GAGG_ERR_OVERFLOW;

    const int32_t mrc = MaterializeFinalOutputs(stream, sc.h_meta(), ctx, 1ULL, d_rep, soa, nullptr,
                                                /*use_welford_soa=*/true, result, tracker);
    if (mrc != TQEX_GAGG_OK) return mrc;
    result->executed_variant = TQEX_GAGG_VARIANT_A0_TREE_RLE;
    result->spill_triggered = 0u;
    result->partitions_processed = 0u;
    return TQEX_GAGG_OK;
}

int32_t RunDenseDirectSlotPath(const GaggResolvedContext &ctx, const TqexGroupAggPlanDesc *plan,
                               TqexGroupAggResultDesc *result, int32_t device_id,
                               ScratchBudgetTracker &tracker, uint32_t max_domain,
                               int32_t variant_tag, bool use_smem_replicated) {
    const uint64_t eff_rows = ctx.active_row_count;
    if (eff_rows == 0ULL) {
        DefaultStreamFence fence;
        auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::FAST, 4096u,
                                                       device_id);
        if (!sc) return TQEX_GAGG_ERR_DEVICE_ALLOC;
        if (!fence.Wait(sc.stream())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        return FinalizeEmptyResult(sc.stream(), ctx, variant_tag, result);
    }

    if (ctx.keys.num_keys != 1u ||
        (!IsIntegerDType(ctx.keys.cols[0].dtype) && ctx.keys.cols[0].dtype != TQEX_TCR_BOOL)) {
        return RunA4GlobalHash(ctx, plan, result, device_id, tracker);
    }

    DefaultStreamFence fence;
    const size_t est_slots = static_cast<size_t>(max_domain) + 1u;
    const size_t soa_bytes = EstimateAggSoaBytes(ctx.aggs, est_slots, /*alloc_welford=*/false);
    const size_t need_dev = soa_bytes + AlignUp(est_slots * sizeof(uint32_t) * 3u) + 4096u;
    auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::FAST, need_dev,
                                                   device_id);
    if (!sc || !sc.Ensure(need_dev, AlignUp(est_slots * sizeof(uint32_t) * 2u + 256u, 64u), device_id)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    tracker.RecordUsed(tracker.current_bytes + need_dev);

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    auto *d_min = ba.Alloc<uint64_t>(1u);
    auto *d_max = ba.Alloc<uint64_t>(1u);
    auto *d_flags = ba.Alloc<uint32_t>(2u);
    if (!d_min || !d_max || !d_flags) return TQEX_GAGG_ERR_DEVICE_ALLOC;
    if (HipFail(hipMemsetAsync(d_min, 0xFF, sizeof(uint64_t), stream)) ||
        HipFail(hipMemsetAsync(d_max, 0x00, sizeof(uint64_t), stream)) ||
        HipFail(hipMemsetAsync(d_flags, 0x00, sizeof(uint32_t) * 2u, stream))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }

    const uint32_t grid = std::min<uint32_t>(256u, std::max<uint32_t>(1u, GridBlocksFor(eff_rows)));
    FindIntKeyDomainKernel<<<grid, kBlockThreads, 0, stream>>>(
        ctx.keys.cols[0], ctx.aggs.global_filter, ctx.d_active_rows, eff_rows, d_min, d_max,
        &d_flags[0], &d_flags[1]);
    if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;

    struct DomainHost {
        uint64_t min_ord;
        uint64_t max_ord;
        uint32_t has_valid;
        uint32_t has_null;
    };
    auto *h_dom = reinterpret_cast<DomainHost *>(sc.h_meta());
    if (HipFail(hipMemcpyAsync(&h_dom->min_ord, d_min, sizeof(uint64_t), hipMemcpyDeviceToHost,
                               stream)) ||
        HipFail(hipMemcpyAsync(&h_dom->max_ord, d_max, sizeof(uint64_t), hipMemcpyDeviceToHost,
                               stream)) ||
        HipFail(hipMemcpyAsync(&h_dom->has_valid, d_flags, sizeof(uint32_t) * 2u,
                               hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }

    if (h_dom->has_valid == 0u && h_dom->has_null == 0u) {
        return FinalizeEmptyResult(stream, ctx, variant_tag, result);
    }
    const uint64_t diff = (h_dom->has_valid != 0u) ? (h_dom->max_ord - h_dom->min_ord) : 0ULL;
    if (h_dom->has_valid != 0u && diff >= static_cast<uint64_t>(max_domain)) {
        sc.Release();
        return RunA4GlobalHash(ctx, plan, result, device_id, tracker);
    }
    const uint64_t span = (h_dom->has_valid != 0u) ? (diff + 1ULL) : 0ULL;

    const uint32_t domain_size = static_cast<uint32_t>(span);
    const uint32_t num_slots = domain_size + 1u;
    AggSoaSet soa{};
    if (!AllocAndInitAggSoa(ctx.aggs, num_slots, ba, stream, soa, /*alloc_welford=*/false)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }
    auto *d_slot_rep = ba.Alloc<uint32_t>(num_slots);
    auto *d_slot_to_gid = ba.Alloc<uint32_t>(num_slots);
    auto *d_selected_slots = ba.Alloc<uint32_t>(num_slots);
    auto *d_rep_compact = ba.Alloc<uint32_t>(num_slots);
    if (!d_slot_rep || !d_slot_to_gid || !d_selected_slots || !d_rep_compact) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }
    if (HipFail(hipMemsetAsync(d_slot_rep, 0xFF, num_slots * sizeof(uint32_t), stream))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }

    const bool pure_a1_cstar =
        use_smem_replicated && domain_size <= kA1MaxDomain && ctx.aggs.num_aggs == 1u &&
        ctx.aggs.aggs[0].agg_op == TQEX_GAGG_OP_COUNT_STAR && ctx.aggs.aggs[0].has_filter == 0u;
    if (pure_a1_cstar) {
        A1DenseSmemCountAndSlotKernel<<<grid, kBlockThreads, 0, stream>>>(
            ctx.keys.cols[0], ctx.aggs, ctx.d_active_rows, eff_rows, h_dom->min_ord, domain_size,
            d_slot_rep, soa);
    } else {
        DenseDirectSlotAggKernel<<<grid, kBlockThreads, 0, stream>>>(
            ctx.keys.cols[0], ctx.aggs, ctx.d_active_rows, eff_rows, h_dom->min_ord, domain_size,
            d_slot_rep, soa);
    }
    if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;

    if (ctx.has_any_var) {
        DenseVariancePass2Kernel<<<grid, kBlockThreads, 0, stream>>>(
            ctx.keys.cols[0], ctx.aggs, ctx.d_active_rows, eff_rows, h_dom->min_ord, domain_size,
            soa);
        if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }

    // Download tiny d_slot_rep (<= 4097 uint32s) to compact occupied slots deterministically.
    std::vector<uint32_t> h_rep(num_slots, kEmptyRowId);
    if (HipFail(hipMemcpyAsync(h_rep.data(), d_slot_rep, num_slots * sizeof(uint32_t),
                               hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }

    std::vector<uint32_t> h_slot_to_gid(num_slots, kInvalidGroupId);
    std::vector<uint32_t> h_sel_slots;
    std::vector<uint32_t> h_rep_compact;
    for (uint32_t s = 0u; s < num_slots; ++s) {
        if (h_rep[s] != kEmptyRowId) {
            h_slot_to_gid[s] = static_cast<uint32_t>(h_sel_slots.size());
            h_sel_slots.push_back(s);
            h_rep_compact.push_back(h_rep[s]);
        }
    }
    const uint64_t out_groups = h_sel_slots.size();
    if (out_groups == 0ULL) return FinalizeEmptyResult(stream, ctx, variant_tag, result);
    if (out_groups > result->capacity_groups) {
        result->out_num_groups = out_groups;
        return TQEX_GAGG_ERR_BUFFER_TOO_SMALL;
    }

    if (HipFail(hipMemcpyAsync(d_slot_to_gid, h_slot_to_gid.data(), num_slots * sizeof(uint32_t),
                               hipMemcpyHostToDevice, stream)) ||
        HipFail(hipMemcpyAsync(d_selected_slots, h_sel_slots.data(), out_groups * sizeof(uint32_t),
                               hipMemcpyHostToDevice, stream)) ||
        HipFail(hipMemcpyAsync(d_rep_compact, h_rep_compact.data(), out_groups * sizeof(uint32_t),
                               hipMemcpyHostToDevice, stream))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }

    if (ctx.has_any_distinct) {
        DeviceBuf row_gids;
        DeviceBuf dist_compact;
        if (!row_gids.Alloc(static_cast<size_t>(eff_rows) * sizeof(uint32_t), &tracker) ||
            !dist_compact.Alloc(static_cast<size_t>(out_groups) * sizeof(uint64_t), &tracker)) {
            return TQEX_GAGG_ERR_DEVICE_ALLOC;
        }
        MapDenseSlotToGidKernel<<<GridBlocksFor(eff_rows), kBlockThreads, 0, stream>>>(
            ctx.keys.cols[0], ctx.aggs.global_filter, ctx.d_active_rows, eff_rows, h_dom->min_ord,
            domain_size, d_slot_to_gid, row_gids.As<uint32_t>());
        if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
            if (ctx.aggs.aggs[a].agg_op != TQEX_GAGG_OP_COUNT_DISTINCT) continue;
            const int32_t drc = ComputeCountDistinctForGroups(
                stream, sc.h_meta(), ctx.aggs.aggs[a], ctx.aggs.global_filter, ctx.d_active_rows,
                row_gids.As<uint32_t>(), eff_rows, out_groups, dist_compact.As<uint64_t>(),
                tracker);
            if (drc != TQEX_GAGG_OK) return drc;
            // Scatter compact distinct counts into slot-indexed soa.ptrs[a].u64_a.
            std::vector<uint64_t> h_dc(out_groups);
            std::vector<uint64_t> h_slot_dc(num_slots, 0ULL);
            if (HipFail(hipMemcpyAsync(h_dc.data(), dist_compact.ptr,
                                       out_groups * sizeof(uint64_t), hipMemcpyDeviceToHost,
                                       stream)) ||
                HipFail(hipStreamSynchronize(stream))) {
                return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            }
            for (uint64_t g = 0ULL; g < out_groups; ++g) h_slot_dc[h_sel_slots[g]] = h_dc[g];
            if (HipFail(hipMemcpyAsync(soa.ptrs[a].u64_a, h_slot_dc.data(),
                                       num_slots * sizeof(uint64_t), hipMemcpyHostToDevice,
                                       stream))) {
                return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            }
        }
    }

    const int32_t mrc = MaterializeFinalOutputs(stream, sc.h_meta(), ctx, out_groups, d_rep_compact,
                                                soa, d_selected_slots, /*use_welford_soa=*/false,
                                                result, tracker);
    if (mrc != TQEX_GAGG_OK) return mrc;
    result->executed_variant = variant_tag;
    result->spill_triggered = 0u;
    result->partitions_processed = 0u;
    return TQEX_GAGG_OK;
}

int32_t RunA2SmemSpill(const GaggResolvedContext &ctx, const TqexGroupAggPlanDesc *plan,
                       TqexGroupAggResultDesc *result, int32_t device_id,
                       ScratchBudgetTracker &tracker) {
    const uint64_t eff_rows = ctx.active_row_count;
    if (eff_rows == 0ULL) {
        DefaultStreamFence fence;
        auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::FAST, 4096u,
                                                       device_id);
        if (!sc) return TQEX_GAGG_ERR_DEVICE_ALLOC;
        if (!fence.Wait(sc.stream())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        return FinalizeEmptyResult(sc.stream(), ctx, TQEX_GAGG_VARIANT_A2_SMEM_SPILL, result);
    }

    const uint64_t num_tiles = (eff_rows + kA2TileRows - 1ULL) / kA2TileRows;
    const uint32_t blocks = static_cast<uint32_t>(std::min<uint64_t>(32ULL, num_tiles));
    const size_t max_flushed = static_cast<size_t>(blocks) * kA2SmemCap;
    const size_t na = ctx.aggs.num_aggs;

    const size_t block_part_bytes = AlignUp(max_flushed * na * sizeof(GaggPartialAggState));
    const size_t block_anc_bytes = AlignUp(max_flushed * na * sizeof(uint32_t));
    const size_t flush_key_bytes = AlignUp(max_flushed * sizeof(FlushedSmemKey));
    const size_t flush_agg_bytes = AlignUp(max_flushed * na * sizeof(GaggPartialAggState));
    const size_t tile_done_bytes = AlignUp(static_cast<size_t>(num_tiles));
    const size_t ovf_rows_bytes = AlignUp(static_cast<size_t>(eff_rows) * sizeof(uint32_t));
    const size_t need_dev = block_part_bytes + block_anc_bytes + flush_key_bytes + flush_agg_bytes +
                            tile_done_bytes + ovf_rows_bytes + 4096u;

    const auto lane = (need_dev > tqex_arena_pool::kFastSlotMaxResidentBytes)
                          ? tqex_arena_pool::ExecLane::HEAVY
                          : tqex_arena_pool::ExecLane::FAST;
    DefaultStreamFence fence;
    auto sc = tqex_arena_pool::ArenaPool().Acquire(lane, need_dev, device_id);
    if (!sc || !sc.Ensure(need_dev, 4096u, device_id)) return TQEX_GAGG_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    tracker.RecordUsed(tracker.current_bytes + need_dev);

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    auto *d_ctrl = ba.Alloc<uint32_t>(4u); // [0]=tile_cursor, [1]=spill_flag, [2]=ovf_cnt, [3]=flush_cnt
    auto *d_tile_done = ba.Alloc<uint8_t>(num_tiles);
    auto *d_ovf_rows = ba.Alloc<uint32_t>(eff_rows);
    auto *d_block_partials = ba.Alloc<GaggPartialAggState>(max_flushed * na);
    auto *d_block_anchors = ba.Alloc<uint32_t>(max_flushed * na);
    auto *d_flushed_keys = ba.Alloc<FlushedSmemKey>(max_flushed);
    auto *d_flushed_aggs = ba.Alloc<GaggPartialAggState>(max_flushed * na);
    if (!d_ctrl || !d_tile_done || !d_ovf_rows || !d_block_partials || !d_block_anchors ||
        !d_flushed_keys || !d_flushed_aggs) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }
    if (HipFail(hipMemsetAsync(d_ctrl, 0, sizeof(uint32_t) * 4u, stream)) ||
        HipFail(hipMemsetAsync(d_tile_done, 0, static_cast<size_t>(num_tiles), stream))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }

    A2SmemHeavyHitterKernel<<<blocks, kBlockThreads, 0, stream>>>(
        ctx.keys, ctx.aggs, ctx.d_active_rows, eff_rows, num_tiles, kA2TileRows, &d_ctrl[0],
        &d_ctrl[1], d_tile_done, d_ovf_rows, &d_ctrl[2], d_block_partials, d_block_anchors,
        d_flushed_keys, d_flushed_aggs, &d_ctrl[3]);
    if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;

    uint32_t h_ctrl[4] = {0u, 0u, 0u, 0u};
    if (HipFail(hipMemcpyAsync(sc.h_meta(), d_ctrl, sizeof(uint32_t) * 4u, hipMemcpyDeviceToHost,
                               stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
    std::memcpy(h_ctrl, sc.h_meta(), sizeof(h_ctrl));

    const bool spilled = (h_ctrl[1] != 0u);
    SpillHandoff handoff{};
    handoff.d_flushed_keys = d_flushed_keys;
    handoff.d_flushed_aggs = d_flushed_aggs;
    handoff.num_flushed = h_ctrl[3];
    handoff.d_overflow_rows = d_ovf_rows;
    handoff.num_overflow_rows = h_ctrl[2];
    handoff.d_tile_done = d_tile_done;
    handoff.num_tiles = num_tiles;
    handoff.tile_rows = kA2TileRows;

    const int32_t rc = RunA4FromSpill(ctx, plan, result, device_id, tracker, handoff, stream,
                                      sc.h_meta());
    if (rc != TQEX_GAGG_OK) return rc;
    if (spilled) {
        result->spill_triggered = 1u;
        result->executed_variant = TQEX_GAGG_VARIANT_A4_GLOBAL_HASH;
    } else {
        result->spill_triggered = 0u;
        result->executed_variant = TQEX_GAGG_VARIANT_A2_SMEM_SPILL;
    }
    return TQEX_GAGG_OK;
}

int32_t RunA3CompressedPreAgg(const GaggResolvedContext &ctx, const TqexGroupAggPlanDesc *plan,
                              TqexGroupAggResultDesc *result, int32_t device_id,
                              ScratchBudgetTracker &tracker) {
    bool any_seg_has_null = false;
    for (uint32_t k = 0u; k < plan->num_keys; ++k) {
        if (plan->keys[k].seg_has_null != 0u) any_seg_has_null = true;
    }
    const bool has_rle = (plan->num_keys > 0u && plan->keys[0].d_rle_run_lengths_or_null != nullptr &&
                          plan->keys[0].rle_num_runs > 0ULL);

    // Strictly !seg_has_null-gated RLE shortcut!
    if (any_seg_has_null) {
        if (has_rle && ctx.row_count == plan->keys[0].rle_num_runs) {
            // Verify whether input is compact-run-only (cannot safely expand per-row NULLs).
            DefaultStreamFence fence;
            auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::FAST, 4096u,
                                                           device_id);
            if (!sc || !sc.Ensure(4096u, 256u, device_id)) return TQEX_GAGG_ERR_DEVICE_ALLOC;
            if (!fence.Wait(sc.stream())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            auto *d_sum = reinterpret_cast<uint64_t *>(sc.d_base());
            if (HipFail(hipMemsetAsync(d_sum, 0, sizeof(uint64_t), sc.stream()))) {
                return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            }
            SumU32ToU64Kernel<<<std::max<uint32_t>(1u, GridBlocksFor(plan->keys[0].rle_num_runs)),
                                kBlockThreads, 0, sc.stream()>>>(
                plan->keys[0].d_rle_run_lengths_or_null, plan->keys[0].rle_num_runs, d_sum);
            uint64_t h_sum = 0ULL;
            if (HipFail(hipGetLastError()) ||
                HipFail(hipMemcpyAsync(sc.h_meta(), d_sum, sizeof(uint64_t), hipMemcpyDeviceToHost,
                                       sc.stream())) ||
                HipFail(hipStreamSynchronize(sc.stream()))) {
                return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            }
            std::memcpy(&h_sum, sc.h_meta(), sizeof(uint64_t));
            sc.Release();
            if (h_sum > ctx.row_count) return TQEX_GAGG_ERR_UNSUPPORTED;
        }
        // Clean fallback to A4 on flat rows with exact per-row NULL validity!
        return RunA4GlobalHash(ctx, plan, result, device_id, tracker);
    }

    bool any_filter = (plan->d_global_filter_bitmask_or_null != nullptr);
    for (uint32_t a = 0u; a < plan->num_aggs; ++a) {
        if (ctx.aggs.aggs[a].has_filter != 0u) any_filter = true;
    }

    if (has_rle && !any_filter && !ctx.has_any_distinct) {
        const uint64_t num_runs = plan->keys[0].rle_num_runs;
        const uint32_t *d_lens = plan->keys[0].d_rle_run_lengths_or_null;
        const bool compact_runs = (ctx.row_count == num_runs);

        size_t scan_temp = 0u;
        if (!compact_runs) {
            if (HipFail(tqex_tcr_prim::ExclusiveSum(nullptr, scan_temp, d_lens,
                                                    static_cast<uint32_t *>(nullptr),
                                                    static_cast<size_t>(num_runs + 1ULL),
                                                    nullptr))) {
                return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            }
        }
        uint64_t ht_cap = NextPow2(std::max<uint64_t>(64ULL, num_runs * 2ULL));
        const size_t need_dev =
            AlignUp(static_cast<size_t>(ht_cap) * sizeof(uint64_t)) +
            AlignUp(static_cast<size_t>(ht_cap) * sizeof(uint32_t) * 2u) +
            AlignUp(static_cast<size_t>(num_runs + 1ULL) * sizeof(uint32_t) * 2u) +
            AlignUp(scan_temp == 0u ? kScratchAlign : scan_temp) +
            EstimateAggSoaBytes(ctx.aggs, num_runs, false) + 4096u;
        const auto lane = (need_dev > tqex_arena_pool::kFastSlotMaxResidentBytes)
                              ? tqex_arena_pool::ExecLane::HEAVY
                              : tqex_arena_pool::ExecLane::FAST;
        DefaultStreamFence fence;
        auto sc = tqex_arena_pool::ArenaPool().Acquire(lane, need_dev, device_id);
        if (!sc || !sc.Ensure(need_dev, 4096u, device_id)) return TQEX_GAGG_ERR_DEVICE_ALLOC;
        hipStream_t stream = sc.stream();
        if (!fence.Wait(stream)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        tracker.RecordUsed(tracker.current_bytes + need_dev);

        BumpAlloc ba(sc.d_base(), sc.d_cap());
        uint32_t *d_run_starts = nullptr;
        if (!compact_runs) {
            auto *d_len_pad = ba.Alloc<uint32_t>(num_runs + 1ULL);
            d_run_starts = ba.Alloc<uint32_t>(num_runs + 1ULL);
            void *d_temp = ba.AllocBytes(scan_temp == 0u ? kScratchAlign : scan_temp);
            if (!d_len_pad || !d_run_starts || !d_temp) return TQEX_GAGG_ERR_DEVICE_ALLOC;
            if (HipFail(hipMemcpyAsync(d_len_pad, d_lens, num_runs * sizeof(uint32_t),
                                       hipMemcpyDeviceToDevice, stream)) ||
                HipFail(hipMemsetAsync(d_len_pad + num_runs, 0, sizeof(uint32_t), stream))) {
                return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            }
            size_t tmp = scan_temp;
            if (HipFail(tqex_tcr_prim::ExclusiveSum(d_temp, tmp, d_len_pad, d_run_starts,
                                                    static_cast<size_t>(num_runs + 1ULL),
                                                    stream))) {
                return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            }
            uint32_t total_len = 0u;
            if (HipFail(hipMemcpyAsync(sc.h_meta(), d_run_starts + num_runs, sizeof(uint32_t),
                                       hipMemcpyDeviceToHost, stream)) ||
                HipFail(hipStreamSynchronize(stream))) {
                return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            }
            std::memcpy(&total_len, sc.h_meta(), sizeof(uint32_t));
            if (static_cast<uint64_t>(total_len) != ctx.row_count) {
                sc.Release();
                return RunA4GlobalHash(ctx, plan, result, device_id, tracker);
            }
        }

        auto *d_entries = ba.Alloc<uint64_t>(ht_cap);
        auto *d_slot_gid = ba.Alloc<uint32_t>(ht_cap);
        auto *d_rep_rows = ba.Alloc<uint32_t>(num_runs);
        auto *d_run_slots = ba.Alloc<uint32_t>(num_runs);
        auto *d_flags = ba.Alloc<uint32_t>(3u); // [0]=grow, [1]=num_groups, [2]=overflow
        if (!d_entries || !d_slot_gid || !d_rep_rows || !d_run_slots || !d_flags) {
            return TQEX_GAGG_ERR_DEVICE_ALLOC;
        }
        if (HipFail(hipMemsetAsync(d_entries, 0xFF, ht_cap * sizeof(uint64_t), stream)) ||
            HipFail(hipMemsetAsync(d_flags, 0, sizeof(uint32_t) * 3u, stream))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }

        A3InsertRleRunsKernel<<<std::max<uint32_t>(1u, GridBlocksFor(num_runs)), kBlockThreads, 0,
                                stream>>>(ctx.keys, d_lens, d_run_starts, num_runs, d_entries,
                                          ht_cap - 1ULL, d_run_slots, &d_flags[0]);
        if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;

        A3CompactSlotsKernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)), kBlockThreads, 0,
                               stream>>>(d_entries, ht_cap, d_slot_gid, d_rep_rows, &d_flags[1]);
        if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;

        uint32_t h_flags[3] = {0u, 0u, 0u};
        if (HipFail(hipMemcpyAsync(sc.h_meta(), d_flags, sizeof(uint32_t) * 2u,
                                   hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        std::memcpy(h_flags, sc.h_meta(), sizeof(uint32_t) * 2u);
        if (h_flags[0] != 0u) {
            sc.Release();
            return RunA4GlobalHash(ctx, plan, result, device_id, tracker);
        }
        const uint64_t out_groups = h_flags[1];
        if (out_groups == 0ULL) {
            return FinalizeEmptyResult(stream, ctx, TQEX_GAGG_VARIANT_A3_COMPRESSED_PREAGG, result);
        }
        if (out_groups > result->capacity_groups) {
        result->out_num_groups = out_groups;
        return TQEX_GAGG_ERR_BUFFER_TOO_SMALL;
    }

        AggSoaSet soa{};
        if (!AllocAndInitAggSoa(ctx.aggs, out_groups, ba, stream, soa, /*alloc_welford=*/false)) {
            return TQEX_GAGG_ERR_DEVICE_ALLOC;
        }
        A3RleWeightedAggKernel<<<std::max<uint32_t>(1u, GridBlocksFor(num_runs)), kBlockThreads, 0,
                                 stream>>>(ctx.aggs, d_lens, d_run_starts, num_runs, d_run_slots,
                                           d_slot_gid, soa, &d_flags[2]);
        if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;

        if (ctx.has_any_var) {
            A3RleVariancePass2Kernel<<<std::max<uint32_t>(1u, GridBlocksFor(num_runs)),
                                       kBlockThreads, 0, stream>>>(
                ctx.aggs, d_lens, d_run_starts, num_runs, d_run_slots, d_slot_gid, soa);
            if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }

        if (HipFail(hipMemcpyAsync(sc.h_meta(), &d_flags[2], sizeof(uint32_t), hipMemcpyDeviceToHost,
                                   stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        std::memcpy(&h_flags[2], sc.h_meta(), sizeof(uint32_t));
        if (h_flags[2] != 0u) return TQEX_GAGG_ERR_OVERFLOW;

        const int32_t mrc = MaterializeFinalOutputs(stream, sc.h_meta(), ctx, out_groups, d_rep_rows,
                                                    soa, nullptr, /*use_welford_soa=*/false, result,
                                                    tracker);
        if (mrc != TQEX_GAGG_OK) return mrc;
        result->executed_variant = TQEX_GAGG_VARIANT_A3_COMPRESSED_PREAGG;
        result->spill_triggered = 0u;
        result->partitions_processed = 0u;
        return TQEX_GAGG_OK;
    }

    // LocalDict dense code pre-aggregation (when single integer/code key domain <= 4096).
    return RunDenseDirectSlotPath(ctx, plan, result, device_id, tracker, /*max_domain=*/4096u,
                                  TQEX_GAGG_VARIANT_A3_COMPRESSED_PREAGG,
                                  /*use_smem_replicated=*/false);
}

int32_t SelectAutoVariant(const GaggResolvedContext &ctx, const TqexGroupAggPlanDesc *plan) {
    if (plan->num_keys == 0u) return TQEX_GAGG_VARIANT_A0_TREE_RLE;
    if (plan->has_limit != 0u) {
        if (plan->order_by_agg_idx != UINT32_MAX) return TQEX_GAGG_VARIANT_A7_BLOOM_TOPK;
        return TQEX_GAGG_VARIANT_A8_UNORDERED_LIMIT;
    }
    if (plan->vram_budget_bytes > 0ULL) {
        const uint64_t eff_rows = ctx.active_row_count;
        const uint64_t est_ndv = (plan->ndv_hint > 0ULL) ? std::min<uint64_t>(plan->ndv_hint, eff_rows) : eff_rows;
        const uint64_t est_a4 =
            NextPow2(std::max<uint64_t>(64ULL, est_ndv * 2ULL)) * 12ULL +
            eff_rows * 4ULL +
            EstimateAggSoaBytes(ctx.aggs, std::min(est_ndv, eff_rows), false);
        if (est_a4 > plan->vram_budget_bytes) return TQEX_GAGG_VARIANT_A5_RADIX_PARTITIONED;
    }
    bool any_seg_null = false;
    for (uint32_t k = 0u; k < plan->num_keys; ++k) {
        if (plan->keys[k].seg_has_null != 0u) any_seg_null = true;
    }
    if (!any_seg_null && plan->keys[0].d_rle_run_lengths_or_null != nullptr &&
        plan->keys[0].rle_num_runs > 0ULL && plan->d_global_filter_bitmask_or_null == nullptr &&
        !ctx.has_any_distinct) {
        return TQEX_GAGG_VARIANT_A3_COMPRESSED_PREAGG;
    }
    if (plan->num_keys == 1u && plan->ndv_hint > 0ULL && plan->ndv_hint <= 32ULL &&
        (IsIntegerDType(ctx.keys.cols[0].dtype) || ctx.keys.cols[0].dtype == TQEX_TCR_BOOL)) {
        return TQEX_GAGG_VARIANT_A1_SMEM_DIRECT;
    }
    if (plan->ndv_hint > 0ULL && plan->ndv_hint <= 192ULL && !ctx.has_any_distinct) {
        return TQEX_GAGG_VARIANT_A2_SMEM_SPILL;
    }
    return TQEX_GAGG_VARIANT_A4_GLOBAL_HASH;
}

} // namespace

// ---------------------------------------------------------------------------
// Cross-TU Shared Helpers (declared in grouped_agg_internal.hpp)
// ---------------------------------------------------------------------------

inline int32_t ResetEmptyView(hipStream_t stream, TqexTcrColumnView &v) {
    v.row_count = 0ULL;
    v.has_nulls = 0u;
    if (v.dtype == TQEX_TCR_VARCHAR) {
        v.byte_count = 0ULL;
        if (v.offsets && HipFail(hipMemsetAsync(v.offsets, 0, sizeof(uint32_t), stream))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
    }
    return TQEX_GAGG_OK;
}

bool MaterializeDeferredLocalDictHashes(hipStream_t stream, const GaggResolvedContext &ctx,
                                        uint32_t key_idx) {
    if (key_idx >= ctx.keys.num_keys) return false;
    const auto *vn_host = ctx.key_host_vnative[key_idx];
    uint64_t *d_dict_h64 = ctx.key_ephemeral_dict_h64_mut[key_idx];
    const uint32_t *d_ld_seg_ids = ctx.key_ephemeral_ld_seg_ids[key_idx];
    const uint32_t *d_ld_prefix = ctx.key_ephemeral_ld_prefix[key_idx];
    const uint32_t num_ld_segs = ctx.key_ephemeral_num_ld_segs[key_idx];
    const uint32_t total_entries = ctx.key_ephemeral_total_entries[key_idx];
    if (!vn_host || !d_dict_h64 || !d_ld_seg_ids || !d_ld_prefix || num_ld_segs == 0u ||
        total_entries == 0u) {
        return false;
    }
    const auto vn_view = tqex_gpu_store_internal::MakeVNativeColView(*vn_host);
    const uint32_t sgrid = std::min<uint32_t>(
        kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(total_entries)));
    ComputeEphemeralLocalDictHashesKernel<<<sgrid, kBlockThreads, 0, stream>>>(
        vn_view, d_ld_seg_ids, d_ld_prefix, num_ld_segs, total_entries, d_dict_h64);
    return !HipFail(hipGetLastError());
}

int32_t FinalizeEmptyResult(hipStream_t stream, const GaggResolvedContext &ctx,
                            int32_t executed_variant, TqexGroupAggResultDesc *result) {
    result->out_num_groups = 0ULL;
    result->executed_variant = executed_variant;
    result->spill_triggered = 0u;
    result->partitions_processed = 0u;
    if (result->out_key_cols) {
        for (uint32_t k = 0u; k < ctx.keys.num_keys; ++k) {
            if (const int32_t rc = ResetEmptyView(stream, result->out_key_cols[k]); rc != TQEX_GAGG_OK) return rc;
        }
    }
    for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
        if (const int32_t rc = ResetEmptyView(stream, result->out_agg_cols[a]); rc != TQEX_GAGG_OK) return rc;
    }
    return HipFail(hipStreamSynchronize(stream)) ? TQEX_GAGG_ERR_KERNEL_LAUNCH : TQEX_GAGG_OK;
}

int32_t GatherSingleColumnByRowIds(hipStream_t stream, uint8_t *h_meta, const GaggDeviceCol &src,
                                   const uint32_t *d_row_ids, uint64_t out_count,
                                   TqexTcrColumnView *dst_out, ScratchBudgetTracker &tracker) {
    if (!dst_out) return TQEX_GAGG_ERR_INVALID_ARG;
    if (out_count == 0ULL) return ResetEmptyView(stream, *dst_out);

    const uint32_t grid = std::max<uint32_t>(1u, GridBlocksFor(out_count));
    if (src.dtype == TQEX_TCR_VARCHAR) {
        if (!dst_out->offsets) return TQEX_GAGG_ERR_INVALID_ARG;
        const size_t scan_count = static_cast<size_t>(out_count) + 1u;
        size_t temp_bytes = 0u;
        if (HipFail(tqex_tcr_prim::ExclusiveSum(nullptr, temp_bytes,
                                                static_cast<const uint32_t *>(nullptr),
                                                static_cast<uint32_t *>(nullptr), scan_count,
                                                nullptr))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        DeviceBuf scratch;
        const size_t need = AlignUp(scan_count * sizeof(uint32_t)) +
                            AlignUp(temp_bytes == 0u ? kScratchAlign : temp_bytes) + 512u;
        if (!scratch.Alloc(need, &tracker)) return TQEX_GAGG_ERR_DEVICE_ALLOC;
        BumpAlloc ba(scratch.As<uint8_t>(), scratch.bytes);
        auto *d_any_null = ba.Alloc<uint32_t>(1u);
        auto *d_total_bytes = ba.Alloc<unsigned long long>(1u);
        auto *d_lens = ba.Alloc<uint32_t>(scan_count);
        void *d_temp = ba.AllocBytes(temp_bytes == 0u ? kScratchAlign : temp_bytes);
        if (!d_any_null || !d_total_bytes || !d_lens || !d_temp) return TQEX_GAGG_ERR_DEVICE_ALLOC;
        if (HipFail(hipMemsetAsync(d_any_null, 0, sizeof(uint32_t), stream)) ||
            HipFail(hipMemsetAsync(d_total_bytes, 0, sizeof(unsigned long long), stream))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }

        GatherVarcharMetaKernel<<<grid, kBlockThreads, 0, stream>>>(
            src, d_row_ids, out_count, d_lens, dst_out->lengths, dst_out->valid_bits, d_any_null,
            d_total_bytes);
        if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;

        struct VmMeta {
            uint32_t any_null;
            uint32_t _pad;
            unsigned long long total_bytes;
        };
        VmMeta hm{};
        if (HipFail(hipMemcpyAsync(h_meta, d_any_null, sizeof(uint32_t), hipMemcpyDeviceToHost,
                                   stream)) ||
            HipFail(hipMemcpyAsync(h_meta + 8u, d_total_bytes, sizeof(unsigned long long),
                                   hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        std::memcpy(&hm.any_null, h_meta, sizeof(uint32_t));
        std::memcpy(&hm.total_bytes, h_meta + 8u, sizeof(unsigned long long));
        const uint64_t total_bytes = static_cast<uint64_t>(hm.total_bytes);
        if (dst_out->byte_count > 0ULL && total_bytes > dst_out->byte_count) {
            return TQEX_GAGG_ERR_BUFFER_TOO_SMALL;
        }
        if (total_bytes > 0ULL && !dst_out->data) return TQEX_GAGG_ERR_INVALID_ARG;

        size_t exec_temp = temp_bytes;
        if (HipFail(tqex_tcr_prim::ExclusiveSum(d_temp, exec_temp, d_lens, dst_out->offsets,
                                                scan_count, stream))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        if (total_bytes > 0ULL) {
            GatherVarcharCopyKernel<<<grid, kBlockThreads, 0, stream>>>(
                src, d_row_ids, dst_out->offsets, d_lens, out_count,
                static_cast<uint8_t *>(dst_out->data));
            if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        if (HipFail(hipStreamSynchronize(stream))) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        dst_out->row_count = out_count;
        dst_out->byte_count = total_bytes;
        dst_out->has_nulls = (hm.any_null != 0u) ? 1u : 0u;
        return TQEX_GAGG_OK;
    }

    if (!dst_out->data) return TQEX_GAGG_ERR_INVALID_ARG;
    DeviceBuf flag_buf;
    if (!flag_buf.Alloc(sizeof(uint32_t), &tracker)) return TQEX_GAGG_ERR_DEVICE_ALLOC;
    auto *d_any_null = flag_buf.As<uint32_t>();
    if (HipFail(hipMemsetAsync(d_any_null, 0, sizeof(uint32_t), stream))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }

    auto launch = [&](auto tag) {
        using T = decltype(tag);
        GatherFixedByRowIdsKernel<T><<<grid, kBlockThreads, 0, stream>>>(
            src, d_row_ids, out_count, static_cast<T *>(dst_out->data), dst_out->valid_bits,
            d_any_null);
    };
    switch (src.dtype) {
    case TQEX_TCR_I8:   launch(int8_t{}); break;
    case TQEX_TCR_I16:  launch(int16_t{}); break;
    case TQEX_TCR_I32:  launch(int32_t{}); break;
    case TQEX_TCR_I64:  launch(int64_t{}); break;
    case TQEX_TCR_U8:
    case TQEX_TCR_BOOL: launch(uint8_t{}); break;
    case TQEX_TCR_U16:  launch(uint16_t{}); break;
    case TQEX_TCR_U32:  launch(uint32_t{}); break;
    case TQEX_TCR_U64:  launch(uint64_t{}); break;
    case TQEX_TCR_F32:  launch(float{}); break;
    case TQEX_TCR_F64:  launch(double{}); break;
    case TQEX_TCR_I128: launch(TqexTcrI128{}); break;
    default: return TQEX_GAGG_ERR_UNSUPPORTED;
    }
    if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;

    uint32_t h_null = 0u;
    if (HipFail(hipMemcpyAsync(h_meta, d_any_null, sizeof(uint32_t), hipMemcpyDeviceToHost,
                               stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
    std::memcpy(&h_null, h_meta, sizeof(uint32_t));
    dst_out->row_count = out_count;
    dst_out->has_nulls = (h_null != 0u) ? 1u : 0u;
    return TQEX_GAGG_OK;
}

int32_t MaterializeFinalOutputs(hipStream_t stream, uint8_t *h_meta,
                                const GaggResolvedContext &ctx, uint64_t out_groups,
                                const uint32_t *d_rep_rows, const AggSoaSet &soa,
                                const uint32_t *d_selected_gids_or_null, bool use_welford_soa,
                                TqexGroupAggResultDesc *result, ScratchBudgetTracker &tracker) {
    if (out_groups > result->capacity_groups) {
        result->out_num_groups = out_groups;
        return TQEX_GAGG_ERR_BUFFER_TOO_SMALL;
    }
    result->out_num_groups = out_groups;

    if (out_groups == 0ULL) {
        return FinalizeEmptyResult(stream, ctx, result->executed_variant, result);
    }

    if (result->d_rep_row_ids_out != nullptr && d_rep_rows != nullptr) {
        if (HipFail(hipMemcpyAsync(result->d_rep_row_ids_out, d_rep_rows,
                                   static_cast<size_t>(out_groups) * sizeof(uint32_t),
                                   hipMemcpyDeviceToDevice, stream))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
    }

    // Materialize optional out_key_cols.
    if (result->out_key_cols != nullptr && ctx.keys.num_keys > 0u) {
        for (uint32_t k = 0u; k < ctx.keys.num_keys; ++k) {
            const int32_t krc = GatherSingleColumnByRowIds(
                stream, h_meta, ctx.keys.cols[k], d_rep_rows, out_groups, &result->out_key_cols[k],
                tracker);
            if (krc != TQEX_GAGG_OK) return krc;
        }
    }

    // Materialize every aggregate column (batch all non-VARCHAR finalizations into 1 stream sync).
    const size_t flags_count = static_cast<size_t>(ctx.aggs.num_aggs) * 2u;
    DeviceBuf flag_buf;
    if (!flag_buf.Alloc(flags_count * sizeof(uint32_t), &tracker)) return TQEX_GAGG_ERR_DEVICE_ALLOC;
    StreamSyncGuard flag_sync_guard;
    auto *d_flags = flag_buf.As<uint32_t>(); // [2*a]=any_null, [2*a+1]=overflow
    if (HipFail(hipMemsetAsync(d_flags, 0, flags_count * sizeof(uint32_t), stream))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
    flag_sync_guard.Arm(stream);
    const uint32_t grid = std::max<uint32_t>(1u, GridBlocksFor(out_groups));
    bool any_non_varchar_agg = false;

    for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
        const GaggAggDesc &ad = ctx.aggs.aggs[a];
        TqexTcrColumnView *dst = &result->out_agg_cols[a];
        if (IsMinMaxOp(ad.agg_op) && ad.val_col.dtype == TQEX_TCR_VARCHAR) {
            const uint32_t *d_best_rows = soa.ptrs[a].row_id;
            DeviceBuf sel_rows;
            if (d_selected_gids_or_null != nullptr) {
                if (!sel_rows.Alloc(static_cast<size_t>(out_groups) * sizeof(uint32_t), &tracker)) {
                    return TQEX_GAGG_ERR_DEVICE_ALLOC;
                }
                SelectU32ByIdxKernel<<<grid, kBlockThreads, 0, stream>>>(
                    d_best_rows, d_selected_gids_or_null, out_groups, sel_rows.As<uint32_t>());
                if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
                d_best_rows = sel_rows.As<uint32_t>();
            }
            const int32_t vrc = GatherSingleColumnByRowIds(stream, h_meta, ad.val_col, d_best_rows,
                                                           out_groups, dst, tracker);
            if (vrc != TQEX_GAGG_OK) return vrc;
            continue;
        }

        if (!dst->data) return TQEX_GAGG_ERR_INVALID_ARG;
        FinalizeNonVarcharAggKernel<<<grid, kBlockThreads, 0, stream>>>(
            ad, soa.ptrs[a], d_selected_gids_or_null, out_groups, use_welford_soa ? 1u : 0u,
            dst->data, dst->dtype, dst->valid_bits, &d_flags[a * 2u], &d_flags[a * 2u + 1u]);
        if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        any_non_varchar_agg = true;
    }

    if (any_non_varchar_agg) {
        uint32_t h_f[TQEX_GROUPED_AGG_MAX_AGGS * 2u]{};
        if (HipFail(hipMemcpyAsync(h_meta, d_flags, flags_count * sizeof(uint32_t),
                                   hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        flag_sync_guard.Disarm();
        std::memcpy(h_f, h_meta, flags_count * sizeof(uint32_t));
        for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
            const GaggAggDesc &ad = ctx.aggs.aggs[a];
            if (IsMinMaxOp(ad.agg_op) && ad.val_col.dtype == TQEX_TCR_VARCHAR) continue;
            if (h_f[a * 2u + 1u] != 0u) return TQEX_GAGG_ERR_OVERFLOW;
            TqexTcrColumnView *dst = &result->out_agg_cols[a];
            dst->row_count = out_groups;
            dst->has_nulls = (h_f[a * 2u] != 0u) ? 1u : 0u;
        }
    } else {
        if (HipFail(hipStreamSynchronize(stream))) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        flag_sync_guard.Disarm();
    }

    return TQEX_GAGG_OK;
}

} // namespace tqex_gagg

// ---------------------------------------------------------------------------
// Public C ABI Entrypoints
// ---------------------------------------------------------------------------

extern "C" uint32_t tqex_grouped_agg_v2_abi_version_v1(void) {
    return TQEX_GROUPED_AGG_V2_ABI_VERSION;
}

extern "C" int32_t tqex_grouped_agg_v2_eval_v1(const TqexTcrTableDesc *input_table,
                                               const TqexGroupAggPlanDesc *plan,
                                               TqexGroupAggResultDesc *result_inout,
                                               int32_t device_id) {
    using namespace tqex_gagg;
    if (!input_table || !plan || !result_inout) return TQEX_GAGG_ERR_INVALID_ARG;

    result_inout->out_num_groups = 0ULL;
    result_inout->executed_variant = TQEX_GAGG_VARIANT_AUTO;
    result_inout->spill_triggered = 0u;
    result_inout->partitions_processed = 0u;
    result_inout->peak_scratch_bytes = 0ULL;

    ScratchBudgetTracker tracker{};
    tracker.budget_bytes = plan->vram_budget_bytes;

    GaggResolvedContext ctx{};
    const int32_t vrc = ValidateAndResolvePlan(input_table, plan, result_inout, device_id, ctx,
                                               tracker);
    if (vrc != TQEX_GAGG_OK) return vrc;

    int32_t variant = plan->variant_hint;
    if (variant == TQEX_GAGG_VARIANT_AUTO) {
        variant = SelectAutoVariant(ctx, plan);
    }

    if (variant == TQEX_GAGG_VARIANT_A0_TREE_RLE && plan->num_keys != 0u) {
        return TQEX_GAGG_ERR_INVALID_ARG;
    }
    if (variant != TQEX_GAGG_VARIANT_A0_TREE_RLE && plan->num_keys == 0u) {
        return TQEX_GAGG_ERR_INVALID_ARG;
    }

    // Immediate zero-row shortcut when global filter selected 0 rows on grouped queries.
    if (ctx.global_filter_all_false && plan->num_keys > 0u &&
        variant != TQEX_GAGG_VARIANT_A3_COMPRESSED_PREAGG) {
        DefaultStreamFence fence;
        auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::FAST, 4096u,
                                                       device_id);
        if (!sc) return TQEX_GAGG_ERR_DEVICE_ALLOC;
        if (!fence.Wait(sc.stream())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        const int32_t erc = FinalizeEmptyResult(sc.stream(), ctx, variant, result_inout);
        result_inout->peak_scratch_bytes = tracker.peak_bytes;
        return erc;
    }

    int32_t rc = TQEX_GAGG_ERR_UNSUPPORTED;
    switch (variant) {
    case TQEX_GAGG_VARIANT_A0_TREE_RLE:          rc = RunA0Ungrouped(ctx, result_inout, device_id, tracker); break;
    case TQEX_GAGG_VARIANT_A1_SMEM_DIRECT:       rc = RunDenseDirectSlotPath(ctx, plan, result_inout, device_id, tracker, kA1MaxDomain, TQEX_GAGG_VARIANT_A1_SMEM_DIRECT, true); break;
    case TQEX_GAGG_VARIANT_A2_SMEM_SPILL:        rc = RunA2SmemSpill(ctx, plan, result_inout, device_id, tracker); break;
    case TQEX_GAGG_VARIANT_A3_COMPRESSED_PREAGG: rc = RunA3CompressedPreAgg(ctx, plan, result_inout, device_id, tracker); break;
    case TQEX_GAGG_VARIANT_A4_GLOBAL_HASH:       rc = RunA4GlobalHash(ctx, plan, result_inout, device_id, tracker); break;
    case TQEX_GAGG_VARIANT_A5_RADIX_PARTITIONED: rc = RunA5RadixPartitioned(ctx, plan, result_inout, device_id, tracker); break;
    case TQEX_GAGG_VARIANT_A6_SORT_RADIX257:     rc = RunA6SortRadix257(ctx, plan, result_inout, device_id, tracker); break;
    case TQEX_GAGG_VARIANT_A7_BLOOM_TOPK:        rc = RunA7BloomTopK(ctx, plan, result_inout, device_id, tracker); break;
    case TQEX_GAGG_VARIANT_A8_UNORDERED_LIMIT:   rc = RunA8UnorderedLimit(ctx, plan, result_inout, device_id, tracker); break;
    default: return TQEX_GAGG_ERR_INVALID_ARG;
    }

    result_inout->peak_scratch_bytes = tracker.peak_bytes;
    return rc;
}
