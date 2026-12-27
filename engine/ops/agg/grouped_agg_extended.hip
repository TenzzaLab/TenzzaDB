// SPDX-License-Identifier: Apache-2.0
// Floating mean and ordered reduction changes are licensed under LicenseRef-MITNAR-1.0.
// Pure native GPU Extended GPU Grouped & Ungrouped Aggregation Engine:
//   - Public C ABI entrypoint: tenzza_agg_eval_ext
//   - Mixed standard and extended aggregate batches with checked, ordered,
//     discrete, statistical, quantile, bivariate, and per-group payload ops.
//   - Full global + per-aggregate FILTER bitmask parity (DuckDB 1.3.0 semantics)
// Portable across NVIDIA CUDA (CUB) and AMD ROCm HIP (rocPRIM), wave32/wave64 safe.

#include "common/semantics/floating_mean.hpp"
#include "runtime/gpu_device_profile.hpp"
#include "ops/agg/grouped_agg_internal.hpp"
#include "ops/agg/grouped_agg_bivariate.hpp"
#include "ops/agg/grouped_agg_scalar_reduce.hpp"
#include "ops/agg/grouped_agg_ext_fused.hpp"
#include "ops/agg/grouped_agg_quantile.hpp"
#include "ops/agg/grouped_agg_ordered.hpp"
#include "ops/agg/grouped_agg_hll.hpp"

namespace tenzza::agg {

// Cross-TU helpers provided by grouped_agg_fast_smem.hip:
int32_t ResolveExtColumnView(
    const TenzzaColumnView &cv, uint64_t table_rows, int32_t device_id, GaggResolvedContext &ctx,
    std::vector<GaggFlexVarcharRef> &h_flex,
    std::vector<const tenzza::storage::internal::GpuVarcharNativeCompCol *> &h_vnative_ptrs,
    std::vector<uint8_t> &h_need_ephemeral_hash, bool need_ephemeral_hash, int32_t &flex_idx_out,
    GaggDeviceCol &col_out);

int32_t EvalExtExprToTempView(const TenzzaExprProgramDesc *prog, const TenzzaTableDesc *table,
                              int32_t device_id, GaggResolvedContext &ctx,
                              ScratchBudgetTracker &tracker, TenzzaColumnView &view_out);

namespace {

inline bool IsExtendedAggOp(int32_t op) {
    return (op >= TENZZA_AGG_OP_ARG_MIN && op <= TENZZA_AGG_OP_AVG_INTERVAL) ||
           (op >= TENZZA_AGG_OP_APPROX_COUNT_DISTINCT && op <= TENZZA_AGG_OP_ENTROPY) ||
           ordered_float::Supported(op);
}

inline bool IsValidExtAggOp(int32_t op) {
    return (op >= TENZZA_AGG_OP_COUNT_STAR && op <= TENZZA_AGG_OP_AVG_INTERVAL) ||
           (op >= TENZZA_AGG_OP_APPROX_COUNT_DISTINCT && op <= TENZZA_AGG_OP_ENTROPY) ||
           ordered_float::Supported(op);
}

inline bool IsBitwiseIntDType(int32_t dt) {
    return IsIntegerDType(dt) || dt == TENZZA_DTYPE_I128;
}

inline bool IsNumericFixedDType(int32_t dt) {
    return IsIntegerDType(dt) || IsFloatDType(dt) || dt == TENZZA_DTYPE_I128 || dt == TENZZA_DTYPE_BOOL;
}

// ---------------------------------------------------------------------------
// Group-ID Hash Table Kernels for Extended Grouped Aggregation
// ---------------------------------------------------------------------------

template <bool kPair32>
__global__ void ExtInsertInline64Kernel(GaggKeySet keys, const uint64_t *global_filter,
                                        uint64_t num_rows, uint64_t *d_inline_keys,
                                        uint32_t *d_inline_rep, uint64_t cap, uint64_t max_probe,
                                        uint32_t *d_row_slots, uint32_t *d_need_grow) {
    const uint64_t cap_mask = cap - 1ULL;
    const uint32_t sentinel_slot = static_cast<uint32_t>(cap);
    const bool track_min_rep = KeysHaveFloatDType(keys);
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; r < num_rows;
         r += stride) {
        if (*reinterpret_cast<const volatile uint32_t *>(d_need_grow) != 0u) return;
        if (global_filter != nullptr && !RowIsValid(global_filter, r)) {
            d_row_slots[r] = kEmptyRowId;
            continue;
        }
        const uint32_t r32 = static_cast<uint32_t>(r);
        const uint64_t key = LoadInlineFixed64Key(keys, r, kPair32);
        uint32_t matched = kEmptyRowId;
        if (key == kEmptyInlineKey) {
            if (track_min_rep) {
                AtomicMinInlineRep(&d_inline_rep[sentinel_slot], r32);
            } else if (*reinterpret_cast<const volatile uint32_t *>(&d_inline_rep[sentinel_slot]) ==
                       kEmptyRowId) {
                (void)atomicCAS(&d_inline_rep[sentinel_slot], kEmptyRowId, r32);
            }
            matched = sentinel_slot;
        } else {
            const uint64_t h64 = SplitMix64(key);
            uint64_t sl = h64 & cap_mask;
            for (uint64_t step = 0ULL; step < max_probe; ++step) {
                const uint64_t cur = AtomicLoadU64(&d_inline_keys[sl]);
                if (cur == key) {
                    if (track_min_rep) AtomicMinInlineRep(&d_inline_rep[sl], r32);
                    matched = static_cast<uint32_t>(sl);
                    break;
                }
                if (cur == kEmptyInlineKey) {
                    const uint64_t prev =
                        AtomicCasU64(&d_inline_keys[sl], kEmptyInlineKey, key);
                    if (prev == kEmptyInlineKey) {
                        if (track_min_rep) AtomicMinInlineRep(&d_inline_rep[sl], r32);
                        else d_inline_rep[sl] = r32;
                        matched = static_cast<uint32_t>(sl);
                        break;
                    }
                    if (prev == key) {
                        if (track_min_rep) AtomicMinInlineRep(&d_inline_rep[sl], r32);
                        matched = static_cast<uint32_t>(sl);
                        break;
                    }
                }
                sl = (sl + 1ULL) & cap_mask;
            }
            if (matched == kEmptyRowId) {
                atomicOr(d_need_grow, 1u);
                return;
            }
        }
        d_row_slots[r] = matched;
    }
}

__global__ void ExtCountInline64Kernel(const uint64_t *d_inline_keys, const uint32_t *d_inline_rep,
                                       uint64_t cap, uint32_t *d_num_groups) {
    __shared__ uint32_t s_cnt[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    uint32_t acc = 0u;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t sl = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; sl < cap;
         sl += stride) {
        if (d_inline_keys[sl] != kEmptyInlineKey) ++acc;
    }
    if (blockIdx.x == 0u && tid == 0u && d_inline_rep[cap] != kEmptyRowId) ++acc;
    s_cnt[tid] = acc;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) s_cnt[tid] += s_cnt[tid + s];
        __syncthreads();
    }
    if (tid == 0u && s_cnt[0] != 0u) atomicAdd(d_num_groups, s_cnt[0]);
}

__global__ void ExtInsertGenericKernel(GaggKeySet keys, const uint64_t *global_filter,
                                       uint64_t num_rows, uint64_t *d_entries, uint64_t cap_mask,
                                       uint64_t max_probe, uint32_t *d_row_slots,
                                       uint32_t *d_need_grow) {
    const bool track_min_rep = KeysHaveFloatDType(keys);
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; r < num_rows;
         r += stride) {
        if (*reinterpret_cast<const volatile uint32_t *>(d_need_grow) != 0u) return;
        if (global_filter != nullptr && !RowIsValid(global_filter, r)) {
            d_row_slots[r] = kEmptyRowId;
            continue;
        }
        const uint64_t h64 = HashKeyTuple(keys, r);
        const uint32_t tag = static_cast<uint32_t>(h64 >> 32u);
        const uint64_t desired = (static_cast<uint64_t>(tag) << 32u) | r;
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
                if (track_min_rep && static_cast<uint32_t>(r) < crow) {
                    AtomicMinEntryRowU64(&d_entries[sl], static_cast<uint32_t>(r));
                }
                matched = static_cast<uint32_t>(sl);
                break;
            }
        }
        if (matched == kEmptyRowId) {
            atomicOr(d_need_grow, 1u);
            return;
        }
        d_row_slots[r] = matched;
    }
}

__global__ void ExtCountGenericKernel(const uint64_t *d_entries, uint64_t cap,
                                      uint32_t *d_num_groups) {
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
    if (tid == 0u && s_cnt[0] != 0u) atomicAdd(d_num_groups, s_cnt[0]);
}

__global__ void ExtMapSlotsToGidsKernel(const uint32_t *d_row_slots, const uint32_t *d_slot_gid,
                                        uint64_t num_rows, uint32_t *d_row_gids) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; r < num_rows;
         r += stride) {
        const uint32_t sl = d_row_slots[r];
        d_row_gids[r] = (sl == kEmptyRowId) ? kInvalidGroupId : d_slot_gid[sl];
    }
}

// ---------------------------------------------------------------------------
// Remaining Non-Batched Standard Ops: COUNT(DISTINCT) & VARCHAR MIN/MAX
// ---------------------------------------------------------------------------

__global__ void ExtWriteCountDistinctKernel(const uint64_t *d_counts, uint64_t out_groups,
                                            void *dst_data, int32_t dst_dtype,
                                            uint64_t *dst_valid) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < out_groups; block_row += block_stride) {
        const uint64_t i = block_row + tid;
        uint8_t vf = 0u;
        if (i < out_groups) {
            WriteU64AsIntDst(dst_data, dst_dtype, i, d_counts[i]);
            vf = 1u;
        }
        PackBlockValidBits(s_valid, vf, block_row, out_groups, dst_valid, nullptr);
    }
}

__global__ void ExtAccumVarcharMmSmemKernel(GaggAggSet one_set, AggSoaSet soa,
                                            const uint64_t *global_filter,
                                            const uint32_t *d_row_gids_or_null, uint64_t num_rows) {
    __shared__ uint32_t s_gid[kAggCombMaxSlots];
    __shared__ SmemWord64 s_pool[kAggCombPoolWords];
    __shared__ uint16_t s_agg_off[TENZZA_AGG_MAX_AGGS];

    const uint32_t comb_slots =
        SmemCombSetup(one_set, s_gid, s_pool, s_agg_off, /*bypass_varchar_mm=*/false);
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; r < num_rows;
         r += stride) {
        uint32_t gid = 0u;
        if (d_row_gids_or_null != nullptr) {
            gid = d_row_gids_or_null[r];
            if (gid == kInvalidGroupId) continue;
        } else if (global_filter != nullptr && !RowIsValid(global_filter, r)) {
            continue;
        }
        SmemCombAccumulateRow(one_set, soa, s_gid, s_pool, s_agg_off, comb_slots, gid,
                              static_cast<uint32_t>(r), /*bypass_varchar_mm=*/false);
    }
    SmemCombFlushToSoa(one_set, soa, s_gid, s_pool, s_agg_off, comb_slots,
                       /*bypass_varchar_mm=*/false);
}

int32_t EvalNonBatchedStandardAggExt(hipStream_t stream, uint8_t *h_meta, const GaggAggDesc &ad,
                                     const uint64_t *d_global_filter,
                                     const uint32_t *d_row_gids_or_null, uint64_t num_rows,
                                     uint64_t out_groups, TenzzaColumnView *dst,
                                     ScratchBudgetTracker &tracker) {
    if (ad.agg_op == TENZZA_AGG_OP_COUNT_DISTINCT) {
        if (!dst->d_data) return TENZZA_AGG_ERR_INVALID_ARG;
        DeviceBuf d_counts;
        if (!d_counts.Alloc(static_cast<size_t>(out_groups) * sizeof(uint64_t), &tracker)) {
            return TENZZA_AGG_ERR_DEVICE_ALLOC;
        }
        const int32_t drc = ComputeCountDistinctForGroups(
            stream, h_meta, ad, d_global_filter, nullptr, d_row_gids_or_null, num_rows, out_groups,
            d_counts.As<uint64_t>(), tracker);
        if (drc != TENZZA_AGG_OK) return drc;
        const uint32_t ggrid = std::max<uint32_t>(1u, GridBlocksFor(out_groups));
        ExtWriteCountDistinctKernel<<<ggrid, kBlockThreads, 0, stream>>>(
            d_counts.As<uint64_t>(), out_groups, dst->d_data, dst->dtype, dst->d_valid_bits);
        if (HipFail(hipGetLastError()) || !SyncExtStream(stream)) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        dst->row_count = out_groups;
        dst->has_nulls = 0u;
        return TENZZA_AGG_OK;
    }

    if (!IsVarcharMinMaxAgg(ad)) return TENZZA_AGG_ERR_UNSUPPORTED;
    GaggAggSet one_set{};
    one_set.num_aggs = 1u;
    one_set.global_filter = d_global_filter;
    one_set.aggs[0] = ad;

    const size_t soa_bytes = EstimateAggSoaBytes(one_set, out_groups, /*alloc_welford=*/false);
    DeviceBuf d_soa;
    if (!d_soa.Alloc(soa_bytes, &tracker)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
    BumpAlloc ba(d_soa.As<uint8_t>(), d_soa.bytes);
    AggSoaSet soa{};
    if (!AllocAndInitAggSoa(one_set, out_groups, ba, stream, soa, /*alloc_welford=*/false)) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    if (num_rows > 0ULL) {
        const uint32_t rgrid =
            std::min<uint32_t>(kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(num_rows)));
        ExtAccumVarcharMmSmemKernel<<<rgrid, kBlockThreads, 0, stream>>>(
            one_set, soa, d_global_filter, d_row_gids_or_null, num_rows);
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    return GatherSingleColumnByRowIds(stream, h_meta, ad.val_col, soa.ptrs[0].row_id, out_groups,
                                      dst, tracker);
}

// ---------------------------------------------------------------------------
// Extended Ops 19 & 20: SUM(DISTINCT) / AVG(DISTINCT)
// ---------------------------------------------------------------------------

__global__ void ExtAccumDistinctSorted64Kernel(const uint32_t *d_sorted_gids_or_null,
                                               const uint64_t *d_sorted_keys, uint32_t n,
                                               int32_t src_dtype, uint8_t is_float_in,
                                               uint64_t *d_lo, uint64_t *d_hi, uint64_t *d_ext,
                                               double *d_fsum, uint64_t *d_cnt) {
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const uint32_t gid = d_sorted_gids_or_null ? d_sorted_gids_or_null[i] : 0u;
        const uint64_t key = d_sorted_keys[i];
        if (i > 0u) {
            const uint32_t pg = d_sorted_gids_or_null ? d_sorted_gids_or_null[i - 1u] : 0u;
            if (pg == gid && d_sorted_keys[i - 1u] == key) continue;
        }
        if (is_float_in != 0u) {
            AtomicAddF64(&d_fsum[gid], DecodeOrderKey64AsDouble(src_dtype, key));
        } else {
            AtomicAddI128Checked(&d_lo[gid], &d_hi[gid], &d_ext[gid],
                                 DecodeOrderKey64AsI128(src_dtype, key));
        }
        AtomicAddU64(&d_cnt[gid], 1ULL);
    }
}

__global__ void ExtAccumDistinctSorted128Kernel(GaggDeviceCol val_col,
                                                const uint32_t *d_sorted_gids_or_null,
                                                const uint32_t *d_sorted_rows, uint32_t n,
                                                uint64_t *d_lo, uint64_t *d_hi, uint64_t *d_ext,
                                                uint64_t *d_cnt) {
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const uint32_t gid = d_sorted_gids_or_null ? d_sorted_gids_or_null[i] : 0u;
        const auto v = LoadNumericAsI128Fixed(val_col, d_sorted_rows[i]);
        if (i > 0u) {
            const uint32_t pg = d_sorted_gids_or_null ? d_sorted_gids_or_null[i - 1u] : 0u;
            if (pg == gid) {
                const auto pv = LoadNumericAsI128Fixed(val_col, d_sorted_rows[i - 1u]);
                if (pv.lo == v.lo && pv.hi == v.hi) continue;
            }
        }
        AtomicAddI128Checked(&d_lo[gid], &d_hi[gid], &d_ext[gid], v);
        AtomicAddU64(&d_cnt[gid], 1ULL);
    }
}

__global__ void ExtFinalizeSumAvgDistinctKernel(uint64_t out_groups, uint8_t is_avg,
                                                uint8_t is_float_in, const uint64_t *d_lo,
                                                const uint64_t *d_hi, const uint64_t *d_ext,
                                                const double *d_fsum, const uint64_t *d_cnt,
                                                void *dst_data, int32_t dst_dtype,
                                                uint64_t *dst_valid, uint32_t *d_any_null,
                                                uint32_t *d_overflow) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < out_groups; block_row += block_stride) {
        const uint64_t i = block_row + tid;
        uint8_t vf = 0u;
        if (i < out_groups) {
            const uint64_t cnt = d_cnt[i];
            if (cnt == 0ULL) {
                ZeroSingleDstSlot(dst_data, dst_dtype, i);
            } else if (is_avg != 0u) {
                if (!is_float_in &&
                    d_ext[i] != ((static_cast<int64_t>(d_hi[i]) < 0) ? ~0ULL : 0ULL)) {
                    atomicOr(d_overflow, 1u);
                }
                if (!is_float_in && dst_dtype == TENZZA_DTYPE_I64) {
                    static_cast<int64_t *>(dst_data)[i] =
                        tenzza::runtime::temporal::AverageTicks(d_lo[i], d_hi[i], cnt);
                } else if (!is_float_in &&
                           d_ext[i] == ((static_cast<int64_t>(d_hi[i]) < 0) ? ~0ULL : 0ULL)) {
                    WriteF64Dst(dst_data, dst_dtype, i,
                                tenzza::runtime::semantics::CanonicalizeF64(
                                    DivI128ByU64ToDoubleExact(
                                        tenzza::runtime::semantics::SignedI128{
                                            d_lo[i], static_cast<int64_t>(d_hi[i])},
                                        cnt)));
                } else {
                    const double sum_d = is_float_in
                                             ? d_fsum[i]
                                             : SignedI192ToDouble(d_lo[i], d_hi[i], d_ext[i]);
                    WriteF64Dst(
                        dst_data, dst_dtype, i,
                        tenzza::common::semantics::FloatingMean(sum_d, cnt));
                }
                vf = 1u;
            } else {
                if (is_float_in != 0u) {
                    WriteF64Dst(dst_data, dst_dtype, i,
                                tenzza::runtime::semantics::CanonicalizeF64(d_fsum[i]));
                    vf = 1u;
                } else {
                    const uint64_t lo = d_lo[i];
                    const int64_t hi = static_cast<int64_t>(d_hi[i]);
                    if (d_ext[i] != ((hi < 0LL) ? ~0ULL : 0ULL)) atomicOr(d_overflow, 1u);
                    if (dst_dtype == TENZZA_DTYPE_I128) {
                        static_cast<TenzzaI128 *>(dst_data)[i] = TenzzaI128{lo, hi};
                    } else if (dst_dtype == TENZZA_DTYPE_I64) {
                        if (hi != ((static_cast<int64_t>(lo) < 0LL) ? -1LL : 0LL)) {
                            atomicOr(d_overflow, 1u);
                        }
                        static_cast<int64_t *>(dst_data)[i] = static_cast<int64_t>(lo);
                    } else if (dst_dtype == TENZZA_DTYPE_F64 || dst_dtype == TENZZA_DTYPE_F32) {
                        WriteF64Dst(dst_data, dst_dtype, i,
                                    SignedI192ToDouble(lo, d_hi[i], d_ext[i]));
                    } else {
                        WriteRawBitsIntDst(dst_data, dst_dtype, i, lo);
                    }
                    vf = 1u;
                }
            }
        }
        PackBlockValidBits(s_valid, vf, block_row, out_groups, dst_valid, d_any_null);
    }
}

constexpr uint32_t kSumAvgDistMinParts = 16u;
constexpr uint32_t kSumAvgDistMaxParts = 512u;
constexpr uint32_t kSumAvgDistMaxHistBlocks = 1024u;

__device__ inline void LocalAddI128To192(uint64_t &lo, uint64_t &hi, uint64_t &ext,
                                         tenzza::runtime::semantics::SignedI128 v) {
    const uint64_t old_lo = lo;
    lo += v.lo;
    const uint64_t c0 = (lo < old_lo) ? 1ULL : 0ULL;
    const uint64_t v_hi_u = static_cast<uint64_t>(v.hi);
    const uint64_t v_ext = (v.hi < 0LL) ? ~0ULL : 0ULL;
    const uint64_t old_hi = hi;
    hi += v_hi_u;
    uint64_t c1 = (hi < old_hi) ? 1ULL : 0ULL;
    if (c0 != 0ULL) {
        const uint64_t old_hi2 = hi;
        hi += 1ULL;
        if (hi < old_hi2) ++c1;
    }
    ext += v_ext + c1;
}

__device__ inline void LocalAdd192To192(uint64_t &lo, uint64_t &hi, uint64_t &ext,
                                        uint64_t alo, uint64_t ahi, uint64_t aext) {
    const uint64_t old_lo = lo;
    lo += alo;
    const uint64_t c0 = (lo < old_lo) ? 1ULL : 0ULL;
    const uint64_t old_hi = hi;
    hi += ahi;
    uint64_t c1 = (hi < old_hi) ? 1ULL : 0ULL;
    if (c0 != 0ULL) {
        const uint64_t old_hi2 = hi;
        hi += 1ULL;
        if (hi < old_hi2) ++c1;
    }
    ext += aext + c1;
}

__device__ inline void AtomicAddI192Checked(uint64_t *lo_ptr, uint64_t *hi_ptr, uint64_t *ext_ptr,
                                            uint64_t alo, uint64_t ahi, uint64_t aext) {
    uint64_t c0 = 0ULL;
    if (alo != 0ULL) {
        const uint64_t old_lo = AtomicAddU64(lo_ptr, alo);
        if ((old_lo + alo) < old_lo) c0 = 1ULL;
    }
    uint64_t c1 = 0ULL;
    if (ahi != 0ULL) {
        const uint64_t old_hi = AtomicAddU64(hi_ptr, ahi);
        if ((old_hi + ahi) < old_hi) ++c1;
    }
    if (c0 != 0ULL) {
        const uint64_t old_hi2 = AtomicAddU64(hi_ptr, 1ULL);
        if (old_hi2 == 0xFFFFFFFFFFFFFFFFULL) ++c1;
    }
    const uint64_t ext_delta = aext + c1;
    if (ext_delta != 0ULL) AtomicAddU64(ext_ptr, ext_delta);
}

template <bool kMode0, bool kSingleGroup>
__global__ void SumAvgDistHistKernel(GaggDeviceCol val_col, const uint64_t *global_filter,
                                     const uint64_t *agg_filter, const uint32_t *d_row_gids_or_null,
                                     uint64_t num_rows, uint32_t num_groups, uint32_t num_parts,
                                     uint32_t super_mask, uint32_t super_id,
                                     uint32_t *d_block_hist) {
    __shared__ uint32_t s_hist[kSumAvgDistMaxParts];
    const uint32_t tid = threadIdx.x;
    for (uint32_t p = tid; p < num_parts; p += kBlockThreads) s_hist[p] = 0u;
    __syncthreads();

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);
    const uint32_t p_mask = num_parts - 1u;

    for (uint64_t r = row_begin + tid; r < row_end; r += kBlockThreads) {
        uint32_t gid = 0u;
        if (d_row_gids_or_null != nullptr) {
            gid = StreamLoadU32(&d_row_gids_or_null[r]);
            if (gid == kInvalidGroupId || (!kSingleGroup && gid >= num_groups)) continue;
            if constexpr (kSingleGroup) gid = 0u;
        } else if (global_filter != nullptr && !RowIsValid(global_filter, r)) {
            continue;
        }
        if (agg_filter != nullptr && !RowIsValid(agg_filter, r)) continue;
        if (!ColRowValidFixed(val_col, r)) continue;

        const uint64_t ord = EncodeTotalOrderKey64Fixed(val_col, r);
        uint64_t h64 = 0ULL;
        if constexpr (kMode0) {
            const uint64_t k0 =
                kSingleGroup ? ord
                             : ((static_cast<uint64_t>(gid) << 32u) | (ord & 0xFFFFFFFFULL));
            h64 = SplitMix64(k0);
        } else {
            h64 = CombineHash64(SplitMix64(static_cast<uint64_t>(gid)), SplitMix64(ord));
        }
        if (h64 == 0ULL) h64 = 1ULL;
        if (super_mask != 0u && (static_cast<uint32_t>(h64 >> 48u) & super_mask) != super_id) {
            continue;
        }
        const uint32_t p = static_cast<uint32_t>((h64 >> 55u) & p_mask);
        atomicAdd(&s_hist[p], 1u);
    }
    __syncthreads();
    for (uint32_t p = tid; p < num_parts; p += kBlockThreads) {
        d_block_hist[static_cast<uint64_t>(p) * static_cast<uint64_t>(gridDim.x) + blockIdx.x] =
            s_hist[p];
    }
}

__global__ void SumAvgDistExtractOffKernel(const uint32_t *d_boff, uint32_t num_parts,
                                           uint32_t num_blocks, uint32_t *d_part_off) {
    const uint32_t p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p <= num_parts) {
        d_part_off[p] = d_boff[static_cast<uint64_t>(p) * static_cast<uint64_t>(num_blocks)];
    }
}

template <bool kMode0, bool kSingleGroup>
__global__ void SumAvgDistScatterKernel(GaggDeviceCol val_col, const uint64_t *global_filter,
                                        const uint64_t *agg_filter,
                                        const uint32_t *d_row_gids_or_null, uint64_t num_rows,
                                        uint32_t num_groups, uint32_t num_parts,
                                        uint32_t super_mask, uint32_t super_id,
                                        const uint32_t *d_block_off, uint64_t *d_out_k0,
                                        uint32_t *d_out_gid) {
    constexpr uint32_t kItemsPerThread = 4u;
    constexpr uint32_t kTileRows = kBlockThreads * kItemsPerThread;
    constexpr bool kHasGid = (!kMode0 && !kSingleGroup);
    (void)d_out_gid;

    __shared__ uint32_t s_cur[kSumAvgDistMaxParts];
    __shared__ uint32_t s_tile_cnt[kSumAvgDistMaxParts];
    __shared__ uint32_t s_tile_off[kSumAvgDistMaxParts + 1u];
    __shared__ uint32_t s_gbase[kSumAvgDistMaxParts];
    __shared__ uint64_t s_buf_k0[kTileRows];
    __shared__ uint32_t s_buf_gid[kHasGid ? kTileRows : 1u];
    __shared__ uint16_t s_buf_part[kTileRows];

    const uint32_t tid = threadIdx.x;
    const uint32_t p_mask = num_parts - 1u;
    for (uint32_t p = tid; p < num_parts; p += kBlockThreads) {
        s_cur[p] =
            d_block_off[static_cast<uint64_t>(p) * static_cast<uint64_t>(gridDim.x) + blockIdx.x];
    }
    __syncthreads();

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);

    for (uint64_t base = row_begin; base < row_end; base += kTileRows) {
        for (uint32_t p = tid; p < num_parts; p += kBlockThreads) s_tile_cnt[p] = 0u;
        __syncthreads();

        uint64_t rk0[kItemsPerThread];
        uint32_t rgid[kItemsPerThread];
        uint32_t rloc[kItemsPerThread];
        uint16_t rpart[kItemsPerThread];
        uint8_t rvalid[kItemsPerThread];

#pragma unroll
        for (uint32_t t = 0u; t < kItemsPerThread; ++t) {
            rvalid[t] = 0u;
            const uint64_t r = base + static_cast<uint64_t>(t) * kBlockThreads + tid;
            if (r < row_end) {
                uint32_t gid = 0u;
                bool ok = true;
                if (d_row_gids_or_null != nullptr) {
                    gid = StreamLoadU32(&d_row_gids_or_null[r]);
                    if (gid == kInvalidGroupId || (!kSingleGroup && gid >= num_groups)) ok = false;
                    if constexpr (kSingleGroup) gid = 0u;
                } else if (global_filter != nullptr && !RowIsValid(global_filter, r)) {
                    ok = false;
                }
                if (ok && agg_filter != nullptr && !RowIsValid(agg_filter, r)) ok = false;
                if (ok && ColRowValidFixed(val_col, r)) {
                    const uint64_t ord = EncodeTotalOrderKey64Fixed(val_col, r);
                    uint64_t k0 = ord;
                    uint64_t h64 = 0ULL;
                    if constexpr (kMode0) {
                        k0 = kSingleGroup
                                 ? ord
                                 : ((static_cast<uint64_t>(gid) << 32u) | (ord & 0xFFFFFFFFULL));
                        h64 = SplitMix64(k0);
                    } else {
                        h64 = CombineHash64(SplitMix64(static_cast<uint64_t>(gid)), SplitMix64(ord));
                    }
                    if (h64 == 0ULL) h64 = 1ULL;
                    if (super_mask == 0u ||
                        (static_cast<uint32_t>(h64 >> 48u) & super_mask) == super_id) {
                        const uint32_t p = static_cast<uint32_t>((h64 >> 55u) & p_mask);
                        rk0[t] = k0;
                        rgid[t] = gid;
                        rpart[t] = static_cast<uint16_t>(p);
                        rloc[t] = atomicAdd(&s_tile_cnt[p], 1u);
                        rvalid[t] = 1u;
                    }
                }
            }
        }
        __syncthreads();

        if (tid == 0u) {
            uint32_t off = 0u;
            for (uint32_t p = 0u; p < num_parts; ++p) {
                const uint32_t c = s_tile_cnt[p];
                s_tile_off[p] = off;
                s_gbase[p] = s_cur[p];
                s_cur[p] += c;
                off += c;
            }
            s_tile_off[num_parts] = off;
        }
        __syncthreads();

        const uint32_t tile_valid = s_tile_off[num_parts];
        if (tile_valid == 0u) continue;

#pragma unroll
        for (uint32_t t = 0u; t < kItemsPerThread; ++t) {
            if (rvalid[t] != 0u) {
                const uint32_t p = rpart[t];
                const uint32_t pos = s_tile_off[p] + rloc[t];
                s_buf_k0[pos] = rk0[t];
                if constexpr (kHasGid) s_buf_gid[pos] = rgid[t];
                s_buf_part[pos] = static_cast<uint16_t>(p);
            }
        }
        __syncthreads();

        for (uint32_t j = tid; j < tile_valid; j += kBlockThreads) {
            const uint32_t p = s_buf_part[j];
            const uint32_t dst = s_gbase[p] + (j - s_tile_off[p]);
            d_out_k0[dst] = s_buf_k0[j];
            if constexpr (kHasGid) d_out_gid[dst] = s_buf_gid[j];
        }
        __syncthreads();
    }
}

// Phase 1: Insert-only L2-resident hash dedup (zero writes to output accumulators so
// skewed-partition sub-splitting retries never leave partial state).
template <bool kMode0, bool kSingleGroup>
__launch_bounds__(256, 4)
__global__ void SumAvgDistInsertKernel(const uint64_t *d_part_k0, const uint32_t *d_part_gid,
                                       const uint32_t *d_part_off, const uint32_t *d_part_ids,
                                       uint32_t part_id_base, uint32_t sub_mask, uint32_t sub_id,
                                       uint64_t *d_batch_main, uint64_t *d_batch_v0,
                                       uint32_t *d_batch_sent, uint64_t part_ht_cap,
                                       uint64_t max_probe, uint32_t *d_overflow) {
    (void)d_part_gid;
    (void)d_batch_v0;
    (void)d_batch_sent;

    const uint32_t b = blockIdx.y;
    const uint32_t p = (d_part_ids != nullptr) ? d_part_ids[part_id_base + b] : (part_id_base + b);
    const uint32_t p_begin = d_part_off[p];
    const uint32_t p_end = d_part_off[p + 1u];
    const uint64_t np = static_cast<uint64_t>(p_end - p_begin);
    if (np == 0ULL) return;

    const uint64_t base_off = static_cast<uint64_t>(b) * part_ht_cap;
    uint64_t *d_main = d_batch_main + base_off;
    uint64_t *d_v0 = kMode0 ? nullptr : (d_batch_v0 + base_off);

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(np, row_begin, row_end);
    const uint64_t cap_mask = part_ht_cap - 1ULL;

    bool has_prev = false;
    uint64_t prev_k0 = 0ULL;
    uint32_t prev_gid = 0u;
    uint32_t iter = 0u;

    for (uint64_t li = row_begin + threadIdx.x; li < row_end; li += kBlockThreads, ++iter) {
        if ((iter & 15u) == 0u &&
            *reinterpret_cast<const volatile uint32_t *>(d_overflow) != 0u) {
            return;
        }
        const uint64_t gi = static_cast<uint64_t>(p_begin) + li;
        const uint64_t k0 = StreamLoadU64(&d_part_k0[gi]);
        const uint32_t gid =
            (kMode0 || kSingleGroup) ? 0u : StreamLoadU32(&d_part_gid[gi]);
        if (has_prev && k0 == prev_k0 && (kMode0 || kSingleGroup || gid == prev_gid)) continue;
        has_prev = true;
        prev_k0 = k0;
        prev_gid = gid;

        if constexpr (kMode0) {
            uint64_t h64 = SplitMix64(k0);
            if (h64 == 0ULL) h64 = 1ULL;
            if (sub_mask != 0u && (static_cast<uint32_t>(h64 >> 36u) & sub_mask) != sub_id) {
                continue;
            }
            if constexpr (kSingleGroup) {
                if (k0 == kEmptyInlineKey) {
                    if (*reinterpret_cast<const volatile uint32_t *>(&d_batch_sent[b]) == 0u) {
                        (void)atomicCAS(&d_batch_sent[b], 0u, 1u);
                    }
                    continue;
                }
            }
            uint64_t sl = h64 & cap_mask;
            bool ok = false;
            for (uint64_t step = 0ULL; step < max_probe; ++step) {
                const uint64_t cur = d_main[sl];
                if (cur == k0) {
                    ok = true;
                    break;
                }
                if (cur == kEmptyInlineKey) {
                    const uint64_t prev = AtomicCasU64(&d_main[sl], kEmptyInlineKey, k0);
                    if (prev == kEmptyInlineKey || prev == k0) {
                        ok = true;
                        break;
                    }
                }
                sl = (sl + 1ULL) & cap_mask;
            }
            if (!ok) {
                atomicOr(d_overflow, 1u);
                return;
            }
        } else {
            uint64_t h64 = CombineHash64(SplitMix64(static_cast<uint64_t>(gid)), SplitMix64(k0));
            if (h64 == 0ULL) h64 = 1ULL;
            if (sub_mask != 0u && (static_cast<uint32_t>(h64 >> 36u) & sub_mask) != sub_id) {
                continue;
            }
            const uint32_t tag31 = static_cast<uint32_t>(h64 >> 33u);
            const uint64_t desired_pending =
                (static_cast<uint64_t>(tag31) << 33u) |
                static_cast<uint64_t>(static_cast<uint32_t>(gi));
            const uint64_t desired_ready =
                (static_cast<uint64_t>(tag31) << 33u) | (1ULL << 32u) |
                static_cast<uint64_t>(gid);

            uint64_t sl = h64 & cap_mask;
            bool ok = false;
            for (uint64_t step = 0ULL; step < max_probe; ++step) {
                uint64_t cur = AtomicLoadAcquireU64(&d_main[sl]);
                if (cur == kEmptyEntryU64) {
                    const uint64_t prev =
                        AtomicCasU64(&d_main[sl], kEmptyEntryU64, desired_pending);
                    if (prev == kEmptyEntryU64) {
                        d_v0[sl] = k0;
                        AtomicStoreReleaseU64(&d_main[sl], desired_ready);
                        ok = true;
                        break;
                    }
                    cur = (((prev >> 32u) & 1ULL) != 0ULL) ? AtomicLoadAcquireU64(&d_main[sl])
                                                           : prev;
                }
                if (static_cast<uint32_t>(cur >> 33u) == tag31) {
                    if (((cur >> 32u) & 1ULL) != 0ULL) {
                        if (static_cast<uint32_t>(cur & 0xFFFFFFFFULL) == gid &&
                            *reinterpret_cast<const volatile uint64_t *>(&d_v0[sl]) == k0) {
                            ok = true;
                            break;
                        }
                    } else {
                        const uint32_t cgi = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
                        if (d_part_gid[cgi] == gid && d_part_k0[cgi] == k0) {
                            ok = true;
                            break;
                        }
                    }
                }
                sl = (sl + 1ULL) & cap_mask;
            }
            if (!ok) {
                atomicOr(d_overflow, 1u);
                return;
            }
        }
    }
}

// Phase 2: Coalesced scan of L2-resident dedup HT to accumulate SUM & COUNT per unique (gid, key).
template <bool kMode0, bool kSingleGroup>
__global__ void SumAvgDistAccumHTKernel(const uint64_t *d_batch_main, const uint64_t *d_batch_v0,
                                        const uint32_t *d_batch_sent, uint64_t part_ht_cap,
                                        int32_t src_dtype, uint8_t is_float_in, uint64_t *d_lo,
                                        uint64_t *d_hi, uint64_t *d_ext, double *d_fsum,
                                        uint64_t *d_cnt, const uint32_t *d_overflow) {
    if (*reinterpret_cast<const volatile uint32_t *>(d_overflow) != 0u) return;
    (void)d_batch_v0;
    (void)d_batch_sent;

    const uint32_t b = blockIdx.y;
    const uint64_t base_off = static_cast<uint64_t>(b) * part_ht_cap;
    const uint64_t *d_main = d_batch_main + base_off;
    const uint64_t *d_v0 = kMode0 ? nullptr : (d_batch_v0 + base_off);
    const uint32_t tid = threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;

    if constexpr (kSingleGroup) {
        __shared__ uint64_t s_lo[kBlockThreads];
        __shared__ uint64_t s_hi[kBlockThreads];
        __shared__ uint64_t s_ext[kBlockThreads];
        __shared__ double s_fsum[kBlockThreads];
        __shared__ uint64_t s_cnt[kBlockThreads];

        uint64_t loc_lo = 0ULL;
        uint64_t loc_hi = 0ULL;
        uint64_t loc_ext = 0ULL;
        double loc_fsum = 0.0;
        uint64_t loc_cnt = 0ULL;

        for (uint64_t sl = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + tid;
             sl < part_ht_cap; sl += stride) {
            const uint64_t cur = d_main[sl];
            if (cur == kEmptyInlineKey) continue;
            if (is_float_in != 0u) {
                loc_fsum += DecodeOrderKey64AsDouble(src_dtype, cur);
            } else {
                LocalAddI128To192(loc_lo, loc_hi, loc_ext, DecodeOrderKey64AsI128(src_dtype, cur));
            }
            ++loc_cnt;
        }
        if constexpr (kMode0) {
            if (blockIdx.x == 0u && tid == 0u && d_batch_sent[b] != 0u) {
                if (is_float_in != 0u) {
                    loc_fsum += DecodeOrderKey64AsDouble(src_dtype, kEmptyInlineKey);
                } else {
                    LocalAddI128To192(loc_lo, loc_hi, loc_ext,
                                      DecodeOrderKey64AsI128(src_dtype, kEmptyInlineKey));
                }
                ++loc_cnt;
            }
        }

        s_lo[tid] = loc_lo;
        s_hi[tid] = loc_hi;
        s_ext[tid] = loc_ext;
        s_fsum[tid] = loc_fsum;
        s_cnt[tid] = loc_cnt;
        __syncthreads();
        for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
            if (tid < s) {
                if (is_float_in != 0u) {
                    s_fsum[tid] += s_fsum[tid + s];
                } else {
                    LocalAdd192To192(s_lo[tid], s_hi[tid], s_ext[tid], s_lo[tid + s],
                                     s_hi[tid + s], s_ext[tid + s]);
                }
                s_cnt[tid] += s_cnt[tid + s];
            }
            __syncthreads();
        }
        if (tid == 0u && s_cnt[0] != 0ULL) {
            if (is_float_in != 0u) {
                AtomicAddF64(&d_fsum[0], s_fsum[0]);
            } else {
                AtomicAddI192Checked(&d_lo[0], &d_hi[0], &d_ext[0], s_lo[0], s_hi[0], s_ext[0]);
            }
            AtomicAddU64(&d_cnt[0], s_cnt[0]);
        }
    } else {
        for (uint64_t sl = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + tid;
             sl < part_ht_cap; sl += stride) {
            const uint64_t cur = d_main[sl];
            if constexpr (kMode0) {
                if (cur == kEmptyInlineKey) continue;
                const uint32_t gid = static_cast<uint32_t>(cur >> 32u);
                const uint64_t ord = cur & 0xFFFFFFFFULL;
                if (is_float_in != 0u) {
                    AtomicAddF64(&d_fsum[gid], DecodeOrderKey64AsDouble(src_dtype, ord));
                } else {
                    AtomicAddI128Checked(&d_lo[gid], &d_hi[gid], &d_ext[gid],
                                         DecodeOrderKey64AsI128(src_dtype, ord));
                }
                AtomicAddU64(&d_cnt[gid], 1ULL);
            } else {
                if (cur == kEmptyEntryU64) continue;
                const uint32_t gid = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
                const uint64_t ord = d_v0[sl];
                if (is_float_in != 0u) {
                    AtomicAddF64(&d_fsum[gid], DecodeOrderKey64AsDouble(src_dtype, ord));
                } else {
                    AtomicAddI128Checked(&d_lo[gid], &d_hi[gid], &d_ext[gid],
                                         DecodeOrderKey64AsI128(src_dtype, ord));
                }
                AtomicAddU64(&d_cnt[gid], 1ULL);
            }
        }
    }
}

int32_t TryRunL2PartitionedSumAvgDistinct(hipStream_t stream, uint8_t *h_meta,
                                          const GaggAggDesc &ad, const uint64_t *d_global_filter,
                                          const uint32_t *d_row_gids_or_null, uint64_t num_rows,
                                          uint64_t out_groups, bool is_float, uint64_t *d_lo,
                                          uint64_t *d_hi, uint64_t *d_ext, double *d_fsum,
                                          uint64_t *d_gcnt, ScratchBudgetTracker &tracker,
                                          bool &done_out) {
    done_out = false;
    if (num_rows < 16384ULL || num_rows >= static_cast<uint64_t>(kInvalidGroupId) ||
        out_groups == 0ULL || out_groups > static_cast<uint64_t>(kInvalidGroupId) ||
        ad.val_col.is_flex_varchar != 0u || ad.val_col.data == nullptr ||
        !IsFixed64EncodableDType(ad.val_col.dtype)) {
        return TENZZA_AGG_OK;
    }

    const bool single_g = (out_groups == 1ULL);
    const bool mode0 = single_g || Is32BitOrNarrowerDType(ad.val_col.dtype);
    const uint64_t item_bytes = mode0 ? sizeof(uint64_t) : (sizeof(uint64_t) + sizeof(uint32_t));
    const uint64_t slot_bytes = mode0 ? sizeof(uint64_t) : (2ULL * sizeof(uint64_t));

    int32_t cur_dev = 0;
    if (hipGetDevice(&cur_dev) != hipSuccess || cur_dev < 0) {
        (void)hipGetLastError();
        cur_dev = 0;
    }
    const auto &prof = tenzza::runtime::hw::GetGpuDeviceProfile(cur_dev);
    const uint64_t l2_target = prof.L2PartitionTargetBytes();
    const uint32_t sm_cnt = std::max<uint32_t>(1u, prof.multiprocessor_count);

    uint64_t eff_free = 0ULL;
    uint64_t scratch_cap = ComputeAggEffectiveFreeVram(cur_dev, prof, eff_free);
    if (eff_free == 0ULL) scratch_cap = 0ULL;
    if (tracker.budget_bytes > 0ULL) {
        const uint64_t rem = (tracker.budget_bytes > tracker.current_bytes)
                                 ? (tracker.budget_bytes - tracker.current_bytes)
                                 : 0ULL;
        scratch_cap = std::min<uint64_t>(scratch_cap, rem);
    }

    // Bound peak transient scatter allocation (<= 512 MiB and <= 60% scratch_cap) using super-passes
    // so SUM/AVG(DISTINCT) never spikes VRAM or triggers resident store eviction.
    const uint64_t scatter_cap = std::min<uint64_t>((scratch_cap * 3ULL) / 5ULL, 512ULL << 20);
    uint32_t num_super = 1u;
    while (num_super < 16u &&
           ((num_rows + num_super - 1ULL) / num_super) * item_bytes + (16ULL << 20) > scatter_cap) {
        num_super <<= 1u;
    }
    const uint64_t est_super_rows = (num_rows + num_super - 1ULL) / num_super;
    if (est_super_rows * item_bytes + (8ULL << 20) > scratch_cap ||
        (tracker.budget_bytes > 0ULL &&
         !tracker.CanReserve(est_super_rows * item_bytes + (8ULL << 20)))) {
        return TENZZA_AGG_OK;
    }

    uint32_t num_parts = kSumAvgDistMinParts;
    const uint32_t max_parts =
        (est_super_rows >= 8000000ULL) ? kSumAvgDistMaxParts
                                       : ((est_super_rows >= 1000000ULL) ? 256u : 128u);
    while (num_parts < max_parts) {
        const uint64_t est_np =
            std::max<uint64_t>(128ULL, (est_super_rows + num_parts - 1ULL) / num_parts);
        if (NextPow2(est_np * 2ULL) * slot_bytes <= std::max<uint64_t>(l2_target / 2ULL, 1ULL << 20)) {
            break;
        }
        num_parts <<= 1u;
    }

    const uint32_t hist_blocks = std::min<uint32_t>(
        kSumAvgDistMaxHistBlocks,
        std::min<uint32_t>(sm_cnt * 8u, std::max<uint32_t>(1u, GridBlocksFor(num_rows))));
    const size_t hist_len = static_cast<size_t>(num_parts) * static_cast<size_t>(hist_blocks);
    size_t scan_tmp = 0u;
    if (HipFail(tenzza::runtime::prim::ExclusiveSum(
            nullptr, scan_tmp, static_cast<const uint32_t *>(nullptr),
            static_cast<uint32_t *>(nullptr), hist_len + 1u, nullptr))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }

    DeviceBuf d_part_off, d_part_ids, d_overflow;
    if (!d_part_off.Alloc((num_parts + 1u) * sizeof(uint32_t), &tracker) ||
        !d_part_ids.Alloc(num_parts * sizeof(uint32_t), &tracker) ||
        !d_overflow.Alloc(sizeof(uint32_t), &tracker)) {
        return TENZZA_AGG_OK;
    }

    const uint64_t *agg_filter = (ad.has_filter != 0u) ? ad.filter_bits : nullptr;
    auto dispatch_mode = [&](auto &&fn) {
        if (mode0) {
            if (single_g) fn(std::true_type{}, std::true_type{});
            else fn(std::true_type{}, std::false_type{});
        } else {
            fn(std::false_type{}, std::false_type{});
        }
    };

    std::vector<uint32_t> h_part_off(num_parts + 1u, 0u);
    std::vector<uint32_t> normal_parts;
    std::vector<uint32_t> skewed_parts;
    normal_parts.reserve(num_parts);
    skewed_parts.reserve(num_parts);
    const uint32_t super_mask = num_super - 1u;

    for (uint32_t super_id = 0u; super_id < num_super; ++super_id) {
        DeviceBuf d_part_k0, d_part_gid;
        StreamSyncGuard super_guard;
        uint32_t total_passing = 0u;
        {
            DeviceBuf d_hist, d_boff, d_scan_tmp;
            StreamSyncGuard hist_guard;
            if (!d_hist.Alloc((hist_len + 1u) * sizeof(uint32_t), &tracker) ||
                !d_boff.Alloc((hist_len + 1u) * sizeof(uint32_t), &tracker) ||
                !d_scan_tmp.Alloc(std::max<size_t>(kScratchAlign, scan_tmp), &tracker)) {
                return TENZZA_AGG_OK;
            }
            hist_guard.Arm(stream);
            if (HipFail(hipMemsetAsync(d_hist.As<uint32_t>() + hist_len, 0, sizeof(uint32_t),
                                       stream))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            dispatch_mode([&](auto m0, auto sg) {
                SumAvgDistHistKernel<decltype(m0)::value, decltype(sg)::value>
                    <<<hist_blocks, kBlockThreads, 0, stream>>>(
                        ad.val_col, d_global_filter, agg_filter, d_row_gids_or_null, num_rows,
                        static_cast<uint32_t>(out_groups), num_parts, super_mask, super_id,
                        d_hist.As<uint32_t>());
            });
            size_t st = d_scan_tmp.bytes;
            if (HipFail(hipGetLastError()) ||
                HipFail(tenzza::runtime::prim::ExclusiveSum(
                    d_scan_tmp.ptr, st, d_hist.As<uint32_t>(), d_boff.As<uint32_t>(),
                    hist_len + 1u, stream))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            SumAvgDistExtractOffKernel<<<(num_parts + 256u) / 256u, 256u, 0, stream>>>(
                d_boff.As<uint32_t>(), num_parts, hist_blocks, d_part_off.As<uint32_t>());
            const size_t poff_bytes = (num_parts + 1u) * sizeof(uint32_t);
            if (HipFail(hipGetLastError()) ||
                HipFail(hipMemcpyAsync(h_meta, d_part_off.ptr, poff_bytes, hipMemcpyDeviceToHost,
                                       stream)) ||
                !SyncExtStream(stream)) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            hist_guard.Disarm();
            std::memcpy(h_part_off.data(), h_meta, poff_bytes);
            total_passing = h_part_off[num_parts];
            if (total_passing == 0u) continue;

            d_hist.Reset();
            d_scan_tmp.Reset();

            const size_t tp = static_cast<size_t>(total_passing);
            if (!d_part_k0.Alloc(tp * sizeof(uint64_t), &tracker) ||
                (!mode0 && !d_part_gid.Alloc(tp * sizeof(uint32_t), &tracker))) {
                return TENZZA_AGG_OK;
            }
            hist_guard.Arm(stream);
            super_guard.Arm(stream);
            dispatch_mode([&](auto m0, auto sg) {
                SumAvgDistScatterKernel<decltype(m0)::value, decltype(sg)::value>
                    <<<hist_blocks, kBlockThreads, 0, stream>>>(
                        ad.val_col, d_global_filter, agg_filter, d_row_gids_or_null, num_rows,
                        static_cast<uint32_t>(out_groups), num_parts, super_mask, super_id,
                        d_boff.As<uint32_t>(), d_part_k0.As<uint64_t>(),
                        mode0 ? nullptr : d_part_gid.As<uint32_t>());
            });
            if (HipFail(hipGetLastError()) || !SyncExtStream(stream)) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            hist_guard.Disarm();
        }

        uint64_t rem_budget = scratch_cap / 2ULL;
        if (tracker.budget_bytes > 0ULL) {
            const uint64_t tr_rem = (tracker.budget_bytes > tracker.current_bytes)
                                        ? (tracker.budget_bytes - tracker.current_bytes)
                                        : 0ULL;
            rem_budget = std::min<uint64_t>(rem_budget, tr_rem);
        }
        uint64_t max_single_ht_cap = 256ULL;
        const uint64_t max_single_ws =
            std::min<uint64_t>(rem_budget, std::max<uint64_t>(l2_target * 2ULL, 64ULL << 20));
        while ((max_single_ht_cap << 1u) * slot_bytes <= max_single_ws &&
               max_single_ht_cap < (1ULL << 25u)) {
            max_single_ht_cap <<= 1u;
        }
        uint64_t normal_cap_limit = 256ULL;
        const uint64_t normal_ws_lim =
            std::min<uint64_t>(max_single_ws, std::max<uint64_t>(l2_target, 16ULL << 20));
        while ((normal_cap_limit << 1u) * slot_bytes <= normal_ws_lim &&
               normal_cap_limit < max_single_ht_cap) {
            normal_cap_limit <<= 1u;
        }

        normal_parts.clear();
        skewed_parts.clear();
        uint32_t normal_max_np = 0u;
        for (uint32_t p = 0u; p < num_parts; ++p) {
            const uint32_t np = h_part_off[p + 1u] - h_part_off[p];
            if (np == 0u) continue;
            const uint64_t need_cap =
                NextPow2(std::max<uint64_t>(64ULL, static_cast<uint64_t>(np) * 2ULL));
            if (need_cap <= normal_cap_limit) {
                normal_parts.push_back(p);
                if (np > normal_max_np) normal_max_np = np;
            } else {
                skewed_parts.push_back(p);
            }
        }

        if (!normal_parts.empty()) {
            const uint64_t part_ht_cap =
                NextPow2(std::max<uint64_t>(64ULL, static_cast<uint64_t>(normal_max_np) * 2ULL));
            const uint64_t per_part_ws = part_ht_cap * slot_bytes;
            if (per_part_ws > rem_budget) return TENZZA_AGG_OK;
            const uint32_t num_norm = static_cast<uint32_t>(normal_parts.size());
            uint32_t batch_cnt = 1u;
            while ((batch_cnt << 1u) <= num_norm &&
                   static_cast<uint64_t>(batch_cnt << 1u) * per_part_ws <= l2_target) {
                batch_cnt <<= 1u;
            }
            while (batch_cnt > 1u &&
                   (static_cast<uint64_t>(batch_cnt) * per_part_ws > rem_budget ||
                    (tracker.budget_bytes > 0ULL &&
                     !tracker.CanReserve(static_cast<uint64_t>(batch_cnt) * per_part_ws + 4096ULL)))) {
                batch_cnt >>= 1u;
            }
            const uint64_t total_slots = static_cast<uint64_t>(batch_cnt) * part_ht_cap;
            DeviceBuf d_bmain, d_bv0, d_bsent;
            StreamSyncGuard ng;
            if (!d_bmain.Alloc(static_cast<size_t>(total_slots) * sizeof(uint64_t), &tracker) ||
                (!mode0 &&
                 !d_bv0.Alloc(static_cast<size_t>(total_slots) * sizeof(uint64_t), &tracker)) ||
                (mode0 &&
                 !d_bsent.Alloc(static_cast<size_t>(batch_cnt) * sizeof(uint32_t), &tracker))) {
                return TENZZA_AGG_OK;
            }
            ng.Arm(stream);
            if (!StageH2DAsync(d_part_ids.ptr, normal_parts.data(),
                               static_cast<size_t>(num_norm) * sizeof(uint32_t), stream) ||
                HipFail(hipMemsetAsync(d_overflow.ptr, 0, sizeof(uint32_t), stream))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            const uint32_t iblocks = std::max<uint32_t>(
                1u, std::min<uint32_t>(
                        (sm_cnt * 4u + batch_cnt - 1u) / batch_cnt,
                        std::max<uint32_t>(1u, GridBlocksFor(std::max<uint32_t>(1u, normal_max_np)))));
            const uint32_t ablocks = std::max<uint32_t>(
                1u, std::min<uint32_t>((sm_cnt * 4u + batch_cnt - 1u) / batch_cnt,
                                       std::max<uint32_t>(1u, GridBlocksFor(part_ht_cap))));
            for (uint32_t b_start = 0u; b_start < num_norm; b_start += batch_cnt) {
                const uint32_t cur_b = std::min<uint32_t>(batch_cnt, num_norm - b_start);
                const uint64_t cur_slots = static_cast<uint64_t>(cur_b) * part_ht_cap;
                if (HipFail(hipMemsetAsync(d_bmain.ptr, 0xFF,
                                           static_cast<size_t>(cur_slots) * sizeof(uint64_t),
                                           stream)) ||
                    (mode0 &&
                     HipFail(hipMemsetAsync(d_bsent.ptr, 0,
                                            static_cast<size_t>(cur_b) * sizeof(uint32_t), stream)))) {
                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                }
                dispatch_mode([&](auto m0, auto sg) {
                    SumAvgDistInsertKernel<decltype(m0)::value, decltype(sg)::value>
                        <<<dim3(iblocks, cur_b, 1u), kBlockThreads, 0, stream>>>(
                            d_part_k0.As<uint64_t>(), mode0 ? nullptr : d_part_gid.As<uint32_t>(),
                            d_part_off.As<uint32_t>(), d_part_ids.As<uint32_t>(), b_start, 0u, 0u,
                            d_bmain.As<uint64_t>(), d_bv0.ptr ? d_bv0.As<uint64_t>() : nullptr,
                            d_bsent.ptr ? d_bsent.As<uint32_t>() : nullptr, part_ht_cap,
                            part_ht_cap, d_overflow.As<uint32_t>());
                    SumAvgDistAccumHTKernel<decltype(m0)::value, decltype(sg)::value>
                        <<<dim3(ablocks, cur_b, 1u), kBlockThreads, 0, stream>>>(
                            d_bmain.As<uint64_t>(), d_bv0.ptr ? d_bv0.As<uint64_t>() : nullptr,
                            d_bsent.ptr ? d_bsent.As<uint32_t>() : nullptr, part_ht_cap,
                            ad.val_col.dtype, is_float ? 1u : 0u, d_lo, d_hi, d_ext, d_fsum, d_gcnt,
                            d_overflow.As<uint32_t>());
                });
                if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            uint32_t ovf = 0u;
            if (HipFail(hipMemcpyAsync(h_meta, d_overflow.ptr, sizeof(uint32_t),
                                       hipMemcpyDeviceToHost, stream)) ||
                !SyncExtStream(stream)) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            ng.Disarm();
            std::memcpy(&ovf, h_meta, sizeof(uint32_t));
            if (ovf != 0u) return TENZZA_AGG_OK;
        }

        for (const uint32_t sp : skewed_parts) {
            const uint32_t np = h_part_off[sp + 1u] - h_part_off[sp];
            const uint64_t exact_cap =
                NextPow2(std::max<uint64_t>(64ULL, static_cast<uint64_t>(np) * 2ULL));
            const uint64_t skew_cap = std::min<uint64_t>(exact_cap, max_single_ht_cap);
            const bool guaranteed_fit = (skew_cap >= exact_cap);
            DeviceBuf d_bmain, d_bv0, d_bsent;
            StreamSyncGuard sg_skew;
            if (!d_bmain.Alloc(static_cast<size_t>(skew_cap) * sizeof(uint64_t), &tracker) ||
                (!mode0 && !d_bv0.Alloc(static_cast<size_t>(skew_cap) * sizeof(uint64_t), &tracker)) ||
                (mode0 && !d_bsent.Alloc(sizeof(uint32_t), &tracker))) {
                return TENZZA_AGG_OK;
            }
            sg_skew.Arm(stream);
            const uint32_t iblocks = std::max<uint32_t>(
                1u, std::min<uint32_t>(sm_cnt * 8u, std::max<uint32_t>(1u, GridBlocksFor(np))));
            const uint32_t ablocks = std::max<uint32_t>(
                1u, std::min<uint32_t>(sm_cnt * 8u, std::max<uint32_t>(1u, GridBlocksFor(skew_cap))));
            bool skew_ok = false;
            const uint32_t max_sub = guaranteed_fit ? 1u : 64u;
            for (uint32_t sub_cnt = 1u; sub_cnt <= max_sub; sub_cnt <<= 1u) {
                const uint32_t sub_mask = sub_cnt - 1u;
                const uint64_t max_probe =
                    guaranteed_fit ? skew_cap : std::min<uint64_t>(skew_cap, 512ULL);
                // First verify ALL sub-passes fit (Phase 1 only) before committing Phase 2?
                // Even simpler: each sub-pass inserts independently into the HT, verifies ovf == 0,
                // and if ANY sub-pass overflows we need to know before accumulating any sub-pass!
                // Check sub_id == 0..sub_cnt-1 cleanly: for sub_cnt == 1 (common), 1 check suffices.
                // For sub_cnt > 1, a sub-pass that fails on sub_id > 0 would have already accumulated
                // sub_id < failed unless we check fit first OR only commit once all sub-passes fit!
                bool all_fit = true;
                if (sub_cnt == 1u) {
                    if (HipFail(hipMemsetAsync(d_overflow.ptr, 0, sizeof(uint32_t), stream)) ||
                        HipFail(hipMemsetAsync(d_bmain.ptr, 0xFF,
                                               static_cast<size_t>(skew_cap) * sizeof(uint64_t),
                                               stream)) ||
                        (mode0 && HipFail(hipMemsetAsync(d_bsent.ptr, 0, sizeof(uint32_t), stream)))) {
                        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                    }
                    dispatch_mode([&](auto m0, auto sg) {
                        SumAvgDistInsertKernel<decltype(m0)::value, decltype(sg)::value>
                            <<<dim3(iblocks, 1u, 1u), kBlockThreads, 0, stream>>>(
                                d_part_k0.As<uint64_t>(),
                                mode0 ? nullptr : d_part_gid.As<uint32_t>(),
                                d_part_off.As<uint32_t>(), nullptr, sp, 0u, 0u,
                                d_bmain.As<uint64_t>(),
                                d_bv0.ptr ? d_bv0.As<uint64_t>() : nullptr,
                                d_bsent.ptr ? d_bsent.As<uint32_t>() : nullptr, skew_cap, max_probe,
                                d_overflow.As<uint32_t>());
                        SumAvgDistAccumHTKernel<decltype(m0)::value, decltype(sg)::value>
                            <<<dim3(ablocks, 1u, 1u), kBlockThreads, 0, stream>>>(
                                d_bmain.As<uint64_t>(),
                                d_bv0.ptr ? d_bv0.As<uint64_t>() : nullptr,
                                d_bsent.ptr ? d_bsent.As<uint32_t>() : nullptr, skew_cap,
                                ad.val_col.dtype, is_float ? 1u : 0u, d_lo, d_hi, d_ext, d_fsum,
                                d_gcnt, d_overflow.As<uint32_t>());
                    });
                    uint32_t ovf = 0u;
                    if (HipFail(hipGetLastError()) ||
                        HipFail(hipMemcpyAsync(h_meta, d_overflow.ptr, sizeof(uint32_t),
                                               hipMemcpyDeviceToHost, stream)) ||
                        !SyncExtStream(stream)) {
                        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                    }
                    std::memcpy(&ovf, h_meta, sizeof(uint32_t));
                    all_fit = (ovf == 0u);
                } else {
                    // For sub_cnt > 1: first verify every sub_id fits (zero output mutation),
                    // then accumulate all sub_ids cleanly.
                    for (uint32_t sub_id = 0u; sub_id < sub_cnt; ++sub_id) {
                        if (HipFail(hipMemsetAsync(d_overflow.ptr, 0, sizeof(uint32_t), stream)) ||
                            HipFail(hipMemsetAsync(d_bmain.ptr, 0xFF,
                                                   static_cast<size_t>(skew_cap) * sizeof(uint64_t),
                                                   stream)) ||
                            (mode0 &&
                             HipFail(hipMemsetAsync(d_bsent.ptr, 0, sizeof(uint32_t), stream)))) {
                            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                        }
                        dispatch_mode([&](auto m0, auto sg) {
                            SumAvgDistInsertKernel<decltype(m0)::value, decltype(sg)::value>
                                <<<dim3(iblocks, 1u, 1u), kBlockThreads, 0, stream>>>(
                                    d_part_k0.As<uint64_t>(),
                                    mode0 ? nullptr : d_part_gid.As<uint32_t>(),
                                    d_part_off.As<uint32_t>(), nullptr, sp, sub_mask, sub_id,
                                    d_bmain.As<uint64_t>(),
                                    d_bv0.ptr ? d_bv0.As<uint64_t>() : nullptr,
                                    d_bsent.ptr ? d_bsent.As<uint32_t>() : nullptr, skew_cap,
                                    max_probe, d_overflow.As<uint32_t>());
                        });
                        uint32_t ovf = 0u;
                        if (HipFail(hipGetLastError()) ||
                            HipFail(hipMemcpyAsync(h_meta, d_overflow.ptr, sizeof(uint32_t),
                                                   hipMemcpyDeviceToHost, stream)) ||
                            !SyncExtStream(stream)) {
                            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                        }
                        std::memcpy(&ovf, h_meta, sizeof(uint32_t));
                        if (ovf != 0u) {
                            all_fit = false;
                            break;
                        }
                    }
                    if (all_fit) {
                        if (HipFail(hipMemsetAsync(d_overflow.ptr, 0, sizeof(uint32_t), stream))) {
                            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                        }
                        for (uint32_t sub_id = 0u; sub_id < sub_cnt; ++sub_id) {
                            if (HipFail(hipMemsetAsync(
                                    d_bmain.ptr, 0xFF,
                                    static_cast<size_t>(skew_cap) * sizeof(uint64_t), stream)) ||
                                (mode0 && HipFail(hipMemsetAsync(d_bsent.ptr, 0, sizeof(uint32_t),
                                                                 stream)))) {
                                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                            }
                            dispatch_mode([&](auto m0, auto sg) {
                                SumAvgDistInsertKernel<decltype(m0)::value, decltype(sg)::value>
                                    <<<dim3(iblocks, 1u, 1u), kBlockThreads, 0, stream>>>(
                                        d_part_k0.As<uint64_t>(),
                                        mode0 ? nullptr : d_part_gid.As<uint32_t>(),
                                        d_part_off.As<uint32_t>(), nullptr, sp, sub_mask, sub_id,
                                        d_bmain.As<uint64_t>(),
                                        d_bv0.ptr ? d_bv0.As<uint64_t>() : nullptr,
                                        d_bsent.ptr ? d_bsent.As<uint32_t>() : nullptr, skew_cap,
                                        skew_cap, d_overflow.As<uint32_t>());
                                SumAvgDistAccumHTKernel<decltype(m0)::value, decltype(sg)::value>
                                    <<<dim3(ablocks, 1u, 1u), kBlockThreads, 0, stream>>>(
                                        d_bmain.As<uint64_t>(),
                                        d_bv0.ptr ? d_bv0.As<uint64_t>() : nullptr,
                                        d_bsent.ptr ? d_bsent.As<uint32_t>() : nullptr, skew_cap,
                                        ad.val_col.dtype, is_float ? 1u : 0u, d_lo, d_hi, d_ext,
                                        d_fsum, d_gcnt, d_overflow.As<uint32_t>());
                            });
                            if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                        }
                        uint32_t ovf = 0u;
                        if (HipFail(hipMemcpyAsync(h_meta, d_overflow.ptr, sizeof(uint32_t),
                                                   hipMemcpyDeviceToHost, stream)) ||
                            !SyncExtStream(stream)) {
                            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                        }
                        std::memcpy(&ovf, h_meta, sizeof(uint32_t));
                        if (ovf != 0u) {
                            sg_skew.Disarm();
                            return TENZZA_AGG_OK;
                        }
                    }
                }
                if (all_fit) {
                    skew_ok = true;
                    break;
                }
            }
            sg_skew.Disarm();
            if (!skew_ok) return TENZZA_AGG_OK;
        }
        super_guard.Disarm();
    }

    done_out = true;
    return TENZZA_AGG_OK;
}

int32_t EvalSumAvgDistinctAgg(hipStream_t stream, uint8_t *h_meta, const GaggAggDesc &ad,
                              const uint64_t *d_global_filter, const uint32_t *d_row_gids_or_null,
                              uint64_t num_rows, uint64_t out_groups, TenzzaColumnView *dst,
                              ScratchBudgetTracker &tracker) {
    if (!dst->d_data) return TENZZA_AGG_ERR_INVALID_ARG;
    if (num_rows == 0ULL) return WriteAllNullColumn(stream, h_meta, out_groups, dst, tracker);

    const bool is_avg = (ad.agg_op == TENZZA_AGG_OP_AVG_DISTINCT);
    const bool is_float = IsFloatDType(ad.val_col.dtype);
    const bool is_i128 = (ad.val_col.dtype == TENZZA_DTYPE_I128);

    DeviceBuf d_lo, d_hi, d_ext, d_fsum, d_gcnt, d_flags;
    if (!d_gcnt.Alloc(static_cast<size_t>(out_groups) * sizeof(uint64_t), &tracker) ||
        !d_flags.Alloc(sizeof(uint32_t) * 2u, &tracker)) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    if (is_float) {
        if (!d_fsum.Alloc(static_cast<size_t>(out_groups) * sizeof(double), &tracker) ||
            HipFail(hipMemsetAsync(d_fsum.ptr, 0,
                                   static_cast<size_t>(out_groups) * sizeof(double), stream))) {
            return TENZZA_AGG_ERR_DEVICE_ALLOC;
        }
    } else {
        if (!d_lo.Alloc(static_cast<size_t>(out_groups) * sizeof(uint64_t), &tracker) ||
            !d_hi.Alloc(static_cast<size_t>(out_groups) * sizeof(uint64_t), &tracker) ||
            !d_ext.Alloc(static_cast<size_t>(out_groups) * sizeof(uint64_t), &tracker) ||
            HipFail(hipMemsetAsync(d_lo.ptr, 0,
                                   static_cast<size_t>(out_groups) * sizeof(uint64_t), stream)) ||
            HipFail(hipMemsetAsync(d_hi.ptr, 0,
                                   static_cast<size_t>(out_groups) * sizeof(uint64_t), stream)) ||
            HipFail(hipMemsetAsync(d_ext.ptr, 0,
                                   static_cast<size_t>(out_groups) * sizeof(uint64_t), stream))) {
            return TENZZA_AGG_ERR_DEVICE_ALLOC;
        }
    }
    if (HipFail(hipMemsetAsync(d_gcnt.ptr, 0,
                               static_cast<size_t>(out_groups) * sizeof(uint64_t), stream)) ||
        HipFail(hipMemsetAsync(d_flags.ptr, 0, sizeof(uint32_t) * 2u, stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }

    bool l2_done = false;
    if (!is_i128 && num_rows >= 16384ULL) {
        const int32_t l2_rc = TryRunL2PartitionedSumAvgDistinct(
            stream, h_meta, ad, d_global_filter, d_row_gids_or_null, num_rows, out_groups, is_float,
            d_lo.ptr ? d_lo.As<uint64_t>() : nullptr, d_hi.ptr ? d_hi.As<uint64_t>() : nullptr,
            d_ext.ptr ? d_ext.As<uint64_t>() : nullptr, d_fsum.ptr ? d_fsum.As<double>() : nullptr,
            d_gcnt.As<uint64_t>(), tracker, l2_done);
        if (l2_rc != TENZZA_AGG_OK) return l2_rc;
        if (!l2_done) {
            // Reset accumulators cleanly if L2 path declined partway (e.g. tight budget) before sort.
            if (is_float) {
                if (HipFail(hipMemsetAsync(d_fsum.ptr, 0,
                                           static_cast<size_t>(out_groups) * sizeof(double),
                                           stream))) {
                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                }
            } else if (HipFail(hipMemsetAsync(d_lo.ptr, 0,
                                              static_cast<size_t>(out_groups) * sizeof(uint64_t),
                                              stream)) ||
                       HipFail(hipMemsetAsync(d_hi.ptr, 0,
                                              static_cast<size_t>(out_groups) * sizeof(uint64_t),
                                              stream)) ||
                       HipFail(hipMemsetAsync(d_ext.ptr, 0,
                                              static_cast<size_t>(out_groups) * sizeof(uint64_t),
                                              stream))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            if (HipFail(hipMemsetAsync(d_gcnt.ptr, 0,
                                       static_cast<size_t>(out_groups) * sizeof(uint64_t),
                                       stream))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
        }
    }

    if (!l2_done) {
        const uint32_t rgrid =
            std::min<uint32_t>(kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(num_rows)));

        DeviceBuf d_cnt_dev;
        if (!d_cnt_dev.Alloc(sizeof(uint32_t), &tracker) ||
            HipFail(hipMemsetAsync(d_cnt_dev.ptr, 0, sizeof(uint32_t), stream))) {
            return TENZZA_AGG_ERR_DEVICE_ALLOC;
        }

        DeviceBuf d_sorted_gids;
        DeviceBuf d_sorted_keys;
        DeviceBuf d_sorted_rows;
        uint32_t vcnt = 0u;

        if (!is_i128) {
            DeviceBuf d_in_gids;
            DeviceBuf d_in_keys;
            if (!d_in_gids.Alloc(static_cast<size_t>(num_rows) * sizeof(uint32_t), &tracker) ||
                !d_in_keys.Alloc(static_cast<size_t>(num_rows) * sizeof(uint64_t), &tracker)) {
                return TENZZA_AGG_ERR_DEVICE_ALLOC;
            }
            ExtCompactValidRows64Kernel<false><<<rgrid, kBlockThreads, 0, stream>>>(
                ad.val_col, d_global_filter, ad.has_filter ? ad.filter_bits : nullptr,
                d_row_gids_or_null, num_rows, d_in_gids.As<uint32_t>(), d_in_keys.As<uint64_t>(),
                d_cnt_dev.As<uint32_t>());
            if (HipFail(hipGetLastError()) ||
                HipFail(hipMemcpyAsync(h_meta, d_cnt_dev.ptr, sizeof(uint32_t),
                                       hipMemcpyDeviceToHost, stream)) ||
                !SyncExtStream(stream)) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            std::memcpy(&vcnt, h_meta, sizeof(uint32_t));
            if (vcnt == 0u) return WriteAllNullColumn(stream, h_meta, out_groups, dst, tracker);
            const int32_t src = SortPairsByGidAndKey64(
                stream, vcnt, out_groups, d_in_gids.As<uint32_t>(), d_in_keys.As<uint64_t>(),
                d_sorted_gids, d_sorted_keys, tracker);
            if (src != TENZZA_AGG_OK) return src;
        } else {
            DeviceBuf d_in_gids;
            DeviceBuf d_in_rows;
            if (!d_in_gids.Alloc(static_cast<size_t>(num_rows) * sizeof(uint32_t), &tracker) ||
                !d_in_rows.Alloc(static_cast<size_t>(num_rows) * sizeof(uint32_t), &tracker)) {
                return TENZZA_AGG_ERR_DEVICE_ALLOC;
            }
            ExtCompactValidRowsIdKernel<<<rgrid, kBlockThreads, 0, stream>>>(
                ad.val_col, d_global_filter, ad.has_filter ? ad.filter_bits : nullptr,
                d_row_gids_or_null, num_rows, d_in_gids.As<uint32_t>(), d_in_rows.As<uint32_t>(),
                d_cnt_dev.As<uint32_t>());
            if (HipFail(hipGetLastError()) ||
                HipFail(hipMemcpyAsync(h_meta, d_cnt_dev.ptr, sizeof(uint32_t),
                                       hipMemcpyDeviceToHost, stream)) ||
                !SyncExtStream(stream)) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            std::memcpy(&vcnt, h_meta, sizeof(uint32_t));
            if (vcnt == 0u) return WriteAllNullColumn(stream, h_meta, out_groups, dst, tracker);
            const int32_t src = SortRowsByGidAndI128(
                stream, ad.val_col, vcnt, out_groups, d_in_gids.As<uint32_t>(),
                d_in_rows.As<uint32_t>(), d_sorted_gids, d_sorted_rows, tracker);
            if (src != TENZZA_AGG_OK) return src;
        }

        const uint32_t vgrid = std::max<uint32_t>(1u, GridBlocksFor(vcnt));
        const uint32_t *d_sg = (out_groups > 1ULL) ? d_sorted_gids.As<uint32_t>() : nullptr;
        if (!is_i128) {
            ExtAccumDistinctSorted64Kernel<<<vgrid, kBlockThreads, 0, stream>>>(
                d_sg, d_sorted_keys.As<uint64_t>(), vcnt, ad.val_col.dtype, is_float ? 1u : 0u,
                d_lo.As<uint64_t>(), d_hi.As<uint64_t>(), d_ext.As<uint64_t>(),
                d_fsum.As<double>(), d_gcnt.As<uint64_t>());
        } else {
            ExtAccumDistinctSorted128Kernel<<<vgrid, kBlockThreads, 0, stream>>>(
                ad.val_col, d_sg, d_sorted_rows.As<uint32_t>(), vcnt, d_lo.As<uint64_t>(),
                d_hi.As<uint64_t>(), d_ext.As<uint64_t>(), d_gcnt.As<uint64_t>());
        }
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }

    auto *fl = d_flags.As<uint32_t>();
    const uint32_t ggrid = std::max<uint32_t>(1u, GridBlocksFor(out_groups));
    ExtFinalizeSumAvgDistinctKernel<<<ggrid, kBlockThreads, 0, stream>>>(
        out_groups, is_avg ? 1u : 0u, is_float ? 1u : 0u, d_lo.As<uint64_t>(), d_hi.As<uint64_t>(),
        d_ext.As<uint64_t>(), d_fsum.As<double>(), d_gcnt.As<uint64_t>(), dst->d_data, dst->dtype,
        dst->d_valid_bits, &fl[0], &fl[1]);
    uint32_t h_fl[2] = {0u, 0u};
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(h_meta, fl, sizeof(h_fl), hipMemcpyDeviceToHost, stream)) ||
        !SyncExtStream(stream)) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    std::memcpy(h_fl, h_meta, sizeof(h_fl));
    if (h_fl[1] != 0u) return TENZZA_AGG_ERR_OVERFLOW;
    dst->row_count = out_groups;
    dst->has_nulls = (h_fl[0] != 0u) ? 1u : 0u;
    return TENZZA_AGG_OK;
}

// Prepares ephemeral per-query LocalDict hash tables for VNative VARCHAR grouping keys
// using hardware-agnostic scratch caps from tenzza::runtime::hw::GetGpuDeviceProfile.
void PrepareEphemeralKeyLocalDictHashes(
    int32_t device_id, uint32_t num_keys, const int32_t *key_flex_idx,
    std::vector<GaggFlexVarcharRef> &h_flex,
    const std::vector<const tenzza::storage::internal::GpuVarcharNativeCompCol *> &h_vnative_ptrs,
    const std::vector<uint8_t> &h_need_eh, GaggResolvedContext &ctx,
    ScratchBudgetTracker &tracker) {
    if (h_flex.empty() || num_keys == 0u || ctx.row_count == 0ULL) return;
    const auto &prof = tenzza::runtime::hw::GetGpuDeviceProfile(device_id);
    uint64_t eff_free = 0ULL;
    uint64_t scratch_cap = ComputeAggEffectiveFreeVram(device_id, prof, eff_free);
    if (eff_free == 0ULL) scratch_cap = 0ULL;
    if (tracker.budget_bytes > 0ULL) {
        const uint64_t rem = (tracker.budget_bytes > tracker.current_bytes)
                                 ? (tracker.budget_bytes - tracker.current_bytes)
                                 : 0ULL;
        scratch_cap = std::min<uint64_t>(scratch_cap, rem);
    }
    const uint64_t max_eph_bytes = std::min<uint64_t>(256ULL << 20u, scratch_cap / 8ULL);
    if (max_eph_bytes == 0ULL) return;

    for (uint32_t k = 0u; k < num_keys; ++k) {
        const int32_t fi_s = key_flex_idx[k];
        if (fi_s < 0) continue;
        const size_t fi = static_cast<size_t>(fi_s);
        if (fi >= h_need_eh.size() || h_need_eh[fi] == 0u) continue;
        const auto *vn = h_vnative_ptrs[fi];
        if (!vn || vn->num_segs == 0u || vn->h_segs.size() < vn->num_segs) continue;
        // Single-segment DICT_FSST has globally unique 1-to-1 integer codes, so SplitMix64(code)
        // hashes with zero ephemeral table memory; still record key_host_vnative for A7 Top-K.
        if (tenzza::storage::IsSingleSegDictFsst(*vn)) {
            ctx.key_host_vnative[k] = vn;
            continue;
        }

        bool reused = false;
        for (uint32_t prev_k = 0u; prev_k < k; ++prev_k) {
            if (ctx.key_host_vnative[prev_k] == vn &&
                ctx.key_ephemeral_dict_h64[prev_k] != nullptr) {
                const size_t pfi = static_cast<size_t>(key_flex_idx[prev_k]);
                h_flex[fi].d_ephemeral_dict_h64 = h_flex[pfi].d_ephemeral_dict_h64;
                h_flex[fi].d_ephemeral_seg_dict_base = h_flex[pfi].d_ephemeral_seg_dict_base;
                h_flex[fi].ephemeral_num_segs = h_flex[pfi].ephemeral_num_segs;
                ctx.key_host_vnative[k] = vn;
                ctx.key_ephemeral_dict_h64[k] = ctx.key_ephemeral_dict_h64[prev_k];
                ctx.key_ephemeral_dict_h64_mut[k] = ctx.key_ephemeral_dict_h64_mut[prev_k];
                ctx.key_ephemeral_ld_seg_ids[k] = ctx.key_ephemeral_ld_seg_ids[prev_k];
                ctx.key_ephemeral_ld_prefix[k] = ctx.key_ephemeral_ld_prefix[prev_k];
                ctx.key_ephemeral_num_ld_segs[k] = ctx.key_ephemeral_num_ld_segs[prev_k];
                ctx.key_ephemeral_total_entries[k] = ctx.key_ephemeral_total_entries[prev_k];
                ctx.key_ephemeral_hashes_deferred[k] = false; // materialized via prev_k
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
        uint32_t local_dict_segs = 0u;
        uint64_t total_entries = 0ULL;
        for (uint32_t s = 0u; s < vn->num_segs; ++s) {
            const auto &seg = vn->h_segs[s];
            if (tenzza::storage::IsStrictDictSeg(seg, vn->d_fsst_syms, vn->d_fsst_slens) &&
                seg.num_entries > 0u) {
                if (total_entries > 0x7FFFFFFFULL - static_cast<uint64_t>(seg.num_entries)) {
                    total_entries = 0ULL;
                    local_dict_segs = 0u;
                    break;
                }
                h_seg_meta[s] = static_cast<uint32_t>(total_entries);
                h_ld_seg_ids.push_back(s);
                total_entries += static_cast<uint64_t>(seg.num_entries);
                h_ld_prefix.push_back(static_cast<uint32_t>(total_entries));
                ++local_dict_segs;
            }
        }
        if (local_dict_segs == 0u || total_entries == 0ULL || total_entries > 67108864ULL ||
            total_entries > ctx.row_count) {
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
        if (!StageH2DAsync(d_seg_base_buf.ptr, h_seg_meta.data(), seg_meta_bytes, nullptr)) {
            continue;
        }
        ctx.pending_default_stream_work = true;
        const uint32_t *d_seg_base_ptr = d_seg_base_buf.As<uint32_t>();
        const uint32_t *d_ld_seg_ids = d_seg_base_ptr + vn->num_segs;
        const uint32_t *d_ld_prefix = d_ld_seg_ids + local_dict_segs;

        h_flex[fi].d_ephemeral_dict_h64 = d_dict_h64_buf.As<uint64_t>();
        h_flex[fi].d_ephemeral_seg_dict_base = d_seg_base_ptr;
        h_flex[fi].ephemeral_num_segs = vn->num_segs;

        ctx.key_host_vnative[k] = vn;
        ctx.key_ephemeral_dict_h64[k] = d_dict_h64_buf.As<uint64_t>();
        ctx.key_ephemeral_dict_h64_mut[k] = d_dict_h64_buf.As<uint64_t>();
        ctx.key_ephemeral_ld_seg_ids[k] = d_ld_seg_ids;
        ctx.key_ephemeral_ld_prefix[k] = d_ld_prefix;
        ctx.key_ephemeral_num_ld_segs[k] = local_dict_segs;
        ctx.key_ephemeral_total_entries[k] = static_cast<uint32_t>(total_entries);
        ctx.key_ephemeral_hashes_deferred[k] = true;

        ctx.owned_expr_bufs.push_back(std::move(d_seg_base_buf));
        ctx.owned_expr_bufs.push_back(std::move(d_dict_h64_buf));
    }
}

} // namespace
} // namespace tenzza::agg

// ---------------------------------------------------------------------------
// Public C ABI Entrypoint: tenzza_agg_eval_ext
// ---------------------------------------------------------------------------

extern "C" int32_t tenzza_agg_eval_ext(const TenzzaTableDesc *input_table,
                                                   const TenzzaAggPlanDesc *plan,
                                                   const TenzzaAggExtSpec *ext_specs_or_null,
                                                   TenzzaAggResultDesc *result_inout,
                                                   int32_t device_id) {
    using namespace tenzza::agg;
    if (!input_table || !plan || !result_inout) return TENZZA_AGG_ERR_INVALID_ARG;
    if (plan->num_keys > TENZZA_AGG_MAX_KEYS || plan->num_aggs == 0u ||
        plan->num_aggs > TENZZA_AGG_MAX_AGGS) {
        return TENZZA_AGG_ERR_INVALID_ARG;
    }
    if (plan->num_keys > 0u && !plan->keys) return TENZZA_AGG_ERR_INVALID_ARG;
    if (!plan->aggs || !result_inout->out_agg_cols) return TENZZA_AGG_ERR_INVALID_ARG;
    if (input_table->num_cols > 0u && !input_table->cols) return TENZZA_AGG_ERR_INVALID_ARG;
    if (input_table->row_count >= static_cast<uint64_t>(kEmptyRowId)) return TENZZA_AGG_ERR_OVERFLOW;
    if (plan->variant_hint < TENZZA_AGG_VARIANT_AUTO ||
        plan->variant_hint > TENZZA_AGG_VARIANT_L2_RADIX_BITMASK_DISTINCT) {
        return TENZZA_AGG_ERR_INVALID_ARG;
    }

    bool has_any_ext = false;
    for (uint32_t a = 0u; a < plan->num_aggs; ++a) {
        const int32_t op = plan->aggs[a].agg_op;
        if (!IsValidExtAggOp(op)) return TENZZA_AGG_ERR_INVALID_ARG;
        if (IsExtendedAggOp(op)) has_any_ext = true;
    }

    // Ordinary integer batches may explicitly choose the same A4 reducer.
    if (!has_any_ext && !CanRunSharedStandardA4(*input_table, *plan)) {
        return tenzza_agg_eval(input_table, plan, result_inout, device_id);
    }

    // Mandatory fail-closed non-binary collation & extended-spec argument validation.
    for (uint32_t k = 0u; k < plan->num_keys; ++k) {
        if (plan->keys[k].collation_is_non_binary != 0u) return TENZZA_AGG_ERR_NON_BINARY_COLLATION;
        if (plan->keys[k].is_expr != 0u && plan->keys[k].expr_program_or_null != nullptr &&
            plan->keys[k].expr_program_or_null->collation_is_non_binary != 0u) {
            return TENZZA_AGG_ERR_NON_BINARY_COLLATION;
        }
    }
    for (uint32_t a = 0u; a < plan->num_aggs; ++a) {
        const TenzzaAggSpec &as = plan->aggs[a];
        if (as.collation_is_non_binary != 0u) return TENZZA_AGG_ERR_NON_BINARY_COLLATION;
        if (as.has_expr_input != 0u && as.expr_input_or_null != nullptr &&
            as.expr_input_or_null->collation_is_non_binary != 0u) {
            return TENZZA_AGG_ERR_NON_BINARY_COLLATION;
        }
        if (as.has_filter_mask != 0u && as.d_filter_bitmask_or_null == nullptr &&
            input_table->row_count > 0ULL) {
            return TENZZA_AGG_ERR_INVALID_ARG;
        }
        if (as.val_transform > TENZZA_AGG_VAL_VARCHAR_OCTET_LEN) return TENZZA_AGG_ERR_INVALID_ARG;
        if (as.agg_op == TENZZA_AGG_OP_COUNT_STAR && as.val_transform != TENZZA_AGG_VAL_IDENTITY) {
            return TENZZA_AGG_ERR_INVALID_ARG;
        }
        if (IsExtendedAggOp(as.agg_op) && as.val_transform != TENZZA_AGG_VAL_IDENTITY) {
            return TENZZA_AGG_ERR_UNSUPPORTED;
        }
        if (as.agg_op == TENZZA_AGG_OP_ARG_MIN || as.agg_op == TENZZA_AGG_OP_ARG_MAX ||
            as.agg_op == TENZZA_AGG_OP_ARG_MIN_NULL || as.agg_op == TENZZA_AGG_OP_ARG_MAX_NULL ||
            as.agg_op == TENZZA_AGG_OP_CORR || as.agg_op == TENZZA_AGG_OP_COVAR_POP ||
            as.agg_op == TENZZA_AGG_OP_COVAR_SAMP || ordered_float::Paired(as.agg_op)) {
            if (!ext_specs_or_null) return TENZZA_AGG_ERR_INVALID_ARG;
            const TenzzaAggExtSpec &es = ext_specs_or_null[a];
            if (es.order_col_is_non_binary_collation != 0u) {
                return TENZZA_AGG_ERR_NON_BINARY_COLLATION;
            }
            if (es.order_col_idx >= input_table->num_cols) return TENZZA_AGG_ERR_INVALID_ARG;
        } else if (as.agg_op == TENZZA_AGG_OP_QUANTILE_CONT ||
                   as.agg_op == TENZZA_AGG_OP_QUANTILE_DISC) {
            if (!ext_specs_or_null) return TENZZA_AGG_ERR_INVALID_ARG;
            const TenzzaAggExtSpec &es = ext_specs_or_null[a];
            if (es.order_col_is_non_binary_collation != 0u) {
                return TENZZA_AGG_ERR_NON_BINARY_COLLATION;
            }
            if (std::isnan(es.quantile_q) || es.quantile_q < 0.0 || es.quantile_q > 1.0) {
                return TENZZA_AGG_ERR_INVALID_ARG;
            }
        }
    }

    if (const int32_t drc = ValidateDevice(device_id); drc != TENZZA_AGG_OK) return drc;

    result_inout->out_num_groups = 0ULL;
    result_inout->executed_variant = TENZZA_AGG_VARIANT_AUTO;
    result_inout->spill_triggered = 0u;
    result_inout->partitions_processed = 0u;
    result_inout->peak_scratch_bytes = 0ULL;

    ScratchBudgetTracker tracker{};
    tracker.budget_bytes = plan->vram_budget_bytes;

    GaggResolvedContext ctx{};
    ctx.row_count = input_table->row_count;
    ctx.active_row_count = input_table->row_count;
    ctx.keys.num_keys = plan->num_keys;
    ctx.aggs.num_aggs = plan->num_aggs;
    ctx.aggs.global_filter = plan->d_global_filter_bitmask_or_null;

    std::vector<GaggFlexVarcharRef> h_flex;
    std::vector<const tenzza::storage::internal::GpuVarcharNativeCompCol *> h_vnative_ptrs;
    std::vector<uint8_t> h_need_eh;
    int32_t key_flex_idx[TENZZA_AGG_MAX_KEYS];
    int32_t agg_flex_idx[TENZZA_AGG_MAX_AGGS];
    int32_t ord_flex_idx[TENZZA_AGG_MAX_AGGS];
    GaggDeviceCol ext_order_cols[TENZZA_AGG_MAX_AGGS]{};
    for (uint32_t i = 0u; i < TENZZA_AGG_MAX_KEYS; ++i) key_flex_idx[i] = -1;
    for (uint32_t i = 0u; i < TENZZA_AGG_MAX_AGGS; ++i) {
        agg_flex_idx[i] = -1;
        ord_flex_idx[i] = -1;
    }

    for (uint32_t k = 0u; k < plan->num_keys; ++k) {
        const TenzzaAggKeySpec &ks = plan->keys[k];
        if (ks.is_expr != 0u) {
            const int32_t rc = EvalExtExprToTempView(ks.expr_program_or_null, input_table,
                                                     device_id, ctx, tracker, ctx.key_views[k]);
            if (rc != TENZZA_AGG_OK) return rc;
            ctx.keys.cols[k] = MakeDeviceCol(ctx.key_views[k]);
        } else {
            if (ks.col_idx >= input_table->num_cols) return TENZZA_AGG_ERR_INVALID_ARG;
            ctx.key_views[k] = input_table->cols[ks.col_idx];
            const int32_t rc = ResolveExtColumnView(
                ctx.key_views[k], ctx.row_count, device_id, ctx, h_flex, h_vnative_ptrs, h_need_eh,
                /*need_ephemeral_hash=*/true, key_flex_idx[k], ctx.keys.cols[k]);
            if (rc != TENZZA_AGG_OK) return rc;
        }
    }

    for (uint32_t a = 0u; a < plan->num_aggs; ++a) {
        const TenzzaAggSpec &as = plan->aggs[a];
        GaggAggDesc &ad = ctx.aggs.aggs[a];
        ad = GaggAggDesc{};
        ad.agg_op = as.agg_op;
        ad.distinct_tier_hint = as.distinct_tier_hint;
        ad.val_transform = as.val_transform;
        ad.has_filter =
            (as.has_filter_mask != 0u && as.d_filter_bitmask_or_null != nullptr) ? 1u : 0u;
        ad.filter_bits = ad.has_filter ? as.d_filter_bitmask_or_null : nullptr;

        if (as.agg_op != TENZZA_AGG_OP_COUNT_STAR) {
            if (as.has_expr_input != 0u) {
                const int32_t rc = EvalExtExprToTempView(as.expr_input_or_null, input_table,
                                                         device_id, ctx, tracker, ctx.agg_views[a]);
                if (rc != TENZZA_AGG_OK) return rc;
                ad.val_col = MakeDeviceCol(ctx.agg_views[a]);
            } else {
                if (as.value_col_idx >= input_table->num_cols) return TENZZA_AGG_ERR_INVALID_ARG;
                ctx.agg_views[a] = input_table->cols[as.value_col_idx];
                const int32_t rc = ResolveExtColumnView(
                    ctx.agg_views[a], ctx.row_count, device_id, ctx, h_flex, h_vnative_ptrs,
                    h_need_eh, /*need_ephemeral_hash=*/false, agg_flex_idx[a], ad.val_col);
                if (rc != TENZZA_AGG_OK) return rc;
                if (agg_flex_idx[a] >= 0) {
                    ad.host_vnative = h_vnative_ptrs[static_cast<size_t>(agg_flex_idx[a])];
                }
            }
            if (as.val_transform != TENZZA_AGG_VAL_IDENTITY) {
                if (ad.val_col.dtype != TENZZA_DTYPE_VARCHAR) return TENZZA_AGG_ERR_INVALID_ARG;
                ad.val_col.val_transform = as.val_transform;
            }
            const int32_t vdt = ad.val_col.dtype;
            if (ordered_float::Supported(as.agg_op)) {
                if (vdt != TENZZA_DTYPE_F64) return TENZZA_AGG_ERR_UNSUPPORTED;
                if (ordered_float::Paired(as.agg_op)) {
                    const auto &xv = input_table->cols[ext_specs_or_null[a].order_col_idx];
                    const int32_t rc = ResolveExtColumnView(xv, ctx.row_count, device_id, ctx, h_flex,
                        h_vnative_ptrs, h_need_eh, false, ord_flex_idx[a], ext_order_cols[a]);
                    if (rc != TENZZA_AGG_OK) return rc;
                    if (ext_order_cols[a].dtype != TENZZA_DTYPE_F64) return TENZZA_AGG_ERR_UNSUPPORTED;
                }
                continue;
            }
            switch (as.agg_op) {
            case TENZZA_AGG_OP_FSUM:
            case TENZZA_AGG_OP_FAVG:
                if (vdt != TENZZA_DTYPE_F64) return TENZZA_AGG_ERR_UNSUPPORTED;
                break;
            case TENZZA_AGG_OP_AVG_CHECKED_I128:
            case TENZZA_AGG_OP_SUM_CHECKED_I128:
            case TENZZA_AGG_OP_AVG_INTERVAL:
                if (vdt != TENZZA_DTYPE_I128) return TENZZA_AGG_ERR_UNSUPPORTED;
                break;
            case TENZZA_AGG_OP_AVG_TIMETZ:
                if (vdt != TENZZA_DTYPE_I64) return TENZZA_AGG_ERR_UNSUPPORTED;
                break;
            case TENZZA_AGG_OP_AVG_DISCRETE:
            case TENZZA_AGG_OP_AVG_DISTINCT_DISCRETE:
                if (vdt != TENZZA_DTYPE_I64 || result_inout->out_agg_cols[a].dtype != TENZZA_DTYPE_I64) {
                    return TENZZA_AGG_ERR_UNSUPPORTED;
                }
                ad.agg_op = as.agg_op == TENZZA_AGG_OP_AVG_DISCRETE ? TENZZA_AGG_OP_AVG
                                                                   : TENZZA_AGG_OP_AVG_DISTINCT;
                ad.is_int_avg = 1u;
                break;
            case TENZZA_AGG_OP_SUM_I128:
            case TENZZA_AGG_OP_SUM_F64:
            case TENZZA_AGG_OP_AVG:
            case TENZZA_AGG_OP_VAR_SAMP:
            case TENZZA_AGG_OP_VAR_POP:
            case TENZZA_AGG_OP_STDDEV_SAMP:
            case TENZZA_AGG_OP_STDDEV_POP:
                if (vdt == TENZZA_DTYPE_VARCHAR && ad.val_transform == TENZZA_AGG_VAL_IDENTITY) {
                    return TENZZA_AGG_ERR_UNSUPPORTED;
                }
                if (as.agg_op == TENZZA_AGG_OP_AVG &&
                    (IsIntegerDType(vdt) || vdt == TENZZA_DTYPE_I128 || vdt == TENZZA_DTYPE_BOOL ||
                     ad.val_transform != TENZZA_AGG_VAL_IDENTITY)) {
                    ad.is_int_avg = 1u;
                }
                break;
            case TENZZA_AGG_OP_ARG_MIN:
            case TENZZA_AGG_OP_ARG_MAX:
            case TENZZA_AGG_OP_ARG_MIN_NULL:
            case TENZZA_AGG_OP_ARG_MAX_NULL: {
                const TenzzaColumnView &ov = input_table->cols[ext_specs_or_null[a].order_col_idx];
                const int32_t orc = ResolveExtColumnView(
                    ov, ctx.row_count, device_id, ctx, h_flex, h_vnative_ptrs, h_need_eh,
                    /*need_ephemeral_hash=*/false, ord_flex_idx[a], ext_order_cols[a]);
                if (orc != TENZZA_AGG_OK) return orc;
                break;
            }
            case TENZZA_AGG_OP_BOOL_AND:
            case TENZZA_AGG_OP_BOOL_OR:
                if (vdt != TENZZA_DTYPE_BOOL && !IsBitwiseIntDType(vdt)) {
                    return TENZZA_AGG_ERR_UNSUPPORTED;
                }
                break;
            case TENZZA_AGG_OP_BIT_AND:
            case TENZZA_AGG_OP_BIT_OR:
            case TENZZA_AGG_OP_BIT_XOR:
                if (!IsBitwiseIntDType(vdt)) return TENZZA_AGG_ERR_UNSUPPORTED;
                break;
            case TENZZA_AGG_OP_SUM_DISTINCT:
            case TENZZA_AGG_OP_AVG_DISTINCT:
                if (!IsNumericFixedDType(vdt)) return TENZZA_AGG_ERR_UNSUPPORTED;
                break;
            case TENZZA_AGG_OP_QUANTILE_CONT:
                if (!IsNumericFixedDType(vdt) || vdt == TENZZA_DTYPE_BOOL) {
                    return TENZZA_AGG_ERR_UNSUPPORTED;
                }
                break;
            case TENZZA_AGG_OP_QUANTILE_DISC:
                if (!IsNumericFixedDType(vdt) && vdt != TENZZA_DTYPE_VARCHAR) {
                    return TENZZA_AGG_ERR_UNSUPPORTED;
                }
                break;
            case TENZZA_AGG_OP_CORR:
            case TENZZA_AGG_OP_COVAR_POP:
            case TENZZA_AGG_OP_COVAR_SAMP: {
                if (!IsNumericFixedDType(vdt)) return TENZZA_AGG_ERR_UNSUPPORTED;
                const TenzzaColumnView &xv = input_table->cols[ext_specs_or_null[a].order_col_idx];
                const int32_t xrc = ResolveExtColumnView(
                    xv, ctx.row_count, device_id, ctx, h_flex, h_vnative_ptrs, h_need_eh,
                    /*need_ephemeral_hash=*/false, ord_flex_idx[a], ext_order_cols[a]);
                if (xrc != TENZZA_AGG_OK) return xrc;
                if (!IsNumericFixedDType(ext_order_cols[a].dtype)) {
                    return TENZZA_AGG_ERR_UNSUPPORTED;
                }
                break;
            }
            case TENZZA_AGG_OP_APPROX_COUNT_DISTINCT:
                if (!IsNumericFixedDType(vdt) && vdt != TENZZA_DTYPE_VARCHAR) {
                    return TENZZA_AGG_ERR_UNSUPPORTED;
                }
                break;
            case TENZZA_AGG_OP_PRODUCT:
                if (!IsNumericFixedDType(vdt)) return TENZZA_AGG_ERR_UNSUPPORTED;
                break;
            case TENZZA_AGG_OP_ENTROPY:
                if (!IsNumericFixedDType(vdt) && vdt != TENZZA_DTYPE_VARCHAR) {
                    return TENZZA_AGG_ERR_UNSUPPORTED;
                }
                break;
            default:
                break;
            }
        }
    }

    if (!h_flex.empty()) {
        PrepareEphemeralKeyLocalDictHashes(device_id, plan->num_keys, key_flex_idx, h_flex,
                                           h_vnative_ptrs, h_need_eh, ctx, tracker);
        DeviceBuf flex_buf;
        const size_t nbytes = h_flex.size() * sizeof(GaggFlexVarcharRef);
        if (!flex_buf.Alloc(nbytes, &tracker)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
        if (!StageH2DAsync(flex_buf.ptr, h_flex.data(), nbytes, nullptr)) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        ctx.pending_default_stream_work = true;
        const auto *d_base = flex_buf.As<GaggFlexVarcharRef>();
        for (uint32_t k = 0u; k < plan->num_keys; ++k) {
            if (key_flex_idx[k] >= 0) ctx.keys.cols[k].d_flex = d_base + key_flex_idx[k];
        }
        for (uint32_t a = 0u; a < plan->num_aggs; ++a) {
            if (agg_flex_idx[a] >= 0) ctx.aggs.aggs[a].val_col.d_flex = d_base + agg_flex_idx[a];
            if (ord_flex_idx[a] >= 0) ext_order_cols[a].d_flex = d_base + ord_flex_idx[a];
        }
        ctx.owned_expr_bufs.push_back(std::move(flex_buf));
    }

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST, 4096u,
                                                   device_id);
    if (!sc || !sc.Ensure(4096u, 4096u, device_id)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    uint8_t *h_meta = sc.h_meta();
    if (!fence.Wait(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    ctx.pending_default_stream_work = false;

    const uint64_t num_rows = ctx.row_count;
    uint64_t out_groups = 0ULL;
    int32_t executed_variant = TENZZA_AGG_VARIANT_A0_TREE_RLE;
    DeviceBuf d_row_gids;
    DeviceBuf d_rep_rows;

    if (plan->num_keys == 0u) {
        if (result_inout->capacity_groups < 1ULL) {
            result_inout->out_num_groups = 1ULL;
            return TENZZA_AGG_ERR_BUFFER_TOO_SMALL;
        }
        out_groups = 1ULL;
        executed_variant = TENZZA_AGG_VARIANT_A0_TREE_RLE;
        if (result_inout->d_rep_row_ids_out != nullptr) {
            if (HipFail(hipMemsetAsync(result_inout->d_rep_row_ids_out, 0xFF, sizeof(uint32_t),
                                       stream))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
        }
    } else {
        executed_variant = TENZZA_AGG_VARIANT_A4_GLOBAL_HASH;
        if (num_rows == 0ULL) {
            const int32_t erc = FinalizeEmptyResult(stream, ctx, executed_variant, result_inout);
            result_inout->peak_scratch_bytes = tracker.peak_bytes;
            return erc;
        }

        // Materialize ephemeral LocalDict 64-bit hashes for VNative VARCHAR grouping keys on stream.
        for (uint32_t k = 0u; k < plan->num_keys; ++k) {
            if (ctx.key_ephemeral_hashes_deferred[k]) {
                if (!MaterializeDeferredLocalDictHashes(stream, ctx, k)) {
                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                }
            }
        }

        const uint64_t est_ndv = (plan->ndv_hint > 0ULL)
                                     ? std::min<uint64_t>(plan->ndv_hint, num_rows)
                                     : std::min<uint64_t>(num_rows, 65536ULL);
        uint64_t ht_cap = NextPow2(std::max<uint64_t>(64ULL, est_ndv * 2ULL));
        const uint64_t max_ht = NextPow2(std::max<uint64_t>(128ULL, num_rows * 4ULL));
        bool is_pair32 = false;
        bool use_inline64 = CanUseInlineFixed64Key(ctx.keys, is_pair32);

        DeviceBuf d_row_slots;
        if (!d_row_slots.Alloc(static_cast<size_t>(num_rows) * sizeof(uint32_t), &tracker)) {
            return TENZZA_AGG_ERR_DEVICE_ALLOC;
        }
        auto *d_flags = reinterpret_cast<uint32_t *>(sc.d_base());

        DeviceBuf d_entries;
        DeviceBuf d_inline_keys;
        DeviceBuf d_inline_rep;
        uint32_t found_groups = 0u;
        const uint32_t igrid =
            std::min<uint32_t>(kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(num_rows)));

        for (;;) {
            if (use_inline64 && ht_cap >= 0xFFFFFFFFULL) use_inline64 = false;
            if (use_inline64) {
                if (!d_inline_keys.Alloc(static_cast<size_t>(ht_cap) * sizeof(uint64_t), &tracker) ||
                    !d_inline_rep.Alloc(static_cast<size_t>(ht_cap + 1ULL) * sizeof(uint32_t),
                                        &tracker)) {
                    d_inline_keys.Reset();
                    d_inline_rep.Reset();
                    use_inline64 = false;
                }
            }
            if (!use_inline64) {
                if (!d_entries.Alloc(static_cast<size_t>(ht_cap) * sizeof(uint64_t), &tracker)) {
                    return TENZZA_AGG_ERR_DEVICE_ALLOC;
                }
            }
            const uint64_t max_probe =
                (ht_cap >= max_ht) ? ht_cap : std::min<uint64_t>(ht_cap, 256ULL);

            if (use_inline64) {
                const bool init_all_rep = KeysHaveFloatDType(ctx.keys);
                if (HipFail(hipMemsetAsync(d_inline_keys.ptr, 0xFF,
                                           static_cast<size_t>(ht_cap) * sizeof(uint64_t),
                                           stream)) ||
                    HipFail(hipMemsetAsync(
                        init_all_rep ? d_inline_rep.ptr
                                     : static_cast<void *>(d_inline_rep.As<uint32_t>() + ht_cap),
                        0xFF,
                        static_cast<size_t>(init_all_rep ? (ht_cap + 1ULL) : 1ULL) *
                            sizeof(uint32_t),
                        stream)) ||
                    HipFail(hipMemsetAsync(d_flags, 0, sizeof(uint32_t) * 2u, stream))) {
                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                }
                if (is_pair32) {
                    ExtInsertInline64Kernel<true><<<igrid, kBlockThreads, 0, stream>>>(
                        ctx.keys, ctx.aggs.global_filter, num_rows, d_inline_keys.As<uint64_t>(),
                        d_inline_rep.As<uint32_t>(), ht_cap, max_probe, d_row_slots.As<uint32_t>(),
                        &d_flags[0]);
                } else {
                    ExtInsertInline64Kernel<false><<<igrid, kBlockThreads, 0, stream>>>(
                        ctx.keys, ctx.aggs.global_filter, num_rows, d_inline_keys.As<uint64_t>(),
                        d_inline_rep.As<uint32_t>(), ht_cap, max_probe, d_row_slots.As<uint32_t>(),
                        &d_flags[0]);
                }
                ExtCountInline64Kernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)),
                                         kBlockThreads, 0, stream>>>(
                    d_inline_keys.As<uint64_t>(), d_inline_rep.As<uint32_t>(), ht_cap, &d_flags[1]);
            } else {
                if (HipFail(hipMemsetAsync(d_entries.ptr, 0xFF,
                                           static_cast<size_t>(ht_cap) * sizeof(uint64_t),
                                           stream)) ||
                    HipFail(hipMemsetAsync(d_flags, 0, sizeof(uint32_t) * 2u, stream))) {
                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                }
                ExtInsertGenericKernel<<<igrid, kBlockThreads, 0, stream>>>(
                    ctx.keys, ctx.aggs.global_filter, num_rows, d_entries.As<uint64_t>(),
                    ht_cap - 1ULL, max_probe, d_row_slots.As<uint32_t>(), &d_flags[0]);
                ExtCountGenericKernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)),
                                        kBlockThreads, 0, stream>>>(
                    d_entries.As<uint64_t>(), ht_cap, &d_flags[1]);
            }

            uint32_t h_f[2] = {0u, 0u};
            if (HipFail(hipGetLastError()) ||
                HipFail(hipMemcpyAsync(h_meta, d_flags, sizeof(h_f), hipMemcpyDeviceToHost,
                                       stream)) ||
                !SyncExtStream(stream)) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            std::memcpy(h_f, h_meta, sizeof(h_f));
            if (h_f[0] != 0u) {
                d_entries.Reset();
                d_inline_keys.Reset();
                d_inline_rep.Reset();
                const uint64_t grow_shift =
                    (ht_cap * 4ULL <= max_ht && ht_cap < num_rows) ? 2u : 1u;
                ht_cap <<= grow_shift;
                if (ht_cap > max_ht) return TENZZA_AGG_ERR_OVERFLOW;
                continue;
            }
            found_groups = h_f[1];
            break;
        }

        if (found_groups == 0u) {
            const int32_t erc = FinalizeEmptyResult(stream, ctx, executed_variant, result_inout);
            result_inout->peak_scratch_bytes = tracker.peak_bytes;
            return erc;
        }
        out_groups = static_cast<uint64_t>(found_groups);
        if (out_groups > result_inout->capacity_groups) {
            result_inout->out_num_groups = out_groups;
            return TENZZA_AGG_ERR_BUFFER_TOO_SMALL;
        }

        const size_t sg_count = static_cast<size_t>(use_inline64 ? (ht_cap + 1ULL) : ht_cap);
        DeviceBuf d_slot_gid;
        if (!d_slot_gid.Alloc(sg_count * sizeof(uint32_t), &tracker) ||
            !d_rep_rows.Alloc(static_cast<size_t>(out_groups) * sizeof(uint32_t), &tracker)) {
            return TENZZA_AGG_ERR_DEVICE_ALLOC;
        }
        if (HipFail(hipMemsetAsync(d_flags, 0, sizeof(uint32_t) * 2u, stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        const uint32_t cgrid =
            std::min<uint32_t>(kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(ht_cap)));
        if (use_inline64) {
            ExtCompactInline64Kernel<<<cgrid, kBlockThreads, 0, stream>>>(
                d_inline_keys.As<uint64_t>(), d_inline_rep.As<uint32_t>(), ht_cap,
                d_slot_gid.As<uint32_t>(), d_rep_rows.As<uint32_t>(), &d_flags[1]);
        } else {
            ExtCompactGenericKernel<<<cgrid, kBlockThreads, 0, stream>>>(
                d_entries.As<uint64_t>(), ht_cap, d_slot_gid.As<uint32_t>(),
                d_rep_rows.As<uint32_t>(), &d_flags[1]);
        }
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;

        ExtMapSlotsToGidsKernel<<<std::max<uint32_t>(1u, GridBlocksFor(num_rows)), kBlockThreads, 0,
                                  stream>>>(
            d_row_slots.As<uint32_t>(), d_slot_gid.As<uint32_t>(), num_rows,
            d_row_slots.As<uint32_t>());
        if (HipFail(hipGetLastError()) || !SyncExtStream(stream)) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        // Release hash table before per-aggregate sort/dedup scratch allocations.
        d_entries.Reset();
        d_inline_keys.Reset();
        d_inline_rep.Reset();
        d_slot_gid.Reset();
        d_row_gids = std::move(d_row_slots);

        if (result_inout->d_rep_row_ids_out != nullptr) {
            if (HipFail(hipMemcpyAsync(result_inout->d_rep_row_ids_out, d_rep_rows.ptr,
                                       static_cast<size_t>(out_groups) * sizeof(uint32_t),
                                       hipMemcpyDeviceToDevice, stream))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
        }
        if (result_inout->out_key_cols != nullptr) {
            for (uint32_t k = 0u; k < plan->num_keys; ++k) {
                const int32_t krc = GatherSingleColumnByRowIds(
                    stream, h_meta, ctx.keys.cols[k], d_rep_rows.As<uint32_t>(), out_groups,
                    &result_inout->out_key_cols[k], tracker);
                if (krc != TENZZA_AGG_OK) return krc;
            }
        }
    }

    const uint32_t *d_gids_ptr = (plan->num_keys > 0u) ? d_row_gids.As<uint32_t>() : nullptr;
    DeviceBuf ordered_rows;
    bool finished[TENZZA_AGG_MAX_AGGS]{};

    // Pass 0: Run batched BIVARIATE (CORR/COVAR) FIRST so sibling non-nullable VAR/STDDEV
    // on the same y/x columns fuse into the exact same single-pass AoS scan (zero 2nd pass!).
    for (uint32_t a = 0u; a < plan->num_aggs; ++a) {
        if (finished[a]) continue;
        const int32_t op = ctx.aggs.aggs[a].agg_op;
        if (op == TENZZA_AGG_OP_CORR || op == TENZZA_AGG_OP_COVAR_POP ||
            op == TENZZA_AGG_OP_COVAR_SAMP) {
            const int32_t brc = EvalBivariateAgg(
                stream, h_meta, ctx.aggs, ext_order_cols, a, d_gids_ptr,
                (plan->num_keys > 0u) ? d_rep_rows.As<uint32_t>() : nullptr,
                num_rows, out_groups, result_inout->out_agg_cols, finished, tracker);
            if (brc != TENZZA_AGG_OK) return brc;
        }
    }

    // Pass 1: Fused integral + checked I128 batch (shares same-column COUNT/SUM/AVG/BIT/BOOL).
    const int32_t folded = EvalExtIntegralBatch(stream, h_meta, ctx.aggs, d_gids_ptr, num_rows,
                                                out_groups, result_inout->out_agg_cols, finished,
                                                tracker);
    if (folded != TENZZA_AGG_OK) return folded;

    // Pass 2: Pipelined stall-free SMEM-accelerated batch for ALL remaining fixed algebraic ops
    // (COUNT*, COUNT, SUM_I128, SUM_F64, AVG, fixed/I128 MIN/MAX, VAR/STDDEV, BIT_*, BOOL_*).
    const int32_t alg_rc = EvalExtAlgebraicBatch(stream, h_meta, ctx.aggs, d_gids_ptr, num_rows,
                                                 out_groups, result_inout->out_agg_cols, finished,
                                                 tracker);
    if (alg_rc != TENZZA_AGG_OK) return alg_rc;

    // Pass 3: Remaining specialized aggregates (COUNT_DISTINCT, VARCHAR MIN/MAX, ARG_MIN/MAX,
    // FIRST/LAST/ANY_VALUE, ordered ops, SUM/AVG_DISTINCT, batched QUANTILE, batched BIVARIATE).
    for (uint32_t a = 0u; a < plan->num_aggs; ++a) {
        if (finished[a]) continue;
        const GaggAggDesc &ad = ctx.aggs.aggs[a];
        TenzzaColumnView *dst = &result_inout->out_agg_cols[a];
        int32_t arc = TENZZA_AGG_ERR_UNSUPPORTED;
        const int32_t op = ad.agg_op;
        if (ordered_float::Supported(op) || op == TENZZA_AGG_OP_FSUM || op == TENZZA_AGG_OP_FAVG ||
            op == TENZZA_AGG_OP_AVG_CHECKED_I128 || op == TENZZA_AGG_OP_SUM_CHECKED_I128 ||
            op == TENZZA_AGG_OP_AVG_TIMETZ || op == TENZZA_AGG_OP_AVG_INTERVAL) {
            arc = EvalOrderedAgg(stream, h_meta, ctx.aggs, a, d_gids_ptr, num_rows, out_groups,
                                 result_inout->out_agg_cols, finished, ordered_rows, tracker, ext_order_cols[a]);
            if (arc != TENZZA_AGG_OK) return arc;
            continue;
        }
        switch (ad.agg_op) {
        case TENZZA_AGG_OP_COUNT_DISTINCT:
        case TENZZA_AGG_OP_MIN:
        case TENZZA_AGG_OP_MAX:
            arc = EvalNonBatchedStandardAggExt(stream, h_meta, ad, ctx.aggs.global_filter,
                                               d_gids_ptr, num_rows, out_groups, dst, tracker);
            break;
        case TENZZA_AGG_OP_ARG_MIN:
        case TENZZA_AGG_OP_ARG_MAX:
        case TENZZA_AGG_OP_ARG_MIN_NULL:
        case TENZZA_AGG_OP_ARG_MAX_NULL:
            arc = EvalArgMinMaxAgg(stream, h_meta, ad, ext_order_cols[a], ctx.aggs.global_filter,
                                   d_gids_ptr, num_rows, out_groups, dst, tracker);
            break;
        case TENZZA_AGG_OP_FIRST:
        case TENZZA_AGG_OP_ANY_VALUE:
        case TENZZA_AGG_OP_LAST:
            arc = EvalOrdinalAgg(stream, h_meta, ad, ctx.aggs.global_filter, d_gids_ptr, num_rows,
                                 out_groups, dst, tracker);
            break;
        case TENZZA_AGG_OP_SUM_DISTINCT:
        case TENZZA_AGG_OP_AVG_DISTINCT:
            arc = EvalSumAvgDistinctAgg(stream, h_meta, ad, ctx.aggs.global_filter, d_gids_ptr,
                                        num_rows, out_groups, dst, tracker);
            break;
        case TENZZA_AGG_OP_QUANTILE_CONT:
        case TENZZA_AGG_OP_QUANTILE_DISC:
            arc = EvalQuantileBatch(stream, h_meta, ctx.aggs, ext_specs_or_null, a, d_gids_ptr,
                                    num_rows, out_groups, result_inout->out_agg_cols, finished,
                                    tracker);
            break;
        case TENZZA_AGG_OP_CORR:
        case TENZZA_AGG_OP_COVAR_POP:
        case TENZZA_AGG_OP_COVAR_SAMP:
            arc = EvalBivariateAgg(stream, h_meta, ctx.aggs, ext_order_cols, a, d_gids_ptr,
                                   (plan->num_keys > 0u) ? d_rep_rows.As<uint32_t>() : nullptr,
                                   num_rows, out_groups, result_inout->out_agg_cols, finished,
                                   tracker);
            break;
        case TENZZA_AGG_OP_APPROX_COUNT_DISTINCT:
            arc = EvalApproxCountDistinctAgg(stream, ad, ctx.aggs.global_filter, d_gids_ptr,
                                             num_rows, out_groups, dst, tracker);
            break;
        case TENZZA_AGG_OP_PRODUCT:
            arc = EvalProductAgg(stream, h_meta, ad, ctx.aggs.global_filter, d_gids_ptr, num_rows,
                                 out_groups, dst, tracker);
            break;
        case TENZZA_AGG_OP_ENTROPY:
            arc = EvalEntropyAgg(stream, h_meta, ad, ctx.aggs.global_filter, d_gids_ptr, num_rows,
                                 out_groups, dst, tracker);
            break;
        default:
            arc = TENZZA_AGG_ERR_INVALID_ARG;
            break;
        }
        if (arc != TENZZA_AGG_OK) return arc;
    }

    if (!SyncExtStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    result_inout->out_num_groups = out_groups;
    result_inout->executed_variant = executed_variant;
    result_inout->spill_triggered = 0u;
    result_inout->partitions_processed = 0u;
    result_inout->peak_scratch_bytes = tracker.peak_bytes;
    return TENZZA_AGG_OK;
}
