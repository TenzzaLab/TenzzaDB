// SPDX-License-Identifier: Apache-2.0
// Floating quantile selection changes are licensed under LicenseRef-MITNAR-1.0.
// Tier-1 GPU Multi-Point QUANTILE_CONT/DISC(x, [...]) & MODE(x):
//   - tenzza_agg_multi_quantile_mode_eval
// Branch-free pipeline: active non-null mask -> tenzza_sort_multi_key_filtered(gid, val) ->
// O(N) group boundaries & parallel per-slot quantile interpolation (NESTED_LIST) OR
// run-head compaction + block-reduced segmented argmax (DuckDB-exact earliest-row tie-break)
// + gather. Portable across NVIDIA CUDA and AMD ROCm HIP (zero CUB/rocPRIM headers).

#include "ops/agg/agg_multi_quantile_mode.hpp"
#include "ops/agg/quantile_selection.hpp"
#include "ops/agg/streaming_quantile.hpp"
#include "common/semantics/quantile_list.hpp"
#include "runtime/memory_arbitrator.hpp"

namespace tenzza::agg::t1 {
namespace {

constexpr uint32_t kModeHistSmemBins = 4096u;
constexpr uint32_t kModeHistCombSlots = 2048u;
constexpr uint64_t kModeHistMaxSpan = 65536ULL;
constexpr uint64_t kModeHistMaxGroups = 131072ULL;

int32_t EmitEmptyOrAllNullScalar(int32_t dtype,
                                 uint64_t num_groups,
                                 TenzzaColumnView *dst_out,
                                 int32_t device_id);

inline bool IsFixedIntModeDType(int32_t dt) {
    return dt == TENZZA_DTYPE_I8 || dt == TENZZA_DTYPE_I16 || dt == TENZZA_DTYPE_I32 ||
           dt == TENZZA_DTYPE_I64 || dt == TENZZA_DTYPE_U8 || dt == TENZZA_DTYPE_U16 ||
           dt == TENZZA_DTYPE_U32 || dt == TENZZA_DTYPE_U64;
}

__host__ __device__ __forceinline__ bool IsSignedIntModeDType(int32_t dt) {
    return dt == TENZZA_DTYPE_I8 || dt == TENZZA_DTYPE_I16 || dt == TENZZA_DTYPE_I32 ||
           dt == TENZZA_DTYPE_I64;
}

__device__ __forceinline__ uint64_t ReadAggIntOrderKeyDev(const AggColDev &col, uint64_t eff_row) {
    if (IsSignedIntModeDType(col.dtype)) {
        return static_cast<uint64_t>(ReadAggSignedI64Dev(col, eff_row)) ^ (1ULL << 63u);
    }
    return ReadAggUnsignedU64Dev(col, eff_row);
}

__device__ __forceinline__ void StoreAggIntOrderKeyDev(int32_t dtype,
                                                       void *dst,
                                                       uint64_t idx,
                                                       uint64_t key) {
    switch (dtype) {
    case TENZZA_DTYPE_I8:
        static_cast<int8_t *>(dst)[idx] = static_cast<int8_t>(static_cast<int64_t>(key ^ (1ULL << 63u)));
        break;
    case TENZZA_DTYPE_I16:
        static_cast<int16_t *>(dst)[idx] = static_cast<int16_t>(static_cast<int64_t>(key ^ (1ULL << 63u)));
        break;
    case TENZZA_DTYPE_I32:
        static_cast<int32_t *>(dst)[idx] = static_cast<int32_t>(static_cast<int64_t>(key ^ (1ULL << 63u)));
        break;
    case TENZZA_DTYPE_I64:
        static_cast<int64_t *>(dst)[idx] = static_cast<int64_t>(key ^ (1ULL << 63u));
        break;
    case TENZZA_DTYPE_U8:
        static_cast<uint8_t *>(dst)[idx] = static_cast<uint8_t>(key);
        break;
    case TENZZA_DTYPE_U16:
        static_cast<uint16_t *>(dst)[idx] = static_cast<uint16_t>(key);
        break;
    case TENZZA_DTYPE_U32:
        static_cast<uint32_t *>(dst)[idx] = static_cast<uint32_t>(key);
        break;
    case TENZZA_DTYPE_U64:
        static_cast<uint64_t *>(dst)[idx] = key;
        break;
    default:
        break;
    }
}

__global__ void ModeIntMinMaxKernel(const AggColDev *__restrict__ d_val_col,
                                    const uint32_t *__restrict__ d_group_ids_or_null,
                                    const uint64_t *__restrict__ d_filter_bits_or_null,
                                    uint64_t row_count,
                                    uint64_t num_groups,
                                    unsigned long long *__restrict__ d_min_k,
                                    unsigned long long *__restrict__ d_max_k,
                                    uint32_t *__restrict__ d_any_valid,
                                    uint32_t *__restrict__ d_oob_flag,
                                    const volatile uint32_t *d_abort_flag) {
    __shared__ uint64_t s_min[kBlockThreads];
    __shared__ uint64_t s_max[kBlockThreads];
    __shared__ uint32_t s_any[kBlockThreads];
    __shared__ uint32_t s_cancel;
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint64_t l_min = ~0ULL;
    uint64_t l_max = 0ULL;
    uint32_t l_any = 0u;
    uint32_t l_oob = 0u;
    uint32_t cancel_iter = 0u;

    for (uint64_t blk = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; blk < row_count;
         blk += block_stride, ++cancel_iter) {
        if (cancel_iter > 0u && (cancel_iter & 511u) == 0u) {
            if (tid == 0u) {
                s_cancel = tenzza::runtime::DeviceCancelFlagTripped(d_abort_flag) ? 1u : 0u;
            }
            __syncthreads();
            if (s_cancel != 0u) return;
        }
        const uint64_t row = blk + tid;
        if (row < row_count) {
            if (d_group_ids_or_null != nullptr &&
                static_cast<uint64_t>(d_group_ids_or_null[row]) >= num_groups) {
                l_oob = 1u;
            } else if ((d_filter_bits_or_null == nullptr ||
                        BitmaskValid(d_filter_bits_or_null, row)) &&
                       AggColRowIsValidDev(*d_val_col, row)) {
                uint64_t eff = row;
                if (RemapAggRow(d_val_col->indexed_row_ids, eff)) {
                    const uint64_t k = ReadAggIntOrderKeyDev(*d_val_col, eff);
                    if (k < l_min) l_min = k;
                    if (k > l_max) l_max = k;
                    l_any = 1u;
                }
            }
        }
    }

    s_min[tid] = l_min;
    s_max[tid] = l_max;
    s_any[tid] = l_any;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) {
            if (s_any[tid + s] != 0u) {
                if (s_any[tid] == 0u) {
                    s_min[tid] = s_min[tid + s];
                    s_max[tid] = s_max[tid + s];
                    s_any[tid] = 1u;
                } else {
                    if (s_min[tid + s] < s_min[tid]) s_min[tid] = s_min[tid + s];
                    if (s_max[tid + s] > s_max[tid]) s_max[tid] = s_max[tid + s];
                }
            }
        }
        __syncthreads();
    }
    if (tid == 0u && s_any[0] != 0u) {
        atomicMin(d_min_k, static_cast<unsigned long long>(s_min[0]));
        atomicMax(d_max_k, static_cast<unsigned long long>(s_max[0]));
        atomicOr(d_any_valid, 1u);
    }
    if (l_oob != 0u) atomicOr(d_oob_flag, 1u);
}

__global__ void ModeIntHistSmallSmemKernel(const AggColDev *__restrict__ d_val_col,
                                           const uint32_t *__restrict__ d_group_ids_or_null,
                                           const uint64_t *__restrict__ d_filter_bits_or_null,
                                           uint64_t row_count,
                                           uint64_t min_k,
                                           uint32_t span,
                                           uint32_t hist_elems,
                                           uint32_t *__restrict__ d_hist,
                                           const volatile uint32_t *d_abort_flag) {
    __shared__ uint32_t s_hist[kModeHistSmemBins];
    __shared__ uint32_t s_cancel;
    const uint32_t tid = threadIdx.x;
    for (uint32_t b = tid; b < hist_elems; b += kBlockThreads) s_hist[b] = 0u;
    __syncthreads();

    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint32_t cancel_iter = 0u;
    for (uint64_t blk = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; blk < row_count;
         blk += block_stride, ++cancel_iter) {
        if (cancel_iter > 0u && (cancel_iter & 511u) == 0u) {
            if (tid == 0u) {
                s_cancel = tenzza::runtime::DeviceCancelFlagTripped(d_abort_flag) ? 1u : 0u;
            }
            __syncthreads();
            if (s_cancel != 0u) return;
        }
        const uint64_t row = blk + tid;
        if (row < row_count &&
            (d_filter_bits_or_null == nullptr || BitmaskValid(d_filter_bits_or_null, row)) &&
            AggColRowIsValidDev(*d_val_col, row)) {
            uint64_t eff = row;
            if (RemapAggRow(d_val_col->indexed_row_ids, eff)) {
                const uint32_t gid = (d_group_ids_or_null != nullptr) ? d_group_ids_or_null[row] : 0u;
                const uint32_t bin =
                    static_cast<uint32_t>(ReadAggIntOrderKeyDev(*d_val_col, eff) - min_k);
                atomicAdd(&s_hist[gid * span + bin], 1u);
            }
        }
    }
    __syncthreads();
    for (uint32_t b = tid; b < hist_elems; b += kBlockThreads) {
        const uint32_t c = s_hist[b];
        if (c != 0u) atomicAdd(&d_hist[b], c);
    }
}

__global__ void ModeIntHistScatterKernel(const AggColDev *__restrict__ d_val_col,
                                         const uint32_t *__restrict__ d_group_ids_or_null,
                                         const uint64_t *__restrict__ d_filter_bits_or_null,
                                         uint64_t row_count,
                                         uint64_t min_k,
                                         uint64_t span,
                                         uint32_t *__restrict__ d_hist,
                                         const volatile uint32_t *d_abort_flag) {
    __shared__ uint32_t s_key[kModeHistCombSlots];
    __shared__ uint32_t s_cnt[kModeHistCombSlots];
    __shared__ uint32_t s_cancel;
    const uint32_t tid = threadIdx.x;
    for (uint32_t b = tid; b < kModeHistCombSlots; b += kBlockThreads) {
        s_key[b] = 0xFFFFFFFFu;
        s_cnt[b] = 0u;
    }
    __syncthreads();

    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint32_t cancel_iter = 0u;
    for (uint64_t blk = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; blk < row_count;
         blk += block_stride, ++cancel_iter) {
        if (cancel_iter > 0u && (cancel_iter & 511u) == 0u) {
            if (tid == 0u) {
                s_cancel = tenzza::runtime::DeviceCancelFlagTripped(d_abort_flag) ? 1u : 0u;
            }
            __syncthreads();
            if (s_cancel != 0u) return;
        }
        const uint64_t row = blk + tid;
        if (row < row_count &&
            (d_filter_bits_or_null == nullptr || BitmaskValid(d_filter_bits_or_null, row)) &&
            AggColRowIsValidDev(*d_val_col, row)) {
            uint64_t eff = row;
            if (RemapAggRow(d_val_col->indexed_row_ids, eff)) {
                const uint32_t gid =
                    (d_group_ids_or_null != nullptr) ? d_group_ids_or_null[row] : 0u;
                const uint32_t idx = static_cast<uint32_t>(
                    static_cast<uint64_t>(gid) * span +
                    (ReadAggIntOrderKeyDev(*d_val_col, eff) - min_k));
                const uint32_t h = (idx * 2654435761u) >> 21u;
                const uint32_t prev = atomicCAS(&s_key[h], 0xFFFFFFFFu, idx);
                if (prev == 0xFFFFFFFFu || prev == idx) {
                    atomicAdd(&s_cnt[h], 1u);
                } else {
                    atomicAdd(&d_hist[idx], 1u);
                }
            }
        }
    }
    __syncthreads();
    for (uint32_t b = tid; b < kModeHistCombSlots; b += kBlockThreads) {
        const uint32_t c = s_cnt[b];
        if (c != 0u) atomicAdd(&d_hist[s_key[b]], c);
    }
}

__global__ void ModeIntArgmaxHistKernel(const uint32_t *__restrict__ d_hist,
                                        uint64_t num_groups,
                                        uint64_t min_k,
                                        uint64_t span,
                                        int32_t dtype,
                                        void *__restrict__ d_out_data,
                                        uint8_t *__restrict__ d_valid_u8,
                                        uint32_t *__restrict__ d_tied_cnt,
                                        uint32_t *__restrict__ d_any_null,
                                        uint32_t *__restrict__ d_any_tie) {
    __shared__ uint32_t s_cnt[kBlockThreads];
    __shared__ uint32_t s_bin[kBlockThreads];
    __shared__ uint8_t s_tie[kBlockThreads];
    const uint32_t tid = threadIdx.x;

    for (uint64_t g = static_cast<uint64_t>(blockIdx.x); g < num_groups; g += gridDim.x) {
        const uint32_t *row_hist = d_hist + g * span;
        uint32_t best_c = 0u;
        uint32_t best_b = 0u;
        uint8_t tied = 0u;
        for (uint64_t b = tid; b < span; b += kBlockThreads) {
            const uint32_t c = row_hist[b];
            if (c > best_c) {
                best_c = c;
                best_b = static_cast<uint32_t>(b);
                tied = 0u;
            } else if (c == best_c && best_c > 0u) {
                tied = 1u;
                if (static_cast<uint32_t>(b) < best_b) best_b = static_cast<uint32_t>(b);
            }
        }
        s_cnt[tid] = best_c;
        s_bin[tid] = best_b;
        s_tie[tid] = tied;
        __syncthreads();

        for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
            if (tid < s) {
                const uint32_t cb = s_cnt[tid + s];
                const uint32_t ca = s_cnt[tid];
                if (cb > ca) {
                    s_cnt[tid] = cb;
                    s_bin[tid] = s_bin[tid + s];
                    s_tie[tid] = s_tie[tid + s];
                } else if (cb == ca && ca > 0u) {
                    s_tie[tid] = 1u;
                    if (s_bin[tid + s] < s_bin[tid]) s_bin[tid] = s_bin[tid + s];
                }
            }
            __syncthreads();
        }

        if (tid == 0u) {
            if (s_cnt[0] == 0u) {
                StoreAggIntOrderKeyDev(dtype, d_out_data, g,
                                       IsSignedIntModeDType(dtype) ? (1ULL << 63u) : 0ULL);
                d_valid_u8[g] = 0u;
                d_tied_cnt[g] = 0u;
                atomicOr(d_any_null, 1u);
            } else {
                StoreAggIntOrderKeyDev(dtype, d_out_data, g,
                                       min_k + static_cast<uint64_t>(s_bin[0]));
                d_valid_u8[g] = 1u;
                d_tied_cnt[g] = (s_tie[0] != 0u) ? s_cnt[0] : 0u;
                if (s_tie[0] != 0u) atomicOr(d_any_tie, 1u);
            }
        }
        __syncthreads();
    }
}

__global__ void ModeIntTieBreakScanKernel(const AggColDev *__restrict__ d_val_col,
                                          const uint32_t *__restrict__ d_group_ids_or_null,
                                          const uint64_t *__restrict__ d_filter_bits_or_null,
                                          uint64_t row_count,
                                          uint64_t min_k,
                                          uint64_t span,
                                          const uint32_t *__restrict__ d_hist,
                                          const uint32_t *__restrict__ d_tied_cnt,
                                          uint32_t *__restrict__ d_win_row,
                                          const volatile uint32_t *d_abort_flag) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint32_t cancel_iter = 0u;
    for (uint64_t row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         row < row_count; row += stride, ++cancel_iter) {
        if (cancel_iter > 0u && (cancel_iter & 1023u) == 0u &&
            tenzza::runtime::DeviceCancelFlagTripped(d_abort_flag)) {
            return;
        }
        const uint32_t gid = (d_group_ids_or_null != nullptr) ? d_group_ids_or_null[row] : 0u;
        const uint32_t tc = d_tied_cnt[gid];
        if (tc == 0u) continue;
        if (d_filter_bits_or_null != nullptr && !BitmaskValid(d_filter_bits_or_null, row)) {
            continue;
        }
        if (!AggColRowIsValidDev(*d_val_col, row)) continue;
        uint64_t eff = row;
        if (!RemapAggRow(d_val_col->indexed_row_ids, eff)) continue;
        const uint64_t bin = ReadAggIntOrderKeyDev(*d_val_col, eff) - min_k;
        if (d_hist[static_cast<uint64_t>(gid) * span + bin] == tc) {
            atomicMin(&d_win_row[gid], static_cast<uint32_t>(row));
        }
    }
}

__global__ void ModeIntTieBreakFixupKernel(const AggColDev *__restrict__ d_val_col,
                                           const uint32_t *__restrict__ d_tied_cnt,
                                           const uint32_t *__restrict__ d_win_row,
                                           uint64_t num_groups,
                                           int32_t dtype,
                                           void *__restrict__ d_out_data) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t g = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         g < num_groups; g += stride) {
        if (d_tied_cnt[g] == 0u) continue;
        const uint32_t r = d_win_row[g];
        if (r == 0xFFFFFFFFu) continue;
        uint64_t eff = static_cast<uint64_t>(r);
        if (RemapAggRow(d_val_col->indexed_row_ids, eff)) {
            StoreAggIntOrderKeyDev(dtype, d_out_data, g, ReadAggIntOrderKeyDev(*d_val_col, eff));
        }
    }
}

__global__ void PackModeValidBitsKernel(const uint8_t *__restrict__ d_valid_u8,
                                        uint64_t num_groups,
                                        uint64_t *__restrict__ d_valid_bits) {
    const uint64_t num_words = NumBitmaskWords(num_groups);
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t w = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         w < num_words; w += stride) {
        const uint64_t base = w << 6u;
        const uint64_t rem = num_groups - base;
        const uint32_t lim = (rem < 64ULL) ? static_cast<uint32_t>(rem) : 64u;
        uint64_t word = 0ULL;
        for (uint32_t b = 0u; b < lim; ++b) {
            if (d_valid_u8[base + b] != 0u) word |= (1ULL << b);
        }
        d_valid_bits[w] = word;
    }
}

int32_t TryRunModeIntHistFastPath(const TenzzaMultiQuantileModeSpec *spec,
                                  const AggColDev *d_val_col,
                                  const volatile uint32_t *d_abort_flag,
                                  TenzzaColumnView *dst_out,
                                  int32_t device_id,
                                  bool &handled_out) {
    handled_out = false;
    const uint64_t row_count = spec->row_count;
    const uint64_t num_groups = spec->num_groups;
    const int32_t dtype = spec->value_col->dtype;
    if (num_groups == 0ULL || num_groups > kModeHistMaxGroups || row_count > 0xFFFFFFFEULL ||
        !IsFixedIntModeDType(dtype)) {
        return TENZZA_AGG_OK;
    }
    const uint32_t width = FixedScalarWidth(dtype);
    if (width == 0u) return TENZZA_AGG_OK;

    // Pass 1: O(N) min/max order-key reduction + OOB check over active non-NULL rows.
    ScopedDevBuf d_minmax(device_id);
    ScopedDevBuf d_flags(device_id);
    if (!d_minmax.Alloc(2u * sizeof(unsigned long long)) ||
        !d_flags.Alloc(2u * sizeof(uint32_t))) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    const unsigned long long h_init_mm[2] = {~0ULL, 0ULL};
    if (tenzza_memcpy_h2d(d_minmax.ptr, h_init_mm, sizeof(h_init_mm), device_id) !=
            TENZZA_PRIM_OK ||
        tenzza_device_memset(d_flags.ptr, 0, 2u * sizeof(uint32_t), device_id) != TENZZA_PRIM_OK) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    auto *d_mm_ptr = d_minmax.As<unsigned long long>();
    auto *d_fl_ptr = d_flags.As<uint32_t>();
    ModeIntMinMaxKernel<<<GridBlocksFor(row_count), kBlockThreads, 0, nullptr>>>(
        d_val_col, spec->d_group_ids_or_null, spec->d_filter_bits_or_null, row_count, num_groups,
        d_mm_ptr, d_mm_ptr + 1, d_fl_ptr, d_fl_ptr + 1, d_abort_flag);
    if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    int32_t wrc = SyncDefaultCooperative();
    if (wrc != TENZZA_AGG_OK) return wrc;

    unsigned long long h_mm[2] = {~0ULL, 0ULL};
    uint32_t h_fl[2] = {0u, 0u};
    if (tenzza_memcpy_d2h(h_mm, d_minmax.ptr, sizeof(h_mm), device_id) != TENZZA_PRIM_OK ||
        tenzza_memcpy_d2h(h_fl, d_flags.ptr, sizeof(h_fl), device_id) != TENZZA_PRIM_OK) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    if (h_fl[1] != 0u) {
        handled_out = true;
        return TENZZA_AGG_ERR_INVALID_ARG;
    }
    if (h_fl[0] == 0u) {
        handled_out = true;
        return EmitEmptyOrAllNullScalar(dtype, num_groups, dst_out, device_id);
    }

    const uint64_t min_k = static_cast<uint64_t>(h_mm[0]);
    const uint64_t max_k = static_cast<uint64_t>(h_mm[1]);
    const uint64_t diff = max_k - min_k; // overflow-safe unsigned difference
    if (diff >= kModeHistMaxSpan) return TENZZA_AGG_OK;
    const uint64_t span = diff + 1ULL;

    uint64_t hist_elems = 0ULL;
    uint64_t hist_bytes = 0ULL;
    if (MulOverflowU64(num_groups, span, &hist_elems) ||
        MulOverflowU64(hist_elems, sizeof(uint32_t), &hist_bytes)) {
        return TENZZA_AGG_OK;
    }
    const uint64_t eff_free = tenzza::runtime::QueryEffectiveFreeVramBytes(device_id);
    const uint64_t hard_cap = (span <= 256ULL) ? (128ULL << 20) : (64ULL << 20);
    const uint64_t budget_cap = std::min<uint64_t>(hard_cap, eff_free / 4ULL);
    const uint64_t aux_bytes =
        num_groups * (static_cast<uint64_t>(width) + sizeof(uint32_t) + sizeof(uint8_t)) +
        NumBitmaskWords(num_groups) * sizeof(uint64_t);
    if (eff_free == 0ULL || hist_bytes > budget_cap || hist_bytes + aux_bytes > eff_free / 2ULL) {
        return TENZZA_AGG_OK;
    }

    // Pass 2: Allocate and populate O(N) dense [num_groups x span] histogram.
    ScopedDevBuf d_hist(device_id);
    ScopedDevBuf d_out_data(device_id);
    ScopedDevBuf d_valid_u8(device_id);
    ScopedDevBuf d_tied_cnt(device_id);
    if (!d_hist.Alloc(hist_bytes) ||
        !d_out_data.Alloc(num_groups * static_cast<uint64_t>(width)) ||
        !d_valid_u8.Alloc(num_groups) ||
        !d_tied_cnt.Alloc(num_groups * sizeof(uint32_t))) {
        return TENZZA_AGG_OK; // gracefully fall back to sort path if alloc fails
    }
    if (tenzza_device_memset(d_hist.ptr, 0, hist_bytes, device_id) != TENZZA_PRIM_OK ||
        tenzza_device_memset(d_flags.ptr, 0, 2u * sizeof(uint32_t), device_id) != TENZZA_PRIM_OK) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }

    if (hist_elems <= kModeHistSmemBins) {
        ModeIntHistSmallSmemKernel<<<GridBlocksFor(row_count), kBlockThreads, 0, nullptr>>>(
            d_val_col, spec->d_group_ids_or_null, spec->d_filter_bits_or_null, row_count, min_k,
            static_cast<uint32_t>(span), static_cast<uint32_t>(hist_elems), d_hist.As<uint32_t>(),
            d_abort_flag);
    } else {
        ModeIntHistScatterKernel<<<GridBlocksFor(row_count), kBlockThreads, 0, nullptr>>>(
            d_val_col, spec->d_group_ids_or_null, spec->d_filter_bits_or_null, row_count, min_k,
            span, d_hist.As<uint32_t>(), d_abort_flag);
    }
    if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;

    // Pass 3: Per-group argmax over [0, span) + tie detection.
    const uint32_t argmax_grid = static_cast<uint32_t>(
        std::min<uint64_t>(num_groups, static_cast<uint64_t>(kMaxGridBlocks)));
    ModeIntArgmaxHistKernel<<<argmax_grid, kBlockThreads, 0, nullptr>>>(
        d_hist.As<uint32_t>(), num_groups, min_k, span, dtype, d_out_data.ptr,
        d_valid_u8.As<uint8_t>(), d_tied_cnt.As<uint32_t>(), d_fl_ptr, d_fl_ptr + 1);
    if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    wrc = SyncDefaultCooperative();
    if (wrc != TENZZA_AGG_OK) return wrc;

    uint32_t h_post[2] = {0u, 0u}; // [0]=any_null, [1]=any_tie
    if (tenzza_memcpy_d2h(h_post, d_flags.ptr, sizeof(h_post), device_id) != TENZZA_PRIM_OK) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }

    // Pass 4 (only when >=1 group has a max-count tie): exact earliest-row tie-break
    // matching DuckDB 1.3.0 mode.cpp and MODE(x ORDER BY ...) bit-for-bit.
    if (h_post[1] != 0u) {
        ScopedDevBuf d_win_row(device_id);
        const uint64_t win_bytes = num_groups * sizeof(uint32_t);
        if (!d_win_row.Alloc(win_bytes)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
        if (tenzza_device_memset(d_win_row.ptr, 0xFF, win_bytes, device_id) != TENZZA_PRIM_OK) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        ModeIntTieBreakScanKernel<<<GridBlocksFor(row_count), kBlockThreads, 0, nullptr>>>(
            d_val_col, spec->d_group_ids_or_null, spec->d_filter_bits_or_null, row_count, min_k,
            span, d_hist.As<uint32_t>(), d_tied_cnt.As<uint32_t>(), d_win_row.As<uint32_t>(),
            d_abort_flag);
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        ModeIntTieBreakFixupKernel<<<GridBlocksFor(num_groups), kBlockThreads, 0, nullptr>>>(
            d_val_col, d_tied_cnt.As<uint32_t>(), d_win_row.As<uint32_t>(), num_groups, dtype,
            d_out_data.ptr);
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        wrc = SyncDefaultCooperative();
        if (wrc != TENZZA_AGG_OK) return wrc;
    }

    ScopedDevBuf d_valid_bits(device_id);
    if (h_post[0] != 0u) {
        const uint64_t valid_bytes = NumBitmaskWords(num_groups) * sizeof(uint64_t);
        if (!d_valid_bits.Alloc(valid_bytes)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
        PackModeValidBitsKernel<<<GridBlocksFor(NumBitmaskWords(num_groups)), kBlockThreads, 0,
                                  nullptr>>>(d_valid_u8.As<uint8_t>(), num_groups,
                                             d_valid_bits.As<uint64_t>());
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        wrc = SyncDefaultCooperative();
        if (wrc != TENZZA_AGG_OK) return wrc;
    }

    *dst_out = TenzzaColumnView{};
    dst_out->dtype = dtype;
    dst_out->storage_kind = TENZZA_STORAGE_FLAT;
    dst_out->row_count = num_groups;
    dst_out->d_data = d_out_data.Release();
    if (h_post[0] != 0u) {
        dst_out->d_valid_bits = static_cast<uint64_t *>(d_valid_bits.Release());
        dst_out->has_nulls = 1u;
    } else {
        dst_out->has_nulls = 0u;
    }
    handled_out = true;
    return TENZZA_AGG_OK;
}

__global__ void BuildNonNullActiveMaskKernel(const AggColDev *__restrict__ d_val_col,
                                             const uint32_t *__restrict__ d_group_ids_or_null,
                                             const uint64_t *__restrict__ d_filter_bits_or_null,
                                             uint64_t row_count,
                                             uint64_t num_groups,
                                             uint64_t *__restrict__ d_active_mask,
                                             unsigned long long *__restrict__ d_active_count,
                                             uint32_t *__restrict__ d_flags, bool check_float,
                                             bool streaming, const volatile uint32_t *d_abort_flag) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ uint64_t s_cnt[kBlockThreads];
    __shared__ uint32_t s_cancel;
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint64_t local_cnt = 0ULL;
    uint8_t flags = 0u;
    uint32_t tail = 0u;
    uint32_t cancel_iter = 0u;

    for (uint64_t blk = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; blk < row_count;
         blk += block_stride, ++cancel_iter) {
        if (cancel_iter > 0u && (cancel_iter & 511u) == 0u) {
            if (tid == 0u) {
                s_cancel = tenzza::runtime::DeviceCancelFlagTripped(d_abort_flag) ? 1u : 0u;
            }
            __syncthreads();
            if (s_cancel != 0u) return;
        }
        const uint64_t row = blk + tid;
        uint8_t active = 0u;
        if (row < row_count) {
            bool ok = true;
            if (d_group_ids_or_null != nullptr &&
                static_cast<uint64_t>(d_group_ids_or_null[row]) >= num_groups) {
                flags |= 1u;
                ok = false;
            }
            if (ok && d_filter_bits_or_null != nullptr &&
                !BitmaskValid(d_filter_bits_or_null, row)) {
                ok = false;
            }
            if (ok && !AggColRowIsValidDev(*d_val_col, row)) {
                ok = false;
            }
            if (ok) {
                active = 1u;
                ++local_cnt;
                if (check_float)
                    flags |= static_cast<uint8_t>(tenzza::common::quantile::SelectionFlags(
                        ReadAggNumericAsDoubleDev(*d_val_col, row)) << 1u);
            }
        }
        PackBlockValidBits(s_valid, active, blk, row_count, d_active_mask, nullptr);
        // Only the leading empty prefixes are NULL. Retain the number of
        // nonempty output rows together with the existing status metadata.
        if (streaming && tid < 4u && !tail && blk + tid * 64u < row_count) {
            const uint64_t bits = d_active_mask[(blk >> 6u) + tid];
            if (bits) tail = static_cast<uint32_t>(row_count - (blk + tid * 64u + __ffsll(bits) - 1u));
        }
    }
    if (tail) atomicMax(d_flags + 1, tail);

    s_valid[tid] = flags;
    s_cnt[tid] = local_cnt;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) {
            s_cnt[tid] += s_cnt[tid + s];
            s_valid[tid] |= s_valid[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0u && s_cnt[0] > 0ULL) {
        atomicAdd(d_active_count, static_cast<unsigned long long>(s_cnt[0]));
    }
    if (tid == 0u && s_valid[0]) atomicOr(d_flags, static_cast<uint32_t>(s_valid[0]));
}

__global__ void FindSortedGroupBoundsKernel(const uint32_t *__restrict__ d_sorted_rows,
                                            const uint32_t *__restrict__ d_group_ids_or_null,
                                            uint64_t count,
                                            uint32_t *__restrict__ d_grp_start,
                                            uint32_t *__restrict__ d_grp_end) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; i < count;
         i += stride) {
        const uint32_t gid =
            (d_group_ids_or_null != nullptr) ? d_group_ids_or_null[d_sorted_rows[i]] : 0u;
        if (i == 0ULL) {
            d_grp_start[gid] = 0u;
        } else {
            const uint32_t prev_gid = (d_group_ids_or_null != nullptr)
                                          ? d_group_ids_or_null[d_sorted_rows[i - 1ULL]]
                                          : 0u;
            if (gid != prev_gid) d_grp_start[gid] = static_cast<uint32_t>(i);
        }
        if (i + 1ULL == count) {
            d_grp_end[gid] = static_cast<uint32_t>(count);
        } else {
            const uint32_t next_gid = (d_group_ids_or_null != nullptr)
                                          ? d_group_ids_or_null[d_sorted_rows[i + 1ULL]]
                                          : 0u;
            if (gid != next_gid) d_grp_end[gid] = static_cast<uint32_t>(i + 1ULL);
        }
    }
}

__global__ void BuildQuantileListMetaKernel(const uint32_t *__restrict__ d_grp_start,
                                            const uint32_t *__restrict__ d_grp_end,
                                            uint64_t num_groups,
                                            uint32_t num_quantiles, uint64_t overflow,
                                            uint32_t *__restrict__ d_list_lens,
                                            uint64_t *__restrict__ d_list_valid,
                                            uint32_t *__restrict__ d_any_null,
                                            unsigned long long *__restrict__ d_nonempty_groups) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ uint64_t s_ne[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint64_t local_ne = 0ULL;

    for (uint64_t blk = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; blk < num_groups;
         blk += block_stride) {
        const uint64_t g = blk + tid;
        uint8_t vf = 0u;
        if (g < num_groups) {
            const bool nonempty = (d_grp_end[g] > d_grp_start[g]);
            if (d_grp_end[g] - d_grp_start[g] >= overflow) atomicOr(d_any_null, 2u);
            d_list_lens[g] = nonempty ? num_quantiles : 0u;
            vf = nonempty ? 1u : 0u;
            if (nonempty) ++local_ne;
        }
        PackBlockValidBits(s_valid, vf, blk, num_groups, d_list_valid, d_any_null);
    }
    if (blockIdx.x == 0u && tid == 0u) {
        d_list_lens[num_groups] = 0u;
    }

    s_ne[tid] = local_ne;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) s_ne[tid] += s_ne[tid + s];
        __syncthreads();
    }
    if (tid == 0u && s_ne[0] > 0ULL) {
        atomicAdd(d_nonempty_groups, static_cast<unsigned long long>(s_ne[0]));
    }
}

__global__ void EvalQuantileContSlotsKernel(const AggColDev *__restrict__ d_val_col,
                                            const uint32_t *__restrict__ d_sorted_rows,
                                            const uint32_t *__restrict__ d_grp_start,
                                            const uint32_t *__restrict__ d_grp_end,
                                            const uint32_t *__restrict__ d_list_offs,
                                            const TenzzaAggExtSpec *__restrict__ d_quantiles,
                                            uint64_t num_groups,
                                            uint64_t total_child,
                                            void *__restrict__ d_out, bool single_output,
                                            const volatile uint32_t *d_abort_flag) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint32_t cancel_iter = 0u;
    for (uint64_t out_idx = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         out_idx < total_child; out_idx += stride, ++cancel_iter) {
        if (cancel_iter > 0u && (cancel_iter & 1023u) == 0u &&
            tenzza::runtime::DeviceCancelFlagTripped(d_abort_flag)) {
            return;
        }
        const uint64_t g =
            UpperBoundListOffU32(d_list_offs, num_groups, static_cast<uint32_t>(out_idx));
        const uint32_t q_idx = static_cast<uint32_t>(out_idx) - d_list_offs[g];
        const uint32_t st = d_grp_start[g];
        const uint32_t cnt = d_grp_end[g] - st;
        const double value = EvalDuckDbQuantileContDev(
            *d_val_col, d_sorted_rows, st, cnt, d_quantiles[q_idx]);
        tenzza::agg::selection::StoreValue(d_out, single_output, out_idx, value);
    }
}

__global__ void PickQuantileDiscSlotsKernel(const uint32_t *__restrict__ d_sorted_rows,
                                            const uint32_t *__restrict__ d_grp_start,
                                            const uint32_t *__restrict__ d_grp_end,
                                            const uint32_t *__restrict__ d_list_offs,
                                            const TenzzaAggExtSpec *__restrict__ d_quantiles,
                                            uint64_t num_groups,
                                            uint64_t total_child,
                                            int32_t *__restrict__ d_pick_rows,
                                            const volatile uint32_t *d_abort_flag) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint32_t cancel_iter = 0u;
    for (uint64_t out_idx = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         out_idx < total_child; out_idx += stride, ++cancel_iter) {
        if (cancel_iter > 0u && (cancel_iter & 1023u) == 0u &&
            tenzza::runtime::DeviceCancelFlagTripped(d_abort_flag)) {
            return;
        }
        const uint64_t g =
            UpperBoundListOffU32(d_list_offs, num_groups, static_cast<uint32_t>(out_idx));
        const uint32_t q_idx = static_cast<uint32_t>(out_idx) - d_list_offs[g];
        const uint32_t st = d_grp_start[g];
        const uint32_t cnt = d_grp_end[g] - st;
        const uint32_t local_idx = tenzza::common::quantile::Index(cnt, d_quantiles[q_idx], true);
        d_pick_rows[out_idx] = static_cast<int32_t>(d_sorted_rows[st + local_idx]);
    }
}

__global__ void MarkModeRunHeadsKernel(const AggColDev *__restrict__ d_val_col,
                                       const uint32_t *__restrict__ d_group_ids_or_null,
                                       const uint32_t *__restrict__ d_sorted_rows,
                                       uint64_t count,
                                       uint8_t *__restrict__ d_run_heads,
                                       const volatile uint32_t *d_abort_flag) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint32_t cancel_iter = 0u;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; i < count;
         i += stride, ++cancel_iter) {
        if (cancel_iter > 0u && (cancel_iter & 1023u) == 0u &&
            tenzza::runtime::DeviceCancelFlagTripped(d_abort_flag)) {
            return;
        }
        bool is_head = (i == 0ULL);
        if (!is_head) {
            const uint32_t r_cur = d_sorted_rows[i];
            const uint32_t r_prev = d_sorted_rows[i - 1ULL];
            const uint32_t g_cur =
                (d_group_ids_or_null != nullptr) ? d_group_ids_or_null[r_cur] : 0u;
            const uint32_t g_prev =
                (d_group_ids_or_null != nullptr) ? d_group_ids_or_null[r_prev] : 0u;
            is_head = (g_cur != g_prev) || !AggScalarValuesEqualDev(*d_val_col, r_cur, r_prev);
        }
        d_run_heads[i] = is_head ? 1u : 0u;
    }
}

// Block-reduced segmented argmax over sorted (gid, value) runs.
// Maximizes run_len; ties break by smallest original row index (`first_row = sorted_rows[start]`),
// matching DuckDB 1.3.0 mode.cpp bit-for-bit.
__global__ void ModeSegmentedArgmaxKernel(const uint32_t *__restrict__ d_run_starts,
                                          uint64_t num_runs,
                                          uint64_t sorted_cnt,
                                          const uint32_t *__restrict__ d_sorted_rows,
                                          const uint32_t *__restrict__ d_group_ids_or_null,
                                          uint64_t *__restrict__ d_grp_best_score,
                                          const volatile uint32_t *d_abort_flag) {
    __shared__ uint32_t s_gid[kBlockThreads];
    __shared__ uint64_t s_score[kBlockThreads];
    __shared__ uint32_t s_cancel;
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint32_t cancel_iter = 0u;

    for (uint64_t blk = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; blk < num_runs;
         blk += block_stride, ++cancel_iter) {
        if (cancel_iter > 0u && (cancel_iter & 511u) == 0u) {
            if (tid == 0u) {
                s_cancel = tenzza::runtime::DeviceCancelFlagTripped(d_abort_flag) ? 1u : 0u;
            }
            __syncthreads();
            if (s_cancel != 0u) return;
        }
        const uint64_t r = blk + tid;
        const uint32_t active_in_blk =
            (num_runs - blk < kBlockThreads) ? static_cast<uint32_t>(num_runs - blk) : kBlockThreads;
        uint32_t gid = 0u;
        uint64_t score = 0ULL;
        if (r < num_runs) {
            const uint32_t st = d_run_starts[r];
            const uint32_t en = (r + 1ULL < num_runs) ? d_run_starts[r + 1ULL]
                                                      : static_cast<uint32_t>(sorted_cnt);
            const uint32_t run_len = en - st;
            const uint32_t first_row = d_sorted_rows[st];
            gid = (d_group_ids_or_null != nullptr) ? d_group_ids_or_null[first_row] : 0u;
            score = (static_cast<uint64_t>(run_len) << 32u) |
                    static_cast<uint64_t>(0xFFFFFFFFu - first_row);
        }
        s_gid[tid] = gid;
        s_score[tid] = score;
        __syncthreads();

        const bool all_same_gid =
            (active_in_blk > 0u) && (s_gid[0] == s_gid[active_in_blk - 1u]);
        if (all_same_gid) {
            for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
                if (tid < s && s_score[tid + s] > s_score[tid]) {
                    s_score[tid] = s_score[tid + s];
                }
                __syncthreads();
            }
            if (tid == 0u && s_score[0] > 0ULL) {
                atomicMax(reinterpret_cast<unsigned long long *>(&d_grp_best_score[s_gid[0]]),
                          static_cast<unsigned long long>(s_score[0]));
            }
        } else if (r < num_runs) {
            atomicMax(reinterpret_cast<unsigned long long *>(&d_grp_best_score[gid]),
                      static_cast<unsigned long long>(score));
        }
        __syncthreads();
    }
}

__global__ void ModeDecodeWinnerRowsKernel(const uint64_t *__restrict__ d_grp_best_score,
                                           uint64_t num_groups,
                                           int32_t *__restrict__ d_win_rows) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t g = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         g < num_groups; g += stride) {
        const uint64_t sc = d_grp_best_score[g];
        if (sc == 0ULL) {
            d_win_rows[g] = -1;
        } else {
            const uint32_t first_row = 0xFFFFFFFFu - static_cast<uint32_t>(sc & 0xFFFFFFFFULL);
            d_win_rows[g] = static_cast<int32_t>(first_row);
        }
    }
}

int32_t EmitEmptyOrAllNullQuantileList(int32_t child_dtype,
                                       uint64_t num_groups,
                                       TenzzaColumnView *dst_out,
                                       int32_t device_id) {
    *dst_out = TenzzaColumnView{};
    dst_out->dtype = TENZZA_DTYPE_LIST;
    dst_out->storage_kind = TENZZA_STORAGE_NESTED_LIST;
    dst_out->row_count = num_groups;

    uint64_t offs_bytes = 0ULL;
    if (MulOverflowU64(num_groups + 1ULL, sizeof(uint32_t), &offs_bytes)) {
        return TENZZA_AGG_ERR_OVERFLOW;
    }
    ScopedDevBuf d_offs(device_id);
    ScopedDevBuf d_valid(device_id);
    if (!d_offs.Alloc(offs_bytes)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
    if (tenzza_device_memset(d_offs.ptr, 0, offs_bytes, device_id) != TENZZA_PRIM_OK) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    if (num_groups > 0ULL) {
        const uint64_t valid_bytes = NumBitmaskWords(num_groups) * sizeof(uint64_t);
        if (!d_valid.Alloc(valid_bytes)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
        if (tenzza_device_memset(d_valid.ptr, 0, valid_bytes, device_id) != TENZZA_PRIM_OK) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
    }

    auto children = std::make_unique<TenzzaColumnView[]>(1u);
    auto &child = children[0];
    child.dtype = child_dtype;
    child.storage_kind = TENZZA_STORAGE_FLAT;
    child.row_count = 0ULL;
    if (child_dtype == TENZZA_DTYPE_VARCHAR) {
        ScopedDevBuf d_coffs(device_id);
        if (!d_coffs.Alloc(sizeof(uint32_t))) return TENZZA_AGG_ERR_DEVICE_ALLOC;
        if (tenzza_device_memset(d_coffs.ptr, 0, sizeof(uint32_t), device_id) != TENZZA_PRIM_OK) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        child.d_offs = static_cast<uint32_t *>(d_coffs.Release());
    }

    dst_out->d_offs = static_cast<uint32_t *>(d_offs.Release());
    if (num_groups > 0ULL) {
        dst_out->d_valid_bits = static_cast<uint64_t *>(d_valid.Release());
        dst_out->has_nulls = 1u;
    }
    dst_out->nested_num_children = 1u;
    dst_out->nested_children = children.release();
    return TENZZA_AGG_OK;
}

int32_t EmitEmptyOrAllNullScalar(int32_t dtype,
                                 uint64_t num_groups,
                                 TenzzaColumnView *dst_out,
                                 int32_t device_id) {
    *dst_out = TenzzaColumnView{};
    dst_out->dtype = dtype;
    dst_out->storage_kind = TENZZA_STORAGE_FLAT;
    dst_out->row_count = num_groups;

    if (dtype == TENZZA_DTYPE_VARCHAR) {
        uint64_t offs_bytes = 0ULL;
        if (MulOverflowU64(num_groups + 1ULL, sizeof(uint32_t), &offs_bytes)) {
            return TENZZA_AGG_ERR_OVERFLOW;
        }
        ScopedDevBuf d_offs(device_id);
        ScopedDevBuf d_lens(device_id);
        ScopedDevBuf d_valid(device_id);
        if (!d_offs.Alloc(offs_bytes)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
        if (tenzza_device_memset(d_offs.ptr, 0, offs_bytes, device_id) != TENZZA_PRIM_OK) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        if (num_groups > 0ULL) {
            const uint64_t lens_bytes = num_groups * sizeof(uint32_t);
            const uint64_t valid_bytes = NumBitmaskWords(num_groups) * sizeof(uint64_t);
            if (!d_lens.Alloc(lens_bytes) || !d_valid.Alloc(valid_bytes)) {
                return TENZZA_AGG_ERR_DEVICE_ALLOC;
            }
            if (tenzza_device_memset(d_lens.ptr, 0, lens_bytes, device_id) != TENZZA_PRIM_OK ||
                tenzza_device_memset(d_valid.ptr, 0, valid_bytes, device_id) != TENZZA_PRIM_OK) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            dst_out->d_lens = static_cast<uint32_t *>(d_lens.Release());
            dst_out->d_valid_bits = static_cast<uint64_t *>(d_valid.Release());
            dst_out->has_nulls = 1u;
        }
        dst_out->d_offs = static_cast<uint32_t *>(d_offs.Release());
        return TENZZA_AGG_OK;
    }

    const uint32_t width = FixedScalarWidth(dtype);
    if (width == 0u) return TENZZA_AGG_ERR_UNSUPPORTED;
    if (num_groups == 0ULL) return TENZZA_AGG_OK;

    uint64_t data_bytes = 0ULL;
    if (MulOverflowU64(num_groups, static_cast<uint64_t>(width), &data_bytes)) {
        return TENZZA_AGG_ERR_OVERFLOW;
    }
    const uint64_t valid_bytes = NumBitmaskWords(num_groups) * sizeof(uint64_t);
    ScopedDevBuf d_data(device_id);
    ScopedDevBuf d_valid(device_id);
    if (!d_data.Alloc(data_bytes) || !d_valid.Alloc(valid_bytes)) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    if (tenzza_device_memset(d_data.ptr, 0, data_bytes, device_id) != TENZZA_PRIM_OK ||
        tenzza_device_memset(d_valid.ptr, 0, valid_bytes, device_id) != TENZZA_PRIM_OK) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    dst_out->d_data = d_data.Release();
    dst_out->d_valid_bits = static_cast<uint64_t *>(d_valid.Release());
    dst_out->has_nulls = 1u;
    return TENZZA_AGG_OK;
}

} // namespace
} // namespace tenzza::agg::t1

extern "C" int32_t tenzza_agg_multi_quantile_mode_eval(const TenzzaMultiQuantileModeSpec *spec,
                                                       TenzzaColumnView *dst_out,
                                                       int32_t device_id) try {
    using namespace tenzza::agg::t1;
    if (!spec || !dst_out || !spec->value_col) return TENZZA_AGG_ERR_INVALID_ARG;
    *dst_out = TenzzaColumnView{};

    if (spec->value_col->row_count != spec->row_count) return TENZZA_AGG_ERR_INVALID_ARG;
    if (spec->num_groups > 1ULL && spec->row_count > 0ULL && !spec->d_group_ids_or_null) {
        return TENZZA_AGG_ERR_INVALID_ARG;
    }
    const bool is_mode = spec->mode_kind == TENZZA_MQM_MODE;
    tenzza::common::quantile::ListPlan plan;
    if (!is_mode && !plan.Decode(*spec)) return TENZZA_AGG_ERR_INVALID_ARG;
    const bool is_qcont = plan.continuous;
    const int32_t src_dtype = spec->value_col->dtype;
    if (is_qcont) {
        if (!IsNumericDType(src_dtype)) return TENZZA_AGG_ERR_UNSUPPORTED;
    } else {
        if (!IsScalarDType(src_dtype)) return TENZZA_AGG_ERR_UNSUPPORTED;
    }
    const int32_t dev_rc = ValidateDevice(device_id);
    if (dev_rc != TENZZA_AGG_OK) return dev_rc;
    if (tenzza::runtime::IsActiveThreadCancelled()) return TENZZA_ERR_CANCELLED;

    const uint64_t row_count = spec->row_count;
    const uint64_t num_groups = spec->num_groups;
    if (row_count > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) ||
        num_groups > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return TENZZA_AGG_ERR_UNSUPPORTED;
    }

    const int32_t list_child_dtype = plan.child;
    const bool single_output = plan.child == TENZZA_DTYPE_F32;
    if (num_groups == 0ULL || row_count == 0ULL) {
        if (plan.streaming) return plan.scalar ? EmitEmptyOrAllNullScalar(src_dtype, row_count, dst_out, device_id)
                                              : EmitEmptyOrAllNullQuantileList(src_dtype, row_count, dst_out, device_id);
        return is_mode ? EmitEmptyOrAllNullScalar(src_dtype, num_groups, dst_out, device_id)
                       : EmitEmptyOrAllNullQuantileList(list_child_dtype, num_groups, dst_out,
                                                        device_id);
    }

    std::vector<std::shared_ptr<void>> pins;
    AggColDev val_col_h{};
    const int32_t vrc = ResolveAggColDev(*spec->value_col, row_count, /*allow_nested=*/false,
                                         device_id, pins, val_col_h);
    if (vrc != TENZZA_AGG_OK) return vrc;

    ScopedDevBuf d_val_col(device_id);
    if (!d_val_col.Alloc(sizeof(AggColDev))) return TENZZA_AGG_ERR_DEVICE_ALLOC;
    if (tenzza_memcpy_h2d(d_val_col.ptr, &val_col_h, sizeof(AggColDev), device_id) !=
        TENZZA_PRIM_OK) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }

    const volatile uint32_t *d_abort_flag = tenzza::runtime::GetActiveThreadCancelFlag();

    // Fast path: general O(N) small-domain range histogram for grouped/ungrouped MODE(int).
    if (is_mode && val_col_h.mode == 0u && IsFixedIntModeDType(src_dtype)) {
        bool hist_handled = false;
        const int32_t hrc = TryRunModeIntHistFastPath(spec, d_val_col.As<AggColDev>(), d_abort_flag,
                                                      dst_out, device_id, hist_handled);
        if (hist_handled || hrc != TENZZA_AGG_OK) return hrc;
    }

    // Step 1: Compact mask of non-null, filter-passing rows.
    const uint64_t mask_bytes = NumBitmaskWords(row_count) * sizeof(uint64_t);
    ScopedDevBuf d_active_mask(device_id);
    ScopedDevBuf d_active_cnt_buf(device_id);
    ScopedDevBuf d_flags(device_id);
    const size_t status_bytes = (plan.streaming ? 2u : 1u) * sizeof(uint32_t);
    if (!d_active_mask.Alloc(mask_bytes) || !d_active_cnt_buf.Alloc(sizeof(unsigned long long)) ||
        !d_flags.Alloc(status_bytes)) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    if (tenzza_device_memset(d_active_cnt_buf.ptr, 0, sizeof(unsigned long long), device_id) !=
            TENZZA_PRIM_OK ||
        tenzza_device_memset(d_flags.ptr, 0, status_bytes, device_id) != TENZZA_PRIM_OK) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }

    const bool check_float = !is_mode && !plan.window && (src_dtype == TENZZA_DTYPE_F32 || src_dtype == TENZZA_DTYPE_F64);
    BuildNonNullActiveMaskKernel<<<GridBlocksFor(row_count), kBlockThreads, 0, nullptr>>>(
        d_val_col.As<AggColDev>(), spec->d_group_ids_or_null, spec->d_filter_bits_or_null,
        row_count, num_groups, d_active_mask.As<uint64_t>(),
        d_active_cnt_buf.As<unsigned long long>(), d_flags.As<uint32_t>(), check_float, plan.streaming, d_abort_flag);
    if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    int32_t wrc = SyncDefaultCooperative();
    if (wrc != TENZZA_AGG_OK) return wrc;

    unsigned long long h_active_ull = 0ULL;
    uint32_t status[2]{};
    if (tenzza_memcpy_d2h(&h_active_ull, d_active_cnt_buf.ptr, sizeof(unsigned long long),
                          device_id) != TENZZA_PRIM_OK ||
        tenzza_memcpy_d2h(status, d_flags.ptr, status_bytes, device_id) != TENZZA_PRIM_OK) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    const uint32_t h_flags = status[0];
    if ((h_flags & 1u) != 0u) return TENZZA_AGG_ERR_INVALID_ARG;
    const bool select = tenzza::common::quantile::NeedsSelection(h_flags >> 1u);
    const uint64_t active_cnt = static_cast<uint64_t>(h_active_ull);
    if (active_cnt == 0ULL) {
        if (plan.streaming) return plan.scalar ? EmitEmptyOrAllNullScalar(src_dtype, row_count, dst_out, device_id)
                                              : EmitEmptyOrAllNullQuantileList(src_dtype, row_count, dst_out, device_id);
        return is_mode ? EmitEmptyOrAllNullScalar(src_dtype, num_groups, dst_out, device_id)
                       : EmitEmptyOrAllNullQuantileList(list_child_dtype, num_groups, dst_out,
                                                        device_id);
    }

    // Step 2: Sort active rows by (group_id ASC, value ASC) with stable_tiebreak = 1.
    std::vector<OwnedColView> sort_mats;
    TenzzaColumnView val_sview{};

    const bool has_gid_col = (num_groups > 1ULL || spec->d_group_ids_or_null != nullptr);
    TenzzaColumnView scols[2]{};
    TenzzaSortKeySpec skeys[2]{};
    uint32_t nk = 0u;
    if (has_gid_col) {
        TenzzaColumnView gid_view{};
        gid_view.d_data = const_cast<uint32_t *>(spec->d_group_ids_or_null);
        gid_view.row_count = row_count;
        gid_view.dtype = TENZZA_DTYPE_U32;
        gid_view.storage_kind = TENZZA_STORAGE_FLAT;
        scols[nk] = gid_view;
        skeys[nk].col_idx = nk;
        skeys[nk].order_flags = TENZZA_ORDER_ASC;
        ++nk;
    }
    // A partial order needs input order within each group. Ordinary
    // quantiles and MODE still use the stable full value sort.
    if (!select) {
        const int32_t prc =
            PrepareSortCompatibleView(*spec->value_col, row_count, device_id, sort_mats, val_sview);
        if (prc != TENZZA_AGG_OK) return prc;
        scols[nk] = val_sview;
        skeys[nk].col_idx = nk;
        skeys[nk].order_flags = (plan.descending ? TENZZA_ORDER_DESC : TENZZA_ORDER_ASC) | TENZZA_ORDER_NULLS_LAST;
        ++nk;
    }

    TenzzaTableDesc sort_tbl{};
    sort_tbl.num_cols = nk;
    sort_tbl.row_count = row_count;
    sort_tbl.cols = scols;

    TenzzaSortPlanDesc splan{};
    splan.num_keys = nk;
    splan.stable_tiebreak = 1u;
    splan.keys = skeys;

    ScopedDevBuf d_sorted_rows(device_id);
    if (!d_sorted_rows.Alloc(active_cnt * sizeof(uint32_t))) return TENZZA_AGG_ERR_DEVICE_ALLOC;
    uint64_t sorted_cnt = 0ULL;
    if (!nk) {
        const int32_t rc = tenzza_prim_select_nonzero(
            nullptr, d_active_mask.As<uint64_t>(), row_count, d_sorted_rows.As<uint32_t>(),
            &sorted_cnt, device_id);
        if (rc == TENZZA_PRIM_ERR_CANCELLED) return TENZZA_ERR_CANCELLED;
        if (rc != TENZZA_PRIM_OK) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    } else {
        const int32_t src = tenzza_sort_multi_key_filtered(
            &sort_tbl, &splan, d_active_mask.As<uint64_t>(), d_sorted_rows.As<uint32_t>(), &sorted_cnt,
            device_id);
        if (src == TENZZA_ERR_CANCELLED) return TENZZA_ERR_CANCELLED;
        if (src == TENZZA_SORT_ERR_NON_BINARY_COLLATION) return TENZZA_AGG_ERR_NON_BINARY_COLLATION;
        if (src == TENZZA_SORT_ERR_DEVICE_ALLOC) return TENZZA_AGG_ERR_DEVICE_ALLOC;
        if (src == TENZZA_SORT_ERR_UNSUPPORTED) return TENZZA_AGG_ERR_UNSUPPORTED;
        if (src != TENZZA_SORT_OK) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }

    if (plan.streaming) {
        const tenzza::agg::selection::Column col{val_col_h.data, val_col_h.indexed_row_ids,
                                                 src_dtype == TENZZA_DTYPE_F32, plan.descending};
        return running::Run(plan, col, static_cast<uint32_t>(row_count), status[1], d_active_mask.As<uint64_t>(),
                            d_sorted_rows.As<uint32_t>(), static_cast<uint32_t>(sorted_cnt), select,
                            d_abort_flag, device_id, *dst_out);
    }

    // Branch A: MODE(x) -> run-head compaction -> block-reduced segmented argmax -> gather.
    if (is_mode) {
        ScopedDevBuf d_run_heads(device_id);
        ScopedDevBuf d_run_starts(device_id);
        ScopedDevBuf d_grp_best_score(device_id);
        ScopedDevBuf d_win_rows(device_id);
        if (!d_run_heads.Alloc(sorted_cnt) ||
            !d_run_starts.Alloc(sorted_cnt * sizeof(uint32_t)) ||
            !d_grp_best_score.Alloc(num_groups * sizeof(uint64_t)) ||
            !d_win_rows.Alloc(num_groups * sizeof(int32_t))) {
            return TENZZA_AGG_ERR_DEVICE_ALLOC;
        }
        if (tenzza_device_memset(d_grp_best_score.ptr, 0, num_groups * sizeof(uint64_t),
                                 device_id) != TENZZA_PRIM_OK) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }

        MarkModeRunHeadsKernel<<<GridBlocksFor(sorted_cnt), kBlockThreads, 0, nullptr>>>(
            d_val_col.As<AggColDev>(), spec->d_group_ids_or_null, d_sorted_rows.As<uint32_t>(),
            sorted_cnt, d_run_heads.As<uint8_t>(), d_abort_flag);
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        wrc = SyncDefaultCooperative();
        if (wrc != TENZZA_AGG_OK) return wrc;

        uint64_t num_runs = 0ULL;
        const int32_t sel_rc = tenzza_prim_select_nonzero(
            d_run_heads.As<uint8_t>(), nullptr, sorted_cnt, d_run_starts.As<uint32_t>(), &num_runs,
            device_id);
        if (sel_rc == TENZZA_PRIM_ERR_CANCELLED) return TENZZA_ERR_CANCELLED;
        if (sel_rc != TENZZA_PRIM_OK) return TENZZA_AGG_ERR_KERNEL_LAUNCH;

        if (num_runs > 0ULL) {
            ModeSegmentedArgmaxKernel<<<GridBlocksFor(num_runs), kBlockThreads, 0, nullptr>>>(
                d_run_starts.As<uint32_t>(), num_runs, sorted_cnt, d_sorted_rows.As<uint32_t>(),
                spec->d_group_ids_or_null, d_grp_best_score.As<uint64_t>(), d_abort_flag);
            if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }

        ModeDecodeWinnerRowsKernel<<<GridBlocksFor(num_groups), kBlockThreads, 0, nullptr>>>(
            d_grp_best_score.As<uint64_t>(), num_groups, d_win_rows.As<int32_t>());
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        wrc = SyncDefaultCooperative();
        if (wrc != TENZZA_AGG_OK) return wrc;

        OwnedColView mode_out(device_id);
        const int32_t grc = GatherColumnAllocAgg(
            *spec->value_col, d_win_rows.As<int32_t>(), num_groups, /*allow_null_sentinel=*/1u,
            mode_out, device_id);
        if (grc != TENZZA_AGG_OK) return grc;
        *dst_out = mode_out.Release();
        return TENZZA_AGG_OK;
    }

    // Branch B: Multi-Point QUANTILE_CONT_LIST / QUANTILE_DISC_LIST -> NESTED_LIST.
    ScopedDevBuf d_grp_start(device_id);
    ScopedDevBuf d_grp_end(device_id);
    const uint64_t grp_u32_bytes = num_groups * sizeof(uint32_t);
    if (!d_grp_start.Alloc(grp_u32_bytes) || !d_grp_end.Alloc(grp_u32_bytes)) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    if (tenzza_device_memset(d_grp_start.ptr, 0, grp_u32_bytes, device_id) != TENZZA_PRIM_OK ||
        tenzza_device_memset(d_grp_end.ptr, 0, grp_u32_bytes, device_id) != TENZZA_PRIM_OK) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    FindSortedGroupBoundsKernel<<<GridBlocksFor(sorted_cnt), kBlockThreads, 0, nullptr>>>(
        d_sorted_rows.As<uint32_t>(), spec->d_group_ids_or_null, sorted_cnt,
        d_grp_start.As<uint32_t>(), d_grp_end.As<uint32_t>());
    if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    wrc = SyncDefaultCooperative();
    if (wrc != TENZZA_AGG_OK) return wrc;

    const uint64_t offs_bytes = (num_groups + 1ULL) * sizeof(uint32_t);
    const uint64_t valid_bytes = NumBitmaskWords(num_groups) * sizeof(uint64_t);
    ScopedDevBuf d_list_lens(device_id);
    ScopedDevBuf d_list_offs(device_id);
    ScopedDevBuf d_list_valid(device_id);
    ScopedDevBuf d_any_null(device_id);
    ScopedDevBuf d_nonempty_cnt(device_id);
    if (!d_list_lens.Alloc(offs_bytes) || !d_list_offs.Alloc(offs_bytes) ||
        !d_list_valid.Alloc(valid_bytes) || !d_any_null.Alloc(sizeof(uint32_t)) ||
        !d_nonempty_cnt.Alloc(sizeof(unsigned long long))) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    if (tenzza_device_memset(d_any_null.ptr, 0, sizeof(uint32_t), device_id) != TENZZA_PRIM_OK ||
        tenzza_device_memset(d_nonempty_cnt.ptr, 0, sizeof(unsigned long long), device_id) !=
            TENZZA_PRIM_OK) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }

    BuildQuantileListMetaKernel<<<GridBlocksFor(num_groups), kBlockThreads, 0, nullptr>>>(
        d_grp_start.As<uint32_t>(), d_grp_end.As<uint32_t>(), num_groups, plan.count, plan.overflow,
        d_list_lens.As<uint32_t>(), d_list_valid.As<uint64_t>(), d_any_null.As<uint32_t>(),
        d_nonempty_cnt.As<unsigned long long>());
    if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    wrc = SyncDefaultCooperative();
    if (wrc != TENZZA_AGG_OK) return wrc;

    uint32_t h_any_null = 0u;
    unsigned long long h_ne_groups = 0ULL;
    if (tenzza_memcpy_d2h(&h_any_null, d_any_null.ptr, sizeof(uint32_t), device_id) !=
            TENZZA_PRIM_OK ||
        tenzza_memcpy_d2h(&h_ne_groups, d_nonempty_cnt.ptr, sizeof(unsigned long long),
                          device_id) != TENZZA_PRIM_OK) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }

    if (h_any_null & 2u) return TENZZA_AGG_ERR_OVERFLOW;
    uint64_t total_child = 0ULL;
    if (MulOverflowU64(static_cast<uint64_t>(h_ne_groups),
                       static_cast<uint64_t>(plan.count), &total_child) ||
        total_child > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return TENZZA_AGG_ERR_OVERFLOW;
    }

    const int32_t scan_rc = RunExclusivePrefixU32(
        d_list_lens.As<uint32_t>(), d_list_offs.As<uint32_t>(), num_groups + 1ULL, device_id);
    if (scan_rc != TENZZA_AGG_OK) return scan_rc;

    ScopedDevBuf d_quantiles(device_id), d_selection(device_id);
    if (select) {
        if (!d_selection.Alloc(sorted_cnt * 2ULL * sizeof(uint32_t))) return TENZZA_AGG_ERR_DEVICE_ALLOC;
    } else {
        const uint64_t q_bytes = static_cast<uint64_t>(plan.count) * sizeof(TenzzaAggExtSpec);
        if (!d_quantiles.Alloc(q_bytes)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
        if (tenzza_memcpy_h2d(d_quantiles.ptr, plan.ranks.data(), q_bytes, device_id) !=
            TENZZA_PRIM_OK) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }

    auto select_list = [&](void *values, int32_t *picks) -> int32_t {
        const auto blocks = static_cast<uint32_t>(std::min<uint64_t>(num_groups, kMaxGridBlocks));
        const tenzza::agg::selection::Column col{val_col_h.data, val_col_h.indexed_row_ids,
                                                 src_dtype == TENZZA_DTYPE_F32, plan.descending};
        TenzzaAggExtSpec previous{};
        for (uint32_t q : plan.order) {
            const auto &rank = plan.ranks[q];
            tenzza::agg::selection::SelectKernel<<<blocks, tenzza::agg::selection::kThreads, 0, nullptr>>>(
                col, d_sorted_rows.As<uint32_t>(), d_selection.As<uint32_t>(),
                d_grp_start.As<uint32_t>(), d_grp_end.As<uint32_t>(), num_groups,
                static_cast<uint32_t>(sorted_cnt), is_qcont, rank, previous,
                d_list_offs.As<uint32_t>(), q, values, single_output, picks, d_abort_flag);
            if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            previous = rank;
        }
        return TENZZA_AGG_OK;
    };

    auto children = std::make_unique<TenzzaColumnView[]>(1u);
    auto &child_view = children[0];
    if (is_qcont) {
        ScopedDevBuf d_child_values(device_id);
        uint64_t value_bytes = 0ULL;
        if (MulOverflowU64(total_child, single_output ? sizeof(float) : sizeof(double), &value_bytes)) {
            return TENZZA_AGG_ERR_OVERFLOW;
        }
        if (total_child > 0ULL) {
            if (!d_child_values.Alloc(value_bytes)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
            if (select) {
                wrc = select_list(d_child_values.ptr, nullptr);
                if (wrc != TENZZA_AGG_OK) return wrc;
            } else {
                EvalQuantileContSlotsKernel<<<GridBlocksFor(total_child), kBlockThreads, 0, nullptr>>>(
                    d_val_col.As<AggColDev>(), d_sorted_rows.As<uint32_t>(),
                    d_grp_start.As<uint32_t>(), d_grp_end.As<uint32_t>(), d_list_offs.As<uint32_t>(),
                    d_quantiles.As<TenzzaAggExtSpec>(), num_groups, total_child, d_child_values.ptr, single_output,
                    d_abort_flag);
                if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            wrc = SyncDefaultCooperative();
            if (wrc != TENZZA_AGG_OK) return wrc;
        }
        child_view.dtype = list_child_dtype;
        child_view.storage_kind = TENZZA_STORAGE_FLAT;
        child_view.row_count = total_child;
        child_view.d_data = d_child_values.Release();
    } else {
        ScopedDevBuf d_pick_rows(device_id);
        if (total_child > 0ULL) {
            if (!d_pick_rows.Alloc(total_child * sizeof(int32_t))) {
                return TENZZA_AGG_ERR_DEVICE_ALLOC;
            }
            if (select) {
                wrc = select_list(nullptr, d_pick_rows.As<int32_t>());
                if (wrc != TENZZA_AGG_OK) return wrc;
            } else {
                PickQuantileDiscSlotsKernel<<<GridBlocksFor(total_child), kBlockThreads, 0, nullptr>>>(
                    d_sorted_rows.As<uint32_t>(), d_grp_start.As<uint32_t>(),
                    d_grp_end.As<uint32_t>(), d_list_offs.As<uint32_t>(), d_quantiles.As<TenzzaAggExtSpec>(),
                    num_groups, total_child, d_pick_rows.As<int32_t>(), d_abort_flag);
                if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            wrc = SyncDefaultCooperative();
            if (wrc != TENZZA_AGG_OK) return wrc;
        }
        OwnedColView disc_child(device_id);
        const int32_t grc = GatherColumnAllocAgg(
            *spec->value_col, (total_child > 0ULL) ? d_pick_rows.As<int32_t>() : nullptr,
            total_child, /*allow_null_sentinel=*/0u, disc_child, device_id);
        if (grc != TENZZA_AGG_OK) return grc;
        child_view = disc_child.Release();
    }

    dst_out->dtype = TENZZA_DTYPE_LIST;
    dst_out->storage_kind = TENZZA_STORAGE_NESTED_LIST;
    dst_out->row_count = num_groups;
    dst_out->d_offs = static_cast<uint32_t *>(d_list_offs.Release());
    if (h_any_null != 0u) {
        dst_out->d_valid_bits = static_cast<uint64_t *>(d_list_valid.Release());
        dst_out->has_nulls = 1u;
    } else {
        dst_out->has_nulls = 0u;
    }
    dst_out->nested_num_children = 1u;
    dst_out->nested_children = children.release();
    return TENZZA_AGG_OK;
} catch (...) {
    return TENZZA_AGG_ERR_DEVICE_ALLOC;
}
