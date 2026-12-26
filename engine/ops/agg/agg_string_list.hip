// SPDX-License-Identifier: Apache-2.0
// Tier-1 GPU STRING_AGG / LIST_AGG / ARRAY_AGG with optional ORDER BY & DISTINCT:
//   - tenzza_agg_string_list_eval
//   - tenzza_agg_free_nested_output
// Branch-free pipeline: active bitmask -> tenzza_sort_multi_key_filtered -> O(N) dedup ->
// segment boundary detection -> tenzza_prim_prefix_sum -> parallel per-element scatter (ZERO
// per-group serial loops!). Portable across NVIDIA CUDA and AMD ROCm HIP (zero CUB/rocPRIM).

#include "ops/agg/agg_string_list.hpp"

namespace tenzza::agg::t1 {
namespace {

__global__ void FillIotaI32AggKernel(int32_t *__restrict__ d_out, uint64_t n) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; i < n;
         i += stride) {
        d_out[i] = static_cast<int32_t>(i);
    }
}

__global__ void BuildActiveRowMaskKernel(const AggColDev *__restrict__ d_val_col,
                                         const uint32_t *__restrict__ d_group_ids_or_null,
                                         const uint64_t *__restrict__ d_filter_bits_or_null,
                                         uint64_t row_count,
                                         uint64_t num_groups,
                                         bool keep_null_values,
                                         uint64_t *__restrict__ d_active_mask,
                                         unsigned long long *__restrict__ d_active_count,
                                         uint32_t *__restrict__ d_oob_flag,
                                         const volatile uint32_t *d_abort_flag) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ uint64_t s_cnt[kBlockThreads];
    __shared__ uint32_t s_cancel;
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint64_t local_cnt = 0ULL;
    uint32_t local_oob = 0u;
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
                local_oob = 1u;
                ok = false;
            }
            if (ok && d_filter_bits_or_null != nullptr &&
                !BitmaskValid(d_filter_bits_or_null, row)) {
                ok = false;
            }
            if (ok && !keep_null_values && !AggColRowIsValidDev(*d_val_col, row)) {
                ok = false;
            }
            if (ok) {
                active = 1u;
                ++local_cnt;
            }
        }
        PackBlockValidBits(s_valid, active, blk, row_count, d_active_mask, nullptr);
    }

    s_cnt[tid] = local_cnt;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) s_cnt[tid] += s_cnt[tid + s];
        __syncthreads();
    }
    if (tid == 0u && s_cnt[0] > 0ULL) {
        atomicAdd(d_active_count, static_cast<unsigned long long>(s_cnt[0]));
    }
    if (local_oob != 0u) atomicOr(d_oob_flag, 1u);
}

__global__ void ScatterOrdRankKernel(const uint32_t *__restrict__ d_ord_rows,
                                     uint64_t count,
                                     uint32_t *__restrict__ d_row_ord_rank) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; i < count;
         i += stride) {
        d_row_ord_rank[d_ord_rows[i]] = static_cast<uint32_t>(i);
    }
}

__global__ void MarkDistinctHeadsKernel(const AggColDev *__restrict__ d_eq_col,
                                        const uint32_t *__restrict__ d_group_ids_or_null,
                                        const uint32_t *__restrict__ d_sorted_rows,
                                        uint64_t count,
                                        const uint32_t *__restrict__ d_row_ord_rank_or_null,
                                        uint8_t *__restrict__ d_keep_flags,
                                        const volatile uint32_t *d_abort_flag) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint32_t cancel_iter = 0u;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; i < count;
         i += stride, ++cancel_iter) {
        if (cancel_iter > 0u && (cancel_iter & 1023u) == 0u &&
            tenzza::runtime::DeviceCancelFlagTripped(d_abort_flag)) {
            return;
        }
        const uint32_t r_cur = d_sorted_rows[i];
        bool is_head = (i == 0ULL);
        if (!is_head) {
            const uint32_t r_prev = d_sorted_rows[i - 1ULL];
            const uint32_t g_cur = (d_group_ids_or_null != nullptr) ? d_group_ids_or_null[r_cur] : 0u;
            const uint32_t g_prev =
                (d_group_ids_or_null != nullptr) ? d_group_ids_or_null[r_prev] : 0u;
            is_head = (g_cur != g_prev) || !AggScalarValuesEqualDev(*d_eq_col, r_cur, r_prev);
        }
        if (d_row_ord_rank_or_null != nullptr) {
            if (is_head) {
                d_keep_flags[d_row_ord_rank_or_null[r_cur]] = 1u;
            }
        } else {
            d_keep_flags[i] = is_head ? 1u : 0u;
        }
    }
}

__global__ void GatherU32ByIdxKernel(const uint32_t *__restrict__ d_src,
                                     const uint32_t *__restrict__ d_idx,
                                     uint64_t count,
                                     uint32_t *__restrict__ d_dst) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; i < count;
         i += stride) {
        d_dst[i] = d_src[d_idx[i]];
    }
}

__global__ void ComputeGroupBoundariesKernel(const uint32_t *__restrict__ d_final_rows,
                                             const uint32_t *__restrict__ d_group_ids_or_null,
                                             uint64_t count,
                                             uint32_t *__restrict__ d_grp_start,
                                             uint32_t *__restrict__ d_grp_end) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; i < count;
         i += stride) {
        const uint32_t gid =
            (d_group_ids_or_null != nullptr) ? d_group_ids_or_null[d_final_rows[i]] : 0u;
        if (i == 0ULL) {
            d_grp_start[gid] = 0u;
        } else {
            const uint32_t prev_gid =
                (d_group_ids_or_null != nullptr) ? d_group_ids_or_null[d_final_rows[i - 1ULL]] : 0u;
            if (gid != prev_gid) {
                d_grp_start[gid] = static_cast<uint32_t>(i);
            }
        }
        if (i + 1ULL == count) {
            d_grp_end[gid] = static_cast<uint32_t>(count);
        } else {
            const uint32_t next_gid =
                (d_group_ids_or_null != nullptr) ? d_group_ids_or_null[d_final_rows[i + 1ULL]] : 0u;
            if (gid != next_gid) {
                d_grp_end[gid] = static_cast<uint32_t>(i + 1ULL);
            }
        }
    }
}

__global__ void MeasureStringAggElemContribKernel(const AggColDev *__restrict__ d_val_col,
                                                  const uint32_t *__restrict__ d_final_rows,
                                                  const uint32_t *__restrict__ d_group_ids_or_null,
                                                  uint64_t count,
                                                  uint32_t sep_len,
                                                  uint64_t *__restrict__ d_elem_contrib,
                                                  const volatile uint32_t *d_abort_flag) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint32_t cancel_iter = 0u;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; i < count;
         i += stride, ++cancel_iter) {
        if (cancel_iter > 0u && (cancel_iter & 1023u) == 0u &&
            tenzza::runtime::DeviceCancelFlagTripped(d_abort_flag)) {
            return;
        }
        const uint32_t row = d_final_rows[i];
        bool is_first = (i == 0ULL);
        if (!is_first) {
            const uint32_t g_cur = (d_group_ids_or_null != nullptr) ? d_group_ids_or_null[row] : 0u;
            const uint32_t g_prev =
                (d_group_ids_or_null != nullptr) ? d_group_ids_or_null[d_final_rows[i - 1ULL]] : 0u;
            is_first = (g_cur != g_prev);
        }
        const uint32_t elem_len = AggVarcharDecodedLenDev(*d_val_col, row);
        d_elem_contrib[i] =
            static_cast<uint64_t>(elem_len) + (is_first ? 0ULL : static_cast<uint64_t>(sep_len));
    }
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        d_elem_contrib[count] = 0ULL;
    }
}

__global__ void BuildStringAggGroupMetaKernel(const uint32_t *__restrict__ d_grp_start,
                                              const uint32_t *__restrict__ d_grp_end,
                                              const uint64_t *__restrict__ d_elem_byte_offs,
                                              uint64_t num_groups,
                                              uint32_t *__restrict__ d_out_lens,
                                              uint64_t *__restrict__ d_out_valid_bits,
                                              uint32_t *__restrict__ d_any_null) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;

    for (uint64_t blk = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; blk < num_groups;
         blk += block_stride) {
        const uint64_t g = blk + tid;
        uint8_t vf = 0u;
        if (g < num_groups) {
            const uint32_t st = d_grp_start[g];
            const uint32_t en = d_grp_end[g];
            if (en > st) {
                vf = 1u;
                d_out_lens[g] = static_cast<uint32_t>(d_elem_byte_offs[en] - d_elem_byte_offs[st]);
            } else {
                d_out_lens[g] = 0u;
            }
        }
        PackBlockValidBits(s_valid, vf, blk, num_groups, d_out_valid_bits, d_any_null);
    }
    if (blockIdx.x == 0u && tid == 0u) {
        d_out_lens[num_groups] = 0u;
    }
}

__global__ void WriteStringAggElementsKernel(const AggColDev *__restrict__ d_val_col,
                                             const uint32_t *__restrict__ d_final_rows,
                                             const uint32_t *__restrict__ d_group_ids_or_null,
                                             const uint64_t *__restrict__ d_elem_byte_offs,
                                             uint64_t count,
                                             const uint8_t *__restrict__ d_sep_or_null,
                                             uint32_t sep_len,
                                             uint8_t *__restrict__ d_out_bytes,
                                             const volatile uint32_t *d_abort_flag) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint32_t cancel_iter = 0u;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; i < count;
         i += stride, ++cancel_iter) {
        if (cancel_iter > 0u && (cancel_iter & 1023u) == 0u &&
            tenzza::runtime::DeviceCancelFlagTripped(d_abort_flag)) {
            return;
        }
        const uint32_t row = d_final_rows[i];
        bool is_first = (i == 0ULL);
        if (!is_first) {
            const uint32_t g_cur = (d_group_ids_or_null != nullptr) ? d_group_ids_or_null[row] : 0u;
            const uint32_t g_prev =
                (d_group_ids_or_null != nullptr) ? d_group_ids_or_null[d_final_rows[i - 1ULL]] : 0u;
            is_first = (g_cur != g_prev);
        }
        uint32_t dst_pos = static_cast<uint32_t>(d_elem_byte_offs[i]);
        if (!is_first && sep_len > 0u && d_sep_or_null != nullptr) {
            for (uint32_t s = 0u; s < sep_len; ++s) {
                d_out_bytes[dst_pos + s] = d_sep_or_null[s];
            }
            dst_pos += sep_len;
        }
        AggVarcharCopyBytesDev(*d_val_col, row, d_out_bytes, dst_pos);
    }
}

__global__ void BuildListAggGroupMetaKernel(const uint32_t *__restrict__ d_grp_start,
                                            const uint32_t *__restrict__ d_grp_end,
                                            uint64_t num_groups,
                                            uint32_t *__restrict__ d_grp_lens,
                                            uint64_t *__restrict__ d_out_valid_bits,
                                            uint32_t *__restrict__ d_any_null) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;

    for (uint64_t blk = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; blk < num_groups;
         blk += block_stride) {
        const uint64_t g = blk + tid;
        uint8_t vf = 0u;
        if (g < num_groups) {
            const uint32_t st = d_grp_start[g];
            const uint32_t en = d_grp_end[g];
            const uint32_t len = (en > st) ? (en - st) : 0u;
            d_grp_lens[g] = len;
            vf = (len > 0u) ? 1u : 0u;
        }
        PackBlockValidBits(s_valid, vf, blk, num_groups, d_out_valid_bits, d_any_null);
    }
    if (blockIdx.x == 0u && tid == 0u) {
        d_grp_lens[num_groups] = 0u;
    }
}

// Emits an empty or all-NULL flat VARCHAR result of length `num_groups`.
int32_t EmitAllNullOrEmptyVarchar(uint64_t num_groups,
                                  TenzzaColumnView *dst_out,
                                  int32_t device_id) {
    *dst_out = TenzzaColumnView{};
    dst_out->dtype = TENZZA_DTYPE_VARCHAR;
    dst_out->storage_kind = TENZZA_STORAGE_FLAT;
    dst_out->row_count = num_groups;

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

// Emits an empty or all-NULL NESTED_LIST result of length `num_groups` with 0-row child schema.
int32_t EmitAllNullOrEmptyList(const TenzzaColumnView &value_col,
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

    OwnedColView empty_child(device_id);
    const int32_t crc =
        GatherColumnAllocAgg(value_col, nullptr, 0ULL, /*allow_null_sentinel=*/0u, empty_child,
                             device_id);
    if (crc != TENZZA_AGG_OK) return crc;

    auto *children = new TenzzaColumnView[1]{};
    children[0] = empty_child.Release();
    dst_out->d_offs = static_cast<uint32_t *>(d_offs.Release());
    if (num_groups > 0ULL) {
        dst_out->d_valid_bits = static_cast<uint64_t *>(d_valid.Release());
        dst_out->has_nulls = 1u;
    }
    dst_out->nested_num_children = 1u;
    dst_out->nested_children = children;
    return TENZZA_AGG_OK;
}

} // namespace

int32_t MaterializeIndexedFlatColAgg(const TenzzaColumnView &src,
                                     uint64_t expected_rows,
                                     OwnedColView &dst,
                                     int32_t device_id) {
    dst.Reset();
    dst.device_id = device_id;
    uint64_t iota_bytes = 0ULL;
    if (MulOverflowU64(expected_rows, sizeof(int32_t), &iota_bytes)) {
        return TENZZA_AGG_ERR_OVERFLOW;
    }
    ScopedDevBuf d_iota(device_id);
    if (!d_iota.Alloc(iota_bytes)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
    if (expected_rows > 0ULL) {
        FillIotaI32AggKernel<<<GridBlocksFor(expected_rows), kBlockThreads, 0, nullptr>>>(
            d_iota.As<int32_t>(), expected_rows);
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        const int32_t wrc = SyncDefaultCooperative();
        if (wrc != TENZZA_AGG_OK) return wrc;
    }
    return GatherColumnAllocAgg(src, d_iota.As<int32_t>(), expected_rows,
                                /*allow_null_sentinel=*/0u, dst, device_id);
}

} // namespace tenzza::agg::t1

extern "C" void tenzza_agg_free_nested_output(TenzzaColumnView *col_view, int32_t device_id) {
    tenzza_prim_free_nested_column(col_view, device_id);
}

extern "C" int32_t tenzza_agg_string_list_eval(const TenzzaStringListAggSpec *spec,
                                               TenzzaColumnView *dst_out,
                                               int32_t device_id) {
    using namespace tenzza::agg::t1;
    if (!spec || !dst_out || !spec->value_col) return TENZZA_AGG_ERR_INVALID_ARG;
    *dst_out = TenzzaColumnView{};

    if (spec->num_order_cols > TENZZA_AGG_MAX_ORDER_KEYS ||
        (spec->num_order_cols > 0u && !spec->order_cols)) {
        return TENZZA_AGG_ERR_INVALID_ARG;
    }
    if (spec->num_groups > 1ULL && spec->row_count > 0ULL && !spec->d_group_ids_or_null) {
        return TENZZA_AGG_ERR_INVALID_ARG;
    }
    if (spec->value_col->row_count != spec->row_count) return TENZZA_AGG_ERR_INVALID_ARG;
    for (uint32_t k = 0u; k < spec->num_order_cols; ++k) {
        if (spec->order_cols[k].row_count != spec->row_count) return TENZZA_AGG_ERR_INVALID_ARG;
    }
    const bool is_list = (spec->is_list_output != 0u);
    if (!is_list) {
        if (spec->value_col->dtype != TENZZA_DTYPE_VARCHAR) return TENZZA_AGG_ERR_INVALID_ARG;
        if (spec->sep_is_null == 0u && spec->sep_len > 0u && !spec->h_sep_or_null) {
            return TENZZA_AGG_ERR_INVALID_ARG;
        }
    }

    const int32_t dev_rc = ValidateDevice(device_id);
    if (dev_rc != TENZZA_AGG_OK) return dev_rc;
    if (tenzza::runtime::IsActiveThreadCancelled()) return TENZZA_ERR_CANCELLED;

    uint64_t row_count = spec->row_count;
    const uint64_t num_groups = spec->num_groups;
    if (row_count > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) ||
        num_groups > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return TENZZA_AGG_ERR_UNSUPPORTED;
    }

    // Handle 0 groups or NULL separator for STRING_AGG or 0 input rows cleanly.
    if (num_groups == 0ULL || row_count == 0ULL || (!is_list && spec->sep_is_null != 0u)) {
        return is_list ? EmitAllNullOrEmptyList(*spec->value_col, num_groups, dst_out, device_id)
                       : EmitAllNullOrEmptyVarchar(num_groups, dst_out, device_id);
    }

    ScopedDevBuf payload(device_id), offsets(device_id), lengths(device_id), validity(device_id);
    TenzzaColumnView compact{};
    TenzzaStringListAggSpec reduced{};
    const auto &native_input = *spec->value_col;
    if (!is_list && spec->is_distinct && !spec->num_order_cols && num_groups == 1ULL &&
        !spec->d_group_ids_or_null && native_input.storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF &&
        !native_input.d_indexed_row_ids) {
        TenzzaLocalDictWeightsPlan plan{};
        void *raw = nullptr;
        const int32_t rc = tenzza_storage_local_dict_weights_prepare(
            native_input.store_table_hash, native_input.store_table_rows ? native_input.store_table_rows : row_count,
            native_input.store_col_idx, spec->d_filter_bits_or_null, row_count, row_count / 2ULL,
            &plan, &raw, device_id);
        std::unique_ptr<void, decltype(&tenzza_storage_local_dict_weights_destroy)> handle(
            raw, tenzza_storage_local_dict_weights_destroy);
        if (rc < 0) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        if (rc == 0) {
            if (!plan.out_rows) return EmitAllNullOrEmptyVarchar(num_groups, dst_out, device_id);
            ScopedDevBuf weights(device_id);
            if (!payload.Alloc(std::max<uint64_t>(1ULL, plan.out_bytes)) ||
                !offsets.Alloc((plan.out_rows + 1ULL) * sizeof(uint32_t)) ||
                !lengths.Alloc(plan.out_rows * sizeof(uint32_t)) ||
                !weights.Alloc(plan.out_rows * sizeof(int64_t)) ||
                (plan.out_has_nulls && !validity.Alloc(NumBitmaskWords(plan.out_rows) * sizeof(uint64_t)))) {
                return TENZZA_AGG_ERR_DEVICE_ALLOC;
            }
            compact.storage_kind = TENZZA_STORAGE_FLAT;
            compact.dtype = TENZZA_DTYPE_VARCHAR;
            compact.row_count = plan.out_rows;
            compact.byte_count = plan.out_bytes;
            compact.has_nulls = plan.out_has_nulls;
            compact.d_data = payload.ptr;
            compact.d_offs = offsets.As<uint32_t>();
            compact.d_lens = lengths.As<uint32_t>();
            compact.d_valid_bits = validity.As<uint64_t>();
            if (tenzza_storage_local_dict_weights_materialize(
                    handle.get(), compact.d_data, compact.d_offs, compact.d_lens,
                    compact.d_valid_bits, weights.As<int64_t>(), device_id) != 0) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            reduced = *spec;
            reduced.value_col = &compact;
            reduced.d_filter_bits_or_null = nullptr;
            reduced.row_count = plan.out_rows;
            spec = &reduced;
            row_count = reduced.row_count;
        }
    }

    std::vector<std::shared_ptr<void>> pins;
    AggColDev val_col_h{};
    const int32_t vrc = ResolveAggColDev(*spec->value_col, row_count, /*allow_nested=*/is_list,
                                         device_id, pins, val_col_h);
    if (vrc != TENZZA_AGG_OK) return vrc;

    ScopedDevBuf d_val_col(device_id);
    if (!d_val_col.Alloc(sizeof(AggColDev))) return TENZZA_AGG_ERR_DEVICE_ALLOC;
    if (tenzza_memcpy_h2d(d_val_col.ptr, &val_col_h, sizeof(AggColDev), device_id) !=
        TENZZA_PRIM_OK) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }

    // Step 1: Build active row bitmask combining d_filter_bits_or_null & value validity.
    const bool keep_nulls = is_list && (spec->preserve_null_elements != 0u);
    const uint64_t mask_bytes = NumBitmaskWords(row_count) * sizeof(uint64_t);
    ScopedDevBuf d_active_mask(device_id);
    ScopedDevBuf d_active_cnt_buf(device_id);
    ScopedDevBuf d_oob_flag(device_id);
    if (!d_active_mask.Alloc(mask_bytes) || !d_active_cnt_buf.Alloc(sizeof(unsigned long long)) ||
        !d_oob_flag.Alloc(sizeof(uint32_t))) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    if (tenzza_device_memset(d_active_cnt_buf.ptr, 0, sizeof(unsigned long long), device_id) !=
            TENZZA_PRIM_OK ||
        tenzza_device_memset(d_oob_flag.ptr, 0, sizeof(uint32_t), device_id) != TENZZA_PRIM_OK) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }

    const volatile uint32_t *d_abort_flag = tenzza::runtime::GetActiveThreadCancelFlag();
    BuildActiveRowMaskKernel<<<GridBlocksFor(row_count), kBlockThreads, 0, nullptr>>>(
        d_val_col.As<AggColDev>(), spec->d_group_ids_or_null, spec->d_filter_bits_or_null,
        row_count, num_groups, keep_nulls, d_active_mask.As<uint64_t>(),
        d_active_cnt_buf.As<unsigned long long>(), d_oob_flag.As<uint32_t>(), d_abort_flag);
    if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    int32_t wrc = SyncDefaultCooperative();
    if (wrc != TENZZA_AGG_OK) return wrc;

    unsigned long long h_active_cnt_ull = 0ULL;
    uint32_t h_oob = 0u;
    if (tenzza_memcpy_d2h(&h_active_cnt_ull, d_active_cnt_buf.ptr, sizeof(unsigned long long),
                          device_id) != TENZZA_PRIM_OK ||
        tenzza_memcpy_d2h(&h_oob, d_oob_flag.ptr, sizeof(uint32_t), device_id) != TENZZA_PRIM_OK) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    if (h_oob != 0u) return TENZZA_AGG_ERR_INVALID_ARG;
    const uint64_t active_cnt = static_cast<uint64_t>(h_active_cnt_ull);
    if (active_cnt == 0ULL) {
        return is_list ? EmitAllNullOrEmptyList(*spec->value_col, num_groups, dst_out, device_id)
                       : EmitAllNullOrEmptyVarchar(num_groups, dst_out, device_id);
    }

    // Step 2: Order & optionally deduplicate surviving rows via tenzza_sort_multi_key_filtered.
    const bool has_gid_col = (num_groups > 1ULL || spec->d_group_ids_or_null != nullptr);
    TenzzaColumnView gid_view{};
    if (has_gid_col) {
        gid_view.d_data = const_cast<uint32_t *>(spec->d_group_ids_or_null);
        gid_view.row_count = row_count;
        gid_view.dtype = TENZZA_DTYPE_U32;
        gid_view.storage_kind = TENZZA_STORAGE_FLAT;
    }

    std::vector<OwnedColView> sort_mats;
    TenzzaColumnView order_sviews[TENZZA_AGG_MAX_ORDER_KEYS]{};
    for (uint32_t k = 0u; k < spec->num_order_cols; ++k) {
        const int32_t prc = PrepareSortCompatibleView(spec->order_cols[k], row_count, device_id,
                                                      sort_mats, order_sviews[k]);
        if (prc != TENZZA_AGG_OK) return prc;
    }

    auto run_filtered_sort = [&](const TenzzaColumnView *cols, const TenzzaSortKeySpec *skeys,
                                 uint32_t nkeys, uint8_t stable, uint32_t *d_out_ids,
                                 uint64_t &out_cnt) -> int32_t {
        TenzzaTableDesc tbl{};
        tbl.num_cols = nkeys;
        tbl.row_count = row_count;
        tbl.cols = cols;

        TenzzaSortPlanDesc splan{};
        splan.num_keys = nkeys;
        splan.stable_tiebreak = stable;
        splan.keys = skeys;

        const int32_t src = tenzza_sort_multi_key_filtered(
            &tbl, &splan, d_active_mask.As<uint64_t>(), d_out_ids, &out_cnt, device_id);
        if (src == TENZZA_ERR_CANCELLED) return TENZZA_ERR_CANCELLED;
        if (src == TENZZA_SORT_ERR_NON_BINARY_COLLATION) return TENZZA_AGG_ERR_NON_BINARY_COLLATION;
        if (src == TENZZA_SORT_ERR_DEVICE_ALLOC) return TENZZA_AGG_ERR_DEVICE_ALLOC;
        if (src == TENZZA_SORT_ERR_UNSUPPORTED) return TENZZA_AGG_ERR_UNSUPPORTED;
        return (src == TENZZA_SORT_OK) ? TENZZA_AGG_OK : TENZZA_AGG_ERR_KERNEL_LAUNCH;
    };

    ScopedDevBuf d_final_rows(device_id);
    if (!d_final_rows.Alloc(active_cnt * sizeof(uint32_t))) return TENZZA_AGG_ERR_DEVICE_ALLOC;
    uint64_t final_cnt = 0ULL;

    if (spec->is_distinct == 0u) {
        if (!has_gid_col && spec->num_order_cols == 0u) {
            // Ungrouped, unordered, non-distinct: compact active bitmask directly in O(N).
            ScopedDevBuf d_tmp_compact(device_id);
            if (!d_tmp_compact.Alloc(row_count * sizeof(uint32_t))) {
                return TENZZA_AGG_ERR_DEVICE_ALLOC;
            }
            const int32_t sel_rc = tenzza_prim_select_nonzero(
                nullptr, d_active_mask.As<uint64_t>(), row_count, d_tmp_compact.As<uint32_t>(),
                &final_cnt, device_id);
            if (sel_rc == TENZZA_PRIM_ERR_CANCELLED) return TENZZA_ERR_CANCELLED;
            if (sel_rc != TENZZA_PRIM_OK) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            d_final_rows = std::move(d_tmp_compact);
        } else {
            TenzzaColumnView scols[TENZZA_AGG_MAX_ORDER_KEYS + 1u]{};
            TenzzaSortKeySpec skeys[TENZZA_AGG_MAX_ORDER_KEYS + 1u]{};
            uint32_t nk = 0u;
            if (has_gid_col) {
                scols[nk] = gid_view;
                skeys[nk].col_idx = nk;
                skeys[nk].order_flags = TENZZA_ORDER_ASC;
                ++nk;
            }
            for (uint32_t k = 0u; k < spec->num_order_cols; ++k) {
                scols[nk] = order_sviews[k];
                skeys[nk].col_idx = nk;
                skeys[nk].order_flags = spec->order_flags[k];
                ++nk;
            }
            const int32_t src =
                run_filtered_sort(scols, skeys, nk, /*stable=*/1u, d_final_rows.As<uint32_t>(),
                                  final_cnt);
            if (src != TENZZA_AGG_OK) return src;
        }
    } else {
        // DISTINCT: prepare value sort view & equality descriptor (encoding nested columns if any).
        TenzzaColumnView val_sview{};
        const int32_t vprc = PrepareSortCompatibleView(*spec->value_col, row_count, device_id,
                                                       sort_mats, val_sview);
        if (vprc != TENZZA_AGG_OK) return vprc;

        const AggColDev *d_eq_col_ptr = d_val_col.As<AggColDev>();
        ScopedDevBuf d_eq_col_override(device_id);
        if (IsNestedStorageKind(spec->value_col->storage_kind)) {
            AggColDev enc_h{};
            const int32_t erc = ResolveAggColDev(val_sview, row_count, /*allow_nested=*/false,
                                                 device_id, pins, enc_h);
            if (erc != TENZZA_AGG_OK) return erc;
            if (!d_eq_col_override.Alloc(sizeof(AggColDev))) return TENZZA_AGG_ERR_DEVICE_ALLOC;
            if (tenzza_memcpy_h2d(d_eq_col_override.ptr, &enc_h, sizeof(AggColDev), device_id) !=
                TENZZA_PRIM_OK) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            d_eq_col_ptr = d_eq_col_override.As<AggColDev>();
        }

        if (spec->num_order_cols == 0u) {
            ScopedDevBuf d_sorted_rows(device_id);
            ScopedDevBuf d_keep_flags(device_id);
            ScopedDevBuf d_keep_pos(device_id);
            if (!d_sorted_rows.Alloc(active_cnt * sizeof(uint32_t)) ||
                !d_keep_flags.Alloc(active_cnt) ||
                !d_keep_pos.Alloc(active_cnt * sizeof(uint32_t))) {
                return TENZZA_AGG_ERR_DEVICE_ALLOC;
            }

            TenzzaColumnView scols[2]{};
            TenzzaSortKeySpec skeys[2]{};
            uint32_t nk = 0u;
            if (has_gid_col) {
                scols[nk] = gid_view;
                skeys[nk].col_idx = nk;
                skeys[nk].order_flags = TENZZA_ORDER_ASC;
                ++nk;
            }
            scols[nk] = val_sview;
            skeys[nk].col_idx = nk;
            skeys[nk].order_flags = TENZZA_ORDER_ASC | TENZZA_ORDER_NULLS_LAST;
            ++nk;

            uint64_t sorted_cnt = 0ULL;
            const int32_t src =
                run_filtered_sort(scols, skeys, nk, /*stable=*/1u, d_sorted_rows.As<uint32_t>(),
                                  sorted_cnt);
            if (src != TENZZA_AGG_OK) return src;

            MarkDistinctHeadsKernel<<<GridBlocksFor(sorted_cnt), kBlockThreads, 0, nullptr>>>(
                d_eq_col_ptr, spec->d_group_ids_or_null, d_sorted_rows.As<uint32_t>(), sorted_cnt,
                nullptr, d_keep_flags.As<uint8_t>(), d_abort_flag);
            if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            wrc = SyncDefaultCooperative();
            if (wrc != TENZZA_AGG_OK) return wrc;

            const int32_t sel_rc = tenzza_prim_select_nonzero(
                d_keep_flags.As<uint8_t>(), nullptr, sorted_cnt, d_keep_pos.As<uint32_t>(),
                &final_cnt, device_id);
            if (sel_rc == TENZZA_PRIM_ERR_CANCELLED) return TENZZA_ERR_CANCELLED;
            if (sel_rc != TENZZA_PRIM_OK) return TENZZA_AGG_ERR_KERNEL_LAUNCH;

            if (final_cnt > 0ULL) {
                GatherU32ByIdxKernel<<<GridBlocksFor(final_cnt), kBlockThreads, 0, nullptr>>>(
                    d_sorted_rows.As<uint32_t>(), d_keep_pos.As<uint32_t>(), final_cnt,
                    d_final_rows.As<uint32_t>());
                if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                wrc = SyncDefaultCooperative();
                if (wrc != TENZZA_AGG_OK) return wrc;
            }
        } else {
            // DISTINCT + ORDER BY:
            // Pass 1 sorts by (gid, order_cols...) -> d_ord_rows[0..M-1], giving exact order rank.
            // Pass 2 sorts by (gid, value, ord_rank) -> marks earliest ord_rank per distinct value
            // directly in d_keep_ord[0..M-1], then compacts d_ord_rows in exact ORDER BY order!
            ScopedDevBuf d_ord_rows(device_id);
            ScopedDevBuf d_row_ord_rank(device_id);
            ScopedDevBuf d_dedup_rows(device_id);
            ScopedDevBuf d_keep_ord(device_id);
            ScopedDevBuf d_keep_pos(device_id);
            if (!d_ord_rows.Alloc(active_cnt * sizeof(uint32_t)) ||
                !d_row_ord_rank.Alloc(row_count * sizeof(uint32_t)) ||
                !d_dedup_rows.Alloc(active_cnt * sizeof(uint32_t)) ||
                !d_keep_ord.Alloc(active_cnt) || !d_keep_pos.Alloc(active_cnt * sizeof(uint32_t))) {
                return TENZZA_AGG_ERR_DEVICE_ALLOC;
            }

            TenzzaColumnView p1_cols[TENZZA_AGG_MAX_ORDER_KEYS + 1u]{};
            TenzzaSortKeySpec p1_keys[TENZZA_AGG_MAX_ORDER_KEYS + 1u]{};
            uint32_t p1_nk = 0u;
            if (has_gid_col) {
                p1_cols[p1_nk] = gid_view;
                p1_keys[p1_nk].col_idx = p1_nk;
                p1_keys[p1_nk].order_flags = TENZZA_ORDER_ASC;
                ++p1_nk;
            }
            for (uint32_t k = 0u; k < spec->num_order_cols; ++k) {
                p1_cols[p1_nk] = order_sviews[k];
                p1_keys[p1_nk].col_idx = p1_nk;
                p1_keys[p1_nk].order_flags = spec->order_flags[k];
                ++p1_nk;
            }
            uint64_t ord_cnt = 0ULL;
            int32_t src = run_filtered_sort(p1_cols, p1_keys, p1_nk, /*stable=*/1u,
                                            d_ord_rows.As<uint32_t>(), ord_cnt);
            if (src != TENZZA_AGG_OK) return src;

            ScatterOrdRankKernel<<<GridBlocksFor(ord_cnt), kBlockThreads, 0, nullptr>>>(
                d_ord_rows.As<uint32_t>(), ord_cnt, d_row_ord_rank.As<uint32_t>());
            if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            wrc = SyncDefaultCooperative();
            if (wrc != TENZZA_AGG_OK) return wrc;

            TenzzaColumnView rank_view{};
            rank_view.d_data = d_row_ord_rank.ptr;
            rank_view.row_count = row_count;
            rank_view.dtype = TENZZA_DTYPE_U32;
            rank_view.storage_kind = TENZZA_STORAGE_FLAT;

            TenzzaColumnView p2_cols[3]{};
            TenzzaSortKeySpec p2_keys[3]{};
            uint32_t p2_nk = 0u;
            if (has_gid_col) {
                p2_cols[p2_nk] = gid_view;
                p2_keys[p2_nk].col_idx = p2_nk;
                p2_keys[p2_nk].order_flags = TENZZA_ORDER_ASC;
                ++p2_nk;
            }
            p2_cols[p2_nk] = val_sview;
            p2_keys[p2_nk].col_idx = p2_nk;
            p2_keys[p2_nk].order_flags = TENZZA_ORDER_ASC | TENZZA_ORDER_NULLS_LAST;
            ++p2_nk;
            p2_cols[p2_nk] = rank_view;
            p2_keys[p2_nk].col_idx = p2_nk;
            p2_keys[p2_nk].order_flags = TENZZA_ORDER_ASC;
            ++p2_nk;

            uint64_t dedup_cnt = 0ULL;
            src = run_filtered_sort(p2_cols, p2_keys, p2_nk, /*stable=*/0u,
                                    d_dedup_rows.As<uint32_t>(), dedup_cnt);
            if (src != TENZZA_AGG_OK) return src;

            if (tenzza_device_memset(d_keep_ord.ptr, 0, ord_cnt, device_id) != TENZZA_PRIM_OK) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            MarkDistinctHeadsKernel<<<GridBlocksFor(dedup_cnt), kBlockThreads, 0, nullptr>>>(
                d_eq_col_ptr, spec->d_group_ids_or_null, d_dedup_rows.As<uint32_t>(), dedup_cnt,
                d_row_ord_rank.As<uint32_t>(), d_keep_ord.As<uint8_t>(), d_abort_flag);
            if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            wrc = SyncDefaultCooperative();
            if (wrc != TENZZA_AGG_OK) return wrc;

            const int32_t sel_rc = tenzza_prim_select_nonzero(
                d_keep_ord.As<uint8_t>(), nullptr, ord_cnt, d_keep_pos.As<uint32_t>(), &final_cnt,
                device_id);
            if (sel_rc == TENZZA_PRIM_ERR_CANCELLED) return TENZZA_ERR_CANCELLED;
            if (sel_rc != TENZZA_PRIM_OK) return TENZZA_AGG_ERR_KERNEL_LAUNCH;

            if (final_cnt > 0ULL) {
                GatherU32ByIdxKernel<<<GridBlocksFor(final_cnt), kBlockThreads, 0, nullptr>>>(
                    d_ord_rows.As<uint32_t>(), d_keep_pos.As<uint32_t>(), final_cnt,
                    d_final_rows.As<uint32_t>());
                if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                wrc = SyncDefaultCooperative();
                if (wrc != TENZZA_AGG_OK) return wrc;
            }
        }
    }

    if (final_cnt == 0ULL) {
        return is_list ? EmitAllNullOrEmptyList(*spec->value_col, num_groups, dst_out, device_id)
                       : EmitAllNullOrEmptyVarchar(num_groups, dst_out, device_id);
    }

    // Step 3: Compute per-group [grp_start[g], grp_end[g]) in O(N) via boundary detection.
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
    ComputeGroupBoundariesKernel<<<GridBlocksFor(final_cnt), kBlockThreads, 0, nullptr>>>(
        d_final_rows.As<uint32_t>(), spec->d_group_ids_or_null, final_cnt,
        d_grp_start.As<uint32_t>(), d_grp_end.As<uint32_t>());
    if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    wrc = SyncDefaultCooperative();
    if (wrc != TENZZA_AGG_OK) return wrc;

    // Step 4A: Output Mode A — STRING_AGG (flat VARCHAR, 100% parallel per-element byte scatter).
    if (!is_list) {
        ScopedDevBuf d_elem_contrib(device_id);
        ScopedDevBuf d_elem_offs(device_id);
        const uint64_t elem_u64_bytes = (final_cnt + 1ULL) * sizeof(uint64_t);
        if (!d_elem_contrib.Alloc(elem_u64_bytes) || !d_elem_offs.Alloc(elem_u64_bytes)) {
            return TENZZA_AGG_ERR_DEVICE_ALLOC;
        }
        MeasureStringAggElemContribKernel<<<GridBlocksFor(final_cnt), kBlockThreads, 0, nullptr>>>(
            d_val_col.As<AggColDev>(), d_final_rows.As<uint32_t>(), spec->d_group_ids_or_null,
            final_cnt, spec->sep_len, d_elem_contrib.As<uint64_t>(), d_abort_flag);
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        wrc = SyncDefaultCooperative();
        if (wrc != TENZZA_AGG_OK) return wrc;

        const int32_t s64_rc = RunExclusivePrefixU64(
            d_elem_contrib.As<uint64_t>(), d_elem_offs.As<uint64_t>(), final_cnt + 1ULL, device_id);
        if (s64_rc != TENZZA_AGG_OK) return s64_rc;

        uint64_t total_bytes = 0ULL;
        if (tenzza_memcpy_d2h(&total_bytes, d_elem_offs.As<uint64_t>() + final_cnt,
                              sizeof(uint64_t), device_id) != TENZZA_PRIM_OK) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        if (total_bytes > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
            return TENZZA_AGG_ERR_OVERFLOW;
        }

        const uint64_t grp_offs_bytes = (num_groups + 1ULL) * sizeof(uint32_t);
        const uint64_t valid_bytes = NumBitmaskWords(num_groups) * sizeof(uint64_t);
        ScopedDevBuf d_out_lens(device_id);
        ScopedDevBuf d_out_offs(device_id);
        ScopedDevBuf d_out_valid(device_id);
        ScopedDevBuf d_any_null(device_id);
        if (!d_out_lens.Alloc(grp_offs_bytes) || !d_out_offs.Alloc(grp_offs_bytes) ||
            !d_out_valid.Alloc(valid_bytes) || !d_any_null.Alloc(sizeof(uint32_t))) {
            return TENZZA_AGG_ERR_DEVICE_ALLOC;
        }
        if (tenzza_device_memset(d_any_null.ptr, 0, sizeof(uint32_t), device_id) !=
            TENZZA_PRIM_OK) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }

        BuildStringAggGroupMetaKernel<<<GridBlocksFor(num_groups), kBlockThreads, 0, nullptr>>>(
            d_grp_start.As<uint32_t>(), d_grp_end.As<uint32_t>(), d_elem_offs.As<uint64_t>(),
            num_groups, d_out_lens.As<uint32_t>(), d_out_valid.As<uint64_t>(),
            d_any_null.As<uint32_t>());
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        wrc = SyncDefaultCooperative();
        if (wrc != TENZZA_AGG_OK) return wrc;

        const int32_t s32_rc = RunExclusivePrefixU32(
            d_out_lens.As<uint32_t>(), d_out_offs.As<uint32_t>(), num_groups + 1ULL, device_id);
        if (s32_rc != TENZZA_AGG_OK) return s32_rc;

        uint32_t h_any_null = 0u;
        if (tenzza_memcpy_d2h(&h_any_null, d_any_null.ptr, sizeof(uint32_t), device_id) !=
            TENZZA_PRIM_OK) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }

        ScopedDevBuf d_out_bytes(device_id);
        if (total_bytes > 0ULL) {
            ScopedDevBuf d_sep(device_id);
            if (spec->sep_len > 0u) {
                if (!d_sep.Alloc(spec->sep_len)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
                if (tenzza_memcpy_h2d(d_sep.ptr, spec->h_sep_or_null, spec->sep_len, device_id) !=
                    TENZZA_PRIM_OK) {
                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                }
            }
            if (!d_out_bytes.Alloc(total_bytes)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
            WriteStringAggElementsKernel<<<GridBlocksFor(final_cnt), kBlockThreads, 0, nullptr>>>(
                d_val_col.As<AggColDev>(), d_final_rows.As<uint32_t>(), spec->d_group_ids_or_null,
                d_elem_offs.As<uint64_t>(), final_cnt,
                (spec->sep_len > 0u) ? d_sep.As<uint8_t>() : nullptr, spec->sep_len,
                d_out_bytes.As<uint8_t>(), d_abort_flag);
            if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            wrc = SyncDefaultCooperative();
            if (wrc != TENZZA_AGG_OK) return wrc;
        }

        dst_out->dtype = TENZZA_DTYPE_VARCHAR;
        dst_out->storage_kind = TENZZA_STORAGE_FLAT;
        dst_out->row_count = num_groups;
        dst_out->byte_count = total_bytes;
        dst_out->d_data = d_out_bytes.Release();
        dst_out->d_offs = static_cast<uint32_t *>(d_out_offs.Release());
        dst_out->d_lens = static_cast<uint32_t *>(d_out_lens.Release());
        if (h_any_null != 0u) {
            dst_out->d_valid_bits = static_cast<uint64_t *>(d_out_valid.Release());
            dst_out->has_nulls = 1u;
        } else {
            dst_out->has_nulls = 0u;
        }
        return TENZZA_AGG_OK;
    }

    // Step 4B: Output Mode B — LIST_AGG / ARRAY_AGG (Arrow-style TENZZA_STORAGE_NESTED_LIST).
    if (final_cnt > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return TENZZA_AGG_ERR_OVERFLOW;
    }
    const uint64_t grp_offs_bytes = (num_groups + 1ULL) * sizeof(uint32_t);
    const uint64_t valid_bytes = NumBitmaskWords(num_groups) * sizeof(uint64_t);
    ScopedDevBuf d_grp_lens(device_id);
    ScopedDevBuf d_list_offs(device_id);
    ScopedDevBuf d_list_valid(device_id);
    ScopedDevBuf d_any_null(device_id);
    if (!d_grp_lens.Alloc(grp_offs_bytes) || !d_list_offs.Alloc(grp_offs_bytes) ||
        !d_list_valid.Alloc(valid_bytes) || !d_any_null.Alloc(sizeof(uint32_t))) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    if (tenzza_device_memset(d_any_null.ptr, 0, sizeof(uint32_t), device_id) != TENZZA_PRIM_OK) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }

    BuildListAggGroupMetaKernel<<<GridBlocksFor(num_groups), kBlockThreads, 0, nullptr>>>(
        d_grp_start.As<uint32_t>(), d_grp_end.As<uint32_t>(), num_groups,
        d_grp_lens.As<uint32_t>(), d_list_valid.As<uint64_t>(), d_any_null.As<uint32_t>());
    if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    wrc = SyncDefaultCooperative();
    if (wrc != TENZZA_AGG_OK) return wrc;

    const int32_t s32_rc = RunExclusivePrefixU32(
        d_grp_lens.As<uint32_t>(), d_list_offs.As<uint32_t>(), num_groups + 1ULL, device_id);
    if (s32_rc != TENZZA_AGG_OK) return s32_rc;

    uint32_t h_any_null = 0u;
    if (tenzza_memcpy_d2h(&h_any_null, d_any_null.ptr, sizeof(uint32_t), device_id) !=
        TENZZA_PRIM_OK) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }

    OwnedColView child_view(device_id);
    const int32_t grc = GatherColumnAllocAgg(
        *spec->value_col, reinterpret_cast<const int32_t *>(d_final_rows.As<uint32_t>()), final_cnt,
        /*allow_null_sentinel=*/0u, child_view, device_id);
    if (grc != TENZZA_AGG_OK) return grc;

    auto *children = new TenzzaColumnView[1]{};
    children[0] = child_view.Release();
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
    dst_out->nested_children = children;
    return TENZZA_AGG_OK;
}
