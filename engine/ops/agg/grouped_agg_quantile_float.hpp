// SPDX-License-Identifier: Apache-2.0
// The quantile ranking changes are licensed under LicenseRef-MITNAR-1.0.
// Exact DuckDB 1.3.0 signed-zero-preserving scalar QUANTILE_DISC / QUANTILE_CONT / MEDIAN
// for F32 and F64 columns. Inputs with observable ties use order selection
// from the original rows. Ordinary columns retain the shared radix sort.
#pragma once

#include "ops/agg/quantile_selection.hpp"

namespace tenzza::agg {
namespace {

__device__ __forceinline__ double LoadFloatColPreserveZero(const GaggDeviceCol &col,
                                                           uint32_t row) {
    if (col.dtype == TENZZA_DTYPE_F32) {
        return static_cast<double>(tenzza::runtime::semantics::CanonicalizeNaNF32(
            static_cast<const float *>(col.data)[row]));
    }
    return tenzza::runtime::semantics::CanonicalizeNaNF64(
        static_cast<const double *>(col.data)[row]);
}

__device__ __forceinline__ void WriteFloatQuantileContVal(
    void *dst_data, int32_t dst_dtype, uint64_t g, double v_lo, double v_hi,
    uint32_t lo_i, uint32_t hi_i, double frac) {
    const double result = lo_i == hi_i ? v_lo :
        tenzza::common::quantile::InterpolateFloating(v_lo, v_hi, frac, dst_dtype == TENZZA_DTYPE_F32);
    WriteF64Dst(dst_data, dst_dtype, g, result);
}

__global__ void PackSelectionRowsKernel(const uint32_t *gids, const uint32_t *rows,
                                          uint32_t n, uint64_t *packed) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride)
        packed[i] = (static_cast<uint64_t>(gids[i]) << 32u) | rows[i];
}

__global__ void UnpackSelectionRowsKernel(const uint64_t *packed, uint32_t n, uint32_t *gids,
                                          uint32_t *rows) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        if (gids) gids[i] = static_cast<uint32_t>(packed[i] >> 32u);
        rows[i] = static_cast<uint32_t>(packed[i]);
    }
}

__global__ void ExtPackF32CanonRowKernel(GaggDeviceCol val_col, const uint32_t *d_rows,
                                         uint32_t n, uint8_t desc, uint64_t *d_pack_out) {
    const uint32_t stride = gridDim.x * blockDim.x;
    const float *src = static_cast<const float *>(val_col.data);
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const uint32_t r = d_rows[i];
        uint32_t ord = tenzza::runtime::semantics::FloatTotalOrderKey(src[r]);
        if (desc != 0u) ord = ~ord;
        d_pack_out[i] = (static_cast<uint64_t>(ord) << 32u) | static_cast<uint64_t>(r);
    }
}

__global__ void ExtUnpackLowU32Kernel(const uint64_t *d_pack, uint32_t n, uint32_t *d_rows_out) {
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        d_rows_out[i] = static_cast<uint32_t>(d_pack[i] & 0xFFFFFFFFULL);
    }
}

__global__ void ExtExtractF64CanonKeyKernel(GaggDeviceCol val_col, const uint32_t *d_rows,
                                            uint32_t n, uint8_t desc, uint64_t *d_keys_out) {
    const uint32_t stride = gridDim.x * blockDim.x;
    const double *src = static_cast<const double *>(val_col.data);
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        uint64_t ord = tenzza::runtime::semantics::DoubleTotalOrderKey(src[d_rows[i]]);
        if (desc != 0u) ord = ~ord;
        d_keys_out[i] = ord;
    }
}

__global__ void ExtFinalizeQuantileFloatKernel(GaggDeviceCol val_col,
                                               const uint32_t *d_sorted_rows,
                                               const uint32_t *d_grp_start_or_null,
                                               const uint32_t *d_grp_end_or_null,
                                               uint32_t single_group_n, uint64_t out_groups,
                                               uint8_t is_cont, TenzzaAggExtSpec spec, void *dst_data,
                                               int32_t dst_dtype, uint64_t *dst_valid,
                                               uint32_t *d_any_null) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < out_groups; block_row += block_stride) {
        const uint64_t g = block_row + tid;
        uint8_t vf = 0u;
        if (g < out_groups) {
            const uint32_t start = d_grp_start_or_null ? d_grp_start_or_null[g] : 0u;
            const uint32_t end = d_grp_end_or_null ? d_grp_end_or_null[g] : single_group_n;
            const uint32_t n = (end > start) ? (end - start) : 0u;
            if (n == 0u) {
                ZeroSingleDstSlot(dst_data, dst_dtype, g);
            } else if (is_cont == 0u) {
                const uint32_t idx = tenzza::common::quantile::Index(n, spec, true);
                const double v = LoadFloatColPreserveZero(val_col, d_sorted_rows[start + idx]);
                WriteF64Dst(dst_data, dst_dtype, g, v);
                vf = 1u;
            } else {
                const auto rank = tenzza::common::quantile::Ranks(n, true, spec);
                const double lo = LoadFloatColPreserveZero(val_col, d_sorted_rows[start + rank.lo]);
                const double hi = rank.lo == rank.hi ? lo :
                    LoadFloatColPreserveZero(val_col, d_sorted_rows[start + rank.hi]);
                WriteFloatQuantileContVal(dst_data, dst_dtype, g, lo, hi, rank.lo, rank.hi, rank.fraction);
                vf = 1u;
            }
        }
        PackBlockValidBits(s_valid, vf, block_row, out_groups, dst_valid, d_any_null);
    }
}

inline int32_t EvalFloatQuantileBatch(hipStream_t stream, uint8_t *h_meta, const GaggAggDesc &ad,
                                      const TenzzaAggExtSpec *ext_specs, const uint32_t *q_indices,
                                      uint32_t q_count, const GaggAggSet &aggs,
                                      const uint32_t *d_row_gids_or_null, uint64_t num_rows,
                                      uint64_t out_groups, TenzzaColumnView *destinations,
                                      bool *finished, ScratchBudgetTracker &tracker) {
    if (num_rows > 0xFFFFFFFFULL) return TENZZA_AGG_ERR_UNSUPPORTED;
    if (out_groups > 1ULL && d_row_gids_or_null == nullptr) return TENZZA_AGG_ERR_INVALID_ARG;
    const uint8_t desc = ext_specs[q_indices[0]].quantile_desc;
    const bool window = tenzza::common::quantile::IsWindowFrame(ext_specs[q_indices[0]]);

    // Declare all DeviceBufs before StreamSyncGuard so early returns sync before freeing.
    DeviceBuf d_cnt_dev, d_in_gids, d_in_rows;
    DeviceBuf d_k64_a, d_k64_b, d_u32_aux, d_tmp;
    DeviceBuf d_sorted_gids, d_sorted_rows, d_grp_start, d_grp_end, d_any_nulls;
    StreamSyncGuard sync_guard;

    if (!d_cnt_dev.Alloc(2u * sizeof(uint32_t), &tracker) ||
        !d_in_gids.Alloc(static_cast<size_t>(num_rows) * sizeof(uint32_t), &tracker) ||
        !d_in_rows.Alloc(static_cast<size_t>(num_rows) * sizeof(uint32_t), &tracker)) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    sync_guard.Arm(stream);

    if (HipFail(hipMemsetAsync(d_cnt_dev.ptr, 0, 2u * sizeof(uint32_t), stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    const uint32_t rgrid =
        std::min<uint32_t>(kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(num_rows)));
    ExtCompactValidRowsIdKernel<<<rgrid, kBlockThreads, 0, stream>>>(
        ad.val_col, aggs.global_filter, ad.has_filter ? ad.filter_bits : nullptr,
        d_row_gids_or_null, num_rows, d_in_gids.As<uint32_t>(), d_in_rows.As<uint32_t>(),
        d_cnt_dev.As<uint32_t>(), window ? nullptr : d_cnt_dev.As<uint32_t>() + 1u);
    uint32_t vcnt = 0u;
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(h_meta, d_cnt_dev.ptr, 2u * sizeof(uint32_t), hipMemcpyDeviceToHost,
                               stream)) ||
        !SyncExtStream(stream)) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    std::memcpy(&vcnt, h_meta, sizeof(uint32_t));
    uint32_t flags = 0;
    std::memcpy(&flags, h_meta + sizeof(uint32_t), sizeof(flags));
    const bool select = tenzza::common::quantile::NeedsSelection(flags);
    d_cnt_dev.Reset();
    if (!select) d_in_gids.Reset();

    if (vcnt == 0u) {
        sync_guard.Disarm();
        for (uint32_t qi = 0u; qi < q_count; ++qi) {
            const uint32_t orig = q_indices[qi];
            const int32_t wrc =
                WriteAllNullColumn(stream, h_meta, out_groups, &destinations[orig], tracker);
            if (wrc != TENZZA_AGG_OK) return wrc;
            finished[orig] = true;
        }
        return TENZZA_AGG_OK;
    }

    const size_t vn = static_cast<size_t>(vcnt);
    const uint32_t vgrid = std::max<uint32_t>(1u, GridBlocksFor(vn));
    const unsigned int gid_end_bit = static_cast<unsigned int>(QuantileBitsForCount(out_groups));

    size_t t_gid = 0u;
    if (!select && out_groups > 1ULL) {
        if (HipFail(tenzza::runtime::prim::RadixSortPairsBits(
                nullptr, t_gid, static_cast<const uint32_t *>(nullptr),
                static_cast<uint32_t *>(nullptr), static_cast<const uint32_t *>(nullptr),
                static_cast<uint32_t *>(nullptr), vn, false, gid_end_bit, nullptr))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
    }

    if (select) {
        // Restore original within-group order after atomic compaction. The
        // first radix buffer subsequently provides all partition scratch.
        if (!d_k64_a.Alloc(vn * sizeof(uint64_t), &tracker) ||
            !d_k64_b.Alloc(vn * sizeof(uint64_t), &tracker) ||
            !d_sorted_rows.Alloc(vn * sizeof(uint32_t), &tracker) ||
            (out_groups > 1ULL && !d_sorted_gids.Alloc(vn * sizeof(uint32_t), &tracker)))
            return TENZZA_AGG_ERR_DEVICE_ALLOC;
        int selector = 0;
        size_t bytes = 0;
        const unsigned bits = out_groups > 1ULL ? 32u + gid_end_bit : QuantileBitsForCount(num_rows);
        auto sort = [&](void *temp) {
            return tenzza::runtime::prim::RadixSortKeysBitsDoubleBuffer(
                temp, bytes, d_k64_a.As<uint64_t>(), d_k64_b.As<uint64_t>(), selector,
                vn, false, 0u, bits, stream);
        };
        if (HipFail(sort(nullptr))) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        if (!d_tmp.Alloc(std::max(kScratchAlign, bytes), &tracker)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
        PackSelectionRowsKernel<<<vgrid, kBlockThreads, 0, stream>>>(
            d_in_gids.As<uint32_t>(), d_in_rows.As<uint32_t>(), vcnt, d_k64_a.As<uint64_t>());
        if (HipFail(hipGetLastError()) || HipFail(sort(d_tmp.ptr))) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        UnpackSelectionRowsKernel<<<vgrid, kBlockThreads, 0, stream>>>(
            selector ? d_k64_b.As<uint64_t>() : d_k64_a.As<uint64_t>(), vcnt,
            d_sorted_gids.As<uint32_t>(), d_sorted_rows.As<uint32_t>());
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    } else if (ad.val_col.dtype == TENZZA_DTYPE_F32) {
        size_t t_keys = 0u;
        if (HipFail(tenzza::runtime::prim::RadixSortKeys(
                nullptr, t_keys, static_cast<const uint64_t *>(nullptr),
                static_cast<uint64_t *>(nullptr), vn, false, nullptr))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        if (!d_k64_a.Alloc(vn * sizeof(uint64_t), &tracker) ||
            !d_k64_b.Alloc(vn * sizeof(uint64_t), &tracker) ||
            !d_sorted_rows.Alloc(vn * sizeof(uint32_t), &tracker) ||
            !d_tmp.Alloc(std::max<size_t>(kScratchAlign, std::max(t_keys, t_gid)), &tracker)) {
            return TENZZA_AGG_ERR_DEVICE_ALLOC;
        }
        ExtPackF32CanonRowKernel<<<vgrid, kBlockThreads, 0, stream>>>(
            ad.val_col, d_in_rows.As<uint32_t>(), vcnt, desc, d_k64_a.As<uint64_t>());
        size_t s1 = d_tmp.bytes;
        if (HipFail(hipGetLastError()) ||
            HipFail(tenzza::runtime::prim::RadixSortKeys(
                d_tmp.ptr, s1, d_k64_a.As<uint64_t>(), d_k64_b.As<uint64_t>(), vn, false,
                stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        if (out_groups <= 1ULL) {
            ExtUnpackLowU32Kernel<<<vgrid, kBlockThreads, 0, stream>>>(
                d_k64_b.As<uint64_t>(), vcnt, d_sorted_rows.As<uint32_t>());
            if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        } else {
            if (!d_u32_aux.Alloc(vn * sizeof(uint32_t), &tracker) ||
                !d_sorted_gids.Alloc(vn * sizeof(uint32_t), &tracker)) {
                return TENZZA_AGG_ERR_DEVICE_ALLOC;
            }
            ExtUnpackLowU32Kernel<<<vgrid, kBlockThreads, 0, stream>>>(
                d_k64_b.As<uint64_t>(), vcnt, d_in_rows.As<uint32_t>());
            ExtGatherU32ByIdxKernel<<<vgrid, kBlockThreads, 0, stream>>>(
                d_row_gids_or_null, d_in_rows.As<uint32_t>(), vcnt, d_u32_aux.As<uint32_t>());
            size_t s2 = d_tmp.bytes;
            if (HipFail(hipGetLastError()) ||
                HipFail(tenzza::runtime::prim::RadixSortPairsBits(
                    d_tmp.ptr, s2, d_u32_aux.As<uint32_t>(), d_sorted_gids.As<uint32_t>(),
                    d_in_rows.As<uint32_t>(), d_sorted_rows.As<uint32_t>(), vn, false, gid_end_bit,
                    stream))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
        }
    } else {
        const unsigned int row_end_bit = static_cast<unsigned int>(QuantileBitsForCount(num_rows));
        size_t t_row = 0u;
        size_t t_val = 0u;
        if (HipFail(QuantileRadixSortKeysBits<uint32_t>(
                nullptr, t_row, static_cast<const uint32_t *>(nullptr),
                static_cast<uint32_t *>(nullptr), vn, row_end_bit, nullptr)) ||
            HipFail(tenzza::runtime::prim::RadixSortPairs(
                nullptr, t_val, static_cast<const uint64_t *>(nullptr),
                static_cast<uint64_t *>(nullptr), static_cast<const uint32_t *>(nullptr),
                static_cast<uint32_t *>(nullptr), vn, false, nullptr))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        const size_t tmp_need = std::max(t_row, std::max(t_val, t_gid));
        if (!d_u32_aux.Alloc(vn * sizeof(uint32_t), &tracker) ||
            !d_k64_a.Alloc(vn * sizeof(uint64_t), &tracker) ||
            !d_k64_b.Alloc(vn * sizeof(uint64_t), &tracker) ||
            !d_sorted_rows.Alloc(vn * sizeof(uint32_t), &tracker) ||
            !d_tmp.Alloc(std::max<size_t>(kScratchAlign, tmp_need), &tracker)) {
            return TENZZA_AGG_ERR_DEVICE_ALLOC;
        }
        // Pass 0: restore strictly ascending row_id order after atomic compaction.
        size_t s0 = d_tmp.bytes;
        if (HipFail(QuantileRadixSortKeysBits<uint32_t>(
                d_tmp.ptr, s0, d_in_rows.As<uint32_t>(), d_u32_aux.As<uint32_t>(), vn, row_end_bit,
                stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        // Pass 1: stable sort by canonical F64 key (equal -0.0/+0.0 keep ascending row_id).
        ExtExtractF64CanonKeyKernel<<<vgrid, kBlockThreads, 0, stream>>>(
            ad.val_col, d_u32_aux.As<uint32_t>(), vcnt, desc, d_k64_a.As<uint64_t>());
        size_t s1 = d_tmp.bytes;
        uint32_t *val_rows_dst =
            (out_groups <= 1ULL) ? d_sorted_rows.As<uint32_t>() : d_in_rows.As<uint32_t>();
        if (HipFail(hipGetLastError()) ||
            HipFail(tenzza::runtime::prim::RadixSortPairs(
                d_tmp.ptr, s1, d_k64_a.As<uint64_t>(), d_k64_b.As<uint64_t>(),
                d_u32_aux.As<uint32_t>(), val_rows_dst, vn, false, stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        if (out_groups > 1ULL) {
            if (!d_sorted_gids.Alloc(vn * sizeof(uint32_t), &tracker)) {
                return TENZZA_AGG_ERR_DEVICE_ALLOC;
            }
            ExtGatherU32ByIdxKernel<<<vgrid, kBlockThreads, 0, stream>>>(
                d_row_gids_or_null, d_in_rows.As<uint32_t>(), vcnt, d_u32_aux.As<uint32_t>());
            size_t s2 = d_tmp.bytes;
            if (HipFail(hipGetLastError()) ||
                HipFail(tenzza::runtime::prim::RadixSortPairsBits(
                    d_tmp.ptr, s2, d_u32_aux.As<uint32_t>(), d_sorted_gids.As<uint32_t>(),
                    d_in_rows.As<uint32_t>(), d_sorted_rows.As<uint32_t>(), vn, false, gid_end_bit,
                    stream))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
        }
    }

    if (out_groups > 1ULL) {
        const size_t gbytes = static_cast<size_t>(out_groups) * sizeof(uint32_t);
        if (!d_grp_start.Alloc(gbytes, &tracker) || !d_grp_end.Alloc(gbytes, &tracker) ||
            HipFail(hipMemsetAsync(d_grp_start.ptr, 0, gbytes, stream)) ||
            HipFail(hipMemsetAsync(d_grp_end.ptr, 0, gbytes, stream))) {
            return TENZZA_AGG_ERR_DEVICE_ALLOC;
        }
        ExtFindGroupRangesKernel<<<vgrid, kBlockThreads, 0, stream>>>(
            d_sorted_gids.As<uint32_t>(), vcnt, d_grp_start.As<uint32_t>(),
            d_grp_end.As<uint32_t>());
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }

    if (!d_any_nulls.Alloc(static_cast<size_t>(q_count) * sizeof(uint32_t), &tracker) ||
        HipFail(hipMemsetAsync(d_any_nulls.ptr, 0, static_cast<size_t>(q_count) * sizeof(uint32_t),
                               stream))) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    const uint32_t ggrid = std::max<uint32_t>(1u, GridBlocksFor(out_groups));
    const uint32_t *d_gs = (out_groups > 1ULL) ? d_grp_start.As<uint32_t>() : nullptr;
    const uint32_t *d_ge = (out_groups > 1ULL) ? d_grp_end.As<uint32_t>() : nullptr;
    for (uint32_t qi = 0u; qi < q_count; ++qi) {
        const uint32_t orig = q_indices[qi];
        const auto &es = ext_specs[orig];
        TenzzaColumnView &dst = destinations[orig];
        const uint8_t is_cont = (aggs.aggs[orig].agg_op == TENZZA_AGG_OP_QUANTILE_CONT) ? 1u : 0u;
        uint32_t *rows = d_sorted_rows.As<uint32_t>();
        if (select) {
            if (qi + 1u < q_count) {
                if (HipFail(hipMemcpyAsync(d_in_rows.ptr, rows, vn * sizeof(uint32_t),
                                           hipMemcpyDeviceToDevice, stream)))
                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                rows = d_in_rows.As<uint32_t>();
            }
            const auto blocks = static_cast<uint32_t>(std::min<uint64_t>(out_groups, kMaxGridBlocks));
            const selection::Column col{ad.val_col.data, nullptr, ad.val_col.dtype == TENZZA_DTYPE_F32,
                                        desc != 0u};
            selection::SelectKernel<<<blocks, selection::kThreads, 0, stream>>>(
                col, rows, d_k64_a.As<uint32_t>(), d_gs, d_ge, out_groups, vcnt, is_cont != 0u,
                es, TenzzaAggExtSpec{}, nullptr, 0u, nullptr, false, nullptr,
                tenzza::runtime::GetActiveThreadCancelFlag());
            if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        ExtFinalizeQuantileFloatKernel<<<ggrid, kBlockThreads, 0, stream>>>(
            ad.val_col, rows, d_gs, d_ge, vcnt, out_groups, is_cont,
            es, dst.d_data, dst.dtype, dst.d_valid_bits,
            d_any_nulls.As<uint32_t>() + qi);
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }

    uint32_t h_nulls[TENZZA_AGG_MAX_AGGS]{};
    if (HipFail(hipMemcpyAsync(h_meta, d_any_nulls.ptr,
                               static_cast<size_t>(q_count) * sizeof(uint32_t),
                               hipMemcpyDeviceToHost, stream)) ||
        !SyncExtStream(stream)) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    sync_guard.Disarm();
    std::memcpy(h_nulls, h_meta, static_cast<size_t>(q_count) * sizeof(uint32_t));
    for (uint32_t qi = 0u; qi < q_count; ++qi) {
        const uint32_t orig = q_indices[qi];
        destinations[orig].row_count = out_groups;
        destinations[orig].has_nulls = (h_nulls[qi] != 0u) ? 1u : 0u;
        finished[orig] = true;
    }
    return TENZZA_AGG_OK;
}

} // namespace
} // namespace tenzza::agg
