// SPDX-License-Identifier: Apache-2.0
// Native Arrow-Style Nested Column & FIXED_VECTOR GPU Primitives:
//   - tenzza_prim_gather_nested_column     (recursive bit-exact GPU gather)
//   - tenzza_prim_free_nested_column       (recursive device & host descriptor cleanup)
//   - tenzza_prim_nested_encode_sort_key   (DuckDB 1.3.0 total-order canonical binary sort key)
//   - tenzza_prim_hash_nested_column       (canonical 64-bit deterministic recursive hash)
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).

#include "ops/nested_primitives_kernels.hpp"

namespace tenzza::ops::nested {
namespace {

// ---------------------------------------------------------------------------
// Section 4: Host Recursive Drivers
// ---------------------------------------------------------------------------

int32_t GatherRecursive(const TenzzaColumnView &src, const int32_t *d_row_ids, uint64_t out_rows,
                        uint8_t allow_null_sentinel, TenzzaColumnView &dst, hipStream_t stream,
                        int32_t device_id, uint32_t depth) {
    dst = TenzzaColumnView{};
    if (depth > kMaxNestDepth) return TENZZA_PRIM_ERR_INVALID_ARG;
    if (out_rows > 0ULL && d_row_ids == nullptr) return TENZZA_PRIM_ERR_INVALID_ARG;

    // 1. NESTED_LIST / NESTED_MAP
    if (src.storage_kind == TENZZA_STORAGE_NESTED_LIST ||
        src.storage_kind == TENZZA_STORAGE_NESTED_MAP) {
        const bool is_map = (src.storage_kind == TENZZA_STORAGE_NESTED_MAP);
        const uint16_t num_children = src.nested_num_children;
        if (!src.nested_children) return TENZZA_PRIM_ERR_INVALID_ARG;
        if (!is_map && num_children != 1u) return TENZZA_PRIM_ERR_INVALID_ARG;
        if (is_map && num_children != 2u &&
            !(num_children == 1u &&
              src.nested_children[0].storage_kind == TENZZA_STORAGE_NESTED_STRUCT &&
              src.nested_children[0].nested_num_children == 2u)) {
            return TENZZA_PRIM_ERR_INVALID_ARG;
        }
        if (src.row_count > 0ULL && src.d_offs == nullptr) return TENZZA_PRIM_ERR_INVALID_ARG;
        const uint64_t child_rows = src.nested_children[0].row_count;
        if (num_children == 2u && src.nested_children[1].row_count != child_rows) {
            return TENZZA_PRIM_ERR_INVALID_ARG;
        }

        dst.dtype = src.dtype;
        dst.storage_kind = src.storage_kind;
        dst.row_count = out_rows;
        dst.nested_num_children = num_children;
        dst.nested_schema_hash = src.nested_schema_hash;

        ScopedDeviceBuf dst_offs(device_id, stream);
        uint64_t offs_bytes = 0ULL;
        if (MulOverflowU64(out_rows + 1ULL, sizeof(uint32_t), &offs_bytes)) {
            return TENZZA_PRIM_ERR_OVERFLOW;
        }
        if (!dst_offs.Alloc(offs_bytes)) return TENZZA_PRIM_ERR_DEVICE_ALLOC;

        if (out_rows == 0ULL) {
            if (HipFail(hipMemsetAsync(dst_offs.ptr, 0, sizeof(uint32_t), stream)) ||
                HipFail(hipStreamSynchronize(stream))) {
                return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
            }
            dst.d_offs = static_cast<uint32_t *>(dst_offs.Release());
            auto *children = new TenzzaColumnView[num_children]{};
            dst.nested_children = children;
            for (uint16_t c = 0u; c < num_children; ++c) {
                const int32_t crc = GatherRecursive(src.nested_children[c], nullptr, 0ULL, 0u,
                                                    children[c], stream, device_id, depth + 1u);
                if (crc != TENZZA_PRIM_OK) return crc;
            }
            return TENZZA_PRIM_OK;
        }

        ScopedDeviceBuf dst_valid(device_id, stream);
        ScopedDeviceBuf d_lens(device_id, stream);
        ScopedDeviceBuf d_meta_buf(device_id, stream);
        const uint64_t vbytes = NumBitmaskWords(out_rows) * sizeof(uint64_t);
        if (!dst_valid.Alloc(vbytes) || !d_lens.Alloc(offs_bytes) ||
            !d_meta_buf.Alloc(sizeof(GatherMetaDev))) {
            return TENZZA_PRIM_ERR_DEVICE_ALLOC;
        }
        if (HipFail(hipMemsetAsync(d_meta_buf.ptr, 0, sizeof(GatherMetaDev), stream))) {
            return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
        }
        ListGatherMetaKernel<<<GridBlocksFor(out_rows), kBlockThreads, 0, stream>>>(
            src.d_offs, src.d_valid_bits, src.row_count, child_rows, d_row_ids, out_rows,
            allow_null_sentinel, d_lens.As<uint32_t>(), dst_valid.As<uint64_t>(),
            d_meta_buf.As<GatherMetaDev>());
        if (HipFail(hipGetLastError())) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;

        GatherMetaDev h_meta{};
        if (HipFail(hipMemcpyAsync(&h_meta, d_meta_buf.ptr, sizeof(GatherMetaDev),
                                   hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
        }
        if (h_meta.oob != 0u) return TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS;
        const uint64_t total_child_elems = static_cast<uint64_t>(h_meta.total_items);
        if (total_child_elems > kMaxU32) return TENZZA_PRIM_ERR_OVERFLOW;

        const int32_t scan_rc = ExclusiveSumU32(d_lens.As<uint32_t>(), dst_offs.As<uint32_t>(),
                                                static_cast<size_t>(out_rows + 1ULL), stream,
                                                device_id);
        if (scan_rc != TENZZA_PRIM_OK) return scan_rc;
        d_lens.Reset();
        d_meta_buf.Reset();

        ScopedDeviceBuf d_child_ids(device_id, stream);
        if (total_child_elems > 0ULL) {
            uint64_t cid_bytes = 0ULL;
            if (MulOverflowU64(total_child_elems, sizeof(int32_t), &cid_bytes)) {
                return TENZZA_PRIM_ERR_OVERFLOW;
            }
            if (!d_child_ids.Alloc(cid_bytes)) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
            BuildListChildGatherIdsKernel<<<GridBlocksFor(total_child_elems), kBlockThreads, 0,
                                            stream>>>(
                src.d_offs, d_row_ids, dst_offs.As<uint32_t>(), out_rows, total_child_elems,
                d_child_ids.As<int32_t>());
            if (HipFail(hipGetLastError())) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
        }

        dst.d_offs = static_cast<uint32_t *>(dst_offs.Release());
        if (h_meta.any_null != 0u) {
            dst.d_valid_bits = static_cast<uint64_t *>(dst_valid.Release());
            dst.has_nulls = 1u;
        } else {
            dst_valid.Reset();
            dst.has_nulls = 0u;
        }

        auto *children = new TenzzaColumnView[num_children]{};
        dst.nested_children = children;
        for (uint16_t c = 0u; c < num_children; ++c) {
            const int32_t crc = GatherRecursive(
                src.nested_children[c], d_child_ids.As<int32_t>(), total_child_elems, 0u,
                children[c], stream, device_id, depth + 1u);
            if (crc != TENZZA_PRIM_OK) return crc;
        }
        return TENZZA_PRIM_OK;
    }

    // 2. NESTED_STRUCT
    if (src.storage_kind == TENZZA_STORAGE_NESTED_STRUCT) {
        const uint16_t num_children = src.nested_num_children;
        if (num_children == 0u || !src.nested_children) return TENZZA_PRIM_ERR_INVALID_ARG;
        for (uint16_t c = 0u; c < num_children; ++c) {
            if (src.nested_children[c].row_count != src.row_count) {
                return TENZZA_PRIM_ERR_INVALID_ARG;
            }
        }
        dst.dtype = src.dtype;
        dst.storage_kind = TENZZA_STORAGE_NESTED_STRUCT;
        dst.row_count = out_rows;
        dst.nested_num_children = num_children;
        dst.nested_schema_hash = src.nested_schema_hash;

        if (out_rows > 0ULL) {
            ScopedDeviceBuf dst_valid(device_id, stream);
            ScopedDeviceBuf d_meta_buf(device_id, stream);
            const uint64_t vbytes = NumBitmaskWords(out_rows) * sizeof(uint64_t);
            if (!dst_valid.Alloc(vbytes) || !d_meta_buf.Alloc(sizeof(GatherMetaDev))) {
                return TENZZA_PRIM_ERR_DEVICE_ALLOC;
            }
            if (HipFail(hipMemsetAsync(d_meta_buf.ptr, 0, sizeof(GatherMetaDev), stream))) {
                return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
            }
            GatherValidityOnlyKernel<<<GridBlocksFor(out_rows), kBlockThreads, 0, stream>>>(
                src.d_valid_bits, src.row_count, src.d_indexed_row_ids,
                src.indexed_allow_null_sentinel, d_row_ids, out_rows, allow_null_sentinel,
                dst_valid.As<uint64_t>(), d_meta_buf.As<GatherMetaDev>());
            if (HipFail(hipGetLastError())) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;

            GatherMetaDev h_meta{};
            if (HipFail(hipMemcpyAsync(&h_meta, d_meta_buf.ptr, sizeof(GatherMetaDev),
                                       hipMemcpyDeviceToHost, stream)) ||
                HipFail(hipStreamSynchronize(stream))) {
                return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
            }
            if (h_meta.oob != 0u) return TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS;
            if (h_meta.any_null != 0u) {
                dst.d_valid_bits = static_cast<uint64_t *>(dst_valid.Release());
                dst.has_nulls = 1u;
            } else {
                dst_valid.Reset();
                dst.has_nulls = 0u;
            }
        }

        auto *children = new TenzzaColumnView[num_children]{};
        dst.nested_children = children;
        for (uint16_t c = 0u; c < num_children; ++c) {
            const int32_t crc = GatherRecursive(
                src.nested_children[c], d_row_ids, out_rows, allow_null_sentinel, children[c],
                stream, device_id, depth + 1u);
            if (crc != TENZZA_PRIM_OK) return crc;
        }
        return TENZZA_PRIM_OK;
    }

    // 3. FIXED_VECTOR
    if (src.storage_kind == TENZZA_STORAGE_FIXED_VECTOR) {
        const uint32_t dim = src.fixed_vec_dim;
        const uint32_t elem_w = FixedScalarByteWidth(src.fixed_vec_elem_dtype);
        if (dim == 0u || elem_w == 0u) return TENZZA_PRIM_ERR_UNSUPPORTED_DTYPE;
        if (src.row_count > 0ULL && src.d_data == nullptr) return TENZZA_PRIM_ERR_INVALID_ARG;

        dst.dtype = src.dtype;
        dst.storage_kind = TENZZA_STORAGE_FIXED_VECTOR;
        dst.row_count = out_rows;
        dst.fixed_vec_dim = dim;
        dst.fixed_vec_elem_dtype = src.fixed_vec_elem_dtype;
        dst.nested_schema_hash = src.nested_schema_hash;
        if (out_rows == 0ULL) return TENZZA_PRIM_OK;

        uint64_t total_elems = 0ULL;
        uint64_t total_bytes = 0ULL;
        if (MulOverflowU64(out_rows, static_cast<uint64_t>(dim), &total_elems) ||
            MulOverflowU64(total_elems, static_cast<uint64_t>(elem_w), &total_bytes)) {
            return TENZZA_PRIM_ERR_OVERFLOW;
        }
        ScopedDeviceBuf dst_data(device_id, stream);
        ScopedDeviceBuf dst_valid(device_id, stream);
        ScopedDeviceBuf d_meta_buf(device_id, stream);
        const uint64_t vbytes = NumBitmaskWords(out_rows) * sizeof(uint64_t);
        if (!dst_data.Alloc(total_bytes) || !dst_valid.Alloc(vbytes) ||
            !d_meta_buf.Alloc(sizeof(GatherMetaDev))) {
            return TENZZA_PRIM_ERR_DEVICE_ALLOC;
        }
        if (HipFail(hipMemsetAsync(d_meta_buf.ptr, 0, sizeof(GatherMetaDev), stream))) {
            return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
        }
        GatherValidityOnlyKernel<<<GridBlocksFor(out_rows), kBlockThreads, 0, stream>>>(
            src.d_valid_bits, src.row_count, nullptr, 0u, d_row_ids, out_rows, allow_null_sentinel,
            dst_valid.As<uint64_t>(), d_meta_buf.As<GatherMetaDev>());
        if (HipFail(hipGetLastError())) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;

        GatherMetaDev h_meta{};
        if (HipFail(hipMemcpyAsync(&h_meta, d_meta_buf.ptr, sizeof(GatherMetaDev),
                                   hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
        }
        if (h_meta.oob != 0u) return TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS;

        const uint32_t grid_e = GridBlocksFor(total_elems);
        switch (elem_w) {
        case 1u:
            GatherFixedVectorRawKernel<uint8_t><<<grid_e, kBlockThreads, 0, stream>>>(
                static_cast<const uint8_t *>(src.d_data), src.d_valid_bits, src.row_count, dim,
                d_row_ids, total_elems, dst_data.As<uint8_t>());
            break;
        case 2u:
            GatherFixedVectorRawKernel<uint16_t><<<grid_e, kBlockThreads, 0, stream>>>(
                static_cast<const uint16_t *>(src.d_data), src.d_valid_bits, src.row_count, dim,
                d_row_ids, total_elems, dst_data.As<uint16_t>());
            break;
        case 4u:
            GatherFixedVectorRawKernel<uint32_t><<<grid_e, kBlockThreads, 0, stream>>>(
                static_cast<const uint32_t *>(src.d_data), src.d_valid_bits, src.row_count, dim,
                d_row_ids, total_elems, dst_data.As<uint32_t>());
            break;
        case 8u:
            GatherFixedVectorRawKernel<uint64_t><<<grid_e, kBlockThreads, 0, stream>>>(
                static_cast<const uint64_t *>(src.d_data), src.d_valid_bits, src.row_count, dim,
                d_row_ids, total_elems, dst_data.As<uint64_t>());
            break;
        case 16u:
            GatherFixedVectorRawKernel<U128Raw><<<grid_e, kBlockThreads, 0, stream>>>(
                static_cast<const U128Raw *>(src.d_data), src.d_valid_bits, src.row_count, dim,
                d_row_ids, total_elems, dst_data.As<U128Raw>());
            break;
        default:
            return TENZZA_PRIM_ERR_UNSUPPORTED_DTYPE;
        }
        if (HipFail(hipGetLastError())) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;

        if (src.nested_num_children >= 1u && src.nested_children != nullptr &&
            src.nested_children[0].d_valid_bits != nullptr) {
            ScopedDeviceBuf dst_elem_valid(device_id, stream);
            const uint64_t ev_bytes = NumBitmaskWords(total_elems) * sizeof(uint64_t);
            if (!dst_elem_valid.Alloc(ev_bytes)) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
            const uint64_t ev_words = NumBitmaskWords(total_elems);
            GatherFixedVectorElemValidKernel<<<GridBlocksFor(ev_words), kBlockThreads, 0, stream>>>(
                src.nested_children[0].d_valid_bits, src.d_valid_bits, src.row_count, dim,
                d_row_ids, out_rows, dst_elem_valid.As<uint64_t>());
            if (HipFail(hipGetLastError())) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
            auto *ev_child = new TenzzaColumnView[1]{};
            ev_child[0].dtype = src.fixed_vec_elem_dtype;
            ev_child[0].storage_kind = TENZZA_STORAGE_FLAT;
            ev_child[0].row_count = total_elems;
            ev_child[0].has_nulls = 1u;
            ev_child[0].d_valid_bits = static_cast<uint64_t *>(dst_elem_valid.Release());
            dst.nested_num_children = 1u;
            dst.nested_children = ev_child;
        }

        dst.d_data = dst_data.Release();
        dst.byte_count = total_bytes;
        if (h_meta.any_null != 0u) {
            dst.d_valid_bits = static_cast<uint64_t *>(dst_valid.Release());
            dst.has_nulls = 1u;
        } else {
            dst_valid.Reset();
            dst.has_nulls = 0u;
        }
        return TENZZA_PRIM_OK;
    }

    // 4. Leaf VARCHAR (FLAT or VARCHAR_DICT_TRANSIENT)
    if (src.dtype == TENZZA_DTYPE_VARCHAR) {
        LeafVarcharDev vsrc{};
        const int32_t lrc = MakeLeafVarcharDev(src, vsrc);
        if (lrc != TENZZA_PRIM_OK) return lrc;

        dst.dtype = TENZZA_DTYPE_VARCHAR;
        dst.storage_kind = TENZZA_STORAGE_FLAT;
        dst.row_count = out_rows;

        ScopedDeviceBuf dst_offs(device_id, stream);
        uint64_t offs_bytes = 0ULL;
        if (MulOverflowU64(out_rows + 1ULL, sizeof(uint32_t), &offs_bytes)) {
            return TENZZA_PRIM_ERR_OVERFLOW;
        }
        if (!dst_offs.Alloc(offs_bytes)) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
        if (out_rows == 0ULL) {
            if (HipFail(hipMemsetAsync(dst_offs.ptr, 0, sizeof(uint32_t), stream)) ||
                HipFail(hipStreamSynchronize(stream))) {
                return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
            }
            dst.d_offs = static_cast<uint32_t *>(dst_offs.Release());
            return TENZZA_PRIM_OK;
        }

        ScopedDeviceBuf dst_lens(device_id, stream);
        ScopedDeviceBuf dst_valid(device_id, stream);
        ScopedDeviceBuf d_meta_buf(device_id, stream);
        const uint64_t vbytes = NumBitmaskWords(out_rows) * sizeof(uint64_t);
        if (!dst_lens.Alloc(offs_bytes) || !dst_valid.Alloc(vbytes) ||
            !d_meta_buf.Alloc(sizeof(GatherMetaDev))) {
            return TENZZA_PRIM_ERR_DEVICE_ALLOC;
        }
        if (HipFail(hipMemsetAsync(d_meta_buf.ptr, 0, sizeof(GatherMetaDev), stream))) {
            return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
        }
        GatherLeafVarcharMetaKernel<<<GridBlocksFor(out_rows), kBlockThreads, 0, stream>>>(
            vsrc, d_row_ids, out_rows, allow_null_sentinel, dst_lens.As<uint32_t>(),
            dst_valid.As<uint64_t>(), d_meta_buf.As<GatherMetaDev>());
        if (HipFail(hipGetLastError())) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;

        GatherMetaDev h_meta{};
        if (HipFail(hipMemcpyAsync(&h_meta, d_meta_buf.ptr, sizeof(GatherMetaDev),
                                   hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
        }
        if (h_meta.oob != 0u) return TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS;
        const uint64_t total_bytes = static_cast<uint64_t>(h_meta.total_items);
        if (total_bytes > kMaxU32) return TENZZA_PRIM_ERR_OVERFLOW;

        const int32_t scan_rc = ExclusiveSumU32(dst_lens.As<uint32_t>(), dst_offs.As<uint32_t>(),
                                                static_cast<size_t>(out_rows + 1ULL), stream,
                                                device_id);
        if (scan_rc != TENZZA_PRIM_OK) return scan_rc;

        ScopedDeviceBuf dst_bytes(device_id, stream);
        if (total_bytes > 0ULL) {
            if (!dst_bytes.Alloc(total_bytes)) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
            if (h_meta.max_len <= 256u) {
                GatherLeafVarcharCopyRowKernel<<<GridBlocksFor(out_rows), kBlockThreads, 0,
                                                 stream>>>(
                    vsrc, d_row_ids, dst_offs.As<uint32_t>(), dst_lens.As<uint32_t>(), out_rows,
                    dst_bytes.As<uint8_t>());
            } else {
                GatherLeafVarcharCopyByteKernel<<<GridBlocksFor(total_bytes), kBlockThreads, 0,
                                                  stream>>>(
                    vsrc, d_row_ids, dst_offs.As<uint32_t>(), out_rows, total_bytes,
                    dst_bytes.As<uint8_t>());
            }
            if (HipFail(hipGetLastError())) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
        }

        dst.d_data = dst_bytes.Release();
        dst.d_offs = static_cast<uint32_t *>(dst_offs.Release());
        dst.d_lens = static_cast<uint32_t *>(dst_lens.Release());
        dst.byte_count = total_bytes;
        if (h_meta.any_null != 0u) {
            dst.d_valid_bits = static_cast<uint64_t *>(dst_valid.Release());
            dst.has_nulls = 1u;
        } else {
            dst_valid.Reset();
            dst.has_nulls = 0u;
        }
        return TENZZA_PRIM_OK;
    }

    // 5. Leaf Fixed Scalar (FLAT — preserves exact IEEE-754 float/double raw bits)
    if (src.storage_kind != TENZZA_STORAGE_FLAT) return TENZZA_PRIM_ERR_UNSUPPORTED_DTYPE;
    const uint32_t elem_w = FixedScalarByteWidth(src.dtype);
    if (elem_w == 0u) return TENZZA_PRIM_ERR_UNSUPPORTED_DTYPE;
    if (src.row_count > 0ULL && src.d_data == nullptr) return TENZZA_PRIM_ERR_INVALID_ARG;

    dst.dtype = src.dtype;
    dst.storage_kind = TENZZA_STORAGE_FLAT;
    dst.row_count = out_rows;
    if (out_rows == 0ULL) return TENZZA_PRIM_OK;

    uint64_t data_bytes = 0ULL;
    if (MulOverflowU64(out_rows, static_cast<uint64_t>(elem_w), &data_bytes)) {
        return TENZZA_PRIM_ERR_OVERFLOW;
    }
    ScopedDeviceBuf dst_data(device_id, stream);
    ScopedDeviceBuf dst_valid(device_id, stream);
    ScopedDeviceBuf d_meta_buf(device_id, stream);
    const uint64_t vbytes = NumBitmaskWords(out_rows) * sizeof(uint64_t);
    if (!dst_data.Alloc(data_bytes) || !dst_valid.Alloc(vbytes) ||
        !d_meta_buf.Alloc(sizeof(GatherMetaDev))) {
        return TENZZA_PRIM_ERR_DEVICE_ALLOC;
    }
    if (HipFail(hipMemsetAsync(d_meta_buf.ptr, 0, sizeof(GatherMetaDev), stream))) {
        return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }

    const uint32_t grid = GridBlocksFor(out_rows);
    switch (elem_w) {
    case 1u:
        GatherLeafFixedRawKernel<uint8_t><<<grid, kBlockThreads, 0, stream>>>(
            static_cast<const uint8_t *>(src.d_data), src.d_valid_bits, src.row_count,
            src.d_indexed_row_ids, src.indexed_allow_null_sentinel, d_row_ids, out_rows,
            allow_null_sentinel, dst_data.As<uint8_t>(), dst_valid.As<uint64_t>(),
            d_meta_buf.As<GatherMetaDev>());
        break;
    case 2u:
        GatherLeafFixedRawKernel<uint16_t><<<grid, kBlockThreads, 0, stream>>>(
            static_cast<const uint16_t *>(src.d_data), src.d_valid_bits, src.row_count,
            src.d_indexed_row_ids, src.indexed_allow_null_sentinel, d_row_ids, out_rows,
            allow_null_sentinel, dst_data.As<uint16_t>(), dst_valid.As<uint64_t>(),
            d_meta_buf.As<GatherMetaDev>());
        break;
    case 4u:
        GatherLeafFixedRawKernel<uint32_t><<<grid, kBlockThreads, 0, stream>>>(
            static_cast<const uint32_t *>(src.d_data), src.d_valid_bits, src.row_count,
            src.d_indexed_row_ids, src.indexed_allow_null_sentinel, d_row_ids, out_rows,
            allow_null_sentinel, dst_data.As<uint32_t>(), dst_valid.As<uint64_t>(),
            d_meta_buf.As<GatherMetaDev>());
        break;
    case 8u:
        GatherLeafFixedRawKernel<uint64_t><<<grid, kBlockThreads, 0, stream>>>(
            static_cast<const uint64_t *>(src.d_data), src.d_valid_bits, src.row_count,
            src.d_indexed_row_ids, src.indexed_allow_null_sentinel, d_row_ids, out_rows,
            allow_null_sentinel, dst_data.As<uint64_t>(), dst_valid.As<uint64_t>(),
            d_meta_buf.As<GatherMetaDev>());
        break;
    case 16u:
        GatherLeafFixedRawKernel<U128Raw><<<grid, kBlockThreads, 0, stream>>>(
            static_cast<const U128Raw *>(src.d_data), src.d_valid_bits, src.row_count,
            src.d_indexed_row_ids, src.indexed_allow_null_sentinel, d_row_ids, out_rows,
            allow_null_sentinel, dst_data.As<U128Raw>(), dst_valid.As<uint64_t>(),
            d_meta_buf.As<GatherMetaDev>());
        break;
    default:
        return TENZZA_PRIM_ERR_UNSUPPORTED_DTYPE;
    }
    if (HipFail(hipGetLastError())) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;

    GatherMetaDev h_meta{};
    if (HipFail(hipMemcpyAsync(&h_meta, d_meta_buf.ptr, sizeof(GatherMetaDev),
                               hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }
    if (h_meta.oob != 0u) return TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS;

    dst.d_data = dst_data.Release();
    if (h_meta.any_null != 0u) {
        dst.d_valid_bits = static_cast<uint64_t *>(dst_valid.Release());
        dst.has_nulls = 1u;
    } else {
        dst_valid.Reset();
        dst.has_nulls = 0u;
    }
    return TENZZA_PRIM_OK;
}

int32_t ConcatEncodedChildren(const uint64_t *struct_valid, uint64_t row_count,
                              const std::vector<EncodedBuf> &children, uint8_t is_top_level,
                              EncodedBuf &out, hipStream_t stream, int32_t device_id) {
    out.row_count = row_count;
    out.total_bytes = 0ULL;
    out.has_nulls = 0u;

    uint64_t offs_bytes = 0ULL;
    if (MulOverflowU64(row_count + 1ULL, sizeof(uint32_t), &offs_bytes)) {
        return TENZZA_PRIM_ERR_OVERFLOW;
    }
    if (!out.offs.Alloc(offs_bytes)) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
    if (row_count == 0ULL) {
        if (HipFail(hipMemsetAsync(out.offs.ptr, 0, sizeof(uint32_t), stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
        }
        return TENZZA_PRIM_OK;
    }

    if (!out.lens.Alloc(offs_bytes)) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
    if (is_top_level != 0u) {
        const uint64_t vbytes = NumBitmaskWords(row_count) * sizeof(uint64_t);
        if (!out.valid_bits.Alloc(vbytes)) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
    }
    ScopedDeviceBuf d_meta_buf(device_id, stream);
    if (!d_meta_buf.Alloc(sizeof(GatherMetaDev))) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
    if (HipFail(hipMemsetAsync(d_meta_buf.ptr, 0, sizeof(GatherMetaDev), stream))) {
        return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }

    const uint32_t grid = GridBlocksFor(row_count);
    ConcatInitLenKernel<<<grid, kBlockThreads, 0, stream>>>(
        struct_valid, row_count, is_top_level, out.lens.As<uint32_t>(),
        is_top_level != 0u ? out.valid_bits.As<uint64_t>() : nullptr,
        d_meta_buf.As<GatherMetaDev>());
    if (HipFail(hipGetLastError())) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;

    for (const auto &ch : children) {
        ConcatAccumChildLenKernel<<<grid, kBlockThreads, 0, stream>>>(
            struct_valid, ch.offs.As<uint32_t>(), row_count, out.lens.As<uint32_t>(),
            &d_meta_buf.As<GatherMetaDev>()->oob);
        if (HipFail(hipGetLastError())) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }
    SumU32ToU64Kernel<<<grid, kBlockThreads, 0, stream>>>(
        out.lens.As<uint32_t>(), row_count, &d_meta_buf.As<GatherMetaDev>()->total_items);
    if (HipFail(hipGetLastError())) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;

    GatherMetaDev h_meta{};
    if (HipFail(hipMemcpyAsync(&h_meta, d_meta_buf.ptr, sizeof(GatherMetaDev),
                               hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }
    if (h_meta.oob != 0u) return TENZZA_PRIM_ERR_OVERFLOW;
    const uint64_t total_bytes = static_cast<uint64_t>(h_meta.total_items);
    if (total_bytes > kMaxU32) return TENZZA_PRIM_ERR_OVERFLOW;

    const int32_t scan_rc = ExclusiveSumU32(out.lens.As<uint32_t>(), out.offs.As<uint32_t>(),
                                            static_cast<size_t>(row_count + 1ULL), stream,
                                            device_id);
    if (scan_rc != TENZZA_PRIM_OK) return scan_rc;

    out.total_bytes = total_bytes;
    out.has_nulls = (is_top_level != 0u && h_meta.any_null != 0u) ? 1u : 0u;
    if (is_top_level != 0u && out.has_nulls == 0u) out.valid_bits.Reset();
    if (total_bytes == 0ULL) return TENZZA_PRIM_OK;

    if (!out.bytes.Alloc(total_bytes)) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
    ScopedDeviceBuf d_cursor(device_id, stream);
    ScopedDeviceBuf d_copy_lens(device_id, stream);
    ScopedDeviceBuf d_copy_offs(device_id, stream);
    ScopedDeviceBuf d_copy_tot(device_id, stream);
    if (!d_cursor.Alloc(row_count * sizeof(uint32_t)) || !d_copy_lens.Alloc(offs_bytes) ||
        !d_copy_offs.Alloc(offs_bytes) || !d_copy_tot.Alloc(sizeof(unsigned long long))) {
        return TENZZA_PRIM_ERR_DEVICE_ALLOC;
    }

    ConcatInitCursorAndTagKernel<<<grid, kBlockThreads, 0, stream>>>(
        struct_valid, out.offs.As<uint32_t>(), row_count, is_top_level, d_cursor.As<uint32_t>(),
        out.bytes.As<uint8_t>());
    if (HipFail(hipGetLastError())) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;

    for (size_t c = 0u; c < children.size(); ++c) {
        if (HipFail(hipMemsetAsync(d_copy_tot.ptr, 0, sizeof(unsigned long long), stream))) {
            return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
        }
        ConcatMeasureChildCopyKernel<<<grid, kBlockThreads, 0, stream>>>(
            struct_valid, children[c].offs.As<uint32_t>(), row_count, d_copy_lens.As<uint32_t>(),
            d_copy_tot.As<unsigned long long>());
        if (HipFail(hipGetLastError())) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;

        unsigned long long h_ctot = 0ULL;
        if (HipFail(hipMemcpyAsync(&h_ctot, d_copy_tot.ptr, sizeof(unsigned long long),
                                   hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
        }
        if (h_ctot > 0ULL) {
            const int32_t crc = ExclusiveSumU32(d_copy_lens.As<uint32_t>(),
                                                d_copy_offs.As<uint32_t>(),
                                                static_cast<size_t>(row_count + 1ULL), stream,
                                                device_id);
            if (crc != TENZZA_PRIM_OK) return crc;
            ConcatCopyChildByteKernel<<<GridBlocksFor(static_cast<uint64_t>(h_ctot)), kBlockThreads,
                                        0, stream>>>(
                children[c].bytes.As<uint8_t>(), children[c].offs.As<uint32_t>(),
                d_copy_offs.As<uint32_t>(), d_cursor.As<uint32_t>(), row_count,
                static_cast<uint64_t>(h_ctot), out.bytes.As<uint8_t>());
            if (HipFail(hipGetLastError())) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
        }
        if (c + 1u < children.size()) {
            ConcatAdvanceCursorKernel<<<grid, kBlockThreads, 0, stream>>>(
                d_copy_lens.As<uint32_t>(), row_count, d_cursor.As<uint32_t>());
            if (HipFail(hipGetLastError())) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
        }
    }
    if (HipFail(hipStreamSynchronize(stream))) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    return TENZZA_PRIM_OK;
}

int32_t EncodeSortKeyRecursive(const TenzzaColumnView &src, uint8_t is_top_level, EncodedBuf &out,
                               hipStream_t stream, int32_t device_id, uint32_t depth) {
    if (depth > kMaxNestDepth) return TENZZA_PRIM_ERR_INVALID_ARG;
    const uint64_t n = src.row_count;
    out.row_count = n;
    out.total_bytes = 0ULL;
    out.has_nulls = 0u;

    // 1. NESTED_LIST / NESTED_MAP
    if (src.storage_kind == TENZZA_STORAGE_NESTED_LIST ||
        src.storage_kind == TENZZA_STORAGE_NESTED_MAP) {
        const bool is_map = (src.storage_kind == TENZZA_STORAGE_NESTED_MAP);
        const uint16_t num_children = src.nested_num_children;
        if (!src.nested_children) return TENZZA_PRIM_ERR_INVALID_ARG;
        if (!is_map && num_children != 1u) return TENZZA_PRIM_ERR_INVALID_ARG;
        if (is_map && num_children != 2u &&
            !(num_children == 1u &&
              src.nested_children[0].storage_kind == TENZZA_STORAGE_NESTED_STRUCT &&
              src.nested_children[0].nested_num_children == 2u)) {
            return TENZZA_PRIM_ERR_INVALID_ARG;
        }
        if (n > 0ULL && src.d_offs == nullptr) return TENZZA_PRIM_ERR_INVALID_ARG;
        const uint64_t child_rows = src.nested_children[0].row_count;
        if (num_children == 2u && src.nested_children[1].row_count != child_rows) {
            return TENZZA_PRIM_ERR_INVALID_ARG;
        }

        EncodedBuf child_enc(device_id, stream);
        if (num_children == 1u) {
            const int32_t crc = EncodeSortKeyRecursive(
                src.nested_children[0], /*is_top_level=*/0u, child_enc, stream, device_id,
                depth + 1u);
            if (crc != TENZZA_PRIM_OK) return crc;
        } else {
            // MAP(keys, values): encode each entry e as Encode(keys, 0)[e] || Encode(values, 0)[e].
            std::vector<EncodedBuf> kv_enc;
            kv_enc.reserve(2u);
            kv_enc.emplace_back(device_id, stream);
            kv_enc.emplace_back(device_id, stream);
            for (uint16_t c = 0u; c < 2u; ++c) {
                const int32_t crc = EncodeSortKeyRecursive(
                    src.nested_children[c], /*is_top_level=*/0u, kv_enc[c], stream, device_id,
                    depth + 1u);
                if (crc != TENZZA_PRIM_OK) return crc;
            }
            const int32_t mrc = ConcatEncodedChildren(
                /*struct_valid=*/nullptr, child_rows, kv_enc, /*is_top_level=*/1u, child_enc,
                stream, device_id);
            if (mrc != TENZZA_PRIM_OK) return mrc;
        }

        uint64_t offs_bytes = 0ULL;
        if (MulOverflowU64(n + 1ULL, sizeof(uint32_t), &offs_bytes)) {
            return TENZZA_PRIM_ERR_OVERFLOW;
        }
        if (!out.offs.Alloc(offs_bytes)) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
        if (n == 0ULL) {
            if (HipFail(hipMemsetAsync(out.offs.ptr, 0, sizeof(uint32_t), stream)) ||
                HipFail(hipStreamSynchronize(stream))) {
                return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
            }
            return TENZZA_PRIM_OK;
        }

        if (!out.lens.Alloc(offs_bytes)) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
        if (is_top_level != 0u) {
            const uint64_t vbytes = NumBitmaskWords(n) * sizeof(uint64_t);
            if (!out.valid_bits.Alloc(vbytes)) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
        }
        ScopedDeviceBuf d_meta_buf(device_id, stream);
        if (!d_meta_buf.Alloc(sizeof(GatherMetaDev))) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
        if (HipFail(hipMemsetAsync(d_meta_buf.ptr, 0, sizeof(GatherMetaDev), stream))) {
            return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
        }

        EncodeListLenKernel<<<GridBlocksFor(n), kBlockThreads, 0, stream>>>(
            src.d_offs, src.d_valid_bits, n, child_rows, child_enc.offs.As<uint32_t>(),
            is_top_level, out.lens.As<uint32_t>(),
            is_top_level != 0u ? out.valid_bits.As<uint64_t>() : nullptr,
            d_meta_buf.As<GatherMetaDev>());
        if (HipFail(hipGetLastError())) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;

        GatherMetaDev h_meta{};
        if (HipFail(hipMemcpyAsync(&h_meta, d_meta_buf.ptr, sizeof(GatherMetaDev),
                                   hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
        }
        if (h_meta.oob != 0u) return TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS;
        const uint64_t total_bytes = static_cast<uint64_t>(h_meta.total_items);
        if (total_bytes > kMaxU32) return TENZZA_PRIM_ERR_OVERFLOW;

        const int32_t scan_rc = ExclusiveSumU32(out.lens.As<uint32_t>(), out.offs.As<uint32_t>(),
                                                static_cast<size_t>(n + 1ULL), stream, device_id);
        if (scan_rc != TENZZA_PRIM_OK) return scan_rc;

        out.total_bytes = total_bytes;
        out.has_nulls = (is_top_level != 0u && h_meta.any_null != 0u) ? 1u : 0u;
        if (is_top_level != 0u && out.has_nulls == 0u) out.valid_bits.Reset();
        if (total_bytes > 0ULL) {
            if (!out.bytes.Alloc(total_bytes)) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
            EncodeListWriteTagsAndCopyKernel<<<GridBlocksFor(total_bytes), kBlockThreads, 0,
                                               stream>>>(
                src.d_offs, src.d_valid_bits, n, child_enc.bytes.As<uint8_t>(),
                child_enc.offs.As<uint32_t>(), is_top_level, out.offs.As<uint32_t>(), total_bytes,
                out.bytes.As<uint8_t>());
            if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) {
                return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
            }
        }
        return TENZZA_PRIM_OK;
    }

    // 2. NESTED_STRUCT
    if (src.storage_kind == TENZZA_STORAGE_NESTED_STRUCT) {
        const uint16_t num_children = src.nested_num_children;
        if (num_children == 0u || !src.nested_children) return TENZZA_PRIM_ERR_INVALID_ARG;
        for (uint16_t c = 0u; c < num_children; ++c) {
            if (src.nested_children[c].row_count != n) return TENZZA_PRIM_ERR_INVALID_ARG;
        }
        std::vector<EncodedBuf> child_encs;
        child_encs.reserve(num_children);
        for (uint16_t c = 0u; c < num_children; ++c) {
            child_encs.emplace_back(device_id, stream);
            const int32_t crc = EncodeSortKeyRecursive(
                src.nested_children[c], /*is_top_level=*/0u, child_encs.back(), stream, device_id,
                depth + 1u);
            if (crc != TENZZA_PRIM_OK) return crc;
        }
        return ConcatEncodedChildren(src.d_valid_bits, n, child_encs, is_top_level, out, stream,
                                     device_id);
    }

    // 3. FIXED_VECTOR
    if (src.storage_kind == TENZZA_STORAGE_FIXED_VECTOR) {
        const uint32_t dim = src.fixed_vec_dim;
        const uint32_t elem_w = FixedScalarByteWidth(src.fixed_vec_elem_dtype);
        if (dim == 0u || elem_w == 0u) return TENZZA_PRIM_ERR_UNSUPPORTED_DTYPE;
        if (n > 0ULL && src.d_data == nullptr) return TENZZA_PRIM_ERR_INVALID_ARG;
        uint64_t row_payload = 0ULL;
        if (MulOverflowU64(static_cast<uint64_t>(dim), static_cast<uint64_t>(elem_w) + 1ULL,
                           &row_payload) ||
            row_payload + 1ULL > kMaxU32) {
            return TENZZA_PRIM_ERR_OVERFLOW;
        }

        uint64_t offs_bytes = 0ULL;
        if (MulOverflowU64(n + 1ULL, sizeof(uint32_t), &offs_bytes)) {
            return TENZZA_PRIM_ERR_OVERFLOW;
        }
        if (!out.offs.Alloc(offs_bytes)) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
        if (n == 0ULL) {
            if (HipFail(hipMemsetAsync(out.offs.ptr, 0, sizeof(uint32_t), stream)) ||
                HipFail(hipStreamSynchronize(stream))) {
                return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
            }
            return TENZZA_PRIM_OK;
        }

        if (!out.lens.Alloc(offs_bytes)) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
        if (is_top_level != 0u) {
            const uint64_t vbytes = NumBitmaskWords(n) * sizeof(uint64_t);
            if (!out.valid_bits.Alloc(vbytes)) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
        }
        ScopedDeviceBuf d_meta_buf(device_id, stream);
        if (!d_meta_buf.Alloc(sizeof(GatherMetaDev))) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
        if (HipFail(hipMemsetAsync(d_meta_buf.ptr, 0, sizeof(GatherMetaDev), stream))) {
            return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
        }

        EncodeFixedScalarLenKernel<<<GridBlocksFor(n), kBlockThreads, 0, stream>>>(
            src.d_valid_bits, nullptr, 0u, n, static_cast<uint32_t>(row_payload), is_top_level,
            out.lens.As<uint32_t>(),
            is_top_level != 0u ? out.valid_bits.As<uint64_t>() : nullptr,
            d_meta_buf.As<GatherMetaDev>());
        if (HipFail(hipGetLastError())) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;

        GatherMetaDev h_meta{};
        if (HipFail(hipMemcpyAsync(&h_meta, d_meta_buf.ptr, sizeof(GatherMetaDev),
                                   hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
        }
        const uint64_t total_bytes = static_cast<uint64_t>(h_meta.total_items);
        if (total_bytes > kMaxU32) return TENZZA_PRIM_ERR_OVERFLOW;

        const int32_t scan_rc = ExclusiveSumU32(out.lens.As<uint32_t>(), out.offs.As<uint32_t>(),
                                                static_cast<size_t>(n + 1ULL), stream, device_id);
        if (scan_rc != TENZZA_PRIM_OK) return scan_rc;

        out.total_bytes = total_bytes;
        out.has_nulls = (is_top_level != 0u && h_meta.any_null != 0u) ? 1u : 0u;
        if (is_top_level != 0u && out.has_nulls == 0u) out.valid_bits.Reset();
        if (total_bytes > 0ULL) {
            if (!out.bytes.Alloc(total_bytes)) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
            uint64_t total_elems = 0ULL;
            if (MulOverflowU64(n, static_cast<uint64_t>(dim), &total_elems)) {
                return TENZZA_PRIM_ERR_OVERFLOW;
            }
            const uint64_t *elem_valid =
                (src.nested_num_children >= 1u && src.nested_children != nullptr)
                    ? src.nested_children[0].d_valid_bits
                    : nullptr;
            EncodeFixedVectorWriteKernel<<<GridBlocksFor(total_elems), kBlockThreads, 0, stream>>>(
                src.d_data, src.d_valid_bits, elem_valid, src.fixed_vec_elem_dtype, elem_w, dim, n,
                is_top_level, out.offs.As<uint32_t>(), out.bytes.As<uint8_t>());
            if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) {
                return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
            }
        }
        return TENZZA_PRIM_OK;
    }

    // 4. Leaf VARCHAR (FLAT or VARCHAR_DICT_TRANSIENT)
    if (src.dtype == TENZZA_DTYPE_VARCHAR) {
        LeafVarcharDev vsrc{};
        const int32_t lrc = MakeLeafVarcharDev(src, vsrc);
        if (lrc != TENZZA_PRIM_OK) return lrc;

        uint64_t offs_bytes = 0ULL;
        if (MulOverflowU64(n + 1ULL, sizeof(uint32_t), &offs_bytes)) {
            return TENZZA_PRIM_ERR_OVERFLOW;
        }
        if (!out.offs.Alloc(offs_bytes)) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
        if (n == 0ULL) {
            if (HipFail(hipMemsetAsync(out.offs.ptr, 0, sizeof(uint32_t), stream)) ||
                HipFail(hipStreamSynchronize(stream))) {
                return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
            }
            return TENZZA_PRIM_OK;
        }

        if (!out.lens.Alloc(offs_bytes)) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
        if (is_top_level != 0u) {
            const uint64_t vbytes = NumBitmaskWords(n) * sizeof(uint64_t);
            if (!out.valid_bits.Alloc(vbytes)) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
        }
        ScopedDeviceBuf d_meta_buf(device_id, stream);
        if (!d_meta_buf.Alloc(sizeof(GatherMetaDev))) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
        if (HipFail(hipMemsetAsync(d_meta_buf.ptr, 0, sizeof(GatherMetaDev), stream))) {
            return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
        }

        EncodeVarcharLenKernel<<<GridBlocksFor(n), kBlockThreads, 0, stream>>>(
            vsrc, n, is_top_level, out.lens.As<uint32_t>(),
            is_top_level != 0u ? out.valid_bits.As<uint64_t>() : nullptr,
            d_meta_buf.As<GatherMetaDev>());
        if (HipFail(hipGetLastError())) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;

        GatherMetaDev h_meta{};
        if (HipFail(hipMemcpyAsync(&h_meta, d_meta_buf.ptr, sizeof(GatherMetaDev),
                                   hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
        }
        if (h_meta.oob != 0u) return TENZZA_PRIM_ERR_OVERFLOW;
        const uint64_t total_bytes = static_cast<uint64_t>(h_meta.total_items);
        if (total_bytes > kMaxU32) return TENZZA_PRIM_ERR_OVERFLOW;

        const int32_t scan_rc = ExclusiveSumU32(out.lens.As<uint32_t>(), out.offs.As<uint32_t>(),
                                                static_cast<size_t>(n + 1ULL), stream, device_id);
        if (scan_rc != TENZZA_PRIM_OK) return scan_rc;

        out.total_bytes = total_bytes;
        out.has_nulls = (is_top_level != 0u && h_meta.any_null != 0u) ? 1u : 0u;
        if (is_top_level != 0u && out.has_nulls == 0u) out.valid_bits.Reset();
        if (total_bytes > 0ULL) {
            if (!out.bytes.Alloc(total_bytes)) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
            EncodeVarcharWriteKernel<<<GridBlocksFor(n), kBlockThreads, 0, stream>>>(
                vsrc, n, is_top_level, out.offs.As<uint32_t>(), out.bytes.As<uint8_t>());
            if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) {
                return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
            }
        }
        return TENZZA_PRIM_OK;
    }

    // 5. Leaf Fixed Scalar (FLAT)
    if (src.storage_kind != TENZZA_STORAGE_FLAT) return TENZZA_PRIM_ERR_UNSUPPORTED_DTYPE;
    const uint32_t elem_w = FixedScalarByteWidth(src.dtype);
    if (elem_w == 0u) return TENZZA_PRIM_ERR_UNSUPPORTED_DTYPE;
    if (n > 0ULL && src.d_data == nullptr) return TENZZA_PRIM_ERR_INVALID_ARG;

    uint64_t offs_bytes = 0ULL;
    if (MulOverflowU64(n + 1ULL, sizeof(uint32_t), &offs_bytes)) {
        return TENZZA_PRIM_ERR_OVERFLOW;
    }
    if (!out.offs.Alloc(offs_bytes)) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
    if (n == 0ULL) {
        if (HipFail(hipMemsetAsync(out.offs.ptr, 0, sizeof(uint32_t), stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
        }
        return TENZZA_PRIM_OK;
    }

    if (!out.lens.Alloc(offs_bytes)) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
    if (is_top_level != 0u) {
        const uint64_t vbytes = NumBitmaskWords(n) * sizeof(uint64_t);
        if (!out.valid_bits.Alloc(vbytes)) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
    }
    ScopedDeviceBuf d_meta_buf(device_id, stream);
    if (!d_meta_buf.Alloc(sizeof(GatherMetaDev))) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
    if (HipFail(hipMemsetAsync(d_meta_buf.ptr, 0, sizeof(GatherMetaDev), stream))) {
        return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }

    EncodeFixedScalarLenKernel<<<GridBlocksFor(n), kBlockThreads, 0, stream>>>(
        src.d_valid_bits, src.d_indexed_row_ids, src.indexed_allow_null_sentinel, n, elem_w,
        is_top_level, out.lens.As<uint32_t>(),
        is_top_level != 0u ? out.valid_bits.As<uint64_t>() : nullptr,
        d_meta_buf.As<GatherMetaDev>());
    if (HipFail(hipGetLastError())) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;

    GatherMetaDev h_meta{};
    if (HipFail(hipMemcpyAsync(&h_meta, d_meta_buf.ptr, sizeof(GatherMetaDev),
                               hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }
    if (h_meta.oob != 0u) return TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS;
    const uint64_t total_bytes = static_cast<uint64_t>(h_meta.total_items);
    if (total_bytes > kMaxU32) return TENZZA_PRIM_ERR_OVERFLOW;

    const int32_t scan_rc = ExclusiveSumU32(out.lens.As<uint32_t>(), out.offs.As<uint32_t>(),
                                            static_cast<size_t>(n + 1ULL), stream, device_id);
    if (scan_rc != TENZZA_PRIM_OK) return scan_rc;

    out.total_bytes = total_bytes;
    out.has_nulls = (is_top_level != 0u && h_meta.any_null != 0u) ? 1u : 0u;
    if (is_top_level != 0u && out.has_nulls == 0u) out.valid_bits.Reset();
    if (total_bytes > 0ULL) {
        if (!out.bytes.Alloc(total_bytes)) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
        EncodeFixedScalarWriteKernel<<<GridBlocksFor(n), kBlockThreads, 0, stream>>>(
            src.d_data, src.d_valid_bits, src.d_indexed_row_ids, src.dtype, n, is_top_level,
            out.offs.As<uint32_t>(), out.bytes.As<uint8_t>());
        if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
        }
    }
    return TENZZA_PRIM_OK;
}

int32_t HashRecursive(const TenzzaColumnView &src, uint64_t *d_hashes_out, hipStream_t stream,
                      int32_t device_id, uint32_t depth) {
    if (depth > kMaxNestDepth) return TENZZA_PRIM_ERR_INVALID_ARG;
    const uint64_t n = src.row_count;
    if (n == 0ULL) return TENZZA_PRIM_OK;
    if (d_hashes_out == nullptr) return TENZZA_PRIM_ERR_INVALID_ARG;

    // 1. NESTED_LIST / NESTED_MAP
    if (src.storage_kind == TENZZA_STORAGE_NESTED_LIST ||
        src.storage_kind == TENZZA_STORAGE_NESTED_MAP) {
        const bool is_map = (src.storage_kind == TENZZA_STORAGE_NESTED_MAP);
        const uint16_t num_children = src.nested_num_children;
        if (!src.nested_children || src.d_offs == nullptr) return TENZZA_PRIM_ERR_INVALID_ARG;
        if (!is_map && num_children != 1u) return TENZZA_PRIM_ERR_INVALID_ARG;
        if (is_map && num_children != 2u &&
            !(num_children == 1u &&
              src.nested_children[0].storage_kind == TENZZA_STORAGE_NESTED_STRUCT &&
              src.nested_children[0].nested_num_children == 2u)) {
            return TENZZA_PRIM_ERR_INVALID_ARG;
        }
        const uint64_t child_rows = src.nested_children[0].row_count;
        if (num_children == 2u && src.nested_children[1].row_count != child_rows) {
            return TENZZA_PRIM_ERR_INVALID_ARG;
        }

        ScopedDeviceBuf d_oob(device_id, stream);
        if (!d_oob.Alloc(sizeof(uint32_t))) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
        if (HipFail(hipMemsetAsync(d_oob.ptr, 0, sizeof(uint32_t), stream))) {
            return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
        }

        if (num_children == 1u) {
            ScopedDeviceBuf d_ch(device_id, stream);
            if (child_rows > 0ULL) {
                uint64_t ch_bytes = 0ULL;
                if (MulOverflowU64(child_rows, sizeof(uint64_t), &ch_bytes)) {
                    return TENZZA_PRIM_ERR_OVERFLOW;
                }
                if (!d_ch.Alloc(ch_bytes)) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
                const int32_t crc = HashRecursive(src.nested_children[0], d_ch.As<uint64_t>(),
                                                  stream, device_id, depth + 1u);
                if (crc != TENZZA_PRIM_OK) return crc;
            }
            const uint64_t seed = is_map ? 0x3A900000ULL : 0x11570000ULL;
            HashListKernel<<<GridBlocksFor(n), kBlockThreads, 0, stream>>>(
                src.d_offs, src.d_valid_bits, n, child_rows, d_ch.As<uint64_t>(), seed,
                d_hashes_out, d_oob.As<uint32_t>());
            if (HipFail(hipGetLastError())) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
        } else {
            ScopedDeviceBuf d_kh(device_id, stream);
            ScopedDeviceBuf d_vh(device_id, stream);
            if (child_rows > 0ULL) {
                uint64_t ch_bytes = 0ULL;
                if (MulOverflowU64(child_rows, sizeof(uint64_t), &ch_bytes)) {
                    return TENZZA_PRIM_ERR_OVERFLOW;
                }
                if (!d_kh.Alloc(ch_bytes) || !d_vh.Alloc(ch_bytes)) {
                    return TENZZA_PRIM_ERR_DEVICE_ALLOC;
                }
                const int32_t krc = HashRecursive(src.nested_children[0], d_kh.As<uint64_t>(),
                                                  stream, device_id, depth + 1u);
                if (krc != TENZZA_PRIM_OK) return krc;
                const int32_t vrc = HashRecursive(src.nested_children[1], d_vh.As<uint64_t>(),
                                                  stream, device_id, depth + 1u);
                if (vrc != TENZZA_PRIM_OK) return vrc;
            }
            HashMapPairKernel<<<GridBlocksFor(n), kBlockThreads, 0, stream>>>(
                src.d_offs, src.d_valid_bits, n, child_rows, d_kh.As<uint64_t>(),
                d_vh.As<uint64_t>(), d_hashes_out, d_oob.As<uint32_t>());
            if (HipFail(hipGetLastError())) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
        }

        uint32_t h_oob = 0u;
        if (HipFail(hipMemcpyAsync(&h_oob, d_oob.ptr, sizeof(uint32_t), hipMemcpyDeviceToHost,
                                   stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
        }
        return (h_oob != 0u) ? TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS : TENZZA_PRIM_OK;
    }

    // 2. NESTED_STRUCT
    if (src.storage_kind == TENZZA_STORAGE_NESTED_STRUCT) {
        const uint16_t num_children = src.nested_num_children;
        if (num_children == 0u || !src.nested_children) return TENZZA_PRIM_ERR_INVALID_ARG;
        for (uint16_t c = 0u; c < num_children; ++c) {
            if (src.nested_children[c].row_count != n) return TENZZA_PRIM_ERR_INVALID_ARG;
        }
        const uint32_t grid = GridBlocksFor(n);
        HashStructInitKernel<<<grid, kBlockThreads, 0, stream>>>(
            src.d_valid_bits, n, static_cast<uint32_t>(num_children), d_hashes_out);
        if (HipFail(hipGetLastError())) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;

        ScopedDeviceBuf d_ch(device_id, stream);
        uint64_t ch_bytes = 0ULL;
        if (MulOverflowU64(n, sizeof(uint64_t), &ch_bytes)) return TENZZA_PRIM_ERR_OVERFLOW;
        if (!d_ch.Alloc(ch_bytes)) return TENZZA_PRIM_ERR_DEVICE_ALLOC;

        for (uint16_t c = 0u; c < num_children; ++c) {
            const int32_t crc = HashRecursive(src.nested_children[c], d_ch.As<uint64_t>(), stream,
                                              device_id, depth + 1u);
            if (crc != TENZZA_PRIM_OK) return crc;
            HashStructCombineKernel<<<grid, kBlockThreads, 0, stream>>>(
                src.d_valid_bits, d_ch.As<uint64_t>(), n, d_hashes_out);
            if (HipFail(hipGetLastError())) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
        }
        if (HipFail(hipStreamSynchronize(stream))) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
        return TENZZA_PRIM_OK;
    }

    // 3. FIXED_VECTOR
    if (src.storage_kind == TENZZA_STORAGE_FIXED_VECTOR) {
        const uint32_t dim = src.fixed_vec_dim;
        if (dim == 0u || FixedScalarByteWidth(src.fixed_vec_elem_dtype) == 0u) {
            return TENZZA_PRIM_ERR_UNSUPPORTED_DTYPE;
        }
        if (src.d_data == nullptr) return TENZZA_PRIM_ERR_INVALID_ARG;
        const uint64_t *elem_valid =
            (src.nested_num_children >= 1u && src.nested_children != nullptr)
                ? src.nested_children[0].d_valid_bits
                : nullptr;
        HashFixedVectorKernel<<<GridBlocksFor(n), kBlockThreads, 0, stream>>>(
            src.d_data, src.d_valid_bits, elem_valid, src.fixed_vec_elem_dtype, dim, n,
            d_hashes_out);
        return HipFail(hipGetLastError()) ? TENZZA_PRIM_ERR_KERNEL_LAUNCH : TENZZA_PRIM_OK;
    }

    // 4. Leaf VARCHAR
    if (src.dtype == TENZZA_DTYPE_VARCHAR) {
        LeafVarcharDev vsrc{};
        const int32_t lrc = MakeLeafVarcharDev(src, vsrc);
        if (lrc != TENZZA_PRIM_OK) return lrc;
        HashLeafVarcharKernel<<<GridBlocksFor(n), kBlockThreads, 0, stream>>>(vsrc, n,
                                                                              d_hashes_out);
        return HipFail(hipGetLastError()) ? TENZZA_PRIM_ERR_KERNEL_LAUNCH : TENZZA_PRIM_OK;
    }

    // 5. Leaf Fixed Scalar
    if (src.storage_kind != TENZZA_STORAGE_FLAT) return TENZZA_PRIM_ERR_UNSUPPORTED_DTYPE;
    if (FixedScalarByteWidth(src.dtype) == 0u) return TENZZA_PRIM_ERR_UNSUPPORTED_DTYPE;
    if (src.d_data == nullptr) return TENZZA_PRIM_ERR_INVALID_ARG;
    HashLeafFixedKernel<<<GridBlocksFor(n), kBlockThreads, 0, stream>>>(
        src.d_data, src.d_valid_bits, src.d_indexed_row_ids, src.dtype, n, d_hashes_out);
    return HipFail(hipGetLastError()) ? TENZZA_PRIM_ERR_KERNEL_LAUNCH : TENZZA_PRIM_OK;
}

} // namespace
} // namespace tenzza::ops::nested

// ---------------------------------------------------------------------------
// Exported Pure-C11 ABI Entry Points
// ---------------------------------------------------------------------------

extern "C" void tenzza_prim_free_nested_column(TenzzaColumnView *nested_view, int32_t device_id) {
    if (nested_view == nullptr) return;
    int count = 0;
    if (hipGetDeviceCount(&count) == hipSuccess && device_id >= 0 && device_id < count) {
        (void)hipSetDevice(device_id);
    }
    if (nested_view->nested_children != nullptr) {
        auto *children = const_cast<TenzzaColumnView *>(nested_view->nested_children);
        for (uint16_t c = 0u; c < nested_view->nested_num_children; ++c) {
            tenzza_prim_free_nested_column(&children[c], device_id);
        }
        delete[] children;
    }
    if (nested_view->d_data != nullptr) (void)tenzza_device_free(nested_view->d_data, device_id);
    if (nested_view->d_offs != nullptr) (void)tenzza_device_free(nested_view->d_offs, device_id);
    if (nested_view->d_lens != nullptr) (void)tenzza_device_free(nested_view->d_lens, device_id);
    if (nested_view->d_valid_bits != nullptr) {
        (void)tenzza_device_free(nested_view->d_valid_bits, device_id);
    }
    if (nested_view->d_dict_codes != nullptr) {
        (void)tenzza_device_free(const_cast<uint32_t *>(nested_view->d_dict_codes), device_id);
    }
    if (nested_view->d_dict_valid_bits != nullptr) {
        (void)tenzza_device_free(const_cast<uint64_t *>(nested_view->d_dict_valid_bits), device_id);
    }
    *nested_view = TenzzaColumnView{};
}

extern "C" int32_t tenzza_prim_gather_nested_column(const TenzzaColumnView *src_nested,
                                                    const int32_t *d_row_ids,
                                                    uint64_t out_rows,
                                                    uint8_t allow_null_sentinel,
                                                    TenzzaColumnView *dst_nested_out,
                                                    int32_t device_id) {
    using namespace tenzza::ops::nested;
    if (src_nested == nullptr || dst_nested_out == nullptr) return TENZZA_PRIM_ERR_INVALID_ARG;
    *dst_nested_out = TenzzaColumnView{};

    const int32_t dev_rc = ValidateDevice(device_id);
    if (dev_rc != TENZZA_PRIM_OK) return dev_rc;

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(
        tenzza::runtime::arena_pool::ExecLane::FAST, 0u, device_id);
    if (!sc) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream)) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;

    const int32_t rc = GatherRecursive(*src_nested, d_row_ids, out_rows, allow_null_sentinel,
                                       *dst_nested_out, stream, device_id, 0u);
    if (rc != TENZZA_PRIM_OK) {
        (void)hipStreamSynchronize(stream);
        tenzza_prim_free_nested_column(dst_nested_out, device_id);
        return rc;
    }
    if (HipFail(hipStreamSynchronize(stream))) {
        tenzza_prim_free_nested_column(dst_nested_out, device_id);
        return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }
    return TENZZA_PRIM_OK;
}

extern "C" int32_t tenzza_prim_nested_encode_sort_key(const TenzzaColumnView *src_nested,
                                                      TenzzaColumnView *dst_key_varchar_out,
                                                      int32_t device_id) {
    using namespace tenzza::ops::nested;
    if (src_nested == nullptr || dst_key_varchar_out == nullptr) {
        return TENZZA_PRIM_ERR_INVALID_ARG;
    }
    *dst_key_varchar_out = TenzzaColumnView{};

    const int32_t dev_rc = ValidateDevice(device_id);
    if (dev_rc != TENZZA_PRIM_OK) return dev_rc;

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(
        tenzza::runtime::arena_pool::ExecLane::FAST, 0u, device_id);
    if (!sc) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream)) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;

    EncodedBuf enc(device_id, stream);
    const int32_t rc = EncodeSortKeyRecursive(*src_nested, /*is_top_level=*/1u, enc, stream,
                                              device_id, 0u);
    if (rc != TENZZA_PRIM_OK) return rc;
    if (HipFail(hipStreamSynchronize(stream))) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;

    dst_key_varchar_out->dtype = TENZZA_DTYPE_VARCHAR;
    dst_key_varchar_out->storage_kind = TENZZA_STORAGE_FLAT;
    dst_key_varchar_out->row_count = enc.row_count;
    dst_key_varchar_out->byte_count = enc.total_bytes;
    dst_key_varchar_out->has_nulls = enc.has_nulls;
    dst_key_varchar_out->d_data = enc.bytes.Release();
    dst_key_varchar_out->d_offs = static_cast<uint32_t *>(enc.offs.Release());
    dst_key_varchar_out->d_lens = static_cast<uint32_t *>(enc.lens.Release());
    dst_key_varchar_out->d_valid_bits = static_cast<uint64_t *>(enc.valid_bits.Release());
    return TENZZA_PRIM_OK;
}

extern "C" int32_t tenzza_prim_hash_nested_column(const TenzzaColumnView *src_nested,
                                                  uint64_t *d_hashes_out, int32_t device_id) {
    using namespace tenzza::ops::nested;
    if (src_nested == nullptr) return TENZZA_PRIM_ERR_INVALID_ARG;
    if (src_nested->row_count > 0ULL && d_hashes_out == nullptr) {
        return TENZZA_PRIM_ERR_INVALID_ARG;
    }

    const int32_t dev_rc = ValidateDevice(device_id);
    if (dev_rc != TENZZA_PRIM_OK) return dev_rc;
    if (src_nested->row_count == 0ULL) return TENZZA_PRIM_OK;

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(
        tenzza::runtime::arena_pool::ExecLane::FAST, 0u, device_id);
    if (!sc) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream)) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;

    const int32_t rc = HashRecursive(*src_nested, d_hashes_out, stream, device_id, 0u);
    if (rc != TENZZA_PRIM_OK) return rc;
    return HipFail(hipStreamSynchronize(stream)) ? TENZZA_PRIM_ERR_KERNEL_LAUNCH : TENZZA_PRIM_OK;
}
