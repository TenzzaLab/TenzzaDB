// SPDX-License-Identifier: Apache-2.0
// Fast Pinned D2H DataChunk result materialization using tenzza_memcpy_d2h_pinned_batch.
// Keeps column_bridge.cpp untouched while accelerating large Arrow/ADBC/Polars result reads.
// Strict -std=c++11.

#include "executor/result_emit.hpp"

#include "abi/primitives_loader.hpp"
#include "planner/column_type.hpp"

#include "duckdb/common/allocator.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/main/client_context.hpp"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace duckdb {
namespace tenzza {

namespace {

static const uint64_t kFastPinnedD2HMinRows = 4096ULL;

void ThrowIfD2HCancelled(const ClientContext &ctx, uint64_t cancel_token_handle,
                         const PrimitivesApiTable &papi) {
    if (ctx.interrupted) {
        throw InterruptException();
    }
    if (cancel_token_handle != 0ULL && papi.cancel_token_is_cancelled != nullptr &&
        papi.cancel_token_is_cancelled(cancel_token_handle) != 0) {
        throw InterruptException();
    }
}

bool IsTableEligibleForFastPinnedD2H(const DeviceTable &src,
                                     const ColumnDataCollection &out_collection) {
    if (src.row_count < kFastPinnedD2HMinRows || src.has_filter_bitmask || src.columns.empty()) {
        return false;
    }
    const vector<LogicalType> &dst_types = out_collection.Types();
    if (dst_types.size() != src.columns.size()) {
        return false;
    }
    for (size_t c = 0u; c < src.columns.size(); ++c) {
        const DeviceColumn &col = src.columns[c];
        if (!col.IsFlat() || col.IsNativeNested() || col.row_count != src.row_count) {
            return false;
        }
        if (col.logical_type != dst_types[c] ||
            col.logical_type.id() == LogicalTypeId::SQLNULL) {
            return false;
        }
        const ColumnTypeInfo info = ResolveColumnType(col.logical_type);
        if (!info.Supported() || info.dtype != col.dtype ||
            info.encoding == ColumnValueEncoding::NESTED) {
            return false;
        }
        if (col.dtype == TENZZA_DTYPE_VARCHAR) {
            if (col.byte_count > 0ULL && (col.offsets.Empty() || col.data.Empty())) {
                return false;
            }
        } else {
            if (DTypeElementBytes(col.dtype) == 0ULL || col.data.Empty()) {
                return false;
            }
        }
    }
    return true;
}

} // namespace

void FastDownloadTableToCollection(ClientContext &ctx,
                                   const DeviceTable &src,
                                   int32_t device_id,
                                   uint64_t cancel_token_handle,
                                   ColumnDataCollection &out_collection) {
    if (src.row_count == 0ULL) {
        return;
    }
    const size_t ncols = src.columns.size();
    if (out_collection.ColumnCount() != ncols) {
        throw InternalException("FastDownloadTableToCollection column count mismatch");
    }

    const PrimitivesApiTable &papi = GetPrimitivesApi();
    ThrowIfD2HCancelled(ctx, cancel_token_handle, papi);

    if (!papi.HasPinnedD2HBatchApi() || !IsTableEligibleForFastPinnedD2H(src, out_collection)) {
        DownloadTableToCollection(ctx, src, device_id, out_collection);
        return;
    }

    ColumnDataAppendState append_state;
    out_collection.InitializeAppend(append_state);
    DataChunk chunk;
    chunk.Initialize(Allocator::Get(ctx), out_collection.Types());

    const uint64_t batch_cap = static_cast<uint64_t>(STANDARD_VECTOR_SIZE);
    const uint64_t slab_cap = batch_cap * 64ULL;

    std::vector<HostColumnSlab> slabs(ncols);
    std::vector<void *> h_dsts;
    std::vector<const void *> d_srcs;
    std::vector<uint64_t> bytes_arr;
    h_dsts.reserve(ncols * 2u);
    d_srcs.reserve(ncols * 2u);
    bytes_arr.reserve(ncols * 2u);

    for (uint64_t slab_off = 0ULL; slab_off < src.row_count; slab_off += slab_cap) {
        ThrowIfD2HCancelled(ctx, cancel_token_handle, papi);
        const uint64_t slab_rows = std::min<uint64_t>(slab_cap, src.row_count - slab_off);

        h_dsts.clear();
        d_srcs.clear();
        bytes_arr.clear();

        // Phase 1: batch all fixed-width payloads, validity bitmasks, and VARCHAR offset arrays.
        for (size_t c = 0u; c < ncols; ++c) {
            const DeviceColumn &col = src.columns[c];
            HostColumnSlab &slab = slabs[c];
            slab.logical_type = col.logical_type;
            slab.dtype = col.dtype;
            slab.row_count = slab_rows;
            slab.slab_base_row = slab_off;
            slab.first_valid_word = 0ULL;
            slab.check_valid = col.has_nulls && !col.valid_bits.Empty();
            slab.is_sqlnull = false;
            slab.is_varchar = (col.dtype == TENZZA_DTYPE_VARCHAR);
            slab.is_native_nested = false;
            slab.storage_kind = TENZZA_STORAGE_FLAT;
            slab.fixed_vec_dim = 0u;
            slab.varchar_base_off = 0u;
            slab.nested_base_off = 0u;
            slab.nested_offsets.clear();
            slab.nested_children.clear();

            if (slab.check_valid) {
                slab.first_valid_word = slab_off >> 6u;
                const uint64_t last_word = (slab_off + slab_rows - 1ULL) >> 6u;
                const uint64_t num_words = (last_word - slab.first_valid_word) + 1ULL;
                slab.valid_bits.resize(static_cast<size_t>(num_words));
                h_dsts.push_back(slab.valid_bits.data());
                d_srcs.push_back(col.valid_bits.As<uint64_t>() + slab.first_valid_word);
                bytes_arr.push_back(num_words * sizeof(uint64_t));
            } else {
                slab.valid_bits.clear();
            }

            if (slab.is_varchar) {
                slab.raw_bytes.clear();
                if (col.byte_count > 0ULL && !col.offsets.Empty()) {
                    slab.varchar_offsets.resize(static_cast<size_t>(slab_rows + 1ULL));
                    h_dsts.push_back(slab.varchar_offsets.data());
                    d_srcs.push_back(col.offsets.As<uint32_t>() + slab_off);
                    bytes_arr.push_back((slab_rows + 1ULL) * sizeof(uint32_t));
                } else {
                    slab.varchar_offsets.clear();
                    slab.varchar_chars.clear();
                }
            } else {
                slab.varchar_offsets.clear();
                slab.varchar_chars.clear();
                const uint64_t elem_sz = DTypeElementBytes(col.dtype);
                const uint64_t byte_len = slab_rows * elem_sz;
                slab.raw_bytes.resize(static_cast<size_t>(byte_len));
                h_dsts.push_back(slab.raw_bytes.data());
                d_srcs.push_back(col.data.As<uint8_t>() + (slab_off * elem_sz));
                bytes_arr.push_back(byte_len);
            }
        }

        if (!h_dsts.empty()) {
            const int32_t rc = papi.memcpy_d2h_pinned_batch(
                device_id, &h_dsts[0], &d_srcs[0], &bytes_arr[0],
                static_cast<uint32_t>(h_dsts.size()), cancel_token_handle);
            if (rc == TENZZA_PRIM_ERR_CANCELLED) {
                throw InterruptException();
            }
            CheckPrimStatus(rc, "FastDownloadTableToCollection:phase1");
        }

        // Phase 2: batch all VARCHAR character data spans resolved from Phase 1 offsets.
        h_dsts.clear();
        d_srcs.clear();
        bytes_arr.clear();
        for (size_t c = 0u; c < ncols; ++c) {
            HostColumnSlab &slab = slabs[c];
            if (!slab.is_varchar || slab.varchar_offsets.empty()) {
                continue;
            }
            const DeviceColumn &col = src.columns[c];
            slab.varchar_base_off = slab.varchar_offsets[0];
            const uint32_t end_off = slab.varchar_offsets[static_cast<size_t>(slab_rows)];
            const uint32_t span =
                (end_off >= slab.varchar_base_off) ? (end_off - slab.varchar_base_off) : 0u;
            slab.varchar_chars.resize(static_cast<size_t>(span));
            if (span > 0u) {
                h_dsts.push_back(slab.varchar_chars.data());
                d_srcs.push_back(col.data.As<uint8_t>() + slab.varchar_base_off);
                bytes_arr.push_back(static_cast<uint64_t>(span));
            }
        }

        if (!h_dsts.empty()) {
            const int32_t rc = papi.memcpy_d2h_pinned_batch(
                device_id, &h_dsts[0], &d_srcs[0], &bytes_arr[0],
                static_cast<uint32_t>(h_dsts.size()), cancel_token_handle);
            if (rc == TENZZA_PRIM_ERR_CANCELLED) {
                throw InterruptException();
            }
            CheckPrimStatus(rc, "FastDownloadTableToCollection:phase2");
        }

        // Phase 3: emit standard DuckDB DataChunks (Arrow/ADBC/Polars compatible).
        uint32_t chunk_counter = 0u;
        for (uint64_t local_off = 0ULL; local_off < slab_rows; local_off += batch_cap) {
            if ((chunk_counter & 7u) == 0u) {
                ThrowIfD2HCancelled(ctx, cancel_token_handle, papi);
            }
            ++chunk_counter;
            const uint64_t batch = std::min<uint64_t>(batch_cap, slab_rows - local_off);
            chunk.Reset();
            for (size_t c = 0u; c < ncols; ++c) {
                CopyHostSlabToVector(slabs[c], local_off, batch, chunk.data[c]);
            }
            chunk.SetCardinality(static_cast<idx_t>(batch));
            out_collection.Append(append_state, chunk);
        }
    }
}

} // namespace tenzza
} // namespace duckdb
