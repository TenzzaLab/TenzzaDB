// SPDX-License-Identifier: Apache-2.0
// Header-only GPU two-table vertical concatenation helper for ops_agg_ext.cpp.
// Strict -std=c++11.
#pragma once

#include "abi/column_bridge.hpp"
#include "abi/nested_column_bridge.hpp"
#include "abi/primitives_loader.hpp"
#include "executor/expr_eval.hpp"

#include "duckdb/common/exception.hpp"

#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>

namespace duckdb {
namespace tenzza {

// Defined in fragment_executor.cpp.
void EnsureHostTableUploadedToGpu(ExecRuntimeState &state, DeviceTable &tbl);

namespace agg_ext_concat_detail {

// Direct GPU offset-copy concatenation of two non-empty flat/ref DeviceTables with identical schema.
// Uses native TENZZA_EW_CAT (D2D hipMemcpyAsync + bitmask concat) for fixed columns and
// TENZZA_EW_CAT + exclusive prefix sum on lengths for flat VARCHAR columns (zero E3 VM / Gather).
inline DeviceTable ConcatTwoTablesOnGpu(ExecRuntimeState &state, DeviceTable &lhs,
                                        DeviceTable &rhs, const vector<LogicalType> &output_types,
                                        const vector<ColumnBinding> &output_bindings) {
    EnsureHostTableUploadedToGpu(state, lhs);
    EnsureHostTableUploadedToGpu(state, rhs);
    EnsureCompactedOnGpu(lhs, state.device_id);
    EnsureCompactedOnGpu(rhs, state.device_id);

    if (lhs.row_count == 0ULL) {
        rhs.bindings = output_bindings;
        return std::move(rhs);
    }
    if (rhs.row_count == 0ULL) {
        lhs.bindings = output_bindings;
        return std::move(lhs);
    }

    const size_t ncols = output_types.size();
    if (lhs.columns.size() != ncols || rhs.columns.size() != ncols) {
        throw InternalException("ConcatTwoTablesOnGpu column count mismatch");
    }

    const uint64_t n_lhs = lhs.row_count;
    const uint64_t n_rhs = rhs.row_count;
    if (n_lhs > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) - n_rhs) {
        throw OutOfRangeException("ConcatTwoTablesOnGpu row count exceeds 32-bit row limit");
    }
    const uint64_t out_n = n_lhs + n_rhs;

    const PrimitivesApiTable &papi = GetPrimitivesApi();
    const uint64_t kMaxFlatVarcharBytes = 0xF0000000ULL;

    DeviceTable out;
    out.row_count = out_n;
    out.device_id = state.device_id;
    out.bindings = output_bindings;
    out.columns.reserve(ncols);

    for (size_t c = 0u; c < ncols; ++c) {
        DeviceColumn &lc = lhs.columns[c];
        DeviceColumn &rc = rhs.columns[c];
        const bool same_store_ref = lc.logical_type == output_types[c] && rc.logical_type == output_types[c] &&
            lc.IsGpuColumnStoreRef() && rc.IsGpuColumnStoreRef() && lc.storage_kind == rc.storage_kind &&
            lc.ref_table_hash != 0ULL && lc.ref_table_hash == rc.ref_table_hash && lc.ref_table_rows == rc.ref_table_rows &&
            lc.ref_col_idx == rc.ref_col_idx && (lc.IsIndexedStoreRef() || rc.IsIndexedStoreRef() || lc.dtype == TENZZA_DTYPE_VARCHAR);
        if (same_store_ref) {
            DeviceColumn dst = MakeStoreRefColumn(output_types[c], lc.dtype, lc.storage_kind, lc.ref_table_hash,
                                                  lc.ref_table_rows, lc.ref_col_idx, lc.has_nulls || rc.has_nulls, state.device_id);
            dst.row_count = out_n; dst.indexed_allow_null_sentinel = lc.indexed_allow_null_sentinel || rc.indexed_allow_null_sentinel;
            dst.indexed_row_ids.Allocate(out_n * sizeof(int32_t), state.device_id);
            auto copy_ids = [&](const DeviceColumn &src, uint64_t n, uint64_t off, const char *tag) {
                DeviceBuffer ar;
                const void *sp = src.IsIndexedStoreRef() ? src.indexed_row_ids.Data() : (ar = MakeArangeI32OnGpu(0LL, n, state.device_id), ar.Data());
                CheckPrimStatus(DeviceMemcpyD2D(papi, dst.indexed_row_ids.As<int32_t>() + off, sp, n * sizeof(int32_t), state.device_id), tag);
            };
            copy_ids(lc, n_lhs, 0ULL, "ConcatTwoTablesOnGpu:store_ref_cat_lhs");
            copy_ids(rc, n_rhs, n_lhs, "ConcatTwoTablesOnGpu:store_ref_cat_rhs");
            out.columns.push_back(std::move(dst)); continue;
        }
        EnsureFlatOnGpu(lc, state.device_id);
        EnsureFlatOnGpu(rc, state.device_id);
        if (lc.logical_type != output_types[c]) lc = CastColumnOnGpu(state, lc, output_types[c]);
        if (rc.logical_type != output_types[c]) rc = CastColumnOnGpu(state, rc, output_types[c]);
        if (lc.dtype != rc.dtype) {
            throw InternalException("ConcatTwoTablesOnGpu column dtype mismatch after cast");
        }
        if (lc.IsNativeNested()) {
            out.columns.push_back(ConcatNativeNestedColumnsOnGpu(lc, rc, state.device_id));
            continue;
        }

        if (lc.dtype != TENZZA_DTYPE_VARCHAR) {
            DeviceColumn dst = AllocateDeviceColumn(output_types[c], lc.dtype, out_n, 0ULL,
                                                    true, state.device_id);
            TenzzaColumnView lv = lc.MakeView();
            TenzzaColumnView rv = rc.MakeView();
            if (!lc.has_nulls) {
                lv.d_valid_bits = nullptr;
            }
            if (!rc.has_nulls) {
                rv.d_valid_bits = nullptr;
            }
            TenzzaColumnView dv = dst.MakeMutableView();
            CheckPrimStatus(papi.elementwise_where(TENZZA_EW_CAT, nullptr, &lv, &rv, 0LL, 0LL,
                                                   &dv, state.device_id),
                            "ConcatTwoTablesOnGpu:fixed_cat");
            dst.row_count = out_n;
            dst.has_nulls = (dv.has_nulls != 0u);
            out.columns.push_back(std::move(dst));
            continue;
        }

        EnsureVarcharLengthsOnGpu(lc, state.device_id);
        EnsureVarcharLengthsOnGpu(rc, state.device_id);
        if (lc.byte_count > kMaxFlatVarcharBytes - rc.byte_count) {
            throw FlatVarcharOverflowException(
                "ConcatTwoTablesOnGpu flat VARCHAR byte count exceeds 4 GiB limit");
        }
        const uint64_t total_bytes = lc.byte_count + rc.byte_count;
        DeviceColumn dst = AllocateDeviceColumn(output_types[c], TENZZA_DTYPE_VARCHAR, out_n,
                                                total_bytes, true, state.device_id);

        auto flat_v = [](void *ptr, uint64_t rc, TenzzaDType dt, uint64_t *vb = nullptr, bool hn = false) {
            TenzzaColumnView v{}; v.d_data = ptr; v.d_valid_bits = vb; v.row_count = rc;
            v.dtype = dt; v.storage_kind = TENZZA_STORAGE_FLAT; v.has_nulls = hn ? 1u : 0u; return v;
        };
        if (total_bytes > 0ULL) {
            TenzzaColumnView lb = flat_v(lc.data.Data(), lc.byte_count, TENZZA_DTYPE_U8),
                             rb = flat_v(rc.data.Data(), rc.byte_count, TENZZA_DTYPE_U8),
                             db = flat_v(dst.data.Data(), total_bytes, TENZZA_DTYPE_U8);
            CheckPrimStatus(papi.elementwise_where(TENZZA_EW_CAT, nullptr, &lb, &rb, 0LL, 0LL, &db, state.device_id),
                            "ConcatTwoTablesOnGpu:varchar_bytes_cat");
        }
        TenzzaColumnView ll = flat_v(lc.lengths.Data(), n_lhs, TENZZA_DTYPE_U32, (lc.has_nulls && !lc.valid_bits.Empty()) ? lc.valid_bits.As<uint64_t>() : nullptr, lc.has_nulls),
                         rl = flat_v(rc.lengths.Data(), n_rhs, TENZZA_DTYPE_U32, (rc.has_nulls && !rc.valid_bits.Empty()) ? rc.valid_bits.As<uint64_t>() : nullptr, rc.has_nulls),
                         dl = flat_v(dst.lengths.Data(), out_n, TENZZA_DTYPE_U32, dst.valid_bits.As<uint64_t>());
        CheckPrimStatus(papi.elementwise_where(TENZZA_EW_CAT, nullptr, &ll, &rl, 0LL, 0LL, &dl, state.device_id),
                        "ConcatTwoTablesOnGpu:varchar_lengths_cat");
        TenzzaColumnView ps_in = flat_v(dst.lengths.Data(), out_n, TENZZA_DTYPE_U32),
                         ps_out = flat_v(dst.offsets.Data(), out_n, TENZZA_DTYPE_U32);
        CheckPrimStatus(papi.prefix_sum(&ps_in, nullptr, 1u, &ps_out, state.device_id),
                        "ConcatTwoTablesOnGpu:varchar_offsets_psum");
        const uint32_t total_u32 = static_cast<uint32_t>(total_bytes);
        CheckPrimStatus(papi.memcpy_h2d(dst.offsets.As<uint32_t>() + out_n, &total_u32, sizeof(uint32_t), state.device_id),
                        "ConcatTwoTablesOnGpu:varchar_offsets_tail");
        dst.row_count = out_n; dst.byte_count = total_bytes; dst.has_nulls = (dl.has_nulls != 0u);
        out.columns.push_back(std::move(dst));
    }
    state.RecordKernelLaunch(static_cast<uint64_t>(ncols));
    return out;
}

} // namespace agg_ext_concat_detail
} // namespace tenzza
} // namespace duckdb
