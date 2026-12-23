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
        if (lc.logical_type == output_types[c] && rc.logical_type == output_types[c] &&
            lc.IsIndexedStoreRef() && rc.IsIndexedStoreRef() &&
            lc.storage_kind == rc.storage_kind && lc.ref_table_hash == rc.ref_table_hash &&
            lc.ref_table_rows == rc.ref_table_rows && lc.ref_col_idx == rc.ref_col_idx) {
            DeviceColumn dst;
            dst.logical_type = output_types[c];
            dst.dtype = lc.dtype;
            dst.row_count = out_n;
            dst.has_nulls = lc.has_nulls || rc.has_nulls;
            dst.device_id = state.device_id;
            dst.storage_kind = lc.storage_kind;
            dst.ref_table_hash = lc.ref_table_hash;
            dst.ref_table_rows = lc.ref_table_rows;
            dst.ref_col_idx = lc.ref_col_idx;
            dst.indexed_allow_null_sentinel =
                lc.indexed_allow_null_sentinel || rc.indexed_allow_null_sentinel;
            dst.indexed_row_ids.Allocate(out_n * sizeof(int32_t), state.device_id);
            TenzzaColumnView lv, rv, dv;
            std::memset(&lv, 0, sizeof(lv));
            std::memset(&rv, 0, sizeof(rv));
            std::memset(&dv, 0, sizeof(dv));
            lv.d_data = lc.indexed_row_ids.Data();
            lv.row_count = n_lhs;
            lv.dtype = TENZZA_DTYPE_I32;
            lv.storage_kind = TENZZA_STORAGE_FLAT;
            rv.d_data = rc.indexed_row_ids.Data();
            rv.row_count = n_rhs;
            rv.dtype = TENZZA_DTYPE_I32;
            rv.storage_kind = TENZZA_STORAGE_FLAT;
            dv.d_data = dst.indexed_row_ids.Data();
            dv.row_count = out_n;
            dv.dtype = TENZZA_DTYPE_I32;
            dv.storage_kind = TENZZA_STORAGE_FLAT;
            CheckPrimStatus(papi.elementwise_where(TENZZA_EW_CAT, nullptr, &lv, &rv, 0LL, 0LL,
                                                   &dv, state.device_id),
                            "ConcatTwoTablesOnGpu:indexed_ref_cat");
            out.columns.push_back(std::move(dst));
            continue;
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

        if (total_bytes > 0ULL) {
            TenzzaColumnView lb;
            TenzzaColumnView rb;
            TenzzaColumnView db;
            std::memset(&lb, 0, sizeof(lb));
            std::memset(&rb, 0, sizeof(rb));
            std::memset(&db, 0, sizeof(db));
            lb.d_data = lc.data.Data();
            lb.row_count = lc.byte_count;
            lb.dtype = TENZZA_DTYPE_U8;
            lb.storage_kind = TENZZA_STORAGE_FLAT;
            rb.d_data = rc.data.Data();
            rb.row_count = rc.byte_count;
            rb.dtype = TENZZA_DTYPE_U8;
            rb.storage_kind = TENZZA_STORAGE_FLAT;
            db.d_data = dst.data.Data();
            db.row_count = total_bytes;
            db.dtype = TENZZA_DTYPE_U8;
            db.storage_kind = TENZZA_STORAGE_FLAT;
            CheckPrimStatus(papi.elementwise_where(TENZZA_EW_CAT, nullptr, &lb, &rb, 0LL, 0LL,
                                                   &db, state.device_id),
                            "ConcatTwoTablesOnGpu:varchar_bytes_cat");
        }

        // Concatenate lengths and validity bitmasks together in one TENZZA_EW_CAT call.
        TenzzaColumnView ll;
        TenzzaColumnView rl;
        TenzzaColumnView dl;
        std::memset(&ll, 0, sizeof(ll));
        std::memset(&rl, 0, sizeof(rl));
        std::memset(&dl, 0, sizeof(dl));
        ll.d_data = lc.lengths.Data();
        ll.d_valid_bits =
            (lc.has_nulls && !lc.valid_bits.Empty()) ? lc.valid_bits.As<uint64_t>() : nullptr;
        ll.row_count = n_lhs;
        ll.dtype = TENZZA_DTYPE_U32;
        ll.storage_kind = TENZZA_STORAGE_FLAT;
        ll.has_nulls = lc.has_nulls ? 1u : 0u;
        rl.d_data = rc.lengths.Data();
        rl.d_valid_bits =
            (rc.has_nulls && !rc.valid_bits.Empty()) ? rc.valid_bits.As<uint64_t>() : nullptr;
        rl.row_count = n_rhs;
        rl.dtype = TENZZA_DTYPE_U32;
        rl.storage_kind = TENZZA_STORAGE_FLAT;
        rl.has_nulls = rc.has_nulls ? 1u : 0u;
        dl.d_data = dst.lengths.Data();
        dl.d_valid_bits = dst.valid_bits.As<uint64_t>();
        dl.row_count = out_n;
        dl.dtype = TENZZA_DTYPE_U32;
        dl.storage_kind = TENZZA_STORAGE_FLAT;
        CheckPrimStatus(papi.elementwise_where(TENZZA_EW_CAT, nullptr, &ll, &rl, 0LL, 0LL, &dl,
                                               state.device_id),
                        "ConcatTwoTablesOnGpu:varchar_lengths_cat");

        // Reconstruct contiguous offsets[0..out_n] via GPU exclusive prefix sum on lengths.
        TenzzaColumnView ps_in;
        TenzzaColumnView ps_out;
        std::memset(&ps_in, 0, sizeof(ps_in));
        std::memset(&ps_out, 0, sizeof(ps_out));
        ps_in.d_data = dst.lengths.Data();
        ps_in.row_count = out_n;
        ps_in.dtype = TENZZA_DTYPE_U32;
        ps_in.storage_kind = TENZZA_STORAGE_FLAT;
        ps_out.d_data = dst.offsets.Data();
        ps_out.row_count = out_n;
        ps_out.dtype = TENZZA_DTYPE_U32;
        ps_out.storage_kind = TENZZA_STORAGE_FLAT;
        CheckPrimStatus(papi.prefix_sum(&ps_in, nullptr, 1u, &ps_out, state.device_id),
                        "ConcatTwoTablesOnGpu:varchar_offsets_psum");
        const uint32_t total_u32 = static_cast<uint32_t>(total_bytes);
        CheckPrimStatus(papi.memcpy_h2d(dst.offsets.As<uint32_t>() + out_n, &total_u32,
                                        sizeof(uint32_t), state.device_id),
                        "ConcatTwoTablesOnGpu:varchar_offsets_tail");

        dst.row_count = out_n;
        dst.byte_count = total_bytes;
        dst.has_nulls = (dl.has_nulls != 0u);
        out.columns.push_back(std::move(dst));
    }
    state.RecordKernelLaunch(static_cast<uint64_t>(ncols));
    return out;
}

} // namespace agg_ext_concat_detail
} // namespace tenzza
} // namespace duckdb
