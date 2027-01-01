// SPDX-License-Identifier: Apache-2.0
// Header-only GPU vertical table concatenation helpers extracted from executor/.
// Strict -std=c++11; ZERO executor/, optimizer/, or planner/ includes (SC-12);
// ZERO executor runtime state dependencies.
#pragma once

#include "abi/column_bridge.hpp"
#include "abi/nested_column_bridge.hpp"
#include "abi/primitives_loader.hpp"
#include "plan/column_type.hpp"

#include "duckdb/common/exception.hpp"

#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

namespace duckdb {
namespace tenzza {
namespace table_concat_bridge {

// Allocates an empty 0-row GPU DeviceTable matching `types` and `bindings`.
inline DeviceTable MakeEmptySchemaTableOnGpu(const vector<LogicalType> &types,
                                             const vector<ColumnBinding> &bindings,
                                             int32_t device_id) {
    DeviceTable out;
    out.row_count = 0ULL;
    out.device_id = device_id;
    out.bindings = bindings;
    out.columns.reserve(types.size());
    for (size_t i = 0u; i < types.size(); ++i) {
        TenzzaDType dt = TENZZA_DTYPE_I64;
        if (TryMapLogicalTypeToBridgeDType(types[i], dt) && IsNativeNestedDType(dt)) {
            out.columns.push_back(AllocateEmptyNativeNestedColumn(types[i], dt, 0ULL, true, device_id));
        } else if (types[i].IsNested()) {
            out.columns.push_back(MakeAllNullColumnOnGpu(types[i], 0ULL, device_id));
        } else {
            if (!TryMapLogicalTypeToBridgeDType(types[i], dt)) {
                throw NotImplementedException("Unsupported column type: " + types[i].ToString());
            }
            out.columns.push_back(AllocateDeviceColumn(types[i], dt, 0ULL, 0ULL, true, device_id));
        }
    }
    return out;
}

// Direct GPU offset-copy concatenation of two GPU-resident DeviceTables with identical schema.
// Caller must upload any host-backed tables to GPU prior to invoking.
template <typename CastColFn>
inline DeviceTable ConcatTwoTablesOnGpu(int32_t device_id,
                                        DeviceTable &lhs,
                                        DeviceTable &rhs,
                                        const vector<LogicalType> &output_types,
                                        const vector<ColumnBinding> &output_bindings,
                                        CastColFn &&cast_col_fn,
                                        uint64_t *kernel_launches_out = nullptr) {
    if (kernel_launches_out != nullptr) *kernel_launches_out = 0ULL;
    EnsureCompactedOnGpu(lhs, device_id);
    EnsureCompactedOnGpu(rhs, device_id);
    if (lhs.row_count == 0ULL) { rhs.bindings = output_bindings; return std::move(rhs); }
    if (rhs.row_count == 0ULL) { lhs.bindings = output_bindings; return std::move(lhs); }
    const size_t ncols = output_types.size();
    if (lhs.columns.size() != ncols || rhs.columns.size() != ncols) {
        throw InternalException("[OWNER:EXECUTOR_EXEC] ConcatTwoTablesOnGpu column count mismatch");
    }
    const uint64_t n_lhs = lhs.row_count, n_rhs = rhs.row_count;
    if (n_lhs > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) - n_rhs) {
        throw OutOfRangeException("ConcatTwoTablesOnGpu row count exceeds 32-bit row limit");
    }
    const uint64_t out_n = n_lhs + n_rhs;
    const uint64_t kMaxFlatVarcharBytes = 0xF0000000ULL;
    const PrimitivesApiTable &papi = GetPrimitivesApi();

    DeviceTable out;
    out.row_count = out_n;
    out.device_id = device_id;
    out.bindings = output_bindings;
    out.columns.reserve(ncols);
    auto flat_v = [](void *ptr, uint64_t rc, TenzzaDType dt, uint64_t *vb, bool hn) {
        TenzzaColumnView v;
        std::memset(&v, 0, sizeof(v));
        v.d_data = ptr;
        v.d_valid_bits = vb;
        v.row_count = rc;
        v.dtype = dt;
        v.storage_kind = TENZZA_STORAGE_FLAT;
        v.has_nulls = hn ? 1u : 0u;
        return v;
    };
    for (size_t c = 0u; c < ncols; ++c) {
        DeviceColumn &lc = lhs.columns[c], &rc = rhs.columns[c];
        const bool same_store_ref =
            lc.logical_type == output_types[c] && rc.logical_type == output_types[c] &&
            lc.IsGpuColumnStoreRef() && rc.IsGpuColumnStoreRef() &&
            lc.storage_kind == rc.storage_kind && lc.ref_table_hash != 0ULL &&
            lc.ref_table_hash == rc.ref_table_hash && lc.ref_table_rows == rc.ref_table_rows &&
            lc.ref_col_idx == rc.ref_col_idx &&
            (lc.IsIndexedStoreRef() || rc.IsIndexedStoreRef() ||
             lc.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF ||
             lc.storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF ||
             lc.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF);
        if (same_store_ref) {
            DeviceColumn dst = MakeStoreRefColumn(
                output_types[c], lc.dtype, lc.storage_kind, lc.ref_table_hash, lc.ref_table_rows,
                lc.ref_col_idx, lc.has_nulls || rc.has_nulls, device_id);
            dst.row_count = out_n;
            dst.indexed_allow_null_sentinel =
                lc.indexed_allow_null_sentinel || rc.indexed_allow_null_sentinel;
            dst.indexed_row_ids.Allocate(out_n * sizeof(int32_t), device_id);
            auto copy_ids = [&](const DeviceColumn &src, uint64_t n, uint64_t off, const char *tag) {
                DeviceBuffer ar;
                const void *sp = src.IsIndexedStoreRef()
                                     ? src.indexed_row_ids.Data()
                                     : (ar = MakeArangeI32OnGpu(0LL, n, device_id), ar.Data());
                CheckPrimStatus(DeviceMemcpyD2D(papi, dst.indexed_row_ids.As<int32_t>() + off, sp,
                                                n * sizeof(int32_t), device_id),
                                tag);
            };
            copy_ids(lc, n_lhs, 0ULL, "ConcatTwoTablesOnGpu:store_ref_cat_lhs");
            copy_ids(rc, n_rhs, n_lhs, "ConcatTwoTablesOnGpu:store_ref_cat_rhs");
            out.columns.push_back(std::move(dst));
            continue;
        }
        const bool same_tdict =
            lc.logical_type == output_types[c] && rc.logical_type == output_types[c] &&
            lc.IsTransientDict() && rc.IsTransientDict() &&
            !lc.dict_codes.Empty() && !rc.dict_codes.Empty() &&
            (lc.borrowed_valid_bits == nullptr || !lc.valid_bits.Empty()) &&
            (rc.borrowed_valid_bits == nullptr || !rc.valid_bits.Empty()) &&
            lc.data.AllocId() != 0ULL && lc.data.AllocId() == rc.data.AllocId() &&
            lc.offsets.AllocId() == rc.offsets.AllocId() && lc.dict_cardinality == rc.dict_cardinality &&
            lc.dict_valid_bits.AllocId() == rc.dict_valid_bits.AllocId();
        if (same_tdict) {
            const bool hn = (lc.has_nulls && !lc.valid_bits.Empty()) || (rc.has_nulls && !rc.valid_bits.Empty());
            DeviceColumn cd = AllocateDeviceColumn(LogicalType::UINTEGER, TENZZA_DTYPE_U32, out_n, 0ULL, hn, device_id);
            TenzzaColumnView lv = flat_v(lc.dict_codes.Data(), n_lhs, TENZZA_DTYPE_U32, lc.has_nulls ? lc.valid_bits.As<uint64_t>() : nullptr, lc.has_nulls && !lc.valid_bits.Empty());
            TenzzaColumnView rv = flat_v(rc.dict_codes.Data(), n_rhs, TENZZA_DTYPE_U32, rc.has_nulls ? rc.valid_bits.As<uint64_t>() : nullptr, rc.has_nulls && !rc.valid_bits.Empty());
            TenzzaColumnView dv = cd.MakeMutableView();
            CheckPrimStatus(papi.elementwise_where(TENZZA_EW_CAT, nullptr, &lv, &rv, 0LL, 0LL, &dv, device_id),
                            "ConcatTwoTablesOnGpu:tdict_codes_cat");
            DeviceColumn dst; dst.logical_type = output_types[c]; dst.dtype = TENZZA_DTYPE_VARCHAR;
            dst.row_count = out_n; dst.byte_count = lc.byte_count; dst.device_id = device_id;
            dst.storage_kind = TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT;
            dst.data = lc.data.Share(); dst.offsets = lc.offsets.Share(); dst.lengths = lc.lengths.Share();
            dst.dict_valid_bits = lc.dict_valid_bits.Share(); dst.dict_cardinality = lc.dict_cardinality;
            dst.dict_codes = std::move(cd.data); dst.valid_bits = std::move(cd.valid_bits);
            dst.dict_is_canonical = false; dst.dict_is_sorted_lex = false;
            dst.has_nulls = (dv.has_nulls != 0u) || lc.has_nulls || rc.has_nulls || !dst.dict_valid_bits.Empty();
            out.columns.push_back(std::move(dst));
            continue;
        }
        EnsureFlatOnGpu(lc, device_id);
        EnsureFlatOnGpu(rc, device_id);
        if (lc.logical_type != output_types[c]) lc = cast_col_fn(lc, output_types[c]);
        if (rc.logical_type != output_types[c]) rc = cast_col_fn(rc, output_types[c]);
        if (lc.dtype != rc.dtype) {
            throw InternalException("[OWNER:EXECUTOR_EXEC] ConcatTwoTablesOnGpu column dtype mismatch after cast");
        }
        if (lc.IsNativeNested()) {
            out.columns.push_back(ConcatNativeNestedColumnsOnGpu(lc, rc, device_id));
            continue;
        }
        if (lc.dtype != TENZZA_DTYPE_VARCHAR) {
            DeviceColumn dst = AllocateDeviceColumn(output_types[c], lc.dtype, out_n, 0ULL, true, device_id);
            TenzzaColumnView lv = lc.MakeView(), rv = rc.MakeView(), dv = dst.MakeMutableView();
            if (!lc.has_nulls) lv.d_valid_bits = nullptr;
            if (!rc.has_nulls) rv.d_valid_bits = nullptr;
            CheckPrimStatus(papi.elementwise_where(TENZZA_EW_CAT, nullptr, &lv, &rv, 0LL, 0LL, &dv, device_id),
                            "ConcatTwoTablesOnGpu:fixed_cat");
            dst.row_count = out_n;
            dst.has_nulls = (dv.has_nulls != 0u);
            out.columns.push_back(std::move(dst));
            continue;
        }
        EnsureVarcharLengthsOnGpu(lc, device_id);
        EnsureVarcharLengthsOnGpu(rc, device_id);
        if (lc.byte_count > kMaxFlatVarcharBytes - rc.byte_count) {
            throw FlatVarcharOverflowException("ConcatTwoTablesOnGpu flat VARCHAR byte count exceeds 4 GiB limit");
        }
        const uint64_t total_bytes = lc.byte_count + rc.byte_count;
        DeviceColumn dst = AllocateDeviceColumn(output_types[c], TENZZA_DTYPE_VARCHAR, out_n, total_bytes, true, device_id);
        if (total_bytes > 0ULL) {
            TenzzaColumnView lb = flat_v(lc.data.Data(), lc.byte_count, TENZZA_DTYPE_U8, nullptr, false),
                             rb = flat_v(rc.data.Data(), rc.byte_count, TENZZA_DTYPE_U8, nullptr, false),
                             db = flat_v(dst.data.Data(), total_bytes, TENZZA_DTYPE_U8, nullptr, false);
            CheckPrimStatus(papi.elementwise_where(TENZZA_EW_CAT, nullptr, &lb, &rb, 0LL, 0LL, &db, device_id),
                            "ConcatTwoTablesOnGpu:varchar_bytes_cat");
        }
        TenzzaColumnView ll = flat_v(lc.lengths.Data(), n_lhs, TENZZA_DTYPE_U32,
                                     (lc.has_nulls && !lc.valid_bits.Empty()) ? lc.valid_bits.As<uint64_t>() : nullptr,
                                     lc.has_nulls),
                         rl = flat_v(rc.lengths.Data(), n_rhs, TENZZA_DTYPE_U32,
                                     (rc.has_nulls && !rc.valid_bits.Empty()) ? rc.valid_bits.As<uint64_t>() : nullptr,
                                     rc.has_nulls),
                         dl = flat_v(dst.lengths.Data(), out_n, TENZZA_DTYPE_U32, dst.valid_bits.As<uint64_t>(), false);
        CheckPrimStatus(papi.elementwise_where(TENZZA_EW_CAT, nullptr, &ll, &rl, 0LL, 0LL, &dl, device_id),
                        "ConcatTwoTablesOnGpu:varchar_lengths_cat");
        TenzzaColumnView ps_in = flat_v(dst.lengths.Data(), out_n, TENZZA_DTYPE_U32, nullptr, false),
                         ps_out = flat_v(dst.offsets.Data(), out_n, TENZZA_DTYPE_U32, nullptr, false);
        CheckPrimStatus(papi.prefix_sum(&ps_in, nullptr, 1u, &ps_out, device_id),
                        "ConcatTwoTablesOnGpu:varchar_offsets_psum");
        const uint32_t total_u32 = static_cast<uint32_t>(total_bytes);
        CheckPrimStatus(papi.memcpy_h2d(dst.offsets.As<uint32_t>() + out_n, &total_u32, sizeof(uint32_t), device_id),
                        "ConcatTwoTablesOnGpu:varchar_offsets_tail");
        dst.row_count = out_n;
        dst.byte_count = total_bytes;
        dst.has_nulls = (dl.has_nulls != 0u);
        out.columns.push_back(std::move(dst));
    }
    if (kernel_launches_out != nullptr) *kernel_launches_out = static_cast<uint64_t>(ncols);
    return out;
}

// Multi-table GPU vertical concatenation with single-pass D2D fast-paths for uniform
// indexed store-refs and non-null flat fixed columns, falling back to pairwise tree concat.
// Caller must upload any host-backed tables to GPU prior to invoking.
template <typename CastColFn>
inline DeviceTable ConcatDeviceTablesOnGpu(int32_t device_id,
                                           std::vector<DeviceTable> &tables,
                                           const vector<LogicalType> &output_types,
                                           const vector<ColumnBinding> &output_bindings,
                                           CastColFn &&cast_col_fn,
                                           uint64_t *kernel_launches_out = nullptr) {
    if (kernel_launches_out != nullptr) *kernel_launches_out = 0ULL;
    std::vector<DeviceTable> ne;
    ne.reserve(tables.size());
    uint64_t total_n = 0ULL;
    for (size_t i = 0u; i < tables.size(); ++i) {
        if (!tables[i].row_count) continue;
        EnsureCompactedOnGpu(tables[i], device_id);
        if (tables[i].row_count > 0ULL) {
            total_n += tables[i].row_count;
            ne.push_back(std::move(tables[i]));
        }
    }
    if (ne.empty() || !total_n) {
        return MakeEmptySchemaTableOnGpu(output_types, output_bindings, device_id);
    }
    if (ne.size() == 1u) {
        DeviceTable s = std::move(ne[0]);
        for (size_t c = 0u; c < output_types.size() && c < s.columns.size(); ++c) {
            if (s.columns[c].logical_type != output_types[c]) {
                s.columns[c] = cast_col_fn(s.columns[c], output_types[c]);
            }
        }
        s.bindings = output_bindings;
        return s;
    }
    const size_t ncols = output_types.size();
    if (!ncols) {
        DeviceTable z;
        z.row_count = total_n;
        z.device_id = device_id;
        z.bindings = output_bindings;
        return z;
    }
    auto pairwise_concat = [&](std::vector<DeviceTable> &cur, const vector<LogicalType> &ot,
                               const vector<ColumnBinding> &ob) -> DeviceTable {
        while (cur.size() > 1u) {
            std::vector<DeviceTable> nxt;
            nxt.reserve((cur.size() + 1u) / 2u);
            for (size_t i = 0u; i < cur.size(); i += 2u) {
                if (i + 1u < cur.size()) {
                    uint64_t pair_launches = 0ULL;
                    nxt.push_back(ConcatTwoTablesOnGpu(device_id, cur[i], cur[i + 1u], ot, ob,
                                                       cast_col_fn, &pair_launches));
                    if (kernel_launches_out != nullptr) *kernel_launches_out += pair_launches;
                    cur[i] = DeviceTable();
                    cur[i + 1u] = DeviceTable();
                } else {
                    nxt.push_back(std::move(cur[i]));
                }
            }
            cur = std::move(nxt);
        }
        cur[0].bindings = ob;
        return std::move(cur[0]);
    };
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (total_n <= static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) && papi.library_loaded) {
        DeviceTable out;
        out.row_count = total_n;
        out.device_id = device_id;
        out.bindings = output_bindings;
        out.columns.reserve(ncols);
        for (size_t c = 0u; c < ncols; ++c) {
            const DeviceColumn &c0 = ne[0].columns[c];
            bool all_idx = c0.IsGpuColumnStoreRef() && c0.ref_table_hash != 0ULL &&
                           !c0.indexed_allow_null_sentinel && c0.logical_type == output_types[c] &&
                           (c0.IsIndexedStoreRef() ? !c0.indexed_row_ids.Empty() : true);
            bool all_tdict = c0.IsTransientDict() && !c0.dict_codes.Empty() &&
                             (!c0.has_nulls || (c0.valid_bits.Empty() && c0.borrowed_valid_bits == nullptr)) &&
                             c0.data.AllocId() != 0ULL && c0.logical_type == output_types[c];
            bool all_fnn = c0.IsFlat() && !c0.IsNativeNested() && c0.dtype != TENZZA_DTYPE_VARCHAR &&
                           (!c0.has_nulls || c0.valid_bits.Empty()) && c0.logical_type == output_types[c];
            for (size_t i = 1u; i < ne.size(); ++i) {
                const DeviceColumn &ci = ne[i].columns[c];
                if (all_idx && (!ci.IsGpuColumnStoreRef() || ci.indexed_allow_null_sentinel ||
                                (ci.IsIndexedStoreRef() && ci.indexed_row_ids.Empty()) ||
                                ci.logical_type != output_types[c] ||
                                ci.storage_kind != c0.storage_kind || ci.ref_table_hash != c0.ref_table_hash ||
                                ci.ref_table_rows != c0.ref_table_rows || ci.ref_col_idx != c0.ref_col_idx)) {
                    all_idx = false;
                }
                if (all_tdict && (!ci.IsTransientDict() || ci.dict_codes.Empty() ||
                                  (ci.has_nulls && (!ci.valid_bits.Empty() || ci.borrowed_valid_bits != nullptr)) ||
                                  ci.logical_type != output_types[c] ||
                                  ci.data.AllocId() != c0.data.AllocId() || ci.offsets.AllocId() != c0.offsets.AllocId() ||
                                  ci.dict_cardinality != c0.dict_cardinality ||
                                  ci.dict_valid_bits.AllocId() != c0.dict_valid_bits.AllocId())) {
                    all_tdict = false;
                }
                if (all_fnn && (!ci.IsFlat() || ci.IsNativeNested() || ci.dtype != c0.dtype ||
                                (ci.has_nulls && !ci.valid_bits.Empty()) || ci.logical_type != output_types[c])) {
                    all_fnn = false;
                }
            }
            if (all_idx) {
                DeviceColumn dst = MakeStoreRefColumn(
                    c0.logical_type, c0.dtype, c0.storage_kind, c0.ref_table_hash,
                    c0.ref_table_rows, c0.ref_col_idx, c0.has_nulls, device_id);
                dst.row_count = total_n;
                dst.indexed_allow_null_sentinel = false;
                dst.indexed_row_ids.Allocate(total_n * sizeof(int32_t), device_id);
                uint64_t off = 0ULL;
                for (size_t i = 0u; i < ne.size(); ++i) {
                    dst.has_nulls = dst.has_nulls || ne[i].columns[c].has_nulls;
                    DeviceBuffer ar;
                    const void *sp = ne[i].columns[c].IsIndexedStoreRef()
                                         ? ne[i].columns[c].indexed_row_ids.Data()
                                         : (ar = MakeArangeI32OnGpu(0LL, ne[i].row_count, device_id), ar.Data());
                    CheckPrimStatus(DeviceMemcpyD2D(papi, dst.indexed_row_ids.As<int32_t>() + off,
                                                    sp, ne[i].row_count * sizeof(int32_t), device_id),
                                    "ConcatDeviceTablesOnGpu:idx_d2d");
                    off += ne[i].row_count;
                    ne[i].columns[c] = DeviceColumn();
                }
                out.columns.push_back(std::move(dst));
            } else if (all_tdict) {
                DeviceColumn dst; dst.logical_type = output_types[c]; dst.dtype = TENZZA_DTYPE_VARCHAR;
                dst.row_count = total_n; dst.byte_count = c0.byte_count; dst.device_id = device_id;
                dst.storage_kind = TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT;
                dst.data = c0.data.Share(); dst.offsets = c0.offsets.Share(); dst.lengths = c0.lengths.Share();
                dst.dict_valid_bits = c0.dict_valid_bits.Share(); dst.dict_cardinality = c0.dict_cardinality;
                dst.dict_is_canonical = false; dst.dict_is_sorted_lex = false;
                dst.has_nulls = !dst.dict_valid_bits.Empty();
                dst.dict_codes.Allocate(total_n * sizeof(uint32_t), device_id);
                uint64_t off = 0ULL;
                for (size_t i = 0u; i < ne.size(); ++i) {
                    dst.has_nulls = dst.has_nulls || ne[i].columns[c].has_nulls;
                    CheckPrimStatus(DeviceMemcpyD2D(papi, dst.dict_codes.As<uint32_t>() + off,
                                                    ne[i].columns[c].dict_codes.Data(),
                                                    ne[i].row_count * sizeof(uint32_t), device_id),
                                    "ConcatDeviceTablesOnGpu:tdict_d2d");
                    off += ne[i].row_count;
                    ne[i].columns[c] = DeviceColumn();
                }
                out.columns.push_back(std::move(dst));
            } else if (all_fnn) {
                const uint64_t eb = DTypeElementBytes(c0.dtype);
                DeviceColumn dst = AllocateDeviceColumn(output_types[c], c0.dtype, total_n, 0ULL, false, device_id);
                dst.row_count = total_n;
                dst.has_nulls = false;
                uint64_t off = 0ULL;
                for (size_t i = 0u; i < ne.size(); ++i) {
                    CheckPrimStatus(DeviceMemcpyD2D(papi, static_cast<uint8_t *>(dst.data.Data()) + off * eb,
                                                    ne[i].columns[c].data.Data(),
                                                    ne[i].row_count * eb, device_id),
                                    "ConcatDeviceTablesOnGpu:flat_d2d");
                    off += ne[i].row_count;
                    ne[i].columns[c] = DeviceColumn();
                }
                out.columns.push_back(std::move(dst));
            } else {
                std::vector<DeviceTable> cur;
                cur.reserve(ne.size());
                const vector<LogicalType> st(1u, output_types[c]);
                const vector<ColumnBinding> sb(1u, ColumnBinding(0, 0));
                for (size_t i = 0u; i < ne.size(); ++i) {
                    DeviceTable t;
                    t.row_count = ne[i].row_count;
                    t.device_id = device_id;
                    t.columns.push_back(std::move(ne[i].columns[c]));
                    cur.push_back(std::move(t));
                }
                out.columns.push_back(std::move(pairwise_concat(cur, st, sb).columns[0]));
            }
        }
        return out;
    }
    return pairwise_concat(ne, output_types, output_bindings);
}

} // namespace table_concat_bridge
} // namespace tenzza
} // namespace duckdb
