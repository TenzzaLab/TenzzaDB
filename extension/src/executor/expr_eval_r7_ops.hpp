// SPDX-License-Identifier: Apache-2.0
// R7 Zero-Host-Scalar GPU Executor Helpers (Part 1):
//   - Unified dynamic op runner with h_sep payload, filter bitmask, & FSST flat retry
//   - Masked 2-pass Unicode CASE (LOWER/UPPER)
//   - Unified CAST / TRY_CAST(VARCHAR AS T) incl. HUGEINT, DECIMAL128, TIMESTAMPTZ
//   - Full-Unicode Grapheme ops (length/left/right/substring_grapheme)
//   - Native GPU __internal_decompress_string
//   - Bare string_split fusions (extract / length / contains) with zero LIST materialization
//   - General 1..32-arg multi-type HASH, SHA256, MD5_NUMBER, HEX/UNHEX/BASE64/BIN/URL/ENCODE/DECODE/BLOB
//   - GLOB (~~~), SIMILAR TO, GREATEST/LEAST on VARCHAR & INT128, PARSE_*, STRIP_ACCENTS, STRPTIME, dynamic CONCAT_WS
// Strict -std=c++11 compliant.
#pragma once

#include "abi/column_bridge.hpp"
#include "abi/primitives_loader.hpp"
#include "abi/string_expr_loader.hpp"
#include "executor/expr_eval.hpp"
#include "executor/expr_eval_ext.hpp"
#include "executor/expr_eval_internal.hpp"
#include "planner/column_type.hpp"
#include "planner/func_alias_canonical.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/exception/conversion_exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/decimal.hpp"
#include "duckdb/common/types/string_type.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/execution/expression_executor.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace duckdb {
namespace tenzza {
namespace r7_ops {

using namespace expr_eval_detail;

struct ScopedR7RawViewGuard {
    TenzzaColumnView view;
    int32_t device_id;

    explicit ScopedR7RawViewGuard(int32_t dev_id) : device_id(dev_id) {
        std::memset(&view, 0, sizeof(view));
    }

    ~ScopedR7RawViewGuard() {
        const PrimitivesApiTable &papi = GetPrimitivesApi();
        if (papi.device_free == nullptr) return;
        void *ptrs[4] = {view.d_data, view.d_offs, view.d_lens, view.d_valid_bits};
        for (int i = 0; i < 4; ++i) {
            if (ptrs[i] == nullptr) continue;
            bool dup = false;
            for (int j = 0; j < i; ++j) {
                if (ptrs[j] == ptrs[i]) { dup = true; break; }
            }
            if (!dup) (void)papi.device_free(ptrs[i], device_id);
        }
        view.d_data = nullptr;
        view.d_offs = nullptr;
        view.d_lens = nullptr;
        view.d_valid_bits = nullptr;
    }

private:
    ScopedR7RawViewGuard(const ScopedR7RawViewGuard &);
    ScopedR7RawViewGuard &operator=(const ScopedR7RawViewGuard &);
};

inline DeviceColumn AdoptR7RawViewToColumn(ScopedR7RawViewGuard &raw_guard,
                                           const LogicalType &out_ltype, TenzzaDType out_dtype,
                                           int32_t device_id) {
    TenzzaColumnView &raw_view = raw_guard.view;
    const uint64_t rows = raw_view.row_count;
    if (rows == 0ULL) {
        return AllocateDeviceColumn(out_ltype, out_dtype, 0ULL, 0ULL, true, device_id);
    }
    DeviceColumn dst;
    dst.logical_type = out_ltype;
    dst.dtype = out_dtype;
    dst.row_count = rows;
    dst.byte_count = (out_dtype == TENZZA_DTYPE_VARCHAR) ? raw_view.byte_count : 0ULL;
    dst.has_nulls = (raw_view.has_nulls != 0u && raw_view.d_valid_bits != nullptr);
    dst.device_id = device_id;
    dst.storage_kind = TENZZA_STORAGE_FLAT;

    void *p_data = raw_view.d_data;
    void *p_offs = raw_view.d_offs;
    void *p_lens = raw_view.d_lens;
    void *p_valid = raw_view.d_valid_bits;
    raw_view.d_data = nullptr;
    raw_view.d_offs = nullptr;
    raw_view.d_lens = nullptr;
    raw_view.d_valid_bits = nullptr;

    if (out_dtype == TENZZA_DTYPE_VARCHAR) {
        const uint64_t data_bytes = (raw_view.byte_count > 0ULL) ? raw_view.byte_count : 16ULL;
        if (p_data != nullptr) {
            dst.data = DeviceBuffer::Adopt(p_data, data_bytes, device_id);
        } else {
            dst.data.Allocate(16ULL, device_id);
        }
        if (p_offs != nullptr) {
            dst.offsets = DeviceBuffer::Adopt(p_offs, (rows + 1ULL) * sizeof(uint32_t), device_id);
        }
        if (p_lens != nullptr) {
            dst.lengths = DeviceBuffer::Adopt(p_lens, rows * sizeof(uint32_t), device_id);
        } else {
            EnsureVarcharLengthsOnGpu(dst, device_id);
        }
    } else {
        const uint64_t elem_bytes = DTypeElementBytes(out_dtype);
        if (p_data != nullptr) {
            dst.data = DeviceBuffer::Adopt(p_data, rows * elem_bytes, device_id);
        } else {
            dst.data.Allocate(rows * elem_bytes, device_id);
        }
        if (p_offs != nullptr) (void)DeviceBuffer::Adopt(p_offs, 0ULL, device_id);
        if (p_lens != nullptr) (void)DeviceBuffer::Adopt(p_lens, 0ULL, device_id);
    }
    if (p_valid != nullptr) {
        if (dst.has_nulls) {
            dst.valid_bits = DeviceBuffer::Adopt(
                p_valid, BitmaskWordCount(rows) * sizeof(uint64_t), device_id);
        } else {
            (void)DeviceBuffer::Adopt(p_valid, 0ULL, device_id);
        }
    }
    return dst;
}

inline void MapR7InvalidArgOrThrow(int32_t rc, const TenzzaColumnView &view) {
    if (rc == TENZZA_STRING_ERR_INVALID_ARG) {
        if (view.has_nulls == 7u) {
            throw ConversionException("Value cannot be converted to the requested SQL type");
        }
        if (view.has_nulls == 6u) {
            throw ConversionException(
                "Failure in decode: could not convert blob to UTF8 string, the blob contained invalid UTF8 characters");
        }
        if (view.has_nulls == 5u) {
            throw InvalidInputException(
                "Failed to decode string using URL decoding - decoded value is invalid UTF8");
        }
        if (view.has_nulls == 4u) {
            throw SyntaxException("Invalid pattern syntax in GPU scalar function");
        }
        if (view.has_nulls == 3u) {
            throw InvalidInputException("Invalid input argument in GPU scalar function");
        }
        if (view.has_nulls == 2u) {
            throw OutOfRangeException("Scalar argument out of range");
        }
    }
}

inline bool TryExtractConstVarcharR7(ClientContext &client, const Expression &expr,
                                     bool &is_null, std::string &out_str) {
    if (TryExtractConstString(expr, is_null, out_str)) return true;
    if (expr.return_type.id() != LogicalTypeId::VARCHAR || !expr.IsFoldable() ||
        expr.IsVolatile() || expr.HasSubquery() || expr.HasParameter()) {
        return false;
    }
    Value v;
    if (!ExpressionExecutor::TryEvaluateScalar(client, expr, v)) return false;
    if (v.IsNull()) {
        is_null = true;
        out_str.clear();
        return true;
    }
    is_null = false;
    out_str = StringValue::Get(v);
    return true;
}

inline bool TryQueryFixedSessionTz(ClientContext &client, int32_t &offset_min_out,
                                   uint8_t &tz_id_out, std::string &tz_name_out) {
    offset_min_out = 0;
    tz_id_out = 0u;
    tz_name_out.clear();
    Value tz_val;
    if (!client.TryGetCurrentSetting("TimeZone", tz_val) || tz_val.IsNull()) {
        tz_name_out = "UTC";
        tz_id_out = 1u;
        return true;
    }
    tz_name_out = tz_val.ToString();
    return TryResolveFixedTzName(tz_name_out, offset_min_out, tz_id_out);
}

inline bool TryRunR7DynOpOnGpu(ExecRuntimeState &state, const DeviceTable &input, uint8_t mode,
                               const std::vector<const DeviceColumn *> &arg_cols,
                               const char *h_sep_or_null, uint32_t sep_len,
                               const LogicalType &out_ltype, TenzzaDType out_dtype,
                               const char *variant_tag, DeviceColumn &out_col,
                               bool allow_store_ref_retry = true,
                               uint64_t dst_reserved_m2_init = 0ULL) {
    const StringExprEngineApiTable &sapi = GetStringExprEngineApi();
    if (!sapi.library_loaded || sapi.string_concat == nullptr) return false;
    if (input.row_count == 0ULL) {
        out_col = AllocateDeviceColumn(out_ltype, out_dtype, 0ULL, 0ULL, true, state.device_id);
        return true;
    }

    auto invoke = [&](bool force_flat_varchar, int32_t &rc_out,
                      ScopedR7RawViewGuard &guard_out) -> void {
        guard_out.view._reserved_m2 = dst_reserved_m2_init;
        std::vector<DeviceColumn> mat_holders;
        mat_holders.reserve(arg_cols.size());
        std::vector<TenzzaColumnView> views;
        views.reserve(arg_cols.size() + 1u);
        for (size_t i = 0u; i < arg_cols.size(); ++i) {
            const DeviceColumn *col = arg_cols[i];
            if (col == nullptr) {
                TenzzaColumnView nv;
                std::memset(&nv, 0, sizeof(nv));
                nv.dtype = TENZZA_DTYPE_VARCHAR;
                nv.storage_kind = TENZZA_STORAGE_FLAT;
                nv.row_count = 1ULL;
                nv.has_nulls = 1u;
                views.push_back(nv);
                continue;
            }
            const bool need_flat =
                (col->dtype != TENZZA_DTYPE_VARCHAR && col->IsStoreRef()) ||
                col->IsIndexedStoreRef() ||
                (force_flat_varchar && col->dtype == TENZZA_DTYPE_VARCHAR &&
                 (col->IsStoreRef() || col->IsTransientDict()));
            if (need_flat) {
                mat_holders.push_back(MaterializeStoreRefToFlatOnGpu(*col, state.device_id));
                col = &mat_holders.back();
            }
            views.push_back(col->MakeView());
        }
        const bool use_mask = input.has_filter_bitmask && !input.filter_bitmask.Empty();
        if (use_mask) {
            TenzzaColumnView mv;
            std::memset(&mv, 0, sizeof(mv));
            mv.dtype = TENZZA_DTYPE_BOOL;
            mv.storage_kind = TENZZA_STORAGE_FLAT;
            mv.row_count = input.row_count;
            mv.has_nulls = 1u;
            mv.d_valid_bits = input.filter_bitmask.As<uint64_t>();
            views.push_back(mv);
        }
        rc_out = sapi.string_concat(views.data(), static_cast<uint32_t>(views.size()), mode,
                                    h_sep_or_null, sep_len, use_mask ? 1u : 0u, &guard_out.view,
                                    state.device_id);
    };

    ScopedR7RawViewGuard raw_guard(state.device_id);
    int32_t rc = TENZZA_STRING_OK;
    invoke(false, rc, raw_guard);
    if (allow_store_ref_retry && rc == TENZZA_STRING_ERR_UNSUPPORTED_OP) {
        bool any_compressed_str = false;
        for (size_t i = 0u; i < arg_cols.size(); ++i) {
            if (arg_cols[i] != nullptr && arg_cols[i]->dtype == TENZZA_DTYPE_VARCHAR &&
                (arg_cols[i]->IsStoreRef() || arg_cols[i]->IsTransientDict())) {
                any_compressed_str = true;
                break;
            }
        }
        if (any_compressed_str) {
            ScopedR7RawViewGuard retry_guard(state.device_id);
            invoke(true, rc, retry_guard);
            if (rc == TENZZA_STRING_OK) {
                out_col = AdoptR7RawViewToColumn(retry_guard, out_ltype, out_dtype,
                                                 state.device_id);
                state.RecordVariant(variant_tag, "string_dynamic");
                state.RecordKernelLaunch(1ULL);
                return true;
            }
            MapR7InvalidArgOrThrow(rc, retry_guard.view);
            if (rc == TENZZA_STRING_ERR_UNSUPPORTED_OP) return false;
            if (rc == TENZZA_STRING_ERR_BUFFER_TOO_SMALL) {
                throw FlatVarcharOverflowException(
                    "NATIVE_PLAN_UNAVAILABLE: r7 dynamic op output exceeds 32-bit offset limit");
            }
            MapStringEngineStatusToDuckDBException(rc, variant_tag);
        }
    }
    MapR7InvalidArgOrThrow(rc, raw_guard.view);
    if (rc == TENZZA_STRING_ERR_UNSUPPORTED_OP) return false;
    if (rc == TENZZA_STRING_ERR_BUFFER_TOO_SMALL) {
        throw FlatVarcharOverflowException(
            "NATIVE_PLAN_UNAVAILABLE: r7 dynamic op output exceeds 32-bit offset limit");
    }
    if (rc != TENZZA_STRING_OK) {
        MapStringEngineStatusToDuckDBException(rc, variant_tag);
    }
    out_col = AdoptR7RawViewToColumn(raw_guard, out_ltype, out_dtype, state.device_id);
    state.RecordVariant(variant_tag, "string_dynamic");
    state.RecordKernelLaunch(1ULL);
    return true;
}

// ---------------------------------------------------------------------------
// 1. Masked 2-pass Unicode Case (LOWER / UPPER) with filter bitmask & invalid UTF-8 passthrough
// ---------------------------------------------------------------------------

inline bool TryEvalUnicodeCase2PassMaskedOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                               const DeviceColumn &src_col, bool to_upper,
                                               const LogicalType &out_ltype,
                                               DeviceColumn &out_col) {
    TenzzaStringUnicodeCase2PassAccessorFn fn = GetStringUnicodeCase2PassFn();
    if (fn == nullptr || src_col.dtype != TENZZA_DTYPE_VARCHAR) return false;
    if (src_col.row_count == 0ULL) {
        out_col = AllocateDeviceColumn(out_ltype, TENZZA_DTYPE_VARCHAR, 0ULL, 0ULL, true,
                                       state.device_id);
        return true;
    }
    const DeviceColumn *eff_src = &src_col;
    DeviceColumn flat_holder;
    if (src_col.IsIndexedStoreRef() || src_col.IsTransientDict()) {
        flat_holder = MaterializeStoreRefToFlatOnGpu(src_col, state.device_id);
        eff_src = &flat_holder;
    }
    TenzzaColumnView src_view = eff_src->MakeView();
    if (input.has_filter_bitmask && !input.filter_bitmask.Empty() &&
        input.row_count == eff_src->row_count) {
        src_view._reserved_m2 =
            reinterpret_cast<uint64_t>(input.filter_bitmask.As<uint64_t>());
    }
    ScopedR7RawViewGuard raw_guard(state.device_id);
    int32_t rc = fn(&src_view, to_upper ? 1u : 0u, &raw_guard.view, state.device_id);
    if (rc == TENZZA_STRING_ERR_UNSUPPORTED_OP && eff_src->IsStoreRef()) {
        flat_holder = MaterializeStoreRefToFlatOnGpu(*eff_src, state.device_id);
        src_view = flat_holder.MakeView();
        if (input.has_filter_bitmask && !input.filter_bitmask.Empty() &&
            input.row_count == flat_holder.row_count) {
            src_view._reserved_m2 =
                reinterpret_cast<uint64_t>(input.filter_bitmask.As<uint64_t>());
        }
        ScopedR7RawViewGuard retry_guard(state.device_id);
        rc = fn(&src_view, to_upper ? 1u : 0u, &retry_guard.view, state.device_id);
        if (rc == TENZZA_STRING_OK) {
            out_col = AdoptR7RawViewToColumn(retry_guard, out_ltype, TENZZA_DTYPE_VARCHAR,
                                             state.device_id);
            state.RecordVariant("str.unicode_case_2pass", "string_unicode_case");
            state.RecordKernelLaunch(2ULL);
            return true;
        }
        return false;
    }
    if (rc == TENZZA_STRING_ERR_UNSUPPORTED_OP) return false;
    if (rc == TENZZA_STRING_ERR_BUFFER_TOO_SMALL) {
        throw FlatVarcharOverflowException(
            "NATIVE_PLAN_UNAVAILABLE: unicode_case_2pass output exceeds 32-bit offset limit");
    }
    if (rc != TENZZA_STRING_OK) {
        MapStringEngineStatusToDuckDBException(rc, "tenzza_string_unicode_case_2pass");
    }
    out_col = AdoptR7RawViewToColumn(raw_guard, out_ltype, TENZZA_DTYPE_VARCHAR, state.device_id);
    state.RecordVariant("str.unicode_case_2pass", "string_unicode_case");
    state.RecordKernelLaunch(2ULL);
    return true;
}

// ---------------------------------------------------------------------------
// 2. Unified CAST / TRY_CAST(VARCHAR AS T) incl. HUGEINT, DECIMAL128, TIMESTAMPTZ
// ---------------------------------------------------------------------------

inline bool TryEvalCastOrTryCastVarcharOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                             const DeviceColumn &src_col,
                                             const LogicalType &target_type, bool try_cast,
                                             DeviceColumn &out_col) {
    CheckNonBinaryCollationInTypeOrThrow(src_col.logical_type);
    CheckNonBinaryCollationInTypeOrThrow(target_type);
    if (src_col.dtype != TENZZA_DTYPE_VARCHAR) return false;
    if (target_type.id() == LogicalTypeId::VARCHAR) {
        out_col = ShareColumn(src_col);
        out_col.logical_type = target_type;
        return true;
    }
    const StringExprEngineApiTable &api = GetStringExprEngineApi();
    if (!api.library_loaded || api.expr_eval_try_cast_varchar == nullptr) return false;

    int32_t kind = 0;
    TenzzaDType phys_dt = TENZZA_DTYPE_I64;
    int32_t dec_w = 0;
    int32_t dec_s = 0;
    switch (target_type.id()) {
    case LogicalTypeId::TINYINT:   kind = TENZZA_TRYCAST_I8; phys_dt = TENZZA_DTYPE_I8; break;
    case LogicalTypeId::SMALLINT:  kind = TENZZA_TRYCAST_I16; phys_dt = TENZZA_DTYPE_I16; break;
    case LogicalTypeId::INTEGER:   kind = TENZZA_TRYCAST_I32; phys_dt = TENZZA_DTYPE_I32; break;
    case LogicalTypeId::BIGINT:    kind = TENZZA_TRYCAST_I64; phys_dt = TENZZA_DTYPE_I64; break;
    case LogicalTypeId::UTINYINT:  kind = TENZZA_TRYCAST_U8; phys_dt = TENZZA_DTYPE_U8; break;
    case LogicalTypeId::USMALLINT: kind = TENZZA_TRYCAST_U16; phys_dt = TENZZA_DTYPE_U16; break;
    case LogicalTypeId::UINTEGER:  kind = TENZZA_TRYCAST_U32; phys_dt = TENZZA_DTYPE_U32; break;
    case LogicalTypeId::UBIGINT:   kind = TENZZA_TRYCAST_U64; phys_dt = TENZZA_DTYPE_U64; break;
    case LogicalTypeId::FLOAT:     kind = TENZZA_TRYCAST_F32; phys_dt = TENZZA_DTYPE_F32; break;
    case LogicalTypeId::DOUBLE:    kind = TENZZA_TRYCAST_F64; phys_dt = TENZZA_DTYPE_F64; break;
    case LogicalTypeId::BOOLEAN:   kind = TENZZA_TRYCAST_BOOL; phys_dt = TENZZA_DTYPE_BOOL; break;
    case LogicalTypeId::DATE:      kind = TENZZA_TRYCAST_DATE; phys_dt = TENZZA_DTYPE_I32; break;
    case LogicalTypeId::TIMESTAMP: kind = TENZZA_TRYCAST_TIMESTAMP; phys_dt = TENZZA_DTYPE_I64; break;
    case LogicalTypeId::HUGEINT:   kind = 14; phys_dt = TENZZA_DTYPE_I128; break;
    case LogicalTypeId::TIMESTAMP_TZ: {
        int32_t off_min = 0;
        uint8_t tz_id = 0u;
        std::string tz_name;
        if (!TryQueryFixedSessionTz(state.exec_ctx.client, off_min, tz_id, tz_name)) {
            return false;
        }
        const uint16_t enc = EncodeFixedTzOffsetMin(off_min);
        kind = static_cast<int32_t>(TENZZA_TRYCAST_TIMESTAMP) | 0x200;
        phys_dt = TENZZA_DTYPE_I64;
        dec_w = static_cast<int32_t>(enc & 0xFFu);
        dec_s = static_cast<int32_t>((enc >> 8u) & 0xFFu);
        break;
    }
    case LogicalTypeId::DECIMAL: {
        dec_w = static_cast<int32_t>(DecimalType::GetWidth(target_type));
        dec_s = static_cast<int32_t>(DecimalType::GetScale(target_type));
        if (dec_w >= 1 && dec_w <= 18) {
            kind = TENZZA_TRYCAST_DECIMAL64;
            if (!TryMapLogicalTypeToBridgeDType(target_type, phys_dt)) return false;
        } else if (dec_w >= 19 && dec_w <= 38) {
            kind = 14;
            phys_dt = TENZZA_DTYPE_I128;
        } else {
            return false;
        }
        break;
    }
    default:
        return false;
    }

    if (src_col.row_count == 0ULL) {
        out_col = AllocateDeviceColumn(target_type, phys_dt, 0ULL, 0ULL, true, state.device_id);
        return true;
    }

    if (!try_cast) {
        kind |= 0x100;
    }

    const DeviceColumn *eff_src = &src_col;
    DeviceColumn flat_holder;
    if (src_col.IsIndexedStoreRef() || src_col.IsTransientDict()) {
        flat_holder = MaterializeStoreRefToFlatOnGpu(src_col, state.device_id);
        eff_src = &flat_holder;
    }

    for (int attempt = 0; attempt < 2; ++attempt) {
        DeviceColumn dst = AllocateDeviceColumn(target_type, phys_dt, eff_src->row_count, 0ULL,
                                                true, state.device_id);
        TenzzaColumnView src_view = eff_src->MakeView();
        if (input.has_filter_bitmask && !input.filter_bitmask.Empty() &&
            input.row_count == eff_src->row_count) {
            src_view._reserved_m2 =
                reinterpret_cast<uint64_t>(input.filter_bitmask.As<uint64_t>());
        }
        TenzzaColumnView dst_view = dst.MakeMutableView();
        const int32_t rc = api.expr_eval_try_cast_varchar(
            &src_view, kind, dec_w, dec_s, &dst_view, state.device_id);
        if (rc == TENZZA_EXPR_ERR_UNSUPPORTED) {
            // Strict CAST parse failure (bit 0) OR genuinely unsupported syntax (bit 1, e.g. named TZ)
            // -> fall back cleanly without pointless StoreRef flatten retry.
            // Bit 2 (4ULL) signals FSST 192B stack decode overflow -> materialize flat and retry on GPU!
            if ((dst_view._reserved_m2 & 3ULL) != 0ULL) {
                return false;
            }
            if (attempt == 0 && eff_src->IsStoreRef()) {
                flat_holder = MaterializeStoreRefToFlatOnGpu(*eff_src, state.device_id);
                eff_src = &flat_holder;
                continue;
            }
            return false;
        }
        if (rc != TENZZA_EXPR_OK) {
            MapExprEngineStatusToDuckDBException(rc, "tenzza_expr_eval_try_cast_varchar");
        }
        dst.row_count = dst_view.row_count;
        dst.has_nulls = (dst_view.has_nulls != 0u);
        state.RecordVariant(try_cast ? "expr.try_cast_varchar" : "expr.cast_varchar",
                            "expr_try_cast_varchar");
        state.RecordKernelLaunch(1ULL);
        out_col = std::move(dst);
        return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// 3. Full-Unicode Grapheme ops (length_grapheme, left_grapheme, right_grapheme, substring_grapheme)
// ---------------------------------------------------------------------------

inline bool TryEvalGraphemeOpOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                   const BoundFunctionExpression &fn, const std::string &lname,
                                   ExprLoweringSite site, DeviceColumn &out_col) {
    if (lname == "length_grapheme" && fn.children.size() == 1u && fn.children[0] &&
        fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
        fn.return_type.IsIntegral()) {
        CheckNonBinaryCollationInTypeOrThrow(fn.children[0]->return_type);
        DeviceColumn src = EvaluateExprOnGpu(state, input, *fn.children[0], site);
        std::vector<const DeviceColumn *> args(1u, &src);
        DeviceColumn res;
        if (!TryRunR7DynOpOnGpu(state, input,
                                static_cast<uint8_t>(TENZZA_STR_DYN_LENGTH_GRAPHEME), args,
                                nullptr, 0u, LogicalType::BIGINT, TENZZA_DTYPE_I64,
                                "str.length_grapheme", res)) {
            return false;
        }
        out_col = (res.logical_type == fn.return_type)
                      ? std::move(res)
                      : CastColumnOnGpu(state, res, fn.return_type);
        return true;
    }
    if ((lname == "left_grapheme" || lname == "right_grapheme") && fn.children.size() == 2u &&
        fn.children[0] && fn.children[1] &&
        fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
        fn.children[1]->return_type.IsIntegral() &&
        fn.return_type.id() == LogicalTypeId::VARCHAR) {
        CheckNonBinaryCollationInTypeOrThrow(fn.children[0]->return_type);
        CheckNonBinaryCollationInTypeOrThrow(fn.return_type);
        DeviceColumn src = EvaluateExprOnGpu(state, input, *fn.children[0], site);
        DeviceColumn n_col = EvaluateExprOnGpu(state, input, *fn.children[1], site);
        std::vector<const DeviceColumn *> args;
        args.push_back(&src);
        args.push_back(&n_col);
        const uint8_t mode = (lname == "left_grapheme")
                                 ? static_cast<uint8_t>(TENZZA_STR_DYN_LEFT_GRAPHEME)
                                 : static_cast<uint8_t>(TENZZA_STR_DYN_RIGHT_GRAPHEME);
        return TryRunR7DynOpOnGpu(state, input, mode, args, nullptr, 0u, fn.return_type,
                                  TENZZA_DTYPE_VARCHAR, "str.slice_grapheme", out_col);
    }
    if ((lname == "substring_grapheme" || lname == "substr_grapheme") &&
        (fn.children.size() == 2u || fn.children.size() == 3u) &&
        fn.children[0] && fn.children[1] &&
        fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
        fn.children[1]->return_type.IsIntegral() &&
        (fn.children.size() == 2u ||
         (fn.children[2] && fn.children[2]->return_type.IsIntegral())) &&
        fn.return_type.id() == LogicalTypeId::VARCHAR) {
        CheckNonBinaryCollationInTypeOrThrow(fn.children[0]->return_type);
        CheckNonBinaryCollationInTypeOrThrow(fn.return_type);
        DeviceColumn src = EvaluateExprOnGpu(state, input, *fn.children[0], site);
        DeviceColumn a1 = EvaluateExprOnGpu(state, input, *fn.children[1], site);
        DeviceColumn a2;
        std::vector<const DeviceColumn *> args;
        args.push_back(&src);
        args.push_back(&a1);
        if (fn.children.size() == 3u) {
            a2 = EvaluateExprOnGpu(state, input, *fn.children[2], site);
            args.push_back(&a2);
        }
        return TryRunR7DynOpOnGpu(state, input,
                                  static_cast<uint8_t>(TENZZA_STR_DYN_SUBSTRING_GRAPHEME), args,
                                  nullptr, 0u, fn.return_type, TENZZA_DTYPE_VARCHAR,
                                  "str.substring_grapheme", out_col);
    }
    return false;
}

// ---------------------------------------------------------------------------
// 4. Native GPU __internal_decompress_string (Gate 2 q004: 0 host rows)
// ---------------------------------------------------------------------------

inline bool TryEvalDecompressStringOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                         const BoundFunctionExpression &fn,
                                         const std::string &lname, ExprLoweringSite site,
                                         DeviceColumn &out_col) {
    if (lname != "__internal_decompress_string" || fn.children.size() != 1u || !fn.children[0] ||
        fn.return_type.id() != LogicalTypeId::VARCHAR) {
        return false;
    }
    CheckNonBinaryCollationInTypeOrThrow(fn.return_type);
    const LogicalTypeId cid = fn.children[0]->return_type.id();
    if (cid != LogicalTypeId::UTINYINT && cid != LogicalTypeId::USMALLINT &&
        cid != LogicalTypeId::UINTEGER && cid != LogicalTypeId::UBIGINT &&
        cid != LogicalTypeId::HUGEINT && cid != LogicalTypeId::UHUGEINT) {
        return false;
    }
    DeviceColumn src = EvaluateExprOnGpu(state, input, *fn.children[0], site);
    const uint32_t is_biased_u128 = (cid == LogicalTypeId::UHUGEINT) ? 1u : 0u;
    std::vector<const DeviceColumn *> args(1u, &src);
    return TryRunR7DynOpOnGpu(state, input,
                              static_cast<uint8_t>(TENZZA_STR_DYN_DECOMPRESS_STRING), args, nullptr,
                              is_biased_u128, fn.return_type, TENZZA_DTYPE_VARCHAR,
                              "str.decompress_string", out_col);
}

// ---------------------------------------------------------------------------
// 5. Bare string_split Fusions (Zero LIST(VARCHAR) Materialization)
// ---------------------------------------------------------------------------

inline bool MatchStringSplitExprR7(const Expression &expr, const Expression *&src_out,
                                   const Expression *&delim_out) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) return false;
    const BoundFunctionExpression &sp = expr.Cast<BoundFunctionExpression>();
    const std::string spn = CanonicalizeDuckDbFuncName(sp.function.name);
    if ((spn != "string_split" && spn != "str_split" && spn != "string_to_array" &&
         spn != "split") ||
        sp.children.size() != 2u || !sp.children[0] || !sp.children[1] ||
        sp.children[0]->return_type.id() != LogicalTypeId::VARCHAR ||
        sp.children[1]->return_type.id() != LogicalTypeId::VARCHAR) {
        return false;
    }
    if (!StringType::GetCollation(sp.children[0]->return_type).empty() ||
        !StringType::GetCollation(sp.children[1]->return_type).empty()) {
        return false;
    }
    src_out = sp.children[0].get();
    delim_out = sp.children[1].get();
    return true;
}

inline bool TryEvalBareStringSplitFusionOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                              const BoundFunctionExpression &fn,
                                              const std::string &lname, ExprLoweringSite site,
                                              DeviceColumn &out_col) {
    const Expression *sp_src = nullptr;
    const Expression *sp_delim = nullptr;

    // 5a. Bare list_extract / array_extract / list_element(string_split(s, d), idx)
    if ((lname == "list_extract" || lname == "array_extract") && fn.children.size() == 2u &&
        fn.children[0] && fn.children[1] && fn.return_type.id() == LogicalTypeId::VARCHAR &&
        fn.children[1]->return_type.IsIntegral() &&
        MatchStringSplitExprR7(*fn.children[0], sp_src, sp_delim)) {
        CheckNonBinaryCollationInTypeOrThrow(fn.return_type);
        DeviceColumn src = EvaluateExprOnGpu(state, input, *sp_src, site);
        DeviceColumn delim = EvaluateExprOnGpu(state, input, *sp_delim, site);
        DeviceColumn idx = EvaluateExprOnGpu(state, input, *fn.children[1], site);
        std::vector<const DeviceColumn *> args;
        args.push_back(&src);
        args.push_back(&delim);
        args.push_back(&idx);
        return TryRunR7DynOpOnGpu(state, input, static_cast<uint8_t>(TENZZA_STR_DYN_SPLIT_EXTRACT),
                                  args, nullptr, 0u, fn.return_type, TENZZA_DTYPE_VARCHAR,
                                  "str.split_extract", out_col);
    }

    // 5b. length / len / array_length / list_count(string_split(s, d))
    if ((lname == "length" || lname == "array_length" || lname == "list_count") &&
        (fn.children.size() == 1u || fn.children.size() == 2u) && fn.children[0] &&
        fn.return_type.IsIntegral() && MatchStringSplitExprR7(*fn.children[0], sp_src, sp_delim)) {
        if (fn.children.size() == 2u) {
            bool dim_null = false;
            int64_t dim_val = 0LL;
            if (!fn.children[1] || !TryExtractConstInt64Value(*fn.children[1], dim_null, dim_val) ||
                dim_null || dim_val != 1LL) {
                return false;
            }
        }
        DeviceColumn src = EvaluateExprOnGpu(state, input, *sp_src, site);
        DeviceColumn delim = EvaluateExprOnGpu(state, input, *sp_delim, site);
        std::vector<const DeviceColumn *> args;
        args.push_back(&src);
        args.push_back(&delim);
        DeviceColumn res;
        if (!TryRunR7DynOpOnGpu(state, input, static_cast<uint8_t>(TENZZA_STR_DYN_SPLIT_LENGTH),
                                args, nullptr, 0u, LogicalType::BIGINT, TENZZA_DTYPE_I64,
                                "str.split_length", res)) {
            return false;
        }
        out_col = (res.logical_type == fn.return_type)
                      ? std::move(res)
                      : CastColumnOnGpu(state, res, fn.return_type);
        return true;
    }

    // 5c. list_contains / array_contains / list_has(string_split(s, d), needle)
    if ((lname == "list_contains" || lname == "array_contains" || lname == "list_has") &&
        fn.children.size() == 2u && fn.children[0] && fn.children[1] &&
        fn.children[1]->return_type.id() == LogicalTypeId::VARCHAR &&
        fn.return_type.id() == LogicalTypeId::BOOLEAN &&
        MatchStringSplitExprR7(*fn.children[0], sp_src, sp_delim)) {
        CheckNonBinaryCollationInTypeOrThrow(fn.children[1]->return_type);
        DeviceColumn src = EvaluateExprOnGpu(state, input, *sp_src, site);
        DeviceColumn delim = EvaluateExprOnGpu(state, input, *sp_delim, site);
        DeviceColumn needle = EvaluateExprOnGpu(state, input, *fn.children[1], site);
        std::vector<const DeviceColumn *> args;
        args.push_back(&src);
        args.push_back(&delim);
        args.push_back(&needle);
        return TryRunR7DynOpOnGpu(state, input,
                                  static_cast<uint8_t>(TENZZA_STR_DYN_SPLIT_CONTAINS), args,
                                  nullptr, 0u, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL,
                                  "str.split_contains", out_col);
    }

    return false;
}

// ---------------------------------------------------------------------------
// 6. General 1..32-arg Multi-Type HASH(...) Matching DuckDB 1.3.0
// ---------------------------------------------------------------------------

inline bool TryGetHashArgTagR7(const LogicalType &t, uint8_t &tag_out) {
    switch (t.id()) {
    case LogicalTypeId::SQLNULL:
        tag_out = 4u;
        return true;
    case LogicalTypeId::VARCHAR:
        if (!StringType::GetCollation(t).empty()) return false;
        tag_out = 1u;
        return true;
    case LogicalTypeId::BLOB:
        tag_out = 1u;
        return true;
    case LogicalTypeId::UHUGEINT:
        tag_out = 2u;
        return true;
    case LogicalTypeId::INTERVAL:
        tag_out = 3u;
        return true;
    case LogicalTypeId::DECIMAL: {
        const uint8_t w = DecimalType::GetWidth(t);
        if (w <= 4u) tag_out = 5u;
        else if (w <= 9u) tag_out = 6u;
        else tag_out = 0u;
        return true;
    }
    case LogicalTypeId::BOOLEAN:
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::UTINYINT:
    case LogicalTypeId::USMALLINT:
    case LogicalTypeId::UINTEGER:
    case LogicalTypeId::UBIGINT:
    case LogicalTypeId::FLOAT:
    case LogicalTypeId::DOUBLE:
    case LogicalTypeId::DATE:
    case LogicalTypeId::TIME:
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_SEC:
    case LogicalTypeId::TIMESTAMP_MS:
    case LogicalTypeId::TIMESTAMP_NS:
    case LogicalTypeId::TIMESTAMP_TZ:
    case LogicalTypeId::HUGEINT:
    case LogicalTypeId::UUID:
        tag_out = 0u;
        return true;
    default:
        return false;
    }
}

inline bool TryEvalGeneralHashOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                    const BoundFunctionExpression &fn, const std::string &lname,
                                    ExprLoweringSite site, DeviceColumn &out_col) {
    if (lname != "hash" || fn.children.empty() || fn.children.size() > 32u ||
        fn.return_type.id() != LogicalTypeId::UBIGINT) {
        return false;
    }
    char tags[32];
    for (size_t i = 0u; i < fn.children.size(); ++i) {
        if (!fn.children[i]) return false;
        uint8_t tag = 0u;
        if (!TryGetHashArgTagR7(fn.children[i]->return_type, tag)) return false;
        tags[i] = static_cast<char>(tag);
    }
    std::vector<DeviceColumn> owned;
    owned.reserve(fn.children.size());
    std::vector<const DeviceColumn *> args;
    args.reserve(fn.children.size());
    for (size_t i = 0u; i < fn.children.size(); ++i) {
        if (fn.children[i]->return_type.id() == LogicalTypeId::SQLNULL) {
            args.push_back(nullptr);
        } else {
            owned.push_back(EvaluateExprOnGpu(state, input, *fn.children[i], site));
            args.push_back(&owned.back());
        }
    }
    // If all args are SQLNULL, ensure at least one 1-row column exists or directly return constant!
    bool all_sqlnull = true;
    for (size_t i = 0u; i < args.size(); ++i) {
        if (args[i] != nullptr) { all_sqlnull = false; break; }
    }
    if (all_sqlnull) {
        uint64_t h = 0xbf58476d1ce4e5b9ULL;
        for (size_t i = 1u; i < args.size(); ++i) {
            h ^= h >> 32u;
            h *= 0xd6e8feb86659fd93ULL;
            h ^= 0xbf58476d1ce4e5b9ULL;
        }
        out_col = MakeConstantColumnOnGpu(Value::UBIGINT(h), fn.return_type, input.row_count,
                                          state.device_id);
        return true;
    }
    return TryRunR7DynOpOnGpu(state, input, static_cast<uint8_t>(TENZZA_STR_DYN_HASH_MULTI), args,
                              tags, static_cast<uint32_t>(fn.children.size()), fn.return_type,
                              TENZZA_DTYPE_U64, "expr.hash_multi", out_col);
}

// ---------------------------------------------------------------------------
// 7. BLOB, MD5/MD5_NUMBER, SHA256, HEX/UNHEX, BASE64, BIN, URL_ENCODE/DECODE, ENCODE/DECODE
// ---------------------------------------------------------------------------

inline bool IsIntOrHugeIntLogicalTypeR7(LogicalTypeId id) {
    switch (id) {
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::UTINYINT:
    case LogicalTypeId::USMALLINT:
    case LogicalTypeId::UINTEGER:
    case LogicalTypeId::UBIGINT:
    case LogicalTypeId::HUGEINT:
    case LogicalTypeId::UHUGEINT:
        return true;
    default:
        return false;
    }
}

inline bool TryEvalBlobHashEncodeOpOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                         const BoundFunctionExpression &fn,
                                         const std::string &lname, ExprLoweringSite site,
                                         DeviceColumn &out_col) {
    if (fn.children.size() != 1u || !fn.children[0]) return false;
    const LogicalType &ct = fn.children[0]->return_type;
    const LogicalTypeId cid = ct.id();
    const LogicalTypeId rid = fn.return_type.id();

    if (cid == LogicalTypeId::VARCHAR) {
        CheckNonBinaryCollationInTypeOrThrow(ct);
    }
    if (rid == LogicalTypeId::VARCHAR) {
        CheckNonBinaryCollationInTypeOrThrow(fn.return_type);
    }

    // BIT_LENGTH(VARCHAR | BLOB) -> 8 * octet_length
    if (lname == "bit_length" && (cid == LogicalTypeId::VARCHAR || cid == LogicalTypeId::BLOB) &&
        fn.return_type.IsIntegral()) {
        DeviceColumn src = EvaluateExprOnGpu(state, input, *fn.children[0], site);
        LoweredStringOp sop;
        sop.op_kind = TENZZA_STR_OP_STRLEN_BYTES;
        DeviceColumn blen = EvaluateStringOpOnGpu(state, sop, src);
        DeviceColumn c8 = MakeConstantColumnOnGpu(Value::BIGINT(8LL), LogicalType::BIGINT,
                                                  blen.row_count, state.device_id);
        DeviceColumn bits = EvalBinaryVmOp(state, TENZZA_EOP_MULTIPLY, blen, c8,
                                           LogicalType::BIGINT, TENZZA_DTYPE_I64);
        out_col = (bits.logical_type == fn.return_type)
                      ? std::move(bits)
                      : CastColumnOnGpu(state, bits, fn.return_type);
        return true;
    }

    // ENCODE(VARCHAR) -> BLOB (zero-copy logical type retag)
    if (lname == "encode" && cid == LogicalTypeId::VARCHAR && rid == LogicalTypeId::BLOB) {
        DeviceColumn src = EvaluateExprOnGpu(state, input, *fn.children[0], site);
        if (src.IsStoreRef() || src.IsTransientDict()) {
            EnsureFlatOnGpu(src, state.device_id);
        }
        out_col = std::move(src);
        out_col.logical_type = fn.return_type;
        return true;
    }

    // DECODE(BLOB) -> VARCHAR (UTF-8 validation + copy)
    if (lname == "decode" && cid == LogicalTypeId::BLOB && rid == LogicalTypeId::VARCHAR) {
        DeviceColumn src = EvaluateExprOnGpu(state, input, *fn.children[0], site);
        std::vector<const DeviceColumn *> args(1u, &src);
        return TryRunR7DynOpOnGpu(state, input, static_cast<uint8_t>(TENZZA_STR_DYN_DECODE_UTF8),
                                  args, nullptr, 0u, fn.return_type, TENZZA_DTYPE_VARCHAR,
                                  "str.decode_utf8", out_col);
    }

    // MD5(VARCHAR | BLOB) -> VARCHAR
    if (lname == "md5" && (cid == LogicalTypeId::VARCHAR || cid == LogicalTypeId::BLOB) &&
        rid == LogicalTypeId::VARCHAR) {
        DeviceColumn src = EvaluateExprOnGpu(state, input, *fn.children[0], site);
        std::vector<const DeviceColumn *> args(1u, &src);
        return TryRunR7DynOpOnGpu(state, input, static_cast<uint8_t>(TENZZA_STR_DYN_MD5), args,
                                  nullptr, 0u, fn.return_type, TENZZA_DTYPE_VARCHAR,
                                  "str.md5", out_col);
    }

    // MD5_NUMBER / MD5_NUMBER_LOWER / MD5_NUMBER_UPPER (VARCHAR | BLOB)
    if ((lname == "md5_number" || lname == "md5_number_lower" || lname == "md5_number_upper") &&
        (cid == LogicalTypeId::VARCHAR || cid == LogicalTypeId::BLOB)) {
        const uint32_t sub = (lname == "md5_number")
                                 ? 0u
                                 : ((lname == "md5_number_lower") ? 1u : 2u);
        const TenzzaDType odt = (sub == 0u) ? TENZZA_DTYPE_I128 : TENZZA_DTYPE_U64;
        if ((sub == 0u && rid != LogicalTypeId::UHUGEINT) ||
            (sub != 0u && rid != LogicalTypeId::UBIGINT)) {
            return false;
        }
        DeviceColumn src = EvaluateExprOnGpu(state, input, *fn.children[0], site);
        std::vector<const DeviceColumn *> args(1u, &src);
        return TryRunR7DynOpOnGpu(state, input, static_cast<uint8_t>(TENZZA_STR_DYN_MD5_NUMBER),
                                  args, nullptr, sub, fn.return_type, odt, "str.md5_number",
                                  out_col);
    }

    // SHA256(VARCHAR | BLOB) -> VARCHAR
    if (lname == "sha256" && (cid == LogicalTypeId::VARCHAR || cid == LogicalTypeId::BLOB) &&
        rid == LogicalTypeId::VARCHAR) {
        DeviceColumn src = EvaluateExprOnGpu(state, input, *fn.children[0], site);
        std::vector<const DeviceColumn *> args(1u, &src);
        return TryRunR7DynOpOnGpu(state, input, static_cast<uint8_t>(TENZZA_STR_DYN_SHA256), args,
                                  nullptr, 0u, fn.return_type, TENZZA_DTYPE_VARCHAR,
                                  "str.sha256", out_col);
    }

    // HEX(VARCHAR | BLOB) or HEX/TO_HEX(INT) -> VARCHAR
    if ((lname == "hex" || lname == "to_hex") && rid == LogicalTypeId::VARCHAR) {
        if (cid == LogicalTypeId::VARCHAR || cid == LogicalTypeId::BLOB) {
            DeviceColumn src = EvaluateExprOnGpu(state, input, *fn.children[0], site);
            std::vector<const DeviceColumn *> args(1u, &src);
            return TryRunR7DynOpOnGpu(state, input, static_cast<uint8_t>(TENZZA_STR_DYN_HEX), args,
                                      nullptr, 0u, fn.return_type, TENZZA_DTYPE_VARCHAR,
                                      "str.hex", out_col);
        }
        if (IsIntOrHugeIntLogicalTypeR7(cid)) {
            DeviceColumn src = EvaluateExprOnGpu(state, input, *fn.children[0], site);
            std::vector<const DeviceColumn *> args(1u, &src);
            const uint32_t int_flag = (cid == LogicalTypeId::UHUGEINT) ? 2u : 1u;
            return TryRunR7DynOpOnGpu(state, input, static_cast<uint8_t>(TENZZA_STR_DYN_HEX), args,
                                      nullptr, int_flag, fn.return_type, TENZZA_DTYPE_VARCHAR,
                                      "str.to_hex", out_col);
        }
    }

    // FROM_HEX / UNHEX(VARCHAR) -> BLOB
    if (lname == "from_hex" && cid == LogicalTypeId::VARCHAR && rid == LogicalTypeId::BLOB) {
        DeviceColumn src = EvaluateExprOnGpu(state, input, *fn.children[0], site);
        std::vector<const DeviceColumn *> args(1u, &src);
        return TryRunR7DynOpOnGpu(state, input, static_cast<uint8_t>(TENZZA_STR_DYN_UNHEX), args,
                                  nullptr, 0u, fn.return_type, TENZZA_DTYPE_VARCHAR,
                                  "str.from_hex", out_col);
    }

    // BASE64 / TO_BASE64(BLOB) -> VARCHAR
    if (lname == "base64" && (cid == LogicalTypeId::BLOB || cid == LogicalTypeId::VARCHAR) &&
        rid == LogicalTypeId::VARCHAR) {
        DeviceColumn src = EvaluateExprOnGpu(state, input, *fn.children[0], site);
        std::vector<const DeviceColumn *> args(1u, &src);
        return TryRunR7DynOpOnGpu(state, input, static_cast<uint8_t>(TENZZA_STR_DYN_BASE64_ENC),
                                  args, nullptr, 0u, fn.return_type, TENZZA_DTYPE_VARCHAR,
                                  "str.base64", out_col);
    }

    // FROM_BASE64(VARCHAR) -> BLOB
    if (lname == "from_base64" && cid == LogicalTypeId::VARCHAR && rid == LogicalTypeId::BLOB) {
        DeviceColumn src = EvaluateExprOnGpu(state, input, *fn.children[0], site);
        std::vector<const DeviceColumn *> args(1u, &src);
        return TryRunR7DynOpOnGpu(state, input, static_cast<uint8_t>(TENZZA_STR_DYN_BASE64_DEC),
                                  args, nullptr, 0u, fn.return_type, TENZZA_DTYPE_VARCHAR,
                                  "str.from_base64", out_col);
    }

    // BIN / TO_BINARY(INT) -> VARCHAR
    if (lname == "bin" && IsIntOrHugeIntLogicalTypeR7(cid) && rid == LogicalTypeId::VARCHAR) {
        DeviceColumn src = EvaluateExprOnGpu(state, input, *fn.children[0], site);
        std::vector<const DeviceColumn *> args(1u, &src);
        const uint32_t int_flag = (cid == LogicalTypeId::UHUGEINT) ? 2u : 1u;
        return TryRunR7DynOpOnGpu(state, input, static_cast<uint8_t>(TENZZA_STR_DYN_BIN), args,
                                  nullptr, int_flag, fn.return_type, TENZZA_DTYPE_VARCHAR,
                                  "str.bin", out_col);
    }

    // URL_ENCODE / URL_DECODE(VARCHAR) -> VARCHAR
    if ((lname == "url_encode" || lname == "url_decode") && cid == LogicalTypeId::VARCHAR &&
        rid == LogicalTypeId::VARCHAR) {
        DeviceColumn src = EvaluateExprOnGpu(state, input, *fn.children[0], site);
        std::vector<const DeviceColumn *> args(1u, &src);
        const uint8_t mode = (lname == "url_encode")
                                 ? static_cast<uint8_t>(TENZZA_STR_DYN_URL_ENCODE)
                                 : static_cast<uint8_t>(TENZZA_STR_DYN_URL_DECODE);
        return TryRunR7DynOpOnGpu(state, input, mode, args, nullptr, 0u, fn.return_type,
                                  TENZZA_DTYPE_VARCHAR, "str.url_codec", out_col);
    }

    return false;
}

// ---------------------------------------------------------------------------
// 8. GLOB (~~~ / !~~~) & SIMILAR TO / NOT SIMILAR TO
// ---------------------------------------------------------------------------

inline bool ConvertSqlSimilarToRe2R7(const std::string &pat, std::string &re2_out) {
    re2_out.clear();
    re2_out.reserve(pat.size() * 2u);
    bool in_class = false;
    size_t class_content_len = 0u;
    bool class_saw_caret = false;
    for (size_t i = 0u; i < pat.size(); ++i) {
        const char c = pat[i];
        if (c == '\\') {
            if (i + 1u >= pat.size()) return false;
            re2_out.push_back('\\');
            re2_out.push_back(pat[++i]);
            if (in_class) ++class_content_len;
            continue;
        }
        if (in_class) {
            if (c == ']' && class_content_len > 0u) {
                in_class = false;
            } else if (c == '^' && class_content_len == 0u && !class_saw_caret) {
                class_saw_caret = true;
            } else {
                ++class_content_len;
            }
            re2_out.push_back(c);
            continue;
        }
        if (c == '[') {
            in_class = true;
            class_content_len = 0u;
            class_saw_caret = false;
            re2_out.push_back(c);
        } else if (c == '%') {
            re2_out.append(".*");
        } else if (c == '_') {
            re2_out.push_back('.');
        } else if (c == '.') {
            re2_out.append("\\.");
        } else {
            re2_out.push_back(c);
        }
    }
    return !in_class;
}

inline bool TryEvalGlobAndSimilarToOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                         const BoundFunctionExpression &fn,
                                         const std::string &lname, ExprLoweringSite site,
                                         DeviceColumn &out_col) {
    if ((lname == "glob" || lname == "~~~" || lname == "!~~~") && fn.children.size() == 2u &&
        fn.children[0] && fn.children[1] &&
        fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
        fn.children[1]->return_type.id() == LogicalTypeId::VARCHAR &&
        fn.return_type.id() == LogicalTypeId::BOOLEAN) {
        CheckNonBinaryCollationInTypeOrThrow(fn.children[0]->return_type);
        CheckNonBinaryCollationInTypeOrThrow(fn.children[1]->return_type);
        DeviceColumn hay = EvaluateExprOnGpu(state, input, *fn.children[0], site);
        DeviceColumn pat = EvaluateExprOnGpu(state, input, *fn.children[1], site);
        std::vector<const DeviceColumn *> args;
        args.push_back(&hay);
        args.push_back(&pat);
        const uint32_t neg = (lname == "!~~~") ? 1u : 0u;
        return TryRunR7DynOpOnGpu(state, input, static_cast<uint8_t>(TENZZA_STR_DYN_GLOB), args,
                                  nullptr, neg, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL,
                                  "str.glob", out_col);
    }

    if ((lname == "similar_to" || lname == "not_similar_to") && fn.children.size() == 2u &&
        fn.children[0] && fn.children[1] &&
        fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
        fn.children[1]->return_type.id() == LogicalTypeId::VARCHAR &&
        fn.return_type.id() == LogicalTypeId::BOOLEAN) {
        CheckNonBinaryCollationInTypeOrThrow(fn.children[0]->return_type);
        CheckNonBinaryCollationInTypeOrThrow(fn.children[1]->return_type);
        TenzzaStringRegexNfaEvalAccessorFn nfa_fn = GetStringRegexNfaEvalFn();
        if (nfa_fn == nullptr) return false;
        bool p_null = false;
        std::string sim_pat;
        if (!TryExtractConstVarcharR7(state.exec_ctx.client, *fn.children[1], p_null, sim_pat)) {
            return false;
        }
        if (p_null) {
            out_col = MakeAllNullColumnOnGpu(LogicalType::BOOLEAN, input.row_count, state.device_id);
            return true;
        }
        std::string re2_pat;
        if (!ConvertSqlSimilarToRe2R7(sim_pat, re2_pat)) return false;
        DeviceColumn hay = EvaluateExprOnGpu(state, input, *fn.children[0], site);
        if (hay.row_count == 0ULL) {
            out_col = AllocateDeviceColumn(LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL, 0ULL, 0ULL,
                                           true, state.device_id);
            return true;
        }
        if (hay.IsIndexedStoreRef() || hay.IsTransientDict()) {
            EnsureFlatOnGpu(hay, state.device_id);
        }
        TenzzaRegexNfaSpec spec;
        std::memset(&spec, 0, sizeof(spec));
        spec.op_mode = TENZZA_REGEX_NFA_FULL_MATCH;
        spec.dot_matches_nl = 0u;
        spec.h_pattern = re2_pat.empty() ? nullptr : re2_pat.data();
        spec.pattern_len = static_cast<uint32_t>(re2_pat.size());
        spec.h_options_or_null = nullptr;
        spec.options_len = 0u;
        const TenzzaColumnView sv = hay.MakeView();
        ScopedR7RawViewGuard rg(state.device_id);
        const int32_t rc = nfa_fn(&sv, &spec, &rg.view, state.device_id);
        if (rc != TENZZA_STRING_OK) return false;
        DeviceColumn matched = AdoptR7RawViewToColumn(rg, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL,
                                                      state.device_id);
        state.RecordVariant("str.similar_to", "string_regex_nfa");
        state.RecordKernelLaunch(1ULL);
        if (lname == "not_similar_to") {
            out_col = EvalUnaryVmOp(state, TENZZA_EOP_NOT, matched, LogicalType::BOOLEAN,
                                    TENZZA_DTYPE_BOOL);
        } else {
            out_col = std::move(matched);
        }
        return true;
    }

    return false;
}

// ---------------------------------------------------------------------------
// 9. GREATEST / LEAST on VARCHAR and HUGEINT / DECIMAL128
// ---------------------------------------------------------------------------

inline bool TryEvalGreatestLeastExtendedOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                              const BoundFunctionExpression &fn,
                                              const std::string &lname, ExprLoweringSite site,
                                              DeviceColumn &out_col) {
    if ((lname != "greatest" && lname != "least") || fn.children.size() < 2u ||
        fn.children.size() > 255u) {
        return false;
    }
    const bool is_least = (lname == "least");
    const LogicalType &rt = fn.return_type;

    if (rt.id() == LogicalTypeId::VARCHAR) {
        CheckNonBinaryCollationInTypeOrThrow(rt);
        std::vector<DeviceColumn> owned;
        owned.reserve(fn.children.size());
        std::vector<const DeviceColumn *> args;
        args.reserve(fn.children.size());
        for (size_t i = 0u; i < fn.children.size(); ++i) {
            if (!fn.children[i]) return false;
            if (fn.children[i]->return_type.id() == LogicalTypeId::SQLNULL) {
                args.push_back(nullptr);
                continue;
            }
            if (fn.children[i]->return_type.id() != LogicalTypeId::VARCHAR) return false;
            CheckNonBinaryCollationInTypeOrThrow(fn.children[i]->return_type);
            owned.push_back(EvaluateExprOnGpu(state, input, *fn.children[i], site));
            args.push_back(&owned.back());
        }
        bool any_non_null = false;
        for (size_t i = 0u; i < args.size(); ++i) {
            if (args[i] != nullptr) { any_non_null = true; break; }
        }
        if (!any_non_null) {
            out_col = MakeAllNullColumnOnGpu(rt, input.row_count, state.device_id);
            return true;
        }
        return TryRunR7DynOpOnGpu(state, input,
                                  static_cast<uint8_t>(TENZZA_STR_DYN_GREATEST_LEAST_STR), args,
                                  nullptr, is_least ? 1u : 0u, rt, TENZZA_DTYPE_VARCHAR,
                                  "str.greatest_least", out_col);
    }

    // HUGEINT or DECIMAL128 GREATEST/LEAST via pairwise GPU VM compare + NULL-skipping CASE_WHEN
    if (rt.id() == LogicalTypeId::HUGEINT ||
        (rt.id() == LogicalTypeId::DECIMAL && DecimalType::GetWidth(rt) > 18u)) {
        bool have_acc = false;
        DeviceColumn acc;
        for (size_t i = 0u; i < fn.children.size(); ++i) {
            if (!fn.children[i]) return false;
            if (fn.children[i]->return_type.id() == LogicalTypeId::SQLNULL) continue;
            if (fn.children[i]->return_type != rt) return false;
            DeviceColumn cur = EvaluateExprOnGpu(state, input, *fn.children[i], site);
            if (!have_acc) {
                acc = std::move(cur);
                have_acc = true;
                continue;
            }
            // DuckDB GREATEST/LEAST skips NULLs: pick cur if (acc IS NULL) OR (cur IS NOT NULL AND cur >/< acc).
            DeviceColumn acc_null = EvalUnaryVmOp(state, TENZZA_EOP_IS_NULL, acc,
                                                  LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
            DeviceColumn cmp = EvalBinaryVmOp(
                state, is_least ? TENZZA_EOP_LESS_THAN : TENZZA_EOP_GREATER_THAN,
                cur, acc, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
            DeviceColumn take_cur = EvalBinaryVmOp(state, TENZZA_EOP_OR, acc_null, cmp,
                                                   LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
            acc = EvalCaseWhenVmOp(state, take_cur, cur, acc, rt);
        }
        if (!have_acc) {
            out_col = MakeAllNullColumnOnGpu(rt, input.row_count, state.device_id);
            return true;
        }
        out_col = std::move(acc);
        return true;
    }

    return false;
}

// ---------------------------------------------------------------------------
// 10. PARSE_DIRNAME / PARSE_DIRPATH / PARSE_FILENAME, STRIP_ACCENTS, STRPTIME, dynamic CONCAT_WS
// ---------------------------------------------------------------------------

inline bool TryEvalPathAccentsStrptimeConcatWsOnGpu(ExecRuntimeState &state,
                                                    const DeviceTable &input,
                                                    const BoundFunctionExpression &fn,
                                                    const std::string &lname,
                                                    ExprLoweringSite site,
                                                    DeviceColumn &out_col) {
    // 10a. parse_dirname / parse_dirpath / parse_filename
    if ((lname == "parse_dirname" || lname == "parse_dirpath" || lname == "parse_filename") &&
        !fn.children.empty() && fn.children[0] &&
        fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
        fn.return_type.id() == LogicalTypeId::VARCHAR) {
        CheckNonBinaryCollationInTypeOrThrow(fn.children[0]->return_type);
        CheckNonBinaryCollationInTypeOrThrow(fn.return_type);
        auto parse_sep_kind = [&](const Expression &sep_expr, uint32_t &sep_kind_out) -> bool {
            // Matches DuckDB 1.3.0 parse_path.cpp GetSeparator():
            // "system" (Linux -> '/'), "forward_slash" ('/'), "backslash" ('\\'),
            // any other value or NULL -> both_slash ('/' and '\\').
            if (sep_expr.return_type.id() == LogicalTypeId::SQLNULL) {
                sep_kind_out = 0u;
                return true;
            }
            bool sn = false;
            std::string sep;
            if (!TryExtractConstVarcharR7(state.exec_ctx.client, sep_expr, sn, sep)) {
                return false;
            }
            if (sn) {
                sep_kind_out = 0u;
                return true;
            }
            if (sep == "system" || sep == "forward_slash") {
                sep_kind_out = 1u;
            } else if (sep == "backslash") {
                sep_kind_out = 2u;
            } else {
                sep_kind_out = 0u;
            }
            return true;
        };
        uint32_t op_kind = 0u;
        uint32_t sep_kind = 0u; // Default is both_slash in DuckDB 1.3.0!
        if (lname == "parse_dirname") {
            op_kind = 0u;
            if (fn.children.size() > 2u) return false;
            if (fn.children.size() == 2u) {
                if (!fn.children[1] || !parse_sep_kind(*fn.children[1], sep_kind)) return false;
            }
        } else if (lname == "parse_dirpath") {
            op_kind = 1u;
            if (fn.children.size() > 2u) return false;
            if (fn.children.size() == 2u) {
                if (!fn.children[1] || !parse_sep_kind(*fn.children[1], sep_kind)) return false;
            }
        } else {
            // parse_filename(path [, trim_extension [, separator]])
            op_kind = 2u;
            if (fn.children.size() > 3u) return false;
            if (fn.children.size() >= 2u && fn.children[1]) {
                if (fn.children[1]->return_type.id() == LogicalTypeId::BOOLEAN) {
                    Value bv;
                    if (!fn.children[1]->IsFoldable() ||
                        !ExpressionExecutor::TryEvaluateScalar(state.exec_ctx.client,
                                                               *fn.children[1], bv)) {
                        return false;
                    }
                    if (!bv.IsNull() && BooleanValue::Get(bv)) op_kind = 3u;
                } else if (fn.children[1]->return_type.id() == LogicalTypeId::SQLNULL) {
                    // DuckDB ReadOptionalArgs treats NULL optional trim_extension as false.
                } else if (fn.children[1]->return_type.id() == LogicalTypeId::VARCHAR &&
                           fn.children.size() == 2u) {
                    if (!parse_sep_kind(*fn.children[1], sep_kind)) return false;
                } else {
                    return false;
                }
            }
            if (fn.children.size() == 3u) {
                if (!fn.children[2] || !parse_sep_kind(*fn.children[2], sep_kind)) return false;
            }
        }
        const uint32_t submode = op_kind | (sep_kind << 2u);
        DeviceColumn src = EvaluateExprOnGpu(state, input, *fn.children[0], site);
        std::vector<const DeviceColumn *> args(1u, &src);
        return TryRunR7DynOpOnGpu(state, input, static_cast<uint8_t>(TENZZA_STR_DYN_PARSE_PATH),
                                  args, nullptr, submode, fn.return_type, TENZZA_DTYPE_VARCHAR,
                                  "str.parse_path", out_col);
    }

    // 10b. strip_accents(VARCHAR) -> VARCHAR
    if (lname == "strip_accents" && fn.children.size() == 1u && fn.children[0] &&
        fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
        fn.return_type.id() == LogicalTypeId::VARCHAR) {
        CheckNonBinaryCollationInTypeOrThrow(fn.children[0]->return_type);
        CheckNonBinaryCollationInTypeOrThrow(fn.return_type);
        DeviceColumn src = EvaluateExprOnGpu(state, input, *fn.children[0], site);
        std::vector<const DeviceColumn *> args(1u, &src);
        return TryRunR7DynOpOnGpu(state, input, static_cast<uint8_t>(TENZZA_STR_DYN_STRIP_ACCENTS),
                                  args, nullptr, 0u, fn.return_type, TENZZA_DTYPE_VARCHAR,
                                  "str.strip_accents", out_col);
    }

    // 10c. strptime / try_strptime(VARCHAR, const_fmt) -> TIMESTAMP / TIMESTAMP_TZ / TIMESTAMP_NS
    if ((lname == "strptime" || lname == "try_strptime") && fn.children.size() == 2u &&
        fn.children[0] && fn.children[1] &&
        fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
        fn.children[1]->return_type.id() == LogicalTypeId::VARCHAR &&
        (fn.return_type.id() == LogicalTypeId::TIMESTAMP ||
         fn.return_type.id() == LogicalTypeId::TIMESTAMP_TZ ||
         fn.return_type.id() == LogicalTypeId::TIMESTAMP_NS)) {
        CheckNonBinaryCollationInTypeOrThrow(fn.children[0]->return_type);
        bool fmt_null = false;
        std::string fmt;
        if (!TryExtractConstVarcharR7(state.exec_ctx.client, *fn.children[1], fmt_null, fmt)) {
            return false;
        }
        if (fmt_null) {
            out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id);
            return true;
        }
        DeviceColumn src = EvaluateExprOnGpu(state, input, *fn.children[0], site);
        std::vector<const DeviceColumn *> args(1u, &src);
        const uint64_t mode_flags =
            ((lname == "try_strptime") ? 1ULL : 0ULL) |
            ((fn.return_type.id() == LogicalTypeId::TIMESTAMP_NS) ? 2ULL : 0ULL);
        return TryRunR7DynOpOnGpu(state, input, static_cast<uint8_t>(TENZZA_STR_DYN_STRPTIME),
                                  args, fmt.empty() ? nullptr : fmt.data(),
                                  static_cast<uint32_t>(fmt.size()), fn.return_type,
                                  TENZZA_DTYPE_I64, "str.strptime", out_col, true, mode_flags);
    }

    // 10d. Dynamic-separator OR >16-arg CONCAT_WS
    if (lname == "concat_ws" && fn.children.size() >= 2u && fn.children.size() <= 255u &&
        fn.return_type.id() == LogicalTypeId::VARCHAR) {
        CheckNonBinaryCollationInTypeOrThrow(fn.return_type);
        std::vector<DeviceColumn> owned;
        owned.reserve(fn.children.size());
        std::vector<const DeviceColumn *> args;
        args.reserve(fn.children.size());
        for (size_t i = 0u; i < fn.children.size(); ++i) {
            if (!fn.children[i]) return false;
            if (fn.children[i]->return_type.id() == LogicalTypeId::SQLNULL) {
                if (i == 0u) {
                    out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count,
                                                     state.device_id);
                    return true;
                }
                args.push_back(nullptr);
                continue;
            }
            DeviceColumn col = EvaluateExprOnGpu(state, input, *fn.children[i], site);
            if (col.logical_type.id() != LogicalTypeId::VARCHAR) {
                col = CastColumnOnGpu(state, col, LogicalType::VARCHAR);
            }
            owned.push_back(std::move(col));
            args.push_back(&owned.back());
        }
        return TryRunR7DynOpOnGpu(state, input, static_cast<uint8_t>(TENZZA_STR_DYN_CONCAT_WS_DYN),
                                  args, nullptr, 0u, fn.return_type, TENZZA_DTYPE_VARCHAR,
                                  "str.concat_ws_dyn", out_col);
    }

    return false;
}

} // namespace r7_ops
} // namespace tenzza
} // namespace duckdb
