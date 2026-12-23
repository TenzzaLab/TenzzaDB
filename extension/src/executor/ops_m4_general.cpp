// SPDX-License-Identifier: Apache-2.0
// M4 Tier-1 General GPU Operator Executors (strict -std=c++11).
// Implements 2-Pass Unicode Case, Unified NFA Regex, General Standard SQL Window,
// STRING_AGG / LIST_AGG / Multi-Point QUANTILE / MODE, Sort-Merge Range Join (J7),
// and ASOF JOIN (J8) purely over the frozen M4 C11 Engine ABI.

#include "executor/ops_m4_general.hpp"

#include "abi/column_bridge.hpp"
#include "abi/nested_column_bridge.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/primitives_loader.hpp"
#include "abi/string_expr_loader.hpp"
#include "executor/cancel_bridge.hpp"
#include "executor/composite_keys.hpp"
#include "executor/ops_agg_ext.hpp"
#include "executor/ops_agg_hll_ext.hpp"
#include "executor/ops_internal.hpp"
#include "executor/ops_m4_temporal_helpers.hpp"
#include "executor/ops_relational_ext.hpp"
#include "planner/column_type.hpp"
#include "planner/expr_program_lowerer.hpp"
#include "planner/fragment_pushdown.hpp"
#include "planner/fragment_tpch_ops.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/serializer/binary_deserializer.hpp"
#include "duckdb/common/serializer/binary_serializer.hpp"
#include "duckdb/common/serializer/memory_stream.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/decimal.hpp"
#include "duckdb/common/types/hugeint.hpp"
#include "duckdb/common/types/interval.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/execution/expression_executor.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_window_expression.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace duckdb {
namespace tenzza {

// Defined in fragment_executor.cpp.
void EnsureHostTableUploadedToGpu(ExecRuntimeState &state, DeviceTable &tbl);

namespace {

// RAII owner for raw device buffers allocated by tenzza_string_* extended C ABI calls
// (freed via tenzza_device_free if not adopted).
struct ScopedM4RawView {
    TenzzaColumnView view;
    int32_t device_id;
    bool adopted;

    explicit ScopedM4RawView(int32_t dev_id) : device_id(dev_id), adopted(false) {
        std::memset(&view, 0, sizeof(view));
    }

    ~ScopedM4RawView() {
        if (!adopted) {
            const PrimitivesApiTable &papi = GetPrimitivesApi();
            if (papi.device_free != nullptr) {
                if (view.d_data != nullptr) (void)papi.device_free(view.d_data, device_id);
                if (view.d_offs != nullptr) (void)papi.device_free(view.d_offs, device_id);
                if (view.d_lens != nullptr) (void)papi.device_free(view.d_lens, device_id);
                if (view.d_valid_bits != nullptr) {
                    (void)papi.device_free(view.d_valid_bits, device_id);
                }
            }
        }
    }

    ScopedM4RawView(const ScopedM4RawView &) = delete;
    ScopedM4RawView &operator=(const ScopedM4RawView &) = delete;
};

DeviceColumn AdoptRawFlatViewOnGpu(ScopedM4RawView &guard, const LogicalType &ltype,
                                   TenzzaDType dtype, int32_t device_id) {
    DeviceColumn col;
    col.logical_type = ltype;
    col.dtype = dtype;
    col.row_count = guard.view.row_count;
    col.byte_count = guard.view.byte_count;
    col.has_nulls = (guard.view.has_nulls != 0u);
    col.device_id = device_id;
    col.storage_kind = TENZZA_STORAGE_FLAT;

    if (dtype == TENZZA_DTYPE_VARCHAR) {
        if (guard.view.d_data != nullptr) {
            col.data = DeviceBuffer::Adopt(
                guard.view.d_data, std::max<uint64_t>(1ULL, guard.view.byte_count), device_id);
        }
        if (guard.view.d_offs != nullptr) {
            col.offsets = DeviceBuffer::Adopt(
                guard.view.d_offs, (guard.view.row_count + 1ULL) * sizeof(uint32_t), device_id);
        }
        if (guard.view.d_lens != nullptr && guard.view.row_count > 0ULL) {
            col.lengths = DeviceBuffer::Adopt(
                guard.view.d_lens, guard.view.row_count * sizeof(uint32_t), device_id);
        }
    } else if (guard.view.d_data != nullptr) {
        const uint64_t elem_bytes = DTypeElementBytes(dtype);
        col.data = DeviceBuffer::Adopt(
            guard.view.d_data,
            std::max<uint64_t>(1ULL, guard.view.row_count * std::max<uint64_t>(1ULL, elem_bytes)),
            device_id);
    }
    if (guard.view.d_valid_bits != nullptr) {
        const uint64_t words = std::max<uint64_t>(1ULL, BitmaskWordCount(guard.view.row_count));
        col.valid_bits = DeviceBuffer::Adopt(
            guard.view.d_valid_bits, words * sizeof(uint64_t), device_id);
    }
    guard.adopted = true;
    if (dtype == TENZZA_DTYPE_VARCHAR && col.row_count > 0ULL && col.lengths.Empty() &&
        !col.offsets.Empty()) {
        EnsureVarcharLengthsOnGpu(col, device_id);
    }
    return col;
}

bool TryExtractConstVarcharLocal(ClientContext &client, const Expression &expr,
                                 bool &is_null_out, std::string &val_out) {
    is_null_out = false;
    val_out.clear();
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
        const Value &v = expr.Cast<BoundConstantExpression>().value;
        if (v.IsNull()) {
            is_null_out = true;
            return true;
        }
        if (v.type().id() != LogicalTypeId::VARCHAR) {
            return false;
        }
        val_out = StringValue::Get(v);
        return true;
    }
    if (!expr.IsFoldable()) {
        return false;
    }
    Value folded;
    if (!ExpressionExecutor::TryEvaluateScalar(client, expr, folded)) {
        return false;
    }
    if (folded.IsNull()) {
        is_null_out = true;
        return true;
    }
    if (folded.type().id() != LogicalTypeId::VARCHAR) {
        return false;
    }
    val_out = StringValue::Get(folded);
    return true;
}

bool TryExtractConstInt64Local(ClientContext &client, const Expression &expr,
                               bool &is_null_out, int64_t &val_out) {
    is_null_out = false;
    val_out = 0LL;
    Value v;
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
        v = expr.Cast<BoundConstantExpression>().value;
    } else if (expr.IsFoldable()) {
        if (!ExpressionExecutor::TryEvaluateScalar(client, expr, v)) {
            return false;
        }
    } else {
        return false;
    }
    if (v.IsNull()) {
        is_null_out = true;
        return true;
    }
    if (!v.type().IsIntegral()) {
        return false;
    }
    try {
        val_out = v.DefaultCastAs(LogicalType::BIGINT).GetValue<int64_t>();
        return true;
    } catch (...) {
        return false;
    }
}

uint32_t EncodeOrderFlagsM4(OrderType order_type, OrderByNullType null_order) {
    uint32_t flags = (order_type == OrderType::DESCENDING)
                         ? static_cast<uint32_t>(TENZZA_ORDER_DESC)
                         : static_cast<uint32_t>(TENZZA_ORDER_ASC);
    if (null_order == OrderByNullType::NULLS_LAST) {
        flags |= static_cast<uint32_t>(TENZZA_ORDER_NULLS_LAST);
    } else {
        flags |= static_cast<uint32_t>(TENZZA_ORDER_NULLS_FIRST);
    }
    return flags;
}

DeviceBuffer PackFilterExprToBitmaskOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                          const Expression &filter_expr,
                                          ExprLoweringSite site) {
    CheckNonBinaryCollationOrThrow(filter_expr);
    DeviceColumn mask_col = EvaluateExprOnGpu(state, input, filter_expr, site);
    if (mask_col.dtype != TENZZA_DTYPE_BOOL) {
        mask_col = CastColumnOnGpu(state, mask_col, LogicalType::BOOLEAN);
    }
    if (mask_col.IsStoreRef()) {
        EnsureFlatOnGpu(mask_col, state.device_id);
    }
    const uint64_t n = input.row_count;
    const uint64_t words = std::max<uint64_t>(1ULL, BitmaskWordCount(n));
    DeviceBuffer bits(words * sizeof(uint64_t), state.device_id);
    if (n > 0ULL) {
        const PrimitivesApiTable &papi = GetPrimitivesApi();
        if (papi.pack_bool_to_bitmask == nullptr) {
            throw NotImplementedException(
                "tenzza_prim_pack_bool_to_bitmask unavailable for FILTER clause");
        }
        CheckPrimStatus(
            papi.pack_bool_to_bitmask(
                mask_col.data.As<uint8_t>(),
                mask_col.has_nulls ? mask_col.valid_bits.As<uint64_t>() : nullptr,
                nullptr, n, bits.As<uint64_t>(), 0u, state.device_id),
            "PackFilterExprToBitmaskOnGpu");
        state.RecordKernelLaunch(1ULL);
    }
    return bits;
}

const Expression *UnwrapSafeCastM4(const Expression *expr) {
    int depth = 0;
    while (expr != nullptr && depth < 8 &&
           expr->GetExpressionClass() == ExpressionClass::BOUND_CAST) {
        const BoundCastExpression &bc = expr->Cast<BoundCastExpression>();
        if (bc.try_cast || !bc.child) {
            break;
        }
        expr = bc.child.get();
        ++depth;
    }
    return expr;
}

bool TryExtractConstValueNoClient(const Expression &expr, Value &out_val) {
    const Expression *cur = &expr;
    if (cur->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
        out_val = cur->Cast<BoundConstantExpression>().value;
        return true;
    }
    const Expression *unwrapped = UnwrapSafeCastM4(cur);
    if (unwrapped != nullptr &&
        unwrapped->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
        const Value &raw = unwrapped->Cast<BoundConstantExpression>().value;
        if (raw.IsNull()) {
            out_val = raw;
            return true;
        }
        try {
            out_val = raw.DefaultCastAs(expr.return_type);
            return true;
        } catch (...) {
            out_val = raw;
            return true;
        }
    }
    return false;
}

bool TryExtractNonNegativeInt64OffsetM4(const Expression &expr, int64_t &out_val,
                                        std::string &fail_reason) {
    Value v;
    if (!TryExtractConstValueNoClient(expr, v) || v.IsNull()) {
        fail_reason = "window frame bound offset must be a non-null constant";
        return false;
    }
    if (!v.type().IsIntegral()) {
        fail_reason = "ROWS/GROUPS window frame offset must be an integer constant";
        return false;
    }
    try {
        const int64_t iv = v.DefaultCastAs(LogicalType::BIGINT).GetValue<int64_t>();
        if (iv < 0LL) {
            fail_reason = "window frame offset cannot be negative";
            return false;
        }
        out_val = iv;
        return true;
    } catch (...) {
        fail_reason = "window frame offset out of BIGINT range";
        return false;
    }
}

const Expression *UnwrapAnyCastM4(const Expression *expr) {
    int depth = 0;
    while (expr != nullptr && expr->GetExpressionClass() == ExpressionClass::BOUND_CAST &&
           depth < 8) {
        const auto &bc = expr->Cast<BoundCastExpression>();
        if (bc.try_cast || !bc.child) {
            break;
        }
        expr = bc.child.get();
        ++depth;
    }
    return expr;
}

bool TryExtractRangeOffsetM4(const Expression &offset_expr, const Expression *order_expr,
                             bool is_preceding, bool order_desc, const LogicalType &order_type,
                             bool &is_float_out, int64_t &i64_out, double &f64_out,
                             std::string &fail_reason) {
    const Expression *actual_offset = &offset_expr;
    // DuckDB's window binder rewrites RANGE boundary offsets into Cast(order_expr +/- offset, order_type).
    const Expression *unwrapped_bound = UnwrapAnyCastM4(&offset_expr);
    if (unwrapped_bound != nullptr &&
        unwrapped_bound->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
        const auto &bfn = unwrapped_bound->Cast<BoundFunctionExpression>();
        const std::string expected_op = (is_preceding != order_desc) ? "-" : "+";
        if (bfn.function.name == expected_op && bfn.children.size() == 2u && bfn.children[0] &&
            bfn.children[1]) {
            const Expression *lhs_base = UnwrapAnyCastM4(bfn.children[0].get());
            const Expression *ord_base = UnwrapAnyCastM4(order_expr);
            if (lhs_base != nullptr && ord_base != nullptr && lhs_base->Equals(*ord_base)) {
                actual_offset = bfn.children[1].get();
            }
        }
    }
    Value v;
    if (!TryExtractConstValueNoClient(*actual_offset, v) || v.IsNull()) {
        fail_reason = "bounded RANGE offset must be a non-null constant";
        return false;
    }
    const LogicalTypeId oid = order_type.id();
    const LogicalTypeId vid = v.type().id();

    // Floating-point RANGE ordering
    if (oid == LogicalTypeId::FLOAT || oid == LogicalTypeId::DOUBLE) {
        try {
            const double dv = v.DefaultCastAs(LogicalType::DOUBLE).GetValue<double>();
            if (!std::isfinite(dv) || dv < 0.0) {
                fail_reason = "bounded RANGE floating-point offset must be finite and non-negative";
                return false;
            }
            is_float_out = true;
            f64_out = dv;
            i64_out = 0LL;
            return true;
        } catch (...) {
            fail_reason = "failed to convert RANGE offset to DOUBLE";
            return false;
        }
    }

    // Integral RANGE ordering
    if (order_type.IsIntegral() && oid != LogicalTypeId::HUGEINT &&
        oid != LogicalTypeId::UHUGEINT) {
        if (vid == LogicalTypeId::FLOAT || vid == LogicalTypeId::DOUBLE) {
            const double dv = v.GetValue<double>();
            if (!std::isfinite(dv) || dv < 0.0) {
                fail_reason = "bounded RANGE offset must be non-negative";
                return false;
            }
            is_float_out = true;
            f64_out = dv;
            i64_out = 0LL;
            return true;
        }
        try {
            const int64_t iv = v.DefaultCastAs(LogicalType::BIGINT).GetValue<int64_t>();
            if (iv < 0LL) {
                fail_reason = "bounded RANGE integer offset cannot be negative";
                return false;
            }
            is_float_out = false;
            i64_out = iv;
            f64_out = static_cast<double>(iv);
            return true;
        } catch (...) {
            fail_reason = "bounded RANGE integer offset out of BIGINT range";
            return false;
        }
    }

    // DECIMAL RANGE ordering (width 1..38 -> scaled units fitting in non-negative int64)
    if (oid == LogicalTypeId::DECIMAL) {
        try {
            Value cast_dec = v.DefaultCastAs(order_type);
            int64_t raw_scaled = 0LL;
            switch (order_type.InternalType()) {
            case PhysicalType::INT16:
                raw_scaled = static_cast<int64_t>(cast_dec.GetValueUnsafe<int16_t>());
                break;
            case PhysicalType::INT32:
                raw_scaled = static_cast<int64_t>(cast_dec.GetValueUnsafe<int32_t>());
                break;
            case PhysicalType::INT64:
                raw_scaled = cast_dec.GetValueUnsafe<int64_t>();
                break;
            case PhysicalType::INT128: {
                const hugeint_t h = cast_dec.GetValueUnsafe<hugeint_t>();
                if (h.upper < 0LL) {
                    fail_reason = "bounded RANGE DECIMAL offset cannot be negative";
                    return false;
                }
                if (h.upper > 0LL ||
                    h.lower > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
                    fail_reason = "bounded RANGE wide DECIMAL offset exceeds int64 scalar range";
                    return false;
                }
                raw_scaled = static_cast<int64_t>(h.lower);
                break;
            }
            default:
                fail_reason = "unsupported DECIMAL physical width in bounded RANGE";
                return false;
            }
            if (raw_scaled < 0LL) {
                fail_reason = "bounded RANGE DECIMAL offset cannot be negative";
                return false;
            }
            is_float_out = false;
            i64_out = raw_scaled;
            f64_out = 0.0;
            return true;
        } catch (...) {
            fail_reason = "failed to rescale bounded RANGE DECIMAL offset";
            return false;
        }
    }

    // DATE / TIMESTAMP / TIME RANGE ordering with INTERVAL or integer offset
    if (oid == LogicalTypeId::DATE) {
        if (vid == LogicalTypeId::INTERVAL) {
            const interval_t iv = IntervalValue::Get(v);
            if (iv.months != 0 || iv.micros != 0 || iv.days < 0) {
                fail_reason = "DATE RANGE INTERVAL offset must have months==0, micros==0, days>=0";
                return false;
            }
            is_float_out = false;
            i64_out = static_cast<int64_t>(iv.days);
            f64_out = 0.0;
            return true;
        }
        if (v.type().IsIntegral()) {
            const int64_t days = v.DefaultCastAs(LogicalType::BIGINT).GetValue<int64_t>();
            if (days < 0LL) {
                fail_reason = "DATE RANGE integer offset cannot be negative";
                return false;
            }
            is_float_out = false;
            i64_out = days;
            f64_out = 0.0;
            return true;
        }
        fail_reason = "unsupported DATE RANGE offset type: " + v.type().ToString();
        return false;
    }

    if (oid == LogicalTypeId::TIMESTAMP || oid == LogicalTypeId::TIMESTAMP_TZ ||
        oid == LogicalTypeId::TIME || oid == LogicalTypeId::TIMESTAMP_MS ||
        oid == LogicalTypeId::TIMESTAMP_SEC || oid == LogicalTypeId::TIMESTAMP_NS) {
        if (vid != LogicalTypeId::INTERVAL) {
            fail_reason = "TIMESTAMP/TIME bounded RANGE requires INTERVAL offset";
            return false;
        }
        const interval_t iv = IntervalValue::Get(v);
        if (iv.months != 0) {
            fail_reason = "calendar-month INTERVAL offset in bounded RANGE is unsupported on GPU";
            return false;
        }
        const int64_t micros_per_day = 86400LL * 1000000LL;
        const int64_t max_safe_days = std::numeric_limits<int64_t>::max() / micros_per_day;
        const int64_t days64 = static_cast<int64_t>(iv.days);
        if (days64 < -max_safe_days || days64 > max_safe_days) {
            fail_reason = "bounded RANGE INTERVAL days offset overflows int64 microseconds";
            return false;
        }
        const int64_t day_micros = days64 * micros_per_day;
        if ((iv.micros > 0LL && day_micros > std::numeric_limits<int64_t>::max() - iv.micros) ||
            (iv.micros < 0LL && day_micros < std::numeric_limits<int64_t>::min() - iv.micros)) {
            fail_reason = "bounded RANGE INTERVAL total microseconds overflow int64";
            return false;
        }
        const int64_t total_micros = day_micros + iv.micros;
        if (total_micros < 0LL) {
            fail_reason = "bounded RANGE INTERVAL offset cannot be negative";
            return false;
        }
        int64_t units = total_micros;
        if (oid == LogicalTypeId::TIMESTAMP_MS) {
            if (total_micros % 1000LL != 0LL) {
                fail_reason = "sub-millisecond RANGE offset for TIMESTAMP_MS";
                return false;
            }
            units = total_micros / 1000LL;
        } else if (oid == LogicalTypeId::TIMESTAMP_SEC) {
            if (total_micros % 1000000LL != 0LL) {
                fail_reason = "sub-second RANGE offset for TIMESTAMP_S";
                return false;
            }
            units = total_micros / 1000000LL;
        } else if (oid == LogicalTypeId::TIMESTAMP_NS) {
            if (total_micros > std::numeric_limits<int64_t>::max() / 1000LL) {
                fail_reason = "TIMESTAMP_NS RANGE offset overflows int64";
                return false;
            }
            units = total_micros * 1000LL;
        }
        is_float_out = false;
        i64_out = units;
        f64_out = 0.0;
        return true;
    }

    fail_reason = "unsupported ORDER BY type for bounded RANGE window: " + order_type.ToString();
    return false;
}

bool IsRangeBoundaryKind(WindowBoundary b) {
    return b == WindowBoundary::CURRENT_ROW_RANGE || b == WindowBoundary::EXPR_PRECEDING_RANGE ||
           b == WindowBoundary::EXPR_FOLLOWING_RANGE;
}

bool IsGroupsBoundaryKind(WindowBoundary b) {
    return b == WindowBoundary::CURRENT_ROW_GROUPS || b == WindowBoundary::EXPR_PRECEDING_GROUPS ||
           b == WindowBoundary::EXPR_FOLLOWING_GROUPS;
}

bool IsRowsBoundaryKind(WindowBoundary b) {
    return b == WindowBoundary::CURRENT_ROW_ROWS || b == WindowBoundary::EXPR_PRECEDING_ROWS ||
           b == WindowBoundary::EXPR_FOLLOWING_ROWS;
}

bool TryExtractWindowDefaultBitsM4(const Expression &expr, const LogicalType &val_ltype,
                                   TenzzaDType val_dtype, int64_t &bits_out) {
    Value v;
    if (!TryExtractConstValueNoClient(expr, v) || v.IsNull()) {
        return false;
    }
    try {
        Value cv = (v.type() == val_ltype) ? v : v.DefaultCastAs(val_ltype);
        switch (val_dtype) {
        case TENZZA_DTYPE_I8:
            bits_out = static_cast<int64_t>(cv.GetValueUnsafe<int8_t>());
            return true;
        case TENZZA_DTYPE_I16:
            bits_out = static_cast<int64_t>(cv.GetValueUnsafe<int16_t>());
            return true;
        case TENZZA_DTYPE_I32:
            bits_out = static_cast<int64_t>(cv.GetValueUnsafe<int32_t>());
            return true;
        case TENZZA_DTYPE_I64:
            bits_out = cv.GetValueUnsafe<int64_t>();
            return true;
        case TENZZA_DTYPE_U8:
            bits_out = static_cast<int64_t>(cv.GetValueUnsafe<uint8_t>());
            return true;
        case TENZZA_DTYPE_U16:
            bits_out = static_cast<int64_t>(cv.GetValueUnsafe<uint16_t>());
            return true;
        case TENZZA_DTYPE_U32:
            bits_out = static_cast<int64_t>(cv.GetValueUnsafe<uint32_t>());
            return true;
        case TENZZA_DTYPE_U64: {
            const uint64_t uv = cv.GetValueUnsafe<uint64_t>();
            std::memcpy(&bits_out, &uv, sizeof(bits_out));
            return true;
        }
        case TENZZA_DTYPE_BOOL:
            bits_out = cv.GetValueUnsafe<bool>() ? 1LL : 0LL;
            return true;
        case TENZZA_DTYPE_F32: {
            const float fv = cv.GetValueUnsafe<float>();
            uint32_t fb = 0u;
            std::memcpy(&fb, &fv, sizeof(fb));
            bits_out = static_cast<int64_t>(fb);
            return true;
        }
        case TENZZA_DTYPE_F64: {
            const double dv = cv.GetValueUnsafe<double>();
            std::memcpy(&bits_out, &dv, sizeof(bits_out));
            return true;
        }
        default:
            return false;
        }
    } catch (...) {
        return false;
    }
}

bool IsNativeNestedOrArrayType(const LogicalType &ltype) {
    TenzzaDType dt = TENZZA_DTYPE_I64;
    return TryMapLogicalTypeToBridgeDType(ltype, dt) && IsNativeNestedDType(dt);
}

DeviceColumn MakeEmptyColumnForType(const LogicalType &ltype, int32_t device_id) {
    if (IsNativeNestedOrArrayType(ltype)) {
        TenzzaDType dt = TENZZA_DTYPE_LIST;
        TryMapLogicalTypeToBridgeDType(ltype, dt);
        return AllocateEmptyNativeNestedColumn(ltype, dt, 0ULL, true, device_id);
    }
    TenzzaDType dt = TENZZA_DTYPE_I64;
    if (!TryMapLogicalTypeToBridgeDType(ltype, dt)) {
        throw NotImplementedException("Unsupported column type in M4 general operator: " +
                                      ltype.ToString());
    }
    return AllocateDeviceColumn(ltype, dt, 0ULL, 0ULL, true, device_id);
}

DeviceColumn MakeSingleNullColumnForType(const LogicalType &ltype, int32_t device_id) {
    if (IsNativeNestedOrArrayType(ltype)) {
        return MakeAllNullNativeNestedColumnOnGpu(ltype, 1ULL, device_id);
    }
    return MakeAllNullColumnOnGpu(ltype, 1ULL, device_id);
}

DeviceTable MakeEmptyM4SchemaTable(const vector<LogicalType> &types,
                                   const vector<ColumnBinding> &bindings, int32_t device_id) {
    DeviceTable tbl;
    tbl.row_count = 0ULL;
    tbl.device_id = device_id;
    tbl.bindings = bindings;
    tbl.columns.reserve(types.size());
    for (size_t i = 0u; i < types.size(); ++i) {
        tbl.columns.push_back(MakeEmptyColumnForType(types[i], device_id));
    }
    return tbl;
}

// Computes exact per-row group_ids[0..N-1] mapping each input row to its matching row index
// [0..G-1] inside `unique_key_cols` via Tier-1 GPU hash join (J2, IS NOT DISTINCT FROM) +
// radix sort by probe_row_id.
DeviceBuffer ComputePerRowGroupIdsOnGpu(ExecRuntimeState &state,
                                        const std::vector<DeviceColumn> &input_key_cols,
                                        const std::vector<DeviceColumn> &unique_key_cols,
                                        uint64_t input_rows, uint64_t num_groups) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (!api.HasHashJoin() || papi.radix_sort == nullptr) {
        throw NotImplementedException(
            "GPU hash join and radix_sort primitives required for grouped M4 aggregates");
    }
    const size_t num_keys = input_key_cols.size();
    if (num_keys == 0u || num_keys != unique_key_cols.size() ||
        num_keys > TENZZA_JOIN_MAX_KEYS) {
        throw NotImplementedException("Grouped M4 aggregate key count out of supported [1..16] range");
    }

    std::vector<DeviceColumn> flat_probe;
    std::vector<DeviceColumn> flat_build;
    flat_probe.reserve(num_keys);
    flat_build.reserve(num_keys);
    std::vector<TenzzaColumnView> probe_views;
    std::vector<TenzzaColumnView> build_views;
    probe_views.reserve(num_keys);
    build_views.reserve(num_keys);
    std::vector<TenzzaJoinKeySpec> jkeys(num_keys);
    uint32_t ndf_mask = 0u;

    for (size_t k = 0u; k < num_keys; ++k) {
        DeviceColumn pk = ShareColumn(input_key_cols[k]);
        DeviceColumn bk = ShareColumn(unique_key_cols[k]);
        if (pk.IsNativeNested()) {
            pk = EncodeNativeNestedSortKeyOnGpu(pk, state.device_id);
        } else if (pk.logical_type.id() == LogicalTypeId::INTERVAL ||
                   pk.logical_type.id() == LogicalTypeId::TIME_TZ) {
            pk = MakeTemporalComparisonKey(state, pk);
        } else if (pk.IsStoreRef() || pk.IsTransientDict()) {
            EnsureFlatOnGpu(pk, state.device_id);
        }
        if (bk.IsNativeNested()) {
            bk = EncodeNativeNestedSortKeyOnGpu(bk, state.device_id);
        } else if (bk.logical_type.id() == LogicalTypeId::INTERVAL ||
                   bk.logical_type.id() == LogicalTypeId::TIME_TZ) {
            bk = MakeTemporalComparisonKey(state, bk);
        } else if (bk.IsStoreRef() || bk.IsTransientDict()) {
            EnsureFlatOnGpu(bk, state.device_id);
        }
        if (pk.dtype != bk.dtype) {
            bk = CastColumnOnGpu(state, bk, pk.logical_type);
        }
        flat_probe.push_back(std::move(pk));
        flat_build.push_back(std::move(bk));
        probe_views.push_back(flat_probe.back().MakeView());
        build_views.push_back(flat_build.back().MakeView());

        std::memset(&jkeys[k], 0, sizeof(TenzzaJoinKeySpec));
        jkeys[k].build_col_idx = static_cast<uint32_t>(k);
        jkeys[k].probe_col_idx = static_cast<uint32_t>(k);
        jkeys[k].is_not_distinct_from = 1u;
        jkeys[k].cmp_op = static_cast<uint8_t>(TENZZA_JOIN_CMP_EQ);
        ndf_mask |= JoinNullSafeBit(k);
    }

    TenzzaTableDesc build_desc;
    std::memset(&build_desc, 0, sizeof(build_desc));
    build_desc.num_cols = static_cast<uint32_t>(num_keys);
    build_desc.row_count = num_groups;
    build_desc.cols = build_views.data();

    TenzzaTableDesc probe_desc;
    std::memset(&probe_desc, 0, sizeof(probe_desc));
    probe_desc.num_cols = static_cast<uint32_t>(num_keys);
    probe_desc.row_count = input_rows;
    probe_desc.cols = probe_views.data();

    TenzzaJoinPlanDesc jplan;
    std::memset(&jplan, 0, sizeof(jplan));
    jplan.join_kind = static_cast<int32_t>(TENZZA_JOIN_INNER);
    jplan.variant_hint = static_cast<int32_t>(TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE);
    jplan.num_keys = static_cast<uint32_t>(num_keys);
    jplan.is_not_distinct_from_mask = ndf_mask;
    jplan.keys = jkeys.data();

    DeviceBuffer d_probe_ids(std::max<uint64_t>(1ULL, input_rows) * sizeof(int32_t),
                             state.device_id);
    DeviceBuffer d_build_ids(std::max<uint64_t>(1ULL, input_rows) * sizeof(int32_t),
                             state.device_id);
    TenzzaJoinResultDesc jres;
    std::memset(&jres, 0, sizeof(jres));
    jres.capacity_pairs = input_rows;
    jres.d_probe_row_ids_out = d_probe_ids.As<int32_t>();
    jres.d_build_row_ids_out = d_build_ids.As<int32_t>();

    DispatchJoinCore(build_desc, probe_desc, jplan, jres, state.device_id);
    state.RecordKernelLaunch(1ULL);
    if (jres.out_match_count != input_rows) {
        throw InternalException(
            "Grouped M4 aggregate group-ID join cardinality mismatch: expected " +
            std::to_string(input_rows) + ", got " + std::to_string(jres.out_match_count));
    }

    // Sort (probe_row_id -> group_id) by probe_row_id so d_group_ids[r] maps input row r -> group.
    DeviceBuffer d_sorted_probe(std::max<uint64_t>(1ULL, input_rows) * sizeof(int32_t),
                                state.device_id);
    DeviceBuffer d_group_ids(std::max<uint64_t>(1ULL, input_rows) * sizeof(uint32_t),
                             state.device_id);
    TenzzaColumnView k_in;
    std::memset(&k_in, 0, sizeof(k_in));
    k_in.d_data = d_probe_ids.Data();
    k_in.row_count = input_rows;
    k_in.dtype = TENZZA_DTYPE_I32;
    k_in.storage_kind = TENZZA_STORAGE_FLAT;

    TenzzaColumnView k_out;
    std::memset(&k_out, 0, sizeof(k_out));
    k_out.d_data = d_sorted_probe.Data();
    k_out.row_count = input_rows;
    k_out.dtype = TENZZA_DTYPE_I32;
    k_out.storage_kind = TENZZA_STORAGE_FLAT;

    CheckPrimStatus(
        papi.radix_sort(&k_in, reinterpret_cast<const uint32_t *>(d_build_ids.As<int32_t>()),
                        static_cast<uint32_t>(TENZZA_ORDER_ASC), &k_out,
                        d_group_ids.As<uint32_t>(), state.device_id),
        "ComputePerRowGroupIdsOnGpu:radix_sort");
    state.RecordKernelLaunch(1ULL);
    return d_group_ids;
}

} // namespace

// ============================================================================
// 1. 2-Pass Variable-Length Unicode UPPER / LOWER
// ============================================================================

bool TryEvalUnicodeCase2PassOnGpu(ExecRuntimeState &state, const DeviceColumn &src_col,
                                  bool to_upper, const LogicalType &out_ltype,
                                  DeviceColumn &out_col) {
    CheckNonBinaryCollationInTypeOrThrow(src_col.logical_type);
    CheckNonBinaryCollationInTypeOrThrow(out_ltype);
    TenzzaStringUnicodeCase2PassAccessorFn fn = GetStringUnicodeCase2PassFn();
    if (fn == nullptr || src_col.dtype != TENZZA_DTYPE_VARCHAR) {
        return false;
    }
    if (src_col.row_count == 0ULL) {
        out_col = AllocateDeviceColumn(out_ltype, TENZZA_DTYPE_VARCHAR, 0ULL, 0ULL, true,
                                       state.device_id);
        state.RecordVariant("str.unicode_case_2pass", "string_unicode_case");
        return true;
    }

    const DeviceColumn *eff_src = &src_col;
    DeviceColumn flat_holder;
    if (src_col.IsStoreRef() || src_col.IsTransientDict()) {
        flat_holder = MaterializeStoreRefToFlatOnGpu(src_col, state.device_id);
        eff_src = &flat_holder;
    }
    const TenzzaColumnView src_view = eff_src->MakeView();

    // Support both engine-allocated output (d_data == nullptr on entry, caller frees via
    // tenzza_device_free) and caller-allocated output (BUFFER_TOO_SMALL retry).
    ScopedM4RawView raw_guard(state.device_id);
    int32_t rc = fn(&src_view, to_upper ? 1u : 0u, &raw_guard.view, state.device_id);
    if (rc == TENZZA_STRING_OK) {
        out_col = AdoptRawFlatViewOnGpu(raw_guard, out_ltype, TENZZA_DTYPE_VARCHAR,
                                        state.device_id);
        state.RecordVariant("str.unicode_case_2pass", "string_unicode_case");
        state.RecordKernelLaunch(1ULL);
        return true;
    }
    if (rc == TENZZA_STRING_ERR_BUFFER_TOO_SMALL || rc == TENZZA_STRING_ERR_INVALID_ARG) {
        const uint64_t kMaxFlatVarcharCap = 0xF0000000ULL;
        uint64_t cap = (raw_guard.view.byte_count > 0ULL)
                           ? raw_guard.view.byte_count
                           : std::max<uint64_t>(64ULL, eff_src->byte_count * 2ULL + 64ULL);
        for (int attempt = 0; attempt < 4; ++attempt) {
            if (cap > kMaxFlatVarcharCap) {
                throw FlatVarcharOverflowException(
                    "NATIVE_PLAN_UNAVAILABLE: tenzza_string_unicode_case_2pass exceeds 32-bit offset limit");
            }
            DeviceColumn dst = AllocateDeviceColumn(
                out_ltype, TENZZA_DTYPE_VARCHAR, eff_src->row_count, cap, true, state.device_id);
            TenzzaColumnView dst_view = dst.MakeMutableView();
            rc = fn(&src_view, to_upper ? 1u : 0u, &dst_view, state.device_id);
            if (rc == TENZZA_STRING_OK) {
                dst.row_count = dst_view.row_count;
                dst.byte_count = dst_view.byte_count;
                dst.has_nulls = (dst_view.has_nulls != 0u);
                EnsureVarcharLengthsOnGpu(dst, state.device_id);
                out_col = std::move(dst);
                state.RecordVariant("str.unicode_case_2pass", "string_unicode_case");
                state.RecordKernelLaunch(1ULL);
                return true;
            }
            if (rc == TENZZA_STRING_ERR_BUFFER_TOO_SMALL && attempt < 3) {
                uint64_t next_cap = std::max<uint64_t>(dst_view.byte_count, cap * 2ULL);
                if (next_cap > kMaxFlatVarcharCap) {
                    next_cap = (dst_view.byte_count > cap) ? dst_view.byte_count
                                                           : kMaxFlatVarcharCap;
                }
                if (next_cap > cap) {
                    cap = next_cap;
                    continue;
                }
            }
            break;
        }
    }
    if (rc == TENZZA_STRING_ERR_UNSUPPORTED_OP) {
        return false;
    }
    MapStringEngineStatusToDuckDBException(rc, "tenzza_string_unicode_case_2pass");
    return false;
}

// ============================================================================
// 2. Unified GPU NFA Regex (MATCHES / FULL_MATCH / EXTRACT / REPLACE)
// ============================================================================

bool ValidateRegexNfaWithEngine(const std::string &pattern,
                                const std::string *rewrite_or_null,
                                const std::string &options,
                                TenzzaRegexNfaMode mode,
                                int32_t group_idx) {
    TenzzaStringRegexNfaValidateAccessorFn vfn = GetStringRegexNfaValidateFn();
    if (vfn == nullptr) {
        return false;
    }
    const char *pat_ptr = pattern.empty() ? "" : pattern.data();
    const char *rew_ptr =
        (rewrite_or_null != nullptr) ? (rewrite_or_null->empty() ? "" : rewrite_or_null->data())
                                     : nullptr;
    const uint32_t rew_len =
        (rewrite_or_null != nullptr) ? static_cast<uint32_t>(rewrite_or_null->size()) : 0u;
    const char *opt_ptr = options.empty() ? nullptr : options.data();
    const uint32_t opt_len = static_cast<uint32_t>(options.size());
    return vfn(pat_ptr, static_cast<uint32_t>(pattern.size()), rew_ptr, rew_len, opt_ptr, opt_len,
               static_cast<uint8_t>(mode), group_idx) == TENZZA_STRING_OK;
}

bool TryEvalRegexNfaOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                          const BoundFunctionExpression &fn, ExprLoweringSite site,
                          DeviceColumn &out_col) {
    const std::string lname = StringUtil::Lower(fn.function.name);
    TenzzaRegexNfaMode mode = TENZZA_REGEX_NFA_MATCHES;
    TenzzaDType out_dtype = TENZZA_DTYPE_BOOL;
    const Expression *src_expr = nullptr;
    const Expression *pat_expr = nullptr;
    const Expression *rew_expr = nullptr;
    const Expression *group_expr = nullptr;
    const Expression *opts_expr = nullptr;

    if (lname == "regexp_matches" || lname == "regexp_full_match") {
        if ((fn.children.size() != 2u && fn.children.size() != 3u) || !fn.children[0] ||
            !fn.children[1] || fn.children[0]->return_type.id() != LogicalTypeId::VARCHAR ||
            fn.children[1]->return_type.id() != LogicalTypeId::VARCHAR ||
            fn.return_type.id() != LogicalTypeId::BOOLEAN) {
            return false;
        }
        if (fn.children.size() == 3u &&
            (!fn.children[2] || fn.children[2]->return_type.id() != LogicalTypeId::VARCHAR)) {
            return false;
        }
        mode = (lname == "regexp_full_match") ? TENZZA_REGEX_NFA_FULL_MATCH
                                              : TENZZA_REGEX_NFA_MATCHES;
        out_dtype = TENZZA_DTYPE_BOOL;
        src_expr = fn.children[0].get();
        pat_expr = fn.children[1].get();
        if (fn.children.size() == 3u) {
            opts_expr = fn.children[2].get();
        }
    } else if (lname == "regexp_extract") {
        if (fn.return_type.id() != LogicalTypeId::VARCHAR || fn.children.size() < 2u ||
            fn.children.size() > 4u || !fn.children[0] || !fn.children[1] ||
            fn.children[0]->return_type.id() != LogicalTypeId::VARCHAR ||
            fn.children[1]->return_type.id() != LogicalTypeId::VARCHAR) {
            return false;
        }
        if (fn.children.size() >= 3u) {
            if (!fn.children[2] || !fn.children[2]->return_type.IsIntegral()) {
                return false;
            }
            group_expr = fn.children[2].get();
        }
        if (fn.children.size() == 4u) {
            if (!fn.children[3] || fn.children[3]->return_type.id() != LogicalTypeId::VARCHAR) {
                return false;
            }
            opts_expr = fn.children[3].get();
        }
        mode = TENZZA_REGEX_NFA_EXTRACT;
        out_dtype = TENZZA_DTYPE_VARCHAR;
        src_expr = fn.children[0].get();
        pat_expr = fn.children[1].get();
    } else if (lname == "regexp_replace") {
        if (fn.return_type.id() != LogicalTypeId::VARCHAR ||
            (fn.children.size() != 3u && fn.children.size() != 4u) || !fn.children[0] ||
            !fn.children[1] || !fn.children[2] ||
            fn.children[0]->return_type.id() != LogicalTypeId::VARCHAR ||
            fn.children[1]->return_type.id() != LogicalTypeId::VARCHAR ||
            fn.children[2]->return_type.id() != LogicalTypeId::VARCHAR) {
            return false;
        }
        if (fn.children.size() == 4u &&
            (!fn.children[3] || fn.children[3]->return_type.id() != LogicalTypeId::VARCHAR)) {
            return false;
        }
        mode = TENZZA_REGEX_NFA_REPLACE;
        out_dtype = TENZZA_DTYPE_VARCHAR;
        src_expr = fn.children[0].get();
        pat_expr = fn.children[1].get();
        rew_expr = fn.children[2].get();
        if (fn.children.size() == 4u) {
            opts_expr = fn.children[3].get();
        }
    } else {
        return false;
    }

    CheckNonBinaryCollationInTypeOrThrow(src_expr->return_type);
    CheckNonBinaryCollationInTypeOrThrow(pat_expr->return_type);
    CheckNonBinaryCollationInTypeOrThrow(fn.return_type);
    if (rew_expr != nullptr) {
        CheckNonBinaryCollationInTypeOrThrow(rew_expr->return_type);
    }

    TenzzaStringRegexNfaEvalAccessorFn eval_fn = GetStringRegexNfaEvalFn();
    if (eval_fn == nullptr) {
        return false;
    }

    bool pat_null = false, rew_null = false, group_null = false, opts_null = false;
    std::string pat_str, rew_str, opts_str;
    int64_t group_val = 0LL;

    if (!TryExtractConstVarcharLocal(state.exec_ctx.client, *pat_expr, pat_null, pat_str)) {
        return false;
    }
    if (rew_expr != nullptr &&
        !TryExtractConstVarcharLocal(state.exec_ctx.client, *rew_expr, rew_null, rew_str)) {
        return false;
    }
    if (group_expr != nullptr &&
        !TryExtractConstInt64Local(state.exec_ctx.client, *group_expr, group_null, group_val)) {
        return false;
    }
    if (opts_expr != nullptr &&
        !TryExtractConstVarcharLocal(state.exec_ctx.client, *opts_expr, opts_null, opts_str)) {
        return false;
    }

    if (pat_null || rew_null || group_null || opts_null) {
        out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id);
        state.RecordVariant("str.regex_nfa", "string_regex_nfa");
        state.RecordKernelLaunch(1ULL);
        return true;
    }
    if (group_val < 0LL || group_val > 9LL) {
        return false;
    }

    const std::string *rew_ptr_opt = (rew_expr != nullptr) ? &rew_str : nullptr;
    if (GetStringRegexNfaValidateFn() != nullptr &&
        !ValidateRegexNfaWithEngine(pat_str, rew_ptr_opt, opts_str, mode,
                                    static_cast<int32_t>(group_val))) {
        return false;
    }

    DeviceColumn src = EvaluateExprOnGpu(state, input, *src_expr, site);
    if (src.row_count == 0ULL) {
        out_col = AllocateDeviceColumn(fn.return_type, out_dtype, 0ULL, 0ULL, true,
                                       state.device_id);
        state.RecordVariant("str.regex_nfa", "string_regex_nfa");
        return true;
    }
    if (src.IsStoreRef() || src.IsTransientDict()) {
        EnsureFlatOnGpu(src, state.device_id);
    }

    TenzzaRegexNfaSpec spec;
    std::memset(&spec, 0, sizeof(spec));
    spec.op_mode = static_cast<uint8_t>(mode);
    spec.extract_group_idx = static_cast<int32_t>(group_val);
    spec.pattern_len = static_cast<uint32_t>(pat_str.size());
    spec.h_pattern = pat_str.empty() ? "" : pat_str.data();
    if (rew_expr != nullptr) {
        spec.h_rewrite_or_null = rew_str.empty() ? "" : rew_str.data();
        spec.rewrite_len = static_cast<uint32_t>(rew_str.size());
    }
    if (!opts_str.empty()) {
        spec.h_options_or_null = opts_str.data();
        spec.options_len = static_cast<uint32_t>(opts_str.size());
        for (size_t i = 0u; i < opts_str.size(); ++i) {
            const char ch = opts_str[i];
            if (ch == 'g') {
                spec.global_replace = 1u;
            } else if (ch == 'i') {
                spec.case_insensitive = 1u;
            } else if (ch == 'c') {
                spec.case_insensitive = 0u;
            } else if (ch == 's') {
                spec.dot_matches_nl = 1u;
            } else if (ch == 'm' || ch == 'n' || ch == 'p') {
                spec.dot_matches_nl = 0u;
            }
        }
    }

    const TenzzaColumnView src_view = src.MakeView();
    ScopedM4RawView raw_guard(state.device_id);
    const int32_t rc = eval_fn(&src_view, &spec, &raw_guard.view, state.device_id);
    if (rc == TENZZA_STRING_ERR_UNSUPPORTED_OP) {
        if (state.forced_variant == "str.regex_nfa") {
            MapStringEngineStatusToDuckDBException(rc, "tenzza_string_regex_nfa_eval");
        }
        return false;
    }
    if (rc == TENZZA_STRING_ERR_BUFFER_TOO_SMALL) {
        throw FlatVarcharOverflowException(
            "NATIVE_PLAN_UNAVAILABLE: tenzza_string_regex_nfa_eval exceeds 32-bit offset limit");
    }
    if (rc != TENZZA_STRING_OK) {
        MapStringEngineStatusToDuckDBException(rc, "tenzza_string_regex_nfa_eval");
    }

    out_col = AdoptRawFlatViewOnGpu(raw_guard, fn.return_type, out_dtype, state.device_id);
    state.RecordVariant("str.regex_nfa", "string_regex_nfa");
    state.RecordKernelLaunch(1ULL);
    return true;
}

// ============================================================================
// 3. 100% Standard SQL Window (Bounded RANGE / GROUPS / EXCLUDE / IGNORE NULLS / FILTER)
// ============================================================================

bool NeedsM4GeneralWindow(const BoundWindowExpression &wexpr) {
    if (wexpr.exclude_clause != WindowExcludeMode::NO_OTHER || wexpr.ignore_nulls ||
        wexpr.filter_expr != nullptr) {
        return true;
    }
    if (IsGroupsBoundaryKind(wexpr.start) || IsGroupsBoundaryKind(wexpr.end)) {
        return true;
    }
    if (wexpr.start == WindowBoundary::EXPR_PRECEDING_RANGE ||
        wexpr.start == WindowBoundary::EXPR_FOLLOWING_RANGE ||
        wexpr.end == WindowBoundary::EXPR_PRECEDING_RANGE ||
        wexpr.end == WindowBoundary::EXPR_FOLLOWING_RANGE) {
        return true;
    }
    if (wexpr.start == WindowBoundary::CURRENT_ROW_RANGE) {
        return true;
    }
    if (wexpr.end == WindowBoundary::CURRENT_ROW_RANGE &&
        wexpr.start != WindowBoundary::UNBOUNDED_PRECEDING) {
        return true;
    }
    return false;
}

bool ClassifyM4GeneralWindowFrame(const BoundWindowExpression &wexpr,
                                  TenzzaWindowFrameKind &frame_kind_out,
                                  TenzzaWindowExtFrameSpec &ext_frame_out,
                                  std::string &fail_reason_out) {
    std::memset(&ext_frame_out, 0, sizeof(ext_frame_out));
    frame_kind_out = TENZZA_WIN_FRAME_UNSUPPORTED;
    fail_reason_out.clear();

    if (wexpr.distinct) {
        fail_reason_out = "window DISTINCT aggregate is unsupported on GPU";
        return false;
    }
    if (!wexpr.arg_orders.empty()) {
        fail_reason_out = "window argument ORDER BY is unsupported on GPU";
        return false;
    }

    // Mandatory binary-collation check on filter_expr as well.
    if (wexpr.filter_expr != nullptr) {
        std::string bad_col;
        if (HasNonBinaryVarcharCollationInExpr(*wexpr.filter_expr, bad_col)) {
            fail_reason_out = "NON_BINARY_COLLATION in window FILTER clause: " + bad_col;
            return false;
        }
        if (wexpr.filter_expr->return_type.id() != LogicalTypeId::BOOLEAN) {
            fail_reason_out = "window FILTER clause must evaluate to BOOLEAN";
            return false;
        }
        ext_frame_out.has_filter = 1u;
    }

    switch (wexpr.exclude_clause) {
    case WindowExcludeMode::NO_OTHER:
        ext_frame_out.exclude_kind = static_cast<int32_t>(TENZZA_WIN_EXCLUDE_NO_OTHERS);
        break;
    case WindowExcludeMode::CURRENT_ROW:
        ext_frame_out.exclude_kind = static_cast<int32_t>(TENZZA_WIN_EXCLUDE_CURRENT_ROW);
        break;
    case WindowExcludeMode::GROUP:
        ext_frame_out.exclude_kind = static_cast<int32_t>(TENZZA_WIN_EXCLUDE_GROUP);
        break;
    case WindowExcludeMode::TIES:
        ext_frame_out.exclude_kind = static_cast<int32_t>(TENZZA_WIN_EXCLUDE_TIES);
        break;
    default:
        fail_reason_out = "unknown window EXCLUDE mode";
        return false;
    }
    ext_frame_out.ignore_nulls = wexpr.ignore_nulls ? 1u : 0u;

    // 1. UNBOUNDED PRECEDING .. UNBOUNDED FOLLOWING
    if (wexpr.start == WindowBoundary::UNBOUNDED_PRECEDING &&
        wexpr.end == WindowBoundary::UNBOUNDED_FOLLOWING) {
        frame_kind_out = TENZZA_WIN_FRAME_FULL_PARTITION;
        ext_frame_out.start_kind = static_cast<int32_t>(TENZZA_WIN_BOUND_UNBOUNDED_PRECEDING);
        ext_frame_out.end_kind = static_cast<int32_t>(TENZZA_WIN_BOUND_UNBOUNDED_FOLLOWING);
        return true;
    }

    // 2. GROUPS frame
    if (IsGroupsBoundaryKind(wexpr.start) || IsGroupsBoundaryKind(wexpr.end)) {
        if (wexpr.orders.empty()) {
            fail_reason_out = "GROUPS window frame requires an ORDER BY clause";
            return false;
        }
        frame_kind_out = TENZZA_WIN_FRAME_GROUPS_BOUNDED;
        switch (wexpr.start) {
        case WindowBoundary::UNBOUNDED_PRECEDING:
            ext_frame_out.start_kind = static_cast<int32_t>(TENZZA_WIN_BOUND_UNBOUNDED_PRECEDING);
            break;
        case WindowBoundary::EXPR_PRECEDING_GROUPS:
            if (!wexpr.start_expr ||
                !TryExtractNonNegativeInt64OffsetM4(*wexpr.start_expr,
                                                    ext_frame_out.start_offset_i64,
                                                    fail_reason_out)) {
                return false;
            }
            ext_frame_out.start_kind = static_cast<int32_t>(TENZZA_WIN_BOUND_PRECEDING);
            break;
        case WindowBoundary::CURRENT_ROW_GROUPS:
            ext_frame_out.start_kind = static_cast<int32_t>(TENZZA_WIN_BOUND_CURRENT_ROW);
            break;
        case WindowBoundary::EXPR_FOLLOWING_GROUPS:
            if (!wexpr.start_expr ||
                !TryExtractNonNegativeInt64OffsetM4(*wexpr.start_expr,
                                                    ext_frame_out.start_offset_i64,
                                                    fail_reason_out)) {
                return false;
            }
            ext_frame_out.start_kind = static_cast<int32_t>(TENZZA_WIN_BOUND_FOLLOWING);
            break;
        default:
            fail_reason_out = "unsupported GROUPS start boundary";
            return false;
        }

        switch (wexpr.end) {
        case WindowBoundary::EXPR_PRECEDING_GROUPS:
            if (!wexpr.end_expr ||
                !TryExtractNonNegativeInt64OffsetM4(*wexpr.end_expr, ext_frame_out.end_offset_i64,
                                                    fail_reason_out)) {
                return false;
            }
            ext_frame_out.end_kind = static_cast<int32_t>(TENZZA_WIN_BOUND_PRECEDING);
            break;
        case WindowBoundary::CURRENT_ROW_GROUPS:
            ext_frame_out.end_kind = static_cast<int32_t>(TENZZA_WIN_BOUND_CURRENT_ROW);
            break;
        case WindowBoundary::EXPR_FOLLOWING_GROUPS:
            if (!wexpr.end_expr ||
                !TryExtractNonNegativeInt64OffsetM4(*wexpr.end_expr, ext_frame_out.end_offset_i64,
                                                    fail_reason_out)) {
                return false;
            }
            ext_frame_out.end_kind = static_cast<int32_t>(TENZZA_WIN_BOUND_FOLLOWING);
            break;
        case WindowBoundary::UNBOUNDED_FOLLOWING:
            ext_frame_out.end_kind = static_cast<int32_t>(TENZZA_WIN_BOUND_UNBOUNDED_FOLLOWING);
            break;
        default:
            fail_reason_out = "unsupported GROUPS end boundary";
            return false;
        }
        return true;
    }

    // 3. RANGE frame (unbounded or bounded numeric/date/timestamp/float offsets)
    if (IsRangeBoundaryKind(wexpr.start) || IsRangeBoundaryKind(wexpr.end)) {
        const bool has_offset_bound = (wexpr.start == WindowBoundary::EXPR_PRECEDING_RANGE ||
                                       wexpr.start == WindowBoundary::EXPR_FOLLOWING_RANGE ||
                                       wexpr.end == WindowBoundary::EXPR_PRECEDING_RANGE ||
                                       wexpr.end == WindowBoundary::EXPR_FOLLOWING_RANGE);
        if (has_offset_bound && wexpr.orders.size() != 1u) {
            fail_reason_out = "bounded RANGE offset frame requires exactly 1 ORDER BY key";
            return false;
        }
        if (!has_offset_bound && wexpr.start == WindowBoundary::UNBOUNDED_PRECEDING &&
            wexpr.end == WindowBoundary::CURRENT_ROW_RANGE) {
            frame_kind_out = wexpr.orders.empty() ? TENZZA_WIN_FRAME_FULL_PARTITION
                                                  : TENZZA_WIN_FRAME_RANGE_UNBOUNDED_TO_CURRENT;
            ext_frame_out.start_kind = static_cast<int32_t>(TENZZA_WIN_BOUND_UNBOUNDED_PRECEDING);
            ext_frame_out.end_kind = wexpr.orders.empty()
                                         ? static_cast<int32_t>(TENZZA_WIN_BOUND_UNBOUNDED_FOLLOWING)
                                         : static_cast<int32_t>(TENZZA_WIN_BOUND_CURRENT_ROW);
            return true;
        }

        frame_kind_out = TENZZA_WIN_FRAME_RANGE_BOUNDED;
        const Expression *ord_expr =
            (!wexpr.orders.empty() && wexpr.orders[0].expression)
                ? wexpr.orders[0].expression.get()
                : nullptr;
        const bool ord_desc =
            (!wexpr.orders.empty() && wexpr.orders[0].type == OrderType::DESCENDING);
        const LogicalType ord_type =
            (ord_expr != nullptr) ? ord_expr->return_type : LogicalType::BIGINT;
        bool start_f64 = false, end_f64 = false;

        switch (wexpr.start) {
        case WindowBoundary::UNBOUNDED_PRECEDING:
            ext_frame_out.start_kind = static_cast<int32_t>(TENZZA_WIN_BOUND_UNBOUNDED_PRECEDING);
            break;
        case WindowBoundary::EXPR_PRECEDING_RANGE:
            if (!wexpr.start_expr ||
                !TryExtractRangeOffsetM4(*wexpr.start_expr, ord_expr, true, ord_desc, ord_type,
                                         start_f64, ext_frame_out.start_offset_i64,
                                         ext_frame_out.start_offset_f64, fail_reason_out)) {
                return false;
            }
            ext_frame_out.start_kind = static_cast<int32_t>(TENZZA_WIN_BOUND_PRECEDING);
            break;
        case WindowBoundary::CURRENT_ROW_RANGE:
            ext_frame_out.start_kind = static_cast<int32_t>(TENZZA_WIN_BOUND_CURRENT_ROW);
            break;
        case WindowBoundary::EXPR_FOLLOWING_RANGE:
            if (!wexpr.start_expr ||
                !TryExtractRangeOffsetM4(*wexpr.start_expr, ord_expr, false, ord_desc, ord_type,
                                         start_f64, ext_frame_out.start_offset_i64,
                                         ext_frame_out.start_offset_f64, fail_reason_out)) {
                return false;
            }
            ext_frame_out.start_kind = static_cast<int32_t>(TENZZA_WIN_BOUND_FOLLOWING);
            break;
        default:
            fail_reason_out = "unsupported RANGE start boundary";
            return false;
        }

        switch (wexpr.end) {
        case WindowBoundary::EXPR_PRECEDING_RANGE:
            if (!wexpr.end_expr ||
                !TryExtractRangeOffsetM4(*wexpr.end_expr, ord_expr, true, ord_desc, ord_type,
                                         end_f64, ext_frame_out.end_offset_i64,
                                         ext_frame_out.end_offset_f64, fail_reason_out)) {
                return false;
            }
            ext_frame_out.end_kind = static_cast<int32_t>(TENZZA_WIN_BOUND_PRECEDING);
            break;
        case WindowBoundary::CURRENT_ROW_RANGE:
            ext_frame_out.end_kind = static_cast<int32_t>(TENZZA_WIN_BOUND_CURRENT_ROW);
            break;
        case WindowBoundary::EXPR_FOLLOWING_RANGE:
            if (!wexpr.end_expr ||
                !TryExtractRangeOffsetM4(*wexpr.end_expr, ord_expr, false, ord_desc, ord_type,
                                         end_f64, ext_frame_out.end_offset_i64,
                                         ext_frame_out.end_offset_f64, fail_reason_out)) {
                return false;
            }
            ext_frame_out.end_kind = static_cast<int32_t>(TENZZA_WIN_BOUND_FOLLOWING);
            break;
        case WindowBoundary::UNBOUNDED_FOLLOWING:
            ext_frame_out.end_kind = static_cast<int32_t>(TENZZA_WIN_BOUND_UNBOUNDED_FOLLOWING);
            break;
        default:
            fail_reason_out = "unsupported RANGE end boundary";
            return false;
        }

        if (start_f64 || end_f64 || ord_type.id() == LogicalTypeId::FLOAT ||
            ord_type.id() == LogicalTypeId::DOUBLE) {
            ext_frame_out.offset_is_float = 1u;
            if (!start_f64) {
                ext_frame_out.start_offset_f64 =
                    static_cast<double>(ext_frame_out.start_offset_i64);
            }
            if (!end_f64) {
                ext_frame_out.end_offset_f64 = static_cast<double>(ext_frame_out.end_offset_i64);
            }
        }
        return true;
    }

    // 4. ROWS frame (unbounded or bounded)
    if (IsRowsBoundaryKind(wexpr.start) || IsRowsBoundaryKind(wexpr.end)) {
        if (wexpr.start == WindowBoundary::UNBOUNDED_PRECEDING &&
            wexpr.end == WindowBoundary::CURRENT_ROW_ROWS) {
            frame_kind_out = TENZZA_WIN_FRAME_ROWS_UNBOUNDED_TO_CURRENT;
            ext_frame_out.start_kind = static_cast<int32_t>(TENZZA_WIN_BOUND_UNBOUNDED_PRECEDING);
            ext_frame_out.end_kind = static_cast<int32_t>(TENZZA_WIN_BOUND_CURRENT_ROW);
            return true;
        }
        frame_kind_out = TENZZA_WIN_FRAME_ROWS_BOUNDED;
        TenzzaWindowBoundedFrameSpec bspec;
        if (!TryParseBoundedRowsFrame(wexpr, bspec, fail_reason_out)) {
            return false;
        }
        ext_frame_out.start_kind = bspec.start_kind;
        ext_frame_out.end_kind = bspec.end_kind;
        ext_frame_out.start_offset_i64 = bspec.start_offset;
        ext_frame_out.end_offset_i64 = bspec.end_offset;
        return true;
    }

    fail_reason_out = "unsupported general SQL window frame combination";
    return false;
}

DeviceColumn ExecuteM4GeneralWindowExprOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                             const BoundWindowExpression &wexpr,
                                             TenzzaWindowFunc func_kind,
                                             TenzzaWindowFrameKind frame_kind,
                                             const TenzzaWindowExtFrameSpec &ext_frame_in) {
    CheckQueryCancelled(state.exec_ctx.client);
    CheckNonBinaryCollationOrThrow(wexpr);

    if (input.row_count == 0ULL) {
        state.RecordVariant("window.general_t1", "window_general_t1");
        return MakeEmptyColumnForType(wexpr.return_type, state.device_id);
    }

    DeviceTable work;
    work.row_count = input.row_count;
    work.device_id = state.device_id;

    TenzzaWindowSpec spec;
    std::memset(&spec, 0, sizeof(spec));
    spec.func_kind = static_cast<int32_t>(func_kind);
    spec.frame_kind = static_cast<int32_t>(frame_kind);
    spec.has_exclude_clause = (ext_frame_in.exclude_kind != TENZZA_WIN_EXCLUDE_NO_OTHERS) ? 1u : 0u;
    spec.ignore_nulls = ext_frame_in.ignore_nulls;
    spec.has_filter_clause = (wexpr.filter_expr != nullptr) ? 1u : 0u;

    auto bind_m4_keys = [&](bool ordered) -> uint32_t {
        const CompositeKeyLayout layout(ordered ? wexpr.orders.size() : wexpr.partitions.size());
        uint32_t *slots = ordered ? spec.order_col_idxs : spec.partition_col_idxs;
        auto column_at = [&](size_t i) -> DeviceColumn {
            const Expression &expr = ordered ? *wexpr.orders[i].expression : *wexpr.partitions[i];
            DeviceColumn col = EvaluateExprOnGpu(
                state, input, expr,
                ordered ? ExprLoweringSite::PROJECTION : ExprLoweringSite::GROUP_BY_KEY);
            if (col.IsNativeNested()) {
                col = EncodeNativeNestedSortKeyOnGpu(col, state.device_id);
            } else if (col.logical_type.id() == LogicalTypeId::INTERVAL ||
                       col.logical_type.id() == LogicalTypeId::TIME_TZ) {
                col = MakeTemporalComparisonKey(state, col);
            } else if (col.IsStoreRef() || col.IsTransientDict()) {
                EnsureFlatOnGpu(col, state.device_id);
            }
            return col;
        };
        auto flags_at = [&](size_t i) -> uint32_t {
            return ordered ? EncodeOrderFlagsM4(wexpr.orders[i].type, wexpr.orders[i].null_order)
                           : 0u;
        };
        for (size_t i = 0u; i < layout.Size(); ++i) {
            slots[i] = static_cast<uint32_t>(work.columns.size());
            if (ordered) {
                spec.order_flags[i] = layout.Flags(i, flags_at(layout.Begin(i)));
            }
            DeviceColumn projected =
                ProjectCompositeKey(state, input.row_count, layout, i, column_at, flags_at);
            if (projected.IsStoreRef() || projected.IsTransientDict()) {
                EnsureFlatOnGpu(projected, state.device_id);
            }
            work.columns.push_back(std::move(projected));
        }
        return static_cast<uint32_t>(layout.Size());
    };
    spec.num_partition_keys = bind_m4_keys(false);
    spec.num_order_keys = bind_m4_keys(true);

    const bool needs_val =
        (func_kind != TENZZA_WIN_ROW_NUMBER && func_kind != TENZZA_WIN_RANK &&
         func_kind != TENZZA_WIN_DENSE_RANK && func_kind != TENZZA_WIN_COUNT_STAR &&
         func_kind != TENZZA_WIN_PERCENT_RANK && func_kind != TENZZA_WIN_CUME_DIST);

    uint8_t decimal_post_scale = 0u;
    TenzzaDType val_dtype = TENZZA_DTYPE_I64;
    uint64_t init_varchar_cap = 0ULL;
    DeviceColumn indirect_payload;
    bool gather_indirect_payload = false;

    if (needs_val) {
        if (wexpr.children.empty() || !wexpr.children[0]) {
            throw InternalException("M4 general window missing required argument expression");
        }
        DeviceColumn vcol =
            EvaluateExprOnGpu(state, input, *wexpr.children[0], ExprLoweringSite::AGG_INPUT);
        LogicalType val_ltype = wexpr.children[0]->return_type;
        if (val_ltype.id() == LogicalTypeId::SQLNULL &&
            (func_kind == TENZZA_WIN_FIRST_VALUE || func_kind == TENZZA_WIN_LAST_VALUE ||
             func_kind == TENZZA_WIN_MIN || func_kind == TENZZA_WIN_MAX ||
             func_kind == TENZZA_WIN_SUM_I128 || func_kind == TENZZA_WIN_SUM_F64 ||
             func_kind == TENZZA_WIN_AVG || func_kind == TENZZA_WIN_AVG_TIME_TZ ||
             func_kind == TENZZA_WIN_AVG_INTERVAL)) {
            state.RecordVariant("window.general_t1", "window_general_t1");
            return MakeAllNullColumnOnGpu(wexpr.return_type, input.row_count, state.device_id);
        }
        if (val_ltype.id() == LogicalTypeId::DECIMAL) {
            const uint8_t dec_s = DecimalType::GetScale(val_ltype);
            if (func_kind == TENZZA_WIN_AVG && dec_s > 0u) {
                decimal_post_scale = dec_s;
            } else if (func_kind == TENZZA_WIN_SUM_F64 && dec_s > 0u) {
                vcol = CastColumnOnGpu(state, vcol, LogicalType::DOUBLE);
                val_ltype = LogicalType::DOUBLE;
            }
        }
        if (vcol.IsStoreRef() || vcol.IsTransientDict()) {
            EnsureFlatOnGpu(vcol, state.device_id);
        }
        val_dtype = vcol.dtype;
        if (val_dtype == TENZZA_DTYPE_VARCHAR) {
            init_varchar_cap = std::max<uint64_t>(256ULL, vcol.byte_count * 2ULL);
        }

        if (func_kind == TENZZA_WIN_LAG || func_kind == TENZZA_WIN_LEAD) {
            spec.lag_lead_offset = 1LL;
            bool use_row_id_lag_lead = false;
            DeviceColumn dyn_off_col;
            if (wexpr.offset_expr) {
                bool off_null = false;
                int64_t off_val = 1LL;
                if (!TryExtractConstInt64Local(state.exec_ctx.client, *wexpr.offset_expr, off_null,
                                               off_val)) {
                    dyn_off_col = EvaluateExprOnGpu(state, input, *wexpr.offset_expr,
                                                    ExprLoweringSite::PROJECTION);
                    if (dyn_off_col.logical_type != LogicalType::BIGINT) {
                        dyn_off_col = CastColumnOnGpu(state, dyn_off_col, LogicalType::BIGINT);
                    }
                    EnsureFlatOnGpu(dyn_off_col, state.device_id);
                    use_row_id_lag_lead = true;
                } else if (off_null) {
                    state.RecordVariant("window.general_t1", "window_general_t1");
                    return MakeAllNullColumnOnGpu(wexpr.return_type, input.row_count,
                                                  state.device_id);
                } else {
                    spec.lag_lead_offset = off_val;
                }
            }
            if (!use_row_id_lag_lead && wexpr.default_expr) {
                int64_t def_bits = 0LL;
                const bool def_is_null =
                    wexpr.default_expr->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT &&
                    wexpr.default_expr->Cast<BoundConstantExpression>().value.IsNull();
                if (!def_is_null) {
                    if (val_dtype != TENZZA_DTYPE_VARCHAR && !vcol.IsNativeNested() &&
                        TryExtractWindowDefaultBitsM4(*wexpr.default_expr, val_ltype, val_dtype,
                                                      def_bits)) {
                        spec.has_default_value = 1u;
                        spec.default_i64_or_bits = def_bits;
                    } else {
                        dyn_off_col = MakeConstantColumnOnGpu(
                            Value::BIGINT(spec.lag_lead_offset), LogicalType::BIGINT,
                            input.row_count, state.device_id);
                        use_row_id_lag_lead = true;
                    }
                }
            }
            if (use_row_id_lag_lead) {
                func_kind = (func_kind == TENZZA_WIN_LAG) ? TENZZA_WIN_LAG_ROW_ID
                                                          : TENZZA_WIN_LEAD_ROW_ID;
                spec.func_kind = static_cast<int32_t>(func_kind);
                gather_indirect_payload = true;
                indirect_payload = std::move(vcol);
                vcol = std::move(dyn_off_col);
                val_dtype = TENZZA_DTYPE_I64;
            }
        } else if ((func_kind == TENZZA_WIN_MIN || func_kind == TENZZA_WIN_MAX) &&
                   (val_ltype.id() == LogicalTypeId::INTERVAL || vcol.IsNativeNested())) {
            // Calendar INTERVAL compares normalized key while returning original components.
            // DuckDB 1.3.0 dispatches MIN/MAX(TIME_TZ) via PhysicalType::UINT64 raw bits.
            func_kind =
                (func_kind == TENZZA_WIN_MIN) ? TENZZA_WIN_MIN_ROW_ID : TENZZA_WIN_MAX_ROW_ID;
            spec.func_kind = static_cast<int32_t>(func_kind);
            gather_indirect_payload = true;
            indirect_payload = std::move(vcol);
            vcol = indirect_payload.IsNativeNested()
                       ? EncodeNativeNestedSortKeyOnGpu(indirect_payload, state.device_id)
                       : MakeTemporalComparisonKey(state, indirect_payload);
            EnsureFlatOnGpu(vcol, state.device_id);
            val_dtype = vcol.dtype;
        } else if (func_kind == TENZZA_WIN_NTH_ROW_ID && wexpr.children.size() >= 2u &&
                   wexpr.children[1]) {
            gather_indirect_payload = true;
            indirect_payload = std::move(vcol);
            vcol = EvaluateExprOnGpu(state, input, *wexpr.children[1],
                                     ExprLoweringSite::PROJECTION);
            if (vcol.logical_type != LogicalType::BIGINT) {
                vcol = CastColumnOnGpu(state, vcol, LogicalType::BIGINT);
            }
            if (vcol.IsStoreRef() || vcol.IsTransientDict()) {
                EnsureFlatOnGpu(vcol, state.device_id);
            }
            val_dtype = TENZZA_DTYPE_I64;
        }

        spec.value_col_idx = static_cast<uint32_t>(work.columns.size());
        work.columns.push_back(std::move(vcol));
    }

    if (work.columns.empty()) {
        work.columns.push_back(MakeConstantColumnOnGpu(
            Value::TINYINT(0), LogicalType::TINYINT, input.row_count, state.device_id));
    }

    TenzzaWindowExtFrameSpec ext_frame = ext_frame_in;
    DeviceBuffer filter_bits;
    const bool indirect_ignore_nulls =
        (func_kind == TENZZA_WIN_NTH_ROW_ID || func_kind == TENZZA_WIN_LAG_ROW_ID ||
         func_kind == TENZZA_WIN_LEAD_ROW_ID) &&
        ext_frame.ignore_nulls != 0u;
    if (indirect_ignore_nulls) {
        if (indirect_payload.has_nulls && !indirect_payload.valid_bits.Empty()) {
            ext_frame.d_filter_valid_bits_or_null = indirect_payload.valid_bits.As<uint64_t>();
        } else {
            ext_frame.d_filter_valid_bits_or_null = nullptr;
        }
        ext_frame.has_filter = 0u;
    } else if (wexpr.filter_expr != nullptr) {
        filter_bits =
            PackFilterExprToBitmaskOnGpu(state, input, *wexpr.filter_expr,
                                         ExprLoweringSite::AGG_FILTER);
        ext_frame.has_filter = 1u;
        ext_frame.d_filter_valid_bits_or_null = filter_bits.As<uint64_t>();
    } else {
        ext_frame.has_filter = 0u;
        ext_frame.d_filter_valid_bits_or_null = nullptr;
    }

    TenzzaDType kernel_out_dtype = TENZZA_DTYPE_I64;
    switch (func_kind) {
    case TENZZA_WIN_ROW_NUMBER:
    case TENZZA_WIN_RANK:
    case TENZZA_WIN_DENSE_RANK:
    case TENZZA_WIN_NTILE:
    case TENZZA_WIN_COUNT:
    case TENZZA_WIN_COUNT_STAR:
        kernel_out_dtype = TENZZA_DTYPE_I64;
        break;
    case TENZZA_WIN_SUM_I128:
        kernel_out_dtype = TENZZA_DTYPE_I128;
        break;
    case TENZZA_WIN_PERCENT_RANK:
    case TENZZA_WIN_CUME_DIST:
        kernel_out_dtype = TENZZA_DTYPE_F64;
        break;
    case TENZZA_WIN_SUM_F64:
        kernel_out_dtype = TENZZA_DTYPE_F64;
        break;
    case TENZZA_WIN_AVG: {
        const LogicalTypeId rid = wexpr.return_type.id();
        kernel_out_dtype = (rid == LogicalTypeId::TIME || rid == LogicalTypeId::TIMESTAMP ||
                            rid == LogicalTypeId::TIMESTAMP_TZ)
                               ? TENZZA_DTYPE_I64
                               : TENZZA_DTYPE_F64;
        break;
    }
    case TENZZA_WIN_AVG_TIME_TZ:
    case TENZZA_WIN_AVG_INTERVAL:
    case TENZZA_WIN_LAG:
    case TENZZA_WIN_LEAD:
    case TENZZA_WIN_MIN:
    case TENZZA_WIN_MAX:
    case TENZZA_WIN_FIRST_VALUE:
    case TENZZA_WIN_LAST_VALUE:
        kernel_out_dtype = val_dtype;
        break;
    case TENZZA_WIN_NTH_ROW_ID:
    case TENZZA_WIN_MIN_ROW_ID:
    case TENZZA_WIN_MAX_ROW_ID:
    case TENZZA_WIN_LAG_ROW_ID:
    case TENZZA_WIN_LEAD_ROW_ID:
        kernel_out_dtype = TENZZA_DTYPE_I32;
        break;
    default:
        throw NotImplementedException("Unsupported window function in tenzza_window_eval_general");
    }

    std::vector<TenzzaColumnView> work_views;
    const TenzzaTableDesc work_desc = work.BuildTableDesc(work_views);

    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasWindowGeneral()) {
        throw NotImplementedException(
            "tenzza_window_eval_general unavailable in libtenzza_engine");
    }

    uint64_t vcap = (kernel_out_dtype == TENZZA_DTYPE_VARCHAR)
                        ? std::max<uint64_t>(256ULL, init_varchar_cap)
                        : 0ULL;
    const uint64_t kMaxFlatVarcharCap = 0xF0000000ULL;
    const LogicalType alloc_ltype =
        gather_indirect_payload ? LogicalType::INTEGER : wexpr.return_type;
    for (int attempt = 0; attempt < 4; ++attempt) {
        DeviceColumn dst = AllocateDeviceColumn(alloc_ltype, kernel_out_dtype,
                                                input.row_count, vcap, true, state.device_id);
        TenzzaColumnView dst_view = dst.MakeMutableView();
        const int32_t rc =
            api.window_eval_general(&work_desc, &spec, &ext_frame, &dst_view, state.device_id);
        if (rc == TENZZA_WIN_ERR_BUFFER_TOO_SMALL && kernel_out_dtype == TENZZA_DTYPE_VARCHAR &&
            attempt < 3) {
            uint64_t next_cap = std::max<uint64_t>(dst_view.byte_count, vcap * 2ULL);
            if (next_cap > kMaxFlatVarcharCap) {
                next_cap = (dst_view.byte_count > vcap) ? dst_view.byte_count : kMaxFlatVarcharCap;
            }
            if (next_cap > vcap) {
                vcap = next_cap;
                continue;
            }
        }
        ThrowOnWindowStatus(rc);
        dst.row_count = dst_view.row_count;
        dst.byte_count = dst_view.byte_count;
        dst.has_nulls = (dst_view.has_nulls != 0u);
        if (kernel_out_dtype == TENZZA_DTYPE_VARCHAR) {
            EnsureVarcharLengthsOnGpu(dst, state.device_id);
        }
        state.RecordVariant("window.general_t1", "window_general_t1");
        state.RecordKernelLaunch(1ULL);

        if (gather_indirect_payload) {
            DeviceColumn eff_rids = m4_temporal_detail::CoalesceNullI32ToNegOne(state, dst);
            dst = GatherColumn(indirect_payload, eff_rids.data.As<int32_t>(), input.row_count, true,
                               state.device_id);
            state.RecordKernelLaunch(1ULL);
            if (func_kind == TENZZA_WIN_LAG_ROW_ID || func_kind == TENZZA_WIN_LEAD_ROW_ID) {
                dst = m4_temporal_detail::MuxLagLeadDefault(state, input, wexpr, eff_rids,
                                                            std::move(dst));
            }
        }
        if (decimal_post_scale > 0u) {
            dst = ScaleDecimalF64OnGpu(state, dst, decimal_post_scale);
        }
        TenzzaDType target_dt = dst.dtype;
        if (TryMapLogicalTypeToBridgeDType(wexpr.return_type, target_dt) &&
            dst.dtype != target_dt) {
            dst = CastColumnOnGpu(state, dst, wexpr.return_type);
        } else {
            dst.logical_type = wexpr.return_type;
        }
        return dst;
    }
    throw InternalException("tenzza_window_eval_general exceeded VARCHAR buffer resize attempts");
}

// ============================================================================
// 4. STRING_AGG / LIST_AGG / ARRAY_AGG & Multi-Point QUANTILE / MODE
// ============================================================================

bool TryExtractStringAggSeparator(const BoundAggregateExpression &agg_expr,
                                  std::string &sep_out, bool &sep_is_null_out) {
    sep_out = ",";
    sep_is_null_out = false;
    if (agg_expr.bind_info && agg_expr.function.serialize) {
        try {
            MemoryStream stream;
            {
                BinarySerializer serializer(stream);
                serializer.Begin();
                agg_expr.function.serialize(serializer, agg_expr.bind_info, agg_expr.function);
                serializer.End();
            }
            stream.Rewind();
            BinaryDeserializer deserializer(stream);
            deserializer.Begin();
            string sep;
            deserializer.ReadProperty(100, "separator", sep);
            deserializer.End();
            sep_out = sep;
            return true;
        } catch (...) {
            // Fall through to children[1] check or default ",".
        }
    }
    if (agg_expr.children.size() == 2u && agg_expr.children[1]) {
        Value v;
        if (!TryExtractConstValueNoClient(*agg_expr.children[1], v)) {
            return false;
        }
        if (v.IsNull()) {
            sep_is_null_out = true;
            sep_out.clear();
            return true;
        }
        if (v.type().id() != LogicalTypeId::VARCHAR) {
            return false;
        }
        sep_out = StringValue::Get(v);
        return true;
    }
    return agg_expr.children.size() == 1u;
}

bool TryExtractMultiQuantileParams(const BoundAggregateExpression &agg_expr,
                                   std::vector<double> &quantiles_out, bool &desc_out,
                                   std::string &fail_reason_out) {
    quantiles_out.clear();
    desc_out = false;
    fail_reason_out.clear();

    if (agg_expr.return_type.id() != LogicalTypeId::LIST) {
        fail_reason_out = "multi-quantile requires LIST return type";
        return false;
    }
    if (!agg_expr.bind_info || !agg_expr.function.serialize) {
        fail_reason_out = "missing QuantileBindData metadata for multi-quantile";
        return false;
    }
    try {
        MemoryStream stream;
        {
            BinarySerializer serializer(stream);
            serializer.Begin();
            agg_expr.function.serialize(serializer, agg_expr.bind_info, agg_expr.function);
            serializer.End();
        }
        stream.Rewind();
        BinaryDeserializer deserializer(stream);
        deserializer.Begin();
        vector<Value> raw_quantiles;
        vector<idx_t> order;
        bool desc = false;
        deserializer.ReadProperty(100, "quantiles", raw_quantiles);
        deserializer.ReadProperty(101, "order", order);
        deserializer.ReadProperty(102, "desc", desc);
        deserializer.End();

        if (raw_quantiles.empty()) {
            fail_reason_out = "empty quantile list is unsupported on GPU";
            return false;
        }
        quantiles_out.reserve(raw_quantiles.size());
        for (size_t i = 0u; i < raw_quantiles.size(); ++i) {
            if (raw_quantiles[i].IsNull()) {
                quantiles_out.push_back(std::numeric_limits<double>::quiet_NaN());
                continue;
            }
            const double q =
                raw_quantiles[i].DefaultCastAs(LogicalType::DOUBLE).GetValue<double>();
            if (!std::isfinite(q) || q < 0.0 || q > 1.0) {
                fail_reason_out = "multi-quantile fraction out of [0.0, 1.0] bounds";
                return false;
            }
            quantiles_out.push_back(q);
        }
        desc_out = desc;
        return true;
    } catch (...) {
        fail_reason_out = "failed to deserialize multi-quantile bind_info";
        return false;
    }
}

bool IsM4GeneralAggOp(TenzzaAggOpKind op) {
    return op == TENZZA_AGG_OP_STRING_AGG || op == TENZZA_AGG_OP_LIST_AGG ||
           op == TENZZA_AGG_OP_MULTI_QUANTILE_CONT || op == TENZZA_AGG_OP_MULTI_QUANTILE_DISC ||
           op == TENZZA_AGG_OP_MODE;
}

bool NodeHasM4GeneralAggregates(const ExecNode &node) {
    for (size_t i = 0u; i < node.extended_agg_specs.size(); ++i) {
        if (!IsM4GeneralAggOp(node.extended_agg_specs[i].agg_op)) {
            continue;
        }
        if (i < node.expressions.size() && node.expressions[i] &&
            node.expressions[i]->GetExpressionClass() == ExpressionClass::BOUND_AGGREGATE) {
            const BoundAggregateExpression &ba =
                node.expressions[i]->Cast<BoundAggregateExpression>();
            if (IsNonDoubleMultiQuantileCont(ba) || IsHllExtAggregate(ba)) {
                continue;
            }
        }
        return true;
    }
    return false;
}

DeviceTable ExecuteM4GeneralAggregateNode(ExecRuntimeState &state, const ExecNode &node,
                                          DeviceTable *precomputed_input_or_null) {
    CheckQueryCancelled(state.exec_ctx.client);
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();

    // Evaluate and compact input table once.
    DeviceTable input;
    if (precomputed_input_or_null != nullptr) {
        input = std::move(*precomputed_input_or_null);
    } else {
        input = ExecuteExecNode(state, *node.children[0]);
    }
    EnsureHostTableUploadedToGpu(state, input);
    EnsureCompactedOnGpu(input, state.device_id);

    const size_t num_keys = node.groups.size();
    const size_t num_aggs = node.expressions.size();

    // Handle 0-row input cleanly.
    if (input.row_count == 0ULL) {
        if (num_keys > 0u) {
            return MakeEmptyM4SchemaTable(node.output_types, node.output_bindings,
                                          state.device_id);
        }
        DeviceTable one_row;
        one_row.row_count = 1ULL;
        one_row.device_id = state.device_id;
        one_row.bindings = node.output_bindings;
        one_row.columns.reserve(num_aggs);
        for (size_t a = 0u; a < num_aggs; ++a) {
            const TenzzaAggOpKind aop =
                (a < node.extended_agg_specs.size()) ? node.extended_agg_specs[a].agg_op
                                                     : TENZZA_AGG_OP_COUNT_STAR;
            if (aop == TENZZA_AGG_OP_COUNT_STAR || aop == TENZZA_AGG_OP_COUNT ||
                aop == TENZZA_AGG_OP_COUNT_DISTINCT) {
                one_row.columns.push_back(MakeConstantColumnOnGpu(
                    Value::BIGINT(0), node.output_types[a], 1ULL, state.device_id));
            } else {
                one_row.columns.push_back(
                    MakeSingleNullColumnForType(node.output_types[a], state.device_id));
            }
        }
        return one_row;
    }

    // Partition aggregates into non-M4 (standard/extended) vs M4 general.
    std::vector<size_t> non_m4_indices;
    std::vector<size_t> m4_indices;
    for (size_t a = 0u; a < num_aggs; ++a) {
        if (a < node.extended_agg_specs.size() &&
            IsM4GeneralAggOp(node.extended_agg_specs[a].agg_op)) {
            m4_indices.push_back(a);
        } else {
            non_m4_indices.push_back(a);
        }
    }

    std::vector<DeviceColumn> out_key_cols;
    std::vector<DeviceColumn> out_agg_cols(num_aggs);
    uint64_t num_groups = 1ULL;
    DeviceBuffer d_group_ids;

    // Step 1: For grouped queries, deduplicate group keys + compute any non-M4 aggregates,
    //         then assign exact per-row d_group_ids[0..N-1] via GPU hash join + radix sort.
    if (num_keys > 0u || !non_m4_indices.empty()) {
        ExecNode base_node;
        base_node.kind = ExecNodeKind::AGGREGATE;
        base_node.group_index = node.group_index;
        base_node.aggregate_index = node.aggregate_index;
        base_node.groups.reserve(num_keys);
        for (size_t k = 0u; k < num_keys; ++k) {
            base_node.groups.push_back(node.groups[k]->Copy());
            base_node.output_bindings.push_back(node.output_bindings[k]);
            base_node.output_types.push_back(node.output_types[k]);
        }
        bool any_ext = false;
        bool any_filter = false;
        for (size_t i = 0u; i < non_m4_indices.size(); ++i) {
            const size_t a = non_m4_indices[i];
            base_node.expressions.push_back(node.expressions[a]->Copy());
            base_node.output_bindings.push_back(node.output_bindings[num_keys + a]);
            base_node.output_types.push_back(node.output_types[num_keys + a]);
            if (a < node.extended_agg_specs.size()) {
                base_node.extended_agg_specs.push_back(node.extended_agg_specs[a]);
                if (node.extended_agg_specs[a].is_extended_op) any_ext = true;
                if (node.extended_agg_specs[a].has_filter) any_filter = true;
            }
        }
        base_node.has_extended_aggs = any_ext || any_filter;
        base_node.has_agg_filters = any_filter;
        base_node.has_grouping_sets = false;
        base_node.has_estimated_cardinality = node.has_estimated_cardinality;
        base_node.estimated_cardinality = node.estimated_cardinality;

        DeviceTable input_share = ShareTable(input);
        DeviceTable base_out;
        if (base_node.has_extended_aggs) {
            if (!TryExecuteExtendedOrGroupingSetsAggregate(state, base_node, base_out,
                                                           &input_share)) {
                throw NotImplementedException(
                    "Mixed extended + M4 aggregate base execution failed");
            }
        } else {
            base_out = ops_detail::ExecuteAggregateNodeImpl(state, base_node, nullptr, nullptr,
                                                            &input_share);
        }
        EnsureHostTableUploadedToGpu(state, base_out);
        num_groups = base_out.row_count;

        out_key_cols.reserve(num_keys);
        for (size_t k = 0u; k < num_keys; ++k) {
            out_key_cols.push_back(std::move(base_out.columns[k]));
        }
        for (size_t i = 0u; i < non_m4_indices.size(); ++i) {
            out_agg_cols[non_m4_indices[i]] = std::move(base_out.columns[num_keys + i]);
        }

        if (num_keys > 0u) {
            if (num_groups == 0ULL) {
                return MakeEmptyM4SchemaTable(node.output_types, node.output_bindings,
                                              state.device_id);
            }
            std::vector<DeviceColumn> input_key_cols;
            input_key_cols.reserve(num_keys);
            for (size_t k = 0u; k < num_keys; ++k) {
                input_key_cols.push_back(EvaluateExprOnGpu(
                    state, input, *node.groups[k], ExprLoweringSite::GROUP_BY_KEY));
            }
            d_group_ids = ComputePerRowGroupIdsOnGpu(state, input_key_cols, out_key_cols,
                                                     input.row_count, num_groups);
        }
    }

    // Step 2: Evaluate each M4 Tier-1 general aggregate on GPU.
    for (size_t mi = 0u; mi < m4_indices.size(); ++mi) {
        const size_t a = m4_indices[mi];
        const ExecExtendedAggSpec &espec = node.extended_agg_specs[a];
        const BoundAggregateExpression &ba =
            node.expressions[a]->Cast<BoundAggregateExpression>();
        const LogicalType &ret_type = node.output_types[num_keys + a];
        CheckNonBinaryCollationOrThrow(ba);

        DeviceBuffer filter_bits;
        const uint64_t *filter_ptr = nullptr;
        if (ba.filter != nullptr) {
            filter_bits = PackFilterExprToBitmaskOnGpu(state, input, *ba.filter,
                                                       ExprLoweringSite::AGG_FILTER);
            filter_ptr = filter_bits.As<uint64_t>();
        }

        if (ba.children.empty() || !ba.children[0]) {
            throw InternalException("M4 aggregate missing required argument expression");
        }
        DeviceColumn val_col =
            EvaluateExprOnGpu(state, input, *ba.children[0], ExprLoweringSite::AGG_INPUT);
        if (espec.agg_op == TENZZA_AGG_OP_STRING_AGG &&
            val_col.logical_type.id() != LogicalTypeId::VARCHAR) {
            val_col = CastColumnOnGpu(state, val_col, LogicalType::VARCHAR);
        }
        if (val_col.IsStoreRef() || val_col.IsTransientDict()) {
            EnsureFlatOnGpu(val_col, state.device_id);
        }
        const TenzzaColumnView val_view = val_col.MakeView();

        if (espec.agg_op == TENZZA_AGG_OP_STRING_AGG || espec.agg_op == TENZZA_AGG_OP_LIST_AGG) {
            if (!api.HasAggStringList()) {
                throw NotImplementedException(
                    "tenzza_agg_string_list_eval unavailable in libtenzza_engine");
            }
            std::vector<DeviceColumn> order_cols_owned;
            std::vector<TenzzaColumnView> order_views;
            TenzzaStringListAggSpec sspec;
            std::memset(&sspec, 0, sizeof(sspec));
            sspec.row_count = input.row_count;
            sspec.num_groups = num_groups;
            sspec.d_group_ids_or_null = (num_keys > 0u) ? d_group_ids.As<uint32_t>() : nullptr;
            sspec.d_filter_bits_or_null = filter_ptr;
            sspec.value_col = &val_view;
            sspec.is_distinct = ba.IsDistinct() ? 1u : 0u;
            sspec.is_list_output = (espec.agg_op == TENZZA_AGG_OP_LIST_AGG) ? 1u : 0u;
            sspec.sep_is_null = espec.string_agg_sep_is_null ? 1u : 0u;
            sspec.preserve_null_elements = espec.preserve_null_elements ? 1u : 0u;
            sspec.h_sep_or_null =
                espec.string_agg_sep.empty() ? "" : espec.string_agg_sep.data();
            sspec.sep_len = static_cast<uint32_t>(espec.string_agg_sep.size());

            if (ba.order_bys && !ba.order_bys->orders.empty()) {
                const size_t n_ord = ba.order_bys->orders.size();
                if (n_ord > TENZZA_AGG_MAX_ORDER_KEYS) {
                    throw NotImplementedException(
                        "STRING_AGG / LIST_AGG ORDER BY exceeds 4 sort keys");
                }
                order_cols_owned.reserve(n_ord);
                order_views.reserve(n_ord);
                for (size_t o = 0u; o < n_ord; ++o) {
                    const BoundOrderByNode &ob = ba.order_bys->orders[o];
                    CheckNonBinaryCollationOrThrow(*ob.expression);
                    DeviceColumn ocol = EvaluateExprOnGpu(state, input, *ob.expression,
                                                          ExprLoweringSite::PROJECTION);
                    if (ocol.IsNativeNested()) {
                        ocol = EncodeNativeNestedSortKeyOnGpu(ocol, state.device_id);
                    } else if (ocol.logical_type.id() == LogicalTypeId::INTERVAL ||
                               ocol.logical_type.id() == LogicalTypeId::TIME_TZ) {
                        ocol = MakeTemporalComparisonKey(state, ocol);
                    } else if (ocol.IsStoreRef() || ocol.IsTransientDict()) {
                        EnsureFlatOnGpu(ocol, state.device_id);
                    }
                    order_cols_owned.push_back(std::move(ocol));
                    order_views.push_back(order_cols_owned.back().MakeView());
                    sspec.order_flags[o] = EncodeOrderFlagsM4(ob.type, ob.null_order);
                }
                sspec.num_order_cols = static_cast<uint32_t>(n_ord);
                sspec.order_cols = order_views.data();
            }

            TenzzaColumnView raw_out;
            std::memset(&raw_out, 0, sizeof(raw_out));
            DispatchAggStringList(sspec, raw_out, state.device_id);
            out_agg_cols[a] = AdoptNativeNestedColumn(raw_out, ret_type, state.device_id,
                                                      api.agg_free_nested_output);
            state.RecordVariant("agg.string_list_t1", "grouped_agg_string_list");
            state.RecordKernelLaunch(1ULL);
        } else {
            if (!api.HasAggMultiQuantileMode()) {
                throw NotImplementedException(
                    "tenzza_agg_multi_quantile_mode_eval unavailable in libtenzza_engine");
            }
            TenzzaMultiQuantileModeSpec mspec;
            std::memset(&mspec, 0, sizeof(mspec));
            mspec.row_count = input.row_count;
            mspec.num_groups = num_groups;
            mspec.d_group_ids_or_null = (num_keys > 0u) ? d_group_ids.As<uint32_t>() : nullptr;
            mspec.d_filter_bits_or_null = filter_ptr;
            mspec.value_col = &val_view;
            if (espec.agg_op == TENZZA_AGG_OP_MULTI_QUANTILE_CONT) {
                if (ret_type.id() != LogicalTypeId::LIST ||
                    ListType::GetChildType(ret_type).id() != LogicalTypeId::DOUBLE ||
                    val_col.logical_type.id() == LogicalTypeId::DECIMAL ||
                    val_col.logical_type.id() == LogicalTypeId::DATE ||
                    val_col.logical_type.id() == LogicalTypeId::TIMESTAMP ||
                    val_col.logical_type.id() == LogicalTypeId::TIMESTAMP_TZ ||
                    val_col.logical_type.id() == LogicalTypeId::TIME ||
                    val_col.logical_type.id() == LogicalTypeId::FLOAT) {
                    throw NotImplementedException(
                        "NATIVE_PLAN_UNAVAILABLE: QUANTILE_CONT list requires DOUBLE output child type");
                }
                mspec.mode_kind = static_cast<int32_t>(TENZZA_MQM_QUANTILE_CONT_LIST);
                mspec.num_quantiles = static_cast<uint32_t>(espec.multi_quantiles.size());
                mspec.h_quantiles_or_null =
                    espec.multi_quantiles.empty() ? nullptr : espec.multi_quantiles.data();
            } else if (espec.agg_op == TENZZA_AGG_OP_MULTI_QUANTILE_DISC) {
                if (ret_type.id() != LogicalTypeId::LIST ||
                    ListType::GetChildType(ret_type) != val_col.logical_type) {
                    throw NotImplementedException(
                        "NATIVE_PLAN_UNAVAILABLE: QUANTILE_DISC list output child type mismatch");
                }
                // DuckDB 1.3.0 QUANTILE_DISC(INTERVAL) compares normalized intervals while
                // preserving original calendar components; QUANTILE_DISC(TIME_TZ) dispatches
                // on raw PhysicalType::UINT64 bits (handled natively by TENZZA_MQM_QUANTILE_DISC_LIST).
                if (val_col.logical_type.id() == LogicalTypeId::INTERVAL) {
                    out_agg_cols[a] = m4_temporal_detail::RunTemporalMultiQuantileDisc(
                        state, val_col, (num_keys > 0u) ? &d_group_ids : nullptr, num_groups,
                        (filter_ptr != nullptr) ? &filter_bits : nullptr, espec.multi_quantiles,
                        ret_type);
                    state.RecordVariant("agg.multi_quantile_mode_t1",
                                        "grouped_agg_multi_quantile_mode");
                    state.RecordKernelLaunch(1ULL);
                    continue;
                }
                mspec.mode_kind = static_cast<int32_t>(TENZZA_MQM_QUANTILE_DISC_LIST);
                mspec.num_quantiles = static_cast<uint32_t>(espec.multi_quantiles.size());
                mspec.h_quantiles_or_null =
                    espec.multi_quantiles.empty() ? nullptr : espec.multi_quantiles.data();
            } else {
                mspec.mode_kind = static_cast<int32_t>(TENZZA_MQM_MODE);
                mspec.num_quantiles = 0u;
                mspec.h_quantiles_or_null = nullptr;
            }

            TenzzaColumnView raw_out;
            std::memset(&raw_out, 0, sizeof(raw_out));
            DispatchAggMultiQuantileMode(mspec, raw_out, state.device_id);
            DeviceColumn adopted = AdoptNativeNestedColumn(raw_out, ret_type, state.device_id,
                                                           api.agg_free_nested_output);
            if (!IsNativeNestedOrArrayType(ret_type)) {
                TenzzaDType want_dt = adopted.dtype;
                if (TryMapLogicalTypeToBridgeDType(ret_type, want_dt) &&
                    adopted.dtype != want_dt) {
                    adopted = CastColumnOnGpu(state, adopted, ret_type);
                } else {
                    adopted.logical_type = ret_type;
                }
            }
            out_agg_cols[a] = std::move(adopted);
            state.RecordVariant("agg.multi_quantile_mode_t1", "grouped_agg_multi_quantile_mode");
            state.RecordKernelLaunch(1ULL);
        }
    }

    DeviceTable out;
    out.row_count = num_groups;
    out.device_id = state.device_id;
    out.bindings = node.output_bindings;
    out.columns.reserve(num_keys + num_aggs);
    for (size_t k = 0u; k < num_keys; ++k) {
        out.columns.push_back(std::move(out_key_cols[k]));
    }
    for (size_t a = 0u; a < num_aggs; ++a) {
        out.columns.push_back(std::move(out_agg_cols[a]));
    }
    return out;
}

// ============================================================================
// 5. Sort-Merge Range Join (J7) & ASOF JOIN (J8)
// ============================================================================

bool TryExecuteRangeSortMergeJoinOnGpu(ExecRuntimeState &state, const DeviceTable &build_src,
                                       const DeviceTable &probe_src,
                                       const TenzzaTableDesc &build_desc,
                                       const TenzzaTableDesc &probe_desc,
                                       const TenzzaJoinPlanDesc &plan,
                                       uint64_t init_cap_pairs, DeviceBuffer &d_probe_ids,
                                       DeviceBuffer &d_build_ids,
                                       TenzzaJoinResultDesc &res_out) {
    (void)build_src;
    (void)probe_src;
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasJoinRangeSortMerge()) {
        return false;
    }

    uint64_t cap_pairs = std::max<uint64_t>(64ULL, init_cap_pairs);
    for (int attempt = 0; attempt < 8; ++attempt) {
        CheckQueryCancelled(state.exec_ctx.client);
        std::memset(&res_out, 0, sizeof(res_out));
        res_out.capacity_pairs = cap_pairs;
        d_probe_ids.Allocate(cap_pairs * sizeof(int32_t), state.device_id);
        d_build_ids.Allocate(cap_pairs * sizeof(int32_t), state.device_id);
        res_out.d_probe_row_ids_out = d_probe_ids.As<int32_t>();
        res_out.d_build_row_ids_out = d_build_ids.As<int32_t>();

        const int32_t rc =
            api.join_range_sort_merge(&build_desc, &probe_desc, &plan, &res_out, state.device_id);
        if (rc == TENZZA_JOIN_ERR_BUFFER_TOO_SMALL) {
            uint64_t next_cap = std::max<uint64_t>(res_out.out_match_count, cap_pairs * 2ULL);
            if (next_cap <= cap_pairs) {
                next_cap = cap_pairs + 1024ULL;
            }
            cap_pairs = next_cap;
            continue;
        }
        if (rc == TENZZA_JOIN_ERR_UNSUPPORTED) {
            if (state.forced_variant == "join.j7_sort_merge_range") {
                ThrowOnJoinStatus(rc);
            }
            return false;
        }
        ThrowOnJoinStatus(rc);
        res_out.executed_variant = static_cast<int32_t>(TENZZA_JOIN_VARIANT_J7_SORT_MERGE_RANGE);
        return true;
    }
    throw InternalException("tenzza_join_range_sort_merge exceeded buffer resize attempts");
}

DeviceTable ExecuteAsofJoinNode(ExecRuntimeState &state, const ExecNode &node) {
    CheckQueryCancelled(state.exec_ctx.client);
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasJoinAsof()) {
        throw NotImplementedException(
            "tenzza_join_asof_eval unavailable in libtenzza_engine");
    }

    DeviceTable lhs_table = ExecuteExecNode(state, *node.children[0]);
    DeviceTable rhs_table = ExecuteExecNode(state, *node.children[1]);
    EnsureHostTableUploadedToGpu(state, lhs_table);
    EnsureHostTableUploadedToGpu(state, rhs_table);
    EnsureCompactedOnGpu(lhs_table, state.device_id);
    EnsureCompactedOnGpu(rhs_table, state.device_id);

    TenzzaJoinKind join_kind = TENZZA_JOIN_INNER;
    bool flipped_sides = false;
    if (!TryMapDuckDbJoinType(node.join_type, join_kind, flipped_sides) || flipped_sides) {
        throw NotImplementedException("Unsupported JoinType in GPU ASOF JOIN");
    }
    if (join_kind != TENZZA_JOIN_INNER && join_kind != TENZZA_JOIN_LEFT &&
        join_kind != TENZZA_JOIN_RIGHT && join_kind != TENZZA_JOIN_FULL &&
        join_kind != TENZZA_JOIN_SEMI && join_kind != TENZZA_JOIN_ANTI) {
        throw NotImplementedException("ASOF JOIN only supports INNER, LEFT, RIGHT, FULL, SEMI, ANTI");
    }

    std::vector<DeviceColumn> probe_key_cols;
    std::vector<DeviceColumn> build_key_cols;
    std::vector<TenzzaColumnView> probe_views;
    std::vector<TenzzaColumnView> build_views;
    std::vector<TenzzaJoinKeySpec> equi_keys;
    uint32_t probe_asof_col_idx = 0u;
    uint32_t build_asof_col_idx = 0u;
    uint8_t asof_cmp_op = 0u;
    bool found_asof_cond = false;

    for (size_t k = 0u; k < node.join_conditions.size(); ++k) {
        const ExecJoinCondSpec &cond = node.join_conditions[k];
        CheckNonBinaryCollationOrThrow(*cond.left);
        CheckNonBinaryCollationOrThrow(*cond.right);

        TenzzaJoinRangeOp rop = TENZZA_JOIN_CMP_EQ;
        bool is_ndf = false;
        if (!TryMapDuckDbComparisonToJoinRangeOp(cond.comparison, rop, is_ndf)) {
            throw NotImplementedException("Unsupported ASOF join comparison operator");
        }

        DeviceColumn l_key =
            EvaluateExprOnGpu(state, lhs_table, *cond.left, ExprLoweringSite::JOIN_RESIDUAL);
        DeviceColumn r_key =
            EvaluateExprOnGpu(state, rhs_table, *cond.right, ExprLoweringSite::JOIN_RESIDUAL);
        if (l_key.IsNativeNested()) {
            l_key = EncodeNativeNestedSortKeyOnGpu(l_key, state.device_id);
        } else if (l_key.logical_type.id() == LogicalTypeId::INTERVAL ||
                   l_key.logical_type.id() == LogicalTypeId::TIME_TZ) {
            l_key = MakeTemporalComparisonKey(state, l_key);
        } else if (l_key.IsStoreRef() || l_key.IsTransientDict()) {
            EnsureFlatOnGpu(l_key, state.device_id);
        }
        if (r_key.IsNativeNested()) {
            r_key = EncodeNativeNestedSortKeyOnGpu(r_key, state.device_id);
        } else if (r_key.logical_type.id() == LogicalTypeId::INTERVAL ||
                   r_key.logical_type.id() == LogicalTypeId::TIME_TZ) {
            r_key = MakeTemporalComparisonKey(state, r_key);
        } else if (r_key.IsStoreRef() || r_key.IsTransientDict()) {
            EnsureFlatOnGpu(r_key, state.device_id);
        }
        if (l_key.dtype != r_key.dtype) {
            r_key = CastColumnOnGpu(state, r_key, l_key.logical_type);
        }

        const uint32_t p_idx = static_cast<uint32_t>(probe_key_cols.size());
        const uint32_t b_idx = static_cast<uint32_t>(build_key_cols.size());
        probe_key_cols.push_back(std::move(l_key));
        build_key_cols.push_back(std::move(r_key));

        if (rop == TENZZA_JOIN_CMP_EQ) {
            if (equi_keys.size() >= 15u) {
                throw NotImplementedException("ASOF JOIN exceeds 15 equality partition keys");
            }
            TenzzaJoinKeySpec ks;
            std::memset(&ks, 0, sizeof(ks));
            ks.build_col_idx = b_idx;
            ks.probe_col_idx = p_idx;
            ks.is_not_distinct_from = is_ndf ? 1u : 0u;
            ks.cmp_op = static_cast<uint8_t>(TENZZA_JOIN_CMP_EQ);
            equi_keys.push_back(ks);
        } else if (rop == TENZZA_JOIN_CMP_LT || rop == TENZZA_JOIN_CMP_LE ||
                   rop == TENZZA_JOIN_CMP_GT || rop == TENZZA_JOIN_CMP_GE) {
            if (found_asof_cond) {
                throw NotImplementedException("ASOF JOIN expects exactly 1 inequality condition");
            }
            found_asof_cond = true;
            probe_asof_col_idx = p_idx;
            build_asof_col_idx = b_idx;
            asof_cmp_op = static_cast<uint8_t>(rop);
        } else {
            throw NotImplementedException("Unsupported inequality operator in ASOF JOIN");
        }
    }
    if (!found_asof_cond) {
        throw NotImplementedException("ASOF JOIN missing inequality condition");
    }

    probe_views.reserve(probe_key_cols.size());
    for (size_t i = 0u; i < probe_key_cols.size(); ++i) {
        probe_views.push_back(probe_key_cols[i].MakeView());
    }
    build_views.reserve(build_key_cols.size());
    for (size_t i = 0u; i < build_key_cols.size(); ++i) {
        build_views.push_back(build_key_cols[i].MakeView());
    }

    TenzzaTableDesc probe_desc;
    std::memset(&probe_desc, 0, sizeof(probe_desc));
    probe_desc.num_cols = static_cast<uint32_t>(probe_views.size());
    probe_desc.row_count = lhs_table.row_count;
    probe_desc.cols = probe_views.empty() ? nullptr : probe_views.data();

    TenzzaTableDesc build_desc;
    std::memset(&build_desc, 0, sizeof(build_desc));
    build_desc.num_cols = static_cast<uint32_t>(build_views.size());
    build_desc.row_count = rhs_table.row_count;
    build_desc.cols = build_views.empty() ? nullptr : build_views.data();

    TenzzaAsofJoinPlanDesc aplan;
    std::memset(&aplan, 0, sizeof(aplan));
    aplan.join_kind = static_cast<int32_t>(join_kind);
    aplan.num_equi_keys = static_cast<uint32_t>(equi_keys.size());
    aplan.equi_keys_or_null = equi_keys.empty() ? nullptr : equi_keys.data();
    aplan.build_asof_col_idx = build_asof_col_idx;
    aplan.probe_asof_col_idx = probe_asof_col_idx;
    aplan.asof_cmp_op = asof_cmp_op;
    aplan.collation_is_non_binary = 0u;

    if (node.join_predicate != nullptr) {
        if (join_kind != TENZZA_JOIN_INNER && join_kind != TENZZA_JOIN_LEFT &&
            join_kind != TENZZA_JOIN_RIGHT && join_kind != TENZZA_JOIN_FULL) {
            throw NotImplementedException(
                "ASOF JOIN residual predicate only supports INNER, LEFT, RIGHT, FULL");
        }
        return ExecuteAsofJoinWithResidualOnGpu(state, node, lhs_table, rhs_table, join_kind,
                                                build_desc, probe_desc, aplan);
    }

    uint64_t cap_pairs = std::max<uint64_t>(
        64ULL, (join_kind == TENZZA_JOIN_RIGHT || join_kind == TENZZA_JOIN_FULL)
                   ? (lhs_table.row_count + rhs_table.row_count)
                   : lhs_table.row_count);
    DeviceBuffer d_probe_ids;
    DeviceBuffer d_build_ids;
    TenzzaJoinResultDesc jres;
    std::memset(&jres, 0, sizeof(jres));

    const bool probe_only = (join_kind == TENZZA_JOIN_SEMI || join_kind == TENZZA_JOIN_ANTI);
    for (int attempt = 0; attempt < 6; ++attempt) {
        CheckQueryCancelled(state.exec_ctx.client);
        std::memset(&jres, 0, sizeof(jres));
        jres.capacity_pairs = cap_pairs;
        d_probe_ids.Allocate(cap_pairs * sizeof(int32_t), state.device_id);
        jres.d_probe_row_ids_out = d_probe_ids.As<int32_t>();
        if (!probe_only) {
            d_build_ids.Allocate(cap_pairs * sizeof(int32_t), state.device_id);
            jres.d_build_row_ids_out = d_build_ids.As<int32_t>();
        }
        const int32_t rc =
            api.join_asof_eval(&build_desc, &probe_desc, &aplan, &jres, state.device_id);
        if (rc == TENZZA_JOIN_ERR_BUFFER_TOO_SMALL) {
            cap_pairs = std::max<uint64_t>(jres.out_match_count, cap_pairs * 2ULL);
            continue;
        }
        ThrowOnJoinStatus(rc);
        break;
    }

    state.RecordVariant("join.j8_asof", "hash_join_asof");
    state.RecordKernelLaunch(1ULL);

    const uint64_t out_rows = jres.out_match_count;
    if (out_rows == 0ULL) {
        return MakeEmptyM4SchemaTable(node.output_types, node.output_bindings, state.device_id);
    }

    DeviceTable out;
    out.row_count = out_rows;
    out.device_id = state.device_id;
    out.bindings = node.output_bindings;
    const bool lhs_nullable = (join_kind == TENZZA_JOIN_RIGHT || join_kind == TENZZA_JOIN_FULL);
    const bool rhs_nullable = (join_kind == TENZZA_JOIN_LEFT || join_kind == TENZZA_JOIN_FULL);

    auto append_gathered = [&](const DeviceTable &src, const vector<idx_t> &pmap,
                               const int32_t *d_ids, bool allow_null_sentinel) {
        if (pmap.empty()) {
            for (size_t c = 0u; c < src.columns.size(); ++c) {
                out.columns.push_back(GatherColumn(src.columns[c], d_ids, out_rows,
                                                   allow_null_sentinel, state.device_id));
            }
        } else {
            for (size_t i = 0u; i < pmap.size(); ++i) {
                out.columns.push_back(GatherColumn(src.columns[pmap[i]], d_ids, out_rows,
                                                   allow_null_sentinel, state.device_id));
            }
        }
    };

    append_gathered(lhs_table, node.left_projection_map, d_probe_ids.As<int32_t>(), lhs_nullable);
    if (!probe_only) {
        append_gathered(rhs_table, node.right_projection_map, d_build_ids.As<int32_t>(),
                        rhs_nullable);
    }
    return out;
}

} // namespace tenzza
} // namespace duckdb
