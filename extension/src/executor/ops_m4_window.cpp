// SPDX-License-Identifier: Apache-2.0
// M4 Tier-1 General Standard SQL Window GPU Executor (strict -std=c++11).
// Implements bounded RANGE/GROUPS, EXCLUDE {CURRENT ROW, GROUP, TIES},
// IGNORE NULLS, and Window FILTER (WHERE ...) over tenzza_window_eval_general.
// SC-08 compliant (uses CanonicalFuncName; zero raw function.name checks).

#include "executor/ops_m4_general.hpp"
#include "executor/ops_m4_internal.hpp"

#include "abi/column_bridge.hpp"
#include "abi/nested_column_bridge.hpp"
#include "abi/ops_dispatch.hpp"
#include "executor/cancel_bridge.hpp"
#include "executor/composite_keys.hpp"
#include "executor/ops_m4_temporal_helpers.hpp"
#include "plan/func_alias_canonical.hpp"
#include "planner/column_type.hpp"
#include "planner/fragment_pushdown.hpp"
#include "planner/fragment_tpch_ops.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/types/decimal.hpp"
#include "duckdb/common/types/hugeint.hpp"
#include "duckdb/common/types/interval.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_window_expression.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace duckdb {
namespace tenzza {

namespace {

bool TryExtractNonNegativeInt64OffsetM4(const Expression &expr, int64_t &out_val,
                                        std::string &fail_reason) {
    Value v;
    if (!m4_detail::TryExtractConstValueNoClient(expr, v) || v.IsNull()) {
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

bool TryExtractRangeOffsetM4(const Expression &offset_expr, const Expression *order_expr,
                             bool is_preceding, bool order_desc, const LogicalType &order_type,
                             bool &is_float_out, int64_t &i64_out, double &f64_out,
                             std::string &fail_reason) {
    const Expression *actual_offset = &offset_expr;
    // DuckDB's window binder rewrites RANGE boundary offsets into Cast(order_expr +/- offset, order_type).
    const Expression *unwrapped_bound = m4_detail::UnwrapSafeCastM4(&offset_expr);
    if (unwrapped_bound != nullptr &&
        unwrapped_bound->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
        const auto &bfn = unwrapped_bound->Cast<BoundFunctionExpression>();
        const std::string expected_op = (is_preceding != order_desc) ? "-" : "+";
        if (CanonicalFuncName(bfn) == expected_op && bfn.children.size() == 2u && bfn.children[0] &&
            bfn.children[1]) {
            const Expression *lhs_base = m4_detail::UnwrapSafeCastM4(bfn.children[0].get());
            const Expression *ord_base = m4_detail::UnwrapSafeCastM4(order_expr);
            if (lhs_base != nullptr && ord_base != nullptr && lhs_base->Equals(*ord_base)) {
                actual_offset = bfn.children[1].get();
            }
        }
    }
    Value v;
    if (!m4_detail::TryExtractConstValueNoClient(*actual_offset, v) || v.IsNull()) {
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
    if (!m4_detail::TryExtractConstValueNoClient(expr, v) || v.IsNull()) {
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

} // namespace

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
        return m4_detail::MakeEmptyColumnForType(wexpr.return_type, state.device_id);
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
            return ordered ? m4_detail::EncodeOrderFlagsM4(wexpr.orders[i].type, wexpr.orders[i].null_order)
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
                if (!m4_detail::TryExtractConstInt64Local(state.exec_ctx.client, *wexpr.offset_expr, off_null,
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
            m4_detail::PackFilterExprToBitmaskOnGpu(state, input, *wexpr.filter_expr,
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

} // namespace tenzza
} // namespace duckdb
