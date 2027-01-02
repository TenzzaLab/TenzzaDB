// SPDX-License-Identifier: Apache-2.0
// Aggregate semantics and ranking changes are licensed under LicenseRef-MITNAR-1.0.
// Pure planner-side extended operator classifiers, window frame/range/default AST
// extractors, aggregate capability/distinct/HLL/relational-ext/temporal validators,
// and ExecNode IR builders (Slice S-5B1d).
// Strict -std=c++11; ZERO executor/ or optimizer/ includes (SC-12); ZERO SC-08 violations.

#include "planner/extended_op_classifiers.hpp"
#include "../../../engine/common/semantics/quantile_list.hpp"

#include "abi/column_bridge.hpp"
#include "abi/m6_longtail_loader.hpp"
#include "compat/duckdb_host_cast.hpp"
#include "plan/func_alias_canonical.hpp"
#include "planner/column_type.hpp"
#include "planner/expr_ast_analysis.hpp"
#include "planner/expr_program_lowerer.hpp"
#include "planner/fd_strip_and_rewriters.hpp"
#include "planner/fragment_tpch_ops.hpp"
#include "storage/tzdb_store.hpp"
#include "storage/tzdb_table_function.hpp"
#include "tenzza_sort_api.h"

#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/serializer/binary_deserializer.hpp"
#include "duckdb/common/serializer/binary_serializer.hpp"
#include "duckdb/common/serializer/memory_stream.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/decimal.hpp"
#include "duckdb/common/types/hugeint.hpp"
#include "duckdb/common/types/interval.hpp"
#include "duckdb/common/types/string_type.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/execution/expression_executor.hpp"
#include "duckdb/function/aggregate_function.hpp"
#include "duckdb/function/create_sort_key.hpp"
#include "duckdb/function/table/table_scan.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/planner/bound_result_modifier.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/storage/statistics/numeric_stats.hpp"
#include "duckdb/common/sort/partition_state.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace duckdb {
namespace tenzza {

namespace {

const Expression *UnwrapSafeCastAst(const Expression *e) {
    for (int d = 0; e && d < 8 && e->GetExpressionClass() == ExpressionClass::BOUND_CAST; ++d) {
        const BoundCastExpression &bc = e->Cast<BoundCastExpression>();
        if (bc.try_cast || !bc.child) break;
        e = bc.child.get();
    }
    return e;
}

bool TryExtractConstValueNoClientAst(const Expression &expr, Value &out_val) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
        out_val = expr.Cast<BoundConstantExpression>().value; return true;
    }
    const Expression *u = UnwrapSafeCastAst(&expr);
    if (!u || u->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) return false;
    const Value &raw = u->Cast<BoundConstantExpression>().value;
    if (raw.IsNull()) { out_val = raw; return true; }
    try { out_val = raw.DefaultCastAs(expr.return_type); } catch (...) { out_val = raw; }
    return true;
}

bool TryExtractNonNegativeInt64OffsetM4(const Expression &expr, int64_t &out_val, std::string &fail_reason) {
    Value v;
    if (!TryExtractConstValueNoClientAst(expr, v) || v.IsNull()) {
        fail_reason = "window frame bound offset must be a non-null constant"; return false;
    }
    if (!v.type().IsIntegral()) {
        fail_reason = "ROWS/GROUPS window frame offset must be an integer constant"; return false;
    }
    try {
        const int64_t iv = v.DefaultCastAs(LogicalType::BIGINT).GetValue<int64_t>();
        if (iv < 0LL) { fail_reason = "window frame offset cannot be negative"; return false; }
        out_val = iv; return true;
    } catch (...) { fail_reason = "window frame offset out of BIGINT range"; return false; }
}

bool TryExtractRangeOffsetM4(const Expression &offset_expr, const Expression *order_expr,
                             bool is_preceding, bool order_desc, const LogicalType &order_type,
                             bool &is_float_out, int64_t &i64_out, double &f64_out, std::string &fail_reason) {
    const Expression *actual_offset = &offset_expr;
    const Expression *unwrapped_bound = UnwrapSafeCastAst(&offset_expr);
    if (unwrapped_bound != nullptr && unwrapped_bound->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
        const auto &bfn = unwrapped_bound->Cast<BoundFunctionExpression>();
        const std::string expected_op = (is_preceding != order_desc) ? "-" : "+";
        if (CanonicalFuncName(bfn) == expected_op && bfn.children.size() == 2u && bfn.children[0] && bfn.children[1]) {
            const Expression *lhs_base = UnwrapSafeCastAst(bfn.children[0].get());
            const Expression *ord_base = UnwrapSafeCastAst(order_expr);
            if (lhs_base != nullptr && ord_base != nullptr && lhs_base->Equals(*ord_base)) actual_offset = bfn.children[1].get();
        }
    }
    Value v;
    if (!TryExtractConstValueNoClientAst(*actual_offset, v) || v.IsNull()) {
        fail_reason = "bounded RANGE offset must be a non-null constant"; return false;
    }
    const LogicalTypeId oid = order_type.id(), vid = v.type().id();

    if (oid == LogicalTypeId::FLOAT || oid == LogicalTypeId::DOUBLE) {
        try {
            const double dv = v.DefaultCastAs(LogicalType::DOUBLE).GetValue<double>();
            if (!std::isfinite(dv) || dv < 0.0) {
                fail_reason = "bounded RANGE floating-point offset must be finite and non-negative"; return false;
            }
            is_float_out = true; f64_out = dv; i64_out = 0LL; return true;
        } catch (...) { fail_reason = "failed to convert RANGE offset to DOUBLE"; return false; }
    }

    if (order_type.IsIntegral() && oid != LogicalTypeId::HUGEINT && oid != LogicalTypeId::UHUGEINT) {
        if (vid == LogicalTypeId::FLOAT || vid == LogicalTypeId::DOUBLE) {
            const double dv = v.GetValue<double>();
            if (!std::isfinite(dv) || dv < 0.0) { fail_reason = "bounded RANGE offset must be non-negative"; return false; }
            is_float_out = true; f64_out = dv; i64_out = 0LL; return true;
        }
        try {
            const int64_t iv = v.DefaultCastAs(LogicalType::BIGINT).GetValue<int64_t>();
            if (iv < 0LL) { fail_reason = "bounded RANGE integer offset cannot be negative"; return false; }
            is_float_out = false; i64_out = iv; f64_out = static_cast<double>(iv); return true;
        } catch (...) { fail_reason = "bounded RANGE integer offset out of BIGINT range"; return false; }
    }

    if (oid == LogicalTypeId::DECIMAL) {
        try {
            Value cast_dec = v.DefaultCastAs(order_type);
            int64_t raw_scaled = 0LL;
            switch (order_type.InternalType()) {
            case PhysicalType::INT16: raw_scaled = static_cast<int64_t>(cast_dec.GetValueUnsafe<int16_t>()); break;
            case PhysicalType::INT32: raw_scaled = static_cast<int64_t>(cast_dec.GetValueUnsafe<int32_t>()); break;
            case PhysicalType::INT64: raw_scaled = cast_dec.GetValueUnsafe<int64_t>(); break;
            case PhysicalType::INT128: {
                const hugeint_t h = cast_dec.GetValueUnsafe<hugeint_t>();
                if (h.upper < 0LL) { fail_reason = "bounded RANGE DECIMAL offset cannot be negative"; return false; }
                if (h.upper > 0LL || h.lower > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
                    fail_reason = "bounded RANGE wide DECIMAL offset exceeds int64 scalar range"; return false;
                }
                raw_scaled = static_cast<int64_t>(h.lower); break;
            }
            default: fail_reason = "unsupported DECIMAL physical width in bounded RANGE"; return false;
            }
            if (raw_scaled < 0LL) { fail_reason = "bounded RANGE DECIMAL offset cannot be negative"; return false; }
            is_float_out = false; i64_out = raw_scaled; f64_out = 0.0; return true;
        } catch (...) { fail_reason = "failed to rescale bounded RANGE DECIMAL offset"; return false; }
    }

    if (oid == LogicalTypeId::DATE) {
        if (vid == LogicalTypeId::INTERVAL) {
            const interval_t iv = IntervalValue::Get(v);
            if (iv.months != 0 || iv.micros != 0 || iv.days < 0) {
                fail_reason = "DATE RANGE INTERVAL offset must have months==0, micros==0, days>=0"; return false;
            }
            is_float_out = false; i64_out = static_cast<int64_t>(iv.days); f64_out = 0.0; return true;
        }
        if (v.type().IsIntegral()) {
            const int64_t days = v.DefaultCastAs(LogicalType::BIGINT).GetValue<int64_t>();
            if (days < 0LL) { fail_reason = "DATE RANGE integer offset cannot be negative"; return false; }
            is_float_out = false; i64_out = days; f64_out = 0.0; return true;
        }
        fail_reason = "unsupported DATE RANGE offset type: " + v.type().ToString(); return false;
    }

    if (oid == LogicalTypeId::TIMESTAMP || oid == LogicalTypeId::TIMESTAMP_TZ || oid == LogicalTypeId::TIME ||
        oid == LogicalTypeId::TIMESTAMP_MS || oid == LogicalTypeId::TIMESTAMP_SEC || oid == LogicalTypeId::TIMESTAMP_NS) {
        if (vid != LogicalTypeId::INTERVAL) { fail_reason = "TIMESTAMP/TIME bounded RANGE requires INTERVAL offset"; return false; }
        const interval_t iv = IntervalValue::Get(v);
        if (iv.months != 0) { fail_reason = "calendar-month INTERVAL offset in bounded RANGE is unsupported on GPU"; return false; }
        const int64_t micros_per_day = 86400LL * 1000000LL;
        const int64_t max_safe_days = std::numeric_limits<int64_t>::max() / micros_per_day;
        const int64_t days64 = static_cast<int64_t>(iv.days);
        if (days64 < -max_safe_days || days64 > max_safe_days) {
            fail_reason = "bounded RANGE INTERVAL days offset overflows int64 microseconds"; return false;
        }
        const int64_t day_micros = days64 * micros_per_day;
        if ((iv.micros > 0LL && day_micros > std::numeric_limits<int64_t>::max() - iv.micros) ||
            (iv.micros < 0LL && day_micros < std::numeric_limits<int64_t>::min() - iv.micros)) {
            fail_reason = "bounded RANGE INTERVAL total microseconds overflow int64"; return false;
        }
        const int64_t total_micros = day_micros + iv.micros;
        if (total_micros < 0LL) { fail_reason = "bounded RANGE INTERVAL offset cannot be negative"; return false; }
        int64_t units = total_micros;
        if (oid == LogicalTypeId::TIMESTAMP_MS) {
            if (total_micros % 1000LL != 0LL) { fail_reason = "sub-millisecond RANGE offset for TIMESTAMP_MS"; return false; }
            units = total_micros / 1000LL;
        } else if (oid == LogicalTypeId::TIMESTAMP_SEC) {
            if (total_micros % 1000000LL != 0LL) { fail_reason = "sub-second RANGE offset for TIMESTAMP_S"; return false; }
            units = total_micros / 1000000LL;
        } else if (oid == LogicalTypeId::TIMESTAMP_NS) {
            if (total_micros > std::numeric_limits<int64_t>::max() / 1000LL) { fail_reason = "TIMESTAMP_NS RANGE offset overflows int64"; return false; }
            units = total_micros * 1000LL;
        }
        is_float_out = false; i64_out = units; f64_out = 0.0; return true;
    }
    fail_reason = "unsupported ORDER BY type for bounded RANGE window: " + order_type.ToString();
    return false;
}

bool IsRangeBoundaryKind(WindowBoundary b) {
    return b == WindowBoundary::CURRENT_ROW_RANGE || b == WindowBoundary::EXPR_PRECEDING_RANGE ||
           b == WindowBoundary::EXPR_FOLLOWING_RANGE;
}
bool IsRowsBoundaryKind(WindowBoundary b) {
    return b == WindowBoundary::CURRENT_ROW_ROWS || b == WindowBoundary::EXPR_PRECEDING_ROWS ||
           b == WindowBoundary::EXPR_FOLLOWING_ROWS;
}
bool IsCoreNativeWindowAggName(const std::string &l, size_t n) {
    return l == "count_star" || (l == "count" && n <= 1u) || l == "sum" || l == "sum_no_overflow" ||
           l == "avg" || l == "min" || l == "max";
}
inline std::string CanonicalWindowAggName(const BoundWindowExpression &win) {
    return win.aggregate ? CanonicalizeDuckDbFuncName(win.aggregate->name) : std::string();
}

bool CheckWindowBinaryCollation(const BoundWindowExpression &w, std::string &fail) {
    std::string bad;
    if (HasNonBinaryVarcharCollationInType(w.return_type, bad)) { fail = "NON_BINARY_COLLATION in window return type: " + bad; return false; }
    auto chk = [&](const Expression *e, const char *ctx) -> bool {
        if (e && HasNonBinaryVarcharCollationInExpr(*e, bad)) { fail = std::string("NON_BINARY_COLLATION in window ") + ctx + ": " + bad; return false; }
        return true;
    };
    for (size_t i = 0u; i < w.partitions.size(); ++i) if (!chk(w.partitions[i].get(), "PARTITION BY")) return false;
    for (size_t i = 0u; i < w.orders.size(); ++i) if (!chk(w.orders[i].expression.get(), "ORDER BY")) return false;
    for (size_t i = 0u; i < w.children.size(); ++i) if (!chk(w.children[i].get(), "argument")) return false;
    for (size_t i = 0u; i < w.arg_orders.size(); ++i) if (!chk(w.arg_orders[i].expression.get(), "arg ORDER BY")) return false;
    return chk(w.filter_expr.get(), "FILTER") && chk(w.start_expr.get(), "start_expr") && chk(w.end_expr.get(), "end_expr");
}

bool IsDateTruncTemporalRetId(LogicalTypeId id) {
    return id == LogicalTypeId::DATE || id == LogicalTypeId::TIMESTAMP || id == LogicalTypeId::TIMESTAMP_TZ ||
           id == LogicalTypeId::TIMESTAMP_SEC || id == LogicalTypeId::TIMESTAMP_MS || id == LogicalTypeId::TIMESTAMP_NS;
}
bool IsSubDayDateTruncUnit(const std::string &lu) {
    return lu == "second" || lu == "epoch" || lu == "minute" || lu == "hour";
}
bool IsCalendarDateTruncUnit(const std::string &lu) {
    static const char *const kCal[] = {
        "day", "dow", "isodow", "doy", "julian", "week", "yearweek", "month", "quarter", "year",
        "isoyear", "decade", "century", "millennium"};
    for (size_t i = 0u; i < sizeof(kCal) / sizeof(kCal[0]); ++i) if (lu == kCal[i]) return true;
    return false;
}

} // namespace

// 0. Shared Pure AST, Binding, Spec & ExecNode IR Helpers

void CollectExprColumnBindings(const Expression &expr, std::unordered_set<uint64_t> &keys_out) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        const auto &r = expr.Cast<BoundColumnRefExpression>();
        keys_out.insert((static_cast<uint64_t>(r.binding.table_index) << 32u) | static_cast<uint64_t>(r.binding.column_index));
        return;
    }
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &c) { CollectExprColumnBindings(c, keys_out); });
}

idx_t PickNextSyntheticTableIndex(const vector<ColumnBinding> &bindings, idx_t floor_idx, idx_t offset) {
    idx_t m = floor_idx;
    for (size_t i = 0u; i < bindings.size(); ++i) if (bindings[i].table_index >= m) m = bindings[i].table_index + 1ULL;
    return m + offset;
}

ExecExtendedAggSpec BuildExecExtendedAggSpecFromDesc(const ExtendedAggItemDesc &cls, bool force_extended_op) {
    ExecExtendedAggSpec sp;
    sp.agg_op = cls.agg_op; sp.is_extended_op = force_extended_op ? true : cls.is_extended_op;
    sp.is_distinct = cls.is_distinct; sp.is_first_any_value = cls.is_first_any_value;
    sp.has_filter = cls.has_filter; sp.has_order_arg = cls.has_order_arg; sp.is_quantile = cls.is_quantile;
    sp.order_col_is_non_binary_collation = cls.order_col_is_non_binary_collation;
    sp.order_col_idx = cls.ext_spec.order_col_idx; sp.quantile_q = cls.quantile_q; sp.quantile_desc = cls.quantile_desc;
    sp.ext_spec = cls.ext_spec; sp.is_m4_general_agg = cls.is_m4_general_agg;
    sp.string_agg_sep = cls.string_agg_sep; sp.string_agg_sep_is_null = cls.string_agg_sep_is_null;
    sp.preserve_null_elements = cls.preserve_null_elements;
    sp.multi_quantiles = cls.multi_quantiles; sp.multi_quantile_desc = cls.multi_quantile_desc;
    return sp;
}

static bool IsStreamingWindow(const BoundWindowExpression &w) {
    return w.orders.empty() && w.partitions.empty() && w.arg_orders.empty() && !w.ignore_nulls &&
           w.exclude_clause == WindowExcludeMode::NO_OTHER && w.start == WindowBoundary::UNBOUNDED_PRECEDING &&
           w.end == WindowBoundary::CURRENT_ROW_ROWS;
}

int32_t StreamingQuantileKind(const BoundWindowExpression &w, std::vector<double> &params) {
    namespace q = ::tenzza::common::quantile;
    if (!w.aggregate || w.distinct || !IsStreamingWindow(w) || w.children.size() != 1u || !w.children[0])
        return 0;
    const auto type = w.children[0]->return_type.id();
    if (type != LogicalTypeId::DOUBLE && type != LogicalTypeId::FLOAT) return 0;
    ExtendedAggItemDesc cls;
    if (!TryClassifyExtendedAggregate(*BuildWindowBoundAggExpr(w), cls, true) || !cls.is_quantile) return 0;
    const bool scalar = w.return_type.id() != LogicalTypeId::LIST;
    const bool continuous = cls.agg_op == TENZZA_AGG_OP_QUANTILE_CONT ||
                            cls.agg_op == TENZZA_AGG_OP_MULTI_QUANTILE_CONT;
    if (scalar) {
        const std::vector<TenzzaAggExtSpec> rank(1u, cls.ext_spec);
        if (!q::EncodeList(rank, std::vector<uint32_t>(1u, 0u), params))
            throw InternalException("Invalid streaming quantile rank");
    } else {
        if (!cls.is_m4_general_agg) return 0;
        params.swap(cls.multi_quantiles);
    }
    const auto kind = continuous ? TENZZA_MQM_QUANTILE_CONT_LIST : TENZZA_MQM_QUANTILE_DISC_LIST;
    return q::BoundListKind(kind, scalar ? cls.quantile_desc : cls.multi_quantile_desc, cls.ext_spec) |
           q::kStreaming | (scalar ? q::kScalarResult : 0);
}

void BuildWindowGroupedAggExecNode(unique_ptr<BoundAggregateExpression> ba, const LogicalType &ret_type,
                                   idx_t synth_tbl, uint64_t num_groups, bool ungrouped,
                                   const char *err_prefix, ExecNode &out_node,
                                   const BoundWindowExpression *frame) {
    ExtendedAggItemDesc cls;
    if (!TryClassifyExtendedAggregate(*ba, cls, true)) throw NotImplementedException(std::string(err_prefix) + cls.fail_reason);
    if (cls.is_quantile && !ba->IsDistinct() && !ba->children.empty() && ba->children[0]) {
        // StreamingWindow accepts running totals only, before redundant
        // argument ordering is removed by the ordinary window executor.
        const bool streaming = frame && IsStreamingWindow(*frame);
        if (ba->function.order_dependent == AggregateOrderDependent::NOT_ORDER_DEPENDENT)
            ba->order_bys.reset();
        const auto input = ba->children[0]->return_type.id();
        if (frame && !streaming && !ba->order_bys && (input == LogicalTypeId::FLOAT || input == LogicalTypeId::DOUBLE))
            ::tenzza::common::quantile::BindWindowFrame(cls.ext_spec);
    }
    out_node = ExecNode();
    out_node.kind = ExecNodeKind::AGGREGATE; out_node.has_extended_aggs = true;
    out_node.has_agg_filters = (ba->filter != nullptr);
    out_node.group_index = synth_tbl + 1ULL; out_node.aggregate_index = synth_tbl + 2ULL;
    out_node.has_estimated_cardinality = true; out_node.estimated_cardinality = num_groups;
    if (!ungrouped) {
        out_node.groups.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::BIGINT, ColumnBinding(synth_tbl, 0)));
        out_node.output_types.push_back(LogicalType::BIGINT);
        out_node.output_bindings.push_back(ColumnBinding(out_node.group_index, 0));
    }
    out_node.extended_agg_specs.push_back(BuildExecExtendedAggSpecFromDesc(cls, true));
    out_node.expressions.push_back(std::move(ba));
    out_node.output_types.push_back(ret_type);
    out_node.output_bindings.push_back(ColumnBinding(out_node.aggregate_index, 0));
}

// 1. M4 General Window Pure Classifiers & AST Extractors

bool TryExtractWindowDefaultBitsM4(const Expression &expr, const LogicalType &val_ltype,
                                   TenzzaDType val_dtype, int64_t &bits_out) {
    Value v;
    if (!TryExtractConstValueNoClientAst(expr, v) || v.IsNull()) return false;
    try {
        Value cv = (v.type() == val_ltype) ? v : v.DefaultCastAs(val_ltype);
        switch (val_dtype) {
        case TENZZA_DTYPE_I8: bits_out = static_cast<int64_t>(cv.GetValueUnsafe<int8_t>()); return true;
        case TENZZA_DTYPE_I16: bits_out = static_cast<int64_t>(cv.GetValueUnsafe<int16_t>()); return true;
        case TENZZA_DTYPE_I32: bits_out = static_cast<int64_t>(cv.GetValueUnsafe<int32_t>()); return true;
        case TENZZA_DTYPE_I64: bits_out = cv.GetValueUnsafe<int64_t>(); return true;
        case TENZZA_DTYPE_U8: bits_out = static_cast<int64_t>(cv.GetValueUnsafe<uint8_t>()); return true;
        case TENZZA_DTYPE_U16: bits_out = static_cast<int64_t>(cv.GetValueUnsafe<uint16_t>()); return true;
        case TENZZA_DTYPE_U32: bits_out = static_cast<int64_t>(cv.GetValueUnsafe<uint32_t>()); return true;
        case TENZZA_DTYPE_U64: { const uint64_t uv = cv.GetValueUnsafe<uint64_t>(); std::memcpy(&bits_out, &uv, sizeof(bits_out)); return true; }
        case TENZZA_DTYPE_BOOL: bits_out = cv.GetValueUnsafe<bool>() ? 1LL : 0LL; return true;
        case TENZZA_DTYPE_F32: { const float fv = cv.GetValueUnsafe<float>(); uint32_t fb = 0u; std::memcpy(&fb, &fv, sizeof(fb)); bits_out = static_cast<int64_t>(fb); return true; }
        case TENZZA_DTYPE_F64: { const double dv = cv.GetValueUnsafe<double>(); std::memcpy(&bits_out, &dv, sizeof(bits_out)); return true; }
        default: return false;
        }
    } catch (...) { return false; }
}

bool NeedsM4GeneralWindow(const BoundWindowExpression &wexpr) {
    if (wexpr.exclude_clause != WindowExcludeMode::NO_OTHER || wexpr.ignore_nulls || wexpr.filter_expr != nullptr) return true;
    if (IsGroupsBoundaryWindow(wexpr.start) || IsGroupsBoundaryWindow(wexpr.end)) return true;
    if (wexpr.start == WindowBoundary::EXPR_PRECEDING_RANGE || wexpr.start == WindowBoundary::EXPR_FOLLOWING_RANGE ||
        wexpr.end == WindowBoundary::EXPR_PRECEDING_RANGE || wexpr.end == WindowBoundary::EXPR_FOLLOWING_RANGE) return true;
    if (wexpr.start == WindowBoundary::CURRENT_ROW_RANGE) return true;
    return wexpr.end == WindowBoundary::CURRENT_ROW_RANGE && wexpr.start != WindowBoundary::UNBOUNDED_PRECEDING;
}

bool ClassifyM4GeneralWindowFrame(const BoundWindowExpression &wexpr, TenzzaWindowFrameKind &frame_kind_out,
                                  TenzzaWindowExtFrameSpec &ext_frame_out, std::string &fail_reason_out) {
    std::memset(&ext_frame_out, 0, sizeof(ext_frame_out));
    frame_kind_out = TENZZA_WIN_FRAME_UNSUPPORTED;
    fail_reason_out.clear();
    if (wexpr.distinct) { fail_reason_out = "window DISTINCT aggregate is unsupported on GPU"; return false; }
    if (!wexpr.arg_orders.empty()) { fail_reason_out = "window argument ORDER BY is unsupported on GPU"; return false; }
    if (wexpr.filter_expr != nullptr) {
        std::string bad_col;
        if (HasNonBinaryVarcharCollationInExpr(*wexpr.filter_expr, bad_col)) {
            fail_reason_out = "NON_BINARY_COLLATION in window FILTER clause: " + bad_col; return false;
        }
        if (wexpr.filter_expr->return_type.id() != LogicalTypeId::BOOLEAN) {
            fail_reason_out = "window FILTER clause must evaluate to BOOLEAN"; return false;
        }
        ext_frame_out.has_filter = 1u;
    }

    switch (wexpr.exclude_clause) {
    case WindowExcludeMode::NO_OTHER: ext_frame_out.exclude_kind = static_cast<int32_t>(TENZZA_WIN_EXCLUDE_NO_OTHERS); break;
    case WindowExcludeMode::CURRENT_ROW: ext_frame_out.exclude_kind = static_cast<int32_t>(TENZZA_WIN_EXCLUDE_CURRENT_ROW); break;
    case WindowExcludeMode::GROUP: ext_frame_out.exclude_kind = static_cast<int32_t>(TENZZA_WIN_EXCLUDE_GROUP); break;
    case WindowExcludeMode::TIES: ext_frame_out.exclude_kind = static_cast<int32_t>(TENZZA_WIN_EXCLUDE_TIES); break;
    default: fail_reason_out = "unknown window EXCLUDE mode"; return false;
    }
    ext_frame_out.ignore_nulls = wexpr.ignore_nulls ? 1u : 0u;

    if (wexpr.start == WindowBoundary::UNBOUNDED_PRECEDING && wexpr.end == WindowBoundary::UNBOUNDED_FOLLOWING) {
        frame_kind_out = TENZZA_WIN_FRAME_FULL_PARTITION;
        ext_frame_out.start_kind = static_cast<int32_t>(TENZZA_WIN_BOUND_UNBOUNDED_PRECEDING);
        ext_frame_out.end_kind = static_cast<int32_t>(TENZZA_WIN_BOUND_UNBOUNDED_FOLLOWING);
        return true;
    }

    if (IsGroupsBoundaryWindow(wexpr.start) || IsGroupsBoundaryWindow(wexpr.end)) {
        if (wexpr.orders.empty()) { fail_reason_out = "GROUPS window frame requires an ORDER BY clause"; return false; }
        frame_kind_out = TENZZA_WIN_FRAME_GROUPS_BOUNDED;
        auto parse_grp = [&](WindowBoundary b, const Expression *be, bool is_start, int32_t &kind_out, int64_t &off_out) -> bool {
            if (is_start && b == WindowBoundary::UNBOUNDED_PRECEDING) { kind_out = static_cast<int32_t>(TENZZA_WIN_BOUND_UNBOUNDED_PRECEDING); return true; }
            if (!is_start && b == WindowBoundary::UNBOUNDED_FOLLOWING) { kind_out = static_cast<int32_t>(TENZZA_WIN_BOUND_UNBOUNDED_FOLLOWING); return true; }
            if (b == WindowBoundary::CURRENT_ROW_GROUPS) { kind_out = static_cast<int32_t>(TENZZA_WIN_BOUND_CURRENT_ROW); return true; }
            if (b == WindowBoundary::EXPR_PRECEDING_GROUPS || b == WindowBoundary::EXPR_FOLLOWING_GROUPS) {
                if (!be || !TryExtractNonNegativeInt64OffsetM4(*be, off_out, fail_reason_out)) return false;
                kind_out = static_cast<int32_t>(b == WindowBoundary::EXPR_PRECEDING_GROUPS ? TENZZA_WIN_BOUND_PRECEDING : TENZZA_WIN_BOUND_FOLLOWING);
                return true;
            }
            fail_reason_out = is_start ? "unsupported GROUPS start boundary" : "unsupported GROUPS end boundary";
            return false;
        };
        return parse_grp(wexpr.start, wexpr.start_expr.get(), true, ext_frame_out.start_kind, ext_frame_out.start_offset_i64) &&
               parse_grp(wexpr.end, wexpr.end_expr.get(), false, ext_frame_out.end_kind, ext_frame_out.end_offset_i64);
    }

    if (IsRangeBoundaryKind(wexpr.start) || IsRangeBoundaryKind(wexpr.end)) {
        const bool has_offset_bound = IsRangeOffsetBoundaryWindow(wexpr.start) || IsRangeOffsetBoundaryWindow(wexpr.end);
        if (has_offset_bound && wexpr.orders.size() != 1u) {
            fail_reason_out = "bounded RANGE offset frame requires exactly 1 ORDER BY key"; return false;
        }
        if (!has_offset_bound && wexpr.start == WindowBoundary::UNBOUNDED_PRECEDING &&
            wexpr.end == WindowBoundary::CURRENT_ROW_RANGE) {
            frame_kind_out = wexpr.orders.empty() ? TENZZA_WIN_FRAME_FULL_PARTITION : TENZZA_WIN_FRAME_RANGE_UNBOUNDED_TO_CURRENT;
            ext_frame_out.start_kind = static_cast<int32_t>(TENZZA_WIN_BOUND_UNBOUNDED_PRECEDING);
            ext_frame_out.end_kind = static_cast<int32_t>(wexpr.orders.empty() ? TENZZA_WIN_BOUND_UNBOUNDED_FOLLOWING : TENZZA_WIN_BOUND_CURRENT_ROW);
            return true;
        }
        frame_kind_out = TENZZA_WIN_FRAME_RANGE_BOUNDED;
        const Expression *ord_expr = (!wexpr.orders.empty() && wexpr.orders[0].expression) ? wexpr.orders[0].expression.get() : nullptr;
        const bool ord_desc = (!wexpr.orders.empty() && wexpr.orders[0].type == OrderType::DESCENDING);
        const LogicalType ord_type = (ord_expr != nullptr) ? ord_expr->return_type : LogicalType::BIGINT;
        bool start_f64 = false, end_f64 = false;
        auto parse_rng = [&](WindowBoundary b, const Expression *be, bool is_start, int32_t &kind_out,
                             bool &is_f64, int64_t &i64_out, double &f64_out) -> bool {
            if (is_start && b == WindowBoundary::UNBOUNDED_PRECEDING) { kind_out = static_cast<int32_t>(TENZZA_WIN_BOUND_UNBOUNDED_PRECEDING); return true; }
            if (!is_start && b == WindowBoundary::UNBOUNDED_FOLLOWING) { kind_out = static_cast<int32_t>(TENZZA_WIN_BOUND_UNBOUNDED_FOLLOWING); return true; }
            if (b == WindowBoundary::CURRENT_ROW_RANGE) { kind_out = static_cast<int32_t>(TENZZA_WIN_BOUND_CURRENT_ROW); return true; }
            if (b == WindowBoundary::EXPR_PRECEDING_RANGE || b == WindowBoundary::EXPR_FOLLOWING_RANGE) {
                const bool prec = (b == WindowBoundary::EXPR_PRECEDING_RANGE);
                if (!be || !TryExtractRangeOffsetM4(*be, ord_expr, prec, ord_desc, ord_type, is_f64, i64_out, f64_out, fail_reason_out)) return false;
                kind_out = static_cast<int32_t>(prec ? TENZZA_WIN_BOUND_PRECEDING : TENZZA_WIN_BOUND_FOLLOWING);
                return true;
            }
            fail_reason_out = is_start ? "unsupported RANGE start boundary" : "unsupported RANGE end boundary";
            return false;
        };
        if (!parse_rng(wexpr.start, wexpr.start_expr.get(), true, ext_frame_out.start_kind, start_f64,
                       ext_frame_out.start_offset_i64, ext_frame_out.start_offset_f64) ||
            !parse_rng(wexpr.end, wexpr.end_expr.get(), false, ext_frame_out.end_kind, end_f64,
                       ext_frame_out.end_offset_i64, ext_frame_out.end_offset_f64)) return false;
        if (start_f64 || end_f64 || ord_type.id() == LogicalTypeId::FLOAT || ord_type.id() == LogicalTypeId::DOUBLE) {
            ext_frame_out.offset_is_float = 1u;
            if (!start_f64) ext_frame_out.start_offset_f64 = static_cast<double>(ext_frame_out.start_offset_i64);
            if (!end_f64) ext_frame_out.end_offset_f64 = static_cast<double>(ext_frame_out.end_offset_i64);
        }
        return true;
    }

    if (IsRowsBoundaryKind(wexpr.start) || IsRowsBoundaryKind(wexpr.end)) {
        if (wexpr.start == WindowBoundary::UNBOUNDED_PRECEDING && wexpr.end == WindowBoundary::CURRENT_ROW_ROWS) {
            frame_kind_out = TENZZA_WIN_FRAME_ROWS_UNBOUNDED_TO_CURRENT;
            ext_frame_out.start_kind = static_cast<int32_t>(TENZZA_WIN_BOUND_UNBOUNDED_PRECEDING);
            ext_frame_out.end_kind = static_cast<int32_t>(TENZZA_WIN_BOUND_CURRENT_ROW);
            return true;
        }
        frame_kind_out = TENZZA_WIN_FRAME_ROWS_BOUNDED;
        TenzzaWindowBoundedFrameSpec bspec;
        if (!TryParseBoundedRowsFrame(wexpr, bspec, fail_reason_out)) return false;
        ext_frame_out.start_kind = bspec.start_kind; ext_frame_out.end_kind = bspec.end_kind;
        ext_frame_out.start_offset_i64 = bspec.start_offset; ext_frame_out.end_offset_i64 = bspec.end_offset;
        return true;
    }
    fail_reason_out = "unsupported general SQL window frame combination";
    return false;
}

bool M4WindowFuncNeedsValueArg(TenzzaWindowFunc func_kind) {
    return func_kind != TENZZA_WIN_ROW_NUMBER && func_kind != TENZZA_WIN_RANK &&
           func_kind != TENZZA_WIN_DENSE_RANK && func_kind != TENZZA_WIN_COUNT_STAR &&
           func_kind != TENZZA_WIN_PERCENT_RANK && func_kind != TENZZA_WIN_CUME_DIST;
}

bool M4WindowReturnsAllNullOnSqlNullArg(TenzzaWindowFunc func_kind) {
    return func_kind == TENZZA_WIN_FIRST_VALUE || func_kind == TENZZA_WIN_LAST_VALUE ||
           func_kind == TENZZA_WIN_MIN || func_kind == TENZZA_WIN_MAX ||
           func_kind == TENZZA_WIN_SUM_I128 || func_kind == TENZZA_WIN_SUM_F64 ||
           func_kind == TENZZA_WIN_AVG || func_kind == TENZZA_WIN_AVG_TIME_TZ ||
           func_kind == TENZZA_WIN_AVG_INTERVAL;
}

bool TryResolveM4WindowKernelOutDType(TenzzaWindowFunc func_kind, LogicalTypeId ret_type_id,
                                      TenzzaDType val_dtype, TenzzaDType &out_dtype) {
    switch (func_kind) {
    case TENZZA_WIN_ROW_NUMBER: case TENZZA_WIN_RANK: case TENZZA_WIN_DENSE_RANK:
    case TENZZA_WIN_NTILE: case TENZZA_WIN_COUNT: case TENZZA_WIN_COUNT_STAR:
        out_dtype = TENZZA_DTYPE_I64; return true;
    case TENZZA_WIN_SUM_I128: out_dtype = TENZZA_DTYPE_I128; return true;
    case TENZZA_WIN_PERCENT_RANK: case TENZZA_WIN_CUME_DIST: case TENZZA_WIN_SUM_F64:
        out_dtype = TENZZA_DTYPE_F64; return true;
    case TENZZA_WIN_AVG:
        out_dtype = (ret_type_id == LogicalTypeId::TIME || ret_type_id == LogicalTypeId::TIMESTAMP ||
                     ret_type_id == LogicalTypeId::TIMESTAMP_TZ) ? TENZZA_DTYPE_I64 : TENZZA_DTYPE_F64;
        return true;
    case TENZZA_WIN_AVG_TIME_TZ: case TENZZA_WIN_AVG_INTERVAL: case TENZZA_WIN_LAG: case TENZZA_WIN_LEAD:
    case TENZZA_WIN_MIN: case TENZZA_WIN_MAX: case TENZZA_WIN_FIRST_VALUE: case TENZZA_WIN_LAST_VALUE:
        out_dtype = val_dtype; return true;
    case TENZZA_WIN_NTH_ROW_ID: case TENZZA_WIN_MIN_ROW_ID: case TENZZA_WIN_MAX_ROW_ID:
    case TENZZA_WIN_LAG_ROW_ID: case TENZZA_WIN_LEAD_ROW_ID:
        out_dtype = TENZZA_DTYPE_I32; return true;
    default: return false;
    }
}

// 2. M4 General Aggregate Pure Classifiers & Base-Node Builder

bool TryExtractStringAggSeparator(const BoundAggregateExpression &agg_expr, std::string &sep_out, bool &sep_is_null_out) {
    sep_out = ","; sep_is_null_out = false;
    if (agg_expr.bind_info && agg_expr.function.serialize) {
        try {
            MemoryStream stream;
            { BinarySerializer ser(stream); ser.Begin(); agg_expr.function.serialize(ser, agg_expr.bind_info, agg_expr.function); ser.End(); }
            stream.Rewind();
            BinaryDeserializer deser(stream); deser.Begin();
            string sep; deser.ReadProperty(100, "separator", sep); deser.End();
            sep_out = sep; return true;
        } catch (...) {}
    }
    if (agg_expr.children.size() == 2u && agg_expr.children[1]) {
        Value v;
        if (!TryExtractConstValueNoClientAst(*agg_expr.children[1], v)) return false;
        if (v.IsNull()) { sep_is_null_out = true; sep_out.clear(); return true; }
        if (v.type().id() != LogicalTypeId::VARCHAR) return false;
        sep_out = StringValue::Get(v); return true;
    }
    return agg_expr.children.size() == 1u;
}

void LowerDiscreteQuantileRank(const Value &value, TenzzaAggExtSpec &spec) {
    if (value.type().id() != LogicalTypeId::DECIMAL) return;
    const auto raw = IntegralValue::Get(value);
    ::tenzza::common::quantile::BindDecimal(spec, static_cast<uint64_t>(raw.upper), raw.lower,
                                            DecimalType::GetScale(value.type()));
}

bool LowerMultiQuantileParams(const BoundAggregateExpression &agg_expr, std::vector<double> &quantiles_out,
                              bool &desc_out, std::string &fail_reason_out, std::vector<TenzzaAggExtSpec> *ranks,
                              std::vector<double> *bound_list) {
    if (bound_list) bound_list->clear();
    if (ranks) ranks->clear();
    quantiles_out.clear(); desc_out = false; fail_reason_out.clear();
    if (agg_expr.return_type.id() != LogicalTypeId::LIST) { fail_reason_out = "multi-quantile requires LIST return type"; return false; }
    if (!agg_expr.bind_info || !agg_expr.function.serialize) { fail_reason_out = "missing QuantileBindData metadata for multi-quantile"; return false; }
    try {
        MemoryStream stream;
        { BinarySerializer ser(stream); ser.Begin(); agg_expr.function.serialize(ser, agg_expr.bind_info, agg_expr.function); ser.End(); }
        stream.Rewind();
        BinaryDeserializer deser(stream); deser.Begin();
        vector<Value> raw_quantiles; vector<idx_t> order; bool desc = false;
        deser.ReadProperty(100, "quantiles", raw_quantiles);
        deser.ReadProperty(101, "order", order);
        deser.ReadProperty(102, "desc", desc);
        deser.End();
        if (raw_quantiles.empty()) { fail_reason_out = "empty quantile list is unsupported on GPU"; return false; }
        quantiles_out.reserve(raw_quantiles.size());
        if (ranks) ranks->resize(raw_quantiles.size());
        const bool discrete = CanonicalFuncName(agg_expr) != "quantile_cont";
        const auto &child = ListType::GetChildType(agg_expr.return_type);
        const bool narrow = !discrete && child.id() == LogicalTypeId::DECIMAL && DecimalType::GetWidth(child) <= 18u;
        const bool date = !discrete && child.id() == LogicalTypeId::TIMESTAMP && !agg_expr.children.empty() &&
                          agg_expr.children[0] && agg_expr.children[0]->return_type.id() == LogicalTypeId::DATE;
        for (size_t i = 0u; i < raw_quantiles.size(); ++i) {
            if (raw_quantiles[i].IsNull()) { quantiles_out.push_back(std::numeric_limits<double>::quiet_NaN()); continue; }
            const double q = raw_quantiles[i].DefaultCastAs(LogicalType::DOUBLE).GetValue<double>();
            if (!std::isfinite(q) || q < 0.0 || q > 1.0) { fail_reason_out = "multi-quantile fraction out of [0.0, 1.0] bounds"; return false; }
            if (ranks) {
                auto &rank = (*ranks)[i];
                rank.quantile_q = q;
                rank.quantile_desc = desc ? 1u : 0u;
                if (discrete) LowerDiscreteQuantileRank(raw_quantiles[i], rank);
                else if (narrow) ::tenzza::common::quantile::BindNarrowDecimal(rank);
                else if (date) ::tenzza::common::quantile::BindDate(rank);
            }
            quantiles_out.push_back(q);
        }
        if (bound_list && ranks && !agg_expr.children.empty() && agg_expr.children[0]) {
            const auto input = agg_expr.children[0]->return_type.id();
            if ((input == LogicalTypeId::FLOAT || input == LogicalTypeId::DOUBLE) &&
                std::none_of(quantiles_out.begin(), quantiles_out.end(), [](double q) { return std::isnan(q); }) &&
                !::tenzza::common::quantile::EncodeList(*ranks, order, *bound_list)) {
                fail_reason_out = "invalid floating quantile list order or size";
                return false;
            }
        }
        desc_out = desc; return true;
    } catch (...) { fail_reason_out = "failed to deserialize multi-quantile bind_info"; return false; }
}

bool IsM4GeneralAggOp(TenzzaAggOpKind op) {
    return op == TENZZA_AGG_OP_STRING_AGG || op == TENZZA_AGG_OP_LIST_AGG ||
           op == TENZZA_AGG_OP_MULTI_QUANTILE_CONT || op == TENZZA_AGG_OP_MULTI_QUANTILE_DISC || op == TENZZA_AGG_OP_MODE;
}

// A mixed projection must partition its aggregates using the same decision
// as a stand-alone aggregate, including typed, descending and nullable lists.
static bool UsesM4Kernel(const ExecNode &node, size_t i) {
    if (i >= node.extended_agg_specs.size() || !IsM4GeneralAggOp(node.extended_agg_specs[i].agg_op))
        return false;
    if (i >= node.expressions.size() || !node.expressions[i] ||
        node.expressions[i]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) return true;
    const auto &ba = node.expressions[i]->Cast<BoundAggregateExpression>();
    return !IsNonDoubleMultiQuantileCont(ba) && !IsHllExtAggregate(ba);
}

bool NodeHasM4GeneralAggregates(const ExecNode &node) {
    for (size_t i = 0u; i < node.extended_agg_specs.size(); ++i) {
        if (UsesM4Kernel(node, i)) return true;
    }
    return false;
}

void PartitionM4GeneralAggIndices(const ExecNode &node, std::vector<size_t> &non_m4_indices, std::vector<size_t> &m4_indices) {
    non_m4_indices.clear(); m4_indices.clear();
    for (size_t a = 0u; a < node.expressions.size(); ++a) {
        (UsesM4Kernel(node, a) ? m4_indices : non_m4_indices).push_back(a);
    }
}

ExecNode BuildM4BaseAggregateNode(const ExecNode &node, const std::vector<size_t> &non_m4_indices) {
    const size_t num_keys = node.groups.size();
    ExecNode base_node;
    base_node.kind = ExecNodeKind::AGGREGATE; base_node.group_index = node.group_index; base_node.aggregate_index = node.aggregate_index;
    base_node.groups.reserve(num_keys);
    for (size_t k = 0u; k < num_keys; ++k) {
        base_node.groups.push_back(node.groups[k]->Copy());
        base_node.output_bindings.push_back(node.output_bindings[k]); base_node.output_types.push_back(node.output_types[k]);
    }
    bool any_ext = false, any_filter = false;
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
    base_node.has_extended_aggs = any_ext || any_filter; base_node.has_agg_filters = any_filter;
    base_node.has_grouping_sets = false; base_node.has_estimated_cardinality = node.has_estimated_cardinality;
    base_node.estimated_cardinality = node.estimated_cardinality;
    return base_node;
}

bool IsUnsupportedM4QuantileContTypes(const LogicalType &ret_type, const LogicalType &val_type) {
    const LogicalTypeId vid = val_type.id();
    if (vid == LogicalTypeId::FLOAT && ret_type.id() == LogicalTypeId::LIST &&
        ListType::GetChildType(ret_type).id() == LogicalTypeId::FLOAT) return false;
    return ret_type.id() != LogicalTypeId::LIST || ListType::GetChildType(ret_type).id() != LogicalTypeId::DOUBLE ||
           vid == LogicalTypeId::DECIMAL || vid == LogicalTypeId::DATE || vid == LogicalTypeId::TIMESTAMP ||
           vid == LogicalTypeId::TIMESTAMP_TZ || vid == LogicalTypeId::TIME || vid == LogicalTypeId::FLOAT;
}

// 3. Whole-Partition, Framed Window & Frame-Bounds Pure Classifiers

bool IsRangeOffsetBoundaryWindow(WindowBoundary b) {
    return b == WindowBoundary::EXPR_PRECEDING_RANGE || b == WindowBoundary::EXPR_FOLLOWING_RANGE;
}
bool IsGroupsBoundaryWindow(WindowBoundary b) {
    return b == WindowBoundary::CURRENT_ROW_GROUPS || b == WindowBoundary::EXPR_PRECEDING_GROUPS ||
           b == WindowBoundary::EXPR_FOLLOWING_GROUPS;
}

bool IsCoreDirectWindowAggName(const std::string &l, size_t nargs, const LogicalType &ret_type) {
    if (l == "count_star" || (l == "count" && nargs <= 1u)) return true;
    if ((l == "sum" || l == "sum_no_overflow" || l == "min" || l == "max") && nargs == 1u) return true;
    if (l == "avg" && nargs == 1u) {
        const LogicalTypeId r = ret_type.id();
        return r != LogicalTypeId::TIME && r != LogicalTypeId::TIMESTAMP &&
               r != LogicalTypeId::TIMESTAMP_TZ && r != LogicalTypeId::TIME_TZ && r != LogicalTypeId::INTERVAL;
    }
    return false;
}

unique_ptr<BoundAggregateExpression> BuildWindowBoundAggExpr(const BoundWindowExpression &w) {
    vector<unique_ptr<Expression>> ch; ch.reserve(w.children.size());
    for (size_t i = 0u; i < w.children.size(); ++i) ch.push_back(w.children[i] ? w.children[i]->Copy() : nullptr);
    auto ba = make_uniq<BoundAggregateExpression>(*w.aggregate, std::move(ch),
        w.filter_expr ? w.filter_expr->Copy() : nullptr, w.bind_info ? w.bind_info->Copy() : nullptr,
        w.distinct ? AggregateType::DISTINCT : AggregateType::NON_DISTINCT);
    ba->return_type = w.return_type;
    if (!w.arg_orders.empty()) {
        auto om = make_uniq<BoundOrderModifier>(); om->orders.reserve(w.arg_orders.size());
        for (size_t o = 0u; o < w.arg_orders.size(); ++o)
            om->orders.push_back(BoundOrderByNode(w.arg_orders[o].type, w.arg_orders[o].null_order,
                                                  w.arg_orders[o].expression ? w.arg_orders[o].expression->Copy() : nullptr));
        ba->order_bys = std::move(om);
    }
    return ba;
}

unique_ptr<BoundAggregateExpression> BuildWholePartBoundAgg(const BoundWindowExpression &wexpr) {
    auto ba = BuildWindowBoundAggExpr(wexpr);
    if (wexpr.arg_orders.empty() && !wexpr.orders.empty() &&
        !IsOrderInsensitiveAggName(CanonicalizeDuckDbFuncName(wexpr.aggregate->name))) {
        auto om = make_uniq<BoundOrderModifier>(); om->orders.reserve(wexpr.orders.size());
        for (size_t o = 0u; o < wexpr.orders.size(); ++o) {
            const BoundOrderByNode &ob = wexpr.orders[o];
            om->orders.push_back(BoundOrderByNode(ob.type, ob.null_order, ob.expression ? ob.expression->Copy() : nullptr));
        }
        ba->order_bys = std::move(om);
    }
    return ba;
}

std::unordered_set<size_t> WholePartitionOrderSlots(const ExecNode &node, const vector<ColumnBinding> &bindings) {
    std::unordered_set<size_t> slots;
    if (node.extended_agg_specs.empty() || !node.extended_agg_specs[0].is_quantile) return slots;
    const auto &agg = node.expressions[0]->Cast<BoundAggregateExpression>();
    if (agg.children.empty() || !agg.children[0]) return slots;
    const auto type = agg.children[0]->return_type.id();
    if (type != LogicalTypeId::FLOAT && type != LogicalTypeId::DOUBLE) return slots;
    // Includes positional references, FILTER and argument ORDER BY. Keep
    // the input's slot numbers intact when gathering the projected values.
    if (!ast_analysis::CollectExprReferencedSlots(bindings, bindings.size(), agg, true, slots)) {
        for (size_t i = 0; i < bindings.size(); ++i) slots.insert(i);
    }
    return slots;
}

bool IsWholePartNullArgEmptyDefault(const BoundWindowExpression &wexpr) {
    if (!wexpr.aggregate || wexpr.children.size() != 1u || !wexpr.children[0] ||
        wexpr.children[0]->return_type.id() != LogicalTypeId::SQLNULL) return false;
    const std::string lname = CanonicalizeDuckDbFuncName(wexpr.aggregate->name);
    return lname != "list" && lname != "array_agg" && lname != "list_agg";
}

bool IsWholePartCountDistinctSingleArg(const BoundWindowExpression &wexpr) {
    return wexpr.aggregate && wexpr.distinct && wexpr.children.size() == 1u && wexpr.children[0] &&
           CanonicalizeDuckDbFuncName(wexpr.aggregate->name) == "count";
}

bool ValidateWindowKeysAndFrameSpec(const BoundWindowExpression &w, std::string &fail) {
    if (!CheckWindowBinaryCollation(w, fail)) return false;
    for (size_t p = 0u; p < w.partitions.size(); ++p)
        if (!w.partitions[p] || !ResolveColumnType(w.partitions[p]->return_type).Supported()) { fail = "unsupported PARTITION BY expression type in framed window"; return false; }
    for (size_t o = 0u; o < w.orders.size(); ++o)
        if (!w.orders[o].expression || !ResolveColumnType(w.orders[o].expression->return_type).Supported()) { fail = "unsupported ORDER BY expression type in framed window"; return false; }
    if (w.filter_expr && w.filter_expr->return_type.id() != LogicalTypeId::BOOLEAN) { fail = "window FILTER clause must evaluate to BOOLEAN"; return false; }
    if ((IsGroupsBoundaryWindow(w.start) || IsGroupsBoundaryWindow(w.end)) && w.orders.empty()) { fail = "GROUPS window frame requires ORDER BY"; return false; }
    if (IsRangeOffsetBoundaryWindow(w.start) || IsRangeOffsetBoundaryWindow(w.end)) {
        if (w.orders.size() != 1u || !w.orders[0].expression) { fail = "bounded RANGE window requires exactly 1 ORDER BY expression"; return false; }
        const LogicalType &ot = w.orders[0].expression->return_type; TenzzaDType dt = TENZZA_DTYPE_I64;
        if (ot.IsNested() || ot.id() == LogicalTypeId::SQLNULL || !TryMapLogicalTypeToBridgeDType(ot, dt)) {
            fail = "unsupported ORDER BY type for GPU RANGE window: " + ot.ToString(); return false;
        }
    }
    return true;
}

bool TryMatchRangeOrderArithInterval(const Expression &bound_expr, const Expression *order_expr,
                                     bool &is_add_out, interval_t &iv_out, bool &iv_is_null_out) {
    const Expression *u = UnwrapSafeCastAst(&bound_expr);
    if (!u || u->GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) return false;
    const BoundFunctionExpression &bfn = u->Cast<BoundFunctionExpression>();
    const std::string fn = CanonicalFuncName(bfn);
    if ((fn != "+" && fn != "-") || bfn.children.size() != 2u || !bfn.children[0] || !bfn.children[1]) return false;
    const Expression *lb = UnwrapSafeCastAst(bfn.children[0].get()), *ob = UnwrapSafeCastAst(order_expr);
    if (!lb || !ob || !lb->Equals(*ob)) return false;
    const Expression *c1 = UnwrapSafeCastAst(bfn.children[1].get());
    if (!c1 || c1->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) return false;
    const Value &v = c1->Cast<BoundConstantExpression>().value;
    is_add_out = (fn == "+");
    if (v.IsNull()) { iv_is_null_out = true; iv_out = interval_t(); return true; }
    if (v.type().id() != LogicalTypeId::INTERVAL) return false;
    iv_is_null_out = false; iv_out = IntervalValue::Get(v); return true;
}

bool TryParseFixedOffsetTimezoneMicros(const std::string &zone, int64_t &offset_us_out) {
    if (zone.size() < 2u || (zone[0] != '+' && zone[0] != '-')) return false;
    const int64_t sign = (zone[0] == '-') ? -1LL : 1LL;
    int64_t hh = 0LL, mm = 0LL, ss = 0LL; const char *p = zone.c_str() + 1; char *end = nullptr;
    hh = std::strtoll(p, &end, 10); if (end == p || hh < 0LL || hh > 23LL) return false;
    if (*end == ':') {
        p = end + 1; mm = std::strtoll(p, &end, 10); if (end == p || mm < 0LL || mm > 59LL) return false;
        if (*end == ':') { p = end + 1; ss = std::strtoll(p, &end, 10); if (end == p || ss < 0LL || ss > 59LL) return false; }
    }
    if (*end != '\0') return false;
    offset_us_out = sign * ((hh * 3600LL + mm * 60LL + ss) * 1000000LL);
    return true;
}

bool IsUtcTimezoneName(const std::string &zone) {
    const std::string lz = StringUtil::Lower(zone);
    return lz == "utc" || lz == "etc/utc" || lz == "gmt" || lz == "etc/gmt" || lz == "uct" || lz == "universal" || lz == "z";
}

bool IsWholePartitionAggViaGroupedExec(const BoundWindowExpression &wexpr, std::string &fail_out) {
    if (wexpr.type != ExpressionType::WINDOW_AGGREGATE || !wexpr.aggregate ||
        wexpr.exclude_clause != WindowExcludeMode::NO_OTHER || wexpr.ignore_nulls) return false;
    // WindowConstantAggregator: without ORDER BY, all rows are peers.
    // CURRENT ROW in RANGE mode therefore reaches either partition edge.
    const bool start = wexpr.start == WindowBoundary::UNBOUNDED_PRECEDING ||
                       (wexpr.orders.empty() && wexpr.start == WindowBoundary::CURRENT_ROW_RANGE);
    const bool end = wexpr.end == WindowBoundary::UNBOUNDED_FOLLOWING ||
                     (wexpr.orders.empty() && wexpr.end == WindowBoundary::CURRENT_ROW_RANGE);
    if (!start || !end || wexpr.start_expr || wexpr.end_expr) return false;

    const std::string lname = CanonicalizeDuckDbFuncName(wexpr.aggregate->name);
    if (!wexpr.orders.empty()) {
        if (!IsOrderInsensitiveAggName(lname) && !wexpr.arg_orders.empty()) return false;
        for (size_t o = 0u; o < wexpr.orders.size(); ++o)
            if (!wexpr.orders[o].expression || !ResolveColumnType(wexpr.orders[o].expression->return_type).Supported()) {
                fail_out = "unsupported ORDER BY expression type in whole-partition window"; return false;
            }
    }
    if (!wexpr.distinct && wexpr.arg_orders.empty() && IsCoreNativeWindowAggName(lname, wexpr.children.size())) return false;
    for (size_t p = 0u; p < wexpr.partitions.size(); ++p)
        if (!wexpr.partitions[p] || !ResolveColumnType(wexpr.partitions[p]->return_type).Supported()) {
            fail_out = "unsupported partition key type in whole-partition window aggregate"; return false;
        }
    ExtendedAggItemDesc cls;
    if (!TryClassifyExtendedAggregate(*BuildWholePartBoundAgg(wexpr), cls, true)) { fail_out = cls.fail_reason; return false; }
    fail_out.clear(); return true;
}

bool IsCalendarOrWideRangeWindow(const BoundWindowExpression &wexpr, std::string &fail) {
    fail.clear();
    if (!IsRangeOffsetBoundaryWindow(wexpr.start) && !IsRangeOffsetBoundaryWindow(wexpr.end)) return false;
    if (!ValidateWindowKeysAndFrameSpec(wexpr, fail)) return false;
    if (wexpr.type == ExpressionType::WINDOW_AGGREGATE) {
        if (!wexpr.aggregate || wexpr.ignore_nulls) return false;
        ExtendedAggItemDesc cls;
        if (!TryClassifyExtendedAggregate(*BuildWindowBoundAggExpr(wexpr), cls, true)) { fail = cls.fail_reason; return false; }
    } else if (wexpr.type == ExpressionType::WINDOW_FIRST_VALUE || wexpr.type == ExpressionType::WINDOW_LAST_VALUE) {
        if (wexpr.children.size() != 1u || !wexpr.children[0] || !ResolveColumnType(wexpr.return_type).Supported()) return false;
    } else return false;
    TenzzaWindowFrameKind fk = TENZZA_WIN_FRAME_UNSUPPORTED; TenzzaWindowExtFrameSpec ext; std::string m4f;
    if (!wexpr.distinct && wexpr.arg_orders.empty() && ClassifyM4GeneralWindowFrame(wexpr, fk, ext, m4f)) return false;
    if (IsRangeOffsetBoundaryWindow(wexpr.start) && (!wexpr.start_expr || !ResolveColumnType(wexpr.start_expr->return_type).Supported())) { fail = "unsupported RANGE start_expr type"; return false; }
    if (IsRangeOffsetBoundaryWindow(wexpr.end) && (!wexpr.end_expr || !ResolveColumnType(wexpr.end_expr->return_type).Supported())) { fail = "unsupported RANGE end_expr type"; return false; }
    return true;
}

bool IsFramedDistinctOrExtendedWindow(const BoundWindowExpression &wexpr, std::string &fail) {
    fail.clear();
    if (wexpr.type != ExpressionType::WINDOW_AGGREGATE || !wexpr.aggregate || wexpr.ignore_nulls) return false;
    std::string wp_ig; if (IsWholePartitionAggViaGroupedExec(wexpr, wp_ig)) return false;
    if (!wexpr.distinct && wexpr.arg_orders.empty() && IsCoreDirectWindowAggName(CanonicalWindowAggName(wexpr), wexpr.children.size(), wexpr.return_type)) return false;
    if (!ValidateWindowKeysAndFrameSpec(wexpr, fail)) return false;
    ExtendedAggItemDesc cls;
    if (!TryClassifyExtendedAggregate(*BuildWindowBoundAggExpr(wexpr), cls, true)) { fail = cls.fail_reason; return false; }
    fail.clear(); return true;
}

bool ShouldExecuteViaFramedWindowOnGpu(const BoundWindowExpression &wexpr, std::string &fail) {
    std::string f1, f2;
    if (IsFramedDistinctOrExtendedWindow(wexpr, f1) || IsCalendarOrWideRangeWindow(wexpr, f2)) { fail.clear(); return true; }
    fail = !f1.empty() ? f1 : f2; return false;
}

unique_ptr<BoundAggregateExpression> BuildFramedWindowAggProto(const BoundWindowExpression &wexpr, bool &synthetic_fl_out) {
    synthetic_fl_out = false;
    if (wexpr.type == ExpressionType::WINDOW_AGGREGATE && wexpr.aggregate) {
        auto ba = BuildWindowBoundAggExpr(wexpr); const std::string pl = CanonicalFuncName(*ba);
        if ((pl == "min" || pl == "max") && ba->children.size() == 1u) { ba->aggr_type = AggregateType::NON_DISTINCT; ba->order_bys.reset(); }
        return ba;
    }
    if (wexpr.type == ExpressionType::WINDOW_FIRST_VALUE || wexpr.type == ExpressionType::WINDOW_LAST_VALUE) {
        synthetic_fl_out = true; vector<LogicalType> fa(1u, wexpr.return_type);
        AggregateFunction fd(wexpr.ignore_nulls ? "any_value" : "first", fa, wexpr.return_type, nullptr, nullptr, nullptr, nullptr, nullptr, FunctionNullHandling::DEFAULT_NULL_HANDLING);
        vector<unique_ptr<Expression>> ch; ch.push_back(wexpr.children[0]->Copy());
        auto ba = make_uniq<BoundAggregateExpression>(fd, std::move(ch), nullptr, nullptr, AggregateType::NON_DISTINCT);
        ba->return_type = wexpr.return_type; return ba;
    }
    throw NotImplementedException("Unsupported window function for GPU frame expansion");
}

// Ask DuckDB's partitioner for its radix layout at the observed cardinality.
// This metadata-only state has a hash column and never sinks any rows.
WindowRadixLayout WindowPayloadLayout(ClientContext &client, const BoundWindowExpression &window, uint64_t rows) {
    PartitionGlobalSinkState layout(client, window.partitions, {}, {}, window.partitions_stats, rows);
    const auto bits = layout.grouping_data->GetRadixBits();
    return {static_cast<int64_t>(RadixPartitioning::Mask(bits)), static_cast<int64_t>(RadixPartitioning::Shift(bits)),
            static_cast<uint32_t>(RadixPartitioning::NumberOfPartitions(bits))};
}

// DuckDB 1.3 WindowAggregateExecutor::Finalize / QuantileOperation::WindowInit.
// Only a PRECEDING start and CURRENT ROW or PRECEDING end can have a
// positive guaranteed overlap. Unknown bounds retain [-count, count].
MovingQuantilePlan PlanMovingQuantile(const BoundWindowExpression &w, uint64_t rows) {
    MovingQuantilePlan plan;
    if (!w.aggregate || !w.aggregate->window || w.distinct || w.children.empty() || !w.children[0] ||
        (!w.arg_orders.empty() && w.aggregate->order_dependent != AggregateOrderDependent::NOT_ORDER_DEPENDENT) ||
        w.start != WindowBoundary::EXPR_PRECEDING_ROWS ||
        (w.end != WindowBoundary::CURRENT_ROW_ROWS && w.end != WindowBoundary::EXPR_PRECEDING_ROWS)) return plan;
    const auto name = CanonicalizeDuckDbFuncName(w.aggregate->name);
    if (name != "quantile" && name != "quantile_disc" && name != "quantile_cont" && name != "median") return plan;
    struct Bounds { int64_t lo, hi; };
    auto preceding = [&](size_t slot, const Expression *expr, Bounds &out) {
        const auto base = slot < w.expr_stats.size() ? w.expr_stats[slot].get() : nullptr;
        if (base && base->GetStatsType() == StatisticsType::NUMERIC_STATS && NumericStats::HasMinMax(*base)) {
            out.lo = NumericStats::GetMin<int64_t>(*base);
            out.hi = NumericStats::GetMax<int64_t>(*base);
            return out.lo >= 0 && out.hi >= out.lo;
        }
        // A copied plan may keep the constant and omit its statistics.
        std::string reason;
        if (!expr || !TryExtractNonNegativeInt64OffsetM4(*expr, out.lo, reason)) return false;
        out.hi = out.lo;
        return true;
    };
    Bounds start{}, end{};
    const bool current = w.end == WindowBoundary::CURRENT_ROW_ROWS;
    if (!preceding(0, w.start_expr.get(), start) ||
        (!current && !preceding(1, w.end_expr.get(), end))) return plan;
    const int64_t count = static_cast<int64_t>(rows);
    const int64_t cutoff = std::max(start.lo, end.hi);
    if (cutoff >= count) return plan;
    auto delta = [](int64_t n, const Bounds &b) {
        Bounds d{-n, n};
        if (d.lo < b.hi && b.hi < d.hi) d.lo = -b.hi;
        if (d.lo < b.lo && b.lo < d.hi) d.hi = 1 - b.lo;
        return d;
    };
    auto use_skip = [&](int64_t n) {
        const Bounds left = delta(n, start), right = current ? Bounds{0, 0} : delta(n, end);
        const double overlap = static_cast<double>(right.lo - left.hi);
        const double cover = static_cast<double>(right.hi - left.lo);
        return overlap > 0 && cover > 0 && overlap / cover > 0.75;
    };
    // Until both inner bounds fit there is no guaranteed overlap. After
    // that the overlap is fixed and the cover can only grow.
    int64_t lo = cutoff + 1, hi = count;
    if (!use_skip(lo)) return plan;
    plan.min_rows = lo;
    while (lo < hi) {
        const int64_t mid = lo + (hi - lo + 1) / 2;
        if (use_skip(mid)) lo = mid;
        else hi = mid - 1;
    }
    plan.max_rows = lo;
    const auto type = w.children[0]->return_type.id();
    plan.floating = (type == LogicalTypeId::FLOAT || type == LogicalTypeId::DOUBLE) &&
        !w.children[0]->IsVolatile() && (!w.filter_expr || !w.filter_expr->IsVolatile());
    if (start.lo == start.hi && end.lo == end.hi) {
        const int64_t effective_end = current && w.exclude_clause == WindowExcludeMode::CURRENT_ROW ? 1 : end.lo;
        plan.trailing_width = start.lo - effective_end;
        if (w.exclude_clause == WindowExcludeMode::GROUP || w.exclude_clause == WindowExcludeMode::TIES)
            plan.peer_start_offset = start.lo;
        plan.keep_current = current && w.exclude_clause == WindowExcludeMode::TIES;
    }
    return plan;
}

// All list/scalar paths re-read DuckDB's bound fractions. Change only the
// direction in our private copy, retaining exact decimals and list order.
bool BindAscendingWindowQuantile(BoundAggregateExpression &agg) {
    if (!agg.bind_info || !agg.function.serialize || !agg.function.deserialize) return false;
    MemoryStream src;
    { BinarySerializer s(src); s.Begin(); agg.function.serialize(s, agg.bind_info, agg.function); s.End(); }
    src.Rewind();
    vector<Value> fractions; vector<idx_t> order; bool descending = false;
    BinaryDeserializer d(src); d.Begin();
    d.ReadProperty(100, "quantiles", fractions);
    d.ReadProperty(101, "order", order);
    d.ReadProperty(102, "desc", descending);
    d.End();
    if (!descending) return false;
    MemoryStream dst;
    { BinarySerializer s(dst); s.Begin();
      s.WriteProperty(100, "quantiles", fractions); s.WriteProperty(101, "order", order);
      s.WriteProperty(102, "desc", false); s.End(); }
    dst.Rewind();
    BinaryDeserializer ascending(dst); ascending.Begin();
    auto fn = agg.function;
    agg.bind_info = fn.deserialize(ascending, fn);
    ascending.End();
    return true;
}

void CollectFramedAggNeededBindings(const BoundAggregateExpression &ba_proto, std::unordered_set<uint64_t> &needed_out) {
    for (const auto &c : ba_proto.children) if (c) CollectExprColumnBindings(*c, needed_out);
    if (ba_proto.filter) CollectExprColumnBindings(*ba_proto.filter, needed_out);
    if (ba_proto.order_bys) for (const auto &o : ba_proto.order_bys->orders) if (o.expression) CollectExprColumnBindings(*o.expression, needed_out);
}

// 4. HLL & Extended Aggregate Pure Classifiers

bool IsArgMinMaxAggName(const std::string &l) {
    return l == "arg_min" || l == "argmin" || l == "min_by" || l == "arg_max" || l == "argmax" ||
           l == "max_by" || l == "arg_min_null" || l == "arg_max_null";
}
bool IsOrderedPickAggName(const std::string &l) {
    return l == "any_value" || l == "arbitrary" || l == "first" || l == "last";
}

bool TryMatchCreateSortKeyArg(const Expression &expr, std::vector<CreateSortKeyItem> &out_items) {
    out_items.clear();
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) return false;
    const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
    if (CanonicalFuncName(fn) != "create_sort_key" || fn.children.size() < 2u || (fn.children.size() & 1u) != 0u) return false;
    const size_t num_keys = fn.children.size() / 2u;
    if (num_keys + 1u > static_cast<size_t>(TENZZA_SORT_MAX_KEYS)) return false;
    out_items.reserve(num_keys);
    for (size_t k = 0u; k < num_keys; ++k) {
        const Expression *ke = fn.children[2u * k].get(), *me = fn.children[2u * k + 1u].get();
        if (!ke || !me || !ResolveColumnType(ke->return_type).Supported() ||
            me->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT || me->return_type.id() != LogicalTypeId::VARCHAR) {
            out_items.clear(); return false;
        }
        const BoundConstantExpression &mc = me->Cast<BoundConstantExpression>();
        if (mc.value.IsNull()) { out_items.clear(); return false; }
        OrderModifiers mods(OrderType::ASCENDING, OrderByNullType::NULLS_LAST);
        try { mods = OrderModifiers::Parse(StringValue::Get(mc.value)); } catch (...) { out_items.clear(); return false; }
        out_items.push_back(CreateSortKeyItem(ke, mods.order_type == OrderType::DESCENDING, mods.null_type == OrderByNullType::NULLS_FIRST));
    }
    return !out_items.empty();
}

bool IsSupportedHllInputType(const LogicalType &type) {
    switch (type.id()) {
    case LogicalTypeId::SQLNULL: case LogicalTypeId::BOOLEAN: case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT: case LogicalTypeId::INTEGER: case LogicalTypeId::BIGINT:
    case LogicalTypeId::UTINYINT: case LogicalTypeId::USMALLINT: case LogicalTypeId::UINTEGER:
    case LogicalTypeId::UBIGINT: case LogicalTypeId::HUGEINT: case LogicalTypeId::FLOAT:
    case LogicalTypeId::DOUBLE: case LogicalTypeId::DECIMAL: case LogicalTypeId::DATE:
    case LogicalTypeId::TIME: case LogicalTypeId::TIMESTAMP: case LogicalTypeId::TIMESTAMP_SEC:
    case LogicalTypeId::TIMESTAMP_MS: case LogicalTypeId::TIMESTAMP_NS: case LogicalTypeId::TIMESTAMP_TZ:
    case LogicalTypeId::TIME_TZ: case LogicalTypeId::INTERVAL: case LogicalTypeId::BLOB:
    case LogicalTypeId::UUID: return true;
    case LogicalTypeId::VARCHAR: return StringType::GetCollation(type).empty();
    default: return false;
    }
}

bool IsNonDoubleMultiQuantileCont(const BoundAggregateExpression &ba) {
    if (CanonicalFuncName(ba) != "quantile_cont" || ba.return_type.id() != LogicalTypeId::LIST ||
        ba.children.empty() || !ba.children[0]) return false;
    const LogicalTypeId cid = ListType::GetChildType(ba.return_type).id(), in_id = ba.children[0]->return_type.id();
    if (cid == LogicalTypeId::FLOAT && in_id == LogicalTypeId::FLOAT) return false;
    return cid != LogicalTypeId::DOUBLE || in_id == LogicalTypeId::DECIMAL || in_id == LogicalTypeId::DATE ||
           in_id == LogicalTypeId::TIMESTAMP || in_id == LogicalTypeId::TIMESTAMP_SEC ||
           in_id == LogicalTypeId::TIMESTAMP_MS || in_id == LogicalTypeId::TIMESTAMP_NS ||
           in_id == LogicalTypeId::TIMESTAMP_TZ || in_id == LogicalTypeId::TIME ||
           in_id == LogicalTypeId::FLOAT || in_id == LogicalTypeId::HUGEINT;
}

bool IsZeroOnEmptyAggregate(const BoundAggregateExpression &ba) {
    const std::string l = CanonicalFuncName(ba);
    return l == "count" || l == "count_star" || l == "approx_count_distinct" || l == "hll" ||
           l == "entropy" || l == "regr_count";
}

::tenzza::common::ordered_float::Kind OrderedFloatOp(const BoundAggregateExpression &ba) {
    namespace fp = ::tenzza::common::ordered_float;
    if (!ba.order_bys || ba.order_bys->orders.empty() || ba.children.empty() ||
        !ba.children[0] || ba.return_type.id() != LogicalTypeId::DOUBLE) return fp::None;
    const std::string name = CanonicalFuncName(ba);
    if (ba.children.size() == 2u && ba.children[1]) {
        if (name == "covar_samp") return fp::CovarSamp;
        if (name == "covar_pop") return fp::CovarPop;
        if (name == "corr") return fp::Corr;
        if (name == "regr_avgx") return fp::AvgX;
        if (name == "regr_avgy") return fp::AvgY;
        if (name == "regr_sxx") return fp::Sxx;
        if (name == "regr_syy") return fp::Syy;
        if (name == "regr_sxy") return fp::Sxy;
        if (name == "regr_slope") return fp::Slope;
        if (name == "regr_intercept") return fp::Intercept;
        if (name == "regr_r2") return fp::R2;
    }
    if (ba.children.size() != 1u) return fp::None;
    if (name == "var_samp" || name == "variance") return fp::VarSamp;
    if (name == "var_pop") return fp::VarPop;
    if (name == "stddev_samp" || name == "stddev") return fp::StddevSamp;
    if (name == "stddev_pop") return fp::StddevPop;
    const LogicalTypeId type = ba.children[0]->return_type.id();
    if (type != LogicalTypeId::FLOAT && type != LogicalTypeId::DOUBLE) return fp::None;
    if (name == "sum" || name == "sum_no_overflow") return fp::Sum;
    if (name == "avg") return fp::Avg;
    if (name == "fsum" || name == "kahan_sum" || name == "sumkahan") return fp::FSum;
    if (name == "favg") return fp::FAvg;
    if (name == "product") return fp::Product;
    return fp::None;
}

bool IsHllExtAggregate(const BoundAggregateExpression &ba) {
    if (OrderedFloatOp(ba)) return !ba.IsDistinct();
    if (IsRelationalExtAggregate(ba)) return true;
    const std::string l = CanonicalFuncName(ba);
    if (l == "approx_count_distinct" || l == "hll") return true;
    if (l == "product" || l == "entropy") return !ba.IsDistinct();
    if (IsArgMinMaxAggName(l) && ba.children.size() == 2u && ba.children[1]) {
        std::vector<CreateSortKeyItem> items;
        if (TryMatchCreateSortKeyArg(*ba.children[1], items)) return true;
    }
    if (IsOrderedPickAggName(l) && ba.order_bys && !ba.order_bys->orders.empty()) return true;
    if (!ba.IsDistinct() && l == "mode" && ba.order_bys && !ba.order_bys->orders.empty()) return true;
    return !ba.IsDistinct() && IsNonDoubleMultiQuantileCont(ba);
}

bool IsFastNativeHllExtNodeEligible(const ExecNode &node) {
    if (node.has_grouping_sets || node.groups.size() > static_cast<size_t>(TENZZA_AGG_MAX_KEYS) ||
        node.expressions.empty() || node.expressions.size() > static_cast<size_t>(TENZZA_AGG_MAX_AGGS)) return false;
    for (size_t g = 0u; g < node.groups.size(); ++g) {
        if (!node.groups[g]) return false;
        const LogicalType &gt = node.groups[g]->return_type;
        if (gt.IsNested() || gt.id() == LogicalTypeId::INTERVAL || gt.id() == LogicalTypeId::TIME_TZ) return false;
    }
    for (size_t a = 0u; a < node.expressions.size(); ++a) {
        if (!node.expressions[a] || node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) return false;
        const BoundAggregateExpression &ba = node.expressions[a]->Cast<BoundAggregateExpression>();
        const std::string l = CanonicalFuncName(ba);
        const bool is_hll = (l == "approx_count_distinct" || l == "hll"), is_pe = (l == "product" || l == "entropy");
        if (OrderedFloatOp(ba) || (!is_hll && !is_pe) || (is_pe && ba.IsDistinct()) || ba.children.size() != 1u || !ba.children[0] ||
            ba.children[0]->return_type.id() == LogicalTypeId::SQLNULL) return false;
    }
    return true;
}

uint64_t ComputeFastHllInitGroupCap(const ExecNode &node, uint64_t input_rows) {
    if (node.groups.empty()) return 1ULL;
    const uint64_t hint = (node.has_estimated_cardinality && node.estimated_cardinality > 65536ULL)
                              ? node.estimated_cardinality : 65536ULL;
    return std::max<uint64_t>(1ULL, std::min<uint64_t>(input_rows, hint));
}

TenzzaAggOpKind ResolveOrderedArgFastAggOp(bool desc, bool keep_null_x) {
    return desc ? (keep_null_x ? TENZZA_AGG_OP_ARG_MAX_NULL : TENZZA_AGG_OP_ARG_MAX)
                : (keep_null_x ? TENZZA_AGG_OP_ARG_MIN_NULL : TENZZA_AGG_OP_ARG_MIN);
}

void ExtractOrderBySortKeyItems(const BoundOrderModifier &order_bys, std::vector<CreateSortKeyItem> &out_items) {
    out_items.clear(); out_items.reserve(order_bys.orders.size());
    for (size_t o = 0u; o < order_bys.orders.size(); ++o) {
        const BoundOrderByNode &ob = order_bys.orders[o];
        out_items.push_back(CreateSortKeyItem(ob.expression.get(), ob.type == OrderType::DESCENDING,
                                              ob.null_order == OrderByNullType::NULLS_FIRST));
    }
}

void ApplySortKeyDirectionFlip(const std::vector<CreateSortKeyItem> &raw, bool flip, std::vector<CreateSortKeyItem> &out) {
    out.clear(); out.reserve(raw.size());
    for (size_t i = 0u; i < raw.size(); ++i) {
        CreateSortKeyItem it = raw[i];
        if (flip) { it.desc = !it.desc; it.nulls_first = !it.nulls_first; }
        out.push_back(it);
    }
}

HllExtScalarOpKind ClassifyHllExtScalarOp(const std::string &lname, TenzzaAggOpKind &op_out,
                                          TenzzaDType &out_dtype, bool &zero_fill_out, const char *&tag_out) {
    if (lname == "approx_count_distinct" || lname == "hll") {
        op_out = TENZZA_AGG_OP_APPROX_COUNT_DISTINCT; out_dtype = TENZZA_DTYPE_I64; zero_fill_out = true; tag_out = "agg.hll";
        return HllExtScalarOpKind::HLL;
    }
    if (lname == "product") {
        op_out = TENZZA_AGG_OP_PRODUCT; out_dtype = TENZZA_DTYPE_F64; zero_fill_out = false; tag_out = "agg.product";
        return HllExtScalarOpKind::PRODUCT;
    }
    if (lname == "entropy") {
        op_out = TENZZA_AGG_OP_ENTROPY; out_dtype = TENZZA_DTYPE_F64; zero_fill_out = true; tag_out = "agg.entropy";
        return HllExtScalarOpKind::ENTROPY;
    }
    return HllExtScalarOpKind::NONE;
}

HllExtDispatchInfo ClassifyHllExtAggDispatch(const BoundAggregateExpression &ba, std::vector<CreateSortKeyItem> &sort_items_out) {
    HllExtDispatchInfo info; sort_items_out.clear();
    info.ordered_float_op = OrderedFloatOp(ba);
    if (info.ordered_float_op) { info.kind = HllExtDispatchKind::ORDERED_FLOAT; return info; }
    if (IsRelationalExtAggregate(ba)) { info.kind = HllExtDispatchKind::RELATIONAL_EXT; return info; }
    const std::string l = CanonicalFuncName(ba);
    if (l == "approx_count_distinct" || l == "hll" || l == "product" || l == "entropy") {
        info.kind = HllExtDispatchKind::SCALAR_HLL_PROD_ENTROPY; return info;
    }
    if (IsArgMinMaxAggName(l) && ba.children.size() == 2u && ba.children[1] &&
        TryMatchCreateSortKeyArg(*ba.children[1], sort_items_out)) {
        info.kind = HllExtDispatchKind::SORT_KEY_ARG_MIN_MAX;
        info.flip_direction = (l == "arg_max" || l == "argmax" || l == "max_by" || l == "arg_max_null");
        info.keep_null_x = (l == "arg_min_null" || l == "arg_max_null");
        return info;
    }
    if (IsOrderedPickAggName(l) && ba.order_bys && !ba.order_bys->orders.empty()) {
        ExtractOrderBySortKeyItems(*ba.order_bys, sort_items_out);
        info.kind = HllExtDispatchKind::ORDERED_PICK; info.pick_last = (l == "last"); info.keep_null_x = (l != "any_value");
        return info;
    }
    if (l == "mode" && ba.order_bys && !ba.order_bys->orders.empty()) { info.kind = HllExtDispatchKind::ORDERED_MODE; return info; }
    if (IsNonDoubleMultiQuantileCont(ba)) info.kind = HllExtDispatchKind::NON_DOUBLE_MULTI_QUANTILE_CONT;
    return info;
}

bool PrepareNonDoubleMultiQuantileContPlan(const BoundAggregateExpression &ba,
                                           std::vector<TenzzaAggExtSpec> &ranks, bool &needs_ts_cast_out,
                                           TenzzaDType &kernel_dt_out, LogicalType &kernel_lt_out) {
    std::string fail_reason;
    std::vector<double> qs;
    bool desc = false;
    if (!LowerMultiQuantileParams(ba, qs, desc, fail_reason, &ranks) || ranks.empty())
        throw NotImplementedException("Unsupported multi-point QUANTILE_CONT params: " + fail_reason);
    if (ba.children[0]->return_type.id() == LogicalTypeId::SQLNULL) return false;
    const LogicalType &child_ret = ListType::GetChildType(ba.return_type);
    const LogicalTypeId vid = ba.children[0]->return_type.id();
    needs_ts_cast_out = (vid == LogicalTypeId::TIMESTAMP_SEC ||
                         vid == LogicalTypeId::TIMESTAMP_MS || vid == LogicalTypeId::TIMESTAMP_NS) &&
                        child_ret.id() == LogicalTypeId::TIMESTAMP;
    if (!TryMapLogicalTypeToBridgeDType(child_ret, kernel_dt_out))
        throw NotImplementedException("Unsupported multi-point QUANTILE_CONT child type: " + child_ret.ToString());
    kernel_lt_out = child_ret;
    return true;
}

// 5. Distinct Aggregate Pure Classifiers & AST Normalizers

bool IsOrderInsensitiveAggName(const std::string &l) {
    return l == "count" || l == "count_star" || l == "sum" || l == "sum_no_overflow" || l == "fsum" ||
           l == "kahan_sum" || l == "sumkahan" || l == "avg" || l == "favg" || l == "min" || l == "max" ||
           l == "var_samp" || l == "variance" || l == "var_pop" || l == "stddev_samp" || l == "stddev" ||
           l == "stddev_pop" || l == "corr" || l == "covar_pop" || l == "covar_samp" || l == "bool_and" ||
           l == "every" || l == "bool_or" || l == "bit_and" || l == "bit_or" || l == "bit_xor" ||
           l == "median" || l == "quantile_cont" || l == "quantile_disc" || l == "quantile" ||
           l == "approx_count_distinct" || l == "hll" || l == "product" || l == "entropy" ||
           l == "skewness" || l == "kurtosis" || l == "kurtosis_pop" || l == "mad" || IsRegrAggName(l);
}

bool IsIdempotentDistinctAggName(const std::string &l) {
    return l == "min" || l == "max" || l == "bit_and" || l == "bit_or" || l == "bool_and" ||
           l == "every" || l == "bool_or" || l == "any_value" || l == "arbitrary" ||
           l == "approx_count_distinct" || l == "hll";
}

bool IsCustomDistinctAggregate(const BoundAggregateExpression &ba) {
    if (!ba.IsDistinct() || IsHllExtAggregate(ba)) return false;
    if (OrderedFloatOp(ba)) return true;
    const std::string l = CanonicalFuncName(ba);
    if (l == "count" && (ba.children.size() >= 2u ||
                         (ba.children.size() == 1u && ba.children[0] &&
                          ba.children[0]->return_type.IsNested()))) return true;
    if ((l == "min" || l == "max") && ba.children.size() == 2u && ba.return_type.id() == LogicalTypeId::LIST) return true;
    if (l == "avg" && (ba.return_type.id() == LogicalTypeId::INTERVAL || ba.return_type.id() == LogicalTypeId::TIME_TZ)) return true;
    return l == "var_samp" || l == "variance" || l == "var_pop" || l == "stddev_samp" || l == "stddev" ||
           l == "stddev_pop" || l == "median" || l == "quantile_cont" || l == "quantile_disc" || l == "quantile" ||
           l == "mode" || l == "bit_xor" || l == "fsum" || l == "kahan_sum" || l == "sumkahan" || l == "favg" ||
           l == "corr" || l == "covar_pop" || l == "covar_samp" || IsArgMinMaxAggName(l) ||
           l == "product" || l == "entropy" || l == "skewness" || l == "kurtosis" ||
           l == "kurtosis_pop" || l == "mad" || IsRegrAggName(l);
}

bool NeedsCustomDistinctAggExec(const ExecNode &node) {
    if ((node.has_grouping_sets || node.groups.size() > static_cast<size_t>(TENZZA_AGG_MAX_KEYS)) &&
        NodeHasM4GeneralAggregates(node)) return true;
    for (size_t a = 0u; a < node.expressions.size(); ++a) {
        if (!node.expressions[a] || node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) continue;
        const BoundAggregateExpression &ba = node.expressions[a]->Cast<BoundAggregateExpression>();
        if (IsCustomDistinctAggregate(ba) || IsHllExtAggregate(ba)) return true;
        const std::string l = CanonicalFuncName(ba);
        const bool is_topk = ((l == "min" || l == "max") && ba.children.size() == 2u);
        if (ba.IsDistinct() && IsIdempotentDistinctAggName(l) && !is_topk) return true;
        if (ba.order_bys && !ba.order_bys->orders.empty() && IsOrderInsensitiveAggName(l)) return true;
    }
    return false;
}

bool NeedsFullCustomDistinctExec(const ExecNode &node) {
    if ((node.has_grouping_sets || node.groups.size() > static_cast<size_t>(TENZZA_AGG_MAX_KEYS)) &&
        NodeHasM4GeneralAggregates(node)) return true;
    for (size_t a = 0u; a < node.expressions.size(); ++a) {
        if (node.expressions[a] && node.expressions[a]->GetExpressionClass() == ExpressionClass::BOUND_AGGREGATE) {
            const BoundAggregateExpression &ba = node.expressions[a]->Cast<BoundAggregateExpression>();
            if (IsCustomDistinctAggregate(ba) || IsHllExtAggregate(ba)) return true;
        }
    }
    return false;
}

unique_ptr<BoundAggregateExpression> CloneAggregateNormalized(
    const BoundAggregateExpression &ba, bool strip_distinct, bool strip_order_by,
    bool strip_filter, vector<unique_ptr<Expression>> *override_children) {
    vector<unique_ptr<Expression>> ch;
    if (override_children) ch = std::move(*override_children);
    else { ch.reserve(ba.children.size()); for (size_t i = 0u; i < ba.children.size(); ++i) ch.push_back(ba.children[i] ? ba.children[i]->Copy() : nullptr); }
    unique_ptr<Expression> flt = (!strip_filter && ba.filter) ? ba.filter->Copy() : nullptr;
    unique_ptr<FunctionData> bi = ba.bind_info ? ba.bind_info->Copy() : nullptr;
    auto out = make_uniq<BoundAggregateExpression>(ba.function, std::move(ch), std::move(flt), std::move(bi),
        (strip_distinct || !ba.IsDistinct()) ? AggregateType::NON_DISTINCT : AggregateType::DISTINCT);
    out->return_type = ba.return_type;
    if (!strip_order_by && ba.order_bys && !ba.order_bys->orders.empty()) out->order_bys = ba.order_bys->Copy();
    return out;
}

ExecExtendedAggSpec BuildExecExtSpecFromAgg(const BoundAggregateExpression &ba) {
    ExtendedAggItemDesc cls;
    if (!TryClassifyExtendedAggregate(ba, cls, true))
        throw NotImplementedException("Custom DISTINCT aggregate classification failed: " + cls.fail_reason);
    return BuildExecExtendedAggSpecFromDesc(cls, false);
}

ExecNode RewriteNormalizedDistinctAggNode(const ExecNode &node) {
    ExecNode rw;
    rw.kind = node.kind; rw.original_type = node.original_type; rw.table_index = node.table_index;
    rw.group_index = node.group_index; rw.aggregate_index = node.aggregate_index; rw.groupings_index = node.groupings_index;
    rw.output_bindings = node.output_bindings; rw.output_types = node.output_types; rw.children = node.children;
    rw.grouping_sets = node.grouping_sets; rw.grouping_functions = node.grouping_functions;
    rw.has_grouping_sets = node.has_grouping_sets; rw.has_agg_filters = node.has_agg_filters;
    rw.has_estimated_cardinality = node.has_estimated_cardinality; rw.estimated_cardinality = node.estimated_cardinality;
    for (size_t g = 0u; g < node.groups.size(); ++g) rw.groups.push_back(node.groups[g]->Copy());
    for (size_t a = 0u; a < node.expressions.size(); ++a) {
        const BoundAggregateExpression &ba = node.expressions[a]->Cast<BoundAggregateExpression>();
        const std::string l = CanonicalFuncName(ba);
        const bool is_topk = ((l == "min" || l == "max") && ba.children.size() == 2u);
        auto nb = CloneAggregateNormalized(ba, ba.IsDistinct() && IsIdempotentDistinctAggName(l) && !is_topk,
            ba.order_bys && !ba.order_bys->orders.empty() && IsOrderInsensitiveAggName(l), false, nullptr);
        rw.extended_agg_specs.push_back(BuildExecExtSpecFromAgg(*nb));
        rw.expressions.push_back(std::move(nb));
    }
    rw.has_extended_aggs = true;
    return rw;
}

void ClassifyCustomDistinctAggLayout(const BoundAggregateExpression &ba, bool &is_multi_cnt_out,
                                     bool &allow_null0_out, size_t &nval_out, bool &has_ord_out) {
    const std::string l = CanonicalFuncName(ba);
    is_multi_cnt_out = (l == "count" && (ba.children.size() >= 2u ||
                                         (ba.children.size() == 1u && ba.children[0] &&
                                          ba.children[0]->return_type.IsNested())));
    const bool is_two_arg = (l == "corr" || l == "covar_pop" || l == "covar_samp" || IsArgMinMaxAggName(l) || IsRegrAggName(l));
    allow_null0_out = (l == "arg_min_null" || l == "arg_max_null");
    nval_out = is_multi_cnt_out ? ba.children.size() : (is_two_arg ? 2u : 1u);
    has_ord_out = OrderedFloatOp(ba) || (ba.order_bys && !ba.order_bys->orders.empty() && !IsOrderInsensitiveAggName(l));
}

// 6. Relational-Ext Pure Classifiers & Scalar Param Validators

bool IsRegrAggName(const std::string &l) {
    return l == "regr_count" || l == "regr_avgx" || l == "regr_avgy" || l == "regr_sxx" ||
           l == "regr_syy" || l == "regr_sxy" || l == "regr_slope" || l == "regr_intercept" || l == "regr_r2";
}

bool IsRelationalExtAggregate(const BoundAggregateExpression &ba) {
    if (ba.IsDistinct()) return false;
    const std::string l = CanonicalFuncName(ba);
    if (l == "skewness" || l == "kurtosis" || l == "kurtosis_pop" || l == "mad" || IsRegrAggName(l)) return true;
    if ((l == "min" || l == "max") && ba.children.size() == 2u && ba.return_type.id() == LogicalTypeId::LIST) return true;
    if (IsArgMinMaxAggName(l)) {
        if (ba.children.size() == 3u && ba.return_type.id() == LogicalTypeId::LIST) return true;
        if (ba.children.size() == 2u && ba.order_bys && !ba.order_bys->orders.empty()) return true;
    }
    if ((l == "quantile_cont" || l == "quantile_disc" || l == "quantile") && ba.return_type.id() == LogicalTypeId::LIST) {
        std::vector<double> qs; bool q_desc = false; std::string ignored;
        std::vector<TenzzaAggExtSpec> ranks;
        if (LowerMultiQuantileParams(ba, qs, q_desc, ignored, &ranks)) {
            for (double q : qs) if (std::isnan(q)) return true;
            if (!ba.children.empty() && ba.children[0]) {
                const auto id = ba.children[0]->return_type.id();
                if (id == LogicalTypeId::FLOAT || id == LogicalTypeId::DOUBLE) return false;
            }
            if (q_desc) return true;
            for (const auto &rank : ranks) if (::tenzza::common::quantile::IsDecimal(rank)) return true;
        }
    }
    return l == "mode" && ba.children.size() == 1u && ba.children[0] && ba.children[0]->return_type.id() == LogicalTypeId::INTERVAL;
}

TopKListAggParams ParseTopKListAggParams(ClientContext &client, const BoundAggregateExpression &ba,
                                         const std::string &lname) {
    const bool is_minmax = lname == "min" || lname == "max";
    const bool is_max = lname == "max" || lname == "arg_max" || lname == "argmax" || lname == "max_by" || lname == "arg_max_null";
    const bool allow_null_val = lname == "arg_min_null" || lname == "arg_max_null";
    const size_t k_idx = is_minmax ? 1u : 2u;
    if (ba.children.size() <= k_idx || !ba.children[0] || !ba.children[k_idx] || (!is_minmax && !ba.children[1]))
        throw InternalException(lname + " top-k LIST aggregate missing required arguments");
    const auto &k = *ba.children[k_idx];
    if (!k.IsFoldable() || !k.IsScalar())
        throw NotImplementedException(lname + " top-k requires constant/scalar k on GPU");
    return {is_minmax, is_max, allow_null_val, ExpressionExecutor::EvaluateScalar(client, k)};
}

// DuckDB evaluates scalar inputs before FILTER, then checks n only on
// initialization of the first heap that has a non-NULL candidate.
int64_t TopKListAggParams::ValidatedLength() const {
    const char *family = is_minmax ? "MIN/MAX" : "arg_min/arg_max";
    if (length.IsNull()) throw InvalidInputException("Invalid input for %s: n value cannot be NULL", family);
    const int64_t n = length.DefaultCastAs(LogicalType::BIGINT).GetValue<int64_t>();
    if (n <= 0LL) throw InvalidInputException("Invalid input for %s: n value must be > 0", family);
    if (n >= 1000000LL) throw InvalidInputException("Invalid input for %s: n value must be < 1000000", family);
    return n;
}

void ParseLimitPercentParams(ClientContext &client, const ExecNode &node, bool &has_pct_out, double &pct_val_out,
                             bool &has_expr_cnt_out, uint64_t &expr_cnt_out, uint64_t &offset_out) {
    has_pct_out = false; pct_val_out = 100.0; has_expr_cnt_out = false; expr_cnt_out = 0ULL; offset_out = 0ULL;
    if (!node.expressions.empty() && node.expressions[0]) {
        Value lv;
        if (!ExpressionExecutor::TryEvaluateScalar(client, *node.expressions[0], lv))
            throw NotImplementedException("Non-scalar LIMIT expression unsupported on GPU");
        const LogicalTypeId tid = node.expressions[0]->return_type.id();
        if (tid == LogicalTypeId::DOUBLE || tid == LogicalTypeId::FLOAT) {
            if (!lv.IsNull()) {
                pct_val_out = lv.DefaultCastAs(LogicalType::DOUBLE).GetValue<double>();
                if (Value::IsNan(pct_val_out) || pct_val_out < 0.0 || pct_val_out > 100.0)
                    throw OutOfRangeException("Limit percent out of range, should be between 0% and 100%");
                has_pct_out = true;
            }
        } else if (!lv.IsNull()) {
            const int64_t iv = lv.DefaultCastAs(LogicalType::BIGINT).GetValue<int64_t>();
            if (iv < 0LL) throw OutOfRangeException("Limit cannot be negative");
            has_expr_cnt_out = true; expr_cnt_out = static_cast<uint64_t>(iv);
        }
    }
    if (node.has_offset) {
        if (node.offset_val < 0LL) throw OutOfRangeException("Offset cannot be negative");
        offset_out = static_cast<uint64_t>(node.offset_val);
    } else if (node.expressions.size() >= 2u && node.expressions[1]) {
        Value ov;
        if (!ExpressionExecutor::TryEvaluateScalar(client, *node.expressions[1], ov))
            throw NotImplementedException("Non-scalar OFFSET expression unsupported on GPU");
        if (!ov.IsNull()) {
            const int64_t iv = ov.DefaultCastAs(LogicalType::BIGINT).GetValue<int64_t>();
            if (iv < 0LL) throw OutOfRangeException("Offset cannot be negative");
            offset_out = static_cast<uint64_t>(iv);
        }
    }
}

// 7. Extended Temporal Pure Validation Classifiers

bool IsTemporalExtractOrTruncFuncName(const std::string &lname, size_t arity) {
    if (arity == 1u) {
        const std::string nu = expr_lower_detail::NormalizeDatePartUnit(lname);
        static const char *const kUnits[] = {
            "year", "quarter", "month", "day", "hour", "minute", "second", "millisecond",
            "microsecond", "dow", "isodow", "doy", "week", "isoyear", "yearweek", "decade",
            "century", "millennium", "epoch", "julian", "era"};
        if (lname == "last_day") return true;
        for (size_t i = 0u; i < sizeof(kUnits) / sizeof(kUnits[0]); ++i) if (nu == kUnits[i]) return true;
        return false;
    }
    if (arity == 2u) {
        return lname == "date_part" || lname == "datepart" || lname == "extract" ||
               lname == "date_trunc" || lname == "datetrunc" || lname == "time_bucket" || lname == "+" || lname == "-";
    }
    return arity == 3u && (lname == "date_diff" || lname == "datediff" || lname == "time_bucket");
}

bool IsDateTruncTemporalArgId(LogicalTypeId id) { return IsDateTruncTemporalRetId(id) || id == LogicalTypeId::INTERVAL; }
bool IsSubSecDateTruncUnit(const std::string &lu) { return lu == "microsecond" || lu == "millisecond"; }
bool IsSupportedDateTruncUnit(const std::string &lu) {
    return IsSubSecDateTruncUnit(lu) || IsSubDayDateTruncUnit(lu) || IsCalendarDateTruncUnit(lu);
}

void ValidateTimeBucketIntervalOrThrow(const interval_t &iv) {
    if (iv.months != 0 && (iv.days != 0 || iv.micros != 0))
        throw InvalidInputException("Month intervals cannot have day or time component");
    int64_t bucket_us = 0LL;
    const bool is_micros = (iv.months == 0 && expr_lower_detail::TryIntervalFixedMicros(iv.days, iv.micros, bucket_us) && bucket_us > 0LL);
    if (!is_micros && !(iv.months > 0 && iv.days == 0 && iv.micros == 0))
        throw InvalidInputException("Period must be greater than 0");
}

bool ResolveIntervalDateTruncDivisors(const std::string &lu, int64_t &m_div_out, int64_t &d_div_out, int64_t &u_div_out) {
    struct IvTruncRule { const char *unit; int64_t m_div, d_div, u_div; };
    static const IvTruncRule kRules[] = {
        {"millisecond", -1, -1, 1000LL}, {"second", -1, -1, 1000000LL}, {"epoch", -1, -1, 1000000LL},
        {"minute", -1, -1, 60000000LL}, {"hour", -1, -1, 3600000000LL},
        {"day", -1, -1, 0}, {"dow", -1, -1, 0}, {"isodow", -1, -1, 0}, {"doy", -1, -1, 0}, {"julian", -1, -1, 0},
        {"week", -1, 7LL, 0}, {"yearweek", -1, 7LL, 0}, {"month", -1, 0, 0}, {"quarter", 3LL, 0, 0},
        {"year", 12LL, 0, 0}, {"isoyear", 12LL, 0, 0}, {"decade", 120LL, 0, 0}, {"century", 1200LL, 0, 0}, {"millennium", 12000LL, 0, 0},
    };
    for (size_t i = 0u; i < sizeof(kRules) / sizeof(kRules[0]); ++i) {
        if (lu == kRules[i].unit) { m_div_out = kRules[i].m_div; d_div_out = kRules[i].d_div; u_div_out = kRules[i].u_div; return true; }
    }
    return false;
}

bool ValidateDateTruncForExec(const BoundFunctionExpression &fn, std::string &fail_reason) {
    bool supported = false;
    if (fn.children.size() == 2u && fn.children[0] && fn.children[1] &&
        fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR && IsDateTruncTemporalArgId(fn.children[1]->return_type.id())) {
        const LogicalTypeId rid = fn.return_type.id(), arg_id = fn.children[1]->return_type.id();
        bool unit_null = false; std::string unit_str;
        const bool is_const = expr_lower_detail::TryExtractConstVarchar(*fn.children[0], unit_null, unit_str);
        const std::string lu = is_const && !unit_null ? expr_lower_detail::NormalizeDatePartUnit(unit_str) : std::string();
        if (arg_id == LogicalTypeId::INTERVAL) {
            supported = (rid == LogicalTypeId::INTERVAL) && (!is_const || unit_null || IsSupportedDateTruncUnit(lu));
        } else if (arg_id == LogicalTypeId::TIMESTAMP_TZ) {
            const bool has_tz = (GetM6LongTailApi().eval_tzdb_zone != nullptr);
            supported = (rid == LogicalTypeId::TIMESTAMP_TZ) &&
                        (!is_const ? has_tz : (unit_null || IsSubSecDateTruncUnit(lu) || (IsSupportedDateTruncUnit(lu) && has_tz)));
        } else if (IsDateTruncTemporalRetId(rid) && rid != LogicalTypeId::TIMESTAMP_TZ) {
            supported = !is_const || unit_null || IsSubSecDateTruncUnit(lu) || IsCalendarDateTruncUnit(lu) ||
                        (IsSubDayDateTruncUnit(lu) && rid != LogicalTypeId::DATE);
        }
    }
    if (!supported) { fail_reason = "UNSUPPORTED_DATE_TRUNC: unsupported DATE_TRUNC unit or argument/return type"; return false; }
    return true;
}

bool ValidateTimeBucketForExec(const BoundFunctionExpression &fn, bool &matched,
                               std::vector<size_t> &child_indices_to_validate, std::string &fail_reason) {
    (void)fail_reason; matched = false; child_indices_to_validate.clear();
    if ((fn.children.size() != 2u && fn.children.size() != 3u) || !fn.children[0] || !fn.children[1] ||
        fn.children[0]->return_type.id() != LogicalTypeId::INTERVAL) return true;
    const LogicalTypeId sid = fn.children[1]->return_type.id();
    if ((sid != LogicalTypeId::DATE && sid != LogicalTypeId::TIMESTAMP && sid != LogicalTypeId::TIMESTAMP_TZ) ||
        fn.return_type.id() != sid) return true;
    bool iv_null = false; interval_t iv;
    if (!expr_lower_detail::TryExtractConstInterval(*fn.children[0], iv_null, iv)) child_indices_to_validate.push_back(0u);
    child_indices_to_validate.push_back(1u);
    if (fn.children.size() == 3u && fn.children[2]) {
        const LogicalTypeId id2 = fn.children[2]->return_type.id();
        if (id2 == LogicalTypeId::INTERVAL) {
            bool off_null = false; interval_t off_iv;
            if (!expr_lower_detail::TryExtractConstInterval(*fn.children[2], off_null, off_iv)) child_indices_to_validate.push_back(2u);
        } else if (id2 == sid || (id2 == LogicalTypeId::VARCHAR && sid == LogicalTypeId::TIMESTAMP_TZ &&
                                  GetM6LongTailApi().eval_tzdb_zone != nullptr)) {
            child_indices_to_validate.push_back(2u);
        } else return true;
    }
    matched = true; return true;
}

bool IsSupportedExtendedTemporalAddSubExpr(const BoundFunctionExpression &fn, const std::string &lname) {
    const LogicalTypeId lid = fn.children[0]->return_type.id(), rid = fn.children[1]->return_type.id(), ret_id = fn.return_type.id();
    const bool is_date_sub = (lname == "-" && lid == LogicalTypeId::DATE && rid == LogicalTypeId::DATE && ret_id == LogicalTypeId::BIGINT);
    const bool is_date_int = (ret_id == LogicalTypeId::DATE &&
                              ((lid == LogicalTypeId::DATE && fn.children[1]->return_type.IsIntegral()) ||
                               (lname == "+" && rid == LogicalTypeId::DATE && fn.children[0]->return_type.IsIntegral())));
    if (is_date_sub || is_date_int) return true;
    if (ret_id == LogicalTypeId::TIMESTAMP || ret_id == LogicalTypeId::DATE) {
        const Expression *t_arg = nullptr, *iv_arg = nullptr;
        if ((lid == LogicalTypeId::DATE || lid == LogicalTypeId::TIMESTAMP) && rid == LogicalTypeId::INTERVAL) {
            t_arg = fn.children[0].get(); iv_arg = fn.children[1].get();
        } else if (lname == "+" && lid == LogicalTypeId::INTERVAL && (rid == LogicalTypeId::DATE || rid == LogicalTypeId::TIMESTAMP)) {
            t_arg = fn.children[1].get(); iv_arg = fn.children[0].get();
        }
        bool iv_null = false; interval_t iv; int64_t total_us = 0LL;
        if (t_arg && iv_arg && expr_lower_detail::TryExtractConstInterval(*iv_arg, iv_null, iv) &&
            (iv_null || (expr_lower_detail::TryIntervalFixedMicros(iv.days, iv.micros, total_us) &&
                         (ret_id == LogicalTypeId::TIMESTAMP || (t_arg->return_type.id() == LogicalTypeId::DATE && iv.micros == 0LL)))))
            return true;
    }
    return false;
}

bool ShouldKeepConstTemporalChild(const BoundFunctionExpression &fn, const std::string &lname,
                                  size_t child_idx, bool &invalid_out) {
    invalid_out = false;
    const Expression &child = *fn.children[child_idx];
    if (child_idx == 0u && (lname == "date_part" || lname == "datepart" || lname == "extract" ||
                            lname == "date_trunc" || lname == "datetrunc" || lname == "date_diff" || lname == "datediff")) {
        bool u_null = false; std::string u_str;
        if (!expr_lower_detail::TryExtractConstVarchar(child, u_null, u_str)) { invalid_out = true; return false; }
        return true;
    }
    if ((lname == "+" || lname == "-") && child.return_type.id() == LogicalTypeId::INTERVAL) {
        bool iv_null = false; interval_t iv;
        if (!expr_lower_detail::TryExtractConstInterval(child, iv_null, iv)) { invalid_out = true; return false; }
        return true;
    }
    return false;
}

// ============================================================================
// 8. Pure Static AST Matchers & SIP/Hash/Row/SmallDomain Classifiers (ZT-02)
// ============================================================================

namespace {

inline uint64_t PackPlannerSipBindingKey(const ColumnBinding &b) {
    return (static_cast<uint64_t>(b.table_index) << 32u) |
           static_cast<uint64_t>(static_cast<uint32_t>(b.column_index));
}

bool PlannerExprContainsErrorFunc(const Expression &expr) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_FUNCTION &&
        CanonicalFuncName(expr.Cast<BoundFunctionExpression>()) == "error") {
        return true;
    }
    bool found = false;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (!found && PlannerExprContainsErrorFunc(child)) {
            found = true;
        }
    });
    return found;
}

bool MatchSmallDomainTemporalUnit(const std::string &u, TenzzaExprOp &op_out, bool &is_doy_out,
                                  bool &is_year_out, uint64_t &max_ndv_out) {
    is_doy_out = false;
    is_year_out = false;
    if (u == "year" || u == "yr" || u == "years" || u == "yrs") {
        op_out = TENZZA_EOP_EXTRACT_YEAR; is_year_out = true; max_ndv_out = 256ULL; return true;
    }
    if (u == "quarter" || u == "quarters") {
        op_out = TENZZA_EOP_EXTRACT_QUARTER; max_ndv_out = 5ULL; return true;
    }
    if (u == "month" || u == "mon" || u == "months" || u == "mons") {
        op_out = TENZZA_EOP_EXTRACT_MONTH; max_ndv_out = 13ULL; return true;
    }
    if (u == "day" || u == "dayofmonth" || u == "days") {
        op_out = TENZZA_EOP_EXTRACT_DAY; max_ndv_out = 32ULL; return true;
    }
    if (u == "hour" || u == "hr" || u == "hours" || u == "hrs") {
        op_out = TENZZA_EOP_EXTRACT_HOUR; max_ndv_out = 25ULL; return true;
    }
    if (u == "minute" || u == "min" || u == "minutes" || u == "mins") {
        op_out = TENZZA_EOP_EXTRACT_MINUTE; max_ndv_out = 61ULL; return true;
    }
    if (u == "second" || u == "sec" || u == "seconds" || u == "secs") {
        op_out = TENZZA_EOP_EXTRACT_SECOND; max_ndv_out = 61ULL; return true;
    }
    if (u == "dow" || u == "dayofweek") {
        op_out = TENZZA_EOP_EXTRACT_DOW; max_ndv_out = 8ULL; return true;
    }
    if (u == "week" || u == "weeks") {
        op_out = TENZZA_EOP_EXTRACT_WEEK; max_ndv_out = 55ULL; return true;
    }
    if (u == "doy" || u == "dayofyear") {
        op_out = TENZZA_EOP_EXTRACT_DOY; is_doy_out = true; max_ndv_out = 367ULL; return true;
    }
    return false;
}

std::shared_ptr<TzdbTableHandle> ResolvePlannerTzdbForScan(const ExecNode &scan_node,
                                                           ClientContext *client_opt) {
    if (scan_node.kind != ExecNodeKind::SEQ_SCAN || !scan_node.bind_data) {
        return std::shared_ptr<TzdbTableHandle>();
    }
    if (client_opt != nullptr) {
        return ast_analysis::ResolveTzdbHandleForScan(*client_opt, scan_node);
    }
    std::shared_ptr<TzdbTableHandle> tz = GetTzdbHandleFromBindData(scan_node.bind_data.get());
    if (!tz) {
        const TableScanBindData *ts =
            TryAsTableScanBindData(scan_node.table_function, scan_node.bind_data.get());
        if (DuckTableEntry *dt =
                ts ? TryAsDuckTableEntry(&const_cast<TableCatalogEntry &>(ts->table)) : nullptr) {
            tz = TzdbRegistry::Instance().FindForDuckTable(*dt);
        }
    }
    return tz;
}

} // namespace

bool AnalyzeSipProbeTzdbPlan(const ExecNode &probe_root, PlannerSipProbeTzdbPlan &out,
                             ClientContext *client_opt) {
    out = PlannerSipProbeTzdbPlan();
    const ExecNode *cur = &probe_root;
    while (cur && cur->kind == ExecNodeKind::PROJECTION && out.proj_chain.size() < 2u &&
           cur->children.size() == 1u && cur->children[0]) {
        out.proj_chain.push_back(cur);
        cur = cur->children[0].get();
    }
    while (cur && cur->kind == ExecNodeKind::FILTER && out.filter_chain.size() < 2u &&
           cur->children.size() == 1u && cur->children[0]) {
        out.filter_chain.push_back(cur);
        cur = cur->children[0].get();
    }
    if (!cur || cur->kind != ExecNodeKind::SEQ_SCAN || !cur->bind_data ||
        !cur->table_function.projection_pushdown) {
        return false;
    }
    std::shared_ptr<TzdbTableHandle> tz = ResolvePlannerTzdbForScan(*cur, client_opt);
    if (!tz || tz->rg_count() == 0u || tz->total_rows() == 0ULL) {
        return false;
    }
    const ExecNode &scan_node = *cur;
    const bool use_proj_ids = !scan_node.projection_ids.empty();
    const size_t n_scan_out = scan_node.output_bindings.size();
    if (n_scan_out == 0u) {
        return false;
    }
    out.scan_out_rel_cols.reserve(n_scan_out);
    for (size_t i = 0u; i < n_scan_out; ++i) {
        const idx_t rel_col = use_proj_ids ? scan_node.projection_ids[i] : static_cast<idx_t>(i);
        if (rel_col >= scan_node.column_ids.size()) {
            return false;
        }
        out.scan_out_rel_cols.push_back(rel_col);
    }
    auto register_rel_col = [&](idx_t rel_col) -> bool {
        if (out.rel_to_batch_slot.find(rel_col) != out.rel_to_batch_slot.end()) {
            return true;
        }
        if (rel_col >= scan_node.column_ids.size()) {
            return false;
        }
        const ColumnIndex &ci = scan_node.column_ids[rel_col];
        PlannerSipTzdbColSpec sp;
        sp.rel_col_idx = rel_col;
        if (ci.IsRowIdColumn()) {
            sp.is_row_id = true;
            sp.tzdb_col_idx = 0xFFFFFFFFu;
        } else if (ci.IsVirtualColumn()) {
            return false;
        } else {
            const uint32_t cidx = static_cast<uint32_t>(ci.GetPrimaryIndex());
            if (cidx >= tz->num_cols() || tz->col_schema(cidx).logical_type == TZDB_TYPE_HUGEINT) {
                return false;
            }
            const LogicalType &lt = tz->duckdb_types()[cidx];
            std::string coll;
            TenzzaDType dt = TENZZA_DTYPE_I64;
            if (HasNonBinaryVarcharCollationInType(lt, coll) ||
                !TryMapLogicalTypeToBridgeDType(lt, dt) || dt == TENZZA_DTYPE_I128) {
                return false;
            }
            sp.tzdb_col_idx = cidx;
            sp.logical_type = lt;
            sp.dtype = dt;
            sp.is_varchar = (tz->col_schema(cidx).logical_type == TZDB_TYPE_VARCHAR ||
                             dt == TENZZA_DTYPE_VARCHAR);
        }
        out.rel_to_batch_slot[rel_col] = out.batch_cols.size();
        out.batch_cols.push_back(sp);
        return true;
    };
    if (scan_node.table_filters) {
        for (const auto &entry : scan_node.table_filters->filters) {
            if (entry.second && !register_rel_col(entry.first)) {
                return false;
            }
        }
    }
    for (size_t i = 0u; i < n_scan_out; ++i) {
        if (!register_rel_col(out.scan_out_rel_cols[i])) {
            return false;
        }
    }
    out.scan_out_specs.reserve(n_scan_out);
    for (size_t i = 0u; i < n_scan_out; ++i) {
        out.scan_out_specs.push_back(out.batch_cols[out.rel_to_batch_slot[out.scan_out_rel_cols[i]]]);
    }
    std::unordered_map<uint64_t, uint32_t> cur_bcol;
    std::unordered_map<uint64_t, LogicalType> cur_btype;
    std::vector<int64_t> cur_scol(n_scan_out, -1LL);
    std::vector<LogicalType> cur_stype(n_scan_out, LogicalType::INVALID);
    for (size_t i = 0u; i < n_scan_out; ++i) {
        if (!out.scan_out_specs[i].is_row_id) {
            const uint64_t bk = PackPlannerSipBindingKey(scan_node.output_bindings[i]);
            cur_bcol[bk] = out.scan_out_specs[i].tzdb_col_idx;
            cur_btype[bk] = out.scan_out_specs[i].logical_type;
            cur_scol[i] = static_cast<int64_t>(out.scan_out_specs[i].tzdb_col_idx);
            cur_stype[i] = out.scan_out_specs[i].logical_type;
        }
    }
    for (size_t f = out.filter_chain.size(); f > 0u; --f) {
        const ExecNode &flt = *out.filter_chain[f - 1u];
        if (flt.projection_map.empty()) {
            continue;
        }
        std::vector<int64_t> nsc(flt.projection_map.size(), -1LL);
        std::vector<LogicalType> nst(flt.projection_map.size(), LogicalType::INVALID);
        std::unordered_map<uint64_t, uint32_t> nbc;
        std::unordered_map<uint64_t, LogicalType> nbt;
        for (size_t i = 0u; i < flt.projection_map.size() && i < flt.output_bindings.size(); ++i) {
            const idx_t src = flt.projection_map[i];
            if (src < cur_scol.size() && cur_scol[src] >= 0LL) {
                nsc[i] = cur_scol[src];
                nst[i] = cur_stype[src];
                const uint64_t bk = PackPlannerSipBindingKey(flt.output_bindings[i]);
                nbc[bk] = static_cast<uint32_t>(nsc[i]);
                nbt[bk] = nst[i];
            }
        }
        cur_scol = std::move(nsc);
        cur_stype = std::move(nst);
        cur_bcol = std::move(nbc);
        cur_btype = std::move(nbt);
    }
    for (size_t p = out.proj_chain.size(); p > 0u; --p) {
        const ExecNode &proj = *out.proj_chain[p - 1u];
        std::vector<int64_t> nsc(proj.expressions.size(), -1LL);
        std::vector<LogicalType> nst(proj.expressions.size(), LogicalType::INVALID);
        std::unordered_map<uint64_t, uint32_t> nbc;
        std::unordered_map<uint64_t, LogicalType> nbt;
        for (size_t i = 0u; i < proj.expressions.size() && i < proj.output_bindings.size(); ++i) {
            if (!proj.expressions[i]) {
                continue;
            }
            const Expression &e = *proj.expressions[i];
            int64_t tc = -1LL;
            LogicalType tt = LogicalType::INVALID;
            if (e.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
                const BoundColumnRefExpression &cr = e.Cast<BoundColumnRefExpression>();
                const uint64_t sk = PackPlannerSipBindingKey(cr.binding);
                auto it = cur_bcol.find(sk);
                if (cr.depth == 0 && it != cur_bcol.end() && cur_btype[sk] == e.return_type) {
                    tc = static_cast<int64_t>(it->second);
                    tt = cur_btype[sk];
                }
            } else if (e.GetExpressionClass() == ExpressionClass::BOUND_REF) {
                const idx_t slot = e.Cast<BoundReferenceExpression>().index;
                if (slot < cur_scol.size() && cur_scol[slot] >= 0LL &&
                    cur_stype[slot] == e.return_type) {
                    tc = cur_scol[slot];
                    tt = cur_stype[slot];
                }
            }
            if (tc >= 0LL) {
                nsc[i] = tc;
                nst[i] = tt;
                const uint64_t bk = PackPlannerSipBindingKey(proj.output_bindings[i]);
                nbc[bk] = static_cast<uint32_t>(tc);
                nbt[bk] = tt;
            }
        }
        cur_scol = std::move(nsc);
        cur_stype = std::move(nst);
        cur_bcol = std::move(nbc);
        cur_btype = std::move(nbt);
    }
    out.scan_node = &scan_node;
    out.tz = std::move(tz);
    out.root_bind_to_tzdb_col = std::move(cur_bcol);
    out.root_bind_to_type = std::move(cur_btype);
    out.valid = true;
    return true;
}

bool ResolvePathSepKind(ClientContext *client_opt, const Expression &sep_expr,
                        uint32_t &sep_kind_out) {
    if (sep_expr.return_type.id() == LogicalTypeId::SQLNULL) {
        sep_kind_out = 0u;
        return true;
    }
    bool sn = false;
    std::string sep;
    if (!ExtractConstVarcharValue(sep_expr, sn, sep, client_opt)) {
        return false;
    }
    sep_kind_out = sn ? 0u
                      : ((sep == "system" || sep == "forward_slash")
                             ? 1u
                             : (sep == "backslash" ? 2u : 0u));
    return true;
}

bool ResolveHashArgTag(const LogicalType &t, uint8_t &tag_out) {
    switch (t.id()) {
    case LogicalTypeId::SQLNULL:
        tag_out = 4u;
        return true;
    case LogicalTypeId::VARCHAR:
        if (!StringType::GetCollation(t).empty()) {
            return false;
        }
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
        tag_out = (w <= 4u) ? 5u : ((w <= 9u) ? 6u : 0u);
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
    case LogicalTypeId::TIME_TZ:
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

bool MatchRowStructPackExpr(const Expression &expr, std::vector<const Expression *> &fields_out) {
    fields_out.clear();
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_FUNCTION ||
        expr.return_type.id() != LogicalTypeId::STRUCT) {
        return false;
    }
    const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
    const std::string fn_name = CanonicalFuncName(fn);
    if ((fn_name != "row" && fn_name != "struct_pack") || fn.children.size() < 2u) {
        return false;
    }
    fields_out.reserve(fn.children.size());
    for (size_t i = 0u; i < fn.children.size(); ++i) {
        if (!fn.children[i]) {
            return false;
        }
        std::string coll;
        if (ExprProgramLowerer::HasNonBinaryVarcharCollation(*fn.children[i], coll)) {
            throw NotImplementedException("NON_BINARY_COLLATION: " + coll);
        }
        TenzzaDType dt = TENZZA_DTYPE_I64;
        if (!TryMapLogicalTypeToBridgeDType(fn.children[i]->return_type, dt)) {
            return false;
        }
        fields_out.push_back(fn.children[i].get());
    }
    return true;
}

bool MatchSmallDomainExtractExpr(const Expression &expr, PlannerSmallDomainExtractSpec &spec_out) {
    spec_out = PlannerSmallDomainExtractSpec();
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) {
        return false;
    }
    const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
    const LogicalTypeId rid = fn.return_type.id();
    const std::string cname = CanonicalFuncName(fn);

    if (rid == LogicalTypeId::VARCHAR && cname == "strftime" && fn.children.size() == 2u &&
        fn.children[0] && fn.children[1] &&
        fn.children[1]->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
        const Value &fv = fn.children[1]->Cast<BoundConstantExpression>().value;
        const Expression *sarg = fn.children[0].get();
        const LogicalTypeId cid = sarg->return_type.id();
        if (fv.IsNull() || fv.type().id() != LogicalTypeId::VARCHAR ||
            (cid != LogicalTypeId::DATE && cid != LogicalTypeId::TIMESTAMP) ||
            sarg->IsVolatile() || sarg->HasSubquery() || PlannerExprContainsErrorFunc(*sarg)) {
            return false;
        }
        const std::string fmt = StringValue::Get(fv);
        TenzzaExprOp op = TENZZA_EOP_DATE_TRUNC_DAY;
        LogicalType ntype = LogicalType::DATE;
        TenzzaDType ndt = TENZZA_DTYPE_I32;
        uint64_t ndv = 0ULL;
        if (fmt == "%Y-%m-%d" || fmt == "%F" || fmt == "%Y/%m/%d") {
            ndv = 16384ULL;
        } else if (fmt == "%Y-%m") {
            op = TENZZA_EOP_DATE_TRUNC_MONTH; ndv = 2048ULL;
        } else if (fmt == "%Y") {
            op = TENZZA_EOP_DATE_TRUNC_YEAR; ndv = 256ULL;
        } else if (fmt == "%Y-%m-%d %H") {
            op = TENZZA_EOP_DATE_TRUNC_HOUR; ntype = LogicalType::TIMESTAMP;
            ndt = TENZZA_DTYPE_I64; ndv = 65536ULL;
        } else if (fmt == "%Y-%m-%d %H:%M") {
            op = TENZZA_EOP_DATE_TRUNC_MINUTE; ntype = LogicalType::TIMESTAMP;
            ndt = TENZZA_DTYPE_I64; ndv = 262144ULL;
        } else if (fmt == "%Y-%m-%d %H:%M:%S" || fmt == "%F %T") {
            op = TENZZA_EOP_DATE_TRUNC_SECOND; ntype = LogicalType::TIMESTAMP;
            ndt = TENZZA_DTYPE_I64; ndv = 1048576ULL;
        } else {
            return false;
        }
        spec_out.active = true;
        spec_out.is_strftime = true;
        spec_out.extract_op = op;
        spec_out.arg_expr = sarg;
        spec_out.narrow_type = ntype;
        spec_out.narrow_dtype = ndt;
        spec_out.strftime_fmt = fmt;
        spec_out.est_max_ndv = ndv;
        return true;
    }

    if (rid != LogicalTypeId::BIGINT && rid != LogicalTypeId::INTEGER) {
        return false;
    }
    TenzzaExprOp op = TENZZA_EOP_EXTRACT_MINUTE;
    bool is_doy = false;
    bool is_year = false;
    bool matched = false;
    uint64_t max_ndv = 0ULL;
    const Expression *arg = nullptr;
    if (fn.children.size() == 1u && fn.children[0]) {
        matched = MatchSmallDomainTemporalUnit(cname, op, is_doy, is_year, max_ndv);
        if (matched) {
            arg = fn.children[0].get();
        }
    } else if ((cname == "date_part" || cname == "extract") && fn.children.size() == 2u &&
               fn.children[0] && fn.children[1] &&
               fn.children[0]->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
        const Value &uv = fn.children[0]->Cast<BoundConstantExpression>().value;
        if (!uv.IsNull() && uv.type().id() == LogicalTypeId::VARCHAR) {
            matched = MatchSmallDomainTemporalUnit(StringUtil::Lower(StringValue::Get(uv)), op,
                                                   is_doy, is_year, max_ndv);
            if (matched) {
                arg = fn.children[1].get();
            }
        }
    }
    if (!matched || arg == nullptr) {
        return false;
    }
    const LogicalTypeId cid = arg->return_type.id();
    if (cid != LogicalTypeId::DATE && cid != LogicalTypeId::TIMESTAMP &&
        cid != LogicalTypeId::TIME && cid != LogicalTypeId::TIMESTAMP_TZ) {
        return false;
    }
    if (cid == LogicalTypeId::TIME && op != TENZZA_EOP_EXTRACT_HOUR &&
        op != TENZZA_EOP_EXTRACT_MINUTE && op != TENZZA_EOP_EXTRACT_SECOND) {
        return false;
    }
    if (arg->IsVolatile() || arg->HasSubquery() || PlannerExprContainsErrorFunc(*arg)) {
        return false;
    }

    spec_out.active = true;
    spec_out.extract_op = op;
    spec_out.arg_expr = arg;
    spec_out.est_max_ndv = max_ndv;
    spec_out.narrow_type = is_year ? LogicalType::INTEGER
                                   : (is_doy ? LogicalType::USMALLINT : LogicalType::UTINYINT);
    spec_out.narrow_dtype =
        is_year ? TENZZA_DTYPE_I32 : (is_doy ? TENZZA_DTYPE_U16 : TENZZA_DTYPE_U8);
    return true;
}

} // namespace tenzza
} // namespace duckdb
