// SPDX-License-Identifier: Apache-2.0 AND LicenseRef-MITNAR-1.0
// Original code: Apache-2.0. Prebound composite COUNT(DISTINCT) planning helpers: MITNAR-1.0, TenzzaLab 2026.
// Internal planner-only AST & type helpers for `CompositeCountDistinctPlan` matching.
// Strict -std=c++11; SC-12 pure planner/ header (ZERO executor/ includes);
// ZERO SC-08 raw function.name lowering (CanonicalFuncName everywhere).
#pragma once

#include "plan/exec_ir.hpp"
#include "plan/func_alias_canonical.hpp"
#include "planner/column_type.hpp"
#include "planner/expr_program_lowerer.hpp"
#include "planner/fd_strip_and_rewriters.hpp"
#include "tenzza_agg_api.h"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/types/decimal.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace duckdb {
namespace tenzza {
namespace composite_distinct_detail {

inline uint64_t PackBindingKey(const ColumnBinding &b) {
    return (static_cast<uint64_t>(b.table_index) << 32u) | static_cast<uint64_t>(b.column_index);
}

inline void ThrowIfNonBinaryCollationExpr(const Expression &expr) {
    std::string coll;
    if (ExprProgramLowerer::HasNonBinaryVarcharCollation(expr, coll)) {
        throw NotImplementedException("NON_BINARY_COLLATION: " + coll);
    }
}

inline uint8_t GetStaticTwoFieldPackBitsLocal(const LogicalType &t) {
    switch (t.id()) {
    case LogicalTypeId::BOOLEAN:
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::UTINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::USMALLINT:
        return 16u;
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::UINTEGER:
    case LogicalTypeId::DATE:
        return 32u;
    default:
        return 0u;
    }
}

inline bool IsCheckedWideAggInputLocal(const LogicalType &t) {
    return t.id() == LogicalTypeId::HUGEINT || t.id() == LogicalTypeId::UHUGEINT ||
           (t.id() == LogicalTypeId::DECIMAL && DecimalType::GetWidth(t) > 28u);
}

inline bool HasTemporalKeyLeafLocal(const LogicalType &t) {
    switch (t.id()) {
    case LogicalTypeId::INTERVAL:
    case LogicalTypeId::TIME_TZ:
        return true;
    case LogicalTypeId::LIST:
    case LogicalTypeId::MAP:
        return HasTemporalKeyLeafLocal(ListType::GetChildType(t));
    case LogicalTypeId::ARRAY:
        return HasTemporalKeyLeafLocal(ArrayType::GetChildType(t));
    case LogicalTypeId::STRUCT: {
        const auto &fields = StructType::GetChildTypes(t);
        for (size_t i = 0u; i < fields.size(); ++i) {
            if (HasTemporalKeyLeafLocal(fields[i].second)) return true;
        }
        return false;
    }
    default:
        return false;
    }
}

inline bool CanGpuNormalizeTemporalTypeLocal(const LogicalType &t) {
    switch (t.id()) {
    case LogicalTypeId::INTERVAL:
    case LogicalTypeId::TIME_TZ:
        return true;
    case LogicalTypeId::LIST:
    case LogicalTypeId::MAP:
        return !HasTemporalKeyLeafLocal(ListType::GetChildType(t));
    case LogicalTypeId::ARRAY:
        return !HasTemporalKeyLeafLocal(ArrayType::GetChildType(t));
    case LogicalTypeId::STRUCT: {
        const auto &fields = StructType::GetChildTypes(t);
        for (size_t i = 0u; i < fields.size(); ++i) {
            if (!CanGpuNormalizeTemporalTypeLocal(fields[i].second)) return false;
        }
        return true;
    }
    default:
        return true;
    }
}

inline bool IsNormalizableTemporalStructType(const LogicalType &t) {
    return t.id() == LogicalTypeId::STRUCT && ResolveColumnType(t).IsNativeNested() &&
           !StructType::GetChildTypes(t).empty() && HasTemporalKeyLeafLocal(t) &&
           CanGpuNormalizeTemporalTypeLocal(t);
}

inline bool IsInspectableProjectionLayer(const ExecNode *node) {
    return node != nullptr && node->kind == ExecNodeKind::PROJECTION &&
           !node->is_scalar_subquery_error_guard && node->projection_map.empty() &&
           node->children.size() == 1u && node->children[0] != nullptr &&
           node->expressions.size() == node->output_bindings.size() &&
           node->expressions.size() == node->output_types.size();
}

inline bool ResolveRefSlotInProjection(const Expression &expr, const ExecNode &proj,
                                       size_t &slot_out) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        const auto &cr = expr.Cast<BoundColumnRefExpression>();
        if (cr.depth != 0) return false;
        const uint64_t key = PackBindingKey(cr.binding);
        for (size_t i = 0u; i < proj.output_bindings.size(); ++i) {
            if (PackBindingKey(proj.output_bindings[i]) == key) {
                slot_out = i;
                return true;
            }
        }
        return false;
    }
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_REF) {
        const idx_t idx = expr.Cast<BoundReferenceExpression>().index;
        if (idx < proj.expressions.size()) {
            slot_out = static_cast<size_t>(idx);
            return true;
        }
    }
    return false;
}

// Follows a bounded chain of passthrough column references across pure PROJECTION layers
// without ever mutating bindings or rebinding expressions across layers.
inline const Expression *ResolveThroughPassthroughProjChain(const Expression &expr,
                                                            const ExecNode *first_child,
                                                            size_t max_hops,
                                                            size_t &hops_out,
                                                            size_t &first_proj_slot_out) {
    hops_out = 0u;
    first_proj_slot_out = 0u;
    const Expression *cur_expr = &expr;
    const ExecNode *cur_proj = first_child;
    for (size_t hop = 0u; hop < max_hops && IsInspectableProjectionLayer(cur_proj); ++hop) {
        size_t ps = 0u;
        if (!ResolveRefSlotInProjection(*cur_expr, *cur_proj, ps)) break;
        const Expression *pe = cur_proj->expressions[ps].get();
        if (pe == nullptr || pe->return_type != cur_expr->return_type ||
            cur_proj->output_types[ps] != cur_expr->return_type) {
            break;
        }
        if (hop == 0u) first_proj_slot_out = ps;
        hops_out = hop + 1u;
        cur_expr = pe;
        cur_proj = cur_proj->children[0].get();
        const ExpressionClass cls = cur_expr->GetExpressionClass();
        if (cls != ExpressionClass::BOUND_COLUMN_REF && cls != ExpressionClass::BOUND_REF) {
            break;
        }
    }
    return cur_expr;
}

inline bool IsSiblingAggSingleShotCompatibleLocal(const BoundAggregateExpression &agg) {
    if (agg.order_bys && !agg.order_bys->orders.empty()) return false;
    const std::string lname = CanonicalFuncName(agg);
    const bool dist = agg.IsDistinct();
    if (lname == "count_star" || (lname == "count" && agg.children.empty())) {
        return !dist;
    }
    if (lname == "count") {
        if (agg.children.size() != 1u || !agg.children[0]) return false;
        const LogicalType &in_t = agg.children[0]->return_type;
        if (dist && HasTemporalKeyLeafLocal(in_t)) {
            return false;
        }
        return ResolveColumnType(in_t).Supported();
    }
    if (lname == "sum" || lname == "sum_no_overflow") {
        if (dist || agg.children.size() != 1u || !agg.children[0]) return false;
        const LogicalType &in_t = agg.children[0]->return_type;
        const ColumnTypeInfo ci = ResolveColumnType(in_t);
        if (!ci.Supported() || ci.UsesKeyEncoding() || IsCheckedWideAggInputLocal(in_t)) return false;
        return true;
    }
    if (lname == "avg") {
        if (dist || agg.children.size() != 1u || !agg.children[0]) return false;
        if (agg.return_type.id() != LogicalTypeId::DOUBLE) return false;
        const LogicalType &in_t = agg.children[0]->return_type;
        const ColumnTypeInfo ci = ResolveColumnType(in_t);
        if (!ci.Supported() || ci.UsesKeyEncoding() || IsCheckedWideAggInputLocal(in_t)) return false;
        return true;
    }
    if (lname == "min" || lname == "max") {
        if (dist || agg.children.size() != 1u || !agg.children[0]) return false;
        const LogicalType &in_t = agg.children[0]->return_type;
        const LogicalType &ret_t = agg.return_type;
        if (ret_t.id() == LogicalTypeId::INTERVAL || ret_t.id() == LogicalTypeId::TIME_TZ ||
            in_t.id() == LogicalTypeId::INTERVAL || in_t.id() == LogicalTypeId::TIME_TZ) {
            return false;
        }
        return ResolveColumnType(ret_t).Supported() && ResolveColumnType(in_t).Supported();
    }
    if (lname == "var_samp" || lname == "variance" || lname == "var_pop" ||
        lname == "stddev_samp" || lname == "stddev" || lname == "stddev_pop") {
        if (dist || agg.children.size() != 1u || !agg.children[0]) return false;
        if (agg.return_type.id() != LogicalTypeId::DOUBLE) return false;
        const LogicalType &in_t = agg.children[0]->return_type;
        const ColumnTypeInfo ci = ResolveColumnType(in_t);
        return ci.Supported() && !ci.UsesKeyEncoding();
    }
    return false;
}

inline bool TryBuildTwoStageSiblingSpecLocal(const BoundAggregateExpression &agg,
                                             CompositeSiblingAggSpec &sp_out) {
    sp_out = CompositeSiblingAggSpec();
    if (agg.IsDistinct() || agg.filter || (agg.order_bys && !agg.order_bys->orders.empty())) {
        return false;
    }
    const std::string lname = CanonicalFuncName(agg);
    if (lname == "count_star" || (lname == "count" && agg.children.empty())) {
        sp_out.s1_op = TENZZA_AGG_OP_COUNT_STAR;
        sp_out.s2_op = TENZZA_AGG_OP_SUM_I128;
        sp_out.s1_type = LogicalType::BIGINT;
        sp_out.s1_dtype = TENZZA_DTYPE_I64;
        sp_out.s2_type = LogicalType::HUGEINT;
        sp_out.s2_dtype = TENZZA_DTYPE_I128;
        return true;
    }
    if (agg.children.size() != 1u || !agg.children[0]) return false;
    const LogicalType &in_t = agg.children[0]->return_type;
    const LogicalType &ret_t = agg.return_type;
    if (!ResolveColumnType(in_t).Supported()) return false;
    if (lname == "count") {
        sp_out.has_value_child = true;
        sp_out.value_expr = agg.children[0].get();
        sp_out.s1_op = TENZZA_AGG_OP_COUNT;
        sp_out.s2_op = TENZZA_AGG_OP_SUM_I128;
        sp_out.s1_type = LogicalType::BIGINT;
        sp_out.s1_dtype = TENZZA_DTYPE_I64;
        sp_out.s2_type = LogicalType::HUGEINT;
        sp_out.s2_dtype = TENZZA_DTYPE_I128;
        return true;
    }
    if (lname == "sum" || lname == "sum_no_overflow") {
        // Reject floating-point and checked-wide sums: two-stage regrouping alters
        // summation order/cancellation/overflow behavior.
        if (in_t.id() == LogicalTypeId::FLOAT || in_t.id() == LogicalTypeId::DOUBLE ||
            ret_t.id() == LogicalTypeId::FLOAT || ret_t.id() == LogicalTypeId::DOUBLE) {
            return false;
        }
        if (ResolveColumnType(in_t).UsesKeyEncoding() || IsCheckedWideAggInputLocal(in_t)) {
            return false;
        }
        if (ret_t.id() == LogicalTypeId::DECIMAL) {
            if (in_t.id() != LogicalTypeId::SQLNULL &&
                (in_t.id() != LogicalTypeId::DECIMAL ||
                 DecimalType::GetScale(in_t) != DecimalType::GetScale(ret_t))) {
                return false;
            }
            const uint8_t scale = DecimalType::GetScale(ret_t);
            sp_out.has_value_child = true;
            sp_out.value_expr = agg.children[0].get();
            sp_out.cast_decimal_to_f64 = false;
            sp_out.s1_op = sp_out.s2_op = TENZZA_AGG_OP_SUM_I128;
            sp_out.s1_type = sp_out.s2_type = LogicalType::DECIMAL(38, scale);
            sp_out.s1_dtype = sp_out.s2_dtype = TENZZA_DTYPE_I128;
            return true;
        }
        if (ret_t.id() == LogicalTypeId::HUGEINT || ret_t.IsIntegral()) {
            if (!in_t.IsIntegral() && in_t.id() != LogicalTypeId::SQLNULL) return false;
            sp_out.has_value_child = true;
            sp_out.value_expr = agg.children[0].get();
            sp_out.cast_decimal_to_f64 = false;
            sp_out.s1_op = sp_out.s2_op = TENZZA_AGG_OP_SUM_I128;
            sp_out.s1_type = sp_out.s2_type = LogicalType::HUGEINT;
            sp_out.s1_dtype = sp_out.s2_dtype = TENZZA_DTYPE_I128;
            return true;
        }
        return false;
    }
    if (lname == "min" || lname == "max") {
        if (ret_t.id() == LogicalTypeId::INTERVAL || ret_t.id() == LogicalTypeId::TIME_TZ ||
            in_t.id() == LogicalTypeId::INTERVAL || in_t.id() == LogicalTypeId::TIME_TZ) {
            return false;
        }
        if (in_t != ret_t && in_t.id() != LogicalTypeId::SQLNULL) return false;
        const ColumnTypeInfo ci = ResolveColumnType(ret_t);
        if (!ci.Supported()) return false;
        sp_out.has_value_child = true;
        sp_out.value_expr = agg.children[0].get();
        sp_out.s1_op = sp_out.s2_op = (lname == "min") ? TENZZA_AGG_OP_MIN : TENZZA_AGG_OP_MAX;
        sp_out.s1_type = sp_out.s2_type = ret_t;
        sp_out.s1_dtype = sp_out.s2_dtype = ci.dtype;
        return true;
    }
    return false;
}

inline bool TryMatchRowStructPackPlanner(const Expression &expr,
                                         std::vector<const Expression *> &fields_out) {
    fields_out.clear();
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_FUNCTION ||
        expr.return_type.id() != LogicalTypeId::STRUCT ||
        !ResolveColumnType(expr.return_type).IsNativeNested()) {
        return false;
    }
    const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
    const std::string fn_name = CanonicalFuncName(fn);
    if ((fn_name != "row" && fn_name != "struct_pack") || fn.children.size() < 2u) return false;
    fields_out.reserve(fn.children.size());
    for (size_t i = 0u; i < fn.children.size(); ++i) {
        if (!fn.children[i]) return false;
        ThrowIfNonBinaryCollationExpr(*fn.children[i]);
        if (!ResolveColumnType(fn.children[i]->return_type).Supported()) return false;
        fields_out.push_back(fn.children[i].get());
    }
    return true;
}

} // namespace composite_distinct_detail
} // namespace tenzza
} // namespace duckdb
