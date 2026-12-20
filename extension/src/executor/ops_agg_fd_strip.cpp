// SPDX-License-Identifier: Apache-2.0
// Functional-dependency group-key stripping and integer interval non-throwing proofs.
// Strict -std=c++11.

#include "executor/ops_internal.hpp"
#include "planner/fragment_tpch_ops.hpp"
#include "planner/column_type.hpp"
#include "planner/expr_cast_policy.hpp"
#include "abi/ops_dispatch.hpp"
#include "storage/gpu_column_store_loader_internal.hpp"
#include "abi/column_bridge.hpp"
#include "executor/composite_keys.hpp"
#include "executor/expr_eval.hpp"
#include "executor/fragment_executor.hpp"
#include "executor/case_enum_key.hpp"
#include "executor/chunked_varchar_ops.hpp"
#include "executor/ops_agg_ext.hpp"
#include "executor/ops_join_sip.hpp"
#include "executor/ops_scan_limit.hpp"
#include "executor/ops_window_ext.hpp"
#include "executor/ops_pruner_helpers.hpp"
#include "abi/primitives_loader.hpp"
#include "storage/tzdb_cpu_plan.hpp"
#include "storage/tzdb_store.hpp"
#include "storage/tzdb_table_function.hpp"
#include "storage/duckdb_storage_stats.hpp"
#include "storage/row_group_pruner.hpp"
#include "tenzza_storage_api.h"
#include "tenzza_types.h"

#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/function/table/table_scan.hpp"

#include "duckdb/common/allocator.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/exception/conversion_exception.hpp"
#include "duckdb/common/operator/add.hpp"
#include "duckdb/common/operator/multiply.hpp"
#include "duckdb/common/operator/subtract.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/common/types/decimal.hpp"
#include "duckdb/common/types/hugeint.hpp"
#include "duckdb/execution/expression_executor.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_between_expression.hpp"
#include "duckdb/planner/expression/bound_case_expression.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/planner/filter/conjunction_filter.hpp"
#include "duckdb/planner/filter/constant_filter.hpp"
#include "duckdb/planner/filter/optional_filter.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if !defined(_WIN32)
#include <dlfcn.h>
#endif


namespace duckdb {
namespace tenzza {

using namespace ops_detail;

namespace {

struct IntIntervalBound {
    bool all_null;
    bool has_minmax;
    int64_t lo;
    int64_t hi;

    IntIntervalBound() : all_null(false), has_minmax(false), lo(0LL), hi(0LL) {}
};

bool TryGetExactIntTypeRangeI64(const LogicalType &t, int64_t &lo_out, int64_t &hi_out) {
    switch (t.id()) {
    case LogicalTypeId::TINYINT:
        lo_out = static_cast<int64_t>(std::numeric_limits<int8_t>::min());
        hi_out = static_cast<int64_t>(std::numeric_limits<int8_t>::max());
        return true;
    case LogicalTypeId::SMALLINT:
        lo_out = static_cast<int64_t>(std::numeric_limits<int16_t>::min());
        hi_out = static_cast<int64_t>(std::numeric_limits<int16_t>::max());
        return true;
    case LogicalTypeId::INTEGER:
        lo_out = static_cast<int64_t>(std::numeric_limits<int32_t>::min());
        hi_out = static_cast<int64_t>(std::numeric_limits<int32_t>::max());
        return true;
    case LogicalTypeId::BIGINT:
        lo_out = std::numeric_limits<int64_t>::min();
        hi_out = std::numeric_limits<int64_t>::max();
        return true;
    case LogicalTypeId::UTINYINT:
        lo_out = 0LL;
        hi_out = static_cast<int64_t>(std::numeric_limits<uint8_t>::max());
        return true;
    case LogicalTypeId::USMALLINT:
        lo_out = 0LL;
        hi_out = static_cast<int64_t>(std::numeric_limits<uint16_t>::max());
        return true;
    case LogicalTypeId::UINTEGER:
        lo_out = 0LL;
        hi_out = static_cast<int64_t>(std::numeric_limits<uint32_t>::max());
        return true;
    default:
        return false;
    }
}

bool TryExtractValueAsExactI64(const Value &val, int64_t &out) {
    if (val.IsNull()) {
        return false;
    }
    switch (val.type().id()) {
    case LogicalTypeId::TINYINT:
        out = static_cast<int64_t>(TinyIntValue::Get(val));
        return true;
    case LogicalTypeId::SMALLINT:
        out = static_cast<int64_t>(SmallIntValue::Get(val));
        return true;
    case LogicalTypeId::INTEGER:
        out = static_cast<int64_t>(IntegerValue::Get(val));
        return true;
    case LogicalTypeId::BIGINT:
        out = BigIntValue::Get(val);
        return true;
    case LogicalTypeId::UTINYINT:
        out = static_cast<int64_t>(UTinyIntValue::Get(val));
        return true;
    case LogicalTypeId::USMALLINT:
        out = static_cast<int64_t>(USmallIntValue::Get(val));
        return true;
    case LogicalTypeId::UINTEGER:
        out = static_cast<int64_t>(UIntegerValue::Get(val));
        return true;
    default:
        return false;
    }
}

bool TryCheckedAddI64(int64_t a, int64_t b, int64_t &out) {
    if ((b > 0LL && a > std::numeric_limits<int64_t>::max() - b) ||
        (b < 0LL && a < std::numeric_limits<int64_t>::min() - b)) {
        return false;
    }
    out = a + b;
    return true;
}

bool TryCheckedSubI64(int64_t a, int64_t b, int64_t &out) {
    if ((b < 0LL && a > std::numeric_limits<int64_t>::max() + b) ||
        (b > 0LL && a < std::numeric_limits<int64_t>::min() + b)) {
        return false;
    }
    out = a - b;
    return true;
}

bool TryCheckedMulI64(int64_t a, int64_t b, int64_t &out) {
    hugeint_t prod;
    if (!Hugeint::TryMultiply(hugeint_t(a), hugeint_t(b), prod)) {
        return false;
    }
    return Hugeint::TryCast<int64_t>(prod, out);
}

bool IsValidFdBaseType(const LogicalType &t) {
    switch (t.id()) {
    case LogicalTypeId::BOOLEAN:
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::HUGEINT:
    case LogicalTypeId::UTINYINT:
    case LogicalTypeId::USMALLINT:
    case LogicalTypeId::UINTEGER:
    case LogicalTypeId::UBIGINT:
    case LogicalTypeId::DATE:
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_TZ:
    case LogicalTypeId::DECIMAL:
        return true;
    case LogicalTypeId::VARCHAR: {
        std::string found_coll;
        return !HasNonBinaryVarcharCollationInType(t, found_coll);
    }
    default:
        // Exclude FLOAT/DOUBLE (where -0.0 and +0.0 group together yet can diverge under f(x)).
        return false;
    }
}

bool IsLosslessWideningOrSafeCast(const LogicalType &src, const LogicalType &dst) {
    if (src == dst || dst.id() == LogicalTypeId::VARCHAR) {
        return true;
    }
    if (src.id() == LogicalTypeId::DATE && dst.id() == LogicalTypeId::TIMESTAMP) {
        return true;
    }
    if (src.id() == LogicalTypeId::TIMESTAMP && dst.id() == LogicalTypeId::DATE) {
        return true;
    }
    if (src.id() == LogicalTypeId::FLOAT && dst.id() == LogicalTypeId::DOUBLE) {
        return true;
    }
    switch (src.id()) {
    case LogicalTypeId::TINYINT:
        return dst.id() == LogicalTypeId::SMALLINT || dst.id() == LogicalTypeId::INTEGER ||
               dst.id() == LogicalTypeId::BIGINT || dst.id() == LogicalTypeId::HUGEINT ||
               dst.id() == LogicalTypeId::FLOAT || dst.id() == LogicalTypeId::DOUBLE;
    case LogicalTypeId::SMALLINT:
        return dst.id() == LogicalTypeId::INTEGER || dst.id() == LogicalTypeId::BIGINT ||
               dst.id() == LogicalTypeId::HUGEINT || dst.id() == LogicalTypeId::FLOAT ||
               dst.id() == LogicalTypeId::DOUBLE;
    case LogicalTypeId::INTEGER:
        return dst.id() == LogicalTypeId::BIGINT || dst.id() == LogicalTypeId::HUGEINT ||
               dst.id() == LogicalTypeId::FLOAT || dst.id() == LogicalTypeId::DOUBLE;
    case LogicalTypeId::BIGINT:
        return dst.id() == LogicalTypeId::HUGEINT || dst.id() == LogicalTypeId::FLOAT ||
               dst.id() == LogicalTypeId::DOUBLE;
    case LogicalTypeId::UTINYINT:
        return dst.id() == LogicalTypeId::USMALLINT || dst.id() == LogicalTypeId::UINTEGER ||
               dst.id() == LogicalTypeId::UBIGINT || dst.id() == LogicalTypeId::SMALLINT ||
               dst.id() == LogicalTypeId::INTEGER || dst.id() == LogicalTypeId::BIGINT ||
               dst.id() == LogicalTypeId::HUGEINT || dst.id() == LogicalTypeId::FLOAT ||
               dst.id() == LogicalTypeId::DOUBLE;
    case LogicalTypeId::USMALLINT:
        return dst.id() == LogicalTypeId::UINTEGER || dst.id() == LogicalTypeId::UBIGINT ||
               dst.id() == LogicalTypeId::INTEGER || dst.id() == LogicalTypeId::BIGINT ||
               dst.id() == LogicalTypeId::HUGEINT || dst.id() == LogicalTypeId::FLOAT ||
               dst.id() == LogicalTypeId::DOUBLE;
    case LogicalTypeId::UINTEGER:
        return dst.id() == LogicalTypeId::UBIGINT || dst.id() == LogicalTypeId::BIGINT ||
               dst.id() == LogicalTypeId::HUGEINT || dst.id() == LogicalTypeId::FLOAT ||
               dst.id() == LogicalTypeId::DOUBLE;
    case LogicalTypeId::UBIGINT:
        return dst.id() == LogicalTypeId::HUGEINT || dst.id() == LogicalTypeId::FLOAT ||
               dst.id() == LogicalTypeId::DOUBLE;
    default:
        return false;
    }
}

void CollectBaseIntBoundsFromScanTree(
    ExecRuntimeState &state, const ExecNode &base_node,
    std::unordered_map<uint64_t, IntIntervalBound> &bounds_by_bind,
    std::unordered_map<idx_t, IntIntervalBound> &bounds_by_ref) {
    bounds_by_bind.clear();
    bounds_by_ref.clear();
#ifdef TENZZA_PACKED_VARCHAR_130
    // Walk down 0..N FILTER nodes (which only narrow rows, preserving global ZoneMap bounds)
    // until reaching a SEQ_SCAN backed by `.tzdb` or a read-only checkpointed DuckDB table.
    const ExecNode *cur = &base_node;
    std::vector<const ExecNode *> filter_chain;
    while (cur != nullptr && cur->kind == ExecNodeKind::FILTER) {
        if (cur->children.size() != 1u || !cur->children[0]) {
            return;
        }
        filter_chain.push_back(cur);
        cur = cur->children[0].get();
    }
    if (!cur || cur->kind != ExecNodeKind::SEQ_SCAN) {
        return;
    }
    StoreScanSource src;
    if (!TryResolveStoreScanSource(state, *cur, src)) {
        return;
    }
    std::vector<StoreColSpec> scan_specs;
    if (!ResolveScanOutputSpecs(src, *cur, scan_specs) ||
        scan_specs.size() != cur->output_bindings.size()) {
        return;
    }

    std::vector<StoreColSpec> cur_specs = scan_specs;
    for (size_t f = filter_chain.size(); f > 0u; --f) {
        const ExecNode *fn = filter_chain[f - 1u];
        if (!fn->projection_map.empty()) {
            std::vector<StoreColSpec> next_specs;
            next_specs.reserve(fn->projection_map.size());
            for (size_t i = 0u; i < fn->projection_map.size(); ++i) {
                if (fn->projection_map[i] >= cur_specs.size()) {
                    return;
                }
                next_specs.push_back(cur_specs[fn->projection_map[i]]);
            }
            cur_specs = std::move(next_specs);
        }
    }
    if (cur_specs.size() != base_node.output_bindings.size()) {
        return;
    }

    for (size_t i = 0u; i < cur_specs.size(); ++i) {
        const StoreColSpec &sp = cur_specs[i];
        int64_t tlo = 0LL, thi = 0LL;
        if (sp.is_row_id || !TryGetExactIntTypeRangeI64(sp.logical_type, tlo, thi)) {
            continue;
        }
        IntIntervalBound bnd;
        if (src.tz) {
            TableZoneMapSummary summary;
            if (RowGroupPruner::ComputeTableZoneMapSummaryTzdb(*src.tz, sp.cidx, sp.logical_type,
                                                               summary) &&
                summary.valid) {
                if (!summary.can_have_no_null) {
                    bnd.all_null = true;
                } else if (summary.has_minmax && summary.min_val <= summary.max_val &&
                           summary.min_val >= tlo && summary.max_val <= thi) {
                    bnd.has_minmax = true;
                    bnd.lo = summary.min_val;
                    bnd.hi = summary.max_val;
                }
            }
        } else if (src.dt) {
            auto stats = src.dt->GetStatistics(state.exec_ctx.client,
                                               NumericCast<column_t>(sp.cidx));
            if (stats) {
                if (!stats->CanHaveNoNull()) {
                    bnd.all_null = true;
                } else if (NumericStats::HasMinMax(*stats)) {
                    int64_t mn = 0LL, mx = 0LL;
                    if (TryExtractValueAsExactI64(NumericStats::Min(*stats), mn) &&
                        TryExtractValueAsExactI64(NumericStats::Max(*stats), mx) && mn <= mx &&
                        mn >= tlo && mx <= thi) {
                        bnd.has_minmax = true;
                        bnd.lo = mn;
                        bnd.hi = mx;
                    }
                }
            }
        }
        if (bnd.all_null || bnd.has_minmax) {
            bounds_by_bind[PackBindingKey(base_node.output_bindings[i])] = bnd;
            bounds_by_ref[static_cast<idx_t>(i)] = bnd;
        }
    }
#else
    (void)state;
    (void)base_node;
#endif
}

bool TryProveExprIntInterval(
    const Expression &expr,
    const std::unordered_map<uint64_t, IntIntervalBound> &bounds_by_bind,
    const std::unordered_map<idx_t, IntIntervalBound> &bounds_by_ref,
    IntIntervalBound &out_bnd, int depth = 0) {
    out_bnd = IntIntervalBound();
    if (depth > 16) {
        return false;
    }
    int64_t tlo = 0LL, thi = 0LL;
    if (!TryGetExactIntTypeRangeI64(expr.return_type, tlo, thi)) {
        return false;
    }
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_CONSTANT) {
        const BoundConstantExpression &c = expr.Cast<BoundConstantExpression>();
        if (c.value.IsNull()) {
            out_bnd.all_null = true;
            return true;
        }
        int64_t cv = 0LL;
        if (!TryExtractValueAsExactI64(c.value, cv) || cv < tlo || cv > thi) {
            return false;
        }
        out_bnd.has_minmax = true;
        out_bnd.lo = cv;
        out_bnd.hi = cv;
        return true;
    }
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr.Cast<BoundColumnRefExpression>();
        if (cr.depth != 0) {
            return false;
        }
        std::unordered_map<uint64_t, IntIntervalBound>::const_iterator it =
            bounds_by_bind.find(PackBindingKey(cr.binding));
        if (it == bounds_by_bind.end()) {
            return false;
        }
        out_bnd = it->second;
        return out_bnd.all_null || out_bnd.has_minmax;
    }
    if (cls == ExpressionClass::BOUND_REF) {
        const BoundReferenceExpression &br = expr.Cast<BoundReferenceExpression>();
        std::unordered_map<idx_t, IntIntervalBound>::const_iterator it =
            bounds_by_ref.find(br.index);
        if (it == bounds_by_ref.end()) {
            return false;
        }
        out_bnd = it->second;
        return out_bnd.all_null || out_bnd.has_minmax;
    }
    if (cls == ExpressionClass::BOUND_CAST) {
        const BoundCastExpression &ce = expr.Cast<BoundCastExpression>();
        if (!ce.child || ce.try_cast ||
            !IsLosslessWideningOrSafeCast(ce.child->return_type, ce.return_type)) {
            return false;
        }
        return TryProveExprIntInterval(*ce.child, bounds_by_bind, bounds_by_ref, out_bnd,
                                       depth + 1);
    }
    if (cls == ExpressionClass::BOUND_FUNCTION) {
        const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
        const std::string lname = StringUtil::Lower(fn.function.name);
        if (fn.children.size() == 1u && fn.children[0] && (lname == "-" || lname == "abs")) {
            IntIntervalBound cb;
            if (!TryProveExprIntInterval(*fn.children[0], bounds_by_bind, bounds_by_ref, cb,
                                         depth + 1)) {
                return false;
            }
            if (cb.all_null) {
                out_bnd.all_null = true;
                return true;
            }
            if (cb.lo == std::numeric_limits<int64_t>::min()) {
                return false;
            }
            int64_t rlo = 0LL, rhi = 0LL;
            if (lname == "-") {
                rlo = -cb.hi;
                rhi = -cb.lo;
            } else {
                const int64_t a0 = (cb.lo < 0LL) ? -cb.lo : cb.lo;
                const int64_t a1 = (cb.hi < 0LL) ? -cb.hi : cb.hi;
                rhi = std::max(a0, a1);
                rlo = (cb.lo <= 0LL && cb.hi >= 0LL) ? 0LL : std::min(a0, a1);
            }
            if (rlo < tlo || rhi > thi) {
                return false;
            }
            out_bnd.has_minmax = true;
            out_bnd.lo = rlo;
            out_bnd.hi = rhi;
            return true;
        }
        if (fn.children.size() == 2u && fn.children[0] && fn.children[1] &&
            (lname == "+" || lname == "-" || lname == "*")) {
            IntIntervalBound lb, rb;
            if (!TryProveExprIntInterval(*fn.children[0], bounds_by_bind, bounds_by_ref, lb,
                                         depth + 1) ||
                !TryProveExprIntInterval(*fn.children[1], bounds_by_bind, bounds_by_ref, rb,
                                         depth + 1)) {
                return false;
            }
            if (lb.all_null || rb.all_null) {
                out_bnd.all_null = true;
                return true;
            }
            int64_t rlo = 0LL, rhi = 0LL;
            if (lname == "+") {
                if (!TryCheckedAddI64(lb.lo, rb.lo, rlo) ||
                    !TryCheckedAddI64(lb.hi, rb.hi, rhi)) {
                    return false;
                }
            } else if (lname == "-") {
                if (!TryCheckedSubI64(lb.lo, rb.hi, rlo) ||
                    !TryCheckedSubI64(lb.hi, rb.lo, rhi)) {
                    return false;
                }
            } else {
                int64_t p0 = 0LL, p1 = 0LL, p2 = 0LL, p3 = 0LL;
                if (!TryCheckedMulI64(lb.lo, rb.lo, p0) || !TryCheckedMulI64(lb.lo, rb.hi, p1) ||
                    !TryCheckedMulI64(lb.hi, rb.lo, p2) || !TryCheckedMulI64(lb.hi, rb.hi, p3)) {
                    return false;
                }
                rlo = std::min(std::min(p0, p1), std::min(p2, p3));
                rhi = std::max(std::max(p0, p1), std::max(p2, p3));
            }
            if (rlo < tlo || rhi > thi) {
                return false;
            }
            out_bnd.has_minmax = true;
            out_bnd.lo = rlo;
            out_bnd.hi = rhi;
            return true;
        }
    }
    return false;
}

bool IsExprGuaranteedNonThrowing(
    const Expression &expr,
    const std::unordered_map<uint64_t, IntIntervalBound> &bounds_by_bind,
    const std::unordered_map<idx_t, IntIntervalBound> &bounds_by_ref, int depth = 0) {
    if (depth > 24 || expr.IsVolatile() || expr.HasSubquery() ||
        ExprContainsErrorFunction(expr)) {
        return false;
    }
    switch (expr.GetExpressionClass()) {
    case ExpressionClass::BOUND_CONSTANT:
    case ExpressionClass::BOUND_COLUMN_REF:
    case ExpressionClass::BOUND_REF:
        return true;
    case ExpressionClass::BOUND_COMPARISON:
    case ExpressionClass::BOUND_CONJUNCTION:
    case ExpressionClass::BOUND_BETWEEN:
    case ExpressionClass::BOUND_CASE: {
        bool ok = true;
        ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
            if (ok && !IsExprGuaranteedNonThrowing(child, bounds_by_bind, bounds_by_ref,
                                                   depth + 1)) {
                ok = false;
            }
        });
        return ok;
    }
    case ExpressionClass::BOUND_OPERATOR: {
        const BoundOperatorExpression &op = expr.Cast<BoundOperatorExpression>();
        const ExpressionType et = op.GetExpressionType();
        if (et != ExpressionType::OPERATOR_IS_NULL &&
            et != ExpressionType::OPERATOR_IS_NOT_NULL && et != ExpressionType::OPERATOR_NOT &&
            et != ExpressionType::OPERATOR_COALESCE && et != ExpressionType::COMPARE_IN &&
            et != ExpressionType::COMPARE_NOT_IN) {
            return false;
        }
        for (size_t i = 0u; i < op.children.size(); ++i) {
            if (!op.children[i] || !IsExprGuaranteedNonThrowing(*op.children[i], bounds_by_bind,
                                                                bounds_by_ref, depth + 1)) {
                return false;
            }
        }
        return true;
    }
    case ExpressionClass::BOUND_CAST: {
        const BoundCastExpression &ce = expr.Cast<BoundCastExpression>();
        if (!ce.child) {
            return false;
        }
        if (!ce.try_cast &&
            !IsLosslessWideningOrSafeCast(ce.child->return_type, ce.return_type)) {
            return false;
        }
        return IsExprGuaranteedNonThrowing(*ce.child, bounds_by_bind, bounds_by_ref, depth + 1);
    }
    case ExpressionClass::BOUND_FUNCTION: {
        const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
        const std::string lname = StringUtil::Lower(fn.function.name);

        // DuckDB's CompressedMaterialization wraps constants in __internal_compress_* helpers.
        if (lname.rfind("__internal_compress_", 0u) == 0u ||
            lname.rfind("__internal_decompress_", 0u) == 0u) {
            for (size_t i = 0u; i < fn.children.size(); ++i) {
                if (!fn.children[i] ||
                    !IsExprGuaranteedNonThrowing(*fn.children[i], bounds_by_bind, bounds_by_ref,
                                                 depth + 1)) {
                    return false;
                }
            }
            return true;
        }

        // Pure non-throwing temporal & string scalar functions.
        const bool is_safe_fn =
            (lname == "date_trunc" || lname == "datetrunc" || lname == "date_part" ||
             lname == "extract" || lname == "year" || lname == "quarter" || lname == "month" ||
             lname == "day" || lname == "dayofmonth" || lname == "hour" || lname == "minute" ||
             lname == "second" || lname == "dow" || lname == "dayofweek" || lname == "doy" ||
             lname == "dayofyear" || lname == "week" || lname == "epoch" || lname == "length" ||
             lname == "strlen" || lname == "octet_length" || lname == "char_length" ||
             lname == "character_length" || lname == "substring" || lname == "substr" ||
             lname == "left" || lname == "right" || lname == "lower" || lname == "lcase" ||
             lname == "upper" || lname == "ucase" || lname == "trim" || lname == "ltrim" ||
             lname == "rtrim" || lname == "strpos" || lname == "instr" || lname == "position" ||
             lname == "prefix" || lname == "suffix" || lname == "contains" || lname == "~~" ||
             lname == "!~~" || lname == "~~*" || lname == "!~~*" || lname == "like_escape" ||
             lname == "not_like_escape" || lname == "ilike_escape" ||
             lname == "not_ilike_escape");
        if (is_safe_fn) {
            for (size_t i = 0u; i < fn.children.size(); ++i) {
                if (!fn.children[i] ||
                    !IsExprGuaranteedNonThrowing(*fn.children[i], bounds_by_bind, bounds_by_ref,
                                                 depth + 1)) {
                    return false;
                }
            }
            return true;
        }

        // IEEE 754 floating-point arithmetic never throws on finite/Inf/NaN operands in DuckDB.
        const bool is_float_ret = (fn.return_type.id() == LogicalTypeId::FLOAT ||
                                   fn.return_type.id() == LogicalTypeId::DOUBLE);
        if (is_float_ret && (lname == "+" || lname == "-" || lname == "*" || lname == "/" ||
                             lname == "abs")) {
            for (size_t i = 0u; i < fn.children.size(); ++i) {
                if (!fn.children[i] ||
                    !IsExprGuaranteedNonThrowing(*fn.children[i], bounds_by_bind, bounds_by_ref,
                                                 depth + 1)) {
                    return false;
                }
            }
            return true;
        }

        // Checked integer arithmetic: proven overflow-free via store ZoneMap interval bounds.
        if (lname == "+" || lname == "-" || lname == "*" || lname == "abs") {
            IntIntervalBound proved;
            return TryProveExprIntInterval(expr, bounds_by_bind, bounds_by_ref, proved, 0);
        }
        return false;
    }
    default:
        return false;
    }
}

bool RemapBoundRefsAllowColRefInPlace(Expression &expr,
                                      const std::unordered_map<idx_t, idx_t> &ref_remap) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_REF) {
        BoundReferenceExpression &br = expr.Cast<BoundReferenceExpression>();
        std::unordered_map<idx_t, idx_t>::const_iterator it = ref_remap.find(br.index);
        if (it == ref_remap.end()) {
            return false;
        }
        br.index = it->second;
        return true;
    }
    bool ok = true;
    ExpressionIterator::EnumerateChildren(expr, [&](unique_ptr<Expression> &child) {
        if (ok && child && !RemapBoundRefsAllowColRefInPlace(*child, ref_remap)) {
            ok = false;
        }
    });
    return ok;
}

size_t CountExprAstNodes(const Expression &expr, size_t limit) {
    size_t count = 1u;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (count <= limit) {
            count += CountExprAstNodes(child, limit - count);
        }
    });
    return count;
}

bool InlineProjectionRefsInExpr(
    unique_ptr<Expression> &expr, const ExecNode &proj,
    const std::unordered_map<uint64_t, size_t> &proj_bind_to_slot,
    std::unordered_set<size_t> &touched_proj_slots, size_t &node_budget) {
    if (!expr || node_budget == 0u) {
        return false;
    }
    const ExpressionClass cls = expr->GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr->Cast<BoundColumnRefExpression>();
        if (cr.depth != 0) {
            return false;
        }
        std::unordered_map<uint64_t, size_t>::const_iterator it =
            proj_bind_to_slot.find(PackBindingKey(cr.binding));
        if (it == proj_bind_to_slot.end() || it->second >= proj.expressions.size() ||
            !proj.expressions[it->second]) {
            return false;
        }
        const size_t sub_nodes = CountExprAstNodes(*proj.expressions[it->second], node_budget);
        if (sub_nodes > node_budget) {
            return false;
        }
        node_budget -= sub_nodes;
        touched_proj_slots.insert(it->second);
        expr = proj.expressions[it->second]->Copy();
        return true;
    }
    if (cls == ExpressionClass::BOUND_REF) {
        const BoundReferenceExpression &br = expr->Cast<BoundReferenceExpression>();
        if (br.index >= proj.expressions.size() || !proj.expressions[br.index]) {
            return false;
        }
        const size_t sub_nodes = CountExprAstNodes(*proj.expressions[br.index], node_budget);
        if (sub_nodes > node_budget) {
            return false;
        }
        node_budget -= sub_nodes;
        touched_proj_slots.insert(static_cast<size_t>(br.index));
        expr = proj.expressions[br.index]->Copy();
        return true;
    }
    if (cls == ExpressionClass::BOUND_SUBQUERY || cls == ExpressionClass::BOUND_LAMBDA ||
        cls == ExpressionClass::BOUND_LAMBDA_REF || cls == ExpressionClass::BOUND_PARAMETER) {
        return false;
    }
    bool ok = true;
    ExpressionIterator::EnumerateChildren(*expr, [&](unique_ptr<Expression> &child) {
        if (ok && child &&
            !InlineProjectionRefsInExpr(child, proj, proj_bind_to_slot, touched_proj_slots,
                                        node_budget)) {
            ok = false;
        }
    });
    return ok;
}

} // namespace

namespace ops_detail {

// General textbook SQL Functional-Dependency & Constant Group-Key Stripping:
//   - Case A (Constant key): `deps(ki)` is empty (e.g., `GROUP BY 1, col` or `GROUP BY 'c', col`).
//   - Case B (Functionally dependent key): every base column in `deps(ki)` is already an
//     independent bare discrete-type group key `k_base` in the GROUP BY list (e.g.,
//     `GROUP BY x, x - 1, x - 2, x - 3`, `GROUP BY ts, DATE_TRUNC('day', ts)`, `GROUP BY s, LENGTH(s)`).
// Strips redundant keys before hashing (and skips materializing their columns in an optional
// direct PROJECTION child on 100M rows!), then re-evaluates them ONLY on the `G` output groups.
bool TryExecuteAggregateWithStrippedGroupKeys(ExecRuntimeState &state, const ExecNode &node,
                                              const GroupedAggExecOptions *override_opts,
                                              CapturedAggWorkTable *captured_work_out,
                                              DeviceTable &out_table) {
    const size_t num_keys = node.groups.size();
    const size_t num_aggs = node.expressions.size();
    if (num_keys < 2u || num_keys > TENZZA_AGG_MAX_KEYS || node.children.size() != 1u ||
        !node.children[0]) {
        return false;
    }
    if (node.output_bindings.size() != num_keys + num_aggs ||
        node.output_types.size() != num_keys + num_aggs) {
        return false;
    }

    // Fail-closed collation checks up front so even 0-row outputs never skip collation validation.
    for (size_t k = 0u; k < num_keys; ++k) {
        if (!node.groups[k]) {
            return false;
        }
        CheckNonBinaryCollationOrThrow(*node.groups[k]);
    }

    const ExecNode *child_proj = nullptr;
    if (node.children[0]->kind == ExecNodeKind::PROJECTION &&
        node.children[0]->children.size() == 1u && node.children[0]->children[0] &&
        node.children[0]->expressions.size() == node.children[0]->output_bindings.size()) {
        child_proj = node.children[0].get();
    }

    // Attempt to resolve all group key expressions through an optional single PROJECTION layer;
    // if inlining exceeds budget or encounters unresolvable refs, analyze directly over child[0].
    bool peeled_proj = false;
    std::vector<unique_ptr<Expression>> resolved_keys(num_keys);
    std::vector<std::unordered_set<size_t>> key_proj_slots(num_keys);
    std::unordered_map<uint64_t, size_t> proj_bind_to_slot;
    if (child_proj != nullptr) {
        proj_bind_to_slot.reserve(child_proj->output_bindings.size());
        for (size_t pi = 0u; pi < child_proj->output_bindings.size(); ++pi) {
            proj_bind_to_slot[PackBindingKey(child_proj->output_bindings[pi])] = pi;
        }
        peeled_proj = true;
        for (size_t k = 0u; k < num_keys; ++k) {
            unique_ptr<Expression> cp = node.groups[k]->Copy();
            size_t budget = 64u;
            if (!InlineProjectionRefsInExpr(cp, *child_proj, proj_bind_to_slot, key_proj_slots[k],
                                            budget)) {
                peeled_proj = false;
                break;
            }
            resolved_keys[k] = std::move(cp);
        }
    }
    if (!peeled_proj) {
        for (size_t k = 0u; k < num_keys; ++k) {
            resolved_keys[k] = node.groups[k]->Copy();
            key_proj_slots[k].clear();
        }
    }
    const ExecNode &base_node =
        peeled_proj ? *child_proj->children[0] : *node.children[0];

    // Collect dependency sets and identify canonical bare discrete-type group keys (Pass 1).
    std::vector<std::unordered_set<uint64_t>> key_binds(num_keys);
    std::vector<std::unordered_set<idx_t>> key_refs(num_keys);
    std::vector<uint8_t> key_analyzable(num_keys, 0u);
    std::unordered_map<uint64_t, size_t> canonical_bare_bind_to_orig_k;
    std::unordered_map<idx_t, size_t> canonical_bare_ref_to_orig_k;
    std::vector<uint8_t> is_canonical_bare(num_keys, 0u);

    for (size_t k = 0u; k < num_keys; ++k) {
        const Expression &ek = *resolved_keys[k];
        CheckNonBinaryCollationOrThrow(ek);
        bool bad = false;
        if (!ek.IsVolatile() && !ek.HasSubquery() && !ExprContainsErrorFunction(ek) &&
            CollectExprRefsRecursive(ek, key_binds[k], key_refs[k], bad) && !bad) {
            key_analyzable[k] = 1u;
            const ExpressionClass cls = ek.GetExpressionClass();
            if (cls == ExpressionClass::BOUND_COLUMN_REF && IsValidFdBaseType(ek.return_type)) {
                const BoundColumnRefExpression &cr = ek.Cast<BoundColumnRefExpression>();
                if (cr.depth == 0) {
                    const uint64_t bkey = PackBindingKey(cr.binding);
                    if (canonical_bare_bind_to_orig_k.find(bkey) ==
                        canonical_bare_bind_to_orig_k.end()) {
                        canonical_bare_bind_to_orig_k[bkey] = k;
                        is_canonical_bare[k] = 1u;
                    }
                }
            } else if (cls == ExpressionClass::BOUND_REF && IsValidFdBaseType(ek.return_type)) {
                const BoundReferenceExpression &br = ek.Cast<BoundReferenceExpression>();
                if (canonical_bare_ref_to_orig_k.find(br.index) ==
                    canonical_bare_ref_to_orig_k.end()) {
                    canonical_bare_ref_to_orig_k[br.index] = k;
                    is_canonical_bare[k] = 1u;
                }
            }
        }
    }

    // When groups may be pruned before output (LIMIT / TOP_N / HAVING pushdown), stripped keys
    // must be proven non-throwing (pure non-throwing functions or ZoneMap-bounded arithmetic).
    const bool groups_can_be_pruned =
        (override_opts != nullptr &&
         (override_opts->has_limit || override_opts->min_group_count > 1ULL));
    std::unordered_map<uint64_t, IntIntervalBound> base_bounds_by_bind;
    std::unordered_map<idx_t, IntIntervalBound> base_bounds_by_ref;
    bool loaded_base_bounds = false;
    auto ensure_base_bounds = [&]() {
        if (!loaded_base_bounds) {
            CollectBaseIntBoundsFromScanTree(state, base_node, base_bounds_by_bind,
                                             base_bounds_by_ref);
            loaded_base_bounds = true;
        }
    };

    // Pass 2: Classify every non-canonical key as Case A (Constant), Case B (FD), or Kept.
    enum StripKind : uint8_t { KEEP_KEY = 0u, STRIP_CONST = 1u, STRIP_FD = 2u };
    std::vector<StripKind> strip_kinds(num_keys, KEEP_KEY);
    size_t kept_count = 0u;

    for (size_t k = 0u; k < num_keys; ++k) {
        if (is_canonical_bare[k] != 0u || key_analyzable[k] == 0u) {
            strip_kinds[k] = KEEP_KEY;
            ++kept_count;
            continue;
        }
        const bool is_const_key = key_binds[k].empty() && key_refs[k].empty();
        if (is_const_key) {
            bool safe_const = true;
            if (groups_can_be_pruned) {
                ensure_base_bounds();
                safe_const = IsExprGuaranteedNonThrowing(*resolved_keys[k], base_bounds_by_bind,
                                                         base_bounds_by_ref);
            }
            if (safe_const) {
                strip_kinds[k] = STRIP_CONST;
                continue;
            }
        } else {
            bool all_deps_covered = true;
            for (std::unordered_set<uint64_t>::const_iterator it = key_binds[k].begin();
                 it != key_binds[k].end(); ++it) {
                if (canonical_bare_bind_to_orig_k.find(*it) ==
                    canonical_bare_bind_to_orig_k.end()) {
                    all_deps_covered = false;
                    break;
                }
            }
            for (std::unordered_set<idx_t>::const_iterator it = key_refs[k].begin();
                 all_deps_covered && it != key_refs[k].end(); ++it) {
                if (canonical_bare_ref_to_orig_k.find(*it) ==
                    canonical_bare_ref_to_orig_k.end()) {
                    all_deps_covered = false;
                    break;
                }
            }
            if (all_deps_covered) {
                bool safe_fd = true;
                if (groups_can_be_pruned) {
                    ensure_base_bounds();
                    safe_fd = IsExprGuaranteedNonThrowing(*resolved_keys[k], base_bounds_by_bind,
                                                          base_bounds_by_ref);
                }
                if (safe_fd) {
                    strip_kinds[k] = STRIP_FD;
                    continue;
                }
            }
        }
        strip_kinds[k] = KEEP_KEY;
        ++kept_count;
    }

    // Never strip ALL keys (grouped agg over empty filtered input must return 0 rows, not 1 row).
    if (kept_count == 0u) {
        strip_kinds[0] = KEEP_KEY;
        kept_count = 1u;
    }
    if (kept_count == num_keys) {
        return false;
    }

    std::vector<size_t> kept_orig_indices;
    kept_orig_indices.reserve(kept_count);
    std::vector<size_t> orig_k_to_kept_pos(num_keys, static_cast<size_t>(-1));
    for (size_t k = 0u; k < num_keys; ++k) {
        if (strip_kinds[k] == KEEP_KEY) {
            orig_k_to_kept_pos[k] = kept_orig_indices.size();
            kept_orig_indices.push_back(k);
        }
    }

    // If a direct PROJECTION child was peeled, drop any projection slots used ONLY by stripped
    // group keys so redundant expressions are never materialized on full input tables.
    shared_ptr<ExecNode> reduced_child = node.children[0];
    std::unordered_map<idx_t, idx_t> proj_ref_remap;
    bool need_proj_ref_remap = false;
    if (peeled_proj && child_proj != nullptr) {
        std::vector<uint8_t> slot_referenced_by_stripped(child_proj->expressions.size(), 0u);
        std::vector<uint8_t> slot_needed(child_proj->expressions.size(), 0u);
        for (size_t k = 0u; k < num_keys; ++k) {
            for (std::unordered_set<size_t>::const_iterator it = key_proj_slots[k].begin();
                 it != key_proj_slots[k].end(); ++it) {
                if (*it < child_proj->expressions.size()) {
                    if (strip_kinds[k] == KEEP_KEY) {
                        slot_needed[*it] = 1u;
                    } else {
                        slot_referenced_by_stripped[*it] = 1u;
                    }
                }
            }
        }
        bool agg_refs_ok = true;
        for (size_t a = 0u; a < num_aggs && agg_refs_ok; ++a) {
            if (!node.expressions[a]) {
                continue;
            }
            std::unordered_set<uint64_t> abinds;
            std::unordered_set<idx_t> arefs;
            bool bad = false;
            if (!CollectExprRefsRecursive(*node.expressions[a], abinds, arefs, bad) || bad) {
                agg_refs_ok = false;
                break;
            }
            for (std::unordered_set<uint64_t>::const_iterator it = abinds.begin();
                 it != abinds.end(); ++it) {
                std::unordered_map<uint64_t, size_t>::const_iterator sit =
                    proj_bind_to_slot.find(*it);
                if (sit != proj_bind_to_slot.end()) {
                    slot_needed[sit->second] = 1u;
                }
            }
            for (std::unordered_set<idx_t>::const_iterator it = arefs.begin(); it != arefs.end();
                 ++it) {
                if (*it >= child_proj->expressions.size()) {
                    agg_refs_ok = false;
                    break;
                }
                slot_needed[*it] = 1u;
                need_proj_ref_remap = true;
            }
        }
        for (size_t ki = 0u; ki < kept_orig_indices.size(); ++ki) {
            std::unordered_set<uint64_t> kb;
            std::unordered_set<idx_t> kr;
            bool bad = false;
            if (CollectExprRefsRecursive(*node.groups[kept_orig_indices[ki]], kb, kr, bad) &&
                !kr.empty()) {
                need_proj_ref_remap = true;
            }
        }

        if (agg_refs_ok) {
            std::vector<size_t> kept_proj_slots;
            kept_proj_slots.reserve(child_proj->expressions.size());
            for (size_t pi = 0u; pi < child_proj->expressions.size(); ++pi) {
                // Only drop slots proven to belong exclusively to stripped keys; keep any
                // unrelated slots untouched to preserve side-effect/error semantics.
                if (slot_needed[pi] != 0u || slot_referenced_by_stripped[pi] == 0u) {
                    proj_ref_remap[static_cast<idx_t>(pi)] =
                        static_cast<idx_t>(kept_proj_slots.size());
                    kept_proj_slots.push_back(pi);
                }
            }
            if (!kept_proj_slots.empty() && kept_proj_slots.size() < child_proj->expressions.size()) {
                shared_ptr<ExecNode> pruned_proj = make_shared_ptr<ExecNode>();
                pruned_proj->kind = ExecNodeKind::PROJECTION;
                pruned_proj->original_type = child_proj->original_type;
                pruned_proj->table_index = child_proj->table_index;
                pruned_proj->children = child_proj->children;
                pruned_proj->expressions.reserve(kept_proj_slots.size());
                pruned_proj->output_bindings.reserve(kept_proj_slots.size());
                pruned_proj->output_types.reserve(kept_proj_slots.size());
                for (size_t j = 0u; j < kept_proj_slots.size(); ++j) {
                    const size_t pi = kept_proj_slots[j];
                    pruned_proj->expressions.push_back(child_proj->expressions[pi]->Copy());
                    pruned_proj->output_bindings.push_back(child_proj->output_bindings[pi]);
                    if (pi < child_proj->output_types.size()) {
                        pruned_proj->output_types.push_back(child_proj->output_types[pi]);
                    }
                }
                reduced_child = std::move(pruned_proj);
            } else {
                need_proj_ref_remap = false;
            }
        } else {
            need_proj_ref_remap = false;
        }
    }

    // Build reduced AGGREGATE node carrying ONLY the minimal independent key set.
    ExecNode reduced_agg;
    reduced_agg.kind = node.kind;
    reduced_agg.original_type = node.original_type;
    reduced_agg.table_index = node.table_index;
    reduced_agg.group_index = node.group_index;
    reduced_agg.aggregate_index = node.aggregate_index;
    reduced_agg.groupings_index = node.groupings_index;
    reduced_agg.estimated_cardinality = node.estimated_cardinality;
    reduced_agg.has_estimated_cardinality = node.has_estimated_cardinality;
    reduced_agg.children.push_back(reduced_child);
    reduced_agg.groups.reserve(kept_orig_indices.size());
    reduced_agg.output_bindings.reserve(kept_orig_indices.size() + num_aggs);
    reduced_agg.output_types.reserve(kept_orig_indices.size() + num_aggs);

    for (size_t i = 0u; i < kept_orig_indices.size(); ++i) {
        const size_t orig_k = kept_orig_indices[i];
        unique_ptr<Expression> gcopy = node.groups[orig_k]->Copy();
        if (need_proj_ref_remap && !RemapBoundRefsAllowColRefInPlace(*gcopy, proj_ref_remap)) {
            return false;
        }
        reduced_agg.groups.push_back(std::move(gcopy));
        reduced_agg.output_bindings.push_back(node.output_bindings[orig_k]);
        reduced_agg.output_types.push_back(node.output_types[orig_k]);
    }
    reduced_agg.expressions.reserve(num_aggs);
    for (size_t a = 0u; a < num_aggs; ++a) {
        unique_ptr<Expression> acopy = node.expressions[a]->Copy();
        if (need_proj_ref_remap && !RemapBoundRefsAllowColRefInPlace(*acopy, proj_ref_remap)) {
            return false;
        }
        reduced_agg.expressions.push_back(std::move(acopy));
        reduced_agg.output_bindings.push_back(node.output_bindings[num_keys + a]);
        reduced_agg.output_types.push_back(node.output_types[num_keys + a]);
    }

    DeviceTable reduced_out =
        ExecuteAggregateNodeImpl(state, reduced_agg, override_opts, nullptr);
    if (captured_work_out != nullptr) {
        captured_work_out->valid = false;
    }

    const uint64_t g_rows = reduced_out.row_count;
    if (g_rows == 0ULL) {
        out_table =
            MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id);
        return true;
    }

    // Build tiny `G`-row evaluation table exposing canonical bare group keys under `base_node`'s
    // original bindings so every stripped constant & FD key evaluates on ONLY `G` rows.
    const idx_t kDummyTableIdx = std::numeric_limits<idx_t>::max();
    DeviceTable key_eval_table;
    key_eval_table.row_count = g_rows;
    key_eval_table.device_id = state.device_id;
    std::unordered_map<idx_t, idx_t> base_ref_to_eval_slot;
    for (size_t i = 0u; i < kept_orig_indices.size(); ++i) {
        const size_t orig_k = kept_orig_indices[i];
        if (is_canonical_bare[orig_k] == 0u) {
            continue;
        }
        const Expression &ek = *resolved_keys[orig_k];
        if (ek.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
            key_eval_table.bindings.push_back(ek.Cast<BoundColumnRefExpression>().binding);
            key_eval_table.columns.push_back(ShareColumn(reduced_out.columns[i]));
        } else if (ek.GetExpressionClass() == ExpressionClass::BOUND_REF) {
            const idx_t eval_slot = static_cast<idx_t>(key_eval_table.columns.size());
            base_ref_to_eval_slot[ek.Cast<BoundReferenceExpression>().index] = eval_slot;
            key_eval_table.bindings.push_back(ColumnBinding(kDummyTableIdx, eval_slot));
            key_eval_table.columns.push_back(ShareColumn(reduced_out.columns[i]));
        }
    }
    // Ensure non-empty input columns when evaluating 0-dep constant expressions on `G` rows.
    if (key_eval_table.columns.empty() && !reduced_out.columns.empty()) {
        key_eval_table.bindings.push_back(ColumnBinding(kDummyTableIdx, 0u));
        key_eval_table.columns.push_back(ShareColumn(reduced_out.columns[0]));
    }

    DeviceTable final_out;
    final_out.row_count = g_rows;
    final_out.device_id = state.device_id;
    final_out.bindings = node.output_bindings;
    final_out.columns.reserve(num_keys + num_aggs);

    for (size_t k = 0u; k < num_keys; ++k) {
        if (strip_kinds[k] == KEEP_KEY) {
            final_out.columns.push_back(std::move(reduced_out.columns[orig_k_to_kept_pos[k]]));
            continue;
        }
        const Expression &ek = *resolved_keys[k];
        DeviceColumn scol;
        if (ek.GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
            const BoundConstantExpression &c = ek.Cast<BoundConstantExpression>();
            scol = MakeConstantColumnOnGpu(c.value, node.output_types[k], g_rows, state.device_id);
        } else if (ek.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF &&
                   canonical_bare_bind_to_orig_k.find(
                       PackBindingKey(ek.Cast<BoundColumnRefExpression>().binding)) !=
                       canonical_bare_bind_to_orig_k.end()) {
            const size_t base_orig_k =
                canonical_bare_bind_to_orig_k[PackBindingKey(
                    ek.Cast<BoundColumnRefExpression>().binding)];
            scol = ShareColumn(base_orig_k < final_out.columns.size()
                                      ? final_out.columns[base_orig_k]
                                      : reduced_out.columns[orig_k_to_kept_pos[base_orig_k]]);
        } else {
            unique_ptr<Expression> eval_expr = ek.Copy();
            if (!base_ref_to_eval_slot.empty()) {
                (void)RemapBoundRefsAllowColRefInPlace(*eval_expr, base_ref_to_eval_slot);
            }
            scol = EvaluateExprOnGpu(state, key_eval_table, *eval_expr,
                                     ExprLoweringSite::GROUP_BY_KEY);
        }
        if (scol.logical_type != node.output_types[k]) {
            TenzzaDType dst_dt = scol.dtype;
            TryMapLogicalTypeToBridgeDType(node.output_types[k], dst_dt);
            if (scol.dtype != dst_dt) {
                scol = CastColumnOnGpu(state, scol, node.output_types[k]);
            } else {
                scol.logical_type = node.output_types[k];
            }
        }
        final_out.columns.push_back(std::move(scol));
    }

    const size_t agg_base = kept_orig_indices.size();
    for (size_t a = 0u; a < num_aggs; ++a) {
        final_out.columns.push_back(std::move(reduced_out.columns[agg_base + a]));
    }
    out_table = std::move(final_out);
    return true;
}

} // namespace ops_detail

} // namespace tenzza
} // namespace duckdb
