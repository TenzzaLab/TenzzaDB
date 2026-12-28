// SPDX-License-Identifier: Apache-2.0 AND LicenseRef-MITNAR-1.0
// Dynamic temporal unit changes are licensed under LicenseRef-MITNAR-1.0.
// Temporal cast safety and prebound composite COUNT(DISTINCT) planning: MITNAR-1.0, TenzzaLab 2026.
// Consolidated pure planner AST rewriters and plan-time expression validators:
//   1. Functional-Dependency & Constant Group-Key Stripping (ZoneMap interval proofs)
//   2. Constant-String CASE Enum-Key & Compressed-Materialization CASE Rewriting
//   3. Conditional Zero-Literal VARCHAR CASE & Composite COUNT(DISTINCT) AST Matchers
//   4. Plan-time STRFTIME / REGEXP / REGEXP_REPLACE / SPLIT_PART / INTERVAL Validators
// Strict -std=c++11; SC-12 pure planner/ TU (ZERO executor/ includes);
// ZERO SC-08 raw function.name lowering (CanonicalFuncName everywhere).

#include "planner/fd_strip_and_rewriters.hpp"

#include "plan/func_alias_canonical.hpp"
#include "planner/column_type.hpp"
#include "planner/composite_distinct_plan_helpers.hpp"
#include "planner/expr_cast_policy.hpp"
#include "planner/expr_compiler/condition_policy.hpp"
#include "planner/expr_program_lowerer.hpp"
#include "planner/extended_op_classifiers.hpp"
#include "planner/fragment_tpch_ops.hpp"
#include "planner/regexp_literal.hpp"
#include "storage/row_group_pruner.hpp"
#include "storage/table_cache_invalidation.hpp"
#include "storage/tzdb_cpu_plan.hpp"
#include "storage/tzdb_duck_bridge.hpp"
#include "storage/tzdb_store.hpp"
#include "storage/tzdb_table_function.hpp"
#include "tenzza_agg_api.h"

#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/hugeint.hpp"
#include "duckdb/common/types/interval.hpp"
#include "duckdb/common/types/string_type.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/execution/expression_executor.hpp"
#include "duckdb/function/table/table_scan.hpp"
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
#include "duckdb/storage/statistics/numeric_stats.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace duckdb {
namespace tenzza {

namespace {

inline uint64_t PackBindingKeyLocal(const ColumnBinding &b) {
    return (static_cast<uint64_t>(b.table_index) << 32u) | static_cast<uint64_t>(b.column_index);
}

void ThrowIfNonBinaryCollationInType(const LogicalType &type) {
    std::string coll;
    if (HasNonBinaryVarcharCollationInType(type, coll)) {
        throw NotImplementedException("NON_BINARY_COLLATION: " + coll);
    }
}

void ThrowIfNonBinaryCollation(const Expression &expr) {
    std::string coll;
    if (ExprProgramLowerer::HasNonBinaryVarcharCollation(expr, coll)) {
        throw NotImplementedException("NON_BINARY_COLLATION: " + coll);
    }
}

bool ExprContainsErrorFunctionLocal(const Expression &expr) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_FUNCTION &&
        CanonicalFuncName(expr.Cast<BoundFunctionExpression>()) == "error") return true;
    bool found = false;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (!found && ExprContainsErrorFunctionLocal(child)) found = true;
    });
    return found;
}

bool ExprHasRuntimeRefLocal(const Expression &expr) {
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF || cls == ExpressionClass::BOUND_REF ||
        cls == ExpressionClass::BOUND_PARAMETER || cls == ExpressionClass::BOUND_SUBQUERY ||
        cls == ExpressionClass::BOUND_AGGREGATE || cls == ExpressionClass::BOUND_WINDOW ||
        cls == ExpressionClass::BOUND_UNNEST) return true;
    bool found = false;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (!found && ExprHasRuntimeRefLocal(child)) found = true;
    });
    return found;
}

bool TryExtractConstVarcharPlanner(ClientContext *client_opt, const Expression &expr,
                                   bool &is_null, std::string &out_str) {
    if (expr_lower_detail::TryExtractConstVarchar(expr, is_null, out_str)) return true;
    Value v;
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
        v = expr.Cast<BoundConstantExpression>().value;
    } else {
        if (client_opt == nullptr || !expr.IsFoldable() || !expr.IsScalar() ||
            expr.IsVolatile() || expr.HasParameter() || expr.HasSubquery() ||
            ExprHasRuntimeRefLocal(expr) || ExprContainsErrorFunctionLocal(expr) ||
            !ExpressionExecutor::TryEvaluateScalar(*client_opt, expr, v)) return false;
    }
    if (v.IsNull()) { is_null = true; out_str.clear(); return true; }
    if (v.type().id() != LogicalTypeId::VARCHAR) return false;
    is_null = false;
    out_str = StringValue::Get(v);
    return true;
}

bool CollectExprRefsLocal(const Expression &expr, std::unordered_set<uint64_t> &bindings_out,
                          std::unordered_set<idx_t> &ref_indices_out,
                          bool &has_outer_or_bad_ref, bool reject_lambda_param = false) {
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr.Cast<BoundColumnRefExpression>();
        if (cr.depth != 0) { has_outer_or_bad_ref = true; return false; }
        bindings_out.insert(PackBindingKeyLocal(cr.binding));
        return true;
    }
    if (cls == ExpressionClass::BOUND_REF) {
        ref_indices_out.insert(expr.Cast<BoundReferenceExpression>().index);
        return true;
    }
    if (cls == ExpressionClass::BOUND_SUBQUERY ||
        (!reject_lambda_param && cls == ExpressionClass::BOUND_DEFAULT) ||
        (reject_lambda_param && (cls == ExpressionClass::BOUND_LAMBDA ||
                                 cls == ExpressionClass::BOUND_LAMBDA_REF ||
                                 cls == ExpressionClass::BOUND_PARAMETER))) {
        has_outer_or_bad_ref = true;
        return false;
    }
    bool ok = true;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &ch) {
        if (ok && !CollectExprRefsLocal(ch, bindings_out, ref_indices_out,
                                        has_outer_or_bad_ref, reject_lambda_param)) ok = false;
    });
    return ok;
}

// ---------------------------------------------------------------------------
// 1. FD-Strip Integer Interval Bounds & Non-Throwing Proofs
// ---------------------------------------------------------------------------

struct IntIntervalBound {
    bool all_null;
    bool has_minmax;
    int64_t lo;
    int64_t hi;
    IntIntervalBound() : all_null(false), has_minmax(false), lo(0LL), hi(0LL) {}
};

bool TryGetExactIntTypeRangeI64(const LogicalType &t, int64_t &lo_out, int64_t &hi_out) {
    switch (t.id()) {
    case LogicalTypeId::TINYINT:   lo_out = std::numeric_limits<int8_t>::min();   hi_out = std::numeric_limits<int8_t>::max();   return true;
    case LogicalTypeId::SMALLINT:  lo_out = std::numeric_limits<int16_t>::min();  hi_out = std::numeric_limits<int16_t>::max();  return true;
    case LogicalTypeId::INTEGER:   lo_out = std::numeric_limits<int32_t>::min();  hi_out = std::numeric_limits<int32_t>::max();  return true;
    case LogicalTypeId::BIGINT:    lo_out = std::numeric_limits<int64_t>::min();  hi_out = std::numeric_limits<int64_t>::max();  return true;
    case LogicalTypeId::UTINYINT:  lo_out = 0LL; hi_out = std::numeric_limits<uint8_t>::max();  return true;
    case LogicalTypeId::USMALLINT: lo_out = 0LL; hi_out = std::numeric_limits<uint16_t>::max(); return true;
    case LogicalTypeId::UINTEGER:  lo_out = 0LL; hi_out = std::numeric_limits<uint32_t>::max(); return true;
    default: return false;
    }
}

bool TryExtractValueAsExactI64(const Value &val, int64_t &out) {
    if (val.IsNull()) return false;
    switch (val.type().id()) {
    case LogicalTypeId::TINYINT:   out = static_cast<int64_t>(TinyIntValue::Get(val));   return true;
    case LogicalTypeId::SMALLINT:  out = static_cast<int64_t>(SmallIntValue::Get(val));  return true;
    case LogicalTypeId::INTEGER:   out = static_cast<int64_t>(IntegerValue::Get(val));   return true;
    case LogicalTypeId::BIGINT:    out = BigIntValue::Get(val);                          return true;
    case LogicalTypeId::UTINYINT:  out = static_cast<int64_t>(UTinyIntValue::Get(val));  return true;
    case LogicalTypeId::USMALLINT: out = static_cast<int64_t>(USmallIntValue::Get(val)); return true;
    case LogicalTypeId::UINTEGER:  out = static_cast<int64_t>(UIntegerValue::Get(val));  return true;
    default: return false;
    }
}

bool TryCheckedAddI64(int64_t a, int64_t b, int64_t &out) {
    if ((b > 0LL && a > std::numeric_limits<int64_t>::max() - b) ||
        (b < 0LL && a < std::numeric_limits<int64_t>::min() - b)) return false;
    out = a + b;
    return true;
}

bool TryCheckedSubI64(int64_t a, int64_t b, int64_t &out) {
    if ((b < 0LL && a > std::numeric_limits<int64_t>::max() + b) ||
        (b > 0LL && a < std::numeric_limits<int64_t>::min() + b)) return false;
    out = a - b;
    return true;
}

bool TryCheckedMulI64(int64_t a, int64_t b, int64_t &out) {
    hugeint_t prod;
    return Hugeint::TryMultiply(hugeint_t(a), hugeint_t(b), prod) &&
           Hugeint::TryCast<int64_t>(prod, out);
}

bool IsValidFdBaseType(const LogicalType &t) {
    switch (t.id()) {
    case LogicalTypeId::BOOLEAN:   case LogicalTypeId::TINYINT:   case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:   case LogicalTypeId::BIGINT:    case LogicalTypeId::HUGEINT:
    case LogicalTypeId::UTINYINT:  case LogicalTypeId::USMALLINT: case LogicalTypeId::UINTEGER:
    case LogicalTypeId::UBIGINT:   case LogicalTypeId::DATE:      case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_TZ: case LogicalTypeId::DECIMAL:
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
    if (src == dst || dst.id() == LogicalTypeId::VARCHAR) return true;
    // A DATE can exceed the finite microsecond range of a TIMESTAMP.
    if ((src.id() == LogicalTypeId::TIMESTAMP && dst.id() == LogicalTypeId::DATE) ||
        (src.id() == LogicalTypeId::FLOAT && dst.id() == LogicalTypeId::DOUBLE)) return true;
    const LogicalTypeId d = dst.id();
    const bool to_f_or_hi = (d == LogicalTypeId::HUGEINT || d == LogicalTypeId::FLOAT || d == LogicalTypeId::DOUBLE);
    switch (src.id()) {
    case LogicalTypeId::TINYINT:   return to_f_or_hi || d == LogicalTypeId::SMALLINT || d == LogicalTypeId::INTEGER || d == LogicalTypeId::BIGINT;
    case LogicalTypeId::SMALLINT:  return to_f_or_hi || d == LogicalTypeId::INTEGER || d == LogicalTypeId::BIGINT;
    case LogicalTypeId::INTEGER:   return to_f_or_hi || d == LogicalTypeId::BIGINT;
    case LogicalTypeId::BIGINT:    return to_f_or_hi;
    case LogicalTypeId::UTINYINT:  return to_f_or_hi || d == LogicalTypeId::USMALLINT || d == LogicalTypeId::UINTEGER || d == LogicalTypeId::UBIGINT || d == LogicalTypeId::SMALLINT || d == LogicalTypeId::INTEGER || d == LogicalTypeId::BIGINT;
    case LogicalTypeId::USMALLINT: return to_f_or_hi || d == LogicalTypeId::UINTEGER || d == LogicalTypeId::UBIGINT || d == LogicalTypeId::INTEGER || d == LogicalTypeId::BIGINT;
    case LogicalTypeId::UINTEGER:  return to_f_or_hi || d == LogicalTypeId::UBIGINT || d == LogicalTypeId::BIGINT;
    case LogicalTypeId::UBIGINT:   return to_f_or_hi;
    default: return false;
    }
}

void CollectBaseIntBoundsFromScanTree(
    ClientContext *client_or_null, const ExecNode &base_node,
    std::unordered_map<uint64_t, IntIntervalBound> &bounds_by_bind,
    std::unordered_map<idx_t, IntIntervalBound> &bounds_by_ref) {
    bounds_by_bind.clear();
    bounds_by_ref.clear();
#ifdef TENZZA_PACKED_VARCHAR_130
    const ExecNode *cur = &base_node;
    std::vector<const ExecNode *> filter_chain;
    while (cur != nullptr && cur->kind == ExecNodeKind::FILTER) {
        if (cur->children.size() != 1u || !cur->children[0]) return;
        filter_chain.push_back(cur);
        cur = cur->children[0].get();
    }
    if (!cur || cur->kind != ExecNodeKind::SEQ_SCAN || !cur->bind_data) return;

    std::shared_ptr<TzdbTableHandle> tz;
    DuckTableEntry *dt = nullptr;
    uint64_t total_rows = 0ULL;
    if (auto handle = GetTzdbHandleFromBindData(cur->bind_data.get())) {
        tz = handle;
        total_rows = tz->total_rows();
    } else if (client_or_null != nullptr && IsTableFunctionName(cur->table_function, "seq_scan")) {
        TableScanBindData &bind = cur->bind_data->Cast<TableScanBindData>();
        if (!bind.table.IsDuckTable()) return;
        DuckTableEntry &dte = bind.table.Cast<DuckTableEntry>();
        if (CheckTableMvccForResidentCache(*client_or_null, dte).status != TableMvccCacheStatus::CLEAN_COMMITTED) return;
        if (auto comp = TzdbRegistry::Instance().FindForDuckTable(*client_or_null, dte)) {
            tz = comp;
            total_rows = comp->total_rows();
        } else {
            dt = &dte;
            total_rows = TenzzaGetTableTotalRows(*client_or_null, dte);
        }
    } else return;
    if (total_rows == 0ULL || total_rows > (1ULL << 30)) return;

    struct BoundColSpec {
        uint32_t cidx;
        LogicalType logical_type;
        bool is_row_id;
        BoundColSpec() : cidx(0u), is_row_id(false) {}
    };

    const size_t n_out = cur->output_bindings.size();
    const bool use_proj = (cur->table_function.projection_pushdown && !cur->projection_ids.empty());
    std::vector<BoundColSpec> scan_specs;
    scan_specs.reserve(n_out);
    for (size_t i = 0u; i < n_out; ++i) {
        if (use_proj && i >= cur->projection_ids.size()) return;
        const idx_t rel = use_proj ? cur->projection_ids[i] : static_cast<idx_t>(i);
        if (rel >= cur->column_ids.size()) return;
        const ColumnIndex &ci = cur->column_ids[rel];
        BoundColSpec sp;
        if (ci.IsRowIdColumn()) {
            sp.cidx = 0xFFFFFFFFu; sp.logical_type = LogicalType::BIGINT; sp.is_row_id = true;
        } else if (ci.IsVirtualColumn()) {
            return;
        } else if (tz) {
            const uint32_t cidx = static_cast<uint32_t>(ci.GetPrimaryIndex());
            if (cidx >= tz->num_cols() || tz->col_schema(cidx).logical_type == TZDB_TYPE_HUGEINT) return;
            const LogicalType &lt = tz->duckdb_types()[cidx];
            std::string coll;
            const ColumnTypeInfo info = ResolveColumnType(lt);
            if (HasNonBinaryVarcharCollationInType(lt, coll) || !info.Supported() ||
                info.dtype == TENZZA_DTYPE_I128) return;
            sp.cidx = cidx; sp.logical_type = lt;
        } else if (dt) {
            const LogicalType &lt = dt->GetColumn(ci.ToLogical()).GetType();
            std::string coll;
            if (HasNonBinaryVarcharCollationInType(lt, coll) ||
                ResolveColumnType(lt).ResidentLayout() == ResidentLayout::NONE) return;
            sp.cidx = static_cast<uint32_t>(TzdbCpuResolveStorageIndex(*dt, ci).GetPrimaryIndex());
            sp.logical_type = lt;
        } else return;
        if (i < cur->output_types.size()) sp.logical_type = cur->output_types[i];
        scan_specs.push_back(sp);
    }

    std::vector<BoundColSpec> cur_specs = scan_specs;
    for (size_t f = filter_chain.size(); f > 0u; --f) {
        const ExecNode *fn = filter_chain[f - 1u];
        if (!fn->projection_map.empty()) {
            std::vector<BoundColSpec> next_specs;
            next_specs.reserve(fn->projection_map.size());
            for (size_t i = 0u; i < fn->projection_map.size(); ++i) {
                if (fn->projection_map[i] >= cur_specs.size()) return;
                next_specs.push_back(cur_specs[fn->projection_map[i]]);
            }
            cur_specs = std::move(next_specs);
        }
    }
    if (cur_specs.size() != base_node.output_bindings.size()) return;

    for (size_t i = 0u; i < cur_specs.size(); ++i) {
        const BoundColSpec &sp = cur_specs[i];
        int64_t tlo = 0LL, thi = 0LL;
        if (sp.is_row_id || !TryGetExactIntTypeRangeI64(sp.logical_type, tlo, thi)) continue;
        IntIntervalBound bnd;
        if (tz) {
            TableZoneMapSummary summary;
            if (RowGroupPruner::ComputeTableZoneMapSummaryTzdb(*tz, sp.cidx, sp.logical_type, summary) &&
                summary.valid) {
                if (!summary.can_have_no_null) bnd.all_null = true;
                else if (summary.has_minmax && summary.min_val <= summary.max_val &&
                         summary.min_val >= tlo && summary.max_val <= thi) {
                    bnd.has_minmax = true; bnd.lo = summary.min_val; bnd.hi = summary.max_val;
                }
            }
        } else if (dt && client_or_null != nullptr) {
            auto stats = dt->GetStatistics(*client_or_null, NumericCast<column_t>(sp.cidx));
            if (stats) {
                if (!stats->CanHaveNoNull()) bnd.all_null = true;
                else if (NumericStats::HasMinMax(*stats)) {
                    int64_t mn = 0LL, mx = 0LL;
                    if (TryExtractValueAsExactI64(NumericStats::Min(*stats), mn) &&
                        TryExtractValueAsExactI64(NumericStats::Max(*stats), mx) &&
                        mn <= mx && mn >= tlo && mx <= thi) {
                        bnd.has_minmax = true; bnd.lo = mn; bnd.hi = mx;
                    }
                }
            }
        }
        if (bnd.all_null || bnd.has_minmax) {
            bounds_by_bind[PackBindingKeyLocal(base_node.output_bindings[i])] = bnd;
            bounds_by_ref[static_cast<idx_t>(i)] = bnd;
        }
    }
#else
    (void)client_or_null; (void)base_node;
#endif
}

bool TryProveExprIntInterval(
    const Expression &expr,
    const std::unordered_map<uint64_t, IntIntervalBound> &bounds_by_bind,
    const std::unordered_map<idx_t, IntIntervalBound> &bounds_by_ref,
    IntIntervalBound &out_bnd, int depth = 0) {
    out_bnd = IntIntervalBound();
    int64_t tlo = 0LL, thi = 0LL;
    if (depth > 16 || !TryGetExactIntTypeRangeI64(expr.return_type, tlo, thi)) return false;
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_CONSTANT) {
        const BoundConstantExpression &c = expr.Cast<BoundConstantExpression>();
        if (c.value.IsNull()) { out_bnd.all_null = true; return true; }
        int64_t cv = 0LL;
        if (!TryExtractValueAsExactI64(c.value, cv) || cv < tlo || cv > thi) return false;
        out_bnd.has_minmax = true; out_bnd.lo = cv; out_bnd.hi = cv;
        return true;
    }
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr.Cast<BoundColumnRefExpression>();
        if (cr.depth != 0) return false;
        auto it = bounds_by_bind.find(PackBindingKeyLocal(cr.binding));
        if (it == bounds_by_bind.end()) return false;
        out_bnd = it->second;
        return out_bnd.all_null || out_bnd.has_minmax;
    }
    if (cls == ExpressionClass::BOUND_REF) {
        auto it = bounds_by_ref.find(expr.Cast<BoundReferenceExpression>().index);
        if (it == bounds_by_ref.end()) return false;
        out_bnd = it->second;
        return out_bnd.all_null || out_bnd.has_minmax;
    }
    if (cls == ExpressionClass::BOUND_CAST) {
        const BoundCastExpression &ce = expr.Cast<BoundCastExpression>();
        if (!ce.child || ce.try_cast ||
            !IsLosslessWideningOrSafeCast(ce.child->return_type, ce.return_type)) return false;
        return TryProveExprIntInterval(*ce.child, bounds_by_bind, bounds_by_ref, out_bnd, depth + 1);
    }
    if (cls == ExpressionClass::BOUND_FUNCTION) {
        const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
        const std::string lname = CanonicalFuncName(fn);
        if (fn.children.size() == 1u && fn.children[0] && (lname == "-" || lname == "abs")) {
            IntIntervalBound cb;
            if (!TryProveExprIntInterval(*fn.children[0], bounds_by_bind, bounds_by_ref, cb, depth + 1)) return false;
            if (cb.all_null) { out_bnd.all_null = true; return true; }
            if (cb.lo == std::numeric_limits<int64_t>::min()) return false;
            int64_t rlo = 0LL, rhi = 0LL;
            if (lname == "-") { rlo = -cb.hi; rhi = -cb.lo; }
            else {
                const int64_t a0 = (cb.lo < 0LL) ? -cb.lo : cb.lo;
                const int64_t a1 = (cb.hi < 0LL) ? -cb.hi : cb.hi;
                rhi = std::max(a0, a1);
                rlo = (cb.lo <= 0LL && cb.hi >= 0LL) ? 0LL : std::min(a0, a1);
            }
            if (rlo < tlo || rhi > thi) return false;
            out_bnd.has_minmax = true; out_bnd.lo = rlo; out_bnd.hi = rhi;
            return true;
        }
        if (fn.children.size() == 2u && fn.children[0] && fn.children[1] &&
            (lname == "+" || lname == "-" || lname == "*")) {
            IntIntervalBound lb, rb;
            if (!TryProveExprIntInterval(*fn.children[0], bounds_by_bind, bounds_by_ref, lb, depth + 1) ||
                !TryProveExprIntInterval(*fn.children[1], bounds_by_bind, bounds_by_ref, rb, depth + 1)) return false;
            if (lb.all_null || rb.all_null) { out_bnd.all_null = true; return true; }
            int64_t rlo = 0LL, rhi = 0LL;
            if (lname == "+") {
                if (!TryCheckedAddI64(lb.lo, rb.lo, rlo) || !TryCheckedAddI64(lb.hi, rb.hi, rhi)) return false;
            } else if (lname == "-") {
                if (!TryCheckedSubI64(lb.lo, rb.hi, rlo) || !TryCheckedSubI64(lb.hi, rb.lo, rhi)) return false;
            } else {
                int64_t p0 = 0LL, p1 = 0LL, p2 = 0LL, p3 = 0LL;
                if (!TryCheckedMulI64(lb.lo, rb.lo, p0) || !TryCheckedMulI64(lb.lo, rb.hi, p1) ||
                    !TryCheckedMulI64(lb.hi, rb.lo, p2) || !TryCheckedMulI64(lb.hi, rb.hi, p3)) return false;
                rlo = std::min(std::min(p0, p1), std::min(p2, p3));
                rhi = std::max(std::max(p0, p1), std::max(p2, p3));
            }
            if (rlo < tlo || rhi > thi) return false;
            out_bnd.has_minmax = true; out_bnd.lo = rlo; out_bnd.hi = rhi;
            return true;
        }
    }
    return false;
}

bool IsExprGuaranteedNonThrowing(
    const Expression &expr,
    const std::unordered_map<uint64_t, IntIntervalBound> &bounds_by_bind,
    const std::unordered_map<idx_t, IntIntervalBound> &bounds_by_ref, int depth = 0) {
    if (depth > 24 || expr.IsVolatile() || expr.HasSubquery() || ExprContainsErrorFunctionLocal(expr)) return false;
    auto all_children_safe = [&](const vector<unique_ptr<Expression>> &kids) -> bool {
        for (size_t i = 0u; i < kids.size(); ++i) {
            if (!kids[i] || !IsExprGuaranteedNonThrowing(*kids[i], bounds_by_bind, bounds_by_ref, depth + 1)) return false;
        }
        return true;
    };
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
            if (ok && !IsExprGuaranteedNonThrowing(child, bounds_by_bind, bounds_by_ref, depth + 1)) ok = false;
        });
        return ok;
    }
    case ExpressionClass::BOUND_OPERATOR: {
        const BoundOperatorExpression &op = expr.Cast<BoundOperatorExpression>();
        const ExpressionType et = op.GetExpressionType();
        if (et != ExpressionType::OPERATOR_IS_NULL && et != ExpressionType::OPERATOR_IS_NOT_NULL &&
            et != ExpressionType::OPERATOR_NOT && et != ExpressionType::OPERATOR_COALESCE &&
            et != ExpressionType::COMPARE_IN && et != ExpressionType::COMPARE_NOT_IN) return false;
        return all_children_safe(op.children);
    }
    case ExpressionClass::BOUND_CAST: {
        const BoundCastExpression &ce = expr.Cast<BoundCastExpression>();
        // A stripped key may be evaluated only after HAVING or LIMIT.
        // Keep all checked conversions on the original input rows.
        if (!ce.child || TryCastMayThrow(ce.child->return_type, ce.return_type) ||
            (!ce.try_cast && !IsLosslessWideningOrSafeCast(ce.child->return_type, ce.return_type))) return false;
        return IsExprGuaranteedNonThrowing(*ce.child, bounds_by_bind, bounds_by_ref, depth + 1);
    }
    case ExpressionClass::BOUND_FUNCTION: {
        const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
        const std::string lname = CanonicalFuncName(fn);
        if (lname.rfind("__internal_compress_", 0u) == 0u ||
            lname.rfind("__internal_decompress_", 0u) == 0u) {
            return all_children_safe(fn.children);
        }
        const bool is_const_unit_temporal =
            (lname == "date_trunc" || lname == "datetrunc" || lname == "date_part" ||
             lname == "datepart" || lname == "extract") &&
            !fn.children.empty() && fn.children[0] &&
            fn.children[0]->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT;
        const bool is_safe_fn =
            (is_const_unit_temporal || lname == "year" || lname == "quarter" || lname == "month" ||
             lname == "day" || lname == "dayofmonth" || lname == "hour" || lname == "minute" ||
             lname == "second" || lname == "dow" || lname == "dayofweek" || lname == "doy" ||
             lname == "dayofyear" || lname == "week" || lname == "epoch" || lname == "length" ||
             lname == "strlen" || lname == "octet_length" || lname == "substring" ||
             lname == "left" || lname == "right" || lname == "lower" || lname == "upper" ||
             lname == "trim" || lname == "ltrim" || lname == "rtrim" || lname == "strpos" ||
             lname == "prefix" || lname == "suffix" || lname == "contains" || lname == "~~" ||
             lname == "!~~" || lname == "~~*" || lname == "!~~*" || lname == "like_escape" ||
             lname == "not_like_escape" || lname == "ilike_escape" || lname == "not_ilike_escape");
        if (is_safe_fn) return all_children_safe(fn.children);
        const bool is_float_ret = (fn.return_type.id() == LogicalTypeId::FLOAT ||
                                   fn.return_type.id() == LogicalTypeId::DOUBLE);
        if (is_float_ret && (lname == "+" || lname == "-" || lname == "*" || lname == "/" || lname == "abs")) {
            return all_children_safe(fn.children);
        }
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

size_t CountExprAstNodes(const Expression &expr, size_t limit) {
    size_t count = 1u;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (count <= limit) count += CountExprAstNodes(child, limit - count);
    });
    return count;
}

bool InlineProjectionRefsInExpr(
    unique_ptr<Expression> &expr, const ExecNode &proj,
    const std::unordered_map<uint64_t, size_t> &proj_bind_to_slot,
    std::unordered_set<size_t> &touched_proj_slots, size_t &node_budget) {
    if (!expr || node_budget == 0u) return false;
    const ExpressionClass cls = expr->GetExpressionClass();
    auto inline_slot = [&](size_t slot) -> bool {
        if (slot >= proj.expressions.size() || !proj.expressions[slot]) return false;
        const size_t sub_nodes = CountExprAstNodes(*proj.expressions[slot], node_budget);
        if (sub_nodes > node_budget) return false;
        node_budget -= sub_nodes;
        touched_proj_slots.insert(slot);
        expr = proj.expressions[slot]->Copy();
        return true;
    };
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr->Cast<BoundColumnRefExpression>();
        if (cr.depth != 0) return false;
        auto it = proj_bind_to_slot.find(PackBindingKeyLocal(cr.binding));
        return it != proj_bind_to_slot.end() && inline_slot(it->second);
    }
    if (cls == ExpressionClass::BOUND_REF) {
        return inline_slot(static_cast<size_t>(expr->Cast<BoundReferenceExpression>().index));
    }
    if (cls == ExpressionClass::BOUND_SUBQUERY || cls == ExpressionClass::BOUND_LAMBDA ||
        cls == ExpressionClass::BOUND_LAMBDA_REF || cls == ExpressionClass::BOUND_PARAMETER) return false;
    bool ok = true;
    ExpressionIterator::EnumerateChildren(*expr, [&](unique_ptr<Expression> &child) {
        if (ok && child &&
            !InlineProjectionRefsInExpr(child, proj, proj_bind_to_slot, touched_proj_slots, node_budget)) ok = false;
    });
    return ok;
}

bool IsCompressStringUIntType(const LogicalType &t, size_t &max_len_out) {
    switch (t.id()) {
    case LogicalTypeId::UTINYINT:  max_len_out = 1u; return true;
    case LogicalTypeId::USMALLINT: max_len_out = 1u; return true;
    case LogicalTypeId::UINTEGER:  max_len_out = 3u; return true;
    case LogicalTypeId::UBIGINT:   max_len_out = 7u; return true;
    default: return false;
    }
}

bool TryExtractConstIntervalInt64Local(const Expression &expr, int64_t &out_val) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
        const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
        if (CanonicalFuncName(fn) == "trunc" && fn.children.size() == 1u && fn.children[0]) {
            return TryExtractConstIntervalInt64Local(*fn.children[0], out_val);
        }
    }
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_CAST) {
        const BoundCastExpression &ce = expr.Cast<BoundCastExpression>();
        if (!ce.try_cast && ce.child) return TryExtractConstIntervalInt64Local(*ce.child, out_val);
    }
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) return false;
    const BoundConstantExpression &c = expr.Cast<BoundConstantExpression>();
    if (c.value.IsNull()) return false;
    switch (c.return_type.id()) {
    case LogicalTypeId::TINYINT:  case LogicalTypeId::SMALLINT: case LogicalTypeId::INTEGER: case LogicalTypeId::BIGINT:
    case LogicalTypeId::UTINYINT: case LogicalTypeId::USMALLINT: case LogicalTypeId::UINTEGER:
        out_val = c.value.GetValue<int64_t>(); return true;
    case LogicalTypeId::DOUBLE: case LogicalTypeId::FLOAT: {
        const double d = c.value.GetValue<double>();
        if (d >= -1e15 && d <= 1e15) { out_val = static_cast<int64_t>(d); return true; }
        return false;
    }
    default: return false;
    }
}

using composite_distinct_detail::CanGpuNormalizeTemporalTypeLocal;
using composite_distinct_detail::GetStaticTwoFieldPackBitsLocal;
using composite_distinct_detail::HasTemporalKeyLeafLocal;
using composite_distinct_detail::IsInspectableProjectionLayer;
using composite_distinct_detail::IsNormalizableTemporalStructType;
using composite_distinct_detail::IsSiblingAggSingleShotCompatibleLocal;
using composite_distinct_detail::ResolveThroughPassthroughProjChain;
using composite_distinct_detail::TryBuildTwoStageSiblingSpecLocal;
using composite_distinct_detail::TryMatchRowStructPackPlanner;

} // namespace

// ===========================================================================
// 1. Public FD-Strip AST Rewriter Entrypoints
// ===========================================================================

bool RemapBoundRefsAllowColRefInPlace(Expression &expr,
                                      const std::unordered_map<idx_t, idx_t> &ref_remap) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_REF) {
        BoundReferenceExpression &br = expr.Cast<BoundReferenceExpression>();
        auto it = ref_remap.find(br.index);
        if (it == ref_remap.end()) return false;
        br.index = it->second;
        return true;
    }
    bool ok = true;
    ExpressionIterator::EnumerateChildren(expr, [&](unique_ptr<Expression> &child) {
        if (ok && child && !RemapBoundRefsAllowColRefInPlace(*child, ref_remap)) ok = false;
    });
    return ok;
}

bool TryBuildFdStrippedAggPlan(ClientContext *client_or_null, const ExecNode &node,
                               bool groups_can_be_pruned, FdStrippedAggPlan &plan_out) {
    plan_out = FdStrippedAggPlan();
    const size_t num_keys = node.groups.size(), num_aggs = node.expressions.size();
    if (num_keys < 2u || num_keys > TENZZA_AGG_MAX_KEYS || node.children.size() != 1u ||
        !node.children[0] || node.output_bindings.size() != num_keys + num_aggs ||
        node.output_types.size() != num_keys + num_aggs) return false;

    for (size_t k = 0u; k < num_keys; ++k) {
        if (!node.groups[k]) return false;
        ThrowIfNonBinaryCollation(*node.groups[k]);
    }

    const ExecNode *child_proj = nullptr;
    if (node.children[0]->kind == ExecNodeKind::PROJECTION &&
        node.children[0]->children.size() == 1u && node.children[0]->children[0] &&
        node.children[0]->expressions.size() == node.children[0]->output_bindings.size()) {
        child_proj = node.children[0].get();
    }

    bool peeled_proj = false;
    std::vector<unique_ptr<Expression>> resolved_keys(num_keys);
    std::vector<std::unordered_set<size_t>> key_proj_slots(num_keys);
    std::unordered_map<uint64_t, size_t> proj_bind_to_slot;
    if (child_proj != nullptr) {
        proj_bind_to_slot.reserve(child_proj->output_bindings.size());
        for (size_t pi = 0u; pi < child_proj->output_bindings.size(); ++pi) {
            proj_bind_to_slot[PackBindingKeyLocal(child_proj->output_bindings[pi])] = pi;
        }
        peeled_proj = true;
        for (size_t k = 0u; k < num_keys; ++k) {
            unique_ptr<Expression> cp = node.groups[k]->Copy();
            size_t budget = 64u;
            if (!InlineProjectionRefsInExpr(cp, *child_proj, proj_bind_to_slot, key_proj_slots[k], budget)) {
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
    const ExecNode &base_node = peeled_proj ? *child_proj->children[0] : *node.children[0];

    std::vector<std::unordered_set<uint64_t>> key_binds(num_keys);
    std::vector<std::unordered_set<idx_t>> key_refs(num_keys);
    std::vector<uint8_t> key_analyzable(num_keys, 0u), is_canonical_bare(num_keys, 0u);
    std::unordered_map<uint64_t, size_t> canonical_bare_bind_to_orig_k;
    std::unordered_map<idx_t, size_t> canonical_bare_ref_to_orig_k;

    for (size_t k = 0u; k < num_keys; ++k) {
        const Expression &ek = *resolved_keys[k];
        ThrowIfNonBinaryCollation(ek);
        bool bad = false;
        if (!ek.IsVolatile() && !ek.HasSubquery() && !ExprContainsErrorFunctionLocal(ek) &&
            CollectExprRefsLocal(ek, key_binds[k], key_refs[k], bad) && !bad) {
            key_analyzable[k] = 1u;
            const ExpressionClass cls = ek.GetExpressionClass();
            if (cls == ExpressionClass::BOUND_COLUMN_REF && IsValidFdBaseType(ek.return_type)) {
                const BoundColumnRefExpression &cr = ek.Cast<BoundColumnRefExpression>();
                if (cr.depth == 0) {
                    const uint64_t bkey = PackBindingKeyLocal(cr.binding);
                    if (canonical_bare_bind_to_orig_k.find(bkey) == canonical_bare_bind_to_orig_k.end()) {
                        canonical_bare_bind_to_orig_k[bkey] = k;
                        is_canonical_bare[k] = 1u;
                    }
                }
            } else if (cls == ExpressionClass::BOUND_REF && IsValidFdBaseType(ek.return_type)) {
                const idx_t ridx = ek.Cast<BoundReferenceExpression>().index;
                if (canonical_bare_ref_to_orig_k.find(ridx) == canonical_bare_ref_to_orig_k.end()) {
                    canonical_bare_ref_to_orig_k[ridx] = k;
                    is_canonical_bare[k] = 1u;
                }
            }
        }
    }

    std::unordered_map<uint64_t, IntIntervalBound> base_bounds_by_bind;
    std::unordered_map<idx_t, IntIntervalBound> base_bounds_by_ref;
    bool loaded_base_bounds = false;
    auto is_non_throwing = [&](const Expression &e) -> bool {
        if (!groups_can_be_pruned) return true;
        if (!loaded_base_bounds) {
            CollectBaseIntBoundsFromScanTree(client_or_null, base_node, base_bounds_by_bind, base_bounds_by_ref);
            loaded_base_bounds = true;
        }
        return IsExprGuaranteedNonThrowing(e, base_bounds_by_bind, base_bounds_by_ref);
    };

    std::vector<FdStripKeyKind> strip_kinds(num_keys, FdStripKeyKind::KEEP_KEY);
    size_t kept_count = 0u;
    for (size_t k = 0u; k < num_keys; ++k) {
        if (is_canonical_bare[k] != 0u || key_analyzable[k] == 0u) { ++kept_count; continue; }
        if (key_binds[k].empty() && key_refs[k].empty()) {
            if (is_non_throwing(*resolved_keys[k])) { strip_kinds[k] = FdStripKeyKind::STRIP_CONST; continue; }
        } else {
            bool all_deps = true;
            for (auto it = key_binds[k].begin(); it != key_binds[k].end(); ++it) {
                if (canonical_bare_bind_to_orig_k.find(*it) == canonical_bare_bind_to_orig_k.end()) { all_deps = false; break; }
            }
            for (auto it = key_refs[k].begin(); all_deps && it != key_refs[k].end(); ++it) {
                if (canonical_bare_ref_to_orig_k.find(*it) == canonical_bare_ref_to_orig_k.end()) { all_deps = false; break; }
            }
            if (all_deps && is_non_throwing(*resolved_keys[k])) { strip_kinds[k] = FdStripKeyKind::STRIP_FD; continue; }
        }
        ++kept_count;
    }

    if (kept_count == 0u) { strip_kinds[0] = FdStripKeyKind::KEEP_KEY; kept_count = 1u; }
    if (kept_count == num_keys) return false;

    std::vector<size_t> kept_orig_indices;
    kept_orig_indices.reserve(kept_count);
    std::vector<size_t> orig_k_to_kept_pos(num_keys, static_cast<size_t>(-1));
    for (size_t k = 0u; k < num_keys; ++k) {
        if (strip_kinds[k] == FdStripKeyKind::KEEP_KEY) {
            orig_k_to_kept_pos[k] = kept_orig_indices.size();
            kept_orig_indices.push_back(k);
        }
    }

    shared_ptr<ExecNode> reduced_child = node.children[0];
    std::unordered_map<idx_t, idx_t> proj_ref_remap;
    bool need_proj_ref_remap = false;
    if (peeled_proj && child_proj != nullptr) {
        const size_t npe = child_proj->expressions.size();
        std::vector<uint8_t> slot_referenced_by_stripped(npe, 0u), slot_needed(npe, 0u);
        for (size_t k = 0u; k < num_keys; ++k) {
            for (auto it = key_proj_slots[k].begin(); it != key_proj_slots[k].end(); ++it) {
                if (*it < npe) {
                    if (strip_kinds[k] == FdStripKeyKind::KEEP_KEY) slot_needed[*it] = 1u;
                    else slot_referenced_by_stripped[*it] = 1u;
                }
            }
        }
        bool agg_refs_ok = true;
        for (size_t a = 0u; a < num_aggs && agg_refs_ok; ++a) {
            if (!node.expressions[a]) continue;
            std::unordered_set<uint64_t> abinds; std::unordered_set<idx_t> arefs; bool bad = false;
            if (!CollectExprRefsLocal(*node.expressions[a], abinds, arefs, bad) || bad) { agg_refs_ok = false; break; }
            for (auto it = abinds.begin(); it != abinds.end(); ++it) {
                auto sit = proj_bind_to_slot.find(*it);
                if (sit != proj_bind_to_slot.end()) slot_needed[sit->second] = 1u;
            }
            for (auto it = arefs.begin(); it != arefs.end(); ++it) {
                if (*it >= npe) { agg_refs_ok = false; break; }
                slot_needed[*it] = 1u; need_proj_ref_remap = true;
            }
        }
        for (size_t ki = 0u; ki < kept_orig_indices.size(); ++ki) {
            std::unordered_set<uint64_t> kb; std::unordered_set<idx_t> kr; bool bad = false;
            if (CollectExprRefsLocal(*node.groups[kept_orig_indices[ki]], kb, kr, bad) && !kr.empty()) {
                need_proj_ref_remap = true;
            }
        }
        if (agg_refs_ok) {
            std::vector<size_t> kept_proj_slots; kept_proj_slots.reserve(npe);
            for (size_t pi = 0u; pi < npe; ++pi) {
                if (slot_needed[pi] != 0u || slot_referenced_by_stripped[pi] == 0u) {
                    proj_ref_remap[static_cast<idx_t>(pi)] = static_cast<idx_t>(kept_proj_slots.size());
                    kept_proj_slots.push_back(pi);
                }
            }
            if (!kept_proj_slots.empty() && kept_proj_slots.size() < npe) {
                shared_ptr<ExecNode> pp = make_shared_ptr<ExecNode>();
                pp->kind = ExecNodeKind::PROJECTION; pp->original_type = child_proj->original_type;
                pp->table_index = child_proj->table_index; pp->children = child_proj->children;
                pp->expressions.reserve(kept_proj_slots.size());
                pp->output_bindings.reserve(kept_proj_slots.size());
                pp->output_types.reserve(kept_proj_slots.size());
                for (size_t j = 0u; j < kept_proj_slots.size(); ++j) {
                    const size_t pi = kept_proj_slots[j];
                    pp->expressions.push_back(child_proj->expressions[pi]->Copy());
                    pp->output_bindings.push_back(child_proj->output_bindings[pi]);
                    if (pi < child_proj->output_types.size()) pp->output_types.push_back(child_proj->output_types[pi]);
                }
                reduced_child = std::move(pp);
            } else need_proj_ref_remap = false;
        } else need_proj_ref_remap = false;
    }

    ExecNode &ra = plan_out.reduced_agg;
    ra.kind = node.kind; ra.original_type = node.original_type; ra.table_index = node.table_index;
    ra.group_index = node.group_index; ra.aggregate_index = node.aggregate_index;
    ra.groupings_index = node.groupings_index; ra.estimated_cardinality = node.estimated_cardinality;
    ra.has_estimated_cardinality = node.has_estimated_cardinality;
    ra.children.push_back(reduced_child);
    ra.groups.reserve(kept_orig_indices.size());
    ra.output_bindings.reserve(kept_orig_indices.size() + num_aggs);
    ra.output_types.reserve(kept_orig_indices.size() + num_aggs);

    for (size_t i = 0u; i < kept_orig_indices.size(); ++i) {
        const size_t orig_k = kept_orig_indices[i];
        unique_ptr<Expression> gcopy = node.groups[orig_k]->Copy();
        if (need_proj_ref_remap && !RemapBoundRefsAllowColRefInPlace(*gcopy, proj_ref_remap)) return false;
        ra.groups.push_back(std::move(gcopy));
        ra.output_bindings.push_back(node.output_bindings[orig_k]);
        ra.output_types.push_back(node.output_types[orig_k]);
    }
    ra.expressions.reserve(num_aggs);
    for (size_t a = 0u; a < num_aggs; ++a) {
        unique_ptr<Expression> acopy = node.expressions[a]->Copy();
        if (need_proj_ref_remap && !RemapBoundRefsAllowColRefInPlace(*acopy, proj_ref_remap)) return false;
        ra.expressions.push_back(std::move(acopy));
        ra.output_bindings.push_back(node.output_bindings[num_keys + a]);
        ra.output_types.push_back(node.output_types[num_keys + a]);
    }

    plan_out.strip_kinds = std::move(strip_kinds);
    plan_out.is_canonical_bare = std::move(is_canonical_bare);
    plan_out.kept_orig_indices = std::move(kept_orig_indices);
    plan_out.orig_k_to_kept_pos = std::move(orig_k_to_kept_pos);
    plan_out.resolved_keys = std::move(resolved_keys);
    plan_out.canonical_bare_bind_to_orig_k = std::move(canonical_bare_bind_to_orig_k);
    return true;
}

bool TryBuildFdStrippedAggPlan(ClientContext &client, const ExecNode &node,
                               bool groups_can_be_pruned, FdStrippedAggPlan &plan_out) {
    return TryBuildFdStrippedAggPlan(&client, node, groups_can_be_pruned, plan_out);
}

// ===========================================================================
// 2. Public CASE Enum-Key & Compressed-String CASE Rewriter Entrypoints
// ===========================================================================

bool TryRewriteVarcharCaseToInt32Enum(const Expression &expr,
                                      unique_ptr<Expression> &rewritten_out,
                                      std::vector<std::string> &dict_vals_out) {
    rewritten_out.reset();
    dict_vals_out.clear();
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_CASE ||
        expr.return_type.id() != LogicalTypeId::VARCHAR) return false;
    ThrowIfNonBinaryCollation(expr);
    if (expr.IsVolatile() || expr.HasSubquery()) return false;
    const BoundCaseExpression &ce = expr.Cast<BoundCaseExpression>();
    if (ce.case_checks.empty() || ce.case_checks.size() > 63u) return false;

    std::unordered_map<std::string, int32_t> str_to_id;
    std::vector<std::string> dict;
    dict.reserve(ce.case_checks.size() + 1u);

    auto map_branch = [&](const Expression *branch, bool &ok) -> unique_ptr<Expression> {
        ok = false;
        if (branch == nullptr) { ok = true; return make_uniq<BoundConstantExpression>(Value(LogicalType::INTEGER)); }
        ThrowIfNonBinaryCollation(*branch);
        if (branch->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) return nullptr;
        const Value &v = branch->Cast<BoundConstantExpression>().value;
        if (v.IsNull()) { ok = true; return make_uniq<BoundConstantExpression>(Value(LogicalType::INTEGER)); }
        if (v.type().id() != LogicalTypeId::VARCHAR) return nullptr;
        const std::string s = StringValue::Get(v);
        auto it = str_to_id.find(s);
        const int32_t id = (it != str_to_id.end()) ? it->second : static_cast<int32_t>(dict.size());
        if (it == str_to_id.end()) { dict.push_back(s); str_to_id[s] = id; }
        ok = true;
        return make_uniq<BoundConstantExpression>(Value::INTEGER(id));
    };

    unique_ptr<BoundCaseExpression> out_ce = make_uniq<BoundCaseExpression>(LogicalType::INTEGER);
    out_ce->case_checks.reserve(ce.case_checks.size());
    for (size_t i = 0u; i < ce.case_checks.size(); ++i) {
        const BoundCaseCheck &src_chk = ce.case_checks[i];
        if (!src_chk.when_expr || !src_chk.then_expr) return false;
        bool ok = false;
        unique_ptr<Expression> mapped_then = map_branch(src_chk.then_expr.get(), ok);
        if (!ok) return false;
        BoundCaseCheck dst_chk;
        dst_chk.when_expr = src_chk.when_expr->Copy();
        dst_chk.then_expr = std::move(mapped_then);
        out_ce->case_checks.push_back(std::move(dst_chk));
    }
    bool else_ok = false;
    unique_ptr<Expression> mapped_else = map_branch(ce.else_expr.get(), else_ok);
    if (!else_ok) return false;
    out_ce->else_expr = std::move(mapped_else);
    rewritten_out = std::move(out_ce);
    dict_vals_out = std::move(dict);
    return true;
}

bool TryFoldCompressedStringCase(ClientContext &context, const Expression &expr,
                                 unique_ptr<Expression> &rewritten_out) {
    rewritten_out.reset();
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) return false;
    const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
    size_t max_len = 0u;
    if (fn.children.size() != 1u || !fn.children[0] || !IsCompressStringUIntType(fn.return_type, max_len)) return false;
    if (!StringUtil::StartsWith(CanonicalFuncName(fn), "__internal_compress_string_") ||
        !fn.PropagatesNullValues() || fn.IsVolatile() || fn.HasSubquery() || fn.HasParameter()) return false;

    const Expression &inner = *fn.children[0];
    if (inner.GetExpressionClass() != ExpressionClass::BOUND_CASE ||
        inner.return_type.id() != LogicalTypeId::VARCHAR) return false;
    ThrowIfNonBinaryCollation(inner);
    if (inner.IsVolatile() || inner.HasSubquery() || inner.HasParameter()) return false;

    const BoundCaseExpression &ce = inner.Cast<BoundCaseExpression>();
    if (ce.case_checks.empty() || ce.case_checks.size() > 63u) return false;

    std::unordered_map<std::string, Value> folded_cache;
    auto fold_branch = [&](const Expression *branch, bool &ok) -> unique_ptr<Expression> {
        ok = false;
        if (branch == nullptr) { ok = true; return make_uniq<BoundConstantExpression>(Value(fn.return_type)); }
        ThrowIfNonBinaryCollation(*branch);
        if (branch->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) return nullptr;
        const Value &v = branch->Cast<BoundConstantExpression>().value;
        if (v.IsNull()) { ok = true; return make_uniq<BoundConstantExpression>(Value(fn.return_type)); }
        if (v.type().id() != LogicalTypeId::VARCHAR) return nullptr;
        const std::string s = StringValue::Get(v);
        if (s.size() > max_len ||
            (fn.return_type.id() == LogicalTypeId::UTINYINT && s.size() == 1u &&
             static_cast<uint8_t>(s[0]) == 255u)) return nullptr;
        auto it = folded_cache.find(s);
        if (it != folded_cache.end()) { ok = true; return make_uniq<BoundConstantExpression>(it->second); }
        vector<unique_ptr<Expression>> args;
        args.push_back(branch->Copy());
        unique_ptr<BoundFunctionExpression> folded_fn = make_uniq<BoundFunctionExpression>(
            fn.return_type, fn.function, std::move(args),
            fn.bind_info ? fn.bind_info->Copy() : nullptr, fn.is_operator);
        Value folded_val;
        if (!ExpressionExecutor::TryEvaluateScalar(context, *folded_fn, folded_val) ||
            folded_val.IsNull() || folded_val.type() != fn.return_type) return nullptr;
        folded_cache[s] = folded_val;
        ok = true;
        return make_uniq<BoundConstantExpression>(std::move(folded_val));
    };

    unique_ptr<BoundCaseExpression> out_ce = make_uniq<BoundCaseExpression>(fn.return_type);
    out_ce->case_checks.reserve(ce.case_checks.size());
    for (size_t i = 0u; i < ce.case_checks.size(); ++i) {
        const BoundCaseCheck &src_chk = ce.case_checks[i];
        if (!src_chk.when_expr || !src_chk.then_expr) return false;
        bool ok = false;
        unique_ptr<Expression> folded_then = fold_branch(src_chk.then_expr.get(), ok);
        if (!ok) return false;
        BoundCaseCheck dst_chk;
        dst_chk.when_expr = src_chk.when_expr->Copy();
        dst_chk.then_expr = std::move(folded_then);
        out_ce->case_checks.push_back(std::move(dst_chk));
    }
    bool else_ok = false;
    unique_ptr<Expression> folded_else = fold_branch(ce.else_expr.get(), else_ok);
    if (!else_ok) return false;
    out_ce->else_expr = std::move(folded_else);
    rewritten_out = std::move(out_ce);
    return true;
}

bool TryBuildCaseEnumRewrittenAggNode(const ExecNode &node, bool has_precomputed_input,
                                      ExecNode &rewritten_agg_out,
                                      std::vector<CaseEnumKeyDict> &key_dicts_out,
                                      ClientContext *context_or_null) {
    key_dicts_out.clear();
    const size_t num_keys = node.groups.size(), num_aggs = node.expressions.size();
    if (node.kind != ExecNodeKind::AGGREGATE || num_keys == 0u || node.is_two_stage_gpu_agg ||
        node.output_bindings.size() < num_keys + num_aggs ||
        node.output_types.size() < num_keys + num_aggs ||
        (!has_precomputed_input && (node.children.size() != 1u || !node.children[0]))) return false;

    const ExecNode *child_proj = nullptr;
    if (!has_precomputed_input && node.children[0]->kind == ExecNodeKind::PROJECTION &&
        !node.children[0]->is_scalar_subquery_error_guard &&
        node.children[0]->projection_map.empty() &&
        node.children[0]->children.size() == 1u && node.children[0]->children[0] &&
        !node.children[0]->expressions.empty() &&
        node.children[0]->expressions.size() == node.children[0]->output_bindings.size() &&
        node.children[0]->output_types.size() == node.children[0]->expressions.size()) {
        child_proj = node.children[0].get();
    }

    const size_t nslots = child_proj ? child_proj->expressions.size() : 0u;
    std::unordered_map<uint64_t, size_t> proj_bmap;
    std::vector<uint8_t> blocked_slot(nslots, 0u), proj_cand_kind(nslots, 0u);
    std::vector<unique_ptr<Expression>> proj_rewritten(nslots);
    std::vector<std::vector<std::string>> proj_dicts(nslots);
    bool any_proj_cand = false;
    if (child_proj != nullptr) {
        proj_bmap.reserve(nslots);
        for (size_t s = 0u; s < nslots; ++s) {
            const uint64_t bk = PackBindingKeyLocal(child_proj->output_bindings[s]);
            auto it = proj_bmap.find(bk);
            if (it != proj_bmap.end()) { blocked_slot[it->second] = 1u; blocked_slot[s] = 1u; }
            else proj_bmap[bk] = s;
            if (child_proj->expressions[s]) {
                if (TryRewriteVarcharCaseToInt32Enum(*child_proj->expressions[s], proj_rewritten[s], proj_dicts[s])) {
                    proj_cand_kind[s] = 1u; any_proj_cand = true;
                } else if (context_or_null != nullptr &&
                           TryFoldCompressedStringCase(*context_or_null, *child_proj->expressions[s], proj_rewritten[s])) {
                    proj_cand_kind[s] = 2u; any_proj_cand = true;
                }
            }
        }
    }

    auto mark_blocked = [&](const Expression &e) -> bool {
        if (!child_proj) return true;
        std::unordered_set<uint64_t> binds; std::unordered_set<idx_t> refs; bool bad = false;
        if (!CollectExprRefsLocal(e, binds, refs, bad, true) || bad) return false;
        for (auto it = binds.begin(); it != binds.end(); ++it) {
            auto sit = proj_bmap.find(*it);
            if (sit != proj_bmap.end() && sit->second < blocked_slot.size()) blocked_slot[sit->second] = 1u;
        }
        for (auto it = refs.begin(); it != refs.end(); ++it) {
            if (*it < blocked_slot.size()) blocked_slot[*it] = 1u;
        }
        return true;
    };
    if (any_proj_cand) {
        for (size_t a = 0u; a < num_aggs; ++a) {
            if (!node.expressions[a] || !mark_blocked(*node.expressions[a])) { blocked_slot.assign(nslots, 1u); break; }
        }
    }

    std::vector<unique_ptr<Expression>> direct_rewritten(num_keys);
    std::vector<int32_t> key_proj_slot(num_keys, -1);
    key_dicts_out.resize(num_keys);
    bool any_direct = false;
    for (size_t k = 0u; k < num_keys; ++k) {
        if (!node.groups[k]) return false;
        const Expression &ke = *node.groups[k];
        if (node.output_types[k].id() == LogicalTypeId::VARCHAR) {
            std::vector<std::string> dvals;
            if (TryRewriteVarcharCaseToInt32Enum(ke, direct_rewritten[k], dvals)) {
                key_dicts_out[k].active = true; key_dicts_out[k].orig_type = node.output_types[k];
                key_dicts_out[k].dict_vals = std::move(dvals); any_direct = true;
                if (any_proj_cand && !mark_blocked(ke)) blocked_slot.assign(nslots, 1u);
                continue;
            }
        }
        if (context_or_null != nullptr && node.output_types[k] == ke.return_type &&
            TryFoldCompressedStringCase(*context_or_null, ke, direct_rewritten[k])) {
            any_direct = true;
            if (any_proj_cand && !mark_blocked(ke)) blocked_slot.assign(nslots, 1u);
            continue;
        }
        if (any_proj_cand) {
            size_t ps = 0u; bool is_bare = false;
            if (ke.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
                const BoundColumnRefExpression &cr = ke.Cast<BoundColumnRefExpression>();
                if (cr.depth == 0) {
                    auto it = proj_bmap.find(PackBindingKeyLocal(cr.binding));
                    if (it != proj_bmap.end() && it->second < nslots) { ps = it->second; is_bare = true; }
                }
            } else if (ke.GetExpressionClass() == ExpressionClass::BOUND_REF) {
                const idx_t idx = ke.Cast<BoundReferenceExpression>().index;
                if (idx < nslots) { ps = static_cast<size_t>(idx); is_bare = true; }
            }
            if (is_bare && proj_rewritten[ps] &&
                child_proj->expressions[ps]->return_type == ke.return_type &&
                ((proj_cand_kind[ps] == 1u && node.output_types[k].id() == LogicalTypeId::VARCHAR) ||
                 (proj_cand_kind[ps] == 2u && node.output_types[k] == ke.return_type))) {
                key_proj_slot[k] = static_cast<int32_t>(ps); continue;
            }
            if (!mark_blocked(ke)) blocked_slot.assign(nslots, 1u);
        }
    }

    std::vector<uint8_t> rewrite_proj_slot(nslots, 0u);
    bool any_proj_rewritten = false;
    for (size_t k = 0u; k < num_keys; ++k) {
        if (key_proj_slot[k] >= 0) {
            const size_t ps = static_cast<size_t>(key_proj_slot[k]);
            if (proj_cand_kind[ps] == 1u) {
                if (blocked_slot[ps] != 0u) key_proj_slot[k] = -1;
                else {
                    rewrite_proj_slot[ps] = 1u; any_proj_rewritten = true;
                    key_dicts_out[k].active = true; key_dicts_out[k].orig_type = node.output_types[k];
                    key_dicts_out[k].dict_vals = proj_dicts[ps];
                }
            } else if (proj_cand_kind[ps] == 2u) {
                rewrite_proj_slot[ps] = 2u; any_proj_rewritten = true;
            }
        }
    }
    for (size_t s = 0u; s < nslots; ++s) {
        if (proj_cand_kind[s] == 2u) { rewrite_proj_slot[s] = 2u; any_proj_rewritten = true; }
    }
    if (!any_direct && !any_proj_rewritten) { key_dicts_out.clear(); return false; }

    rewritten_agg_out = ExecNode();
    rewritten_agg_out.kind = node.kind; rewritten_agg_out.original_type = node.original_type;
    rewritten_agg_out.table_index = node.table_index; rewritten_agg_out.group_index = node.group_index;
    rewritten_agg_out.aggregate_index = node.aggregate_index; rewritten_agg_out.groupings_index = node.groupings_index;
    rewritten_agg_out.has_extended_aggs = node.has_extended_aggs; rewritten_agg_out.has_agg_filters = node.has_agg_filters;
    rewritten_agg_out.has_grouping_sets = node.has_grouping_sets; rewritten_agg_out.grouping_sets = node.grouping_sets;
    rewritten_agg_out.grouping_functions = node.grouping_functions; rewritten_agg_out.extended_agg_specs = node.extended_agg_specs;
    rewritten_agg_out.projection_map = node.projection_map;
    rewritten_agg_out.estimated_cardinality = node.estimated_cardinality; rewritten_agg_out.has_estimated_cardinality = node.has_estimated_cardinality;
    rewritten_agg_out.output_bindings = node.output_bindings; rewritten_agg_out.output_types = node.output_types;

    if (any_proj_rewritten) {
        shared_ptr<ExecNode> np = make_shared_ptr<ExecNode>();
        np->kind = child_proj->kind; np->original_type = child_proj->original_type; np->table_index = child_proj->table_index;
        np->estimated_cardinality = child_proj->estimated_cardinality; np->has_estimated_cardinality = child_proj->has_estimated_cardinality;
        np->children = child_proj->children; np->output_bindings = child_proj->output_bindings; np->output_types = child_proj->output_types;
        np->expressions.reserve(nslots);
        for (size_t s = 0u; s < nslots; ++s) {
            if (rewrite_proj_slot[s] == 1u) {
                np->expressions.push_back(proj_rewritten[s]->Copy());
                np->output_types[s] = LogicalType::INTEGER;
            } else if (rewrite_proj_slot[s] == 2u) {
                np->expressions.push_back(proj_rewritten[s]->Copy());
            } else np->expressions.push_back(child_proj->expressions[s]->Copy());
        }
        rewritten_agg_out.children.push_back(std::move(np));
    } else rewritten_agg_out.children = node.children;

    rewritten_agg_out.groups.reserve(num_keys);
    for (size_t k = 0u; k < num_keys; ++k) {
        if (direct_rewritten[k]) {
            rewritten_agg_out.groups.push_back(std::move(direct_rewritten[k]));
            if (key_dicts_out[k].active) rewritten_agg_out.output_types[k] = LogicalType::INTEGER;
        } else if (key_proj_slot[k] >= 0 && key_dicts_out[k].active) {
            const Expression &ke = *node.groups[k];
            if (ke.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
                const BoundColumnRefExpression &cr = ke.Cast<BoundColumnRefExpression>();
                rewritten_agg_out.groups.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, cr.binding, cr.depth));
            } else {
                rewritten_agg_out.groups.push_back(make_uniq<BoundReferenceExpression>(LogicalType::INTEGER, ke.Cast<BoundReferenceExpression>().index));
            }
            rewritten_agg_out.output_types[k] = LogicalType::INTEGER;
        } else rewritten_agg_out.groups.push_back(node.groups[k]->Copy());
    }
    rewritten_agg_out.expressions.reserve(num_aggs);
    for (size_t a = 0u; a < num_aggs; ++a) rewritten_agg_out.expressions.push_back(node.expressions[a]->Copy());
    return true;
}

// ===========================================================================
// 3. Public Conditional-CASE & Composite COUNT(DISTINCT) AST Matchers
// ===========================================================================

bool TryPeelCondCaseScanChain(const ExecNode &agg_node, std::vector<const ExecNode *> &proj_chain_out,
                              const ExecNode *&extra_filter_out, const ExecNode *&scan_node_out) {
    proj_chain_out.clear(); extra_filter_out = nullptr; scan_node_out = nullptr;
    if (agg_node.groups.empty() || agg_node.children.size() != 1u || !agg_node.children[0]) return false;
    const ExecNode *cur = agg_node.children[0].get();
    while (cur && cur->kind == ExecNodeKind::PROJECTION && proj_chain_out.size() < 2u) {
        if (cur->children.size() != 1u || !cur->children[0] ||
            cur->expressions.size() != cur->output_bindings.size()) return false;
        for (size_t i = 0u; i < cur->expressions.size(); ++i) {
            const unique_ptr<Expression> &pe = cur->expressions[i];
            if (!pe) return false;
            ThrowIfNonBinaryCollation(*pe);
            if (pe->IsVolatile() || pe->HasSubquery() || ExprContainsErrorFunctionLocal(*pe)) return false;
        }
        proj_chain_out.push_back(cur);
        cur = cur->children[0].get();
    }
    if (cur && cur->kind == ExecNodeKind::FILTER && cur->children.size() == 1u && cur->children[0]) {
        extra_filter_out = cur;
        cur = cur->children[0].get();
    }
    if (!cur || cur->kind != ExecNodeKind::SEQ_SCAN || !cur->table_function.function) return false;
    scan_node_out = cur;
    return true;
}

bool TryAnalyzeFusedCondCaseAggPlan(const ExecNode &agg_node,
                                    const std::vector<const ExecNode *> &proj_chain,
                                    const vector<ColumnBinding> &final_bindings,
                                    const std::vector<LogicalType> &final_col_types,
                                    const std::vector<uint8_t> &final_col_is_varchar_store,
                                    FusedCondCaseAggPlan &plan_out) {
    plan_out = FusedCondCaseAggPlan();
    const size_t n_final = final_bindings.size();
    if (final_col_types.size() != n_final || final_col_is_varchar_store.size() != n_final) return false;

    auto make_bmap = [](const vector<ColumnBinding> &b) {
        std::unordered_map<uint64_t, size_t> m; m.reserve(b.size());
        for (size_t i = 0u; i < b.size(); ++i) m[PackBindingKeyLocal(b[i])] = i;
        return m;
    };
    const auto scan_bmap = make_bmap(final_bindings);
    std::vector<std::unordered_map<uint64_t, size_t>> proj_bmaps;
    proj_bmaps.reserve(proj_chain.size());
    for (size_t p = 0u; p < proj_chain.size(); ++p) proj_bmaps.push_back(make_bmap(proj_chain[p]->output_bindings));

    auto try_zero_lit = [](const Expression *ex, bool &is_null) -> bool {
        if (!ex) { is_null = true; return true; }
        if (ex->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
            const Value &v = ex->Cast<BoundConstantExpression>().value;
            if (v.IsNull()) { is_null = true; return true; }
            if (v.type().id() == LogicalTypeId::VARCHAR && StringValue::Get(v).empty()) { is_null = false; return true; }
        }
        return false;
    };
    auto resolve_bare_slot = [](const Expression *ex, const std::unordered_map<uint64_t, size_t> &bm,
                                size_t nc, size_t &out) -> bool {
        if (!ex) return false;
        if (ex->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
            const auto &cr = ex->Cast<BoundColumnRefExpression>();
            if (cr.depth != 0) return false;
            auto it = bm.find(PackBindingKeyLocal(cr.binding));
            if (it == bm.end() || it->second >= nc) return false;
            out = it->second; return true;
        }
        if (ex->GetExpressionClass() == ExpressionClass::BOUND_REF) {
            const idx_t idx = ex->Cast<BoundReferenceExpression>().index;
            if (idx >= nc) return false;
            out = static_cast<size_t>(idx); return true;
        }
        return false;
    };
    auto trace_varchar_store_slot = [&](const Expression *ex, const LogicalType &exp_t, size_t &sslot) -> bool {
        const Expression *ce = ex;
        for (size_t p = 0u; p < proj_chain.size(); ++p) {
            size_t slot = 0u;
            if (!resolve_bare_slot(ce, proj_bmaps[p], proj_chain[p]->expressions.size(), slot)) return false;
            const Expression *pe = proj_chain[p]->expressions[slot].get();
            if (!pe || pe->return_type != exp_t) return false;
            ce = pe;
        }
        return resolve_bare_slot(ce, scan_bmap, n_final, sslot) &&
               final_col_is_varchar_store[sslot] != 0u && final_col_types[sslot] == exp_t;
    };
    auto mark_slots = [](const Expression &expr, const std::unordered_map<uint64_t, size_t> &bm,
                         std::vector<uint8_t> &need) -> bool {
        std::unordered_set<uint64_t> binds; std::unordered_set<idx_t> refs; bool bad = false;
        if (!CollectExprRefsLocal(expr, binds, refs, bad) || bad) return false;
        for (uint64_t bk : binds) { auto it = bm.find(bk); if (it == bm.end() || it->second >= need.size()) return false; need[it->second] = 1u; }
        for (idx_t ri : refs) { if (ri >= need.size()) return false; need[ri] = 1u; }
        return true;
    };

    const size_t num_keys = agg_node.groups.size();
    plan_out.case_specs.resize(num_keys);
    const auto &top_bmap = proj_chain.empty() ? scan_bmap : proj_bmaps[0];
    std::vector<uint8_t> top_needed(proj_chain.empty() ? n_final : proj_chain[0]->expressions.size(), 0u);
    bool any_cand = false;

    for (size_t k = 0u; k < num_keys; ++k) {
        if (!agg_node.groups[k]) return false;
        const Expression &ke = *agg_node.groups[k];
        ThrowIfNonBinaryCollation(ke);
        if (ExprContainsErrorFunctionLocal(ke)) return false;
        bool matched = false;
        if (ke.GetExpressionClass() == ExpressionClass::BOUND_CASE && ke.return_type.id() == LogicalTypeId::VARCHAR) {
            const auto &ce = ke.Cast<BoundCaseExpression>();
            if (ce.case_checks.size() == 1u && ce.case_checks[0].when_expr && ce.case_checks[0].then_expr &&
                !ce.case_checks[0].when_expr->IsVolatile() && !ce.case_checks[0].when_expr->HasSubquery()) {
                size_t vslot = 0u; bool lit_null = false;
                const bool on_then = trace_varchar_store_slot(ce.case_checks[0].then_expr.get(), ce.return_type, vslot) &&
                                     try_zero_lit(ce.else_expr.get(), lit_null);
                const bool on_else = !on_then && try_zero_lit(ce.case_checks[0].then_expr.get(), lit_null) &&
                                     trace_varchar_store_slot(ce.else_expr.get(), ce.return_type, vslot);
                if (on_then || on_else) {
                    plan_out.case_specs[k].active = true; plan_out.case_specs[k].when_expr = ce.case_checks[0].when_expr.get();
                    plan_out.case_specs[k].src_slot = vslot; plan_out.case_specs[k].col_on_then = on_then;
                    plan_out.case_specs[k].lit_is_null = lit_null; matched = true;
                }
            }
        }
        if (matched) { if (!mark_slots(*plan_out.case_specs[k].when_expr, top_bmap, top_needed)) return false; any_cand = true; }
        else if (!mark_slots(ke, top_bmap, top_needed)) return false;
    }
    if (!any_cand) return false;

    for (size_t a = 0u; a < agg_node.expressions.size(); ++a) {
        const unique_ptr<Expression> &ae = agg_node.expressions[a];
        if (!ae || ae->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) return false;
        const auto &agg = ae->Cast<BoundAggregateExpression>();
        for (size_t ci = 0u; ci < agg.children.size(); ++ci) {
            if (agg.children[ci] && !mark_slots(*agg.children[ci], top_bmap, top_needed)) return false;
        }
        if (agg.filter && !mark_slots(*agg.filter, top_bmap, top_needed)) return false;
    }

    plan_out.proj_needed.resize(proj_chain.size());
    plan_out.direct_needed.assign(n_final, 0u);
    auto propagate_needed = [&]() -> bool {
        plan_out.direct_needed.assign(n_final, 0u);
        if (proj_chain.empty()) { plan_out.direct_needed = top_needed; return true; }
        plan_out.proj_needed[0] = top_needed;
        for (size_t p = 1u; p < proj_chain.size(); ++p) plan_out.proj_needed[p].assign(proj_chain[p]->expressions.size(), 0u);
        for (size_t p = 0u; p < proj_chain.size(); ++p) {
            const auto &nbm = (p + 1u < proj_chain.size()) ? proj_bmaps[p + 1u] : scan_bmap;
            auto &nneed = (p + 1u < proj_chain.size()) ? plan_out.proj_needed[p + 1u] : plan_out.direct_needed;
            for (size_t s = 0u; s < proj_chain[p]->expressions.size(); ++s) {
                if (proj_chain[p]->expressions[s]->CanThrow()) plan_out.proj_needed[p][s] = 1u;
                if (plan_out.proj_needed[p][s] && !mark_slots(*proj_chain[p]->expressions[s], nbm, nneed)) return false;
            }
        }
        return true;
    };
    if (!propagate_needed()) return false;

    bool any_fused = false, disabled_any = false;
    for (size_t k = 0u; k < num_keys; ++k) {
        if (!plan_out.case_specs[k].active) continue;
        if (plan_out.direct_needed[plan_out.case_specs[k].src_slot]) {
            plan_out.case_specs[k].active = false;
            if (!mark_slots(*agg_node.groups[k], top_bmap, top_needed)) return false;
            disabled_any = true;
        } else any_fused = true;
    }
    return any_fused && (!disabled_any || propagate_needed());
}

bool TryMatchCompositeCountDistinctAggPlan(const ExecNode &node, bool has_precomputed_input,
                                           CompositeCountDistinctPlan &plan_out) {
    plan_out = CompositeCountDistinctPlan();
    const size_t num_keys = node.groups.size(), num_aggs = node.expressions.size();
    if (node.kind != ExecNodeKind::AGGREGATE || num_aggs == 0u || node.has_grouping_sets ||
        node.has_extended_aggs || node.is_two_stage_gpu_agg || num_keys > TENZZA_AGG_MAX_KEYS ||
        node.output_bindings.size() != num_keys + num_aggs ||
        node.output_types.size() != num_keys + num_aggs) {
        return false;
    }
    if (!has_precomputed_input && (node.children.size() != 1u || !node.children[0])) return false;

    bool any_temporal_group_key = false;
    for (size_t k = 0u; k < num_keys; ++k) {
        if (!node.groups[k]) return false;
        ThrowIfNonBinaryCollation(*node.groups[k]);
        if (!ResolveColumnType(node.groups[k]->return_type).Supported()) return false;
        const LogicalTypeId gid = node.groups[k]->return_type.id();
        if (gid == LogicalTypeId::INTERVAL || gid == LogicalTypeId::TIME_TZ) {
            any_temporal_group_key = true;
        }
    }

    const ExecNode *peeled_proj = nullptr;
    if (!has_precomputed_input && node.children.size() == 1u &&
        IsInspectableProjectionLayer(node.children[0].get())) {
        peeled_proj = node.children[0].get();
    }

    auto is_normalized_interval_group_expr = [&](const Expression &e) -> bool {
        if (e.return_type.id() != LogicalTypeId::INTERVAL) return false;
        size_t hops = 0u, first_slot = 0u;
        const Expression *resolved =
            ResolveThroughPassthroughProjChain(e, peeled_proj, 8u, hops, first_slot);
        return resolved != nullptr && resolved->return_type.id() == LogicalTypeId::INTERVAL &&
               resolved->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION &&
               CanonicalFuncName(resolved->Cast<BoundFunctionExpression>()) == "normalized_interval";
    };
    bool any_unnormalized_temporal_group_key = false;
    if (any_temporal_group_key) {
        for (size_t k = 0u; k < num_keys; ++k) {
            const LogicalTypeId gid = node.groups[k]->return_type.id();
            if ((gid == LogicalTypeId::INTERVAL || gid == LogicalTypeId::TIME_TZ) &&
                !is_normalized_interval_group_expr(*node.groups[k])) {
                any_unnormalized_temporal_group_key = true;
                break;
            }
        }
    }

    auto resolve_struct_ctor = [&](const Expression &e, const Expression *&sexpr, bool &via_p,
                                   size_t &proj_slot_out) -> bool {
        sexpr = nullptr; via_p = false; proj_slot_out = 0u;
        if (e.return_type.id() != LogicalTypeId::STRUCT) return false;
        if (e.GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) { sexpr = &e; return true; }
        if (peeled_proj == nullptr) return false;
        size_t hops = 0u, first_slot = 0u;
        const Expression *resolved =
            ResolveThroughPassthroughProjChain(e, peeled_proj, 1u, hops, first_slot);
        if (hops == 1u && resolved != nullptr &&
            resolved->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION &&
            resolved->return_type == e.return_type) {
            sexpr = resolved;
            via_p = true;
            proj_slot_out = first_slot;
            return true;
        }
        return false;
    };

    size_t row_comp_idx = num_aggs, row_comp_cnt = 0u, row_comp_proj_slot = 0u;
    std::vector<const Expression *> row_comp_fields;
    const Expression *row_comp_child_expr = nullptr;
    const Expression *row_comp_filter = nullptr;
    bool row_comp_via_proj = false;

    std::vector<size_t> temp_comp_indices;
    std::vector<uint8_t> is_temp_comp(num_aggs, 0u);
    std::vector<const Expression *> temp_first_fields;
    const Expression *temp_first_child_expr = nullptr;
    const Expression *temp_first_filter = nullptr;
    bool temp_first_via_proj = false;
    bool temp_first_eval_struct = false;
    bool any_unnorm_temp_struct_distinct = false;

    for (size_t a = 0u; a < num_aggs; ++a) {
        if (!node.expressions[a] || node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) return false;
        const auto &agg = node.expressions[a]->Cast<BoundAggregateExpression>();
        ThrowIfNonBinaryCollation(agg);
        if (agg.order_bys && !agg.order_bys->orders.empty()) return false;
        const std::string lname = CanonicalFuncName(agg);
        if (lname == "count" && agg.IsDistinct() && agg.children.size() == 1u && agg.children[0]) {
            const Expression *sexpr = nullptr; bool vp = false; size_t ps = 0u;
            std::vector<const Expression *> flds;
            const bool matched_row =
                resolve_struct_ctor(*agg.children[0], sexpr, vp, ps) &&
                TryMatchRowStructPackPlanner(*sexpr, flds);
            if (matched_row) {
                ++row_comp_cnt;
                row_comp_idx = a;
                row_comp_proj_slot = ps;
                row_comp_fields = flds;
                row_comp_child_expr = agg.children[0].get();
                row_comp_filter = agg.filter.get();
                row_comp_via_proj = vp;
            }
            const LogicalType &child_t = agg.children[0]->return_type;
            if (child_t.id() == LogicalTypeId::STRUCT && HasTemporalKeyLeafLocal(child_t)) {
                if (IsNormalizableTemporalStructType(child_t) &&
                    agg.return_type.id() == LogicalTypeId::BIGINT) {
                    if (temp_comp_indices.empty()) {
                        temp_first_fields = std::move(flds);
                        temp_first_child_expr = agg.children[0].get();
                        temp_first_filter = agg.filter.get();
                        temp_first_via_proj = matched_row && vp;
                        temp_first_eval_struct = !matched_row;
                    }
                    temp_comp_indices.push_back(a);
                    is_temp_comp[a] = 1u;
                } else {
                    any_unnorm_temp_struct_distinct = true;
                }
            }
        }
    }

    size_t comp_idx = num_aggs, comp_proj_slot = 0u;
    std::vector<const Expression *> comp_fields;
    const Expression *comp_child_expr = nullptr;
    const Expression *comp_filter = nullptr;
    bool comp_via_proj = false;
    bool comp_eval_struct = false;
    bool single_row_modes_allowed = false;
    if (temp_comp_indices.empty()) {
        if (any_unnorm_temp_struct_distinct || row_comp_cnt != 1u ||
            row_comp_fields.size() < 2u ||
            node.expressions[row_comp_idx]->return_type.id() != LogicalTypeId::BIGINT) {
            return false;
        }
        single_row_modes_allowed = true;
        comp_idx = row_comp_idx;
        comp_proj_slot = row_comp_proj_slot;
        comp_fields = std::move(row_comp_fields);
        comp_child_expr = row_comp_child_expr;
        comp_filter = row_comp_filter;
        comp_via_proj = row_comp_via_proj;
        comp_eval_struct = false;
    } else {
        if (any_unnorm_temp_struct_distinct) return false;
        if (temp_comp_indices.size() == 1u && row_comp_cnt == 1u && !temp_first_eval_struct) {
            single_row_modes_allowed = true;
            comp_idx = row_comp_idx;
            comp_proj_slot = row_comp_proj_slot;
            comp_fields = std::move(row_comp_fields);
            comp_child_expr = row_comp_child_expr;
            comp_filter = row_comp_filter;
            comp_via_proj = row_comp_via_proj;
            comp_eval_struct = false;
        } else {
            single_row_modes_allowed = false;
            comp_idx = temp_comp_indices[0];
            comp_proj_slot = 0u;
            comp_child_expr = temp_first_child_expr;
            comp_filter = temp_first_filter;
            comp_via_proj = (temp_comp_indices.size() == 1u) && temp_first_via_proj;
            comp_eval_struct =
                (temp_comp_indices.size() > 1u) || temp_first_eval_struct || temp_first_via_proj;
            if (!comp_eval_struct) {
                comp_fields = std::move(temp_first_fields);
            } else {
                comp_fields.clear();
            }
        }
    }
    const size_t M = comp_fields.size();

    bool skip_comp_proj_slot = false;
    if (single_row_modes_allowed && comp_via_proj && peeled_proj != nullptr) {
        std::unordered_set<uint64_t> used_binds;
        std::unordered_set<idx_t> used_refs;
        bool bad_ref = false;
        for (size_t k = 0u; k < num_keys; ++k) {
            (void)CollectExprRefsLocal(*node.groups[k], used_binds, used_refs, bad_ref);
        }
        if (comp_filter != nullptr) {
            (void)CollectExprRefsLocal(*comp_filter, used_binds, used_refs, bad_ref);
        }
        for (size_t a = 0u; a < num_aggs; ++a) {
            if (a == comp_idx) continue;
            const auto &agg = node.expressions[a]->Cast<BoundAggregateExpression>();
            for (size_t c = 0u; c < agg.children.size(); ++c) {
                if (agg.children[c]) {
                    (void)CollectExprRefsLocal(*agg.children[c], used_binds, used_refs, bad_ref);
                }
            }
            if (agg.filter) {
                (void)CollectExprRefsLocal(*agg.filter, used_binds, used_refs, bad_ref);
            }
        }
        const uint64_t comp_bkey = PackBindingKeyLocal(peeled_proj->output_bindings[comp_proj_slot]);
        skip_comp_proj_slot =
            !bad_ref && used_binds.count(comp_bkey) == 0u &&
            used_refs.count(static_cast<idx_t>(comp_proj_slot)) == 0u;
    }

    // Precompute active-row compaction demand BEFORE any branch moves `comp_fields`.
    bool requires_active_rows_direct = false;
    for (size_t i = 0u; !requires_active_rows_direct && i < comp_fields.size(); ++i) {
        if (comp_fields[i] && condition_policy::NeedsActiveRows(*comp_fields[i])) {
            requires_active_rows_direct = true;
        }
    }
    if (!requires_active_rows_direct && comp_child_expr != nullptr &&
        condition_policy::NeedsActiveRows(*comp_child_expr)) {
        requires_active_rows_direct = true;
    }
    for (size_t k = 0u; !requires_active_rows_direct && k < num_keys; ++k) {
        if (node.groups[k] && condition_policy::NeedsActiveRows(*node.groups[k])) {
            requires_active_rows_direct = true;
        }
    }
    if (!requires_active_rows_direct && comp_filter != nullptr &&
        condition_policy::NeedsActiveRows(*comp_filter)) {
        requires_active_rows_direct = true;
    }
    for (size_t a = 0u; !requires_active_rows_direct && a < num_aggs; ++a) {
        const auto &agg = node.expressions[a]->Cast<BoundAggregateExpression>();
        for (size_t c = 0u; !requires_active_rows_direct && c < agg.children.size(); ++c) {
            if (agg.children[c] && condition_policy::NeedsActiveRows(*agg.children[c])) {
                requires_active_rows_direct = true;
            }
        }
        if (!requires_active_rows_direct && agg.filter &&
            condition_policy::NeedsActiveRows(*agg.filter)) {
            requires_active_rows_direct = true;
        }
    }
    bool requires_active_rows_peeled = requires_active_rows_direct;
    if (!requires_active_rows_peeled && single_row_modes_allowed && comp_via_proj &&
        peeled_proj != nullptr) {
        for (size_t s = 0u; s < peeled_proj->expressions.size(); ++s) {
            if (skip_comp_proj_slot && s == comp_proj_slot) continue;
            if (peeled_proj->expressions[s] &&
                condition_policy::NeedsActiveRows(*peeled_proj->expressions[s])) {
                requires_active_rows_peeled = true;
                break;
            }
        }
    }

    std::vector<uint8_t> agg_zero_on_empty(num_aggs, 0u);
    for (size_t a = 0u; a < num_aggs; ++a) {
        if (a == comp_idx || is_temp_comp[a] != 0u) {
            agg_zero_on_empty[a] = 1u;
            continue;
        }
        const std::string lname =
            CanonicalFuncName(node.expressions[a]->Cast<BoundAggregateExpression>());
        if (lname == "count" || lname == "count_star") {
            agg_zero_on_empty[a] = 1u;
        }
    }

    bool any_temporal_comp_field = !temp_comp_indices.empty();
    bool all_comp_fields_gpu_norm = !any_unnorm_temp_struct_distinct;
    for (size_t i = 0u; i < M; ++i) {
        if (HasTemporalKeyLeafLocal(comp_fields[i]->return_type)) {
            any_temporal_comp_field = true;
        }
        if (!CanGpuNormalizeTemporalTypeLocal(comp_fields[i]->return_type)) {
            all_comp_fields_gpu_norm = false;
        }
    }

    // Mode 1: Ungrouped single COUNT(DISTINCT row/struct_pack(...)) [FILTER (...)]
    if (single_row_modes_allowed && !comp_eval_struct && num_keys == 0u && num_aggs == 1u) {
        if (M > TENZZA_AGG_MAX_KEYS) return false;
        plan_out.mode = CompositeCountDistinctMode::UngroupedSingleStage;
        plan_out.peeled_proj = comp_via_proj ? peeled_proj : nullptr;
        plan_out.comp_idx = comp_idx;
        plan_out.comp_proj_slot = comp_proj_slot;
        plan_out.skip_comp_proj_slot = skip_comp_proj_slot;
        plan_out.comp_fields = std::move(comp_fields);
        plan_out.comp_filter = comp_filter;
        plan_out.comp_via_proj = comp_via_proj;
        plan_out.eval_struct_expr = false;
        plan_out.requires_active_rows =
            comp_via_proj ? requires_active_rows_peeled : requires_active_rows_direct;
        plan_out.has_temporal_group_key = false;
        plan_out.has_temporal_comp_field = any_temporal_comp_field;
        plan_out.requires_key_normalization = any_temporal_comp_field;
        plan_out.agg_zero_on_empty = std::move(agg_zero_on_empty);
        return true;
    }

    // Mode 2: Statically bit-packable 2-field key with explicit null bits in a single pass
    // (supports arbitrary single-shot siblings including float SUM, AVG, STDDEV, FILTER).
    if (single_row_modes_allowed && temp_comp_indices.empty() && !comp_eval_struct &&
        !comp_via_proj && M == 2u && !any_temporal_group_key) {
        const uint8_t b0 = GetStaticTwoFieldPackBitsLocal(comp_fields[0]->return_type);
        const uint8_t b1 = GetStaticTwoFieldPackBitsLocal(comp_fields[1]->return_type);
        if (b0 > 0u && b1 > 0u &&
            static_cast<uint32_t>(b0) + 1u + static_cast<uint32_t>(b1) + 1u <= 64u) {
            bool all_sibs_ok = true;
            for (size_t a = 0u; all_sibs_ok && a < num_aggs; ++a) {
                if (a == comp_idx) continue;
                const auto &agg = node.expressions[a]->Cast<BoundAggregateExpression>();
                if (!IsSiblingAggSingleShotCompatibleLocal(agg)) all_sibs_ok = false;
            }
            if (all_sibs_ok) {
                plan_out.mode = CompositeCountDistinctMode::PackedTwoFieldSinglePass;
                plan_out.peeled_proj = nullptr;
                plan_out.comp_idx = comp_idx;
                plan_out.comp_proj_slot = 0u;
                plan_out.skip_comp_proj_slot = false;
                plan_out.comp_fields = std::move(comp_fields);
                plan_out.comp_filter = comp_filter;
                plan_out.comp_via_proj = false;
                plan_out.eval_struct_expr = false;
                plan_out.requires_active_rows = requires_active_rows_direct;
                plan_out.has_temporal_group_key = false;
                plan_out.has_temporal_comp_field = false;
                plan_out.requires_key_normalization = false;
                plan_out.pack_bits0 = b0;
                plan_out.pack_bits1 = b1;
                plan_out.pack_with_null_bits = true;
                plan_out.agg_zero_on_empty = std::move(agg_zero_on_empty);
                return true;
            }
        }
    }

    // Mode 3: GPU-only normalized dense rank-ID single-pass for composite COUNT(DISTINCT)
    // containing temporal (INTERVAL / TIME_TZ) leaves (scalar or nested STRUCT fields),
    // supporting one or more temporal COUNT(DISTINCT STRUCT) operands alongside ordinary
    // single-shot siblings (including non-temporal COUNT(DISTINCT STRUCT) and float SUM),
    // keeping original row order for floating-point siblings, normalizing temporal group
    // keys (restoring original representatives via rep row IDs if projected), and avoiding
    // CPU CreateSortKeyWithValidity host downloads in abi/nested_column_bridge.cpp.
    if (any_temporal_comp_field && all_comp_fields_gpu_norm && !temp_comp_indices.empty()) {
        bool all_sibs_ok = true;
        size_t single_shot_agg_slots = num_aggs;
        for (size_t a = 0u; all_sibs_ok && a < num_aggs; ++a) {
            if (is_temp_comp[a] != 0u) continue;
            const auto &agg = node.expressions[a]->Cast<BoundAggregateExpression>();
            if (!IsSiblingAggSingleShotCompatibleLocal(agg)) {
                all_sibs_ok = false;
                break;
            }
            if (CanonicalFuncName(agg) == "avg" && !agg.children.empty() && agg.children[0]) {
                const LogicalTypeId cid = agg.children[0]->return_type.id();
                if (cid == LogicalTypeId::DECIMAL || cid == LogicalTypeId::SMALLINT) {
                    ++single_shot_agg_slots;
                }
            }
        }
        if (all_sibs_ok &&
            (!any_temporal_group_key ||
             single_shot_agg_slots <= static_cast<size_t>(TENZZA_AGG_MAX_AGGS))) {
            const bool use_struct_eval =
                comp_eval_struct || comp_via_proj || (temp_comp_indices.size() > 1u);
            plan_out.mode = CompositeCountDistinctMode::NormalizedDenseIdSinglePass;
            plan_out.peeled_proj = nullptr;
            plan_out.comp_idx = temp_comp_indices[0];
            plan_out.comp_proj_slot = 0u;
            plan_out.skip_comp_proj_slot = false;
            if (!use_struct_eval) {
                plan_out.comp_fields = std::move(comp_fields);
            } else {
                plan_out.comp_fields.clear();
            }
            plan_out.normalized_comp_indices = std::move(temp_comp_indices);
            plan_out.comp_filter = comp_filter;
            plan_out.comp_via_proj = comp_via_proj;
            plan_out.eval_struct_expr = use_struct_eval;
            plan_out.requires_active_rows = requires_active_rows_direct;
            plan_out.has_temporal_group_key = any_temporal_group_key;
            plan_out.has_temporal_comp_field = true;
            plan_out.requires_key_normalization = true;
            plan_out.agg_zero_on_empty = std::move(agg_zero_on_empty);
            return true;
        }
    }

    // Mode 4: Exact two-stage rollup for grouped / multi-agg composite COUNT(DISTINCT)
    // with strictly order- and overflow-invariant decomposable siblings (no comp_filter).
    if (!single_row_modes_allowed || comp_eval_struct || comp_filter != nullptr ||
        num_keys + M > TENZZA_AGG_MAX_KEYS || num_aggs > TENZZA_AGG_MAX_AGGS) {
        return false;
    }
    std::vector<CompositeSiblingAggSpec> sibs(num_aggs);
    for (size_t a = 0u; a < num_aggs; ++a) {
        if (a == comp_idx) continue;
        const auto &agg = node.expressions[a]->Cast<BoundAggregateExpression>();
        if (!TryBuildTwoStageSiblingSpecLocal(agg, sibs[a])) return false;
    }

    plan_out.mode = CompositeCountDistinctMode::TwoStageRollup;
    plan_out.peeled_proj = comp_via_proj ? peeled_proj : nullptr;
    plan_out.comp_idx = comp_idx;
    plan_out.comp_proj_slot = comp_proj_slot;
    plan_out.skip_comp_proj_slot = skip_comp_proj_slot;
    plan_out.comp_fields = std::move(comp_fields);
    plan_out.comp_filter = nullptr;
    plan_out.comp_via_proj = comp_via_proj;
    plan_out.eval_struct_expr = false;
    plan_out.requires_active_rows =
        comp_via_proj ? requires_active_rows_peeled : requires_active_rows_direct;
    plan_out.has_temporal_group_key = any_temporal_group_key;
    plan_out.has_temporal_comp_field = any_temporal_comp_field;
    plan_out.requires_key_normalization =
        any_temporal_comp_field || any_unnormalized_temporal_group_key;
    plan_out.agg_zero_on_empty = std::move(agg_zero_on_empty);
    plan_out.sibling_specs = std::move(sibs);
    return true;
}

std::shared_ptr<PrebuiltCompositeCountDistinctPlan>
BuildPrebuiltCompositeCountDistinctPlan(const ExecNode &node) {
    if (node.kind != ExecNodeKind::AGGREGATE || node.has_grouping_sets ||
        node.has_extended_aggs || node.is_two_stage_gpu_agg || node.expressions.empty()) {
        return nullptr;
    }
    std::shared_ptr<CompositeCountDistinctPlan> direct(new CompositeCountDistinctPlan());
    if (!TryMatchCompositeCountDistinctAggPlan(node, false, *direct)) {
        return nullptr;
    }
    std::shared_ptr<CompositeCountDistinctPlan> precomp;
    if (!direct->comp_via_proj ||
        direct->mode == CompositeCountDistinctMode::NormalizedDenseIdSinglePass) {
        precomp = direct;
    } else {
        precomp.reset(new CompositeCountDistinctPlan());
        if (!TryMatchCompositeCountDistinctAggPlan(node, true, *precomp)) {
            precomp.reset();
        }
    }
    std::shared_ptr<PrebuiltCompositeCountDistinctPlan> bundle(
        new PrebuiltCompositeCountDistinctPlan());
    bundle->direct = std::move(direct);
    if (precomp) bundle->precomputed = std::move(precomp);
    const bool needs_ext_ordinary =
        (!node.has_grouping_sets && NodeHasM4GeneralAggregates(node)) ||
        node.has_extended_aggs || node.has_grouping_sets ||
        NeedsCustomDistinctAggExec(node) ||
        node.groups.size() > static_cast<size_t>(TENZZA_AGG_MAX_KEYS);
    bundle->ordinary_dispatch =
        needs_ext_ordinary ? AggDispatchKind::ExtendedOrGroupingSets
                           : AggDispatchKind::StandardAgg;
    return bundle;
}

std::shared_ptr<PrebuiltCompositeCountDistinctPlan>
BuildMandatoryCompositeCountDistinctPlan(const ExecNode &node) {
    if (node.kind != ExecNodeKind::AGGREGATE || node.has_grouping_sets ||
        node.has_extended_aggs || node.is_two_stage_gpu_agg ||
        node.expressions.empty() || NodeHasM4GeneralAggregates(node)) {
        return nullptr;
    }
    auto bundle = BuildPrebuiltCompositeCountDistinctPlan(node);
    if (!bundle || !bundle->direct) return nullptr;
    return bundle->direct->requires_key_normalization ? bundle : nullptr;
}

bool IsForcedVariantCompatibleWithMandatoryComposite(
    const ExecNode &node, const CompositeCountDistinctPlan &plan, ExecutionTier tier,
    const std::string &forced_variant, std::string *ineligible_reason_out) {
    if (forced_variant.empty()) return true;
    auto reject = [&](const std::string &detail) -> bool {
        if (ineligible_reason_out != nullptr) {
            *ineligible_reason_out =
                "INELIGIBLE_FORCED_VARIANT: '" + forced_variant + "' " + detail;
        }
        return false;
    };
    if (!plan.requires_key_normalization) {
        return reject("cannot run optional composite distinct rewrite under forced variant");
    }
    const bool is_agg_variant = (forced_variant.compare(0u, 4u, "agg.") == 0);
    const bool is_star_zeromat = (forced_variant == "join.partitioned_zeromat");
    const bool is_short_key128 = (forced_variant == "str.short_key128");
    if (!is_agg_variant && !is_star_zeromat && !is_short_key128) {
        return true;
    }
    if (is_star_zeromat) {
        return reject("is incompatible with mandatory temporal composite key normalization");
    }
    const bool is_tier1 = (tier == ExecutionTier::Tier1Base);
    const size_t num_keys = node.groups.size();
    if (is_short_key128) {
        if (!is_tier1 && plan.mode == CompositeCountDistinctMode::NormalizedDenseIdSinglePass &&
            !plan.has_temporal_group_key && num_keys == 1u && node.groups[0] &&
            node.groups[0]->return_type.id() == LogicalTypeId::VARCHAR) {
            return true;
        }
        return reject("is incompatible with mandatory temporal composite key normalization");
    }

    if (plan.mode == CompositeCountDistinctMode::NormalizedDenseIdSinglePass) {
        if (forced_variant == "agg.a4_global_hash") {
            return (num_keys > 0u || is_tier1)
                       ? true
                       : reject("requires grouped aggregation under Tier2Spec");
        }
        if (forced_variant == "agg.a5_radix_partitioned" || forced_variant == "agg.l2_radix") {
            return (num_keys > 0u) ? true : reject("requires grouped aggregation");
        }
        if (forced_variant == "agg.a1_smem_direct" || forced_variant == "agg.a2_smem_spill" ||
            forced_variant == "agg.a6_sort_radix257" || forced_variant == "agg.a7_bloom_topk" ||
            forced_variant == "agg.a8_unordered_limit") {
            return (!is_tier1 && num_keys > 0u)
                       ? true
                       : reject("is incompatible with mandatory temporal composite key normalization");
        }
        if (forced_variant == "agg.a0_tree_rle") {
            return (!is_tier1 && num_keys == 0u)
                       ? true
                       : reject("requires ungrouped aggregation under Tier2Spec");
        }
        return reject("is incompatible with mandatory temporal composite key normalization");
    }
    if (plan.mode == CompositeCountDistinctMode::TwoStageRollup) {
        if (forced_variant == "agg.a4_global_hash") {
            return (num_keys > 0u || is_tier1)
                       ? true
                       : reject("requires grouped aggregation under Tier2Spec");
        }
        if (forced_variant == "agg.a5_radix_partitioned" || forced_variant == "agg.l2_radix") {
            return (num_keys > 0u) ? true : reject("requires grouped aggregation");
        }
        return reject("is incompatible with mandatory temporal composite key normalization");
    }
    if (plan.mode == CompositeCountDistinctMode::UngroupedSingleStage) {
        if (forced_variant == "agg.a4_global_hash") {
            return is_tier1 ? true : reject("requires grouped aggregation under Tier2Spec");
        }
        return reject("is incompatible with mandatory temporal composite key normalization");
    }
    return reject("is incompatible with mandatory temporal composite key normalization");
}

// ===========================================================================
// 4. Public Plan-Time Expression Validators
// ===========================================================================

bool IsSplitPartCoalescePattern(const Expression &expr, const Expression **src_out,
                                const Expression **delim_out, const Expression **idx_out) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_OPERATOR ||
        expr.GetExpressionType() != ExpressionType::OPERATOR_COALESCE ||
        expr.return_type.id() != LogicalTypeId::VARCHAR) return false;
    const BoundOperatorExpression &op = expr.Cast<BoundOperatorExpression>();
    if (op.children.size() != 2u || !op.children[0] || !op.children[1] ||
        op.children[1]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) return false;
    const BoundConstantExpression &c1 = op.children[1]->Cast<BoundConstantExpression>();
    if (c1.value.IsNull() || c1.return_type.id() != LogicalTypeId::VARCHAR ||
        !StringValue::Get(c1.value).empty() ||
        op.children[0]->GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) return false;
    const BoundFunctionExpression &ex = op.children[0]->Cast<BoundFunctionExpression>();
    const std::string en = CanonicalFuncName(ex);
    if ((en != "array_extract" && en != "list_extract") || ex.children.size() != 2u ||
        !ex.children[0] || !ex.children[1] || ex.return_type.id() != LogicalTypeId::VARCHAR ||
        !ex.children[1]->return_type.IsIntegral() ||
        ex.children[0]->GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) return false;
    const BoundFunctionExpression &sp = ex.children[0]->Cast<BoundFunctionExpression>();
    const std::string sn = CanonicalFuncName(sp);
    if ((sn != "string_split" && sn != "str_split" && sn != "string_to_array" && sn != "split") ||
        sp.children.size() != 2u || !sp.children[0] || !sp.children[1] ||
        sp.children[0]->return_type.id() != LogicalTypeId::VARCHAR ||
        sp.children[1]->return_type.id() != LogicalTypeId::VARCHAR) return false;
    if (src_out) *src_out = sp.children[0].get();
    if (delim_out) *delim_out = sp.children[1].get();
    if (idx_out) *idx_out = ex.children[1].get();
    return true;
}

bool ValidateExtendedStrftimeFormat(const std::string &fmt, std::string &fail_reason) {
    if (fmt.size() > 256u) { fail_reason = "UNSUPPORTED_STRFTIME: format string exceeds 256 bytes"; return false; }
    for (size_t i = 0u; i < fmt.size(); ++i) {
        if (fmt[i] != '%') continue;
        if (i + 1u >= fmt.size()) { fail_reason = "UNSUPPORTED_STRFTIME: trailing bare '%' specifier"; return false; }
        const char sp = fmt[++i];
        if (sp == '-') {
            if (i + 1u >= fmt.size() || !fmt[i + 1u] || !std::strchr("dmyHIMSj", fmt[++i])) {
                fail_reason = "UNSUPPORTED_STRFTIME: unsupported '%-' specifier"; return false;
            }
        } else if (!sp || !std::strchr("YmdHMSjwuVaAbhBGgfnWUyIpcxXTzZ%", sp)) {
            fail_reason = std::string("UNSUPPORTED_STRFTIME: unsupported '%") + sp + "'"; return false;
        }
    }
    return true;
}

bool ValidateExtendedRegexpPatternAndOptions(const std::string &pat, const std::string &opts,
                                             std::string &fail_reason) {
    for (size_t i = 0u; i < opts.size(); ++i) {
        if (!std::strchr("icsp", opts[i])) {
            fail_reason = std::string("UNSUPPORTED_REGEXP: unsupported option flag '") + opts[i] + "'"; return false;
        }
    }
    bool in_cls = false;
    for (size_t i = 0u; i < pat.size(); ++i) {
        const char c = pat[i];
        if (c == '\\') {
            if (i + 1u >= pat.size()) { fail_reason = "UNSUPPORTED_REGEXP: trailing backslash in pattern"; return false; }
            const char nx = pat[++i];
            if (!in_cls && nx >= '1' && nx <= '9') { fail_reason = "UNSUPPORTED_REGEXP: backreferences are unsupported on GPU"; return false; }
            if (nx == 'p' || nx == 'P') { fail_reason = "UNSUPPORTED_REGEXP: Unicode property classes are unsupported on GPU"; return false; }
        } else if (in_cls) { if (c == ']') in_cls = false; }
        else if (c == '[') {
            in_cls = true;
            if (i + 1u < pat.size() && pat[i + 1u] == '^') ++i;
            if (i + 1u < pat.size() && pat[i + 1u] == ']') ++i;
        } else if (c == '(' && i + 1u < pat.size() && pat[i + 1u] == '?' && !(i + 2u < pat.size() && pat[i + 2u] == ':')) {
            fail_reason = "UNSUPPORTED_REGEXP: lookarounds and inline flags are unsupported on GPU"; return false;
        }
    }
    return true;
}

bool IsSupportedConstantIntervalExpr(const Expression &expr) {
    if (expr.return_type.id() != LogicalTypeId::INTERVAL) return false;
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) return true;
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_CAST) {
        const BoundCastExpression &ce = expr.Cast<BoundCastExpression>();
        if (!ce.try_cast && ce.child) {
            if (ce.child->return_type.id() == LogicalTypeId::INTERVAL) return IsSupportedConstantIntervalExpr(*ce.child);
            if (ce.child->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT && ce.child->return_type.id() == LogicalTypeId::VARCHAR) {
                const BoundConstantExpression &c = ce.child->Cast<BoundConstantExpression>();
                interval_t iv; return c.value.IsNull() || Interval::FromString(StringValue::Get(c.value), iv);
            }
        }
        return false;
    }
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
        const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
        int64_t dummy = 0LL;
        if (fn.children.size() == 1u && fn.children[0] && TryExtractConstIntervalInt64Local(*fn.children[0], dummy)) {
            const std::string n = CanonicalFuncName(fn);
            static const char *const kU[] = {
                "to_months", "to_quarters", "to_years", "to_decades", "to_centuries", "to_millennia",
                "to_days", "to_weeks", "to_hours", "to_minutes", "to_seconds", "to_microseconds"};
            for (size_t i = 0u; i < sizeof(kU) / sizeof(kU[0]); ++i) if (n == kU[i]) return true;
        }
    }
    return false;
}

bool ExtractRegexpReplaceConstArgs(ClientContext *client_opt, const BoundFunctionExpression &fn,
                                   bool throw_nb, std::string &pat, std::string &rew,
                                   std::string &opts, bool &null_res) {
    if (CanonicalFuncName(fn) != "regexp_replace" || (fn.children.size() != 3u && fn.children.size() != 4u) ||
        fn.return_type.id() != LogicalTypeId::VARCHAR) return false;
    if (throw_nb) ThrowIfNonBinaryCollationInType(fn.return_type);
    else if (!StringType::GetCollation(fn.return_type).empty()) return false;
    opts.clear(); null_res = false;
    for (size_t i = 0u; i < fn.children.size(); ++i) {
        if (!fn.children[i] || fn.children[i]->return_type.id() != LogicalTypeId::VARCHAR) return false;
        if (throw_nb) ThrowIfNonBinaryCollationInType(fn.children[i]->return_type);
        else if (!StringType::GetCollation(fn.children[i]->return_type).empty()) return false;
        if (i == 0u) continue;
        bool n = false; std::string &v = (i == 1u) ? pat : ((i == 2u) ? rew : opts);
        if (!TryExtractConstVarcharPlanner(client_opt, *fn.children[i], n, v)) return false;
        null_res = null_res || n;
    }
    return true;
}

bool PlanLiteralRegexpReplace(const BoundFunctionExpression &fn, std::string &pat,
                              std::string &rew, uint8_t &mode, bool &nr) {
    std::string opts;
    return ExtractRegexpReplaceConstArgs(nullptr, fn, false, pat, rew, opts, nr) &&
           ParseLiteralRegexpReplace(pat, rew, opts, mode);
}

bool PlanGeneralRegexpReplace(const BoundFunctionExpression &fn, std::string &pat,
                              std::string &rew, std::string &opts, bool &nr) {
    std::string err;
    return ExtractRegexpReplaceConstArgs(nullptr, fn, false, pat, rew, opts, nr) &&
           (nr || ValidateGeneralRegexpReplace(pat, rew, opts, err));
}

bool CanEvalLiteralRegexpReplace(const BoundFunctionExpression &fn) {
    std::string p, r, o; uint8_t m = 0u; bool nr = false;
    return PlanLiteralRegexpReplace(fn, p, r, m, nr) || PlanGeneralRegexpReplace(fn, p, r, o, nr);
}

// ============================================================================
// 5. Pure Static Constant & Direct-Predicate AST Extractors (ZT-02)
// ============================================================================

namespace {

inline bool IsNarrowIntegralConstType(LogicalTypeId id) {
    return id == LogicalTypeId::TINYINT || id == LogicalTypeId::SMALLINT ||
           id == LogicalTypeId::INTEGER || id == LogicalTypeId::BIGINT ||
           id == LogicalTypeId::UTINYINT || id == LogicalTypeId::USMALLINT ||
           id == LogicalTypeId::UINTEGER || id == LogicalTypeId::UBIGINT;
}

bool ExtractInt64FromValue(const Value &v, bool &is_null, int64_t &out_val) {
    if (v.IsNull()) {
        is_null = true;
        out_val = 0LL;
        return true;
    }
    is_null = false;
    switch (v.type().id()) {
    case LogicalTypeId::TINYINT:  out_val = TinyIntValue::Get(v); return true;
    case LogicalTypeId::SMALLINT: out_val = SmallIntValue::Get(v); return true;
    case LogicalTypeId::INTEGER:  out_val = IntegerValue::Get(v); return true;
    case LogicalTypeId::BIGINT:   out_val = BigIntValue::Get(v); return true;
    case LogicalTypeId::UTINYINT: out_val = UTinyIntValue::Get(v); return true;
    case LogicalTypeId::USMALLINT: out_val = USmallIntValue::Get(v); return true;
    case LogicalTypeId::UINTEGER: out_val = UIntegerValue::Get(v); return true;
    case LogicalTypeId::UBIGINT: {
        const uint64_t u = UBigIntValue::Get(v);
        if (u > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
            return false;
        }
        out_val = static_cast<int64_t>(u);
        return true;
    }
    default: return false;
    }
}

bool PatternBytesHaveNonAscii(const std::vector<uint8_t> &bytes) {
    for (size_t i = 0u; i < bytes.size(); ++i) {
        if (bytes[i] >= 0x80u) {
            return true;
        }
    }
    return false;
}

bool InvertDirectStringPredOpKind(LoweredStringOp &op) {
    switch (op.op_kind) {
    case TENZZA_STR_OP_EQ: op.op_kind = TENZZA_STR_OP_NEQ; op.like_desc.negated = 1u; return true;
    case TENZZA_STR_OP_NEQ: op.op_kind = TENZZA_STR_OP_EQ; op.like_desc.negated = 0u; return true;
    case TENZZA_STR_OP_LT: op.op_kind = TENZZA_STR_OP_GE; return true;
    case TENZZA_STR_OP_LE: op.op_kind = TENZZA_STR_OP_GT; return true;
    case TENZZA_STR_OP_GT: op.op_kind = TENZZA_STR_OP_LE; return true;
    case TENZZA_STR_OP_GE: op.op_kind = TENZZA_STR_OP_LT; return true;
    case TENZZA_STR_OP_CONTAINS:
    case TENZZA_STR_OP_PREFIX:
    case TENZZA_STR_OP_SUFFIX:
    case TENZZA_STR_OP_LIKE_MULTI_PERCENT:
        op.like_desc.negated = (op.like_desc.negated != 0u) ? 0u : 1u;
        return true;
    default:
        return false;
    }
}

} // namespace

bool ExtractConstInt64Value(const Expression &expr, bool &is_null, int64_t &out_val,
                            ClientContext *client_opt) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_CAST) {
        const BoundCastExpression &ce = expr.Cast<BoundCastExpression>();
        if (ce.child && !ce.try_cast && IsNarrowIntegralConstType(ce.return_type.id())) {
            if (ce.child->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT &&
                ce.child->Cast<BoundConstantExpression>().value.IsNull()) {
                is_null = true;
                out_val = 0LL;
                return true;
            }
            if (IsLosslessWideningCastType(ce.child->return_type, ce.return_type, true) &&
                ExtractConstInt64Value(*ce.child, is_null, out_val, client_opt)) {
                return true;
            }
        }
    }
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
        return ExtractInt64FromValue(expr.Cast<BoundConstantExpression>().value, is_null, out_val);
    }
    if (client_opt != nullptr && expr.IsFoldable() && expr.IsScalar() && !expr.IsVolatile() &&
        !expr.HasParameter() && !expr.HasSubquery() && !ExprHasRuntimeRefLocal(expr) &&
        !ExprContainsErrorFunctionLocal(expr)) {
        Value v;
        if (ExpressionExecutor::TryEvaluateScalar(*client_opt, expr, v)) {
            return ExtractInt64FromValue(v, is_null, out_val);
        }
    }
    return false;
}

bool ExtractConstVarcharValue(const Expression &expr, bool &is_null, std::string &out_str,
                              ClientContext *client_opt) {
    return TryExtractConstVarcharPlanner(client_opt, expr, is_null, out_str);
}

bool ExtractDirectStringPredOp(const Expression &expr,
                               const std::vector<LogicalType> &input_types,
                               const std::unordered_map<uint64_t, size_t> &bind_to_slot,
                               size_t &slot_out, LoweredStringOp &op_out,
                               const std::vector<uint8_t> *is_host_source_opt) {
    if (expr.return_type.id() != LogicalTypeId::BOOLEAN) {
        return false;
    }
    ThrowIfNonBinaryCollation(expr);
    ExprLoweringOptions opts;
    opts.site = ExprLoweringSite::WHERE_FILTER;
    opts.external_input_types = input_types;
    LoweredExprProgram lowered = ExprProgramLowerer::LowerExpression(expr, opts);
    if (!lowered.ok) {
        if (lowered.fail_code == TENZZA_EXPR_ERR_NON_BINARY_COLLATION) {
            throw NotImplementedException("NON_BINARY_COLLATION: " + lowered.error);
        }
        return false;
    }
    if (lowered.inputs.size() != 1u || lowered.string_ops.size() != 1u ||
        lowered.program.output_dtype != TENZZA_DTYPE_BOOL) {
        return false;
    }
    bool negated_wrap = false;
    const TenzzaExprInstr &i0 = lowered.program.instructions[0];
    if (lowered.program.num_instructions == 1u) {
        if (i0.opcode != TENZZA_EOP_STRING_PRED_REF || i0.src0_reg != 0u ||
            i0.dst_reg != lowered.program.output_reg) {
            return false;
        }
    } else if (lowered.program.num_instructions == 2u) {
        const TenzzaExprInstr &i1 = lowered.program.instructions[1];
        if (i0.opcode != TENZZA_EOP_STRING_PRED_REF || i0.src0_reg != 0u ||
            i1.opcode != TENZZA_EOP_NOT || i1.src0_reg != i0.dst_reg ||
            i1.dst_reg != lowered.program.output_reg) {
            return false;
        }
        negated_wrap = true;
    } else {
        return false;
    }
    LoweredStringOp op = std::move(lowered.string_ops[0]);
    if (!op.has_like_desc || op.op_kind < TENZZA_STR_OP_EQ ||
        op.op_kind > TENZZA_STR_OP_LIKE_MULTI_PERCENT) {
        return false;
    }
    if (op.like_desc.case_insensitive != 0u && PatternBytesHaveNonAscii(op.pattern_storage)) {
        return false;
    }
    if (negated_wrap && !InvertDirectStringPredOpKind(op)) {
        return false;
    }
    const ExprInputColumn &ic = lowered.inputs[0];
    size_t slot = input_types.size();
    if (ic.is_bound_ref) {
        slot = static_cast<size_t>(ic.ref_index);
    } else {
        auto it = bind_to_slot.find(PackBindingKeyLocal(ic.binding));
        if (it != bind_to_slot.end()) {
            slot = it->second;
        }
    }
    if (slot >= input_types.size() || input_types[slot].id() != LogicalTypeId::VARCHAR) {
        return false;
    }
    if (is_host_source_opt != nullptr && slot < is_host_source_opt->size() &&
        (*is_host_source_opt)[slot] != 0u) {
        return false;
    }
    ThrowIfNonBinaryCollationInType(input_types[slot]);
    op.like_desc.collation_is_non_binary = 0u;
    op.SyncPointers();
    slot_out = slot;
    op_out = std::move(op);
    return true;
}

bool IsLosslessWideningCastType(const LogicalType &src, const LogicalType &dst, bool int_only) {
    if (src == dst) {
        return true;
    }
    const LogicalTypeId s = src.id();
    const LogicalTypeId d = dst.id();
    if (d == LogicalTypeId::BIGINT) {
        return s == LogicalTypeId::TINYINT || s == LogicalTypeId::SMALLINT ||
               s == LogicalTypeId::INTEGER || s == LogicalTypeId::UTINYINT ||
               s == LogicalTypeId::USMALLINT || s == LogicalTypeId::UINTEGER;
    }
    if (d == LogicalTypeId::INTEGER) {
        return s == LogicalTypeId::TINYINT || s == LogicalTypeId::SMALLINT ||
               s == LogicalTypeId::UTINYINT || s == LogicalTypeId::USMALLINT;
    }
    if (d == LogicalTypeId::SMALLINT) {
        return s == LogicalTypeId::TINYINT || s == LogicalTypeId::UTINYINT;
    }
    if (d == LogicalTypeId::UBIGINT) {
        return s == LogicalTypeId::UTINYINT || s == LogicalTypeId::USMALLINT ||
               s == LogicalTypeId::UINTEGER;
    }
    if (d == LogicalTypeId::UINTEGER) {
        return s == LogicalTypeId::UTINYINT || s == LogicalTypeId::USMALLINT;
    }
    if (d == LogicalTypeId::USMALLINT) {
        return s == LogicalTypeId::UTINYINT;
    }
    if (int_only) {
        return false;
    }
    if (d == LogicalTypeId::DOUBLE) {
        return s == LogicalTypeId::FLOAT || s == LogicalTypeId::TINYINT ||
               s == LogicalTypeId::SMALLINT || s == LogicalTypeId::INTEGER ||
               s == LogicalTypeId::BIGINT || s == LogicalTypeId::UTINYINT ||
               s == LogicalTypeId::USMALLINT || s == LogicalTypeId::UINTEGER ||
               s == LogicalTypeId::UBIGINT;
    }
    return false;
}

bool ExtractSimpleFixedColType(const Expression &expr, LogicalType &col_type_out,
                               bool require_safe_widening) {
    const Expression *cur = &expr;
    for (int depth = 0; cur && cur->GetExpressionClass() == ExpressionClass::BOUND_CAST; ++depth) {
        if (require_safe_widening && depth >= 4) {
            return false;
        }
        const BoundCastExpression &bc = cur->Cast<BoundCastExpression>();
        if (bc.try_cast || !bc.child || bc.child->return_type.id() == LogicalTypeId::VARCHAR ||
            (require_safe_widening &&
             !IsLosslessWideningCastType(bc.child->return_type, bc.return_type, true))) {
            return false;
        }
        cur = bc.child.get();
    }
    if (!cur || (cur->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF &&
                 cur->GetExpressionClass() != ExpressionClass::BOUND_REF) ||
        cur->return_type.id() == LogicalTypeId::VARCHAR) {
        return false;
    }
    col_type_out = cur->return_type;
    return true;
}

} // namespace tenzza
} // namespace duckdb
