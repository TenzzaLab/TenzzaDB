// SPDX-License-Identifier: Apache-2.0
// Direct LogicalOperator -> TzdbCpuPlan lowering (fail-closed, strict -std=c++11,
// zero NativePlan / legacy / GPU library dependencies).

#include "storage/tzdb_cpu_plan_lower_internal.hpp"
#include "plan/func_alias_canonical.hpp"

#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/catalog/catalog_entry/table_catalog_entry.hpp"
#include "duckdb/common/operator/add.hpp"
#include "duckdb/common/operator/multiply.hpp"
#include "duckdb/common/operator/subtract.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/date.hpp"
#include "duckdb/common/types/hugeint.hpp"
#include "duckdb/common/types/timestamp.hpp"
#include "duckdb/function/table/table_scan.hpp"
#include "duckdb/main/config.hpp"
#include "duckdb/parser/constraints/not_null_constraint.hpp"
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
#include "duckdb/planner/operator/logical_aggregate.hpp"
#include "duckdb/planner/operator/logical_filter.hpp"
#include "duckdb/planner/operator/logical_get.hpp"
#include "duckdb/planner/operator/logical_limit.hpp"
#include "duckdb/planner/operator/logical_projection.hpp"
#include "duckdb/storage/data_table.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace duckdb {
namespace tenzza {
namespace tzdb_cpu_lower_detail {

// ============================================================================
// Fixed-Type, Cast, & Comparison Helpers
// ============================================================================

bool IsCpuFixedPredType(const LogicalType &t) {
    switch (t.id()) {
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::DATE:
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_TZ: return true;
    default: return false;
    }
}

int SignedIntWidthRank(LogicalTypeId id) {
    switch (id) {
    case LogicalTypeId::TINYINT: return 1;
    case LogicalTypeId::SMALLINT: return 2;
    case LogicalTypeId::INTEGER: return 3;
    case LogicalTypeId::BIGINT: return 4;
    default: return 0;
    }
}

bool IsSignedFixedWidthInteger(const LogicalType &t) {
    return SignedIntWidthRank(t.id()) > 0;
}

bool ExtractIntConstant(const Value &v, int64_t &out) {
    if (v.IsNull()) return false;
    switch (v.type().id()) {
    case LogicalTypeId::TINYINT: out = v.GetValue<int8_t>(); return true;
    case LogicalTypeId::SMALLINT: out = v.GetValue<int16_t>(); return true;
    case LogicalTypeId::INTEGER: out = v.GetValue<int32_t>(); return true;
    case LogicalTypeId::BIGINT: out = v.GetValue<int64_t>(); return true;
    case LogicalTypeId::DATE: out = v.GetValue<date_t>().days; return true;
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_TZ: out = BigIntValue::Get(v); return true;
    default: return false;
    }
}

bool TryGetExactSignedIntegerValue(const Value &v, int64_t &out) {
    if (v.IsNull()) return false;
    switch (v.type().id()) {
    case LogicalTypeId::TINYINT: out = v.GetValue<int8_t>(); return true;
    case LogicalTypeId::SMALLINT: out = v.GetValue<int16_t>(); return true;
    case LogicalTypeId::INTEGER: out = v.GetValue<int32_t>(); return true;
    case LogicalTypeId::BIGINT: out = v.GetValue<int64_t>(); return true;
    case LogicalTypeId::UTINYINT: out = static_cast<int64_t>(v.GetValue<uint8_t>()); return true;
    case LogicalTypeId::USMALLINT: out = static_cast<int64_t>(v.GetValue<uint16_t>()); return true;
    case LogicalTypeId::UINTEGER: out = static_cast<int64_t>(v.GetValue<uint32_t>()); return true;
    case LogicalTypeId::UBIGINT: {
        const uint64_t uv = v.GetValue<uint64_t>();
        if (uv > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) return false;
        out = static_cast<int64_t>(uv);
        return true;
    }
    case LogicalTypeId::HUGEINT: {
        const hugeint_t hv = v.GetValue<hugeint_t>();
        return Hugeint::TryCast<int64_t>(hv, out);
    }
    default: return false;
    }
}

bool ExtractConstForType(const Value &val, const LogicalType &col_type, int64_t &out) {
    if (val.IsNull()) return false;
    try {
        const Value cast_v = (val.type() == col_type) ? val : val.DefaultCastAs(col_type);
        return ExtractIntConstant(cast_v, out);
    } catch (...) {
        return false;
    }
}

bool MapExprCmpToResOp(ExpressionType et, int32_t &op_out) {
    switch (et) {
    case ExpressionType::COMPARE_EQUAL: op_out = TENZZA_PRED_EQ; return true;
    case ExpressionType::COMPARE_NOTEQUAL: op_out = TENZZA_PRED_NE; return true;
    case ExpressionType::COMPARE_LESSTHAN: op_out = TENZZA_PRED_LT; return true;
    case ExpressionType::COMPARE_LESSTHANOREQUALTO: op_out = TENZZA_PRED_LE; return true;
    case ExpressionType::COMPARE_GREATERTHAN: op_out = TENZZA_PRED_GT; return true;
    case ExpressionType::COMPARE_GREATERTHANOREQUALTO: op_out = TENZZA_PRED_GE; return true;
    default: return false;
    }
}

int32_t FlipResOp(int32_t op) {
    switch (op) {
    case TENZZA_PRED_LT: return TENZZA_PRED_GT;
    case TENZZA_PRED_LE: return TENZZA_PRED_GE;
    case TENZZA_PRED_GT: return TENZZA_PRED_LT;
    case TENZZA_PRED_GE: return TENZZA_PRED_LE;
    default: return op;
    }
}

bool HasNonBinaryVarcharCollation(const LogicalType &t) {
    if (t.id() != LogicalTypeId::VARCHAR) return false;
    const string col = StringUtil::Lower(StringType::GetCollation(t));
    return !col.empty() && col != "binary";
}

const Expression *StripNonTryCasts(const Expression *expr) {
    while (expr && expr->GetExpressionClass() == ExpressionClass::BOUND_CAST) {
        const auto &cast = expr->Cast<BoundCastExpression>();
        if (cast.try_cast || !cast.child) return nullptr;
        expr = cast.child.get();
    }
    return expr;
}

// ============================================================================
// Strict DuckDB CompressedMaterialization Wrapper Strippers
// ============================================================================
// DuckDB 1.3.0's CompressedMaterialization optimizer wraps bounded-range
// integral and short VARCHAR columns with internal compress/decompress calls
// around GROUP BY, ORDER BY, and TOP_N operators. Only exact, proven optimizer
// wrappers are stripped; all user functions and arbitrary casts fail closed.

bool IsInternalCompressedUnsignedType(LogicalTypeId id) {
    return id == LogicalTypeId::UTINYINT || id == LogicalTypeId::USMALLINT ||
           id == LogicalTypeId::UINTEGER || id == LogicalTypeId::UBIGINT;
}

bool IsInternalIntegralSourceType(LogicalTypeId id) {
    return id == LogicalTypeId::SMALLINT || id == LogicalTypeId::INTEGER ||
           id == LogicalTypeId::BIGINT || id == LogicalTypeId::HUGEINT ||
           id == LogicalTypeId::USMALLINT || id == LogicalTypeId::UINTEGER ||
           id == LogicalTypeId::UBIGINT || id == LogicalTypeId::UHUGEINT ||
           id == LogicalTypeId::DATE || id == LogicalTypeId::TIMESTAMP ||
           id == LogicalTypeId::TIMESTAMP_TZ;
}

bool TryInternalIntegralCompressResult(const string &name, LogicalTypeId &result_type) {
    if (name == "__internal_compress_integral_utinyint") {
        result_type = LogicalTypeId::UTINYINT;
    } else if (name == "__internal_compress_integral_usmallint") {
        result_type = LogicalTypeId::USMALLINT;
    } else if (name == "__internal_compress_integral_uinteger") {
        result_type = LogicalTypeId::UINTEGER;
    } else if (name == "__internal_compress_integral_ubigint") {
        result_type = LogicalTypeId::UBIGINT;
    } else {
        return false;
    }
    return true;
}

bool TryInternalIntegralDecompressResult(const string &name, LogicalTypeId &result_type) {
    if (name == "__internal_decompress_integral_smallint") {
        result_type = LogicalTypeId::SMALLINT;
    } else if (name == "__internal_decompress_integral_integer") {
        result_type = LogicalTypeId::INTEGER;
    } else if (name == "__internal_decompress_integral_bigint") {
        result_type = LogicalTypeId::BIGINT;
    } else if (name == "__internal_decompress_integral_hugeint") {
        result_type = LogicalTypeId::HUGEINT;
    } else if (name == "__internal_decompress_integral_usmallint") {
        result_type = LogicalTypeId::USMALLINT;
    } else if (name == "__internal_decompress_integral_uinteger") {
        result_type = LogicalTypeId::UINTEGER;
    } else if (name == "__internal_decompress_integral_ubigint") {
        result_type = LogicalTypeId::UBIGINT;
    } else if (name == "__internal_decompress_integral_uhugeint") {
        result_type = LogicalTypeId::UHUGEINT;
    } else {
        return false;
    }
    return true;
}

bool TryInternalStringCompressResult(const string &name, LogicalTypeId &result_type) {
    if (name == "__internal_compress_string_utinyint") {
        result_type = LogicalTypeId::UTINYINT;
    } else if (name == "__internal_compress_string_usmallint") {
        result_type = LogicalTypeId::USMALLINT;
    } else if (name == "__internal_compress_string_uinteger") {
        result_type = LogicalTypeId::UINTEGER;
    } else if (name == "__internal_compress_string_ubigint") {
        result_type = LogicalTypeId::UBIGINT;
    } else if (name == "__internal_compress_string_hugeint") {
        result_type = LogicalTypeId::HUGEINT;
    } else {
        return false;
    }
    return true;
}

bool IsStrictInternalIntegralWrapper(const BoundFunctionExpression &fn) {
    const string fname = CanonicalFuncName(fn);
    LogicalTypeId expected_type = LogicalTypeId::INVALID;
    if (TryInternalIntegralCompressResult(fname, expected_type)) {
        if (fn.children.size() != 2u || !fn.children[0] || !fn.children[1] ||
            fn.children[1]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT ||
            fn.return_type.id() != expected_type) {
            return false;
        }
        const auto &cst = fn.children[1]->Cast<BoundConstantExpression>();
        return !cst.value.IsNull() &&
               fn.children[0]->return_type == fn.children[1]->return_type &&
               IsInternalIntegralSourceType(fn.children[0]->return_type.id());
    }
    if (!TryInternalIntegralDecompressResult(fname, expected_type) ||
        fn.children.size() != 2u || !fn.children[0] || !fn.children[1] ||
        fn.children[1]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT ||
        fn.return_type.id() != expected_type ||
        fn.children[1]->return_type.id() != expected_type ||
        !IsInternalCompressedUnsignedType(fn.children[0]->return_type.id())) {
        return false;
    }
    const auto &cst = fn.children[1]->Cast<BoundConstantExpression>();
    return !cst.value.IsNull();
}

bool IsStrictInternalStringWrapper(const BoundFunctionExpression &fn) {
    const string fname = CanonicalFuncName(fn);
    LogicalTypeId expected_type = LogicalTypeId::INVALID;
    if (TryInternalStringCompressResult(fname, expected_type)) {
        return fn.children.size() == 1u && fn.children[0] &&
               fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
               fn.return_type.id() == expected_type;
    }
    if (fname != "__internal_decompress_string" || fn.children.size() != 1u ||
        !fn.children[0] || fn.return_type.id() != LogicalTypeId::VARCHAR) {
        return false;
    }
    const LogicalTypeId in_id = fn.children[0]->return_type.id();
    return IsInternalCompressedUnsignedType(in_id) || in_id == LogicalTypeId::HUGEINT;
}

const Expression *StripInternalCompressionWrappers(const Expression *expr) {
    while (expr && expr->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
        const auto &fn = expr->Cast<BoundFunctionExpression>();
        if (!IsStrictInternalIntegralWrapper(fn) && !IsStrictInternalStringWrapper(fn)) {
            break;
        }
        expr = fn.children[0].get();
    }
    return expr;
}

// ============================================================================
// Projection Chain Resolution & Scan Spec Builder
// ============================================================================

const Expression *ResolveExprThroughProjections(const Expression &expr,
                                                const vector<const LogicalProjection *> &projs,
                                                bool strip_compression, int depth) {
    if (depth > 24) return nullptr;
    const Expression *cur = &expr;
    while (cur) {
        if (strip_compression) {
            cur = StripInternalCompressionWrappers(cur);
            if (!cur) return nullptr;
        }
        if (cur->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) break;
        const auto &ref = cur->Cast<BoundColumnRefExpression>();
        if (ref.depth != 0) return nullptr;
        const LogicalProjection *found = nullptr;
        for (size_t i = 0; i < projs.size(); ++i) {
            if (projs[i]->table_index == ref.binding.table_index) {
                found = projs[i];
                break;
            }
        }
        if (!found) return cur;
        if (ref.binding.column_index >= found->expressions.size() ||
            !found->expressions[ref.binding.column_index]) {
            return nullptr;
        }
        cur = found->expressions[ref.binding.column_index].get();
        if (++depth > 24) return nullptr;
    }
    if (cur && strip_compression) cur = StripInternalCompressionWrappers(cur);
    return cur;
}

bool ResolveExprToScanSlot(const Expression &expr, const ProjectionChain &chain, idx_t &out_slot,
                           bool strip_compression) {
    if (!chain.scan_get) return false;
    const Expression *resolved =
        ResolveExprThroughProjections(expr, chain.projections, strip_compression, 0);
    if (!resolved || resolved->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
        return false;
    }
    const auto &ref = resolved->Cast<BoundColumnRefExpression>();
    if (ref.depth != 0 || ref.binding.table_index != chain.scan_get->table_index) return false;
    if (ref.binding.column_index >= chain.scan_get->GetColumnIds().size()) return false;
    out_slot = ref.binding.column_index;
    return true;
}

unique_ptr<TzdbCpuScanSpec> BuildScanSpec(const LogicalGet &get) {
    if (get.function.name != "seq_scan" || !get.function.function || !get.bind_data ||
        !get.projected_input.empty() || get.extra_info.sample_options ||
        !get.extra_info.file_filters.empty()) {
        return nullptr;
    }
    const auto &bind = get.bind_data->Cast<TableScanBindData>();
    if (!bind.table.IsDuckTable() || bind.table.deleted) return nullptr;
    unique_ptr<TzdbCpuScanSpec> spec = make_uniq<TzdbCpuScanSpec>();
    spec->function = get.function;
    spec->bind_data = get.bind_data->Copy();
    spec->column_ids = get.GetColumnIds();
    spec->output_types.reserve(spec->column_ids.size());
    for (size_t i = 0; i < spec->column_ids.size(); ++i) {
        const ColumnIndex &ci = spec->column_ids[i];
        if (ci.IsVirtualColumn() &&
            get.virtual_columns.find(ci.GetPrimaryIndex()) == get.virtual_columns.end()) {
            return nullptr;
        }
        spec->output_types.push_back(get.GetColumnType(ci));
    }

    if (!get.table_filters.filters.empty()) {
        unique_ptr<TableFilterSet> remapped = make_uniq<TableFilterSet>();
        for (auto it = get.table_filters.filters.begin(); it != get.table_filters.filters.end();
             ++it) {
            if (!it->second) continue;
            if (it->second->filter_type == TableFilterType::OPTIONAL_FILTER) continue;
            bool found = false;
            idx_t slot = 0;
            for (idx_t i = 0; i < spec->column_ids.size(); ++i) {
                if (!spec->column_ids[i].IsVirtualColumn() &&
                    spec->column_ids[i].GetPrimaryIndex() == it->first) {
                    slot = i;
                    found = true;
                    break;
                }
            }
            if (!found) return nullptr;
            remapped->filters[slot] = it->second->Copy();
        }
        if (!remapped->filters.empty()) spec->table_filters = std::move(remapped);
    }
    return spec;
}

bool IsScanColumnNotNull(const LogicalGet &get, idx_t scan_slot) {
    if (!get.bind_data || scan_slot >= get.GetColumnIds().size()) return false;
    const ColumnIndex &ci = get.GetColumnIds()[scan_slot];
    if (ci.IsVirtualColumn()) return false;
    const auto &bind = get.bind_data->Cast<TableScanBindData>();
    if (!bind.table.IsDuckTable()) return false;
    const auto &constraints = bind.table.GetConstraints();
    const LogicalIndex target_idx = ci.ToLogical();
    for (size_t i = 0; i < constraints.size(); ++i) {
        if (constraints[i] && constraints[i]->type == ConstraintType::NOT_NULL &&
            constraints[i]->Cast<NotNullConstraint>().index == target_idx) {
            return true;
        }
    }
    return false;
}

// ============================================================================
// Residual Filter Lowering
// ============================================================================

int32_t RegisterFilterInputSlot(TzdbCpuPlan &plan, idx_t scan_slot) {
    for (size_t i = 0; i < plan.filter_input_indices.size(); ++i) {
        if (plan.filter_input_indices[i] == scan_slot) return static_cast<int32_t>(i);
    }
    plan.filter_input_indices.push_back(scan_slot);
    return static_cast<int32_t>(plan.filter_input_indices.size() - 1u);
}

bool TryExtractContainsPattern(const string &pattern, string &literal_out) {
    if (pattern.size() < 2u || pattern.front() != '%' || pattern.back() != '%') return false;
    const string inner = pattern.substr(1u, pattern.size() - 2u);
    if (inner.empty() || inner.size() > 64u) return false;
    for (size_t i = 0; i < inner.size(); ++i) {
        if (inner[i] == '%' || inner[i] == '_') return false;
    }
    literal_out = inner;
    return true;
}

bool TryLowerStringPredicate(const Expression &expr, const ProjectionChain &chain,
                             TzdbCpuPlan &plan) {
    if (!plan.scan) return false;
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_COMPARISON) {
        const auto &cmp = expr.Cast<BoundComparisonExpression>();
        if (cmp.type == ExpressionType::COMPARE_NOTEQUAL) {
            idx_t slot = 0;
            const BoundConstantExpression *cst = nullptr;
            if (ResolveExprToScanSlot(*cmp.left, chain, slot) &&
                cmp.right->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
                cst = &cmp.right->Cast<BoundConstantExpression>();
            } else if (ResolveExprToScanSlot(*cmp.right, chain, slot) &&
                       cmp.left->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
                cst = &cmp.left->Cast<BoundConstantExpression>();
            }
            if (cst && !cst->value.IsNull() &&
                cst->value.type().id() == LogicalTypeId::VARCHAR &&
                StringValue::Get(cst->value).empty() && slot < plan.scan->output_types.size() &&
                plan.scan->output_types[slot].id() == LogicalTypeId::VARCHAR &&
                !HasNonBinaryVarcharCollation(plan.scan->output_types[slot])) {
                TzdbCpuStringFilterSpec sf;
                sf.input_index = slot;
                sf.kind = TzdbCpuStringPredKind::NE;
                sf.negate = false;
                plan.string_filters.push_back(std::move(sf));
                return true;
            }
        }
        return false;
    }

    bool negated = false;
    const Expression *inner = &expr;
    if (inner->GetExpressionClass() == ExpressionClass::BOUND_OPERATOR &&
        inner->type == ExpressionType::OPERATOR_NOT) {
        const auto &op = inner->Cast<BoundOperatorExpression>();
        if (op.children.size() != 1u || !op.children[0]) return false;
        negated = true;
        inner = op.children[0].get();
    }
    if (inner->GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) return false;
    const auto &fn = inner->Cast<BoundFunctionExpression>();
    const string fname = CanonicalFuncName(fn);
    const bool is_contains_fn = (fname == "contains");
    const bool is_like_fn = (fname == "~~" || fname == "like_escape");
    const bool is_not_like_fn = (fname == "!~~" || fname == "not_like_escape");
    if (!is_contains_fn && !is_like_fn && !is_not_like_fn) return false;
    if (is_not_like_fn) negated = !negated;
    if (fn.children.size() < 2u || fn.children.size() > 3u) return false;
    if (fn.children.size() == 3u) {
        if (fn.children[2]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) return false;
        const auto &esc = fn.children[2]->Cast<BoundConstantExpression>().value;
        if (!esc.IsNull() &&
            (esc.type().id() != LogicalTypeId::VARCHAR || !StringValue::Get(esc).empty())) {
            return false;
        }
    }
    idx_t slot = 0;
    if (!ResolveExprToScanSlot(*fn.children[0], chain, slot) ||
        fn.children[1]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
        return false;
    }
    if (slot >= plan.scan->output_types.size() ||
        plan.scan->output_types[slot].id() != LogicalTypeId::VARCHAR ||
        HasNonBinaryVarcharCollation(plan.scan->output_types[slot])) {
        return false;
    }
    const Value &pat_val = fn.children[1]->Cast<BoundConstantExpression>().value;
    if (pat_val.IsNull() || pat_val.type().id() != LogicalTypeId::VARCHAR) return false;
    string lit;
    if (is_contains_fn) {
        lit = StringValue::Get(pat_val);
        if (lit.empty() || lit.size() > 64u) return false;
    } else {
        if (!TryExtractContainsPattern(StringValue::Get(pat_val), lit)) return false;
    }
    TzdbCpuStringFilterSpec sf;
    sf.input_index = slot;
    sf.kind = TzdbCpuStringPredKind::LIKE_CONTAINS;
    sf.negate = negated;
    sf.literal.assign(reinterpret_cast<const uint8_t *>(lit.data()),
                      reinterpret_cast<const uint8_t *>(lit.data()) + lit.size());
    plan.string_filters.push_back(std::move(sf));
    return true;
}

int32_t LowerFixedFilterExpr(const Expression &expr, const ProjectionChain &chain,
                             TzdbCpuPlan &plan, int depth) {
    if (depth > 24 || !plan.scan) return -1;
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_CONJUNCTION) {
        const auto &conj = expr.Cast<BoundConjunctionExpression>();
        if (conj.children.empty()) return -1;
        const TzdbCpuFilterClauseKind ck = (conj.type == ExpressionType::CONJUNCTION_AND)
                                               ? TzdbCpuFilterClauseKind::AND
                                               : TzdbCpuFilterClauseKind::OR;
        int32_t acc = LowerFixedFilterExpr(*conj.children[0], chain, plan, depth + 1);
        if (acc < 0) return -1;
        for (size_t i = 1; i < conj.children.size(); ++i) {
            const int32_t rhs = LowerFixedFilterExpr(*conj.children[i], chain, plan, depth + 1);
            if (rhs < 0) return -1;
            TzdbCpuFilterClause node;
            node.kind = ck;
            node.left_index = acc;
            node.right_index = rhs;
            plan.filter_clauses.push_back(std::move(node));
            acc = static_cast<int32_t>(plan.filter_clauses.size() - 1u);
        }
        return acc;
    }
    if (cls == ExpressionClass::BOUND_COMPARISON) {
        const auto &cmp = expr.Cast<BoundComparisonExpression>();
        int32_t op = 0;
        if (!MapExprCmpToResOp(cmp.type, op)) return -1;
        idx_t slot = 0;
        const BoundConstantExpression *cst = nullptr;
        if (ResolveExprToScanSlot(*cmp.left, chain, slot) &&
            cmp.right->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
            cst = &cmp.right->Cast<BoundConstantExpression>();
        } else if (ResolveExprToScanSlot(*cmp.right, chain, slot) &&
                   cmp.left->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
            cst = &cmp.left->Cast<BoundConstantExpression>();
            op = FlipResOp(op);
        } else {
            return -1;
        }
        if (slot >= plan.scan->output_types.size() ||
            !IsCpuFixedPredType(plan.scan->output_types[slot])) {
            return -1;
        }
        int64_t dummy = 0;
        if (!ExtractConstForType(cst->value, plan.scan->output_types[slot], dummy)) return -1;
        TzdbCpuFilterClause cl;
        cl.kind = TzdbCpuFilterClauseKind::COMPARE;
        cl.column_index = RegisterFilterInputSlot(plan, slot);
        cl.compare_op = op;
        cl.constant = cst->value;
        plan.filter_clauses.push_back(std::move(cl));
        return static_cast<int32_t>(plan.filter_clauses.size() - 1u);
    }
    if (cls == ExpressionClass::BOUND_OPERATOR && expr.type == ExpressionType::COMPARE_IN) {
        const auto &op = expr.Cast<BoundOperatorExpression>();
        if (op.children.size() < 2u || op.children.size() > 17u) return -1;
        idx_t slot = 0;
        if (!ResolveExprToScanSlot(*op.children[0], chain, slot) ||
            slot >= plan.scan->output_types.size() ||
            !IsCpuFixedPredType(plan.scan->output_types[slot])) {
            return -1;
        }
        TzdbCpuFilterClause cl;
        cl.kind = TzdbCpuFilterClauseKind::IN;
        cl.column_index = RegisterFilterInputSlot(plan, slot);
        for (size_t i = 1; i < op.children.size(); ++i) {
            if (op.children[i]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) return -1;
            const Value &v = op.children[i]->Cast<BoundConstantExpression>().value;
            int64_t dummy = 0;
            if (!ExtractConstForType(v, plan.scan->output_types[slot], dummy)) return -1;
            cl.in_values.push_back(v);
        }
        plan.filter_clauses.push_back(std::move(cl));
        return static_cast<int32_t>(plan.filter_clauses.size() - 1u);
    }
    return -1;
}

bool LowerResidualFilterExpr(const Expression &expr, const ProjectionChain &chain,
                             TzdbCpuPlan &plan) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_CONJUNCTION &&
        expr.type == ExpressionType::CONJUNCTION_AND) {
        const auto &conj = expr.Cast<BoundConjunctionExpression>();
        for (size_t i = 0; i < conj.children.size(); ++i) {
            if (!conj.children[i] || !LowerResidualFilterExpr(*conj.children[i], chain, plan)) {
                return false;
            }
        }
        return true;
    }
    if (TryLowerStringPredicate(expr, chain, plan)) return true;
    const int32_t idx = LowerFixedFilterExpr(expr, chain, plan, 0);
    if (idx < 0) return false;
    if (plan.filter_root_index < 0) {
        plan.filter_root_index = idx;
    } else {
        TzdbCpuFilterClause node;
        node.kind = TzdbCpuFilterClauseKind::AND;
        node.left_index = plan.filter_root_index;
        node.right_index = idx;
        plan.filter_clauses.push_back(std::move(node));
        plan.filter_root_index = static_cast<int32_t>(plan.filter_clauses.size() - 1u);
    }
    return true;
}

bool PeelFilterProjectionChainToGet(const LogicalOperator *node, ProjectionChain &chain,
                                    vector<const Expression *> &residual_filters) {
    const LogicalOperator *cur = node;
    while (cur) {
        if (cur->type == LogicalOperatorType::LOGICAL_PROJECTION) {
            if (cur->children.size() != 1u || !cur->children[0]) return false;
            chain.projections.push_back(&cur->Cast<LogicalProjection>());
            cur = cur->children[0].get();
            continue;
        }
        if (cur->type == LogicalOperatorType::LOGICAL_FILTER) {
            if (cur->children.size() != 1u || !cur->children[0]) return false;
            const auto &flt = cur->Cast<LogicalFilter>();
            for (size_t i = 0; i < flt.expressions.size(); ++i) {
                if (!flt.expressions[i]) return false;
                residual_filters.push_back(flt.expressions[i].get());
            }
            cur = cur->children[0].get();
            continue;
        }
        if (cur->type == LogicalOperatorType::LOGICAL_GET) {
            const auto &get = cur->Cast<LogicalGet>();
            if (!get.expressions.empty()) {
                for (size_t i = 0; i < get.expressions.size(); ++i) {
                    if (!get.expressions[i]) return false;
                    residual_filters.push_back(get.expressions[i].get());
                }
            }
            chain.scan_get = &get;
            return true;
        }
        return false;
    }
    return false;
}

// ============================================================================
// Aggregate, Temporal, String-CASE, Order, and Limit Helpers
// ============================================================================

bool TryMapAggregateKind(const string &raw_name, TzdbCpuAggKind &out_kind) {
    const string name = CanonicalizeDuckDbFuncName(raw_name);
    if (name == "count_star") {
        out_kind = TzdbCpuAggKind::COUNT_STAR;
        return true;
    }
    if (name == "count") {
        out_kind = TzdbCpuAggKind::COUNT_VALUE;
        return true;
    }
    if (name == "sum" || name == "sum_no_overflow") {
        out_kind = TzdbCpuAggKind::SUM;
        return true;
    }
    if (name == "avg") {
        out_kind = TzdbCpuAggKind::AVG;
        return true;
    }
    if (name == "min") {
        out_kind = TzdbCpuAggKind::MIN;
        return true;
    }
    if (name == "max") {
        out_kind = TzdbCpuAggKind::MAX;
        return true;
    }
    return false;
}

bool TryExtractTemporalGroupKey(const Expression &expr, const ProjectionChain &chain,
                                const TzdbCpuScanSpec &scan, TzdbCpuTemporalKeyExpr &out) {
    const Expression *resolved = ResolveExprThroughProjections(expr, chain.projections, true, 0);
    if (!resolved || resolved->GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) {
        return false;
    }
    const auto &fn = resolved->Cast<BoundFunctionExpression>();
    const string fname = CanonicalFuncName(fn);
    if (fname == "date_trunc" && fn.children.size() == 2u && fn.children[0] && fn.children[1]) {
        if (fn.children[0]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) return false;
        const Value &part_v = fn.children[0]->Cast<BoundConstantExpression>().value;
        if (part_v.IsNull() || part_v.type().id() != LogicalTypeId::VARCHAR) return false;
        const string part = StringUtil::Lower(StringValue::Get(part_v));
        TzdbCpuTemporalOp op = TzdbCpuTemporalOp::NONE;
        if (part == "second" || part == "seconds") {
            op = TzdbCpuTemporalOp::DATE_TRUNC_SECOND;
        } else if (part == "minute" || part == "minutes") {
            op = TzdbCpuTemporalOp::DATE_TRUNC_MINUTE;
        } else if (part == "hour" || part == "hours") {
            op = TzdbCpuTemporalOp::DATE_TRUNC_HOUR;
        } else if (part == "day" || part == "days") {
            op = TzdbCpuTemporalOp::DATE_TRUNC_DAY;
        } else {
            return false;
        }
        idx_t ts_slot = 0;
        if (!ResolveExprToScanSlot(*fn.children[1], chain, ts_slot) ||
            ts_slot >= scan.output_types.size()) {
            return false;
        }
        const LogicalTypeId tid = scan.output_types[ts_slot].id();
        if ((tid != LogicalTypeId::TIMESTAMP && tid != LogicalTypeId::TIMESTAMP_TZ) ||
            resolved->return_type.id() != tid) {
            return false;
        }
        out.active = true;
        out.output_slot = scan.column_ids.size();
        out.ts_scan_slot = ts_slot;
        out.op = op;
        out.result_type_id = resolved->return_type.id();
        return true;
    }
    if ((fname == "minute" || fname == "date_part") && resolved->return_type.id() == LogicalTypeId::BIGINT) {
        const Expression *ts_expr = nullptr;
        if (fname == "minute" && fn.children.size() == 1u) {
            ts_expr = fn.children[0].get();
        } else if (fname == "date_part" && fn.children.size() == 2u && fn.children[0] &&
                   fn.children[0]->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
            const Value &pv = fn.children[0]->Cast<BoundConstantExpression>().value;
            if (!pv.IsNull() && pv.type().id() == LogicalTypeId::VARCHAR) {
                const string p = StringUtil::Lower(StringValue::Get(pv));
                if (p == "minute" || p == "minutes") ts_expr = fn.children[1].get();
            }
        }
        if (!ts_expr) return false;
        idx_t ts_slot = 0;
        if (!ResolveExprToScanSlot(*ts_expr, chain, ts_slot) ||
            ts_slot >= scan.output_types.size()) {
            return false;
        }
        const LogicalTypeId tid = scan.output_types[ts_slot].id();
        if (tid != LogicalTypeId::TIMESTAMP && tid != LogicalTypeId::TIMESTAMP_TZ) return false;
        out.active = true;
        out.output_slot = scan.column_ids.size();
        out.ts_scan_slot = ts_slot;
        out.op = TzdbCpuTemporalOp::EXTRACT_MINUTE;
        out.result_type_id = LogicalTypeId::BIGINT;
        return true;
    }
    return false;
}

bool TryUnwrapLosslessWideningCaseColumn(const Expression &expr, const ProjectionChain &chain,
                                         const TzdbCpuScanSpec &scan, idx_t &out_slot,
                                         LogicalType &out_col_type) {
    const Expression *cur = ResolveExprThroughProjections(expr, chain.projections, false, 0);
    while (cur && cur->GetExpressionClass() == ExpressionClass::BOUND_CAST) {
        const auto &cast = cur->Cast<BoundCastExpression>();
        if (cast.try_cast || !cast.child) return false;
        const int src_rank = SignedIntWidthRank(cast.child->return_type.id());
        const int dst_rank = SignedIntWidthRank(cur->return_type.id());
        if (src_rank == 0 || dst_rank == 0 || dst_rank < src_rank) return false;
        cur = ResolveExprThroughProjections(*cast.child, chain.projections, false, 0);
    }
    if (!cur || !ResolveExprToScanSlot(*cur, chain, out_slot)) return false;
    if (out_slot >= scan.output_types.size() || out_slot >= scan.column_ids.size() ||
        scan.column_ids[out_slot].IsVirtualColumn()) {
        return false;
    }
    const LogicalType &phys = scan.output_types[out_slot];
    if (!IsCpuFixedPredType(phys)) return false;
    out_col_type = phys;
    return true;
}

bool TryExtractStringCasePredConstant(const Expression &expr, const LogicalType &col_type,
                                      const LogicalType &cmp_type, int64_t &out_val) {
    const Expression *cur = &expr;
    while (cur && cur->GetExpressionClass() == ExpressionClass::BOUND_CAST) {
        const auto &cast = cur->Cast<BoundCastExpression>();
        if (cast.try_cast || !cast.child) return false;
        const int src_rank = SignedIntWidthRank(cast.child->return_type.id());
        const int dst_rank = SignedIntWidthRank(cur->return_type.id());
        if (src_rank == 0 || dst_rank == 0 || dst_rank < src_rank) return false;
        cur = cast.child.get();
    }
    if (!cur || cur->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) return false;
    const auto &cst = cur->Cast<BoundConstantExpression>();
    if (cst.value.IsNull() || cst.value.type() != cst.return_type) return false;
    if (col_type.id() == LogicalTypeId::DATE) {
        if (cmp_type.id() != LogicalTypeId::DATE || cst.return_type.id() != LogicalTypeId::DATE) {
            return false;
        }
        out_val = static_cast<int64_t>(cst.value.GetValue<date_t>().days);
        return true;
    }
    if (col_type.id() == LogicalTypeId::TIMESTAMP ||
        col_type.id() == LogicalTypeId::TIMESTAMP_TZ) {
        if (cmp_type.id() != col_type.id() || cst.return_type.id() != col_type.id()) {
            return false;
        }
        out_val = BigIntValue::Get(cst.value);
        return true;
    }
    const int col_rank = SignedIntWidthRank(col_type.id());
    const int cmp_rank = SignedIntWidthRank(cmp_type.id());
    if (col_rank == 0 || cmp_rank < col_rank) return false;
    return TryGetExactSignedIntegerValue(cst.value, out_val);
}

bool CollectStringCasePredicates(const Expression &expr, const ProjectionChain &chain,
                                 const TzdbCpuScanSpec &scan,
                                 vector<TzdbCpuStringCasePredicate> &preds, int depth) {
    if (depth > 16) return false;
    const Expression *cur = ResolveExprThroughProjections(expr, chain.projections, false, 0);
    if (!cur) return false;
    if (cur->GetExpressionClass() == ExpressionClass::BOUND_CONJUNCTION) {
        const auto &conj = cur->Cast<BoundConjunctionExpression>();
        if (conj.type != ExpressionType::CONJUNCTION_AND || conj.children.empty()) return false;
        for (size_t i = 0; i < conj.children.size(); ++i) {
            if (!conj.children[i] ||
                !CollectStringCasePredicates(*conj.children[i], chain, scan, preds, depth + 1)) {
                return false;
            }
        }
        return true;
    }
    if (cur->GetExpressionClass() == ExpressionClass::BOUND_BETWEEN) {
        const auto &btw = cur->Cast<BoundBetweenExpression>();
        if (!btw.input || !btw.lower || !btw.upper || preds.size() + 2u > 4u) return false;
        idx_t slot = 0;
        LogicalType col_type;
        int64_t lo_val = 0;
        int64_t hi_val = 0;
        if (!TryUnwrapLosslessWideningCaseColumn(*btw.input, chain, scan, slot, col_type) ||
            !TryExtractStringCasePredConstant(*btw.lower, col_type, btw.input->return_type,
                                              lo_val) ||
            !TryExtractStringCasePredConstant(*btw.upper, col_type, btw.input->return_type,
                                              hi_val)) {
            return false;
        }
        TzdbCpuStringCasePredicate lo;
        lo.input_index = slot;
        lo.op = btw.lower_inclusive ? TENZZA_PRED_GE : TENZZA_PRED_GT;
        lo.cmp_val = lo_val;
        TzdbCpuStringCasePredicate hi;
        hi.input_index = slot;
        hi.op = btw.upper_inclusive ? TENZZA_PRED_LE : TENZZA_PRED_LT;
        hi.cmp_val = hi_val;
        preds.push_back(lo);
        preds.push_back(hi);
        return true;
    }
    if (cur->GetExpressionClass() != ExpressionClass::BOUND_COMPARISON || preds.size() >= 4u) {
        return false;
    }
    const auto &cmp = cur->Cast<BoundComparisonExpression>();
    int32_t op = 0;
    if (!cmp.left || !cmp.right || !MapExprCmpToResOp(cmp.type, op)) return false;
    idx_t slot = 0;
    LogicalType col_type;
    int64_t cmp_val = 0;
    if (TryUnwrapLosslessWideningCaseColumn(*cmp.left, chain, scan, slot, col_type) &&
        TryExtractStringCasePredConstant(*cmp.right, col_type, cmp.left->return_type, cmp_val)) {
        TzdbCpuStringCasePredicate p;
        p.input_index = slot;
        p.op = op;
        p.cmp_val = cmp_val;
        preds.push_back(p);
        return true;
    }
    if (TryUnwrapLosslessWideningCaseColumn(*cmp.right, chain, scan, slot, col_type) &&
        TryExtractStringCasePredConstant(*cmp.left, col_type, cmp.right->return_type, cmp_val)) {
        TzdbCpuStringCasePredicate p;
        p.input_index = slot;
        p.op = FlipResOp(op);
        p.cmp_val = cmp_val;
        preds.push_back(p);
        return true;
    }
    return false;
}

bool TryLowerStringCaseKey(const Expression &expr, const ProjectionChain &chain,
                           TzdbCpuPlan &plan, TzdbCpuGroupedKeySpec &out_key) {
    if (!plan.scan || plan.string_case || plan.temporal_key_expr.active) return false;
    const Expression *resolved = ResolveExprThroughProjections(expr, chain.projections, true, 0);
    if (!resolved || resolved->GetExpressionClass() != ExpressionClass::BOUND_CASE) return false;
    const auto &ce = resolved->Cast<BoundCaseExpression>();
    if (ce.case_checks.size() != 1u || !ce.case_checks[0].when_expr ||
        !ce.case_checks[0].then_expr || !ce.else_expr ||
        ce.return_type.id() != LogicalTypeId::VARCHAR ||
        HasNonBinaryVarcharCollation(ce.return_type)) {
        return false;
    }
    idx_t src_slot = 0;
    if (!ResolveExprToScanSlot(*ce.case_checks[0].then_expr, chain, src_slot) ||
        src_slot >= plan.scan->output_types.size() || src_slot >= plan.scan->column_ids.size() ||
        plan.scan->column_ids[src_slot].IsVirtualColumn() ||
        plan.scan->output_types[src_slot].id() != LogicalTypeId::VARCHAR ||
        HasNonBinaryVarcharCollation(plan.scan->output_types[src_slot])) {
        return false;
    }
    const Expression *else_expr =
        ResolveExprThroughProjections(*ce.else_expr, chain.projections, false, 0);
    if (!else_expr || else_expr->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT ||
        else_expr->return_type.id() != LogicalTypeId::VARCHAR ||
        HasNonBinaryVarcharCollation(else_expr->return_type)) {
        return false;
    }
    const auto &else_cst = else_expr->Cast<BoundConstantExpression>();
    if (else_cst.value.IsNull() || else_cst.value.type().id() != LogicalTypeId::VARCHAR) {
        return false;
    }
    const string else_lit = StringValue::Get(else_cst.value);
    if (else_lit.size() > 256u) return false;

    vector<TzdbCpuStringCasePredicate> preds;
    if (!CollectStringCasePredicates(*ce.case_checks[0].when_expr, chain, *plan.scan, preds, 0) ||
        preds.empty() || preds.size() > 4u) {
        return false;
    }

    unique_ptr<TzdbCpuStringCaseSpec> sc = make_uniq<TzdbCpuStringCaseSpec>();
    sc->source_input_index = src_slot;
    sc->output_index = plan.scan->column_ids.size();
    sc->else_literal = else_lit;
    sc->predicates = std::move(preds);
    out_key.runtime_source_index = sc->output_index;
    out_key.logical_type = LogicalType::VARCHAR;
    plan.string_case = std::move(sc);
    return true;
}

bool ResolveOrderDirection(ClientContext &context, const BoundOrderByNode &ord, bool &desc_out,
                           bool &nulls_first_out) {
    if (ord.type == OrderType::ASCENDING) {
        desc_out = false;
    } else if (ord.type == OrderType::DESCENDING) {
        desc_out = true;
    } else {
        return false;
    }
    if (ord.null_order == OrderByNullType::NULLS_FIRST) {
        nulls_first_out = true;
        return true;
    }
    if (ord.null_order == OrderByNullType::NULLS_LAST) {
        nulls_first_out = false;
        return true;
    }
    if (ord.null_order == OrderByNullType::ORDER_DEFAULT) {
        const auto def_null = DBConfig::GetConfig(context).options.default_null_order;
        switch (def_null) {
        case DefaultOrderByNullType::NULLS_FIRST: nulls_first_out = true; return true;
        case DefaultOrderByNullType::NULLS_LAST: nulls_first_out = false; return true;
        case DefaultOrderByNullType::NULLS_FIRST_ON_ASC_LAST_ON_DESC:
            nulls_first_out = !desc_out;
            return true;
        case DefaultOrderByNullType::NULLS_LAST_ON_ASC_FIRST_ON_DESC:
            nulls_first_out = desc_out;
            return true;
        default: return false;
        }
    }
    return false;
}

bool ExtractConstantLimitOffset(const LogicalLimit &lim, int64_t &limit_out, int64_t &offset_out) {
    limit_out = -1;
    offset_out = 0;
    if (lim.limit_val.Type() == LimitNodeType::CONSTANT_VALUE) {
        limit_out = static_cast<int64_t>(lim.limit_val.GetConstantValue());
    } else if (lim.limit_val.Type() != LimitNodeType::UNSET) {
        return false;
    }
    if (lim.offset_val.Type() == LimitNodeType::CONSTANT_VALUE) {
        offset_out = static_cast<int64_t>(lim.offset_val.GetConstantValue());
    } else if (lim.offset_val.Type() != LimitNodeType::UNSET) {
        return false;
    }
    return offset_out >= 0;
}

// ============================================================================
// Linear / Affine Aggregate Scan Lowering
// ============================================================================

enum class LinearAggRole : uint8_t {
    NONE = 0,
    SUM = 1,
    COUNT_COL = 2,
    COUNT_STAR = 3,
};

struct LinearAggInfo {
    LinearAggRole role;
    int64_t input_scale;
    int64_t input_offset;

    LinearAggInfo() : role(LinearAggRole::NONE), input_scale(1LL), input_offset(0LL) {}
};

bool TryGetLinearOffsetConstant(const Expression *expr, int64_t &out) {
    const Expression *stripped = StripNonTryCasts(expr);
    if (!stripped || stripped->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
        return false;
    }
    return TryGetExactSignedIntegerValue(stripped->Cast<BoundConstantExpression>().value, out);
}

bool TryParseLinearScanInput(const Expression &expr, const ProjectionChain &chain,
                             const TzdbCpuScanSpec &scan, idx_t &out_slot, int64_t &out_scale,
                             int64_t &out_offset, int depth) {
    if (depth > 16) return false;
    const Expression *cur = ResolveExprThroughProjections(expr, chain.projections, false, 0);
    if (!cur) return false;
    while (cur && cur->GetExpressionClass() == ExpressionClass::BOUND_CAST) {
        const auto &cast = cur->Cast<BoundCastExpression>();
        if (cast.try_cast || !cast.child) return false;
        const int src_rank = SignedIntWidthRank(cast.child->return_type.id());
        const int dst_rank = SignedIntWidthRank(cur->return_type.id());
        if (src_rank == 0 || dst_rank == 0 || dst_rank < src_rank) return false;
        cur = ResolveExprThroughProjections(*cast.child, chain.projections, false, 0);
    }
    if (!cur) return false;
    if (cur->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        if (!ResolveExprToScanSlot(*cur, chain, out_slot) ||
            out_slot >= scan.output_types.size() || out_slot >= scan.column_ids.size() ||
            scan.column_ids[out_slot].IsVirtualColumn() ||
            !IsSignedFixedWidthInteger(scan.output_types[out_slot])) {
            return false;
        }
        out_scale = 1LL;
        out_offset = 0LL;
        return true;
    }
    if (cur->GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) return false;
    const auto &fn = cur->Cast<BoundFunctionExpression>();
    if (fn.children.size() != 2u || !fn.children[0] || !fn.children[1]) return false;
    const string fname = CanonicalFuncName(fn);

    int64_t cst = 0LL;
    const Expression *affine_child = nullptr;
    if (TryGetLinearOffsetConstant(fn.children[1].get(), cst)) {
        affine_child = fn.children[0].get();
    } else if (fname != "-" && TryGetLinearOffsetConstant(fn.children[0].get(), cst)) {
        affine_child = fn.children[1].get();
    }
    if (!affine_child) return false;

    idx_t child_slot = 0;
    int64_t child_scale = 0LL;
    int64_t child_offset = 0LL;
    if (!TryParseLinearScanInput(*affine_child, chain, scan, child_slot, child_scale, child_offset,
                                 depth + 1)) {
        return false;
    }
    if (fname == "*") {
        if (!TryMultiplyOperator::Operation(child_scale, cst, out_scale) ||
            !TryMultiplyOperator::Operation(child_offset, cst, out_offset)) {
            return false;
        }
    } else if (fname == "+") {
        out_scale = child_scale;
        if (!TryAddOperator::Operation(child_offset, cst, out_offset)) return false;
    } else if (fname == "-") {
        out_scale = child_scale;
        if (!TrySubtractOperator::Operation(child_offset, cst, out_offset)) return false;
    } else {
        return false;
    }
    out_slot = child_slot;
    return true;
}

bool TryMatchLinearAggRef(const Expression *expr, const vector<const LogicalProjection *> &projs,
                          idx_t agg_table_index, const vector<LinearAggInfo> &agg_infos,
                          bool want_count, idx_t &out_agg_idx) {
    if (!expr) return false;
    const Expression *cur = ResolveExprThroughProjections(*expr, projs, false, 0);
    cur = StripNonTryCasts(cur);
    if (!cur) return false;
    cur = ResolveExprThroughProjections(*cur, projs, false, 0);
    if (!cur || cur->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) return false;
    const auto &ref = cur->Cast<BoundColumnRefExpression>();
    if (ref.depth != 0 || ref.binding.table_index != agg_table_index ||
        ref.binding.column_index >= agg_infos.size()) {
        return false;
    }
    const LinearAggRole role = agg_infos[ref.binding.column_index].role;
    if (want_count) {
        if (role != LinearAggRole::COUNT_COL && role != LinearAggRole::COUNT_STAR) return false;
    } else {
        if (role != LinearAggRole::SUM) return false;
    }
    out_agg_idx = ref.binding.column_index;
    return true;
}

bool TryParseLinearCountTerm(const Expression *expr,
                             const vector<const LogicalProjection *> &projs,
                             idx_t agg_table_index, const vector<LinearAggInfo> &agg_infos,
                             int64_t &out_coeff) {
    if (!expr) return false;
    idx_t cnt_idx = 0;
    if (TryMatchLinearAggRef(expr, projs, agg_table_index, agg_infos, true, cnt_idx)) {
        out_coeff = 1LL;
        return true;
    }
    const Expression *cur = ResolveExprThroughProjections(*expr, projs, false, 0);
    cur = StripNonTryCasts(cur);
    if (!cur || cur->GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) return false;
    const auto &fn = cur->Cast<BoundFunctionExpression>();
    if (CanonicalFuncName(fn) != "*" || fn.children.size() != 2u || !fn.children[0] || !fn.children[1]) {
        return false;
    }
    if (TryMatchLinearAggRef(fn.children[0].get(), projs, agg_table_index, agg_infos, true,
                             cnt_idx) &&
        TryGetLinearOffsetConstant(fn.children[1].get(), out_coeff)) {
        return true;
    }
    if (TryMatchLinearAggRef(fn.children[1].get(), projs, agg_table_index, agg_infos, true,
                             cnt_idx) &&
        TryGetLinearOffsetConstant(fn.children[0].get(), out_coeff)) {
        return true;
    }
    return false;
}

bool TryParseLinearAggregateOutput(const Expression &expr,
                                   const vector<const LogicalProjection *> &projs,
                                   idx_t agg_table_index, const vector<LinearAggInfo> &agg_infos,
                                   TzdbCpuLinearAggregateSpec &out_spec) {
    idx_t sum_idx = 0;
    if (TryMatchLinearAggRef(&expr, projs, agg_table_index, agg_infos, false, sum_idx)) {
        out_spec.scale = agg_infos[sum_idx].input_scale;
        out_spec.offset = agg_infos[sum_idx].input_offset;
        return true;
    }
    const Expression *cur = ResolveExprThroughProjections(expr, projs, false, 0);
    cur = StripNonTryCasts(cur);
    if (!cur || cur->GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) return false;
    const auto &fn = cur->Cast<BoundFunctionExpression>();
    const string fname = CanonicalFuncName(fn);
    if ((fname != "+" && fname != "-") || fn.children.size() != 2u ||
        !fn.children[0] || !fn.children[1]) {
        return false;
    }
    int64_t delta = 0LL;
    if (TryMatchLinearAggRef(fn.children[0].get(), projs, agg_table_index, agg_infos, false,
                             sum_idx) &&
        TryParseLinearCountTerm(fn.children[1].get(), projs, agg_table_index, agg_infos, delta)) {
        if (fname == "-") {
            if (delta == std::numeric_limits<int64_t>::min()) return false;
            delta = -delta;
        }
    } else if (fname == "+" &&
               TryMatchLinearAggRef(fn.children[1].get(), projs, agg_table_index, agg_infos, false,
                                    sum_idx) &&
               TryParseLinearCountTerm(fn.children[0].get(), projs, agg_table_index, agg_infos,
                                       delta)) {
        // Commutative SUM + term
    } else {
        return false;
    }
    out_spec.scale = agg_infos[sum_idx].input_scale;
    return TryAddOperator::Operation(agg_infos[sum_idx].input_offset, delta, out_spec.offset);
}

unique_ptr<TzdbCpuPlan> TryLowerLinearAggregateScan(const LogicalOperator &root) {
    if (root.type != LogicalOperatorType::LOGICAL_PROJECTION) return nullptr;
    vector<const LogicalProjection *> outer_projs;
    const LogicalOperator *cur = &root;
    while (cur && cur->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        if (cur->children.size() != 1u || !cur->children[0]) return nullptr;
        outer_projs.push_back(&cur->Cast<LogicalProjection>());
        cur = cur->children[0].get();
    }
    if (outer_projs.empty() || !cur ||
        cur->type != LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY ||
        cur->children.size() != 1u || !cur->children[0]) {
        return nullptr;
    }
    const auto &agg = cur->Cast<LogicalAggregate>();
    if (!agg.groups.empty() || agg.grouping_sets.size() > 1u || !agg.grouping_functions.empty() ||
        agg.expressions.size() < 2u || root.types.empty()) {
        return nullptr;
    }
    for (size_t i = 0; i < root.types.size(); ++i) {
        if (root.types[i].id() != LogicalTypeId::HUGEINT) return nullptr;
    }

    ProjectionChain scan_chain;
    vector<const Expression *> residual_filters;
    if (!PeelFilterProjectionChainToGet(agg.children[0].get(), scan_chain, residual_filters) ||
        !scan_chain.scan_get) {
        return nullptr;
    }
    unique_ptr<TzdbCpuScanSpec> scan_spec = BuildScanSpec(*scan_chain.scan_get);
    if (!scan_spec) return nullptr;

    vector<LinearAggInfo> agg_infos(agg.expressions.size());
    bool have_common_col = false;
    idx_t common_col = 0;
    bool has_sum = false;
    bool has_count = false;
    bool used_count_star = false;

    for (size_t j = 0; j < agg.expressions.size(); ++j) {
        if (!agg.expressions[j] ||
            agg.expressions[j]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
            return nullptr;
        }
        const auto &aexpr = agg.expressions[j]->Cast<BoundAggregateExpression>();
        if (aexpr.IsDistinct() || aexpr.filter || aexpr.order_bys) return nullptr;
        const string fname = CanonicalFuncName(aexpr);
        if ((fname == "sum" || fname == "sum_no_overflow") && aexpr.children.size() == 1u &&
            aexpr.children[0] && aexpr.return_type.id() == LogicalTypeId::HUGEINT) {
            idx_t col = 0;
            int64_t sc = 1LL;
            int64_t off = 0LL;
            if (!TryParseLinearScanInput(*aexpr.children[0], scan_chain, *scan_spec, col, sc, off,
                                         0)) {
                return nullptr;
            }
            if (!have_common_col) {
                common_col = col;
                have_common_col = true;
            } else if (col != common_col) {
                return nullptr;
            }
            agg_infos[j].role = LinearAggRole::SUM;
            agg_infos[j].input_scale = sc;
            agg_infos[j].input_offset = off;
            has_sum = true;
        } else if (fname == "count" && aexpr.children.size() == 1u && aexpr.children[0]) {
            idx_t col = 0;
            int64_t sc = 1LL;
            int64_t off = 0LL;
            if (!TryParseLinearScanInput(*aexpr.children[0], scan_chain, *scan_spec, col, sc, off,
                                         0)) {
                return nullptr;
            }
            if (!have_common_col) {
                common_col = col;
                have_common_col = true;
            } else if (col != common_col) {
                return nullptr;
            }
            agg_infos[j].role = LinearAggRole::COUNT_COL;
            has_count = true;
        } else if (fname == "count_star" && aexpr.children.empty()) {
            agg_infos[j].role = LinearAggRole::COUNT_STAR;
            has_count = true;
            used_count_star = true;
        } else {
            return nullptr;
        }
    }
    if (!have_common_col || !has_sum || !has_count) return nullptr;
    if (used_count_star && !IsScanColumnNotNull(*scan_chain.scan_get, common_col)) return nullptr;

    const vector<ColumnBinding> root_bindings =
        const_cast<LogicalOperator &>(root).GetColumnBindings();
    if (root_bindings.size() != root.types.size()) return nullptr;

    vector<TzdbCpuLinearAggregateSpec> specs;
    specs.reserve(root_bindings.size());
    bool any_affine = false;
    for (size_t i = 0; i < root_bindings.size(); ++i) {
        BoundColumnRefExpression root_ref(root.types[i], root_bindings[i]);
        TzdbCpuLinearAggregateSpec spec;
        if (!TryParseLinearAggregateOutput(root_ref, outer_projs, agg.aggregate_index, agg_infos,
                                           spec)) {
            return nullptr;
        }
        if (spec.scale != 1LL || spec.offset != 0LL) any_affine = true;
        specs.push_back(spec);
    }
    if (!any_affine) return nullptr;

    unique_ptr<TzdbCpuPlan> plan = make_uniq<TzdbCpuPlan>();
    plan->kind = TzdbCpuPlanKind::LINEAR_AGGREGATE_SCAN;
    plan->types = root.types;
    plan->scan = std::move(scan_spec);
    plan->linear_input_index = common_col;
    plan->linear_aggregate_specs = std::move(specs);

    for (size_t i = 0; i < residual_filters.size(); ++i) {
        if (!LowerResidualFilterExpr(*residual_filters[i], scan_chain, *plan)) return nullptr;
    }
    if (!plan->string_filters.empty() || !plan->filter_clauses.empty() ||
        plan->filter_root_index >= 0) {
        return nullptr;
    }
    return plan;
}

// Direct SUM(col + c) / SUM(col - c) and lossless signed widening SUM(CAST(col AS INT))
// helpers for ungrouped aggregates when DuckDB's SumRewriter does not rewrite them.
bool TryResolveRawSignedColumnSlot(const Expression &expr, const ProjectionChain &chain,
                                   const TzdbCpuScanSpec &scan, idx_t &out_slot) {
    const Expression *cur = ResolveExprThroughProjections(expr, chain.projections, false, 0);
    while (cur && cur->GetExpressionClass() == ExpressionClass::BOUND_CAST) {
        const auto &cast = cur->Cast<BoundCastExpression>();
        if (cast.try_cast || !cast.child) return false;
        const int from = SignedIntWidthRank(cast.child->return_type.id());
        const int to = SignedIntWidthRank(cur->return_type.id());
        if (from == 0 || to == 0 || from > to) return false;
        cur = ResolveExprThroughProjections(*cast.child, chain.projections, false, 0);
    }
    if (!cur || !ResolveExprToScanSlot(*cur, chain, out_slot, false) ||
        out_slot >= scan.output_types.size() || out_slot >= scan.column_ids.size() ||
        scan.column_ids[out_slot].IsVirtualColumn()) {
        return false;
    }
    return IsSignedFixedWidthInteger(scan.output_types[out_slot]);
}

bool TryResolveRawSignedAffineSumInput(const BoundAggregateExpression &aexpr,
                                       const ProjectionChain &chain, const TzdbCpuScanSpec &scan,
                                       idx_t &out_slot, int64_t &out_const) {
    const string fname = CanonicalFuncName(aexpr);
    if ((fname != "sum" && fname != "sum_no_overflow") || aexpr.children.size() != 1u ||
        !aexpr.children[0] || aexpr.return_type.id() != LogicalTypeId::HUGEINT) {
        return false;
    }
    const Expression *in =
        ResolveExprThroughProjections(*aexpr.children[0], chain.projections, false, 0);
    in = StripNonTryCasts(in);
    if (!in || in->GetExpressionClass() != ExpressionClass::BOUND_FUNCTION ||
        !IsSignedFixedWidthInteger(in->return_type)) {
        return false;
    }
    const auto &fn = in->Cast<BoundFunctionExpression>();
    const string op_name = CanonicalFuncName(fn);
    if ((op_name != "+" && op_name != "-") || fn.children.size() != 2u ||
        !fn.children[0] || !fn.children[1]) {
        return false;
    }
    int64_t offset = 0LL;
    if (op_name == "+" && TryGetLinearOffsetConstant(fn.children[0].get(), offset) &&
        TryResolveRawSignedColumnSlot(*fn.children[1], chain, scan, out_slot)) {
        out_const = offset;
        return true;
    }
    if (TryGetLinearOffsetConstant(fn.children[1].get(), offset) &&
        TryResolveRawSignedColumnSlot(*fn.children[0], chain, scan, out_slot)) {
        if (op_name == "-") {
            if (offset == std::numeric_limits<int64_t>::min()) return false;
            offset = -offset;
        }
        out_const = offset;
        return true;
    }
    return false;
}


} // namespace tzdb_cpu_lower_detail
} // namespace tenzza
} // namespace duckdb
