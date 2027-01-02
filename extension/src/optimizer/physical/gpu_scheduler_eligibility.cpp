// SPDX-License-Identifier: Apache-2.0
// Static deterministic GPU-Based Scheduler eligibility classifier ([OWNER:OPTIMIZER_ROUTE]).
// Identical under both Tier1Base (DS=1) and Tier2Spec (DS=0); zero executor/ includes;
// zero table data I/O (metadata/handle inspection only); SC-08 CanonicalFuncName compliant.
// Strict -std=c++11.

#include "optimizer/physical/gpu_scheduler_eligibility.hpp"

#include "compat/duckdb_host_cast.hpp"
#include "plan/func_alias_canonical.hpp"
#include "plan/gpu_capability_contract.hpp"
#include "planner/expr_ast_analysis.hpp"
#include "storage/tzdb_store.hpp"
#include "storage/tzdb_table_function.hpp"

#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/function/table/table_scan.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/main/config.hpp"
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
#include "duckdb/planner/filter/expression_filter.hpp"
#include "duckdb/planner/filter/in_filter.hpp"
#include "duckdb/planner/filter/optional_filter.hpp"
#include "duckdb/storage/data_table.hpp"
#include "duckdb/transaction/local_storage.hpp"

#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace duckdb {
namespace tenzza {

namespace {

static const int kMaxTreeDepth = 128, kMaxExprDepth = 48, kMaxTableFilterDepth = 16;
static const uint32_t kMaxGpuSchedGroupKeys = 4u, kMaxGpuSchedAggSlots = 16u;
static const uint32_t kMaxGpuSchedPreds = 32u, kMaxGpuSchedFilterCols = 16u, kMaxGpuSchedPayloadCols = 16u;
static const uint64_t kHighNdvSpillCandidateGroups = 4000000ULL;

std::string MakeRouteReason(const std::string &tag) { return std::string(OwnerTag(OwnerComponent::OptimizerRoute)) + " " + tag; }
bool RejectRoute(std::string &r, const char *tag) { r = MakeRouteReason(tag); return false; }
bool IsVarcharOrBlobType(const LogicalType &lt) { return lt.id() == LogicalTypeId::VARCHAR || lt.id() == LogicalTypeId::BLOB; }
bool IsFloatingType(const LogicalType &lt) { return lt.id() == LogicalTypeId::FLOAT || lt.id() == LogicalTypeId::DOUBLE; }
bool IsNestedSqlType(const LogicalType &lt) {
    const auto id = lt.id();
    return id == LogicalTypeId::LIST || id == LogicalTypeId::STRUCT || id == LogicalTypeId::MAP ||
           id == LogicalTypeId::ARRAY || id == LogicalTypeId::UNION;
}
bool IsDecimal64OrNarrow(const LogicalType &lt) {
    if (lt.id() != LogicalTypeId::DECIMAL) return false;
    const auto pt = lt.InternalType();
    return pt == PhysicalType::INT16 || pt == PhysicalType::INT32 || pt == PhysicalType::INT64;
}
bool IsGpuSchedFixedWidthType(const LogicalType &lt) {
    switch (lt.id()) {
    case LogicalTypeId::BOOLEAN: case LogicalTypeId::TINYINT: case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER: case LogicalTypeId::BIGINT: case LogicalTypeId::UTINYINT:
    case LogicalTypeId::USMALLINT: case LogicalTypeId::UINTEGER: case LogicalTypeId::UBIGINT:
    case LogicalTypeId::FLOAT: case LogicalTypeId::DOUBLE: case LogicalTypeId::DATE:
    case LogicalTypeId::TIMESTAMP: case LogicalTypeId::TIMESTAMP_SEC:
    case LogicalTypeId::TIMESTAMP_MS: case LogicalTypeId::TIMESTAMP_NS: return true;
    default: return IsDecimal64OrNarrow(lt);
    }
}
bool IsSipBuildPayloadSignedI64Type(const LogicalType &lt) {
    if (IsFloatingType(lt) || lt.id() == LogicalTypeId::UBIGINT) return false;
    return IsGpuSchedFixedWidthType(lt);
}
bool IsGpuSchedAggResultScalarType(const LogicalType &lt) {
    return IsGpuSchedFixedWidthType(lt) || lt.id() == LogicalTypeId::HUGEINT ||
           lt.id() == LogicalTypeId::UHUGEINT ||
           (lt.id() == LogicalTypeId::DECIMAL && lt.InternalType() == PhysicalType::INT128);
}
bool IsGpuSchedNumericType(const LogicalType &lt) {
    switch (lt.id()) {
    case LogicalTypeId::TINYINT: case LogicalTypeId::SMALLINT: case LogicalTypeId::INTEGER:
    case LogicalTypeId::BIGINT: case LogicalTypeId::UTINYINT: case LogicalTypeId::USMALLINT:
    case LogicalTypeId::UINTEGER: case LogicalTypeId::UBIGINT: case LogicalTypeId::FLOAT:
    case LogicalTypeId::DOUBLE: return true;
    default: return IsDecimal64OrNarrow(lt);
    }
}
bool HasNonBinaryVarcharCollation(const LogicalType &lt) {
    if (lt.id() != LogicalTypeId::VARCHAR) return false;
    const std::string coll = StringUtil::Lower(StringType::GetCollation(lt));
    return !coll.empty() && coll != "binary" && coll != "posix" && coll != "c";
}
bool IsLosslessIntegralCompressShellName(const std::string &c) {
    return c.compare(0u, 29u, "__internal_compress_integral_") == 0 ||
           c.compare(0u, 31u, "__internal_decompress_integral_") == 0;
}
const Expression *UnwrapDirectColRefOrCompressShell(const Expression &expr, int depth) {
    if (depth > 8 || expr.HasSubquery() || expr.IsVolatile()) return nullptr;
    const auto cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) return (expr.Cast<BoundColumnRefExpression>().depth == 0) ? &expr : nullptr;
    if (cls == ExpressionClass::BOUND_REF) return &expr;
    if (cls == ExpressionClass::BOUND_FUNCTION) {
        const auto &fn = expr.Cast<BoundFunctionExpression>();
        if (fn.function.stability == FunctionStability::CONSISTENT && !fn.children.empty() &&
            fn.children[0] && IsLosslessIntegralCompressShellName(CanonicalFuncName(fn))) {
            return UnwrapDirectColRefOrCompressShell(*fn.children[0], depth + 1);
        }
    }
    return nullptr;
}
bool IsAllowedExtractDatePart(const std::string &p) {
    return p == "year" || p == "month" || p == "day" || p == "hour" || p == "minute" ||
           p == "second" || p == "quarter" || p == "dow" || p == "doy" || p == "week" || p == "epoch";
}
bool IsAllowedDateTruncPart(const std::string &p) {
    return p == "second" || p == "minute" || p == "hour" || p == "day" || p == "week" ||
           p == "month" || p == "quarter" || p == "year";
}
bool IsAllowedFixedE3FunctionName(const std::string &c) {
    if (IsLosslessIntegralCompressShellName(c)) return true;
    return c == "+" || c == "-" || c == "*" || c == "/" || c == "//" || c == "%" || c == "abs" ||
           c == "negate" || c == "ceil" || c == "floor" || c == "round" || c == "trunc" ||
           c == "sqrt" || c == "ln" || c == "log" || c == "log10" || c == "exp" || c == "pow" ||
           c == "power" || c == "mod" || c == "greatest" || c == "least" || c == "coalesce" ||
           c == "nullif" || c == "year" || c == "month" || c == "day" || c == "hour" ||
           c == "minute" || c == "second" || c == "quarter" || c == "dow" || c == "doy" ||
           c == "week" || c == "dayofweek" || c == "dayofyear" || c == "dayofmonth" ||
           c == "weekofyear" || c == "epoch" || c == "extract" || c == "date_part" ||
           c == "date_trunc" || c == "&" || c == "|" || c == "^" || c == "<<" || c == ">>";
}

bool ValidateFixedScalarExprRec(const Expression &expr, bool allow_agg_i128, std::string &r, int depth) {
    if (depth > kMaxExprDepth) return RejectRoute(r, "expression_depth_exceeded");
    if (expr.HasSubquery()) return RejectRoute(r, "subquery_expression_not_supported");
    if (expr.IsVolatile()) return RejectRoute(r, "volatile_expression_not_supported");
    if (HasNonBinaryVarcharCollation(expr.return_type)) return RejectRoute(r, "non_binary_collation_not_supported");
    if (IsNestedSqlType(expr.return_type)) return RejectRoute(r, "nested_type_expression_not_supported");
    const bool type_ok = allow_agg_i128 ? IsGpuSchedAggResultScalarType(expr.return_type)
                                        : IsGpuSchedFixedWidthType(expr.return_type);
    switch (expr.GetExpressionClass()) {
    case ExpressionClass::BOUND_CONSTANT: {
        const auto &ce = expr.Cast<BoundConstantExpression>();
        if (ce.value.IsNull() || expr.return_type.id() == LogicalTypeId::SQLNULL) return true;
        return type_ok ? true : RejectRoute(r, "non_fixed_constant_not_supported");
    }
    case ExpressionClass::BOUND_COLUMN_REF:
        if (expr.Cast<BoundColumnRefExpression>().depth != 0) return RejectRoute(r, "correlated_column_ref_not_supported");
        return type_ok ? true : RejectRoute(r, "non_fixed_column_ref_not_supported");
    case ExpressionClass::BOUND_REF:
        return type_ok ? true : RejectRoute(r, "non_fixed_bound_ref_not_supported");
    case ExpressionClass::BOUND_CAST: {
        const auto &bc = expr.Cast<BoundCastExpression>();
        if (bc.try_cast) return RejectRoute(r, "try_cast_expression_not_supported");
        if (!type_ok || !bc.child) return RejectRoute(r, "unsupported_cast_type");
        return ValidateFixedScalarExprRec(*bc.child, allow_agg_i128, r, depth + 1);
    }
    case ExpressionClass::BOUND_COMPARISON: {
        const auto &cmp = expr.Cast<BoundComparisonExpression>();
        const auto et = cmp.GetExpressionType();
        if (et != ExpressionType::COMPARE_EQUAL && et != ExpressionType::COMPARE_NOTEQUAL &&
            et != ExpressionType::COMPARE_LESSTHAN && et != ExpressionType::COMPARE_LESSTHANOREQUALTO &&
            et != ExpressionType::COMPARE_GREATERTHAN && et != ExpressionType::COMPARE_GREATERTHANOREQUALTO) {
            return RejectRoute(r, "unsupported_comparison_op");
        }
        if (!cmp.left || !cmp.right) return RejectRoute(r, "null_comparison_operand");
        if (IsVarcharOrBlobType(cmp.left->return_type) || IsVarcharOrBlobType(cmp.right->return_type)) {
            return RejectRoute(r, "varchar_filter_predicate_not_supported");
        }
        return ValidateFixedScalarExprRec(*cmp.left, allow_agg_i128, r, depth + 1) &&
               ValidateFixedScalarExprRec(*cmp.right, allow_agg_i128, r, depth + 1);
    }
    case ExpressionClass::BOUND_BETWEEN: {
        const auto &bt = expr.Cast<BoundBetweenExpression>();
        if (!bt.input || !bt.lower || !bt.upper) return RejectRoute(r, "null_between_operand");
        if (IsVarcharOrBlobType(bt.input->return_type)) return RejectRoute(r, "varchar_between_predicate_not_supported");
        return ValidateFixedScalarExprRec(*bt.input, allow_agg_i128, r, depth + 1) &&
               ValidateFixedScalarExprRec(*bt.lower, allow_agg_i128, r, depth + 1) &&
               ValidateFixedScalarExprRec(*bt.upper, allow_agg_i128, r, depth + 1);
    }
    case ExpressionClass::BOUND_CONJUNCTION: {
        const auto &cj = expr.Cast<BoundConjunctionExpression>();
        for (size_t i = 0u; i < cj.children.size(); ++i)
            if (!cj.children[i] || !ValidateFixedScalarExprRec(*cj.children[i], allow_agg_i128, r, depth + 1)) return false;
        return true;
    }
    case ExpressionClass::BOUND_OPERATOR: {
        const auto &op = expr.Cast<BoundOperatorExpression>();
        const auto et = op.GetExpressionType();
        if (et == ExpressionType::OPERATOR_IS_NULL || et == ExpressionType::OPERATOR_IS_NOT_NULL) {
            if (op.children.size() != 1u || !op.children[0]) return RejectRoute(r, "malformed_null_check_predicate");
            const Expression &arg = *op.children[0];
            if (arg.HasSubquery() || arg.IsVolatile() || IsNestedSqlType(arg.return_type))
                return RejectRoute(r, "unsupported_null_check_operand");
            if (IsVarcharOrBlobType(arg.return_type) &&
                (arg.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF ||
                 arg.GetExpressionClass() == ExpressionClass::BOUND_REF)) return true;
            return ValidateFixedScalarExprRec(arg, allow_agg_i128, r, depth + 1);
        }
        if (et == ExpressionType::OPERATOR_NOT) {
            if (op.children.size() != 1u || !op.children[0]) return RejectRoute(r, "malformed_not_predicate");
            return ValidateFixedScalarExprRec(*op.children[0], allow_agg_i128, r, depth + 1);
        }
        if (et == ExpressionType::COMPARE_IN || et == ExpressionType::COMPARE_NOT_IN) {
            if (op.children.size() < 2u || !op.children[0]) return RejectRoute(r, "malformed_in_predicate");
            if (IsVarcharOrBlobType(op.children[0]->return_type)) return RejectRoute(r, "varchar_in_predicate_not_supported");
            if (IsFloatingType(op.children[0]->return_type)) return RejectRoute(r, "floating_in_predicate_not_supported");
            if (!ValidateFixedScalarExprRec(*op.children[0], allow_agg_i128, r, depth + 1)) return false;
            for (size_t i = 1u; i < op.children.size(); ++i) {
                if (!op.children[i] || op.children[i]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT)
                    return RejectRoute(r, "non_constant_in_list_not_supported");
                if (IsFloatingType(op.children[i]->return_type)) return RejectRoute(r, "floating_in_predicate_not_supported");
                if (!ValidateFixedScalarExprRec(*op.children[i], allow_agg_i128, r, depth + 1)) return false;
            }
            return true;
        }
        if (et == ExpressionType::OPERATOR_COALESCE) {
            if (!type_ok) return RejectRoute(r, "non_fixed_coalesce_not_supported");
            for (size_t i = 0u; i < op.children.size(); ++i)
                if (!op.children[i] || !ValidateFixedScalarExprRec(*op.children[i], allow_agg_i128, r, depth + 1)) return false;
            return true;
        }
        return RejectRoute(r, "unsupported_operator_expression");
    }
    case ExpressionClass::BOUND_CASE: {
        if (!type_ok) return RejectRoute(r, "non_fixed_case_expression_not_supported");
        const auto &ce = expr.Cast<BoundCaseExpression>();
        for (size_t i = 0u; i < ce.case_checks.size(); ++i) {
            if (!ce.case_checks[i].when_expr || !ce.case_checks[i].then_expr) return RejectRoute(r, "null_case_branch");
            if (!ValidateFixedScalarExprRec(*ce.case_checks[i].when_expr, allow_agg_i128, r, depth + 1) ||
                !ValidateFixedScalarExprRec(*ce.case_checks[i].then_expr, allow_agg_i128, r, depth + 1)) return false;
        }
        return !ce.else_expr || ValidateFixedScalarExprRec(*ce.else_expr, allow_agg_i128, r, depth + 1);
    }
    case ExpressionClass::BOUND_FUNCTION: {
        const auto &fn = expr.Cast<BoundFunctionExpression>();
        if (fn.function.stability != FunctionStability::CONSISTENT) return RejectRoute(r, "non_deterministic_function_not_supported");
        const std::string cname = CanonicalFuncName(fn);
        if (!type_ok || !IsAllowedFixedE3FunctionName(cname)) {
            r = MakeRouteReason("unsupported_scalar_function_" + cname); return false;
        }
        const bool is_ext = (cname == "extract" || cname == "date_part"), is_dt = (cname == "date_trunc");
        if (is_ext || is_dt) {
            if (fn.children.size() != 2u || !fn.children[0] || !fn.children[1] ||
                fn.children[0]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT ||
                fn.children[0]->return_type.id() != LogicalTypeId::VARCHAR) return RejectRoute(r, "unsupported_temporal_part");
            const auto &pce = fn.children[0]->Cast<BoundConstantExpression>();
            if (pce.value.IsNull()) return RejectRoute(r, "unsupported_temporal_part");
            const std::string part = StringUtil::Lower(pce.value.ToString());
            if (!(is_dt ? IsAllowedDateTruncPart(part) : IsAllowedExtractDatePart(part)))
                return RejectRoute(r, "unsupported_temporal_part");
            return ValidateFixedScalarExprRec(*fn.children[1], allow_agg_i128, r, depth + 1);
        }
        for (size_t i = 0u; i < fn.children.size(); ++i)
            if (!fn.children[i] || !ValidateFixedScalarExprRec(*fn.children[i], allow_agg_i128, r, depth + 1)) return false;
        return true;
    }
    default: return RejectRoute(r, "unsupported_expression_class");
    }
}

bool ValidateFilterPredicateExpr(const Expression &expr, std::string &r) {
    plan::ExprCapabilityOptions cap_opts; cap_opts.reject_volatile = true;
    std::string cap_r;
    if (plan::ClassifyExprGpuCapability(expr, &cap_r, cap_opts) != plan::ExprGpuCapability::NATIVE_GPU)
        return RejectRoute(r, "unsupported_gpu_filter_expression");
    return ValidateFixedScalarExprRec(expr, false, r, 0);
}

bool ResolveScanFilterColType(const ExecNode &scan, idx_t fk, LogicalType &out) {
    const bool ds = (scan.kind == ExecNodeKind::DIRECT_STORAGE_SCAN);
    const auto &cids = (ds && !scan.direct_storage.column_ids.empty()) ? scan.direct_storage.column_ids : scan.column_ids;
    const auto &rts = (ds && !scan.direct_storage.returned_types.empty()) ? scan.direct_storage.returned_types : scan.scan_returned_types;
    const auto &pids = (ds && !scan.direct_storage.projection_ids.empty()) ? scan.direct_storage.projection_ids : scan.projection_ids;
    if (fk < cids.size()) {
        if (cids[fk].IsRowIdColumn() || cids[fk].IsVirtualColumn() || cids[fk].IsEmptyColumn()) return false;
        const idx_t pc = cids[fk].GetPrimaryIndex();
        if (pc < rts.size()) { out = rts[pc]; return true; }
        return false;
    }
    if (!cids.empty()) return false;
    if (!pids.empty()) {
        for (size_t i = 0u; i < pids.size() && i < scan.output_types.size(); ++i)
            if (pids[i] == fk) { out = scan.output_types[i]; return true; }
    } else if (fk < scan.output_types.size()) { out = scan.output_types[fk]; return true; }
    return false;
}

bool ValidateTableFilterRec(const TableFilter &tf, const LogicalType &ct, uint32_t &cnt, std::string &r, int depth) {
    if (depth > kMaxTableFilterDepth) return RejectRoute(r, "table_filter_depth_exceeded");
    auto bump = [&]() { return (++cnt <= kMaxGpuSchedPreds) ? true : RejectRoute(r, "predicate_count_exceeds_32"); };
    switch (tf.filter_type) {
    case TableFilterType::CONSTANT_COMPARISON: {
        const auto &cf = tf.Cast<ConstantFilter>(); const auto et = cf.comparison_type;
        if (et != ExpressionType::COMPARE_EQUAL && et != ExpressionType::COMPARE_NOTEQUAL &&
            et != ExpressionType::COMPARE_LESSTHAN && et != ExpressionType::COMPARE_LESSTHANOREQUALTO &&
            et != ExpressionType::COMPARE_GREATERTHAN && et != ExpressionType::COMPARE_GREATERTHANOREQUALTO)
            return RejectRoute(r, "unsupported_table_filter_comparison");
        if (IsVarcharOrBlobType(cf.constant.type()) || IsVarcharOrBlobType(ct)) return RejectRoute(r, "varchar_filter_predicate_not_supported");
        if (!IsGpuSchedFixedWidthType(cf.constant.type()) || !IsGpuSchedFixedWidthType(ct)) return RejectRoute(r, "non_fixed_table_filter_not_supported");
        return bump();
    }
    case TableFilterType::IS_NULL: case TableFilterType::IS_NOT_NULL:
        return IsNestedSqlType(ct) ? RejectRoute(r, "nested_null_filter_not_supported") : bump();
    case TableFilterType::IN_FILTER: {
        const auto &inf = tf.Cast<InFilter>();
        if (IsVarcharOrBlobType(ct)) return RejectRoute(r, "varchar_in_filter_not_supported");
        if (IsFloatingType(ct)) return RejectRoute(r, "floating_in_filter_not_supported");
        if (!IsGpuSchedFixedWidthType(ct)) return RejectRoute(r, "non_fixed_in_filter_not_supported");
        for (size_t i = 0u; i < inf.values.size(); ++i) {
            if (inf.values[i].IsNull()) continue;
            if (IsFloatingType(inf.values[i].type())) return RejectRoute(r, "floating_in_filter_not_supported");
            if (!IsGpuSchedFixedWidthType(inf.values[i].type())) return RejectRoute(r, "non_fixed_in_filter_value");
        }
        return bump();
    }
    case TableFilterType::CONJUNCTION_AND: {
        const auto &af = tf.Cast<ConjunctionAndFilter>();
        for (size_t i = 0u; i < af.child_filters.size(); ++i)
            if (af.child_filters[i] && !ValidateTableFilterRec(*af.child_filters[i], ct, cnt, r, depth + 1)) return false;
        return true;
    }
    case TableFilterType::CONJUNCTION_OR: {
        const auto &of = tf.Cast<ConjunctionOrFilter>();
        for (size_t i = 0u; i < of.child_filters.size(); ++i)
            if (of.child_filters[i] && !ValidateTableFilterRec(*of.child_filters[i], ct, cnt, r, depth + 1)) return false;
        return true;
    }
    case TableFilterType::OPTIONAL_FILTER: {
        const auto &opt = tf.Cast<OptionalFilter>();
        return !opt.child_filter || ValidateTableFilterRec(*opt.child_filter, ct, cnt, r, depth + 1);
    }
    case TableFilterType::EXPRESSION_FILTER: {
        const auto &ef = tf.Cast<ExpressionFilter>();
        return !ef.expr || (ValidateFilterPredicateExpr(*ef.expr, r) && bump());
    }
    default: return RejectRoute(r, "unsupported_table_filter_type");
    }
}

bool HasUncommittedLocalStorageSafe(ClientContext *ctx, DuckTableEntry &dt) {
    if (!ctx || !ctx->transaction.HasActiveTransaction()) return false;
    try { return LocalStorage::Get(*ctx, dt.catalog).Find(dt.GetStorage()); } catch (...) { return true; }
}

std::shared_ptr<TzdbTableHandle> ResolveTzdbHandleForScan(ClientContext *ctx, const ExecNode &scan) {
    if (scan.kind == ExecNodeKind::DIRECT_STORAGE_SCAN) {
        if (scan.direct_storage.bind_data) { auto tz = GetTzdbHandleFromBindData(scan.direct_storage.bind_data.get()); if (tz) return tz; }
        return scan.bind_data ? GetTzdbHandleFromBindData(scan.bind_data.get()) : std::shared_ptr<TzdbTableHandle>();
    }
    if (scan.kind != ExecNodeKind::SEQ_SCAN || !scan.bind_data) return {};
    if (auto tz = GetTzdbHandleFromBindData(scan.bind_data.get())) return tz;
    const auto *ts = TryAsTableScanBindData(scan.table_function, scan.bind_data.get());
    auto *dt = ts ? TryAsDuckTableEntry(&const_cast<TableCatalogEntry &>(ts->table)) : nullptr;
    if (!dt || HasUncommittedLocalStorageSafe(ctx, *dt)) return {};
    try {
        return (ctx && ctx->transaction.HasActiveTransaction()) ? TzdbRegistry::Instance().FindForDuckTable(*ctx, *dt)
                                                              : TzdbRegistry::Instance().FindForDuckTable(*dt);
    } catch (...) { return {}; }
}

uint64_t PackBindingKey(const ColumnBinding &b) { return (static_cast<uint64_t>(b.table_index) << 32) ^ static_cast<uint64_t>(b.column_index); }
void CollectExprFilterColsRec(const Expression &expr, std::unordered_set<uint64_t> &cols_out, int depth) {
    if (depth > kMaxExprDepth) return;
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) { cols_out.insert(PackBindingKey(expr.Cast<BoundColumnRefExpression>().binding)); return; }
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_REF) { cols_out.insert(static_cast<uint64_t>(expr.Cast<BoundReferenceExpression>().index)); return; }
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &ch) { CollectExprFilterColsRec(ch, cols_out, depth + 1); });
}

bool ValidateProjectionAboveScan(const ExecNode &proj, bool allow_computed, std::string &r) {
    for (size_t i = 0u; i < proj.expressions.size(); ++i) {
        if (!proj.expressions[i]) return RejectRoute(r, "null_projection_expr");
        const Expression &e = *proj.expressions[i];
        if (e.HasSubquery() || e.IsVolatile()) return RejectRoute(r, "volatile_or_subquery_projection");
        if (HasNonBinaryVarcharCollation(e.return_type)) return RejectRoute(r, "non_binary_collation_not_supported");
        if (IsNestedSqlType(e.return_type)) return RejectRoute(r, "nested_type_projection_not_supported");
        if (UnwrapDirectColRefOrCompressShell(e, 0) == nullptr) {
            if (!allow_computed || !ValidateFixedScalarExprRec(e, false, r, 0))
                return RejectRoute(r, "computed_pre_agg_projection_not_supported");
        }
    }
    return true;
}

bool ValidateProjectionAboveAgg(const ExecNode &proj, bool allow_varchar_out, std::string &r) {
    for (size_t i = 0u; i < proj.expressions.size(); ++i) {
        if (!proj.expressions[i]) return RejectRoute(r, "null_top_projection_expr");
        const Expression &e = *proj.expressions[i];
        if (IsVarcharOrBlobType(e.return_type)) {
            if (allow_varchar_out && !HasNonBinaryVarcharCollation(e.return_type) &&
                UnwrapDirectColRefOrCompressShell(e, 0) != nullptr) continue;
            return RejectRoute(r, "varchar_output_projection_not_supported");
        }
        if (!ValidateFixedScalarExprRec(e, true, r, 0)) return false;
    }
    return true;
}

bool ValidateTzdbScanChain(ClientContext *ctx, ExecNode &subroot, bool allow_computed_proj,
                           std::vector<ExecNode *> &chain_out, bool &has_filters_out,
                           std::shared_ptr<TzdbTableHandle> *tz_out, std::string &r) {
    has_filters_out = false;
    ExecNode *cur = &subroot;
    uint32_t pred_count = 0u;
    std::unordered_set<uint64_t> filter_col_keys;
    for (int steps = 0; cur && steps < kMaxTreeDepth; ++steps) {
        chain_out.push_back(cur);
        if (cur->kind == ExecNodeKind::PROJECTION) {
            if (!ValidateProjectionAboveScan(*cur, allow_computed_proj, r)) return false;
            if (cur->children.size() != 1u || !cur->children[0]) return RejectRoute(r, "malformed_projection_child");
            cur = cur->children[0].get(); continue;
        }
        if (cur->kind == ExecNodeKind::FILTER) {
            for (size_t i = 0u; i < cur->expressions.size(); ++i) {
                if (!cur->expressions[i]) return RejectRoute(r, "null_filter_predicate");
                if (!ValidateFilterPredicateExpr(*cur->expressions[i], r)) return false;
                if (++pred_count > kMaxGpuSchedPreds) return RejectRoute(r, "predicate_count_exceeds_32");
                CollectExprFilterColsRec(*cur->expressions[i], filter_col_keys, 0);
            }
            if (cur->children.size() != 1u || !cur->children[0]) return RejectRoute(r, "malformed_filter_child");
            cur = cur->children[0].get(); continue;
        }
        if (cur->kind == ExecNodeKind::SEQ_SCAN || cur->kind == ExecNodeKind::DIRECT_STORAGE_SCAN) {
            auto tz = ResolveTzdbHandleForScan(ctx, *cur);
            if (!tz) return RejectRoute(r, "non_tzdb_table_source");
            if (tz_out) *tz_out = tz;
            const bool ds = (cur->kind == ExecNodeKind::DIRECT_STORAGE_SCAN);
            const TableFilterSet *tfs = (ds && cur->direct_storage.table_filters) ? cur->direct_storage.table_filters.get() : cur->table_filters.get();
            if (tfs) {
                for (auto it = tfs->filters.begin(); it != tfs->filters.end(); ++it) {
                    if (!it->second) continue;
                    LogicalType ct(LogicalTypeId::INVALID);
                    if (!ResolveScanFilterColType(*cur, it->first, ct)) return RejectRoute(r, "virtual_or_unresolvable_filter_col");
                    if (!ValidateTableFilterRec(*it->second, ct, pred_count, r, 0)) return false;
                    filter_col_keys.insert(static_cast<uint64_t>(it->first));
                }
            }
            for (size_t i = 0u; i < cur->expressions.size(); ++i) {
                if (!cur->expressions[i]) continue;
                if (!ValidateFilterPredicateExpr(*cur->expressions[i], r)) return false;
                if (++pred_count > kMaxGpuSchedPreds) return RejectRoute(r, "predicate_count_exceeds_32");
                CollectExprFilterColsRec(*cur->expressions[i], filter_col_keys, 0);
            }
            if (filter_col_keys.size() > kMaxGpuSchedFilterCols) return RejectRoute(r, "filter_column_count_exceeds_16");
            const auto &cids = (ds && !cur->direct_storage.column_ids.empty()) ? cur->direct_storage.column_ids : cur->column_ids;
            uint32_t phys = 0u;
            for (size_t i = 0u; i < cids.size(); ++i) {
                if (cids[i].IsEmptyColumn()) continue;
                if (cids[i].IsRowIdColumn() || cids[i].IsVirtualColumn()) return RejectRoute(r, "virtual_or_rowid_column_not_supported");
                const idx_t ci = cids[i].GetPrimaryIndex();
                if (ci >= tz->num_cols() || tz->ColumnHasRefChunks(static_cast<uint32_t>(ci))) return RejectRoute(r, "tzdb_ref_codec_not_supported");
                ++phys;
            }
            if (phys > kMaxGpuSchedPayloadCols) return RejectRoute(r, "payload_column_count_exceeds_16");
            has_filters_out = (pred_count > 0u);
            return true;
        }
        return RejectRoute(r, cur->kind == ExecNodeKind::AGGREGATE ? "nested_aggregate_not_supported" : "unsupported_scan_chain_operator");
    }
    return RejectRoute(r, "scan_chain_depth_exceeded");
}

bool ValidateAggregateNode(const ExecNode &agg, bool allow_stage_ir_ext, std::string &r) {
    const bool partial_set = (agg.grouping_sets.size() == 1u && agg.grouping_sets[0].size() != agg.groups.size());
    if (agg.has_grouping_sets || agg.grouping_sets.size() > 1u || !agg.grouping_functions.empty() || partial_set)
        return RejectRoute(r, "grouping_sets_not_supported");
    if (agg.has_agg_filters) return RejectRoute(r, "aggregate_filter_clause_not_supported");
    if (agg.is_scalar_subquery_error_guard) return RejectRoute(r, "scalar_subquery_guard_not_supported");
    if (agg.groups.size() > kMaxGpuSchedGroupKeys) return RejectRoute(r, "group_key_count_exceeds_4");

    for (size_t g = 0u; g < agg.groups.size(); ++g) {
        if (!agg.groups[g]) return RejectRoute(r, "null_group_key_expr");
        const Expression &ge = *agg.groups[g];
        if (IsVarcharOrBlobType(ge.return_type)) {
            if (!(allow_stage_ir_ext && ge.return_type.id() == LogicalTypeId::VARCHAR &&
                  !HasNonBinaryVarcharCollation(ge.return_type) &&
                  UnwrapDirectColRefOrCompressShell(ge, 0) != nullptr)) {
                return RejectRoute(r, "varchar_group_key_requires_string_output");
            }
            continue;
        }
        if (!IsGpuSchedFixedWidthType(ge.return_type)) return RejectRoute(r, "unsupported_group_key_type");
        const Expression *inner = UnwrapDirectColRefOrCompressShell(ge, 0);
        if (!inner) return RejectRoute(r, "computed_group_key_not_supported");
        if (IsVarcharOrBlobType(inner->return_type)) return RejectRoute(r, "varchar_group_key_requires_string_output");
        if (!IsGpuSchedFixedWidthType(inner->return_type)) return RejectRoute(r, "unsupported_group_key_type");
    }
    if (agg.expressions.empty()) return RejectRoute(r, "empty_aggregate_list_distinct_only");

    uint32_t slots = 0u;
    for (size_t i = 0u; i < agg.expressions.size(); ++i) {
        if (!agg.expressions[i] || agg.expressions[i]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE)
            return RejectRoute(r, "non_aggregate_expression_in_agg");
        const auto &ba = agg.expressions[i]->Cast<BoundAggregateExpression>();
        if (ba.IsDistinct()) return RejectRoute(r, "distinct_aggregate_not_supported");
        if (ba.filter) return RejectRoute(r, "aggregate_filter_clause_not_supported");
        if (ba.order_bys && !ba.order_bys->orders.empty()) return RejectRoute(r, "ordered_aggregate_not_supported");
        const std::string cname = CanonicalFuncName(ba);
        if (cname == "count_star") {
            if (!ba.children.empty()) return RejectRoute(r, "unsupported_count_star_arity");
            slots += 1u;
        } else if (cname == "count") {
            if (ba.children.empty()) { slots += 1u; }
            else if (ba.children.size() == 1u && ba.children[0]) {
                const Expression &arg = *ba.children[0];
                if (arg.HasSubquery() || arg.IsVolatile() || IsNestedSqlType(arg.return_type) || HasNonBinaryVarcharCollation(arg.return_type))
                    return RejectRoute(r, "unsupported_count_arg_expression");
                const Expression *in = UnwrapDirectColRefOrCompressShell(arg, 0);
                if (!in) return RejectRoute(r, "computed_agg_input_not_supported");
                if (!IsVarcharOrBlobType(in->return_type) && !IsGpuSchedFixedWidthType(in->return_type))
                    return RejectRoute(r, "unsupported_count_arg_expression");
                slots += 1u;
            } else return RejectRoute(r, "unsupported_count_arity");
        } else if (cname == "sum" || cname == "sum_no_overflow" || cname == "avg" || cname == "min" || cname == "max") {
            const bool need_num = (cname != "min" && cname != "max");
            if (ba.children.size() != 1u || !ba.children[0])
                return RejectRoute(r, cname == "avg" ? "unsupported_avg_arity" : (need_num ? "unsupported_sum_arity" : "unsupported_minmax_arity"));
            const Expression &arg = *ba.children[0];
            const Expression *in = UnwrapDirectColRefOrCompressShell(arg, 0);
            if (!in) {
                if (!allow_stage_ir_ext || !ValidateFixedScalarExprRec(arg, false, r, 0))
                    return RejectRoute(r, "computed_agg_input_not_supported");
            }
            const bool ok_t = need_num
                ? (IsGpuSchedNumericType(arg.return_type) && (!in || IsGpuSchedNumericType(in->return_type)))
                : (IsGpuSchedFixedWidthType(arg.return_type) && (!in || IsGpuSchedFixedWidthType(in->return_type)));
            if (!ok_t) return RejectRoute(r, cname == "avg" ? "unsupported_avg_input_type" : (need_num ? "unsupported_sum_input_type" : "unsupported_minmax_input_type"));
            slots += (cname == "avg") ? 2u : 1u;
        } else { r = MakeRouteReason("unsupported_aggregate_function_" + cname); return false; }
        if (slots > kMaxGpuSchedAggSlots) return RejectRoute(r, "aggregate_count_exceeds_16");
    }
    for (size_t i = 0u; i < agg.extended_agg_specs.size(); ++i) {
        const auto &es = agg.extended_agg_specs[i];
        if (es.is_distinct || es.has_filter || es.is_quantile || es.is_m4_general_agg || es.has_order_arg)
            return RejectRoute(r, "extended_aggregate_not_supported");
    }
    return true;
}

bool IsNullsFirstOrder(ClientContext *ctx, const ExecOrderSpec &ord) {
    if (ord.null_order == OrderByNullType::NULLS_FIRST) return true;
    if (ord.null_order != OrderByNullType::ORDER_DEFAULT || !ctx) return false;
    const auto &o = DBConfig::GetConfig(*ctx).options;
    const bool desc = (ord.type == OrderType::DESCENDING) || (ord.type == OrderType::ORDER_DEFAULT && o.default_order_type == OrderType::DESCENDING);
    if (o.default_null_order == DefaultOrderByNullType::NULLS_LAST) return false;
    if (o.default_null_order == DefaultOrderByNullType::NULLS_FIRST_ON_ASC_LAST_ON_DESC) return !desc;
    if (o.default_null_order == DefaultOrderByNullType::NULLS_LAST_ON_ASC_FIRST_ON_DESC) return desc;
    return true;
}

bool TopNOrderResolvesToAggregateCol(const ExecNode &order_node, const std::vector<const ExecNode *> &mid_projs,
                                     const ExecNode &agg, size_t &agg_idx_out) {
    agg_idx_out = 0u;
    if (order_node.orders.size() != 1u || !order_node.orders[0].expression) return false;
    const Expression *expr = order_node.orders[0].expression.get();
    for (size_t i = 0u; i < mid_projs.size() && expr; ++i) {
        const ExecNode *proj = mid_projs[i];
        if (expr->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
            const auto &cr = expr->Cast<BoundColumnRefExpression>(); if (cr.depth != 0) return false;
            if (cr.binding.table_index == proj->table_index && cr.binding.column_index < proj->expressions.size() && proj->expressions[cr.binding.column_index])
                expr = proj->expressions[cr.binding.column_index].get();
        } else if (expr->GetExpressionClass() == ExpressionClass::BOUND_REF) {
            const idx_t idx = expr->Cast<BoundReferenceExpression>().index;
            expr = (idx < proj->expressions.size() && proj->expressions[idx]) ? proj->expressions[idx].get() : nullptr;
        } else return false;
    }
    if (!expr) return false;
    if (expr->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        const auto &cr = expr->Cast<BoundColumnRefExpression>(); if (cr.depth != 0) return false;
        if (cr.binding.table_index == agg.aggregate_index && cr.binding.column_index < agg.expressions.size()) { agg_idx_out = cr.binding.column_index; return true; }
        for (size_t p = agg.groups.size(); p < agg.output_bindings.size(); ++p)
            if (agg.output_bindings[p] == cr.binding && (p - agg.groups.size()) < agg.expressions.size()) { agg_idx_out = p - agg.groups.size(); return true; }
        return false;
    }
    if (expr->GetExpressionClass() == ExpressionClass::BOUND_REF) {
        const idx_t idx = expr->Cast<BoundReferenceExpression>().index;
        if (idx >= agg.groups.size() && (idx - agg.groups.size()) < agg.expressions.size()) { agg_idx_out = idx - agg.groups.size(); return true; }
    }
    return false;
}

bool ValidateSipJoinNode(ClientContext *ctx, ExecNode &join, std::vector<ExecNode *> &probe_chain_out, size_t &probe_side_out, std::string &r) {
    probe_side_out = 0u;
    if (join.kind != ExecNodeKind::COMPARISON_JOIN) return RejectRoute(r, "unsupported_join_kind_for_sip_probe");
    if (join.join_type != JoinType::INNER && join.join_type != JoinType::SEMI && join.join_type != JoinType::ANTI && join.join_type != JoinType::LEFT) return RejectRoute(r, "unsupported_join_type_for_sip_probe");
    if (join.children.size() != 2u || !join.children[0] || !join.children[1]) return RejectRoute(r, "malformed_join_children");
    if (join.join_predicate) return RejectRoute(r, "residual_join_predicate_not_supported");
    if (join.join_conditions.empty()) return RejectRoute(r, "empty_join_conditions");
    if (join.join_conditions.size() != 1u) return RejectRoute(r, "multi_key_join_not_supported");
    const auto &jc = join.join_conditions[0];
    if (jc.comparison != ExpressionType::COMPARE_EQUAL) return RejectRoute(r, "non_equi_join_condition");
    if (!jc.left || !jc.right) return RejectRoute(r, "null_join_key_expr");
    if (IsVarcharOrBlobType(jc.left->return_type) || IsVarcharOrBlobType(jc.right->return_type)) return RejectRoute(r, "varchar_join_key_not_supported");
    if (!IsGpuSchedFixedWidthType(jc.left->return_type) || !IsGpuSchedFixedWidthType(jc.right->return_type)) return RejectRoute(r, "non_fixed_join_key_not_supported");
    const Expression *li = UnwrapDirectColRefOrCompressShell(*jc.left, 0), *ri = UnwrapDirectColRefOrCompressShell(*jc.right, 0);
    if (!li || !ri) return RejectRoute(r, "computed_join_key_not_supported");
    if (!IsGpuSchedFixedWidthType(li->return_type) || !IsGpuSchedFixedWidthType(ri->return_type)) return RejectRoute(r, "non_fixed_join_key_not_supported");
    if (li->return_type != ri->return_type) return RejectRoute(r, "mismatched_join_key_types");
    std::vector<ExecNode *> lc; bool lf = false; std::string lr;
    if (ValidateTzdbScanChain(ctx, *join.children[0], false, lc, lf, nullptr, lr)) { probe_chain_out = std::move(lc); probe_side_out = 0u; return true; }
    if (join.join_type == JoinType::INNER) {
        std::vector<ExecNode *> rc; bool rf = false; std::string rr;
        if (ValidateTzdbScanChain(ctx, *join.children[1], false, rc, rf, nullptr, rr)) { probe_chain_out = std::move(rc); probe_side_out = 1u; return true; }
    }
    r = lr.empty() ? MakeRouteReason("no_tzdb_probe_side_for_sip_join") : lr; return false;
}

bool ValidateSipAggBuildPayloads(const ExecNode &agg, const std::vector<ExecNode *> &pre_projs, const ExecNode &join, size_t probe_side, std::string &r) {
    const size_t bside = 1u - probe_side;
    if (bside >= join.children.size() || !join.children[bside]) return RejectRoute(r, "malformed_join_children");
    const ExecNode &bc = *join.children[bside];
    std::unordered_map<uint64_t, LogicalType> bbinds;
    for (size_t i = 0u; i < bc.output_bindings.size() && i < bc.output_types.size(); ++i) bbinds[PackBindingKey(bc.output_bindings[i])] = bc.output_types[i];
    std::unordered_map<uint64_t, bool> ref_ok;
    auto inspect = [&](const Expression &raw) {
        const LogicalType ot = raw.return_type; const Expression *e = UnwrapDirectColRefOrCompressShell(raw, 0);
        for (size_t p = 0u; p < pre_projs.size() && e; ++p) {
            const ExecNode *pr = pre_projs[p];
            if (e->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
                const auto &cr = e->Cast<BoundColumnRefExpression>();
                if (cr.binding.table_index == pr->table_index && cr.binding.column_index < pr->expressions.size() && pr->expressions[cr.binding.column_index])
                    e = UnwrapDirectColRefOrCompressShell(*pr->expressions[cr.binding.column_index], 0);
            } else if (e->GetExpressionClass() == ExpressionClass::BOUND_REF) {
                const idx_t idx = e->Cast<BoundReferenceExpression>().index;
                e = (idx < pr->expressions.size() && pr->expressions[idx]) ? UnwrapDirectColRefOrCompressShell(*pr->expressions[idx], 0) : nullptr;
            }
        }
        if (!e) return;
        uint64_t key = 0ULL; bool has_k = false;
        if (e->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) { key = PackBindingKey(e->Cast<BoundColumnRefExpression>().binding); has_k = true; }
        else if (e->GetExpressionClass() == ExpressionClass::BOUND_REF) { const idx_t idx = e->Cast<BoundReferenceExpression>().index; if (idx < join.output_bindings.size()) { key = PackBindingKey(join.output_bindings[idx]); has_k = true; } }
        auto it = has_k ? bbinds.find(key) : bbinds.end();
        if (it != bbinds.end()) { const bool tok = IsSipBuildPayloadSignedI64Type(it->second) && IsSipBuildPayloadSignedI64Type(ot); auto ex = ref_ok.find(key); ref_ok[key] = (ex == ref_ok.end()) ? tok : (ex->second && tok); }
    };
    for (size_t g = 0u; g < agg.groups.size(); ++g) if (agg.groups[g]) inspect(*agg.groups[g]);
    for (size_t i = 0u; i < agg.expressions.size(); ++i)
        if (agg.expressions[i] && agg.expressions[i]->GetExpressionClass() == ExpressionClass::BOUND_AGGREGATE)
            for (size_t c = 0u; c < agg.expressions[i]->Cast<BoundAggregateExpression>().children.size(); ++c)
                if (agg.expressions[i]->Cast<BoundAggregateExpression>().children[c]) inspect(*agg.expressions[i]->Cast<BoundAggregateExpression>().children[c]);
    return (ref_ok.size() > 1u || (ref_ok.size() == 1u && !ref_ok.begin()->second)) ? RejectRoute(r, "sip_agg_build_payload_not_supported") : true;
}

void ResetGpuSchedFieldsRecursive(ExecNode &n, int depth) {
    if (depth > kMaxTreeDepth) return;
    n.phys_plan.gpu_sched_route = GpuSchedulerRouteKind::CpuOnly; n.phys_plan.gpu_sched_supports_spill = false; n.phys_plan.gpu_sched_ineligible_reason.clear();
    for (size_t i = 0u; i < n.children.size(); ++i) if (n.children[i]) ResetGpuSchedFieldsRecursive(*n.children[i], depth + 1);
}
void StampRouteOnSpine(const std::vector<ExecNode *> &sp, GpuSchedulerRouteKind route, bool spill) {
    for (size_t i = 0u; i < sp.size(); ++i) if (sp[i]) { sp[i]->phys_plan.gpu_sched_route = route; sp[i]->phys_plan.gpu_sched_supports_spill = spill; sp[i]->phys_plan.gpu_sched_ineligible_reason.clear(); }
}
GpuSchedulerRouteKind FailRootCpuOnly(ExecNode &root, const std::string &r) {
    root.phys_plan.gpu_sched_route = GpuSchedulerRouteKind::CpuOnly; root.phys_plan.gpu_sched_supports_spill = false;
    root.phys_plan.gpu_sched_ineligible_reason = r.empty() ? MakeRouteReason("ineligible_plan_shape") : r; return GpuSchedulerRouteKind::CpuOnly;
}
const char *UnsupportedRootOperatorTag(ExecNodeKind kind) {
    switch (kind) {
    case ExecNodeKind::WINDOW: return "unsupported_operator_window"; case ExecNodeKind::ASOF_JOIN: return "unsupported_operator_asof_join";
    case ExecNodeKind::SET_OP: return "unsupported_operator_set_op"; case ExecNodeKind::DISTINCT: return "unsupported_operator_distinct";
    case ExecNodeKind::ORDER_BY: return "unsupported_operator_order_by"; case ExecNodeKind::ANY_JOIN: return "unsupported_operator_any_join";
    case ExecNodeKind::CROSS_PRODUCT: return "unsupported_operator_cross_product"; case ExecNodeKind::DELIM_JOIN: return "unsupported_operator_delim_join";
    case ExecNodeKind::DELIM_GET: return "unsupported_operator_delim_get"; case ExecNodeKind::MATERIALIZED_CTE: return "unsupported_operator_materialized_cte";
    case ExecNodeKind::CTE_REF: return "unsupported_operator_cte_ref"; case ExecNodeKind::CHUNK_GET: return "unsupported_operator_chunk_get";
    case ExecNodeKind::DUMMY_SCAN: return "unsupported_operator_dummy_scan"; case ExecNodeKind::EMPTY_RESULT: return "unsupported_operator_empty_result";
    case ExecNodeKind::EXPRESSION_GET: return "unsupported_operator_expression_get"; default: return nullptr;
    }
}
bool SubtreeHasGpuSchedulerRouteRec(const ExecNode &n, int depth) {
    if (depth > kMaxTreeDepth) return false;
    if (n.phys_plan.gpu_sched_route != GpuSchedulerRouteKind::CpuOnly) return true;
    for (size_t i = 0u; i < n.children.size(); ++i) if (n.children[i] && SubtreeHasGpuSchedulerRouteRec(*n.children[i], depth + 1)) return true;
    return false;
}

GpuSchedulerRouteKind ClassifyGpuSchedulerEligibilityImpl(ClientContext *client_opt, ExecNode &root,
                                                          uint64_t vram_budget_bytes, bool allow_stage_ir_ext) {
    ResetGpuSchedFieldsRecursive(root, 0);
    if (const char *tag = UnsupportedRootOperatorTag(root.kind)) return FailRootCpuOnly(root, MakeRouteReason(tag));
    static const int64_t kMaxLimit = static_cast<int64_t>(std::numeric_limits<uint32_t>::max());
    std::vector<ExecNode *> spine; std::vector<const ExecNode *> leading_projs, mid_projs;
    ExecNode *cur = &root; std::string reason;
    for (int s = 0; cur && cur->kind == ExecNodeKind::PROJECTION && s < 16; ++s) {
        spine.push_back(cur); leading_projs.push_back(cur);
        if (cur->children.size() != 1u || !cur->children[0]) return FailRootCpuOnly(root, MakeRouteReason("malformed_projection_child"));
        cur = cur->children[0].get();
    }
    if (!cur) return FailRootCpuOnly(root, MakeRouteReason("null_plan_node"));
    if (const char *tag = UnsupportedRootOperatorTag(cur->kind)) return FailRootCpuOnly(root, MakeRouteReason(tag));

    bool has_limit_k = false; const ExecNode *topn_order = nullptr;
    if (cur->kind == ExecNodeKind::TOP_N) {
        if (!cur->has_limit || cur->limit_val <= 0 || cur->limit_val > kMaxLimit) return FailRootCpuOnly(root, MakeRouteReason("topn_invalid_limit"));
        if (!allow_stage_ir_ext && cur->has_offset && cur->offset_val != 0) return FailRootCpuOnly(root, MakeRouteReason("topn_nonzero_offset_not_supported"));
        if (cur->has_offset && (cur->offset_val < 0 || cur->offset_val > kMaxLimit)) return FailRootCpuOnly(root, MakeRouteReason("topn_nonzero_offset_not_supported"));
        if (cur->orders.size() != 1u || !cur->orders[0].expression) return FailRootCpuOnly(root, MakeRouteReason("topn_order_not_single_aggregate_col"));
        if (IsNullsFirstOrder(client_opt, cur->orders[0])) return FailRootCpuOnly(root, MakeRouteReason("topn_nulls_first_not_supported"));
        has_limit_k = true; topn_order = cur; spine.push_back(cur);
        if (cur->children.size() != 1u || !cur->children[0]) return FailRootCpuOnly(root, MakeRouteReason("malformed_topn_child"));
        cur = cur->children[0].get();
    } else if (cur->kind == ExecNodeKind::LIMIT) {
        if (!cur->expressions.empty()) return FailRootCpuOnly(root, MakeRouteReason("limit_dynamic_expr_not_supported"));
        if (!cur->has_limit || cur->limit_val <= 0 || cur->limit_val > kMaxLimit) return FailRootCpuOnly(root, MakeRouteReason("limit_invalid_count"));
        if (!allow_stage_ir_ext && cur->has_offset && cur->offset_val != 0) return FailRootCpuOnly(root, MakeRouteReason("limit_nonzero_offset_not_supported"));
        if (cur->has_offset && (cur->offset_val < 0 || cur->offset_val > kMaxLimit)) return FailRootCpuOnly(root, MakeRouteReason("limit_nonzero_offset_not_supported"));
        has_limit_k = true; spine.push_back(cur);
        if (cur->children.size() != 1u || !cur->children[0]) return FailRootCpuOnly(root, MakeRouteReason("malformed_limit_child"));
        cur = cur->children[0].get();
        if (cur->kind == ExecNodeKind::ORDER_BY) {
            if (cur->orders.size() != 1u || !cur->orders[0].expression) return FailRootCpuOnly(root, MakeRouteReason("topn_order_not_single_aggregate_col"));
            if (IsNullsFirstOrder(client_opt, cur->orders[0])) return FailRootCpuOnly(root, MakeRouteReason("topn_nulls_first_not_supported"));
            topn_order = cur; spine.push_back(cur);
            if (cur->children.size() != 1u || !cur->children[0]) return FailRootCpuOnly(root, MakeRouteReason("malformed_order_by_child"));
            cur = cur->children[0].get();
        }
    }
    for (int s = 0; cur && cur->kind == ExecNodeKind::PROJECTION && s < 16; ++s) {
        spine.push_back(cur); mid_projs.push_back(cur);
        if (cur->children.size() != 1u || !cur->children[0]) return FailRootCpuOnly(root, MakeRouteReason("malformed_projection_child"));
        cur = cur->children[0].get();
    }
    if (!cur) return FailRootCpuOnly(root, MakeRouteReason("null_plan_node"));
    if (const char *tag = UnsupportedRootOperatorTag(cur->kind)) return FailRootCpuOnly(root, MakeRouteReason(tag));

    bool has_having = false;
    if (cur->kind == ExecNodeKind::FILTER) {
        ExecNode *probe = (cur->children.size() == 1u) ? cur->children[0].get() : nullptr;
        for (int f = 0; probe && (probe->kind == ExecNodeKind::FILTER || probe->kind == ExecNodeKind::PROJECTION) && f < 16; ++f)
            probe = (probe->children.size() == 1u) ? probe->children[0].get() : nullptr;
        if (probe && probe->kind == ExecNodeKind::AGGREGATE) {
            if (!allow_stage_ir_ext) return FailRootCpuOnly(root, MakeRouteReason("post_aggregate_filter_having_not_supported"));
            for (size_t i = 0u; i < cur->expressions.size(); ++i)
                if (!cur->expressions[i] || !ValidateFixedScalarExprRec(*cur->expressions[i], true, reason, 0))
                    return FailRootCpuOnly(root, reason);
            has_having = true; spine.push_back(cur);
            cur = cur->children[0].get();
            for (int s = 0; cur && cur->kind == ExecNodeKind::PROJECTION && s < 16; ++s) {
                spine.push_back(cur); mid_projs.push_back(cur);
                if (cur->children.size() != 1u || !cur->children[0]) return FailRootCpuOnly(root, MakeRouteReason("malformed_projection_child"));
                cur = cur->children[0].get();
            }
        }
    }
    auto val_outer_projs = [&](bool allow_v) {
        for (size_t i = 0u; i < leading_projs.size(); ++i) if (!ValidateProjectionAboveAgg(*leading_projs[i], allow_v, reason)) return false;
        for (size_t i = 0u; i < mid_projs.size(); ++i) if (!ValidateProjectionAboveAgg(*mid_projs[i], allow_v, reason)) return false;
        return true;
    };

    if (cur->kind == ExecNodeKind::COMPARISON_JOIN) {
        if (has_limit_k) return FailRootCpuOnly(root, MakeRouteReason("topn_over_bare_join_not_supported"));
        for (size_t i = 0u; i < cur->output_types.size(); ++i)
            if (IsNestedSqlType(cur->output_types[i])) return FailRootCpuOnly(root, MakeRouteReason("nested_join_output_not_supported"));
        spine.push_back(cur); std::vector<ExecNode *> pchain; size_t pside = 0u;
        if (!ValidateSipJoinNode(client_opt, *cur, pchain, pside, reason) || !val_outer_projs(false)) return FailRootCpuOnly(root, reason);
        spine.insert(spine.end(), pchain.begin(), pchain.end());
        StampRouteOnSpine(spine, GpuSchedulerRouteKind::GpuSipProbe, false);
        return GpuSchedulerRouteKind::GpuSipProbe;
    }

    if (cur->kind == ExecNodeKind::AGGREGATE) {
        ExecNode &agg = *cur; spine.push_back(&agg);
        if (!ValidateAggregateNode(agg, allow_stage_ir_ext, reason)) return FailRootCpuOnly(root, reason);
        if (!val_outer_projs(allow_stage_ir_ext)) return FailRootCpuOnly(root, reason);
        if (has_limit_k && !mid_projs.empty()) {
            std::unordered_map<size_t, ast_analysis::ExactSignedIntBounds> bounds;
            ast_analysis::CollectTzdbAggGroupBoundsAst(client_opt, agg, bounds);
            vector<ColumnBinding> cbs = agg.output_bindings;
            if (ast_analysis::ProjChainMayThrowWithBoundsAst(mid_projs, bounds, cbs))
                return FailRootCpuOnly(root, MakeRouteReason("mid_projection_may_throw_under_limit"));
        }
        if (topn_order) {
            size_t aidx = 0u;
            if (!TopNOrderResolvesToAggregateCol(*topn_order, mid_projs, agg, aidx)) return FailRootCpuOnly(root, MakeRouteReason("topn_order_not_single_aggregate_col"));
            if (aidx < agg.expressions.size() && agg.expressions[aidx] && agg.expressions[aidx]->GetExpressionClass() == ExpressionClass::BOUND_AGGREGATE &&
                CanonicalFuncName(agg.expressions[aidx]->Cast<BoundAggregateExpression>()) == "avg")
                return FailRootCpuOnly(root, MakeRouteReason("topn_order_by_avg_not_supported"));
        }
        if (agg.children.size() != 1u || !agg.children[0]) return FailRootCpuOnly(root, MakeRouteReason("malformed_aggregate_child"));
        ExecNode *below = agg.children[0].get(); std::vector<ExecNode *> pre_projs;
        for (int s = 0; below && below->kind == ExecNodeKind::PROJECTION && s < 16; ++s) {
            if (!ValidateProjectionAboveScan(*below, allow_stage_ir_ext, reason)) return FailRootCpuOnly(root, reason);
            pre_projs.push_back(below);
            if (below->children.size() != 1u || !below->children[0]) return FailRootCpuOnly(root, MakeRouteReason("malformed_projection_child"));
            below = below->children[0].get();
        }
        if (!below) return FailRootCpuOnly(root, MakeRouteReason("null_aggregate_input"));
        if (below->kind == ExecNodeKind::COMPARISON_JOIN) {
            if (has_limit_k && !allow_stage_ir_ext) return FailRootCpuOnly(root, MakeRouteReason("topn_over_sip_join_not_supported"));
            spine.insert(spine.end(), pre_projs.begin(), pre_projs.end()); spine.push_back(below);
            std::vector<ExecNode *> pchain; size_t pside = 0u;
            if (!ValidateSipJoinNode(client_opt, *below, pchain, pside, reason) ||
                !ValidateSipAggBuildPayloads(agg, pre_projs, *below, pside, reason)) return FailRootCpuOnly(root, reason);
            spine.insert(spine.end(), pchain.begin(), pchain.end());
            StampRouteOnSpine(spine, GpuSchedulerRouteKind::GpuSipProbe, false);
            return GpuSchedulerRouteKind::GpuSipProbe;
        }
        std::vector<ExecNode *> schain; bool has_flt = false;
        if (!ValidateTzdbScanChain(client_opt, *below, allow_stage_ir_ext, schain, has_flt, nullptr, reason)) return FailRootCpuOnly(root, reason);
        spine.insert(spine.end(), pre_projs.begin(), pre_projs.end());
        spine.insert(spine.end(), schain.begin(), schain.end());
        const bool supports_spill = !agg.groups.empty() && !has_limit_k && !has_flt && !has_having && !allow_stage_ir_ext;
        bool is_spill = false;
        if (supports_spill) {
            const uint64_t ndv = (agg.est_stats.populated && agg.est_stats.est_ndv > 0ULL) ? agg.est_stats.est_ndv
                                 : (agg.has_estimated_cardinality ? agg.estimated_cardinality : 0ULL);
            const uint64_t vram = (agg.phys_plan.estimated_vram_bytes > 0ULL) ? agg.phys_plan.estimated_vram_bytes
                                  : (agg.est_stats.populated ? agg.est_stats.est_vram_bytes : 0ULL);
            if (vram_budget_bytes > 0ULL) {
                const uint64_t hb = vram_budget_bytes / 2ULL, mx = std::numeric_limits<uint64_t>::max();
                const uint64_t nb = (ndv > mx / 64ULL) ? mx : (ndv * 64ULL);
                if (vram > hb || nb > hb) is_spill = true;
            } else if (ndv >= kHighNdvSpillCandidateGroups) is_spill = true;
        }
        const auto route = is_spill ? GpuSchedulerRouteKind::GpuSpillAgg : GpuSchedulerRouteKind::GpuScanAgg;
        StampRouteOnSpine(spine, route, supports_spill);
        return route;
    }
    return FailRootCpuOnly(root, MakeRouteReason(has_limit_k ? "topn_without_aggregate_not_supported" : "scan_without_aggregate_not_supported"));
}

} // namespace

GpuSchedulerRouteKind ClassifyGpuSchedulerEligibility(ClientContext *client_opt, ExecNode &root, uint64_t vram_budget_bytes) {
    return ClassifyGpuSchedulerEligibilityImpl(client_opt, root, vram_budget_bytes, false);
}

GpuSchedulerRouteKind ClassifyGpuSchedulerStageIrEligibility(ClientContext *client_opt, ExecNode &root, uint64_t vram_budget_bytes) {
    return ClassifyGpuSchedulerEligibilityImpl(client_opt, root, vram_budget_bytes, true);
}

bool SubtreeHasGpuSchedulerRoute(const ExecNode &root) { return SubtreeHasGpuSchedulerRouteRec(root, 0); }

} // namespace tenzza
} // namespace duckdb
