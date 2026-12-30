// SPDX-License-Identifier: Apache-2.0
// Static deterministic GPU-Based Scheduler eligibility classifier ([OWNER:OPTIMIZER_ROUTE]).
// Identical under both Tier1Base (DS=1) and Tier2Spec (DS=0); zero executor/ includes;
// zero table data I/O (metadata/handle inspection only); SC-08 CanonicalFuncName compliant.
// Strict -std=c++11.

#include "optimizer/physical/gpu_scheduler_eligibility.hpp"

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

static const int kMaxTreeDepth = 128;
static const int kMaxExprDepth = 48;
static const int kMaxTableFilterDepth = 16;
static const uint32_t kMaxGpuSchedGroupKeys = 4u;
static const uint32_t kMaxGpuSchedAggSlots = 16u;
static const uint32_t kMaxGpuSchedPreds = 32u;
static const uint32_t kMaxGpuSchedFilterCols = 16u;
static const uint32_t kMaxGpuSchedPayloadCols = 16u;
static const uint64_t kHighNdvSpillCandidateGroups = 4000000ULL;

std::string MakeRouteReason(const std::string &tag) {
    return std::string(OwnerTag(OwnerComponent::OptimizerRoute)) + " " + tag;
}

bool RejectRoute(std::string &reason_out, const char *tag) {
    reason_out = MakeRouteReason(tag);
    return false;
}

bool IsVarcharOrBlobType(const LogicalType &lt) {
    return lt.id() == LogicalTypeId::VARCHAR || lt.id() == LogicalTypeId::BLOB;
}

bool IsFloatingType(const LogicalType &lt) {
    return lt.id() == LogicalTypeId::FLOAT || lt.id() == LogicalTypeId::DOUBLE;
}

bool IsNestedSqlType(const LogicalType &lt) {
    switch (lt.id()) {
    case LogicalTypeId::LIST:
    case LogicalTypeId::STRUCT:
    case LogicalTypeId::MAP:
    case LogicalTypeId::ARRAY:
    case LogicalTypeId::UNION:
        return true;
    default:
        return false;
    }
}

// Excludes TIME and TIMESTAMP_TZ (require TZ/special handling outside fixed C11 ABI).
bool IsGpuSchedFixedWidthType(const LogicalType &lt) {
    switch (lt.id()) {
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
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_SEC:
    case LogicalTypeId::TIMESTAMP_MS:
    case LogicalTypeId::TIMESTAMP_NS:
        return true;
    case LogicalTypeId::DECIMAL: {
        const PhysicalType pt = lt.InternalType();
        return pt == PhysicalType::INT16 || pt == PhysicalType::INT32 ||
               pt == PhysicalType::INT64;
    }
    default:
        return false;
    }
}

// Build-side SIP payload types representable losslessly in signed int64_t (`d_ht_payloads`).
// Explicitly excludes FLOAT, DOUBLE, UBIGINT, VARCHAR, BLOB, TIME, TIMESTAMP_TZ, HUGEINT, nested.
bool IsSipBuildPayloadSignedI64Type(const LogicalType &lt) {
    switch (lt.id()) {
    case LogicalTypeId::BOOLEAN:
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::UTINYINT:
    case LogicalTypeId::USMALLINT:
    case LogicalTypeId::UINTEGER:
    case LogicalTypeId::DATE:
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_SEC:
    case LogicalTypeId::TIMESTAMP_MS:
    case LogicalTypeId::TIMESTAMP_NS:
        return true;
    case LogicalTypeId::DECIMAL: {
        const PhysicalType pt = lt.InternalType();
        return pt == PhysicalType::INT16 || pt == PhysicalType::INT32 ||
               pt == PhysicalType::INT64;
    }
    default:
        return false;
    }
}

bool IsGpuSchedAggResultScalarType(const LogicalType &lt) {
    if (IsGpuSchedFixedWidthType(lt)) return true;
    if (lt.id() == LogicalTypeId::HUGEINT || lt.id() == LogicalTypeId::UHUGEINT) return true;
    if (lt.id() == LogicalTypeId::DECIMAL && lt.InternalType() == PhysicalType::INT128) return true;
    return false;
}

bool IsGpuSchedNumericType(const LogicalType &lt) {
    switch (lt.id()) {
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
        return true;
    case LogicalTypeId::DECIMAL: {
        const PhysicalType pt = lt.InternalType();
        return pt == PhysicalType::INT16 || pt == PhysicalType::INT32 ||
               pt == PhysicalType::INT64;
    }
    default:
        return false;
    }
}

bool HasNonBinaryVarcharCollation(const LogicalType &lt) {
    if (lt.id() != LogicalTypeId::VARCHAR) return false;
    const std::string coll = StringUtil::Lower(StringType::GetCollation(lt));
    return !coll.empty() && coll != "binary" && coll != "posix" && coll != "c";
}

bool IsLosslessIntegralCompressShellName(const std::string &cname) {
    return cname.compare(0u, 29u, "__internal_compress_integral_") == 0 ||
           cname.compare(0u, 31u, "__internal_decompress_integral_") == 0;
}

// Unwraps lossless DuckDB integral compressed-materialization wrappers around a direct
// column reference (`BOUND_COLUMN_REF` depth 0 or `BOUND_REF`); returns nullptr for any
// computed expression.
const Expression *UnwrapDirectColRefOrCompressShell(const Expression &expr, int depth) {
    if (depth > 8) return nullptr;
    if (expr.HasSubquery() || expr.IsVolatile()) return nullptr;
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        return (expr.Cast<BoundColumnRefExpression>().depth == 0) ? &expr : nullptr;
    }
    if (cls == ExpressionClass::BOUND_REF) {
        return &expr;
    }
    if (cls == ExpressionClass::BOUND_FUNCTION) {
        const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
        if (fn.function.stability != FunctionStability::CONSISTENT || fn.children.empty() ||
            !fn.children[0]) {
            return nullptr;
        }
        if (IsLosslessIntegralCompressShellName(CanonicalFuncName(fn))) {
            return UnwrapDirectColRefOrCompressShell(*fn.children[0], depth + 1);
        }
    }
    return nullptr;
}

bool IsDirectColumnRefOrCompressShell(const Expression &expr) {
    return UnwrapDirectColRefOrCompressShell(expr, 0) != nullptr;
}

bool IsAllowedExtractDatePart(const std::string &part) {
    return part == "year" || part == "month" || part == "day" || part == "hour" ||
           part == "minute" || part == "second" || part == "quarter" || part == "dow" ||
           part == "doy" || part == "week" || part == "epoch";
}

bool IsAllowedDateTruncPart(const std::string &part) {
    return part == "second" || part == "minute" || part == "hour" || part == "day" ||
           part == "week" || part == "month" || part == "quarter" || part == "year";
}

bool IsAllowedFixedE3FunctionName(const std::string &cname) {
    if (IsLosslessIntegralCompressShellName(cname)) return true;
    // Pure deterministic fixed-width arithmetic, math, bitops, and supported temporal ops.
    // Explicitly excludes `isodow`.
    return cname == "+" || cname == "-" || cname == "*" || cname == "/" || cname == "//" ||
           cname == "%" || cname == "abs" || cname == "negate" || cname == "ceil" ||
           cname == "floor" || cname == "round" || cname == "trunc" || cname == "sqrt" ||
           cname == "ln" || cname == "log" || cname == "log10" || cname == "exp" ||
           cname == "pow" || cname == "power" || cname == "mod" || cname == "greatest" ||
           cname == "least" || cname == "coalesce" || cname == "nullif" ||
           cname == "year" || cname == "month" || cname == "day" || cname == "hour" ||
           cname == "minute" || cname == "second" || cname == "quarter" || cname == "dow" ||
           cname == "doy" || cname == "week" || cname == "dayofweek" || cname == "dayofyear" ||
           cname == "dayofmonth" || cname == "weekofyear" || cname == "epoch" ||
           cname == "extract" || cname == "date_part" || cname == "date_trunc" ||
           cname == "&" || cname == "|" || cname == "^" || cname == "<<" || cname == ">>";
}

bool ValidateFixedScalarExprRec(const Expression &expr,
                                bool allow_agg_i128_types,
                                std::string &reason_out,
                                int depth) {
    if (depth > kMaxExprDepth) return RejectRoute(reason_out, "expression_depth_exceeded");
    if (expr.HasSubquery()) return RejectRoute(reason_out, "subquery_expression_not_supported");
    if (expr.IsVolatile()) return RejectRoute(reason_out, "volatile_expression_not_supported");
    if (HasNonBinaryVarcharCollation(expr.return_type)) {
        return RejectRoute(reason_out, "non_binary_collation_not_supported");
    }
    if (IsNestedSqlType(expr.return_type)) {
        return RejectRoute(reason_out, "nested_type_expression_not_supported");
    }

    const ExpressionClass cls = expr.GetExpressionClass();
    const bool type_ok = allow_agg_i128_types ? IsGpuSchedAggResultScalarType(expr.return_type)
                                              : IsGpuSchedFixedWidthType(expr.return_type);

    switch (cls) {
    case ExpressionClass::BOUND_CONSTANT: {
        const BoundConstantExpression &ce = expr.Cast<BoundConstantExpression>();
        if (ce.value.IsNull() || expr.return_type.id() == LogicalTypeId::SQLNULL) return true;
        return type_ok ? true : RejectRoute(reason_out, "non_fixed_constant_not_supported");
    }

    case ExpressionClass::BOUND_COLUMN_REF: {
        const BoundColumnRefExpression &cr = expr.Cast<BoundColumnRefExpression>();
        if (cr.depth != 0) return RejectRoute(reason_out, "correlated_column_ref_not_supported");
        return type_ok ? true : RejectRoute(reason_out, "non_fixed_column_ref_not_supported");
    }

    case ExpressionClass::BOUND_REF:
        return type_ok ? true : RejectRoute(reason_out, "non_fixed_bound_ref_not_supported");

    case ExpressionClass::BOUND_CAST: {
        const BoundCastExpression &bc = expr.Cast<BoundCastExpression>();
        if (bc.try_cast) return RejectRoute(reason_out, "try_cast_expression_not_supported");
        if (!type_ok || !bc.child) return RejectRoute(reason_out, "unsupported_cast_type");
        return ValidateFixedScalarExprRec(*bc.child, allow_agg_i128_types, reason_out, depth + 1);
    }

    case ExpressionClass::BOUND_COMPARISON: {
        const BoundComparisonExpression &cmp = expr.Cast<BoundComparisonExpression>();
        switch (cmp.GetExpressionType()) {
        case ExpressionType::COMPARE_EQUAL:
        case ExpressionType::COMPARE_NOTEQUAL:
        case ExpressionType::COMPARE_LESSTHAN:
        case ExpressionType::COMPARE_LESSTHANOREQUALTO:
        case ExpressionType::COMPARE_GREATERTHAN:
        case ExpressionType::COMPARE_GREATERTHANOREQUALTO:
            break;
        default:
            return RejectRoute(reason_out, "unsupported_comparison_op");
        }
        if (!cmp.left || !cmp.right) return RejectRoute(reason_out, "null_comparison_operand");
        if (IsVarcharOrBlobType(cmp.left->return_type) ||
            IsVarcharOrBlobType(cmp.right->return_type)) {
            return RejectRoute(reason_out, "varchar_filter_predicate_not_supported");
        }
        return ValidateFixedScalarExprRec(*cmp.left, allow_agg_i128_types, reason_out, depth + 1) &&
               ValidateFixedScalarExprRec(*cmp.right, allow_agg_i128_types, reason_out, depth + 1);
    }

    case ExpressionClass::BOUND_BETWEEN: {
        const BoundBetweenExpression &bt = expr.Cast<BoundBetweenExpression>();
        if (!bt.input || !bt.lower || !bt.upper) {
            return RejectRoute(reason_out, "null_between_operand");
        }
        if (IsVarcharOrBlobType(bt.input->return_type)) {
            return RejectRoute(reason_out, "varchar_between_predicate_not_supported");
        }
        return ValidateFixedScalarExprRec(*bt.input, allow_agg_i128_types, reason_out, depth + 1) &&
               ValidateFixedScalarExprRec(*bt.lower, allow_agg_i128_types, reason_out, depth + 1) &&
               ValidateFixedScalarExprRec(*bt.upper, allow_agg_i128_types, reason_out, depth + 1);
    }

    case ExpressionClass::BOUND_CONJUNCTION: {
        const BoundConjunctionExpression &conj = expr.Cast<BoundConjunctionExpression>();
        for (size_t i = 0u; i < conj.children.size(); ++i) {
            if (!conj.children[i] ||
                !ValidateFixedScalarExprRec(*conj.children[i], allow_agg_i128_types, reason_out,
                                            depth + 1)) {
                return false;
            }
        }
        return true;
    }

    case ExpressionClass::BOUND_OPERATOR: {
        const BoundOperatorExpression &op = expr.Cast<BoundOperatorExpression>();
        const ExpressionType et = op.GetExpressionType();
        if (et == ExpressionType::OPERATOR_IS_NULL || et == ExpressionType::OPERATOR_IS_NOT_NULL) {
            if (op.children.size() != 1u || !op.children[0]) {
                return RejectRoute(reason_out, "malformed_null_check_predicate");
            }
            const Expression &arg = *op.children[0];
            if (arg.HasSubquery() || arg.IsVolatile() || IsNestedSqlType(arg.return_type)) {
                return RejectRoute(reason_out, "unsupported_null_check_operand");
            }
            // IS [NOT] NULL inspects validity bitmasks, so bare VARCHAR column refs are valid.
            if (IsVarcharOrBlobType(arg.return_type) &&
                (arg.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF ||
                 arg.GetExpressionClass() == ExpressionClass::BOUND_REF)) {
                return true;
            }
            return ValidateFixedScalarExprRec(arg, allow_agg_i128_types, reason_out, depth + 1);
        }
        if (et == ExpressionType::OPERATOR_NOT) {
            if (op.children.size() != 1u || !op.children[0]) {
                return RejectRoute(reason_out, "malformed_not_predicate");
            }
            return ValidateFixedScalarExprRec(*op.children[0], allow_agg_i128_types, reason_out,
                                              depth + 1);
        }
        if (et == ExpressionType::COMPARE_IN || et == ExpressionType::COMPARE_NOT_IN) {
            if (op.children.size() < 2u || !op.children[0]) {
                return RejectRoute(reason_out, "malformed_in_predicate");
            }
            if (IsVarcharOrBlobType(op.children[0]->return_type)) {
                return RejectRoute(reason_out, "varchar_in_predicate_not_supported");
            }
            // Inline TENZZA_GPUSCHED_PRED_IN_SET is integer-only (reject FLOAT/DOUBLE).
            if (IsFloatingType(op.children[0]->return_type)) {
                return RejectRoute(reason_out, "floating_in_predicate_not_supported");
            }
            if (!ValidateFixedScalarExprRec(*op.children[0], allow_agg_i128_types, reason_out,
                                            depth + 1)) {
                return false;
            }
            for (size_t i = 1u; i < op.children.size(); ++i) {
                if (!op.children[i] ||
                    op.children[i]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
                    return RejectRoute(reason_out, "non_constant_in_list_not_supported");
                }
                if (IsFloatingType(op.children[i]->return_type)) {
                    return RejectRoute(reason_out, "floating_in_predicate_not_supported");
                }
                if (!ValidateFixedScalarExprRec(*op.children[i], allow_agg_i128_types, reason_out,
                                                depth + 1)) {
                    return false;
                }
            }
            return true;
        }
        if (et == ExpressionType::OPERATOR_COALESCE) {
            if (!type_ok) return RejectRoute(reason_out, "non_fixed_coalesce_not_supported");
            for (size_t i = 0u; i < op.children.size(); ++i) {
                if (!op.children[i] ||
                    !ValidateFixedScalarExprRec(*op.children[i], allow_agg_i128_types, reason_out,
                                                depth + 1)) {
                    return false;
                }
            }
            return true;
        }
        return RejectRoute(reason_out, "unsupported_operator_expression");
    }

    case ExpressionClass::BOUND_CASE: {
        if (!type_ok) return RejectRoute(reason_out, "non_fixed_case_expression_not_supported");
        const BoundCaseExpression &ce = expr.Cast<BoundCaseExpression>();
        for (size_t i = 0u; i < ce.case_checks.size(); ++i) {
            if (!ce.case_checks[i].when_expr || !ce.case_checks[i].then_expr) {
                return RejectRoute(reason_out, "null_case_branch");
            }
            if (!ValidateFixedScalarExprRec(*ce.case_checks[i].when_expr, allow_agg_i128_types,
                                            reason_out, depth + 1) ||
                !ValidateFixedScalarExprRec(*ce.case_checks[i].then_expr, allow_agg_i128_types,
                                            reason_out, depth + 1)) {
                return false;
            }
        }
        if (ce.else_expr &&
            !ValidateFixedScalarExprRec(*ce.else_expr, allow_agg_i128_types, reason_out,
                                        depth + 1)) {
            return false;
        }
        return true;
    }

    case ExpressionClass::BOUND_FUNCTION: {
        const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
        if (fn.function.stability != FunctionStability::CONSISTENT) {
            return RejectRoute(reason_out, "non_deterministic_function_not_supported");
        }
        // SC-08: strictly canonicalized function name lookup.
        const std::string cname = CanonicalFuncName(fn);
        if (!type_ok || !IsAllowedFixedE3FunctionName(cname)) {
            reason_out = MakeRouteReason("unsupported_scalar_function_" + cname);
            return false;
        }
        const bool is_extract = (cname == "extract" || cname == "date_part");
        const bool is_dtrunc = (cname == "date_trunc");
        if (is_extract || is_dtrunc) {
            if (fn.children.size() != 2u || !fn.children[0] || !fn.children[1] ||
                fn.children[0]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT ||
                fn.children[0]->return_type.id() != LogicalTypeId::VARCHAR) {
                return RejectRoute(reason_out, "unsupported_temporal_part");
            }
            const BoundConstantExpression &part_ce =
                fn.children[0]->Cast<BoundConstantExpression>();
            if (part_ce.value.IsNull()) {
                return RejectRoute(reason_out, "unsupported_temporal_part");
            }
            const std::string part = StringUtil::Lower(part_ce.value.ToString());
            const bool part_ok =
                is_dtrunc ? IsAllowedDateTruncPart(part) : IsAllowedExtractDatePart(part);
            if (!part_ok) {
                return RejectRoute(reason_out, "unsupported_temporal_part");
            }
            return ValidateFixedScalarExprRec(*fn.children[1], allow_agg_i128_types, reason_out,
                                              depth + 1);
        }
        for (size_t i = 0u; i < fn.children.size(); ++i) {
            if (!fn.children[i]) return RejectRoute(reason_out, "null_function_arg");
            if (!ValidateFixedScalarExprRec(*fn.children[i], allow_agg_i128_types, reason_out,
                                            depth + 1)) {
                return false;
            }
        }
        return true;
    }

    default:
        return RejectRoute(reason_out, "unsupported_expression_class");
    }
}

bool ValidateFilterPredicateExpr(const Expression &expr, std::string &reason_out) {
    plan::ExprCapabilityOptions cap_opts;
    cap_opts.reject_volatile = true;
    std::string cap_reason;
    const plan::ExprGpuCapability cap =
        plan::ClassifyExprGpuCapability(expr, &cap_reason, cap_opts);
    if (cap != plan::ExprGpuCapability::NATIVE_GPU) {
        return RejectRoute(reason_out, "unsupported_gpu_filter_expression");
    }
    return ValidateFixedScalarExprRec(expr, false, reason_out, 0);
}

bool ResolveScanFilterColType(const ExecNode &scan, idx_t filter_key, LogicalType &type_out) {
    const vector<ColumnIndex> &col_ids =
        (scan.kind == ExecNodeKind::DIRECT_STORAGE_SCAN && !scan.direct_storage.column_ids.empty())
            ? scan.direct_storage.column_ids
            : scan.column_ids;
    const vector<LogicalType> &ret_types =
        (scan.kind == ExecNodeKind::DIRECT_STORAGE_SCAN &&
         !scan.direct_storage.returned_types.empty())
            ? scan.direct_storage.returned_types
            : scan.scan_returned_types;
    const vector<idx_t> &proj_ids =
        (scan.kind == ExecNodeKind::DIRECT_STORAGE_SCAN &&
         !scan.direct_storage.projection_ids.empty())
            ? scan.direct_storage.projection_ids
            : scan.projection_ids;

    if (filter_key < col_ids.size()) {
        const ColumnIndex &cid = col_ids[filter_key];
        if (cid.IsRowIdColumn() || cid.IsVirtualColumn() || cid.IsEmptyColumn()) {
            return false;
        }
        const idx_t phys_col = cid.GetPrimaryIndex();
        if (phys_col < ret_types.size()) {
            type_out = ret_types[phys_col];
            return true;
        }
        return false;
    }
    if (!col_ids.empty()) {
        return false;
    }
    if (!proj_ids.empty()) {
        for (size_t i = 0u; i < proj_ids.size() && i < scan.output_types.size(); ++i) {
            if (proj_ids[i] == filter_key) {
                type_out = scan.output_types[i];
                return true;
            }
        }
    } else if (filter_key < scan.output_types.size()) {
        type_out = scan.output_types[filter_key];
        return true;
    }
    return false;
}

bool ValidateTableFilterRec(const TableFilter &tf,
                            const LogicalType &col_type,
                            uint32_t &leaf_pred_count,
                            std::string &reason_out,
                            int depth) {
    if (depth > kMaxTableFilterDepth) return RejectRoute(reason_out, "table_filter_depth_exceeded");
    switch (tf.filter_type) {
    case TableFilterType::CONSTANT_COMPARISON: {
        const ConstantFilter &cf = tf.Cast<ConstantFilter>();
        switch (cf.comparison_type) {
        case ExpressionType::COMPARE_EQUAL:
        case ExpressionType::COMPARE_NOTEQUAL:
        case ExpressionType::COMPARE_LESSTHAN:
        case ExpressionType::COMPARE_LESSTHANOREQUALTO:
        case ExpressionType::COMPARE_GREATERTHAN:
        case ExpressionType::COMPARE_GREATERTHANOREQUALTO:
            break;
        default:
            return RejectRoute(reason_out, "unsupported_table_filter_comparison");
        }
        if (IsVarcharOrBlobType(cf.constant.type()) || IsVarcharOrBlobType(col_type)) {
            return RejectRoute(reason_out, "varchar_filter_predicate_not_supported");
        }
        if (!IsGpuSchedFixedWidthType(cf.constant.type()) || !IsGpuSchedFixedWidthType(col_type)) {
            return RejectRoute(reason_out, "non_fixed_table_filter_not_supported");
        }
        ++leaf_pred_count;
        if (leaf_pred_count > kMaxGpuSchedPreds) {
            return RejectRoute(reason_out, "predicate_count_exceeds_32");
        }
        return true;
    }

    case TableFilterType::IS_NULL:
    case TableFilterType::IS_NOT_NULL: {
        if (IsNestedSqlType(col_type)) {
            return RejectRoute(reason_out, "nested_null_filter_not_supported");
        }
        ++leaf_pred_count;
        if (leaf_pred_count > kMaxGpuSchedPreds) {
            return RejectRoute(reason_out, "predicate_count_exceeds_32");
        }
        return true;
    }

    case TableFilterType::IN_FILTER: {
        const InFilter &inf = tf.Cast<InFilter>();
        if (IsVarcharOrBlobType(col_type)) {
            return RejectRoute(reason_out, "varchar_in_filter_not_supported");
        }
        if (IsFloatingType(col_type)) {
            return RejectRoute(reason_out, "floating_in_filter_not_supported");
        }
        if (!IsGpuSchedFixedWidthType(col_type)) {
            return RejectRoute(reason_out, "non_fixed_in_filter_not_supported");
        }
        for (size_t i = 0u; i < inf.values.size(); ++i) {
            if (!inf.values[i].IsNull()) {
                if (IsFloatingType(inf.values[i].type())) {
                    return RejectRoute(reason_out, "floating_in_filter_not_supported");
                }
                if (!IsGpuSchedFixedWidthType(inf.values[i].type())) {
                    return RejectRoute(reason_out, "non_fixed_in_filter_value");
                }
            }
        }
        ++leaf_pred_count;
        if (leaf_pred_count > kMaxGpuSchedPreds) {
            return RejectRoute(reason_out, "predicate_count_exceeds_32");
        }
        return true;
    }

    case TableFilterType::CONJUNCTION_AND: {
        const ConjunctionAndFilter &af = tf.Cast<ConjunctionAndFilter>();
        for (size_t i = 0u; i < af.child_filters.size(); ++i) {
            if (af.child_filters[i] &&
                !ValidateTableFilterRec(*af.child_filters[i], col_type, leaf_pred_count, reason_out,
                                        depth + 1)) {
                return false;
            }
        }
        return true;
    }

    case TableFilterType::CONJUNCTION_OR: {
        const ConjunctionOrFilter &of = tf.Cast<ConjunctionOrFilter>();
        for (size_t i = 0u; i < of.child_filters.size(); ++i) {
            if (of.child_filters[i] &&
                !ValidateTableFilterRec(*of.child_filters[i], col_type, leaf_pred_count, reason_out,
                                        depth + 1)) {
                return false;
            }
        }
        return true;
    }

    case TableFilterType::OPTIONAL_FILTER: {
        const OptionalFilter &opt = tf.Cast<OptionalFilter>();
        if (!opt.child_filter) return true;
        return ValidateTableFilterRec(*opt.child_filter, col_type, leaf_pred_count, reason_out,
                                      depth + 1);
    }

    case TableFilterType::EXPRESSION_FILTER: {
        const ExpressionFilter &ef = tf.Cast<ExpressionFilter>();
        if (!ef.expr) return true;
        if (!ValidateFilterPredicateExpr(*ef.expr, reason_out)) return false;
        ++leaf_pred_count;
        if (leaf_pred_count > kMaxGpuSchedPreds) {
            return RejectRoute(reason_out, "predicate_count_exceeds_32");
        }
        return true;
    }

    default:
        return RejectRoute(reason_out, "unsupported_table_filter_type");
    }
}

bool HasUncommittedLocalStorageSafe(ClientContext *ctx, DuckTableEntry &dt) {
    if (ctx == nullptr || !ctx->transaction.HasActiveTransaction()) {
        return false;
    }
    try {
        return LocalStorage::Get(*ctx, dt.catalog).Find(dt.GetStorage());
    } catch (...) {
        // Fail closed on unexpected storage/transaction inspection error.
        return true;
    }
}

std::shared_ptr<TzdbTableHandle> ResolveTzdbHandleForScan(ClientContext *client_opt,
                                                          const ExecNode &scan) {
    if (scan.kind == ExecNodeKind::DIRECT_STORAGE_SCAN) {
        if (scan.direct_storage.bind_data) {
            std::shared_ptr<TzdbTableHandle> tz =
                GetTzdbHandleFromBindData(scan.direct_storage.bind_data.get());
            if (tz) return tz;
        }
        if (scan.bind_data) {
            std::shared_ptr<TzdbTableHandle> tz = GetTzdbHandleFromBindData(scan.bind_data.get());
            if (tz) return tz;
        }
        return std::shared_ptr<TzdbTableHandle>();
    }
    if (scan.kind != ExecNodeKind::SEQ_SCAN) {
        return std::shared_ptr<TzdbTableHandle>();
    }
    if (scan.bind_data) {
        std::shared_ptr<TzdbTableHandle> tz = GetTzdbHandleFromBindData(scan.bind_data.get());
        if (tz) return tz;
        const TableScanBindData *ts = dynamic_cast<const TableScanBindData *>(scan.bind_data.get());
        if (ts != nullptr) {
            DuckTableEntry *dt = dynamic_cast<DuckTableEntry *>(&ts->table);
            if (dt != nullptr && !HasUncommittedLocalStorageSafe(client_opt, *dt)) {
                try {
                    if (client_opt != nullptr && client_opt->transaction.HasActiveTransaction()) {
                        return TzdbRegistry::Instance().FindForDuckTable(*client_opt, *dt);
                    }
                    return TzdbRegistry::Instance().FindForDuckTable(*dt);
                } catch (...) {
                    return std::shared_ptr<TzdbTableHandle>();
                }
            }
        }
    }
    return std::shared_ptr<TzdbTableHandle>();
}

uint64_t PackBindingKey(const ColumnBinding &b) {
    return (static_cast<uint64_t>(b.table_index) << 32) ^ static_cast<uint64_t>(b.column_index);
}

void CollectExprFilterColsRec(const Expression &expr,
                              std::unordered_set<uint64_t> &cols_out,
                              int depth) {
    if (depth > kMaxExprDepth) return;
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        cols_out.insert(PackBindingKey(expr.Cast<BoundColumnRefExpression>().binding));
        return;
    }
    if (cls == ExpressionClass::BOUND_REF) {
        cols_out.insert(static_cast<uint64_t>(expr.Cast<BoundReferenceExpression>().index));
        return;
    }
    ExpressionIterator::EnumerateChildren(
        expr, [&](const Expression &ch) { CollectExprFilterColsRec(ch, cols_out, depth + 1); });
}

// Pre-agg / scan-chain projections must pass through direct column references (or
// lossless DuckDB integral compressed-materialization wrappers) only — no computed exprs.
bool ValidateProjectionAboveScan(const ExecNode &proj, std::string &reason_out) {
    for (size_t i = 0u; i < proj.expressions.size(); ++i) {
        if (!proj.expressions[i]) return RejectRoute(reason_out, "null_projection_expr");
        const Expression &e = *proj.expressions[i];
        if (e.HasSubquery() || e.IsVolatile()) {
            return RejectRoute(reason_out, "volatile_or_subquery_projection");
        }
        if (HasNonBinaryVarcharCollation(e.return_type)) {
            return RejectRoute(reason_out, "non_binary_collation_not_supported");
        }
        if (IsNestedSqlType(e.return_type)) {
            return RejectRoute(reason_out, "nested_type_projection_not_supported");
        }
        if (!IsDirectColumnRefOrCompressShell(e)) {
            return RejectRoute(reason_out, "computed_pre_agg_projection_not_supported");
        }
    }
    return true;
}

bool ValidateProjectionAboveAgg(const ExecNode &proj, std::string &reason_out) {
    for (size_t i = 0u; i < proj.expressions.size(); ++i) {
        if (!proj.expressions[i]) return RejectRoute(reason_out, "null_top_projection_expr");
        const Expression &e = *proj.expressions[i];
        if (IsVarcharOrBlobType(e.return_type)) {
            return RejectRoute(reason_out, "varchar_output_projection_not_supported");
        }
        if (!ValidateFixedScalarExprRec(e, true, reason_out, 0)) {
            return false;
        }
    }
    return true;
}

// Validates a linear `.tzdb`-backed scan + optional filter + optional projection subtree.
// Sets `has_filters_out = true` iff at least one predicate/table_filter/residual scan expr exists.
bool ValidateTzdbScanChain(ClientContext *client_opt,
                           ExecNode &subroot,
                           std::vector<ExecNode *> &chain_nodes_out,
                           bool &has_filters_out,
                           std::string &reason_out) {
    has_filters_out = false;
    ExecNode *cur = &subroot;
    uint32_t pred_count = 0u;
    std::unordered_set<uint64_t> filter_col_keys;
    int steps = 0;

    while (cur != nullptr && steps < kMaxTreeDepth) {
        ++steps;
        chain_nodes_out.push_back(cur);

        if (cur->kind == ExecNodeKind::PROJECTION) {
            if (!ValidateProjectionAboveScan(*cur, reason_out)) return false;
            if (cur->children.size() != 1u || !cur->children[0]) {
                return RejectRoute(reason_out, "malformed_projection_child");
            }
            cur = cur->children[0].get();
            continue;
        }

        if (cur->kind == ExecNodeKind::FILTER) {
            for (size_t i = 0u; i < cur->expressions.size(); ++i) {
                if (!cur->expressions[i]) return RejectRoute(reason_out, "null_filter_predicate");
                if (!ValidateFilterPredicateExpr(*cur->expressions[i], reason_out)) return false;
                ++pred_count;
                if (pred_count > kMaxGpuSchedPreds) {
                    return RejectRoute(reason_out, "predicate_count_exceeds_32");
                }
                CollectExprFilterColsRec(*cur->expressions[i], filter_col_keys, 0);
            }
            if (cur->children.size() != 1u || !cur->children[0]) {
                return RejectRoute(reason_out, "malformed_filter_child");
            }
            cur = cur->children[0].get();
            continue;
        }

        if (cur->kind == ExecNodeKind::SEQ_SCAN ||
            cur->kind == ExecNodeKind::DIRECT_STORAGE_SCAN) {
            std::shared_ptr<TzdbTableHandle> tz = ResolveTzdbHandleForScan(client_opt, *cur);
            if (!tz) return RejectRoute(reason_out, "non_tzdb_table_source");

            // Validate pushed table filters on the scan (reject virtual/unresolvable filter cols).
            const TableFilterSet *tfs =
                (cur->kind == ExecNodeKind::DIRECT_STORAGE_SCAN && cur->direct_storage.table_filters)
                    ? cur->direct_storage.table_filters.get()
                    : cur->table_filters.get();
            if (tfs != nullptr) {
                for (map<idx_t, unique_ptr<TableFilter>>::const_iterator it = tfs->filters.begin();
                     it != tfs->filters.end(); ++it) {
                    if (!it->second) continue;
                    LogicalType col_type(LogicalTypeId::INVALID);
                    if (!ResolveScanFilterColType(*cur, it->first, col_type)) {
                        return RejectRoute(reason_out, "virtual_or_unresolvable_filter_col");
                    }
                    if (!ValidateTableFilterRec(*it->second, col_type, pred_count, reason_out, 0)) {
                        return false;
                    }
                    filter_col_keys.insert(static_cast<uint64_t>(it->first));
                }
            }

            // Validate any residual scan expressions.
            for (size_t i = 0u; i < cur->expressions.size(); ++i) {
                if (!cur->expressions[i]) continue;
                if (!ValidateFilterPredicateExpr(*cur->expressions[i], reason_out)) return false;
                ++pred_count;
                if (pred_count > kMaxGpuSchedPreds) {
                    return RejectRoute(reason_out, "predicate_count_exceeds_32");
                }
                CollectExprFilterColsRec(*cur->expressions[i], filter_col_keys, 0);
            }

            if (filter_col_keys.size() > kMaxGpuSchedFilterCols) {
                return RejectRoute(reason_out, "filter_column_count_exceeds_16");
            }

            // Validate all scanned columns: skip ONLY empty column (COUNT(*)); reject
            // ROWID/virtual columns and cross-column ref-encoded `.tzdb` columns.
            const vector<ColumnIndex> &cids =
                (cur->kind == ExecNodeKind::DIRECT_STORAGE_SCAN &&
                 !cur->direct_storage.column_ids.empty())
                    ? cur->direct_storage.column_ids
                    : cur->column_ids;
            uint32_t phys_cols = 0u;
            for (size_t i = 0u; i < cids.size(); ++i) {
                if (cids[i].IsEmptyColumn()) {
                    continue;
                }
                if (cids[i].IsRowIdColumn() || cids[i].IsVirtualColumn()) {
                    return RejectRoute(reason_out, "virtual_or_rowid_column_not_supported");
                }
                const idx_t col_idx = cids[i].GetPrimaryIndex();
                if (col_idx >= tz->num_cols() ||
                    tz->ColumnHasRefChunks(static_cast<uint32_t>(col_idx))) {
                    return RejectRoute(reason_out, "tzdb_ref_codec_not_supported");
                }
                ++phys_cols;
            }
            if (phys_cols > kMaxGpuSchedPayloadCols) {
                return RejectRoute(reason_out, "payload_column_count_exceeds_16");
            }
            has_filters_out = (pred_count > 0u);
            return true;
        }

        if (cur->kind == ExecNodeKind::AGGREGATE) {
            return RejectRoute(reason_out, "nested_aggregate_not_supported");
        }
        return RejectRoute(reason_out, "unsupported_scan_chain_operator");
    }

    return RejectRoute(reason_out, "scan_chain_depth_exceeded");
}

bool ValidateAggregateNode(const ExecNode &agg, std::string &reason_out) {
    const bool partial_single_set =
        (agg.grouping_sets.size() == 1u && agg.grouping_sets[0].size() != agg.groups.size());
    if (agg.has_grouping_sets || agg.grouping_sets.size() > 1u ||
        !agg.grouping_functions.empty() || partial_single_set) {
        return RejectRoute(reason_out, "grouping_sets_not_supported");
    }
    if (agg.has_agg_filters) {
        return RejectRoute(reason_out, "aggregate_filter_clause_not_supported");
    }
    if (agg.is_scalar_subquery_error_guard) {
        return RejectRoute(reason_out, "scalar_subquery_guard_not_supported");
    }
    if (agg.groups.size() > kMaxGpuSchedGroupKeys) {
        return RejectRoute(reason_out, "group_key_count_exceeds_4");
    }

    // Validate group keys: 0..4 direct fixed-width non-VARCHAR column refs (or compress shells).
    for (size_t g = 0u; g < agg.groups.size(); ++g) {
        if (!agg.groups[g]) return RejectRoute(reason_out, "null_group_key_expr");
        const Expression &ge = *agg.groups[g];
        if (IsVarcharOrBlobType(ge.return_type)) {
            return RejectRoute(reason_out, "varchar_group_key_requires_string_output");
        }
        if (!IsGpuSchedFixedWidthType(ge.return_type)) {
            return RejectRoute(reason_out, "unsupported_group_key_type");
        }
        const Expression *inner = UnwrapDirectColRefOrCompressShell(ge, 0);
        if (inner == nullptr) {
            return RejectRoute(reason_out, "computed_group_key_not_supported");
        }
        if (IsVarcharOrBlobType(inner->return_type)) {
            return RejectRoute(reason_out, "varchar_group_key_requires_string_output");
        }
        if (!IsGpuSchedFixedWidthType(inner->return_type)) {
            return RejectRoute(reason_out, "unsupported_group_key_type");
        }
    }

    if (agg.expressions.empty()) {
        return RejectRoute(reason_out, "empty_aggregate_list_distinct_only");
    }

    uint32_t engine_agg_slots = 0u;
    for (size_t i = 0u; i < agg.expressions.size(); ++i) {
        if (!agg.expressions[i] ||
            agg.expressions[i]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
            return RejectRoute(reason_out, "non_aggregate_expression_in_agg");
        }
        const BoundAggregateExpression &ba = agg.expressions[i]->Cast<BoundAggregateExpression>();
        if (ba.IsDistinct()) return RejectRoute(reason_out, "distinct_aggregate_not_supported");
        if (ba.filter) return RejectRoute(reason_out, "aggregate_filter_clause_not_supported");
        if (ba.order_bys && !ba.order_bys->orders.empty()) {
            return RejectRoute(reason_out, "ordered_aggregate_not_supported");
        }
        // SC-08: strictly canonicalized function name lookup.
        const std::string cname = CanonicalFuncName(ba);
        if (cname == "count_star") {
            if (!ba.children.empty()) return RejectRoute(reason_out, "unsupported_count_star_arity");
            engine_agg_slots += 1u;
        } else if (cname == "count") {
            if (ba.children.empty()) {
                engine_agg_slots += 1u;
            } else if (ba.children.size() == 1u && ba.children[0]) {
                const Expression &arg = *ba.children[0];
                if (arg.HasSubquery() || arg.IsVolatile() || IsNestedSqlType(arg.return_type) ||
                    HasNonBinaryVarcharCollation(arg.return_type)) {
                    return RejectRoute(reason_out, "unsupported_count_arg_expression");
                }
                const Expression *inner = UnwrapDirectColRefOrCompressShell(arg, 0);
                if (inner == nullptr) {
                    return RejectRoute(reason_out, "computed_agg_input_not_supported");
                }
                if (!IsVarcharOrBlobType(inner->return_type) &&
                    !IsGpuSchedFixedWidthType(inner->return_type)) {
                    return RejectRoute(reason_out, "unsupported_count_arg_expression");
                }
                engine_agg_slots += 1u;
            } else {
                return RejectRoute(reason_out, "unsupported_count_arity");
            }
        } else if (cname == "sum" || cname == "sum_no_overflow") {
            if (ba.children.size() != 1u || !ba.children[0]) {
                return RejectRoute(reason_out, "unsupported_sum_arity");
            }
            const Expression *inner = UnwrapDirectColRefOrCompressShell(*ba.children[0], 0);
            if (inner == nullptr) return RejectRoute(reason_out, "computed_agg_input_not_supported");
            if (!IsGpuSchedNumericType(ba.children[0]->return_type) ||
                !IsGpuSchedNumericType(inner->return_type)) {
                return RejectRoute(reason_out, "unsupported_sum_input_type");
            }
            engine_agg_slots += 1u;
        } else if (cname == "min" || cname == "max") {
            if (ba.children.size() != 1u || !ba.children[0]) {
                return RejectRoute(reason_out, "unsupported_minmax_arity");
            }
            const Expression *inner = UnwrapDirectColRefOrCompressShell(*ba.children[0], 0);
            if (inner == nullptr) return RejectRoute(reason_out, "computed_agg_input_not_supported");
            if (!IsGpuSchedFixedWidthType(ba.children[0]->return_type) ||
                !IsGpuSchedFixedWidthType(inner->return_type)) {
                return RejectRoute(reason_out, "unsupported_minmax_input_type");
            }
            engine_agg_slots += 1u;
        } else if (cname == "avg") {
            if (ba.children.size() != 1u || !ba.children[0]) {
                return RejectRoute(reason_out, "unsupported_avg_arity");
            }
            const Expression *inner = UnwrapDirectColRefOrCompressShell(*ba.children[0], 0);
            if (inner == nullptr) return RejectRoute(reason_out, "computed_agg_input_not_supported");
            if (!IsGpuSchedNumericType(ba.children[0]->return_type) ||
                !IsGpuSchedNumericType(inner->return_type)) {
                return RejectRoute(reason_out, "unsupported_avg_input_type");
            }
            // AVG lowers to SUM + COUNT (2 engine aggregate slots).
            engine_agg_slots += 2u;
        } else {
            reason_out = MakeRouteReason("unsupported_aggregate_function_" + cname);
            return false;
        }

        if (engine_agg_slots > kMaxGpuSchedAggSlots) {
            return RejectRoute(reason_out, "aggregate_count_exceeds_16");
        }
    }

    for (size_t i = 0u; i < agg.extended_agg_specs.size(); ++i) {
        const ExecExtendedAggSpec &es = agg.extended_agg_specs[i];
        if (es.is_distinct || es.has_filter || es.is_quantile || es.is_m4_general_agg ||
            es.has_order_arg) {
            return RejectRoute(reason_out, "extended_aggregate_not_supported");
        }
    }
    return true;
}

bool IsNullsFirstOrder(ClientContext *client_opt, const ExecOrderSpec &ord) {
    if (ord.null_order == OrderByNullType::NULLS_FIRST) {
        return true;
    }
    if (ord.null_order == OrderByNullType::ORDER_DEFAULT && client_opt != nullptr) {
        const DBConfigOptions &opts = DBConfig::GetConfig(*client_opt).options;
        const bool is_desc =
            (ord.type == OrderType::DESCENDING) ||
            (ord.type == OrderType::ORDER_DEFAULT &&
             opts.default_order_type == OrderType::DESCENDING);
        switch (opts.default_null_order) {
        case DefaultOrderByNullType::NULLS_FIRST:
            return true;
        case DefaultOrderByNullType::NULLS_LAST:
            return false;
        case DefaultOrderByNullType::NULLS_FIRST_ON_ASC_LAST_ON_DESC:
            return !is_desc;
        case DefaultOrderByNullType::NULLS_LAST_ON_ASC_FIRST_ON_DESC:
            return is_desc;
        default:
            return true;
        }
    }
    return false;
}

bool TopNOrderResolvesToAggregateCol(const ExecNode &order_node,
                                     const std::vector<const ExecNode *> &mid_projs,
                                     const ExecNode &agg,
                                     size_t &agg_idx_out) {
    agg_idx_out = 0u;
    if (order_node.orders.size() != 1u || !order_node.orders[0].expression) return false;
    const Expression *expr = order_node.orders[0].expression.get();

    // Unwrap intermediate projections between TOP_N/ORDER_BY and AGGREGATE.
    for (size_t i = 0u; i < mid_projs.size() && expr != nullptr; ++i) {
        const ExecNode *proj = mid_projs[i];
        if (expr->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
            const BoundColumnRefExpression &cr = expr->Cast<BoundColumnRefExpression>();
            if (cr.depth != 0) return false;
            if (cr.binding.table_index == proj->table_index &&
                cr.binding.column_index < proj->expressions.size() &&
                proj->expressions[cr.binding.column_index]) {
                expr = proj->expressions[cr.binding.column_index].get();
            }
        } else if (expr->GetExpressionClass() == ExpressionClass::BOUND_REF) {
            const idx_t idx = expr->Cast<BoundReferenceExpression>().index;
            if (idx < proj->expressions.size() && proj->expressions[idx]) {
                expr = proj->expressions[idx].get();
            } else {
                return false;
            }
        } else {
            return false;
        }
    }

    if (expr == nullptr) return false;
    if (expr->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr->Cast<BoundColumnRefExpression>();
        if (cr.depth != 0) return false;
        if (cr.binding.table_index == agg.aggregate_index &&
            cr.binding.column_index < agg.expressions.size()) {
            agg_idx_out = static_cast<size_t>(cr.binding.column_index);
            return true;
        }
        // Fallback: match against agg.output_bindings beyond the group key prefix.
        for (size_t pos = agg.groups.size(); pos < agg.output_bindings.size(); ++pos) {
            if (agg.output_bindings[pos] == cr.binding) {
                const size_t rel = pos - agg.groups.size();
                if (rel < agg.expressions.size()) {
                    agg_idx_out = rel;
                    return true;
                }
            }
        }
        return false;
    }
    if (expr->GetExpressionClass() == ExpressionClass::BOUND_REF) {
        const idx_t idx = expr->Cast<BoundReferenceExpression>().index;
        if (idx >= agg.groups.size() && (idx - agg.groups.size()) < agg.expressions.size()) {
            agg_idx_out = static_cast<size_t>(idx - agg.groups.size());
            return true;
        }
    }
    return false;
}

bool ValidateSipJoinNode(ClientContext *client_opt,
                         ExecNode &join,
                         std::vector<ExecNode *> &probe_chain_out,
                         size_t &probe_side_idx_out,
                         std::string &reason_out) {
    probe_side_idx_out = 0u;
    if (join.kind != ExecNodeKind::COMPARISON_JOIN) {
        return RejectRoute(reason_out, "unsupported_join_kind_for_sip_probe");
    }
    switch (join.join_type) {
    case JoinType::INNER:
    case JoinType::SEMI:
    case JoinType::ANTI:
    case JoinType::LEFT:
        break;
    default:
        return RejectRoute(reason_out, "unsupported_join_type_for_sip_probe");
    }
    if (join.children.size() != 2u || !join.children[0] || !join.children[1]) {
        return RejectRoute(reason_out, "malformed_join_children");
    }
    if (join.join_predicate) {
        return RejectRoute(reason_out, "residual_join_predicate_not_supported");
    }
    if (join.join_conditions.empty()) return RejectRoute(reason_out, "empty_join_conditions");
    if (join.join_conditions.size() != 1u) {
        return RejectRoute(reason_out, "multi_key_join_not_supported");
    }
    const ExecJoinCondSpec &jc = join.join_conditions[0];
    if (jc.comparison != ExpressionType::COMPARE_EQUAL) {
        return RejectRoute(reason_out, "non_equi_join_condition");
    }
    if (!jc.left || !jc.right) return RejectRoute(reason_out, "null_join_key_expr");
    if (IsVarcharOrBlobType(jc.left->return_type) || IsVarcharOrBlobType(jc.right->return_type)) {
        return RejectRoute(reason_out, "varchar_join_key_not_supported");
    }
    if (!IsGpuSchedFixedWidthType(jc.left->return_type) ||
        !IsGpuSchedFixedWidthType(jc.right->return_type)) {
        return RejectRoute(reason_out, "non_fixed_join_key_not_supported");
    }
    const Expression *l_inner = UnwrapDirectColRefOrCompressShell(*jc.left, 0);
    const Expression *r_inner = UnwrapDirectColRefOrCompressShell(*jc.right, 0);
    if (l_inner == nullptr || r_inner == nullptr) {
        return RejectRoute(reason_out, "computed_join_key_not_supported");
    }
    if (!IsGpuSchedFixedWidthType(l_inner->return_type) ||
        !IsGpuSchedFixedWidthType(r_inner->return_type)) {
        return RejectRoute(reason_out, "non_fixed_join_key_not_supported");
    }
    if (l_inner->return_type != r_inner->return_type) {
        return RejectRoute(reason_out, "mismatched_join_key_types");
    }

    // LEFT / SEMI / ANTI always preserve/filter children[0], so children[0] must be
    // the `.tzdb`-backed Probe side. INNER may probe from either side.
    std::vector<ExecNode *> left_chain;
    bool left_has_filters = false;
    std::string left_reason;
    if (ValidateTzdbScanChain(client_opt, *join.children[0], left_chain, left_has_filters,
                              left_reason)) {
        probe_chain_out = std::move(left_chain);
        probe_side_idx_out = 0u;
        return true;
    }
    if (join.join_type == JoinType::INNER) {
        std::vector<ExecNode *> right_chain;
        bool right_has_filters = false;
        std::string right_reason;
        if (ValidateTzdbScanChain(client_opt, *join.children[1], right_chain, right_has_filters,
                                  right_reason)) {
            probe_chain_out = std::move(right_chain);
            probe_side_idx_out = 1u;
            return true;
        }
    }
    reason_out = left_reason.empty() ? MakeRouteReason("no_tzdb_probe_side_for_sip_join")
                                     : left_reason;
    return false;
}

// Validates that an AGGREGATE over a SIP COMPARISON_JOIN references at most 1 distinct
// build-side column and that any referenced build-side column fits losslessly in signed int64_t.
bool ValidateSipAggBuildPayloads(const ExecNode &agg,
                                 const std::vector<ExecNode *> &pre_agg_projs,
                                 const ExecNode &join,
                                 size_t probe_side_idx,
                                 std::string &reason_out) {
    const size_t build_side_idx = 1u - probe_side_idx;
    if (build_side_idx >= join.children.size() || !join.children[build_side_idx]) {
        return RejectRoute(reason_out, "malformed_join_children");
    }
    const ExecNode &build_child = *join.children[build_side_idx];
    std::unordered_map<uint64_t, LogicalType> build_bindings;
    const size_t nb = std::min<size_t>(build_child.output_bindings.size(),
                                       build_child.output_types.size());
    for (size_t i = 0u; i < nb; ++i) {
        build_bindings[PackBindingKey(build_child.output_bindings[i])] =
            build_child.output_types[i];
    }

    std::unordered_map<uint64_t, bool> referenced_build_cols_ok;
    auto inspect_agg_input = [&](const Expression &raw_expr) {
        const LogicalType outer_type = raw_expr.return_type;
        const Expression *e = UnwrapDirectColRefOrCompressShell(raw_expr, 0);
        for (size_t p = 0u; p < pre_agg_projs.size() && e != nullptr; ++p) {
            const ExecNode *proj = pre_agg_projs[p];
            if (e->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
                const BoundColumnRefExpression &cr = e->Cast<BoundColumnRefExpression>();
                if (cr.binding.table_index == proj->table_index &&
                    cr.binding.column_index < proj->expressions.size() &&
                    proj->expressions[cr.binding.column_index]) {
                    e = UnwrapDirectColRefOrCompressShell(
                        *proj->expressions[cr.binding.column_index], 0);
                }
            } else if (e->GetExpressionClass() == ExpressionClass::BOUND_REF) {
                const idx_t idx = e->Cast<BoundReferenceExpression>().index;
                if (idx < proj->expressions.size() && proj->expressions[idx]) {
                    e = UnwrapDirectColRefOrCompressShell(*proj->expressions[idx], 0);
                } else {
                    e = nullptr;
                }
            }
        }
        if (e == nullptr) return;

        uint64_t key = 0ULL;
        bool has_key = false;
        if (e->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
            key = PackBindingKey(e->Cast<BoundColumnRefExpression>().binding);
            has_key = true;
        } else if (e->GetExpressionClass() == ExpressionClass::BOUND_REF) {
            const idx_t idx = e->Cast<BoundReferenceExpression>().index;
            if (idx < join.output_bindings.size()) {
                key = PackBindingKey(join.output_bindings[idx]);
                has_key = true;
            }
        }
        if (!has_key) return;
        std::unordered_map<uint64_t, LogicalType>::const_iterator it = build_bindings.find(key);
        if (it != build_bindings.end()) {
            const bool type_ok = IsSipBuildPayloadSignedI64Type(it->second) &&
                                 IsSipBuildPayloadSignedI64Type(outer_type);
            std::unordered_map<uint64_t, bool>::iterator existing =
                referenced_build_cols_ok.find(key);
            if (existing == referenced_build_cols_ok.end()) {
                referenced_build_cols_ok[key] = type_ok;
            } else {
                existing->second = existing->second && type_ok;
            }
        }
    };

    for (size_t g = 0u; g < agg.groups.size(); ++g) {
        if (agg.groups[g]) inspect_agg_input(*agg.groups[g]);
    }
    for (size_t i = 0u; i < agg.expressions.size(); ++i) {
        if (agg.expressions[i] &&
            agg.expressions[i]->GetExpressionClass() == ExpressionClass::BOUND_AGGREGATE) {
            const BoundAggregateExpression &ba =
                agg.expressions[i]->Cast<BoundAggregateExpression>();
            for (size_t c = 0u; c < ba.children.size(); ++c) {
                if (ba.children[c]) inspect_agg_input(*ba.children[c]);
            }
        }
    }

    if (referenced_build_cols_ok.size() > 1u) {
        return RejectRoute(reason_out, "sip_agg_build_payload_not_supported");
    }
    if (referenced_build_cols_ok.size() == 1u && !referenced_build_cols_ok.begin()->second) {
        return RejectRoute(reason_out, "sip_agg_build_payload_not_supported");
    }
    return true;
}

void ResetGpuSchedFieldsRecursive(ExecNode &node, int depth) {
    if (depth > kMaxTreeDepth) return;
    node.phys_plan.gpu_sched_route = GpuSchedulerRouteKind::CpuOnly;
    node.phys_plan.gpu_sched_supports_spill = false;
    node.phys_plan.gpu_sched_ineligible_reason.clear();
    for (size_t i = 0u; i < node.children.size(); ++i) {
        if (node.children[i]) ResetGpuSchedFieldsRecursive(*node.children[i], depth + 1);
    }
}

void StampRouteOnSpine(const std::vector<ExecNode *> &spine,
                       GpuSchedulerRouteKind route,
                       bool supports_spill) {
    for (size_t i = 0u; i < spine.size(); ++i) {
        if (spine[i] != nullptr) {
            spine[i]->phys_plan.gpu_sched_route = route;
            spine[i]->phys_plan.gpu_sched_supports_spill = supports_spill;
            spine[i]->phys_plan.gpu_sched_ineligible_reason.clear();
        }
    }
}

GpuSchedulerRouteKind FailRootCpuOnly(ExecNode &root, const std::string &reason) {
    root.phys_plan.gpu_sched_route = GpuSchedulerRouteKind::CpuOnly;
    root.phys_plan.gpu_sched_supports_spill = false;
    root.phys_plan.gpu_sched_ineligible_reason =
        reason.empty() ? MakeRouteReason("ineligible_plan_shape") : reason;
    return GpuSchedulerRouteKind::CpuOnly;
}

const char *UnsupportedRootOperatorTag(ExecNodeKind kind) {
    switch (kind) {
    case ExecNodeKind::WINDOW: return "unsupported_operator_window";
    case ExecNodeKind::ASOF_JOIN: return "unsupported_operator_asof_join";
    case ExecNodeKind::SET_OP: return "unsupported_operator_set_op";
    case ExecNodeKind::DISTINCT: return "unsupported_operator_distinct";
    case ExecNodeKind::ORDER_BY: return "unsupported_operator_order_by";
    case ExecNodeKind::ANY_JOIN: return "unsupported_operator_any_join";
    case ExecNodeKind::CROSS_PRODUCT: return "unsupported_operator_cross_product";
    case ExecNodeKind::DELIM_JOIN: return "unsupported_operator_delim_join";
    case ExecNodeKind::DELIM_GET: return "unsupported_operator_delim_get";
    case ExecNodeKind::MATERIALIZED_CTE: return "unsupported_operator_materialized_cte";
    case ExecNodeKind::CTE_REF: return "unsupported_operator_cte_ref";
    case ExecNodeKind::CHUNK_GET: return "unsupported_operator_chunk_get";
    case ExecNodeKind::DUMMY_SCAN: return "unsupported_operator_dummy_scan";
    case ExecNodeKind::EMPTY_RESULT: return "unsupported_operator_empty_result";
    case ExecNodeKind::EXPRESSION_GET: return "unsupported_operator_expression_get";
    default: return nullptr;
    }
}

bool SubtreeHasGpuSchedulerRouteRec(const ExecNode &node, int depth) {
    if (depth > kMaxTreeDepth) return false;
    if (node.phys_plan.gpu_sched_route != GpuSchedulerRouteKind::CpuOnly) return true;
    for (size_t i = 0u; i < node.children.size(); ++i) {
        if (node.children[i] && SubtreeHasGpuSchedulerRouteRec(*node.children[i], depth + 1)) {
            return true;
        }
    }
    return false;
}

} // namespace

GpuSchedulerRouteKind ClassifyGpuSchedulerEligibility(ClientContext *client_opt,
                                                      ExecNode &root,
                                                      uint64_t vram_budget_bytes) {
    ResetGpuSchedFieldsRecursive(root, 0);

    if (const char *tag = UnsupportedRootOperatorTag(root.kind)) {
        return FailRootCpuOnly(root, MakeRouteReason(tag));
    }

    static const int64_t kMaxGpuSchedLimit =
        static_cast<int64_t>(std::numeric_limits<uint32_t>::max());

    std::vector<ExecNode *> spine;
    ExecNode *cur = &root;
    std::string reason;

    // 1. Optional leading PROJECTION(s) above TOP_N / LIMIT / AGGREGATE / COMPARISON_JOIN.
    std::vector<const ExecNode *> leading_projs;
    int proj_steps = 0;
    while (cur != nullptr && cur->kind == ExecNodeKind::PROJECTION && proj_steps < 16) {
        ++proj_steps;
        spine.push_back(cur);
        leading_projs.push_back(cur);
        if (cur->children.size() != 1u || !cur->children[0]) {
            return FailRootCpuOnly(root, MakeRouteReason("malformed_projection_child"));
        }
        cur = cur->children[0].get();
    }

    if (cur == nullptr) return FailRootCpuOnly(root, MakeRouteReason("null_plan_node"));
    if (const char *tag = UnsupportedRootOperatorTag(cur->kind)) {
        return FailRootCpuOnly(root, MakeRouteReason(tag));
    }

    // 2. Optional TOP_N or LIMIT (or unfused LIMIT -> ORDER_BY) above AGGREGATE.
    bool has_limit_k = false;
    const ExecNode *topn_order_node = nullptr;
    if (cur->kind == ExecNodeKind::TOP_N) {
        if (!cur->has_limit || cur->limit_val <= 0 || cur->limit_val > kMaxGpuSchedLimit) {
            return FailRootCpuOnly(root, MakeRouteReason("topn_invalid_limit"));
        }
        if (cur->has_offset && cur->offset_val != 0) {
            return FailRootCpuOnly(root, MakeRouteReason("topn_nonzero_offset_not_supported"));
        }
        if (cur->orders.size() != 1u || !cur->orders[0].expression) {
            return FailRootCpuOnly(root,
                                   MakeRouteReason("topn_order_not_single_aggregate_col"));
        }
        if (IsNullsFirstOrder(client_opt, cur->orders[0])) {
            return FailRootCpuOnly(root, MakeRouteReason("topn_nulls_first_not_supported"));
        }
        has_limit_k = true;
        topn_order_node = cur;
        spine.push_back(cur);
        if (cur->children.size() != 1u || !cur->children[0]) {
            return FailRootCpuOnly(root, MakeRouteReason("malformed_topn_child"));
        }
        cur = cur->children[0].get();
    } else if (cur->kind == ExecNodeKind::LIMIT) {
        if (!cur->expressions.empty()) {
            return FailRootCpuOnly(root, MakeRouteReason("limit_dynamic_expr_not_supported"));
        }
        if (!cur->has_limit || cur->limit_val <= 0 || cur->limit_val > kMaxGpuSchedLimit) {
            return FailRootCpuOnly(root, MakeRouteReason("limit_invalid_count"));
        }
        if (cur->has_offset && cur->offset_val != 0) {
            return FailRootCpuOnly(root, MakeRouteReason("limit_nonzero_offset_not_supported"));
        }
        has_limit_k = true;
        spine.push_back(cur);
        if (cur->children.size() != 1u || !cur->children[0]) {
            return FailRootCpuOnly(root, MakeRouteReason("malformed_limit_child"));
        }
        cur = cur->children[0].get();
        if (cur->kind == ExecNodeKind::ORDER_BY) {
            if (cur->orders.size() != 1u || !cur->orders[0].expression) {
                return FailRootCpuOnly(root,
                                       MakeRouteReason("topn_order_not_single_aggregate_col"));
            }
            if (IsNullsFirstOrder(client_opt, cur->orders[0])) {
                return FailRootCpuOnly(root, MakeRouteReason("topn_nulls_first_not_supported"));
            }
            topn_order_node = cur;
            spine.push_back(cur);
            if (cur->children.size() != 1u || !cur->children[0]) {
                return FailRootCpuOnly(root, MakeRouteReason("malformed_order_by_child"));
            }
            cur = cur->children[0].get();
        }
    }

    // Optional PROJECTION(s) between TOP_N/LIMIT and AGGREGATE/JOIN.
    std::vector<const ExecNode *> mid_projs;
    int mid_steps = 0;
    while (cur != nullptr && cur->kind == ExecNodeKind::PROJECTION && mid_steps < 16) {
        ++mid_steps;
        spine.push_back(cur);
        mid_projs.push_back(cur);
        if (cur->children.size() != 1u || !cur->children[0]) {
            return FailRootCpuOnly(root, MakeRouteReason("malformed_projection_child"));
        }
        cur = cur->children[0].get();
    }

    if (cur == nullptr) return FailRootCpuOnly(root, MakeRouteReason("null_plan_node"));
    if (const char *tag = UnsupportedRootOperatorTag(cur->kind)) {
        return FailRootCpuOnly(root, MakeRouteReason(tag));
    }

    // Distinct diagnostic for post-aggregate FILTER (HAVING).
    if (cur->kind == ExecNodeKind::FILTER) {
        const ExecNode *probe = (cur->children.size() == 1u) ? cur->children[0].get() : nullptr;
        int fsteps = 0;
        while (probe != nullptr &&
               (probe->kind == ExecNodeKind::FILTER || probe->kind == ExecNodeKind::PROJECTION) &&
               fsteps < 16) {
            ++fsteps;
            probe = (probe->children.size() == 1u) ? probe->children[0].get() : nullptr;
        }
        if (probe != nullptr && probe->kind == ExecNodeKind::AGGREGATE) {
            return FailRootCpuOnly(
                root, MakeRouteReason("post_aggregate_filter_having_not_supported"));
        }
    }

    auto validate_outer_projections = [&]() -> bool {
        for (size_t i = 0u; i < leading_projs.size(); ++i) {
            if (!ValidateProjectionAboveAgg(*leading_projs[i], reason)) return false;
        }
        for (size_t i = 0u; i < mid_projs.size(); ++i) {
            if (!ValidateProjectionAboveAgg(*mid_projs[i], reason)) return false;
        }
        return true;
    };

    // 3. Direct bare COMPARISON_JOIN (without top AGGREGATE) -> GpuSipProbe.
    if (cur->kind == ExecNodeKind::COMPARISON_JOIN) {
        if (has_limit_k) {
            return FailRootCpuOnly(root, MakeRouteReason("topn_over_bare_join_not_supported"));
        }
        for (size_t i = 0u; i < cur->output_types.size(); ++i) {
            if (IsNestedSqlType(cur->output_types[i])) {
                return FailRootCpuOnly(root, MakeRouteReason("nested_join_output_not_supported"));
            }
        }
        spine.push_back(cur);
        std::vector<ExecNode *> probe_chain;
        size_t probe_side_idx = 0u;
        if (!ValidateSipJoinNode(client_opt, *cur, probe_chain, probe_side_idx, reason)) {
            return FailRootCpuOnly(root, reason);
        }
        if (!validate_outer_projections()) return FailRootCpuOnly(root, reason);
        spine.insert(spine.end(), probe_chain.begin(), probe_chain.end());
        StampRouteOnSpine(spine, GpuSchedulerRouteKind::GpuSipProbe, false);
        return GpuSchedulerRouteKind::GpuSipProbe;
    }

    // 4. AGGREGATE -> either GpuSipProbe (if over COMPARISON_JOIN) or GpuScanAgg / GpuSpillAgg.
    if (cur->kind == ExecNodeKind::AGGREGATE) {
        ExecNode &agg = *cur;
        spine.push_back(&agg);

        // Validate AGGREGATE first so root-cause diagnostics (e.g. VARCHAR group key)
        // are reported accurately even when wrapped by an outer PROJECTION.
        if (!ValidateAggregateNode(agg, reason)) return FailRootCpuOnly(root, reason);
        if (!validate_outer_projections()) return FailRootCpuOnly(root, reason);
        if (has_limit_k && !mid_projs.empty()) {
            std::unordered_map<size_t, ast_analysis::ExactSignedIntBounds> bounds;
            ast_analysis::CollectTzdbAggGroupBoundsAst(client_opt, agg, bounds);
            vector<ColumnBinding> cur_binds = agg.output_bindings;
            if (ast_analysis::ProjChainMayThrowWithBoundsAst(mid_projs, bounds, cur_binds)) {
                return FailRootCpuOnly(root, MakeRouteReason("mid_projection_may_throw_under_limit"));
            }
        }
        if (topn_order_node != nullptr) {
            size_t agg_idx = 0u;
            if (!TopNOrderResolvesToAggregateCol(*topn_order_node, mid_projs, agg, agg_idx)) {
                return FailRootCpuOnly(root,
                                       MakeRouteReason("topn_order_not_single_aggregate_col"));
            }
            if (agg_idx < agg.expressions.size() && agg.expressions[agg_idx] &&
                agg.expressions[agg_idx]->GetExpressionClass() == ExpressionClass::BOUND_AGGREGATE) {
                const BoundAggregateExpression &ord_ba =
                    agg.expressions[agg_idx]->Cast<BoundAggregateExpression>();
                if (CanonicalFuncName(ord_ba) == "avg") {
                    return FailRootCpuOnly(root,
                                           MakeRouteReason("topn_order_by_avg_not_supported"));
                }
            }
        }
        if (agg.children.size() != 1u || !agg.children[0]) {
            return FailRootCpuOnly(root, MakeRouteReason("malformed_aggregate_child"));
        }

        // Unwrap optional PROJECTION(s) immediately below AGGREGATE.
        ExecNode *below_agg = agg.children[0].get();
        std::vector<ExecNode *> pre_agg_projs;
        int pre_steps = 0;
        while (below_agg != nullptr && below_agg->kind == ExecNodeKind::PROJECTION &&
               pre_steps < 16) {
            ++pre_steps;
            if (!ValidateProjectionAboveScan(*below_agg, reason)) {
                return FailRootCpuOnly(root, reason);
            }
            pre_agg_projs.push_back(below_agg);
            if (below_agg->children.size() != 1u || !below_agg->children[0]) {
                return FailRootCpuOnly(root, MakeRouteReason("malformed_projection_child"));
            }
            below_agg = below_agg->children[0].get();
        }

        if (below_agg == nullptr) {
            return FailRootCpuOnly(root, MakeRouteReason("null_aggregate_input"));
        }

        if (below_agg->kind == ExecNodeKind::COMPARISON_JOIN) {
            if (has_limit_k) {
                return FailRootCpuOnly(root,
                                       MakeRouteReason("topn_over_sip_join_not_supported"));
            }
            spine.insert(spine.end(), pre_agg_projs.begin(), pre_agg_projs.end());
            spine.push_back(below_agg);
            std::vector<ExecNode *> probe_chain;
            size_t probe_side_idx = 0u;
            if (!ValidateSipJoinNode(client_opt, *below_agg, probe_chain, probe_side_idx, reason)) {
                return FailRootCpuOnly(root, reason);
            }
            if (!ValidateSipAggBuildPayloads(agg, pre_agg_projs, *below_agg, probe_side_idx,
                                             reason)) {
                return FailRootCpuOnly(root, reason);
            }
            spine.insert(spine.end(), probe_chain.begin(), probe_chain.end());
            StampRouteOnSpine(spine, GpuSchedulerRouteKind::GpuSipProbe, false);
            return GpuSchedulerRouteKind::GpuSipProbe;
        }

        // Check for `.tzdb`-backed scan + filter chain below AGGREGATE.
        std::vector<ExecNode *> scan_chain;
        bool scan_has_filters = false;
        if (!ValidateTzdbScanChain(client_opt, *below_agg, scan_chain, scan_has_filters, reason)) {
            return FailRootCpuOnly(root, reason);
        }
        spine.insert(spine.end(), pre_agg_projs.begin(), pre_agg_projs.end());
        spine.insert(spine.end(), scan_chain.begin(), scan_chain.end());

        const bool is_grouped = !agg.groups.empty();
        // TenzzaGpuSchedSpillAggDesc has no filter support; only unfiltered grouped scans
        // with limit_k == 0 can execute via exec_spill_agg.
        const bool supports_spill = is_grouped && !has_limit_k && !scan_has_filters;

        // Determine if this unfiltered grouped `.tzdb` agg is a spill-first candidate
        // (purely tier-independent stats & VRAM budget).
        bool is_spill_candidate = false;
        if (supports_spill) {
            const uint64_t est_ndv =
                (agg.est_stats.populated && agg.est_stats.est_ndv > 0ULL)
                    ? agg.est_stats.est_ndv
                    : (agg.has_estimated_cardinality ? agg.estimated_cardinality : 0ULL);
            const uint64_t est_vram =
                (agg.phys_plan.estimated_vram_bytes > 0ULL)
                    ? agg.phys_plan.estimated_vram_bytes
                    : (agg.est_stats.populated ? agg.est_stats.est_vram_bytes : 0ULL);
            if (vram_budget_bytes > 0ULL) {
                const uint64_t half_budget = vram_budget_bytes / 2ULL;
                const uint64_t max_u64 = std::numeric_limits<uint64_t>::max();
                const uint64_t ndv_bytes =
                    (est_ndv > max_u64 / 64ULL) ? max_u64 : (est_ndv * 64ULL);
                if (est_vram > half_budget || ndv_bytes > half_budget) {
                    is_spill_candidate = true;
                }
            } else if (est_ndv >= kHighNdvSpillCandidateGroups) {
                is_spill_candidate = true;
            }
        }

        const GpuSchedulerRouteKind route = is_spill_candidate
                                                ? GpuSchedulerRouteKind::GpuSpillAgg
                                                : GpuSchedulerRouteKind::GpuScanAgg;
        StampRouteOnSpine(spine, route, supports_spill);
        return route;
    }

    if (has_limit_k) {
        return FailRootCpuOnly(root, MakeRouteReason("topn_without_aggregate_not_supported"));
    }
    return FailRootCpuOnly(root, MakeRouteReason("scan_without_aggregate_not_supported"));
}

bool SubtreeHasGpuSchedulerRoute(const ExecNode &root) {
    return SubtreeHasGpuSchedulerRouteRec(root, 0);
}

} // namespace tenzza
} // namespace duckdb
