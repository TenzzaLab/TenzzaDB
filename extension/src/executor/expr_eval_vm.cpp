// SPDX-License-Identifier: Apache-2.0
// Native GPU expression VM, string op runners, runtime state helpers,
// cast/decimal scaling, and join residual lowering. Strict -std=c++11.

#include "executor/dict_propagation.hpp"
#include "executor/expr_eval_internal.hpp"
#include "executor/expr_eval.hpp"
#include "executor/expr_eval_ext.hpp"
#include "executor/explain_analyze.hpp"
#include "executor/chunked_varchar_ops.hpp"
#include "abi/nested_column_bridge.hpp"
#include "abi/primitives_loader.hpp"
#include "abi/string_expr_loader.hpp"

#include "planner/fragment_tpch_ops.hpp"
#include "planner/expr_cast_policy.hpp"
#include "planner/expr_text_format.hpp"
#include "plan/gpu_capability_contract.hpp"
#include "planner/func_alias_canonical.hpp"
#include "executor/expr_eval_r7_math_fmt.hpp"
#include "executor/expr_eval_r8_ops.hpp"

#include "duckdb/common/allocator.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/exception/conversion_exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/common/types/decimal.hpp"
#include "duckdb/common/types/hugeint.hpp"
#include "duckdb/common/types/interval.hpp"
#include "duckdb/common/types/vector.hpp"
#include "duckdb/execution/expression_executor.hpp"
#include "duckdb/main/client_context.hpp"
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

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <unordered_map>


namespace duckdb {
namespace tenzza {

// ============================================================================
// ExecRuntimeState Methods
// ============================================================================

void ExecRuntimeState::RecordVariant(const std::string &variant_id,
                                        const std::string &operator_family) {
    if (variant_id.empty()) {
        return;
    }
    stats.executed_on_gpu = true;
    bool already = false;
    for (size_t i = 0; i < stats.executed_variants.size(); ++i) {
        if (stats.executed_variants[i] == variant_id) {
            already = true;
            break;
        }
    }
    if (!already) {
        stats.executed_variants.push_back(variant_id);
    }
    if (stats.primary_variant.empty()) {
        stats.primary_variant = variant_id;
        stats.primary_operator_family = operator_family;
    }
    if (profiler != nullptr) {
        profiler->RecordVariantOnActiveNode(variant_id);
    }
}

void ExecRuntimeState::RecordKernelLaunch(uint64_t count) {
    stats.gpu_kernel_launches += count;
    if (count > 0ULL) {
        stats.executed_on_gpu = true;
    }
}

// ============================================================================
// Collation Guards & Small Utilities
// ============================================================================

void CheckNonBinaryCollationInTypeOrThrow(const LogicalType &type) {
    std::string col;
    if (HasNonBinaryVarcharCollationInType(type, col)) {
        throw NotImplementedException("NON_BINARY_COLLATION: " + col);
    }
}

void CheckNonBinaryCollationOrThrow(const Expression &expr) {
    std::string col;
    if (ExprProgramLowerer::HasNonBinaryVarcharCollation(expr, col)) {
        throw NotImplementedException("NON_BINARY_COLLATION: " + col);
    }
}

namespace expr_eval_detail {

const StringExprEngineApiTable &RequireStringExprApi() {
    const StringExprEngineApiTable &api = GetStringExprEngineApi();
    if (!api.library_loaded || api.expr_eval_vm == nullptr ||
        api.expr_eval_microtile == nullptr || api.string_eval_flat == nullptr) {
        throw NotImplementedException(
            "Native GPU expr/string engine symbols unavailable in libtenzza_engine.so");
    }
    return api;
}

void SetInstr(TenzzaExprInstr &ins, uint8_t opcode, uint8_t dst, uint8_t s0, uint8_t s1, uint8_t s2,
              uint8_t rtype, uint8_t flags, uint8_t aux_u8, int64_t imm_i64,
              uint64_t imm_u64) {
    std::memset(&ins, 0, sizeof(ins));
    ins.opcode = opcode;
    ins.dst_reg = dst;
    ins.src0_reg = s0;
    ins.src1_reg = s1;
    ins.src2_reg = s2;
    ins.result_type = rtype;
    ins.flags = flags;
    ins.aux_u8 = aux_u8;
    ins.imm_i64 = imm_i64;
    ins.imm_u64 = imm_u64;
}

bool IsSignedIntOrDecimalType(const LogicalType &t) {
    switch (t.id()) {
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::HUGEINT:
    case LogicalTypeId::DECIMAL:
        return true;
    default:
        return false;
    }
}

bool IsAnyIntOrDecimalType(const LogicalType &t) {
    if (IsSignedIntOrDecimalType(t)) {
        return true;
    }
    switch (t.id()) {
    case LogicalTypeId::UTINYINT:
    case LogicalTypeId::USMALLINT:
    case LogicalTypeId::UINTEGER:
    case LogicalTypeId::UBIGINT:
        return true;
    default:
        return false;
    }
}

bool TryExtractConstString(const Expression &expr, bool &is_null, std::string &out_str) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
        return false;
    }
    const BoundConstantExpression &c = expr.Cast<BoundConstantExpression>();
    if (c.value.IsNull()) {
        is_null = true;
        out_str.clear();
        return true;
    }
    if (c.return_type.id() != LogicalTypeId::VARCHAR) {
        return false;
    }
    is_null = false;
    out_str = StringValue::Get(c.value);
    return true;
}

bool TryExtractConstInt64Value(const Expression &expr, bool &is_null, int64_t &out_val) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_CAST) {
        const BoundCastExpression &ce = expr.Cast<BoundCastExpression>();
        if (ce.child && !ce.try_cast && IsAnyIntOrDecimalType(ce.return_type) &&
            ce.return_type.id() != LogicalTypeId::DECIMAL) {
            return TryExtractConstInt64Value(*ce.child, is_null, out_val);
        }
    }
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
        return false;
    }
    const BoundConstantExpression &c = expr.Cast<BoundConstantExpression>();
    if (c.value.IsNull()) {
        is_null = true;
        out_val = 0LL;
        return true;
    }
    is_null = false;
    switch (c.return_type.id()) {
    case LogicalTypeId::TINYINT:
        out_val = static_cast<int64_t>(TinyIntValue::Get(c.value));
        return true;
    case LogicalTypeId::SMALLINT:
        out_val = static_cast<int64_t>(SmallIntValue::Get(c.value));
        return true;
    case LogicalTypeId::INTEGER:
        out_val = static_cast<int64_t>(IntegerValue::Get(c.value));
        return true;
    case LogicalTypeId::BIGINT:
        out_val = BigIntValue::Get(c.value);
        return true;
    case LogicalTypeId::UTINYINT:
        out_val = static_cast<int64_t>(UTinyIntValue::Get(c.value));
        return true;
    case LogicalTypeId::USMALLINT:
        out_val = static_cast<int64_t>(USmallIntValue::Get(c.value));
        return true;
    case LogicalTypeId::UINTEGER:
        out_val = static_cast<int64_t>(UIntegerValue::Get(c.value));
        return true;
    default:
        return false;
    }
}

// A cast can fuse only if the same logical conversion can run in the device VM.
bool RequiresRecursiveGpuEval(const Expression &expr) {
    if (expr.return_type.id() == LogicalTypeId::SQLNULL || expr.return_type.IsNested()) {
        return true;
    }
    switch (expr.GetExpressionClass()) {
    case ExpressionClass::BOUND_CAST: {
        const BoundCastExpression &ce = expr.Cast<BoundCastExpression>();
        if (!ce.child) {
            return true;
        }
        if (ce.child->return_type.id() == LogicalTypeId::SQLNULL &&
            ce.child->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT &&
            ResolveColumnType(ce.return_type).Supported()) return false;
        uint64_t metadata = 0u;
        return !PlanGpuCast(ce.child->return_type, ce.return_type, metadata) ||
               RequiresRecursiveGpuEval(*ce.child);
    }
    case ExpressionClass::BOUND_FUNCTION: {
        const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
        const std::string lname = CanonicalizeDuckDbFuncName(fn.function.name);
        if (lname == "substring" || lname == "left" || lname == "right" ||
            lname == "lower" || lname == "upper" ||
            lname == "trim" || lname == "ltrim" || lname == "rtrim" ||
            lname == "strpos" ||
            lname == "reverse" || lname == "repeat" || lname == "^@" ||
            lname == "strftime" || lname == "concat" || lname == "||" || lname == "concat_ws" ||
            lname == "replace" || lname == "split_part" ||
            lname == "regexp_matches" || lname == "regexp_full_match" ||
            lname == "regexp_extract" ||
            lname == "__internal_compress_string_utinyint" ||
            lname == "__internal_compress_string_usmallint" ||
            lname == "__internal_compress_string_uinteger" ||
            lname == "__internal_compress_string_ubigint" ||
            lname == "__internal_decompress_string" ||
            lname == "length_grapheme" || lname == "left_grapheme" ||
            lname == "right_grapheme" || lname == "substring_grapheme" ||
            lname == "substr_grapheme" ||
            lname == "hash" || lname == "md5" || lname == "md5_number" ||
            lname == "md5_number_lower" || lname == "md5_number_upper" ||
            lname == "sha256" || lname == "hex" || lname == "to_hex" ||
            lname == "from_hex" || lname == "base64" || lname == "from_base64" ||
            lname == "bin" || lname == "url_encode" || lname == "url_decode" ||
            lname == "encode" || lname == "decode" || lname == "bit_length" ||
            lname == "glob" || lname == "~~~" || lname == "!~~~" ||
            lname == "similar_to" || lname == "not_similar_to" ||
            lname == "printf" || lname == "format" ||
            lname == "dayname" || lname == "monthname" ||
            lname == "parse_dirname" || lname == "parse_dirpath" || lname == "parse_filename" ||
            lname == "strip_accents" || lname == "strptime" || lname == "try_strptime" ||
            lname == "sinh" || lname == "cosh" || lname == "tanh" ||
            lname == "asinh" || lname == "acosh" || lname == "atanh" ||
            lname == "cot" || lname == "even" || lname == "factorial" || lname == "!" ||
            lname == "gamma" || lname == "lgamma" || lname == "gcd" || lname == "lcm" ||
            lname == "nextafter" || lname == "signbit" || lname == "fdiv" ||
            lname == "list_extract" || lname == "array_extract" ||
            lname == "array_length" || lname == "list_count" ||
            lname == "list_contains" || lname == "array_contains" || lname == "list_has") {
            return true;
        }
        if ((lname == "greatest" || lname == "least") &&
            (fn.return_type.id() == LogicalTypeId::VARCHAR ||
             fn.return_type.id() == LogicalTypeId::HUGEINT ||
             (fn.return_type.id() == LogicalTypeId::DECIMAL &&
              DecimalType::GetWidth(fn.return_type) > 18u))) {
            return true;
        }
        if (lname == "length" && !fn.children.empty() && fn.children[0] &&
            fn.children[0]->return_type.id() == LogicalTypeId::LIST) {
            return true;
        }
        if ((lname == "floor" || lname == "ceil" || lname == "trunc" || lname == "round" ||
             lname == "sign") &&
            !fn.children.empty() && fn.children[0] &&
            (fn.children[0]->return_type.id() == LogicalTypeId::DECIMAL ||
             fn.children[0]->return_type.id() == LogicalTypeId::HUGEINT ||
             fn.children[0]->return_type.id() == LogicalTypeId::UHUGEINT ||
             fn.children[0]->return_type.IsIntegral() ||
             (lname == "round" && fn.children.size() == 2u && fn.children[1] &&
              fn.children[1]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT))) {
            return true;
        }
        if ((lname == "+" || lname == "-") && fn.children.size() == 2u && fn.children[0] &&
            fn.children[1] &&
            (fn.children[0]->return_type.id() == LogicalTypeId::INTERVAL ||
             fn.children[1]->return_type.id() == LogicalTypeId::INTERVAL)) {
            return true;
        }
        if (!fn.children.empty() && fn.children.back() &&
            fn.children.back()->return_type.id() == LogicalTypeId::INTERVAL) {
            return true;
        }
        if (lname == "regexp_replace") {
            bool is_direct_capture = false;
            if (fn.children.size() == 3u && fn.children[0] && fn.children[1] && fn.children[2]) {
                const ExpressionClass c0 = fn.children[0]->GetExpressionClass();
                bool pn = false, rn = false;
                std::string p, r;
                TenzzaDelimitedCaptureSpec cs;
                if ((c0 == ExpressionClass::BOUND_COLUMN_REF || c0 == ExpressionClass::BOUND_REF) &&
                    TryExtractConstString(*fn.children[1], pn, p) &&
                    TryExtractConstString(*fn.children[2], rn, r) && !pn && !rn &&
                    ParseAnchoredDelimitedCapture(p, r, cs)) {
                    is_direct_capture = true;
                }
            }
            if (!is_direct_capture) return true;
        }
        if ((lname == "~~*" || lname == "!~~*" ||
             lname == "ilike_escape" || lname == "not_ilike_escape") &&
            fn.children.size() >= 2u && fn.children[1]) {
            bool pat_null = false;
            std::string pat;
            if (TryExtractConstString(*fn.children[1], pat_null, pat) && !pat_null &&
                PatternHasNonAsciiBytes(pat)) {
                return true;
            }
        }
        if ((lname == "prefix" || lname == "suffix" || lname == "contains") &&
            fn.children.size() == 2u && fn.children[0] && fn.children[1] &&
            fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
            fn.children[1]->return_type.id() == LogicalTypeId::VARCHAR) {
            bool rhs_null = false;
            std::string rhs_lit;
            if (!TryExtractConstString(*fn.children[1], rhs_null, rhs_lit)) {
                return true;
            }
        }
        if ((lname == "~~" || lname == "!~~" || lname == "~~*" || lname == "!~~*" ||
             lname == "like_escape" || lname == "not_like_escape" ||
             lname == "ilike_escape" || lname == "not_ilike_escape" ||
             lname == "prefix" || lname == "suffix" || lname == "contains" ||
             lname == "strlen" || lname == "octet_length" || lname == "length" ||
             lname == "char_length" || lname == "character_length") &&
            !fn.children.empty() && fn.children[0] &&
            fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR) {
            const ExpressionClass c0 = fn.children[0]->GetExpressionClass();
            if (c0 != ExpressionClass::BOUND_COLUMN_REF && c0 != ExpressionClass::BOUND_REF) {
                return true;
            }
        }
        if (fn.return_type.id() == LogicalTypeId::HUGEINT &&
            lname != "__internal_decompress_integral_hugeint") {
            const bool unary_i128_ok =
                (fn.children.size() == 1u && fn.children[0] &&
                 fn.children[0]->return_type.id() == LogicalTypeId::HUGEINT &&
                 (lname == "-" || lname == "abs"));
            const bool binary_i128_ok =
                (fn.children.size() == 2u && fn.children[0] && fn.children[1] &&
                 fn.children[0]->return_type.id() == LogicalTypeId::HUGEINT &&
                 fn.children[1]->return_type.id() == LogicalTypeId::HUGEINT &&
                 (lname == "+" || lname == "-" || lname == "*"));
            if (!unary_i128_ok && !binary_i128_ok) {
                return true;
            }
        }
        // Session-timezone TIMESTAMPTZ calendar extract/trunc runs via dedicated TZDB GPU path,
        // while EXTRACT(epoch) and DATE_TRUNC(millisecond/microsecond) are TZ-independent.
        if ((lname == "date_trunc" || lname == "datetrunc" ||
             lname == "date_part" || lname == "datepart" || lname == "extract") &&
            fn.children.size() == 2u && fn.children[0] && fn.children[1] &&
            fn.children[1]->return_type.id() == LogicalTypeId::TIMESTAMP_TZ) {
            bool u_null = false;
            std::string u_str;
            if (!TryExtractConstString(*fn.children[0], u_null, u_str) || u_null) {
                return true;
            }
            const std::string nu = expr_lower_detail::NormalizeDatePartUnit(u_str);
            const bool is_trunc = (lname == "date_trunc" || lname == "datetrunc");
            const bool tz_indep = is_trunc ? (nu == "millisecond" || nu == "microsecond")
                                           : (nu == "epoch");
            if (!tz_indep) {
                return true;
            }
        }
        if (fn.children.size() == 1u && fn.children[0] &&
            fn.children[0]->return_type.id() == LogicalTypeId::TIMESTAMP_TZ &&
            lname != "epoch" &&
            (lname == "year" || lname == "quarter" || lname == "month" || lname == "day" ||
             lname == "dayofmonth" || lname == "hour" || lname == "minute" || lname == "second" ||
             lname == "millisecond" || lname == "milliseconds" || lname == "microsecond" ||
             lname == "microseconds" || lname == "dow" || lname == "dayofweek" ||
             lname == "weekday" || lname == "isodow" || lname == "doy" || lname == "dayofyear" ||
             lname == "week" || lname == "weekofyear" || lname == "isoyear" ||
             lname == "yearweek" || lname == "decade" || lname == "century" ||
             lname == "millennium" || lname == "julian" || lname == "era")) {
            return true;
        }
        for (size_t i = 0; i < fn.children.size(); ++i) {
            if (fn.children[i] && RequiresRecursiveGpuEval(*fn.children[i])) {
                return true;
            }
        }
        return false;
    }
    case ExpressionClass::BOUND_COMPARISON: {
        const BoundComparisonExpression &cmp = expr.Cast<BoundComparisonExpression>();
        if (cmp.GetExpressionType() == ExpressionType::COMPARE_DISTINCT_FROM ||
            cmp.GetExpressionType() == ExpressionType::COMPARE_NOT_DISTINCT_FROM) {
            // Fixed-width/BOOL/I128 IS [NOT] DISTINCT FROM and IS [NOT] TRUE/FALSE fuse directly
            // into E3/E4 (opcodes 74, 75, 77..80); route VARCHAR, SQLNULL, or mismatched types
            // through recursive GPU eval.
            if (!cmp.left || !cmp.right ||
                cmp.left->return_type.id() == LogicalTypeId::VARCHAR ||
                cmp.right->return_type.id() == LogicalTypeId::VARCHAR ||
                cmp.left->return_type.id() == LogicalTypeId::SQLNULL ||
                cmp.right->return_type.id() == LogicalTypeId::SQLNULL) {
                return true;
            }
            TenzzaDType ldt = TENZZA_DTYPE_I64, rdt = TENZZA_DTYPE_I64;
            uint8_t lw = 0u, ls = 0u, rw = 0u, rs = 0u;
            if (!ExprProgramLowerer::TryMapLogicalTypeToDType(cmp.left->return_type, ldt, lw,
                                                                 ls) ||
                !ExprProgramLowerer::TryMapLogicalTypeToDType(cmp.right->return_type, rdt, rw,
                                                                 rs) ||
                ldt != rdt ||
                (cmp.left->return_type.id() == LogicalTypeId::DECIMAL && ls != rs)) {
                return true;
            }
        }
        return (cmp.left && RequiresRecursiveGpuEval(*cmp.left)) ||
               (cmp.right && RequiresRecursiveGpuEval(*cmp.right));
    }
    case ExpressionClass::BOUND_CONJUNCTION: {
        const BoundConjunctionExpression &conj = expr.Cast<BoundConjunctionExpression>();
        for (size_t i = 0; i < conj.children.size(); ++i) {
            if (conj.children[i] && RequiresRecursiveGpuEval(*conj.children[i])) {
                return true;
            }
        }
        return false;
    }
    case ExpressionClass::BOUND_OPERATOR: {
        const BoundOperatorExpression &op = expr.Cast<BoundOperatorExpression>();
        if (op.GetExpressionType() == ExpressionType::OPERATOR_COALESCE &&
            IsSplitPartCoalescePattern(op)) {
            return true;
        }
        if (op.GetExpressionType() == ExpressionType::COMPARE_IN ||
            op.GetExpressionType() == ExpressionType::COMPARE_NOT_IN) {
            // Allow small non-VARCHAR IN / NOT IN (<= 8 RHS items of matching native dtype)
            // to lower into a single fused E3/E4 program via ExprProgramLowerer.
            bool can_fuse_in = (op.children.size() >= 2 && op.children.size() <= 9 &&
                                op.children[0] &&
                                op.children[0]->return_type.id() != LogicalTypeId::VARCHAR &&
                                op.children[0]->return_type.id() != LogicalTypeId::SQLNULL);
            TenzzaDType lhs_dt = TENZZA_DTYPE_I64;
            uint8_t lw = 0u, ls = 0u;
            if (can_fuse_in) {
                can_fuse_in = ExprProgramLowerer::TryMapLogicalTypeToDType(
                    op.children[0]->return_type, lhs_dt, lw, ls);
            }
            for (size_t i = 1; can_fuse_in && i < op.children.size(); ++i) {
                if (!op.children[i]) {
                    can_fuse_in = false;
                    break;
                }
                const LogicalType &rt = op.children[i]->return_type;
                if (rt.id() == LogicalTypeId::SQLNULL) {
                    continue;
                }
                if (rt.id() == LogicalTypeId::VARCHAR) {
                    can_fuse_in = false;
                    break;
                }
                TenzzaDType rdt = TENZZA_DTYPE_I64;
                uint8_t rw = 0u, rs = 0u;
                if (!ExprProgramLowerer::TryMapLogicalTypeToDType(rt, rdt, rw, rs) ||
                    rdt != lhs_dt ||
                    (op.children[0]->return_type.id() == LogicalTypeId::DECIMAL &&
                     (rt.id() != LogicalTypeId::DECIMAL || rs != ls))) {
                    can_fuse_in = false;
                }
            }
            if (!can_fuse_in) {
                return true;
            }
        }
        for (size_t i = 0; i < op.children.size(); ++i) {
            if (op.children[i] && RequiresRecursiveGpuEval(*op.children[i])) {
                return true;
            }
        }
        return false;
    }
    case ExpressionClass::BOUND_BETWEEN: {
        const BoundBetweenExpression &b = expr.Cast<BoundBetweenExpression>();
        return (b.input && RequiresRecursiveGpuEval(*b.input)) ||
               (b.lower && RequiresRecursiveGpuEval(*b.lower)) ||
               (b.upper && RequiresRecursiveGpuEval(*b.upper));
    }
    case ExpressionClass::BOUND_CASE: {
        const BoundCaseExpression &ce = expr.Cast<BoundCaseExpression>();
        // Route VARCHAR CASE with column/computed branches through recursive evaluator so
        // store-ref VARCHAR branches use selective gather. When all THEN/ELSE arms are short
        // constant literals (or NULL), let E4 lower the entire CASE into one fused GPU pass.
        if (ce.return_type.id() == LogicalTypeId::VARCHAR) {
            bool all_const_lits = !ce.IsVolatile();
            size_t lit_count = 0u;
            size_t lit_bytes = 0u;
            auto check_const_str_arm = [&](const Expression &arm) -> bool {
                if (arm.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
                    return false;
                }
                const Value &v = arm.Cast<BoundConstantExpression>().value;
                if (v.IsNull()) {
                    return true;
                }
                if (v.type().id() != LogicalTypeId::VARCHAR) {
                    return false;
                }
                const std::string &s = StringValue::Get(v);
                ++lit_count;
                lit_bytes += s.size();
                return lit_count <= TENZZA_EXPR_MAX_CONST_STRINGS &&
                       lit_bytes <= TENZZA_EXPR_CONST_STRING_POOL_BYTES;
            };
            for (size_t i = 0; all_const_lits && i < ce.case_checks.size(); ++i) {
                if (!ce.case_checks[i].then_expr ||
                    !check_const_str_arm(*ce.case_checks[i].then_expr)) {
                    all_const_lits = false;
                }
            }
            if (all_const_lits && ce.else_expr && !check_const_str_arm(*ce.else_expr)) {
                all_const_lits = false;
            }
            if (!all_const_lits) {
                return true;
            }
        }
        for (size_t i = 0; i < ce.case_checks.size(); ++i) {
            if ((ce.case_checks[i].when_expr &&
                 RequiresRecursiveGpuEval(*ce.case_checks[i].when_expr)) ||
                (ce.case_checks[i].then_expr &&
                 RequiresRecursiveGpuEval(*ce.case_checks[i].then_expr))) {
                return true;
            }
        }
        return ce.else_expr && RequiresRecursiveGpuEval(*ce.else_expr);
    }
    default:
        return false;
    }
}

// Evaluates a single extracted string operation on a GPU VARCHAR column via S2 (native Flat).
DeviceColumn EvaluateStringOpOnGpu(ExecRuntimeState &state, const LoweredStringOp &op,
                                      const DeviceColumn &src_col) {
    if (op.like_desc.collation_is_non_binary != 0u || op.slice_desc.collation_is_non_binary != 0u) {
        throw NotImplementedException("NON_BINARY_COLLATION in string operation");
    }
    if (src_col.dtype != TENZZA_DTYPE_VARCHAR) {
        throw InternalException("EvaluateStringOpOnGpu requires VARCHAR input column");
    }
    const StringExprEngineApiTable &api = RequireStringExprApi();

    LogicalType out_ltype = LogicalType::BOOLEAN;
    TenzzaDType out_dtype = TENZZA_DTYPE_BOOL;
    if (op.op_kind == TENZZA_STR_OP_STRLEN_BYTES || op.op_kind == TENZZA_STR_OP_LENGTH_UTF8) {
        out_ltype = LogicalType::BIGINT;
        out_dtype = TENZZA_DTYPE_I64;
    } else if (op.op_kind == TENZZA_STR_OP_SUBSTRING_UTF8 ||
               op.op_kind == TENZZA_STR_OP_HOST_EXTRACT) {
        out_ltype = LogicalType::VARCHAR;
        out_dtype = TENZZA_DTYPE_VARCHAR;
    }

    if (src_col.row_count == 0ULL) {
        return AllocateDeviceColumn(out_ltype, out_dtype, 0ULL, 0ULL, true, state.device_id);
    }

    TenzzaLikePatternDesc like_desc = op.BuildLikeDesc();
    if (op.op_kind == TENZZA_STR_OP_NEQ) {
        // Native TENZZA_STR_OP_NEQ already implements inequality; clearing negated avoids double-negation.
        like_desc.negated = 0u;
    }
    const TenzzaLikePatternDesc *pat_ptr = op.has_like_desc ? &like_desc : nullptr;
    const TenzzaStringSliceDesc *slice_ptr = op.has_slice_desc ? &op.slice_desc : nullptr;

    if (op.has_like_desc && op.like_desc.case_insensitive != 0u &&
        PatternHasNonAsciiBytes(op.pattern_storage)) {
        DeviceColumn unicode_res;
        if (TryEvalNonAsciiIlikeLoweredOpOnGpu(state, src_col, op, unicode_res)) {
            return unicode_res;
        }
    }

    // S1 compressed string engine operates natively on both VARCHAR_NATIVE_REF and
    // VARCHAR_DICT_REF; materialize only when str.s2_flat is explicitly forced.
    const DeviceColumn *eff_src = &src_col;
    DeviceColumn flat_holder;
    const bool force_flat_str = (state.forced_variant == "str.s2_flat");
    if (!force_flat_str && !state.disable_specializations && src_col.IsTransientDict() &&
        (out_dtype == TENZZA_DTYPE_BOOL || out_dtype == TENZZA_DTYPE_I64)) {
        DeviceColumn dict_res;
        if (TryEvalUnaryStringOpOnTransientDict(state, src_col, op, out_ltype, out_dtype,
                                                dict_res)) {
            return dict_res;
        }
    }
    if ((force_flat_str && src_col.IsStoreRef()) || src_col.IsIndexedStoreRef() ||
        src_col.IsTransientDict()) {
        flat_holder = MaterializeStoreRefToFlatOnGpu(src_col, state.device_id);
        eff_src = &flat_holder;
    }

    const bool is_compressed_src =
        eff_src->IsDirectStoreRef() &&
        (eff_src->storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF ||
         eff_src->storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF);
    uint64_t varchar_cap = 0ULL;
    if (out_dtype == TENZZA_DTYPE_VARCHAR) {
        if (is_compressed_src && eff_src->byte_count == 0ULL) {
            if (op.op_kind == TENZZA_STR_OP_SUBSTRING_UTF8 && op.has_slice_desc &&
                op.slice_desc.slice_len >= 0LL) {
                const uint64_t per_row =
                    std::min<uint64_t>(256ULL, static_cast<uint64_t>(op.slice_desc.slice_len) * 4ULL);
                varchar_cap = std::max<uint64_t>(4096ULL, eff_src->row_count * per_row);
            } else {
                varchar_cap = std::max<uint64_t>(4096ULL, eff_src->row_count * 16ULL);
            }
            const uint64_t kMaxInitialGuess = 1024ULL << 20;
            if (varchar_cap > kMaxInitialGuess) {
                varchar_cap = kMaxInitialGuess;
            }
        } else {
            varchar_cap = std::max<uint64_t>(16ULL, eff_src->byte_count);
        }
    }

    for (int attempt = 0; attempt < 4; ++attempt) {
        DeviceColumn dst = AllocateDeviceColumn(out_ltype, out_dtype, eff_src->row_count,
                                                   varchar_cap, true, state.device_id);
        const TenzzaColumnView src_view = eff_src->MakeView();
        TenzzaColumnView dst_view = dst.MakeMutableView();
        const bool want_capture_v2 =
            (op.op_kind == TENZZA_STR_OP_HOST_EXTRACT && op.has_capture_spec);
        int32_t rc = TENZZA_STRING_ERR_UNSUPPORTED_OP;
        if (is_compressed_src) {
            if (want_capture_v2) {
                if (api.string_eval_compressed_capture != nullptr) {
                    rc = api.string_eval_compressed_capture(
                        &src_view, static_cast<int32_t>(op.op_kind), pat_ptr, slice_ptr,
                        &op.capture_spec, &dst_view, state.device_id);
                } else {
                    throw NotImplementedException(
                        "tenzza_string_eval_compressed_capture unavailable for parameterized delimited capture");
                }
            } else if (api.string_eval_compressed != nullptr) {
                rc = api.string_eval_compressed(
                    &src_view, static_cast<int32_t>(op.op_kind), pat_ptr, slice_ptr,
                    &dst_view, state.device_id);
            } else {
                throw NotImplementedException(
                    "tenzza_string_eval_compressed unavailable for compressed string op");
            }
        } else {
            if (want_capture_v2) {
                if (api.string_eval_flat_capture != nullptr) {
                    rc = api.string_eval_flat_capture(
                        &src_view, static_cast<int32_t>(op.op_kind), pat_ptr, slice_ptr,
                        &op.capture_spec, &dst_view, state.device_id);
                } else {
                    throw NotImplementedException(
                        "tenzza_string_eval_flat_capture unavailable for parameterized delimited capture");
                }
            } else {
                rc = api.string_eval_flat(
                    &src_view, static_cast<int32_t>(op.op_kind), pat_ptr, slice_ptr, &dst_view,
                    state.device_id);
            }
        }
        if (rc == TENZZA_STRING_ERR_BUFFER_TOO_SMALL && out_dtype == TENZZA_DTYPE_VARCHAR) {
            const uint64_t kMaxFlatVarcharCap = 0xF0000000ULL;
            if (dst_view.byte_count > kMaxFlatVarcharCap) {
                throw FlatVarcharOverflowException(
                    "NATIVE_PLAN_UNAVAILABLE: string_eval: materialized flat VARCHAR output exceeds 32-bit offset limit");
            }
            if (attempt < 3) {
                uint64_t next_cap = std::max<uint64_t>(dst_view.byte_count, varchar_cap * 2ULL);
                if (next_cap > kMaxFlatVarcharCap) {
                    next_cap = (dst_view.byte_count > varchar_cap) ? dst_view.byte_count
                                                                   : kMaxFlatVarcharCap;
                }
                if (next_cap > varchar_cap) {
                    varchar_cap = next_cap;
                    continue;
                }
            }
        }
        if (rc != TENZZA_STRING_OK) {
            MapStringEngineStatusToDuckDBException(rc, "EvaluateStringOpOnGpu");
        }
        dst.row_count = dst_view.row_count;
        dst.byte_count = dst_view.byte_count;
        dst.has_nulls = (dst_view.has_nulls != 0u);
        if (dst.dtype == TENZZA_DTYPE_VARCHAR) {
            EnsureVarcharLengthsOnGpu(dst, state.device_id);
        }
        state.RecordVariant(is_compressed_src ? "str.s1_compressed" : "str.s2_flat",
                            is_compressed_src ? "filtered_string_contains_count"
                                              : "string_flat");
        state.RecordKernelLaunch(1ULL);
        return dst;
    }
    throw InternalException("EvaluateStringOpOnGpu failed after buffer resize");
}

// Evaluates an extended S1/S2 string op (op codes 18..23) on a GPU VARCHAR column.
// Returns false ONLY on TENZZA_STRING_ERR_UNSUPPORTED_OP (e.g., non-ASCII UTF-8 bytes detected
// by GPU ASCII fast path) so the caller can cleanly fall back to DuckDB scalar evaluation.
bool TryEvaluateExtendedStringOpOnGpu(ExecRuntimeState &state, int32_t op_code,
                                      const DeviceColumn &src_col,
                                      const TenzzaLikePatternDesc *pat_ptr,
                                      const LogicalType &out_ltype, TenzzaDType out_dtype,
                                      DeviceColumn &out_col) {
    CheckNonBinaryCollationInTypeOrThrow(src_col.logical_type);
    CheckNonBinaryCollationInTypeOrThrow(out_ltype);
    if (pat_ptr != nullptr && pat_ptr->collation_is_non_binary != 0u) {
        throw NotImplementedException("NON_BINARY_COLLATION in string operation");
    }
    if (src_col.dtype != TENZZA_DTYPE_VARCHAR) {
        throw InternalException("TryEvaluateExtendedStringOpOnGpu requires VARCHAR input column");
    }
    const StringExprEngineApiTable &api = RequireStringExprApi();

    if (src_col.row_count == 0ULL) {
        out_col = AllocateDeviceColumn(out_ltype, out_dtype, 0ULL, 0ULL, true, state.device_id);
        return true;
    }

    const DeviceColumn *eff_src = &src_col;
    DeviceColumn flat_holder;
    const bool force_flat_str = (state.forced_variant == "str.s2_flat");
    if ((force_flat_str && src_col.IsStoreRef()) || src_col.IsIndexedStoreRef() ||
        src_col.IsTransientDict()) {
        flat_holder = MaterializeStoreRefToFlatOnGpu(src_col, state.device_id);
        eff_src = &flat_holder;
    }

    const bool is_compressed_src =
        eff_src->IsDirectStoreRef() &&
        (eff_src->storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF ||
         eff_src->storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF);
    if (is_compressed_src && !force_flat_str && !state.disable_specializations &&
        state.forced_variant.empty() &&
        out_dtype == TENZZA_DTYPE_VARCHAR &&
        (op_code == kStrOpTrimWs || op_code == kStrOpLtrimWs || op_code == kStrOpRtrimWs)) {
        TenzzaFusedStringChainDesc desc;
        std::memset(&desc, 0, sizeof(desc));
        desc.chain_kind = TENZZA_STR_CHAIN_SLICE_TRIM_WS;
        desc.trim_side_flags =
            (op_code == kStrOpLtrimWs) ? 1u : ((op_code == kStrOpRtrimWs) ? 2u : 3u);
        if (TryRunFusedChainDescOnGpu(state, *eff_src, desc, out_ltype, TENZZA_DTYPE_VARCHAR,
                                      "str.s1_compressed", out_col)) {
            return true;
        }
    }
    uint64_t varchar_cap = 0ULL;
    if (out_dtype == TENZZA_DTYPE_VARCHAR) {
        if (is_compressed_src && eff_src->byte_count == 0ULL) {
            varchar_cap = std::max<uint64_t>(4096ULL, eff_src->row_count * 16ULL);
            const uint64_t kMaxInitialGuess = 1024ULL << 20;
            if (varchar_cap > kMaxInitialGuess) {
                varchar_cap = kMaxInitialGuess;
            }
        } else {
            varchar_cap = std::max<uint64_t>(16ULL, eff_src->byte_count);
        }
    }

    for (int attempt = 0; attempt < 4; ++attempt) {
        DeviceColumn dst = AllocateDeviceColumn(out_ltype, out_dtype, eff_src->row_count,
                                                   varchar_cap, true, state.device_id);
        const TenzzaColumnView src_view = eff_src->MakeView();
        TenzzaColumnView dst_view = dst.MakeMutableView();
        int32_t rc = TENZZA_STRING_ERR_UNSUPPORTED_OP;
        if (is_compressed_src) {
            if (api.string_eval_compressed != nullptr) {
                rc = api.string_eval_compressed(&src_view, op_code, pat_ptr, nullptr, &dst_view,
                                                state.device_id);
            } else {
                return false;
            }
        } else {
            rc = api.string_eval_flat(&src_view, op_code, pat_ptr, nullptr, &dst_view,
                                          state.device_id);
        }
        if (rc == TENZZA_STRING_ERR_UNSUPPORTED_OP) {
            return false;
        }
        if (rc == TENZZA_STRING_ERR_BUFFER_TOO_SMALL && out_dtype == TENZZA_DTYPE_VARCHAR) {
            const uint64_t kMaxFlatVarcharCap = 0xF0000000ULL;
            if (dst_view.byte_count > kMaxFlatVarcharCap) {
                throw FlatVarcharOverflowException(
                    "NATIVE_PLAN_UNAVAILABLE: string_eval: materialized flat VARCHAR output exceeds 32-bit offset limit");
            }
            if (attempt < 3) {
                uint64_t next_cap = std::max<uint64_t>(dst_view.byte_count, varchar_cap * 2ULL);
                if (next_cap > kMaxFlatVarcharCap) {
                    next_cap = (dst_view.byte_count > varchar_cap) ? dst_view.byte_count
                                                                   : kMaxFlatVarcharCap;
                }
                if (next_cap > varchar_cap) {
                    varchar_cap = next_cap;
                    continue;
                }
            }
        }
        if (rc != TENZZA_STRING_OK) {
            MapStringEngineStatusToDuckDBException(rc, "TryEvaluateExtendedStringOpOnGpu");
        }
        dst.row_count = dst_view.row_count;
        dst.byte_count = dst_view.byte_count;
        dst.has_nulls = (dst_view.has_nulls != 0u);
        if (dst.dtype == TENZZA_DTYPE_VARCHAR) {
            EnsureVarcharLengthsOnGpu(dst, state.device_id);
        }
        state.RecordVariant(is_compressed_src ? "str.s1_compressed" : "str.s2_flat",
                            is_compressed_src ? "filtered_string_contains_count"
                                              : "string_flat");
        state.RecordKernelLaunch(1ULL);
        out_col = std::move(dst);
        return true;
    }
    return false;
}

namespace {
thread_local int t_allowed_masked_try_host_depth = 0;
} // namespace

void EnterAllowedMaskedTryHostScope() {
    ++t_allowed_masked_try_host_depth;
}

void LeaveAllowedMaskedTryHostScope() {
    --t_allowed_masked_try_host_depth;
}

bool IsInsideAllowedMaskedTryHostScope() {
    return t_allowed_masked_try_host_depth > 0;
}

static bool IsAssertZeroUnexpectedHostScalarEnabled() {
    const char *env = std::getenv("TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR");
    return env != nullptr && env[0] != '\0' && env[0] != '0';
}

static bool IsThrowOnlyNativeGpuHostReproLeaf(const Expression &expr) {
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_CAST) {
        return !expr.Cast<BoundCastExpression>().try_cast;
    }
    if (cls == ExpressionClass::BOUND_FUNCTION) {
        const std::string name =
            CanonicalizeDuckDbFuncName(expr.Cast<BoundFunctionExpression>().function.name);
        return name == "error" || name == "format" || name == "printf" ||
               name == "timezone" || name == "make_timestamptz" || name == "strptime" ||
               name == "chr" || name == "lpad" || name == "rpad" ||
               name == "from_hex" || name == "from_base64" || name == "unbin" ||
               name == "decode" || name == "url_decode" || name == "to_base" ||
               name == "make_date" || name == "make_timestamp" ||
               name == "make_timestamp_ns" || name == "make_time" ||
               name == "like_escape" || name == "not_like_escape" ||
               name == "ilike_escape" || name == "not_ilike_escape" ||
               name == "regexp_matches" || name == "regexp_full_match" ||
               name == "regexp_extract" || name == "regexp_replace";
    }
    return false;
}

// Evaluates a single non-GPU-lowerable leaf Expression node (whose children are already
// evaluated on GPU) using DuckDB's scalar ExpressionExecutor and uploads the result to GPU.
// Never loads or references libtenzza_engine.so.
DeviceColumn EvaluateLeafNodeViaDuckDB(ExecRuntimeState &state, const Expression &orig_expr,
                                          const std::vector<const DeviceColumn *> &child_cols,
                                          const std::vector<LogicalType> &child_types,
                                          uint64_t row_count_hint) {
    const bool assert_zero_host = IsAssertZeroUnexpectedHostScalarEnabled();
    const uint64_t total_rows = child_cols.empty() ? row_count_hint : child_cols[0]->row_count;
    TenzzaDType out_dtype = TENZZA_DTYPE_I64;
    if (!TryMapLogicalTypeToBridgeDType(orig_expr.return_type, out_dtype)) {
        if (assert_zero_host) {
            throw InternalException(
                "[TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR] Unsupported expression return type: " +
                orig_expr.return_type.ToString() + " (" + orig_expr.ToString() + ")");
        }
        throw NotImplementedException("Unsupported expression return type: " +
                                      orig_expr.return_type.ToString());
    }
    if (total_rows == 0ULL) {
        return AllocateDeviceColumn(orig_expr.return_type, out_dtype, 0ULL, 0ULL, true,
                                    state.device_id);
    }

    bool throw_only_error_repro = false;
    if (assert_zero_host) {
        plan::ExprCapabilityOptions cap_opts;
        cap_opts.reject_volatile = false;
        std::string cap_reason;
        const plan::ExprGpuCapability cap =
            plan::ClassifyExprLeafCapability(orig_expr, &cap_reason, cap_opts);
        if (cap == plan::ExprGpuCapability::ALLOWED_MASKED_HOST ||
            (cap == plan::ExprGpuCapability::UNSUPPORTED &&
             IsInsideAllowedMaskedTryHostScope())) {
            // Permitted calibration sentinel (levenshtein) or admitted non-NATIVE_GPU OPERATOR_TRY leaf.
        } else if (cap == plan::ExprGpuCapability::NATIVE_GPU &&
                   IsThrowOnlyNativeGpuHostReproLeaf(orig_expr)) {
            // Strict CAST / throwing NATIVE_GPU leaf: run DuckDB strictly to reproduce the exact
            // SQL execution error; if it completes without throwing, fail loud immediately!
            throw_only_error_repro = true;
        } else {
            throw InternalException(
                "[TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR] Unexpected host scalar evaluation of " +
                std::string(cap == plan::ExprGpuCapability::NATIVE_GPU ? "NATIVE_GPU"
                                                                       : "UNSUPPORTED") +
                " leaf: " + orig_expr.ToString() +
                (cap_reason.empty() ? std::string() : (" (" + cap_reason + ")")));
        }
    }
    if (!throw_only_error_repro) {
        state.stats.host_scalar_rows += total_rows;
    }

    // Clone only this single leaf node, replacing its immediate children with BoundReferenceExpression(i).
    unique_ptr<Expression> leaf = orig_expr.Copy();
    if (leaf->GetExpressionClass() == ExpressionClass::BOUND_CAST) {
        BoundCastExpression &ce = leaf->Cast<BoundCastExpression>();
        ce.child = make_uniq<BoundReferenceExpression>(child_types[0], 0);
    } else if (leaf->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
        BoundFunctionExpression &fn = leaf->Cast<BoundFunctionExpression>();
        for (size_t i = 0; i < fn.children.size() && i < child_types.size(); ++i) {
            fn.children[i] = make_uniq<BoundReferenceExpression>(child_types[i], i);
        }
    } else {
        if (assert_zero_host) {
            throw InternalException(
                "[TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR] Unsupported leaf expression class in scalar fallback: " +
                orig_expr.ToString());
        }
        throw NotImplementedException("Unsupported leaf expression class in scalar fallback: " +
                                      orig_expr.ToString());
    }

    ExpressionExecutor executor(state.exec_ctx.client);
    executor.AddExpression(*leaf);

    vector<LogicalType> in_types;
    for (size_t i = 0; i < child_types.size(); ++i) {
        in_types.push_back(child_types[i]);
    }
    vector<LogicalType> out_types;
    out_types.push_back(orig_expr.return_type);

    ColumnDataCollection out_coll(state.exec_ctx.client, out_types);
    ColumnDataAppendState append_state;
    out_coll.InitializeAppend(append_state);

    DataChunk in_chunk;
    if (!in_types.empty()) {
        in_chunk.Initialize(Allocator::Get(state.exec_ctx.client), in_types);
    }
    DataChunk out_chunk;
    out_chunk.Initialize(Allocator::Get(state.exec_ctx.client), out_types);

    const uint64_t batch_cap = static_cast<uint64_t>(STANDARD_VECTOR_SIZE);
    const uint64_t slab_cap = batch_cap * 64ULL;
    std::vector<HostColumnSlab> slabs(child_cols.size());
    for (uint64_t slab_off = 0ULL; slab_off < total_rows; slab_off += slab_cap) {
        const uint64_t slab_rows = std::min<uint64_t>(slab_cap, total_rows - slab_off);
        if (!in_types.empty()) {
            for (size_t c = 0; c < child_cols.size(); ++c) {
                DownloadColumnSlabToHost(*child_cols[c], slab_off, slab_rows, state.device_id,
                                            slabs[c]);
            }
        }
        for (uint64_t local_off = 0ULL; local_off < slab_rows; local_off += batch_cap) {
            const uint64_t batch = std::min<uint64_t>(batch_cap, slab_rows - local_off);
            if (!in_types.empty()) {
                in_chunk.Reset();
                for (size_t c = 0; c < child_cols.size(); ++c) {
                    CopyHostSlabToVector(slabs[c], local_off, batch, in_chunk.data[c]);
                }
            }
            in_chunk.SetCardinality(static_cast<idx_t>(batch));
            out_chunk.Reset();
            executor.Execute(in_chunk, out_chunk);
            if (!throw_only_error_repro) {
                out_coll.Append(append_state, out_chunk);
            }
        }
    }
    if (throw_only_error_repro) {
        throw InternalException(
            "[TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR] NATIVE_GPU leaf silently succeeded on host CPU: " +
            orig_expr.ToString());
    }

    vector<ColumnBinding> single_binding;
    single_binding.push_back(ColumnBinding(0, 0));
    DeviceTable uploaded = UploadCollectionToTable(out_coll, single_binding, state.device_id);
    return std::move(uploaded.columns[0]);
}

bool ResolveFilterSurvivingRowsOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                     DeviceBuffer &owned_ids, const uint32_t *&ids_ptr,
                                     uint64_t &surviving_out) {
    ids_ptr = nullptr;
    surviving_out = input.row_count;
    if (!input.has_filter_bitmask || input.filter_bitmask.Empty() || input.row_count == 0ULL ||
        input.row_count > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        return false;
    }
    if (input.has_filter_surviving_count && input.filter_surviving_count == 0ULL) {
        surviving_out = 0ULL;
        return true;
    }
    if (input.device_id == state.device_id && input.has_filter_surviving_count &&
        !input.filter_surviving_row_ids.Empty() &&
        input.filter_surviving_count <= input.row_count &&
        input.filter_surviving_count * sizeof(uint32_t) <=
            input.filter_surviving_row_ids.SizeBytes()) {
        ids_ptr = input.filter_surviving_row_ids.As<uint32_t>();
        surviving_out = input.filter_surviving_count;
        return true;
    }
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (!papi.HasCorePrimitives() || papi.select_nonzero == nullptr) {
        return false;
    }
    owned_ids.Allocate(input.row_count * sizeof(uint32_t), state.device_id);
    uint64_t count = 0ULL;
    CheckPrimStatus(papi.select_nonzero(nullptr, input.filter_bitmask.As<uint64_t>(),
                                        input.row_count, owned_ids.As<uint32_t>(), &count,
                                        state.device_id),
                    "masked fallback row selection");
    state.RecordKernelLaunch(1ULL);
    ids_ptr = owned_ids.As<uint32_t>();
    surviving_out = count;
    return true;
}

DeviceColumn ScatterCompactedColumnToMaskOnGpu(ExecRuntimeState &state,
                                               const DeviceColumn &compacted,
                                               const DeviceBuffer &filter_bitmask,
                                               uint64_t total_rows) {
    const int32_t device = state.device_id;
    if (total_rows == 0ULL) {
        return AllocateDeviceColumn(compacted.logical_type, compacted.dtype, 0ULL, 0ULL, true,
                                    device);
    }
    if (total_rows > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        throw OutOfRangeException("Masked scatter exceeds 32-bit row index range");
    }
    DeviceColumn mask;
    {
        DeviceColumn bit_holder = AllocateDeviceColumn(LogicalType::UTINYINT, TENZZA_DTYPE_U8,
                                                       total_rows, 0ULL, false, device);
        bit_holder.data.Memset(0, total_rows);
        bit_holder.valid_bits = filter_bitmask.Share();
        bit_holder.has_nulls = true;
        mask = EvalUnaryVmOp(state, TENZZA_EOP_IS_NOT_NULL, bit_holder, LogicalType::BOOLEAN,
                             TENZZA_DTYPE_BOOL);
    }
    DeviceColumn flags = CastColumnOnGpu(state, mask, LogicalType::INTEGER);
    DeviceColumn rank = AllocateDeviceColumn(LogicalType::INTEGER, TENZZA_DTYPE_I32, total_rows,
                                             0ULL, false, device);
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    TenzzaColumnView in_v = flags.MakeView();
    TenzzaColumnView out_v = rank.MakeMutableView();
    CheckPrimStatus(papi.prefix_sum(&in_v, nullptr, 1u, &out_v, device),
                    "masked fallback scatter ranks");
    state.RecordKernelLaunch(1ULL);
    rank.has_nulls = false;
    DeviceColumn index = EvalFusedSelectedBranchIndexOnGpu(state, mask, rank);
    DeviceColumn scattered =
        GatherColumn(compacted, index.data.As<int32_t>(), total_rows, true, device);
    state.RecordKernelLaunch(1ULL);
    return scattered;
}

DeviceColumn EvaluateLeafNodeViaDuckDBMasked(ExecRuntimeState &state, const DeviceTable &input,
                                             const Expression &orig_expr,
                                             const std::vector<const DeviceColumn *> &child_cols,
                                             const std::vector<LogicalType> &child_types) {
    if (child_cols.empty()) {
        DeviceBuffer owned_ids;
        const uint32_t *ids_ptr = nullptr;
        uint64_t surviving = input.row_count;
        if (ResolveFilterSurvivingRowsOnGpu(state, input, owned_ids, ids_ptr, surviving) &&
            surviving < input.row_count) {
            if (surviving == 0ULL) {
                return MakeAllNullColumnOnGpu(orig_expr.return_type, input.row_count,
                                              state.device_id);
            }
            owned_ids.Reset();
            DeviceColumn compact_res = EvaluateLeafNodeViaDuckDB(
                state, orig_expr, child_cols, child_types, surviving);
            return ScatterCompactedColumnToMaskOnGpu(state, compact_res, input.filter_bitmask,
                                                     input.row_count);
        }
        return EvaluateLeafNodeViaDuckDB(state, orig_expr, child_cols, child_types,
                                         input.row_count);
    }
    if (child_cols[0]->row_count != input.row_count) {
        return EvaluateLeafNodeViaDuckDB(state, orig_expr, child_cols, child_types);
    }
    DeviceBuffer owned_ids;
    const uint32_t *ids_ptr = nullptr;
    uint64_t surviving = input.row_count;
    if (!ResolveFilterSurvivingRowsOnGpu(state, input, owned_ids, ids_ptr, surviving) ||
        surviving >= input.row_count) {
        return EvaluateLeafNodeViaDuckDB(state, orig_expr, child_cols, child_types);
    }
    if (surviving == 0ULL) {
        return MakeAllNullColumnOnGpu(orig_expr.return_type, input.row_count, state.device_id);
    }
    std::vector<DeviceColumn> compact_cols;
    std::vector<const DeviceColumn *> compact_ptrs;
    compact_cols.reserve(child_cols.size());
    compact_ptrs.reserve(child_cols.size());
    const int32_t *gather_ids = reinterpret_cast<const int32_t *>(ids_ptr);
    for (size_t c = 0; c < child_cols.size(); ++c) {
        compact_cols.push_back(
            GatherColumn(*child_cols[c], gather_ids, surviving, false, state.device_id));
        state.RecordKernelLaunch(1ULL);
        compact_ptrs.push_back(&compact_cols.back());
    }
    owned_ids.Reset();
    DeviceColumn compact_res =
        EvaluateLeafNodeViaDuckDB(state, orig_expr, compact_ptrs, child_types);
    return ScatterCompactedColumnToMaskOnGpu(state, compact_res, input.filter_bitmask,
                                             input.row_count);
}

// Evaluates a binary GPU VM op (e.g., AND, OR, EQUAL, ADD, etc.) over two GPU columns.
DeviceColumn EvalBinaryVmOp(ExecRuntimeState &state, TenzzaExprOp op,
                               const DeviceColumn &lhs, const DeviceColumn &rhs,
                               const LogicalType &out_ltype, TenzzaDType out_dtype,
                               uint8_t flags, uint8_t aux_u8, uint64_t imm_u64,
                               int64_t imm_i64) {
    if (lhs.IsNativeNested() || rhs.IsNativeNested()) {
        if (op == TENZZA_EOP_COALESCE) {
            DeviceColumn l_valid = EvalUnaryVmOp(state, TENZZA_EOP_IS_NOT_NULL, lhs,
                                                 LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
            return MuxNativeNestedColumnsOnGpu(l_valid, lhs, rhs, state.device_id);
        }
        DeviceColumn l_key =
            lhs.IsNativeNested() ? EncodeNativeNestedSortKeyOnGpu(lhs, state.device_id)
                                 : ShareColumn(lhs);
        DeviceColumn r_key =
            rhs.IsNativeNested() ? EncodeNativeNestedSortKeyOnGpu(rhs, state.device_id)
                                 : ShareColumn(rhs);
        return EvalBinaryVmOp(state, op, l_key, r_key, out_ltype, out_dtype, flags, aux_u8,
                              imm_u64, imm_i64);
    }
    TenzzaExprProgramDesc prog;
    std::memset(&prog, 0, sizeof(prog));
    prog.num_instructions = 3;
    prog.output_reg = 2;
    prog.output_dtype = static_cast<uint8_t>(out_dtype);
    prog.num_inputs = 2;
    prog.max_live_regs = 3;
    if (lhs.dtype == TENZZA_DTYPE_I128 || rhs.dtype == TENZZA_DTYPE_I128 || out_dtype == TENZZA_DTYPE_I128) {
        prog.flags |= TENZZA_EXPR_PROG_FLAG_USES_INT128;
    }
    if (out_dtype == TENZZA_DTYPE_VARCHAR) {
        prog.flags |= TENZZA_EXPR_PROG_FLAG_PRODUCES_VARCHAR;
    }
    SetInstr(prog.instructions[0], TENZZA_EOP_COLUMN, 0, 0, 0, 0, static_cast<uint8_t>(lhs.dtype));
    SetInstr(prog.instructions[1], TENZZA_EOP_COLUMN, 1, 1, 0, 0, static_cast<uint8_t>(rhs.dtype));
    SetInstr(prog.instructions[2], static_cast<uint8_t>(op), 2, 0, 1, 0,
             static_cast<uint8_t>(out_dtype), flags, aux_u8, imm_i64, imm_u64);

    std::vector<const DeviceColumn *> ins;
    ins.push_back(&lhs);
    ins.push_back(&rhs);
    return RunCompiledProgramOnGpu(state, prog, ins, out_ltype);
}

DeviceColumn EvalUnaryVmOp(ExecRuntimeState &state, TenzzaExprOp op,
                              const DeviceColumn &src, const LogicalType &out_ltype,
                              TenzzaDType out_dtype, uint8_t flags, uint8_t aux_u8,
                              uint64_t imm_u64) {
    if (src.IsNativeNested() && (op == TENZZA_EOP_IS_NULL || op == TENZZA_EOP_IS_NOT_NULL)) {
        if (!src.has_nulls || src.ValidBitsPtr() == nullptr) {
            return MakeConstantColumnOnGpu(Value::BOOLEAN(op == TENZZA_EOP_IS_NOT_NULL), out_ltype,
                                           src.row_count, state.device_id);
        }
        DeviceColumn proxy = AllocateDeviceColumn(LogicalType::UTINYINT, TENZZA_DTYPE_U8,
                                                  src.row_count, 0ULL, false, state.device_id);
        proxy.valid_bits = src.valid_bits.Share();
        proxy.borrowed_valid_bits = src.borrowed_valid_bits;
        proxy.has_nulls = true;
        return EvalUnaryVmOp(state, op, proxy, out_ltype, out_dtype, flags, aux_u8, imm_u64);
    }
    TenzzaExprProgramDesc prog;
    std::memset(&prog, 0, sizeof(prog));
    prog.num_instructions = 2;
    prog.output_reg = 1;
    prog.output_dtype = static_cast<uint8_t>(out_dtype);
    prog.num_inputs = 1;
    prog.max_live_regs = 2;
    if (src.dtype == TENZZA_DTYPE_I128 || out_dtype == TENZZA_DTYPE_I128) {
        prog.flags |= TENZZA_EXPR_PROG_FLAG_USES_INT128;
    }
    if (out_dtype == TENZZA_DTYPE_VARCHAR) {
        prog.flags |= TENZZA_EXPR_PROG_FLAG_PRODUCES_VARCHAR;
    }
    SetInstr(prog.instructions[0], TENZZA_EOP_COLUMN, 0, 0, 0, 0, static_cast<uint8_t>(src.dtype));
    SetInstr(prog.instructions[1], static_cast<uint8_t>(op), 1, 0, 0, 0,
             static_cast<uint8_t>(out_dtype), flags, aux_u8, 0LL, imm_u64);

    std::vector<const DeviceColumn *> ins;
    ins.push_back(&src);
    return RunCompiledProgramOnGpu(state, prog, ins, out_ltype);
}

DeviceColumn EvalCaseWhenVmOp(ExecRuntimeState &state, const DeviceColumn &cond_col,
                                 const DeviceColumn &then_col, const DeviceColumn &else_col,
                                 const LogicalType &out_ltype) {
    if (then_col.IsNativeNested() || else_col.IsNativeNested()) {
        return MuxNativeNestedColumnsOnGpu(cond_col, then_col, else_col, state.device_id);
    }
    TenzzaExprProgramDesc prog;
    std::memset(&prog, 0, sizeof(prog));
    prog.num_instructions = 4;
    prog.output_reg = 3;
    prog.output_dtype = static_cast<uint8_t>(then_col.dtype);
    prog.num_inputs = 3;
    prog.max_live_regs = 4;
    if (then_col.dtype == TENZZA_DTYPE_I128 || else_col.dtype == TENZZA_DTYPE_I128) {
        prog.flags |= TENZZA_EXPR_PROG_FLAG_USES_INT128;
    }
    if (then_col.dtype == TENZZA_DTYPE_VARCHAR) {
        prog.flags |= TENZZA_EXPR_PROG_FLAG_PRODUCES_VARCHAR;
    }
    SetInstr(prog.instructions[0], TENZZA_EOP_COLUMN, 0, 0, 0, 0, TENZZA_DTYPE_BOOL);
    SetInstr(prog.instructions[1], TENZZA_EOP_COLUMN, 1, 1, 0, 0,
             static_cast<uint8_t>(then_col.dtype));
    SetInstr(prog.instructions[2], TENZZA_EOP_COLUMN, 2, 2, 0, 0,
             static_cast<uint8_t>(else_col.dtype));
    SetInstr(prog.instructions[3], TENZZA_EOP_CASE_WHEN, 3, 0, 1, 2,
             static_cast<uint8_t>(then_col.dtype));

    std::vector<const DeviceColumn *> ins;
    ins.push_back(&cond_col);
    ins.push_back(&then_col);
    ins.push_back(&else_col);
    return RunCompiledProgramOnGpu(state, prog, ins, out_ltype);
}

DeviceColumn EvalCaseWhenVarcharLitVmOp(ExecRuntimeState &state,
                                           const DeviceColumn &cond_col,
                                           const DeviceColumn *col_branch_or_null,
                                           bool lit_on_then, bool lit_is_null,
                                           const std::string &lit_str, bool other_is_lit,
                                           bool other_lit_is_null,
                                           const std::string &other_lit_str,
                                           const LogicalType &out_ltype) {
    TenzzaExprProgramDesc prog;
    std::memset(&prog, 0, sizeof(prog));
    prog.num_instructions = 4u;
    prog.output_reg = 3u;
    prog.output_dtype = TENZZA_DTYPE_VARCHAR;
    prog.max_live_regs = 4u;
    prog.flags = TENZZA_EXPR_PROG_FLAG_PRODUCES_VARCHAR;

    auto intern_lit = [&](const std::string &s, uint8_t &idx_out, uint16_t &off_out,
                          uint16_t &len_out) {
        idx_out = prog.num_string_lits;
        off_out = static_cast<uint16_t>(prog.string_pool_bytes);
        len_out = static_cast<uint16_t>(s.size());
        if (len_out > 0u) {
            std::memcpy(&prog.string_pool[off_out], s.data(), len_out);
        }
        prog.string_lits[idx_out].offset = off_out;
        prog.string_lits[idx_out].length = len_out;
        prog.num_string_lits = static_cast<uint8_t>(idx_out + 1u);
        prog.string_pool_bytes += static_cast<uint32_t>(len_out);
    };

    SetInstr(prog.instructions[0], TENZZA_EOP_COLUMN, 0, 0, 0, 0, TENZZA_DTYPE_BOOL);
    std::vector<const DeviceColumn *> ins;
    ins.push_back(&cond_col);

    auto emit_lit_reg = [&](uint8_t reg, bool is_null, const std::string &s) {
        if (is_null) {
            SetInstr(prog.instructions[reg], TENZZA_EOP_STRING_SLICE_LIT, reg, 0, 0, 0,
                     TENZZA_DTYPE_VARCHAR, static_cast<uint8_t>(TENZZA_EXPR_INSTR_FLAG_CONST_NULL));
        } else {
            uint8_t lidx = 0u;
            uint16_t loff = 0u;
            uint16_t llen = 0u;
            intern_lit(s, lidx, loff, llen);
            SetInstr(prog.instructions[reg], TENZZA_EOP_STRING_SLICE_LIT, reg, lidx, 0, 0,
                     TENZZA_DTYPE_VARCHAR, 0u, 0u, static_cast<int64_t>(loff),
                     static_cast<uint64_t>(llen));
        }
    };

    if (other_is_lit) {
        emit_lit_reg(1u, lit_on_then ? lit_is_null : other_lit_is_null,
                     lit_on_then ? lit_str : other_lit_str);
        emit_lit_reg(2u, lit_on_then ? other_lit_is_null : lit_is_null,
                     lit_on_then ? other_lit_str : lit_str);
    } else if (lit_on_then) {
        emit_lit_reg(1u, lit_is_null, lit_str);
        SetInstr(prog.instructions[2], TENZZA_EOP_COLUMN, 2, 1, 0, 0, TENZZA_DTYPE_VARCHAR);
        ins.push_back(col_branch_or_null);
    } else {
        SetInstr(prog.instructions[1], TENZZA_EOP_COLUMN, 1, 1, 0, 0, TENZZA_DTYPE_VARCHAR);
        ins.push_back(col_branch_or_null);
        emit_lit_reg(2u, lit_is_null, lit_str);
    }
    SetInstr(prog.instructions[3], TENZZA_EOP_CASE_WHEN, 3, 0, 1, 2, TENZZA_DTYPE_VARCHAR);
    prog.num_inputs = static_cast<uint8_t>(ins.size());
    return RunCompiledProgramOnGpu(state, prog, ins, out_ltype);
}

// Selectively gathers a store-ref VARCHAR column ONLY on rows where `cond_col` is valid & true
// (or valid & false/NULL when `invert_cond` is true) and, if `table` has a lazy filter bitmask,
// where `table.filter_bitmask` is set. Inactive rows get sentinel -1 (0 decoded bytes).
DeviceColumn SelectiveGatherStoreRefVarcharForCase(ExecRuntimeState &state,
                                                      const DeviceColumn &src_col,
                                                      const DeviceColumn &cond_col,
                                                      bool invert_cond,
                                                      const DeviceTable &table) {
    const uint64_t n = src_col.row_count;
    if (n == 0ULL || !src_col.IsStoreRef() || src_col.dtype != TENZZA_DTYPE_VARCHAR) {
        return ShareColumn(src_col);
    }
    DeviceColumn arange_col;
    arange_col.logical_type = LogicalType::INTEGER;
    arange_col.dtype = TENZZA_DTYPE_I32;
    arange_col.row_count = n;
    arange_col.device_id = state.device_id;
    arange_col.data = MakeArangeI32OnGpu(0LL, n, state.device_id);

    DeviceColumn flat_cond =
        cond_col.IsStoreRef() ? MaterializeStoreRefToFlatOnGpu(cond_col, state.device_id)
                              : ShareColumn(cond_col);

    // Build gather index array: row_id if active, else -1 sentinel.
    TenzzaExprProgramDesc idx_prog;
    std::memset(&idx_prog, 0, sizeof(idx_prog));
    idx_prog.output_dtype = TENZZA_DTYPE_I32;
    SetInstr(idx_prog.instructions[0], TENZZA_EOP_COLUMN, 0, 0, 0, 0, TENZZA_DTYPE_I32);
    SetInstr(idx_prog.instructions[1], TENZZA_EOP_COLUMN, 1, 1, 0, 0, TENZZA_DTYPE_BOOL);
    SetInstr(idx_prog.instructions[2], TENZZA_EOP_CONSTANT, 2, 0, 0, 0, TENZZA_DTYPE_I32, 0u, 0u, -1LL);
    if (!invert_cond) {
        SetInstr(idx_prog.instructions[3], TENZZA_EOP_CASE_WHEN, 3, 1, 0, 2, TENZZA_DTYPE_I32);
    } else {
        // ELSE branch is taken when cond is FALSE or NULL -> CASE WHEN cond THEN -1 ELSE arange END.
        SetInstr(idx_prog.instructions[3], TENZZA_EOP_CASE_WHEN, 3, 1, 2, 0, TENZZA_DTYPE_I32);
    }

    std::vector<const DeviceColumn *> idx_ins;
    idx_ins.push_back(&arange_col);
    idx_ins.push_back(&flat_cond);

    DeviceColumn mask_holder;
    if (table.has_filter_bitmask && !table.filter_bitmask.Empty()) {
        // Expose filter_bitmask via valid_bits on a flat U8 view (borrowing flat_cond.data for
        // non-null data pointer; IS_NOT_NULL reads only valid_bits).
        mask_holder.logical_type = LogicalType::UTINYINT;
        mask_holder.dtype = TENZZA_DTYPE_U8;
        mask_holder.row_count = n;
        mask_holder.has_nulls = true;
        mask_holder.device_id = state.device_id;
        mask_holder.data = flat_cond.data.Share();
        mask_holder.valid_bits = table.filter_bitmask.Share();
        idx_ins.push_back(&mask_holder);
        SetInstr(idx_prog.instructions[4], TENZZA_EOP_COLUMN, 4, 2, 0, 0, TENZZA_DTYPE_U8);
        SetInstr(idx_prog.instructions[5], TENZZA_EOP_IS_NOT_NULL, 5, 4, 0, 0, TENZZA_DTYPE_BOOL);
        SetInstr(idx_prog.instructions[6], TENZZA_EOP_CASE_WHEN, 6, 5, 3, 2, TENZZA_DTYPE_I32);
        idx_prog.num_instructions = 7u;
        idx_prog.output_reg = 6u;
        idx_prog.num_inputs = 3u;
        idx_prog.max_live_regs = 7u;
    } else {
        idx_prog.num_instructions = 4u;
        idx_prog.output_reg = 3u;
        idx_prog.num_inputs = 2u;
        idx_prog.max_live_regs = 4u;
    }

    DeviceColumn gather_idx =
        RunCompiledProgramOnGpu(state, idx_prog, idx_ins, LogicalType::INTEGER);
    return GatherColumn(src_col, gather_idx.data.As<int32_t>(), n, true, state.device_id);
}

bool ExecuteLoweredProgramOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                const LoweredExprProgram &lowered,
                                const LogicalType &out_logical_type, DeviceColumn &out_col) {
    // Resolve all lowered input columns to GPU DeviceColumn pointers.
    std::vector<const DeviceColumn *> input_ptrs;
    input_ptrs.reserve(lowered.inputs.size() + lowered.string_ops.size());
    for (size_t i = 0; i < lowered.inputs.size(); ++i) {
        const ExprInputColumn &ic = lowered.inputs[i];
        idx_t col_idx = 0;
        if (ic.is_bound_ref) {
            col_idx = ic.ref_index;
            if (col_idx >= input.columns.size()) {
                throw InternalException("BoundReferenceExpression index out of range");
            }
        } else {
            if (!input.FindColumnByBinding(ic.binding, col_idx)) {
                throw InternalException("ColumnBinding not found in GPU input table");
            }
        }
        input_ptrs.push_back(&input.columns[col_idx]);
    }

    // Pre-evaluate every TENZZA_EOP_STRING_PRED_REF via GPU S1/S2 and rewrite it to TENZZA_EOP_COLUMN.
    TenzzaExprProgramDesc prog = lowered.program;
    std::vector<DeviceColumn> str_results;
    std::unordered_map<uint8_t, uint8_t> str_pred_to_input_idx;
    str_results.reserve(lowered.string_ops.size());

    for (uint16_t pc = 0; pc < prog.num_instructions; ++pc) {
        TenzzaExprInstr &ins = prog.instructions[pc];
        if (ins.opcode != TENZZA_EOP_STRING_PRED_REF) {
            continue;
        }
        const uint8_t pred_idx = ins.src0_reg;
        if (pred_idx >= lowered.string_ops.size()) {
            return false;
        }
        uint8_t mapped_input = 0u;
        std::unordered_map<uint8_t, uint8_t>::const_iterator it =
            str_pred_to_input_idx.find(pred_idx);
        if (it != str_pred_to_input_idx.end()) {
            mapped_input = it->second;
        } else {
            const LoweredStringOp &sop = lowered.string_ops[pred_idx];
            if (sop.input_col_index >= input_ptrs.size()) {
                return false;
            }
            if (input_ptrs.size() >= 64u) {
                return false;
            }
            DeviceColumn sres =
                EvaluateStringOpOnGpu(state, sop, *input_ptrs[sop.input_col_index]);
            mapped_input = static_cast<uint8_t>(input_ptrs.size());
            str_results.push_back(std::move(sres));
            // Pointer stability: str_results was reserved to lowered.string_ops.size() above.
            input_ptrs.push_back(&str_results.back());
            str_pred_to_input_idx[pred_idx] = mapped_input;
        }
        ins.opcode = TENZZA_EOP_COLUMN;
        ins.src0_reg = mapped_input;
        ins.src1_reg = 0u;
        ins.src2_reg = 0u;
        ins.flags = 0u;
        ins.aux_u8 = 0u;
        ins.imm_i64 = 0LL;
        ins.imm_u64 = 0ULL;
    }
    prog.num_inputs = static_cast<uint8_t>(input_ptrs.size());

    // Fast path: if the entire expression was a single string op, return its GPU column directly.
    if (prog.num_instructions == 1u && prog.instructions[0].opcode == TENZZA_EOP_COLUMN &&
        prog.instructions[0].src0_reg >= lowered.inputs.size()) {
        const size_t str_slot =
            static_cast<size_t>(prog.instructions[0].src0_reg) - lowered.inputs.size();
        if (str_slot < str_results.size()) {
            out_col = std::move(str_results[str_slot]);
            out_col.logical_type = out_logical_type;
            return true;
        }
    }

    if (input_ptrs.empty()) {
        return false;
    }

    out_col = RunCompiledProgramOnGpu(state, prog, input_ptrs, out_logical_type,
                                      lowered.recommended_expr_variant);
    return true;
}

// Attempts single-program GPU evaluation via ExprProgramLowerer + S1/S2 string rewrite.
bool TryEvalViaExprProgramLowerer(ExecRuntimeState &state, const DeviceTable &input,
                                  const Expression &expr, ExprLoweringSite site,
                                  DeviceColumn &out_col) {
    if (RequiresRecursiveGpuEval(expr)) {
        return false;
    }
    ExprLoweringOptions opts;
    opts.site = site;
    for (size_t c = 0; c < input.columns.size(); ++c) {
        opts.external_input_types.push_back(input.columns[c].logical_type);
    }

    LoweredExprProgram lowered = ExprProgramLowerer::LowerExpression(expr, opts);
    if (!lowered.ok) {
        if (lowered.fail_code == TENZZA_EXPR_ERR_NON_BINARY_COLLATION) {
            throw NotImplementedException("NON_BINARY_COLLATION: " + lowered.error);
        }
        return false;
    }
    return ExecuteLoweredProgramOnGpu(state, input, lowered, expr.return_type, out_col);
}

bool ExprContainsColumnOrBoundRef(const Expression &expr) {
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF || cls == ExpressionClass::BOUND_REF ||
        cls == ExpressionClass::BOUND_PARAMETER || cls == ExpressionClass::BOUND_SUBQUERY ||
        cls == ExpressionClass::BOUND_AGGREGATE || cls == ExpressionClass::BOUND_WINDOW ||
        cls == ExpressionClass::BOUND_UNNEST) {
        return true;
    }
    bool found = false;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (!found && ExprContainsColumnOrBoundRef(child)) {
            found = true;
        }
    });
    return found;
}

bool ContainsErrorFunction(const Expression &expr) {
    switch (expr.GetExpressionClass()) {
    case ExpressionClass::BOUND_FUNCTION: {
        const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
        if (StringUtil::Lower(fn.function.name) == "error") {
            return true;
        }
        for (size_t i = 0; i < fn.children.size(); ++i) {
            if (fn.children[i] && ContainsErrorFunction(*fn.children[i])) {
                return true;
            }
        }
        return false;
    }
    case ExpressionClass::BOUND_CAST: {
        const BoundCastExpression &ce = expr.Cast<BoundCastExpression>();
        return ce.child && ContainsErrorFunction(*ce.child);
    }
    case ExpressionClass::BOUND_CASE: {
        const BoundCaseExpression &ce = expr.Cast<BoundCaseExpression>();
        for (size_t i = 0; i < ce.case_checks.size(); ++i) {
            if ((ce.case_checks[i].when_expr &&
                 ContainsErrorFunction(*ce.case_checks[i].when_expr)) ||
                (ce.case_checks[i].then_expr &&
                 ContainsErrorFunction(*ce.case_checks[i].then_expr))) {
                return true;
            }
        }
        return ce.else_expr && ContainsErrorFunction(*ce.else_expr);
    }
    case ExpressionClass::BOUND_OPERATOR: {
        const BoundOperatorExpression &op = expr.Cast<BoundOperatorExpression>();
        for (size_t i = 0; i < op.children.size(); ++i) {
            if (op.children[i] && ContainsErrorFunction(*op.children[i])) {
                return true;
            }
        }
        return false;
    }
    case ExpressionClass::BOUND_COMPARISON: {
        const BoundComparisonExpression &cmp = expr.Cast<BoundComparisonExpression>();
        return (cmp.left && ContainsErrorFunction(*cmp.left)) ||
               (cmp.right && ContainsErrorFunction(*cmp.right));
    }
    case ExpressionClass::BOUND_CONJUNCTION: {
        const BoundConjunctionExpression &conj = expr.Cast<BoundConjunctionExpression>();
        for (size_t i = 0; i < conj.children.size(); ++i) {
            if (conj.children[i] && ContainsErrorFunction(*conj.children[i])) {
                return true;
            }
        }
        return false;
    }
    default:
        return false;
    }
}

bool TryFormatTextOnGpu(ExecRuntimeState &state, const DeviceColumn &src,
                        const LogicalType &target, DeviceColumn &out) {
    TenzzaTextFormat format = {};
    if (target.id() != LogicalTypeId::VARCHAR ||
        src.dtype != ResolveColumnType(src.logical_type).dtype) {
        return false;
    }
    if (!ResolveTextFormat(src.logical_type, format)) {
        if (src.logical_type.id() == LogicalTypeId::TIMESTAMP_TZ) {
            int32_t off_min = 0;
            uint8_t tz_id = 0u;
            std::string tz_name;
            if (!r7_ops::TryQueryFixedSessionTz(state.exec_ctx.client, off_min, tz_id, tz_name) ||
                !ResolveTextFormatWithTz(src.logical_type, off_min, format)) {
                return false;
            }
        } else {
            return false;
        }
    }
    const auto &api = GetStringExprEngineApi();
    const bool typed = api.string_cast_typed_to_varchar != nullptr;
    if (!typed && (format.domain != TENZZA_TEXT_INT_OR_BOOL ||
                   !api.string_cast_int_to_varchar)) return false;
    const int32_t device = state.device_id;
    DeviceColumn flat = src.IsStoreRef() ? MaterializeStoreRefToFlatOnGpu(src, device)
                                           : ShareColumn(src);
    const uint64_t rows = flat.row_count;
    const auto source = flat.MakeView();
    // Older native libraries accept caller-owned character storage only.
    uint64_t cap = !typed && rows <= (256ULL << 20) / 20u ? rows * 20u : 0ULL;
    for (int pass = 0; pass < 2; ++pass) {
        DeviceColumn result = AllocateDeviceColumn(target, TENZZA_DTYPE_VARCHAR, rows, cap,
                                                      !typed && flat.has_nulls, device);
        auto dst = result.MakeMutableView();
        if (!cap) dst.d_data = nullptr;
        const int32_t rc = typed ? api.string_cast_typed_to_varchar(&source, &format, &dst, device)
                                 : api.string_cast_int_to_varchar(&source, &dst, device);
        if (rc == TENZZA_STRING_ERR_BUFFER_TOO_SMALL) {
            if (typed || pass || dst.byte_count <= cap || dst.byte_count > 0xF0000000ULL) return false;
            cap = dst.byte_count;
            continue;
        }
        if (rc == TENZZA_STRING_ERR_UNSUPPORTED_OP) return false;
        if (rc != TENZZA_STRING_OK) MapStringEngineStatusToDuckDBException(rc, "typed text conversion");
        if (typed && dst.d_data) {
            try {
                result.data = DeviceBuffer::Adopt(dst.d_data, dst.byte_count, device);
            } catch (...) {
                GetPrimitivesApi().device_free(dst.d_data, device);
                throw;
            }
        }
        result.byte_count = dst.byte_count;
        result.has_nulls = dst.has_nulls != 0u;
        if (typed && result.has_nulls) result.valid_bits = flat.valid_bits.Share();
        state.RecordVariant("str.s2_flat", "string_flat");
        state.RecordKernelLaunch(2ULL);
        out = std::move(result);
        return true;
    }
    return false;
}

void CollectReferencedInputCols(const Expression &expr, const DeviceTable &input,
                                std::vector<uint8_t> &col_needed, bool &all_resolved) {
    if (!all_resolved) {
        return;
    }
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr.Cast<BoundColumnRefExpression>();
        idx_t col_idx = 0;
        if (!input.FindColumnByBinding(cr.binding, col_idx) || col_idx >= col_needed.size()) {
            all_resolved = false;
            return;
        }
        col_needed[col_idx] = 1u;
        return;
    }
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_REF) {
        const BoundReferenceExpression &br = expr.Cast<BoundReferenceExpression>();
        if (br.index >= col_needed.size()) {
            all_resolved = false;
            return;
        }
        col_needed[br.index] = 1u;
        return;
    }
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        CollectReferencedInputCols(child, input, col_needed, all_resolved);
    });
}

} // namespace expr_eval_detail

using namespace expr_eval_detail;

// ============================================================================
// Public GPU Expression Evaluation API
// ============================================================================

bool ExprContainsErrorFunction(const Expression &expr) {
    return ContainsErrorFunction(expr);
}

DeviceColumn RunCompiledProgramOnGpu(ExecRuntimeState &state,
                                        const TenzzaExprProgramDesc &prog,
                                        const std::vector<const DeviceColumn *> &inputs,
                                        const LogicalType &out_logical_type,
                                        TenzzaExprVariantHint hint) {
    if (prog.collation_is_non_binary != 0u) {
        throw NotImplementedException("NON_BINARY_COLLATION in compiled GPU expr program");
    }
    const StringExprEngineApiTable &api = RequireStringExprApi();

    const uint64_t n = inputs.empty() ? 0ULL : inputs[0]->row_count;
    const TenzzaDType out_dtype = static_cast<TenzzaDType>(prog.output_dtype);
    if (n == 0ULL) {
        return AllocateDeviceColumn(out_logical_type, out_dtype, 0ULL, 0ULL, true, state.device_id);
    }

    // Compact inputs to ONLY slots actually read by TENZZA_EOP_COLUMN instructions so compressed
    // store-ref columns already consumed by S1 string ops are NEVER needlessly decompressed.
    std::vector<uint8_t> col_used(inputs.size(), 0u);
    for (uint16_t pc = 0u; pc < prog.num_instructions; ++pc) {
        const TenzzaExprInstr &ins = prog.instructions[pc];
        if (ins.opcode == TENZZA_EOP_COLUMN && ins.src0_reg < inputs.size()) {
            col_used[ins.src0_reg] = 1u;
        }
    }

    TenzzaExprProgramDesc eff_prog = prog;
    std::vector<uint8_t> remap(inputs.size(), 0u);
    std::vector<DeviceColumn> materialized_holders;
    std::vector<const DeviceColumn *> compact_inputs;
    compact_inputs.reserve(inputs.size());
    materialized_holders.reserve(inputs.size());
    bool any_fixed_store_ref = false;
    for (size_t i = 0; i < inputs.size(); ++i) {
        if (col_used[i] == 0u) {
            continue;
        }
        remap[i] = static_cast<uint8_t>(compact_inputs.size());
        const bool direct_fixed_ref =
            (inputs[i]->IsDirectStoreRef() &&
             inputs[i]->storage_kind == TENZZA_STORAGE_FIXED_COMP_REF &&
             inputs[i]->dtype != TENZZA_DTYPE_VARCHAR && inputs[i]->dtype != TENZZA_DTYPE_I128);
        if (direct_fixed_ref) {
            any_fixed_store_ref = true;
            compact_inputs.push_back(inputs[i]);
        } else if (inputs[i]->IsStoreRef()) {
            materialized_holders.push_back(
                MaterializeStoreRefToFlatOnGpu(*inputs[i], state.device_id));
            compact_inputs.push_back(&materialized_holders.back());
        } else {
            compact_inputs.push_back(inputs[i]);
        }
    }
    for (uint16_t pc = 0u; pc < eff_prog.num_instructions; ++pc) {
        TenzzaExprInstr &ins = eff_prog.instructions[pc];
        if (ins.opcode == TENZZA_EOP_COLUMN && ins.src0_reg < remap.size()) {
            ins.src0_reg = remap[ins.src0_reg];
        }
    }
    eff_prog.num_inputs = static_cast<uint8_t>(compact_inputs.size());

    std::vector<TenzzaColumnView> in_views;
    in_views.reserve(compact_inputs.size());
    bool any_i128_input = false;
    uint64_t max_varchar_bytes = 0ULL;
    for (size_t i = 0; i < compact_inputs.size(); ++i) {
        in_views.push_back(compact_inputs[i]->MakeView());
        if (compact_inputs[i]->dtype == TENZZA_DTYPE_I128) {
            any_i128_input = true;
        }
        if (compact_inputs[i]->dtype == TENZZA_DTYPE_VARCHAR) {
            max_varchar_bytes += compact_inputs[i]->byte_count;
        }
    }

    if (out_dtype == TENZZA_DTYPE_VARCHAR) {
        uint64_t max_lit_len = 0ULL;
        for (uint8_t k = 0; k < eff_prog.num_string_lits; ++k) {
            if (eff_prog.string_lits[k].length > max_lit_len) {
                max_lit_len = eff_prog.string_lits[k].length;
            }
        }
        max_varchar_bytes += n * max_lit_len;
        if (max_varchar_bytes < 16ULL) {
            max_varchar_bytes = 16ULL;
        }
    }

    const bool must_use_e4 =
        ((eff_prog.flags & TENZZA_EXPR_PROG_FLAG_USES_INT128) != 0u) ||
        ((eff_prog.flags & TENZZA_EXPR_PROG_FLAG_PRODUCES_VARCHAR) != 0u) ||
        (eff_prog.max_live_regs > TENZZA_EXPR_MAX_REGISTERS) ||
        (out_dtype == TENZZA_DTYPE_I128) || (out_dtype == TENZZA_DTYPE_VARCHAR) || any_i128_input;

    const bool use_e4 = must_use_e4 || (hint == TENZZA_EXPR_VARIANT_E4_MICROTILE) ||
                        (state.forced_variant == "expr.e4_microtile");

    DeviceColumn dst = AllocateDeviceColumn(out_logical_type, out_dtype, n, max_varchar_bytes,
                                               true, state.device_id);
    TenzzaColumnView dst_view = dst.MakeMutableView();

    // M5 Routing Hook A: try standalone zero-CALL TinyAlu FIRST (reads FLAT and FIXED_COMP_REF
    // directly without unpack materialization) whenever specializations are enabled and the
    // program fits TinyAlu bounds; seamlessly fall back to E3 VM on TENZZA_ERR_UNSUPPORTED.
    if (state.disable_specializations &&
        (state.forced_variant == "expr.tiny_alu" || state.forced_variant == "expr.e5_jit")) {
        throw NotImplementedException(
            "INELIGIBLE_FORCED_VARIANT: " + state.forced_variant +
            " (disabled by TENZZA_DISABLE_SPECIALIZATIONS=1)");
    }
    const TenzzaExprEvalTinyAluAccessorFn tiny_fn = GetExprEvalTinyAluFn();
    const bool forced_tiny_alu =
        !state.disable_specializations && (state.forced_variant == "expr.tiny_alu");
    bool inputs_tiny_ok = (in_views.size() <= 8u);
    for (size_t i = 0u; inputs_tiny_ok && i < in_views.size(); ++i) {
        if (in_views[i].dtype > TENZZA_DTYPE_BOOL) {
            inputs_tiny_ok = false;
        }
    }
    // TinyAlu casts scaled DECIMAL -> F64 via multiplication by (1.0 / 10^scale), which can
    // differ by 1 ULP from DuckDB 1.3.0's exact IEEE-754 division `double(v) / double(10^scale)`
    // (breaking FORMAT('{}', DECIMAL) and CAST(DECIMAL AS DOUBLE)). Route through E3/E4/E5.
    for (uint16_t pc = 0u; inputs_tiny_ok && pc < eff_prog.num_instructions; ++pc) {
        const TenzzaExprInstr &ins = eff_prog.instructions[pc];
        if ((ins.opcode == TENZZA_EOP_CAST || ins.opcode == TENZZA_EOP_TRY_CAST) &&
            (ins.flags & expr_cast::kLogicalCast) != 0u && ins.result_type == TENZZA_DTYPE_F64) {
            const expr_cast::Spec sp = expr_cast::Decode(ins.imm_u64);
            if (sp.src == expr_cast::DECIMAL && sp.src_scale > 0u) {
                inputs_tiny_ok = false;
            }
        }
    }
    const bool try_tiny_alu =
        !state.disable_specializations && (tiny_fn != nullptr) &&
        (forced_tiny_alu || (!use_e4 && state.forced_variant.empty())) &&
        eff_prog.num_instructions > 0u && eff_prog.num_instructions <= 48u &&
        eff_prog.max_live_regs <= 8u && eff_prog.output_reg < 8u &&
        eff_prog.output_dtype <= TENZZA_DTYPE_BOOL && inputs_tiny_ok &&
        ((eff_prog.flags & 3u) == 0u);

    if (state.disable_specializations) {
        eff_prog.flags |= TENZZA_EXPR_FLAG_DISABLE_SPECIALIZATIONS;
    }

    auto invoke_vm = [&]() -> int32_t {
        if (use_e4) {
            return api.expr_eval_microtile(
                &eff_prog, in_views.empty() ? nullptr : &in_views[0],
                static_cast<uint32_t>(in_views.size()), nullptr, 0u, &dst_view, state.device_id);
        }
        return api.expr_eval_vm(&eff_prog, in_views.empty() ? nullptr : &in_views[0],
                                static_cast<uint32_t>(in_views.size()), nullptr, 0u, &dst_view,
                                state.device_id);
    };

    // M7.2 Non-Blocking Async Whole-Stage Expression JIT (E5):
    // - Explicit forced_variant == "expr.e5_jit" runs with block_for_compile=1 for parity testing
    //   when specializations are enabled (and fails closed under TENZZA_DISABLE_SPECIALIZATIONS=1).
    // - Normal mode (!disable_specializations) runs with block_for_compile=0 on FLAT non-VARCHAR
    //   scalar DAGs (including wide DAGs & INT128/DECIMAL(38,s), or >= 6 instrs & >= 4096 rows),
    //   returning TENZZA_EXPR_JIT_MISS_ENQUEUED in <20us on cold misses and executing compiled
    //   kernels on warm / literal-perturbed hits.
    const TenzzaExprJitEvalAccessorFn jit_fn = GetExprJitEvalFn();
    const bool forced_e5_jit =
        !state.disable_specializations && (state.forced_variant == "expr.e5_jit");
    const bool jit_scalar_output =
        (out_dtype != TENZZA_DTYPE_VARCHAR) &&
        ((eff_prog.flags & TENZZA_EXPR_PROG_FLAG_PRODUCES_VARCHAR) == 0u);
    const bool boundary_prefer_e5_jit =
        (state.active_fusion_boundary == GpuFusionBoundaryKind::FUSION_WHOLE_STAGE_E5_JIT);
    const bool boundary_suppress_e5_jit =
        (state.active_fusion_boundary == GpuFusionBoundaryKind::FUSION_LEAN_AOT);
    const bool try_e5_jit =
        !state.disable_specializations && (jit_fn != nullptr) &&
        eff_prog.num_instructions > 0u && jit_scalar_output &&
        (forced_e5_jit ||
         (state.forced_variant.empty() && !boundary_suppress_e5_jit && !any_fixed_store_ref &&
          (boundary_prefer_e5_jit || !try_tiny_alu ||
           (n >= 4096ULL && eff_prog.num_instructions >= 6u))));

    bool used_e5_jit = false;
    bool used_tiny_alu = false;
    const char *err_variant = use_e4 ? "expr.e4_microtile" : "expr.e3_bytecode_vm";
    int32_t rc = TENZZA_EXPR_ERR_UNSUPPORTED;
    if (try_e5_jit) {
        std::vector<DeviceColumn> jit_flat;
        std::vector<TenzzaColumnView> jit_views;
        const TenzzaColumnView *jit_in_ptr = in_views.empty() ? nullptr : &in_views[0];
        if (forced_e5_jit && any_fixed_store_ref) {
            jit_flat.reserve(compact_inputs.size());
            jit_views.reserve(compact_inputs.size());
            for (size_t i = 0; i < compact_inputs.size(); ++i) {
                if (compact_inputs[i]->IsStoreRef()) {
                    jit_flat.push_back(
                        MaterializeStoreRefToFlatOnGpu(*compact_inputs[i], state.device_id));
                    jit_views.push_back(jit_flat.back().MakeView());
                } else {
                    jit_views.push_back(compact_inputs[i]->MakeView());
                }
            }
            jit_in_ptr = jit_views.empty() ? nullptr : &jit_views[0];
        }
        const int32_t jit_rc = jit_fn(
            &eff_prog, jit_in_ptr, static_cast<uint32_t>(in_views.size()), nullptr, 0u,
            forced_e5_jit ? 1u : 0u, &dst_view, state.device_id);
        if (jit_rc == TENZZA_EXPR_JIT_HIT_EXECUTED) {
            used_e5_jit = true;
            rc = TENZZA_EXPR_OK;
        } else if (jit_rc == TENZZA_EXPR_JIT_MISS_ENQUEUED ||
                   jit_rc == TENZZA_EXPR_JIT_UNAVAILABLE ||
                   jit_rc == TENZZA_EXPR_JIT_COMPILE_FAILED) {
            dst_view = dst.MakeMutableView();
            rc = TENZZA_EXPR_ERR_UNSUPPORTED;
        } else {
            err_variant = "expr.e5_jit";
            rc = jit_rc;
        }
    }
    if (!used_e5_jit && rc == TENZZA_EXPR_ERR_UNSUPPORTED && try_tiny_alu) {
        rc = tiny_fn(&eff_prog, in_views.empty() ? nullptr : &in_views[0],
                     static_cast<uint32_t>(in_views.size()), nullptr, &dst_view, state.device_id);
        if (rc == TENZZA_EXPR_OK) {
            used_tiny_alu = true;
        } else if (rc == TENZZA_EXPR_ERR_UNSUPPORTED) {
            dst_view = dst.MakeMutableView();
        } else {
            err_variant = "expr.tiny_alu";
        }
    }
    if (!used_e5_jit && !used_tiny_alu && rc == TENZZA_EXPR_ERR_UNSUPPORTED) {
        rc = invoke_vm();
        if (rc == TENZZA_EXPR_ERR_UNSUPPORTED && any_fixed_store_ref) {
            // Fallback safety net if an older native library does not accept FIXED_COMP_REF directly.
            std::vector<DeviceColumn> fallback_flat;
            fallback_flat.reserve(compact_inputs.size());
            in_views.clear();
            for (size_t i = 0; i < compact_inputs.size(); ++i) {
                if (compact_inputs[i]->IsStoreRef()) {
                    fallback_flat.push_back(
                        MaterializeStoreRefToFlatOnGpu(*compact_inputs[i], state.device_id));
                    in_views.push_back(fallback_flat.back().MakeView());
                } else {
                    in_views.push_back(compact_inputs[i]->MakeView());
                }
            }
            dst_view = dst.MakeMutableView();
            rc = invoke_vm();
        }
    }
    if (rc == TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE) {
        // Older expression ABIs use one error bit for casts and arithmetic.
        // Preserve conversion errors when a cast is the sole checked operation.
        bool checked_cast = false, checked_other = false, inf_time = false;
        for (uint16_t pc = 0; pc < eff_prog.num_instructions; ++pc) {
            const auto &ins = eff_prog.instructions[pc];
            if (ins.opcode == TENZZA_EOP_CAST || ins.opcode == TENZZA_EOP_TRY_CAST) {
                if (ins.opcode == TENZZA_EOP_CAST) checked_cast = true;
                if (ins.flags & expr_cast::kLogicalCast) {
                    const auto spec = expr_cast::Decode(ins.imm_u64);
                    checked_cast = true;
                    inf_time = inf_time || (spec.src == expr_cast::MICROS &&
                                            spec.dst == expr_cast::TIME);
                }
            } else if (ins.flags & TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW) {
                checked_other = true;
            }
        }
        if (checked_cast && !checked_other) {
            if (inf_time) throw InvalidInputException("Cannot cast an infinite timestamp to TIME");
            throw ConversionException("Value cannot be converted to the requested SQL type");
        }
    }
    if (rc != TENZZA_EXPR_OK) {
        MapExprEngineStatusToDuckDBException(rc, err_variant);
    }
    if (used_e5_jit) {
        state.RecordVariant("expr.e5_jit", "expression_get");
    } else if (used_tiny_alu) {
        state.RecordVariant("expr.tiny_alu", "expression_get");
    } else if (use_e4) {
        state.RecordVariant("expr.e4_microtile", "expr_microtile");
    } else {
        state.RecordVariant("expr.e3_bytecode_vm", "expr_bytecode_vm");
    }
    state.RecordKernelLaunch(1ULL);

    dst.row_count = dst_view.row_count;
    dst.byte_count = dst_view.byte_count;
    dst.has_nulls = (dst_view.has_nulls != 0u);
    if (dst.dtype == TENZZA_DTYPE_VARCHAR) {
        EnsureVarcharLengthsOnGpu(dst, state.device_id);
    }
    return dst;
}

DeviceColumn ScaleDecimalF64OnGpu(ExecRuntimeState &state, const DeviceColumn &src_f64,
                                     uint8_t scale) {
    return EvalFusedScaleDecimalF64OnGpu(state, src_f64, scale);
}

DeviceColumn CastColumnOnGpu(ExecRuntimeState &state, const DeviceColumn &src,
                                const LogicalType &target_type) {
    CheckNonBinaryCollationInTypeOrThrow(target_type);
    if (src.logical_type == target_type) {
        return ShareColumn(src);
    }
    TenzzaDType dst_dt = TENZZA_DTYPE_I64;
    if (!TryMapLogicalTypeToBridgeDType(target_type, dst_dt)) {
        throw NotImplementedException("Unsupported GPU cast target type: " +
                                      target_type.ToString());
    }
    if (src.row_count == 0ULL) {
        return AllocateDeviceColumn(target_type, dst_dt, 0ULL, 0ULL, true, state.device_id);
    }
    if (src.logical_type.id() == LogicalTypeId::SQLNULL) {
        return MakeAllNullColumnOnGpu(target_type, src.row_count, state.device_id);
    }

    const LogicalType &src_type = src.logical_type;
    DeviceTable mask_dummy;
    mask_dummy.row_count = src.row_count;
    mask_dummy.device_id = state.device_id;
    const DeviceTable *active_mask = r8_ops::GetActiveFilterMaskTable();
    const DeviceTable &cast_tbl =
        (active_mask != nullptr && active_mask->row_count == src.row_count) ? *active_mask
                                                                            : mask_dummy;
    if (target_type.id() == LogicalTypeId::VARCHAR) {
        DeviceColumn text;
        if (TryFormatTextOnGpu(state, src, target_type, text)) return text;
    }
    if (src_type.id() == LogicalTypeId::VARCHAR) {
        DeviceColumn parsed;
        if (r7_ops::TryEvalCastOrTryCastVarcharOnGpu(state, cast_tbl, src, target_type, false,
                                                     parsed)) {
            return parsed;
        }
    }
    {
        DeviceColumn r8_cast;
        if (r8_ops::TryEvalR8CastOnGpu(state, cast_tbl, src, target_type, false, r8_cast)) {
            return r8_cast;
        }
    }
    if (src_type.id() == LogicalTypeId::TIMESTAMP_TZ ||
        target_type.id() == LogicalTypeId::TIMESTAMP_TZ) {
        DeviceColumn tz_cast;
        if (r7_ops::TryEvalTimestamptzCastOnGpu(state, src, target_type, tz_cast)) {
            return tz_cast;
        }
    }

    uint64_t metadata = 0u;
    if (PlanGpuCast(src_type, target_type, metadata)) {
        const uint8_t flags = TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW |
                              (metadata ? expr_cast::kLogicalCast : 0u);
        return EvalUnaryVmOp(state, TENZZA_EOP_CAST, src, target_type, dst_dt, flags, 0u, metadata);
    }
    unique_ptr<Expression> ref = make_uniq<BoundReferenceExpression>(src_type, 0);
    unique_ptr<Expression> cast = BoundCastExpression::AddCastToType(
        state.exec_ctx.client, std::move(ref), target_type);
    if (cast_tbl.has_filter_bitmask && !cast_tbl.filter_bitmask.Empty()) {
        return expr_eval_detail::EvaluateLeafNodeViaDuckDBMasked(state, cast_tbl, *cast, {&src},
                                                                 {src_type});
    }
    return EvaluateLeafNodeViaDuckDB(state, *cast, {&src}, {src_type});
}

bool TryLowerJoinResidualProgram(const Expression &predicate, const DeviceTable &build_table,
                                 const DeviceTable &probe_table,
                                 TenzzaExprProgramDesc &prog_out) {
    if (RequiresRecursiveGpuEval(predicate)) {
        return false;
    }
    const size_t total_cols = build_table.columns.size() + probe_table.columns.size();
    if (total_cols > 32u) {
        return false;
    }

    ExprLoweringOptions opts;
    opts.site = ExprLoweringSite::JOIN_RESIDUAL;
    LoweredExprProgram lowered = ExprProgramLowerer::LowerExpression(predicate, opts);
    if (!lowered.ok || !lowered.string_ops.empty() || lowered.uses_int128 ||
        lowered.produces_varchar || lowered.program.output_dtype != TENZZA_DTYPE_BOOL ||
        lowered.program.max_live_regs > TENZZA_EXPR_MAX_REGISTERS) {
        return false;
    }

    // Remap every TENZZA_EOP_COLUMN src0_reg to combined table layout:
    //   [0 .. build_cols - 1] = build_table
    //   [build_cols .. build_cols + probe_cols - 1] = probe_table
    std::vector<uint8_t> remap(lowered.inputs.size(), 0u);
    for (size_t i = 0; i < lowered.inputs.size(); ++i) {
        const ExprInputColumn &ic = lowered.inputs[i];
        if (ic.is_bound_ref) {
            return false;
        }
        idx_t found_idx = 0;
        if (build_table.FindColumnByBinding(ic.binding, found_idx)) {
            remap[i] = static_cast<uint8_t>(found_idx);
        } else if (probe_table.FindColumnByBinding(ic.binding, found_idx)) {
            remap[i] = static_cast<uint8_t>(build_table.columns.size() + found_idx);
        } else {
            return false;
        }
    }

    prog_out = lowered.program;
    for (uint16_t pc = 0; pc < prog_out.num_instructions; ++pc) {
        TenzzaExprInstr &ins = prog_out.instructions[pc];
        if (ins.opcode == TENZZA_EOP_STRING_PRED_REF) {
            return false;
        }
        if (ins.opcode == TENZZA_EOP_COLUMN) {
            if (ins.src0_reg >= remap.size()) {
                return false;
            }
            ins.src0_reg = remap[ins.src0_reg];
        }
    }
    prog_out.num_inputs = static_cast<uint8_t>(total_cols);
    return true;
}

} // namespace tenzza
} // namespace duckdb
