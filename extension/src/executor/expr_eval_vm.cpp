// SPDX-License-Identifier: Apache-2.0
// Native GPU expression VM, string op runners, runtime state helpers,
// cast/decimal scaling, and join residual lowering. Strict -std=c++11.

#include "abi/nested_column_bridge.hpp"
#include "abi/primitives_loader.hpp"
#include "abi/string_expr_loader.hpp"
#include "executor/chunked_varchar_ops.hpp"
#include "executor/dict_propagation.hpp"
#include "executor/explain_analyze.hpp"
#include "executor/expr_eval.hpp"
#include "executor/expr_eval_ext.hpp"
#include "executor/expr_eval_internal.hpp"
#include "executor/expr_eval_r7_math_fmt.hpp"
#include "executor/expr_eval_r8_ops.hpp"
#include "executor/operators/fused_stage_op.hpp"

#include "plan/func_alias_canonical.hpp"
#include "plan/gpu_capability_contract.hpp"
#include "planner/expr_cast_policy.hpp"
#include "planner/expr_text_format.hpp"
#include "planner/fragment_tpch_ops.hpp"

#include "duckdb/common/allocator.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/exception/conversion_exception.hpp"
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
// ExecRuntimeState Methods & Collation Guards
// ============================================================================

void ExecRuntimeState::RecordVariant(const std::string &variant_id,
                                     const std::string &operator_family) {
    if (variant_id.empty()) return;
    stats.executed_on_gpu = true;
    if (std::find(stats.executed_variants.begin(), stats.executed_variants.end(), variant_id) ==
        stats.executed_variants.end()) {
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
    if (count > 0ULL) stats.executed_on_gpu = true;
}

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
              uint8_t rtype, uint8_t flags, uint8_t aux_u8, int64_t imm_i64, uint64_t imm_u64) {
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
    const LogicalTypeId id = t.id();
    return id == LogicalTypeId::TINYINT || id == LogicalTypeId::SMALLINT ||
           id == LogicalTypeId::INTEGER || id == LogicalTypeId::BIGINT ||
           id == LogicalTypeId::HUGEINT || id == LogicalTypeId::DECIMAL;
}

bool IsAnyIntOrDecimalType(const LogicalType &t) {
    const LogicalTypeId id = t.id();
    return IsSignedIntOrDecimalType(t) || id == LogicalTypeId::UTINYINT ||
           id == LogicalTypeId::USMALLINT || id == LogicalTypeId::UINTEGER ||
           id == LogicalTypeId::UBIGINT;
}

bool TryExtractConstString(const Expression &expr, bool &is_null, std::string &out_str) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) return false;
    const BoundConstantExpression &c = expr.Cast<BoundConstantExpression>();
    if (c.value.IsNull()) {
        is_null = true;
        out_str.clear();
        return true;
    }
    if (c.return_type.id() != LogicalTypeId::VARCHAR) return false;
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
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) return false;
    const BoundConstantExpression &c = expr.Cast<BoundConstantExpression>();
    if (c.value.IsNull()) {
        is_null = true;
        out_val = 0LL;
        return true;
    }
    is_null = false;
    switch (c.return_type.id()) {
    case LogicalTypeId::TINYINT:  out_val = static_cast<int64_t>(TinyIntValue::Get(c.value));  return true;
    case LogicalTypeId::SMALLINT: out_val = static_cast<int64_t>(SmallIntValue::Get(c.value)); return true;
    case LogicalTypeId::INTEGER:  out_val = static_cast<int64_t>(IntegerValue::Get(c.value));  return true;
    case LogicalTypeId::BIGINT:   out_val = BigIntValue::Get(c.value);                         return true;
    case LogicalTypeId::UTINYINT: out_val = static_cast<int64_t>(UTinyIntValue::Get(c.value)); return true;
    case LogicalTypeId::USMALLINT: out_val = static_cast<int64_t>(USmallIntValue::Get(c.value)); return true;
    case LogicalTypeId::UINTEGER: out_val = static_cast<int64_t>(UIntegerValue::Get(c.value)); return true;
    default: return false;
    }
}

static bool IsUnconditionallyRecursiveFunc(const std::string &lname) {
    static const char *const kNames[] = {
        "substring", "left", "right", "lower", "upper", "trim", "ltrim", "rtrim", "strpos",
        "reverse", "repeat", "strftime", "concat", "||", "concat_ws", "replace", "split_part",
        "regexp_matches", "regexp_full_match", "regexp_extract",
        "__internal_compress_string_utinyint", "__internal_compress_string_usmallint",
        "__internal_compress_string_uinteger", "__internal_compress_string_ubigint",
        "__internal_decompress_string", "length_grapheme", "left_grapheme", "right_grapheme",
        "substring_grapheme", "substr_grapheme", "hash", "md5", "md5_number", "md5_number_lower",
        "md5_number_upper", "sha256", "hex", "to_hex", "from_hex", "base64", "from_base64", "bin",
        "url_encode", "url_decode", "encode", "decode", "bit_length", "glob", "~~~", "!~~~",
        "similar_to", "not_similar_to", "printf", "format", "dayname", "monthname", "parse_dirname",
        "parse_dirpath", "parse_filename", "strip_accents", "strptime", "try_strptime", "sinh",
        "cosh", "tanh", "asinh", "acosh", "atanh", "cot", "even", "factorial", "gamma", "lgamma",
        "gcd", "lcm", "nextafter", "signbit", "fdiv", "list_extract", "array_extract",
        "array_length", "list_count", "list_contains", "array_contains", "list_has"};
    for (size_t i = 0u; i < sizeof(kNames) / sizeof(kNames[0]); ++i) {
        if (lname == kNames[i]) return true;
    }
    return false;
}

static bool IsTzDependentExtractPartName(const std::string &lname) {
    static const char *const kParts[] = {
        "year", "quarter", "month", "day", "dayofmonth", "hour", "minute", "second", "millisecond",
        "milliseconds", "microsecond", "microseconds", "dow", "dayofweek", "weekday", "isodow",
        "doy", "dayofyear", "week", "weekofyear", "isoyear", "yearweek", "decade", "century",
        "millennium", "julian", "era"};
    for (size_t i = 0u; i < sizeof(kParts) / sizeof(kParts[0]); ++i) {
        if (lname == kParts[i]) return true;
    }
    return false;
}

// A cast can fuse only if the same logical conversion can run in the device VM.
bool RequiresRecursiveGpuEval(const Expression &expr) {
    if (expr.return_type.id() == LogicalTypeId::SQLNULL || expr.return_type.IsNested()) {
        return true;
    }
    auto any_child_recursive = [](const Expression &e) -> bool {
        bool found = false;
        ExpressionIterator::EnumerateChildren(e, [&](const Expression &child) {
            if (!found && RequiresRecursiveGpuEval(child)) found = true;
        });
        return found;
    };

    switch (expr.GetExpressionClass()) {
    case ExpressionClass::BOUND_CAST: {
        const BoundCastExpression &ce = expr.Cast<BoundCastExpression>();
        if (!ce.child) return true;
        if (ce.child->return_type.id() == LogicalTypeId::SQLNULL &&
            ce.child->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT &&
            ResolveColumnType(ce.return_type).Supported()) {
            return false;
        }
        uint64_t metadata = 0u;
        return !PlanGpuCast(ce.child->return_type, ce.return_type, metadata) ||
               RequiresRecursiveGpuEval(*ce.child);
    }
    case ExpressionClass::BOUND_FUNCTION: {
        const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
        const std::string lname = CanonicalFuncName(fn);
        if (IsUnconditionallyRecursiveFunc(lname)) return true;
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
        if (((lname == "+" || lname == "-") && fn.children.size() == 2u && fn.children[0] &&
             fn.children[1] &&
             (fn.children[0]->return_type.id() == LogicalTypeId::INTERVAL ||
              fn.children[1]->return_type.id() == LogicalTypeId::INTERVAL)) ||
            (!fn.children.empty() && fn.children.back() &&
             fn.children.back()->return_type.id() == LogicalTypeId::INTERVAL)) {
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
        if ((lname == "~~*" || lname == "!~~*" || lname == "ilike_escape" ||
             lname == "not_ilike_escape") &&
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
            if (!TryExtractConstString(*fn.children[1], rhs_null, rhs_lit)) return true;
        }
        if ((lname == "~~" || lname == "!~~" || lname == "~~*" || lname == "!~~*" ||
             lname == "like_escape" || lname == "not_like_escape" || lname == "ilike_escape" ||
             lname == "not_ilike_escape" || lname == "prefix" || lname == "suffix" ||
             lname == "contains" || lname == "strlen" || lname == "octet_length" ||
             lname == "length") &&
            !fn.children.empty() && fn.children[0] &&
            fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR) {
            const ExpressionClass c0 = fn.children[0]->GetExpressionClass();
            if (c0 != ExpressionClass::BOUND_COLUMN_REF && c0 != ExpressionClass::BOUND_REF) {
                return true;
            }
        }
        if (fn.return_type.id() == LogicalTypeId::HUGEINT &&
            lname != "__internal_decompress_integral_hugeint") {
            const bool unary_ok = (fn.children.size() == 1u && fn.children[0] &&
                                   fn.children[0]->return_type.id() == LogicalTypeId::HUGEINT &&
                                   (lname == "-" || lname == "abs"));
            const bool binary_ok = (fn.children.size() == 2u && fn.children[0] && fn.children[1] &&
                                    fn.children[0]->return_type.id() == LogicalTypeId::HUGEINT &&
                                    fn.children[1]->return_type.id() == LogicalTypeId::HUGEINT &&
                                    (lname == "+" || lname == "-" || lname == "*"));
            if (!unary_ok && !binary_ok) return true;
        }
        if ((lname == "date_trunc" || lname == "datetrunc" || lname == "date_part" ||
             lname == "datepart" || lname == "extract") &&
            fn.children.size() == 2u && fn.children[0] && fn.children[1] &&
            fn.children[1]->return_type.id() == LogicalTypeId::TIMESTAMP_TZ) {
            bool u_null = false;
            std::string u_str;
            if (!TryExtractConstString(*fn.children[0], u_null, u_str) || u_null) return true;
            const std::string nu = expr_lower_detail::NormalizeDatePartUnit(u_str);
            const bool is_trunc = (lname == "date_trunc" || lname == "datetrunc");
            if (!(is_trunc ? (nu == "millisecond" || nu == "microsecond") : (nu == "epoch"))) {
                return true;
            }
        }
        if (fn.children.size() == 1u && fn.children[0] &&
            fn.children[0]->return_type.id() == LogicalTypeId::TIMESTAMP_TZ &&
            IsTzDependentExtractPartName(lname)) {
            return true;
        }
        return any_child_recursive(expr);
    }
    case ExpressionClass::BOUND_COMPARISON: {
        const BoundComparisonExpression &cmp = expr.Cast<BoundComparisonExpression>();
        if (cmp.GetExpressionType() == ExpressionType::COMPARE_DISTINCT_FROM ||
            cmp.GetExpressionType() == ExpressionType::COMPARE_NOT_DISTINCT_FROM) {
            if (!cmp.left || !cmp.right ||
                cmp.left->return_type.id() == LogicalTypeId::VARCHAR ||
                cmp.right->return_type.id() == LogicalTypeId::VARCHAR ||
                cmp.left->return_type.id() == LogicalTypeId::SQLNULL ||
                cmp.right->return_type.id() == LogicalTypeId::SQLNULL) {
                return true;
            }
            TenzzaDType ldt = TENZZA_DTYPE_I64, rdt = TENZZA_DTYPE_I64;
            uint8_t lw = 0u, ls = 0u, rw = 0u, rs = 0u;
            if (!ExprProgramLowerer::TryMapLogicalTypeToDType(cmp.left->return_type, ldt, lw, ls) ||
                !ExprProgramLowerer::TryMapLogicalTypeToDType(cmp.right->return_type, rdt, rw,
                                                              rs) ||
                ldt != rdt ||
                (cmp.left->return_type.id() == LogicalTypeId::DECIMAL && ls != rs)) {
                return true;
            }
        }
        return any_child_recursive(expr);
    }
    case ExpressionClass::BOUND_OPERATOR: {
        const BoundOperatorExpression &op = expr.Cast<BoundOperatorExpression>();
        if (op.GetExpressionType() == ExpressionType::OPERATOR_COALESCE &&
            IsSplitPartCoalescePattern(op)) {
            return true;
        }
        if (op.GetExpressionType() == ExpressionType::COMPARE_IN ||
            op.GetExpressionType() == ExpressionType::COMPARE_NOT_IN) {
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
                if (rt.id() == LogicalTypeId::SQLNULL) continue;
                TenzzaDType rdt = TENZZA_DTYPE_I64;
                uint8_t rw = 0u, rs = 0u;
                if (rt.id() == LogicalTypeId::VARCHAR ||
                    !ExprProgramLowerer::TryMapLogicalTypeToDType(rt, rdt, rw, rs) ||
                    rdt != lhs_dt ||
                    (op.children[0]->return_type.id() == LogicalTypeId::DECIMAL &&
                     (rt.id() != LogicalTypeId::DECIMAL || rs != ls))) {
                    can_fuse_in = false;
                }
            }
            if (!can_fuse_in) return true;
        }
        return any_child_recursive(expr);
    }
    case ExpressionClass::BOUND_CASE: {
        const BoundCaseExpression &ce = expr.Cast<BoundCaseExpression>();
        if (ce.return_type.id() == LogicalTypeId::VARCHAR) {
            bool all_const_lits = !ce.IsVolatile();
            size_t lit_count = 0u, lit_bytes = 0u;
            auto check_const_str_arm = [&](const Expression &arm) -> bool {
                if (arm.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) return false;
                const Value &v = arm.Cast<BoundConstantExpression>().value;
                if (v.IsNull()) return true;
                if (v.type().id() != LogicalTypeId::VARCHAR) return false;
                ++lit_count;
                lit_bytes += StringValue::Get(v).size();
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
            if (!all_const_lits) return true;
        }
        return any_child_recursive(expr);
    }
    case ExpressionClass::BOUND_CONJUNCTION:
    case ExpressionClass::BOUND_BETWEEN:
        return any_child_recursive(expr);
    default:
        return false;
    }
}

static const DeviceColumn *PrepareStringOpSource(ExecRuntimeState &state,
                                                 const fused_stage_op::StringExecPolicy &sp,
                                                 const DeviceColumn &src_col,
                                                 DeviceColumn &flat_holder,
                                                 bool &is_compressed_out) {
    const DeviceColumn *eff_src = &src_col;
    if ((sp.force_flat_str && src_col.IsStoreRef()) || src_col.IsIndexedStoreRef() ||
        src_col.IsTransientDict()) {
        flat_holder = MaterializeStoreRefToFlatOnGpu(src_col, state.device_id);
        eff_src = &flat_holder;
    }
    is_compressed_out = eff_src->IsDirectStoreRef() &&
                        (eff_src->storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF ||
                         eff_src->storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF);
    return eff_src;
}

static uint64_t ComputeInitialStringOutCap(const DeviceColumn &eff_src, bool is_compressed_src,
                                           TenzzaDType out_dtype, uint64_t per_row_guess) {
    if (out_dtype != TENZZA_DTYPE_VARCHAR) return 0ULL;
    if (is_compressed_src && eff_src.byte_count == 0ULL) {
        const uint64_t kMaxInitialGuess = 1024ULL << 20;
        return std::min<uint64_t>(kMaxInitialGuess,
                                  std::max<uint64_t>(4096ULL, eff_src.row_count * per_row_guess));
    }
    return std::max<uint64_t>(16ULL, eff_src.byte_count);
}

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
    if (op.op_kind == TENZZA_STR_OP_NEQ) like_desc.negated = 0u;
    const TenzzaLikePatternDesc *pat_ptr = op.has_like_desc ? &like_desc : nullptr;
    const TenzzaStringSliceDesc *slice_ptr = op.has_slice_desc ? &op.slice_desc : nullptr;

    if (op.has_like_desc && op.like_desc.case_insensitive != 0u &&
        PatternHasNonAsciiBytes(op.pattern_storage)) {
        DeviceColumn unicode_res;
        if (TryEvalNonAsciiIlikeLoweredOpOnGpu(state, src_col, op, unicode_res)) return unicode_res;
    }

    const fused_stage_op::FusedStageExecContext stage_ctx(state);
    const fused_stage_op::StringExecPolicy sp = fused_stage_op::ResolveStringExecPolicy(stage_ctx);
    if (sp.allow_transient_dict && src_col.IsTransientDict() &&
        (out_dtype == TENZZA_DTYPE_BOOL || out_dtype == TENZZA_DTYPE_I64)) {
        DeviceColumn dict_res;
        if (TryEvalUnaryStringOpOnTransientDict(state, src_col, op, out_ltype, out_dtype,
                                                dict_res)) {
            return dict_res;
        }
    }

    DeviceColumn flat_holder;
    bool is_compressed_src = false;
    const DeviceColumn *eff_src =
        PrepareStringOpSource(state, sp, src_col, flat_holder, is_compressed_src);
    const uint64_t per_row =
        (op.op_kind == TENZZA_STR_OP_SUBSTRING_UTF8 && op.has_slice_desc &&
         op.slice_desc.slice_len >= 0LL)
            ? std::min<uint64_t>(256ULL, static_cast<uint64_t>(op.slice_desc.slice_len) * 4ULL)
            : 16ULL;
    const uint64_t init_cap =
        ComputeInitialStringOutCap(*eff_src, is_compressed_src, out_dtype, per_row);
    const bool want_capture_v2 = (op.op_kind == TENZZA_STR_OP_HOST_EXTRACT && op.has_capture_spec);

    DeviceColumn out_col;
    const int32_t rc = fused_stage_op::RunStringOpWithResizeLoop(
        state, *eff_src, is_compressed_src, out_ltype, out_dtype, init_cap,
        "EvaluateStringOpOnGpu",
        [&](const TenzzaColumnView &src_view, TenzzaColumnView &dst_view) -> int32_t {
            if (is_compressed_src) {
                if (want_capture_v2) {
                    if (api.string_eval_compressed_capture == nullptr) {
                        throw NotImplementedException(
                            "tenzza_string_eval_compressed_capture unavailable for parameterized delimited capture");
                    }
                    return api.string_eval_compressed_capture(
                        &src_view, static_cast<int32_t>(op.op_kind), pat_ptr, slice_ptr,
                        &op.capture_spec, &dst_view, state.device_id);
                }
                if (api.string_eval_compressed == nullptr) {
                    throw NotImplementedException(
                        "tenzza_string_eval_compressed unavailable for compressed string op");
                }
                return api.string_eval_compressed(&src_view, static_cast<int32_t>(op.op_kind),
                                                  pat_ptr, slice_ptr, &dst_view, state.device_id);
            }
            if (want_capture_v2) {
                if (api.string_eval_flat_capture == nullptr) {
                    throw NotImplementedException(
                        "tenzza_string_eval_flat_capture unavailable for parameterized delimited capture");
                }
                return api.string_eval_flat_capture(
                    &src_view, static_cast<int32_t>(op.op_kind), pat_ptr, slice_ptr,
                    &op.capture_spec, &dst_view, state.device_id);
            }
            return api.string_eval_flat(&src_view, static_cast<int32_t>(op.op_kind), pat_ptr,
                                        slice_ptr, &dst_view, state.device_id);
        },
        out_col);
    if (rc == TENZZA_STRING_ERR_UNSUPPORTED_OP) {
        MapStringEngineStatusToDuckDBException(rc, "EvaluateStringOpOnGpu");
    }
    if (rc != TENZZA_STRING_OK) {
        throw InternalException("EvaluateStringOpOnGpu failed after buffer resize");
    }
    return out_col;
}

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

    const fused_stage_op::FusedStageExecContext stage_ctx(state);
    const fused_stage_op::StringExecPolicy sp = fused_stage_op::ResolveStringExecPolicy(stage_ctx);
    DeviceColumn flat_holder;
    bool is_compressed_src = false;
    const DeviceColumn *eff_src =
        PrepareStringOpSource(state, sp, src_col, flat_holder, is_compressed_src);

    if (is_compressed_src && sp.allow_compressed_slice_chain &&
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

    const uint64_t init_cap = ComputeInitialStringOutCap(*eff_src, is_compressed_src, out_dtype, 16ULL);
    const int32_t rc = fused_stage_op::RunStringOpWithResizeLoop(
        state, *eff_src, is_compressed_src, out_ltype, out_dtype, init_cap,
        "TryEvaluateExtendedStringOpOnGpu",
        [&](const TenzzaColumnView &src_view, TenzzaColumnView &dst_view) -> int32_t {
            if (is_compressed_src) {
                if (api.string_eval_compressed == nullptr) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
                return api.string_eval_compressed(&src_view, op_code, pat_ptr, nullptr, &dst_view,
                                                  state.device_id);
            }
            return api.string_eval_flat(&src_view, op_code, pat_ptr, nullptr, &dst_view,
                                        state.device_id);
        },
        out_col);
    return rc == TENZZA_STRING_OK;
}

namespace {
thread_local int t_allowed_masked_try_host_depth = 0;
} // namespace

void EnterAllowedMaskedTryHostScope() { ++t_allowed_masked_try_host_depth; }
void LeaveAllowedMaskedTryHostScope() { --t_allowed_masked_try_host_depth; }
bool IsInsideAllowedMaskedTryHostScope() { return t_allowed_masked_try_host_depth > 0; }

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
        const std::string name = CanonicalFuncName(expr.Cast<BoundFunctionExpression>());
        static const char *const kThrowNames[] = {
            "error", "format", "printf", "timezone", "make_timestamptz", "strptime", "chr", "lpad",
            "rpad", "from_hex", "from_base64", "unbin", "decode", "url_decode", "to_base",
            "make_date", "make_timestamp", "make_timestamp_ns", "make_time", "like_escape",
            "not_like_escape", "ilike_escape", "not_ilike_escape", "regexp_matches",
            "regexp_full_match", "regexp_extract", "regexp_replace"};
        for (size_t i = 0u; i < sizeof(kThrowNames) / sizeof(kThrowNames[0]); ++i) {
            if (name == kThrowNames[i]) return true;
        }
    }
    return false;
}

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
            (cap == plan::ExprGpuCapability::UNSUPPORTED && IsInsideAllowedMaskedTryHostScope())) {
            // Permitted calibration sentinel or admitted non-NATIVE_GPU OPERATOR_TRY leaf.
        } else if (cap == plan::ExprGpuCapability::NATIVE_GPU &&
                   IsThrowOnlyNativeGpuHostReproLeaf(orig_expr)) {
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
    if (!throw_only_error_repro) state.stats.host_scalar_rows += total_rows;

    unique_ptr<Expression> leaf = orig_expr.Copy();
    if (leaf->GetExpressionClass() == ExpressionClass::BOUND_CAST) {
        leaf->Cast<BoundCastExpression>().child =
            make_uniq<BoundReferenceExpression>(child_types[0], 0);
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

    vector<LogicalType> in_types(child_types.begin(), child_types.end());
    vector<LogicalType> out_types(1, orig_expr.return_type);
    ColumnDataCollection out_coll(state.exec_ctx.client, out_types);
    ColumnDataAppendState append_state;
    out_coll.InitializeAppend(append_state);

    DataChunk in_chunk, out_chunk;
    if (!in_types.empty()) in_chunk.Initialize(Allocator::Get(state.exec_ctx.client), in_types);
    out_chunk.Initialize(Allocator::Get(state.exec_ctx.client), out_types);

    const uint64_t batch_cap = static_cast<uint64_t>(STANDARD_VECTOR_SIZE);
    const uint64_t slab_cap = batch_cap * 64ULL;
    std::vector<HostColumnSlab> slabs(child_cols.size());
    for (uint64_t slab_off = 0ULL; slab_off < total_rows; slab_off += slab_cap) {
        const uint64_t slab_rows = std::min<uint64_t>(slab_cap, total_rows - slab_off);
        for (size_t c = 0; !in_types.empty() && c < child_cols.size(); ++c) {
            DownloadColumnSlabToHost(*child_cols[c], slab_off, slab_rows, state.device_id, slabs[c]);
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
            if (!throw_only_error_repro) out_coll.Append(append_state, out_chunk);
        }
    }
    if (throw_only_error_repro) {
        throw InternalException(
            "[TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR] NATIVE_GPU leaf silently succeeded on host CPU: " +
            orig_expr.ToString());
    }

    vector<ColumnBinding> single_binding(1, ColumnBinding(0, 0));
    DeviceTable uploaded = UploadCollectionToTable(out_coll, single_binding, state.device_id);
    return std::move(uploaded.columns[0]);
}

bool ResolveFilterSurvivingRowsOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                     DeviceBuffer &owned_ids, const uint32_t *&ids_ptr,
                                     uint64_t &surviving_out) {
    return fused_stage_op::ResolveActiveFilterRowIdsOnGpu(
        state, input, owned_ids, ids_ptr, surviving_out, "masked fallback row selection");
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
    DeviceColumn bit_holder = AllocateDeviceColumn(LogicalType::UTINYINT, TENZZA_DTYPE_U8,
                                                   total_rows, 0ULL, false, device);
    bit_holder.data.Memset(0, total_rows);
    bit_holder.valid_bits = filter_bitmask.Share();
    bit_holder.has_nulls = true;
    DeviceColumn mask = EvalUnaryVmOp(state, TENZZA_EOP_IS_NOT_NULL, bit_holder,
                                      LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
    DeviceColumn flags = CastColumnOnGpu(state, mask, LogicalType::INTEGER);
    DeviceColumn rank = AllocateDeviceColumn(LogicalType::INTEGER, TENZZA_DTYPE_I32, total_rows,
                                             0ULL, false, device);
    TenzzaColumnView in_v = flags.MakeView();
    TenzzaColumnView out_v = rank.MakeMutableView();
    CheckPrimStatus(GetPrimitivesApi().prefix_sum(&in_v, nullptr, 1u, &out_v, device),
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
    if (!child_cols.empty() && child_cols[0]->row_count != input.row_count) {
        return EvaluateLeafNodeViaDuckDB(state, orig_expr, child_cols, child_types);
    }
    DeviceBuffer owned_ids;
    const uint32_t *ids_ptr = nullptr;
    uint64_t surviving = input.row_count;
    if (!ResolveFilterSurvivingRowsOnGpu(state, input, owned_ids, ids_ptr, surviving) ||
        surviving >= input.row_count) {
        return EvaluateLeafNodeViaDuckDB(state, orig_expr, child_cols, child_types, input.row_count);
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
    DeviceColumn compact_res = EvaluateLeafNodeViaDuckDB(state, orig_expr, compact_ptrs,
                                                         child_types, surviving);
    return ScatterCompactedColumnToMaskOnGpu(state, compact_res, input.filter_bitmask,
                                             input.row_count);
}

static uint32_t ComputeVmProgFlags(TenzzaDType d0, TenzzaDType d1, TenzzaDType out_dt) {
    uint32_t f = 0u;
    if (d0 == TENZZA_DTYPE_I128 || d1 == TENZZA_DTYPE_I128 || out_dt == TENZZA_DTYPE_I128) {
        f |= TENZZA_EXPR_PROG_FLAG_USES_INT128;
    }
    if (out_dt == TENZZA_DTYPE_VARCHAR) f |= TENZZA_EXPR_PROG_FLAG_PRODUCES_VARCHAR;
    return f;
}

DeviceColumn EvalBinaryVmOp(ExecRuntimeState &state, TenzzaExprOp op, const DeviceColumn &lhs,
                            const DeviceColumn &rhs, const LogicalType &out_ltype,
                            TenzzaDType out_dtype, uint8_t flags, uint8_t aux_u8, uint64_t imm_u64,
                            int64_t imm_i64) {
    if (lhs.IsNativeNested() || rhs.IsNativeNested()) {
        if (op == TENZZA_EOP_COALESCE) {
            DeviceColumn l_valid = EvalUnaryVmOp(state, TENZZA_EOP_IS_NOT_NULL, lhs,
                                                 LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
            return MuxNativeNestedColumnsOnGpu(l_valid, lhs, rhs, state.device_id);
        }
        DeviceColumn l_key = lhs.IsNativeNested()
                                 ? EncodeNativeNestedSortKeyOnGpu(lhs, state.device_id)
                                 : ShareColumn(lhs);
        DeviceColumn r_key = rhs.IsNativeNested()
                                 ? EncodeNativeNestedSortKeyOnGpu(rhs, state.device_id)
                                 : ShareColumn(rhs);
        return EvalBinaryVmOp(state, op, l_key, r_key, out_ltype, out_dtype, flags, aux_u8,
                              imm_u64, imm_i64);
    }
    fused_stage_op::ExprProgBuilder b(2u, out_dtype, ComputeVmProgFlags(lhs.dtype, rhs.dtype, out_dtype));
    b.Col(0u, 0u, static_cast<uint8_t>(lhs.dtype));
    b.Col(1u, 1u, static_cast<uint8_t>(rhs.dtype));
    b.Emit(static_cast<uint8_t>(op), 2u, 0u, 1u, 0u, static_cast<uint8_t>(out_dtype), flags, aux_u8,
           imm_i64, imm_u64);
    std::vector<const DeviceColumn *> ins = {&lhs, &rhs};
    return RunCompiledProgramOnGpu(state, b.prog, ins, out_ltype);
}

DeviceColumn EvalUnaryVmOp(ExecRuntimeState &state, TenzzaExprOp op, const DeviceColumn &src,
                           const LogicalType &out_ltype, TenzzaDType out_dtype, uint8_t flags,
                           uint8_t aux_u8, uint64_t imm_u64) {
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
    fused_stage_op::ExprProgBuilder b(1u, out_dtype, ComputeVmProgFlags(src.dtype, src.dtype, out_dtype));
    b.Col(0u, 0u, static_cast<uint8_t>(src.dtype));
    b.Emit(static_cast<uint8_t>(op), 1u, 0u, 0u, 0u, static_cast<uint8_t>(out_dtype), flags, aux_u8,
           0LL, imm_u64);
    std::vector<const DeviceColumn *> ins = {&src};
    return RunCompiledProgramOnGpu(state, b.prog, ins, out_ltype);
}

DeviceColumn EvalCaseWhenVmOp(ExecRuntimeState &state, const DeviceColumn &cond_col,
                              const DeviceColumn &then_col, const DeviceColumn &else_col,
                              const LogicalType &out_ltype) {
    if (then_col.IsNativeNested() || else_col.IsNativeNested()) {
        return MuxNativeNestedColumnsOnGpu(cond_col, then_col, else_col, state.device_id);
    }
    fused_stage_op::ExprProgBuilder b(
        3u, then_col.dtype, ComputeVmProgFlags(then_col.dtype, else_col.dtype, then_col.dtype));
    b.Col(0u, 0u, TENZZA_DTYPE_BOOL);
    b.Col(1u, 1u, static_cast<uint8_t>(then_col.dtype));
    b.Col(2u, 2u, static_cast<uint8_t>(else_col.dtype));
    b.Emit(TENZZA_EOP_CASE_WHEN, 3u, 0u, 1u, 2u, static_cast<uint8_t>(then_col.dtype));
    std::vector<const DeviceColumn *> ins = {&cond_col, &then_col, &else_col};
    return RunCompiledProgramOnGpu(state, b.prog, ins, out_ltype);
}

DeviceColumn EvalCaseWhenVarcharLitVmOp(ExecRuntimeState &state, const DeviceColumn &cond_col,
                                        const DeviceColumn *col_branch_or_null, bool lit_on_then,
                                        bool lit_is_null, const std::string &lit_str,
                                        bool other_is_lit, bool other_lit_is_null,
                                        const std::string &other_lit_str,
                                        const LogicalType &out_ltype) {
    fused_stage_op::ExprProgBuilder b(1u, TENZZA_DTYPE_VARCHAR,
                                      TENZZA_EXPR_PROG_FLAG_PRODUCES_VARCHAR);
    b.Col(0u, 0u, TENZZA_DTYPE_BOOL);
    std::vector<const DeviceColumn *> ins = {&cond_col};

    auto emit_lit = [&](uint8_t reg, bool is_null, const std::string &s) {
        if (is_null) {
            b.Emit(TENZZA_EOP_STRING_SLICE_LIT, reg, 0u, 0u, 0u, TENZZA_DTYPE_VARCHAR,
                   static_cast<uint8_t>(TENZZA_EXPR_INSTR_FLAG_CONST_NULL));
            return;
        }
        const uint8_t lidx = b.prog.num_string_lits;
        const uint16_t loff = static_cast<uint16_t>(b.prog.string_pool_bytes);
        const uint16_t llen = static_cast<uint16_t>(s.size());
        if (llen > 0u) std::memcpy(&b.prog.string_pool[loff], s.data(), llen);
        b.prog.string_lits[lidx].offset = loff;
        b.prog.string_lits[lidx].length = llen;
        b.prog.num_string_lits = static_cast<uint8_t>(lidx + 1u);
        b.prog.string_pool_bytes += static_cast<uint32_t>(llen);
        b.Emit(TENZZA_EOP_STRING_SLICE_LIT, reg, lidx, 0u, 0u, TENZZA_DTYPE_VARCHAR, 0u, 0u,
               static_cast<int64_t>(loff), static_cast<uint64_t>(llen));
    };

    if (other_is_lit) {
        emit_lit(1u, lit_on_then ? lit_is_null : other_lit_is_null,
                 lit_on_then ? lit_str : other_lit_str);
        emit_lit(2u, lit_on_then ? other_lit_is_null : lit_is_null,
                 lit_on_then ? other_lit_str : lit_str);
    } else if (lit_on_then) {
        emit_lit(1u, lit_is_null, lit_str);
        b.Col(2u, 1u, TENZZA_DTYPE_VARCHAR);
        ins.push_back(col_branch_or_null);
    } else {
        b.Col(1u, 1u, TENZZA_DTYPE_VARCHAR);
        ins.push_back(col_branch_or_null);
        emit_lit(2u, lit_is_null, lit_str);
    }
    b.Emit(TENZZA_EOP_CASE_WHEN, 3u, 0u, 1u, 2u, TENZZA_DTYPE_VARCHAR);
    b.prog.num_inputs = static_cast<uint8_t>(ins.size());
    return RunCompiledProgramOnGpu(state, b.prog, ins, out_ltype);
}

DeviceColumn SelectiveGatherStoreRefVarcharForCase(ExecRuntimeState &state,
                                                   const DeviceColumn &src_col,
                                                   const DeviceColumn &cond_col, bool invert_cond,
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
    DeviceColumn flat_cond = cond_col.IsStoreRef()
                                 ? MaterializeStoreRefToFlatOnGpu(cond_col, state.device_id)
                                 : ShareColumn(cond_col);

    fused_stage_op::ExprProgBuilder b(2u, TENZZA_DTYPE_I32);
    b.Col(0u, 0u, TENZZA_DTYPE_I32);
    b.Col(1u, 1u, TENZZA_DTYPE_BOOL);
    b.ConstI64(2u, TENZZA_DTYPE_I32, -1LL);
    b.Emit(TENZZA_EOP_CASE_WHEN, 3u, 1u, invert_cond ? 2u : 0u, invert_cond ? 0u : 2u,
           TENZZA_DTYPE_I32);
    std::vector<const DeviceColumn *> idx_ins = {&arange_col, &flat_cond};

    DeviceColumn mask_holder;
    if (table.has_filter_bitmask && !table.filter_bitmask.Empty()) {
        mask_holder.logical_type = LogicalType::UTINYINT;
        mask_holder.dtype = TENZZA_DTYPE_U8;
        mask_holder.row_count = n;
        mask_holder.has_nulls = true;
        mask_holder.device_id = state.device_id;
        mask_holder.data = flat_cond.data.Share();
        mask_holder.valid_bits = table.filter_bitmask.Share();
        idx_ins.push_back(&mask_holder);
        b.Col(4u, 2u, TENZZA_DTYPE_U8);
        b.Emit(TENZZA_EOP_IS_NOT_NULL, 5u, 4u, 0u, 0u, TENZZA_DTYPE_BOOL);
        b.Emit(TENZZA_EOP_CASE_WHEN, 6u, 5u, 3u, 2u, TENZZA_DTYPE_I32);
        b.prog.num_inputs = 3u;
    }

    DeviceColumn gather_idx =
        RunCompiledProgramOnGpu(state, b.prog, idx_ins, LogicalType::INTEGER);
    return GatherColumn(src_col, gather_idx.data.As<int32_t>(), n, true, state.device_id);
}

bool ExecuteLoweredProgramOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                const LoweredExprProgram &lowered,
                                const LogicalType &out_logical_type, DeviceColumn &out_col) {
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
        } else if (!input.FindColumnByBinding(ic.binding, col_idx)) {
            throw InternalException("ColumnBinding not found in GPU input table");
        }
        input_ptrs.push_back(&input.columns[col_idx]);
    }

    TenzzaExprProgramDesc prog = lowered.program;
    std::vector<DeviceColumn> str_results;
    std::unordered_map<uint8_t, uint8_t> str_pred_to_input_idx;
    str_results.reserve(lowered.string_ops.size());

    for (uint16_t pc = 0; pc < prog.num_instructions; ++pc) {
        TenzzaExprInstr &ins = prog.instructions[pc];
        if (ins.opcode != TENZZA_EOP_STRING_PRED_REF) continue;
        const uint8_t pred_idx = ins.src0_reg;
        if (pred_idx >= lowered.string_ops.size()) return false;
        uint8_t mapped_input = 0u;
        std::unordered_map<uint8_t, uint8_t>::const_iterator it =
            str_pred_to_input_idx.find(pred_idx);
        if (it != str_pred_to_input_idx.end()) {
            mapped_input = it->second;
        } else {
            const LoweredStringOp &sop = lowered.string_ops[pred_idx];
            if (sop.input_col_index >= input_ptrs.size() || input_ptrs.size() >= 64u) return false;
            str_results.push_back(
                EvaluateStringOpOnGpu(state, sop, *input_ptrs[sop.input_col_index]));
            mapped_input = static_cast<uint8_t>(input_ptrs.size());
            input_ptrs.push_back(&str_results.back());
            str_pred_to_input_idx[pred_idx] = mapped_input;
        }
        SetInstr(ins, TENZZA_EOP_COLUMN, ins.dst_reg, mapped_input, 0u, 0u, ins.result_type);
    }
    prog.num_inputs = static_cast<uint8_t>(input_ptrs.size());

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
    if (input_ptrs.empty()) return false;
    out_col = RunCompiledProgramOnGpu(state, prog, input_ptrs, out_logical_type,
                                      lowered.recommended_expr_variant);
    return true;
}

bool TryEvalViaExprProgramLowerer(ExecRuntimeState &state, const DeviceTable &input,
                                  const Expression &expr, ExprLoweringSite site,
                                  DeviceColumn &out_col) {
    if (RequiresRecursiveGpuEval(expr)) return false;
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
    return fused_stage_op::ExprHasRuntimeRef(expr);
}

bool ContainsErrorFunction(const Expression &expr) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_FUNCTION &&
        CanonicalFuncName(expr.Cast<BoundFunctionExpression>()) == "error") {
        return true;
    }
    bool found = false;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (!found && ContainsErrorFunction(child)) found = true;
    });
    return found;
}

bool TryFormatTextOnGpu(ExecRuntimeState &state, const DeviceColumn &src,
                        const LogicalType &target, DeviceColumn &out) {
    TenzzaTextFormat format = {};
    if (target.id() != LogicalTypeId::VARCHAR ||
        src.dtype != ResolveColumnType(src.logical_type).dtype) {
        return false;
    }
    if (!ResolveTextFormat(src.logical_type, format)) {
        if (src.logical_type.id() != LogicalTypeId::TIMESTAMP_TZ) return false;
        int32_t off_min = 0;
        uint8_t tz_id = 0u;
        std::string tz_name;
        if (!r7_ops::TryQueryFixedSessionTz(state.exec_ctx.client, off_min, tz_id, tz_name) ||
            !ResolveTextFormatWithTz(src.logical_type, off_min, format)) {
            return false;
        }
    }
    const StringExprEngineApiTable &api = GetStringExprEngineApi();
    const bool typed = api.string_cast_typed_to_varchar != nullptr;
    if (!typed && (format.domain != TENZZA_TEXT_INT_OR_BOOL || !api.string_cast_int_to_varchar)) {
        return false;
    }
    const int32_t device = state.device_id;
    DeviceColumn flat = src.IsStoreRef() ? MaterializeStoreRefToFlatOnGpu(src, device)
                                         : ShareColumn(src);
    const uint64_t rows = flat.row_count;
    const TenzzaColumnView source = flat.MakeView();
    uint64_t cap = !typed && rows <= (256ULL << 20) / 20u ? rows * 20u : 0ULL;
    for (int pass = 0; pass < 2; ++pass) {
        DeviceColumn result = AllocateDeviceColumn(target, TENZZA_DTYPE_VARCHAR, rows, cap,
                                                   !typed && flat.has_nulls, device);
        TenzzaColumnView dst = result.MakeMutableView();
        if (!cap) dst.d_data = nullptr;
        const int32_t rc = typed ? api.string_cast_typed_to_varchar(&source, &format, &dst, device)
                                 : api.string_cast_int_to_varchar(&source, &dst, device);
        if (rc == TENZZA_STRING_ERR_BUFFER_TOO_SMALL) {
            if (typed || pass || dst.byte_count <= cap || dst.byte_count > 0xF0000000ULL) {
                return false;
            }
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
    fused_stage_op::CollectExprColRefs(input, expr, col_needed, &all_resolved);
}

} // namespace expr_eval_detail

using namespace expr_eval_detail;

// ============================================================================
// Public GPU Expression Evaluation API
// ============================================================================

bool ExprContainsErrorFunction(const Expression &expr) { return ContainsErrorFunction(expr); }

DeviceColumn RunCompiledProgramOnGpu(ExecRuntimeState &state, const TenzzaExprProgramDesc &prog,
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
        if (col_used[i] == 0u) continue;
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
    bool inputs_tiny_ok = (compact_inputs.size() <= 8u);
    uint64_t max_varchar_bytes = 0ULL;
    for (size_t i = 0; i < compact_inputs.size(); ++i) {
        in_views.push_back(compact_inputs[i]->MakeView());
        if (in_views.back().dtype > TENZZA_DTYPE_BOOL) inputs_tiny_ok = false;
        if (compact_inputs[i]->dtype == TENZZA_DTYPE_I128) any_i128_input = true;
        if (compact_inputs[i]->dtype == TENZZA_DTYPE_VARCHAR) {
            max_varchar_bytes += compact_inputs[i]->byte_count;
        }
    }
    if (out_dtype == TENZZA_DTYPE_VARCHAR) {
        uint64_t max_lit_len = 0ULL;
        for (uint8_t k = 0; k < eff_prog.num_string_lits; ++k) {
            max_lit_len = std::max<uint64_t>(max_lit_len, eff_prog.string_lits[k].length);
        }
        max_varchar_bytes = std::max<uint64_t>(16ULL, max_varchar_bytes + n * max_lit_len);
    }

    const bool has_i128_varchar_wide =
        ((eff_prog.flags & TENZZA_EXPR_PROG_FLAG_USES_INT128) != 0u) ||
        ((eff_prog.flags & TENZZA_EXPR_PROG_FLAG_PRODUCES_VARCHAR) != 0u) ||
        (eff_prog.max_live_regs > TENZZA_EXPR_MAX_REGISTERS) ||
        (out_dtype == TENZZA_DTYPE_I128) || (out_dtype == TENZZA_DTYPE_VARCHAR) || any_i128_input;
    const bool jit_scalar_output =
        (out_dtype != TENZZA_DTYPE_VARCHAR) &&
        ((eff_prog.flags & TENZZA_EXPR_PROG_FLAG_PRODUCES_VARCHAR) == 0u);
    const bool allow_e5_jit_shape =
        jit_scalar_output && (state.forced_variant == "expr.e5_jit" || !any_fixed_store_ref);

    DeviceColumn dst = AllocateDeviceColumn(out_logical_type, out_dtype, n, max_varchar_bytes, true,
                                            state.device_id);
    TenzzaColumnView dst_view = dst.MakeMutableView();

    const fused_stage_op::FusedStageExecContext stage_ctx(state);
    const fused_stage_op::RuntimeExprDispatchPlan dispatch =
        fused_stage_op::ResolveRuntimeExprDispatchPlan(
            stage_ctx, eff_prog, has_i128_varchar_wide,
            fused_stage_op::HasScaledDecimalToF64Cast(eff_prog), allow_e5_jit_shape, inputs_tiny_ok,
            n, hint);
    const fused_stage_op::CompiledExprStageResult stage_res =
        fused_stage_op::ExecuteCompiledExprStage(stage_ctx, dispatch, api, eff_prog, compact_inputs,
                                                 in_views, any_fixed_store_ref, dst, dst_view);

    if (stage_res.rc == TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE) {
        bool checked_cast = false, checked_other = false, inf_time = false;
        for (uint16_t pc = 0; pc < eff_prog.num_instructions; ++pc) {
            const TenzzaExprInstr &ins = eff_prog.instructions[pc];
            if (ins.opcode == TENZZA_EOP_CAST || ins.opcode == TENZZA_EOP_TRY_CAST) {
                if (ins.opcode == TENZZA_EOP_CAST) checked_cast = true;
                if (ins.flags & expr_cast::kLogicalCast) {
                    const expr_cast::Spec spec = expr_cast::Decode(ins.imm_u64);
                    checked_cast = true;
                    inf_time = inf_time ||
                               (spec.src == expr_cast::MICROS && spec.dst == expr_cast::TIME);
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
    if (stage_res.rc != TENZZA_EXPR_OK) {
        MapExprEngineStatusToDuckDBException(stage_res.rc, stage_res.variant_id);
    }

    state.RecordVariant(stage_res.variant_id, stage_res.operator_family);
    state.RecordKernelLaunch(1ULL);

    dst.row_count = dst_view.row_count;
    dst.byte_count = dst_view.byte_count;
    dst.has_nulls = (dst_view.has_nulls != 0u);
    if (dst.dtype == TENZZA_DTYPE_VARCHAR) EnsureVarcharLengthsOnGpu(dst, state.device_id);
    return dst;
}

DeviceColumn ScaleDecimalF64OnGpu(ExecRuntimeState &state, const DeviceColumn &src_f64,
                                  uint8_t scale) {
    return EvalFusedScaleDecimalF64OnGpu(state, src_f64, scale);
}

DeviceColumn CastColumnOnGpu(ExecRuntimeState &state, const DeviceColumn &src,
                             const LogicalType &target_type) {
    CheckNonBinaryCollationInTypeOrThrow(target_type);
    if (src.logical_type == target_type) return ShareColumn(src);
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
    DeviceColumn fast_out;
    if (target_type.id() == LogicalTypeId::VARCHAR &&
        TryFormatTextOnGpu(state, src, target_type, fast_out)) {
        return fast_out;
    }
    if (src_type.id() == LogicalTypeId::VARCHAR &&
        r7_ops::TryEvalCastOrTryCastVarcharOnGpu(state, cast_tbl, src, target_type, false,
                                                 fast_out)) {
        return fast_out;
    }
    if (r8_ops::TryEvalR8CastOnGpu(state, cast_tbl, src, target_type, false, fast_out)) {
        return fast_out;
    }
    if ((src_type.id() == LogicalTypeId::TIMESTAMP_TZ ||
         target_type.id() == LogicalTypeId::TIMESTAMP_TZ) &&
        r7_ops::TryEvalTimestamptzCastOnGpu(state, src, target_type, fast_out)) {
        return fast_out;
    }

    uint64_t metadata = 0u;
    if (PlanGpuCast(src_type, target_type, metadata)) {
        const uint8_t flags = TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW |
                              (metadata ? expr_cast::kLogicalCast : 0u);
        return EvalUnaryVmOp(state, TENZZA_EOP_CAST, src, target_type, dst_dt, flags, 0u, metadata);
    }
    unique_ptr<Expression> cast = BoundCastExpression::AddCastToType(
        state.exec_ctx.client, make_uniq<BoundReferenceExpression>(src_type, 0), target_type);
    if (cast_tbl.has_filter_bitmask && !cast_tbl.filter_bitmask.Empty()) {
        return EvaluateLeafNodeViaDuckDBMasked(state, cast_tbl, *cast, {&src}, {src_type});
    }
    return EvaluateLeafNodeViaDuckDB(state, *cast, {&src}, {src_type});
}

bool TryLowerJoinResidualProgram(const Expression &predicate, const DeviceTable &build_table,
                                 const DeviceTable &probe_table, TenzzaExprProgramDesc &prog_out) {
    if (RequiresRecursiveGpuEval(predicate)) return false;
    const size_t total_cols = build_table.columns.size() + probe_table.columns.size();
    if (total_cols > 32u) return false;

    ExprLoweringOptions opts;
    opts.site = ExprLoweringSite::JOIN_RESIDUAL;
    LoweredExprProgram lowered = ExprProgramLowerer::LowerExpression(predicate, opts);
    if (!lowered.ok || !lowered.string_ops.empty() || lowered.uses_int128 ||
        lowered.produces_varchar || lowered.program.output_dtype != TENZZA_DTYPE_BOOL ||
        lowered.program.max_live_regs > TENZZA_EXPR_MAX_REGISTERS) {
        return false;
    }

    std::vector<uint8_t> remap(lowered.inputs.size(), 0u);
    for (size_t i = 0; i < lowered.inputs.size(); ++i) {
        const ExprInputColumn &ic = lowered.inputs[i];
        idx_t found_idx = 0;
        if (ic.is_bound_ref) return false;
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
        if (ins.opcode == TENZZA_EOP_STRING_PRED_REF) return false;
        if (ins.opcode == TENZZA_EOP_COLUMN) {
            if (ins.src0_reg >= remap.size()) return false;
            ins.src0_reg = remap[ins.src0_reg];
        }
    }
    prog_out.num_inputs = static_cast<uint8_t>(total_cols);
    return true;
}

} // namespace tenzza
} // namespace duckdb
