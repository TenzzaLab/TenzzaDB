// SPDX-License-Identifier: Apache-2.0 AND LicenseRef-MITNAR-1.0
// Plan-time expression validators and pure static constant / direct-predicate
// AST extractors:
//   - Plan-time STRFTIME / REGEXP / REGEXP_REPLACE / SPLIT_PART / INTERVAL Validators
//   - Pure Static Constant & Direct-Predicate AST Extractors
// Strict -std=c++11; SC-12 pure planner/ TU (ZERO executor/ includes);
// ZERO SC-08 raw function.name lowering (CanonicalFuncName everywhere).

#include "planner/fd_strip_and_rewriters.hpp"

#include "plan/func_alias_canonical.hpp"
#include "planner/expr_program_lowerer.hpp"
#include "planner/fragment_tpch_ops.hpp"
#include "planner/regexp_literal.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/types/interval.hpp"
#include "duckdb/common/types/string_type.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/execution/expression_executor.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>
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

} // namespace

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
