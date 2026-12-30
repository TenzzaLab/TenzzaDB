// SPDX-License-Identifier: Apache-2.0 AND LicenseRef-MITNAR-1.0
// Selection-mask changes: MITNAR-1.0, TenzzaLab 2026. Original terms retained.
// DuckDB 1.3.0 C++11 expression DAG lowerer into compact <2 KB TenzzaExprProgramDesc,
// extracted LoweredStringOp descriptors, mandatory binary-collation guard,
// and E1..E4 / S1..S5 variant recommendation.

#include "planner/expr_program_lowerer.hpp"
#include "planner/expr_cast_policy.hpp"
#include "planner/expr_compiler/condition_policy.hpp"
#include "plan/func_alias_canonical.hpp"
#include "plan/substring_slice.hpp"
#include "planner/scalar_value.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/date.hpp"
#include "duckdb/common/types/decimal.hpp"
#include "duckdb/common/types/hugeint.hpp"
#include "duckdb/common/types/timestamp.hpp"
#include "duckdb/common/types/value.hpp"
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

#include <cstring>
#include <limits>

namespace duckdb {
namespace tenzza {

namespace {

bool CheckTypeNonBinaryCollation(const LogicalType &type, std::string &found) {
    if (type.id() == LogicalTypeId::VARCHAR) {
        const std::string coll = StringType::GetCollation(type);
        if (!coll.empty()) {
            found = coll;
            return true;
        }
        return false;
    }
    if (type.id() == LogicalTypeId::LIST) {
        return CheckTypeNonBinaryCollation(ListType::GetChildType(type), found);
    }
    if (type.id() == LogicalTypeId::ARRAY) {
        return CheckTypeNonBinaryCollation(ArrayType::GetChildType(type), found);
    }
    if (type.id() == LogicalTypeId::MAP) {
        return CheckTypeNonBinaryCollation(MapType::KeyType(type), found) ||
               CheckTypeNonBinaryCollation(MapType::ValueType(type), found);
    }
    if (type.id() == LogicalTypeId::STRUCT) {
        const auto &children = StructType::GetChildTypes(type);
        for (size_t i = 0u; i < children.size(); ++i) {
            if (CheckTypeNonBinaryCollation(children[i].second, found)) {
                return true;
            }
        }
    }
    return false;
}

bool WalkCollationGuard(const Expression &expr, std::string &found) {
    if (CheckTypeNonBinaryCollation(expr.return_type, found)) {
        return true;
    }
    bool hit = false;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (!hit && WalkCollationGuard(child, found)) {
            hit = true;
        }
    });
    return hit;
}

bool IsDirectColumnExpr(const Expression &expr) {
    const ExpressionClass cls = expr.GetExpressionClass();
    return cls == ExpressionClass::BOUND_COLUMN_REF ||
           cls == ExpressionClass::BOUND_REF;
}

TenzzaStringOpKind FlipStrCmp(TenzzaStringOpKind op) {
    if (op == TENZZA_STR_OP_LT) return TENZZA_STR_OP_GT;
    if (op == TENZZA_STR_OP_LE) return TENZZA_STR_OP_GE;
    if (op == TENZZA_STR_OP_GT) return TENZZA_STR_OP_LT;
    if (op == TENZZA_STR_OP_GE) return TENZZA_STR_OP_LE;
    return op;
}

bool TryMapCmpOp(ExpressionType et, TenzzaExprOp &eop, TenzzaStringOpKind &sop) {
    switch (et) {
    case ExpressionType::COMPARE_EQUAL:
        eop = TENZZA_EOP_EQUAL; sop = TENZZA_STR_OP_EQ; return true;
    case ExpressionType::COMPARE_NOTEQUAL:
        eop = TENZZA_EOP_NOT_EQUAL; sop = TENZZA_STR_OP_NEQ; return true;
    case ExpressionType::COMPARE_LESSTHAN:
        eop = TENZZA_EOP_LESS_THAN; sop = TENZZA_STR_OP_LT; return true;
    case ExpressionType::COMPARE_LESSTHANOREQUALTO:
        eop = TENZZA_EOP_LESS_THAN_OR_EQUAL; sop = TENZZA_STR_OP_LE; return true;
    case ExpressionType::COMPARE_GREATERTHAN:
        eop = TENZZA_EOP_GREATER_THAN; sop = TENZZA_STR_OP_GT; return true;
    case ExpressionType::COMPARE_GREATERTHANOREQUALTO:
        eop = TENZZA_EOP_GREATER_THAN_OR_EQUAL; sop = TENZZA_STR_OP_GE; return true;
    default:
        return false;
    }
}

LoweredStringOp MakeSingleSegStringOp(TenzzaStringOpKind kind, uint8_t col_idx,
                                      const std::string &lit, uint8_t s_anch,
                                      uint8_t e_anch, uint8_t neg) {
    LoweredStringOp op;
    op.op_kind = kind;
    op.input_col_index = col_idx;
    op.has_like_desc = true;
    op.pattern_storage.assign(lit.begin(), lit.end());
    op.like_desc.num_segments = lit.empty() ? 0u : 1u;
    if (!lit.empty()) {
        op.like_desc.seg_offsets[0] = 0u;
        op.like_desc.seg_lengths[0] = static_cast<uint32_t>(lit.size());
    }
    op.like_desc.anchored_start = s_anch;
    op.like_desc.anchored_end = e_anch;
    op.like_desc.negated = neg;
    op.SyncPointers();
    return op;
}

int GetRegArity(const TenzzaExprInstr &ins) {
    switch (static_cast<TenzzaExprOp>(ins.opcode)) {
    case TENZZA_EOP_COLUMN:
    case TENZZA_EOP_CONSTANT:
    case TENZZA_EOP_STRING_SLICE_LIT:
    case TENZZA_EOP_STRING_PRED_REF:
        return 0;
    case TENZZA_EOP_NOT:
    case TENZZA_EOP_CAST:
    case TENZZA_EOP_TRY_CAST:
    case TENZZA_EOP_IS_TRUE:
    case TENZZA_EOP_IS_FALSE:
    case TENZZA_EOP_IS_NOT_TRUE:
    case TENZZA_EOP_IS_NOT_FALSE:
    case TENZZA_EOP_EPOCH_MS:
    case TENZZA_EOP_EXTRACT_YEAR:
    case TENZZA_EOP_DATE_TRUNC_SECOND:
    case TENZZA_EOP_DATE_TRUNC_MINUTE:
    case TENZZA_EOP_DATE_TRUNC_HOUR:
    case TENZZA_EOP_DATE_TRUNC_DAY:
    case TENZZA_EOP_DATE_TRUNC_WEEK:
    case TENZZA_EOP_DATE_TRUNC_MONTH:
    case TENZZA_EOP_DATE_TRUNC_QUARTER:
    case TENZZA_EOP_DATE_TRUNC_YEAR:
    case TENZZA_EOP_EXTRACT_MINUTE:
    case TENZZA_EOP_EXTRACT_SECOND:
    case TENZZA_EOP_EXTRACT_HOUR:
    case TENZZA_EOP_EXTRACT_DAY:
    case TENZZA_EOP_EXTRACT_MONTH:
    case TENZZA_EOP_EXTRACT_QUARTER:
    case TENZZA_EOP_EXTRACT_DOW:
    case TENZZA_EOP_EXTRACT_DOY:
    case TENZZA_EOP_EXTRACT_WEEK:
    case TENZZA_EOP_EXTRACT_EPOCH:
    case TENZZA_EOP_TIMESTAMP_TO_DATE:
    case TENZZA_EOP_REFERENCE:
    case TENZZA_EOP_IS_NULL:
    case TENZZA_EOP_IS_NOT_NULL:
    case TENZZA_EOP_NEG:
    case TENZZA_EOP_ABS:
    case TENZZA_EOP_FLOOR:
    case TENZZA_EOP_CEIL:
    case TENZZA_EOP_TRUNC:
    case TENZZA_EOP_SIGN:
    case TENZZA_EOP_SQRT:
    case TENZZA_EOP_LN:
    case TENZZA_EOP_LOG10:
    case TENZZA_EOP_EXP:
    case TENZZA_EOP_BIT_NOT:
        return 1;
    case TENZZA_EOP_ROUND:
    case TENZZA_EOP_ADD_MONTHS_INTERVAL:
    case TENZZA_EOP_DECIMAL_ROUND:
    case TENZZA_EOP_DECIMAL_TRUNC:
        return (ins.src1_reg != 0xFFu) ? 2 : 1;
    case TENZZA_EOP_CASE_WHEN:
    case TENZZA_EOP_MAKE_DATE:
        return 3;
    case TENZZA_EOP_STRING_SUBSTR:
        return (ins.src2_reg != 0xFFu) ? 3 : 2;
    default:
        return 2;
    }
}

bool FailIfNonBinaryCollation(const Expression &expr, LoweredExprProgram &res) {
    std::string found;
    if (!ExprProgramLowerer::HasNonBinaryVarcharCollation(expr, found)) {
        return false;
    }
    res.ok = false;
    res.fail_code = static_cast<int32_t>(TENZZA_STRING_ERR_NON_BINARY_COLLATION);
    res.program.collation_is_non_binary = 1u;
    res.error = "UNSUPPORTED_COLLATION: non-binary VARCHAR collation '" + found +
                "' is fail-closed";
    return true;
}

bool IsValidDTypeHost(uint8_t dt) { return dt <= static_cast<uint8_t>(TENZZA_DTYPE_I128); }
bool IsSignedIntDTypeHost(uint8_t dt) {
    return dt == TENZZA_DTYPE_I8 || dt == TENZZA_DTYPE_I16 ||
           dt == TENZZA_DTYPE_I32 || dt == TENZZA_DTYPE_I64;
}
bool IsUnsignedIntDTypeHost(uint8_t dt) {
    return dt == TENZZA_DTYPE_U8 || dt == TENZZA_DTYPE_U16 ||
           dt == TENZZA_DTYPE_U32 || dt == TENZZA_DTYPE_U64;
}
bool IsIntegerDTypeHost(uint8_t dt) {
    return IsSignedIntDTypeHost(dt) || IsUnsignedIntDTypeHost(dt);
}
bool IsFloatDTypeHost(uint8_t dt) {
    return dt == TENZZA_DTYPE_F32 || dt == TENZZA_DTYPE_F64;
}
bool IsNumeric64DTypeHost(uint8_t dt) {
    return IsIntegerDTypeHost(dt) || IsFloatDTypeHost(dt);
}

bool ValidLogicalCastDomainHost(expr_cast::Domain kind, uint8_t width, uint8_t scale,
                                uint8_t dtype) {
    if (kind == expr_cast::DECIMAL) {
        return width != 0u && width <= 38u && scale <= width &&
               dtype == (width <= 18u ? TENZZA_DTYPE_I64 : TENZZA_DTYPE_I128);
    }
    if (width != 0u || scale != 0u || kind > expr_cast::NANOS) return false;
    if (kind == expr_cast::NUMBER) return dtype != TENZZA_DTYPE_VARCHAR;
    return dtype == (kind == expr_cast::DATE ? TENZZA_DTYPE_I32 : TENZZA_DTYPE_I64);
}

bool ValidLogicalCastSpecHost(uint64_t bits, uint8_t src_dt, uint8_t dst_dt) {
    const expr_cast::Spec s = expr_cast::Decode(bits);
    if (s.src == expr_cast::TIMETZ_KEY || s.src == expr_cast::INTERVAL_KEY) {
        if ((bits >> 16u) != 0u || s.dst != s.src) return false;
        return (s.src == expr_cast::TIMETZ_KEY)
                   ? (src_dt == TENZZA_DTYPE_I64 && dst_dt == TENZZA_DTYPE_U64)
                   : (src_dt == TENZZA_DTYPE_I128 && dst_dt == TENZZA_DTYPE_I128);
    }
    return (bits >> 48u) == 0u && (s.src != expr_cast::NUMBER || s.dst != expr_cast::NUMBER) &&
           ValidLogicalCastDomainHost(s.src, s.src_width, s.src_scale, src_dt) &&
           ValidLogicalCastDomainHost(s.dst, s.dst_width, s.dst_scale, dst_dt);
}

bool ParseLikePatternWithEscapeLocal(const std::string &pattern, const std::string &escape_str,
                                     bool negated, bool case_insensitive, LoweredStringOp &out_op,
                                     int32_t &fail_code, std::string &error) {
    if (escape_str.size() > 1u) {
        fail_code = static_cast<int32_t>(TENZZA_STRING_ERR_UNSUPPORTED_OP);
        error = "LIKE escape string length > 1 requires row-level evaluation";
        return false;
    }
    const bool has_esc_byte =
        (escape_str.size() == 1u) || (pattern.find('\0') != std::string::npos);
    if (!has_esc_byte) {
        return ExprProgramLowerer::ParseLikePattern(pattern, negated, false, out_op, fail_code,
                                                    error, case_insensitive);
    }
    const char esc_ch = escape_str.empty() ? '\0' : escape_str[0];
    if (esc_ch == '%' && pattern.find('%') != std::string::npos) {
        // DuckDB TemplatedLikeOperator skips trailing '%' after end-of-string even when escape=='%'.
        fail_code = static_cast<int32_t>(TENZZA_STRING_ERR_UNSUPPORTED_OP);
        error = "LIKE ESCAPE '%' requires row-level evaluation";
        return false;
    }
    std::string eff_pat = pattern;
    if (case_insensitive) {
        if (static_cast<uint8_t>(esc_ch) >= 0x80u) {
            fail_code = static_cast<int32_t>(TENZZA_STRING_ERR_UNSUPPORTED_OP);
            error = "non-ASCII escape in ILIKE ESCAPE";
            return false;
        }
        for (size_t i = 0u; i < eff_pat.size(); ++i) {
            const unsigned char c = static_cast<unsigned char>(eff_pat[i]);
            if (c >= 0x80u) {
                fail_code = static_cast<int32_t>(TENZZA_STRING_ERR_UNSUPPORTED_OP);
                error = "non-ASCII pattern in ILIKE ESCAPE";
                return false;
            }
            if (c >= 'A' && c <= 'Z') {
                eff_pat[i] = static_cast<char>(c + ('a' - 'A'));
            }
        }
    }

    struct Tok {
        uint8_t ch;
        bool is_pct;
        bool is_under;
    };
    std::vector<Tok> toks;
    toks.reserve(eff_pat.size());
    for (size_t i = 0u; i < eff_pat.size();) {
        if (eff_pat[i] == esc_ch) {
            if (i + 1u >= eff_pat.size()) {
                fail_code = static_cast<int32_t>(TENZZA_STRING_ERR_UNSUPPORTED_OP);
                error = "LIKE pattern ends with escape character";
                return false;
            }
            Tok t;
            t.ch = static_cast<uint8_t>(eff_pat[i + 1u]);
            t.is_pct = false;
            t.is_under = false;
            toks.push_back(t);
            i += 2u;
        } else if (eff_pat[i] == '%') {
            Tok t;
            t.ch = static_cast<uint8_t>('%');
            t.is_pct = true;
            t.is_under = false;
            toks.push_back(t);
            ++i;
        } else if (eff_pat[i] == '_') {
            Tok t;
            t.ch = static_cast<uint8_t>('_');
            t.is_pct = false;
            t.is_under = true;
            toks.push_back(t);
            ++i;
        } else {
            Tok t;
            t.ch = static_cast<uint8_t>(eff_pat[i]);
            t.is_pct = false;
            t.is_under = false;
            toks.push_back(t);
            ++i;
        }
    }

    out_op = LoweredStringOp();
    out_op.has_like_desc = true;
    out_op.like_desc.negated = negated ? 1u : 0u;
    out_op.like_desc.collation_is_non_binary = 0u;
    out_op.like_desc.case_insensitive = case_insensitive ? 1u : 0u;
    out_op.like_desc.anchored_start = (!toks.empty() && toks.front().is_pct) ? 0u : 1u;
    out_op.like_desc.anchored_end = (!toks.empty() && toks.back().is_pct) ? 0u : 1u;

    uint32_t segs = 0u;
    bool has_under = false;
    for (size_t pos = 0u; pos < toks.size();) {
        while (pos < toks.size() && toks[pos].is_pct) ++pos;
        if (pos >= toks.size()) break;
        size_t end = pos;
        while (end < toks.size() && !toks[end].is_pct) {
            if (toks[end].is_under) has_under = true;
            ++end;
        }
        if (segs >= TENZZA_STRING_LIKE_MAX_SEGMENTS) {
            fail_code = static_cast<int32_t>(TENZZA_STRING_ERR_UNSUPPORTED_OP);
            error = "LIKE pattern exceeds TENZZA_STRING_LIKE_MAX_SEGMENTS";
            return false;
        }
        out_op.like_desc.seg_offsets[segs] = static_cast<uint32_t>(out_op.pattern_storage.size());
        out_op.like_desc.seg_lengths[segs] = static_cast<uint32_t>(end - pos);
        for (size_t k = pos; k < end; ++k) {
            out_op.pattern_storage.push_back(toks[k].ch);
            out_op.wildcard_storage.push_back(toks[k].is_under ? 1u : 0u);
        }
        ++segs;
        pos = end;
    }
    out_op.like_desc.num_segments = segs;
    out_op.has_wildcard = has_under;
    out_op.SyncPointers();

    if (!has_under && segs == 1u) {
        if (out_op.like_desc.anchored_start && out_op.like_desc.anchored_end) {
            out_op.op_kind = case_insensitive ? TENZZA_STR_OP_LIKE_MULTI_PERCENT
                                              : (negated ? TENZZA_STR_OP_NEQ : TENZZA_STR_OP_EQ);
        } else if (out_op.like_desc.anchored_start) {
            out_op.op_kind = TENZZA_STR_OP_PREFIX;
        } else if (out_op.like_desc.anchored_end) {
            out_op.op_kind = TENZZA_STR_OP_SUFFIX;
        } else {
            out_op.op_kind = TENZZA_STR_OP_CONTAINS;
        }
    } else {
        out_op.op_kind = TENZZA_STR_OP_LIKE_MULTI_PERCENT;
    }
    fail_code = static_cast<int32_t>(TENZZA_STRING_OK);
    error.clear();
    return true;
}

} // namespace

namespace expr_lower_detail {

bool IsNullConstExpr(const Expression &expr) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
        return expr.Cast<BoundConstantExpression>().value.IsNull();
    }
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_CAST) {
        const BoundCastExpression &cast = expr.Cast<BoundCastExpression>();
        return !cast.try_cast && cast.child && IsNullConstExpr(*cast.child);
    }
    return false;
}

bool TryExtractConstInt64(const Expression &expr, int64_t &out_val) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_CAST) {
        const BoundCastExpression &cast = expr.Cast<BoundCastExpression>();
        return !cast.try_cast && cast.child && expr.return_type.IsIntegral() &&
               cast.child->return_type.IsIntegral() &&
               TryExtractConstInt64(*cast.child, out_val);
    }
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
        return false;
    }
    const BoundConstantExpression &c = expr.Cast<BoundConstantExpression>();
    if (c.value.IsNull() || !c.return_type.IsIntegral()) {
        return false;
    }
    try {
        out_val = c.value.DefaultCastAs(LogicalType::BIGINT).GetValue<int64_t>();
        return true;
    } catch (...) {
        return false;
    }
}

bool TryExtractConstVarchar(const Expression &expr, bool &is_null,
                            std::string &out_str) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_CAST) {
        const BoundCastExpression &cast = expr.Cast<BoundCastExpression>();
        return !cast.try_cast && cast.child &&
               expr.return_type.id() == LogicalTypeId::VARCHAR &&
               cast.child->return_type.id() == LogicalTypeId::VARCHAR &&
               TryExtractConstVarchar(*cast.child, is_null, out_str);
    }
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
        return false;
    }
    const BoundConstantExpression &c = expr.Cast<BoundConstantExpression>();
    if (c.return_type.id() != LogicalTypeId::VARCHAR &&
        c.return_type.id() != LogicalTypeId::SQLNULL) {
        return false;
    }
    is_null = c.value.IsNull();
    out_str = is_null ? std::string() : StringValue::Get(c.value);
    return true;
}

ExprLoweringBuilder::ExprLoweringBuilder(const ExprLoweringOptions &opts_p,
                                         LoweredExprProgram &out_p)
    : opts(opts_p), out(out_p) {
    out.site = opts.site;
}

bool ExprLoweringBuilder::Fail(int32_t code, const std::string &msg) {
    out.ok = false;
    out.fail_code = code;
    out.error = msg;
    return false;
}

bool ExprLoweringBuilder::FailCollation(const std::string &coll) {
    out.program.collation_is_non_binary = 1u;
    return Fail(static_cast<int32_t>(TENZZA_STRING_ERR_NON_BINARY_COLLATION),
                "UNSUPPORTED_COLLATION: non-binary VARCHAR collation '" +
                    coll + "' is fail-closed");
}

bool ExprLoweringBuilder::MapTypeOrFail(const LogicalType &type, TenzzaDType &dtype,
                                        uint8_t &dec_w, uint8_t &dec_s, const char *ctx) {
    if (!ExprProgramLowerer::TryMapLogicalTypeToDType(type, dtype, dec_w, dec_s)) {
        return Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_UNSUPPORTED),
                    std::string("unsupported ") + ctx + " type: " + type.ToString());
    }
    if (IsNativeNestedDType(dtype)) {
        return Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_UNSUPPORTED),
                    std::string("native nested ") + ctx + " requires recursive GPU evaluation");
    }
    if (dtype == TENZZA_DTYPE_I128) out.uses_int128 = true;
    return true;
}

TenzzaDType ExprLoweringBuilder::RegDType(uint8_t ssa_reg) const {
    if (ssa_reg >= out.program.num_instructions) {
        return TENZZA_DTYPE_I64;
    }
    return static_cast<TenzzaDType>(out.program.instructions[ssa_reg].result_type);
}

bool ExprLoweringBuilder::EmitConstI32(int32_t val, uint8_t &out_reg) {
    return EmitInstr(MakeExprInstr(TENZZA_EOP_CONSTANT, TENZZA_DTYPE_I32, 0u, 0u, 0u, 0u, 0u,
                                   static_cast<int64_t>(val), 0ULL),
                     out_reg);
}

bool ExprLoweringBuilder::EmitConstI64(int64_t val, uint8_t &out_reg) {
    return EmitInstr(
        MakeExprInstr(TENZZA_EOP_CONSTANT, TENZZA_DTYPE_I64, 0u, 0u, 0u, 0u, 0u, val, 0ULL),
        out_reg);
}

bool ExprLoweringBuilder::EmitConstF64(double val, uint8_t &out_reg) {
    int64_t bits = 0LL;
    std::memcpy(&bits, &val, sizeof(bits));
    return EmitInstr(
        MakeExprInstr(TENZZA_EOP_CONSTANT, TENZZA_DTYPE_F64, 0u, 0u, 0u, 0u, 0u, bits, 0ULL),
        out_reg);
}

bool ExprLoweringBuilder::EmitInstr(const TenzzaExprInstr &raw, uint8_t &out_ssa_reg) {
    // Intra-expression CSE: deduplicate identical pure SSA instructions (columns, constants,
    // casts, arithmetic, comparisons, predicates) so deep CASE/predicate DAGs fit inside E3.
    for (uint16_t i = 0u; i < out.program.num_instructions; ++i) {
        const TenzzaExprInstr &ex = out.program.instructions[i];
        if (ex.opcode == raw.opcode && ex.result_type == raw.result_type &&
            ex.src0_reg == raw.src0_reg && ex.src1_reg == raw.src1_reg &&
            ex.src2_reg == raw.src2_reg && ex.flags == raw.flags &&
            ex.aux_u8 == raw.aux_u8 && ex.imm_i64 == raw.imm_i64 &&
            ex.imm_u64 == raw.imm_u64) {
            out_ssa_reg = static_cast<uint8_t>(i);
            return true;
        }
    }
    if (out.program.num_instructions >= TENZZA_EXPR_MAX_INSTRUCTIONS) {
        return Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_PROGRAM_TOO_LARGE),
                    "expression program exceeds TENZZA_EXPR_MAX_INSTRUCTIONS (64)");
    }
    const uint8_t idx = static_cast<uint8_t>(out.program.num_instructions);
    TenzzaExprInstr ins = raw;
    ins.dst_reg = idx;
    out.program.instructions[idx] = ins;
    out.program.num_instructions = static_cast<uint16_t>(idx + 1u);
    out_ssa_reg = idx;
    return true;
}

bool ExprLoweringBuilder::FindOrAddInputColumn(const Expression &expr, uint8_t &out_idx) {
    TenzzaDType dtype = TENZZA_DTYPE_I64;
    uint8_t dec_w = 0, dec_s = 0;
    if (!MapTypeOrFail(expr.return_type, dtype, dec_w, dec_s, "column")) return false;

    const bool is_ref = (expr.GetExpressionClass() == ExpressionClass::BOUND_REF);
    ColumnBinding binding(0, 0);
    idx_t ref_index = 0;
    idx_t ext_idx = 0;
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &col = expr.Cast<BoundColumnRefExpression>();
        if (col.depth != 0) {
            return Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_UNSUPPORTED),
                        "correlated column reference is unsupported");
        }
        binding = col.binding;
        ext_idx = col.binding.column_index;
    } else if (is_ref) {
        ref_index = expr.Cast<BoundReferenceExpression>().index;
        ext_idx = ref_index;
    } else {
        return Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_UNSUPPORTED),
                    "expected direct column reference");
    }

    if (ext_idx < opts.external_input_types.size()) {
        std::string ext_coll;
        if (CheckTypeNonBinaryCollation(opts.external_input_types[ext_idx], ext_coll)) {
            return FailCollation(ext_coll);
        }
    }
    for (size_t i = 0; i < out.inputs.size(); ++i) {
        if (out.inputs[i].is_bound_ref == is_ref &&
            (is_ref ? (out.inputs[i].ref_index == ref_index)
                    : (out.inputs[i].binding == binding))) {
            out_idx = static_cast<uint8_t>(i);
            return true;
        }
    }
    if (out.inputs.size() >= 255u) {
        return Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_PROGRAM_TOO_LARGE),
                    "too many expression input columns");
    }
    ExprInputColumn info;
    info.binding = binding;
    info.ref_index = ref_index;
    info.is_bound_ref = is_ref;
    info.logical_type = expr.return_type;
    info.tenzza_dtype = dtype;
    info.decimal_width = dec_w;
    info.decimal_scale = dec_s;
    out.inputs.push_back(info);
    out_idx = static_cast<uint8_t>(out.inputs.size() - 1u);
    return true;
}

bool ExprLoweringBuilder::InternStringLiteral(const std::string &lit, uint8_t &out_idx,
                                              uint16_t &out_off, uint16_t &out_len) {
    for (uint8_t i = 0; i < out.program.num_string_lits; ++i) {
        const TenzzaExprStringLit &ex = out.program.string_lits[i];
        if (ex.length == lit.size() &&
            (lit.empty() ||
             std::memcmp(&out.program.string_pool[ex.offset], lit.data(), lit.size()) == 0)) {
            out_idx = i; out_off = ex.offset; out_len = ex.length;
            return true;
        }
    }
    if (out.program.num_string_lits >= TENZZA_EXPR_MAX_CONST_STRINGS ||
        out.program.string_pool_bytes + lit.size() > TENZZA_EXPR_CONST_STRING_POOL_BYTES) {
        return Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_PROGRAM_TOO_LARGE),
                    "expression constant string pool exceeds 256 bytes / 16 literals");
    }
    const uint8_t idx = out.program.num_string_lits;
    const uint16_t off = static_cast<uint16_t>(out.program.string_pool_bytes);
    const uint16_t len = static_cast<uint16_t>(lit.size());
    if (len > 0) std::memcpy(&out.program.string_pool[off], lit.data(), len);
    out.program.string_lits[idx].offset = off;
    out.program.string_lits[idx].length = len;
    out.program.num_string_lits = static_cast<uint8_t>(idx + 1u);
    out.program.string_pool_bytes += static_cast<uint32_t>(len);
    out_idx = idx; out_off = off; out_len = len;
    return true;
}

bool ExprLoweringBuilder::EmitNullConst(const LogicalType &type, uint8_t &out_reg) {
    TenzzaDType dtype = TENZZA_DTYPE_I64;
    uint8_t dw = 0, ds = 0;
    if (!ExprProgramLowerer::TryMapLogicalTypeToDType(type, dtype, dw, ds)) {
        dtype = TENZZA_DTYPE_I64;
    }
    if (dtype == TENZZA_DTYPE_I128) out.uses_int128 = true;
    if (dtype == TENZZA_DTYPE_VARCHAR) out.produces_varchar = true;
    return EmitInstr(
        MakeExprInstr(TENZZA_EOP_CONSTANT, dtype, 0u, 0u, 0u,
                      static_cast<uint8_t>(TENZZA_EXPR_INSTR_FLAG_CONST_NULL), dw, 0LL, ds),
        out_reg);
}

bool ExprLoweringBuilder::LowerNodeOrTypedNull(const Expression &expr,
                                               const LogicalType &target_type,
                                               uint8_t &out_reg) {
    if (expr.return_type.id() == LogicalTypeId::SQLNULL) {
        return EmitNullConst(target_type, out_reg);
    }
    return LowerNode(expr, out_reg);
}

bool ExprLoweringBuilder::LowerConstant(const BoundConstantExpression &cexpr, uint8_t &out_reg) {
    TenzzaDType dtype = TENZZA_DTYPE_I64;
    uint8_t dec_w = 0, dec_s = 0;
    if (!MapTypeOrFail(cexpr.return_type, dtype, dec_w, dec_s, "constant")) return false;
    if (cexpr.value.IsNull()) return EmitNullConst(cexpr.return_type, out_reg);

    if (cexpr.return_type.IsNested()) {
        return Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_UNSUPPORTED),
                    "nested constants require a typed vector");
    }
    if (dtype == TENZZA_DTYPE_VARCHAR) {
        uint8_t lit_idx = 0; uint16_t off = 0, len = 0;
        if (!InternStringLiteral(StringValue::Get(cexpr.value), lit_idx, off, len)) {
            return false;
        }
        return EmitInstr(MakeExprInstr(TENZZA_EOP_STRING_SLICE_LIT, TENZZA_DTYPE_VARCHAR,
                                       lit_idx, 0u, 0u, 0u, 0u, off, len),
                         out_reg);
    }

    int64_t imm_i = 0LL;
    uint64_t imm_u = 0ULL;
    if (!ExtractFixedConstant(cexpr.value, imm_i, imm_u))
        return Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_UNSUPPORTED), "unsupported constant carrier");
    if (dec_w && dtype == TENZZA_DTYPE_I64) imm_u = dec_s;
    return EmitInstr(
        MakeExprInstr(TENZZA_EOP_CONSTANT, dtype, 0u, 0u, 0u, 0u, dec_w, imm_i, imm_u),
        out_reg);
}

bool ExprLoweringBuilder::EmitStringOpRef(const LoweredStringOp &op_in, TenzzaDType rtype,
                                          uint8_t extra_flags, uint8_t &out_reg) {
    // Intra-expression CSE for identical extracted string ops (reuses same S1/S2 output slot).
    for (size_t i = 0u; i < out.string_ops.size(); ++i) {
        const LoweredStringOp &ex = out.string_ops[i];
        if (ex.op_kind != op_in.op_kind || ex.input_col_index != op_in.input_col_index ||
            ex.has_like_desc != op_in.has_like_desc || ex.has_slice_desc != op_in.has_slice_desc ||
            ex.has_wildcard != op_in.has_wildcard || ex.has_capture_spec != op_in.has_capture_spec ||
            ex.pattern_storage != op_in.pattern_storage ||
            ex.wildcard_storage != op_in.wildcard_storage) {
            continue;
        }
        if (ex.has_like_desc) {
            if (ex.like_desc.num_segments != op_in.like_desc.num_segments ||
                ex.like_desc.anchored_start != op_in.like_desc.anchored_start ||
                ex.like_desc.anchored_end != op_in.like_desc.anchored_end ||
                ex.like_desc.negated != op_in.like_desc.negated ||
                ex.like_desc.case_insensitive != op_in.like_desc.case_insensitive ||
                ex.like_desc.collation_is_non_binary != op_in.like_desc.collation_is_non_binary) {
                continue;
            }
            bool seg_eq = true;
            for (uint32_t s = 0u; s < ex.like_desc.num_segments && seg_eq; ++s) {
                if (ex.like_desc.seg_offsets[s] != op_in.like_desc.seg_offsets[s] ||
                    ex.like_desc.seg_lengths[s] != op_in.like_desc.seg_lengths[s]) {
                    seg_eq = false;
                }
            }
            if (!seg_eq) continue;
        }
        if (ex.has_slice_desc) {
            if (ex.slice_desc.start_pos != op_in.slice_desc.start_pos ||
                ex.slice_desc.slice_len != op_in.slice_desc.slice_len ||
                ex.slice_desc.is_utf8 != op_in.slice_desc.is_utf8 ||
                ex.slice_desc.collation_is_non_binary != op_in.slice_desc.collation_is_non_binary) {
                continue;
            }
        }
        if (ex.has_capture_spec &&
            !DelimitedCaptureSpecEquals(ex.capture_spec, op_in.capture_spec)) {
            continue;
        }
        return EmitInstr(MakeExprInstr(TENZZA_EOP_STRING_PRED_REF, rtype, static_cast<uint8_t>(i),
                                       0u, 0u, extra_flags, static_cast<uint8_t>(ex.op_kind)),
                         out_reg);
    }
    if (out.string_ops.size() >= 255u) {
        return Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_PROGRAM_TOO_LARGE),
                    "too many extracted string operations in one expression");
    }
    LoweredStringOp op = op_in;
    op.recommended_variant = ExprProgramLowerer::RecommendStringVariant(op, opts);
    const uint8_t pred_idx = static_cast<uint8_t>(out.string_ops.size());
    out.string_ops.push_back(op);
    out.string_ops.back().SyncPointers();
    return EmitInstr(MakeExprInstr(TENZZA_EOP_STRING_PRED_REF, rtype, pred_idx, 0u, 0u,
                                   extra_flags, static_cast<uint8_t>(op.op_kind)),
                     out_reg);
}

bool ExprLoweringBuilder::ResolveDirectStringConstBinary(const BoundFunctionExpression &fn,
                                                         const std::string &lname,
                                                         uint8_t &col_idx, bool &rhs_is_null,
                                                         std::string &literal) {
    if (fn.children.size() != 2 ||
        fn.children[0]->return_type.id() != LogicalTypeId::VARCHAR) {
        return Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_UNSUPPORTED),
                    lname + " requires VARCHAR haystack and pattern");
    }
    if (!TryExtractConstVarchar(*fn.children[1], rhs_is_null, literal)) {
        return Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_UNSUPPORTED),
                    lname + " pattern/needle must be a constant VARCHAR");
    }
    if (rhs_is_null) return true;
    if (!IsDirectColumnExpr(*fn.children[0])) {
        return Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_UNSUPPORTED),
                    lname + " haystack must reference a VARCHAR input column");
    }
    return FindOrAddInputColumn(*fn.children[0], col_idx);
}

bool ExprLoweringBuilder::LowerStringComparison(const BoundComparisonExpression &cmp,
                                                TenzzaStringOpKind str_op, uint8_t &out_reg) {
    const Expression *col_expr = nullptr;
    bool rhs_is_null = false;
    std::string literal;
    TenzzaStringOpKind eff_op = str_op;
    if (IsDirectColumnExpr(*cmp.left) &&
        TryExtractConstVarchar(*cmp.right, rhs_is_null, literal)) {
        col_expr = cmp.left.get();
    } else if (IsDirectColumnExpr(*cmp.right) &&
               TryExtractConstVarchar(*cmp.left, rhs_is_null, literal)) {
        col_expr = cmp.right.get();
        eff_op = FlipStrCmp(str_op);
    }
    if (col_expr != nullptr) {
        if (rhs_is_null) return EmitNullConst(LogicalType::BOOLEAN, out_reg);
        uint8_t col_idx = 0;
        if (!FindOrAddInputColumn(*col_expr, col_idx)) return false;
        LoweredStringOp op = MakeSingleSegStringOp(
            eff_op, col_idx, literal, 1u, 1u, (eff_op == TENZZA_STR_OP_NEQ) ? 1u : 0u);
        return EmitStringOpRef(op, TENZZA_DTYPE_BOOL, 0u, out_reg);
    }
    if (cmp.left->return_type.id() == LogicalTypeId::SQLNULL ||
        cmp.right->return_type.id() == LogicalTypeId::SQLNULL) {
        return EmitNullConst(LogicalType::BOOLEAN, out_reg);
    }
    uint8_t lreg = 0, rreg = 0;
    if (!LowerNode(*cmp.left, lreg) || !LowerNode(*cmp.right, rreg)) return false;
    if (RegDType(lreg) != TENZZA_DTYPE_VARCHAR || RegDType(rreg) != TENZZA_DTYPE_VARCHAR) {
        return Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_UNSUPPORTED),
                    "string comparison operand dtype mismatch");
    }
    TenzzaExprOp eop = TENZZA_EOP_EQUAL;
    TenzzaStringOpKind ignored = TENZZA_STR_OP_EQ;
    TryMapCmpOp(cmp.GetExpressionType(), eop, ignored);
    return EmitInstr(MakeExprInstr(eop, TENZZA_DTYPE_BOOL, lreg, rreg), out_reg);
}

bool ExprLoweringBuilder::LowerStringFunction(const BoundFunctionExpression &fn,
                                              const std::string &lname, uint8_t &out_reg,
                                              bool &handled) {
    handled = false;
    if (lname == "~~" || lname == "!~~" || lname == "~~*" || lname == "!~~*") {
        handled = true;
        uint8_t col_idx = 0; bool is_null = false; std::string pat;
        if (!ResolveDirectStringConstBinary(fn, lname, col_idx, is_null, pat)) return false;
        if (is_null) return EmitNullConst(LogicalType::BOOLEAN, out_reg);
        const bool is_neg = (lname == "!~~" || lname == "!~~*");
        const bool is_ci = (lname == "~~*" || lname == "!~~*");
        LoweredStringOp op;
        int32_t pfail = 0; std::string perr;
        if (!ExprProgramLowerer::ParseLikePattern(pat, is_neg, false, op, pfail, perr, is_ci)) {
            return Fail(pfail, perr);
        }
        op.input_col_index = col_idx;
        return EmitStringOpRef(op, TENZZA_DTYPE_BOOL, 0u, out_reg);
    }

    if ((lname == "like_escape" || lname == "not_like_escape" ||
         lname == "ilike_escape" || lname == "not_ilike_escape") &&
        fn.children.size() == 3 &&
        fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR) {
        bool pat_null = false, esc_null = false;
        std::string pat, esc;
        if (TryExtractConstVarchar(*fn.children[1], pat_null, pat) &&
            TryExtractConstVarchar(*fn.children[2], esc_null, esc)) {
            if (pat_null || esc_null) {
                handled = true;
                return EmitNullConst(LogicalType::BOOLEAN, out_reg);
            }
            if (esc.size() <= 1u && IsDirectColumnExpr(*fn.children[0])) {
                const bool is_neg = (lname == "not_like_escape" || lname == "not_ilike_escape");
                const bool is_ci = (lname == "ilike_escape" || lname == "not_ilike_escape");
                LoweredStringOp op;
                int32_t pfail = 0;
                std::string perr;
                if (ParseLikePatternWithEscapeLocal(pat, esc, is_neg, is_ci, op, pfail, perr)) {
                    handled = true;
                    uint8_t col_idx = 0;
                    if (!FindOrAddInputColumn(*fn.children[0], col_idx)) return false;
                    op.input_col_index = col_idx;
                    return EmitStringOpRef(op, TENZZA_DTYPE_BOOL, 0u, out_reg);
                }
            }
        }
    }

    if (lname == "prefix" || lname == "suffix" || lname == "contains") {
        handled = true;
        uint8_t col_idx = 0; bool is_null = false; std::string lit;
        if (!ResolveDirectStringConstBinary(fn, lname, col_idx, is_null, lit)) return false;
        if (is_null) return EmitNullConst(LogicalType::BOOLEAN, out_reg);
        const TenzzaStringOpKind kind = (lname == "prefix") ? TENZZA_STR_OP_PREFIX
                                    : (lname == "suffix") ? TENZZA_STR_OP_SUFFIX
                                                          : TENZZA_STR_OP_CONTAINS;
        LoweredStringOp op = MakeSingleSegStringOp(
            kind, col_idx, lit, lname == "prefix" ? 1u : 0u, lname == "suffix" ? 1u : 0u, 0u);
        return EmitStringOpRef(op, TENZZA_DTYPE_BOOL, 0u, out_reg);
    }

    if (lname == "bit_length" && fn.children.size() == 1u && fn.children[0] &&
        fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
        fn.return_type.id() == LogicalTypeId::BIGINT &&
        IsDirectColumnExpr(*fn.children[0])) {
        handled = true;
        uint8_t col_idx = 0u;
        if (!FindOrAddInputColumn(*fn.children[0], col_idx)) return false;
        LoweredStringOp op;
        op.op_kind = TENZZA_STR_OP_STRLEN_BYTES;
        op.input_col_index = col_idx;
        uint8_t bytes_r = 0u;
        uint8_t c8_r = 0u;
        if (!EmitStringOpRef(op, TENZZA_DTYPE_I64, 0u, bytes_r) || !EmitConstI64(8LL, c8_r)) {
            return false;
        }
        return EmitInstr(MakeExprInstr(TENZZA_EOP_MULTIPLY, TENZZA_DTYPE_I64, bytes_r, c8_r),
                         out_reg);
    }

    if (lname == "strlen" || lname == "octet_length" || lname == "length" ||
        lname == "char_length" || lname == "character_length") {
        handled = true;
        if (fn.children.size() != 1 ||
            fn.children[0]->return_type.id() != LogicalTypeId::VARCHAR ||
            !IsDirectColumnExpr(*fn.children[0])) {
            return Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_UNSUPPORTED),
                        lname + " requires one direct VARCHAR column");
        }
        uint8_t col_idx = 0;
        if (!FindOrAddInputColumn(*fn.children[0], col_idx)) return false;
        const bool is_bytes = (lname == "strlen" || lname == "octet_length");
        LoweredStringOp op;
        op.op_kind = is_bytes ? TENZZA_STR_OP_STRLEN_BYTES : TENZZA_STR_OP_LENGTH_UTF8;
        op.input_col_index = col_idx;
        const uint8_t flags = is_bytes ? 0u : static_cast<uint8_t>(TENZZA_EXPR_INSTR_FLAG_UTF8);
        return EmitStringOpRef(op, TENZZA_DTYPE_I64, flags, out_reg);
    }

    if (lname == "substring" || lname == "substr") {
        handled = true;
        if ((fn.children.size() != 2 && fn.children.size() != 3) ||
            fn.children[0]->return_type.id() != LogicalTypeId::VARCHAR) {
            return Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_UNSUPPORTED),
                        lname + " requires (VARCHAR, start[, length])");
        }
        uint8_t s_r = 0, st_r = 0, ln_r = 0xFFu;
        if (!LowerNode(*fn.children[0], s_r) || !LowerNode(*fn.children[1], st_r)) return false;
        if (fn.children.size() == 3 && !LowerNode(*fn.children[2], ln_r)) return false;

        int64_t c_start = 1, c_len = -1;
        const bool h_start = TryExtractConstInt64(*fn.children[1], c_start);
        const bool h_len = (fn.children.size() == 2) || TryExtractConstInt64(*fn.children[2], c_len);
        if (!h_start || !h_len || (fn.children.size() == 3u && c_len < 0) ||
            !NormalizeSubstringSlice(fn, c_start, c_len)) {
            return Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_UNSUPPORTED), "substring requires checked dynamic slicing");
        }
        if (IsDirectColumnExpr(*fn.children[0]) &&
            out.string_ops.size() < 255u) {
            uint8_t col_idx = 0;
            if (FindOrAddInputColumn(*fn.children[0], col_idx)) {
                LoweredStringOp sop;
                sop.op_kind = TENZZA_STR_OP_SUBSTRING_UTF8;
                sop.input_col_index = col_idx;
                sop.has_slice_desc = true;
                sop.slice_desc.start_pos = c_start;
                sop.slice_desc.slice_len = (fn.children.size() == 2) ? -1LL : c_len;
                sop.slice_desc.is_utf8 = 1u;
                sop.recommended_variant = ExprProgramLowerer::RecommendStringVariant(sop, opts);
                out.string_ops.push_back(sop);
            }
        }
        out.produces_varchar = true;
        return EmitInstr(
            MakeExprInstr(TENZZA_EOP_STRING_SUBSTR, TENZZA_DTYPE_VARCHAR, s_r, st_r, ln_r,
                          static_cast<uint8_t>(TENZZA_EXPR_INSTR_FLAG_UTF8), 0u,
                          h_start ? c_start : 0LL,
                          static_cast<uint64_t>(h_len ? c_len : -1LL)),
            out_reg);
    }

    if (lname == "regexp_replace" && fn.children.size() == 3 &&
        fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
        fn.return_type.id() == LogicalTypeId::VARCHAR &&
        IsDirectColumnExpr(*fn.children[0])) {
        const std::string in_coll = StringType::GetCollation(fn.children[0]->return_type);
        if (!in_coll.empty()) return FailCollation(in_coll);
        const std::string out_coll = StringType::GetCollation(fn.return_type);
        if (!out_coll.empty()) return FailCollation(out_coll);
        bool p_null = false, r_null = false;
        std::string pat, rep;
        TenzzaDelimitedCaptureSpec cap_spec;
        if (TryExtractConstVarchar(*fn.children[1], p_null, pat) &&
            TryExtractConstVarchar(*fn.children[2], r_null, rep) &&
            !p_null && !r_null &&
            ParseAnchoredDelimitedCapture(pat, rep, cap_spec)) {
            handled = true;
            uint8_t col_idx = 0;
            if (!FindOrAddInputColumn(*fn.children[0], col_idx)) return false;
            LoweredStringOp op;
            op.op_kind = TENZZA_STR_OP_HOST_EXTRACT;
            op.input_col_index = col_idx;
            op.has_capture_spec = true;
            op.capture_spec = cap_spec;
            out.produces_varchar = true;
            return EmitStringOpRef(op, TENZZA_DTYPE_VARCHAR, 0u, out_reg);
        }
    }
    return true;
}

// DuckDB selects rows for WHEN rather than projecting the condition.
// Keep three-valued AND/OR opcodes but mask errors in unselected operands
// using the VM's existing CASE dependency rule. Non-boolean wrappers such
// as NOT and IS TRUE evaluate their children as ordinary strict values.
static bool LowerWhenCondition(ExprLoweringBuilder &builder, const Expression &expr, uint8_t &out) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_CONJUNCTION) {
        return builder.LowerNodeOrTypedNull(expr, LogicalType::BOOLEAN, out);
    }
    const auto &conj = expr.Cast<BoundConjunctionExpression>();
    const bool is_and = expr.GetExpressionType() == ExpressionType::CONJUNCTION_AND;
    if (conj.children.empty()) return builder.Fail(TENZZA_EXPR_ERR_UNSUPPORTED, "empty WHEN condition");
    uint8_t acc = 0;
    for (size_t i = 0; i < conj.children.size(); ++i) {
        const auto &child = conj.children[i];
        uint8_t rhs = 0;
        if (!child || !LowerWhenCondition(builder, *child, rhs)) return false;
        if (builder.RegDType(rhs) != TENZZA_DTYPE_BOOL)
            return builder.Fail(TENZZA_EXPR_ERR_UNSUPPORTED, "non-boolean WHEN operand");
        if (!i) { acc = rhs; continue; }
        // AND visits the next child on TRUE, OR on FALSE or NULL. Returning
        // acc for a skipped child preserves whether the row is selected.
        if (condition_policy::NeedsActiveRows(*child) &&
            !builder.EmitInstr(MakeExprInstr(TENZZA_EOP_CASE_WHEN, TENZZA_DTYPE_BOOL, acc,
                                             is_and ? rhs : acc, is_and ? acc : rhs), rhs)) return false;
        if (!builder.EmitInstr(MakeExprInstr(is_and ? TENZZA_EOP_AND : TENZZA_EOP_OR,
                                            TENZZA_DTYPE_BOOL, acc, rhs), acc)) return false;
    }
    out = acc;
    return true;
}

bool ExprLoweringBuilder::LowerCase(const BoundCaseExpression &ce, uint8_t &out_reg) {
    TenzzaDType dst_dt = TENZZA_DTYPE_I64;
    uint8_t dec_w = 0, dec_s = 0;
    if (!MapTypeOrFail(ce.return_type, dst_dt, dec_w, dec_s, "CASE")) return false;
    if (dst_dt == TENZZA_DTYPE_VARCHAR) out.produces_varchar = true;

    // Canonical DuckDB NULLIF(a, b): CASE WHEN (a = b) THEN [CAST(]NULL[)] ELSE a END.
    if (ce.case_checks.size() == 1 && ce.else_expr &&
        ce.case_checks[0].when_expr && ce.case_checks[0].then_expr &&
        ce.case_checks[0].when_expr->GetExpressionClass() == ExpressionClass::BOUND_COMPARISON &&
        IsNullConstExpr(*ce.case_checks[0].then_expr)) {
        const BoundComparisonExpression &cmp =
            ce.case_checks[0].when_expr->Cast<BoundComparisonExpression>();
        if (cmp.GetExpressionType() == ExpressionType::COMPARE_EQUAL &&
            cmp.left && cmp.right && ce.else_expr->Equals(*cmp.left)) {
            TenzzaDType ldt = dst_dt, rdt = dst_dt;
            uint8_t lw = 0, ls = 0, rw = 0, rs = 0;
            const bool l_ok = (cmp.left->return_type.id() == LogicalTypeId::SQLNULL) ||
                              (ExprProgramLowerer::TryMapLogicalTypeToDType(cmp.left->return_type, ldt, lw, ls) &&
                               ldt == dst_dt && cmp.left->return_type.id() == ce.return_type.id() &&
                               (ce.return_type.id() != LogicalTypeId::DECIMAL || ls == dec_s));
            const bool r_ok = (cmp.right->return_type.id() == LogicalTypeId::SQLNULL) ||
                              (ExprProgramLowerer::TryMapLogicalTypeToDType(cmp.right->return_type, rdt, rw, rs) &&
                               rdt == dst_dt && cmp.right->return_type.id() == ce.return_type.id() &&
                               (ce.return_type.id() != LogicalTypeId::DECIMAL || rs == dec_s));
            if (l_ok && r_ok) {
                uint8_t lreg = 0, rreg = 0;
                if (!LowerNodeOrTypedNull(*cmp.left, ce.return_type, lreg) ||
                    !LowerNodeOrTypedNull(*cmp.right, ce.return_type, rreg)) {
                    return false;
                }
                if (RegDType(lreg) != dst_dt || RegDType(rreg) != dst_dt) {
                    return Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_UNSUPPORTED),
                                "NULLIF operand dtype mismatch");
                }
                return EmitInstr(
                    MakeExprInstr(TENZZA_EOP_NULLIF, dst_dt, lreg, rreg, 0u, 0u, dec_w, 0LL, dec_s),
                    out_reg);
            }
        }
    }

    uint8_t cur_reg = 0;
    if (ce.else_expr) {
        if (!LowerNodeOrTypedNull(*ce.else_expr, ce.return_type, cur_reg)) return false;
        if (RegDType(cur_reg) != dst_dt) {
            return Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_UNSUPPORTED),
                        "CASE ELSE dtype mismatch");
        }
    } else {
        if (!EmitNullConst(ce.return_type, cur_reg)) return false;
    }
    for (size_t rev = ce.case_checks.size(); rev > 0; --rev) {
        const BoundCaseCheck &chk = ce.case_checks[rev - 1u];
        if (!chk.when_expr || !chk.then_expr) {
            return Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_UNSUPPORTED), "malformed CASE branch");
        }
        uint8_t cond_r = 0, then_r = 0;
        if (!LowerWhenCondition(*this, *chk.when_expr, cond_r) ||
            !LowerNodeOrTypedNull(*chk.then_expr, ce.return_type, then_r)) {
            return false;
        }
        if (RegDType(cond_r) != TENZZA_DTYPE_BOOL || RegDType(then_r) != dst_dt) {
            return Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_UNSUPPORTED),
                        "CASE branch dtype mismatch");
        }
        if (!EmitInstr(MakeExprInstr(TENZZA_EOP_CASE_WHEN, dst_dt, cond_r, then_r, cur_reg,
                                     0u, dec_w, 0LL, dec_s),
                       cur_reg)) {
            return false;
        }
    }
    out_reg = cur_reg;
    return true;
}

bool ExprLoweringBuilder::LowerOperator(const BoundOperatorExpression &op_expr, uint8_t &out_reg) {
    TenzzaDType dst_dt = TENZZA_DTYPE_BOOL;
    uint8_t dec_w = 0, dec_s = 0;
    if (!MapTypeOrFail(op_expr.return_type, dst_dt, dec_w, dec_s, "operator")) return false;
    if (dst_dt == TENZZA_DTYPE_VARCHAR) out.produces_varchar = true;

    const ExpressionType et = op_expr.GetExpressionType();
    if (et == ExpressionType::OPERATOR_NOT || et == ExpressionType::OPERATOR_IS_NULL ||
        et == ExpressionType::OPERATOR_IS_NOT_NULL) {
        if (op_expr.children.size() != 1 || !op_expr.children[0] || dst_dt != TENZZA_DTYPE_BOOL) {
            return Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_UNSUPPORTED), "unary op expects 1 child");
        }
        uint8_t sreg = 0;
        if (et == ExpressionType::OPERATOR_NOT) {
            if (!LowerNodeOrTypedNull(*op_expr.children[0], LogicalType::BOOLEAN, sreg)) return false;
            if (RegDType(sreg) != TENZZA_DTYPE_BOOL) {
                return Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_UNSUPPORTED),
                            "NOT operand must be BOOLEAN");
            }
        } else {
            if (!LowerNodeOrTypedNull(*op_expr.children[0], LogicalType::BIGINT, sreg)) return false;
        }
        const TenzzaExprOp eop = (et == ExpressionType::OPERATOR_NOT) ? TENZZA_EOP_NOT
                             : (et == ExpressionType::OPERATOR_IS_NULL) ? TENZZA_EOP_IS_NULL
                                                                        : TENZZA_EOP_IS_NOT_NULL;
        return EmitInstr(MakeExprInstr(eop, TENZZA_DTYPE_BOOL, sreg), out_reg);
    }
    if (et == ExpressionType::OPERATOR_COALESCE) {
        if (op_expr.children.empty()) {
            return Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_UNSUPPORTED), "empty COALESCE");
        }
        uint8_t cur_r = 0;
        if (!op_expr.children[0] ||
            !LowerNodeOrTypedNull(*op_expr.children[0], op_expr.return_type, cur_r)) {
            return false;
        }
        if (RegDType(cur_r) != dst_dt) {
            return Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_UNSUPPORTED),
                        "COALESCE child dtype mismatch");
        }
        for (size_t i = 1; i < op_expr.children.size(); ++i) {
            uint8_t rr = 0;
            if (!op_expr.children[i] ||
                !LowerNodeOrTypedNull(*op_expr.children[i], op_expr.return_type, rr)) {
                return false;
            }
            if (RegDType(rr) != dst_dt) {
                return Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_UNSUPPORTED),
                            "COALESCE child dtype mismatch");
            }
            if (!EmitInstr(MakeExprInstr(TENZZA_EOP_COALESCE, dst_dt, cur_r, rr, 0u, 0u,
                                         dec_w, 0LL, dec_s),
                           cur_r)) {
                return false;
            }
        }
        out_reg = cur_r;
        return true;
    }
    if (et == ExpressionType::OPERATOR_NULLIF && op_expr.children.size() == 2) {
        if (!op_expr.children[0] || !op_expr.children[1]) {
            return Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_UNSUPPORTED), "NULLIF missing child");
        }
        uint8_t lr = 0, rr = 0;
        if (!LowerNodeOrTypedNull(*op_expr.children[0], op_expr.return_type, lr) ||
            !LowerNodeOrTypedNull(*op_expr.children[1], op_expr.return_type, rr)) {
            return false;
        }
        if (RegDType(lr) != dst_dt || RegDType(rr) != dst_dt) {
            return Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_UNSUPPORTED),
                        "NULLIF child dtype mismatch");
        }
        return EmitInstr(
            MakeExprInstr(TENZZA_EOP_NULLIF, dst_dt, lr, rr, 0u, 0u, dec_w, 0LL, dec_s), out_reg);
    }
    // Lower small IN / NOT IN (<= 8 RHS items) directly into fused OR/AND comparisons
    // inside a single E3/E4 program, preserving exact SQL 3-valued NULL semantics.
    if ((et == ExpressionType::COMPARE_IN || et == ExpressionType::COMPARE_NOT_IN) &&
        op_expr.children.size() >= 2 && op_expr.children.size() <= 9) {
        const LogicalType &lhs_type = op_expr.children[0]->return_type;
        if (lhs_type.id() != LogicalTypeId::VARCHAR &&
            lhs_type.id() != LogicalTypeId::SQLNULL) {
            TenzzaDType lhs_dt = TENZZA_DTYPE_I64;
            uint8_t lw = 0, ls = 0;
            if (ExprProgramLowerer::TryMapLogicalTypeToDType(lhs_type, lhs_dt, lw, ls)) {
                bool all_compat = true;
                for (size_t i = 1; i < op_expr.children.size(); ++i) {
                    if (!op_expr.children[i]) {
                        all_compat = false;
                        break;
                    }
                    const LogicalType &rt = op_expr.children[i]->return_type;
                    if (rt.id() == LogicalTypeId::SQLNULL) {
                        continue;
                    }
                    if (rt.id() == LogicalTypeId::VARCHAR) {
                        all_compat = false;
                        break;
                    }
                    TenzzaDType rdt = TENZZA_DTYPE_I64;
                    uint8_t rw = 0, rs = 0;
                    if (!ExprProgramLowerer::TryMapLogicalTypeToDType(rt, rdt, rw, rs) ||
                        rdt != lhs_dt) {
                        all_compat = false;
                        break;
                    }
                    if (lhs_type.id() == LogicalTypeId::DECIMAL &&
                        (rt.id() != LogicalTypeId::DECIMAL || rs != ls)) {
                        all_compat = false;
                        break;
                    }
                }
                if (all_compat) {
                    uint8_t lhs_r = 0;
                    if (!LowerNode(*op_expr.children[0], lhs_r)) return false;
                    const bool is_not_in = (et == ExpressionType::COMPARE_NOT_IN);
                    const TenzzaExprOp cmp_op =
                        is_not_in ? TENZZA_EOP_NOT_EQUAL : TENZZA_EOP_EQUAL;
                    const TenzzaExprOp fold_op = is_not_in ? TENZZA_EOP_AND : TENZZA_EOP_OR;
                    uint8_t acc_r = 0;
                    uint8_t seen_cmps[8];
                    size_t num_seen_cmps = 0u;
                    for (size_t i = 1; i < op_expr.children.size(); ++i) {
                        uint8_t rhs_r = 0;
                        if (op_expr.children[i]->return_type.id() == LogicalTypeId::SQLNULL) {
                            if (!EmitNullConst(lhs_type, rhs_r)) return false;
                        } else {
                            if (!LowerNode(*op_expr.children[i], rhs_r)) return false;
                        }
                        uint8_t cmp_r = 0;
                        if (!EmitInstr(MakeExprInstr(cmp_op, TENZZA_DTYPE_BOOL, lhs_r, rhs_r), cmp_r)) {
                            return false;
                        }
                        bool dup = false;
                        for (size_t k = 0u; k < num_seen_cmps; ++k) {
                            if (seen_cmps[k] == cmp_r) { dup = true; break; }
                        }
                        if (dup) continue;
                        if (num_seen_cmps < 8u) seen_cmps[num_seen_cmps++] = cmp_r;
                        if (num_seen_cmps == 1u) {
                            acc_r = cmp_r;
                        } else {
                            if (!EmitInstr(MakeExprInstr(fold_op, TENZZA_DTYPE_BOOL, acc_r, cmp_r),
                                           acc_r)) {
                                return false;
                            }
                        }
                    }
                    out_reg = acc_r;
                    return true;
                }
            }
        }
    }
    return Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_UNSUPPORTED),
                "unsupported BoundOperatorExpression type");
}

bool ExprLoweringBuilder::LowerNode(const Expression &expr, uint8_t &out_reg) {
    switch (expr.GetExpressionClass()) {
    case ExpressionClass::BOUND_COLUMN_REF:
    case ExpressionClass::BOUND_REF: {
        uint8_t idx = 0;
        if (!FindOrAddInputColumn(expr, idx)) return false;
        const ExprInputColumn &info = out.inputs[idx];
        // Column-Load CSE: reuse already-emitted TENZZA_EOP_COLUMN SSA reg for this input col.
        for (uint16_t i = 0u; i < out.program.num_instructions; ++i) {
            const TenzzaExprInstr &ex = out.program.instructions[i];
            if (ex.opcode == TENZZA_EOP_COLUMN && ex.src0_reg == idx &&
                ex.result_type == static_cast<uint8_t>(info.tenzza_dtype) &&
                ex.aux_u8 == info.decimal_width && ex.imm_u64 == info.decimal_scale) {
                out_reg = static_cast<uint8_t>(i);
                return true;
            }
        }
        return EmitInstr(MakeExprInstr(TENZZA_EOP_COLUMN, info.tenzza_dtype, idx, 0u, 0u, 0u,
                                       info.decimal_width, 0LL, info.decimal_scale),
                         out_reg);
    }
    case ExpressionClass::BOUND_CONSTANT:
        return LowerConstant(expr.Cast<BoundConstantExpression>(), out_reg);
    case ExpressionClass::BOUND_FUNCTION: {
        const auto &fn = expr.Cast<BoundFunctionExpression>();
        // The numeric/UTF-8 instruction set cannot consume an arbitrary key
        // merely because it happens to share a storage width.
        const std::string flname = CanonicalFuncName(fn);
        for (auto &arg : fn.children) {
            if (!arg || !ResolveColumnType(arg->return_type).UsesKeyEncoding()) continue;
            if (flname == "normalized_interval" || flname == "timetz_byte_comparable" ||
                (arg->return_type.id() == LogicalTypeId::INTERVAL && arg->IsFoldable()))
                continue;
            return Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_UNSUPPORTED),
                        "function requires a typed argument");
        }
        // EPOCH_MS(TIMESTAMP|TIMESTAMP_TZ|DATE|TIME) -> BIGINT (+/-infinity -> NULL).
        if (flname == "epoch_ms" && fn.children.size() == 1u && fn.children[0] &&
            fn.return_type.id() == LogicalTypeId::BIGINT) {
            const LogicalTypeId sid = fn.children[0]->return_type.id();
            if (sid == LogicalTypeId::TIME) {
                uint8_t x = 0u, c1000 = 0u;
                if (!LowerNode(*fn.children[0], x) || !EmitConstI64(1000LL, c1000)) return false;
                return EmitInstr(MakeExprInstr(TENZZA_EOP_INT_DIV, TENZZA_DTYPE_I64, x, c1000),
                                 out_reg);
            }
            if (sid == LogicalTypeId::DATE) {
                const uint8_t ov_fl = static_cast<uint8_t>(TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW);
                uint8_t x = 0u, y = 0u, z = 0u, d64 = 0u, sd = 0u, cm = 0u;
                if (!LowerNode(*fn.children[0], x) ||
                    !EmitInstr(MakeExprInstr(TENZZA_EOP_EXTRACT_YEAR, TENZZA_DTYPE_I64, x, 0u, 0u,
                                             0u, static_cast<uint8_t>(TENZZA_DTYPE_I32)),
                               y) ||
                    !EmitInstr(MakeExprInstr(TENZZA_EOP_BIT_XOR, TENZZA_DTYPE_I64, y, y), z) ||
                    !EmitInstr(MakeExprInstr(TENZZA_EOP_CAST, TENZZA_DTYPE_I64, x, 0u, 0u, 0u,
                                             static_cast<uint8_t>(TENZZA_DTYPE_I32)),
                               d64) ||
                    !EmitInstr(MakeExprInstr(TENZZA_EOP_ADD, TENZZA_DTYPE_I64, d64, z), sd) ||
                    !EmitConstI64(86400000LL, cm)) {
                    return false;
                }
                out.has_checked_overflow = true;
                return EmitInstr(
                    MakeExprInstr(TENZZA_EOP_MULTIPLY, TENZZA_DTYPE_I64, sd, cm, 0u, ov_fl),
                    out_reg);
            }
            if (sid == LogicalTypeId::TIMESTAMP || sid == LogicalTypeId::TIMESTAMP_TZ) {
                const int64_t kPosInf = std::numeric_limits<int64_t>::max();
                const int64_t kNegInf = -std::numeric_limits<int64_t>::max();
                uint8_t x = 0u, cp = 0u, cn = 0u, n64 = 0u, ep = 0u, en = 0u, inf = 0u;
                uint8_t fx = 0u, c1000 = 0u;
                if (!LowerNode(*fn.children[0], x) || !EmitConstI64(kPosInf, cp) ||
                    !EmitConstI64(kNegInf, cn) || !EmitNullConst(LogicalType::BIGINT, n64) ||
                    !EmitInstr(MakeExprInstr(TENZZA_EOP_EQUAL, TENZZA_DTYPE_BOOL, x, cp), ep) ||
                    !EmitInstr(MakeExprInstr(TENZZA_EOP_EQUAL, TENZZA_DTYPE_BOOL, x, cn), en) ||
                    !EmitInstr(MakeExprInstr(TENZZA_EOP_OR, TENZZA_DTYPE_BOOL, ep, en), inf) ||
                    !EmitInstr(MakeExprInstr(TENZZA_EOP_CASE_WHEN, TENZZA_DTYPE_I64, inf, n64, x),
                               fx) ||
                    !EmitConstI64(1000LL, c1000)) {
                    return false;
                }
                return EmitInstr(MakeExprInstr(TENZZA_EOP_INT_DIV, TENZZA_DTYPE_I64, fx, c1000),
                                 out_reg);
            }
        }
        // DEGREES / RADIANS (DOUBLE -> DOUBLE) fused directly into VM bytecode.
        if ((flname == "degrees" || flname == "radians") && fn.children.size() == 1u &&
            fn.children[0] && fn.children[0]->return_type.id() == LogicalTypeId::DOUBLE &&
            fn.return_type.id() == LogicalTypeId::DOUBLE) {
            static const double kPi = 3.14159265358979323846;
            const double factor = (flname == "degrees") ? (180.0 / kPi) : (kPi / 180.0);
            uint8_t x = 0u, fc = 0u;
            if (!LowerNode(*fn.children[0], x) || !EmitConstF64(factor, fc)) return false;
            return EmitInstr(MakeExprInstr(TENZZA_EOP_MULTIPLY, TENZZA_DTYPE_F64, x, fc), out_reg);
        }
        // ISNAN / ISINF / ISFINITE fused directly into VM bytecode (DuckDB total-order float /
        // +/-max temporal infinity semantics, preserving SQL NULL).
        if ((flname == "isnan" || flname == "isinf" || flname == "isfinite") &&
            fn.children.size() == 1u && fn.children[0] &&
            fn.return_type.id() == LogicalTypeId::BOOLEAN) {
            const LogicalTypeId sid = fn.children[0]->return_type.id();
            if (sid == LogicalTypeId::FLOAT || sid == LogicalTypeId::DOUBLE) {
                const bool is_f32 = (sid == LogicalTypeId::FLOAT);
                auto emit_flt_c = [&](double d, uint8_t &reg_out) -> bool {
                    if (!is_f32) return EmitConstF64(d, reg_out);
                    const float f = static_cast<float>(d);
                    uint32_t u32 = 0u;
                    std::memcpy(&u32, &f, sizeof(u32));
                    return EmitInstr(
                        MakeExprInstr(TENZZA_EOP_CONSTANT, TENZZA_DTYPE_F32, 0u, 0u, 0u, 0u, 0u,
                                      static_cast<int64_t>(static_cast<uint64_t>(u32)), 0ULL),
                        reg_out);
                };
                uint8_t x = 0u;
                if (!LowerNode(*fn.children[0], x)) return false;
                if (flname == "isnan") {
                    uint8_t cnan = 0u;
                    if (!emit_flt_c(std::numeric_limits<double>::quiet_NaN(), cnan)) return false;
                    return EmitInstr(MakeExprInstr(TENZZA_EOP_EQUAL, TENZZA_DTYPE_BOOL, x, cnan),
                                     out_reg);
                }
                uint8_t cpinf = 0u, cninf = 0u, c1 = 0u, c2 = 0u;
                if (!emit_flt_c(std::numeric_limits<double>::infinity(), cpinf) ||
                    !emit_flt_c(-std::numeric_limits<double>::infinity(), cninf)) {
                    return false;
                }
                if (flname == "isinf") {
                    if (!EmitInstr(MakeExprInstr(TENZZA_EOP_EQUAL, TENZZA_DTYPE_BOOL, x, cpinf),
                                   c1) ||
                        !EmitInstr(MakeExprInstr(TENZZA_EOP_EQUAL, TENZZA_DTYPE_BOOL, x, cninf),
                                   c2)) {
                        return false;
                    }
                    return EmitInstr(MakeExprInstr(TENZZA_EOP_OR, TENZZA_DTYPE_BOOL, c1, c2),
                                     out_reg);
                }
                if (!EmitInstr(MakeExprInstr(TENZZA_EOP_GREATER_THAN, TENZZA_DTYPE_BOOL, x, cninf),
                               c1) ||
                    !EmitInstr(MakeExprInstr(TENZZA_EOP_LESS_THAN, TENZZA_DTYPE_BOOL, x, cpinf),
                               c2)) {
                    return false;
                }
                return EmitInstr(MakeExprInstr(TENZZA_EOP_AND, TENZZA_DTYPE_BOOL, c1, c2), out_reg);
            }
            if (flname != "isnan" &&
                (sid == LogicalTypeId::DATE || sid == LogicalTypeId::TIMESTAMP ||
                 sid == LogicalTypeId::TIMESTAMP_TZ)) {
                uint8_t x = 0u, cp = 0u, cn = 0u, ep = 0u, en = 0u, is_inf_r = 0u;
                if (!LowerNode(*fn.children[0], x)) return false;
                if (sid == LogicalTypeId::DATE) {
                    const int32_t mx = std::numeric_limits<int32_t>::max();
                    if (!EmitConstI32(mx, cp) || !EmitConstI32(-mx, cn)) return false;
                } else {
                    const int64_t mx = std::numeric_limits<int64_t>::max();
                    if (!EmitConstI64(mx, cp) || !EmitConstI64(-mx, cn)) return false;
                }
                if (!EmitInstr(MakeExprInstr(TENZZA_EOP_EQUAL, TENZZA_DTYPE_BOOL, x, cp), ep) ||
                    !EmitInstr(MakeExprInstr(TENZZA_EOP_EQUAL, TENZZA_DTYPE_BOOL, x, cn), en) ||
                    !EmitInstr(MakeExprInstr(TENZZA_EOP_OR, TENZZA_DTYPE_BOOL, ep, en), is_inf_r)) {
                    return false;
                }
                if (flname == "isinf") {
                    out_reg = is_inf_r;
                    return true;
                }
                return EmitInstr(MakeExprInstr(TENZZA_EOP_NOT, TENZZA_DTYPE_BOOL, is_inf_r),
                                 out_reg);
            }
        }
        return LowerFunction(fn, out_reg);
    }
    case ExpressionClass::BOUND_COMPARISON: {
        const BoundComparisonExpression &cmp = expr.Cast<BoundComparisonExpression>();
        const ExpressionType cet = cmp.GetExpressionType();
        if (cet == ExpressionType::COMPARE_DISTINCT_FROM ||
            cet == ExpressionType::COMPARE_NOT_DISTINCT_FROM) {
            return LowerDistinctOrBoolTest(cmp, out_reg);
        }
        TenzzaExprOp eop = TENZZA_EOP_EQUAL;
        TenzzaStringOpKind sop = TENZZA_STR_OP_EQ;
        if (!TryMapCmpOp(cet, eop, sop)) {
            return Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_UNSUPPORTED), "unsupported compare");
        }
        if (!cmp.left || !cmp.right) {
            return Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_UNSUPPORTED), "malformed comparison");
        }
        if (cmp.left->return_type.id() == LogicalTypeId::VARCHAR ||
            cmp.right->return_type.id() == LogicalTypeId::VARCHAR) {
            return LowerStringComparison(cmp, sop, out_reg);
        }
        const bool l_null = (cmp.left->return_type.id() == LogicalTypeId::SQLNULL);
        const bool r_null = (cmp.right->return_type.id() == LogicalTypeId::SQLNULL);
        if (l_null && r_null) {
            return EmitNullConst(LogicalType::BOOLEAN, out_reg);
        }
        if (!l_null && !r_null &&
            (cmp.left->return_type.id() != cmp.right->return_type.id() ||
             (cmp.left->return_type.id() == LogicalTypeId::DECIMAL &&
              DecimalType::GetScale(cmp.left->return_type) !=
                  DecimalType::GetScale(cmp.right->return_type)))) {
            return Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_UNSUPPORTED),
                        "comparison operand logical type mismatch");
        }
        const LogicalType &eff_t = l_null ? cmp.right->return_type : cmp.left->return_type;
        uint8_t lr = 0, rr = 0;
        if (!LowerNodeOrTypedNull(*cmp.left, eff_t, lr) ||
            !LowerNodeOrTypedNull(*cmp.right, eff_t, rr)) {
            return false;
        }
        if (RegDType(lr) != RegDType(rr)) {
            return Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_UNSUPPORTED),
                        "comparison operand dtype mismatch");
        }
        return EmitInstr(MakeExprInstr(eop, TENZZA_DTYPE_BOOL, lr, rr), out_reg);
    }
    case ExpressionClass::BOUND_BETWEEN: {
        const BoundBetweenExpression &b = expr.Cast<BoundBetweenExpression>();
        if (!b.input || !b.lower || !b.upper) {
            return Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_UNSUPPORTED), "malformed BETWEEN");
        }
        if (b.input->return_type.id() == LogicalTypeId::SQLNULL) {
            return EmitNullConst(LogicalType::BOOLEAN, out_reg);
        }
        const LogicalType &it = b.input->return_type;
        if ((b.lower->return_type.id() != LogicalTypeId::SQLNULL &&
             (b.lower->return_type.id() != it.id() ||
              (it.id() == LogicalTypeId::DECIMAL &&
               DecimalType::GetScale(b.lower->return_type) != DecimalType::GetScale(it)))) ||
            (b.upper->return_type.id() != LogicalTypeId::SQLNULL &&
             (b.upper->return_type.id() != it.id() ||
              (it.id() == LogicalTypeId::DECIMAL &&
               DecimalType::GetScale(b.upper->return_type) != DecimalType::GetScale(it))))) {
            return Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_UNSUPPORTED),
                        "BETWEEN operand logical type mismatch");
        }
        uint8_t ir = 0, lor = 0, hir = 0, c1 = 0, c2 = 0;
        if (!LowerNode(*b.input, ir) ||
            !LowerNodeOrTypedNull(*b.lower, it, lor) ||
            !LowerNodeOrTypedNull(*b.upper, it, hir)) {
            return false;
        }
        if (RegDType(ir) != RegDType(lor) || RegDType(ir) != RegDType(hir)) {
            return Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_UNSUPPORTED),
                        "BETWEEN operand dtype mismatch");
        }
        const TenzzaExprOp lo_op = b.lower_inclusive ? TENZZA_EOP_GREATER_THAN_OR_EQUAL : TENZZA_EOP_GREATER_THAN;
        const TenzzaExprOp hi_op = b.upper_inclusive ? TENZZA_EOP_LESS_THAN_OR_EQUAL : TENZZA_EOP_LESS_THAN;
        if (!EmitInstr(MakeExprInstr(lo_op, TENZZA_DTYPE_BOOL, ir, lor), c1) ||
            !EmitInstr(MakeExprInstr(hi_op, TENZZA_DTYPE_BOOL, ir, hir), c2)) {
            return false;
        }
        return EmitInstr(MakeExprInstr(TENZZA_EOP_AND, TENZZA_DTYPE_BOOL, c1, c2), out_reg);
    }
    case ExpressionClass::BOUND_CONJUNCTION: {
        if ((opts.site == ExprLoweringSite::WHERE_FILTER || opts.site == ExprLoweringSite::HAVING_FILTER) &&
            condition_policy::NeedsActiveRows(expr))
            return Fail(TENZZA_EXPR_ERR_UNSUPPORTED, "conjunction requires selected rows");
        const BoundConjunctionExpression &conj = expr.Cast<BoundConjunctionExpression>();
        if (conj.children.empty()) {
            return Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_UNSUPPORTED), "empty conjunction");
        }
        const TenzzaExprOp op = (conj.GetExpressionType() == ExpressionType::CONJUNCTION_AND)
                                  ? TENZZA_EOP_AND : TENZZA_EOP_OR;
        uint8_t cur_r = 0;
        if (!conj.children[0] ||
            !LowerNodeOrTypedNull(*conj.children[0], LogicalType::BOOLEAN, cur_r)) {
            return false;
        }
        if (RegDType(cur_r) != TENZZA_DTYPE_BOOL) {
            return Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_UNSUPPORTED),
                        "conjunction operand must be BOOLEAN");
        }
        for (size_t i = 1; i < conj.children.size(); ++i) {
            uint8_t rr = 0;
            if (!conj.children[i] ||
                !LowerNodeOrTypedNull(*conj.children[i], LogicalType::BOOLEAN, rr)) {
                return false;
            }
            if (RegDType(rr) != TENZZA_DTYPE_BOOL) {
                return Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_UNSUPPORTED),
                            "conjunction operand must be BOOLEAN");
            }
            if (!EmitInstr(MakeExprInstr(op, TENZZA_DTYPE_BOOL, cur_r, rr), cur_r)) return false;
        }
        out_reg = cur_r;
        return true;
    }
    case ExpressionClass::BOUND_OPERATOR:
        return LowerOperator(expr.Cast<BoundOperatorExpression>(), out_reg);
    case ExpressionClass::BOUND_CASE:
        return LowerCase(expr.Cast<BoundCaseExpression>(), out_reg);
    case ExpressionClass::BOUND_CAST:
        return LowerCast(expr.Cast<BoundCastExpression>(), out_reg);
    default:
        return Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_UNSUPPORTED),
                    "unsupported DuckDB expression class");
    }
}

void ExprLoweringBuilder::FinalizeProgram(uint8_t root_ssa, const LogicalType &root_type) {
    const uint16_t n = out.program.num_instructions;
    uint16_t last_use[TENZZA_EXPR_MAX_INSTRUCTIONS];
    for (uint16_t i = 0; i < n; ++i) last_use[i] = i;
    for (uint16_t i = 0; i < n; ++i) {
        const TenzzaExprInstr &ins = out.program.instructions[i];
        const int arity = GetRegArity(ins);
        if (arity >= 1 && ins.src0_reg < n) last_use[ins.src0_reg] = i;
        if (arity >= 2 && ins.src1_reg < n) last_use[ins.src1_reg] = i;
        if (arity >= 3 && ins.src2_reg < n) last_use[ins.src2_reg] = i;
    }
    if (root_ssa < n) last_use[root_ssa] = n;

    uint8_t ssa_to_phys[TENZZA_EXPR_MAX_INSTRUCTIONS];
    std::memset(ssa_to_phys, 0, sizeof(ssa_to_phys));
    uint64_t live_mask = 0ULL;
    uint8_t max_live = 0u;
    for (uint16_t i = 0; i < n; ++i) {
        TenzzaExprInstr &ins = out.program.instructions[i];
        const int arity = GetRegArity(ins);
        const uint8_t orig[3] = {ins.src0_reg, ins.src1_reg, ins.src2_reg};
        uint8_t phys = 0u;
        while (phys < 64u && ((live_mask >> phys) & 1ULL) != 0ULL) ++phys;
        if (phys >= 64u) phys = static_cast<uint8_t>(i & 63u);
        ssa_to_phys[i] = phys;
        live_mask |= (1ULL << phys);
        if (static_cast<uint8_t>(phys + 1u) > max_live) max_live = static_cast<uint8_t>(phys + 1u);
        if (arity >= 1) ins.src0_reg = ssa_to_phys[orig[0]];
        if (arity >= 2) ins.src1_reg = ssa_to_phys[orig[1]];
        if (arity >= 3) ins.src2_reg = ssa_to_phys[orig[2]];
        ins.dst_reg = phys;
        for (int r = 0; r < arity; ++r) {
            if (orig[r] < n && last_use[orig[r]] == i) {
                live_mask &= ~(1ULL << ssa_to_phys[orig[r]]);
            }
        }
    }

    TenzzaDType out_dt = TENZZA_DTYPE_I64;
    uint8_t dw = 0, ds = 0;
    if (!ExprProgramLowerer::TryMapLogicalTypeToDType(root_type, out_dt, dw, ds)) {
        Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_UNSUPPORTED),
             "unsupported root output type: " + root_type.ToString());
        return;
    }
    if (out_dt == TENZZA_DTYPE_VARCHAR) out.produces_varchar = true;
    if (out_dt == TENZZA_DTYPE_I128) out.uses_int128 = true;

    out.program.output_reg = (root_ssa < n) ? ssa_to_phys[root_ssa] : 0u;
    out.program.output_dtype = static_cast<uint8_t>(out_dt);
    out.program.num_inputs = static_cast<uint8_t>(out.inputs.size());
    out.program.max_live_regs = max_live;
    out.program.collation_is_non_binary = 0u;
    out.program.flags =
        (out.uses_int128 ? static_cast<uint32_t>(TENZZA_EXPR_PROG_FLAG_USES_INT128) : 0u) |
        (out.produces_varchar ? static_cast<uint32_t>(TENZZA_EXPR_PROG_FLAG_PRODUCES_VARCHAR)
                              : 0u);

    std::string contract_err;
    if (!VerifyFinalizedProgramContract(contract_err)) {
        Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_UNSUPPORTED),
             "post-lowering bytecode contract check failed: " + contract_err);
        return;
    }

    ClassifyProgramShape();
    out.recommended_expr_variant = ExprProgramLowerer::RecommendExprVariant(
        out.program, opts, out.is_pure_affine, out.matches_aot_template);
    out.recommended_string_variant =
        out.string_ops.empty() ? TENZZA_STR_VARIANT_AUTO : out.string_ops[0].recommended_variant;
    for (size_t i = 0; i < out.string_ops.size(); ++i) out.string_ops[i].SyncPointers();
    out.ok = true;
    out.fail_code = static_cast<int32_t>(TENZZA_EXPR_OK);
    out.error.clear();
}

bool ExprLoweringBuilder::VerifyFinalizedProgramContract(std::string &reason) const {
    const TenzzaExprProgramDesc &prog = out.program;
    if (prog.num_instructions == 0u || prog.num_instructions > TENZZA_EXPR_MAX_INSTRUCTIONS) {
        reason = "invalid instruction count";
        return false;
    }
    if (prog.output_reg >= 64u || !IsValidDTypeHost(prog.output_dtype)) {
        reason = "invalid output register or dtype";
        return false;
    }
    if (prog.num_inputs != out.inputs.size() || prog.max_live_regs > 64u) {
        reason = "invalid input count or live register count";
        return false;
    }
    if (prog.num_string_lits > TENZZA_EXPR_MAX_CONST_STRINGS ||
        prog.string_pool_bytes > TENZZA_EXPR_CONST_STRING_POOL_BYTES) {
        reason = "constant string pool out of bounds";
        return false;
    }

    uint8_t reg_def[64];
    uint8_t reg_dtype[64];
    std::memset(reg_def, 0, sizeof(reg_def));
    std::memset(reg_dtype, 0, sizeof(reg_dtype));
    const uint8_t kUnused = 0xFFu;

    for (uint16_t pc = 0u; pc < prog.num_instructions; ++pc) {
        const TenzzaExprInstr &ins = prog.instructions[pc];
        if (ins.dst_reg >= 64u || !IsValidDTypeHost(ins.result_type)) {
            reason = "instruction dst_reg or result_type invalid";
            return false;
        }
        const bool has0 = (ins.src0_reg < 64u && reg_def[ins.src0_reg] != 0u);
        const bool has1 = (ins.src1_reg < 64u && reg_def[ins.src1_reg] != 0u);
        const bool has2 = (ins.src2_reg < 64u && reg_def[ins.src2_reg] != 0u);
        const uint8_t d0 = has0 ? reg_dtype[ins.src0_reg] : 0xFFu;
        const uint8_t d1 = has1 ? reg_dtype[ins.src1_reg] : 0xFFu;
        const uint8_t d2 = has2 ? reg_dtype[ins.src2_reg] : 0xFFu;

        switch (static_cast<TenzzaExprOp>(ins.opcode)) {
        case TENZZA_EOP_COLUMN:
            if (ins.src0_reg >= out.inputs.size() ||
                static_cast<uint8_t>(out.inputs[ins.src0_reg].tenzza_dtype) != ins.result_type) {
                reason = "COLUMN input index or dtype mismatch";
                return false;
            }
            break;
        case TENZZA_EOP_CONSTANT:
            if (ins.result_type == TENZZA_DTYPE_VARCHAR &&
                (ins.flags & TENZZA_EXPR_INSTR_FLAG_CONST_NULL) == 0u &&
                ins.src0_reg >= prog.num_string_lits) {
                reason = "CONSTANT VARCHAR string literal out of range";
                return false;
            }
            break;
        case TENZZA_EOP_REFERENCE:
            if (!has0 || d0 != ins.result_type) {
                reason = "REFERENCE register/dtype mismatch";
                return false;
            }
            break;
        case TENZZA_EOP_ADD:
        case TENZZA_EOP_SUBTRACT:
        case TENZZA_EOP_MULTIPLY:
            if (!has0 || !has1 || d0 != ins.result_type || d1 != ins.result_type ||
                (!IsNumeric64DTypeHost(ins.result_type) && ins.result_type != TENZZA_DTYPE_I128)) {
                reason = "ADD/SUB/MUL operand dtype mismatch";
                return false;
            }
            break;
        case TENZZA_EOP_DIVIDE:
            if (!has0 || !has1 || !IsNumeric64DTypeHost(d0) || !IsNumeric64DTypeHost(d1) ||
                !IsNumeric64DTypeHost(ins.result_type)) {
                reason = "DIVIDE operand dtype mismatch";
                return false;
            }
            break;
        case TENZZA_EOP_INT_DIV:
        case TENZZA_EOP_MOD:
            if (!has0 || !has1 || d0 != ins.result_type || d1 != ins.result_type ||
                (!IsIntegerDTypeHost(ins.result_type) &&
                 !(ins.opcode == TENZZA_EOP_MOD && IsFloatDTypeHost(ins.result_type)))) {
                reason = "INT_DIV/MOD operand dtype mismatch";
                return false;
            }
            break;
        case TENZZA_EOP_DECIMAL_ADD:
        case TENZZA_EOP_DECIMAL_SUBTRACT:
        case TENZZA_EOP_DECIMAL_MULTIPLY:
        case TENZZA_EOP_DECIMAL_DIV:
            if (!has0 || !has1 || d0 != ins.result_type || d1 != ins.result_type ||
                !((ins.result_type == TENZZA_DTYPE_I32 && ins.aux_u8 <= 9u) ||
                  (ins.result_type == TENZZA_DTYPE_I64 && ins.aux_u8 <= 18u) ||
                  (ins.result_type == TENZZA_DTYPE_I128 && ins.aux_u8 <= 38u))) {
                reason = "DECIMAL op operand/width contract mismatch";
                return false;
            }
            break;
        case TENZZA_EOP_DECIMAL128_ADD:
        case TENZZA_EOP_DECIMAL128_SUB:
        case TENZZA_EOP_DECIMAL128_MUL:
        case TENZZA_EOP_DECIMAL128_DIV:
            if (!has0 || !has1 || ins.result_type != TENZZA_DTYPE_I128 || ins.aux_u8 > 38u ||
                (d0 != TENZZA_DTYPE_I128 && d0 != TENZZA_DTYPE_I64) ||
                (d1 != TENZZA_DTYPE_I128 && d1 != TENZZA_DTYPE_I64)) {
                reason = "DECIMAL128 op operand/width contract mismatch";
                return false;
            }
            break;
        case TENZZA_EOP_NEG:
        case TENZZA_EOP_ABS:
            if (!has0 || d0 != ins.result_type ||
                (!IsNumeric64DTypeHost(ins.result_type) && ins.result_type != TENZZA_DTYPE_I128) ||
                (ins.opcode == TENZZA_EOP_NEG && IsUnsignedIntDTypeHost(ins.result_type))) {
                reason = "NEG/ABS operand dtype mismatch";
                return false;
            }
            break;
        case TENZZA_EOP_EQUAL:
        case TENZZA_EOP_NOT_EQUAL:
        case TENZZA_EOP_LESS_THAN:
        case TENZZA_EOP_LESS_THAN_OR_EQUAL:
        case TENZZA_EOP_GREATER_THAN:
        case TENZZA_EOP_GREATER_THAN_OR_EQUAL:
        case TENZZA_EOP_IS_DISTINCT_FROM:
        case TENZZA_EOP_IS_NOT_DISTINCT_FROM:
            if (!has0 || !has1 || ins.result_type != TENZZA_DTYPE_BOOL || d0 != d1) {
                reason = "comparison operand dtype mismatch";
                return false;
            }
            break;
        case TENZZA_EOP_AND:
        case TENZZA_EOP_OR:
            if (!has0 || !has1 || ins.result_type != TENZZA_DTYPE_BOOL ||
                d0 != TENZZA_DTYPE_BOOL || d1 != TENZZA_DTYPE_BOOL) {
                reason = "AND/OR operand dtype mismatch";
                return false;
            }
            break;
        case TENZZA_EOP_NOT:
        case TENZZA_EOP_IS_TRUE:
        case TENZZA_EOP_IS_FALSE:
        case TENZZA_EOP_IS_NOT_TRUE:
        case TENZZA_EOP_IS_NOT_FALSE:
            if (!has0 || ins.result_type != TENZZA_DTYPE_BOOL || d0 != TENZZA_DTYPE_BOOL) {
                reason = "unary boolean op dtype mismatch";
                return false;
            }
            break;
        case TENZZA_EOP_IS_NULL:
        case TENZZA_EOP_IS_NOT_NULL:
            if (!has0 || ins.result_type != TENZZA_DTYPE_BOOL) {
                reason = "IS_[NOT_]NULL operand invalid";
                return false;
            }
            break;
        case TENZZA_EOP_CAST:
        case TENZZA_EOP_TRY_CAST:
            if (!has0 || d0 == TENZZA_DTYPE_VARCHAR || ins.result_type == TENZZA_DTYPE_VARCHAR) {
                reason = "CAST/TRY_CAST operand invalid";
                return false;
            }
            if ((ins.flags & expr_cast::kLogicalCast) != 0u &&
                !ValidLogicalCastSpecHost(ins.imm_u64, d0, ins.result_type)) {
                reason = "CAST/TRY_CAST logical cast spec invalid";
                return false;
            }
            if (ins.opcode == TENZZA_EOP_TRY_CAST) {
                if (ins.aux_u8 == 1u && (d0 != TENZZA_DTYPE_I32 || ins.result_type != TENZZA_DTYPE_I64)) {
                    reason = "TRY_CAST aux=1 dtype mismatch";
                    return false;
                }
                if (ins.aux_u8 == 2u && (d0 != TENZZA_DTYPE_I64 || ins.result_type != TENZZA_DTYPE_I32)) {
                    reason = "TRY_CAST aux=2 dtype mismatch";
                    return false;
                }
                if (ins.aux_u8 > 2u ||
                    ((d0 == TENZZA_DTYPE_I128 || ins.result_type == TENZZA_DTYPE_I128) &&
                     ins.aux_u8 != 0u)) {
                    reason = "TRY_CAST aux contract mismatch";
                    return false;
                }
            }
            break;
        case TENZZA_EOP_CASE_WHEN:
            if (!has0 || !has1 || !has2 || d0 != TENZZA_DTYPE_BOOL ||
                d1 != ins.result_type || d2 != ins.result_type) {
                reason = "CASE_WHEN operand dtype mismatch";
                return false;
            }
            break;
        case TENZZA_EOP_COALESCE:
        case TENZZA_EOP_NULLIF:
        case TENZZA_EOP_GREATEST:
        case TENZZA_EOP_LEAST:
            if (!has0 || !has1 || d0 != ins.result_type || d1 != ins.result_type) {
                reason = "COALESCE/NULLIF/GREATEST/LEAST operand dtype mismatch";
                return false;
            }
            break;
        case TENZZA_EOP_DATE_TRUNC_SECOND:
        case TENZZA_EOP_DATE_TRUNC_MINUTE:
        case TENZZA_EOP_DATE_TRUNC_HOUR:
            if (!has0 || (d0 != TENZZA_DTYPE_I32 && d0 != TENZZA_DTYPE_I64) ||
                ins.result_type != TENZZA_DTYPE_I64) {
                reason = "DATE_TRUNC_SUBDAY operand dtype mismatch";
                return false;
            }
            break;
        case TENZZA_EOP_DATE_TRUNC_DAY:
        case TENZZA_EOP_DATE_TRUNC_WEEK:
        case TENZZA_EOP_DATE_TRUNC_MONTH:
        case TENZZA_EOP_DATE_TRUNC_QUARTER:
        case TENZZA_EOP_DATE_TRUNC_YEAR:
        case TENZZA_EOP_TIMESTAMP_TO_DATE:
        case TENZZA_EOP_EXTRACT_YEAR:
        case TENZZA_EOP_EXTRACT_MINUTE:
        case TENZZA_EOP_EXTRACT_SECOND:
        case TENZZA_EOP_EXTRACT_HOUR:
        case TENZZA_EOP_EXTRACT_DAY:
        case TENZZA_EOP_EXTRACT_MONTH:
        case TENZZA_EOP_EXTRACT_QUARTER:
        case TENZZA_EOP_EXTRACT_DOW:
        case TENZZA_EOP_EXTRACT_DOY:
        case TENZZA_EOP_EXTRACT_WEEK:
            if (!has0 || (d0 != TENZZA_DTYPE_I32 && d0 != TENZZA_DTYPE_I64) ||
                (ins.result_type != TENZZA_DTYPE_I32 && ins.result_type != TENZZA_DTYPE_I64)) {
                reason = "temporal extract/trunc operand dtype mismatch";
                return false;
            }
            break;
        case TENZZA_EOP_EXTRACT_EPOCH:
            if (!has0 || (d0 != TENZZA_DTYPE_I32 && d0 != TENZZA_DTYPE_I64) ||
                (ins.result_type != TENZZA_DTYPE_F64 && ins.result_type != TENZZA_DTYPE_F32)) {
                reason = "EXTRACT_EPOCH operand dtype mismatch";
                return false;
            }
            break;
        case TENZZA_EOP_STRING_PRED_REF:
            if (ins.src0_reg >= out.string_ops.size() ||
                (ins.result_type != TENZZA_DTYPE_BOOL && ins.result_type != TENZZA_DTYPE_I64 &&
                 ins.result_type != TENZZA_DTYPE_VARCHAR)) {
                reason = "STRING_PRED_REF index or dtype invalid";
                return false;
            }
            break;
        case TENZZA_EOP_STRING_SLICE_LIT:
            if (ins.result_type != TENZZA_DTYPE_VARCHAR ||
                ((ins.flags & TENZZA_EXPR_INSTR_FLAG_CONST_NULL) == 0u &&
                 ins.src0_reg >= prog.num_string_lits)) {
                reason = "STRING_SLICE_LIT literal index invalid";
                return false;
            }
            break;
        case TENZZA_EOP_STRING_SUBSTR:
            if (!has0 || d0 != TENZZA_DTYPE_VARCHAR || ins.result_type != TENZZA_DTYPE_VARCHAR) {
                reason = "STRING_SUBSTR operand dtype mismatch";
                return false;
            }
            break;
        case TENZZA_EOP_FLOOR:
        case TENZZA_EOP_CEIL:
        case TENZZA_EOP_TRUNC:
            if (!has0 || d0 != ins.result_type || !IsNumeric64DTypeHost(ins.result_type)) {
                reason = "FLOOR/CEIL/TRUNC operand dtype mismatch";
                return false;
            }
            break;
        case TENZZA_EOP_ROUND:
            if (!has0 || d0 != ins.result_type || !IsNumeric64DTypeHost(ins.result_type) ||
                (ins.src1_reg != kUnused && (!has1 || !IsIntegerDTypeHost(d1)))) {
                reason = "ROUND operand dtype mismatch";
                return false;
            }
            break;
        case TENZZA_EOP_SIGN:
            if (!has0 || !IsNumeric64DTypeHost(d0) ||
                (ins.result_type != TENZZA_DTYPE_I8 && ins.result_type != TENZZA_DTYPE_I32 &&
                 ins.result_type != TENZZA_DTYPE_I64)) {
                reason = "SIGN operand dtype mismatch";
                return false;
            }
            break;
        case TENZZA_EOP_SQRT:
        case TENZZA_EOP_LN:
        case TENZZA_EOP_LOG10:
        case TENZZA_EOP_EXP:
            if (!has0 || d0 != ins.result_type || !IsFloatDTypeHost(ins.result_type)) {
                reason = "float unary math operand dtype mismatch";
                return false;
            }
            break;
        case TENZZA_EOP_POW:
            if (!has0 || !has1 || d0 != ins.result_type || d1 != ins.result_type ||
                !IsFloatDTypeHost(ins.result_type)) {
                reason = "POW operand dtype mismatch";
                return false;
            }
            break;
        case TENZZA_EOP_BIT_AND:
        case TENZZA_EOP_BIT_OR:
        case TENZZA_EOP_BIT_XOR:
        case TENZZA_EOP_BIT_SHL:
        case TENZZA_EOP_BIT_SHR:
            if (!has0 || !has1 || d0 != ins.result_type || d1 != ins.result_type ||
                !IsIntegerDTypeHost(ins.result_type)) {
                reason = "bitwise binary operand dtype mismatch";
                return false;
            }
            break;
        case TENZZA_EOP_BIT_NOT:
            if (!has0 || d0 != ins.result_type || !IsIntegerDTypeHost(ins.result_type)) {
                reason = "BIT_NOT operand dtype mismatch";
                return false;
            }
            break;
        case TENZZA_EOP_EPOCH_MS:
            if (!has0 || !IsIntegerDTypeHost(d0) || ins.result_type != TENZZA_DTYPE_I64) {
                reason = "EPOCH_MS operand dtype mismatch";
                return false;
            }
            break;
        case TENZZA_EOP_MAKE_DATE:
            if (!has0 || !has1 || !has2 || !IsIntegerDTypeHost(d0) || !IsIntegerDTypeHost(d1) ||
                !IsIntegerDTypeHost(d2) ||
                (ins.result_type != TENZZA_DTYPE_I32 && ins.result_type != TENZZA_DTYPE_I64)) {
                reason = "MAKE_DATE operand dtype mismatch";
                return false;
            }
            break;
        case TENZZA_EOP_ADD_MONTHS_INTERVAL:
            if (!has0 || (d0 != TENZZA_DTYPE_I32 && d0 != TENZZA_DTYPE_I64) ||
                (ins.result_type != TENZZA_DTYPE_I32 && ins.result_type != TENZZA_DTYPE_I64) ||
                (ins.src1_reg != kUnused && (!has1 || !IsIntegerDTypeHost(d1)))) {
                reason = "ADD_MONTHS_INTERVAL operand dtype mismatch";
                return false;
            }
            break;
        case TENZZA_EOP_DECIMAL_ROUND:
        case TENZZA_EOP_DECIMAL_TRUNC: {
            if (!has0 || d0 != ins.result_type) {
                reason = "DECIMAL_ROUND/TRUNC operand dtype mismatch";
                return false;
            }
            const bool is_dec128 = (ins.result_type == TENZZA_DTYPE_I128);
            if (!((ins.result_type == TENZZA_DTYPE_I16 && ins.aux_u8 <= 4u) ||
                  (ins.result_type == TENZZA_DTYPE_I32 && ins.aux_u8 <= 9u) ||
                  (ins.result_type == TENZZA_DTYPE_I64 && ins.aux_u8 <= 18u) ||
                  (is_dec128 && ins.aux_u8 <= 38u))) {
                reason = "DECIMAL_ROUND/TRUNC width contract mismatch";
                return false;
            }
            const uint32_t max_s = is_dec128 ? 38u : 18u;
            const uint32_t in_s = static_cast<uint32_t>(ins.imm_u64 & 0xFFFFFFFFULL);
            const uint32_t out_s_p1 = static_cast<uint32_t>(ins.imm_u64 >> 32u);
            if (in_s > max_s || (out_s_p1 > 0u && (out_s_p1 - 1u) > max_s) ||
                (ins.src1_reg != kUnused && (!has1 || !IsIntegerDTypeHost(d1)))) {
                reason = "DECIMAL_ROUND/TRUNC scale or digits mismatch";
                return false;
            }
            break;
        }
        default:
            reason = "unsupported opcode in finalized program";
            return false;
        }

        reg_dtype[ins.dst_reg] = ins.result_type;
        reg_def[ins.dst_reg] = 1u;
    }

    if (reg_def[prog.output_reg] == 0u || reg_dtype[prog.output_reg] != prog.output_dtype) {
        reason = "output register undefined or dtype mismatch";
        return false;
    }
    return true;
}

void ExprLoweringBuilder::ClassifyProgramShape() {
    bool pure_affine = (out.program.num_instructions > 0);
    bool has_case = false, has_year = false, has_trunc = false;
    bool has_dec_mul = false, has_dec_arith = false, has_non_aot = false;
    for (uint16_t i = 0; i < out.program.num_instructions; ++i) {
        const TenzzaExprOp op = static_cast<TenzzaExprOp>(out.program.instructions[i].opcode);
        if (op == TENZZA_EOP_COLUMN || op == TENZZA_EOP_CONSTANT || op == TENZZA_EOP_ADD ||
            op == TENZZA_EOP_SUBTRACT || op == TENZZA_EOP_MULTIPLY || op == TENZZA_EOP_NEG ||
            op == TENZZA_EOP_CAST) {
            continue;
        }
        if (op == TENZZA_EOP_DECIMAL_ADD || op == TENZZA_EOP_DECIMAL_SUBTRACT) {
            has_dec_arith = true; continue;
        }
        if (op == TENZZA_EOP_DECIMAL_MULTIPLY) {
            has_dec_arith = true; has_dec_mul = true; continue;
        }
        pure_affine = false;
        if (op == TENZZA_EOP_CASE_WHEN) has_case = true;
        else if (op == TENZZA_EOP_EXTRACT_YEAR) has_year = true;
        else if (op == TENZZA_EOP_DATE_TRUNC_MINUTE) has_trunc = true;
        else if (op != TENZZA_EOP_STRING_PRED_REF &&
                 !(op >= TENZZA_EOP_EQUAL && op <= TENZZA_EOP_NOT)) {
            has_non_aot = true;
        }
    }
    out.is_pure_affine = pure_affine && !out.uses_int128 && !out.produces_varchar;
    out.matches_aot_template = false;
    out.aot_template_id = -1;
    if (!out.uses_int128 && !out.produces_varchar && !has_non_aot) {
        if (has_year && !has_case) {
            out.matches_aot_template = true; out.aot_template_id = TENZZA_AOT_TEMPORAL_EXTRACT_YEAR;
        } else if (has_trunc && !has_case) {
            out.matches_aot_template = true; out.aot_template_id = TENZZA_AOT_TEMPORAL_DATE_TRUNC_MIN;
        } else if (has_dec_mul && !has_case) {
            out.matches_aot_template = true; out.aot_template_id = TENZZA_AOT_DECIMAL_DISCOUNT_REVENUE;
        } else if (has_case && (has_dec_arith || !out.string_ops.empty() ||
                                opts.is_aggregate_sum_input ||
                                opts.site == ExprLoweringSite::AGG_INPUT)) {
            out.matches_aot_template = true; out.aot_template_id = TENZZA_AOT_CONDITIONAL_AFFINE_SUM;
        }
    }
}

} // namespace expr_lower_detail

// ---------------------------------------------------------------------------
// Public API Implementations
// ---------------------------------------------------------------------------

const char *ExprVariantHintToRegistryId(TenzzaExprVariantHint hint) {
    switch (hint) {
    case TENZZA_EXPR_VARIANT_E1_LIFT: return "expr.e1_lift";
    case TENZZA_EXPR_VARIANT_E2_TILELANG_AOT: return "expr.e2_tilelang_aot";
    case TENZZA_EXPR_VARIANT_E3_BYTECODE_VM: return "expr.e3_bytecode_vm";
    case TENZZA_EXPR_VARIANT_E4_MICROTILE: return "expr.e4_microtile";
    case TENZZA_EXPR_VARIANT_E5_JIT: return "expr.e5_jit";
    default: return "expr.e3_bytecode_vm";
    }
}

const char *StringVariantHintToRegistryId(TenzzaStringVariantHint hint) {
    switch (hint) {
    case TENZZA_STR_VARIANT_S1_COMPRESSED: return "str.s1_compressed";
    case TENZZA_STR_VARIANT_S2_FLAT: return "str.s2_flat";
    case TENZZA_STR_VARIANT_S3_RADIX257: return "str.s3_radix257";
    case TENZZA_STR_VARIANT_S4_LEX_DICT_LUT: return "str.s4_lex_dict_lut";
    case TENZZA_STR_VARIANT_S5_BLOOM_TOPK: return "str.s5_bloom_topk";
    default: return "str.s2_flat";
    }
}

std::string LoweredExprProgram::RecommendedExprVariantId() const {
    return std::string(ExprVariantHintToRegistryId(recommended_expr_variant));
}

std::string LoweredExprProgram::RecommendedStringVariantId() const {
    return std::string(StringVariantHintToRegistryId(recommended_string_variant));
}

bool ExprProgramLowerer::HasNonBinaryVarcharCollation(const Expression &expr,
                                                      std::string &found) {
    found.clear();
    return WalkCollationGuard(expr, found);
}

bool ExprProgramLowerer::TryMapLogicalTypeToDType(const LogicalType &type,
                                                     TenzzaDType &out_dtype,
                                                     uint8_t &out_w,
                                                     uint8_t &out_s) {
    const auto info = ResolveColumnType(type);
    out_w = info.precision;
    out_s = info.scale;
    if (!info.Supported()) return false;
    out_dtype = info.dtype;
    return true;
}

TenzzaExprVariantHint ExprProgramLowerer::RecommendExprVariant(
    const TenzzaExprProgramDesc &program, const ExprLoweringOptions &options,
    bool is_pure_affine, bool matches_aot_template) {
    if (program.max_live_regs > TENZZA_EXPR_MAX_REGISTERS ||
        (program.flags & TENZZA_EXPR_PROG_FLAG_USES_INT128) != 0u ||
        (program.flags & TENZZA_EXPR_PROG_FLAG_PRODUCES_VARCHAR) != 0u) {
        return TENZZA_EXPR_VARIANT_E4_MICROTILE;
    }
    if (is_pure_affine &&
        (options.is_compressed_storage || options.is_rle_or_dict_encoded ||
         options.is_aggregate_sum_input || options.site == ExprLoweringSite::AGG_INPUT)) {
        return TENZZA_EXPR_VARIANT_E1_LIFT;
    }
    return matches_aot_template ? TENZZA_EXPR_VARIANT_E2_TILELANG_AOT
                                : TENZZA_EXPR_VARIANT_E3_BYTECODE_VM;
}

TenzzaStringVariantHint ExprProgramLowerer::RecommendStringVariant(
    const LoweredStringOp &op, const ExprLoweringOptions &options) {
    if (op.op_kind == TENZZA_STR_OP_BLOOM_TOPK_GROUP) return TENZZA_STR_VARIANT_S5_BLOOM_TOPK;
    if (op.op_kind == TENZZA_STR_OP_RADIX257_KEY || op.op_kind == TENZZA_STR_OP_PREFIX64_KEY) {
        return TENZZA_STR_VARIANT_S3_RADIX257;
    }
    if (options.has_lex_dictionary) return TENZZA_STR_VARIANT_S4_LEX_DICT_LUT;
    if (options.is_compressed_storage &&
        (op.op_kind == TENZZA_STR_OP_EQ || op.op_kind == TENZZA_STR_OP_NEQ ||
         op.op_kind == TENZZA_STR_OP_CONTAINS || op.op_kind == TENZZA_STR_OP_PREFIX ||
         op.op_kind == TENZZA_STR_OP_SUFFIX || op.op_kind == TENZZA_STR_OP_LIKE_MULTI_PERCENT ||
         op.op_kind == TENZZA_STR_OP_STRLEN_BYTES || op.op_kind == TENZZA_STR_OP_LENGTH_UTF8 ||
         op.op_kind == TENZZA_STR_OP_HOST_EXTRACT ||
         op.op_kind == TENZZA_STR_OP_LOWER_UTF8_BMP || op.op_kind == TENZZA_STR_OP_UPPER_UTF8_BMP ||
         op.op_kind == TENZZA_STR_OP_TRIM_CHARS || op.op_kind == TENZZA_STR_OP_LTRIM_CHARS ||
         op.op_kind == TENZZA_STR_OP_RTRIM_CHARS ||
         op.op_kind == TENZZA_STR_OP_LEFT_UTF8 || op.op_kind == TENZZA_STR_OP_RIGHT_UTF8)) {
        return TENZZA_STR_VARIANT_S1_COMPRESSED;
    }
    return TENZZA_STR_VARIANT_S2_FLAT;
}

LoweredExprProgram ExprProgramLowerer::LowerExpression(
    const Expression &expr, const ExprLoweringOptions &options) {
    RegisterStringExprEngineVariants();
    LoweredExprProgram result;
    result.site = options.site;
    if (FailIfNonBinaryCollation(expr, result)) return result;
    expr_lower_detail::ExprLoweringBuilder builder(options, result);
    uint8_t root_reg = 0;
    if (builder.LowerNode(expr, root_reg)) builder.FinalizeProgram(root_reg, expr.return_type);
    return result;
}

LoweredExprProgram ExprProgramLowerer::LowerConjunction(
    const vector<unique_ptr<Expression>> &predicates,
    const ExprLoweringOptions &options) {
    RegisterStringExprEngineVariants();
    LoweredExprProgram result;
    result.site = options.site;
    if (predicates.empty()) {
        result.fail_code = static_cast<int32_t>(TENZZA_EXPR_ERR_INVALID_ARG);
        result.error = "predicate conjunction list is empty";
        return result;
    }
    for (size_t i = 0; i < predicates.size(); ++i) {
        if (!predicates[i]) {
            result.fail_code = static_cast<int32_t>(TENZZA_EXPR_ERR_INVALID_ARG);
            result.error = "null predicate expression in conjunction";
            return result;
        }
        if (FailIfNonBinaryCollation(*predicates[i], result)) return result;
        if (i && (options.site == ExprLoweringSite::WHERE_FILTER || options.site == ExprLoweringSite::HAVING_FILTER) &&
            condition_policy::NeedsActiveRows(*predicates[i])) {
            result.fail_code = TENZZA_EXPR_ERR_UNSUPPORTED;
            result.error = "predicate requires selected rows";
            return result;
        }
    }
    expr_lower_detail::ExprLoweringBuilder builder(options, result);
    uint8_t cur_reg = 0;
    if (!builder.LowerNodeOrTypedNull(*predicates[0], LogicalType::BOOLEAN, cur_reg)) return result;
    if (builder.RegDType(cur_reg) != TENZZA_DTYPE_BOOL) {
        builder.Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_UNSUPPORTED),
                     "conjunction predicate must be BOOLEAN");
        return result;
    }
    for (size_t i = 1; i < predicates.size(); ++i) {
        uint8_t rhs_reg = 0;
        if (!builder.LowerNodeOrTypedNull(*predicates[i], LogicalType::BOOLEAN, rhs_reg)) {
            return result;
        }
        if (builder.RegDType(rhs_reg) != TENZZA_DTYPE_BOOL) {
            builder.Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_UNSUPPORTED),
                         "conjunction predicate must be BOOLEAN");
            return result;
        }
        if (!builder.EmitInstr(
                expr_lower_detail::MakeExprInstr(TENZZA_EOP_AND, TENZZA_DTYPE_BOOL, cur_reg, rhs_reg),
                cur_reg)) {
            return result;
        }
    }
    builder.FinalizeProgram(cur_reg, LogicalType::BOOLEAN);
    return result;
}

LoweredExprProgram ExprProgramLowerer::LowerLogicalFilter(
    const LogicalFilter &filter, const ExprLoweringOptions &options) {
    ExprLoweringOptions eff = options;
    if (eff.site == ExprLoweringSite::PROJECTION) eff.site = ExprLoweringSite::WHERE_FILTER;
    return LowerConjunction(filter.expressions, eff);
}

std::vector<LoweredExprProgram> ExprProgramLowerer::LowerAggregateExpressions(
    const LogicalAggregate &agg, const ExprLoweringOptions &options) {
    std::vector<LoweredExprProgram> programs;
    for (size_t i = 0; i < agg.groups.size(); ++i) {
        if (!agg.groups[i]) continue;
        ExprLoweringOptions gopts = options;
        gopts.site = ExprLoweringSite::GROUP_BY_KEY;
        programs.push_back(LowerExpression(*agg.groups[i], gopts));
    }
    for (size_t i = 0; i < agg.expressions.size(); ++i) {
        if (!agg.expressions[i] ||
            agg.expressions[i]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
            continue;
        }
        const BoundAggregateExpression &bagg = agg.expressions[i]->Cast<BoundAggregateExpression>();
        const std::string fn = CanonicalFuncName(bagg);
        const bool is_sum = (fn == "sum" || fn == "sum_no_overflow");
        for (size_t c = 0; c < bagg.children.size(); ++c) {
            if (!bagg.children[c]) continue;
            ExprLoweringOptions aopts = options;
            aopts.site = ExprLoweringSite::AGG_INPUT;
            aopts.is_aggregate_sum_input = is_sum;
            programs.push_back(LowerExpression(*bagg.children[c], aopts));
        }
        if (bagg.filter) {
            ExprLoweringOptions fopts = options;
            fopts.site = ExprLoweringSite::AGG_FILTER;
            programs.push_back(LowerExpression(*bagg.filter, fopts));
        }
    }
    return programs;
}

LoweredExprProgram ExprProgramLowerer::LowerJoinResidual(
    const LogicalComparisonJoin &join, const ExprLoweringOptions &options) {
    ExprLoweringOptions eff = options;
    eff.site = ExprLoweringSite::JOIN_RESIDUAL;
    if (join.predicate) return LowerExpression(*join.predicate, eff);
    vector<unique_ptr<Expression>> residuals;
    for (size_t i = 0; i < join.conditions.size(); ++i) {
        const JoinCondition &c = join.conditions[i];
        if (c.comparison != ExpressionType::COMPARE_EQUAL && c.left && c.right) {
            residuals.push_back(
                make_uniq<BoundComparisonExpression>(c.comparison, c.left->Copy(), c.right->Copy()));
        }
    }
    if (residuals.empty()) {
        LoweredExprProgram empty_res;
        empty_res.site = ExprLoweringSite::JOIN_RESIDUAL;
        empty_res.fail_code = static_cast<int32_t>(TENZZA_EXPR_ERR_INVALID_ARG);
        empty_res.error = "join has no residual predicate to lower";
        return empty_res;
    }
    return LowerConjunction(residuals, eff);
}

LoweredExprProgram ExprProgramLowerer::LowerAnyJoinCondition(
    const LogicalAnyJoin &join, const ExprLoweringOptions &options) {
    ExprLoweringOptions eff = options;
    eff.site = ExprLoweringSite::JOIN_RESIDUAL;
    if (!join.condition) {
        LoweredExprProgram empty_res;
        empty_res.site = ExprLoweringSite::JOIN_RESIDUAL;
        empty_res.fail_code = static_cast<int32_t>(TENZZA_EXPR_ERR_INVALID_ARG);
        empty_res.error = "LogicalAnyJoin condition is null";
        return empty_res;
    }
    return LowerExpression(*join.condition, eff);
}

} // namespace tenzza
} // namespace duckdb
