// SPDX-License-Identifier: Apache-2.0
// DuckDB 1.3.0 C++11 expression DAG lowerer into compact <2 KB TqexExprProgramDesc,
// extracted LoweredStringOp descriptors, mandatory binary-collation guard,
// E1..E4 / S1..S5 variant recommendation, and DuckDB exception mapping.

#include "planner/expr_program_lowerer.hpp"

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

namespace duckdb {
namespace tqex {

namespace {

bool CheckTypeNonBinaryCollation(const LogicalType &type, std::string &found) {
    if (type.id() == LogicalTypeId::VARCHAR) {
        const std::string coll = StringType::GetCollation(type);
        if (!coll.empty()) {
            found = coll;
            return true;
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

bool IsSignedIntOrDec(const LogicalType &t) {
    const LogicalTypeId id = t.id();
    return id == LogicalTypeId::TINYINT || id == LogicalTypeId::SMALLINT ||
           id == LogicalTypeId::INTEGER || id == LogicalTypeId::BIGINT ||
           id == LogicalTypeId::HUGEINT || id == LogicalTypeId::DECIMAL;
}

bool IsAnyIntOrDec(const LogicalType &t) {
    const LogicalTypeId id = t.id();
    return IsSignedIntOrDec(t) || id == LogicalTypeId::UTINYINT ||
           id == LogicalTypeId::USMALLINT || id == LogicalTypeId::UINTEGER ||
           id == LogicalTypeId::UBIGINT;
}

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

bool IsDirectColumnExpr(const Expression &expr) {
    const ExpressionClass cls = expr.GetExpressionClass();
    return cls == ExpressionClass::BOUND_COLUMN_REF ||
           cls == ExpressionClass::BOUND_REF;
}

TqexStringOpKind FlipStrCmp(TqexStringOpKind op) {
    if (op == TQEX_STR_OP_LT) return TQEX_STR_OP_GT;
    if (op == TQEX_STR_OP_LE) return TQEX_STR_OP_GE;
    if (op == TQEX_STR_OP_GT) return TQEX_STR_OP_LT;
    if (op == TQEX_STR_OP_GE) return TQEX_STR_OP_LE;
    return op;
}

bool TryMapCmpOp(ExpressionType et, TqexExprOp &eop, TqexStringOpKind &sop) {
    switch (et) {
    case ExpressionType::COMPARE_EQUAL:
        eop = TQEX_EOP_EQUAL; sop = TQEX_STR_OP_EQ; return true;
    case ExpressionType::COMPARE_NOTEQUAL:
        eop = TQEX_EOP_NOT_EQUAL; sop = TQEX_STR_OP_NEQ; return true;
    case ExpressionType::COMPARE_LESSTHAN:
        eop = TQEX_EOP_LESS_THAN; sop = TQEX_STR_OP_LT; return true;
    case ExpressionType::COMPARE_LESSTHANOREQUALTO:
        eop = TQEX_EOP_LESS_THAN_OR_EQUAL; sop = TQEX_STR_OP_LE; return true;
    case ExpressionType::COMPARE_GREATERTHAN:
        eop = TQEX_EOP_GREATER_THAN; sop = TQEX_STR_OP_GT; return true;
    case ExpressionType::COMPARE_GREATERTHANOREQUALTO:
        eop = TQEX_EOP_GREATER_THAN_OR_EQUAL; sop = TQEX_STR_OP_GE; return true;
    default:
        return false;
    }
}

TqexExprInstr MakeInstr(TqexExprOp op, TqexTcrDType dtype, uint8_t s0 = 0u,
                        uint8_t s1 = 0u, uint8_t s2 = 0u, uint8_t flags = 0u,
                        uint8_t aux = 0u, int64_t imm_i = 0LL,
                        uint64_t imm_u = 0ULL) {
    TqexExprInstr ins;
    std::memset(&ins, 0, sizeof(ins));
    ins.opcode = static_cast<uint8_t>(op);
    ins.src0_reg = s0;
    ins.src1_reg = s1;
    ins.src2_reg = s2;
    ins.result_type = static_cast<uint8_t>(dtype);
    ins.flags = flags;
    ins.aux_u8 = aux;
    ins.imm_i64 = imm_i;
    ins.imm_u64 = imm_u;
    return ins;
}

LoweredStringOp MakeSingleSegStringOp(TqexStringOpKind kind, uint8_t col_idx,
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

int GetRegArity(const TqexExprInstr &ins) {
    switch (static_cast<TqexExprOp>(ins.opcode)) {
    case TQEX_EOP_COLUMN:
    case TQEX_EOP_CONSTANT:
    case TQEX_EOP_STRING_SLICE_LIT:
    case TQEX_EOP_STRING_PRED_REF:
        return 0;
    case TQEX_EOP_NOT:
    case TQEX_EOP_CAST:
    case TQEX_EOP_EXTRACT_YEAR:
    case TQEX_EOP_DATE_TRUNC_SECOND:
    case TQEX_EOP_DATE_TRUNC_MINUTE:
    case TQEX_EOP_DATE_TRUNC_HOUR:
    case TQEX_EOP_DATE_TRUNC_DAY:
    case TQEX_EOP_EXTRACT_MINUTE:
    case TQEX_EOP_REFERENCE:
    case TQEX_EOP_IS_NULL:
    case TQEX_EOP_IS_NOT_NULL:
    case TQEX_EOP_NEG:
    case TQEX_EOP_ABS:
        return 1;
    case TQEX_EOP_CASE_WHEN:
        return 3;
    case TQEX_EOP_STRING_SUBSTR:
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
    res.fail_code = static_cast<int32_t>(TQEX_STRING_ERR_NON_BINARY_COLLATION);
    res.program.collation_is_non_binary = 1u;
    res.error = "UNSUPPORTED_COLLATION: non-binary VARCHAR collation '" + found +
                "' is fail-closed";
    return true;
}

class LoweringBuilder {
public:
    LoweringBuilder(const ExprLoweringOptions &opts_p, LoweredExprProgram &out_p)
        : opts(opts_p), out(out_p) {
        out.site = opts.site;
    }

    bool Fail(int32_t code, const std::string &msg) {
        out.ok = false;
        out.fail_code = code;
        out.error = msg;
        return false;
    }

    bool FailCollation(const std::string &coll) {
        out.program.collation_is_non_binary = 1u;
        return Fail(static_cast<int32_t>(TQEX_STRING_ERR_NON_BINARY_COLLATION),
                    "UNSUPPORTED_COLLATION: non-binary VARCHAR collation '" +
                        coll + "' is fail-closed");
    }

    bool MapTypeOrFail(const LogicalType &type, TqexTcrDType &dtype,
                       uint8_t &dec_w, uint8_t &dec_s, const char *ctx) {
        if (!ExprProgramLowerer::TryMapLogicalTypeToTcrDType(type, dtype, dec_w, dec_s)) {
            return Fail(static_cast<int32_t>(TQEX_EXPR_ERR_UNSUPPORTED),
                        std::string("unsupported ") + ctx + " type: " + type.ToString());
        }
        if (dtype == TQEX_TCR_I128) out.uses_int128 = true;
        return true;
    }

    bool EmitInstr(const TqexExprInstr &raw, uint8_t &out_ssa_reg) {
        if (out.program.num_instructions >= TQEX_EXPR_MAX_INSTRUCTIONS) {
            return Fail(static_cast<int32_t>(TQEX_EXPR_ERR_PROGRAM_TOO_LARGE),
                        "expression program exceeds TQEX_EXPR_MAX_INSTRUCTIONS (64)");
        }
        const uint8_t idx = static_cast<uint8_t>(out.program.num_instructions);
        TqexExprInstr ins = raw;
        ins.dst_reg = idx;
        out.program.instructions[idx] = ins;
        out.program.num_instructions = static_cast<uint16_t>(idx + 1u);
        out_ssa_reg = idx;
        return true;
    }

    bool FindOrAddInputColumn(const Expression &expr, uint8_t &out_idx) {
        TqexTcrDType dtype = TQEX_TCR_I64;
        uint8_t dec_w = 0, dec_s = 0;
        if (!MapTypeOrFail(expr.return_type, dtype, dec_w, dec_s, "column")) return false;

        const bool is_ref = (expr.GetExpressionClass() == ExpressionClass::BOUND_REF);
        ColumnBinding binding(0, 0);
        idx_t ref_index = 0;
        idx_t ext_idx = 0;
        if (expr.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
            const BoundColumnRefExpression &col = expr.Cast<BoundColumnRefExpression>();
            if (col.depth != 0) {
                return Fail(static_cast<int32_t>(TQEX_EXPR_ERR_UNSUPPORTED),
                            "correlated column reference is unsupported");
            }
            binding = col.binding;
            ext_idx = col.binding.column_index;
        } else if (is_ref) {
            ref_index = expr.Cast<BoundReferenceExpression>().index;
            ext_idx = ref_index;
        } else {
            return Fail(static_cast<int32_t>(TQEX_EXPR_ERR_UNSUPPORTED),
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
            return Fail(static_cast<int32_t>(TQEX_EXPR_ERR_PROGRAM_TOO_LARGE),
                        "too many expression input columns");
        }
        ExprInputColumn info;
        info.binding = binding;
        info.ref_index = ref_index;
        info.is_bound_ref = is_ref;
        info.logical_type = expr.return_type;
        info.tcr_dtype = dtype;
        info.decimal_width = dec_w;
        info.decimal_scale = dec_s;
        out.inputs.push_back(info);
        out_idx = static_cast<uint8_t>(out.inputs.size() - 1u);
        return true;
    }

    bool InternStringLiteral(const std::string &lit, uint8_t &out_idx,
                             uint16_t &out_off, uint16_t &out_len) {
        for (uint8_t i = 0; i < out.program.num_string_lits; ++i) {
            const TqexExprStringLit &ex = out.program.string_lits[i];
            if (ex.length == lit.size() &&
                (lit.empty() ||
                 std::memcmp(&out.program.string_pool[ex.offset], lit.data(), lit.size()) == 0)) {
                out_idx = i; out_off = ex.offset; out_len = ex.length;
                return true;
            }
        }
        if (out.program.num_string_lits >= TQEX_EXPR_MAX_CONST_STRINGS ||
            out.program.string_pool_bytes + lit.size() > TQEX_EXPR_CONST_STRING_POOL_BYTES) {
            return Fail(static_cast<int32_t>(TQEX_EXPR_ERR_PROGRAM_TOO_LARGE),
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

    bool EmitNullConst(const LogicalType &type, uint8_t &out_reg) {
        TqexTcrDType dtype = TQEX_TCR_I64;
        uint8_t dw = 0, ds = 0;
        if (!ExprProgramLowerer::TryMapLogicalTypeToTcrDType(type, dtype, dw, ds)) {
            dtype = TQEX_TCR_I64;
        }
        if (dtype == TQEX_TCR_I128) out.uses_int128 = true;
        return EmitInstr(
            MakeInstr(TQEX_EOP_CONSTANT, dtype, 0u, 0u, 0u,
                      static_cast<uint8_t>(TQEX_EXPR_INSTR_FLAG_CONST_NULL), dw, 0LL, ds),
            out_reg);
    }

    bool LowerConstant(const BoundConstantExpression &cexpr, uint8_t &out_reg) {
        TqexTcrDType dtype = TQEX_TCR_I64;
        uint8_t dec_w = 0, dec_s = 0;
        if (!MapTypeOrFail(cexpr.return_type, dtype, dec_w, dec_s, "constant")) return false;
        if (cexpr.value.IsNull()) return EmitNullConst(cexpr.return_type, out_reg);

        if (cexpr.return_type.id() == LogicalTypeId::VARCHAR) {
            uint8_t lit_idx = 0; uint16_t off = 0, len = 0;
            if (!InternStringLiteral(StringValue::Get(cexpr.value), lit_idx, off, len)) {
                return false;
            }
            return EmitInstr(MakeInstr(TQEX_EOP_STRING_SLICE_LIT, TQEX_TCR_VARCHAR,
                                       lit_idx, 0u, 0u, 0u, 0u, off, len),
                             out_reg);
        }

        int64_t imm_i = 0LL;
        uint64_t imm_u = 0ULL;
        switch (cexpr.return_type.id()) {
        case LogicalTypeId::BOOLEAN:
            imm_i = BooleanValue::Get(cexpr.value) ? 1LL : 0LL; break;
        case LogicalTypeId::TINYINT:
        case LogicalTypeId::SMALLINT:
        case LogicalTypeId::INTEGER:
        case LogicalTypeId::BIGINT:
            imm_i = cexpr.value.DefaultCastAs(LogicalType::BIGINT).GetValue<int64_t>(); break;
        case LogicalTypeId::UTINYINT:
        case LogicalTypeId::USMALLINT:
        case LogicalTypeId::UINTEGER:
        case LogicalTypeId::UBIGINT:
            imm_i = static_cast<int64_t>(
                cexpr.value.DefaultCastAs(LogicalType::UBIGINT).GetValue<uint64_t>()); break;
        case LogicalTypeId::FLOAT: {
            const float f = cexpr.value.GetValue<float>();
            uint32_t b = 0u; std::memcpy(&b, &f, sizeof(b));
            imm_i = static_cast<int64_t>(static_cast<uint64_t>(b)); break;
        }
        case LogicalTypeId::DOUBLE: {
            const double d = cexpr.value.GetValue<double>();
            uint64_t b = 0ULL; std::memcpy(&b, &d, sizeof(b));
            imm_i = static_cast<int64_t>(b); break;
        }
        case LogicalTypeId::DATE:
            imm_i = static_cast<int64_t>(DateValue::Get(cexpr.value).days); break;
        case LogicalTypeId::TIMESTAMP:
        case LogicalTypeId::TIMESTAMP_TZ:
            imm_i = TimestampValue::Get(cexpr.value).value; break;
        case LogicalTypeId::HUGEINT: {
            const hugeint_t h = HugeIntValue::Get(cexpr.value);
            imm_i = static_cast<int64_t>(h.lower);
            imm_u = static_cast<uint64_t>(h.upper); break;
        }
        case LogicalTypeId::DECIMAL: {
            const PhysicalType pt = cexpr.return_type.InternalType();
            if (pt == PhysicalType::INT16) {
                imm_i = cexpr.value.GetValueUnsafe<int16_t>(); imm_u = dec_s;
            } else if (pt == PhysicalType::INT32) {
                imm_i = cexpr.value.GetValueUnsafe<int32_t>(); imm_u = dec_s;
            } else if (pt == PhysicalType::INT64) {
                imm_i = cexpr.value.GetValueUnsafe<int64_t>(); imm_u = dec_s;
            } else if (pt == PhysicalType::INT128) {
                const hugeint_t h = cexpr.value.GetValueUnsafe<hugeint_t>();
                imm_i = static_cast<int64_t>(h.lower);
                imm_u = static_cast<uint64_t>(h.upper);
            } else {
                return Fail(static_cast<int32_t>(TQEX_EXPR_ERR_UNSUPPORTED),
                            "unsupported DECIMAL physical carrier");
            }
            break;
        }
        default:
            return Fail(static_cast<int32_t>(TQEX_EXPR_ERR_UNSUPPORTED),
                        "unsupported constant logical type");
        }
        return EmitInstr(
            MakeInstr(TQEX_EOP_CONSTANT, dtype, 0u, 0u, 0u, 0u, dec_w, imm_i, imm_u),
            out_reg);
    }

    bool EmitStringOpRef(const LoweredStringOp &op_in, TqexTcrDType rtype,
                         uint8_t extra_flags, uint8_t &out_reg) {
        if (out.string_ops.size() >= 255u) {
            return Fail(static_cast<int32_t>(TQEX_EXPR_ERR_PROGRAM_TOO_LARGE),
                        "too many extracted string operations in one expression");
        }
        LoweredStringOp op = op_in;
        op.recommended_variant = ExprProgramLowerer::RecommendStringVariant(op, opts);
        const uint8_t pred_idx = static_cast<uint8_t>(out.string_ops.size());
        out.string_ops.push_back(op);
        out.string_ops.back().SyncPointers();
        return EmitInstr(MakeInstr(TQEX_EOP_STRING_PRED_REF, rtype, pred_idx, 0u, 0u,
                                   extra_flags, static_cast<uint8_t>(op.op_kind)),
                         out_reg);
    }

    bool ResolveDirectStringConstBinary(const BoundFunctionExpression &fn,
                                        const std::string &lname,
                                        uint8_t &col_idx, bool &rhs_is_null,
                                        std::string &literal) {
        if (fn.children.size() != 2 ||
            fn.children[0]->return_type.id() != LogicalTypeId::VARCHAR) {
            return Fail(static_cast<int32_t>(TQEX_EXPR_ERR_UNSUPPORTED),
                        lname + " requires VARCHAR haystack and pattern");
        }
        if (!TryExtractConstVarchar(*fn.children[1], rhs_is_null, literal)) {
            return Fail(static_cast<int32_t>(TQEX_EXPR_ERR_UNSUPPORTED),
                        lname + " pattern/needle must be a constant VARCHAR");
        }
        if (rhs_is_null) return true;
        if (!IsDirectColumnExpr(*fn.children[0])) {
            return Fail(static_cast<int32_t>(TQEX_EXPR_ERR_UNSUPPORTED),
                        lname + " haystack must reference a VARCHAR input column");
        }
        return FindOrAddInputColumn(*fn.children[0], col_idx);
    }

    bool LowerStringComparison(const BoundComparisonExpression &cmp,
                               TqexStringOpKind str_op, uint8_t &out_reg) {
        const Expression *col_expr = nullptr;
        bool rhs_is_null = false;
        std::string literal;
        TqexStringOpKind eff_op = str_op;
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
                eff_op, col_idx, literal, 1u, 1u, (eff_op == TQEX_STR_OP_NEQ) ? 1u : 0u);
            return EmitStringOpRef(op, TQEX_TCR_BOOL, 0u, out_reg);
        }
        uint8_t lreg = 0, rreg = 0;
        if (!LowerNode(*cmp.left, lreg) || !LowerNode(*cmp.right, rreg)) return false;
        TqexExprOp eop = TQEX_EOP_EQUAL;
        TqexStringOpKind ignored = TQEX_STR_OP_EQ;
        TryMapCmpOp(cmp.GetExpressionType(), eop, ignored);
        return EmitInstr(MakeInstr(eop, TQEX_TCR_BOOL, lreg, rreg), out_reg);
    }

    bool LowerStringFunction(const BoundFunctionExpression &fn,
                             const std::string &lname, uint8_t &out_reg,
                             bool &handled) {
        handled = false;
        if (lname == "~~" || lname == "!~~") {
            handled = true;
            uint8_t col_idx = 0; bool is_null = false; std::string pat;
            if (!ResolveDirectStringConstBinary(fn, lname, col_idx, is_null, pat)) return false;
            if (is_null) return EmitNullConst(LogicalType::BOOLEAN, out_reg);
            LoweredStringOp op;
            int32_t pfail = 0; std::string perr;
            if (!ExprProgramLowerer::ParseLikePattern(pat, lname == "!~~", false, op, pfail, perr)) {
                return Fail(pfail, perr);
            }
            op.input_col_index = col_idx;
            return EmitStringOpRef(op, TQEX_TCR_BOOL, 0u, out_reg);
        }

        if (lname == "prefix" || lname == "suffix" || lname == "contains") {
            handled = true;
            uint8_t col_idx = 0; bool is_null = false; std::string lit;
            if (!ResolveDirectStringConstBinary(fn, lname, col_idx, is_null, lit)) return false;
            if (is_null) return EmitNullConst(LogicalType::BOOLEAN, out_reg);
            const TqexStringOpKind kind = (lname == "prefix") ? TQEX_STR_OP_PREFIX
                                        : (lname == "suffix") ? TQEX_STR_OP_SUFFIX
                                                              : TQEX_STR_OP_CONTAINS;
            LoweredStringOp op = MakeSingleSegStringOp(
                kind, col_idx, lit, lname == "prefix" ? 1u : 0u, lname == "suffix" ? 1u : 0u, 0u);
            return EmitStringOpRef(op, TQEX_TCR_BOOL, 0u, out_reg);
        }

        if (lname == "strlen" || lname == "octet_length" || lname == "length" ||
            lname == "char_length" || lname == "character_length") {
            handled = true;
            if (fn.children.size() != 1 ||
                fn.children[0]->return_type.id() != LogicalTypeId::VARCHAR ||
                !IsDirectColumnExpr(*fn.children[0])) {
                return Fail(static_cast<int32_t>(TQEX_EXPR_ERR_UNSUPPORTED),
                            lname + " requires one direct VARCHAR column");
            }
            uint8_t col_idx = 0;
            if (!FindOrAddInputColumn(*fn.children[0], col_idx)) return false;
            const bool is_bytes = (lname == "strlen" || lname == "octet_length");
            LoweredStringOp op;
            op.op_kind = is_bytes ? TQEX_STR_OP_STRLEN_BYTES : TQEX_STR_OP_LENGTH_UTF8;
            op.input_col_index = col_idx;
            const uint8_t flags = is_bytes ? 0u : static_cast<uint8_t>(TQEX_EXPR_INSTR_FLAG_UTF8);
            return EmitStringOpRef(op, TQEX_TCR_I64, flags, out_reg);
        }

        if (lname == "substring" || lname == "substr") {
            handled = true;
            if ((fn.children.size() != 2 && fn.children.size() != 3) ||
                fn.children[0]->return_type.id() != LogicalTypeId::VARCHAR) {
                return Fail(static_cast<int32_t>(TQEX_EXPR_ERR_UNSUPPORTED),
                            lname + " requires (VARCHAR, start[, length])");
            }
            uint8_t s_r = 0, st_r = 0, ln_r = 0xFFu;
            if (!LowerNode(*fn.children[0], s_r) || !LowerNode(*fn.children[1], st_r)) return false;
            if (fn.children.size() == 3 && !LowerNode(*fn.children[2], ln_r)) return false;

            int64_t c_start = 1, c_len = -1;
            const bool h_start = TryExtractConstInt64(*fn.children[1], c_start);
            const bool h_len = (fn.children.size() == 2) || TryExtractConstInt64(*fn.children[2], c_len);
            if (IsDirectColumnExpr(*fn.children[0]) && h_start && h_len &&
                out.string_ops.size() < 255u) {
                uint8_t col_idx = 0;
                if (FindOrAddInputColumn(*fn.children[0], col_idx)) {
                    LoweredStringOp sop;
                    sop.op_kind = TQEX_STR_OP_SUBSTRING_UTF8;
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
                MakeInstr(TQEX_EOP_STRING_SUBSTR, TQEX_TCR_VARCHAR, s_r, st_r, ln_r,
                          static_cast<uint8_t>(TQEX_EXPR_INSTR_FLAG_UTF8), 0u,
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
            TqexDelimitedCaptureSpec cap_spec;
            if (TryExtractConstVarchar(*fn.children[1], p_null, pat) &&
                TryExtractConstVarchar(*fn.children[2], r_null, rep) &&
                !p_null && !r_null &&
                ParseAnchoredDelimitedCapture(pat, rep, cap_spec)) {
                handled = true;
                uint8_t col_idx = 0;
                if (!FindOrAddInputColumn(*fn.children[0], col_idx)) return false;
                LoweredStringOp op;
                op.op_kind = TQEX_STR_OP_HOST_EXTRACT;
                op.input_col_index = col_idx;
                op.has_capture_spec = true;
                op.capture_spec = cap_spec;
                op.is_default_url_capture = IsDefaultUrlCaptureSpec(cap_spec);
                out.produces_varchar = true;
                return EmitStringOpRef(op, TQEX_TCR_VARCHAR, 0u, out_reg);
            }
        }
        return true;
    }

    bool LowerTemporalFunction(const BoundFunctionExpression &fn,
                               const std::string &lname, uint8_t &out_reg,
                               bool &handled) {
        handled = false;
        const Expression *arg = nullptr;
        TqexExprOp op = TQEX_EOP_EXTRACT_YEAR;
        bool is_date_trunc = false;
        if (lname == "year" && fn.children.size() == 1) {
            handled = true; arg = fn.children[0].get(); op = TQEX_EOP_EXTRACT_YEAR;
        } else if (lname == "minute" && fn.children.size() == 1) {
            handled = true; arg = fn.children[0].get(); op = TQEX_EOP_EXTRACT_MINUTE;
        } else if ((lname == "date_part" || lname == "extract" ||
                    lname == "date_trunc" || lname == "datetrunc") &&
                   fn.children.size() == 2) {
            bool unit_null = false; std::string unit;
            if (!TryExtractConstVarchar(*fn.children[0], unit_null, unit) || unit_null) return true;
            const std::string lu = StringUtil::Lower(unit);
            const bool is_trunc = (lname == "date_trunc" || lname == "datetrunc");
            if (!is_trunc && (lu == "year" || lu == "years")) {
                handled = true; arg = fn.children[1].get(); op = TQEX_EOP_EXTRACT_YEAR;
            } else if (!is_trunc && (lu == "minute" || lu == "minutes")) {
                handled = true; arg = fn.children[1].get(); op = TQEX_EOP_EXTRACT_MINUTE;
            } else if (is_trunc && (lu == "second" || lu == "seconds")) {
                handled = true; is_date_trunc = true; arg = fn.children[1].get();
                op = TQEX_EOP_DATE_TRUNC_SECOND;
            } else if (is_trunc && (lu == "minute" || lu == "minutes")) {
                handled = true; is_date_trunc = true; arg = fn.children[1].get();
                op = TQEX_EOP_DATE_TRUNC_MINUTE;
            } else if (is_trunc && (lu == "hour" || lu == "hours")) {
                handled = true; is_date_trunc = true; arg = fn.children[1].get();
                op = TQEX_EOP_DATE_TRUNC_HOUR;
            } else if (is_trunc && (lu == "day" || lu == "days")) {
                handled = true; is_date_trunc = true; arg = fn.children[1].get();
                op = TQEX_EOP_DATE_TRUNC_DAY;
            }
        }
        if (!handled) return true;

        const LogicalTypeId sid = arg->return_type.id();
        const LogicalTypeId rid = fn.return_type.id();
        bool ok = false;
        if (is_date_trunc) {
            ok = (sid == LogicalTypeId::TIMESTAMP) &&
                 ((op == TQEX_EOP_DATE_TRUNC_DAY) ? (rid == LogicalTypeId::DATE)
                                                  : (rid == LogicalTypeId::TIMESTAMP));
        } else if (op == TQEX_EOP_EXTRACT_YEAR) {
            ok = (sid == LogicalTypeId::DATE || sid == LogicalTypeId::TIMESTAMP ||
                  sid == LogicalTypeId::TIMESTAMP_TZ);
        } else {
            ok = (sid == LogicalTypeId::TIMESTAMP || sid == LogicalTypeId::TIMESTAMP_TZ);
        }
        if (!ok) {
            return Fail(static_cast<int32_t>(TQEX_EXPR_ERR_UNSUPPORTED),
                        "unsupported temporal argument or return type: " +
                            arg->return_type.ToString() + " -> " + fn.return_type.ToString());
        }
        uint8_t creg = 0;
        if (!LowerNode(*arg, creg)) return false;
        TqexTcrDType src_dt = TQEX_TCR_I64, dst_dt = TQEX_TCR_I64;
        uint8_t dw = 0, ds = 0;
        ExprProgramLowerer::TryMapLogicalTypeToTcrDType(arg->return_type, src_dt, dw, ds);
        if (is_date_trunc) {
            dst_dt = (op == TQEX_EOP_DATE_TRUNC_DAY) ? TQEX_TCR_I32 : TQEX_TCR_I64;
        } else {
            ExprProgramLowerer::TryMapLogicalTypeToTcrDType(fn.return_type, dst_dt, dw, ds);
        }
        return EmitInstr(
            MakeInstr(op, dst_dt, creg, 0u, 0u, 0u, static_cast<uint8_t>(src_dt)), out_reg);
    }

    bool LowerFunction(const BoundFunctionExpression &fn, uint8_t &out_reg) {
        const std::string lname = StringUtil::Lower(fn.function.name);
        bool handled = false;
        if (!LowerStringFunction(fn, lname, out_reg, handled)) return false;
        if (handled) return true;
        if (!LowerTemporalFunction(fn, lname, out_reg, handled)) return false;
        if (handled) return true;

        TqexTcrDType dst_dt = TQEX_TCR_I64;
        uint8_t dec_w = 0, dec_s = 0;
        if (!MapTypeOrFail(fn.return_type, dst_dt, dec_w, dec_s, "function return")) return false;

        if (fn.children.size() == 1 && (lname == "-" || lname == "abs")) {
            uint8_t sreg = 0;
            if (!LowerNode(*fn.children[0], sreg)) return false;
            const uint8_t fl = IsSignedIntOrDec(fn.return_type)
                                   ? static_cast<uint8_t>(TQEX_EXPR_INSTR_FLAG_CHECKED_OVERFLOW)
                                   : 0u;
            if (fl != 0u) out.has_checked_overflow = true;
            return EmitInstr(
                MakeInstr(lname == "-" ? TQEX_EOP_NEG : TQEX_EOP_ABS, dst_dt,
                          sreg, 0u, 0u, fl, dec_w, 0LL, dec_s),
                out_reg);
        }

        if (fn.children.size() == 2) {
            TqexExprOp op = TQEX_EOP_ADD;
            bool matched = false, checked = false;
            if (fn.return_type.id() == LogicalTypeId::DECIMAL) {
                const bool i128 = (dec_w > 18u);
                if (lname == "+") {
                    op = i128 ? TQEX_EOP_DECIMAL128_ADD : TQEX_EOP_DECIMAL_ADD; matched = checked = true;
                } else if (lname == "-") {
                    op = i128 ? TQEX_EOP_DECIMAL128_SUB : TQEX_EOP_DECIMAL_SUBTRACT; matched = checked = true;
                } else if (lname == "*") {
                    op = i128 ? TQEX_EOP_DECIMAL128_MUL : TQEX_EOP_DECIMAL_MULTIPLY; matched = checked = true;
                }
            } else if (lname == "+") {
                op = TQEX_EOP_ADD; matched = true; checked = IsAnyIntOrDec(fn.return_type);
            } else if (lname == "-") {
                op = TQEX_EOP_SUBTRACT; matched = true; checked = IsAnyIntOrDec(fn.return_type);
            } else if (lname == "*") {
                op = TQEX_EOP_MULTIPLY; matched = true; checked = IsAnyIntOrDec(fn.return_type);
            } else if (lname == "/") {
                op = TQEX_EOP_DIVIDE; matched = true;
            } else if (lname == "//") {
                op = TQEX_EOP_INT_DIV; matched = true; checked = IsSignedIntOrDec(fn.return_type);
            } else if (lname == "%" || lname == "mod") {
                op = TQEX_EOP_MOD; matched = true;
            }
            if (matched) {
                uint8_t lreg = 0, rreg = 0;
                if (!LowerNode(*fn.children[0], lreg) || !LowerNode(*fn.children[1], rreg)) {
                    return false;
                }
                const uint8_t fl = checked ? static_cast<uint8_t>(TQEX_EXPR_INSTR_FLAG_CHECKED_OVERFLOW) : 0u;
                if (checked) out.has_checked_overflow = true;
                return EmitInstr(
                    MakeInstr(op, dst_dt, lreg, rreg, 0u, fl, dec_w, 0LL, dec_s), out_reg);
            }
        }
        return Fail(static_cast<int32_t>(TQEX_EXPR_ERR_UNSUPPORTED),
                    "unsupported scalar function in expr program: " + fn.function.name);
    }

    bool LowerCase(const BoundCaseExpression &ce, uint8_t &out_reg) {
        TqexTcrDType dst_dt = TQEX_TCR_I64;
        uint8_t dec_w = 0, dec_s = 0;
        if (!MapTypeOrFail(ce.return_type, dst_dt, dec_w, dec_s, "CASE")) return false;
        if (dst_dt == TQEX_TCR_VARCHAR) out.produces_varchar = true;

        // Canonical DuckDB NULLIF(a, b): CASE WHEN (a = b) THEN [CAST(]NULL[)] ELSE a END.
        if (ce.case_checks.size() == 1 && ce.else_expr &&
            ce.case_checks[0].when_expr && ce.case_checks[0].then_expr &&
            ce.case_checks[0].when_expr->GetExpressionClass() == ExpressionClass::BOUND_COMPARISON &&
            IsNullConstExpr(*ce.case_checks[0].then_expr)) {
            const BoundComparisonExpression &cmp =
                ce.case_checks[0].when_expr->Cast<BoundComparisonExpression>();
            if (cmp.GetExpressionType() == ExpressionType::COMPARE_EQUAL &&
                cmp.left && cmp.right && ce.else_expr->Equals(*cmp.left)) {
                uint8_t lreg = 0, rreg = 0;
                if (!LowerNode(*cmp.left, lreg) || !LowerNode(*cmp.right, rreg)) return false;
                return EmitInstr(
                    MakeInstr(TQEX_EOP_NULLIF, dst_dt, lreg, rreg, 0u, 0u, dec_w, 0LL, dec_s),
                    out_reg);
            }
        }

        uint8_t cur_reg = 0;
        if (ce.else_expr) {
            if (!LowerNode(*ce.else_expr, cur_reg)) return false;
        } else {
            if (!EmitNullConst(ce.return_type, cur_reg)) return false;
        }
        for (size_t rev = ce.case_checks.size(); rev > 0; --rev) {
            const BoundCaseCheck &chk = ce.case_checks[rev - 1u];
            if (!chk.when_expr || !chk.then_expr) {
                return Fail(static_cast<int32_t>(TQEX_EXPR_ERR_UNSUPPORTED), "malformed CASE branch");
            }
            uint8_t cond_r = 0, then_r = 0;
            if (!LowerNode(*chk.when_expr, cond_r) || !LowerNode(*chk.then_expr, then_r)) return false;
            if (!EmitInstr(MakeInstr(TQEX_EOP_CASE_WHEN, dst_dt, cond_r, then_r, cur_reg,
                                     0u, dec_w, 0LL, dec_s),
                           cur_reg)) {
                return false;
            }
        }
        out_reg = cur_reg;
        return true;
    }

    bool LowerOperator(const BoundOperatorExpression &op_expr, uint8_t &out_reg) {
        TqexTcrDType dst_dt = TQEX_TCR_BOOL;
        uint8_t dec_w = 0, dec_s = 0;
        if (!MapTypeOrFail(op_expr.return_type, dst_dt, dec_w, dec_s, "operator")) return false;
        if (dst_dt == TQEX_TCR_VARCHAR) out.produces_varchar = true;

        const ExpressionType et = op_expr.GetExpressionType();
        if (et == ExpressionType::OPERATOR_NOT || et == ExpressionType::OPERATOR_IS_NULL ||
            et == ExpressionType::OPERATOR_IS_NOT_NULL) {
            if (op_expr.children.size() != 1) {
                return Fail(static_cast<int32_t>(TQEX_EXPR_ERR_UNSUPPORTED), "unary op expects 1 child");
            }
            uint8_t sreg = 0;
            if (!LowerNode(*op_expr.children[0], sreg)) return false;
            const TqexExprOp eop = (et == ExpressionType::OPERATOR_NOT) ? TQEX_EOP_NOT
                                 : (et == ExpressionType::OPERATOR_IS_NULL) ? TQEX_EOP_IS_NULL
                                                                            : TQEX_EOP_IS_NOT_NULL;
            return EmitInstr(MakeInstr(eop, TQEX_TCR_BOOL, sreg), out_reg);
        }
        if (et == ExpressionType::OPERATOR_COALESCE) {
            if (op_expr.children.empty()) {
                return Fail(static_cast<int32_t>(TQEX_EXPR_ERR_UNSUPPORTED), "empty COALESCE");
            }
            uint8_t cur_r = 0;
            if (!LowerNode(*op_expr.children[0], cur_r)) return false;
            for (size_t i = 1; i < op_expr.children.size(); ++i) {
                uint8_t rr = 0;
                if (!LowerNode(*op_expr.children[i], rr)) return false;
                if (!EmitInstr(MakeInstr(TQEX_EOP_COALESCE, dst_dt, cur_r, rr, 0u, 0u,
                                         dec_w, 0LL, dec_s),
                               cur_r)) {
                    return false;
                }
            }
            out_reg = cur_r;
            return true;
        }
        if (et == ExpressionType::OPERATOR_NULLIF && op_expr.children.size() == 2) {
            uint8_t lr = 0, rr = 0;
            if (!LowerNode(*op_expr.children[0], lr) || !LowerNode(*op_expr.children[1], rr)) {
                return false;
            }
            return EmitInstr(
                MakeInstr(TQEX_EOP_NULLIF, dst_dt, lr, rr, 0u, 0u, dec_w, 0LL, dec_s), out_reg);
        }
        return Fail(static_cast<int32_t>(TQEX_EXPR_ERR_UNSUPPORTED),
                    "unsupported BoundOperatorExpression type");
    }

    bool LowerCast(const BoundCastExpression &ce, uint8_t &out_reg) {
        if (ce.try_cast) {
            return Fail(static_cast<int32_t>(TQEX_EXPR_ERR_UNSUPPORTED), "TRY_CAST unsupported");
        }
        TqexTcrDType dst_dt = TQEX_TCR_I64, src_dt = TQEX_TCR_I64;
        uint8_t dw = 0, ds = 0, sw = 0, ss = 0;
        if (!MapTypeOrFail(ce.return_type, dst_dt, dw, ds, "CAST target") ||
            !MapTypeOrFail(ce.child->return_type, src_dt, sw, ss, "CAST source")) {
            return false;
        }
        uint8_t creg = 0;
        if (!LowerNode(*ce.child, creg)) return false;
        if (ce.return_type == ce.child->return_type) {
            out_reg = creg;
            return true;
        }
        if (dst_dt == TQEX_TCR_VARCHAR) out.produces_varchar = true;
        const uint8_t fl = IsAnyIntOrDec(ce.return_type)
                               ? static_cast<uint8_t>(TQEX_EXPR_INSTR_FLAG_CHECKED_OVERFLOW)
                               : 0u;
        if (fl != 0u) out.has_checked_overflow = true;
        const uint64_t meta = (static_cast<uint64_t>(dw) << 32u) | static_cast<uint64_t>(ds);
        return EmitInstr(MakeInstr(TQEX_EOP_CAST, dst_dt, creg, 0u, 0u, fl,
                                   static_cast<uint8_t>(src_dt), ss, meta),
                         out_reg);
    }

    bool LowerNode(const Expression &expr, uint8_t &out_reg) {
        switch (expr.GetExpressionClass()) {
        case ExpressionClass::BOUND_COLUMN_REF:
        case ExpressionClass::BOUND_REF: {
            uint8_t idx = 0;
            if (!FindOrAddInputColumn(expr, idx)) return false;
            const ExprInputColumn &info = out.inputs[idx];
            return EmitInstr(MakeInstr(TQEX_EOP_COLUMN, info.tcr_dtype, idx, 0u, 0u, 0u,
                                       info.decimal_width, 0LL, info.decimal_scale),
                             out_reg);
        }
        case ExpressionClass::BOUND_CONSTANT:
            return LowerConstant(expr.Cast<BoundConstantExpression>(), out_reg);
        case ExpressionClass::BOUND_FUNCTION:
            return LowerFunction(expr.Cast<BoundFunctionExpression>(), out_reg);
        case ExpressionClass::BOUND_COMPARISON: {
            const BoundComparisonExpression &cmp = expr.Cast<BoundComparisonExpression>();
            TqexExprOp eop = TQEX_EOP_EQUAL;
            TqexStringOpKind sop = TQEX_STR_OP_EQ;
            if (!TryMapCmpOp(cmp.GetExpressionType(), eop, sop)) {
                return Fail(static_cast<int32_t>(TQEX_EXPR_ERR_UNSUPPORTED), "unsupported compare");
            }
            if (cmp.left->return_type.id() == LogicalTypeId::VARCHAR ||
                cmp.right->return_type.id() == LogicalTypeId::VARCHAR) {
                return LowerStringComparison(cmp, sop, out_reg);
            }
            uint8_t lr = 0, rr = 0;
            if (!LowerNode(*cmp.left, lr) || !LowerNode(*cmp.right, rr)) return false;
            return EmitInstr(MakeInstr(eop, TQEX_TCR_BOOL, lr, rr), out_reg);
        }
        case ExpressionClass::BOUND_BETWEEN: {
            const BoundBetweenExpression &b = expr.Cast<BoundBetweenExpression>();
            uint8_t ir = 0, lor = 0, hir = 0, c1 = 0, c2 = 0;
            if (!LowerNode(*b.input, ir) || !LowerNode(*b.lower, lor) || !LowerNode(*b.upper, hir)) {
                return false;
            }
            const TqexExprOp lo_op = b.lower_inclusive ? TQEX_EOP_GREATER_THAN_OR_EQUAL : TQEX_EOP_GREATER_THAN;
            const TqexExprOp hi_op = b.upper_inclusive ? TQEX_EOP_LESS_THAN_OR_EQUAL : TQEX_EOP_LESS_THAN;
            if (!EmitInstr(MakeInstr(lo_op, TQEX_TCR_BOOL, ir, lor), c1) ||
                !EmitInstr(MakeInstr(hi_op, TQEX_TCR_BOOL, ir, hir), c2)) {
                return false;
            }
            return EmitInstr(MakeInstr(TQEX_EOP_AND, TQEX_TCR_BOOL, c1, c2), out_reg);
        }
        case ExpressionClass::BOUND_CONJUNCTION: {
            const BoundConjunctionExpression &conj = expr.Cast<BoundConjunctionExpression>();
            if (conj.children.empty()) {
                return Fail(static_cast<int32_t>(TQEX_EXPR_ERR_UNSUPPORTED), "empty conjunction");
            }
            const TqexExprOp op = (conj.GetExpressionType() == ExpressionType::CONJUNCTION_AND)
                                      ? TQEX_EOP_AND : TQEX_EOP_OR;
            uint8_t cur_r = 0;
            if (!LowerNode(*conj.children[0], cur_r)) return false;
            for (size_t i = 1; i < conj.children.size(); ++i) {
                uint8_t rr = 0;
                if (!LowerNode(*conj.children[i], rr)) return false;
                if (!EmitInstr(MakeInstr(op, TQEX_TCR_BOOL, cur_r, rr), cur_r)) return false;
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
            return Fail(static_cast<int32_t>(TQEX_EXPR_ERR_UNSUPPORTED),
                        "unsupported DuckDB expression class");
        }
    }

    void FinalizeProgram(uint8_t root_ssa, const LogicalType &root_type) {
        const uint16_t n = out.program.num_instructions;
        uint16_t last_use[TQEX_EXPR_MAX_INSTRUCTIONS];
        for (uint16_t i = 0; i < n; ++i) last_use[i] = i;
        for (uint16_t i = 0; i < n; ++i) {
            const TqexExprInstr &ins = out.program.instructions[i];
            const int arity = GetRegArity(ins);
            if (arity >= 1 && ins.src0_reg < n) last_use[ins.src0_reg] = i;
            if (arity >= 2 && ins.src1_reg < n) last_use[ins.src1_reg] = i;
            if (arity >= 3 && ins.src2_reg < n) last_use[ins.src2_reg] = i;
        }
        if (root_ssa < n) last_use[root_ssa] = n;

        uint8_t ssa_to_phys[TQEX_EXPR_MAX_INSTRUCTIONS];
        std::memset(ssa_to_phys, 0, sizeof(ssa_to_phys));
        uint64_t live_mask = 0ULL;
        uint8_t max_live = 0u;
        for (uint16_t i = 0; i < n; ++i) {
            TqexExprInstr &ins = out.program.instructions[i];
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

        TqexTcrDType out_dt = TQEX_TCR_I64;
        uint8_t dw = 0, ds = 0;
        ExprProgramLowerer::TryMapLogicalTypeToTcrDType(root_type, out_dt, dw, ds);
        if (out_dt == TQEX_TCR_VARCHAR) out.produces_varchar = true;
        if (out_dt == TQEX_TCR_I128) out.uses_int128 = true;

        out.program.output_reg = (root_ssa < n) ? ssa_to_phys[root_ssa] : 0u;
        out.program.output_dtype = static_cast<uint8_t>(out_dt);
        out.program.num_inputs = static_cast<uint8_t>(out.inputs.size());
        out.program.max_live_regs = max_live;
        out.program.collation_is_non_binary = 0u;
        out.program.flags = (out.uses_int128 ? TQEX_EXPR_PROG_FLAG_USES_INT128 : 0u) |
                            (out.produces_varchar ? TQEX_EXPR_PROG_FLAG_PRODUCES_VARCHAR : 0u);

        ClassifyProgramShape();
        out.recommended_expr_variant = ExprProgramLowerer::RecommendExprVariant(
            out.program, opts, out.is_pure_affine, out.matches_aot_template);
        out.recommended_string_variant =
            out.string_ops.empty() ? TQEX_STR_VARIANT_AUTO : out.string_ops[0].recommended_variant;
        for (size_t i = 0; i < out.string_ops.size(); ++i) out.string_ops[i].SyncPointers();
        out.ok = true;
        out.fail_code = static_cast<int32_t>(TQEX_EXPR_OK);
        out.error.clear();
    }

private:
    void ClassifyProgramShape() {
        bool pure_affine = (out.program.num_instructions > 0);
        bool has_case = false, has_year = false, has_trunc = false;
        bool has_dec_mul = false, has_dec_arith = false, has_non_aot = false;
        for (uint16_t i = 0; i < out.program.num_instructions; ++i) {
            const TqexExprOp op = static_cast<TqexExprOp>(out.program.instructions[i].opcode);
            if (op == TQEX_EOP_COLUMN || op == TQEX_EOP_CONSTANT || op == TQEX_EOP_ADD ||
                op == TQEX_EOP_SUBTRACT || op == TQEX_EOP_MULTIPLY || op == TQEX_EOP_NEG ||
                op == TQEX_EOP_CAST) {
                continue;
            }
            if (op == TQEX_EOP_DECIMAL_ADD || op == TQEX_EOP_DECIMAL_SUBTRACT) {
                has_dec_arith = true; continue;
            }
            if (op == TQEX_EOP_DECIMAL_MULTIPLY) {
                has_dec_arith = true; has_dec_mul = true; continue;
            }
            pure_affine = false;
            if (op == TQEX_EOP_CASE_WHEN) has_case = true;
            else if (op == TQEX_EOP_EXTRACT_YEAR) has_year = true;
            else if (op == TQEX_EOP_DATE_TRUNC_MINUTE) has_trunc = true;
            else if (op != TQEX_EOP_STRING_PRED_REF &&
                     !(op >= TQEX_EOP_EQUAL && op <= TQEX_EOP_NOT)) {
                has_non_aot = true;
            }
        }
        out.is_pure_affine = pure_affine && !out.uses_int128 && !out.produces_varchar;
        out.matches_aot_template = false;
        out.aot_template_id = -1;
        if (!out.uses_int128 && !out.produces_varchar && !has_non_aot) {
            if (has_year && !has_case) {
                out.matches_aot_template = true; out.aot_template_id = TQEX_AOT_TEMPORAL_EXTRACT_YEAR;
            } else if (has_trunc && !has_case) {
                out.matches_aot_template = true; out.aot_template_id = TQEX_AOT_TEMPORAL_DATE_TRUNC_MIN;
            } else if (has_dec_mul && !has_case) {
                out.matches_aot_template = true; out.aot_template_id = TQEX_AOT_DECIMAL_DISCOUNT_REVENUE;
            } else if (has_case && (has_dec_arith || !out.string_ops.empty() ||
                                    opts.is_aggregate_sum_input ||
                                    opts.site == ExprLoweringSite::AGG_INPUT)) {
                out.matches_aot_template = true; out.aot_template_id = TQEX_AOT_CONDITIONAL_AFFINE_SUM;
            }
        }
    }

    const ExprLoweringOptions &opts;
    LoweredExprProgram &out;
};

} // namespace

// ---------------------------------------------------------------------------
// Public API Implementations
// ---------------------------------------------------------------------------

namespace {

bool IsAllowedCaptureEscapeChar(char c) {
    return c == '.' || c == '/' || c == '-' || c == '?' ||
           c == ':' || c == '\\' || c == '_' || c == '@' || c == '+';
}

bool IsRegexMetaChar(char c) {
    return c == '[' || c == ']' || c == '(' || c == ')' ||
           c == '*' || c == '+' || c == '{' || c == '}' ||
           c == '|' || c == '.' || c == '^' || c == '$' ||
           c == '?' || c == '\\';
}

bool ReadCaptureLiteralByte(const std::string &pat, size_t &pos, size_t limit,
                            uint8_t &out_byte) {
    if (pos >= limit) return false;
    if (pat[pos] == '\\') {
        if (pos + 1 >= limit || !IsAllowedCaptureEscapeChar(pat[pos + 1])) return false;
        out_byte = static_cast<uint8_t>(pat[pos + 1]);
        pos += 2;
        return true;
    }
    if (IsRegexMetaChar(pat[pos])) return false;
    out_byte = static_cast<uint8_t>(pat[pos]);
    pos += 1;
    return true;
}

} // namespace

bool ParseAnchoredDelimitedCapture(const std::string &pattern,
                                   const std::string &replacement,
                                   TqexDelimitedCaptureSpec &out_spec) {
    std::memset(&out_spec, 0, sizeof(out_spec));
    if (replacement != "\\1") return false;
    const size_t n = pattern.size();
    if (n < 12 || pattern[0] != '^' ||
        pattern[n - 3] != '.' || pattern[n - 2] != '*' || pattern[n - 1] != '$') {
        return false;
    }
    const size_t end = n - 3;
    size_t pos = 1;

    // 1. Parse <prefix_seq>: 0..32 literal bytes with 0..2 optional single-char '?' quantifiers.
    struct PrefixTok {
        uint8_t ch;
        bool opt;
    };
    PrefixTok toks[32];
    size_t tok_count = 0;
    size_t opt_indices[2] = {0, 0};
    size_t opt_count = 0;
    while (pos < end && pattern[pos] != '(') {
        uint8_t b = 0;
        if (!ReadCaptureLiteralByte(pattern, pos, end, b)) return false;
        if (tok_count >= 32) return false;
        bool is_opt = false;
        if (pos < end && pattern[pos] == '?') {
            if (opt_count >= 2) return false;
            is_opt = true;
            opt_indices[opt_count++] = tok_count;
            pos += 1;
        }
        toks[tok_count].ch = b;
        toks[tok_count].opt = is_opt;
        ++tok_count;
    }
    if (pos >= end || pattern[pos] != '(') return false;

    // 2. Parse optional non-capturing literal group (?:<opt_lit>)? (1..16 literal bytes).
    uint8_t opt_bytes[16];
    uint8_t opt_len = 0;
    if (pos + 3 <= end && pattern[pos] == '(' && pattern[pos + 1] == '?' &&
        pattern[pos + 2] == ':') {
        pos += 3;
        while (pos < end && pattern[pos] != ')') {
            uint8_t b = 0;
            if (!ReadCaptureLiteralByte(pattern, pos, end, b)) return false;
            if (opt_len >= 16) return false;
            opt_bytes[opt_len++] = b;
        }
        if (opt_len == 0 || pos + 2 > end || pattern[pos] != ')' || pattern[pos + 1] != '?') {
            return false;
        }
        pos += 2;
    }

    // 3. Parse capture group ([^<stop_char>]+).
    if (pos + 3 >= end || pattern[pos] != '(' || pattern[pos + 1] != '[' ||
        pattern[pos + 2] != '^') {
        return false;
    }
    pos += 3;
    uint8_t stop_byte = 0;
    if (pos < end && pattern[pos] == '\\') {
        if (pos + 1 >= end || !IsAllowedCaptureEscapeChar(pattern[pos + 1])) return false;
        stop_byte = static_cast<uint8_t>(pattern[pos + 1]);
        pos += 2;
    } else if (pos < end) {
        const char c = pattern[pos];
        if (c == ']' || c == '[' || c == '^' || c == '\\') return false;
        stop_byte = static_cast<uint8_t>(c);
        pos += 1;
    } else {
        return false;
    }
    if (stop_byte < 0x01u || stop_byte > 0x7Fu || stop_byte == static_cast<uint8_t>('\n')) {
        return false;
    }
    if (pos + 3 > end || pattern[pos] != ']' || pattern[pos + 1] != '+' ||
        pattern[pos + 2] != ')') {
        return false;
    }
    pos += 3;

    // 4. Trailing literal delimiter immediately before .*$ must equal <stop_char>.
    uint8_t delim_byte = 0;
    if (!ReadCaptureLiteralByte(pattern, pos, end, delim_byte)) return false;
    if (delim_byte != stop_byte || pos != end) return false;

    // 5. Reject <opt_lit> containing <stop_char> or newline (required for O(n) RE2 equivalence).
    for (uint8_t i = 0; i < opt_len; ++i) {
        if (opt_bytes[i] == stop_byte || opt_bytes[i] == static_cast<uint8_t>('\n')) {
            return false;
        }
    }

    // 6. Expand <prefix_seq> in RE2 leftmost-greedy priority (1..4 exact literal prefixes).
    const unsigned combos = 1u << opt_count;
    uint8_t out_count = 0;
    for (int mask = static_cast<int>(combos) - 1; mask >= 0; --mask) {
        uint8_t buf[32];
        uint8_t len = 0;
        for (size_t i = 0; i < tok_count; ++i) {
            bool keep = true;
            if (toks[i].opt) {
                for (size_t k = 0; k < opt_count; ++k) {
                    if (opt_indices[k] == i) {
                        const unsigned bit = 1u << (opt_count - 1u - k);
                        keep = ((static_cast<unsigned>(mask) & bit) != 0u);
                        break;
                    }
                }
            }
            if (keep) {
                if (len >= 32) return false;
                buf[len++] = toks[i].ch;
            }
        }
        bool dup = false;
        for (uint8_t p = 0; p < out_count; ++p) {
            if (out_spec.prefix_lens[p] == len &&
                (len == 0 || std::memcmp(out_spec.prefixes[p], buf, len) == 0)) {
                dup = true;
                break;
            }
        }
        if (!dup) {
            out_spec.prefix_lens[out_count] = len;
            if (len > 0) std::memcpy(out_spec.prefixes[out_count], buf, len);
            ++out_count;
        }
    }
    if (out_count == 0 || out_count > 4) return false;
    out_spec.num_prefixes = out_count;
    out_spec.opt_prefix_len = opt_len;
    if (opt_len > 0) std::memcpy(out_spec.opt_prefix, opt_bytes, opt_len);
    out_spec.stop_char = stop_byte;
    out_spec.flags = 0u;
    return true;
}

bool IsDefaultUrlCaptureSpec(const TqexDelimitedCaptureSpec &spec) {
    return spec.num_prefixes == 2u &&
           spec.prefix_lens[0] == 8u &&
           std::memcmp(spec.prefixes[0], "https://", 8) == 0 &&
           spec.prefix_lens[1] == 7u &&
           std::memcmp(spec.prefixes[1], "http://", 7) == 0 &&
           spec.opt_prefix_len == 4u &&
           std::memcmp(spec.opt_prefix, "www.", 4) == 0 &&
           spec.stop_char == static_cast<uint8_t>('/') &&
           spec.flags == 0u;
}

bool DelimitedCaptureSpecEquals(const TqexDelimitedCaptureSpec &a,
                                const TqexDelimitedCaptureSpec &b) {
    if (a.num_prefixes != b.num_prefixes ||
        a.opt_prefix_len != b.opt_prefix_len ||
        a.stop_char != b.stop_char ||
        a.flags != b.flags) {
        return false;
    }
    if (a.opt_prefix_len > 0u &&
        std::memcmp(a.opt_prefix, b.opt_prefix, a.opt_prefix_len) != 0) {
        return false;
    }
    for (uint8_t i = 0; i < a.num_prefixes && i < 4u; ++i) {
        if (a.prefix_lens[i] != b.prefix_lens[i]) return false;
        if (a.prefix_lens[i] > 0u &&
            std::memcmp(a.prefixes[i], b.prefixes[i], a.prefix_lens[i]) != 0) {
            return false;
        }
    }
    return true;
}

const char *ExprVariantHintToRegistryId(TqexExprVariantHint hint) {
    switch (hint) {
    case TQEX_EXPR_VARIANT_E1_LIFT: return "expr.e1_lift";
    case TQEX_EXPR_VARIANT_E2_TILELANG_AOT: return "expr.e2_tilelang_aot";
    case TQEX_EXPR_VARIANT_E3_BYTECODE_VM: return "expr.e3_bytecode_vm";
    case TQEX_EXPR_VARIANT_E4_MICROTILE: return "expr.e4_microtile";
    default: return "expr.e3_bytecode_vm";
    }
}

const char *StringVariantHintToRegistryId(TqexStringVariantHint hint) {
    switch (hint) {
    case TQEX_STR_VARIANT_S1_COMPRESSED: return "str.s1_compressed";
    case TQEX_STR_VARIANT_S2_TCR_FLAT: return "str.s2_tcr_flat";
    case TQEX_STR_VARIANT_S3_RADIX257: return "str.s3_radix257";
    case TQEX_STR_VARIANT_S4_LEX_DICT_LUT: return "str.s4_lex_dict_lut";
    case TQEX_STR_VARIANT_S5_BLOOM_TOPK: return "str.s5_bloom_topk";
    default: return "str.s2_tcr_flat";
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

bool ExprProgramLowerer::TryMapLogicalTypeToTcrDType(const LogicalType &type,
                                                     TqexTcrDType &out_dtype,
                                                     uint8_t &out_w,
                                                     uint8_t &out_s) {
    out_w = 0u; out_s = 0u;
    switch (type.id()) {
    case LogicalTypeId::BOOLEAN: out_dtype = TQEX_TCR_BOOL; return true;
    case LogicalTypeId::TINYINT: out_dtype = TQEX_TCR_I8; return true;
    case LogicalTypeId::SMALLINT: out_dtype = TQEX_TCR_I16; return true;
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::DATE: out_dtype = TQEX_TCR_I32; return true;
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_TZ:
    case LogicalTypeId::SQLNULL: out_dtype = TQEX_TCR_I64; return true;
    case LogicalTypeId::UTINYINT: out_dtype = TQEX_TCR_U8; return true;
    case LogicalTypeId::USMALLINT: out_dtype = TQEX_TCR_U16; return true;
    case LogicalTypeId::UINTEGER: out_dtype = TQEX_TCR_U32; return true;
    case LogicalTypeId::UBIGINT: out_dtype = TQEX_TCR_U64; return true;
    case LogicalTypeId::FLOAT: out_dtype = TQEX_TCR_F32; return true;
    case LogicalTypeId::DOUBLE: out_dtype = TQEX_TCR_F64; return true;
    case LogicalTypeId::VARCHAR: out_dtype = TQEX_TCR_VARCHAR; return true;
    case LogicalTypeId::HUGEINT: out_dtype = TQEX_TCR_I128; return true;
    case LogicalTypeId::DECIMAL:
        out_w = DecimalType::GetWidth(type);
        out_s = DecimalType::GetScale(type);
        out_dtype = (out_w <= 18u) ? TQEX_TCR_I64 : TQEX_TCR_I128;
        return true;
    default:
        return false;
    }
}

bool ExprProgramLowerer::ParseLikePattern(const std::string &pattern, bool negated,
                                          bool collation_is_non_binary,
                                          LoweredStringOp &out_op,
                                          int32_t &fail_code, std::string &error) {
    out_op = LoweredStringOp();
    out_op.has_like_desc = true;
    out_op.like_desc.negated = negated ? 1u : 0u;
    out_op.like_desc.collation_is_non_binary = collation_is_non_binary ? 1u : 0u;
    if (collation_is_non_binary) {
        fail_code = static_cast<int32_t>(TQEX_STRING_ERR_NON_BINARY_COLLATION);
        error = "UNSUPPORTED_COLLATION: LIKE requires binary VARCHAR collation";
        return false;
    }

    const size_t n = pattern.size();
    out_op.like_desc.anchored_start = (n > 0 && pattern[0] == '%') ? 0u : 1u;
    out_op.like_desc.anchored_end = (n > 0 && pattern[n - 1u] == '%') ? 0u : 1u;

    uint32_t segs = 0u;
    bool has_under = false;
    for (size_t pos = 0u; pos < n;) {
        while (pos < n && pattern[pos] == '%') ++pos;
        if (pos >= n) break;
        size_t end = pos;
        while (end < n && pattern[end] != '%') {
            if (pattern[end] == '_') has_under = true;
            ++end;
        }
        if (segs >= TQEX_STRING_LIKE_MAX_SEGMENTS) {
            fail_code = static_cast<int32_t>(TQEX_STRING_ERR_UNSUPPORTED_OP);
            error = "LIKE pattern exceeds TQEX_STRING_LIKE_MAX_SEGMENTS (16)";
            return false;
        }
        out_op.like_desc.seg_offsets[segs] = static_cast<uint32_t>(out_op.pattern_storage.size());
        out_op.like_desc.seg_lengths[segs] = static_cast<uint32_t>(end - pos);
        for (size_t k = pos; k < end; ++k) {
            const uint8_t ch = static_cast<uint8_t>(pattern[k]);
            out_op.pattern_storage.push_back(ch);
            out_op.wildcard_storage.push_back(ch == static_cast<uint8_t>('_') ? 1u : 0u);
        }
        ++segs;
        pos = end;
    }
    out_op.like_desc.num_segments = segs;
    out_op.has_wildcard = has_under;
    out_op.SyncPointers();

    if (!has_under && segs == 1u) {
        if (out_op.like_desc.anchored_start && out_op.like_desc.anchored_end) {
            out_op.op_kind = negated ? TQEX_STR_OP_NEQ : TQEX_STR_OP_EQ;
        } else if (out_op.like_desc.anchored_start) {
            out_op.op_kind = TQEX_STR_OP_PREFIX;
        } else if (out_op.like_desc.anchored_end) {
            out_op.op_kind = TQEX_STR_OP_SUFFIX;
        } else {
            out_op.op_kind = TQEX_STR_OP_CONTAINS;
        }
    } else {
        out_op.op_kind = TQEX_STR_OP_LIKE_MULTI_PERCENT;
    }
    fail_code = static_cast<int32_t>(TQEX_STRING_OK);
    error.clear();
    return true;
}

TqexExprVariantHint ExprProgramLowerer::RecommendExprVariant(
    const TqexExprProgramDesc &program, const ExprLoweringOptions &options,
    bool is_pure_affine, bool matches_aot_template) {
    if (program.max_live_regs > TQEX_EXPR_MAX_REGISTERS ||
        (program.flags & TQEX_EXPR_PROG_FLAG_USES_INT128) != 0u ||
        (program.flags & TQEX_EXPR_PROG_FLAG_PRODUCES_VARCHAR) != 0u) {
        return TQEX_EXPR_VARIANT_E4_MICROTILE;
    }
    if (is_pure_affine &&
        (options.is_compressed_storage || options.is_rle_or_dict_encoded ||
         options.is_aggregate_sum_input || options.site == ExprLoweringSite::AGG_INPUT)) {
        return TQEX_EXPR_VARIANT_E1_LIFT;
    }
    return matches_aot_template ? TQEX_EXPR_VARIANT_E2_TILELANG_AOT
                                : TQEX_EXPR_VARIANT_E3_BYTECODE_VM;
}

TqexStringVariantHint ExprProgramLowerer::RecommendStringVariant(
    const LoweredStringOp &op, const ExprLoweringOptions &options) {
    if (op.op_kind == TQEX_STR_OP_BLOOM_TOPK_GROUP) return TQEX_STR_VARIANT_S5_BLOOM_TOPK;
    if (op.op_kind == TQEX_STR_OP_RADIX257_KEY || op.op_kind == TQEX_STR_OP_PREFIX64_KEY) {
        return TQEX_STR_VARIANT_S3_RADIX257;
    }
    if (options.has_lex_dictionary) return TQEX_STR_VARIANT_S4_LEX_DICT_LUT;
    if (options.is_compressed_storage &&
        (op.op_kind == TQEX_STR_OP_EQ || op.op_kind == TQEX_STR_OP_NEQ ||
         op.op_kind == TQEX_STR_OP_CONTAINS || op.op_kind == TQEX_STR_OP_PREFIX ||
         op.op_kind == TQEX_STR_OP_SUFFIX || op.op_kind == TQEX_STR_OP_LIKE_MULTI_PERCENT ||
         op.op_kind == TQEX_STR_OP_STRLEN_BYTES || op.op_kind == TQEX_STR_OP_LENGTH_UTF8 ||
         op.op_kind == TQEX_STR_OP_HOST_EXTRACT)) {
        return TQEX_STR_VARIANT_S1_COMPRESSED;
    }
    return TQEX_STR_VARIANT_S2_TCR_FLAT;
}

LoweredExprProgram ExprProgramLowerer::LowerExpression(
    const Expression &expr, const ExprLoweringOptions &options) {
    RegisterStringExprEngineVariants();
    LoweredExprProgram result;
    result.site = options.site;
    if (FailIfNonBinaryCollation(expr, result)) return result;
    LoweringBuilder builder(options, result);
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
        result.fail_code = static_cast<int32_t>(TQEX_EXPR_ERR_INVALID_ARG);
        result.error = "predicate conjunction list is empty";
        return result;
    }
    for (size_t i = 0; i < predicates.size(); ++i) {
        if (!predicates[i]) {
            result.fail_code = static_cast<int32_t>(TQEX_EXPR_ERR_INVALID_ARG);
            result.error = "null predicate expression in conjunction";
            return result;
        }
        if (FailIfNonBinaryCollation(*predicates[i], result)) return result;
    }
    LoweringBuilder builder(options, result);
    uint8_t cur_reg = 0;
    if (!builder.LowerNode(*predicates[0], cur_reg)) return result;
    for (size_t i = 1; i < predicates.size(); ++i) {
        uint8_t rhs_reg = 0;
        if (!builder.LowerNode(*predicates[i], rhs_reg)) return result;
        if (!builder.EmitInstr(MakeInstr(TQEX_EOP_AND, TQEX_TCR_BOOL, cur_reg, rhs_reg), cur_reg)) {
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
        const std::string fn = StringUtil::Lower(bagg.function.name);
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
        empty_res.fail_code = static_cast<int32_t>(TQEX_EXPR_ERR_INVALID_ARG);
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
        empty_res.fail_code = static_cast<int32_t>(TQEX_EXPR_ERR_INVALID_ARG);
        empty_res.error = "LogicalAnyJoin condition is null";
        return empty_res;
    }
    return LowerExpression(*join.condition, eff);
}

void MapExprEngineStatusToDuckDBException(int32_t status, const std::string &context) {
    if (status == static_cast<int32_t>(TQEX_EXPR_OK)) return;
    const std::string sfx = context.empty() ? std::string() : (" (" + context + ")");
    switch (static_cast<TqexExprStatus>(status)) {
    case TQEX_EXPR_OVERFLOW_OUT_OF_RANGE:
        throw OutOfRangeException("TQEX expression arithmetic overflow out of range" + sfx);
    case TQEX_EXPR_ERR_NON_BINARY_COLLATION:
        throw NotImplementedException(
            "UNSUPPORTED_COLLATION: non-binary VARCHAR collation is fail-closed" + sfx);
    case TQEX_EXPR_ERR_UNSUPPORTED:
        throw NotImplementedException("UNSUPPORTED_OPERATION: unsupported native expression" + sfx);
    case TQEX_EXPR_ERR_PROGRAM_TOO_LARGE:
        throw NotImplementedException(
            "UNSUPPORTED_OPERATION: expression program exceeds 2 KB / 64 instruction limit" + sfx);
    case TQEX_EXPR_ERR_INVALID_ARG:
        throw InvalidInputException("TQEX expression engine invalid argument" + sfx);
    case TQEX_EXPR_ERR_DEVICE_ALLOC:
        throw ExecutorException("TQEX expression engine GPU device allocation failed" + sfx);
    case TQEX_EXPR_ERR_KERNEL_LAUNCH:
        throw ExecutorException("TQEX expression engine GPU kernel launch failed" + sfx);
    default:
        throw ExecutorException("TQEX expression engine failed with status " +
                                std::to_string(status) + sfx);
    }
}

void MapStringEngineStatusToDuckDBException(int32_t status, const std::string &context) {
    if (status == static_cast<int32_t>(TQEX_STRING_OK)) return;
    const std::string sfx = context.empty() ? std::string() : (" (" + context + ")");
    switch (static_cast<TqexStringStatus>(status)) {
    case TQEX_STRING_ERR_NON_BINARY_COLLATION:
        throw NotImplementedException(
            "UNSUPPORTED_COLLATION: non-binary VARCHAR collation is fail-closed" + sfx);
    case TQEX_STRING_ERR_UNSUPPORTED_OP:
        throw NotImplementedException("UNSUPPORTED_OPERATION: unsupported native string op" + sfx);
    case TQEX_STRING_ERR_INVALID_ARG:
        throw InvalidInputException("TQEX string engine invalid argument" + sfx);
    case TQEX_STRING_ERR_DEVICE_ALLOC:
        throw ExecutorException("TQEX string engine GPU device allocation failed" + sfx);
    case TQEX_STRING_ERR_KERNEL_LAUNCH:
        throw ExecutorException("TQEX string engine GPU kernel launch failed" + sfx);
    case TQEX_STRING_ERR_BUFFER_TOO_SMALL:
        throw ExecutorException("TQEX string engine output buffer too small" + sfx);
    default:
        throw ExecutorException("TQEX string engine failed with status " +
                                std::to_string(status) + sfx);
    }
}

} // namespace tqex
} // namespace duckdb
