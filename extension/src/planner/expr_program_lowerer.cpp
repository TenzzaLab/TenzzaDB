// SPDX-License-Identifier: Apache-2.0
// DuckDB 1.3.0 C++11 expression DAG lowerer into compact <2 KB TenzzaExprProgramDesc,
// extracted LoweredStringOp descriptors, mandatory binary-collation guard,
// and E1..E4 / S1..S5 variant recommendation.

#include "planner/expr_program_lowerer.hpp"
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
    return EmitInstr(
        MakeExprInstr(TENZZA_EOP_CONSTANT, dtype, 0u, 0u, 0u,
                      static_cast<uint8_t>(TENZZA_EXPR_INSTR_FLAG_CONST_NULL), dw, 0LL, ds),
        out_reg);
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
    uint8_t lreg = 0, rreg = 0;
    if (!LowerNode(*cmp.left, lreg) || !LowerNode(*cmp.right, rreg)) return false;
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
            const bool no_active_escape =
                esc.empty() || (esc.size() == 1u && pat.find(esc[0]) == std::string::npos);
            if (no_active_escape && IsDirectColumnExpr(*fn.children[0])) {
                handled = true;
                uint8_t col_idx = 0;
                if (!FindOrAddInputColumn(*fn.children[0], col_idx)) return false;
                const bool is_neg = (lname == "not_like_escape" || lname == "not_ilike_escape");
                const bool is_ci = (lname == "ilike_escape" || lname == "not_ilike_escape");
                LoweredStringOp op;
                int32_t pfail = 0; std::string perr;
                if (!ExprProgramLowerer::ParseLikePattern(pat, is_neg, false, op, pfail, perr,
                                                          is_ci)) {
                    return Fail(pfail, perr);
                }
                op.input_col_index = col_idx;
                return EmitStringOpRef(op, TENZZA_DTYPE_BOOL, 0u, out_reg);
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
        if (IsDirectColumnExpr(*fn.children[0]) && h_start && h_len &&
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
            uint8_t lreg = 0, rreg = 0;
            if (!LowerNode(*cmp.left, lreg) || !LowerNode(*cmp.right, rreg)) return false;
            return EmitInstr(
                MakeExprInstr(TENZZA_EOP_NULLIF, dst_dt, lreg, rreg, 0u, 0u, dec_w, 0LL, dec_s),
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
            return Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_UNSUPPORTED), "malformed CASE branch");
        }
        uint8_t cond_r = 0, then_r = 0;
        if (!LowerNode(*chk.when_expr, cond_r) || !LowerNode(*chk.then_expr, then_r)) return false;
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
        if (op_expr.children.size() != 1) {
            return Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_UNSUPPORTED), "unary op expects 1 child");
        }
        uint8_t sreg = 0;
        if (!LowerNode(*op_expr.children[0], sreg)) return false;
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
        if (!LowerNode(*op_expr.children[0], cur_r)) return false;
        for (size_t i = 1; i < op_expr.children.size(); ++i) {
            uint8_t rr = 0;
            if (!LowerNode(*op_expr.children[i], rr)) return false;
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
        uint8_t lr = 0, rr = 0;
        if (!LowerNode(*op_expr.children[0], lr) || !LowerNode(*op_expr.children[1], rr)) {
            return false;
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
                        if (i == 1) {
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
        for (auto &arg : fn.children) {
            if (!arg || !ResolveColumnType(arg->return_type).UsesKeyEncoding()) continue;
            const auto &name = fn.function.name;
            if (name == "normalized_interval" || name == "timetz_byte_comparable" ||
                (arg->return_type.id() == LogicalTypeId::INTERVAL && arg->IsFoldable()))
                continue;
            return Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_UNSUPPORTED),
                        "function requires a typed argument");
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
        if (cmp.left->return_type.id() == LogicalTypeId::VARCHAR ||
            cmp.right->return_type.id() == LogicalTypeId::VARCHAR) {
            return LowerStringComparison(cmp, sop, out_reg);
        }
        uint8_t lr = 0, rr = 0;
        if (!LowerNode(*cmp.left, lr) || !LowerNode(*cmp.right, rr)) return false;
        return EmitInstr(MakeExprInstr(eop, TENZZA_DTYPE_BOOL, lr, rr), out_reg);
    }
    case ExpressionClass::BOUND_BETWEEN: {
        const BoundBetweenExpression &b = expr.Cast<BoundBetweenExpression>();
        uint8_t ir = 0, lor = 0, hir = 0, c1 = 0, c2 = 0;
        if (!LowerNode(*b.input, ir) || !LowerNode(*b.lower, lor) || !LowerNode(*b.upper, hir)) {
            return false;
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
        const BoundConjunctionExpression &conj = expr.Cast<BoundConjunctionExpression>();
        if (conj.children.empty()) {
            return Fail(static_cast<int32_t>(TENZZA_EXPR_ERR_UNSUPPORTED), "empty conjunction");
        }
        const TenzzaExprOp op = (conj.GetExpressionType() == ExpressionType::CONJUNCTION_AND)
                                  ? TENZZA_EOP_AND : TENZZA_EOP_OR;
        uint8_t cur_r = 0;
        if (!LowerNode(*conj.children[0], cur_r)) return false;
        for (size_t i = 1; i < conj.children.size(); ++i) {
            uint8_t rr = 0;
            if (!LowerNode(*conj.children[i], rr)) return false;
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
    ExprProgramLowerer::TryMapLogicalTypeToDType(root_type, out_dt, dw, ds);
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
    }
    expr_lower_detail::ExprLoweringBuilder builder(options, result);
    uint8_t cur_reg = 0;
    if (!builder.LowerNode(*predicates[0], cur_reg)) return result;
    for (size_t i = 1; i < predicates.size(); ++i) {
        uint8_t rhs_reg = 0;
        if (!builder.LowerNode(*predicates[i], rhs_reg)) return result;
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
