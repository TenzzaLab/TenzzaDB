// SPDX-License-Identifier: Apache-2.0
// Inline E3/E5/AggTinyAlu bytecode fused filter/key/aggregate expression aggregation (F1/F2).
// Strict -std=c++11; ZERO SC-07 tier-flag tokens; ZERO SC-08 raw function.name lowering;
// Planner-selected AotTemplateId::AggTinyAlu C ABI steering via TENZZA_EXPR_FLAG_DISABLE_SPECIALIZATIONS.

#include "executor/ops_internal.hpp"
#include "executor/ops_agg_dict_lift.hpp"
#include "executor/ops_agg_e5_sip_helper.hpp"
#include "executor/operators/agg_sink.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/string_expr_loader.hpp"
#include "executor/ops_pruner_helpers.hpp"
#include "plan/func_alias_canonical.hpp"
#include "planner/column_type.hpp"
#include "planner/expr_cast_policy.hpp"
#include "planner/expr_program_lowerer.hpp"
#include "planner/fragment_tpch_ops.hpp"
#include "storage/duckdb_storage_stats.hpp"
#include "storage/row_group_pruner.hpp"
#include "storage/tzdb_cpu_plan.hpp"
#include "storage/tzdb_store.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/decimal.hpp"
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

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace duckdb {
namespace tenzza {

using namespace ops_detail;

namespace {

bool IsInlineE3Fixed64DType(TenzzaDType dt) {
    return dt == TENZZA_DTYPE_I8 || dt == TENZZA_DTYPE_I16 || dt == TENZZA_DTYPE_I32 ||
           dt == TENZZA_DTYPE_I64 || dt == TENZZA_DTYPE_U8 || dt == TENZZA_DTYPE_U16 ||
           dt == TENZZA_DTYPE_U32 || dt == TENZZA_DTYPE_U64 || dt == TENZZA_DTYPE_F32 ||
           dt == TENZZA_DTYPE_F64 || dt == TENZZA_DTYPE_BOOL;
}

bool IsSafeI128InlineType(const LogicalType &lt) {
    return lt.id() == LogicalTypeId::HUGEINT ||
           (lt.id() == LogicalTypeId::DECIMAL && DecimalType::GetWidth(lt) > 18u);
}

bool IsSafeI128InlineCast(const LogicalType &src, const LogicalType &dst) {
    if (ResolveColumnType(src).UsesKeyEncoding() || ResolveColumnType(dst).UsesKeyEncoding()) return false;
    if (!(ResolveColumnType(src).InlineFixed64() || IsSafeI128InlineType(src)) ||
        !(ResolveColumnType(dst).InlineFixed64() || IsSafeI128InlineType(dst))) return false;
    return !(IsSafeI128InlineType(dst) && (src.id() == LogicalTypeId::FLOAT || src.id() == LogicalTypeId::DOUBLE));
}

bool IsInlineE3ExprSafe(const Expression &expr, bool allow_i128 = false) {
    if (expr.IsVolatile() || expr.HasSubquery() || ExprContainsErrorFunction(expr)) return false;
    CheckNonBinaryCollationOrThrow(expr);
    if (!ResolveColumnType(expr.return_type).InlineFixed64() &&
        !(allow_i128 && IsSafeI128InlineType(expr.return_type))) return false;
    switch (expr.GetExpressionClass()) {
    case ExpressionClass::BOUND_COLUMN_REF: case ExpressionClass::BOUND_REF:
    case ExpressionClass::BOUND_CONSTANT: return true;
    case ExpressionClass::BOUND_CAST: {
        const auto &ce = expr.Cast<BoundCastExpression>();
        return ce.child && (IsInlineGpuCast(ce.child->return_type, ce.return_type) ||
                            (allow_i128 && IsSafeI128InlineCast(ce.child->return_type, ce.return_type))) &&
               IsInlineE3ExprSafe(*ce.child, allow_i128);
    }
    case ExpressionClass::BOUND_FUNCTION: {
        const auto &fn = expr.Cast<BoundFunctionExpression>();
        const std::string c = CanonicalFuncName(fn);
        if (c == "substring" || c == "left" || c == "right" || c == "lower" || c == "upper" ||
            c == "trim" || c == "ltrim" || c == "rtrim" || c == "strpos" ||
            StringUtil::StartsWith(c, "__internal_compress_string_")) return false;
        for (size_t i = 0u; i < fn.children.size(); ++i) {
            if (!fn.children[i]) return false;
            if (i == 0u && fn.children[i]->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT &&
                fn.children[i]->return_type.id() == LogicalTypeId::VARCHAR &&
                (c == "date_trunc" || c == "datetrunc" || c == "date_part" || c == "datepart" || c == "extract")) {
                continue;
            }
            if (!IsInlineE3ExprSafe(*fn.children[i], allow_i128)) return false;
        }
        return true;
    }
    case ExpressionClass::BOUND_COMPARISON: {
        const auto &cmp = expr.Cast<BoundComparisonExpression>();
        if (cmp.GetExpressionType() == ExpressionType::COMPARE_DISTINCT_FROM ||
            cmp.GetExpressionType() == ExpressionType::COMPARE_NOT_DISTINCT_FROM) return false;
        return cmp.left && cmp.right && IsInlineE3ExprSafe(*cmp.left, allow_i128) &&
               IsInlineE3ExprSafe(*cmp.right, allow_i128);
    }
    case ExpressionClass::BOUND_CONJUNCTION: {
        const auto &cj = expr.Cast<BoundConjunctionExpression>();
        for (size_t i = 0u; i < cj.children.size(); ++i) {
            if (!cj.children[i] || !IsInlineE3ExprSafe(*cj.children[i], allow_i128)) return false;
        }
        return true;
    }
    case ExpressionClass::BOUND_OPERATOR: {
        const auto &op = expr.Cast<BoundOperatorExpression>();
        const bool is_in = (op.GetExpressionType() == ExpressionType::COMPARE_IN ||
                            op.GetExpressionType() == ExpressionType::COMPARE_NOT_IN);
        if (is_in) {
            if (op.children.size() < 2u || op.children.size() > 9u || !op.children[0]) return false;
            TenzzaDType ldt = TENZZA_DTYPE_I64; uint8_t lw = 0u, ls = 0u;
            if (!ExprProgramLowerer::TryMapLogicalTypeToDType(op.children[0]->return_type, ldt, lw, ls) ||
                !IsInlineE3Fixed64DType(ldt)) return false;
            for (size_t i = 1u; i < op.children.size(); ++i) {
                if (!op.children[i]) return false;
                const LogicalType &rt = op.children[i]->return_type;
                if (rt.id() == LogicalTypeId::SQLNULL) continue;
                TenzzaDType rdt = TENZZA_DTYPE_I64; uint8_t rw = 0u, rs = 0u;
                if (!ExprProgramLowerer::TryMapLogicalTypeToDType(rt, rdt, rw, rs) || rdt != ldt ||
                    (op.children[0]->return_type.id() == LogicalTypeId::DECIMAL &&
                     (rt.id() != LogicalTypeId::DECIMAL || rs != ls))) return false;
            }
        }
        for (size_t i = 0u; i < op.children.size(); ++i) {
            if (!op.children[i]) return false;
            if (is_in && i > 0u && op.children[i]->return_type.id() == LogicalTypeId::SQLNULL) continue;
            if (!IsInlineE3ExprSafe(*op.children[i], allow_i128)) return false;
        }
        return true;
    }
    case ExpressionClass::BOUND_BETWEEN: {
        const auto &b = expr.Cast<BoundBetweenExpression>();
        return b.input && b.lower && b.upper && IsInlineE3ExprSafe(*b.input, allow_i128) &&
               IsInlineE3ExprSafe(*b.lower, allow_i128) && IsInlineE3ExprSafe(*b.upper, allow_i128);
    }
    case ExpressionClass::BOUND_CASE: {
        const auto &ce = expr.Cast<BoundCaseExpression>();
        for (size_t i = 0u; i < ce.case_checks.size(); ++i) {
            if (!ce.case_checks[i].when_expr || !ce.case_checks[i].then_expr ||
                !IsInlineE3ExprSafe(*ce.case_checks[i].when_expr, allow_i128) ||
                !IsInlineE3ExprSafe(*ce.case_checks[i].then_expr, allow_i128)) return false;
        }
        return ce.else_expr && IsInlineE3ExprSafe(*ce.else_expr, allow_i128);
    }
    default: return false;
    }
}

bool IsInlineE3InstrSupported(const TenzzaExprInstr &ins, bool allow_i128 = false) {
    if (ins.dst_reg >= TENZZA_EXPR_MAX_REGISTERS) return false;
    const TenzzaDType rdt = static_cast<TenzzaDType>(ins.result_type);
    if (!IsInlineE3Fixed64DType(rdt) && !(allow_i128 && rdt == TENZZA_DTYPE_I128)) return false;
    switch (ins.opcode) {
    case TENZZA_EOP_COLUMN: case TENZZA_EOP_CONSTANT: case TENZZA_EOP_REFERENCE:
    case TENZZA_EOP_ADD: case TENZZA_EOP_SUBTRACT: case TENZZA_EOP_MULTIPLY:
    case TENZZA_EOP_DIVIDE: case TENZZA_EOP_INT_DIV: case TENZZA_EOP_MOD:
    case TENZZA_EOP_NEG: case TENZZA_EOP_ABS:
    case TENZZA_EOP_EQUAL: case TENZZA_EOP_NOT_EQUAL: case TENZZA_EOP_LESS_THAN:
    case TENZZA_EOP_LESS_THAN_OR_EQUAL: case TENZZA_EOP_GREATER_THAN:
    case TENZZA_EOP_GREATER_THAN_OR_EQUAL: case TENZZA_EOP_IS_DISTINCT_FROM:
    case TENZZA_EOP_IS_NOT_DISTINCT_FROM:
    case TENZZA_EOP_AND: case TENZZA_EOP_OR: case TENZZA_EOP_NOT:
    case TENZZA_EOP_IS_NULL: case TENZZA_EOP_IS_NOT_NULL: case TENZZA_EOP_IS_TRUE:
    case TENZZA_EOP_IS_FALSE: case TENZZA_EOP_IS_NOT_TRUE: case TENZZA_EOP_IS_NOT_FALSE:
    case TENZZA_EOP_TRY_CAST: case TENZZA_EOP_CAST: case TENZZA_EOP_CASE_WHEN:
    case TENZZA_EOP_COALESCE: case TENZZA_EOP_NULLIF: case TENZZA_EOP_GREATEST:
    case TENZZA_EOP_LEAST:
    case TENZZA_EOP_DATE_TRUNC_SECOND: case TENZZA_EOP_DATE_TRUNC_MINUTE:
    case TENZZA_EOP_DATE_TRUNC_HOUR: case TENZZA_EOP_DATE_TRUNC_DAY:
    case TENZZA_EOP_DATE_TRUNC_WEEK: case TENZZA_EOP_DATE_TRUNC_MONTH:
    case TENZZA_EOP_DATE_TRUNC_QUARTER: case TENZZA_EOP_DATE_TRUNC_YEAR:
    case TENZZA_EOP_TIMESTAMP_TO_DATE:
    case TENZZA_EOP_EXTRACT_YEAR: case TENZZA_EOP_EXTRACT_MINUTE: case TENZZA_EOP_EXTRACT_SECOND:
    case TENZZA_EOP_EXTRACT_HOUR: case TENZZA_EOP_EXTRACT_DAY: case TENZZA_EOP_EXTRACT_MONTH:
    case TENZZA_EOP_EXTRACT_QUARTER: case TENZZA_EOP_EXTRACT_DOW: case TENZZA_EOP_EXTRACT_DOY:
    case TENZZA_EOP_EXTRACT_WEEK: case TENZZA_EOP_EXTRACT_EPOCH:
    case TENZZA_EOP_FLOOR: case TENZZA_EOP_CEIL: case TENZZA_EOP_TRUNC: case TENZZA_EOP_ROUND:
    case TENZZA_EOP_SIGN: case TENZZA_EOP_SQRT: case TENZZA_EOP_LN: case TENZZA_EOP_LOG10:
    case TENZZA_EOP_EXP: case TENZZA_EOP_POW:
    case TENZZA_EOP_BIT_AND: case TENZZA_EOP_BIT_OR: case TENZZA_EOP_BIT_XOR:
    case TENZZA_EOP_BIT_SHL: case TENZZA_EOP_BIT_SHR: case TENZZA_EOP_BIT_NOT: return true;
    case TENZZA_EOP_DECIMAL_ADD: case TENZZA_EOP_DECIMAL_SUBTRACT:
    case TENZZA_EOP_DECIMAL_MULTIPLY: case TENZZA_EOP_DECIMAL_DIV:
        return (ins.result_type == TENZZA_DTYPE_I32 && ins.aux_u8 <= 9u) ||
               (ins.result_type == TENZZA_DTYPE_I64 && ins.aux_u8 <= 18u);
    case TENZZA_EOP_DECIMAL128_ADD: case TENZZA_EOP_DECIMAL128_SUB:
    case TENZZA_EOP_DECIMAL128_MUL: case TENZZA_EOP_DECIMAL128_DIV:
        return allow_i128 && ins.result_type == TENZZA_DTYPE_I128 && ins.aux_u8 <= 38u;
    case TENZZA_EOP_DECIMAL_ROUND: case TENZZA_EOP_DECIMAL_TRUNC:
        return (ins.result_type == TENZZA_DTYPE_I16 && ins.aux_u8 <= 4u) ||
               (ins.result_type == TENZZA_DTYPE_I32 && ins.aux_u8 <= 9u) ||
               (ins.result_type == TENZZA_DTYPE_I64 && ins.aux_u8 <= 18u) ||
               (allow_i128 && ins.result_type == TENZZA_DTYPE_I128 && ins.aux_u8 <= 38u);
    default: return false;
    }
}

struct InlineE3SlotProgram {
    bool active;
    TenzzaExprProgramDesc program;
    std::vector<idx_t> input_base_slots;
    std::vector<TenzzaDType> input_expected_dtypes;
    std::vector<TenzzaColumnView> input_views;
    LogicalType out_logical_type;
    TenzzaDType out_dtype;
    InlineE3SlotProgram() : active(false), out_dtype(TENZZA_DTYPE_I64) { std::memset(&program, 0, sizeof(program)); }
};

bool ValidateLoweredInlineE3Program(const LoweredExprProgram &low, const std::vector<LogicalType> &base_types,
                                    const LogicalType &exp_out, bool req_bool, InlineE3SlotProgram &out,
                                    bool allow_i128 = false) {
    out = InlineE3SlotProgram();
    if (!low.ok) {
        if (low.fail_code == static_cast<int32_t>(TENZZA_EXPR_ERR_NON_BINARY_COLLATION)) {
            MapExprEngineStatusToDuckDBException(low.fail_code, "inline_e3_fusion");
        }
        return false;
    }
    if (!low.string_ops.empty() || (!allow_i128 && low.uses_int128) || low.produces_varchar) return false;
    const TenzzaExprProgramDesc &p = low.program;
    if (p.collation_is_non_binary != 0u) {
        MapExprEngineStatusToDuckDBException(static_cast<int32_t>(TENZZA_EXPR_ERR_NON_BINARY_COLLATION), "inline_e3_fusion");
    }
    const uint32_t banned = allow_i128 ? static_cast<uint32_t>(TENZZA_EXPR_PROG_FLAG_PRODUCES_VARCHAR)
                                       : static_cast<uint32_t>(TENZZA_EXPR_PROG_FLAG_USES_INT128 | TENZZA_EXPR_PROG_FLAG_PRODUCES_VARCHAR);
    const TenzzaDType odt = static_cast<TenzzaDType>(p.output_dtype);
    if ((p.flags & banned) != 0u || p.num_instructions == 0u || p.num_instructions > TENZZA_EXPR_MAX_INSTRUCTIONS ||
        p.max_live_regs > TENZZA_EXPR_MAX_REGISTERS || p.output_reg >= TENZZA_EXPR_MAX_REGISTERS ||
        low.inputs.empty() || low.inputs.size() > 16u || p.num_inputs > low.inputs.size() ||
        (!IsInlineE3Fixed64DType(odt) && !(allow_i128 && odt == TENZZA_DTYPE_I128)) ||
        (req_bool && odt != TENZZA_DTYPE_BOOL)) return false;
    for (uint16_t pc = 0u; pc < p.num_instructions; ++pc) {
        if (!IsInlineE3InstrSupported(p.instructions[pc], allow_i128)) return false;
    }
    out.input_base_slots.reserve(low.inputs.size()); out.input_expected_dtypes.reserve(low.inputs.size());
    for (size_t i = 0u; i < low.inputs.size(); ++i) {
        const ExprInputColumn &ic = low.inputs[i];
        if (!ic.is_bound_ref || ic.ref_index >= base_types.size() ||
            (!IsInlineE3Fixed64DType(ic.tenzza_dtype) && !(allow_i128 && ic.tenzza_dtype == TENZZA_DTYPE_I128))) return false;
        out.input_base_slots.push_back(ic.ref_index); out.input_expected_dtypes.push_back(ic.tenzza_dtype);
    }
    out.program = p; out.program.num_inputs = static_cast<uint8_t>(out.input_base_slots.size());
    out.out_logical_type = exp_out; out.out_dtype = odt; out.active = true;
    return true;
}

bool RewriteExprRefsToCompactSlots(unique_ptr<Expression> &expr_ptr,
                                   const std::unordered_map<uint64_t, size_t> &bind_to_src,
                                   size_t src_count,
                                   const std::function<bool(size_t, idx_t &, LogicalType &)> &alloc_slot) {
    if (!expr_ptr) return false;
    const ExpressionClass cls = expr_ptr->GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF || cls == ExpressionClass::BOUND_REF) {
        size_t sidx = src_count;
        if (cls == ExpressionClass::BOUND_COLUMN_REF) {
            const auto &cr = expr_ptr->Cast<BoundColumnRefExpression>();
            if (cr.depth != 0) return false;
            auto it = bind_to_src.find(PackBindingKey(cr.binding));
            if (it == bind_to_src.end()) return false;
            sidx = it->second;
        } else {
            sidx = static_cast<size_t>(expr_ptr->Cast<BoundReferenceExpression>().index);
        }
        idx_t cslot = 0; LogicalType stype;
        if (sidx >= src_count || !alloc_slot(sidx, cslot, stype) || stype != expr_ptr->return_type) return false;
        expr_ptr = make_uniq<BoundReferenceExpression>(stype, cslot);
        return true;
    }
    if (cls == ExpressionClass::BOUND_SUBQUERY || cls == ExpressionClass::BOUND_LAMBDA ||
        cls == ExpressionClass::BOUND_LAMBDA_REF || cls == ExpressionClass::BOUND_PARAMETER) return false;
    bool ok = true;
    ExpressionIterator::EnumerateChildren(*expr_ptr, [&](unique_ptr<Expression> &ch) {
        if (ok && ch && !RewriteExprRefsToCompactSlots(ch, bind_to_src, src_count, alloc_slot)) ok = false;
    });
    return ok;
}

bool RewriteAllFusedExprsToCompactSlots(const std::unordered_map<uint64_t, size_t> &bind_to_src,
                                        size_t src_count,
                                        const std::function<bool(size_t, idx_t &, LogicalType &)> &alloc_slot,
                                        const vector<unique_ptr<Expression>> &peeled_preds,
                                        vector<unique_ptr<Expression>> &all_preds,
                                        vector<unique_ptr<Expression>> &inlined_keys,
                                        vector<unique_ptr<Expression>> &inlined_aggs) {
    for (size_t i = 0u; i < peeled_preds.size(); ++i) {
        unique_ptr<Expression> cp = peeled_preds[i]->Copy();
        if (!RewriteExprRefsToCompactSlots(cp, bind_to_src, src_count, alloc_slot)) return false;
        all_preds.push_back(std::move(cp));
    }
    for (size_t k = 0u; k < inlined_keys.size(); ++k) {
        if (!RewriteExprRefsToCompactSlots(inlined_keys[k], bind_to_src, src_count, alloc_slot)) return false;
    }
    for (size_t a = 0u; a < inlined_aggs.size(); ++a) {
        if (inlined_aggs[a] && !RewriteExprRefsToCompactSlots(inlined_aggs[a], bind_to_src, src_count, alloc_slot)) return false;
    }
    return true;
}

uint32_t InlineFixedKeyRawBits(TenzzaDType dt) {
    switch (dt) {
    case TENZZA_DTYPE_BOOL: return 1u;
    case TENZZA_DTYPE_I8: case TENZZA_DTYPE_U8: return 8u;
    case TENZZA_DTYPE_I16: case TENZZA_DTYPE_U16: return 16u;
    case TENZZA_DTYPE_I32: case TENZZA_DTYPE_U32: case TENZZA_DTYPE_F32: return 32u;
    case TENZZA_DTYPE_I64: case TENZZA_DTYPE_U64: case TENZZA_DTYPE_F64: return 64u;
    default: return 129u;
    }
}

uint32_t InlineBitsForSpanU64(uint64_t sp) {
    if (sp == 0ULL) return 1u;
    uint32_t b = 0u; while (sp != 0ULL) { ++b; sp >>= 1u; } return b;
}

bool IsInlineIntOrBool(uint8_t dt) {
    return dt == TENZZA_DTYPE_BOOL || dt == TENZZA_DTYPE_I8 || dt == TENZZA_DTYPE_I16 ||
           dt == TENZZA_DTYPE_I32 || dt == TENZZA_DTYPE_I64 || dt == TENZZA_DTYPE_U8 ||
           dt == TENZZA_DTYPE_U16 || dt == TENZZA_DTYPE_U32 || dt == TENZZA_DTYPE_U64;
}

uint32_t InlineExprKeyTightBits(const TenzzaExprProgramDesc &prog, TenzzaDType out_dt) {
    const uint32_t raw_b = InlineFixedKeyRawBits(out_dt);
    if (prog.num_instructions == 0u || prog.output_reg >= TENZZA_EXPR_MAX_REGISTERS) return raw_b;
    uint32_t rb[TENZZA_EXPR_MAX_REGISTERS]; uint8_t rdt[TENZZA_EXPR_MAX_REGISTERS];
    bool rc[TENZZA_EXPR_MAX_REGISTERS]; int64_t rcv[TENZZA_EXPR_MAX_REGISTERS];
    for (uint32_t i = 0u; i < TENZZA_EXPR_MAX_REGISTERS; ++i) {
        rb[i] = 64u; rdt[i] = static_cast<uint8_t>(TENZZA_DTYPE_I64); rc[i] = false; rcv[i] = 0LL;
    }
    for (uint16_t pc = 0u; pc < prog.num_instructions; ++pc) {
        const TenzzaExprInstr &in = prog.instructions[pc];
        if (in.dst_reg >= TENZZA_EXPR_MAX_REGISTERS) return raw_b;
        const TenzzaDType dt = static_cast<TenzzaDType>(in.result_type);
        uint32_t b = InlineFixedKeyRawBits(dt); bool is_c = false; int64_t cv = 0LL;
        switch (in.opcode) {
        case TENZZA_EOP_CONSTANT:
            b = 1u; if ((in.flags & 1u) == 0u && IsInlineIntOrBool(in.result_type)) { is_c = true; cv = in.imm_i64; }
            break;
        case TENZZA_EOP_REFERENCE:
            if (in.src0_reg < TENZZA_EXPR_MAX_REGISTERS) { b = rb[in.src0_reg]; is_c = rc[in.src0_reg]; cv = rcv[in.src0_reg]; }
            break;
        case TENZZA_EOP_EXTRACT_QUARTER: case TENZZA_EOP_SIGN: b = 2u; break;
        case TENZZA_EOP_EXTRACT_DOW: b = 3u; break;
        case TENZZA_EOP_EXTRACT_MONTH: b = 4u; break;
        case TENZZA_EOP_EXTRACT_HOUR: case TENZZA_EOP_EXTRACT_DAY: b = 5u; break;
        case TENZZA_EOP_EXTRACT_MINUTE: case TENZZA_EOP_EXTRACT_SECOND: case TENZZA_EOP_EXTRACT_WEEK: b = 6u; break;
        case TENZZA_EOP_EXTRACT_DOY: b = 9u; break;
        case TENZZA_EOP_EXTRACT_YEAR:
            if (in.src0_reg < TENZZA_EXPR_MAX_REGISTERS) b = (rdt[in.src0_reg] == TENZZA_DTYPE_I32) ? 24u : 20u;
            break;
        case TENZZA_EOP_CAST: case TENZZA_EOP_TRY_CAST:
            if ((in.flags & 0x08u) == 0u && in.src0_reg < TENZZA_EXPR_MAX_REGISTERS &&
                IsInlineIntOrBool(rdt[in.src0_reg]) && IsInlineIntOrBool(in.result_type)) b = std::min<uint32_t>(b, rb[in.src0_reg]);
            break;
        case TENZZA_EOP_MOD:
            if (in.src1_reg < TENZZA_EXPR_MAX_REGISTERS && rc[in.src1_reg] && rcv[in.src1_reg] > 0LL) {
                const uint64_t cm1 = static_cast<uint64_t>(rcv[in.src1_reg] - 1LL);
                const bool u = (in.result_type == TENZZA_DTYPE_U8 || in.result_type == TENZZA_DTYPE_U16 ||
                                in.result_type == TENZZA_DTYPE_U32 || in.result_type == TENZZA_DTYPE_U64);
                const uint64_t sp = u ? cm1 : ((cm1 <= (0xFFFFFFFFFFFFFFFFULL / 2ULL)) ? (2ULL * cm1) : 0xFFFFFFFFFFFFFFFFULL);
                b = std::min<uint32_t>(b, InlineBitsForSpanU64(sp));
            }
            break;
        case TENZZA_EOP_BIT_AND:
            if (in.src0_reg < TENZZA_EXPR_MAX_REGISTERS && in.src1_reg < TENZZA_EXPR_MAX_REGISTERS) {
                if (rc[in.src1_reg] && rcv[in.src1_reg] >= 0LL) b = std::min<uint32_t>(b, InlineBitsForSpanU64(static_cast<uint64_t>(rcv[in.src1_reg])));
                else if (rc[in.src0_reg] && rcv[in.src0_reg] >= 0LL) b = std::min<uint32_t>(b, InlineBitsForSpanU64(static_cast<uint64_t>(rcv[in.src0_reg])));
            }
            break;
        default: break;
        }
        rb[in.dst_reg] = std::min<uint32_t>(b, InlineFixedKeyRawBits(dt));
        rdt[in.dst_reg] = in.result_type; rc[in.dst_reg] = is_c; rcv[in.dst_reg] = cv;
    }
    return std::min<uint32_t>(raw_b, rb[prog.output_reg]);
}

bool IsPipelineBreakerBaseNode(const ExecNode *b) {
    return b && b->kind != ExecNodeKind::SEQ_SCAN && b->kind != ExecNodeKind::DIRECT_STORAGE_SCAN &&
           b->kind != ExecNodeKind::CHUNK_GET && b->kind != ExecNodeKind::DUMMY_SCAN &&
           b->kind != ExecNodeKind::EXPRESSION_GET && b->kind != ExecNodeKind::EMPTY_RESULT;
}

void MarkActiveBaseSlots(const InlineE3SlotProgram *filt, const std::vector<InlineE3SlotProgram> &kprogs,
                         const std::vector<idx_t> &pkslots, const std::vector<PreparedAggItem> &items,
                         const std::vector<InlineE3SlotProgram> &aprogs, const std::vector<idx_t> &paslots,
                         std::vector<uint8_t> &needed) {
    auto mark_prog = [&](const InlineE3SlotProgram &sp) {
        for (size_t i = 0u; i < sp.input_base_slots.size(); ++i) needed[sp.input_base_slots[i]] = 1u;
    };
    if (filt && filt->active) mark_prog(*filt);
    for (size_t k = 0u; k < kprogs.size(); ++k) { if (kprogs[k].active) mark_prog(kprogs[k]); else needed[pkslots[k]] = 1u; }
    for (size_t a = 0u; a < items.size(); ++a) {
        if (!items[a].has_value_col) continue;
        if (aprogs[a].active) mark_prog(aprogs[a]); else needed[paslots[a]] = 1u;
    }
}

#ifdef TENZZA_PACKED_VARCHAR_130
bool TryDeferBijectiveCompressIntKey(const StoreScanSource &store_src, const Expression &ke,
                                     const LogicalType &out_type, const std::vector<LogicalType> &base_types,
                                     const std::vector<StoreColSpec> &base_store_specs,
                                     idx_t &plain_slot_out, InlineE3SlotProgram &def_prog_out,
                                     bool &all_f2_fixed64_io, uint32_t &total_f2_bits_io) {
    if (!store_src.tz || ke.GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) return false;
    const auto &fn = ke.Cast<BoundFunctionExpression>();
    const std::string c = CanonicalFuncName(fn);
    uint64_t tmax = 0ULL;
    if (c == "__internal_compress_integral_utinyint" && fn.return_type.id() == LogicalTypeId::UTINYINT) tmax = 255ULL;
    else if (c == "__internal_compress_integral_usmallint" && fn.return_type.id() == LogicalTypeId::USMALLINT) tmax = 65535ULL;
    else if (c == "__internal_compress_integral_uinteger" && fn.return_type.id() == LogicalTypeId::UINTEGER) tmax = 4294967295ULL;
    else if (c == "__internal_compress_integral_ubigint" && fn.return_type.id() == LogicalTypeId::UBIGINT) tmax = std::numeric_limits<uint64_t>::max();
    else return false;
    if (fn.children.size() != 2u || !fn.children[0] || !fn.children[1] ||
        fn.children[0]->GetExpressionClass() != ExpressionClass::BOUND_REF ||
        fn.children[1]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT ||
        fn.return_type != out_type) return false;
    const auto &br = fn.children[0]->Cast<BoundReferenceExpression>();
    const Value &mv = fn.children[1]->Cast<BoundConstantExpression>().value;
    if (br.index >= base_types.size() || br.index >= base_store_specs.size() ||
        base_types[br.index] != br.return_type || !br.return_type.IsIntegral() || mv.IsNull() ||
        mv.type() != br.return_type || base_store_specs[br.index].is_varchar ||
        base_store_specs[br.index].is_row_id) return false;
    const uint32_t cidx = base_store_specs[br.index].cidx;
    const LogicalTypeId btid = br.return_type.id();
    const bool is_u = (btid == LogicalTypeId::UTINYINT || btid == LogicalTypeId::USMALLINT ||
                       btid == LogicalTypeId::UINTEGER || btid == LogicalTypeId::UBIGINT);
    const bool is_s = (btid == LogicalTypeId::TINYINT || btid == LogicalTypeId::SMALLINT ||
                       btid == LogicalTypeId::INTEGER || btid == LogicalTypeId::BIGINT);
    if (cidx >= store_src.tz->num_cols() || (!is_u && !is_s)) return false;
    bool any_ne = false;
    int64_t gmin_s = std::numeric_limits<int64_t>::max(), gmax_s = std::numeric_limits<int64_t>::min();
    uint64_t gmin_u = std::numeric_limits<uint64_t>::max(), gmax_u = 0ULL;
    for (uint32_t rg = 0u; rg < store_src.tz->rg_count(); ++rg) {
        const TzdbChunkDesc &cd = store_src.tz->chunk(cidx, rg);
        if (cd.row_count == 0u || cd.validity_mode == TZDB_VAL_ALL_NULL) continue;
        const TzdbRgZoneMap &zm = cd.zone_map;
        if (zm.has_min_max == 0u || zm.is_floating != 0u || (is_u && zm.is_unsigned == 0u) || (is_s && zm.is_unsigned != 0u)) return false;
        any_ne = true;
        if (is_u) { gmin_u = std::min<uint64_t>(gmin_u, static_cast<uint64_t>(zm.min_i64)); gmax_u = std::max<uint64_t>(gmax_u, static_cast<uint64_t>(zm.max_i64)); }
        else { gmin_s = std::min<int64_t>(gmin_s, zm.min_i64); gmax_s = std::max<int64_t>(gmax_s, zm.max_i64); }
    }
    if (any_ne) {
        if (is_u) { const uint64_t v = mv.GetValue<uint64_t>(); if (gmin_u < v || (gmax_u - v) > tmax) return false; }
        else { const int64_t v = mv.GetValue<int64_t>(); if (gmin_s < v || (static_cast<uint64_t>(gmax_s) - static_cast<uint64_t>(v)) > tmax) return false; }
    }
    unique_ptr<Expression> scp = ke.Copy();
    scp->Cast<BoundFunctionExpression>().children[0] = make_uniq<BoundReferenceExpression>(br.return_type, 0);
    std::vector<LogicalType> st(1u, br.return_type);
    ExprLoweringOptions sopts; sopts.site = ExprLoweringSite::GROUP_BY_KEY; sopts.is_compressed_storage = false; sopts.external_input_types = st;
    if (!ValidateLoweredInlineE3Program(ExprProgramLowerer::LowerExpression(*scp, sopts), st, out_type, false, def_prog_out) ||
        def_prog_out.input_base_slots.size() != 1u || def_prog_out.input_base_slots[0] != 0u) return false;
    TenzzaDType rdt = TENZZA_DTYPE_I64;
    if (!TryMapLogicalTypeToBridgeDType(br.return_type, rdt) || !IsInlineE3Fixed64DType(rdt)) all_f2_fixed64_io = false;
    else total_f2_bits_io += InlineFixedKeyRawBits(rdt);
    plain_slot_out = br.index;
    return true;
}

void BuildZoneMapBitmaskOnTable(const StoreScanSource &store_src, const RowGroupPruneResult &zm_pr,
                                int32_t device_id, DeviceTable &base_table) {
    const uint64_t nwords = (store_src.total_rows + 63ULL) / 64ULL;
    std::vector<uint64_t> words(static_cast<size_t>(nwords), 0ULL);
    for (size_t ri = 0u; ri < zm_pr.surviving.size(); ++ri) {
        const uint64_t s = zm_pr.surviving[ri].row_start;
        const uint64_t e = std::min<uint64_t>(store_src.total_rows, s + static_cast<uint64_t>(zm_pr.surviving[ri].row_count));
        if (s >= e) continue;
        const uint64_t w0 = s >> 6u, w1 = (e - 1ULL) >> 6u, m0 = (~0ULL) << (s & 63ULL);
        const uint32_t tail = static_cast<uint32_t>(e & 63ULL);
        const uint64_t m1 = (tail == 0u) ? (~0ULL) : ((1ULL << tail) - 1ULL);
        if (w0 == w1) words[static_cast<size_t>(w0)] |= (m0 & m1);
        else {
            words[static_cast<size_t>(w0)] |= m0;
            for (uint64_t w = w0 + 1ULL; w < w1; ++w) words[static_cast<size_t>(w)] = ~0ULL;
            words[static_cast<size_t>(w1)] |= m1;
        }
    }
    DeviceBuffer buf(nwords * sizeof(uint64_t), device_id);
    buf.CopyFromHost(&words[0], nwords * sizeof(uint64_t));
    base_table.filter_bitmask = std::move(buf);
    base_table.has_filter_bitmask = true; base_table.has_filter_surviving_count = true;
    base_table.filter_surviving_count = zm_pr.surviving_rows;
}
#endif

} // namespace

namespace ops_detail {

bool TryExecuteFusedExprAggregate(ExecRuntimeState &state, const ExecNode &node,
                                  const GroupedAggExecOptions *override_opts,
                                  CapturedAggWorkTable *captured_work_out, DeviceTable &out_table) {
    if (agg_sink_detail::IsAggTier1Base(state, &node.phys_plan)) return false;
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasGroupedAggFused() || node.children.size() != 1u || !node.children[0]) return false;

    const size_t num_keys = node.groups.size(), num_aggs = node.expressions.size();
    const bool synthetic_count = (num_aggs == 0u);
    const size_t eff_num_aggs = synthetic_count ? 1u : num_aggs;
    if (num_keys > TENZZA_AGG_MAX_KEYS || eff_num_aggs > TENZZA_AGG_MAX_AGGS ||
        node.output_bindings.size() != num_keys + num_aggs || node.output_types.size() != num_keys + num_aggs) return false;

    int32_t variant_hint = TENZZA_AGG_VARIANT_AUTO;
    if (!state.forced_variant.empty()) {
        if (num_keys == 0u && state.forced_variant == "agg.a0_tree_rle") variant_hint = TENZZA_AGG_VARIANT_A0_TREE_RLE;
        else if (num_keys > 0u && state.forced_variant == "agg.a4_global_hash") variant_hint = TENZZA_AGG_VARIANT_A4_GLOBAL_HASH;
        else if (num_keys > 0u && state.forced_variant == "agg.a7_bloom_topk" && override_opts && override_opts->has_limit &&
                 override_opts->order_by_agg_idx != std::numeric_limits<uint32_t>::max()) variant_hint = TENZZA_AGG_VARIANT_A7_BLOOM_TOPK;
        else return false;
    }

    for (size_t k = 0u; k < num_keys; ++k) {
        if (!node.groups[k]) return false;
        CheckNonBinaryCollationOrThrow(*node.groups[k]);
        if (node.groups[k]->IsVolatile() || node.groups[k]->HasSubquery() || ExprContainsErrorFunction(*node.groups[k])) return false;
    }

    std::vector<PreparedAggItem> items; items.reserve(eff_num_aggs);
    bool any_distinct = false, any_var = false, any_checked_i128 = false;
    if (synthetic_count) {
        PreparedAggItem d; d.agg_op = TENZZA_AGG_OP_COUNT_STAR; d.return_type = LogicalType::BIGINT; d.kernel_out_dtype = TENZZA_DTYPE_I64;
        items.push_back(std::move(d));
    } else {
        for (size_t a = 0u; a < num_aggs; ++a) {
            if (!node.expressions[a] || node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) return false;
            const auto &agg = node.expressions[a]->Cast<BoundAggregateExpression>();
            CheckNonBinaryCollationOrThrow(agg);
            if ((agg.order_bys && !agg.order_bys->orders.empty()) || agg.filter) return false;
            PreparedAggItem item;
            if (!agg_sink_detail::ParseStandardAggOp(agg, true, true, item)) return false;
            if (item.agg_op == TENZZA_AGG_OP_COUNT_DISTINCT) any_distinct = true;
            if (item.agg_op == TENZZA_AGG_OP_VAR_SAMP || item.agg_op == TENZZA_AGG_OP_VAR_POP ||
                item.agg_op == TENZZA_AGG_OP_STDDEV_SAMP || item.agg_op == TENZZA_AGG_OP_STDDEV_POP) any_var = true;
            if (item.has_value_col) {
                if (agg.children.empty() || !agg.children[0] || agg.children[0]->IsVolatile() ||
                    agg.children[0]->HasSubquery() || ExprContainsErrorFunction(*agg.children[0])) return false;
                const LogicalType &vt = agg.children[0]->return_type;
                if ((item.agg_op == TENZZA_AGG_OP_MIN || item.agg_op == TENZZA_AGG_OP_MAX) &&
                    vt.id() == LogicalTypeId::INTERVAL) return false;
                if (item.agg_op == TENZZA_AGG_OP_AVG && agg.return_type.id() != LogicalTypeId::DOUBLE) return false;
                if (item.agg_op == TENZZA_AGG_OP_SUM_I128 && IsCheckedWideAggInputType(vt)) {
                    item.agg_op = TENZZA_AGG_OP_SUM_CHECKED_I128; any_checked_i128 = true;
                } else if (item.agg_op == TENZZA_AGG_OP_AVG && IsCheckedWideAggInputType(vt)) {
                    item.agg_op = TENZZA_AGG_OP_AVG_CHECKED_I128; any_checked_i128 = true;
                }
                if (vt.id() == LogicalTypeId::DECIMAL) {
                    const uint8_t ds = DecimalType::GetScale(vt);
                    if (ds > 0u) {
                        if (item.agg_op == TENZZA_AGG_OP_AVG || item.agg_op == TENZZA_AGG_OP_AVG_CHECKED_I128) item.decimal_post_scale = ds;
                        else if (item.agg_op == TENZZA_AGG_OP_SUM_F64 || item.agg_op == TENZZA_AGG_OP_VAR_SAMP ||
                                 item.agg_op == TENZZA_AGG_OP_VAR_POP || item.agg_op == TENZZA_AGG_OP_STDDEV_SAMP ||
                                 item.agg_op == TENZZA_AGG_OP_STDDEV_POP) return false;
                    }
                }
            }
            items.push_back(std::move(item));
        }
    }

    PeeledProjFilterChain peeled;
    if (!PeelInterleavedProjFilterChain(node, items, synthetic_count, peeled)) return false;
    const std::vector<const ExecNode *> &proj_chain = peeled.proj_chain;
    const std::vector<const ExecNode *> &mid_filters = peeled.mid_filters;
    const ExecNode *mid_filter = mid_filters.empty() ? nullptr : mid_filters[0];
    const ExecNode *base_node = peeled.base_node;
    vector<unique_ptr<Expression>> &inlined_keys = peeled.inlined_keys, &inlined_aggs = peeled.inlined_aggs;
    vector<unique_ptr<Expression>> &peeled_preds = peeled.peeled_preds;

    bool use_store_scan = false;
#ifdef TENZZA_PACKED_VARCHAR_130
    StoreScanSource store_src;
    std::vector<StoreColSpec> base_store_specs;
    vector<ColumnBinding> base_store_bindings;
    if (base_node->kind == ExecNodeKind::SEQ_SCAN && TryResolveStoreScanSource(state, *base_node, store_src)) use_store_scan = true;
#endif
    std::vector<LogicalType> base_types;
    std::vector<size_t> generic_base_col_indices;
    vector<unique_ptr<Expression>> all_preds;

    if (use_store_scan) {
#ifdef TENZZA_PACKED_VARCHAR_130
        std::vector<StoreColSpec> scan_out_specs;
        if (!ResolveScanOutputSpecs(store_src, *base_node, scan_out_specs)) return false;
        std::unordered_map<uint32_t, idx_t> cidx_to_slot;
        auto get_or_add = [&](const StoreColSpec &sp, idx_t &slot_out) -> bool {
            if (sp.is_row_id) return false;
            auto it = cidx_to_slot.find(sp.cidx);
            if (it != cidx_to_slot.end() && base_store_specs[it->second].logical_type == sp.logical_type) {
                slot_out = it->second; return true;
            }
            slot_out = static_cast<idx_t>(base_store_specs.size());
            base_store_specs.push_back(sp);
            base_store_bindings.push_back(ColumnBinding(std::numeric_limits<idx_t>::max(), slot_out));
            base_types.push_back(sp.logical_type);
            if (it == cidx_to_slot.end()) cidx_to_slot[sp.cidx] = slot_out;
            return true;
        };
        if (base_node->table_filters && !base_node->table_filters->filters.empty()) {
            for (auto it = base_node->table_filters->filters.begin(); it != base_node->table_filters->filters.end(); ++it) {
                if (!it->second || IsTableFilterNoOpOptional(*it->second, 0)) continue;
                StoreColSpec sp; idx_t slot = 0;
                if (!IsTableFilterGpuExprSafe(*it->second, 0) || it->first >= base_node->column_ids.size() ||
                    !TryResolveStoreColSpec(store_src, base_node->column_ids[it->first], sp) || !get_or_add(sp, slot)) return false;
                auto ref = make_uniq<BoundReferenceExpression>(sp.logical_type, slot);
                bool noop = false; unique_ptr<Expression> fe = TableFilterToGpuExpression(*it->second, *ref, 0, noop);
                if (noop) continue; if (!fe) return false;
                CheckNonBinaryCollationOrThrow(*fe); all_preds.push_back(std::move(fe));
            }
        }
        if (!base_node->expressions.empty()) {
            std::unordered_set<uint64_t> db; std::unordered_set<idx_t> ridxs; bool bad = false;
            for (size_t i = 0u; i < base_node->expressions.size(); ++i) {
                if (!base_node->expressions[i] || !CollectExprRefsRecursive(*base_node->expressions[i], db, ridxs, bad) || bad || !db.empty()) return false;
            }
            std::unordered_map<idx_t, idx_t> remap;
            for (auto it = ridxs.begin(); it != ridxs.end(); ++it) {
                StoreColSpec sp; idx_t slot = 0; bool ok = false;
                if (!base_node->table_function.projection_pushdown) ok = TryResolveStoreColByPrimaryIdx(store_src, *it, sp);
                else {
                    const idx_t rel = base_node->projection_ids.empty() ? *it : ((*it < base_node->projection_ids.size()) ? base_node->projection_ids[*it] : base_node->column_ids.size());
                    ok = (rel < base_node->column_ids.size() && TryResolveStoreColSpec(store_src, base_node->column_ids[rel], sp));
                }
                if (!ok || !get_or_add(sp, slot)) return false;
                remap[*it] = slot;
            }
            for (size_t i = 0u; i < base_node->expressions.size(); ++i) {
                unique_ptr<Expression> cp = base_node->expressions[i]->Copy();
                if (!RemapBoundRefsInPlace(*cp, remap)) return false;
                CheckNonBinaryCollationOrThrow(*cp); all_preds.push_back(std::move(cp));
            }
        }
        std::unordered_map<uint64_t, size_t> sbind;
        for (size_t i = 0u; i < base_node->output_bindings.size() && i < scan_out_specs.size(); ++i) sbind[PackBindingKey(base_node->output_bindings[i])] = i;
        auto alloc_store = [&](size_t sidx, idx_t &so, LogicalType &to) -> bool {
            if (sidx >= scan_out_specs.size() || !get_or_add(scan_out_specs[sidx], so)) return false;
            to = scan_out_specs[sidx].logical_type; return true;
        };
        if (!RewriteAllFusedExprsToCompactSlots(sbind, scan_out_specs.size(), alloc_store, peeled_preds, all_preds, inlined_keys, inlined_aggs)) return false;
        if (store_src.tz && !all_preds.empty()) PruneTautologicalTzdbPreds(*store_src.tz, base_store_specs, base_store_bindings, all_preds);
#endif
    } else {
        if (base_node->output_bindings.size() != base_node->output_types.size() || base_node->output_types.empty()) return false;
        std::unordered_map<size_t, idx_t> s2c;
        auto alloc_gen = [&](size_t sidx, idx_t &so, LogicalType &to) -> bool {
            if (sidx >= base_node->output_types.size()) return false;
            auto it = s2c.find(sidx);
            if (it != s2c.end()) so = it->second;
            else { so = static_cast<idx_t>(generic_base_col_indices.size()); generic_base_col_indices.push_back(sidx); base_types.push_back(base_node->output_types[sidx]); s2c[sidx] = so; }
            to = base_node->output_types[sidx]; return true;
        };
        std::unordered_map<uint64_t, size_t> bbind;
        for (size_t i = 0u; i < base_node->output_bindings.size(); ++i) bbind[PackBindingKey(base_node->output_bindings[i])] = i;
        if (!RewriteAllFusedExprsToCompactSlots(bbind, base_node->output_types.size(), alloc_gen, peeled_preds, all_preds, inlined_keys, inlined_aggs)) return false;
    }

    InlineE3SlotProgram filter_prog;
    bool deferred_non_e3_store_filter = false, deferred_non_e3_generic_filter = false;
    if (!all_preds.empty()) {
        bool safe = true;
        for (size_t i = 0u; i < all_preds.size() && safe; ++i) safe = all_preds[i] && IsInlineE3ExprSafe(*all_preds[i], true);
        bool ok = false;
        if (safe) {
            ExprLoweringOptions fo; fo.site = ExprLoweringSite::WHERE_FILTER; fo.is_compressed_storage = use_store_scan; fo.external_input_types = base_types;
            ok = ValidateLoweredInlineE3Program(ExprProgramLowerer::LowerConjunction(all_preds, fo), base_types, LogicalType::BOOLEAN, true, filter_prog, true);
        }
        if (!ok) {
            if (!peeled.has_proj_below_filter && use_store_scan && mid_filters.size() <= 1u) { deferred_non_e3_store_filter = true; filter_prog = InlineE3SlotProgram(); }
            else if (!peeled.has_proj_below_filter && !proj_chain.empty() && mid_filters.size() == 1u && mid_filter) { deferred_non_e3_generic_filter = true; filter_prog = InlineE3SlotProgram(); }
            else return false;
        }
    }

    std::vector<InlineE3SlotProgram> key_progs(num_keys), deferred_compress_progs(num_keys);
    std::vector<idx_t> plain_key_slots(num_keys, 0);
    std::vector<uint8_t> key_is_plain(num_keys, 0u);
    bool any_inline_key = false, any_deferred_compress_key = false;
    bool all_keys_f2_fixed64 = (num_keys >= 1u && num_keys <= 8u);
    uint32_t total_f2_key_bits = 0u;

    for (size_t k = 0u; k < num_keys; ++k) {
        const Expression &ke = *inlined_keys[k];
        if (ke.GetExpressionClass() == ExpressionClass::BOUND_REF) {
            const auto &br = ke.Cast<BoundReferenceExpression>();
            if (br.index < base_types.size() && base_types[br.index] == br.return_type) {
                plain_key_slots[k] = br.index; key_is_plain[k] = 1u;
                TenzzaDType kdt = TENZZA_DTYPE_I64;
                if (!TryMapLogicalTypeToBridgeDType(br.return_type, kdt)) all_keys_f2_fixed64 = false;
                else if (IsInlineE3Fixed64DType(kdt)) total_f2_key_bits += InlineFixedKeyRawBits(kdt);
                else if (kdt == TENZZA_DTYPE_VARCHAR) {
                    bool e5_dict = false;
#ifdef TENZZA_PACKED_VARCHAR_130
                    if (use_store_scan && br.index < base_store_specs.size() && store_src.store) {
                        const int32_t lay = store_src.store->has_col(TenzzaColKey{store_src.table_hash, store_src.total_rows, base_store_specs[br.index].cidx, 0u});
                        e5_dict = (lay == TENZZA_COL_VARCHAR_DICT || (lay == TENZZA_COL_VARCHAR_NATIVE_COMP && GetStringExprEngineApi().HasTransientDictApi()));
                    }
#endif
                    if (!use_store_scan && br.index < generic_base_col_indices.size()) {
                        const size_t sc = generic_base_col_indices[br.index];
                        e5_dict = ((sc < 64u && (base_node->opt_dict_output_mask & (1ULL << sc)) != 0ULL) ||
                                   base_node->kind == ExecNodeKind::SEQ_SCAN || base_node->kind == ExecNodeKind::PROJECTION ||
                                   base_node->kind == ExecNodeKind::FILTER);
                    }
                    if (e5_dict) total_f2_key_bits += 32u; else all_keys_f2_fixed64 = false;
                } else all_keys_f2_fixed64 = false;
                continue;
            }
        }
#ifdef TENZZA_PACKED_VARCHAR_130
        if (use_store_scan &&
            TryDeferBijectiveCompressIntKey(store_src, ke, node.output_types[k], base_types, base_store_specs,
                                            plain_key_slots[k], deferred_compress_progs[k],
                                            all_keys_f2_fixed64, total_f2_key_bits)) {
            any_deferred_compress_key = true;
            continue;
        }
#endif
        if (!IsInlineE3ExprSafe(ke)) return false;
        ExprLoweringOptions ko; ko.site = ExprLoweringSite::GROUP_BY_KEY; ko.is_compressed_storage = use_store_scan; ko.external_input_types = base_types;
        if (!ValidateLoweredInlineE3Program(ExprProgramLowerer::LowerExpression(ke, ko), base_types, node.output_types[k], false, key_progs[k])) return false;
        TenzzaDType ekdt = key_progs[k].out_dtype;
        if (!TryMapLogicalTypeToBridgeDType(node.output_types[k], ekdt) || ekdt != key_progs[k].out_dtype) return false;
        if (!IsInlineE3Fixed64DType(ekdt)) all_keys_f2_fixed64 = false;
        else total_f2_key_bits += InlineExprKeyTightBits(key_progs[k].program, ekdt);
        any_inline_key = true;
    }

    std::vector<InlineE3SlotProgram> agg_progs(eff_num_aggs);
    std::vector<idx_t> plain_agg_slots(eff_num_aggs, 0);
    std::vector<uint8_t> agg_vts(eff_num_aggs, static_cast<uint8_t>(TENZZA_AGG_VAL_IDENTITY));
    bool any_inline_agg = false, any_vt_agg = false, any_v_plain_agg = false, any_inline_dist = false;
    const vector<ColumnBinding> empty_vbinds;
    for (size_t a = 0u; a < eff_num_aggs; ++a) {
        if (!items[a].has_value_col || !inlined_aggs[a]) continue;
        const Expression &ae = *inlined_aggs[a];
        if (ae.GetExpressionClass() == ExpressionClass::BOUND_REF) {
            const auto &br = ae.Cast<BoundReferenceExpression>();
            if (br.index < base_types.size() && base_types[br.index] == br.return_type) {
                plain_agg_slots[a] = br.index;
                TenzzaDType adt = TENZZA_DTYPE_I64;
                if (TryMapLogicalTypeToBridgeDType(br.return_type, adt) && adt == TENZZA_DTYPE_VARCHAR) any_v_plain_agg = true;
                continue;
            }
        }
        uint32_t vslot = 0u; uint8_t vvt = static_cast<uint8_t>(TENZZA_AGG_VAL_IDENTITY);
        if (state.forced_variant.compare(0, 4, "str.") != 0 && IsAggOpEligibleForVarcharLenTransform(items[a].agg_op) &&
            TryExtractVarcharLenAggInput(ae, empty_vbinds, base_types, vslot, vvt)) {
            plain_agg_slots[a] = static_cast<idx_t>(vslot);
            if (items[a].agg_op != TENZZA_AGG_OP_COUNT) {
                agg_vts[a] = vvt;
                if (items[a].agg_op == TENZZA_AGG_OP_MIN || items[a].agg_op == TENZZA_AGG_OP_MAX) items[a].kernel_out_dtype = TENZZA_DTYPE_I64;
            }
            any_vt_agg = true; continue;
        }
        if (!IsInlineE3ExprSafe(ae, true)) return false;
        ExprLoweringOptions ao; ao.site = ExprLoweringSite::AGG_INPUT; ao.is_compressed_storage = use_store_scan; ao.external_input_types = base_types;
        if (!ValidateLoweredInlineE3Program(ExprProgramLowerer::LowerExpression(ae, ao), base_types, ae.return_type, false, agg_progs[a], true)) return false;
        if (items[a].agg_op == TENZZA_AGG_OP_COUNT_DISTINCT) any_inline_dist = true;
        any_inline_agg = true;
    }

    const bool has_limit = (override_opts && override_opts->has_limit);
    size_t pre_sip_idx = 0u; uint32_t pre_sip_col = 0u;
    const bool has_sip_cand = !has_limit && num_keys > 0u &&
        TryFindMatchingActiveSipBloom(state, node, base_node, use_store_scan, generic_base_col_indices,
                                      key_is_plain, plain_key_slots, base_types, nullptr, nullptr, pre_sip_idx, pre_sip_col);
    bool ungrouped_store_e5 = false;
#ifdef TENZZA_PACKED_VARCHAR_130
    ungrouped_store_e5 =
        (num_keys == 0u) && use_store_scan && !deferred_non_e3_store_filter &&
        !any_distinct && !any_var && !any_v_plain_agg &&
        eff_num_aggs <= 16u && store_src.total_rows >= 250000ULL &&
        (state.forced_variant.empty() || state.forced_variant == "agg.a0_tree_rle");
#endif
    const bool pref_e5 =
        ((node.opt_fusion_boundary == GpuFusionBoundaryKind::FUSION_WHOLE_STAGE_E5_JIT) ||
         ungrouped_store_e5) &&
        !any_distinct && !any_var && !any_v_plain_agg;
    if (!filter_prog.active && !any_inline_key && !any_inline_agg && !any_deferred_compress_key &&
        !any_vt_agg && !any_checked_i128 && !has_sip_cand && !pref_e5) return false;
    if (any_distinct && !has_limit && !filter_prog.active && !any_inline_key && state.forced_variant.empty()) return false;

    const bool can_f1 = (num_keys == 0u) && !any_distinct && !any_v_plain_agg &&
                        (filter_prog.active || any_inline_agg || any_vt_agg || any_checked_i128 || pref_e5);
    const bool can_f2_shape = (num_keys >= 1u && num_keys <= 8u) && all_keys_f2_fixed64 &&
                              (num_keys <= 2u || total_f2_key_bits <= 128u) && eff_num_aggs <= TENZZA_AGG_MAX_AGGS &&
                              !any_var && !any_v_plain_agg && !any_inline_dist;
    const bool can_f2_direct = can_f2_shape && !has_limit &&
                               (filter_prog.active || any_inline_key || any_inline_agg || any_vt_agg || any_checked_i128 || has_sip_cand || pref_e5);
    const bool can_a7_bm = ((num_keys > 0u) && (filter_prog.active || any_deferred_compress_key) && !any_inline_key && !any_inline_agg) ||
                           ((num_keys == 0u) && filter_prog.active && !any_inline_agg);
    const bool can_vt_dir = any_vt_agg && !any_inline_key && !any_inline_agg;

    uint64_t pre_ndv = override_opts ? override_opts->estimated_ndv : 0ULL, pre_rows = 0ULL;
#ifdef TENZZA_PACKED_VARCHAR_130
    if (use_store_scan) pre_rows = store_src.total_rows; else
#endif
    if (node.has_estimated_cardinality && node.estimated_cardinality > 0ULL) pre_rows = node.estimated_cardinality;
    if (pre_ndv == 0ULL && num_keys > 0u && pre_rows > 0ULL) pre_ndv = EstimateGroupedAggNdv(state, node, pre_rows);

    bool only_comp_keys = any_inline_key && !filter_prog.active && !any_inline_agg;
    for (size_t k = 0u; only_comp_keys && k < num_keys; ++k) {
        if (!key_progs[k].active) continue;
        const Expression *ke = inlined_keys[k].get();
        while (ke && ke->GetExpressionClass() == ExpressionClass::BOUND_CAST) ke = ke->Cast<BoundCastExpression>().child.get();
        if (!ke || ke->GetExpressionClass() != ExpressionClass::BOUND_FUNCTION ||
            !StringUtil::StartsWith(CanonicalFuncName(ke->Cast<BoundFunctionExpression>()), "__internal_compress_integral_")) {
            only_comp_keys = false;
        }
    }
    if (only_comp_keys && state.forced_variant != "agg.a4_global_hash" &&
        ((!has_limit && num_keys == 1u && pre_ndv > 0ULL && pre_ndv <= 32ULL) ||
         (has_limit && override_opts && override_opts->order_by_agg_idx != std::numeric_limits<uint32_t>::max()))) return false;

    const bool can_f2_topk = can_f2_shape && has_limit && state.forced_variant != "agg.a7_bloom_topk" &&
                             (!override_opts || (override_opts->sec_tiebreak_flags & 0x01u) == 0u) &&
                             ((use_store_scan && pre_rows <= 2097152ULL) || (pre_ndv > 0ULL && pre_ndv <= 524288ULL)) &&
                             (filter_prog.active || any_inline_key || any_inline_agg || any_checked_i128 || pref_e5);
    if (!can_f1 && !can_f2_direct && !can_a7_bm && !can_vt_dir && !can_f2_topk) return false;

    auto emit_empty = [&]() -> bool {
        RecordEmptyGroupedAggVariant(state, override_opts);
        out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id);
        if (captured_work_out) captured_work_out->valid = false;
        return true;
    };

    DeviceTable base_table;
    if (use_store_scan && !deferred_non_e3_store_filter) {
#ifdef TENZZA_PACKED_VARCHAR_130
        RowGroupPruneResult zm_pr; bool have_zm = false;
        if (store_src.tz && !all_preds.empty() &&
            TryPruneTzdbRowGroupsFromGpuPreds(*store_src.tz, base_store_specs, base_store_bindings, all_preds, zm_pr)) {
            have_zm = true;
            if (zm_pr.pruned_rgs > 0u) AddStorageRgPruned(static_cast<int64_t>(zm_pr.pruned_rgs));
            if (zm_pr.surviving.empty()) {
                SetStorageBackend("tzdb"); SetStorageIoTransport(IoTransportKindToName(store_src.tz->transport_kind()));
                return (num_keys > 0u) ? emit_empty() : false;
            }
            if (zm_pr.pruned_rgs > 0u && zm_pr.surviving_rows * 10ULL < store_src.total_rows) return false;
        }
        std::vector<uint8_t> active_slot(base_store_specs.size(), 0u);
        MarkActiveBaseSlots(&filter_prog, key_progs, plain_key_slots, items, agg_progs, plain_agg_slots, active_slot);
        std::vector<StoreColSpec> needed_specs;
        for (size_t i = 0u; i < base_store_specs.size(); ++i) if (active_slot[i] != 0u) needed_specs.push_back(base_store_specs[i]);
        if (filter_prog.active) {
            std::unordered_set<idx_t> fslots(filter_prog.input_base_slots.begin(), filter_prog.input_base_slots.end());
            const uint64_t budget = EstimateCoordinatedStoreBudgetBytes(), cur_res = GetStoreResidentBytesSafe(store_src);
            uint64_t cold_b = 0ULL; bool cold_sec = false;
            for (size_t i = 0u; i < base_store_specs.size(); ++i) {
                if (active_slot[i] == 0u) continue;
                const StoreColSpec &sp = base_store_specs[i]; TenzzaColumnStorageKind sk = TENZZA_STORAGE_FLAT;
                if (MapStoreLayoutToStorageKind(store_src.store->has_col(TenzzaColKey{store_src.table_hash, store_src.total_rows, sp.cidx, 0u}), sp.is_varchar, sk)) continue;
                if (sp.is_varchar) return false;
                if (!fslots.count(static_cast<idx_t>(i))) cold_sec = true;
                if (store_src.tz) {
                    const uint64_t eb = EstimateTzdbFullColGpuBytes(*store_src.tz, sp);
                    cold_b = (eb <= std::numeric_limits<uint64_t>::max() - cold_b) ? (cold_b + eb) : std::numeric_limits<uint64_t>::max();
                }
            }
            if (cold_sec && store_src.tz &&
                (IsVramTightForColdCol(cur_res, cold_b, budget) || (budget > 0ULL && cur_res >= (budget * 3ULL) / 4ULL))) return false;
        }
        std::unordered_map<uint32_t, DeviceColumn> rrefs;
        if (!EnsureStoreBaseColumnRefs(state, store_src, needed_specs, rrefs)) return false;
        base_table.row_count = store_src.total_rows; base_table.device_id = state.device_id;
        base_table.columns.resize(base_store_specs.size());
        for (size_t i = 0u; i < base_store_specs.size(); ++i) {
            if (active_slot[i] == 0u) {
                base_table.columns[i].logical_type = base_store_specs[i].logical_type;
                base_table.columns[i].dtype = base_store_specs[i].dtype;
                base_table.columns[i].row_count = store_src.total_rows; base_table.columns[i].device_id = state.device_id;
                continue;
            }
            auto rit = rrefs.find(base_store_specs[i].cidx);
            if (rit == rrefs.end()) return false;
            DeviceColumn col = ShareColumn(rit->second); col.logical_type = base_store_specs[i].logical_type;
            base_table.columns[i] = std::move(col);
        }
        if (have_zm && zm_pr.pruned_rgs > 0u && store_src.total_rows > 0ULL &&
            zm_pr.surviving_rows * 4ULL < store_src.total_rows * 3ULL) {
            BuildZoneMapBitmaskOnTable(store_src, zm_pr, state.device_id, base_table);
        }
#endif
    } else if ((use_store_scan && deferred_non_e3_store_filter) || (deferred_non_e3_generic_filter && mid_filter)) {
        const size_t nslots = use_store_scan ? base_store_specs.size() : generic_base_col_indices.size();
        std::vector<uint8_t> needed(nslots, 0u);
        MarkActiveBaseSlots(nullptr, key_progs, plain_key_slots, items, agg_progs, plain_agg_slots, needed);
        std::vector<int64_t> s2f(nslots, -1LL);
        const ExecNode *froot = mid_filter ? mid_filter : base_node;
        if (use_store_scan) {
#ifdef TENZZA_PACKED_VARCHAR_130
            std::vector<StoreColSpec> sos;
            if (!ResolveScanOutputSpecs(store_src, *base_node, sos)) return false;
            std::unordered_map<uint32_t, size_t> c2f;
            const size_t nf = (mid_filter && !mid_filter->projection_map.empty()) ? mid_filter->projection_map.size() : sos.size();
            for (size_t i = 0u; i < nf; ++i) {
                const size_t si = (mid_filter && !mid_filter->projection_map.empty()) ? static_cast<size_t>(mid_filter->projection_map[i]) : i;
                if (si < sos.size() && !sos[si].is_row_id && !c2f.count(sos[si].cidx)) c2f[sos[si].cidx] = i;
            }
            for (size_t i = 0u; i < nslots; ++i) {
                if (needed[i] == 0u) continue;
                auto it = c2f.find(base_store_specs[i].cidx); if (it == c2f.end()) return false;
                s2f[i] = static_cast<int64_t>(it->second);
            }
#endif
        } else {
            std::unordered_map<size_t, size_t> b2f;
            if (!mid_filter->projection_map.empty()) {
                for (size_t fi = 0u; fi < mid_filter->projection_map.size(); ++fi) {
                    const size_t bi = static_cast<size_t>(mid_filter->projection_map[fi]);
                    if (!b2f.count(bi)) b2f[bi] = fi;
                }
            } else {
                for (size_t bi = 0u; bi < base_node->output_types.size(); ++bi) b2f[bi] = bi;
            }
            for (size_t i = 0u; i < nslots; ++i) {
                if (needed[i] == 0u) continue;
                auto it = b2f.find(generic_base_col_indices[i]); if (it == b2f.end()) return false;
                s2f[i] = static_cast<int64_t>(it->second);
            }
        }
        DeviceTable ctbl;
        {
            struct ScopedNullPlanGuard {
                ExecRuntimeState &st;
                const PhysicalNodePlan *prev;
                explicit ScopedNullPlanGuard(ExecRuntimeState &s) : st(s), prev(s.active_node_plan) {
                    st.active_node_plan = nullptr;
                }
                ~ScopedNullPlanGuard() { st.active_node_plan = prev; }
            } child_plan_guard(state);
            ctbl = ExecuteExecNode(state, *froot);
        }
        EnsureHostTableUploadedToGpu(state, ctbl);
        if (ctbl.row_count == 0ULL) return (num_keys > 0u) ? emit_empty() : false;
        base_table.row_count = ctbl.row_count; base_table.device_id = state.device_id;
        ShareFilterBitmaskMeta(ctbl, base_table); base_table.columns.resize(nslots);
        for (size_t i = 0u; i < nslots; ++i) {
            if (s2f[i] < 0LL) continue;
            if (static_cast<size_t>(s2f[i]) >= ctbl.columns.size()) return false;
            base_table.columns[i] = ShareColumn(ctbl.columns[static_cast<size_t>(s2f[i])]);
        }
    } else {
        DeviceTable ctbl;
        {
            struct ScopedNullPlanGuard {
                ExecRuntimeState &st;
                const PhysicalNodePlan *prev;
                explicit ScopedNullPlanGuard(ExecRuntimeState &s) : st(s), prev(s.active_node_plan) {
                    st.active_node_plan = nullptr;
                }
                ~ScopedNullPlanGuard() { st.active_node_plan = prev; }
            } child_plan_guard(state);
            ctbl = ExecuteExecNode(state, *base_node);
        }
        EnsureHostTableUploadedToGpu(state, ctbl);
        if (num_keys > 0u && ctbl.row_count == 0ULL) return emit_empty();
        base_table.row_count = ctbl.row_count; base_table.device_id = state.device_id;
        ShareFilterBitmaskMeta(ctbl, base_table); base_table.columns.reserve(generic_base_col_indices.size());
        for (size_t i = 0u; i < generic_base_col_indices.size(); ++i) {
            if (generic_base_col_indices[i] >= ctbl.columns.size()) return false;
            base_table.columns.push_back(ShareColumn(ctbl.columns[generic_base_col_indices[i]]));
        }
    }

    auto bind_views = [&](InlineE3SlotProgram &sp) -> bool {
        if (!sp.active) return true;
        agg_sink_detail::ApplyAggExprSpecPolicyFlag(state, &node.phys_plan, sp.program);
        sp.input_views.clear(); sp.input_views.reserve(sp.input_base_slots.size());
        for (size_t i = 0u; i < sp.input_base_slots.size(); ++i) {
            const idx_t slot = sp.input_base_slots[i];
            if (slot >= base_table.columns.size()) return false;
            const DeviceColumn &col = base_table.columns[slot];
            if (col.IsIndexedStoreRef() ||
                (col.storage_kind != TENZZA_STORAGE_FLAT && col.storage_kind != TENZZA_STORAGE_FIXED_COMP_REF) ||
                col.dtype != sp.input_expected_dtypes[i]) return false;
            sp.input_views.push_back(col.MakeView());
        }
        return true;
    };
    if (!bind_views(filter_prog)) return false;
    for (size_t k = 0u; k < num_keys; ++k) if (!bind_views(key_progs[k])) return false;
    for (size_t a = 0u; a < eff_num_aggs; ++a) if (!bind_views(agg_progs[a])) return false;

    if (use_store_scan && !deferred_non_e3_store_filter && num_keys > 0u) {
        std::vector<idx_t> vns; std::unordered_set<idx_t> seen;
        for (size_t k = 0u; k < num_keys; ++k) {
            if (key_progs[k].active) continue;
            const idx_t s = plain_key_slots[k];
            if (s < base_table.columns.size() && base_table.columns[s].storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF && seen.insert(s).second) vns.push_back(s);
        }
        if (!vns.empty()) {
            const uint64_t nb = static_cast<uint64_t>(vns.size()) * base_table.row_count * 4ULL;
            const uint64_t hr = QueryLiveArbitratorHeadroomBytes(state.device_id);
            if (base_table.row_count < 500000ULL || !(any_inline_agg || any_checked_i128) || (hr != 0ULL && hr < nb + (512ULL << 20))) return false;
            for (size_t i = 0u; i < vns.size(); ++i) {
                DeviceColumn td;
                if (!TryLiftVNativeToCanonicalTransientDictOnGpu(state, base_table.columns[vns[i]], 262144u, td)) return false;
                base_table.columns[vns[i]] = std::move(td);
            }
        }
    }

    DeviceTable work_table; work_table.row_count = base_table.row_count; work_table.device_id = state.device_id;
    ShareFilterBitmaskMeta(base_table, work_table);
    std::unordered_map<idx_t, uint32_t> b2w;
    auto ensure_wcol = [&](idx_t bs) -> uint32_t {
        auto it = b2w.find(bs); if (it != b2w.end()) return it->second;
        const uint32_t wi = static_cast<uint32_t>(work_table.columns.size());
        work_table.columns.push_back(ShareColumn(base_table.columns[bs]));
        b2w[bs] = wi; return wi;
    };

    std::vector<TenzzaAggKeySpec> key_specs(num_keys);
    std::vector<const TenzzaExprProgramDesc *> kp_ptrs(num_keys, nullptr);
    std::vector<const TenzzaColumnView *> kp_cols(num_keys, nullptr);
    std::vector<uint32_t> kp_ncols(num_keys, 0u);
    std::vector<LogicalType> fk_types(num_keys, LogicalType::BIGINT);
    std::vector<TenzzaDType> fk_dtypes(num_keys, TENZZA_DTYPE_I64);
    for (size_t k = 0u; k < num_keys; ++k) {
        std::memset(&key_specs[k], 0, sizeof(TenzzaAggKeySpec));
        if (key_progs[k].active) {
            kp_ptrs[k] = &key_progs[k].program;
            kp_cols[k] = key_progs[k].input_views.empty() ? nullptr : &key_progs[k].input_views[0];
            kp_ncols[k] = static_cast<uint32_t>(key_progs[k].input_views.size());
            fk_types[k] = key_progs[k].out_logical_type; fk_dtypes[k] = key_progs[k].out_dtype;
        } else {
            key_specs[k].col_idx = ensure_wcol(plain_key_slots[k]);
            fk_types[k] = base_table.columns[plain_key_slots[k]].logical_type;
            fk_dtypes[k] = base_table.columns[plain_key_slots[k]].dtype;
        }
    }

    std::vector<TenzzaAggSpec> agg_specs(eff_num_aggs);
    std::vector<const TenzzaExprProgramDesc *> ap_ptrs(eff_num_aggs, nullptr);
    std::vector<const TenzzaColumnView *> ap_cols(eff_num_aggs, nullptr);
    std::vector<uint32_t> ap_ncols(eff_num_aggs, 0u);
    std::vector<LogicalType> out_agg_types; std::vector<TenzzaDType> out_agg_dtypes; std::vector<uint64_t> out_agg_vcaps;
    for (size_t a = 0u; a < eff_num_aggs; ++a) {
        std::memset(&agg_specs[a], 0, sizeof(TenzzaAggSpec));
        agg_specs[a].agg_op = static_cast<int32_t>(items[a].agg_op);
        agg_specs[a].distinct_tier_hint = TENZZA_AGG_DISTINCT_AUTO;
        agg_specs[a].val_transform = agg_vts[a];
        if (items[a].has_value_col) {
            if (agg_progs[a].active) {
                ap_ptrs[a] = &agg_progs[a].program;
                ap_cols[a] = agg_progs[a].input_views.empty() ? nullptr : &agg_progs[a].input_views[0];
                ap_ncols[a] = static_cast<uint32_t>(agg_progs[a].input_views.size());
            } else {
                const uint32_t wi = ensure_wcol(plain_agg_slots[a]);
                agg_specs[a].value_col_idx = wi;
                const DeviceColumn &vc = work_table.columns[wi];
                if ((items[a].agg_op == TENZZA_AGG_OP_MIN || items[a].agg_op == TENZZA_AGG_OP_MAX) &&
                    agg_vts[a] == static_cast<uint8_t>(TENZZA_AGG_VAL_IDENTITY) && vc.dtype == TENZZA_DTYPE_VARCHAR) {
                    items[a].varchar_out_cap = vc.IsStoreRef() ? 0ULL : std::max<uint64_t>(16ULL, vc.byte_count);
                }
            }
        }
        const bool mm_vt = (agg_vts[a] != static_cast<uint8_t>(TENZZA_AGG_VAL_IDENTITY)) &&
                           (items[a].agg_op == TENZZA_AGG_OP_MIN || items[a].agg_op == TENZZA_AGG_OP_MAX);
        out_agg_types.push_back(mm_vt ? LogicalType::BIGINT : items[a].return_type);
        out_agg_dtypes.push_back(items[a].kernel_out_dtype); out_agg_vcaps.push_back(items[a].varchar_out_cap);
    }
    if (work_table.columns.empty()) {
        for (size_t i = 0u; i < base_table.columns.size(); ++i) {
            if (base_table.columns[i].row_count == base_table.row_count &&
                (base_table.columns[i].IsStoreRef() || base_table.columns[i].data.Data() != nullptr || base_table.row_count == 0ULL)) {
                work_table.columns.push_back(ShareColumn(base_table.columns[i])); break;
            }
        }
    }

    TenzzaAggFusedExprInput fi; std::memset(&fi, 0, sizeof(fi));
    if (filter_prog.active) {
        fi.filter_prog_or_null = &filter_prog.program;
        fi.filter_cols_or_null = filter_prog.input_views.empty() ? nullptr : &filter_prog.input_views[0];
        fi.num_filter_cols = static_cast<uint32_t>(filter_prog.input_views.size());
    }
    if (any_inline_key && !kp_ptrs.empty()) { fi.key_progs_or_null = &kp_ptrs[0]; fi.key_prog_cols_or_null = &kp_cols[0]; fi.key_prog_num_cols_or_null = &kp_ncols[0]; }
    if (any_inline_agg && !ap_ptrs.empty()) { fi.agg_progs_or_null = &ap_ptrs[0]; fi.agg_prog_cols_or_null = &ap_cols[0]; fi.agg_prog_num_cols_or_null = &ap_ncols[0]; }

    GroupedAggExecOptions eff_opts; if (override_opts) eff_opts = *override_opts;
    const uint64_t obs_rows = (base_table.has_filter_bitmask && base_table.has_filter_surviving_count &&
                               base_table.filter_surviving_count <= base_table.row_count)
                                  ? base_table.filter_surviving_count : base_table.row_count;
    if (eff_opts.estimated_ndv == 0ULL && num_keys > 0u) {
        if (IsPipelineBreakerBaseNode(base_node) && obs_rows >= 262144ULL) {
            std::vector<const Expression *> kes(num_keys, nullptr);
            for (size_t k = 0u; k < num_keys; ++k) kes[k] = node.groups[k].get();
            eff_opts.estimated_ndv = EstimateKeyExprsNdv(
                state, (!node.children.empty() && node.children[0]) ? node.children[0].get() : nullptr, kes, obs_rows, 0ULL);
        } else eff_opts.estimated_ndv = EstimateGroupedAggNdv(state, node, obs_rows);
    }
    if (eff_opts.estimated_ndv > obs_rows) eff_opts.estimated_ndv = obs_rows;

    const bool use_f2_topk = can_f2_topk && (base_table.row_count <= 2097152ULL ||
                                             (eff_opts.estimated_ndv > 0ULL && eff_opts.estimated_ndv <= 524288ULL));
    if (has_limit && !use_f2_topk && !can_a7_bm && !can_vt_dir) return false;
    GroupedAggExecOptions dopts = eff_opts;
    if (use_f2_topk) agg_sink_detail::ClearAggLimitOptions(dopts);

    const bool has_fprog = filter_prog.active || any_inline_key || any_inline_agg;
    E5FusedSipDispatchOptions e5_opts;
    size_t msip_idx = 0u; uint32_t msip_wcol = 0u;
    const bool matched_sip = !has_limit && num_keys > 0u &&
        TryFindMatchingActiveSipBloom(state, node, base_node, use_store_scan, generic_base_col_indices,
                                      key_is_plain, plain_key_slots, base_types, &key_specs, &work_table, msip_idx, msip_wcol);
    if (matched_sip) {
        e5_opts.sip_bloom_or_null = state.active_sip_blooms[msip_idx].bloom;
        e5_opts.sip_key_col_idx = msip_wcol;
        e5_opts.sip_only_entry = !filter_prog.active && !any_inline_key && !any_inline_agg &&
                                 !any_deferred_compress_key && !any_vt_agg && !any_checked_i128 && !pref_e5;
    }
    e5_opts.prefer_e5_fused_api = has_fprog || any_checked_i128 || pref_e5 || matched_sip;

    std::vector<DeviceColumn> okc, oac; TenzzaAggResultDesc rdesc; std::memset(&rdesc, 0, sizeof(rdesc));
    const bool has_filt = filter_prog.active || base_table.has_filter_bitmask;
    bool sip_applied = false, agg_unsup = false, ran_ok = false;
    try {
        ran_ok = RunFusedE5AggWithRetry(state, work_table, key_specs, agg_specs, out_agg_types, out_agg_dtypes, out_agg_vcaps,
                                        variant_hint, &dopts, has_fprog ? &fi : nullptr, has_fprog ? &fk_types : nullptr,
                                        has_fprog ? &fk_dtypes : nullptr, e5_opts, okc, oac, rdesc, &sip_applied, &agg_unsup);
    } catch (const OutOfRangeException &) {
        if (num_keys > 0u && has_filt && (any_inline_key || any_inline_agg)) return false;
        throw;
    }
    if (!ran_ok || agg_unsup) return false;
    if (matched_sip && sip_applied) state.active_sip_blooms[msip_idx].applied = true;

    DeviceTable out; out.row_count = rdesc.out_num_groups; out.device_id = state.device_id;
    out.bindings = node.output_bindings; out.columns.reserve(num_keys + num_aggs);
    for (size_t k = 0u; k < okc.size(); ++k) out.columns.push_back(std::move(okc[k]));
    if (!synthetic_count) {
        for (size_t a = 0u; a < oac.size(); ++a) {
            DeviceColumn col = std::move(oac[a]);
            if (items[a].decimal_post_scale > 0u) col = ScaleDecimalF64OnGpu(state, col, items[a].decimal_post_scale);
            out.columns.push_back(agg_sink_detail::CastAggColToReturnType(state, std::move(col), items[a].return_type));
        }
    }
    if (use_f2_topk) { out = ApplyDeferredDictTopKOnGpu(state, std::move(out), node, eff_opts, num_keys, num_aggs); out.bindings = node.output_bindings; }
    if (any_deferred_compress_key) {
        for (size_t k = 0u; k < num_keys && k < out.columns.size(); ++k) {
            if (!deferred_compress_progs[k].active) continue;
            if (out.row_count == 0ULL) {
                out.columns[k] = AllocateDeviceColumn(node.output_types[k], deferred_compress_progs[k].out_dtype, 0ULL, 0ULL, true, state.device_id);
            } else {
                agg_sink_detail::ApplyAggExprSpecPolicyFlag(state, &node.phys_plan, deferred_compress_progs[k].program);
                std::vector<const DeviceColumn *> sin(1u, &out.columns[k]);
                out.columns[k] = RunCompiledProgramOnGpu(state, deferred_compress_progs[k].program, sin, node.output_types[k]);
            }
        }
    }
    if (captured_work_out) captured_work_out->valid = false;
    out_table = std::move(out);
    return true;
}

} // namespace ops_detail
} // namespace tenzza
} // namespace duckdb
