// SPDX-License-Identifier: Apache-2.0
// Inline E3 bytecode fused filter/key/aggregate expression aggregation (F1/F2).
// Strict -std=c++11.

#include "executor/ops_internal.hpp"
#include "planner/fragment_tpch_ops.hpp"
#include "planner/column_type.hpp"
#include "planner/expr_cast_policy.hpp"
#include "abi/ops_dispatch.hpp"
#include "storage/gpu_column_store_loader_internal.hpp"
#include "abi/column_bridge.hpp"
#include "abi/nested_column_bridge.hpp"
#include "planner/expr_program_lowerer.hpp"
#include "executor/composite_keys.hpp"
#include "executor/expr_eval.hpp"
#include "executor/fragment_executor.hpp"
#include "executor/case_enum_key.hpp"
#include "executor/chunked_varchar_ops.hpp"
#include "executor/ops_agg_e5_sip_helper.hpp"
#include "executor/ops_agg_ext.hpp"
#include "executor/ops_join_sip.hpp"
#include "executor/ops_scan_limit.hpp"
#include "executor/ops_window_ext.hpp"
#include "executor/ops_pruner_helpers.hpp"
#include "abi/primitives_loader.hpp"
#include "storage/tzdb_cpu_plan.hpp"
#include "storage/tzdb_store.hpp"
#include "storage/tzdb_table_function.hpp"
#include "storage/duckdb_storage_stats.hpp"
#include "storage/row_group_pruner.hpp"
#include "tenzza_storage_api.h"
#include "tenzza_types.h"

#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/function/table/table_scan.hpp"

#include "duckdb/common/allocator.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/exception/conversion_exception.hpp"
#include "duckdb/common/operator/add.hpp"
#include "duckdb/common/operator/multiply.hpp"
#include "duckdb/common/operator/subtract.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/common/types/decimal.hpp"
#include "duckdb/common/types/hugeint.hpp"
#include "duckdb/execution/expression_executor.hpp"
#include "duckdb/main/client_context.hpp"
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
#include "duckdb/planner/filter/optional_filter.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if !defined(_WIN32)
#include <dlfcn.h>
#endif


namespace duckdb {
namespace tenzza {

using namespace ops_detail;

namespace {

// ============================================================================

bool IsInlineE3Fixed64DType(TenzzaDType dt) {
    return dt == TENZZA_DTYPE_I8 || dt == TENZZA_DTYPE_I16 || dt == TENZZA_DTYPE_I32 || dt == TENZZA_DTYPE_I64 ||
           dt == TENZZA_DTYPE_U8 || dt == TENZZA_DTYPE_U16 || dt == TENZZA_DTYPE_U32 || dt == TENZZA_DTYPE_U64 ||
           dt == TENZZA_DTYPE_F32 || dt == TENZZA_DTYPE_F64 || dt == TENZZA_DTYPE_BOOL;
}

bool IsSafeI128InlineType(const LogicalType &lt) {
    return lt.id() == LogicalTypeId::HUGEINT ||
           (lt.id() == LogicalTypeId::DECIMAL && DecimalType::GetWidth(lt) > 18u);
}

bool IsSafeI128InlineCast(const LogicalType &src, const LogicalType &dst) {
    if (ResolveColumnType(src).UsesKeyEncoding() || ResolveColumnType(dst).UsesKeyEncoding()) {
        return false;
    }
    const bool src_ok = ResolveColumnType(src).InlineFixed64() || IsSafeI128InlineType(src);
    const bool dst_ok = ResolveColumnType(dst).InlineFixed64() || IsSafeI128InlineType(dst);
    if (!src_ok || !dst_ok) {
        return false;
    }
    if (IsSafeI128InlineType(dst) &&
        (src.id() == LogicalTypeId::FLOAT || src.id() == LogicalTypeId::DOUBLE)) {
        return false;
    }
    return true;
}

bool IsInlineE3ExprSafe(const Expression &expr, bool allow_i128 = false) {
    if (expr.IsVolatile() || expr.HasSubquery() || ExprContainsErrorFunction(expr)) {
        return false;
    }
    CheckNonBinaryCollationOrThrow(expr);
    if (!ResolveColumnType(expr.return_type).InlineFixed64() &&
        !(allow_i128 && IsSafeI128InlineType(expr.return_type))) {
        return false;
    }
    switch (expr.GetExpressionClass()) {
    case ExpressionClass::BOUND_COLUMN_REF:
    case ExpressionClass::BOUND_REF:
    case ExpressionClass::BOUND_CONSTANT:
        return true;
    case ExpressionClass::BOUND_CAST: {
        const BoundCastExpression &ce = expr.Cast<BoundCastExpression>();
        if (!ce.child) {
            return false;
        }
        const bool cast_ok = IsInlineGpuCast(ce.child->return_type, ce.return_type) ||
                             (allow_i128 && IsSafeI128InlineCast(ce.child->return_type,
                                                                 ce.return_type));
        return cast_ok && IsInlineE3ExprSafe(*ce.child, allow_i128);
    }
    case ExpressionClass::BOUND_FUNCTION: {
        const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
        const std::string lname = StringUtil::Lower(fn.function.name);
        if (lname == "substring" || lname == "substr" || lname == "left" || lname == "right" ||
            lname == "lower" || lname == "lcase" || lname == "upper" || lname == "ucase" ||
            lname == "trim" || lname == "ltrim" || lname == "rtrim" || lname == "strpos" ||
            lname == "instr" || lname == "position" ||
            lname == "__internal_compress_string_utinyint" ||
            lname == "__internal_compress_string_usmallint" ||
            lname == "__internal_compress_string_uinteger" ||
            lname == "__internal_compress_string_ubigint") {
            return false;
        }
        for (size_t i = 0u; i < fn.children.size(); ++i) {
            if (!fn.children[i]) {
                return false;
            }
            // Allow string literal unit argument in date_trunc/date_part/extract.
            if (i == 0u && fn.children[i]->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT &&
                fn.children[i]->return_type.id() == LogicalTypeId::VARCHAR &&
                (lname == "date_trunc" || lname == "datetrunc" || lname == "date_part" ||
                 lname == "datepart" || lname == "extract")) {
                continue;
            }
            if (!IsInlineE3ExprSafe(*fn.children[i], allow_i128)) {
                return false;
            }
        }
        return true;
    }
    case ExpressionClass::BOUND_COMPARISON: {
        const BoundComparisonExpression &cmp = expr.Cast<BoundComparisonExpression>();
        if (cmp.GetExpressionType() == ExpressionType::COMPARE_DISTINCT_FROM ||
            cmp.GetExpressionType() == ExpressionType::COMPARE_NOT_DISTINCT_FROM) {
            return false;
        }
        return cmp.left && cmp.right && IsInlineE3ExprSafe(*cmp.left, allow_i128) &&
               IsInlineE3ExprSafe(*cmp.right, allow_i128);
    }
    case ExpressionClass::BOUND_CONJUNCTION: {
        const BoundConjunctionExpression &conj = expr.Cast<BoundConjunctionExpression>();
        for (size_t i = 0u; i < conj.children.size(); ++i) {
            if (!conj.children[i] || !IsInlineE3ExprSafe(*conj.children[i], allow_i128)) {
                return false;
            }
        }
        return true;
    }
    case ExpressionClass::BOUND_OPERATOR: {
        const BoundOperatorExpression &op = expr.Cast<BoundOperatorExpression>();
        if (op.GetExpressionType() == ExpressionType::COMPARE_IN ||
            op.GetExpressionType() == ExpressionType::COMPARE_NOT_IN) {
            if (op.children.size() < 2u || op.children.size() > 9u || !op.children[0]) {
                return false;
            }
            TenzzaDType lhs_dt = TENZZA_DTYPE_I64;
            uint8_t lw = 0u, ls = 0u;
            if (!ExprProgramLowerer::TryMapLogicalTypeToDType(op.children[0]->return_type,
                                                                 lhs_dt, lw, ls) ||
                !IsInlineE3Fixed64DType(lhs_dt)) {
                return false;
            }
            for (size_t i = 1u; i < op.children.size(); ++i) {
                if (!op.children[i]) {
                    return false;
                }
                const LogicalType &rt = op.children[i]->return_type;
                if (rt.id() == LogicalTypeId::SQLNULL) {
                    continue;
                }
                TenzzaDType rdt = TENZZA_DTYPE_I64;
                uint8_t rw = 0u, rs = 0u;
                if (!ExprProgramLowerer::TryMapLogicalTypeToDType(rt, rdt, rw, rs) ||
                    rdt != lhs_dt ||
                    (op.children[0]->return_type.id() == LogicalTypeId::DECIMAL &&
                     (rt.id() != LogicalTypeId::DECIMAL || rs != ls))) {
                    return false;
                }
            }
        }
        for (size_t i = 0u; i < op.children.size(); ++i) {
            if (!op.children[i]) {
                return false;
            }
            if ((op.GetExpressionType() == ExpressionType::COMPARE_IN ||
                 op.GetExpressionType() == ExpressionType::COMPARE_NOT_IN) &&
                i > 0u && op.children[i]->return_type.id() == LogicalTypeId::SQLNULL) {
                continue;
            }
            if (!IsInlineE3ExprSafe(*op.children[i], allow_i128)) {
                return false;
            }
        }
        return true;
    }
    case ExpressionClass::BOUND_BETWEEN: {
        const BoundBetweenExpression &b = expr.Cast<BoundBetweenExpression>();
        return b.input && b.lower && b.upper && IsInlineE3ExprSafe(*b.input, allow_i128) &&
               IsInlineE3ExprSafe(*b.lower, allow_i128) && IsInlineE3ExprSafe(*b.upper, allow_i128);
    }
    case ExpressionClass::BOUND_CASE: {
        const BoundCaseExpression &ce = expr.Cast<BoundCaseExpression>();
        for (size_t i = 0u; i < ce.case_checks.size(); ++i) {
            if (!ce.case_checks[i].when_expr || !ce.case_checks[i].then_expr ||
                !IsInlineE3ExprSafe(*ce.case_checks[i].when_expr, allow_i128) ||
                !IsInlineE3ExprSafe(*ce.case_checks[i].then_expr, allow_i128)) {
                return false;
            }
        }
        return ce.else_expr && IsInlineE3ExprSafe(*ce.else_expr, allow_i128);
    }
    default:
        return false;
    }
}

bool IsInlineE3InstrSupported(const TenzzaExprInstr &ins, bool allow_i128 = false) {
    if (ins.dst_reg >= TENZZA_EXPR_MAX_REGISTERS) {
        return false;
    }
    const TenzzaDType rdt = static_cast<TenzzaDType>(ins.result_type);
    if (!IsInlineE3Fixed64DType(rdt) && !(allow_i128 && rdt == TENZZA_DTYPE_I128)) {
        return false;
    }
    switch (ins.opcode) {
    case TENZZA_EOP_COLUMN:
    case TENZZA_EOP_CONSTANT:
    case TENZZA_EOP_REFERENCE:
    case TENZZA_EOP_ADD:
    case TENZZA_EOP_SUBTRACT:
    case TENZZA_EOP_MULTIPLY:
    case TENZZA_EOP_DIVIDE:
    case TENZZA_EOP_INT_DIV:
    case TENZZA_EOP_MOD:
    case TENZZA_EOP_NEG:
    case TENZZA_EOP_ABS:
    case TENZZA_EOP_EQUAL:
    case TENZZA_EOP_NOT_EQUAL:
    case TENZZA_EOP_LESS_THAN:
    case TENZZA_EOP_LESS_THAN_OR_EQUAL:
    case TENZZA_EOP_GREATER_THAN:
    case TENZZA_EOP_GREATER_THAN_OR_EQUAL:
    case TENZZA_EOP_IS_DISTINCT_FROM:
    case TENZZA_EOP_IS_NOT_DISTINCT_FROM:
    case TENZZA_EOP_AND:
    case TENZZA_EOP_OR:
    case TENZZA_EOP_NOT:
    case TENZZA_EOP_IS_NULL:
    case TENZZA_EOP_IS_NOT_NULL:
    case TENZZA_EOP_IS_TRUE:
    case TENZZA_EOP_IS_FALSE:
    case TENZZA_EOP_IS_NOT_TRUE:
    case TENZZA_EOP_IS_NOT_FALSE:
    case TENZZA_EOP_TRY_CAST:
    case TENZZA_EOP_CAST:
    case TENZZA_EOP_CASE_WHEN:
    case TENZZA_EOP_COALESCE:
    case TENZZA_EOP_NULLIF:
    case TENZZA_EOP_GREATEST:
    case TENZZA_EOP_LEAST:
    case TENZZA_EOP_DATE_TRUNC_SECOND:
    case TENZZA_EOP_DATE_TRUNC_MINUTE:
    case TENZZA_EOP_DATE_TRUNC_HOUR:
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
    case TENZZA_EOP_EXTRACT_EPOCH:
    case TENZZA_EOP_FLOOR:
    case TENZZA_EOP_CEIL:
    case TENZZA_EOP_TRUNC:
    case TENZZA_EOP_ROUND:
    case TENZZA_EOP_SIGN:
    case TENZZA_EOP_SQRT:
    case TENZZA_EOP_LN:
    case TENZZA_EOP_LOG10:
    case TENZZA_EOP_EXP:
    case TENZZA_EOP_POW:
    case TENZZA_EOP_BIT_AND:
    case TENZZA_EOP_BIT_OR:
    case TENZZA_EOP_BIT_XOR:
    case TENZZA_EOP_BIT_SHL:
    case TENZZA_EOP_BIT_SHR:
    case TENZZA_EOP_BIT_NOT:
        return true;
    case TENZZA_EOP_DECIMAL_ADD:
    case TENZZA_EOP_DECIMAL_SUBTRACT:
    case TENZZA_EOP_DECIMAL_MULTIPLY:
    case TENZZA_EOP_DECIMAL_DIV:
        return (ins.result_type == TENZZA_DTYPE_I32 && ins.aux_u8 <= 9u) ||
               (ins.result_type == TENZZA_DTYPE_I64 && ins.aux_u8 <= 18u);
    case TENZZA_EOP_DECIMAL128_ADD:
    case TENZZA_EOP_DECIMAL128_SUB:
    case TENZZA_EOP_DECIMAL128_MUL:
    case TENZZA_EOP_DECIMAL128_DIV:
        return allow_i128 && ins.result_type == TENZZA_DTYPE_I128 && ins.aux_u8 <= 38u;
    case TENZZA_EOP_DECIMAL_ROUND:
    case TENZZA_EOP_DECIMAL_TRUNC:
        return (ins.result_type == TENZZA_DTYPE_I16 && ins.aux_u8 <= 4u) ||
               (ins.result_type == TENZZA_DTYPE_I32 && ins.aux_u8 <= 9u) ||
               (ins.result_type == TENZZA_DTYPE_I64 && ins.aux_u8 <= 18u) ||
               (allow_i128 && ins.result_type == TENZZA_DTYPE_I128 && ins.aux_u8 <= 38u);
    default:
        return false;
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

    InlineE3SlotProgram() : active(false), out_dtype(TENZZA_DTYPE_I64) {
        std::memset(&program, 0, sizeof(program));
    }
};

bool ValidateLoweredInlineE3Program(const LoweredExprProgram &lowered,
                                    const std::vector<LogicalType> &base_types,
                                    const LogicalType &expected_out_type,
                                    bool require_bool_out,
                                    InlineE3SlotProgram &out,
                                    bool allow_i128 = false) {
    out = InlineE3SlotProgram();
    if (!lowered.ok) {
        if (lowered.fail_code == static_cast<int32_t>(TENZZA_EXPR_ERR_NON_BINARY_COLLATION)) {
            MapExprEngineStatusToDuckDBException(lowered.fail_code, "inline_e3_fusion");
        }
        return false;
    }
    if (!lowered.string_ops.empty() || (!allow_i128 && lowered.uses_int128) ||
        lowered.produces_varchar) {
        return false;
    }
    const TenzzaExprProgramDesc &p = lowered.program;
    if (p.collation_is_non_binary != 0u) {
        MapExprEngineStatusToDuckDBException(
            static_cast<int32_t>(TENZZA_EXPR_ERR_NON_BINARY_COLLATION), "inline_e3_fusion");
    }
    const uint32_t banned_flags = allow_i128
                                      ? static_cast<uint32_t>(TENZZA_EXPR_PROG_FLAG_PRODUCES_VARCHAR)
                                      : static_cast<uint32_t>(TENZZA_EXPR_PROG_FLAG_USES_INT128 |
                                                              TENZZA_EXPR_PROG_FLAG_PRODUCES_VARCHAR);
    if ((p.flags & banned_flags) != 0u) {
        return false;
    }
    if (p.num_instructions == 0u || p.num_instructions > TENZZA_EXPR_MAX_INSTRUCTIONS ||
        p.max_live_regs > TENZZA_EXPR_MAX_REGISTERS || p.output_reg >= TENZZA_EXPR_MAX_REGISTERS) {
        return false;
    }
    if (lowered.inputs.empty() || lowered.inputs.size() > 16u ||
        p.num_inputs > lowered.inputs.size()) {
        return false;
    }
    const TenzzaDType out_dt = static_cast<TenzzaDType>(p.output_dtype);
    if (!IsInlineE3Fixed64DType(out_dt) && !(allow_i128 && out_dt == TENZZA_DTYPE_I128)) {
        return false;
    }
    if (require_bool_out && out_dt != TENZZA_DTYPE_BOOL) {
        return false;
    }
    for (uint16_t pc = 0u; pc < p.num_instructions; ++pc) {
        const auto &ins = p.instructions[pc];
        if (!IsInlineE3InstrSupported(ins, allow_i128)) {
            return false;
        }
    }
    out.input_base_slots.reserve(lowered.inputs.size());
    out.input_expected_dtypes.reserve(lowered.inputs.size());
    for (size_t i = 0u; i < lowered.inputs.size(); ++i) {
        const ExprInputColumn &ic = lowered.inputs[i];
        if (!ic.is_bound_ref || ic.ref_index >= base_types.size() ||
            (!IsInlineE3Fixed64DType(ic.tenzza_dtype) &&
             !(allow_i128 && ic.tenzza_dtype == TENZZA_DTYPE_I128))) {
            return false;
        }
        out.input_base_slots.push_back(ic.ref_index);
        out.input_expected_dtypes.push_back(ic.tenzza_dtype);
    }
    out.program = p;
    out.program.num_inputs = static_cast<uint8_t>(out.input_base_slots.size());
    out.out_logical_type = expected_out_type;
    out.out_dtype = out_dt;
    out.active = true;
    return true;
}

bool RewriteExprRefsToCompactSlots(
    unique_ptr<Expression> &expr_ptr,
    const std::unordered_map<uint64_t, size_t> &src_bind_to_src_idx,
    size_t src_col_count,
    const std::vector<idx_t> *src_proj_map_or_null,
    const std::function<bool(size_t, idx_t &, LogicalType &)> &alloc_slot_for_src_idx) {
    if (!expr_ptr) {
        return false;
    }
    const ExpressionClass cls = expr_ptr->GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr_ptr->Cast<BoundColumnRefExpression>();
        if (cr.depth != 0) {
            return false;
        }
        std::unordered_map<uint64_t, size_t>::const_iterator it =
            src_bind_to_src_idx.find(PackBindingKey(cr.binding));
        if (it == src_bind_to_src_idx.end()) {
            return false;
        }
        size_t src_idx = it->second;
        if (src_proj_map_or_null != nullptr && !src_proj_map_or_null->empty()) {
            if (src_idx >= src_proj_map_or_null->size()) {
                return false;
            }
            src_idx = static_cast<size_t>((*src_proj_map_or_null)[src_idx]);
        }
        idx_t compact_slot = 0;
        LogicalType slot_type;
        if (!alloc_slot_for_src_idx(src_idx, compact_slot, slot_type) ||
            slot_type != cr.return_type) {
            return false;
        }
        expr_ptr = make_uniq<BoundReferenceExpression>(slot_type, compact_slot);
        return true;
    }
    if (cls == ExpressionClass::BOUND_REF) {
        const BoundReferenceExpression &br = expr_ptr->Cast<BoundReferenceExpression>();
        size_t src_idx = static_cast<size_t>(br.index);
        if (src_proj_map_or_null != nullptr && !src_proj_map_or_null->empty()) {
            if (src_idx >= src_proj_map_or_null->size()) {
                return false;
            }
            src_idx = static_cast<size_t>((*src_proj_map_or_null)[src_idx]);
        }
        if (src_idx >= src_col_count) {
            return false;
        }
        idx_t compact_slot = 0;
        LogicalType slot_type;
        if (!alloc_slot_for_src_idx(src_idx, compact_slot, slot_type) ||
            slot_type != br.return_type) {
            return false;
        }
        expr_ptr = make_uniq<BoundReferenceExpression>(slot_type, compact_slot);
        return true;
    }
    if (cls == ExpressionClass::BOUND_SUBQUERY || cls == ExpressionClass::BOUND_LAMBDA ||
        cls == ExpressionClass::BOUND_LAMBDA_REF || cls == ExpressionClass::BOUND_PARAMETER) {
        return false;
    }
    bool ok = true;
    ExpressionIterator::EnumerateChildren(*expr_ptr, [&](unique_ptr<Expression> &child) {
        if (ok && child &&
            !RewriteExprRefsToCompactSlots(child, src_bind_to_src_idx, src_col_count,
                                           src_proj_map_or_null, alloc_slot_for_src_idx)) {
            ok = false;
        }
    });
    return ok;
}

uint32_t InlineFixedKeyRawBits(TenzzaDType dt) {
    switch (dt) {
    case TENZZA_DTYPE_BOOL: return 1u;
    case TENZZA_DTYPE_I8:
    case TENZZA_DTYPE_U8: return 8u;
    case TENZZA_DTYPE_I16:
    case TENZZA_DTYPE_U16: return 16u;
    case TENZZA_DTYPE_I32:
    case TENZZA_DTYPE_U32:
    case TENZZA_DTYPE_F32: return 32u;
    case TENZZA_DTYPE_I64:
    case TENZZA_DTYPE_U64:
    case TENZZA_DTYPE_F64: return 64u;
    default: return 129u;
    }
}

uint32_t InlineBitsForSpanU64(uint64_t span) {
    if (span == 0ULL) return 1u;
    uint32_t bits = 0u;
    while (span != 0ULL) {
        ++bits;
        span >>= 1u;
    }
    return bits;
}

bool IsInlineIntegralOrBoolDType(uint8_t dt) {
    return dt == TENZZA_DTYPE_BOOL || dt == TENZZA_DTYPE_I8 || dt == TENZZA_DTYPE_I16 ||
           dt == TENZZA_DTYPE_I32 || dt == TENZZA_DTYPE_I64 || dt == TENZZA_DTYPE_U8 ||
           dt == TENZZA_DTYPE_U16 || dt == TENZZA_DTYPE_U32 || dt == TENZZA_DTYPE_U64;
}

// Conservative tight packed bit-width estimate for an inline E3 key expression (strict C++11),
// mirroring engine InferExprKeyRangeBounds so 3..8-key temporal/modular GROUP BYs enter E5 JIT
// (PlanFusedKeyPacking remains the authoritative fail-closed gate if packed bits > 128).
uint32_t InlineExprKeyTightBits(const TenzzaExprProgramDesc &prog, TenzzaDType out_dt) {
    const uint32_t raw_b = InlineFixedKeyRawBits(out_dt);
    if (prog.num_instructions == 0u || prog.output_reg >= TENZZA_EXPR_MAX_REGISTERS) {
        return raw_b;
    }
    uint32_t reg_bits[TENZZA_EXPR_MAX_REGISTERS];
    uint8_t reg_dt[TENZZA_EXPR_MAX_REGISTERS];
    bool reg_is_const[TENZZA_EXPR_MAX_REGISTERS];
    int64_t reg_const_i64[TENZZA_EXPR_MAX_REGISTERS];
    for (uint32_t i = 0u; i < TENZZA_EXPR_MAX_REGISTERS; ++i) {
        reg_bits[i] = 64u;
        reg_dt[i] = static_cast<uint8_t>(TENZZA_DTYPE_I64);
        reg_is_const[i] = false;
        reg_const_i64[i] = 0LL;
    }
    for (uint16_t pc = 0u; pc < prog.num_instructions; ++pc) {
        const TenzzaExprInstr &in = prog.instructions[pc];
        if (in.dst_reg >= TENZZA_EXPR_MAX_REGISTERS) return raw_b;
        const TenzzaDType dt = static_cast<TenzzaDType>(in.result_type);
        uint32_t b = InlineFixedKeyRawBits(dt);
        bool is_c = false;
        int64_t c_val = 0LL;
        switch (in.opcode) {
        case TENZZA_EOP_CONSTANT:
            b = 1u;
            if ((in.flags & 1u) == 0u && IsInlineIntegralOrBoolDType(in.result_type)) {
                is_c = true;
                c_val = in.imm_i64;
            }
            break;
        case TENZZA_EOP_REFERENCE:
            if (in.src0_reg < TENZZA_EXPR_MAX_REGISTERS) {
                b = reg_bits[in.src0_reg];
                is_c = reg_is_const[in.src0_reg];
                c_val = reg_const_i64[in.src0_reg];
            }
            break;
        case TENZZA_EOP_EXTRACT_QUARTER:
        case TENZZA_EOP_SIGN:            b = 2u; break;
        case TENZZA_EOP_EXTRACT_DOW:     b = 3u; break;
        case TENZZA_EOP_EXTRACT_MONTH:   b = 4u; break;
        case TENZZA_EOP_EXTRACT_HOUR:
        case TENZZA_EOP_EXTRACT_DAY:     b = 5u; break;
        case TENZZA_EOP_EXTRACT_MINUTE:
        case TENZZA_EOP_EXTRACT_SECOND:
        case TENZZA_EOP_EXTRACT_WEEK:    b = 6u; break;
        case TENZZA_EOP_EXTRACT_DOY:     b = 9u; break;
        case TENZZA_EOP_EXTRACT_YEAR:
            if (in.src0_reg < TENZZA_EXPR_MAX_REGISTERS) {
                b = (reg_dt[in.src0_reg] == TENZZA_DTYPE_I32) ? 24u : 20u;
            }
            break;
        case TENZZA_EOP_CAST:
        case TENZZA_EOP_TRY_CAST:
            if ((in.flags & 0x08u) == 0u && in.src0_reg < TENZZA_EXPR_MAX_REGISTERS &&
                IsInlineIntegralOrBoolDType(reg_dt[in.src0_reg]) &&
                IsInlineIntegralOrBoolDType(in.result_type)) {
                b = std::min<uint32_t>(b, reg_bits[in.src0_reg]);
            }
            break;
        case TENZZA_EOP_MOD:
            if (in.src1_reg < TENZZA_EXPR_MAX_REGISTERS && reg_is_const[in.src1_reg] &&
                reg_const_i64[in.src1_reg] > 0LL) {
                const uint64_t cm1 = static_cast<uint64_t>(reg_const_i64[in.src1_reg] - 1LL);
                const bool is_u = (in.result_type == TENZZA_DTYPE_U8 ||
                                   in.result_type == TENZZA_DTYPE_U16 ||
                                   in.result_type == TENZZA_DTYPE_U32 ||
                                   in.result_type == TENZZA_DTYPE_U64);
                const uint64_t sp = is_u ? cm1 : ((cm1 <= (0xFFFFFFFFFFFFFFFFULL / 2ULL)) ? (2ULL * cm1) : 0xFFFFFFFFFFFFFFFFULL);
                b = std::min<uint32_t>(b, InlineBitsForSpanU64(sp));
            }
            break;
        case TENZZA_EOP_BIT_AND:
            if (in.src0_reg < TENZZA_EXPR_MAX_REGISTERS && in.src1_reg < TENZZA_EXPR_MAX_REGISTERS) {
                if (reg_is_const[in.src1_reg] && reg_const_i64[in.src1_reg] >= 0LL) {
                    b = std::min<uint32_t>(b, InlineBitsForSpanU64(static_cast<uint64_t>(reg_const_i64[in.src1_reg])));
                } else if (reg_is_const[in.src0_reg] && reg_const_i64[in.src0_reg] >= 0LL) {
                    b = std::min<uint32_t>(b, InlineBitsForSpanU64(static_cast<uint64_t>(reg_const_i64[in.src0_reg])));
                }
            }
            break;
        default:
            break;
        }
        reg_bits[in.dst_reg] = std::min<uint32_t>(b, InlineFixedKeyRawBits(dt));
        reg_dt[in.dst_reg] = in.result_type;
        reg_is_const[in.dst_reg] = is_c;
        reg_const_i64[in.dst_reg] = c_val;
    }
    return std::min<uint32_t>(raw_b, reg_bits[prog.output_reg]);
}

bool IsPipelineBreakerBaseNode(const ExecNode *base_node) {
    if (!base_node) {
        return false;
    }
    return base_node->kind != ExecNodeKind::SEQ_SCAN &&
           base_node->kind != ExecNodeKind::DIRECT_STORAGE_SCAN &&
           base_node->kind != ExecNodeKind::CHUNK_GET &&
           base_node->kind != ExecNodeKind::DUMMY_SCAN &&
           base_node->kind != ExecNodeKind::EXPRESSION_GET &&
           base_node->kind != ExecNodeKind::EMPTY_RESULT;
}

} // namespace

namespace ops_detail {

// Single-pass F1/F2 inline E3 bytecode fusion over `[PROJECTION]* -> [FILTER]? -> base_node`
// (both resident GpuColumnStore / `.tzdb` scans and generic GPU child tables), passing fixed-width
// E3 filter/key/agg-input programs directly to `tenzza_agg_eval_fused` without
// materializing 100 MB BOOL masks or 400 MB temporary expression columns.
bool TryExecuteFusedExprAggregate(ExecRuntimeState &state, const ExecNode &node,
                                  const GroupedAggExecOptions *override_opts,
                                  CapturedAggWorkTable *captured_work_out,
                                  DeviceTable &out_table) {
    if (state.disable_specializations) {
        return false;
    }
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasGroupedAggFused()) {
        return false;
    }
    if (node.children.size() != 1u || !node.children[0]) {
        return false;
    }
    const size_t num_keys = node.groups.size();
    const size_t num_aggs = node.expressions.size();
    const bool synthetic_count = (num_aggs == 0u);
    const size_t eff_num_aggs = synthetic_count ? 1u : num_aggs;
    if (num_keys > TENZZA_AGG_MAX_KEYS || eff_num_aggs > TENZZA_AGG_MAX_AGGS) {
        return false;
    }
    if (node.output_bindings.size() != num_keys + num_aggs ||
        node.output_types.size() != num_keys + num_aggs) {
        return false;
    }

    // Preserve exact forced variant reporting for tests pinning A1/A2/A3/A5/A6/A8 or E3/E4/S2,
    // while allowing A0, A4, and A7 (when Top-K override options are active).
    int32_t variant_hint = TENZZA_AGG_VARIANT_AUTO;
    if (!state.forced_variant.empty()) {
        if (num_keys == 0u && state.forced_variant == "agg.a0_tree_rle") {
            variant_hint = TENZZA_AGG_VARIANT_A0_TREE_RLE;
        } else if (num_keys > 0u && state.forced_variant == "agg.a4_global_hash") {
            variant_hint = TENZZA_AGG_VARIANT_A4_GLOBAL_HASH;
        } else if (num_keys > 0u && state.forced_variant == "agg.a7_bloom_topk" &&
                   override_opts != nullptr && override_opts->has_limit &&
                   override_opts->order_by_agg_idx != std::numeric_limits<uint32_t>::max()) {
            variant_hint = TENZZA_AGG_VARIANT_A7_BLOOM_TOPK;
        } else {
            return false;
        }
    }

    // Fail-closed collation checks and aggregate spec parsing before walking below AGGREGATE.
    for (size_t k = 0u; k < num_keys; ++k) {
        if (!node.groups[k]) {
            return false;
        }
        CheckNonBinaryCollationOrThrow(*node.groups[k]);
        if (node.groups[k]->IsVolatile() || node.groups[k]->HasSubquery() ||
            ExprContainsErrorFunction(*node.groups[k])) {
            return false;
        }
    }

    std::vector<PreparedAggItem> items;
    items.reserve(eff_num_aggs);
    bool any_distinct = false;
    bool any_var = false;
    bool any_checked_i128_agg = false;
    if (synthetic_count) {
        PreparedAggItem dummy;
        dummy.agg_op = TENZZA_AGG_OP_COUNT_STAR;
        dummy.return_type = LogicalType::BIGINT;
        dummy.kernel_out_dtype = TENZZA_DTYPE_I64;
        items.push_back(std::move(dummy));
    } else {
        for (size_t a = 0u; a < num_aggs; ++a) {
            if (!node.expressions[a] ||
                node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
                return false;
            }
            const BoundAggregateExpression &agg =
                node.expressions[a]->Cast<BoundAggregateExpression>();
            CheckNonBinaryCollationOrThrow(agg);
            if ((agg.order_bys && !agg.order_bys->orders.empty()) || agg.filter) {
                return false;
            }
            const std::string lname = StringUtil::Lower(agg.function.name);
            const bool is_distinct = agg.IsDistinct();
            PreparedAggItem item;
            item.return_type = agg.return_type;

            if (lname == "count_star" || (lname == "count" && agg.children.empty())) {
                if (is_distinct) {
                    return false;
                }
                item.agg_op = TENZZA_AGG_OP_COUNT_STAR;
                item.kernel_out_dtype = TENZZA_DTYPE_I64;
            } else if (lname == "count") {
                item.agg_op = is_distinct ? TENZZA_AGG_OP_COUNT_DISTINCT : TENZZA_AGG_OP_COUNT;
                item.has_value_col = true;
                item.kernel_out_dtype = TENZZA_DTYPE_I64;
                if (is_distinct) {
                    any_distinct = true;
                }
            } else if (lname == "sum" || lname == "sum_no_overflow") {
                if (is_distinct || agg.children.empty() || !agg.children[0]) {
                    return false;
                }
                item.has_value_col = true;
                if (IsCheckedWideAggInputType(agg.children[0]->return_type)) {
                    item.agg_op = TENZZA_AGG_OP_SUM_CHECKED_I128;
                    item.kernel_out_dtype = TENZZA_DTYPE_I128;
                    any_checked_i128_agg = true;
                } else if (agg.return_type.id() == LogicalTypeId::DOUBLE ||
                           agg.return_type.id() == LogicalTypeId::FLOAT) {
                    item.agg_op = TENZZA_AGG_OP_SUM_F64;
                    item.kernel_out_dtype = TENZZA_DTYPE_F64;
                } else {
                    item.agg_op = TENZZA_AGG_OP_SUM_I128;
                    item.kernel_out_dtype = TENZZA_DTYPE_I128;
                }
            } else if (lname == "avg") {
                if (is_distinct || agg.children.empty() || !agg.children[0] ||
                    agg.return_type.id() != LogicalTypeId::DOUBLE) {
                    return false;
                }
                item.has_value_col = true;
                item.kernel_out_dtype = TENZZA_DTYPE_F64;
                if (IsCheckedWideAggInputType(agg.children[0]->return_type)) {
                    item.agg_op = TENZZA_AGG_OP_AVG_CHECKED_I128;
                    any_checked_i128_agg = true;
                } else {
                    item.agg_op = TENZZA_AGG_OP_AVG;
                }
            } else if (lname == "min") {
                if (agg.children.empty() || !agg.children[0] ||
                    agg.children[0]->return_type.id() == LogicalTypeId::INTERVAL) {
                    return false;
                }
                item.agg_op = TENZZA_AGG_OP_MIN;
                item.has_value_col = true;
                if (!TryMapLogicalTypeToBridgeDType(agg.return_type, item.kernel_out_dtype)) {
                    return false;
                }
            } else if (lname == "max") {
                if (agg.children.empty() || !agg.children[0] ||
                    agg.children[0]->return_type.id() == LogicalTypeId::INTERVAL) {
                    return false;
                }
                item.agg_op = TENZZA_AGG_OP_MAX;
                item.has_value_col = true;
                if (!TryMapLogicalTypeToBridgeDType(agg.return_type, item.kernel_out_dtype)) {
                    return false;
                }
            } else if (lname == "var_samp" || lname == "variance") {
                item.agg_op = TENZZA_AGG_OP_VAR_SAMP;
                item.has_value_col = true;
                item.kernel_out_dtype = TENZZA_DTYPE_F64;
                any_var = true;
            } else if (lname == "var_pop") {
                item.agg_op = TENZZA_AGG_OP_VAR_POP;
                item.has_value_col = true;
                item.kernel_out_dtype = TENZZA_DTYPE_F64;
                any_var = true;
            } else if (lname == "stddev_samp" || lname == "stddev") {
                item.agg_op = TENZZA_AGG_OP_STDDEV_SAMP;
                item.has_value_col = true;
                item.kernel_out_dtype = TENZZA_DTYPE_F64;
                any_var = true;
            } else if (lname == "stddev_pop") {
                item.agg_op = TENZZA_AGG_OP_STDDEV_POP;
                item.has_value_col = true;
                item.kernel_out_dtype = TENZZA_DTYPE_F64;
                any_var = true;
            } else {
                return false;
            }

            if (item.has_value_col) {
                if (agg.children.empty() || !agg.children[0]) {
                    return false;
                }
                if (agg.children[0]->IsVolatile() || agg.children[0]->HasSubquery() ||
                    ExprContainsErrorFunction(*agg.children[0])) {
                    return false;
                }
                const LogicalType &val_ltype = agg.children[0]->return_type;
                if (val_ltype.id() == LogicalTypeId::DECIMAL) {
                    const uint8_t dec_s = DecimalType::GetScale(val_ltype);
                    if ((item.agg_op == TENZZA_AGG_OP_AVG ||
                         item.agg_op == TENZZA_AGG_OP_AVG_CHECKED_I128) && dec_s > 0u) {
                        item.decimal_post_scale = dec_s;
                    } else if ((item.agg_op == TENZZA_AGG_OP_SUM_F64 ||
                                item.agg_op == TENZZA_AGG_OP_VAR_SAMP ||
                                item.agg_op == TENZZA_AGG_OP_VAR_POP ||
                                item.agg_op == TENZZA_AGG_OP_STDDEV_SAMP ||
                                item.agg_op == TENZZA_AGG_OP_STDDEV_POP) &&
                               dec_s > 0u) {
                        return false;
                    }
                }
            }
            items.push_back(std::move(item));
        }
    }

    // Peel arbitrary interleaved `(PROJECTION | FILTER)*` chains below AGGREGATE
    // (including `PROJ -> FILTER -> PROJ -> JOIN` patterns) while preserving CanThrow safety.
    PeeledProjFilterChain peeled;
    if (!PeelInterleavedProjFilterChain(node, items, synthetic_count, peeled)) {
        return false;
    }
    const std::vector<const ExecNode *> &proj_chain = peeled.proj_chain;
    const std::vector<const ExecNode *> &mid_filters = peeled.mid_filters;
    const ExecNode *mid_filter = mid_filters.empty() ? nullptr : mid_filters[0];
    const ExecNode *base_node = peeled.base_node;
    vector<unique_ptr<Expression>> &inlined_keys = peeled.inlined_keys;
    vector<unique_ptr<Expression>> &inlined_aggs = peeled.inlined_aggs;
    vector<unique_ptr<Expression>> &peeled_preds = peeled.peeled_preds;

    // Build compact base column schema + predicates + rewritten expressions for either:
    //  Path A: resident GpuColumnStore / `.tzdb` SEQ_SCAN (zero-copy store refs, ZoneMap-aware)
    //  Path B: generic child operator (e.g., JOIN / in-memory SEQ_SCAN / CTE)
    bool use_store_scan = false;
#ifdef TENZZA_PACKED_VARCHAR_130
    StoreScanSource store_src;
    std::vector<StoreColSpec> base_store_specs;
    vector<ColumnBinding> base_store_bindings;
    if (base_node->kind == ExecNodeKind::SEQ_SCAN &&
        TryResolveStoreScanSource(state, *base_node, store_src)) {
        use_store_scan = true;
    }
#endif

    std::vector<LogicalType> base_types;
    std::vector<size_t> generic_base_col_indices;
    vector<unique_ptr<Expression>> all_preds;

    if (use_store_scan) {
#ifdef TENZZA_PACKED_VARCHAR_130
        std::vector<StoreColSpec> scan_out_specs;
        if (!ResolveScanOutputSpecs(store_src, *base_node, scan_out_specs)) {
            return false;
        }
        const idx_t kDummyTableIdx = std::numeric_limits<idx_t>::max();
        std::unordered_map<uint32_t, idx_t> cidx_to_slot;
        auto get_or_add_store_spec = [&](const StoreColSpec &sp, idx_t &slot_out) -> bool {
            if (sp.is_row_id) {
                return false;
            }
            std::unordered_map<uint32_t, idx_t>::const_iterator it = cidx_to_slot.find(sp.cidx);
            if (it != cidx_to_slot.end()) {
                if (base_store_specs[it->second].logical_type == sp.logical_type) {
                    slot_out = it->second;
                    return true;
                }
            }
            slot_out = static_cast<idx_t>(base_store_specs.size());
            base_store_specs.push_back(sp);
            base_store_bindings.push_back(ColumnBinding(kDummyTableIdx, slot_out));
            base_types.push_back(sp.logical_type);
            if (it == cidx_to_slot.end()) {
                cidx_to_slot[sp.cidx] = slot_out;
            }
            return true;
        };

        // 1. Pushed TableFilterSet predicates
        if (base_node->table_filters && !base_node->table_filters->filters.empty()) {
            for (auto it = base_node->table_filters->filters.begin();
                 it != base_node->table_filters->filters.end(); ++it) {
                if (!it->second || IsTableFilterNoOpOptional(*it->second, 0)) {
                    continue;
                }
                if (!IsTableFilterGpuExprSafe(*it->second, 0)) {
                    return false;
                }
                const idx_t rel_col = it->first;
                if (rel_col >= base_node->column_ids.size()) {
                    return false;
                }
                StoreColSpec sp;
                if (!TryResolveStoreColSpec(store_src, base_node->column_ids[rel_col], sp)) {
                    return false;
                }
                idx_t slot = 0;
                if (!get_or_add_store_spec(sp, slot)) {
                    return false;
                }
                unique_ptr<Expression> ref =
                    make_uniq<BoundReferenceExpression>(sp.logical_type, slot);
                bool tf_noop = false;
                unique_ptr<Expression> fexpr =
                    TableFilterToGpuExpression(*it->second, *ref, 0, tf_noop);
                if (tf_noop) {
                    continue;
                }
                if (!fexpr) {
                    return false;
                }
                CheckNonBinaryCollationOrThrow(*fexpr);
                all_preds.push_back(std::move(fexpr));
            }
        }

        // 2. Scan residual expressions (BoundReferenceExpression -> scan output)
        if (!base_node->expressions.empty()) {
            const bool pushdown_proj = base_node->table_function.projection_pushdown;
            std::unordered_set<uint64_t> dummy_b;
            std::unordered_set<idx_t> ref_idxs;
            bool bad = false;
            for (size_t i = 0u; i < base_node->expressions.size(); ++i) {
                if (!base_node->expressions[i] ||
                    !CollectExprRefsRecursive(*base_node->expressions[i], dummy_b, ref_idxs, bad) ||
                    bad || !dummy_b.empty()) {
                    return false;
                }
            }
            std::unordered_map<idx_t, idx_t> remap;
            for (std::unordered_set<idx_t>::const_iterator it = ref_idxs.begin();
                 it != ref_idxs.end(); ++it) {
                const idx_t scan_out_col = *it;
                StoreColSpec sp;
                if (!pushdown_proj) {
                    if (!TryResolveStoreColByPrimaryIdx(store_src, scan_out_col, sp)) {
                        return false;
                    }
                } else if (!base_node->projection_ids.empty()) {
                    if (scan_out_col >= base_node->projection_ids.size()) {
                        return false;
                    }
                    const idx_t rel_col = base_node->projection_ids[scan_out_col];
                    if (rel_col >= base_node->column_ids.size() ||
                        !TryResolveStoreColSpec(store_src, base_node->column_ids[rel_col], sp)) {
                        return false;
                    }
                } else {
                    if (scan_out_col >= base_node->column_ids.size() ||
                        !TryResolveStoreColSpec(store_src, base_node->column_ids[scan_out_col],
                                                sp)) {
                        return false;
                    }
                }
                idx_t slot = 0;
                if (!get_or_add_store_spec(sp, slot)) {
                    return false;
                }
                remap[scan_out_col] = slot;
            }
            for (size_t i = 0u; i < base_node->expressions.size(); ++i) {
                unique_ptr<Expression> cp = base_node->expressions[i]->Copy();
                if (!RemapBoundRefsInPlace(*cp, remap)) {
                    return false;
                }
                CheckNonBinaryCollationOrThrow(*cp);
                all_preds.push_back(std::move(cp));
            }
        }

        // Build scan output binding map for mid_filter & key/agg rewriting.
        std::unordered_map<uint64_t, size_t> scan_bind_to_idx;
        scan_bind_to_idx.reserve(base_node->output_bindings.size());
        for (size_t i = 0u; i < base_node->output_bindings.size() && i < scan_out_specs.size();
             ++i) {
            scan_bind_to_idx[PackBindingKey(base_node->output_bindings[i])] = i;
        }
        auto alloc_store_scan_slot = [&](size_t scan_idx, idx_t &slot_out,
                                         LogicalType &type_out) -> bool {
            if (scan_idx >= scan_out_specs.size()) {
                return false;
            }
            if (!get_or_add_store_spec(scan_out_specs[scan_idx], slot_out)) {
                return false;
            }
            type_out = scan_out_specs[scan_idx].logical_type;
            return true;
        };

        // 3. Peeled interleaved FILTER expressions (already substituted & remapped to scan space).
        for (size_t pi = 0u; pi < peeled_preds.size(); ++pi) {
            unique_ptr<Expression> cp = peeled_preds[pi]->Copy();
            if (!RewriteExprRefsToCompactSlots(cp, scan_bind_to_idx, scan_out_specs.size(),
                                               nullptr, alloc_store_scan_slot)) {
                return false;
            }
            all_preds.push_back(std::move(cp));
        }

        // 4. Rewrite inlined keys & agg inputs to compact store slots.
        for (size_t k = 0u; k < num_keys; ++k) {
            if (!RewriteExprRefsToCompactSlots(inlined_keys[k], scan_bind_to_idx,
                                               scan_out_specs.size(), nullptr,
                                               alloc_store_scan_slot)) {
                return false;
            }
        }
        for (size_t a = 0u; a < eff_num_aggs; ++a) {
            if (inlined_aggs[a] &&
                !RewriteExprRefsToCompactSlots(inlined_aggs[a], scan_bind_to_idx,
                                               scan_out_specs.size(), nullptr,
                                               alloc_store_scan_slot)) {
                return false;
            }
        }
        if (store_src.tz && !all_preds.empty()) {
            PruneTautologicalTzdbPreds(*store_src.tz, base_store_specs, base_store_bindings,
                                       all_preds);
        }
#endif
    } else {
        // Generic child table Path B: require static output schema on `base_node`.
        if (base_node->output_bindings.size() != base_node->output_types.size() ||
            base_node->output_types.empty()) {
            return false;
        }
        std::unordered_map<size_t, idx_t> src_to_compact;
        auto alloc_generic_slot = [&](size_t src_idx, idx_t &slot_out,
                                      LogicalType &type_out) -> bool {
            if (src_idx >= base_node->output_types.size()) {
                return false;
            }
            std::unordered_map<size_t, idx_t>::const_iterator it = src_to_compact.find(src_idx);
            if (it != src_to_compact.end()) {
                slot_out = it->second;
            } else {
                slot_out = static_cast<idx_t>(generic_base_col_indices.size());
                generic_base_col_indices.push_back(src_idx);
                base_types.push_back(base_node->output_types[src_idx]);
                src_to_compact[src_idx] = slot_out;
            }
            type_out = base_node->output_types[src_idx];
            return true;
        };

        std::unordered_map<uint64_t, size_t> base_bind_to_idx;
        base_bind_to_idx.reserve(base_node->output_bindings.size());
        for (size_t i = 0u; i < base_node->output_bindings.size(); ++i) {
            base_bind_to_idx[PackBindingKey(base_node->output_bindings[i])] = i;
        }
        for (size_t pi = 0u; pi < peeled_preds.size(); ++pi) {
            unique_ptr<Expression> cp = peeled_preds[pi]->Copy();
            if (!RewriteExprRefsToCompactSlots(cp, base_bind_to_idx,
                                               base_node->output_types.size(), nullptr,
                                               alloc_generic_slot)) {
                return false;
            }
            all_preds.push_back(std::move(cp));
        }
        for (size_t k = 0u; k < num_keys; ++k) {
            if (!RewriteExprRefsToCompactSlots(inlined_keys[k], base_bind_to_idx,
                                               base_node->output_types.size(), nullptr,
                                               alloc_generic_slot)) {
                return false;
            }
        }
        for (size_t a = 0u; a < eff_num_aggs; ++a) {
            if (inlined_aggs[a] &&
                !RewriteExprRefsToCompactSlots(inlined_aggs[a], base_bind_to_idx,
                                               base_node->output_types.size(), nullptr,
                                               alloc_generic_slot)) {
                return false;
            }
        }
    }

    // Lower filter conjunction (if any) to an inline E3 program BEFORE loading/executing base_node!
    // When a `.tzdb` scan filter includes non-E3 (e.g. VARCHAR) predicates beneath a PROJECTION
    // chain, keep the filter inside `ExecuteExecNode` while still peeling provably bijective
    // compressed-materialization group keys to compact post-agg outputs.
    InlineE3SlotProgram filter_prog;
    bool deferred_non_e3_store_filter = false;
    bool deferred_non_e3_generic_filter = false;
    if (!all_preds.empty()) {
        bool all_e3_safe = true;
        for (size_t i = 0u; i < all_preds.size(); ++i) {
            if (!all_preds[i] || !IsInlineE3ExprSafe(*all_preds[i], /*allow_i128=*/true)) {
                all_e3_safe = false;
                break;
            }
        }
        bool lowered_ok = false;
        if (all_e3_safe) {
            ExprLoweringOptions fopts;
            fopts.site = ExprLoweringSite::WHERE_FILTER;
            fopts.is_compressed_storage = use_store_scan;
            fopts.external_input_types = base_types;
            LoweredExprProgram lowered_f = ExprProgramLowerer::LowerConjunction(all_preds, fopts);
            lowered_ok = ValidateLoweredInlineE3Program(lowered_f, base_types, LogicalType::BOOLEAN,
                                                        /*require_bool_out=*/true, filter_prog,
                                                        /*allow_i128=*/true);
        }
        if (!lowered_ok) {
            if (!peeled.has_proj_below_filter && use_store_scan && mid_filters.size() <= 1u) {
                deferred_non_e3_store_filter = true;
                filter_prog = InlineE3SlotProgram();
            } else if (!peeled.has_proj_below_filter && !proj_chain.empty() &&
                       mid_filters.size() == 1u && mid_filter != nullptr) {
                deferred_non_e3_generic_filter = true;
                filter_prog = InlineE3SlotProgram();
            } else {
                return false;
            }
        }
    }

    // Lower non-bare group key & aggregate input expressions to inline E3 programs, deferring
    // provably bijective `__internal_compress_integral_*` wrappers on `.tzdb` columns to the
    // compact post-aggregation group outputs so 100M-row scans run directly over zero-copy refs.
    std::vector<InlineE3SlotProgram> key_progs(num_keys);
    std::vector<InlineE3SlotProgram> deferred_compress_progs(num_keys);
    std::vector<idx_t> plain_key_slots(num_keys, 0);
    std::vector<uint8_t> key_is_plain(num_keys, 0u);
    bool any_inline_key = false;
    bool any_deferred_compress_key = false;
    bool all_keys_f2_fixed64 = (num_keys >= 1u && num_keys <= 8u);
    uint32_t total_f2_key_bits = 0u;
    for (size_t k = 0u; k < num_keys; ++k) {
        const Expression &ke = *inlined_keys[k];
        if (ke.GetExpressionClass() == ExpressionClass::BOUND_REF) {
            const BoundReferenceExpression &br = ke.Cast<BoundReferenceExpression>();
            if (br.index < base_types.size() && base_types[br.index] == br.return_type) {
                plain_key_slots[k] = br.index;
                key_is_plain[k] = 1u;
                TenzzaDType kdt = TENZZA_DTYPE_I64;
                if (!TryMapLogicalTypeToBridgeDType(br.return_type, kdt)) {
                    all_keys_f2_fixed64 = false;
                } else if (IsInlineE3Fixed64DType(kdt)) {
                    total_f2_key_bits += InlineFixedKeyRawBits(kdt);
                } else if (kdt == TENZZA_DTYPE_VARCHAR) {
                    bool is_e5_dict_key = false;
#ifdef TENZZA_PACKED_VARCHAR_130
                    if (use_store_scan && br.index < base_store_specs.size() &&
                        store_src.store != nullptr) {
                        const StoreColSpec &sp = base_store_specs[br.index];
                        const TenzzaColKey ck{store_src.table_hash, store_src.total_rows,
                                              sp.cidx, 0u};
                        const int32_t lay = store_src.store->has_col(ck);
                        if (lay == TENZZA_COL_VARCHAR_DICT ||
                            (lay == TENZZA_COL_VARCHAR_NATIVE_COMP &&
                             GetStringExprEngineApi().HasTransientDictApi())) {
                            is_e5_dict_key = true;
                        }
                    }
#endif
                    if (!use_store_scan && br.index < generic_base_col_indices.size()) {
                        const size_t src_c = generic_base_col_indices[br.index];
                        if ((src_c < 64u &&
                             (base_node->opt_dict_output_mask & (1ULL << src_c)) != 0ULL) ||
                            base_node->kind == ExecNodeKind::SEQ_SCAN ||
                            base_node->kind == ExecNodeKind::PROJECTION ||
                            base_node->kind == ExecNodeKind::FILTER) {
                            is_e5_dict_key = true;
                        }
                    }
                    if (is_e5_dict_key) {
                        total_f2_key_bits += 32u;
                    } else {
                        all_keys_f2_fixed64 = false;
                    }
                } else {
                    all_keys_f2_fixed64 = false;
                }
                continue;
            }
        }
#ifdef TENZZA_PACKED_VARCHAR_130
        if (use_store_scan && store_src.tz &&
            ke.GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
            const BoundFunctionExpression &fn = ke.Cast<BoundFunctionExpression>();
            const std::string lname = StringUtil::Lower(fn.function.name);
            uint64_t target_max_u64 = 0ULL;
            bool is_comp_int = false;
            if (lname == "__internal_compress_integral_utinyint" &&
                fn.return_type.id() == LogicalTypeId::UTINYINT) {
                target_max_u64 = 255ULL;
                is_comp_int = true;
            } else if (lname == "__internal_compress_integral_usmallint" &&
                       fn.return_type.id() == LogicalTypeId::USMALLINT) {
                target_max_u64 = 65535ULL;
                is_comp_int = true;
            } else if (lname == "__internal_compress_integral_uinteger" &&
                       fn.return_type.id() == LogicalTypeId::UINTEGER) {
                target_max_u64 = 4294967295ULL;
                is_comp_int = true;
            } else if (lname == "__internal_compress_integral_ubigint" &&
                       fn.return_type.id() == LogicalTypeId::UBIGINT) {
                target_max_u64 = std::numeric_limits<uint64_t>::max();
                is_comp_int = true;
            }
            if (is_comp_int && fn.children.size() == 2u && fn.children[0] && fn.children[1] &&
                fn.children[0]->GetExpressionClass() == ExpressionClass::BOUND_REF &&
                fn.children[1]->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT &&
                fn.return_type == node.output_types[k]) {
                const BoundReferenceExpression &br =
                    fn.children[0]->Cast<BoundReferenceExpression>();
                const Value &min_val = fn.children[1]->Cast<BoundConstantExpression>().value;
                if (br.index < base_types.size() && br.index < base_store_specs.size() &&
                    base_types[br.index] == br.return_type && br.return_type.IsIntegral() &&
                    !min_val.IsNull() && min_val.type() == br.return_type &&
                    !base_store_specs[br.index].is_varchar &&
                    !base_store_specs[br.index].is_row_id) {
                    const uint32_t cidx = base_store_specs[br.index].cidx;
                    const bool is_u = (br.return_type.id() == LogicalTypeId::UTINYINT ||
                                       br.return_type.id() == LogicalTypeId::USMALLINT ||
                                       br.return_type.id() == LogicalTypeId::UINTEGER ||
                                       br.return_type.id() == LogicalTypeId::UBIGINT);
                    const bool is_s = (br.return_type.id() == LogicalTypeId::TINYINT ||
                                       br.return_type.id() == LogicalTypeId::SMALLINT ||
                                       br.return_type.id() == LogicalTypeId::INTEGER ||
                                       br.return_type.id() == LogicalTypeId::BIGINT);
                    bool bijective = (cidx < store_src.tz->num_cols() && (is_u || is_s));
                    bool any_nonempty = false;
                    int64_t gmin_s = std::numeric_limits<int64_t>::max();
                    int64_t gmax_s = std::numeric_limits<int64_t>::min();
                    uint64_t gmin_u = std::numeric_limits<uint64_t>::max();
                    uint64_t gmax_u = 0ULL;
                    const uint32_t nrgs = store_src.tz->rg_count();
                    for (uint32_t rg = 0u; bijective && rg < nrgs; ++rg) {
                        const TzdbChunkDesc &cd = store_src.tz->chunk(cidx, rg);
                        if (cd.row_count == 0u || cd.validity_mode == TZDB_VAL_ALL_NULL) {
                            continue;
                        }
                        const TzdbRgZoneMap &zm = cd.zone_map;
                        if (zm.has_min_max == 0u || zm.is_floating != 0u ||
                            (is_u && zm.is_unsigned == 0u) || (is_s && zm.is_unsigned != 0u)) {
                            bijective = false;
                            break;
                        }
                        any_nonempty = true;
                        if (is_u) {
                            const uint64_t lo = static_cast<uint64_t>(zm.min_i64);
                            const uint64_t hi = static_cast<uint64_t>(zm.max_i64);
                            if (lo < gmin_u) gmin_u = lo;
                            if (hi > gmax_u) gmax_u = hi;
                        } else {
                            if (zm.min_i64 < gmin_s) gmin_s = zm.min_i64;
                            if (zm.max_i64 > gmax_s) gmax_s = zm.max_i64;
                        }
                    }
                    if (bijective && any_nonempty) {
                        if (is_u) {
                            const uint64_t mv = min_val.GetValue<uint64_t>();
                            if (gmin_u < mv || (gmax_u - mv) > target_max_u64) {
                                bijective = false;
                            }
                        } else {
                            const int64_t mv = min_val.GetValue<int64_t>();
                            if (gmin_s < mv ||
                                (static_cast<uint64_t>(gmax_s) - static_cast<uint64_t>(mv)) >
                                    target_max_u64) {
                                bijective = false;
                            }
                        }
                    }
                    if (bijective) {
                        unique_ptr<Expression> single_cp = ke.Copy();
                        BoundFunctionExpression &sfn = single_cp->Cast<BoundFunctionExpression>();
                        sfn.children[0] = make_uniq<BoundReferenceExpression>(br.return_type, 0);
                        std::vector<LogicalType> single_types(1u, br.return_type);
                        ExprLoweringOptions sopts;
                        sopts.site = ExprLoweringSite::GROUP_BY_KEY;
                        sopts.is_compressed_storage = false;
                        sopts.external_input_types = single_types;
                        LoweredExprProgram lowered_s =
                            ExprProgramLowerer::LowerExpression(*single_cp, sopts);
                        InlineE3SlotProgram def_prog;
                        if (ValidateLoweredInlineE3Program(lowered_s, single_types,
                                                           node.output_types[k],
                                                           /*require_bool_out=*/false, def_prog) &&
                            def_prog.input_base_slots.size() == 1u &&
                            def_prog.input_base_slots[0] == 0u) {
                            TenzzaDType raw_dt = TENZZA_DTYPE_I64;
                            if (!TryMapLogicalTypeToBridgeDType(br.return_type, raw_dt) ||
                                !IsInlineE3Fixed64DType(raw_dt)) {
                                all_keys_f2_fixed64 = false;
                            } else {
                                total_f2_key_bits += InlineFixedKeyRawBits(raw_dt);
                            }
                            plain_key_slots[k] = br.index;
                            deferred_compress_progs[k] = std::move(def_prog);
                            any_deferred_compress_key = true;
                            continue;
                        }
                    }
                }
            }
        }
#endif
        if (!IsInlineE3ExprSafe(ke)) {
            return false;
        }
        ExprLoweringOptions kopts;
        kopts.site = ExprLoweringSite::GROUP_BY_KEY;
        kopts.is_compressed_storage = use_store_scan;
        kopts.external_input_types = base_types;
        LoweredExprProgram lowered_k = ExprProgramLowerer::LowerExpression(ke, kopts);
        if (!ValidateLoweredInlineE3Program(lowered_k, base_types, node.output_types[k],
                                            /*require_bool_out=*/false, key_progs[k])) {
            return false;
        }
        TenzzaDType exp_kdt = key_progs[k].out_dtype;
        if (!TryMapLogicalTypeToBridgeDType(node.output_types[k], exp_kdt) ||
            exp_kdt != key_progs[k].out_dtype) {
            return false;
        }
        if (!IsInlineE3Fixed64DType(exp_kdt)) {
            all_keys_f2_fixed64 = false;
        } else {
            total_f2_key_bits += InlineExprKeyTightBits(key_progs[k].program, exp_kdt);
        }
        any_inline_key = true;
    }

    std::vector<InlineE3SlotProgram> agg_progs(eff_num_aggs);
    std::vector<idx_t> plain_agg_slots(eff_num_aggs, 0);
    std::vector<uint8_t> agg_val_transforms(eff_num_aggs,
                                            static_cast<uint8_t>(TENZZA_AGG_VAL_IDENTITY));
    bool any_inline_agg = false;
    bool any_val_transform_agg = false;
    bool any_varchar_plain_agg = false;
    bool any_inline_distinct = false;
    const vector<ColumnBinding> empty_vlen_bindings;
    for (size_t a = 0u; a < eff_num_aggs; ++a) {
        if (!items[a].has_value_col || !inlined_aggs[a]) {
            continue;
        }
        const Expression &ae = *inlined_aggs[a];
        if (ae.GetExpressionClass() == ExpressionClass::BOUND_REF) {
            const BoundReferenceExpression &br = ae.Cast<BoundReferenceExpression>();
            if (br.index < base_types.size() && base_types[br.index] == br.return_type) {
                plain_agg_slots[a] = br.index;
                TenzzaDType adt = TENZZA_DTYPE_I64;
                if (TryMapLogicalTypeToBridgeDType(br.return_type, adt) &&
                    adt == TENZZA_DTYPE_VARCHAR) {
                    any_varchar_plain_agg = true;
                }
                continue;
            }
        }
        if (state.forced_variant.compare(0, 4, "str.") != 0 && IsAggOpEligibleForVarcharLenTransform(items[a].agg_op)) {
            uint32_t vlen_slot = 0u;
            uint8_t vlen_vt = static_cast<uint8_t>(TENZZA_AGG_VAL_IDENTITY);
            if (TryExtractVarcharLenAggInput(ae, empty_vlen_bindings, base_types, vlen_slot,
                                             vlen_vt)) {
                plain_agg_slots[a] = static_cast<idx_t>(vlen_slot);
                if (items[a].agg_op == TENZZA_AGG_OP_COUNT) {
                    agg_val_transforms[a] = static_cast<uint8_t>(TENZZA_AGG_VAL_IDENTITY);
                } else {
                    agg_val_transforms[a] = vlen_vt;
                    if (items[a].agg_op == TENZZA_AGG_OP_MIN ||
                        items[a].agg_op == TENZZA_AGG_OP_MAX) {
                        items[a].kernel_out_dtype = TENZZA_DTYPE_I64;
                    }
                }
                any_val_transform_agg = true;
                continue;
            }
        }
        if (!IsInlineE3ExprSafe(ae, /*allow_i128=*/true)) {
            return false;
        }
        ExprLoweringOptions aopts;
        aopts.site = ExprLoweringSite::AGG_INPUT;
        aopts.is_compressed_storage = use_store_scan;
        aopts.external_input_types = base_types;
        LoweredExprProgram lowered_a = ExprProgramLowerer::LowerExpression(ae, aopts);
        if (!ValidateLoweredInlineE3Program(lowered_a, base_types, ae.return_type,
                                            /*require_bool_out=*/false, agg_progs[a],
                                            /*allow_i128=*/true)) {
            return false;
        }
        if (items[a].agg_op == TENZZA_AGG_OP_COUNT_DISTINCT) {
            any_inline_distinct = true;
        }
        any_inline_agg = true;
    }

    const bool has_limit = (override_opts != nullptr && override_opts->has_limit);
    const bool has_order_limit =
        has_limit && override_opts->order_by_agg_idx != std::numeric_limits<uint32_t>::max();
    size_t pre_sip_idx = 0u;
    uint32_t pre_sip_col = 0u;
    const bool has_sip_bloom_candidate =
        !has_limit && num_keys > 0u &&
        TryFindMatchingActiveSipBloom(state, node, base_node, use_store_scan,
                                      generic_base_col_indices, key_is_plain, plain_key_slots,
                                      base_types, nullptr, nullptr, pre_sip_idx, pre_sip_col);
    const bool prefer_e5_whole_stage =
        (node.opt_fusion_boundary == GpuFusionBoundaryKind::FUSION_WHOLE_STAGE_E5_JIT) &&
        !any_distinct && !any_var && !any_varchar_plain_agg;

    // Require at least one inline E3/E5 expression, checked-I128 agg, live SIP bloom,
    // inline VARCHAR length transform, deferred key, or E5 whole-stage boundary stamp.
    if (!filter_prog.active && !any_inline_key && !any_inline_agg && !any_deferred_compress_key &&
        !any_val_transform_agg && !any_checked_i128_agg && !has_sip_bloom_candidate &&
        !prefer_e5_whole_stage) {
        return false;
    }

    // Route strictly to proven fast native paths (E5 supports chunking >8 aggs, I128 MIN/MAX,
    // checked-I128 SUM/AVG, DictCodeU32 group keys, and live SIP Bloom pushdown):
    const bool can_f1 =
        (num_keys == 0u) && !any_distinct && !any_varchar_plain_agg &&
        (filter_prog.active || any_inline_agg || any_val_transform_agg || any_checked_i128_agg ||
         prefer_e5_whole_stage);
    if (any_distinct && !has_limit && !filter_prog.active && !any_inline_key &&
        !state.disable_specializations && state.forced_variant.empty()) {
        return false;
    }
    const bool can_f2_shape = (num_keys >= 1u && num_keys <= 8u) && all_keys_f2_fixed64 &&
                              (num_keys <= 2u || total_f2_key_bits <= 128u) &&
                              eff_num_aggs <= TENZZA_AGG_MAX_AGGS && !any_var &&
                              !any_varchar_plain_agg && !any_inline_distinct;
    const bool can_f2_direct =
        can_f2_shape && !has_limit &&
        (filter_prog.active || any_inline_key || any_inline_agg || any_val_transform_agg ||
         any_checked_i128_agg || has_sip_bloom_candidate || prefer_e5_whole_stage);
    const bool can_a7_or_bitmask_only =
        ((num_keys > 0u) && (filter_prog.active || any_deferred_compress_key) && !any_inline_key &&
         !any_inline_agg) ||
        ((num_keys == 0u) && filter_prog.active && !any_inline_agg);
    const bool can_val_transform_direct =
        any_val_transform_agg && !any_inline_key && !any_inline_agg;

    uint64_t pre_est_ndv = (override_opts != nullptr) ? override_opts->estimated_ndv : 0ULL;
    uint64_t pre_rows_est = 0ULL;
    if (use_store_scan) {
#ifdef TENZZA_PACKED_VARCHAR_130
        pre_rows_est = store_src.total_rows;
#endif
    } else if (node.has_estimated_cardinality && node.estimated_cardinality > 0ULL) {
        pre_rows_est = node.estimated_cardinality;
    }
    if (pre_est_ndv == 0ULL && num_keys > 0u && pre_rows_est > 0ULL) {
        pre_est_ndv = EstimateGroupedAggNdv(state, node, pre_rows_est);
    }
    bool only_internal_compress_keys = any_inline_key && !filter_prog.active && !any_inline_agg;
    if (only_internal_compress_keys) {
        for (size_t k = 0u; k < num_keys; ++k) {
            if (!key_progs[k].active) continue;
            const Expression *ke = inlined_keys[k].get();
            while (ke && ke->GetExpressionClass() == ExpressionClass::BOUND_CAST) {
                ke = ke->Cast<BoundCastExpression>().child.get();
            }
            if (!ke || ke->GetExpressionClass() != ExpressionClass::BOUND_FUNCTION ||
                !StringUtil::StartsWith(
                    StringUtil::Lower(ke->Cast<BoundFunctionExpression>().function.name),
                    "__internal_compress_integral_")) {
                only_internal_compress_keys = false;
                break;
            }
        }
    }
    // Preserve dedicated A1 (ndv <= 32 direct SMEM) and A7 (Top-K Bloom/CMS) selection when
    // the only fused expression is DuckDB's internal integral key compression wrapper.
    const bool defer_compress_only_to_a1 =
        only_internal_compress_keys && !has_limit && num_keys == 1u &&
        pre_est_ndv > 0ULL && pre_est_ndv <= 32ULL &&
        state.forced_variant != "agg.a4_global_hash";
    const bool defer_compress_only_to_a7 =
        only_internal_compress_keys && has_limit && override_opts != nullptr &&
        override_opts->order_by_agg_idx != std::numeric_limits<uint32_t>::max() &&
        state.forced_variant != "agg.a4_global_hash";
    if (defer_compress_only_to_a1 || defer_compress_only_to_a7) {
        return false;
    }

    const bool f2_topk_ndv_ok =
        (use_store_scan && pre_rows_est <= 2097152ULL) ||
        (pre_est_ndv > 0ULL && pre_est_ndv <= 524288ULL);
    const bool can_f2_topk =
        can_f2_shape && has_limit && state.forced_variant != "agg.a7_bloom_topk" &&
        (override_opts == nullptr || (override_opts->sec_tiebreak_flags & 0x01u) == 0u) &&
        f2_topk_ndv_ok &&
        (filter_prog.active || any_inline_key || any_inline_agg || any_checked_i128_agg ||
         prefer_e5_whole_stage);

    if (!can_f1 && !can_f2_direct && !can_a7_or_bitmask_only && !can_val_transform_direct &&
        !can_f2_topk) {
        return false;
    }

    // Materialize/resolve ONLY the referenced base columns.
    DeviceTable base_table;
    if (use_store_scan && !deferred_non_e3_store_filter) {
#ifdef TENZZA_PACKED_VARCHAR_130
        RowGroupPruneResult zm_pr;
        bool have_zm_pr = false;
        if (store_src.tz && !all_preds.empty()) {
            if (TryPruneTzdbRowGroupsFromGpuPreds(*store_src.tz, base_store_specs,
                                                  base_store_bindings, all_preds, zm_pr)) {
                have_zm_pr = true;
                if (zm_pr.pruned_rgs > 0u) {
                    AddStorageRgPruned(static_cast<int64_t>(zm_pr.pruned_rgs));
                }
                if (zm_pr.surviving.empty()) {
                    SetStorageBackend("tzdb");
                    SetStorageIoTransport(IoTransportKindToName(store_src.tz->transport_kind()));
                    if (num_keys > 0u) {
                        RecordEmptyGroupedAggVariant(state, override_opts);
                        out_table = MakeEmptyTableFromSchema(node.output_types,
                                                             node.output_bindings, state.device_id);
                        if (captured_work_out != nullptr) {
                            captured_work_out->valid = false;
                        }
                        return true;
                    }
                    // Let ungrouped 0-row standard path emit exact identity aggregates.
                    return false;
                }
                if (zm_pr.pruned_rgs > 0u && zm_pr.surviving_rows * 10ULL < store_src.total_rows) {
                    // ZoneMaps pruned >90% of RowGroups: defer to ZoneMap row-span scan.
                    return false;
                }
            }
        }
        std::vector<uint8_t> active_base_slot(base_store_specs.size(), 0u);
        if (filter_prog.active) {
            for (size_t i = 0u; i < filter_prog.input_base_slots.size(); ++i) {
                active_base_slot[filter_prog.input_base_slots[i]] = 1u;
            }
        }
        for (size_t k = 0u; k < num_keys; ++k) {
            if (key_progs[k].active) {
                for (size_t j = 0u; j < key_progs[k].input_base_slots.size(); ++j) {
                    active_base_slot[key_progs[k].input_base_slots[j]] = 1u;
                }
            } else {
                active_base_slot[plain_key_slots[k]] = 1u;
            }
        }
        for (size_t a = 0u; a < eff_num_aggs; ++a) {
            if (!items[a].has_value_col) {
                continue;
            }
            if (agg_progs[a].active) {
                for (size_t j = 0u; j < agg_progs[a].input_base_slots.size(); ++j) {
                    active_base_slot[agg_progs[a].input_base_slots[j]] = 1u;
                }
            } else {
                active_base_slot[plain_agg_slots[a]] = 1u;
            }
        }
        std::vector<StoreColSpec> needed_store_specs;
        needed_store_specs.reserve(base_store_specs.size());
        for (size_t i = 0u; i < base_store_specs.size(); ++i) {
            if (active_base_slot[i] != 0u) {
                needed_store_specs.push_back(base_store_specs[i]);
            }
        }
        // Avoid eagerly loading cold VARCHAR or eviction-triggering cold secondary key/agg
        // columns under a selective filter (defer to staged filter + selective `.tzdb` fetch).
        if (filter_prog.active) {
            std::unordered_set<idx_t> filt_slots;
            for (size_t i = 0u; i < filter_prog.input_base_slots.size(); ++i) {
                filt_slots.insert(filter_prog.input_base_slots[i]);
            }
            const uint64_t budget_bytes = EstimateCoordinatedStoreBudgetBytes();
            const uint64_t cur_resident = GetStoreResidentBytesSafe(store_src);
            uint64_t total_cold_bytes = 0ULL;
            bool has_cold_secondary = false;
            for (size_t i = 0u; i < base_store_specs.size(); ++i) {
                if (active_base_slot[i] == 0u) {
                    continue;
                }
                const StoreColSpec &sp = base_store_specs[i];
                const TenzzaColKey ck{
                    store_src.table_hash, store_src.total_rows, sp.cidx, 0u};
                TenzzaColumnStorageKind sk = TENZZA_STORAGE_FLAT;
                if (MapStoreLayoutToStorageKind(store_src.store->has_col(ck), sp.is_varchar, sk)) {
                    continue;
                }
                if (sp.is_varchar) {
                    return false;
                }
                if (filt_slots.find(static_cast<idx_t>(i)) == filt_slots.end()) {
                    has_cold_secondary = true;
                }
                if (store_src.tz) {
                    const uint64_t est_b = EstimateTzdbFullColGpuBytes(*store_src.tz, sp);
                    if (est_b <= std::numeric_limits<uint64_t>::max() - total_cold_bytes) {
                        total_cold_bytes += est_b;
                    } else {
                        total_cold_bytes = std::numeric_limits<uint64_t>::max();
                    }
                }
            }
            if (has_cold_secondary && store_src.tz &&
                (IsVramTightForColdCol(cur_resident, total_cold_bytes, budget_bytes) ||
                 (budget_bytes > 0ULL && cur_resident >= (budget_bytes * 3ULL) / 4ULL))) {
                return false;
            }
        }
        std::unordered_map<uint32_t, DeviceColumn> resident_refs;
        if (!EnsureStoreBaseColumnRefs(state, store_src, needed_store_specs, resident_refs)) {
            return false;
        }
        base_table.row_count = store_src.total_rows;
        base_table.device_id = state.device_id;
        base_table.columns.resize(base_store_specs.size());
        for (size_t i = 0u; i < base_store_specs.size(); ++i) {
            if (active_base_slot[i] == 0u) {
                base_table.columns[i].logical_type = base_store_specs[i].logical_type;
                base_table.columns[i].dtype = base_store_specs[i].dtype;
                base_table.columns[i].row_count = store_src.total_rows;
                base_table.columns[i].device_id = state.device_id;
                continue;
            }
            std::unordered_map<uint32_t, DeviceColumn>::const_iterator rit =
                resident_refs.find(base_store_specs[i].cidx);
            if (rit == resident_refs.end()) {
                return false;
            }
            DeviceColumn col = ShareColumn(rit->second);
            col.logical_type = base_store_specs[i].logical_type;
            base_table.columns[i] = std::move(col);
        }
        if (have_zm_pr && zm_pr.pruned_rgs > 0u && store_src.total_rows > 0ULL &&
            zm_pr.surviving_rows * 4ULL < store_src.total_rows * 3ULL) {
            const uint64_t nwords = (store_src.total_rows + 63ULL) / 64ULL;
            std::vector<uint64_t> zm_words(static_cast<size_t>(nwords), 0ULL);
            for (size_t ri = 0u; ri < zm_pr.surviving.size(); ++ri) {
                const uint64_t s = zm_pr.surviving[ri].row_start;
                const uint64_t e = std::min<uint64_t>(
                    store_src.total_rows, s + static_cast<uint64_t>(zm_pr.surviving[ri].row_count));
                if (s >= e) {
                    continue;
                }
                const uint64_t w0 = s >> 6u;
                const uint64_t w1 = (e - 1ULL) >> 6u;
                const uint64_t m0 = (~0ULL) << (s & 63ULL);
                const uint32_t tail = static_cast<uint32_t>(e & 63ULL);
                const uint64_t m1 = (tail == 0u) ? (~0ULL) : ((1ULL << tail) - 1ULL);
                if (w0 == w1) {
                    zm_words[static_cast<size_t>(w0)] |= (m0 & m1);
                } else {
                    zm_words[static_cast<size_t>(w0)] |= m0;
                    for (uint64_t w = w0 + 1ULL; w < w1; ++w) {
                        zm_words[static_cast<size_t>(w)] = ~0ULL;
                    }
                    zm_words[static_cast<size_t>(w1)] |= m1;
                }
            }
            const uint64_t mask_bytes = nwords * sizeof(uint64_t);
            DeviceBuffer zm_buf(mask_bytes, state.device_id);
            zm_buf.CopyFromHost(&zm_words[0], mask_bytes);
            base_table.filter_bitmask = std::move(zm_buf);
            base_table.has_filter_bitmask = true;
            base_table.has_filter_surviving_count = true;
            base_table.filter_surviving_count = zm_pr.surviving_rows;
        }
#endif
    } else if (use_store_scan && deferred_non_e3_store_filter) {
#ifdef TENZZA_PACKED_VARCHAR_130
        // Execute the non-E3 (e.g. VARCHAR) filtered scan node normally, then bind only the
        // columns referenced by group keys and aggregate inputs for zero-EvalVm deferred keys.
        const ExecNode *filt_root = mid_filter ? mid_filter : base_node;
        std::vector<StoreColSpec> scan_out_specs;
        if (!ResolveScanOutputSpecs(store_src, *base_node, scan_out_specs)) {
            return false;
        }
        std::unordered_map<uint32_t, size_t> cidx_to_filt_out;
        const size_t n_filt_out = (mid_filter && !mid_filter->projection_map.empty())
                                      ? mid_filter->projection_map.size()
                                      : scan_out_specs.size();
        for (size_t i = 0u; i < n_filt_out; ++i) {
            const size_t si = (mid_filter && !mid_filter->projection_map.empty())
                                  ? static_cast<size_t>(mid_filter->projection_map[i])
                                  : i;
            if (si < scan_out_specs.size() && !scan_out_specs[si].is_row_id) {
                if (cidx_to_filt_out.find(scan_out_specs[si].cidx) == cidx_to_filt_out.end()) {
                    cidx_to_filt_out[scan_out_specs[si].cidx] = i;
                }
            }
        }
        std::vector<uint8_t> slot_needed(base_store_specs.size(), 0u);
        for (size_t k = 0u; k < num_keys; ++k) {
            if (key_progs[k].active) {
                for (size_t j = 0u; j < key_progs[k].input_base_slots.size(); ++j) {
                    slot_needed[key_progs[k].input_base_slots[j]] = 1u;
                }
            } else {
                slot_needed[plain_key_slots[k]] = 1u;
            }
        }
        for (size_t a = 0u; a < eff_num_aggs; ++a) {
            if (!items[a].has_value_col) {
                continue;
            }
            if (agg_progs[a].active) {
                for (size_t j = 0u; j < agg_progs[a].input_base_slots.size(); ++j) {
                    slot_needed[agg_progs[a].input_base_slots[j]] = 1u;
                }
            } else {
                slot_needed[plain_agg_slots[a]] = 1u;
            }
        }
        std::vector<int64_t> slot_to_filt_out(base_store_specs.size(), -1LL);
        for (size_t i = 0u; i < base_store_specs.size(); ++i) {
            if (slot_needed[i] == 0u) {
                continue;
            }
            std::unordered_map<uint32_t, size_t>::const_iterator it =
                cidx_to_filt_out.find(base_store_specs[i].cidx);
            if (it == cidx_to_filt_out.end()) {
                return false;
            }
            slot_to_filt_out[i] = static_cast<int64_t>(it->second);
        }

        DeviceTable child_tbl = ExecuteExecNode(state, *filt_root);
        EnsureHostTableUploadedToGpu(state, child_tbl);
        if (num_keys > 0u && child_tbl.row_count == 0ULL) {
            RecordEmptyGroupedAggVariant(state, override_opts);
            out_table =
                MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id);
            if (captured_work_out != nullptr) {
                captured_work_out->valid = false;
            }
            return true;
        }
        if (num_keys == 0u && child_tbl.row_count == 0ULL) {
            return false;
        }
        base_table.row_count = child_tbl.row_count;
        base_table.device_id = state.device_id;
        ShareFilterBitmaskMeta(child_tbl, base_table);
        base_table.columns.resize(base_store_specs.size());
        for (size_t i = 0u; i < base_store_specs.size(); ++i) {
            if (slot_to_filt_out[i] < 0LL) {
                continue;
            }
            const size_t fidx = static_cast<size_t>(slot_to_filt_out[i]);
            if (fidx >= child_tbl.columns.size()) {
                return false;
            }
            base_table.columns[i] = ShareColumn(child_tbl.columns[fidx]);
        }
#endif
    } else if (deferred_non_e3_generic_filter && mid_filter != nullptr) {
        std::vector<uint8_t> slot_needed(generic_base_col_indices.size(), 0u);
        for (size_t k = 0u; k < num_keys; ++k) {
            if (key_progs[k].active) {
                for (size_t j = 0u; j < key_progs[k].input_base_slots.size(); ++j) {
                    slot_needed[key_progs[k].input_base_slots[j]] = 1u;
                }
            } else {
                slot_needed[plain_key_slots[k]] = 1u;
            }
        }
        for (size_t a = 0u; a < eff_num_aggs; ++a) {
            if (!items[a].has_value_col) {
                continue;
            }
            if (agg_progs[a].active) {
                for (size_t j = 0u; j < agg_progs[a].input_base_slots.size(); ++j) {
                    slot_needed[agg_progs[a].input_base_slots[j]] = 1u;
                }
            } else {
                slot_needed[plain_agg_slots[a]] = 1u;
            }
        }
        std::unordered_map<size_t, size_t> base_idx_to_filt_out;
        if (!mid_filter->projection_map.empty()) {
            for (size_t fi = 0u; fi < mid_filter->projection_map.size(); ++fi) {
                const size_t bi = static_cast<size_t>(mid_filter->projection_map[fi]);
                if (base_idx_to_filt_out.find(bi) == base_idx_to_filt_out.end()) {
                    base_idx_to_filt_out[bi] = fi;
                }
            }
        } else {
            for (size_t bi = 0u; bi < base_node->output_types.size(); ++bi) {
                base_idx_to_filt_out[bi] = bi;
            }
        }
        std::vector<int64_t> slot_to_filt_out(generic_base_col_indices.size(), -1LL);
        for (size_t i = 0u; i < generic_base_col_indices.size(); ++i) {
            if (slot_needed[i] == 0u) {
                continue;
            }
            std::unordered_map<size_t, size_t>::const_iterator it =
                base_idx_to_filt_out.find(generic_base_col_indices[i]);
            if (it == base_idx_to_filt_out.end()) {
                return false;
            }
            slot_to_filt_out[i] = static_cast<int64_t>(it->second);
        }

        DeviceTable child_tbl = ExecuteExecNode(state, *mid_filter);
        EnsureHostTableUploadedToGpu(state, child_tbl);
        if (num_keys > 0u && child_tbl.row_count == 0ULL) {
            RecordEmptyGroupedAggVariant(state, override_opts);
            out_table =
                MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id);
            if (captured_work_out != nullptr) {
                captured_work_out->valid = false;
            }
            return true;
        }
        if (num_keys == 0u && child_tbl.row_count == 0ULL) {
            return false;
        }
        base_table.row_count = child_tbl.row_count;
        base_table.device_id = state.device_id;
        ShareFilterBitmaskMeta(child_tbl, base_table);
        base_table.columns.resize(generic_base_col_indices.size());
        for (size_t i = 0u; i < generic_base_col_indices.size(); ++i) {
            if (slot_to_filt_out[i] < 0LL) {
                continue;
            }
            const size_t fidx = static_cast<size_t>(slot_to_filt_out[i]);
            if (fidx >= child_tbl.columns.size()) {
                return false;
            }
            base_table.columns[i] = ShareColumn(child_tbl.columns[fidx]);
        }
    } else {
        DeviceTable child_tbl = ExecuteExecNode(state, *base_node);
        EnsureHostTableUploadedToGpu(state, child_tbl);
        if (num_keys > 0u && child_tbl.row_count == 0ULL) {
            RecordEmptyGroupedAggVariant(state, override_opts);
            out_table =
                MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id);
            if (captured_work_out != nullptr) {
                captured_work_out->valid = false;
            }
            return true;
        }
        base_table.row_count = child_tbl.row_count;
        base_table.device_id = state.device_id;
        ShareFilterBitmaskMeta(child_tbl, base_table);
        base_table.columns.reserve(generic_base_col_indices.size());
        for (size_t i = 0u; i < generic_base_col_indices.size(); ++i) {
            const size_t src_c = generic_base_col_indices[i];
            if (src_c >= child_tbl.columns.size()) {
                return false;
            }
            base_table.columns.push_back(ShareColumn(child_tbl.columns[src_c]));
        }
    }

    // Bind per-program input column views and validate runtime storage kinds & dtypes.
    auto bind_prog_views = [&](InlineE3SlotProgram &sp) -> bool {
        if (!sp.active) {
            return true;
        }
        sp.input_views.clear();
        sp.input_views.reserve(sp.input_base_slots.size());
        for (size_t i = 0u; i < sp.input_base_slots.size(); ++i) {
            const idx_t slot = sp.input_base_slots[i];
            if (slot >= base_table.columns.size()) {
                return false;
            }
            const DeviceColumn &col = base_table.columns[slot];
            if (col.IsIndexedStoreRef() ||
                (col.storage_kind != TENZZA_STORAGE_FLAT &&
                 col.storage_kind != TENZZA_STORAGE_FIXED_COMP_REF) ||
                col.dtype != sp.input_expected_dtypes[i]) {
                return false;
            }
            sp.input_views.push_back(col.MakeView());
        }
        return true;
    };
    if (!bind_prog_views(filter_prog)) {
        return false;
    }
    for (size_t k = 0u; k < num_keys; ++k) {
        if (!bind_prog_views(key_progs[k])) {
            return false;
        }
    }
    for (size_t a = 0u; a < eff_num_aggs; ++a) {
        if (!bind_prog_views(agg_progs[a])) {
            return false;
        }
    }

    // Lift low-cardinality multi-segment LOCAL_DICT / DICT_FSST VARCHAR store keys into canonical
    // TransientDict (`DictCodeU32`) when VRAM headroom permits so E5 whole-stage JIT executes
    // scan + filter + inline exprs + grouped agg in a single register-fused pass without scratch.
    // Strictly restricted to resident store scans so we never re-execute a child JOIN subtree.
    if (use_store_scan && !deferred_non_e3_store_filter && num_keys > 0u) {
        std::vector<idx_t> vnative_key_slots;
        std::unordered_set<idx_t> seen_vn_slots;
        for (size_t k = 0u; k < num_keys; ++k) {
            if (key_progs[k].active) {
                continue;
            }
            const idx_t slot = plain_key_slots[k];
            if (slot < base_table.columns.size() &&
                base_table.columns[slot].storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF &&
                seen_vn_slots.insert(slot).second) {
                vnative_key_slots.push_back(slot);
            }
        }
        if (!vnative_key_slots.empty()) {
            const uint64_t need_bytes =
                static_cast<uint64_t>(vnative_key_slots.size()) * base_table.row_count * 4ULL;
            uint64_t headroom = std::numeric_limits<uint64_t>::max();
            const PrimitivesApiTable &papi = GetPrimitivesApi();
            if (papi.library_loaded && papi.mem_arbitrator_stats != nullptr) {
                TenzzaMemoryArbitratorStats mst;
                std::memset(&mst, 0, sizeof(mst));
                if (papi.mem_arbitrator_stats(state.device_id, &mst) == TENZZA_OK &&
                    mst.effective_budget_bytes > 0ULL) {
                    const uint64_t used =
                        mst.store_live_bytes + mst.query_live_bytes + mst.scratch_live_bytes;
                    headroom = (mst.effective_budget_bytes > used)
                                   ? (mst.effective_budget_bytes - used)
                                   : 0ULL;
                }
            }
            const bool headroom_ok =
                (headroom == std::numeric_limits<uint64_t>::max()) ||
                (headroom >= need_bytes + (512ULL << 20));
            if (base_table.row_count < 500000ULL ||
                !(any_inline_agg || any_checked_i128_agg) || !headroom_ok) {
                return false;
            }
            for (size_t i = 0u; i < vnative_key_slots.size(); ++i) {
                const idx_t slot = vnative_key_slots[i];
                DeviceColumn lifted_td;
                if (!TryLiftVNativeToCanonicalTransientDictOnGpu(state, base_table.columns[slot],
                                                                 262144u, lifted_td)) {
                    return false;
                }
                base_table.columns[slot] = std::move(lifted_td);
            }
        }
    }

    // Assemble work_table containing ONLY plain (non-inline) key and agg columns, plus
    // TenzzaAggFusedExprInput pointing to all inline E3 filter/key/agg-input programs.
    DeviceTable work_table;
    work_table.row_count = base_table.row_count;
    work_table.device_id = state.device_id;
    ShareFilterBitmaskMeta(base_table, work_table);

    std::unordered_map<idx_t, uint32_t> base_slot_to_work_col;
    auto ensure_work_col = [&](idx_t base_slot) -> uint32_t {
        std::unordered_map<idx_t, uint32_t>::const_iterator it =
            base_slot_to_work_col.find(base_slot);
        if (it != base_slot_to_work_col.end()) {
            return it->second;
        }
        const uint32_t widx = static_cast<uint32_t>(work_table.columns.size());
        work_table.columns.push_back(ShareColumn(base_table.columns[base_slot]));
        base_slot_to_work_col[base_slot] = widx;
        return widx;
    };

    std::vector<TenzzaAggKeySpec> key_specs(num_keys);
    std::vector<const TenzzaExprProgramDesc *> key_prog_ptrs(num_keys, nullptr);
    std::vector<const TenzzaColumnView *> key_prog_col_ptrs(num_keys, nullptr);
    std::vector<uint32_t> key_prog_num_cols(num_keys, 0u);
    std::vector<LogicalType> fused_key_types(num_keys, LogicalType::BIGINT);
    std::vector<TenzzaDType> fused_key_dtypes(num_keys, TENZZA_DTYPE_I64);
    for (size_t k = 0u; k < num_keys; ++k) {
        std::memset(&key_specs[k], 0, sizeof(TenzzaAggKeySpec));
        if (key_progs[k].active) {
            key_prog_ptrs[k] = &key_progs[k].program;
            key_prog_col_ptrs[k] =
                key_progs[k].input_views.empty() ? nullptr : &key_progs[k].input_views[0];
            key_prog_num_cols[k] = static_cast<uint32_t>(key_progs[k].input_views.size());
            fused_key_types[k] = key_progs[k].out_logical_type;
            fused_key_dtypes[k] = key_progs[k].out_dtype;
        } else {
            key_specs[k].col_idx = ensure_work_col(plain_key_slots[k]);
            fused_key_types[k] = base_table.columns[plain_key_slots[k]].logical_type;
            fused_key_dtypes[k] = base_table.columns[plain_key_slots[k]].dtype;
        }
    }

    std::vector<TenzzaAggSpec> agg_specs(eff_num_aggs);
    std::vector<const TenzzaExprProgramDesc *> agg_prog_ptrs(eff_num_aggs, nullptr);
    std::vector<const TenzzaColumnView *> agg_prog_col_ptrs(eff_num_aggs, nullptr);
    std::vector<uint32_t> agg_prog_num_cols(eff_num_aggs, 0u);
    std::vector<LogicalType> out_agg_types;
    std::vector<TenzzaDType> out_agg_dtypes;
    std::vector<uint64_t> out_agg_vcaps;
    out_agg_types.reserve(eff_num_aggs);
    out_agg_dtypes.reserve(eff_num_aggs);
    out_agg_vcaps.reserve(eff_num_aggs);
    for (size_t a = 0u; a < eff_num_aggs; ++a) {
        std::memset(&agg_specs[a], 0, sizeof(TenzzaAggSpec));
        agg_specs[a].agg_op = static_cast<int32_t>(items[a].agg_op);
        agg_specs[a].distinct_tier_hint = TENZZA_AGG_DISTINCT_AUTO;
        agg_specs[a].val_transform = agg_val_transforms[a];
        if (items[a].has_value_col) {
            if (agg_progs[a].active) {
                agg_prog_ptrs[a] = &agg_progs[a].program;
                agg_prog_col_ptrs[a] =
                    agg_progs[a].input_views.empty() ? nullptr : &agg_progs[a].input_views[0];
                agg_prog_num_cols[a] = static_cast<uint32_t>(agg_progs[a].input_views.size());
            } else {
                const uint32_t widx = ensure_work_col(plain_agg_slots[a]);
                agg_specs[a].value_col_idx = widx;
                const DeviceColumn &vcol = work_table.columns[widx];
                if ((items[a].agg_op == TENZZA_AGG_OP_MIN || items[a].agg_op == TENZZA_AGG_OP_MAX) &&
                    agg_val_transforms[a] == static_cast<uint8_t>(TENZZA_AGG_VAL_IDENTITY) &&
                    vcol.dtype == TENZZA_DTYPE_VARCHAR) {
                    items[a].varchar_out_cap =
                        vcol.IsStoreRef() ? 0ULL : std::max<uint64_t>(16ULL, vcol.byte_count);
                }
            }
        }
        const bool min_max_vt =
            (agg_val_transforms[a] != static_cast<uint8_t>(TENZZA_AGG_VAL_IDENTITY)) &&
            (items[a].agg_op == TENZZA_AGG_OP_MIN || items[a].agg_op == TENZZA_AGG_OP_MAX);
        out_agg_types.push_back(min_max_vt ? LogicalType::BIGINT : items[a].return_type);
        out_agg_dtypes.push_back(items[a].kernel_out_dtype);
        out_agg_vcaps.push_back(items[a].varchar_out_cap);
    }

    // Ensure non-empty work_table.columns with zero extra allocation when all inputs are inline.
    if (work_table.columns.empty()) {
        for (size_t i = 0u; i < base_table.columns.size(); ++i) {
            if (base_table.columns[i].row_count == base_table.row_count &&
                (base_table.columns[i].IsStoreRef() || base_table.columns[i].data.Data() != nullptr ||
                 base_table.row_count == 0ULL)) {
                work_table.columns.push_back(ShareColumn(base_table.columns[i]));
                break;
            }
        }
    }

    TenzzaAggFusedExprInput fused_input;
    std::memset(&fused_input, 0, sizeof(fused_input));
    if (filter_prog.active) {
        fused_input.filter_prog_or_null = &filter_prog.program;
        fused_input.filter_cols_or_null =
            filter_prog.input_views.empty() ? nullptr : &filter_prog.input_views[0];
        fused_input.num_filter_cols = static_cast<uint32_t>(filter_prog.input_views.size());
    }
    if (any_inline_key && !key_prog_ptrs.empty()) {
        fused_input.key_progs_or_null = &key_prog_ptrs[0];
        fused_input.key_prog_cols_or_null = &key_prog_col_ptrs[0];
        fused_input.key_prog_num_cols_or_null = &key_prog_num_cols[0];
    }
    if (any_inline_agg && !agg_prog_ptrs.empty()) {
        fused_input.agg_progs_or_null = &agg_prog_ptrs[0];
        fused_input.agg_prog_cols_or_null = &agg_prog_col_ptrs[0];
        fused_input.agg_prog_num_cols_or_null = &agg_prog_num_cols[0];
    }

    GroupedAggExecOptions eff_opts;
    if (override_opts != nullptr) {
        eff_opts = *override_opts;
    }
    const uint64_t observed_rows =
        (base_table.has_filter_bitmask && base_table.has_filter_surviving_count &&
         base_table.filter_surviving_count <= base_table.row_count)
            ? base_table.filter_surviving_count
            : base_table.row_count;
    const bool is_breaker_base = IsPipelineBreakerBaseNode(base_node);
    if (eff_opts.estimated_ndv == 0ULL && num_keys > 0u) {
        if (is_breaker_base && observed_rows >= 262144ULL) {
            std::vector<const Expression *> kexprs;
            kexprs.reserve(num_keys);
            for (size_t k = 0u; k < num_keys; ++k) {
                kexprs.push_back(node.groups[k].get());
            }
            const ExecNode *ch =
                (!node.children.empty() && node.children[0]) ? node.children[0].get() : nullptr;
            eff_opts.estimated_ndv = EstimateKeyExprsNdv(state, ch, kexprs, observed_rows, 0ULL);
        } else {
            eff_opts.estimated_ndv = EstimateGroupedAggNdv(state, node, observed_rows);
        }
    }
    if (eff_opts.estimated_ndv > observed_rows) {
        eff_opts.estimated_ndv = observed_rows;
    }
    const bool use_f2_topk =
        can_f2_topk &&
        (base_table.row_count <= 2097152ULL ||
         (eff_opts.estimated_ndv > 0ULL && eff_opts.estimated_ndv <= 524288ULL));
    if (has_limit && !use_f2_topk && !can_a7_or_bitmask_only && !can_val_transform_direct) {
        return false;
    }

    GroupedAggExecOptions dispatch_opts = eff_opts;
    if (use_f2_topk) {
        // Dispatch single-pass register-fused F2 over all surviving rows, then apply tiny GPU
        // SortV2 Top-K / Slice over the compact output groups.
        dispatch_opts.has_limit = false;
        dispatch_opts.limit_k = 0ULL;
        dispatch_opts.offset_m = 0ULL;
        dispatch_opts.order_by_agg_idx = std::numeric_limits<uint32_t>::max();
    }

    const bool has_any_fused_prog = filter_prog.active || any_inline_key || any_inline_agg;
    const TenzzaAggFusedExprInput *fused_ptr = has_any_fused_prog ? &fused_input : nullptr;

    E5FusedSipDispatchOptions e5_opts;
    size_t matched_sip_idx = 0u;
    uint32_t matched_sip_wcol = 0u;
    const bool matched_sip =
        !has_limit && num_keys > 0u &&
        TryFindMatchingActiveSipBloom(state, node, base_node, use_store_scan,
                                      generic_base_col_indices, key_is_plain, plain_key_slots,
                                      base_types, &key_specs, &work_table, matched_sip_idx,
                                      matched_sip_wcol);
    if (matched_sip) {
        e5_opts.sip_bloom_or_null = state.active_sip_blooms[matched_sip_idx].bloom;
        e5_opts.sip_key_col_idx = matched_sip_wcol;
        e5_opts.sip_only_entry =
            !filter_prog.active && !any_inline_key && !any_inline_agg &&
            !any_deferred_compress_key && !any_val_transform_agg && !any_checked_i128_agg &&
            !prefer_e5_whole_stage;
    }
    e5_opts.prefer_e5_fused_api =
        has_any_fused_prog || any_checked_i128_agg || prefer_e5_whole_stage || matched_sip;

    std::vector<DeviceColumn> out_key_cols;
    std::vector<DeviceColumn> out_agg_cols;
    TenzzaAggResultDesc res_desc;
    std::memset(&res_desc, 0, sizeof(res_desc));

    const bool has_any_filter = filter_prog.active || base_table.has_filter_bitmask;
    bool sip_applied = false;
    bool agg_unsupported = false;
    bool ran_ok = false;
    try {
        ran_ok = RunFusedE5AggWithRetry(
            state, work_table, key_specs, agg_specs, out_agg_types, out_agg_dtypes,
            out_agg_vcaps, variant_hint, &dispatch_opts, fused_ptr,
            has_any_fused_prog ? &fused_key_types : nullptr,
            has_any_fused_prog ? &fused_key_dtypes : nullptr, e5_opts, out_key_cols,
            out_agg_cols, res_desc, &sip_applied, &agg_unsupported);
    } catch (const OutOfRangeException &) {
        if (num_keys > 0u && has_any_filter && (any_inline_key || any_inline_agg)) {
            return false;
        }
        throw;
    }
    if (!ran_ok || agg_unsupported) {
        return false;
    }
    if (matched_sip && sip_applied) {
        state.active_sip_blooms[matched_sip_idx].applied = true;
    }

    DeviceTable out;
    out.row_count = res_desc.out_num_groups;
    out.device_id = state.device_id;
    out.bindings = node.output_bindings;
    out.columns.reserve(num_keys + num_aggs);

    for (size_t k = 0u; k < out_key_cols.size(); ++k) {
        out.columns.push_back(std::move(out_key_cols[k]));
    }
    if (!synthetic_count) {
        for (size_t a = 0u; a < out_agg_cols.size(); ++a) {
            DeviceColumn col = std::move(out_agg_cols[a]);
            if (items[a].decimal_post_scale > 0u) {
                col = ScaleDecimalF64OnGpu(state, col, items[a].decimal_post_scale);
            }
            TenzzaDType target_dt = col.dtype;
            TryMapLogicalTypeToBridgeDType(items[a].return_type, target_dt);
            if (col.dtype != target_dt) {
                col = CastColumnOnGpu(state, col, items[a].return_type);
            } else {
                col.logical_type = items[a].return_type;
            }
            out.columns.push_back(std::move(col));
        }
    }

    // Complete F2-TopK (`ORDER BY agg ... LIMIT K` or unordered `LIMIT K`) on compact output groups.
    if (use_f2_topk) {
        if (out.row_count == 0ULL || eff_opts.offset_m >= out.row_count ||
            eff_opts.limit_k == 0ULL) {
            out = MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id);
        } else if (has_order_limit) {
            const uint64_t out_cap =
                std::min<uint64_t>(eff_opts.limit_k, out.row_count - eff_opts.offset_m);
            const size_t ord_col_idx = num_keys + static_cast<size_t>(eff_opts.order_by_agg_idx);
            DeviceTable key_tbl;
            key_tbl.row_count = out.row_count;
            key_tbl.device_id = state.device_id;
            key_tbl.columns.push_back(ShareColumn(out.columns[ord_col_idx]));

            TenzzaSortKeySpec ks;
            std::memset(&ks, 0, sizeof(ks));
            ks.col_idx = 0u;
            ks.order_flags = TENZZA_ORDER_NULLS_LAST |
                             (eff_opts.order_desc ? TENZZA_ORDER_DESC : TENZZA_ORDER_ASC);
            std::vector<TenzzaColumnView> kviews;
            const TenzzaTableDesc kdesc = BuildSortOrKeyTableDescFlexSafe(key_tbl, state.device_id, kviews);

            TenzzaSortPlanDesc splan;
            std::memset(&splan, 0, sizeof(splan));
            splan.num_keys = 1u;
            splan.stable_tiebreak = 1u;
            splan.has_limit = 1u;
            splan.limit_k = out_cap;
            splan.offset_m = eff_opts.offset_m;
            splan.keys = &ks;

            DeviceBuffer d_top_ids(out_cap * sizeof(uint32_t), state.device_id);
            uint64_t top_cnt = 0ULL;
            DispatchSortMultiKey(kdesc, splan, d_top_ids.As<uint32_t>(), &top_cnt,
                                   state.device_id);
            state.RecordKernelLaunch(1ULL);
            if (top_cnt == 0ULL) {
                out = MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                               state.device_id);
            } else {
                out = GatherTable(out, d_top_ids.As<int32_t>(), top_cnt, false, state.device_id);
                out.bindings = node.output_bindings;
            }
        } else {
            out = SliceTable(out, eff_opts.offset_m, eff_opts.limit_k, state.device_id);
        }
    }

    // Apply any deferred bijective integral compression strictly to the compact final group keys.
    if (any_deferred_compress_key) {
        for (size_t k = 0u; k < num_keys && k < out.columns.size(); ++k) {
            if (!deferred_compress_progs[k].active) {
                continue;
            }
            if (out.row_count == 0ULL) {
                out.columns[k] = AllocateDeviceColumn(node.output_types[k],
                                                      deferred_compress_progs[k].out_dtype, 0ULL,
                                                      0ULL, true, state.device_id);
            } else {
                std::vector<const DeviceColumn *> single_in(1u, &out.columns[k]);
                out.columns[k] = RunCompiledProgramOnGpu(state, deferred_compress_progs[k].program,
                                                         single_in, node.output_types[k]);
            }
        }
    }

    if (captured_work_out != nullptr) {
        captured_work_out->valid = false;
    }
    out_table = std::move(out);
    return true;
}

} // namespace ops_detail

} // namespace tenzza
} // namespace duckdb
