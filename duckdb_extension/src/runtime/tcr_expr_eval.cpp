// SPDX-License-Identifier: Apache-2.0
// Zero-LibTorch GPU expression evaluator (E1..E4 + S1..S5) over libtqex_rocm_fast.so.
// Evaluates DuckDB bound expression DAGs on GPU TcrDeviceTable inputs, preserving
// exact DuckDB 1.3.0 DECIMAL rescaling, 3-valued NULL semantics, checked integer/decimal
// overflow, and mandatory non-binary VARCHAR collation fail-closed guards.
// Strict -std=c++11.

#include "runtime/tcr_expr_eval.hpp"
#include "runtime/tcr_expr_eval_ext.hpp"
#include "runtime/tcr_chunked_varchar_ops.hpp"

#include "planner/fragment_tpch_ops.hpp"

#include "duckdb/common/allocator.hpp"
#include "duckdb/common/exception.hpp"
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
#include <cstring>
#include <limits>
#include <unordered_map>

namespace duckdb {
namespace tqex {

// ============================================================================
// TcrExecRuntimeState Methods
// ============================================================================

void TcrExecRuntimeState::RecordVariant(const std::string &variant_id,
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
}

void TcrExecRuntimeState::RecordKernelLaunch(uint64_t count) {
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

namespace {

const StringExprEngineApiTable &RequireStringExprApi() {
    const StringExprEngineApiTable &api = GetStringExprEngineApi();
    if (!api.library_loaded || api.expr_eval_vm == nullptr ||
        api.expr_eval_microtile == nullptr || api.string_tcr_flat_eval == nullptr) {
        throw NotImplementedException(
            "Zero-LibTorch GPU expr/string engine symbols unavailable in libtqex_rocm_fast.so");
    }
    return api;
}

void SetInstr(TqexExprInstr &ins, uint8_t opcode, uint8_t dst, uint8_t s0, uint8_t s1, uint8_t s2,
              uint8_t rtype, uint8_t flags = 0u, uint8_t aux_u8 = 0u, int64_t imm_i64 = 0LL,
              uint64_t imm_u64 = 0ULL) {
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

bool Pow10Int64(uint8_t exp, int64_t &out_val) {
    if (exp > 18u) {
        return false;
    }
    int64_t p = 1LL;
    for (uint8_t i = 0; i < exp; ++i) {
        p *= 10LL;
    }
    out_val = p;
    return true;
}

bool Pow10Hugeint(uint8_t exp, hugeint_t &out_val) {
    if (exp > 38u) {
        return false;
    }
    hugeint_t p(1);
    for (uint8_t i = 0; i < exp; ++i) {
        p *= hugeint_t(10);
    }
    out_val = p;
    return true;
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

// Returns true iff `expr` contains any cast/op whose semantics diverge from the raw
// E3/E4 instruction lowered by ExprProgramLowerer (e.g., DECIMAL scale-changing cast,
// DATE<->TIMESTAMP cast, TRY_CAST, VARCHAR cast, SQLNULL, or SUBSTRING routed via S2).
bool RequiresRecursiveGpuEval(const Expression &expr) {
    if (expr.return_type.id() == LogicalTypeId::SQLNULL) {
        return true;
    }
    switch (expr.GetExpressionClass()) {
    case ExpressionClass::BOUND_CAST: {
        const BoundCastExpression &ce = expr.Cast<BoundCastExpression>();
        if (!ce.child) {
            return true;
        }
        const LogicalType &src = ce.child->return_type;
        const LogicalType &dst = ce.return_type;
        if (src.id() == LogicalTypeId::SQLNULL || dst.id() == LogicalTypeId::SQLNULL) {
            return true;
        }
        if (src.id() == LogicalTypeId::VARCHAR || dst.id() == LogicalTypeId::VARCHAR) {
            return true;
        }
        if (ce.try_cast) {
            // Pure numeric/bool and DATE<->TIMESTAMP TRY_CAST fuse directly into E3/E4
            // via TQEX_EOP_TRY_CAST (opcode 76).
            if (src.id() == LogicalTypeId::DECIMAL || dst.id() == LogicalTypeId::DECIMAL ||
                src.id() == LogicalTypeId::HUGEINT || dst.id() == LogicalTypeId::HUGEINT) {
                return true;
            }
            const bool src_date = (src.id() == LogicalTypeId::DATE);
            const bool dst_date = (dst.id() == LogicalTypeId::DATE);
            const bool src_ts = (src.id() == LogicalTypeId::TIMESTAMP);
            const bool dst_ts = (dst.id() == LogicalTypeId::TIMESTAMP);
            if (src_date || dst_date || src_ts || dst_ts) {
                if ((src_date && dst_ts) || (src_ts && dst_date) ||
                    (src_date && dst_date) || (src_ts && dst_ts)) {
                    return RequiresRecursiveGpuEval(*ce.child);
                }
                return true;
            }
            TqexTcrDType sdt = TQEX_TCR_I64, ddt = TQEX_TCR_I64;
            uint8_t sw = 0u, ss = 0u, dw = 0u, ds = 0u;
            if (ExprProgramLowerer::TryMapLogicalTypeToTcrDType(src, sdt, sw, ss) &&
                ExprProgramLowerer::TryMapLogicalTypeToTcrDType(dst, ddt, dw, ds) &&
                sdt != TQEX_TCR_I128 && ddt != TQEX_TCR_I128 &&
                sdt != TQEX_TCR_VARCHAR && ddt != TQEX_TCR_VARCHAR) {
                return RequiresRecursiveGpuEval(*ce.child);
            }
            return true;
        }
        const bool src_dec = (src.id() == LogicalTypeId::DECIMAL);
        const bool dst_dec = (dst.id() == LogicalTypeId::DECIMAL);
        if (src_dec || dst_dec) {
            if (!(src_dec && dst_dec && DecimalType::GetScale(src) == DecimalType::GetScale(dst))) {
                return true;
            }
        }
        const bool src_date = (src.id() == LogicalTypeId::DATE);
        const bool dst_date = (dst.id() == LogicalTypeId::DATE);
        const bool src_ts =
            (src.id() == LogicalTypeId::TIMESTAMP || src.id() == LogicalTypeId::TIMESTAMP_TZ ||
             src.id() == LogicalTypeId::TIMESTAMP_SEC || src.id() == LogicalTypeId::TIMESTAMP_MS ||
             src.id() == LogicalTypeId::TIMESTAMP_NS);
        const bool dst_ts =
            (dst.id() == LogicalTypeId::TIMESTAMP || dst.id() == LogicalTypeId::TIMESTAMP_TZ ||
             dst.id() == LogicalTypeId::TIMESTAMP_SEC || dst.id() == LogicalTypeId::TIMESTAMP_MS ||
             dst.id() == LogicalTypeId::TIMESTAMP_NS);
        if (src_date != dst_date || src_ts != dst_ts) {
            if (src.id() == LogicalTypeId::TIMESTAMP && dst.id() == LogicalTypeId::DATE) {
                return RequiresRecursiveGpuEval(*ce.child);
            }
            return true;
        }
        return RequiresRecursiveGpuEval(*ce.child);
    }
    case ExpressionClass::BOUND_FUNCTION: {
        const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
        const std::string lname = StringUtil::Lower(fn.function.name);
        if (lname == "substring" || lname == "substr" || lname == "left" || lname == "right" ||
            lname == "lower" || lname == "lcase" || lname == "upper" || lname == "ucase" ||
            lname == "trim" || lname == "btrim" || lname == "ltrim" || lname == "rtrim" ||
            lname == "strpos" || lname == "instr" || lname == "position" ||
            lname == "strftime" || lname == "concat" || lname == "||" || lname == "concat_ws" ||
            lname == "replace" || lname == "split_part" ||
            lname == "regexp_matches" || lname == "regexp_full_match" ||
            lname == "regexp_extract" ||
            lname == "__internal_compress_string_utinyint" ||
            lname == "__internal_compress_string_usmallint" ||
            lname == "__internal_compress_string_uinteger" ||
            lname == "__internal_compress_string_ubigint") {
            return true;
        }
        if ((lname == "date_trunc" || lname == "datetrunc") && fn.children.size() == 2 &&
            fn.return_type.id() == LogicalTypeId::TIMESTAMP && fn.children[0]) {
            bool u_null = false;
            std::string unit;
            if (TryExtractConstString(*fn.children[0], u_null, unit) && !u_null) {
                const std::string lu = StringUtil::Lower(unit);
                if (lu == "day" || lu == "days") {
                    return true;
                }
            }
        }
        if (fn.return_type.id() == LogicalTypeId::DECIMAL && lname == "/") {
            return true;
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
            TqexTcrDType ldt = TQEX_TCR_I64, rdt = TQEX_TCR_I64;
            uint8_t lw = 0u, ls = 0u, rw = 0u, rs = 0u;
            if (!ExprProgramLowerer::TryMapLogicalTypeToTcrDType(cmp.left->return_type, ldt, lw,
                                                                 ls) ||
                !ExprProgramLowerer::TryMapLogicalTypeToTcrDType(cmp.right->return_type, rdt, rw,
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
            // Allow small non-VARCHAR IN / NOT IN (<= 8 RHS items of matching TCR dtype)
            // to lower into a single fused E3/E4 program via ExprProgramLowerer.
            bool can_fuse_in = (op.children.size() >= 2 && op.children.size() <= 9 &&
                                op.children[0] &&
                                op.children[0]->return_type.id() != LogicalTypeId::VARCHAR &&
                                op.children[0]->return_type.id() != LogicalTypeId::SQLNULL);
            TqexTcrDType lhs_dt = TQEX_TCR_I64;
            uint8_t lw = 0u, ls = 0u;
            if (can_fuse_in) {
                can_fuse_in = ExprProgramLowerer::TryMapLogicalTypeToTcrDType(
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
                TqexTcrDType rdt = TQEX_TCR_I64;
                uint8_t rw = 0u, rs = 0u;
                if (!ExprProgramLowerer::TryMapLogicalTypeToTcrDType(rt, rdt, rw, rs) ||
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
        // Route VARCHAR CASE through recursive evaluator so store-ref VARCHAR branches
        // use selective gather (avoiding >4 GiB full-column unpack) and inline string literals.
        if (ce.return_type.id() == LogicalTypeId::VARCHAR) {
            return true;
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

// Evaluates a single extracted string operation on a GPU VARCHAR column via S2 (TCR Flat).
TcrDeviceColumn EvaluateStringOpOnGpu(TcrExecRuntimeState &state, const LoweredStringOp &op,
                                      const TcrDeviceColumn &src_col) {
    if (op.like_desc.collation_is_non_binary != 0u || op.slice_desc.collation_is_non_binary != 0u) {
        throw NotImplementedException("NON_BINARY_COLLATION in string operation");
    }
    if (src_col.dtype != TQEX_TCR_VARCHAR) {
        throw InternalException("EvaluateStringOpOnGpu requires VARCHAR input column");
    }
    const StringExprEngineApiTable &api = RequireStringExprApi();

    LogicalType out_ltype = LogicalType::BOOLEAN;
    TqexTcrDType out_dtype = TQEX_TCR_BOOL;
    if (op.op_kind == TQEX_STR_OP_STRLEN_BYTES || op.op_kind == TQEX_STR_OP_LENGTH_UTF8) {
        out_ltype = LogicalType::BIGINT;
        out_dtype = TQEX_TCR_I64;
    } else if (op.op_kind == TQEX_STR_OP_SUBSTRING_UTF8 ||
               op.op_kind == TQEX_STR_OP_HOST_EXTRACT) {
        out_ltype = LogicalType::VARCHAR;
        out_dtype = TQEX_TCR_VARCHAR;
    }

    if (src_col.row_count == 0ULL) {
        return AllocateDeviceColumn(out_ltype, out_dtype, 0ULL, 0ULL, true, state.device_id);
    }

    TqexLikePatternDesc like_desc = op.BuildLikeDesc();
    if (op.op_kind == TQEX_STR_OP_NEQ) {
        // Native TQEX_STR_OP_NEQ already implements inequality; clearing negated avoids double-negation.
        like_desc.negated = 0u;
    }
    const TqexLikePatternDesc *pat_ptr = op.has_like_desc ? &like_desc : nullptr;
    const TqexStringSliceDesc *slice_ptr = op.has_slice_desc ? &op.slice_desc : nullptr;

    // S1 compressed string engine operates natively on both VARCHAR_NATIVE_REF and
    // VARCHAR_DICT_REF; materialize only when str.s2_tcr_flat is explicitly forced.
    const TcrDeviceColumn *eff_src = &src_col;
    TcrDeviceColumn flat_holder;
    const bool force_flat_str = (state.forced_variant == "str.s2_tcr_flat");
    if (force_flat_str && src_col.IsStoreRef()) {
        flat_holder = MaterializeStoreRefToFlatOnGpu(src_col, state.device_id);
        eff_src = &flat_holder;
    }

    const bool is_compressed_src =
        (eff_src->storage_kind == TQEX_TCR_STORAGE_VARCHAR_NATIVE_REF ||
         eff_src->storage_kind == TQEX_TCR_STORAGE_VARCHAR_DICT_REF);
    uint64_t varchar_cap = 0ULL;
    if (out_dtype == TQEX_TCR_VARCHAR) {
        if (is_compressed_src && eff_src->byte_count == 0ULL) {
            if (op.op_kind == TQEX_STR_OP_SUBSTRING_UTF8 && op.has_slice_desc &&
                op.slice_desc.slice_len >= 0LL) {
                const uint64_t per_row =
                    std::min<uint64_t>(256ULL, static_cast<uint64_t>(op.slice_desc.slice_len) * 4ULL);
                varchar_cap = std::max<uint64_t>(4096ULL, eff_src->row_count * per_row);
            } else {
                varchar_cap = std::max<uint64_t>(4096ULL, eff_src->row_count * 16ULL);
            }
            const uint64_t kMaxInitialGuess = 256ULL << 20;
            if (varchar_cap > kMaxInitialGuess) {
                varchar_cap = kMaxInitialGuess;
            }
        } else {
            varchar_cap = std::max<uint64_t>(16ULL, eff_src->byte_count);
        }
    }

    for (int attempt = 0; attempt < 4; ++attempt) {
        TcrDeviceColumn dst = AllocateDeviceColumn(out_ltype, out_dtype, eff_src->row_count,
                                                   varchar_cap, true, state.device_id);
        const TqexTcrColumnView src_view = eff_src->MakeView();
        TqexTcrColumnView dst_view = dst.MakeMutableView();
        const bool want_capture_v2 =
            (op.op_kind == TQEX_STR_OP_HOST_EXTRACT && op.has_capture_spec);
        int32_t rc = TQEX_STRING_ERR_UNSUPPORTED_OP;
        if (is_compressed_src) {
            if (want_capture_v2) {
                if (api.string_eval_compressed_v2 != nullptr) {
                    rc = api.string_eval_compressed_v2(
                        &src_view, static_cast<int32_t>(op.op_kind), pat_ptr, slice_ptr,
                        &op.capture_spec, &dst_view, state.device_id);
                } else {
                    throw NotImplementedException(
                        "tqex_string_eval_compressed_v2 unavailable for parameterized delimited capture");
                }
            } else if (api.string_eval_compressed != nullptr) {
                rc = api.string_eval_compressed(
                    &src_view, static_cast<int32_t>(op.op_kind), pat_ptr, slice_ptr,
                    &dst_view, state.device_id);
            } else {
                throw NotImplementedException(
                    "tqex_string_eval_compressed_v1 unavailable for compressed string op");
            }
        } else {
            if (want_capture_v2) {
                if (api.string_tcr_flat_eval_v2 != nullptr) {
                    rc = api.string_tcr_flat_eval_v2(
                        &src_view, static_cast<int32_t>(op.op_kind), pat_ptr, slice_ptr,
                        &op.capture_spec, &dst_view, state.device_id);
                } else {
                    throw NotImplementedException(
                        "tqex_string_tcr_flat_eval_v2 unavailable for parameterized delimited capture");
                }
            } else {
                rc = api.string_tcr_flat_eval(
                    &src_view, static_cast<int32_t>(op.op_kind), pat_ptr, slice_ptr, &dst_view,
                    state.device_id);
            }
        }
        if (rc == TQEX_STRING_ERR_BUFFER_TOO_SMALL && out_dtype == TQEX_TCR_VARCHAR) {
            const uint64_t kMaxFlatVarcharCap = 0xF0000000ULL;
            if (dst_view.byte_count > kMaxFlatVarcharCap) {
                throw TcrFlatVarcharOverflowException(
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
        if (rc != TQEX_STRING_OK) {
            MapStringEngineStatusToDuckDBException(rc, "EvaluateStringOpOnGpu");
        }
        dst.row_count = dst_view.row_count;
        dst.byte_count = dst_view.byte_count;
        dst.has_nulls = (dst_view.has_nulls != 0u);
        if (dst.dtype == TQEX_TCR_VARCHAR) {
            EnsureVarcharLengthsOnGpu(dst, state.device_id);
        }
        state.RecordVariant(is_compressed_src ? "str.s1_compressed" : "str.s2_tcr_flat",
                            is_compressed_src ? "filtered_string_contains_count"
                                              : "string_tcr_flat");
        state.RecordKernelLaunch(1ULL);
        return dst;
    }
    throw InternalException("EvaluateStringOpOnGpu failed after buffer resize");
}

// Extended S1/S2 string op codes matching native/include/tqex_string_engine_c_api.h (18..23).
const int32_t kStrOpLowerAscii = 18;
const int32_t kStrOpUpperAscii = 19;
const int32_t kStrOpTrimWs = 20;
const int32_t kStrOpLtrimWs = 21;
const int32_t kStrOpRtrimWs = 22;
const int32_t kStrOpStrpos = 23;

// Evaluates an extended S1/S2 string op (op codes 18..23) on a GPU VARCHAR column.
// Returns false ONLY on TQEX_STRING_ERR_UNSUPPORTED_OP (e.g., non-ASCII UTF-8 bytes detected
// by GPU ASCII fast path) so the caller can cleanly fall back to DuckDB scalar evaluation.
bool TryEvaluateExtendedStringOpOnGpu(TcrExecRuntimeState &state, int32_t op_code,
                                      const TcrDeviceColumn &src_col,
                                      const TqexLikePatternDesc *pat_ptr,
                                      const LogicalType &out_ltype, TqexTcrDType out_dtype,
                                      TcrDeviceColumn &out_col) {
    CheckNonBinaryCollationInTypeOrThrow(src_col.logical_type);
    CheckNonBinaryCollationInTypeOrThrow(out_ltype);
    if (pat_ptr != nullptr && pat_ptr->collation_is_non_binary != 0u) {
        throw NotImplementedException("NON_BINARY_COLLATION in string operation");
    }
    if (src_col.dtype != TQEX_TCR_VARCHAR) {
        throw InternalException("TryEvaluateExtendedStringOpOnGpu requires VARCHAR input column");
    }
    const StringExprEngineApiTable &api = RequireStringExprApi();

    if (src_col.row_count == 0ULL) {
        out_col = AllocateDeviceColumn(out_ltype, out_dtype, 0ULL, 0ULL, true, state.device_id);
        return true;
    }

    const TcrDeviceColumn *eff_src = &src_col;
    TcrDeviceColumn flat_holder;
    const bool force_flat_str = (state.forced_variant == "str.s2_tcr_flat");
    if (force_flat_str && src_col.IsStoreRef()) {
        flat_holder = MaterializeStoreRefToFlatOnGpu(src_col, state.device_id);
        eff_src = &flat_holder;
    }

    const bool is_compressed_src =
        (eff_src->storage_kind == TQEX_TCR_STORAGE_VARCHAR_NATIVE_REF ||
         eff_src->storage_kind == TQEX_TCR_STORAGE_VARCHAR_DICT_REF);
    uint64_t varchar_cap = 0ULL;
    if (out_dtype == TQEX_TCR_VARCHAR) {
        if (is_compressed_src && eff_src->byte_count == 0ULL) {
            varchar_cap = std::max<uint64_t>(4096ULL, eff_src->row_count * 16ULL);
            const uint64_t kMaxInitialGuess = 256ULL << 20;
            if (varchar_cap > kMaxInitialGuess) {
                varchar_cap = kMaxInitialGuess;
            }
        } else {
            varchar_cap = std::max<uint64_t>(16ULL, eff_src->byte_count);
        }
    }

    for (int attempt = 0; attempt < 4; ++attempt) {
        TcrDeviceColumn dst = AllocateDeviceColumn(out_ltype, out_dtype, eff_src->row_count,
                                                   varchar_cap, true, state.device_id);
        const TqexTcrColumnView src_view = eff_src->MakeView();
        TqexTcrColumnView dst_view = dst.MakeMutableView();
        int32_t rc = TQEX_STRING_ERR_UNSUPPORTED_OP;
        if (is_compressed_src) {
            if (api.string_eval_compressed != nullptr) {
                rc = api.string_eval_compressed(&src_view, op_code, pat_ptr, nullptr, &dst_view,
                                                state.device_id);
            } else {
                return false;
            }
        } else {
            rc = api.string_tcr_flat_eval(&src_view, op_code, pat_ptr, nullptr, &dst_view,
                                          state.device_id);
        }
        if (rc == TQEX_STRING_ERR_UNSUPPORTED_OP) {
            return false;
        }
        if (rc == TQEX_STRING_ERR_BUFFER_TOO_SMALL && out_dtype == TQEX_TCR_VARCHAR) {
            const uint64_t kMaxFlatVarcharCap = 0xF0000000ULL;
            if (dst_view.byte_count > kMaxFlatVarcharCap) {
                throw TcrFlatVarcharOverflowException(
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
        if (rc != TQEX_STRING_OK) {
            MapStringEngineStatusToDuckDBException(rc, "TryEvaluateExtendedStringOpOnGpu");
        }
        dst.row_count = dst_view.row_count;
        dst.byte_count = dst_view.byte_count;
        dst.has_nulls = (dst_view.has_nulls != 0u);
        if (dst.dtype == TQEX_TCR_VARCHAR) {
            EnsureVarcharLengthsOnGpu(dst, state.device_id);
        }
        state.RecordVariant(is_compressed_src ? "str.s1_compressed" : "str.s2_tcr_flat",
                            is_compressed_src ? "filtered_string_contains_count"
                                              : "string_tcr_flat");
        state.RecordKernelLaunch(1ULL);
        out_col = std::move(dst);
        return true;
    }
    return false;
}

// Evaluates a single non-GPU-lowerable leaf Expression node (whose children are already
// evaluated on GPU) using DuckDB's scalar ExpressionExecutor and uploads the result to GPU.
// Never loads or references libtqex_libtorch.so.
TcrDeviceColumn EvaluateLeafNodeViaDuckDB(TcrExecRuntimeState &state, const Expression &orig_expr,
                                          const std::vector<const TcrDeviceColumn *> &child_cols,
                                          const std::vector<LogicalType> &child_types) {
    const uint64_t total_rows = child_cols.empty() ? 0ULL : child_cols[0]->row_count;
    TqexTcrDType out_dtype = TQEX_TCR_I64;
    if (!TryMapLogicalTypeToBridgeDType(orig_expr.return_type, out_dtype)) {
        throw NotImplementedException("Unsupported expression return type: " +
                                      orig_expr.return_type.ToString());
    }
    if (total_rows == 0ULL) {
        return AllocateDeviceColumn(orig_expr.return_type, out_dtype, 0ULL, 0ULL, true,
                                    state.device_id);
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
    std::vector<TcrHostColumnSlab> slabs(child_cols.size());
    for (uint64_t slab_off = 0ULL; slab_off < total_rows; slab_off += slab_cap) {
        const uint64_t slab_rows = std::min<uint64_t>(slab_cap, total_rows - slab_off);
        if (!in_types.empty()) {
            for (size_t c = 0; c < child_cols.size(); ++c) {
                DownloadTcrColumnSlabToHost(*child_cols[c], slab_off, slab_rows, state.device_id,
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
            out_coll.Append(append_state, out_chunk);
        }
    }

    vector<ColumnBinding> single_binding;
    single_binding.push_back(ColumnBinding(0, 0));
    TcrDeviceTable uploaded = UploadCollectionToTcrTable(out_coll, single_binding, state.device_id);
    return std::move(uploaded.columns[0]);
}

// Evaluates a binary GPU VM op (e.g., AND, OR, EQUAL, ADD, etc.) over two GPU columns.
TcrDeviceColumn EvalBinaryVmOp(TcrExecRuntimeState &state, TqexExprOp op,
                               const TcrDeviceColumn &lhs, const TcrDeviceColumn &rhs,
                               const LogicalType &out_ltype, TqexTcrDType out_dtype,
                               uint8_t flags = 0u, uint8_t aux_u8 = 0u, uint64_t imm_u64 = 0ULL) {
    TqexExprProgramDesc prog;
    std::memset(&prog, 0, sizeof(prog));
    prog.num_instructions = 3;
    prog.output_reg = 2;
    prog.output_dtype = static_cast<uint8_t>(out_dtype);
    prog.num_inputs = 2;
    prog.max_live_regs = 3;
    if (lhs.dtype == TQEX_TCR_I128 || rhs.dtype == TQEX_TCR_I128 || out_dtype == TQEX_TCR_I128) {
        prog.flags |= TQEX_EXPR_PROG_FLAG_USES_INT128;
    }
    if (out_dtype == TQEX_TCR_VARCHAR) {
        prog.flags |= TQEX_EXPR_PROG_FLAG_PRODUCES_VARCHAR;
    }
    SetInstr(prog.instructions[0], TQEX_EOP_COLUMN, 0, 0, 0, 0, static_cast<uint8_t>(lhs.dtype));
    SetInstr(prog.instructions[1], TQEX_EOP_COLUMN, 1, 1, 0, 0, static_cast<uint8_t>(rhs.dtype));
    SetInstr(prog.instructions[2], static_cast<uint8_t>(op), 2, 0, 1, 0,
             static_cast<uint8_t>(out_dtype), flags, aux_u8, 0LL, imm_u64);

    std::vector<const TcrDeviceColumn *> ins;
    ins.push_back(&lhs);
    ins.push_back(&rhs);
    return RunCompiledProgramOnGpu(state, prog, ins, out_ltype);
}

TcrDeviceColumn EvalUnaryVmOp(TcrExecRuntimeState &state, TqexExprOp op,
                              const TcrDeviceColumn &src, const LogicalType &out_ltype,
                              TqexTcrDType out_dtype, uint8_t flags = 0u, uint8_t aux_u8 = 0u,
                              uint64_t imm_u64 = 0ULL) {
    TqexExprProgramDesc prog;
    std::memset(&prog, 0, sizeof(prog));
    prog.num_instructions = 2;
    prog.output_reg = 1;
    prog.output_dtype = static_cast<uint8_t>(out_dtype);
    prog.num_inputs = 1;
    prog.max_live_regs = 2;
    if (src.dtype == TQEX_TCR_I128 || out_dtype == TQEX_TCR_I128) {
        prog.flags |= TQEX_EXPR_PROG_FLAG_USES_INT128;
    }
    if (out_dtype == TQEX_TCR_VARCHAR) {
        prog.flags |= TQEX_EXPR_PROG_FLAG_PRODUCES_VARCHAR;
    }
    SetInstr(prog.instructions[0], TQEX_EOP_COLUMN, 0, 0, 0, 0, static_cast<uint8_t>(src.dtype));
    SetInstr(prog.instructions[1], static_cast<uint8_t>(op), 1, 0, 0, 0,
             static_cast<uint8_t>(out_dtype), flags, aux_u8, 0LL, imm_u64);

    std::vector<const TcrDeviceColumn *> ins;
    ins.push_back(&src);
    return RunCompiledProgramOnGpu(state, prog, ins, out_ltype);
}

TcrDeviceColumn EvalCaseWhenVmOp(TcrExecRuntimeState &state, const TcrDeviceColumn &cond_col,
                                 const TcrDeviceColumn &then_col, const TcrDeviceColumn &else_col,
                                 const LogicalType &out_ltype) {
    TqexExprProgramDesc prog;
    std::memset(&prog, 0, sizeof(prog));
    prog.num_instructions = 4;
    prog.output_reg = 3;
    prog.output_dtype = static_cast<uint8_t>(then_col.dtype);
    prog.num_inputs = 3;
    prog.max_live_regs = 4;
    if (then_col.dtype == TQEX_TCR_I128 || else_col.dtype == TQEX_TCR_I128) {
        prog.flags |= TQEX_EXPR_PROG_FLAG_USES_INT128;
    }
    if (then_col.dtype == TQEX_TCR_VARCHAR) {
        prog.flags |= TQEX_EXPR_PROG_FLAG_PRODUCES_VARCHAR;
    }
    SetInstr(prog.instructions[0], TQEX_EOP_COLUMN, 0, 0, 0, 0, TQEX_TCR_BOOL);
    SetInstr(prog.instructions[1], TQEX_EOP_COLUMN, 1, 1, 0, 0,
             static_cast<uint8_t>(then_col.dtype));
    SetInstr(prog.instructions[2], TQEX_EOP_COLUMN, 2, 2, 0, 0,
             static_cast<uint8_t>(else_col.dtype));
    SetInstr(prog.instructions[3], TQEX_EOP_CASE_WHEN, 3, 0, 1, 2,
             static_cast<uint8_t>(then_col.dtype));

    std::vector<const TcrDeviceColumn *> ins;
    ins.push_back(&cond_col);
    ins.push_back(&then_col);
    ins.push_back(&else_col);
    return RunCompiledProgramOnGpu(state, prog, ins, out_ltype);
}

TcrDeviceColumn EvalCaseWhenVarcharLitVmOp(TcrExecRuntimeState &state,
                                           const TcrDeviceColumn &cond_col,
                                           const TcrDeviceColumn *col_branch_or_null,
                                           bool lit_on_then, bool lit_is_null,
                                           const std::string &lit_str, bool other_is_lit,
                                           bool other_lit_is_null,
                                           const std::string &other_lit_str,
                                           const LogicalType &out_ltype) {
    TqexExprProgramDesc prog;
    std::memset(&prog, 0, sizeof(prog));
    prog.num_instructions = 4u;
    prog.output_reg = 3u;
    prog.output_dtype = TQEX_TCR_VARCHAR;
    prog.max_live_regs = 4u;
    prog.flags = TQEX_EXPR_PROG_FLAG_PRODUCES_VARCHAR;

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

    SetInstr(prog.instructions[0], TQEX_EOP_COLUMN, 0, 0, 0, 0, TQEX_TCR_BOOL);
    std::vector<const TcrDeviceColumn *> ins;
    ins.push_back(&cond_col);

    auto emit_lit_reg = [&](uint8_t reg, bool is_null, const std::string &s) {
        if (is_null) {
            SetInstr(prog.instructions[reg], TQEX_EOP_STRING_SLICE_LIT, reg, 0, 0, 0,
                     TQEX_TCR_VARCHAR, static_cast<uint8_t>(TQEX_EXPR_INSTR_FLAG_CONST_NULL));
        } else {
            uint8_t lidx = 0u;
            uint16_t loff = 0u;
            uint16_t llen = 0u;
            intern_lit(s, lidx, loff, llen);
            SetInstr(prog.instructions[reg], TQEX_EOP_STRING_SLICE_LIT, reg, lidx, 0, 0,
                     TQEX_TCR_VARCHAR, 0u, 0u, static_cast<int64_t>(loff),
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
        SetInstr(prog.instructions[2], TQEX_EOP_COLUMN, 2, 1, 0, 0, TQEX_TCR_VARCHAR);
        ins.push_back(col_branch_or_null);
    } else {
        SetInstr(prog.instructions[1], TQEX_EOP_COLUMN, 1, 1, 0, 0, TQEX_TCR_VARCHAR);
        ins.push_back(col_branch_or_null);
        emit_lit_reg(2u, lit_is_null, lit_str);
    }
    SetInstr(prog.instructions[3], TQEX_EOP_CASE_WHEN, 3, 0, 1, 2, TQEX_TCR_VARCHAR);
    prog.num_inputs = static_cast<uint8_t>(ins.size());
    return RunCompiledProgramOnGpu(state, prog, ins, out_ltype);
}

// Selectively gathers a store-ref VARCHAR column ONLY on rows where `cond_col` is valid & true
// (or valid & false/NULL when `invert_cond` is true) and, if `table` has a lazy filter bitmask,
// where `table.filter_bitmask` is set. Inactive rows get sentinel -1 (0 decoded bytes).
TcrDeviceColumn SelectiveGatherStoreRefVarcharForCase(TcrExecRuntimeState &state,
                                                      const TcrDeviceColumn &src_col,
                                                      const TcrDeviceColumn &cond_col,
                                                      bool invert_cond,
                                                      const TcrDeviceTable &table) {
    const uint64_t n = src_col.row_count;
    if (n == 0ULL || !src_col.IsStoreRef() || src_col.dtype != TQEX_TCR_VARCHAR) {
        return ShareTcrColumn(src_col);
    }
    TcrDeviceColumn arange_col;
    arange_col.logical_type = LogicalType::INTEGER;
    arange_col.dtype = TQEX_TCR_I32;
    arange_col.row_count = n;
    arange_col.device_id = state.device_id;
    arange_col.data = MakeArangeI32OnGpu(0LL, n, state.device_id);

    TcrDeviceColumn flat_cond =
        cond_col.IsStoreRef() ? MaterializeStoreRefToFlatOnGpu(cond_col, state.device_id)
                              : ShareTcrColumn(cond_col);

    // Build gather index array: row_id if active, else -1 sentinel.
    TqexExprProgramDesc idx_prog;
    std::memset(&idx_prog, 0, sizeof(idx_prog));
    idx_prog.output_dtype = TQEX_TCR_I32;
    SetInstr(idx_prog.instructions[0], TQEX_EOP_COLUMN, 0, 0, 0, 0, TQEX_TCR_I32);
    SetInstr(idx_prog.instructions[1], TQEX_EOP_COLUMN, 1, 1, 0, 0, TQEX_TCR_BOOL);
    SetInstr(idx_prog.instructions[2], TQEX_EOP_CONSTANT, 2, 0, 0, 0, TQEX_TCR_I32, 0u, 0u, -1LL);
    if (!invert_cond) {
        SetInstr(idx_prog.instructions[3], TQEX_EOP_CASE_WHEN, 3, 1, 0, 2, TQEX_TCR_I32);
    } else {
        // ELSE branch is taken when cond is FALSE or NULL -> CASE WHEN cond THEN -1 ELSE arange END.
        SetInstr(idx_prog.instructions[3], TQEX_EOP_CASE_WHEN, 3, 1, 2, 0, TQEX_TCR_I32);
    }

    std::vector<const TcrDeviceColumn *> idx_ins;
    idx_ins.push_back(&arange_col);
    idx_ins.push_back(&flat_cond);

    TcrDeviceColumn mask_holder;
    if (table.has_filter_bitmask && !table.filter_bitmask.Empty()) {
        // Expose filter_bitmask via valid_bits on a flat U8 view (borrowing flat_cond.data for
        // non-null data pointer; IS_NOT_NULL reads only valid_bits).
        mask_holder.logical_type = LogicalType::UTINYINT;
        mask_holder.dtype = TQEX_TCR_U8;
        mask_holder.row_count = n;
        mask_holder.has_nulls = true;
        mask_holder.device_id = state.device_id;
        mask_holder.data = flat_cond.data.Share();
        mask_holder.valid_bits = table.filter_bitmask.Share();
        idx_ins.push_back(&mask_holder);
        SetInstr(idx_prog.instructions[4], TQEX_EOP_COLUMN, 4, 2, 0, 0, TQEX_TCR_U8);
        SetInstr(idx_prog.instructions[5], TQEX_EOP_IS_NOT_NULL, 5, 4, 0, 0, TQEX_TCR_BOOL);
        SetInstr(idx_prog.instructions[6], TQEX_EOP_CASE_WHEN, 6, 5, 3, 2, TQEX_TCR_I32);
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

    TcrDeviceColumn gather_idx =
        RunCompiledProgramOnGpu(state, idx_prog, idx_ins, LogicalType::INTEGER);
    return GatherTcrColumn(src_col, gather_idx.data.As<int32_t>(), n, true, state.device_id);
}

bool ExecuteLoweredProgramOnGpu(TcrExecRuntimeState &state, const TcrDeviceTable &input,
                                const LoweredExprProgram &lowered,
                                const LogicalType &out_logical_type, TcrDeviceColumn &out_col) {
    // Resolve all lowered input columns to GPU TcrDeviceColumn pointers.
    std::vector<const TcrDeviceColumn *> input_ptrs;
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

    // Pre-evaluate every TQEX_EOP_STRING_PRED_REF via GPU S1/S2 and rewrite it to TQEX_EOP_COLUMN.
    TqexExprProgramDesc prog = lowered.program;
    std::vector<TcrDeviceColumn> str_results;
    std::unordered_map<uint8_t, uint8_t> str_pred_to_input_idx;
    str_results.reserve(lowered.string_ops.size());

    for (uint16_t pc = 0; pc < prog.num_instructions; ++pc) {
        TqexExprInstr &ins = prog.instructions[pc];
        if (ins.opcode != TQEX_EOP_STRING_PRED_REF) {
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
            TcrDeviceColumn sres =
                EvaluateStringOpOnGpu(state, sop, *input_ptrs[sop.input_col_index]);
            mapped_input = static_cast<uint8_t>(input_ptrs.size());
            str_results.push_back(std::move(sres));
            // Pointer stability: str_results was reserved to lowered.string_ops.size() above.
            input_ptrs.push_back(&str_results.back());
            str_pred_to_input_idx[pred_idx] = mapped_input;
        }
        ins.opcode = TQEX_EOP_COLUMN;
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
    if (prog.num_instructions == 1u && prog.instructions[0].opcode == TQEX_EOP_COLUMN &&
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
bool TryEvalViaExprProgramLowerer(TcrExecRuntimeState &state, const TcrDeviceTable &input,
                                  const Expression &expr, ExprLoweringSite site,
                                  TcrDeviceColumn &out_col) {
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
        if (lowered.fail_code == TQEX_EXPR_ERR_NON_BINARY_COLLATION) {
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

TcrDeviceColumn EvaluateExprRecursiveOnGpu(TcrExecRuntimeState &state, const TcrDeviceTable &input,
                                           const Expression &expr, ExprLoweringSite site);

TcrDeviceColumn EvaluateFunctionRecursiveOnGpu(TcrExecRuntimeState &state,
                                               const TcrDeviceTable &input,
                                               const BoundFunctionExpression &fn,
                                               ExprLoweringSite site) {
    const std::string lname = StringUtil::Lower(fn.function.name);

    // 1. GPU S1/S2 String operations (works on arbitrary computed child expressions!).
    if ((lname == "~~" || lname == "!~~" || lname == "~~*" || lname == "!~~*" ||
         lname == "prefix" || lname == "suffix" || lname == "contains") &&
        fn.children.size() == 2 && fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR) {
        bool rhs_null = false;
        std::string pat;
        if (TryExtractConstString(*fn.children[1], rhs_null, pat)) {
            if (rhs_null) {
                return MakeAllNullColumnOnGpu(LogicalType::BOOLEAN, input.row_count,
                                              state.device_id);
            }
            TcrDeviceColumn hay = EvaluateExprOnGpu(state, input, *fn.children[0], site);
            LoweredStringOp sop;
            if (lname == "~~" || lname == "!~~" || lname == "~~*" || lname == "!~~*") {
                const bool is_neg = (lname == "!~~" || lname == "!~~*");
                const bool is_ci = (lname == "~~*" || lname == "!~~*");
                int32_t pfail = 0;
                std::string perr;
                if (ExprProgramLowerer::ParseLikePattern(pat, is_neg, false, sop, pfail, perr,
                                                         is_ci)) {
                    return EvaluateStringOpOnGpu(state, sop, hay);
                }
            } else {
                sop.op_kind = (lname == "prefix")
                                  ? TQEX_STR_OP_PREFIX
                                  : ((lname == "suffix") ? TQEX_STR_OP_SUFFIX
                                                         : TQEX_STR_OP_CONTAINS);
                sop.has_like_desc = true;
                sop.pattern_storage.assign(pat.begin(), pat.end());
                sop.like_desc.num_segments = pat.empty() ? 0u : 1u;
                sop.like_desc.seg_offsets[0] = 0u;
                sop.like_desc.seg_lengths[0] = static_cast<uint32_t>(pat.size());
                sop.like_desc.anchored_start = (lname == "prefix") ? 1u : 0u;
                sop.like_desc.anchored_end = (lname == "suffix") ? 1u : 0u;
                sop.SyncPointers();
                return EvaluateStringOpOnGpu(state, sop, hay);
            }
        }
    }

    if ((lname == "like_escape" || lname == "not_like_escape" ||
         lname == "ilike_escape" || lname == "not_ilike_escape") &&
        fn.children.size() == 3 && fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR) {
        bool pat_null = false, esc_null = false;
        std::string pat, esc;
        if (TryExtractConstString(*fn.children[1], pat_null, pat) &&
            TryExtractConstString(*fn.children[2], esc_null, esc)) {
            if (pat_null || esc_null) {
                return MakeAllNullColumnOnGpu(LogicalType::BOOLEAN, input.row_count,
                                              state.device_id);
            }
            const bool no_active_escape =
                esc.empty() || (esc.size() == 1u && pat.find(esc[0]) == std::string::npos);
            if (no_active_escape) {
                TcrDeviceColumn hay = EvaluateExprOnGpu(state, input, *fn.children[0], site);
                const bool is_neg = (lname == "not_like_escape" || lname == "not_ilike_escape");
                const bool is_ci = (lname == "ilike_escape" || lname == "not_ilike_escape");
                LoweredStringOp sop;
                int32_t pfail = 0;
                std::string perr;
                if (ExprProgramLowerer::ParseLikePattern(pat, is_neg, false, sop, pfail, perr,
                                                         is_ci)) {
                    return EvaluateStringOpOnGpu(state, sop, hay);
                }
            }
        }
    }

    if ((lname == "strlen" || lname == "octet_length" || lname == "length" ||
         lname == "char_length" || lname == "character_length") &&
        fn.children.size() == 1 && fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR) {
        TcrDeviceColumn hay = EvaluateExprOnGpu(state, input, *fn.children[0], site);
        LoweredStringOp sop;
        sop.op_kind = (lname == "strlen" || lname == "octet_length") ? TQEX_STR_OP_STRLEN_BYTES
                                                                     : TQEX_STR_OP_LENGTH_UTF8;
        TcrDeviceColumn res = EvaluateStringOpOnGpu(state, sop, hay);
        res.logical_type = fn.return_type;
        return res;
    }

    if ((lname == "substring" || lname == "substr") &&
        (fn.children.size() == 2 || fn.children.size() == 3) &&
        fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR) {
        bool s_null = false;
        bool l_null = false;
        int64_t start_pos = 1LL;
        int64_t slice_len = -1LL;
        const bool ok_s = TryExtractConstInt64Value(*fn.children[1], s_null, start_pos);
        const bool ok_l = (fn.children.size() == 2) ||
                          TryExtractConstInt64Value(*fn.children[2], l_null, slice_len);
        if (ok_s && ok_l) {
            if (s_null || l_null) {
                return MakeAllNullColumnOnGpu(LogicalType::VARCHAR, input.row_count,
                                              state.device_id);
            }
            TcrDeviceColumn hay = EvaluateExprOnGpu(state, input, *fn.children[0], site);
            LoweredStringOp sop;
            sop.op_kind = TQEX_STR_OP_SUBSTRING_UTF8;
            sop.has_slice_desc = true;
            sop.slice_desc.start_pos = start_pos;
            sop.slice_desc.slice_len = (fn.children.size() == 2) ? -1LL : slice_len;
            sop.slice_desc.is_utf8 = 1u;
            sop.slice_desc.collation_is_non_binary = 0u;
            TcrDeviceColumn res = EvaluateStringOpOnGpu(state, sop, hay);
            res.logical_type = fn.return_type;
            return res;
        }
    }

    if ((lname == "left" || lname == "right") && fn.children.size() == 2 &&
        fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
        fn.return_type.id() == LogicalTypeId::VARCHAR) {
        CheckNonBinaryCollationInTypeOrThrow(fn.children[0]->return_type);
        CheckNonBinaryCollationInTypeOrThrow(fn.return_type);
        bool n_null = false;
        int64_t n_val = 0LL;
        if (TryExtractConstInt64Value(*fn.children[1], n_null, n_val)) {
            if (n_null) {
                return MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id);
            }
            TcrDeviceColumn hay = EvaluateExprOnGpu(state, input, *fn.children[0], site);
            TqexStringSliceDesc slice_desc;
            std::memset(&slice_desc, 0, sizeof(slice_desc));
            slice_desc.start_pos = 0LL;
            slice_desc.slice_len = n_val;
            slice_desc.is_utf8 = 1u;
            slice_desc.collation_is_non_binary = 0u;
            const int32_t op_code =
                (lname == "left") ? TQEX_STR_OP_LEFT_UTF8 : TQEX_STR_OP_RIGHT_UTF8;
            TcrDeviceColumn res;
            if (TryEvalExtendedStringTransformOnGpu(state, op_code, lname.c_str(), hay, nullptr,
                                                 &slice_desc, fn.return_type, res)) {
                res.logical_type = fn.return_type;
                return res;
            }
            TcrDeviceColumn n_col = EvaluateExprOnGpu(state, input, *fn.children[1], site);
            std::vector<const TcrDeviceColumn *> ptrs;
            ptrs.push_back(&hay);
            ptrs.push_back(&n_col);
            std::vector<LogicalType> types;
            types.push_back(fn.children[0]->return_type);
            types.push_back(fn.children[1]->return_type);
            return EvaluateLeafNodeViaDuckDB(state, fn, ptrs, types);
        }
    }

    if ((lname == "lower" || lname == "lcase" || lname == "upper" || lname == "ucase") &&
        fn.children.size() == 1 && fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
        fn.return_type.id() == LogicalTypeId::VARCHAR) {
        CheckNonBinaryCollationInTypeOrThrow(fn.children[0]->return_type);
        CheckNonBinaryCollationInTypeOrThrow(fn.return_type);
        TcrDeviceColumn hay = EvaluateExprOnGpu(state, input, *fn.children[0], site);
        const int32_t op_code = (lname == "lower" || lname == "lcase")
                                    ? TQEX_STR_OP_LOWER_UTF8_BMP
                                    : TQEX_STR_OP_UPPER_UTF8_BMP;
        TcrDeviceColumn res;
        if (TryEvalExtendedStringTransformOnGpu(state, op_code, lname.c_str(), hay, nullptr, nullptr,
                                             fn.return_type, res)) {
            res.logical_type = fn.return_type;
            return res;
        }
        std::vector<const TcrDeviceColumn *> ptrs(1u, &hay);
        std::vector<LogicalType> types(1u, fn.children[0]->return_type);
        return EvaluateLeafNodeViaDuckDB(state, fn, ptrs, types);
    }

    if ((lname == "trim" || lname == "btrim" || lname == "ltrim" || lname == "rtrim") &&
        fn.children.size() == 1 && fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
        fn.return_type.id() == LogicalTypeId::VARCHAR) {
        CheckNonBinaryCollationInTypeOrThrow(fn.children[0]->return_type);
        CheckNonBinaryCollationInTypeOrThrow(fn.return_type);
        TcrDeviceColumn hay = EvaluateExprOnGpu(state, input, *fn.children[0], site);
        const int32_t op_code = (lname == "trim" || lname == "btrim")
                                    ? kStrOpTrimWs
                                    : ((lname == "ltrim") ? kStrOpLtrimWs : kStrOpRtrimWs);
        TcrDeviceColumn res;
        if (TryEvaluateExtendedStringOpOnGpu(state, op_code, hay, nullptr, fn.return_type,
                                             TQEX_TCR_VARCHAR, res)) {
            res.logical_type = fn.return_type;
            return res;
        }
        std::vector<const TcrDeviceColumn *> ptrs(1u, &hay);
        std::vector<LogicalType> types(1u, fn.children[0]->return_type);
        return EvaluateLeafNodeViaDuckDB(state, fn, ptrs, types);
    }

    if ((lname == "trim" || lname == "btrim" || lname == "ltrim" || lname == "rtrim") &&
        fn.children.size() == 2 && fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
        fn.children[1]->return_type.id() == LogicalTypeId::VARCHAR &&
        fn.return_type.id() == LogicalTypeId::VARCHAR) {
        CheckNonBinaryCollationInTypeOrThrow(fn.children[0]->return_type);
        CheckNonBinaryCollationInTypeOrThrow(fn.children[1]->return_type);
        CheckNonBinaryCollationInTypeOrThrow(fn.return_type);
        bool c_null = false;
        std::string chars;
        if (TryExtractConstString(*fn.children[1], c_null, chars)) {
            if (c_null) {
                return MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id);
            }
            TcrDeviceColumn hay = EvaluateExprOnGpu(state, input, *fn.children[0], site);
            TqexLikePatternDesc pat_desc;
            std::memset(&pat_desc, 0, sizeof(pat_desc));
            pat_desc.pattern_bytes =
                chars.empty() ? nullptr : reinterpret_cast<const uint8_t *>(chars.data());
            pat_desc.total_pattern_bytes = static_cast<uint32_t>(chars.size());
            pat_desc.num_segments = chars.empty() ? 0u : 1u;
            pat_desc.seg_offsets[0] = 0u;
            pat_desc.seg_lengths[0] = static_cast<uint32_t>(chars.size());
            pat_desc.collation_is_non_binary = 0u;
            const int32_t op_code = (lname == "trim" || lname == "btrim")
                                        ? TQEX_STR_OP_TRIM_CHARS
                                        : ((lname == "ltrim") ? TQEX_STR_OP_LTRIM_CHARS
                                                              : TQEX_STR_OP_RTRIM_CHARS);
            TcrDeviceColumn res;
            if (TryEvalExtendedStringTransformOnGpu(state, op_code, lname.c_str(), hay, &pat_desc,
                                                 nullptr, fn.return_type, res)) {
                res.logical_type = fn.return_type;
                return res;
            }
            TcrDeviceColumn chars_col = EvaluateExprOnGpu(state, input, *fn.children[1], site);
            std::vector<const TcrDeviceColumn *> ptrs;
            ptrs.push_back(&hay);
            ptrs.push_back(&chars_col);
            std::vector<LogicalType> types;
            types.push_back(fn.children[0]->return_type);
            types.push_back(fn.children[1]->return_type);
            return EvaluateLeafNodeViaDuckDB(state, fn, ptrs, types);
        }
    }

    if (lname == "strftime" && fn.children.size() == 2) {
        TcrDeviceColumn res;
        if (TryEvalStrftimeOnGpu(state, input, fn, site, res)) {
            return res;
        }
    }

    if (lname == "concat" || lname == "||" || lname == "concat_ws") {
        TcrDeviceColumn res;
        if (TryEvalStringConcatOnGpu(state, input, fn, site, res)) {
            return res;
        }
    }

    if (lname == "replace" && fn.children.size() == 3) {
        TcrDeviceColumn res;
        if (TryEvalStringReplaceOnGpu(state, input, fn, site, res)) {
            return res;
        }
    }

    if (lname == "split_part" && fn.children.size() == 3) {
        TcrDeviceColumn res;
        if (TryEvalSplitPartFuncOnGpu(state, input, fn, site, res)) {
            return res;
        }
    }

    if (lname == "regexp_matches" || lname == "regexp_full_match" || lname == "regexp_extract") {
        TcrDeviceColumn res;
        if (TryEvalStringRegexpOnGpu(state, input, fn, site, res)) {
            return res;
        }
    }

    if ((lname == "strpos" || lname == "instr" || lname == "position") &&
        fn.children.size() == 2 && fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
        fn.children[1]->return_type.id() == LogicalTypeId::VARCHAR) {
        CheckNonBinaryCollationInTypeOrThrow(fn.children[0]->return_type);
        CheckNonBinaryCollationInTypeOrThrow(fn.children[1]->return_type);
        bool rhs_null = false;
        std::string needle;
        if (TryExtractConstString(*fn.children[1], rhs_null, needle)) {
            if (rhs_null) {
                return MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id);
            }
            TcrDeviceColumn hay = EvaluateExprOnGpu(state, input, *fn.children[0], site);
            TqexLikePatternDesc pat_desc;
            std::memset(&pat_desc, 0, sizeof(pat_desc));
            pat_desc.pattern_bytes =
                needle.empty() ? nullptr : reinterpret_cast<const uint8_t *>(needle.data());
            pat_desc.total_pattern_bytes = static_cast<uint32_t>(needle.size());
            pat_desc.num_segments = needle.empty() ? 0u : 1u;
            pat_desc.seg_offsets[0] = 0u;
            pat_desc.seg_lengths[0] = static_cast<uint32_t>(needle.size());
            pat_desc.collation_is_non_binary = 0u;
            TcrDeviceColumn res;
            if (TryEvaluateExtendedStringOpOnGpu(state, kStrOpStrpos, hay, &pat_desc,
                                                 LogicalType::BIGINT, TQEX_TCR_I64, res)) {
                if (fn.return_type != LogicalType::BIGINT) {
                    res = CastColumnOnGpu(state, res, fn.return_type);
                } else {
                    res.logical_type = fn.return_type;
                }
                return res;
            }
            TcrDeviceColumn ndl_col = EvaluateExprOnGpu(state, input, *fn.children[1], site);
            std::vector<const TcrDeviceColumn *> ptrs;
            ptrs.push_back(&hay);
            ptrs.push_back(&ndl_col);
            std::vector<LogicalType> types;
            types.push_back(fn.children[0]->return_type);
            types.push_back(fn.children[1]->return_type);
            return EvaluateLeafNodeViaDuckDB(state, fn, ptrs, types);
        }
    }

    if (lname == "regexp_replace" && fn.children.size() == 3 &&
        fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
        fn.return_type.id() == LogicalTypeId::VARCHAR) {
        const std::string in_coll = StringType::GetCollation(fn.children[0]->return_type);
        if (!in_coll.empty()) {
            throw NotImplementedException("NON_BINARY_COLLATION: " + in_coll);
        }
        const std::string out_coll = StringType::GetCollation(fn.return_type);
        if (!out_coll.empty()) {
            throw NotImplementedException("NON_BINARY_COLLATION: " + out_coll);
        }
        bool p_null = false;
        bool r_null = false;
        std::string pat;
        std::string rep;
        TqexDelimitedCaptureSpec cap_spec;
        if (TryExtractConstString(*fn.children[1], p_null, pat) &&
            TryExtractConstString(*fn.children[2], r_null, rep) && !p_null && !r_null &&
            ParseAnchoredDelimitedCapture(pat, rep, cap_spec)) {
            TcrDeviceColumn hay = EvaluateExprOnGpu(state, input, *fn.children[0], site);
            LoweredStringOp sop;
            sop.op_kind = TQEX_STR_OP_HOST_EXTRACT;
            sop.has_capture_spec = true;
            sop.capture_spec = cap_spec;
            TcrDeviceColumn res = EvaluateStringOpOnGpu(state, sop, hay);
            res.logical_type = fn.return_type;
            return res;
        }
    }

    // 1b. Native GPU __internal_compress_string_{utinyint,usmallint,uinteger,ubigint} directly
    // over FLAT, VARCHAR_NATIVE_REF, or VARCHAR_DICT_REF inputs (zero unpack, zero D2H).
    if (fn.children.size() == 1u && fn.children[0] &&
        fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR) {
        TqexTcrDType comp_dst_dt = TQEX_TCR_U8;
        bool is_compress_str = false;
        if (lname == "__internal_compress_string_utinyint" &&
            fn.return_type.id() == LogicalTypeId::UTINYINT) {
            comp_dst_dt = TQEX_TCR_U8;
            is_compress_str = true;
        } else if (lname == "__internal_compress_string_usmallint" &&
                   fn.return_type.id() == LogicalTypeId::USMALLINT) {
            comp_dst_dt = TQEX_TCR_U16;
            is_compress_str = true;
        } else if (lname == "__internal_compress_string_uinteger" &&
                   fn.return_type.id() == LogicalTypeId::UINTEGER) {
            comp_dst_dt = TQEX_TCR_U32;
            is_compress_str = true;
        } else if (lname == "__internal_compress_string_ubigint" &&
                   fn.return_type.id() == LogicalTypeId::UBIGINT) {
            comp_dst_dt = TQEX_TCR_U64;
            is_compress_str = true;
        }
        if (is_compress_str) {
            const std::string in_coll = StringType::GetCollation(fn.children[0]->return_type);
            if (!in_coll.empty()) {
                throw NotImplementedException("NON_BINARY_COLLATION: " + in_coll);
            }
            TcrDeviceColumn src = EvaluateExprOnGpu(state, input, *fn.children[0], site);
            TcrDeviceColumn compressed;
            if (TryCompressStringColumnOnGpu(src, fn.return_type, comp_dst_dt, state.device_id,
                                             compressed)) {
                state.RecordVariant("tcr.compress_string", "compress_string");
                state.RecordKernelLaunch(1ULL);
                return compressed;
            }
            std::vector<const TcrDeviceColumn *> ptrs;
            ptrs.push_back(&src);
            std::vector<LogicalType> types;
            types.push_back(fn.children[0]->return_type);
            return EvaluateLeafNodeViaDuckDB(state, fn, ptrs, types);
        }
    }

    // 2. Generalized Temporal EXTRACT / DATE_PART / DATE_TRUNC (opcodes 18..20, 39..54) on GPU.
    {
        bool matched_extract = false;
        TqexExprOp extract_op = TQEX_EOP_EXTRACT_YEAR;
        const Expression *extract_arg = nullptr;
        if (fn.children.size() == 1) {
            if (lname == "year") { matched_extract = true; extract_op = TQEX_EOP_EXTRACT_YEAR; }
            else if (lname == "quarter") { matched_extract = true; extract_op = TQEX_EOP_EXTRACT_QUARTER; }
            else if (lname == "month") { matched_extract = true; extract_op = TQEX_EOP_EXTRACT_MONTH; }
            else if (lname == "day" || lname == "dayofmonth") { matched_extract = true; extract_op = TQEX_EOP_EXTRACT_DAY; }
            else if (lname == "hour") { matched_extract = true; extract_op = TQEX_EOP_EXTRACT_HOUR; }
            else if (lname == "minute") { matched_extract = true; extract_op = TQEX_EOP_EXTRACT_MINUTE; }
            else if (lname == "second") { matched_extract = true; extract_op = TQEX_EOP_EXTRACT_SECOND; }
            else if (lname == "dow" || lname == "dayofweek") { matched_extract = true; extract_op = TQEX_EOP_EXTRACT_DOW; }
            else if (lname == "doy" || lname == "dayofyear") { matched_extract = true; extract_op = TQEX_EOP_EXTRACT_DOY; }
            else if (lname == "week") { matched_extract = true; extract_op = TQEX_EOP_EXTRACT_WEEK; }
            else if (lname == "epoch") { matched_extract = true; extract_op = TQEX_EOP_EXTRACT_EPOCH; }
            if (matched_extract) {
                extract_arg = fn.children[0].get();
            }
        } else if ((lname == "date_part" || lname == "extract") && fn.children.size() == 2) {
            bool u_null = false;
            std::string unit;
            if (TryExtractConstString(*fn.children[0], u_null, unit) && !u_null) {
                const std::string lu = StringUtil::Lower(unit);
                if (lu == "year" || lu == "years") { matched_extract = true; extract_op = TQEX_EOP_EXTRACT_YEAR; }
                else if (lu == "quarter" || lu == "quarters") { matched_extract = true; extract_op = TQEX_EOP_EXTRACT_QUARTER; }
                else if (lu == "month" || lu == "months") { matched_extract = true; extract_op = TQEX_EOP_EXTRACT_MONTH; }
                else if (lu == "day" || lu == "days" || lu == "dayofmonth") { matched_extract = true; extract_op = TQEX_EOP_EXTRACT_DAY; }
                else if (lu == "hour" || lu == "hours") { matched_extract = true; extract_op = TQEX_EOP_EXTRACT_HOUR; }
                else if (lu == "minute" || lu == "minutes") { matched_extract = true; extract_op = TQEX_EOP_EXTRACT_MINUTE; }
                else if (lu == "second" || lu == "seconds") { matched_extract = true; extract_op = TQEX_EOP_EXTRACT_SECOND; }
                else if (lu == "dow" || lu == "dayofweek") { matched_extract = true; extract_op = TQEX_EOP_EXTRACT_DOW; }
                else if (lu == "doy" || lu == "dayofyear") { matched_extract = true; extract_op = TQEX_EOP_EXTRACT_DOY; }
                else if (lu == "week" || lu == "weeks") { matched_extract = true; extract_op = TQEX_EOP_EXTRACT_WEEK; }
                else if (lu == "epoch") { matched_extract = true; extract_op = TQEX_EOP_EXTRACT_EPOCH; }
                if (matched_extract) {
                    extract_arg = fn.children[1].get();
                }
            }
        }
        if (matched_extract && extract_arg != nullptr) {
            const LogicalTypeId cid = extract_arg->return_type.id();
            const LogicalTypeId rid = fn.return_type.id();
            const bool src_ok = (cid == LogicalTypeId::DATE || cid == LogicalTypeId::TIMESTAMP ||
                                 cid == LogicalTypeId::TIMESTAMP_TZ);
            const bool dst_ok = (extract_op == TQEX_EOP_EXTRACT_EPOCH)
                                    ? (rid == LogicalTypeId::DOUBLE || rid == LogicalTypeId::FLOAT)
                                    : (rid == LogicalTypeId::BIGINT || rid == LogicalTypeId::INTEGER);
            if (src_ok && dst_ok) {
                TcrDeviceColumn child = EvaluateExprOnGpu(state, input, *extract_arg, site);
                TqexTcrDType out_dt = TQEX_TCR_I64;
                TryMapLogicalTypeToBridgeDType(fn.return_type, out_dt);
                return EvalUnaryVmOp(state, extract_op, child, fn.return_type, out_dt, 0u,
                                     static_cast<uint8_t>(child.dtype));
            }
        }
    }
    if ((lname == "date_trunc" || lname == "datetrunc") && fn.children.size() == 2) {
        bool u_null = false;
        std::string unit;
        if (TryExtractConstString(*fn.children[0], u_null, unit) && !u_null) {
            const std::string lu = StringUtil::Lower(unit);
            const LogicalTypeId cid = fn.children[1]->return_type.id();
            const LogicalTypeId rid = fn.return_type.id();
            if (cid == LogicalTypeId::TIMESTAMP || cid == LogicalTypeId::DATE) {
                TqexExprOp trunc_op = TQEX_EOP_DATE_TRUNC_MINUTE;
                TqexTcrDType expected_dt = (rid == LogicalTypeId::DATE) ? TQEX_TCR_I32 : TQEX_TCR_I64;
                bool matched_trunc = false;
                if ((lu == "second" || lu == "seconds") && rid == LogicalTypeId::TIMESTAMP) {
                    trunc_op = TQEX_EOP_DATE_TRUNC_SECOND;
                    matched_trunc = true;
                } else if ((lu == "minute" || lu == "minutes") && rid == LogicalTypeId::TIMESTAMP) {
                    trunc_op = TQEX_EOP_DATE_TRUNC_MINUTE;
                    matched_trunc = true;
                } else if ((lu == "hour" || lu == "hours") && rid == LogicalTypeId::TIMESTAMP) {
                    trunc_op = TQEX_EOP_DATE_TRUNC_HOUR;
                    matched_trunc = true;
                } else if ((lu == "day" || lu == "days") && rid == LogicalTypeId::DATE) {
                    trunc_op = TQEX_EOP_DATE_TRUNC_DAY;
                    matched_trunc = true;
                } else if ((lu == "day" || lu == "days") && cid == LogicalTypeId::TIMESTAMP &&
                           rid == LogicalTypeId::TIMESTAMP) {
                    // DuckDB DATE_TRUNC('day', TIMESTAMP) -> TIMESTAMP (micros at 00:00:00),
                    // preserving +/-infinity sentinels (INT64_MAX, -INT64_MAX, INT64_MIN).
                    TcrDeviceColumn child = EvaluateExprOnGpu(state, input, *fn.children[1], site);
                    TcrDeviceColumn days_i32 =
                        EvalUnaryVmOp(state, TQEX_EOP_DATE_TRUNC_DAY, child, LogicalType::DATE,
                                      TQEX_TCR_I32, 0u, static_cast<uint8_t>(child.dtype));
                    TqexExprProgramDesc ts_prog;
                    std::memset(&ts_prog, 0, sizeof(ts_prog));
                    ts_prog.num_instructions = 11u;
                    ts_prog.output_reg = 10u;
                    ts_prog.output_dtype = TQEX_TCR_I64;
                    ts_prog.num_inputs = 2u;
                    ts_prog.max_live_regs = 11u;
                    SetInstr(ts_prog.instructions[0], TQEX_EOP_COLUMN, 0, 0, 0, 0, TQEX_TCR_I64);
                    SetInstr(ts_prog.instructions[1], TQEX_EOP_COLUMN, 1, 1, 0, 0, TQEX_TCR_I32);
                    SetInstr(ts_prog.instructions[2], TQEX_EOP_CAST, 2, 1, 0, 0, TQEX_TCR_I64);
                    SetInstr(ts_prog.instructions[3], TQEX_EOP_CONSTANT, 3, 0, 0, 0, TQEX_TCR_I64,
                             0u, 0u, 86400000000LL);
                    SetInstr(ts_prog.instructions[4], TQEX_EOP_MULTIPLY, 4, 2, 3, 0, TQEX_TCR_I64);
                    SetInstr(ts_prog.instructions[5], TQEX_EOP_CONSTANT, 5, 0, 0, 0, TQEX_TCR_I64,
                             0u, 0u, std::numeric_limits<int64_t>::max());
                    SetInstr(ts_prog.instructions[6], TQEX_EOP_CONSTANT, 6, 0, 0, 0, TQEX_TCR_I64,
                             0u, 0u, -std::numeric_limits<int64_t>::max());
                    SetInstr(ts_prog.instructions[7], TQEX_EOP_EQUAL, 7, 0, 5, 0, TQEX_TCR_BOOL);
                    SetInstr(ts_prog.instructions[8], TQEX_EOP_LESS_THAN_OR_EQUAL, 8, 0, 6, 0,
                             TQEX_TCR_BOOL);
                    SetInstr(ts_prog.instructions[9], TQEX_EOP_OR, 9, 7, 8, 0, TQEX_TCR_BOOL);
                    SetInstr(ts_prog.instructions[10], TQEX_EOP_CASE_WHEN, 10, 9, 0, 4,
                             TQEX_TCR_I64);
                    std::vector<const TcrDeviceColumn *> ts_ins;
                    ts_ins.push_back(&child);
                    ts_ins.push_back(&days_i32);
                    return RunCompiledProgramOnGpu(state, ts_prog, ts_ins, fn.return_type);
                } else if ((lu == "week" || lu == "weeks") &&
                           (rid == LogicalTypeId::DATE || rid == LogicalTypeId::TIMESTAMP)) {
                    trunc_op = TQEX_EOP_DATE_TRUNC_WEEK;
                    matched_trunc = true;
                } else if ((lu == "month" || lu == "months") &&
                           (rid == LogicalTypeId::DATE || rid == LogicalTypeId::TIMESTAMP)) {
                    trunc_op = TQEX_EOP_DATE_TRUNC_MONTH;
                    matched_trunc = true;
                } else if ((lu == "quarter" || lu == "quarters") &&
                           (rid == LogicalTypeId::DATE || rid == LogicalTypeId::TIMESTAMP)) {
                    trunc_op = TQEX_EOP_DATE_TRUNC_QUARTER;
                    matched_trunc = true;
                } else if ((lu == "year" || lu == "years") &&
                           (rid == LogicalTypeId::DATE || rid == LogicalTypeId::TIMESTAMP)) {
                    trunc_op = TQEX_EOP_DATE_TRUNC_YEAR;
                    matched_trunc = true;
                }
                if (matched_trunc) {
                    TcrDeviceColumn child = EvaluateExprOnGpu(state, input, *fn.children[1], site);
                    return EvalUnaryVmOp(state, trunc_op, child, fn.return_type, expected_dt, 0u,
                                         static_cast<uint8_t>(child.dtype));
                }
            }
        }
    }

    // 2b. Extended temporal (epoch_ms, make_date, DATE/TIMESTAMP +/- const INTERVAL) and
    // DECIMAL round/trunc when a child expression forced recursive GPU evaluation.
    if (lname == "epoch_ms" && fn.children.size() == 1 && fn.children[0] &&
        fn.return_type.id() == LogicalTypeId::TIMESTAMP) {
        TcrDeviceColumn child = EvaluateExprOnGpu(state, input, *fn.children[0], site);
        if (child.dtype >= TQEX_TCR_I8 && child.dtype <= TQEX_TCR_U64) {
            return EvalUnaryVmOp(state, TQEX_EOP_EPOCH_MS, child, fn.return_type, TQEX_TCR_I64,
                                 TQEX_EXPR_INSTR_FLAG_CHECKED_OVERFLOW);
        }
    }
    if (lname == "make_date" && fn.children.size() == 3 && fn.children[0] && fn.children[1] &&
        fn.children[2] && fn.return_type.id() == LogicalTypeId::DATE) {
        TcrDeviceColumn y = EvaluateExprOnGpu(state, input, *fn.children[0], site);
        TcrDeviceColumn m = EvaluateExprOnGpu(state, input, *fn.children[1], site);
        TcrDeviceColumn d = EvaluateExprOnGpu(state, input, *fn.children[2], site);
        if (y.dtype >= TQEX_TCR_I8 && y.dtype <= TQEX_TCR_U64 &&
            m.dtype >= TQEX_TCR_I8 && m.dtype <= TQEX_TCR_U64 &&
            d.dtype >= TQEX_TCR_I8 && d.dtype <= TQEX_TCR_U64) {
            TqexExprProgramDesc md_prog;
            std::memset(&md_prog, 0, sizeof(md_prog));
            md_prog.num_instructions = 4u;
            md_prog.output_reg = 3u;
            md_prog.output_dtype = TQEX_TCR_I32;
            md_prog.num_inputs = 3u;
            md_prog.max_live_regs = 4u;
            SetInstr(md_prog.instructions[0], TQEX_EOP_COLUMN, 0, 0, 0, 0,
                     static_cast<uint8_t>(y.dtype));
            SetInstr(md_prog.instructions[1], TQEX_EOP_COLUMN, 1, 1, 0, 0,
                     static_cast<uint8_t>(m.dtype));
            SetInstr(md_prog.instructions[2], TQEX_EOP_COLUMN, 2, 2, 0, 0,
                     static_cast<uint8_t>(d.dtype));
            SetInstr(md_prog.instructions[3], TQEX_EOP_MAKE_DATE, 3, 0, 1, 2, TQEX_TCR_I32,
                     TQEX_EXPR_INSTR_FLAG_CHECKED_OVERFLOW);
            std::vector<const TcrDeviceColumn *> ins;
            ins.push_back(&y);
            ins.push_back(&m);
            ins.push_back(&d);
            return RunCompiledProgramOnGpu(state, md_prog, ins, fn.return_type);
        }
    }
    if ((lname == "+" || lname == "-") && fn.children.size() == 2 && fn.children[0] &&
        fn.children[1] &&
        (fn.return_type.id() == LogicalTypeId::DATE ||
         fn.return_type.id() == LogicalTypeId::TIMESTAMP)) {
        const LogicalTypeId l_id = fn.children[0]->return_type.id();
        const LogicalTypeId r_id = fn.children[1]->return_type.id();
        const Expression *t_expr = nullptr;
        const Expression *iv_expr = nullptr;
        if ((l_id == LogicalTypeId::DATE || l_id == LogicalTypeId::TIMESTAMP) &&
            r_id == LogicalTypeId::INTERVAL) {
            t_expr = fn.children[0].get();
            iv_expr = fn.children[1].get();
        } else if (lname == "+" && l_id == LogicalTypeId::INTERVAL &&
                   (r_id == LogicalTypeId::DATE || r_id == LogicalTypeId::TIMESTAMP)) {
            t_expr = fn.children[1].get();
            iv_expr = fn.children[0].get();
        }
        if (t_expr != nullptr && iv_expr != nullptr && IsSupportedConstantIntervalExpr(*iv_expr)) {
            Value iv_val;
            if (ExpressionExecutor::TryEvaluateScalar(state.exec_ctx.client, *iv_expr, iv_val)) {
                if (iv_val.IsNull()) {
                    return MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id);
                }
                const interval_t iv = IntervalValue::Get(iv_val);
                TcrDeviceColumn tcol = EvaluateExprOnGpu(state, input, *t_expr, site);
                const TqexTcrDType out_tdt =
                    (fn.return_type.id() == LogicalTypeId::DATE) ? TQEX_TCR_I32 : TQEX_TCR_I64;
                const TqexExprOp aop = (lname == "+") ? TQEX_EOP_ADD : TQEX_EOP_SUBTRACT;
                const int64_t eff_months = (lname == "+") ? static_cast<int64_t>(iv.months)
                                                          : -static_cast<int64_t>(iv.months);
                if (eff_months != 0LL) {
                    TqexExprProgramDesc mp;
                    std::memset(&mp, 0, sizeof(mp));
                    mp.num_instructions = 2u;
                    mp.output_reg = 1u;
                    mp.output_dtype = static_cast<uint8_t>(out_tdt);
                    mp.num_inputs = 1u;
                    mp.max_live_regs = 2u;
                    SetInstr(mp.instructions[0], TQEX_EOP_COLUMN, 0, 0, 0, 0,
                             static_cast<uint8_t>(tcol.dtype));
                    SetInstr(mp.instructions[1], TQEX_EOP_ADD_MONTHS_INTERVAL, 1, 0, 0xFFu, 0,
                             static_cast<uint8_t>(out_tdt), TQEX_EXPR_INSTR_FLAG_CHECKED_OVERFLOW,
                             0u, eff_months, 0ULL);
                    std::vector<const TcrDeviceColumn *> ins(1u, &tcol);
                    tcol = RunCompiledProgramOnGpu(state, mp, ins, fn.return_type);
                } else if (tcol.dtype != out_tdt) {
                    tcol = CastColumnOnGpu(state, tcol, fn.return_type);
                }
                if (out_tdt == TQEX_TCR_I32 && iv.days != 0) {
                    TcrDeviceColumn dcol = MakeConstantColumnOnGpu(
                        Value::INTEGER(iv.days), LogicalType::INTEGER, tcol.row_count,
                        state.device_id);
                    tcol = EvalBinaryVmOp(state, aop, tcol, dcol, fn.return_type, TQEX_TCR_I32,
                                          TQEX_EXPR_INSTR_FLAG_CHECKED_OVERFLOW);
                } else if (out_tdt == TQEX_TCR_I64 && (iv.days != 0 || iv.micros != 0LL)) {
                    const int64_t total_us =
                        static_cast<int64_t>(iv.days) * Interval::MICROS_PER_DAY + iv.micros;
                    TcrDeviceColumn us_col = MakeConstantColumnOnGpu(
                        Value::BIGINT(total_us), LogicalType::BIGINT, tcol.row_count,
                        state.device_id);
                    tcol = EvalBinaryVmOp(state, aop, tcol, us_col, fn.return_type, TQEX_TCR_I64,
                                          TQEX_EXPR_INSTR_FLAG_CHECKED_OVERFLOW);
                }
                tcol.logical_type = fn.return_type;
                return tcol;
            }
        }
    }
    if ((lname == "round" || lname == "trunc") &&
        (fn.children.size() == 1 || fn.children.size() == 2) && fn.children[0] &&
        fn.children[0]->return_type.id() == LogicalTypeId::DECIMAL &&
        fn.return_type.id() == LogicalTypeId::DECIMAL) {
        TcrDeviceColumn src_dec = EvaluateExprOnGpu(state, input, *fn.children[0], site);
        TqexTcrDType out_dec_dt = TQEX_TCR_I64;
        if (TryMapLogicalTypeToBridgeDType(fn.return_type, out_dec_dt) &&
            src_dec.dtype == out_dec_dt) {
            const uint8_t in_s = DecimalType::GetScale(fn.children[0]->return_type);
            const uint8_t out_w = DecimalType::GetWidth(fn.return_type);
            const uint8_t out_s = DecimalType::GetScale(fn.return_type);
            const uint64_t scale_imm =
                static_cast<uint64_t>(in_s) | (static_cast<uint64_t>(out_s + 1u) << 32u);
            const TqexExprOp rop =
                (lname == "round") ? TQEX_EOP_DECIMAL_ROUND : TQEX_EOP_DECIMAL_TRUNC;
            bool d_null = false;
            int64_t d_val = 0LL;
            const bool const_digits =
                (fn.children.size() == 1) ||
                (fn.children[1] && TryExtractConstInt64Value(*fn.children[1], d_null, d_val));
            if (const_digits) {
                if (d_null) {
                    return MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id);
                }
                TqexExprProgramDesc rp;
                std::memset(&rp, 0, sizeof(rp));
                rp.num_instructions = 2u;
                rp.output_reg = 1u;
                rp.output_dtype = static_cast<uint8_t>(out_dec_dt);
                rp.num_inputs = 1u;
                rp.max_live_regs = 2u;
                if (out_dec_dt == TQEX_TCR_I128) {
                    rp.flags |= TQEX_EXPR_PROG_FLAG_USES_INT128;
                }
                SetInstr(rp.instructions[0], TQEX_EOP_COLUMN, 0, 0, 0, 0,
                         static_cast<uint8_t>(src_dec.dtype));
                SetInstr(rp.instructions[1], static_cast<uint8_t>(rop), 1, 0, 0xFFu, 0,
                         static_cast<uint8_t>(out_dec_dt), TQEX_EXPR_INSTR_FLAG_CHECKED_OVERFLOW,
                         out_w, d_val, scale_imm);
                std::vector<const TcrDeviceColumn *> ins(1u, &src_dec);
                return RunCompiledProgramOnGpu(state, rp, ins, fn.return_type);
            }
        }
    }

    // 3. Unary arithmetic (-, abs) on GPU.
    TqexTcrDType out_dt = TQEX_TCR_I64;
    const bool out_dt_ok = TryMapLogicalTypeToBridgeDType(fn.return_type, out_dt);
    if (out_dt_ok && fn.children.size() == 1 && (lname == "-" || lname == "abs")) {
        TcrDeviceColumn child = EvaluateExprOnGpu(state, input, *fn.children[0], site);
        if (child.dtype == out_dt) {
            const uint8_t fl = IsSignedIntOrDecimalType(fn.return_type)
                                   ? static_cast<uint8_t>(TQEX_EXPR_INSTR_FLAG_CHECKED_OVERFLOW)
                                   : 0u;
            const uint8_t dw = (fn.return_type.id() == LogicalTypeId::DECIMAL)
                                   ? DecimalType::GetWidth(fn.return_type)
                                   : 0u;
            const uint64_t ds = (fn.return_type.id() == LogicalTypeId::DECIMAL)
                                    ? static_cast<uint64_t>(DecimalType::GetScale(fn.return_type))
                                    : 0ULL;
            return EvalUnaryVmOp(state, (lname == "-") ? TQEX_EOP_NEG : TQEX_EOP_ABS, child,
                                 fn.return_type, out_dt, fl, dw, ds);
        }
    }

    // 4. Binary arithmetic (+, -, *, /, //, %, mod) on GPU.
    if (out_dt_ok && fn.children.size() == 2) {
        const bool is_dec = (fn.return_type.id() == LogicalTypeId::DECIMAL);
        const bool is_num_op =
            (lname == "+" || lname == "-" || lname == "*" ||
             (!is_dec && (lname == "/" || lname == "//" || lname == "%" || lname == "mod")));
        if (is_num_op) {
            TcrDeviceColumn l = EvaluateExprOnGpu(state, input, *fn.children[0], site);
            TcrDeviceColumn r = EvaluateExprOnGpu(state, input, *fn.children[1], site);
            if (is_dec) {
                const uint8_t dw = DecimalType::GetWidth(fn.return_type);
                const uint8_t ds = DecimalType::GetScale(fn.return_type);
                const bool i128 = (dw > 18u);
                TqexExprOp op = i128 ? TQEX_EOP_DECIMAL128_ADD : TQEX_EOP_DECIMAL_ADD;
                if (lname == "-") {
                    op = i128 ? TQEX_EOP_DECIMAL128_SUB : TQEX_EOP_DECIMAL_SUBTRACT;
                } else if (lname == "*") {
                    op = i128 ? TQEX_EOP_DECIMAL128_MUL : TQEX_EOP_DECIMAL_MULTIPLY;
                }
                if ((i128 && (l.dtype == TQEX_TCR_I64 || l.dtype == TQEX_TCR_I128) &&
                     (r.dtype == TQEX_TCR_I64 || r.dtype == TQEX_TCR_I128)) ||
                    (!i128 && l.dtype == TQEX_TCR_I64 && r.dtype == TQEX_TCR_I64)) {
                    return EvalBinaryVmOp(state, op, l, r, fn.return_type, out_dt,
                                          TQEX_EXPR_INSTR_FLAG_CHECKED_OVERFLOW, dw,
                                          static_cast<uint64_t>(ds));
                }
            } else if (l.dtype == out_dt && r.dtype == out_dt && out_dt != TQEX_TCR_VARCHAR &&
                       (out_dt != TQEX_TCR_I128 || lname == "+" || lname == "-" || lname == "*")) {
                TqexExprOp op = TQEX_EOP_ADD;
                bool checked = false;
                if (lname == "+") {
                    op = TQEX_EOP_ADD;
                    checked = IsAnyIntOrDecimalType(fn.return_type);
                } else if (lname == "-") {
                    op = TQEX_EOP_SUBTRACT;
                    checked = IsAnyIntOrDecimalType(fn.return_type);
                } else if (lname == "*") {
                    op = TQEX_EOP_MULTIPLY;
                    checked = IsAnyIntOrDecimalType(fn.return_type);
                } else if (lname == "/") {
                    op = TQEX_EOP_DIVIDE;
                } else if (lname == "//") {
                    op = TQEX_EOP_INT_DIV;
                    checked = IsSignedIntOrDecimalType(fn.return_type);
                } else {
                    op = TQEX_EOP_MOD;
                }
                return EvalBinaryVmOp(
                    state, op, l, r, fn.return_type, out_dt,
                    checked ? static_cast<uint8_t>(TQEX_EXPR_INSTR_FLAG_CHECKED_OVERFLOW) : 0u);
            }
        }
    }

    // 5. General leaf scalar function fallback: evaluate children on GPU, then evaluate leaf node.
    std::vector<TcrDeviceColumn> child_storage;
    std::vector<const TcrDeviceColumn *> child_ptrs;
    std::vector<LogicalType> child_types;
    child_storage.reserve(fn.children.size());
    child_ptrs.reserve(fn.children.size());
    child_types.reserve(fn.children.size());
    for (size_t i = 0; i < fn.children.size(); ++i) {
        child_storage.push_back(EvaluateExprOnGpu(state, input, *fn.children[i], site));
        child_types.push_back(fn.children[i]->return_type);
    }
    for (size_t i = 0; i < child_storage.size(); ++i) {
        child_ptrs.push_back(&child_storage[i]);
    }
    return EvaluateLeafNodeViaDuckDB(state, fn, child_ptrs, child_types);
}

TcrDeviceColumn EvaluateExprRecursiveOnGpu(TcrExecRuntimeState &state, const TcrDeviceTable &input,
                                           const Expression &expr, ExprLoweringSite site) {
    switch (expr.GetExpressionClass()) {
    case ExpressionClass::BOUND_COLUMN_REF: {
        const BoundColumnRefExpression &cr = expr.Cast<BoundColumnRefExpression>();
        idx_t col_idx = 0;
        if (!input.FindColumnByBinding(cr.binding, col_idx)) {
            throw InternalException("BoundColumnRefExpression binding not found in table");
        }
        TcrDeviceColumn res = ShareTcrColumn(input.columns[col_idx]);
        res.logical_type = expr.return_type;
        return res;
    }
    case ExpressionClass::BOUND_REF: {
        const BoundReferenceExpression &br = expr.Cast<BoundReferenceExpression>();
        if (br.index >= input.columns.size()) {
            throw InternalException("BoundReferenceExpression index out of range");
        }
        TcrDeviceColumn res = ShareTcrColumn(input.columns[br.index]);
        res.logical_type = expr.return_type;
        return res;
    }
    case ExpressionClass::BOUND_CONSTANT: {
        const BoundConstantExpression &ce = expr.Cast<BoundConstantExpression>();
        return MakeConstantColumnOnGpu(ce.value, ce.return_type, input.row_count, state.device_id);
    }
    case ExpressionClass::BOUND_CAST: {
        const BoundCastExpression &ce = expr.Cast<BoundCastExpression>();
        TcrDeviceColumn child = EvaluateExprOnGpu(state, input, *ce.child, site);
        if (ce.try_cast) {
            if (ce.child->return_type.id() == LogicalTypeId::VARCHAR) {
                TcrDeviceColumn try_res;
                if (TryEvalTryCastVarcharOnGpu(state, child, ce.return_type, try_res)) {
                    return try_res;
                }
            } else {
                const LogicalType &src_t = ce.child->return_type;
                const LogicalType &dst_t = ce.return_type;
                const bool s_date = (src_t.id() == LogicalTypeId::DATE);
                const bool d_date = (dst_t.id() == LogicalTypeId::DATE);
                const bool s_ts = (src_t.id() == LogicalTypeId::TIMESTAMP);
                const bool d_ts = (dst_t.id() == LogicalTypeId::TIMESTAMP);
                if ((s_date && d_date) || (s_ts && d_ts)) {
                    TcrDeviceColumn same = ShareTcrColumn(child);
                    same.logical_type = dst_t;
                    return same;
                }
                if (s_date && d_ts) {
                    return EvalUnaryVmOp(state, TQEX_EOP_TRY_CAST, child, dst_t, TQEX_TCR_I64, 0u,
                                         1u);
                }
                if (s_ts && d_date) {
                    return EvalUnaryVmOp(state, TQEX_EOP_TRY_CAST, child, dst_t, TQEX_TCR_I32, 0u,
                                         2u);
                }
                TqexTcrDType dst_dt = TQEX_TCR_I64;
                uint8_t dw = 0u, ds = 0u;
                if (src_t.id() != LogicalTypeId::DECIMAL && dst_t.id() != LogicalTypeId::DECIMAL &&
                    src_t.id() != LogicalTypeId::HUGEINT && dst_t.id() != LogicalTypeId::HUGEINT &&
                    src_t.id() != LogicalTypeId::SQLNULL && dst_t.id() != LogicalTypeId::SQLNULL &&
                    !s_date && !d_date && !s_ts && !d_ts &&
                    ExprProgramLowerer::TryMapLogicalTypeToTcrDType(dst_t, dst_dt, dw, ds) &&
                    child.dtype != TQEX_TCR_I128 && dst_dt != TQEX_TCR_I128 &&
                    dst_dt != TQEX_TCR_VARCHAR) {
                    return EvalUnaryVmOp(state, TQEX_EOP_TRY_CAST, child, dst_t, dst_dt, 0u, 0u);
                }
            }
            std::vector<const TcrDeviceColumn *> ptrs;
            ptrs.push_back(&child);
            std::vector<LogicalType> types;
            types.push_back(ce.child->return_type);
            return EvaluateLeafNodeViaDuckDB(state, ce, ptrs, types);
        }
        return CastColumnOnGpu(state, child, ce.return_type);
    }
    case ExpressionClass::BOUND_CONJUNCTION: {
        const BoundConjunctionExpression &conj = expr.Cast<BoundConjunctionExpression>();
        const TqexExprOp op = (conj.GetExpressionType() == ExpressionType::CONJUNCTION_AND)
                                  ? TQEX_EOP_AND
                                  : TQEX_EOP_OR;
        if (conj.children.empty()) {
            return MakeConstantColumnOnGpu(
                Value::BOOLEAN(op == TQEX_EOP_AND), LogicalType::BOOLEAN, input.row_count,
                state.device_id);
        }
        TcrDeviceColumn acc = EvaluateExprOnGpu(state, input, *conj.children[0], site);
        for (size_t i = 1; i < conj.children.size(); ++i) {
            TcrDeviceColumn rhs = EvaluateExprOnGpu(state, input, *conj.children[i], site);
            acc = EvalBinaryVmOp(state, op, acc, rhs, LogicalType::BOOLEAN, TQEX_TCR_BOOL);
        }
        return acc;
    }
    case ExpressionClass::BOUND_OPERATOR: {
        const BoundOperatorExpression &op = expr.Cast<BoundOperatorExpression>();
        const ExpressionType et = op.GetExpressionType();
        if (et == ExpressionType::OPERATOR_NOT && op.children.size() == 1) {
            TcrDeviceColumn c = EvaluateExprOnGpu(state, input, *op.children[0], site);
            return EvalUnaryVmOp(state, TQEX_EOP_NOT, c, LogicalType::BOOLEAN, TQEX_TCR_BOOL);
        }
        if ((et == ExpressionType::OPERATOR_IS_NULL ||
             et == ExpressionType::OPERATOR_IS_NOT_NULL) &&
            op.children.size() == 1) {
            TcrDeviceColumn c = EvaluateExprOnGpu(state, input, *op.children[0], site);
            // Avoid unpacking multi-GB compressed VARCHAR store-refs just to inspect validity bits:
            // S1 STRLEN_BYTES preserves exact per-row NULLness directly on compressed storage.
            if (c.IsStoreRef() && c.dtype == TQEX_TCR_VARCHAR) {
                LoweredStringOp sop;
                sop.op_kind = TQEX_STR_OP_STRLEN_BYTES;
                c = EvaluateStringOpOnGpu(state, sop, c);
            }
            return EvalUnaryVmOp(
                state,
                (et == ExpressionType::OPERATOR_IS_NULL) ? TQEX_EOP_IS_NULL : TQEX_EOP_IS_NOT_NULL,
                c, LogicalType::BOOLEAN, TQEX_TCR_BOOL);
        }
        if (et == ExpressionType::OPERATOR_COALESCE && !op.children.empty()) {
            TcrDeviceColumn sp_res;
            if (TryEvalSplitPartCoalesceOnGpu(state, input, op, site, sp_res)) {
                return sp_res;
            }
            TcrDeviceColumn acc = EvaluateExprOnGpu(state, input, *op.children[0], site);
            if (acc.logical_type != op.return_type) {
                acc = CastColumnOnGpu(state, acc, op.return_type);
            }
            for (size_t i = 1; i < op.children.size(); ++i) {
                TcrDeviceColumn next = EvaluateExprOnGpu(state, input, *op.children[i], site);
                if (next.logical_type != op.return_type) {
                    next = CastColumnOnGpu(state, next, op.return_type);
                }
                acc = EvalBinaryVmOp(state, TQEX_EOP_COALESCE, acc, next, op.return_type, acc.dtype);
            }
            return acc;
        }
        if ((et == ExpressionType::COMPARE_IN || et == ExpressionType::COMPARE_NOT_IN) &&
            op.children.size() >= 1) {
            TcrDeviceColumn in_res;
            if (TryEvalInListOnGpu(state, input, op, site, in_res)) {
                return in_res;
            }
            if (op.children.size() < 2) {
                return MakeConstantColumnOnGpu(
                    Value::BOOLEAN(et == ExpressionType::COMPARE_NOT_IN), LogicalType::BOOLEAN,
                    input.row_count, state.device_id);
            }
            const bool is_not_in = (et == ExpressionType::COMPARE_NOT_IN);
            const TqexExprOp cmp_op = is_not_in ? TQEX_EOP_NOT_EQUAL : TQEX_EOP_EQUAL;
            const TqexExprOp fold_op = is_not_in ? TQEX_EOP_AND : TQEX_EOP_OR;
            TcrDeviceColumn lhs = EvaluateExprOnGpu(state, input, *op.children[0], site);
            TcrDeviceColumn rhs0 = EvaluateExprOnGpu(state, input, *op.children[1], site);
            if (rhs0.dtype != lhs.dtype) {
                rhs0 = CastColumnOnGpu(state, rhs0, lhs.logical_type);
            }
            TcrDeviceColumn acc =
                EvalBinaryVmOp(state, cmp_op, lhs, rhs0, LogicalType::BOOLEAN, TQEX_TCR_BOOL);
            for (size_t i = 2; i < op.children.size(); ++i) {
                TcrDeviceColumn rhsi = EvaluateExprOnGpu(state, input, *op.children[i], site);
                if (rhsi.dtype != lhs.dtype) {
                    rhsi = CastColumnOnGpu(state, rhsi, lhs.logical_type);
                }
                TcrDeviceColumn term =
                    EvalBinaryVmOp(state, cmp_op, lhs, rhsi, LogicalType::BOOLEAN, TQEX_TCR_BOOL);
                acc = EvalBinaryVmOp(state, fold_op, acc, term, LogicalType::BOOLEAN, TQEX_TCR_BOOL);
            }
            return acc;
        }
        throw NotImplementedException("Unsupported BoundOperatorExpression: " + op.ToString());
    }
    case ExpressionClass::BOUND_COMPARISON: {
        const BoundComparisonExpression &cmp = expr.Cast<BoundComparisonExpression>();
        TcrDeviceColumn l = EvaluateExprOnGpu(state, input, *cmp.left, site);
        TcrDeviceColumn r = EvaluateExprOnGpu(state, input, *cmp.right, site);
        if (l.logical_type.id() == LogicalTypeId::SQLNULL ||
            r.logical_type.id() == LogicalTypeId::SQLNULL) {
            if (cmp.GetExpressionType() == ExpressionType::COMPARE_NOT_DISTINCT_FROM ||
                cmp.GetExpressionType() == ExpressionType::COMPARE_DISTINCT_FROM) {
                TcrDeviceColumn ln =
                    EvalUnaryVmOp(state, TQEX_EOP_IS_NULL, l, LogicalType::BOOLEAN, TQEX_TCR_BOOL);
                TcrDeviceColumn rn =
                    EvalUnaryVmOp(state, TQEX_EOP_IS_NULL, r, LogicalType::BOOLEAN, TQEX_TCR_BOOL);
                TcrDeviceColumn both =
                    EvalBinaryVmOp(state, TQEX_EOP_AND, ln, rn, LogicalType::BOOLEAN, TQEX_TCR_BOOL);
                if (cmp.GetExpressionType() == ExpressionType::COMPARE_DISTINCT_FROM) {
                    return EvalUnaryVmOp(state, TQEX_EOP_NOT, both, LogicalType::BOOLEAN,
                                         TQEX_TCR_BOOL);
                }
                return both;
            }
            return MakeAllNullColumnOnGpu(LogicalType::BOOLEAN, input.row_count, state.device_id);
        }
        if (l.dtype != r.dtype) {
            r = CastColumnOnGpu(state, r, l.logical_type);
        }
        const ExpressionType et = cmp.GetExpressionType();
        if (et == ExpressionType::COMPARE_NOT_DISTINCT_FROM ||
            et == ExpressionType::COMPARE_DISTINCT_FROM) {
            TcrDeviceColumn l_null =
                EvalUnaryVmOp(state, TQEX_EOP_IS_NULL, l, LogicalType::BOOLEAN, TQEX_TCR_BOOL);
            TcrDeviceColumn r_null =
                EvalUnaryVmOp(state, TQEX_EOP_IS_NULL, r, LogicalType::BOOLEAN, TQEX_TCR_BOOL);
            TcrDeviceColumn both_null = EvalBinaryVmOp(state, TQEX_EOP_AND, l_null, r_null,
                                                       LogicalType::BOOLEAN, TQEX_TCR_BOOL);
            TcrDeviceColumn l_valid =
                EvalUnaryVmOp(state, TQEX_EOP_NOT, l_null, LogicalType::BOOLEAN, TQEX_TCR_BOOL);
            TcrDeviceColumn r_valid =
                EvalUnaryVmOp(state, TQEX_EOP_NOT, r_null, LogicalType::BOOLEAN, TQEX_TCR_BOOL);
            TcrDeviceColumn both_valid = EvalBinaryVmOp(state, TQEX_EOP_AND, l_valid, r_valid,
                                                        LogicalType::BOOLEAN, TQEX_TCR_BOOL);
            TcrDeviceColumn eq =
                EvalBinaryVmOp(state, TQEX_EOP_EQUAL, l, r, LogicalType::BOOLEAN, TQEX_TCR_BOOL);
            TcrDeviceColumn valid_eq = EvalBinaryVmOp(state, TQEX_EOP_AND, both_valid, eq,
                                                      LogicalType::BOOLEAN, TQEX_TCR_BOOL);
            TcrDeviceColumn not_dist = EvalBinaryVmOp(state, TQEX_EOP_OR, both_null, valid_eq,
                                                      LogicalType::BOOLEAN, TQEX_TCR_BOOL);
            if (et == ExpressionType::COMPARE_DISTINCT_FROM) {
                return EvalUnaryVmOp(state, TQEX_EOP_NOT, not_dist, LogicalType::BOOLEAN,
                                     TQEX_TCR_BOOL);
            }
            return not_dist;
        }
        TqexExprOp op = TQEX_EOP_EQUAL;
        switch (et) {
        case ExpressionType::COMPARE_EQUAL:
            op = TQEX_EOP_EQUAL;
            break;
        case ExpressionType::COMPARE_NOTEQUAL:
            op = TQEX_EOP_NOT_EQUAL;
            break;
        case ExpressionType::COMPARE_LESSTHAN:
            op = TQEX_EOP_LESS_THAN;
            break;
        case ExpressionType::COMPARE_LESSTHANOREQUALTO:
            op = TQEX_EOP_LESS_THAN_OR_EQUAL;
            break;
        case ExpressionType::COMPARE_GREATERTHAN:
            op = TQEX_EOP_GREATER_THAN;
            break;
        case ExpressionType::COMPARE_GREATERTHANOREQUALTO:
            op = TQEX_EOP_GREATER_THAN_OR_EQUAL;
            break;
        default:
            throw NotImplementedException("Unsupported comparison expression: " + cmp.ToString());
        }
        return EvalBinaryVmOp(state, op, l, r, LogicalType::BOOLEAN, TQEX_TCR_BOOL);
    }
    case ExpressionClass::BOUND_BETWEEN: {
        const BoundBetweenExpression &b = expr.Cast<BoundBetweenExpression>();
        TcrDeviceColumn x = EvaluateExprOnGpu(state, input, *b.input, site);
        TcrDeviceColumn lo = EvaluateExprOnGpu(state, input, *b.lower, site);
        TcrDeviceColumn hi = EvaluateExprOnGpu(state, input, *b.upper, site);
        if (lo.dtype != x.dtype) {
            lo = CastColumnOnGpu(state, lo, x.logical_type);
        }
        if (hi.dtype != x.dtype) {
            hi = CastColumnOnGpu(state, hi, x.logical_type);
        }
        const TqexExprOp lo_op =
            b.lower_inclusive ? TQEX_EOP_GREATER_THAN_OR_EQUAL : TQEX_EOP_GREATER_THAN;
        const TqexExprOp hi_op =
            b.upper_inclusive ? TQEX_EOP_LESS_THAN_OR_EQUAL : TQEX_EOP_LESS_THAN;
        TcrDeviceColumn c_lo =
            EvalBinaryVmOp(state, lo_op, x, lo, LogicalType::BOOLEAN, TQEX_TCR_BOOL);
        TcrDeviceColumn c_hi =
            EvalBinaryVmOp(state, hi_op, x, hi, LogicalType::BOOLEAN, TQEX_TCR_BOOL);
        return EvalBinaryVmOp(state, TQEX_EOP_AND, c_lo, c_hi, LogicalType::BOOLEAN, TQEX_TCR_BOOL);
    }
    case ExpressionClass::BOUND_CASE: {
        const BoundCaseExpression &ce = expr.Cast<BoundCaseExpression>();
        bool has_error_branch = ce.else_expr && ContainsErrorFunction(*ce.else_expr);
        for (size_t i = 0; !has_error_branch && i < ce.case_checks.size(); ++i) {
            if (ce.case_checks[i].then_expr &&
                ContainsErrorFunction(*ce.case_checks[i].then_expr)) {
                has_error_branch = true;
            }
        }

        if (has_error_branch) {
            const TcrPrimitivesApiTable &papi = GetTcrPrimitivesApi();
            TcrDeviceBuffer d_tmp_ids(input.row_count * sizeof(uint32_t), state.device_id);
            TcrDeviceColumn remaining = MakeConstantColumnOnGpu(
                Value::BOOLEAN(true), LogicalType::BOOLEAN, input.row_count, state.device_id);
            TcrDeviceColumn true_col = MakeConstantColumnOnGpu(
                Value::BOOLEAN(true), LogicalType::BOOLEAN, input.row_count, state.device_id);
            TcrDeviceColumn false_col = MakeConstantColumnOnGpu(
                Value::BOOLEAN(false), LogicalType::BOOLEAN, input.row_count, state.device_id);
            TcrDeviceColumn acc =
                MakeAllNullColumnOnGpu(ce.return_type, input.row_count, state.device_id);

            for (size_t i = 0; i < ce.case_checks.size(); ++i) {
                const BoundCaseCheck &chk = ce.case_checks[i];
                TcrDeviceColumn cond = EvaluateExprOnGpu(state, input, *chk.when_expr, site);
                if (cond.dtype != TQEX_TCR_BOOL) {
                    cond = CastColumnOnGpu(state, cond, LogicalType::BOOLEAN);
                }
                TcrDeviceColumn active = EvalBinaryVmOp(state, TQEX_EOP_AND, remaining, cond,
                                                        LogicalType::BOOLEAN, TQEX_TCR_BOOL);
                uint64_t active_cnt = 0ULL;
                CheckTcrStatus(papi.select_nonzero(active.data.As<uint8_t>(),
                                                   active.valid_bits.As<uint64_t>(),
                                                   input.row_count, d_tmp_ids.As<uint32_t>(),
                                                   &active_cnt, state.device_id),
                               "BOUND_CASE:select_nonzero_when");
                state.RecordKernelLaunch(1ULL);
                if (active_cnt > 0ULL) {
                    TcrDeviceColumn then_v = EvaluateExprOnGpu(state, input, *chk.then_expr, site);
                    if (then_v.logical_type != ce.return_type) {
                        then_v = CastColumnOnGpu(state, then_v, ce.return_type);
                    }
                    acc = EvalCaseWhenVmOp(state, active, then_v, acc, ce.return_type);
                    TcrDeviceColumn is_act =
                        EvalCaseWhenVmOp(state, active, true_col, false_col, LogicalType::BOOLEAN);
                    TcrDeviceColumn not_act = EvalUnaryVmOp(state, TQEX_EOP_NOT, is_act,
                                                            LogicalType::BOOLEAN, TQEX_TCR_BOOL);
                    remaining = EvalBinaryVmOp(state, TQEX_EOP_AND, remaining, not_act,
                                               LogicalType::BOOLEAN, TQEX_TCR_BOOL);
                }
            }

            if (ce.else_expr) {
                uint64_t rem_cnt = 0ULL;
                CheckTcrStatus(papi.select_nonzero(remaining.data.As<uint8_t>(),
                                                   remaining.valid_bits.As<uint64_t>(),
                                                   input.row_count, d_tmp_ids.As<uint32_t>(),
                                                   &rem_cnt, state.device_id),
                               "BOUND_CASE:select_nonzero_else");
                state.RecordKernelLaunch(1ULL);
                if (rem_cnt > 0ULL) {
                    TcrDeviceColumn else_v = EvaluateExprOnGpu(state, input, *ce.else_expr, site);
                    if (else_v.logical_type != ce.return_type) {
                        else_v = CastColumnOnGpu(state, else_v, ce.return_type);
                    }
                    acc = EvalCaseWhenVmOp(state, remaining, else_v, acc, ce.return_type);
                }
            }
            return acc;
        }

        // Multi-branch (and unmasked single-branch) VARCHAR CASE WHEN via native
        // `tqex_string_case_when_v1` (supports compressed store-ref branches, 1-row scalar
        // broadcasts, and arbitrary branch counts in a single GPU pass).
        if (ce.return_type.id() == LogicalTypeId::VARCHAR &&
            (ce.case_checks.size() >= 2u || !input.has_filter_bitmask)) {
            TcrDeviceColumn case_res;
            if (TryEvalVarcharCaseWhenOnGpu(state, input, ce, site, case_res)) {
                return case_res;
            }
        }

        // Fast GPU path for single-branch VARCHAR CASE (CASE WHEN <cond> THEN <str_col>
        // ELSE '<lit>' END): selectively gathers store-ref VARCHAR branches ONLY on matching rows
        // (avoiding >4 GiB unpack) and embeds short constant literals inline via STRING_SLICE_LIT.
        if (ce.return_type.id() == LogicalTypeId::VARCHAR && ce.case_checks.size() == 1u) {
            const BoundCaseCheck &chk = ce.case_checks[0];
            TcrDeviceColumn cond = EvaluateExprOnGpu(state, input, *chk.when_expr, site);
            if (cond.dtype != TQEX_TCR_BOOL) {
                cond = CastColumnOnGpu(state, cond, LogicalType::BOOLEAN);
            }
            bool then_null = false, else_null = true;
            std::string then_lit, else_lit;
            const bool then_is_lit =
                TryExtractConstString(*chk.then_expr, then_null, then_lit) &&
                (then_null || then_lit.size() <= TQEX_EXPR_CONST_STRING_POOL_BYTES);
            const bool else_is_lit =
                !ce.else_expr ||
                (TryExtractConstString(*ce.else_expr, else_null, else_lit) &&
                 (else_null || else_lit.size() <= TQEX_EXPR_CONST_STRING_POOL_BYTES));
            const bool both_lit_fit =
                then_is_lit && else_is_lit &&
                ((then_null ? 0u : then_lit.size()) + (else_null ? 0u : else_lit.size()) <=
                 TQEX_EXPR_CONST_STRING_POOL_BYTES);
            if (both_lit_fit) {
                return EvalCaseWhenVarcharLitVmOp(state, cond, nullptr, true, then_null, then_lit,
                                                  true, else_null, else_lit, ce.return_type);
            }
            if (!then_is_lit && else_is_lit) {
                TcrDeviceColumn then_v = EvaluateExprOnGpu(state, input, *chk.then_expr, site);
                if (then_v.logical_type != ce.return_type) {
                    then_v = CastColumnOnGpu(state, then_v, ce.return_type);
                }
                if (then_v.IsStoreRef() && then_v.dtype == TQEX_TCR_VARCHAR) {
                    then_v = SelectiveGatherStoreRefVarcharForCase(state, then_v, cond, false,
                                                                   input);
                }
                return EvalCaseWhenVarcharLitVmOp(state, cond, &then_v, false, else_null, else_lit,
                                                  false, false, std::string(), ce.return_type);
            }
            if (then_is_lit && !else_is_lit) {
                TcrDeviceColumn else_v = EvaluateExprOnGpu(state, input, *ce.else_expr, site);
                if (else_v.logical_type != ce.return_type) {
                    else_v = CastColumnOnGpu(state, else_v, ce.return_type);
                }
                if (else_v.IsStoreRef() && else_v.dtype == TQEX_TCR_VARCHAR) {
                    else_v = SelectiveGatherStoreRefVarcharForCase(state, else_v, cond, true,
                                                                   input);
                }
                return EvalCaseWhenVarcharLitVmOp(state, cond, &else_v, true, then_null, then_lit,
                                                  false, false, std::string(), ce.return_type);
            }
            TcrDeviceColumn then_v = EvaluateExprOnGpu(state, input, *chk.then_expr, site);
            if (then_v.logical_type != ce.return_type) {
                then_v = CastColumnOnGpu(state, then_v, ce.return_type);
            }
            if (then_v.IsStoreRef() && then_v.dtype == TQEX_TCR_VARCHAR) {
                then_v = SelectiveGatherStoreRefVarcharForCase(state, then_v, cond, false, input);
            }
            TcrDeviceColumn else_v = EvaluateExprOnGpu(state, input, *ce.else_expr, site);
            if (else_v.logical_type != ce.return_type) {
                else_v = CastColumnOnGpu(state, else_v, ce.return_type);
            }
            if (else_v.IsStoreRef() && else_v.dtype == TQEX_TCR_VARCHAR) {
                else_v = SelectiveGatherStoreRefVarcharForCase(state, else_v, cond, true, input);
            }
            return EvalCaseWhenVmOp(state, cond, then_v, else_v, ce.return_type);
        }

        TcrDeviceColumn acc = ce.else_expr
                                  ? EvaluateExprOnGpu(state, input, *ce.else_expr, site)
                                  : MakeAllNullColumnOnGpu(ce.return_type, input.row_count,
                                                           state.device_id);
        if (acc.logical_type != ce.return_type) {
            acc = CastColumnOnGpu(state, acc, ce.return_type);
        }
        for (size_t rev = ce.case_checks.size(); rev > 0; --rev) {
            const BoundCaseCheck &chk = ce.case_checks[rev - 1];
            TcrDeviceColumn cond = EvaluateExprOnGpu(state, input, *chk.when_expr, site);
            if (cond.dtype != TQEX_TCR_BOOL) {
                cond = CastColumnOnGpu(state, cond, LogicalType::BOOLEAN);
            }
            TcrDeviceColumn then_v = EvaluateExprOnGpu(state, input, *chk.then_expr, site);
            if (then_v.logical_type != ce.return_type) {
                then_v = CastColumnOnGpu(state, then_v, ce.return_type);
            }
            if (then_v.IsStoreRef() && then_v.dtype == TQEX_TCR_VARCHAR) {
                then_v = SelectiveGatherStoreRefVarcharForCase(state, then_v, cond, false, input);
            }
            acc = EvalCaseWhenVmOp(state, cond, then_v, acc, ce.return_type);
        }
        return acc;
    }
    case ExpressionClass::BOUND_FUNCTION: {
        return EvaluateFunctionRecursiveOnGpu(state, input, expr.Cast<BoundFunctionExpression>(),
                                              site);
    }
    default:
        throw NotImplementedException("Unsupported expression class in GPU evaluator: " +
                                      expr.ToString());
    }
}

void FlattenAndPredicates(const Expression &expr, std::vector<const Expression *> &out) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_CONJUNCTION &&
        expr.GetExpressionType() == ExpressionType::CONJUNCTION_AND) {
        const BoundConjunctionExpression &conj = expr.Cast<BoundConjunctionExpression>();
        for (size_t i = 0; i < conj.children.size(); ++i) {
            if (conj.children[i]) {
                FlattenAndPredicates(*conj.children[i], out);
            }
        }
        return;
    }
    out.push_back(&expr);
}

bool ExprTouchesVarchar(const Expression &expr) {
    if (expr.return_type.id() == LogicalTypeId::VARCHAR) {
        return true;
    }
    bool found = false;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (!found && ExprTouchesVarchar(child)) {
            found = true;
        }
    });
    return found;
}

void CollectReferencedInputCols(const Expression &expr, const TcrDeviceTable &input,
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

bool IsLowCardinalityFlagType(LogicalTypeId id) {
    return id == LogicalTypeId::BOOLEAN || id == LogicalTypeId::TINYINT ||
           id == LogicalTypeId::UTINYINT;
}

bool IsSafeWideningIntCast(const LogicalType &src, const LogicalType &dst) {
    if (src == dst) {
        return true;
    }
    const LogicalTypeId s = src.id();
    const LogicalTypeId d = dst.id();
    if (s == LogicalTypeId::TINYINT) {
        return d == LogicalTypeId::SMALLINT || d == LogicalTypeId::INTEGER ||
               d == LogicalTypeId::BIGINT;
    }
    if (s == LogicalTypeId::SMALLINT) {
        return d == LogicalTypeId::INTEGER || d == LogicalTypeId::BIGINT;
    }
    if (s == LogicalTypeId::INTEGER) {
        return d == LogicalTypeId::BIGINT;
    }
    if (s == LogicalTypeId::UTINYINT) {
        return d == LogicalTypeId::USMALLINT || d == LogicalTypeId::UINTEGER ||
               d == LogicalTypeId::UBIGINT || d == LogicalTypeId::SMALLINT ||
               d == LogicalTypeId::INTEGER || d == LogicalTypeId::BIGINT;
    }
    if (s == LogicalTypeId::USMALLINT) {
        return d == LogicalTypeId::UINTEGER || d == LogicalTypeId::UBIGINT ||
               d == LogicalTypeId::INTEGER || d == LogicalTypeId::BIGINT;
    }
    if (s == LogicalTypeId::UINTEGER) {
        return d == LogicalTypeId::UBIGINT || d == LogicalTypeId::BIGINT;
    }
    return false;
}

bool TryExtractSimpleFixedColRef(const Expression &expr, LogicalType &base_type_out, int depth = 0) {
    if (depth > 4) {
        return false;
    }
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF || cls == ExpressionClass::BOUND_REF) {
        if (expr.return_type.id() == LogicalTypeId::VARCHAR) {
            return false;
        }
        base_type_out = expr.return_type;
        return true;
    }
    if (cls == ExpressionClass::BOUND_CAST) {
        const BoundCastExpression &ce = expr.Cast<BoundCastExpression>();
        if (!ce.try_cast && ce.child) {
            LogicalType inner_t;
            if (TryExtractSimpleFixedColRef(*ce.child, inner_t, depth + 1) &&
                IsSafeWideningIntCast(inner_t, ce.return_type)) {
                base_type_out = inner_t;
                return true;
            }
        }
    }
    return false;
}

bool IsNonNullScalarConstant(const Expression &expr) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
        return false;
    }
    const BoundConstantExpression &ce = expr.Cast<BoundConstantExpression>();
    return !ce.value.IsNull();
}

// Returns true for boolean constants or integer 0/1 flag sentinel constants, which typically
// represent low-selectivity flag predicates rather than selective entity-ID point lookups.
bool IsTrivialFlagConstant(const Expression &expr) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
        return false;
    }
    const BoundConstantExpression &ce = expr.Cast<BoundConstantExpression>();
    if (ce.value.IsNull()) {
        return false;
    }
    switch (ce.value.type().id()) {
    case LogicalTypeId::BOOLEAN:
        return true;
    case LogicalTypeId::TINYINT: {
        const int8_t v = TinyIntValue::Get(ce.value);
        return v == 0 || v == 1;
    }
    case LogicalTypeId::SMALLINT: {
        const int16_t v = SmallIntValue::Get(ce.value);
        return v == 0 || v == 1;
    }
    case LogicalTypeId::INTEGER: {
        const int32_t v = IntegerValue::Get(ce.value);
        return v == 0 || v == 1;
    }
    case LogicalTypeId::BIGINT: {
        const int64_t v = BigIntValue::Get(ce.value);
        return v == 0LL || v == 1LL;
    }
    case LogicalTypeId::UTINYINT: {
        const uint8_t v = UTinyIntValue::Get(ce.value);
        return v == 0u || v == 1u;
    }
    case LogicalTypeId::USMALLINT: {
        const uint16_t v = USmallIntValue::Get(ce.value);
        return v == 0u || v == 1u;
    }
    case LogicalTypeId::UINTEGER: {
        const uint32_t v = UIntegerValue::Get(ce.value);
        return v == 0u || v == 1u;
    }
    case LogicalTypeId::UBIGINT: {
        const uint64_t v = UBigIntValue::Get(ce.value);
        return v == 0ULL || v == 1ULL;
    }
    default:
        return false;
    }
}

struct RankedConjunctionPred {
    int tier;
    int sub_rank;
    size_t orig_idx;
    const Expression *expr;
};

RankedConjunctionPred ClassifyConjunctionPredicate(const Expression &expr, size_t orig_idx) {
    RankedConjunctionPred r;
    r.orig_idx = orig_idx;
    r.expr = &expr;

    if (ExprTouchesVarchar(expr)) {
        r.tier = 3;
        const ExpressionClass cls = expr.GetExpressionClass();
        if (cls == ExpressionClass::BOUND_COMPARISON ||
            (cls == ExpressionClass::BOUND_OPERATOR &&
             (expr.GetExpressionType() == ExpressionType::OPERATOR_IS_NULL ||
              expr.GetExpressionType() == ExpressionType::OPERATOR_IS_NOT_NULL))) {
            r.sub_rank = 0;
        } else {
            r.sub_rank = 1;
        }
        return r;
    }

    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COMPARISON) {
        const BoundComparisonExpression &cmp = expr.Cast<BoundComparisonExpression>();
        const ExpressionType et = cmp.GetExpressionType();
        LogicalType col_t;
        const Expression *const_side = nullptr;
        bool is_col_const = false;
        if (cmp.left && cmp.right) {
            if (TryExtractSimpleFixedColRef(*cmp.left, col_t) &&
                IsNonNullScalarConstant(*cmp.right)) {
                is_col_const = true;
                const_side = cmp.right.get();
            } else if (TryExtractSimpleFixedColRef(*cmp.right, col_t) &&
                       IsNonNullScalarConstant(*cmp.left)) {
                is_col_const = true;
                const_side = cmp.left.get();
            }
        }
        if (is_col_const && et == ExpressionType::COMPARE_EQUAL) {
            const LogicalTypeId cid = col_t.id();
            const bool is_flag_val = (const_side != nullptr && IsTrivialFlagConstant(*const_side));
            if (!IsLowCardinalityFlagType(cid) && !is_flag_val) {
                r.tier = 0;
                if (cid == LogicalTypeId::BIGINT || cid == LogicalTypeId::UBIGINT ||
                    cid == LogicalTypeId::TIMESTAMP || cid == LogicalTypeId::TIMESTAMP_TZ ||
                    cid == LogicalTypeId::DOUBLE) {
                    r.sub_rank = 0;
                } else if (cid == LogicalTypeId::INTEGER || cid == LogicalTypeId::UINTEGER ||
                           cid == LogicalTypeId::DATE || cid == LogicalTypeId::FLOAT) {
                    r.sub_rank = 1;
                } else {
                    r.sub_rank = 2;
                }
                return r;
            }
            r.tier = 1;
            r.sub_rank = 1;
            return r;
        }
        if (is_col_const && (et == ExpressionType::COMPARE_LESSTHAN ||
                             et == ExpressionType::COMPARE_LESSTHANOREQUALTO ||
                             et == ExpressionType::COMPARE_GREATERTHAN ||
                             et == ExpressionType::COMPARE_GREATERTHANOREQUALTO)) {
            r.tier = 1;
            r.sub_rank = 0;
            return r;
        }
        r.tier = 2;
        r.sub_rank = 0;
        return r;
    }

    if (cls == ExpressionClass::BOUND_BETWEEN) {
        r.tier = 1;
        r.sub_rank = 0;
        return r;
    }

    if (cls == ExpressionClass::BOUND_OPERATOR) {
        const BoundOperatorExpression &op = expr.Cast<BoundOperatorExpression>();
        if (op.GetExpressionType() == ExpressionType::COMPARE_IN && op.children.size() >= 2u &&
            op.children.size() <= 9u && op.children[0]) {
            LogicalType col_t;
            if (TryExtractSimpleFixedColRef(*op.children[0], col_t) &&
                !IsLowCardinalityFlagType(col_t.id())) {
                bool all_const = true;
                bool any_non_flag = false;
                for (size_t i = 1u; i < op.children.size(); ++i) {
                    if (!op.children[i] || !IsNonNullScalarConstant(*op.children[i])) {
                        all_const = false;
                        break;
                    }
                    if (!IsTrivialFlagConstant(*op.children[i])) {
                        any_non_flag = true;
                    }
                }
                if (all_const) {
                    if (any_non_flag) {
                        r.tier = 0;
                        r.sub_rank = 3;
                    } else {
                        r.tier = 1;
                        r.sub_rank = 1;
                    }
                    return r;
                }
            }
        }
        r.tier = 2;
        r.sub_rank = 0;
        return r;
    }

    r.tier = 2;
    r.sub_rank = 1;
    return r;
}

TcrDeviceColumn EvaluatePredListDirectOnGpu(TcrExecRuntimeState &state,
                                            const TcrDeviceTable &input,
                                            const std::vector<const Expression *> &preds,
                                            ExprLoweringSite site) {
    if (preds.empty()) {
        return MakeConstantColumnOnGpu(Value::BOOLEAN(true), LogicalType::BOOLEAN, input.row_count,
                                       state.device_id);
    }
    if (preds.size() == 1u) {
        TcrDeviceColumn single = EvaluateExprOnGpu(state, input, *preds[0], site);
        if (single.dtype != TQEX_TCR_BOOL) {
            single = CastColumnOnGpu(state, single, LogicalType::BOOLEAN);
        }
        return single;
    }

    bool all_fusable = true;
    for (size_t i = 0; i < preds.size(); ++i) {
        if (!preds[i] || preds[i]->return_type.id() != LogicalTypeId::BOOLEAN ||
            RequiresRecursiveGpuEval(*preds[i])) {
            all_fusable = false;
            break;
        }
    }
    if (all_fusable) {
        vector<unique_ptr<Expression>> copies;
        copies.reserve(preds.size());
        for (size_t i = 0; i < preds.size(); ++i) {
            copies.push_back(preds[i]->Copy());
        }
        ExprLoweringOptions opts;
        opts.site = site;
        for (size_t c = 0; c < input.columns.size(); ++c) {
            opts.external_input_types.push_back(input.columns[c].logical_type);
        }
        LoweredExprProgram lowered = ExprProgramLowerer::LowerConjunction(copies, opts);
        if (lowered.ok) {
            TcrDeviceColumn fused_out;
            if (ExecuteLoweredProgramOnGpu(state, input, lowered, LogicalType::BOOLEAN,
                                           fused_out)) {
                return fused_out;
            }
        } else if (lowered.fail_code == TQEX_EXPR_ERR_NON_BINARY_COLLATION) {
            throw NotImplementedException("NON_BINARY_COLLATION: " + lowered.error);
        }
    }

    TcrDeviceColumn acc = EvaluateExprOnGpu(state, input, *preds[0], site);
    if (acc.dtype != TQEX_TCR_BOOL) {
        acc = CastColumnOnGpu(state, acc, LogicalType::BOOLEAN);
    }
    for (size_t i = 1; i < preds.size(); ++i) {
        TcrDeviceColumn rhs = EvaluateExprOnGpu(state, input, *preds[i], site);
        if (rhs.dtype != TQEX_TCR_BOOL) {
            rhs = CastColumnOnGpu(state, rhs, LogicalType::BOOLEAN);
        }
        acc = EvalBinaryVmOp(state, TQEX_EOP_AND, acc, rhs, LogicalType::BOOLEAN, TQEX_TCR_BOOL);
    }
    return acc;
}

} // namespace

// ============================================================================
// Public GPU Expression Evaluation API
// ============================================================================

bool ExprContainsErrorFunction(const Expression &expr) {
    return ContainsErrorFunction(expr);
}

TcrDeviceColumn RunCompiledProgramOnGpu(TcrExecRuntimeState &state,
                                        const TqexExprProgramDesc &prog,
                                        const std::vector<const TcrDeviceColumn *> &inputs,
                                        const LogicalType &out_logical_type,
                                        TqexExprVariantHint hint) {
    if (prog.collation_is_non_binary != 0u) {
        throw NotImplementedException("NON_BINARY_COLLATION in compiled GPU expr program");
    }
    const StringExprEngineApiTable &api = RequireStringExprApi();

    const uint64_t n = inputs.empty() ? 0ULL : inputs[0]->row_count;
    const TqexTcrDType out_dtype = static_cast<TqexTcrDType>(prog.output_dtype);
    if (n == 0ULL) {
        return AllocateDeviceColumn(out_logical_type, out_dtype, 0ULL, 0ULL, true, state.device_id);
    }

    // Compact inputs to ONLY slots actually read by TQEX_EOP_COLUMN instructions so compressed
    // store-ref columns already consumed by S1 string ops are NEVER needlessly decompressed.
    std::vector<uint8_t> col_used(inputs.size(), 0u);
    for (uint16_t pc = 0u; pc < prog.num_instructions; ++pc) {
        const TqexExprInstr &ins = prog.instructions[pc];
        if (ins.opcode == TQEX_EOP_COLUMN && ins.src0_reg < inputs.size()) {
            col_used[ins.src0_reg] = 1u;
        }
    }

    TqexExprProgramDesc eff_prog = prog;
    std::vector<uint8_t> remap(inputs.size(), 0u);
    std::vector<TcrDeviceColumn> materialized_holders;
    std::vector<const TcrDeviceColumn *> compact_inputs;
    compact_inputs.reserve(inputs.size());
    materialized_holders.reserve(inputs.size());
    bool any_fixed_store_ref = false;
    for (size_t i = 0; i < inputs.size(); ++i) {
        if (col_used[i] == 0u) {
            continue;
        }
        remap[i] = static_cast<uint8_t>(compact_inputs.size());
        const bool direct_fixed_ref =
            (inputs[i]->storage_kind == TQEX_TCR_STORAGE_FIXED_COMP_REF &&
             inputs[i]->dtype != TQEX_TCR_VARCHAR && inputs[i]->dtype != TQEX_TCR_I128);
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
        TqexExprInstr &ins = eff_prog.instructions[pc];
        if (ins.opcode == TQEX_EOP_COLUMN && ins.src0_reg < remap.size()) {
            ins.src0_reg = remap[ins.src0_reg];
        }
    }
    eff_prog.num_inputs = static_cast<uint8_t>(compact_inputs.size());

    std::vector<TqexTcrColumnView> in_views;
    in_views.reserve(compact_inputs.size());
    bool any_i128_input = false;
    uint64_t max_varchar_bytes = 0ULL;
    for (size_t i = 0; i < compact_inputs.size(); ++i) {
        in_views.push_back(compact_inputs[i]->MakeView());
        if (compact_inputs[i]->dtype == TQEX_TCR_I128) {
            any_i128_input = true;
        }
        if (compact_inputs[i]->dtype == TQEX_TCR_VARCHAR) {
            max_varchar_bytes += compact_inputs[i]->byte_count;
        }
    }

    if (out_dtype == TQEX_TCR_VARCHAR) {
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
        ((eff_prog.flags & TQEX_EXPR_PROG_FLAG_USES_INT128) != 0u) ||
        ((eff_prog.flags & TQEX_EXPR_PROG_FLAG_PRODUCES_VARCHAR) != 0u) ||
        (eff_prog.max_live_regs > TQEX_EXPR_MAX_REGISTERS) ||
        (out_dtype == TQEX_TCR_I128) || (out_dtype == TQEX_TCR_VARCHAR) || any_i128_input;

    const bool use_e4 = must_use_e4 || (hint == TQEX_EXPR_VARIANT_E4_MICROTILE) ||
                        (state.forced_variant == "expr.e4_microtile");

    TcrDeviceColumn dst = AllocateDeviceColumn(out_logical_type, out_dtype, n, max_varchar_bytes,
                                               true, state.device_id);
    TqexTcrColumnView dst_view = dst.MakeMutableView();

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

    int32_t rc = invoke_vm();
    if (rc == TQEX_EXPR_ERR_UNSUPPORTED && any_fixed_store_ref) {
        // Fallback safety net if an older native library does not accept FIXED_COMP_REF directly.
        std::vector<TcrDeviceColumn> fallback_flat;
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
    if (rc != TQEX_EXPR_OK) {
        MapExprEngineStatusToDuckDBException(rc, use_e4 ? "expr.e4_microtile"
                                                        : "expr.e3_bytecode_vm");
    }
    if (use_e4) {
        state.RecordVariant("expr.e4_microtile", "expr_microtile");
    } else {
        state.RecordVariant("expr.e3_bytecode_vm", "expr_bytecode_vm");
    }
    state.RecordKernelLaunch(1ULL);

    dst.row_count = dst_view.row_count;
    dst.byte_count = dst_view.byte_count;
    dst.has_nulls = (dst_view.has_nulls != 0u);
    if (dst.dtype == TQEX_TCR_VARCHAR) {
        EnsureVarcharLengthsOnGpu(dst, state.device_id);
    }
    return dst;
}

TcrDeviceColumn ScaleDecimalF64OnGpu(TcrExecRuntimeState &state, const TcrDeviceColumn &src_f64,
                                     uint8_t scale) {
    if (scale == 0u || src_f64.row_count == 0ULL) {
        return ShareTcrColumn(src_f64);
    }
    const double divisor = std::pow(10.0, static_cast<double>(scale));
    TcrDeviceColumn div_col = MakeConstantColumnOnGpu(
        Value::DOUBLE(divisor), LogicalType::DOUBLE, src_f64.row_count, state.device_id);
    return EvalBinaryVmOp(state, TQEX_EOP_DIVIDE, src_f64, div_col, LogicalType::DOUBLE,
                          TQEX_TCR_F64);
}

TcrDeviceColumn CastColumnOnGpu(TcrExecRuntimeState &state, const TcrDeviceColumn &src,
                                const LogicalType &target_type) {
    CheckNonBinaryCollationInTypeOrThrow(target_type);
    if (src.logical_type == target_type) {
        return ShareTcrColumn(src);
    }
    TqexTcrDType dst_dt = TQEX_TCR_I64;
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
    const bool src_is_dec = (src_type.id() == LogicalTypeId::DECIMAL);
    const bool dst_is_dec = (target_type.id() == LogicalTypeId::DECIMAL);

    // Native GPU CAST(integer/bool -> VARCHAR) via tqex_string_cast_int_to_varchar_v1.
    if (target_type.id() == LogicalTypeId::VARCHAR &&
        (src_type.id() == LogicalTypeId::TINYINT || src_type.id() == LogicalTypeId::SMALLINT ||
         src_type.id() == LogicalTypeId::INTEGER || src_type.id() == LogicalTypeId::BIGINT ||
         src_type.id() == LogicalTypeId::UTINYINT || src_type.id() == LogicalTypeId::USMALLINT ||
         src_type.id() == LogicalTypeId::UINTEGER || src_type.id() == LogicalTypeId::UBIGINT ||
         src_type.id() == LogicalTypeId::BOOLEAN)) {
        const StringExprEngineApiTable &sapi = GetStringExprEngineApi();
        if (sapi.string_cast_int_to_varchar != nullptr) {
            TcrDeviceColumn flat_src =
                src.IsStoreRef() ? MaterializeStoreRefToFlatOnGpu(src, state.device_id)
                                 : ShareTcrColumn(src);
            const uint64_t rows = flat_src.row_count;
            uint64_t est_chars = 12ULL;
            if (src_type.id() == LogicalTypeId::BOOLEAN) {
                est_chars = 5ULL;
            } else if (src_type.id() == LogicalTypeId::TINYINT ||
                       src_type.id() == LogicalTypeId::UTINYINT) {
                est_chars = 4ULL;
            } else if (src_type.id() == LogicalTypeId::SMALLINT ||
                       src_type.id() == LogicalTypeId::USMALLINT) {
                est_chars = 6ULL;
            } else if (src_type.id() == LogicalTypeId::INTEGER ||
                       src_type.id() == LogicalTypeId::UINTEGER) {
                est_chars = 11ULL;
            }
            const uint64_t kMaxFlatCap = 0xF0000000ULL;
            const uint64_t raw_est = rows * est_chars;
            uint64_t cap = (raw_est <= (256ULL << 20)) ? std::max<uint64_t>(16ULL, raw_est)
                                                       : 0ULL; // Probe exact size on huge columns.
            for (int attempt = 0; attempt < 2; ++attempt) {
                TcrDeviceColumn dst = AllocateDeviceColumn(
                    target_type, TQEX_TCR_VARCHAR, rows, cap, flat_src.has_nulls, state.device_id);
                const TqexTcrColumnView sv = flat_src.MakeView();
                TqexTcrColumnView dv = dst.MakeMutableView();
                if (cap == 0ULL) {
                    dv.data = nullptr;
                    dv.byte_count = 0ULL;
                }
                const int32_t rc = sapi.string_cast_int_to_varchar(&sv, &dv, state.device_id);
                if (rc == TQEX_STRING_OK) {
                    dst.row_count = rows;
                    dst.byte_count = dv.byte_count;
                    dst.has_nulls = (dv.has_nulls != 0u);
                    state.RecordVariant("str.s2_tcr_flat", "string_tcr_flat");
                    state.RecordKernelLaunch(2ULL);
                    return dst;
                }
                if (rc == TQEX_STRING_ERR_BUFFER_TOO_SMALL && attempt == 0 &&
                    dv.byte_count > cap && dv.byte_count <= kMaxFlatCap) {
                    cap = dv.byte_count;
                    continue;
                }
                break;
            }
        }
    }

    // VARCHAR casts or DATE<->TIMESTAMP non-trivial casts use leaf DuckDB cast (zero LibTorch).
    if (src_type.id() == LogicalTypeId::VARCHAR || target_type.id() == LogicalTypeId::VARCHAR) {
        unique_ptr<Expression> dummy_child = make_uniq<BoundReferenceExpression>(src_type, 0);
        unique_ptr<Expression> cast_expr =
            BoundCastExpression::AddCastToType(state.exec_ctx.client, std::move(dummy_child),
                                               target_type);
        std::vector<const TcrDeviceColumn *> ptrs;
        ptrs.push_back(&src);
        std::vector<LogicalType> types;
        types.push_back(src_type);
        return EvaluateLeafNodeViaDuckDB(state, *cast_expr, ptrs, types);
    }

    // DATE (I32 days) -> TIMESTAMP (I64 micros) purely on GPU.
    if (src_type.id() == LogicalTypeId::DATE &&
        (target_type.id() == LogicalTypeId::TIMESTAMP ||
         target_type.id() == LogicalTypeId::TIMESTAMP_TZ)) {
        TcrDeviceColumn as_i64 =
            EvalUnaryVmOp(state, TQEX_EOP_CAST, src, LogicalType::BIGINT, TQEX_TCR_I64);
        TcrDeviceColumn factor = MakeConstantColumnOnGpu(
            Value::BIGINT(86400000000LL), LogicalType::BIGINT, src.row_count, state.device_id);
        return EvalBinaryVmOp(state, TQEX_EOP_MULTIPLY, as_i64, factor, target_type, TQEX_TCR_I64);
    }
    if (src_type.id() == LogicalTypeId::TIMESTAMP && target_type.id() == LogicalTypeId::DATE) {
        return EvalUnaryVmOp(state, TQEX_EOP_TIMESTAMP_TO_DATE, src, target_type, TQEX_TCR_I32, 0u,
                             static_cast<uint8_t>(TQEX_TCR_I64));
    }
    if (src_type.id() == LogicalTypeId::TIMESTAMP_TZ && target_type.id() == LogicalTypeId::DATE) {
        unique_ptr<Expression> dummy_child = make_uniq<BoundReferenceExpression>(src_type, 0);
        unique_ptr<Expression> cast_expr =
            BoundCastExpression::AddCastToType(state.exec_ctx.client, std::move(dummy_child),
                                               target_type);
        std::vector<const TcrDeviceColumn *> ptrs;
        ptrs.push_back(&src);
        std::vector<LogicalType> types;
        types.push_back(src_type);
        return EvaluateLeafNodeViaDuckDB(state, *cast_expr, ptrs, types);
    }

    // DECIMAL -> FLOAT/DOUBLE on GPU: cast raw scaled integer to F64, divide by 10^scale.
    if (src_is_dec &&
        (target_type.id() == LogicalTypeId::DOUBLE || target_type.id() == LogicalTypeId::FLOAT)) {
        const uint8_t s = DecimalType::GetScale(src_type);
        TcrDeviceColumn as_f64 =
            EvalUnaryVmOp(state, TQEX_EOP_CAST, src, LogicalType::DOUBLE, TQEX_TCR_F64);
        TcrDeviceColumn scaled = ScaleDecimalF64OnGpu(state, as_f64, s);
        if (target_type.id() == LogicalTypeId::FLOAT) {
            return EvalUnaryVmOp(state, TQEX_EOP_CAST, scaled, target_type, TQEX_TCR_F32);
        }
        return scaled;
    }

    // FLOAT/DOUBLE -> DECIMAL on GPU: multiply by 10^scale, cast (half-away rounding) to I64/I128.
    if (dst_is_dec &&
        (src_type.id() == LogicalTypeId::DOUBLE || src_type.id() == LogicalTypeId::FLOAT)) {
        const uint8_t s = DecimalType::GetScale(target_type);
        TcrDeviceColumn as_f64 = (src.dtype == TQEX_TCR_F64)
                                     ? ShareTcrColumn(src)
                                     : EvalUnaryVmOp(state, TQEX_EOP_CAST, src,
                                                     LogicalType::DOUBLE, TQEX_TCR_F64);
        if (s > 0u) {
            const double mult = std::pow(10.0, static_cast<double>(s));
            TcrDeviceColumn mcol = MakeConstantColumnOnGpu(
                Value::DOUBLE(mult), LogicalType::DOUBLE, src.row_count, state.device_id);
            as_f64 = EvalBinaryVmOp(state, TQEX_EOP_MULTIPLY, as_f64, mcol, LogicalType::DOUBLE,
                                    TQEX_TCR_F64);
        }
        return EvalUnaryVmOp(state, TQEX_EOP_CAST, as_f64, target_type, dst_dt,
                             TQEX_EXPR_INSTR_FLAG_CHECKED_OVERFLOW);
    }

    // Integer/DECIMAL <-> Integer/DECIMAL with rescaling.
    if (src_is_dec || dst_is_dec) {
        const uint8_t src_s = src_is_dec ? DecimalType::GetScale(src_type) : 0u;
        const uint8_t dst_s = dst_is_dec ? DecimalType::GetScale(target_type) : 0u;

        if (src_s == dst_s) {
            if (src.dtype == dst_dt) {
                TcrDeviceColumn res = ShareTcrColumn(src);
                res.logical_type = target_type;
                return res;
            }
            return EvalUnaryVmOp(state, TQEX_EOP_CAST, src, target_type, dst_dt,
                                 TQEX_EXPR_INSTR_FLAG_CHECKED_OVERFLOW);
        }

        if (dst_s > src_s) {
            const uint8_t diff = static_cast<uint8_t>(dst_s - src_s);
            const uint8_t dw = dst_is_dec ? DecimalType::GetWidth(target_type) : 18u;
            TcrDeviceColumn base =
                (src.dtype == dst_dt)
                    ? ShareTcrColumn(src)
                    : EvalUnaryVmOp(state, TQEX_EOP_CAST, src,
                                    (dst_dt == TQEX_TCR_I128) ? LogicalType::HUGEINT
                                                              : LogicalType::BIGINT,
                                    dst_dt, TQEX_EXPR_INSTR_FLAG_CHECKED_OVERFLOW);
            int64_t p64 = 1LL;
            if (dst_dt == TQEX_TCR_I64 && Pow10Int64(diff, p64)) {
                TcrDeviceColumn pcol = MakeConstantColumnOnGpu(
                    Value::BIGINT(p64), LogicalType::BIGINT, src.row_count, state.device_id);
                return EvalBinaryVmOp(state, TQEX_EOP_DECIMAL_MULTIPLY, base, pcol, target_type,
                                      TQEX_TCR_I64, TQEX_EXPR_INSTR_FLAG_CHECKED_OVERFLOW, dw,
                                      dst_s);
            }
            hugeint_t p128(1);
            if (dst_dt == TQEX_TCR_I128 && Pow10Hugeint(diff, p128)) {
                TcrDeviceColumn pcol = MakeConstantColumnOnGpu(
                    Value::HUGEINT(p128), LogicalType::HUGEINT, src.row_count, state.device_id);
                return EvalBinaryVmOp(state, TQEX_EOP_DECIMAL128_MUL, base, pcol, target_type,
                                      TQEX_TCR_I128, TQEX_EXPR_INSTR_FLAG_CHECKED_OVERFLOW, dw,
                                      dst_s);
            }
        }

        // Scale-down (dst_s < src_s) with exact half-away-from-zero rounding on GPU for I64.
        if (src_s > dst_s && src.dtype == TQEX_TCR_I64) {
            const uint8_t diff = static_cast<uint8_t>(src_s - dst_s);
            int64_t p64 = 1LL;
            if (Pow10Int64(diff, p64)) {
                TcrDeviceColumn pcol = MakeConstantColumnOnGpu(
                    Value::BIGINT(p64), LogicalType::BIGINT, src.row_count, state.device_id);
                TcrDeviceColumn two = MakeConstantColumnOnGpu(
                    Value::BIGINT(2LL), LogicalType::BIGINT, src.row_count, state.device_id);
                TcrDeviceColumn neg_p = MakeConstantColumnOnGpu(
                    Value::BIGINT(-p64), LogicalType::BIGINT, src.row_count, state.device_id);
                TcrDeviceColumn one = MakeConstantColumnOnGpu(
                    Value::BIGINT(1LL), LogicalType::BIGINT, src.row_count, state.device_id);
                TcrDeviceColumn neg_one = MakeConstantColumnOnGpu(
                    Value::BIGINT(-1LL), LogicalType::BIGINT, src.row_count, state.device_id);
                TcrDeviceColumn zero = MakeConstantColumnOnGpu(
                    Value::BIGINT(0LL), LogicalType::BIGINT, src.row_count, state.device_id);

                TcrDeviceColumn q = EvalBinaryVmOp(state, TQEX_EOP_INT_DIV, src, pcol,
                                                   LogicalType::BIGINT, TQEX_TCR_I64);
                TcrDeviceColumn r = EvalBinaryVmOp(state, TQEX_EOP_MOD, src, pcol,
                                                   LogicalType::BIGINT, TQEX_TCR_I64);
                TcrDeviceColumn r2 = EvalBinaryVmOp(state, TQEX_EOP_MULTIPLY, r, two,
                                                    LogicalType::BIGINT, TQEX_TCR_I64);
                TcrDeviceColumn pos_round = EvalBinaryVmOp(state, TQEX_EOP_GREATER_THAN_OR_EQUAL,
                                                           r2, pcol, LogicalType::BOOLEAN,
                                                           TQEX_TCR_BOOL);
                TcrDeviceColumn neg_round = EvalBinaryVmOp(state, TQEX_EOP_LESS_THAN_OR_EQUAL, r2,
                                                           neg_p, LogicalType::BOOLEAN,
                                                           TQEX_TCR_BOOL);
                TcrDeviceColumn adj_neg =
                    EvalCaseWhenVmOp(state, neg_round, neg_one, zero, LogicalType::BIGINT);
                TcrDeviceColumn adj =
                    EvalCaseWhenVmOp(state, pos_round, one, adj_neg, LogicalType::BIGINT);
                TcrDeviceColumn rounded =
                    EvalBinaryVmOp(state, TQEX_EOP_ADD, q, adj, LogicalType::BIGINT, TQEX_TCR_I64);
                if (dst_dt == TQEX_TCR_I64) {
                    rounded.logical_type = target_type;
                    return rounded;
                }
                return EvalUnaryVmOp(state, TQEX_EOP_CAST, rounded, target_type, dst_dt,
                                     TQEX_EXPR_INSTR_FLAG_CHECKED_OVERFLOW);
            }
        }

        // Exact 128-bit scale-down fallback via DuckDB cast leaf.
        unique_ptr<Expression> dummy_child = make_uniq<BoundReferenceExpression>(src_type, 0);
        unique_ptr<Expression> cast_expr =
            BoundCastExpression::AddCastToType(state.exec_ctx.client, std::move(dummy_child),
                                               target_type);
        std::vector<const TcrDeviceColumn *> ptrs;
        ptrs.push_back(&src);
        std::vector<LogicalType> types;
        types.push_back(src_type);
        return EvaluateLeafNodeViaDuckDB(state, *cast_expr, ptrs, types);
    }

    // Pure numeric / bool / date / timestamp same-kind cast directly on GPU.
    if (src.dtype == dst_dt) {
        TcrDeviceColumn res = ShareTcrColumn(src);
        res.logical_type = target_type;
        return res;
    }
    return EvalUnaryVmOp(state, TQEX_EOP_CAST, src, target_type, dst_dt,
                         TQEX_EXPR_INSTR_FLAG_CHECKED_OVERFLOW);
}

TcrDeviceColumn EvaluateExprOnGpu(TcrExecRuntimeState &state, const TcrDeviceTable &input,
                                  const Expression &expr, ExprLoweringSite site) {
    CheckNonBinaryCollationOrThrow(expr);

    if (input.row_count == 0ULL) {
        TqexTcrDType out_dt = TQEX_TCR_I64;
        if (!TryMapLogicalTypeToBridgeDType(expr.return_type, out_dt)) {
            throw NotImplementedException("Unsupported expression output type: " +
                                          expr.return_type.ToString());
        }
        return AllocateDeviceColumn(expr.return_type, out_dt, 0ULL, 0ULL, true, state.device_id);
    }

    // Trivial direct column / reference / constant shortcuts avoid unnecessary lowering overhead.
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF ||
        expr.GetExpressionClass() == ExpressionClass::BOUND_REF ||
        expr.GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
        return EvaluateExprRecursiveOnGpu(state, input, expr, site);
    }

    // Fold any pure, deterministic, zero-column-reference constant expression once on host
    // (including arithmetic constants, casts, and integral-compression wrappers over constants)
    // and materialize all `input.row_count` rows directly on GPU via Fill.
    if (state.forced_variant != "expr.e3_bytecode_vm" &&
        state.forced_variant != "expr.e4_microtile") {
        TqexTcrDType folded_dt = TQEX_TCR_I64;
        if (expr.IsFoldable() && expr.IsScalar() && !expr.IsVolatile() && !expr.HasParameter() &&
            !expr.HasSubquery() && !ContainsErrorFunction(expr) &&
            !ExprContainsColumnOrBoundRef(expr) &&
            (expr.return_type.id() == LogicalTypeId::SQLNULL ||
             TryMapLogicalTypeToBridgeDType(expr.return_type, folded_dt))) {
            Value folded_val;
            if (ExpressionExecutor::TryEvaluateScalar(state.exec_ctx.client, expr, folded_val)) {
                TcrDeviceColumn folded_col = MakeConstantColumnOnGpu(
                    folded_val, expr.return_type, input.row_count, state.device_id);
                state.RecordKernelLaunch(1ULL);
                return folded_col;
            }
        }
    }

    TcrDeviceColumn chunked_res;
    if (TryEvalChunkedFixedExprOnGpu(state, input, expr, site, chunked_res)) {
        return chunked_res;
    }

    try {
        TcrDeviceColumn fast_res;
        if (TryEvalViaExprProgramLowerer(state, input, expr, site, fast_res)) {
            return fast_res;
        }
        return EvaluateExprRecursiveOnGpu(state, input, expr, site);
    } catch (const TcrFlatVarcharOverflowException &) {
        if (TryEvalChunkedFixedExprOnGpuFallback(state, input, expr, site, chunked_res)) {
            return chunked_res;
        }
        throw;
    }
}

TcrDeviceColumn EvaluateConjunctionOnGpu(TcrExecRuntimeState &state, const TcrDeviceTable &input,
                                         const vector<unique_ptr<Expression>> &predicates,
                                         ExprLoweringSite site) {
    if (predicates.empty()) {
        return MakeConstantColumnOnGpu(Value::BOOLEAN(true), LogicalType::BOOLEAN, input.row_count,
                                       state.device_id);
    }
    if (input.row_count == 0ULL) {
        return AllocateDeviceColumn(LogicalType::BOOLEAN, TQEX_TCR_BOOL, 0ULL, 0ULL, true,
                                    state.device_id);
    }

    std::vector<const Expression *> flat_preds;
    flat_preds.reserve(predicates.size());
    for (size_t i = 0; i < predicates.size(); ++i) {
        if (predicates[i]) {
            FlattenAndPredicates(*predicates[i], flat_preds);
        }
    }
    if (flat_preds.empty()) {
        return MakeConstantColumnOnGpu(Value::BOOLEAN(true), LogicalType::BOOLEAN, input.row_count,
                                       state.device_id);
    }
    if (flat_preds.size() == 1u) {
        TcrDeviceColumn single = EvaluateExprOnGpu(state, input, *flat_preds[0], site);
        if (single.dtype != TQEX_TCR_BOOL) {
            single = CastColumnOnGpu(state, single, LogicalType::BOOLEAN);
        }
        return single;
    }

    // Selectivity- and cost-ordered PREWHERE evaluation for WHERE conjunctions on large tables:
    //   1. Classify and stably order predicates by selectivity/cost tier:
    //        Tier 0: non-boolean/non-tinyint fixed-column `=` (or small `IN`)
    //        Tier 1: fixed-column range (`>=`, `<=`, `>`, `<`, `BETWEEN`) & flag `=`
    //        Tier 2: fixed-column `<>`, `IS [NOT] NULL`, general fixed expressions
    //        Tier 3: VARCHAR predicates
    //   2. Stage A (row_count >= 262144): when a Tier-0 equality predicate precedes remaining
    //      predicates touching additional columns or VARCHAR, evaluate Tier-0 alone first; if
    //      selectivity < 12.5%, gather only columns needed by remaining predicates at surviving
    //      row IDs and scatter the final mask back into `input.row_count`.
    //   3. Stage B (row_count >= 100000): evaluate all non-VARCHAR predicates before VARCHAR
    //      predicates and gather VARCHAR only on surviving rows when selectivity < 25%.
    if (site == ExprLoweringSite::WHERE_FILTER && state.forced_variant.empty() &&
        input.row_count >= 100000ULL &&
        input.row_count <= static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        bool safe_to_reorder = true;
        std::vector<RankedConjunctionPred> ranked;
        ranked.reserve(flat_preds.size());
        for (size_t i = 0; i < flat_preds.size(); ++i) {
            const Expression *p = flat_preds[i];
            CheckNonBinaryCollationOrThrow(*p);
            if (p->IsVolatile() || p->HasSubquery() || ContainsErrorFunction(*p)) {
                safe_to_reorder = false;
                break;
            }
            ranked.push_back(ClassifyConjunctionPredicate(*p, i));
        }

        if (safe_to_reorder) {
            std::stable_sort(
                ranked.begin(), ranked.end(),
                [](const RankedConjunctionPred &a, const RankedConjunctionPred &b) {
                    if (a.tier != b.tier) return a.tier < b.tier;
                    if (a.sub_rank != b.sub_rank) return a.sub_rank < b.sub_rank;
                    return a.orig_idx < b.orig_idx;
                });

            const TcrPrimitivesApiTable &papi = GetTcrPrimitivesApi();
            auto select_mask_ids = [&](TcrDeviceColumn &mask, TcrDeviceBuffer &d_ids_out,
                                       uint64_t &surv_out) {
                if (mask.IsStoreRef()) {
                    EnsureFlatOnGpu(mask, state.device_id);
                }
                d_ids_out.Allocate(input.row_count * sizeof(uint32_t), state.device_id);
                surv_out = 0ULL;
                if (input.has_filter_bitmask && !input.filter_bitmask.Empty()) {
                    TcrDeviceBuffer mask_bits =
                        PackBoolColumnToBitmaskOnGpu(mask, state.device_id);
                    TcrDeviceBuffer combined_bits = IntersectBitmasksOnGpu(
                        mask_bits, input.filter_bitmask, input.row_count, state.device_id);
                    CheckTcrStatus(papi.select_nonzero(nullptr, combined_bits.As<uint64_t>(),
                                                       input.row_count, d_ids_out.As<uint32_t>(),
                                                       &surv_out, state.device_id),
                                   "EvaluateConjunctionOnGpu:prewhere_select_masked");
                } else {
                    CheckTcrStatus(papi.select_nonzero(mask.data.As<uint8_t>(),
                                                       mask.valid_bits.As<uint64_t>(),
                                                       input.row_count, d_ids_out.As<uint32_t>(),
                                                       &surv_out, state.device_id),
                                   "EvaluateConjunctionOnGpu:prewhere_select");
                }
                state.RecordKernelLaunch(1ULL);
            };

            auto gather_and_eval_subset = [&](const std::vector<const Expression *> &sub_preds,
                                              const TcrDeviceBuffer &d_ids, uint64_t surv,
                                              TcrDeviceColumn &sub_mask_out) -> bool {
                std::vector<uint8_t> col_needed(input.columns.size(), 0u);
                bool all_resolved = true;
                for (size_t i = 0; i < sub_preds.size() && all_resolved; ++i) {
                    CollectReferencedInputCols(*sub_preds[i], input, col_needed, all_resolved);
                }
                if (!all_resolved) {
                    return false;
                }
                TcrDeviceTable sub_table;
                sub_table.row_count = surv;
                sub_table.device_id = state.device_id;
                sub_table.bindings = input.bindings;
                sub_table.columns.resize(input.columns.size());
                try {
                    for (size_t c = 0; c < input.columns.size(); ++c) {
                        if (col_needed[c] != 0u) {
                            sub_table.columns[c] = GatherTcrColumn(
                                input.columns[c], d_ids.As<int32_t>(), surv, false,
                                state.device_id);
                            state.RecordKernelLaunch(1ULL);
                        } else {
                            sub_table.columns[c].logical_type = input.columns[c].logical_type;
                            sub_table.columns[c].dtype = input.columns[c].dtype;
                            sub_table.columns[c].row_count = surv;
                            sub_table.columns[c].device_id = state.device_id;
                        }
                    }
                } catch (const OutOfRangeException &) {
                    return false;
                }
                sub_mask_out = EvaluatePredListDirectOnGpu(state, sub_table, sub_preds, site);
                if (sub_mask_out.IsStoreRef()) {
                    EnsureFlatOnGpu(sub_mask_out, state.device_id);
                }
                if (sub_mask_out.dtype != TQEX_TCR_BOOL) {
                    sub_mask_out = CastColumnOnGpu(state, sub_mask_out, LogicalType::BOOLEAN);
                }
                return true;
            };

            // Stage A: Tier-0 equality-first short-circuit when remaining predicates read
            // additional columns or VARCHAR.
            if (input.row_count >= 262144ULL && ranked[0].tier == 0 && ranked.size() >= 2u) {
                std::vector<uint8_t> first_cols(input.columns.size(), 0u);
                std::vector<uint8_t> rest_cols(input.columns.size(), 0u);
                bool first_res = true;
                bool rest_res = true;
                CollectReferencedInputCols(*ranked[0].expr, input, first_cols, first_res);
                bool any_rest_varchar = false;
                for (size_t i = 1u; i < ranked.size(); ++i) {
                    if (ranked[i].tier == 3) {
                        any_rest_varchar = true;
                    }
                    CollectReferencedInputCols(*ranked[i].expr, input, rest_cols, rest_res);
                }
                bool rest_reads_extra_col = any_rest_varchar;
                if (!rest_reads_extra_col && first_res && rest_res) {
                    for (size_t c = 0u; c < input.columns.size(); ++c) {
                        if (rest_cols[c] != 0u && first_cols[c] == 0u) {
                            rest_reads_extra_col = true;
                            break;
                        }
                    }
                }

                if (rest_reads_extra_col) {
                    TcrDeviceColumn first_mask =
                        EvaluateExprOnGpu(state, input, *ranked[0].expr, site);
                    if (first_mask.dtype != TQEX_TCR_BOOL) {
                        first_mask = CastColumnOnGpu(state, first_mask, LogicalType::BOOLEAN);
                    }
                    TcrDeviceBuffer d_surv_ids;
                    uint64_t surviving = 0ULL;
                    select_mask_ids(first_mask, d_surv_ids, surviving);

                    if (surviving == 0ULL) {
                        return MakeConstantColumnOnGpu(Value::BOOLEAN(false), LogicalType::BOOLEAN,
                                                       input.row_count, state.device_id);
                    }

                    std::vector<const Expression *> rem_fixed;
                    std::vector<const Expression *> rem_varchar;
                    rem_fixed.reserve(ranked.size() - 1u);
                    rem_varchar.reserve(ranked.size() - 1u);
                    for (size_t i = 1u; i < ranked.size(); ++i) {
                        if (ranked[i].tier == 3) {
                            rem_varchar.push_back(ranked[i].expr);
                        } else {
                            rem_fixed.push_back(ranked[i].expr);
                        }
                    }

                    if (surviving * 8ULL < input.row_count) {
                        if (rem_varchar.empty()) {
                            TcrDeviceColumn sub_mask;
                            if (gather_and_eval_subset(rem_fixed, d_surv_ids, surviving,
                                                       sub_mask)) {
                                TcrDeviceColumn out_mask;
                                if (TryScatterBoolMaskOnGpu(sub_mask, d_surv_ids.As<uint32_t>(),
                                                            surviving, input.row_count,
                                                            state.device_id, out_mask)) {
                                    state.RecordKernelLaunch(1ULL);
                                    return out_mask;
                                }
                            }
                        } else if (rem_fixed.empty()) {
                            TcrDeviceColumn sub_v_mask;
                            if (gather_and_eval_subset(rem_varchar, d_surv_ids, surviving,
                                                       sub_v_mask)) {
                                TcrDeviceColumn out_mask;
                                if (TryScatterBoolMaskOnGpu(sub_v_mask, d_surv_ids.As<uint32_t>(),
                                                            surviving, input.row_count,
                                                            state.device_id, out_mask)) {
                                    state.RecordKernelLaunch(1ULL);
                                    return out_mask;
                                }
                            }
                        } else {
                            // Two-stage cascade: evaluate remaining fixed predicates on `surviving`
                            // rows first, compact again, and gather VARCHAR only on final survivors.
                            TcrDeviceColumn sub_fixed_mask;
                            if (gather_and_eval_subset(rem_fixed, d_surv_ids, surviving,
                                                       sub_fixed_mask)) {
                                TcrDeviceBuffer d_sub_ids(surviving * sizeof(uint32_t),
                                                          state.device_id);
                                uint64_t surv2 = 0ULL;
                                CheckTcrStatus(
                                    papi.select_nonzero(sub_fixed_mask.data.As<uint8_t>(),
                                                        sub_fixed_mask.valid_bits.As<uint64_t>(),
                                                        surviving, d_sub_ids.As<uint32_t>(),
                                                        &surv2, state.device_id),
                                    "EvaluateConjunctionOnGpu:prewhere_stage2_select");
                                state.RecordKernelLaunch(1ULL);
                                if (surv2 == 0ULL) {
                                    return MakeConstantColumnOnGpu(Value::BOOLEAN(false),
                                                                   LogicalType::BOOLEAN,
                                                                   input.row_count,
                                                                   state.device_id);
                                }
                                TcrDeviceBuffer d_surv2_ids(surv2 * sizeof(uint32_t),
                                                            state.device_id);
                                TqexTcrColumnView src_ids_v;
                                std::memset(&src_ids_v, 0, sizeof(src_ids_v));
                                src_ids_v.data = d_surv_ids.Data();
                                src_ids_v.row_count = surviving;
                                src_ids_v.dtype = TQEX_TCR_U32;
                                src_ids_v.storage_kind = TQEX_TCR_STORAGE_FLAT;
                                TqexTcrColumnView dst_ids_v;
                                std::memset(&dst_ids_v, 0, sizeof(dst_ids_v));
                                dst_ids_v.data = d_surv2_ids.Data();
                                dst_ids_v.row_count = surv2;
                                dst_ids_v.dtype = TQEX_TCR_U32;
                                dst_ids_v.storage_kind = TQEX_TCR_STORAGE_FLAT;
                                CheckTcrStatus(papi.gather(&src_ids_v, d_sub_ids.As<int32_t>(),
                                                           surv2, 0u, &dst_ids_v, state.device_id),
                                               "EvaluateConjunctionOnGpu:prewhere_stage2_map_ids");
                                state.RecordKernelLaunch(1ULL);

                                TcrDeviceColumn sub_v_mask;
                                if (gather_and_eval_subset(rem_varchar, d_surv2_ids, surv2,
                                                           sub_v_mask)) {
                                    TcrDeviceColumn out_mask;
                                    if (TryScatterBoolMaskOnGpu(
                                            sub_v_mask, d_surv2_ids.As<uint32_t>(), surv2,
                                            input.row_count, state.device_id, out_mask)) {
                                        state.RecordKernelLaunch(1ULL);
                                        return out_mask;
                                    }
                                }
                                // VARCHAR gather exceeded 4 GiB or scatter unavailable: scatter
                                // fixed mask and AND with full VARCHAR evaluation (zero duplicate
                                // fixed predicate work).
                                TcrDeviceColumn fixed_full_mask;
                                if (TryScatterBoolMaskOnGpu(sub_fixed_mask,
                                                            d_surv_ids.As<uint32_t>(), surviving,
                                                            input.row_count, state.device_id,
                                                            fixed_full_mask)) {
                                    state.RecordKernelLaunch(1ULL);
                                    TcrDeviceColumn exp_mask = EvaluatePredListDirectOnGpu(
                                        state, input, rem_varchar, site);
                                    return EvalBinaryVmOp(state, TQEX_EOP_AND, fixed_full_mask,
                                                          exp_mask, LogicalType::BOOLEAN,
                                                          TQEX_TCR_BOOL);
                                }
                            }
                        }
                    }

                    // Tier-0 selectivity >= 12.5% (or subset gather declined): reuse `first_mask`
                    // without re-evaluating `ranked[0]`.
                    if (rem_fixed.empty()) {
                        if (surviving < input.row_count / 4ULL) {
                            TcrDeviceColumn sub_v_mask;
                            if (gather_and_eval_subset(rem_varchar, d_surv_ids, surviving,
                                                       sub_v_mask)) {
                                TcrDeviceColumn out_mask;
                                if (TryScatterBoolMaskOnGpu(sub_v_mask, d_surv_ids.As<uint32_t>(),
                                                            surviving, input.row_count,
                                                            state.device_id, out_mask)) {
                                    state.RecordKernelLaunch(1ULL);
                                    return out_mask;
                                }
                            }
                        }
                        TcrDeviceColumn exp_mask =
                            EvaluatePredListDirectOnGpu(state, input, rem_varchar, site);
                        return EvalBinaryVmOp(state, TQEX_EOP_AND, first_mask, exp_mask,
                                              LogicalType::BOOLEAN, TQEX_TCR_BOOL);
                    }

                    TcrDeviceColumn rem_fixed_mask =
                        EvaluatePredListDirectOnGpu(state, input, rem_fixed, site);
                    TcrDeviceColumn cheap_mask = EvalBinaryVmOp(
                        state, TQEX_EOP_AND, first_mask, rem_fixed_mask, LogicalType::BOOLEAN,
                        TQEX_TCR_BOOL);
                    if (rem_varchar.empty()) {
                        return cheap_mask;
                    }

                    TcrDeviceBuffer d_cheap_ids;
                    uint64_t cheap_surv = 0ULL;
                    select_mask_ids(cheap_mask, d_cheap_ids, cheap_surv);
                    if (cheap_surv == 0ULL) {
                        return MakeConstantColumnOnGpu(Value::BOOLEAN(false), LogicalType::BOOLEAN,
                                                       input.row_count, state.device_id);
                    }
                    if (cheap_surv < input.row_count / 4ULL) {
                        TcrDeviceColumn sub_v_mask;
                        if (gather_and_eval_subset(rem_varchar, d_cheap_ids, cheap_surv,
                                                   sub_v_mask)) {
                            TcrDeviceColumn out_mask;
                            if (TryScatterBoolMaskOnGpu(sub_v_mask, d_cheap_ids.As<uint32_t>(),
                                                        cheap_surv, input.row_count,
                                                        state.device_id, out_mask)) {
                                state.RecordKernelLaunch(1ULL);
                                return out_mask;
                            }
                        }
                    }
                    TcrDeviceColumn exp_mask =
                        EvaluatePredListDirectOnGpu(state, input, rem_varchar, site);
                    return EvalBinaryVmOp(state, TQEX_EOP_AND, cheap_mask, exp_mask,
                                          LogicalType::BOOLEAN, TQEX_TCR_BOOL);
                }
            }

            // Stage B: Cheap non-VARCHAR vs expensive VARCHAR PREWHERE (in selectivity order).
            std::vector<const Expression *> cheap_preds;
            std::vector<const Expression *> expensive_preds;
            cheap_preds.reserve(ranked.size());
            expensive_preds.reserve(ranked.size());
            for (size_t i = 0; i < ranked.size(); ++i) {
                if (ranked[i].tier == 3) {
                    expensive_preds.push_back(ranked[i].expr);
                } else {
                    cheap_preds.push_back(ranked[i].expr);
                }
            }

            if (!cheap_preds.empty() && !expensive_preds.empty()) {
                TcrDeviceColumn cheap_mask =
                    EvaluatePredListDirectOnGpu(state, input, cheap_preds, site);
                TcrDeviceBuffer d_surv_ids;
                uint64_t surviving = 0ULL;
                select_mask_ids(cheap_mask, d_surv_ids, surviving);

                if (surviving == 0ULL) {
                    return MakeConstantColumnOnGpu(Value::BOOLEAN(false), LogicalType::BOOLEAN,
                                                   input.row_count, state.device_id);
                }

                if (surviving < input.row_count / 4ULL) {
                    TcrDeviceColumn sub_mask;
                    if (gather_and_eval_subset(expensive_preds, d_surv_ids, surviving, sub_mask)) {
                        TcrDeviceColumn out_mask;
                        if (TryScatterBoolMaskOnGpu(sub_mask, d_surv_ids.As<uint32_t>(), surviving,
                                                    input.row_count, state.device_id, out_mask)) {
                            state.RecordKernelLaunch(1ULL);
                            return out_mask;
                        }
                    }
                }

                TcrDeviceColumn exp_mask =
                    EvaluatePredListDirectOnGpu(state, input, expensive_preds, site);
                return EvalBinaryVmOp(state, TQEX_EOP_AND, cheap_mask, exp_mask,
                                      LogicalType::BOOLEAN, TQEX_TCR_BOOL);
            }

            std::vector<const Expression *> ordered_preds;
            ordered_preds.reserve(ranked.size());
            for (size_t i = 0; i < ranked.size(); ++i) {
                ordered_preds.push_back(ranked[i].expr);
            }
            return EvaluatePredListDirectOnGpu(state, input, ordered_preds, site);
        }
    }

    return EvaluatePredListDirectOnGpu(state, input, flat_preds, site);
}

// Evaluates a WHERE conjunction directly into compacted surviving `uint32_t` row IDs
// (`d_surv_ids_out`, `surviving_out`) using selectivity-ordered PREWHERE cascades and optional
// ZoneMap-clamped candidate row IDs (`d_init_row_ids_or_null`), avoiding 100M-row BOOL scatter
// and redundant second `select_nonzero` passes on selective multi-predicate scans.
bool TryEvaluateConjunctionToRowIdsOnGpu(TcrExecRuntimeState &state, const TcrDeviceTable &input,
                                         const vector<unique_ptr<Expression>> &predicates,
                                         ExprLoweringSite site,
                                         const TcrDeviceBuffer *d_init_row_ids_or_null,
                                         uint64_t init_row_count,
                                         TcrDeviceBuffer &d_surv_ids_out,
                                         uint64_t &surviving_out) {
    surviving_out = 0ULL;
    d_surv_ids_out.Reset();

    if (site != ExprLoweringSite::WHERE_FILTER || !state.forced_variant.empty() ||
        input.has_filter_bitmask || input.row_count == 0ULL ||
        input.row_count > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) ||
        predicates.empty()) {
        return false;
    }

    std::vector<const Expression *> flat_preds;
    flat_preds.reserve(predicates.size());
    for (size_t i = 0u; i < predicates.size(); ++i) {
        if (predicates[i]) {
            FlattenAndPredicates(*predicates[i], flat_preds);
        }
    }
    if (flat_preds.empty()) {
        return false;
    }

    const bool has_init_ids = (d_init_row_ids_or_null != nullptr);
    if (!has_init_ids && (input.row_count < 100000ULL || flat_preds.size() < 2u)) {
        return false;
    }
    if (has_init_ids && init_row_count == 0ULL) {
        return true;
    }

    std::vector<RankedConjunctionPred> ranked;
    ranked.reserve(flat_preds.size());
    for (size_t i = 0u; i < flat_preds.size(); ++i) {
        const Expression *p = flat_preds[i];
        CheckNonBinaryCollationOrThrow(*p);
        if (p->IsVolatile() || p->HasSubquery() || ContainsErrorFunction(*p)) {
            return false;
        }
        ranked.push_back(ClassifyConjunctionPredicate(*p, i));
    }

    std::stable_sort(ranked.begin(), ranked.end(),
                     [](const RankedConjunctionPred &a, const RankedConjunctionPred &b) {
                         if (a.tier != b.tier) return a.tier < b.tier;
                         if (a.sub_rank != b.sub_rank) return a.sub_rank < b.sub_rank;
                         return a.orig_idx < b.orig_idx;
                     });

    const TcrPrimitivesApiTable &papi = GetTcrPrimitivesApi();

    auto select_mask_ids = [&](TcrDeviceColumn &mask, uint64_t n_rows, TcrDeviceBuffer &d_ids_out,
                               uint64_t &surv_out) {
        if (mask.IsStoreRef()) {
            EnsureFlatOnGpu(mask, state.device_id);
        }
        if (mask.dtype != TQEX_TCR_BOOL) {
            mask = CastColumnOnGpu(state, mask, LogicalType::BOOLEAN);
        }
        d_ids_out.Allocate(n_rows * sizeof(uint32_t), state.device_id);
        surv_out = 0ULL;
        CheckTcrStatus(papi.select_nonzero(mask.data.As<uint8_t>(), mask.valid_bits.As<uint64_t>(),
                                           n_rows, d_ids_out.As<uint32_t>(), &surv_out,
                                           state.device_id),
                       "TryEvaluateConjunctionToRowIdsOnGpu:select_nonzero");
        state.RecordKernelLaunch(1ULL);
    };

    auto map_sub_ids = [&](const TcrDeviceBuffer &d_base_ids, uint64_t base_count,
                           const TcrDeviceBuffer &d_sub_ids, uint64_t sub_count,
                           TcrDeviceBuffer &d_mapped_out) {
        if (sub_count == 0ULL) {
            d_mapped_out.Reset();
            return;
        }
        d_mapped_out.Allocate(sub_count * sizeof(uint32_t), state.device_id);
        TqexTcrColumnView src_ids_v;
        std::memset(&src_ids_v, 0, sizeof(src_ids_v));
        src_ids_v.data = d_base_ids.Data();
        src_ids_v.row_count = base_count;
        src_ids_v.dtype = TQEX_TCR_U32;
        src_ids_v.storage_kind = TQEX_TCR_STORAGE_FLAT;

        TqexTcrColumnView dst_ids_v;
        std::memset(&dst_ids_v, 0, sizeof(dst_ids_v));
        dst_ids_v.data = d_mapped_out.Data();
        dst_ids_v.row_count = sub_count;
        dst_ids_v.dtype = TQEX_TCR_U32;
        dst_ids_v.storage_kind = TQEX_TCR_STORAGE_FLAT;

        CheckTcrStatus(papi.gather(&src_ids_v, d_sub_ids.As<int32_t>(), sub_count, 0u, &dst_ids_v,
                                   state.device_id),
                       "TryEvaluateConjunctionToRowIdsOnGpu:map_ids");
        state.RecordKernelLaunch(1ULL);
    };

    auto gather_and_eval_subset = [&](const std::vector<const Expression *> &sub_preds,
                                      const TcrDeviceBuffer &d_ids, uint64_t surv,
                                      TcrDeviceColumn &sub_mask_out) -> bool {
        std::vector<uint8_t> col_needed(input.columns.size(), 0u);
        bool all_resolved = true;
        for (size_t i = 0u; i < sub_preds.size() && all_resolved; ++i) {
            CollectReferencedInputCols(*sub_preds[i], input, col_needed, all_resolved);
        }
        if (!all_resolved) {
            return false;
        }
        TcrDeviceTable sub_table;
        sub_table.row_count = surv;
        sub_table.device_id = state.device_id;
        sub_table.bindings = input.bindings;
        sub_table.columns.resize(input.columns.size());
        try {
            for (size_t c = 0u; c < input.columns.size(); ++c) {
                if (col_needed[c] != 0u) {
                    sub_table.columns[c] = GatherTcrColumn(input.columns[c], d_ids.As<int32_t>(),
                                                           surv, false, state.device_id);
                    state.RecordKernelLaunch(1ULL);
                } else {
                    sub_table.columns[c].logical_type = input.columns[c].logical_type;
                    sub_table.columns[c].dtype = input.columns[c].dtype;
                    sub_table.columns[c].row_count = surv;
                    sub_table.columns[c].device_id = state.device_id;
                }
            }
        } catch (const OutOfRangeException &) {
            return false;
        }
        sub_mask_out = EvaluatePredListDirectOnGpu(state, sub_table, sub_preds, site);
        if (sub_mask_out.IsStoreRef()) {
            EnsureFlatOnGpu(sub_mask_out, state.device_id);
        }
        if (sub_mask_out.dtype != TQEX_TCR_BOOL) {
            sub_mask_out = CastColumnOnGpu(state, sub_mask_out, LogicalType::BOOLEAN);
        }
        return true;
    };

    auto filter_subset_in_place = [&](const std::vector<const Expression *> &sub_preds,
                                      TcrDeviceBuffer &cur_ids, uint64_t &cur_count) -> bool {
        if (sub_preds.empty() || cur_count == 0ULL) {
            return true;
        }
        TcrDeviceColumn sub_mask;
        if (!gather_and_eval_subset(sub_preds, cur_ids, cur_count, sub_mask)) {
            return false;
        }
        TcrDeviceBuffer d_sub_ids;
        uint64_t next_count = 0ULL;
        select_mask_ids(sub_mask, cur_count, d_sub_ids, next_count);
        if (next_count == 0ULL) {
            cur_ids.Reset();
            cur_count = 0ULL;
            return true;
        }
        if (next_count == cur_count) {
            return true;
        }
        TcrDeviceBuffer mapped;
        map_sub_ids(cur_ids, cur_count, d_sub_ids, next_count, mapped);
        cur_ids = std::move(mapped);
        cur_count = next_count;
        return true;
    };

    // Case 1: ZoneMap-clamped candidate row IDs supplied by caller.
    if (has_init_ids) {
        TcrDeviceBuffer cur_ids = d_init_row_ids_or_null->Share();
        uint64_t cur_count = init_row_count;

        if (ranked.size() == 1u) {
            std::vector<const Expression *> single_pred(1u, ranked[0].expr);
            if (!filter_subset_in_place(single_pred, cur_ids, cur_count)) {
                return false;
            }
            d_surv_ids_out = std::move(cur_ids);
            surviving_out = cur_count;
            return true;
        }

        size_t start_idx = 0u;
        if (ranked[0].tier == 0) {
            std::vector<const Expression *> first_pred(1u, ranked[0].expr);
            if (!filter_subset_in_place(first_pred, cur_ids, cur_count)) {
                return false;
            }
            if (cur_count == 0ULL) {
                surviving_out = 0ULL;
                return true;
            }
            start_idx = 1u;
        }

        std::vector<const Expression *> rem_fixed;
        std::vector<const Expression *> rem_varchar;
        rem_fixed.reserve(ranked.size() - start_idx);
        rem_varchar.reserve(ranked.size() - start_idx);
        for (size_t i = start_idx; i < ranked.size(); ++i) {
            if (ranked[i].tier == 3) {
                rem_varchar.push_back(ranked[i].expr);
            } else {
                rem_fixed.push_back(ranked[i].expr);
            }
        }
        if (!filter_subset_in_place(rem_fixed, cur_ids, cur_count)) {
            return false;
        }
        if (cur_count == 0ULL) {
            surviving_out = 0ULL;
            return true;
        }
        if (!filter_subset_in_place(rem_varchar, cur_ids, cur_count)) {
            return false;
        }
        d_surv_ids_out = std::move(cur_ids);
        surviving_out = cur_count;
        return true;
    }

    // Case 2: Full-table selective cascade directly into compacted surviving row IDs.
    // Stage A: Tier-0 non-flag equality-first short-circuit.
    if (input.row_count >= 262144ULL && ranked[0].tier == 0 && ranked.size() >= 2u) {
        std::vector<uint8_t> first_cols(input.columns.size(), 0u);
        std::vector<uint8_t> rest_cols(input.columns.size(), 0u);
        bool first_res = true;
        bool rest_res = true;
        CollectReferencedInputCols(*ranked[0].expr, input, first_cols, first_res);
        bool any_rest_varchar = false;
        for (size_t i = 1u; i < ranked.size(); ++i) {
            if (ranked[i].tier == 3) {
                any_rest_varchar = true;
            }
            CollectReferencedInputCols(*ranked[i].expr, input, rest_cols, rest_res);
        }
        bool rest_reads_extra_col = any_rest_varchar;
        if (!rest_reads_extra_col && first_res && rest_res) {
            for (size_t c = 0u; c < input.columns.size(); ++c) {
                if (rest_cols[c] != 0u && first_cols[c] == 0u) {
                    rest_reads_extra_col = true;
                    break;
                }
            }
        }

        if (rest_reads_extra_col) {
            TcrDeviceColumn first_mask = EvaluateExprOnGpu(state, input, *ranked[0].expr, site);
            TcrDeviceBuffer d_cur_ids;
            uint64_t cur_surv = 0ULL;
            select_mask_ids(first_mask, input.row_count, d_cur_ids, cur_surv);
            if (cur_surv == 0ULL) {
                surviving_out = 0ULL;
                return true;
            }

            std::vector<const Expression *> rem_fixed;
            std::vector<const Expression *> rem_varchar;
            rem_fixed.reserve(ranked.size() - 1u);
            rem_varchar.reserve(ranked.size() - 1u);
            for (size_t i = 1u; i < ranked.size(); ++i) {
                if (ranked[i].tier == 3) {
                    rem_varchar.push_back(ranked[i].expr);
                } else {
                    rem_fixed.push_back(ranked[i].expr);
                }
            }

            if (cur_surv * 8ULL < input.row_count) {
                if (filter_subset_in_place(rem_fixed, d_cur_ids, cur_surv)) {
                    if (cur_surv == 0ULL) {
                        surviving_out = 0ULL;
                        return true;
                    }
                    if (rem_varchar.empty()) {
                        d_surv_ids_out = std::move(d_cur_ids);
                        surviving_out = cur_surv;
                        return true;
                    }
                    if (filter_subset_in_place(rem_varchar, d_cur_ids, cur_surv)) {
                        d_surv_ids_out = std::move(d_cur_ids);
                        surviving_out = cur_surv;
                        return true;
                    }
                }
            }

            // Tier-0 selectivity >= 12.5% (or subset gather declined): reuse `first_mask` without
            // re-evaluating `ranked[0]`.
            if (rem_fixed.empty()) {
                if (cur_surv < input.row_count / 4ULL &&
                    filter_subset_in_place(rem_varchar, d_cur_ids, cur_surv)) {
                    d_surv_ids_out = std::move(d_cur_ids);
                    surviving_out = cur_surv;
                    return true;
                }
                TcrDeviceColumn exp_mask =
                    EvaluatePredListDirectOnGpu(state, input, rem_varchar, site);
                TcrDeviceColumn final_mask = EvalBinaryVmOp(
                    state, TQEX_EOP_AND, first_mask, exp_mask, LogicalType::BOOLEAN, TQEX_TCR_BOOL);
                select_mask_ids(final_mask, input.row_count, d_surv_ids_out, surviving_out);
                return true;
            }

            TcrDeviceColumn rem_fixed_mask =
                EvaluatePredListDirectOnGpu(state, input, rem_fixed, site);
            TcrDeviceColumn cheap_mask = EvalBinaryVmOp(
                state, TQEX_EOP_AND, first_mask, rem_fixed_mask, LogicalType::BOOLEAN,
                TQEX_TCR_BOOL);
            if (rem_varchar.empty()) {
                select_mask_ids(cheap_mask, input.row_count, d_surv_ids_out, surviving_out);
                return true;
            }
            TcrDeviceBuffer d_cheap_ids;
            uint64_t cheap_surv = 0ULL;
            select_mask_ids(cheap_mask, input.row_count, d_cheap_ids, cheap_surv);
            if (cheap_surv == 0ULL) {
                surviving_out = 0ULL;
                return true;
            }
            if (cheap_surv < input.row_count / 4ULL &&
                filter_subset_in_place(rem_varchar, d_cheap_ids, cheap_surv)) {
                d_surv_ids_out = std::move(d_cheap_ids);
                surviving_out = cheap_surv;
                return true;
            }
            TcrDeviceColumn exp_mask =
                EvaluatePredListDirectOnGpu(state, input, rem_varchar, site);
            TcrDeviceColumn final_mask = EvalBinaryVmOp(state, TQEX_EOP_AND, cheap_mask, exp_mask,
                                                        LogicalType::BOOLEAN, TQEX_TCR_BOOL);
            select_mask_ids(final_mask, input.row_count, d_surv_ids_out, surviving_out);
            return true;
        }
    }

    // Stage B: Cheap non-VARCHAR vs expensive VARCHAR cascade directly into surviving row IDs.
    std::vector<const Expression *> cheap_preds;
    std::vector<const Expression *> expensive_preds;
    cheap_preds.reserve(ranked.size());
    expensive_preds.reserve(ranked.size());
    for (size_t i = 0u; i < ranked.size(); ++i) {
        if (ranked[i].tier == 3) {
            expensive_preds.push_back(ranked[i].expr);
        } else {
            cheap_preds.push_back(ranked[i].expr);
        }
    }
    if (!cheap_preds.empty() && !expensive_preds.empty()) {
        TcrDeviceColumn cheap_mask = EvaluatePredListDirectOnGpu(state, input, cheap_preds, site);
        TcrDeviceBuffer d_cheap_ids;
        uint64_t cheap_surv = 0ULL;
        select_mask_ids(cheap_mask, input.row_count, d_cheap_ids, cheap_surv);
        if (cheap_surv == 0ULL) {
            surviving_out = 0ULL;
            return true;
        }
        if (cheap_surv < input.row_count / 4ULL &&
            filter_subset_in_place(expensive_preds, d_cheap_ids, cheap_surv)) {
            d_surv_ids_out = std::move(d_cheap_ids);
            surviving_out = cheap_surv;
            return true;
        }
        TcrDeviceColumn exp_mask = EvaluatePredListDirectOnGpu(state, input, expensive_preds, site);
        TcrDeviceColumn final_mask = EvalBinaryVmOp(state, TQEX_EOP_AND, cheap_mask, exp_mask,
                                                    LogicalType::BOOLEAN, TQEX_TCR_BOOL);
        select_mask_ids(final_mask, input.row_count, d_surv_ids_out, surviving_out);
        return true;
    }

    return false;
}

bool TryLowerJoinResidualProgram(const Expression &predicate, const TcrDeviceTable &build_table,
                                 const TcrDeviceTable &probe_table,
                                 TqexExprProgramDesc &prog_out) {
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
        lowered.produces_varchar || lowered.program.output_dtype != TQEX_TCR_BOOL ||
        lowered.program.max_live_regs > TQEX_EXPR_MAX_REGISTERS) {
        return false;
    }

    // Remap every TQEX_EOP_COLUMN src0_reg to combined table layout:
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
        TqexExprInstr &ins = prog_out.instructions[pc];
        if (ins.opcode == TQEX_EOP_STRING_PRED_REF) {
            return false;
        }
        if (ins.opcode == TQEX_EOP_COLUMN) {
            if (ins.src0_reg >= remap.size()) {
                return false;
            }
            ins.src0_reg = remap[ins.src0_reg];
        }
    }
    prog_out.num_inputs = static_cast<uint8_t>(total_cols);
    return true;
}

} // namespace tqex
} // namespace duckdb
