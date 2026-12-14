// SPDX-License-Identifier: Apache-2.0
// Zero-LibTorch GPU expression evaluator (E1..E4 + S1..S5) over libtqex_rocm_fast.so.
// Evaluates DuckDB bound expression DAGs on GPU TcrDeviceTable inputs, preserving
// exact DuckDB 1.3.0 DECIMAL rescaling, 3-valued NULL semantics, checked integer/decimal
// overflow, and mandatory non-binary VARCHAR collation fail-closed guards.
// Strict -std=c++11.

#include "runtime/tcr_expr_eval.hpp"
#include "runtime/tcr_tzdb_resident_scan.hpp"

#include "planner/fragment_tpch_ops.hpp"

#include "duckdb/common/allocator.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/common/types/decimal.hpp"
#include "duckdb/common/types/hugeint.hpp"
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
        if (ce.try_cast || !ce.child) {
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
            return true;
        }
        return RequiresRecursiveGpuEval(*ce.child);
    }
    case ExpressionClass::BOUND_FUNCTION: {
        const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
        const std::string lname = StringUtil::Lower(fn.function.name);
        if (lname == "substring" || lname == "substr") {
            return true;
        }
        if (fn.return_type.id() == LogicalTypeId::DECIMAL && lname == "/") {
            return true;
        }
        if (fn.return_type.id() == LogicalTypeId::HUGEINT) {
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
            return true;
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
        if (op.GetExpressionType() == ExpressionType::COMPARE_IN ||
            op.GetExpressionType() == ExpressionType::COMPARE_NOT_IN) {
            return true;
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

    uint64_t varchar_cap =
        (out_dtype == TQEX_TCR_VARCHAR) ? std::max<uint64_t>(16ULL, src_col.byte_count) : 0ULL;

    for (int attempt = 0; attempt < 2; ++attempt) {
        TcrDeviceColumn dst = AllocateDeviceColumn(out_ltype, out_dtype, src_col.row_count,
                                                   varchar_cap, true, state.device_id);
        const TqexTcrColumnView src_view = src_col.MakeView();
        TqexTcrColumnView dst_view = dst.MakeMutableView();
        const bool is_compressed_src =
            (src_view.storage_kind == TQEX_TCR_STORAGE_VARCHAR_NATIVE_REF ||
             src_view.storage_kind == TQEX_TCR_STORAGE_VARCHAR_DICT_REF);
        const bool want_capture_v2 =
            (op.op_kind == TQEX_STR_OP_HOST_EXTRACT && op.has_capture_spec);
        int32_t rc = TQEX_STRING_ERR_UNSUPPORTED_OP;
        if (is_compressed_src) {
            if (want_capture_v2) {
                if (api.string_eval_compressed_v2 != nullptr) {
                    rc = api.string_eval_compressed_v2(
                        &src_view, static_cast<int32_t>(op.op_kind), pat_ptr, slice_ptr,
                        &op.capture_spec, &dst_view, state.device_id);
                } else if (op.is_default_url_capture && api.string_eval_compressed != nullptr) {
                    rc = api.string_eval_compressed(
                        &src_view, static_cast<int32_t>(op.op_kind), pat_ptr, slice_ptr,
                        &dst_view, state.device_id);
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
                } else if (op.is_default_url_capture && api.string_tcr_flat_eval != nullptr) {
                    rc = api.string_tcr_flat_eval(
                        &src_view, static_cast<int32_t>(op.op_kind), pat_ptr, slice_ptr,
                        &dst_view, state.device_id);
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
        if (rc == TQEX_STRING_ERR_BUFFER_TOO_SMALL && out_dtype == TQEX_TCR_VARCHAR &&
            attempt == 0) {
            varchar_cap = std::max<uint64_t>(dst_view.byte_count, varchar_cap * 2ULL);
            continue;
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
    for (uint64_t off = 0ULL; off < total_rows; off += batch_cap) {
        const uint64_t batch = std::min<uint64_t>(batch_cap, total_rows - off);
        if (!in_types.empty()) {
            in_chunk.Reset();
            for (size_t c = 0; c < child_cols.size(); ++c) {
                DownloadTcrColumnToVector(*child_cols[c], off, batch, state.device_id,
                                          in_chunk.data[c]);
            }
            in_chunk.SetCardinality(static_cast<idx_t>(batch));
        } else {
            in_chunk.SetCardinality(static_cast<idx_t>(batch));
        }
        out_chunk.Reset();
        executor.Execute(in_chunk, out_chunk);
        out_coll.Append(append_state, out_chunk);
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

// Attempts single-program GPU evaluation via ExprProgramLowerer + S2 string rewrite.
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

    // Pre-evaluate every TQEX_EOP_STRING_PRED_REF via GPU S2 and rewrite it to TQEX_EOP_COLUMN.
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
            // Pointer stability: collect pointers after loop or reserve above (reserved!).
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
            out_col.logical_type = expr.return_type;
            return true;
        }
    }

    if (input_ptrs.empty()) {
        return false;
    }

    out_col = RunCompiledProgramOnGpu(state, prog, input_ptrs, expr.return_type,
                                      lowered.recommended_expr_variant);
    return true;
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

    // 1. GPU S2 String operations (works on arbitrary computed child expressions!).
    if ((lname == "~~" || lname == "!~~" || lname == "prefix" || lname == "suffix" ||
         lname == "contains") &&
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
            if (lname == "~~" || lname == "!~~") {
                int32_t pfail = 0;
                std::string perr;
                if (ExprProgramLowerer::ParseLikePattern(pat, lname == "!~~", false, sop, pfail,
                                                         perr)) {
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
            sop.is_default_url_capture = IsDefaultUrlCaptureSpec(cap_spec);
            TcrDeviceColumn res = EvaluateStringOpOnGpu(state, sop, hay);
            res.logical_type = fn.return_type;
            return res;
        }
    }

    // 2. Temporal EXTRACT YEAR / HOUR / MINUTE, to_timestamp(DOUBLE), date_diff, and DATE_TRUNC on GPU.
    if ((lname == "date_diff" || lname == "datediff") && fn.children.size() == 3 &&
        fn.return_type.id() == LogicalTypeId::BIGINT) {
        bool u_null = false;
        std::string unit;
        const LogicalTypeId t1 = fn.children[1]->return_type.id();
        const LogicalTypeId t2 = fn.children[2]->return_type.id();
        if (TryExtractConstString(*fn.children[0], u_null, unit) && !u_null && t1 == t2 &&
            (t1 == LogicalTypeId::TIMESTAMP || t1 == LogicalTypeId::TIMESTAMP_TZ)) {
            TcrDeviceColumn s_col = EvaluateExprOnGpu(state, input, *fn.children[1], site);
            TcrDeviceColumn e_col = EvaluateExprOnGpu(state, input, *fn.children[2], site);
            TcrDeviceColumn diff_out;
            if (TryEvaluateGpuDateDiff(state, unit, s_col, e_col, fn.return_type, diff_out)) {
                return diff_out;
            }
            // Fail closed via DuckDB leaf evaluation without re-evaluating children.
            TcrDeviceColumn u_col = EvaluateExprOnGpu(state, input, *fn.children[0], site);
            std::vector<const TcrDeviceColumn *> ptrs;
            ptrs.push_back(&u_col);
            ptrs.push_back(&s_col);
            ptrs.push_back(&e_col);
            std::vector<LogicalType> types;
            types.push_back(fn.children[0]->return_type);
            types.push_back(fn.children[1]->return_type);
            types.push_back(fn.children[2]->return_type);
            return EvaluateLeafNodeViaDuckDB(state, fn, ptrs, types);
        }
    }
    if (lname == "to_timestamp" && fn.children.size() == 1 &&
        fn.children[0]->return_type.id() == LogicalTypeId::DOUBLE &&
        fn.return_type.id() == LogicalTypeId::TIMESTAMP_TZ) {
        TcrDeviceColumn child = EvaluateExprOnGpu(state, input, *fn.children[0], site);
        TcrDeviceColumn ts_out;
        if (TryEvaluateGpuToTimestampSec(state, child, fn.return_type, ts_out)) {
            return ts_out;
        }
        std::vector<const TcrDeviceColumn *> ptrs;
        ptrs.push_back(&child);
        std::vector<LogicalType> types;
        types.push_back(fn.children[0]->return_type);
        return EvaluateLeafNodeViaDuckDB(state, fn, ptrs, types);
    }
    if (lname == "hour" && fn.children.size() == 1) {
        const LogicalTypeId cid = fn.children[0]->return_type.id();
        if (cid == LogicalTypeId::TIMESTAMP || cid == LogicalTypeId::TIMESTAMP_TZ) {
            TcrDeviceColumn child = EvaluateExprOnGpu(state, input, *fn.children[0], site);
            TcrDeviceColumn hr_out;
            if (TryEvaluateGpuExtractHour(state, child, fn.return_type, hr_out)) {
                return hr_out;
            }
            std::vector<const TcrDeviceColumn *> ptrs;
            ptrs.push_back(&child);
            std::vector<LogicalType> types;
            types.push_back(fn.children[0]->return_type);
            return EvaluateLeafNodeViaDuckDB(state, fn, ptrs, types);
        }
    }
    if (lname == "year" && fn.children.size() == 1) {
        const LogicalTypeId cid = fn.children[0]->return_type.id();
        if (cid == LogicalTypeId::DATE || cid == LogicalTypeId::TIMESTAMP ||
            cid == LogicalTypeId::TIMESTAMP_TZ) {
            TcrDeviceColumn child = EvaluateExprOnGpu(state, input, *fn.children[0], site);
            TqexTcrDType out_dt = TQEX_TCR_I64;
            TryMapLogicalTypeToBridgeDType(fn.return_type, out_dt);
            return EvalUnaryVmOp(state, TQEX_EOP_EXTRACT_YEAR, child, fn.return_type, out_dt, 0u,
                                 static_cast<uint8_t>(child.dtype));
        }
    }
    if ((lname == "date_part" || lname == "extract" || lname == "date_trunc" ||
         lname == "datetrunc") &&
        fn.children.size() == 2) {
        bool u_null = false;
        std::string unit;
        if (TryExtractConstString(*fn.children[0], u_null, unit) && !u_null) {
            const std::string lu = StringUtil::Lower(unit);
            const bool is_trunc = (lname == "date_trunc" || lname == "datetrunc");
            const LogicalTypeId cid = fn.children[1]->return_type.id();
            if (!is_trunc && (lu == "year" || lu == "years") &&
                (cid == LogicalTypeId::DATE || cid == LogicalTypeId::TIMESTAMP ||
                 cid == LogicalTypeId::TIMESTAMP_TZ)) {
                TcrDeviceColumn child = EvaluateExprOnGpu(state, input, *fn.children[1], site);
                TqexTcrDType out_dt = TQEX_TCR_I64;
                TryMapLogicalTypeToBridgeDType(fn.return_type, out_dt);
                return EvalUnaryVmOp(state, TQEX_EOP_EXTRACT_YEAR, child, fn.return_type, out_dt,
                                     0u, static_cast<uint8_t>(child.dtype));
            }
            if (!is_trunc && (lu == "hour" || lu == "hours") &&
                (cid == LogicalTypeId::TIMESTAMP || cid == LogicalTypeId::TIMESTAMP_TZ)) {
                TcrDeviceColumn child = EvaluateExprOnGpu(state, input, *fn.children[1], site);
                TcrDeviceColumn hr_out;
                if (TryEvaluateGpuExtractHour(state, child, fn.return_type, hr_out)) {
                    return hr_out;
                }
            }
            if (!is_trunc && (lu == "minute" || lu == "minutes") &&
                (cid == LogicalTypeId::TIMESTAMP || cid == LogicalTypeId::TIMESTAMP_TZ)) {
                TcrDeviceColumn child = EvaluateExprOnGpu(state, input, *fn.children[1], site);
                TqexTcrDType out_dt = TQEX_TCR_I64;
                TryMapLogicalTypeToBridgeDType(fn.return_type, out_dt);
                return EvalUnaryVmOp(state, TQEX_EOP_EXTRACT_MINUTE, child, fn.return_type, out_dt,
                                     0u, static_cast<uint8_t>(child.dtype));
            }
            if (is_trunc && cid == LogicalTypeId::TIMESTAMP) {
                TqexExprOp trunc_op = TQEX_EOP_DATE_TRUNC_MINUTE;
                TqexTcrDType expected_dt = TQEX_TCR_I64;
                bool matched_trunc = false;
                if ((lu == "second" || lu == "seconds") &&
                    fn.return_type.id() == LogicalTypeId::TIMESTAMP) {
                    trunc_op = TQEX_EOP_DATE_TRUNC_SECOND;
                    expected_dt = TQEX_TCR_I64;
                    matched_trunc = true;
                } else if ((lu == "minute" || lu == "minutes") &&
                           fn.return_type.id() == LogicalTypeId::TIMESTAMP) {
                    trunc_op = TQEX_EOP_DATE_TRUNC_MINUTE;
                    expected_dt = TQEX_TCR_I64;
                    matched_trunc = true;
                } else if ((lu == "hour" || lu == "hours") &&
                           fn.return_type.id() == LogicalTypeId::TIMESTAMP) {
                    trunc_op = TQEX_EOP_DATE_TRUNC_HOUR;
                    expected_dt = TQEX_TCR_I64;
                    matched_trunc = true;
                } else if ((lu == "day" || lu == "days") &&
                           fn.return_type.id() == LogicalTypeId::DATE) {
                    trunc_op = TQEX_EOP_DATE_TRUNC_DAY;
                    expected_dt = TQEX_TCR_I32;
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
                       out_dt != TQEX_TCR_I128) {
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
        TcrDeviceColumn res = CloneTcrColumn(input.columns[col_idx], state.device_id);
        res.logical_type = expr.return_type;
        return res;
    }
    case ExpressionClass::BOUND_REF: {
        const BoundReferenceExpression &br = expr.Cast<BoundReferenceExpression>();
        if (br.index >= input.columns.size()) {
            throw InternalException("BoundReferenceExpression index out of range");
        }
        TcrDeviceColumn res = CloneTcrColumn(input.columns[br.index], state.device_id);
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
            return EvalUnaryVmOp(
                state,
                (et == ExpressionType::OPERATOR_IS_NULL) ? TQEX_EOP_IS_NULL : TQEX_EOP_IS_NOT_NULL,
                c, LogicalType::BOOLEAN, TQEX_TCR_BOOL);
        }
        if (et == ExpressionType::OPERATOR_COALESCE && !op.children.empty()) {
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
            op.children.size() >= 2) {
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
            TcrDeviceColumn then_v = EvaluateExprOnGpu(state, input, *chk.then_expr, site);
            if (then_v.logical_type != ce.return_type) {
                then_v = CastColumnOnGpu(state, then_v, ce.return_type);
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

} // namespace

// ============================================================================
// Public GPU Expression Evaluation API
// ============================================================================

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

    std::vector<TqexTcrColumnView> in_views;
    in_views.reserve(inputs.size());
    bool any_i128_input = false;
    uint64_t max_varchar_bytes = 0ULL;
    for (size_t i = 0; i < inputs.size(); ++i) {
        in_views.push_back(inputs[i]->MakeView());
        if (inputs[i]->dtype == TQEX_TCR_I128) {
            any_i128_input = true;
        }
        if (inputs[i]->dtype == TQEX_TCR_VARCHAR) {
            max_varchar_bytes += inputs[i]->byte_count;
        }
    }

    if (out_dtype == TQEX_TCR_VARCHAR) {
        uint64_t max_lit_len = 0ULL;
        for (uint8_t k = 0; k < prog.num_string_lits; ++k) {
            if (prog.string_lits[k].length > max_lit_len) {
                max_lit_len = prog.string_lits[k].length;
            }
        }
        max_varchar_bytes += n * max_lit_len;
        if (max_varchar_bytes < 16ULL) {
            max_varchar_bytes = 16ULL;
        }
    }

    const bool must_use_e4 =
        ((prog.flags & TQEX_EXPR_PROG_FLAG_USES_INT128) != 0u) ||
        ((prog.flags & TQEX_EXPR_PROG_FLAG_PRODUCES_VARCHAR) != 0u) ||
        (prog.max_live_regs > TQEX_EXPR_MAX_REGISTERS) ||
        (out_dtype == TQEX_TCR_I128) || (out_dtype == TQEX_TCR_VARCHAR) || any_i128_input;

    const bool use_e4 = must_use_e4 || (hint == TQEX_EXPR_VARIANT_E4_MICROTILE) ||
                        (state.forced_variant == "expr.e4_microtile");

    TcrDeviceColumn dst = AllocateDeviceColumn(out_logical_type, out_dtype, n, max_varchar_bytes,
                                               true, state.device_id);
    TqexTcrColumnView dst_view = dst.MakeMutableView();

    int32_t rc = TQEX_EXPR_OK;
    if (use_e4) {
        rc = api.expr_eval_microtile(
            &prog, in_views.empty() ? nullptr : &in_views[0],
            static_cast<uint32_t>(in_views.size()), nullptr, 0u, &dst_view, state.device_id);
        if (rc != TQEX_EXPR_OK) {
            MapExprEngineStatusToDuckDBException(rc, "expr.e4_microtile");
        }
        state.RecordVariant("expr.e4_microtile", "expr_microtile");
    } else {
        rc = api.expr_eval_vm(&prog, in_views.empty() ? nullptr : &in_views[0],
                              static_cast<uint32_t>(in_views.size()), nullptr, 0u, &dst_view,
                              state.device_id);
        if (rc != TQEX_EXPR_OK) {
            MapExprEngineStatusToDuckDBException(rc, "expr.e3_bytecode_vm");
        }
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
        return CloneTcrColumn(src_f64, state.device_id);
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
        return CloneTcrColumn(src, state.device_id);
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
    if ((src_type.id() == LogicalTypeId::TIMESTAMP ||
         src_type.id() == LogicalTypeId::TIMESTAMP_TZ) &&
        target_type.id() == LogicalTypeId::DATE) {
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
                                     ? CloneTcrColumn(src, state.device_id)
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
                TcrDeviceColumn res = CloneTcrColumn(src, state.device_id);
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
                    ? CloneTcrColumn(src, state.device_id)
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
        TcrDeviceColumn res = CloneTcrColumn(src, state.device_id);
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

    TcrDeviceColumn fast_res;
    if (TryEvalViaExprProgramLowerer(state, input, expr, site, fast_res)) {
        return fast_res;
    }

    return EvaluateExprRecursiveOnGpu(state, input, expr, site);
}

TcrDeviceColumn EvaluateConjunctionOnGpu(TcrExecRuntimeState &state, const TcrDeviceTable &input,
                                         const vector<unique_ptr<Expression>> &predicates,
                                         ExprLoweringSite site) {
    if (predicates.empty()) {
        return MakeConstantColumnOnGpu(Value::BOOLEAN(true), LogicalType::BOOLEAN, input.row_count,
                                       state.device_id);
    }
    TcrDeviceColumn acc = EvaluateExprOnGpu(state, input, *predicates[0], site);
    if (acc.dtype != TQEX_TCR_BOOL) {
        acc = CastColumnOnGpu(state, acc, LogicalType::BOOLEAN);
    }
    for (size_t i = 1; i < predicates.size(); ++i) {
        TcrDeviceColumn rhs = EvaluateExprOnGpu(state, input, *predicates[i], site);
        if (rhs.dtype != TQEX_TCR_BOOL) {
            rhs = CastColumnOnGpu(state, rhs, LogicalType::BOOLEAN);
        }
        acc = EvalBinaryVmOp(state, TQEX_EOP_AND, acc, rhs, LogicalType::BOOLEAN, TQEX_TCR_BOOL);
    }
    return acc;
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
