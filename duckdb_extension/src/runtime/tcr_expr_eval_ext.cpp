// SPDX-License-Identifier: Apache-2.0
// Extended Zero-LibTorch GPU expression & string operators.
// Strict -std=c++11.

#include "runtime/tcr_expr_eval_ext.hpp"

#include "include/tqex_execution_mode.hpp"
#include "planner/expr_cast_policy.hpp"
#include "planner/regexp_literal.hpp"
#include "runtime/string_expr_variants.hpp"
#include "runtime/tcr_primitives_api.hpp"

#include "duckdb/common/allocator.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/common/types/decimal.hpp"
#include "duckdb/common/types/interval.hpp"
#include "duckdb/common/types/string_type.hpp"
#include "duckdb/execution/expression_executor.hpp"
#include "duckdb/planner/expression/bound_case_expression.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace duckdb {
namespace tqex {

namespace {

// RAII owner for raw device buffers returned by self-allocating extended string C ABI functions.
struct ScopedRawTcrViewGuard {
    TqexTcrColumnView view;
    int32_t device_id;

    explicit ScopedRawTcrViewGuard(int32_t dev_id) : device_id(dev_id) {
        std::memset(&view, 0, sizeof(view));
    }

    ~ScopedRawTcrViewGuard() {
        const TcrPrimitivesApiTable &papi = GetTcrPrimitivesApi();
        if (papi.device_free == nullptr) {
            return;
        }
        void *ptrs[4];
        ptrs[0] = view.data;
        ptrs[1] = view.offsets;
        ptrs[2] = view.lengths;
        ptrs[3] = view.valid_bits;
        for (int i = 0; i < 4; ++i) {
            if (ptrs[i] == nullptr) {
                continue;
            }
            bool dup = false;
            for (int j = 0; j < i; ++j) {
                if (ptrs[j] == ptrs[i]) {
                    dup = true;
                    break;
                }
            }
            if (!dup) {
                (void)papi.device_free(ptrs[i], device_id);
            }
        }
        view.data = nullptr;
        view.offsets = nullptr;
        view.lengths = nullptr;
        view.valid_bits = nullptr;
    }

private:
    ScopedRawTcrViewGuard(const ScopedRawTcrViewGuard &);
    ScopedRawTcrViewGuard &operator=(const ScopedRawTcrViewGuard &);
};

// Zero-copy adoption of a self-allocated native `TqexTcrColumnView` into a ref-counted
// `TcrDeviceColumn` in O(1) without allocating a duplicate copy or launching a gather kernel.
TcrDeviceColumn AdoptRawViewToOwnedColumnOnGpu(ScopedRawTcrViewGuard &raw_guard,
                                               const LogicalType &out_ltype,
                                               TqexTcrDType out_dtype, int32_t device_id) {
    TqexTcrColumnView &raw_view = raw_guard.view;
    const uint64_t rows = raw_view.row_count;
    if (rows == 0ULL) {
        return AllocateDeviceColumn(out_ltype, out_dtype, 0ULL, 0ULL, true, device_id);
    }

    TcrDeviceColumn dst;
    dst.logical_type = out_ltype;
    dst.dtype = out_dtype;
    dst.row_count = rows;
    dst.byte_count = (out_dtype == TQEX_TCR_VARCHAR) ? raw_view.byte_count : 0ULL;
    dst.has_nulls = (raw_view.has_nulls != 0u && raw_view.valid_bits != nullptr);
    dst.device_id = device_id;
    dst.storage_kind = TQEX_TCR_STORAGE_FLAT;

    void *p_data = raw_view.data;
    void *p_offsets = raw_view.offsets;
    void *p_lengths = raw_view.lengths;
    void *p_valid = raw_view.valid_bits;
    raw_view.data = nullptr;
    raw_view.offsets = nullptr;
    raw_view.lengths = nullptr;
    raw_view.valid_bits = nullptr;

    if (out_dtype == TQEX_TCR_VARCHAR) {
        const uint64_t data_bytes = (raw_view.byte_count > 0ULL) ? raw_view.byte_count : 16ULL;
        if (p_data != nullptr) {
            dst.data = TcrDeviceBuffer::Adopt(p_data, data_bytes, device_id);
        } else {
            dst.data.Allocate(16ULL, device_id);
        }
        if (p_offsets != nullptr) {
            dst.offsets =
                TcrDeviceBuffer::Adopt(p_offsets, (rows + 1ULL) * sizeof(uint32_t), device_id);
        }
        if (p_lengths != nullptr) {
            dst.lengths = TcrDeviceBuffer::Adopt(p_lengths, rows * sizeof(uint32_t), device_id);
        } else {
            EnsureVarcharLengthsOnGpu(dst, device_id);
        }
    } else {
        const uint64_t elem_bytes = TcrDTypeElementBytes(out_dtype);
        if (p_data != nullptr) {
            dst.data = TcrDeviceBuffer::Adopt(p_data, rows * elem_bytes, device_id);
        } else {
            dst.data.Allocate(rows * elem_bytes, device_id);
        }
        if (p_offsets != nullptr) {
            (void)TcrDeviceBuffer::Adopt(p_offsets, 0ULL, device_id);
        }
        if (p_lengths != nullptr) {
            (void)TcrDeviceBuffer::Adopt(p_lengths, 0ULL, device_id);
        }
    }

    if (p_valid != nullptr) {
        if (dst.has_nulls) {
            dst.valid_bits = TcrDeviceBuffer::Adopt(
                p_valid, BitmaskWordCount(rows) * sizeof(uint64_t), device_id);
        } else {
            (void)TcrDeviceBuffer::Adopt(p_valid, 0ULL, device_id);
        }
    }
    return dst;
}

bool HasAnyColumnOrRuntimeRef(const Expression &expr) {
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF || cls == ExpressionClass::BOUND_REF ||
        cls == ExpressionClass::BOUND_PARAMETER || cls == ExpressionClass::BOUND_SUBQUERY ||
        cls == ExpressionClass::BOUND_AGGREGATE || cls == ExpressionClass::BOUND_WINDOW ||
        cls == ExpressionClass::BOUND_UNNEST) {
        return true;
    }
    bool found = false;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (!found && HasAnyColumnOrRuntimeRef(child)) {
            found = true;
        }
    });
    return found;
}

bool TryEvalConstantScalar(ClientContext &client, const Expression &expr, Value &out_val) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
        out_val = expr.Cast<BoundConstantExpression>().value;
        return true;
    }
    if (!expr.IsFoldable() || !expr.IsScalar() || expr.IsVolatile() || expr.HasParameter() ||
        expr.HasSubquery() || HasAnyColumnOrRuntimeRef(expr) || ExprContainsErrorFunction(expr)) {
        return false;
    }
    return ExpressionExecutor::TryEvaluateScalar(client, expr, out_val);
}

bool TryExtractConstVarcharScalar(ClientContext &client, const Expression &expr, bool &is_null,
                                  std::string &out_str) {
    Value v;
    if (!TryEvalConstantScalar(client, expr, v)) {
        return false;
    }
    if (v.IsNull()) {
        is_null = true;
        out_str.clear();
        return true;
    }
    if (v.type().id() != LogicalTypeId::VARCHAR) {
        return false;
    }
    is_null = false;
    out_str = StringValue::Get(v);
    return true;
}

bool TryExtractConstInt64Scalar(ClientContext &client, const Expression &expr, bool &is_null,
                                int64_t &out_val) {
    Value v;
    if (!TryEvalConstantScalar(client, expr, v)) {
        return false;
    }
    if (v.IsNull()) {
        is_null = true;
        out_val = 0LL;
        return true;
    }
    is_null = false;
    switch (v.type().id()) {
    case LogicalTypeId::TINYINT:
        out_val = static_cast<int64_t>(TinyIntValue::Get(v));
        return true;
    case LogicalTypeId::SMALLINT:
        out_val = static_cast<int64_t>(SmallIntValue::Get(v));
        return true;
    case LogicalTypeId::INTEGER:
        out_val = static_cast<int64_t>(IntegerValue::Get(v));
        return true;
    case LogicalTypeId::BIGINT:
        out_val = BigIntValue::Get(v);
        return true;
    case LogicalTypeId::UTINYINT:
        out_val = static_cast<int64_t>(UTinyIntValue::Get(v));
        return true;
    case LogicalTypeId::USMALLINT:
        out_val = static_cast<int64_t>(USmallIntValue::Get(v));
        return true;
    case LogicalTypeId::UINTEGER:
        out_val = static_cast<int64_t>(UIntegerValue::Get(v));
        return true;
    default:
        return false;
    }
}

bool TryExtractConstEmptyVarchar(const Expression &expr) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
        return false;
    }
    const BoundConstantExpression &c = expr.Cast<BoundConstantExpression>();
    return !c.value.IsNull() && c.return_type.id() == LogicalTypeId::VARCHAR &&
           StringValue::Get(c.value).empty();
}

TqexTcrColumnView MakeConstNullVarcharBroadcastView() {
    TqexTcrColumnView v;
    std::memset(&v, 0, sizeof(v));
    v.dtype = static_cast<int32_t>(TQEX_TCR_VARCHAR);
    v.storage_kind = static_cast<int32_t>(TQEX_TCR_STORAGE_FLAT);
    v.row_count = 1ULL;
    v.has_nulls = 1u;
    return v;
}

void FlattenConcatOpTree(const Expression &expr, std::vector<const Expression *> &leaves) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_FUNCTION &&
        expr.return_type.id() == LogicalTypeId::VARCHAR) {
        const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
        if (fn.function.name == "||" && fn.children.size() == 2 && fn.children[0] &&
            fn.children[1] && fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
            fn.children[1]->return_type.id() == LogicalTypeId::VARCHAR) {
            FlattenConcatOpTree(*fn.children[0], leaves);
            FlattenConcatOpTree(*fn.children[1], leaves);
            return;
        }
    }
    leaves.push_back(&expr);
}

bool EvalStringConcatBatchOnGpu(TcrExecRuntimeState &state, const StringExprEngineApiTable &api,
                                const std::vector<TqexTcrColumnView> &views, uint8_t mode,
                                const char *sep_ptr, uint32_t sep_len, uint8_t sep_is_null,
                                const LogicalType &out_ltype, TcrDeviceColumn &out_col) {
    ScopedRawTcrViewGuard raw_guard(state.device_id);
    const int32_t rc = api.string_concat(views.data(), static_cast<uint32_t>(views.size()), mode,
                                         sep_ptr, sep_len, sep_is_null, &raw_guard.view,
                                         state.device_id);
    if (rc == TQEX_STRING_ERR_UNSUPPORTED_OP) {
        return HandleExtendedOpUnsupportedOrThrow(state, "concat",
                                             "unsupported GPU string concatenation inputs");
    }
    if (rc == TQEX_STRING_ERR_BUFFER_TOO_SMALL) {
        throw TcrFlatVarcharOverflowException(
            "NATIVE_PLAN_UNAVAILABLE: tqex_string_concat_v1: materialized flat VARCHAR output exceeds 32-bit offset limit");
    }
    if (rc != TQEX_STRING_OK) {
        MapStringEngineStatusToDuckDBException(rc, "tqex_string_concat_v1");
    }
    out_col = AdoptRawViewToOwnedColumnOnGpu(raw_guard, out_ltype, TQEX_TCR_VARCHAR,
                                             state.device_id);
    state.RecordVariant("str.concat", "string_concat");
    state.RecordKernelLaunch(1ULL);
    return true;
}

bool TryMapTryCastTargetKind(const LogicalType &target_type, TqexTryCastTargetKind &kind_out,
                             TqexTcrDType &phys_dtype_out, int32_t &dec_w_out,
                             int32_t &dec_s_out) {
    dec_w_out = 0;
    dec_s_out = 0;
    switch (target_type.id()) {
    case LogicalTypeId::TINYINT:
        kind_out = TQEX_TRYCAST_I8;
        phys_dtype_out = TQEX_TCR_I8;
        return true;
    case LogicalTypeId::SMALLINT:
        kind_out = TQEX_TRYCAST_I16;
        phys_dtype_out = TQEX_TCR_I16;
        return true;
    case LogicalTypeId::INTEGER:
        kind_out = TQEX_TRYCAST_I32;
        phys_dtype_out = TQEX_TCR_I32;
        return true;
    case LogicalTypeId::BIGINT:
        kind_out = TQEX_TRYCAST_I64;
        phys_dtype_out = TQEX_TCR_I64;
        return true;
    case LogicalTypeId::UTINYINT:
        kind_out = TQEX_TRYCAST_U8;
        phys_dtype_out = TQEX_TCR_U8;
        return true;
    case LogicalTypeId::USMALLINT:
        kind_out = TQEX_TRYCAST_U16;
        phys_dtype_out = TQEX_TCR_U16;
        return true;
    case LogicalTypeId::UINTEGER:
        kind_out = TQEX_TRYCAST_U32;
        phys_dtype_out = TQEX_TCR_U32;
        return true;
    case LogicalTypeId::UBIGINT:
        kind_out = TQEX_TRYCAST_U64;
        phys_dtype_out = TQEX_TCR_U64;
        return true;
    case LogicalTypeId::FLOAT:
        kind_out = TQEX_TRYCAST_F32;
        phys_dtype_out = TQEX_TCR_F32;
        return true;
    case LogicalTypeId::DOUBLE:
        kind_out = TQEX_TRYCAST_F64;
        phys_dtype_out = TQEX_TCR_F64;
        return true;
    case LogicalTypeId::BOOLEAN:
        kind_out = TQEX_TRYCAST_BOOL;
        phys_dtype_out = TQEX_TCR_BOOL;
        return true;
    case LogicalTypeId::DATE:
        kind_out = TQEX_TRYCAST_DATE;
        phys_dtype_out = TQEX_TCR_I32;
        return true;
    case LogicalTypeId::TIMESTAMP:
        kind_out = TQEX_TRYCAST_TIMESTAMP;
        phys_dtype_out = TQEX_TCR_I64;
        return true;
    case LogicalTypeId::DECIMAL: {
        const uint8_t w = DecimalType::GetWidth(target_type);
        const uint8_t s = DecimalType::GetScale(target_type);
        if (w >= 1u && w <= 18u && s <= w) {
            kind_out = TQEX_TRYCAST_DECIMAL64;
            // TcrDeviceColumn stores all DECIMAL(w <= 18, s) in TQEX_TCR_I64.
            phys_dtype_out = TQEX_TCR_I64;
            dec_w_out = static_cast<int32_t>(w);
            dec_s_out = static_cast<int32_t>(s);
            return true;
        }
        return false;
    }
    default:
        return false;
    }
}

bool TryExtractConstIntervalInt64Local(const Expression &expr, int64_t &out_val) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
        const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
        const std::string lname = StringUtil::Lower(fn.function.name);
        if (lname == "trunc" && fn.children.size() == 1 && fn.children[0]) {
            return TryExtractConstIntervalInt64Local(*fn.children[0], out_val);
        }
    }
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_CAST) {
        const BoundCastExpression &ce = expr.Cast<BoundCastExpression>();
        if (!ce.try_cast && ce.child) {
            return TryExtractConstIntervalInt64Local(*ce.child, out_val);
        }
    }
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
        return false;
    }
    const BoundConstantExpression &c = expr.Cast<BoundConstantExpression>();
    if (c.value.IsNull()) {
        return false;
    }
    switch (c.return_type.id()) {
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::UTINYINT:
    case LogicalTypeId::USMALLINT:
    case LogicalTypeId::UINTEGER:
        out_val = c.value.GetValue<int64_t>();
        return true;
    case LogicalTypeId::DOUBLE:
    case LogicalTypeId::FLOAT: {
        const double d = c.value.GetValue<double>();
        if (d >= -1e15 && d <= 1e15) {
            out_val = static_cast<int64_t>(d);
            return true;
        }
        return false;
    }
    default:
        return false;
    }
}

} // namespace

// ============================================================================
// Plan-Time Validation & Pattern Matching Helpers
// ============================================================================

bool IsSplitPartCoalescePattern(const Expression &expr, const Expression **src_out,
                                const Expression **delim_out, const Expression **idx_out) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_OPERATOR ||
        expr.GetExpressionType() != ExpressionType::OPERATOR_COALESCE ||
        expr.return_type.id() != LogicalTypeId::VARCHAR) {
        return false;
    }
    const BoundOperatorExpression &op = expr.Cast<BoundOperatorExpression>();
    if (op.children.size() != 2 || !op.children[0] || !op.children[1]) {
        return false;
    }
    if (!TryExtractConstEmptyVarchar(*op.children[1])) {
        return false;
    }
    if (op.children[0]->GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) {
        return false;
    }
    const BoundFunctionExpression &ext_fn = op.children[0]->Cast<BoundFunctionExpression>();
    const std::string ext_name = StringUtil::Lower(ext_fn.function.name);
    if ((ext_name != "array_extract" && ext_name != "list_extract") ||
        ext_fn.children.size() != 2 || !ext_fn.children[0] || !ext_fn.children[1] ||
        ext_fn.return_type.id() != LogicalTypeId::VARCHAR ||
        !ext_fn.children[1]->return_type.IsIntegral()) {
        return false;
    }
    if (ext_fn.children[0]->GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) {
        return false;
    }
    const BoundFunctionExpression &sp_fn = ext_fn.children[0]->Cast<BoundFunctionExpression>();
    const std::string sp_name = StringUtil::Lower(sp_fn.function.name);
    if ((sp_name != "string_split" && sp_name != "str_split" &&
         sp_name != "string_to_array" && sp_name != "split") ||
        sp_fn.children.size() != 2 || !sp_fn.children[0] || !sp_fn.children[1] ||
        sp_fn.children[0]->return_type.id() != LogicalTypeId::VARCHAR ||
        sp_fn.children[1]->return_type.id() != LogicalTypeId::VARCHAR) {
        return false;
    }
    if (src_out != nullptr) {
        *src_out = sp_fn.children[0].get();
    }
    if (delim_out != nullptr) {
        *delim_out = sp_fn.children[1].get();
    }
    if (idx_out != nullptr) {
        *idx_out = ext_fn.children[1].get();
    }
    return true;
}

bool ValidateExtendedStrftimeFormat(const std::string &fmt, std::string &fail_reason) {
    if (fmt.size() > 256u) {
        fail_reason = "UNSUPPORTED_STRFTIME: format string exceeds 256 bytes";
        return false;
    }
    for (size_t i = 0; i < fmt.size(); ++i) {
        if (fmt[i] != '%') {
            continue;
        }
        if (i + 1u >= fmt.size()) {
            fail_reason = "UNSUPPORTED_STRFTIME: trailing bare '%' specifier";
            return false;
        }
        const char sp = fmt[++i];
        switch (sp) {
        case 'Y':
        case 'm':
        case 'd':
        case 'H':
        case 'M':
        case 'S':
        case 'j':
        case 'w':
        case 'u':
        case 'V':
        case 'a':
        case 'A':
        case 'b':
        case 'B':
        case '%':
            break;
        default:
            fail_reason = std::string("UNSUPPORTED_STRFTIME: unsupported format specifier '%") +
                          sp + "'";
            return false;
        }
    }
    return true;
}

bool ValidateExtendedRegexpPatternAndOptions(const std::string &pat, const std::string &opts,
                                          std::string &fail_reason) {
    for (size_t i = 0; i < opts.size(); ++i) {
        const char ch = opts[i];
        if (ch != 'i' && ch != 'c' && ch != 's' && ch != 'p') {
            fail_reason =
                std::string("UNSUPPORTED_REGEXP: unsupported regex option flag '") + ch + "'";
            return false;
        }
    }
    bool in_char_class = false;
    for (size_t i = 0; i < pat.size(); ++i) {
        const char c = pat[i];
        if (c == '\\') {
            if (i + 1u >= pat.size()) {
                fail_reason = "UNSUPPORTED_REGEXP: trailing backslash in pattern";
                return false;
            }
            const char nx = pat[++i];
            if (!in_char_class && nx >= '1' && nx <= '9') {
                fail_reason = "UNSUPPORTED_REGEXP: backreferences are unsupported on GPU";
                return false;
            }
            if (nx == 'p' || nx == 'P') {
                fail_reason = "UNSUPPORTED_REGEXP: Unicode property classes are unsupported on GPU";
                return false;
            }
            continue;
        }
        if (in_char_class) {
            if (c == ']') {
                in_char_class = false;
            }
            continue;
        }
        if (c == '[') {
            in_char_class = true;
            if (i + 1u < pat.size() && pat[i + 1u] == '^') {
                ++i;
            }
            if (i + 1u < pat.size() && pat[i + 1u] == ']') {
                ++i;
            }
            continue;
        }
        if (c == '(' && i + 1u < pat.size() && pat[i + 1u] == '?') {
            if (i + 2u < pat.size() && pat[i + 2u] == ':') {
                // Non-capturing group `(?:...)` is supported natively.
                continue;
            }
            fail_reason = "UNSUPPORTED_REGEXP: lookarounds and inline flags are unsupported on GPU";
            return false;
        }
    }
    return true;
}

bool IsSupportedConstantIntervalExpr(const Expression &expr) {
    if (expr.return_type.id() != LogicalTypeId::INTERVAL) {
        return false;
    }
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
        return true;
    }
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_CAST) {
        const BoundCastExpression &ce = expr.Cast<BoundCastExpression>();
        if (!ce.try_cast && ce.child) {
            if (ce.child->return_type.id() == LogicalTypeId::INTERVAL) {
                return IsSupportedConstantIntervalExpr(*ce.child);
            }
            if (ce.child->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT &&
                ce.child->return_type.id() == LogicalTypeId::VARCHAR) {
                const BoundConstantExpression &c = ce.child->Cast<BoundConstantExpression>();
                if (c.value.IsNull()) {
                    return true;
                }
                interval_t iv;
                return Interval::FromString(StringValue::Get(c.value), iv);
            }
        }
        return false;
    }
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
        const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
        if (fn.children.size() == 1 && fn.children[0]) {
            const std::string lname = StringUtil::Lower(fn.function.name);
            int64_t dummy = 0LL;
            if (TryExtractConstIntervalInt64Local(*fn.children[0], dummy) &&
                (lname == "to_months" || lname == "to_quarters" || lname == "to_years" ||
                 lname == "to_decades" || lname == "to_centuries" || lname == "to_millennia" ||
                 lname == "to_days" || lname == "to_weeks" || lname == "to_hours" ||
                 lname == "to_minutes" || lname == "to_seconds" || lname == "to_microseconds")) {
                return true;
            }
        }
    }
    return false;
}

bool HandleExtendedOpUnsupportedOrThrow(TcrExecRuntimeState &state, const char *op_name,
                                   const std::string &detail) {
    if (IsTqexRequired(state.exec_ctx.client)) {
        throw NotImplementedException(std::string("NATIVE_PLAN_UNAVAILABLE: ") +
                                      (op_name != nullptr ? op_name : "extended_op") + ": " + detail);
    }
    return false;
}

// ============================================================================
// Runtime Extended GPU Evaluators
// ============================================================================

bool TryEvalExtendedStringTransformOnGpu(TcrExecRuntimeState &state, int32_t op_code,
                                      const char *op_name, const TcrDeviceColumn &src_col,
                                      const TqexLikePatternDesc *pat_ptr,
                                      const TqexStringSliceDesc *slice_ptr,
                                      const LogicalType &out_ltype, TcrDeviceColumn &out_col) {
    CheckNonBinaryCollationInTypeOrThrow(src_col.logical_type);
    CheckNonBinaryCollationInTypeOrThrow(out_ltype);
    if (pat_ptr != nullptr && pat_ptr->collation_is_non_binary != 0u) {
        throw NotImplementedException("NON_BINARY_COLLATION in string operation");
    }
    if (slice_ptr != nullptr && slice_ptr->collation_is_non_binary != 0u) {
        throw NotImplementedException("NON_BINARY_COLLATION in string operation");
    }
    if (src_col.dtype != TQEX_TCR_VARCHAR) {
        throw InternalException("TryEvalExtendedStringTransformOnGpu requires VARCHAR input");
    }
    const StringExprEngineApiTable &api = GetStringExprEngineApi();
    if (!api.library_loaded) {
        return HandleExtendedOpUnsupportedOrThrow(state, op_name, "native library unavailable");
    }
    if (src_col.row_count == 0ULL) {
        out_col =
            AllocateDeviceColumn(out_ltype, TQEX_TCR_VARCHAR, 0ULL, 0ULL, true, state.device_id);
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

    // Fast path for compressed StoreRef LOWER/UPPER/TRIM_CHARS/LEFT/RIGHT: route through
    // `tqex_string_fused_chain_v1` for O(|dict|) LocalDict/GlobalDict pushdown + exact 2-pass
    // allocation (zero 256 MiB Pass-1 retry!).
    if (is_compressed_src && !force_flat_str && state.forced_variant.empty()) {
        TqexStringFusedChainV1Fn chain_fn = GetStringFusedChainV1Fn();
        if (chain_fn != nullptr) {
            TqexFusedStringChainDesc desc;
            std::memset(&desc, 0, sizeof(desc));
            bool mapped = true;
            if (op_code == TQEX_STR_OP_LOWER_UTF8_BMP) {
                desc.chain_kind = TQEX_STR_CHAIN_SLICE_LOWER;
            } else if (op_code == TQEX_STR_OP_UPPER_UTF8_BMP) {
                desc.chain_kind = TQEX_STR_CHAIN_SLICE_UPPER;
            } else if ((op_code == TQEX_STR_OP_TRIM_CHARS || op_code == TQEX_STR_OP_LTRIM_CHARS ||
                        op_code == TQEX_STR_OP_RTRIM_CHARS) &&
                       pat_ptr != nullptr) {
                desc.chain_kind = TQEX_STR_CHAIN_SLICE_TRIM_CHARS;
                desc.trim_side_flags =
                    (op_code == TQEX_STR_OP_LTRIM_CHARS)
                        ? 1u
                        : ((op_code == TQEX_STR_OP_RTRIM_CHARS) ? 2u : 3u);
                desc.arg0_bytes = pat_ptr->pattern_bytes;
                desc.arg0_len = pat_ptr->total_pattern_bytes;
            } else if ((op_code == TQEX_STR_OP_LEFT_UTF8 || op_code == TQEX_STR_OP_RIGHT_UTF8) &&
                       slice_ptr != nullptr) {
                desc.chain_kind = TQEX_STR_CHAIN_SLICE_SUBSTR;
                desc.slice_mode = (op_code == TQEX_STR_OP_LEFT_UTF8) ? 1u : 2u;
                desc.slice_len = slice_ptr->slice_len;
            } else {
                mapped = false;
            }
            if (mapped) {
                const TqexTcrColumnView sv = eff_src->MakeView();
                ScopedRawTcrViewGuard raw_guard(state.device_id);
                const int32_t crc = chain_fn(&sv, &desc, &raw_guard.view, state.device_id);
                if (crc == TQEX_STRING_OK) {
                    out_col = AdoptRawViewToOwnedColumnOnGpu(raw_guard, out_ltype, TQEX_TCR_VARCHAR,
                                                             state.device_id);
                    state.RecordVariant("str.s1_compressed", "string_fused_chain");
                    state.RecordKernelLaunch(1ULL);
                    return true;
                }
                if (crc == TQEX_STRING_ERR_BUFFER_TOO_SMALL) {
                    throw TcrFlatVarcharOverflowException(
                        std::string("NATIVE_PLAN_UNAVAILABLE: ") +
                        (op_name != nullptr ? op_name : "string_op") +
                        ": materialized flat VARCHAR output exceeds 32-bit offset limit");
                }
                if (crc == TQEX_STRING_ERR_UNSUPPORTED_OP) {
                    return HandleExtendedOpUnsupportedOrThrow(
                        state, op_name,
                        "input contains characters or options outside native GPU string support");
                }
            }
        }
    }

    uint64_t varchar_cap = 0ULL;
    if (is_compressed_src && eff_src->byte_count == 0ULL) {
        varchar_cap = std::max<uint64_t>(4096ULL, eff_src->row_count * 16ULL);
        const uint64_t kMaxInitialGuess = 1024ULL << 20;
        if (varchar_cap > kMaxInitialGuess) {
            varchar_cap = kMaxInitialGuess;
        }
    } else if (op_code == TQEX_STR_OP_LOWER_UTF8_BMP || op_code == TQEX_STR_OP_UPPER_UTF8_BMP) {
        // Rare 1:1 BMP folds can change UTF-8 byte length (e.g., 2 <-> 3 bytes).
        varchar_cap = std::max<uint64_t>(16ULL, eff_src->byte_count + (eff_src->byte_count / 2ULL) +
                                                    16ULL);
    } else {
        varchar_cap = std::max<uint64_t>(16ULL, eff_src->byte_count);
    }

    for (int attempt = 0; attempt < 4; ++attempt) {
        TcrDeviceColumn dst = AllocateDeviceColumn(out_ltype, TQEX_TCR_VARCHAR, eff_src->row_count,
                                                   varchar_cap, true, state.device_id);
        const TqexTcrColumnView src_view = eff_src->MakeView();
        TqexTcrColumnView dst_view = dst.MakeMutableView();
        int32_t rc = TQEX_STRING_ERR_UNSUPPORTED_OP;
        if (is_compressed_src) {
            if (api.string_eval_compressed_v2 != nullptr) {
                rc = api.string_eval_compressed_v2(&src_view, op_code, pat_ptr, slice_ptr, nullptr,
                                                   &dst_view, state.device_id);
            } else if (api.string_eval_compressed != nullptr) {
                rc = api.string_eval_compressed(&src_view, op_code, pat_ptr, slice_ptr, &dst_view,
                                                state.device_id);
            } else {
                return HandleExtendedOpUnsupportedOrThrow(state, op_name,
                                                     "compressed string engine unavailable");
            }
        } else {
            if (api.string_tcr_flat_eval_v2 != nullptr) {
                rc = api.string_tcr_flat_eval_v2(&src_view, op_code, pat_ptr, slice_ptr, nullptr,
                                                 &dst_view, state.device_id);
            } else if (api.string_tcr_flat_eval != nullptr) {
                rc = api.string_tcr_flat_eval(&src_view, op_code, pat_ptr, slice_ptr, &dst_view,
                                              state.device_id);
            } else {
                return HandleExtendedOpUnsupportedOrThrow(state, op_name,
                                                     "flat string engine unavailable");
            }
        }
        if (rc == TQEX_STRING_ERR_UNSUPPORTED_OP) {
            return HandleExtendedOpUnsupportedOrThrow(
                state, op_name,
                "input contains characters or options outside native GPU string support");
        }
        if (rc == TQEX_STRING_ERR_BUFFER_TOO_SMALL) {
            const uint64_t kMaxFlatVarcharCap = 0xF0000000ULL;
            if (dst_view.byte_count > kMaxFlatVarcharCap) {
                throw TcrFlatVarcharOverflowException(
                    std::string("NATIVE_PLAN_UNAVAILABLE: ") +
                    (op_name != nullptr ? op_name : "string_op") +
                    ": materialized flat VARCHAR output exceeds 32-bit offset limit");
            }
            if (attempt < 3) {
            uint64_t next_cap = std::max<uint64_t>(dst_view.byte_count, varchar_cap * 2ULL);
            if (next_cap > kMaxFlatVarcharCap && dst_view.byte_count <= kMaxFlatVarcharCap) {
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
            MapStringEngineStatusToDuckDBException(rc, op_name);
        }
        dst.row_count = dst_view.row_count;
        dst.byte_count = dst_view.byte_count;
        dst.has_nulls = (dst_view.has_nulls != 0u);
        EnsureVarcharLengthsOnGpu(dst, state.device_id);
        state.RecordVariant(is_compressed_src ? "str.s1_compressed" : "str.s2_tcr_flat",
                            is_compressed_src ? "filtered_string_contains_count"
                                              : "string_tcr_flat");
        state.RecordKernelLaunch(1ULL);
        out_col = std::move(dst);
        return true;
    }
    return false;
}

bool TryEvalInListOnGpu(TcrExecRuntimeState &state, const TcrDeviceTable &input,
                        const BoundOperatorExpression &op, ExprLoweringSite site,
                        TcrDeviceColumn &out_col) {
    const ExpressionType et = op.GetExpressionType();
    if ((et != ExpressionType::COMPARE_IN && et != ExpressionType::COMPARE_NOT_IN) ||
        op.children.empty() || !op.children[0]) {
        return false;
    }
    const StringExprEngineApiTable &api = GetStringExprEngineApi();
    if (!api.library_loaded || api.expr_eval_in_list == nullptr) {
        return false;
    }
    const bool is_not_in = (et == ExpressionType::COMPARE_NOT_IN);
    const LogicalType &lhs_type = op.children[0]->return_type;
    CheckNonBinaryCollationInTypeOrThrow(lhs_type);

    // Handle SQLNULL LHS cleanly: empty list -> FALSE (IN) / TRUE (NOT IN); non-empty -> NULL.
    if (lhs_type.id() == LogicalTypeId::SQLNULL) {
        if (op.children.size() == 1u) {
            out_col = MakeConstantColumnOnGpu(Value::BOOLEAN(is_not_in), LogicalType::BOOLEAN,
                                              input.row_count, state.device_id);
        } else {
            out_col =
                MakeAllNullColumnOnGpu(LogicalType::BOOLEAN, input.row_count, state.device_id);
        }
        state.RecordVariant("expr.in_list", "expr_in_list");
        state.RecordKernelLaunch(1ULL);
        return true;
    }

    TqexTcrDType lhs_dt = TQEX_TCR_I64;
    if (!TryMapLogicalTypeToBridgeDType(lhs_type, lhs_dt)) {
        return false;
    }

    // Verify all RHS list entries are foldable constants and collect non-NULL values.
    std::vector<Value> non_null_vals;
    non_null_vals.reserve(op.children.size() > 1u ? op.children.size() - 1u : 0u);
    uint8_t list_has_null = 0u;
    for (size_t i = 1u; i < op.children.size(); ++i) {
        if (!op.children[i]) {
            return false;
        }
        CheckNonBinaryCollationInTypeOrThrow(op.children[i]->return_type);
        Value val;
        if (!TryEvalConstantScalar(state.exec_ctx.client, *op.children[i], val)) {
            return false;
        }
        if (val.IsNull()) {
            list_has_null = 1u;
            continue;
        }
        if (val.type() != lhs_type) {
            Value cast_val;
            string err_msg;
            if (!val.TryCastAs(state.exec_ctx.client, lhs_type, cast_val, &err_msg)) {
                return false;
            }
            val = std::move(cast_val);
        }
        non_null_vals.push_back(std::move(val));
    }

    TcrDeviceColumn lhs = EvaluateExprOnGpu(state, input, *op.children[0], site);
    if (lhs.row_count == 0ULL) {
        out_col = AllocateDeviceColumn(LogicalType::BOOLEAN, TQEX_TCR_BOOL, 0ULL, 0ULL, true,
                                       state.device_id);
        return true;
    }

    TcrDeviceColumn list_col;
    TqexTcrColumnView list_view;
    std::memset(&list_view, 0, sizeof(list_view));
    const TqexTcrColumnView *list_view_ptr = nullptr;
    if (!non_null_vals.empty()) {
        vector<LogicalType> list_types;
        list_types.push_back(lhs_type);
        ColumnDataCollection list_coll(state.exec_ctx.client, list_types);
        ColumnDataAppendState append_state;
        list_coll.InitializeAppend(append_state);
        DataChunk chunk;
        chunk.Initialize(Allocator::Get(state.exec_ctx.client), list_types);

        const size_t total = non_null_vals.size();
        for (size_t off = 0u; off < total; off += STANDARD_VECTOR_SIZE) {
            const idx_t batch =
                static_cast<idx_t>(std::min<size_t>(STANDARD_VECTOR_SIZE, total - off));
            chunk.Reset();
            for (idx_t j = 0; j < batch; ++j) {
                chunk.data[0].SetValue(j, non_null_vals[off + static_cast<size_t>(j)]);
            }
            chunk.SetCardinality(batch);
            list_coll.Append(append_state, chunk);
        }
        vector<ColumnBinding> single_binding;
        single_binding.push_back(ColumnBinding(0, 0));
        TcrDeviceTable uploaded =
            UploadCollectionToTcrTable(list_coll, single_binding, state.device_id);
        list_col = std::move(uploaded.columns[0]);
        list_view = list_col.MakeView();
        list_view_ptr = &list_view;
    }

    TcrDeviceColumn dst = AllocateDeviceColumn(LogicalType::BOOLEAN, TQEX_TCR_BOOL, lhs.row_count,
                                               0ULL, true, state.device_id);
    const TqexTcrColumnView lhs_view = lhs.MakeView();
    TqexTcrColumnView dst_view = dst.MakeMutableView();

    const int32_t rc =
        api.expr_eval_in_list(&lhs_view, list_view_ptr, list_has_null, is_not_in ? 1u : 0u,
                              &dst_view, state.device_id);
    if (rc == TQEX_EXPR_ERR_UNSUPPORTED) {
        return HandleExtendedOpUnsupportedOrThrow(state, "in_list",
                                             "unsupported IN/NOT IN list column type");
    }
    if (rc != TQEX_EXPR_OK) {
        MapExprEngineStatusToDuckDBException(rc, "tqex_expr_eval_in_list_v1");
    }
    dst.row_count = dst_view.row_count;
    dst.has_nulls = (dst_view.has_nulls != 0u);
    state.RecordVariant("expr.in_list", "expr_in_list");
    state.RecordKernelLaunch(1ULL);
    out_col = std::move(dst);
    return true;
}

bool TryEvalStrftimeOnGpu(TcrExecRuntimeState &state, const TcrDeviceTable &input,
                          const BoundFunctionExpression &fn, ExprLoweringSite site,
                          TcrDeviceColumn &out_col) {
    if (fn.children.size() != 2 || !fn.children[0] || !fn.children[1] ||
        fn.return_type.id() != LogicalTypeId::VARCHAR) {
        return false;
    }
    CheckNonBinaryCollationInTypeOrThrow(fn.return_type);
    const StringExprEngineApiTable &api = GetStringExprEngineApi();
    if (!api.library_loaded || api.expr_eval_strftime == nullptr) {
        return HandleExtendedOpUnsupportedOrThrow(state, "strftime",
                                             "tqex_expr_eval_strftime_v1 unavailable");
    }

    const Expression *temporal_expr = nullptr;
    const Expression *fmt_expr = nullptr;
    const LogicalTypeId id0 = fn.children[0]->return_type.id();
    const LogicalTypeId id1 = fn.children[1]->return_type.id();
    if ((id0 == LogicalTypeId::DATE || id0 == LogicalTypeId::TIMESTAMP) &&
        id1 == LogicalTypeId::VARCHAR) {
        temporal_expr = fn.children[0].get();
        fmt_expr = fn.children[1].get();
    } else if (id0 == LogicalTypeId::VARCHAR &&
               (id1 == LogicalTypeId::DATE || id1 == LogicalTypeId::TIMESTAMP)) {
        fmt_expr = fn.children[0].get();
        temporal_expr = fn.children[1].get();
    } else {
        return false;
    }

    bool fmt_is_null = false;
    std::string fmt_str;
    if (!TryExtractConstVarcharScalar(state.exec_ctx.client, *fmt_expr, fmt_is_null, fmt_str)) {
        return HandleExtendedOpUnsupportedOrThrow(state, "strftime",
                                             "non-constant STRFTIME format string is unsupported");
    }
    if (fmt_is_null) {
        out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id);
        state.RecordVariant("expr.strftime", "expr_strftime");
        state.RecordKernelLaunch(1ULL);
        return true;
    }
    std::string fmt_err;
    if (!ValidateExtendedStrftimeFormat(fmt_str, fmt_err)) {
        return HandleExtendedOpUnsupportedOrThrow(state, "strftime", fmt_err);
    }

    TcrDeviceColumn temporal_col = EvaluateExprOnGpu(state, input, *temporal_expr, site);
    if (temporal_col.row_count == 0ULL) {
        out_col = AllocateDeviceColumn(fn.return_type, TQEX_TCR_VARCHAR, 0ULL, 0ULL, true,
                                       state.device_id);
        return true;
    }

    // Compute exact constant byte width (or tight upper bound) from `fmt_str` so constant-width
    // formats (e.g. %Y-%m-%d, %Y-%m, %Y-%m-%d %H:%M:%S) succeed on attempt 0 in 1 single GPU pass
    // without hitting a 256 MiB Pass-1 retry!
    uint64_t const_width = 0ULL;
    uint64_t max_width = 0ULL;
    bool all_fixed = true;
    for (size_t i = 0u; i < fmt_str.size(); ++i) {
        if (fmt_str[i] != '%') {
            const_width += 1ULL;
            max_width += 1ULL;
            continue;
        }
        ++i;
        if (i >= fmt_str.size()) { all_fixed = false; break; }
        const char sp = fmt_str[i];
        if (sp == '%') { const_width += 1ULL; max_width += 1ULL; }
        else if (sp == 'Y') { const_width += 4ULL; max_width += 4ULL; }
        else if (sp == 'm' || sp == 'd' || sp == 'H' || sp == 'M' || sp == 'S' || sp == 'V') {
            const_width += 2ULL; max_width += 2ULL;
        } else if (sp == 'j' || sp == 'a' || sp == 'b') {
            const_width += 3ULL; max_width += 3ULL;
        } else if (sp == 'w' || sp == 'u') {
            const_width += 1ULL; max_width += 1ULL;
        } else if (sp == 'A' || sp == 'B') {
            all_fixed = false; max_width += 9ULL;
        } else {
            all_fixed = false; max_width += 16ULL;
        }
    }
    const uint64_t kMaxFlatVarcharCapInit = 0xF0000000ULL;
    uint64_t byte_cap = 64ULL;
    if (all_fixed && const_width > 0ULL &&
        temporal_col.row_count <= kMaxFlatVarcharCapInit / const_width) {
        byte_cap = std::max<uint64_t>(64ULL, temporal_col.row_count * const_width);
    } else {
        const uint64_t est_per_row = std::max<uint64_t>(16ULL, max_width);
        byte_cap = std::max<uint64_t>(64ULL, temporal_col.row_count * est_per_row);
        const uint64_t kMaxInitialGuess = 1024ULL << 20;
        if (byte_cap > kMaxInitialGuess) {
            byte_cap = kMaxInitialGuess;
        }
    }

    for (int attempt = 0; attempt < 3; ++attempt) {
        TcrDeviceColumn dst = AllocateDeviceColumn(fn.return_type, TQEX_TCR_VARCHAR,
                                                   temporal_col.row_count, byte_cap, true,
                                                   state.device_id);
        const TqexTcrColumnView src_view = temporal_col.MakeView();
        TqexTcrColumnView dst_view = dst.MakeMutableView();
        const int32_t rc =
            api.expr_eval_strftime(&src_view, fmt_str.data(), static_cast<uint32_t>(fmt_str.size()),
                                   &dst_view, state.device_id);
        if (rc == TQEX_EXPR_ERR_BUFFER_TOO_SMALL && attempt < 2) {
            uint64_t next_cap = std::max<uint64_t>(dst_view.byte_count, byte_cap * 2ULL);
            const uint64_t kMaxFlatVarcharCap = 0xF0000000ULL;
            if (next_cap > kMaxFlatVarcharCap && dst_view.byte_count <= kMaxFlatVarcharCap) {
                next_cap = dst_view.byte_count;
            }
            if (next_cap > byte_cap) {
                byte_cap = next_cap;
                continue;
            }
        }
        if (rc == TQEX_EXPR_ERR_UNSUPPORTED) {
            return HandleExtendedOpUnsupportedOrThrow(state, "strftime",
                                                 "unsupported STRFTIME format or temporal type");
        }
        if (rc != TQEX_EXPR_OK) {
            MapExprEngineStatusToDuckDBException(rc, "tqex_expr_eval_strftime_v1");
        }
        dst.row_count = dst_view.row_count;
        dst.byte_count = dst_view.byte_count;
        dst.has_nulls = (dst_view.has_nulls != 0u);
        EnsureVarcharLengthsOnGpu(dst, state.device_id);
        state.RecordVariant("expr.strftime", "expr_strftime");
        state.RecordKernelLaunch(1ULL);
        out_col = std::move(dst);
        return true;
    }
    return false;
}

bool TryEvalTryCastVarcharOnGpu(TcrExecRuntimeState &state, const TcrDeviceColumn &src_col,
                                const LogicalType &target_type, TcrDeviceColumn &out_col) {
    CheckNonBinaryCollationInTypeOrThrow(src_col.logical_type);
    CheckNonBinaryCollationInTypeOrThrow(target_type);
    if (src_col.dtype != TQEX_TCR_VARCHAR) {
        return false;
    }
    if (target_type.id() == LogicalTypeId::VARCHAR) {
        out_col = ShareTcrColumn(src_col);
        out_col.logical_type = target_type;
        return true;
    }
    const StringExprEngineApiTable &api = GetStringExprEngineApi();
    if (!api.library_loaded || api.expr_eval_try_cast_varchar == nullptr) {
        return false;
    }
    TqexTryCastTargetKind target_kind = TQEX_TRYCAST_I64;
    TqexTcrDType phys_dtype = TQEX_TCR_I64;
    int32_t dec_w = 0;
    int32_t dec_s = 0;
    if (!TryMapTryCastTargetKind(target_type, target_kind, phys_dtype, dec_w, dec_s)) {
        return false;
    }
    if (src_col.row_count == 0ULL) {
        out_col =
            AllocateDeviceColumn(target_type, phys_dtype, 0ULL, 0ULL, true, state.device_id);
        return true;
    }

    TcrDeviceColumn dst = AllocateDeviceColumn(target_type, phys_dtype, src_col.row_count, 0ULL,
                                               true, state.device_id);
    const TqexTcrColumnView src_view = src_col.MakeView();
    TqexTcrColumnView dst_view = dst.MakeMutableView();

    const int32_t rc = api.expr_eval_try_cast_varchar(
        &src_view, static_cast<int32_t>(target_kind), dec_w, dec_s, &dst_view, state.device_id);
    if (rc == TQEX_EXPR_ERR_UNSUPPORTED) {
        return HandleExtendedOpUnsupportedOrThrow(state, "try_cast_varchar",
                                             "unsupported TRY_CAST target type");
    }
    if (rc != TQEX_EXPR_OK) {
        MapExprEngineStatusToDuckDBException(rc, "tqex_expr_eval_try_cast_varchar_v1");
    }
    dst.row_count = dst_view.row_count;
    dst.has_nulls = (dst_view.has_nulls != 0u);
    state.RecordVariant("expr.try_cast_varchar", "expr_try_cast_varchar");
    state.RecordKernelLaunch(1ULL);
    out_col = std::move(dst);
    return true;
}

bool TryEvalStringConcatOnGpu(TcrExecRuntimeState &state, const TcrDeviceTable &input,
                              const BoundFunctionExpression &fn, ExprLoweringSite site,
                              TcrDeviceColumn &out_col) {
    if (fn.return_type.id() != LogicalTypeId::VARCHAR) {
        return false;
    }
    CheckNonBinaryCollationInTypeOrThrow(fn.return_type);
    const StringExprEngineApiTable &api = GetStringExprEngineApi();
    if (!api.library_loaded || api.string_concat == nullptr) {
        return false;
    }

    const std::string lname = StringUtil::Lower(fn.function.name);
    uint8_t mode = 0u;
    std::string sep_str;
    uint8_t sep_is_null = 0u;
    std::vector<const Expression *> arg_exprs;

    if (lname == "concat") {
        mode = 0u;
        for (size_t i = 0; i < fn.children.size(); ++i) {
            if (!fn.children[i]) {
                return false;
            }
            arg_exprs.push_back(fn.children[i].get());
        }
        if (arg_exprs.empty()) {
            out_col = MakeConstantColumnOnGpu(Value(""), fn.return_type, input.row_count,
                                              state.device_id);
            state.RecordVariant("str.concat", "string_concat");
            state.RecordKernelLaunch(1ULL);
            return true;
        }
    } else if (lname == "||") {
        mode = 1u;
        FlattenConcatOpTree(fn, arg_exprs);
        if (arg_exprs.empty()) {
            return false;
        }
    } else if (lname == "concat_ws") {
        mode = 2u;
        if (fn.children.empty() || !fn.children[0]) {
            return false;
        }
        bool s_null = false;
        if (!TryExtractConstVarcharScalar(state.exec_ctx.client, *fn.children[0], s_null,
                                          sep_str)) {
            return false;
        }
        sep_is_null = s_null ? 1u : 0u;
        if (s_null) {
            out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id);
            state.RecordVariant("str.concat", "string_concat");
            state.RecordKernelLaunch(1ULL);
            return true;
        }
        for (size_t i = 1u; i < fn.children.size(); ++i) {
            if (!fn.children[i]) {
                return false;
            }
            arg_exprs.push_back(fn.children[i].get());
        }
        if (arg_exprs.empty()) {
            out_col = MakeConstantColumnOnGpu(Value(""), fn.return_type, input.row_count,
                                              state.device_id);
            state.RecordVariant("str.concat", "string_concat");
            state.RecordKernelLaunch(1ULL);
            return true;
        }
        if (arg_exprs.size() > 16u) {
            return false;
        }
    } else {
        return false;
    }

    if (input.row_count == 0ULL) {
        out_col = AllocateDeviceColumn(fn.return_type, TQEX_TCR_VARCHAR, 0ULL, 0ULL, true,
                                       state.device_id);
        return true;
    }

    // Evaluate all arguments; represent constant VARCHAR args as 1-row scalar broadcasts to save
    // VRAM, ensuring at least one input has `row_count == input.row_count`.
    struct ArgSlot {
        bool is_const_null;
        bool is_scalar_broadcast;
        TcrDeviceColumn col;
        ArgSlot() : is_const_null(false), is_scalar_broadcast(false) {}
    };
    std::vector<ArgSlot> slots(arg_exprs.size());
    bool any_full_rows = false;
    for (size_t i = 0; i < arg_exprs.size(); ++i) {
        const Expression &ae = *arg_exprs[i];
        CheckNonBinaryCollationInTypeOrThrow(ae.return_type);
        if (ae.return_type.id() == LogicalTypeId::SQLNULL) {
            slots[i].is_const_null = true;
            slots[i].is_scalar_broadcast = true;
            continue;
        }
        bool c_null = false;
        std::string c_str;
        if (ae.return_type.id() == LogicalTypeId::VARCHAR &&
            TryExtractConstVarcharScalar(state.exec_ctx.client, ae, c_null, c_str)) {
            if (c_null) {
                slots[i].is_const_null = true;
                slots[i].is_scalar_broadcast = true;
            } else {
                slots[i].is_scalar_broadcast = true;
                slots[i].col =
                    MakeConstantColumnOnGpu(Value(c_str), LogicalType::VARCHAR, 1ULL,
                                            state.device_id);
            }
            continue;
        }
        TcrDeviceColumn evaluated = EvaluateExprOnGpu(state, input, ae, site);
        if (evaluated.logical_type.id() != LogicalTypeId::VARCHAR) {
            evaluated = CastColumnOnGpu(state, evaluated, LogicalType::VARCHAR);
        }
        slots[i].col = std::move(evaluated);
        if (slots[i].col.row_count == input.row_count) {
            any_full_rows = true;
        }
    }

    if (!any_full_rows && input.row_count > 1ULL) {
        if (slots[0].is_const_null) {
            slots[0].is_const_null = false;
            slots[0].is_scalar_broadcast = false;
            slots[0].col =
                MakeAllNullColumnOnGpu(LogicalType::VARCHAR, input.row_count, state.device_id);
        } else {
            bool c_null = false;
            std::string c_str;
            (void)TryExtractConstVarcharScalar(state.exec_ctx.client, *arg_exprs[0], c_null, c_str);
            slots[0].is_scalar_broadcast = false;
            slots[0].col = MakeConstantColumnOnGpu(Value(c_str), LogicalType::VARCHAR,
                                                   input.row_count, state.device_id);
        }
    }

    auto make_slot_view = [&](const ArgSlot &sl) -> TqexTcrColumnView {
        if (sl.is_const_null) {
            return MakeConstNullVarcharBroadcastView();
        }
        return sl.col.MakeView();
    };

    const char *sep_ptr = sep_str.empty() ? nullptr : sep_str.data();
    const uint32_t sep_len = static_cast<uint32_t>(sep_str.size());

    if (slots.size() <= 16u) {
        std::vector<TqexTcrColumnView> views;
        views.reserve(slots.size());
        for (size_t i = 0; i < slots.size(); ++i) {
            views.push_back(make_slot_view(slots[i]));
        }
        return EvalStringConcatBatchOnGpu(state, api, views, mode, sep_ptr, sep_len, sep_is_null,
                                          fn.return_type, out_col);
    }

    // Associative chunked fold for >16 arguments (modes 0 and 1).
    size_t pos = 0u;
    TcrDeviceColumn acc;
    bool have_acc = false;
    while (pos < slots.size()) {
        std::vector<TqexTcrColumnView> batch_views;
        batch_views.reserve(16u);
        if (have_acc) {
            batch_views.push_back(acc.MakeView());
        }
        while (pos < slots.size() && batch_views.size() < 16u) {
            batch_views.push_back(make_slot_view(slots[pos]));
            ++pos;
        }
        TcrDeviceColumn next_acc;
        if (!EvalStringConcatBatchOnGpu(state, api, batch_views, mode, nullptr, 0u, 0u,
                                        fn.return_type, next_acc)) {
            return false;
        }
        acc = std::move(next_acc);
        have_acc = true;
    }
    out_col = std::move(acc);
    return true;
}

namespace {

bool PlanLiteralRegexpReplace(const BoundFunctionExpression &fn, std::string &pattern,
                              std::string &rewrite, uint8_t &mode, bool &null_result) {
    if (!StringUtil::CIEquals(fn.function.name, "regexp_replace") ||
        (fn.children.size() != 3u && fn.children.size() != 4u) ||
        fn.return_type.id() != LogicalTypeId::VARCHAR ||
        !StringType::GetCollation(fn.return_type).empty()) return false;
    std::string options;
    null_result = false;
    for (size_t i = 0; i < fn.children.size(); ++i) {
        const auto &arg = fn.children[i];
        if (!arg || arg->return_type.id() != LogicalTypeId::VARCHAR ||
            !StringType::GetCollation(arg->return_type).empty()) return false;
        if (!i) continue;
        bool is_null = false;
        std::string &value = i == 1 ? pattern : i == 2 ? rewrite : options;
        if (!expr_lower_detail::TryExtractConstVarchar(*arg, is_null, value)) return false;
        null_result = null_result || is_null;
    }
    return ParseLiteralRegexpReplace(pattern, rewrite, options, mode);
}

bool PlanGeneralRegexpReplace(const BoundFunctionExpression &fn, std::string &pattern,
                              std::string &rewrite, std::string &options, bool &null_result) {
    if (!StringUtil::CIEquals(fn.function.name, "regexp_replace") ||
        (fn.children.size() != 3u && fn.children.size() != 4u) ||
        fn.return_type.id() != LogicalTypeId::VARCHAR ||
        !StringType::GetCollation(fn.return_type).empty()) {
        return false;
    }
    options.clear();
    null_result = false;
    for (size_t i = 0u; i < fn.children.size(); ++i) {
        const auto &arg = fn.children[i];
        if (!arg || arg->return_type.id() != LogicalTypeId::VARCHAR ||
            !StringType::GetCollation(arg->return_type).empty()) {
            return false;
        }
        if (i == 0u) continue;
        bool is_null = false;
        std::string &val = (i == 1u) ? pattern : ((i == 2u) ? rewrite : options);
        if (!expr_lower_detail::TryExtractConstVarchar(*arg, is_null, val)) return false;
        null_result = null_result || is_null;
    }
    if (null_result) return true;
    std::string fail_reason;
    return ValidateGeneralRegexpReplace(pattern, rewrite, options, fail_reason);
}

} // namespace

bool CanEvalLiteralRegexpReplace(const BoundFunctionExpression &fn) {
    std::string pattern, rewrite, options;
    uint8_t mode = 0u;
    bool null_result = false;
    if (PlanLiteralRegexpReplace(fn, pattern, rewrite, mode, null_result)) {
        return true;
    }
    return PlanGeneralRegexpReplace(fn, pattern, rewrite, options, null_result);
}

bool TryEvalStringReplaceOnGpu(TcrExecRuntimeState &state, const TcrDeviceTable &input,
                               const BoundFunctionExpression &fn, ExprLoweringSite site,
                               TcrDeviceColumn &out_col) {
    uint8_t mode = TQEX_REPLACE_ALL;
    bool null_result = false;
    std::string from_str, to_str;
    if (StringUtil::CIEquals(fn.function.name, "regexp_replace")) {
        if (!PlanLiteralRegexpReplace(fn, from_str, to_str, mode, null_result)) return false;
    } else {
        if (fn.children.size() != 3 || fn.return_type.id() != LogicalTypeId::VARCHAR) return false;
        for (const auto &arg : fn.children) {
            if (!arg || arg->return_type.id() != LogicalTypeId::VARCHAR) return false;
            CheckNonBinaryCollationInTypeOrThrow(arg->return_type);
        }
        CheckNonBinaryCollationInTypeOrThrow(fn.return_type);
        bool from_null = false, to_null = false;
        if (!TryExtractConstVarcharScalar(state.exec_ctx.client, *fn.children[1], from_null, from_str) ||
            !TryExtractConstVarcharScalar(state.exec_ctx.client, *fn.children[2], to_null, to_str)) {
            return false;
        }
        null_result = from_null || to_null;
    }

    const StringExprEngineApiTable &api = GetStringExprEngineApi();
    if (!api.library_loaded || api.string_replace_split == nullptr) {
        return false;
    }

    if (null_result) {
        out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id);
        state.RecordVariant("str.replace", "string_replace");
        state.RecordKernelLaunch(1ULL);
        return true;
    }

    TcrDeviceColumn src = EvaluateExprOnGpu(state, input, *fn.children[0], site);
    if (src.row_count == 0ULL) {
        out_col = AllocateDeviceColumn(fn.return_type, TQEX_TCR_VARCHAR, 0ULL, 0ULL, true,
                                       state.device_id);
        return true;
    }

    const TqexTcrColumnView src_view = src.MakeView();
    ScopedRawTcrViewGuard raw_guard(state.device_id);
    const int32_t rc = api.string_replace_split(
        &src_view, mode, from_str.empty() ? nullptr : from_str.data(),
        static_cast<uint32_t>(from_str.size()), to_str.empty() ? nullptr : to_str.data(),
        static_cast<uint32_t>(to_str.size()), 0LL, &raw_guard.view, state.device_id);
    if (rc == TQEX_STRING_ERR_UNSUPPORTED_OP) {
        return HandleExtendedOpUnsupportedOrThrow(state, "replace",
                                             "unsupported GPU REPLACE operation");
    }
    if (rc == TQEX_STRING_ERR_BUFFER_TOO_SMALL) {
        throw TcrFlatVarcharOverflowException(
            "NATIVE_PLAN_UNAVAILABLE: tqex_string_replace_split_v1:replace: materialized flat VARCHAR output exceeds 32-bit offset limit");
    }
    if (rc != TQEX_STRING_OK) {
        MapStringEngineStatusToDuckDBException(rc, "tqex_string_replace_split_v1:replace");
    }
    out_col = AdoptRawViewToOwnedColumnOnGpu(raw_guard, fn.return_type, TQEX_TCR_VARCHAR,
                                             state.device_id);
    state.RecordVariant("str.replace", "string_replace");
    state.RecordKernelLaunch(1ULL);
    return true;
}

namespace {

bool EvalSplitPartCoreOnGpu(TcrExecRuntimeState &state, const TcrDeviceTable &input,
                            const Expression &src_expr, const Expression &delim_expr,
                            const Expression &idx_expr, const LogicalType &out_ltype,
                            bool coalesce_nulls_to_empty, ExprLoweringSite site,
                            TcrDeviceColumn &out_col) {
    CheckNonBinaryCollationInTypeOrThrow(src_expr.return_type);
    CheckNonBinaryCollationInTypeOrThrow(delim_expr.return_type);
    CheckNonBinaryCollationInTypeOrThrow(out_ltype);

    const StringExprEngineApiTable &api = GetStringExprEngineApi();
    if (!api.library_loaded || api.string_replace_split == nullptr) {
        return false;
    }

    bool delim_null = false;
    std::string delim_str;
    bool idx_null = false;
    int64_t idx_val = 0LL;
    if (!TryExtractConstVarcharScalar(state.exec_ctx.client, delim_expr, delim_null, delim_str) ||
        !TryExtractConstInt64Scalar(state.exec_ctx.client, idx_expr, idx_null, idx_val)) {
        return false;
    }
    if (delim_null || idx_null) {
        out_col = coalesce_nulls_to_empty
                      ? MakeConstantColumnOnGpu(Value(""), out_ltype, input.row_count,
                                                state.device_id)
                      : MakeAllNullColumnOnGpu(out_ltype, input.row_count, state.device_id);
        state.RecordVariant("str.split_part", "string_split_part");
        state.RecordKernelLaunch(1ULL);
        return true;
    }

    // DuckDB 1.3.0: `split_part(s, delim, 0)` evaluates `array_extract(..., 0)` -> NULL,
    // which `COALESCE(..., '')` turns into `''` (and outer CASE preserves NULL for NULL `s`).
    if (idx_val == 0LL) {
        if (coalesce_nulls_to_empty) {
            out_col =
                MakeConstantColumnOnGpu(Value(""), out_ltype, input.row_count, state.device_id);
            state.RecordVariant("str.split_part", "string_split_part");
            state.RecordKernelLaunch(1ULL);
            return true;
        }
        TcrDeviceColumn src = EvaluateExprOnGpu(state, input, src_expr, site);
        if (src.row_count == 0ULL) {
            out_col = AllocateDeviceColumn(out_ltype, TQEX_TCR_VARCHAR, 0ULL, 0ULL, true,
                                           state.device_id);
            return true;
        }
        if (api.string_case_when != nullptr) {
            TcrDeviceColumn flat_src =
                src.IsStoreRef() ? MaterializeStoreRefToFlatOnGpu(src, state.device_id)
                                 : ShareTcrColumn(src);
            TqexExprProgramDesc p;
            std::memset(&p, 0, sizeof(p));
            p.num_instructions = 2u;
            p.output_reg = 1u;
            p.output_dtype = TQEX_TCR_BOOL;
            p.num_inputs = 1u;
            p.max_live_regs = 2u;
            p.instructions[0].opcode = TQEX_EOP_COLUMN;
            p.instructions[0].dst_reg = 0u;
            p.instructions[0].src0_reg = 0u;
            p.instructions[0].result_type = TQEX_TCR_VARCHAR;
            p.instructions[1].opcode = TQEX_EOP_IS_NOT_NULL;
            p.instructions[1].dst_reg = 1u;
            p.instructions[1].src0_reg = 0u;
            p.instructions[1].result_type = TQEX_TCR_BOOL;
            std::vector<const TcrDeviceColumn *> ins(1u, &flat_src);
            TcrDeviceColumn is_nn = RunCompiledProgramOnGpu(state, p, ins, LogicalType::BOOLEAN);
            TcrDeviceColumn empty_lit =
                MakeConstantColumnOnGpu(Value(""), out_ltype, 1ULL, state.device_id);
            TqexTcrColumnView cv = is_nn.MakeView();
            TqexTcrColumnView tv = empty_lit.MakeView();
            ScopedRawTcrViewGuard raw_guard(state.device_id);
            const int32_t rc = api.string_case_when(&cv, &tv, 1u, nullptr, src.row_count,
                                                    &raw_guard.view, state.device_id);
            if (rc == TQEX_STRING_OK) {
                out_col = AdoptRawViewToOwnedColumnOnGpu(raw_guard, out_ltype,
                                                         TQEX_TCR_VARCHAR, state.device_id);
                state.RecordVariant("str.split_part", "string_split_part");
                state.RecordKernelLaunch(1ULL);
                return true;
            }
        }
        return HandleExtendedOpUnsupportedOrThrow(state, "split_part",
                                             "split_part index 0 unsupported");
    }

    TcrDeviceColumn src = EvaluateExprOnGpu(state, input, src_expr, site);
    if (src.row_count == 0ULL) {
        out_col = AllocateDeviceColumn(out_ltype, TQEX_TCR_VARCHAR, 0ULL, 0ULL, true,
                                       state.device_id);
        return true;
    }

    const TqexTcrColumnView src_view = src.MakeView();
    ScopedRawTcrViewGuard raw_guard(state.device_id);
    const int32_t rc = api.string_replace_split(
        &src_view, 1u, delim_str.empty() ? nullptr : delim_str.data(),
        static_cast<uint32_t>(delim_str.size()), nullptr, 0u, idx_val, &raw_guard.view,
        state.device_id);
    if (rc == TQEX_STRING_ERR_UNSUPPORTED_OP) {
        return HandleExtendedOpUnsupportedOrThrow(state, "split_part",
                                             "unsupported GPU SPLIT_PART operation");
    }
    if (rc == TQEX_STRING_ERR_BUFFER_TOO_SMALL) {
        throw TcrFlatVarcharOverflowException(
            "NATIVE_PLAN_UNAVAILABLE: tqex_string_replace_split_v1:split_part: materialized flat VARCHAR output exceeds 32-bit offset limit");
    }
    if (rc != TQEX_STRING_OK) {
        MapStringEngineStatusToDuckDBException(rc, "tqex_string_replace_split_v1:split_part");
    }
    TcrDeviceColumn res = AdoptRawViewToOwnedColumnOnGpu(raw_guard, out_ltype,
                                                         TQEX_TCR_VARCHAR, state.device_id);
    state.RecordVariant("str.split_part", "string_split_part");
    state.RecordKernelLaunch(1ULL);

    if (coalesce_nulls_to_empty && res.has_nulls && api.string_concat != nullptr) {
        // `CONCAT(res)` maps NULL rows to non-NULL `""` while preserving every non-NULL string.
        std::vector<TqexTcrColumnView> single(1u, res.MakeView());
        TcrDeviceColumn coalesced;
        if (EvalStringConcatBatchOnGpu(state, api, single, 0u, nullptr, 0u, 0u, out_ltype,
                                       coalesced)) {
            out_col = std::move(coalesced);
            return true;
        }
    }
    out_col = std::move(res);
    return true;
}

} // namespace

bool TryEvalSplitPartFuncOnGpu(TcrExecRuntimeState &state, const TcrDeviceTable &input,
                               const BoundFunctionExpression &fn, ExprLoweringSite site,
                               TcrDeviceColumn &out_col) {
    if (fn.children.size() != 3 || !fn.children[0] || !fn.children[1] || !fn.children[2] ||
        fn.children[0]->return_type.id() != LogicalTypeId::VARCHAR ||
        fn.children[1]->return_type.id() != LogicalTypeId::VARCHAR ||
        !fn.children[2]->return_type.IsIntegral() ||
        fn.return_type.id() != LogicalTypeId::VARCHAR) {
        return false;
    }
    return EvalSplitPartCoreOnGpu(state, input, *fn.children[0], *fn.children[1], *fn.children[2],
                                  fn.return_type, false, site, out_col);
}

bool TryEvalSplitPartCoalesceOnGpu(TcrExecRuntimeState &state, const TcrDeviceTable &input,
                                   const BoundOperatorExpression &op, ExprLoweringSite site,
                                   TcrDeviceColumn &out_col) {
    const Expression *src_expr = nullptr;
    const Expression *delim_expr = nullptr;
    const Expression *idx_expr = nullptr;
    if (!IsSplitPartCoalescePattern(op, &src_expr, &delim_expr, &idx_expr)) {
        return false;
    }
    return EvalSplitPartCoreOnGpu(state, input, *src_expr, *delim_expr, *idx_expr, op.return_type,
                                  true, site, out_col);
}

bool TryEvalStringRegexpOnGpu(TcrExecRuntimeState &state, const TcrDeviceTable &input,
                              const BoundFunctionExpression &fn, ExprLoweringSite site,
                              TcrDeviceColumn &out_col) {
    const std::string lname = StringUtil::Lower(fn.function.name);
    uint8_t op_mode = 0u;
    TqexTcrDType out_dtype = TQEX_TCR_BOOL;
    const Expression *src_expr = nullptr;
    const Expression *pat_expr = nullptr;
    const Expression *group_expr = nullptr;
    const Expression *opts_expr = nullptr;

    if (lname == "regexp_matches" || lname == "regexp_full_match") {
        if ((fn.children.size() != 2 && fn.children.size() != 3) || !fn.children[0] ||
            !fn.children[1] || fn.children[0]->return_type.id() != LogicalTypeId::VARCHAR ||
            fn.children[1]->return_type.id() != LogicalTypeId::VARCHAR ||
            fn.return_type.id() != LogicalTypeId::BOOLEAN) {
            return false;
        }
        if (fn.children.size() == 3 &&
            (!fn.children[2] || fn.children[2]->return_type.id() != LogicalTypeId::VARCHAR)) {
            return false;
        }
        op_mode = (lname == "regexp_full_match") ? 1u : 0u;
        out_dtype = TQEX_TCR_BOOL;
        src_expr = fn.children[0].get();
        pat_expr = fn.children[1].get();
        if (fn.children.size() == 3) {
            opts_expr = fn.children[2].get();
        }
    } else if (lname == "regexp_extract") {
        // Guard against DuckDB's STRUCT-returning `regexp_extract(s, pat, name_list)` overload.
        if (fn.return_type.id() != LogicalTypeId::VARCHAR ||
            fn.children.size() < 2 || fn.children.size() > 4 || !fn.children[0] ||
            !fn.children[1] || fn.children[0]->return_type.id() != LogicalTypeId::VARCHAR ||
            fn.children[1]->return_type.id() != LogicalTypeId::VARCHAR) {
            return false;
        }
        if (fn.children.size() >= 3) {
            if (!fn.children[2] || !fn.children[2]->return_type.IsIntegral()) {
                return false;
            }
            group_expr = fn.children[2].get();
        }
        if (fn.children.size() == 4) {
            if (!fn.children[3] || fn.children[3]->return_type.id() != LogicalTypeId::VARCHAR) {
                return false;
            }
            opts_expr = fn.children[3].get();
        }
        op_mode = 2u;
        out_dtype = TQEX_TCR_VARCHAR;
        src_expr = fn.children[0].get();
        pat_expr = fn.children[1].get();
    } else {
        return false;
    }

    CheckNonBinaryCollationInTypeOrThrow(src_expr->return_type);
    CheckNonBinaryCollationInTypeOrThrow(pat_expr->return_type);
    CheckNonBinaryCollationInTypeOrThrow(fn.return_type);

    const StringExprEngineApiTable &api = GetStringExprEngineApi();
    if (!api.library_loaded || api.string_regexp == nullptr) {
        return HandleExtendedOpUnsupportedOrThrow(state, lname.c_str(),
                                             "tqex_string_regexp_v1 unavailable");
    }

    bool pat_null = false;
    std::string pat_str;
    if (!TryExtractConstVarcharScalar(state.exec_ctx.client, *pat_expr, pat_null, pat_str)) {
        return HandleExtendedOpUnsupportedOrThrow(state, lname.c_str(),
                                             "non-constant regex pattern is unsupported");
    }

    bool group_null = false;
    int64_t group_val = 0LL;
    if (group_expr != nullptr) {
        if (!TryExtractConstInt64Scalar(state.exec_ctx.client, *group_expr, group_null,
                                        group_val)) {
            return HandleExtendedOpUnsupportedOrThrow(state, lname.c_str(),
                                                 "non-constant capture group index is unsupported");
        }
    }

    bool opts_null = false;
    std::string opts_str;
    if (opts_expr != nullptr) {
        if (!TryExtractConstVarcharScalar(state.exec_ctx.client, *opts_expr, opts_null, opts_str)) {
            return HandleExtendedOpUnsupportedOrThrow(state, lname.c_str(),
                                                 "non-constant regex options are unsupported");
        }
    }

    if (pat_null || group_null || opts_null) {
        out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id);
        state.RecordVariant("str.regexp", "string_regexp");
        state.RecordKernelLaunch(1ULL);
        return true;
    }

    if (group_val < 0LL || group_val > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
        return HandleExtendedOpUnsupportedOrThrow(state, lname.c_str(),
                                             "capture group index out of supported range");
    }

    std::string re_err;
    if (!ValidateExtendedRegexpPatternAndOptions(pat_str, opts_str, re_err)) {
        return HandleExtendedOpUnsupportedOrThrow(state, lname.c_str(), re_err);
    }

    TcrDeviceColumn src = EvaluateExprOnGpu(state, input, *src_expr, site);
    if (src.row_count == 0ULL) {
        out_col = AllocateDeviceColumn(fn.return_type, out_dtype, 0ULL, 0ULL, true,
                                       state.device_id);
        return true;
    }

    const TqexTcrColumnView src_view = src.MakeView();
    ScopedRawTcrViewGuard raw_guard(state.device_id);
    const int32_t rc = api.string_regexp(
        &src_view, op_mode, pat_str.empty() ? nullptr : pat_str.data(),
        static_cast<uint32_t>(pat_str.size()), opts_str.empty() ? nullptr : opts_str.data(),
        static_cast<uint32_t>(opts_str.size()), static_cast<int32_t>(group_val), &raw_guard.view,
        state.device_id);
    if (rc == TQEX_STRING_ERR_UNSUPPORTED_OP) {
        return HandleExtendedOpUnsupportedOrThrow(
            state, lname.c_str(),
            "regex pattern, options, or capture group outside native GPU NFA/PikeVM subset");
    }
    if (rc == TQEX_STRING_ERR_BUFFER_TOO_SMALL) {
        throw TcrFlatVarcharOverflowException(
            "NATIVE_PLAN_UNAVAILABLE: tqex_string_regexp_v1: materialized flat VARCHAR output exceeds 32-bit offset limit");
    }
    if (rc != TQEX_STRING_OK) {
        MapStringEngineStatusToDuckDBException(rc, "tqex_string_regexp_v1");
    }

    out_col =
        AdoptRawViewToOwnedColumnOnGpu(raw_guard, fn.return_type, out_dtype, state.device_id);
    state.RecordVariant("str.regexp", "string_regexp");
    state.RecordKernelLaunch(1ULL);
    return true;
}

bool TryEvalVarcharCaseWhenOnGpu(TcrExecRuntimeState &state, const TcrDeviceTable &input,
                                 const BoundCaseExpression &ce, ExprLoweringSite site,
                                 TcrDeviceColumn &out_col) {
    if (ce.return_type.id() != LogicalTypeId::VARCHAR || ce.case_checks.empty()) {
        return false;
    }
    CheckNonBinaryCollationInTypeOrThrow(ce.return_type);
    const StringExprEngineApiTable &api = GetStringExprEngineApi();
    if (!api.library_loaded || api.string_case_when == nullptr) {
        return false;
    }
    if (input.row_count == 0ULL) {
        out_col = AllocateDeviceColumn(ce.return_type, TQEX_TCR_VARCHAR, 0ULL, 0ULL, true,
                                       state.device_id);
        return true;
    }

    struct BranchValSlot {
        bool is_const_null;
        TcrDeviceColumn col;
        BranchValSlot() : is_const_null(false) {}
    };

    auto eval_varchar_branch = [&](const Expression &e, BranchValSlot &slot) {
        CheckNonBinaryCollationInTypeOrThrow(e.return_type);
        if (e.return_type.id() == LogicalTypeId::SQLNULL) {
            slot.is_const_null = true;
            return;
        }
        bool c_null = false;
        std::string c_str;
        if (e.return_type.id() == LogicalTypeId::VARCHAR &&
            TryExtractConstVarcharScalar(state.exec_ctx.client, e, c_null, c_str)) {
            if (c_null) {
                slot.is_const_null = true;
            } else {
                slot.col = MakeConstantColumnOnGpu(Value(c_str), ce.return_type, 1ULL,
                                                   state.device_id);
            }
            return;
        }
        TcrDeviceColumn v = EvaluateExprOnGpu(state, input, e, site);
        if (v.logical_type != ce.return_type) {
            v = CastColumnOnGpu(state, v, ce.return_type);
        }
        slot.col = std::move(v);
    };

    const size_t total_branches = ce.case_checks.size();
    std::vector<TcrDeviceColumn> cond_cols(total_branches);
    std::vector<BranchValSlot> then_slots(total_branches);
    for (size_t b = 0; b < total_branches; ++b) {
        const BoundCaseCheck &chk = ce.case_checks[b];
        TcrDeviceColumn c = EvaluateExprOnGpu(state, input, *chk.when_expr, site);
        if (c.dtype != TQEX_TCR_BOOL) {
            c = CastColumnOnGpu(state, c, LogicalType::BOOLEAN);
        }
        if (c.IsStoreRef()) {
            EnsureFlatOnGpu(c, state.device_id);
        }
        cond_cols[b] = std::move(c);
        eval_varchar_branch(*chk.then_expr, then_slots[b]);
    }

    BranchValSlot else_slot;
    bool has_else = false;
    if (ce.else_expr) {
        eval_varchar_branch(*ce.else_expr, else_slot);
        has_else = !else_slot.is_const_null;
    }

    // Native `tqex_string_case_when_v1` supports up to 256 branches per call; chunk from the back
    // when >256 branches are present so arbitrary branch counts execute natively on GPU.
    const size_t kMaxNativeBranches = 256u;
    TcrDeviceColumn running_else;
    bool have_running_else = false;
    size_t end = total_branches;
    while (end > 0u) {
        const size_t start = (end > kMaxNativeBranches) ? (end - kMaxNativeBranches) : 0u;
        const size_t count = end - start;

        std::vector<TqexTcrColumnView> c_views;
        std::vector<TqexTcrColumnView> t_views;
        c_views.reserve(count);
        t_views.reserve(count);
        for (size_t b = start; b < end; ++b) {
            c_views.push_back(cond_cols[b].MakeView());
            t_views.push_back(then_slots[b].is_const_null ? MakeConstNullVarcharBroadcastView()
                                                          : then_slots[b].col.MakeView());
        }

        TqexTcrColumnView else_view;
        const TqexTcrColumnView *else_ptr = nullptr;
        if (have_running_else) {
            else_view = running_else.MakeView();
            else_ptr = &else_view;
        } else if (has_else) {
            else_view = else_slot.col.MakeView();
            else_ptr = &else_view;
        }

        ScopedRawTcrViewGuard raw_guard(state.device_id);
        const int32_t rc = api.string_case_when(
            c_views.data(), t_views.data(), static_cast<uint32_t>(count), else_ptr,
            input.row_count, &raw_guard.view, state.device_id);
        if (rc == TQEX_STRING_ERR_UNSUPPORTED_OP) {
            return HandleExtendedOpUnsupportedOrThrow(state, "case_when_varchar",
                                                 "unsupported GPU VARCHAR CASE WHEN");
        }
        if (rc == TQEX_STRING_ERR_BUFFER_TOO_SMALL) {
            throw TcrFlatVarcharOverflowException(
                "NATIVE_PLAN_UNAVAILABLE: tqex_string_case_when_v1: materialized flat VARCHAR output exceeds 32-bit offset limit");
        }
            if (rc != TQEX_STRING_OK) {
            MapStringEngineStatusToDuckDBException(rc, "tqex_string_case_when_v1");
        }
        running_else = AdoptRawViewToOwnedColumnOnGpu(raw_guard, ce.return_type,
                                                      TQEX_TCR_VARCHAR, state.device_id);
        have_running_else = true;
        state.RecordVariant("str.case_when", "string_case_when");
        state.RecordKernelLaunch(1ULL);
        end = start;
    }

    out_col = std::move(running_else);
    return true;
}

// ============================================================================
// General GPU Thompson-NFA REGEXP_REPLACE + Fused Zero-Intermediate String
// Chains + Direct Contiguous StoreRef Slice Transforms + Single-Pass E3 Helpers
// ============================================================================

namespace {

uint32_t TrimSideFlagsFromName(const std::string &lname, bool &is_trim_out) {
    is_trim_out = true;
    if (lname == "trim" || lname == "btrim") return 3u;
    if (lname == "ltrim") return 1u;
    if (lname == "rtrim") return 2u;
    is_trim_out = false;
    return 0u;
}

struct MatchedFusedChainSpec {
    const Expression *base_src;
    TqexFusedStringChainDesc desc;
    std::string arg0_store;
    std::string arg1_store;
    TqexTcrDType out_dtype;
    bool const_null_result;

    MatchedFusedChainSpec()
        : base_src(nullptr), out_dtype(TQEX_TCR_VARCHAR), const_null_result(false) {
        std::memset(&desc, 0, sizeof(desc));
    }

    void SyncPtrs() {
        desc.arg0_bytes = arg0_store.empty()
                              ? nullptr
                              : reinterpret_cast<const uint8_t *>(arg0_store.data());
        desc.arg0_len = static_cast<uint32_t>(arg0_store.size());
        desc.arg1_bytes = arg1_store.empty()
                              ? nullptr
                              : reinterpret_cast<const uint8_t *>(arg1_store.data());
        desc.arg1_len = static_cast<uint32_t>(arg1_store.size());
    }
};

bool HasBinaryCollation(const LogicalType &t) {
    return t.id() != LogicalTypeId::VARCHAR || StringType::GetCollation(t).empty();
}

// Matches fused zero-intermediate string chains (2-op chains). When `client_opt` is non-null,
// folds constant scalar expressions; when null (plan-time shape check), uses pure AST constants.
bool MatchFusedStringChain(ClientContext *client_opt, const BoundFunctionExpression &fn,
                           MatchedFusedChainSpec &out) {
    out = MatchedFusedChainSpec();
    const std::string lname = StringUtil::Lower(fn.function.name);
    auto get_const_str = [&](const Expression &e, bool &is_null, std::string &val) -> bool {
        if (client_opt != nullptr) {
            return TryExtractConstVarcharScalar(*client_opt, e, is_null, val);
        }
        return expr_lower_detail::TryExtractConstVarchar(e, is_null, val);
    };
    auto get_const_i64 = [&](const Expression &e, bool &is_null, int64_t &val) -> bool {
        if (client_opt != nullptr) {
            return TryExtractConstInt64Scalar(*client_opt, e, is_null, val);
        }
        is_null = false;
        if (expr_lower_detail::IsNullConstExpr(e)) {
            is_null = true;
            val = 0LL;
            return true;
        }
        return expr_lower_detail::TryExtractConstInt64(e, val);
    };

    // 1. LENGTH / STRLEN wrapping TRIM / REPLACE / SUBSTR / LEFT / RIGHT / LOWER / UPPER
    if ((lname == "length" || lname == "char_length" || lname == "character_length" ||
         lname == "strlen" || lname == "octet_length") &&
        fn.children.size() == 1u && fn.children[0] &&
        fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
        fn.children[0]->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
        if (!HasBinaryCollation(fn.children[0]->return_type)) return false;
        const bool is_bytes = (lname == "strlen" || lname == "octet_length");
        const BoundFunctionExpression &inner = fn.children[0]->Cast<BoundFunctionExpression>();
        const std::string iname = StringUtil::Lower(inner.function.name);
        out.out_dtype = TQEX_TCR_I64;

        bool is_trim = false;
        const uint32_t tflags = TrimSideFlagsFromName(iname, is_trim);
        if (is_trim && (inner.children.size() == 1u || inner.children.size() == 2u) &&
            inner.children[0] && inner.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
            HasBinaryCollation(inner.children[0]->return_type)) {
            out.base_src = inner.children[0].get();
            out.desc.trim_side_flags = tflags;
            if (inner.children.size() == 1u) {
                out.desc.chain_kind =
                    is_bytes ? TQEX_STR_CHAIN_STRLEN_TRIM_WS : TQEX_STR_CHAIN_LENGTH_TRIM_WS;
                return true;
            }
            if (inner.children[1] &&
                inner.children[1]->return_type.id() == LogicalTypeId::VARCHAR &&
                HasBinaryCollation(inner.children[1]->return_type)) {
                bool cn = false;
                if (get_const_str(*inner.children[1], cn, out.arg0_store)) {
                    out.const_null_result = cn;
                    out.desc.chain_kind = is_bytes ? TQEX_STR_CHAIN_STRLEN_TRIM_CHARS
                                                   : TQEX_STR_CHAIN_LENGTH_TRIM_CHARS;
                    out.SyncPtrs();
                    return true;
                }
            }
            return false;
        }
        if (iname == "replace" && inner.children.size() == 3u && inner.children[0] &&
            inner.children[1] && inner.children[2] &&
            inner.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
            inner.children[1]->return_type.id() == LogicalTypeId::VARCHAR &&
            inner.children[2]->return_type.id() == LogicalTypeId::VARCHAR &&
            HasBinaryCollation(inner.children[0]->return_type)) {
            bool fn_null = false, tn_null = false;
            if (get_const_str(*inner.children[1], fn_null, out.arg0_store) &&
                get_const_str(*inner.children[2], tn_null, out.arg1_store)) {
                out.base_src = inner.children[0].get();
                out.const_null_result = fn_null || tn_null;
                out.desc.chain_kind =
                    is_bytes ? TQEX_STR_CHAIN_STRLEN_REPLACE : TQEX_STR_CHAIN_LENGTH_REPLACE;
                out.SyncPtrs();
                return true;
            }
            return false;
        }
        if ((iname == "substring" || iname == "substr") &&
            (inner.children.size() == 2u || inner.children.size() == 3u) &&
            inner.children[0] && inner.children[1] &&
            inner.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
            HasBinaryCollation(inner.children[0]->return_type)) {
            bool sn = false, ln = false;
            int64_t sp = 1LL, sl = -1LL;
            const bool ok_s = get_const_i64(*inner.children[1], sn, sp);
            const bool ok_l = (inner.children.size() == 2u) ||
                              (inner.children[2] && get_const_i64(*inner.children[2], ln, sl));
            if (ok_s && ok_l) {
                out.base_src = inner.children[0].get();
                out.const_null_result = sn || ln;
                out.desc.chain_kind =
                    is_bytes ? TQEX_STR_CHAIN_STRLEN_SUBSTR : TQEX_STR_CHAIN_LENGTH_SUBSTR;
                out.desc.slice_mode = 0u;
                out.desc.start_pos = sp;
                out.desc.slice_len = (inner.children.size() == 2u) ? -1LL : (sl < 0LL ? 0LL : sl);
                return true;
            }
            return false;
        }
        if ((iname == "left" || iname == "right") && inner.children.size() == 2u &&
            inner.children[0] && inner.children[1] &&
            inner.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
            HasBinaryCollation(inner.children[0]->return_type)) {
            bool nn = false;
            int64_t nv = 0LL;
            if (get_const_i64(*inner.children[1], nn, nv)) {
                out.base_src = inner.children[0].get();
                out.const_null_result = nn;
                out.desc.chain_kind =
                    is_bytes ? TQEX_STR_CHAIN_STRLEN_SUBSTR : TQEX_STR_CHAIN_LENGTH_SUBSTR;
                out.desc.slice_mode = (iname == "left") ? 1u : 2u;
                out.desc.slice_len = nv;
                return true;
            }
            return false;
        }
        if ((iname == "lower" || iname == "lcase" || iname == "upper" || iname == "ucase") &&
            inner.children.size() == 1u && inner.children[0] &&
            inner.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
            HasBinaryCollation(inner.children[0]->return_type)) {
            const bool up = (iname == "upper" || iname == "ucase");
            out.base_src = inner.children[0].get();
            out.desc.chain_kind =
                is_bytes ? (up ? TQEX_STR_CHAIN_STRLEN_UPPER : TQEX_STR_CHAIN_STRLEN_LOWER)
                         : (up ? TQEX_STR_CHAIN_LENGTH_UPPER : TQEX_STR_CHAIN_LENGTH_LOWER);
            return true;
        }
        return false;
    }

    // 2. LOWER(s) [NOT] LIKE pat / UPPER(s) [NOT] LIKE pat (incl. like_escape with no active esc)
    if ((lname == "~~" || lname == "!~~" || lname == "like_escape" ||
         lname == "not_like_escape") &&
        ((fn.children.size() == 2u && (lname == "~~" || lname == "!~~")) ||
         (fn.children.size() == 3u && (lname == "like_escape" || lname == "not_like_escape"))) &&
        fn.children[0] && fn.children[1] &&
        fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
        fn.children[0]->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION &&
        HasBinaryCollation(fn.children[0]->return_type)) {
        const BoundFunctionExpression &inner = fn.children[0]->Cast<BoundFunctionExpression>();
        const std::string iname = StringUtil::Lower(inner.function.name);
        if ((iname == "lower" || iname == "lcase" || iname == "upper" || iname == "ucase") &&
            inner.children.size() == 1u && inner.children[0] &&
            inner.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
            HasBinaryCollation(inner.children[0]->return_type)) {
            bool pat_null = false;
            if (!get_const_str(*fn.children[1], pat_null, out.arg0_store)) return false;
            bool esc_null = false;
            if (fn.children.size() == 3u) {
                std::string esc_str;
                if (!fn.children[2] || !get_const_str(*fn.children[2], esc_null, esc_str)) {
                    return false;
                }
                if (!esc_null && !esc_str.empty() &&
                    !(esc_str.size() == 1u && out.arg0_store.find(esc_str[0]) == std::string::npos)) {
                    return false;
                }
            }
            const bool up = (iname == "upper" || iname == "ucase");
            out.base_src = inner.children[0].get();
            out.out_dtype = TQEX_TCR_BOOL;
            out.const_null_result = pat_null || esc_null;
            out.desc.chain_kind = up ? TQEX_STR_CHAIN_UPPER_LIKE : TQEX_STR_CHAIN_LOWER_LIKE;
            out.desc.negated = (lname == "!~~" || lname == "not_like_escape") ? 1u : 0u;
            out.SyncPtrs();
            return true;
        }
        return false;
    }

    if (fn.return_type.id() != LogicalTypeId::VARCHAR || !HasBinaryCollation(fn.return_type)) {
        return false;
    }

    // 3. LOWER/UPPER(TRIM/LTRIM/RTRIM(s [, chars]))
    if ((lname == "lower" || lname == "lcase" || lname == "upper" || lname == "ucase") &&
        fn.children.size() == 1u && fn.children[0] &&
        fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
        fn.children[0]->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION &&
        HasBinaryCollation(fn.children[0]->return_type)) {
        const BoundFunctionExpression &inner = fn.children[0]->Cast<BoundFunctionExpression>();
        bool is_trim = false;
        const uint32_t tflags =
            TrimSideFlagsFromName(StringUtil::Lower(inner.function.name), is_trim);
        if (is_trim && (inner.children.size() == 1u || inner.children.size() == 2u) &&
            inner.children[0] && inner.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
            HasBinaryCollation(inner.children[0]->return_type)) {
            const bool up = (lname == "upper" || lname == "ucase");
            out.base_src = inner.children[0].get();
            out.desc.trim_side_flags = tflags;
            if (inner.children.size() == 1u) {
                out.desc.chain_kind =
                    up ? TQEX_STR_CHAIN_UPPER_TRIM_WS : TQEX_STR_CHAIN_LOWER_TRIM_WS;
                return true;
            }
            if (inner.children[1] &&
                inner.children[1]->return_type.id() == LogicalTypeId::VARCHAR &&
                HasBinaryCollation(inner.children[1]->return_type)) {
                bool cn = false;
                if (get_const_str(*inner.children[1], cn, out.arg0_store)) {
                    out.const_null_result = cn;
                    out.desc.chain_kind =
                        up ? TQEX_STR_CHAIN_UPPER_TRIM_CHARS : TQEX_STR_CHAIN_LOWER_TRIM_CHARS;
                    out.SyncPtrs();
                    return true;
                }
            }
        }
        return false;
    }

    // 4. TRIM/LTRIM/RTRIM(LOWER/UPPER(s) [, chars])
    bool outer_is_trim = false;
    const uint32_t outer_tflags = TrimSideFlagsFromName(lname, outer_is_trim);
    if (outer_is_trim && (fn.children.size() == 1u || fn.children.size() == 2u) &&
        fn.children[0] && fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
        fn.children[0]->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION &&
        HasBinaryCollation(fn.children[0]->return_type)) {
        const BoundFunctionExpression &inner = fn.children[0]->Cast<BoundFunctionExpression>();
        const std::string iname = StringUtil::Lower(inner.function.name);
        if ((iname == "lower" || iname == "lcase" || iname == "upper" || iname == "ucase") &&
            inner.children.size() == 1u && inner.children[0] &&
            inner.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
            HasBinaryCollation(inner.children[0]->return_type)) {
            const bool up = (iname == "upper" || iname == "ucase");
            out.base_src = inner.children[0].get();
            out.desc.trim_side_flags = outer_tflags;
            if (fn.children.size() == 1u) {
                // Whitespace is invariant under LOWER/UPPER.
                out.desc.chain_kind =
                    up ? TQEX_STR_CHAIN_UPPER_TRIM_WS : TQEX_STR_CHAIN_LOWER_TRIM_WS;
                return true;
            }
            if (fn.children[1] && fn.children[1]->return_type.id() == LogicalTypeId::VARCHAR &&
                HasBinaryCollation(fn.children[1]->return_type)) {
                bool cn = false;
                if (get_const_str(*fn.children[1], cn, out.arg0_store)) {
                    out.const_null_result = cn;
                    out.desc.chain_kind =
                        up ? TQEX_STR_CHAIN_TRIM_CHARS_UPPER : TQEX_STR_CHAIN_TRIM_CHARS_LOWER;
                    out.SyncPtrs();
                    return true;
                }
            }
        }
        return false;
    }

    // 5. LEFT(TRIM/LTRIM/RTRIM(s [, chars]), const_n)
    if (lname == "left" && fn.children.size() == 2u && fn.children[0] && fn.children[1] &&
        fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
        fn.children[0]->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION &&
        HasBinaryCollation(fn.children[0]->return_type)) {
        const BoundFunctionExpression &inner = fn.children[0]->Cast<BoundFunctionExpression>();
        bool is_trim = false;
        const uint32_t tflags =
            TrimSideFlagsFromName(StringUtil::Lower(inner.function.name), is_trim);
        if (is_trim && (inner.children.size() == 1u || inner.children.size() == 2u) &&
            inner.children[0] && inner.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
            HasBinaryCollation(inner.children[0]->return_type)) {
            bool nn = false;
            int64_t nv = 0LL;
            if (!get_const_i64(*fn.children[1], nn, nv)) return false;
            out.base_src = inner.children[0].get();
            out.desc.trim_side_flags = tflags;
            out.desc.slice_len = nv;
            if (inner.children.size() == 1u) {
                out.const_null_result = nn;
                out.desc.chain_kind = TQEX_STR_CHAIN_LEFT_TRIM_WS;
                return true;
            }
            if (inner.children[1] &&
                inner.children[1]->return_type.id() == LogicalTypeId::VARCHAR &&
                HasBinaryCollation(inner.children[1]->return_type)) {
                bool cn = false;
                if (get_const_str(*inner.children[1], cn, out.arg0_store)) {
                    out.const_null_result = nn || cn;
                    out.desc.chain_kind = TQEX_STR_CHAIN_LEFT_TRIM_CHARS;
                    out.SyncPtrs();
                    return true;
                }
            }
        }
    }
    return false;
}

bool ResolveDirectStoreRefVarcharCol(const TcrDeviceTable &table, const Expression &expr,
                                     size_t &col_idx_out) {
    idx_t ci = 0;
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        if (!table.FindColumnByBinding(expr.Cast<BoundColumnRefExpression>().binding, ci)) {
            return false;
        }
    } else if (expr.GetExpressionClass() == ExpressionClass::BOUND_REF) {
        ci = expr.Cast<BoundReferenceExpression>().index;
    } else {
        return false;
    }
    if (ci >= table.columns.size()) return false;
    const TcrDeviceColumn &col = table.columns[ci];
    if (col.dtype != TQEX_TCR_VARCHAR || !col.IsStoreRef()) return false;
    col_idx_out = static_cast<size_t>(ci);
    return true;
}

} // namespace

bool TryRunFusedChainDescOnGpu(TcrExecRuntimeState &state, const TcrDeviceColumn &src_col,
                               const TqexFusedStringChainDesc &desc, const LogicalType &out_ltype,
                               TqexTcrDType out_dtype, const char *variant_tag,
                               TcrDeviceColumn &out_col) {
    TqexStringFusedChainV1Fn chain_fn = GetStringFusedChainV1Fn();
    if (chain_fn == nullptr) return false;
    if (src_col.row_count == 0ULL) {
        out_col = AllocateDeviceColumn(out_ltype, out_dtype, 0ULL, 0ULL, true, state.device_id);
        return true;
    }
    const TqexTcrColumnView sv = src_col.MakeView();
    ScopedRawTcrViewGuard raw_guard(state.device_id);
    const int32_t rc = chain_fn(&sv, &desc, &raw_guard.view, state.device_id);
    if (rc == TQEX_STRING_ERR_UNSUPPORTED_OP) return false;
    if (rc == TQEX_STRING_ERR_BUFFER_TOO_SMALL) {
        throw TcrFlatVarcharOverflowException(
            "NATIVE_PLAN_UNAVAILABLE: tqex_string_fused_chain_v1: materialized flat VARCHAR output exceeds 32-bit offset limit");
    }
    if (rc != TQEX_STRING_OK) {
        MapStringEngineStatusToDuckDBException(rc, "tqex_string_fused_chain_v1");
    }
    TcrDeviceColumn res = AdoptRawViewToOwnedColumnOnGpu(
        raw_guard, (out_dtype == TQEX_TCR_I64) ? LogicalType::BIGINT : out_ltype, out_dtype,
        state.device_id);
    if (res.logical_type != out_ltype) {
        res = CastColumnOnGpu(state, res, out_ltype);
    }
    state.RecordVariant(variant_tag != nullptr ? variant_tag : "str.fused_chain",
                        "string_fused_chain");
    state.RecordKernelLaunch(1ULL);
    out_col = std::move(res);
    return true;
}

bool TryRunGeneralRegexpReplaceSliceOnGpu(TcrExecRuntimeState &state,
                                          const TcrDeviceColumn &src_col,
                                          const std::string &pat, const std::string &rew,
                                          const std::string &opts, uint64_t row_offset,
                                          uint64_t row_count, const LogicalType &out_ltype,
                                          TcrDeviceColumn &out_col) {
    TqexStringRegexpReplaceV1Fn rx_fn = GetStringRegexpReplaceV1Fn();
    if (rx_fn == nullptr) return false;
    if (src_col.row_count == 0ULL) {
        out_col = AllocateDeviceColumn(out_ltype, TQEX_TCR_VARCHAR, 0ULL, 0ULL, true,
                                       state.device_id);
        return true;
    }
    const TqexTcrColumnView sv = src_col.MakeView();
    ScopedRawTcrViewGuard raw_guard(state.device_id);
    const int32_t rc = rx_fn(&sv, pat.empty() ? nullptr : pat.data(),
                             static_cast<uint32_t>(pat.size()), rew.empty() ? nullptr : rew.data(),
                             static_cast<uint32_t>(rew.size()), opts.empty() ? nullptr : opts.data(),
                             static_cast<uint32_t>(opts.size()), row_offset, row_count,
                             &raw_guard.view, state.device_id);
    if (rc == TQEX_STRING_ERR_UNSUPPORTED_OP) return false;
    if (rc == TQEX_STRING_ERR_BUFFER_TOO_SMALL) {
        throw TcrFlatVarcharOverflowException(
            "NATIVE_PLAN_UNAVAILABLE: tqex_string_regexp_replace_v1: materialized flat VARCHAR output exceeds 32-bit offset limit");
    }
    if (rc != TQEX_STRING_OK) {
        MapStringEngineStatusToDuckDBException(rc, "tqex_string_regexp_replace_v1");
    }
    out_col = AdoptRawViewToOwnedColumnOnGpu(raw_guard, out_ltype, TQEX_TCR_VARCHAR,
                                             state.device_id);
    state.RecordVariant("str.regexp_replace", "string_regexp_replace");
    state.RecordKernelLaunch(1ULL);
    return true;
}

bool TryEvalGeneralRegexpReplaceOnGpu(TcrExecRuntimeState &state, const TcrDeviceTable &input,
                                      const BoundFunctionExpression &fn, ExprLoweringSite site,
                                      TcrDeviceColumn &out_col) {
    if (!StringUtil::CIEquals(fn.function.name, "regexp_replace") ||
        (fn.children.size() != 3u && fn.children.size() != 4u) ||
        fn.return_type.id() != LogicalTypeId::VARCHAR) {
        return false;
    }
    CheckNonBinaryCollationInTypeOrThrow(fn.return_type);
    for (size_t i = 0u; i < fn.children.size(); ++i) {
        if (!fn.children[i] || fn.children[i]->return_type.id() != LogicalTypeId::VARCHAR) {
            return false;
        }
        CheckNonBinaryCollationInTypeOrThrow(fn.children[i]->return_type);
    }
    if (GetStringRegexpReplaceV1Fn() == nullptr) return false;

    std::string pat, rew, opts;
    bool p_null = false, r_null = false, o_null = false;
    if (!TryExtractConstVarcharScalar(state.exec_ctx.client, *fn.children[1], p_null, pat) ||
        !TryExtractConstVarcharScalar(state.exec_ctx.client, *fn.children[2], r_null, rew)) {
        return false;
    }
    if (fn.children.size() == 4u &&
        !TryExtractConstVarcharScalar(state.exec_ctx.client, *fn.children[3], o_null, opts)) {
        return false;
    }
    if (p_null || r_null || o_null) {
        out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id);
        state.RecordVariant("str.regexp_replace", "string_regexp_replace");
        state.RecordKernelLaunch(1ULL);
        return true;
    }
    std::string fail_reason;
    if (!ValidateGeneralRegexpReplace(pat, rew, opts, fail_reason)) return false;

    TcrDeviceColumn src = EvaluateExprOnGpu(state, input, *fn.children[0], site);
    return TryRunGeneralRegexpReplaceSliceOnGpu(state, src, pat, rew, opts, 0ULL, 0ULL,
                                                fn.return_type, out_col);
}

bool TryEvalFusedStringChainOnGpu(TcrExecRuntimeState &state, const TcrDeviceTable &input,
                                  const BoundFunctionExpression &fn, ExprLoweringSite site,
                                  TcrDeviceColumn &out_col) {
    if (!state.forced_variant.empty() || GetStringFusedChainV1Fn() == nullptr) return false;
    MatchedFusedChainSpec spec;
    if (!MatchFusedStringChain(&state.exec_ctx.client, fn, spec) || spec.base_src == nullptr) {
        return false;
    }
    if (spec.const_null_result) {
        out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id);
        state.RecordVariant("str.fused_chain", "string_fused_chain");
        state.RecordKernelLaunch(1ULL);
        return true;
    }
    TcrDeviceColumn src = EvaluateExprOnGpu(state, input, *spec.base_src, site);
    return TryRunFusedChainDescOnGpu(state, src, spec.desc, fn.return_type, spec.out_dtype,
                                     "str.fused_chain", out_col);
}

bool IsZeroIntermediateFusedVarcharExpr(const Expression &expr) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) return false;
    MatchedFusedChainSpec spec;
    if (!MatchFusedStringChain(nullptr, expr.Cast<BoundFunctionExpression>(), spec)) return false;
    return spec.out_dtype != TQEX_TCR_VARCHAR ||
           spec.desc.chain_kind == TQEX_STR_CHAIN_LEFT_TRIM_WS ||
           spec.desc.chain_kind == TQEX_STR_CHAIN_LEFT_TRIM_CHARS;
}

bool CanEvalFusedStringChainOnStoreRef(const TcrDeviceTable &base_table,
                                       const BoundFunctionExpression &fn,
                                       size_t &src_col_idx_out) {
    if (GetStringFusedChainV1Fn() == nullptr) return false;
    MatchedFusedChainSpec spec;
    return MatchFusedStringChain(nullptr, fn, spec) && spec.base_src != nullptr &&
           ResolveDirectStoreRefVarcharCol(base_table, *spec.base_src, src_col_idx_out);
}

bool TryEvalFusedStringChainSliceOnGpu(TcrExecRuntimeState &state, const TcrDeviceTable &base_table,
                                       const BoundFunctionExpression &fn, uint64_t row_offset,
                                       uint64_t row_count, TcrDeviceColumn &out_col) {
    if (GetStringFusedChainV1Fn() == nullptr) return false;
    MatchedFusedChainSpec spec;
    size_t src_col_idx = 0u;
    if (!MatchFusedStringChain(&state.exec_ctx.client, fn, spec) || spec.base_src == nullptr ||
        !ResolveDirectStoreRefVarcharCol(base_table, *spec.base_src, src_col_idx)) {
        return false;
    }
    if (spec.const_null_result) {
        out_col = MakeAllNullColumnOnGpu(fn.return_type, row_count, state.device_id);
        return true;
    }
    spec.desc.slice_row_offset = row_offset;
    spec.desc.slice_row_count = row_count;
    return TryRunFusedChainDescOnGpu(state, base_table.columns[src_col_idx], spec.desc,
                                     fn.return_type, spec.out_dtype, "str.slice_stream", out_col);
}

} // namespace tqex
} // namespace duckdb
