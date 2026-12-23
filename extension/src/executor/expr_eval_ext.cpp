// SPDX-License-Identifier: Apache-2.0
// Extended Native GPU expression & string operators.
// Strict -std=c++11.

#include "executor/expr_eval_ext.hpp"

#include "tenzza_execution_mode.hpp"
#include "planner/expr_cast_policy.hpp"
#include "planner/regexp_literal.hpp"
#include "abi/string_expr_loader.hpp"
#include "abi/nested_column_bridge.hpp"
#include "executor/chunked_varchar_ops.hpp"
#include "executor/dict_propagation.hpp"
#include "executor/expr_eval_fused_chain.hpp"
#include "executor/ops_m4_general.hpp"
#include "abi/primitives_loader.hpp"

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
namespace tenzza {

namespace expr_eval_detail {
bool TryEvalDynamicReplaceOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                const BoundFunctionExpression &fn, ExprLoweringSite site,
                                DeviceColumn &out_col);
bool TryEvalDynamicSplitPartOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                  const Expression &src_expr, const Expression &delim_expr,
                                  const Expression &idx_expr, const LogicalType &out_ltype,
                                  bool coalesce_nulls_to_empty, ExprLoweringSite site,
                                  DeviceColumn &out_col);
} // namespace expr_eval_detail

namespace {

// RAII owner for raw device buffers returned by self-allocating extended string C ABI functions.
struct ScopedRawViewGuard {
    TenzzaColumnView view;
    int32_t device_id;

    explicit ScopedRawViewGuard(int32_t dev_id) : device_id(dev_id) {
        std::memset(&view, 0, sizeof(view));
    }

    ~ScopedRawViewGuard() {
        const PrimitivesApiTable &papi = GetPrimitivesApi();
        if (papi.device_free == nullptr) {
            return;
        }
        void *ptrs[4];
        ptrs[0] = view.d_data;
        ptrs[1] = view.d_offs;
        ptrs[2] = view.d_lens;
        ptrs[3] = view.d_valid_bits;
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
        view.d_data = nullptr;
        view.d_offs = nullptr;
        view.d_lens = nullptr;
        view.d_valid_bits = nullptr;
    }

private:
    ScopedRawViewGuard(const ScopedRawViewGuard &);
    ScopedRawViewGuard &operator=(const ScopedRawViewGuard &);
};

// Zero-copy adoption of a self-allocated native `TenzzaColumnView` into a ref-counted
// `DeviceColumn` in O(1) without allocating a duplicate copy or launching a gather kernel.
DeviceColumn AdoptRawViewToOwnedColumnOnGpu(ScopedRawViewGuard &raw_guard,
                                               const LogicalType &out_ltype,
                                               TenzzaDType out_dtype, int32_t device_id) {
    TenzzaColumnView &raw_view = raw_guard.view;
    const uint64_t rows = raw_view.row_count;
    if (rows == 0ULL) {
        return AllocateDeviceColumn(out_ltype, out_dtype, 0ULL, 0ULL, true, device_id);
    }

    DeviceColumn dst;
    dst.logical_type = out_ltype;
    dst.dtype = out_dtype;
    dst.row_count = rows;
    dst.byte_count = (out_dtype == TENZZA_DTYPE_VARCHAR) ? raw_view.byte_count : 0ULL;
    dst.has_nulls = (raw_view.has_nulls != 0u && raw_view.d_valid_bits != nullptr);
    dst.device_id = device_id;
    dst.storage_kind = TENZZA_STORAGE_FLAT;

    void *p_data = raw_view.d_data;
    void *p_offsets = raw_view.d_offs;
    void *p_lengths = raw_view.d_lens;
    void *p_valid = raw_view.d_valid_bits;
    raw_view.d_data = nullptr;
    raw_view.d_offs = nullptr;
    raw_view.d_lens = nullptr;
    raw_view.d_valid_bits = nullptr;

    if (out_dtype == TENZZA_DTYPE_VARCHAR) {
        const uint64_t data_bytes = (raw_view.byte_count > 0ULL) ? raw_view.byte_count : 16ULL;
        if (p_data != nullptr) {
            dst.data = DeviceBuffer::Adopt(p_data, data_bytes, device_id);
        } else {
            dst.data.Allocate(16ULL, device_id);
        }
        if (p_offsets != nullptr) {
            dst.offsets =
                DeviceBuffer::Adopt(p_offsets, (rows + 1ULL) * sizeof(uint32_t), device_id);
        }
        if (p_lengths != nullptr) {
            dst.lengths = DeviceBuffer::Adopt(p_lengths, rows * sizeof(uint32_t), device_id);
        } else {
            EnsureVarcharLengthsOnGpu(dst, device_id);
        }
    } else {
        const uint64_t elem_bytes = DTypeElementBytes(out_dtype);
        if (p_data != nullptr) {
            dst.data = DeviceBuffer::Adopt(p_data, rows * elem_bytes, device_id);
        } else {
            dst.data.Allocate(rows * elem_bytes, device_id);
        }
        if (p_offsets != nullptr) {
            (void)DeviceBuffer::Adopt(p_offsets, 0ULL, device_id);
        }
        if (p_lengths != nullptr) {
            (void)DeviceBuffer::Adopt(p_lengths, 0ULL, device_id);
        }
    }

    if (p_valid != nullptr) {
        if (dst.has_nulls) {
            dst.valid_bits = DeviceBuffer::Adopt(
                p_valid, BitmaskWordCount(rows) * sizeof(uint64_t), device_id);
        } else {
            (void)DeviceBuffer::Adopt(p_valid, 0ULL, device_id);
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

TenzzaColumnView MakeConstNullVarcharBroadcastView() {
    TenzzaColumnView v;
    std::memset(&v, 0, sizeof(v));
    v.dtype = static_cast<int32_t>(TENZZA_DTYPE_VARCHAR);
    v.storage_kind = static_cast<int32_t>(TENZZA_STORAGE_FLAT);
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

bool EvalStringConcatBatchOnGpu(ExecRuntimeState &state, const StringExprEngineApiTable &api,
                                const std::vector<TenzzaColumnView> &views, uint8_t mode,
                                const char *sep_ptr, uint32_t sep_len, uint8_t sep_is_null,
                                const LogicalType &out_ltype, DeviceColumn &out_col) {
    ScopedRawViewGuard raw_guard(state.device_id);
    const int32_t rc = api.string_concat(views.data(), static_cast<uint32_t>(views.size()), mode,
                                         sep_ptr, sep_len, sep_is_null, &raw_guard.view,
                                         state.device_id);
    if (rc == TENZZA_STRING_ERR_UNSUPPORTED_OP) {
        return HandleExtendedOpUnsupportedOrThrow(state, "concat",
                                             "unsupported GPU string concatenation inputs");
    }
    if (rc == TENZZA_STRING_ERR_BUFFER_TOO_SMALL) {
        throw FlatVarcharOverflowException(
            "NATIVE_PLAN_UNAVAILABLE: tenzza_string_concat: materialized flat VARCHAR output exceeds 32-bit offset limit");
    }
    if (rc != TENZZA_STRING_OK) {
        MapStringEngineStatusToDuckDBException(rc, "tenzza_string_concat");
    }
    out_col = AdoptRawViewToOwnedColumnOnGpu(raw_guard, out_ltype, TENZZA_DTYPE_VARCHAR,
                                             state.device_id);
    state.RecordVariant("str.concat", "string_concat");
    state.RecordKernelLaunch(1ULL);
    return true;
}

bool TryMapTryCastTargetKind(const LogicalType &target_type, TenzzaTryCastTargetKind &kind_out,
                             TenzzaDType &phys_dtype_out, int32_t &dec_w_out,
                             int32_t &dec_s_out) {
    dec_w_out = 0;
    dec_s_out = 0;
    switch (target_type.id()) {
    case LogicalTypeId::TINYINT:
        kind_out = TENZZA_TRYCAST_I8;
        phys_dtype_out = TENZZA_DTYPE_I8;
        return true;
    case LogicalTypeId::SMALLINT:
        kind_out = TENZZA_TRYCAST_I16;
        phys_dtype_out = TENZZA_DTYPE_I16;
        return true;
    case LogicalTypeId::INTEGER:
        kind_out = TENZZA_TRYCAST_I32;
        phys_dtype_out = TENZZA_DTYPE_I32;
        return true;
    case LogicalTypeId::BIGINT:
        kind_out = TENZZA_TRYCAST_I64;
        phys_dtype_out = TENZZA_DTYPE_I64;
        return true;
    case LogicalTypeId::UTINYINT:
        kind_out = TENZZA_TRYCAST_U8;
        phys_dtype_out = TENZZA_DTYPE_U8;
        return true;
    case LogicalTypeId::USMALLINT:
        kind_out = TENZZA_TRYCAST_U16;
        phys_dtype_out = TENZZA_DTYPE_U16;
        return true;
    case LogicalTypeId::UINTEGER:
        kind_out = TENZZA_TRYCAST_U32;
        phys_dtype_out = TENZZA_DTYPE_U32;
        return true;
    case LogicalTypeId::UBIGINT:
        kind_out = TENZZA_TRYCAST_U64;
        phys_dtype_out = TENZZA_DTYPE_U64;
        return true;
    case LogicalTypeId::FLOAT:
        kind_out = TENZZA_TRYCAST_F32;
        phys_dtype_out = TENZZA_DTYPE_F32;
        return true;
    case LogicalTypeId::DOUBLE:
        kind_out = TENZZA_TRYCAST_F64;
        phys_dtype_out = TENZZA_DTYPE_F64;
        return true;
    case LogicalTypeId::BOOLEAN:
        kind_out = TENZZA_TRYCAST_BOOL;
        phys_dtype_out = TENZZA_DTYPE_BOOL;
        return true;
    case LogicalTypeId::DATE:
        kind_out = TENZZA_TRYCAST_DATE;
        phys_dtype_out = TENZZA_DTYPE_I32;
        return true;
    case LogicalTypeId::TIMESTAMP:
        kind_out = TENZZA_TRYCAST_TIMESTAMP;
        phys_dtype_out = TENZZA_DTYPE_I64;
        return true;
    case LogicalTypeId::DECIMAL: {
        const uint8_t w = DecimalType::GetWidth(target_type);
        const uint8_t s = DecimalType::GetScale(target_type);
        if (w >= 1u && w <= 18u && s <= w) {
            kind_out = TENZZA_TRYCAST_DECIMAL64;
            // DeviceColumn stores all DECIMAL(w <= 18, s) in TENZZA_DTYPE_I64.
            phys_dtype_out = TENZZA_DTYPE_I64;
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
        if (sp == '-') {
            if (i + 1u >= fmt.size()) {
                fail_reason = "UNSUPPORTED_STRFTIME: trailing bare '%-' specifier";
                return false;
            }
            const char usp = fmt[++i];
            switch (usp) {
            case 'd':
            case 'm':
            case 'y':
            case 'H':
            case 'I':
            case 'M':
            case 'S':
            case 'j':
                break;
            default:
                fail_reason = std::string("UNSUPPORTED_STRFTIME: unsupported format specifier '%-") +
                              usp + "'";
                return false;
            }
            continue;
        }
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
        case 'h':
        case 'B':
        case 'G':
        case 'g':
        case 'f':
        case 'n':
        case 'W':
        case 'U':
        case 'y':
        case 'I':
        case 'p':
        case 'c':
        case 'x':
        case 'X':
        case 'T':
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

bool HandleExtendedOpUnsupportedOrThrow(ExecRuntimeState &state, const char *op_name,
                                   const std::string &detail) {
    if (IsTenzzaRequired(state.exec_ctx.client)) {
        throw NotImplementedException(std::string("NATIVE_PLAN_UNAVAILABLE: ") +
                                      (op_name != nullptr ? op_name : "extended_op") + ": " + detail);
    }
    return false;
}

// ============================================================================
// Runtime Extended GPU Evaluators
// ============================================================================

bool TryEvalExtendedStringTransformOnGpu(ExecRuntimeState &state, int32_t op_code,
                                      const char *op_name, const DeviceColumn &src_col,
                                      const TenzzaLikePatternDesc *pat_ptr,
                                      const TenzzaStringSliceDesc *slice_ptr,
                                      const LogicalType &out_ltype, DeviceColumn &out_col) {
    CheckNonBinaryCollationInTypeOrThrow(src_col.logical_type);
    CheckNonBinaryCollationInTypeOrThrow(out_ltype);
    if (pat_ptr != nullptr && pat_ptr->collation_is_non_binary != 0u) {
        throw NotImplementedException("NON_BINARY_COLLATION in string operation");
    }
    if (slice_ptr != nullptr && slice_ptr->collation_is_non_binary != 0u) {
        throw NotImplementedException("NON_BINARY_COLLATION in string operation");
    }
    if (src_col.dtype != TENZZA_DTYPE_VARCHAR) {
        throw InternalException("TryEvalExtendedStringTransformOnGpu requires VARCHAR input");
    }
    const StringExprEngineApiTable &api = GetStringExprEngineApi();
    if (!api.library_loaded) {
        return HandleExtendedOpUnsupportedOrThrow(state, op_name, "native library unavailable");
    }
    if (src_col.row_count == 0ULL) {
        out_col =
            AllocateDeviceColumn(out_ltype, TENZZA_DTYPE_VARCHAR, 0ULL, 0ULL, true, state.device_id);
        return true;
    }

    const DeviceColumn *eff_src = &src_col;
    DeviceColumn flat_holder;
    const bool force_flat_str = (state.forced_variant == "str.s2_flat") ||
                                state.disable_specializations;
    if (src_col.IsIndexedStoreRef() || src_col.IsTransientDict() ||
        (force_flat_str && src_col.IsStoreRef())) {
        flat_holder = MaterializeStoreRefToFlatOnGpu(src_col, state.device_id);
        eff_src = &flat_holder;
    }

    const bool is_compressed_src =
        eff_src->IsDirectStoreRef() &&
        (eff_src->storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF ||
         eff_src->storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF);

    // Fast path for compressed StoreRef LOWER/UPPER/TRIM_CHARS/LEFT/RIGHT: route through
    // `tenzza_string_fused_chain` for O(|dict|) LocalDict/GlobalDict pushdown + exact 2-pass
    // allocation (zero 256 MiB Pass-1 retry!).
    if (is_compressed_src && !force_flat_str && state.forced_variant.empty()) {
        TenzzaStringFusedChainFn chain_fn = GetStringFusedChainFn();
        if (chain_fn != nullptr) {
            TenzzaFusedStringChainDesc desc;
            std::memset(&desc, 0, sizeof(desc));
            bool mapped = true;
            if (op_code == TENZZA_STR_OP_LOWER_UTF8_BMP) {
                desc.chain_kind = TENZZA_STR_CHAIN_SLICE_LOWER;
            } else if (op_code == TENZZA_STR_OP_UPPER_UTF8_BMP) {
                desc.chain_kind = TENZZA_STR_CHAIN_SLICE_UPPER;
            } else if ((op_code == TENZZA_STR_OP_TRIM_CHARS || op_code == TENZZA_STR_OP_LTRIM_CHARS ||
                        op_code == TENZZA_STR_OP_RTRIM_CHARS) &&
                       pat_ptr != nullptr) {
                desc.chain_kind = TENZZA_STR_CHAIN_SLICE_TRIM_CHARS;
                desc.trim_side_flags =
                    (op_code == TENZZA_STR_OP_LTRIM_CHARS)
                        ? 1u
                        : ((op_code == TENZZA_STR_OP_RTRIM_CHARS) ? 2u : 3u);
                desc.arg0_bytes = pat_ptr->pattern_bytes;
                desc.arg0_len = pat_ptr->total_pattern_bytes;
            } else if ((op_code == TENZZA_STR_OP_LEFT_UTF8 || op_code == TENZZA_STR_OP_RIGHT_UTF8) &&
                       slice_ptr != nullptr) {
                desc.chain_kind = TENZZA_STR_CHAIN_SLICE_SUBSTR;
                desc.slice_mode = (op_code == TENZZA_STR_OP_LEFT_UTF8) ? 1u : 2u;
                desc.slice_len = slice_ptr->slice_len;
            } else {
                mapped = false;
            }
            if (mapped) {
                const TenzzaColumnView sv = eff_src->MakeView();
                ScopedRawViewGuard raw_guard(state.device_id);
                const int32_t crc = chain_fn(&sv, &desc, &raw_guard.view, state.device_id);
                if (crc == TENZZA_STRING_OK) {
                    out_col = AdoptRawViewToOwnedColumnOnGpu(raw_guard, out_ltype, TENZZA_DTYPE_VARCHAR,
                                                             state.device_id);
                    state.RecordVariant("str.s1_compressed", "string_fused_chain");
                    state.RecordKernelLaunch(1ULL);
                    return true;
                }
                if (crc == TENZZA_STRING_ERR_BUFFER_TOO_SMALL) {
                    throw FlatVarcharOverflowException(
                        std::string("NATIVE_PLAN_UNAVAILABLE: ") +
                        (op_name != nullptr ? op_name : "string_op") +
                        ": materialized flat VARCHAR output exceeds 32-bit offset limit");
                }
                if (crc == TENZZA_STRING_ERR_UNSUPPORTED_OP) {
                    if ((op_code == TENZZA_STR_OP_LOWER_UTF8_BMP ||
                         op_code == TENZZA_STR_OP_UPPER_UTF8_BMP) &&
                        GetStringUnicodeCase2PassFn() != nullptr &&
                        TryEvalUnicodeCase2PassOnGpu(
                            state, src_col, (op_code == TENZZA_STR_OP_UPPER_UTF8_BMP), out_ltype,
                            out_col)) {
                        return true;
                    }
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
    } else if (op_code == TENZZA_STR_OP_LOWER_UTF8_BMP || op_code == TENZZA_STR_OP_UPPER_UTF8_BMP) {
        // Rare 1:1 BMP folds can change UTF-8 byte length (e.g., 2 <-> 3 bytes).
        varchar_cap = std::max<uint64_t>(16ULL, eff_src->byte_count + (eff_src->byte_count / 2ULL) +
                                                    16ULL);
    } else {
        varchar_cap = std::max<uint64_t>(16ULL, eff_src->byte_count);
    }

    for (int attempt = 0; attempt < 4; ++attempt) {
        DeviceColumn dst = AllocateDeviceColumn(out_ltype, TENZZA_DTYPE_VARCHAR, eff_src->row_count,
                                                   varchar_cap, true, state.device_id);
        const TenzzaColumnView src_view = eff_src->MakeView();
        TenzzaColumnView dst_view = dst.MakeMutableView();
        int32_t rc = TENZZA_STRING_ERR_UNSUPPORTED_OP;
        if (is_compressed_src) {
            if (api.string_eval_compressed_capture != nullptr) {
                rc = api.string_eval_compressed_capture(&src_view, op_code, pat_ptr, slice_ptr, nullptr,
                                                   &dst_view, state.device_id);
            } else if (api.string_eval_compressed != nullptr) {
                rc = api.string_eval_compressed(&src_view, op_code, pat_ptr, slice_ptr, &dst_view,
                                                state.device_id);
            } else {
                return HandleExtendedOpUnsupportedOrThrow(state, op_name,
                                                     "compressed string engine unavailable");
            }
        } else {
            if (api.string_eval_flat_capture != nullptr) {
                rc = api.string_eval_flat_capture(&src_view, op_code, pat_ptr, slice_ptr, nullptr,
                                                 &dst_view, state.device_id);
            } else if (api.string_eval_flat != nullptr) {
                rc = api.string_eval_flat(&src_view, op_code, pat_ptr, slice_ptr, &dst_view,
                                              state.device_id);
            } else {
                return HandleExtendedOpUnsupportedOrThrow(state, op_name,
                                                     "flat string engine unavailable");
            }
        }
        if (rc == TENZZA_STRING_ERR_UNSUPPORTED_OP) {
            if ((op_code == TENZZA_STR_OP_LOWER_UTF8_BMP ||
                 op_code == TENZZA_STR_OP_UPPER_UTF8_BMP) &&
                GetStringUnicodeCase2PassFn() != nullptr &&
                TryEvalUnicodeCase2PassOnGpu(
                    state, src_col, (op_code == TENZZA_STR_OP_UPPER_UTF8_BMP), out_ltype,
                    out_col)) {
                return true;
            }
            return HandleExtendedOpUnsupportedOrThrow(
                state, op_name,
                "input contains characters or options outside native GPU string support");
        }
        if (rc == TENZZA_STRING_ERR_BUFFER_TOO_SMALL) {
            const uint64_t kMaxFlatVarcharCap = 0xF0000000ULL;
            if (dst_view.byte_count > kMaxFlatVarcharCap) {
                throw FlatVarcharOverflowException(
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
        if (rc != TENZZA_STRING_OK) {
            MapStringEngineStatusToDuckDBException(rc, op_name);
        }
        dst.row_count = dst_view.row_count;
        dst.byte_count = dst_view.byte_count;
        dst.has_nulls = (dst_view.has_nulls != 0u);
        EnsureVarcharLengthsOnGpu(dst, state.device_id);
        state.RecordVariant(is_compressed_src ? "str.s1_compressed" : "str.s2_flat",
                            is_compressed_src ? "filtered_string_contains_count"
                                              : "string_flat");
        state.RecordKernelLaunch(1ULL);
        out_col = std::move(dst);
        return true;
    }
    return false;
}

bool TryEvalInListOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                        const BoundOperatorExpression &op, ExprLoweringSite site,
                        DeviceColumn &out_col) {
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

    TenzzaDType lhs_dt = TENZZA_DTYPE_I64;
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

    DeviceColumn lhs = EvaluateExprOnGpu(state, input, *op.children[0], site);
    if (lhs.row_count == 0ULL) {
        out_col = AllocateDeviceColumn(LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL, 0ULL, 0ULL, true,
                                       state.device_id);
        return true;
    }

    DeviceColumn list_col;
    TenzzaColumnView list_view;
    std::memset(&list_view, 0, sizeof(list_view));
    const TenzzaColumnView *list_view_ptr = nullptr;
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
        DeviceTable uploaded =
            UploadCollectionToTable(list_coll, single_binding, state.device_id);
        list_col = std::move(uploaded.columns[0]);
        if (list_col.IsNativeNested()) {
            list_col = EncodeNativeNestedSortKeyOnGpu(list_col, state.device_id);
        }
        list_view = list_col.MakeView();
        list_view_ptr = &list_view;
    }

    if (lhs.IsNativeNested()) {
        lhs = EncodeNativeNestedSortKeyOnGpu(lhs, state.device_id);
    } else if (lhs.IsTransientDict()) {
        if (TryEvalInListOnTransientDict(state, lhs, list_view_ptr, list_has_null, is_not_in,
                                         out_col)) {
            return true;
        }
        EnsureFlatOnGpu(lhs, state.device_id);
    } else if (lhs.IsIndexedStoreRef()) {
        EnsureFlatOnGpu(lhs, state.device_id);
    }
    DeviceColumn dst = AllocateDeviceColumn(LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL, lhs.row_count,
                                               0ULL, true, state.device_id);
    const TenzzaColumnView lhs_view = lhs.MakeView();
    TenzzaColumnView dst_view = dst.MakeMutableView();

    const int32_t rc =
        api.expr_eval_in_list(&lhs_view, list_view_ptr, list_has_null, is_not_in ? 1u : 0u,
                              &dst_view, state.device_id);
    if (rc == TENZZA_EXPR_ERR_UNSUPPORTED) {
        return HandleExtendedOpUnsupportedOrThrow(state, "in_list",
                                             "unsupported IN/NOT IN list column type");
    }
    if (rc != TENZZA_EXPR_OK) {
        MapExprEngineStatusToDuckDBException(rc, "tenzza_expr_eval_in_list");
    }
    dst.row_count = dst_view.row_count;
    dst.has_nulls = (dst_view.has_nulls != 0u);
    state.RecordVariant("expr.in_list", "expr_in_list");
    state.RecordKernelLaunch(1ULL);
    out_col = std::move(dst);
    return true;
}

bool TryEvalStrftimeOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                          const BoundFunctionExpression &fn, ExprLoweringSite site,
                          DeviceColumn &out_col) {
    if (fn.children.size() != 2 || !fn.children[0] || !fn.children[1] ||
        fn.return_type.id() != LogicalTypeId::VARCHAR) {
        return false;
    }
    CheckNonBinaryCollationInTypeOrThrow(fn.return_type);
    const StringExprEngineApiTable &api = GetStringExprEngineApi();
    if (!api.library_loaded || api.expr_eval_strftime == nullptr) {
        return HandleExtendedOpUnsupportedOrThrow(state, "strftime",
                                             "tenzza_expr_eval_strftime unavailable");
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

    DeviceColumn temporal_col = EvaluateExprOnGpu(state, input, *temporal_expr, site);
    if (temporal_col.row_count == 0ULL) {
        out_col = AllocateDeviceColumn(fn.return_type, TENZZA_DTYPE_VARCHAR, 0ULL, 0ULL, true,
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
        if (sp == '-') {
            ++i;
            if (i >= fmt_str.size()) { all_fixed = false; break; }
            all_fixed = false;
            max_width += (fmt_str[i] == 'j') ? 3ULL : 2ULL;
        } else if (sp == '%') { const_width += 1ULL; max_width += 1ULL; }
        else if (sp == 'Y' || sp == 'G') { const_width += 4ULL; max_width += 4ULL; }
        else if (sp == 'm' || sp == 'd' || sp == 'H' || sp == 'M' || sp == 'S' || sp == 'V' ||
                 sp == 'W' || sp == 'U' || sp == 'y' || sp == 'I' || sp == 'p') {
            const_width += 2ULL; max_width += 2ULL;
        } else if (sp == 'j' || sp == 'a' || sp == 'b' || sp == 'h' || sp == 'g') {
            const_width += 3ULL; max_width += 3ULL;
        } else if (sp == 'w' || sp == 'u') {
            const_width += 1ULL; max_width += 1ULL;
        } else if (sp == 'f') {
            const_width += 6ULL; max_width += 6ULL;
        } else if (sp == 'n') {
            const_width += 9ULL; max_width += 9ULL;
        } else if (sp == 'x') {
            const_width += 10ULL; max_width += 10ULL;
        } else if (sp == 'X' || sp == 'T') {
            const_width += 8ULL; max_width += 8ULL;
        } else if (sp == 'c') {
            const_width += 19ULL; max_width += 19ULL;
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
        DeviceColumn dst = AllocateDeviceColumn(fn.return_type, TENZZA_DTYPE_VARCHAR,
                                                   temporal_col.row_count, byte_cap, true,
                                                   state.device_id);
        const TenzzaColumnView src_view = temporal_col.MakeView();
        TenzzaColumnView dst_view = dst.MakeMutableView();
        const int32_t rc =
            api.expr_eval_strftime(&src_view, fmt_str.data(), static_cast<uint32_t>(fmt_str.size()),
                                   &dst_view, state.device_id);
        if (rc == TENZZA_EXPR_ERR_BUFFER_TOO_SMALL && attempt < 2) {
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
        if (rc == TENZZA_EXPR_ERR_UNSUPPORTED) {
            return HandleExtendedOpUnsupportedOrThrow(state, "strftime",
                                                 "unsupported STRFTIME format or temporal type");
        }
        if (rc != TENZZA_EXPR_OK) {
            MapExprEngineStatusToDuckDBException(rc, "tenzza_expr_eval_strftime");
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

bool TryEvalTryCastVarcharOnGpu(ExecRuntimeState &state, const DeviceColumn &src_col,
                                const LogicalType &target_type, DeviceColumn &out_col) {
    CheckNonBinaryCollationInTypeOrThrow(src_col.logical_type);
    CheckNonBinaryCollationInTypeOrThrow(target_type);
    if (src_col.dtype != TENZZA_DTYPE_VARCHAR) {
        return false;
    }
    if (target_type.id() == LogicalTypeId::VARCHAR) {
        out_col = ShareColumn(src_col);
        out_col.logical_type = target_type;
        return true;
    }
    const StringExprEngineApiTable &api = GetStringExprEngineApi();
    if (!api.library_loaded || api.expr_eval_try_cast_varchar == nullptr) {
        return false;
    }
    TenzzaTryCastTargetKind target_kind = TENZZA_TRYCAST_I64;
    TenzzaDType phys_dtype = TENZZA_DTYPE_I64;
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

    const DeviceColumn *eff_src = &src_col;
    DeviceColumn flat_src_holder;
    if (src_col.IsIndexedStoreRef() || src_col.IsTransientDict()) {
        flat_src_holder = MaterializeStoreRefToFlatOnGpu(src_col, state.device_id);
        eff_src = &flat_src_holder;
    }
    DeviceColumn dst = AllocateDeviceColumn(target_type, phys_dtype, eff_src->row_count, 0ULL,
                                               true, state.device_id);
    const TenzzaColumnView src_view = eff_src->MakeView();
    TenzzaColumnView dst_view = dst.MakeMutableView();

    const int32_t rc = api.expr_eval_try_cast_varchar(
        &src_view, static_cast<int32_t>(target_kind), dec_w, dec_s, &dst_view, state.device_id);
    if (rc == TENZZA_EXPR_ERR_UNSUPPORTED) {
        return HandleExtendedOpUnsupportedOrThrow(state, "try_cast_varchar",
                                             "unsupported TRY_CAST target type");
    }
    if (rc != TENZZA_EXPR_OK) {
        MapExprEngineStatusToDuckDBException(rc, "tenzza_expr_eval_try_cast_varchar");
    }
    dst.row_count = dst_view.row_count;
    dst.has_nulls = (dst_view.has_nulls != 0u);
    state.RecordVariant("expr.try_cast_varchar", "expr_try_cast_varchar");
    state.RecordKernelLaunch(1ULL);
    out_col = std::move(dst);
    return true;
}

bool TryEvalStringConcatOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                              const BoundFunctionExpression &fn, ExprLoweringSite site,
                              DeviceColumn &out_col) {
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
        out_col = AllocateDeviceColumn(fn.return_type, TENZZA_DTYPE_VARCHAR, 0ULL, 0ULL, true,
                                       state.device_id);
        return true;
    }

    // Evaluate all arguments; represent constant VARCHAR args as 1-row scalar broadcasts to save
    // VRAM, ensuring at least one input has `row_count == input.row_count`.
    struct ArgSlot {
        bool is_const_null;
        bool is_scalar_broadcast;
        DeviceColumn col;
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
        DeviceColumn evaluated = EvaluateExprOnGpu(state, input, ae, site);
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

    for (size_t i = 0u; i < slots.size(); ++i) {
        if (!slots[i].is_const_null &&
            (slots[i].col.IsIndexedStoreRef() || slots[i].col.IsTransientDict())) {
            EnsureFlatOnGpu(slots[i].col, state.device_id);
        }
    }

    auto make_slot_view = [&](const ArgSlot &sl) -> TenzzaColumnView {
        if (sl.is_const_null) {
            return MakeConstNullVarcharBroadcastView();
        }
        return sl.col.MakeView();
    };

    const char *sep_ptr = sep_str.empty() ? nullptr : sep_str.data();
    const uint32_t sep_len = static_cast<uint32_t>(sep_str.size());

    if (slots.size() <= 16u) {
        std::vector<TenzzaColumnView> views;
        views.reserve(slots.size());
        for (size_t i = 0; i < slots.size(); ++i) {
            views.push_back(make_slot_view(slots[i]));
        }
        return EvalStringConcatBatchOnGpu(state, api, views, mode, sep_ptr, sep_len, sep_is_null,
                                          fn.return_type, out_col);
    }

    // Associative chunked fold for >16 arguments (modes 0 and 1).
    size_t pos = 0u;
    DeviceColumn acc;
    bool have_acc = false;
    while (pos < slots.size()) {
        std::vector<TenzzaColumnView> batch_views;
        batch_views.reserve(16u);
        if (have_acc) {
            batch_views.push_back(acc.MakeView());
        }
        while (pos < slots.size() && batch_views.size() < 16u) {
            batch_views.push_back(make_slot_view(slots[pos]));
            ++pos;
        }
        DeviceColumn next_acc;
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

bool TryEvalStringReplaceOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                               const BoundFunctionExpression &fn, ExprLoweringSite site,
                               DeviceColumn &out_col) {
    uint8_t mode = TENZZA_REPLACE_ALL;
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
            return expr_eval_detail::TryEvalDynamicReplaceOnGpu(state, input, fn, site, out_col);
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

    DeviceColumn src = EvaluateExprOnGpu(state, input, *fn.children[0], site);
    if (src.row_count == 0ULL) {
        out_col = AllocateDeviceColumn(fn.return_type, TENZZA_DTYPE_VARCHAR, 0ULL, 0ULL, true,
                                       state.device_id);
        return true;
    }

    if (src.IsIndexedStoreRef() || src.IsTransientDict()) {
        EnsureFlatOnGpu(src, state.device_id);
    }
    const TenzzaColumnView src_view = src.MakeView();
    ScopedRawViewGuard raw_guard(state.device_id);
    const int32_t rc = api.string_replace_split(
        &src_view, mode, from_str.empty() ? nullptr : from_str.data(),
        static_cast<uint32_t>(from_str.size()), to_str.empty() ? nullptr : to_str.data(),
        static_cast<uint32_t>(to_str.size()), 0LL, &raw_guard.view, state.device_id);
    if (rc == TENZZA_STRING_ERR_UNSUPPORTED_OP) {
        return HandleExtendedOpUnsupportedOrThrow(state, "replace",
                                             "unsupported GPU REPLACE operation");
    }
    if (rc == TENZZA_STRING_ERR_BUFFER_TOO_SMALL) {
        throw FlatVarcharOverflowException(
            "NATIVE_PLAN_UNAVAILABLE: tenzza_string_replace_split:replace: materialized flat VARCHAR output exceeds 32-bit offset limit");
    }
    if (rc != TENZZA_STRING_OK) {
        MapStringEngineStatusToDuckDBException(rc, "tenzza_string_replace_split:replace");
    }
    out_col = AdoptRawViewToOwnedColumnOnGpu(raw_guard, fn.return_type, TENZZA_DTYPE_VARCHAR,
                                             state.device_id);
    state.RecordVariant("str.replace", "string_replace");
    state.RecordKernelLaunch(1ULL);
    return true;
}

namespace {

bool EvalSplitPartCoreOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                            const Expression &src_expr, const Expression &delim_expr,
                            const Expression &idx_expr, const LogicalType &out_ltype,
                            bool coalesce_nulls_to_empty, ExprLoweringSite site,
                            DeviceColumn &out_col) {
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
        return expr_eval_detail::TryEvalDynamicSplitPartOnGpu(
            state, input, src_expr, delim_expr, idx_expr, out_ltype, coalesce_nulls_to_empty, site,
            out_col);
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
        DeviceColumn src = EvaluateExprOnGpu(state, input, src_expr, site);
        if (src.row_count == 0ULL) {
            out_col = AllocateDeviceColumn(out_ltype, TENZZA_DTYPE_VARCHAR, 0ULL, 0ULL, true,
                                           state.device_id);
            return true;
        }
        if (api.string_case_when != nullptr) {
            DeviceColumn flat_src =
                src.IsStoreRef() ? MaterializeStoreRefToFlatOnGpu(src, state.device_id)
                                 : ShareColumn(src);
            TenzzaExprProgramDesc p;
            std::memset(&p, 0, sizeof(p));
            p.num_instructions = 2u;
            p.output_reg = 1u;
            p.output_dtype = TENZZA_DTYPE_BOOL;
            p.num_inputs = 1u;
            p.max_live_regs = 2u;
            p.instructions[0].opcode = TENZZA_EOP_COLUMN;
            p.instructions[0].dst_reg = 0u;
            p.instructions[0].src0_reg = 0u;
            p.instructions[0].result_type = TENZZA_DTYPE_VARCHAR;
            p.instructions[1].opcode = TENZZA_EOP_IS_NOT_NULL;
            p.instructions[1].dst_reg = 1u;
            p.instructions[1].src0_reg = 0u;
            p.instructions[1].result_type = TENZZA_DTYPE_BOOL;
            std::vector<const DeviceColumn *> ins(1u, &flat_src);
            DeviceColumn is_nn = RunCompiledProgramOnGpu(state, p, ins, LogicalType::BOOLEAN);
            DeviceColumn empty_lit =
                MakeConstantColumnOnGpu(Value(""), out_ltype, 1ULL, state.device_id);
            TenzzaColumnView cv = is_nn.MakeView();
            TenzzaColumnView tv = empty_lit.MakeView();
            ScopedRawViewGuard raw_guard(state.device_id);
            const int32_t rc = api.string_case_when(&cv, &tv, 1u, nullptr, src.row_count,
                                                    &raw_guard.view, state.device_id);
            if (rc == TENZZA_STRING_OK) {
                out_col = AdoptRawViewToOwnedColumnOnGpu(raw_guard, out_ltype,
                                                         TENZZA_DTYPE_VARCHAR, state.device_id);
                state.RecordVariant("str.split_part", "string_split_part");
                state.RecordKernelLaunch(1ULL);
                return true;
            }
        }
        return HandleExtendedOpUnsupportedOrThrow(state, "split_part",
                                             "split_part index 0 unsupported");
    }

    DeviceColumn src = EvaluateExprOnGpu(state, input, src_expr, site);
    if (src.row_count == 0ULL) {
        out_col = AllocateDeviceColumn(out_ltype, TENZZA_DTYPE_VARCHAR, 0ULL, 0ULL, true,
                                       state.device_id);
        return true;
    }

    if (src.IsIndexedStoreRef() || src.IsTransientDict()) {
        EnsureFlatOnGpu(src, state.device_id);
    }
    const TenzzaColumnView src_view = src.MakeView();
    ScopedRawViewGuard raw_guard(state.device_id);
    const int32_t rc = api.string_replace_split(
        &src_view, 1u, delim_str.empty() ? nullptr : delim_str.data(),
        static_cast<uint32_t>(delim_str.size()), nullptr, 0u, idx_val, &raw_guard.view,
        state.device_id);
    if (rc == TENZZA_STRING_ERR_UNSUPPORTED_OP) {
        return HandleExtendedOpUnsupportedOrThrow(state, "split_part",
                                             "unsupported GPU SPLIT_PART operation");
    }
    if (rc == TENZZA_STRING_ERR_BUFFER_TOO_SMALL) {
        throw FlatVarcharOverflowException(
            "NATIVE_PLAN_UNAVAILABLE: tenzza_string_replace_split:split_part: materialized flat VARCHAR output exceeds 32-bit offset limit");
    }
    if (rc != TENZZA_STRING_OK) {
        MapStringEngineStatusToDuckDBException(rc, "tenzza_string_replace_split:split_part");
    }
    DeviceColumn res = AdoptRawViewToOwnedColumnOnGpu(raw_guard, out_ltype,
                                                         TENZZA_DTYPE_VARCHAR, state.device_id);
    state.RecordVariant("str.split_part", "string_split_part");
    state.RecordKernelLaunch(1ULL);

    if (coalesce_nulls_to_empty && res.has_nulls && api.string_concat != nullptr) {
        // `CONCAT(res)` maps NULL rows to non-NULL `""` while preserving every non-NULL string.
        std::vector<TenzzaColumnView> single(1u, res.MakeView());
        DeviceColumn coalesced;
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

bool TryEvalSplitPartFuncOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                               const BoundFunctionExpression &fn, ExprLoweringSite site,
                               DeviceColumn &out_col) {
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

bool TryEvalSplitPartCoalesceOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                   const BoundOperatorExpression &op, ExprLoweringSite site,
                                   DeviceColumn &out_col) {
    const Expression *src_expr = nullptr;
    const Expression *delim_expr = nullptr;
    const Expression *idx_expr = nullptr;
    if (!IsSplitPartCoalescePattern(op, &src_expr, &delim_expr, &idx_expr)) {
        return false;
    }
    return EvalSplitPartCoreOnGpu(state, input, *src_expr, *delim_expr, *idx_expr, op.return_type,
                                  true, site, out_col);
}

bool TryEvalStringRegexpOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                              const BoundFunctionExpression &fn, ExprLoweringSite site,
                              DeviceColumn &out_col) {
    const std::string lname = StringUtil::Lower(fn.function.name);
    uint8_t op_mode = 0u;
    TenzzaDType out_dtype = TENZZA_DTYPE_BOOL;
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
        out_dtype = TENZZA_DTYPE_BOOL;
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
        out_dtype = TENZZA_DTYPE_VARCHAR;
        src_expr = fn.children[0].get();
        pat_expr = fn.children[1].get();
    } else {
        return false;
    }

    CheckNonBinaryCollationInTypeOrThrow(src_expr->return_type);
    CheckNonBinaryCollationInTypeOrThrow(pat_expr->return_type);
    CheckNonBinaryCollationInTypeOrThrow(fn.return_type);

    if ((state.disable_specializations || state.forced_variant == "str.regex_nfa") &&
        GetStringRegexNfaEvalFn() != nullptr &&
        TryEvalRegexNfaOnGpu(state, input, fn, site, out_col)) {
        return true;
    }

    const StringExprEngineApiTable &api = GetStringExprEngineApi();
    if (!api.library_loaded || api.string_regexp == nullptr) {
        return HandleExtendedOpUnsupportedOrThrow(state, lname.c_str(),
                                             "tenzza_string_regexp unavailable");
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
        if (GetStringRegexNfaEvalFn() != nullptr &&
            TryEvalRegexNfaOnGpu(state, input, fn, site, out_col)) {
            return true;
        }
        return HandleExtendedOpUnsupportedOrThrow(state, lname.c_str(), re_err);
    }

    DeviceColumn src = EvaluateExprOnGpu(state, input, *src_expr, site);
    if (src.row_count == 0ULL) {
        out_col = AllocateDeviceColumn(fn.return_type, out_dtype, 0ULL, 0ULL, true,
                                       state.device_id);
        return true;
    }

    if (src.IsIndexedStoreRef() || src.IsTransientDict()) {
        EnsureFlatOnGpu(src, state.device_id);
    }
    const TenzzaColumnView src_view = src.MakeView();
    ScopedRawViewGuard raw_guard(state.device_id);
    const int32_t rc = api.string_regexp(
        &src_view, op_mode, pat_str.empty() ? nullptr : pat_str.data(),
        static_cast<uint32_t>(pat_str.size()), opts_str.empty() ? nullptr : opts_str.data(),
        static_cast<uint32_t>(opts_str.size()), static_cast<int32_t>(group_val), &raw_guard.view,
        state.device_id);
    if (rc == TENZZA_STRING_ERR_UNSUPPORTED_OP) {
        if (GetStringRegexNfaEvalFn() != nullptr &&
            TryEvalRegexNfaOnGpu(state, input, fn, site, out_col)) {
            return true;
        }
        return HandleExtendedOpUnsupportedOrThrow(
            state, lname.c_str(),
            "regex pattern, options, or capture group outside native GPU NFA/PikeVM subset");
    }
    if (rc == TENZZA_STRING_ERR_BUFFER_TOO_SMALL) {
        throw FlatVarcharOverflowException(
            "NATIVE_PLAN_UNAVAILABLE: tenzza_string_regexp: materialized flat VARCHAR output exceeds 32-bit offset limit");
    }
    if (rc != TENZZA_STRING_OK) {
        MapStringEngineStatusToDuckDBException(rc, "tenzza_string_regexp");
    }

    out_col =
        AdoptRawViewToOwnedColumnOnGpu(raw_guard, fn.return_type, out_dtype, state.device_id);
    state.RecordVariant("str.regexp", "string_regexp");
    state.RecordKernelLaunch(1ULL);
    return true;
}

bool TryEvalVarcharCaseWhenOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                 const BoundCaseExpression &ce, ExprLoweringSite site,
                                 DeviceColumn &out_col) {
    if (ce.return_type.id() != LogicalTypeId::VARCHAR || ce.case_checks.empty()) {
        return false;
    }
    CheckNonBinaryCollationInTypeOrThrow(ce.return_type);
    const StringExprEngineApiTable &api = GetStringExprEngineApi();
    if (!api.library_loaded || api.string_case_when == nullptr) {
        return false;
    }
    if (input.row_count == 0ULL) {
        out_col = AllocateDeviceColumn(ce.return_type, TENZZA_DTYPE_VARCHAR, 0ULL, 0ULL, true,
                                       state.device_id);
        return true;
    }

    struct BranchValSlot {
        bool is_const_null;
        DeviceColumn col;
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
        DeviceColumn v = EvaluateExprOnGpu(state, input, e, site);
        if (v.logical_type != ce.return_type) {
            v = CastColumnOnGpu(state, v, ce.return_type);
        }
        if (v.IsIndexedStoreRef() || v.IsTransientDict()) {
            EnsureFlatOnGpu(v, state.device_id);
        }
        slot.col = std::move(v);
    };

    const size_t total_branches = ce.case_checks.size();
    std::vector<DeviceColumn> cond_cols(total_branches);
    std::vector<BranchValSlot> then_slots(total_branches);
    for (size_t b = 0; b < total_branches; ++b) {
        const BoundCaseCheck &chk = ce.case_checks[b];
        DeviceColumn c = EvaluateExprOnGpu(state, input, *chk.when_expr, site);
        if (c.dtype != TENZZA_DTYPE_BOOL) {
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

    // Native `tenzza_string_case_when` supports up to 256 branches per call; chunk from the back
    // when >256 branches are present so arbitrary branch counts execute natively on GPU.
    const size_t kMaxNativeBranches = 256u;
    DeviceColumn running_else;
    bool have_running_else = false;
    size_t end = total_branches;
    while (end > 0u) {
        const size_t start = (end > kMaxNativeBranches) ? (end - kMaxNativeBranches) : 0u;
        const size_t count = end - start;

        std::vector<TenzzaColumnView> c_views;
        std::vector<TenzzaColumnView> t_views;
        c_views.reserve(count);
        t_views.reserve(count);
        for (size_t b = start; b < end; ++b) {
            c_views.push_back(cond_cols[b].MakeView());
            t_views.push_back(then_slots[b].is_const_null ? MakeConstNullVarcharBroadcastView()
                                                          : then_slots[b].col.MakeView());
        }

        TenzzaColumnView else_view;
        const TenzzaColumnView *else_ptr = nullptr;
        if (have_running_else) {
            else_view = running_else.MakeView();
            else_ptr = &else_view;
        } else if (has_else) {
            else_view = else_slot.col.MakeView();
            else_ptr = &else_view;
        }

        ScopedRawViewGuard raw_guard(state.device_id);
        const int32_t rc = api.string_case_when(
            c_views.data(), t_views.data(), static_cast<uint32_t>(count), else_ptr,
            input.row_count, &raw_guard.view, state.device_id);
        if (rc == TENZZA_STRING_ERR_UNSUPPORTED_OP) {
            return HandleExtendedOpUnsupportedOrThrow(state, "case_when_varchar",
                                                 "unsupported GPU VARCHAR CASE WHEN");
        }
        if (rc == TENZZA_STRING_ERR_BUFFER_TOO_SMALL) {
            throw FlatVarcharOverflowException(
                "NATIVE_PLAN_UNAVAILABLE: tenzza_string_case_when: materialized flat VARCHAR output exceeds 32-bit offset limit");
        }
            if (rc != TENZZA_STRING_OK) {
            MapStringEngineStatusToDuckDBException(rc, "tenzza_string_case_when");
        }
        running_else = AdoptRawViewToOwnedColumnOnGpu(raw_guard, ce.return_type,
                                                      TENZZA_DTYPE_VARCHAR, state.device_id);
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
// Chains + Direct Contiguous StoreRef Slice Transforms
// ============================================================================

namespace {

bool MatchFusedStringChainLocal(ClientContext *client_opt, const BoundFunctionExpression &fn,
                                fused_chain_detail::MatchedFusedChainSpec &out) {
    return fused_chain_detail::MatchFusedStringChain(
        client_opt, fn, out, &TryExtractConstVarcharScalar, &TryExtractConstInt64Scalar);
}

bool TryRunGeneralRegexpReplaceLengthOnGpu(ExecRuntimeState &state,
                                           const DeviceColumn &src_col,
                                           const std::string &pat, const std::string &rew,
                                           const std::string &opts, bool is_bytes,
                                           uint64_t row_offset, uint64_t row_count,
                                           const LogicalType &out_ltype,
                                           DeviceColumn &out_col) {
    TenzzaStringRegexpReplaceFn rx_fn = GetStringRegexpReplaceFn();
    if (rx_fn == nullptr) return false;
    if (src_col.row_count == 0ULL) {
        out_col = AllocateDeviceColumn(out_ltype, TENZZA_DTYPE_I64, 0ULL, 0ULL, true, state.device_id);
        return true;
    }
    const DeviceColumn *eff_src = &src_col;
    DeviceColumn flat_holder;
    if (src_col.IsIndexedStoreRef() || src_col.IsTransientDict()) {
        flat_holder = MaterializeStoreRefToFlatOnGpu(src_col, state.device_id);
        eff_src = &flat_holder;
    }
    const TenzzaColumnView sv = eff_src->MakeView();
    ScopedRawViewGuard raw_guard(state.device_id);
    raw_guard.view.dtype = TENZZA_DTYPE_I64;
    raw_guard.view.store_table_hash = TENZZA_RXREP_OUT_MODE_MAGIC;
    raw_guard.view.store_col_idx =
        is_bytes ? TENZZA_RXREP_OUT_LENGTH_BYTES : TENZZA_RXREP_OUT_LENGTH_UTF8;
    const int32_t rc = rx_fn(&sv, pat.empty() ? nullptr : pat.data(),
                             static_cast<uint32_t>(pat.size()), rew.empty() ? nullptr : rew.data(),
                             static_cast<uint32_t>(rew.size()), opts.empty() ? nullptr : opts.data(),
                             static_cast<uint32_t>(opts.size()), row_offset, row_count,
                             &raw_guard.view, state.device_id);
    if (rc == TENZZA_STRING_ERR_UNSUPPORTED_OP) return false;
    if (rc != TENZZA_STRING_OK) {
        MapStringEngineStatusToDuckDBException(rc, "tenzza_string_regexp_replace:len");
    }
    DeviceColumn res = AdoptRawViewToOwnedColumnOnGpu(raw_guard, LogicalType::BIGINT,
                                                         TENZZA_DTYPE_I64, state.device_id);
    if (res.logical_type != out_ltype) {
        res = CastColumnOnGpu(state, res, out_ltype);
    }
    state.RecordVariant("str.fused_regexp_replace_len", "string_regexp_replace");
    state.RecordKernelLaunch(1ULL);
    out_col = std::move(res);
    return true;
}

} // namespace

bool TryRunFusedChainDescOnGpu(ExecRuntimeState &state, const DeviceColumn &src_col,
                               const TenzzaFusedStringChainDesc &desc, const LogicalType &out_ltype,
                               TenzzaDType out_dtype, const char *variant_tag,
                               DeviceColumn &out_col) {
    TenzzaStringFusedChainFn chain_fn = GetStringFusedChainFn();
    if (chain_fn == nullptr) return false;
    if (src_col.row_count == 0ULL) {
        out_col = AllocateDeviceColumn(out_ltype, out_dtype, 0ULL, 0ULL, true, state.device_id);
        return true;
    }
    const DeviceColumn *eff_src = &src_col;
    DeviceColumn flat_holder;
    if (src_col.IsIndexedStoreRef() || src_col.IsTransientDict()) {
        flat_holder = MaterializeStoreRefToFlatOnGpu(src_col, state.device_id);
        eff_src = &flat_holder;
    }
    const TenzzaColumnView sv = eff_src->MakeView();
    ScopedRawViewGuard raw_guard(state.device_id);
    const int32_t rc = chain_fn(&sv, &desc, &raw_guard.view, state.device_id);
    if (rc == TENZZA_STRING_ERR_UNSUPPORTED_OP) return false;
    if (rc == TENZZA_STRING_ERR_BUFFER_TOO_SMALL) {
        throw FlatVarcharOverflowException(
            "NATIVE_PLAN_UNAVAILABLE: tenzza_string_fused_chain: materialized flat VARCHAR output exceeds 32-bit offset limit");
    }
    if (rc != TENZZA_STRING_OK) {
        MapStringEngineStatusToDuckDBException(rc, "tenzza_string_fused_chain");
    }
    DeviceColumn res = AdoptRawViewToOwnedColumnOnGpu(
        raw_guard, (out_dtype == TENZZA_DTYPE_I64) ? LogicalType::BIGINT : out_ltype, out_dtype,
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

bool TryRunGeneralRegexpReplaceSliceOnGpu(ExecRuntimeState &state,
                                          const DeviceColumn &src_col,
                                          const std::string &pat, const std::string &rew,
                                          const std::string &opts, uint64_t row_offset,
                                          uint64_t row_count, const LogicalType &out_ltype,
                                          DeviceColumn &out_col) {
    TenzzaStringRegexpReplaceFn rx_fn = GetStringRegexpReplaceFn();
    if (rx_fn == nullptr) return false;
    if (src_col.row_count == 0ULL) {
        out_col = AllocateDeviceColumn(out_ltype, TENZZA_DTYPE_VARCHAR, 0ULL, 0ULL, true,
                                       state.device_id);
        return true;
    }
    const DeviceColumn *eff_src = &src_col;
    DeviceColumn flat_holder;
    if (src_col.IsIndexedStoreRef() || src_col.IsTransientDict()) {
        flat_holder = MaterializeStoreRefToFlatOnGpu(src_col, state.device_id);
        eff_src = &flat_holder;
    }
    const TenzzaColumnView sv = eff_src->MakeView();
    ScopedRawViewGuard raw_guard(state.device_id);
    const int32_t rc = rx_fn(&sv, pat.empty() ? nullptr : pat.data(),
                             static_cast<uint32_t>(pat.size()), rew.empty() ? nullptr : rew.data(),
                             static_cast<uint32_t>(rew.size()), opts.empty() ? nullptr : opts.data(),
                             static_cast<uint32_t>(opts.size()), row_offset, row_count,
                             &raw_guard.view, state.device_id);
    if (rc == TENZZA_STRING_ERR_UNSUPPORTED_OP) return false;
    if (rc == TENZZA_STRING_ERR_BUFFER_TOO_SMALL) {
        throw FlatVarcharOverflowException(
            "NATIVE_PLAN_UNAVAILABLE: tenzza_string_regexp_replace: materialized flat VARCHAR output exceeds 32-bit offset limit");
    }
    if (rc != TENZZA_STRING_OK) {
        MapStringEngineStatusToDuckDBException(rc, "tenzza_string_regexp_replace");
    }
    out_col = AdoptRawViewToOwnedColumnOnGpu(raw_guard, out_ltype, TENZZA_DTYPE_VARCHAR,
                                             state.device_id);
    state.RecordVariant("str.regexp_replace", "string_regexp_replace");
    state.RecordKernelLaunch(1ULL);
    return true;
}

bool TryEvalGeneralRegexpReplaceOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                      const BoundFunctionExpression &fn, ExprLoweringSite site,
                                      DeviceColumn &out_col) {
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
    if (GetStringRegexpReplaceFn() == nullptr) return false;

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

    DeviceColumn src = EvaluateExprOnGpu(state, input, *fn.children[0], site);
    return TryRunGeneralRegexpReplaceSliceOnGpu(state, src, pat, rew, opts, 0ULL, 0ULL,
                                                fn.return_type, out_col);
}

bool TryEvalFusedStringChainOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                  const BoundFunctionExpression &fn, ExprLoweringSite site,
                                  DeviceColumn &out_col) {
    if (!state.forced_variant.empty() || state.disable_specializations) return false;
    fused_chain_detail::MatchedFusedChainSpec spec;
    if (!MatchFusedStringChainLocal(&state.exec_ctx.client, fn, spec) || spec.base_src == nullptr) {
        return false;
    }
    if (spec.is_regexp_replace_len) {
        if (GetStringRegexpReplaceFn() == nullptr) return false;
    } else if (GetStringFusedChainFn() == nullptr) {
        return false;
    }
    if (spec.const_null_result) {
        out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id);
        state.RecordVariant(
            spec.is_regexp_replace_len ? "str.fused_regexp_replace_len" : "str.fused_chain",
            spec.is_regexp_replace_len ? "string_regexp_replace" : "string_fused_chain");
        state.RecordKernelLaunch(1ULL);
        return true;
    }
    DeviceColumn src = EvaluateExprOnGpu(state, input, *spec.base_src, site);
    if (spec.is_regexp_replace_len) {
        return TryRunGeneralRegexpReplaceLengthOnGpu(
            state, src, spec.arg0_store, spec.arg1_store, spec.rx_opts_store, spec.rx_is_bytes,
            0ULL, 0ULL, fn.return_type, out_col);
    }
    return TryRunFusedChainDescOnGpu(state, src, spec.desc, fn.return_type, spec.out_dtype,
                                     "str.fused_chain", out_col);
}

bool IsZeroIntermediateFusedVarcharExpr(const Expression &expr) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) return false;
    fused_chain_detail::MatchedFusedChainSpec spec;
    if (!MatchFusedStringChainLocal(nullptr, expr.Cast<BoundFunctionExpression>(), spec)) {
        return false;
    }
    if (spec.base_src == nullptr || ExprHasComputedVarcharTransform(*spec.base_src, true)) {
        return false;
    }
    return spec.is_regexp_replace_len || spec.out_dtype != TENZZA_DTYPE_VARCHAR ||
           spec.desc.chain_kind == TENZZA_STR_CHAIN_LEFT_TRIM_WS ||
           spec.desc.chain_kind == TENZZA_STR_CHAIN_LEFT_TRIM_CHARS;
}

bool CanEvalFusedStringChainOnStoreRef(const DeviceTable &base_table,
                                       const BoundFunctionExpression &fn,
                                       size_t &src_col_idx_out) {
    fused_chain_detail::MatchedFusedChainSpec spec;
    if (!MatchFusedStringChainLocal(nullptr, fn, spec) || spec.base_src == nullptr) return false;
    if (spec.is_regexp_replace_len) {
        if (GetStringRegexpReplaceFn() == nullptr) return false;
    } else if (GetStringFusedChainFn() == nullptr) {
        return false;
    }
    return fused_chain_detail::ResolveDirectStoreRefVarcharCol(base_table, *spec.base_src,
                                                               src_col_idx_out);
}

bool TryEvalFusedStringChainSliceOnGpu(ExecRuntimeState &state, const DeviceTable &base_table,
                                       const BoundFunctionExpression &fn, uint64_t row_offset,
                                       uint64_t row_count, DeviceColumn &out_col) {
    fused_chain_detail::MatchedFusedChainSpec spec;
    size_t src_col_idx = 0u;
    if (!MatchFusedStringChainLocal(&state.exec_ctx.client, fn, spec) || spec.base_src == nullptr ||
        !fused_chain_detail::ResolveDirectStoreRefVarcharCol(base_table, *spec.base_src,
                                                             src_col_idx)) {
        return false;
    }
    if (spec.is_regexp_replace_len) {
        if (GetStringRegexpReplaceFn() == nullptr) return false;
    } else if (GetStringFusedChainFn() == nullptr) {
        return false;
    }
    if (spec.const_null_result) {
        out_col = MakeAllNullColumnOnGpu(fn.return_type, row_count, state.device_id);
        return true;
    }
    if (spec.is_regexp_replace_len) {
        return TryRunGeneralRegexpReplaceLengthOnGpu(
            state, base_table.columns[src_col_idx], spec.arg0_store, spec.arg1_store,
            spec.rx_opts_store, spec.rx_is_bytes, row_offset, row_count, fn.return_type, out_col);
    }
    spec.desc.slice_row_offset = row_offset;
    spec.desc.slice_row_count = row_count;
    return TryRunFusedChainDescOnGpu(state, base_table.columns[src_col_idx], spec.desc,
                                     fn.return_type, spec.out_dtype, "str.slice_stream", out_col);
}

} // namespace tenzza
} // namespace duckdb
