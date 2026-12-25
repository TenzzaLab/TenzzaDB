// SPDX-License-Identifier: Apache-2.0
// Extended Native GPU expression & string operators.
// Strict -std=c++11.

#include "executor/expr_eval_ext.hpp"

#include "abi/nested_column_bridge.hpp"
#include "abi/primitives_loader.hpp"
#include "abi/string_expr_loader.hpp"
#include "executor/chunked_varchar_ops.hpp"
#include "executor/dict_propagation.hpp"
#include "executor/expr_eval_dyn_dispatch.hpp"
#include "executor/expr_eval_fused_chain.hpp"
#include "executor/expr_eval_internal.hpp"
#include "executor/operators/fused_stage_op.hpp"
#include "executor/ops_m4_general.hpp"
#include "plan/func_alias_canonical.hpp"
#include "planner/expr_cast_policy.hpp"
#include "planner/regexp_literal.hpp"
#include "tenzza_execution_mode.hpp"

#include "duckdb/common/allocator.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/common/types/interval.hpp"
#include "duckdb/common/types/string_type.hpp"
#include "duckdb/planner/expression/bound_case_expression.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace duckdb {
namespace tenzza {

namespace expr_eval_detail {
bool TryEvalDynamicReplaceOnGpu(ExecRuntimeState &, const DeviceTable &, const BoundFunctionExpression &, ExprLoweringSite, DeviceColumn &);
bool TryEvalDynamicSplitPartOnGpu(ExecRuntimeState &, const DeviceTable &, const Expression &, const Expression &,
                                  const Expression &, const LogicalType &, bool, ExprLoweringSite, DeviceColumn &);
} // namespace expr_eval_detail

namespace {

using fused_stage_op::AdoptRawViewToOwnedColumnOnGpu;
using fused_stage_op::ScopedRawViewGuard;
using fused_stage_op::TryExtractConstInt64Opt;
using fused_stage_op::TryExtractConstVarcharOpt;

const DeviceColumn *FlattenIfIndexedOrDict(const DeviceColumn &src, DeviceColumn &holder, int32_t dev) {
    if (src.IsIndexedStoreRef() || src.IsTransientDict()) { holder = MaterializeStoreRefToFlatOnGpu(src, dev); return &holder; }
    return &src;
}

void AdoptRawStringResult(ExecRuntimeState &state, int32_t rc, ScopedRawViewGuard &rg, const LogicalType &out_lt,
                          TenzzaDType out_dt, const char *ctx, const char *vid, const char *fam, DeviceColumn &out_col,
                          bool chk_ov = true) {
    if (chk_ov && rc == TENZZA_STRING_ERR_BUFFER_TOO_SMALL) {
        throw FlatVarcharOverflowException(std::string("NATIVE_PLAN_UNAVAILABLE: ") + ctx + ": materialized flat VARCHAR output exceeds 32-bit offset limit");
    }
    if (rc != TENZZA_STRING_OK) MapStringEngineStatusToDuckDBException(rc, ctx);
    DeviceColumn res = AdoptRawViewToOwnedColumnOnGpu(rg, out_dt == TENZZA_DTYPE_I64 ? LogicalType::BIGINT : out_lt, out_dt, state.device_id);
    if (res.logical_type != out_lt) res = CastColumnOnGpu(state, res, out_lt);
    state.RecordVariant(vid, fam); state.RecordKernelLaunch(1ULL);
    out_col = std::move(res);
}

TenzzaColumnView MakeConstNullVarcharBroadcastView() {
    TenzzaColumnView v; std::memset(&v, 0, sizeof(v));
    v.dtype = TENZZA_DTYPE_VARCHAR; v.storage_kind = TENZZA_STORAGE_FLAT; v.row_count = 1ULL; v.has_nulls = 1u;
    return v;
}

struct VarcharEvalSlot { bool is_const_null; DeviceColumn col; VarcharEvalSlot() : is_const_null(false) {} };

void EvalVarcharSlotOnGpu(ExecRuntimeState &state, const DeviceTable &input, const Expression &e,
                          const LogicalType &target, ExprLoweringSite site, VarcharEvalSlot &slot) {
    CheckNonBinaryCollationInTypeOrThrow(e.return_type);
    if (e.return_type.id() == LogicalTypeId::SQLNULL) { slot.is_const_null = true; return; }
    bool cn = false; std::string cs;
    if (e.return_type.id() == LogicalTypeId::VARCHAR && TryExtractConstVarcharOpt(&state.exec_ctx.client, e, cn, cs)) {
        if (cn) slot.is_const_null = true;
        else slot.col = MakeConstantColumnOnGpu(Value(cs), target, 1ULL, state.device_id);
        return;
    }
    DeviceColumn v = EvaluateExprOnGpu(state, input, e, site);
    if (v.logical_type != target) v = CastColumnOnGpu(state, v, target);
    if (v.IsIndexedStoreRef() || v.IsTransientDict()) EnsureFlatOnGpu(v, state.device_id);
    slot.col = std::move(v);
}

void FlattenConcatOpTree(const Expression &expr, std::vector<const Expression *> &leaves) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_FUNCTION && expr.return_type.id() == LogicalTypeId::VARCHAR) {
        const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
        if (CanonicalFuncName(fn) == "||" && fn.children.size() == 2u && fn.children[0] && fn.children[1] &&
            fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR && fn.children[1]->return_type.id() == LogicalTypeId::VARCHAR) {
            FlattenConcatOpTree(*fn.children[0], leaves); FlattenConcatOpTree(*fn.children[1], leaves); return;
        }
    }
    leaves.push_back(&expr);
}

bool EvalStringConcatBatchOnGpu(ExecRuntimeState &state, const StringExprEngineApiTable &api,
                                const std::vector<TenzzaColumnView> &views, uint8_t mode, const char *sp,
                                uint32_t sl, uint8_t snull, const LogicalType &out_lt, DeviceColumn &out_col) {
    ScopedRawViewGuard rg(state.device_id);
    const int32_t rc = api.string_concat(views.data(), static_cast<uint32_t>(views.size()), mode, sp, sl, snull, &rg.view, state.device_id);
    if (rc == TENZZA_STRING_ERR_UNSUPPORTED_OP) {
        return HandleExtendedOpUnsupportedOrThrow(state, "concat", "unsupported GPU string concatenation inputs");
    }
    AdoptRawStringResult(state, rc, rg, out_lt, TENZZA_DTYPE_VARCHAR, "tenzza_string_concat", "str.concat", "string_concat", out_col);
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
    case LogicalTypeId::UTINYINT: case LogicalTypeId::USMALLINT:case LogicalTypeId::UINTEGER:
        out_val = c.value.GetValue<int64_t>(); return true;
    case LogicalTypeId::DOUBLE: case LogicalTypeId::FLOAT: {
        const double d = c.value.GetValue<double>();
        if (d >= -1e15 && d <= 1e15) { out_val = static_cast<int64_t>(d); return true; }
        return false;
    }
    default: return false;
    }
}

bool TryEvalUnicodeCase2PassFallback(ExecRuntimeState &state, const DeviceColumn &src, int32_t op_code,
                                     const LogicalType &out_lt, DeviceColumn &out_col) {
    if ((op_code != TENZZA_STR_OP_LOWER_UTF8_BMP && op_code != TENZZA_STR_OP_UPPER_UTF8_BMP) || !GetStringUnicodeCase2PassFn()) return false;
    DeviceTable dummy; dummy.row_count = src.row_count; dummy.device_id = state.device_id;
    const DeviceTable *act = dyn_dispatch::GetActiveFilterMaskTable(state);
    return dyn_dispatch::TryEvalUnicodeCase2PassMaskedOnGpu(
        state, (act && act->row_count == src.row_count) ? *act : dummy, src, op_code == TENZZA_STR_OP_UPPER_UTF8_BMP, out_lt, out_col);
}

bool ExtractRegexpReplaceConstArgs(ClientContext *client_opt, const BoundFunctionExpression &fn, bool throw_nb,
                                   std::string &pat, std::string &rew, std::string &opts, bool &null_res) {
    if (CanonicalFuncName(fn) != "regexp_replace" || (fn.children.size() != 3u && fn.children.size() != 4u) ||
        fn.return_type.id() != LogicalTypeId::VARCHAR) return false;
    if (throw_nb) CheckNonBinaryCollationInTypeOrThrow(fn.return_type);
    else if (!StringType::GetCollation(fn.return_type).empty()) return false;
    opts.clear(); null_res = false;
    for (size_t i = 0u; i < fn.children.size(); ++i) {
        if (!fn.children[i] || fn.children[i]->return_type.id() != LogicalTypeId::VARCHAR) return false;
        if (throw_nb) CheckNonBinaryCollationInTypeOrThrow(fn.children[i]->return_type);
        else if (!StringType::GetCollation(fn.children[i]->return_type).empty()) return false;
        if (i == 0u) continue;
        bool n = false; std::string &v = (i == 1u) ? pat : ((i == 2u) ? rew : opts);
        if (!TryExtractConstVarcharOpt(client_opt, *fn.children[i], n, v)) return false;
        null_res = null_res || n;
    }
    return true;
}

bool PlanLiteralRegexpReplace(const BoundFunctionExpression &fn, std::string &pat, std::string &rew, uint8_t &mode, bool &nr) {
    std::string opts;
    return ExtractRegexpReplaceConstArgs(nullptr, fn, false, pat, rew, opts, nr) && ParseLiteralRegexpReplace(pat, rew, opts, mode);
}

bool PlanGeneralRegexpReplace(const BoundFunctionExpression &fn, std::string &pat, std::string &rew, std::string &opts, bool &nr) {
    std::string err;
    return ExtractRegexpReplaceConstArgs(nullptr, fn, false, pat, rew, opts, nr) && (nr || ValidateGeneralRegexpReplace(pat, rew, opts, err));
}

bool RunReplaceSplitWithFlatRetry(ExecRuntimeState &state, const StringExprEngineApiTable &api, DeviceColumn &src,
                                  uint8_t mode, const std::string &a0, const std::string &a1, int64_t idx_val,
                                  const LogicalType &out_lt, const char *op_nm, const char *ctx, const char *vid,
                                  const char *fam, DeviceColumn &out_col) {
    if (src.IsIndexedStoreRef() || src.IsTransientDict()) EnsureFlatOnGpu(src, state.device_id);
    for (int pass = 0; pass < 2; ++pass) {
        const TenzzaColumnView sv = src.MakeView(); ScopedRawViewGuard rg(state.device_id);
        const int32_t rc = api.string_replace_split(
            &sv, mode, a0.empty() ? nullptr : a0.data(), static_cast<uint32_t>(a0.size()),
            a1.empty() ? nullptr : a1.data(), static_cast<uint32_t>(a1.size()), idx_val, &rg.view, state.device_id);
        if (rc == TENZZA_STRING_OK) { AdoptRawStringResult(state, rc, rg, out_lt, TENZZA_DTYPE_VARCHAR, ctx, vid, fam, out_col); return true; }
        if (rc == TENZZA_STRING_ERR_UNSUPPORTED_OP && pass == 0 && src.IsStoreRef()) { EnsureFlatOnGpu(src, state.device_id); continue; }
        if (rc == TENZZA_STRING_ERR_UNSUPPORTED_OP) {
            return HandleExtendedOpUnsupportedOrThrow(state, op_nm, std::string("unsupported GPU ") + op_nm + " operation");
        }
        AdoptRawStringResult(state, rc, rg, out_lt, TENZZA_DTYPE_VARCHAR, ctx, vid, fam, out_col);
    }
    return false;
}

bool RunRegexpReplaceRawOnGpu(ExecRuntimeState &state, const DeviceColumn &src_col, const std::string &pat,
                              const std::string &rew, const std::string &opts, uint64_t roff, uint64_t rcnt,
                              bool len_mode, bool is_bytes, const LogicalType &out_lt, DeviceColumn &out_col) {
    TenzzaStringRegexpReplaceFn rx_fn = GetStringRegexpReplaceFn();
    if (!rx_fn) return false;
    const TenzzaDType odt = len_mode ? TENZZA_DTYPE_I64 : TENZZA_DTYPE_VARCHAR;
    if (src_col.row_count == 0ULL) { out_col = AllocateDeviceColumn(out_lt, odt, 0ULL, 0ULL, true, state.device_id); return true; }
    DeviceColumn fh; const TenzzaColumnView sv = FlattenIfIndexedOrDict(src_col, fh, state.device_id)->MakeView();
    ScopedRawViewGuard rg(state.device_id);
    if (len_mode) {
        rg.view.dtype = TENZZA_DTYPE_I64; rg.view.store_table_hash = TENZZA_RXREP_OUT_MODE_MAGIC;
        rg.view.store_col_idx = is_bytes ? TENZZA_RXREP_OUT_LENGTH_BYTES : TENZZA_RXREP_OUT_LENGTH_UTF8;
    }
    const int32_t rc = rx_fn(&sv, pat.empty() ? nullptr : pat.data(), static_cast<uint32_t>(pat.size()),
                             rew.empty() ? nullptr : rew.data(), static_cast<uint32_t>(rew.size()),
                             opts.empty() ? nullptr : opts.data(), static_cast<uint32_t>(opts.size()),
                             roff, rcnt, &rg.view, state.device_id);
    if (rc == TENZZA_STRING_ERR_UNSUPPORTED_OP) return false;
    AdoptRawStringResult(state, rc, rg, out_lt, odt, len_mode ? "tenzza_string_regexp_replace:len" : "tenzza_string_regexp_replace",
                         len_mode ? "str.fused_regexp_replace_len" : "str.regexp_replace", "string_regexp_replace", out_col, !len_mode);
    return true;
}

bool EvalSplitPartCoreOnGpu(ExecRuntimeState &state, const DeviceTable &input, const Expression &src_e,
                            const Expression &delim_e, const Expression &idx_e, const LogicalType &out_lt,
                            bool coalesce_empty, ExprLoweringSite site, DeviceColumn &out_col) {
    CheckNonBinaryCollationInTypeOrThrow(src_e.return_type);
    CheckNonBinaryCollationInTypeOrThrow(delim_e.return_type);
    CheckNonBinaryCollationInTypeOrThrow(out_lt);
    const StringExprEngineApiTable &api = GetStringExprEngineApi();
    if (!api.library_loaded || !api.string_replace_split) return false;
    bool dn = false, in = false; std::string ds; int64_t iv = 0LL;
    if (!TryExtractConstVarcharOpt(&state.exec_ctx.client, delim_e, dn, ds) ||
        !TryExtractConstInt64Opt(&state.exec_ctx.client, idx_e, in, iv)) {
        return expr_eval_detail::TryEvalDynamicSplitPartOnGpu(state, input, src_e, delim_e, idx_e, out_lt, coalesce_empty, site, out_col);
    }
    if (dn || in || (iv == 0LL && coalesce_empty)) {
        out_col = coalesce_empty ? MakeConstantColumnOnGpu(Value(""), out_lt, input.row_count, state.device_id)
                                 : MakeAllNullColumnOnGpu(out_lt, input.row_count, state.device_id);
        state.RecordVariant("str.split_part", "string_split_part"); state.RecordKernelLaunch(1ULL); return true;
    }
    DeviceColumn src = EvaluateExprOnGpu(state, input, src_e, site);
    if (src.row_count == 0ULL) { out_col = AllocateDeviceColumn(out_lt, TENZZA_DTYPE_VARCHAR, 0ULL, 0ULL, true, state.device_id); return true; }
    if (iv == 0LL) {
        if (api.string_case_when) {
            DeviceColumn fs = src.IsStoreRef() ? MaterializeStoreRefToFlatOnGpu(src, state.device_id) : ShareColumn(src);
            DeviceColumn is_nn = expr_eval_detail::EvalUnaryVmOp(state, TENZZA_EOP_IS_NOT_NULL, fs, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
            DeviceColumn el = MakeConstantColumnOnGpu(Value(""), out_lt, 1ULL, state.device_id);
            TenzzaColumnView cv = is_nn.MakeView(), tv = el.MakeView(); ScopedRawViewGuard rg(state.device_id);
            if (api.string_case_when(&cv, &tv, 1u, nullptr, src.row_count, &rg.view, state.device_id) == TENZZA_STRING_OK) {
                out_col = AdoptRawViewToOwnedColumnOnGpu(rg, out_lt, TENZZA_DTYPE_VARCHAR, state.device_id);
                state.RecordVariant("str.split_part", "string_split_part"); state.RecordKernelLaunch(1ULL); return true;
            }
        }
        return HandleExtendedOpUnsupportedOrThrow(state, "split_part", "split_part index 0 unsupported");
    }
    DeviceColumn res;
    if (!RunReplaceSplitWithFlatRetry(state, api, src, 1u, ds, std::string(), iv, out_lt, "split_part",
                                      "tenzza_string_replace_split:split_part", "str.split_part", "string_split_part", res)) return false;
    if (coalesce_empty && res.has_nulls && api.string_concat) {
        DeviceColumn co;
        if (EvalStringConcatBatchOnGpu(state, api, {res.MakeView()}, 0u, nullptr, 0u, 0u, out_lt, co)) { out_col = std::move(co); return true; }
    }
    out_col = std::move(res); return true;
}

} // namespace

bool IsSplitPartCoalescePattern(const Expression &expr, const Expression **src_out,
                                const Expression **delim_out, const Expression **idx_out) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_OPERATOR ||
        expr.GetExpressionType() != ExpressionType::OPERATOR_COALESCE || expr.return_type.id() != LogicalTypeId::VARCHAR) return false;
    const BoundOperatorExpression &op = expr.Cast<BoundOperatorExpression>();
    bool cn = false; std::string cs;
    if (op.children.size() != 2u || !op.children[0] || !op.children[1] ||
        !expr_eval_detail::TryExtractConstString(*op.children[1], cn, cs) || cn || !cs.empty() ||
        op.children[0]->GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) return false;
    const BoundFunctionExpression &ex = op.children[0]->Cast<BoundFunctionExpression>();
    const std::string en = CanonicalFuncName(ex);
    if ((en != "array_extract" && en != "list_extract") || ex.children.size() != 2u || !ex.children[0] || !ex.children[1] ||
        ex.return_type.id() != LogicalTypeId::VARCHAR || !ex.children[1]->return_type.IsIntegral() ||
        ex.children[0]->GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) return false;
    const BoundFunctionExpression &sp = ex.children[0]->Cast<BoundFunctionExpression>();
    const std::string sn = CanonicalFuncName(sp);
    if ((sn != "string_split" && sn != "str_split" && sn != "string_to_array" && sn != "split") ||
        sp.children.size() != 2u || !sp.children[0] || !sp.children[1] ||
        sp.children[0]->return_type.id() != LogicalTypeId::VARCHAR || sp.children[1]->return_type.id() != LogicalTypeId::VARCHAR) return false;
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

bool ValidateExtendedRegexpPatternAndOptions(const std::string &pat, const std::string &opts, std::string &fail_reason) {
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

bool HandleExtendedOpUnsupportedOrThrow(ExecRuntimeState &state, const char *op_name, const std::string &detail) {
    if (IsTenzzaRequired(state.exec_ctx.client)) {
        throw NotImplementedException(std::string("NATIVE_PLAN_UNAVAILABLE: ") + (op_name ? op_name : "extended_op") + ": " + detail);
    }
    return false;
}

bool TryEvalExtendedStringTransformOnGpu(ExecRuntimeState &state, int32_t op_code, const char *op_name,
                                         const DeviceColumn &src_col, const TenzzaLikePatternDesc *pat_ptr,
                                         const TenzzaStringSliceDesc *slice_ptr, const LogicalType &out_ltype,
                                         DeviceColumn &out_col) {
    CheckNonBinaryCollationInTypeOrThrow(src_col.logical_type); CheckNonBinaryCollationInTypeOrThrow(out_ltype);
    if ((pat_ptr && pat_ptr->collation_is_non_binary) || (slice_ptr && slice_ptr->collation_is_non_binary)) {
        throw NotImplementedException("NON_BINARY_COLLATION in string operation");
    }
    if (src_col.dtype != TENZZA_DTYPE_VARCHAR) throw InternalException("TryEvalExtendedStringTransformOnGpu requires VARCHAR input");
    const StringExprEngineApiTable &api = GetStringExprEngineApi();
    if (!api.library_loaded) return HandleExtendedOpUnsupportedOrThrow(state, op_name, "native library unavailable");
    if (src_col.row_count == 0ULL) {
        out_col = AllocateDeviceColumn(out_ltype, TENZZA_DTYPE_VARCHAR, 0ULL, 0ULL, true, state.device_id); return true;
    }

    const fused_stage_op::FusedStageExecContext sc(state);
    const fused_stage_op::StringExecPolicy sp = fused_stage_op::ResolveStringExecPolicy(sc);
    const DeviceColumn *eff = &src_col; DeviceColumn fh;
    if (src_col.IsIndexedStoreRef() || src_col.IsTransientDict() || (sp.force_flat_str && src_col.IsStoreRef())) {
        fh = MaterializeStoreRefToFlatOnGpu(src_col, state.device_id); eff = &fh;
    }
    const bool is_comp = eff->IsDirectStoreRef() && (eff->storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF ||
                                                     eff->storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF);
    const bool is_case = (op_code == TENZZA_STR_OP_LOWER_UTF8_BMP || op_code == TENZZA_STR_OP_UPPER_UTF8_BMP);
    if (is_comp && sp.allow_compressed_slice_chain) {
        if (TenzzaStringFusedChainFn cfn = GetStringFusedChainFn()) {
            TenzzaFusedStringChainDesc d; std::memset(&d, 0, sizeof(d)); bool mapped = true;
            if (is_case) d.chain_kind = (op_code == TENZZA_STR_OP_LOWER_UTF8_BMP) ? TENZZA_STR_CHAIN_SLICE_LOWER : TENZZA_STR_CHAIN_SLICE_UPPER;
            else if ((op_code == TENZZA_STR_OP_TRIM_CHARS || op_code == TENZZA_STR_OP_LTRIM_CHARS || op_code == TENZZA_STR_OP_RTRIM_CHARS) && pat_ptr) {
                d.chain_kind = TENZZA_STR_CHAIN_SLICE_TRIM_CHARS;
                d.trim_side_flags = op_code == TENZZA_STR_OP_LTRIM_CHARS ? 1u : (op_code == TENZZA_STR_OP_RTRIM_CHARS ? 2u : 3u);
                d.arg0_bytes = pat_ptr->pattern_bytes; d.arg0_len = pat_ptr->total_pattern_bytes;
            } else if ((op_code == TENZZA_STR_OP_LEFT_UTF8 || op_code == TENZZA_STR_OP_RIGHT_UTF8) && slice_ptr) {
                d.chain_kind = TENZZA_STR_CHAIN_SLICE_SUBSTR;
                d.slice_mode = op_code == TENZZA_STR_OP_LEFT_UTF8 ? 1u : 2u; d.slice_len = slice_ptr->slice_len;
            } else mapped = false;
            if (mapped) {
                const TenzzaColumnView sv = eff->MakeView(); ScopedRawViewGuard rg(state.device_id);
                const int32_t crc = cfn(&sv, &d, &rg.view, state.device_id);
                if (crc == TENZZA_STRING_OK || crc == TENZZA_STRING_ERR_BUFFER_TOO_SMALL) {
                    AdoptRawStringResult(state, crc, rg, out_ltype, TENZZA_DTYPE_VARCHAR, op_name ? op_name : "string_op",
                                         "str.s1_compressed", "string_fused_chain", out_col);
                    return true;
                }
                if (crc == TENZZA_STRING_ERR_UNSUPPORTED_OP && is_case) {
                    return TryEvalUnicodeCase2PassFallback(state, src_col, op_code, out_ltype, out_col) ||
                           HandleExtendedOpUnsupportedOrThrow(state, op_name, "input outside native GPU string support");
                }
            }
        }
    }
    if ((is_comp && !api.string_eval_compressed_capture && !api.string_eval_compressed) ||
        (!is_comp && !api.string_eval_flat_capture && !api.string_eval_flat)) {
        return HandleExtendedOpUnsupportedOrThrow(state, op_name, "string engine unavailable");
    }
    const uint64_t vcap = (is_comp && eff->byte_count == 0ULL)
                              ? std::min<uint64_t>(1024ULL << 20, std::max<uint64_t>(4096ULL, eff->row_count * 16ULL))
                              : (is_case ? std::max<uint64_t>(16ULL, eff->byte_count + (eff->byte_count / 2ULL) + 16ULL)
                                         : std::max<uint64_t>(16ULL, eff->byte_count));
    const int32_t rc = fused_stage_op::RunStringOpWithResizeLoop(
        state, *eff, is_comp, out_ltype, TENZZA_DTYPE_VARCHAR, vcap, op_name ? op_name : "string_op",
        [&](const TenzzaColumnView &sv, TenzzaColumnView &dv) -> int32_t {
            if (is_comp) {
                return api.string_eval_compressed_capture
                           ? api.string_eval_compressed_capture(&sv, op_code, pat_ptr, slice_ptr, nullptr, &dv, state.device_id)
                           : api.string_eval_compressed(&sv, op_code, pat_ptr, slice_ptr, &dv, state.device_id);
            }
            return api.string_eval_flat_capture
                       ? api.string_eval_flat_capture(&sv, op_code, pat_ptr, slice_ptr, nullptr, &dv, state.device_id)
                       : api.string_eval_flat(&sv, op_code, pat_ptr, slice_ptr, &dv, state.device_id);
        }, out_col);
    if (rc == TENZZA_STRING_ERR_UNSUPPORTED_OP) {
        return TryEvalUnicodeCase2PassFallback(state, src_col, op_code, out_ltype, out_col) ||
               HandleExtendedOpUnsupportedOrThrow(state, op_name, "input outside native GPU string support");
    }
    return rc == TENZZA_STRING_OK;
}

bool TryEvalInListOnGpu(ExecRuntimeState &state, const DeviceTable &input, const BoundOperatorExpression &op,
                        ExprLoweringSite site, DeviceColumn &out_col) {
    const ExpressionType et = op.GetExpressionType();
    const StringExprEngineApiTable &api = GetStringExprEngineApi();
    if ((et != ExpressionType::COMPARE_IN && et != ExpressionType::COMPARE_NOT_IN) || op.children.empty() ||
        !op.children[0] || !api.library_loaded || !api.expr_eval_in_list) return false;
    const bool not_in = et == ExpressionType::COMPARE_NOT_IN;
    const LogicalType &lt = op.children[0]->return_type;
    CheckNonBinaryCollationInTypeOrThrow(lt);
    if (lt.id() == LogicalTypeId::SQLNULL) {
        out_col = (op.children.size() == 1u)
                      ? MakeConstantColumnOnGpu(Value::BOOLEAN(not_in), LogicalType::BOOLEAN, input.row_count, state.device_id)
                      : MakeAllNullColumnOnGpu(LogicalType::BOOLEAN, input.row_count, state.device_id);
        state.RecordVariant("expr.in_list", "expr_in_list"); state.RecordKernelLaunch(1ULL); return true;
    }
    TenzzaDType ldt = TENZZA_DTYPE_I64;
    if (!TryMapLogicalTypeToBridgeDType(lt, ldt)) return false;
    std::vector<Value> vals; vals.reserve(op.children.size() > 1u ? op.children.size() - 1u : 0u);
    uint8_t has_null = 0u;
    for (size_t i = 1u; i < op.children.size(); ++i) {
        if (!op.children[i]) return false;
        CheckNonBinaryCollationInTypeOrThrow(op.children[i]->return_type);
        Value v;
        if (!fused_stage_op::TryEvalConstScalarOpt(&state.exec_ctx.client, *op.children[i], v)) return false;
        if (v.IsNull()) { has_null = 1u; continue; }
        if (v.type() != lt) {
            Value cv; string em;
            if (!v.TryCastAs(state.exec_ctx.client, lt, cv, &em)) return false;
            v = std::move(cv);
        }
        vals.push_back(std::move(v));
    }
    DeviceColumn lhs = EvaluateExprOnGpu(state, input, *op.children[0], site);
    if (lhs.row_count == 0ULL) { out_col = AllocateDeviceColumn(LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL, 0ULL, 0ULL, true, state.device_id); return true; }

    DeviceColumn lcol; TenzzaColumnView lview; std::memset(&lview, 0, sizeof(lview));
    const TenzzaColumnView *lptr = nullptr;
    if (!vals.empty()) {
        vector<LogicalType> lts(1, lt); ColumnDataCollection coll(state.exec_ctx.client, lts);
        ColumnDataAppendState as; coll.InitializeAppend(as);
        DataChunk ch; ch.Initialize(Allocator::Get(state.exec_ctx.client), lts);
        for (size_t off = 0u; off < vals.size(); off += STANDARD_VECTOR_SIZE) {
            const idx_t b = static_cast<idx_t>(std::min<size_t>(STANDARD_VECTOR_SIZE, vals.size() - off));
            ch.Reset(); for (idx_t j = 0; j < b; ++j) ch.data[0].SetValue(j, vals[off + j]);
            ch.SetCardinality(b); coll.Append(as, ch);
        }
        vector<ColumnBinding> sb(1, ColumnBinding(0, 0));
        lcol = std::move(UploadCollectionToTable(coll, sb, state.device_id).columns[0]);
        if (lcol.IsNativeNested()) lcol = EncodeNativeNestedSortKeyOnGpu(lcol, state.device_id);
        lview = lcol.MakeView(); lptr = &lview;
    }
    if (lhs.IsNativeNested()) lhs = EncodeNativeNestedSortKeyOnGpu(lhs, state.device_id);
    else if (lhs.IsTransientDict()) {
        if (TryEvalInListOnTransientDict(state, lhs, lptr, has_null, not_in, out_col)) return true;
        EnsureFlatOnGpu(lhs, state.device_id);
    } else if (lhs.IsIndexedStoreRef()) EnsureFlatOnGpu(lhs, state.device_id);

    DeviceColumn dst = AllocateDeviceColumn(LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL, lhs.row_count, 0ULL, true, state.device_id);
    const TenzzaColumnView lv = lhs.MakeView(); TenzzaColumnView dv = dst.MakeMutableView();
    const int32_t rc = api.expr_eval_in_list(&lv, lptr, has_null, not_in ? 1u : 0u, &dv, state.device_id);
    if (rc == TENZZA_EXPR_ERR_UNSUPPORTED) return HandleExtendedOpUnsupportedOrThrow(state, "in_list", "unsupported IN/NOT IN type");
    if (rc != TENZZA_EXPR_OK) MapExprEngineStatusToDuckDBException(rc, "tenzza_expr_eval_in_list");
    dst.row_count = dv.row_count; dst.has_nulls = dv.has_nulls != 0u;
    state.RecordVariant("expr.in_list", "expr_in_list"); state.RecordKernelLaunch(1ULL);
    out_col = std::move(dst); return true;
}

bool TryEvalStrftimeOnGpu(ExecRuntimeState &state, const DeviceTable &input, const BoundFunctionExpression &fn,
                          ExprLoweringSite site, DeviceColumn &out_col) {
    if (fn.children.size() != 2u || !fn.children[0] || !fn.children[1] || fn.return_type.id() != LogicalTypeId::VARCHAR) return false;
    CheckNonBinaryCollationInTypeOrThrow(fn.return_type);
    const StringExprEngineApiTable &api = GetStringExprEngineApi();
    if (!api.library_loaded || !api.expr_eval_strftime) return HandleExtendedOpUnsupportedOrThrow(state, "strftime", "tenzza_expr_eval_strftime unavailable");
    auto is_tmp = [](LogicalTypeId t) {
        return t == LogicalTypeId::DATE || t == LogicalTypeId::TIMESTAMP || t == LogicalTypeId::TIMESTAMP_TZ ||
               t == LogicalTypeId::TIME || t == LogicalTypeId::TIMESTAMP_SEC || t == LogicalTypeId::TIMESTAMP_MS || t == LogicalTypeId::TIMESTAMP_NS;
    };
    const LogicalTypeId id0 = fn.children[0]->return_type.id(), id1 = fn.children[1]->return_type.id();
    const Expression *te = nullptr, *fe = nullptr;
    if (is_tmp(id0) && id1 == LogicalTypeId::VARCHAR) { te = fn.children[0].get(); fe = fn.children[1].get(); }
    else if (id0 == LogicalTypeId::VARCHAR && is_tmp(id1)) { fe = fn.children[0].get(); te = fn.children[1].get(); }
    else return false;
    bool fn_null = false; std::string fstr;
    if (!TryExtractConstVarcharOpt(&state.exec_ctx.client, *fe, fn_null, fstr)) {
        DeviceColumn tc = EvaluateExprOnGpu(state, input, *te, site), fc = EvaluateExprOnGpu(state, input, *fe, site);
        return dyn_dispatch::TryEvalDynamicStrftimeOnGpu(state, tc, fc, fn.return_type, out_col) ||
               HandleExtendedOpUnsupportedOrThrow(state, "strftime", "dynamic STRFTIME format string unsupported");
    }
    if (fn_null) {
        out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id);
        state.RecordVariant("expr.strftime", "expr_strftime"); state.RecordKernelLaunch(1ULL); return true;
    }
    std::string ferr;
    if (!ValidateExtendedStrftimeFormat(fstr, ferr)) return HandleExtendedOpUnsupportedOrThrow(state, "strftime", ferr);
    DeviceColumn tc = EvaluateExprOnGpu(state, input, *te, site);
    return dyn_dispatch::TryRunSingleStrftimeOnGpu(state, tc, fstr, fn.return_type, out_col) ||
           HandleExtendedOpUnsupportedOrThrow(state, "strftime", "unsupported STRFTIME format or temporal type");
}

bool TryEvalTryCastVarcharOnGpu(ExecRuntimeState &state, const DeviceColumn &src_col, const LogicalType &target_type, DeviceColumn &out_col) {
    DeviceTable d; d.row_count = src_col.row_count; d.device_id = state.device_id;
    return dyn_dispatch::TryEvalCastOrTryCastVarcharOnGpu(state, d, src_col, target_type, true, out_col);
}

bool TryEvalStringConcatOnGpu(ExecRuntimeState &state, const DeviceTable &input, const BoundFunctionExpression &fn,
                              ExprLoweringSite site, DeviceColumn &out_col) {
    const StringExprEngineApiTable &api = GetStringExprEngineApi();
    if (fn.return_type.id() != LogicalTypeId::VARCHAR || !api.library_loaded || !api.string_concat) return false;
    CheckNonBinaryCollationInTypeOrThrow(fn.return_type);
    const std::string lname = CanonicalFuncName(fn);
    uint8_t mode = 0u, snull = 0u; std::string sep; std::vector<const Expression *> args;
    auto triv = [&](bool null_r) {
        out_col = null_r ? MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id)
                         : MakeConstantColumnOnGpu(Value(""), fn.return_type, input.row_count, state.device_id);
        state.RecordVariant("str.concat", "string_concat"); state.RecordKernelLaunch(1ULL); return true;
    };
    if (lname == "concat") {
        for (size_t i = 0u; i < fn.children.size(); ++i) { if (!fn.children[i]) return false; args.push_back(fn.children[i].get()); }
        if (args.empty()) return triv(false);
    } else if (lname == "||") {
        mode = 1u; FlattenConcatOpTree(fn, args); if (args.empty()) return false;
    } else if (lname == "concat_ws") {
        mode = 2u; bool sn = false;
        if (fn.children.empty() || !fn.children[0] || !TryExtractConstVarcharOpt(&state.exec_ctx.client, *fn.children[0], sn, sep)) return false;
        snull = sn ? 1u : 0u; if (sn) return triv(true);
        for (size_t i = 1u; i < fn.children.size(); ++i) { if (!fn.children[i]) return false; args.push_back(fn.children[i].get()); }
        if (args.empty()) return triv(false);
        if (args.size() > 16u) return false;
    } else return false;
    if (input.row_count == 0ULL) { out_col = AllocateDeviceColumn(fn.return_type, TENZZA_DTYPE_VARCHAR, 0ULL, 0ULL, true, state.device_id); return true; }

    std::vector<VarcharEvalSlot> slots(args.size()); bool any_full = false;
    for (size_t i = 0u; i < args.size(); ++i) {
        EvalVarcharSlotOnGpu(state, input, *args[i], LogicalType::VARCHAR, site, slots[i]);
        if (!slots[i].is_const_null && slots[i].col.row_count == input.row_count) any_full = true;
    }
    if (!any_full && input.row_count > 1ULL) {
        if (slots[0].is_const_null) { slots[0].is_const_null = false; slots[0].col = MakeAllNullColumnOnGpu(LogicalType::VARCHAR, input.row_count, state.device_id); }
        else { bool cn = false; std::string cs; (void)TryExtractConstVarcharOpt(&state.exec_ctx.client, *args[0], cn, cs);
               slots[0].col = MakeConstantColumnOnGpu(Value(cs), LogicalType::VARCHAR, input.row_count, state.device_id); }
    }
    auto mv = [](const VarcharEvalSlot &sl) { return sl.is_const_null ? MakeConstNullVarcharBroadcastView() : sl.col.MakeView(); };
    if (slots.size() <= 16u) {
        std::vector<TenzzaColumnView> vs; vs.reserve(slots.size());
        for (size_t i = 0u; i < slots.size(); ++i) vs.push_back(mv(slots[i]));
        return EvalStringConcatBatchOnGpu(state, api, vs, mode, sep.empty() ? nullptr : sep.data(),
                                          static_cast<uint32_t>(sep.size()), snull, fn.return_type, out_col);
    }
    size_t pos = 0u; DeviceColumn acc; bool have_acc = false;
    while (pos < slots.size()) {
        std::vector<TenzzaColumnView> bv; bv.reserve(16u);
        if (have_acc) bv.push_back(acc.MakeView());
        while (pos < slots.size() && bv.size() < 16u) bv.push_back(mv(slots[pos++]));
        DeviceColumn na;
        if (!EvalStringConcatBatchOnGpu(state, api, bv, mode, nullptr, 0u, 0u, fn.return_type, na)) return false;
        acc = std::move(na); have_acc = true;
    }
    out_col = std::move(acc); return true;
}

bool CanEvalLiteralRegexpReplace(const BoundFunctionExpression &fn) {
    std::string p, r, o; uint8_t m = 0u; bool nr = false;
    return PlanLiteralRegexpReplace(fn, p, r, m, nr) || PlanGeneralRegexpReplace(fn, p, r, o, nr);
}

bool TryEvalStringReplaceOnGpu(ExecRuntimeState &state, const DeviceTable &input, const BoundFunctionExpression &fn,
                               ExprLoweringSite site, DeviceColumn &out_col) {
    uint8_t mode = TENZZA_REPLACE_ALL; bool nr = false; std::string f, t;
    if (CanonicalFuncName(fn) == "regexp_replace") { if (!PlanLiteralRegexpReplace(fn, f, t, mode, nr)) return false; }
    else {
        if (fn.children.size() != 3u || fn.return_type.id() != LogicalTypeId::VARCHAR) return false;
        for (const auto &a : fn.children) {
            if (!a || a->return_type.id() != LogicalTypeId::VARCHAR) return false;
            CheckNonBinaryCollationInTypeOrThrow(a->return_type);
        }
        CheckNonBinaryCollationInTypeOrThrow(fn.return_type);
        bool fn_n = false, tn_n = false;
        if (!TryExtractConstVarcharOpt(&state.exec_ctx.client, *fn.children[1], fn_n, f) ||
            !TryExtractConstVarcharOpt(&state.exec_ctx.client, *fn.children[2], tn_n, t)) {
            return expr_eval_detail::TryEvalDynamicReplaceOnGpu(state, input, fn, site, out_col);
        }
        nr = fn_n || tn_n;
    }
    const StringExprEngineApiTable &api = GetStringExprEngineApi();
    if (!api.library_loaded || !api.string_replace_split) return false;
    if (nr) {
        out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id);
        state.RecordVariant("str.replace", "string_replace"); state.RecordKernelLaunch(1ULL); return true;
    }
    DeviceColumn src = EvaluateExprOnGpu(state, input, *fn.children[0], site);
    if (src.row_count == 0ULL) { out_col = AllocateDeviceColumn(fn.return_type, TENZZA_DTYPE_VARCHAR, 0ULL, 0ULL, true, state.device_id); return true; }
    return RunReplaceSplitWithFlatRetry(state, api, src, mode, f, t, 0LL, fn.return_type, "replace",
                                        "tenzza_string_replace_split:replace", "str.replace", "string_replace", out_col);
}

bool TryEvalSplitPartFuncOnGpu(ExecRuntimeState &state, const DeviceTable &input, const BoundFunctionExpression &fn,
                               ExprLoweringSite site, DeviceColumn &out_col) {
    return fn.children.size() == 3u && fn.children[0] && fn.children[1] && fn.children[2] &&
           fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
           fn.children[1]->return_type.id() == LogicalTypeId::VARCHAR &&
           fn.children[2]->return_type.IsIntegral() && fn.return_type.id() == LogicalTypeId::VARCHAR &&
           EvalSplitPartCoreOnGpu(state, input, *fn.children[0], *fn.children[1], *fn.children[2], fn.return_type, false, site, out_col);
}

bool TryEvalSplitPartCoalesceOnGpu(ExecRuntimeState &state, const DeviceTable &input, const BoundOperatorExpression &op,
                                   ExprLoweringSite site, DeviceColumn &out_col) {
    const Expression *s = nullptr, *d = nullptr, *ix = nullptr;
    return IsSplitPartCoalescePattern(op, &s, &d, &ix) &&
           EvalSplitPartCoreOnGpu(state, input, *s, *d, *ix, op.return_type, true, site, out_col);
}

bool TryEvalStringRegexpOnGpu(ExecRuntimeState &state, const DeviceTable &input, const BoundFunctionExpression &fn,
                              ExprLoweringSite site, DeviceColumn &out_col) {
    const std::string lname = CanonicalFuncName(fn);
    if (fn.children.size() < 2u || !fn.children[0] || !fn.children[1] ||
        fn.children[0]->return_type.id() != LogicalTypeId::VARCHAR || fn.children[1]->return_type.id() != LogicalTypeId::VARCHAR) return false;
    uint8_t om = 0u; TenzzaDType odt = TENZZA_DTYPE_BOOL;
    const Expression *ge = nullptr, *oe = nullptr;
    if (lname == "regexp_matches" || lname == "regexp_full_match") {
        if (fn.children.size() > 3u || fn.return_type.id() != LogicalTypeId::BOOLEAN ||
            (fn.children.size() == 3u && (!fn.children[2] || fn.children[2]->return_type.id() != LogicalTypeId::VARCHAR))) return false;
        om = lname == "regexp_full_match" ? 1u : 0u;
        if (fn.children.size() == 3u) oe = fn.children[2].get();
    } else if (lname == "regexp_extract") {
        if (fn.return_type.id() != LogicalTypeId::VARCHAR || fn.children.size() > 4u) return false;
        if (fn.children.size() >= 3u) { if (!fn.children[2] || !fn.children[2]->return_type.IsIntegral()) return false; ge = fn.children[2].get(); }
        if (fn.children.size() == 4u) { if (!fn.children[3] || fn.children[3]->return_type.id() != LogicalTypeId::VARCHAR) return false; oe = fn.children[3].get(); }
        om = 2u; odt = TENZZA_DTYPE_VARCHAR;
    } else return false;
    CheckNonBinaryCollationInTypeOrThrow(fn.children[0]->return_type);
    CheckNonBinaryCollationInTypeOrThrow(fn.children[1]->return_type);
    CheckNonBinaryCollationInTypeOrThrow(fn.return_type);
    const fused_stage_op::FusedStageExecContext sc(state);
    if (fused_stage_op::ResolveStringExecPolicy(sc).force_regex_nfa && GetStringRegexNfaEvalFn() &&
        TryEvalRegexNfaOnGpu(state, input, fn, site, out_col)) return true;
    const StringExprEngineApiTable &api = GetStringExprEngineApi();
    if (!api.library_loaded || !api.string_regexp) return HandleExtendedOpUnsupportedOrThrow(state, lname.c_str(), "tenzza_string_regexp unavailable");
    bool pn = false, gn = false, on = false; std::string ps, os; int64_t gv = 0LL;
    if (!TryExtractConstVarcharOpt(&state.exec_ctx.client, *fn.children[1], pn, ps)) return HandleExtendedOpUnsupportedOrThrow(state, lname.c_str(), "non-constant regex pattern");
    if (ge && !TryExtractConstInt64Opt(&state.exec_ctx.client, *ge, gn, gv)) return HandleExtendedOpUnsupportedOrThrow(state, lname.c_str(), "non-constant capture group");
    if (oe && !TryExtractConstVarcharOpt(&state.exec_ctx.client, *oe, on, os)) return HandleExtendedOpUnsupportedOrThrow(state, lname.c_str(), "non-constant regex options");
    if (pn || gn || on) {
        out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id);
        state.RecordVariant("str.regexp", "string_regexp"); state.RecordKernelLaunch(1ULL); return true;
    }
    if (gv < 0LL || gv > std::numeric_limits<int32_t>::max()) return HandleExtendedOpUnsupportedOrThrow(state, lname.c_str(), "capture group out of range");
    auto fallbacks = [&]() {
        return (GetStringRegexNfaEvalFn() && TryEvalRegexNfaOnGpu(state, input, fn, site, out_col)) ||
               dyn_dispatch::TryEvalUniRegexFallbackOnGpu(state, input, fn, site, out_col);
    };
    std::string err;
    if (!ValidateExtendedRegexpPatternAndOptions(ps, os, err)) return fallbacks() || HandleExtendedOpUnsupportedOrThrow(state, lname.c_str(), err);
    DeviceColumn src = EvaluateExprOnGpu(state, input, *fn.children[0], site);
    if (src.row_count == 0ULL) { out_col = AllocateDeviceColumn(fn.return_type, odt, 0ULL, 0ULL, true, state.device_id); return true; }
    if (src.IsIndexedStoreRef() || src.IsTransientDict()) EnsureFlatOnGpu(src, state.device_id);
    const TenzzaColumnView sv = src.MakeView(); ScopedRawViewGuard rg(state.device_id);
    const int32_t rc = api.string_regexp(&sv, om, ps.empty() ? nullptr : ps.data(), static_cast<uint32_t>(ps.size()),
                                         os.empty() ? nullptr : os.data(), static_cast<uint32_t>(os.size()),
                                         static_cast<int32_t>(gv), &rg.view, state.device_id);
    if (rc == TENZZA_STRING_ERR_UNSUPPORTED_OP) return fallbacks() || HandleExtendedOpUnsupportedOrThrow(state, lname.c_str(), "regex outside native GPU NFA/PikeVM subset");
    AdoptRawStringResult(state, rc, rg, fn.return_type, odt, "tenzza_string_regexp", "str.regexp", "string_regexp", out_col);
    return true;
}

bool TryEvalVarcharCaseWhenOnGpu(ExecRuntimeState &state, const DeviceTable &input, const BoundCaseExpression &ce,
                                 ExprLoweringSite site, DeviceColumn &out_col) {
    const StringExprEngineApiTable &api = GetStringExprEngineApi();
    if (ce.return_type.id() != LogicalTypeId::VARCHAR || ce.case_checks.empty() || !api.library_loaded || !api.string_case_when) return false;
    CheckNonBinaryCollationInTypeOrThrow(ce.return_type);
    if (input.row_count == 0ULL) { out_col = AllocateDeviceColumn(ce.return_type, TENZZA_DTYPE_VARCHAR, 0ULL, 0ULL, true, state.device_id); return true; }

    const size_t tb = ce.case_checks.size();
    std::vector<DeviceColumn> conds(tb); std::vector<VarcharEvalSlot> thens(tb);
    for (size_t b = 0u; b < tb; ++b) {
        DeviceColumn c = EvaluateExprOnGpu(state, input, *ce.case_checks[b].when_expr, site);
        if (c.dtype != TENZZA_DTYPE_BOOL) c = CastColumnOnGpu(state, c, LogicalType::BOOLEAN);
        if (c.IsStoreRef()) EnsureFlatOnGpu(c, state.device_id);
        conds[b] = std::move(c);
        EvalVarcharSlotOnGpu(state, input, *ce.case_checks[b].then_expr, ce.return_type, site, thens[b]);
    }
    VarcharEvalSlot eslot; bool has_else = false;
    if (ce.else_expr) { EvalVarcharSlotOnGpu(state, input, *ce.else_expr, ce.return_type, site, eslot); has_else = !eslot.is_const_null; }

    DeviceColumn run_else; bool have_re = false;
    for (size_t end = tb; end > 0u;) {
        const size_t st = (end > 256u) ? (end - 256u) : 0u, cnt = end - st;
        std::vector<TenzzaColumnView> cv, tv; cv.reserve(cnt); tv.reserve(cnt);
        for (size_t b = st; b < end; ++b) {
            cv.push_back(conds[b].MakeView());
            tv.push_back(thens[b].is_const_null ? MakeConstNullVarcharBroadcastView() : thens[b].col.MakeView());
        }
        TenzzaColumnView ev; const TenzzaColumnView *ep = nullptr;
        if (have_re) { ev = run_else.MakeView(); ep = &ev; } else if (has_else) { ev = eslot.col.MakeView(); ep = &ev; }
        ScopedRawViewGuard rg(state.device_id);
        const int32_t rc = api.string_case_when(cv.data(), tv.data(), static_cast<uint32_t>(cnt), ep, input.row_count, &rg.view, state.device_id);
        if (rc == TENZZA_STRING_ERR_UNSUPPORTED_OP) return HandleExtendedOpUnsupportedOrThrow(state, "case_when_varchar", "unsupported GPU VARCHAR CASE WHEN");
        AdoptRawStringResult(state, rc, rg, ce.return_type, TENZZA_DTYPE_VARCHAR, "tenzza_string_case_when", "str.case_when", "string_case_when", run_else);
        have_re = true; end = st;
    }
    out_col = std::move(run_else); return true;
}

bool TryRunFusedChainDescOnGpu(ExecRuntimeState &state, const DeviceColumn &src_col, const TenzzaFusedStringChainDesc &desc,
                               const LogicalType &out_ltype, TenzzaDType out_dtype, const char *vtag, DeviceColumn &out_col) {
    TenzzaStringFusedChainFn cfn = GetStringFusedChainFn();
    if (!cfn) return false;
    if (src_col.row_count == 0ULL) { out_col = AllocateDeviceColumn(out_ltype, out_dtype, 0ULL, 0ULL, true, state.device_id); return true; }
    DeviceColumn fh; const TenzzaColumnView sv = FlattenIfIndexedOrDict(src_col, fh, state.device_id)->MakeView();
    ScopedRawViewGuard rg(state.device_id);
    const int32_t rc = cfn(&sv, &desc, &rg.view, state.device_id);
    if (rc == TENZZA_STRING_ERR_UNSUPPORTED_OP) return false;
    AdoptRawStringResult(state, rc, rg, out_ltype, out_dtype, "tenzza_string_fused_chain", vtag ? vtag : "str.fused_chain", "string_fused_chain", out_col);
    return true;
}

bool TryRunGeneralRegexpReplaceSliceOnGpu(ExecRuntimeState &state, const DeviceColumn &src, const std::string &pat,
                                          const std::string &rew, const std::string &opts, uint64_t roff, uint64_t rcnt,
                                          const LogicalType &out_lt, DeviceColumn &out_col) {
    return RunRegexpReplaceRawOnGpu(state, src, pat, rew, opts, roff, rcnt, false, false, out_lt, out_col);
}

bool TryEvalGeneralRegexpReplaceOnGpu(ExecRuntimeState &state, const DeviceTable &input, const BoundFunctionExpression &fn,
                                      ExprLoweringSite site, DeviceColumn &out_col) {
    std::string p, r, o, err; bool nr = false;
    if (!ExtractRegexpReplaceConstArgs(&state.exec_ctx.client, fn, true, p, r, o, nr) || !GetStringRegexpReplaceFn()) return false;
    if (nr) {
        out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id);
        state.RecordVariant("str.regexp_replace", "string_regexp_replace"); state.RecordKernelLaunch(1ULL); return true;
    }
    if (!ValidateGeneralRegexpReplace(p, r, o, err)) return false;
    DeviceColumn src = EvaluateExprOnGpu(state, input, *fn.children[0], site);
    return TryRunGeneralRegexpReplaceSliceOnGpu(state, src, p, r, o, 0ULL, 0ULL, fn.return_type, out_col) ||
           dyn_dispatch::TryRunUniRegexOnGpu(state, input, 3u, 0u, 0u, p, o, r, src, nullptr, fn.return_type, TENZZA_DTYPE_VARCHAR, "str.regex_unicode", out_col);
}

bool TryEvalFusedStringChainOnGpu(ExecRuntimeState &state, const DeviceTable &input, const BoundFunctionExpression &fn,
                                  ExprLoweringSite site, DeviceColumn &out_col) {
    const fused_stage_op::FusedStageExecContext sc(state);
    fused_chain_detail::MatchedFusedChainSpec spec;
    if (!fused_stage_op::ResolveStringExecPolicy(sc).allow_fused_string_chain ||
        !fused_chain_detail::MatchFusedStringChain(&state.exec_ctx.client, fn, spec) || !spec.base_src ||
        (spec.is_regexp_replace_len ? !GetStringRegexpReplaceFn() : !GetStringFusedChainFn())) return false;
    if (spec.const_null_result) {
        out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id);
        state.RecordVariant(spec.is_regexp_replace_len ? "str.fused_regexp_replace_len" : "str.fused_chain",
                            spec.is_regexp_replace_len ? "string_regexp_replace" : "string_fused_chain");
        state.RecordKernelLaunch(1ULL); return true;
    }
    DeviceColumn src = EvaluateExprOnGpu(state, input, *spec.base_src, site);
    if (spec.require_non_null_src && src.has_nulls) return false;
    return spec.is_regexp_replace_len
               ? RunRegexpReplaceRawOnGpu(state, src, spec.arg0_store, spec.arg1_store, spec.rx_opts_store, 0ULL, 0ULL, true, spec.rx_is_bytes, fn.return_type, out_col)
               : TryRunFusedChainDescOnGpu(state, src, spec.desc, fn.return_type, spec.out_dtype, "str.fused_chain", out_col);
}

bool TryEvalFusedStringComparisonOnGpu(ExecRuntimeState &state, const DeviceTable &input, const BoundComparisonExpression &cmp,
                                       ExprLoweringSite site, DeviceColumn &out_col) {
    const fused_stage_op::FusedStageExecContext sc(state);
    fused_chain_detail::MatchedFusedChainSpec spec;
    if (!fused_stage_op::ResolveStringExecPolicy(sc).allow_fused_string_chain || !GetStringFusedChainFn() ||
        !fused_chain_detail::MatchFusedStringComparison(&state.exec_ctx.client, cmp, spec) || !spec.base_src) return false;
    if (spec.const_null_result) {
        out_col = MakeAllNullColumnOnGpu(LogicalType::BOOLEAN, input.row_count, state.device_id);
        state.RecordVariant("str.fused_chain", "string_fused_chain"); state.RecordKernelLaunch(1ULL); return true;
    }
    return TryRunFusedChainDescOnGpu(state, EvaluateExprOnGpu(state, input, *spec.base_src, site),
                                     spec.desc, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL, "str.fused_chain", out_col);
}

bool IsZeroIntermediateFusedVarcharExpr(const Expression &expr) {
    fused_chain_detail::MatchedFusedChainSpec spec;
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_COMPARISON) {
        return fused_chain_detail::MatchFusedStringComparison(nullptr, expr.Cast<BoundComparisonExpression>(), spec) &&
               spec.base_src && !ExprHasComputedVarcharTransform(*spec.base_src, true);
    }
    return expr.GetExpressionClass() == ExpressionClass::BOUND_FUNCTION &&
           fused_chain_detail::MatchFusedStringChain(nullptr, expr.Cast<BoundFunctionExpression>(), spec) &&
           spec.base_src && !ExprHasComputedVarcharTransform(*spec.base_src, true) &&
           (spec.is_regexp_replace_len || spec.out_dtype != TENZZA_DTYPE_VARCHAR ||
            spec.desc.chain_kind == TENZZA_STR_CHAIN_LEFT_TRIM_WS || spec.desc.chain_kind == TENZZA_STR_CHAIN_LEFT_TRIM_CHARS);
}

bool CanEvalFusedStringChainOnStoreRef(const DeviceTable &base_table, const BoundFunctionExpression &fn, size_t &src_col_idx_out) {
    fused_chain_detail::MatchedFusedChainSpec spec;
    return fused_chain_detail::MatchFusedStringChain(nullptr, fn, spec) && spec.base_src &&
           (spec.is_regexp_replace_len ? (GetStringRegexpReplaceFn() != nullptr) : (GetStringFusedChainFn() != nullptr)) &&
           fused_stage_op::ResolveDirectStoreRefVarcharCol(base_table, *spec.base_src, src_col_idx_out);
}

bool TryEvalFusedStringChainSliceOnGpu(ExecRuntimeState &state, const DeviceTable &base_table, const BoundFunctionExpression &fn,
                                       uint64_t row_offset, uint64_t row_count, DeviceColumn &out_col) {
    fused_chain_detail::MatchedFusedChainSpec spec; size_t sci = 0u;
    if (!fused_chain_detail::MatchFusedStringChain(&state.exec_ctx.client, fn, spec) || !spec.base_src ||
        !fused_stage_op::ResolveDirectStoreRefVarcharCol(base_table, *spec.base_src, sci) ||
        (spec.is_regexp_replace_len ? !GetStringRegexpReplaceFn() : !GetStringFusedChainFn())) return false;
    if (spec.const_null_result) { out_col = MakeAllNullColumnOnGpu(fn.return_type, row_count, state.device_id); return true; }
    if (spec.is_regexp_replace_len) {
        return RunRegexpReplaceRawOnGpu(state, base_table.columns[sci], spec.arg0_store, spec.arg1_store, spec.rx_opts_store,
                                        row_offset, row_count, true, spec.rx_is_bytes, fn.return_type, out_col);
    }
    if (spec.require_non_null_src && base_table.columns[sci].has_nulls) return false;
    spec.desc.slice_row_offset = row_offset; spec.desc.slice_row_count = row_count;
    return TryRunFusedChainDescOnGpu(state, base_table.columns[sci], spec.desc, fn.return_type, spec.out_dtype, "str.slice_stream", out_col);
}

} // namespace tenzza
} // namespace duckdb
