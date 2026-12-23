// SPDX-License-Identifier: Apache-2.0
// Extended Zero-Host-Scalar GPU Executor Dispatchers:
//   - Active filter bitmask TLS propagation for CastColumnOnGpu fallbacks
//   - UTF-8 codepoint-aware Unicode regex fallback + regexp_extract_all / string_split_regex fusions
//   - Bracket string slicing (array_slice/list_slice) & indexing (array_extract/list_extract)
//   - Expanded string_split (list_position, list_first/last, list_aggr) & parse_path list fusions
//   - regexp_escape, to_base, sha1, unbin/from_binary, hamming/jaccard/jaro/jaro_winkler
//   - age, make_time, make_timestamp_ns, make_timestamptz, to_* interval, DATE/TS +/- INTERVAL_col
//   - EXTRACT / DATE_PART & DATE_DIFF / DATE_SUB on TIME / TIMESTAMP_S|MS|NS / TIMESTAMPTZ
//   - Extended GPU casts (INTERVAL->VARCHAR, VARCHAR->TIME/UUID/BLOB/UHUGEINT/TS_S|MS|NS, UHUGEINT)
//   - DECIMAL % DECIMAL, HUGEINT // & %, __internal_compress_string_hugeint
// Note: edit distance (levenshtein) is intentionally NOT implemented on GPU (CPU sentinel).
// Strict -std=c++11 compliant.
#pragma once

#include "executor/expr_eval_r7_math_fmt.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace duckdb {
namespace tenzza {
namespace r8_ops {

using namespace expr_eval_detail;

// ---------------------------------------------------------------------------
// 0. Thread-Local Active Filter Bitmask Propagation for CastColumnOnGpu
// ---------------------------------------------------------------------------

inline const DeviceTable *&ActiveFilterMaskTableTls() {
    static thread_local const DeviceTable *tls_mask_table = nullptr;
    return tls_mask_table;
}

class ScopedActiveFilterMaskGuard {
public:
    explicit ScopedActiveFilterMaskGuard(const DeviceTable &tbl)
        : prev_(ActiveFilterMaskTableTls()), active_(false) {
        if (tbl.has_filter_bitmask && !tbl.filter_bitmask.Empty()) {
            ActiveFilterMaskTableTls() = &tbl;
            active_ = true;
        }
    }
    ~ScopedActiveFilterMaskGuard() {
        if (active_) {
            ActiveFilterMaskTableTls() = prev_;
        }
    }

private:
    const DeviceTable *prev_;
    bool active_;
    ScopedActiveFilterMaskGuard(const ScopedActiveFilterMaskGuard &);
    ScopedActiveFilterMaskGuard &operator=(const ScopedActiveFilterMaskGuard &);
};

inline const DeviceTable *GetActiveFilterMaskTable() {
    return ActiveFilterMaskTableTls();
}

// ---------------------------------------------------------------------------
// 1. Helpers: Empty-List Bound Check, Path Sep Parser, First/Last Matcher, Unicode Regex Runner
// ---------------------------------------------------------------------------

inline bool IsDynamicIntArgTypeR8(const LogicalType &t) {
    switch (t.id()) {
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::UTINYINT:
    case LogicalTypeId::USMALLINT:
    case LogicalTypeId::UINTEGER:
    case LogicalTypeId::UBIGINT:
        return true;
    default:
        return false;
    }
}

inline bool IsEmptyListSliceBoundR8(const Expression &expr) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) return false;
    const Value &v = expr.Cast<BoundConstantExpression>().value;
    if (v.IsNull()) return false;
    if (v.type().id() == LogicalTypeId::LIST) {
        return ListValue::GetChildren(v).empty();
    }
    return false;
}

inline bool TryParsePathSepKindR8(ClientContext &client, const Expression &sep_expr,
                                  uint32_t &sep_kind_out) {
    if (sep_expr.return_type.id() == LogicalTypeId::SQLNULL) {
        sep_kind_out = 0u;
        return true;
    }
    bool sn = false;
    std::string sep;
    if (!r7_ops::TryExtractConstVarcharR7(client, sep_expr, sn, sep)) return false;
    if (sn) {
        sep_kind_out = 0u;
        return true;
    }
    if (sep == "system" || sep == "forward_slash") sep_kind_out = 1u;
    else if (sep == "backslash") sep_kind_out = 2u;
    else sep_kind_out = 0u;
    return true;
}

inline bool MatchListFirstOrLastExprR8(const BoundFunctionExpression &fn, const std::string &lname,
                                       const Expression *&list_arg_out, bool &is_last_out) {
    if ((lname == "list_first" || lname == "list_last") && fn.children.size() == 1u &&
        fn.children[0] && fn.return_type.id() == LogicalTypeId::VARCHAR) {
        list_arg_out = fn.children[0].get();
        is_last_out = (lname == "list_last");
        return true;
    }
    if ((lname == "list_aggr" || lname == "list_aggregate" || lname == "array_aggr" ||
         lname == "array_aggregate") &&
        fn.children.size() == 2u && fn.children[0] && fn.children[1] &&
        fn.return_type.id() == LogicalTypeId::VARCHAR &&
        fn.children[1]->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
        const Value &v = fn.children[1]->Cast<BoundConstantExpression>().value;
        if (!v.IsNull() && v.type().id() == LogicalTypeId::VARCHAR) {
            const std::string ag = StringUtil::Lower(StringValue::Get(v));
            if (ag == "first" || ag == "last") {
                list_arg_out = fn.children[0].get();
                is_last_out = (ag == "last");
                return true;
            }
        }
    }
    return false;
}

inline bool TryRunUniRegexOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                uint8_t op_mode, uint8_t sub_op, uint8_t group_idx,
                                const std::string &pat, const std::string &opts,
                                const std::string &rew, const DeviceColumn &src_col,
                                const DeviceColumn *idx_col_or_null, const LogicalType &out_ltype,
                                TenzzaDType out_dtype, const char *variant_tag,
                                DeviceColumn &out_col) {
    if (pat.size() > 65535u || rew.size() > 256u || opts.size() > 255u || group_idx >= 10u) {
        return false;
    }
    std::string payload;
    payload.reserve(8u + pat.size() + opts.size() + rew.size());
    payload.push_back(static_cast<char>(op_mode));
    payload.push_back(static_cast<char>(sub_op));
    payload.push_back(static_cast<char>(group_idx));
    payload.push_back(static_cast<char>(opts.size()));
    payload.push_back(static_cast<char>(pat.size() & 0xFFu));
    payload.push_back(static_cast<char>((pat.size() >> 8u) & 0xFFu));
    payload.push_back(static_cast<char>(rew.size() & 0xFFu));
    payload.push_back(static_cast<char>((rew.size() >> 8u) & 0xFFu));
    payload.append(pat);
    payload.append(opts);
    payload.append(rew);

    std::vector<const DeviceColumn *> args;
    args.push_back(&src_col);
    if (idx_col_or_null != nullptr) args.push_back(idx_col_or_null);
    return r7_ops::TryRunR7DynOpOnGpu(state, input,
                                      static_cast<uint8_t>(TENZZA_STR_DYN_REGEXP_UNICODE), args,
                                      payload.data(), static_cast<uint32_t>(payload.size()),
                                      out_ltype, out_dtype, variant_tag, out_col);
}

// Unicode regex fallback for regexp_matches / regexp_full_match / regexp_extract / regexp_replace
// when the ASCII NFA does not cover UTF-8 character classes (e.g. Cyrillic ranges [а-яА-Я]).
inline bool TryEvalUniRegexFallbackOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                         const BoundFunctionExpression &fn,
                                         ExprLoweringSite site, DeviceColumn &out_col) {
    const std::string lname = CanonicalizeDuckDbFuncName(fn.function.name);
    uint8_t op_mode = 0u;
    TenzzaDType out_dt = TENZZA_DTYPE_BOOL;
    std::string pat, opts, rew;
    bool any_null = false;
    int64_t group_val = 0LL;

    if (lname == "regexp_matches" || lname == "regexp_full_match") {
        if ((fn.children.size() != 2u && fn.children.size() != 3u) || !fn.children[0] ||
            !fn.children[1] || fn.children[0]->return_type.id() != LogicalTypeId::VARCHAR ||
            fn.children[1]->return_type.id() != LogicalTypeId::VARCHAR ||
            fn.return_type.id() != LogicalTypeId::BOOLEAN) {
            return false;
        }
        bool pn = false, on = false;
        if (!r7_ops::TryExtractConstVarcharR7(state.exec_ctx.client, *fn.children[1], pn, pat)) {
            return false;
        }
        any_null = pn;
        if (fn.children.size() == 3u) {
            if (!fn.children[2] || fn.children[2]->return_type.id() != LogicalTypeId::VARCHAR ||
                !r7_ops::TryExtractConstVarcharR7(state.exec_ctx.client, *fn.children[2], on, opts)) {
                return false;
            }
            any_null = any_null || on;
        }
        op_mode = (lname == "regexp_full_match") ? 1u : 0u;
        out_dt = TENZZA_DTYPE_BOOL;
    } else if (lname == "regexp_extract") {
        if (fn.return_type.id() != LogicalTypeId::VARCHAR || fn.children.size() < 2u ||
            fn.children.size() > 4u || !fn.children[0] || !fn.children[1] ||
            fn.children[0]->return_type.id() != LogicalTypeId::VARCHAR ||
            fn.children[1]->return_type.id() != LogicalTypeId::VARCHAR) {
            return false;
        }
        bool pn = false, gn = false, on = false;
        if (!r7_ops::TryExtractConstVarcharR7(state.exec_ctx.client, *fn.children[1], pn, pat)) {
            return false;
        }
        any_null = pn;
        if (fn.children.size() >= 3u) {
            if (!fn.children[2] || !fn.children[2]->return_type.IsIntegral() ||
                !TryExtractConstInt64Value(*fn.children[2], gn, group_val)) {
                return false;
            }
            any_null = any_null || gn;
        }
        if (fn.children.size() == 4u) {
            if (!fn.children[3] || fn.children[3]->return_type.id() != LogicalTypeId::VARCHAR ||
                !r7_ops::TryExtractConstVarcharR7(state.exec_ctx.client, *fn.children[3], on, opts)) {
                return false;
            }
            any_null = any_null || on;
        }
        if (!any_null && (group_val < 0LL || group_val > 9LL)) return false;
        op_mode = 2u;
        out_dt = TENZZA_DTYPE_VARCHAR;
    } else if (lname == "regexp_replace") {
        if (fn.return_type.id() != LogicalTypeId::VARCHAR ||
            (fn.children.size() != 3u && fn.children.size() != 4u) || !fn.children[0] ||
            !fn.children[1] || !fn.children[2] ||
            fn.children[0]->return_type.id() != LogicalTypeId::VARCHAR ||
            fn.children[1]->return_type.id() != LogicalTypeId::VARCHAR ||
            fn.children[2]->return_type.id() != LogicalTypeId::VARCHAR) {
            return false;
        }
        bool pn = false, rn = false, on = false;
        if (!r7_ops::TryExtractConstVarcharR7(state.exec_ctx.client, *fn.children[1], pn, pat) ||
            !r7_ops::TryExtractConstVarcharR7(state.exec_ctx.client, *fn.children[2], rn, rew)) {
            return false;
        }
        any_null = pn || rn;
        if (fn.children.size() == 4u) {
            if (!fn.children[3] || fn.children[3]->return_type.id() != LogicalTypeId::VARCHAR ||
                !r7_ops::TryExtractConstVarcharR7(state.exec_ctx.client, *fn.children[3], on, opts)) {
                return false;
            }
            any_null = any_null || on;
        }
        op_mode = 3u;
        out_dt = TENZZA_DTYPE_VARCHAR;
    } else {
        return false;
    }

    CheckNonBinaryCollationInTypeOrThrow(fn.children[0]->return_type);
    if (out_dt == TENZZA_DTYPE_VARCHAR) CheckNonBinaryCollationInTypeOrThrow(fn.return_type);
    if (any_null) {
        out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id);
        return true;
    }
    DeviceColumn src = EvaluateExprOnGpu(state, input, *fn.children[0], site);
    return TryRunUniRegexOnGpu(state, input, op_mode, 0u, static_cast<uint8_t>(group_val), pat,
                               opts, rew, src, nullptr, fn.return_type, out_dt,
                               "str.regex_unicode", out_col);
}

// ---------------------------------------------------------------------------
// 2. Bracket String Slice/Extract + Expanded Split/Regex/ParsePath Fusions
// ---------------------------------------------------------------------------

inline bool TryEvalStringSliceAndListFusionsOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                                  const BoundFunctionExpression &fn,
                                                  const std::string &lname, ExprLoweringSite site,
                                                  DeviceColumn &out_col) {
    // 2a. array_slice / list_slice on VARCHAR: s[begin:end] (3 args; step is unsupported in DuckDB)
    if ((lname == "array_slice" || lname == "list_slice") && fn.children.size() == 3u &&
        fn.children[0] && fn.children[1] && fn.children[2] &&
        fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
        fn.return_type.id() == LogicalTypeId::VARCHAR) {
        CheckNonBinaryCollationInTypeOrThrow(fn.children[0]->return_type);
        CheckNonBinaryCollationInTypeOrThrow(fn.return_type);
        const bool beg_empty = IsEmptyListSliceBoundR8(*fn.children[1]);
        const bool end_empty = IsEmptyListSliceBoundR8(*fn.children[2]);
        if (!beg_empty && fn.children[1]->return_type.id() == LogicalTypeId::SQLNULL) {
            out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id);
            return true;
        }
        if (!end_empty && fn.children[2]->return_type.id() == LogicalTypeId::SQLNULL) {
            out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id);
            return true;
        }
        if ((!beg_empty && !IsDynamicIntArgTypeR8(fn.children[1]->return_type)) ||
            (!end_empty && !IsDynamicIntArgTypeR8(fn.children[2]->return_type))) {
            return false;
        }
        DeviceColumn src = EvaluateExprOnGpu(state, input, *fn.children[0], site);
        DeviceColumn beg_col = beg_empty
                                   ? MakeConstantColumnOnGpu(Value::BIGINT(1LL), LogicalType::BIGINT,
                                                             1ULL, state.device_id)
                                   : EvaluateExprOnGpu(state, input, *fn.children[1], site);
        DeviceColumn end_col = end_empty
                                   ? MakeConstantColumnOnGpu(Value::BIGINT(0LL), LogicalType::BIGINT,
                                                             1ULL, state.device_id)
                                   : EvaluateExprOnGpu(state, input, *fn.children[2], site);
        std::vector<const DeviceColumn *> args;
        args.push_back(&src);
        args.push_back(&beg_col);
        args.push_back(&end_col);
        const uint32_t mask = (beg_empty ? 1u : 0u) | (end_empty ? 2u : 0u);
        return r7_ops::TryRunR7DynOpOnGpu(state, input,
                                          static_cast<uint8_t>(TENZZA_STR_DYN_ARRAY_SLICE_STR),
                                          args, nullptr, mask, fn.return_type,
                                          TENZZA_DTYPE_VARCHAR, "str.array_slice", out_col);
    }

    // 2b. array_extract / list_extract on VARCHAR: s[idx]
    if ((lname == "array_extract" || lname == "list_extract") && fn.children.size() == 2u &&
        fn.children[0] && fn.children[1] &&
        fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
        fn.return_type.id() == LogicalTypeId::VARCHAR) {
        CheckNonBinaryCollationInTypeOrThrow(fn.children[0]->return_type);
        CheckNonBinaryCollationInTypeOrThrow(fn.return_type);
        if (fn.children[1]->return_type.id() == LogicalTypeId::SQLNULL) {
            out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id);
            return true;
        }
        if (!IsDynamicIntArgTypeR8(fn.children[1]->return_type)) return false;
        DeviceColumn src = EvaluateExprOnGpu(state, input, *fn.children[0], site);
        DeviceColumn idx_col = EvaluateExprOnGpu(state, input, *fn.children[1], site);
        std::vector<const DeviceColumn *> args;
        args.push_back(&src);
        args.push_back(&idx_col);
        return r7_ops::TryRunR7DynOpOnGpu(state, input,
                                          static_cast<uint8_t>(TENZZA_STR_DYN_ARRAY_EXTRACT_STR),
                                          args, nullptr, 0u, fn.return_type, TENZZA_DTYPE_VARCHAR,
                                          "str.array_extract", out_col);
    }

    // 2c. list_position / array_position / list_indexof / array_indexof(string_split(s, d), needle)
    if ((lname == "list_position" || lname == "array_position" || lname == "list_indexof" ||
         lname == "array_indexof") &&
        fn.children.size() == 2u && fn.children[0] && fn.children[1] &&
        fn.return_type.IsIntegral()) {
        const Expression *sp_src = nullptr;
        const Expression *sp_delim = nullptr;
        if (r7_ops::MatchStringSplitExprR7(*fn.children[0], sp_src, sp_delim)) {
            if (fn.children[1]->return_type.id() == LogicalTypeId::SQLNULL) {
                out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id);
                return true;
            }
            if (fn.children[1]->return_type.id() != LogicalTypeId::VARCHAR) return false;
            CheckNonBinaryCollationInTypeOrThrow(fn.children[1]->return_type);
            DeviceColumn src = EvaluateExprOnGpu(state, input, *sp_src, site);
            DeviceColumn delim = EvaluateExprOnGpu(state, input, *sp_delim, site);
            DeviceColumn needle = EvaluateExprOnGpu(state, input, *fn.children[1], site);
            std::vector<const DeviceColumn *> args;
            args.push_back(&src);
            args.push_back(&delim);
            args.push_back(&needle);
            DeviceColumn res;
            if (!r7_ops::TryRunR7DynOpOnGpu(state, input,
                                            static_cast<uint8_t>(TENZZA_STR_DYN_SPLIT_POSITION),
                                            args, nullptr, 0u, LogicalType::BIGINT,
                                            TENZZA_DTYPE_I64, "str.split_position", res)) {
                return false;
            }
            out_col = (res.logical_type == fn.return_type)
                          ? std::move(res)
                          : CastColumnOnGpu(state, res, fn.return_type);
            return true;
        }
    }

    // 2d. list_first / list_last / list_aggr(x, 'first'|'last') over string_split
    {
        const Expression *list_arg = nullptr;
        bool is_last = false;
        if (MatchListFirstOrLastExprR8(fn, lname, list_arg, is_last) && list_arg != nullptr) {
            const Expression *sp_src = nullptr;
            const Expression *sp_delim = nullptr;
            if (r7_ops::MatchStringSplitExprR7(*list_arg, sp_src, sp_delim)) {
                CheckNonBinaryCollationInTypeOrThrow(fn.return_type);
                DeviceColumn src = EvaluateExprOnGpu(state, input, *sp_src, site);
                DeviceColumn delim = EvaluateExprOnGpu(state, input, *sp_delim, site);
                DeviceColumn idx_c = MakeConstantColumnOnGpu(
                    Value::BIGINT(is_last ? -1LL : 1LL), LogicalType::BIGINT, 1ULL,
                    state.device_id);
                std::vector<const DeviceColumn *> args;
                args.push_back(&src);
                args.push_back(&delim);
                args.push_back(&idx_c);
                return r7_ops::TryRunR7DynOpOnGpu(state, input,
                                                  static_cast<uint8_t>(TENZZA_STR_DYN_SPLIT_EXTRACT),
                                                  args, nullptr, 0u, fn.return_type,
                                                  TENZZA_DTYPE_VARCHAR, "str.split_first_last",
                                                  out_col);
            }
        }
    }

    // 2e. Fusions over regexp_extract_all / string_split_regex / regexp_split_to_array / parse_path
    const Expression *producer_expr = nullptr;
    const Expression *extract_idx_expr = nullptr;
    uint8_t consumer_kind = 0u; // 1=len, 2=extract(idx), 3=first, 4=last
    if ((lname == "length" || lname == "array_length" || lname == "list_count") &&
        (fn.children.size() == 1u || fn.children.size() == 2u) && fn.children[0] &&
        fn.return_type.IsIntegral()) {
        bool dim_ok = true;
        if (fn.children.size() == 2u) {
            bool dn = false;
            int64_t dv = 0LL;
            if (!fn.children[1] || !TryExtractConstInt64Value(*fn.children[1], dn, dv) || dn ||
                dv != 1LL) {
                dim_ok = false;
            }
        }
        if (dim_ok) {
            producer_expr = fn.children[0].get();
            consumer_kind = 1u;
        }
    } else if ((lname == "array_extract" || lname == "list_extract") &&
               fn.children.size() == 2u && fn.children[0] && fn.children[1] &&
               fn.return_type.id() == LogicalTypeId::VARCHAR &&
               IsDynamicIntArgTypeR8(fn.children[1]->return_type)) {
        producer_expr = fn.children[0].get();
        extract_idx_expr = fn.children[1].get();
        consumer_kind = 2u;
    } else {
        const Expression *larg = nullptr;
        bool is_last = false;
        if (MatchListFirstOrLastExprR8(fn, lname, larg, is_last)) {
            producer_expr = larg;
            consumer_kind = is_last ? 4u : 3u;
        }
    }

    if (consumer_kind != 0u && producer_expr != nullptr &&
        producer_expr->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
        const BoundFunctionExpression &prod = producer_expr->Cast<BoundFunctionExpression>();
        const std::string pn = CanonicalizeDuckDbFuncName(prod.function.name);

        // parse_path(s[, sep])
        if (pn == "parse_path" && (prod.children.size() == 1u || prod.children.size() == 2u) &&
            prod.children[0] && prod.children[0]->return_type.id() == LogicalTypeId::VARCHAR) {
            CheckNonBinaryCollationInTypeOrThrow(prod.children[0]->return_type);
            uint32_t sep_k = 0u;
            if (prod.children.size() == 2u) {
                if (!prod.children[1] ||
                    !TryParsePathSepKindR8(state.exec_ctx.client, *prod.children[1], sep_k)) {
                    return false;
                }
            }
            DeviceColumn src = EvaluateExprOnGpu(state, input, *prod.children[0], site);
            std::vector<const DeviceColumn *> args(1u, &src);
            DeviceColumn idx_holder;
            if (consumer_kind == 2u) {
                idx_holder = EvaluateExprOnGpu(state, input, *extract_idx_expr, site);
                args.push_back(&idx_holder);
            }
            const uint32_t op_k = static_cast<uint32_t>(consumer_kind - 1u); // 0=len,1=ext,2=first,3=last
            const uint32_t submode = op_k | (sep_k << 2u);
            if (consumer_kind == 1u) {
                DeviceColumn res;
                if (!r7_ops::TryRunR7DynOpOnGpu(
                        state, input, static_cast<uint8_t>(TENZZA_STR_DYN_PARSE_PATH_LIST_OP), args,
                        nullptr, submode, LogicalType::BIGINT, TENZZA_DTYPE_I64,
                        "str.parse_path_len", res)) {
                    return false;
                }
                out_col = (res.logical_type == fn.return_type)
                              ? std::move(res)
                              : CastColumnOnGpu(state, res, fn.return_type);
                return true;
            }
            CheckNonBinaryCollationInTypeOrThrow(fn.return_type);
            return r7_ops::TryRunR7DynOpOnGpu(
                state, input, static_cast<uint8_t>(TENZZA_STR_DYN_PARSE_PATH_LIST_OP), args,
                nullptr, submode, fn.return_type, TENZZA_DTYPE_VARCHAR, "str.parse_path_extract",
                out_col);
        }

        // regexp_extract_all / string_split_regex / regexp_split_to_array
        const bool is_ext_all = (pn == "regexp_extract_all");
        const bool is_sp_re = (pn == "string_split_regex" || pn == "str_split_regex" ||
                               pn == "regexp_split_to_array");
        if ((is_ext_all || is_sp_re) && prod.children.size() >= 2u && prod.children[0] &&
            prod.children[1] && prod.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
            prod.children[1]->return_type.id() == LogicalTypeId::VARCHAR) {
            CheckNonBinaryCollationInTypeOrThrow(prod.children[0]->return_type);
            bool pat_null = false, g_null = false, opt_null = false;
            std::string pat, opts;
            int64_t grp = 0LL;
            if (!r7_ops::TryExtractConstVarcharR7(state.exec_ctx.client, *prod.children[1],
                                                  pat_null, pat)) {
                return false;
            }
            if (is_ext_all) {
                if (prod.children.size() > 4u) return false;
                if (prod.children.size() >= 3u) {
                    if (!prod.children[2] || !prod.children[2]->return_type.IsIntegral() ||
                        !TryExtractConstInt64Value(*prod.children[2], g_null, grp)) {
                        return false;
                    }
                }
                if (prod.children.size() == 4u) {
                    if (!prod.children[3] ||
                        prod.children[3]->return_type.id() != LogicalTypeId::VARCHAR ||
                        !r7_ops::TryExtractConstVarcharR7(state.exec_ctx.client, *prod.children[3],
                                                          opt_null, opts)) {
                        return false;
                    }
                }
                if (!g_null && (grp < 0LL || grp > 9LL)) return false;
            } else {
                if (prod.children.size() > 3u) return false;
                if (prod.children.size() == 3u) {
                    if (!prod.children[2] ||
                        prod.children[2]->return_type.id() != LogicalTypeId::VARCHAR ||
                        !r7_ops::TryExtractConstVarcharR7(state.exec_ctx.client, *prod.children[2],
                                                          opt_null, opts)) {
                        return false;
                    }
                }
            }
            if (pat_null || g_null || opt_null) {
                out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id);
                return true;
            }
            DeviceColumn src = EvaluateExprOnGpu(state, input, *prod.children[0], site);
            if (consumer_kind == 1u) {
                const uint8_t umode = is_ext_all ? 4u : 6u;
                DeviceColumn res;
                if (!TryRunUniRegexOnGpu(state, input, umode, 0u, static_cast<uint8_t>(grp), pat,
                                         opts, std::string(), src, nullptr, LogicalType::BIGINT,
                                         TENZZA_DTYPE_I64, "str.regex_list_len", res)) {
                    return false;
                }
                out_col = (res.logical_type == fn.return_type)
                              ? std::move(res)
                              : CastColumnOnGpu(state, res, fn.return_type);
                return true;
            }
            CheckNonBinaryCollationInTypeOrThrow(fn.return_type);
            const uint8_t umode = is_ext_all ? 5u : 7u;
            const uint8_t sub_op = static_cast<uint8_t>(consumer_kind - 2u); // 0=idx, 1=first, 2=last
            DeviceColumn idx_holder;
            const DeviceColumn *idx_ptr = nullptr;
            if (consumer_kind == 2u) {
                idx_holder = EvaluateExprOnGpu(state, input, *extract_idx_expr, site);
                idx_ptr = &idx_holder;
            }
            return TryRunUniRegexOnGpu(state, input, umode, sub_op, static_cast<uint8_t>(grp), pat,
                                       opts, std::string(), src, idx_ptr, fn.return_type,
                                       TENZZA_DTYPE_VARCHAR, "str.regex_list_extract", out_col);
        }
    }

    return false;
}

// ---------------------------------------------------------------------------
// 3. REGEXP_ESCAPE, TO_BASE, SHA1, UNBIN, HAMMING/JACCARD/JARO/JARO_WINKLER
// ---------------------------------------------------------------------------

inline bool TryEvalEncodeAndSimilarityOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                            const BoundFunctionExpression &fn,
                                            const std::string &lname, ExprLoweringSite site,
                                            DeviceColumn &out_col) {
    // regexp_escape(VARCHAR) -> VARCHAR
    if (lname == "regexp_escape" && fn.children.size() == 1u && fn.children[0] &&
        fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
        fn.return_type.id() == LogicalTypeId::VARCHAR) {
        CheckNonBinaryCollationInTypeOrThrow(fn.children[0]->return_type);
        CheckNonBinaryCollationInTypeOrThrow(fn.return_type);
        DeviceColumn src = EvaluateExprOnGpu(state, input, *fn.children[0], site);
        std::vector<const DeviceColumn *> args(1u, &src);
        return r7_ops::TryRunR7DynOpOnGpu(state, input,
                                          static_cast<uint8_t>(TENZZA_STR_DYN_REGEXP_ESCAPE), args,
                                          nullptr, 0u, fn.return_type, TENZZA_DTYPE_VARCHAR,
                                          "str.regexp_escape", out_col);
    }

    // to_base(num, radix[, min_len]) -> VARCHAR
    if (lname == "to_base" && (fn.children.size() == 2u || fn.children.size() == 3u) &&
        fn.return_type.id() == LogicalTypeId::VARCHAR) {
        CheckNonBinaryCollationInTypeOrThrow(fn.return_type);
        for (size_t i = 0u; i < fn.children.size(); ++i) {
            if (!fn.children[i]) return false;
            if (fn.children[i]->return_type.id() == LogicalTypeId::SQLNULL) {
                out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id);
                return true;
            }
            if (!IsDynamicIntArgTypeR8(fn.children[i]->return_type)) return false;
        }
        DeviceColumn a0 = EvaluateExprOnGpu(state, input, *fn.children[0], site);
        DeviceColumn a1 = EvaluateExprOnGpu(state, input, *fn.children[1], site);
        DeviceColumn a2;
        std::vector<const DeviceColumn *> args;
        args.push_back(&a0);
        args.push_back(&a1);
        if (fn.children.size() == 3u) {
            a2 = EvaluateExprOnGpu(state, input, *fn.children[2], site);
            args.push_back(&a2);
        }
        return r7_ops::TryRunR7DynOpOnGpu(state, input, static_cast<uint8_t>(TENZZA_STR_DYN_TO_BASE),
                                          args, nullptr, 0u, fn.return_type, TENZZA_DTYPE_VARCHAR,
                                          "str.to_base", out_col);
    }

    // sha1(VARCHAR | BLOB) -> VARCHAR
    if (lname == "sha1" && fn.children.size() == 1u && fn.children[0] &&
        (fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR ||
         fn.children[0]->return_type.id() == LogicalTypeId::BLOB) &&
        fn.return_type.id() == LogicalTypeId::VARCHAR) {
        if (fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR) {
            CheckNonBinaryCollationInTypeOrThrow(fn.children[0]->return_type);
        }
        CheckNonBinaryCollationInTypeOrThrow(fn.return_type);
        DeviceColumn src = EvaluateExprOnGpu(state, input, *fn.children[0], site);
        std::vector<const DeviceColumn *> args(1u, &src);
        return r7_ops::TryRunR7DynOpOnGpu(state, input, static_cast<uint8_t>(TENZZA_STR_DYN_SHA1),
                                          args, nullptr, 0u, fn.return_type, TENZZA_DTYPE_VARCHAR,
                                          "str.sha1", out_col);
    }

    // unbin / from_binary(VARCHAR) -> BLOB
    if (lname == "unbin" && fn.children.size() == 1u && fn.children[0] &&
        fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
        fn.return_type.id() == LogicalTypeId::BLOB) {
        CheckNonBinaryCollationInTypeOrThrow(fn.children[0]->return_type);
        DeviceColumn src = EvaluateExprOnGpu(state, input, *fn.children[0], site);
        std::vector<const DeviceColumn *> args(1u, &src);
        return r7_ops::TryRunR7DynOpOnGpu(state, input, static_cast<uint8_t>(TENZZA_STR_DYN_UNBIN),
                                          args, nullptr, 0u, fn.return_type, TENZZA_DTYPE_VARCHAR,
                                          "str.unbin", out_col);
    }

    // hamming/mismatches, jaccard, jaro_similarity, jaro_winkler_similarity (NEVER levenshtein!)
    if ((lname == "hamming" || lname == "jaccard" || lname == "jaro_similarity" ||
         lname == "jaro_winkler_similarity") &&
        (fn.children.size() == 2u ||
         (fn.children.size() == 3u &&
          (lname == "jaro_similarity" || lname == "jaro_winkler_similarity"))) &&
        fn.children[0] && fn.children[1] &&
        fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
        fn.children[1]->return_type.id() == LogicalTypeId::VARCHAR) {
        CheckNonBinaryCollationInTypeOrThrow(fn.children[0]->return_type);
        CheckNonBinaryCollationInTypeOrThrow(fn.children[1]->return_type);
        uint32_t sim_op = 0u;
        TenzzaDType odt = TENZZA_DTYPE_F64;
        LogicalType otype = LogicalType::DOUBLE;
        if (lname == "hamming") {
            if (!fn.return_type.IsIntegral()) return false;
            sim_op = 0u; odt = TENZZA_DTYPE_I64; otype = LogicalType::BIGINT;
        } else {
            if (fn.return_type.id() != LogicalTypeId::DOUBLE) return false;
            if (lname == "jaccard") sim_op = 1u;
            else if (lname == "jaro_similarity") sim_op = 2u;
            else sim_op = 3u;
        }
        DeviceColumn s0 = EvaluateExprOnGpu(state, input, *fn.children[0], site);
        DeviceColumn s1 = EvaluateExprOnGpu(state, input, *fn.children[1], site);
        DeviceColumn cut;
        std::vector<const DeviceColumn *> args;
        args.push_back(&s0);
        args.push_back(&s1);
        if (fn.children.size() == 3u) {
            if (!fn.children[2]) return false;
            if (fn.children[2]->return_type.id() == LogicalTypeId::SQLNULL) {
                out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id);
                return true;
            }
            cut = EvaluateExprOnGpu(state, input, *fn.children[2], site);
            if (cut.dtype != TENZZA_DTYPE_F64) cut = CastColumnOnGpu(state, cut, LogicalType::DOUBLE);
            args.push_back(&cut);
        }
        DeviceColumn res;
        if (!r7_ops::TryRunR7DynOpOnGpu(state, input,
                                        static_cast<uint8_t>(TENZZA_STR_DYN_SIMILARITY), args,
                                        nullptr, sim_op, otype, odt, "str.similarity", res)) {
            return false;
        }
        out_col = (res.logical_type == fn.return_type)
                      ? std::move(res)
                      : CastColumnOnGpu(state, res, fn.return_type);
        return true;
    }

    return false;
}

// ---------------------------------------------------------------------------
// 4. Temporal Extensions (age, make_time, make_timestamp_ns, make_timestamptz,
//    to_* interval, DATE/TS +/- INTERVAL_col, TIME/TS_S|MS|NS/TSTZ extract & diff)
// ---------------------------------------------------------------------------

inline uint8_t MapTsResKindR8(LogicalTypeId id) {
    if (id == LogicalTypeId::TIMESTAMP_SEC) return 1u;
    if (id == LogicalTypeId::TIMESTAMP_MS) return 2u;
    if (id == LogicalTypeId::TIMESTAMP_NS) return 3u;
    return 0u;
}

inline uint8_t MapTimeExtractUnitR8(const std::string &u_raw) {
    const std::string u = StringUtil::Lower(u_raw);
    if (u == "hour" || u == "hours" || u == "h" || u == "hr" || u == "hrs") return 1u;
    if (u == "minute" || u == "minutes" || u == "min" || u == "mins") return 2u;
    if (u == "second" || u == "seconds" || u == "s" || u == "sec" || u == "secs") return 3u;
    if (u == "millisecond" || u == "milliseconds" || u == "ms" || u == "msec" || u == "msecs") return 4u;
    if (u == "microsecond" || u == "microseconds" || u == "us" || u == "usec" || u == "usecs") return 5u;
    if (u == "epoch") return 6u;
    return 0u;
}

inline uint8_t MapTsResExtractUnitR8(const std::string &u_raw) {
    const std::string u = StringUtil::Lower(u_raw);
    if (u == "year" || u == "years" || u == "y" || u == "yr" || u == "yrs") return 1u;
    if (u == "month" || u == "months" || u == "mon" || u == "mons") return 2u;
    if (u == "day" || u == "days" || u == "d" || u == "dayofmonth") return 3u;
    if (u == "decade" || u == "decades") return 4u;
    if (u == "century" || u == "centuries") return 5u;
    if (u == "millennium" || u == "millennia" || u == "millenniums") return 6u;
    if (u == "quarter" || u == "quarters") return 7u;
    if (u == "dow" || u == "dayofweek") return 8u;
    if (u == "isodow") return 9u;
    if (u == "doy" || u == "dayofyear") return 10u;
    if (u == "week" || u == "weeks") return 11u;
    if (u == "isoyear") return 12u;
    if (u == "hour" || u == "hours" || u == "h" || u == "hr" || u == "hrs") return 13u;
    if (u == "minute" || u == "minutes" || u == "min" || u == "mins") return 14u;
    if (u == "second" || u == "seconds" || u == "s" || u == "sec" || u == "secs") return 15u;
    if (u == "millisecond" || u == "milliseconds" || u == "ms" || u == "msec" || u == "msecs") return 16u;
    if (u == "microsecond" || u == "microseconds" || u == "us" || u == "usec" || u == "usecs") return 17u;
    if (u == "epoch") return 18u;
    if (u == "epoch_ms" || u == "milliseconds_since_epoch") return 19u;
    if (u == "epoch_us" || u == "microseconds_since_epoch") return 20u;
    if (u == "epoch_ns" || u == "nanoseconds_since_epoch") return 21u;
    return 0u;
}

inline uint8_t MapDateDiffUnitR8(const std::string &u_raw) {
    const std::string u = StringUtil::Lower(u_raw);
    if (u == "year" || u == "years" || u == "y" || u == "yr" || u == "yrs") return 1u;
    if (u == "month" || u == "months" || u == "mon" || u == "mons") return 2u;
    if (u == "quarter" || u == "quarters") return 3u;
    if (u == "week" || u == "weeks") return 4u;
    if (u == "day" || u == "days" || u == "d") return 5u;
    if (u == "hour" || u == "hours" || u == "h" || u == "hr" || u == "hrs") return 6u;
    if (u == "minute" || u == "minutes" || u == "min" || u == "mins") return 7u;
    if (u == "second" || u == "seconds" || u == "s" || u == "sec" || u == "secs") return 8u;
    if (u == "millisecond" || u == "milliseconds" || u == "ms" || u == "msec" || u == "msecs") return 9u;
    if (u == "microsecond" || u == "microseconds" || u == "us" || u == "usec" || u == "usecs") return 10u;
    return 0u;
}

inline bool TryEvalTemporalExtOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                    const BoundFunctionExpression &fn, const std::string &lname,
                                    ExprLoweringSite site, DeviceColumn &out_col) {
    // 4a. age(ts1, ts2) -> INTERVAL
    if (lname == "age" && fn.children.size() == 2u && fn.children[0] && fn.children[1] &&
        fn.return_type.id() == LogicalTypeId::INTERVAL) {
        const LogicalTypeId id0 = fn.children[0]->return_type.id();
        const LogicalTypeId id1 = fn.children[1]->return_type.id();
        if ((id0 == LogicalTypeId::TIMESTAMP || id0 == LogicalTypeId::TIMESTAMP_TZ) && id0 == id1) {
            DeviceColumn t0 = EvaluateExprOnGpu(state, input, *fn.children[0], site);
            DeviceColumn t1 = EvaluateExprOnGpu(state, input, *fn.children[1], site);
            if (id0 == LogicalTypeId::TIMESTAMP_TZ) {
                DeviceColumn l0, l1;
                if (!r7_ops::TryEvalTimestamptzCastOnGpu(state, t0, LogicalType::TIMESTAMP, l0) ||
                    !r7_ops::TryEvalTimestamptzCastOnGpu(state, t1, LogicalType::TIMESTAMP, l1)) {
                    return false;
                }
                t0 = std::move(l0);
                t1 = std::move(l1);
            }
            std::vector<const DeviceColumn *> args;
            args.push_back(&t0);
            args.push_back(&t1);
            return r7_ops::TryRunR7DynOpOnGpu(state, input,
                                              static_cast<uint8_t>(TENZZA_STR_DYN_TEMPORAL_EXT),
                                              args, nullptr, 1u, fn.return_type, TENZZA_DTYPE_I128,
                                              "temporal.age", out_col);
        }
    }

    // 4a-bis. Standalone TIMESTAMP_SEC|MS|NS - TIMESTAMP_SEC|MS|NS -> INTERVAL
    if (lname == "-" && fn.children.size() == 2u && fn.children[0] && fn.children[1] &&
        fn.return_type.id() == LogicalTypeId::INTERVAL) {
        const LogicalTypeId id0 = fn.children[0]->return_type.id();
        const LogicalTypeId id1 = fn.children[1]->return_type.id();
        if ((id0 == LogicalTypeId::TIMESTAMP_SEC || id0 == LogicalTypeId::TIMESTAMP_MS ||
             id0 == LogicalTypeId::TIMESTAMP_NS) &&
            id0 == id1) {
            DeviceColumn t0 = EvaluateExprOnGpu(state, input, *fn.children[0], site);
            DeviceColumn t1 = EvaluateExprOnGpu(state, input, *fn.children[1], site);
            t0 = CastColumnOnGpu(state, t0, LogicalType::TIMESTAMP);
            t1 = CastColumnOnGpu(state, t1, LogicalType::TIMESTAMP);
            DeviceColumn diff_us = EvalBinaryVmOp(state, TENZZA_EOP_SUBTRACT, t0, t1,
                                                  LogicalType::BIGINT, TENZZA_DTYPE_I64,
                                                  TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW);
            std::vector<const DeviceColumn *> args(1u, &diff_us);
            return r7_ops::TryRunR7DynOpOnGpu(
                state, input, static_cast<uint8_t>(TENZZA_STR_DYN_TS_DIFF_INTERVAL), args, nullptr,
                0u, fn.return_type, TENZZA_DTYPE_I128, "temporal.ts_res_diff_interval", out_col);
        }
    }

    // 4b. make_time(h, m, s) -> TIME
    if (lname == "make_time" && fn.children.size() == 3u && fn.children[0] && fn.children[1] &&
        fn.children[2] && fn.return_type.id() == LogicalTypeId::TIME) {
        DeviceColumn h = EvaluateExprOnGpu(state, input, *fn.children[0], site);
        DeviceColumn m = EvaluateExprOnGpu(state, input, *fn.children[1], site);
        DeviceColumn s = EvaluateExprOnGpu(state, input, *fn.children[2], site);
        if (s.dtype != TENZZA_DTYPE_F64) s = CastColumnOnGpu(state, s, LogicalType::DOUBLE);
        std::vector<const DeviceColumn *> args;
        args.push_back(&h);
        args.push_back(&m);
        args.push_back(&s);
        return r7_ops::TryRunR7DynOpOnGpu(state, input,
                                          static_cast<uint8_t>(TENZZA_STR_DYN_TEMPORAL_EXT), args,
                                          nullptr, 2u, fn.return_type, TENZZA_DTYPE_I64,
                                          "temporal.make_time", out_col);
    }

    // 4c. make_timestamp_ns(ns) -> TIMESTAMP_NS
    if (lname == "make_timestamp_ns" && fn.children.size() == 1u && fn.children[0] &&
        fn.return_type.id() == LogicalTypeId::TIMESTAMP_NS &&
        fn.children[0]->return_type.IsIntegral()) {
        DeviceColumn ns = EvaluateExprOnGpu(state, input, *fn.children[0], site);
        std::vector<const DeviceColumn *> args(1u, &ns);
        return r7_ops::TryRunR7DynOpOnGpu(state, input,
                                          static_cast<uint8_t>(TENZZA_STR_DYN_TEMPORAL_EXT), args,
                                          nullptr, 3u, fn.return_type, TENZZA_DTYPE_I64,
                                          "temporal.make_ts_ns", out_col);
    }

    // 4d. make_timestamptz(us) OR make_timestamptz(y, m, d, H, M, S[, tz]) -> TIMESTAMP_TZ
    if (lname == "make_timestamptz" && fn.return_type.id() == LogicalTypeId::TIMESTAMP_TZ) {
        if (fn.children.size() == 1u && fn.children[0] && fn.children[0]->return_type.IsIntegral()) {
            DeviceColumn us = EvaluateExprOnGpu(state, input, *fn.children[0], site);
            std::vector<const DeviceColumn *> args(1u, &us);
            return r7_ops::TryRunR7DynOpOnGpu(state, input,
                                              static_cast<uint8_t>(TENZZA_STR_DYN_TEMPORAL_EXT),
                                              args, nullptr, 3u, fn.return_type, TENZZA_DTYPE_I64,
                                              "temporal.make_tstz_us", out_col);
        }
        if ((fn.children.size() == 6u || fn.children.size() == 7u)) {
            int32_t off_min = 0;
            uint8_t tz_id = 0u;
            std::string tz_name;
            bool fixed_ok = false;
            if (fn.children.size() == 6u) {
                fixed_ok = r7_ops::TryQueryFixedSessionTz(state.exec_ctx.client, off_min, tz_id,
                                                          tz_name);
            } else {
                bool tn = false;
                if (!fn.children[6] ||
                    !r7_ops::TryExtractConstVarcharR7(state.exec_ctx.client, *fn.children[6], tn,
                                                      tz_name)) {
                    return false;
                }
                if (tn) {
                    out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id);
                    return true;
                }
                fixed_ok = TryResolveFixedTzName(tz_name, off_min, tz_id);
            }
            if (fixed_ok) {
                std::vector<DeviceColumn> cols;
                cols.reserve(6u);
                for (size_t i = 0u; i < 6u; ++i) {
                    if (!fn.children[i]) return false;
                    DeviceColumn c = EvaluateExprOnGpu(state, input, *fn.children[i], site);
                    if (i < 5u && c.dtype != TENZZA_DTYPE_I64) c = CastColumnOnGpu(state, c, LogicalType::BIGINT);
                    if (i == 5u && c.dtype != TENZZA_DTYPE_F64) c = CastColumnOnGpu(state, c, LogicalType::DOUBLE);
                    cols.push_back(std::move(c));
                }
                std::vector<const DeviceColumn *> args;
                for (size_t i = 0u; i < 6u; ++i) args.push_back(&cols[i]);
                char pbuf[4];
                std::memcpy(pbuf, &off_min, sizeof(off_min));
                return r7_ops::TryRunR7DynOpOnGpu(
                    state, input, static_cast<uint8_t>(TENZZA_STR_DYN_TEMPORAL_EXT), args, pbuf, 4u,
                    fn.return_type, TENZZA_DTYPE_I64, "temporal.make_tstz6", out_col);
            }
            // Non-fixed IANA zone (e.g. Asia/Shanghai, America/New_York): build local TIMESTAMP on GPU
            // then shift via GPU TZDB transition table (TENZZA_TZ_FROM_LOCAL_TS).
            const auto eval_tz = GetM6LongTailApi().eval_tzdb_zone;
            const bool bad_tz_syntax =
                tz_name.empty() || tz_name.find('\0') != std::string::npos ||
                tz_name[0] == '+' || tz_name[0] == '-' ||
                StringUtil::Lower(tz_name) == "z" ||
                (tz_name.size() == 10u && StringUtil::Lower(tz_name.substr(0u, 7u)) == "etc/gmt" &&
                 (tz_name[7] == '+' || tz_name[7] == '-') && tz_name[8] == '0');
            if (eval_tz != nullptr && !bad_tz_syntax) {
                std::vector<DeviceColumn> cols;
                cols.reserve(6u);
                for (size_t i = 0u; i < 6u; ++i) {
                    if (!fn.children[i]) return false;
                    DeviceColumn c = EvaluateExprOnGpu(state, input, *fn.children[i], site);
                    if (i < 5u && c.dtype != TENZZA_DTYPE_I64) c = CastColumnOnGpu(state, c, LogicalType::BIGINT);
                    if (i == 5u && c.dtype != TENZZA_DTYPE_F64) c = CastColumnOnGpu(state, c, LogicalType::DOUBLE);
                    cols.push_back(std::move(c));
                }
                std::vector<const DeviceColumn *> args;
                for (size_t i = 0u; i < 6u; ++i) args.push_back(&cols[i]);
                int32_t zero_off = 0;
                char pbuf[4];
                std::memcpy(pbuf, &zero_off, sizeof(zero_off));
                DeviceColumn local_ts;
                if (r7_ops::TryRunR7DynOpOnGpu(
                        state, input, static_cast<uint8_t>(TENZZA_STR_DYN_TEMPORAL_EXT), args, pbuf,
                        4u, LogicalType::TIMESTAMP, TENZZA_DTYPE_I64, "temporal.make_tstz6_local",
                        local_ts)) {
                    TenzzaTzdbEvalSpec tspec;
                    std::memset(&tspec, 0, sizeof(tspec));
                    tspec.op_kind = TENZZA_TZ_FROM_LOCAL_TS;
                    tspec.h_tz_name = tz_name.c_str();
                    tspec.tz_name_len = static_cast<uint32_t>(tz_name.size());
                    const TenzzaColumnView sv = local_ts.MakeView();
                    DeviceColumn dst = AllocateDeviceColumn(fn.return_type, TENZZA_DTYPE_I64,
                                                            local_ts.row_count, 0ULL,
                                                            sv.d_valid_bits != nullptr,
                                                            state.device_id);
                    TenzzaColumnView dv = dst.MakeMutableView();
                    if (eval_tz(&sv, &tspec, &dv, state.device_id) == TENZZA_EXPR_OK) {
                        dst.row_count = dv.row_count;
                        dst.has_nulls = (dv.has_nulls != 0u);
                        state.RecordVariant("temporal.make_tstz6_tzdb", "expr_tzdb_zone");
                        state.RecordKernelLaunch(1ULL);
                        out_col = std::move(dst);
                        return true;
                    }
                }
            }
        }
    }

    // 4e. Standalone to_years/to_months/.../to_days/to_hours/.../to_microseconds(col) -> INTERVAL
    if (fn.children.size() == 1u && fn.children[0] &&
        fn.return_type.id() == LogicalTypeId::INTERVAL) {
        const uint8_t unit_code = r7_ops::MapToIntervalUnitR7(lname);
        if (unit_code != 0u) {
            const LogicalType &at = fn.children[0]->return_type;
            if (at.id() == LogicalTypeId::SQLNULL) {
                out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id);
                return true;
            }
            if (at.IsIntegral() || at.id() == LogicalTypeId::FLOAT ||
                at.id() == LogicalTypeId::DOUBLE) {
                DeviceColumn n_col = EvaluateExprOnGpu(state, input, *fn.children[0], site);
                if (n_col.dtype == TENZZA_DTYPE_F32) {
                    n_col = CastColumnOnGpu(state, n_col, LogicalType::DOUBLE);
                }
                std::vector<const DeviceColumn *> args(1u, &n_col);
                char params[3] = {static_cast<char>(unit_code), 0, 0};
                return r7_ops::TryRunR7DynOpOnGpu(
                    state, input, static_cast<uint8_t>(TENZZA_STR_DYN_TEMPORAL_EXT), args, params,
                    5u, fn.return_type, TENZZA_DTYPE_I128, "temporal.to_interval", out_col);
            }
        }
    }

    // 4f. Dynamic (DATE | TIMESTAMP | TIMESTAMP_TZ) +/- INTERVAL_col -> TIMESTAMP | DATE | TIMESTAMP_TZ
    if ((lname == "+" || lname == "-") && fn.children.size() == 2u && fn.children[0] &&
        fn.children[1] &&
        (fn.return_type.id() == LogicalTypeId::TIMESTAMP ||
         fn.return_type.id() == LogicalTypeId::DATE ||
         fn.return_type.id() == LogicalTypeId::TIMESTAMP_TZ)) {
        const LogicalTypeId lid = fn.children[0]->return_type.id();
        const LogicalTypeId rid = fn.children[1]->return_type.id();
        const Expression *t_expr = nullptr;
        const Expression *iv_expr = nullptr;
        if ((lid == LogicalTypeId::DATE || lid == LogicalTypeId::TIMESTAMP ||
             lid == LogicalTypeId::TIMESTAMP_TZ) &&
            rid == LogicalTypeId::INTERVAL) {
            t_expr = fn.children[0].get();
            iv_expr = fn.children[1].get();
        } else if (lname == "+" && lid == LogicalTypeId::INTERVAL &&
                   (rid == LogicalTypeId::DATE || rid == LogicalTypeId::TIMESTAMP ||
                    rid == LogicalTypeId::TIMESTAMP_TZ)) {
            t_expr = fn.children[1].get();
            iv_expr = fn.children[0].get();
        }
        if (t_expr != nullptr && iv_expr != nullptr) {
            const LogicalTypeId tid = t_expr->return_type.id();
            DeviceColumn t_col = EvaluateExprOnGpu(state, input, *t_expr, site);
            DeviceColumn iv_col = EvaluateExprOnGpu(state, input, *iv_expr, site);
            const bool is_sub = (lname == "-");
            const bool out_is_date = (fn.return_type.id() == LogicalTypeId::DATE);
            if (tid == LogicalTypeId::TIMESTAMP_TZ) {
                int32_t off_min = 0;
                uint8_t tz_id = 0u;
                std::string tz_name;
                const bool is_fixed_utc =
                    r7_ops::TryQueryFixedSessionTz(state.exec_ctx.client, off_min, tz_id,
                                                   tz_name) &&
                    off_min == 0;
                bool const_only_micros = false;
                if (!is_fixed_utc &&
                    iv_expr->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
                    const Value &cv = iv_expr->Cast<BoundConstantExpression>().value;
                    if (!cv.IsNull() && cv.type().id() == LogicalTypeId::INTERVAL) {
                        const interval_t iv = cv.GetValue<interval_t>();
                        const_only_micros = (iv.months == 0 && iv.days == 0);
                    }
                }
                if (is_fixed_utc || const_only_micros) {
                    std::vector<const DeviceColumn *> args;
                    args.push_back(&t_col);
                    args.push_back(&iv_col);
                    char params[3];
                    params[0] = static_cast<char>((is_sub ? 1 : 0) | (const_only_micros ? 4 : 0));
                    params[1] = 0;
                    params[2] = 0;
                    return r7_ops::TryRunR7DynOpOnGpu(
                        state, input, static_cast<uint8_t>(TENZZA_STR_DYN_TEMPORAL_EXT), args,
                        params, 6u, fn.return_type, TENZZA_DTYPE_I64,
                        "temporal.add_interval_col", out_col);
                }
                // Match DuckDB 1.3.0 ICUCalendarAdd::Operation (icu-dateadd.cpp:110-130):
                // - When any effective field < 0 (neg_first): apply micros in UTC first, then
                //   apply (months, days) in local wall time and convert back to UTC.
                // - When all effective fields >= 0: apply (months, days) in local wall time,
                //   convert back to UTC, then apply micros in UTC.
                // Preserve exact UTC instant when a row has months == 0 && days == 0 across DST fold.
                std::vector<const DeviceColumn *> pre_args;
                pre_args.push_back(&t_col);
                pre_args.push_back(&iv_col);
                char pre_params[3] = {static_cast<char>((is_sub ? 1 : 0) | 8), 0, 0};
                DeviceColumn t_pre_us;
                if (!r7_ops::TryRunR7DynOpOnGpu(
                        state, input, static_cast<uint8_t>(TENZZA_STR_DYN_TEMPORAL_EXT), pre_args,
                        pre_params, 6u, fn.return_type, TENZZA_DTYPE_I64,
                        "temporal.add_interval_col_pre_us", t_pre_us)) {
                    return false;
                }
                DeviceColumn local_ts;
                if (!r7_ops::TryEvalTimestamptzCastOnGpu(state, t_pre_us, LogicalType::TIMESTAMP,
                                                         local_ts)) {
                    return false;
                }
                std::vector<const DeviceColumn *> md_args;
                md_args.push_back(&local_ts);
                md_args.push_back(&iv_col);
                char md_params[3] = {static_cast<char>((is_sub ? 1 : 0) | 2), 0, 0};
                DeviceColumn local_md;
                if (!r7_ops::TryRunR7DynOpOnGpu(
                        state, input, static_cast<uint8_t>(TENZZA_STR_DYN_TEMPORAL_EXT), md_args,
                        md_params, 6u, LogicalType::TIMESTAMP, TENZZA_DTYPE_I64,
                        "temporal.add_interval_col_md", local_md)) {
                    return false;
                }
                DeviceColumn utc_md;
                if (!r7_ops::TryEvalTimestamptzCastOnGpu(state, local_md, fn.return_type, utc_md)) {
                    return false;
                }
                std::vector<const DeviceColumn *> us_args;
                us_args.push_back(&utc_md);
                us_args.push_back(&iv_col);
                us_args.push_back(&t_pre_us);
                char us_params[3] = {static_cast<char>((is_sub ? 1 : 0) | 16), 0, 0};
                return r7_ops::TryRunR7DynOpOnGpu(
                    state, input, static_cast<uint8_t>(TENZZA_STR_DYN_TEMPORAL_EXT), us_args,
                    us_params, 6u, fn.return_type, TENZZA_DTYPE_I64,
                    "temporal.add_interval_col_post_us", out_col);
            }
            std::vector<const DeviceColumn *> args;
            args.push_back(&t_col);
            args.push_back(&iv_col);
            char params[3];
            params[0] = static_cast<char>(is_sub ? 1 : 0);
            params[1] = static_cast<char>((tid == LogicalTypeId::DATE) ? 1 : 0);
            params[2] = static_cast<char>(out_is_date ? 1 : 0);
            return r7_ops::TryRunR7DynOpOnGpu(
                state, input, static_cast<uint8_t>(TENZZA_STR_DYN_TEMPORAL_EXT), args, params,
                6u, fn.return_type, out_is_date ? TENZZA_DTYPE_I32 : TENZZA_DTYPE_I64,
                "temporal.add_interval_col", out_col);
        }
    }

    // 4g. EXTRACT / DATE_PART on TIME and TIMESTAMP_SEC / TIMESTAMP_MS / TIMESTAMP_NS
    {
        uint8_t t_unit = 0u;
        uint8_t ts_unit = 0u;
        const Expression *arg_e = nullptr;
        if (fn.children.size() == 1u && fn.children[0]) {
            arg_e = fn.children[0].get();
            const LogicalTypeId cid = arg_e->return_type.id();
            if (cid == LogicalTypeId::TIME) t_unit = MapTimeExtractUnitR8(lname);
            else if (cid == LogicalTypeId::TIMESTAMP_SEC || cid == LogicalTypeId::TIMESTAMP_MS ||
                     cid == LogicalTypeId::TIMESTAMP_NS) {
                ts_unit = MapTsResExtractUnitR8(lname);
            }
        } else if ((lname == "extract" || lname == "date_part" || lname == "datepart") &&
                   fn.children.size() == 2u && fn.children[0] && fn.children[1]) {
            const LogicalTypeId cid = fn.children[1]->return_type.id();
            if (cid == LogicalTypeId::TIME || cid == LogicalTypeId::TIMESTAMP_SEC ||
                cid == LogicalTypeId::TIMESTAMP_MS || cid == LogicalTypeId::TIMESTAMP_NS) {
                bool un = false;
                std::string ustr;
                if (r7_ops::TryExtractConstVarcharR7(state.exec_ctx.client, *fn.children[0], un,
                                                     ustr)) {
                    if (un) {
                        out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count,
                                                         state.device_id);
                        return true;
                    }
                    arg_e = fn.children[1].get();
                    if (cid == LogicalTypeId::TIME) t_unit = MapTimeExtractUnitR8(ustr);
                    else ts_unit = MapTsResExtractUnitR8(ustr);
                }
            }
        }
        if (t_unit != 0u && arg_e != nullptr) {
            const bool is_f64 = (t_unit == 6u);
            if ((is_f64 && fn.return_type.id() != LogicalTypeId::DOUBLE) ||
                (!is_f64 && !fn.return_type.IsIntegral())) {
                return false;
            }
            DeviceColumn c = EvaluateExprOnGpu(state, input, *arg_e, site);
            std::vector<const DeviceColumn *> args(1u, &c);
            char params[3] = {static_cast<char>(t_unit), 0, 0};
            DeviceColumn res;
            if (!r7_ops::TryRunR7DynOpOnGpu(
                    state, input, static_cast<uint8_t>(TENZZA_STR_DYN_TEMPORAL_EXT), args, params,
                    7u, is_f64 ? LogicalType::DOUBLE : LogicalType::BIGINT,
                    is_f64 ? TENZZA_DTYPE_F64 : TENZZA_DTYPE_I64, "temporal.extract_time", res)) {
                return false;
            }
            out_col = (res.logical_type == fn.return_type)
                          ? std::move(res)
                          : CastColumnOnGpu(state, res, fn.return_type);
            return true;
        }
        if (ts_unit != 0u && arg_e != nullptr) {
            const bool is_f64 = (ts_unit == 18u);
            if ((is_f64 && fn.return_type.id() != LogicalTypeId::DOUBLE) ||
                (!is_f64 && !fn.return_type.IsIntegral())) {
                return false;
            }
            DeviceColumn c = EvaluateExprOnGpu(state, input, *arg_e, site);
            std::vector<const DeviceColumn *> args(1u, &c);
            char params[3] = {static_cast<char>(ts_unit),
                              static_cast<char>(MapTsResKindR8(arg_e->return_type.id())), 0};
            DeviceColumn res;
            if (!r7_ops::TryRunR7DynOpOnGpu(
                    state, input, static_cast<uint8_t>(TENZZA_STR_DYN_TEMPORAL_EXT), args, params,
                    8u, is_f64 ? LogicalType::DOUBLE : LogicalType::BIGINT,
                    is_f64 ? TENZZA_DTYPE_F64 : TENZZA_DTYPE_I64, "temporal.extract_ts_res", res)) {
                return false;
            }
            out_col = (res.logical_type == fn.return_type)
                          ? std::move(res)
                          : CastColumnOnGpu(state, res, fn.return_type);
            return true;
        }
    }

    // 4h. DATE_DIFF / DATE_SUB on TIME, TIMESTAMP_SEC|MS|NS, TIMESTAMPTZ
    if ((lname == "date_diff" || lname == "datediff" || lname == "date_sub" || lname == "datesub") &&
        fn.children.size() == 3u && fn.children[0] && fn.children[1] && fn.children[2] &&
        fn.return_type.IsIntegral()) {
        const LogicalTypeId id1 = fn.children[1]->return_type.id();
        const LogicalTypeId id2 = fn.children[2]->return_type.id();
        const bool is_sub = (lname == "date_sub" || lname == "datesub");
        bool un = false;
        std::string ustr;
        if (!r7_ops::TryExtractConstVarcharR7(state.exec_ctx.client, *fn.children[0], un, ustr)) {
            return false;
        }
        if (un) {
            out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id);
            return true;
        }
        if (id1 == LogicalTypeId::TIME && id2 == LogicalTypeId::TIME) {
            const uint8_t tu = MapTimeExtractUnitR8(ustr);
            if (tu >= 1u && tu <= 5u) {
                DeviceColumn c1 = EvaluateExprOnGpu(state, input, *fn.children[1], site);
                DeviceColumn c2 = EvaluateExprOnGpu(state, input, *fn.children[2], site);
                std::vector<const DeviceColumn *> args;
                args.push_back(&c1);
                args.push_back(&c2);
                char params[3] = {static_cast<char>(tu), static_cast<char>(is_sub ? 1 : 0), 0};
                DeviceColumn res;
                if (!r7_ops::TryRunR7DynOpOnGpu(
                        state, input, static_cast<uint8_t>(TENZZA_STR_DYN_TEMPORAL_EXT), args,
                        params, 9u, LogicalType::BIGINT, TENZZA_DTYPE_I64,
                        "temporal.datediff_time", res)) {
                    return false;
                }
                out_col = (res.logical_type == fn.return_type)
                              ? std::move(res)
                              : CastColumnOnGpu(state, res, fn.return_type);
                return true;
            }
        }
        const bool is_ts_res =
            (id1 == LogicalTypeId::TIMESTAMP_SEC || id1 == LogicalTypeId::TIMESTAMP_MS ||
             id1 == LogicalTypeId::TIMESTAMP_NS || id1 == LogicalTypeId::TIMESTAMP_TZ) &&
            (id2 == LogicalTypeId::TIMESTAMP_SEC || id2 == LogicalTypeId::TIMESTAMP_MS ||
             id2 == LogicalTypeId::TIMESTAMP_NS || id2 == LogicalTypeId::TIMESTAMP_TZ);
        if (is_ts_res) {
            const uint8_t du = MapDateDiffUnitR8(ustr);
            if (du != 0u) {
                DeviceColumn c1 = EvaluateExprOnGpu(state, input, *fn.children[1], site);
                DeviceColumn c2 = EvaluateExprOnGpu(state, input, *fn.children[2], site);
                uint8_t rk1 = MapTsResKindR8(id1);
                uint8_t rk2 = MapTsResKindR8(id2);
                bool eff_is_sub = is_sub;
                const bool both_tstz =
                    (id1 == LogicalTypeId::TIMESTAMP_TZ && id2 == LogicalTypeId::TIMESTAMP_TZ);
                const bool utc_direct_tstz =
                    both_tstz && ((is_sub && du >= 6u) || (!is_sub && du >= 7u));
                if (both_tstz && !is_sub && du == 6u) {
                    // DATE_DIFF('hour', TIMESTAMPTZ, TIMESTAMPTZ): truncate each instant to hour
                    // in session timezone (UTC instant), then subtract elapsed UTC hours.
                    int32_t off_min = 0;
                    uint8_t tz_id = 0u;
                    std::string tz_name;
                    const bool is_fixed = r7_ops::TryQueryFixedSessionTz(state.exec_ctx.client,
                                                                         off_min, tz_id, tz_name);
                    if (is_fixed && (off_min % 60 == 0)) {
                        // Whole-hour fixed offset has identical hour boundaries in UTC.
                        rk1 = 0u;
                        rk2 = 0u;
                    } else {
                        const auto eval_tz = GetM6LongTailApi().eval_tzdb_zone;
                        if (eval_tz == nullptr || tz_name.empty()) return false;
                        auto trunc_hr_tz = [&](const DeviceColumn &src, DeviceColumn &dst) -> bool {
                            DeviceColumn flat = ShareColumn(src);
                            if (flat.IsStoreRef() || flat.IsTransientDict()) {
                                EnsureFlatOnGpu(flat, state.device_id);
                            }
                            TenzzaTzdbEvalSpec tspec;
                            std::memset(&tspec, 0, sizeof(tspec));
                            tspec.op_kind = TENZZA_TZ_DATE_TRUNC;
                            tspec.date_part = TENZZA_TZ_PART_HOUR;
                            tspec.h_tz_name = tz_name.c_str();
                            tspec.tz_name_len = static_cast<uint32_t>(tz_name.size());
                            const TenzzaColumnView sv = flat.MakeView();
                            dst = AllocateDeviceColumn(LogicalType::TIMESTAMP_TZ, TENZZA_DTYPE_I64,
                                                       flat.row_count, 0ULL,
                                                       sv.d_valid_bits != nullptr, state.device_id);
                            TenzzaColumnView dv = dst.MakeMutableView();
                            if (eval_tz(&sv, &tspec, &dv, state.device_id) != TENZZA_EXPR_OK) {
                                return false;
                            }
                            dst.row_count = dv.row_count;
                            dst.has_nulls = (dv.has_nulls != 0u);
                            state.RecordKernelLaunch(1ULL);
                            return true;
                        };
                        DeviceColumn t1, t2;
                        if (!trunc_hr_tz(c1, t1) || !trunc_hr_tz(c2, t2)) return false;
                        c1 = std::move(t1);
                        c2 = std::move(t2);
                        rk1 = 0u;
                        rk2 = 0u;
                        eff_is_sub = true;
                    }
                } else if (!utc_direct_tstz) {
                    if (id1 == LogicalTypeId::TIMESTAMP_TZ) {
                        DeviceColumn l1;
                        if (!r7_ops::TryEvalTimestamptzCastOnGpu(state, c1, LogicalType::TIMESTAMP,
                                                                 l1)) {
                            return false;
                        }
                        c1 = std::move(l1);
                        rk1 = 0u;
                    }
                    if (id2 == LogicalTypeId::TIMESTAMP_TZ) {
                        DeviceColumn l2;
                        if (!r7_ops::TryEvalTimestamptzCastOnGpu(state, c2, LogicalType::TIMESTAMP,
                                                                 l2)) {
                            return false;
                        }
                        c2 = std::move(l2);
                        rk2 = 0u;
                    }
                } else {
                    rk1 = 0u;
                    rk2 = 0u;
                }
                std::vector<const DeviceColumn *> args;
                args.push_back(&c1);
                args.push_back(&c2);
                char params[3] = {static_cast<char>(du), static_cast<char>(eff_is_sub ? 1 : 0),
                                  static_cast<char>(rk1 | (rk2 << 2u))};
                DeviceColumn res;
                if (!r7_ops::TryRunR7DynOpOnGpu(
                        state, input, static_cast<uint8_t>(TENZZA_STR_DYN_TEMPORAL_EXT), args,
                        params, 10u, LogicalType::BIGINT, TENZZA_DTYPE_I64,
                        "temporal.datediff_ts_res", res)) {
                    return false;
                }
                out_col = (res.logical_type == fn.return_type)
                              ? std::move(res)
                              : CastColumnOnGpu(state, res, fn.return_type);
                return true;
            }
        }
    }

    return false;
}

// ---------------------------------------------------------------------------
// 5. Extended Casts, DECIMAL %, HUGEINT // & %, __internal_compress_string_hugeint
// ---------------------------------------------------------------------------

inline bool TryEvalR8CastOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                               const DeviceColumn &src, const LogicalType &dst_type, bool try_cast,
                               DeviceColumn &out_col) {
    const LogicalTypeId sid = src.logical_type.id();
    const LogicalTypeId did = dst_type.id();

    // 5a. INTERVAL -> VARCHAR
    if (sid == LogicalTypeId::INTERVAL && did == LogicalTypeId::VARCHAR) {
        CheckNonBinaryCollationInTypeOrThrow(dst_type);
        std::vector<const DeviceColumn *> args(1u, &src);
        return r7_ops::TryRunR7DynOpOnGpu(state, input,
                                          static_cast<uint8_t>(TENZZA_STR_DYN_CAST_EXT), args,
                                          nullptr, 1u, dst_type, TENZZA_DTYPE_VARCHAR,
                                          "cast.interval_to_str", out_col);
    }

    // 5b. VARCHAR -> TIME / UUID / BLOB / UHUGEINT / TIMESTAMP_S|MS|NS
    if (sid == LogicalTypeId::VARCHAR) {
        CheckNonBinaryCollationInTypeOrThrow(src.logical_type);
        uint32_t subop = 0u;
        uint8_t res_k = 0u;
        TenzzaDType odt = TENZZA_DTYPE_I64;
        if (did == LogicalTypeId::TIME) { subop = 2u; odt = TENZZA_DTYPE_I64; }
        else if (did == LogicalTypeId::UUID) { subop = 3u; odt = TENZZA_DTYPE_I128; }
        else if (did == LogicalTypeId::BLOB) { subop = 4u; odt = TENZZA_DTYPE_VARCHAR; }
        else if (did == LogicalTypeId::UHUGEINT) { subop = 5u; odt = TENZZA_DTYPE_I128; }
        else if (did == LogicalTypeId::TIMESTAMP_SEC) { subop = 6u; res_k = 1u; odt = TENZZA_DTYPE_I64; }
        else if (did == LogicalTypeId::TIMESTAMP_MS) { subop = 6u; res_k = 2u; odt = TENZZA_DTYPE_I64; }
        else if (did == LogicalTypeId::TIMESTAMP_NS) { subop = 6u; res_k = 3u; odt = TENZZA_DTYPE_I64; }
        if (subop != 0u) {
            std::vector<const DeviceColumn *> args(1u, &src);
            char params[3] = {static_cast<char>(try_cast ? 1 : 0), static_cast<char>(res_k), 0};
            return r7_ops::TryRunR7DynOpOnGpu(state, input,
                                              static_cast<uint8_t>(TENZZA_STR_DYN_CAST_EXT), args,
                                              params, subop, dst_type, odt, "cast.str_ext", out_col);
        }
    }

    // 5c. UHUGEINT <-> numeric
    if ((sid == LogicalTypeId::UHUGEINT || did == LogicalTypeId::UHUGEINT) && sid != did) {
        const LogicalType &other = (sid == LogicalTypeId::UHUGEINT) ? dst_type : src.logical_type;
        if (other.IsIntegral() || other.id() == LogicalTypeId::FLOAT ||
            other.id() == LogicalTypeId::DOUBLE || other.id() == LogicalTypeId::BOOLEAN) {
            TenzzaDType odt = TENZZA_DTYPE_I128;
            if (!TryMapLogicalTypeToBridgeDType(dst_type, odt)) return false;
            std::vector<const DeviceColumn *> args(1u, &src);
            char params[3] = {static_cast<char>(try_cast ? 1 : 0),
                              static_cast<char>((did == LogicalTypeId::UHUGEINT) ? 1 : 0),
                              static_cast<char>(odt)};
            return r7_ops::TryRunR7DynOpOnGpu(state, input,
                                              static_cast<uint8_t>(TENZZA_STR_DYN_CAST_EXT), args,
                                              params, 7u, dst_type, odt, "cast.uhugeint_num",
                                              out_col);
        }
    }

    return false;
}

inline bool TryEvalArithAndCompressExtOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                            const BoundFunctionExpression &fn,
                                            const std::string &lname, ExprLoweringSite site,
                                            DeviceColumn &out_col) {
    // 5d. __internal_compress_string_hugeint(VARCHAR) -> HUGEINT
    if (lname == "__internal_compress_string_hugeint" && fn.children.size() == 1u &&
        fn.children[0] && fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
        fn.return_type.id() == LogicalTypeId::HUGEINT) {
        CheckNonBinaryCollationInTypeOrThrow(fn.children[0]->return_type);
        DeviceColumn src = EvaluateExprOnGpu(state, input, *fn.children[0], site);
        std::vector<const DeviceColumn *> args(1u, &src);
        return r7_ops::TryRunR7DynOpOnGpu(state, input,
                                          static_cast<uint8_t>(TENZZA_STR_DYN_CAST_EXT), args,
                                          nullptr, 10u, fn.return_type, TENZZA_DTYPE_I128,
                                          "str.compress_hugeint", out_col);
    }

    // 5e. DECIMAL % DECIMAL
    if ((lname == "%" || lname == "mod") && fn.children.size() == 2u && fn.children[0] &&
        fn.children[1] && fn.return_type.id() == LogicalTypeId::DECIMAL &&
        fn.children[0]->return_type.id() == LogicalTypeId::DECIMAL &&
        fn.children[1]->return_type.id() == LogicalTypeId::DECIMAL) {
        TenzzaDType odt = TENZZA_DTYPE_I64;
        if (!TryMapLogicalTypeToBridgeDType(fn.return_type, odt)) return false;
        DeviceColumn l = EvaluateExprOnGpu(state, input, *fn.children[0], site);
        DeviceColumn r = EvaluateExprOnGpu(state, input, *fn.children[1], site);
        if (l.logical_type != fn.return_type) l = CastColumnOnGpu(state, l, fn.return_type);
        if (r.logical_type != fn.return_type) r = CastColumnOnGpu(state, r, fn.return_type);
        std::vector<const DeviceColumn *> args;
        args.push_back(&l);
        args.push_back(&r);
        char params[3] = {0, 0, static_cast<char>(odt)};
        return r7_ops::TryRunR7DynOpOnGpu(state, input,
                                          static_cast<uint8_t>(TENZZA_STR_DYN_CAST_EXT), args,
                                          params, 8u, fn.return_type, odt, "math.decimal_mod",
                                          out_col);
    }

    // 5f. HUGEINT // HUGEINT and HUGEINT % HUGEINT
    if ((lname == "//" || lname == "%" || lname == "mod") && fn.children.size() == 2u &&
        fn.children[0] && fn.children[1] && fn.return_type.id() == LogicalTypeId::HUGEINT &&
        fn.children[0]->return_type.id() == LogicalTypeId::HUGEINT &&
        fn.children[1]->return_type.id() == LogicalTypeId::HUGEINT) {
        DeviceColumn l = EvaluateExprOnGpu(state, input, *fn.children[0], site);
        DeviceColumn r = EvaluateExprOnGpu(state, input, *fn.children[1], site);
        std::vector<const DeviceColumn *> args;
        args.push_back(&l);
        args.push_back(&r);
        char params[3] = {static_cast<char>((lname == "//") ? 0 : 1), 0,
                          static_cast<char>(TENZZA_DTYPE_I128)};
        return r7_ops::TryRunR7DynOpOnGpu(state, input,
                                          static_cast<uint8_t>(TENZZA_STR_DYN_CAST_EXT), args,
                                          params, 9u, fn.return_type, TENZZA_DTYPE_I128,
                                          "math.hugeint_div_mod", out_col);
    }

    return false;
}

// Single entrypoint called from EvaluateFunctionRecursiveOnGpu.
inline bool TryEvalR8OpsOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                              const BoundFunctionExpression &fn, const std::string &lname,
                              ExprLoweringSite site, DeviceColumn &out_col) {
    return TryEvalStringSliceAndListFusionsOnGpu(state, input, fn, lname, site, out_col) ||
           TryEvalEncodeAndSimilarityOnGpu(state, input, fn, lname, site, out_col) ||
           TryEvalTemporalExtOnGpu(state, input, fn, lname, site, out_col) ||
           TryEvalArithAndCompressExtOnGpu(state, input, fn, lname, site, out_col);
}

} // namespace r8_ops
} // namespace tenzza
} // namespace duckdb
