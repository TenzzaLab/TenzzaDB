// SPDX-License-Identifier: Apache-2.0
// Pure planner AST matcher for fused zero-intermediate GPU string chains (2-deep,
// 3-deep I64, and 1-pass LENGTH/STRLEN(REGEXP_REPLACE)). Strict -std=c++11.
// SC-12 pure planner/ header: ZERO includes of executor/.
#pragma once

#include "plan/func_alias_canonical.hpp"
#include "plan/substring_slice.hpp"
#include "planner/expr_program_lowerer.hpp"
#include "planner/regexp_literal.hpp"
#include "tenzza_string_api.h"

#include "duckdb/common/types/string_type.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/execution/expression_executor.hpp"
#include "duckdb/planner/expression/bound_case_expression.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"

#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace duckdb {
namespace tenzza {
namespace fused_chain_detail {

inline bool ExprHasRuntimeRefOrError(const Expression &expr) {
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF || cls == ExpressionClass::BOUND_REF ||
        cls == ExpressionClass::BOUND_PARAMETER || cls == ExpressionClass::BOUND_SUBQUERY ||
        cls == ExpressionClass::BOUND_AGGREGATE || cls == ExpressionClass::BOUND_WINDOW ||
        cls == ExpressionClass::BOUND_UNNEST) {
        return true;
    }
    if (cls == ExpressionClass::BOUND_FUNCTION &&
        CanonicalFuncName(expr.Cast<BoundFunctionExpression>()) == "error") {
        return true;
    }
    bool found = false;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (!found && ExprHasRuntimeRefOrError(child)) found = true;
    });
    return found;
}

inline bool TryEvalConstScalarOpt(ClientContext *client_opt, const Expression &expr, Value &val_out) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
        val_out = expr.Cast<BoundConstantExpression>().value;
        return true;
    }
    if (client_opt == nullptr || !expr.IsFoldable() || !expr.IsScalar() || expr.IsVolatile() ||
        expr.HasParameter() || expr.HasSubquery() || ExprHasRuntimeRefOrError(expr)) {
        return false;
    }
    return ExpressionExecutor::TryEvaluateScalar(*client_opt, expr, val_out);
}

inline bool TryExtractConstVarcharOpt(ClientContext *client_opt, const Expression &expr,
                                      bool &is_null, std::string &out_str) {
    if (expr_lower_detail::TryExtractConstVarchar(expr, is_null, out_str)) return true;
    Value v;
    if (!TryEvalConstScalarOpt(client_opt, expr, v)) return false;
    if (v.IsNull()) { is_null = true; out_str.clear(); return true; }
    if (v.type().id() != LogicalTypeId::VARCHAR) return false;
    is_null = false;
    out_str = StringValue::Get(v);
    return true;
}

inline bool TryExtractConstInt64Opt(ClientContext *client_opt, const Expression &expr,
                                    bool &is_null, int64_t &out_val) {
    if (expr_lower_detail::IsNullConstExpr(expr)) { is_null = true; out_val = 0LL; return true; }
    is_null = false;
    if (expr_lower_detail::TryExtractConstInt64(expr, out_val)) return true;
    Value v;
    if (!TryEvalConstScalarOpt(client_opt, expr, v)) return false;
    if (v.IsNull()) { is_null = true; out_val = 0LL; return true; }
    switch (v.type().id()) {
    case LogicalTypeId::TINYINT:   out_val = static_cast<int64_t>(TinyIntValue::Get(v)); return true;
    case LogicalTypeId::SMALLINT:  out_val = static_cast<int64_t>(SmallIntValue::Get(v)); return true;
    case LogicalTypeId::INTEGER:   out_val = static_cast<int64_t>(IntegerValue::Get(v)); return true;
    case LogicalTypeId::BIGINT:    out_val = BigIntValue::Get(v); return true;
    case LogicalTypeId::UTINYINT:  out_val = static_cast<int64_t>(UTinyIntValue::Get(v)); return true;
    case LogicalTypeId::USMALLINT: out_val = static_cast<int64_t>(USmallIntValue::Get(v)); return true;
    case LogicalTypeId::UINTEGER:  out_val = static_cast<int64_t>(UIntegerValue::Get(v)); return true;
    case LogicalTypeId::UBIGINT: {
        const uint64_t u = UBigIntValue::Get(v);
        if (u > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) return false;
        out_val = static_cast<int64_t>(u);
        return true;
    }
    default: return false;
    }
}

inline uint32_t TrimSideFlagsFromName(const std::string &lname, bool &is_trim_out) {
    is_trim_out = true;
    if (lname == "trim") return 3u;
    if (lname == "ltrim") return 1u;
    if (lname == "rtrim") return 2u;
    is_trim_out = false;
    return 0u;
}

inline bool IsBinVarchar(const Expression *e) {
    return e != nullptr && e->return_type.id() == LogicalTypeId::VARCHAR &&
           StringType::GetCollation(e->return_type).empty();
}

inline bool IsCaseFnName(const std::string &name, bool &is_upper_out) {
    if (name == "lower") { is_upper_out = false; return true; }
    if (name == "upper") { is_upper_out = true; return true; }
    return false;
}

inline const Expression *UnwrapSameTypeCast(const Expression *e) {
    while (e != nullptr && e->GetExpressionClass() == ExpressionClass::BOUND_CAST) {
        const BoundCastExpression &bce = e->Cast<BoundCastExpression>();
        if (!bce.child ||
            !(bce.return_type.id() == bce.child->return_type.id() ||
              bce.child->return_type.id() == LogicalTypeId::SQLNULL ||
              (bce.return_type.IsIntegral() && bce.child->return_type.IsIntegral()))) {
            break;
        }
        e = bce.child.get();
    }
    return e;
}

struct MatchedFusedChainSpec {
    const Expression *base_src;
    TenzzaFusedStringChainDesc desc;
    std::string arg0_store;
    std::string arg1_store;
    std::string rx_opts_store;
    TenzzaDType out_dtype;
    bool const_null_result;
    bool is_regexp_replace_len;
    bool rx_is_bytes;
    bool require_non_null_src;

    MatchedFusedChainSpec()
        : base_src(nullptr), out_dtype(TENZZA_DTYPE_VARCHAR), const_null_result(false),
          is_regexp_replace_len(false), rx_is_bytes(false), require_non_null_src(false) {
        std::memset(&desc, 0, sizeof(desc));
    }

    bool Finish(const Expression *src, uint32_t kind, bool null_res = false) {
        base_src = src;
        desc.chain_kind = kind;
        const_null_result = null_res;
        desc.arg0_bytes = arg0_store.empty() ? nullptr : reinterpret_cast<const uint8_t *>(arg0_store.data());
        desc.arg0_len = static_cast<uint32_t>(arg0_store.size());
        desc.arg1_bytes = arg1_store.empty() ? nullptr : reinterpret_cast<const uint8_t *>(arg1_store.data());
        desc.arg1_len = static_cast<uint32_t>(arg1_store.size());
        return true;
    }
};

// Matches DuckDB 1.3.0 SQL macro expansion of SPLIT_PART(s, delim, idx).
inline bool TryMatchSplitPartMacro(const BoundCaseExpression &ce, ClientContext *client_opt,
                                   bool allow_folded_when, const Expression *&base_out,
                                   std::string &delim_out, int64_t &idx_out,
                                   bool &folded_when_out) {
    folded_when_out = false;
    const Expression *else_u =
        allow_folded_when ? UnwrapSameTypeCast(ce.else_expr.get()) : ce.else_expr.get();
    if (ce.case_checks.size() != 1u || !ce.case_checks[0].when_expr ||
        !ce.case_checks[0].then_expr || else_u == nullptr ||
        !expr_lower_detail::IsNullConstExpr(*else_u)) {
        return false;
    }
    const Expression &t = *ce.case_checks[0].then_expr;
    if (t.GetExpressionClass() != ExpressionClass::BOUND_OPERATOR ||
        t.GetExpressionType() != ExpressionType::OPERATOR_COALESCE) return false;
    const BoundOperatorExpression &cop = t.Cast<BoundOperatorExpression>();
    if (cop.children.size() != 2u || !cop.children[0] || !cop.children[1]) return false;
    const Expression *c1 =
        allow_folded_when ? UnwrapSameTypeCast(cop.children[1].get()) : cop.children[1].get();
    bool cnull = false;
    std::string cempty;
    if (c1 == nullptr || !TryExtractConstVarcharOpt(client_opt, *c1, cnull, cempty) ||
        cnull || !cempty.empty() ||
        cop.children[0]->GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) return false;
    const BoundFunctionExpression &ext_fn = cop.children[0]->Cast<BoundFunctionExpression>();
    const std::string ext_name = CanonicalFuncName(ext_fn);
    if ((ext_name != "array_extract" && ext_name != "list_extract") ||
        ext_fn.children.size() != 2u || !ext_fn.children[0] || !ext_fn.children[1] ||
        ext_fn.children[0]->GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) return false;
    const BoundFunctionExpression &sp_fn = ext_fn.children[0]->Cast<BoundFunctionExpression>();
    const std::string sp_name = CanonicalFuncName(sp_fn);
    if ((sp_name != "string_split" && sp_name != "str_split" &&
         sp_name != "string_to_array" && sp_name != "split") ||
        sp_fn.children.size() != 2u || !sp_fn.children[0] || !sp_fn.children[1] ||
        !IsBinVarchar(sp_fn.children[0].get())) return false;
    const Expression *del_e =
        allow_folded_when ? UnwrapSameTypeCast(sp_fn.children[1].get()) : sp_fn.children[1].get();
    const Expression *idx_e =
        allow_folded_when ? UnwrapSameTypeCast(ext_fn.children[1].get()) : ext_fn.children[1].get();
    bool dn = false, in_null = false;
    if (del_e == nullptr || idx_e == nullptr ||
        !TryExtractConstVarcharOpt(client_opt, *del_e, dn, delim_out) ||
        !TryExtractConstInt64Opt(client_opt, *idx_e, in_null, idx_out) ||
        dn || in_null || idx_out == 0LL) return false;

    const Expression *w_root = ce.case_checks[0].when_expr.get();
    if (!allow_folded_when) {
        if (w_root->GetExpressionClass() != ExpressionClass::BOUND_OPERATOR ||
            w_root->GetExpressionType() != ExpressionType::OPERATOR_IS_NOT_NULL) return false;
        const BoundOperatorExpression &wop = w_root->Cast<BoundOperatorExpression>();
        if (wop.children.size() != 1u || !wop.children[0] ||
            !wop.children[0]->Equals(*sp_fn.children[0])) return false;
        base_out = sp_fn.children[0].get();
        return true;
    }
    if (w_root->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
        const Value &wv = w_root->Cast<BoundConstantExpression>().value;
        if (!wv.IsNull() && wv.type().id() == LogicalTypeId::BOOLEAN && wv.GetValue<bool>()) {
            folded_when_out = true;
            base_out = sp_fn.children[0].get();
            return true;
        }
    }
    std::vector<const Expression *> w_terms;
    if (w_root->GetExpressionClass() == ExpressionClass::BOUND_CONJUNCTION &&
        w_root->GetExpressionType() == ExpressionType::CONJUNCTION_AND) {
        const BoundConjunctionExpression &conj = w_root->Cast<BoundConjunctionExpression>();
        for (size_t ci = 0u; ci < conj.children.size(); ++ci) {
            if (conj.children[ci]) w_terms.push_back(conj.children[ci].get());
        }
    } else {
        w_terms.push_back(w_root);
    }
    bool matched_src = false;
    for (size_t ci = 0u; ci < w_terms.size(); ++ci) {
        const Expression *wt = w_terms[ci];
        if (wt->GetExpressionClass() != ExpressionClass::BOUND_OPERATOR ||
            wt->GetExpressionType() != ExpressionType::OPERATOR_IS_NOT_NULL) return false;
        const BoundOperatorExpression &wop = wt->Cast<BoundOperatorExpression>();
        if (wop.children.size() != 1u || !wop.children[0]) return false;
        if (wop.children[0]->Equals(*sp_fn.children[0])) {
            matched_src = true;
        } else {
            const Expression *cu = UnwrapSameTypeCast(wop.children[0].get());
            if (!cu || cu->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT ||
                cu->Cast<BoundConstantExpression>().value.IsNull()) return false;
        }
    }
    if (!matched_src) return false;
    base_out = sp_fn.children[0].get();
    return true;
}

inline bool CheckOptionalLikeEscape(const BoundFunctionExpression &fn, const std::string &pat,
                                    ClientContext *client_opt, bool &esc_null_out) {
    esc_null_out = false;
    if (fn.children.size() != 3u) return true;
    std::string esc_str;
    if (!fn.children[2] ||
        !TryExtractConstVarcharOpt(client_opt, *fn.children[2], esc_null_out, esc_str)) {
        return false;
    }
    return esc_null_out || esc_str.empty() ||
           (esc_str.size() == 1u && pat.find(esc_str[0]) == std::string::npos);
}

inline bool ExtractTrimCharsArg(const BoundFunctionExpression &trim_fn, ClientContext *client_opt,
                                bool &has_chars_out, bool &chars_null_out, std::string &chars_out) {
    has_chars_out = false;
    chars_null_out = false;
    if (trim_fn.children.size() == 1u) return true;
    if (trim_fn.children.size() == 2u && IsBinVarchar(trim_fn.children[1].get()) &&
        TryExtractConstVarcharOpt(client_opt, *trim_fn.children[1], chars_null_out, chars_out)) {
        has_chars_out = true;
        return true;
    }
    return false;
}

inline uint32_t MatchSliceMode(const std::string &lname, uint32_t like_mode) {
    if (lname == "contains") return 1u;
    if (lname == "prefix") return 2u;
    if (lname == "suffix") return 3u;
    return like_mode;
}

inline bool MatchFusedStringChain(ClientContext *client_opt, const BoundFunctionExpression &fn,
                                  MatchedFusedChainSpec &out) {
    out = MatchedFusedChainSpec();
    const std::string lname = CanonicalFuncName(fn);

    // 1. LENGTH / STRLEN wrapping SPLIT_PART macro, 3-deep CASE+TRIM / TRIM+CASE,
    //    REGEXP_REPLACE, SPLIT_PART, or 2-deep TRIM / REPLACE / SUBSTR / LEFT / RIGHT / CASE.
    if ((lname == "length" || lname == "strlen" || lname == "octet_length") &&
        fn.children.size() == 1u && IsBinVarchar(fn.children[0].get())) {
        const bool is_bytes = (lname != "length");
        out.out_dtype = TENZZA_DTYPE_I64;

        if (fn.children[0]->GetExpressionClass() == ExpressionClass::BOUND_CASE) {
            const Expression *base = nullptr;
            int64_t idx_v = 0LL;
            bool folded = false;
            if (!TryMatchSplitPartMacro(fn.children[0]->Cast<BoundCaseExpression>(), client_opt,
                                        true, base, out.arg0_store, idx_v, folded)) return false;
            out.require_non_null_src = folded;
            out.desc.slice_mode = is_bytes ? 2u : 1u;
            out.desc.start_pos = idx_v;
            return out.Finish(base, TENZZA_STR_CHAIN_SLICE_SPLIT_PART);
        }
        if (fn.children[0]->GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) return false;
        const BoundFunctionExpression &inner = fn.children[0]->Cast<BoundFunctionExpression>();
        const std::string iname = CanonicalFuncName(inner);

        bool is_trim = false;
        const uint32_t tflags = TrimSideFlagsFromName(iname, is_trim);
        if (is_trim && (inner.children.size() == 1u || inner.children.size() == 2u) &&
            IsBinVarchar(inner.children[0].get())) {
            bool has_case = false, inner_up = false, has_chars = false, cn = false;
            const Expression *base = inner.children[0].get();
            if (base->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
                const BoundFunctionExpression &mid = base->Cast<BoundFunctionExpression>();
                if (IsCaseFnName(CanonicalFuncName(mid), inner_up) && mid.children.size() == 1u &&
                    IsBinVarchar(mid.children[0].get())) {
                    has_case = true;
                    base = mid.children[0].get();
                }
            }
            if (!ExtractTrimCharsArg(inner, client_opt, has_chars, cn, out.arg0_store)) return false;
            out.desc.trim_side_flags = tflags;
            static const uint32_t kKind[2][2][3] = {
                {{TENZZA_STR_CHAIN_LENGTH_TRIM_WS, TENZZA_STR_CHAIN_LENGTH_TRIM_WS_LOWER,
                  TENZZA_STR_CHAIN_LENGTH_TRIM_WS_UPPER},
                 {TENZZA_STR_CHAIN_LENGTH_TRIM_CHARS, TENZZA_STR_CHAIN_LENGTH_TRIM_CHARS_LOWER,
                  TENZZA_STR_CHAIN_LENGTH_TRIM_CHARS_UPPER}},
                {{TENZZA_STR_CHAIN_STRLEN_TRIM_WS, TENZZA_STR_CHAIN_STRLEN_TRIM_WS_LOWER,
                  TENZZA_STR_CHAIN_STRLEN_TRIM_WS_UPPER},
                 {TENZZA_STR_CHAIN_STRLEN_TRIM_CHARS, TENZZA_STR_CHAIN_STRLEN_TRIM_CHARS_LOWER,
                  TENZZA_STR_CHAIN_STRLEN_TRIM_CHARS_UPPER}},
            };
            const int ci = has_case ? (inner_up ? 2 : 1) : 0;
            return out.Finish(base, kKind[is_bytes ? 1 : 0][has_chars ? 1 : 0][ci], cn);
        }

        if (iname == "regexp_replace" &&
            (inner.children.size() == 3u || inner.children.size() == 4u)) {
            for (size_t i = 0u; i < inner.children.size(); ++i) {
                if (!IsBinVarchar(inner.children[i].get())) return false;
            }
            bool p_null = false, r_null = false, o_null = false;
            std::string pat, rew, opts;
            if (!TryExtractConstVarcharOpt(client_opt, *inner.children[1], p_null, pat) ||
                !TryExtractConstVarcharOpt(client_opt, *inner.children[2], r_null, rew) ||
                (inner.children.size() == 4u &&
                 !TryExtractConstVarcharOpt(client_opt, *inner.children[3], o_null, opts))) return false;
            out.base_src = inner.children[0].get();
            out.is_regexp_replace_len = true;
            out.rx_is_bytes = is_bytes;
            if (p_null || r_null || o_null) { out.const_null_result = true; return true; }
            std::string fail_reason;
            if (!ValidateGeneralRegexpReplace(pat, rew, opts, fail_reason)) return false;
            out.arg0_store = pat;
            out.arg1_store = rew;
            out.rx_opts_store = opts;
            return true;
        }

        if (iname == "replace" && inner.children.size() == 3u &&
            IsBinVarchar(inner.children[0].get()) &&
            inner.children[1] && inner.children[1]->return_type.id() == LogicalTypeId::VARCHAR &&
            inner.children[2] && inner.children[2]->return_type.id() == LogicalTypeId::VARCHAR) {
            bool fn_null = false, tn_null = false;
            if (!TryExtractConstVarcharOpt(client_opt, *inner.children[1], fn_null, out.arg0_store) ||
                !TryExtractConstVarcharOpt(client_opt, *inner.children[2], tn_null, out.arg1_store)) {
                return false;
            }
            return out.Finish(inner.children[0].get(),
                              is_bytes ? TENZZA_STR_CHAIN_STRLEN_REPLACE : TENZZA_STR_CHAIN_LENGTH_REPLACE,
                              fn_null || tn_null);
        }
        if (iname == "substring" && (inner.children.size() == 2u || inner.children.size() == 3u) &&
            IsBinVarchar(inner.children[0].get()) && inner.children[1]) {
            bool sn = false, ln = false;
            int64_t sp = 1LL, sl = -1LL;
            if (!TryExtractConstInt64Opt(client_opt, *inner.children[1], sn, sp) ||
                (inner.children.size() == 3u &&
                 (!inner.children[2] || !TryExtractConstInt64Opt(client_opt, *inner.children[2], ln, sl)))) {
                return false;
            }
            if (!sn && !ln && !NormalizeSubstringSlice(inner, sp, sl)) return false;
            out.desc.start_pos = sp;
            out.desc.slice_len = (inner.children.size() == 2u) ? -1LL : sl;
            return out.Finish(inner.children[0].get(),
                              is_bytes ? TENZZA_STR_CHAIN_STRLEN_SUBSTR : TENZZA_STR_CHAIN_LENGTH_SUBSTR,
                              sn || ln);
        }
        if (iname == "split_part" && inner.children.size() == 3u &&
            IsBinVarchar(inner.children[0].get()) && inner.children[1] && inner.children[2]) {
            bool dn = false, in_null = false;
            int64_t idx_v = 0LL;
            if (!TryExtractConstVarcharOpt(client_opt, *inner.children[1], dn, out.arg0_store) ||
                !TryExtractConstInt64Opt(client_opt, *inner.children[2], in_null, idx_v) ||
                dn || in_null || idx_v == 0LL) return false;
            out.desc.slice_mode = is_bytes ? 2u : 1u;
            out.desc.start_pos = idx_v;
            return out.Finish(inner.children[0].get(), TENZZA_STR_CHAIN_SLICE_SPLIT_PART);
        }
        if ((iname == "left" || iname == "right") && inner.children.size() == 2u &&
            IsBinVarchar(inner.children[0].get()) && inner.children[1]) {
            bool nn = false;
            int64_t nv = 0LL;
            if (!TryExtractConstInt64Opt(client_opt, *inner.children[1], nn, nv)) return false;
            out.desc.slice_mode = (iname == "left") ? 1u : 2u;
            out.desc.slice_len = nv;
            return out.Finish(inner.children[0].get(),
                              is_bytes ? TENZZA_STR_CHAIN_STRLEN_SUBSTR : TENZZA_STR_CHAIN_LENGTH_SUBSTR,
                              nn);
        }

        bool up = false;
        if (IsCaseFnName(iname, up) && inner.children.size() == 1u &&
            IsBinVarchar(inner.children[0].get())) {
            if (inner.children[0]->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
                const BoundFunctionExpression &mid = inner.children[0]->Cast<BoundFunctionExpression>();
                bool mid_trim = false, has_chars = false, cn = false;
                const uint32_t mtflags = TrimSideFlagsFromName(CanonicalFuncName(mid), mid_trim);
                if (mid_trim && !mid.children.empty() && IsBinVarchar(mid.children[0].get()) &&
                    ExtractTrimCharsArg(mid, client_opt, has_chars, cn, out.arg0_store)) {
                    out.desc.trim_side_flags = mtflags;
                    static const uint32_t kCT[2][2][2] = {
                        {{TENZZA_STR_CHAIN_LENGTH_LOWER_TRIM_WS, TENZZA_STR_CHAIN_LENGTH_UPPER_TRIM_WS},
                         {TENZZA_STR_CHAIN_LENGTH_LOWER_TRIM_CHARS, TENZZA_STR_CHAIN_LENGTH_UPPER_TRIM_CHARS}},
                        {{TENZZA_STR_CHAIN_STRLEN_LOWER_TRIM_WS, TENZZA_STR_CHAIN_STRLEN_UPPER_TRIM_WS},
                         {TENZZA_STR_CHAIN_STRLEN_LOWER_TRIM_CHARS, TENZZA_STR_CHAIN_STRLEN_UPPER_TRIM_CHARS}},
                    };
                    return out.Finish(mid.children[0].get(),
                                      kCT[is_bytes ? 1 : 0][has_chars ? 1 : 0][up ? 1 : 0], cn);
                }
            }
            return out.Finish(
                inner.children[0].get(),
                is_bytes ? (up ? TENZZA_STR_CHAIN_STRLEN_UPPER : TENZZA_STR_CHAIN_STRLEN_LOWER)
                         : (up ? TENZZA_STR_CHAIN_LENGTH_UPPER : TENZZA_STR_CHAIN_LENGTH_LOWER));
        }
        return false;
    }

    // 2. LOWER/UPPER([TRIM_WS](s)) or REPLACE(s, from, to) {LIKE, !LIKE, contains, prefix, suffix}
    const bool is_match = ((lname == "~~" || lname == "!~~") && fn.children.size() == 2u) ||
                          ((lname == "like_escape" || lname == "not_like_escape") && fn.children.size() == 3u) ||
                          ((lname == "contains" || lname == "prefix" || lname == "suffix") && fn.children.size() == 2u);
    if (is_match && IsBinVarchar(fn.children[0].get()) && fn.children[1] &&
        fn.children[0]->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
        const BoundFunctionExpression &inner = fn.children[0]->Cast<BoundFunctionExpression>();
        const std::string iname = CanonicalFuncName(inner);
        bool up = false;
        uint32_t tflags = 0u;
        const Expression *base_expr = nullptr;
        if (IsCaseFnName(iname, up) && inner.children.size() == 1u &&
            IsBinVarchar(inner.children[0].get())) {
            base_expr = inner.children[0].get();
            if (base_expr->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
                const BoundFunctionExpression &mid = base_expr->Cast<BoundFunctionExpression>();
                bool mid_trim = false;
                const uint32_t mf = TrimSideFlagsFromName(CanonicalFuncName(mid), mid_trim);
                if (mid_trim && mid.children.size() == 1u && IsBinVarchar(mid.children[0].get())) {
                    tflags = mf;
                    base_expr = mid.children[0].get();
                }
            }
        } else {
            bool outer_trim = false;
            const uint32_t mf = TrimSideFlagsFromName(iname, outer_trim);
            if (outer_trim && inner.children.size() == 1u && IsBinVarchar(inner.children[0].get()) &&
                inner.children[0]->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
                const BoundFunctionExpression &mid = inner.children[0]->Cast<BoundFunctionExpression>();
                if (IsCaseFnName(CanonicalFuncName(mid), up) && mid.children.size() == 1u &&
                    IsBinVarchar(mid.children[0].get())) {
                    tflags = mf;
                    base_expr = mid.children[0].get();
                }
            }
        }
        const uint8_t negated = (lname == "!~~" || lname == "not_like_escape") ? 1u : 0u;
        if (base_expr != nullptr) {
            bool pat_null = false, esc_null = false;
            if (!TryExtractConstVarcharOpt(client_opt, *fn.children[1], pat_null, out.arg0_store) ||
                !CheckOptionalLikeEscape(fn, out.arg0_store, client_opt, esc_null)) return false;
            out.out_dtype = TENZZA_DTYPE_BOOL;
            out.desc.trim_side_flags = tflags;
            out.desc.slice_mode = MatchSliceMode(lname, 0u);
            out.desc.negated = negated;
            return out.Finish(base_expr, up ? TENZZA_STR_CHAIN_UPPER_LIKE : TENZZA_STR_CHAIN_LOWER_LIKE,
                              pat_null || esc_null);
        }
        if (iname == "replace" && inner.children.size() == 3u &&
            IsBinVarchar(inner.children[0].get()) &&
            inner.children[1] && inner.children[1]->return_type.id() == LogicalTypeId::VARCHAR &&
            inner.children[2] && inner.children[2]->return_type.id() == LogicalTypeId::VARCHAR) {
            bool fn_null = false, tn_null = false, pat_null = false, esc_null = false;
            std::string from_s, to_s, pat_s;
            if (!TryExtractConstVarcharOpt(client_opt, *inner.children[1], fn_null, from_s) ||
                !TryExtractConstVarcharOpt(client_opt, *inner.children[2], tn_null, to_s) ||
                !TryExtractConstVarcharOpt(client_opt, *fn.children[1], pat_null, pat_s) ||
                !CheckOptionalLikeEscape(fn, pat_s, client_opt, esc_null)) return false;
            out.out_dtype = TENZZA_DTYPE_BOOL;
            out.arg0_store = from_s + to_s;
            out.arg1_store = pat_s;
            out.desc.start_pos = static_cast<int64_t>(from_s.size());
            out.desc.slice_mode = MatchSliceMode(lname, 4u);
            out.desc.negated = negated;
            return out.Finish(inner.children[0].get(), TENZZA_STR_CHAIN_REPLACE_MATCH,
                              fn_null || tn_null || pat_null || esc_null);
        }
        return false;
    }

    if (!IsBinVarchar(&fn) || fn.children.empty() || !IsBinVarchar(fn.children[0].get()) ||
        fn.children[0]->GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) return false;
    const BoundFunctionExpression &inner = fn.children[0]->Cast<BoundFunctionExpression>();

    // 3. LOWER/UPPER(TRIM(s [, chars]))
    bool outer_up = false;
    if (IsCaseFnName(lname, outer_up) && fn.children.size() == 1u) {
        bool is_trim = false, has_chars = false, cn = false;
        const uint32_t tflags = TrimSideFlagsFromName(CanonicalFuncName(inner), is_trim);
        if (is_trim && !inner.children.empty() && IsBinVarchar(inner.children[0].get()) &&
            ExtractTrimCharsArg(inner, client_opt, has_chars, cn, out.arg0_store)) {
            out.desc.trim_side_flags = tflags;
            return out.Finish(
                inner.children[0].get(),
                !has_chars ? (outer_up ? TENZZA_STR_CHAIN_UPPER_TRIM_WS : TENZZA_STR_CHAIN_LOWER_TRIM_WS)
                           : (outer_up ? TENZZA_STR_CHAIN_UPPER_TRIM_CHARS : TENZZA_STR_CHAIN_LOWER_TRIM_CHARS),
                cn);
        }
        return false;
    }

    // 4. TRIM(LOWER/UPPER(s) [, chars])
    bool outer_is_trim = false;
    const uint32_t outer_tflags = TrimSideFlagsFromName(lname, outer_is_trim);
    if (outer_is_trim && (fn.children.size() == 1u || fn.children.size() == 2u)) {
        bool up = false, has_chars = false, cn = false;
        if (IsCaseFnName(CanonicalFuncName(inner), up) && inner.children.size() == 1u &&
            IsBinVarchar(inner.children[0].get()) &&
            ExtractTrimCharsArg(fn, client_opt, has_chars, cn, out.arg0_store)) {
            out.desc.trim_side_flags = outer_tflags;
            return out.Finish(
                inner.children[0].get(),
                !has_chars ? (up ? TENZZA_STR_CHAIN_UPPER_TRIM_WS : TENZZA_STR_CHAIN_LOWER_TRIM_WS)
                           : (up ? TENZZA_STR_CHAIN_TRIM_CHARS_UPPER : TENZZA_STR_CHAIN_TRIM_CHARS_LOWER),
                cn);
        }
        return false;
    }

    // 5. LEFT(TRIM(s [, chars]), const_n)
    if (lname == "left" && fn.children.size() == 2u && fn.children[1]) {
        bool is_trim = false, nn = false, has_chars = false, cn = false;
        int64_t nv = 0LL;
        const uint32_t tflags = TrimSideFlagsFromName(CanonicalFuncName(inner), is_trim);
        if (is_trim && !inner.children.empty() && IsBinVarchar(inner.children[0].get()) &&
            TryExtractConstInt64Opt(client_opt, *fn.children[1], nn, nv) &&
            ExtractTrimCharsArg(inner, client_opt, has_chars, cn, out.arg0_store)) {
            out.desc.trim_side_flags = tflags;
            out.desc.slice_len = nv;
            return out.Finish(
                inner.children[0].get(),
                has_chars ? TENZZA_STR_CHAIN_LEFT_TRIM_CHARS : TENZZA_STR_CHAIN_LEFT_TRIM_WS,
                nn || cn);
        }
    }
    return false;
}

inline bool MatchFusedStringComparison(ClientContext *client_opt,
                                       const BoundComparisonExpression &cmp,
                                       MatchedFusedChainSpec &out) {
    out = MatchedFusedChainSpec();
    const ExpressionType et = cmp.GetExpressionType();
    if ((et != ExpressionType::COMPARE_EQUAL && et != ExpressionType::COMPARE_NOTEQUAL) ||
        !IsBinVarchar(cmp.left.get()) || !IsBinVarchar(cmp.right.get())) return false;
    auto is_cand = [](const Expression &e) -> bool {
        return e.GetExpressionClass() == ExpressionClass::BOUND_FUNCTION ||
               e.GetExpressionClass() == ExpressionClass::BOUND_CASE;
    };
    const Expression *lhs_side = nullptr;
    bool rhs_null = false;
    std::string rhs_str;
    if (is_cand(*cmp.left) && TryExtractConstVarcharOpt(client_opt, *cmp.right, rhs_null, rhs_str)) {
        lhs_side = cmp.left.get();
    } else if (is_cand(*cmp.right) && TryExtractConstVarcharOpt(client_opt, *cmp.left, rhs_null, rhs_str)) {
        lhs_side = cmp.right.get();
    } else {
        return false;
    }

    out.out_dtype = TENZZA_DTYPE_BOOL;
    out.desc.negated = (et == ExpressionType::COMPARE_NOTEQUAL) ? 1u : 0u;

    if (lhs_side->GetExpressionClass() == ExpressionClass::BOUND_CASE) {
        const Expression *base = nullptr;
        int64_t idx_v = 0LL;
        bool folded = false;
        if (!TryMatchSplitPartMacro(lhs_side->Cast<BoundCaseExpression>(), client_opt, false, base,
                                    out.arg0_store, idx_v, folded)) return false;
        out.desc.start_pos = idx_v;
        out.arg1_store = rhs_str;
        return out.Finish(base, TENZZA_STR_CHAIN_SPLIT_PART_EQ, rhs_null);
    }

    const BoundFunctionExpression &fn = lhs_side->Cast<BoundFunctionExpression>();
    const std::string lname = CanonicalFuncName(fn);

    bool is_trim = false;
    const uint32_t tflags = TrimSideFlagsFromName(lname, is_trim);
    if (is_trim && !fn.children.empty() && IsBinVarchar(fn.children[0].get())) {
        bool has_chars = false, cn = false;
        if (!ExtractTrimCharsArg(fn, client_opt, has_chars, cn, out.arg0_store)) return false;
        out.desc.trim_side_flags = tflags;
        out.desc.slice_mode = has_chars ? 1u : 0u;
        (has_chars ? out.arg1_store : out.arg0_store) = rhs_str;
        return out.Finish(fn.children[0].get(), TENZZA_STR_CHAIN_TRIM_EQ, rhs_null || cn);
    }
    if ((lname == "left" || lname == "right") && fn.children.size() == 2u &&
        IsBinVarchar(fn.children[0].get()) && fn.children[1]) {
        bool kn = false;
        int64_t kv = 0LL;
        if (!TryExtractConstInt64Opt(client_opt, *fn.children[1], kn, kv)) return false;
        out.desc.slice_mode = (lname == "left") ? 1u : 2u;
        out.desc.slice_len = kv;
        out.arg0_store = rhs_str;
        return out.Finish(fn.children[0].get(), TENZZA_STR_CHAIN_SLICE_EQ, rhs_null || kn);
    }
    if (lname == "substring" && (fn.children.size() == 2u || fn.children.size() == 3u) &&
        IsBinVarchar(fn.children[0].get()) && fn.children[1]) {
        bool pn = false, ln = false;
        int64_t pv = 0LL, lv = std::numeric_limits<int64_t>::max();
        if (!TryExtractConstInt64Opt(client_opt, *fn.children[1], pn, pv) ||
            (fn.children.size() == 3u &&
             (!fn.children[2] || !TryExtractConstInt64Opt(client_opt, *fn.children[2], ln, lv)))) {
            return false;
        }
        if (!pn && !ln && !NormalizeSubstringSlice(fn, pv, lv)) return false;
        out.desc.start_pos = pv;
        out.desc.slice_len = lv;
        out.arg0_store = rhs_str;
        return out.Finish(fn.children[0].get(), TENZZA_STR_CHAIN_SLICE_EQ, rhs_null || pn || ln);
    }
    if (lname == "split_part" && fn.children.size() == 3u && IsBinVarchar(fn.children[0].get()) &&
        fn.children[1] && fn.children[1]->return_type.id() == LogicalTypeId::VARCHAR &&
        fn.children[2]) {
        bool dn = false, in_null = false;
        int64_t idx_v = 0LL;
        if (!TryExtractConstVarcharOpt(client_opt, *fn.children[1], dn, out.arg0_store) ||
            !TryExtractConstInt64Opt(client_opt, *fn.children[2], in_null, idx_v)) return false;
        out.desc.start_pos = idx_v;
        out.arg1_store = rhs_str;
        return out.Finish(fn.children[0].get(), TENZZA_STR_CHAIN_SPLIT_PART_EQ,
                          rhs_null || dn || in_null);
    }
    if (lname == "replace" && fn.children.size() == 3u && IsBinVarchar(fn.children[0].get()) &&
        fn.children[1] && fn.children[1]->return_type.id() == LogicalTypeId::VARCHAR &&
        fn.children[2] && fn.children[2]->return_type.id() == LogicalTypeId::VARCHAR) {
        bool fn_null = false, tn_null = false;
        std::string from_s, to_s;
        if (!TryExtractConstVarcharOpt(client_opt, *fn.children[1], fn_null, from_s) ||
            !TryExtractConstVarcharOpt(client_opt, *fn.children[2], tn_null, to_s)) return false;
        out.arg0_store = from_s + to_s;
        out.arg1_store = rhs_str;
        out.desc.start_pos = static_cast<int64_t>(from_s.size());
        return out.Finish(fn.children[0].get(), TENZZA_STR_CHAIN_REPLACE_MATCH,
                          rhs_null || fn_null || tn_null);
    }
    return false;
}

} // namespace fused_chain_detail
} // namespace tenzza
} // namespace duckdb
