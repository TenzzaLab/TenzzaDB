// SPDX-License-Identifier: Apache-2.0
// AST matcher for fused zero-intermediate GPU string chains (2-deep, 3-deep I64,
// and 1-pass LENGTH/STRLEN(REGEXP_REPLACE)).
// Strict -std=c++11.
#pragma once

#include "planner/func_alias_canonical.hpp"
#include "planner/regexp_literal.hpp"
#include "executor/expr_eval.hpp"
#include "tenzza_string_api.h"

#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/string_type.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_case_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"

#include <cstring>
#include <string>

namespace duckdb {
namespace tenzza {
namespace fused_chain_detail {

inline uint32_t TrimSideFlagsFromName(const std::string &lname, bool &is_trim_out) {
    is_trim_out = true;
    if (lname == "trim" || lname == "btrim") return 3u;
    if (lname == "ltrim") return 1u;
    if (lname == "rtrim") return 2u;
    is_trim_out = false;
    return 0u;
}

inline bool HasBinaryCollation(const LogicalType &t) {
    return t.id() != LogicalTypeId::VARCHAR || StringType::GetCollation(t).empty();
}

inline bool IsCaseFnName(const std::string &name, bool &is_upper_out) {
    if (name == "lower" || name == "lcase") {
        is_upper_out = false;
        return true;
    }
    if (name == "upper" || name == "ucase") {
        is_upper_out = true;
        return true;
    }
    return false;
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

typedef bool (*ExtractConstStrFn)(ClientContext &, const Expression &, bool &, std::string &);
typedef bool (*ExtractConstI64Fn)(ClientContext &, const Expression &, bool &, int64_t &);

// Matches fused zero-intermediate string chains (2-deep, 3-deep I64, and 1-pass
// LENGTH/STRLEN(REGEXP_REPLACE)). When `client_opt` is non-null, folds constant scalar
// expressions; when null (plan-time shape check), uses pure AST constants.
inline bool MatchFusedStringChain(ClientContext *client_opt, const BoundFunctionExpression &fn,
                                  MatchedFusedChainSpec &out,
                                  ExtractConstStrFn extract_str_fn,
                                  ExtractConstI64Fn extract_i64_fn) {
    out = MatchedFusedChainSpec();
    const std::string lname = CanonicalizeDuckDbFuncName(fn.function.name);
    auto get_const_str = [&](const Expression &e, bool &is_null, std::string &val) -> bool {
        if (client_opt != nullptr && extract_str_fn != nullptr) {
            return extract_str_fn(*client_opt, e, is_null, val);
        }
        return expr_lower_detail::TryExtractConstVarchar(e, is_null, val);
    };
    auto get_const_i64 = [&](const Expression &e, bool &is_null, int64_t &val) -> bool {
        if (client_opt != nullptr && extract_i64_fn != nullptr) {
            return extract_i64_fn(*client_opt, e, is_null, val);
        }
        is_null = false;
        if (expr_lower_detail::IsNullConstExpr(e)) {
            is_null = true;
            val = 0LL;
            return true;
        }
        return expr_lower_detail::TryExtractConstInt64(e, val);
    };

    // 0b. LENGTH / STRLEN wrapping DuckDB 1.3.0's SQL macro expansion of SPLIT_PART(s, delim, idx):
    //     CASE WHEN (s IS NOT NULL [AND const IS NOT NULL ...])
    //          THEN COALESCE(array_extract(string_split(s, delim), idx), '') ELSE NULL END
    if ((lname == "length" || lname == "char_length" || lname == "character_length" ||
         lname == "strlen" || lname == "octet_length") &&
        fn.children.size() == 1u && fn.children[0] &&
        fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
        fn.children[0]->GetExpressionClass() == ExpressionClass::BOUND_CASE &&
        HasBinaryCollation(fn.children[0]->return_type)) {
        const bool is_bytes = (lname == "strlen" || lname == "octet_length");
        const BoundCaseExpression &ce = fn.children[0]->Cast<BoundCaseExpression>();
        auto unwrap_same_type_cast = [](const Expression *e) -> const Expression * {
            while (e != nullptr && e->GetExpressionClass() == ExpressionClass::BOUND_CAST) {
                const BoundCastExpression &bce = e->Cast<BoundCastExpression>();
                if (!bce.child) break;
                if (bce.return_type.id() == bce.child->return_type.id() ||
                    bce.child->return_type.id() == LogicalTypeId::SQLNULL ||
                    (bce.return_type.IsIntegral() && bce.child->return_type.IsIntegral())) {
                    e = bce.child.get();
                } else {
                    break;
                }
            }
            return e;
        };
        const Expression *else_u = unwrap_same_type_cast(ce.else_expr.get());
        if (ce.case_checks.size() == 1u && ce.case_checks[0].when_expr &&
            ce.case_checks[0].then_expr && else_u != nullptr &&
            expr_lower_detail::IsNullConstExpr(*else_u)) {
            const Expression &t = *ce.case_checks[0].then_expr;
            if (t.GetExpressionClass() == ExpressionClass::BOUND_OPERATOR &&
                t.GetExpressionType() == ExpressionType::OPERATOR_COALESCE) {
                const BoundOperatorExpression &cop = t.Cast<BoundOperatorExpression>();
                const Expression *c1_u =
                    (cop.children.size() == 2u) ? unwrap_same_type_cast(cop.children[1].get()) : nullptr;
                bool cnull = false;
                std::string cempty;
                if (cop.children.size() == 2u && cop.children[0] && c1_u != nullptr &&
                    get_const_str(*c1_u, cnull, cempty) && !cnull && cempty.empty() &&
                    cop.children[0]->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
                    const BoundFunctionExpression &ext_fn =
                        cop.children[0]->Cast<BoundFunctionExpression>();
                    const std::string ext_name = CanonicalizeDuckDbFuncName(ext_fn.function.name);
                    if ((ext_name == "array_extract" || ext_name == "list_extract") &&
                        ext_fn.children.size() == 2u && ext_fn.children[0] && ext_fn.children[1] &&
                        ext_fn.children[0]->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
                        const BoundFunctionExpression &sp_fn =
                            ext_fn.children[0]->Cast<BoundFunctionExpression>();
                        const std::string sp_name = CanonicalizeDuckDbFuncName(sp_fn.function.name);
                        const Expression *idx_u = unwrap_same_type_cast(ext_fn.children[1].get());
                        const Expression *del_u =
                            (sp_fn.children.size() == 2u) ? unwrap_same_type_cast(sp_fn.children[1].get()) : nullptr;
                        bool dn = false, in_null = false;
                        int64_t idx_v = 0LL;
                        if ((sp_name == "string_split" || sp_name == "str_split" ||
                             sp_name == "string_to_array" || sp_name == "split") &&
                            sp_fn.children.size() == 2u && sp_fn.children[0] && del_u != nullptr &&
                            idx_u != nullptr &&
                            sp_fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
                            HasBinaryCollation(sp_fn.children[0]->return_type) &&
                            get_const_str(*del_u, dn, out.arg0_store) &&
                            get_const_i64(*idx_u, in_null, idx_v) &&
                            !dn && !in_null && idx_v != 0LL) {
                            std::vector<const Expression *> w_terms;
                            const Expression *w_root = ce.case_checks[0].when_expr.get();
                            bool folded_true_when = false;
                            if (w_root->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
                                const Value &wv = w_root->Cast<BoundConstantExpression>().value;
                                if (!wv.IsNull() && wv.type().id() == LogicalTypeId::BOOLEAN &&
                                    wv.GetValue<bool>()) {
                                    folded_true_when = true;
                                }
                            }
                            if (!folded_true_when &&
                                w_root->GetExpressionClass() == ExpressionClass::BOUND_CONJUNCTION &&
                                w_root->GetExpressionType() == ExpressionType::CONJUNCTION_AND) {
                                const BoundConjunctionExpression &conj =
                                    w_root->Cast<BoundConjunctionExpression>();
                                for (size_t ci = 0u; ci < conj.children.size(); ++ci) {
                                    if (conj.children[ci]) w_terms.push_back(conj.children[ci].get());
                                }
                            } else if (!folded_true_when) {
                                w_terms.push_back(w_root);
                            }
                            bool when_ok = folded_true_when || !w_terms.empty();
                            bool matched_src = folded_true_when;
                            for (size_t ci = 0u; when_ok && ci < w_terms.size(); ++ci) {
                                const Expression *wt = w_terms[ci];
                                if (wt->GetExpressionClass() != ExpressionClass::BOUND_OPERATOR ||
                                    wt->GetExpressionType() != ExpressionType::OPERATOR_IS_NOT_NULL) {
                                    when_ok = false;
                                    break;
                                }
                                const BoundOperatorExpression &wop = wt->Cast<BoundOperatorExpression>();
                                if (wop.children.size() != 1u || !wop.children[0]) {
                                    when_ok = false;
                                    break;
                                }
                                if (wop.children[0]->Equals(*sp_fn.children[0])) {
                                    matched_src = true;
                                } else {
                                    const Expression *cu = unwrap_same_type_cast(wop.children[0].get());
                                    if (!cu || cu->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT ||
                                        cu->Cast<BoundConstantExpression>().value.IsNull()) {
                                        when_ok = false;
                                        break;
                                    }
                                }
                            }
                            if (when_ok && matched_src) {
                                out.base_src = sp_fn.children[0].get();
                                out.out_dtype = TENZZA_DTYPE_I64;
                                out.require_non_null_src = folded_true_when;
                                out.desc.chain_kind = TENZZA_STR_CHAIN_SLICE_SPLIT_PART;
                                out.desc.slice_mode = is_bytes ? 2u : 1u;
                                out.desc.start_pos = idx_v;
                                out.SyncPtrs();
                                return true;
                            }
                        }
                    }
                }
            }
        }
    }

    // 1. LENGTH / STRLEN wrapping 3-deep CASE+TRIM / TRIM+CASE, REGEXP_REPLACE,
    //    SPLIT_PART, or 2-deep TRIM / REPLACE / SUBSTR / LEFT / RIGHT / LOWER / UPPER.
    if ((lname == "length" || lname == "char_length" || lname == "character_length" ||
         lname == "strlen" || lname == "octet_length") &&
        fn.children.size() == 1u && fn.children[0] &&
        fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
        fn.children[0]->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
        if (!HasBinaryCollation(fn.children[0]->return_type)) return false;
        const bool is_bytes = (lname == "strlen" || lname == "octet_length");
        const BoundFunctionExpression &inner = fn.children[0]->Cast<BoundFunctionExpression>();
        const std::string iname = CanonicalizeDuckDbFuncName(inner.function.name);
        out.out_dtype = TENZZA_DTYPE_I64;

        // 1a. LENGTH/STRLEN(TRIM_*(...)) — check 3-deep TRIM(CASE(base)) first, then 2-deep TRIM(base).
        bool is_trim = false;
        const uint32_t tflags = TrimSideFlagsFromName(iname, is_trim);
        if (is_trim && (inner.children.size() == 1u || inner.children.size() == 2u) &&
            inner.children[0] && inner.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
            HasBinaryCollation(inner.children[0]->return_type)) {
            bool has_inner_case = false;
            bool inner_up = false;
            const Expression *case_base = nullptr;
            if (inner.children[0]->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
                const BoundFunctionExpression &mid =
                    inner.children[0]->Cast<BoundFunctionExpression>();
                const std::string mname = CanonicalizeDuckDbFuncName(mid.function.name);
                if (IsCaseFnName(mname, inner_up) && mid.children.size() == 1u && mid.children[0] &&
                    mid.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
                    HasBinaryCollation(mid.children[0]->return_type)) {
                    has_inner_case = true;
                    case_base = mid.children[0].get();
                }
            }
            out.base_src = has_inner_case ? case_base : inner.children[0].get();
            out.desc.trim_side_flags = tflags;
            if (inner.children.size() == 1u) {
                if (has_inner_case) {
                    out.desc.chain_kind =
                        is_bytes
                            ? (inner_up ? TENZZA_STR_CHAIN_STRLEN_TRIM_WS_UPPER
                                        : TENZZA_STR_CHAIN_STRLEN_TRIM_WS_LOWER)
                            : (inner_up ? TENZZA_STR_CHAIN_LENGTH_TRIM_WS_UPPER
                                        : TENZZA_STR_CHAIN_LENGTH_TRIM_WS_LOWER);
                } else {
                    out.desc.chain_kind =
                        is_bytes ? TENZZA_STR_CHAIN_STRLEN_TRIM_WS : TENZZA_STR_CHAIN_LENGTH_TRIM_WS;
                }
                return true;
            }
            if (inner.children[1] &&
                inner.children[1]->return_type.id() == LogicalTypeId::VARCHAR &&
                HasBinaryCollation(inner.children[1]->return_type)) {
                bool cn = false;
                if (get_const_str(*inner.children[1], cn, out.arg0_store)) {
                    out.const_null_result = cn;
                    if (has_inner_case) {
                        out.desc.chain_kind =
                            is_bytes
                                ? (inner_up ? TENZZA_STR_CHAIN_STRLEN_TRIM_CHARS_UPPER
                                            : TENZZA_STR_CHAIN_STRLEN_TRIM_CHARS_LOWER)
                                : (inner_up ? TENZZA_STR_CHAIN_LENGTH_TRIM_CHARS_UPPER
                                            : TENZZA_STR_CHAIN_LENGTH_TRIM_CHARS_LOWER);
                    } else {
                        out.desc.chain_kind = is_bytes ? TENZZA_STR_CHAIN_STRLEN_TRIM_CHARS
                                                       : TENZZA_STR_CHAIN_LENGTH_TRIM_CHARS;
                    }
                    out.SyncPtrs();
                    return true;
                }
            }
            return false;
        }

        // 1b. LENGTH/STRLEN(REGEXP_REPLACE(base, pat, rew[, opts])) — 1-pass I64 mode.
        if (iname == "regexp_replace" &&
            (inner.children.size() == 3u || inner.children.size() == 4u)) {
            bool all_ok = true;
            for (size_t i = 0u; i < inner.children.size(); ++i) {
                if (!inner.children[i] ||
                    inner.children[i]->return_type.id() != LogicalTypeId::VARCHAR ||
                    !HasBinaryCollation(inner.children[i]->return_type)) {
                    all_ok = false;
                    break;
                }
            }
            if (all_ok) {
                bool p_null = false, r_null = false, o_null = false;
                std::string pat, rew, opts;
                if (get_const_str(*inner.children[1], p_null, pat) &&
                    get_const_str(*inner.children[2], r_null, rew) &&
                    (inner.children.size() == 3u ||
                     get_const_str(*inner.children[3], o_null, opts))) {
                    if (p_null || r_null || o_null) {
                        out.base_src = inner.children[0].get();
                        out.const_null_result = true;
                        out.is_regexp_replace_len = true;
                        out.rx_is_bytes = is_bytes;
                        return true;
                    }
                    std::string fail_reason;
                    if (ValidateGeneralRegexpReplace(pat, rew, opts, fail_reason)) {
                        out.base_src = inner.children[0].get();
                        out.arg0_store = pat;
                        out.arg1_store = rew;
                        out.rx_opts_store = opts;
                        out.is_regexp_replace_len = true;
                        out.rx_is_bytes = is_bytes;
                        return true;
                    }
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
                    is_bytes ? TENZZA_STR_CHAIN_STRLEN_REPLACE : TENZZA_STR_CHAIN_LENGTH_REPLACE;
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
            if (ok_s && ok_l &&
                (sn || ln ||
                 (sp >= -4294967296LL && sp <= 4294967295LL &&
                  (inner.children.size() == 2u || (sl >= 0LL && sl <= 4294967295LL))))) {
                out.base_src = inner.children[0].get();
                out.const_null_result = sn || ln;
                out.desc.chain_kind =
                    is_bytes ? TENZZA_STR_CHAIN_STRLEN_SUBSTR : TENZZA_STR_CHAIN_LENGTH_SUBSTR;
                out.desc.slice_mode = 0u;
                out.desc.start_pos = sp;
                out.desc.slice_len = (inner.children.size() == 2u) ? -1LL : sl;
                return true;
            }
            return false;
        }
        if (iname == "split_part" && inner.children.size() == 3u &&
            inner.children[0] && inner.children[1] && inner.children[2] &&
            inner.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
            HasBinaryCollation(inner.children[0]->return_type)) {
            bool dn = false, in_null = false;
            int64_t idx_v = 0LL;
            if (get_const_str(*inner.children[1], dn, out.arg0_store) &&
                get_const_i64(*inner.children[2], in_null, idx_v) &&
                !dn && !in_null && idx_v != 0LL) {
                out.base_src = inner.children[0].get();
                out.desc.chain_kind = TENZZA_STR_CHAIN_SLICE_SPLIT_PART;
                out.desc.slice_mode = is_bytes ? 2u : 1u;
                out.desc.start_pos = idx_v;
                out.SyncPtrs();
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
                    is_bytes ? TENZZA_STR_CHAIN_STRLEN_SUBSTR : TENZZA_STR_CHAIN_LENGTH_SUBSTR;
                out.desc.slice_mode = (iname == "left") ? 1u : 2u;
                out.desc.slice_len = nv;
                return true;
            }
            return false;
        }

        // 1c. LENGTH/STRLEN(CASE(...)) — check 3-deep CASE(TRIM(base)) first, then 2-deep CASE(base).
        bool up = false;
        if (IsCaseFnName(iname, up) && inner.children.size() == 1u && inner.children[0] &&
            inner.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
            HasBinaryCollation(inner.children[0]->return_type)) {
            if (inner.children[0]->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
                const BoundFunctionExpression &mid =
                    inner.children[0]->Cast<BoundFunctionExpression>();
                bool mid_trim = false;
                const uint32_t mtflags =
                    TrimSideFlagsFromName(CanonicalizeDuckDbFuncName(mid.function.name), mid_trim);
                if (mid_trim && (mid.children.size() == 1u || mid.children.size() == 2u) &&
                    mid.children[0] &&
                    mid.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
                    HasBinaryCollation(mid.children[0]->return_type)) {
                    if (mid.children.size() == 1u) {
                        out.base_src = mid.children[0].get();
                        out.desc.trim_side_flags = mtflags;
                        out.desc.chain_kind =
                            is_bytes ? (up ? TENZZA_STR_CHAIN_STRLEN_UPPER_TRIM_WS
                                           : TENZZA_STR_CHAIN_STRLEN_LOWER_TRIM_WS)
                                     : (up ? TENZZA_STR_CHAIN_LENGTH_UPPER_TRIM_WS
                                           : TENZZA_STR_CHAIN_LENGTH_LOWER_TRIM_WS);
                        return true;
                    }
                    if (mid.children[1] &&
                        mid.children[1]->return_type.id() == LogicalTypeId::VARCHAR &&
                        HasBinaryCollation(mid.children[1]->return_type)) {
                        bool cn = false;
                        if (get_const_str(*mid.children[1], cn, out.arg0_store)) {
                            out.base_src = mid.children[0].get();
                            out.const_null_result = cn;
                            out.desc.trim_side_flags = mtflags;
                            out.desc.chain_kind =
                                is_bytes ? (up ? TENZZA_STR_CHAIN_STRLEN_UPPER_TRIM_CHARS
                                               : TENZZA_STR_CHAIN_STRLEN_LOWER_TRIM_CHARS)
                                         : (up ? TENZZA_STR_CHAIN_LENGTH_UPPER_TRIM_CHARS
                                               : TENZZA_STR_CHAIN_LENGTH_LOWER_TRIM_CHARS);
                            out.SyncPtrs();
                            return true;
                        }
                    }
                }
            }
            out.base_src = inner.children[0].get();
            out.desc.chain_kind =
                is_bytes ? (up ? TENZZA_STR_CHAIN_STRLEN_UPPER : TENZZA_STR_CHAIN_STRLEN_LOWER)
                         : (up ? TENZZA_STR_CHAIN_LENGTH_UPPER : TENZZA_STR_CHAIN_LENGTH_LOWER);
            return true;
        }
        return false;
    }

    // 2. LOWER/UPPER(s) [NOT] LIKE / contains / prefix / suffix pat, plus 3-deep
    //    CASE(TRIM_WS(s)) / TRIM_WS(CASE(s)) (whitespace is invariant under LOWER/UPPER),
    //    AND REPLACE(s, from, to) {LIKE, !LIKE, contains, prefix, suffix} pat.
    const bool is_like2 = (lname == "~~" || lname == "!~~") && fn.children.size() == 2u;
    const bool is_like3 =
        (lname == "like_escape" || lname == "not_like_escape") && fn.children.size() == 3u;
    const bool is_lit_match2 =
        (lname == "contains" || lname == "prefix" || lname == "suffix") && fn.children.size() == 2u;
    if ((is_like2 || is_like3 || is_lit_match2) &&
        fn.children[0] && fn.children[1] &&
        fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
        fn.children[0]->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION &&
        HasBinaryCollation(fn.children[0]->return_type)) {
        const BoundFunctionExpression &inner = fn.children[0]->Cast<BoundFunctionExpression>();
        const std::string iname = CanonicalizeDuckDbFuncName(inner.function.name);
        bool up = false;
        uint32_t tflags = 0u;
        const Expression *base_expr = nullptr;
        if (IsCaseFnName(iname, up) && inner.children.size() == 1u && inner.children[0] &&
            inner.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
            HasBinaryCollation(inner.children[0]->return_type)) {
            base_expr = inner.children[0].get();
            if (inner.children[0]->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
                const BoundFunctionExpression &mid =
                    inner.children[0]->Cast<BoundFunctionExpression>();
                bool mid_trim = false;
                const uint32_t mf =
                    TrimSideFlagsFromName(CanonicalizeDuckDbFuncName(mid.function.name), mid_trim);
                if (mid_trim && mid.children.size() == 1u && mid.children[0] &&
                    mid.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
                    HasBinaryCollation(mid.children[0]->return_type)) {
                    tflags = mf;
                    base_expr = mid.children[0].get();
                }
            }
        } else {
            bool outer_trim = false;
            const uint32_t mf = TrimSideFlagsFromName(iname, outer_trim);
            if (outer_trim && inner.children.size() == 1u && inner.children[0] &&
                inner.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
                inner.children[0]->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION &&
                HasBinaryCollation(inner.children[0]->return_type)) {
                const BoundFunctionExpression &mid =
                    inner.children[0]->Cast<BoundFunctionExpression>();
                if (IsCaseFnName(CanonicalizeDuckDbFuncName(mid.function.name), up) &&
                    mid.children.size() == 1u && mid.children[0] &&
                    mid.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
                    HasBinaryCollation(mid.children[0]->return_type)) {
                    tflags = mf;
                    base_expr = mid.children[0].get();
                }
            }
        }
        if (base_expr != nullptr) {
            bool pat_null = false;
            if (!get_const_str(*fn.children[1], pat_null, out.arg0_store)) return false;
            bool esc_null = false;
            if (fn.children.size() == 3u) {
                std::string esc_str;
                if (!fn.children[2] || !get_const_str(*fn.children[2], esc_null, esc_str)) {
                    return false;
                }
                if (!esc_null && !esc_str.empty() &&
                    !(esc_str.size() == 1u &&
                      out.arg0_store.find(esc_str[0]) == std::string::npos)) {
                    return false;
                }
            }
            out.base_src = base_expr;
            out.out_dtype = TENZZA_DTYPE_BOOL;
            out.const_null_result = pat_null || esc_null;
            out.desc.chain_kind = up ? TENZZA_STR_CHAIN_UPPER_LIKE : TENZZA_STR_CHAIN_LOWER_LIKE;
            out.desc.trim_side_flags = tflags;
            out.desc.slice_mode =
                (lname == "contains") ? 1u : ((lname == "prefix") ? 2u : ((lname == "suffix") ? 3u : 0u));
            out.desc.negated = (lname == "!~~" || lname == "not_like_escape") ? 1u : 0u;
            out.SyncPtrs();
            return true;
        }
        if (iname == "replace" && inner.children.size() == 3u && inner.children[0] &&
            inner.children[1] && inner.children[2] &&
            inner.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
            inner.children[1]->return_type.id() == LogicalTypeId::VARCHAR &&
            inner.children[2]->return_type.id() == LogicalTypeId::VARCHAR &&
            HasBinaryCollation(inner.children[0]->return_type)) {
            bool fn_null = false, tn_null = false, pat_null = false, esc_null = false;
            std::string from_s, to_s, pat_s;
            if (!get_const_str(*inner.children[1], fn_null, from_s) ||
                !get_const_str(*inner.children[2], tn_null, to_s) ||
                !get_const_str(*fn.children[1], pat_null, pat_s)) {
                return false;
            }
            if (fn.children.size() == 3u) {
                std::string esc_str;
                if (!fn.children[2] || !get_const_str(*fn.children[2], esc_null, esc_str)) {
                    return false;
                }
                if (!esc_null && !esc_str.empty() &&
                    !(esc_str.size() == 1u && pat_s.find(esc_str[0]) == std::string::npos)) {
                    return false;
                }
            }
            out.base_src = inner.children[0].get();
            out.out_dtype = TENZZA_DTYPE_BOOL;
            out.const_null_result = fn_null || tn_null || pat_null || esc_null;
            out.arg0_store = from_s + to_s;
            out.arg1_store = pat_s;
            out.desc.chain_kind = TENZZA_STR_CHAIN_REPLACE_MATCH;
            out.desc.start_pos = static_cast<int64_t>(from_s.size());
            out.desc.slice_mode =
                (lname == "contains") ? 1u : ((lname == "prefix") ? 2u : ((lname == "suffix") ? 3u : 4u));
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
    bool outer_up = false;
    if (IsCaseFnName(lname, outer_up) && fn.children.size() == 1u && fn.children[0] &&
        fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
        fn.children[0]->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION &&
        HasBinaryCollation(fn.children[0]->return_type)) {
        const BoundFunctionExpression &inner = fn.children[0]->Cast<BoundFunctionExpression>();
        bool is_trim = false;
        const uint32_t tflags =
            TrimSideFlagsFromName(CanonicalizeDuckDbFuncName(inner.function.name), is_trim);
        if (is_trim && (inner.children.size() == 1u || inner.children.size() == 2u) &&
            inner.children[0] && inner.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
            HasBinaryCollation(inner.children[0]->return_type)) {
            out.base_src = inner.children[0].get();
            out.desc.trim_side_flags = tflags;
            if (inner.children.size() == 1u) {
                out.desc.chain_kind =
                    outer_up ? TENZZA_STR_CHAIN_UPPER_TRIM_WS : TENZZA_STR_CHAIN_LOWER_TRIM_WS;
                return true;
            }
            if (inner.children[1] &&
                inner.children[1]->return_type.id() == LogicalTypeId::VARCHAR &&
                HasBinaryCollation(inner.children[1]->return_type)) {
                bool cn = false;
                if (get_const_str(*inner.children[1], cn, out.arg0_store)) {
                    out.const_null_result = cn;
                    out.desc.chain_kind = outer_up ? TENZZA_STR_CHAIN_UPPER_TRIM_CHARS
                                                   : TENZZA_STR_CHAIN_LOWER_TRIM_CHARS;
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
        bool up = false;
        if (IsCaseFnName(CanonicalizeDuckDbFuncName(inner.function.name), up) &&
            inner.children.size() == 1u && inner.children[0] &&
            inner.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
            HasBinaryCollation(inner.children[0]->return_type)) {
            out.base_src = inner.children[0].get();
            out.desc.trim_side_flags = outer_tflags;
            if (fn.children.size() == 1u) {
                // Whitespace is invariant under LOWER/UPPER.
                out.desc.chain_kind =
                    up ? TENZZA_STR_CHAIN_UPPER_TRIM_WS : TENZZA_STR_CHAIN_LOWER_TRIM_WS;
                return true;
            }
            if (fn.children[1] && fn.children[1]->return_type.id() == LogicalTypeId::VARCHAR &&
                HasBinaryCollation(fn.children[1]->return_type)) {
                bool cn = false;
                if (get_const_str(*fn.children[1], cn, out.arg0_store)) {
                    out.const_null_result = cn;
                    out.desc.chain_kind =
                        up ? TENZZA_STR_CHAIN_TRIM_CHARS_UPPER : TENZZA_STR_CHAIN_TRIM_CHARS_LOWER;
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
            TrimSideFlagsFromName(CanonicalizeDuckDbFuncName(inner.function.name), is_trim);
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
                out.desc.chain_kind = TENZZA_STR_CHAIN_LEFT_TRIM_WS;
                return true;
            }
            if (inner.children[1] &&
                inner.children[1]->return_type.id() == LogicalTypeId::VARCHAR &&
                HasBinaryCollation(inner.children[1]->return_type)) {
                bool cn = false;
                if (get_const_str(*inner.children[1], cn, out.arg0_store)) {
                    out.const_null_result = nn || cn;
                    out.desc.chain_kind = TENZZA_STR_CHAIN_LEFT_TRIM_CHARS;
                    out.SyncPtrs();
                    return true;
                }
            }
        }
    }
    return false;
}

inline bool MatchFusedStringComparison(ClientContext *client_opt,
                                       const BoundComparisonExpression &cmp,
                                       MatchedFusedChainSpec &out,
                                       ExtractConstStrFn extract_str_fn,
                                       ExtractConstI64Fn extract_i64_fn) {
    out = MatchedFusedChainSpec();
    const ExpressionType et = cmp.GetExpressionType();
    if (et != ExpressionType::COMPARE_EQUAL && et != ExpressionType::COMPARE_NOTEQUAL) {
        return false;
    }
    if (!cmp.left || !cmp.right ||
        cmp.left->return_type.id() != LogicalTypeId::VARCHAR ||
        cmp.right->return_type.id() != LogicalTypeId::VARCHAR ||
        !HasBinaryCollation(cmp.left->return_type) ||
        !HasBinaryCollation(cmp.right->return_type)) {
        return false;
    }
    auto get_const_str = [&](const Expression &e, bool &is_null, std::string &val) -> bool {
        if (client_opt != nullptr && extract_str_fn != nullptr) {
            return extract_str_fn(*client_opt, e, is_null, val);
        }
        return expr_lower_detail::TryExtractConstVarchar(e, is_null, val);
    };
    auto get_const_i64 = [&](const Expression &e, bool &is_null, int64_t &val) -> bool {
        if (client_opt != nullptr && extract_i64_fn != nullptr) {
            return extract_i64_fn(*client_opt, e, is_null, val);
        }
        is_null = false;
        if (expr_lower_detail::IsNullConstExpr(e)) {
            is_null = true;
            val = 0LL;
            return true;
        }
        return expr_lower_detail::TryExtractConstInt64(e, val);
    };

    const Expression *lhs_side = nullptr;
    bool rhs_null = false;
    std::string rhs_str;
    if ((cmp.left->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION ||
         cmp.left->GetExpressionClass() == ExpressionClass::BOUND_CASE) &&
        get_const_str(*cmp.right, rhs_null, rhs_str)) {
        lhs_side = cmp.left.get();
    } else if ((cmp.right->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION ||
                cmp.right->GetExpressionClass() == ExpressionClass::BOUND_CASE) &&
               get_const_str(*cmp.left, rhs_null, rhs_str)) {
        lhs_side = cmp.right.get();
    } else {
        return false;
    }

    const uint8_t negated = (et == ExpressionType::COMPARE_NOTEQUAL) ? 1u : 0u;

    // 0. DuckDB SQL macro expansion of SPLIT_PART(s, d, i):
    //    CASE WHEN (s IS NOT NULL) THEN COALESCE(array_extract(string_split(s, d), i), '') ELSE NULL END
    if (lhs_side->GetExpressionClass() == ExpressionClass::BOUND_CASE) {
        const BoundCaseExpression &ce = lhs_side->Cast<BoundCaseExpression>();
        if (ce.case_checks.size() != 1u || !ce.case_checks[0].when_expr ||
            !ce.case_checks[0].then_expr || !ce.else_expr ||
            !expr_lower_detail::IsNullConstExpr(*ce.else_expr)) {
            return false;
        }
        const Expression &w = *ce.case_checks[0].when_expr;
        if (w.GetExpressionClass() != ExpressionClass::BOUND_OPERATOR ||
            w.GetExpressionType() != ExpressionType::OPERATOR_IS_NOT_NULL) {
            return false;
        }
        const BoundOperatorExpression &wop = w.Cast<BoundOperatorExpression>();
        if (wop.children.size() != 1u || !wop.children[0]) return false;
        const Expression &t = *ce.case_checks[0].then_expr;
        if (t.GetExpressionClass() != ExpressionClass::BOUND_OPERATOR ||
            t.GetExpressionType() != ExpressionType::OPERATOR_COALESCE) {
            return false;
        }
        const BoundOperatorExpression &cop = t.Cast<BoundOperatorExpression>();
        if (cop.children.size() != 2u || !cop.children[0] || !cop.children[1]) return false;
        bool cnull = false;
        std::string cempty;
        if (!get_const_str(*cop.children[1], cnull, cempty) || cnull || !cempty.empty()) {
            return false;
        }
        if (cop.children[0]->GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) return false;
        const BoundFunctionExpression &ext_fn = cop.children[0]->Cast<BoundFunctionExpression>();
        const std::string ext_name = CanonicalizeDuckDbFuncName(ext_fn.function.name);
        if ((ext_name != "array_extract" && ext_name != "list_extract") ||
            ext_fn.children.size() != 2u || !ext_fn.children[0] || !ext_fn.children[1] ||
            ext_fn.children[0]->GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) {
            return false;
        }
        const BoundFunctionExpression &sp_fn = ext_fn.children[0]->Cast<BoundFunctionExpression>();
        const std::string sp_name = CanonicalizeDuckDbFuncName(sp_fn.function.name);
        if ((sp_name != "string_split" && sp_name != "str_split" &&
             sp_name != "string_to_array" && sp_name != "split") ||
            sp_fn.children.size() != 2u || !sp_fn.children[0] || !sp_fn.children[1] ||
            sp_fn.children[0]->return_type.id() != LogicalTypeId::VARCHAR ||
            !HasBinaryCollation(sp_fn.children[0]->return_type) ||
            !wop.children[0]->Equals(*sp_fn.children[0])) {
            return false;
        }
        bool dn = false, in_null = false;
        int64_t idx_v = 0LL;
        if (!get_const_str(*sp_fn.children[1], dn, out.arg0_store) ||
            !get_const_i64(*ext_fn.children[1], in_null, idx_v)) {
            return false;
        }
        if (dn || in_null || idx_v == 0LL) return false;
        out.base_src = sp_fn.children[0].get();
        out.out_dtype = TENZZA_DTYPE_BOOL;
        out.const_null_result = rhs_null;
        out.desc.chain_kind = TENZZA_STR_CHAIN_SPLIT_PART_EQ;
        out.desc.start_pos = idx_v;
        out.desc.negated = negated;
        out.arg1_store = rhs_str;
        out.SyncPtrs();
        return true;
    }

    const BoundFunctionExpression &fn = lhs_side->Cast<BoundFunctionExpression>();
    const std::string lname = CanonicalizeDuckDbFuncName(fn.function.name);

    // 1. [L|R]TRIM(s [, chars]) = / <> const
    bool is_trim = false;
    const uint32_t tflags = TrimSideFlagsFromName(lname, is_trim);
    if (is_trim && (fn.children.size() == 1u || fn.children.size() == 2u) && fn.children[0] &&
        fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
        HasBinaryCollation(fn.children[0]->return_type)) {
        out.base_src = fn.children[0].get();
        out.out_dtype = TENZZA_DTYPE_BOOL;
        out.desc.chain_kind = TENZZA_STR_CHAIN_TRIM_EQ;
        out.desc.trim_side_flags = tflags;
        out.desc.negated = negated;
        if (fn.children.size() == 1u) {
            out.const_null_result = rhs_null;
            out.desc.slice_mode = 0u;
            out.arg0_store = rhs_str;
            out.SyncPtrs();
            return true;
        }
        if (fn.children[1] && fn.children[1]->return_type.id() == LogicalTypeId::VARCHAR &&
            HasBinaryCollation(fn.children[1]->return_type)) {
            bool cn = false;
            if (get_const_str(*fn.children[1], cn, out.arg0_store)) {
                out.const_null_result = rhs_null || cn;
                out.desc.slice_mode = 1u;
                out.arg1_store = rhs_str;
                out.SyncPtrs();
                return true;
            }
        }
        return false;
    }

    // 2. LEFT(s, k) / RIGHT(s, k) / SUBSTR(s, pos [, len]) = / <> const
    if ((lname == "left" || lname == "right") && fn.children.size() == 2u &&
        fn.children[0] && fn.children[1] &&
        fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
        HasBinaryCollation(fn.children[0]->return_type)) {
        bool kn = false;
        int64_t kv = 0LL;
        if (!get_const_i64(*fn.children[1], kn, kv)) return false;
        out.base_src = fn.children[0].get();
        out.out_dtype = TENZZA_DTYPE_BOOL;
        out.const_null_result = rhs_null || kn;
        out.desc.chain_kind = TENZZA_STR_CHAIN_SLICE_EQ;
        out.desc.slice_mode = (lname == "left") ? 1u : 2u;
        out.desc.slice_len = kv;
        out.desc.negated = negated;
        out.arg0_store = rhs_str;
        out.SyncPtrs();
        return true;
    }
    if ((lname == "substring" || lname == "substr") &&
        (fn.children.size() == 2u || fn.children.size() == 3u) &&
        fn.children[0] && fn.children[1] &&
        fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
        HasBinaryCollation(fn.children[0]->return_type)) {
        bool pn = false, ln = false;
        int64_t pv = 0LL, lv = std::numeric_limits<int64_t>::max();
        if (!get_const_i64(*fn.children[1], pn, pv)) return false;
        if (fn.children.size() == 3u && (!fn.children[2] || !get_const_i64(*fn.children[2], ln, lv))) {
            return false;
        }
        out.base_src = fn.children[0].get();
        out.out_dtype = TENZZA_DTYPE_BOOL;
        out.const_null_result = rhs_null || pn || ln;
        out.desc.chain_kind = TENZZA_STR_CHAIN_SLICE_EQ;
        out.desc.slice_mode = 0u;
        out.desc.start_pos = pv;
        out.desc.slice_len = lv;
        out.desc.negated = negated;
        out.arg0_store = rhs_str;
        out.SyncPtrs();
        return true;
    }

    // 3. SPLIT_PART(s, delim, idx) = / <> const
    if (lname == "split_part" && fn.children.size() == 3u &&
        fn.children[0] && fn.children[1] && fn.children[2] &&
        fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
        fn.children[1]->return_type.id() == LogicalTypeId::VARCHAR &&
        HasBinaryCollation(fn.children[0]->return_type)) {
        bool dn = false, in_null = false;
        int64_t idx_v = 0LL;
        if (!get_const_str(*fn.children[1], dn, out.arg0_store) ||
            !get_const_i64(*fn.children[2], in_null, idx_v)) {
            return false;
        }
        out.base_src = fn.children[0].get();
        out.out_dtype = TENZZA_DTYPE_BOOL;
        out.const_null_result = rhs_null || dn || in_null;
        out.desc.chain_kind = TENZZA_STR_CHAIN_SPLIT_PART_EQ;
        out.desc.start_pos = idx_v;
        out.desc.negated = negated;
        out.arg1_store = rhs_str;
        out.SyncPtrs();
        return true;
    }

    // 4. REPLACE(s, from, to) = / <> const
    if (lname == "replace" && fn.children.size() == 3u &&
        fn.children[0] && fn.children[1] && fn.children[2] &&
        fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
        fn.children[1]->return_type.id() == LogicalTypeId::VARCHAR &&
        fn.children[2]->return_type.id() == LogicalTypeId::VARCHAR &&
        HasBinaryCollation(fn.children[0]->return_type)) {
        bool fn_null = false, tn_null = false;
        std::string from_s, to_s;
        if (!get_const_str(*fn.children[1], fn_null, from_s) ||
            !get_const_str(*fn.children[2], tn_null, to_s)) {
            return false;
        }
        out.base_src = fn.children[0].get();
        out.out_dtype = TENZZA_DTYPE_BOOL;
        out.const_null_result = rhs_null || fn_null || tn_null;
        out.arg0_store = from_s + to_s;
        out.arg1_store = rhs_str;
        out.desc.chain_kind = TENZZA_STR_CHAIN_REPLACE_MATCH;
        out.desc.start_pos = static_cast<int64_t>(from_s.size());
        out.desc.slice_mode = 0u; // EQ
        out.desc.negated = negated;
        out.SyncPtrs();
        return true;
    }
    return false;
}

inline bool ResolveDirectStoreRefVarcharCol(const DeviceTable &table, const Expression &expr,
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
    const DeviceColumn &col = table.columns[ci];
    if (col.dtype != TENZZA_DTYPE_VARCHAR || !col.IsDirectStoreRef()) return false;
    col_idx_out = static_cast<size_t>(ci);
    return true;
}

} // namespace fused_chain_detail
} // namespace tenzza
} // namespace duckdb
