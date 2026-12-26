// SPDX-License-Identifier: Apache-2.0
// Plan-time expression & type validation helpers for FragmentExecutor.
// Strict -std=c++11.
#pragma once

#include "abi/column_bridge.hpp"
#include "executor/expr_eval_ext.hpp"
#include "executor/ops_m4_general.hpp"
#include "executor/temporal_eval_extended.hpp"
#include "plan/gpu_capability_contract.hpp"
#include "planner/expr_program_lowerer.hpp"
#include "planner/func_alias_canonical.hpp"
#include "planner/regexp_literal.hpp"

#include "duckdb/common/string_util.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"

#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

namespace duckdb {
namespace tenzza {

inline bool ValidateSupportedTypeAndCollation(const LogicalType &type, std::string &fail_reason) {
    std::string coll;
    if (HasNonBinaryVarcharCollationInType(type, coll)) {
        fail_reason = "NON_BINARY_COLLATION: " + coll;
        return false;
    }
    TenzzaDType dt = TENZZA_DTYPE_I64;
    if (!TryMapLogicalTypeToBridgeDType(type, dt)) {
        fail_reason = "Unsupported column type: " + type.ToString();
        return false;
    }
    return true;
}

inline bool ValidateSupportedTypesAndCollation(const vector<LogicalType> &types,
                                               std::string &fail_reason) {
    for (size_t i = 0; i < types.size(); ++i) {
        if (!ValidateSupportedTypeAndCollation(types[i], fail_reason)) {
            return false;
        }
    }
    return true;
}

inline bool CanValidateUniRegexFallbackLocal(const std::string &pat, const std::string *rew, const std::string &opts) {
    if (pat.size() > 255u || (rew != nullptr && rew->size() > 255u)) return false;
    bool lit_mode = false;
    for (size_t i = 0u; i < opts.size(); ++i) {
        if (opts[i] == 'l') lit_mode = true;
        if ((opts[i] == 'g' && rew == nullptr) || !std::strchr("icspmgl", opts[i])) return false;
    }
    if (lit_mode) return pat.size() <= 120u;
    // Conservatively bound UniRegexProg (128 insts, 16 classes, 32 ranges/class, 10 captures, 32 outs).
    auto hx = [](char h) -> int { return (h >= '0' && h <= '9') ? (h - '0') : ((h >= 'a' && h <= 'f') ? (h - 'a' + 10) : ((h >= 'A' && h <= 'F') ? (h - 'A' + 10) : -1)); };
    auto dec = [&](size_t &p) -> uint32_t {
        unsigned char b = static_cast<unsigned char>(pat[p++]);
        uint32_t cp = (b < 0x80u) ? b : ((b >= 0xF0u) ? (b & 7u) : ((b >= 0xE0u) ? (b & 15u) : (b & 31u)));
        if (b >= 0x80u) while (p < pat.size() && (static_cast<unsigned char>(pat[p]) & 0xC0u) == 0x80u) cp = (cp << 6) | (static_cast<unsigned char>(pat[p++]) & 0x3Fu);
        return cp;
    };
    uint32_t est = 3u, grps = 1u, clss = 0u, outs = 1u, last = 1u; std::vector<uint32_t> gs;
    for (size_t i = 0u; i < pat.size(); ++i) {
        if ((static_cast<unsigned char>(pat[i]) & 0xC0u) == 0x80u) continue;
        const char c = pat[i];
        if (c == '\\') {
            if (++i >= pat.size()) return false;
            const char nx = pat[i];
            if ((nx >= '1' && nx <= '9') || nx == 'p' || nx == 'P') return false;
            if (nx == 'x') { if (i + 2u >= pat.size() || hx(pat[i + 1u]) < 0 || hx(pat[i + 2u]) < 0) return false; i += 2u; }
            if (std::strchr("dDwWsS", nx)) ++clss;
            ++est; last = 1u;
        } else if (c == '[') {
            ++clss; ++i; uint32_t rngs = 0u; bool first = true, cl = false;
            if (i < pat.size() && pat[i] == '^') ++i;
            auto cc_cp = [&](bool &is_cls, bool allow_cls, uint32_t &cp) -> bool {
                is_cls = false; if (i >= pat.size()) return false;
                if (pat[i] != '\\') { cp = dec(i); return true; }
                if (++i >= pat.size()) return false;
                const char nx = pat[i++];
                if ((nx >= '1' && nx <= '9') || std::strchr("pPAzbB", nx)) return false;
                if (std::strchr("dDwWsS", nx)) { is_cls = true; return allow_cls; }
                if (nx == 'x') { if (i + 2u > pat.size() || hx(pat[i]) < 0 || hx(pat[i + 1u]) < 0) return false; cp = static_cast<uint32_t>((hx(pat[i]) << 4) | hx(pat[i + 1u])); i += 2u; return true; }
                cp = (nx == 'n') ? '\n' : (nx == 'r') ? '\r' : (nx == 't') ? '\t' : (nx == 'f') ? '\f' : (nx == 'v') ? '\v' : (--i, dec(i));
                return true;
            };
            while (i < pat.size()) {
                if (pat[i] == ']' && !first) { cl = true; break; }
                first = false;
                if (pat[i] == '[' && i + 1u < pat.size() && pat[i + 1u] == ':') {
                    const size_t e = pat.find(":]", i + 2u); if (e == std::string::npos) return false;
                    const std::string nm = pat.substr(i + 2u, e - (i + 2u));
                    if (nm == "lower" || nm == "upper") rngs += 1u; else if (nm == "alpha") rngs += 2u;
                    else if (nm == "alnum" || nm == "xdigit") rngs += 3u;
                    else if (nm != "digit" && nm != "space" && nm != "word") return false;
                    i = e + 2u;
                } else {
                    bool is_cls = false, is_cls2 = false; uint32_t cp1 = 0u, cp2 = 0u;
                    if (!cc_cp(is_cls, true, cp1)) return false;
                    if (!is_cls) {
                        if (i + 1u < pat.size() && pat[i] == '-' && pat[i + 1u] != ']') { ++i; if (!cc_cp(is_cls2, false, cp2) || cp1 > cp2) return false; }
                        ++rngs;
                    }
                }
                if (rngs > 32u) return false;
            }
            if (!cl) return false;
            ++est; last = 1u;
        } else if (c == '(') {
            if (i + 1u < pat.size() && pat[i + 1u] == '?') { if (i + 2u >= pat.size() || pat[i + 2u] != ':') return false; gs.push_back(est); i += 2u; }
            else { if (++grps > 10u) return false; gs.push_back(est); est += 2u; }
        } else if (c == ')') { if (gs.empty()) return false; last = std::max<uint32_t>(1u, est - gs.back()); gs.pop_back(); }
        else if (c == '|') { est += 2u; ++outs; last = 1u; }
        else if (c == '*' || c == '+' || c == '?') { est += 2u; if (c == '?') ++outs; }
        else if (c == '{') {
            size_t j = i + 1u; uint32_t m = 0u, n = 0u; bool hm = false, hc = false, hn = false;
            while (j < pat.size() && pat[j] >= '0' && pat[j] <= '9') { hm = true; m = std::min<uint32_t>(200u, m * 10u + static_cast<uint32_t>(pat[j++] - '0')); }
            if (j < pat.size() && pat[j] == ',') { hc = true; ++j; while (j < pat.size() && pat[j] >= '0' && pat[j] <= '9') { hn = true; n = std::min<uint32_t>(200u, n * 10u + static_cast<uint32_t>(pat[j++] - '0')); } }
            if (j < pat.size() && pat[j] == '}' && hm) { if (m > 16u || n > 16u || (hn && n < m)) return false; if (hn && n > m) ++outs; est += (hn ? n : (hc ? m + 1u : m)) * (last + 1u) + 2u; i = j; }
            else { ++est; last = 1u; }
        } else { ++est; last = 1u; }
        if (est > 120u || clss > 16u || outs > 32u) return false;
    }
    return gs.empty() && est <= 120u && clss <= 16u && outs <= 32u;
}

inline bool ValidateSimilarToPatternLocal(const std::string &sim_pat, std::string &fail_reason) {
    std::string re2; re2.reserve(sim_pat.size() * 2u);
    bool in_cls = false, saw_caret = false; size_t cls_len = 0u;
    for (size_t i = 0u; i < sim_pat.size(); ++i) {
        const char c = sim_pat[i];
        if (c == '\\') {
            if (i + 1u >= sim_pat.size()) { fail_reason = "UNSUPPORTED_SIMILAR_TO: trailing escape"; return false; }
            re2.push_back('\\'); re2.push_back(sim_pat[++i]);
            if (in_cls) ++cls_len;
        } else if (in_cls) {
            if (c == ']' && cls_len > 0u) in_cls = false;
            else if (c == '^' && cls_len == 0u && !saw_caret) saw_caret = true;
            else ++cls_len;
            re2.push_back(c);
        } else if (c == '[') { in_cls = true; cls_len = 0u; saw_caret = false; re2.push_back(c); }
        else if (c == '%') re2.append(".*");
        else if (c == '_') re2.push_back('.');
        else if (c == '.') re2.append("\\.");
        else re2.push_back(c);
    }
    if (in_cls || !ValidateRegexNfaWithEngine(re2, nullptr, std::string(), TENZZA_REGEX_NFA_FULL_MATCH, 0)) {
        fail_reason = "UNSUPPORTED_SIMILAR_TO: pattern outside GPU NFA grammar"; return false;
    }
    return true;
}

inline bool ValidateExprDetailsRecursive(const Expression &expr, std::string &fail_reason) {
    // Allow DuckDB 1.3.0's SQL macro expansion for `split_part(src, delim, idx)`:
    //   COALESCE(array_extract(string_split(src, delim), idx), '')
    // without rejecting the intermediate LIST return type of `string_split`.
    const Expression *sp_src = nullptr;
    const Expression *sp_delim = nullptr;
    const Expression *sp_idx = nullptr;
    if (IsSplitPartCoalescePattern(expr, &sp_src, &sp_delim, &sp_idx)) {
        return ValidateExprDetailsRecursive(*sp_src, fail_reason) &&
               ValidateExprDetailsRecursive(*sp_delim, fail_reason) &&
               ValidateExprDetailsRecursive(*sp_idx, fail_reason);
    }
    const Expression *md5_arg = nullptr;
    bool md5_is_lower = false;
    if (MatchMd5NumberHalfBitMacro(expr, md5_arg, md5_is_lower)) {
        (void)md5_is_lower;
        return ValidateExprDetailsRecursive(*md5_arg, fail_reason);
    }

    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_OPERATOR) {
        const BoundOperatorExpression &op = expr.Cast<BoundOperatorExpression>();
        const ExpressionType et = op.GetExpressionType();
        const bool supported_op =
            (et == ExpressionType::OPERATOR_NOT && op.children.size() == 1u) ||
            (et == ExpressionType::OPERATOR_NULLIF && op.children.size() == 2u) ||
            ((et == ExpressionType::OPERATOR_IS_NULL ||
              et == ExpressionType::OPERATOR_IS_NOT_NULL) &&
             op.children.size() == 1u) ||
            (et == ExpressionType::OPERATOR_COALESCE && !op.children.empty()) ||
            ((et == ExpressionType::COMPARE_IN || et == ExpressionType::COMPARE_NOT_IN) &&
             !op.children.empty()) ||
            (et == ExpressionType::OPERATOR_TRY && op.children.size() == 1u);
        if (!supported_op) {
            fail_reason = "Unsupported BoundOperatorExpression: " + op.ToString();
            return false;
        }
    } else if (cls != ExpressionClass::BOUND_COLUMN_REF && cls != ExpressionClass::BOUND_REF &&
               cls != ExpressionClass::BOUND_CONSTANT && cls != ExpressionClass::BOUND_CAST &&
               cls != ExpressionClass::BOUND_CONJUNCTION &&
               cls != ExpressionClass::BOUND_COMPARISON &&
               cls != ExpressionClass::BOUND_BETWEEN && cls != ExpressionClass::BOUND_CASE &&
               cls != ExpressionClass::BOUND_FUNCTION && cls != ExpressionClass::BOUND_AGGREGATE &&
               cls != ExpressionClass::BOUND_WINDOW) {
        fail_reason = "Unsupported expression class: " + expr.ToString();
        return false;
    }

    TenzzaDType expr_dt = TENZZA_DTYPE_I64;
    if (!TryMapLogicalTypeToBridgeDType(expr.return_type, expr_dt)) {
        fail_reason = "Unsupported expression type: " + expr.return_type.ToString();
        return false;
    }
    if (cls == ExpressionClass::BOUND_FUNCTION) {
        const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
        const std::string lname = CanonicalizeDuckDbFuncName(fn.function.name);
        // Allow DuckDB CompressedMaterialization integral/string wrappers for F13 two-stage aggs.
        if (IsCompressedMaterializationFunctionName(lname)) {
            for (size_t i = 0; i < fn.children.size(); ++i) {
                if (fn.children[i] &&
                    !ValidateExprDetailsRecursive(*fn.children[i], fail_reason)) {
                    return false;
                }
            }
            return true;
        }
        // Allow DATE/TIMESTAMP +/- constant INTERVAL without failing on INTERVAL child type.
        if ((lname == "+" || lname == "-") && fn.children.size() == 2 && fn.children[0] &&
            fn.children[1] &&
            (fn.return_type.id() == LogicalTypeId::DATE ||
             fn.return_type.id() == LogicalTypeId::TIMESTAMP)) {
            const LogicalTypeId id0 = fn.children[0]->return_type.id();
            const LogicalTypeId id1 = fn.children[1]->return_type.id();
            if ((id0 == LogicalTypeId::DATE || id0 == LogicalTypeId::TIMESTAMP) &&
                IsSupportedConstantIntervalExpr(*fn.children[1])) {
                return ValidateExprDetailsRecursive(*fn.children[0], fail_reason);
            }
            if (lname == "+" && IsSupportedConstantIntervalExpr(*fn.children[0]) &&
                (id1 == LogicalTypeId::DATE || id1 == LogicalTypeId::TIMESTAMP)) {
                return ValidateExprDetailsRecursive(*fn.children[1], fail_reason);
            }
        }
        if (lname == "time_bucket") {
            bool tb_matched = false;
            std::vector<size_t> tb_child_idxs;
            if (!ValidateTimeBucketForExec(fn, tb_matched, tb_child_idxs, fail_reason)) {
                return false;
            }
            if (tb_matched) {
                for (size_t ti = 0u; ti < tb_child_idxs.size(); ++ti) {
                    if (!ValidateExprDetailsRecursive(*fn.children[tb_child_idxs[ti]],
                                                      fail_reason)) {
                        return false;
                    }
                }
                return true;
            }
        }
        if (lname == "strftime" && fn.children.size() == 2 && fn.children[0] && fn.children[1]) {
            auto is_strftime_temporal = [](LogicalTypeId tid) {
                return tid == LogicalTypeId::DATE || tid == LogicalTypeId::TIMESTAMP ||
                       tid == LogicalTypeId::TIMESTAMP_TZ || tid == LogicalTypeId::TIME ||
                       tid == LogicalTypeId::TIMESTAMP_SEC || tid == LogicalTypeId::TIMESTAMP_MS ||
                       tid == LogicalTypeId::TIMESTAMP_NS;
            };
            const LogicalTypeId id0 = fn.children[0]->return_type.id();
            const LogicalTypeId id1 = fn.children[1]->return_type.id();
            const Expression *fmt_child = nullptr;
            if (is_strftime_temporal(id0) && id1 == LogicalTypeId::VARCHAR) {
                fmt_child = fn.children[1].get();
            } else if (id0 == LogicalTypeId::VARCHAR && is_strftime_temporal(id1)) {
                fmt_child = fn.children[0].get();
            }
            if (fmt_child != nullptr &&
                fmt_child->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
                const auto &fc = fmt_child->Cast<BoundConstantExpression>();
                if (!fc.value.IsNull() && fc.value.type().id() == LogicalTypeId::VARCHAR) {
                    if (!ValidateExtendedStrftimeFormat(StringValue::Get(fc.value), fail_reason)) {
                        return false;
                    }
                }
            }
        } else if (lname == "regexp_matches" || lname == "regexp_full_match" || lname == "regexp_extract") {
            const size_t max_args = (lname == "regexp_extract") ? 4u : 3u;
            if (fn.children.size() < 2u || fn.children.size() > max_args || !fn.children[0] || !fn.children[1] ||
                fn.children[0]->return_type.id() != LogicalTypeId::VARCHAR ||
                fn.children[1]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT ||
                (fn.children[1]->return_type.id() != LogicalTypeId::VARCHAR &&
                 fn.children[1]->return_type.id() != LogicalTypeId::SQLNULL)) {
                fail_reason = "UNSUPPORTED_REGEXP: non-constant or invalid pattern"; return false;
            }
            const auto &pc = fn.children[1]->Cast<BoundConstantExpression>();
            bool any_null = pc.value.IsNull(); std::string opts_str; int32_t grp_val = 0;
            const Expression *opts_child = nullptr;
            if (lname == "regexp_extract") {
                if (fn.children.size() >= 3u) {
                    if (!fn.children[2] || fn.children[2]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT ||
                        (!fn.children[2]->return_type.IsIntegral() && fn.children[2]->return_type.id() != LogicalTypeId::SQLNULL)) {
                        fail_reason = "UNSUPPORTED_REGEXP: non-constant capture group"; return false;
                    }
                    const auto &gc = fn.children[2]->Cast<BoundConstantExpression>();
                    if (gc.value.IsNull()) any_null = true;
                    else {
                        const int64_t gv = gc.value.GetValue<int64_t>();
                        if (gv < 0 || gv > 9) { fail_reason = "UNSUPPORTED_REGEXP: capture group out of GPU range"; return false; }
                        grp_val = static_cast<int32_t>(gv);
                    }
                }
                if (fn.children.size() == 4u) opts_child = fn.children[3].get();
            } else if (fn.children.size() == 3u) opts_child = fn.children[2].get();
            if (opts_child != nullptr) {
                if (opts_child->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT ||
                    (opts_child->return_type.id() != LogicalTypeId::VARCHAR && opts_child->return_type.id() != LogicalTypeId::SQLNULL)) {
                    fail_reason = "UNSUPPORTED_REGEXP: non-constant options"; return false;
                }
                const auto &oc = opts_child->Cast<BoundConstantExpression>();
                if (oc.value.IsNull()) any_null = true; else opts_str = StringValue::Get(oc.value);
            }
            if (!any_null) {
                const TenzzaRegexNfaMode nfa_mode = (lname == "regexp_full_match") ? TENZZA_REGEX_NFA_FULL_MATCH
                    : ((lname == "regexp_extract") ? TENZZA_REGEX_NFA_EXTRACT : TENZZA_REGEX_NFA_MATCHES);
                const std::string pat_str = StringValue::Get(pc.value);
                const bool nfa_ok = (nfa_mode != TENZZA_REGEX_NFA_EXTRACT || pat_str.size() <= 120u) &&
                                    ValidateRegexNfaWithEngine(pat_str, nullptr, opts_str, nfa_mode, grp_val);
                if (!nfa_ok && !CanValidateUniRegexFallbackLocal(pat_str, nullptr, opts_str) &&
                    !ValidateExtendedRegexpPatternAndOptions(pat_str, opts_str, fail_reason)) return false;
            }
        } else if (lname == "similar_to" || lname == "not_similar_to") {
            if (fn.children.size() != 2u || !fn.children[0] || !fn.children[1] ||
                fn.children[0]->return_type.id() != LogicalTypeId::VARCHAR ||
                fn.children[1]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT ||
                (fn.children[1]->return_type.id() != LogicalTypeId::VARCHAR && fn.children[1]->return_type.id() != LogicalTypeId::SQLNULL)) {
                fail_reason = "UNSUPPORTED_SIMILAR_TO: requires constant VARCHAR pattern"; return false;
            }
            const auto &pc = fn.children[1]->Cast<BoundConstantExpression>();
            if (!pc.value.IsNull() && !ValidateSimilarToPatternLocal(StringValue::Get(pc.value), fail_reason)) return false;
        }
        if (lname == "date_trunc" || lname == "datetrunc") {
            if (!ValidateDateTruncForExec(fn, fail_reason)) return false;
        } else if (lname == "regexp_replace") {
            bool supported = false;
            if ((fn.children.size() == 3 || fn.children.size() == 4) && fn.children[0] && fn.children[1] && fn.children[2] &&
                fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR && fn.return_type.id() == LogicalTypeId::VARCHAR &&
                StringType::GetCollation(fn.children[0]->return_type).empty() && StringType::GetCollation(fn.return_type).empty() &&
                fn.children[1]->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT && fn.children[1]->return_type.id() == LogicalTypeId::VARCHAR &&
                fn.children[2]->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT && fn.children[2]->return_type.id() == LogicalTypeId::VARCHAR) {
                const auto &pc = fn.children[1]->Cast<BoundConstantExpression>();
                const auto &rc = fn.children[2]->Cast<BoundConstantExpression>();
                bool opts_ok = true, opts_null = false; std::string opts_str;
                if (fn.children.size() == 4) {
                    if (!fn.children[3] || fn.children[3]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT ||
                        fn.children[3]->return_type.id() != LogicalTypeId::VARCHAR) opts_ok = false;
                    else { const auto &oc = fn.children[3]->Cast<BoundConstantExpression>(); opts_null = oc.value.IsNull(); if (!opts_null) opts_str = StringValue::Get(oc.value); }
                }
                if (opts_ok) {
                    if (pc.value.IsNull() || rc.value.IsNull() || opts_null) supported = true;
                    else {
                        const std::string pat_s = StringValue::Get(pc.value), rew_s = StringValue::Get(rc.value); std::string dummy_err;
                        if ((pat_s.size() <= 120u && ValidateRegexNfaWithEngine(pat_s, &rew_s, opts_str, TENZZA_REGEX_NFA_REPLACE, 0)) ||
                            ValidateGeneralRegexpReplace(pat_s, rew_s, opts_str, dummy_err) ||
                            CanValidateUniRegexFallbackLocal(pat_s, &rew_s, opts_str)) supported = true;
                        else if (fn.children.size() == 3) { TenzzaDelimitedCaptureSpec cap_spec; supported = ParseAnchoredDelimitedCapture(pat_s, rew_s, cap_spec); }
                    }
                }
            }
            supported = supported || CanEvalLiteralRegexpReplace(fn);
            if (!supported) { fail_reason = "UNSUPPORTED_REGEXP_REPLACE: pattern or replacement is outside GPU NFA regex grammar"; return false; }
        }
    }
    bool ok = true;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) { if (ok && !ValidateExprDetailsRecursive(child, fail_reason)) ok = false; });
    return ok;
}

inline bool IsAssertZeroUnexpectedHostScalarEnvEnabled() {
    const char *e = std::getenv("TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR");
    return e != nullptr && e[0] != '\0' && e[0] != '0';
}

inline bool IsZeroMatListValueExtractLocal(const Expression &expr, const plan::ExprCapabilityOptions &opts) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) return false;
    const auto &fn = expr.Cast<BoundFunctionExpression>();
    const std::string name = CanonicalizeDuckDbFuncName(fn.function.name);
    if ((name != "list_extract" && name != "array_extract") || fn.children.size() != 2u || !fn.children[0] || !fn.children[1] ||
        fn.children[0]->GetExpressionClass() != ExpressionClass::BOUND_FUNCTION ||
        !plan::detail::IsListOrFixedArrayConstExtract(fn, name) || !ResolveColumnType(fn.return_type).Supported()) return false;
    const auto &lv = fn.children[0]->Cast<BoundFunctionExpression>();
    if (CanonicalizeDuckDbFuncName(lv.function.name) != "list_value" || !plan::detail::CheckCommonHeader(lv, nullptr, opts) ||
        plan::ClassifyExprGpuCapability(*fn.children[1], nullptr, opts) != plan::ExprGpuCapability::NATIVE_GPU) return false;
    for (size_t i = 0u; i < lv.children.size(); ++i)
        if (!lv.children[i] || plan::ClassifyExprGpuCapability(*lv.children[i], nullptr, opts) != plan::ExprGpuCapability::NATIVE_GPU) return false;
    return true;
}

inline bool ValidateExprUnsupportedFunctions(const Expression &expr, std::string &fail_reason) {
    if (!ValidateExprDetailsRecursive(expr, fail_reason)) return false;
    plan::ExprCapabilityOptions cap_opts; cap_opts.reject_volatile = false; std::string cap_reason;
    const plan::ExprGpuCapability cap = plan::ClassifyExprGpuCapability(expr, &cap_reason, cap_opts);
    if (cap == plan::ExprGpuCapability::UNSUPPORTED) {
        if (!IsAssertZeroUnexpectedHostScalarEnvEnabled() && IsZeroMatListValueExtractLocal(expr, cap_opts)) return true;
        fail_reason = cap_reason.empty() ? ("Unsupported GPU expression: " + expr.ToString()) : cap_reason;
        return false;
    }
    return true;
}

} // namespace tenzza
} // namespace duckdb
