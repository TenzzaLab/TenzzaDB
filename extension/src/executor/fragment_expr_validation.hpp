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

inline bool CanValidateUniRegexFallbackLocal(const std::string &pat, const std::string *rew,
                                             const std::string &opts) {
    bool has_non_ascii = false;
    for (size_t i = 0u; i < pat.size(); ++i) {
        if (static_cast<unsigned char>(pat[i]) >= 0x80u) {
            has_non_ascii = true;
            break;
        }
    }
    if (!has_non_ascii || pat.size() > 255u) return false;
    if (rew != nullptr && rew->size() > 255u) return false;
    bool lit_mode = false;
    for (size_t i = 0u; i < opts.size(); ++i) {
        const char ch = opts[i];
        if (ch == 'm') {
            return false;
        }
        if (ch == 'l') {
            lit_mode = true;
        }
        if (ch == 'g' && rew == nullptr) {
            return false;
        }
        if (ch != 'i' && ch != 'c' && ch != 's' && ch != 'p' && ch != 'g' && ch != 'l') {
            return false;
        }
    }
    if (lit_mode) {
        return pat.size() <= 120u;
    }
    for (size_t i = 0u; i + 1u < pat.size(); ++i) {
        if (pat[i] == '(' && pat[i + 1u] == '?') {
            if (i + 2u < pat.size() && (pat[i + 2u] == '=' || pat[i + 2u] == '!' || pat[i + 2u] == '<')) {
                return false;
            }
        }
        if (pat[i] == '\\') {
            const char nx = pat[i + 1u];
            if (nx >= '1' && nx <= '9') return false;
            ++i;
        }
    }
    return true;
}

inline bool IsAssertZeroUnexpectedHostScalarEnvEnabled() {
    const char *env = std::getenv("TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR");
    return env != nullptr && env[0] != '\0' && env[0] != '0';
}

inline bool IsOnlyNestedFuncCapabilityGap(const Expression &expr,
                                          const plan::ExprCapabilityOptions &opts) {
    if (expr.HasSubquery() || expr.HasParameter()) {
        return false;
    }
    std::string bad_coll;
    if (plan::HasNonBinaryVarcharCollationInType(expr.return_type, bad_coll) ||
        !ResolveColumnType(expr.return_type).Supported()) {
        return false;
    }
    if (plan::ClassifyExprGpuCapability(expr, nullptr, opts) !=
        plan::ExprGpuCapability::UNSUPPORTED) {
        return true;
    }
    if (plan::ClassifyExprLeafCapability(expr, nullptr, opts) ==
        plan::ExprGpuCapability::UNSUPPORTED) {
        if (expr.GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) {
            return false;
        }
        const auto &fn = expr.Cast<BoundFunctionExpression>();
        bool touches_nested = fn.return_type.IsNested();
        for (size_t i = 0u; i < fn.children.size(); ++i) {
            if (!fn.children[i]) {
                return false;
            }
            if (fn.children[i]->return_type.IsNested()) {
                touches_nested = true;
            }
        }
        if (!touches_nested) {
            return false;
        }
    }
    bool ok = true;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (ok && !IsOnlyNestedFuncCapabilityGap(child, opts)) {
            ok = false;
        }
    });
    return ok;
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
        } else if ((lname == "regexp_matches" || lname == "regexp_full_match" ||
                    lname == "regexp_extract") &&
                   fn.children.size() >= 2 && fn.children[1] &&
                   fn.children[1]->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT &&
                   fn.children[1]->return_type.id() == LogicalTypeId::VARCHAR) {
            const auto &pc = fn.children[1]->Cast<BoundConstantExpression>();
            if (!pc.value.IsNull() && pc.value.type().id() == LogicalTypeId::VARCHAR) {
                std::string opts_str;
                int32_t grp_val = 0;
                const Expression *opts_child = nullptr;
                if ((lname == "regexp_matches" || lname == "regexp_full_match") &&
                    fn.children.size() == 3) {
                    opts_child = fn.children[2].get();
                } else if (lname == "regexp_extract") {
                    if (fn.children.size() >= 3 && fn.children[2] &&
                        fn.children[2]->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT &&
                        fn.children[2]->return_type.IsIntegral()) {
                        const auto &gc = fn.children[2]->Cast<BoundConstantExpression>();
                        if (!gc.value.IsNull()) {
                            const int64_t gv = gc.value.GetValue<int64_t>();
                            grp_val = (gv >= 0 && gv <= 9) ? static_cast<int32_t>(gv) : -1;
                        }
                    }
                    if (fn.children.size() == 4) {
                        opts_child = fn.children[3].get();
                    }
                }
                if (opts_child != nullptr &&
                    opts_child->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT &&
                    opts_child->return_type.id() == LogicalTypeId::VARCHAR) {
                    const auto &oc = opts_child->Cast<BoundConstantExpression>();
                    if (!oc.value.IsNull() && oc.value.type().id() == LogicalTypeId::VARCHAR) {
                        opts_str = StringValue::Get(oc.value);
                    }
                }
                const TenzzaRegexNfaMode nfa_mode =
                    (lname == "regexp_full_match")
                        ? TENZZA_REGEX_NFA_FULL_MATCH
                        : ((lname == "regexp_extract") ? TENZZA_REGEX_NFA_EXTRACT
                                                       : TENZZA_REGEX_NFA_MATCHES);
                const std::string pat_str = StringValue::Get(pc.value);
                const bool nfa_ok =
                    (grp_val >= 0) &&
                    (nfa_mode != TENZZA_REGEX_NFA_EXTRACT || pat_str.size() <= 120u) &&
                    ValidateRegexNfaWithEngine(pat_str, nullptr, opts_str, nfa_mode, grp_val);
                if (!nfa_ok &&
                    !CanValidateUniRegexFallbackLocal(pat_str, nullptr, opts_str) &&
                    !ValidateExtendedRegexpPatternAndOptions(pat_str, opts_str, fail_reason)) {
                    return false;
                }
            }
        }
        if (lname == "date_trunc" || lname == "datetrunc") {
            if (!ValidateDateTruncForExec(fn, fail_reason)) {
                return false;
            }
        } else if (lname == "regexp_replace") {
            bool supported = false;
            if ((fn.children.size() == 3 || fn.children.size() == 4) && fn.children[0] &&
                fn.children[1] && fn.children[2] &&
                fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
                fn.return_type.id() == LogicalTypeId::VARCHAR &&
                StringType::GetCollation(fn.children[0]->return_type).empty() &&
                StringType::GetCollation(fn.return_type).empty() &&
                fn.children[1]->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT &&
                fn.children[2]->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT &&
                fn.children[1]->return_type.id() == LogicalTypeId::VARCHAR &&
                fn.children[2]->return_type.id() == LogicalTypeId::VARCHAR) {
                const auto &pc = fn.children[1]->Cast<BoundConstantExpression>();
                const auto &rc = fn.children[2]->Cast<BoundConstantExpression>();
                bool opts_ok = true;
                bool opts_null = false;
                std::string opts_str;
                if (fn.children.size() == 4) {
                    if (!fn.children[3] ||
                        fn.children[3]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT ||
                        fn.children[3]->return_type.id() != LogicalTypeId::VARCHAR) {
                        opts_ok = false;
                    } else {
                        const auto &oc = fn.children[3]->Cast<BoundConstantExpression>();
                        opts_null = oc.value.IsNull();
                        if (!opts_null) {
                            opts_str = StringValue::Get(oc.value);
                        }
                    }
                }
                if (opts_ok) {
                    if (pc.value.IsNull() || rc.value.IsNull() || opts_null) {
                        supported = true;
                    } else {
                        const std::string pat_s = StringValue::Get(pc.value);
                        const std::string rew_s = StringValue::Get(rc.value);
                        std::string dummy_err;
                        if ((pat_s.size() <= 120u &&
                             ValidateRegexNfaWithEngine(pat_s, &rew_s, opts_str,
                                                        TENZZA_REGEX_NFA_REPLACE, 0)) ||
                            ValidateGeneralRegexpReplace(pat_s, rew_s, opts_str, dummy_err) ||
                            CanValidateUniRegexFallbackLocal(pat_s, &rew_s, opts_str)) {
                            supported = true;
                        } else if (fn.children.size() == 3) {
                            TenzzaDelimitedCaptureSpec cap_spec;
                            supported = ParseAnchoredDelimitedCapture(pat_s, rew_s, cap_spec);
                        }
                    }
                }
            }
            supported = supported || CanEvalLiteralRegexpReplace(fn);
            if (!supported) {
                fail_reason =
                    "UNSUPPORTED_REGEXP_REPLACE: pattern or replacement is outside GPU NFA regex grammar";
                return false;
            }
        }
    }
    bool ok = true;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (ok && !ValidateExprDetailsRecursive(child, fail_reason)) {
            ok = false;
        }
    });
    return ok;
}

inline bool ValidateExprUnsupportedFunctions(const Expression &expr, std::string &fail_reason) {
    if (!ValidateExprDetailsRecursive(expr, fail_reason)) {
        return false;
    }
    plan::ExprCapabilityOptions cap_opts;
    cap_opts.reject_volatile = false;
    std::string cap_reason;
    const plan::ExprGpuCapability cap =
        plan::ClassifyExprGpuCapability(expr, &cap_reason, cap_opts);
    if (cap == plan::ExprGpuCapability::UNSUPPORTED) {
        if (!IsAssertZeroUnexpectedHostScalarEnvEnabled() &&
            IsOnlyNestedFuncCapabilityGap(expr, cap_opts)) {
            return true;
        }
        fail_reason =
            cap_reason.empty() ? ("Unsupported GPU expression: " + expr.ToString()) : cap_reason;
        return false;
    }
    return true;
}

} // namespace tenzza
} // namespace duckdb
