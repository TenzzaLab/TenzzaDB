// SPDX-License-Identifier: Apache-2.0 AND LicenseRef-MITNAR-1.0
// Dynamic temporal unit changes are licensed under LicenseRef-MITNAR-1.0.
// Original code: Apache-2.0. Relational key, scalar dictionary and cast range changes: MITNAR-1.0, TenzzaLab 2026.
// Unified Pure-AST Expression Analysis, Projection Inlining, ZoneMap Pruning,
// Inline E3/E5 Validation, LocalDict/DictLift Analysis, Star-Join Shape, and
// DAG Superset Synthesis (Slice S-5B1f). Strict -std=c++11; ZERO executor/ or optimizer/ includes.

#include "planner/expr_ast_analysis.hpp"

#include "abi/column_bridge.hpp"
#include "abi/engine_loader.hpp"
#include "plan/func_alias_canonical.hpp"
#include "plan/substring_slice.hpp"
#include "plan/gpu_capability_contract.hpp"
#include "planner/column_type.hpp"
#include "planner/expr_cast_policy.hpp"
#include "planner/expr_compiler/condition_policy.hpp"
#include "planner/fragment_expr_validation.hpp"
#include "storage/gpu_column_store_loader.hpp"
#include "storage/table_cache_invalidation.hpp"
#include "storage/tzdb_duck_bridge.hpp"
#include "storage/tzdb_table_function.hpp"
#include "tenzza_sort_api.h"

#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/decimal.hpp"
#include "duckdb/common/types/hugeint.hpp"
#include "duckdb/common/types/string_type.hpp"
#include "duckdb/function/table/table_scan.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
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
#include <cstdlib>
#include <limits>
#include <set>
#include <utility>

namespace duckdb {
namespace tenzza {
namespace ast_analysis {

namespace {

static const uint32_t kMaxDictLiftCard = 262144u, kMaxDictLiftCardBase = 65536u;
static const uint64_t kMaxLocalDictSumComputed = 4194304ULL, kMaxLocalDictSumBare = 524288ULL;

bool IsComplexUnrewritableClass(ExpressionClass c) {
    return c == ExpressionClass::BOUND_SUBQUERY || c == ExpressionClass::BOUND_LAMBDA ||
           c == ExpressionClass::BOUND_LAMBDA_REF || c == ExpressionClass::BOUND_PARAMETER;
}

template <typename Fn>
bool RewriteExprTree(unique_ptr<Expression> &expr_ptr, int depth, int max_depth,
                     bool reject_complex, const Fn &on_leaf) {
    if (!expr_ptr || depth > max_depth) return false;
    bool handled = false;
    if (!on_leaf(expr_ptr, handled)) return false;
    if (handled) return true;
    if (reject_complex && IsComplexUnrewritableClass(expr_ptr->GetExpressionClass())) return false;
    bool ok = true;
    ExpressionIterator::EnumerateChildren(*expr_ptr, [&](unique_ptr<Expression> &ch) {
        if (ok && ch && !RewriteExprTree(ch, depth + 1, max_depth, reject_complex, on_leaf)) ok = false;
    });
    return ok;
}

bool WalkNonBinaryCollation(const Expression &expr, std::string &found) {
    if (plan::HasNonBinaryVarcharCollationInType(expr.return_type, found)) return true;
    bool hit = false;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &c) { if (!hit && WalkNonBinaryCollation(c, found)) hit = true; });
    return hit;
}

bool IsSafeNonThrowingCast(const LogicalType &src, const LogicalType &dst, NonThrowingProofMode mode) {
    if (src == dst || IsLosslessIntWidening(src, dst, mode == NonThrowingProofMode::SCAN_LIMIT_PROJ)) return true;
    const LogicalTypeId sid = src.id(), did = dst.id();
    if (sid == LogicalTypeId::TIMESTAMP && did == LogicalTypeId::DATE) return true;
    const bool s_int = IsIntegralTypeId(sid) || sid == LogicalTypeId::HUGEINT || sid == LogicalTypeId::UHUGEINT;
    const bool s_num = s_int || sid == LogicalTypeId::FLOAT || sid == LogicalTypeId::DOUBLE ||
                       sid == LogicalTypeId::DECIMAL || sid == LogicalTypeId::BOOLEAN;
    if (mode == NonThrowingProofMode::PAYLOAD_PRUNER) {
        if (did == LogicalTypeId::VARCHAR) return true;
        if (did == LogicalTypeId::DOUBLE || did == LogicalTypeId::FLOAT)
            return IsIntegralTypeId(sid) || sid == LogicalTypeId::BOOLEAN || sid == LogicalTypeId::FLOAT || sid == LogicalTypeId::DECIMAL;
        return did == LogicalTypeId::BOOLEAN && IsIntegralTypeId(sid);
    }
    if (did == LogicalTypeId::VARCHAR)
        return s_num || sid == LogicalTypeId::DATE || sid == LogicalTypeId::TIMESTAMP || sid == LogicalTypeId::TIMESTAMP_SEC ||
               sid == LogicalTypeId::TIMESTAMP_MS || sid == LogicalTypeId::TIMESTAMP_NS || sid == LogicalTypeId::VARCHAR;
    return ((did == LogicalTypeId::BOOLEAN || did == LogicalTypeId::DOUBLE) && s_num) ||
           (did == LogicalTypeId::FLOAT && (s_int || sid == LogicalTypeId::FLOAT || sid == LogicalTypeId::BOOLEAN));
}

bool IsNonThrowingExprRec(const Expression &expr, NonThrowingProofMode mode, int depth) {
    if (depth > 32 || expr.IsVolatile() || expr.HasSubquery() || ExprContainsErrorFunc(expr)) return false;
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF || cls == ExpressionClass::BOUND_REF || cls == ExpressionClass::BOUND_CONSTANT) return true;
    if (cls == ExpressionClass::BOUND_CAST) {
        const auto &ce = expr.Cast<BoundCastExpression>();
        return ce.child && !TryCastMayThrow(ce.child->return_type, ce.return_type) &&
               (ce.try_cast || IsSafeNonThrowingCast(ce.child->return_type, ce.return_type, mode)) &&
               IsNonThrowingExprRec(*ce.child, mode, depth + 1);
    }
    if (cls == ExpressionClass::BOUND_OPERATOR) {
        const ExpressionType et = expr.Cast<BoundOperatorExpression>().GetExpressionType();
        if (et != ExpressionType::OPERATOR_IS_NULL && et != ExpressionType::OPERATOR_IS_NOT_NULL &&
            et != ExpressionType::OPERATOR_NOT && et != ExpressionType::OPERATOR_COALESCE &&
            et != ExpressionType::COMPARE_IN && et != ExpressionType::COMPARE_NOT_IN) return false;
    } else if (cls == ExpressionClass::BOUND_FUNCTION) {
        const auto &fn = expr.Cast<BoundFunctionExpression>();
        const std::string ln = CanonicalFuncName(fn);
        const bool ret_flt = (fn.return_type.id() == LogicalTypeId::FLOAT || fn.return_type.id() == LogicalTypeId::DOUBLE);
        static const char *const kCommonSafe[] = {
            "lower","upper","trim","ltrim","rtrim","substring","left","right","length","strlen","octet_length",
            "strpos","concat","||","concat_ws","replace","prefix","suffix","contains","~~","!~~","~~*","!~~*",
            "year","month","day","hour","minute","second","dayofweek","dayofyear","week","quarter","epoch",
            "nullif","greatest","least","&","|","xor","~"};
        static const char *const kCommonFlt[] = {"+","-","*","/","abs","floor","ceil","trunc"};
        static const char *const kScanExtra[] = {
            ">>","coalesce","isnull","isnotnull","not","hash","md5","sha256","bit_length","char_length",
            "character_length","ascii","unicode","lcase","ucase","btrim","substr","instr","position","reverse",
            "like_escape","ilike_escape","glob","dow","doy"};
        auto in_list = [&](const char *const *arr, size_t n) {
            for (size_t i = 0u; i < n; ++i) if (ln == arr[i]) return true;
            return false;
        };
        bool ok = in_list(kCommonSafe, sizeof(kCommonSafe) / sizeof(kCommonSafe[0])) ||
                  (ret_flt && in_list(kCommonFlt, sizeof(kCommonFlt) / sizeof(kCommonFlt[0])));
        if (!ok && mode == NonThrowingProofMode::PAYLOAD_PRUNER) {
            ok = StringUtil::StartsWith(ln, "__internal_decompress_") ||
                 StringUtil::StartsWith(ln, "__internal_compress_string_") ||
                 StringUtil::StartsWith(ln, "__internal_compress_integral_") ||
                 ln == "sign" ||
                 ((ln == "date_trunc" || ln == "datetrunc" || ln == "date_part" || ln == "datepart" || ln == "extract") &&
                  !fn.children.empty() && fn.children[0] && fn.children[0]->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) ||
                 (ret_flt && (ln == "exp" || ln == "round")) ||
                 ((ln == "regexp_replace" || ln == "regexp_matches" || ln == "regexp_full_match" || (ln == "regexp_extract" && fn.children.size() == 2u)) &&
                  fn.children.size() >= 2u && fn.children[1] && fn.children[1]->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT);
        } else if (!ok) {
            ok = in_list(kScanExtra, sizeof(kScanExtra) / sizeof(kScanExtra[0])) ||
                 StringUtil::StartsWith(ln, "__internal_decompress_") ||
                 StringUtil::StartsWith(ln, "__internal_compress_string_") ||
                 StringUtil::StartsWith(ln, "__internal_compress_integral_") ||
                 (ret_flt && (ln == "sign" || ln == "ceiling")) ||
                 ((ln == "regexp_replace" || ln == "regexp_matches" || ln == "regexp_extract") &&
                  fn.children.size() >= 2u && fn.children[1] && fn.children[1]->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) ||
                 ((ln == "date_trunc" || ln == "datetrunc" || ln == "date_part" || ln == "datepart" || ln == "extract") &&
                  !fn.children.empty() && fn.children[0] && fn.children[0]->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT);
        }
        if (!ok) return false;
    } else if (cls != ExpressionClass::BOUND_COMPARISON && cls != ExpressionClass::BOUND_BETWEEN &&
               cls != ExpressionClass::BOUND_CONJUNCTION && cls != ExpressionClass::BOUND_CASE) return false;
    bool all_ok = true;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &c) { if (all_ok && !IsNonThrowingExprRec(c, mode, depth + 1)) all_ok = false; });
    return all_ok;
}

struct TzdbZoneMapNode {
    enum Kind { AND_NODE = 0, OR_NODE = 1, CMP = 2, IS_NULL = 3, IS_NOT_NULL = 4, IN_LIST = 5, ALWAYS_FALSE = 6 };
    Kind kind; uint32_t cidx; LogicalType col_type; ExpressionType cmp_type;
    Value cmp_val; std::vector<Value> in_vals; std::vector<TzdbZoneMapNode> children;
    TzdbZoneMapNode() : kind(CMP), cidx(0u), col_type(LogicalType::INVALID), cmp_type(ExpressionType::INVALID) {}
};

TzdbZoneMapNode MakeCmpZmNode(uint32_t cidx, const LogicalType &ct, ExpressionType op, const Value &v) {
    TzdbZoneMapNode n; n.kind = TzdbZoneMapNode::CMP; n.cidx = cidx; n.col_type = ct; n.cmp_type = op; n.cmp_val = v; return n;
}

ExpressionType InvertZoneMapCmp(ExpressionType op) {
    switch (op) {
    case ExpressionType::COMPARE_EQUAL: return ExpressionType::COMPARE_NOTEQUAL;
    case ExpressionType::COMPARE_NOTEQUAL: return ExpressionType::COMPARE_EQUAL;
    case ExpressionType::COMPARE_LESSTHAN: return ExpressionType::COMPARE_GREATERTHANOREQUALTO;
    case ExpressionType::COMPARE_LESSTHANOREQUALTO: return ExpressionType::COMPARE_GREATERTHAN;
    case ExpressionType::COMPARE_GREATERTHAN: return ExpressionType::COMPARE_LESSTHANOREQUALTO;
    case ExpressionType::COMPARE_GREATERTHANOREQUALTO: return ExpressionType::COMPARE_LESSTHAN;
    default: return ExpressionType::INVALID;
    }
}

bool ResolveDirectPruneCol(const Expression &e, const TzdbTableHandle &tz, const std::vector<TzdbPruneColMeta> &cols,
                           const std::unordered_map<uint64_t, size_t> &b2s, bool allow_widen, size_t &slot_out, bool &widened_out) {
    widened_out = false; const Expression *cur = &e;
    if (allow_widen && cur->GetExpressionClass() == ExpressionClass::BOUND_CAST) {
        const auto &ce = cur->Cast<BoundCastExpression>();
        if (!ce.try_cast && ce.child && IsLosslessIntWidening(ce.child->return_type, ce.return_type, false)) { cur = ce.child.get(); widened_out = true; }
    }
    size_t idx = cols.size();
    if (cur->GetExpressionClass() == ExpressionClass::BOUND_REF) idx = static_cast<size_t>(cur->Cast<BoundReferenceExpression>().index);
    else if (cur->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        const auto &cr = cur->Cast<BoundColumnRefExpression>(); if (cr.depth != 0) return false;
        auto it = b2s.find(PackBindingKey(cr.binding)); if (it != b2s.end()) idx = it->second;
    }
    if (idx < cols.size() && !cols[idx].is_row_id && cols[idx].cidx < tz.num_cols()) { slot_out = idx; return true; }
    return false;
}

bool TryBuildTzdbZoneMapNode(const Expression &e, const TzdbTableHandle &tz, const std::vector<TzdbPruneColMeta> &cols,
                             const std::unordered_map<uint64_t, size_t> &b2s, int depth, bool allow_widen,
                             bool allow_or_between, bool abort_impure, bool &abort_all, TzdbZoneMapNode &out, bool negated = false) {
    if (e.IsVolatile() || e.HasSubquery() || ExprContainsErrorFunc(e)) { if (abort_impure) abort_all = true; return false; }
    if (depth > 32) return false;
    const ExpressionClass cls = e.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_CONJUNCTION) {
        const auto &cj = e.Cast<BoundConjunctionExpression>(); const ExpressionType et = cj.GetExpressionType();
        if ((et != ExpressionType::CONJUNCTION_AND && et != ExpressionType::CONJUNCTION_OR) || cj.children.empty()) return false;
        const bool want_and = (et == ExpressionType::CONJUNCTION_AND) != negated;
        if (!want_and && !allow_or_between) return false;
        TzdbZoneMapNode node; node.kind = want_and ? TzdbZoneMapNode::AND_NODE : TzdbZoneMapNode::OR_NODE;
        for (size_t i = 0u; i < cj.children.size(); ++i) {
            if (!cj.children[i]) { if (abort_impure) abort_all = true; return false; }
            TzdbZoneMapNode ch;
            const bool ok = TryBuildTzdbZoneMapNode(*cj.children[i], tz, cols, b2s, depth + 1, allow_widen, allow_or_between, abort_impure, abort_all, ch, negated);
            if (abort_all) return false;
            if (ok) node.children.push_back(std::move(ch)); else if (!want_and) return false;
        }
        if (node.children.empty()) return false;
        out = (node.children.size() == 1u) ? std::move(node.children[0]) : std::move(node); return true;
    }
    size_t fslot = 0u; bool widened = false;
    if (cls == ExpressionClass::BOUND_COMPARISON) {
        const auto &cmp = e.Cast<BoundComparisonExpression>(); const ExpressionType et = cmp.GetExpressionType();
        if ((et != ExpressionType::COMPARE_EQUAL && et != ExpressionType::COMPARE_NOTEQUAL && et != ExpressionType::COMPARE_LESSTHAN &&
             et != ExpressionType::COMPARE_LESSTHANOREQUALTO && et != ExpressionType::COMPARE_GREATERTHAN && et != ExpressionType::COMPARE_GREATERTHANOREQUALTO) ||
            !cmp.left || !cmp.right) return false;
        ExpressionType eff_op = et; const Value *cval = nullptr;
        if (ResolveDirectPruneCol(*cmp.left, tz, cols, b2s, allow_widen, fslot, widened) && cmp.right->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT)
            cval = &cmp.right->Cast<BoundConstantExpression>().value;
        else if (ResolveDirectPruneCol(*cmp.right, tz, cols, b2s, allow_widen, fslot, widened) && cmp.left->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
            eff_op = FlipComparisonType(et); cval = &cmp.left->Cast<BoundConstantExpression>().value;
        }
        if (negated) eff_op = InvertZoneMapCmp(eff_op);
        Value ev; if (!cval || cval->IsNull() || eff_op == ExpressionType::INVALID) return false;
        if (widened) { if (!TryNarrowConstValue(*cval, cols[fslot].logical_type, ev)) return false; }
        else if (!allow_widen && cval->type() != cols[fslot].logical_type) return false;
        else ev = *cval;
        out = MakeCmpZmNode(cols[fslot].cidx, cols[fslot].logical_type, eff_op, ev); return true;
    }
    if (allow_or_between && cls == ExpressionClass::BOUND_BETWEEN) {
        const auto &bt = e.Cast<BoundBetweenExpression>();
        if (!bt.input || !bt.lower || !bt.upper || !ResolveDirectPruneCol(*bt.input, tz, cols, b2s, allow_widen, fslot, widened) ||
            bt.lower->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT || bt.upper->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) return false;
        const Value &lv = bt.lower->Cast<BoundConstantExpression>().value, &uv = bt.upper->Cast<BoundConstantExpression>().value;
        const ExpressionType lop = bt.lower_inclusive ? ExpressionType::COMPARE_GREATERTHANOREQUALTO : ExpressionType::COMPARE_GREATERTHAN;
        const ExpressionType uop = bt.upper_inclusive ? ExpressionType::COMPARE_LESSTHANOREQUALTO : ExpressionType::COMPARE_LESSTHAN;
        TzdbZoneMapNode bn; bn.kind = negated ? TzdbZoneMapNode::OR_NODE : TzdbZoneMapNode::AND_NODE; Value ev;
        if (!lv.IsNull() && (!widened || TryNarrowConstValue(lv, cols[fslot].logical_type, ev)))
            bn.children.push_back(MakeCmpZmNode(cols[fslot].cidx, cols[fslot].logical_type, negated ? InvertZoneMapCmp(lop) : lop, widened ? ev : lv));
        else if (negated) return false;
        if (!uv.IsNull() && (!widened || TryNarrowConstValue(uv, cols[fslot].logical_type, ev)))
            bn.children.push_back(MakeCmpZmNode(cols[fslot].cidx, cols[fslot].logical_type, negated ? InvertZoneMapCmp(uop) : uop, widened ? ev : uv));
        else if (negated) return false;
        if (bn.children.empty()) return false;
        out = (bn.children.size() == 1u) ? std::move(bn.children[0]) : std::move(bn); return true;
    }
    if (cls == ExpressionClass::BOUND_OPERATOR) {
        const auto &op = e.Cast<BoundOperatorExpression>(); const ExpressionType et = op.GetExpressionType();
        if (et == ExpressionType::OPERATOR_NOT && op.children.size() == 1u && op.children[0]) {
            return TryBuildTzdbZoneMapNode(*op.children[0], tz, cols, b2s, depth + 1, allow_widen, allow_or_between, abort_impure, abort_all, out, !negated);
        }
        if ((et == ExpressionType::OPERATOR_IS_NULL || et == ExpressionType::OPERATOR_IS_NOT_NULL) &&
            op.children.size() == 1u && op.children[0] && ResolveDirectPruneCol(*op.children[0], tz, cols, b2s, allow_widen, fslot, widened)) {
            const bool eff_is_null = (et == ExpressionType::OPERATOR_IS_NULL) != negated;
            out = TzdbZoneMapNode(); out.kind = eff_is_null ? TzdbZoneMapNode::IS_NULL : TzdbZoneMapNode::IS_NOT_NULL;
            out.cidx = cols[fslot].cidx; out.col_type = cols[fslot].logical_type; return true;
        }
        if ((et == ExpressionType::COMPARE_IN || et == ExpressionType::COMPARE_NOT_IN) && op.children.size() >= 2u &&
            op.children[0] && ResolveDirectPruneCol(*op.children[0], tz, cols, b2s, allow_widen, fslot, widened)) {
            const bool eff_not_in = (et == ExpressionType::COMPARE_NOT_IN) != negated;
            std::vector<Value> vals; vals.reserve(op.children.size() - 1u); bool saw_null = false;
            for (size_t c = 1u; c < op.children.size(); ++c) {
                if (!op.children[c] || op.children[c]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) return false;
                const Value &cv = op.children[c]->Cast<BoundConstantExpression>().value;
                if (cv.IsNull()) { saw_null = true; if (negated || (!eff_not_in && !allow_widen)) return false; continue; }
                Value ecv = cv;
                if (widened) { if (!TryNarrowConstValue(cv, cols[fslot].logical_type, ecv)) { if (eff_not_in) continue; return false; } }
                else if (!allow_widen && cv.type() != cols[fslot].logical_type) return false;
                vals.push_back(std::move(ecv));
            }
            if (eff_not_in) {
                if (saw_null) { out = TzdbZoneMapNode(); out.kind = TzdbZoneMapNode::ALWAYS_FALSE; return true; }
                if (vals.empty()) return false;
                TzdbZoneMapNode an; an.kind = TzdbZoneMapNode::AND_NODE; an.children.reserve(vals.size());
                for (size_t j = 0u; j < vals.size(); ++j)
                    an.children.push_back(MakeCmpZmNode(cols[fslot].cidx, cols[fslot].logical_type, ExpressionType::COMPARE_NOTEQUAL, vals[j]));
                out = (an.children.size() == 1u) ? std::move(an.children[0]) : std::move(an); return true;
            }
            if (vals.empty()) return false;
            out = TzdbZoneMapNode(); out.kind = TzdbZoneMapNode::IN_LIST; out.cidx = cols[fslot].cidx; out.col_type = cols[fslot].logical_type; out.in_vals = std::move(vals); return true;
        }
    }
    if (e.return_type.id() == LogicalTypeId::BOOLEAN && ResolveDirectPruneCol(e, tz, cols, b2s, false, fslot, widened)) {
        out = MakeCmpZmNode(cols[fslot].cidx, cols[fslot].logical_type, ExpressionType::COMPARE_EQUAL, Value::BOOLEAN(!negated)); return true;
    }
    return false;
}

bool EvalTzdbZoneMapNodeForRg(const TzdbTableHandle &tz, const TzdbZoneMapNode &node, uint32_t rg) {
    switch (node.kind) {
    case TzdbZoneMapNode::AND_NODE:
        for (size_t i = 0u; i < node.children.size(); ++i) if (!EvalTzdbZoneMapNodeForRg(tz, node.children[i], rg)) return false;
        return true;
    case TzdbZoneMapNode::OR_NODE:
        for (size_t i = 0u; i < node.children.size(); ++i) if (EvalTzdbZoneMapNodeForRg(tz, node.children[i], rg)) return true;
        return false;
    case TzdbZoneMapNode::CMP: return RowGroupPruner::EvalTzdbComparisonValue(tz.col_schema(node.cidx), tz.chunk(node.cidx, rg), node.cmp_type, node.cmp_val, node.col_type);
    case TzdbZoneMapNode::IS_NULL: return tz.chunk(node.cidx, rg).zone_map.null_count > 0ULL;
    case TzdbZoneMapNode::IS_NOT_NULL: { const auto &cd = tz.chunk(node.cidx, rg); return cd.row_count > 0u && cd.validity_mode != TZDB_VAL_ALL_NULL && cd.zone_map.null_count < cd.row_count; }
    case TzdbZoneMapNode::IN_LIST: {
        const auto &cd = tz.chunk(node.cidx, rg); const auto &sc = tz.col_schema(node.cidx);
        for (size_t j = 0u; j < node.in_vals.size(); ++j) if (RowGroupPruner::EvalTzdbComparisonValue(sc, cd, ExpressionType::COMPARE_EQUAL, node.in_vals[j], node.col_type)) return true;
        return false;
    }
    case TzdbZoneMapNode::ALWAYS_FALSE: return false;
    default: return true;
    }
}

bool EvalScanTableFiltersOnTzdbRg(const TzdbTableHandle &tz, const ExecNode &scan_node,
                                  const std::vector<TzdbGpuColSpec> &batch_cols,
                                  const std::unordered_map<idx_t, size_t> &rel_to_slot, uint32_t rg) {
    if (!scan_node.table_filters) return true;
    for (const auto &entry : scan_node.table_filters->filters) {
        if (!entry.second) continue;
        const TzdbGpuColSpec &sp = batch_cols[rel_to_slot.at(entry.first)];
        if (!sp.is_row_id && !RowGroupPruner::EvalTableFilterOnTzdbChunk(*entry.second, tz.col_schema(sp.cidx), tz.chunk(sp.cidx, rg), sp.logical_type)) return false;
    }
    return true;
}

inline bool IsInlineIntOrBool(uint8_t dt) { return dt == TENZZA_DTYPE_BOOL || (dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_U64); }
inline bool IsLocalDictIntDType(TenzzaDType dt) { return (dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_U64) || dt == TENZZA_DTYPE_I128; }
inline uint32_t InlineBitsForSpanU64(uint64_t sp) { uint32_t b = (sp == 0ULL) ? 1u : 0u; while (sp != 0ULL) { ++b; sp >>= 1u; } return b; }
bool ValidatePeelNodeExprs(const ExecNode &n) {
    for (size_t i = 0u; i < n.expressions.size(); ++i) {
        if (!n.expressions[i]) return false;
        CheckNonBinaryCollationOrThrowAst(*n.expressions[i]);
        if (n.expressions[i]->IsVolatile() || n.expressions[i]->HasSubquery() || ExprContainsErrorFunc(*n.expressions[i])) return false;
    }
    return true;
}
uint64_t TemporalExtractUpper(const std::string &u) {
    if (u == "dow" || u == "dayofweek" || u == "isodow") return 8ULL;
    if (u == "quarter" || u == "quarters") return 5ULL;
    if (u == "month" || u == "mon" || u == "months" || u == "mons") return 13ULL;
    if (u == "hour" || u == "hr" || u == "hours" || u == "hrs") return 25ULL;
    if (u == "day" || u == "dayofmonth" || u == "days") return 32ULL;
    if (u == "week" || u == "weeks") return 55ULL;
    if (u == "minute" || u == "min" || u == "minutes" || u == "mins" || u == "second" || u == "sec" || u == "seconds" || u == "secs") return 61ULL;
    return (u == "doy" || u == "dayofyear") ? 367ULL : 0ULL;
}
uint64_t InferStaticExprNdvUpper(const Expression *e) {
    uint64_t best = 0ULL;
    auto upd = [&](uint64_t u) { if (u > 0ULL && (best == 0ULL || u < best)) best = u; };
    for (int d = 0; d < 8 && e; ++d) {
        const LogicalTypeId id = e->return_type.id();
        if (id == LogicalTypeId::BOOLEAN) upd(3ULL);
        else if (id == LogicalTypeId::TINYINT || id == LogicalTypeId::UTINYINT) upd(257ULL);
        else if (id == LogicalTypeId::SMALLINT || id == LogicalTypeId::USMALLINT) upd(65537ULL);
        const ExpressionClass ec = e->GetExpressionClass();
        if (ec == ExpressionClass::BOUND_CONSTANT) { upd(1ULL); break; }
        if (ec == ExpressionClass::BOUND_CAST) { e = e->Cast<BoundCastExpression>().child.get(); continue; }
        if (ec == ExpressionClass::BOUND_FUNCTION) {
            const auto &fn = e->Cast<BoundFunctionExpression>(); const std::string c = CanonicalFuncName(fn);
            if (c == "__internal_compress_integral_utinyint") upd(257ULL);
            else if (c == "__internal_compress_integral_usmallint") upd(65537ULL);
            else if (fn.children.size() == 1u && fn.children[0]) upd(TemporalExtractUpper(c));
            else if ((c == "date_part" || c == "extract") && fn.children.size() == 2u && fn.children[0] && fn.children[0]->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
                const Value &uv = fn.children[0]->Cast<BoundConstantExpression>().value;
                if (!uv.IsNull() && uv.type().id() == LogicalTypeId::VARCHAR) upd(TemporalExtractUpper(StringUtil::Lower(StringValue::Get(uv))));
            }
        }
        break;
    }
    return best;
}
void MarkUncondUpperProjRefs(const Expression &expr, const ExecNode &proj_node, std::vector<uint8_t> &strict_out) {
    size_t slot = 0u;
    if (ResolveExprColSlotAst(expr, proj_node.output_bindings, strict_out.size(), slot)) { strict_out[slot] = 1u; return; }
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF || cls == ExpressionClass::BOUND_REF || cls == ExpressionClass::BOUND_CASE || cls == ExpressionClass::BOUND_CONJUNCTION ||
        (cls == ExpressionClass::BOUND_OPERATOR && expr.Cast<BoundOperatorExpression>().GetExpressionType() == ExpressionType::OPERATOR_COALESCE) ||
        (cls == ExpressionClass::BOUND_FUNCTION && CanonicalFuncName(expr.Cast<BoundFunctionExpression>()) == "nullif")) return;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &c) { MarkUncondUpperProjRefs(c, proj_node, strict_out); });
}
bool AnalyzeSimpleTzdbChain(ClientContext &client, const ExecNode &root, std::shared_ptr<TzdbTableHandle> &tz_out, bool &unfiltered_out) {
    tz_out.reset(); unfiltered_out = false; const ExecNode *cur = &root; size_t np = 0u, nf = 0u;
    while (cur && cur->kind == ExecNodeKind::PROJECTION && np < 2u && cur->children.size() == 1u && cur->children[0]) { ++np; cur = cur->children[0].get(); }
    while (cur && cur->kind == ExecNodeKind::FILTER && nf < 2u && cur->children.size() == 1u && cur->children[0]) { ++nf; cur = cur->children[0].get(); }
    if (!cur || cur->kind != ExecNodeKind::SEQ_SCAN || !cur->bind_data || !cur->table_function.projection_pushdown) return false;
    std::shared_ptr<TzdbTableHandle> tz = ResolveTzdbHandleForScan(client, *cur);
    if (!tz || tz->rg_count() == 0u || tz->total_rows() == 0ULL || cur->output_bindings.empty()) return false;
    tz_out = std::move(tz); unfiltered_out = (nf == 0u && (!cur->table_filters || cur->table_filters->filters.empty())); return true;
}
bool InlineSlotExprsCache(unique_ptr<Expression> &ep, const std::unordered_map<uint64_t, uint32_t> &bmap, const std::vector<unique_ptr<Expression>> &slots) {
    return RewriteExprTree(ep, 0, 32, false, [&](unique_ptr<Expression> &e, bool &handled) -> bool {
        const ExpressionClass cls = e->GetExpressionClass();
        if (cls != ExpressionClass::BOUND_COLUMN_REF && cls != ExpressionClass::BOUND_REF) return true;
        size_t idx = slots.size();
        if (cls == ExpressionClass::BOUND_REF) idx = static_cast<size_t>(e->Cast<BoundReferenceExpression>().index);
        else { const auto &cr = e->Cast<BoundColumnRefExpression>(); if (cr.depth != 0) return false; auto it = bmap.find(PackBindingKey(cr.binding)); if (it != bmap.end()) idx = it->second; }
        if (idx >= slots.size() || !slots[idx]) return false;
        e = slots[idx]->Copy(); handled = true; return true;
    });
}
struct BaseScanInputLineage {
    const ExecNode *scan; std::vector<unique_ptr<Expression>> slot_exprs, inlined_scan_exprs, inlined_filter_exprs;
    std::unordered_map<uint64_t, uint32_t> bind_to_slot;
    BaseScanInputLineage() : scan(nullptr) {}
};
bool ExtractBaseScanInputLineage(const ExecNode &agg_node, BaseScanInputLineage &out) {
    out = BaseScanInputLineage(); if (agg_node.children.size() != 1u || !agg_node.children[0]) return false;
    std::vector<const ExecNode *> chain; const ExecNode *cur = agg_node.children[0].get();
    while (cur && chain.size() < 6u && (cur->kind == ExecNodeKind::FILTER || cur->kind == ExecNodeKind::PROJECTION)) {
        if (cur->children.size() != 1u || !cur->children[0] || (cur->kind == ExecNodeKind::PROJECTION && cur->is_scalar_subquery_error_guard) ||
            (cur->kind == ExecNodeKind::FILTER && cur->has_qualify_topk)) return false;
        chain.push_back(cur); cur = cur->children[0].get();
    }
    if (!cur || cur->kind != ExecNodeKind::SEQ_SCAN || !cur->table_function.projection_pushdown) return false;
    const ExecNode &scan = *cur; const bool use_p = !scan.projection_ids.empty(); const size_t n_out = scan.output_bindings.size();
    if (!n_out || scan.output_types.size() != n_out) return false;
    std::vector<unique_ptr<Expression>> cur_slots; cur_slots.reserve(n_out); std::unordered_map<uint64_t, uint32_t> cur_bmap;
    for (size_t i = 0u; i < n_out; ++i) {
        if (use_p && i >= scan.projection_ids.size()) return false;
        const idx_t rel = use_p ? scan.projection_ids[i] : static_cast<idx_t>(i); if (rel >= scan.column_ids.size()) return false;
        const ColumnIndex &ci = scan.column_ids[rel];
        if (ci.IsEmptyColumn()) { cur_slots.push_back(nullptr); continue; }
        if (ci.IsVirtualColumn() || ci.IsRowIdColumn() || !ci.GetChildIndexes().empty()) return false;
        const idx_t phys = ci.GetPrimaryIndex(); if (phys >= scan.scan_returned_types.size()) return false;
        cur_slots.push_back(make_uniq<BoundReferenceExpression>(scan.scan_returned_types[phys], phys));
        cur_bmap[PackBindingKey(scan.output_bindings[i])] = static_cast<uint32_t>(i);
    }
    for (size_t i = 0u; i < scan.expressions.size(); ++i) {
        if (!scan.expressions[i]) continue; unique_ptr<Expression> cp = scan.expressions[i]->Copy();
        if (!InlineSlotExprsCache(cp, cur_bmap, cur_slots)) return false; out.inlined_scan_exprs.push_back(std::move(cp));
    }
    for (size_t idx = chain.size(); idx > 0u; --idx) {
        const ExecNode &st = *chain[idx - 1u];
        if (st.kind == ExecNodeKind::FILTER) {
            for (size_t e = 0u; e < st.expressions.size(); ++e) {
                if (!st.expressions[e]) return false; unique_ptr<Expression> cp = st.expressions[e]->Copy();
                if (!InlineSlotExprsCache(cp, cur_bmap, cur_slots)) return false; out.inlined_filter_exprs.push_back(std::move(cp));
            }
            if (!st.projection_map.empty()) {
                std::vector<unique_ptr<Expression>> nxt; nxt.reserve(st.projection_map.size());
                for (size_t p = 0u; p < st.projection_map.size(); ++p) { const idx_t s = st.projection_map[p]; if (s >= cur_slots.size() || !cur_slots[s]) return false; nxt.push_back(cur_slots[s]->Copy()); }
                cur_slots = std::move(nxt);
            }
            if (st.output_bindings.size() != cur_slots.size()) return false;
        } else {
            if (st.expressions.size() != st.output_bindings.size()) return false;
            std::vector<unique_ptr<Expression>> nxt; nxt.reserve(st.expressions.size());
            for (size_t e = 0u; e < st.expressions.size(); ++e) {
                if (!st.expressions[e]) return false; unique_ptr<Expression> cp = st.expressions[e]->Copy();
                if (!InlineSlotExprsCache(cp, cur_bmap, cur_slots)) return false; nxt.push_back(std::move(cp));
            }
            cur_slots = std::move(nxt);
        }
        cur_bmap.clear(); for (size_t i = 0u; i < st.output_bindings.size(); ++i) cur_bmap[PackBindingKey(st.output_bindings[i])] = static_cast<uint32_t>(i);
    }
    out.scan = &scan; out.slot_exprs = std::move(cur_slots); out.bind_to_slot = std::move(cur_bmap); return true;
}
void CollectPhysRefsFromExpr(const Expression &expr, std::set<idx_t> &phys_out) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_REF) { phys_out.insert(expr.Cast<BoundReferenceExpression>().index); return; }
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &ch) { CollectPhysRefsFromExpr(ch, phys_out); });
}
bool RewritePhysRefToBoundColRef(unique_ptr<Expression> &ep, idx_t tidx, const std::unordered_map<idx_t, idx_t> &p2s, bool emit_br) {
    return RewriteExprTree(ep, 0, 64, false, [&](unique_ptr<Expression> &e, bool &handled) -> bool {
        if (e->GetExpressionClass() != ExpressionClass::BOUND_REF) return true;
        const auto &br = e->Cast<BoundReferenceExpression>(); auto it = p2s.find(br.index); if (it == p2s.end()) return false;
        e = emit_br ? unique_ptr<Expression>(make_uniq<BoundReferenceExpression>(br.return_type, it->second))
                    : unique_ptr<Expression>(make_uniq<BoundColumnRefExpression>(br.return_type, ColumnBinding(tidx, it->second)));
        handled = true; return true;
    });
}
void InitSupersetAggSkeleton(const ExecNode &tpl, uint64_t max_c, bool has_c, size_t ngrp, shared_ptr<ExecNode> ch, ExecNode &out) {
    out = ExecNode(); out.kind = ExecNodeKind::AGGREGATE; out.original_type = LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY;
    out.group_index = tpl.group_index; out.aggregate_index = tpl.aggregate_index; out.groupings_index = tpl.groupings_index;
    out.has_estimated_cardinality = has_c; out.estimated_cardinality = max_c;
    out.has_extended_aggs = (ngrp > TENZZA_AGG_MAX_KEYS); out.children.push_back(std::move(ch));
}

} // namespace

// --- 1. Core Pure-AST Primitives, Non-Throwing Proof & Projection Inlining ---
ExpressionType FlipComparisonType(ExpressionType et) {
    if (et == ExpressionType::COMPARE_LESSTHAN) return ExpressionType::COMPARE_GREATERTHAN;
    if (et == ExpressionType::COMPARE_LESSTHANOREQUALTO) return ExpressionType::COMPARE_GREATERTHANOREQUALTO;
    if (et == ExpressionType::COMPARE_GREATERTHAN) return ExpressionType::COMPARE_LESSTHAN;
    return (et == ExpressionType::COMPARE_GREATERTHANOREQUALTO) ? ExpressionType::COMPARE_LESSTHANOREQUALTO : et;
}
bool HasBinaryVarcharCollation(const LogicalType &lt) { return lt.id() != LogicalTypeId::VARCHAR || StringType::GetCollation(lt).empty(); }
bool IsIntegralTypeId(LogicalTypeId id) {
    return id == LogicalTypeId::TINYINT || id == LogicalTypeId::SMALLINT || id == LogicalTypeId::INTEGER || id == LogicalTypeId::BIGINT ||
           id == LogicalTypeId::UTINYINT || id == LogicalTypeId::USMALLINT || id == LogicalTypeId::UINTEGER || id == LogicalTypeId::UBIGINT;
}
bool IsLosslessIntWidening(const LogicalType &src, const LogicalType &dst, bool allow_h) {
    const LogicalTypeId s = src.id(), d = dst.id();
    const bool sd = (d == LogicalTypeId::SMALLINT || d == LogicalTypeId::INTEGER || d == LogicalTypeId::BIGINT || (allow_h && d == LogicalTypeId::HUGEINT));
    const bool ud = (d == LogicalTypeId::USMALLINT || d == LogicalTypeId::UINTEGER || d == LogicalTypeId::UBIGINT || (allow_h && d == LogicalTypeId::UHUGEINT));
    if (s == LogicalTypeId::TINYINT) return sd;
    if (s == LogicalTypeId::SMALLINT) return d == LogicalTypeId::INTEGER || d == LogicalTypeId::BIGINT || (allow_h && d == LogicalTypeId::HUGEINT);
    if (s == LogicalTypeId::INTEGER) return d == LogicalTypeId::BIGINT || (allow_h && d == LogicalTypeId::HUGEINT);
    if (s == LogicalTypeId::BIGINT) return allow_h && d == LogicalTypeId::HUGEINT;
    if (s == LogicalTypeId::UTINYINT) return sd || ud;
    if (s == LogicalTypeId::USMALLINT) return ud || d == LogicalTypeId::INTEGER || d == LogicalTypeId::BIGINT || (allow_h && d == LogicalTypeId::HUGEINT);
    if (s == LogicalTypeId::UINTEGER) return d == LogicalTypeId::UBIGINT || d == LogicalTypeId::BIGINT || (allow_h && (d == LogicalTypeId::UHUGEINT || d == LogicalTypeId::HUGEINT));
    return allow_h && s == LogicalTypeId::UBIGINT && (d == LogicalTypeId::UHUGEINT || d == LogicalTypeId::HUGEINT);
}
bool TryNarrowConstValue(const Value &in_val, const LogicalType &dst_type, Value &out_val) {
    if (in_val.IsNull()) return false;
    if (in_val.type() == dst_type) { out_val = in_val; return true; }
    try { Value n = in_val.DefaultCastAs(dst_type), rt = n.DefaultCastAs(in_val.type()); if (!n.IsNull() && !rt.IsNull() && rt == in_val) { out_val = std::move(n); return true; } } catch (...) {}
    return false;
}
void FlattenConjunctionAnd(const Expression &expr, std::vector<const Expression *> &out) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_CONJUNCTION && expr.GetExpressionType() == ExpressionType::CONJUNCTION_AND) {
        const auto &cj = expr.Cast<BoundConjunctionExpression>();
        for (size_t i = 0u; i < cj.children.size(); ++i) if (cj.children[i]) FlattenConjunctionAnd(*cj.children[i], out);
        return;
    }
    out.push_back(&expr);
}
bool ExprContainsErrorFunc(const Expression &expr) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_FUNCTION && CanonicalFuncName(expr.Cast<BoundFunctionExpression>()) == "error") return true;
    bool found = false; ExpressionIterator::EnumerateChildren(expr, [&](const Expression &c) { if (!found && ExprContainsErrorFunc(c)) found = true; }); return found;
}
bool NodeSubtreeContainsErrorFunc(const ExecNode &node) {
    for (size_t i = 0u; i < node.expressions.size(); ++i) if (node.expressions[i] && ExprContainsErrorFunc(*node.expressions[i])) return true;
    for (size_t i = 0u; i < node.groups.size(); ++i) if (node.groups[i] && ExprContainsErrorFunc(*node.groups[i])) return true;
    if (node.join_predicate && ExprContainsErrorFunc(*node.join_predicate)) return true;
    for (size_t i = 0u; i < node.join_conditions.size(); ++i)
        if ((node.join_conditions[i].left && ExprContainsErrorFunc(*node.join_conditions[i].left)) || (node.join_conditions[i].right && ExprContainsErrorFunc(*node.join_conditions[i].right))) return true;
    for (size_t c = 0u; c < node.children.size(); ++c) if (node.children[c] && NodeSubtreeContainsErrorFunc(*node.children[c])) return true;
    return false;
}
void CheckNonBinaryCollationOrThrowAst(const Expression &expr) { std::string col; if (WalkNonBinaryCollation(expr, col)) throw NotImplementedException("NON_BINARY_COLLATION: " + col); }
void CheckNonBinaryCollationTypeOrThrowAst(const LogicalType &lt) { std::string col; if (plan::HasNonBinaryVarcharCollationInType(lt, col)) throw NotImplementedException("NON_BINARY_COLLATION: " + col); }
bool IsTrivialProjNodeAst(const ExecNode &pn) {
    if (pn.kind != ExecNodeKind::PROJECTION) return false;
    for (size_t i = 0u; i < pn.expressions.size(); ++i) if (!pn.expressions[i] || !IsBareColOrBoundRef(*pn.expressions[i])) return false;
    return true;
}
bool IsTrivialPassThroughOrCompressExpr(const Expression &expr, int depth) {
    if (depth > 8) return false; if (IsBareColOrBoundRef(expr)) return true;
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
        const auto &fn = expr.Cast<BoundFunctionExpression>();
        if (fn.children.size() == 1u && fn.children[0]) {
            const std::string c = CanonicalFuncName(fn);
            if (c.rfind("__internal_compress_", 0u) == 0u || c.rfind("__internal_decompress_", 0u) == 0u) return IsTrivialPassThroughOrCompressExpr(*fn.children[0], depth + 1);
        }
    }
    return false;
}
bool ResolveExprColSlotAst(const Expression &expr, const vector<ColumnBinding> &bindings, size_t max_slots, size_t &slot_out) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        const auto &cr = expr.Cast<BoundColumnRefExpression>(); if (cr.depth != 0) return false;
        for (size_t i = 0u; i < bindings.size() && i < max_slots; ++i) if (bindings[i] == cr.binding) { slot_out = i; return true; }
    } else if (expr.GetExpressionClass() == ExpressionClass::BOUND_REF) {
        const idx_t idx = expr.Cast<BoundReferenceExpression>().index; if (idx < max_slots) { slot_out = static_cast<size_t>(idx); return true; }
    }
    return false;
}
// Both point lookups and SIP evaluate keys before the actual join. A second
// evaluation must produce the same values for the same materialized input.
bool JoinKeysAreReplayable(const ExecNode &join) {
    for (const auto &cond : join.join_conditions) {
        if (!cond.left || !cond.right || cond.left->IsVolatile() || cond.right->IsVolatile()) return false;
    }
    return true;
}

bool LowerRowIdLookup(const ExecNode &join, RowIdLookupPlan &out) {
    if (join.kind != ExecNodeKind::COMPARISON_JOIN || join.children.size() != 2u ||
        !join.children[0] || !join.children[1] || join.has_scalar_subquery_rhs ||
        (join.join_type != JoinType::INNER && join.join_type != JoinType::SEMI &&
         join.join_type != JoinType::RIGHT_SEMI)) return false;
    // Prefer the emitted side for semi joins. The chosen binding is a proof of
    // identity, independent of estimated input sizes or cardinalities.
    const uint8_t first = join.join_type == JoinType::RIGHT_SEMI ? 1u : 0u;
    for (uint8_t order = 0; order < 2u; ++order) {
        const uint8_t side = first ^ order;
        const auto &child = *join.children[side];
        const bool projected = child.kind == ExecNodeKind::PROJECTION;
        if (projected) {
            if (child.children.size() != 1u || !child.children[0] ||
                child.expressions.size() != child.output_bindings.size() ||
                child.expressions.size() != child.output_types.size()) continue;
            bool safe = true;
            for (const auto &expr : child.expressions) {
                if (!expr || expr->IsVolatile() || expr->CanThrow() || ExprContainsErrorFunc(*expr)) {
                    safe = false;
                    break;
                }
            }
            if (!safe) continue;
        }
        const auto &scan = projected ? *child.children[0] : child;
        if (scan.kind != ExecNodeKind::SEQ_SCAN || !scan.table_function.projection_pushdown ||
            (scan.table_filters && !scan.table_filters->filters.empty()) || !scan.expressions.empty() ||
            scan.column_ids.empty()) continue;
        const auto width = scan.projection_ids.empty() ? scan.column_ids.size() : scan.projection_ids.size();
        if (scan.output_types.size() != width || scan.output_bindings.size() != width) continue;
        bool has_row_id = false, valid = true;
        for (size_t i = 0; i < width; ++i) {
            const auto slot = scan.projection_ids.empty() ? i : scan.projection_ids[i];
            TenzzaDType dtype = TENZZA_DTYPE_I64;
            if (slot >= scan.column_ids.size() || !TryMapLogicalTypeToBridgeDType(scan.output_types[i], dtype)) {
                valid = false;
                break;
            }
            const auto &column = scan.column_ids[slot];
            if (!column.GetChildIndexes().empty() ||
                (column.IsVirtualColumn() && !column.IsRowIdColumn() && !column.IsEmptyColumn())) {
                valid = false;
                break;
            }
            if (column.IsRowIdColumn()) has_row_id = true;
        }
        if (!valid || !has_row_id) continue;
        for (idx_t k = 0; k < join.join_conditions.size(); ++k) {
            const auto &cond = join.join_conditions[k];
            if (cond.comparison != ExpressionType::COMPARE_EQUAL) continue;
            const auto *key = side ? cond.right.get() : cond.left.get();
            size_t slot = 0;
            if (!key || (key->return_type.id() != LogicalTypeId::BIGINT &&
                         key->return_type.id() != LogicalTypeId::UBIGINT)) continue;
            if (projected) {
                if (!ResolveExprColSlotAst(*key, child.output_bindings, child.expressions.size(), slot)) continue;
                key = child.expressions[slot].get();
            }
            if (!ResolveExprColSlotAst(*key, scan.output_bindings, width, slot)) continue;
            if (!scan.column_ids[scan.projection_ids.empty() ? slot : scan.projection_ids[slot]].IsRowIdColumn()) continue;
            out.probe_side = side;
            out.condition_index = k;
            out.projected = projected;
            return true;
        }
    }
    return false;
}

bool CollectExprRefsAst(const Expression &expr, std::unordered_set<uint64_t> &binds, std::unordered_set<idx_t> &refs, bool &bad_ref) {
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) { const auto &cr = expr.Cast<BoundColumnRefExpression>(); if (cr.depth != 0) { bad_ref = true; return false; } binds.insert(PackBindingKey(cr.binding)); return true; }
    if (cls == ExpressionClass::BOUND_REF) { refs.insert(expr.Cast<BoundReferenceExpression>().index); return true; }
    if (IsComplexUnrewritableClass(cls)) { bad_ref = true; return false; }
    bool ok = true; ExpressionIterator::EnumerateChildren(expr, [&](const Expression &ch) { if (ok && !CollectExprRefsAst(ch, binds, refs, bad_ref)) ok = false; }); return ok && !bad_ref;
}
bool CollectExprReferencedSlots(const vector<ColumnBinding> &bindings, size_t max_slots, const Expression &expr, bool require_all_found, std::unordered_set<size_t> &slots_out) {
    slots_out.clear(); std::unordered_set<uint64_t> binds; std::unordered_set<idx_t> refs; bool bad = false;
    if (!CollectExprRefsAst(expr, binds, refs, bad) || bad) return false;
    for (auto it = binds.begin(); it != binds.end(); ++it) {
        size_t found = std::numeric_limits<size_t>::max();
        for (size_t i = 0u; i < bindings.size() && i < max_slots; ++i) if (PackBindingKey(bindings[i]) == *it) { found = i; break; }
        if (found == std::numeric_limits<size_t>::max()) { if (require_all_found) return false; continue; }
        slots_out.insert(found);
    }
    for (auto it = refs.begin(); it != refs.end(); ++it) { if (*it >= max_slots) { if (require_all_found) return false; continue; } slots_out.insert(static_cast<size_t>(*it)); }
    return true;
}
bool ResolveSingleReferencedSlot(const vector<ColumnBinding> &bindings, size_t max_slots, const Expression &expr, size_t &slot_out) {
    std::unordered_set<size_t> slots; if (!CollectExprReferencedSlots(bindings, max_slots, expr, true, slots) || slots.size() != 1u) return false;
    slot_out = *slots.begin(); return true;
}
bool IsNonThrowingExpr(const Expression &expr, NonThrowingProofMode mode) { return IsNonThrowingExprRec(expr, mode, 0); }
std::shared_ptr<TzdbTableHandle> ResolveTzdbHandleForScan(ClientContext &client, const ExecNode &scan_node) {
    if (scan_node.kind != ExecNodeKind::SEQ_SCAN || !scan_node.bind_data) return std::shared_ptr<TzdbTableHandle>();
    std::shared_ptr<TzdbTableHandle> tz = GetTzdbHandleFromBindData(scan_node.bind_data.get());
    if (!tz && IsTableFunctionName(scan_node.table_function, "seq_scan")) {
        auto &bind = scan_node.bind_data->Cast<TableScanBindData>();
        if (bind.table.IsDuckTable()) {
            auto &dt = bind.table.Cast<DuckTableEntry>();
            if (IsTableCleanForGpuResidentCache(client, dt)) tz = FindTzdbForDuckTable(client, dt);
        }
    }
    return tz;
}
bool InlineSingleProjLayer(unique_ptr<Expression> &ep, const ExecNode &proj,
                           const std::unordered_map<uint64_t, size_t> *bmap, std::vector<uint8_t> *used,
                           std::vector<uint8_t> *used_ex, size_t *budget, bool strict) {
    return RewriteExprTree(ep, 0, 128, strict, [&](unique_ptr<Expression> &e, bool &handled) -> bool {
        if (budget) { if (*budget == 0u) return false; --(*budget); }
        const ExpressionClass cls = e->GetExpressionClass();
        if (cls != ExpressionClass::BOUND_COLUMN_REF && cls != ExpressionClass::BOUND_REF) return true;
        size_t slot = proj.expressions.size();
        if (cls == ExpressionClass::BOUND_COLUMN_REF) {
            const auto &cr = e->Cast<BoundColumnRefExpression>(); if (cr.depth != 0) return false;
            if (bmap) { auto it = bmap->find(PackBindingKey(cr.binding)); if (it == bmap->end()) return false; slot = it->second; }
            else for (size_t i = 0u; i < proj.output_bindings.size() && i < proj.expressions.size(); ++i) if (proj.output_bindings[i] == cr.binding) { slot = i; break; }
        } else slot = static_cast<size_t>(e->Cast<BoundReferenceExpression>().index);
        if (slot >= proj.expressions.size() || !proj.expressions[slot]) return false;
        if (strict && (proj.expressions[slot]->return_type != e->return_type || proj.expressions[slot]->IsVolatile() || proj.expressions[slot]->HasSubquery())) return false;
        if (used && slot < used->size()) (*used)[slot] = 1u;
        if (used_ex && slot < used_ex->size()) (*used_ex)[slot] = 1u;
        e = proj.expressions[slot]->Copy(); handled = true; return true;
    });
}
bool ComposeExprThroughProjections(const Expression &expr, const std::vector<const ExecNode *> &projs, size_t start_idx,
                                   unique_ptr<Expression> &out_expr, size_t max_budget) {
    out_expr = expr.Copy(); if (!out_expr) return false;
    for (size_t p = start_idx; p < projs.size(); ++p) {
        const ExecNode *pn = projs[p]; size_t b = max_budget;
        if (!pn || pn->kind != ExecNodeKind::PROJECTION || pn->expressions.size() != pn->output_bindings.size() ||
            !InlineSingleProjLayer(out_expr, *pn, nullptr, nullptr, nullptr, &b, true)) { out_expr.reset(); return false; }
    }
    return true;
}
bool RemapBoundRefsThroughProjMap(unique_ptr<Expression> &ep, const std::vector<idx_t> &pmap) {
    if (!ep || pmap.empty()) return true;
    return RewriteExprTree(ep, 0, 128, false, [&](unique_ptr<Expression> &e, bool &handled) -> bool {
        if (e->GetExpressionClass() != ExpressionClass::BOUND_REF) return true;
        auto &br = e->Cast<BoundReferenceExpression>(); if (br.index >= pmap.size()) return false;
        br.index = pmap[br.index]; handled = true; return true;
    });
}
bool RewriteExprRefsToCompactSlots(unique_ptr<Expression> &ep, const std::unordered_map<uint64_t, size_t> &b2s, size_t src_cnt,
                                   const std::function<bool(size_t, idx_t &, LogicalType &)> &alloc_slot) {
    return RewriteExprTree(ep, 0, 128, true, [&](unique_ptr<Expression> &e, bool &handled) -> bool {
        const ExpressionClass cls = e->GetExpressionClass();
        if (cls != ExpressionClass::BOUND_COLUMN_REF && cls != ExpressionClass::BOUND_REF) return true;
        size_t sidx = src_cnt;
        if (cls == ExpressionClass::BOUND_COLUMN_REF) { const auto &cr = e->Cast<BoundColumnRefExpression>(); if (cr.depth != 0) return false; auto it = b2s.find(PackBindingKey(cr.binding)); if (it == b2s.end()) return false; sidx = it->second; }
        else sidx = static_cast<size_t>(e->Cast<BoundReferenceExpression>().index);
        idx_t cs = 0; LogicalType st; if (sidx >= src_cnt || !alloc_slot(sidx, cs, st) || st != e->return_type) return false;
        e = make_uniq<BoundReferenceExpression>(st, cs); handled = true; return true;
    });
}
bool RewriteAllFusedExprsToCompactSlots(const std::unordered_map<uint64_t, size_t> &b2s, size_t src_cnt,
                                        const std::function<bool(size_t, idx_t &, LogicalType &)> &alloc_slot,
                                        const vector<unique_ptr<Expression>> &peeled_preds, vector<unique_ptr<Expression>> &all_preds,
                                        vector<unique_ptr<Expression>> &inlined_keys, vector<unique_ptr<Expression>> &inlined_aggs) {
    for (size_t i = 0u; i < peeled_preds.size(); ++i) { unique_ptr<Expression> cp = peeled_preds[i]->Copy(); if (!RewriteExprRefsToCompactSlots(cp, b2s, src_cnt, alloc_slot)) return false; all_preds.push_back(std::move(cp)); }
    for (size_t k = 0u; k < inlined_keys.size(); ++k) if (!RewriteExprRefsToCompactSlots(inlined_keys[k], b2s, src_cnt, alloc_slot)) return false;
    for (size_t a = 0u; a < inlined_aggs.size(); ++a) if (inlined_aggs[a] && !RewriteExprRefsToCompactSlots(inlined_aggs[a], b2s, src_cnt, alloc_slot)) return false;
    return true;
}
bool RewriteColRefToRef0(unique_ptr<Expression> &ep, const std::unordered_set<uint64_t> &allowed_b,
                         const std::vector<uint8_t> &allowed_r, const LogicalType &col_type) {
    if (!ep) return true;
    return RewriteExprTree(ep, 0, 128, false, [&](unique_ptr<Expression> &e, bool &handled) -> bool {
        if (e->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
            const auto &cr = e->Cast<BoundColumnRefExpression>(); if (cr.depth != 0 || !allowed_b.count(PackBindingKey(cr.binding))) return false;
            e = make_uniq<BoundReferenceExpression>(col_type, 0); handled = true;
        } else if (e->GetExpressionClass() == ExpressionClass::BOUND_REF) {
            const auto &br = e->Cast<BoundReferenceExpression>(); if (br.index >= allowed_r.size() || allowed_r[br.index] == 0u) return false;
            e = make_uniq<BoundReferenceExpression>(col_type, 0); handled = true;
        }
        return true;
    });
}
bool SubstituteScalarRefsInExpr(unique_ptr<Expression> &ep, const std::unordered_map<uint64_t, Value> &smap) {
    return RewriteExprTree(ep, 0, 128, true, [&](unique_ptr<Expression> &e, bool &handled) -> bool {
        if (e->GetExpressionClass() == ExpressionClass::BOUND_REF) return false;
        if (e->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) return true;
        const auto &cr = e->Cast<BoundColumnRefExpression>(); if (cr.depth != 0) return false;
        auto it = smap.find(PackBindingKey(cr.binding));
        if (it != smap.end()) { Value v = it->second; if (v.type() != cr.return_type) v = v.IsNull() ? Value(cr.return_type) : v.DefaultCastAs(cr.return_type); e = make_uniq<BoundConstantExpression>(std::move(v)); }
        handled = true; return true;
    });
}
bool NormalizeBoundRefsToColRefs(unique_ptr<Expression> &ep, const vector<LogicalType> &types, const vector<ColumnBinding> &bindings) {
    return RewriteExprTree(ep, 0, 128, false, [&](unique_ptr<Expression> &e, bool &handled) -> bool {
        if (e->GetExpressionClass() != ExpressionClass::BOUND_REF) return true;
        const idx_t idx = e->Cast<BoundReferenceExpression>().index; if (idx >= types.size() || idx >= bindings.size()) return false;
        e = make_uniq<BoundColumnRefExpression>(types[static_cast<size_t>(idx)], bindings[static_cast<size_t>(idx)]); handled = true; return true;
    });
}
bool CanonicalizeFilterExprToPhys(unique_ptr<Expression> &ep, const std::unordered_map<uint64_t, int64_t> &b2p, const std::vector<int64_t> &s2p) {
    return RewriteExprTree(ep, 0, 128, true, [&](unique_ptr<Expression> &e, bool &handled) -> bool {
        if (e->IsVolatile()) return false;
        if (e->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
            const auto &cr = e->Cast<BoundColumnRefExpression>(); if (cr.depth != 0) return false;
            auto it = b2p.find(PackBindingKey(cr.binding)); if (it == b2p.end() || it->second < 0LL) return false;
            e = make_uniq<BoundReferenceExpression>(cr.return_type, static_cast<idx_t>(it->second)); handled = true;
        } else if (e->GetExpressionClass() == ExpressionClass::BOUND_REF) {
            const auto &br = e->Cast<BoundReferenceExpression>(); if (br.index >= s2p.size() || s2p[br.index] < 0LL) return false;
            e = make_uniq<BoundReferenceExpression>(br.return_type, static_cast<idx_t>(s2p[br.index])); handled = true;
        }
        return true;
    });
}

// --- 2. Direct-Bitmask Fixed Preds, TZDB ZoneMap Pruning & ScanLimit/SIP ---
bool IsSafeDirectBitmaskFixedType(const LogicalType &t) {
    const LogicalTypeId id = t.id();
    if (id == LogicalTypeId::SQLNULL || id == LogicalTypeId::VARCHAR || id == LogicalTypeId::BLOB || id == LogicalTypeId::HUGEINT ||
        id == LogicalTypeId::UHUGEINT || id == LogicalTypeId::INTERVAL || id == LogicalTypeId::UUID || id == LogicalTypeId::TIMESTAMP_TZ || ResolveColumnType(t).UsesKeyEncoding()) return false;
    TenzzaDType dt = TENZZA_DTYPE_I64; uint8_t w = 0u, s = 0u;
    return ExprProgramLowerer::TryMapLogicalTypeToDType(t, dt, w, s) && dt != TENZZA_DTYPE_VARCHAR && dt != TENZZA_DTYPE_I128;
}
bool SameFixedDTypeAndScale(const LogicalType &a, const LogicalType &b) {
    TenzzaDType adt = TENZZA_DTYPE_I64, bdt = TENZZA_DTYPE_I64; uint8_t aw = 0u, as = 0u, bw = 0u, bs = 0u;
    return ExprProgramLowerer::TryMapLogicalTypeToDType(a, adt, aw, as) && ExprProgramLowerer::TryMapLogicalTypeToDType(b, bdt, bw, bs) && adt == bdt && (a.id() != LogicalTypeId::DECIMAL || as == bs);
}
bool IsSafeDirectBitmaskFixedExpr(const Expression &expr) {
    if (!IsSafeDirectBitmaskFixedType(expr.return_type)) return false;
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF || cls == ExpressionClass::BOUND_REF || cls == ExpressionClass::BOUND_CONSTANT) return true;
    if (cls == ExpressionClass::BOUND_CAST) { const auto &ce = expr.Cast<BoundCastExpression>(); uint64_t m = 0ULL; return ce.child && PlanGpuCast(ce.child->return_type, ce.return_type, m) && IsSafeDirectBitmaskFixedExpr(*ce.child); }
    if (cls == ExpressionClass::BOUND_COMPARISON) {
        const auto &cmp = expr.Cast<BoundComparisonExpression>(); const ExpressionType et = cmp.GetExpressionType();
        if (!cmp.left || !cmp.right || ((et == ExpressionType::COMPARE_DISTINCT_FROM || et == ExpressionType::COMPARE_NOT_DISTINCT_FROM) && !SameFixedDTypeAndScale(cmp.left->return_type, cmp.right->return_type))) return false;
    } else if (cls == ExpressionClass::BOUND_OPERATOR) {
        const auto &op = expr.Cast<BoundOperatorExpression>(); const ExpressionType et = op.GetExpressionType();
        if (et == ExpressionType::COMPARE_IN || et == ExpressionType::COMPARE_NOT_IN) {
            if (op.children.size() < 2u || op.children.size() > 9u || !op.children[0]) return false;
            for (size_t i = 1u; i < op.children.size(); ++i) if (!op.children[i] || !SameFixedDTypeAndScale(op.children[0]->return_type, op.children[i]->return_type)) return false;
        }
    } else if (cls == ExpressionClass::BOUND_FUNCTION) {
        const auto &fn = expr.Cast<BoundFunctionExpression>(); const std::string ln = CanonicalFuncName(fn);
        if (ln == "error" || ln == "strftime" || (fn.return_type.id() == LogicalTypeId::DECIMAL && ln == "/")) return false;
    } else if (cls != ExpressionClass::BOUND_BETWEEN && cls != ExpressionClass::BOUND_CONJUNCTION && cls != ExpressionClass::BOUND_CASE) return false;
    bool ok = true; ExpressionIterator::EnumerateChildren(expr, [&](const Expression &c) { if (ok && !IsSafeDirectBitmaskFixedExpr(c)) ok = false; }); return ok;
}
bool IsCheapFusableFixedPred(const Expression &expr) {
    if (expr.return_type.id() != LogicalTypeId::BOOLEAN || !IsSafeDirectBitmaskFixedExpr(expr)) return false;
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COMPARISON || cls == ExpressionClass::BOUND_BETWEEN || cls == ExpressionClass::BOUND_CONJUNCTION || cls == ExpressionClass::BOUND_COLUMN_REF || cls == ExpressionClass::BOUND_REF) return true;
    if (cls == ExpressionClass::BOUND_OPERATOR) {
        const auto &op = expr.Cast<BoundOperatorExpression>(); const ExpressionType et = op.GetExpressionType();
        return et == ExpressionType::OPERATOR_IS_NULL || et == ExpressionType::OPERATOR_IS_NOT_NULL || et == ExpressionType::OPERATOR_NOT || ((et == ExpressionType::COMPARE_IN || et == ExpressionType::COMPARE_NOT_IN) && op.children.size() <= 9u);
    }
    return false;
}
bool TryPruneTzdbRowGroupsRecursive(const TzdbTableHandle &tz, const std::vector<TzdbPruneColMeta> &cols,
                                    const vector<ColumnBinding> &filter_bindings, const vector<unique_ptr<Expression>> &all_preds, RowGroupPruneResult &pr_out) {
    pr_out.Clear(); if (tz.rg_count() == 0u || all_preds.empty()) return false;
    std::unordered_map<uint64_t, size_t> b2s; b2s.reserve(filter_bindings.size());
    for (size_t i = 0u; i < filter_bindings.size() && i < cols.size(); ++i) b2s[PackBindingKey(filter_bindings[i])] = i;
    TzdbZoneMapNode root; root.kind = TzdbZoneMapNode::AND_NODE; bool abort_all = false;
    for (size_t i = 0u; i < all_preds.size(); ++i) {
        if (!all_preds[i]) return false;
        TzdbZoneMapNode ch; if (TryBuildTzdbZoneMapNode(*all_preds[i], tz, cols, b2s, 0, true, true, true, abort_all, ch)) root.children.push_back(std::move(ch));
        if (abort_all) return false;
    }
    if (root.children.empty()) return false;
    const uint32_t nrgs = tz.rg_count(); pr_out.total_rgs = nrgs; pr_out.total_rows = tz.total_rows(); pr_out.surviving.reserve(nrgs);
    for (uint32_t rg = 0u; rg < nrgs; ++rg) {
        const uint32_t rc = tz.row_count(rg); if (rc == 0u) { pr_out.pruned_rgs += 1u; continue; }
        if (EvalTzdbZoneMapNodeForRg(tz, root, rg)) { RowGroupInfo info; info.rg_idx = rg; info.row_start = tz.row_start(rg); info.row_count = rc; pr_out.surviving.push_back(info); pr_out.surviving_rows += static_cast<uint64_t>(rc); }
        else pr_out.pruned_rgs += 1u;
    }
    return true;
}
size_t PruneUnfilteredTopKRowGroupsByZoneMap(const TzdbTableHandle *tz_or_null, uint32_t ord0_cidx, uint64_t target_window, bool descending, bool nulls_first, std::vector<RowGroupInfo> &rgs_inout) {
    if (target_window == 0ULL || rgs_inout.size() < 2u) return 0u;
    struct RgG { int64_t bound; uint64_t rows; };
    std::vector<RgG> gs; gs.reserve(rgs_inout.size()); uint64_t gnulls = 0ULL;
    for (size_t i = 0u; i < rgs_inout.size(); ++i) {
        const RowGroupInfo &rg = rgs_inout[i]; uint64_t gn = 0ULL, gnn = 0ULL;
        if (tz_or_null && ord0_cidx < tz_or_null->num_cols() && rg.rg_idx < tz_or_null->rg_count()) {
            const auto &cd = tz_or_null->chunk(ord0_cidx, rg.rg_idx); gn = std::min<uint64_t>(static_cast<uint64_t>(cd.row_count), cd.zone_map.null_count);
            if (rg.has_order_minmax && cd.row_count > gn) gnn = static_cast<uint64_t>(cd.row_count) - gn;
        } else if (rg.has_order_minmax && !rg.order_can_have_null) gnn = static_cast<uint64_t>(rg.row_count);
        gnulls += gn; if (gnn > 0ULL) gs.push_back(RgG{descending ? rg.order_min : rg.order_max, gnn});
    }
    auto apply_kept = [&](std::vector<RowGroupInfo> &kept) -> size_t { const size_t pr = rgs_inout.size() - kept.size(); if (pr > 0u && !kept.empty()) { rgs_inout = std::move(kept); return pr; } return 0u; };
    if (nulls_first && gnulls >= target_window) {
        std::vector<RowGroupInfo> kept; for (size_t i = 0u; i < rgs_inout.size(); ++i) if (rgs_inout[i].order_can_have_null) kept.push_back(rgs_inout[i]);
        return apply_kept(kept);
    }
    if (gs.empty()) return 0u;
    std::sort(gs.begin(), gs.end(), [descending](const RgG &a, const RgG &b) { return descending ? (a.bound > b.bound) : (a.bound < b.bound); });
    uint64_t acc = nulls_first ? gnulls : 0ULL; bool have_cut = false; int64_t cut = 0LL;
    for (size_t i = 0u; i < gs.size(); ++i) { acc += gs[i].rows; if (acc >= target_window) { cut = gs[i].bound; have_cut = true; break; } }
    if (!have_cut) return 0u;
    std::vector<RowGroupInfo> kept; kept.reserve(rgs_inout.size());
    for (size_t i = 0u; i < rgs_inout.size(); ++i) {
        const RowGroupInfo &rg = rgs_inout[i]; bool drop = false;
        if (rg.has_order_minmax) { if (!nulls_first || !rg.order_can_have_null) drop = descending ? (rg.order_max < cut) : (rg.order_min > cut); }
        else if (!nulls_first && tz_or_null && ord0_cidx < tz_or_null->num_cols() && rg.rg_idx < tz_or_null->rg_count()) {
            const auto &cd = tz_or_null->chunk(ord0_cidx, rg.rg_idx); drop = (cd.row_count == 0u || cd.validity_mode == TZDB_VAL_ALL_NULL || cd.zone_map.null_count >= cd.row_count);
        }
        if (!drop) kept.push_back(rg);
    }
    return apply_kept(kept);
}
bool ExtractTopKKeyInt64(const Value &val, const LogicalType &col_type, bool &is_null_out, int64_t &val_out) {
    if (val.IsNull()) { is_null_out = true; val_out = 0LL; return true; }
    is_null_out = false;
    if (col_type.InternalType() == PhysicalType::BOOL) { val_out = BooleanValue::Get(val) ? 1LL : 0LL; return true; }
    return RowGroupPruner::ExtractFixedInt64Value(val, col_type, val_out);
}
void PruneTzdbRowGroupsForEarlyStop(const TzdbTableHandle &tz, const ExecNode &scan_node, const ExecNode *bottom_filter,
                                    const std::vector<TzdbGpuColSpec> &batch_cols, const std::vector<TzdbGpuColSpec> &scan_out_specs,
                                    const std::unordered_map<idx_t, size_t> &rel_to_slot, std::vector<uint32_t> &surviving_rgs_out, uint32_t &pruned_rgs_out) {
    std::vector<TzdbPruneColMeta> cols(scan_out_specs.size()); std::unordered_map<uint64_t, size_t> b2s;
    for (size_t i = 0u; i < scan_out_specs.size(); ++i) {
        cols[i].cidx = scan_out_specs[i].cidx; cols[i].logical_type = scan_out_specs[i].logical_type; cols[i].is_row_id = scan_out_specs[i].is_row_id;
        if (i < scan_node.output_bindings.size()) b2s[PackBindingKey(scan_node.output_bindings[i])] = i;
    }
    TzdbZoneMapNode root; root.kind = TzdbZoneMapNode::AND_NODE; bool dummy_abort = false;
    auto add_exprs = [&](const vector<unique_ptr<Expression>> &exprs) {
        for (size_t i = 0u; i < exprs.size(); ++i) if (exprs[i]) { TzdbZoneMapNode ch; if (TryBuildTzdbZoneMapNode(*exprs[i], tz, cols, b2s, 0, false, false, false, dummy_abort, ch)) root.children.push_back(std::move(ch)); }
    };
    if (!scan_node.expressions.empty()) add_exprs(scan_node.expressions);
    if (bottom_filter && !bottom_filter->expressions.empty()) add_exprs(bottom_filter->expressions);
    const uint32_t nrgs = tz.rg_count(); surviving_rgs_out.clear(); surviving_rgs_out.reserve(nrgs); pruned_rgs_out = 0u;
    for (uint32_t rg = 0u; rg < nrgs; ++rg) {
        if (tz.row_count(rg) == 0u) { ++pruned_rgs_out; continue; }
        if (EvalScanTableFiltersOnTzdbRg(tz, scan_node, batch_cols, rel_to_slot, rg) && (root.children.empty() || EvalTzdbZoneMapNodeForRg(tz, root, rg))) surviving_rgs_out.push_back(rg);
        else ++pruned_rgs_out;
    }
}
bool TryLowerOrderExprToCompactProgram(const Expression &expr, const vector<ColumnBinding> &base_bindings,
                                       const std::vector<TenzzaDType> &base_dtypes, const std::vector<uint8_t> &base_is_nested,
                                       bool map_to_compact, std::vector<idx_t> &compact_slots,
                                       std::unordered_map<idx_t, uint32_t> &base_to_compact, std::vector<uint8_t> *used_slots, LoweredExprProgram &low) {
    if (!map_to_compact && base_dtypes.size() > 255u) return false;
    ExprLoweringOptions opts; opts.site = ExprLoweringSite::PROJECTION; low = ExprProgramLowerer::LowerExpression(expr, opts);
    if (!low.ok || low.uses_int128 || low.produces_varchar || !low.string_ops.empty() || low.program.collation_is_non_binary != 0u ||
        low.program.output_dtype == TENZZA_DTYPE_I128 || low.program.output_dtype == TENZZA_DTYPE_VARCHAR ||
        low.program.num_instructions == 0u || low.program.num_instructions > TENZZA_EXPR_MAX_INSTRUCTIONS) return false;
    std::vector<uint8_t> remap(low.inputs.size(), 0u);
    for (size_t i = 0u; i < low.inputs.size(); ++i) {
        const ExprInputColumn &inp = low.inputs[i]; idx_t bslot = base_dtypes.size();
        if (inp.is_bound_ref) bslot = inp.ref_index;
        else for (size_t b = 0u; b < base_bindings.size() && b < base_dtypes.size(); ++b) if (base_bindings[b] == inp.binding) { bslot = static_cast<idx_t>(b); break; }
        if (bslot >= base_dtypes.size() || base_dtypes[bslot] == TENZZA_DTYPE_I128 || base_dtypes[bslot] == TENZZA_DTYPE_VARCHAR || (bslot < base_is_nested.size() && base_is_nested[bslot] != 0u)) return false;
        if (used_slots && bslot < used_slots->size()) (*used_slots)[bslot] = 1u;
        if (map_to_compact) {
            auto it = base_to_compact.find(bslot); uint32_t ci = 0u;
            if (it != base_to_compact.end()) ci = it->second;
            else { if (compact_slots.size() >= 255u) return false; ci = static_cast<uint32_t>(compact_slots.size()); compact_slots.push_back(bslot); base_to_compact[bslot] = ci; }
            remap[i] = static_cast<uint8_t>(ci);
        } else remap[i] = static_cast<uint8_t>(bslot);
    }
    for (uint16_t pc = 0u; pc < low.program.num_instructions; ++pc) {
        TenzzaExprInstr &ins = low.program.instructions[pc]; if (ins.opcode == TENZZA_EOP_STRING_PRED_REF) return false;
        if (ins.opcode == TENZZA_EOP_COLUMN) { if (ins.src0_reg >= remap.size()) return false; ins.src0_reg = remap[ins.src0_reg]; }
    }
    if (!map_to_compact) low.program.num_inputs = static_cast<uint8_t>(base_dtypes.size());
    return true;
}
bool ExtractScanFilterSubplanSig(ClientContext &client, const ExecNode &root, ScanFilterSubplanSig &sig) {
    sig = ScanFilterSubplanSig(); if (NodeSubtreeContainsErrorFunc(root)) return false;
    std::vector<const ExecNode *> filters; const ExecNode *cur = &root;
    while (cur && cur->kind == ExecNodeKind::FILTER && filters.size() < 2u && cur->children.size() == 1u && cur->children[0]) { filters.push_back(cur); cur = cur->children[0].get(); }
    if (!cur || cur->kind != ExecNodeKind::SEQ_SCAN || !cur->bind_data || !cur->table_function.projection_pushdown) return false;
    const ExecNode &scan = *cur; std::shared_ptr<TzdbTableHandle> tz = ResolveTzdbHandleForScan(client, scan);
    if (tz) { sig.table_identity = tz.get(); sig.is_tzdb = true; }
    else if (IsTableFunctionName(scan.table_function, "seq_scan")) { auto &bind = scan.bind_data->Cast<TableScanBindData>(); if (!bind.table.IsDuckTable()) return false; sig.table_identity = &bind.table.Cast<DuckTableEntry>(); sig.is_tzdb = false; }
    else return false;
    auto resolve_phys = [&](idx_t rc, int64_t &po) -> bool {
        if (rc >= scan.column_ids.size()) return false; const ColumnIndex &ci = scan.column_ids[rc]; if (!ci.GetChildIndexes().empty()) return false;
        if (ci.IsRowIdColumn()) { po = 1000000000LL; return true; }
        if (ci.IsEmptyColumn() || ci.IsVirtualColumn()) return false;
        po = static_cast<int64_t>(ci.GetPrimaryIndex()); return true;
    };
    if (scan.table_filters) for (const auto &entry : scan.table_filters->filters) {
        if (!entry.second) continue; int64_t phys = -1LL; if (!resolve_phys(entry.first, phys)) return false;
        LogicalType ft = LogicalType::BIGINT;
        if (entry.first < scan.scan_returned_types.size()) ft = scan.scan_returned_types[entry.first];
        else if (sig.is_tzdb && phys >= 0LL && static_cast<uint32_t>(phys) < tz->num_cols()) ft = tz->duckdb_types()[static_cast<size_t>(phys)];
        else return false;
        unique_ptr<Expression> ref = make_uniq<BoundReferenceExpression>(ft, static_cast<idx_t>(phys)), fe = entry.second->ToExpression(*ref);
        if (!fe || fe->IsVolatile()) return false; sig.canonical_preds.push_back("TF:" + ft.ToString() + ":" + fe->ToString());
    }
    const bool use_p = !scan.projection_ids.empty(); const size_t n_out = scan.output_bindings.size();
    if (!n_out || scan.output_types.size() != n_out) return false;
    std::vector<int64_t> cur_sp(n_out, -1LL); std::vector<LogicalType> cur_st(n_out, LogicalType::INVALID); std::unordered_map<uint64_t, int64_t> cur_bp;
    for (size_t i = 0u; i < n_out; ++i) {
        if (use_p && i >= scan.projection_ids.size()) return false;
        int64_t phys = -1LL; if (!resolve_phys(use_p ? scan.projection_ids[i] : static_cast<idx_t>(i), phys)) return false;
        cur_sp[i] = phys; cur_st[i] = scan.output_types[i]; cur_bp[PackBindingKey(scan.output_bindings[i])] = phys;
    }
    auto add_canon = [&](const vector<unique_ptr<Expression>> &exprs, const char *tag) -> bool {
        for (size_t i = 0u; i < exprs.size(); ++i) {
            if (!exprs[i]) continue; unique_ptr<Expression> cp = exprs[i]->Copy();
            if (!CanonicalizeFilterExprToPhys(cp, cur_bp, cur_sp)) return false;
            sig.canonical_preds.push_back(std::string(tag) + cp->return_type.ToString() + ":" + cp->ToString());
        }
        return true;
    };
    if (!add_canon(scan.expressions, "SE:")) return false;
    for (size_t f = filters.size(); f > 0u; --f) {
        const ExecNode &flt = *filters[f - 1u]; if (!add_canon(flt.expressions, "FE:")) return false;
        std::unordered_map<uint64_t, int64_t> nbp;
        if (!flt.projection_map.empty()) {
            const size_t m = flt.projection_map.size(); if (flt.output_bindings.size() != m || flt.output_types.size() != m) return false;
            std::vector<int64_t> nsp(m, -1LL); std::vector<LogicalType> nst(m, LogicalType::INVALID);
            for (size_t i = 0u; i < m; ++i) { const idx_t s = flt.projection_map[i]; if (s >= cur_sp.size()) return false; nsp[i] = cur_sp[s]; nst[i] = cur_st[s]; nbp[PackBindingKey(flt.output_bindings[i])] = nsp[i]; }
            cur_sp = std::move(nsp); cur_st = std::move(nst);
        } else {
            if (flt.output_bindings.size() != cur_sp.size()) return false;
            for (size_t i = 0u; i < flt.output_bindings.size(); ++i) nbp[PackBindingKey(flt.output_bindings[i])] = cur_sp[i];
        }
        cur_bp = std::move(nbp);
    }
    std::sort(sig.canonical_preds.begin(), sig.canonical_preds.end()); sig.out_phys_cols = std::move(cur_sp); sig.out_types = std::move(cur_st); return true;
}
bool MapSubsetCols(const ScanFilterSubplanSig &sup, const ScanFilterSubplanSig &sub, std::vector<size_t> &map_out) {
    map_out.clear(); map_out.reserve(sub.out_phys_cols.size());
    for (size_t j = 0u; j < sub.out_phys_cols.size(); ++j) {
        size_t found = sup.out_phys_cols.size();
        for (size_t i = 0u; i < sup.out_phys_cols.size(); ++i) if (sup.out_phys_cols[i] == sub.out_phys_cols[j] && sup.out_types[i] == sub.out_types[j]) { found = i; break; }
        if (found == sup.out_phys_cols.size()) return false; map_out.push_back(found);
    }
    return true;
}
uint32_t EstimateSipReductionScore(const ExecNode *n) {
    uint32_t s = 0u; const ExecNode *cur = n;
    for (size_t d = 0u; cur && d < 16u; ++d) {
        if (cur->kind == ExecNodeKind::PROJECTION) { cur = (cur->children.size() == 1u) ? cur->children[0].get() : nullptr; continue; }
        if (cur->kind == ExecNodeKind::FILTER) { s += 2u + static_cast<uint32_t>(cur->expressions.size()); cur = (cur->children.size() == 1u) ? cur->children[0].get() : nullptr; continue; }
        if (cur->kind == ExecNodeKind::AGGREGATE || cur->kind == ExecNodeKind::DISTINCT || cur->kind == ExecNodeKind::LIMIT || cur->kind == ExecNodeKind::TOP_N) return s + 4u;
        if (cur->kind == ExecNodeKind::SEQ_SCAN || cur->kind == ExecNodeKind::DIRECT_STORAGE_SCAN) {
            if (cur->table_filters && !cur->table_filters->filters.empty()) s += 2u + static_cast<uint32_t>(cur->table_filters->filters.size());
            if (!cur->expressions.empty()) s += 2u + static_cast<uint32_t>(cur->expressions.size());
            return s;
        }
        return s + 1u;
    }
    return s;
}
bool CanDirectCoreProbeFilterMask(const ExecNode &node, size_t probe_side, bool has_forced_non_core_join) {
    if (has_forced_non_core_join || node.join_conditions.empty() || node.join_predicate != nullptr || node.join_type == JoinType::MARK) return false;
    if (node.join_type == JoinType::RIGHT_SEMI || node.join_type == JoinType::RIGHT_ANTI) { if (probe_side != 1u) return false; }
    else if (node.join_type != JoinType::INNER && probe_side != 0u) return false;
    for (size_t k = 0u; k < node.join_conditions.size(); ++k) {
        const ExecJoinCondSpec &c = node.join_conditions[k];
        if (!c.left || !c.right || c.left->return_type != c.right->return_type || (c.comparison != ExpressionType::COMPARE_EQUAL && c.comparison != ExpressionType::COMPARE_NOT_DISTINCT_FROM)) return false;
        const ExpressionClass pc = ((probe_side == 0u) ? *c.left : *c.right).GetExpressionClass();
        if (pc != ExpressionClass::BOUND_COLUMN_REF && pc != ExpressionClass::BOUND_REF && pc != ExpressionClass::BOUND_CONSTANT) return false;
    }
    return true;
}
void PruneTzdbRgsWithBuildRanges(const TzdbTableHandle &tz, const ExecNode &scan_node,
                                 const std::vector<TzdbGpuColSpec> &batch_cols, const std::unordered_map<idx_t, size_t> &rel_to_slot,
                                 const std::vector<SipKeyRangeCheck> &checks, std::vector<uint32_t> &surviving_rgs_out, uint32_t &pruned_rgs_out) {
    const uint32_t nrgs = tz.rg_count(); surviving_rgs_out.clear(); surviving_rgs_out.reserve(nrgs); pruned_rgs_out = 0u;
    for (uint32_t rg = 0u; rg < nrgs; ++rg) {
        if (tz.row_count(rg) == 0u) { ++pruned_rgs_out; continue; }
        bool keep = EvalScanTableFiltersOnTzdbRg(tz, scan_node, batch_cols, rel_to_slot, rg);
        for (size_t k = 0u; keep && k < checks.size(); ++k) {
            const SipKeyRangeCheck &chk = checks[k]; const auto &sc = tz.col_schema(chk.tzdb_col_idx); const auto &cd = tz.chunk(chk.tzdb_col_idx, rg);
            if (chk.is_ndf) { if (chk.has_null && cd.zone_map.null_count > 0ULL) continue; if (!chk.has_bounds) { keep = false; break; } }
            else if (cd.validity_mode == TZDB_VAL_ALL_NULL || cd.zone_map.null_count >= cd.row_count) { keep = false; break; }
            if (chk.has_bounds && (!RowGroupPruner::EvalTzdbComparisonValue(sc, cd, ExpressionType::COMPARE_GREATERTHANOREQUALTO, chk.min_val, chk.col_type) ||
                                   !RowGroupPruner::EvalTzdbComparisonValue(sc, cd, ExpressionType::COMPARE_LESSTHANOREQUALTO, chk.max_val, chk.col_type))) keep = false;
        }
        if (keep) surviving_rgs_out.push_back(rg); else ++pruned_rgs_out;
    }
}

// --- 3. E3/E5 Inline Fusion, LocalDict, DictLift & NDV AST Analysis ---
bool IsInlineE3Fixed64DType(TenzzaDType dt) { return (dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_U64) || dt == TENZZA_DTYPE_F32 || dt == TENZZA_DTYPE_F64 || dt == TENZZA_DTYPE_BOOL; }
bool IsSafeI128InlineType(const LogicalType &lt) { return lt.id() == LogicalTypeId::HUGEINT || (lt.id() == LogicalTypeId::DECIMAL && DecimalType::GetWidth(lt) > 18u); }
bool IsInlineE3ExprSafe(const Expression &expr, bool allow_i128) {
    if (expr.IsVolatile() || expr.HasSubquery() || ExprContainsErrorFunc(expr)) return false;
    CheckNonBinaryCollationOrThrowAst(expr);
    if (!ResolveColumnType(expr.return_type).InlineFixed64() && !(allow_i128 && IsSafeI128InlineType(expr.return_type))) return false;
    switch (expr.GetExpressionClass()) {
    case ExpressionClass::BOUND_COLUMN_REF: case ExpressionClass::BOUND_REF: case ExpressionClass::BOUND_CONSTANT: return true;
    case ExpressionClass::BOUND_CAST: {
        const auto &ce = expr.Cast<BoundCastExpression>(); if (!ce.child) return false;
        const bool i128_ok = allow_i128 && !ResolveColumnType(ce.child->return_type).UsesKeyEncoding() && !ResolveColumnType(ce.return_type).UsesKeyEncoding() &&
            (ResolveColumnType(ce.child->return_type).InlineFixed64() || IsSafeI128InlineType(ce.child->return_type)) &&
            (ResolveColumnType(ce.return_type).InlineFixed64() || IsSafeI128InlineType(ce.return_type)) &&
            !(IsSafeI128InlineType(ce.return_type) && (ce.child->return_type.id() == LogicalTypeId::FLOAT || ce.child->return_type.id() == LogicalTypeId::DOUBLE));
        return (IsInlineGpuCast(ce.child->return_type, ce.return_type) || i128_ok) && IsInlineE3ExprSafe(*ce.child, allow_i128);
    }
    case ExpressionClass::BOUND_FUNCTION: {
        const auto &fn = expr.Cast<BoundFunctionExpression>(); const std::string c = CanonicalFuncName(fn);
        if (c == "substring" || c == "left" || c == "right" || c == "lower" || c == "upper" || c == "trim" || c == "ltrim" || c == "rtrim" || c == "strpos" || StringUtil::StartsWith(c, "__internal_compress_string_")) return false;
        for (size_t i = 0u; i < fn.children.size(); ++i) {
            if (!fn.children[i]) return false;
            if (i == 0u && fn.children[i]->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT && fn.children[i]->return_type.id() == LogicalTypeId::VARCHAR &&
                (c == "date_trunc" || c == "datetrunc" || c == "date_part" || c == "datepart" || c == "extract")) continue;
            if (!IsInlineE3ExprSafe(*fn.children[i], allow_i128)) return false;
        }
        return true;
    }
    case ExpressionClass::BOUND_COMPARISON: {
        const auto &cmp = expr.Cast<BoundComparisonExpression>();
        return cmp.GetExpressionType() != ExpressionType::COMPARE_DISTINCT_FROM && cmp.GetExpressionType() != ExpressionType::COMPARE_NOT_DISTINCT_FROM &&
               cmp.left && cmp.right && IsInlineE3ExprSafe(*cmp.left, allow_i128) && IsInlineE3ExprSafe(*cmp.right, allow_i128);
    }
    case ExpressionClass::BOUND_CONJUNCTION: {
        const auto &cj = expr.Cast<BoundConjunctionExpression>();
        for (size_t i = 0u; i < cj.children.size(); ++i) if (!cj.children[i] || !IsInlineE3ExprSafe(*cj.children[i], allow_i128)) return false;
        return true;
    }
    case ExpressionClass::BOUND_OPERATOR: {
        const auto &op = expr.Cast<BoundOperatorExpression>(); const bool is_in = (op.GetExpressionType() == ExpressionType::COMPARE_IN || op.GetExpressionType() == ExpressionType::COMPARE_NOT_IN);
        if (is_in) {
            if (op.children.size() < 2u || op.children.size() > 9u || !op.children[0]) return false;
            TenzzaDType ldt = TENZZA_DTYPE_I64; uint8_t lw = 0u, ls = 0u;
            if (!ExprProgramLowerer::TryMapLogicalTypeToDType(op.children[0]->return_type, ldt, lw, ls) || !IsInlineE3Fixed64DType(ldt)) return false;
            for (size_t i = 1u; i < op.children.size(); ++i) {
                if (!op.children[i]) return false; const LogicalType &rt = op.children[i]->return_type; if (rt.id() == LogicalTypeId::SQLNULL) continue;
                TenzzaDType rdt = TENZZA_DTYPE_I64; uint8_t rw = 0u, rs = 0u;
                if (!ExprProgramLowerer::TryMapLogicalTypeToDType(rt, rdt, rw, rs) || rdt != ldt || (op.children[0]->return_type.id() == LogicalTypeId::DECIMAL && (rt.id() != LogicalTypeId::DECIMAL || rs != ls))) return false;
            }
        }
        for (size_t i = 0u; i < op.children.size(); ++i) if (!op.children[i] || (!(is_in && i > 0u && op.children[i]->return_type.id() == LogicalTypeId::SQLNULL) && !IsInlineE3ExprSafe(*op.children[i], allow_i128))) return false;
        return true;
    }
    case ExpressionClass::BOUND_BETWEEN: { const auto &b = expr.Cast<BoundBetweenExpression>(); return b.input && b.lower && b.upper && IsInlineE3ExprSafe(*b.input, allow_i128) && IsInlineE3ExprSafe(*b.lower, allow_i128) && IsInlineE3ExprSafe(*b.upper, allow_i128); }
    case ExpressionClass::BOUND_CASE: {
        const auto &ce = expr.Cast<BoundCaseExpression>();
        for (size_t i = 0u; i < ce.case_checks.size(); ++i) if (!ce.case_checks[i].when_expr || !ce.case_checks[i].then_expr || !IsInlineE3ExprSafe(*ce.case_checks[i].when_expr, allow_i128) || !IsInlineE3ExprSafe(*ce.case_checks[i].then_expr, allow_i128)) return false;
        return ce.else_expr && IsInlineE3ExprSafe(*ce.else_expr, allow_i128);
    }
    default: return false;
    }
}
bool IsInlineE3InstrSupported(const TenzzaExprInstr &ins, bool allow_i128) {
    if (ins.dst_reg >= TENZZA_EXPR_MAX_REGISTERS) return false;
    const TenzzaDType rdt = static_cast<TenzzaDType>(ins.result_type);
    if (!IsInlineE3Fixed64DType(rdt) && !(allow_i128 && rdt == TENZZA_DTYPE_I128)) return false;
    switch (ins.opcode) {
    case TENZZA_EOP_COLUMN: case TENZZA_EOP_CONSTANT: case TENZZA_EOP_REFERENCE:
    case TENZZA_EOP_ADD: case TENZZA_EOP_SUBTRACT: case TENZZA_EOP_MULTIPLY: case TENZZA_EOP_DIVIDE: case TENZZA_EOP_INT_DIV: case TENZZA_EOP_MOD: case TENZZA_EOP_NEG: case TENZZA_EOP_ABS:
    case TENZZA_EOP_EQUAL: case TENZZA_EOP_NOT_EQUAL: case TENZZA_EOP_LESS_THAN: case TENZZA_EOP_LESS_THAN_OR_EQUAL: case TENZZA_EOP_GREATER_THAN: case TENZZA_EOP_GREATER_THAN_OR_EQUAL:
    case TENZZA_EOP_IS_DISTINCT_FROM: case TENZZA_EOP_IS_NOT_DISTINCT_FROM: case TENZZA_EOP_AND: case TENZZA_EOP_OR: case TENZZA_EOP_NOT:
    case TENZZA_EOP_IS_NULL: case TENZZA_EOP_IS_NOT_NULL: case TENZZA_EOP_IS_TRUE: case TENZZA_EOP_IS_FALSE: case TENZZA_EOP_IS_NOT_TRUE: case TENZZA_EOP_IS_NOT_FALSE:
    case TENZZA_EOP_TRY_CAST: case TENZZA_EOP_CAST: case TENZZA_EOP_CASE_WHEN: case TENZZA_EOP_COALESCE: case TENZZA_EOP_NULLIF: case TENZZA_EOP_GREATEST: case TENZZA_EOP_LEAST:
    case TENZZA_EOP_DATE_TRUNC_SECOND: case TENZZA_EOP_DATE_TRUNC_MINUTE: case TENZZA_EOP_DATE_TRUNC_HOUR: case TENZZA_EOP_DATE_TRUNC_DAY: case TENZZA_EOP_DATE_TRUNC_WEEK:
    case TENZZA_EOP_DATE_TRUNC_MONTH: case TENZZA_EOP_DATE_TRUNC_QUARTER: case TENZZA_EOP_DATE_TRUNC_YEAR: case TENZZA_EOP_TIMESTAMP_TO_DATE:
    case TENZZA_EOP_EXTRACT_YEAR: case TENZZA_EOP_EXTRACT_MINUTE: case TENZZA_EOP_EXTRACT_SECOND: case TENZZA_EOP_EXTRACT_HOUR: case TENZZA_EOP_EXTRACT_DAY:
    case TENZZA_EOP_EXTRACT_MONTH: case TENZZA_EOP_EXTRACT_QUARTER: case TENZZA_EOP_EXTRACT_DOW: case TENZZA_EOP_EXTRACT_DOY: case TENZZA_EOP_EXTRACT_WEEK: case TENZZA_EOP_EXTRACT_EPOCH:
    case TENZZA_EOP_FLOOR: case TENZZA_EOP_CEIL: case TENZZA_EOP_TRUNC: case TENZZA_EOP_ROUND: case TENZZA_EOP_SIGN: case TENZZA_EOP_SQRT: case TENZZA_EOP_LN: case TENZZA_EOP_LOG10: case TENZZA_EOP_EXP: case TENZZA_EOP_POW:
    case TENZZA_EOP_BIT_AND: case TENZZA_EOP_BIT_OR: case TENZZA_EOP_BIT_XOR: case TENZZA_EOP_BIT_SHL: case TENZZA_EOP_BIT_SHR: case TENZZA_EOP_BIT_NOT: return true;
    case TENZZA_EOP_DECIMAL_ADD: case TENZZA_EOP_DECIMAL_SUBTRACT: case TENZZA_EOP_DECIMAL_MULTIPLY: case TENZZA_EOP_DECIMAL_DIV:
        return (ins.result_type == TENZZA_DTYPE_I32 && ins.aux_u8 <= 9u) || (ins.result_type == TENZZA_DTYPE_I64 && ins.aux_u8 <= 18u);
    case TENZZA_EOP_DECIMAL128_ADD: case TENZZA_EOP_DECIMAL128_SUB: case TENZZA_EOP_DECIMAL128_MUL: case TENZZA_EOP_DECIMAL128_DIV:
        return allow_i128 && ins.result_type == TENZZA_DTYPE_I128 && ins.aux_u8 <= 38u;
    case TENZZA_EOP_DECIMAL_ROUND: case TENZZA_EOP_DECIMAL_TRUNC:
        return (ins.result_type == TENZZA_DTYPE_I16 && ins.aux_u8 <= 4u) || (ins.result_type == TENZZA_DTYPE_I32 && ins.aux_u8 <= 9u) || (ins.result_type == TENZZA_DTYPE_I64 && ins.aux_u8 <= 18u) || (allow_i128 && ins.result_type == TENZZA_DTYPE_I128 && ins.aux_u8 <= 38u);
    default: return false;
    }
}
bool ValidateLoweredInlineE3Program(const LoweredExprProgram &low, const std::vector<LogicalType> &base_types,
                                    const LogicalType &exp_out, bool req_bool, InlineE3SlotProgram &out, bool allow_i128) {
    out = InlineE3SlotProgram();
    if (!low.ok) { if (low.fail_code == static_cast<int32_t>(TENZZA_EXPR_ERR_NON_BINARY_COLLATION)) throw NotImplementedException("NON_BINARY_COLLATION: inline_e3_fusion"); return false; }
    if (!low.string_ops.empty() || (!allow_i128 && low.uses_int128) || low.produces_varchar) return false;
    const TenzzaExprProgramDesc &p = low.program; if (p.collation_is_non_binary != 0u) throw NotImplementedException("NON_BINARY_COLLATION: inline_e3_fusion");
    const uint32_t banned = allow_i128 ? static_cast<uint32_t>(TENZZA_EXPR_PROG_FLAG_PRODUCES_VARCHAR) : static_cast<uint32_t>(TENZZA_EXPR_PROG_FLAG_USES_INT128 | TENZZA_EXPR_PROG_FLAG_PRODUCES_VARCHAR);
    const TenzzaDType odt = static_cast<TenzzaDType>(p.output_dtype);
    if ((p.flags & banned) != 0u || p.num_instructions == 0u || p.num_instructions > TENZZA_EXPR_MAX_INSTRUCTIONS || p.max_live_regs > TENZZA_EXPR_MAX_REGISTERS ||
        p.output_reg >= TENZZA_EXPR_MAX_REGISTERS || low.inputs.empty() || low.inputs.size() > 16u || p.num_inputs > low.inputs.size() ||
        (!IsInlineE3Fixed64DType(odt) && !(allow_i128 && odt == TENZZA_DTYPE_I128)) || (req_bool && odt != TENZZA_DTYPE_BOOL)) return false;
    for (uint16_t pc = 0u; pc < p.num_instructions; ++pc) if (!IsInlineE3InstrSupported(p.instructions[pc], allow_i128)) return false;
    out.input_base_slots.reserve(low.inputs.size()); out.input_expected_dtypes.reserve(low.inputs.size());
    for (size_t i = 0u; i < low.inputs.size(); ++i) {
        const ExprInputColumn &ic = low.inputs[i];
        if (!ic.is_bound_ref || ic.ref_index >= base_types.size() || (!IsInlineE3Fixed64DType(ic.tenzza_dtype) && !(allow_i128 && ic.tenzza_dtype == TENZZA_DTYPE_I128))) return false;
        out.input_base_slots.push_back(ic.ref_index); out.input_expected_dtypes.push_back(ic.tenzza_dtype);
    }
    out.program = p; out.program.num_inputs = static_cast<uint8_t>(out.input_base_slots.size()); out.out_logical_type = exp_out; out.out_dtype = odt; out.active = true; return true;
}
uint32_t InlineFixedKeyRawBits(TenzzaDType dt) {
    if (dt == TENZZA_DTYPE_BOOL) return 1u;
    if (dt == TENZZA_DTYPE_I8 || dt == TENZZA_DTYPE_U8) return 8u;
    if (dt == TENZZA_DTYPE_I16 || dt == TENZZA_DTYPE_U16) return 16u;
    if (dt == TENZZA_DTYPE_I32 || dt == TENZZA_DTYPE_U32 || dt == TENZZA_DTYPE_F32) return 32u;
    return (dt == TENZZA_DTYPE_I64 || dt == TENZZA_DTYPE_U64 || dt == TENZZA_DTYPE_F64) ? 64u : 129u;
}
uint32_t InlineExprKeyTightBits(const TenzzaExprProgramDesc &prog, TenzzaDType out_dt) {
    const uint32_t raw_b = InlineFixedKeyRawBits(out_dt);
    if (prog.num_instructions == 0u || prog.output_reg >= TENZZA_EXPR_MAX_REGISTERS) return raw_b;
    uint32_t rb[TENZZA_EXPR_MAX_REGISTERS]; uint8_t rdt[TENZZA_EXPR_MAX_REGISTERS]; bool rc[TENZZA_EXPR_MAX_REGISTERS]; int64_t rcv[TENZZA_EXPR_MAX_REGISTERS];
    for (uint32_t i = 0u; i < TENZZA_EXPR_MAX_REGISTERS; ++i) { rb[i] = 64u; rdt[i] = TENZZA_DTYPE_I64; rc[i] = false; rcv[i] = 0LL; }
    for (uint16_t pc = 0u; pc < prog.num_instructions; ++pc) {
        const TenzzaExprInstr &in = prog.instructions[pc]; if (in.dst_reg >= TENZZA_EXPR_MAX_REGISTERS) return raw_b;
        const TenzzaDType dt = static_cast<TenzzaDType>(in.result_type); uint32_t b = InlineFixedKeyRawBits(dt); bool is_c = false; int64_t cv = 0LL;
        switch (in.opcode) {
        case TENZZA_EOP_CONSTANT: b = 1u; if ((in.flags & 1u) == 0u && IsInlineIntOrBool(in.result_type)) { is_c = true; cv = in.imm_i64; } break;
        case TENZZA_EOP_REFERENCE: if (in.src0_reg < TENZZA_EXPR_MAX_REGISTERS) { b = rb[in.src0_reg]; is_c = rc[in.src0_reg]; cv = rcv[in.src0_reg]; } break;
        case TENZZA_EOP_EXTRACT_QUARTER: case TENZZA_EOP_SIGN: b = 2u; break;
        case TENZZA_EOP_EXTRACT_DOW: b = 3u; break;
        case TENZZA_EOP_EXTRACT_MONTH: b = 4u; break;
        case TENZZA_EOP_EXTRACT_HOUR: case TENZZA_EOP_EXTRACT_DAY: b = 5u; break;
        case TENZZA_EOP_EXTRACT_MINUTE: case TENZZA_EOP_EXTRACT_SECOND: case TENZZA_EOP_EXTRACT_WEEK: b = 6u; break;
        case TENZZA_EOP_EXTRACT_DOY: b = 9u; break;
        case TENZZA_EOP_EXTRACT_YEAR: if (in.src0_reg < TENZZA_EXPR_MAX_REGISTERS) b = (rdt[in.src0_reg] == TENZZA_DTYPE_I32) ? 24u : 20u; break;
        case TENZZA_EOP_CAST: case TENZZA_EOP_TRY_CAST:
            if ((in.flags & 0x08u) == 0u && in.src0_reg < TENZZA_EXPR_MAX_REGISTERS && IsInlineIntOrBool(rdt[in.src0_reg]) && IsInlineIntOrBool(in.result_type)) b = std::min<uint32_t>(b, rb[in.src0_reg]); break;
        case TENZZA_EOP_MOD:
            if (in.src1_reg < TENZZA_EXPR_MAX_REGISTERS && rc[in.src1_reg] && rcv[in.src1_reg] > 0LL) {
                const uint64_t cm1 = static_cast<uint64_t>(rcv[in.src1_reg] - 1LL); const bool u = (in.result_type >= TENZZA_DTYPE_U8 && in.result_type <= TENZZA_DTYPE_U64);
                b = std::min<uint32_t>(b, InlineBitsForSpanU64(u ? cm1 : ((cm1 <= (0xFFFFFFFFFFFFFFFFULL / 2ULL)) ? (2ULL * cm1) : 0xFFFFFFFFFFFFFFFFULL)));
            } break;
        case TENZZA_EOP_BIT_AND:
            if (in.src0_reg < TENZZA_EXPR_MAX_REGISTERS && in.src1_reg < TENZZA_EXPR_MAX_REGISTERS) {
                if (rc[in.src1_reg] && rcv[in.src1_reg] >= 0LL) b = std::min<uint32_t>(b, InlineBitsForSpanU64(static_cast<uint64_t>(rcv[in.src1_reg])));
                else if (rc[in.src0_reg] && rcv[in.src0_reg] >= 0LL) b = std::min<uint32_t>(b, InlineBitsForSpanU64(static_cast<uint64_t>(rcv[in.src0_reg])));
            } break;
        default: break;
        }
        rb[in.dst_reg] = std::min<uint32_t>(b, InlineFixedKeyRawBits(dt)); rdt[in.dst_reg] = in.result_type; rc[in.dst_reg] = is_c; rcv[in.dst_reg] = cv;
    }
    return std::min<uint32_t>(raw_b, rb[prog.output_reg]);
}
bool IsPipelineBreakerBaseNode(const ExecNode *b) {
    return b && b->kind != ExecNodeKind::SEQ_SCAN && b->kind != ExecNodeKind::DIRECT_STORAGE_SCAN && b->kind != ExecNodeKind::CHUNK_GET &&
           b->kind != ExecNodeKind::DUMMY_SCAN && b->kind != ExecNodeKind::EXPRESSION_GET && b->kind != ExecNodeKind::EMPTY_RESULT;
}
bool IsCheckedWideAggInputType(const LogicalType &lt) { return lt.id() == LogicalTypeId::HUGEINT || (lt.id() == LogicalTypeId::DECIMAL && DecimalType::GetWidth(lt) > 28u); }
bool IsPureCheckedWideSumAvgExtAggNode(const ExecNode &node) {
    if (!node.has_extended_aggs || node.has_grouping_sets || node.has_agg_filters || node.expressions.empty()) return false;
    bool saw = false;
    for (size_t a = 0u; a < node.expressions.size(); ++a) {
        if (!node.expressions[a] || node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) return false;
        const auto &agg = node.expressions[a]->Cast<BoundAggregateExpression>();
        if (agg.IsDistinct() || agg.filter || (agg.order_bys && !agg.order_bys->orders.empty())) return false;
        const std::string ln = CanonicalFuncName(agg);
        if (ln == "count_star" || (ln == "count" && agg.children.size() <= 1u)) continue;
        if (ln == "sum" || ln == "sum_no_overflow" || ln == "avg") {
            if (agg.children.size() != 1u || !agg.children[0] || (ln == "avg" && agg.return_type.id() != LogicalTypeId::DOUBLE)) return false;
            if (IsCheckedWideAggInputType(agg.children[0]->return_type)) saw = true; continue;
        }
        if ((ln == "min" || ln == "max") && agg.children.size() == 1u && agg.children[0] && agg.children[0]->return_type.id() != LogicalTypeId::INTERVAL) continue;
        return false;
    }
    return saw;
}
bool PeelInterleavedProjFilterChainAst(const ExecNode &agg_node, const std::vector<uint8_t> &agg_has_val, bool synthetic_count, PeeledProjFilterAst &out) {
    out = PeeledProjFilterAst(); if (agg_node.children.size() != 1u || !agg_node.children[0]) return false;
    const ExecNode *cur = agg_node.children[0].get(); std::vector<const ExecNode *> chain; size_t nt_projs = 0u, fcnt = 0u; bool saw_f = false;
    while (cur && chain.size() < 24u) {
        if (cur->kind == ExecNodeKind::PROJECTION) {
            if (cur->children.size() != 1u || !cur->children[0]) break;
            const bool triv = IsTrivialProjNodeAst(*cur);
            if (!triv && nt_projs >= 4u) break;
            if (!ValidatePeelNodeExprs(*cur)) return false;
            if (!triv) ++nt_projs; if (saw_f) out.has_proj_below_filter = true;
            out.proj_chain.push_back(cur); chain.push_back(cur); cur = cur->children[0].get();
        } else if (cur->kind == ExecNodeKind::FILTER) {
            if (cur->children.size() != 1u || !cur->children[0] || cur->has_qualify_topk || fcnt >= 8u) break;
            if (!ValidatePeelNodeExprs(*cur)) return false;
            saw_f = true; ++fcnt; out.mid_filters.push_back(cur); chain.push_back(cur); cur = cur->children[0].get();
        } else break;
    }
    if (!cur) return false;
    out.base_node = cur; const size_t nk = agg_node.groups.size(), eff_na = agg_has_val.size();
    out.inlined_keys.reserve(nk); for (size_t k = 0u; k < nk; ++k) out.inlined_keys.push_back(agg_node.groups[k]->Copy());
    out.inlined_aggs.resize(eff_na);
    if (!synthetic_count) for (size_t a = 0u; a < agg_node.expressions.size() && a < eff_na; ++a) if (agg_has_val[a]) out.inlined_aggs[a] = agg_node.expressions[a]->Cast<BoundAggregateExpression>().children[0]->Copy();
    std::vector<uint8_t> flt_below(chain.size(), 0u); bool sf = false;
    for (size_t r = chain.size(); r > 0u; --r) { flt_below[r - 1u] = sf ? 1u : 0u; if (chain[r - 1u]->kind == ExecNodeKind::FILTER) sf = true; }
    std::vector<vector<unique_ptr<Expression>>> pbatches;
    for (size_t idx = 0u; idx < chain.size(); ++idx) {
        const ExecNode &op = *chain[idx];
        if (op.kind == ExecNodeKind::PROJECTION) {
            std::unordered_map<uint64_t, size_t> b2s; b2s.reserve(op.output_bindings.size());
            for (size_t i = 0u; i < op.output_bindings.size(); ++i) b2s[PackBindingKey(op.output_bindings[i])] = i;
            std::vector<uint8_t> us(op.expressions.size(), 0u), up(op.expressions.size(), 0u);
            auto sub = [&](unique_ptr<Expression> &e, std::vector<uint8_t> *uex) { size_t b = 64u; return InlineSingleProjLayer(e, op, &b2s, &us, uex, &b, true); };
            for (size_t k = 0u; k < nk; ++k) if (!sub(out.inlined_keys[k], nullptr)) return false;
            for (size_t a = 0u; a < eff_na; ++a) if (out.inlined_aggs[a] && !sub(out.inlined_aggs[a], nullptr)) return false;
            for (size_t bi = 0u; bi < pbatches.size(); ++bi) for (size_t pi = 0u; pi < pbatches[bi].size(); ++pi) if (!sub(pbatches[bi][pi], &up)) return false;
            for (size_t s = 0u; s < op.expressions.size(); ++s) if ((us[s] == 0u || (flt_below[idx] != 0u && up[s] != 0u)) && op.expressions[s]->CanThrow()) return false;
        } else {
            if (!op.projection_map.empty()) {
                for (size_t k = 0u; k < nk; ++k) if (!RemapBoundRefsThroughProjMap(out.inlined_keys[k], op.projection_map)) return false;
                for (size_t a = 0u; a < eff_na; ++a) if (out.inlined_aggs[a] && !RemapBoundRefsThroughProjMap(out.inlined_aggs[a], op.projection_map)) return false;
                for (size_t bi = 0u; bi < pbatches.size(); ++bi) for (size_t pi = 0u; pi < pbatches[bi].size(); ++pi) if (!RemapBoundRefsThroughProjMap(pbatches[bi][pi], op.projection_map)) return false;
            }
            vector<unique_ptr<Expression>> batch; batch.reserve(op.expressions.size());
            for (size_t i = 0u; i < op.expressions.size(); ++i) { if (flt_below[idx] != 0u && op.expressions[i]->CanThrow()) return false; batch.push_back(op.expressions[i]->Copy()); }
            pbatches.push_back(std::move(batch));
        }
    }
    for (size_t r = pbatches.size(); r > 0u; --r) for (size_t pi = 0u; pi < pbatches[r - 1u].size(); ++pi) out.peeled_preds.push_back(std::move(pbatches[r - 1u][pi]));
    return true;
}
bool TryDeferBijectiveCompressIntKey(const TzdbTableHandle *tz, const Expression &ke, const LogicalType &out_type,
                                     const std::vector<LogicalType> &base_types, const std::vector<uint32_t> &slot_cidx_or_max,
                                     idx_t &plain_slot_out, InlineE3SlotProgram &def_prog_out, bool &all_f2_fixed64_io, uint32_t &total_f2_bits_io) {
    if (!tz || ke.GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) return false;
    const auto &fn = ke.Cast<BoundFunctionExpression>(); const std::string c = CanonicalFuncName(fn); uint64_t tmax = 0ULL;
    if (c == "__internal_compress_integral_utinyint" && fn.return_type.id() == LogicalTypeId::UTINYINT) tmax = 255ULL;
    else if (c == "__internal_compress_integral_usmallint" && fn.return_type.id() == LogicalTypeId::USMALLINT) tmax = 65535ULL;
    else if (c == "__internal_compress_integral_uinteger" && fn.return_type.id() == LogicalTypeId::UINTEGER) tmax = 4294967295ULL;
    else if (c == "__internal_compress_integral_ubigint" && fn.return_type.id() == LogicalTypeId::UBIGINT) tmax = std::numeric_limits<uint64_t>::max();
    else return false;
    if (fn.children.size() != 2u || !fn.children[0] || !fn.children[1] || fn.children[0]->GetExpressionClass() != ExpressionClass::BOUND_REF ||
        fn.children[1]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT || fn.return_type != out_type) return false;
    const auto &br = fn.children[0]->Cast<BoundReferenceExpression>(); const Value &mv = fn.children[1]->Cast<BoundConstantExpression>().value;
    if (br.index >= base_types.size() || br.index >= slot_cidx_or_max.size() || base_types[br.index] != br.return_type || !br.return_type.IsIntegral() || mv.IsNull() || mv.type() != br.return_type) return false;
    const uint32_t cidx = slot_cidx_or_max[br.index]; const LogicalTypeId btid = br.return_type.id();
    const bool is_u = (btid == LogicalTypeId::UTINYINT || btid == LogicalTypeId::USMALLINT || btid == LogicalTypeId::UINTEGER || btid == LogicalTypeId::UBIGINT);
    const bool is_s = (btid == LogicalTypeId::TINYINT || btid == LogicalTypeId::SMALLINT || btid == LogicalTypeId::INTEGER || btid == LogicalTypeId::BIGINT);
    if (cidx >= tz->num_cols() || (!is_u && !is_s)) return false;
    bool any_ne = false; int64_t mns = std::numeric_limits<int64_t>::max(), mxs = std::numeric_limits<int64_t>::min(); uint64_t mnu = std::numeric_limits<uint64_t>::max(), mxu = 0ULL;
    for (uint32_t rg = 0u; rg < tz->rg_count(); ++rg) {
        const auto &cd = tz->chunk(cidx, rg); if (cd.row_count == 0u || cd.validity_mode == TZDB_VAL_ALL_NULL) continue;
        const auto &zm = cd.zone_map; if (zm.has_min_max == 0u || zm.is_floating != 0u || (is_u != (zm.is_unsigned != 0u))) return false;
        any_ne = true;
        if (is_u) { mnu = std::min<uint64_t>(mnu, static_cast<uint64_t>(zm.min_i64)); mxu = std::max<uint64_t>(mxu, static_cast<uint64_t>(zm.max_i64)); }
        else { mns = std::min<int64_t>(mns, zm.min_i64); mxs = std::max<int64_t>(mxs, zm.max_i64); }
    }
    if (any_ne) {
        if (is_u) { const uint64_t v = mv.GetValue<uint64_t>(); if (mnu < v || (mxu - v) > tmax) return false; }
        else { const int64_t v = mv.GetValue<int64_t>(); if (mns < v || (static_cast<uint64_t>(mxs) - static_cast<uint64_t>(v)) > tmax) return false; }
    }
    unique_ptr<Expression> scp = ke.Copy(); scp->Cast<BoundFunctionExpression>().children[0] = make_uniq<BoundReferenceExpression>(br.return_type, 0);
    std::vector<LogicalType> st(1u, br.return_type); ExprLoweringOptions so; so.site = ExprLoweringSite::GROUP_BY_KEY; so.external_input_types = st;
    if (!ValidateLoweredInlineE3Program(ExprProgramLowerer::LowerExpression(*scp, so), st, out_type, false, def_prog_out) || def_prog_out.input_base_slots.size() != 1u || def_prog_out.input_base_slots[0] != 0u) return false;
    TenzzaDType rdt = TENZZA_DTYPE_I64;
    if (!TryMapLogicalTypeToBridgeDType(br.return_type, rdt) || !IsInlineE3Fixed64DType(rdt)) all_f2_fixed64_io = false; else total_f2_bits_io += InlineFixedKeyRawBits(rdt);
    plain_slot_out = br.index; return true;
}
bool IsDirectCompressedStringFilterExpr(const Expression &expr, int depth) {
    if (depth > 16) return false; const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_CONJUNCTION) {
        const auto &cj = expr.Cast<BoundConjunctionExpression>(); if (cj.children.empty()) return false;
        for (size_t i = 0u; i < cj.children.size(); ++i) if (!cj.children[i] || !IsDirectCompressedStringFilterExpr(*cj.children[i], depth + 1)) return false;
        return true;
    }
    if (cls == ExpressionClass::BOUND_OPERATOR) {
        const auto &op = expr.Cast<BoundOperatorExpression>(); const ExpressionType et = op.GetExpressionType();
        if (et == ExpressionType::OPERATOR_NOT) return op.children.size() == 1u && op.children[0] && IsDirectCompressedStringFilterExpr(*op.children[0], depth + 1);
        if (et == ExpressionType::OPERATOR_IS_NULL || et == ExpressionType::OPERATOR_IS_NOT_NULL) return op.children.size() == 1u && op.children[0] != nullptr;
        if (et == ExpressionType::COMPARE_IN || et == ExpressionType::COMPARE_NOT_IN) {
            if (op.children.size() < 2u || !op.children[0]) return false;
            for (size_t i = 1u; i < op.children.size(); ++i) if (!op.children[i] || op.children[i]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) return false;
            return true;
        }
        return false;
    }
    auto simple_in = [](const Expression &e) -> bool {
        if (IsBareColOrBoundRef(e)) return true;
        if (e.GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) return false;
        const auto &fn = e.Cast<BoundFunctionExpression>(); const std::string c = CanonicalFuncName(fn);
        if ((c == "lower" || c == "upper" || c == "trim" || c == "ltrim" || c == "rtrim" || c == "substring" || c == "left" || c == "right") && !fn.children.empty() && fn.children[0] && IsBareColOrBoundRef(*fn.children[0])) {
            for (size_t k = 1u; k < fn.children.size(); ++k) if (!fn.children[k] || fn.children[k]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) return false;
            return true;
        }
        return false;
    };
    if (cls == ExpressionClass::BOUND_COMPARISON) {
        const auto &cmp = expr.Cast<BoundComparisonExpression>(); if (!cmp.left || !cmp.right) return false;
        const bool lc = cmp.left->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT, rc = cmp.right->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT;
        return (lc != rc) && simple_in(lc ? *cmp.right : *cmp.left);
    }
    if (cls == ExpressionClass::BOUND_FUNCTION) {
        const auto &fn = expr.Cast<BoundFunctionExpression>(); const std::string c = CanonicalFuncName(fn);
        return (c == "regexp_matches" || c == "regexp_full_match" || c == "~~" || c == "!~~" || c == "~~*" || c == "!~~*" || c == "like_escape" || c == "ilike_escape" || c == "not_like_escape" || c == "not_ilike_escape" || c == "contains" || c == "prefix" || c == "suffix") &&
               fn.children.size() >= 2u && fn.children[0] && fn.children[1] && fn.children[1]->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT && simple_in(*fn.children[0]);
    }
    return false;
}
bool AllFilterExprsDirectCompressed(const vector<unique_ptr<Expression>> &exprs) {
    if (exprs.empty()) return false; for (size_t i = 0u; i < exprs.size(); ++i) if (!exprs[i] || !IsDirectCompressedStringFilterExpr(*exprs[i])) return false; return true;
}
// DuckDB marks regexp_matches as potentially throwing because a pattern
// supplied by a row is compiled at execution time. A bound constant
// predicate uses one validated pattern for every dictionary entry.
static bool ScalarDictOperandSafe(const Expression &e) {
    if (e.HasSubquery() || e.IsVolatile() || condition_policy::NeedsDeviceCheck(e)) return false;
    if (!e.CanThrow()) return true;
    if (e.GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) return false;
    const auto &fn = e.Cast<BoundFunctionExpression>();
    const auto name = CanonicalFuncName(fn);
    if ((name != "regexp_matches" && name != "regexp_full_match") || !fn.bind_info ||
        fn.children.size() < 2u || !fn.children[0] || condition_policy::NeedsActiveRows(*fn.children[0]))
        return false;
    std::string reason;
    return ValidateExprDetailsRecursive(fn, reason);
}

// Grouped dictionary pre-aggregation safety gates: LicenseRef-MITNAR-1.0, TenzzaLab 2026.
static bool HasTemporalEqualityLeafAst(const LogicalType &t) {
    switch (t.id()) {
    case LogicalTypeId::INTERVAL:
    case LogicalTypeId::TIME_TZ:
        return true;
    case LogicalTypeId::LIST:
    case LogicalTypeId::MAP:
        return HasTemporalEqualityLeafAst(ListType::GetChildType(t));
    case LogicalTypeId::ARRAY:
        return HasTemporalEqualityLeafAst(ArrayType::GetChildType(t));
    case LogicalTypeId::STRUCT: {
        const auto &children = StructType::GetChildTypes(t);
        for (size_t i = 0u; i < children.size(); ++i) {
            if (HasTemporalEqualityLeafAst(children[i].second)) return true;
        }
        return false;
    }
    default:
        return false;
    }
}

static bool IsSafeLocalDictWeightedIntOrDecType(const LogicalType &t) {
    if (t.IsIntegral()) {
        return t.id() != LogicalTypeId::HUGEINT && t.id() != LogicalTypeId::UHUGEINT;
    }
    return t.id() == LogicalTypeId::DECIMAL && DecimalType::GetWidth(t) <= 18u;
}

bool AnalyzeLocalDictPreAggPlanAst(const ExecNode &agg_node, bool forced_a3, LocalDictPreAggPlanAst &out) {
    out = LocalDictPreAggPlanAst();
    if (agg_node.groups.size() > TENZZA_AGG_MAX_KEYS || agg_node.children.size() != 1u || !agg_node.children[0] || (agg_node.groups.empty() && agg_node.expressions.empty())) return false;
    const bool scalar = agg_node.groups.empty();
    bool scalar_safe = !agg_node.has_grouping_sets && !agg_node.is_two_stage_gpu_agg && !agg_node.has_extended_aggs;
    for (size_t i = 0u; scalar && scalar_safe && i < agg_node.extended_agg_specs.size(); ++i) {
        const ExecExtendedAggSpec &sp = agg_node.extended_agg_specs[i];
        if (sp.is_extended_op || sp.is_quantile || sp.is_m4_general_agg) scalar_safe = false;
    }
    bool has_filter = false;
    auto pure = [&](const Expression &e) {
        if (scalar && !ScalarDictOperandSafe(e)) scalar_safe = false;
        return !e.IsVolatile() && !ExprContainsErrorFunc(e);
    };
    const size_t nk = agg_node.groups.size(), na = agg_node.expressions.size(); out.synthetic_count = (na == 0u);
    std::unordered_set<uint64_t> cb; std::unordered_set<idx_t> cr; bool bad = false;
    for (size_t k = 0u; k < nk; ++k) {
        if (!agg_node.groups[k] || !pure(*agg_node.groups[k]) || !CollectExprRefsAst(*agg_node.groups[k], cb, cr, bad) || bad) return false;
        const LogicalType &gt = agg_node.groups[k]->return_type;
        if (gt.IsNested() || HasTemporalEqualityLeafAst(gt)) return false;
        if (!IsTrivialPassThroughOrCompressExpr(*agg_node.groups[k])) out.has_computed_expr = true;
    }
    if (out.synthetic_count) out.total_rewritten_aggs = 1u;
    else {
        out.agg_kinds.reserve(na); out.agg_return_types.reserve(na); out.agg_minmax_dtypes.reserve(na);
        for (size_t a = 0u; a < na; ++a) {
            if (!agg_node.expressions[a] || agg_node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) return false;
            const auto &agg = agg_node.expressions[a]->Cast<BoundAggregateExpression>();
            if (agg.order_bys && !agg.order_bys->orders.empty()) return false;
            if (agg.filter) {
                if (!scalar || !pure(*agg.filter) || !CollectExprRefsAst(*agg.filter, cb, cr, bad) || bad) return false;
                has_filter = true;
                out.has_computed_expr = true;
            }
            const std::string c = CanonicalFuncName(agg); const bool dist = agg.IsDistinct(); int kind = 0; size_t slots = 1u; bool hv = false; TenzzaDType mmdt = TENZZA_DTYPE_I64;
            if (c == "count_star" || (c == "count" && agg.children.empty())) { if (dist) return false; kind = 0; }
            else if (c == "count") { kind = dist ? 2 : 1; hv = true; }
            else if (c == "sum" || c == "sum_no_overflow") { if (dist) return false; const bool flt = (agg.return_type.id() == LogicalTypeId::DOUBLE || agg.return_type.id() == LogicalTypeId::FLOAT); kind = flt ? 4 : 3; hv = true; mmdt = flt ? TENZZA_DTYPE_F64 : TENZZA_DTYPE_I128; }
            else if (c == "avg") { if (dist || agg.return_type.id() != LogicalTypeId::DOUBLE) return false; kind = 5; slots = 2u; hv = true; mmdt = TENZZA_DTYPE_F64; }
            else if ((c == "min" || c == "max") && !dist) { kind = (c == "min") ? 6 : 7; hv = true; if (!TryMapLogicalTypeToBridgeDType(agg.return_type, mmdt)) return false; }
            else return false;
            if (hv) {
                if (agg.children.size() != 1u || !agg.children[0] || !pure(*agg.children[0])) return false;
                const auto &t = agg.children[0]->return_type;
                if (t.IsNested()) return false;
                // DISTINCT and MIN/MAX over temporal equality domains need the
                // normal executor's temporal comparison key instead of raw bits.
                if ((kind == 2 || kind == 6 || kind == 7) && HasTemporalEqualityLeafAst(t)) return false;
                if (kind == 3 || kind == 4 || kind == 5) {
                    // Floating weighted SUM/AVG can reorder with cancellation and
                    // weighted I128 multiplication is exact only for <=64-bit
                    // integers and <=18-digit decimals; wider, floating, or typed
                    // AVG inputs route to the normal GPU plan at plan time.
                    TenzzaDType cdt = TENZZA_DTYPE_I64;
                    if (kind == 4 || !TryMapLogicalTypeToBridgeDType(t, cdt) ||
                        !IsSafeLocalDictWeightedIntOrDecType(t) || !IsLocalDictIntDType(cdt)) {
                        return false;
                    }
                    if (kind == 5 &&
                        (t.id() == LogicalTypeId::DECIMAL || t.id() == LogicalTypeId::SMALLINT)) {
                        return false;
                    }
                }
                if (scalar) {
                    // Scalar LocalDictPreAgg does not materialize AVG.
                    if (kind == 5) scalar_safe = false;
                    TenzzaDType bridge_dt = TENZZA_DTYPE_I64;
                    if ((kind == 1 && t.id() != LogicalTypeId::SQLNULL &&
                         !TryMapLogicalTypeToBridgeDType(t, bridge_dt)) ||
                        (kind == 2 && !TryMapLogicalTypeToBridgeDType(t, bridge_dt))) {
                        scalar_safe = false;
                    }
                    if ((kind == 6 || kind == 7) && !(t.IsIntegral() || t.id() == LogicalTypeId::VARCHAR))
                        scalar_safe = false;
                }
                if (!CollectExprRefsAst(*agg.children[0], cb, cr, bad) || bad) return false;
                if (!IsTrivialPassThroughOrCompressExpr(*agg.children[0])) out.has_computed_expr = true;
            }
            out.total_rewritten_aggs += slots; if (out.total_rewritten_aggs > TENZZA_AGG_MAX_AGGS) return false;
            out.agg_kinds.push_back(kind); out.agg_return_types.push_back(agg.return_type); out.agg_minmax_dtypes.push_back(mmdt);
        }
    }
    const ExecNode *cur = agg_node.children[0].get();
    while (cur && cur->kind == ExecNodeKind::PROJECTION) {
        if (cur->children.size() != 1u || !cur->children[0] || cur->expressions.size() != cur->output_bindings.size()) return false;
        if (scalar && (cur->is_scalar_subquery_error_guard || cur->output_types.size() != cur->expressions.size() || !cur->projection_map.empty())) {
            scalar_safe = false;
        }
        std::vector<size_t> slots;
        std::vector<uint8_t> mk(cur->expressions.size(), 0u);
        if (!cr.empty()) {
            slots.reserve(cur->expressions.size());
            for (size_t i = 0u; i < cur->expressions.size(); ++i) { slots.push_back(i); mk[i] = 1u; }
            for (auto it = cr.begin(); it != cr.end(); ++it) if (*it >= cur->expressions.size()) return false;
        } else {
            std::unordered_map<uint64_t, size_t> b2i; for (size_t i = 0u; i < cur->output_bindings.size(); ++i) b2i[PackBindingKey(cur->output_bindings[i])] = i;
            for (auto it = cb.begin(); it != cb.end(); ++it) { auto bit = b2i.find(*it); if (bit == b2i.end()) return false; mk[bit->second] = 1u; }
            for (size_t i = 0u; i < cur->expressions.size(); ++i) if (mk[i] != 0u) slots.push_back(i);
        }
        if (scalar) {
            for (size_t i = 0u; i < cur->expressions.size(); ++i) {
                if (mk[i] == 0u &&
                    (!cur->expressions[i] || cur->expressions[i]->CanThrow() ||
                     cur->expressions[i]->IsVolatile() || cur->expressions[i]->HasSubquery() ||
                     ExprContainsErrorFunc(*cur->expressions[i]))) {
                    scalar_safe = false;
                }
            }
        }
        std::unordered_set<uint64_t> nb; std::unordered_set<idx_t> nr;
        for (size_t si = 0u; si < slots.size(); ++si) {
            const size_t idx = slots[si];
            if (!cur->expressions[idx] || !pure(*cur->expressions[idx]) || !CollectExprRefsAst(*cur->expressions[idx], nb, nr, bad) || bad) return false;
            if (!IsTrivialPassThroughOrCompressExpr(*cur->expressions[idx])) out.has_computed_expr = true;
        }
        out.below_projs.push_back(cur); out.needed_proj_slots.push_back(std::move(slots)); cb = std::move(nb); cr = std::move(nr); cur = cur->children[0].get();
    }
    if (cur && cur->kind == ExecNodeKind::FILTER && cur->children.size() == 1u && cur->children[0] && !cur->expressions.empty()) {
        std::unordered_set<uint64_t> fb = cb; std::unordered_set<idx_t> fr = cr;
        bool fok = !(agg_node.groups.empty() && !forced_a3 && AllFilterExprsDirectCompressed(cur->expressions));
        for (size_t fi = 0u; fok && fi < cur->expressions.size(); ++fi) { bool fbad = false; if (!cur->expressions[fi] || !pure(*cur->expressions[fi]) || !CollectExprRefsAst(*cur->expressions[fi], fb, fr, fbad) || fbad) fok = false; }
        if (fok) { out.below_filter = cur; out.has_computed_expr = true; cb = std::move(fb); cr = std::move(fr); cur = cur->children[0].get(); }
    }
    if (!cur || (has_filter && out.below_filter)) return false;
    if (scalar && !out.below_filter &&
        (!scalar_safe || (!forced_a3 && !out.has_computed_expr) || cur->kind != ExecNodeKind::SEQ_SCAN ||
         !cur->expressions.empty() || (cur->table_filters && !cur->table_filters->filters.empty()))) return false;
    std::unordered_map<uint64_t, size_t> bb2i; for (size_t i = 0u; i < cur->output_bindings.size(); ++i) bb2i[PackBindingKey(cur->output_bindings[i])] = i;
    std::unordered_set<size_t> bcols;
    for (auto it = cb.begin(); it != cb.end(); ++it) { auto bit = bb2i.find(*it); if (bit == bb2i.end()) return false; bcols.insert(bit->second); }
    for (auto it = cr.begin(); it != cr.end(); ++it) { if (*it >= cur->output_bindings.size()) return false; bcols.insert(static_cast<size_t>(*it)); }
    if (bcols.size() != 1u) return false;
    const size_t tidx = *bcols.begin();
    if ((!cr.empty() && tidx != 0u) || tidx >= cur->output_types.size() || cur->output_types[tidx].id() != LogicalTypeId::VARCHAR || (!forced_a3 && !out.has_computed_expr)) return false;
    out.base_child = cur; out.target_base_col_idx = tidx; return true;
}

bool PlanBoundScalarDictPreAgg(ClientContext *client_ctx, int32_t device_id,
                               uint64_t total_vram_bytes, const ExecNode &agg_node,
                               bool forced_a3, LocalDictPreAggPlanAst &plan_out) {
    plan_out = LocalDictPreAggPlanAst();
#ifndef TENZZA_PACKED_VARCHAR_130
    (void)client_ctx; (void)device_id; (void)total_vram_bytes; (void)agg_node; (void)forced_a3;
    return false;
#else
    if (!client_ctx || device_id != 0 || !agg_node.groups.empty() || agg_node.has_grouping_sets ||
        agg_node.is_two_stage_gpu_agg || agg_node.has_extended_aggs || agg_node.expressions.empty()) {
        return false;
    }
    if (!TenzzaGpuStoreEnabled()) {
        return false;
    }
    // Honor explicit morsel-streaming overrides (tenzza_morsel_rows / TENZZA_MORSEL_ROWS).
    {
        Value sv;
        if (client_ctx->TryGetCurrentSetting("tenzza_morsel_rows", sv) && !sv.IsNull() &&
            sv.GetValue<int64_t>() > 0LL) {
            return false;
        }
        if (const char *ev = std::getenv("TENZZA_MORSEL_ROWS")) {
            if (ev[0] != '\0') {
                char *ep = nullptr;
                const unsigned long long parsed = std::strtoull(ev, &ep, 10);
                if (ep && ep != ev && *ep == '\0' && parsed > 0ULL) {
                    return false;
                }
            }
        }
    }

    if (!AnalyzeLocalDictPreAggPlanAst(agg_node, forced_a3, plan_out)) {
        plan_out = LocalDictPreAggPlanAst();
        return false;
    }
    if (!plan_out.base_child || plan_out.below_filter != nullptr || plan_out.synthetic_count ||
        plan_out.agg_kinds.size() != agg_node.expressions.size()) {
        plan_out = LocalDictPreAggPlanAst();
        return false;
    }

    // Reject non-binary VARCHAR collations at plan time so the ordinary path reports them uniformly.
    std::string non_bin_coll;
    for (size_t p = 0u; p < plan_out.below_projs.size(); ++p) {
        const ExecNode *pn = plan_out.below_projs[p];
        const std::vector<size_t> &slots = plan_out.needed_proj_slots[p];
        for (size_t si = 0u; si < slots.size(); ++si) {
            if (WalkNonBinaryCollation(*pn->expressions[slots[si]], non_bin_coll)) {
                plan_out = LocalDictPreAggPlanAst();
                return false;
            }
        }
    }
    for (size_t a = 0u; a < agg_node.expressions.size(); ++a) {
        const BoundAggregateExpression &ba = agg_node.expressions[a]->Cast<BoundAggregateExpression>();
        if (WalkNonBinaryCollation(*agg_node.expressions[a], non_bin_coll) ||
            (ba.filter && WalkNonBinaryCollation(*ba.filter, non_bin_coll))) {
            plan_out = LocalDictPreAggPlanAst();
            return false;
        }
        for (size_t c = 0u; c < ba.children.size(); ++c) {
            if (ba.children[c] && WalkNonBinaryCollation(*ba.children[c], non_bin_coll)) {
                plan_out = LocalDictPreAggPlanAst();
                return false;
            }
        }
    }

    const ExecNode &scan = *plan_out.base_child;
    if (scan.kind != ExecNodeKind::SEQ_SCAN || !scan.bind_data || !scan.table_function.function ||
        !scan.expressions.empty() || (scan.table_filters && !scan.table_filters->filters.empty())) {
        plan_out = LocalDictPreAggPlanAst();
        return false;
    }
    std::shared_ptr<TzdbTableHandle> tz = ResolveTzdbHandleForScan(*client_ctx, scan);
    if (!tz) {
        plan_out = LocalDictPreAggPlanAst();
        return false;
    }

    static const uint64_t kMinScalarDictRows = 100000ULL;
    static const uint64_t kMaxStoreScanRows = (1ULL << 30);
    static const uint32_t kMaxVNativeSegs = (1u << 20);
    static const uint32_t kMaxVNativeLocalId = (1u << 28);
    static const uint64_t kMaxEntriesCapCeil = 48000000ULL;

    const uint64_t total_rows = tz->total_rows();
    const uint32_t num_rgs = tz->rg_count();
    if (total_rows == 0ULL || total_rows > kMaxStoreScanRows ||
        num_rgs == 0u || num_rgs >= kMaxVNativeSegs) {
        plan_out = LocalDictPreAggPlanAst();
        return false;
    }
    if (!forced_a3 && total_rows < kMinScalarDictRows) {
        plan_out = LocalDictPreAggPlanAst();
        return false;
    }

    // Exact physical column mapping matching ResolveScanOutputSpecs + ResolveStoreColSpec
    // across ALL projected scan output columns (any incompatible sibling forces flat MVCC scan).
    const size_t n_out = scan.output_bindings.size();
    if (n_out == 0u || plan_out.target_base_col_idx >= n_out) {
        plan_out = LocalDictPreAggPlanAst();
        return false;
    }
    const bool use_proj = (scan.table_function.projection_pushdown && !scan.projection_ids.empty());
    uint32_t target_cidx = 0u;
    bool found_target = false;
    std::vector<std::pair<uint32_t, bool>> unique_cols;
    std::unordered_set<uint32_t> seen_cidxs;
    for (size_t i = 0u; i < n_out; ++i) {
        if (use_proj && i >= scan.projection_ids.size()) {
            plan_out = LocalDictPreAggPlanAst();
            return false;
        }
        const idx_t rel = use_proj ? scan.projection_ids[i] : static_cast<idx_t>(i);
        if (rel >= scan.column_ids.size()) {
            plan_out = LocalDictPreAggPlanAst();
            return false;
        }
        const ColumnIndex &ci = scan.column_ids[rel];
        if (ci.IsRowIdColumn()) {
            if (i == plan_out.target_base_col_idx) {
                plan_out = LocalDictPreAggPlanAst();
                return false;
            }
            continue;
        }
        if (ci.IsVirtualColumn() || !ci.GetChildIndexes().empty()) {
            plan_out = LocalDictPreAggPlanAst();
            return false;
        }
        const uint32_t cidx = static_cast<uint32_t>(ci.GetPrimaryIndex());
        if (cidx >= tz->num_cols() || cidx >= tz->duckdb_types().size() ||
            tz->col_schema(cidx).logical_type == TZDB_TYPE_HUGEINT) {
            plan_out = LocalDictPreAggPlanAst();
            return false;
        }
        const LogicalType &lt = tz->duckdb_types()[cidx];
        TenzzaDType dt = TENZZA_DTYPE_I64;
        if (plan::HasNonBinaryVarcharCollationInType(lt, non_bin_coll) ||
            (i < scan.output_types.size() &&
             plan::HasNonBinaryVarcharCollationInType(scan.output_types[i], non_bin_coll)) ||
            !TryMapLogicalTypeToBridgeDType(lt, dt) || dt == TENZZA_DTYPE_I128) {
            plan_out = LocalDictPreAggPlanAst();
            return false;
        }
        const bool is_varchar =
            (tz->col_schema(cidx).logical_type == TZDB_TYPE_VARCHAR || dt == TENZZA_DTYPE_VARCHAR);
        if (i == plan_out.target_base_col_idx) {
            if (!is_varchar || tz->col_schema(cidx).logical_type != TZDB_TYPE_VARCHAR ||
                dt != TENZZA_DTYPE_VARCHAR) {
                plan_out = LocalDictPreAggPlanAst();
                return false;
            }
            target_cidx = cidx;
            found_target = true;
        }
        if (seen_cidxs.insert(cidx).second) {
            unique_cols.push_back(std::make_pair(cidx, is_varchar));
        }
    }
    if (!found_target) {
        plan_out = LocalDictPreAggPlanAst();
        return false;
    }

    // Honor exact tenzza_storage_local_dict_weights_prepare bounds:
    //   - max_cap = forced ? min(max(rows, 1024), 48M) : min(rows / 2, 48M)
    //   - effective_entries_cap = (!is_forced && rows >= 16) ? min(max_cap, rows / 4) : max_cap
    //   - possible NULL slot (+1) included in upper_entries
    //   - per-RG codec eligibility (CONSTANT / SORTED_FC_DICT / DICT_SUBSTREAM / ALL_NULL only)
    //   - contiguous RG row_start coverage and hard flat VARCHAR byte cap.
    const uint64_t max_cap = forced_a3
        ? std::min<uint64_t>(std::max<uint64_t>(total_rows, 1024ULL), kMaxEntriesCapCeil)
        : std::min<uint64_t>(total_rows / 2ULL, kMaxEntriesCapCeil);
    if (max_cap == 0ULL) {
        plan_out = LocalDictPreAggPlanAst();
        return false;
    }
    const bool is_forced_cap = (max_cap > total_rows / 2ULL);
    const uint64_t effective_entries_cap =
        (!is_forced_cap && total_rows >= 16ULL)
            ? std::min<uint64_t>(max_cap, total_rows / 4ULL)
            : max_cap;
    const uint64_t count_slots_cap =
        std::min<uint64_t>(0x7FFFFFFFULL, std::max<uint64_t>(max_cap, kMaxEntriesCapCeil));
    uint64_t hard_flat_cap = (total_vram_bytes >= (40ULL << 30))
        ? (2560ULL << 20)
        : (1536ULL << 20);
#ifdef __APPLE__
    hard_flat_cap = std::min<uint64_t>(hard_flat_cap, 0x7FFFFFFFULL);
#endif

    uint64_t covered_rows = 0ULL;
    uint64_t sum_seg_slots = 0ULL;
    uint64_t sum_dict_bytes = 0ULL;
    bool may_have_null = false;
    bool any_nonnull_rg = false;
    for (uint32_t rg = 0u; rg < num_rgs; ++rg) {
        const TzdbChunkDesc &cd = tz->chunk(target_cidx, rg);
        if (cd.row_count == 0u) continue;
        if (cd.row_start != covered_rows || cd.row_count >= kMaxVNativeLocalId) {
            plan_out = LocalDictPreAggPlanAst();
            return false;
        }
        covered_rows += static_cast<uint64_t>(cd.row_count);
        if (cd.validity_mode == TZDB_VAL_ALL_NULL) {
            may_have_null = true;
            continue;
        }
        if (cd.validity_mode != TZDB_VAL_ALL_VALID || cd.zone_map.null_count > 0ULL) {
            may_have_null = true;
        }
        if (cd.inner_codec != TZDB_INNER_VARCHAR_CONSTANT &&
            cd.inner_codec != TZDB_INNER_VARCHAR_SORTED_FC_DICT &&
            cd.inner_codec != TZDB_INNER_VARCHAR_DICT_SUBSTREAM) {
            plan_out = LocalDictPreAggPlanAst();
            return false;
        }
        uint64_t seg_slots = 0ULL;
        uint64_t rg_bytes = 0ULL;
        if (cd.inner_codec == TZDB_INNER_VARCHAR_CONSTANT) {
            seg_slots = 1ULL;
            rg_bytes = (cd.extra_u32_0 >= 2u)
                           ? static_cast<uint64_t>(cd.extra_u32_1)
                           : static_cast<uint64_t>(cd.uncompressed_bytes);
        } else if (cd.extra_u32_0 > 0u) {
            if (cd.extra_u32_0 >= kMaxVNativeLocalId) {
                plan_out = LocalDictPreAggPlanAst();
                return false;
            }
            seg_slots = static_cast<uint64_t>(cd.extra_u32_0 - 1u);
            rg_bytes = static_cast<uint64_t>(cd.extra_u32_1);
        } else {
            seg_slots = static_cast<uint64_t>(cd.row_count);
            rg_bytes = static_cast<uint64_t>(cd.uncompressed_bytes);
        }
        if (seg_slots > 0ULL) any_nonnull_rg = true;
        if (!forced_a3) {
            const uint64_t de = (cd.zone_map.distinct_count > 0ULL)
                                    ? std::max<uint64_t>(cd.zone_map.distinct_count, seg_slots)
                                    : seg_slots;
            if (de > static_cast<uint64_t>(kMaxDictLiftCard) ||
                (de > static_cast<uint64_t>(kMaxDictLiftCardBase) && de * 16ULL > total_rows)) {
                plan_out = LocalDictPreAggPlanAst();
                return false;
            }
        }
        if (seg_slots > count_slots_cap || sum_seg_slots > count_slots_cap - seg_slots ||
            rg_bytes > hard_flat_cap || sum_dict_bytes > hard_flat_cap - rg_bytes) {
            plan_out = LocalDictPreAggPlanAst();
            return false;
        }
        sum_seg_slots += seg_slots;
        sum_dict_bytes += rg_bytes;
    }
    if (covered_rows != total_rows || !any_nonnull_rg) {
        plan_out = LocalDictPreAggPlanAst();
        return false;
    }
    const uint64_t null_slot = may_have_null ? 1ULL : 0ULL;
    if (sum_seg_slots > std::numeric_limits<uint64_t>::max() - null_slot) {
        plan_out = LocalDictPreAggPlanAst();
        return false;
    }
    const uint64_t upper_entries = sum_seg_slots + null_slot;
    if (upper_entries == 0ULL || upper_entries > effective_entries_cap ||
        (!forced_a3 && upper_entries > kMaxLocalDictSumComputed)) {
        plan_out = LocalDictPreAggPlanAst();
        return false;
    }

    const TenzzaColumnStoreAPI *store = NativeEngineBackend::FastGpuColumnStoreAPI();
    if (!store || !store->has_col ||
        (!store->upload_tzdb_varchar_stream && !store->upload_tzdb_varchar_col) ||
        !NativeEngineBackend::HasLocalDictWeightsApi()) {
        plan_out = LocalDictPreAggPlanAst();
        return false;
    }

    const uint64_t thash = tz->table_hash();
    const int32_t cur_layout = store->has_col(TenzzaColKey{thash, total_rows, target_cidx, 0u});
    if (cur_layout != TENZZA_COL_ABSENT && cur_layout != TENZZA_COL_VARCHAR_NATIVE_COMP) {
        plan_out = LocalDictPreAggPlanAst();
        return false;
    }
    uint64_t cold_col_bytes = 0ULL;
    std::vector<BoundScalarDictScanCol> scan_cols;
    scan_cols.reserve(unique_cols.size());
    for (size_t u = 0u; u < unique_cols.size(); ++u) {
        const uint32_t uc = unique_cols[u].first;
        const bool uv = unique_cols[u].second;
        if (!uv && !store->upload_tzdb_fixed_stream && !store->upload_tzdb_fixed_col) {
            plan_out = LocalDictPreAggPlanAst();
            return false;
        }
        const int32_t ul = (uc == target_cidx)
            ? cur_layout
            : store->has_col(TenzzaColKey{thash, total_rows, uc, 0u});
        const uint64_t est = EstimateTzdbFullColGpuBytesStorage(*tz, uc, uv, false);
        scan_cols.push_back(BoundScalarDictScanCol(uc, est, uv));
        if (ul == TENZZA_COL_ABSENT) {
            cold_col_bytes = (cold_col_bytes > std::numeric_limits<uint64_t>::max() - est)
                                 ? std::numeric_limits<uint64_t>::max()
                                 : (cold_col_bytes + est);
        } else {
            TenzzaColumnStorageKind sk = TENZZA_STORAGE_FLAT;
            if (!MapTzdbStoreLayoutToStorageKind(ul, uv, sk)) {
                plan_out = LocalDictPreAggPlanAst();
                return false;
            }
        }
    }

    plan_out.scalar_bound_verified = true;
    plan_out.forced_a3 = forced_a3;
    plan_out.bound_may_have_null = may_have_null;
    plan_out.bound_table_hash = thash;
    plan_out.bound_total_rows = total_rows;
    plan_out.bound_col_idx = target_cidx;
    plan_out.bound_rg_count = num_rgs;
    plan_out.bound_upper_entries = upper_entries;
    plan_out.bound_upper_dict_bytes = sum_dict_bytes;
    plan_out.bound_cold_col_bytes = cold_col_bytes;
    plan_out.bound_hard_flat_cap = hard_flat_cap;
    plan_out.bound_device_id = device_id;
    plan_out.bound_scan_cols = std::move(scan_cols);
    return true;
#endif
}
void CheckLocalDictPlanCollationOrThrow(const ExecNode &agg_node, const std::vector<const ExecNode *> &below_projs,
                                        const std::vector<std::vector<size_t>> &needed_proj_slots, const ExecNode *below_filter) {
    for (size_t p = 0u; p < below_projs.size(); ++p) for (size_t si = 0u; si < needed_proj_slots[p].size(); ++si) CheckNonBinaryCollationOrThrowAst(*below_projs[p]->expressions[needed_proj_slots[p][si]]);
    if (below_filter) for (size_t fi = 0u; fi < below_filter->expressions.size(); ++fi) if (below_filter->expressions[fi]) CheckNonBinaryCollationOrThrowAst(*below_filter->expressions[fi]);
    for (size_t k = 0u; k < agg_node.groups.size(); ++k) CheckNonBinaryCollationOrThrowAst(*agg_node.groups[k]);
    for (size_t a = 0u; a < agg_node.expressions.size(); ++a) CheckNonBinaryCollationOrThrowAst(*agg_node.expressions[a]);
}
bool TryMatchNativeTransientDictChain(const Expression &ke, std::vector<TenzzaTransientDictOpDesc> &ops_out) {
    ops_out.clear(); if (ke.GetExpressionClass() != ExpressionClass::BOUND_FUNCTION || ke.return_type.id() != LogicalTypeId::VARCHAR || !HasBinaryVarcharCollation(ke.return_type)) return false;
    std::vector<TenzzaTransientDictOpDesc> rev; rev.reserve(8u); const Expression *cur = &ke;
    while (cur && cur->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION && rev.size() < 8u) {
        const auto &fn = cur->Cast<BoundFunctionExpression>();
        if (fn.return_type.id() != LogicalTypeId::VARCHAR || !HasBinaryVarcharCollation(fn.return_type) || fn.children.empty() || !fn.children[0] || fn.children[0]->return_type.id() != LogicalTypeId::VARCHAR || !HasBinaryVarcharCollation(fn.children[0]->return_type)) return false;
        const std::string c = CanonicalFuncName(fn); TenzzaTransientDictOpDesc d; std::memset(&d, 0, sizeof(d));
        if (c == "upper" && fn.children.size() == 1u) d.op_kind = TENZZA_TDICT_OP_UPPER_ASCII;
        else if (c == "lower" && fn.children.size() == 1u) d.op_kind = TENZZA_TDICT_OP_LOWER_ASCII;
        else if (c == "trim" && fn.children.size() == 1u) d.op_kind = TENZZA_TDICT_OP_TRIM_WS;
        else if (c == "ltrim" && fn.children.size() == 1u) d.op_kind = TENZZA_TDICT_OP_LTRIM_WS;
        else if (c == "rtrim" && fn.children.size() == 1u) d.op_kind = TENZZA_TDICT_OP_RTRIM_WS;
        else if (c == "substring" && (fn.children.size() == 2u || fn.children.size() == 3u) && fn.children[1]) {
            int64_t sp = 1LL, sl = -1LL; if (!expr_lower_detail::TryExtractConstInt64(*fn.children[1], sp)) return false;
            if (fn.children.size() == 3u && (!fn.children[2] || !expr_lower_detail::TryExtractConstInt64(*fn.children[2], sl))) return false;
            if (!NormalizeSubstringSlice(fn, sp, sl)) return false;
            d.op_kind = TENZZA_TDICT_OP_SUBSTRING_UTF8; d.param0 = sp; d.param1 = (fn.children.size() == 2u) ? -1LL : sl;
        } else if (c == "left" && fn.children.size() == 2u && fn.children[1]) {
            int64_t kl = 0LL; if (!expr_lower_detail::TryExtractConstInt64(*fn.children[1], kl) || kl < 0LL) return false;
            d.op_kind = TENZZA_TDICT_OP_SUBSTRING_UTF8; d.param0 = 1LL; d.param1 = kl;
        } else return false;
        rev.push_back(d); cur = fn.children[0].get();
    }
    if (rev.empty() || !cur || !IsBareColOrBoundRef(*cur)) return false;
    ops_out.assign(rev.rbegin(), rev.rend()); return true;
}
bool IsTzdbVarcharColLowCardLocalDict(const TzdbTableHandle &tz, uint32_t cidx, bool is_bare) {
    if (cidx >= tz.num_cols() || tz.rg_count() == 0u) return false;
    const uint64_t max_sum = is_bare ? kMaxLocalDictSumBare : kMaxLocalDictSumComputed; uint64_t total_rows = 0ULL, sum_ents = 0ULL;
    for (uint32_t rg = 0u; rg < tz.rg_count(); ++rg) total_rows += static_cast<uint64_t>(tz.chunk(cidx, rg).row_count);
    for (uint32_t rg = 0u; rg < tz.rg_count(); ++rg) {
        const auto &cd = tz.chunk(cidx, rg); if (cd.row_count == 0u || cd.validity_mode == TZDB_VAL_ALL_NULL) continue;
        if (cd.inner_codec != TZDB_INNER_VARCHAR_CONSTANT && cd.inner_codec != TZDB_INNER_VARCHAR_SORTED_FC_DICT && cd.inner_codec != TZDB_INNER_VARCHAR_DICT_SUBSTREAM) return false;
        uint64_t de = (cd.zone_map.distinct_count > 0ULL) ? cd.zone_map.distinct_count : static_cast<uint64_t>(cd.extra_u32_0);
        if (de == 0ULL) de = (cd.inner_codec == TZDB_INNER_VARCHAR_CONSTANT) ? 1ULL : static_cast<uint64_t>(cd.row_count);
        if (de > static_cast<uint64_t>(kMaxDictLiftCard) || (de > static_cast<uint64_t>(kMaxDictLiftCardBase) && de * 16ULL > total_rows)) return false;
        sum_ents += de; if (sum_ents > max_sum) return false;
    }
    return true;
}
bool IsKeyAllowedForDictLift(const ExecNode &agg_node, bool has_sec_tb, uint8_t sec_tb_key_idx, size_t k) {
    return k < agg_node.groups.size() && agg_node.groups[k] && k < agg_node.output_types.size() && agg_node.output_types[k] == agg_node.groups[k]->return_type && !(has_sec_tb && sec_tb_key_idx == k && agg_node.groups.size() > 1u);
}
bool StaticHasDictLiftCandidate(const ExecNode &agg_node, bool has_sec_tb, uint8_t sec_tb_key_idx, const std::vector<const ExecNode *> &projs, const ExecNode &base) {
    for (size_t k = 0u; k < agg_node.groups.size(); ++k) {
        if (!IsKeyAllowedForDictLift(agg_node, has_sec_tb, sec_tb_key_idx, k)) continue;
        unique_ptr<Expression> comp; size_t bs = 0u;
        if (ComposeExprThroughProjections(*agg_node.groups[k], projs, 0u, comp) && comp && !comp->IsVolatile() && !comp->HasSubquery() && !ExprContainsErrorFunc(*comp) &&
            HasBinaryVarcharCollation(comp->return_type) && ResolveSingleReferencedSlot(base.output_bindings, base.output_bindings.size(), *comp, bs) &&
            bs < base.output_types.size() && base.output_types[bs].id() == LogicalTypeId::VARCHAR && HasBinaryVarcharCollation(base.output_types[bs])) return true;
    }
    return false;
}
bool AnalyzeDictLiftProjPlanAst(const ExecNode &agg_node, bool has_sec_tb, uint8_t sec_tb_key_idx,
                                const std::vector<const ExecNode *> &peeled_projs, const vector<ColumnBinding> &base_bindings,
                                size_t base_col_count, const std::vector<uint8_t> &base_elig_bare,
                                const std::vector<uint8_t> &base_elig_comp, const std::vector<LogicalType> &base_types, DictLiftProjAnalysisAst &out) {
    const size_t nk = agg_node.groups.size(); const bool has_p = !peeled_projs.empty();
    const ExecNode *top = has_p ? peeled_projs[0] : nullptr; const size_t tns = has_p ? top->expressions.size() : 0u;
    if (has_p && (!top || top->expressions.size() != top->output_bindings.size() || tns == 0u)) return false;
    out.comp_keys.resize(nk); out.key_base_slot.assign(nk, 0u); out.has_comp_key.assign(nk, 0u); out.ktop.assign(nk, -1); bool any_cand = false;
    for (size_t k = 0u; k < nk; ++k) {
        size_t bs = 0u;
        if (!IsKeyAllowedForDictLift(agg_node, has_sec_tb, sec_tb_key_idx, k) || !ComposeExprThroughProjections(*agg_node.groups[k], peeled_projs, 0u, out.comp_keys[k]) ||
            !out.comp_keys[k] || !ResolveSingleReferencedSlot(base_bindings, base_col_count, *out.comp_keys[k], bs) || bs >= base_types.size()) continue;
        const bool bare = IsBareColOrBoundRef(*out.comp_keys[k]) && out.comp_keys[k]->return_type == base_types[bs];
        if (!(bare ? base_elig_bare[bs] : base_elig_comp[bs])) continue;
        out.key_base_slot[k] = bs; out.has_comp_key[k] = 1u; any_cand = true; size_t ps = 0u;
        if (has_p && ResolveExprColSlotAst(*agg_node.groups[k], top->output_bindings, tns, ps) && top->expressions[ps] && top->expressions[ps]->return_type == agg_node.groups[k]->return_type) out.ktop[k] = static_cast<int32_t>(ps);
    }
    if (!any_cand) return false;
    out.blocked.assign(tns, 0u); out.top_comp.resize(tns); out.est_skip.assign(tns, 0u);
    if (has_p) {
        auto mark_blk = [&](const Expression &e) -> bool { std::unordered_set<size_t> sl; if (!CollectExprReferencedSlots(top->output_bindings, tns, e, false, sl)) return false; for (auto it = sl.begin(); it != sl.end(); ++it) out.blocked[*it] = 1u; return true; };
        for (size_t a = 0u; a < agg_node.expressions.size(); ++a) {
            if (!agg_node.expressions[a] || agg_node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) return false;
            const auto &agg = agg_node.expressions[a]->Cast<BoundAggregateExpression>();
            for (size_t c = 0u; c < agg.children.size(); ++c) if (agg.children[c] && !mark_blk(*agg.children[c])) return false;
            if (agg.filter && !mark_blk(*agg.filter)) return false;
        }
        for (size_t k = 0u; k < nk; ++k) if ((out.has_comp_key[k] == 0u || out.ktop[k] < 0) && agg_node.groups[k] && !mark_blk(*agg_node.groups[k])) return false;
        for (size_t s = 0u; s < tns; ++s) {
            if (!top->expressions[s]) return false;
            if (peeled_projs.size() > 1u) { if (!ComposeExprThroughProjections(*top->expressions[s], peeled_projs, 1u, out.top_comp[s]) || !out.top_comp[s]) return false; }
            else out.top_comp[s] = top->expressions[s]->Copy();
        }
        for (size_t k = 0u; k < nk; ++k) if (out.has_comp_key[k] != 0u && out.ktop[k] >= 0 && out.blocked[static_cast<size_t>(out.ktop[k])] == 0u) out.est_skip[static_cast<size_t>(out.ktop[k])] = 1u;
    }
    return true;
}
bool IsAllCountStarAggNode(const ExecNode &node, bool require_single_expr) {
    if (!node.groups.empty() || node.children.size() != 1u || !node.children[0] || node.expressions.empty() || (require_single_expr && node.expressions.size() != 1u)) return false;
    for (size_t a = 0u; a < node.expressions.size(); ++a) {
        if (!node.expressions[a] || node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) return false;
        const auto &agg = node.expressions[a]->Cast<BoundAggregateExpression>(); const std::string cn = CanonicalFuncName(agg);
        if (agg.IsDistinct() || agg.filter || (agg.order_bys && !agg.order_bys->orders.empty()) || !(cn == "count_star" || (cn == "count" && agg.children.empty())) || agg.return_type.id() != LogicalTypeId::BIGINT) return false;
    }
    return true;
}
uint64_t EstimateKeyExprsNdvAst(ClientContext &client, const ExecNode *child_node, const std::vector<const Expression *> &key_exprs, uint64_t input_row_count, uint64_t opt_card_hint) {
    if (key_exprs.empty() || input_row_count == 0ULL) return 1ULL;
    uint64_t est = (opt_card_hint > 0ULL) ? std::min<uint64_t>(input_row_count, opt_card_hint) : 0ULL;
    const ExecNode *cur = child_node; bool has_filter = false; std::vector<const ExecNode *> proj_chain;
    while (cur && (cur->kind == ExecNodeKind::PROJECTION || cur->kind == ExecNodeKind::FILTER)) {
        if (cur->children.size() != 1u || !cur->children[0]) { cur = nullptr; break; }
        if (cur->kind == ExecNodeKind::PROJECTION) proj_chain.push_back(cur); else has_filter = true;
        cur = cur->children[0].get();
    }
    std::shared_ptr<TzdbTableHandle> tz;
    if (cur && cur->kind == ExecNodeKind::SEQ_SCAN && cur->bind_data) {
        if ((cur->table_filters && !cur->table_filters->filters.empty()) || !cur->expressions.empty()) has_filter = true;
        tz = ResolveTzdbHandleForScan(client, *cur); if (tz && tz->rg_count() == 0u) tz.reset();
    }
    auto peel_wrap = [](const Expression *e, uint64_t &ccap, uint64_t &tdiv) -> const Expression * {
        while (e && e->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
            const auto &fn = e->Cast<BoundFunctionExpression>(); const std::string c = CanonicalFuncName(fn);
            if ((c == "__internal_compress_integral_utinyint" || c == "__internal_compress_integral_usmallint" || c == "__internal_compress_integral_uinteger" || c == "__internal_compress_integral_ubigint") && fn.children.size() == 2u && fn.children[0]) {
                if (c == "__internal_compress_integral_utinyint") ccap = ccap ? std::min<uint64_t>(ccap, 257ULL) : 257ULL;
                else if (c == "__internal_compress_integral_usmallint") ccap = ccap ? std::min<uint64_t>(ccap, 65537ULL) : 65537ULL;
                e = fn.children[0].get(); continue;
            }
            if ((c == "date_trunc" || c == "datetrunc") && fn.children.size() == 2u && fn.children[0] && fn.children[1] && fn.children[0]->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
                const Value &uv = fn.children[0]->Cast<BoundConstantExpression>().value;
                if (!uv.IsNull() && uv.type().id() == LogicalTypeId::VARCHAR) {
                    const std::string u = StringUtil::Lower(StringValue::Get(uv)); const LogicalTypeId tid = fn.children[1]->return_type.id(); uint64_t d = 0ULL;
                    static const struct { const char *a, *b, *c; uint64_t ts, dt; } kU[] = {
                        {"second","seconds","s",1000000ULL,0ULL},{"minute","minutes","min",60000000ULL,0ULL},{"hour","hours","h",3600000000ULL,0ULL},
                        {"day","days","d",86400000000ULL,1ULL},{"week","weeks","",604800000000ULL,7ULL},{"month","months","",2419200000000ULL,28ULL},{"year","years","",31536000000000ULL,365ULL}};
                    for (size_t i = 0u; i < 7u; ++i) if (u == kU[i].a || u == kU[i].b || (kU[i].c[0] && u == kU[i].c)) { d = (tid == LogicalTypeId::DATE) ? kU[i].dt : ((tid == LogicalTypeId::TIMESTAMP || tid == LogicalTypeId::TIMESTAMP_TZ) ? kU[i].ts : 0ULL); break; }
                    if (d > 0ULL) { tdiv = std::max<uint64_t>(tdiv, d); e = fn.children[1].get(); continue; }
                }
            }
            break;
        }
        return e;
    };
    uint64_t max_zm = 0ULL, prod_up = 1ULL; bool all_up = true, up_ovf = false;
    for (size_t k = 0u; k < key_exprs.size(); ++k) {
        if (!key_exprs[k]) { all_up = false; continue; }
        uint64_t zm_k = 0ULL, up_k = 0ULL, ccap = 0ULL, tdiv = 0ULL;
        auto upd_u = [&](uint64_t u) { if (u > 0ULL) up_k = up_k ? std::min<uint64_t>(up_k, u) : u; };
        upd_u(InferStaticExprNdvUpper(key_exprs[k])); const Expression *ke = peel_wrap(key_exprs[k], ccap, tdiv);
        for (size_t p = 0u; p < proj_chain.size() && ke; ++p) {
            size_t slot = 0u; if (!ResolveExprColSlotAst(*ke, proj_chain[p]->output_bindings, proj_chain[p]->expressions.size(), slot)) break;
            const Expression *ne = proj_chain[p]->expressions[slot].get(); upd_u(InferStaticExprNdvUpper(ne)); ke = peel_wrap(ne, ccap, tdiv);
        }
        upd_u(ccap); upd_u(InferStaticExprNdvUpper(ke));
        if (tz && cur && ke && IsBareColOrBoundRef(*ke)) {
            const bool use_p = cur->table_function.projection_pushdown && !cur->projection_ids.empty();
            uint32_t cidx = std::numeric_limits<uint32_t>::max(); size_t slot = 0u;
            if (ResolveExprColSlotAst(*ke, cur->output_bindings, use_p ? cur->projection_ids.size() : cur->column_ids.size(), slot)) {
                const idx_t rel = use_p ? cur->projection_ids[slot] : static_cast<idx_t>(slot);
                if (rel < cur->column_ids.size() && !cur->column_ids[rel].IsVirtualColumn()) cidx = static_cast<uint32_t>(cur->column_ids[rel].GetPrimaryIndex());
            }
            if (cidx < tz->num_cols()) {
                uint64_t max_rg = 0ULL, sum_rg = 0ULL; bool all_mm = true; int64_t gmin = std::numeric_limits<int64_t>::max(), gmax = std::numeric_limits<int64_t>::min();
                for (uint32_t rg = 0u; rg < tz->rg_count(); ++rg) {
                    const auto &zm = tz->chunk(cidx, rg).zone_map; max_rg = std::max(max_rg, zm.distinct_count);
                    sum_rg = (sum_rg <= input_row_count - zm.distinct_count) ? (sum_rg + zm.distinct_count) : input_row_count;
                    if (zm.has_min_max != 0u && zm.is_floating == 0u && zm.is_unsigned == 0u) { gmin = std::min(gmin, zm.min_i64); gmax = std::max(gmax, zm.max_i64); } else all_mm = false;
                }
                if (max_rg > 0ULL) {
                    uint64_t ze = sum_rg;
                    if (has_filter && tz->total_rows() > 0ULL) ze = std::max<uint64_t>(64ULL, static_cast<uint64_t>(static_cast<double>(sum_rg) * std::min(1.0, static_cast<double>(input_row_count) / static_cast<double>(tz->total_rows()))));
                    else if (sum_rg > max_rg * 8ULL && est > max_rg) ze = std::max<uint64_t>(est, max_rg * 2ULL);
                    zm_k = std::min<uint64_t>(input_row_count, ze);
                }
                if (all_mm && gmin <= gmax) { const uint64_t sp = static_cast<uint64_t>(gmax) - static_cast<uint64_t>(gmin); if (tdiv > 0ULL) upd_u((sp / tdiv) + 3ULL); else if (sp < std::numeric_limits<uint64_t>::max() - 2ULL) upd_u(sp + 2ULL); }
            }
        } else if (cur && (cur->kind == ExecNodeKind::SEQ_SCAN || cur->kind == ExecNodeKind::DIRECT_STORAGE_SCAN) &&
                   cur->est_stats.populated && ke && IsBareColOrBoundRef(*ke)) {
            size_t slot = 0u;
            if (ResolveExprColSlotAst(*ke, cur->output_bindings, cur->est_stats.col_stats.size(), slot) &&
                slot < cur->est_stats.col_stats.size()) {
                const ColumnStatSummary &cs = cur->est_stats.col_stats[slot];
                if ((cs.ndv_trust == DataFeatureTrust::StorageMetadataExact ||
                     cs.ndv_trust == DataFeatureTrust::HardDomainBound) &&
                    cs.exact_ndv_upper_bound > 0ULL) {
                    uint64_t bound = cs.exact_ndv_upper_bound;
                    if (tdiv > 0ULL && cs.has_min_max && !cs.is_floating_min_max &&
                        !cs.is_unsigned_min_max && cs.max_i64 >= cs.min_i64) {
                        const uint64_t sp = static_cast<uint64_t>(cs.max_i64) - static_cast<uint64_t>(cs.min_i64);
                        const uint64_t q = sp / tdiv;
                        if (q <= std::numeric_limits<uint64_t>::max() - 3ULL) bound = std::min<uint64_t>(bound, q + 3ULL);
                    }
                    upd_u(bound);
                }
            }
        }
        max_zm = std::max(max_zm, zm_k);
        if (up_k == 0ULL) all_up = false; else if (!up_ovf) { if (prod_up > std::numeric_limits<uint64_t>::max() / up_k) up_ovf = true; else prod_up *= up_k; }
    }
    if (max_zm > 0ULL) est = std::max<uint64_t>(est, std::min<uint64_t>(input_row_count, max_zm));
    if (all_up && !up_ovf && prod_up > 0ULL && (est == 0ULL || prod_up < est)) est = std::min<uint64_t>(input_row_count, prod_up);
    return est;
}

// --- 4. TopN-Agg, Star-Join/Agg Shape & DAG Superset Synthesis ---
const Expression *PeelOrderCast(const Expression *expr, bool strict_exact_type) {
    while (expr) {
        if (expr->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
            const auto &fn = expr->Cast<BoundFunctionExpression>(); const std::string c = CanonicalFuncName(fn);
            if (fn.children.size() != 2u || !fn.children[0] || !fn.children[1] || fn.children[1]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT ||
                fn.children[1]->Cast<BoundConstantExpression>().value.IsNull() || c.compare(0u, 31u, "__internal_decompress_integral_") != 0) break;
            const std::string suf = c.substr(31u); const LogicalTypeId id = fn.children[0]->return_type.id();
            if ((suf != "smallint" && suf != "integer" && suf != "bigint" && suf != "hugeint" && suf != "usmallint" && suf != "uinteger" && suf != "ubigint" && suf != "uhugeint") ||
                (id != LogicalTypeId::UTINYINT && id != LogicalTypeId::USMALLINT && id != LogicalTypeId::UINTEGER && id != LogicalTypeId::UBIGINT)) break;
            expr = fn.children[0].get(); continue;
        }
        if (expr->GetExpressionClass() != ExpressionClass::BOUND_CAST) break;
        const auto &ce = expr->Cast<BoundCastExpression>(); if (ce.try_cast || !ce.child) break;
        const LogicalType &st = ce.child->return_type, &dt = ce.return_type;
        const bool same_ok = strict_exact_type ? (st == dt) : (st.id() == dt.id());
        if (!same_ok && (dt.id() == LogicalTypeId::UHUGEINT || !IsLosslessIntWidening(st, dt, true))) break;
        expr = ce.child.get();
    }
    return expr;
}
bool ValuesOrderEqual(const Value &a, const Value &b) {
    if (a.IsNull() != b.IsNull()) return false; if (a.IsNull()) return true;
    if (a.type().id() == LogicalTypeId::DOUBLE) { const double da = DoubleValue::Get(a), db = DoubleValue::Get(b); return (std::isnan(da) && std::isnan(db)) || (!std::isnan(da) && !std::isnan(db) && da == db); }
    if (a.type().id() == LogicalTypeId::FLOAT) { const float fa = FloatValue::Get(a), fb = FloatValue::Get(b); return (std::isnan(fa) && std::isnan(fb)) || (!std::isnan(fa) && !std::isnan(fb) && fa == fb); }
    return a == b;
}
uint64_t HashGroupKeyValue(const Value &v) {
    if (v.IsNull()) return 0x9E3779B97F4A7C15ULL; const LogicalTypeId tid = v.type().id();
    if (tid == LogicalTypeId::DOUBLE) { const double d = DoubleValue::Get(v); if (std::isnan(d)) return 0x7FF8000000000000ULL; if (d == 0.0) return 0ULL; uint64_t b = 0ULL; std::memcpy(&b, &d, 8u); return b; }
    if (tid == LogicalTypeId::FLOAT) { const float f = FloatValue::Get(v); if (std::isnan(f)) return 0x7FC00000ULL; if (f == 0.0f) return 0ULL; uint32_t b = 0u; std::memcpy(&b, &f, 4u); return b; }
    return (tid == LogicalTypeId::VARCHAR) ? static_cast<uint64_t>(std::hash<std::string>()(StringValue::Get(v))) : static_cast<uint64_t>(v.Hash());
}
bool IsSingleRowEvaluableAggFunction(const BoundAggregateExpression &agg, bool &is_cs, bool &can_ord) {
    is_cs = can_ord = false; if (agg.filter || (agg.order_bys && !agg.order_bys->orders.empty())) return false;
    const std::string c = CanonicalFuncName(agg);
    if (c == "count_star" || (c == "count" && agg.children.empty())) { if (agg.IsDistinct()) return false; is_cs = can_ord = true; return true; }
    if (c == "count") return !agg.children.empty();
    if (c == "sum" || c == "sum_no_overflow" || c == "avg") { if (agg.IsDistinct() || agg.children.empty()) return false; can_ord = true; return true; }
    if (c == "min" || c == "max") { if (agg.children.empty()) return false; can_ord = true; return true; }
    return false;
}
bool ResolveOrderExprToAggSlot(const Expression *expr, const std::vector<const ExecNode *> &up, const ExecNode *flt,
                               const std::vector<const ExecNode *> &lo, const ExecNode &agg_node, int cmode, size_t &slot_out) {
    auto peel = [&](const Expression *e) { return (cmode == 0) ? e : PeelOrderCast(e, cmode == 2); };
    const Expression *cur = peel(expr);
    for (size_t p = 0u; p < up.size(); ++p) { size_t s = 0u; if (!cur || !ResolveExprColSlotAst(*cur, up[p]->output_bindings, up[p]->expressions.size(), s)) return false; cur = peel(up[p]->expressions[s].get()); }
    bool tr = false; idx_t fs = 0;
    if (flt && !flt->projection_map.empty() && cur && cur->GetExpressionClass() == ExpressionClass::BOUND_REF) { const idx_t idx = cur->Cast<BoundReferenceExpression>().index; if (idx >= flt->projection_map.size()) return false; fs = flt->projection_map[idx]; tr = true; }
    for (size_t p = 0u; p < lo.size(); ++p) {
        size_t s = 0u;
        if (tr) { if (fs >= lo[p]->expressions.size()) return false; s = static_cast<size_t>(fs); tr = false; }
        else if (!cur || !ResolveExprColSlotAst(*cur, lo[p]->output_bindings, lo[p]->expressions.size(), s)) return false;
        cur = peel(lo[p]->expressions[s].get());
    }
    const size_t tot = agg_node.groups.size() + agg_node.expressions.size();
    if (tr) { if (fs >= tot) return false; slot_out = static_cast<size_t>(fs); return true; }
    return cur && ResolveExprColSlotAst(*cur, agg_node.output_bindings, tot, slot_out);
}
bool TryPrepareSingletonTieBreakPlan(const ExecNode &topn_node, const std::vector<const ExecNode *> &proj_chain,
                                     const ExecNode &agg_node, uint32_t order_agg_idx, std::vector<SingletonSecOrderTarget> &out) {
    out.clear(); const size_t nk = agg_node.groups.size(), na = agg_node.expressions.size();
    if (topn_node.orders.size() <= 1u || topn_node.orders.size() > TENZZA_SORT_MAX_KEYS || topn_node.orders[0].type != OrderType::DESCENDING || nk == 0u || order_agg_idx >= na) return false;
    std::vector<bool> cs(na, false), co(na, false);
    for (size_t a = 0u; a < na; ++a) {
        if (!agg_node.expressions[a] || agg_node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) return false;
        bool b1 = false, b2 = false; if (!IsSingleRowEvaluableAggFunction(agg_node.expressions[a]->Cast<BoundAggregateExpression>(), b1, b2)) return false;
        cs[a] = b1; co[a] = b2;
    }
    if (!cs[order_agg_idx] || agg_node.expressions[order_agg_idx]->return_type.id() != LogicalTypeId::BIGINT) return false;
    std::vector<const ExecNode *> el; out.reserve(topn_node.orders.size() - 1u);
    for (size_t oi = 1u; oi < topn_node.orders.size(); ++oi) {
        const ExecOrderSpec &ord = topn_node.orders[oi]; if (!ord.expression) return false;
        CheckNonBinaryCollationOrThrowAst(*ord.expression); size_t s = 0u;
        if (!ResolveOrderExprToAggSlot(ord.expression.get(), proj_chain, nullptr, el, agg_node, 2, s)) return false;
        SingletonSecOrderTarget t; t.order_type = ord.type; t.null_order = ord.null_order;
        if (s < nk) { t.is_group_key = true; t.index = s; } else { const size_t ai = s - nk; if (ai >= na || !co[ai]) return false; t.is_constant_one = cs[ai]; t.index = ai; }
        out.push_back(t);
    }
    return true;
}
bool CanDeferUpperProjsForTopN(const ExecNode &topn_node, const std::vector<const ExecNode *> &up, bool &has_throw_ord) {
    has_throw_ord = false; if (up.empty()) return true;
    std::vector<std::vector<uint8_t>> so(up.size()); for (size_t p = 0u; p < up.size(); ++p) so[p].assign(up[p]->expressions.size(), 0u);
    for (size_t k = 0u; k < topn_node.orders.size(); ++k) { if (!topn_node.orders[k].expression) return false; MarkUncondUpperProjRefs(*topn_node.orders[k].expression, *up[0], so[0]); }
    for (size_t p = 0u; p + 1u < up.size(); ++p) for (size_t i = 0u; i < up[p]->expressions.size(); ++i) if (so[p][i] != 0u && up[p]->expressions[i]) MarkUncondUpperProjRefs(*up[p]->expressions[i], *up[p + 1u], so[p + 1u]);
    for (size_t p = 0u; p < up.size(); ++p) for (size_t i = 0u; i < up[p]->expressions.size(); ++i) {
        if (!up[p]->expressions[i]) return false; const Expression &pe = *up[p]->expressions[i];
        if (pe.IsVolatile() || pe.HasSubquery() || ExprContainsErrorFunc(pe)) return false;
        if (!IsNonThrowingExpr(pe, NonThrowingProofMode::PAYLOAD_PRUNER)) { if (so[p][i] == 0u) return false; has_throw_ord = true; }
    }
    return true;
}
bool IsHavingStrictlySubsumedByCountStarMin(const ExecNode &agg_node, const std::vector<const ExecNode *> &lo,
                                            const vector<unique_ptr<Expression>> &fexprs, uint64_t min_cnt, uint32_t &cs_idx_out) {
    cs_idx_out = std::numeric_limits<uint32_t>::max(); std::vector<const Expression *> flat;
    for (size_t i = 0u; i < fexprs.size(); ++i) if (fexprs[i]) FlattenConjunctionAnd(*fexprs[i], flat);
    if (flat.empty()) return false;
    auto peel_wi = [](const Expression *e) {
        for (int d = 0; d < 4 && e && e->GetExpressionClass() == ExpressionClass::BOUND_CAST; ++d) {
            const auto &ce = e->Cast<BoundCastExpression>(); if (ce.try_cast || !ce.child) break;
            const LogicalTypeId s = ce.child->return_type.id(), dst = ce.return_type.id();
            if (!((s == LogicalTypeId::BIGINT && dst == LogicalTypeId::HUGEINT) || (s == LogicalTypeId::INTEGER && (dst == LogicalTypeId::BIGINT || dst == LogicalTypeId::HUGEINT)))) break;
            e = ce.child.get();
        }
        return e;
    };
    const size_t nk = agg_node.groups.size(); std::vector<const ExecNode *> eu; uint32_t midx = std::numeric_limits<uint32_t>::max(); uint64_t max_imp = 0ULL;
    for (size_t i = 0u; i < flat.size(); ++i) {
        const Expression *e = flat[i]; if (!e || e->GetExpressionClass() != ExpressionClass::BOUND_COMPARISON) return false;
        const auto &cmp = e->Cast<BoundComparisonExpression>(); if (!cmp.left || !cmp.right) return false;
        ExpressionType op = cmp.GetExpressionType(); const Expression *col_s = nullptr, *con_s = nullptr;
        if (cmp.right->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) { col_s = cmp.left.get(); con_s = cmp.right.get(); }
        else if (cmp.left->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) { col_s = cmp.right.get(); con_s = cmp.left.get(); op = FlipComparisonType(op); }
        else return false;
        if (op != ExpressionType::COMPARE_GREATERTHAN && op != ExpressionType::COMPARE_GREATERTHANOREQUALTO) return false;
        size_t s = 0u; if (!ResolveOrderExprToAggSlot(peel_wi(col_s), eu, nullptr, lo, agg_node, 0, s) || s < nk) return false;
        const uint32_t ai = static_cast<uint32_t>(s - nk);
        if (ai >= agg_node.expressions.size() || !agg_node.expressions[ai] || agg_node.expressions[ai]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) return false;
        const auto &agg = agg_node.expressions[ai]->Cast<BoundAggregateExpression>(); const std::string cn = CanonicalFuncName(agg);
        if (!((cn == "count_star" || (cn == "count" && agg.children.empty())) && !agg.IsDistinct() && !agg.filter)) return false;
        int64_t kv = 0LL;
        if (!expr_lower_detail::TryExtractConstInt64(*con_s, kv)) {
            const Value &v = con_s->Cast<BoundConstantExpression>().value; if (v.IsNull() || v.type().id() != LogicalTypeId::HUGEINT || !Hugeint::TryCast<int64_t>(HugeIntValue::Get(v), kv)) return false;
        }
        uint64_t imp = 1ULL;
        if (op == ExpressionType::COMPARE_GREATERTHAN) { if (kv == std::numeric_limits<int64_t>::max()) return false; imp = (kv <= 0LL) ? 1ULL : (static_cast<uint64_t>(kv) + 1ULL); }
        else imp = (kv <= 1LL) ? 1ULL : static_cast<uint64_t>(kv);
        max_imp = std::max(max_imp, imp); if (midx == std::numeric_limits<uint32_t>::max()) midx = ai; else if (midx != ai) return false;
    }
    if (midx == std::numeric_limits<uint32_t>::max() || (max_imp > 1ULL && max_imp != min_cnt)) return false;
    cs_idx_out = midx; return true;
}
bool TryUnwrapBijectiveCompressIntegral(const Expression &expr, const BoundColumnRefExpression *&ref_out, uint64_t &cap_out) {
    ref_out = nullptr; cap_out = 0ULL; if (expr.GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) return false;
    const auto &fn = expr.Cast<BoundFunctionExpression>();
    if (fn.children.size() != 2u || !fn.children[0] || !fn.children[1] || fn.children[0]->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF || fn.children[1]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) return false;
    const std::string ln = CanonicalFuncName(fn); uint64_t cap = 0ULL;
    if (ln == "__internal_compress_integral_utinyint" && fn.return_type.id() == LogicalTypeId::UTINYINT) cap = 257ULL;
    else if (ln == "__internal_compress_integral_usmallint" && fn.return_type.id() == LogicalTypeId::USMALLINT) cap = 65537ULL;
    else if (!((ln == "__internal_compress_integral_uinteger" && fn.return_type.id() == LogicalTypeId::UINTEGER) || (ln == "__internal_compress_integral_ubigint" && fn.return_type.id() == LogicalTypeId::UBIGINT))) return false;
    const auto &cr = fn.children[0]->Cast<BoundColumnRefExpression>(); const Value &mv = fn.children[1]->Cast<BoundConstantExpression>().value;
    if (cr.depth != 0 || !cr.return_type.IsIntegral() || mv.IsNull() || mv.type() != cr.return_type || GetTypeIdSize(fn.return_type.InternalType()) >= GetTypeIdSize(cr.return_type.InternalType())) return false;
    ref_out = &cr; cap_out = cap; return true;
}
uint64_t IntegralTypeDomainCap(const LogicalType &lt) {
    if (lt.id() == LogicalTypeId::BOOLEAN) return 3ULL;
    if (lt.id() == LogicalTypeId::TINYINT || lt.id() == LogicalTypeId::UTINYINT) return 257ULL;
    return (lt.id() == LogicalTypeId::SMALLINT || lt.id() == LogicalTypeId::USMALLINT) ? 65537ULL : 0ULL;
}
bool TryMapStarJoinStage(const ExecNode &node, TenzzaJoinKind &out_kind, bool &out_fixed, bool &out_bil) {
    out_kind = TENZZA_JOIN_INNER; out_fixed = out_bil = false;
    if (node.kind != ExecNodeKind::COMPARISON_JOIN || node.children.size() != 2u || !node.children[0] || !node.children[1] || node.join_conditions.empty() || node.join_conditions.size() > std::numeric_limits<uint32_t>::max() || node.join_predicate != nullptr) return false;
    switch (node.join_type) {
    case JoinType::INNER: out_kind = TENZZA_JOIN_INNER; break;
    case JoinType::SEMI: out_kind = TENZZA_JOIN_SEMI; out_fixed = true; break;
    case JoinType::RIGHT_SEMI: out_kind = TENZZA_JOIN_SEMI; out_fixed = out_bil = true; break;
    case JoinType::ANTI: out_kind = TENZZA_JOIN_ANTI; out_fixed = true; break;
    case JoinType::RIGHT_ANTI: out_kind = TENZZA_JOIN_ANTI; out_fixed = out_bil = true; break;
    case JoinType::LEFT: out_kind = TENZZA_JOIN_LEFT; out_fixed = true; break;
    case JoinType::RIGHT: out_kind = TENZZA_JOIN_LEFT; out_fixed = out_bil = true; break;
    case JoinType::MARK: out_kind = TENZZA_JOIN_MARK; out_fixed = true; break;
    default: return false;
    }
    for (size_t k = 0u; k < node.join_conditions.size(); ++k) {
        const ExecJoinCondSpec &c = node.join_conditions[k];
        if (!c.left || !c.right || (c.comparison != ExpressionType::COMPARE_EQUAL && c.comparison != ExpressionType::COMPARE_NOT_DISTINCT_FROM) || c.left->return_type != c.right->return_type || ExprContainsErrorFunc(*c.left) || ExprContainsErrorFunc(*c.right)) return false;
    }
    return true;
}
bool IsEligibleStarEquiJoin(const ExecNode &node) { TenzzaJoinKind jk = TENZZA_JOIN_INNER; bool f = false, b = false; return TryMapStarJoinStage(node, jk, f, b); }
bool IsLosslessWideningIntCastLocal(LogicalTypeId src, LogicalTypeId dst) {
    auto sr = [](LogicalTypeId t) -> int {
        return t == LogicalTypeId::TINYINT ? 1 : t == LogicalTypeId::SMALLINT ? 2 :
               t == LogicalTypeId::INTEGER ? 3 : t == LogicalTypeId::BIGINT ? 4 :
               t == LogicalTypeId::HUGEINT ? 5 : 0;
    };
    auto ur = [](LogicalTypeId t) -> int {
        return t == LogicalTypeId::UTINYINT ? 1 : t == LogicalTypeId::USMALLINT ? 2 :
               t == LogicalTypeId::UINTEGER ? 3 : t == LogicalTypeId::UBIGINT ? 4 :
               t == LogicalTypeId::UHUGEINT ? 5 : 0;
    };
    const int s = sr(src), u = ur(src);
    if (src == dst) return (s >= 1 && s <= 4) || (u >= 1 && u <= 3);
    return s > 0 ? (sr(dst) >= s) : (u >= 1 && u <= 3 && (ur(dst) >= u || sr(dst) > u));
}
const BoundColumnRefExpression *StarKeyInput(const Expression &key, bool allow_w) {
    const Expression *src = &key;
    if (allow_w && key.GetExpressionClass() == ExpressionClass::BOUND_CAST) {
        const auto &cast = key.Cast<BoundCastExpression>(); const LogicalTypeId dst = key.return_type.id();
        if (cast.try_cast || !cast.child || dst == LogicalTypeId::HUGEINT || dst == LogicalTypeId::UHUGEINT || !IsLosslessWideningIntCastLocal(cast.child->return_type.id(), dst)) return nullptr;
        src = cast.child.get();
    }
    if (src->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) return nullptr;
    const auto &ref = src->Cast<BoundColumnRefExpression>(); return ref.depth == 0 ? &ref : nullptr;
}
bool CanLowerStarAggExpr(const Expression &expr, ExprLoweringSite site) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) return true;
    ExprLoweringOptions o; o.site = site; const LoweredExprProgram chk = ExprProgramLowerer::LowerExpression(expr, o);
    return chk.ok && !chk.uses_int128 && chk.string_ops.empty() && chk.program.output_dtype != TENZZA_DTYPE_I128 && chk.program.max_live_regs <= 16u;
}
bool LowerExprToCombinedMultiTableProg(const Expression &expr, const std::unordered_map<uint64_t, uint32_t> &cmap, uint32_t tot_cols, ExprLoweringSite site, LoweredExprProgram &out) {
    if (tot_cols > 255u) return false;
    ExprLoweringOptions o; o.site = site; out = ExprProgramLowerer::LowerExpression(expr, o);
    if (!out.ok || out.uses_int128 || !out.string_ops.empty() || out.program.collation_is_non_binary != 0u || out.program.output_dtype == TENZZA_DTYPE_I128 || out.program.max_live_regs > 16u || out.program.num_instructions == 0u || out.program.num_instructions > TENZZA_EXPR_MAX_INSTRUCTIONS) return false;
    std::vector<uint8_t> remap(out.inputs.size(), 0u);
    for (size_t i = 0u; i < out.inputs.size(); ++i) {
        if (out.inputs[i].is_bound_ref) return false;
        auto it = cmap.find(PackBindingKey(out.inputs[i].binding)); if (it == cmap.end() || it->second > 255u) return false;
        remap[i] = static_cast<uint8_t>(it->second);
    }
    for (uint16_t pc = 0u; pc < out.program.num_instructions; ++pc) {
        TenzzaExprInstr &ins = out.program.instructions[pc]; if (ins.result_type == TENZZA_DTYPE_I128) return false;
        if (ins.opcode == TENZZA_EOP_COLUMN) { if (ins.src0_reg >= remap.size()) return false; ins.src0_reg = remap[ins.src0_reg]; }
    }
    out.program.num_inputs = static_cast<uint8_t>(tot_cols); return true;
}
bool WalkStarJoinChain(ClientContext &client, const ExecNode &agg_node, std::vector<const ExecNode *> &pprojs,
                       std::vector<const ExecNode *> &pprojs_bf, const ExecNode *&pjf, std::vector<StarJoinStageInfo> &stages_out, const ExecNode *&probe_out) {
    pprojs.clear(); pprojs_bf.clear(); pjf = nullptr; stages_out.clear(); probe_out = nullptr; size_t nt = 0u; const ExecNode *cur = agg_node.children[0].get();
    while (cur && cur->kind == ExecNodeKind::PROJECTION && pprojs.size() < 16u && cur->children.size() == 1u && cur->children[0]) {
        const bool tr = IsTrivialProjNodeAst(*cur); if (!tr && nt >= 2u) break;
        for (size_t i = 0u; i < cur->expressions.size(); ++i) if (!cur->expressions[i] || ExprContainsErrorFunc(*cur->expressions[i])) return false;
        if (!tr) ++nt; pprojs.push_back(cur); cur = cur->children[0].get();
    }
    if (cur && cur->kind == ExecNodeKind::FILTER && cur->children.size() == 1u && cur->children[0] && !cur->has_qualify_topk && !cur->expressions.empty()) {
        if (!ValidatePeelNodeExprs(*cur)) return false;
        pjf = cur; cur = cur->children[0].get();
        while (cur && cur->kind == ExecNodeKind::PROJECTION && pprojs_bf.size() < 16u && cur->children.size() == 1u && cur->children[0] && IsTrivialProjNodeAst(*cur)) { pprojs_bf.push_back(cur); pprojs.push_back(cur); cur = cur->children[0].get(); }
    }
    if (!cur || !IsEligibleStarEquiJoin(*cur) || (pjf && cur->join_type != JoinType::INNER)) return false;
    std::vector<StarJoinStageInfo> td; const ExecNode *jc = cur;
    while (jc && td.size() < TENZZA_JOIN_MAX_CHAIN_DEPTH) {
        TenzzaJoinKind jk = TENZZA_JOIN_INNER; bool fx = false, fb = false; if (!TryMapStarJoinStage(*jc, jk, fx, fb)) break;
        const ExecNode *c0 = jc->children[0].get(), *c1 = jc->children[1].get(); StarJoinStageInfo st; st.join_node = jc; st.join_kind = jk;
        if (fx) {
            st.build_is_left = fb; st.build_node = fb ? c0 : c1; const ExecNode *np = fb ? c1 : c0; td.push_back(st);
            if (td.size() < TENZZA_JOIN_MAX_CHAIN_DEPTH && IsEligibleStarEquiJoin(*np)) jc = np; else { probe_out = np; break; }
        } else {
            const bool j0 = IsEligibleStarEquiJoin(*c0), j1 = IsEligibleStarEquiJoin(*c1);
            bool desc = (j0 != j1 && td.size() + 1u <= TENZZA_JOIN_MAX_CHAIN_DEPTH);
            if (desc) {
                const ExecNode *nj = j1 ? c0 : c1, *sj = j1 ? c1 : c0; std::shared_ptr<TzdbTableHandle> tzn; bool unf = false;
                const bool h = AnalyzeSimpleTzdbChain(client, *nj, tzn, unf);
                const uint64_t en = unf ? tzn->total_rows() : (nj->has_estimated_cardinality ? nj->estimated_cardinality : (h ? tzn->total_rows() : 0ULL));
                const uint64_t es = sj->has_estimated_cardinality ? sj->estimated_cardinality : 0ULL;
                if (en > 0ULL && es > 0ULL && (en / 2ULL) > es) desc = false;
            }
            if (desc) { st.build_is_left = j1; st.build_node = j1 ? c0 : c1; td.push_back(st); jc = j1 ? c1 : c0; }
            else {
                std::shared_ptr<TzdbTableHandle> t0, t1; bool u0 = false, u1 = false;
                const bool h0 = AnalyzeSimpleTzdbChain(client, *c0, t0, u0), h1 = AnalyzeSimpleTzdbChain(client, *c1, t1, u1);
                bool bil = (h1 && !h0) || (h0 && h1 && t1->total_rows() > t0->total_rows());
                if (!h0 && !h1) { const uint64_t e0 = c0->has_estimated_cardinality ? c0->estimated_cardinality : 0ULL, e1 = c1->has_estimated_cardinality ? c1->estimated_cardinality : 0ULL; if (e1 > e0 && e1 > 0ULL) bil = true; }
                st.build_is_left = bil; st.build_node = bil ? c0 : c1; td.push_back(st); probe_out = bil ? c1 : c0; break;
            }
        }
    }
    if (!probe_out || td.empty()) return false;
    stages_out.assign(td.rbegin(), td.rend()); const uint32_t S = static_cast<uint32_t>(stages_out.size());
    for (uint32_t s = 0u; s < S; ++s) {
        const ExecNode &jn = *stages_out[s].join_node;
        for (size_t k = 0u; k < jn.join_conditions.size(); ++k) if (!StarKeyInput(*jn.join_conditions[k].left, S == 1u) || !StarKeyInput(*jn.join_conditions[k].right, S == 1u)) return false;
    }
    return true;
}
bool ParseStarAggItems(const ExecNode &agg_node, const std::vector<const ExecNode *> &pprojs, std::vector<StarAggItemInfo> &out) {
    out.clear(); out.reserve(agg_node.expressions.size());
    for (size_t a = 0u; a < agg_node.expressions.size(); ++a) {
        if (!agg_node.expressions[a] || agg_node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) return false;
        const auto &ba = agg_node.expressions[a]->Cast<BoundAggregateExpression>(); CheckNonBinaryCollationOrThrowAst(ba);
        if (ba.IsDistinct() || ba.filter || (ba.order_bys && !ba.order_bys->orders.empty())) return false;
        const std::string ln = CanonicalFuncName(ba); StarAggItemInfo it; it.return_type = ba.return_type;
        if (ln == "count_star" || (ln == "count" && ba.children.empty())) { it.agg_op = TENZZA_AGG_OP_COUNT_STAR; it.kernel_out_dtype = TENZZA_DTYPE_I64; }
        else if (ln == "count" && ba.children.size() == 1u) { it.agg_op = TENZZA_AGG_OP_COUNT; it.kernel_out_dtype = TENZZA_DTYPE_I64; it.has_value_expr = true; }
        else if ((ln == "sum" || ln == "sum_no_overflow") && ba.children.size() == 1u) { it.has_value_expr = true; const bool fp = (ba.return_type.id() == LogicalTypeId::DOUBLE || ba.return_type.id() == LogicalTypeId::FLOAT); it.agg_op = fp ? TENZZA_AGG_OP_SUM_F64 : TENZZA_AGG_OP_SUM_I128; it.kernel_out_dtype = fp ? TENZZA_DTYPE_F64 : TENZZA_DTYPE_I128; }
        else if (ln == "avg" && ba.children.size() == 1u) { it.agg_op = TENZZA_AGG_OP_AVG; it.kernel_out_dtype = TENZZA_DTYPE_F64; it.has_value_expr = true; }
        else if ((ln == "min" || ln == "max") && ba.children.size() == 1u) { it.agg_op = (ln == "min") ? TENZZA_AGG_OP_MIN : TENZZA_AGG_OP_MAX; it.has_value_expr = true; if (!TryMapLogicalTypeToBridgeDType(ba.return_type, it.kernel_out_dtype)) return false; }
        else return false;
        if (it.has_value_expr) {
            if (!ba.children[0] || ExprContainsErrorFunc(*ba.children[0])) return false;
            unique_ptr<Expression> vcp = ba.children[0]->Copy();
            for (size_t p = 0u; p < pprojs.size(); ++p) if (!InlineSingleProjLayer(vcp, *pprojs[p])) return false;
            TenzzaDType in_dt = TENZZA_DTYPE_I64; if (!TryMapLogicalTypeToBridgeDType(vcp->return_type, in_dt)) return false;
            if (it.agg_op == TENZZA_AGG_OP_SUM_I128 && (in_dt == TENZZA_DTYPE_I128 || in_dt == TENZZA_DTYPE_VARCHAR || in_dt == TENZZA_DTYPE_F32 || in_dt == TENZZA_DTYPE_F64)) return false;
            if (it.agg_op >= TENZZA_AGG_OP_SUM_F64 && (in_dt == TENZZA_DTYPE_VARCHAR || in_dt == TENZZA_DTYPE_I128)) return false;
            if (vcp->return_type.id() == LogicalTypeId::DECIMAL) { const uint8_t ds = DecimalType::GetScale(vcp->return_type); if (it.agg_op == TENZZA_AGG_OP_AVG && ds > 0u) it.decimal_post_scale = ds; else if (it.agg_op == TENZZA_AGG_OP_SUM_F64 && ds > 0u) return false; }
            if (((it.agg_op == TENZZA_AGG_OP_MIN || it.agg_op == TENZZA_AGG_OP_MAX) && it.kernel_out_dtype != in_dt) || !CanLowerStarAggExpr(*vcp, ExprLoweringSite::AGG_INPUT)) return false;
            it.value_expr = std::move(vcp);
        }
        out.push_back(std::move(it));
    }
    return true;
}
bool BuildSynthesizedBaseScanSuperset(const ExecNode &tpl, const std::vector<AggSlotSource> &srcs, uint64_t max_c, bool has_c, ExecNode &out) {
    BaseScanInputLineage tpl_lin; if (!ExtractBaseScanInputLineage(tpl, tpl_lin) || !tpl_lin.scan || !tpl_lin.scan->bind_data) return false;
    const ExecNode &ts = *tpl_lin.scan; std::unordered_map<const ExecNode *, BaseScanInputLineage> olins;
    for (size_t u = 0u; u < srcs.size(); ++u) {
        const ExecNode *ow = srcs[u].owner; if (!ow) return false;
        if (ow != &tpl && !olins.count(ow)) { BaseScanInputLineage lin; if (!ExtractBaseScanInputLineage(*ow, lin) || !lin.scan) return false; olins[ow] = std::move(lin); }
    }
    std::vector<unique_ptr<Expression>> ig, ia; std::vector<ExecExtendedAggSpec> exts;
    for (size_t g = 0u; g < tpl.groups.size(); ++g) { if (!tpl.groups[g]) return false; unique_ptr<Expression> cp = tpl.groups[g]->Copy(); if (!InlineSlotExprsCache(cp, tpl_lin.bind_to_slot, tpl_lin.slot_exprs)) return false; ig.push_back(std::move(cp)); }
    for (size_t u = 0u; u < srcs.size(); ++u) {
        const ExecNode *ow = srcs[u].owner; const size_t ai = srcs[u].agg_idx; if (ai >= ow->expressions.size() || !ow->expressions[ai] || ai >= ow->extended_agg_specs.size()) return false;
        const BaseScanInputLineage &lin = (ow == &tpl) ? tpl_lin : olins[ow]; unique_ptr<Expression> cp = ow->expressions[ai]->Copy();
        if (!InlineSlotExprsCache(cp, lin.bind_to_slot, lin.slot_exprs)) return false; ia.push_back(std::move(cp)); exts.push_back(ow->extended_agg_specs[ai]);
    }
    std::set<idx_t> pset;
    if (ts.table_filters) for (auto it = ts.table_filters->filters.begin(); it != ts.table_filters->filters.end(); ++it) {
        if (it->first >= ts.column_ids.size()) return false; const ColumnIndex &ci = ts.column_ids[it->first]; if (ci.IsVirtualColumn() || !ci.GetChildIndexes().empty()) return false; pset.insert(ci.GetPrimaryIndex());
    }
    for (size_t i = 0u; i < tpl_lin.inlined_scan_exprs.size(); ++i) CollectPhysRefsFromExpr(*tpl_lin.inlined_scan_exprs[i], pset);
    for (size_t i = 0u; i < tpl_lin.inlined_filter_exprs.size(); ++i) CollectPhysRefsFromExpr(*tpl_lin.inlined_filter_exprs[i], pset);
    for (size_t g = 0u; g < ig.size(); ++g) CollectPhysRefsFromExpr(*ig[g], pset);
    for (size_t u = 0u; u < ia.size(); ++u) CollectPhysRefsFromExpr(*ia[u], pset);
    if (pset.empty()) for (size_t i = 0u; i < ts.column_ids.size(); ++i) { const ColumnIndex &ci = ts.column_ids[i]; if (!ci.IsVirtualColumn() && !ci.IsRowIdColumn() && !ci.IsEmptyColumn() && ci.GetPrimaryIndex() < ts.scan_returned_types.size()) { pset.insert(ci.GetPrimaryIndex()); break; } }
    if (pset.empty()) return false;
    shared_ptr<ExecNode> sup = make_shared_ptr<ExecNode>();
    sup->kind = ExecNodeKind::SEQ_SCAN; sup->original_type = LogicalOperatorType::LOGICAL_GET; sup->table_index = ts.table_index; sup->table_function = ts.table_function; sup->table_function.filter_prune = false;
    try { sup->bind_data = ts.bind_data->Copy(); } catch (...) { return false; }
    sup->scan_returned_types = ts.scan_returned_types; sup->has_estimated_cardinality = ts.has_estimated_cardinality; sup->estimated_cardinality = ts.estimated_cardinality;
    std::unordered_map<idx_t, idx_t> p2s; idx_t ns = 0;
    for (auto it = pset.begin(); it != pset.end(); ++it) {
        if (*it >= ts.scan_returned_types.size()) return false;
        p2s[*it] = ns; sup->column_ids.push_back(ColumnIndex(*it)); sup->output_bindings.push_back(ColumnBinding(sup->table_index, ns)); sup->output_types.push_back(ts.scan_returned_types[*it]); ++ns;
    }
    if (ts.table_filters && !ts.table_filters->filters.empty()) {
        unique_ptr<TableFilterSet> rem = make_uniq<TableFilterSet>();
        for (auto it = ts.table_filters->filters.begin(); it != ts.table_filters->filters.end(); ++it) { if (!it->second) continue; auto sit = p2s.find(ts.column_ids[it->first].GetPrimaryIndex()); if (sit == p2s.end()) return false; rem->filters[sit->second] = it->second->Copy(); }
        sup->table_filters = std::move(rem);
    }
    for (size_t i = 0u; i < tpl_lin.inlined_scan_exprs.size(); ++i) { unique_ptr<Expression> cp = tpl_lin.inlined_scan_exprs[i]->Copy(); if (!RewritePhysRefToBoundColRef(cp, sup->table_index, p2s, true)) return false; sup->expressions.push_back(std::move(cp)); }
    shared_ptr<ExecNode> agg_in = sup;
    if (!tpl_lin.inlined_filter_exprs.empty()) {
        shared_ptr<ExecNode> flt = make_shared_ptr<ExecNode>(); flt->kind = ExecNodeKind::FILTER; flt->original_type = LogicalOperatorType::LOGICAL_FILTER;
        flt->output_bindings = sup->output_bindings; flt->output_types = sup->output_types; flt->has_estimated_cardinality = tpl.children[0]->has_estimated_cardinality; flt->estimated_cardinality = tpl.children[0]->estimated_cardinality;
        for (size_t i = 0u; i < tpl_lin.inlined_filter_exprs.size(); ++i) { unique_ptr<Expression> cp = tpl_lin.inlined_filter_exprs[i]->Copy(); if (!RewritePhysRefToBoundColRef(cp, sup->table_index, p2s, false)) return false; flt->expressions.push_back(std::move(cp)); }
        flt->children.push_back(sup); agg_in = flt;
    }
    InitSupersetAggSkeleton(tpl, max_c, has_c, ig.size(), agg_in, out);
    for (size_t g = 0u; g < ig.size(); ++g) { if (!RewritePhysRefToBoundColRef(ig[g], sup->table_index, p2s, false)) return false; out.output_bindings.push_back(ColumnBinding(out.group_index, static_cast<idx_t>(g))); out.output_types.push_back(ig[g]->return_type); out.groups.push_back(std::move(ig[g])); }
    for (size_t u = 0u; u < ia.size(); ++u) { if (!RewritePhysRefToBoundColRef(ia[u], sup->table_index, p2s, false)) return false; if (exts[u].is_extended_op) out.has_extended_aggs = true; out.output_bindings.push_back(ColumnBinding(out.aggregate_index, static_cast<idx_t>(u))); out.output_types.push_back(ia[u]->return_type); out.expressions.push_back(std::move(ia[u])); out.extended_agg_specs.push_back(exts[u]); }
    return true;
}
bool BuildSynthesizedChildSharedSuperset(const ExecNode &tpl, const std::vector<AggSlotSource> &srcs, uint64_t max_c, bool has_c, ExecNode &out) {
    if (tpl.children.size() != 1u || !tpl.children[0]) return false; const ExecNode &tc = *tpl.children[0];
    InitSupersetAggSkeleton(tpl, max_c, has_c, tpl.groups.size(), tpl.children[0], out);
    for (size_t g = 0u; g < tpl.groups.size(); ++g) { if (!tpl.groups[g]) return false; out.output_bindings.push_back(ColumnBinding(out.group_index, static_cast<idx_t>(g))); out.output_types.push_back(tpl.groups[g]->return_type); out.groups.push_back(tpl.groups[g]->Copy()); }
    for (size_t u = 0u; u < srcs.size(); ++u) {
        const ExecNode *ow = srcs[u].owner; const size_t ai = srcs[u].agg_idx;
        if (!ow || ow->children.size() != 1u || !ow->children[0] || ai >= ow->expressions.size() || !ow->expressions[ai] || ai >= ow->extended_agg_specs.size()) return false;
        unique_ptr<Expression> cp = ow->expressions[ai]->Copy();
        if (ow != &tpl) {
            const vector<ColumnBinding> &ocb = ow->children[0]->output_bindings; if (ocb.size() != tc.output_bindings.size()) return false;
            std::unordered_map<uint64_t, uint32_t> obm; for (size_t i = 0u; i < ocb.size(); ++i) obm[PackBindingKey(ocb[i])] = static_cast<uint32_t>(i);
            const bool ok = RewriteExprTree(cp, 0, 128, false, [&](unique_ptr<Expression> &e, bool &handled) -> bool {
                if (e->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) return true;
                auto &cr = e->Cast<BoundColumnRefExpression>(); if (cr.depth != 0) return false;
                auto it = obm.find(PackBindingKey(cr.binding)); if (it == obm.end() || it->second >= tc.output_bindings.size()) return false;
                cr.binding = tc.output_bindings[it->second]; handled = true; return true;
            });
            if (!ok) return false;
        }
        if (ow->extended_agg_specs[ai].is_extended_op) out.has_extended_aggs = true;
        out.output_bindings.push_back(ColumnBinding(out.aggregate_index, static_cast<idx_t>(u))); out.output_types.push_back(cp->return_type); out.expressions.push_back(std::move(cp)); out.extended_agg_specs.push_back(ow->extended_agg_specs[ai]);
    }
    return true;
}

} // namespace ast_analysis
} // namespace tenzza
} // namespace duckdb
