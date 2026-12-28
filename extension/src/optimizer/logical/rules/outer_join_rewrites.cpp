// SPDX-License-Identifier: Apache-2.0
// Universal Relational-Algebra Logical Optimizer Rules:
//   Rule 8: LeftJoinIsNullToAnti
//     FILTER(b_eq_key IS NULL [AND a_only_preds...]) over LEFT OUTER JOIN(A, B)
//     -> ANTI JOIN(A, B) (preserving any remaining A-only conjuncts) whenever
//     `b_eq_key` participates in a COMPARE_EQUAL (`=`, never IS NOT DISTINCT FROM)
//     condition of the LEFT JOIN and zero B bindings are referenced above the FILTER.
//   Rule 9: PushJoinBelowOuterJoin
//     Preserved-side INNER / SEMI / ANTI join pushdown below LEFT / RIGHT / SEMI / ANTI:
//       (A ⟕_p B) ⋈_q C  ===  (A ⋈_q C) ⟕_p B
//       (A ▷_p B) ⋈_q C  ===  (A ⋈_q C) ▷_p B
//       (A ⋉_p B) ⋈_q C  ===  (A ⋈_q C) ⋉_p B
//     whenever `q` references ONLY columns of the preserved side A and C (zero B refs),
//     cardinality/selectivity guards prevent many-to-many expansion, and ColumnBinding /
//     projection_map invariants are preserved exactly.
// 100% universal relational algebra; zero table/column/query hardcoding. Strict -std=c++11.
#include "optimizer/logical/logical_pass_manager.hpp"

#include "plan/func_alias_canonical.hpp"

#include "duckdb/common/constants.hpp"
#include "duckdb/common/enums/expression_type.hpp"
#include "duckdb/common/enums/join_type.hpp"
#include "duckdb/common/types.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/planner/logical_operator.hpp"
#include "duckdb/planner/logical_operator_visitor.hpp"
#include "duckdb/planner/operator/logical_aggregate.hpp"
#include "duckdb/planner/operator/logical_any_join.hpp"
#include "duckdb/planner/operator/logical_comparison_join.hpp"
#include "duckdb/planner/operator/logical_filter.hpp"
#include "duckdb/planner/operator/logical_get.hpp"
#include "duckdb/planner/operator/logical_order.hpp"
#include "duckdb/planner/operator/logical_projection.hpp"
#include "duckdb/planner/table_filter.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace duckdb {
namespace tenzza {

namespace {

static const int kMaxWalkDepth = 128;

uint64_t PackBindingOj(const ColumnBinding &b) {
    return (static_cast<uint64_t>(b.table_index) << 32) |
           (static_cast<uint64_t>(b.column_index) & 0xFFFFFFFFULL);
}

bool ExprHasUnsafeRefOj(const Expression &expr) {
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_REF || cls == ExpressionClass::BOUND_SUBQUERY) {
        return true;
    }
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        return expr.Cast<BoundColumnRefExpression>().depth != 0;
    }
    bool bad = false;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (!bad && ExprHasUnsafeRefOj(child)) {
            bad = true;
        }
    });
    return bad;
}

bool OperatorHasUnsafeRefsOj(LogicalOperator &op) {
    if (op.type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN) {
        return true;
    }
    bool bad = false;
    LogicalOperatorVisitor::EnumerateExpressions(op, [&](unique_ptr<Expression> *expr_ptr) {
        if (!bad && expr_ptr != nullptr && *expr_ptr && ExprHasUnsafeRefOj(**expr_ptr)) {
            bad = true;
        }
    });
    return bad;
}

bool SubtreeHasUnsafeRefsOj(LogicalOperator &op, int depth) {
    if (depth > kMaxWalkDepth) {
        return true;
    }
    if (OperatorHasUnsafeRefsOj(op)) {
        return true;
    }
    for (size_t i = 0u; i < op.children.size(); ++i) {
        if (!op.children[i] || SubtreeHasUnsafeRefsOj(*op.children[i], depth + 1)) {
            return true;
        }
    }
    return false;
}

void CollectExprBindingsOj(const Expression &expr,
                           std::unordered_set<uint64_t> &bindings_out,
                           bool &unsafe_out) {
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_REF || cls == ExpressionClass::BOUND_SUBQUERY) {
        unsafe_out = true;
        return;
    }
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr.Cast<BoundColumnRefExpression>();
        if (cr.depth != 0) {
            unsafe_out = true;
            return;
        }
        bindings_out.insert(PackBindingOj(cr.binding));
        return;
    }
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (!unsafe_out) {
            CollectExprBindingsOj(child, bindings_out, unsafe_out);
        }
    });
}

bool CollectUniqueBindingsSet(LogicalOperator &op,
                              vector<ColumnBinding> &vec_out,
                              std::unordered_set<uint64_t> &set_out) {
    vec_out = op.GetColumnBindings();
    set_out.clear();
    set_out.reserve(vec_out.size());
    for (size_t i = 0u; i < vec_out.size(); ++i) {
        if (!set_out.insert(PackBindingOj(vec_out[i])).second) {
            return false;
        }
    }
    return true;
}

bool SetsAreDisjoint(const std::unordered_set<uint64_t> &a,
                     const std::unordered_set<uint64_t> &b) {
    for (std::unordered_set<uint64_t>::const_iterator it = a.begin(); it != a.end(); ++it) {
        if (b.find(*it) != b.end()) {
            return false;
        }
    }
    return true;
}

bool SetIsSubsetOf(const std::unordered_set<uint64_t> &sub,
                   const std::unordered_set<uint64_t> &sup) {
    for (std::unordered_set<uint64_t>::const_iterator it = sub.begin(); it != sub.end(); ++it) {
        if (sup.find(*it) == sup.end()) {
            return false;
        }
    }
    return true;
}

bool SetIsSubsetOfUnion(const std::unordered_set<uint64_t> &sub,
                        const std::unordered_set<uint64_t> &u1,
                        const std::unordered_set<uint64_t> &u2) {
    for (std::unordered_set<uint64_t>::const_iterator it = sub.begin(); it != sub.end(); ++it) {
        if (u1.find(*it) == u1.end() && u2.find(*it) == u2.end()) {
            return false;
        }
    }
    return true;
}

// Unwraps zero or more scalar BoundCastExpressions to a depth-0 BoundColumnRefExpression.
// In SQL, casting scalar NULL to any scalar type ALWAYS produces NULL (whether strict or
// TRY_CAST), so `a_key = CAST(b_col AS T)` evaluating to TRUE guarantees `b_col IS NOT NULL`.
bool TryUnwrapScalarCastToColRef(const Expression &expr, ColumnBinding &binding_out) {
    const Expression *cur = &expr;
    for (int hop = 0; hop < 16; ++hop) {
        const ExpressionClass cls = cur->GetExpressionClass();
        if (cls == ExpressionClass::BOUND_COLUMN_REF) {
            const BoundColumnRefExpression &cr = cur->Cast<BoundColumnRefExpression>();
            if (cr.depth != 0) {
                return false;
            }
            binding_out = cr.binding;
            return true;
        }
        if (cls == ExpressionClass::BOUND_CAST) {
            const BoundCastExpression &cast = cur->Cast<BoundCastExpression>();
            if (!cast.child || cast.return_type.IsNested() ||
                cast.child->return_type.IsNested()) {
                return false;
            }
            cur = cast.child.get();
            continue;
        }
        return false;
    }
    return false;
}

bool TryMatchIsNullColRef(const Expression &expr, ColumnBinding &binding_out) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_OPERATOR ||
        expr.GetExpressionType() != ExpressionType::OPERATOR_IS_NULL) {
        return false;
    }
    const BoundOperatorExpression &op = expr.Cast<BoundOperatorExpression>();
    if (op.children.size() != 1u || !op.children[0] ||
        op.children[0]->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
        return false;
    }
    const BoundColumnRefExpression &cr = op.children[0]->Cast<BoundColumnRefExpression>();
    if (cr.depth != 0) {
        return false;
    }
    binding_out = cr.binding;
    return true;
}

void FlattenAndConjunctsReadOnly(const Expression &expr,
                                 std::vector<const Expression *> &conjuncts_out) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_CONJUNCTION &&
        expr.GetExpressionType() == ExpressionType::CONJUNCTION_AND) {
        const BoundConjunctionExpression &conj = expr.Cast<BoundConjunctionExpression>();
        for (size_t i = 0u; i < conj.children.size(); ++i) {
            if (conj.children[i]) {
                FlattenAndConjunctsReadOnly(*conj.children[i], conjuncts_out);
            }
        }
        return;
    }
    conjuncts_out.push_back(&expr);
}

void CollectReferencedBindingsOutside(
    LogicalOperator &op,
    const LogicalOperator *skip_subtree,
    const LogicalOperator *filter_node,
    const std::unordered_set<const Expression *> *skip_filter_conjuncts,
    std::unordered_set<uint64_t> &refs_out,
    bool &unsafe_out,
    int depth) {
    if (unsafe_out || &op == skip_subtree) {
        return;
    }
    if (depth > kMaxWalkDepth) {
        unsafe_out = true;
        return;
    }
    if (op.type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN) {
        unsafe_out = true;
        return;
    }
    if (&op == filter_node && skip_filter_conjuncts != nullptr) {
        for (size_t i = 0u; i < op.expressions.size(); ++i) {
            if (!op.expressions[i]) {
                continue;
            }
            std::vector<const Expression *> flat;
            FlattenAndConjunctsReadOnly(*op.expressions[i], flat);
            for (size_t j = 0u; j < flat.size(); ++j) {
                if (skip_filter_conjuncts->find(flat[j]) == skip_filter_conjuncts->end()) {
                    CollectExprBindingsOj(*flat[j], refs_out, unsafe_out);
                }
            }
        }
    } else {
        LogicalOperatorVisitor::EnumerateExpressions(op, [&](unique_ptr<Expression> *expr_ptr) {
            if (!unsafe_out && expr_ptr != nullptr && *expr_ptr) {
                CollectExprBindingsOj(**expr_ptr, refs_out, unsafe_out);
            }
        });
    }
    if (unsafe_out) {
        return;
    }
    for (size_t c = 0u; c < op.children.size(); ++c) {
        if (!op.children[c]) {
            unsafe_out = true;
            return;
        }
        CollectReferencedBindingsOutside(*op.children[c], skip_subtree, filter_node,
                                         skip_filter_conjuncts, refs_out, unsafe_out, depth + 1);
    }
}

void RemapBindingsInExprOj(Expression &expr,
                           const std::unordered_map<uint64_t, ColumnBinding> &repl_map) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        BoundColumnRefExpression &cr = expr.Cast<BoundColumnRefExpression>();
        if (cr.depth == 0) {
            std::unordered_map<uint64_t, ColumnBinding>::const_iterator it =
                repl_map.find(PackBindingOj(cr.binding));
            if (it != repl_map.end()) {
                cr.binding = it->second;
            }
        }
        return;
    }
    ExpressionIterator::EnumerateChildren(expr, [&](Expression &child) {
        RemapBindingsInExprOj(child, repl_map);
    });
}

void RemapBindingsInSubtreeOj(LogicalOperator &op,
                              const std::unordered_map<uint64_t, ColumnBinding> &repl_map,
                              int depth) {
    if (depth > kMaxWalkDepth) {
        return;
    }
    LogicalOperatorVisitor::EnumerateExpressions(op, [&](unique_ptr<Expression> *expr_ptr) {
        if (expr_ptr != nullptr && *expr_ptr) {
            RemapBindingsInExprOj(**expr_ptr, repl_map);
        }
    });
    for (size_t c = 0u; c < op.children.size(); ++c) {
        if (op.children[c]) {
            RemapBindingsInSubtreeOj(*op.children[c], repl_map, depth + 1);
        }
    }
}

uint64_t EstimateLogicalCardOj(ClientContext &context, LogicalOperator &op) {
    if (op.has_estimated_cardinality) {
        return static_cast<uint64_t>(op.estimated_cardinality);
    }
    return static_cast<uint64_t>(op.EstimateCardinality(context));
}

bool SubtreeHasSelectivityFilter(const LogicalOperator &op, int depth) {
    if (depth > 32) {
        return false;
    }
    switch (op.type) {
    case LogicalOperatorType::LOGICAL_FILTER:
    case LogicalOperatorType::LOGICAL_LIMIT:
    case LogicalOperatorType::LOGICAL_TOP_N:
    case LogicalOperatorType::LOGICAL_SAMPLE:
        return true;
    case LogicalOperatorType::LOGICAL_GET: {
        const LogicalGet &get = op.Cast<LogicalGet>();
        for (auto it = get.table_filters.filters.begin(); it != get.table_filters.filters.end();
             ++it) {
            if (it->second &&
                it->second->filter_type != TableFilterType::OPTIONAL_FILTER &&
                it->second->filter_type != TableFilterType::DYNAMIC_FILTER) {
                return true;
            }
        }
        return false;
    }
    case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
    case LogicalOperatorType::LOGICAL_ANY_JOIN: {
        const LogicalJoin &lj = static_cast<const LogicalJoin &>(op);
        if (lj.join_type == JoinType::INNER || lj.join_type == JoinType::SEMI ||
            lj.join_type == JoinType::ANTI || lj.join_type == JoinType::RIGHT_SEMI ||
            lj.join_type == JoinType::RIGHT_ANTI) {
            return true;
        }
        for (size_t i = 0u; i < op.children.size(); ++i) {
            if (op.children[i] && SubtreeHasSelectivityFilter(*op.children[i], depth + 1)) {
                return true;
            }
        }
        return false;
    }
    case LogicalOperatorType::LOGICAL_PROJECTION:
    case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY:
    case LogicalOperatorType::LOGICAL_DISTINCT:
    case LogicalOperatorType::LOGICAL_ORDER_BY:
        for (size_t i = 0u; i < op.children.size(); ++i) {
            if (op.children[i] && SubtreeHasSelectivityFilter(*op.children[i], depth + 1)) {
                return true;
            }
        }
        return false;
    default:
        return false;
    }
}

bool JoinExprsVolatile(const LogicalComparisonJoin &join) {
    for (size_t k = 0u; k < join.conditions.size(); ++k) {
        if ((join.conditions[k].left && join.conditions[k].left->IsVolatile()) ||
            (join.conditions[k].right && join.conditions[k].right->IsVolatile())) {
            return true;
        }
    }
    if (join.predicate && join.predicate->IsVolatile()) {
        return true;
    }
    return false;
}

bool TryCastMayThrowOj(const LogicalType &src, const LogicalType &dst) {
    if (src.IsNested() || dst.IsNested()) {
        return true;
    }
    const LogicalTypeId s = src.id();
    const LogicalTypeId d = dst.id();
    if (d == LogicalTypeId::INTERVAL) {
        return true;
    }
    const bool src_ts = (s == LogicalTypeId::TIMESTAMP || s == LogicalTypeId::TIMESTAMP_SEC ||
                         s == LogicalTypeId::TIMESTAMP_MS || s == LogicalTypeId::TIMESTAMP_NS ||
                         s == LogicalTypeId::TIMESTAMP_TZ);
    const bool dst_temporal =
        (d == LogicalTypeId::TIME || d == LogicalTypeId::DATE || d == LogicalTypeId::TIMESTAMP ||
         d == LogicalTypeId::TIMESTAMP_SEC || d == LogicalTypeId::TIMESTAMP_MS ||
         d == LogicalTypeId::TIMESTAMP_NS || d == LogicalTypeId::TIMESTAMP_TZ);
    return src_ts && dst_temporal;
}

// Strict fail-closed widening-cast check: NEVER allows signed->unsigned, narrowing DECIMAL,
// VARCHAR->numeric, or narrowing integer casts.
bool IsInfallibleWideningCastOj(const LogicalType &src, const LogicalType &dst) {
    if (src == dst || src.id() == LogicalTypeId::SQLNULL) {
        return true;
    }
    if (src.IsNested() || dst.IsNested()) {
        return false;
    }
    const LogicalTypeId s = src.id();
    const LogicalTypeId d = dst.id();
    if (d == LogicalTypeId::DECIMAL && s == LogicalTypeId::DECIMAL) {
        const uint8_t sw = DecimalType::GetWidth(src);
        const uint8_t ss = DecimalType::GetScale(src);
        const uint8_t dw = DecimalType::GetWidth(dst);
        const uint8_t ds = DecimalType::GetScale(dst);
        return ds >= ss && (dw - ds) >= (sw - ss);
    }
    if (d == LogicalTypeId::VARCHAR) {
        switch (s) {
        case LogicalTypeId::BOOLEAN:
        case LogicalTypeId::TINYINT:
        case LogicalTypeId::SMALLINT:
        case LogicalTypeId::INTEGER:
        case LogicalTypeId::BIGINT:
        case LogicalTypeId::HUGEINT:
        case LogicalTypeId::UTINYINT:
        case LogicalTypeId::USMALLINT:
        case LogicalTypeId::UINTEGER:
        case LogicalTypeId::UBIGINT:
        case LogicalTypeId::UHUGEINT:
        case LogicalTypeId::FLOAT:
        case LogicalTypeId::DOUBLE:
        case LogicalTypeId::DECIMAL:
        case LogicalTypeId::DATE:
        case LogicalTypeId::TIME:
        case LogicalTypeId::TIMESTAMP:
        case LogicalTypeId::TIMESTAMP_SEC:
        case LogicalTypeId::TIMESTAMP_MS:
        case LogicalTypeId::TIMESTAMP_NS:
        case LogicalTypeId::TIMESTAMP_TZ:
        case LogicalTypeId::INTERVAL:
        case LogicalTypeId::UUID:
        case LogicalTypeId::BIT:
            return true;
        default:
            return false;
        }
    }
    if (d == LogicalTypeId::DOUBLE) {
        return s == LogicalTypeId::FLOAT || s == LogicalTypeId::TINYINT ||
               s == LogicalTypeId::SMALLINT || s == LogicalTypeId::INTEGER ||
               s == LogicalTypeId::BIGINT || s == LogicalTypeId::UTINYINT ||
               s == LogicalTypeId::USMALLINT || s == LogicalTypeId::UINTEGER ||
               s == LogicalTypeId::UBIGINT;
    }
    if (d == LogicalTypeId::HUGEINT) {
        return s == LogicalTypeId::TINYINT || s == LogicalTypeId::SMALLINT ||
               s == LogicalTypeId::INTEGER || s == LogicalTypeId::BIGINT ||
               s == LogicalTypeId::UTINYINT || s == LogicalTypeId::USMALLINT ||
               s == LogicalTypeId::UINTEGER || s == LogicalTypeId::UBIGINT;
    }
    if (d == LogicalTypeId::UHUGEINT) {
        return s == LogicalTypeId::UTINYINT || s == LogicalTypeId::USMALLINT ||
               s == LogicalTypeId::UINTEGER || s == LogicalTypeId::UBIGINT;
    }
    if (d == LogicalTypeId::BIGINT) {
        return s == LogicalTypeId::TINYINT || s == LogicalTypeId::SMALLINT ||
               s == LogicalTypeId::INTEGER || s == LogicalTypeId::UTINYINT ||
               s == LogicalTypeId::USMALLINT || s == LogicalTypeId::UINTEGER;
    }
    if (d == LogicalTypeId::INTEGER) {
        return s == LogicalTypeId::TINYINT || s == LogicalTypeId::SMALLINT ||
               s == LogicalTypeId::UTINYINT || s == LogicalTypeId::USMALLINT;
    }
    if (d == LogicalTypeId::SMALLINT) {
        return s == LogicalTypeId::TINYINT || s == LogicalTypeId::UTINYINT;
    }
    if (d == LogicalTypeId::UBIGINT) {
        return s == LogicalTypeId::UTINYINT || s == LogicalTypeId::USMALLINT ||
               s == LogicalTypeId::UINTEGER;
    }
    if (d == LogicalTypeId::UINTEGER) {
        return s == LogicalTypeId::UTINYINT || s == LogicalTypeId::USMALLINT;
    }
    if (d == LogicalTypeId::USMALLINT) {
        return s == LogicalTypeId::UTINYINT;
    }
    return false;
}

// Minimal audited infallible scalar function allowlist (canonical names via plan/ SSOT).
// Conservatively rejects chr, strptime, make_date, division, checked arithmetic, etc.
bool IsInfallibleFuncOj(const BoundFunctionExpression &fn) {
    const std::string lname = CanonicalFuncName(fn);
    if (lname == "&" || lname == "|" || lname == "xor") {
        return fn.return_type.IsIntegral();
    }
    static const char *const kSafeFuncs[] = {
        "lower",            "upper",            "trim",       "ltrim",       "rtrim",
        "concat",           "concat_ws",        "||",         "replace",     "reverse",
        "prefix",           "suffix",           "contains",   "strpos",      "length",
        "strlen",           "octet_length",     "bit_length", "ascii",       "unicode",
        "md5",              "md5_number",       "md5_number_lower", "md5_number_upper",
        "sha256",           "year",             "quarter",    "month",       "day",
        "dayofmonth",       "hour",             "minute",     "second",      "dow",
        "dayofweek",        "doy",              "dayofyear",  "week",        "epoch",
        "greatest",         "least",            "~~",         "!~~",         "~~*",
        "!~~*",             "~",
    };
    for (size_t i = 0u; i < sizeof(kSafeFuncs) / sizeof(kSafeFuncs[0]); ++i) {
        if (lname == kSafeFuncs[i]) {
            return true;
        }
    }
    return false;
}

// Self-contained fail-closed runtime throw detector (zero planner/ includes).
bool ExprMayThrowOj(const Expression &expr) {
    switch (expr.GetExpressionClass()) {
    case ExpressionClass::BOUND_COLUMN_REF:
    case ExpressionClass::BOUND_CONSTANT:
        return false;
    case ExpressionClass::BOUND_OPERATOR: {
        const ExpressionType et = expr.GetExpressionType();
        if (et == ExpressionType::OPERATOR_TRY) {
            return false;
        }
        if (et != ExpressionType::OPERATOR_NOT && et != ExpressionType::OPERATOR_IS_NULL &&
            et != ExpressionType::OPERATOR_IS_NOT_NULL &&
            et != ExpressionType::OPERATOR_COALESCE && et != ExpressionType::OPERATOR_NULLIF &&
            et != ExpressionType::COMPARE_IN && et != ExpressionType::COMPARE_NOT_IN) {
            return true;
        }
        if (expr.CanThrow()) {
            return true;
        }
        break;
    }
    case ExpressionClass::BOUND_CAST: {
        const BoundCastExpression &bc = expr.Cast<BoundCastExpression>();
        if (!bc.child) {
            return true;
        }
        if (bc.try_cast) {
            if (TryCastMayThrowOj(bc.child->return_type, bc.return_type)) {
                return true;
            }
        } else if (!IsInfallibleWideningCastOj(bc.child->return_type, bc.return_type)) {
            return true;
        }
        return ExprMayThrowOj(*bc.child);
    }
    case ExpressionClass::BOUND_CONJUNCTION:
    case ExpressionClass::BOUND_COMPARISON:
    case ExpressionClass::BOUND_CASE:
    case ExpressionClass::BOUND_BETWEEN:
        if (expr.CanThrow()) {
            return true;
        }
        break;
    case ExpressionClass::BOUND_FUNCTION: {
        if (expr.CanThrow() || !IsInfallibleFuncOj(expr.Cast<BoundFunctionExpression>())) {
            return true;
        }
        break;
    }
    default:
        return true;
    }
    bool risky = false;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (!risky && ExprMayThrowOj(child)) {
            risky = true;
        }
    });
    return risky;
}

bool JoinExprsMayThrowOj(const LogicalComparisonJoin &join) {
    for (size_t k = 0u; k < join.conditions.size(); ++k) {
        if ((join.conditions[k].left && ExprMayThrowOj(*join.conditions[k].left)) ||
            (join.conditions[k].right && ExprMayThrowOj(*join.conditions[k].right))) {
            return true;
        }
    }
    if (join.predicate && ExprMayThrowOj(*join.predicate)) {
        return true;
    }
    return false;
}

vector<ColumnBinding> ApplyProjMapBindings(const vector<ColumnBinding> &src,
                                           const vector<idx_t> &pmap) {
    if (pmap.empty()) {
        return src;
    }
    vector<ColumnBinding> out;
    out.reserve(pmap.size());
    for (size_t i = 0u; i < pmap.size(); ++i) {
        out.push_back(src[pmap[i]]);
    }
    return out;
}

bool IsValidPlainComparisonJoin(LogicalComparisonJoin &join) {
    return join.type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN &&
           join.children.size() == 2u && join.children[0] && join.children[1] &&
           !join.delim_flipped && join.duplicate_eliminated_columns.empty() &&
           !join.conditions.empty() && !OperatorHasUnsafeRefsOj(join);
}

// ============================================================================
// Rule 8: LeftJoinIsNullToAnti
// ============================================================================

bool CollectGuaranteedNonNullRhsKeys(LogicalComparisonJoin &join,
                                     const std::unordered_set<uint64_t> &rhs_bindings,
                                     std::unordered_set<uint64_t> &nonnull_keys_out) {
    nonnull_keys_out.clear();
    for (size_t k = 0u; k < join.conditions.size(); ++k) {
        const JoinCondition &cond = join.conditions[k];
        if (cond.comparison != ExpressionType::COMPARE_EQUAL || !cond.left || !cond.right) {
            continue;
        }
        ColumnBinding rhs_col;
        if (TryUnwrapScalarCastToColRef(*cond.right, rhs_col)) {
            const uint64_t key = PackBindingOj(rhs_col);
            if (rhs_bindings.find(key) != rhs_bindings.end()) {
                nonnull_keys_out.insert(key);
            }
        }
    }
    return !nonnull_keys_out.empty();
}

bool TryRewriteFilterOverLeftJoin(LogicalOperator &root_plan,
                                  unique_ptr<LogicalOperator> &node,
                                  bool can_drop_trailing,
                                  const vector<idx_t> *parent_pos_map) {
    if (!node || node->type != LogicalOperatorType::LOGICAL_FILTER || node->children.size() != 1u ||
        !node->children[0] || OperatorHasUnsafeRefsOj(*node)) {
        return false;
    }

    LogicalFilter &flt = node->Cast<LogicalFilter>();
    LogicalProjection *mid_proj = nullptr;
    LogicalComparisonJoin *join = nullptr;

    if (flt.children[0]->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN) {
        join = &flt.children[0]->Cast<LogicalComparisonJoin>();
    } else if (flt.children[0]->type == LogicalOperatorType::LOGICAL_PROJECTION &&
               flt.children[0]->children.size() == 1u && flt.children[0]->children[0] &&
               flt.children[0]->children[0]->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN) {
        mid_proj = &flt.children[0]->Cast<LogicalProjection>();
        if (OperatorHasUnsafeRefsOj(*mid_proj)) {
            return false;
        }
        join = &mid_proj->children[0]->Cast<LogicalComparisonJoin>();
    } else {
        return false;
    }

    // DuckDB 1.3.0's ColumnBindingResolver resolves LogicalComparisonJoin::predicate against the
    // join's output bindings (LHS-only for JoinType::ANTI), so an ANTI join with a non-null
    // predicate referencing RHS columns is invalid (non-equi JoinConditions in join->conditions
    // remain valid and are preserved).
    if (!IsValidPlainComparisonJoin(*join) || join->join_type != JoinType::LEFT ||
        join->predicate != nullptr || JoinExprsVolatile(*join)) {
        return false;
    }

    vector<ColumnBinding> lhs_vec;
    vector<ColumnBinding> rhs_vec;
    std::unordered_set<uint64_t> lhs_set;
    std::unordered_set<uint64_t> rhs_set;
    if (!CollectUniqueBindingsSet(*join->children[0], lhs_vec, lhs_set) ||
        !CollectUniqueBindingsSet(*join->children[1], rhs_vec, rhs_set) ||
        !SetsAreDisjoint(lhs_set, rhs_set)) {
        return false;
    }

    std::unordered_set<uint64_t> nonnull_rhs_keys;
    if (!CollectGuaranteedNonNullRhsKeys(*join, rhs_set, nonnull_rhs_keys)) {
        return false;
    }

    // If an intervening PROJECTION sits between FILTER and LEFT JOIN, verify every slot is a pure
    // non-volatile infallible forwarding ref (to A) or constant, except for b_key slots which
    // directly forward a guaranteed-non-NULL-on-match RHS join key.
    std::unordered_set<uint64_t> mid_bkey_bindings;
    std::vector<size_t> mid_bkey_slot_indices;
    if (mid_proj != nullptr) {
        for (size_t s = 0u; s < mid_proj->expressions.size(); ++s) {
            if (!mid_proj->expressions[s]) {
                return false;
            }
            const Expression &e = *mid_proj->expressions[s];
            const ExpressionClass cls = e.GetExpressionClass();
            if (cls == ExpressionClass::BOUND_CONSTANT) {
                continue;
            }
            if (cls == ExpressionClass::BOUND_COLUMN_REF) {
                const BoundColumnRefExpression &cr = e.Cast<BoundColumnRefExpression>();
                if (cr.depth != 0) {
                    return false;
                }
                const uint64_t k = PackBindingOj(cr.binding);
                if (lhs_set.find(k) != lhs_set.end()) {
                    continue;
                }
                if (nonnull_rhs_keys.find(k) != nonnull_rhs_keys.end()) {
                    mid_bkey_bindings.insert(
                        PackBindingOj(ColumnBinding(mid_proj->table_index, s)));
                    mid_bkey_slot_indices.push_back(s);
                    continue;
                }
                return false;
            }
            return false;
        }
        if (mid_bkey_bindings.empty()) {
            return false;
        }
    }

    // Flatten FILTER conjuncts (without mutating yet) and partition into dropped IS NULL checks
    // vs remaining conjuncts.
    std::vector<const Expression *> all_conjuncts;
    for (size_t i = 0u; i < flt.expressions.size(); ++i) {
        if (!flt.expressions[i]) {
            return false;
        }
        FlattenAndConjunctsReadOnly(*flt.expressions[i], all_conjuncts);
    }
    if (all_conjuncts.empty()) {
        return false;
    }

    const std::unordered_set<uint64_t> &target_is_null_keys =
        (mid_proj != nullptr) ? mid_bkey_bindings : nonnull_rhs_keys;
    std::unordered_set<const Expression *> dropped_conjuncts;
    std::vector<const Expression *> remaining_conjuncts;
    for (size_t i = 0u; i < all_conjuncts.size(); ++i) {
        ColumnBinding target_col;
        if (TryMatchIsNullColRef(*all_conjuncts[i], target_col) &&
            target_is_null_keys.find(PackBindingOj(target_col)) != target_is_null_keys.end()) {
            dropped_conjuncts.insert(all_conjuncts[i]);
        } else {
            remaining_conjuncts.push_back(all_conjuncts[i]);
        }
    }
    if (dropped_conjuncts.empty()) {
        return false;
    }

    // Remaining conjuncts in FILTER must reference ZERO B bindings (and ZERO mid_proj b_key slots)
    // and be non-volatile & fail-closed infallible so reordering ANTI before them preserves errors.
    for (size_t i = 0u; i < remaining_conjuncts.size(); ++i) {
        if (remaining_conjuncts[i]->IsVolatile() || ExprMayThrowOj(*remaining_conjuncts[i])) {
            return false;
        }
        std::unordered_set<uint64_t> c_refs;
        bool c_unsafe = false;
        CollectExprBindingsOj(*remaining_conjuncts[i], c_refs, c_unsafe);
        if (c_unsafe || !SetsAreDisjoint(c_refs, rhs_set) ||
            !SetsAreDisjoint(c_refs, mid_bkey_bindings)) {
            return false;
        }
    }

    // Verify ZERO bindings of B (or mid_proj b_key slots) are referenced anywhere outside the
    // LEFT JOIN (or mid_proj) and the dropped IS NULL conjuncts of FILTER.
    std::unordered_set<uint64_t> outer_refs;
    bool outer_unsafe = false;
    const LogicalOperator *skip_node =
        (mid_proj != nullptr) ? static_cast<const LogicalOperator *>(mid_proj)
                              : static_cast<const LogicalOperator *>(join);
    CollectReferencedBindingsOutside(root_plan, skip_node, &flt, &dropped_conjuncts, outer_refs,
                                     outer_unsafe, 0);
    if (outer_unsafe || !SetsAreDisjoint(outer_refs, rhs_set) ||
        !SetsAreDisjoint(outer_refs, mid_bkey_bindings)) {
        return false;
    }

    if (mid_proj != nullptr) {
        // Verify filter.projection_map does not project any mid_proj b_key slot.
        if (!flt.projection_map.empty()) {
            if (remaining_conjuncts.empty()) {
                // Cannot elide a projection_map-carrying filter over PROJECTION without
                // shifting/widening its output schema.
                return false;
            }
            for (size_t p = 0u; p < flt.projection_map.size(); ++p) {
                const ColumnBinding sb(mid_proj->table_index, flt.projection_map[p]);
                if (mid_bkey_bindings.find(PackBindingOj(sb)) != mid_bkey_bindings.end()) {
                    return false;
                }
            }
        }

        // Replace dead b_key slots in mid_proj with typed SQL NULL constants so mid_proj's
        // table_index, slot indices, and types stay 100% invariant.
        for (size_t idx = 0u; idx < mid_bkey_slot_indices.size(); ++idx) {
            const size_t s = mid_bkey_slot_indices[idx];
            const LogicalType slot_type = mid_proj->expressions[s]->return_type;
            const string saved_alias = mid_proj->expressions[s]->alias;
            unique_ptr<BoundConstantExpression> null_const =
                make_uniq<BoundConstantExpression>(Value(slot_type));
            if (!saved_alias.empty()) {
                null_const->alias = saved_alias;
            }
            mid_proj->expressions[s] = std::move(null_const);
        }

        join->join_type = JoinType::ANTI;
        join->right_projection_map.clear();
        join->filter_pushdown.reset();
        join->join_stats.clear();
        if (flt.has_estimated_cardinality) {
            join->estimated_cardinality = flt.estimated_cardinality;
            join->has_estimated_cardinality = true;
            mid_proj->estimated_cardinality = flt.estimated_cardinality;
            mid_proj->has_estimated_cardinality = true;
        }

        if (remaining_conjuncts.empty()) {
            unique_ptr<LogicalOperator> proj_owner = std::move(flt.children[0]);
            node = std::move(proj_owner);
        } else {
            vector<unique_ptr<Expression>> kept_exprs;
            kept_exprs.reserve(remaining_conjuncts.size());
            for (size_t i = 0u; i < remaining_conjuncts.size(); ++i) {
                kept_exprs.push_back(remaining_conjuncts[i]->Copy());
            }
            flt.expressions = std::move(kept_exprs);
        }
        node->ResolveOperatorTypes();
        return true;
    }

    // Direct FILTER -> LEFT JOIN(A, B) case.
    const idx_t lhs_out_cols = join->left_projection_map.empty()
                                   ? static_cast<idx_t>(lhs_vec.size())
                                   : static_cast<idx_t>(join->left_projection_map.size());

    if (!flt.projection_map.empty()) {
        // Every projected slot must come from A (< lhs_out_cols), never from B.
        for (size_t p = 0u; p < flt.projection_map.size(); ++p) {
            if (flt.projection_map[p] >= lhs_out_cols) {
                return false;
            }
        }
        // Pre-validate composition if FILTER will be elided.
        vector<idx_t> composed_left_pm;
        if (remaining_conjuncts.empty()) {
            if (join->left_projection_map.empty()) {
                composed_left_pm = flt.projection_map;
            } else {
                composed_left_pm.reserve(flt.projection_map.size());
                for (size_t p = 0u; p < flt.projection_map.size(); ++p) {
                    const idx_t idx = flt.projection_map[p];
                    if (idx >= join->left_projection_map.size()) {
                        return false;
                    }
                    composed_left_pm.push_back(join->left_projection_map[idx]);
                }
            }
        }

        join->join_type = JoinType::ANTI;
        join->right_projection_map.clear();
        join->filter_pushdown.reset();
        join->join_stats.clear();
        if (flt.has_estimated_cardinality) {
            join->estimated_cardinality = flt.estimated_cardinality;
            join->has_estimated_cardinality = true;
        }
        if (remaining_conjuncts.empty()) {
            join->left_projection_map = std::move(composed_left_pm);
            unique_ptr<LogicalOperator> join_owner = std::move(flt.children[0]);
            node = std::move(join_owner);
        } else {
            vector<unique_ptr<Expression>> kept_exprs;
            kept_exprs.reserve(remaining_conjuncts.size());
            for (size_t i = 0u; i < remaining_conjuncts.size(); ++i) {
                kept_exprs.push_back(remaining_conjuncts[i]->Copy());
            }
            flt.expressions = std::move(kept_exprs);
        }
        node->ResolveOperatorTypes();
        return true;
    }

    // flt.projection_map is empty: dropping trailing B columns shrinks output from
    // L_out + R_out to L_out (indices 0..L_out-1 remain identical).
    bool trailing_drop_safe = can_drop_trailing;
    if (!trailing_drop_safe && parent_pos_map != nullptr && !parent_pos_map->empty()) {
        trailing_drop_safe = true;
        for (size_t p = 0u; p < parent_pos_map->size(); ++p) {
            if ((*parent_pos_map)[p] >= lhs_out_cols) {
                trailing_drop_safe = false;
                break;
            }
        }
    }
    if (!trailing_drop_safe) {
        return false;
    }

    join->join_type = JoinType::ANTI;
    join->right_projection_map.clear();
    join->filter_pushdown.reset();
    join->join_stats.clear();
    if (flt.has_estimated_cardinality) {
        join->estimated_cardinality = flt.estimated_cardinality;
        join->has_estimated_cardinality = true;
    }

    if (remaining_conjuncts.empty()) {
        unique_ptr<LogicalOperator> join_owner = std::move(flt.children[0]);
        node = std::move(join_owner);
    } else {
        vector<unique_ptr<Expression>> kept_exprs;
        kept_exprs.reserve(remaining_conjuncts.size());
        for (size_t i = 0u; i < remaining_conjuncts.size(); ++i) {
            kept_exprs.push_back(remaining_conjuncts[i]->Copy());
        }
        flt.expressions = std::move(kept_exprs);
    }
    node->ResolveOperatorTypes();
    return true;
}

void RewriteLeftJoinIsNullToAntiRec(LogicalOperator &root_plan,
                                    unique_ptr<LogicalOperator> &node,
                                    bool can_drop_trailing,
                                    const vector<idx_t> *parent_pos_map,
                                    uint32_t &rewritten_out,
                                    int depth) {
    if (!node || depth > kMaxWalkDepth) {
        return;
    }

    const size_t nch = node->children.size();
    std::vector<bool> child_can_drop(nch, false);
    std::vector<const vector<idx_t> *> child_pos_map(nch, nullptr);

    const bool node_has_unsafe_refs = OperatorHasUnsafeRefsOj(*node);

    switch (node->type) {
    case LogicalOperatorType::LOGICAL_PROJECTION:
    case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY:
        if (!node_has_unsafe_refs && nch >= 1u) {
            child_can_drop[0] = true;
        }
        break;
    case LogicalOperatorType::LOGICAL_FILTER: {
        const LogicalFilter &flt = node->Cast<LogicalFilter>();
        if (nch >= 1u) {
            if (flt.projection_map.empty()) {
                child_can_drop[0] = can_drop_trailing;
            } else {
                child_pos_map[0] = &flt.projection_map;
            }
        }
        break;
    }
    case LogicalOperatorType::LOGICAL_ORDER_BY: {
        const LogicalOrder &ord = node->Cast<LogicalOrder>();
        if (nch >= 1u) {
            if (ord.projection_map.empty()) {
                child_can_drop[0] = can_drop_trailing;
            } else {
                child_pos_map[0] = &ord.projection_map;
            }
        }
        break;
    }
    case LogicalOperatorType::LOGICAL_TOP_N:
    case LogicalOperatorType::LOGICAL_LIMIT:
        if (nch >= 1u) {
            child_can_drop[0] = can_drop_trailing;
        }
        break;
    case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
    case LogicalOperatorType::LOGICAL_ANY_JOIN:
    case LogicalOperatorType::LOGICAL_DELIM_JOIN:
    case LogicalOperatorType::LOGICAL_ASOF_JOIN: {
        const LogicalJoin &lj = static_cast<const LogicalJoin &>(*node);
        const bool pass_down = can_drop_trailing && (parent_pos_map == nullptr);
        if (nch >= 1u) {
            if (lj.left_projection_map.empty()) {
                child_can_drop[0] = pass_down;
            } else {
                child_pos_map[0] = &lj.left_projection_map;
            }
        }
        if (nch >= 2u) {
            if (lj.right_projection_map.empty()) {
                child_can_drop[1] = pass_down;
            } else {
                child_pos_map[1] = &lj.right_projection_map;
            }
        }
        break;
    }
    case LogicalOperatorType::LOGICAL_CROSS_PRODUCT: {
        const bool pass_down = can_drop_trailing && (parent_pos_map == nullptr);
        for (size_t i = 0u; i < nch; ++i) {
            child_can_drop[i] = pass_down;
        }
        break;
    }
    default:
        break;
    }

    for (size_t c = 0u; c < nch; ++c) {
        if (node->children[c]) {
            RewriteLeftJoinIsNullToAntiRec(root_plan, node->children[c], child_can_drop[c],
                                           child_pos_map[c], rewritten_out, depth + 1);
        }
    }

    if (TryRewriteFilterOverLeftJoin(root_plan, node, can_drop_trailing, parent_pos_map)) {
        ++rewritten_out;
    }
}

class LeftJoinIsNullToAntiRule : public LogicalRule {
public:
    explicit LeftJoinIsNullToAntiRule(uint32_t *rewritten_out)
        : rewritten_out_(rewritten_out) {}

    const char *Name() const override {
        return "LeftJoinIsNullToAnti";
    }

    bool Apply(ClientContext & /*context*/, unique_ptr<LogicalOperator> &plan) const override {
        if (!plan) {
            return false;
        }
        uint32_t local_rewritten = 0u;
        RewriteLeftJoinIsNullToAntiRec(*plan, plan, /*can_drop_trailing=*/false,
                                       /*parent_pos_map=*/nullptr, local_rewritten, 0);
        if (rewritten_out_ != nullptr) {
            *rewritten_out_ += local_rewritten;
        }
        if (local_rewritten > 0u && plan) {
            plan->ResolveOperatorTypes();
        }
        return local_rewritten > 0u;
    }

private:
    uint32_t *rewritten_out_;
};

// ============================================================================
// Rule 9: PushJoinBelowOuterJoin
// ============================================================================

bool IsSupportedLowerJoinType(JoinType jt) {
    return jt == JoinType::LEFT || jt == JoinType::RIGHT || jt == JoinType::SEMI ||
           jt == JoinType::ANTI;
}

bool IsSupportedUpperJoinType(JoinType jt) {
    return jt == JoinType::INNER || jt == JoinType::SEMI || jt == JoinType::ANTI ||
           jt == JoinType::RIGHT_SEMI || jt == JoinType::RIGHT_ANTI;
}

bool TryExtractPureForwardingProjMap(
    LogicalProjection &proj,
    LogicalOperator &lower_op,
    std::unordered_map<uint64_t, ColumnBinding> &p_to_orig_out) {
    p_to_orig_out.clear();
    if (proj.children.size() != 1u || proj.children[0].get() != &lower_op ||
        OperatorHasUnsafeRefsOj(proj)) {
        return false;
    }
    lower_op.ResolveOperatorTypes();
    const vector<ColumnBinding> lower_bindings = lower_op.GetColumnBindings();
    if (lower_bindings.size() != lower_op.types.size()) {
        return false;
    }
    std::unordered_map<uint64_t, LogicalType> lower_type_map;
    lower_type_map.reserve(lower_bindings.size());
    for (size_t i = 0u; i < lower_bindings.size(); ++i) {
        lower_type_map[PackBindingOj(lower_bindings[i])] = lower_op.types[i];
    }

    std::unordered_set<uint64_t> seen_orig;
    seen_orig.reserve(proj.expressions.size());
    for (size_t s = 0u; s < proj.expressions.size(); ++s) {
        if (!proj.expressions[s] ||
            proj.expressions[s]->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
            return false;
        }
        const BoundColumnRefExpression &cr = proj.expressions[s]->Cast<BoundColumnRefExpression>();
        if (cr.depth != 0) {
            return false;
        }
        const uint64_t orig_key = PackBindingOj(cr.binding);
        std::unordered_map<uint64_t, LogicalType>::const_iterator tit =
            lower_type_map.find(orig_key);
        if (tit == lower_type_map.end() || tit->second != cr.return_type) {
            return false;
        }
        // Require distinct forwarded bindings so eliding P never collapses two distinct slots.
        if (!seen_orig.insert(orig_key).second) {
            return false;
        }
        p_to_orig_out[PackBindingOj(ColumnBinding(proj.table_index, s))] = cr.binding;
    }
    return !p_to_orig_out.empty();
}

void PushJoinBelowOuterJoinRec(ClientContext &context,
                               LogicalOperator &root_plan,
                               unique_ptr<LogicalOperator> &node,
                               bool order_matters,
                               vector<idx_t> *parent_pos_map,
                               uint32_t &pushed_out,
                               int depth);

bool TryPushUpperJoinOneSide(ClientContext &context,
                             LogicalOperator &root_plan,
                             unique_ptr<LogicalOperator> &u_node,
                             size_t u_l_idx,
                             bool order_matters,
                             vector<idx_t> *parent_pos_map,
                             uint32_t &pushed_out,
                             int depth) {
    LogicalComparisonJoin &U = u_node->Cast<LogicalComparisonJoin>();
    const size_t u_c_idx = 1u - u_l_idx;
    LogicalOperator *child_l_side = U.children[u_l_idx].get();
    LogicalOperator *C = U.children[u_c_idx].get();
    if (child_l_side == nullptr || C == nullptr) {
        return false;
    }

    LogicalProjection *mid_proj = nullptr;
    LogicalFilter *mid_filter = nullptr;
    LogicalComparisonJoin *L = nullptr;

    if (child_l_side->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN) {
        L = &child_l_side->Cast<LogicalComparisonJoin>();
    } else if (child_l_side->type == LogicalOperatorType::LOGICAL_PROJECTION &&
               child_l_side->children.size() == 1u && child_l_side->children[0] &&
               child_l_side->children[0]->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN) {
        mid_proj = &child_l_side->Cast<LogicalProjection>();
        L = &mid_proj->children[0]->Cast<LogicalComparisonJoin>();
    } else if (child_l_side->type == LogicalOperatorType::LOGICAL_FILTER &&
               child_l_side->children.size() == 1u && child_l_side->children[0] &&
               child_l_side->children[0]->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN) {
        mid_filter = &child_l_side->Cast<LogicalFilter>();
        if (mid_filter->expressions.empty() || !mid_filter->projection_map.empty() ||
            OperatorHasUnsafeRefsOj(*mid_filter)) {
            return false;
        }
        L = &mid_filter->children[0]->Cast<LogicalComparisonJoin>();
    } else {
        return false;
    }

    if (!IsValidPlainComparisonJoin(*L) || !IsSupportedLowerJoinType(L->join_type) ||
        JoinExprsVolatile(*L) || JoinExprsMayThrowOj(*L)) {
        return false;
    }

    // Never push a throwing join expression below SEMI/ANTI where it would evaluate on rows
    // that the lower SEMI/ANTI join would have filtered out.
    if ((L->join_type == JoinType::SEMI || L->join_type == JoinType::ANTI) &&
        JoinExprsMayThrowOj(U)) {
        return false;
    }

    // Verify C has no correlated references (e.g., into B).
    if (SubtreeHasUnsafeRefsOj(*C, 0)) {
        return false;
    }

    std::unordered_map<uint64_t, ColumnBinding> p_to_orig;
    if (mid_proj != nullptr) {
        if (!TryExtractPureForwardingProjMap(*mid_proj, *L, p_to_orig) ||
            SubtreeHasUnsafeRefsOj(root_plan, 0)) {
            return false;
        }
    }

    const size_t l_pres_idx = (L->join_type == JoinType::RIGHT) ? 1u : 0u;
    const size_t l_other_idx = 1u - l_pres_idx;
    LogicalOperator *A = L->children[l_pres_idx].get();
    LogicalOperator *B = L->children[l_other_idx].get();
    if (A == nullptr || B == nullptr) {
        return false;
    }

    vector<ColumnBinding> a_vec;
    vector<ColumnBinding> b_vec;
    vector<ColumnBinding> c_vec;
    std::unordered_set<uint64_t> a_set;
    std::unordered_set<uint64_t> b_set;
    std::unordered_set<uint64_t> c_set;
    if (!CollectUniqueBindingsSet(*A, a_vec, a_set) ||
        !CollectUniqueBindingsSet(*B, b_vec, b_set) ||
        !CollectUniqueBindingsSet(*C, c_vec, c_set) ||
        !SetsAreDisjoint(a_set, b_set) || !SetsAreDisjoint(a_set, c_set) ||
        !SetsAreDisjoint(b_set, c_set)) {
        return false;
    }

    // If an intervening FILTER sits between U and L, verify it is strictly A-only, non-volatile,
    // and infallible so pushing it onto A is 100% sound.
    if (mid_filter != nullptr) {
        for (size_t i = 0u; i < mid_filter->expressions.size(); ++i) {
            if (!mid_filter->expressions[i] || mid_filter->expressions[i]->IsVolatile() ||
                ExprMayThrowOj(*mid_filter->expressions[i])) {
                return false;
            }
            std::unordered_set<uint64_t> f_refs;
            bool f_unsafe = false;
            CollectExprBindingsOj(*mid_filter->expressions[i], f_refs, f_unsafe);
            if (f_unsafe || !SetIsSubsetOf(f_refs, a_set)) {
                return false;
            }
        }
    }

    // Helper to map a set of bindings through p_to_orig when mid_proj is present.
    auto map_refs_through_proj = [&](const std::unordered_set<uint64_t> &raw,
                                     std::unordered_set<uint64_t> &mapped_out) {
        mapped_out.clear();
        for (std::unordered_set<uint64_t>::const_iterator it = raw.begin(); it != raw.end(); ++it) {
            if (mid_proj != nullptr) {
                std::unordered_map<uint64_t, ColumnBinding>::const_iterator mit =
                    p_to_orig.find(*it);
                if (mit != p_to_orig.end()) {
                    mapped_out.insert(PackBindingOj(mit->second));
                    continue;
                }
            }
            mapped_out.insert(*it);
        }
    };

    // Predicate isolation check for U: U's u_l_idx side MUST reference ONLY A (ZERO B refs!),
    // U's u_c_idx side MUST reference ONLY C, and U.predicate MUST reference ONLY A U C.
    for (size_t k = 0u; k < U.conditions.size(); ++k) {
        if (!U.conditions[k].left || !U.conditions[k].right) {
            return false;
        }
        const Expression &u_l_expr =
            (u_l_idx == 0u) ? *U.conditions[k].left : *U.conditions[k].right;
        const Expression &u_c_expr =
            (u_c_idx == 0u) ? *U.conditions[k].left : *U.conditions[k].right;

        std::unordered_set<uint64_t> raw_l;
        std::unordered_set<uint64_t> mapped_l;
        std::unordered_set<uint64_t> raw_c;
        bool u_unsafe = false;
        CollectExprBindingsOj(u_l_expr, raw_l, u_unsafe);
        CollectExprBindingsOj(u_c_expr, raw_c, u_unsafe);
        if (u_unsafe) {
            return false;
        }
        map_refs_through_proj(raw_l, mapped_l);
        if (!SetIsSubsetOf(mapped_l, a_set) || !SetIsSubsetOf(raw_c, c_set)) {
            return false;
        }
    }
    if (U.predicate) {
        std::unordered_set<uint64_t> raw_p;
        std::unordered_set<uint64_t> mapped_p;
        bool p_unsafe = false;
        CollectExprBindingsOj(*U.predicate, raw_p, p_unsafe);
        if (p_unsafe) {
            return false;
        }
        map_refs_through_proj(raw_p, mapped_p);
        if (!SetIsSubsetOfUnion(mapped_p, a_set, c_set)) {
            return false;
        }
    }

    // Collect bindings needed by L's own conditions and residual predicate, and verify isolation.
    std::unordered_set<uint64_t> needed_by_L;
    for (size_t k = 0u; k < L->conditions.size(); ++k) {
        if (!L->conditions[k].left || !L->conditions[k].right) {
            return false;
        }
        const Expression &l_pres_expr =
            (l_pres_idx == 0u) ? *L->conditions[k].left : *L->conditions[k].right;
        const Expression &l_other_expr =
            (l_other_idx == 0u) ? *L->conditions[k].left : *L->conditions[k].right;
        std::unordered_set<uint64_t> lp_refs;
        std::unordered_set<uint64_t> lo_refs;
        bool l_unsafe = false;
        CollectExprBindingsOj(l_pres_expr, lp_refs, l_unsafe);
        CollectExprBindingsOj(l_other_expr, lo_refs, l_unsafe);
        if (l_unsafe || !SetIsSubsetOf(lp_refs, a_set) || !SetIsSubsetOf(lo_refs, b_set)) {
            return false;
        }
        needed_by_L.insert(lp_refs.begin(), lp_refs.end());
    }
    if (L->predicate) {
        std::unordered_set<uint64_t> lpred_refs;
        bool l_unsafe = false;
        CollectExprBindingsOj(*L->predicate, lpred_refs, l_unsafe);
        if (l_unsafe || !SetIsSubsetOfUnion(lpred_refs, a_set, b_set)) {
            return false;
        }
        needed_by_L.insert(lpred_refs.begin(), lpred_refs.end());
    }

    // Universal cardinality & selectivity guard (no many-to-many blowup, guaranteed termination).
    const uint64_t card_A = EstimateLogicalCardOj(context, *A);
    const uint64_t card_B = EstimateLogicalCardOj(context, *B);
    const uint64_t card_u_in = EstimateLogicalCardOj(context, *child_l_side);
    const uint64_t card_C = EstimateLogicalCardOj(context, *C);
    const uint64_t card_U = EstimateLogicalCardOj(context, U);
    const bool l_is_outer = (L->join_type == JoinType::LEFT || L->join_type == JoinType::RIGHT);

    if (U.join_type == JoinType::INNER) {
        // Strict non-expansion guard: never push a join estimated to expand row count.
        if (card_U > card_u_in) {
            return false;
        }
        const bool strong_reduction =
            (card_u_in > 0ULL &&
             static_cast<double>(card_U) <= static_cast<double>(card_u_in) * 0.7);
        const bool filtered_smaller_dim =
            (card_C < card_A && SubtreeHasSelectivityFilter(*C, 0));
        if (!strong_reduction && !filtered_smaller_dim) {
            return false;
        }
        // When L is SEMI/ANTI (already filters A), only push INNER C below L when C is strictly
        // smaller than B so we never probe a larger build side before a tiny SEMI/ANTI filter.
        if (!l_is_outer && !(card_C < card_B)) {
            return false;
        }
    } else {
        // U is SEMI / ANTI / RIGHT_SEMI / RIGHT_ANTI: never expands rows.
        // If L is also SEMI / ANTI, require strict card_C < card_B to guarantee termination.
        if (!l_is_outer && !(card_C < card_B)) {
            return false;
        }
    }

    // Pre-compute ALL bindings & projection_maps atomically BEFORE mutating any pointer!
    vector<ColumnBinding> old_u_bindings = U.GetColumnBindings();
    if (mid_proj != nullptr) {
        for (size_t i = 0u; i < old_u_bindings.size(); ++i) {
            std::unordered_map<uint64_t, ColumnBinding>::const_iterator mit =
                p_to_orig.find(PackBindingOj(old_u_bindings[i]));
            if (mit != p_to_orig.end()) {
                old_u_bindings[i] = mit->second;
            }
        }
    }
    std::unordered_set<uint64_t> required_bindings;
    required_bindings.reserve(old_u_bindings.size());
    for (size_t i = 0u; i < old_u_bindings.size(); ++i) {
        if (!required_bindings.insert(PackBindingOj(old_u_bindings[i])).second) {
            return false;
        }
    }

    // 1. Compute U' projection maps (A on u_l_idx, C on u_c_idx).
    vector<idx_t> new_u_a_pm;
    new_u_a_pm.reserve(a_vec.size());
    for (size_t i = 0u; i < a_vec.size(); ++i) {
        const uint64_t k = PackBindingOj(a_vec[i]);
        if (required_bindings.find(k) != required_bindings.end() ||
            needed_by_L.find(k) != needed_by_L.end()) {
            new_u_a_pm.push_back(static_cast<idx_t>(i));
        }
    }
    if (new_u_a_pm.empty() && a_vec.size() > 1u) {
        new_u_a_pm.push_back(0u);
    } else if (new_u_a_pm.size() == a_vec.size()) {
        new_u_a_pm.clear();
    }

    const vector<idx_t> &orig_u_c_pm =
        (u_c_idx == 0u) ? U.left_projection_map : U.right_projection_map;
    vector<idx_t> new_u_c_pm;
    if (U.join_type == JoinType::INNER) {
        new_u_c_pm = orig_u_c_pm;
        for (size_t i = 0u; i < new_u_c_pm.size(); ++i) {
            if (new_u_c_pm[i] >= c_vec.size()) {
                return false;
            }
        }
    }

    // Simulate U'_out bindings in exact LogicalJoin::GetColumnBindings() order.
    const vector<ColumnBinding> u_prime_a_out = ApplyProjMapBindings(a_vec, new_u_a_pm);
    vector<ColumnBinding> u_prime_out;
    if (U.join_type == JoinType::INNER) {
        const vector<ColumnBinding> u_prime_c_out = ApplyProjMapBindings(c_vec, new_u_c_pm);
        if (u_l_idx == 0u) {
            u_prime_out = u_prime_a_out;
            u_prime_out.insert(u_prime_out.end(), u_prime_c_out.begin(), u_prime_c_out.end());
        } else {
            u_prime_out = u_prime_c_out;
            u_prime_out.insert(u_prime_out.end(), u_prime_a_out.begin(), u_prime_a_out.end());
        }
    } else {
        // SEMI / ANTI / RIGHT_SEMI / RIGHT_ANTI outputs only the probe/preserved child (A).
        u_prime_out = u_prime_a_out;
    }

    // 2. Compute L' projection maps (U' on l_pres_idx, B on l_other_idx).
    vector<idx_t> new_l_pres_pm;
    new_l_pres_pm.reserve(u_prime_out.size());
    for (size_t j = 0u; j < u_prime_out.size(); ++j) {
        if (required_bindings.find(PackBindingOj(u_prime_out[j])) != required_bindings.end()) {
            new_l_pres_pm.push_back(static_cast<idx_t>(j));
        }
    }
    if (new_l_pres_pm.empty() && u_prime_out.size() > 1u) {
        new_l_pres_pm.push_back(0u);
    } else if (new_l_pres_pm.size() == u_prime_out.size()) {
        new_l_pres_pm.clear();
    }

    vector<idx_t> new_l_other_pm;
    if (l_is_outer) {
        new_l_other_pm.reserve(b_vec.size());
        for (size_t j = 0u; j < b_vec.size(); ++j) {
            if (required_bindings.find(PackBindingOj(b_vec[j])) != required_bindings.end()) {
                new_l_other_pm.push_back(static_cast<idx_t>(j));
            }
        }
        if (new_l_other_pm.empty() && b_vec.size() > 1u) {
            new_l_other_pm.push_back(0u);
        } else if (new_l_other_pm.size() == b_vec.size()) {
            new_l_other_pm.clear();
        }
    }

    // Simulate L'_out bindings in exact LogicalJoin::GetColumnBindings() order.
    const vector<ColumnBinding> l_prime_pres_out =
        ApplyProjMapBindings(u_prime_out, new_l_pres_pm);
    vector<ColumnBinding> new_l_bindings;
    if (!l_is_outer) {
        new_l_bindings = l_prime_pres_out;
    } else {
        const vector<ColumnBinding> l_prime_other_out =
            ApplyProjMapBindings(b_vec, new_l_other_pm);
        if (l_pres_idx == 0u) {
            new_l_bindings = l_prime_pres_out;
            new_l_bindings.insert(new_l_bindings.end(), l_prime_other_out.begin(),
                                  l_prime_other_out.end());
        } else {
            new_l_bindings = l_prime_other_out;
            new_l_bindings.insert(new_l_bindings.end(), l_prime_pres_out.begin(),
                                  l_prime_pres_out.end());
        }
    }

    // 3. Validate order_matters & precompute parent_pos_map remapping BEFORE any mutation!
    vector<idx_t> remapped_parent_pm;
    const bool has_parent_pm = (parent_pos_map != nullptr && !parent_pos_map->empty());
    if (has_parent_pm) {
        std::unordered_map<uint64_t, idx_t> new_pos_lookup;
        new_pos_lookup.reserve(new_l_bindings.size());
        for (size_t j = 0u; j < new_l_bindings.size(); ++j) {
            if (!new_pos_lookup.insert(std::make_pair(PackBindingOj(new_l_bindings[j]),
                                                      static_cast<idx_t>(j)))
                     .second) {
                return false;
            }
        }
        remapped_parent_pm.reserve(parent_pos_map->size());
        for (size_t p = 0u; p < parent_pos_map->size(); ++p) {
            const idx_t old_idx = (*parent_pos_map)[p];
            if (old_idx >= old_u_bindings.size()) {
                return false;
            }
            std::unordered_map<uint64_t, idx_t>::const_iterator it =
                new_pos_lookup.find(PackBindingOj(old_u_bindings[old_idx]));
            if (it == new_pos_lookup.end()) {
                return false;
            }
            remapped_parent_pm.push_back(it->second);
        }
    } else if (order_matters) {
        if (mid_proj != nullptr || new_l_bindings != old_u_bindings) {
            return false;
        }
    }

    // --- ALL INVARIANTS VERIFIED: PERFORM ATOMIC TREE ROTATION ---

    // If eliding pure column-forwarding mid_proj, remap all references to mid_proj across plan.
    if (mid_proj != nullptr) {
        RemapBindingsInSubtreeOj(root_plan, p_to_orig, 0);
    }

    unique_ptr<LogicalOperator> l_owner;
    if (mid_proj != nullptr) {
        unique_ptr<LogicalOperator> proj_owner = std::move(U.children[u_l_idx]);
        l_owner = std::move(proj_owner->children[0]);
    } else if (mid_filter != nullptr) {
        unique_ptr<LogicalOperator> filt_owner = std::move(U.children[u_l_idx]);
        l_owner = std::move(filt_owner->children[0]);
        // Push the verified A-only infallible filter directly onto A.
        filt_owner->children[0] = std::move(l_owner->children[l_pres_idx]);
        filt_owner->ResolveOperatorTypes();
        l_owner->children[l_pres_idx] = std::move(filt_owner);
    } else {
        l_owner = std::move(U.children[u_l_idx]);
    }

    LogicalComparisonJoin &L_ref = l_owner->Cast<LogicalComparisonJoin>();
    unique_ptr<LogicalOperator> a_owner = std::move(L_ref.children[l_pres_idx]);
    U.children[u_l_idx] = std::move(a_owner);

    if (u_l_idx == 0u) {
        U.left_projection_map = std::move(new_u_a_pm);
        U.right_projection_map = std::move(new_u_c_pm);
    } else {
        U.right_projection_map = std::move(new_u_a_pm);
        U.left_projection_map = std::move(new_u_c_pm);
    }
    U.filter_pushdown.reset();
    U.join_stats.clear();
    U.types.clear();

    // Update estimated cardinalities cleanly for multi-way cascading pushdowns.
    idx_t new_u_card = static_cast<idx_t>(card_U);
    if (card_u_in > 0ULL && card_U <= card_u_in) {
        const double scaled =
            (static_cast<double>(card_A) * static_cast<double>(card_U)) /
            static_cast<double>(card_u_in);
        const uint64_t rounded = static_cast<uint64_t>(std::floor(scaled + 0.5));
        const uint64_t clamped =
            std::min<uint64_t>(card_A, std::max<uint64_t>(card_U == 0ULL ? 0ULL : 1ULL, rounded));
        new_u_card = static_cast<idx_t>(clamped);
    }
    U.estimated_cardinality = new_u_card;
    U.has_estimated_cardinality = true;

    unique_ptr<LogicalOperator> u_owner = std::move(u_node);
    L_ref.children[l_pres_idx] = std::move(u_owner);

    if (l_pres_idx == 0u) {
        L_ref.left_projection_map = std::move(new_l_pres_pm);
        L_ref.right_projection_map = std::move(new_l_other_pm);
    } else {
        L_ref.right_projection_map = std::move(new_l_pres_pm);
        L_ref.left_projection_map = std::move(new_l_other_pm);
    }
    L_ref.filter_pushdown.reset();
    L_ref.join_stats.clear();
    L_ref.types.clear();
    L_ref.estimated_cardinality = static_cast<idx_t>(card_U);
    L_ref.has_estimated_cardinality = true;

    u_node = std::move(l_owner);
    u_node->ResolveOperatorTypes();

    if (has_parent_pm) {
        *parent_pos_map = std::move(remapped_parent_pm);
    }

    ++pushed_out;

    // Cascade further if the newly pushed U' sits directly above another eligible outer/semi/anti
    // join inside A (e.g., nested LEFT JOIN chains).
    LogicalComparisonJoin &new_top = u_node->Cast<LogicalComparisonJoin>();
    vector<idx_t> &inner_pm =
        (l_pres_idx == 0u) ? new_top.left_projection_map : new_top.right_projection_map;
    const bool inner_order_matters =
        inner_pm.empty() ? (order_matters || has_parent_pm) : true;
    vector<idx_t> *inner_pm_ptr = inner_pm.empty() ? nullptr : &inner_pm;
    PushJoinBelowOuterJoinRec(context, root_plan, new_top.children[l_pres_idx],
                              inner_order_matters, inner_pm_ptr, pushed_out, depth + 1);
    return true;
}

void PushJoinBelowOuterJoinRec(ClientContext &context,
                               LogicalOperator &root_plan,
                               unique_ptr<LogicalOperator> &node,
                               bool order_matters,
                               vector<idx_t> *parent_pos_map,
                               uint32_t &pushed_out,
                               int depth) {
    if (!node || depth > kMaxWalkDepth) {
        return;
    }

    const size_t nch = node->children.size();
    std::vector<bool> child_order_matters(nch, true);
    std::vector<vector<idx_t> *> child_pos_map(nch, nullptr);
    const bool parent_has_pm = (parent_pos_map != nullptr && !parent_pos_map->empty());
    const bool node_has_unsafe_refs = OperatorHasUnsafeRefsOj(*node);

    switch (node->type) {
    case LogicalOperatorType::LOGICAL_PROJECTION:
    case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY:
        if (!node_has_unsafe_refs && nch >= 1u) {
            child_order_matters[0] = false;
        }
        break;
    case LogicalOperatorType::LOGICAL_FILTER: {
        LogicalFilter &flt = node->Cast<LogicalFilter>();
        if (nch >= 1u) {
            if (flt.projection_map.empty()) {
                child_order_matters[0] = order_matters;
            } else {
                child_order_matters[0] = true;
                child_pos_map[0] = &flt.projection_map;
            }
        }
        break;
    }
    case LogicalOperatorType::LOGICAL_ORDER_BY: {
        LogicalOrder &ord = node->Cast<LogicalOrder>();
        if (nch >= 1u) {
            if (ord.projection_map.empty()) {
                child_order_matters[0] = order_matters;
            } else {
                child_order_matters[0] = true;
                child_pos_map[0] = &ord.projection_map;
            }
        }
        break;
    }
    case LogicalOperatorType::LOGICAL_TOP_N:
    case LogicalOperatorType::LOGICAL_LIMIT:
        if (nch >= 1u) {
            child_order_matters[0] = order_matters;
        }
        break;
    case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
    case LogicalOperatorType::LOGICAL_ANY_JOIN:
    case LogicalOperatorType::LOGICAL_DELIM_JOIN:
    case LogicalOperatorType::LOGICAL_ASOF_JOIN: {
        LogicalJoin &lj = static_cast<LogicalJoin &>(*node);
        const bool pass_order = order_matters || parent_has_pm;
        if (nch >= 1u) {
            if (lj.left_projection_map.empty()) {
                child_order_matters[0] = pass_order;
            } else {
                child_order_matters[0] = true;
                child_pos_map[0] = &lj.left_projection_map;
            }
        }
        if (nch >= 2u) {
            if (lj.right_projection_map.empty()) {
                child_order_matters[1] = pass_order;
            } else {
                child_order_matters[1] = true;
                child_pos_map[1] = &lj.right_projection_map;
            }
        }
        break;
    }
    case LogicalOperatorType::LOGICAL_CROSS_PRODUCT: {
        const bool pass_order = order_matters || parent_has_pm;
        for (size_t i = 0u; i < nch; ++i) {
            child_order_matters[i] = pass_order;
        }
        break;
    }
    default:
        break;
    }

    for (size_t c = 0u; c < nch; ++c) {
        if (node->children[c]) {
            PushJoinBelowOuterJoinRec(context, root_plan, node->children[c],
                                      child_order_matters[c], child_pos_map[c], pushed_out,
                                      depth + 1);
        }
    }

    if (node->type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN) {
        return;
    }
    LogicalComparisonJoin &U = node->Cast<LogicalComparisonJoin>();
    if (!IsValidPlainComparisonJoin(U) || !IsSupportedUpperJoinType(U.join_type) ||
        JoinExprsVolatile(U)) {
        return;
    }

    if (U.join_type == JoinType::INNER) {
        if (!TryPushUpperJoinOneSide(context, root_plan, node, 0u, order_matters, parent_pos_map,
                                     pushed_out, depth)) {
            TryPushUpperJoinOneSide(context, root_plan, node, 1u, order_matters, parent_pos_map,
                                    pushed_out, depth);
        }
    } else if (U.join_type == JoinType::SEMI || U.join_type == JoinType::ANTI) {
        TryPushUpperJoinOneSide(context, root_plan, node, 0u, order_matters, parent_pos_map,
                                pushed_out, depth);
    } else if (U.join_type == JoinType::RIGHT_SEMI || U.join_type == JoinType::RIGHT_ANTI) {
        TryPushUpperJoinOneSide(context, root_plan, node, 1u, order_matters, parent_pos_map,
                                pushed_out, depth);
    }
}

class PushJoinBelowOuterJoinRule : public LogicalRule {
public:
    explicit PushJoinBelowOuterJoinRule(uint32_t *pushed_out) : pushed_out_(pushed_out) {}

    const char *Name() const override {
        return "PushJoinBelowOuterJoin";
    }

    bool Apply(ClientContext &context, unique_ptr<LogicalOperator> &plan) const override {
        if (!plan) {
            return false;
        }
        uint32_t local_pushed = 0u;
        PushJoinBelowOuterJoinRec(context, *plan, plan, /*order_matters=*/true,
                                  /*parent_pos_map=*/nullptr, local_pushed, 0);
        if (pushed_out_ != nullptr) {
            *pushed_out_ += local_pushed;
        }
        if (local_pushed > 0u && plan) {
            plan->ResolveOperatorTypes();
        }
        return local_pushed > 0u;
    }

private:
    uint32_t *pushed_out_;
};

} // namespace

unique_ptr<LogicalRule> MakeLeftJoinIsNullToAntiRule(uint32_t *rewritten_out) {
    return make_uniq<LeftJoinIsNullToAntiRule>(rewritten_out);
}

unique_ptr<LogicalRule> MakePushJoinBelowOuterJoinRule(uint32_t *pushed_out) {
    return make_uniq<PushJoinBelowOuterJoinRule>(pushed_out);
}

} // namespace tenzza
} // namespace duckdb
