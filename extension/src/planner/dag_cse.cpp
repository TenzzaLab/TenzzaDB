// SPDX-License-Identifier: Apache-2.0
// The quantile ranking and unary pipeline changes are licensed under LicenseRef-MITNAR-1.0.
// Plan-Scoped DAG CTE Structural Subtree Analysis, Aggregate-Superset Subsumption,
// and Deterministic Cross-Projection Expression CSE Hashing.
// Zero table/column/query hardcoding — 100% general relational AST equivalence.
// Strict -std=c++11.

#include "plan/exec_ir.hpp"
#include "plan/func_alias_canonical.hpp"
#include "planner/dag_cse_rollup.hpp"
#include "storage/tzdb_store.hpp"
#include "storage/tzdb_table_function.hpp"

#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/serializer/binary_serializer.hpp"
#include "duckdb/common/serializer/memory_stream.hpp"
#include "duckdb/function/table/table_scan.hpp"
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
#include "duckdb/planner/expression/bound_window_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace duckdb {
namespace tenzza {

namespace {

static const uint64_t kFnvOffsetBasis = 14695981039346656037ULL;
static const uint64_t kFnvPrime = 1099511628211ULL;
static const uint64_t kHeavyScanRowThreshold = 100000ULL;
static const size_t kMaxSubsumedAggUnionCount = 64u;
static const uint64_t kSubsumedGroupTagBit = (1ULL << 63);

uint64_t FnvMixByte(uint64_t h, uint8_t b) {
    h ^= static_cast<uint64_t>(b);
    return h * kFnvPrime;
}

uint64_t FnvMixU64(uint64_t h, uint64_t v) {
    for (int shift = 0; shift < 64; shift += 8) {
        h = FnvMixByte(h, static_cast<uint8_t>((v >> shift) & 0xFFULL));
    }
    return h;
}

uint64_t FnvMixStr(uint64_t h, const std::string &s) {
    h = FnvMixU64(h, static_cast<uint64_t>(s.size()));
    for (size_t i = 0u; i < s.size(); ++i) {
        h = FnvMixByte(h, static_cast<uint8_t>(s[i]));
    }
    return h;
}

uint64_t HashString64(const std::string &s) {
    uint64_t h = FnvMixStr(kFnvOffsetBasis, s);
    return (h == 0ULL) ? 1ULL : h;
}

uint64_t PackColumnBinding(const ColumnBinding &b) {
    return (static_cast<uint64_t>(b.table_index) << 32) ^ static_cast<uint64_t>(b.column_index);
}

bool IsVolatileOrUnsafeFuncName(const std::string &raw_name) {
    const std::string lname = StringUtil::Lower(raw_name);
    return lname == "random" || lname == "setseed" || lname == "nextval" || lname == "currval" ||
           lname == "uuid" || lname == "gen_random_uuid" || lname == "error" || lname == "now" ||
           lname == "current_timestamp" || lname == "transaction_timestamp" ||
           lname == "clock_timestamp" || lname == "timeofday" || lname == "current_date" ||
           lname == "current_time";
}

bool IsExprDeterministicAndCacheable(const Expression &expr, bool allow_agg_and_window, int depth) {
    if (depth > 96) {
        return false;
    }
    if (expr.IsVolatile() || expr.HasSubquery()) {
        return false;
    }
    const ExpressionClass cls = expr.GetExpressionClass();
    switch (cls) {
    case ExpressionClass::BOUND_PARAMETER:
    case ExpressionClass::BOUND_SUBQUERY:
    case ExpressionClass::BOUND_LAMBDA:
    case ExpressionClass::BOUND_LAMBDA_REF:
    case ExpressionClass::BOUND_UNNEST:
    case ExpressionClass::BOUND_DEFAULT:
        return false;
    case ExpressionClass::BOUND_AGGREGATE:
        if (!allow_agg_and_window) {
            return false;
        }
        break;
    case ExpressionClass::BOUND_WINDOW:
        if (!allow_agg_and_window) {
            return false;
        }
        break;
    case ExpressionClass::BOUND_COLUMN_REF: {
        const BoundColumnRefExpression &cr = expr.Cast<BoundColumnRefExpression>();
        if (cr.depth != 0) {
            return false;
        }
        return true;
    }
    case ExpressionClass::BOUND_FUNCTION: {
        const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
        if (IsVolatileOrUnsafeFuncName(fn.function.name)) {
            return false;
        }
        break;
    }
    default:
        break;
    }

    bool ok = true;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (ok && !IsExprDeterministicAndCacheable(child, allow_agg_and_window, depth + 1)) {
            ok = false;
        }
    });
    return ok;
}

bool HashBoundExprForCse(const Expression &expr, uint64_t &h, int depth) {
    if (depth > 96) {
        return false;
    }
    const ExpressionClass cls = expr.GetExpressionClass();
    h = FnvMixU64(h, static_cast<uint64_t>(cls));
    h = FnvMixU64(h, static_cast<uint64_t>(expr.GetExpressionType()));
    h = FnvMixStr(h, expr.return_type.ToString());

    switch (cls) {
    case ExpressionClass::BOUND_COLUMN_REF: {
        const BoundColumnRefExpression &cr = expr.Cast<BoundColumnRefExpression>();
        if (cr.depth != 0) {
            return false;
        }
        h = FnvMixU64(h, static_cast<uint64_t>(cr.binding.table_index));
        h = FnvMixU64(h, static_cast<uint64_t>(cr.binding.column_index));
        return true;
    }
    case ExpressionClass::BOUND_REF: {
        const BoundReferenceExpression &br = expr.Cast<BoundReferenceExpression>();
        h = FnvMixU64(h, static_cast<uint64_t>(br.index));
        return true;
    }
    case ExpressionClass::BOUND_CONSTANT: {
        const BoundConstantExpression &ce = expr.Cast<BoundConstantExpression>();
        h = FnvMixU64(h, ce.value.IsNull() ? 1ULL : 0ULL);
        h = FnvMixStr(h, ce.value.type().ToString());
        if (!ce.value.IsNull()) {
            h = FnvMixU64(h, static_cast<uint64_t>(ce.value.Hash()));
            h = FnvMixStr(h, ce.value.ToString());
        }
        return true;
    }
    case ExpressionClass::BOUND_FUNCTION: {
        const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
        if (IsVolatileOrUnsafeFuncName(fn.function.name)) {
            return false;
        }
        h = FnvMixStr(h, fn.function.catalog_name);
        h = FnvMixStr(h, fn.function.schema_name);
        h = FnvMixStr(h, fn.function.name);
        h = FnvMixStr(h, fn.function.extra_info);
        h = FnvMixU64(h, fn.is_operator ? 1ULL : 0ULL);
        if (fn.bind_info) {
            return false;
        }
        h = FnvMixU64(h, static_cast<uint64_t>(fn.function.arguments.size()));
        for (size_t i = 0u; i < fn.function.arguments.size(); ++i) {
            h = FnvMixStr(h, fn.function.arguments[i].ToString());
        }
        h = FnvMixU64(h, static_cast<uint64_t>(fn.children.size()));
        for (size_t i = 0u; i < fn.children.size(); ++i) {
            if (!fn.children[i] || !HashBoundExprForCse(*fn.children[i], h, depth + 1)) {
                return false;
            }
        }
        return true;
    }
    case ExpressionClass::BOUND_CAST: {
        const BoundCastExpression &ce = expr.Cast<BoundCastExpression>();
        h = FnvMixU64(h, ce.try_cast ? 1ULL : 0ULL);
        return ce.child && HashBoundExprForCse(*ce.child, h, depth + 1);
    }
    case ExpressionClass::BOUND_COMPARISON: {
        const BoundComparisonExpression &cmp = expr.Cast<BoundComparisonExpression>();
        return cmp.left && cmp.right && HashBoundExprForCse(*cmp.left, h, depth + 1) &&
               HashBoundExprForCse(*cmp.right, h, depth + 1);
    }
    case ExpressionClass::BOUND_CONJUNCTION: {
        const BoundConjunctionExpression &conj = expr.Cast<BoundConjunctionExpression>();
        h = FnvMixU64(h, static_cast<uint64_t>(conj.children.size()));
        for (size_t i = 0u; i < conj.children.size(); ++i) {
            if (!conj.children[i] || !HashBoundExprForCse(*conj.children[i], h, depth + 1)) {
                return false;
            }
        }
        return true;
    }
    case ExpressionClass::BOUND_OPERATOR: {
        const BoundOperatorExpression &op = expr.Cast<BoundOperatorExpression>();
        h = FnvMixU64(h, static_cast<uint64_t>(op.children.size()));
        for (size_t i = 0u; i < op.children.size(); ++i) {
            if (!op.children[i] || !HashBoundExprForCse(*op.children[i], h, depth + 1)) {
                return false;
            }
        }
        return true;
    }
    case ExpressionClass::BOUND_BETWEEN: {
        const BoundBetweenExpression &bt = expr.Cast<BoundBetweenExpression>();
        h = FnvMixU64(h, (bt.lower_inclusive ? 2ULL : 0ULL) | (bt.upper_inclusive ? 1ULL : 0ULL));
        return bt.input && bt.lower && bt.upper &&
               HashBoundExprForCse(*bt.input, h, depth + 1) &&
               HashBoundExprForCse(*bt.lower, h, depth + 1) &&
               HashBoundExprForCse(*bt.upper, h, depth + 1);
    }
    case ExpressionClass::BOUND_CASE: {
        const BoundCaseExpression &cs = expr.Cast<BoundCaseExpression>();
        h = FnvMixU64(h, static_cast<uint64_t>(cs.case_checks.size()));
        for (size_t i = 0u; i < cs.case_checks.size(); ++i) {
            if (!cs.case_checks[i].when_expr || !cs.case_checks[i].then_expr ||
                !HashBoundExprForCse(*cs.case_checks[i].when_expr, h, depth + 1) ||
                !HashBoundExprForCse(*cs.case_checks[i].then_expr, h, depth + 1)) {
                return false;
            }
        }
        return cs.else_expr && HashBoundExprForCse(*cs.else_expr, h, depth + 1);
    }
    default:
        return false;
    }
}

// Serializes an Expression canonically, mapping every BoundColumnRefExpression via
// `bind_to_slot` (or passing BoundReferenceExpression directly as S<idx>) so arbitrary
// DuckDB table_index numbers are normalized away.
bool CanonicalizeExprToString(const Expression &expr,
                              const std::unordered_map<uint64_t, uint32_t> *bind_to_slot,
                              std::ostringstream &oss,
                              int depth) {
    if (depth > 96) {
        return false;
    }
    if (expr.IsVolatile() || expr.HasSubquery()) {
        return false;
    }
    const ExpressionClass cls = expr.GetExpressionClass();
    oss << "(" << static_cast<int>(cls) << ":" << static_cast<int>(expr.GetExpressionType())
        << ":" << expr.return_type.ToString() << "|";

    switch (cls) {
    case ExpressionClass::BOUND_COLUMN_REF: {
        const BoundColumnRefExpression &cr = expr.Cast<BoundColumnRefExpression>();
        if (cr.depth != 0 || bind_to_slot == nullptr) {
            return false;
        }
        std::unordered_map<uint64_t, uint32_t>::const_iterator it =
            bind_to_slot->find(PackColumnBinding(cr.binding));
        if (it == bind_to_slot->end()) {
            return false;
        }
        oss << "S" << it->second << ")";
        return true;
    }
    case ExpressionClass::BOUND_REF: {
        const BoundReferenceExpression &br = expr.Cast<BoundReferenceExpression>();
        oss << "S" << br.index << ")";
        return true;
    }
    case ExpressionClass::BOUND_CONSTANT: {
        const BoundConstantExpression &ce = expr.Cast<BoundConstantExpression>();
        if (ce.value.IsNull()) {
            oss << "NULL:" << ce.value.type().ToString() << ")";
        } else {
            oss << "C:" << ce.value.type().ToString() << ":" << ce.value.ToString() << ")";
        }
        return true;
    }
    case ExpressionClass::BOUND_FUNCTION: {
        const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
        if (IsVolatileOrUnsafeFuncName(fn.function.name)) {
            return false;
        }
        oss << "FN:" << fn.function.catalog_name << "." << fn.function.schema_name << "."
            << fn.function.name << ":" << fn.function.extra_info << ":"
            << (fn.is_operator ? 1 : 0) << ":" << (fn.bind_info ? 1 : 0) << "[";
        for (size_t i = 0u; i < fn.children.size(); ++i) {
            if (i > 0u) {
                oss << ",";
            }
            if (!fn.children[i] ||
                !CanonicalizeExprToString(*fn.children[i], bind_to_slot, oss, depth + 1)) {
                return false;
            }
        }
        oss << "])";
        return true;
    }
    case ExpressionClass::BOUND_CAST: {
        const BoundCastExpression &ce = expr.Cast<BoundCastExpression>();
        oss << "CAST:" << (ce.try_cast ? 1 : 0) << ":";
        if (!ce.child || !CanonicalizeExprToString(*ce.child, bind_to_slot, oss, depth + 1)) {
            return false;
        }
        oss << ")";
        return true;
    }
    case ExpressionClass::BOUND_COMPARISON: {
        const BoundComparisonExpression &cmp = expr.Cast<BoundComparisonExpression>();
        if (!cmp.left || !cmp.right ||
            !CanonicalizeExprToString(*cmp.left, bind_to_slot, oss, depth + 1)) {
            return false;
        }
        oss << ",";
        if (!CanonicalizeExprToString(*cmp.right, bind_to_slot, oss, depth + 1)) {
            return false;
        }
        oss << ")";
        return true;
    }
    case ExpressionClass::BOUND_CONJUNCTION: {
        const BoundConjunctionExpression &conj = expr.Cast<BoundConjunctionExpression>();
        std::vector<std::string> parts;
        parts.reserve(conj.children.size());
        for (size_t i = 0u; i < conj.children.size(); ++i) {
            if (!conj.children[i]) {
                return false;
            }
            std::ostringstream sub;
            if (!CanonicalizeExprToString(*conj.children[i], bind_to_slot, sub, depth + 1)) {
                return false;
            }
            parts.push_back(sub.str());
        }
        // Conjunctions (AND/OR) are commutative for deterministic subexpressions.
        std::sort(parts.begin(), parts.end());
        for (size_t i = 0u; i < parts.size(); ++i) {
            if (i > 0u) {
                oss << ",";
            }
            oss << parts[i];
        }
        oss << ")";
        return true;
    }
    case ExpressionClass::BOUND_OPERATOR: {
        const BoundOperatorExpression &op = expr.Cast<BoundOperatorExpression>();
        oss << "OP[";
        for (size_t i = 0u; i < op.children.size(); ++i) {
            if (i > 0u) {
                oss << ",";
            }
            if (!op.children[i] ||
                !CanonicalizeExprToString(*op.children[i], bind_to_slot, oss, depth + 1)) {
                return false;
            }
        }
        oss << "])";
        return true;
    }
    case ExpressionClass::BOUND_BETWEEN: {
        const BoundBetweenExpression &bt = expr.Cast<BoundBetweenExpression>();
        oss << "BTW:" << (bt.lower_inclusive ? 1 : 0) << ":" << (bt.upper_inclusive ? 1 : 0) << ":";
        if (!bt.input || !bt.lower || !bt.upper ||
            !CanonicalizeExprToString(*bt.input, bind_to_slot, oss, depth + 1)) {
            return false;
        }
        oss << ",";
        if (!CanonicalizeExprToString(*bt.lower, bind_to_slot, oss, depth + 1)) {
            return false;
        }
        oss << ",";
        if (!CanonicalizeExprToString(*bt.upper, bind_to_slot, oss, depth + 1)) {
            return false;
        }
        oss << ")";
        return true;
    }
    case ExpressionClass::BOUND_CASE: {
        const BoundCaseExpression &cs = expr.Cast<BoundCaseExpression>();
        oss << "CASE[";
        for (size_t i = 0u; i < cs.case_checks.size(); ++i) {
            if (!cs.case_checks[i].when_expr || !cs.case_checks[i].then_expr) {
                return false;
            }
            if (i > 0u) {
                oss << ";";
            }
            if (!CanonicalizeExprToString(*cs.case_checks[i].when_expr, bind_to_slot, oss,
                                          depth + 1)) {
                return false;
            }
            oss << "->";
            if (!CanonicalizeExprToString(*cs.case_checks[i].then_expr, bind_to_slot, oss,
                                          depth + 1)) {
                return false;
            }
        }
        oss << ";ELSE=";
        if (!cs.else_expr ||
            !CanonicalizeExprToString(*cs.else_expr, bind_to_slot, oss, depth + 1)) {
            return false;
        }
        oss << "])";
        return true;
    }
    case ExpressionClass::BOUND_AGGREGATE: {
        const BoundAggregateExpression &ba = expr.Cast<BoundAggregateExpression>();
        // DuckDB erases quantile arguments at bind time. Include their
        // original types, order and full precision in the aggregate identity.
        const auto name = CanonicalFuncName(ba);
        if (ba.bind_info && (name == "quantile" || name == "quantile_disc" || name == "quantile_cont")) {
            if (!ba.function.serialize) return false;
            try {
                MemoryStream stream;
                BinarySerializer writer(stream);
                writer.Begin();
                ba.function.serialize(writer, ba.bind_info, ba.function);
                writer.End();
                oss << "Q" << stream.GetPosition() << ":";
                oss.write(reinterpret_cast<const char *>(stream.GetData()), stream.GetPosition());
            } catch (...) { return false; }
        }
        oss << "AGG:" << ba.function.name << ":" << static_cast<int>(ba.aggr_type) << ":"
            << (ba.bind_info ? 1 : 0) << "[";
        for (size_t i = 0u; i < ba.children.size(); ++i) {
            if (i > 0u) {
                oss << ",";
            }
            if (!ba.children[i] ||
                !CanonicalizeExprToString(*ba.children[i], bind_to_slot, oss, depth + 1)) {
                return false;
            }
        }
        oss << "]";
        if (ba.filter) {
            oss << ";FLT=";
            if (!CanonicalizeExprToString(*ba.filter, bind_to_slot, oss, depth + 1)) {
                return false;
            }
        }
        if (ba.order_bys && !ba.order_bys->orders.empty()) {
            oss << ";ORD=[";
            for (size_t i = 0u; i < ba.order_bys->orders.size(); ++i) {
                const BoundOrderByNode &ord = ba.order_bys->orders[i];
                if (i > 0u) {
                    oss << ",";
                }
                oss << static_cast<int>(ord.type) << ":" << static_cast<int>(ord.null_order) << ":";
                if (!ord.expression ||
                    !CanonicalizeExprToString(*ord.expression, bind_to_slot, oss, depth + 1)) {
                    return false;
                }
            }
            oss << "]";
        }
        oss << ")";
        return true;
    }
    case ExpressionClass::BOUND_WINDOW: {
        const BoundWindowExpression &bw = expr.Cast<BoundWindowExpression>();
        oss << "WIN:" << (bw.aggregate ? bw.aggregate->name : std::string()) << ":"
            << (bw.ignore_nulls ? 1 : 0) << ":" << (bw.distinct ? 1 : 0) << ":"
            << static_cast<int>(bw.start) << ":" << static_cast<int>(bw.end) << ":"
            << static_cast<int>(bw.exclude_clause) << ":" << (bw.bind_info ? 1 : 0) << ";C=[";
        for (size_t i = 0u; i < bw.children.size(); ++i) {
            if (i > 0u) {
                oss << ",";
            }
            if (!bw.children[i] ||
                !CanonicalizeExprToString(*bw.children[i], bind_to_slot, oss, depth + 1)) {
                return false;
            }
        }
        oss << "];P=[";
        for (size_t i = 0u; i < bw.partitions.size(); ++i) {
            if (i > 0u) {
                oss << ",";
            }
            if (!bw.partitions[i] ||
                !CanonicalizeExprToString(*bw.partitions[i], bind_to_slot, oss, depth + 1)) {
                return false;
            }
        }
        oss << "];O=[";
        for (size_t i = 0u; i < bw.orders.size(); ++i) {
            if (i > 0u) {
                oss << ",";
            }
            oss << static_cast<int>(bw.orders[i].type) << ":"
                << static_cast<int>(bw.orders[i].null_order) << ":";
            if (!bw.orders[i].expression ||
                !CanonicalizeExprToString(*bw.orders[i].expression, bind_to_slot, oss, depth + 1)) {
                return false;
            }
        }
        oss << "]";
        if (bw.filter_expr) {
            oss << ";F=";
            if (!CanonicalizeExprToString(*bw.filter_expr, bind_to_slot, oss, depth + 1)) {
                return false;
            }
        }
        if (bw.start_expr) {
            oss << ";SE=";
            if (!CanonicalizeExprToString(*bw.start_expr, bind_to_slot, oss, depth + 1)) {
                return false;
            }
        }
        if (bw.end_expr) {
            oss << ";EE=";
            if (!CanonicalizeExprToString(*bw.end_expr, bind_to_slot, oss, depth + 1)) {
                return false;
            }
        }
        if (bw.offset_expr) {
            oss << ";OFF=";
            if (!CanonicalizeExprToString(*bw.offset_expr, bind_to_slot, oss, depth + 1)) {
                return false;
            }
        }
        if (bw.default_expr) {
            oss << ";DEF=";
            if (!CanonicalizeExprToString(*bw.default_expr, bind_to_slot, oss, depth + 1)) {
                return false;
            }
        }
        if (!bw.arg_orders.empty()) {
            oss << ";AO=[";
            for (size_t i = 0u; i < bw.arg_orders.size(); ++i) {
                if (i > 0u) {
                    oss << ",";
                }
                oss << static_cast<int>(bw.arg_orders[i].type) << ":"
                    << static_cast<int>(bw.arg_orders[i].null_order) << ":";
                if (!bw.arg_orders[i].expression ||
                    !CanonicalizeExprToString(*bw.arg_orders[i].expression, bind_to_slot, oss,
                                              depth + 1)) {
                    return false;
                }
            }
            oss << "]";
        }
        oss << ")";
        return true;
    }
    default:
        return false;
    }
}

// Verifies FunctionData equality across two structurally matched expressions to prevent
// any false sharing when bind_info carries hidden state.
bool VerifyExprBindInfoEquivalent(const Expression &a, const Expression &b, int depth) {
    if (depth > 96) {
        return false;
    }
    if (a.GetExpressionClass() != b.GetExpressionClass() ||
        a.GetExpressionType() != b.GetExpressionType() ||
        a.return_type != b.return_type) {
        return false;
    }
    switch (a.GetExpressionClass()) {
    case ExpressionClass::BOUND_FUNCTION: {
        const BoundFunctionExpression &fa = a.Cast<BoundFunctionExpression>();
        const BoundFunctionExpression &fb = b.Cast<BoundFunctionExpression>();
        if (!FunctionData::Equals(fa.bind_info.get(), fb.bind_info.get()) ||
            fa.children.size() != fb.children.size()) {
            return false;
        }
        for (size_t i = 0u; i < fa.children.size(); ++i) {
            if (!fa.children[i] || !fb.children[i] ||
                !VerifyExprBindInfoEquivalent(*fa.children[i], *fb.children[i], depth + 1)) {
                return false;
            }
        }
        return true;
    }
    case ExpressionClass::BOUND_AGGREGATE: {
        const BoundAggregateExpression &aa = a.Cast<BoundAggregateExpression>();
        const BoundAggregateExpression &ab = b.Cast<BoundAggregateExpression>();
        if (!FunctionData::Equals(aa.bind_info.get(), ab.bind_info.get()) ||
            aa.children.size() != ab.children.size() ||
            (aa.filter != nullptr) != (ab.filter != nullptr)) {
            return false;
        }
        for (size_t i = 0u; i < aa.children.size(); ++i) {
            if (!aa.children[i] || !ab.children[i] ||
                !VerifyExprBindInfoEquivalent(*aa.children[i], *ab.children[i], depth + 1)) {
                return false;
            }
        }
        if (aa.filter && !VerifyExprBindInfoEquivalent(*aa.filter, *ab.filter, depth + 1)) {
            return false;
        }
        return true;
    }
    case ExpressionClass::BOUND_WINDOW: {
        const BoundWindowExpression &wa = a.Cast<BoundWindowExpression>();
        const BoundWindowExpression &wb = b.Cast<BoundWindowExpression>();
        if (!FunctionData::Equals(wa.bind_info.get(), wb.bind_info.get()) ||
            wa.children.size() != wb.children.size() ||
            wa.partitions.size() != wb.partitions.size() ||
            wa.orders.size() != wb.orders.size()) {
            return false;
        }
        for (size_t i = 0u; i < wa.children.size(); ++i) {
            if (!wa.children[i] || !wb.children[i] ||
                !VerifyExprBindInfoEquivalent(*wa.children[i], *wb.children[i], depth + 1)) {
                return false;
            }
        }
        for (size_t i = 0u; i < wa.partitions.size(); ++i) {
            if (!wa.partitions[i] || !wb.partitions[i] ||
                !VerifyExprBindInfoEquivalent(*wa.partitions[i], *wb.partitions[i], depth + 1)) {
                return false;
            }
        }
        for (size_t i = 0u; i < wa.orders.size(); ++i) {
            if (!wa.orders[i].expression || !wb.orders[i].expression ||
                !VerifyExprBindInfoEquivalent(*wa.orders[i].expression, *wb.orders[i].expression,
                                              depth + 1)) {
                return false;
            }
        }
        return true;
    }
    case ExpressionClass::BOUND_CAST: {
        const BoundCastExpression &ca = a.Cast<BoundCastExpression>();
        const BoundCastExpression &cb = b.Cast<BoundCastExpression>();
        return ca.try_cast == cb.try_cast && ca.child && cb.child &&
               VerifyExprBindInfoEquivalent(*ca.child, *cb.child, depth + 1);
    }
    case ExpressionClass::BOUND_COMPARISON: {
        const BoundComparisonExpression &ca = a.Cast<BoundComparisonExpression>();
        const BoundComparisonExpression &cb = b.Cast<BoundComparisonExpression>();
        return ca.left && cb.left && ca.right && cb.right &&
               VerifyExprBindInfoEquivalent(*ca.left, *cb.left, depth + 1) &&
               VerifyExprBindInfoEquivalent(*ca.right, *cb.right, depth + 1);
    }
    case ExpressionClass::BOUND_OPERATOR: {
        const BoundOperatorExpression &oa = a.Cast<BoundOperatorExpression>();
        const BoundOperatorExpression &ob = b.Cast<BoundOperatorExpression>();
        if (oa.children.size() != ob.children.size()) {
            return false;
        }
        for (size_t i = 0u; i < oa.children.size(); ++i) {
            if (!oa.children[i] || !ob.children[i] ||
                !VerifyExprBindInfoEquivalent(*oa.children[i], *ob.children[i], depth + 1)) {
                return false;
            }
        }
        return true;
    }
    case ExpressionClass::BOUND_BETWEEN: {
        const BoundBetweenExpression &ba = a.Cast<BoundBetweenExpression>();
        const BoundBetweenExpression &bb = b.Cast<BoundBetweenExpression>();
        return ba.input && bb.input && ba.lower && bb.lower && ba.upper && bb.upper &&
               VerifyExprBindInfoEquivalent(*ba.input, *bb.input, depth + 1) &&
               VerifyExprBindInfoEquivalent(*ba.lower, *bb.lower, depth + 1) &&
               VerifyExprBindInfoEquivalent(*ba.upper, *bb.upper, depth + 1);
    }
    case ExpressionClass::BOUND_CASE: {
        const BoundCaseExpression &ca = a.Cast<BoundCaseExpression>();
        const BoundCaseExpression &cb = b.Cast<BoundCaseExpression>();
        if (ca.case_checks.size() != cb.case_checks.size() || !ca.else_expr || !cb.else_expr) {
            return false;
        }
        for (size_t i = 0u; i < ca.case_checks.size(); ++i) {
            if (!ca.case_checks[i].when_expr || !cb.case_checks[i].when_expr ||
                !ca.case_checks[i].then_expr || !cb.case_checks[i].then_expr ||
                !VerifyExprBindInfoEquivalent(*ca.case_checks[i].when_expr,
                                              *cb.case_checks[i].when_expr, depth + 1) ||
                !VerifyExprBindInfoEquivalent(*ca.case_checks[i].then_expr,
                                              *cb.case_checks[i].then_expr, depth + 1)) {
                return false;
            }
        }
        return VerifyExprBindInfoEquivalent(*ca.else_expr, *cb.else_expr, depth + 1);
    }
    default:
        return true;
    }
}

bool VerifyNodeSubtreeExactBindInfo(const ExecNode &a, const ExecNode &b, int depth) {
    if (depth > 128) {
        return false;
    }
    if (a.kind != b.kind || a.children.size() != b.children.size() ||
        a.output_types.size() != b.output_types.size() ||
        a.expressions.size() != b.expressions.size() ||
        a.groups.size() != b.groups.size() ||
        a.orders.size() != b.orders.size() ||
        a.join_conditions.size() != b.join_conditions.size()) {
        return false;
    }
    for (size_t i = 0u; i < a.output_types.size(); ++i) {
        if (a.output_types[i] != b.output_types[i]) {
            return false;
        }
    }
    if (a.kind == ExecNodeKind::DIRECT_STORAGE_SCAN) {
        if (!FunctionData::Equals(a.direct_storage.bind_data.get(),
                                  b.direct_storage.bind_data.get())) {
            return false;
        }
    }
    if (a.kind == ExecNodeKind::SEQ_SCAN) {
        if (a.table_function.name != b.table_function.name) {
            return false;
        }
        if (!FunctionData::Equals(a.bind_data.get(), b.bind_data.get())) {
            return false;
        }
    }
    for (size_t i = 0u; i < a.expressions.size(); ++i) {
        if ((a.expressions[i] != nullptr) != (b.expressions[i] != nullptr)) {
            return false;
        }
        if (a.expressions[i] &&
            !VerifyExprBindInfoEquivalent(*a.expressions[i], *b.expressions[i], 0)) {
            return false;
        }
    }
    for (size_t i = 0u; i < a.groups.size(); ++i) {
        if ((a.groups[i] != nullptr) != (b.groups[i] != nullptr)) {
            return false;
        }
        if (a.groups[i] && !VerifyExprBindInfoEquivalent(*a.groups[i], *b.groups[i], 0)) {
            return false;
        }
    }
    for (size_t i = 0u; i < a.orders.size(); ++i) {
        if ((a.orders[i].expression != nullptr) != (b.orders[i].expression != nullptr)) {
            return false;
        }
        if (a.orders[i].expression &&
            !VerifyExprBindInfoEquivalent(*a.orders[i].expression, *b.orders[i].expression, 0)) {
            return false;
        }
    }
    for (size_t i = 0u; i < a.join_conditions.size(); ++i) {
        if (!a.join_conditions[i].left || !b.join_conditions[i].left ||
            !a.join_conditions[i].right || !b.join_conditions[i].right ||
            !VerifyExprBindInfoEquivalent(*a.join_conditions[i].left, *b.join_conditions[i].left,
                                          0) ||
            !VerifyExprBindInfoEquivalent(*a.join_conditions[i].right, *b.join_conditions[i].right,
                                          0)) {
            return false;
        }
    }
    if ((a.join_predicate != nullptr) != (b.join_predicate != nullptr)) {
        return false;
    }
    if (a.join_predicate && !VerifyExprBindInfoEquivalent(*a.join_predicate, *b.join_predicate, 0)) {
        return false;
    }
    for (size_t c = 0u; c < a.children.size(); ++c) {
        if (!a.children[c] || !b.children[c] ||
            !VerifyNodeSubtreeExactBindInfo(*a.children[c], *b.children[c], depth + 1)) {
            return false;
        }
    }
    return true;
}

bool IdentifyScanTable(const ExecNode &scan, std::string &table_id_out, uint64_t &est_rows_out) {
    table_id_out.clear();
    est_rows_out = scan.has_estimated_cardinality ? scan.estimated_cardinality : 0ULL;
    if (scan.kind == ExecNodeKind::SEQ_SCAN) {
        if (!scan.bind_data) {
            return false;
        }
        std::shared_ptr<TzdbTableHandle> tz = GetTzdbHandleFromBindData(scan.bind_data.get());
        if (tz) {
            std::ostringstream oss;
            oss << "TZDB:" << tz->table_hash() << ":" << tz->total_rows() << ":" << tz->num_cols();
            table_id_out = oss.str();
            if (est_rows_out == 0ULL) {
                est_rows_out = tz->total_rows();
            }
            return true;
        }
        if (scan.table_function.name == "seq_scan") {
            const TableScanBindData &bind = scan.bind_data->Cast<TableScanBindData>();
            if (!bind.table.IsDuckTable()) {
                return false;
            }
            const uintptr_t ptr =
                reinterpret_cast<uintptr_t>(&bind.table.Cast<DuckTableEntry>());
            std::ostringstream oss;
            oss << "DUCK:" << static_cast<uint64_t>(ptr);
            table_id_out = oss.str();
            return true;
        }
        return false;
    }
    if (scan.kind == ExecNodeKind::DIRECT_STORAGE_SCAN) {
        if (!scan.direct_storage.bind_data) {
            return false;
        }
        std::ostringstream oss;
        oss << "DIR:" << scan.direct_storage.function_name << ":"
            << static_cast<int>(scan.direct_storage.expected_backend) << ":";
        for (size_t i = 0u; i < scan.direct_storage.names.size(); ++i) {
            if (i > 0u) {
                oss << ",";
            }
            oss << scan.direct_storage.names[i];
        }
        table_id_out = oss.str();
        return true;
    }
    return false;
}

bool AppendCanonicalTableFilters(const ExecNode &scan,
                                 const TableFilterSet *filters,
                                 const vector<ColumnIndex> &col_ids,
                                 const vector<LogicalType> &returned_types,
                                 std::vector<std::string> &out_preds) {
    if (!filters) {
        return true;
    }
    std::shared_ptr<TzdbTableHandle> tz =
        (scan.kind == ExecNodeKind::SEQ_SCAN && scan.bind_data)
            ? GetTzdbHandleFromBindData(scan.bind_data.get())
            : std::shared_ptr<TzdbTableHandle>();
    for (std::map<idx_t, unique_ptr<TableFilter>>::const_iterator it = filters->filters.begin();
         it != filters->filters.end(); ++it) {
        if (!it->second) {
            continue;
        }
        const idx_t rel_col = it->first;
        if (rel_col >= col_ids.size()) {
            return false;
        }
        const ColumnIndex &ci = col_ids[rel_col];
        if (ci.IsVirtualColumn() || !ci.GetChildIndexes().empty()) {
            return false;
        }
        const idx_t phys = ci.GetPrimaryIndex();
        LogicalType ftype = LogicalType::INVALID;
        if (phys < returned_types.size()) {
            ftype = returned_types[phys];
        } else if (tz && phys < tz->num_cols()) {
            ftype = tz->duckdb_types()[static_cast<size_t>(phys)];
        } else {
            return false;
        }
        unique_ptr<Expression> ref = make_uniq<BoundReferenceExpression>(ftype, phys);
        unique_ptr<Expression> fe = it->second->ToExpression(*ref);
        if (!fe || fe->IsVolatile()) {
            return false;
        }
        std::ostringstream oss;
        if (!CanonicalizeExprToString(*fe, nullptr, oss, 0)) {
            return false;
        }
        out_preds.push_back("TF:" + oss.str());
    }
    return true;
}

struct NodeSigInfo {
    const ExecNode *node;
    bool eligible;
    bool has_heavy_descendant;
    uint64_t est_scan_rows;
    std::string canonical_sig;
    uint64_t sig_hash;
    std::unordered_map<uint64_t, uint32_t> binding_to_slot;
    uint32_t dfs_order;

    NodeSigInfo()
        : node(nullptr),
          eligible(false),
          has_heavy_descendant(false),
          est_scan_rows(0ULL),
          sig_hash(0ULL),
          dfs_order(0u) {}
};

bool IsIntrinsicallyHeavyKind(ExecNodeKind kind) {
    switch (kind) {
    case ExecNodeKind::AGGREGATE:
    case ExecNodeKind::WINDOW:
    case ExecNodeKind::COMPARISON_JOIN:
    case ExecNodeKind::ANY_JOIN:
    case ExecNodeKind::CROSS_PRODUCT:
    case ExecNodeKind::ORDER_BY:
    case ExecNodeKind::TOP_N:
    case ExecNodeKind::DISTINCT:
    case ExecNodeKind::SET_OP:
        return true;
    default:
        return false;
    }
}

bool IsEligibleHeavyExactShare(const NodeSigInfo &info) {
    if (!info.eligible || info.node == nullptr) {
        return false;
    }
    const ExecNodeKind k = info.node->kind;
    if (IsIntrinsicallyHeavyKind(k)) {
        return true;
    }
    if (k == ExecNodeKind::FILTER || k == ExecNodeKind::PROJECTION) {
        return info.has_heavy_descendant || info.est_scan_rows >= kHeavyScanRowThreshold;
    }
    if (k == ExecNodeKind::SEQ_SCAN || k == ExecNodeKind::DIRECT_STORAGE_SCAN) {
        return info.est_scan_rows >= kHeavyScanRowThreshold;
    }
    return false;
}

void BuildNodeSigRecursive(const ExecNode &node,
                           std::unordered_map<const ExecNode *, NodeSigInfo> &sig_map,
                           std::vector<const ExecNode *> &preorder,
                           uint32_t &dfs_counter,
                           int depth) {
    preorder.push_back(&node);
    const uint32_t my_order = dfs_counter++;

    for (size_t c = 0u; c < node.children.size(); ++c) {
        if (node.children[c]) {
            BuildNodeSigRecursive(*node.children[c], sig_map, preorder, dfs_counter, depth + 1);
        }
    }

    NodeSigInfo info;
    info.node = &node;
    info.dfs_order = my_order;
    if (depth > 128) {
        sig_map[&node] = info;
        return;
    }

    for (size_t i = 0u; i < node.output_bindings.size(); ++i) {
        info.binding_to_slot[PackColumnBinding(node.output_bindings[i])] =
            static_cast<uint32_t>(i);
    }

    bool children_ok = true;
    for (size_t c = 0u; c < node.children.size(); ++c) {
        if (!node.children[c]) {
            children_ok = false;
            continue;
        }
        const NodeSigInfo &ci = sig_map[node.children[c].get()];
        if (!ci.eligible) {
            children_ok = false;
        }
        if (ci.has_heavy_descendant || IsIntrinsicallyHeavyKind(node.children[c]->kind)) {
            info.has_heavy_descendant = true;
        }
        info.est_scan_rows = std::max<uint64_t>(info.est_scan_rows, ci.est_scan_rows);
    }

    // Disallow sharing any subtree containing DELIM_GET, DELIM_JOIN, MATERIALIZED_CTE, or CTE_REF.
    if (node.kind == ExecNodeKind::DELIM_GET || node.kind == ExecNodeKind::DELIM_JOIN ||
        node.kind == ExecNodeKind::MATERIALIZED_CTE || node.kind == ExecNodeKind::CTE_REF ||
        !children_ok) {
        sig_map[&node] = info;
        return;
    }

    std::ostringstream oss;
    oss << "K" << static_cast<int>(node.kind) << "|OT=[";
    for (size_t i = 0u; i < node.output_types.size(); ++i) {
        if (i > 0u) {
            oss << ",";
        }
        oss << node.output_types[i].ToString();
    }
    oss << "]|";

    switch (node.kind) {
    case ExecNodeKind::SEQ_SCAN:
    case ExecNodeKind::DIRECT_STORAGE_SCAN: {
        std::string table_id;
        uint64_t scan_rows = 0ULL;
        if (!IdentifyScanTable(node, table_id, scan_rows)) {
            sig_map[&node] = info;
            return;
        }
        info.est_scan_rows = std::max<uint64_t>(info.est_scan_rows, scan_rows);
        oss << "TBL=" << table_id << ";COLS=[";
        const bool use_proj = !node.projection_ids.empty();
        const size_t n_out = use_proj ? node.projection_ids.size() : node.column_ids.size();
        for (size_t i = 0u; i < n_out; ++i) {
            const idx_t rel = use_proj ? node.projection_ids[i] : static_cast<idx_t>(i);
            if (rel >= node.column_ids.size()) {
                sig_map[&node] = info;
                return;
            }
            const ColumnIndex &ci = node.column_ids[rel];
            if (i > 0u) {
                oss << ",";
            }
            if (ci.IsRowIdColumn()) {
                oss << "ROWID";
            } else if (ci.IsEmptyColumn()) {
                oss << "EMPTY";
            } else if (ci.IsVirtualColumn() || !ci.GetChildIndexes().empty()) {
                sig_map[&node] = info;
                return;
            } else {
                oss << ci.GetPrimaryIndex();
            }
        }
        oss << "];F=[";
        std::vector<std::string> preds;
        if (node.kind == ExecNodeKind::SEQ_SCAN) {
            if (!AppendCanonicalTableFilters(node, node.table_filters.get(), node.column_ids,
                                             node.scan_returned_types, preds)) {
                sig_map[&node] = info;
                return;
            }
        } else {
            if (!AppendCanonicalTableFilters(node, node.direct_storage.table_filters.get(),
                                             node.direct_storage.column_ids,
                                             node.direct_storage.returned_types, preds)) {
                sig_map[&node] = info;
                return;
            }
        }
        for (size_t i = 0u; i < node.expressions.size(); ++i) {
            if (!node.expressions[i]) {
                continue;
            }
            std::ostringstream es;
            if (!CanonicalizeExprToString(*node.expressions[i], &info.binding_to_slot, es, 0)) {
                sig_map[&node] = info;
                return;
            }
            preds.push_back("SE:" + es.str());
        }
        std::sort(preds.begin(), preds.end());
        for (size_t i = 0u; i < preds.size(); ++i) {
            if (i > 0u) {
                oss << ";";
            }
            oss << preds[i];
        }
        oss << "]";
        info.eligible = true;
        break;
    }

    case ExecNodeKind::DUMMY_SCAN:
    case ExecNodeKind::EMPTY_RESULT:
        info.eligible = true;
        break;

    case ExecNodeKind::FILTER: {
        if (node.children.size() != 1u) {
            sig_map[&node] = info;
            return;
        }
        const NodeSigInfo &ch = sig_map[node.children[0].get()];
        oss << "CH=" << ch.canonical_sig << ";PM=[";
        for (size_t i = 0u; i < node.projection_map.size(); ++i) {
            if (i > 0u) {
                oss << ",";
            }
            oss << node.projection_map[i];
        }
        oss << "];E=[";
        std::vector<std::string> preds;
        preds.reserve(node.expressions.size());
        for (size_t i = 0u; i < node.expressions.size(); ++i) {
            if (!node.expressions[i]) {
                sig_map[&node] = info;
                return;
            }
            std::ostringstream es;
            if (!CanonicalizeExprToString(*node.expressions[i], &ch.binding_to_slot, es, 0)) {
                sig_map[&node] = info;
                return;
            }
            preds.push_back(es.str());
        }
        std::sort(preds.begin(), preds.end());
        for (size_t i = 0u; i < preds.size(); ++i) {
            if (i > 0u) {
                oss << ";";
            }
            oss << preds[i];
        }
        oss << "]";
        if (node.has_qualify_topk) {
            oss << ";QT=" << static_cast<int>(node.qualify_func_kind) << ":" << node.qualify_k
                << ":" << (node.qualify_strict_lt ? 1 : 0);
        }
        info.eligible = true;
        break;
    }

    case ExecNodeKind::PROJECTION: {
        if (node.children.size() != 1u || node.is_scalar_subquery_error_guard) {
            sig_map[&node] = info;
            return;
        }
        const NodeSigInfo &ch = sig_map[node.children[0].get()];
        oss << "CH=" << ch.canonical_sig << ";E=[";
        for (size_t i = 0u; i < node.expressions.size(); ++i) {
            if (i > 0u) {
                oss << ",";
            }
            if (!node.expressions[i] ||
                !CanonicalizeExprToString(*node.expressions[i], &ch.binding_to_slot, oss, 0)) {
                sig_map[&node] = info;
                return;
            }
        }
        oss << "]";
        info.eligible = true;
        break;
    }

    case ExecNodeKind::AGGREGATE: {
        if (node.children.size() != 1u) {
            sig_map[&node] = info;
            return;
        }
        const NodeSigInfo &ch = sig_map[node.children[0].get()];
        oss << "CH=" << ch.canonical_sig << ";G=[";
        for (size_t g = 0u; g < node.groups.size(); ++g) {
            if (g > 0u) {
                oss << ",";
            }
            if (!node.groups[g] ||
                !CanonicalizeExprToString(*node.groups[g], &ch.binding_to_slot, oss, 0)) {
                sig_map[&node] = info;
                return;
            }
        }
        oss << "];A=[";
        for (size_t a = 0u; a < node.expressions.size(); ++a) {
            if (a > 0u) {
                oss << ",";
            }
            if (!node.expressions[a] ||
                !CanonicalizeExprToString(*node.expressions[a], &ch.binding_to_slot, oss, 0)) {
                sig_map[&node] = info;
                return;
            }
            if (a < node.extended_agg_specs.size()) {
                const ExecExtendedAggSpec &sp = node.extended_agg_specs[a];
                oss << "#" << static_cast<int>(sp.agg_op) << ":" << (sp.is_distinct ? 1 : 0);
                if (sp.is_quantile) {
                    oss << ":Q" << sp.quantile_q << ":" << (sp.quantile_desc ? 1 : 0);
                }
            }
        }
        oss << "];GS=[";
        for (size_t s = 0u; s < node.grouping_sets.size(); ++s) {
            if (s > 0u) {
                oss << ";";
            }
            std::vector<idx_t> sorted_gs(node.grouping_sets[s].begin(),
                                         node.grouping_sets[s].end());
            std::sort(sorted_gs.begin(), sorted_gs.end());
            for (size_t k = 0u; k < sorted_gs.size(); ++k) {
                if (k > 0u) {
                    oss << ",";
                }
                oss << sorted_gs[k];
            }
        }
        oss << "];GF=[";
        for (size_t f = 0u; f < node.grouping_functions.size(); ++f) {
            if (f > 0u) {
                oss << ";";
            }
            for (size_t k = 0u; k < node.grouping_functions[f].size(); ++k) {
                if (k > 0u) {
                    oss << ",";
                }
                oss << node.grouping_functions[f][k];
            }
        }
        oss << "]";
        info.eligible = true;
        break;
    }

    case ExecNodeKind::WINDOW: {
        if (node.children.size() != 1u) {
            sig_map[&node] = info;
            return;
        }
        const NodeSigInfo &ch = sig_map[node.children[0].get()];
        oss << "CH=" << ch.canonical_sig << ";W=[";
        for (size_t i = 0u; i < node.expressions.size(); ++i) {
            if (i > 0u) {
                oss << ",";
            }
            if (!node.expressions[i] ||
                !CanonicalizeExprToString(*node.expressions[i], &ch.binding_to_slot, oss, 0)) {
                sig_map[&node] = info;
                return;
            }
        }
        oss << "]";
        info.eligible = true;
        break;
    }

    case ExecNodeKind::COMPARISON_JOIN:
    case ExecNodeKind::ANY_JOIN:
    case ExecNodeKind::CROSS_PRODUCT: {
        if (node.children.size() != 2u) {
            sig_map[&node] = info;
            return;
        }
        const NodeSigInfo &lhs = sig_map[node.children[0].get()];
        const NodeSigInfo &rhs = sig_map[node.children[1].get()];
        std::unordered_map<uint64_t, uint32_t> combined = lhs.binding_to_slot;
        const uint32_t l_cnt = static_cast<uint32_t>(node.children[0]->output_bindings.size());
        for (std::unordered_map<uint64_t, uint32_t>::const_iterator it =
                 rhs.binding_to_slot.begin();
             it != rhs.binding_to_slot.end(); ++it) {
            combined[it->first] = l_cnt + it->second;
        }
        oss << "JT=" << static_cast<int>(node.join_type) << ";L=" << lhs.canonical_sig
            << ";R=" << rhs.canonical_sig << ";LP=[";
        for (size_t i = 0u; i < node.left_projection_map.size(); ++i) {
            if (i > 0u) {
                oss << ",";
            }
            oss << node.left_projection_map[i];
        }
        oss << "];RP=[";
        for (size_t i = 0u; i < node.right_projection_map.size(); ++i) {
            if (i > 0u) {
                oss << ",";
            }
            oss << node.right_projection_map[i];
        }
        oss << "];JC=[";
        for (size_t i = 0u; i < node.join_conditions.size(); ++i) {
            if (i > 0u) {
                oss << ",";
            }
            oss << static_cast<int>(node.join_conditions[i].comparison) << ":";
            if (!node.join_conditions[i].left || !node.join_conditions[i].right ||
                !CanonicalizeExprToString(*node.join_conditions[i].left, &lhs.binding_to_slot, oss,
                                          0)) {
                sig_map[&node] = info;
                return;
            }
            oss << "=";
            if (!CanonicalizeExprToString(*node.join_conditions[i].right, &rhs.binding_to_slot, oss,
                                          0)) {
                sig_map[&node] = info;
                return;
            }
        }
        oss << "]";
        if (node.join_predicate) {
            oss << ";JP=";
            if (!CanonicalizeExprToString(*node.join_predicate, &combined, oss, 0)) {
                sig_map[&node] = info;
                return;
            }
        }
        info.eligible = true;
        break;
    }

    case ExecNodeKind::ORDER_BY:
    case ExecNodeKind::TOP_N: {
        if (node.children.size() != 1u) {
            sig_map[&node] = info;
            return;
        }
        const NodeSigInfo &ch = sig_map[node.children[0].get()];
        oss << "CH=" << ch.canonical_sig << ";PM=[";
        for (size_t i = 0u; i < node.projection_map.size(); ++i) {
            if (i > 0u) {
                oss << ",";
            }
            oss << node.projection_map[i];
        }
        oss << "];ORD=[";
        for (size_t i = 0u; i < node.orders.size(); ++i) {
            if (i > 0u) {
                oss << ",";
            }
            oss << static_cast<int>(node.orders[i].type) << ":"
                << static_cast<int>(node.orders[i].null_order) << ":";
            if (!node.orders[i].expression ||
                !CanonicalizeExprToString(*node.orders[i].expression, &ch.binding_to_slot, oss,
                                          0)) {
                sig_map[&node] = info;
                return;
            }
        }
        oss << "];LIM=" << (node.has_limit ? 1 : 0) << ":" << node.limit_val
            << ";OFF=" << (node.has_offset ? 1 : 0) << ":" << node.offset_val;
        info.eligible = true;
        break;
    }

    case ExecNodeKind::LIMIT: {
        if (node.children.size() != 1u) {
            sig_map[&node] = info;
            return;
        }
        const NodeSigInfo &ch = sig_map[node.children[0].get()];
        oss << "CH=" << ch.canonical_sig << ";LIM=" << (node.has_limit ? 1 : 0) << ":"
            << node.limit_val << ";OFF=" << (node.has_offset ? 1 : 0) << ":" << node.offset_val;
        if (!node.expressions.empty()) {
            oss << ";E=[";
            for (size_t i = 0u; i < node.expressions.size(); ++i) {
                if (i > 0u) {
                    oss << ",";
                }
                if (!node.expressions[i]) {
                    oss << "<null>";
                } else {
                    oss << node.expressions[i]->return_type.ToString() << ":";
                    if (!CanonicalizeExprToString(*node.expressions[i], &ch.binding_to_slot, oss,
                                                  0)) {
                        sig_map[&node] = info;
                        return;
                    }
                }
            }
            oss << "]";
        }
        info.eligible = true;
        break;
    }

    case ExecNodeKind::DISTINCT: {
        if (node.children.size() != 1u) {
            sig_map[&node] = info;
            return;
        }
        const NodeSigInfo &ch = sig_map[node.children[0].get()];
        oss << "CH=" << ch.canonical_sig << ";D=[";
        for (size_t i = 0u; i < node.expressions.size(); ++i) {
            if (i > 0u) {
                oss << ",";
            }
            if (!node.expressions[i] ||
                !CanonicalizeExprToString(*node.expressions[i], &ch.binding_to_slot, oss, 0)) {
                sig_map[&node] = info;
                return;
            }
        }
        oss << "];ORD=[";
        for (size_t i = 0u; i < node.orders.size(); ++i) {
            if (i > 0u) {
                oss << ",";
            }
            oss << static_cast<int>(node.orders[i].type) << ":"
                << static_cast<int>(node.orders[i].null_order) << ":";
            if (!node.orders[i].expression ||
                !CanonicalizeExprToString(*node.orders[i].expression, &ch.binding_to_slot, oss,
                                          0)) {
                sig_map[&node] = info;
                return;
            }
        }
        oss << "]";
        info.eligible = true;
        break;
    }

    case ExecNodeKind::SET_OP: {
        if (node.children.size() != 2u) {
            sig_map[&node] = info;
            return;
        }
        const NodeSigInfo &lhs = sig_map[node.children[0].get()];
        const NodeSigInfo &rhs = sig_map[node.children[1].get()];
        oss << "SO=" << static_cast<int>(node.original_type) << ":" << (node.setop_all ? 1 : 0)
            << ";L=" << lhs.canonical_sig << ";R=" << rhs.canonical_sig;
        info.eligible = true;
        break;
    }

    default:
        // CHUNK_GET / EXPRESSION_GET are tiny inline tables; skip caching them.
        sig_map[&node] = info;
        return;
    }

    info.canonical_sig = oss.str();
    info.sig_hash = HashString64(info.canonical_sig);
    sig_map[&node] = info;
}

void MarkSubtreeDead(const ExecNode &node, std::unordered_set<const ExecNode *> &dead) {
    dead.insert(&node);
    for (size_t c = 0u; c < node.children.size(); ++c) {
        if (node.children[c]) {
            MarkSubtreeDead(*node.children[c], dead);
        }
    }
}

void MarkDescendantsDead(const ExecNode &node, std::unordered_set<const ExecNode *> &dead) {
    for (size_t c = 0u; c < node.children.size(); ++c) {
        if (node.children[c]) {
            MarkSubtreeDead(*node.children[c], dead);
        }
    }
}

// Rewrites an Expression by substituting each BoundColumnRefExpression / BoundReferenceExpression
// with a deep copy from `slot_exprs` (used for base-scan row-domain inlining in agg subsumption).
bool InlineExprWithSlotExprs(unique_ptr<Expression> &expr_ptr,
                             const std::unordered_map<uint64_t, uint32_t> &bind_to_slot,
                             const std::vector<unique_ptr<Expression>> &slot_exprs,
                             int depth) {
    if (depth > 96 || !expr_ptr || expr_ptr->IsVolatile() || expr_ptr->HasSubquery()) {
        return false;
    }
    const ExpressionClass cls = expr_ptr->GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr_ptr->Cast<BoundColumnRefExpression>();
        if (cr.depth != 0) {
            return false;
        }
        std::unordered_map<uint64_t, uint32_t>::const_iterator it =
            bind_to_slot.find(PackColumnBinding(cr.binding));
        if (it == bind_to_slot.end() || it->second >= slot_exprs.size() ||
            !slot_exprs[it->second]) {
            return false;
        }
        expr_ptr = slot_exprs[it->second]->Copy();
        return true;
    }
    if (cls == ExpressionClass::BOUND_REF) {
        const BoundReferenceExpression &br = expr_ptr->Cast<BoundReferenceExpression>();
        if (br.index >= slot_exprs.size() || !slot_exprs[br.index]) {
            return false;
        }
        expr_ptr = slot_exprs[br.index]->Copy();
        return true;
    }
    if (cls == ExpressionClass::BOUND_PARAMETER || cls == ExpressionClass::BOUND_SUBQUERY ||
        cls == ExpressionClass::BOUND_LAMBDA || cls == ExpressionClass::BOUND_LAMBDA_REF ||
        cls == ExpressionClass::BOUND_UNNEST || cls == ExpressionClass::BOUND_DEFAULT) {
        return false;
    }
    if (cls == ExpressionClass::BOUND_FUNCTION) {
        const BoundFunctionExpression &fn = expr_ptr->Cast<BoundFunctionExpression>();
        if (IsVolatileOrUnsafeFuncName(fn.function.name)) {
            return false;
        }
    }
    bool ok = true;
    ExpressionIterator::EnumerateChildren(*expr_ptr, [&](unique_ptr<Expression> &child) {
        if (ok && !InlineExprWithSlotExprs(child, bind_to_slot, slot_exprs, depth + 1)) {
            ok = false;
        }
    });
    return ok;
}

// Attempts Mode 1 (single-table row-domain through optional FILTER/PROJECTION -> SEQ_SCAN)
// so branches with different column-pruned scan lists still match on identical (table + filters + groups).
bool ExtractBaseScanAggProfile(const ExecNode &agg_node, AggSubsumptionProfile &out) {
    std::vector<const ExecNode *> chain;
    const ExecNode *cur = agg_node.children[0].get();
    while (cur != nullptr && chain.size() < 6u &&
           (cur->kind == ExecNodeKind::FILTER || cur->kind == ExecNodeKind::PROJECTION)) {
        if (cur->children.size() != 1u || !cur->children[0]) {
            return false;
        }
        if (cur->kind == ExecNodeKind::PROJECTION && cur->is_scalar_subquery_error_guard) {
            return false;
        }
        if (cur->kind == ExecNodeKind::FILTER && cur->has_qualify_topk) {
            return false;
        }
        chain.push_back(cur);
        cur = cur->children[0].get();
    }
    if (!cur || cur->kind != ExecNodeKind::SEQ_SCAN || !cur->table_function.projection_pushdown) {
        return false;
    }
    const ExecNode &scan = *cur;
    std::string table_id;
    uint64_t scan_rows = 0ULL;
    if (!IdentifyScanTable(scan, table_id, scan_rows)) {
        return false;
    }
    (void)scan_rows;

    const bool use_proj = !scan.projection_ids.empty();
    const size_t n_scan_out = scan.output_bindings.size();
    if (n_scan_out == 0u || scan.output_types.size() != n_scan_out) {
        return false;
    }

    std::vector<unique_ptr<Expression>> cur_slot_exprs;
    cur_slot_exprs.reserve(n_scan_out);
    std::unordered_map<uint64_t, uint32_t> cur_bind_to_slot;
    for (size_t i = 0u; i < n_scan_out; ++i) {
        const idx_t rel = use_proj ? scan.projection_ids[i] : static_cast<idx_t>(i);
        if (rel >= scan.column_ids.size()) {
            return false;
        }
        const ColumnIndex &ci = scan.column_ids[rel];
        if (ci.IsEmptyColumn()) {
            cur_slot_exprs.push_back(nullptr);
            continue;
        }
        if (ci.IsVirtualColumn() || ci.IsRowIdColumn() || !ci.GetChildIndexes().empty()) {
            return false;
        }
        const idx_t phys = ci.GetPrimaryIndex();
        if (phys >= scan.scan_returned_types.size()) {
            return false;
        }
        cur_slot_exprs.push_back(
            make_uniq<BoundReferenceExpression>(scan.scan_returned_types[phys], phys));
        cur_bind_to_slot[PackColumnBinding(scan.output_bindings[i])] = static_cast<uint32_t>(i);
    }

    std::vector<std::string> filter_sigs;
    if (!AppendCanonicalTableFilters(scan, scan.table_filters.get(), scan.column_ids,
                                     scan.scan_returned_types, filter_sigs)) {
        return false;
    }
    for (size_t i = 0u; i < scan.expressions.size(); ++i) {
        if (!scan.expressions[i]) {
            continue;
        }
        unique_ptr<Expression> cp = scan.expressions[i]->Copy();
        if (!InlineExprWithSlotExprs(cp, cur_bind_to_slot, cur_slot_exprs, 0)) {
            return false;
        }
        std::ostringstream fs;
        if (!CanonicalizeExprToString(*cp, nullptr, fs, 0)) {
            return false;
        }
        filter_sigs.push_back("F:" + fs.str());
    }

    // Walk upward from scan through intermediate FILTER / PROJECTION nodes.
    for (size_t idx = chain.size(); idx > 0u; --idx) {
        const ExecNode &stage = *chain[idx - 1u];
        if (stage.kind == ExecNodeKind::FILTER) {
            for (size_t e = 0u; e < stage.expressions.size(); ++e) {
                if (!stage.expressions[e]) {
                    return false;
                }
                unique_ptr<Expression> cp = stage.expressions[e]->Copy();
                if (!InlineExprWithSlotExprs(cp, cur_bind_to_slot, cur_slot_exprs, 0)) {
                    return false;
                }
                std::ostringstream fs;
                if (!CanonicalizeExprToString(*cp, nullptr, fs, 0)) {
                    return false;
                }
                filter_sigs.push_back("F:" + fs.str());
            }
            if (!stage.projection_map.empty()) {
                std::vector<unique_ptr<Expression>> next_slots;
                next_slots.reserve(stage.projection_map.size());
                for (size_t p = 0u; p < stage.projection_map.size(); ++p) {
                    const idx_t src = stage.projection_map[p];
                    if (src >= cur_slot_exprs.size() || !cur_slot_exprs[src]) {
                        return false;
                    }
                    next_slots.push_back(cur_slot_exprs[src]->Copy());
                }
                cur_slot_exprs = std::move(next_slots);
            }
            if (stage.output_bindings.size() != cur_slot_exprs.size()) {
                return false;
            }
            cur_bind_to_slot.clear();
            for (size_t i = 0u; i < stage.output_bindings.size(); ++i) {
                cur_bind_to_slot[PackColumnBinding(stage.output_bindings[i])] =
                    static_cast<uint32_t>(i);
            }
        } else if (stage.kind == ExecNodeKind::PROJECTION) {
            if (stage.expressions.size() != stage.output_bindings.size()) {
                return false;
            }
            std::vector<unique_ptr<Expression>> next_slots;
            next_slots.reserve(stage.expressions.size());
            for (size_t e = 0u; e < stage.expressions.size(); ++e) {
                if (!stage.expressions[e]) {
                    return false;
                }
                unique_ptr<Expression> cp = stage.expressions[e]->Copy();
                if (!InlineExprWithSlotExprs(cp, cur_bind_to_slot, cur_slot_exprs, 0)) {
                    return false;
                }
                next_slots.push_back(std::move(cp));
            }
            cur_slot_exprs = std::move(next_slots);
            cur_bind_to_slot.clear();
            for (size_t i = 0u; i < stage.output_bindings.size(); ++i) {
                cur_bind_to_slot[PackColumnBinding(stage.output_bindings[i])] =
                    static_cast<uint32_t>(i);
            }
        }
    }

    std::sort(filter_sigs.begin(), filter_sigs.end());

    // Canonicalize group expressions and aggregate expressions in terms of base physical columns.
    out.group_sigs.clear();
    out.canon_groups.clear();
    out.group_sigs.reserve(agg_node.groups.size());
    out.canon_groups.reserve(agg_node.groups.size());
    for (size_t g = 0u; g < agg_node.groups.size(); ++g) {
        if (!agg_node.groups[g]) {
            return false;
        }
        unique_ptr<Expression> cp = agg_node.groups[g]->Copy();
        if (!InlineExprWithSlotExprs(cp, cur_bind_to_slot, cur_slot_exprs, 0)) {
            return false;
        }
        std::ostringstream gs;
        if (!CanonicalizeExprToString(*cp, nullptr, gs, 0)) {
            return false;
        }
        out.group_sigs.push_back(gs.str());
        out.canon_groups.push_back(std::move(cp));
    }

    out.agg_sigs.clear();
    out.canon_aggs.clear();
    out.agg_sigs.reserve(agg_node.expressions.size());
    out.canon_aggs.reserve(agg_node.expressions.size());
    for (size_t a = 0u; a < agg_node.expressions.size(); ++a) {
        if (!agg_node.expressions[a] ||
            agg_node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
            return false;
        }
        const BoundAggregateExpression &ba =
            agg_node.expressions[a]->Cast<BoundAggregateExpression>();
        if (ba.filter || (ba.order_bys && !ba.order_bys->orders.empty())) {
            return false;
        }
        unique_ptr<Expression> cp = agg_node.expressions[a]->Copy();
        if (!InlineExprWithSlotExprs(cp, cur_bind_to_slot, cur_slot_exprs, 0)) {
            return false;
        }
        std::ostringstream as;
        if (!CanonicalizeExprToString(*cp, nullptr, as, 0)) {
            return false;
        }
        if (a < agg_node.extended_agg_specs.size()) {
            const ExecExtendedAggSpec &sp = agg_node.extended_agg_specs[a];
            as << "#" << static_cast<int>(sp.agg_op) << ":" << (sp.is_distinct ? 1 : 0);
            if (sp.is_quantile) {
                as << ":Q" << sp.quantile_q << ":" << (sp.quantile_desc ? 1 : 0);
            }
        }
        out.agg_sigs.push_back(as.str());
        out.canon_aggs.push_back(std::move(cp));
    }

    std::ostringstream dkey_oss;
    dkey_oss << "SUB_BASE|" << table_id << "|F=[";
    for (size_t i = 0u; i < filter_sigs.size(); ++i) {
        if (i > 0u) {
            dkey_oss << ";";
        }
        dkey_oss << filter_sigs[i];
    }
    dkey_oss << "]";
    const std::string dom_key = dkey_oss.str();

    std::ostringstream key;
    key << dom_key << "|G=[";
    for (size_t g = 0u; g < out.group_sigs.size(); ++g) {
        if (g > 0u) {
            key << ",";
        }
        key << out.group_sigs[g];
    }
    key << "]";

    out.agg_node = &agg_node;
    out.is_base_scan_mode = true;
    out.domain_key = dom_key;
    out.domain_and_groups_key = key.str();
    out.valid = true;
    return true;
}

// Mode 2 fallback: aggregate subsumption over any identical child subtree (e.g. JOIN / WINDOW).
bool ExtractChildSigAggProfile(const ExecNode &agg_node,
                               const NodeSigInfo &child_sig,
                               AggSubsumptionProfile &out) {
    if (!child_sig.eligible || !agg_node.children[0]) {
        return false;
    }
    out.group_sigs.clear();
    out.canon_groups.clear();
    out.group_sigs.reserve(agg_node.groups.size());
    out.canon_groups.reserve(agg_node.groups.size());
    for (size_t g = 0u; g < agg_node.groups.size(); ++g) {
        if (!agg_node.groups[g]) {
            return false;
        }
        std::ostringstream gs;
        if (!CanonicalizeExprToString(*agg_node.groups[g], &child_sig.binding_to_slot, gs, 0)) {
            return false;
        }
        out.group_sigs.push_back(gs.str());
        out.canon_groups.push_back(agg_node.groups[g]->Copy());
    }

    out.agg_sigs.clear();
    out.canon_aggs.clear();
    out.agg_sigs.reserve(agg_node.expressions.size());
    out.canon_aggs.reserve(agg_node.expressions.size());
    for (size_t a = 0u; a < agg_node.expressions.size(); ++a) {
        if (!agg_node.expressions[a] ||
            agg_node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
            return false;
        }
        const BoundAggregateExpression &ba =
            agg_node.expressions[a]->Cast<BoundAggregateExpression>();
        if (ba.filter || (ba.order_bys && !ba.order_bys->orders.empty())) {
            return false;
        }
        std::ostringstream as;
        if (!CanonicalizeExprToString(*agg_node.expressions[a], &child_sig.binding_to_slot, as,
                                      0)) {
            return false;
        }
        if (a < agg_node.extended_agg_specs.size()) {
            const ExecExtendedAggSpec &sp = agg_node.extended_agg_specs[a];
            as << "#" << static_cast<int>(sp.agg_op) << ":" << (sp.is_distinct ? 1 : 0);
            if (sp.is_quantile) {
                as << ":Q" << sp.quantile_q << ":" << (sp.quantile_desc ? 1 : 0);
            }
        }
        out.agg_sigs.push_back(as.str());
        out.canon_aggs.push_back(agg_node.expressions[a]->Copy());
    }

    const std::string dom_key = "SUB_CH|" + child_sig.canonical_sig;
    std::ostringstream key;
    key << dom_key << "|G=[";
    for (size_t g = 0u; g < out.group_sigs.size(); ++g) {
        if (g > 0u) {
            key << ",";
        }
        key << out.group_sigs[g];
    }
    key << "]";

    out.agg_node = &agg_node;
    out.is_base_scan_mode = false;
    out.domain_key = dom_key;
    out.domain_and_groups_key = key.str();
    out.valid = true;
    return true;
}

bool IsAggEligibleForSubsumption(const ExecNode &node) {
    if (node.kind != ExecNodeKind::AGGREGATE || node.children.size() != 1u || !node.children[0]) {
        return false;
    }
    if (node.has_agg_filters || node.has_grouping_sets || !node.grouping_functions.empty() ||
        node.grouping_sets.size() > 1u) {
        return false;
    }
    if (node.output_bindings.size() != node.groups.size() + node.expressions.size() ||
        node.output_types.size() != node.output_bindings.size() ||
        node.extended_agg_specs.size() != node.expressions.size()) {
        return false;
    }
    for (size_t a = 0u; a < node.extended_agg_specs.size(); ++a) {
        if (node.extended_agg_specs[a].has_filter || node.extended_agg_specs[a].has_order_arg) {
            return false;
        }
    }
    return true;
}

} // namespace

bool DagCseVerifyExprBindInfoEquivalent(const Expression &a, const Expression &b, int depth) {
    return VerifyExprBindInfoEquivalent(a, b, depth);
}

bool DagCseVerifyNodeSubtreeExactBindInfo(const ExecNode &a, const ExecNode &b, int depth) {
    return VerifyNodeSubtreeExactBindInfo(a, b, depth);
}

uint64_t ComputePlanScopedExprCseKey(const Expression &expr) {
    const ExpressionClass cls = expr.GetExpressionClass();
    // Skip trivial leaf column refs and constants (already zero-copy / O(1)).
    if (cls == ExpressionClass::BOUND_COLUMN_REF || cls == ExpressionClass::BOUND_REF ||
        cls == ExpressionClass::BOUND_CONSTANT || cls == ExpressionClass::BOUND_DEFAULT) {
        return 0ULL;
    }
    if (!IsExprDeterministicAndCacheable(expr, false, 0)) {
        return 0ULL;
    }
    uint64_t h = kFnvOffsetBasis;
    if (!HashBoundExprForCse(expr, h, 0)) {
        return 0ULL;
    }
    return (h == 0ULL) ? 1ULL : h;
}

DagCtePlanSummary AnalyzeExecTreeForDagCte(const ExecNode &root) {
    // Sharing requires two branches. In a unary pipeline every ancestor
    // contains its sole input, and no two aggregates have the same input domain.
    const ExecNode *node = &root;
    while (node->children.size() == 1u && node->children[0]) node = node->children[0].get();
    if (node->children.empty()) return DagCtePlanSummary{};
    DagCtePlanSummary summary;
    std::unordered_map<const ExecNode *, NodeSigInfo> sig_map;
    std::vector<const ExecNode *> preorder;
    uint32_t dfs_counter = 0u;
    BuildNodeSigRecursive(root, sig_map, preorder, dfs_counter, 0);

    // Group eligible nodes by exact canonical signature (preserving DFS preorder).
    std::unordered_map<std::string, std::vector<const ExecNode *>> exact_buckets;
    for (size_t i = 0u; i < preorder.size(); ++i) {
        const ExecNode *n = preorder[i];
        const NodeSigInfo &info = sig_map[n];
        if (IsEligibleHeavyExactShare(info)) {
            exact_buckets[info.canonical_sig].push_back(n);
        }
    }

    std::unordered_set<const ExecNode *> dead_nodes;
    std::unordered_set<const ExecNode *> bound_nodes;

    // Pass 1: Top-down maximal exact sharing for operators ABOVE aggregates
    // (WINDOW, JOIN, ORDER_BY, TOP_N, DISTINCT, SET_OP, and heavy FILTER/PROJECTION wrapping them).
    for (size_t i = 0u; i < preorder.size(); ++i) {
        const ExecNode *n = preorder[i];
        if (dead_nodes.count(n) != 0u || bound_nodes.count(n) != 0u) {
            continue;
        }
        if (n->kind == ExecNodeKind::AGGREGATE || n->kind == ExecNodeKind::SEQ_SCAN ||
            n->kind == ExecNodeKind::DIRECT_STORAGE_SCAN) {
            continue;
        }
        const NodeSigInfo &info = sig_map[n];
        if (!IsEligibleHeavyExactShare(info)) {
            continue;
        }
        if ((n->kind == ExecNodeKind::FILTER || n->kind == ExecNodeKind::PROJECTION) &&
            !info.has_heavy_descendant) {
            continue;
        }

        std::unordered_map<std::string, std::vector<const ExecNode *>>::const_iterator bit =
            exact_buckets.find(info.canonical_sig);
        if (bit == exact_buckets.end() || bit->second.size() < 2u) {
            continue;
        }

        std::vector<const ExecNode *> live_members;
        for (size_t m = 0u; m < bit->second.size(); ++m) {
            const ExecNode *cand = bit->second[m];
            if (dead_nodes.count(cand) != 0u || bound_nodes.count(cand) != 0u) {
                continue;
            }
            if (live_members.empty() ||
                VerifyNodeSubtreeExactBindInfo(*live_members[0], *cand, 0)) {
                live_members.push_back(cand);
            }
        }
        if (live_members.size() < 2u) {
            continue;
        }

        uint64_t gkey = info.sig_hash & (~kSubsumedGroupTagBit);
        if (gkey == 0ULL) {
            gkey = 1ULL;
        }
        ++summary.shared_groups;
        summary.shared_consumers += static_cast<uint32_t>(live_members.size());
        for (size_t m = 0u; m < live_members.size(); ++m) {
            DagSubtreeBinding b;
            b.group_key = gkey;
            b.superset_template = nullptr;
            summary.bindings[live_members[m]] = b;
            bound_nodes.insert(live_members[m]);
            // Copies 1..k-1 will hit the cache and never execute their children.
            if (m > 0u) {
                MarkDescendantsDead(*live_members[m], dead_nodes);
            }
        }
    }

    // Pass 2: Aggregate-Superset Subsumption across all remaining live AGGREGATE nodes.
    std::vector<AggSubsumptionProfile> agg_profiles;
    std::unordered_map<std::string, std::vector<size_t>> agg_groups;
    for (size_t i = 0u; i < preorder.size(); ++i) {
        const ExecNode *n = preorder[i];
        if (dead_nodes.count(n) != 0u || bound_nodes.count(n) != 0u) {
            continue;
        }
        if (!IsAggEligibleForSubsumption(*n)) {
            continue;
        }
        AggSubsumptionProfile prof;
        bool ok = ExtractBaseScanAggProfile(*n, prof);
        if (!ok) {
            const NodeSigInfo &ch_info = sig_map[n->children[0].get()];
            ok = ExtractChildSigAggProfile(*n, ch_info, prof);
        }
        if (!ok || !prof.valid) {
            continue;
        }
        const size_t pidx = agg_profiles.size();
        agg_profiles.push_back(std::move(prof));
        agg_groups[agg_profiles[pidx].domain_and_groups_key].push_back(pidx);
    }

    // Iterate groups in deterministic DFS order using `agg_profiles`.
    std::unordered_set<std::string> handled_agg_keys;
    for (size_t p = 0u; p < agg_profiles.size(); ++p) {
        const std::string &dkey = agg_profiles[p].domain_and_groups_key;
        if (handled_agg_keys.count(dkey) != 0u) {
            continue;
        }
        handled_agg_keys.insert(dkey);

        const std::vector<size_t> &raw_members = agg_groups[dkey];
        if (raw_members.size() < 2u) {
            continue;
        }

        // Verify exact group expression bind_info equivalence against member 0.
        std::vector<size_t> members;
        const AggSubsumptionProfile &anchor = agg_profiles[raw_members[0]];
        for (size_t m = 0u; m < raw_members.size(); ++m) {
            const AggSubsumptionProfile &cand = agg_profiles[raw_members[m]];
            if (dead_nodes.count(cand.agg_node) != 0u || bound_nodes.count(cand.agg_node) != 0u) {
                continue;
            }
            if (cand.canon_groups.size() != anchor.canon_groups.size()) {
                continue;
            }
            bool groups_ok = true;
            for (size_t g = 0u; g < anchor.canon_groups.size(); ++g) {
                if (!VerifyExprBindInfoEquivalent(*anchor.canon_groups[g], *cand.canon_groups[g],
                                                  0)) {
                    groups_ok = false;
                    break;
                }
            }
            if (!groups_ok) {
                continue;
            }
            if (!anchor.is_base_scan_mode &&
                !VerifyNodeSubtreeExactBindInfo(*anchor.agg_node->children[0],
                                                *cand.agg_node->children[0], 0)) {
                continue;
            }
            members.push_back(raw_members[m]);
        }
        if (members.size() < 2u) {
            continue;
        }

        // Check whether all members have identical aggregate lists in the exact same order.
        const AggSubsumptionProfile &first = agg_profiles[members[0]];
        bool all_exact_same = true;
        for (size_t m = 1u; m < members.size(); ++m) {
            const AggSubsumptionProfile &cand = agg_profiles[members[m]];
            if (cand.agg_sigs != first.agg_sigs ||
                cand.agg_node->output_types != first.agg_node->output_types) {
                all_exact_same = false;
                break;
            }
            for (size_t a = 0u; a < first.canon_aggs.size(); ++a) {
                if (!VerifyExprBindInfoEquivalent(*first.canon_aggs[a], *cand.canon_aggs[a], 0)) {
                    all_exact_same = false;
                    break;
                }
            }
            if (!all_exact_same) {
                break;
            }
        }

        if (all_exact_same) {
            std::ostringstream ek;
            ek << dkey << "|EXACT_AGG|" << first.agg_sigs.size();
            for (size_t a = 0u; a < first.agg_sigs.size(); ++a) {
                ek << "|" << first.agg_sigs[a];
            }
            uint64_t gkey = HashString64(ek.str()) & (~kSubsumedGroupTagBit);
            if (gkey == 0ULL) {
                gkey = 1ULL;
            }
            ++summary.shared_groups;
            summary.shared_consumers += static_cast<uint32_t>(members.size());
            for (size_t m = 0u; m < members.size(); ++m) {
                const ExecNode *anode = agg_profiles[members[m]].agg_node;
                DagSubtreeBinding b;
                b.group_key = gkey;
                b.superset_template = nullptr;
                summary.bindings[anode] = b;
                bound_nodes.insert(anode);
                if (m > 0u) {
                    MarkDescendantsDead(*anode, dead_nodes);
                }
            }
            continue;
        }

        // Build deduplicated union of aggregates across all members in this subsumed group.
        struct UniqueAggSlot {
            std::string sig;
            const Expression *rep_expr;
        };
        std::vector<UniqueAggSlot> union_aggs;
        std::vector<std::vector<size_t>> member_agg_to_union(members.size());
        bool union_ok = true;

        for (size_t m = 0u; m < members.size() && union_ok; ++m) {
            const AggSubsumptionProfile &prof = agg_profiles[members[m]];
            member_agg_to_union[m].reserve(prof.agg_sigs.size());
            for (size_t a = 0u; a < prof.agg_sigs.size(); ++a) {
                size_t found_u = union_aggs.size();
                for (size_t u = 0u; u < union_aggs.size(); ++u) {
                    if (union_aggs[u].sig == prof.agg_sigs[a] &&
                        VerifyExprBindInfoEquivalent(*union_aggs[u].rep_expr, *prof.canon_aggs[a],
                                                     0)) {
                        found_u = u;
                        break;
                    }
                }
                if (found_u == union_aggs.size()) {
                    if (union_aggs.size() >= kMaxSubsumedAggUnionCount) {
                        union_ok = false;
                        break;
                    }
                    UniqueAggSlot slot;
                    slot.sig = prof.agg_sigs[a];
                    slot.rep_expr = prof.canon_aggs[a].get();
                    union_aggs.push_back(slot);
                }
                member_agg_to_union[m].push_back(found_u);
            }
        }
        if (!union_ok) {
            continue;
        }

        const size_t num_groups = first.canon_groups.size();
        const size_t num_union_aggs = union_aggs.size();

        // Check if any member already computes all unique aggregates in the union.
        size_t full_superset_m = members.size();
        for (size_t m = 0u; m < members.size(); ++m) {
            std::vector<uint8_t> covered(num_union_aggs, 0u);
            size_t cov_cnt = 0u;
            for (size_t a = 0u; a < member_agg_to_union[m].size(); ++a) {
                const size_t u = member_agg_to_union[m][a];
                if (covered[u] == 0u) {
                    covered[u] = 1u;
                    ++cov_cnt;
                }
            }
            if (cov_cnt == num_union_aggs) {
                full_superset_m = m;
                break;
            }
        }

        // Determine final superset layout:
        // - If a full-superset member exists, use its exact output layout so it runs directly.
        // - Otherwise, use canonical union order [0..num_union_aggs-1] for synthesis.
        std::vector<size_t> union_to_final_agg_slot(num_union_aggs, 0u);
        const ExecNode *template_ptr = nullptr;
        if (full_superset_m < members.size()) {
            template_ptr = agg_profiles[members[full_superset_m]].agg_node;
            std::vector<uint8_t> assigned(num_union_aggs, 0u);
            for (size_t a = 0u; a < member_agg_to_union[full_superset_m].size(); ++a) {
                const size_t u = member_agg_to_union[full_superset_m][a];
                if (assigned[u] == 0u) {
                    union_to_final_agg_slot[u] = a;
                    assigned[u] = 1u;
                }
            }
        } else {
            template_ptr = agg_profiles[members[0]].agg_node;
            for (size_t u = 0u; u < num_union_aggs; ++u) {
                union_to_final_agg_slot[u] = u;
            }
        }

        const uint64_t gkey = HashString64(dkey + "|SUBSUMED") | kSubsumedGroupTagBit;
        ++summary.shared_groups;
        ++summary.subsumed_agg_groups;
        summary.shared_consumers += static_cast<uint32_t>(members.size());

        for (size_t m = 0u; m < members.size(); ++m) {
            const ExecNode *anode = agg_profiles[members[m]].agg_node;
            DagSubtreeBinding b;
            b.group_key = gkey;
            b.superset_template = template_ptr;
            b.output_col_map.reserve(num_groups + member_agg_to_union[m].size());
            for (size_t g = 0u; g < num_groups; ++g) {
                b.output_col_map.push_back(static_cast<idx_t>(g));
            }
            for (size_t a = 0u; a < member_agg_to_union[m].size(); ++a) {
                const size_t u = member_agg_to_union[m][a];
                b.output_col_map.push_back(
                    static_cast<idx_t>(num_groups + union_to_final_agg_slot[u]));
            }
            summary.bindings[anode] = b;
            bound_nodes.insert(anode);
            if (anode != template_ptr) {
                MarkDescendantsDead(*anode, dead_nodes);
            }
        }
    }

    // Pass 2.5: Rollup Aggregate Subsumption (coarser consumer rolling up finer cached producer).
    RunDagCseRollupSubsumptionPass(agg_profiles, summary, bound_nodes, dead_nodes);

    // Pass 3: Top-down exact sharing for remaining live heavy nodes (FILTER/PROJECTION/SCAN
    // over large tables, or AGGREGATEs that did not qualify for subsumption such as GROUPING SETS).
    for (size_t i = 0u; i < preorder.size(); ++i) {
        const ExecNode *n = preorder[i];
        if (dead_nodes.count(n) != 0u || bound_nodes.count(n) != 0u) {
            continue;
        }
        const NodeSigInfo &info = sig_map[n];
        if (!IsEligibleHeavyExactShare(info)) {
            continue;
        }
        std::unordered_map<std::string, std::vector<const ExecNode *>>::const_iterator bit =
            exact_buckets.find(info.canonical_sig);
        if (bit == exact_buckets.end() || bit->second.size() < 2u) {
            continue;
        }

        std::vector<const ExecNode *> live_members;
        for (size_t m = 0u; m < bit->second.size(); ++m) {
            const ExecNode *cand = bit->second[m];
            if (dead_nodes.count(cand) != 0u || bound_nodes.count(cand) != 0u) {
                continue;
            }
            if (live_members.empty() ||
                VerifyNodeSubtreeExactBindInfo(*live_members[0], *cand, 0)) {
                live_members.push_back(cand);
            }
        }
        if (live_members.size() < 2u) {
            continue;
        }

        uint64_t gkey = info.sig_hash & (~kSubsumedGroupTagBit);
        if (gkey == 0ULL) {
            gkey = 1ULL;
        }
        ++summary.shared_groups;
        summary.shared_consumers += static_cast<uint32_t>(live_members.size());
        for (size_t m = 0u; m < live_members.size(); ++m) {
            DagSubtreeBinding b;
            b.group_key = gkey;
            b.superset_template = nullptr;
            summary.bindings[live_members[m]] = b;
            bound_nodes.insert(live_members[m]);
            if (m > 0u) {
                MarkDescendantsDead(*live_members[m], dead_nodes);
            }
        }
    }

    return summary;
}

} // namespace tenzza
} // namespace duckdb
