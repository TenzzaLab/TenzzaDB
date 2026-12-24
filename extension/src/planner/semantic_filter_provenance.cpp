// SPDX-License-Identifier: Apache-2.0
// Semantic filter provenance capture, survival verification, and optimizer-derived
// join-range preservation (strict C++11).
#include "planner/semantic_filter_provenance.hpp"
#include "plan/func_alias_canonical.hpp"

#include "duckdb/common/string_util.hpp"
#include "duckdb/execution/expression_executor.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/planner/filter/conjunction_filter.hpp"
#include "duckdb/planner/filter/constant_filter.hpp"
#include "duckdb/planner/filter/optional_filter.hpp"
#include "duckdb/planner/operator/logical_column_data_get.hpp"
#include "duckdb/planner/operator/logical_comparison_join.hpp"
#include "duckdb/planner/operator/logical_filter.hpp"
#include "duckdb/planner/operator/logical_get.hpp"
#include "duckdb/planner/operator/logical_projection.hpp"

#include <algorithm>
#include <functional>

namespace duckdb {
namespace tenzza {

bool SameBaseColumn(const BaseColumnIdentity &left, const BaseColumnIdentity &right) {
    return left.table_index == right.table_index &&
           left.physical_column_id == right.physical_column_id;
}

BaseColumnResolver::BaseColumnResolver(LogicalOperator &plan) {
    Collect(plan);
}

bool BaseColumnResolver::Resolve(const BoundColumnRefExpression &column,
                                 BaseColumnIdentity &result) const {
    if (column.depth != 0 || IsAmbiguous(column.binding)) {
        return false;
    }
    auto it = bindings.find(PackKey(column.binding));
    if (it != bindings.end()) {
        result = it->second;
        return true;
    }
    return false;
}

bool BaseColumnResolver::IsLosslessInternalCompressionFunction(const BoundFunctionExpression &fn) {
    const std::string name = CanonicalFuncName(fn);
    if (fn.children.empty()) {
        return false;
    }
    return name == "__internal_compress_integral_utinyint" ||
           name == "__internal_compress_integral_usmallint" ||
           name == "__internal_compress_integral_uinteger" ||
           name == "__internal_compress_integral_ubigint" ||
           name == "__internal_decompress_integral_smallint" ||
           name == "__internal_decompress_integral_integer" ||
           name == "__internal_decompress_integral_bigint" ||
           name == "__internal_decompress_integral_hugeint" ||
           name == "__internal_decompress_integral_usmallint" ||
           name == "__internal_decompress_integral_uinteger" ||
           name == "__internal_decompress_integral_ubigint" ||
           name == "__internal_decompress_integral_uhugeint" ||
           name == "__internal_compress_string_utinyint" ||
           name == "__internal_compress_string_usmallint" ||
           name == "__internal_compress_string_uinteger" ||
           name == "__internal_compress_string_ubigint" ||
           name == "__internal_compress_string_hugeint" ||
           name == "__internal_decompress_string";
}

bool BaseColumnResolver::ResolveExpression(const Expression &expression,
                                           BaseColumnIdentity &result) const {
    if (expression.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        return Resolve(expression.Cast<BoundColumnRefExpression>(), result);
    }
    if (expression.GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
        auto &fn = expression.Cast<BoundFunctionExpression>();
        if (IsLosslessInternalCompressionFunction(fn)) {
            return ResolveExpression(*fn.children[0], result);
        }
        return false;
    }
    if (expression.GetExpressionClass() != ExpressionClass::BOUND_CAST) {
        return false;
    }
    auto &cast = expression.Cast<BoundCastExpression>();
    if (cast.try_cast || !cast.child->return_type.IsIntegral() ||
        !cast.return_type.IsIntegral() ||
        !BoundCastExpression::CastIsInvertible(cast.child->return_type, cast.return_type)) {
        return false;
    }
    return ResolveExpression(*cast.child, result);
}

uint64_t BaseColumnResolver::PackKey(const ColumnBinding &binding) {
    return (static_cast<uint64_t>(binding.table_index) << 32u) |
           static_cast<uint64_t>(binding.column_index);
}

void BaseColumnResolver::Add(ColumnBinding binding, BaseColumnIdentity identity) {
    const uint64_t key = PackKey(binding);
    auto it = bindings.find(key);
    if (it != bindings.end()) {
        if (!SameBaseColumn(it->second, identity)) {
            ambiguous_bindings.insert(key);
        }
        return;
    }
    bindings.emplace(key, std::move(identity));
}

bool BaseColumnResolver::IsAmbiguous(const ColumnBinding &binding) const {
    return ambiguous_bindings.find(PackKey(binding)) != ambiguous_bindings.end();
}

void BaseColumnResolver::Collect(LogicalOperator &op) {
    for (auto &child : op.children) {
        Collect(*child);
    }
    if (op.type == LogicalOperatorType::LOGICAL_GET) {
        auto &get = op.Cast<LogicalGet>();
        auto &column_ids = get.GetColumnIds();
        bindings.reserve(bindings.size() + column_ids.size());
        for (idx_t index = 0; index < column_ids.size(); index++) {
            const auto &column_id = column_ids[index];
            if (column_id.IsRowIdColumn() || column_id.IsEmptyColumn()) {
                continue;
            }
            Add(ColumnBinding(get.table_index, index),
                BaseColumnIdentity {get.table_index, column_id.GetPrimaryIndex(),
                                    get.GetColumnType(column_id)});
        }
        return;
    }
    if (op.type != LogicalOperatorType::LOGICAL_PROJECTION) {
        return;
    }
    auto &projection = op.Cast<LogicalProjection>();
    bindings.reserve(bindings.size() + projection.expressions.size());
    for (idx_t index = 0; index < projection.expressions.size(); index++) {
        BaseColumnIdentity identity;
        if (ResolveExpression(*projection.expressions[index], identity)) {
            Add(ColumnBinding(projection.table_index, index), std::move(identity));
        }
    }
}

namespace {

bool PlanContainsOperatorType(const LogicalOperator &op, LogicalOperatorType target_type) {
    if (op.type == target_type) {
        return true;
    }
    for (const auto &child : op.children) {
        if (child && PlanContainsOperatorType(*child, target_type)) {
            return true;
        }
    }
    return false;
}

bool ContainsIntegralConstant(const Expression &expression) {
    if (expression.GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
        auto &constant = expression.Cast<BoundConstantExpression>();
        return !constant.value.IsNull() && constant.value.type().IsIntegral();
    }
    bool found = false;
    ExpressionIterator::EnumerateChildren(expression, [&](const Expression &child) {
        if (!found && ContainsIntegralConstant(child)) {
            found = true;
        }
    });
    return found;
}

void AddFilterColumn(const BaseColumnIdentity &identity,
                     vector<TenzzaSemanticFilterColumn> &columns) {
    for (auto &column : columns) {
        if (column.table_index == identity.table_index &&
            column.physical_column_id == identity.physical_column_id) {
            return;
        }
    }
    TenzzaSemanticFilterColumn column;
    column.table_index = identity.table_index;
    column.physical_column_id = identity.physical_column_id;
    column.column_type = identity.type;
    columns.push_back(std::move(column));
}

void RecordPassthroughColumns(const Expression &expression,
                              const BaseColumnResolver &resolver,
                              TenzzaSemanticFilterCapture &capture) {
    if (expression.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        BaseColumnIdentity identity;
        if (!resolver.Resolve(expression.Cast<BoundColumnRefExpression>(), identity)) {
            capture.has_unresolved_ambiguity = true;
        } else {
            AddFilterColumn(identity, capture.passthrough_columns);
        }
        return;
    }
    ExpressionIterator::EnumerateChildren(expression, [&](const Expression &child) {
        RecordPassthroughColumns(child, resolver, capture);
    });
}

bool IsConstantFilterComparison(ExpressionType comparison) {
    switch (comparison) {
    case ExpressionType::COMPARE_EQUAL:
    case ExpressionType::COMPARE_NOTEQUAL:
    case ExpressionType::COMPARE_LESSTHAN:
    case ExpressionType::COMPARE_GREATERTHAN:
    case ExpressionType::COMPARE_LESSTHANOREQUALTO:
    case ExpressionType::COMPARE_GREATERTHANOREQUALTO:
        return true;
    default:
        return false;
    }
}

bool IsExactSurvivalWhitelistedFilter(const Expression &expression) {
    return expression.GetExpressionType() == ExpressionType::COMPARE_IN ||
           (expression.GetExpressionClass() == ExpressionClass::BOUND_CONJUNCTION &&
            expression.GetExpressionType() == ExpressionType::CONJUNCTION_OR);
}

bool ContainsResolvedBaseColumn(const Expression &expression,
                                const BaseColumnResolver &resolver) {
    if (expression.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        BaseColumnIdentity identity;
        return resolver.Resolve(expression.Cast<BoundColumnRefExpression>(), identity);
    }
    bool found = false;
    ExpressionIterator::EnumerateChildren(expression, [&](const Expression &child) {
        if (!found && ContainsResolvedBaseColumn(child, resolver)) {
            found = true;
        }
    });
    return found;
}

bool HasAmbiguousIntegralFilterConstant(const Expression &expression,
                                        const BaseColumnResolver &resolver) {
    if (expression.GetExpressionClass() == ExpressionClass::BOUND_COMPARISON) {
        auto &comparison = expression.Cast<BoundComparisonExpression>();
        const bool left_has_base = ContainsResolvedBaseColumn(*comparison.left, resolver);
        const bool right_has_base = ContainsResolvedBaseColumn(*comparison.right, resolver);
        BaseColumnIdentity direct_left;
        BaseColumnIdentity direct_right;
        const bool left_is_direct = resolver.ResolveExpression(*comparison.left, direct_left);
        const bool right_is_direct = resolver.ResolveExpression(*comparison.right, direct_right);
        return (left_has_base && comparison.right->IsFoldable() &&
                (ContainsIntegralConstant(*comparison.right) ||
                 (!left_is_direct && comparison.left->return_type.IsNumeric()))) ||
               (right_has_base && comparison.left->IsFoldable() &&
                (ContainsIntegralConstant(*comparison.left) ||
                 (!right_is_direct && comparison.right->return_type.IsNumeric())));
    }
    if (expression.GetExpressionClass() != ExpressionClass::BOUND_OPERATOR ||
        expression.GetExpressionType() != ExpressionType::COMPARE_IN) {
        return false;
    }
    auto &in = expression.Cast<BoundOperatorExpression>();
    if (in.children.size() < 2 || !ContainsResolvedBaseColumn(*in.children[0], resolver)) {
        return false;
    }
    for (idx_t index = 1; index < in.children.size(); index++) {
        if (in.children[index]->IsFoldable() && ContainsIntegralConstant(*in.children[index])) {
            return true;
        }
    }
    return false;
}

void MarkIncompleteFilterCapture(const Expression &expression,
                                 const BaseColumnResolver &resolver,
                                 TenzzaSemanticFilterCapture &capture) {
    if (!ContainsResolvedBaseColumn(expression, resolver)) {
        return;
    }
    capture.complete = false;
    const bool whitelisted = IsExactSurvivalWhitelistedFilter(expression);
    capture.incomplete_allows_exact_survival =
        capture.incomplete_allows_exact_survival && whitelisted;
    if (whitelisted) {
        capture.passthrough_expressions.push_back(expression.Copy());
    }
    RecordPassthroughColumns(expression, resolver, capture);
}

void CaptureExactSurvivalExpression(const Expression &expression,
                                    const BaseColumnResolver &resolver,
                                    TenzzaSemanticFilterCapture &capture) {
    capture.complete = false;
    capture.passthrough_expressions.push_back(expression.Copy());
    RecordPassthroughColumns(expression, resolver, capture);
}

bool TryGetStrictConstant(const Expression &expression, Value &result) {
    if (expression.GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
        auto &constant = expression.Cast<BoundConstantExpression>();
        if (constant.value.IsNull()) {
            return false;
        }
        result = constant.value.Copy();
        return true;
    }
    if (expression.GetExpressionClass() != ExpressionClass::BOUND_CAST) {
        return false;
    }
    auto &cast = expression.Cast<BoundCastExpression>();
    if (cast.try_cast || cast.child->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
        return false;
    }
    auto &constant = cast.child->Cast<BoundConstantExpression>();
    if (constant.value.IsNull()) {
        return false;
    }
    try {
        result = constant.value.DefaultCastAs(expression.return_type, true);
        return true;
    } catch (...) {
        return false;
    }
}

bool TryGetFoldableConstant(ClientContext &context, const Expression &expression, Value &result) {
    if (TryGetStrictConstant(expression, result)) {
        return true;
    }
    if (!expression.IsFoldable()) {
        return false;
    }
    try {
        if (!ExpressionExecutor::TryEvaluateScalar(context, expression, result) ||
            result.IsNull()) {
            return false;
        }
        return true;
    } catch (...) {
        return false;
    }
}

string CanonicalColumnComparison(const BaseColumnIdentity &column, ExpressionType comparison,
                                 const Value &constant) {
    Value normalized;
    try {
        normalized = constant.DefaultCastAs(column.type, true);
    } catch (...) {
        return string();
    }
    return to_string(column.table_index) + ":" + to_string(column.physical_column_id) + ":" +
           column.type.ToString() + ":" + to_string(static_cast<uint8_t>(comparison)) + ":" +
           normalized.type().ToString() + ":" + normalized.ToSQLString();
}

bool CanonicalSemanticFilter(ClientContext &context, const Expression &expression,
                             const BaseColumnResolver &resolver, string &result) {
    if (expression.GetExpressionClass() == ExpressionClass::BOUND_COMPARISON &&
        IsConstantFilterComparison(expression.GetExpressionType())) {
        auto &comparison = expression.Cast<BoundComparisonExpression>();
        Value constant;
        auto comparison_type = comparison.GetExpressionType();
        BaseColumnIdentity identity;
        if (TryGetFoldableConstant(context, *comparison.right, constant) &&
            resolver.ResolveExpression(*comparison.left, identity)) {
        } else if (TryGetFoldableConstant(context, *comparison.left, constant) &&
                   resolver.ResolveExpression(*comparison.right, identity)) {
            comparison_type = FlipComparisonExpression(comparison_type);
        } else {
            return false;
        }
        result = CanonicalColumnComparison(identity, comparison_type, constant);
        return !result.empty();
    }
    if (expression.GetExpressionClass() == ExpressionClass::BOUND_OPERATOR &&
        expression.GetExpressionType() == ExpressionType::COMPARE_IN) {
        auto &in = expression.Cast<BoundOperatorExpression>();
        if (in.children.size() < 2 || in.children.size() > 256) {
            return false;
        }
        BaseColumnIdentity identity;
        if (!resolver.ResolveExpression(*in.children[0], identity)) {
            return false;
        }
        vector<string> children;
        for (idx_t index = 1; index < in.children.size(); index++) {
            Value constant;
            if (!TryGetFoldableConstant(context, *in.children[index], constant)) {
                return false;
            }
            auto child = CanonicalColumnComparison(identity, ExpressionType::COMPARE_EQUAL,
                                                   constant);
            if (child.empty()) {
                return false;
            }
            children.push_back(std::move(child));
        }
        std::sort(children.begin(), children.end());
        children.erase(std::unique(children.begin(), children.end()), children.end());
        result = "OR{" + StringUtil::Join(children, ";") + "}";
        return true;
    }
    if (expression.GetExpressionClass() != ExpressionClass::BOUND_CONJUNCTION ||
        (expression.GetExpressionType() != ExpressionType::CONJUNCTION_AND &&
         expression.GetExpressionType() != ExpressionType::CONJUNCTION_OR)) {
        return false;
    }
    auto &conjunction = expression.Cast<BoundConjunctionExpression>();
    vector<string> children;
    for (auto &child_expression : conjunction.children) {
        string child;
        if (!CanonicalSemanticFilter(context, *child_expression, resolver, child)) {
            return false;
        }
        children.push_back(std::move(child));
    }
    std::sort(children.begin(), children.end());
    result = expression.GetExpressionType() == ExpressionType::CONJUNCTION_AND ? "AND{" : "OR{";
    result += StringUtil::Join(children, ";") + "}";
    return true;
}

idx_t CountColumnBindingReferences(const Expression &expression, const ColumnBinding &binding) {
    idx_t count = 0;
    if (expression.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF &&
        expression.Cast<BoundColumnRefExpression>().binding == binding) {
        count++;
    }
    ExpressionIterator::EnumerateChildren(expression, [&](const Expression &child) {
        count += CountColumnBindingReferences(child, binding);
    });
    return count;
}

bool CanonicalMarkJoinInFilter(const LogicalFilter &filter, const BaseColumnResolver &resolver,
                               string &result) {
    if (filter.children.size() != 1 ||
        filter.children[0]->type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN) {
        return false;
    }
    auto &join = filter.children[0]->Cast<LogicalComparisonJoin>();
    if (join.join_type != JoinType::MARK || join.children.size() != 2 ||
        join.conditions.size() != 1 ||
        join.conditions[0].comparison != ExpressionType::COMPARE_EQUAL ||
        join.children[1]->type != LogicalOperatorType::LOGICAL_CHUNK_GET) {
        return false;
    }
    auto &chunk = join.children[1]->Cast<LogicalColumnDataGet>();
    const ColumnBinding marker_binding(join.mark_index, 0);
    if (join.mark_index != chunk.table_index || filter.expressions.empty() ||
        filter.projection_map.empty() || chunk.chunk_types.size() != 1 ||
        !chunk.chunk_types[0].IsIntegral() || !chunk.collection ||
        chunk.collection->ColumnCount() != 1 || chunk.collection->Count() == 0) {
        return false;
    }

    idx_t marker_references = 0;
    bool direct_marker_filter = false;
    for (auto &expression : filter.expressions) {
        marker_references += CountColumnBindingReferences(*expression, marker_binding);
        if (expression->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF &&
            expression->Cast<BoundColumnRefExpression>().depth == 0 &&
            expression->Cast<BoundColumnRefExpression>().binding == marker_binding &&
            expression->return_type.id() == LogicalTypeId::BOOLEAN) {
            direct_marker_filter = true;
        }
    }
    if (!direct_marker_filter || marker_references != 1) {
        return false;
    }
    const auto child_bindings = join.GetColumnBindings();
    for (auto projected : filter.projection_map) {
        if (projected >= child_bindings.size() || child_bindings[projected] == marker_binding) {
            return false;
        }
    }

    auto &condition = join.conditions[0];
    const Expression *base_expression = nullptr;
    const BoundColumnRefExpression *chunk_expression = nullptr;
    if (condition.right->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF &&
        condition.right->Cast<BoundColumnRefExpression>().depth == 0 &&
        condition.right->Cast<BoundColumnRefExpression>().binding ==
            ColumnBinding(chunk.table_index, 0)) {
        base_expression = condition.left.get();
        chunk_expression = &condition.right->Cast<BoundColumnRefExpression>();
    } else if (condition.left->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF &&
               condition.left->Cast<BoundColumnRefExpression>().depth == 0 &&
               condition.left->Cast<BoundColumnRefExpression>().binding ==
                   ColumnBinding(chunk.table_index, 0)) {
        base_expression = condition.right.get();
        chunk_expression = &condition.left->Cast<BoundColumnRefExpression>();
    } else {
        return false;
    }
    if (!base_expression || !chunk_expression ||
        base_expression->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF ||
        base_expression->return_type != chunk.chunk_types[0]) {
        return false;
    }
    BaseColumnIdentity identity;
    if (!resolver.ResolveExpression(*base_expression, identity) ||
        !identity.type.IsIntegral() || identity.type != chunk.chunk_types[0]) {
        return false;
    }

    auto rows = chunk.collection->GetRows();
    if (rows.size() != chunk.collection->Count()) {
        return false;
    }
    vector<string> children;
    children.reserve(rows.size());
    for (idx_t row = 0; row < rows.size(); row++) {
        auto constant = rows.GetValue(0, row);
        if (constant.IsNull()) {
            return false;
        }
        auto child = CanonicalColumnComparison(identity, ExpressionType::COMPARE_EQUAL, constant);
        if (child.empty()) {
            return false;
        }
        children.push_back(std::move(child));
    }
    std::sort(children.begin(), children.end());
    children.erase(std::unique(children.begin(), children.end()), children.end());
    result = "OR{" + StringUtil::Join(children, ";") + "}";
    return true;
}

bool TryCaptureDirectInFilter(const BoundOperatorExpression &op,
                              const BaseColumnResolver &resolver,
                              TenzzaSemanticFilterCapture &capture) {
    BaseColumnIdentity identity;
    if (op.children.size() < 2 || !resolver.ResolveExpression(*op.children[0], identity)) {
        return false;
    }
    for (idx_t index = 1; index < op.children.size(); index++) {
        if (!op.children[index]->IsFoldable()) {
            return false;
        }
    }
    AddFilterColumn(identity, capture.direct_filter_columns);
    return true;
}

bool TryCaptureDirectDistinctFilter(const BoundComparisonExpression &comparison,
                                    const BaseColumnResolver &resolver,
                                    TenzzaSemanticFilterCapture &capture) {
    const auto cmp = comparison.GetExpressionType();
    if (cmp != ExpressionType::COMPARE_DISTINCT_FROM &&
        cmp != ExpressionType::COMPARE_NOT_DISTINCT_FROM) {
        return false;
    }
    BaseColumnIdentity dist_id;
    if ((comparison.right->IsFoldable() && resolver.ResolveExpression(*comparison.left, dist_id)) ||
        (comparison.left->IsFoldable() && resolver.ResolveExpression(*comparison.right, dist_id))) {
        AddFilterColumn(dist_id, capture.direct_filter_columns);
        return true;
    }
    return false;
}

void CaptureNestedWhitelistedFilters(ClientContext &context, const Expression &expression,
                                     const BaseColumnResolver &resolver,
                                     TenzzaSemanticFilterCapture &capture) {
    if (expression.GetExpressionClass() == ExpressionClass::BOUND_OPERATOR &&
        (expression.GetExpressionType() == ExpressionType::COMPARE_IN ||
         expression.GetExpressionType() == ExpressionType::COMPARE_NOT_IN)) {
        const bool direct_in = TryCaptureDirectInFilter(
            expression.Cast<BoundOperatorExpression>(), resolver, capture);
        if (expression.GetExpressionType() == ExpressionType::COMPARE_IN) {
            string canonical;
            if (CanonicalSemanticFilter(context, expression, resolver, canonical) ||
                HasAmbiguousIntegralFilterConstant(expression, resolver)) {
                MarkIncompleteFilterCapture(expression, resolver, capture);
            }
        } else if (direct_in) {
            return;
        }
        return;
    }
    if (expression.GetExpressionClass() == ExpressionClass::BOUND_CONJUNCTION) {
        string canonical;
        if (expression.GetExpressionType() == ExpressionType::CONJUNCTION_OR &&
            CanonicalSemanticFilter(context, expression, resolver, canonical)) {
            MarkIncompleteFilterCapture(expression, resolver, capture);
            return;
        }
        auto &conjunction = expression.Cast<BoundConjunctionExpression>();
        for (auto &child : conjunction.children) {
            CaptureNestedWhitelistedFilters(context, *child, resolver, capture);
        }
        return;
    }
    if (expression.GetExpressionClass() == ExpressionClass::BOUND_COMPARISON &&
        TryCaptureDirectDistinctFilter(expression.Cast<BoundComparisonExpression>(), resolver,
                                       capture)) {
        if (HasAmbiguousIntegralFilterConstant(expression, resolver)) {
            MarkIncompleteFilterCapture(expression, resolver, capture);
        }
        return;
    }
    if (expression.GetExpressionClass() == ExpressionClass::BOUND_COMPARISON &&
        IsConstantFilterComparison(expression.GetExpressionType())) {
        auto &comparison = expression.Cast<BoundComparisonExpression>();
        BaseColumnIdentity left;
        BaseColumnIdentity right;
        const bool left_is_column = resolver.ResolveExpression(*comparison.left, left);
        const bool right_is_column = resolver.ResolveExpression(*comparison.right, right);
        if (left_is_column && right_is_column) {
            return;
        }
        if (left_is_column || right_is_column) {
            const Expression &other = left_is_column ? *comparison.right : *comparison.left;
            Value constant;
            if (TryGetStrictConstant(other, constant)) {
                return;
            }
            if (TryGetFoldableConstant(context, other, constant)) {
                CaptureExactSurvivalExpression(expression, resolver, capture);
                return;
            }
        }
    }
    if (HasAmbiguousIntegralFilterConstant(expression, resolver)) {
        MarkIncompleteFilterCapture(expression, resolver, capture);
    }
}

// A column binding can survive a window or limit even though a predicate cannot
// move across it. Only replay predicates along a proven path in the original plan.
bool CanReplayAtScan(const LogicalOperator &op, idx_t table_index) {
    switch (op.type) {
    case LogicalOperatorType::LOGICAL_GET:
        return op.Cast<LogicalGet>().table_index == table_index;
    case LogicalOperatorType::LOGICAL_COMPARISON_JOIN: {
        auto &join = op.Cast<LogicalComparisonJoin>();
        if (join.join_type != JoinType::INNER || join.predicate) {
            return false;
        }
        for (auto &cond : join.conditions) {
            if (cond.left->IsVolatile() || cond.right->IsVolatile() ||
                cond.left->CanThrow() || cond.right->CanThrow()) {
                return false;
            }
        }
        break;
    }
    case LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
        break;
    case LogicalOperatorType::LOGICAL_FILTER:
    case LogicalOperatorType::LOGICAL_PROJECTION:
        for (auto &expr : op.expressions) {
            if (expr->IsVolatile() || expr->CanThrow()) {
                return false;
            }
        }
        break;
    default:
        return false;
    }
    for (auto &child : op.children) {
        if (CanReplayAtScan(*child, table_index)) {
            return true;
        }
    }
    return false;
}

void CaptureFilterExpression(ClientContext &context, const Expression &expression,
                             const BaseColumnResolver &resolver, const LogicalOperator &input,
                             TenzzaSemanticFilterCapture &capture) {
    if (expression.GetExpressionClass() == ExpressionClass::BOUND_CONJUNCTION &&
        expression.GetExpressionType() == ExpressionType::CONJUNCTION_AND) {
        auto &conjunction = expression.Cast<BoundConjunctionExpression>();
        for (auto &child : conjunction.children) {
            CaptureFilterExpression(context, *child, resolver, input, capture);
        }
        return;
    }
    if (expression.GetExpressionClass() != ExpressionClass::BOUND_COMPARISON) {
        if (expression.GetExpressionClass() == ExpressionClass::BOUND_OPERATOR &&
            expression.GetExpressionType() == ExpressionType::COMPARE_NOT_IN) {
            if (TryCaptureDirectInFilter(expression.Cast<BoundOperatorExpression>(), resolver,
                                         capture)) {
                return;
            }
        }
        if (expression.GetExpressionType() == ExpressionType::COMPARE_IN ||
            (expression.GetExpressionClass() == ExpressionClass::BOUND_CONJUNCTION &&
             expression.GetExpressionType() == ExpressionType::CONJUNCTION_OR)) {
            CaptureNestedWhitelistedFilters(context, expression, resolver, capture);
        } else if (HasAmbiguousIntegralFilterConstant(expression, resolver)) {
            MarkIncompleteFilterCapture(expression, resolver, capture);
        }
        return;
    }

    auto &comparison = expression.Cast<BoundComparisonExpression>();
    if (TryCaptureDirectDistinctFilter(comparison, resolver, capture)) {
        if (HasAmbiguousIntegralFilterConstant(expression, resolver)) {
            MarkIncompleteFilterCapture(expression, resolver, capture);
        }
        return;
    }
    if (!IsConstantFilterComparison(comparison.GetExpressionType())) {
        if (HasAmbiguousIntegralFilterConstant(expression, resolver)) {
            MarkIncompleteFilterCapture(expression, resolver, capture);
        }
        return;
    }
    Value constant;
    BaseColumnIdentity identity;
    auto comparison_type = comparison.GetExpressionType();
    if (!TryGetFoldableConstant(context, *comparison.right, constant) ||
        !resolver.ResolveExpression(*comparison.left, identity)) {
        if (!TryGetFoldableConstant(context, *comparison.left, constant) ||
            !resolver.ResolveExpression(*comparison.right, identity)) {
            if (HasAmbiguousIntegralFilterConstant(expression, resolver)) {
                MarkIncompleteFilterCapture(expression, resolver, capture);
            }
            return;
        }
        comparison_type = FlipComparisonExpression(comparison_type);
    }
    // Match DuckDB's FilterCombiner::TryPushdownConstantFilter. Composite
    // predicates must stay expressions when the scan cannot compare their type.
    const auto physical = identity.type.InternalType();
    if (!(TypeIsNumeric(physical) || physical == PhysicalType::VARCHAR ||
          physical == PhysicalType::BOOL) ||
        !CanReplayAtScan(input, identity.table_index)) {
        AddFilterColumn(identity, capture.direct_filter_columns);
        return;
    }
    Value normalized;
    try {
        normalized = constant.DefaultCastAs(identity.type, true);
    } catch (...) {
        MarkIncompleteFilterCapture(expression, resolver, capture);
        return;
    }
    TenzzaSemanticFilterSignature signature;
    signature.table_index = identity.table_index;
    signature.physical_column_id = identity.physical_column_id;
    signature.column_type = identity.type;
    signature.comparison = comparison_type;
    signature.constant = std::move(normalized);
    capture.signatures.push_back(std::move(signature));
}

bool IsInnerOrSemiJoin(JoinType type) {
    return type == JoinType::INNER || type == JoinType::SEMI;
}

void CollectEqualityJoinColumns(LogicalOperator &plan, const BaseColumnResolver &resolver,
                                vector<BaseColumnIdentity> &columns) {
    if (plan.type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN) {
        auto &join = plan.Cast<LogicalComparisonJoin>();
        if (IsInnerOrSemiJoin(join.join_type)) {
            for (auto &condition : join.conditions) {
                if (condition.comparison != ExpressionType::COMPARE_EQUAL) {
                    continue;
                }
                BaseColumnIdentity left;
                BaseColumnIdentity right;
                if (!resolver.ResolveExpression(*condition.left, left) ||
                    !resolver.ResolveExpression(*condition.right, right) ||
                    !left.type.IsIntegral() || !right.type.IsIntegral()) {
                    continue;
                }
                columns.push_back(std::move(left));
                columns.push_back(std::move(right));
            }
        }
    }
    for (auto &child : plan.children) {
        CollectEqualityJoinColumns(*child, resolver, columns);
    }
}

bool ContainsBaseColumn(const vector<BaseColumnIdentity> &columns,
                        const BaseColumnIdentity &candidate) {
    for (auto &column : columns) {
        if (SameBaseColumn(column, candidate)) {
            return true;
        }
    }
    return false;
}

bool CaptureContainsPassthroughColumn(const TenzzaSemanticFilterCapture &capture,
                                      const BaseColumnIdentity &identity) {
    for (auto &column : capture.passthrough_columns) {
        if (column.table_index == identity.table_index &&
            column.physical_column_id == identity.physical_column_id) {
            return true;
        }
    }
    return false;
}

bool HasSemanticFilterOnColumn(const TenzzaSemanticFilterCapture &capture,
                               const BaseColumnIdentity &candidate) {
    for (auto &signature : capture.signatures) {
        if (signature.table_index == candidate.table_index &&
            signature.physical_column_id == candidate.physical_column_id) {
            return true;
        }
    }
    for (auto &c : capture.direct_filter_columns) {
        if (c.table_index == candidate.table_index &&
            c.physical_column_id == candidate.physical_column_id) {
            return true;
        }
    }
    return CaptureContainsPassthroughColumn(capture, candidate);
}

bool ConstantMatchesSignature(const ConstantFilter &filter,
                              const TenzzaSemanticFilterSignature &signature) {
    if (filter.comparison_type != signature.comparison || filter.constant.IsNull()) {
        return false;
    }
    Value normalized;
    try {
        normalized = filter.constant.DefaultCastAs(signature.column_type);
    } catch (...) {
        return false;
    }
    return normalized.type() == signature.constant.type() && normalized == signature.constant;
}

bool PromoteSemanticFilter(unique_ptr<TableFilter> &filter,
                           const TenzzaSemanticFilterSignature &signature) {
    if (!filter) {
        return false;
    }
    if (filter->filter_type == TableFilterType::CONSTANT_COMPARISON) {
        return ConstantMatchesSignature(filter->Cast<ConstantFilter>(), signature);
    }
    if (filter->filter_type == TableFilterType::CONJUNCTION_AND) {
        auto &conjunction = filter->Cast<ConjunctionAndFilter>();
        bool found = false;
        for (auto &child : conjunction.child_filters) {
            found = PromoteSemanticFilter(child, signature) || found;
        }
        return found;
    }
    if (filter->filter_type != TableFilterType::OPTIONAL_FILTER) {
        return false;
    }
    auto &optional = filter->Cast<OptionalFilter>();
    if (!optional.child_filter ||
        optional.child_filter->filter_type != TableFilterType::CONSTANT_COMPARISON ||
        !ConstantMatchesSignature(optional.child_filter->Cast<ConstantFilter>(), signature)) {
        return false;
    }
    filter = std::move(optional.child_filter);
    return true;
}

void MarkDerivedJoinRangeFilter(unique_ptr<TableFilter> &filter,
                                const BaseColumnIdentity &column,
                                const vector<BaseColumnIdentity> &join_columns,
                                const TenzzaSemanticFilterCapture &capture) {
    if (!filter || filter->filter_type == TableFilterType::OPTIONAL_FILTER) {
        return;
    }
    if (filter->filter_type == TableFilterType::CONJUNCTION_AND) {
        auto &conjunction = filter->Cast<ConjunctionAndFilter>();
        for (auto &child : conjunction.child_filters) {
            MarkDerivedJoinRangeFilter(child, column, join_columns, capture);
        }
        return;
    }
    if (filter->filter_type != TableFilterType::CONSTANT_COMPARISON ||
        !column.type.IsIntegral() || !ContainsBaseColumn(join_columns, column) ||
        HasSemanticFilterOnColumn(capture, column)) {
        return;
    }
    auto &constant = filter->Cast<ConstantFilter>();
    if ((constant.comparison_type != ExpressionType::COMPARE_GREATERTHANOREQUALTO &&
         constant.comparison_type != ExpressionType::COMPARE_LESSTHANOREQUALTO) ||
        constant.constant.IsNull() || !constant.constant.type().IsIntegral()) {
        return;
    }
    filter = make_uniq<OptionalFilter>(std::move(filter));
}

} // namespace

TenzzaSemanticFilterCapture CaptureSemanticFilters(ClientContext &context, LogicalOperator &plan) {
    TenzzaSemanticFilterCapture capture;
    capture.complete = true;
    if (!PlanContainsOperatorType(plan, LogicalOperatorType::LOGICAL_FILTER)) {
        return capture;
    }
    try {
        BaseColumnResolver resolver(plan);
        std::function<void(LogicalOperator &)> visit = [&](LogicalOperator &op) {
            if (op.type == LogicalOperatorType::LOGICAL_FILTER && op.children.size() == 1) {
                for (auto &expression : op.expressions) {
                    CaptureFilterExpression(context, *expression, resolver, *op.children[0],
                                            capture);
                }
            }
            for (auto &child : op.children) {
                visit(*child);
            }
        };
        visit(plan);
    } catch (...) {
        capture.complete = false;
        capture.signatures.clear();
        capture.passthrough_columns.clear();
        capture.passthrough_expressions.clear();
        capture.has_unresolved_ambiguity = true;
    }
    return capture;
}

bool VerifyIncompleteSemanticFiltersSurvive(ClientContext &context,
                                            unique_ptr<LogicalOperator> &plan,
                                            const TenzzaSemanticFilterCapture &capture) {
    if (capture.complete) {
        return true;
    }
    if (capture.has_unresolved_ambiguity || !capture.incomplete_allows_exact_survival ||
        capture.passthrough_expressions.empty()) {
        return false;
    }

    BaseColumnResolver resolver(*plan);
    bool bindings_match = true;
    vector<BaseColumnIdentity> resolved_columns;
    std::function<void(const Expression &)> validate_expression = [&](const Expression &expression) {
        if (expression.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
            BaseColumnIdentity identity;
            if (!resolver.Resolve(expression.Cast<BoundColumnRefExpression>(), identity) ||
                !CaptureContainsPassthroughColumn(capture, identity)) {
                bindings_match = false;
                return;
            }
            if (!ContainsBaseColumn(resolved_columns, identity)) {
                resolved_columns.push_back(std::move(identity));
            }
            return;
        }
        ExpressionIterator::EnumerateChildren(
            expression, [&](const Expression &child) { validate_expression(child); });
    };
    for (auto &captured : capture.passthrough_expressions) {
        validate_expression(*captured);
        if (!bindings_match) {
            return false;
        }
    }
    for (auto &expected : capture.passthrough_columns) {
        BaseColumnIdentity identity {expected.table_index, expected.physical_column_id,
                                     expected.column_type};
        if (!ContainsBaseColumn(resolved_columns, identity)) {
            return false;
        }
    }

    vector<string> surviving_signatures;
    std::function<void(const Expression &)> collect_expression_signatures =
        [&](const Expression &expression) {
            string signature;
            if (CanonicalSemanticFilter(context, expression, resolver, signature)) {
                surviving_signatures.push_back(std::move(signature));
            }
            ExpressionIterator::EnumerateChildren(expression, [&](const Expression &child) {
                collect_expression_signatures(child);
            });
        };
    std::function<void(LogicalOperator &)> collect_surviving = [&](LogicalOperator &op) {
        if (op.type == LogicalOperatorType::LOGICAL_FILTER) {
            for (auto &expression : op.expressions) {
                collect_expression_signatures(*expression);
            }
            string mark_join_in_signature;
            if (CanonicalMarkJoinInFilter(op.Cast<LogicalFilter>(), resolver,
                                          mark_join_in_signature)) {
                surviving_signatures.push_back(std::move(mark_join_in_signature));
            }
        }
        for (auto &child : op.children) {
            collect_surviving(*child);
        }
    };
    collect_surviving(*plan);
    for (auto &expression : capture.passthrough_expressions) {
        string captured_signature;
        if (!CanonicalSemanticFilter(context, *expression, resolver, captured_signature)) {
            return false;
        }
        if (std::find(surviving_signatures.begin(), surviving_signatures.end(),
                      captured_signature) == surviving_signatures.end()) {
            return false;
        }
    }
    return true;
}

void PreserveSemanticFilters(LogicalOperator &op, const TenzzaSemanticFilterCapture &capture) {
    if (capture.signatures.empty()) {
        return;
    }
    if (op.type == LogicalOperatorType::LOGICAL_GET) {
        auto &get = op.Cast<LogicalGet>();
        const auto &ids = get.GetColumnIds();
        for (auto &signature : capture.signatures) {
            if (signature.table_index != get.table_index || !get.function.filter_pushdown) {
                continue;
            }
            const ColumnIndex column(signature.physical_column_id);
            // Rewrites may prune a column or replace the scan after capture.
            if (std::find(ids.begin(), ids.end(), column) == ids.end() ||
                get.GetColumnType(column) != signature.column_type ||
                (get.function.supports_pushdown_type &&
                 !get.function.supports_pushdown_type(signature.column_type))) {
                continue;
            }
            auto entry = get.table_filters.filters.find(signature.physical_column_id);
            if (entry != get.table_filters.filters.end() &&
                PromoteSemanticFilter(entry->second, signature)) {
                continue;
            }
            get.table_filters.PushFilter(
                column, make_uniq<ConstantFilter>(signature.comparison, signature.constant.Copy()));
        }
    }
    for (auto &child : op.children) {
        PreserveSemanticFilters(*child, capture);
    }
}

void MarkOptimizerDerivedJoinRangeFilters(LogicalOperator &plan,
                                          const TenzzaSemanticFilterCapture &capture) {
    if (!capture.complete ||
        !PlanContainsOperatorType(plan, LogicalOperatorType::LOGICAL_COMPARISON_JOIN)) {
        return;
    }
    BaseColumnResolver resolver(plan);
    vector<BaseColumnIdentity> join_columns;
    CollectEqualityJoinColumns(plan, resolver, join_columns);
    if (join_columns.empty()) {
        return;
    }
    std::function<void(LogicalOperator &)> visit = [&](LogicalOperator &op) {
        if (op.type == LogicalOperatorType::LOGICAL_GET) {
            auto &get = op.Cast<LogicalGet>();
            for (auto &entry : get.table_filters.filters) {
                const ColumnIndex column_id(entry.first);
                if (column_id.IsRowIdColumn() || column_id.IsEmptyColumn()) {
                    continue;
                }
                BaseColumnIdentity column {get.table_index, entry.first,
                                           get.GetColumnType(column_id)};
                MarkDerivedJoinRangeFilter(entry.second, column, join_columns, capture);
            }
        }
        for (auto &child : op.children) {
            visit(*child);
        }
    };
    visit(plan);
}

} // namespace tenzza
} // namespace duckdb
