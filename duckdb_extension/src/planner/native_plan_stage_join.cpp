// SPDX-License-Identifier: Apache-2.0
// Stage-graph grouped join lowering.
#include "planner/native_plan_internal.hpp"

namespace duckdb {
namespace tqex {
namespace native_plan_detail {

namespace {

struct StageGroupedJoinShape {
    const LogicalProjection *outer_projection = nullptr;
    const LogicalOrder *order = nullptr;
    const LogicalProjection *output_projection = nullptr;
    const LogicalAggregate *aggregate = nullptr;
    const LogicalOperator *aggregate_input = nullptr;
    const LogicalComparisonJoin *join = nullptr;
    const LogicalOperator *probe_source = nullptr;
    const LogicalGet *probe_get = nullptr;
    const LogicalOperator *build_source = nullptr;
    const LogicalFilter *build_filter = nullptr;
    const LogicalGet *build_get = nullptr;
};

struct StageGroupedJoinRoles {
    idx_t probe_key = 0;
    idx_t probe_priority = 0;
    idx_t build_key = 0;
    idx_t build_group = 0;
    idx_t build_commit = 0;
    idx_t build_receipt = 0;
    idx_t build_ship = 0;
    string high_literal_a;
    string high_literal_b;
    string mode_literal_a;
    string mode_literal_b;
    date_t receipt_lower;
    date_t receipt_upper;
    idx_t high_aggregate_index = 0;
    idx_t low_aggregate_index = 0;
    vector<idx_t> public_output_sources;
    vector<LogicalType> public_output_types;
    bool order_nulls_first = false;
};

enum StageGroupedJoinSlot : NativeSlotId {
    STAGE_BUILD_KEY = 0,
    STAGE_BUILD_GROUP = 1,
    STAGE_BUILD_COMMIT = 2,
    STAGE_BUILD_RECEIPT = 3,
    STAGE_BUILD_SHIP = 4,
    STAGE_BUILD_MODE_A = 5,
    STAGE_BUILD_MODE_B = 6,
    STAGE_BUILD_PREDICATE = 7,
    STAGE_PROBE_KEY = 8,
    STAGE_PROBE_PRIORITY = 9,
    STAGE_JOINED_PRIORITY = 10,
    STAGE_JOINED_GROUP = 11,
    STAGE_PRIORITY_EQ_A = 12,
    STAGE_PRIORITY_EQ_B = 13,
    STAGE_PRIORITY_NE_A = 14,
    STAGE_PRIORITY_NE_B = 15,
    STAGE_HIGH_VALUE = 16,
    STAGE_LOW_VALUE = 17,
    STAGE_GROUP_ID = 18,
    STAGE_AGGREGATE_0 = 19,
    STAGE_AGGREGATE_1 = 20,
    STAGE_SELECTED_GROUP_ID = 21,
    STAGE_PUBLIC_0 = 22,
    STAGE_PUBLIC_1 = 23,
    STAGE_PUBLIC_2 = 24,
};

enum StageGroupedJoinStage : NativeStageId {
    STAGE_BUILD_SCAN = 0,
    STAGE_BUILD_EVALUATE = 1,
    STAGE_HASH_BUILD = 2,
    STAGE_PROBE_SCAN = 3,
    STAGE_HASH_PROBE = 4,
    STAGE_POSTJOIN_EVALUATE = 5,
    STAGE_GROUP_ENCODE = 6,
    STAGE_GROUP_UPDATE = 7,
    STAGE_FINAL_ORDER = 8,
    STAGE_FINAL_PROJECT = 9,
};

constexpr NativeStateId STAGE_JOIN_STATE = 0;

constexpr NativeStateId STAGE_GROUP_STATE = 1;

constexpr NativeStateId STAGE_AGGREGATE_STATE = 2;

bool ResolveStageJoinColumn(const BoundColumnRefExpression &reference,
                            const StageGroupedJoinShape &shape,
                            StageJoinSide &side, idx_t &scan_index,
                            string &error) {
    idx_t probe_index = 0;
    string probe_error;
    const bool probe = TryResolveGroupedScanBinding(
        *shape.probe_source, reference, *shape.probe_get, probe_index,
        probe_error);
    bool resolved_probe = probe;
    if (!resolved_probe) {
        resolved_probe = TryResolveGroupedScanBinding(
            *shape.probe_get, reference, *shape.probe_get, probe_index,
            probe_error);
    }
    idx_t build_index = 0;
    string build_error;
    bool build = TryResolveGroupedScanBinding(
        *shape.build_source, reference, *shape.build_get, build_index,
        build_error);
    if (!build) {
        build = TryResolveGroupedScanBinding(
            *shape.build_get, reference, *shape.build_get, build_index,
            build_error);
    }
    if (!resolved_probe && !build) {
        const LogicalOperator *current = shape.aggregate_input;
        while (current && current != shape.join) {
            if (current->type != LogicalOperatorType::LOGICAL_PROJECTION ||
                current->children.size() != 1) {
                break;
            }
            auto &projection = current->Cast<LogicalProjection>();
            if (reference.binding.table_index == projection.table_index &&
                reference.binding.column_index <
                    projection.expressions.size()) {
                const auto *mapped = StripInternalGroupedKeyWrappers(
                    projection.expressions[reference.binding.column_index]
                        .get());
                if (!mapped || mapped->GetExpressionClass() !=
                                   ExpressionClass::BOUND_COLUMN_REF) {
                    error = "stage graph projected column is not a direct join input";
                    return false;
                }
                return ResolveStageJoinColumn(
                    mapped->Cast<BoundColumnRefExpression>(), shape, side,
                    scan_index, error);
            }
            current = current->children[0].get();
        }
        error = "stage graph column is outside both join inputs";
        return false;
    }
    if (resolved_probe && build) {
        error = "stage graph column resolves to both join inputs";
        return false;
    }
    side = resolved_probe ? StageJoinSide::PROBE : StageJoinSide::BUILD;
    scan_index = resolved_probe ? probe_index : build_index;
    return true;
}

bool IsStageJoinColumn(const Expression &expression,
                       const StageGroupedJoinShape &shape,
                       StageJoinSide expected_side, idx_t expected_index) {
    if (expression.GetExpressionClass() !=
        ExpressionClass::BOUND_COLUMN_REF) {
        return false;
    }
    auto &reference = expression.Cast<BoundColumnRefExpression>();
    if (reference.depth != 0) {
        return false;
    }
    StageJoinSide side;
    idx_t index = 0;
    string error;
    return ResolveStageJoinColumn(reference, shape, side, index, error) &&
           side == expected_side && index == expected_index;
}

bool TryParseStageCaseAggregate(
    const BoundAggregateExpression &aggregate,
    const Expression &case_input,
    const StageGroupedJoinShape &shape, ExpressionType conjunction_type,
    ExpressionType comparison_type, idx_t &priority_index,
    vector<string> &literals, string &error) {
    if ((!StringUtil::CIEquals(aggregate.function.name, "sum") &&
         !StringUtil::CIEquals(aggregate.function.name, "sum_no_overflow")) ||
        aggregate.IsDistinct() || aggregate.filter || aggregate.order_bys ||
        aggregate.children.size() != 1 ||
        aggregate.return_type.id() != LogicalTypeId::HUGEINT ||
        case_input.GetExpressionClass() != ExpressionClass::BOUND_CASE) {
        error = "stage graph aggregate must be one plain HUGEINT SUM over INTEGER CASE";
        return false;
    }
    auto &case_expression = case_input.Cast<BoundCaseExpression>();
    if (case_expression.return_type.id() != LogicalTypeId::INTEGER ||
        case_expression.case_checks.size() != 1 ||
        !case_expression.else_expr) {
        error = "stage graph SUM input must be one INTEGER CASE branch";
        return false;
    }
    int32_t then_value = 0;
    int32_t else_value = 0;
    auto &check = case_expression.case_checks[0];
    if (!check.when_expr || !check.then_expr ||
        !TryStageIntegerConstant(*check.then_expr, then_value) ||
        !TryStageIntegerConstant(*case_expression.else_expr, else_value) ||
        then_value != 1 || else_value != 0 ||
        check.when_expr->GetExpressionClass() !=
            ExpressionClass::BOUND_CONJUNCTION) {
        error = "stage graph CASE must map its condition to exact INTEGER 1 ELSE 0";
        return false;
    }
    auto &conjunction = check.when_expr->Cast<BoundConjunctionExpression>();
    if (conjunction.GetExpressionType() != conjunction_type ||
        conjunction.children.size() != 2) {
        error = "stage graph CASE condition must contain exactly two canonical comparisons";
        return false;
    }

    literals.clear();
    optional_idx resolved_priority;
    for (auto &child : conjunction.children) {
        if (child->GetExpressionClass() !=
            ExpressionClass::BOUND_COMPARISON) {
            error = "stage graph CASE condition contains a non-comparison term";
            return false;
        }
        auto &comparison = child->Cast<BoundComparisonExpression>();
        string literal;
        if (comparison.GetExpressionType() != comparison_type ||
            comparison.left->GetExpressionClass() !=
                ExpressionClass::BOUND_COLUMN_REF ||
            !TryStageStringConstant(*comparison.right, literal)) {
            error = "stage graph CASE comparisons must be direct VARCHAR column-to-constant terms";
            return false;
        }
        auto &reference = comparison.left->Cast<BoundColumnRefExpression>();
        StageJoinSide side;
        idx_t index = 0;
        if (reference.depth != 0 ||
            !ResolveStageJoinColumn(reference, shape, side, index, error) ||
            side != StageJoinSide::PROBE ||
            NativeScanColumnType(*shape.probe_get, index).id() !=
                LogicalTypeId::VARCHAR) {
            error = "stage graph CASE must reference one direct probe VARCHAR column";
            return false;
        }
        if (resolved_priority.IsValid() &&
            resolved_priority.GetIndex() != index) {
            error = "stage graph CASE comparisons reference different probe columns";
            return false;
        }
        resolved_priority = index;
        literals.push_back(std::move(literal));
    }
    std::sort(literals.begin(), literals.end());
    if (!resolved_priority.IsValid() || literals[0] == literals[1]) {
        error = "stage graph CASE requires two distinct VARCHAR literals";
        return false;
    }
    priority_index = resolved_priority.GetIndex();
    return true;
}

bool TryExtractStageStringSet(const Expression &expression,
                              const StageGroupedJoinShape &shape,
                              StageJoinSide expected_side,
                              idx_t &column_index, vector<string> &literals) {
    vector<const Expression *> comparisons;
    if (expression.GetExpressionClass() == ExpressionClass::BOUND_OPERATOR) {
        auto &in = expression.Cast<BoundOperatorExpression>();
        if (in.GetExpressionType() != ExpressionType::COMPARE_IN ||
            in.children.size() != 3) {
            return false;
        }
        auto &column = *in.children[0];
        if (column.GetExpressionClass() !=
            ExpressionClass::BOUND_COLUMN_REF) {
            return false;
        }
        auto &reference = column.Cast<BoundColumnRefExpression>();
        StageJoinSide side;
        string error;
        if (reference.depth != 0 ||
            !ResolveStageJoinColumn(reference, shape, side, column_index,
                                    error) ||
            side != expected_side) {
            return false;
        }
        literals.clear();
        for (idx_t index = 1; index < in.children.size(); ++index) {
            string literal;
            if (!TryStageStringConstant(*in.children[index], literal)) {
                return false;
            }
            literals.push_back(std::move(literal));
        }
    } else if (expression.GetExpressionClass() ==
               ExpressionClass::BOUND_CONJUNCTION) {
        auto &or_expression = expression.Cast<BoundConjunctionExpression>();
        if (or_expression.GetExpressionType() !=
                ExpressionType::CONJUNCTION_OR ||
            or_expression.children.size() != 2) {
            return false;
        }
        optional_idx common_column;
        literals.clear();
        for (auto &child : or_expression.children) {
            if (child->GetExpressionClass() !=
                ExpressionClass::BOUND_COMPARISON) {
                return false;
            }
            auto &comparison = child->Cast<BoundComparisonExpression>();
            if (comparison.GetExpressionType() !=
                    ExpressionType::COMPARE_EQUAL ||
                comparison.left->GetExpressionClass() !=
                    ExpressionClass::BOUND_COLUMN_REF) {
                return false;
            }
            auto &reference =
                comparison.left->Cast<BoundColumnRefExpression>();
            StageJoinSide side;
            idx_t index = 0;
            string error;
            string literal;
            if (reference.depth != 0 ||
                !ResolveStageJoinColumn(reference, shape, side, index, error) ||
                side != expected_side ||
                !TryStageStringConstant(*comparison.right, literal) ||
                (common_column.IsValid() && common_column.GetIndex() != index)) {
                return false;
            }
            common_column = index;
            literals.push_back(std::move(literal));
        }
        if (!common_column.IsValid()) {
            return false;
        }
        column_index = common_column.GetIndex();
    } else {
        return false;
    }
    std::sort(literals.begin(), literals.end());
    return literals.size() == 2 && literals[0] != literals[1];
}

bool TryParseStageBuildResidual(const StageGroupedJoinShape &shape,
                                StageGroupedJoinRoles &roles,
                                string &error) {
    if (!shape.build_filter || shape.build_filter->expressions.size() != 3) {
        error = "stage graph build filter requires exactly three residual predicates";
        return false;
    }
    vector<std::pair<idx_t, idx_t>> date_edges;
    bool saw_modes = false;
    for (auto &expression : shape.build_filter->expressions) {
        idx_t mode_index = 0;
        vector<string> modes;
        if (TryExtractStageStringSet(*expression, shape, StageJoinSide::BUILD,
                                     mode_index, modes)) {
            if (saw_modes ||
                NativeScanColumnType(*shape.build_get, mode_index).id() !=
                    LogicalTypeId::VARCHAR) {
                error = "stage graph build mode predicate is duplicated or not VARCHAR";
                return false;
            }
            saw_modes = true;
            roles.build_group = mode_index;
            roles.mode_literal_a = modes[0];
            roles.mode_literal_b = modes[1];
            continue;
        }
        if (expression->GetExpressionClass() !=
            ExpressionClass::BOUND_COMPARISON) {
            error = "stage graph build residual contains an unsupported predicate";
            return false;
        }
        auto &comparison = expression->Cast<BoundComparisonExpression>();
        if (comparison.GetExpressionType() != ExpressionType::COMPARE_LESSTHAN ||
            comparison.left->GetExpressionClass() !=
                ExpressionClass::BOUND_COLUMN_REF ||
            comparison.right->GetExpressionClass() !=
                ExpressionClass::BOUND_COLUMN_REF) {
            error = "stage graph build date edges must be direct strict-less comparisons";
            return false;
        }
        auto &left = comparison.left->Cast<BoundColumnRefExpression>();
        auto &right = comparison.right->Cast<BoundColumnRefExpression>();
        StageJoinSide left_side;
        StageJoinSide right_side;
        idx_t left_index = 0;
        idx_t right_index = 0;
        string resolve_error;
        if (!ResolveStageJoinColumn(left, shape, left_side, left_index,
                                    resolve_error) ||
            !ResolveStageJoinColumn(right, shape, right_side, right_index,
                                    resolve_error) ||
            left_side != StageJoinSide::BUILD ||
            right_side != StageJoinSide::BUILD || left_index == right_index ||
            NativeScanColumnType(*shape.build_get, left_index).id() !=
                LogicalTypeId::DATE ||
            NativeScanColumnType(*shape.build_get, right_index).id() !=
                LogicalTypeId::DATE) {
            error = "stage graph build date edge bindings are invalid";
            return false;
        }
        date_edges.emplace_back(left_index, right_index);
    }
    if (!saw_modes || date_edges.size() != 2) {
        error = "stage graph build filter is missing mode or date predicates";
        return false;
    }
    bool found_chain = false;
    for (auto &first : date_edges) {
        for (auto &second : date_edges) {
            if (&first == &second || first.second != second.first ||
                first.first == second.second) {
                continue;
            }
            if (found_chain) {
                error = "stage graph build date edges form an ambiguous chain";
                return false;
            }
            roles.build_ship = first.first;
            roles.build_commit = first.second;
            roles.build_receipt = second.second;
            found_chain = true;
        }
    }
    if (!found_chain) {
        error = "stage graph build date edges do not form ship<commit<receipt";
        return false;
    }
    return true;
}

bool TryParseStageBuildDateWindow(const StageGroupedJoinShape &shape,
                                  StageGroupedJoinRoles &roles,
                                  string &error) {
    const TableFilter *receipt_filter = nullptr;
    vector<std::pair<idx_t, const TableFilter *>> derived_filters;
    for (auto &entry : shape.build_get->table_filters.filters) {
        auto scan_index = FindScanColumn(*shape.build_get, entry.first);
        if (!scan_index.IsValid()) {
            error = "stage graph build scan filter column is unavailable";
            return false;
        }
        if (scan_index.GetIndex() == roles.build_receipt) {
            if (receipt_filter) {
                error = "stage graph build scan contains duplicate receipt filters";
                return false;
            }
            receipt_filter = entry.second.get();
        } else {
            derived_filters.emplace_back(scan_index.GetIndex(),
                                         entry.second.get());
        }
    }
    if (!receipt_filter ||
        receipt_filter->filter_type == TableFilterType::OPTIONAL_FILTER) {
        error = "stage graph build scan requires one semantic receipt date window";
        return false;
    }
    bool saw_lower = false;
    bool saw_upper = false;
    if (!ParseStageDateWindow(*receipt_filter, saw_lower, saw_upper,
                              roles.receipt_lower, roles.receipt_upper) ||
        !saw_lower || !saw_upper ||
        roles.receipt_lower.days >= roles.receipt_upper.days) {
        error = "stage graph pushed receipt window must be [lower, upper) over DATE";
        return false;
    }

    bool saw_commit_upper = false;
    bool saw_ship_upper = false;
    bool saw_mode_set = false;
    const vector<string> modes {roles.mode_literal_a, roles.mode_literal_b};
    for (auto &entry : derived_filters) {
        if (entry.first == roles.build_commit && !saw_commit_upper &&
            IsStageDerivedDateUpperFilter(*entry.second,
                                          roles.receipt_upper)) {
            saw_commit_upper = true;
        } else if (entry.first == roles.build_ship && !saw_ship_upper &&
                   IsStageDerivedDateUpperFilter(*entry.second,
                                                 roles.receipt_upper)) {
            saw_ship_upper = true;
        } else if (entry.first == roles.build_group && !saw_mode_set &&
                   IsStageDerivedStringSetFilter(*entry.second, modes)) {
            saw_mode_set = true;
        } else {
            error = "stage graph build scan contains a non-derived or malformed pushed filter";
            return false;
        }
    }
    return true;
}

} // namespace

bool TryResolveStageAggregateBinding(ColumnBinding binding,
                                     const LogicalOperator &source,
                                     const LogicalAggregate &aggregate,
                                     idx_t &output_index, string &error) {
    const LogicalOperator *current = &source;
    while (current != &aggregate) {
        if (current->children.size() != 1) {
            error = "stage graph output wrapper is not unary";
            return false;
        }
        if (current->type == LogicalOperatorType::LOGICAL_ORDER_BY) {
            current = current->children[0].get();
            continue;
        }
        if (current->type != LogicalOperatorType::LOGICAL_PROJECTION) {
            error = "stage graph output contains an unsupported wrapper";
            return false;
        }
        auto &projection = current->Cast<LogicalProjection>();
        if (binding.table_index != projection.table_index ||
            binding.column_index >= projection.expressions.size()) {
            error = "stage graph output binding is outside its projection";
            return false;
        }
        const auto *expression = StripInternalGroupedKeyWrappers(
            projection.expressions[binding.column_index].get());
        if (!expression || expression->GetExpressionClass() !=
                               ExpressionClass::BOUND_COLUMN_REF) {
            error = "stage graph output projection must contain only direct references";
            return false;
        }
        auto &reference = expression->Cast<BoundColumnRefExpression>();
        if (reference.depth != 0) {
            error = "stage graph output projection contains a correlated reference";
            return false;
        }
        binding = reference.binding;
        current = current->children[0].get();
    }
    auto bindings = const_cast<LogicalAggregate &>(aggregate).GetColumnBindings();
    for (idx_t index = 0; index < bindings.size(); ++index) {
        if (bindings[index] == binding) {
            output_index = index;
            return true;
        }
    }
    error = "stage graph output does not resolve to the grouped aggregate";
    return false;
}

bool TryResolveStageAggregateOutput(const Expression &expression,
                                    const LogicalOperator &source,
                                    const LogicalAggregate &aggregate,
                                    idx_t &output_index, string &error) {
    const auto *stripped = StripInternalGroupedKeyWrappers(&expression);
    if (!stripped || stripped->GetExpressionClass() !=
                         ExpressionClass::BOUND_COLUMN_REF) {
        error = "stage graph output must be a direct grouped reference";
        return false;
    }
    auto &reference = stripped->Cast<BoundColumnRefExpression>();
    if (reference.depth != 0) {
        error = "stage graph output contains a correlated reference";
        return false;
    }
    return TryResolveStageAggregateBinding(reference.binding, source,
                                           aggregate, output_index, error);
}

namespace {

bool TryParseStageJoinRoles(const StageGroupedJoinShape &shape,
                            StageGroupedJoinRoles &roles, string &error) {
    auto &join = *shape.join;
    if (join.join_type != JoinType::INNER || join.conditions.size() != 1 ||
        join.predicate ||
        join.conditions[0].comparison != ExpressionType::COMPARE_EQUAL) {
        error = "stage graph requires one predicate-free INNER equality join";
        return false;
    }
    auto &condition = join.conditions[0];
    if (condition.left->GetExpressionClass() !=
            ExpressionClass::BOUND_COLUMN_REF ||
        condition.right->GetExpressionClass() !=
            ExpressionClass::BOUND_COLUMN_REF) {
        error = "stage graph join keys must be direct columns";
        return false;
    }
    StageJoinSide left_side;
    StageJoinSide right_side;
    idx_t left_index = 0;
    idx_t right_index = 0;
    auto &left = condition.left->Cast<BoundColumnRefExpression>();
    auto &right = condition.right->Cast<BoundColumnRefExpression>();
    if (left.depth != 0 || right.depth != 0 ||
        !ResolveStageJoinColumn(left, shape, left_side, left_index, error) ||
        !ResolveStageJoinColumn(right, shape, right_side, right_index, error) ||
        left_side == right_side) {
        error = "stage graph equality must connect one direct column from each join input";
        return false;
    }
    roles.probe_key = left_side == StageJoinSide::PROBE ? left_index
                                                        : right_index;
    roles.build_key = left_side == StageJoinSide::BUILD ? left_index
                                                        : right_index;
    if (NativeScanColumnType(*shape.probe_get, roles.probe_key).id() !=
            LogicalTypeId::BIGINT ||
        NativeScanColumnType(*shape.build_get, roles.build_key).id() !=
            LogicalTypeId::BIGINT) {
        error = "stage graph join keys must use exact BIGINT carriers";
        return false;
    }
    return true;
}

const Expression *ResolveStageAggregateInputExpression(
    const Expression &expression, const StageGroupedJoinShape &shape,
    string &error) {
    const Expression *current_expression =
        StripInternalGroupedKeyWrappers(&expression);
    const LogicalOperator *current_source = shape.aggregate_input;
    while (current_expression &&
           current_expression->GetExpressionClass() ==
               ExpressionClass::BOUND_COLUMN_REF &&
           current_source != shape.join) {
        if (!current_source || current_source->type !=
                                   LogicalOperatorType::LOGICAL_PROJECTION ||
            current_source->children.size() != 1) {
            error = "stage graph aggregate input has an unsupported wrapper";
            return nullptr;
        }
        auto &reference =
            current_expression->Cast<BoundColumnRefExpression>();
        auto &projection = current_source->Cast<LogicalProjection>();
        if (reference.depth != 0 ||
            reference.binding.table_index != projection.table_index ||
            reference.binding.column_index >= projection.expressions.size()) {
            error = "stage graph aggregate input binding is outside its projection";
            return nullptr;
        }
        current_expression = StripInternalGroupedKeyWrappers(
            projection.expressions[reference.binding.column_index].get());
        current_source = current_source->children[0].get();
    }
    if (!current_expression) {
        error = "stage graph aggregate input expression is empty";
        return nullptr;
    }
    return current_expression;
}

bool TryParseStageGroupedRoles(const LogicalOperator &root,
                               const StageGroupedJoinShape &shape,
                               StageGroupedJoinRoles &roles, string &error) {
    auto &aggregate = *shape.aggregate;
    if (aggregate.groups.size() != 1 || aggregate.expressions.size() != 2 ||
        !TryValidateCanonicalGroupingSet(aggregate, error)) {
        if (error.empty()) {
            error = "stage graph requires one group key and two aggregates";
        }
        return false;
    }
    const auto *group = ResolveStageAggregateInputExpression(
        *aggregate.groups[0], shape, error);
    if (!group || group->GetExpressionClass() !=
                      ExpressionClass::BOUND_COLUMN_REF) {
        error = "stage graph group key must be a direct VARCHAR column";
        return false;
    }
    auto &group_reference = group->Cast<BoundColumnRefExpression>();
    StageJoinSide group_side;
    idx_t group_index = 0;
    if (group_reference.depth != 0 ||
        !ResolveStageJoinColumn(group_reference, shape, group_side,
                                group_index, error) ||
        group_side != StageJoinSide::BUILD ||
        group_index != roles.build_group ||
        NativeScanColumnType(*shape.build_get, group_index).id() !=
            LogicalTypeId::VARCHAR) {
        error = "stage graph group key must be the filtered build VARCHAR column";
        return false;
    }

    optional_idx high_index;
    optional_idx low_index;
    idx_t priority_index = 0;
    vector<string> high_literals;
    vector<string> low_literals;
    for (idx_t index = 0; index < aggregate.expressions.size(); ++index) {
        if (aggregate.expressions[index]->GetExpressionClass() !=
            ExpressionClass::BOUND_AGGREGATE) {
            error = "stage graph aggregate expression is not bound";
            return false;
        }
        auto &candidate = aggregate.expressions[index]
                              ->Cast<BoundAggregateExpression>();
        if (candidate.children.size() != 1) {
            error = "stage graph aggregate must contain one projected CASE input";
            return false;
        }
        const auto *case_input = ResolveStageAggregateInputExpression(
            *candidate.children[0], shape, error);
        if (!case_input) {
            return false;
        }
        idx_t candidate_priority = 0;
        vector<string> candidate_literals;
        string high_error;
        if (TryParseStageCaseAggregate(
                candidate, *case_input, shape, ExpressionType::CONJUNCTION_OR,
                ExpressionType::COMPARE_EQUAL, candidate_priority,
                candidate_literals, high_error)) {
            if (high_index.IsValid()) {
                error = "stage graph contains duplicate high-priority aggregates";
                return false;
            }
            high_index = index;
            priority_index = candidate_priority;
            high_literals = std::move(candidate_literals);
            continue;
        }
        string low_error;
        if (TryParseStageCaseAggregate(
                candidate, *case_input, shape, ExpressionType::CONJUNCTION_AND,
                ExpressionType::COMPARE_NOTEQUAL, candidate_priority,
                candidate_literals, low_error)) {
            if (low_index.IsValid()) {
                error = "stage graph contains duplicate low-priority aggregates";
                return false;
            }
            low_index = index;
            if (high_index.IsValid() && candidate_priority != priority_index) {
                error = "stage graph CASE aggregates reference different probe columns";
                return false;
            }
            priority_index = candidate_priority;
            low_literals = std::move(candidate_literals);
            continue;
        }
        error = "stage graph aggregate is neither the exact high nor low CASE SUM shape (high: " +
                high_error + "; low: " + low_error + ")";
        return false;
    }
    if (!high_index.IsValid() || !low_index.IsValid() ||
        high_literals != low_literals ||
        NativeScanColumnType(*shape.probe_get, priority_index).id() !=
            LogicalTypeId::VARCHAR) {
        error = "stage graph requires complementary high/low CASE aggregates over one literal pair";
        return false;
    }
    roles.probe_priority = priority_index;
    roles.high_literal_a = high_literals[0];
    roles.high_literal_b = high_literals[1];
    roles.high_aggregate_index = high_index.GetIndex();
    roles.low_aggregate_index = low_index.GetIndex();

    if (shape.order->orders.size() != 1 ||
        shape.order->orders[0].type != OrderType::ASCENDING) {
        error = "stage graph requires one ascending grouped ORDER BY key";
        return false;
    }
    idx_t order_source = 0;
    if (!TryResolveStageAggregateOutput(
            *shape.order->orders[0].expression,
            *shape.order->children[0], aggregate, order_source, error) ||
        order_source != 0) {
        error = "stage graph ORDER BY must reference the sole group key";
        return false;
    }
    roles.order_nulls_first =
        shape.order->orders[0].null_order == OrderByNullType::NULLS_FIRST;

    roles.public_output_sources.clear();
    roles.public_output_types.clear();
    if (shape.outer_projection) {
        if (shape.outer_projection->expressions.size() != 3) {
            error = "stage graph public projection must contain three outputs";
            return false;
        }
        for (auto &expression : shape.outer_projection->expressions) {
            idx_t source = 0;
            if (!TryResolveStageAggregateOutput(
                    *expression, *shape.outer_projection->children[0],
                    aggregate, source, error)) {
                return false;
            }
            roles.public_output_sources.push_back(source);
            roles.public_output_types.push_back(expression->return_type);
        }
    } else {
        auto bindings = const_cast<LogicalOperator &>(root).GetColumnBindings();
        if (root.types.size() != bindings.size()) {
            error = "stage graph public wrapper types are unresolved without an explicit projection";
            return false;
        }
        for (auto &binding : bindings) {
            idx_t source = 0;
            if (!TryResolveStageAggregateBinding(binding, root, aggregate,
                                                 source, error)) {
                return false;
            }
            roles.public_output_sources.push_back(source);
        }
        roles.public_output_types = root.types;
    }
    auto sorted_sources = roles.public_output_sources;
    std::sort(sorted_sources.begin(), sorted_sources.end());
    if (sorted_sources != vector<idx_t>({0, 1, 2}) ||
        roles.public_output_types.size() != 3) {
        error = "stage graph public outputs must be a three-column grouped permutation";
        return false;
    }
    for (idx_t output = 0; output < 3; ++output) {
        const auto source = roles.public_output_sources[output];
        const auto &expected = source == 0
                                   ? LogicalType::VARCHAR
                                   : LogicalType::HUGEINT;
        if (roles.public_output_types[output] != expected) {
            error = "stage graph public output type differs from its grouped source";
            return false;
        }
    }
    return true;
}

void BuildStagePrebuildRuntime(const StageGroupedJoinRoles &roles,
                               NativeStageEvaluateRuntimeSpec &runtime) {
    runtime.stage_id = STAGE_BUILD_EVALUATE;
    runtime.string_bools.push_back(MakeStageStringBool(
        STAGE_BUILD_GROUP, STAGE_BUILD_MODE_A, TQEX_STRING_PREDICATE_EQ,
        roles.mode_literal_a));
    runtime.string_bools.push_back(MakeStageStringBool(
        STAGE_BUILD_GROUP, STAGE_BUILD_MODE_B, TQEX_STRING_PREDICATE_EQ,
        roles.mode_literal_b));
    runtime.expression_input_slots = {
        STAGE_BUILD_RECEIPT, STAGE_BUILD_COMMIT, STAGE_BUILD_SHIP,
        STAGE_BUILD_MODE_A, STAGE_BUILD_MODE_B};
    auto &instructions = runtime.expression_instructions;
    AddStageExpressionColumn(instructions, 0, TQEX_EXPRESSION_SCALAR_DATE);
    AddStageExpressionConstant(instructions, TQEX_EXPRESSION_SCALAR_DATE,
                               roles.receipt_lower.days);
    AddStageExpressionOp(instructions,
                         TQEX_EXPRESSION_OPCODE_GREATER_THAN_OR_EQUAL,
                         TQEX_EXPRESSION_SCALAR_BOOL);
    AddStageExpressionColumn(instructions, 0, TQEX_EXPRESSION_SCALAR_DATE);
    AddStageExpressionConstant(instructions, TQEX_EXPRESSION_SCALAR_DATE,
                               roles.receipt_upper.days);
    AddStageExpressionOp(instructions, TQEX_EXPRESSION_OPCODE_LESS_THAN,
                         TQEX_EXPRESSION_SCALAR_BOOL);
    AddStageExpressionOp(instructions, TQEX_EXPRESSION_OPCODE_AND,
                         TQEX_EXPRESSION_SCALAR_BOOL);
    AddStageExpressionColumn(instructions, 1, TQEX_EXPRESSION_SCALAR_DATE);
    AddStageExpressionColumn(instructions, 0, TQEX_EXPRESSION_SCALAR_DATE);
    AddStageExpressionOp(instructions, TQEX_EXPRESSION_OPCODE_LESS_THAN,
                         TQEX_EXPRESSION_SCALAR_BOOL);
    AddStageExpressionOp(instructions, TQEX_EXPRESSION_OPCODE_AND,
                         TQEX_EXPRESSION_SCALAR_BOOL);
    AddStageExpressionColumn(instructions, 2, TQEX_EXPRESSION_SCALAR_DATE);
    AddStageExpressionColumn(instructions, 1, TQEX_EXPRESSION_SCALAR_DATE);
    AddStageExpressionOp(instructions, TQEX_EXPRESSION_OPCODE_LESS_THAN,
                         TQEX_EXPRESSION_SCALAR_BOOL);
    AddStageExpressionOp(instructions, TQEX_EXPRESSION_OPCODE_AND,
                         TQEX_EXPRESSION_SCALAR_BOOL);
    AddStageExpressionColumn(instructions, 3, TQEX_EXPRESSION_SCALAR_BOOL);
    AddStageExpressionColumn(instructions, 4, TQEX_EXPRESSION_SCALAR_BOOL);
    AddStageExpressionOp(instructions, TQEX_EXPRESSION_OPCODE_OR,
                         TQEX_EXPRESSION_SCALAR_BOOL);
    AddStageExpressionOp(instructions, TQEX_EXPRESSION_OPCODE_AND,
                         TQEX_EXPRESSION_SCALAR_BOOL);
    AddStageExpressionOutput(runtime, STAGE_BUILD_PREDICATE, 0,
                             TQEX_EXPRESSION_SCALAR_BOOL);
    runtime.intersect_selection = true;
    runtime.predicate_slot = STAGE_BUILD_PREDICATE;
}

void AppendStageCaseOutput(NativeStageEvaluateRuntimeSpec &runtime,
                           NativeSlotId output_slot, int32_t left_input,
                           int32_t right_input, int32_t conjunction_opcode) {
    const auto offset = NumericCast<int64_t>(
        runtime.expression_instructions.size());
    auto &instructions = runtime.expression_instructions;
    AddStageExpressionColumn(instructions, left_input,
                             TQEX_EXPRESSION_SCALAR_BOOL);
    AddStageExpressionColumn(instructions, right_input,
                             TQEX_EXPRESSION_SCALAR_BOOL);
    AddStageExpressionOp(instructions, conjunction_opcode,
                         TQEX_EXPRESSION_SCALAR_BOOL);
    AddStageExpressionConstant(instructions, TQEX_EXPRESSION_SCALAR_INT32, 1);
    AddStageExpressionConstant(instructions, TQEX_EXPRESSION_SCALAR_INT32, 0);
    AddStageExpressionOp(instructions, TQEX_EXPRESSION_OPCODE_CASE_WHEN,
                         TQEX_EXPRESSION_SCALAR_INT32);
    AddStageExpressionOutput(runtime, output_slot, offset,
                             TQEX_EXPRESSION_SCALAR_INT32);
}

void BuildStagePostjoinRuntime(const StageGroupedJoinRoles &roles,
                               NativeStageEvaluateRuntimeSpec &runtime) {
    runtime.stage_id = STAGE_POSTJOIN_EVALUATE;
    runtime.string_bools.push_back(MakeStageStringBool(
        STAGE_JOINED_PRIORITY, STAGE_PRIORITY_EQ_A,
        TQEX_STRING_PREDICATE_EQ, roles.high_literal_a));
    runtime.string_bools.push_back(MakeStageStringBool(
        STAGE_JOINED_PRIORITY, STAGE_PRIORITY_EQ_B,
        TQEX_STRING_PREDICATE_EQ, roles.high_literal_b));
    runtime.string_bools.push_back(MakeStageStringBool(
        STAGE_JOINED_PRIORITY, STAGE_PRIORITY_NE_A,
        TQEX_STRING_PREDICATE_NE, roles.high_literal_a));
    runtime.string_bools.push_back(MakeStageStringBool(
        STAGE_JOINED_PRIORITY, STAGE_PRIORITY_NE_B,
        TQEX_STRING_PREDICATE_NE, roles.high_literal_b));
    runtime.expression_input_slots = {
        STAGE_PRIORITY_EQ_A, STAGE_PRIORITY_EQ_B,
        STAGE_PRIORITY_NE_A, STAGE_PRIORITY_NE_B};
    AppendStageCaseOutput(runtime, STAGE_HIGH_VALUE, 0, 1,
                          TQEX_EXPRESSION_OPCODE_OR);
    AppendStageCaseOutput(runtime, STAGE_LOW_VALUE, 2, 3,
                          TQEX_EXPRESSION_OPCODE_AND);
}

unique_ptr<NativePlan> BuildStageGroupedJoinPlan(
    const LogicalOperator &root, const StageGroupedJoinShape &shape,
    const StageGroupedJoinRoles &roles, string &error) {
    if (!ValidateStageGroupedScan(*shape.probe_get, error) ||
        !ValidateStageGroupedScan(*shape.build_get, error)) {
        return nullptr;
    }
    if (!shape.probe_get->table_filters.filters.empty()) {
        error = "stage graph probe scan must not contain semantic table filters";
        return nullptr;
    }

    auto plan = make_uniq<NativePlan>();
    plan->kind = NativePlanKind::STAGE_GRAPH;
    plan->types = roles.public_output_types;
    plan->stage_requires_batch_bool_selection = true;
    plan->supports_gpu = true;
    plan->supports_hybrid = true;

    NativeStageEvaluateRuntimeSpec prebuild_runtime;
    BuildStagePrebuildRuntime(roles, prebuild_runtime);
    NativeStageEvaluateRuntimeSpec postjoin_runtime;
    BuildStagePostjoinRuntime(roles, postjoin_runtime);

    vector<NativeTypedSlot> slots;
    slots.reserve(25);
    const auto add_slot = [&](NativeSlotId id,
                              NativeStageLogicalType logical,
                              NativeStagePhysicalType physical,
                              bool nullable) {
        slots.emplace_back(id, NativeStageSlotType(logical, physical,
                                                   nullable));
    };
    add_slot(STAGE_BUILD_KEY, NativeStageLogicalType::BIGINT,
             NativeStagePhysicalType::INT64, true);
    add_slot(STAGE_BUILD_GROUP, NativeStageLogicalType::VARCHAR,
             NativeStagePhysicalType::STRING, true);
    add_slot(STAGE_BUILD_COMMIT, NativeStageLogicalType::DATE,
             NativeStagePhysicalType::INT32, true);
    add_slot(STAGE_BUILD_RECEIPT, NativeStageLogicalType::DATE,
             NativeStagePhysicalType::INT32, true);
    add_slot(STAGE_BUILD_SHIP, NativeStageLogicalType::DATE,
             NativeStagePhysicalType::INT32, true);
    add_slot(STAGE_BUILD_MODE_A, NativeStageLogicalType::BOOLEAN,
             NativeStagePhysicalType::BOOL, true);
    add_slot(STAGE_BUILD_MODE_B, NativeStageLogicalType::BOOLEAN,
             NativeStagePhysicalType::BOOL, true);
    add_slot(STAGE_BUILD_PREDICATE, NativeStageLogicalType::BOOLEAN,
             NativeStagePhysicalType::BOOL, true);
    add_slot(STAGE_PROBE_KEY, NativeStageLogicalType::BIGINT,
             NativeStagePhysicalType::INT64, true);
    add_slot(STAGE_PROBE_PRIORITY, NativeStageLogicalType::VARCHAR,
             NativeStagePhysicalType::STRING, true);
    add_slot(STAGE_JOINED_PRIORITY, NativeStageLogicalType::VARCHAR,
             NativeStagePhysicalType::STRING, true);
    add_slot(STAGE_JOINED_GROUP, NativeStageLogicalType::VARCHAR,
             NativeStagePhysicalType::STRING, true);
    add_slot(STAGE_PRIORITY_EQ_A, NativeStageLogicalType::BOOLEAN,
             NativeStagePhysicalType::BOOL, true);
    add_slot(STAGE_PRIORITY_EQ_B, NativeStageLogicalType::BOOLEAN,
             NativeStagePhysicalType::BOOL, true);
    add_slot(STAGE_PRIORITY_NE_A, NativeStageLogicalType::BOOLEAN,
             NativeStagePhysicalType::BOOL, true);
    add_slot(STAGE_PRIORITY_NE_B, NativeStageLogicalType::BOOLEAN,
             NativeStagePhysicalType::BOOL, true);
    add_slot(STAGE_HIGH_VALUE, NativeStageLogicalType::INTEGER,
             NativeStagePhysicalType::INT32, false);
    add_slot(STAGE_LOW_VALUE, NativeStageLogicalType::INTEGER,
             NativeStagePhysicalType::INT32, false);
    add_slot(STAGE_GROUP_ID, NativeStageLogicalType::BIGINT,
             NativeStagePhysicalType::INT64, false);
    add_slot(STAGE_AGGREGATE_0, NativeStageLogicalType::HUGEINT,
             NativeStagePhysicalType::INT128_RESULT, true);
    add_slot(STAGE_AGGREGATE_1, NativeStageLogicalType::HUGEINT,
             NativeStagePhysicalType::INT128_RESULT, true);
    add_slot(STAGE_SELECTED_GROUP_ID, NativeStageLogicalType::BIGINT,
             NativeStagePhysicalType::INT64, false);
    for (idx_t output = 0; output < 3; ++output) {
        const auto output_slot = NumericCast<NativeSlotId>(
            STAGE_PUBLIC_0 + output);
        if (roles.public_output_sources[output] == 0) {
            add_slot(output_slot, NativeStageLogicalType::VARCHAR,
                     NativeStagePhysicalType::STRING, true);
        } else {
            add_slot(output_slot, NativeStageLogicalType::HUGEINT,
                     NativeStagePhysicalType::INT128_RESULT, true);
        }
    }

    const vector<NativeSlotId> build_scan_slots {
        STAGE_BUILD_KEY, STAGE_BUILD_GROUP, STAGE_BUILD_COMMIT,
        STAGE_BUILD_RECEIPT, STAGE_BUILD_SHIP};
    const vector<NativeSlotId> prebuild_outputs {
        STAGE_BUILD_MODE_A, STAGE_BUILD_MODE_B, STAGE_BUILD_PREDICATE};
    const vector<NativeSlotId> probe_scan_slots {
        STAGE_PROBE_KEY, STAGE_PROBE_PRIORITY};
    const vector<NativeSlotId> joined_slots {
        STAGE_JOINED_PRIORITY, STAGE_JOINED_GROUP};
    const vector<NativeSlotId> postjoin_outputs {
        STAGE_PRIORITY_EQ_A, STAGE_PRIORITY_EQ_B, STAGE_PRIORITY_NE_A,
        STAGE_PRIORITY_NE_B, STAGE_HIGH_VALUE, STAGE_LOW_VALUE};
    const vector<NativeSlotId> aggregate_slots {
        STAGE_AGGREGATE_0, STAGE_AGGREGATE_1};

    vector<NativeScanStageSpec> scan_specs;
    scan_specs.emplace_back(0, build_scan_slots, 1024ULL * 1024ULL,
                            64ULL * 1024ULL * 1024ULL);
    scan_specs.emplace_back(1, probe_scan_slots, 1024ULL * 1024ULL,
                            64ULL * 1024ULL * 1024ULL);
    vector<NativeEvaluateStageSpec> evaluate_specs;
    evaluate_specs.emplace_back(
        build_scan_slots, prebuild_outputs, STAGE_BUILD_PREDICATE, true,
        NumericCast<uint32_t>(prebuild_runtime.string_bools.size() +
                              prebuild_runtime.expression_instructions.size()));
    evaluate_specs.emplace_back(
        joined_slots, postjoin_outputs, NATIVE_STAGE_INVALID_ID, false,
        NumericCast<uint32_t>(postjoin_runtime.string_bools.size() +
                              postjoin_runtime.expression_instructions.size()));
    vector<NativeHashBuildStageSpec> build_specs;
    build_specs.emplace_back(
        STAGE_JOIN_STATE, NativeStageJoinKind::INNER, true,
        vector<NativeSlotId> {STAGE_BUILD_KEY},
        vector<NativeSlotId> {STAGE_BUILD_GROUP}, 262144,
        10ULL * 1024ULL * 1024ULL);
    vector<NativeHashProbeStageSpec> probe_specs;
    probe_specs.emplace_back(
        STAGE_JOIN_STATE, vector<NativeSlotId> {STAGE_PROBE_KEY},
        vector<NativeSlotId> {STAGE_PROBE_PRIORITY},
        vector<NativeSlotId> {STAGE_BUILD_GROUP}, joined_slots);
    vector<NativeGroupEncodeStageSpec> group_specs;
    group_specs.emplace_back(
        STAGE_GROUP_STATE, vector<NativeSlotId> {STAGE_JOINED_GROUP},
        STAGE_GROUP_ID, 2);
    vector<NativeStageAggregateSpec> aggregates;
    for (idx_t aggregate_index = 0; aggregate_index < 2;
         ++aggregate_index) {
        aggregates.emplace_back(
            NativeStageAggregateKind::SUM,
            aggregate_index == roles.high_aggregate_index
                ? STAGE_HIGH_VALUE
                : STAGE_LOW_VALUE,
            aggregate_slots[aggregate_index]);
    }
    vector<NativeGroupUpdateStageSpec> update_specs;
    update_specs.emplace_back(STAGE_AGGREGATE_STATE, STAGE_GROUP_STATE,
                              STAGE_GROUP_ID, std::move(aggregates));
    vector<NativeFinalOrderStageSpec> order_specs;
    order_specs.emplace_back(
        vector<NativeStageOrderKeySpec> {NativeStageOrderKeySpec(
            STAGE_JOINED_GROUP, false, roles.order_nulls_first)},
        STAGE_SELECTED_GROUP_ID, -1, 0, true);
    vector<NativeSlotId> final_inputs;
    vector<NativeSlotId> final_outputs;
    for (idx_t output = 0; output < 3; ++output) {
        const auto source = roles.public_output_sources[output];
        final_inputs.push_back(source == 0 ? STAGE_JOINED_GROUP
                                          : aggregate_slots[source - 1]);
        final_outputs.push_back(NumericCast<NativeSlotId>(STAGE_PUBLIC_0 +
                                                          output));
    }
    vector<NativeFinalProjectStageSpec> project_specs;
    project_specs.emplace_back(STAGE_SELECTED_GROUP_ID, final_inputs,
                               final_outputs);

    vector<NativeStageNode> nodes;
    nodes.emplace_back(STAGE_BUILD_SCAN, NativeStageKind::SCAN,
                       vector<NativeStageId> {}, vector<NativeStateId> {},
                       vector<NativeSlotId> {}, build_scan_slots, 0);
    nodes.emplace_back(
        STAGE_BUILD_EVALUATE, NativeStageKind::EVALUATE,
        vector<NativeStageId> {STAGE_BUILD_SCAN},
        vector<NativeStateId> {}, build_scan_slots, prebuild_outputs, 0);
    nodes.emplace_back(
        STAGE_HASH_BUILD, NativeStageKind::HASH_BUILD,
        vector<NativeStageId> {STAGE_BUILD_EVALUATE},
        vector<NativeStateId> {},
        vector<NativeSlotId> {STAGE_BUILD_KEY, STAGE_BUILD_GROUP},
        vector<NativeSlotId> {}, 0);
    nodes.emplace_back(STAGE_PROBE_SCAN, NativeStageKind::SCAN,
                       vector<NativeStageId> {}, vector<NativeStateId> {},
                       vector<NativeSlotId> {}, probe_scan_slots, 1);
    nodes.emplace_back(
        STAGE_HASH_PROBE, NativeStageKind::HASH_PROBE,
        vector<NativeStageId> {STAGE_PROBE_SCAN},
        vector<NativeStateId> {STAGE_JOIN_STATE}, probe_scan_slots,
        joined_slots, 0);
    nodes.emplace_back(
        STAGE_POSTJOIN_EVALUATE, NativeStageKind::EVALUATE,
        vector<NativeStageId> {STAGE_HASH_PROBE},
        vector<NativeStateId> {}, joined_slots, postjoin_outputs, 1);
    nodes.emplace_back(
        STAGE_GROUP_ENCODE, NativeStageKind::GROUP_ENCODE,
        vector<NativeStageId> {STAGE_POSTJOIN_EVALUATE},
        vector<NativeStateId> {},
        vector<NativeSlotId> {STAGE_JOINED_GROUP},
        vector<NativeSlotId> {STAGE_GROUP_ID}, 0);
    nodes.emplace_back(
        STAGE_GROUP_UPDATE, NativeStageKind::GROUP_UPDATE,
        vector<NativeStageId> {STAGE_GROUP_ENCODE},
        vector<NativeStateId> {STAGE_GROUP_STATE},
        vector<NativeSlotId> {STAGE_GROUP_ID, STAGE_HIGH_VALUE,
                              STAGE_LOW_VALUE},
        aggregate_slots, 0);
    nodes.emplace_back(
        STAGE_FINAL_ORDER, NativeStageKind::FINAL_ORDER,
        vector<NativeStageId> {STAGE_GROUP_UPDATE},
        vector<NativeStateId> {STAGE_GROUP_STATE, STAGE_AGGREGATE_STATE},
        vector<NativeSlotId> {STAGE_JOINED_GROUP},
        vector<NativeSlotId> {STAGE_SELECTED_GROUP_ID}, 0);
    vector<NativeSlotId> project_node_inputs {STAGE_SELECTED_GROUP_ID};
    project_node_inputs.insert(project_node_inputs.end(), final_inputs.begin(),
                               final_inputs.end());
    nodes.emplace_back(
        STAGE_FINAL_PROJECT, NativeStageKind::FINAL_PROJECT,
        vector<NativeStageId> {STAGE_FINAL_ORDER},
        vector<NativeStateId> {}, project_node_inputs, final_outputs, 0);

    NativeStageGraphBudget budget(
        10, 25, 3, 1024ULL * 1024ULL, 64ULL * 1024ULL * 1024ULL,
        10ULL * 1024ULL * 1024ULL, 2, 2,
        6ULL * 1024ULL * 1024ULL * 1024ULL);
    auto graph = make_uniq<NativeStageGraph>(
        std::move(slots), std::move(nodes), std::move(scan_specs),
        std::move(evaluate_specs), std::move(build_specs),
        std::move(probe_specs), std::move(group_specs),
        std::move(update_specs), std::move(order_specs),
        std::move(project_specs), STAGE_FINAL_PROJECT, std::move(budget));
    const auto validation = ValidateNativeStageGraph(*graph);
    if (!validation.valid) {
        error = "stage graph validation failed";
        if (validation.stage_id != NATIVE_STAGE_INVALID_ID) {
            error += " at stage " + std::to_string(validation.stage_id);
        }
        error += ": " + validation.error;
        return nullptr;
    }

    NativeStageScanRuntimeSpec build_runtime;
    build_runtime.stage_id = STAGE_BUILD_SCAN;
    build_runtime.scan = CopyStageGroupedScan(*shape.build_get);
    build_runtime.output_slots = build_scan_slots;
    build_runtime.output_sources = {
        roles.build_key, roles.build_group, roles.build_commit,
        roles.build_receipt, roles.build_ship};
    plan->stage_scan_runtime_specs.push_back(std::move(build_runtime));
    NativeStageScanRuntimeSpec probe_runtime;
    probe_runtime.stage_id = STAGE_PROBE_SCAN;
    probe_runtime.scan = CopyStageGroupedScan(*shape.probe_get);
    probe_runtime.output_slots = probe_scan_slots;
    probe_runtime.output_sources = {roles.probe_key, roles.probe_priority};
    plan->stage_scan_runtime_specs.push_back(std::move(probe_runtime));
    plan->stage_evaluate_runtime_specs.push_back(std::move(prebuild_runtime));
    plan->stage_evaluate_runtime_specs.push_back(std::move(postjoin_runtime));
    plan->stage_graph = std::move(graph);
    return plan;
}

bool TryParseStageGroupedJoinShape(const LogicalOperator &root,
                                   StageGroupedJoinShape &shape,
                                   string &error) {
    const LogicalOperator *current = &root;
    if (current->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        if (current->children.size() != 1) {
            error = "stage graph outer projection must be unary";
            return false;
        }
        shape.outer_projection = &current->Cast<LogicalProjection>();
        current = current->children[0].get();
    }
    if (current->type != LogicalOperatorType::LOGICAL_ORDER_BY ||
        current->children.size() != 1) {
        error = "stage graph grouped join requires a unary ORDER BY";
        return false;
    }
    shape.order = &current->Cast<LogicalOrder>();
    current = current->children[0].get();
    while (current->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        if (current->children.size() != 1) {
            error = "stage graph grouped output projection must be unary";
            return false;
        }
        if (!shape.output_projection) {
            shape.output_projection = &current->Cast<LogicalProjection>();
        }
        current = current->children[0].get();
    }
    if (current->type !=
            LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY ||
        current->children.size() != 1) {
        error = "stage graph grouped join requires an aggregate child";
        return false;
    }
    shape.aggregate = &current->Cast<LogicalAggregate>();
    shape.aggregate_input = current->children[0].get();
    current = shape.aggregate_input;
    while (current->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        if (current->children.size() != 1) {
            error = "stage graph aggregate input projection must be unary";
            return false;
        }
        current = current->children[0].get();
    }
    if (current->type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
        current->children.size() != 2) {
        error = "stage graph grouped join requires a binary comparison join";
        return false;
    }
    shape.join = &current->Cast<LogicalComparisonJoin>();
    shape.probe_source = current->children[0].get();
    shape.build_source = current->children[1].get();
    shape.probe_get = FindStageUnaryBaseGet(*shape.probe_source, nullptr);
    shape.build_get =
        FindStageUnaryBaseGet(*shape.build_source, &shape.build_filter);
    if (!shape.probe_get || !shape.build_get || !shape.build_filter) {
        error = "stage graph grouped join requires an unfiltered left probe and filtered right build scan";
        return false;
    }
    return true;
}

} // namespace

bool IsStageGroupedJoinCandidate(const LogicalOperator &root) {
    StageGroupedJoinShape shape;
    string error;
    return TryParseStageGroupedJoinShape(root, shape, error) &&
           shape.aggregate->groups.size() == 1 &&
           shape.aggregate->expressions.size() == 2;
}

NativePlanCandidate LowerStageGroupedJoinScan(const LogicalOperator &root) {
    StageGroupedJoinShape shape;
    string error;
    if (!TryParseStageGroupedJoinShape(root, shape, error)) {
        return UnsupportedExpression(root, error, "ORDER_BY/PROJECTION/AGGREGATE/JOIN");
    }
    StageGroupedJoinRoles roles;
    if (!TryParseStageJoinRoles(shape, roles, error) ||
        !TryParseStageBuildResidual(shape, roles, error) ||
        !TryParseStageBuildDateWindow(shape, roles, error) ||
        !TryParseStageGroupedRoles(root, shape, roles, error)) {
        return UnsupportedExpression(
            root, error, "ORDER_BY/PROJECTION/AGGREGATE/JOIN/stage_graph");
    }
    auto plan = BuildStageGroupedJoinPlan(root, shape, roles, error);
    if (!plan) {
        return UnsupportedExpression(
            root, error, "ORDER_BY/PROJECTION/AGGREGATE/JOIN/stage_graph");
    }
    NativePlanCandidate result;
    result.plan = std::move(plan);
    result.decision = TqexSupportDecision(
        true, TqexSupportCode::SUPPORTED,
        "complete childless grouped join lowered to a validated native stage graph",
        "ORDER_BY/PROJECTION/AGGREGATE/JOIN/stage_graph");
    return result;
}

} // namespace native_plan_detail
} // namespace tqex
} // namespace duckdb
