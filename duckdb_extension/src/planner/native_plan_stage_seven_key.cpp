// SPDX-License-Identifier: Apache-2.0
// Stage-graph seven-key grouped Top-N lowering.
#include "planner/native_plan_internal.hpp"

namespace duckdb {
namespace tqex {
namespace native_plan_detail {

namespace {

struct StageSevenKeyRevenueTopNShape {
    const LogicalTopN *top_n = nullptr;
    const LogicalProjection *public_projection = nullptr;
    const LogicalOperator *ordered_source = nullptr;
    const LogicalAggregate *aggregate = nullptr;
    const LogicalOperator *aggregate_input = nullptr;
    const LogicalComparisonJoin *join_root = nullptr;
    struct Leaf {
        const LogicalOperator *source = nullptr;
        const LogicalGet *get = nullptr;
    };
    vector<Leaf> leaves;
    vector<const LogicalComparisonJoin *> joins;
    vector<const LogicalProjection *> join_projections;
};

struct StageSevenKeyLeafFilters {
    optional_idx string_equal_column;
    string string_equal_literal;
    optional_idx date_window_column;
    date_t date_lower;
    date_t date_upper;
};

struct StageSevenKeyRevenueTopNRoles {
    idx_t dimension_leaf = 0;
    idx_t entity_leaf = 0;
    idx_t dated_leaf = 0;
    idx_t fact_leaf = 0;
    idx_t dimension_key = 0;
    idx_t dimension_group = 0;
    idx_t entity_dimension_key = 0;
    idx_t entity_key = 0;
    idx_t dated_entity_key = 0;
    idx_t dated_fact_key = 0;
    idx_t dated_date = 0;
    idx_t fact_key = 0;
    idx_t fact_price = 0;
    idx_t fact_discount = 0;
    idx_t fact_flag = 0;
    string flag_literal;
    date_t date_lower;
    date_t date_upper;
    vector<idx_t> group_leaves;
    vector<idx_t> group_scan_indices;
    vector<LogicalType> group_types;
    vector<idx_t> entity_group_positions;
    idx_t dimension_group_position = 0;
    idx_t entity_key_group_position = 0;
    bool representative_grouping = false;
    vector<idx_t> public_output_sources;
    vector<LogicalType> public_output_types;
    bool revenue_nulls_first = false;
};

enum StageSevenKeyRevenueSlot : NativeSlotId {
    SEVEN_DIMENSION_KEY = 0,
    SEVEN_DIMENSION_GROUP = 1,
    SEVEN_DATED_ENTITY_KEY = 2,
    SEVEN_DATED_FACT_KEY = 3,
    SEVEN_DATED_DATE = 4,
    SEVEN_DATED_PREDICATE = 5,
    SEVEN_ENTITY_DIMENSION_KEY = 6,
    SEVEN_ENTITY_GROUP_0 = 7,
    SEVEN_ENTITY_GROUP_1 = 8,
    SEVEN_ENTITY_GROUP_2 = 9,
    SEVEN_ENTITY_GROUP_3 = 10,
    SEVEN_ENTITY_GROUP_4 = 11,
    SEVEN_ENTITY_GROUP_5 = 12,
    SEVEN_DIMENSION_JOIN_GROUP_0 = 13,
    SEVEN_DIMENSION_JOIN_GROUP_1 = 14,
    SEVEN_DIMENSION_JOIN_GROUP_2 = 15,
    SEVEN_DIMENSION_JOIN_GROUP_3 = 16,
    SEVEN_DIMENSION_JOIN_GROUP_4 = 17,
    SEVEN_DIMENSION_JOIN_GROUP_5 = 18,
    SEVEN_DIMENSION_JOIN_LABEL = 19,
    SEVEN_DATED_JOIN_GROUP_0 = 20,
    SEVEN_DATED_JOIN_GROUP_1 = 21,
    SEVEN_DATED_JOIN_GROUP_2 = 22,
    SEVEN_DATED_JOIN_GROUP_3 = 23,
    SEVEN_DATED_JOIN_GROUP_4 = 24,
    SEVEN_DATED_JOIN_GROUP_5 = 25,
    SEVEN_DATED_JOIN_GROUP_6 = 26,
    SEVEN_DATED_JOIN_FACT_KEY = 27,
    SEVEN_FACT_KEY = 28,
    SEVEN_FACT_PRICE = 29,
    SEVEN_FACT_DISCOUNT = 30,
    SEVEN_FACT_FLAG = 31,
    SEVEN_FACT_FLAG_MATCH = 32,
    SEVEN_FACT_VALUE = 33,
    SEVEN_FINAL_VALUE = 34,
    SEVEN_FINAL_GROUP_0 = 35,
    SEVEN_FINAL_GROUP_1 = 36,
    SEVEN_FINAL_GROUP_2 = 37,
    SEVEN_FINAL_GROUP_3 = 38,
    SEVEN_FINAL_GROUP_4 = 39,
    SEVEN_FINAL_GROUP_5 = 40,
    SEVEN_FINAL_GROUP_6 = 41,
    SEVEN_GROUP_ID = 42,
    SEVEN_REVENUE_SUM = 43,
    SEVEN_SELECTED_GROUP_ID = 44,
    SEVEN_PUBLIC_0 = 45,
    SEVEN_PUBLIC_1 = 46,
    SEVEN_PUBLIC_2 = 47,
    SEVEN_PUBLIC_3 = 48,
    SEVEN_PUBLIC_4 = 49,
    SEVEN_PUBLIC_5 = 50,
    SEVEN_PUBLIC_6 = 51,
    SEVEN_PUBLIC_7 = 52,
    SEVEN_DATED_JOIN_GROUP_ID = 53,
    SEVEN_FINAL_GROUP_ID = 54,
    SEVEN_MATCH_COUNT = 55,
};

enum StageSevenKeyRevenueStage : NativeStageId {
    SEVEN_DIMENSION_SCAN = 0,
    SEVEN_DIMENSION_HASH_BUILD = 1,
    SEVEN_DATED_SCAN = 2,
    SEVEN_DATED_EVALUATE = 3,
    SEVEN_DATED_HASH_BUILD = 4,
    SEVEN_ENTITY_SCAN = 5,
    SEVEN_DIMENSION_HASH_PROBE = 6,
    SEVEN_DATED_HASH_PROBE = 7,
    SEVEN_ENRICHED_HASH_BUILD = 8,
    SEVEN_FACT_SCAN = 9,
    SEVEN_FACT_EVALUATE = 10,
    SEVEN_FACT_HASH_PROBE = 11,
    SEVEN_GROUP_ENCODE = 12,
    SEVEN_GROUP_UPDATE = 13,
    SEVEN_FINAL_ORDER = 14,
    SEVEN_FINAL_PROJECT = 15,
};

constexpr NativeStateId SEVEN_DIMENSION_JOIN_STATE = 0;

constexpr NativeStateId SEVEN_DATED_JOIN_STATE = 1;

constexpr NativeStateId SEVEN_ENRICHED_JOIN_STATE = 2;

constexpr NativeStateId SEVEN_GROUP_STATE = 3;

constexpr NativeStateId SEVEN_AGGREGATE_STATE = 4;

bool CollectStageSevenKeyJoinTree(
    const LogicalOperator *source, StageSevenKeyRevenueTopNShape &shape,
    string &error) {
    vector<const LogicalProjection *> branch_projections;
    const LogicalOperator *current = source;
    while (current &&
           (current->type == LogicalOperatorType::LOGICAL_PROJECTION ||
            current->type == LogicalOperatorType::LOGICAL_FILTER)) {
        if (current->children.size() != 1) {
            error = "seven-key revenue join branch has a malformed unary wrapper";
            return false;
        }
        if (current->type == LogicalOperatorType::LOGICAL_PROJECTION) {
            branch_projections.push_back(&current->Cast<LogicalProjection>());
        }
        current = current->children[0].get();
    }
    const auto *peeled = current;
    if (!peeled) {
        error = "seven-key revenue join branch has a malformed unary wrapper";
        return false;
    }
    if (peeled->type == LogicalOperatorType::LOGICAL_GET) {
        StageSevenKeyRevenueTopNShape::Leaf leaf;
        leaf.source = source;
        leaf.get = &peeled->Cast<LogicalGet>();
        shape.leaves.push_back(leaf);
        return true;
    }
    if (peeled->type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
        peeled->children.size() != 2) {
        error = "seven-key revenue join leaves must resolve to base scans";
        return false;
    }
    for (const auto *proj : branch_projections) {
        shape.join_projections.push_back(proj);
    }
    auto &join = peeled->Cast<LogicalComparisonJoin>();
    shape.joins.push_back(&join);
    return CollectStageSevenKeyJoinTree(join.children[0].get(), shape,
                                        error) &&
           CollectStageSevenKeyJoinTree(join.children[1].get(), shape,
                                        error);
}

bool TryParseStageSevenKeyRevenueShape(
    const LogicalOperator &root, StageSevenKeyRevenueTopNShape &shape,
    string &error) {
    if (root.type != LogicalOperatorType::LOGICAL_TOP_N ||
        root.children.size() != 1) {
        error = "seven-key revenue stage graph requires a unary TOP_N root";
        return false;
    }
    shape.top_n = &root.Cast<LogicalTopN>();
    shape.ordered_source = root.children[0].get();
    const LogicalOperator *current = shape.ordered_source;
    while (current->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        if (current->children.size() != 1) {
            error = "seven-key revenue output wrapper must be unary";
            return false;
        }
        if (!shape.public_projection) {
            shape.public_projection = &current->Cast<LogicalProjection>();
        }
        current = current->children[0].get();
    }
    if (!shape.public_projection ||
        current->type !=
            LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY ||
        current->children.size() != 1) {
        error = "seven-key revenue TOP_N requires a projected grouped aggregate";
        return false;
    }
    shape.aggregate = &current->Cast<LogicalAggregate>();
    shape.aggregate_input = current->children[0].get();
    current = shape.aggregate_input;
    while (current->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        if (current->children.size() != 1) {
            error = "seven-key revenue aggregate projection must be unary";
            return false;
        }
        current = current->children[0].get();
    }
    if (current->type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
        current->children.size() != 2) {
        error = "seven-key revenue aggregate requires a three-level join tree";
        return false;
    }
    shape.join_root = &current->Cast<LogicalComparisonJoin>();
    if (!CollectStageSevenKeyJoinTree(current, shape, error) ||
        shape.leaves.size() != 4 || shape.joins.size() != 3) {
        if (error.empty()) {
            error = "seven-key revenue stage requires exactly four scans and three joins";
        }
        return false;
    }
    return true;
}

bool TryResolveStageSevenKeyColumn(
    const BoundColumnRefExpression &reference,
    const StageSevenKeyRevenueTopNShape &shape, idx_t &leaf_index,
    idx_t &scan_index, string &error) {
    const BoundColumnRefExpression *effective_ref = &reference;
    bool unwrapped = true;
    for (idx_t hops = 0; unwrapped && hops < shape.join_projections.size() + 1; ++hops) {
        unwrapped = false;
        for (const auto *proj : shape.join_projections) {
            if (effective_ref->binding.table_index != proj->table_index) {
                continue;
            }
            if (effective_ref->binding.column_index >= proj->expressions.size()) {
                error = "seven-key revenue intermediate projection column out of range";
                return false;
            }
            const Expression *mapped = StripInternalGroupedKeyWrappers(
                proj->expressions[effective_ref->binding.column_index].get());
            if (!mapped || mapped->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
                error = "seven-key revenue intermediate projection is not a direct column mapping";
                return false;
            }
            effective_ref = &mapped->Cast<BoundColumnRefExpression>();
            unwrapped = true;
            break;
        }
    }
    optional_idx resolved_leaf;
    idx_t resolved_scan = 0;
    for (idx_t index = 0; index < shape.leaves.size(); ++index) {
        idx_t candidate_scan = 0;
        string ignored;
        bool resolved = TryResolveGroupedScanBinding(
            *shape.leaves[index].source, *effective_ref,
            *shape.leaves[index].get, candidate_scan, ignored);
        if (!resolved) {
            resolved = TryResolveGroupedScanBinding(
                *shape.leaves[index].get, *effective_ref,
                *shape.leaves[index].get, candidate_scan, ignored);
        }
        if (!resolved) {
            continue;
        }
        if (resolved_leaf.IsValid()) {
            error = "seven-key revenue column resolves to multiple scans";
            return false;
        }
        resolved_leaf = index;
        resolved_scan = candidate_scan;
    }
    if (!resolved_leaf.IsValid()) {
        error = "seven-key revenue column is outside all stage scans";
        return false;
    }
    leaf_index = resolved_leaf.GetIndex();
    scan_index = resolved_scan;
    return true;
}

const Expression *ResolveStageSevenKeyAggregateInput(
    const Expression &expression,
    const StageSevenKeyRevenueTopNShape &shape, string &error) {
    const Expression *current_expression =
        StripInternalGroupedKeyWrappers(&expression);
    const LogicalOperator *current_source = shape.aggregate_input;
    while (current_expression &&
           current_expression->GetExpressionClass() ==
               ExpressionClass::BOUND_COLUMN_REF &&
           current_source != shape.join_root) {
        if (!current_source ||
            current_source->type !=
                LogicalOperatorType::LOGICAL_PROJECTION ||
            current_source->children.size() != 1) {
            error = "seven-key revenue aggregate input has an unsupported wrapper";
            return nullptr;
        }
        auto &reference =
            current_expression->Cast<BoundColumnRefExpression>();
        auto &projection = current_source->Cast<LogicalProjection>();
        if (reference.depth != 0 ||
            reference.binding.table_index != projection.table_index ||
            reference.binding.column_index >= projection.expressions.size()) {
            error = "seven-key revenue aggregate input is outside its projection";
            return nullptr;
        }
        current_expression = StripInternalGroupedKeyWrappers(
            projection.expressions[reference.binding.column_index].get());
        current_source = current_source->children[0].get();
    }
    if (!current_expression) {
        error = "seven-key revenue aggregate input expression is empty";
    }
    return current_expression;
}

bool TryResolveStageSevenKeyAggregateColumn(
    const Expression &expression,
    const StageSevenKeyRevenueTopNShape &shape, idx_t &leaf_index,
    idx_t &scan_index, string &error) {
    const auto *resolved =
        ResolveStageSevenKeyAggregateInput(expression, shape, error);
    if (!resolved || resolved->GetExpressionClass() !=
                         ExpressionClass::BOUND_COLUMN_REF) {
        error = "seven-key revenue grouped input must be a direct scan column";
        return false;
    }
    auto &reference = resolved->Cast<BoundColumnRefExpression>();
    return reference.depth == 0 &&
           TryResolveStageSevenKeyColumn(reference, shape, leaf_index,
                                         scan_index, error);
}

bool TryParseStageSevenKeyLeafFilters(
    const StageSevenKeyRevenueTopNShape::Leaf &leaf,
    StageSevenKeyLeafFilters &filters, string &error) {
    for (auto &entry : leaf.get->table_filters.filters) {
        auto scan_index = FindScanColumn(*leaf.get, entry.first);
        if (!scan_index.IsValid()) {
            error = "seven-key revenue scan filter column is unavailable";
            return false;
        }
        const auto *filter = StageUnwrapOptionalTableFilter(*entry.second);
        if (!filter) {
            error = "seven-key revenue scan contains an empty optional filter";
            return false;
        }
        if (entry.second->filter_type == TableFilterType::OPTIONAL_FILTER) {
            continue;
        }
        const auto &type =
            NativeScanColumnType(*leaf.get, scan_index.GetIndex());
        if (type.id() == LogicalTypeId::VARCHAR &&
            filter->filter_type ==
                TableFilterType::CONSTANT_COMPARISON &&
            !filters.string_equal_column.IsValid()) {
            auto &comparison = filter->Cast<ConstantFilter>();
            if (comparison.comparison_type !=
                    ExpressionType::COMPARE_EQUAL ||
                comparison.constant.IsNull() ||
                comparison.constant.type().id() !=
                    LogicalTypeId::VARCHAR) {
                error = "seven-key revenue string predicate must be exact equality";
                return false;
            }
            filters.string_equal_column = scan_index;
            filters.string_equal_literal =
                comparison.constant.GetValue<string>();
            continue;
        }
        if (type.id() == LogicalTypeId::DATE &&
            !filters.date_window_column.IsValid()) {
            bool saw_lower = false;
            bool saw_upper = false;
            date_t lower;
            date_t upper;
            if (!ParseStageDateWindow(*filter, saw_lower, saw_upper, lower,
                                      upper) ||
                !saw_lower || !saw_upper || lower.days >= upper.days) {
                error = "seven-key revenue date predicate must be one [lower, upper) window";
                return false;
            }
            filters.date_window_column = scan_index;
            filters.date_lower = lower;
            filters.date_upper = upper;
            continue;
        }
        error = "seven-key revenue scan contains an extra semantic filter (scan=" +
                std::to_string(scan_index.GetIndex()) + ", logical=" +
                type.ToString() + ", filter=" +
                std::to_string(static_cast<uint8_t>(filter->filter_type));
        if (filter->filter_type ==
            TableFilterType::CONSTANT_COMPARISON) {
            auto &comparison = filter->Cast<ConstantFilter>();
            error += ", comparison=" +
                     std::to_string(static_cast<uint8_t>(
                         comparison.comparison_type)) +
                     ", value=" + comparison.constant.ToString();
        }
        error += ")";
        return false;
    }
    if (filters.string_equal_column.IsValid() &&
        filters.date_window_column.IsValid()) {
        error = "seven-key revenue scan cannot combine role-defining filters";
        return false;
    }
    return true;
}

bool TryParseStageSevenKeyScanRoles(
    const StageSevenKeyRevenueTopNShape &shape,
    StageSevenKeyRevenueTopNRoles &roles,
    vector<StageSevenKeyLeafFilters> &filters, string &error) {
    filters.resize(shape.leaves.size());
    optional_idx dated;
    optional_idx fact;
    for (idx_t index = 0; index < shape.leaves.size(); ++index) {
        if (!ValidateStageGroupedScan(*shape.leaves[index].get, error) ||
            !TryParseStageSevenKeyLeafFilters(shape.leaves[index],
                                              filters[index], error)) {
            return false;
        }
        if (filters[index].date_window_column.IsValid()) {
            if (dated.IsValid()) {
                error = "seven-key revenue contains multiple date-window scans";
                return false;
            }
            dated = index;
        } else if (filters[index].string_equal_column.IsValid()) {
            if (fact.IsValid()) {
                error = "seven-key revenue contains multiple string-filter scans";
                return false;
            }
            fact = index;
        }
    }
    if (!dated.IsValid() || !fact.IsValid()) {
        error = "seven-key revenue requires one date window and one string equality";
        return false;
    }
    roles.dated_leaf = dated.GetIndex();
    roles.fact_leaf = fact.GetIndex();
    roles.dated_date =
        filters[roles.dated_leaf].date_window_column.GetIndex();
    roles.date_lower = filters[roles.dated_leaf].date_lower;
    roles.date_upper = filters[roles.dated_leaf].date_upper;
    roles.fact_flag =
        filters[roles.fact_leaf].string_equal_column.GetIndex();
    roles.flag_literal = filters[roles.fact_leaf].string_equal_literal;
    return true;
}

bool TryParseStageSevenKeyGroups(
    const StageSevenKeyRevenueTopNShape &shape,
    StageSevenKeyRevenueTopNRoles &roles, string &error) {
    auto &aggregate = *shape.aggregate;
    if (aggregate.groups.size() != 7 ||
        aggregate.expressions.size() != 1 ||
        !TryValidateCanonicalGroupingSet(aggregate, error)) {
        if (error.empty()) {
            error = "seven-key revenue requires exactly seven groups and one aggregate";
        }
        return false;
    }
    roles.group_leaves.clear();
    roles.group_scan_indices.clear();
    roles.group_types.clear();
    vector<vector<idx_t>> positions(shape.leaves.size());
    for (idx_t group = 0; group < aggregate.groups.size(); ++group) {
        idx_t leaf = 0;
        idx_t scan = 0;
        if (!TryResolveStageSevenKeyAggregateColumn(
                *aggregate.groups[group], shape, leaf, scan, error)) {
            return false;
        }
        const auto type = NativeScanColumnType(*shape.leaves[leaf].get,
                                               scan);
        const bool supported = type.id() == LogicalTypeId::BIGINT ||
                               type.id() == LogicalTypeId::VARCHAR ||
                               IsExactStageRevenueDecimal(
                                   type, 15, 2, PhysicalType::INT64);
        if (!supported) {
            error = "seven-key revenue group type is not BIGINT, VARCHAR, or DECIMAL(15,2)";
            return false;
        }
        roles.group_leaves.push_back(leaf);
        roles.group_scan_indices.push_back(scan);
        roles.group_types.push_back(type);
        positions[leaf].push_back(group);
    }

    optional_idx entity;
    optional_idx dimension;
    for (idx_t leaf = 0; leaf < shape.leaves.size(); ++leaf) {
        if (leaf == roles.dated_leaf || leaf == roles.fact_leaf) {
            if (!positions[leaf].empty()) {
                error = "seven-key revenue filtered scans cannot contribute group keys";
                return false;
            }
            continue;
        }
        if (positions[leaf].size() == 6 && !entity.IsValid()) {
            idx_t bigint_count = 0;
            idx_t decimal_count = 0;
            idx_t varchar_count = 0;
            for (auto position : positions[leaf]) {
                const auto &type = roles.group_types[position];
                bigint_count += type.id() == LogicalTypeId::BIGINT;
                decimal_count += type.id() == LogicalTypeId::DECIMAL;
                varchar_count += type.id() == LogicalTypeId::VARCHAR;
            }
            if (bigint_count == 1 && decimal_count == 1 &&
                varchar_count == 4) {
                entity = leaf;
                continue;
            }
        }
        if (positions[leaf].size() == 1 && !dimension.IsValid() &&
            roles.group_types[positions[leaf][0]].id() ==
                LogicalTypeId::VARCHAR) {
            dimension = leaf;
            continue;
        }
        error = "seven-key revenue unfiltered scans do not provide the exact six-plus-one group layout";
        return false;
    }
    if (!entity.IsValid() || !dimension.IsValid()) {
        error = "seven-key revenue group-source roles are incomplete";
        return false;
    }
    roles.entity_leaf = entity.GetIndex();
    roles.dimension_leaf = dimension.GetIndex();
    roles.entity_group_positions = positions[roles.entity_leaf];
    roles.dimension_group_position = positions[roles.dimension_leaf][0];
    roles.dimension_group =
        roles.group_scan_indices[roles.dimension_group_position];
    for (auto position : roles.entity_group_positions) {
        if (roles.group_types[position].id() == LogicalTypeId::BIGINT) {
            roles.entity_key_group_position = position;
            roles.entity_key = roles.group_scan_indices[position];
            break;
        }
    }
    return true;
}

bool StageSevenKeyColumnIsNotNull(const TableCatalogEntry &table,
                                  LogicalIndex column) {
    for (const auto &constraint : table.GetConstraints()) {
        if (constraint->type == ConstraintType::NOT_NULL &&
            constraint->Cast<NotNullConstraint>().index == column) {
            return true;
        }
    }
    return false;
}

bool StageSevenKeyScanHasUniqueKey(const LogicalGet &get,
                                   const vector<idx_t> &scan_indices) {
    if (!get.bind_data || scan_indices.empty()) {
        return false;
    }
    const auto &column_ids = get.GetColumnIds();
    vector<LogicalIndex> target_columns;
    target_columns.reserve(scan_indices.size());
    for (const auto scan_index : scan_indices) {
        if (scan_index >= column_ids.size() ||
            column_ids[scan_index].IsVirtualColumn()) {
            return false;
        }
        target_columns.push_back(column_ids[scan_index].ToLogical());
    }
    std::sort(target_columns.begin(), target_columns.end());
    if (std::adjacent_find(target_columns.begin(), target_columns.end()) !=
        target_columns.end()) {
        return false;
    }

    const auto &table = get.bind_data->Cast<TableScanBindData>().table;
    for (const auto &constraint : table.GetConstraints()) {
        if (constraint->type != ConstraintType::UNIQUE) {
            continue;
        }
        const auto &unique = constraint->Cast<UniqueConstraint>();
        auto unique_columns = unique.GetLogicalIndexes(table.GetColumns());
        std::sort(unique_columns.begin(), unique_columns.end());
        if (unique_columns != target_columns) {
            continue;
        }
        if (unique.IsPrimaryKey() ||
            std::all_of(
                unique_columns.begin(), unique_columns.end(),
                [&](LogicalIndex column) {
                    return StageSevenKeyColumnIsNotNull(table, column);
                })) {
            return true;
        }
    }
    return false;
}

bool TryDeriveRepresentativeGrouping(
    const StageSevenKeyRevenueTopNShape &shape,
    const StageSevenKeyRevenueTopNRoles &roles) {
    // The entity key determines every value from its own row.  The joined
    // dimension value is also single-valued only when the dimension join key
    // is unique.  INNER equality joins then preserve this determinant through
    // the remaining duplicate-producing fact joins.
    return StageSevenKeyScanHasUniqueKey(
               *shape.leaves[roles.entity_leaf].get,
               vector<idx_t> {roles.entity_key}) &&
           StageSevenKeyScanHasUniqueKey(
               *shape.leaves[roles.dimension_leaf].get,
               vector<idx_t> {roles.dimension_key});
}

bool TryParseStageSevenKeyJoin(
    const LogicalComparisonJoin &join,
    const StageSevenKeyRevenueTopNShape &shape,
    StageSevenKeyRevenueTopNRoles &roles, bool &saw_dimension_entity,
    bool &saw_entity_dated, bool &saw_dated_fact, string &error) {
    if (join.join_type != JoinType::INNER || join.conditions.size() != 1 ||
        join.predicate ||
        join.conditions[0].comparison != ExpressionType::COMPARE_EQUAL ||
        join.conditions[0].left->GetExpressionClass() !=
            ExpressionClass::BOUND_COLUMN_REF ||
        join.conditions[0].right->GetExpressionClass() !=
            ExpressionClass::BOUND_COLUMN_REF) {
        error = "seven-key revenue requires three predicate-free INNER equality joins";
        return false;
    }
    auto &left =
        join.conditions[0].left->Cast<BoundColumnRefExpression>();
    auto &right =
        join.conditions[0].right->Cast<BoundColumnRefExpression>();
    idx_t left_leaf = 0;
    idx_t left_scan = 0;
    idx_t right_leaf = 0;
    idx_t right_scan = 0;
    if (left.depth != 0 || right.depth != 0 ||
        !TryResolveStageSevenKeyColumn(left, shape, left_leaf, left_scan,
                                       error) ||
        !TryResolveStageSevenKeyColumn(right, shape, right_leaf,
                                       right_scan, error) ||
        left_leaf == right_leaf) {
        error = "seven-key revenue join keys must be direct columns on distinct scans";
        return false;
    }
    const auto &left_type = NativeScanColumnType(
        *shape.leaves[left_leaf].get, left_scan);
    const auto &right_type = NativeScanColumnType(
        *shape.leaves[right_leaf].get, right_scan);
    if (left_type != right_type ||
        (left_type.id() != LogicalTypeId::INTEGER &&
         left_type.id() != LogicalTypeId::BIGINT)) {
        error = "seven-key revenue join key carriers must match as INTEGER or BIGINT";
        return false;
    }
    auto is_edge = [&](idx_t first, idx_t second, idx_t expected_first,
                       idx_t expected_second) {
        return (first == expected_first && second == expected_second) ||
               (first == expected_second && second == expected_first);
    };
    auto index_for = [&](idx_t wanted_leaf) {
        return left_leaf == wanted_leaf ? left_scan : right_scan;
    };
    if (is_edge(left_leaf, right_leaf, roles.dimension_leaf,
                roles.entity_leaf)) {
        if (left_type.id() != LogicalTypeId::INTEGER) {
            error = "seven-key revenue first join edge requires exact INTEGER keys";
            return false;
        }
        if (saw_dimension_entity) {
            error = "seven-key revenue duplicates its first join edge";
            return false;
        }
        saw_dimension_entity = true;
        roles.dimension_key = index_for(roles.dimension_leaf);
        roles.entity_dimension_key = index_for(roles.entity_leaf);
        return true;
    }
    if (is_edge(left_leaf, right_leaf, roles.entity_leaf,
                roles.dated_leaf)) {
        if (left_type.id() != LogicalTypeId::BIGINT) {
            error = "seven-key revenue second join edge requires exact BIGINT keys";
            return false;
        }
        if (saw_entity_dated) {
            error = "seven-key revenue duplicates its second join edge";
            return false;
        }
        saw_entity_dated = true;
        const auto entity_key = index_for(roles.entity_leaf);
        if (entity_key != roles.entity_key) {
            error = "seven-key revenue entity join key must be its grouped BIGINT key";
            return false;
        }
        roles.dated_entity_key = index_for(roles.dated_leaf);
        return true;
    }
    if (is_edge(left_leaf, right_leaf, roles.dated_leaf,
                roles.fact_leaf)) {
        if (left_type.id() != LogicalTypeId::BIGINT) {
            error = "seven-key revenue third join edge requires exact BIGINT keys";
            return false;
        }
        if (saw_dated_fact) {
            error = "seven-key revenue duplicates its third join edge";
            return false;
        }
        saw_dated_fact = true;
        roles.dated_fact_key = index_for(roles.dated_leaf);
        roles.fact_key = index_for(roles.fact_leaf);
        return true;
    }
    error = "seven-key revenue joins must form the required four-scan chain";
    return false;
}

bool TryParseStageSevenKeyJoinRoles(
    const StageSevenKeyRevenueTopNShape &shape,
    StageSevenKeyRevenueTopNRoles &roles, string &error) {
    bool saw_dimension_entity = false;
    bool saw_entity_dated = false;
    bool saw_dated_fact = false;
    for (auto *join : shape.joins) {
        if (!TryParseStageSevenKeyJoin(
                *join, shape, roles, saw_dimension_entity,
                saw_entity_dated, saw_dated_fact, error)) {
            return false;
        }
    }
    if (!saw_dimension_entity || !saw_entity_dated ||
        !saw_dated_fact ||
        roles.entity_dimension_key == roles.entity_key ||
        roles.dated_entity_key == roles.dated_fact_key) {
        error = "seven-key revenue join chain is incomplete or reuses a key";
        return false;
    }
    return true;
}

bool TryParseStageSevenKeyAggregate(
    const StageSevenKeyRevenueTopNShape &shape,
    StageSevenKeyRevenueTopNRoles &roles, string &error) {
    auto &aggregate = *shape.aggregate;
    auto &aggregate_expression = *aggregate.expressions[0];
    if (aggregate_expression.GetExpressionClass() !=
        ExpressionClass::BOUND_AGGREGATE) {
        error = "seven-key revenue aggregate is not bound";
        return false;
    }
    auto &sum = aggregate_expression.Cast<BoundAggregateExpression>();
    if ((!StringUtil::CIEquals(sum.function.name, "sum") &&
         !StringUtil::CIEquals(sum.function.name, "sum_no_overflow")) ||
        sum.IsDistinct() || sum.filter || sum.order_bys ||
        sum.children.size() != 1 ||
        !IsExactStageRevenueDecimal(sum.return_type, 38, 4,
                                    PhysicalType::INT128)) {
        error = "seven-key revenue aggregate must be one plain DECIMAL(38,4) SUM";
        return false;
    }
    const auto *sum_input =
        ResolveStageSevenKeyAggregateInput(*sum.children[0], shape, error);
    if (!sum_input || sum_input->GetExpressionClass() !=
                          ExpressionClass::BOUND_FUNCTION) {
        error = "seven-key revenue SUM input must be an exact DECIMAL product";
        return false;
    }
    auto &product = sum_input->Cast<BoundFunctionExpression>();
    if (product.function.name != "*" || product.children.size() != 2 ||
        !IsExactStageRevenueDecimal(product.return_type, 18, 4,
                                    PhysicalType::INT64) ||
        product.children[1]->GetExpressionClass() !=
            ExpressionClass::BOUND_FUNCTION) {
        error = "seven-key revenue SUM input must be DECIMAL(18,4) value times factor";
        return false;
    }
    idx_t price_leaf = 0;
    idx_t price_index = 0;
    if (!TryResolveStageSevenKeyAggregateColumn(
            *product.children[0], shape, price_leaf, price_index, error) ||
        price_leaf != roles.fact_leaf) {
        error = "seven-key revenue value must be a direct filtered-fact column";
        return false;
    }
    auto &subtract = product.children[1]->Cast<BoundFunctionExpression>();
    if (subtract.function.name != "-" || subtract.children.size() != 2 ||
        !IsExactStageRevenueDecimal(subtract.return_type, 16, 2,
                                    PhysicalType::INT64) ||
        subtract.children[0]->GetExpressionClass() !=
            ExpressionClass::BOUND_CONSTANT) {
        error = "seven-key revenue factor must be exact DECIMAL(16,2) subtraction";
        return false;
    }
    auto &one = subtract.children[0]->Cast<BoundConstantExpression>().value;
    idx_t discount_leaf = 0;
    idx_t discount_index = 0;
    if (one.IsNull() || one.type().id() != LogicalTypeId::DECIMAL ||
        one.GetValueUnsafe<int64_t>() != 100 ||
        !TryResolveStageSevenKeyAggregateColumn(
            *subtract.children[1], shape, discount_leaf, discount_index,
            error) ||
        discount_leaf != roles.fact_leaf ||
        !IsExactStageRevenueDecimal(
            NativeScanColumnType(*shape.leaves[price_leaf].get,
                                 price_index),
            15, 2, PhysicalType::INT64) ||
        !IsExactStageRevenueDecimal(
            NativeScanColumnType(*shape.leaves[discount_leaf].get,
                                 discount_index),
            15, 2, PhysicalType::INT64) ||
        price_index == discount_index) {
        error = "seven-key revenue inputs must be distinct DECIMAL(15,2) columns and exact 1.00";
        return false;
    }
    roles.fact_price = price_index;
    roles.fact_discount = discount_index;

    auto &top_n = *shape.top_n;
    if (top_n.limit != 20 || top_n.offset != 0 ||
        top_n.orders.size() != 1 ||
        top_n.orders[0].type != OrderType::DESCENDING) {
        error = "seven-key revenue TOP_N must be LIMIT 20 ordered by SUM descending";
        return false;
    }
    idx_t revenue_order_source = 0;
    if (!TryResolveStageAggregateOutput(
            *top_n.orders[0].expression, *shape.ordered_source,
            aggregate, revenue_order_source, error) ||
        revenue_order_source != 7) {
        error = "seven-key revenue TOP_N must order by its sole aggregate";
        return false;
    }
    roles.revenue_nulls_first =
        top_n.orders[0].null_order == OrderByNullType::NULLS_FIRST;

    roles.public_output_sources.clear();
    roles.public_output_types.clear();
    for (auto &expression : shape.public_projection->expressions) {
        idx_t source = 0;
        if (!TryResolveStageAggregateOutput(
                *expression, *shape.public_projection->children[0],
                aggregate, source, error)) {
            return false;
        }
        roles.public_output_sources.push_back(source);
        roles.public_output_types.push_back(expression->return_type);
    }
    auto sorted_sources = roles.public_output_sources;
    std::sort(sorted_sources.begin(), sorted_sources.end());
    if (sorted_sources != vector<idx_t>({0, 1, 2, 3, 4, 5, 6, 7}) ||
        roles.public_output_types.size() != 8) {
        error = "seven-key revenue public projection must be an exact eight-column permutation";
        return false;
    }
    for (idx_t output = 0; output < 8; ++output) {
        const auto source = roles.public_output_sources[output];
        const auto expected = source < 7
                                  ? roles.group_types[source]
                                  : LogicalType::DECIMAL(38, 4);
        if (roles.public_output_types[output] != expected) {
            error = "seven-key revenue public output type differs from its source";
            return false;
        }
    }
    return true;
}

void BuildStageSevenKeyDateRuntime(
    const StageSevenKeyRevenueTopNRoles &roles,
    NativeStageEvaluateRuntimeSpec &runtime) {
    runtime.stage_id = SEVEN_DATED_EVALUATE;
    runtime.expression_input_slots = {SEVEN_DATED_DATE};
    auto &instructions = runtime.expression_instructions;
    AddStageExpressionColumn(instructions, 0,
                             TQEX_EXPRESSION_SCALAR_DATE);
    AddStageExpressionConstant(instructions, TQEX_EXPRESSION_SCALAR_DATE,
                               roles.date_lower.days);
    AddStageExpressionOp(instructions,
                         TQEX_EXPRESSION_OPCODE_GREATER_THAN_OR_EQUAL,
                         TQEX_EXPRESSION_SCALAR_BOOL);
    AddStageExpressionColumn(instructions, 0,
                             TQEX_EXPRESSION_SCALAR_DATE);
    AddStageExpressionConstant(instructions, TQEX_EXPRESSION_SCALAR_DATE,
                               roles.date_upper.days);
    AddStageExpressionOp(instructions, TQEX_EXPRESSION_OPCODE_LESS_THAN,
                         TQEX_EXPRESSION_SCALAR_BOOL);
    AddStageExpressionOp(instructions, TQEX_EXPRESSION_OPCODE_AND,
                         TQEX_EXPRESSION_SCALAR_BOOL);
    AddStageExpressionOutput(runtime, SEVEN_DATED_PREDICATE, 0,
                             TQEX_EXPRESSION_SCALAR_BOOL);
    runtime.intersect_selection = true;
    runtime.predicate_slot = SEVEN_DATED_PREDICATE;
}

void BuildStageSevenKeyFactRuntime(
    const StageSevenKeyRevenueTopNRoles &roles,
    NativeStageEvaluateRuntimeSpec &runtime) {
    runtime.stage_id = SEVEN_FACT_EVALUATE;
    runtime.string_bools.push_back(MakeStageStringBool(
        SEVEN_FACT_FLAG, SEVEN_FACT_FLAG_MATCH,
        TQEX_STRING_PREDICATE_EQ, roles.flag_literal));
    runtime.expression_input_slots = {SEVEN_FACT_PRICE,
                                      SEVEN_FACT_DISCOUNT};
    auto &instructions = runtime.expression_instructions;
    AddStageExpressionColumn(instructions, 0,
                             TQEX_EXPRESSION_SCALAR_INT64);
    AddStageExpressionConstant(instructions,
                               TQEX_EXPRESSION_SCALAR_INT64, 100);
    AddStageExpressionColumn(instructions, 1,
                             TQEX_EXPRESSION_SCALAR_INT64);
    tqex_expression_instruction subtract {};
    subtract.opcode = TQEX_EXPRESSION_OPCODE_DECIMAL_SUBTRACT;
    subtract.result_type = TQEX_EXPRESSION_SCALAR_INT64;
    subtract.input_index = -1;
    subtract.int64_value = TQEX_EXPRESSION_DECIMAL_METADATA(16, 2);
    instructions.push_back(subtract);
    tqex_expression_instruction multiply {};
    multiply.opcode = TQEX_EXPRESSION_OPCODE_DECIMAL_MULTIPLY;
    multiply.result_type = TQEX_EXPRESSION_SCALAR_INT64;
    multiply.input_index = -1;
    multiply.int64_value = TQEX_EXPRESSION_DECIMAL_METADATA(18, 4);
    instructions.push_back(multiply);
    AddStageExpressionOutput(runtime, SEVEN_FACT_VALUE, 0,
                             TQEX_EXPRESSION_SCALAR_INT64);
    runtime.intersect_selection = true;
    runtime.predicate_slot = SEVEN_FACT_FLAG_MATCH;
}

NativeStageSlotType StageSevenKeySlotType(const LogicalType &type,
                                          bool nullable) {
    if (type.id() == LogicalTypeId::BIGINT) {
        return NativeStageSlotType(NativeStageLogicalType::BIGINT,
                                   NativeStagePhysicalType::INT64,
                                   nullable);
    }
    if (type.id() == LogicalTypeId::VARCHAR) {
        return NativeStageSlotType(NativeStageLogicalType::VARCHAR,
                                   NativeStagePhysicalType::STRING,
                                   nullable);
    }
    return NativeStageSlotType(NativeStageLogicalType::DECIMAL,
                               NativeStagePhysicalType::INT64, nullable,
                               15, 2);
}

unique_ptr<NativePlan> BuildStageSevenKeyRevenuePlan(
    const StageSevenKeyRevenueTopNShape &shape,
    const StageSevenKeyRevenueTopNRoles &roles, string &error) {
    auto plan = make_uniq<NativePlan>();
    plan->kind = NativePlanKind::STAGE_GRAPH;
    plan->types = roles.public_output_types;
    plan->supports_gpu = true;
    plan->supports_hybrid = true;
    plan->stage_requires_batch_bool_selection = true;

    NativeStageEvaluateRuntimeSpec dated_evaluate;
    BuildStageSevenKeyDateRuntime(roles, dated_evaluate);
    NativeStageEvaluateRuntimeSpec fact_evaluate;
    BuildStageSevenKeyFactRuntime(roles, fact_evaluate);

    vector<NativeTypedSlot> slots;
    auto add = [&](NativeSlotId id, NativeStageLogicalType logical,
                   NativeStagePhysicalType physical, bool nullable,
                   uint8_t width = 0, uint8_t scale = 0) {
        slots.emplace_back(
            id, NativeStageSlotType(logical, physical, nullable, width,
                                    scale));
    };
    add(SEVEN_DIMENSION_KEY, NativeStageLogicalType::INTEGER,
        NativeStagePhysicalType::INT32, true);
    add(SEVEN_DIMENSION_GROUP, NativeStageLogicalType::VARCHAR,
        NativeStagePhysicalType::STRING, true);
    add(SEVEN_DATED_ENTITY_KEY, NativeStageLogicalType::BIGINT,
        NativeStagePhysicalType::INT64, true);
    add(SEVEN_DATED_FACT_KEY, NativeStageLogicalType::BIGINT,
        NativeStagePhysicalType::INT64, true);
    add(SEVEN_DATED_DATE, NativeStageLogicalType::DATE,
        NativeStagePhysicalType::INT32, true);
    add(SEVEN_DATED_PREDICATE, NativeStageLogicalType::BOOLEAN,
        NativeStagePhysicalType::BOOL, true);
    add(SEVEN_ENTITY_DIMENSION_KEY, NativeStageLogicalType::INTEGER,
        NativeStagePhysicalType::INT32, true);
    for (idx_t index = 0; index < 6; ++index) {
        slots.emplace_back(
            SEVEN_ENTITY_GROUP_0 + NumericCast<NativeSlotId>(index),
            StageSevenKeySlotType(
                roles.group_types[roles.entity_group_positions[index]],
                true));
        slots.emplace_back(
            SEVEN_DIMENSION_JOIN_GROUP_0 +
                NumericCast<NativeSlotId>(index),
            StageSevenKeySlotType(
                roles.group_types[roles.entity_group_positions[index]],
                true));
    }
    add(SEVEN_DIMENSION_JOIN_LABEL, NativeStageLogicalType::VARCHAR,
        NativeStagePhysicalType::STRING, true);
    for (idx_t index = 0; index < 7; ++index) {
        slots.emplace_back(
            SEVEN_DATED_JOIN_GROUP_0 + NumericCast<NativeSlotId>(index),
            StageSevenKeySlotType(roles.group_types[index], true));
    }
    add(SEVEN_DATED_JOIN_FACT_KEY, NativeStageLogicalType::BIGINT,
        NativeStagePhysicalType::INT64, true);
    add(SEVEN_FACT_KEY, NativeStageLogicalType::BIGINT,
        NativeStagePhysicalType::INT64, true);
    add(SEVEN_FACT_PRICE, NativeStageLogicalType::DECIMAL,
        NativeStagePhysicalType::INT64, true, 15, 2);
    add(SEVEN_FACT_DISCOUNT, NativeStageLogicalType::DECIMAL,
        NativeStagePhysicalType::INT64, true, 15, 2);
    add(SEVEN_FACT_FLAG, NativeStageLogicalType::VARCHAR,
        NativeStagePhysicalType::STRING, true);
    add(SEVEN_FACT_FLAG_MATCH, NativeStageLogicalType::BOOLEAN,
        NativeStagePhysicalType::BOOL, true);
    add(SEVEN_FACT_VALUE, NativeStageLogicalType::DECIMAL,
        NativeStagePhysicalType::INT64, true, 18, 4);
    add(SEVEN_FINAL_VALUE, NativeStageLogicalType::DECIMAL,
        NativeStagePhysicalType::INT64, true, 18, 4);
    for (idx_t index = 0; index < 7; ++index) {
        slots.emplace_back(
            SEVEN_FINAL_GROUP_0 + NumericCast<NativeSlotId>(index),
            StageSevenKeySlotType(roles.group_types[index], true));
    }
    add(SEVEN_GROUP_ID, NativeStageLogicalType::BIGINT,
        NativeStagePhysicalType::INT64, false);
    add(SEVEN_REVENUE_SUM, NativeStageLogicalType::DECIMAL,
        NativeStagePhysicalType::INT128_RESULT, true, 38, 4);
    add(SEVEN_SELECTED_GROUP_ID, NativeStageLogicalType::BIGINT,
        NativeStagePhysicalType::INT64, false);
    if (roles.representative_grouping) {
        add(SEVEN_DATED_JOIN_GROUP_ID, NativeStageLogicalType::BIGINT,
            NativeStagePhysicalType::INT64, false);
        add(SEVEN_FINAL_GROUP_ID, NativeStageLogicalType::BIGINT,
            NativeStagePhysicalType::INT64, false);
        add(SEVEN_MATCH_COUNT, NativeStageLogicalType::BIGINT,
            NativeStagePhysicalType::INT64, false);
    }
    const vector<NativeSlotId> public_slots {
        SEVEN_PUBLIC_0, SEVEN_PUBLIC_1, SEVEN_PUBLIC_2, SEVEN_PUBLIC_3,
        SEVEN_PUBLIC_4, SEVEN_PUBLIC_5, SEVEN_PUBLIC_6, SEVEN_PUBLIC_7};
    for (idx_t output = 0; output < 8; ++output) {
        const auto source = roles.public_output_sources[output];
        if (source < 7) {
            slots.emplace_back(public_slots[output],
                               StageSevenKeySlotType(
                                   roles.group_types[source], true));
        } else {
            add(public_slots[output], NativeStageLogicalType::DECIMAL,
                NativeStagePhysicalType::INT128_RESULT, true, 38, 4);
        }
    }

    const vector<NativeSlotId> dimension_scan_slots {
        SEVEN_DIMENSION_KEY, SEVEN_DIMENSION_GROUP};
    const vector<NativeSlotId> dated_scan_slots {
        SEVEN_DATED_ENTITY_KEY, SEVEN_DATED_FACT_KEY, SEVEN_DATED_DATE};
    vector<NativeSlotId> entity_scan_slots {SEVEN_ENTITY_DIMENSION_KEY};
    for (idx_t index = 0; index < 6; ++index) {
        entity_scan_slots.push_back(
            SEVEN_ENTITY_GROUP_0 + NumericCast<NativeSlotId>(index));
    }
    vector<NativeSlotId> dimension_join_outputs;
    for (idx_t index = 0; index < 6; ++index) {
        dimension_join_outputs.push_back(
            SEVEN_DIMENSION_JOIN_GROUP_0 +
            NumericCast<NativeSlotId>(index));
    }
    dimension_join_outputs.push_back(SEVEN_DIMENSION_JOIN_LABEL);
    vector<NativeSlotId> dimension_join_groups(7);
    idx_t entity_ordinal = 0;
    for (idx_t group = 0; group < 7; ++group) {
        if (group == roles.dimension_group_position) {
            dimension_join_groups[group] = SEVEN_DIMENSION_JOIN_LABEL;
        } else {
            dimension_join_groups[group] =
                SEVEN_DIMENSION_JOIN_GROUP_0 +
                NumericCast<NativeSlotId>(entity_ordinal++);
        }
    }
    vector<NativeSlotId> dated_join_groups;
    vector<NativeSlotId> dated_join_outputs;
    for (idx_t index = 0; index < 7; ++index) {
        const auto slot =
            SEVEN_DATED_JOIN_GROUP_0 + NumericCast<NativeSlotId>(index);
        dated_join_groups.push_back(slot);
        dated_join_outputs.push_back(slot);
    }
    dated_join_outputs.push_back(SEVEN_DATED_JOIN_FACT_KEY);
    const vector<NativeSlotId> proven_dated_join_outputs {
        SEVEN_DATED_JOIN_GROUP_ID, SEVEN_DATED_JOIN_FACT_KEY};
    const vector<NativeSlotId> fact_scan_slots {
        SEVEN_FACT_KEY, SEVEN_FACT_PRICE, SEVEN_FACT_DISCOUNT,
        SEVEN_FACT_FLAG};
    vector<NativeSlotId> final_group_slots;
    vector<NativeSlotId> final_outputs {SEVEN_FINAL_VALUE};
    for (idx_t index = 0; index < 7; ++index) {
        const auto slot =
            SEVEN_FINAL_GROUP_0 + NumericCast<NativeSlotId>(index);
        final_group_slots.push_back(slot);
        final_outputs.push_back(slot);
    }
    const vector<NativeSlotId> proven_final_outputs {
        SEVEN_FINAL_VALUE, SEVEN_FINAL_GROUP_ID};

    const uint64_t build_morsel_rows =
        roles.representative_grouping ? 2ULL * 1024ULL * 1024ULL
                                      : 262144ULL;
    const uint64_t fact_morsel_rows =
        roles.representative_grouping ? 8ULL * 1024ULL * 1024ULL
                                      : 262144ULL;
    vector<NativeScanStageSpec> scan_specs;
    scan_specs.emplace_back(0, dimension_scan_slots,
                            build_morsel_rows,
                            64ULL * 1024ULL * 1024ULL);
    scan_specs.emplace_back(1, dated_scan_slots, build_morsel_rows,
                            64ULL * 1024ULL * 1024ULL);
    scan_specs.emplace_back(2, entity_scan_slots, build_morsel_rows,
                            64ULL * 1024ULL * 1024ULL);
    scan_specs.emplace_back(3, fact_scan_slots, fact_morsel_rows,
                            64ULL * 1024ULL * 1024ULL);
    vector<NativeEvaluateStageSpec> evaluate_specs;
    evaluate_specs.emplace_back(
        dated_evaluate.expression_input_slots,
        vector<NativeSlotId> {SEVEN_DATED_PREDICATE},
        SEVEN_DATED_PREDICATE, true,
        NumericCast<uint32_t>(
            dated_evaluate.expression_instructions.size()));
    const auto fact_evaluate_spec =
        NumericCast<uint32_t>(evaluate_specs.size());
    evaluate_specs.emplace_back(
        fact_scan_slots,
        vector<NativeSlotId> {SEVEN_FACT_FLAG_MATCH, SEVEN_FACT_VALUE},
        SEVEN_FACT_FLAG_MATCH, true,
        NumericCast<uint32_t>(
            fact_evaluate.string_bools.size() +
            fact_evaluate.expression_instructions.size()));
    vector<NativeHashBuildStageSpec> build_specs;
    build_specs.emplace_back(
        SEVEN_DIMENSION_JOIN_STATE, NativeStageJoinKind::INNER, true,
        vector<NativeSlotId> {SEVEN_DIMENSION_KEY},
        vector<NativeSlotId> {SEVEN_DIMENSION_GROUP}, 1024,
        10ULL * 1024ULL * 1024ULL);
    build_specs.emplace_back(
        SEVEN_DATED_JOIN_STATE, NativeStageJoinKind::INNER, true,
        vector<NativeSlotId> {SEVEN_DATED_ENTITY_KEY},
        vector<NativeSlotId> {SEVEN_DATED_FACT_KEY}, 1048576,
        10ULL * 1024ULL * 1024ULL);
    build_specs.emplace_back(
        SEVEN_ENRICHED_JOIN_STATE, NativeStageJoinKind::INNER, true,
        vector<NativeSlotId> {SEVEN_DATED_JOIN_FACT_KEY},
        roles.representative_grouping
            ? vector<NativeSlotId> {SEVEN_DATED_JOIN_GROUP_ID}
            : dated_join_groups,
        1048576, 10ULL * 1024ULL * 1024ULL);
    vector<NativeHashProbeStageSpec> probe_specs;
    vector<NativeSlotId> entity_payload(entity_scan_slots.begin() + 1,
                                        entity_scan_slots.end());
    probe_specs.emplace_back(
        SEVEN_DIMENSION_JOIN_STATE,
        vector<NativeSlotId> {SEVEN_ENTITY_DIMENSION_KEY},
        entity_payload,
        vector<NativeSlotId> {SEVEN_DIMENSION_GROUP},
        dimension_join_outputs);
    probe_specs.emplace_back(
        SEVEN_DATED_JOIN_STATE,
        vector<NativeSlotId> {
            dimension_join_groups[roles.entity_key_group_position]},
        roles.representative_grouping
            ? vector<NativeSlotId> {SEVEN_GROUP_ID}
            : dimension_join_groups,
        vector<NativeSlotId> {SEVEN_DATED_FACT_KEY},
        roles.representative_grouping ? proven_dated_join_outputs
                                      : dated_join_outputs);
    probe_specs.emplace_back(
        SEVEN_ENRICHED_JOIN_STATE,
        vector<NativeSlotId> {SEVEN_FACT_KEY},
        vector<NativeSlotId> {SEVEN_FACT_VALUE},
        roles.representative_grouping
            ? vector<NativeSlotId> {SEVEN_DATED_JOIN_GROUP_ID}
            : dated_join_groups,
        roles.representative_grouping ? proven_final_outputs
                                      : final_outputs);
    vector<NativeGroupEncodeStageSpec> group_specs;
    vector<NativeSlotId> group_encode_inputs = final_group_slots;
    if (roles.representative_grouping) {
        const vector<NativeSlotId> identity_slots {
            dimension_join_groups[roles.entity_key_group_position]};
        vector<NativeSlotId> payload_slots;
        payload_slots.reserve(dimension_join_groups.size() - 1);
        for (idx_t position = 0; position < dimension_join_groups.size();
             ++position) {
            if (position != roles.entity_key_group_position) {
                payload_slots.push_back(dimension_join_groups[position]);
            }
        }
        group_encode_inputs.clear();
        group_encode_inputs.push_back(identity_slots[0]);
        group_encode_inputs.insert(group_encode_inputs.end(),
                                   payload_slots.begin(),
                                   payload_slots.end());
        group_specs.emplace_back(
            SEVEN_GROUP_STATE, identity_slots, std::move(payload_slots),
            NativeRepresentativePayloadMode::PROVEN_DETERMINANT,
            SEVEN_GROUP_ID, 4ULL * 1024ULL * 1024ULL);
    } else {
        group_specs.emplace_back(SEVEN_GROUP_STATE, final_group_slots,
                                 SEVEN_GROUP_ID, 4ULL * 1024ULL * 1024ULL);
    }
    vector<NativeStageAggregateSpec> group_aggregates;
    group_aggregates.emplace_back(
        NativeStageAggregateKind::SUM, SEVEN_FINAL_VALUE,
        SEVEN_REVENUE_SUM);
    if (roles.representative_grouping) {
        group_aggregates.emplace_back(
            NativeStageAggregateKind::COUNT_STAR,
            NATIVE_STAGE_INVALID_ID, SEVEN_MATCH_COUNT);
    }
    vector<NativeGroupUpdateStageSpec> update_specs;
    update_specs.emplace_back(
        SEVEN_AGGREGATE_STATE, SEVEN_GROUP_STATE,
        roles.representative_grouping ? SEVEN_FINAL_GROUP_ID
                                      : SEVEN_GROUP_ID,
        std::move(group_aggregates));
    vector<NativeFinalOrderStageSpec> order_specs;
    order_specs.emplace_back(
        vector<NativeStageOrderKeySpec> {NativeStageOrderKeySpec(
            SEVEN_REVENUE_SUM, true, roles.revenue_nulls_first)},
        SEVEN_SELECTED_GROUP_ID, 20, 0, true);
    vector<NativeSlotId> final_inputs;
    for (auto source : roles.public_output_sources) {
        final_inputs.push_back(
            source < 7
                ? (roles.representative_grouping
                       ? dimension_join_groups[source]
                       : final_group_slots[source])
                : SEVEN_REVENUE_SUM);
    }
    vector<NativeFinalProjectStageSpec> project_specs;
    project_specs.emplace_back(SEVEN_SELECTED_GROUP_ID, final_inputs,
                               public_slots);

    vector<NativeStageNode> nodes;
    nodes.emplace_back(SEVEN_DIMENSION_SCAN, NativeStageKind::SCAN,
                       vector<NativeStageId> {},
                       vector<NativeStateId> {},
                       vector<NativeSlotId> {}, dimension_scan_slots, 0);
    nodes.emplace_back(
        SEVEN_DIMENSION_HASH_BUILD, NativeStageKind::HASH_BUILD,
        vector<NativeStageId> {SEVEN_DIMENSION_SCAN},
        vector<NativeStateId> {}, dimension_scan_slots,
        vector<NativeSlotId> {}, 0);
    nodes.emplace_back(SEVEN_DATED_SCAN, NativeStageKind::SCAN,
                       vector<NativeStageId> {},
                       vector<NativeStateId> {},
                       vector<NativeSlotId> {}, dated_scan_slots, 1);
    nodes.emplace_back(
        SEVEN_DATED_EVALUATE, NativeStageKind::EVALUATE,
        vector<NativeStageId> {SEVEN_DATED_SCAN},
        vector<NativeStateId> {},
        dated_evaluate.expression_input_slots,
        vector<NativeSlotId> {SEVEN_DATED_PREDICATE}, 0);
    nodes.emplace_back(
        SEVEN_DATED_HASH_BUILD, NativeStageKind::HASH_BUILD,
        vector<NativeStageId> {SEVEN_DATED_EVALUATE},
        vector<NativeStateId> {},
        vector<NativeSlotId> {SEVEN_DATED_ENTITY_KEY,
                              SEVEN_DATED_FACT_KEY},
        vector<NativeSlotId> {}, 1);
    nodes.emplace_back(SEVEN_ENTITY_SCAN, NativeStageKind::SCAN,
                       vector<NativeStageId> {},
                       vector<NativeStateId> {},
                       vector<NativeSlotId> {}, entity_scan_slots, 2);
    nodes.emplace_back(
        SEVEN_DIMENSION_HASH_PROBE, NativeStageKind::HASH_PROBE,
        vector<NativeStageId> {SEVEN_ENTITY_SCAN},
        vector<NativeStateId> {SEVEN_DIMENSION_JOIN_STATE},
        entity_scan_slots, dimension_join_outputs, 0);
    if (roles.representative_grouping) {
        nodes.emplace_back(
            SEVEN_GROUP_ENCODE, NativeStageKind::GROUP_ENCODE,
            vector<NativeStageId> {SEVEN_DIMENSION_HASH_PROBE},
            vector<NativeStateId> {}, group_encode_inputs,
            vector<NativeSlotId> {SEVEN_GROUP_ID}, 0);
    }
    nodes.emplace_back(
        SEVEN_DATED_HASH_PROBE, NativeStageKind::HASH_PROBE,
        vector<NativeStageId> {
            roles.representative_grouping ? SEVEN_GROUP_ENCODE
                                          : SEVEN_DIMENSION_HASH_PROBE},
        vector<NativeStateId> {SEVEN_DATED_JOIN_STATE},
        roles.representative_grouping
            ? vector<NativeSlotId> {
                  dimension_join_groups[roles.entity_key_group_position],
                  SEVEN_GROUP_ID}
            : dimension_join_outputs,
        roles.representative_grouping ? proven_dated_join_outputs
                                      : dated_join_outputs,
        1);
    nodes.emplace_back(
        SEVEN_ENRICHED_HASH_BUILD, NativeStageKind::HASH_BUILD,
        vector<NativeStageId> {SEVEN_DATED_HASH_PROBE},
        vector<NativeStateId> {},
        roles.representative_grouping
            ? vector<NativeSlotId> {SEVEN_DATED_JOIN_FACT_KEY,
                                    SEVEN_DATED_JOIN_GROUP_ID}
            : dated_join_outputs,
        vector<NativeSlotId> {}, 2);
    nodes.emplace_back(SEVEN_FACT_SCAN, NativeStageKind::SCAN,
                       vector<NativeStageId> {},
                       vector<NativeStateId> {},
                       vector<NativeSlotId> {}, fact_scan_slots, 3);
    nodes.emplace_back(
        SEVEN_FACT_EVALUATE, NativeStageKind::EVALUATE,
        vector<NativeStageId> {SEVEN_FACT_SCAN},
        vector<NativeStateId> {}, fact_scan_slots,
        vector<NativeSlotId> {SEVEN_FACT_FLAG_MATCH, SEVEN_FACT_VALUE},
        fact_evaluate_spec);
    nodes.emplace_back(
        SEVEN_FACT_HASH_PROBE, NativeStageKind::HASH_PROBE,
        vector<NativeStageId> {SEVEN_FACT_EVALUATE},
        vector<NativeStateId> {SEVEN_ENRICHED_JOIN_STATE},
        vector<NativeSlotId> {SEVEN_FACT_KEY, SEVEN_FACT_VALUE},
        roles.representative_grouping ? proven_final_outputs
                                      : final_outputs,
        2);
    if (!roles.representative_grouping) {
        nodes.emplace_back(
            SEVEN_GROUP_ENCODE, NativeStageKind::GROUP_ENCODE,
            vector<NativeStageId> {SEVEN_FACT_HASH_PROBE},
            vector<NativeStateId> {}, group_encode_inputs,
            vector<NativeSlotId> {SEVEN_GROUP_ID}, 0);
    }
    nodes.emplace_back(
        SEVEN_GROUP_UPDATE, NativeStageKind::GROUP_UPDATE,
        vector<NativeStageId> {
            roles.representative_grouping ? SEVEN_FACT_HASH_PROBE
                                          : SEVEN_GROUP_ENCODE},
        vector<NativeStateId> {SEVEN_GROUP_STATE},
        vector<NativeSlotId> {
            roles.representative_grouping ? SEVEN_FINAL_GROUP_ID
                                          : SEVEN_GROUP_ID,
            SEVEN_FINAL_VALUE},
        roles.representative_grouping
            ? vector<NativeSlotId> {SEVEN_REVENUE_SUM, SEVEN_MATCH_COUNT}
            : vector<NativeSlotId> {SEVEN_REVENUE_SUM},
        0);
    nodes.emplace_back(
        SEVEN_FINAL_ORDER, NativeStageKind::FINAL_ORDER,
        vector<NativeStageId> {SEVEN_GROUP_UPDATE},
        vector<NativeStateId> {SEVEN_GROUP_STATE,
                               SEVEN_AGGREGATE_STATE},
        vector<NativeSlotId> {SEVEN_REVENUE_SUM},
        vector<NativeSlotId> {SEVEN_SELECTED_GROUP_ID}, 0);
    vector<NativeSlotId> project_inputs {SEVEN_SELECTED_GROUP_ID};
    project_inputs.insert(project_inputs.end(), final_inputs.begin(),
                          final_inputs.end());
    nodes.emplace_back(
        SEVEN_FINAL_PROJECT, NativeStageKind::FINAL_PROJECT,
        vector<NativeStageId> {SEVEN_FINAL_ORDER},
        vector<NativeStateId> {}, project_inputs, public_slots, 0);

    NativeStageGraphBudget budget(
        16, roles.representative_grouping ? 56 : 53, 5,
        fact_morsel_rows,
        64ULL * 1024ULL * 1024ULL,
        32ULL * 1024ULL * 1024ULL, 4ULL * 1024ULL * 1024ULL, 20,
        12ULL * 1024ULL * 1024ULL * 1024ULL);
    auto graph = make_uniq<NativeStageGraph>(
        std::move(slots), std::move(nodes), std::move(scan_specs),
        std::move(evaluate_specs), std::move(build_specs),
        std::move(probe_specs), std::move(group_specs),
        std::move(update_specs), std::move(order_specs),
        std::move(project_specs), SEVEN_FINAL_PROJECT,
        std::move(budget));
    const auto validation = ValidateNativeStageGraph(*graph);
    if (!validation.valid) {
        error = "seven-key revenue stage graph validation failed";
        if (validation.stage_id != NATIVE_STAGE_INVALID_ID) {
            error += " at stage " + std::to_string(validation.stage_id);
        }
        error += ": " + validation.error;
        return nullptr;
    }

    NativeStageScanRuntimeSpec dimension_runtime;
    dimension_runtime.stage_id = SEVEN_DIMENSION_SCAN;
    dimension_runtime.scan = CopyStageGroupedScan(
        *shape.leaves[roles.dimension_leaf].get);
    dimension_runtime.output_slots = dimension_scan_slots;
    dimension_runtime.output_sources = {roles.dimension_key,
                                        roles.dimension_group};
    plan->stage_scan_runtime_specs.push_back(
        std::move(dimension_runtime));
    NativeStageScanRuntimeSpec dated_runtime;
    dated_runtime.stage_id = SEVEN_DATED_SCAN;
    dated_runtime.scan =
        CopyStageGroupedScan(*shape.leaves[roles.dated_leaf].get);
    dated_runtime.output_slots = dated_scan_slots;
    dated_runtime.output_sources = {roles.dated_entity_key,
                                    roles.dated_fact_key,
                                    roles.dated_date};
    plan->stage_scan_runtime_specs.push_back(std::move(dated_runtime));
    NativeStageScanRuntimeSpec entity_runtime;
    entity_runtime.stage_id = SEVEN_ENTITY_SCAN;
    entity_runtime.scan =
        CopyStageGroupedScan(*shape.leaves[roles.entity_leaf].get);
    entity_runtime.output_slots = entity_scan_slots;
    entity_runtime.output_sources.push_back(roles.entity_dimension_key);
    for (auto position : roles.entity_group_positions) {
        entity_runtime.output_sources.push_back(
            roles.group_scan_indices[position]);
    }
    plan->stage_scan_runtime_specs.push_back(std::move(entity_runtime));
    NativeStageScanRuntimeSpec fact_runtime;
    fact_runtime.stage_id = SEVEN_FACT_SCAN;
    fact_runtime.scan =
        CopyStageGroupedScan(*shape.leaves[roles.fact_leaf].get);
    fact_runtime.output_slots = fact_scan_slots;
    fact_runtime.output_sources = {roles.fact_key, roles.fact_price,
                                   roles.fact_discount, roles.fact_flag};
    plan->stage_scan_runtime_specs.push_back(std::move(fact_runtime));
    plan->stage_evaluate_runtime_specs.push_back(
        std::move(dated_evaluate));
    plan->stage_evaluate_runtime_specs.push_back(
        std::move(fact_evaluate));
    plan->stage_graph = std::move(graph);
    return plan;
}

} // namespace

bool IsStageSevenKeyRevenueCandidate(const LogicalOperator &root) {
    StageSevenKeyRevenueTopNShape shape;
    string error;
    return TryParseStageSevenKeyRevenueShape(root, shape, error);
}

NativePlanCandidate LowerStageSevenKeyRevenueTopN(
    const LogicalOperator &root) {
    StageSevenKeyRevenueTopNShape shape;
    string error;
    if (!TryParseStageSevenKeyRevenueShape(root, shape, error)) {
        return UnsupportedExpression(root, error,
                                     "TOP_N/PROJECTION/AGGREGATE/JOIN");
    }
    StageSevenKeyRevenueTopNRoles roles;
    vector<StageSevenKeyLeafFilters> filters;
    if (!TryParseStageSevenKeyScanRoles(shape, roles, filters, error) ||
        !TryParseStageSevenKeyGroups(shape, roles, error) ||
        !TryParseStageSevenKeyJoinRoles(shape, roles, error) ||
        !TryParseStageSevenKeyAggregate(shape, roles, error)) {
        return UnsupportedExpression(
            root, error,
            "TOP_N/PROJECTION/AGGREGATE/JOIN/stage_graph");
    }
    roles.representative_grouping =
        TryDeriveRepresentativeGrouping(shape, roles);
    auto plan = BuildStageSevenKeyRevenuePlan(shape, roles, error);
    if (!plan) {
        return UnsupportedExpression(
            root, error,
            "TOP_N/PROJECTION/AGGREGATE/JOIN/stage_graph");
    }
    NativePlanCandidate result;
    result.plan = std::move(plan);
    result.decision = TqexSupportDecision(
        true, TqexSupportCode::SUPPORTED,
        roles.representative_grouping
            ? "complete childless three-join seven-key revenue TOP_N lowered to a validated native stage graph with schema-proven representative grouping"
            : "complete childless three-join seven-key revenue TOP_N lowered to a validated native stage graph",
        "TOP_N/PROJECTION/AGGREGATE/JOIN/stage_graph");
    return result;
}

} // namespace native_plan_detail
} // namespace tqex
} // namespace duckdb
