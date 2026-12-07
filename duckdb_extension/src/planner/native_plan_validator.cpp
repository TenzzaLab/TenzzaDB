// SPDX-License-Identifier: Apache-2.0
// Public native planner entry points, shape inspectors, backend requirements, and plan preparation.
#include "planner/native_plan_internal.hpp"
#include "runtime/table_cache_invalidation.hpp"

namespace duckdb {
namespace tqex {

using namespace native_plan_detail;

bool StorageOwnsAllStringPredicates(const NativePlan &plan) {
    NativePlan parsed;
    string error;
    if (plan.scan && plan.scan->table_filters) {
        for (const auto &entry : plan.scan->table_filters->filters) {
            if (plan.scan->projection_ids.empty() && entry.first < plan.scan->output_types.size() &&
                plan.scan->output_types[entry.first] != LogicalType::VARCHAR) {
                continue;
            }
            if (!AppendNativeStringFilter(*entry.second, entry.first, parsed, error)) return false;
        }
    }
    if (parsed.string_filters.size() != plan.string_filters.size()) return false;
    vector<bool> matched(parsed.string_filters.size(), false);
    for (const auto &want : plan.string_filters) {
        bool found = false;
        for (idx_t i = 0; i < matched.size(); ++i) {
            const auto &got = parsed.string_filters[i];
            if (!matched[i] && got.input_index == want.input_index && got.kind == want.kind &&
                got.like_kind == want.like_kind && got.negate == want.negate && got.literal == want.literal) {
                matched[i] = found = true;
                break;
            }
        }
        if (!found) return false;
    }
    return true;
}

NativePlanCandidate LowerTqexPlan(const LogicalOperator &plan) {
    if (plan.type == LogicalOperatorType::LOGICAL_PREPARE && plan.children.size() == 1) {
        auto result = LowerTqexPlan(*plan.children[0]);
        if (!result.decision.plan_path.empty()) {
            result.decision.plan_path = "PREPARE/" + result.decision.plan_path;
        }
        return result;
    }
    NativePlanCandidate result;
    if (plan.type == LogicalOperatorType::LOGICAL_EMPTY_RESULT) {
        auto native_plan = make_uniq<NativePlan>();
        native_plan->kind = NativePlanKind::EMPTY_RESULT;
        native_plan->types = plan.types;
        result.plan = std::move(native_plan);
        result.decision = TqexSupportDecision(true, TqexSupportCode::SUPPORTED,
                                              "complete empty-result plan lowered",
                                              LogicalOperatorToString(plan.type));
        return result;
    }

    if (IsStageCorrelatedExtremaTopNCandidate(plan)) {
        return LowerStageCorrelatedExtremaTopN(plan);
    }

    if (LooksLikeStageMarkDistinctTopN(plan)) {
        return LowerStageMarkDistinctTopN(plan);
    }

    if (LooksLikeStageCompositeCorrelatedSum(plan)) {
        return LowerStageCompositeCorrelatedSum(plan);
    }

    if (LooksLikeLateMaterializedOrderedScan(plan)) {
        return LowerLateMaterializedOrderedScan(plan);
    }

    if (LooksLikeStageScalarHavingSum(plan)) {
        return LowerStageScalarHavingSum(plan);
    }

    if (LooksLikeStageMaterializedRevenueMax(plan)) {
        return LowerStageMaterializedRevenueMax(plan);
    }

    OrderedFilteredScanShape ordered_shape;
    string ordered_shape_error;
    if (TryParseOrderedFilteredScanShape(plan, ordered_shape, ordered_shape_error)) {
        return LowerOrderedFilteredScan(plan);
    }

    if (IsStageCorrelatedMinTopNCandidate(plan)) {
        return LowerStageCorrelatedMinTopN(plan);
    }

    if (IsStageCountryAntiAvgCandidate(plan)) {
        return LowerStageCountryAntiAvg(plan);
    }

    if (IsStageCorrelatedAvgCandidate(plan)) {
        return LowerStageCorrelatedAvg(plan);
    }

    if (plan.type == LogicalOperatorType::LOGICAL_PROJECTION && plan.children.size() == 1 &&
        plan.children[0]->type == LogicalOperatorType::LOGICAL_PROJECTION &&
        plan.children[0]->children.size() == 1 &&
        plan.children[0]->children[0]->type ==
            LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
        return LowerLinearAggregateScan(plan);
    }
    {
        const LogicalOperator *limit_node = nullptr;
        if (plan.type == LogicalOperatorType::LOGICAL_LIMIT &&
            plan.children.size() == 1) {
            limit_node = &plan;
        } else if (plan.type == LogicalOperatorType::LOGICAL_PROJECTION &&
                   plan.children.size() == 1 &&
                   plan.children[0]->type == LogicalOperatorType::LOGICAL_LIMIT &&
                   plan.children[0]->children.size() == 1) {
            limit_node = plan.children[0].get();
        }
        if (limit_node) {
            const LogicalOperator *limit_source = limit_node->children[0].get();
            while (limit_source->type == LogicalOperatorType::LOGICAL_PROJECTION &&
                   limit_source->children.size() == 1) {
                limit_source = limit_source->children[0].get();
            }
            if (limit_source->type ==
                    LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY ||
                limit_source->type == LogicalOperatorType::LOGICAL_DISTINCT) {
                return LowerGroupedUnorderedLimitScan(plan);
            }
        }
    }
    auto is_grouped_aggregate_candidate = [](const LogicalOperator &candidate) {
        const LogicalOperator *current = &candidate;
        if (current->type == LogicalOperatorType::LOGICAL_PROJECTION) {
            if (current->children.size() != 1) {
                return false;
            }
            current = current->children[0].get();
        }
        if ((current->type != LogicalOperatorType::LOGICAL_ORDER_BY &&
             current->type != LogicalOperatorType::LOGICAL_TOP_N) ||
            current->children.size() != 1) {
            return false;
        }
        const auto *aggregate_source = current->children[0].get();
        while (aggregate_source->type ==
                   LogicalOperatorType::LOGICAL_PROJECTION &&
               aggregate_source->children.size() == 1) {
            aggregate_source = aggregate_source->children[0].get();
        }
        if (aggregate_source->type == LogicalOperatorType::LOGICAL_FILTER &&
            aggregate_source->children.size() == 1) {
            aggregate_source = aggregate_source->children[0].get();
        }
        while (aggregate_source->type ==
                   LogicalOperatorType::LOGICAL_PROJECTION &&
               aggregate_source->children.size() == 1) {
            aggregate_source = aggregate_source->children[0].get();
        }
        return aggregate_source->type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY;
    };

    if (is_grouped_aggregate_candidate(plan)) {
        if (plan.type == LogicalOperatorType::LOGICAL_TOP_N) {
            if (IsStageGroupedSemiTopNCandidate(plan)) {
                return LowerStageGroupedSemiTopN(plan);
            }
            if (IsStageSevenKeyRevenueCandidate(plan)) {
                return LowerStageSevenKeyRevenueTopN(plan);
            }
            if (IsStageRevenueTopNCandidate(plan)) {
                return LowerStageRevenueTopN(plan);
            }
            return LowerGroupedTopNScan(plan);
        }
        return LowerGroupedAggregateScan(plan);
    }
    if (plan.type == LogicalOperatorType::LOGICAL_PROJECTION &&
        plan.children.size() == 1 &&
        plan.children[0]->type ==
            LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY &&
        plan.children[0]->children.size() == 1) {
        const LogicalOperator *join_source =
            plan.children[0]->children[0].get();
        while ((join_source->type == LogicalOperatorType::LOGICAL_FILTER ||
                join_source->type == LogicalOperatorType::LOGICAL_PROJECTION) &&
               join_source->children.size() == 1) {
            join_source = join_source->children[0].get();
        }
        if (join_source->type ==
            LogicalOperatorType::LOGICAL_COMPARISON_JOIN) {
            return LowerJoinUngroupedAggregate(plan);
        }
    }
    if (plan.type == LogicalOperatorType::LOGICAL_PROJECTION && plan.children.size() == 1 &&
        plan.children[0]->type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
        return LowerUngroupedAggregateScan(plan);
    }
    if (plan.type == LogicalOperatorType::LOGICAL_PROJECTION && plan.children.size() == 1 &&
        (plan.children[0]->type == LogicalOperatorType::LOGICAL_GET ||
         (plan.children[0]->type == LogicalOperatorType::LOGICAL_FILTER &&
          plan.children[0]->children.size() == 1 &&
          plan.children[0]->children[0]->type == LogicalOperatorType::LOGICAL_GET))) {
        return LowerFilteredScan(plan);
    }
    if (plan.type == LogicalOperatorType::LOGICAL_PROJECTION && plan.children.size() == 1 &&
        plan.children[0]->type == LogicalOperatorType::LOGICAL_EXPRESSION_GET) {
        return LowerExpressionGet(plan);
    }

    if (ordered_shape_error == "native ordered filtered scan requires an explicit LIMIT") {
        return UnsupportedExpression(plan, ordered_shape_error, "ORDER_BY");
    }

    if (plan.type != LogicalOperatorType::LOGICAL_PROJECTION || plan.children.size() != 1 ||
        plan.children[0]->type != LogicalOperatorType::LOGICAL_DUMMY_SCAN) {
        return Unsupported(plan, "native foundation currently supports only constant projection and empty result");
    }

    auto native_plan = make_uniq<NativePlan>();
    native_plan->kind = NativePlanKind::CONSTANT_ROW;
    native_plan->types = plan.types;
    native_plan->values.reserve(plan.expressions.size());
    for (idx_t expression_index = 0; expression_index < plan.expressions.size(); expression_index++) {
        auto &expression = *plan.expressions[expression_index];
        if (expression.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
            result.decision = TqexSupportDecision(false, TqexSupportCode::UNSUPPORTED_EXPRESSION,
                                                  "constant projection contains a non-constant expression",
                                                  LogicalOperatorToString(plan.type) + "/expression[" +
                                                      std::to_string(expression_index) + "]");
            return result;
        }
        native_plan->values.push_back(expression.Cast<BoundConstantExpression>().value);
    }
    if (native_plan->types.size() != native_plan->values.size()) {
        result.decision = TqexSupportDecision(false, TqexSupportCode::UNSUPPORTED_TYPE,
                                              "constant projection type/value arity differs",
                                              LogicalOperatorToString(plan.type));
        return result;
    }
    result.plan = std::move(native_plan);
    result.decision = TqexSupportDecision(true, TqexSupportCode::SUPPORTED,
                                          "complete constant projection lowered",
                                          LogicalOperatorToString(plan.type));
    return result;
}

bool TryGetNativeGroupedTopNPipelineShape(
    const NativePlan &plan, NativeGroupedTopNPipelineShape &shape,
    string &reason) {
    shape = NativeGroupedTopNPipelineShape {};
    auto reject = [&](const char *detail) {
        reason = detail;
        return false;
    };
    if (plan.kind != NativePlanKind::GROUPED_AGGREGATE_SCAN || !plan.scan ||
        !plan.scan->bind_data || !plan.requires_group_key_encoding) {
        return reject("SHAPE_NOT_GROUPED_TOPN");
    }
    if (plan.grouped_keys.size() != 2 ||
        !plan.grouped_affine_outputs.empty() ||
        !plan.grouped_literal_outputs.empty() ||
        plan.grouped_aggregates.size() != 3 ||
        plan.grouped_numeric_aggregate_output_indices.size() != 3 ||
        plan.grouped_output_sources.size() != 5 || plan.types.size() != 5) {
        return reject("SHAPE_ARITY");
    }
    if (!plan.filter_clauses.empty() ||
        !plan.expression_instructions.empty() ||
        !plan.string_transforms.empty() || plan.string_case ||
        (!plan.string_filters.empty() &&
         (plan.string_filters.size() != 1 ||
          plan.string_filters[0].kind != TQEX_STRING_PREDICATE_NE ||
          plan.string_filters[0].negate != 0 ||
          !plan.string_filters[0].literal.empty()))) {
        return reject("FILTER_NOT_CODE_ONLY_EMPTY_NE");
    }
    if (plan.grouped_order_sources.size() != 1 ||
        plan.grouped_order_descending.size() != 1 ||
        plan.grouped_order_descending[0] != 1 ||
        plan.grouped_order_nulls_first.size() != 1 ||
        plan.grouped_limit <= 0 ||
        plan.grouped_limit > TQEX_GROUPED_TOPN_PIPELINE_MAX_LIMIT ||
        plan.grouped_offset != 0 || plan.grouped_unordered_limit ||
        plan.grouped_ordered_full || plan.grouped_filtered_topn) {
        return reject("ORDER_NOT_COUNT_DESC_LIMIT");
    }
    auto &bind = plan.scan->bind_data->Cast<TableScanBindData>();
    if (!bind.table.IsDuckTable() ||
        bind.table.GetStorage().GetTotalRows() == 0 ||
        bind.table.GetStorage().GetTotalRows() >
            TQEX_GROUPED_TOPN_PIPELINE_MAX_ROWS) {
        return reject("ROW_COUNT_OUT_OF_RANGE");
    }
    for (idx_t key = 0; key < 2; ++key) {
        const auto &candidate = plan.grouped_keys[key];
        if (candidate.runtime_source_index >= plan.scan->output_types.size() ||
            candidate.runtime_source_index >= plan.scan->column_ids.size() ||
            (candidate.encoder_scalar_type !=
                 TQEX_GROUPED_TOPN_PIPELINE_SCALAR_INT32 &&
             candidate.encoder_scalar_type !=
                 TQEX_GROUPED_TOPN_PIPELINE_SCALAR_INT64) ||
            (candidate.logical_type.InternalType() != PhysicalType::INT32 &&
             candidate.logical_type.InternalType() != PhysicalType::INT64)) {
            return reject("GROUP_KEY_NOT_DIRECT_INTEGER");
        }
        shape.key_sources[key] = candidate.runtime_source_index;
        shape.key_scalar_types[key] = candidate.encoder_scalar_type;
    }
    for (idx_t aggregate_index = 0;
         aggregate_index < plan.grouped_aggregates.size();
         ++aggregate_index) {
        const auto &aggregate = plan.grouped_aggregates[aggregate_index];
        if (aggregate.string_min) {
            return reject("AGGREGATE_NOT_NUMERIC");
        }
        switch (aggregate.backend_spec.kind) {
        case TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR:
            if (shape.count_aggregate_index != DConstants::INVALID_INDEX ||
                aggregate.backend_spec.input_index != -1) {
                return reject("COUNT_STAR_SHAPE");
            }
            shape.count_aggregate_index = aggregate_index;
            break;
        case TQEX_GROUPED_AGGREGATE_KIND_SUM:
            if (shape.sum_aggregate_index != DConstants::INVALID_INDEX ||
                aggregate.backend_spec.input_index < 0 ||
                (aggregate.backend_spec.scalar_type !=
                     TQEX_GROUPED_TOPN_PIPELINE_SCALAR_INT32 &&
                 aggregate.backend_spec.scalar_type !=
                     TQEX_GROUPED_TOPN_PIPELINE_SCALAR_INT64)) {
                return reject("SUM_SHAPE");
            }
            shape.sum_aggregate_index = aggregate_index;
            shape.sum_source = NumericCast<idx_t>(
                aggregate.backend_spec.input_index);
            break;
        case TQEX_GROUPED_AGGREGATE_KIND_AVG:
            if (shape.avg_aggregate_index != DConstants::INVALID_INDEX ||
                aggregate.backend_spec.input_index < 0 ||
                (aggregate.backend_spec.scalar_type !=
                     TQEX_GROUPED_TOPN_PIPELINE_SCALAR_INT32 &&
                 aggregate.backend_spec.scalar_type !=
                     TQEX_GROUPED_TOPN_PIPELINE_SCALAR_INT64)) {
                return reject("AVG_SHAPE");
            }
            shape.avg_aggregate_index = aggregate_index;
            shape.avg_source = NumericCast<idx_t>(
                aggregate.backend_spec.input_index);
            break;
        default:
            return reject("AGGREGATE_KIND");
        }
    }
    const auto aggregate_source_offset =
        GroupedPlanAggregateSourceOffset(plan);
    if (shape.count_aggregate_index == DConstants::INVALID_INDEX ||
        shape.sum_aggregate_index == DConstants::INVALID_INDEX ||
        shape.avg_aggregate_index == DConstants::INVALID_INDEX ||
        shape.sum_source >= plan.scan->output_types.size() ||
        shape.avg_source >= plan.scan->output_types.size() ||
        plan.grouped_order_sources[0] !=
            aggregate_source_offset + shape.count_aggregate_index ||
        plan.grouped_output_sources != vector<idx_t>({
            0, 1, aggregate_source_offset + shape.count_aggregate_index,
            aggregate_source_offset + shape.sum_aggregate_index,
            aggregate_source_offset + shape.avg_aggregate_index})) {
        return reject("OUTPUT_MAPPING");
    }
    if (!plan.string_filters.empty()) {
        shape.filter_source = plan.string_filters[0].input_index;
        const auto request = std::find_if(
            plan.varchar_dictionary_requests.begin(),
            plan.varchar_dictionary_requests.end(),
            [&](const NativeVarcharDictionaryRequest &candidate) {
                return candidate.scan_kind ==
                           NativeVarcharDictionaryScanKind::PRIMARY_SCAN &&
                       candidate.output_source == shape.filter_source &&
                       !candidate.requires_raw_varchar;
            });
        if (request == plan.varchar_dictionary_requests.end()) {
            return reject("DICTIONARY_NOT_CODE_ONLY");
        }
    }
    reason = "ELIGIBLE";
    return true;
}

bool TryGetNativeNumericPairCountWindowShape(
    const NativePlan &plan, NativeNumericPairCountWindowShape &shape,
    string &reason) {
    shape = NativeNumericPairCountWindowShape {};
    auto reject = [&](const char *detail) {
        reason = detail;
        return false;
    };
    if (plan.kind != NativePlanKind::GROUPED_AGGREGATE_SCAN || !plan.scan ||
        !plan.scan->bind_data || !plan.requires_group_key_encoding) {
        return reject("SHAPE_NOT_GROUPED_SCAN");
    }
    if (plan.grouped_keys.size() != 2 ||
        !plan.grouped_affine_outputs.empty() ||
        !plan.grouped_literal_outputs.empty() ||
        plan.grouped_aggregates.size() != 1 ||
        plan.grouped_numeric_aggregate_output_indices != vector<idx_t>({0}) ||
        plan.grouped_output_sources != vector<idx_t>({0, 1, 2}) ||
        plan.types.size() != 3) {
        return reject("SHAPE_ARITY");
    }
    if (!plan.expression_instructions.empty() ||
        !plan.string_filters.empty() || !plan.string_transforms.empty() ||
        plan.string_case || !plan.varchar_dictionary_requests.empty()) {
        return reject("SHAPE_NOT_DIRECT_NUMERIC");
    }
    if (plan.grouped_order_sources.size() != 1 ||
        plan.grouped_order_descending.size() != 1 ||
        plan.grouped_order_nulls_first.size() != 1 ||
        plan.grouped_limit < 0 ||
        plan.grouped_limit > TQEX_NUMERIC_PAIR_COUNT_WINDOW_MAX_LIMIT ||
        plan.grouped_offset < 0 ||
        plan.grouped_offset > TQEX_NUMERIC_PAIR_COUNT_WINDOW_MAX_OFFSET ||
        plan.grouped_unordered_limit || plan.grouped_ordered_full ||
        plan.grouped_filtered_topn) {
        return reject("ORDER_NOT_BOUNDED_COUNT");
    }
    auto &bind = plan.scan->bind_data->Cast<TableScanBindData>();
    if (!bind.table.IsDuckTable() ||
        bind.table.GetStorage().GetTotalRows() == 0 ||
        bind.table.GetStorage().GetTotalRows() >
            TQEX_NUMERIC_PAIR_COUNT_WINDOW_MAX_ROWS) {
        return reject("ROW_COUNT_OUT_OF_RANGE");
    }
    for (idx_t key = 0; key < 2; ++key) {
        const auto &candidate = plan.grouped_keys[key];
        if (candidate.runtime_source_index >= plan.scan->output_types.size() ||
            candidate.runtime_source_index >= plan.scan->column_ids.size() ||
            candidate.dictionary_kind !=
                NativeGroupedKeySpec::DictionaryKind::NONE ||
            candidate.logical_type !=
                plan.scan->output_types[candidate.runtime_source_index] ||
            plan.scan->column_ids[candidate.runtime_source_index]
                .IsRowIdColumn() ||
            plan.scan->column_ids[candidate.runtime_source_index]
                .IsEmptyColumn()) {
            return reject("GROUP_KEY_NOT_DIRECT_SCAN_COLUMN");
        }
        if (candidate.logical_type.InternalType() == PhysicalType::INT32) {
            shape.key_scalar_types[key] =
                TQEX_NUMERIC_PAIR_COUNT_WINDOW_SCALAR_INT32;
        } else if (
            candidate.logical_type.InternalType() == PhysicalType::INT64) {
            shape.key_scalar_types[key] =
                TQEX_NUMERIC_PAIR_COUNT_WINDOW_SCALAR_INT64;
        } else {
            return reject("GROUP_KEY_NOT_INT32_INT64");
        }
        shape.key_sources[key] = candidate.runtime_source_index;
    }
    const auto &aggregate = plan.grouped_aggregates[0];
    if (aggregate.string_min ||
        aggregate.backend_spec.kind !=
            TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR ||
        aggregate.backend_spec.input_index != -1 ||
        plan.grouped_order_sources[0] !=
            GroupedPlanAggregateSourceOffset(plan)) {
        return reject("AGGREGATE_NOT_COUNT_STAR");
    }
    shape.count_aggregate_index = 0;
    reason = "ELIGIBLE";
    return true;
}

bool TryGetNativeTemporalMinuteCountShape(
    const NativePlan &plan, NativeTemporalMinuteCountShape &shape,
    string &reason, bool allow_large_filtered_scan) {
    shape = NativeTemporalMinuteCountShape {};
    auto reject = [&](const char *detail) {
        reason = detail;
        return false;
    };
    if (plan.kind != NativePlanKind::GROUPED_AGGREGATE_SCAN || !plan.scan ||
        !plan.scan->bind_data || !plan.requires_group_key_encoding) {
        return reject("SHAPE_NOT_GROUPED_SCAN");
    }
    if (plan.grouped_keys.size() != 1 ||
        !plan.grouped_affine_outputs.empty() ||
        !plan.grouped_literal_outputs.empty() ||
        plan.grouped_aggregates.size() != 1 ||
        plan.grouped_numeric_aggregate_output_indices != vector<idx_t>({0}) ||
        plan.grouped_output_sources != vector<idx_t>({0, 1}) ||
        plan.types.size() != 2 ||
        plan.types[0].id() != LogicalTypeId::TIMESTAMP ||
        plan.types[1].id() != LogicalTypeId::BIGINT) {
        return reject("SHAPE_ARITY");
    }
    if (!plan.string_filters.empty() || !plan.string_transforms.empty() ||
        plan.string_case || !plan.varchar_dictionary_requests.empty()) {
        return reject("SHAPE_HAS_STRING_WORK");
    }
    if (plan.grouped_order_sources != vector<idx_t>({0}) ||
        plan.grouped_order_descending.size() != 1 ||
        plan.grouped_order_nulls_first.size() != 1 ||
        plan.grouped_limit < 0 ||
        plan.grouped_limit > TQEX_TEMPORAL_COUNT_ONCE_MAX_LIMIT ||
        plan.grouped_offset < 0 ||
        plan.grouped_offset > TQEX_TEMPORAL_COUNT_ONCE_MAX_OFFSET ||
        plan.grouped_unordered_limit || plan.grouped_ordered_full ||
        plan.grouped_filtered_topn) {
        return reject("ORDER_NOT_BOUNDED_TEMPORAL_KEY");
    }
    if (plan.expression_instructions.size() != 2 ||
        plan.expression_outputs.size() != 1 ||
        plan.expression_input_indices.size() != 1 ||
        plan.expression_input_scalar_types !=
            vector<int32_t>({TQEX_BATCH_SCALAR_INT64}) ||
        plan.expression_output_indices.size() != 1) {
        return reject("EXPRESSION_NOT_SINGLE_DATE_TRUNC");
    }
    const auto &column = plan.expression_instructions[0];
    const auto &truncate = plan.expression_instructions[1];
    const auto &output = plan.expression_outputs[0];
    if (column.opcode != TQEX_EXPRESSION_OPCODE_COLUMN ||
        column.result_type != TQEX_EXPRESSION_SCALAR_TIMESTAMP ||
        column.input_index != 0 ||
        truncate.opcode != TQEX_EXPRESSION_OPCODE_DATE_TRUNC_MINUTE ||
        truncate.result_type != TQEX_EXPRESSION_SCALAR_TIMESTAMP ||
        output.instruction_offset != 0 || output.instruction_count != 2 ||
        output.result_type != TQEX_EXPRESSION_SCALAR_TIMESTAMP) {
        return reject("EXPRESSION_NOT_SINGLE_DATE_TRUNC");
    }
    const auto timestamp_source = plan.expression_input_indices[0];
    const auto group_key_source = plan.expression_output_indices[0];
    const auto &key = plan.grouped_keys[0];
    if (timestamp_source >= plan.scan->output_types.size() ||
        timestamp_source >= plan.scan->column_ids.size() ||
        plan.scan->output_types[timestamp_source].id() !=
            LogicalTypeId::TIMESTAMP ||
        plan.scan->column_ids[timestamp_source].IsRowIdColumn() ||
        plan.scan->column_ids[timestamp_source].IsEmptyColumn() ||
        key.logical_type.id() != LogicalTypeId::TIMESTAMP ||
        key.dictionary_kind != NativeGroupedKeySpec::DictionaryKind::NONE ||
        key.runtime_source_index != group_key_source ||
        plan.grouped_group_key_input_index != group_key_source) {
        return reject("GROUP_KEY_NOT_DIRECT_TIMESTAMP_TRUNC");
    }
    const auto &aggregate = plan.grouped_aggregates[0];
    if (aggregate.string_min ||
        aggregate.backend_spec.kind !=
            TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR ||
        aggregate.backend_spec.input_index != -1) {
        return reject("AGGREGATE_NOT_COUNT_STAR");
    }
    auto &bind = plan.scan->bind_data->Cast<TableScanBindData>();
    if (!bind.table.IsDuckTable() ||
        bind.table.GetStorage().GetTotalRows() == 0 ||
        (!allow_large_filtered_scan && bind.table.GetStorage().GetTotalRows() >
            TQEX_TEMPORAL_COUNT_ONCE_MAX_INPUT_ROWS)) {
        return reject("ROW_COUNT_OUT_OF_RANGE");
    }
    shape.timestamp_source = timestamp_source;
    shape.group_key_source = group_key_source;
    shape.count_aggregate_index = 0;
    reason = "ELIGIBLE";
    return true;
}

NativeAggregateBackendRequirements BackendRequirementsForPlan(const NativePlan &plan) {
    NativeAggregateBackendRequirements requirements;
    requirements.string_dictionary =
        !plan.varchar_dictionary_requests.empty();
    requirements.dictionary_count_once =
        plan.grouped_dictionary_count_once_eligible;
    requirements.grouped_dictionary_distinct_once =
        plan.grouped_dictionary_distinct_once_eligible;
    NativeGroupedTopNPipelineShape grouped_topn_pipeline_shape;
    string grouped_topn_pipeline_reason;
    requirements.grouped_topn_pipeline =
        plan.cuda_graph_policy != TqexFusionPolicy::OFF &&
        TryGetNativeGroupedTopNPipelineShape(
            plan, grouped_topn_pipeline_shape,
            grouped_topn_pipeline_reason);
    requirements.standard_aggregate =
        plan.kind == NativePlanKind::UNGROUPED_AGGREGATE_SCAN;
    requirements.grouped_aggregate =
        plan.kind == NativePlanKind::GROUPED_AGGREGATE_SCAN;
    for (auto &aggregate : plan.grouped_aggregates) {
        requirements.grouped_string_min =
            requirements.grouped_string_min || aggregate.string_min;
    }
    const bool composite_group_key =
        plan.requires_group_key_encoding && plan.grouped_keys.size() > 1;
    requirements.group_key =
        plan.kind == NativePlanKind::GROUPED_AGGREGATE_SCAN &&
        !composite_group_key;
    requirements.string_group_key =
        requirements.group_key &&
        plan.grouped_group_key_type.id() == LogicalTypeId::VARCHAR;
    requirements.composite_group_key = composite_group_key;
    requirements.linear_aggregate =
        plan.kind == NativePlanKind::LINEAR_AGGREGATE_SCAN;
    requirements.sort = plan.kind == NativePlanKind::GROUPED_AGGREGATE_SCAN ||
                        plan.kind == NativePlanKind::ORDERED_FILTERED_SCAN ||
                        plan.kind == NativePlanKind::STAGE_GRAPH;
    requirements.batch_selection_export = plan.kind == NativePlanKind::FILTERED_SCAN ||
                                          plan.kind == NativePlanKind::ORDERED_FILTERED_SCAN;
    requirements.hash_join_batch_project =
        plan.kind == NativePlanKind::JOIN_UNGROUPED_AGGREGATE;
    requirements.persistent_hash_join =
        plan.kind ==
            NativePlanKind::PERSISTENT_JOIN_UNGROUPED_DECIMAL_AGGREGATE ||
        plan.kind == NativePlanKind::STAGE_GRAPH;
    requirements.string_append_bool =
        (plan.kind == NativePlanKind::JOIN_UNGROUPED_AGGREGATE ||
         plan.kind ==
             NativePlanKind::PERSISTENT_JOIN_UNGROUPED_DECIMAL_AGGREGATE) &&
        !plan.joined_string_bools.empty();
    requirements.decimal_affine_product_sum =
        (plan.kind == NativePlanKind::JOIN_UNGROUPED_AGGREGATE ||
         plan.kind ==
             NativePlanKind::PERSISTENT_JOIN_UNGROUPED_DECIMAL_AGGREGATE) &&
        !plan.joined_decimal_aggregates.empty();
    requirements.filter = !plan.filter_clauses.empty();
    requirements.expression = !plan.expression_instructions.empty() ||
                              !plan.joined_expression_instructions.empty();
    requirements.string_filter = !plan.string_filters.empty();
    requirements.string_case = static_cast<bool>(plan.string_case);
    requirements.string_transform = !plan.string_transforms.empty();
    if (plan.kind == NativePlanKind::STAGE_GRAPH) {
        if (plan.stage_graph) {
            requirements.standard_aggregate =
                !plan.stage_graph->GlobalAggregates().empty();
            requirements.grouped_aggregate =
                !plan.stage_graph->GroupUpdates().empty();
            for (const auto &update : plan.stage_graph->GroupUpdates()) {
                requirements.batch_selection_export =
                    requirements.batch_selection_export ||
                    std::find_if(
                        update.aggregates.begin(), update.aggregates.end(),
                        [](const NativeStageAggregateSpec &aggregate) {
                            return aggregate.kind ==
                                   NativeStageAggregateKind::COUNT_DISTINCT;
                        }) != update.aggregates.end();
            }
            for (auto &group : plan.stage_graph->GroupEncodes()) {
                requirements.representative_payload =
                    requirements.representative_payload ||
                    !group.representative_payload_slots.empty();
                if (group.key_slots.size() > 1) {
                    requirements.composite_group_key = true;
                    requirements.bounded_composite_group_key = true;
                } else {
                    requirements.group_key = true;
                }
                for (auto key_slot : group.key_slots) {
                    auto slot = std::find_if(
                        plan.stage_graph->Slots().begin(),
                        plan.stage_graph->Slots().end(),
                        [&](const NativeTypedSlot &candidate) {
                            return candidate.id == key_slot;
                        });
                    requirements.string_group_key =
                        requirements.string_group_key ||
                        (slot != plan.stage_graph->Slots().end() &&
                         slot->type.logical_type ==
                             NativeStageLogicalType::VARCHAR);
                }
            }
            for (auto &probe : plan.stage_graph->HashProbes()) {
                requirements.persistent_hash_join_build_output =
                    requirements.persistent_hash_join_build_output ||
                    probe.output_mode ==
                        NativeHashProbeOutputMode::MATCHED_BUILD_ROWS;
            }
            for (auto &lookup : plan.stage_graph->GroupLookups()) {
                requirements.grouped_ordered_topn =
                    requirements.grouped_ordered_topn ||
                    !lookup.sum_max_predicates.empty();
            }
            for (auto &row_topn : plan.stage_graph->RowTopNs()) {
                requirements.grouped_ordered_topn =
                    requirements.grouped_ordered_topn ||
                    row_topn.constant_aggregate_state_id !=
                        NATIVE_STAGE_INVALID_ID;
                requirements.batch_selection_export =
                    requirements.batch_selection_export ||
                    row_topn.constant_output_slot !=
                        NATIVE_STAGE_INVALID_ID ||
                    row_topn.require_full_window;
            }
            for (auto &order : plan.stage_graph->FinalOrders()) {
                requirements.batch_selection_export =
                    requirements.batch_selection_export ||
                    order.having_global_state_id !=
                        NATIVE_STAGE_INVALID_ID;
                for (auto &key : order.keys) {
                    for (auto &update :
                         plan.stage_graph->GroupUpdates()) {
                        requirements.grouped_ordered_topn =
                            requirements.grouped_ordered_topn ||
                            std::find_if(
                                update.aggregates.begin(),
                                update.aggregates.end(),
                                [&](const NativeStageAggregateSpec
                                        &aggregate) {
                                    return aggregate.output_slot == key.slot;
                                }) != update.aggregates.end();
                    }
                }
            }
        }
        for (auto &stage : plan.stage_evaluate_runtime_specs) {
            requirements.filter =
                requirements.filter || !stage.filter_clauses.empty();
            requirements.expression =
                requirements.expression ||
                !stage.expression_instructions.empty();
            requirements.string_append_bool =
                requirements.string_append_bool || !stage.string_bools.empty();
            requirements.string_transform =
                requirements.string_transform ||
                !stage.string_transforms.empty();
        }
    }
    for (auto &aggregate : plan.aggregates) {
        requirements.string_distinct =
            requirements.string_distinct || aggregate.string_distinct;
        requirements.decimal_product_sum =
            requirements.decimal_product_sum || aggregate.decimal_product_sum;
        if (aggregate.decimal_product_sum && !plan.filter_clauses.empty()) {
            requirements.batch_selection_export = true;
        }
    }
    return requirements;
}

unique_ptr<TableFilterSet> CopySparseFixedEqualityFilters(const NativePlan &plan) {
    if (!plan.scan || !plan.scan->table_filters || !plan.scan->projection_ids.empty())
        return nullptr;
    const auto &scan = *plan.scan;
    if (plan.filter_clauses.size() != 3 || plan.filter_root_index != 2) return nullptr;
    const auto &left = plan.filter_clauses[0];
    const auto &right = plan.filter_clauses[1];
    const auto &root = plan.filter_clauses[2];
    if (root.kind != TQEX_FILTER_CLAUSE_OR || root.left_index != 0 || root.right_index != 1 ||
        left.kind != TQEX_FILTER_CLAUSE_COMPARE || right.kind != TQEX_FILTER_CLAUSE_COMPARE ||
        left.compare_kind != TQEX_FILTER_COMPARE_EQ || right.compare_kind != TQEX_FILTER_COMPARE_EQ ||
        left.column_index < 0 || left.column_index != right.column_index ||
        static_cast<idx_t>(left.column_index) >= plan.filter_input_indices.size()) {
        return nullptr;
    }
    const auto source = plan.filter_input_indices[left.column_index];
    if (source >= scan.output_types.size() ||
        !scan.output_types[source].IsIntegral() ||
        left.scalar_value.IsNull() || left.scalar_value.type() != scan.output_types[source] ||
        right.scalar_value.IsNull() || right.scalar_value.type() != scan.output_types[source]) {
        return nullptr;
    }
    auto either = make_uniq<ConjunctionOrFilter>();
    either->child_filters.push_back(make_uniq<ConstantFilter>(ExpressionType::COMPARE_EQUAL, left.scalar_value));
    either->child_filters.push_back(make_uniq<ConstantFilter>(ExpressionType::COMPARE_EQUAL, right.scalar_value));
    auto filters = scan.table_filters->Copy();
    filters->PushFilter(ColumnIndex(source), std::move(either));
    return filters;
}

TqexSupportDecision PrepareTqexPlan(NativePlan &plan, TqexExecutionMode mode,
                                    const string &device,
                                    TqexFusionPolicy fusion_policy,
                                    bool forbid_libtorch_on_gpu) {
    plan.fusion_policy = fusion_policy;
    ConfigureVarcharDictionaryRawRequirements(plan);
    if (plan.kind != NativePlanKind::UNGROUPED_AGGREGATE_SCAN &&
        plan.kind != NativePlanKind::GROUPED_AGGREGATE_SCAN &&
        plan.kind != NativePlanKind::LINEAR_AGGREGATE_SCAN &&
        plan.kind != NativePlanKind::FILTERED_SCAN &&
        plan.kind != NativePlanKind::ORDERED_FILTERED_SCAN &&
        plan.kind != NativePlanKind::JOIN_UNGROUPED_AGGREGATE &&
        plan.kind !=
            NativePlanKind::PERSISTENT_JOIN_UNGROUPED_DECIMAL_AGGREGATE &&
        plan.kind != NativePlanKind::STAGE_GRAPH) {
        return TqexSupportDecision(true, TqexSupportCode::SUPPORTED,
                                   "native plan has no external runtime dependency");
    }
    vector<int32_t> device_candidates;
    if (device == "auto") {
        device_candidates.push_back(0);
        if (mode != TqexExecutionMode::TQEX_GPU) {
            device_candidates.push_back(-1);
        }
    } else {
        string parse_error;
        const auto device_index = ResolveNativeAggregateDevice(device, parse_error);
        if (device_index < -1) {
            return TqexSupportDecision(false, TqexSupportCode::BACKEND_UNAVAILABLE,
                                       parse_error, "PROJECTION/AGGREGATE/GET");
        }
        if (mode == TqexExecutionMode::TQEX_GPU && device_index < 0) {
            return TqexSupportDecision(false, TqexSupportCode::GPU_IMPLEMENTATION_UNAVAILABLE,
                                       "tqex-gpu cannot use tqex_device=cpu",
                                       "PROJECTION/AGGREGATE/GET");
        }
        device_candidates.push_back(device_index);
    }
    string error;
    string selected_device;
    const auto backend_requirements = BackendRequirementsForPlan(plan);
    NativeNumericPairCountWindowShape numeric_pair_shape;
    string numeric_pair_reason;
    const auto numeric_pair_candidate =
        TryGetNativeNumericPairCountWindowShape(
            plan, numeric_pair_shape, numeric_pair_reason);
    plan.numeric_pair_count_window_capable = false;
    NativeMultiKeyCountOnceShape multi_key_shape;
    string multi_key_reason;
    const auto multi_key_candidate = TryGetNativeMultiKeyCountOnceShape(
        plan, multi_key_shape, multi_key_reason);
    plan.multi_key_count_once_capable = false;
    NativeTemporalMinuteCountShape temporal_minute_shape;
    string temporal_minute_reason;
    const auto temporal_minute_candidate =
        TryGetNativeTemporalMinuteCountShape(
            plan, temporal_minute_shape, temporal_minute_reason);
    plan.temporal_minute_count_capable = false;
    for (auto device_index : device_candidates) {
        auto device_requirements = backend_requirements;
        device_requirements.numeric_pair_count_window =
            numeric_pair_candidate && device_index >= 0;
        device_requirements.multi_key_count_once =
            multi_key_candidate && device_index >= 0;
        device_requirements.temporal_count_once =
            temporal_minute_candidate && device_index >= 0;
        const auto *override_path = std::getenv("TQEX_LIBTORCH_LIBRARY");
        const string module = override_path ? override_path : "";
        const bool gpu_fast_mode =
            (mode == TqexExecutionMode::TQEX_GPU || mode == TqexExecutionMode::AUTO);
        const bool overlap = (module.empty() || module == "libtqex_libtorch.so" ||
                              StringUtil::EndsWith(module, "/libtqex_libtorch.so")) &&
            gpu_fast_mode && device_index == 0 && device_requirements.string_dictionary &&
            plan.kind == NativePlanKind::GROUPED_AGGREGATE_SCAN && plan.grouped_aggregates.size() == 1 &&
            plan.grouped_aggregates.front().backend_spec.kind == TQEX_GROUPED_AGGREGATE_KIND_COUNT_DISTINCT &&
            plan.scan && plan.scan->table_filters && !plan.string_filters.empty() && StorageOwnsAllStringPredicates(plan);
        const bool text_min = device_index == 0 && gpu_fast_mode &&
            plan.kind == NativePlanKind::GROUPED_AGGREGATE_SCAN && plan.grouped_aggregates.size() == 2 &&
            plan.grouped_aggregates[0].string_min != plan.grouped_aggregates[1].string_min &&
            plan.grouped_aggregates[plan.grouped_aggregates[0].string_min ? 1 : 0].backend_spec.kind ==
                TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR &&
            plan.grouped_limit > 0 && plan.grouped_limit <= 1024 && plan.grouped_order_sources.size() == 1 &&
            plan.string_filters.size() == 2 && plan.scan && plan.scan->table_filters &&
            std::any_of(plan.string_filters.begin(), plan.string_filters.end(), [](const NativeStringFilterSpec &f) {
                return f.kind == TQEX_STRING_PREDICATE_LIKE && f.like_kind == TQEX_STRING_LIKE_CONTAINS &&
                    !f.negate && !f.literal.empty() && f.literal.size() <= 64;
            }) && StorageOwnsAllStringPredicates(plan);
        const bool host_window = gpu_fast_mode && device_index == 0 &&
            plan.kind == NativePlanKind::ORDERED_FILTERED_SCAN && plan.ordered_late_materialized &&
            plan.ordered_fetch_scan && plan.scan && plan.scan->table_filters && !plan.string_filters.empty() &&
            plan.ordered_limit > 0 && plan.ordered_limit <= 32 && plan.ordered_offset >= 0 &&
            plan.ordered_offset <= 32-plan.ordered_limit && plan.ordered_sort_keys.size() == 1 &&
            !plan.ordered_sort_keys[0].null_order && plan.ordered_sort_keys[0].type == LogicalType::TIMESTAMP &&
            plan.ordered_output_sources.size() == 1 && plan.ordered_output_sources[0] < plan.scan->column_ids.size() &&
            plan.scan->column_ids[plan.ordered_output_sources[0]].IsRowIdColumn() && StorageOwnsAllStringPredicates(plan);
        const bool binary_timestamp_ties = gpu_fast_mode && device_index == 0 &&
            plan.kind == NativePlanKind::ORDERED_FILTERED_SCAN && !plan.ordered_late_materialized &&
            plan.ordered_persistent_topn_eligible && plan.scan && plan.scan->bind_data &&
            plan.scan->function.name == "seq_scan" && plan.scan->table_filters &&
            plan.scan->bind_data->Cast<TableScanBindData>().table.ParentCatalog().GetAttached().IsReadOnly() &&
            plan.ordered_limit > 0 && plan.ordered_limit <= 32 &&
            plan.ordered_offset >= 0 && plan.ordered_offset <= 32 - plan.ordered_limit &&
            plan.ordered_sort_keys.size() == 2 && !plan.ordered_sort_keys[0].null_order &&
            plan.ordered_sort_keys[0].type == LogicalType::TIMESTAMP &&
            plan.ordered_sort_keys[1].type == LogicalType::VARCHAR &&
            StringType::GetCollation(plan.ordered_sort_keys[1].type).empty() &&
            plan.ordered_output_sources == vector<idx_t>{plan.ordered_sort_keys[1].source_index} &&
            plan.string_filters.size() == 1 && plan.string_filters[0].input_index == plan.ordered_output_sources[0] &&
            plan.string_filters[0].kind == TQEX_STRING_PREDICATE_NE && !plan.string_filters[0].negate &&
            plan.string_filters[0].literal.empty() && StorageOwnsAllStringPredicates(plan);
        const bool single_binary_nonempty_window = gpu_fast_mode && device_index == 0 &&
            plan.kind == NativePlanKind::ORDERED_FILTERED_SCAN && !plan.ordered_late_materialized &&
            plan.ordered_persistent_topn_eligible && plan.scan && plan.scan->bind_data &&
            plan.scan->function.name == "seq_scan" && plan.scan->table_filters &&
            plan.scan->bind_data->Cast<TableScanBindData>().table.ParentCatalog().GetAttached().IsReadOnly() &&
            plan.ordered_limit > 0 && plan.ordered_limit <= 32 &&
            plan.ordered_offset >= 0 && plan.ordered_offset <= 32 - plan.ordered_limit &&
            plan.ordered_sort_keys.size() == 1 && !plan.ordered_sort_keys[0].null_order &&
            plan.ordered_sort_keys[0].type == LogicalType::VARCHAR &&
            StringType::GetCollation(plan.ordered_sort_keys[0].type).empty() &&
            plan.ordered_output_sources == vector<idx_t>{plan.ordered_sort_keys[0].source_index} &&
            plan.string_filters.size() == 1 && plan.string_filters[0].input_index == plan.ordered_output_sources[0] &&
            plan.string_filters[0].kind == TQEX_STRING_PREDICATE_NE && !plan.string_filters[0].negate &&
            plan.string_filters[0].literal.empty() && StorageOwnsAllStringPredicates(plan);
        const bool text_count = device_index == 0 && gpu_fast_mode &&
            plan.kind == NativePlanKind::GROUPED_AGGREGATE_SCAN && plan.grouped_keys.size() == 1 &&
            plan.grouped_keys[0].logical_type == LogicalType::VARCHAR &&
            plan.varchar_dictionary_requests.size() == 1 && plan.grouped_aggregates.size() == 1 &&
            plan.grouped_aggregates[0].backend_spec.kind == TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR &&
            plan.scan && plan.scan->bind_data && plan.scan->function.name == "seq_scan" &&
            plan.scan->projection_ids.empty() && plan.scan->table_filters &&
            plan.scan->table_filters->filters.size() >= 3 &&
            plan.scan->bind_data->Cast<TableScanBindData>().table.ParentCatalog().GetAttached().IsReadOnly() &&
            (plan.string_filters.empty() ||
             (plan.string_filters.size() == 1 && !plan.string_filters[0].negate &&
              plan.string_filters[0].kind == TQEX_STRING_PREDICATE_NE && plan.string_filters[0].literal.empty())) &&
            StorageOwnsAllStringPredicates(plan);
        const bool sparse_count = device_index == 0 && gpu_fast_mode &&
            plan.kind == NativePlanKind::GROUPED_AGGREGATE_SCAN && plan.grouped_keys.size() == 2 &&
            plan.grouped_aggregates.size() == 1 &&
            plan.grouped_aggregates[0].backend_spec.kind == TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR &&
            plan.scan && plan.scan->bind_data && plan.scan->function.name == "seq_scan" &&
            plan.scan->projection_ids.empty() && plan.scan->table_filters &&
            plan.scan->table_filters->filters.size() >= 3 && plan.string_filters.empty() &&
            plan.scan->bind_data->Cast<TableScanBindData>().table.ParentCatalog().GetAttached().IsReadOnly() &&
            std::all_of(plan.grouped_keys.begin(), plan.grouped_keys.end(), [](const NativeGroupedKeySpec &key) {
                return key.logical_type.IsIntegral() || key.logical_type == LogicalType::DATE;
            });
        if (sparse_count && !plan.filter_clauses.empty()) {
            // The fallback uses the same scan, so install the exact predicate
            // before dropping the redundant residual filter program.
            auto storage_filters = CopySparseFixedEqualityFilters(plan);
            if (storage_filters) {
                plan.scan->table_filters = std::move(storage_filters);
                plan.filter_clauses.clear();
                plan.filter_input_indices.clear();
                plan.filter_input_scalar_types.clear();
                plan.filter_root_index = -1;
            }
        }
        const bool default_lib = module.empty() || module == "libtqex_libtorch.so" ||
                                 StringUtil::EndsWith(module, "/libtqex_libtorch.so");
        const bool allow_fast_streaming_base =
            default_lib && gpu_fast_mode && device_index == 0 &&
            plan.cuda_graph_policy != TqexFusionPolicy::REQUIRED &&
            plan.grouped_update_many_policy != TqexFusionPolicy::REQUIRED &&
            fusion_policy != TqexFusionPolicy::REQUIRED &&
            plan.scan && plan.scan->bind_data && plan.scan->function.name == "seq_scan" &&
            plan.scan->bind_data->Cast<TableScanBindData>().table.IsDuckTable() &&
            IsTableEligibleForFastGpuStorePlan(
                plan.scan->bind_data->Cast<TableScanBindData>().table.Cast<DuckTableEntry>()) &&
            plan.joined_expression_instructions.empty();
        const bool allow_fast_streaming = allow_fast_streaming_base && plan.filter_clauses.empty();
        const idx_t scan_total_rows = allow_fast_streaming_base
            ? plan.scan->bind_data->Cast<TableScanBindData>().table.GetStorage().GetTotalRows()
            : 0;
        // Route read-only tables onto GPU compressed fast paths instead of
        // diverting them into the legacy resident batch replay cache.
        const bool large_table = scan_total_rows >= 100000;
        const bool non_empty_ro_table = scan_total_rows > 0;
        const bool scan_has_filters = plan.scan && plan.scan->table_filters &&
                                      !plan.scan->table_filters->filters.empty();
        const bool string_filters_ok =
            plan.string_filters.empty() || StorageOwnsAllStringPredicates(plan) ||
            (non_empty_ro_table && !scan_has_filters);

        const bool tl_fixed_reduce = allow_fast_streaming &&
            plan.kind == NativePlanKind::UNGROUPED_AGGREGATE_SCAN &&
            !plan.aggregates.empty() && plan.string_filters.empty() &&
            plan.string_transforms.empty() && !plan.string_case &&
            plan.expression_instructions.empty() && plan.varchar_dictionary_requests.empty() &&
            (scan_has_filters || non_empty_ro_table) &&
            std::none_of(plan.aggregates.begin(), plan.aggregates.end(),
                         [](const NativeAggregateSpec &a) {
                             return a.string_distinct || a.decimal_product_sum ||
                                    a.backend_spec.kind == TQEX_AGGREGATE_KIND_COUNT_DISTINCT ||
                                    a.input_type.id() == LogicalTypeId::DECIMAL;
                         });
        const bool tl_distinct_i64 = allow_fast_streaming &&
            plan.kind == NativePlanKind::UNGROUPED_AGGREGATE_SCAN &&
            plan.aggregates.size() == 1 && !plan.aggregates[0].string_distinct &&
            plan.aggregates[0].backend_spec.kind == TQEX_AGGREGATE_KIND_COUNT_DISTINCT &&
            (plan.aggregates[0].input_type.IsIntegral() ||
             plan.aggregates[0].input_type == LogicalType::DATE ||
             plan.aggregates[0].input_type == LogicalType::TIMESTAMP) &&
            plan.string_filters.empty() && plan.string_transforms.empty() && !plan.string_case &&
            plan.expression_instructions.empty() && (scan_has_filters || non_empty_ro_table);
        const bool tl_string_distinct = allow_fast_streaming &&
            plan.kind == NativePlanKind::UNGROUPED_AGGREGATE_SCAN &&
            plan.aggregates.size() == 1 && plan.aggregates[0].string_distinct &&
            plan.string_filters.empty() && plan.string_transforms.empty() && !plan.string_case &&
            plan.expression_instructions.empty() && (scan_has_filters || non_empty_ro_table);
        const bool tl_string_key_agg = allow_fast_streaming &&
            plan.kind == NativePlanKind::GROUPED_AGGREGATE_SCAN &&
            plan.grouped_filtered_topn &&
            plan.grouped_keys.size() == 1 &&
            plan.grouped_keys[0].logical_type == LogicalType::VARCHAR &&
            !plan.string_transforms.empty() && plan.string_transforms.size() <= 2 &&
            plan.string_filters.size() == 1 && string_filters_ok &&
            !plan.string_case && plan.expression_instructions.empty() &&
            plan.grouped_limit > 0 && plan.grouped_limit <= 1024;
        const bool tl_string_contains = allow_fast_streaming &&
            plan.kind == NativePlanKind::UNGROUPED_AGGREGATE_SCAN &&
            plan.aggregates.size() == 1 && !plan.aggregates[0].string_distinct &&
            plan.aggregates[0].backend_spec.kind == TQEX_AGGREGATE_KIND_COUNT_STAR &&
            plan.string_filters.size() == 1 &&
            plan.string_filters[0].kind == TQEX_STRING_PREDICATE_LIKE &&
            plan.string_filters[0].like_kind == TQEX_STRING_LIKE_CONTAINS &&
            !plan.string_filters[0].literal.empty() &&
            plan.string_filters[0].literal.size() <= 64 &&
            plan.string_transforms.empty() && !plan.string_case &&
            plan.expression_instructions.empty() &&
            (!scan_has_filters || StorageOwnsAllStringPredicates(plan));
        const bool tl_streamed_text_grouped = allow_fast_streaming &&
            plan.kind == NativePlanKind::GROUPED_AGGREGATE_SCAN &&
            plan.grouped_keys.size() <= 1 &&
            (plan.grouped_keys.empty() ? plan.grouped_group_key_type
                                       : plan.grouped_keys[0].logical_type) == LogicalType::VARCHAR &&
            plan.string_filters.size() >= (non_empty_ro_table ? 1u : 2u) &&
            plan.string_filters.size() <= 3 &&
            string_filters_ok &&
            std::any_of(plan.string_filters.begin(), plan.string_filters.end(),
                        [](const NativeStringFilterSpec &f) {
                            return f.kind == TQEX_STRING_PREDICATE_LIKE &&
                                   f.like_kind == TQEX_STRING_LIKE_CONTAINS && !f.negate &&
                                   !f.literal.empty() && f.literal.size() <= 64;
                        }) &&
            plan.string_transforms.empty() && !plan.string_case &&
            plan.expression_instructions.empty() &&
            plan.grouped_limit > 0 && plan.grouped_limit <= 1024;
        const bool tl_pair_heavy = allow_fast_streaming &&
            plan.kind == NativePlanKind::GROUPED_AGGREGATE_SCAN &&
            plan.grouped_keys.size() == 2 && plan.grouped_aggregates.size() == 3 &&
            plan.grouped_limit > 0 && plan.grouped_limit <= 64 &&
            plan.string_transforms.empty() && !plan.string_case &&
            plan.expression_instructions.empty() && (scan_has_filters || large_table) &&
            string_filters_ok;
        const bool fast_int_distinct = allow_fast_streaming &&
            plan.kind == NativePlanKind::GROUPED_AGGREGATE_SCAN &&
            plan.grouped_keys.size() <= 1 && !scan_has_filters && large_table &&
            plan.string_filters.empty() && plan.string_transforms.empty() && !plan.string_case &&
            plan.expression_instructions.empty() && plan.varchar_dictionary_requests.empty() &&
            plan.grouped_limit > 0 && plan.grouped_limit <= 64 &&
            std::any_of(plan.grouped_aggregates.begin(), plan.grouped_aggregates.end(),
                        [](const NativeGroupedAggregateSpec &a) {
                            return a.backend_spec.kind == TQEX_GROUPED_AGGREGATE_KIND_COUNT_DISTINCT &&
                                   a.input_type == LogicalType::BIGINT;
                        });
        const bool fast_str_distinct_group = allow_fast_streaming && large_table &&
            !scan_has_filters && plan.kind == NativePlanKind::GROUPED_AGGREGATE_SCAN &&
            plan.grouped_aggregates.size() == 1 &&
            plan.grouped_aggregates[0].backend_spec.kind == TQEX_GROUPED_AGGREGATE_KIND_COUNT_DISTINCT &&
            plan.grouped_keys.size() <= 2 && !plan.varchar_dictionary_requests.empty() &&
            plan.string_transforms.empty() && !plan.string_case &&
            plan.expression_instructions.empty();
        const bool fast_numeric_count = allow_fast_streaming &&
            plan.kind == NativePlanKind::GROUPED_AGGREGATE_SCAN &&
            plan.grouped_keys.size() <= 1 && plan.grouped_aggregates.size() == 1 &&
            plan.grouped_aggregates[0].backend_spec.kind == TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR &&
            plan.scan->output_types.size() == 1 &&
            (plan.scan->output_types[0] == LogicalType::SMALLINT ||
             plan.scan->output_types[0] == LogicalType::INTEGER ||
             plan.scan->output_types[0] == LogicalType::BIGINT) &&
            plan.string_filters.empty() && plan.string_transforms.empty() && !plan.string_case &&
            plan.expression_instructions.empty() && plan.varchar_dictionary_requests.empty() &&
            (scan_has_filters || non_empty_ro_table);
        const bool fast_length_avg = allow_fast_streaming &&
            plan.kind == NativePlanKind::GROUPED_AGGREGATE_SCAN &&
            plan.grouped_keys.size() == 1 &&
            (plan.grouped_keys[0].logical_type == LogicalType::TINYINT ||
             plan.grouped_keys[0].logical_type == LogicalType::SMALLINT ||
             plan.grouped_keys[0].logical_type == LogicalType::INTEGER ||
             plan.grouped_keys[0].logical_type == LogicalType::BIGINT) &&
            plan.string_transforms.size() == 1 &&
            (plan.string_transforms[0].kind == TQEX_STRING_TRANSFORM_BYTE_LENGTH ||
             plan.string_transforms[0].kind == TQEX_STRING_TRANSFORM_UTF8_CODEPOINT_LENGTH) &&
            plan.string_filters.size() == 1 && string_filters_ok &&
            !plan.string_case && plan.expression_instructions.empty() &&
            plan.grouped_limit > 0 && plan.grouped_limit <= 1024;
        NativeTemporalMinuteCountShape fast_temporal_shape;
        string fast_temporal_reason;
        const bool fast_temporal_count = allow_fast_streaming &&
            plan.kind == NativePlanKind::GROUPED_AGGREGATE_SCAN &&
            scan_has_filters && plan.string_filters.empty() &&
            plan.string_transforms.empty() && !plan.string_case &&
            TryGetNativeTemporalMinuteCountShape(plan, fast_temporal_shape, fast_temporal_reason, true);
        const bool fast_compact_general = allow_fast_streaming &&
            plan.kind == NativePlanKind::GROUPED_AGGREGATE_SCAN &&
            plan.grouped_aggregates.size() == 1 &&
            plan.grouped_aggregates[0].backend_spec.kind == TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR &&
            plan.string_transforms.empty() && (scan_has_filters || large_table) &&
            string_filters_ok &&
            ((!plan.string_case && plan.varchar_dictionary_requests.size() == 1 &&
              plan.grouped_keys.size() <= 3) ||
             (plan.string_case && plan.varchar_dictionary_requests.size() == 2 &&
              scan_has_filters));
        const bool fast_linear_aggregate = allow_fast_streaming && large_table &&
            plan.kind == NativePlanKind::LINEAR_AGGREGATE_SCAN &&
            !scan_has_filters && !plan.linear_filter_fusion_selected &&
            plan.string_filters.empty() && plan.string_transforms.empty() &&
            !plan.string_case && plan.expression_instructions.empty() &&
            !plan.linear_aggregate_specs.empty();
        const bool fast_selective_grouped = allow_fast_streaming_base && large_table &&
            plan.kind == NativePlanKind::GROUPED_AGGREGATE_SCAN &&
            (scan_has_filters || !plan.filter_clauses.empty()) &&
            !plan.grouped_unordered_limit && !plan.grouped_ordered_full &&
            !plan.grouped_filtered_topn && plan.grouped_having_count_greater_than < 0 &&
            plan.grouped_aggregates.size() == 1 && !plan.grouped_aggregates[0].string_min &&
            plan.grouped_aggregates[0].backend_spec.kind == TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR &&
            plan.grouped_limit >= 0 && plan.grouped_limit <= 2048 &&
            plan.string_transforms.empty() && !plan.string_case &&
            plan.expression_instructions.empty() && string_filters_ok;
        const bool fast_unordered_grouped_limit = allow_fast_streaming_base && large_table &&
            plan.kind == NativePlanKind::GROUPED_AGGREGATE_SCAN &&
            plan.grouped_unordered_limit && plan.grouped_order_sources.empty() &&
            plan.grouped_having_count_greater_than < 0 &&
            plan.grouped_limit >= 0 && plan.grouped_offset >= 0 &&
            plan.string_transforms.empty() && !plan.string_case &&
            plan.expression_instructions.empty() && string_filters_ok;
        const bool single_eq_filter_clause =
            plan.filter_clauses.size() == 1 &&
            plan.filter_clauses[0].kind == TQEX_FILTER_CLAUSE_COMPARE &&
            plan.filter_clauses[0].compare_kind == TQEX_FILTER_COMPARE_EQ;
        const bool fast_filtered_point_select =
            ((allow_fast_streaming && scan_has_filters) ||
             (allow_fast_streaming_base && !plan.filter_clauses.empty() &&
              (large_table || (non_empty_ro_table && single_eq_filter_clause)))) &&
            plan.kind == NativePlanKind::FILTERED_SCAN &&
            plan.string_filters.empty() &&
            plan.string_transforms.empty() && !plan.string_case &&
            plan.expression_instructions.empty() && !plan.filtered_output_sources.empty();
        const bool fast_filtered_topn_ordered =
            (allow_fast_streaming ||
             (allow_fast_streaming_base && !plan.filter_clauses.empty() &&
              (large_table || (non_empty_ro_table && single_eq_filter_clause)))) &&
            plan.kind == NativePlanKind::ORDERED_FILTERED_SCAN &&
            plan.ordered_limit >= 0 && plan.ordered_offset >= 0 &&
            plan.ordered_offset <= 1024 && plan.ordered_limit <= 1024 - plan.ordered_offset &&
            !plan.ordered_sort_keys.empty() && plan.ordered_sort_keys.size() <= 2 &&
            plan.string_transforms.empty() && !plan.string_case &&
            plan.expression_instructions.empty() && string_filters_ok;

        if (((overlap || text_min || host_window || binary_timestamp_ties ||
              single_binary_nonempty_window || text_count || sparse_count) &&
             plan.filter_clauses.empty() && plan.expression_instructions.empty() &&
             plan.joined_expression_instructions.empty() && !plan.string_case &&
             plan.string_transforms.empty()) ||
            tl_fixed_reduce || tl_distinct_i64 || tl_string_distinct || tl_string_key_agg ||
            tl_string_contains || tl_streamed_text_grouped ||
            tl_pair_heavy || fast_int_distinct || fast_str_distinct_group ||
            fast_numeric_count || fast_length_avg || fast_temporal_count || fast_compact_general ||
            fast_linear_aggregate || fast_selective_grouped || fast_unordered_grouped_limit ||
            fast_filtered_point_select || fast_filtered_topn_ordered) {
            using Kind = NativeAggregateBackend::FastScanKind;
            auto kind = Kind::TEXT_DISTINCT;
            if (host_window || binary_timestamp_ties || single_binary_nonempty_window ||
                fast_filtered_point_select || fast_filtered_topn_ordered) kind = Kind::HOST_WINDOW;
            if (text_min) kind = Kind::TEXT_MIN;
            if (text_count || sparse_count || fast_compact_general) kind = Kind::COMPACT_COUNT;
            if (tl_fixed_reduce || fast_temporal_count || fast_linear_aggregate ||
                fast_selective_grouped || fast_unordered_grouped_limit) kind = Kind::FIXED_REDUCE;
            if (tl_distinct_i64) kind = Kind::DISTINCT_I64;
            if (tl_string_distinct) kind = Kind::STRING_DISTINCT;
            if (tl_string_key_agg) kind = Kind::STRING_KEY_AGG;
            if (tl_string_contains) kind = Kind::STRING_CONTAINS;
            if (tl_streamed_text_grouped) kind = Kind::SMALL_GROUPED_AGG;
            if (tl_pair_heavy) kind = Kind::PAIR_HEAVY;
            if (fast_int_distinct) kind = Kind::INT_DISTINCT;
            if (fast_numeric_count) kind = Kind::NUMERIC_COUNT;
            if (fast_length_avg) kind = Kind::LENGTH_AVG;
            auto fast = NativeAggregateBackend::OpenFastScan(device_requirements, kind,
                                                             plan.aggregate_backend.ready,
                                                             plan.aggregate_backend.full);
            if (fast) {
                plan.aggregate_backend.owner = std::move(fast);
                selected_device = "cuda:0";
                break;
            }
        }
        if (forbid_libtorch_on_gpu && device_index >= 0) {
            error = "zero-LibTorch GPU fast-only mode forbids loading libtqex_libtorch.so";
            continue;
        }
        auto backend = NativeAggregateBackend::Open(device_index, device_requirements, error,
                                                   overlap ? &plan.aggregate_backend.ready : nullptr);
        auto numeric_pair_capable =
            static_cast<bool>(backend) &&
            device_requirements.numeric_pair_count_window;
        auto multi_key_capable = static_cast<bool>(backend) &&
                                 device_requirements.multi_key_count_once &&
                                 (multi_key_shape.distinct_value_source == DConstants::INVALID_INDEX ||
                                  backend->SupportsMultiKeyCountDistinctOnce());
        auto temporal_minute_capable =
            static_cast<bool>(backend) &&
            device_requirements.temporal_count_once;
        if (!backend &&
            (device_requirements.numeric_pair_count_window ||
             device_requirements.multi_key_count_once ||
             device_requirements.temporal_count_once)) {
            device_requirements.numeric_pair_count_window = false;
            device_requirements.multi_key_count_once = false;
            device_requirements.temporal_count_once = false;
            backend = NativeAggregateBackend::Open(
                device_index, device_requirements, error);
            numeric_pair_capable = false;
            multi_key_capable = false;
            temporal_minute_capable = false;
        }
        if (backend) {
            plan.aggregate_backend.owner = std::move(backend);
            plan.numeric_pair_count_window_capable = numeric_pair_capable;
            plan.multi_key_count_once_capable = multi_key_capable;
            plan.temporal_minute_count_capable = temporal_minute_capable;
            selected_device = device_index < 0 ? "cpu" : "cuda:" + std::to_string(device_index);
            break;
        }
    }
    if (!plan.aggregate_backend) {
        return TqexSupportDecision(
            false, TqexSupportCode::BACKEND_UNAVAILABLE,
            "LibTorch backend is unavailable for this plan: " + error,
            "PROJECTION/AGGREGATE/GET");
    }
    vector<FilterClauseStorage> fused_filter_storage;
    vector<tqex_filter_clause> prepared_filter_clauses;
    const bool ordered_topn_fast_gpu =
        plan.kind == NativePlanKind::ORDERED_FILTERED_SCAN &&
        plan.ordered_limit > 0 && plan.ordered_offset >= 0 &&
        (plan.ordered_limit + plan.ordered_offset) <= 1024 &&
        !plan.ordered_sort_keys.empty() && plan.ordered_sort_keys.size() <= 2u &&
        plan.expression_instructions.empty() && plan.string_transforms.empty() &&
        !plan.string_case;
    const bool fast_gpu_filter_clauses_handled =
        forbid_libtorch_on_gpu && plan.aggregate_backend.full.valid() &&
        (ordered_topn_fast_gpu ||
         (plan.kind == NativePlanKind::FILTERED_SCAN && plan.filter_clauses.size() == 1 &&
          plan.filter_clauses[0].kind == TQEX_FILTER_CLAUSE_COMPARE &&
          plan.filter_clauses[0].compare_kind == TQEX_FILTER_COMPARE_EQ) ||
         (plan.scan && plan.scan->bind_data && plan.scan->function.name == "seq_scan" &&
          plan.scan->bind_data->Cast<TableScanBindData>().table.IsDuckTable() &&
          plan.scan->bind_data->Cast<TableScanBindData>().table.GetStorage().GetTotalRows() >=
              100000));
    if (!plan.filter_clauses.empty() && !fast_gpu_filter_clauses_handled) {
        if (forbid_libtorch_on_gpu && plan.aggregate_backend.full.valid()) {
            return TqexSupportDecision(
                false, TqexSupportCode::BACKEND_UNAVAILABLE,
                "filter_clauses require general zero-LibTorch TCR GPU executor",
                "PROJECTION/FILTER/GET");
        }
        try {
            prepared_filter_clauses = BuildFilterClauses(plan, fused_filter_storage);
            plan.filter_program = plan.aggregate_backend->CreateFilter(
                prepared_filter_clauses, plan.filter_root_index);
        } catch (const std::exception &exception) {
            return TqexSupportDecision(
                false, TqexSupportCode::BACKEND_UNAVAILABLE,
                "LibTorch filter preparation failed: " + string(exception.what()),
                "PROJECTION/AGGREGATE/GET/table_filter");
        }
    }
    if (!plan.expression_instructions.empty() && !plan.aggregate_backend.full.valid()) {
        try {
            plan.expression_program = plan.aggregate_backend->CreateExpression(
                plan.expression_instructions, plan.expression_outputs);
        } catch (const std::exception &exception) {
            return TqexSupportDecision(
                false, TqexSupportCode::BACKEND_UNAVAILABLE,
                "LibTorch expression preparation failed: " + string(exception.what()),
                "PROJECTION/AGGREGATE/PROJECTION/GET");
        }
    }
    if (!plan.joined_expression_instructions.empty()) {
        try {
            plan.joined_expression_program =
                plan.aggregate_backend->CreateExpression(
                    plan.joined_expression_instructions,
                    plan.joined_expression_outputs);
        } catch (const std::exception &exception) {
            return TqexSupportDecision(
                false, TqexSupportCode::BACKEND_UNAVAILABLE,
                "LibTorch joined expression preparation failed: " +
                    string(exception.what()),
                "PROJECTION/AGGREGATE/FILTER/JOIN/expression");
        }
    }
    if (plan.kind == NativePlanKind::STAGE_GRAPH) {
        if (!plan.stage_graph) {
            return TqexSupportDecision(
                false, TqexSupportCode::BACKEND_UNAVAILABLE,
                "native stage graph plan is missing its validated graph",
                "STAGE_GRAPH");
        }
        vector<const NativeStageNode *> scan_nodes;
        vector<const NativeStageNode *> evaluate_nodes;
        for (auto &node : plan.stage_graph->Nodes()) {
            if (node.kind == NativeStageKind::SCAN) {
                scan_nodes.push_back(&node);
            } else if (node.kind == NativeStageKind::EVALUATE) {
                evaluate_nodes.push_back(&node);
            }
        }
        if (scan_nodes.size() != plan.stage_scan_runtime_specs.size()) {
            return TqexSupportDecision(
                false, TqexSupportCode::BACKEND_UNAVAILABLE,
                "native stage graph scan runtime side-table arity differs",
                "STAGE_GRAPH/SCAN");
        }
        for (idx_t index = 0; index < scan_nodes.size(); ++index) {
            auto &node = *scan_nodes[index];
            auto &runtime = plan.stage_scan_runtime_specs[index];
            if (node.spec_index != index ||
                node.spec_index >= plan.stage_graph->Scans().size() ||
                runtime.stage_id != node.id || !runtime.scan ||
                runtime.output_slots !=
                    plan.stage_graph->Scans()[node.spec_index].output_slots ||
                runtime.output_slots.size() != runtime.output_sources.size()) {
                return TqexSupportDecision(
                    false, TqexSupportCode::BACKEND_UNAVAILABLE,
                    "native stage graph scan stage-id/spec alignment differs",
                    "STAGE_GRAPH/SCAN");
            }
            for (auto source : runtime.output_sources) {
                if (source >= runtime.scan->output_types.size()) {
                    return TqexSupportDecision(
                        false, TqexSupportCode::BACKEND_UNAVAILABLE,
                        "native stage graph scan source is out of range",
                        "STAGE_GRAPH/SCAN");
                }
            }
        }
        if (evaluate_nodes.size() !=
            plan.stage_evaluate_runtime_specs.size()) {
            return TqexSupportDecision(
                false, TqexSupportCode::BACKEND_UNAVAILABLE,
                "native stage graph evaluate runtime side-table arity differs",
                "STAGE_GRAPH/EVALUATE");
        }
        plan.stage_prepared_evaluate_stage_ids.clear();
        plan.stage_filter_programs.clear();
        plan.stage_string_transform_programs.clear();
        plan.stage_string_programs.clear();
        plan.stage_expression_programs.clear();
        bool requires_bool_selection = std::any_of(
            plan.stage_graph->GroupLookups().begin(),
            plan.stage_graph->GroupLookups().end(),
            [](const NativeGroupLookupStageSpec &lookup) {
                return lookup.intersect_selection;
            });
        for (idx_t index = 0; index < evaluate_nodes.size(); ++index) {
            auto &node = *evaluate_nodes[index];
            auto &runtime = plan.stage_evaluate_runtime_specs[index];
            if (node.spec_index != index ||
                node.spec_index >= plan.stage_graph->Evaluations().size() ||
                runtime.stage_id != node.id) {
                return TqexSupportDecision(
                    false, TqexSupportCode::BACKEND_UNAVAILABLE,
                    "native stage graph evaluate stage-id/spec alignment differs",
                    "STAGE_GRAPH/EVALUATE");
            }
            auto &graph_spec =
                plan.stage_graph->Evaluations()[node.spec_index];
            requires_bool_selection =
                requires_bool_selection || graph_spec.intersect_selection;
            vector<NativeSlotId> runtime_outputs;
            for (auto &transform : runtime.string_transforms) {
                runtime_outputs.push_back(transform.output_slot);
                if (std::find(graph_spec.input_slots.begin(),
                              graph_spec.input_slots.end(),
                              transform.input_slot) ==
                    graph_spec.input_slots.end()) {
                    return TqexSupportDecision(
                        false, TqexSupportCode::BACKEND_UNAVAILABLE,
                        "native stage graph string transform input is outside the stage",
                        "STAGE_GRAPH/EVALUATE");
                }
            }
            for (auto &string_bool : runtime.string_bools) {
                runtime_outputs.push_back(string_bool.output_slot);
                if (std::find(graph_spec.input_slots.begin(),
                              graph_spec.input_slots.end(),
                              string_bool.input_slot) ==
                        graph_spec.input_slots.end() &&
                    std::find(runtime_outputs.begin(),
                              runtime_outputs.end(),
                              string_bool.input_slot) ==
                        runtime_outputs.end()) {
                    return TqexSupportDecision(
                        false, TqexSupportCode::BACKEND_UNAVAILABLE,
                        "native stage graph string BOOL input is outside the stage",
                        "STAGE_GRAPH/EVALUATE");
                }
            }
            runtime_outputs.insert(runtime_outputs.end(),
                                   runtime.expression_output_slots.begin(),
                                   runtime.expression_output_slots.end());
            const auto instruction_count = runtime.filter_clauses.size() +
                                           runtime.string_transforms.size() +
                                           runtime.string_bools.size() +
                                           runtime.expression_instructions.size();
            if (runtime_outputs != graph_spec.output_slots ||
                runtime.intersect_selection !=
                    graph_spec.intersect_selection ||
                runtime.predicate_slot != graph_spec.predicate_slot ||
                instruction_count != graph_spec.instruction_count) {
                return TqexSupportDecision(
                    false, TqexSupportCode::BACKEND_UNAVAILABLE,
                    "native stage graph evaluate runtime contract differs from its graph spec",
                    "STAGE_GRAPH/EVALUATE");
            }
            for (auto input_slot : runtime.filter_input_slots) {
                if (std::find(graph_spec.input_slots.begin(),
                              graph_spec.input_slots.end(), input_slot) ==
                    graph_spec.input_slots.end()) {
                    return TqexSupportDecision(
                        false, TqexSupportCode::BACKEND_UNAVAILABLE,
                        "native stage graph filter input is outside the stage",
                        "STAGE_GRAPH/EVALUATE");
                }
            }
            for (auto input_slot : runtime.expression_input_slots) {
                if (std::find(graph_spec.input_slots.begin(),
                              graph_spec.input_slots.end(), input_slot) ==
                        graph_spec.input_slots.end() &&
                    std::find(runtime_outputs.begin(), runtime_outputs.end(),
                              input_slot) == runtime_outputs.end()) {
                    return TqexSupportDecision(
                        false, TqexSupportCode::BACKEND_UNAVAILABLE,
                        "native stage graph expression input is outside the stage",
                        "STAGE_GRAPH/EVALUATE");
                }
            }

            shared_ptr<NativeFilterProgram> filter_program;
            vector<shared_ptr<NativeStringTransformProgram>>
                string_transform_programs;
            vector<shared_ptr<NativeStringProgram>> string_programs;
            shared_ptr<NativeExpressionProgram> expression_program;
            try {
                if (!runtime.filter_clauses.empty()) {
                    vector<FilterClauseStorage> storage;
                    auto clauses =
                        BuildFilterClauses(runtime.filter_clauses, storage);
                    filter_program = plan.aggregate_backend->CreateFilter(
                        clauses, runtime.filter_root_index);
                } else if (runtime.filter_root_index != -1) {
                    throw InvalidInputException(
                        "empty stage filter cannot name a root clause");
                }
                for (auto &transform : runtime.string_transforms) {
                    auto program = plan.aggregate_backend
                                       ->CreateStringTransform(
                                           transform.transform);
                    auto output = std::find_if(
                        plan.stage_graph->Slots().begin(),
                        plan.stage_graph->Slots().end(),
                        [&](const NativeTypedSlot &slot) {
                            return slot.id == transform.output_slot;
                        });
                    if (output == plan.stage_graph->Slots().end()) {
                        throw InvalidInputException(
                            "stage string transform output slot is missing");
                    }
                    const auto &output_type = output->type;
                    const auto expected_scalar =
                        output_type.physical_type ==
                                NativeStagePhysicalType::STRING
                            ? TQEX_BATCH_SCALAR_STRING
                            : output_type.physical_type ==
                                      NativeStagePhysicalType::INT64
                                  ? TQEX_BATCH_SCALAR_INT64
                                  : -1;
                    if (program->Kind() != transform.transform.kind ||
                        program->OutputScalarType() != expected_scalar) {
                        throw InvalidInputException(
                            "stage string transform output contract differs from its graph slot");
                    }
                    string_transform_programs.push_back(
                        std::move(program));
                }
                for (auto &string_bool : runtime.string_bools) {
                    tqex_string_predicate predicate {};
                    predicate.kind = string_bool.predicate.kind;
                    predicate.like_kind = string_bool.predicate.like_kind;
                    predicate.negate = string_bool.predicate.negate;
                    predicate.literal.bytes =
                        string_bool.predicate.literal.data();
                    predicate.literal.byte_length = NumericCast<int64_t>(
                        string_bool.predicate.literal.size());
                    string_programs.push_back(
                        plan.aggregate_backend->CreateStringFilter(predicate));
                }
                if (!runtime.expression_instructions.empty()) {
                    expression_program =
                        plan.aggregate_backend->CreateExpression(
                            runtime.expression_instructions,
                            runtime.expression_outputs);
                }
            } catch (const std::exception &exception) {
                return TqexSupportDecision(
                    false, TqexSupportCode::BACKEND_UNAVAILABLE,
                    "LibTorch stage graph evaluate preparation failed: " +
                        string(exception.what()),
                    "STAGE_GRAPH/EVALUATE/stage[" +
                        std::to_string(node.id) + "]");
            }
            plan.stage_prepared_evaluate_stage_ids.push_back(node.id);
            plan.stage_filter_programs.push_back(std::move(filter_program));
            plan.stage_string_transform_programs.push_back(
                std::move(string_transform_programs));
            plan.stage_string_programs.push_back(std::move(string_programs));
            plan.stage_expression_programs.push_back(
                std::move(expression_program));
        }
        if (plan.stage_requires_batch_bool_selection !=
            requires_bool_selection) {
            return TqexSupportDecision(
                false, TqexSupportCode::BACKEND_UNAVAILABLE,
                "native stage graph BOOL-selection capability flag differs",
                "STAGE_GRAPH/EVALUATE");
        }
    }
    const bool has_fusion_work =
        !prepared_filter_clauses.empty() || !plan.expression_instructions.empty();
    bool linear_filter_fusion_handled = false;
    const bool select_linear_filter_fusion =
        (fusion_policy == TqexFusionPolicy::REQUIRED &&
         plan.linear_filter_fusion_available) ||
        (fusion_policy == TqexFusionPolicy::AUTO &&
         plan.linear_filter_fusion_auto_eligible);
    if (select_linear_filter_fusion &&
        plan.kind == NativePlanKind::LINEAR_AGGREGATE_SCAN &&
        plan.linear_filter_fusion_available) {
        if (plan.aggregate_backend.Metadata()->DeviceIndex() < 0) {
            linear_filter_fusion_handled = true;
            plan.linear_filter_fusion_selected = true;
        } else if (fusion_policy == TqexFusionPolicy::REQUIRED) {
            return TqexSupportDecision(
                false, TqexSupportCode::BACKEND_UNAVAILABLE,
                "required fused filtered-linear provider currently supports CPU only",
                "PROJECTION/PROJECTION/AGGREGATE/PROJECTION/GET/fusion");
        }
    }
    if (!linear_filter_fusion_handled &&
        fusion_policy == TqexFusionPolicy::REQUIRED && has_fusion_work &&
        plan.aggregate_backend.Metadata()->DeviceIndex() < 0 && plan.string_filters.empty()) {
        string fusion_error;
        plan.fused_expression_program = plan.aggregate_backend->TryCreateFusedExpression(
            prepared_filter_clauses,
            prepared_filter_clauses.empty() ? -1 : plan.filter_root_index,
            plan.expression_instructions, plan.expression_outputs, fusion_error);
        if (!plan.fused_expression_program) {
            return TqexSupportDecision(
                false, TqexSupportCode::BACKEND_UNAVAILABLE,
                "required fused WHERE/SELECT provider is unavailable: " + fusion_error,
                "PROJECTION/AGGREGATE/GET/fusion");
        }
    } else if (!linear_filter_fusion_handled &&
               fusion_policy == TqexFusionPolicy::REQUIRED && has_fusion_work) {
        return TqexSupportDecision(
            false, TqexSupportCode::BACKEND_UNAVAILABLE,
            "required fused WHERE/SELECT provider is unavailable for the selected device or expression set",
            "PROJECTION/AGGREGATE/GET/fusion");
    }
    for (auto &string_filter : plan.string_filters) {
        try {
            // These scans keep the original storage predicates for a native retry.
            if (plan.aggregate_backend.ready.valid() &&
                (StorageOwnsAllStringPredicates(plan) || forbid_libtorch_on_gpu)) {
                break;
            }
            tqex_string_predicate predicate {};
            predicate.kind = string_filter.kind;
            predicate.like_kind = string_filter.like_kind;
            predicate.negate = string_filter.negate;
            predicate.literal.bytes = string_filter.literal.data();
            predicate.literal.byte_length = NumericCast<int64_t>(string_filter.literal.size());
            plan.string_filter_programs.push_back(
                plan.aggregate_backend->CreateStringFilter(predicate));
        } catch (const std::exception &exception) {
            return TqexSupportDecision(
                false, TqexSupportCode::BACKEND_UNAVAILABLE,
                "LibTorch string filter preparation failed: " + string(exception.what()),
                "PROJECTION/AGGREGATE/GET/string_filter");
        }
    }
    if (plan.string_case && !plan.aggregate_backend.full.valid()) {
        try {
            plan.string_case_program =
                plan.aggregate_backend->CreateStringCase();
        } catch (const std::exception &exception) {
            return TqexSupportDecision(
                false, TqexSupportCode::BACKEND_UNAVAILABLE,
                "LibTorch string CASE preparation failed: " +
                    string(exception.what()),
                "TOP_N/PROJECTION/AGGREGATE/string_case");
        }
    }
    if (!plan.aggregate_backend.full.valid())
    for (auto &transform : plan.string_transforms) {
        try {
            auto program =
                plan.aggregate_backend->CreateStringTransform(transform.kind);
            if (program->Kind() != transform.kind ||
                program->OutputScalarType() !=
                    transform.output_scalar_type) {
                return TqexSupportDecision(
                    false, TqexSupportCode::BACKEND_UNAVAILABLE,
                    "LibTorch string transform output contract differs from the native plan",
                    "TOP_N/PROJECTION/FILTER/AGGREGATE/string_transform");
            }
            plan.string_transform_programs.push_back(std::move(program));
        } catch (const std::exception &exception) {
            return TqexSupportDecision(
                false, TqexSupportCode::BACKEND_UNAVAILABLE,
                "LibTorch string transform preparation failed: " +
                    string(exception.what()),
                "TOP_N/PROJECTION/FILTER/AGGREGATE/string_transform");
        }
    }
    return TqexSupportDecision(
        true, TqexSupportCode::SUPPORTED,
        plan.kind == NativePlanKind::STAGE_GRAPH
            ? "LibTorch native stage graph runtime prepared on " +
                  selected_device
            : "LibTorch native batch runtime prepared on " + selected_device,
        "PROJECTION/AGGREGATE/GET");
}

bool CanPrepareNativePlanFastOnlyOnGpu(ClientContext &context, const NativePlan &plan,
                                       TqexExecutionMode mode, const string &device,
                                       TqexFusionPolicy fusion_policy) {
    if (plan.kind == NativePlanKind::CONSTANT_ROW || plan.kind == NativePlanKind::EMPTY_RESULT) {
        return true;
    }
    if (plan.kind == NativePlanKind::STAGE_GRAPH ||
        plan.kind == NativePlanKind::JOIN_UNGROUPED_AGGREGATE ||
        plan.kind == NativePlanKind::PERSISTENT_JOIN_UNGROUPED_DECIMAL_AGGREGATE) {
        return false;
    }
    if (!plan.joined_expression_instructions.empty()) {
        return false;
    }
    if (mode == TqexExecutionMode::TQEX_GPU && !plan.supports_gpu) {
        return false;
    }
    if (mode == TqexExecutionMode::TQEX_HYBRID && !plan.supports_hybrid) {
        return false;
    }
    if (plan.cuda_graph_policy == TqexFusionPolicy::REQUIRED ||
        plan.grouped_update_many_policy == TqexFusionPolicy::REQUIRED ||
        fusion_policy == TqexFusionPolicy::REQUIRED) {
        return false;
    }
    if (!plan.scan || !plan.scan->bind_data || plan.scan->function.name != "seq_scan") {
        return false;
    }
    auto &tbl = plan.scan->bind_data->Cast<TableScanBindData>().table;
    if (!tbl.IsDuckTable() ||
        !IsTableCleanForGpuResidentCache(context, tbl.Cast<DuckTableEntry>())) {
        return false;
    }
    // Check storage-only MIN/MAX fast path (never needs LibTorch).
    if (plan.kind == NativePlanKind::UNGROUPED_AGGREGATE_SCAN && !plan.aggregates.empty() &&
        plan.filter_clauses.empty() && plan.string_filters.empty() &&
        plan.string_transforms.empty() && !plan.string_case) {
        bool all_fixed_minmax = true;
        for (size_t i = 0; i < plan.aggregates.size(); ++i) {
            const auto k = plan.aggregates[i].backend_spec.kind;
            const auto tid = plan.aggregates[i].input_type.id();
            if ((k != TQEX_AGGREGATE_KIND_MIN && k != TQEX_AGGREGATE_KIND_MAX) ||
                plan.aggregates[i].string_distinct || plan.aggregates[i].decimal_product_sum ||
                tid == LogicalTypeId::VARCHAR || tid == LogicalTypeId::DECIMAL ||
                tid == LogicalTypeId::DOUBLE || tid == LogicalTypeId::FLOAT) {
                all_fixed_minmax = false;
                break;
            }
        }
        if (all_fixed_minmax) {
            return true;
        }
    }
    // Probe with forbid_libtorch_on_gpu=true on a scratch mode check: for GPU/AUTO,
    // PrepareTqexPlan only opens libtqex_rocm_fast.so (never libtqex_libtorch.so).
    const string norm_dev = NormalizeTqexDevice(device);
    if (norm_dev == "cpu") {
        return false;
    }
    // TQEX_HYBRID queries with expressions/decimals/joins should route to zero-LibTorch
    // TcrFragmentExecutor; single-table read-only fixed/string fast scans can still use
    // libtqex_rocm_fast.so when mode is TQEX_GPU or AUTO.
    if (mode != TqexExecutionMode::TQEX_GPU && mode != TqexExecutionMode::AUTO) {
        return false;
    }
    NativePlan &mut_plan = const_cast<NativePlan &>(plan);
    TqexSupportDecision probe =
        PrepareTqexPlan(mut_plan, mode, device, fusion_policy, /*forbid_libtorch_on_gpu=*/true);
    return probe.supported;
}

} // namespace tqex
} // namespace duckdb
