// SPDX-License-Identifier: Apache-2.0
// Grouped unordered-limit, grouped full-order, and grouped aggregate scan lowering.
#include "planner/native_plan_internal.hpp"

namespace duckdb {
namespace tqex {
namespace native_plan_detail {

namespace {

bool TryMapGroupedDirectProjection(
    const LogicalProjection &projection, const LogicalOperator &child,
    vector<idx_t> &sources, string &error) {
    const auto child_bindings =
        const_cast<LogicalOperator &>(child).GetColumnBindings();
    if (projection.expressions.empty()) {
        error = "native grouped output projection is empty";
        return false;
    }
    sources.clear();
    sources.reserve(projection.expressions.size());
    for (idx_t index = 0; index < projection.expressions.size(); ++index) {
        const auto *expression =
            StripInternalGroupedKeyWrappers(projection.expressions[index].get());
        if (!expression || expression->GetExpressionClass() !=
                               ExpressionClass::BOUND_COLUMN_REF) {
            error = "native grouped output projection must contain only direct grouped references";
            return false;
        }
        auto &reference = expression->Cast<BoundColumnRefExpression>();
        if (reference.depth != 0) {
            error = "native grouped output projection contains a correlated reference";
            return false;
        }
        optional_idx source;
        for (idx_t child_index = 0; child_index < child_bindings.size();
             ++child_index) {
            if (reference.binding == child_bindings[child_index]) {
                source = child_index;
                break;
            }
        }
        if (!source.IsValid()) {
            error = "native grouped output projection references a column outside its child";
            return false;
        }
        sources.push_back(source.GetIndex());
    }
    return true;
}

bool PeelDirectGroupedProjectionChain(const LogicalOperator *&source,
                                      string &error) {
    while (source->type == LogicalOperatorType::LOGICAL_PROJECTION &&
           source->children.size() == 1) {
        const auto &projection = source->Cast<LogicalProjection>();
        const auto child_bindings =
            const_cast<LogicalOperator &>(*source->children[0]).GetColumnBindings();
        for (idx_t index = 0; index < projection.expressions.size(); ++index) {
            const auto *expression = StripInternalGroupedKeyWrappers(
                projection.expressions[index].get());
            if (!expression || expression->GetExpressionClass() !=
                                   ExpressionClass::BOUND_COLUMN_REF) {
                error = "projection contains a non-direct grouped column expression";
                return false;
            }
            const auto &reference = expression->Cast<BoundColumnRefExpression>();
            if (reference.depth != 0) {
                error = "projection contains a correlated column reference";
                return false;
            }
            bool found = false;
            for (idx_t child_index = 0; child_index < child_bindings.size();
                 ++child_index) {
                if (reference.binding == child_bindings[child_index]) {
                    found = true;
                    break;
                }
            }
            if (!found) {
                error = "projection references a binding outside its child";
                return false;
            }
        }
        source = source->children[0].get();
    }
    return true;
}

} // namespace

NativePlanCandidate LowerGroupedUnorderedLimitScan(const LogicalOperator &root) {
    const LogicalProjection *top_projection = nullptr;
    const LogicalLimit *limit_op = nullptr;
    vector<idx_t> output_sources;
    vector<LogicalType> output_types;
    string error;

    if (root.type == LogicalOperatorType::LOGICAL_PROJECTION) {
        if (root.children.size() != 1 ||
            root.children[0]->type != LogicalOperatorType::LOGICAL_LIMIT ||
            root.children[0]->children.size() != 1) {
            return Unsupported(
                root,
                "native grouped unordered LIMIT requires LIMIT or PROJECTION over LIMIT");
        }
        top_projection = &root.Cast<LogicalProjection>();
        limit_op = &root.children[0]->Cast<LogicalLimit>();
        if (!TryMapGroupedDirectProjection(
                *top_projection, *limit_op, output_sources, error)) {
            return UnsupportedExpression(
                *top_projection, error, "PROJECTION/expression[0]");
        }
        output_types.reserve(top_projection->expressions.size());
        for (idx_t index = 0; index < top_projection->expressions.size(); ++index) {
            output_types.push_back(top_projection->expressions[index]->return_type);
        }
    } else if (root.type == LogicalOperatorType::LOGICAL_LIMIT) {
        if (root.children.size() != 1) {
            return Unsupported(
                root,
                "native grouped unordered LIMIT requires a unary LIMIT");
        }
        limit_op = &root.Cast<LogicalLimit>();
        const auto limit_bindings =
            const_cast<LogicalOperator &>(root).GetColumnBindings();
        if (limit_bindings.empty() || root.types.size() != limit_bindings.size()) {
            return UnsupportedExpression(
                root,
                "native grouped unordered LIMIT output bindings or types are inconsistent",
                "LIMIT");
        }
        output_sources.reserve(limit_bindings.size());
        for (idx_t index = 0; index < limit_bindings.size(); ++index) {
            output_sources.push_back(index);
        }
        output_types = root.types;
    } else {
        return Unsupported(
            root,
            "native grouped unordered LIMIT requires LIMIT or PROJECTION over LIMIT");
    }

    // Peel only unary PROJECTION nodes between LIMIT and AGGREGATE/DISTINCT.
    // Any ORDER BY, TOP_N, or HAVING FILTER stops the peel and fails closed,
    // strictly preventing grouped_unordered_limit from being set under ORDER BY or HAVING.
    const LogicalOperator *group_op = limit_op->children[0].get();
    while (group_op->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        if (group_op->children.size() != 1) {
            return Unsupported(
                *group_op,
                "native grouped unordered LIMIT requires unary internal projections");
        }
        vector<idx_t> next_sources;
        auto &inner_projection = group_op->Cast<LogicalProjection>();
        if (!TryMapGroupedDirectProjection(
                inner_projection, *group_op->children[0], next_sources, error)) {
            return UnsupportedExpression(
                inner_projection, error,
                "LIMIT/PROJECTION/expression[0]");
        }
        vector<idx_t> composed;
        composed.reserve(output_sources.size());
        for (idx_t idx = 0; idx < output_sources.size(); ++idx) {
            const idx_t source = output_sources[idx];
            if (source >= next_sources.size()) {
                return UnsupportedExpression(
                    inner_projection,
                    "native grouped unordered LIMIT projection composition is out of range",
                    "LIMIT/PROJECTION");
            }
            composed.push_back(next_sources[source]);
        }
        output_sources = std::move(composed);
        group_op = group_op->children[0].get();
    }

    const bool is_distinct =
        (group_op->type == LogicalOperatorType::LOGICAL_DISTINCT);
    const bool is_aggregate =
        (group_op->type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY);
    if ((!is_distinct && !is_aggregate) || group_op->children.size() != 1) {
        return Unsupported(
            *group_op,
            "native grouped unordered LIMIT requires a direct grouped aggregate or DISTINCT over one scan");
    }

    int64_t limit_value = -1;
    int64_t offset_value = 0;
    if (!TryExtractConstantLimit(limit_op->limit_val, limit_value, error, "LIMIT")) {
        return UnsupportedExpression(*limit_op, error, "LIMIT");
    }
    if (limit_op->offset_val.Type() != LimitNodeType::UNSET &&
        !TryExtractConstantLimit(limit_op->offset_val, offset_value, error, "OFFSET")) {
        return UnsupportedExpression(*limit_op, error, "LIMIT");
    }
    if (limit_value < 0 || offset_value < 0 ||
        limit_value > NATIVE_GROUPED_COMPOSITE_OUTPUT_MAX_ROWS) {
        return UnsupportedExpression(
            *limit_op,
            "native grouped unordered LIMIT output window exceeds the 4096-row safety cap",
            "LIMIT");
    }
    if (offset_value > NATIVE_ORDERED_MAX_WINDOW ||
        limit_value > NATIVE_ORDERED_MAX_WINDOW - offset_value) {
        return UnsupportedExpression(
            *limit_op,
            "native grouped unordered LIMIT plus OFFSET exceeds the 100000-row safety cap",
            "LIMIT");
    }

    const LogicalOperator *group_child = group_op->children[0].get();
    const LogicalOperator *scan_source = group_child;
    if (!PeelDirectGroupedProjectionChain(scan_source, error)) {
        return UnsupportedExpression(
            *group_op, error,
            is_distinct ? "LIMIT/DISTINCT/PROJECTION" : "LIMIT/AGGREGATE/PROJECTION");
    }
    const LogicalFilter *residual_filter = nullptr;
    if (scan_source->type == LogicalOperatorType::LOGICAL_FILTER) {
        if (scan_source->children.size() != 1 ||
            scan_source->children[0]->type != LogicalOperatorType::LOGICAL_GET ||
            scan_source->expressions.empty()) {
            return Unsupported(
                *scan_source,
                "native grouped unordered LIMIT residual filter requires predicates over one base scan");
        }
        residual_filter = &scan_source->Cast<LogicalFilter>();
        scan_source = scan_source->children[0].get();
    }
    if (scan_source->type != LogicalOperatorType::LOGICAL_GET) {
        return Unsupported(
            *scan_source,
            "native grouped unordered LIMIT requires a base-table scan");
    }
    auto &get = scan_source->Cast<LogicalGet>();
    if (get.function.name != "seq_scan" || !get.function.function ||
        !get.bind_data || get.dynamic_filters ||
        get.extra_info.sample_options ||
        !get.extra_info.file_filters.empty()) {
        return Unsupported(
            get,
            "native grouped unordered LIMIT requires a base-table sequential scan without dynamic filters or sampling");
    }
    auto &scan_bind_data = get.bind_data->Cast<TableScanBindData>();
    if (!scan_bind_data.table.IsDuckTable()) {
        return Unsupported(
            get,
            "native grouped unordered LIMIT requires a DuckDB base table");
    }

    auto storage_filters = CopyNativeScanFilters(get);
    NativePlan grouped_filter_plan;
    int32_t filter_root = -1;
    vector<idx_t> storage_owned_filter_columns;
    for (const auto &entry : get.table_filters.filters) {
        const auto scan_index = FindScanColumn(get, entry.first);
        if (!scan_index.IsValid() || scan_index.GetIndex() >= NativeScanColumnCount(get)) {
            return UnsupportedExpression(
                get, "native grouped unordered LIMIT pushed filter is outside the scan",
                "LIMIT/GROUP/GET/table_filter");
        }
        const auto &type = NativeScanColumnType(get, scan_index.GetIndex());
        if (storage_filters->filters.count(scan_index.GetIndex()) &&
            StorageOwnsGroupedComparison(*entry.second, type)) {
            storage_owned_filter_columns.push_back(scan_index.GetIndex());
            continue;
        }
        if (type.id() == LogicalTypeId::VARCHAR) {
            if (!AppendNativeStringFilter(*entry.second, scan_index.GetIndex(),
                                          grouped_filter_plan, error)) {
                return UnsupportedExpression(
                    get, error, "LIMIT/GROUP/GET/string_filter");
            }
            continue;
        }
        const auto next = AppendNativeFilter(*entry.second, scan_index.GetIndex(),
                                             type, grouped_filter_plan, error);
        if (next == NATIVE_FILTER_IGNORED) {
            continue;
        }
        if (next == NATIVE_FILTER_ERROR ||
            !ConjoinNativeFilterRoot(grouped_filter_plan, next, filter_root, error)) {
            return UnsupportedExpression(
                get, error, "LIMIT/GROUP/GET/table_filter");
        }
    }
    if (residual_filter) {
        for (idx_t index = 0; index < residual_filter->expressions.size(); ++index) {
            const auto next = AppendNativeResidualFilter(
                *residual_filter->expressions[index], get, grouped_filter_plan, error);
            if (next == NATIVE_FILTER_ERROR ||
                !ConjoinNativeFilterRoot(grouped_filter_plan, next, filter_root, error)) {
                return UnsupportedExpression(
                    *residual_filter, error,
                    "LIMIT/GROUP/FILTER/expression[" +
                        std::to_string(index) + "]");
            }
        }
    }
    if (grouped_filter_plan.filter_clauses.size() > NATIVE_GROUPED_FILTER_MAX_CLAUSES) {
        return UnsupportedExpression(
            get, "native grouped residual filter exceeds the 64-clause safety cap",
            "LIMIT/GROUP/GET/table_filter");
    }
    grouped_filter_plan.filter_root_index = filter_root;

    vector<NativeGroupedKeySpec> grouped_keys;
    vector<bool> required_scan_columns(NativeScanColumnCount(get), false);
    idx_t required_scan_column_count = 0;
    bool is_aggregate_free = false;
    const BoundAggregateExpression *count_star_aggregate = nullptr;

    if (is_distinct) {
        const auto &distinct_op = group_op->Cast<LogicalDistinct>();
        if (distinct_op.distinct_type != DistinctType::DISTINCT || distinct_op.order_by) {
            return UnsupportedExpression(
                distinct_op,
                "native grouped unordered LIMIT supports plain DISTINCT without ORDER BY",
                "LIMIT/DISTINCT");
        }
        const auto distinct_bindings =
            const_cast<LogicalDistinct &>(distinct_op).GetColumnBindings();
        if (distinct_bindings.empty() ||
            distinct_bindings.size() > TQEX_COMPOSITE_GROUP_KEY_MAX_COMPONENTS ||
            distinct_op.distinct_targets.size() != distinct_bindings.size()) {
            return UnsupportedExpression(
                distinct_op,
                "native grouped unordered LIMIT supports one to eight DISTINCT targets",
                "LIMIT/DISTINCT");
        }
        vector<const BoundColumnRefExpression *> binding_refs(distinct_bindings.size(), nullptr);
        for (idx_t target_index = 0; target_index < distinct_op.distinct_targets.size();
             ++target_index) {
            const Expression *target_expr = StripInternalGroupedKeyWrappers(
                distinct_op.distinct_targets[target_index].get());
            if (!target_expr ||
                target_expr->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
                return UnsupportedExpression(
                    distinct_op,
                    "native grouped unordered LIMIT DISTINCT target must be a direct column reference",
                    "DISTINCT/targets[" + std::to_string(target_index) + "]");
            }
            const auto &target_ref = target_expr->Cast<BoundColumnRefExpression>();
            if (target_ref.depth != 0) {
                return UnsupportedExpression(
                    distinct_op,
                    "native grouped unordered LIMIT DISTINCT target cannot be correlated",
                    "DISTINCT/targets[" + std::to_string(target_index) + "]");
            }
            optional_idx matched;
            for (idx_t b = 0; b < distinct_bindings.size(); ++b) {
                if (target_ref.binding == distinct_bindings[b]) {
                    matched = b;
                    break;
                }
            }
            if (!matched.IsValid() || binding_refs[matched.GetIndex()] != nullptr) {
                return UnsupportedExpression(
                    distinct_op,
                    "native grouped unordered LIMIT DISTINCT targets must cover output bindings one-to-one",
                    "DISTINCT/targets[" + std::to_string(target_index) + "]");
            }
            binding_refs[matched.GetIndex()] = &target_ref;
        }
        vector<idx_t> binding_to_key(distinct_bindings.size(), DConstants::INVALID_INDEX);
        grouped_keys.reserve(distinct_bindings.size());
        for (idx_t b = 0; b < distinct_bindings.size(); ++b) {
            idx_t scan_index = 0;
            if (!TryResolveGroupedScanBinding(
                    *group_child, *binding_refs[b], get, scan_index, error)) {
                return UnsupportedExpression(
                    distinct_op,
                    "native grouped unordered LIMIT DISTINCT key is outside the scan: " + error,
                    "DISTINCT/targets[" + std::to_string(b) + "]");
            }
            // Deduplicate repeated references to the same scan column (e.g. SELECT DISTINCT a, a).
            optional_idx existing_key;
            for (idx_t k = 0; k < grouped_keys.size(); ++k) {
                if (grouped_keys[k].runtime_source_index == scan_index) {
                    existing_key = k;
                    break;
                }
            }
            if (existing_key.IsValid()) {
                binding_to_key[b] = existing_key.GetIndex();
                continue;
            }
            NativeGroupedKeySpec key_spec;
            key_spec.runtime_source_index = scan_index;
            key_spec.logical_type = NativeScanColumnType(get, scan_index);
            if (key_spec.logical_type.id() == LogicalTypeId::VARCHAR) {
                string collation;
                if (!TryNormalizeBinaryVarcharCollation(key_spec.logical_type, collation)) {
                    return UnsupportedExpression(
                        distinct_op,
                        "native grouped unordered LIMIT VARCHAR key requires binary collation",
                        "DISTINCT/targets[" + std::to_string(b) + "]");
                }
            }
            if (!TryMapEncodedGroupKeyScalarType(
                    key_spec.logical_type, key_spec.encoder_scalar_type)) {
                return UnsupportedExpression(
                    distinct_op,
                    "native grouped unordered LIMIT DISTINCT key type is unsupported: " +
                        key_spec.logical_type.ToString(),
                    "DISTINCT/targets[" + std::to_string(b) + "]");
            }
            if (!required_scan_columns[scan_index]) {
                required_scan_columns[scan_index] = true;
                required_scan_column_count++;
            }
            binding_to_key[b] = grouped_keys.size();
            grouped_keys.push_back(std::move(key_spec));
        }
        for (idx_t i = 0; i < output_sources.size(); ++i) {
            if (output_sources[i] >= binding_to_key.size()) {
                return UnsupportedExpression(
                    root,
                    "native grouped unordered LIMIT output source is out of DISTINCT range",
                    "LIMIT/DISTINCT");
            }
            output_sources[i] = binding_to_key[output_sources[i]];
        }
        is_aggregate_free = true;
    } else {
        auto &aggregate_op = group_op->Cast<LogicalAggregate>();
        if (aggregate_op.groups.empty() ||
            aggregate_op.groups.size() > TQEX_COMPOSITE_GROUP_KEY_MAX_COMPONENTS ||
            aggregate_op.expressions.size() > 1) {
            return UnsupportedExpression(
                aggregate_op,
                "native grouped unordered LIMIT supports one to eight group keys and zero or one COUNT(*)",
                "LIMIT/AGGREGATE");
        }
        if (!TryValidateCanonicalGroupingSet(aggregate_op, error)) {
            return UnsupportedExpression(
                aggregate_op, error, "LIMIT/AGGREGATE");
        }
        is_aggregate_free = aggregate_op.expressions.empty();
        if (!is_aggregate_free) {
            if (output_sources.size() != aggregate_op.groups.size() + 1) {
                return UnsupportedExpression(
                    root,
                    "native grouped unordered LIMIT must output its keys and COUNT(*)",
                    "PROJECTION");
            }
            vector<bool> seen_source(aggregate_op.groups.size() + 1, false);
            for (idx_t i = 0; i < output_sources.size(); ++i) {
                if (output_sources[i] >= seen_source.size() || seen_source[output_sources[i]]) {
                    return UnsupportedExpression(
                        root,
                        "native grouped unordered LIMIT output projection must be a one-to-one permutation",
                        "PROJECTION");
                }
                seen_source[output_sources[i]] = true;
            }
            auto &aggregate_expression = *aggregate_op.expressions[0];
            if (aggregate_expression.GetExpressionClass() !=
                ExpressionClass::BOUND_AGGREGATE) {
                return UnsupportedExpression(
                    aggregate_op,
                    "native grouped unordered LIMIT aggregate is not bound",
                    "AGGREGATE/expression[0]");
            }
            auto &aggregate = aggregate_expression.Cast<BoundAggregateExpression>();
            if (!StringUtil::CIEquals(aggregate.function.name, "count_star") ||
                !aggregate.children.empty() || aggregate.IsDistinct() ||
                aggregate.filter || aggregate.order_bys) {
                return UnsupportedExpression(
                    aggregate_op,
                    "native grouped unordered LIMIT supports canonical COUNT(*) only",
                    "AGGREGATE/expression[0]");
            }
            count_star_aggregate = &aggregate;
        } else {
            for (idx_t i = 0; i < output_sources.size(); ++i) {
                if (output_sources[i] >= aggregate_op.groups.size()) {
                    return UnsupportedExpression(
                        root,
                        "native grouped unordered LIMIT aggregate-free output references outside group keys",
                        "PROJECTION");
                }
            }
        }

        grouped_keys.reserve(aggregate_op.groups.size());
        for (idx_t group_index = 0; group_index < aggregate_op.groups.size();
             ++group_index) {
            const Expression *group_expression = StripInternalGroupedKeyWrappers(
                aggregate_op.groups[group_index].get());
            if (!group_expression ||
                group_expression->GetExpressionClass() !=
                    ExpressionClass::BOUND_COLUMN_REF) {
                return UnsupportedExpression(
                    aggregate_op,
                    "native grouped unordered LIMIT keys must be direct grouped references",
                    "AGGREGATE/groups[" + std::to_string(group_index) + "]");
            }
            const auto &group_ref = group_expression->Cast<BoundColumnRefExpression>();
            idx_t scan_index = 0;
            if (!TryResolveGroupedScanBinding(
                    *group_child, group_ref, get, scan_index, error)) {
                return UnsupportedExpression(
                    aggregate_op,
                    "native grouped unordered LIMIT key is outside the scan: " + error,
                    "AGGREGATE/groups[" + std::to_string(group_index) + "]");
            }
            NativeGroupedKeySpec key_spec;
            key_spec.runtime_source_index = scan_index;
            key_spec.logical_type = NativeScanColumnType(get, scan_index);
            if (key_spec.logical_type.id() == LogicalTypeId::VARCHAR) {
                string collation;
                if (!TryNormalizeBinaryVarcharCollation(key_spec.logical_type, collation)) {
                    return UnsupportedExpression(
                        aggregate_op,
                        "native grouped unordered LIMIT VARCHAR key requires binary collation",
                        "AGGREGATE/groups[" + std::to_string(group_index) + "]");
                }
            }
            if (!TryMapEncodedGroupKeyScalarType(
                    key_spec.logical_type, key_spec.encoder_scalar_type)) {
                return UnsupportedExpression(
                    aggregate_op,
                    "native grouped unordered LIMIT key type is unsupported: " +
                        key_spec.logical_type.ToString(),
                    "AGGREGATE/groups[" + std::to_string(group_index) + "]");
            }
            if (!required_scan_columns[scan_index]) {
                required_scan_columns[scan_index] = true;
                required_scan_column_count++;
            }
            grouped_keys.push_back(std::move(key_spec));
        }
    }

    const auto require_filter_column = [&](idx_t source) {
        if (!required_scan_columns[source]) {
            required_scan_columns[source] = true;
            required_scan_column_count++;
        }
    };
    for (idx_t i = 0; i < storage_owned_filter_columns.size(); ++i) {
        require_filter_column(storage_owned_filter_columns[i]);
    }
    for (idx_t i = 0; i < grouped_filter_plan.filter_input_indices.size(); ++i) {
        require_filter_column(grouped_filter_plan.filter_input_indices[i]);
    }
    for (idx_t i = 0; i < grouped_filter_plan.string_filters.size(); ++i) {
        require_filter_column(grouped_filter_plan.string_filters[i].input_index);
    }
    if (required_scan_column_count != NativeScanColumnCount(get)) {
        return UnsupportedExpression(
            get,
            "native grouped unordered LIMIT scan exposes an unused column",
            "LIMIT/GROUP/GET");
    }

    vector<LogicalType> source_types;
    source_types.reserve(grouped_keys.size() + (is_aggregate_free ? 0u : 1u));
    for (idx_t k = 0; k < grouped_keys.size(); ++k) {
        source_types.push_back(grouped_keys[k].logical_type);
        if (grouped_keys[k].logical_type.id() == LogicalTypeId::VARCHAR) {
            grouped_keys[k].dictionary_kind = NativeGroupedKeySpec::DictionaryKind::DIRECT;
            grouped_keys[k].dictionary_source_index = grouped_keys[k].runtime_source_index;
        }
    }
    if (!is_aggregate_free) {
        source_types.push_back(count_star_aggregate->return_type);
    }
    if (output_types.size() != output_sources.size()) {
        return UnsupportedExpression(
            root,
            "native grouped unordered LIMIT output arity differs from sources",
            "LIMIT");
    }
    for (idx_t output_index = 0; output_index < output_sources.size();
         ++output_index) {
        if (output_sources[output_index] >= source_types.size() ||
            output_types[output_index] !=
                source_types[output_sources[output_index]]) {
            return UnsupportedExpression(
                root,
                "native grouped unordered LIMIT output type differs from its source",
                "LIMIT/output[" + std::to_string(output_index) + "]");
        }
    }

    auto native_plan = make_uniq<NativePlan>();
    native_plan->kind = NativePlanKind::GROUPED_AGGREGATE_SCAN;
    native_plan->types = std::move(output_types);
    native_plan->runtime_input_count = NativeScanColumnCount(get);
    native_plan->grouped_group_key_input_index =
        grouped_keys[0].runtime_source_index;
    native_plan->grouped_group_key_type = grouped_keys[0].logical_type;
    native_plan->grouped_group_key_scalar_type =
        TQEX_GROUPED_AGGREGATE_SCALAR_INT64;
    native_plan->grouped_group_key_encoder_scalar_type =
        grouped_keys[0].encoder_scalar_type;
    native_plan->grouped_keys = std::move(grouped_keys);
    native_plan->grouped_limit = limit_value;
    native_plan->grouped_offset = offset_value;
    native_plan->grouped_unordered_limit = true;
    native_plan->grouped_aggregate_free = is_aggregate_free;
    native_plan->requires_group_key_encoding = true;
    native_plan->grouped_output_sources = std::move(output_sources);
    native_plan->filter_clauses = std::move(grouped_filter_plan.filter_clauses);
    native_plan->filter_input_indices = std::move(grouped_filter_plan.filter_input_indices);
    native_plan->filter_input_scalar_types = std::move(grouped_filter_plan.filter_input_scalar_types);
    native_plan->filter_root_index = grouped_filter_plan.filter_root_index;
    native_plan->string_filters = std::move(grouped_filter_plan.string_filters);

    if (is_aggregate_free) {
        // Synthesize an unprojected internal COUNT(*) entry at grouped_aggregates[0]
        // (never referenced by grouped_output_sources) so no fallback path indexing
        // grouped_aggregates[0] can ever go out-of-bounds.
        NativeGroupedAggregateSpec synthetic_count;
        synthetic_count.backend_spec.kind = TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR;
        synthetic_count.backend_spec.input_index = -1;
        synthetic_count.backend_spec.scalar_type = TQEX_GROUPED_AGGREGATE_SCALAR_INT64;
        synthetic_count.input_type = LogicalType::INVALID;
        synthetic_count.result_type = LogicalType::BIGINT;
        synthetic_count.runtime_input_index = 0;
        synthetic_count.string_min = false;
        native_plan->grouped_aggregates.push_back(std::move(synthetic_count));
        native_plan->grouped_numeric_aggregate_output_indices.push_back(0);
    } else {
        NativeGroupedAggregateSpec grouped_spec;
        if (!TryLowerGroupedAggregateSpec(
                *count_star_aggregate, get, *group_child, *native_plan,
                grouped_spec, error) || grouped_spec.string_min ||
            grouped_spec.backend_spec.kind !=
                TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR) {
            return UnsupportedExpression(
                *group_op,
                error.empty()
                    ? "native grouped unordered LIMIT COUNT(*) lowering is invalid"
                    : error,
                "AGGREGATE/expression[0]");
        }
        native_plan->grouped_aggregates.push_back(std::move(grouped_spec));
        native_plan->grouped_numeric_aggregate_output_indices.push_back(0);
    }

    const auto total_rows = NumericCast<int64_t>(
        TqexGetTableTotalRows(scan_bind_data.table));
    const auto grouped_max_groups = NativeGroupedMaxGroups();
    if (total_rows > grouped_max_groups) {
        return UnsupportedExpression(
            *group_op,
            "native grouped unordered LIMIT exceeds the " +
                std::to_string(grouped_max_groups) + "-group safety capacity",
            is_distinct ? "DISTINCT/targets" : "AGGREGATE/groups");
    }
    // CreateGroupedBounded allocates only its small initial capacity. Keep the
    // query-level ceiling available for transaction-local rows without
    // preallocating the full group capacity.
    native_plan->grouped_group_count = NativeGroupedMaxGroups();

    auto scan = make_uniq<NativeScanSpec>();
    scan->function = get.function;
    scan->bind_data = get.bind_data->Copy();
    scan->output_types = NativeScanOutputTypes(get);
    scan->column_ids = get.GetColumnIds();
    scan->projection_ids.clear();
    scan->table_filters = std::move(storage_filters);
    native_plan->scan = std::move(scan);
    native_plan->supports_gpu = true;
    native_plan->supports_hybrid = true;

    for (idx_t k = 0; k < native_plan->grouped_keys.size(); ++k) {
        const auto &key = native_plan->grouped_keys[k];
        if (key.logical_type.id() == LogicalTypeId::VARCHAR) {
            (void)AddPrimaryScanVarcharDictionaryRequest(
                *native_plan, get, key.runtime_source_index);
        }
    }
    AddPrimaryScanVarcharDictionaryRequestsForStringFilters(*native_plan, get);

    NativePlanCandidate result;
    result.plan = std::move(native_plan);
    result.decision = TqexSupportDecision(
        true, TqexSupportCode::SUPPORTED,
        is_aggregate_free
            ? "aggregate-free grouped unordered LIMIT lowered for native execution"
            : "grouped unordered LIMIT uses complete native grouped counts",
        is_distinct ? "LIMIT/DISTINCT/GET" : "PROJECTION/LIMIT/AGGREGATE/GET");
    return result;
}

namespace {

struct GroupedFullOrderScanShape {
    const LogicalOrder *order = nullptr;
    const LogicalProjection *outer_projection = nullptr;
    const LogicalProjection *output_projection = nullptr;
    const LogicalAggregate *aggregate = nullptr;
    const LogicalProjection *input_projection = nullptr;
    const LogicalFilter *residual_filter = nullptr;
    const LogicalGet *get = nullptr;
    vector<idx_t> output_sources;
};

bool IsGroupedFullOrderCandidate(const LogicalOperator &root) {
    const LogicalOperator *current = &root;
    if (current->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        if (current->children.size() != 1) {
            return false;
        }
        current = current->children[0].get();
    }
    if (current->type != LogicalOperatorType::LOGICAL_ORDER_BY ||
        current->children.size() != 1) {
        return false;
    }
    current = current->children[0].get();
    while (current->type == LogicalOperatorType::LOGICAL_PROJECTION &&
           current->children.size() == 1) {
        current = current->children[0].get();
    }
    if (current->type !=
            LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY ||
        current->children.size() != 1) {
        return false;
    }
    auto &aggregate = current->Cast<LogicalAggregate>();
    return aggregate.groups.size() > 1;
}

bool TryParseGroupedFullOrderScanShape(const LogicalOperator &root,
                                       GroupedFullOrderScanShape &shape,
                                       string &error) {
    const LogicalOperator *current = &root;
    if (current->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        if (current->children.size() != 1) {
            error = "native full ordered grouped outer projection must be unary";
            return false;
        }
        auto &outer_projection = current->Cast<LogicalProjection>();
        shape.outer_projection = &outer_projection;
        if (!TryMapGroupedProjectionPermutation(
                outer_projection, *current->children[0],
                shape.output_sources, error)) {
            return false;
        }
        current = current->children[0].get();
    }
    if (current->type != LogicalOperatorType::LOGICAL_ORDER_BY ||
        current->children.size() != 1) {
        error = "native full ordered grouped scan requires a unary ORDER BY root";
        return false;
    }
    auto &order = current->Cast<LogicalOrder>();
    if (order.orders.empty() || order.orders.size() > 8) {
        error = "native full ordered grouped scan requires one to eight ORDER BY keys";
        return false;
    }
    shape.order = &order;

    current = current->children[0].get();
    while (current->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        if (current->children.size() != 1) {
            error = "native full ordered grouped output projection must be unary";
            return false;
        }
        auto &projection = current->Cast<LogicalProjection>();
        if (!shape.output_projection) {
            shape.output_projection = &projection;
        }
        vector<idx_t> next_sources;
        if (!TryMapGroupedProjectionPermutation(
                projection, *current->children[0], next_sources, error)) {
            return false;
        }
        if (shape.output_sources.empty()) {
            shape.output_sources = std::move(next_sources);
        } else {
            vector<idx_t> composed;
            composed.reserve(shape.output_sources.size());
            for (auto source : shape.output_sources) {
                if (source >= next_sources.size()) {
                    error = "native full ordered grouped projection composition is out of range";
                    return false;
                }
                composed.push_back(next_sources[source]);
            }
            shape.output_sources = std::move(composed);
        }
        current = current->children[0].get();
    }
    if (current->type !=
            LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY ||
        current->children.size() != 1) {
        error = "native full ordered grouped scan requires a grouped aggregate child";
        return false;
    }
    shape.aggregate = &current->Cast<LogicalAggregate>();
    if (shape.aggregate->groups.size() < 2 ||
        shape.aggregate->groups.size() > 8 ||
        shape.aggregate->expressions.empty()) {
        error = "native full ordered grouped scan requires two to eight keys and at least one aggregate";
        return false;
    }
    if (!TryValidateCanonicalGroupingSet(*shape.aggregate, error)) {
        return false;
    }
    const auto grouped_arity = shape.aggregate->groups.size() +
                               shape.aggregate->expressions.size();
    if (shape.output_sources.empty()) {
        shape.output_sources.reserve(grouped_arity);
        for (idx_t source = 0; source < grouped_arity; ++source) {
            shape.output_sources.push_back(source);
        }
    } else if (shape.output_sources.size() != grouped_arity) {
        error = "native full ordered grouped output arity differs from the aggregate";
        return false;
    }

    current = current->children[0].get();
    while (current->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        if (current->children.size() != 1) {
            error = "native full ordered grouped input projection must be unary";
            return false;
        }
        if (!shape.input_projection) {
            shape.input_projection = &current->Cast<LogicalProjection>();
        }
        current = current->children[0].get();
    }
    if (current->type == LogicalOperatorType::LOGICAL_FILTER) {
        if (current->children.size() != 1 ||
            current->children[0]->type !=
                LogicalOperatorType::LOGICAL_GET) {
            error = "native full ordered grouped residual filter must be unary over a base scan";
            return false;
        }
        shape.residual_filter = &current->Cast<LogicalFilter>();
        current = current->children[0].get();
    }
    if (current->type != LogicalOperatorType::LOGICAL_GET) {
        error = "native full ordered grouped scan requires a base-table scan";
        return false;
    }
    shape.get = &current->Cast<LogicalGet>();
    return true;
}

NativePlanCandidate LowerGroupedFullOrderScan(const LogicalOperator &root) {
    NativePlanCandidate result;
    GroupedFullOrderScanShape shape;
    string error;
    if (!TryParseGroupedFullOrderScanShape(root, shape, error)) {
        return Unsupported(root, error);
    }
    auto &order = *shape.order;
    auto &aggregate_op = *shape.aggregate;
    auto &get = *shape.get;
    if (get.function.name != "seq_scan" || !get.function.function ||
        !get.bind_data || get.dynamic_filters ||
        get.extra_info.sample_options ||
        !get.extra_info.file_filters.empty()) {
        return Unsupported(
            get,
            "native full ordered grouped scan requires a base-table sequential scan without sampling");
    }

    auto native_plan = make_uniq<NativePlan>();
    native_plan->kind = NativePlanKind::GROUPED_AGGREGATE_SCAN;
    native_plan->runtime_input_count = NativeScanColumnCount(get);
    auto scan = make_uniq<NativeScanSpec>();
    scan->function = get.function;
    scan->bind_data = get.bind_data->Copy();
    scan->output_types = NativeScanOutputTypes(get);
    scan->column_ids = get.GetColumnIds();
    scan->projection_ids.clear();
    scan->table_filters = CopyNativeScanFilters(get);
    native_plan->scan = std::move(scan);

    native_plan->grouped_keys.reserve(aggregate_op.groups.size());
    for (idx_t group_index = 0; group_index < aggregate_op.groups.size();
         ++group_index) {
        const auto *group_expression = StripInternalGroupedKeyWrappers(
            aggregate_op.groups[group_index].get());
        if (!group_expression ||
            group_expression->GetExpressionClass() !=
                ExpressionClass::BOUND_COLUMN_REF) {
            return UnsupportedExpression(
                aggregate_op,
                "native full ordered grouped key must be a direct column reference",
                "AGGREGATE/groups[" + std::to_string(group_index) + "]");
        }
        auto &reference =
            group_expression->Cast<BoundColumnRefExpression>();
        idx_t scan_index = 0;
        if (!TryResolveGroupedScanBinding(
                *aggregate_op.children[0], reference, get, scan_index,
                error)) {
            return UnsupportedExpression(
                aggregate_op,
                "native full ordered grouped key is outside the scan: " + error,
                "AGGREGATE/groups[" + std::to_string(group_index) + "]");
        }
        NativeGroupedKeySpec key;
        key.runtime_source_index = scan_index;
        key.logical_type = NativeScanColumnType(get, scan_index);
        if (!TryMapEncodedGroupKeyScalarType(key.logical_type,
                                             key.encoder_scalar_type)) {
            return UnsupportedExpression(
                aggregate_op,
                "native full ordered grouped key type is not implemented: " +
                    key.logical_type.ToString(),
                "AGGREGATE/groups[" + std::to_string(group_index) + "]");
        }
        native_plan->grouped_keys.push_back(std::move(key));
    }
    const auto key_count = native_plan->grouped_keys.size();
    native_plan->grouped_group_key_input_index =
        native_plan->grouped_keys[0].runtime_source_index;
    native_plan->grouped_group_key_type =
        native_plan->grouped_keys[0].logical_type;
    native_plan->grouped_group_key_scalar_type =
        TQEX_GROUPED_AGGREGATE_SCALAR_INT64;
    native_plan->grouped_group_key_encoder_scalar_type =
        native_plan->grouped_keys[0].encoder_scalar_type;

    const auto order_table_index = shape.output_projection
                                       ? shape.output_projection->table_index
                                       : aggregate_op.aggregate_index;
    for (idx_t order_index = 0; order_index < order.orders.size();
         ++order_index) {
        const auto &order_spec = order.orders[order_index];
        if (order_spec.type != OrderType::ASCENDING &&
            order_spec.type != OrderType::DESCENDING) {
            return UnsupportedExpression(
                order,
                "native full ordered grouped ordering must be directional",
                "ORDER_BY/ordering[" + std::to_string(order_index) + "]");
        }
        const auto *order_expression = StripInternalGroupedKeyWrappers(
            order_spec.expression.get());
        if (!order_expression ||
            order_expression->GetExpressionClass() !=
                ExpressionClass::BOUND_COLUMN_REF) {
            return UnsupportedExpression(
                order,
                "native full ordered grouped ordering must reference an output column",
                "ORDER_BY/ordering[" + std::to_string(order_index) + "]");
        }
        auto &reference =
            order_expression->Cast<BoundColumnRefExpression>();
        if (reference.depth != 0 ||
            reference.binding.table_index != order_table_index ||
            reference.binding.column_index >= shape.output_sources.size()) {
            return UnsupportedExpression(
                order,
                "native full ordered grouped ordering is outside the output projection",
                "ORDER_BY/ordering[" + std::to_string(order_index) + "]");
        }
        const auto source =
            shape.output_sources[reference.binding.column_index];
        if (source >= key_count) {
            return UnsupportedExpression(
                order,
                "native full ordered grouped ordering currently supports group-key components only",
                "ORDER_BY/ordering[" + std::to_string(order_index) + "]");
        }
        native_plan->grouped_order_sources.push_back(source);
        native_plan->grouped_order_descending.push_back(
            order_spec.type == OrderType::DESCENDING ? 1 : 0);
        native_plan->grouped_order_nulls_first.push_back(
            order_spec.null_order == OrderByNullType::NULLS_FIRST ? 1 : 0);
    }

    int32_t filter_root = -1;
    for (auto &entry : get.table_filters.filters) {
        auto scan_index = FindScanColumn(get, entry.first);
        if (!scan_index.IsValid() ||
            scan_index.GetIndex() >= NativeScanColumnCount(get)) {
            return UnsupportedExpression(
                get,
                "native full ordered grouped filter column cannot be mapped to the scan",
                "ORDER_BY/PROJECTION/AGGREGATE/PROJECTION/GET/table_filter");
        }
        if (NativeScanOwnsIntegerComparison(*native_plan->scan,
                                            scan_index.GetIndex(), *entry.second)) {
            continue;
        }
        string filter_error;
        const auto &column_type =
            NativeScanColumnType(get, scan_index.GetIndex());
        if (column_type.id() == LogicalTypeId::VARCHAR) {
            if (!AppendNativeStringFilter(*entry.second,
                                          scan_index.GetIndex(),
                                          *native_plan, filter_error)) {
                return UnsupportedExpression(
                    get, filter_error,
                    "ORDER_BY/PROJECTION/AGGREGATE/PROJECTION/GET/string_filter");
            }
            continue;
        }
        const auto next = AppendNativeFilter(
            *entry.second, scan_index.GetIndex(), column_type,
            *native_plan, filter_error);
        if (next == NATIVE_FILTER_ERROR) {
            return UnsupportedExpression(
                get, filter_error,
                "ORDER_BY/PROJECTION/AGGREGATE/PROJECTION/GET/table_filter");
        }
        if (next == NATIVE_FILTER_IGNORED) {
            continue;
        }
        if (!ConjoinNativeFilterRoot(*native_plan, next, filter_root,
                                     filter_error)) {
            return UnsupportedExpression(
                get, filter_error,
                "ORDER_BY/PROJECTION/AGGREGATE/PROJECTION/GET/table_filter");
        }
    }
    if (shape.residual_filter) {
        for (idx_t expression_index = 0;
             expression_index < shape.residual_filter->expressions.size();
             ++expression_index) {
            string filter_error;
            const auto next = AppendNativeResidualFilter(
                *shape.residual_filter->expressions[expression_index], get,
                *native_plan, filter_error);
            if (next == NATIVE_FILTER_ERROR ||
                !ConjoinNativeFilterRoot(*native_plan, next, filter_root,
                                         filter_error)) {
                return UnsupportedExpression(
                    *shape.residual_filter, filter_error,
                    "ORDER_BY/PROJECTION/AGGREGATE/PROJECTION/FILTER/expression[" +
                        std::to_string(expression_index) + "]");
            }
        }
    }
    native_plan->filter_root_index = filter_root;
    AddPrimaryScanVarcharDictionaryRequestsForStringFilters(
        *native_plan, get);

    native_plan->expression_cse_enabled = true;
    native_plan->grouped_aggregates.reserve(aggregate_op.expressions.size());
    for (idx_t aggregate_index = 0;
         aggregate_index < aggregate_op.expressions.size();
         ++aggregate_index) {
        auto &expression = *aggregate_op.expressions[aggregate_index];
        if (expression.GetExpressionClass() !=
            ExpressionClass::BOUND_AGGREGATE) {
            return UnsupportedExpression(
                aggregate_op,
                "native full ordered grouped aggregate is not bound",
                "AGGREGATE/expression[" +
                    std::to_string(aggregate_index) + "]");
        }
        NativeGroupedAggregateSpec grouped_spec;
        if (!TryLowerGroupedAggregateSpec(
                expression.Cast<BoundAggregateExpression>(), get,
                *aggregate_op.children[0], *native_plan, grouped_spec,
                error)) {
            return UnsupportedExpression(
                aggregate_op, error,
                "AGGREGATE/expression[" +
                    std::to_string(aggregate_index) + "]");
        }
        if (grouped_spec.string_min) {
            return UnsupportedExpression(
                aggregate_op,
                "native full ordered grouped output does not support VARCHAR aggregates",
                "AGGREGATE/expression[" +
                    std::to_string(aggregate_index) + "]");
        }
        native_plan->grouped_numeric_aggregate_output_indices.push_back(
            aggregate_index);
        native_plan->grouped_aggregates.push_back(
            std::move(grouped_spec));
    }

    native_plan->types.clear();
    native_plan->types.reserve(shape.output_sources.size());
    for (idx_t output_index = 0;
         output_index < shape.output_sources.size();
         ++output_index) {
        const auto source = shape.output_sources[output_index];
        LogicalType source_type;
        const auto aggregate_source_offset =
            GroupedPlanAggregateSourceOffset(*native_plan);
        if (source < key_count) {
            source_type = native_plan->grouped_keys[source].logical_type;
        } else if (source <
                   key_count +
                       native_plan->grouped_affine_outputs.size()) {
            source_type =
                native_plan
                    ->grouped_affine_outputs[source - key_count]
                    .result_type;
        } else if (source < aggregate_source_offset) {
            source_type = native_plan
                              ->grouped_literal_outputs[
                                  source - key_count -
                                  native_plan->grouped_affine_outputs.size()]
                              .value.type();
        } else {
            const auto aggregate_index = source - aggregate_source_offset;
            if (aggregate_index >= native_plan->grouped_aggregates.size()) {
                return UnsupportedExpression(
                    root,
                    "native full ordered grouped output source is out of range");
            }
            source_type =
                native_plan->grouped_aggregates[aggregate_index].result_type;
        }
        native_plan->types.push_back(std::move(source_type));
    }

    native_plan->grouped_output_sources = shape.output_sources;
    native_plan->grouped_group_count =
        NATIVE_GROUPED_COMPOSITE_OUTPUT_MAX_ROWS;
    native_plan->grouped_limit = -1;
    native_plan->grouped_offset = 0;
    native_plan->grouped_ordered_full = true;
    native_plan->requires_group_key_encoding = true;
    native_plan->supports_gpu = true;
    native_plan->supports_hybrid = true;

    result.plan = std::move(native_plan);
    result.decision = TqexSupportDecision(
        true, TqexSupportCode::SUPPORTED,
        "complete full ordered grouped scan lowered for native ATen execution" +
            NativeExpressionCseSummary(*result.plan),
        shape.input_projection
            ? "ORDER_BY/PROJECTION/AGGREGATE/PROJECTION/GET"
            : "ORDER_BY/PROJECTION/AGGREGATE/GET");
    return result;
}

} // namespace

NativePlanCandidate LowerGroupedAggregateScan(const LogicalOperator &root) {
    if (root.type == LogicalOperatorType::LOGICAL_TOP_N) {
        return LowerGroupedTopNScan(root);
    }
    if (IsStageNestedCountLeftCandidate(root)) {
        return LowerStageNestedCountLeftScan(root);
    }
    if (IsStageCorrelatedSemiCandidate(root)) {
        return LowerStageCorrelatedSemiScan(root);
    }
    if (IsStageGroupedJoinCandidate(root)) {
        return LowerStageGroupedJoinScan(root);
    }
    if (IsStageMultiJoinRevenueCandidate(root)) {
        return LowerStageMultiJoinRevenue(root);
    }
    if (IsGroupedFullOrderCandidate(root)) {
        return LowerGroupedFullOrderScan(root);
    }
    NativePlanCandidate result;
    const LogicalOperator *current = &root;
    const LogicalProjection *outer_projection = nullptr;
    if (current->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        if (current->children.size() != 1) {
            return Unsupported(*current, "native grouped aggregate scan requires a unary projection root");
        }
        outer_projection = &current->Cast<LogicalProjection>();
        current = current->children[0].get();
    }

    if (current->type != LogicalOperatorType::LOGICAL_ORDER_BY || current->children.size() != 1) {
        return Unsupported(*current, "native grouped aggregate scan requires an ORDER BY root or child");
    }
    if (outer_projection &&
        !ProjectionMatchesChildBindings(*outer_projection, *current, result.decision.message)) {
        return UnsupportedExpression(root, result.decision.message, "PROJECTION/expression[0]");
    }

    auto &order = current->Cast<LogicalOrder>();
    if (order.orders.size() != 1) {
        return GroupedNotWired("native grouped aggregate scan currently supports one ORDER BY key");
    }
    auto &order_spec = order.orders[0];
    if (order_spec.type != OrderType::DESCENDING && order_spec.type != OrderType::ASCENDING) {
        return UnsupportedExpression(order, "native grouped aggregate scan requires a directional ORDER BY",
                                     "ORDER_BY/ordering[0]");
    }
    const auto *order_expression = StripInternalIntegralWrappers(order_spec.expression.get());
    if (!order_expression || order_expression->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
        return UnsupportedExpression(order, "native grouped aggregate ORDER BY key must be a column reference",
                                     "ORDER_BY/ordering[0]");
    }

    const LogicalProjection *order_projection = nullptr;
    const LogicalProjection *aggregate_projection = nullptr;
    const auto *aggregate_source = order.children[0].get();
    if (!PeelIdentityProjectionChain(aggregate_source, order_projection, aggregate_projection,
                                     result.decision.message)) {
        return UnsupportedExpression(order, result.decision.message, "ORDER_BY/PROJECTION/expression[0]");
    }
    if (aggregate_source->type != LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY ||
        aggregate_source->children.size() != 1) {
        return Unsupported(*aggregate_source,
                           "native grouped aggregate scan requires a grouped aggregate child");
    }

    auto &aggregate_op = aggregate_source->Cast<LogicalAggregate>();
    if (aggregate_op.groups.size() != 1 || aggregate_op.expressions.size() != 1) {
        return GroupedNotWired("native grouped aggregate scan currently supports one group key and one aggregate");
    }
    if (!TryValidateCanonicalGroupingSet(aggregate_op,
                                         result.decision.message)) {
        return UnsupportedExpression(aggregate_op, result.decision.message,
                                     "AGGREGATE");
    }
    if (aggregate_op.groups[0]->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
        return UnsupportedExpression(aggregate_op,
                                     "native grouped aggregate group key must be a column reference",
                                     "AGGREGATE/groups[0]");
    }
    auto &group_ref = aggregate_op.groups[0]->Cast<BoundColumnRefExpression>();
    if (group_ref.depth != 0) {
        return GroupedNotWired("native grouped aggregate group key is outside the native scan");
    }

    auto &aggregate_expr = *aggregate_op.expressions[0];
    if (aggregate_expr.GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
        return UnsupportedExpression(aggregate_op,
                                     "native grouped aggregate expression is not bound",
                                     "AGGREGATE/expression[0]");
    }
    auto &aggregate = aggregate_expr.Cast<BoundAggregateExpression>();
    if (!StringUtil::CIEquals(aggregate.function.name, "count_star") || !aggregate.children.empty() ||
        aggregate.filter || aggregate.order_bys) {
        return GroupedNotWired("native grouped aggregate scan currently supports COUNT(*) only");
    }

    const auto *get_source = aggregate_op.children[0].get();
    const LogicalProjection *scan_first_projection = nullptr;
    const LogicalProjection *scan_last_projection = nullptr;
    if (!PeelIdentityProjectionChain(get_source, scan_first_projection, scan_last_projection,
                                     result.decision.message)) {
        return GroupedNotWired(result.decision.message);
    }
    if (get_source->type != LogicalOperatorType::LOGICAL_GET) {
        return GroupedNotWired("native grouped aggregate scan requires a base table scan");
    }

    auto &get = get_source->Cast<LogicalGet>();
    if (get.function.name != "seq_scan" || !get.function.function || !get.bind_data ||
        get.dynamic_filters || get.extra_info.sample_options || !get.extra_info.file_filters.empty()) {
        return Unsupported(get,
                           "native grouped aggregate scan requires a base-table sequential scan without dynamic filters or sampling");
    }

    auto &order_ref = order_expression->Cast<BoundColumnRefExpression>();
    if (order_ref.depth != 0) {
        return UnsupportedExpression(order, "native grouped aggregate ORDER BY key is outside the projection",
                                     "ORDER_BY/ordering[0]");
    }
    if (order_projection) {
        if (order_ref.binding.table_index != order_projection->table_index) {
            return UnsupportedExpression(order, "native grouped aggregate ORDER BY key is not bound to the projection",
                                         "ORDER_BY/ordering[0]");
        }
    } else if (order_ref.binding.table_index != aggregate_op.aggregate_index) {
        return UnsupportedExpression(order, "native grouped aggregate ORDER BY key is not bound to the aggregate",
                                     "ORDER_BY/ordering[0]");
    }
    if (order_ref.binding.column_index != 1) {
        return UnsupportedExpression(order, "native grouped aggregate ORDER BY key must target COUNT(*)",
                                     "ORDER_BY/ordering[0]");
    }

    const auto group_projection_index = group_ref.binding.column_index;
    if (scan_first_projection) {
        if (group_ref.binding.table_index != scan_first_projection->table_index) {
            return UnsupportedExpression(aggregate_op,
                                         "native grouped aggregate group key is not bound to the grouped projection",
                                         "AGGREGATE/groups[0]");
        }
    } else if (group_ref.binding.table_index != get.table_index) {
        return UnsupportedExpression(aggregate_op,
                                     "native grouped aggregate group key is not bound to the scan",
                                     "AGGREGATE/groups[0]");
    }
    (void)scan_last_projection;
    idx_t group_column_index = 0;
    bool direct_bounded_small_int = false;
    if (!scan_first_projection) {
        if (group_projection_index >= NativeScanColumnCount(get)) {
            return GroupedNotWired("native grouped aggregate group key is outside the scan output");
        }
        const auto direct_type = NativeScanColumnType(get, group_projection_index);
        if (direct_type.id() != LogicalTypeId::TINYINT &&
            direct_type.id() != LogicalTypeId::UTINYINT &&
            direct_type.id() != LogicalTypeId::SMALLINT &&
            direct_type.id() != LogicalTypeId::USMALLINT) {
            return UnsupportedExpression(
                aggregate_op,
                "native grouped aggregate requires a bounded integral compression domain",
                "AGGREGATE/groups[0]");
        }
        group_column_index = group_projection_index;
        direct_bounded_small_int = true;
    } else {
        if (group_projection_index >= scan_first_projection->expressions.size()) {
            return UnsupportedExpression(
                aggregate_op,
                "native grouped aggregate requires a bounded integral compression domain",
                "AGGREGATE/groups[0]");
        }
        auto &compressed_group =
            *scan_first_projection->expressions[group_projection_index];
        if (compressed_group.return_type.id() != LogicalTypeId::UTINYINT ||
            compressed_group.GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) {
            return UnsupportedExpression(
                aggregate_op,
                "native grouped aggregate currently requires a zero-based UTINYINT group domain",
                "AGGREGATE/groups[0]");
        }
        auto &compression = compressed_group.Cast<BoundFunctionExpression>();
        if (!IsStrictInternalIntegralWrapper(compression)) {
            return UnsupportedExpression(
                aggregate_op,
                "native grouped aggregate compression wrapper is not a recognized DuckDB internal function",
                "AGGREGATE/groups[0]");
        }
        auto &compression_base =
            compression.children[1]->Cast<BoundConstantExpression>();
        if (compression_base.value !=
            Value::Numeric(compression_base.return_type, int64_t(0))) {
            return UnsupportedExpression(
                aggregate_op,
                "native grouped aggregate compression domain must have zero base",
                "AGGREGATE/groups[0]");
        }
        // The compression projection's output position is not the base scan's
        // output position: DuckDB orders column_ids by predicate/projection use,
        // while the materialization projection keeps the table order. Resolve the
        // projection expression back to the scan binding so a predicate on a
        // different column cannot shift the grouped key onto the filter column.
        if (!TryResolveGroupedScanBinding(*aggregate_op.children[0], group_ref, get,
                                          group_column_index,
                                          result.decision.message)) {
            return UnsupportedExpression(aggregate_op, result.decision.message,
                                         "AGGREGATE/groups[0]");
        }
    }
    if (group_column_index >= NativeScanColumnCount(get)) {
        return GroupedNotWired("native grouped aggregate group key is outside the scan output");
    }
    const auto group_type = NativeScanColumnType(get, group_column_index);
    int32_t group_scalar_type = 0;
    int32_t group_encoder_scalar_type = 0;
    if (direct_bounded_small_int) {
        if (!TryMapEncodedGroupKeyScalarType(group_type, group_encoder_scalar_type)) {
            return GroupedNotWired("native grouped aggregate group key type is not implemented: " +
                                   group_type.ToString());
        }
        group_scalar_type = TQEX_GROUPED_AGGREGATE_SCALAR_INT64;
    } else if (!TryMapGroupedKeyScalarType(group_type, group_scalar_type)) {
        return GroupedNotWired("native grouped aggregate group key type is not implemented: " +
                               group_type.ToString());
    }

    auto scan = make_uniq<NativeScanSpec>();
    scan->function = get.function;
    scan->bind_data = get.bind_data->Copy();
    scan->output_types = NativeScanOutputTypes(get);
    scan->column_ids = get.GetColumnIds();
    scan->table_filters = CopyNativeScanFilters(get);

    NativePlan grouped_filter_plan;
    int32_t filter_root = -1;
    for (auto &entry : get.table_filters.filters) {
        auto scan_index = FindScanColumn(get, entry.first);
        if (!scan_index.IsValid() || scan_index.GetIndex() >= NativeScanColumnCount(get)) {
            result.decision = TqexSupportDecision(
                false, TqexSupportCode::NATIVE_PLAN_UNAVAILABLE,
                "pushed filter column cannot be mapped to the native scan output",
                "ORDER_BY/PROJECTION/AGGREGATE/PROJECTION/GET/table_filter");
            return result;
        }
        if (NativeScanOwnsIntegerComparison(*scan, scan_index.GetIndex(), *entry.second)) {
            continue;
        }
        string filter_error;
        if (NativeScanColumnType(get, scan_index.GetIndex()).id() == LogicalTypeId::VARCHAR) {
            if (!AppendNativeStringFilter(*entry.second, scan_index.GetIndex(), grouped_filter_plan,
                                          filter_error)) {
                result.decision = TqexSupportDecision(
                    false, TqexSupportCode::NATIVE_OPERATOR_UNAVAILABLE, filter_error,
                    "ORDER_BY/PROJECTION/AGGREGATE/PROJECTION/GET/string_filter");
                return result;
            }
            continue;
        }
        const auto next = AppendNativeFilter(
            *entry.second, scan_index.GetIndex(),
            NativeScanColumnType(get, scan_index.GetIndex()), grouped_filter_plan, filter_error);
        if (next == NATIVE_FILTER_ERROR) {
            result.decision = TqexSupportDecision(
                false, TqexSupportCode::NATIVE_OPERATOR_UNAVAILABLE, filter_error,
                "ORDER_BY/PROJECTION/AGGREGATE/PROJECTION/GET/table_filter");
            return result;
        }
        if (next == NATIVE_FILTER_IGNORED) {
            continue;
        }
        if (filter_root < 0) {
            filter_root = next;
        } else {
            NativeFilterClauseSpec conjunction;
            conjunction.kind = TQEX_FILTER_CLAUSE_AND;
            conjunction.left_index = filter_root;
            conjunction.right_index = next;
            grouped_filter_plan.filter_clauses.push_back(std::move(conjunction));
            filter_root = NumericCast<int32_t>(grouped_filter_plan.filter_clauses.size() - 1);
        }
    }
    grouped_filter_plan.filter_root_index = filter_root;

    // Optimizer hooks run before ResolveTypes populates LogicalOperator::types.
    // The validated identity projection's expressions already carry the SQL
    // output types, including internal decompression to the original key type.
    vector<LogicalType> grouped_output_types;
    const auto *output_projection = outer_projection ? outer_projection : order_projection;
    if (output_projection) {
        for (const auto &expression : output_projection->expressions) {
            grouped_output_types.push_back(expression->return_type);
        }
    } else {
        grouped_output_types = {group_type, aggregate.return_type};
    }
    if (grouped_output_types.size() != 2 ||
        (!root.types.empty() && root.types != grouped_output_types)) {
        return UnsupportedExpression(root,
            "native grouped COUNT output types differ from its validated SQL projection",
            "ORDER_BY/PROJECTION");
    }

    auto native_plan = make_uniq<NativePlan>();
    native_plan->kind = NativePlanKind::GROUPED_AGGREGATE_SCAN;
    native_plan->types = std::move(grouped_output_types);
    native_plan->scan = std::move(scan);
    native_plan->grouped_group_key_input_index = group_column_index;
    native_plan->grouped_group_key_type = group_type;
    native_plan->grouped_group_key_scalar_type = group_scalar_type;
    if (direct_bounded_small_int) {
        native_plan->grouped_group_key_encoder_scalar_type = group_encoder_scalar_type;
        native_plan->requires_group_key_encoding = true;
        native_plan->grouped_group_count = 1LL << 16;
    } else {
        native_plan->grouped_group_count = 1LL << 8;
    }
    native_plan->grouped_output_sources = {0, 1};
    native_plan->grouped_order_sources = {1};
    native_plan->grouped_order_descending = {order_spec.type == OrderType::DESCENDING ? 1 : 0};
    native_plan->grouped_order_nulls_first = {0};
    native_plan->grouped_limit = -1;
    native_plan->grouped_offset = 0;
    native_plan->runtime_input_count = native_plan->scan->output_types.size();
    native_plan->filter_clauses = std::move(grouped_filter_plan.filter_clauses);
    native_plan->filter_input_indices = std::move(grouped_filter_plan.filter_input_indices);
    native_plan->filter_input_scalar_types =
        std::move(grouped_filter_plan.filter_input_scalar_types);
    native_plan->filter_root_index = grouped_filter_plan.filter_root_index;
    native_plan->string_filters = std::move(grouped_filter_plan.string_filters);
    AddPrimaryScanVarcharDictionaryRequestsForStringFilters(
        *native_plan, get);

    NativeGroupedAggregateSpec grouped_spec;
    grouped_spec.backend_spec.kind = TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR;
    grouped_spec.backend_spec.scalar_type = TQEX_GROUPED_AGGREGATE_SCALAR_INT32;
    grouped_spec.backend_spec.input_index = -1;
    grouped_spec.input_type = LogicalType::INVALID;
    grouped_spec.result_type = LogicalType::BIGINT;
    grouped_spec.runtime_input_index = 0;
    grouped_spec.string_min = false;
    native_plan->grouped_numeric_aggregate_output_indices.push_back(0);
    native_plan->grouped_aggregates.push_back(std::move(grouped_spec));

    result.plan = std::move(native_plan);
    result.decision = TqexSupportDecision(
        true, TqexSupportCode::SUPPORTED,
        "complete grouped aggregate scan lowered for native ATen execution",
        "ORDER_BY/PROJECTION/AGGREGATE/PROJECTION/GET");
    return result;
}

} // namespace native_plan_detail
} // namespace tqex
} // namespace duckdb
