// SPDX-License-Identifier: Apache-2.0
// Varchar dictionary analysis, string transforms, string-case keys, and string filter lowering.
#include "planner/native_plan_internal.hpp"
#include "planner/expr_program_lowerer.hpp"

namespace duckdb {
namespace tqex {
namespace native_plan_detail {

bool TryNormalizeBinaryVarcharCollation(const LogicalType &type,
                                        string &collation) {
    if (type.id() != LogicalTypeId::VARCHAR) {
        return false;
    }
    collation = StringUtil::Lower(StringType::GetCollation(type));
    return collation.empty() || collation == "binary";
}

bool IsEligibleDirectBaseVarcharDictionarySource(const LogicalGet &get,
                                                 idx_t output_source) {
    string collation;
    if (get.function.name != "seq_scan" || !get.function.function ||
        !get.bind_data || get.dynamic_filters ||
        get.extra_info.sample_options ||
        !get.extra_info.file_filters.empty() ||
        output_source >= NativeScanColumnCount(get) ||
        !TryNormalizeBinaryVarcharCollation(
            NativeScanColumnType(get, output_source), collation)) {
        return false;
    }
    const auto &column = get.GetColumnIds()[output_source];
    if (column.IsRowIdColumn() || column.IsEmptyColumn() ||
        column.IsVirtualColumn() || column.ChildIndexCount() != 0) {
        return false;
    }
    auto table = get.GetTable();
    return table && table->IsDuckTable() &&
           !table->GetColumn(column.ToLogical()).Generated();
}

namespace {

optional_idx EnsureNativeDictionaryPhysicalRowId(NativePlan &plan) {
    if (!plan.scan || !plan.scan->bind_data ||
        plan.runtime_input_count != plan.scan->output_types.size()) {
        return optional_idx();
    }
    for (idx_t source = 0; source < plan.scan->column_ids.size(); ++source) {
        if (plan.scan->column_ids[source].IsRowIdColumn()) {
            return source;
        }
    }
    const auto rowid_source = plan.scan->output_types.size();
    plan.scan->column_ids.emplace_back(COLUMN_IDENTIFIER_ROW_ID);
    plan.scan->output_types.push_back(LogicalType::ROW_TYPE);
    auto &bind_columns =
        plan.scan->bind_data->Cast<TableScanBindData>().column_ids;
    bind_columns.clear();
    bind_columns.reserve(plan.scan->column_ids.size());
    for (const auto &column : plan.scan->column_ids) {
        bind_columns.push_back(column.GetPrimaryIndex());
    }
    plan.runtime_input_count++;
    return rowid_source;
}

} // namespace

bool AddPrimaryScanVarcharDictionaryRequest(NativePlan &plan,
                                            const LogicalGet &get,
                                            idx_t output_source) {
    if (!plan.scan ||
        !IsEligibleDirectBaseVarcharDictionarySource(get, output_source) ||
        output_source >= plan.scan->column_ids.size()) {
        return false;
    }
    for (const auto &request : plan.varchar_dictionary_requests) {
        if (request.scan_kind ==
                NativeVarcharDictionaryScanKind::PRIMARY_SCAN &&
            request.output_source == output_source) {
            return true;
        }
    }
    const auto rowid_source = EnsureNativeDictionaryPhysicalRowId(plan);
    if (!rowid_source.IsValid()) {
        return false;
    }
    NativeVarcharDictionaryRequest request;
    request.scan_kind = NativeVarcharDictionaryScanKind::PRIMARY_SCAN;
    request.output_source = output_source;
    request.rowid_source = rowid_source.GetIndex();
    request.physical_column = plan.scan->column_ids[output_source];
    string collation;
    if (!TryNormalizeBinaryVarcharCollation(
            NativeScanColumnType(get, output_source), collation)) {
        return false;
    }
    request.bound_collation = std::move(collation);
    plan.varchar_dictionary_requests.push_back(std::move(request));
    return true;
}

bool StringFilterSupportsDictionaryLut(
    const NativeStringFilterSpec &filter) {
    if (filter.kind == TQEX_STRING_PREDICATE_EQ ||
        filter.kind == TQEX_STRING_PREDICATE_NE) {
        return true;
    }
    if (filter.kind != TQEX_STRING_PREDICATE_LIKE) {
        return false;
    }
    switch (filter.like_kind) {
    case TQEX_STRING_LIKE_EXACT:
    case TQEX_STRING_LIKE_PREFIX:
    case TQEX_STRING_LIKE_SUFFIX:
    case TQEX_STRING_LIKE_CONTAINS:
    case TQEX_STRING_LIKE_ORDERED_SEGMENTS:
        return true;
    default:
        return false;
    }
}

void AddPrimaryScanVarcharDictionaryRequestsForStringFilters(
    NativePlan &plan, const LogicalGet &get) {
    for (const auto &filter : plan.string_filters) {
        if (StringFilterSupportsDictionaryLut(filter)) {
            (void)AddPrimaryScanVarcharDictionaryRequest(
                plan, get, filter.input_index);
        }
    }
}

bool ContainsSource(const vector<idx_t> &sources, idx_t source) {
    return std::find(sources.begin(), sources.end(), source) != sources.end();
}

bool StringTransformSupportsDictionaryCategories(
    const NativeStringTransformSpec &transform) {
    // URL host-extract grouping also needs selected derived key decode and an
    // exact code-based string MIN path before raw bytes can be omitted. Keep
    // it on the raw exact path until that whole contract is available.
    return transform.kind ==
           TQEX_STRING_TRANSFORM_UTF8_CODEPOINT_LENGTH;
}

namespace {

bool VarcharSourceHasCategoryTransform(const NativePlan &plan,
                                       idx_t source) {
    return std::find_if(
               plan.string_transforms.begin(),
               plan.string_transforms.end(),
               [&](const NativeStringTransformSpec &transform) {
                   return transform.input_index == source &&
                          StringTransformSupportsDictionaryCategories(
                              transform);
               }) != plan.string_transforms.end();
}

bool GroupedKeyRequiresRawVarchar(const NativePlan &plan, idx_t source) {
    optional_idx key_index;
    if (plan.grouped_keys.empty()) {
        if (plan.grouped_group_key_input_index == source &&
            plan.grouped_group_key_type.id() == LogicalTypeId::VARCHAR) {
            key_index = 0;
        }
    } else {
        for (idx_t index = 0; index < plan.grouped_keys.size(); ++index) {
            if (plan.grouped_keys[index].runtime_source_index == source &&
                plan.grouped_keys[index].logical_type.id() ==
                    LogicalTypeId::VARCHAR) {
                key_index = index;
                break;
            }
        }
    }
    if (!key_index.IsValid()) {
        return false;
    }
    return ContainsSource(plan.grouped_output_sources, key_index.GetIndex()) ||
           ContainsSource(plan.grouped_order_sources, key_index.GetIndex());
}

bool VarcharSourceRequiresRawBytes(const NativePlan &plan, idx_t source) {
    if (ContainsSource(plan.filtered_output_sources, source) ||
        ContainsSource(plan.ordered_output_sources, source)) {
        return true;
    }
    for (const auto &filter : plan.string_filters) {
        if (filter.input_index == source &&
            !StringFilterSupportsDictionaryLut(filter)) {
            return true;
        }
    }
    for (const auto &transform : plan.string_transforms) {
        if (transform.input_index == source &&
            !StringTransformSupportsDictionaryCategories(transform)) {
            return true;
        }
    }
    // A dictionary-prepared CASE inspects the source categories once and
    // applies only codes per row. Other consumers below may still require raw
    // bytes and therefore keep this source conservative.
    // Dictionary-backed MIN retains immutable categories and decodes only
    // selected groups. Physical admission retains raw input for older native
    // libraries without that additive capability.
    return GroupedKeyRequiresRawVarchar(plan, source);
}

bool IsDirectGroupedDictionaryKey(const NativePlan &plan, idx_t source) {
    return std::find_if(
               plan.grouped_keys.begin(), plan.grouped_keys.end(),
               [&](const NativeGroupedKeySpec &key) {
                   return key.dictionary_kind ==
                              NativeGroupedKeySpec::DictionaryKind::DIRECT &&
                          key.dictionary_source_index == source;
               }) != plan.grouped_keys.end();
}

idx_t GroupedPlanKeyCount(const NativePlan &plan) {
    return plan.grouped_keys.empty() ? 1 : plan.grouped_keys.size();
}

} // namespace

idx_t GroupedPlanAggregateSourceOffset(const NativePlan &plan) {
    return GroupedPlanKeyCount(plan) + plan.grouped_affine_outputs.size() +
           plan.grouped_literal_outputs.size();
}

namespace {

bool HasCanonicalGroupedKeyLiteralAggregateOutputs(const NativePlan &plan) {
    const auto source_count = GroupedPlanAggregateSourceOffset(plan) +
                              plan.grouped_aggregates.size();
    if (plan.grouped_output_sources.size() != source_count) {
        return false;
    }
    vector<bool> seen(source_count, false);
    for (const auto source : plan.grouped_output_sources) {
        if (source >= source_count || seen[source]) {
            return false;
        }
        seen[source] = true;
    }
    return std::all_of(seen.begin(), seen.end(), [](bool value) {
        return value;
    });
}

bool CanUseGroupedDictionaryCountOncePlan(const NativePlan &plan) {
    const auto aggregate_source = GroupedPlanAggregateSourceOffset(plan);
    if (plan.kind != NativePlanKind::GROUPED_AGGREGATE_SCAN || !plan.scan ||
        !plan.scan->bind_data || !plan.requires_group_key_encoding ||
        plan.grouped_keys.size() > 1 ||
        plan.grouped_update_many_policy == TqexFusionPolicy::REQUIRED ||
        !plan.expression_instructions.empty() ||
        !plan.string_transforms.empty() || plan.string_case ||
        plan.grouped_filtered_topn || plan.grouped_unordered_limit ||
        plan.grouped_ordered_full || plan.grouped_aggregates.size() != 1 ||
        plan.grouped_aggregates[0].string_min ||
        plan.grouped_aggregates[0].backend_spec.kind !=
            TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR ||
        plan.grouped_aggregates[0].backend_spec.input_index != -1 ||
        !HasCanonicalGroupedKeyLiteralAggregateOutputs(plan) ||
        plan.grouped_order_sources.size() != 1 ||
        plan.grouped_order_sources[0] != aggregate_source ||
        plan.grouped_order_descending.size() != 1 ||
        plan.grouped_order_nulls_first.size() != 1 ||
        plan.grouped_limit <= 0 ||
        plan.grouped_limit > TQEX_DICTIONARY_COUNT_ONCE_MAX_LIMIT ||
        plan.grouped_offset < 0 ||
        plan.grouped_offset > TQEX_DICTIONARY_COUNT_ONCE_MAX_OFFSET) {
        return false;
    }
    const auto key_type =
        plan.grouped_keys.empty() ? plan.grouped_group_key_type.id()
                                  : plan.grouped_keys[0].logical_type.id();
    const auto key_source =
        plan.grouped_keys.empty()
            ? plan.grouped_group_key_input_index
            : plan.grouped_keys[0].runtime_source_index;
    if (key_type != LogicalTypeId::VARCHAR) {
        return false;
    }
    for (const auto &filter : plan.string_filters) {
        if (filter.input_index != key_source ||
            !StringFilterSupportsDictionaryLut(filter)) {
            return false;
        }
    }
    if (plan.varchar_dictionary_requests.size() != 1) {
        return false;
    }
    const auto &request = plan.varchar_dictionary_requests[0];
    if (request.scan_kind != NativeVarcharDictionaryScanKind::PRIMARY_SCAN ||
        request.stage_id != NATIVE_STAGE_INVALID_ID ||
        request.output_source != key_source) {
        return false;
    }
    auto &bind = plan.scan->bind_data->Cast<TableScanBindData>();
    return bind.table.IsDuckTable() &&
           bind.table.GetStorage().GetTotalRows() <=
               TQEX_DICTIONARY_COUNT_ONCE_MAX_INPUT_ROWS;
}

bool CanUseGroupedDictionaryDistinctOncePlan(const NativePlan &plan) {
    const auto aggregate_source = GroupedPlanAggregateSourceOffset(plan);
    if (plan.kind != NativePlanKind::GROUPED_AGGREGATE_SCAN || !plan.scan ||
        !plan.scan->bind_data || !plan.requires_group_key_encoding ||
        plan.grouped_keys.size() > 1 ||
        !plan.grouped_affine_outputs.empty() ||
        !plan.grouped_literal_outputs.empty() ||
        plan.grouped_update_many_policy == TqexFusionPolicy::REQUIRED ||
        !plan.expression_instructions.empty() ||
        !plan.string_transforms.empty() || plan.string_case ||
        plan.grouped_filtered_topn || plan.grouped_unordered_limit ||
        plan.grouped_ordered_full || plan.grouped_aggregates.size() != 1 ||
        plan.grouped_aggregates[0].string_min ||
        plan.grouped_aggregates[0].backend_spec.kind !=
            TQEX_GROUPED_AGGREGATE_KIND_COUNT_DISTINCT ||
        plan.grouped_aggregates[0].backend_spec.input_index < 0 ||
        (plan.grouped_aggregates[0].backend_spec.scalar_type !=
             TQEX_GROUPED_AGGREGATE_SCALAR_INT32 &&
         plan.grouped_aggregates[0].backend_spec.scalar_type !=
             TQEX_GROUPED_AGGREGATE_SCALAR_INT64) ||
        !HasCanonicalGroupedKeyLiteralAggregateOutputs(plan) ||
        plan.grouped_order_sources.size() != 1 ||
        plan.grouped_order_sources[0] != aggregate_source ||
        plan.grouped_order_descending.size() != 1 ||
        plan.grouped_order_nulls_first.size() != 1 ||
        plan.grouped_limit <= 0 ||
        plan.grouped_limit > TQEX_DICTIONARY_COUNT_ONCE_MAX_LIMIT ||
        plan.grouped_offset < 0 ||
        plan.grouped_offset > TQEX_DICTIONARY_COUNT_ONCE_MAX_OFFSET) {
        return false;
    }
    const auto key_type =
        plan.grouped_keys.empty() ? plan.grouped_group_key_type.id()
                                  : plan.grouped_keys[0].logical_type.id();
    const auto key_source =
        plan.grouped_keys.empty()
            ? plan.grouped_group_key_input_index
            : plan.grouped_keys[0].runtime_source_index;
    if (key_type != LogicalTypeId::VARCHAR ||
        NumericCast<idx_t>(
            plan.grouped_aggregates[0].backend_spec.input_index) >=
            plan.scan->output_types.size()) {
        return false;
    }
    for (const auto &filter : plan.string_filters) {
        if (filter.input_index != key_source ||
            !StringFilterSupportsDictionaryLut(filter)) {
            return false;
        }
    }
    if (plan.varchar_dictionary_requests.size() != 1) {
        return false;
    }
    const auto &request = plan.varchar_dictionary_requests[0];
    if (request.scan_kind != NativeVarcharDictionaryScanKind::PRIMARY_SCAN ||
        request.stage_id != NATIVE_STAGE_INVALID_ID ||
        request.output_source != key_source) {
        return false;
    }
    auto &bind = plan.scan->bind_data->Cast<TableScanBindData>();
    return bind.table.IsDuckTable() &&
           bind.table.GetStorage().GetTotalRows() <=
               TQEX_DICTIONARY_COUNT_ONCE_MAX_INPUT_ROWS;
}

bool OrderedPersistentTopNSortTypeSupported(const LogicalType &type) {
    switch (type.id()) {
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::UTINYINT:
    case LogicalTypeId::USMALLINT:
    case LogicalTypeId::UINTEGER:
    case LogicalTypeId::DATE:
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::UBIGINT:
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_TZ:
    case LogicalTypeId::DECIMAL:
    case LogicalTypeId::FLOAT:
    case LogicalTypeId::DOUBLE:
    case LogicalTypeId::VARCHAR:
        return true;
    default:
        return false;
    }
}

} // namespace

bool CanUseOrderedPersistentTopNPlan(const NativePlan &plan) {
    if (plan.kind != NativePlanKind::ORDERED_FILTERED_SCAN || !plan.scan ||
        plan.ordered_late_materialized || plan.ordered_sort_keys.empty() ||
        plan.ordered_sort_keys.size() > 2 ||
        !plan.string_transforms.empty() || plan.string_case ||
        plan.ordered_output_sources.size() != 1 || plan.types.size() != 1 ||
        plan.types[0].id() != LogicalTypeId::VARCHAR ||
        plan.ordered_limit <= 0 || plan.ordered_offset < 0 ||
        plan.ordered_offset >
            static_cast<int64_t>(TQEX_ROW_TOPN_MAX_WINDOW) ||
        plan.ordered_limit >
            static_cast<int64_t>(TQEX_ROW_TOPN_MAX_WINDOW) -
                plan.ordered_offset) {
        return false;
    }
    if (!plan.scan->bind_data) {
        return false;
    }
    const auto &persistent_bind =
        plan.scan->bind_data->Cast<TableScanBindData>();
    // Persistent row Top-N accepts many bounded updates, so a base table larger
    // than one morsel no longer forces the bounded-sort fallback. Resident
    // replay still requires the single-morsel snapshot cap, which is checked
    // separately by CanUseOrderedPersistentResidentCache.
    if (!persistent_bind.table.IsDuckTable()) {
        return false;
    }
    vector<idx_t> dictionary_sources;
    for (const auto &key : plan.ordered_sort_keys) {
        if (key.source_index >= plan.scan->output_types.size() ||
            !OrderedPersistentTopNSortTypeSupported(key.type)) {
            return false;
        }
        if (key.type.id() == LogicalTypeId::VARCHAR &&
            !ContainsSource(dictionary_sources, key.source_index)) {
            dictionary_sources.push_back(key.source_index);
        }
    }
    const auto output_source = plan.ordered_output_sources[0];
    if (output_source >= plan.scan->output_types.size() ||
        plan.scan->output_types[output_source].id() !=
            LogicalTypeId::VARCHAR) {
        return false;
    }
    if (!ContainsSource(dictionary_sources, output_source)) {
        dictionary_sources.push_back(output_source);
    }
    for (const auto &filter : plan.string_filters) {
        if (ContainsSource(dictionary_sources, filter.input_index) &&
            !StringFilterSupportsDictionaryLut(filter)) {
            return false;
        }
    }
    for (const auto source : dictionary_sources) {
        const auto request = std::find_if(
            plan.varchar_dictionary_requests.begin(),
            plan.varchar_dictionary_requests.end(),
            [&](const NativeVarcharDictionaryRequest &candidate) {
                return candidate.scan_kind ==
                           NativeVarcharDictionaryScanKind::PRIMARY_SCAN &&
                       candidate.stage_id == NATIVE_STAGE_INVALID_ID &&
                       candidate.output_source == source;
            });
        if (request == plan.varchar_dictionary_requests.end()) {
            return false;
        }
    }
    return true;
}

void ConfigureVarcharDictionaryRawRequirements(NativePlan &plan) {
    plan.grouped_dictionary_count_once_eligible =
        CanUseGroupedDictionaryCountOncePlan(plan);
    plan.grouped_dictionary_distinct_once_eligible =
        !plan.grouped_dictionary_count_once_eligible &&
        CanUseGroupedDictionaryDistinctOncePlan(plan);
    plan.ordered_persistent_topn_eligible =
        CanUseOrderedPersistentTopNPlan(plan);
    for (auto &request : plan.varchar_dictionary_requests) {
        const auto ordered_key = std::find_if(
            plan.ordered_sort_keys.begin(), plan.ordered_sort_keys.end(),
            [&](const NativeOrderedSortKeySpec &key) {
                return key.type.id() == LogicalTypeId::VARCHAR &&
                       key.source_index == request.output_source;
            });
        const auto ordered_payload =
            plan.ordered_output_sources.size() == 1 &&
            plan.types.size() == 1 &&
            plan.types[0].id() == LogicalTypeId::VARCHAR &&
            plan.ordered_output_sources[0] == request.output_source;
        request.selected_decode_only =
            ((plan.grouped_dictionary_count_once_eligible ||
              plan.grouped_dictionary_distinct_once_eligible) &&
             request.scan_kind ==
                 NativeVarcharDictionaryScanKind::PRIMARY_SCAN &&
             request.output_source == plan.grouped_group_key_input_index) ||
            (plan.ordered_persistent_topn_eligible &&
             request.scan_kind ==
                 NativeVarcharDictionaryScanKind::PRIMARY_SCAN &&
             (ordered_key != plan.ordered_sort_keys.end() ||
              ordered_payload)) ||
            IsDirectGroupedDictionaryKey(plan,
                                         request.output_source);
        request.category_case_only =
            plan.string_case &&
            plan.string_case->source_input_index ==
                request.output_source &&
            !VarcharSourceRequiresRawBytes(
                plan, request.output_source);
        request.grouped_dictionary_key =
            IsDirectGroupedDictionaryKey(plan,
                                         request.output_source);
        request.category_transform_only =
            VarcharSourceHasCategoryTransform(
                plan, request.output_source) &&
            !VarcharSourceRequiresRawBytes(
                plan, request.output_source);
        request.requires_raw_varchar = !request.selected_decode_only &&
                                       !request.category_case_only &&
                                       VarcharSourceRequiresRawBytes(
                                           plan, request.output_source);
    }
}

bool TryResolveGroupedScanBinding(const LogicalOperator &source,
                                  const BoundColumnRefExpression &reference,
                                  const LogicalGet &get, idx_t &scan_index,
                                  string &error) {
    if (reference.depth != 0) {
        error = "native grouped column binding has non-zero depth";
        return false;
    }
    auto binding = reference.binding;
    const LogicalOperator *current = &source;
    while (current->type == LogicalOperatorType::LOGICAL_PROJECTION ||
           current->type == LogicalOperatorType::LOGICAL_FILTER) {
        if (current->children.size() != 1) {
            error = "native grouped source wrapper is not unary";
            return false;
        }
        if (current->type == LogicalOperatorType::LOGICAL_FILTER) {
            auto exposed_bindings =
                const_cast<LogicalOperator *>(current)->GetColumnBindings();
            bool binding_is_exposed = false;
            for (auto &exposed : exposed_bindings) {
                if (exposed == binding) {
                    binding_is_exposed = true;
                    break;
                }
            }
            if (!binding_is_exposed) {
                error = "native grouped column is removed by the residual filter projection";
                return false;
            }
            current = current->children[0].get();
            continue;
        }

        auto &projection = current->Cast<LogicalProjection>();
        if (binding.table_index != projection.table_index ||
            binding.column_index >= projection.expressions.size()) {
            error = "native grouped column is outside its source projection";
            return false;
        }
        const Expression *expression = StripInternalGroupedKeyWrappers(
            projection.expressions[binding.column_index].get());
        if (!expression ||
            expression->GetExpressionClass() !=
                ExpressionClass::BOUND_COLUMN_REF) {
            error = "native grouped source projection is not a direct column mapping";
            return false;
        }
        auto &child_reference = expression->Cast<BoundColumnRefExpression>();
        if (child_reference.depth != 0) {
            error = "native grouped source projection has a correlated column";
            return false;
        }
        binding = child_reference.binding;
        current = current->children[0].get();
    }
    if (current != &get || binding.table_index != get.table_index) {
        error = "native grouped column does not resolve to the base scan";
        return false;
    }

    auto exposed_bindings = const_cast<LogicalGet &>(get).GetColumnBindings();
    for (auto &exposed : exposed_bindings) {
        if (exposed == binding) {
            if (binding.column_index >= NativeScanColumnCount(get)) {
                error = "native grouped base scan binding is out of range";
                return false;
            }
            scan_index = binding.column_index;
            return true;
        }
    }
    if (!get.projection_ids.empty() &&
        binding.column_index < get.projection_ids.size()) {
        const auto projected_scan_index =
            get.projection_ids[binding.column_index];
        if (projected_scan_index < NativeScanColumnCount(get)) {
            scan_index = projected_scan_index;
            return true;
        }
    }
    error = "native grouped column is not exposed by the base scan";
    return false;
}

namespace {

idx_t FindOrAddStringTransform(
    NativePlan &plan, idx_t input_index, int32_t kind,
    const LogicalType &output_type, int32_t output_scalar_type,
    const TqexDelimitedCaptureSpec *capture_spec = nullptr,
    bool is_default_url_capture = false) {
    const bool has_capture = (capture_spec != nullptr);
    for (auto &transform : plan.string_transforms) {
        if (transform.input_index == input_index && transform.kind == kind &&
            transform.has_capture_spec == has_capture &&
            (!has_capture ||
             DelimitedCaptureSpecEquals(transform.capture_spec, *capture_spec))) {
            if (transform.output_type != output_type ||
                transform.output_scalar_type != output_scalar_type) {
                throw InternalException(
                    "native string transform output contract is inconsistent");
            }
            return transform.output_index;
        }
    }
    NativeStringTransformSpec transform;
    transform.input_index = input_index;
    transform.output_index = plan.runtime_input_count++;
    transform.kind = kind;
    transform.output_scalar_type = output_scalar_type;
    transform.output_type = output_type;
    if (has_capture) {
        transform.has_capture_spec = true;
        transform.capture_spec = *capture_spec;
        transform.is_default_url_capture = is_default_url_capture;
    }
    plan.string_transforms.push_back(std::move(transform));
    return plan.string_transforms.back().output_index;
}

bool TryResolveDirectVarcharTransformInput(
    const Expression &expression, const LogicalOperator &scan_source,
    const LogicalGet &get, idx_t &scan_index, string &error) {
    if (expression.GetExpressionClass() !=
            ExpressionClass::BOUND_COLUMN_REF ||
        expression.return_type.id() != LogicalTypeId::VARCHAR) {
        error = "native string transform input must be a direct VARCHAR column";
        return false;
    }
    auto &reference = expression.Cast<BoundColumnRefExpression>();
    if (!TryResolveGroupedScanBinding(scan_source, reference, get, scan_index,
                                     error)) {
        error = "native string transform input is outside the native scan: " +
                error;
        return false;
    }
    if (NativeScanColumnType(get, scan_index).id() !=
        LogicalTypeId::VARCHAR) {
        error = "native string transform input does not resolve to VARCHAR";
        return false;
    }
    return true;
}

} // namespace

bool IsStringLengthFunction(const BoundFunctionExpression &function) {
    return StringUtil::CIEquals(function.function.name, "length") ||
           StringUtil::CIEquals(function.function.name, "strlen");
}

bool TryResolveLengthTransformInput(
    const Expression &expression, const LogicalOperator &scan_source,
    const LogicalGet &get, idx_t &scan_index, int32_t &kind, string &error) {
    if (expression.GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) {
        error = "native length transform must be a bound scalar function";
        return false;
    }
    auto &function = expression.Cast<BoundFunctionExpression>();
    if (!IsStringLengthFunction(function) || function.children.size() != 1 ||
        function.return_type.id() != LogicalTypeId::BIGINT) {
        error = "native length transform requires length or strlen of a direct VARCHAR returning BIGINT";
        return false;
    }
    kind = StringUtil::CIEquals(function.function.name, "strlen")
               ? TQEX_STRING_TRANSFORM_BYTE_LENGTH
               : TQEX_STRING_TRANSFORM_UTF8_CODEPOINT_LENGTH;
    return TryResolveDirectVarcharTransformInput(
        *function.children[0], scan_source, get, scan_index, error);
}

bool TryLowerLengthTransform(
    const Expression &expression, const LogicalOperator &scan_source,
    const LogicalGet &get, NativePlan &plan, idx_t &output_index,
    string &error) {
    idx_t scan_index = 0;
    int32_t kind = 0;
    if (!TryResolveLengthTransformInput(expression, scan_source, get,
                                        scan_index, kind, error)) {
        return false;
    }
    output_index = FindOrAddStringTransform(
        plan, scan_index, kind, LogicalType::BIGINT, TQEX_BATCH_SCALAR_INT64);
    return true;
}

bool TryLowerDelimitedCaptureTransform(
    const BoundFunctionExpression &function,
    const LogicalOperator &scan_source, const LogicalGet &get,
    NativePlan &plan, idx_t &output_index, string &error) {
    if (!StringUtil::CIEquals(function.function.name, "regexp_replace") ||
        function.children.size() != 3 ||
        function.return_type.id() != LogicalTypeId::VARCHAR) {
        error = "native delimited capture transform requires three-argument REGEXP_REPLACE returning VARCHAR";
        return false;
    }
    idx_t scan_index = 0;
    if (!TryResolveDirectVarcharTransformInput(
            *function.children[0], scan_source, get, scan_index, error)) {
        return false;
    }
    if (!StringType::GetCollation(function.children[0]->return_type).empty() ||
        !StringType::GetCollation(NativeScanColumnType(get, scan_index)).empty() ||
        !StringType::GetCollation(function.return_type).empty()) {
        error = "native delimited capture transform requires binary VARCHAR collation";
        return false;
    }
    for (idx_t constant_index = 1; constant_index < 3; constant_index++) {
        if (function.children[constant_index]->GetExpressionClass() !=
                ExpressionClass::BOUND_CONSTANT ||
            function.children[constant_index]->return_type.id() !=
                LogicalTypeId::VARCHAR) {
            error = "native delimited capture transform pattern and replacement must be non-null VARCHAR constants";
            return false;
        }
        auto &constant =
            function.children[constant_index]->Cast<BoundConstantExpression>();
        if (constant.value.IsNull() ||
            constant.value.type().id() != LogicalTypeId::VARCHAR) {
            error = "native delimited capture transform pattern and replacement must be non-null VARCHAR constants";
            return false;
        }
    }
    const auto pattern = function.children[1]
                             ->Cast<BoundConstantExpression>()
                             .value.GetValue<string>();
    const auto replacement = function.children[2]
                                 ->Cast<BoundConstantExpression>()
                                 .value.GetValue<string>();
    TqexDelimitedCaptureSpec capture_spec;
    if (!ParseAnchoredDelimitedCapture(pattern, replacement, capture_spec)) {
        error = "native delimited capture transform requires an anchored delimited-capture pattern and \\1 replacement";
        return false;
    }
    const bool is_default_url = IsDefaultUrlCaptureSpec(capture_spec);
    output_index = FindOrAddStringTransform(
        plan, scan_index,
        TQEX_STRING_TRANSFORM_URL_HOST_EXTRACT,
        LogicalType::VARCHAR, TQEX_BATCH_SCALAR_STRING,
        &capture_spec, is_default_url);
    return true;
}

namespace {

int SignedIntWidthRank(LogicalTypeId id) {
    switch (id) {
    case LogicalTypeId::TINYINT: return 1;
    case LogicalTypeId::SMALLINT: return 2;
    case LogicalTypeId::INTEGER: return 3;
    case LogicalTypeId::BIGINT: return 4;
    default: return 0;
    }
}

bool IsSupportedStringCasePredColumnType(const LogicalType &type) {
    switch (type.id()) {
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::DATE:
    case LogicalTypeId::TIMESTAMP:
        return true;
    default:
        return false;
    }
}

bool MapStringCaseComparisonOp(ExpressionType type, int32_t &out_op) {
    switch (type) {
    case ExpressionType::COMPARE_EQUAL: out_op = 0; return true;               // RP_EQ
    case ExpressionType::COMPARE_NOTEQUAL: out_op = 1; return true;            // RP_NE
    case ExpressionType::COMPARE_LESSTHAN: out_op = 2; return true;            // RP_LT
    case ExpressionType::COMPARE_LESSTHANOREQUALTO: out_op = 3; return true;   // RP_LE
    case ExpressionType::COMPARE_GREATERTHAN: out_op = 4; return true;         // RP_GT
    case ExpressionType::COMPARE_GREATERTHANOREQUALTO: out_op = 5; return true; // RP_GE
    default: return false;
    }
}

int32_t FlipStringCaseComparisonOp(int32_t op) {
    switch (op) {
    case 2: return 4; // LT <-> GT
    case 3: return 5; // LE <-> GE
    case 4: return 2; // GT <-> LT
    case 5: return 3; // GE <-> LE
    default: return op;
    }
}

bool TryUnwrapLosslessWideningCaseColumn(
    const Expression &expression, const LogicalOperator &scan_source,
    const LogicalGet &get, idx_t &scan_index, LogicalType &col_type) {
    const Expression *cur = &expression;
    while (cur && cur->GetExpressionClass() == ExpressionClass::BOUND_CAST) {
        const auto &cast = cur->Cast<BoundCastExpression>();
        if (cast.try_cast || !cast.child) {
            return false;
        }
        const int src_rank = SignedIntWidthRank(cast.child->return_type.id());
        const int dst_rank = SignedIntWidthRank(cur->return_type.id());
        if (src_rank == 0 || dst_rank == 0 || dst_rank < src_rank) {
            return false;
        }
        cur = cast.child.get();
    }
    if (!cur || cur->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF ||
        !IsSupportedStringCasePredColumnType(cur->return_type)) {
        return false;
    }
    string ignored;
    if (!TryResolveGroupedScanBinding(
            scan_source, cur->Cast<BoundColumnRefExpression>(), get,
            scan_index, ignored)) {
        return false;
    }
    const auto &physical_type = NativeScanColumnType(get, scan_index);
    if (physical_type != cur->return_type ||
        !IsSupportedStringCasePredColumnType(physical_type)) {
        return false;
    }
    col_type = physical_type;
    return true;
}

bool TryExtractStringCasePredConstant(
    const Expression &expression, const LogicalType &col_type,
    const LogicalType &cmp_type, int64_t &out_val) {
    const Expression *cur = &expression;
    while (cur && cur->GetExpressionClass() == ExpressionClass::BOUND_CAST) {
        const auto &cast = cur->Cast<BoundCastExpression>();
        if (cast.try_cast || !cast.child) {
            return false;
        }
        const int src_rank = SignedIntWidthRank(cast.child->return_type.id());
        const int dst_rank = SignedIntWidthRank(cur->return_type.id());
        if (src_rank == 0 || dst_rank == 0 || dst_rank < src_rank) {
            return false;
        }
        cur = cast.child.get();
    }
    if (!cur || cur->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
        return false;
    }
    const auto &constant = cur->Cast<BoundConstantExpression>();
    if (constant.value.IsNull() ||
        constant.value.type() != constant.return_type) {
        return false;
    }
    if (col_type.id() == LogicalTypeId::DATE) {
        if (cmp_type.id() != LogicalTypeId::DATE ||
            constant.return_type.id() != LogicalTypeId::DATE) {
            return false;
        }
        out_val = static_cast<int64_t>(constant.value.GetValue<date_t>().days);
        return true;
    }
    if (col_type.id() == LogicalTypeId::TIMESTAMP) {
        if (cmp_type.id() != LogicalTypeId::TIMESTAMP ||
            constant.return_type.id() != LogicalTypeId::TIMESTAMP) {
            return false;
        }
        out_val = constant.value.GetValue<timestamp_t>().value;
        return true;
    }
    const int col_rank = SignedIntWidthRank(col_type.id());
    const int cmp_rank = SignedIntWidthRank(cmp_type.id());
    if (col_rank == 0 || cmp_rank < col_rank) {
        return false;
    }
    return TryGetExactSignedIntegerConstant(constant, out_val);
}

bool TryParseStringCaseComparisonPair(
    const Expression &left, int32_t op, const Expression &right,
    const LogicalOperator &scan_source, const LogicalGet &get,
    NativeStringCasePredSpec &out_pred, string &error) {
    idx_t scan_index = 0;
    LogicalType col_type;
    int64_t cmp_val = 0;
    if (TryUnwrapLosslessWideningCaseColumn(left, scan_source, get, scan_index, col_type) &&
        TryExtractStringCasePredConstant(right, col_type, left.return_type, cmp_val)) {
        out_pred.input_index = scan_index;
        out_pred.op = op;
        out_pred.cmp_val = cmp_val;
        out_pred.column_type = col_type;
        return true;
    }
    if (TryUnwrapLosslessWideningCaseColumn(right, scan_source, get, scan_index, col_type) &&
        TryExtractStringCasePredConstant(left, col_type, right.return_type, cmp_val)) {
        out_pred.input_index = scan_index;
        out_pred.op = FlipStringCaseComparisonOp(op);
        out_pred.cmp_val = cmp_val;
        out_pred.column_type = col_type;
        return true;
    }
    error = "native string CASE WHEN term requires direct fixed column compared against non-null constant";
    return false;
}

bool CollectStringCasePredicates(
    const Expression &expr, const LogicalOperator &scan_source,
    const LogicalGet &get, vector<NativeStringCasePredSpec> &predicates,
    string &error) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_CONJUNCTION) {
        const auto &conj = expr.Cast<BoundConjunctionExpression>();
        if (conj.GetExpressionType() != ExpressionType::CONJUNCTION_AND ||
            conj.children.empty()) {
            error = "native string CASE WHEN supports only AND conjunctions";
            return false;
        }
        for (size_t i = 0; i < conj.children.size(); ++i) {
            if (!conj.children[i] ||
                !CollectStringCasePredicates(
                    *conj.children[i], scan_source, get, predicates, error)) {
                return false;
            }
        }
        return true;
    }
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_BETWEEN) {
        const auto &between = expr.Cast<BoundBetweenExpression>();
        if (!between.input || !between.lower || !between.upper) {
            error = "native string CASE WHEN BETWEEN is incomplete";
            return false;
        }
        if (predicates.size() + 2 > 4) {
            error = "native string CASE WHEN supports at most 4 predicates";
            return false;
        }
        idx_t scan_index = 0;
        LogicalType col_type;
        int64_t lower_val = 0;
        int64_t upper_val = 0;
        if (!TryUnwrapLosslessWideningCaseColumn(
                *between.input, scan_source, get, scan_index, col_type) ||
            !TryExtractStringCasePredConstant(
                *between.lower, col_type, between.input->return_type, lower_val) ||
            !TryExtractStringCasePredConstant(
                *between.upper, col_type, between.input->return_type, upper_val)) {
            error = "native string CASE WHEN BETWEEN requires direct fixed column and non-null constants";
            return false;
        }
        NativeStringCasePredSpec lo;
        lo.input_index = scan_index;
        lo.op = between.lower_inclusive ? 5 : 4; // RP_GE : RP_GT
        lo.cmp_val = lower_val;
        lo.column_type = col_type;
        NativeStringCasePredSpec hi;
        hi.input_index = scan_index;
        hi.op = between.upper_inclusive ? 3 : 2; // RP_LE : RP_LT
        hi.cmp_val = upper_val;
        hi.column_type = col_type;
        predicates.push_back(lo);
        predicates.push_back(hi);
        return true;
    }
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_COMPARISON) {
        error = "native string CASE WHEN terms must be scalar comparisons joined by AND";
        return false;
    }
    if (predicates.size() >= 4) {
        error = "native string CASE WHEN supports at most 4 predicates";
        return false;
    }
    const auto &comparison = expr.Cast<BoundComparisonExpression>();
    int32_t op = 0;
    if (!comparison.left || !comparison.right ||
        !MapStringCaseComparisonOp(comparison.GetExpressionType(), op)) {
        error = "native string CASE WHEN comparison operator is not supported";
        return false;
    }
    NativeStringCasePredSpec pred;
    if (!TryParseStringCaseComparisonPair(
            *comparison.left, op, *comparison.right, scan_source, get, pred, error)) {
        return false;
    }
    predicates.push_back(pred);
    return true;
}

bool TryResolveDirectBinaryVarcharCaseColumn(
    const Expression &expression, const LogicalOperator &scan_source,
    const LogicalGet &get, idx_t &scan_index, string &error) {
    if (expression.GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF ||
        expression.return_type.id() != LogicalTypeId::VARCHAR) {
        error = "native string CASE THEN must be a direct VARCHAR column";
        return false;
    }
    if (!StringType::GetCollation(expression.return_type).empty()) {
        error = "native string CASE THEN requires binary VARCHAR collation";
        return false;
    }
    auto &reference = expression.Cast<BoundColumnRefExpression>();
    if (!TryResolveGroupedScanBinding(scan_source, reference, get,
                                     scan_index, error)) {
        error = "native string CASE THEN is outside the native scan: " + error;
        return false;
    }
    const auto &physical_type = NativeScanColumnType(get, scan_index);
    if (physical_type.id() != LogicalTypeId::VARCHAR ||
        !StringType::GetCollation(physical_type).empty()) {
        error = "native string CASE THEN requires a binary VARCHAR scan column";
        return false;
    }
    return true;
}

} // namespace

bool TryLowerStringCaseKey(
    const Expression &expression, const LogicalOperator &scan_source,
    const LogicalGet &get, NativePlan &expression_plan,
    NativeGroupedKeySpec &key_spec, string &error) {
    if (expression.GetExpressionClass() != ExpressionClass::BOUND_CASE ||
        expression.return_type.id() != LogicalTypeId::VARCHAR ||
        !StringType::GetCollation(expression.return_type).empty()) {
        error = "native string CASE group key must be an exact binary VARCHAR CASE";
        return false;
    }
    if (expression_plan.string_case) {
        error = "native grouped plan supports exactly one string CASE key";
        return false;
    }
    if (!expression_plan.string_transforms.empty()) {
        error = "native string CASE cannot be combined with another derived grouped-key family";
        return false;
    }

    auto &case_expression = expression.Cast<BoundCaseExpression>();
    if (case_expression.case_checks.size() != 1 ||
        !case_expression.else_expr) {
        error = "native string CASE requires exactly one WHEN branch and one ELSE";
        return false;
    }
    auto &check = case_expression.case_checks[0];
    if (!check.when_expr || !check.then_expr) {
        error = "native string CASE branch is incomplete";
        return false;
    }

    vector<NativeStringCasePredSpec> predicates;
    if (!CollectStringCasePredicates(
            *check.when_expr, scan_source, get, predicates, error)) {
        return false;
    }
    if (predicates.empty() || predicates.size() > 4) {
        error = "native string CASE WHEN requires 1 to 4 AND predicates";
        return false;
    }

    idx_t source_str_index = 0;
    if (!TryResolveDirectBinaryVarcharCaseColumn(
            *check.then_expr, scan_source, get, source_str_index, error)) {
        return false;
    }
    if (case_expression.else_expr->GetExpressionClass() !=
            ExpressionClass::BOUND_CONSTANT ||
        case_expression.else_expr->return_type.id() !=
            LogicalTypeId::VARCHAR ||
        !StringType::GetCollation(case_expression.else_expr->return_type).empty()) {
        error = "native string CASE ELSE must be a non-null binary VARCHAR constant";
        return false;
    }
    auto &else_constant =
        case_expression.else_expr->Cast<BoundConstantExpression>();
    if (else_constant.value.IsNull() ||
        else_constant.value.type().id() != LogicalTypeId::VARCHAR) {
        error = "native string CASE ELSE must be a non-null binary VARCHAR constant";
        return false;
    }
    const string else_literal = else_constant.value.GetValue<string>();
    if (else_literal.size() > 256) {
        error = "native string CASE ELSE literal exceeds 256-byte limit";
        return false;
    }

    const bool is_legacy_zero_empty_pair =
        predicates.size() == 2 &&
        predicates[0].input_index != predicates[1].input_index &&
        predicates[0].op == 0 && predicates[0].cmp_val == 0 &&
        predicates[1].op == 0 && predicates[1].cmp_val == 0 &&
        IsSignedFixedWidthInteger(predicates[0].column_type) &&
        IsSignedFixedWidthInteger(predicates[1].column_type) &&
        else_literal.empty();

    auto case_spec = make_uniq<NativeStringCaseSpec>();
    case_spec->cond_left_input_index = predicates[0].input_index;
    case_spec->cond_right_input_index =
        predicates.size() >= 2 ? predicates[1].input_index : predicates[0].input_index;
    case_spec->source_input_index = source_str_index;
    case_spec->predicates = std::move(predicates);
    case_spec->else_literal = else_literal;
    case_spec->is_legacy_zero_empty_pair = is_legacy_zero_empty_pair;

    if (is_legacy_zero_empty_pair) {
        const idx_t first_condition_index = case_spec->cond_left_input_index;
        const idx_t second_condition_index = case_spec->cond_right_input_index;
        const auto instruction_offset =
            expression_plan.expression_instructions.size();
        const auto find_or_add_input = [&](idx_t scan_index) -> idx_t {
            for (idx_t index = 0;
                 index < expression_plan.expression_input_indices.size();
                 ++index) {
                if (expression_plan.expression_input_indices[index] ==
                    scan_index) {
                    return index;
                }
            }
            expression_plan.expression_input_indices.push_back(scan_index);
            const auto scalar_type =
                NativeScanColumnType(get, scan_index).id() ==
                        LogicalTypeId::BIGINT
                    ? TQEX_BATCH_SCALAR_INT64
                    : TQEX_BATCH_SCALAR_INT32;
            expression_plan.expression_input_scalar_types.push_back(
                scalar_type);
            return expression_plan.expression_input_indices.size() - 1;
        };
        const auto append_zero_comparison = [&](idx_t scan_index) {
            tqex_expression_instruction column {};
            column.opcode = TQEX_EXPRESSION_OPCODE_COLUMN;
            column.result_type =
                NativeScanColumnType(get, scan_index).id() ==
                        LogicalTypeId::BIGINT
                    ? TQEX_EXPRESSION_SCALAR_INT64
                    : TQEX_EXPRESSION_SCALAR_INT32;
            column.input_index = NumericCast<int32_t>(
                find_or_add_input(scan_index));
            expression_plan.expression_instructions.push_back(column);
            tqex_expression_instruction zero {};
            zero.opcode = TQEX_EXPRESSION_OPCODE_CONSTANT;
            zero.result_type = column.result_type;
            zero.int64_value = 0;
            expression_plan.expression_instructions.push_back(zero);
            tqex_expression_instruction equals {};
            equals.opcode = TQEX_EXPRESSION_OPCODE_EQUAL;
            equals.result_type = TQEX_EXPRESSION_SCALAR_BOOL;
            expression_plan.expression_instructions.push_back(equals);
        };
        append_zero_comparison(first_condition_index);
        append_zero_comparison(second_condition_index);
        tqex_expression_instruction conjunction_instruction {};
        conjunction_instruction.opcode = TQEX_EXPRESSION_OPCODE_AND;
        conjunction_instruction.result_type = TQEX_EXPRESSION_SCALAR_BOOL;
        expression_plan.expression_instructions.push_back(
            conjunction_instruction);
        tqex_expression_output_spec condition_output {};
        condition_output.instruction_offset =
            NumericCast<int64_t>(instruction_offset);
        condition_output.instruction_count = NumericCast<int64_t>(
            expression_plan.expression_instructions.size() -
            instruction_offset);
        condition_output.result_type = TQEX_EXPRESSION_SCALAR_BOOL;
        expression_plan.expression_outputs.push_back(condition_output);
        case_spec->condition_output_index =
            expression_plan.runtime_input_count++;
        expression_plan.expression_output_indices.push_back(
            case_spec->condition_output_index);
    } else {
        case_spec->condition_output_index = DConstants::INVALID_INDEX;
    }
    case_spec->output_index = expression_plan.runtime_input_count++;
    key_spec.runtime_source_index = case_spec->output_index;
    key_spec.logical_type = LogicalType::VARCHAR;
    key_spec.dictionary_kind =
        NativeGroupedKeySpec::DictionaryKind::STRING_CASE;
    key_spec.dictionary_source_index = source_str_index;
    expression_plan.string_case = std::move(case_spec);
    return true;
}

bool AppendNativeStringFilter(const TableFilter &filter, idx_t filter_column,
                              NativePlan &plan, string &error) {
    if (filter.filter_type == TableFilterType::OPTIONAL_FILTER) {
        // Optional dynamic filters are performance hints only.
        return true;
    }
    if (filter.filter_type == TableFilterType::CONJUNCTION_AND) {
        auto &conjunction = filter.Cast<ConjunctionAndFilter>();
        if (conjunction.child_filters.empty()) {
            error = "native VARCHAR filter conjunction is empty";
            return false;
        }
        for (auto &child : conjunction.child_filters) {
            if (!AppendNativeStringFilter(*child, filter_column, plan, error)) {
                return false;
            }
        }
        return true;
    }
    if (filter.filter_type == TableFilterType::CONJUNCTION_OR) {
        error = "native VARCHAR OR filter is not implemented";
        return false;
    }
    if (filter.filter_type == TableFilterType::CONSTANT_COMPARISON) {
        auto &constant_filter = filter.Cast<ConstantFilter>();
        if (constant_filter.constant.IsNull()) {
            error = "native VARCHAR constant comparison requires a non-null literal";
            return false;
        }
        int32_t compare_kind = 0;
        if (!TryMapFilterComparison(constant_filter.comparison_type, compare_kind) ||
            (compare_kind != TQEX_FILTER_COMPARE_EQ && compare_kind != TQEX_FILTER_COMPARE_NE)) {
            error = "native VARCHAR constant comparison only supports equality or inequality";
            return false;
        }
        const auto literal_text =
            constant_filter.constant.DefaultCastAs(LogicalType::VARCHAR).GetValue<string>();
        NativeStringFilterSpec spec;
        spec.input_index = filter_column;
        spec.kind = compare_kind == TQEX_FILTER_COMPARE_EQ ? TQEX_STRING_PREDICATE_EQ
                                                           : TQEX_STRING_PREDICATE_NE;
        spec.like_kind = 0;
        spec.negate = 0;
        spec.literal.assign(literal_text.begin(), literal_text.end());
        plan.string_filters.push_back(std::move(spec));
        return true;
    }
    if (filter.filter_type != TableFilterType::EXPRESSION_FILTER) {
        error = "native VARCHAR filter kind is not implemented";
        return false;
    }
    auto &expression_filter = filter.Cast<ExpressionFilter>();
    if (!expression_filter.expr) {
        error = "native VARCHAR filter expression is missing";
        return false;
    }
    const Expression *predicate_expression = expression_filter.expr.get();
    int32_t negate = 0;
    if (predicate_expression->GetExpressionClass() ==
        ExpressionClass::BOUND_OPERATOR) {
        auto &operator_expression =
            predicate_expression->Cast<BoundOperatorExpression>();
        if (operator_expression.GetExpressionType() !=
                ExpressionType::OPERATOR_NOT ||
            operator_expression.children.size() != 1 ||
            operator_expression.return_type.id() != LogicalTypeId::BOOLEAN) {
            error = "native VARCHAR NOT filter requires one positive contains child";
            return false;
        }
        predicate_expression = operator_expression.children[0].get();
        negate = 1;
    }
    if (predicate_expression->GetExpressionClass() !=
        ExpressionClass::BOUND_FUNCTION) {
        error = "native VARCHAR filter expression is not a contains function";
        return false;
    }
    auto &function = predicate_expression->Cast<BoundFunctionExpression>();
    if ((function.function.name == "~~" ||
         function.function.name == "!~~") &&
        function.children.size() == 2 &&
        function.return_type.id() == LogicalTypeId::BOOLEAN &&
        function.children[0]->GetExpressionClass() ==
            ExpressionClass::BOUND_REF &&
        function.children[1]->GetExpressionClass() ==
            ExpressionClass::BOUND_CONSTANT) {
        auto &column =
            function.children[0]->Cast<BoundReferenceExpression>();
        auto &literal =
            function.children[1]->Cast<BoundConstantExpression>();
        if (column.index != 0 ||
            column.return_type.id() != LogicalTypeId::VARCHAR ||
            literal.value.IsNull() ||
            literal.return_type.id() != LogicalTypeId::VARCHAR) {
            error = "native VARCHAR LIKE table filter requires one direct column and a non-null pattern";
            return false;
        }
        const auto pattern = literal.value.GetValue<string>();
        if (pattern.find('_') != string::npos) {
            error = "native VARCHAR LIKE ordered-segments does not support underscore wildcards";
            return false;
        }
        NativeStringFilterSpec spec;
        spec.input_index = filter_column;
        spec.kind = TQEX_STRING_PREDICATE_LIKE;
        spec.like_kind = TQEX_STRING_LIKE_ORDERED_SEGMENTS;
        spec.negate = function.function.name == "!~~" ? 1 : 0;
        spec.literal.assign(pattern.begin(), pattern.end());
        plan.string_filters.push_back(std::move(spec));
        return true;
    }
    if ((function.function.name == "suffix" ||
         function.function.name == "prefix") &&
        function.children.size() == 2 &&
        function.return_type.id() == LogicalTypeId::BOOLEAN &&
        function.children[0]->GetExpressionClass() ==
            ExpressionClass::BOUND_REF &&
        function.children[1]->GetExpressionClass() ==
            ExpressionClass::BOUND_CONSTANT) {
        auto &column =
            function.children[0]->Cast<BoundReferenceExpression>();
        auto &literal =
            function.children[1]->Cast<BoundConstantExpression>();
        if (column.index != 0 ||
            column.return_type.id() != LogicalTypeId::VARCHAR ||
            literal.value.IsNull() ||
            literal.return_type.id() != LogicalTypeId::VARCHAR) {
            error = "native VARCHAR prefix/suffix requires one direct column and a non-null literal";
            return false;
        }
        NativeStringFilterSpec spec;
        spec.input_index = filter_column;
        spec.kind = TQEX_STRING_PREDICATE_LIKE;
        spec.like_kind = function.function.name == "suffix"
                             ? TQEX_STRING_LIKE_SUFFIX
                             : TQEX_STRING_LIKE_PREFIX;
        spec.negate = negate;
        const auto literal_text = literal.value.GetValue<string>();
        spec.literal.assign(literal_text.begin(), literal_text.end());
        plan.string_filters.push_back(std::move(spec));
        return true;
    }
    if (function.children.size() != 2 || function.function.name != "contains" ||
        function.return_type.id() != LogicalTypeId::BOOLEAN ||
        function.children[0]->GetExpressionClass() !=
            ExpressionClass::BOUND_REF ||
        function.children[1]->GetExpressionClass() !=
            ExpressionClass::BOUND_CONSTANT) {
        error = "native VARCHAR function is not implemented: " + function.function.name;
        return false;
    }
    auto &column = function.children[0]->Cast<BoundReferenceExpression>();
    auto &literal = function.children[1]->Cast<BoundConstantExpression>();
    if (column.index != 0 ||
        column.return_type.id() != LogicalTypeId::VARCHAR) {
        error = "native contains filter requires its direct VARCHAR table-filter column";
        return false;
    }
    if (literal.value.IsNull() ||
        literal.return_type.id() != LogicalTypeId::VARCHAR) {
        error = "native contains filter requires a non-null literal";
        return false;
    }
    const auto literal_text =
        literal.value.GetValue<string>();
    NativeStringFilterSpec spec;
    spec.input_index = filter_column;
    spec.kind = TQEX_STRING_PREDICATE_LIKE;
    spec.like_kind = TQEX_STRING_LIKE_CONTAINS;
    spec.negate = negate;
    spec.literal.assign(literal_text.begin(), literal_text.end());
    plan.string_filters.push_back(std::move(spec));
    return true;
}

} // namespace native_plan_detail
} // namespace tqex
} // namespace duckdb
