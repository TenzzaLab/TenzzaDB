// SPDX-License-Identifier: Apache-2.0
// Resident cache lifecycle, prewarm builders, and cache keys.
#include "runtime/exec_internal.hpp"
#include "storage/storage_source_factory.hpp"

namespace duckdb {
namespace tqex {
namespace exec_detail {

mutex resident_ungrouped_cache_lock;
// Deliberately raw: device tensors must be released while their owning
// connection/backend is alive. A process-static smart pointer can run after
// the device caching allocator has shut down and crash on program exit.
ResidentUngroupedCacheEntry *resident_ungrouped_cache = nullptr;

mutex resident_joined_aggregate_cache_lock;
ResidentJoinedAggregateCacheEntry *resident_joined_aggregate_cache = nullptr;

mutex resident_stage_graph_cache_lock;
ResidentStageGraphCacheEntry *resident_stage_graph_cache = nullptr;

void ReleaseFilteredResidentInput(CachedResidentBatch &item,
                                  NativeAggregateBackend *backend) {
    if (!item.filtered_input) {
        return;
    }
    item.filtered_input->prepared_count_window.reset();
    item.filtered_input->prepared_multi_count_window.reset();
    item.filtered_input->reservation.Reset();
    if (backend && item.filtered_input->batch) {
        backend->DestroyBatch(item.filtered_input->batch);
    }
    item.filtered_input->batch = nullptr;
    item.filtered_input.reset();
}

void DestroyResidentStageGraphCache() {
    delete resident_stage_graph_cache;
    resident_stage_graph_cache = nullptr;
}

void DestroyResidentUngroupedCache() {
    delete resident_ungrouped_cache;
    resident_ungrouped_cache = nullptr;
}

void DestroyResidentJoinedAggregateCache() {
    delete resident_joined_aggregate_cache;
    resident_joined_aggregate_cache = nullptr;
}

bool IsUngroupedResidentCacheShape(const NativePlan &plan) {
    const auto ungrouped =
        plan.kind == NativePlanKind::UNGROUPED_AGGREGATE_SCAN && plan.scan &&
        plan.aggregate_backend && !plan.aggregates.empty() &&
        plan.expression_instructions.empty();
    return ungrouped || CanUseOrderedResidentCache(plan) ||
           CanUseGroupedResidentCache(plan) || CanUseFilteredResidentCache(plan);
}

bool CanUseUngroupedResidentCache(ClientContext &context,
                                  const NativePlan &plan) {
    if (ScanFiltersPushed(plan) || !IsUngroupedResidentCacheShape(plan) ||
        !context.transaction.IsAutoCommit() ||
        plan.scan->function.name != "seq_scan" || !plan.scan->bind_data) {
        return false;
    }
    auto &bind_data = plan.scan->bind_data->Cast<TableScanBindData>();
    if (!bind_data.table.IsDuckTable() || bind_data.table.deleted ||
        !bind_data.table.ParentCatalog().GetAttached().IsReadOnly() ||
        !bind_data.table.ParentCatalog().GetCatalogVersion(context).IsValid()) {
        return false;
    }
    return bind_data.table.Cast<DuckTableEntry>().GetStorage().IsRoot();
}

void AppendResidentDictionaryDomains(
    string &key,
    const vector<unique_ptr<NativeVarcharDictionaryExecutionRequest>>
        &requests) {
    for (const auto &runtime : requests) {
        if (!runtime || !runtime->eligible || !runtime->handle.Valid()) {
            key += "|dictionary=unavailable";
            continue;
        }
        const auto &request = runtime->request;
        const auto &cache_key = runtime->key;
        key += "|dictionary_request=" +
               std::to_string(static_cast<uint32_t>(request.scan_kind));
        key += ":stage=" + std::to_string(request.stage_id);
        key += ":output=" + std::to_string(request.output_source);
        key += ":rowid=" + std::to_string(request.rowid_source);
        key += ":raw=" + std::to_string(request.requires_raw_varchar ? 1 : 0);
        key += ":selected_decode=" +
               std::to_string(request.selected_decode_only ? 1 : 0);
        key += ":category_transform=" +
               std::to_string(request.category_transform_only ? 1 : 0);
        for (auto component : cache_key.physical_column_path) {
            key += ":physical=" + std::to_string(component);
        }
        key += ":type=" + cache_key.logical_type;
        key += ":collation=" + cache_key.collation;
        key += ":dictionary_abi=" +
               std::to_string(cache_key.dictionary_abi_version);
        key += ":code_semantics=" +
               std::to_string(cache_key.code_semantics_version);
        key += ":domain_id=" +
               std::to_string(runtime->handle.DictionaryId());
        key += ":cardinality=" +
               std::to_string(runtime->handle.Cardinality());
        key += ":semantics=" +
               std::to_string(runtime->handle.Semantics());
        key += ":domain_device=" +
               std::to_string(runtime->handle.DeviceIndex());
    }
}

string UngroupedResidentCacheKey(
    ClientContext &context, const NativePlan &plan,
    const vector<unique_ptr<NativeVarcharDictionaryExecutionRequest>>
        &dictionary_requests,
    const GroupedTopNPipelineQualification &pipeline) {
    auto &bind_data = plan.scan->bind_data->Cast<TableScanBindData>();
    auto &table = bind_data.table;
    auto &storage = table.Cast<DuckTableEntry>().GetStorage();
    const auto catalog_version =
        table.ParentCatalog().GetCatalogVersion(context);
    string key = "catalog=" +
                 std::to_string(table.ParentCatalog().GetOid());
    key += ":version=" + std::to_string(catalog_version.GetIndex());
    key += ":table=" + std::to_string(table.oid);
    key += ":timestamp=" + std::to_string(table.timestamp.load());
    key += ":storage=" +
           std::to_string(reinterpret_cast<uintptr_t>(&storage));
    key += "|device=" + std::to_string(plan.aggregate_backend.Metadata()->DeviceIndex());
    key += "|module=" +
           std::to_string(plan.aggregate_backend.Metadata()->ModuleIdentity());
    key += "|library=" + plan.aggregate_backend.Metadata()->Path();
    key += "|kind=" + std::to_string(static_cast<int>(plan.kind));
    key += "|runtime_inputs=" + std::to_string(plan.runtime_input_count);
    for (idx_t index = 0; index < plan.scan->column_ids.size(); index++) {
        key += "|column=" +
               std::to_string(plan.scan->column_ids[index].GetPrimaryIndex());
        if (index < plan.scan->output_types.size()) {
            key += ":" + plan.scan->output_types[index].ToString();
        }
    }
    vector<int32_t> active_scalar_types(plan.scan->output_types.size(), -1);
    for (const auto &aggregate : plan.aggregates) {
        if (aggregate.backend_spec.input_index >= 0) {
            active_scalar_types[NumericCast<idx_t>(
                aggregate.backend_spec.input_index)] =
                aggregate.string_distinct
                    ? TQEX_BATCH_SCALAR_STRING
                    : aggregate.backend_spec.scalar_type;
        }
        if (aggregate.decimal_rhs_input_index >= 0) {
            active_scalar_types[NumericCast<idx_t>(
                aggregate.decimal_rhs_input_index)] =
                TQEX_BATCH_SCALAR_INT64;
        }
    }
    for (idx_t index = 0; index < plan.filter_input_indices.size(); index++) {
        active_scalar_types[plan.filter_input_indices[index]] =
            plan.filter_input_scalar_types[index];
    }
    for (idx_t index = 0; index < plan.expression_input_indices.size();
         index++) {
        active_scalar_types[plan.expression_input_indices[index]] =
            plan.expression_input_scalar_types[index];
    }
    for (const auto &filter : plan.string_filters) {
        active_scalar_types[filter.input_index] = TQEX_BATCH_SCALAR_STRING;
    }
    for (idx_t index = 0; index < active_scalar_types.size(); index++) {
        if (active_scalar_types[index] >= 0) {
            key += "|active=" + std::to_string(index) + ":" +
                   std::to_string(active_scalar_types[index]);
        }
    }
    for (const auto &transform : plan.string_transforms) {
        key += "|string_transform=" +
               std::to_string(transform.input_index) + ":" +
               std::to_string(transform.output_index) + ":" +
               std::to_string(transform.kind) + ":" +
               std::to_string(transform.output_scalar_type);
    }
    AppendResidentDictionaryDomains(key, dictionary_requests);
    // A projection may need raw columns that are not predicate inputs. Keep
    // those sources in the identity while allowing predicate constants to vary.
    if (plan.kind == NativePlanKind::FILTERED_SCAN) {
        for (auto source : plan.filtered_output_sources) {
            key += "|filtered_output=" + std::to_string(source);
        }
    }
    if (plan.kind == NativePlanKind::ORDERED_FILTERED_SCAN) {
        key += "|ordered_persistent=" +
               std::to_string(CanUseOrderedPersistentTopN(plan) ? 1 : 0);
        for (const auto &sort : plan.ordered_sort_keys) {
            key += "|ordered_source=" + std::to_string(sort.source_index) +
                   ":" + sort.type.ToString();
        }
        for (auto source : plan.ordered_output_sources) {
            key += "|ordered_output=" + std::to_string(source);
        }
    }
    if (pipeline.eligible) {
        key += pipeline.cache_suffix;
    }
    return key;
}

bool IsJoinedAggregateResidentCacheShape(const NativePlan &plan) {
    if (plan.kind !=
            NativePlanKind::PERSISTENT_JOIN_UNGROUPED_DECIMAL_AGGREGATE ||
        !plan.join || plan.join->strategy != NativeJoinStrategy::PERSISTENT ||
        !plan.join->build_scan || !plan.join->probe_scan ||
        !plan.aggregate_backend || plan.post_aggregate_ratios.size() > 1 ||
        plan.joined_decimal_aggregates.empty() ||
        (plan.post_aggregate_ratios.empty() &&
         plan.joined_decimal_aggregates.size() != 1) ||
        plan.join->build_payload_sources.empty() ||
        plan.join->probe_payload_sources.empty()) {
        return false;
    }
    for (auto build_source : plan.join->build_payload_sources) {
        if (build_source >= plan.join->build_scan->output_types.size()) {
            return false;
        }
    }
    for (auto probe_source : plan.join->probe_payload_sources) {
        if (probe_source >= plan.join->probe_scan->output_types.size()) {
            return false;
        }
    }
    return true;
}

bool CanUseJoinedAggregateResidentCache(ClientContext &context,
                                        const NativePlan &plan) {
    if (ScanFiltersPushed(plan) || !IsJoinedAggregateResidentCacheShape(plan) ||
        !context.transaction.IsAutoCommit()) {
        return false;
    }
    const NativeScanSpec *scans[] = {plan.join->build_scan.get(),
                                     plan.join->probe_scan.get()};
    for (auto scan : scans) {
        if (!scan || scan->function.name != "seq_scan" || !scan->bind_data) {
            return false;
        }
        auto &bind = scan->bind_data->Cast<TableScanBindData>();
        if (!bind.table.ParentCatalog().GetAttached().IsReadOnly()) {
            return false;
        }
    }
    return true;
}

void AppendJoinedAggregateScanCacheKey(string &key, const char *label,
                                       const NativeScanSpec &scan) {
    auto &bind = scan.bind_data->Cast<TableScanBindData>();
    key += "|" + string(label) + "_table=" +
           std::to_string(reinterpret_cast<uintptr_t>(&bind.table));
    for (idx_t index = 0; index < scan.column_ids.size(); ++index) {
        key += ":column=" +
               std::to_string(scan.column_ids[index].GetPrimaryIndex());
        if (index < scan.output_types.size()) {
            key += ":type=" + scan.output_types[index].ToString();
        }
    }
}

string JoinedAggregateResidentCacheKey(const NativePlan &plan) {
    string key = "persistent_joined_aggregate";
    key += "|device=" +
           std::to_string(plan.aggregate_backend.Metadata()->DeviceIndex());
    key += "|library=" + plan.aggregate_backend.Metadata()->Path();
    AppendJoinedAggregateScanCacheKey(key, "build", *plan.join->build_scan);
    AppendJoinedAggregateScanCacheKey(key, "probe", *plan.join->probe_scan);
    const vector<idx_t> *sources[] = {
        &plan.join->build_key_sources, &plan.join->build_payload_sources,
        &plan.join->probe_key_sources, &plan.join->probe_payload_sources};
    const char *source_labels[] = {"build_key", "build_payload",
                                   "probe_key", "probe_payload"};
    for (idx_t group = 0; group < 4; ++group) {
        for (auto source : *sources[group]) {
            key += "|" + string(source_labels[group]) + "=" +
                   std::to_string(source);
        }
    }
    key += "|filter_root=" + std::to_string(plan.filter_root_index);
    key += "|join_kind=" +
           std::to_string(static_cast<uint32_t>(plan.join->kind));
    key += "|join_strategy=" +
           std::to_string(static_cast<uint32_t>(plan.join->strategy));
    key += "|max_build_rows=" +
           std::to_string(plan.join->max_build_rows);
    for (auto scalar_type : plan.join->key_scalar_types) {
        key += "|key_scalar=" + std::to_string(scalar_type);
    }
    for (const auto &clause : plan.filter_clauses) {
        key += "|filter=" + std::to_string(clause.kind) + ":" +
               std::to_string(clause.column_index) + ":" +
               std::to_string(clause.compare_kind) + ":" +
               std::to_string(clause.scalar_type) + ":" +
               std::to_string(clause.left_index) + ":" +
               std::to_string(clause.right_index) + ":" +
               clause.scalar_value.ToString();
        for (const auto &value : clause.in_values) {
            key += ":in=" + value.ToString();
        }
    }
    for (const auto &predicate : plan.joined_string_bools) {
        key += "|joined_string=" +
               std::to_string(predicate.joined_input_index) + ":" +
               std::to_string(predicate.predicate.kind) + ":" +
               std::to_string(predicate.predicate.like_kind) + ":" +
               std::to_string(predicate.predicate.negate);
        for (auto byte : predicate.predicate.literal) {
            key += ":b" + std::to_string(byte);
        }
    }
    for (const auto &aggregate : plan.joined_decimal_aggregates) {
        key += "|joined_decimal=" +
               std::to_string(aggregate.lhs_input_index) + ":" +
               std::to_string(aggregate.rhs_input_index) + ":" +
               std::to_string(aggregate.lhs_multiplier) + ":" +
               std::to_string(aggregate.lhs_offset) + ":" +
               std::to_string(aggregate.rhs_multiplier) + ":" +
               std::to_string(aggregate.rhs_offset) + ":" +
               std::to_string(aggregate.predicate_bool_index) + ":" +
               std::to_string(aggregate.decimal_spec.lhs_scale) + ":" +
               std::to_string(aggregate.decimal_spec.rhs_scale) + ":" +
               std::to_string(aggregate.decimal_spec.product_width) + ":" +
               std::to_string(aggregate.decimal_spec.product_scale) + ":" +
               std::to_string(aggregate.decimal_spec.aggregate_width) + ":" +
               std::to_string(aggregate.decimal_spec.aggregate_scale);
    }
    for (const auto &instruction : plan.joined_expression_instructions) {
        key += "|joined_expr=" + std::to_string(instruction.opcode) + ":" +
               std::to_string(instruction.result_type) + ":" +
               std::to_string(instruction.input_index) + ":" +
               std::to_string(instruction.is_null) + ":" +
               std::to_string(instruction.int64_value) + ":" +
               std::to_string(instruction.double_value);
    }
    for (const auto &output : plan.joined_expression_outputs) {
        key += "|joined_expr_out=" +
               std::to_string(output.instruction_offset) + ":" +
               std::to_string(output.instruction_count) + ":" +
               std::to_string(output.result_type);
    }
    for (auto input : plan.joined_expression_value_inputs) {
        key += "|joined_expr_value=" + std::to_string(input);
    }
    for (auto input : plan.joined_expression_bool_inputs) {
        key += "|joined_expr_bool=" + std::to_string(input);
    }
    return key;
}

bool CanUseStageGraphResidentCache(ClientContext &context,
                                   const NativePlan &plan) {
    if (ScanFiltersPushed(plan) ||
        plan.kind != NativePlanKind::STAGE_GRAPH || !plan.stage_graph ||
        !plan.aggregate_backend ||
        !context.transaction.IsAutoCommit() ||
        plan.stage_scan_runtime_specs.empty()) {
        return false;
    }
    for (const auto &runtime : plan.stage_scan_runtime_specs) {
        if (!runtime.scan || runtime.scan->function.name != "seq_scan" ||
            !runtime.scan->bind_data) {
            return false;
        }
        auto &bind = runtime.scan->bind_data->Cast<TableScanBindData>();
        if (!bind.table.ParentCatalog().GetAttached().IsReadOnly()) {
            return false;
        }
    }
    return true;
}

string StageGraphResidentCacheKey(const NativePlan &plan) {
    string key = "nodes=" +
                 std::to_string(plan.stage_graph->Nodes().size());
    for (const auto &node : plan.stage_graph->Nodes()) {
        key += ":node=" + std::to_string(node.id) + ":" +
               std::to_string(static_cast<uint32_t>(node.kind));
        for (auto dependency : node.data_dependencies) {
            key += ":d=" + std::to_string(dependency);
        }
        for (auto state : node.state_dependencies) {
            key += ":s=" + std::to_string(state);
        }
    }
    key += "|device=" +
           std::to_string(plan.aggregate_backend.Metadata()->DeviceIndex());
    key += "|library=" + plan.aggregate_backend.Metadata()->Path();
    for (const auto &runtime : plan.stage_scan_runtime_specs) {
        auto &scan = *runtime.scan;
        auto &bind = scan.bind_data->Cast<TableScanBindData>();
        key += "|stage=" + std::to_string(runtime.stage_id);
        key += ":table=" + std::to_string(
            reinterpret_cast<uintptr_t>(&bind.table));
        key += ":outputs=" + std::to_string(runtime.output_slots.size());
        for (idx_t index = 0; index < runtime.output_sources.size(); ++index) {
            const auto source = runtime.output_sources[index];
            key += ":source=" + std::to_string(source);
            key += ":column=" + std::to_string(
                scan.column_ids[source].GetPrimaryIndex());
            key += ":type=" + scan.output_types[source].ToString();
            key += ":slot=" + std::to_string(runtime.output_slots[index]);
        }
    }
    return key;
}

bool FilteredResidentInputRequested() {
    const auto *value = std::getenv("TQEX_FILTERED_RESIDENT_INPUT");
    if (!value || !*value) {
        return true;
    }
    if (std::strcmp(value, "0") == 0 || std::strcmp(value, "off") == 0 ||
        std::strcmp(value, "false") == 0) {
        return false;
    }
    return true;
}

bool PlanHasResidentPredicates(const NativePlan &plan) {
    return plan.filter_program || !plan.filter_clauses.empty() ||
        !plan.filter_input_indices.empty() || !plan.string_filters.empty() ||
        !plan.string_filter_programs.empty();
}

const char *FilteredResidentInputRejection(
    const NativePlan &plan, bool allow_string_predicates, bool has_case_key,
    bool has_key_transforms, bool allow_case_key) {
    if (plan.kind != NativePlanKind::GROUPED_AGGREGATE_SCAN || plan.stage_graph) {
        return "NOT_GROUPED_AGGREGATE";
    }
    if (has_case_key && !allow_case_key) {
        return "CASE_KEY_PRODUCER";
    }
    if (has_key_transforms) {
        return "KEY_TRANSFORM_PRODUCER";
    }
    if (plan.fused_expression_program) {
        return "FUSED_EXPRESSION_PROGRAM";
    }
    if (!has_case_key &&
        (plan.expression_program || plan.joined_expression_program ||
         !plan.expression_instructions.empty() ||
         !plan.expression_outputs.empty() ||
         !plan.stage_expression_programs.empty())) {
        return "ROW_EXPRESSIONS";
    }
    if (!allow_string_predicates &&
        (!plan.string_filters.empty() || !plan.string_filter_programs.empty())) {
        return "STRING_PREDICATE";
    }
    if ((!has_case_key && plan.string_case_program) ||
        !plan.string_transforms.empty()) {
        return "STRING_TRANSFORM";
    }
    if ((!plan.filter_program || plan.filter_clauses.empty()) &&
        plan.string_filters.empty()) {
        return "NO_LITERAL_PREDICATE";
    }
    return nullptr;
}

bool CanUseOrderedPersistentResidentCache(const NativePlan &plan) {
    if (ScanFiltersPushed(plan) || !CanUseOrderedPersistentTopN(plan) || !plan.scan ||
        !plan.scan->bind_data || !plan.aggregate_backend ||
        plan.aggregate_backend.Metadata()->DeviceIndex() < 0 ||
        !plan.aggregate_backend->SupportsRowTopNDictionaryBinding() ||
        !plan.expression_instructions.empty() || plan.expression_program ||
        plan.fused_expression_program || !plan.string_transforms.empty() ||
        plan.string_case || plan.varchar_dictionary_requests.empty()) {
        return false;
    }
    auto &bind = plan.scan->bind_data->Cast<TableScanBindData>();
    return bind.table.IsDuckTable() &&
           bind.table.GetStorage().GetTotalRows() <=
               NATIVE_ORDERED_STRING_MORSEL_ROWS;
}

bool CanUseFilteredResidentCache(const NativePlan &plan) {
    if (ScanFiltersPushed(plan) ||
        plan.kind != NativePlanKind::FILTERED_SCAN || !plan.scan ||
        !plan.scan->bind_data || !plan.aggregate_backend ||
        plan.aggregate_backend.Metadata()->DeviceIndex() < 0 ||
        !plan.expression_instructions.empty() || !plan.string_filters.empty() ||
        !plan.string_transforms.empty() || plan.string_case ||
        !plan.varchar_dictionary_requests.empty() ||
        plan.filtered_output_sources.empty()) {
        return false;
    }
    for (const auto &type : plan.scan->output_types) {
        int32_t scalar_type = 0;
        if (!TryMapBatchScalarType(type, scalar_type) ||
            scalar_type == TQEX_BATCH_SCALAR_STRING) {
            return false;
        }
    }
    auto &bind = plan.scan->bind_data->Cast<TableScanBindData>();
    return bind.table.IsDuckTable() &&
           bind.table.GetStorage().GetTotalRows() <= NATIVE_SCAN_MORSEL_ROWS;
}

bool CanUseOrderedResidentCache(const NativePlan &plan) {
    if (ScanFiltersPushed(plan)) {
        return false;
    }
    if (CanUseOrderedPersistentResidentCache(plan)) {
        return true;
    }
    if (plan.kind != NativePlanKind::ORDERED_FILTERED_SCAN ||
        !plan.ordered_late_materialized || !plan.scan || !plan.scan->bind_data ||
        !plan.aggregate_backend || plan.aggregate_backend.Metadata()->DeviceIndex() < 0 ||
        !plan.expression_instructions.empty() || !plan.string_transforms.empty() ||
        plan.string_case || plan.ordered_sort_keys.size() != 1 ||
        plan.ordered_output_sources.size() != 1 ||
        plan.ordered_limit <= 0 || plan.ordered_limit > 10000 ||
        plan.ordered_offset < 0 || plan.ordered_offset > 10000) {
        return false;
    }
    if (!CanUseOrderedBoundedNumericTopN(plan)) {
        return false;
    }
    auto &bind = plan.scan->bind_data->Cast<TableScanBindData>();
    return bind.table.IsDuckTable() &&
        bind.table.GetStorage().GetTotalRows() <= NATIVE_SCAN_MORSEL_ROWS;
}

bool CanReplayGroupedStringMin(const NativePlan &plan) {
    if (plan.kind != NativePlanKind::GROUPED_AGGREGATE_SCAN || !plan.scan ||
        !plan.scan->bind_data || !plan.aggregate_backend ||
        plan.aggregate_backend.Metadata()->DeviceIndex() < 0 || plan.string_case ||
        !plan.expression_instructions.empty() || plan.grouped_keys.size() > 1 ||
        plan.varchar_dictionary_requests.empty()) {
        return false;
    }
    bool string_min = false;
    for (const auto &aggregate : plan.grouped_aggregates) {
        string_min |= aggregate.string_min;
    }
    for (const auto &transform : plan.string_transforms) {
        if (transform.kind != TQEX_STRING_TRANSFORM_UTF8_CODEPOINT_LENGTH &&
            transform.kind != TQEX_STRING_TRANSFORM_URL_HOST_EXTRACT) {
            return false;
        }
    }
    auto &bind = plan.scan->bind_data->Cast<TableScanBindData>();
    return string_min && bind.table.IsDuckTable() &&
        bind.table.GetStorage().GetTotalRows() <= NATIVE_SCAN_MORSEL_ROWS;
}

bool CanUseGroupedResidentCache(const NativePlan &plan, string *reason) {
    if (ScanFiltersPushed(plan)) {
        if (reason) *reason = "SCAN_FILTER_PUSHDOWN";
        return false;
    }
    if (reason) *reason = "ELIGIBLE";
    const auto reject = [&](const char *detail) {
        if (reason) *reason = detail;
        return false;
    };
    if (CanReplayGroupedStringMin(plan)) {
        return true;
    }
    NativeMultiKeyCountOnceShape multi_shape;
    NativePreparedMultiCountWindowShape prepared_multi_shape;
    NativePreparedMultiDistinctWindowShape prepared_multi_distinct_shape;
    string multi_reason;
    // The prepared raw-key consumer also validates output permutations. Keep
    // all common storage/filter/domain admission below, including the outer
    // read-only/autocommit/root checks, instead of tying VARCHAR residency to
    // the legacy one-shot consumer's identity-output requirement.
    const auto multi_key_cache =
        (plan.multi_key_count_once_capable &&
         TryGetNativeMultiKeyCountOnceShape(plan, multi_shape, multi_reason)) ||
        TryGetPreparedMultiCountWindowShape(plan, prepared_multi_shape, false) ||
        TryGetPreparedMultiDistinctWindowShape(plan, prepared_multi_distinct_shape, false);
    if (plan.kind != NativePlanKind::GROUPED_AGGREGATE_SCAN || !plan.scan ||
        !plan.scan->bind_data || !plan.aggregate_backend ||
        (plan.string_case && !multi_key_cache) ||
        (!plan.string_transforms.empty() &&
         !HasLengthOnlyCategoryTransforms(plan))) {
        return reject("SCAN_OR_TRANSFORM_SHAPE");
    }
    NativeTemporalMinuteCountShape temporal_shape;
    string temporal_reason;
    const auto temporal_minute_cache =
        plan.temporal_minute_count_capable &&
        TryGetNativeTemporalMinuteCountShape(
            plan, temporal_shape, temporal_reason);
    if (!plan.expression_instructions.empty() && !temporal_minute_cache &&
        !multi_key_cache && !plan.string_transforms.empty()) {
        return reject("DERIVED_EXPRESSION_WITHOUT_RESIDENT_CONSUMER");
    }
    if (plan.grouped_dictionary_count_once_eligible ||
        plan.grouped_dictionary_distinct_once_eligible) {
        if (plan.varchar_dictionary_requests.size() != 1 ||
            !plan.varchar_dictionary_requests[0].selected_decode_only ||
            plan.varchar_dictionary_requests[0].requires_raw_varchar) {
            return reject("DICTIONARY_COUNT_REQUEST_SHAPE");
        }
        for (const auto &filter : plan.string_filters) {
            if (!CanApplyStringPredicateLut(filter) ||
                filter.input_index !=
                    plan.grouped_group_key_input_index) {
                return reject("DICTIONARY_COUNT_FILTER");
            }
        }
        auto &bind = plan.scan->bind_data->Cast<TableScanBindData>();
        return bind.table.IsDuckTable() &&
               bind.table.GetStorage().GetTotalRows() <=
                   NATIVE_SCAN_MORSEL_ROWS;
    }
    for (const auto &key : plan.grouped_keys) {
        if (key.logical_type.id() == LogicalTypeId::VARCHAR &&
            !multi_key_cache && (!plan.string_transforms.empty() ||
                                 plan.string_case ||
                                 !plan.string_filters.empty())) {
            return reject("VARCHAR_KEY_WITHOUT_RESIDENT_CONSUMER");
        }
    }
    if (plan.grouped_keys.empty() &&
        plan.grouped_group_key_type.id() == LogicalTypeId::VARCHAR) {
        return reject("LEGACY_VARCHAR_KEY");
    }
    for (const auto &aggregate : plan.grouped_aggregates) {
        if (aggregate.string_min ||
            (aggregate.backend_spec.input_index >= 0 &&
             NumericCast<idx_t>(aggregate.backend_spec.input_index) <
                 plan.scan->output_types.size() &&
             plan.scan->output_types[NumericCast<idx_t>(
                aggregate.backend_spec.input_index)].id() ==
                 LogicalTypeId::VARCHAR)) {
            return reject("RAW_VARCHAR_AGGREGATE_OR_STRING_MIN");
        }
    }
    if (!plan.string_filters.empty()) {
        if (plan.varchar_dictionary_requests.empty()) {
            return reject("STRING_FILTER_WITHOUT_DICTIONARY");
        }
        for (const auto &filter : plan.string_filters) {
            if (!CanApplyStringPredicateLut(filter)) {
                return reject("STRING_FILTER_NOT_LUT_CAPABLE");
            }
            const auto request = std::find_if(
                plan.varchar_dictionary_requests.begin(),
                plan.varchar_dictionary_requests.end(),
                [&](const NativeVarcharDictionaryRequest &candidate) {
                    return candidate.scan_kind ==
                               NativeVarcharDictionaryScanKind::PRIMARY_SCAN &&
                           candidate.output_source == filter.input_index &&
                           !candidate.requires_raw_varchar;
                });
            if (request == plan.varchar_dictionary_requests.end()) {
                return reject("STRING_FILTER_DICTIONARY_COVERAGE");
            }
        }
        for (const auto &request : plan.varchar_dictionary_requests) {
            if (request.requires_raw_varchar) {
                return reject("STRING_FILTER_REQUIRES_RAW_VARCHAR");
            }
        }
    }
    auto &bind = plan.scan->bind_data->Cast<TableScanBindData>();
    const auto resident_row_cap =
        plan.requires_group_key_encoding && plan.grouped_keys.size() > 1 &&
                std::any_of(plan.grouped_keys.begin(), plan.grouped_keys.end(),
                            [](const NativeGroupedKeySpec &key) {
                                return key.logical_type.id() ==
                                       LogicalTypeId::VARCHAR;
                            })
            ? NATIVE_GROUPED_RESIDENT_MAX_ROWS
            : NATIVE_SCAN_MORSEL_ROWS;
    if (!bind.table.IsDuckTable() ||
        bind.table.GetStorage().GetTotalRows() > resident_row_cap) {
        return reject("BASE_TABLE_OR_ROW_CAP");
    }
    return true;
}

bool TqexExecutionSourceState::CanUseResidentCacheForCurrentDictionaries(
 const NativePlan &plan) const {
    if (ScanFiltersPushed(plan)) {
        return false;
    }
    if (CanUseOrderedPersistentResidentCache(plan)) {
        if (!varchar_dictionary_hit_mode ||
            varchar_dictionary_requests.size() !=
                plan.varchar_dictionary_requests.size()) {
            return false;
        }
        for (const auto &runtime : varchar_dictionary_requests) {
            if (!runtime || !runtime->eligible || !runtime->handle.Valid() ||
                !runtime->request.selected_decode_only ||
                runtime->request.requires_raw_varchar ||
                runtime->handle.Semantics() !=
                    TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1 ||
                runtime->handle.DeviceIndex() !=
                    plan.aggregate_backend.Metadata()->DeviceIndex() ||
                !CanOmitVarcharRaw(plan, runtime->request)) {
                return false;
            }
        }
        return true;
    }
    if (CanReplayGroupedStringMin(plan)) {
        if (!varchar_dictionary_hit_mode || varchar_dictionary_requests.empty()) {
            return false;
        }
        for (const auto &runtime : varchar_dictionary_requests) {
            if (!runtime || !runtime->eligible || !runtime->handle.Valid() ||
                runtime->handle.Semantics() !=
                    TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1 ||
                runtime->handle.DeviceIndex() != plan.aggregate_backend.Metadata()->DeviceIndex()) {
                return false;
            }
        }
        return true;
    }
    if (plan.grouped_dictionary_count_once_eligible ||
        plan.grouped_dictionary_distinct_once_eligible) {
        if (!plan.aggregate_backend ||
            plan.aggregate_backend.Metadata()->DeviceIndex() < 0 ||
            !varchar_dictionary_hit_mode ||
            varchar_dictionary_requests.size() != 1) {
            return false;
        }
        const auto &runtime = varchar_dictionary_requests[0];
        return runtime && runtime->eligible &&
               runtime->handle.Valid() &&
               runtime->request.selected_decode_only &&
               !runtime->request.requires_raw_varchar &&
               runtime->handle.Semantics() ==
                   TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1 &&
               runtime->handle.DeviceIndex() ==
                   plan.aggregate_backend.Metadata()->DeviceIndex();
    }
    if (HasLengthOnlyCategoryTransforms(plan)) {
        if (!plan.aggregate_backend ||
            plan.aggregate_backend.Metadata()->DeviceIndex() < 0 ||
            !varchar_dictionary_hit_mode ||
            varchar_dictionary_requests.empty()) {
            return false;
        }
        for (const auto &transform : plan.string_transforms) {
            const auto covered = std::find_if(
                varchar_dictionary_requests.begin(),
                varchar_dictionary_requests.end(),
                [&](const unique_ptr<
                    NativeVarcharDictionaryExecutionRequest> &runtime) {
                    return runtime && runtime->eligible &&
                           runtime->handle.Valid() &&
                           runtime->request.output_source ==
                               transform.input_index &&
                           runtime->request.category_transform_only &&
                           !runtime->request.requires_raw_varchar &&
                           runtime->handle.Semantics() ==
                               TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1 &&
                           runtime->handle.DeviceIndex() ==
                               plan.aggregate_backend.Metadata()->DeviceIndex();
                });
            if (covered == varchar_dictionary_requests.end()) {
                return false;
            }
        }
    }
    if (plan.string_filters.empty()) {
        return true;
    }
    if (!plan.aggregate_backend ||
        plan.aggregate_backend.Metadata()->DeviceIndex() < 0 ||
        !varchar_dictionary_hit_mode ||
        varchar_dictionary_requests.empty() ||
        varchar_dictionary_requests.size() !=
            plan.varchar_dictionary_requests.size()) {
        return false;
    }
    for (const auto &runtime : varchar_dictionary_requests) {
        if (!runtime || !runtime->eligible || !runtime->handle.Valid() ||
            runtime->request.requires_raw_varchar ||
            runtime->handle.Semantics() !=
                TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1 ||
            runtime->handle.DeviceIndex() !=
                plan.aggregate_backend.Metadata()->DeviceIndex()) {
            return false;
        }
        const auto covered = std::find_if(
            plan.string_filters.begin(), plan.string_filters.end(),
            [&](const NativeStringFilterSpec &filter) {
                return filter.input_index ==
                       runtime->request.output_source;
            });
        if (covered == plan.string_filters.end()) {
            return false;
        }
    }
    for (const auto &filter : plan.string_filters) {
        const auto covered = std::find_if(
            varchar_dictionary_requests.begin(),
            varchar_dictionary_requests.end(),
            [&](const unique_ptr<
                NativeVarcharDictionaryExecutionRequest> &runtime) {
                return runtime && runtime->handle.Valid() &&
                       runtime->request.output_source ==
                           filter.input_index &&
                       !runtime->request.requires_raw_varchar;
            });
        if (covered == varchar_dictionary_requests.end()) {
            return false;
        }
    }
    return true;
}

bool TqexExecutionSourceState::CanAdoptResidentBatch(
 bool cache_backed_dictionary_sidecars) const {
    return !varchar_dictionary_hit_mode ||
           cache_backed_dictionary_sidecars;
}

bool TqexExecutionSourceState::AdoptResidentBatch(tqex_batch_state *batch, vector<int32_t> resident_slots,
 idx_t byte_size, int32_t raw_column_count,
 int64_t row_count) {
    if (!resident_cache_build || resident_cache_disabled || !resident_cache_entry ||
        !batch || raw_column_count <= 0 || row_count <= 0) {
        return false;
    }
    if (resident_cache_entry->byte_size > NativeResidentCacheBytes() ||
        byte_size > NativeResidentCacheBytes() - resident_cache_entry->byte_size) {
        resident_cache_disabled = true;
        resident_cache_entry->Clear();
        return false;
    }
    auto reservation = varchar_dictionary_ledger->TryReserve(
        ResidentCacheClass::COLUMN_PAGE, byte_size);
    if (!reservation.Valid() || !reservation.Commit()) {
        resident_cache_disabled = true;
        resident_cache_entry->Clear();
        return false;
    }
    resident_cache_entry->byte_size += byte_size;
    resident_cache_entry->batches.emplace_back(batch, std::move(resident_slots),
                                               byte_size,
                                               raw_column_count, row_count,
                                               std::move(reservation));
    return true;
}

void TqexExecutionSourceState::MaybePrewarmPreparedMultiCountWindow(const NativePlan &plan) {
    if (!prepared_multi_count_window_candidate || !resident_cache_build || resident_cache_disabled ||
        !resident_cache_entry || resident_cache_entry->batches.size() != 1 ||
        plan.grouped_filtered_topn) return;
    auto &cached = resident_cache_entry->batches[0];
    if ((!plan.varchar_dictionary_requests.empty() && !cached.dictionary_sidecars_retained) ||
        cached.prepared_multi_count_window) return;
    // Cold execution still owns its ordinary aggregate result. Only a
    // successful input-index/Graph admission is published here; temporary
    // cold memory pressure must not become a cached warm rejection.
    shared_ptr<NativePreparedMultiCountWindowCache> prepared;
    string reason;
    try {
        vector<ResidentVarcharDictionaryHandle> dictionaries(prepared_multi_count_window_shape.spec.window.key_count);
        for (idx_t key = 0; key < dictionaries.size(); ++key) {
            const auto &spec = prepared_multi_count_window_shape.spec.window.keys[key];
            if (spec.scalar_type == TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_AUTHORITATIVE_STRING) {
                const auto *runtime = WarmVarcharDictionaryRequest(NumericCast<idx_t>(spec.slot));
                if (!runtime || !runtime->handle.Valid()) return;
                dictionaries[key] = runtime->handle;
            }
        }
        const auto admitted = TryPreparePreparedMultiCountWindow(
            plan, prepared_multi_count_window_shape, cached.batch, cached.resident_slots,
            cached.raw_column_count, cached.row_count,
            static_cast<uint64_t>(reinterpret_cast<uintptr_t>(cached.batch)), std::move(dictionaries),
            *varchar_dictionary_ledger, prepared, reason,
            &resident_cache_entry->pinned_dictionaries, &cached.string_case_category_cache);
        if (admitted) {
            cached.prepared_multi_count_window = std::move(prepared);
            hook_state_ref->RecordCudaGraph(plan.cuda_graph_policy, true, true, false, 0,
                "PREPARED_MULTI_COUNT_WINDOW_PREWARM");
        }
        const auto *trace = std::getenv("TQEX_PREPARED_MULTI_TRACE");
        if (trace && std::strcmp(trace, "1") == 0) {
            std::fprintf(stderr, "TQEX_PREPARED_MULTI_TRACE phase=prewarm admitted=%d rows=%lld "
                "sidecars=%d published=%d reason=%s\n", int(admitted), static_cast<long long>(cached.row_count),
                int(cached.dictionary_sidecars_retained), int(static_cast<bool>(cached.prepared_multi_count_window)),
                reason.c_str());
        }
    } catch (const std::exception &) {
        // Original execution remains valid; warm preparation can retry.
    }
}

void TqexExecutionSourceState::ReplayPreparedPredicates(const NativePlan &plan,
 CachedResidentBatch &cached) {
    auto *backend = plan.aggregate_backend.get();
    backend->TruncateBatchColumns(cached.batch, cached.raw_column_count);
    backend->ResetBatchSelection(cached.batch);
    // Prepared minute and CASE keys own full-input features derived
    // from pinned raw inputs. Replay current predicates; the prepared
    // producer replaces the ordinary key expression.
    const auto prepared_key_producer = prepared_multi_count_window_enabled &&
        (prepared_multi_count_window_shape.has_key_transforms ||
         prepared_multi_count_window_shape.has_case_key);
    ApplyPreparedScalarPrograms(plan, *this, cached.batch,
                                cached.resident_slots, &cached, false,
                                !prepared_key_producer);
}

string TqexExecutionSourceState::FilteredResidentInputSignature(
 const NativePlan &plan, const CachedResidentBatch &cached) const {
    vector<int32_t> filter_slots;
    filter_slots.reserve(plan.filter_input_indices.size());
    for (auto source : plan.filter_input_indices) {
        if (source >= cached.resident_slots.size() ||
            cached.resident_slots[source] < 0) {
            return string();
        }
        filter_slots.push_back(cached.resident_slots[source]);
    }
    if (filter_slots.empty() && plan.string_filters.empty()) {
        return string();
    }
    string signature;
    if (!filter_slots.empty()) {
        signature = NativeFilterPredicateSignature(plan, filter_slots);
        if (signature.empty()) {
            return string();
        }
    } else {
        signature = "string-only";
    }
    // ``NativeFilterPredicateSignature`` encodes the numeric clauses only.
    // Resident string predicates run as a separate program, so mix their
    // specs in too; otherwise two plans over the same columns could reuse
    // a dense selection built for a different predicate.
    for (const auto &filter : plan.string_filters) {
        if (filter.input_index >= cached.resident_slots.size() ||
            cached.resident_slots[filter.input_index] < 0) {
            return string();
        }
        signature += "|s" +
                     std::to_string(cached.resident_slots[filter.input_index]) + ":" +
                     std::to_string(filter.kind) + ":" +
                     std::to_string(filter.like_kind) + ":" +
                     std::to_string(filter.negate) + ":" +
                     std::to_string(filter.literal.size()) + ":";
        signature.append(reinterpret_cast<const char *>(filter.literal.data()),
                         filter.literal.size());
    }
    return signature;
}

bool TqexExecutionSourceState::TryBuildFilteredResidentInput(const NativePlan &plan,
 CachedResidentBatch &cached) {
    // The resident entry is shared by every query that scans the same
    // columns, so the dense copy is keyed on this plan's predicate.
    const auto signature = FilteredResidentInputSignature(plan, cached);
    if (signature.empty()) {
        const auto *trace = std::getenv("TQEX_PREPARED_MULTI_TRACE");
        if (trace && std::strcmp(trace, "1") == 0) {
            std::fprintf(stderr,
                "TQEX_PREPARED_MULTI_TRACE phase=filtered-input rejected=1 "
                "reason=EMPTY_PREDICATE_SIGNATURE filter_inputs=%llu clauses=%llu\n",
                static_cast<unsigned long long>(plan.filter_input_indices.size()),
                static_cast<unsigned long long>(plan.filter_clauses.size()));
        }
        return false;
    }
    if (cached.filtered_input_signature == signature) {
        const bool reused = cached.filtered_input &&
            (prepared_count_window_enabled
                 ? static_cast<bool>(cached.filtered_input->prepared_count_window)
                 : static_cast<bool>(cached.filtered_input->prepared_multi_count_window));
        const auto *trace = std::getenv("TQEX_PREPARED_MULTI_TRACE");
        if (trace && std::strcmp(trace, "1") == 0) {
            std::fprintf(stderr,
                "TQEX_PREPARED_MULTI_TRACE phase=filtered-input reused=%d "
                "rows=%lld of=%lld bytes=%llu reason=%s\n",
                int(reused),
                static_cast<long long>(
                    reused ? cached.filtered_input->row_count : 0),
                static_cast<long long>(cached.row_count),
                static_cast<unsigned long long>(
                    reused ? cached.filtered_input->reservation.Bytes() : 0),
                reused ? "MATERIALIZED" : "PREVIOUSLY_REJECTED");
        }
        return reused;
    }
    ReleaseFilteredResidentInput(cached, plan.aggregate_backend.get());
    cached.filtered_input_signature.clear();
    cached.filtered_input_closed = false;
    if (!plan.aggregate_backend || !cached.batch || cached.row_count <= 0 ||
        !varchar_dictionary_ledger) {
        const auto *trace = std::getenv("TQEX_PREPARED_MULTI_TRACE");
        if (trace && std::strcmp(trace, "1") == 0) {
            std::fprintf(stderr,
                "TQEX_PREPARED_MULTI_TRACE phase=filtered-input rejected=1 "
                "reason=MISSING_INPUT_SOURCES backend=%d batch=%d rows=%lld ledger=%d\n",
                int(plan.aggregate_backend != nullptr), int(cached.batch != nullptr),
                static_cast<long long>(cached.row_count),
                int(varchar_dictionary_ledger != nullptr));
        }
        return false;
    }
    auto *backend = plan.aggregate_backend.get();
    const auto source_rows = cached.row_count;
    tqex_batch_state *dense = nullptr;
    string reason = "PREPARED_MULTI_COUNT_FILTERED_INPUT_UNAVAILABLE";
    bool published = false;
    try {
        // Mirror the ordinary warm input boundary before deriving the
        // selection this plan's literal predicates define.
        ReplayPreparedPredicates(plan, cached);
        dense = backend->CompactBatch(cached.batch,
                                      TQEX_BATCH_GATHER_SELECTION, nullptr, 0);
        const auto dense_rows = backend->BatchRowCount(dense);
        if (dense_rows <= 0 || dense_rows >= source_rows) {
            reason = "PREPARED_MULTI_COUNT_FILTERED_INPUT_NOT_SELECTIVE";
        } else {
            // The dense child holds one resident column page per retained
            // column over fewer rows; charge the page class in proportion
            // to the resident entry it is derived from, rounded up.
            const auto dense_bytes = NumericCast<idx_t>(
                (cached.byte_size * NumericCast<idx_t>(dense_rows) +
                 NumericCast<idx_t>(source_rows) - 1) /
                NumericCast<idx_t>(source_rows));
            auto reservation = varchar_dictionary_ledger->TryReserve(
                ResidentCacheClass::COLUMN_PAGE, dense_bytes);
            if (!reservation.Valid() || !reservation.Commit()) {
                reason = "PREPARED_MULTI_COUNT_FILTERED_INPUT_LEASE_UNAVAILABLE";
            } else if (prepared_count_window_enabled) {
                // The single COUNT window keys on one column, so its only
                // dictionary owner is that key's resident program.
                shared_ptr<NativeStringDictionaryProgram> dictionary;
                if (prepared_count_window_shape.spec.key_scalar_type ==
                    TQEX_BATCH_SCALAR_STRING) {
                    const auto *runtime = WarmVarcharDictionaryRequest(
                        NumericCast<idx_t>(prepared_count_window_shape.spec.key_slot));
                    if (runtime) {
                        dictionary = runtime->handle.Program();
                    }
                }
                shared_ptr<NativePreparedCountWindowCache> prepared;
                string admission_reason;
                // ``complete_filtered_input`` records that this dense batch
                // already carries the plan's immutable literal filters, so
                // its row count deliberately differs from the table's.
                const auto admitted = TryPreparePreparedCountWindow(
                    plan, prepared_count_window_shape, dense,
                    cached.resident_slots, dense_rows,
                    static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dense)),
                    std::move(dictionary), *varchar_dictionary_ledger,
                    prepared, admission_reason, true);
                if (!admitted) {
                    reason = "PREPARED_COUNT_FILTERED_INPUT_REJECTED:" +
                             admission_reason;
                } else {
                    auto input = make_shared_ptr<NativeFilteredResidentInput>();
                    input->batch = dense;
                    input->row_count = dense_rows;
                    input->reservation = std::move(reservation);
                    input->prepared_count_window = std::move(prepared);
                    dense = nullptr;
                    cached.filtered_input = std::move(input);
                    published = true;
                }
            } else {
                shared_ptr<NativePreparedMultiCountWindowCache> prepared;
                vector<ResidentVarcharDictionaryHandle> dictionaries(
                    prepared_multi_count_window_shape.spec.window.key_count);
                bool owners_available = true;
                for (idx_t key = 0; key < dictionaries.size(); ++key) {
                    const auto &spec =
                        prepared_multi_count_window_shape.spec.window.keys[key];
                    if (spec.scalar_type !=
                        TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_AUTHORITATIVE_STRING) {
                        continue;
                    }
                    const auto *runtime = WarmVarcharDictionaryRequest(
                        NumericCast<idx_t>(spec.slot));
                    if (!runtime || !runtime->handle.Valid()) {
                        owners_available = false;
                        break;
                    }
                    dictionaries[key] = runtime->handle;
                }
                if (!owners_available) {
                    reason = "PREPARED_MULTI_COUNT_FILTERED_INPUT_DICTIONARY_OWNER_UNAVAILABLE";
                } else {
                    string admission_reason;
                    // ``complete_filtered_input`` records that this dense
                    // batch already carries the plan's immutable filters.
                    const auto admitted = TryPreparePreparedMultiCountWindow(
                        plan, prepared_multi_count_window_shape, dense,
                        cached.resident_slots, cached.raw_column_count,
                        dense_rows,
                        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dense)),
                        std::move(dictionaries), *varchar_dictionary_ledger,
                        prepared, admission_reason,
                        &resident_cache_entry->pinned_dictionaries,
                        &cached.string_case_category_cache, true);
                    if (!admitted) {
                        reason = "PREPARED_MULTI_COUNT_FILTERED_INPUT_REJECTED:" +
                                 admission_reason;
                    } else {
                        auto input = make_shared_ptr<NativeFilteredResidentInput>();
                        input->batch = dense;
                        input->row_count = dense_rows;
                        input->reservation = std::move(reservation);
                        input->prepared_multi_count_window = std::move(prepared);
                        dense = nullptr;
                        cached.filtered_input = std::move(input);
                        published = true;
                    }
                }
            }
        }
    } catch (const std::exception &exception) {
        // The dense input is optional: the ordinary whole-morsel replay
        // stays available, so a failed materialization only closes the
        // swap for this snapshot instead of changing the answer.
        reason = string("PREPARED_MULTI_COUNT_FILTERED_INPUT_FAILED:") +
                 exception.what();
    }
    if (dense) {
        plan.aggregate_backend->DestroyBatch(dense);
    }
    cached.filtered_input_signature = signature;
    if (published) {
        reason = prepared_count_window_enabled
                     ? "PREPARED_COUNT_FILTERED_INPUT_READY"
                     : "PREPARED_MULTI_COUNT_FILTERED_INPUT_READY";
    } else {
        cached.filtered_input_closed = true;
    }
    const auto *trace = std::getenv("TQEX_PREPARED_MULTI_TRACE");
    if (trace && std::strcmp(trace, "1") == 0) {
        std::fprintf(stderr,
            "TQEX_PREPARED_MULTI_TRACE phase=filtered-input published=%d "
            "rows=%lld of=%lld bytes=%llu reason=%s\n",
            int(published),
            static_cast<long long>(published ? cached.filtered_input->row_count : 0),
            static_cast<long long>(source_rows),
            static_cast<unsigned long long>(
                published ? cached.filtered_input->reservation.Bytes() : 0),
            reason.c_str());
    }
    return published;
}

void TqexExecutionSourceState::MaybePrewarmPreparedMultiDistinctWindow(const NativePlan &plan) {
    if (!prepared_multi_distinct_window_candidate || !resident_cache_build || resident_cache_disabled ||
        !resident_cache_entry || resident_cache_entry->batches.size() != 1) return;
    auto &cached = resident_cache_entry->batches[0];
    if ((!plan.varchar_dictionary_requests.empty() && !cached.dictionary_sidecars_retained) ||
        cached.prepared_multi_distinct_window) return;
    // Keep the current cold result and states. Publish only a successfully
    // captured, charged input index; a cold admission miss may retry warm.
    shared_ptr<NativePreparedMultiDistinctWindowCache> prepared;
    string reason;
    try {
        vector<ResidentVarcharDictionaryHandle> dictionaries(prepared_multi_distinct_window_shape.spec.window.key_count);
        for (idx_t key = 0; key < dictionaries.size(); ++key) {
            const auto &spec = prepared_multi_distinct_window_shape.spec.window.keys[key];
            if (spec.scalar_type == TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_AUTHORITATIVE_STRING) {
                const auto *runtime = WarmVarcharDictionaryRequest(NumericCast<idx_t>(spec.slot));
                if (!runtime || !runtime->handle.Valid()) return;
                dictionaries[key] = runtime->handle;
            }
        }
        const auto admitted = TryPreparePreparedMultiDistinctWindow(
            plan, prepared_multi_distinct_window_shape, cached.batch, cached.resident_slots,
            cached.raw_column_count, cached.row_count,
            static_cast<uint64_t>(reinterpret_cast<uintptr_t>(cached.batch)), std::move(dictionaries),
            *varchar_dictionary_ledger, prepared, reason);
        if (admitted) {
            cached.prepared_multi_distinct_window = std::move(prepared);
            hook_state_ref->RecordCudaGraph(plan.cuda_graph_policy, true, true, false, 0,
                "PREPARED_MULTI_DISTINCT_WINDOW_PREWARM");
        }
        const auto *trace = std::getenv("TQEX_PREPARED_MULTI_TRACE");
        if (trace && std::strcmp(trace, "1") == 0) {
            std::fprintf(stderr, "TQEX_PREPARED_MULTI_TRACE family=distinct phase=prewarm admitted=%d "
                "rows=%lld sidecars=%d published=%d reason=%s\n", int(admitted), static_cast<long long>(cached.row_count),
                int(cached.dictionary_sidecars_retained), int(static_cast<bool>(cached.prepared_multi_distinct_window)),
                reason.c_str());
        }
    } catch (const std::exception &) {
        // The independent cold native result remains authoritative.
    }
}

void TqexExecutionSourceState::MaybePrewarmPreparedAvgWindow(const NativePlan &plan) {
    if (!prepared_avg_input_candidate || plan.cuda_graph_policy != TqexFusionPolicy::AUTO ||
        !resident_cache_build || resident_cache_disabled || !resident_cache_entry ||
        resident_cache_entry->batches.size() != 1 || !varchar_dictionary_registry) return;
    auto &cached = resident_cache_entry->batches[0];
    if (!cached.dictionary_sidecars_retained || cached.prepared_avg_window) return;
    const auto *source = WarmVarcharDictionaryRequest(
        NumericCast<idx_t>(prepared_avg_window_shape.spec.value_slot));
    if (!source) return;
    // Invoked only after the ordinary cold UTF8 transform and aggregate
    // update. v2 probes an existing LUT; it cannot prime a dictionary here.
    // Keep cold states/results intact and publish only a charged capture.
    shared_ptr<NativePreparedAvgWindowCache> prepared;
    string reason;
    const auto admitted = TryPreparePreparedAvgWindow(
        plan, prepared_avg_window_shape, cached.batch, cached.resident_slots,
        cached.raw_column_count, cached.row_count,
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(cached.batch)), source->handle,
        resident_cache_entry->pinned_dictionaries, *varchar_dictionary_registry,
        *varchar_dictionary_ledger, prepared, reason);
    if (admitted) {
        cached.prepared_avg_window = std::move(prepared);
        hook_state_ref->RecordCudaGraph(plan.cuda_graph_policy, true, true, false, 0,
            "PREPARED_AVG_WINDOW_PREWARM");
    }
    // Admission misses return normally; genuine helper ownership/accounting
    // errors are not hidden behind the optional cold-prewarm path.
}

void TqexExecutionSourceState::MaybePrepareGroupedTopNPipeline(
 const NativePlan &plan, tqex_batch_state *batch,
 const vector<int32_t> &resident_slots, int64_t row_count,
 bool dictionary_full_range_cache_backed) {
    if (plan.cuda_graph_policy == TqexFusionPolicy::OFF ||
        !grouped_topn_pipeline_qualification.eligible ||
        resident_cache_disabled || !resident_cache_entry ||
        resident_cache_entry->grouped_topn_pipeline ||
        (!resident_cache_build && !resident_cache_hit) ||
        (resident_cache_build &&
         !resident_cache_entry->batches.empty()) ||
        (resident_cache_hit &&
         (resident_cache_entry->batches.size() != 1 ||
          resident_cache_entry->batches[0].batch != batch))) {
        return;
    }
    auto fail = [&](const string &reason) {
        grouped_topn_pipeline_qualification.reason = reason;
        if (plan.cuda_graph_policy == TqexFusionPolicy::REQUIRED) {
            throw ExecutorException(
                "required grouped Top-N CUDA Graph failed: " + reason);
        }
    };
    const auto needs_dictionary_filter =
        grouped_topn_pipeline_qualification.shape.filter_source !=
            DConstants::INVALID_INDEX;
    if ((needs_dictionary_filter &&
         (!dictionary_full_range_cache_backed || !varchar_dictionary_hit_mode)) ||
        row_count <= 0 ||
        row_count != grouped_topn_pipeline_qualification.spec.max_input_rows) {
        fail("BUILDING_PREREQUISITES");
        return;
    }
    auto spec = grouped_topn_pipeline_qualification.spec;
    const auto &shape = grouped_topn_pipeline_qualification.shape;
    const idx_t sources[] = {
        shape.key_sources[0], shape.key_sources[1], shape.sum_source,
        shape.avg_source};
    for (auto source : sources) {
        if (source >= resident_slots.size() ||
            resident_slots[source] < 0) {
            fail("RESIDENT_SLOT_UNAVAILABLE");
            return;
        }
    }
    spec.key_slots[0] = resident_slots[shape.key_sources[0]];
    spec.key_slots[1] = resident_slots[shape.key_sources[1]];
    spec.sum_slot = resident_slots[shape.sum_source];
    spec.avg_slot = resident_slots[shape.avg_source];
    try {
        auto program =
            plan.aggregate_backend->CreateGroupedTopNPipeline(spec);
        plan.aggregate_backend->PrepareGroupedTopNPipeline(
            *program, batch);
        plan.aggregate_backend->CaptureGroupedTopNPipeline(*program);
        const auto metrics =
            plan.aggregate_backend->GroupedTopNPipelineMetrics(*program);
        if (!metrics.captured || metrics.capture_fallback ||
            metrics.row_count != row_count ||
            metrics.output_row_count < 0 ||
            metrics.output_row_count > spec.limit) {
            fail("CAPTURE_FALLBACK");
            return;
        }
        const auto payload =
            NumericCast<idx_t>(metrics.resident_payload_bytes);
        if (resident_cache_entry->byte_size >
                NativeResidentCacheBytes() ||
            payload > NativeResidentCacheBytes() -
                          resident_cache_entry->byte_size) {
            fail("CACHE_BUDGET_REJECTED");
            return;
        }
        auto reservation = varchar_dictionary_ledger->TryReserve(
            ResidentCacheClass::GROUPED_TOPN_PIPELINE, payload);
        if (!reservation.Valid() || !reservation.Commit()) {
            fail("SHARED_LEDGER_REJECTED");
            return;
        }
        resident_cache_entry->grouped_topn_pipeline =
            std::move(program);
        resident_cache_entry->grouped_topn_pipeline_metrics = metrics;
        resident_cache_entry->grouped_topn_pipeline_reservation =
            std::move(reservation);
        resident_cache_entry->byte_size += payload;
        grouped_topn_pipeline_qualification.reason = "CAPTURED";
        hook_state_ref->RecordCudaGraph(
            plan.cuda_graph_policy, true, true, false,
            NumericCast<idx_t>(metrics.graph_replay_count),
            "CAPTURED");
    } catch (const std::exception &exception) {
        fail("CAPTURE_FAILED: " + string(exception.what()));
        hook_state_ref->RecordCudaGraph(
            plan.cuda_graph_policy, true, false, false, 0,
            grouped_topn_pipeline_qualification.reason);
    }
}

void TqexExecutionSourceState::MaybePrewarmPreparedUngroupedAggregate(ClientContext &context, const NativePlan &plan) {
    if (!prepared_ungrouped_candidate || resident_cache_hit || resident_cache_disabled ||
        !resident_cache_entry || !resident_cache_entry->complete || resident_cache_entry->batches.size() != 1) {
        return;
    }
    auto &cached = resident_cache_entry->batches[0];
    if (cached.prepared_ungrouped_aggregate) return;
    string reason;
    const auto admitted = TryPreparePreparedUngroupedAggregate(context, plan, prepared_ungrouped_shape,
            cached.batch, cached.resident_slots, cached.raw_column_count, cached.row_count,
            resident_cache_entry->batches.size(), static_cast<uint64_t>(reinterpret_cast<uintptr_t>(cached.batch)),
            *varchar_dictionary_ledger, cached.prepared_ungrouped_aggregate, reason);
    const auto *scalar_trace = std::getenv("TQEX_PREPARED_UNGROUPED_TRACE");
    if (scalar_trace && std::strcmp(scalar_trace, "1") == 0) {
        std::fprintf(stderr, "TQEX_PREPARED_UNGROUPED_TRACE phase=prewarm admitted=%d rows=%lld raw=%d reason=%s\n",
            int(admitted), static_cast<long long>(cached.row_count), cached.raw_column_count, reason.c_str());
    }
    if (admitted) {
        // Cold output still comes from ordinary execution. The next query
        // can reuse the validated source/capture, never a cached result.
        hook_state_ref->RecordCudaGraph(plan.cuda_graph_policy, true, true, false, 0,
            "PREPARED_UNGROUPED_AGGREGATE_PREWARM");
    }
}

void TqexExecutionSourceState::CompleteResidentCacheBuild() {
    if (!resident_cache_build) {
        return;
    }
    if (resident_cache_disabled || !resident_cache_entry ||
        resident_cache_entry->batches.empty()) {
        if (resident_ungrouped_cache == resident_cache_entry) {
            DestroyResidentUngroupedCache();
        }
        resident_cache_entry = nullptr;
    } else {
        resident_cache_entry->complete = true;
        if (hook_state_ref) {
            hook_state_ref->RecordAggregateBatchCache(
                false, resident_cache_entry->byte_size);
        }
    }
    resident_cache_build = false;
}

const vector<CachedStageScanMorsel> *TqexExecutionSourceState::CachedStageScan(
 NativeStageId stage_id) const {
    if (!stage_cache_hit || !stage_cache_entry) {
        return nullptr;
    }
    auto found = stage_cache_entry->stages.find(stage_id);
    if (found == stage_cache_entry->stages.end()) {
        throw InternalException(
            "resident stage cache omits a declared scan stage");
    }
    return &found->second;
}

bool TqexExecutionSourceState::AdoptStageScanMorsel(NativeStageId stage_id,
 tqex_batch_state *batch,
 vector<int32_t> resident_slots,
 idx_t byte_size, int32_t raw_column_count,
 int64_t row_count) {
    if (!stage_cache_build || stage_cache_disabled ||
        !stage_cache_entry || !batch) {
        return false;
    }
    if (stage_cache_entry->byte_size > NativeResidentCacheBytes() ||
        byte_size >
            NativeResidentCacheBytes() - stage_cache_entry->byte_size) {
        stage_cache_disabled = true;
        stage_cache_entry->Clear();
        return false;
    }
    auto reservation = varchar_dictionary_ledger->TryReserve(
        ResidentCacheClass::STAGE_SCAN, byte_size);
    if (!reservation.Valid() || !reservation.Commit()) {
        stage_cache_disabled = true;
        stage_cache_entry->Clear();
        return false;
    }
    stage_cache_entry->byte_size += byte_size;
    stage_cache_entry->stages[stage_id].push_back(
        {batch, std::move(resident_slots), byte_size, raw_column_count,
         row_count, std::move(reservation)});
    return true;
}

void TqexExecutionSourceState::CompleteStageScan(NativeStageId stage_id) {
    if (stage_cache_build && !stage_cache_disabled && stage_cache_entry) {
        (void)stage_cache_entry->stages[stage_id];
        stage_cache_entry->completed_stages.insert(stage_id);
    }
}

void TqexExecutionSourceState::CompleteStageCacheBuild(const NativePlan &plan) {
    if (!stage_cache_build) {
        return;
    }
    const auto expected = plan.stage_scan_runtime_specs.size();
    if (stage_cache_disabled || !stage_cache_entry ||
        stage_cache_entry->completed_stages.size() != expected) {
        if (resident_stage_graph_cache == stage_cache_entry) {
            DestroyResidentStageGraphCache();
        }
        stage_cache_entry = nullptr;
    } else {
        stage_cache_entry->complete = true;
        if (hook_state_ref) {
            hook_state_ref->RecordStageScanCache(
                false, stage_cache_entry->byte_size);
        }
    }
    stage_cache_build = false;
}

idx_t TqexExecutionSourceState::StageCachePayloadBytes() const {
    return stage_cache_entry ? stage_cache_entry->byte_size : 0;
}

bool TqexExecutionSourceState::AdoptJoinedAggregateBatch(tqex_batch_state *batch,
 int32_t raw_column_count,
 idx_t byte_size) {
    if (!joined_cache_build || joined_cache_disabled ||
        !joined_cache_entry || !batch || raw_column_count <= 0) {
        return false;
    }
    if (joined_cache_entry->byte_size > NativeResidentCacheBytes() ||
        byte_size > NativeResidentCacheBytes() -
                        joined_cache_entry->byte_size) {
        joined_cache_disabled = true;
        joined_cache_entry->Clear();
        return false;
    }
    auto reservation = varchar_dictionary_ledger->TryReserve(
        ResidentCacheClass::JOINED_RESULT, byte_size);
    if (!reservation.Valid() || !reservation.Commit()) {
        joined_cache_disabled = true;
        joined_cache_entry->Clear();
        return false;
    }
    joined_cache_entry->byte_size += byte_size;
    joined_cache_entry->batches.emplace_back(
        batch, raw_column_count, byte_size, std::move(reservation));
    return true;
}

void TqexExecutionSourceState::CompleteJoinedAggregateCacheBuild() {
    if (!joined_cache_build) {
        return;
    }
    if (joined_cache_disabled || !joined_cache_entry ||
        joined_cache_entry->batches.empty()) {
        if (resident_joined_aggregate_cache == joined_cache_entry) {
            DestroyResidentJoinedAggregateCache();
        }
        joined_cache_entry = nullptr;
    } else {
        joined_cache_entry->complete = true;
        if (hook_state_ref) {
            hook_state_ref->RecordJoinedResultCache(
                false, joined_cache_entry->byte_size);
        }
    }
    joined_cache_build = false;
}

void RecordDirectStorageTelemetry(const CompressedStorageSource *source) {
    if (!source) {
        return;
    }
    SetStorageBackend(StorageBackendKindToName(source->BackendKind()));
    SetStorageIoTransport(IoTransportKindToName(source->TransportKind()));
}

unique_ptr<CompressedStorageSource> TryOpenDirectStorageSource(
    ClientContext &context, const std::string &path, std::string *fail_reason) {
    auto source = StorageSourceFactory::CreateFromFilePath(context, path, fail_reason);
    if (source) {
        RecordDirectStorageTelemetry(source.get());
    }
    return source;
}

} // namespace exec_detail

void ClearTqexResidentCache(const TqexClientContextState *owner) {
    {
        lock_guard<mutex> guard(exec_detail::resident_ungrouped_cache_lock);
        if (exec_detail::resident_ungrouped_cache) {
            auto cache_owner = exec_detail::resident_ungrouped_cache->owner.lock();
            if (!cache_owner || cache_owner.get() == owner) {
                exec_detail::DestroyResidentUngroupedCache();
            }
        }
    }
    {
        lock_guard<mutex> guard(exec_detail::resident_joined_aggregate_cache_lock);
        if (exec_detail::resident_joined_aggregate_cache) {
            auto cache_owner =
                exec_detail::resident_joined_aggregate_cache->owner.lock();
            if (!cache_owner || cache_owner.get() == owner) {
                exec_detail::DestroyResidentJoinedAggregateCache();
            }
        }
    }
    {
        lock_guard<mutex> guard(exec_detail::resident_stage_graph_cache_lock);
        if (exec_detail::resident_stage_graph_cache) {
            auto cache_owner = exec_detail::resident_stage_graph_cache->owner.lock();
            if (!cache_owner || cache_owner.get() == owner) {
                exec_detail::DestroyResidentStageGraphCache();
            }
        }
    }
}

} // namespace tqex
} // namespace duckdb
