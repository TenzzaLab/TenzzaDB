// SPDX-License-Identifier: Apache-2.0
// Chained stage graph executor grouping, ordering, and output finalization.
#include "runtime/exec_internal.hpp"

namespace duckdb {
namespace tqex {
namespace exec_detail {

void NativeStageChainedExecutor::InitializeGroups(const NativeGroupEncodeStageSpec &group_spec,
 const NativeGroupUpdateStageSpec &update_spec,
 const NativeStageNode &group_input) {
    grouped_shape = NativeStageGroupedShape(plan, group_spec, update_spec);
    grouped_distinct_pairs = 0;
    grouped_distinct_payload_upper = 0;
    if (group_spec.key_slots.size() == 1) {
        const auto scalar = NativeStageGroupKeyScalar(
            RequireNativeStageSlotType(plan, group_spec.key_slots[0]));
        const auto fixed = CheckedNativeStagePayloadAdd(
            CheckedNativeStagePayloadAdd(
                HashPayload(),
                CheckedNativeStagePayloadAdd(GroupPayload(),
                                             GroupedPayload())),
            NativeStageGroupedOwnedPayloadUpper(
                grouped_shape,
                NumericCast<int64_t>(group_spec.max_groups)));
        if (fixed >= live_budget - prepared_literals) {
            RequireNativeStageLivePayload(
                CheckedNativeStagePayloadAdd(fixed, prepared_literals),
                live_budget, "chained single-key admission");
        }
        single_group = plan.aggregate_backend->CreateGroupKeyBounded(
            scalar, NumericCast<int64_t>(group_spec.max_groups),
            NumericCast<int64_t>(graph.Budget().max_string_bytes),
            live_budget - prepared_literals - fixed);
    } else {
        for (auto slot : group_spec.key_slots) {
            const auto physical =
                RequireNativeStageSlotType(plan, slot).physical_type;
            switch (physical) {
            case NativeStagePhysicalType::INT32:
                composite_key_scalars.push_back(
                    TQEX_COMPOSITE_GROUP_KEY_SCALAR_INT32);
                break;
            case NativeStagePhysicalType::INT64:
                composite_key_scalars.push_back(
                    TQEX_COMPOSITE_GROUP_KEY_SCALAR_INT64);
                break;
            case NativeStagePhysicalType::STRING:
                composite_key_scalars.push_back(
                    TQEX_COMPOSITE_GROUP_KEY_SCALAR_STRING);
                break;
            default:
                throw InternalException(
                    "native chained composite key carrier is unsupported");
            }
        }
        composite_group_input_payload_upper =
            PipelineLivePayloadUpper(group_input);
    }

    if (!group_spec.representative_payload_slots.empty()) {
        representative_payload_scalars.clear();
        representative_payload_scalars.reserve(
            group_spec.representative_payload_slots.size());
        for (auto slot : group_spec.representative_payload_slots) {
            representative_payload_scalars.push_back(
                NativeStageRepresentativeScalar(
                    RequireNativeStageSlotType(plan, slot)));
        }
        const auto grouped_max = NativeStageGroupedOwnedPayloadUpper(
            grouped_shape,
            NumericCast<int64_t>(group_spec.max_groups));
        auto external = CheckedNativeStagePayloadAdd(
            HashPayload(), GroupPayload());
        external = CheckedNativeStagePayloadAdd(external, grouped_max);
        external = CheckedNativeStagePayloadAdd(
            external, prepared_literals);
        external = CheckedNativeStagePayloadAdd(
            external, PipelineLivePayloadUpper(group_input));
        if (source_state) {
            external = CheckedNativeStagePayloadAdd(
                external,
                NumericCast<int64_t>(
                    source_state->StageCachePayloadBytes()));
        }
        if (external >= live_budget) {
            RequireNativeStageLivePayload(
                CheckedNativeStagePayloadAdd(external, 1),
                live_budget,
                "representative payload state admission");
        }
        const auto validation_mode =
            group_spec.representative_mode ==
                    NativeRepresentativePayloadMode::PROVEN_DETERMINANT
                ? TQEX_REPRESENTATIVE_PAYLOAD_PROVEN
                : TQEX_REPRESENTATIVE_PAYLOAD_RUNTIME_EXACT;
        representative_payload =
            plan.aggregate_backend->CreateRepresentativePayload(
                representative_payload_scalars, validation_mode,
                NumericCast<int64_t>(group_spec.max_groups),
                NumericCast<int64_t>(
                    graph.Budget().max_string_bytes),
                live_budget - external);
        const auto current = RepresentativePayload();
        const auto peak = RepresentativePayload(true);
        if (peak < current ||
            plan.aggregate_backend
                    ->RepresentativePayloadActiveGroupCount(
                        *representative_payload) != 0 ||
            NumericCast<uint64_t>(
                plan.aggregate_backend
                    ->RepresentativePayloadCurrentStringBytes(
                        *representative_payload)) >
                graph.Budget().max_string_bytes) {
            throw InternalException(
                "representative payload initial metrics violate graph bounds");
        }
    }

    vector<tqex_grouped_aggregate_spec> specs;
    for (const auto &aggregate : update_spec.aggregates) {
        tqex_grouped_aggregate_spec spec {};
        spec.kind = NativeStageGroupedKind(aggregate.kind);
        spec.scalar_type =
            aggregate.kind == NativeStageAggregateKind::COUNT_STAR
                ? TQEX_GROUPED_AGGREGATE_SCALAR_INT64
                : NativeStageGroupedScalar(RequireNativeStageSlotType(
                      plan, aggregate.input_slot));
        spec.input_index =
            aggregate.kind == NativeStageAggregateKind::COUNT_STAR
                ? -1
                : NumericCast<int32_t>(aggregate.input_slot);
        specs.push_back(spec);
    }
    grouped_program = plan.aggregate_backend->CreateGroupedBounded(
        specs,
        std::min<int64_t>(1024,
                          NumericCast<int64_t>(group_spec.max_groups)),
        NumericCast<int64_t>(group_spec.max_groups),
        TQEX_GROUPED_AGGREGATE_SCALAR_INT64);
    RequireLive(0, 0, "chained group state initialization");
}

void NativeStageChainedExecutor::EnsureCompositeGroup(
 const NativeGroupEncodeStageSpec &group_spec,
 int64_t live_batches) {
    if (composite_group || composite_key_scalars.empty()) {
        return;
    }
    const auto grouped_max = NativeStageGroupedOwnedPayloadUpper(
        grouped_shape, NumericCast<int64_t>(group_spec.max_groups));
    auto external = CheckedNativeStagePayloadAdd(HashPayload(),
                                                 prepared_literals);
    external = CheckedNativeStagePayloadAdd(external, GroupPayload());
    external = CheckedNativeStagePayloadAdd(external,
                                            LookupGroupedPayload());
    external = CheckedNativeStagePayloadAdd(external, grouped_max);
    external = CheckedNativeStagePayloadAdd(
        external, composite_group_input_payload_upper);
    if (live_batches > composite_group_input_payload_upper) {
        external = CheckedNativeStagePayloadAdd(
            external,
            live_batches - composite_group_input_payload_upper);
    }
    if (external >= live_budget) {
        RequireNativeStageLivePayload(
            CheckedNativeStagePayloadAdd(external, 1), live_budget,
            "chained bounded composite admission");
    }
    composite_group =
        plan.aggregate_backend->CreateCompositeGroupKeyBounded(
            composite_key_scalars,
            NumericCast<int64_t>(group_spec.max_groups),
            NumericCast<int64_t>(graph.Budget().max_string_bytes),
            live_budget - external);
    const auto current =
        plan.aggregate_backend->CompositeGroupKeyCurrentPayloadBytes(
            *composite_group);
    const auto peak =
        plan.aggregate_backend->CompositeGroupKeyPeakPayloadBytes(
            *composite_group);
    const auto strings =
        plan.aggregate_backend->CompositeGroupKeyCurrentStringBytes(
            *composite_group);
    if (peak < current || strings < 0 ||
        NumericCast<uint64_t>(strings) >
            graph.Budget().max_string_bytes) {
        throw InternalException(
            "native bounded composite initial metrics violate graph bounds");
    }
    RequireLive(live_batches, 0,
                "chained bounded composite initialization", true);
}

int64_t NativeStageChainedExecutor::ActiveGroups() const {
    if (single_group) {
        return plan.aggregate_backend->ActiveGroupCount(*single_group);
    }
    return composite_group
               ? plan.aggregate_backend->ActiveGroupCount(*composite_group)
               : 0;
}

void NativeStageChainedExecutor::UpdateGroups(const NativeGroupEncodeStageSpec &group_spec,
 const NativeGroupUpdateStageSpec &update_spec,
 tqex_batch_state *batch,
 NativeStageResidentSlots &slots, int64_t row_count,
 int64_t live_batches,
 bool encode_group_id,
 bool update_aggregates) {
    const auto old_group_payload = GroupPayload();
    int32_t group_id_slot = -1;
    int64_t active = 0;
    int64_t batch_with_group_id = live_batches;
    if (encode_group_id) {
        EnsureCompositeGroup(group_spec, live_batches);
        if (single_group) {
            group_id_slot = plan.aggregate_backend->EncodeGroupKeyBatch(
                *single_group, batch,
                slots.Require(group_spec.key_slots[0],
                              "chained group key"));
        } else {
            group_id_slot =
                plan.aggregate_backend->EncodeCompositeGroupKeyBatch(
                    *composite_group, batch,
                    slots.RequireAll(group_spec.key_slots,
                                     "chained composite group key"));
        }
        slots.Assign(group_spec.group_id_slot, group_id_slot,
                     "chained group id");
        active = ActiveGroups();
        batch_with_group_id = CheckedNativeStagePayloadAdd(
            live_batches, NativeStageAppendedPayloadBytes(
                              plan, {group_spec.group_id_slot},
                              row_count));
    } else {
        if ((!single_group && !composite_group) || !grouped_program) {
            throw InternalException(
                "native chained propagated group update has no initialized group state");
        }
        group_id_slot = slots.Require(
            update_spec.group_id_slot,
            "chained propagated group id");
        active = ActiveGroups();
    }
    if (active < 0 ||
        NumericCast<uint64_t>(active) > group_spec.max_groups) {
        throw InternalException(
            "native chained active groups exceed graph bounds");
    }
    if (encode_group_id && representative_payload) {
        const auto representative_current = RepresentativePayload();
        const auto all_group_current = GroupPayload();
        if (all_group_current < representative_current) {
            throw InternalException(
                "representative payload exceeds total group payload");
        }
        auto external = CheckedNativeStagePayloadAdd(
            HashPayload(), all_group_current - representative_current);
        external = CheckedNativeStagePayloadAdd(
            external, GroupedPayload());
        external = CheckedNativeStagePayloadAdd(
            external, prepared_literals);
        external = CheckedNativeStagePayloadAdd(
            external, batch_with_group_id);
        if (source_state) {
            external = CheckedNativeStagePayloadAdd(
                external,
                NumericCast<int64_t>(
                    source_state->StageCachePayloadBytes()));
        }
        if (external >= live_budget) {
            RequireNativeStageLivePayload(
                CheckedNativeStagePayloadAdd(external, 1),
                live_budget, "representative payload capture admission");
        }
        plan.aggregate_backend->CaptureRepresentativePayload(
            *representative_payload, batch, group_id_slot,
            slots.RequireAll(
                group_spec.representative_payload_slots,
                "representative payload input"),
            active, live_budget - external);
        const auto representative_active =
            plan.aggregate_backend->RepresentativePayloadActiveGroupCount(
                *representative_payload);
        const auto representative_strings =
            plan.aggregate_backend
                ->RepresentativePayloadCurrentStringBytes(
                    *representative_payload);
        if (representative_active != active ||
            representative_strings < 0 ||
            NumericCast<uint64_t>(representative_strings) >
                graph.Budget().max_string_bytes ||
            RepresentativePayload(true) < RepresentativePayload()) {
            throw InternalException(
                "representative payload metrics violate group bounds");
        }
    }
    if (encode_group_id && GroupPayload(true) < old_group_payload) {
        throw InternalException(
            "native chained group-key peak is below its prior payload");
    }
    if (composite_group &&
        NumericCast<uint64_t>(
            plan.aggregate_backend->CompositeGroupKeyCurrentStringBytes(
                *composite_group)) > graph.Budget().max_string_bytes) {
        throw InternalException(
            "native chained composite VARCHAR bytes exceed graph bounds");
    }
    if (encode_group_id) {
        RequireLive(composite_group ? live_batches : batch_with_group_id,
                    0, "chained composite/group encode", true);
    }
    if (!update_aggregates) {
        return;
    }

    const auto old_capacity =
        plan.aggregate_backend->AllocatedGroupedAggregateCapacity(
            *grouped_program);
    const auto next_capacity = NativeStageNextGroupedCapacity(
        old_capacity, active,
        NumericCast<int64_t>(group_spec.max_groups));
    const auto reserve_peak = NativeStageGroupedReservePayloadUpper(
        grouped_shape, old_capacity, next_capacity);
    const auto without_grouped = CheckedNativeStagePayloadAdd(
        CheckedNativeStagePayloadAdd(HashPayload(), GroupPayload()),
        CheckedNativeStagePayloadAdd(prepared_literals,
                                     batch_with_group_id));
    const auto without_current_grouped = CheckedNativeStagePayloadAdd(
        without_grouped, LookupGroupedPayload());
    RequireNativeStageLivePayload(
        CheckedNativeStagePayloadAdd(without_current_grouped, reserve_peak),
        live_budget, "chained grouped reserve");
    plan.aggregate_backend->ReserveGroupedAggregate(*grouped_program,
                                                    active);
    const auto actual_capacity =
        plan.aggregate_backend->AllocatedGroupedAggregateCapacity(
            *grouped_program);
    const auto workspace = NativeStageGroupedUpdateWorkspaceUpper(
        grouped_shape, row_count, actual_capacity);
    uint64_t next_distinct_pairs = grouped_distinct_pairs;
    int64_t next_distinct_payload = grouped_distinct_payload_upper;
    if (grouped_shape.distinct_specs > 0) {
        const auto selected =
            plan.aggregate_backend->ExportBatchSelection(batch).size();
        if (selected > update_spec.max_distinct_pairs -
                           std::min<uint64_t>(grouped_distinct_pairs,
                                              update_spec.max_distinct_pairs)) {
            throw InvalidInputException(
                "native COUNT_DISTINCT selected-pair cap exceeded");
        }
        next_distinct_pairs += NumericCast<uint64_t>(selected);
        next_distinct_payload = CheckedNativeStagePayloadMultiply(
            NumericCast<int64_t>(next_distinct_pairs),
            CheckedNativeStagePayloadMultiply(
                grouped_shape.distinct_specs, 64));
    }
    RequireLive(batch_with_group_id,
                CheckedNativeStagePayloadAdd(
                    workspace,
                    next_distinct_payload -
                        grouped_distinct_payload_upper),
                "chained grouped update workspace");
    vector<tqex_grouped_aggregate_batch_input> grouped_inputs;
    unordered_set<int32_t> incompatible_inputs;
    for (const auto &aggregate : update_spec.aggregates) {
        const auto input =
            aggregate.kind == NativeStageAggregateKind::COUNT_STAR
                ? -1
                : NumericCast<int32_t>(aggregate.input_slot);
        RecordGroupedUpdateInput(
            grouped_inputs, incompatible_inputs, input,
            input < 0 ? -1
                      : slots.Require(aggregate.input_slot,
                                      "chained aggregate input"),
            NativeStageGroupedKind(aggregate.kind));
    }
    ApplyGroupedUpdateInputs(
        *plan.aggregate_backend, *grouped_program, batch, group_id_slot,
        grouped_inputs, incompatible_inputs,
        plan.grouped_update_many_policy);
    grouped_distinct_pairs = next_distinct_pairs;
    grouped_distinct_payload_upper = next_distinct_payload;
}

void NativeStageChainedExecutor::FinalizeNestedGroups(
 const NativeGroupEncodeStageSpec &inner_group_spec,
 const NativeGroupUpdateStageSpec &inner_update_spec,
 const NativeGroupEncodeStageSpec &outer_group_spec,
 const NativeGroupUpdateStageSpec &outer_update_spec,
 const NativeFinalOrderStageSpec &order_spec,
 const NativeFinalProjectStageSpec &project_spec) {
    struct MaterializedColumn {
        NativeSlotId slot;
        idx_t aggregate_index;
        bool int32_carrier;
        vector<int32_t> int32_values;
        vector<int64_t> int64_values;
        vector<uint8_t> validity;
        bool all_valid = true;
    };

    vector<NativeSlotId> materialized_slots;
    materialized_slots.insert(materialized_slots.end(),
                              outer_group_spec.key_slots.begin(),
                              outer_group_spec.key_slots.end());
    for (const auto &aggregate : outer_update_spec.aggregates) {
        if (aggregate.kind != NativeStageAggregateKind::COUNT_STAR &&
            std::find(materialized_slots.begin(),
                      materialized_slots.end(), aggregate.input_slot) ==
                materialized_slots.end()) {
            materialized_slots.push_back(aggregate.input_slot);
        }
    }
    vector<MaterializedColumn> columns;
    for (auto slot : materialized_slots) {
        optional_idx inner_aggregate_index;
        for (idx_t index = 0; index < inner_update_spec.aggregates.size();
             ++index) {
            if (inner_update_spec.aggregates[index].output_slot == slot) {
                inner_aggregate_index = index;
                break;
            }
        }
        if (!inner_aggregate_index.IsValid()) {
            throw InvalidInputException(
                "native nested grouped materialization requires outer inputs to reference inner aggregate results");
        }
        const auto &type = RequireNativeStageSlotType(plan, slot);
        if (type.physical_type != NativeStagePhysicalType::INT32 &&
            type.physical_type != NativeStagePhysicalType::INT64) {
            throw InvalidInputException(
                "native nested grouped materialization supports INT32/INT64 results only");
        }
        MaterializedColumn column;
        column.slot = slot;
        column.aggregate_index = inner_aggregate_index.GetIndex();
        column.int32_carrier =
            type.physical_type == NativeStagePhysicalType::INT32;
        columns.push_back(std::move(column));
    }

    const auto inner_active = ActiveGroups();
    const auto outer_shape = NativeStageGroupedShape(
        plan, outer_group_spec, outer_update_spec);
    const auto outer_max_groups =
        NumericCast<int64_t>(outer_group_spec.max_groups);
    const auto window_rows = std::min<int64_t>(
        std::min<int64_t>(max_morsel_rows, STANDARD_VECTOR_SIZE),
        inner_active);
    const auto window_batch_upper = NativeStageScanPayloadUpper(
        plan, materialized_slots, window_rows, 0);
    const auto window_group_id_upper = NativeStageAppendedPayloadBytes(
        plan, {outer_group_spec.group_id_slot}, window_rows);
    const auto outer_grouped_max = NativeStageGroupedOwnedPayloadUpper(
        outer_shape, outer_max_groups);
    const auto outer_update_max = NativeStageGroupedUpdateWorkspaceUpper(
        outer_shape, window_rows, outer_max_groups);
    const auto outer_reserve_max = NativeStageGroupedReservePayloadUpper(
        outer_shape, 0, outer_max_groups);
    auto fixed_without_outer_group = CheckedNativeStagePayloadAdd(
        GroupPayload(), GroupedPayload());
    fixed_without_outer_group = CheckedNativeStagePayloadAdd(
        fixed_without_outer_group, prepared_literals);
    fixed_without_outer_group = CheckedNativeStagePayloadAdd(
        fixed_without_outer_group, outer_grouped_max);
    fixed_without_outer_group = CheckedNativeStagePayloadAdd(
        fixed_without_outer_group, window_batch_upper);
    fixed_without_outer_group = CheckedNativeStagePayloadAdd(
        fixed_without_outer_group, window_group_id_upper);
    fixed_without_outer_group = CheckedNativeStagePayloadAdd(
        fixed_without_outer_group,
        std::max(outer_update_max, outer_reserve_max));
    if (fixed_without_outer_group >= live_budget) {
        RequireNativeStageLivePayload(
            CheckedNativeStagePayloadAdd(fixed_without_outer_group, 1),
            live_budget, "nested outer group admission");
    }
    const auto &outer_key_type = RequireNativeStageSlotType(
        plan, outer_group_spec.key_slots[0]);
    if (outer_key_type.nullable) {
        throw InvalidInputException(
            "native nested grouped materialization requires a non-null outer key");
    }
    auto outer_group = plan.aggregate_backend->CreateGroupKeyBounded(
        NativeStageGroupKeyScalar(outer_key_type), outer_max_groups,
        NumericCast<int64_t>(graph.Budget().max_string_bytes),
        live_budget - fixed_without_outer_group);

    vector<tqex_grouped_aggregate_spec> outer_specs;
    for (const auto &aggregate : outer_update_spec.aggregates) {
        tqex_grouped_aggregate_spec spec {};
        spec.kind = NativeStageGroupedKind(aggregate.kind);
        spec.scalar_type =
            aggregate.kind == NativeStageAggregateKind::COUNT_STAR
                ? TQEX_GROUPED_AGGREGATE_SCALAR_INT64
                : NativeStageGroupedScalar(RequireNativeStageSlotType(
                      plan, aggregate.input_slot));
        spec.input_index =
            aggregate.kind == NativeStageAggregateKind::COUNT_STAR
                ? -1
                : NumericCast<int32_t>(aggregate.input_slot);
        outer_specs.push_back(spec);
    }
    auto outer_grouped = plan.aggregate_backend->CreateGroupedBounded(
        outer_specs,
        std::min<int64_t>(1024, outer_max_groups), outer_max_groups,
        TQEX_GROUPED_AGGREGATE_SCALAR_INT64);

    for (int64_t base = 0; base < inner_active;
         base += std::max<int64_t>(window_rows, 1)) {
        const auto count = std::min(window_rows, inner_active - base);
        vector<int64_t> inner_ids(NumericCast<idx_t>(count));
        std::iota(inner_ids.begin(), inner_ids.end(), base);
        auto inner_results = plan.aggregate_backend->FinalizeGroupedSelected(
            *grouped_program, inner_ids);
        if (inner_results.size() !=
            inner_update_spec.aggregates.size() * inner_ids.size()) {
            throw InternalException(
                "native nested inner aggregate materialization arity differs");
        }
        for (auto &column : columns) {
            column.int32_values.clear();
            column.int64_values.clear();
            column.validity.assign(NumericCast<idx_t>(count), 1);
            column.all_valid = true;
            if (column.int32_carrier) {
                column.int32_values.resize(NumericCast<idx_t>(count));
            } else {
                column.int64_values.resize(NumericCast<idx_t>(count));
            }
            for (idx_t row = 0; row < NumericCast<idx_t>(count); ++row) {
                const auto &result = inner_results[
                    column.aggregate_index * NumericCast<idx_t>(count) +
                    row];
                if (result.spec_index !=
                        NumericCast<int32_t>(column.aggregate_index) ||
                    result.group_index != inner_ids[row] ||
                    result.value_kind !=
                        TQEX_GROUPED_AGGREGATE_VALUE_KIND_INT64) {
                    throw InternalException(
                        "native nested inner aggregate result identity or carrier differs");
                }
                if (result.is_null) {
                    column.validity[row] = 0;
                    column.all_valid = false;
                    continue;
                }
                if (column.int32_carrier) {
                    column.int32_values[row] =
                        NumericCast<int32_t>(result.int64_value);
                } else {
                    column.int64_values[row] = result.int64_value;
                }
            }
        }

        NativeBatchGuard batch(plan.aggregate_backend,
                               NumericCast<idx_t>(count));
        NativeStageResidentSlots resident_slots(graph);
        for (auto &column : columns) {
            const auto data =
                column.int32_carrier
                    ? static_cast<const void *>(column.int32_values.data())
                    : static_cast<const void *>(column.int64_values.data());
            const auto batch_slot = plan.aggregate_backend->AddBatchColumn(
                batch.Get(), data,
                column.int32_carrier ? TQEX_BATCH_SCALAR_INT32
                                     : TQEX_BATCH_SCALAR_INT64,
                column.all_valid ? nullptr : column.validity.data());
            resident_slots.Assign(column.slot, batch_slot,
                                  "nested materialized aggregate");
        }
        const auto outer_group_id_slot =
            plan.aggregate_backend->EncodeGroupKeyBatch(
                *outer_group, batch.Get(),
                resident_slots.Require(outer_group_spec.key_slots[0],
                                       "nested outer group key"));
        resident_slots.Assign(outer_group_spec.group_id_slot,
                              outer_group_id_slot,
                              "nested outer group id");
        const auto outer_active =
            plan.aggregate_backend->ActiveGroupCount(*outer_group);
        if (outer_active < 0 || outer_active > outer_max_groups) {
            throw InternalException(
                "native nested outer active groups exceed graph bounds");
        }
        const auto old_capacity =
            plan.aggregate_backend->AllocatedGroupedAggregateCapacity(
                *outer_grouped);
        const auto next_capacity = NativeStageNextGroupedCapacity(
            old_capacity, outer_active, outer_max_groups);
        auto requested = CheckedNativeStagePayloadAdd(
            GroupPayload(), GroupedPayload());
        requested = CheckedNativeStagePayloadAdd(requested,
                                                  prepared_literals);
        requested = CheckedNativeStagePayloadAdd(
            requested,
            plan.aggregate_backend->GroupKeyPeakPayloadBytes(
                *outer_group));
        requested = CheckedNativeStagePayloadAdd(
            requested, NativeStageGroupedReservePayloadUpper(
                           outer_shape, old_capacity, next_capacity));
        requested = CheckedNativeStagePayloadAdd(
            requested, NativeStageScanPayloadUpper(
                           plan, materialized_slots, count, 0));
        requested = CheckedNativeStagePayloadAdd(
            requested, NativeStageAppendedPayloadBytes(
                           plan, {outer_group_spec.group_id_slot}, count));
        RequireNativeStageLivePayload(
            requested, live_budget, "nested outer grouped reserve");
        plan.aggregate_backend->ReserveGroupedAggregate(*outer_grouped,
                                                        outer_active);
        const auto capacity =
            plan.aggregate_backend->AllocatedGroupedAggregateCapacity(
                *outer_grouped);
        auto update_requested = CheckedNativeStagePayloadAdd(
            GroupPayload(), GroupedPayload());
        update_requested = CheckedNativeStagePayloadAdd(
            update_requested, prepared_literals);
        update_requested = CheckedNativeStagePayloadAdd(
            update_requested,
            plan.aggregate_backend->GroupKeyPeakPayloadBytes(
                *outer_group));
        update_requested = CheckedNativeStagePayloadAdd(
            update_requested,
            NativeStageGroupedOwnedPayloadUpper(outer_shape, capacity));
        update_requested = CheckedNativeStagePayloadAdd(
            update_requested,
            NativeStageScanPayloadUpper(plan, materialized_slots, count,
                                        0));
        update_requested = CheckedNativeStagePayloadAdd(
            update_requested, NativeStageAppendedPayloadBytes(
                                  plan,
                                  {outer_group_spec.group_id_slot}, count));
        update_requested = CheckedNativeStagePayloadAdd(
            update_requested, NativeStageGroupedUpdateWorkspaceUpper(
                                  outer_shape, count, capacity));
        RequireNativeStageLivePayload(
            update_requested, live_budget,
            "nested outer grouped update");
        vector<tqex_grouped_aggregate_batch_input> grouped_inputs;
        unordered_set<int32_t> incompatible_inputs;
        for (const auto &aggregate : outer_update_spec.aggregates) {
            const auto input =
                aggregate.kind == NativeStageAggregateKind::COUNT_STAR
                    ? -1
                    : NumericCast<int32_t>(aggregate.input_slot);
            RecordGroupedUpdateInput(
                grouped_inputs, incompatible_inputs, input,
                input < 0
                    ? -1
                    : resident_slots.Require(
                          aggregate.input_slot,
                          "nested outer aggregate input"),
                NativeStageGroupedKind(aggregate.kind));
        }
        ApplyGroupedUpdateInputs(
            *plan.aggregate_backend, *outer_grouped, batch.Get(),
            outer_group_id_slot, grouped_inputs, incompatible_inputs,
            plan.grouped_update_many_policy);
    }

    const auto outer_active =
        plan.aggregate_backend->ActiveGroupCount(*outer_group);
    const auto limit = order_spec.limit < 0 ? outer_active
                                            : order_spec.limit;
    vector<tqex_grouped_order_key_spec> native_order_keys;
    for (const auto &key : order_spec.keys) {
        optional_idx aggregate_index;
        for (idx_t index = 0; index < outer_update_spec.aggregates.size();
             ++index) {
            if (outer_update_spec.aggregates[index].output_slot ==
                key.slot) {
                aggregate_index = index;
                break;
            }
        }
        if (!aggregate_index.IsValid()) {
            throw InvalidInputException(
                "native nested FINAL_ORDER keys must be aggregate-backed; planner may add hidden MIN/MAX group-key tie breaks");
        }
        tqex_grouped_order_key_spec native_key {};
        native_key.aggregate_index =
            NumericCast<int32_t>(aggregate_index.GetIndex());
        native_key.descending = key.descending ? 1 : 0;
        native_key.nulls_first = key.nulls_first ? 1 : 0;
        native_order_keys.push_back(native_key);
    }
    const auto order_workspace =
        plan.aggregate_backend->EstimateGroupedOrderedTopNWorkspace(
            *outer_grouped, native_order_keys, outer_active, limit,
            NumericCast<int64_t>(order_spec.offset));
    auto fixed_for_order = CheckedNativeStagePayloadAdd(
        GroupPayload(), GroupedPayload());
    fixed_for_order = CheckedNativeStagePayloadAdd(fixed_for_order,
                                                   prepared_literals);
    fixed_for_order = CheckedNativeStagePayloadAdd(
        fixed_for_order,
        plan.aggregate_backend->GroupKeyCurrentPayloadBytes(*outer_group));
    fixed_for_order = CheckedNativeStagePayloadAdd(
        fixed_for_order, NativeStageGroupedOwnedPayloadUpper(
                             outer_shape,
                             plan.aggregate_backend
                                 ->AllocatedGroupedAggregateCapacity(
                                     *outer_grouped)));
    RequireNativeStageLivePayload(
        CheckedNativeStagePayloadAdd(fixed_for_order, order_workspace),
        live_budget, "nested outer ordered Top-N");
    auto selected = plan.aggregate_backend->SelectGroupedOrderedTopN(
        *outer_grouped, native_order_keys, outer_active, limit,
        NumericCast<int64_t>(order_spec.offset),
        live_budget - fixed_for_order);
    if (selected.size() > graph.Budget().max_final_rows ||
        selected.size() > STANDARD_VECTOR_SIZE) {
        throw InternalException(
            "native nested selected output exceeds one DuckDB vector");
    }
    auto outer_results = plan.aggregate_backend->FinalizeGroupedSelected(
        *outer_grouped, selected);
    auto outer_keys = ExportSelectedDenseNumericKeys(
        *plan.aggregate_backend, *outer_group, selected,
        NumericCast<idx_t>(outer_active));
    if (project_spec.input_slots.size() != chunk.ColumnCount() ||
        plan.types.size() != chunk.ColumnCount()) {
        throw InternalException(
            "native nested final projection arity differs");
    }
    chunk.SetCardinality(selected.size());
    for (idx_t output = 0; output < project_spec.input_slots.size();
         ++output) {
        const auto slot = project_spec.input_slots[output];
        optional_idx aggregate_index;
        for (idx_t index = 0; index < outer_update_spec.aggregates.size();
             ++index) {
            if (outer_update_spec.aggregates[index].output_slot == slot) {
                aggregate_index = index;
                break;
            }
        }
        for (idx_t row = 0; row < selected.size(); ++row) {
            if (slot == outer_group_spec.key_slots[0]) {
                chunk.SetValue(output, row,
                               GroupedKeyValue(plan.types[output],
                                               outer_keys[row]));
            } else if (aggregate_index.IsValid()) {
                const auto &result = outer_results[
                    aggregate_index.GetIndex() * selected.size() + row];
                chunk.SetValue(
                    output, row,
                    NativeStageGroupedResultValue(plan.types[output],
                                                  result));
            } else {
                throw InternalException(
                    "native nested final projection input is unavailable");
            }
        }
    }
}

vector<int64_t> NativeStageChainedExecutor::SelectCompositeGroupComponentOrder(
 const NativeGroupEncodeStageSpec &group_spec,
 const NativeFinalOrderStageSpec &order_spec, int64_t active) {
    if (!composite_group || active < 0 ||
        NumericCast<uint64_t>(active) > graph.Budget().max_final_rows ||
        active > NumericCast<int64_t>(STANDARD_VECTOR_SIZE) ||
        order_spec.keys.empty() || order_spec.keys.size() > 8) {
        throw InvalidInputException(
            "native chained composite component ordering exceeds its bounded contract");
    }
    vector<idx_t> component_indices;
    component_indices.reserve(order_spec.keys.size());
    for (const auto &order_key : order_spec.keys) {
        optional_idx component;
        for (idx_t index = 0; index < group_spec.key_slots.size();
             ++index) {
            if (group_spec.key_slots[index] == order_key.slot) {
                component = index;
                break;
            }
        }
        if (!component.IsValid()) {
            throw InvalidInputException(
                "native chained composite component order keys must all be group-key slots");
        }
        component_indices.push_back(component.GetIndex());
    }
    vector<int64_t> dense_ids(NumericCast<idx_t>(active));
    std::iota(dense_ids.begin(), dense_ids.end(), int64_t(0));
    if (dense_ids.empty()) {
        return dense_ids;
    }

    const auto sort_payload = CheckedNativeStagePayloadAdd(
        ProjectedBatchPayloadUpper(
            [&]() {
                vector<NativeSlotId> slots;
                for (const auto &key : order_spec.keys) {
                    slots.push_back(key.slot);
                }
                return slots;
            }(),
            active),
        CheckedNativeStagePayloadMultiply(active, 256));
    RequireLive(0, sort_payload,
                "chained composite component stable order");

    NativeSelectedVarcharByteBudget varchar_budget(
        NumericCast<int64_t>(graph.Budget().max_string_bytes));
    vector<NativeDenseCompositeComponent> components;
    components.reserve(component_indices.size());
    for (auto component_index : component_indices) {
        components.push_back(
            plan.aggregate_backend->ExportSelectedDenseCompositeComponent(
                *composite_group,
                NumericCast<int32_t>(component_index), dense_ids,
                varchar_budget));
    }
    NativeBatchGuard sort_batch(plan.aggregate_backend,
                                NumericCast<idx_t>(active));
    vector<vector<int32_t>> int32_columns;
    int32_columns.reserve(components.size());
    vector<tqex_sort_batch_key_spec> sort_keys;
    sort_keys.reserve(order_spec.keys.size());
    for (idx_t order_index = 0; order_index < order_spec.keys.size();
         ++order_index) {
        const auto component_index = component_indices[order_index];
        const auto &component = components[order_index];
        const auto &type = RequireNativeStageSlotType(
            plan, group_spec.key_slots[component_index]);
        if (component.validity.size() != dense_ids.size() ||
            component.dense_ids != dense_ids) {
            throw InternalException(
                "native chained composite component export is inconsistent");
        }
        int32_t batch_slot = -1;
        int32_t sort_scalar = 0;
        if (type.physical_type == NativeStagePhysicalType::STRING) {
            if (component.offsets.size() != dense_ids.size() + 1 ||
                component.offsets.back() !=
                    NumericCast<int64_t>(component.bytes.size())) {
                throw InternalException(
                    "native chained composite VARCHAR order component is incomplete");
            }
            batch_slot = plan.aggregate_backend->AddBatchStringColumn(
                sort_batch.Get(), component.offsets.data(),
                component.bytes.empty() ? nullptr
                                        : component.bytes.data(),
                NumericCast<int64_t>(component.bytes.size()),
                component.validity.data(), nullptr);
            sort_scalar = TQEX_SORT_SCALAR_STRING;
        } else if (type.physical_type ==
                   NativeStagePhysicalType::INT64) {
            if (component.values.size() != dense_ids.size()) {
                throw InternalException(
                    "native chained composite INT64 order component is incomplete");
            }
            batch_slot = plan.aggregate_backend->AddBatchColumn(
                sort_batch.Get(), component.values.data(),
                TQEX_BATCH_SCALAR_INT64, component.validity.data());
            sort_scalar = TQEX_SORT_SCALAR_INT64;
        } else if (type.physical_type ==
                   NativeStagePhysicalType::INT32) {
            if (component.values.size() != dense_ids.size()) {
                throw InternalException(
                    "native chained composite INT32 order component is incomplete");
            }
            int32_columns.emplace_back(component.values.size());
            auto &values = int32_columns.back();
            for (idx_t row = 0; row < component.values.size(); ++row) {
                values[row] = NumericCast<int32_t>(
                    component.values[row]);
            }
            batch_slot = plan.aggregate_backend->AddBatchColumn(
                sort_batch.Get(), values.data(),
                TQEX_BATCH_SCALAR_INT32, component.validity.data());
            sort_scalar = TQEX_SORT_SCALAR_INT32;
        } else {
            throw InvalidInputException(
                "native chained composite order component type is unsupported");
        }
        tqex_sort_batch_key_spec sort_key {};
        sort_key.slot = batch_slot;
        sort_key.scalar_type = sort_scalar;
        sort_key.descending = order_spec.keys[order_index].descending;
        sort_key.nulls_first = order_spec.keys[order_index].nulls_first;
        sort_keys.push_back(sort_key);
    }
    auto positions = plan.aggregate_backend->SortRowIndicesBatch(
        sort_batch.Get(), sort_keys, -1, 0);
    if (positions.size() != dense_ids.size()) {
        throw InternalException(
            "native chained composite component sort is incomplete");
    }
    vector<int64_t> selected;
    selected.reserve(positions.size());
    for (auto position : positions) {
        if (position < 0 || position >= active) {
            throw InternalException(
                "native chained composite component sort position is out of range");
        }
        selected.push_back(dense_ids[NumericCast<idx_t>(position)]);
    }
    return selected;
}

vector<int64_t> NativeStageChainedExecutor::SelectSingleStringGroupMixedOrder(
 const NativeGroupEncodeStageSpec &group_spec,
 const NativeGroupUpdateStageSpec &update_spec,
 const NativeFinalOrderStageSpec &order_spec, int64_t active) {
    if (!single_group || group_spec.key_slots.size() != 1 ||
        RequireNativeStageSlotType(plan, group_spec.key_slots[0])
                .physical_type != NativeStagePhysicalType::STRING ||
        order_spec.limit < 0 || order_spec.keys.empty()) {
        throw InvalidInputException(
            "native mixed grouped order requires one VARCHAR group key and a bounded window");
    }
    vector<int64_t> dense_ids(NumericCast<idx_t>(active));
    std::iota(dense_ids.begin(), dense_ids.end(), int64_t(0));
    auto results = plan.aggregate_backend->FinalizeGroupedSelected(
        *grouped_program, dense_ids);
    if (results.size() !=
        update_spec.aggregates.size() * dense_ids.size()) {
        throw InternalException(
            "native mixed grouped order aggregate export is incomplete");
    }
    NativeSelectedVarcharByteBudget varchar_budget(
        NumericCast<int64_t>(graph.Budget().max_string_bytes));
    const auto null_group_id =
        plan.aggregate_backend->NullGroupId(*single_group);
    auto string_keys = ExportSelectedDenseStringKeys(
        *plan.aggregate_backend, *single_group, dense_ids,
        NumericCast<idx_t>(active), null_group_id, varchar_budget);
    vector<uint8_t> string_validity(NumericCast<idx_t>(active), 1);
    if (null_group_id >= 0 && null_group_id < active) {
        string_validity[NumericCast<idx_t>(null_group_id)] = 0;
    }
    NativeBatchGuard sort_batch(plan.aggregate_backend,
                                NumericCast<idx_t>(active));
    vector<vector<int64_t>> aggregate_values;
    vector<vector<uint8_t>> aggregate_validity;
    vector<tqex_sort_batch_key_spec> native_keys;
    aggregate_values.reserve(order_spec.keys.size());
    aggregate_validity.reserve(order_spec.keys.size());
    native_keys.reserve(order_spec.keys.size());
    for (const auto &key : order_spec.keys) {
        tqex_sort_batch_key_spec native_key {};
        if (key.slot == group_spec.key_slots[0]) {
            native_key.slot = plan.aggregate_backend->AddBatchStringColumn(
                sort_batch.Get(), string_keys.offsets.data(),
                string_keys.bytes.empty() ? nullptr
                                          : string_keys.bytes.data(),
                NumericCast<int64_t>(string_keys.bytes.size()),
                string_validity.data(), nullptr);
            native_key.scalar_type = TQEX_SORT_SCALAR_STRING;
        } else {
            optional_idx aggregate_index;
            for (idx_t index = 0;
                 index < update_spec.aggregates.size(); ++index) {
                if (update_spec.aggregates[index].output_slot == key.slot) {
                    aggregate_index = index;
                    break;
                }
            }
            if (!aggregate_index.IsValid()) {
                throw InvalidInputException(
                    "native mixed grouped order key is not group- or aggregate-backed");
            }
            aggregate_values.emplace_back(NumericCast<idx_t>(active));
            aggregate_validity.emplace_back(NumericCast<idx_t>(active));
            auto &values = aggregate_values.back();
            auto &validity = aggregate_validity.back();
            for (idx_t row = 0; row < dense_ids.size(); ++row) {
                const auto &result = results[
                    aggregate_index.GetIndex() * dense_ids.size() + row];
                if (result.spec_index != NumericCast<int32_t>(
                                             aggregate_index.GetIndex()) ||
                    result.group_index != dense_ids[row] ||
                    (!result.is_null &&
                     result.value_kind !=
                         TQEX_GROUPED_AGGREGATE_VALUE_KIND_INT64)) {
                    throw InternalException(
                        "native mixed grouped order aggregate result is invalid");
                }
                validity[row] = result.is_null ? 0 : 1;
                values[row] = result.is_null ? 0 : result.int64_value;
            }
            native_key.slot = plan.aggregate_backend->AddBatchColumn(
                sort_batch.Get(), values.data(),
                TQEX_BATCH_SCALAR_INT64, validity.data());
            native_key.scalar_type = TQEX_SORT_SCALAR_INT64;
        }
        native_key.descending = key.descending ? 1 : 0;
        native_key.nulls_first = key.nulls_first ? 1 : 0;
        native_keys.push_back(native_key);
    }
    auto positions = plan.aggregate_backend->SortRowIndicesBatch(
        sort_batch.Get(), native_keys, order_spec.limit,
        NumericCast<int64_t>(order_spec.offset));
    vector<int64_t> selected;
    selected.reserve(positions.size());
    for (auto position : positions) {
        if (position < 0 || position >= active) {
            throw InternalException(
                "native mixed grouped order returned an invalid position");
        }
        selected.push_back(dense_ids[NumericCast<idx_t>(position)]);
    }
    return selected;
}

vector<int64_t> NativeStageChainedExecutor::SelectCompositeMixedOrder(
 const NativeGroupEncodeStageSpec &group_spec,
 const NativeGroupUpdateStageSpec &update_spec,
 const NativeFinalOrderStageSpec &order_spec, int64_t active) {
    if (!composite_group || group_spec.key_slots.size() < 2 ||
        order_spec.keys.empty()) {
        throw InvalidInputException(
            "native composite mixed order requires a composite group state");
    }
    vector<int64_t> dense_ids(NumericCast<idx_t>(active));
    std::iota(dense_ids.begin(), dense_ids.end(), int64_t(0));
    auto aggregate_results =
        plan.aggregate_backend->FinalizeGroupedSelected(
            *grouped_program, dense_ids);
    if (aggregate_results.size() !=
        update_spec.aggregates.size() * dense_ids.size()) {
        throw InternalException(
            "native composite mixed order aggregate export is incomplete");
    }
    NativeSelectedVarcharByteBudget varchar_budget(
        NumericCast<int64_t>(graph.Budget().max_string_bytes));
    NativeBatchGuard sort_batch(plan.aggregate_backend,
                                NumericCast<idx_t>(active));
    vector<NativeDenseCompositeComponent> components;
    vector<vector<int64_t>> aggregate_values;
    vector<vector<uint8_t>> aggregate_validity;
    vector<vector<int32_t>> int32_values;
    vector<tqex_sort_batch_key_spec> native_keys;
    components.reserve(order_spec.keys.size());
    aggregate_values.reserve(order_spec.keys.size());
    aggregate_validity.reserve(order_spec.keys.size());
    int32_values.reserve(order_spec.keys.size());
    for (const auto &key : order_spec.keys) {
        optional_idx aggregate_index;
        optional_idx component_index;
        for (idx_t index = 0; index < update_spec.aggregates.size(); ++index) {
            if (update_spec.aggregates[index].output_slot == key.slot) {
                aggregate_index = index;
                break;
            }
        }
        for (idx_t index = 0; index < group_spec.key_slots.size(); ++index) {
            if (group_spec.key_slots[index] == key.slot) {
                component_index = index;
                break;
            }
        }
        tqex_sort_batch_key_spec native_key {};
        if (aggregate_index.IsValid()) {
            aggregate_values.emplace_back(NumericCast<idx_t>(active));
            aggregate_validity.emplace_back(NumericCast<idx_t>(active));
            auto &values = aggregate_values.back();
            auto &validity = aggregate_validity.back();
            for (idx_t row = 0; row < dense_ids.size(); ++row) {
                const auto &result = aggregate_results[
                    aggregate_index.GetIndex() * dense_ids.size() + row];
                if (result.spec_index != NumericCast<int32_t>(
                                             aggregate_index.GetIndex()) ||
                    result.group_index != dense_ids[row] ||
                    (!result.is_null &&
                     result.value_kind !=
                         TQEX_GROUPED_AGGREGATE_VALUE_KIND_INT64)) {
                    throw InternalException(
                        "native composite mixed order aggregate result is invalid");
                }
                validity[row] = result.is_null ? 0 : 1;
                values[row] = result.is_null ? 0 : result.int64_value;
            }
            native_key.slot = plan.aggregate_backend->AddBatchColumn(
                sort_batch.Get(), values.data(), TQEX_BATCH_SCALAR_INT64,
                validity.data());
            native_key.scalar_type = TQEX_SORT_SCALAR_INT64;
        } else if (component_index.IsValid()) {
            components.push_back(
                ExportSelectedDenseCompositeComponentPaged(
                    *plan.aggregate_backend, *composite_group,
                    NumericCast<int32_t>(component_index.GetIndex()),
                    dense_ids, varchar_budget));
            const auto &component = components.back();
            const auto &type = RequireNativeStageSlotType(
                plan, group_spec.key_slots[component_index.GetIndex()]);
            if (component.dense_ids != dense_ids ||
                component.validity.size() != dense_ids.size()) {
                throw InternalException(
                    "native composite mixed order key export is inconsistent");
            }
            if (type.physical_type == NativeStagePhysicalType::STRING) {
                native_key.slot =
                    plan.aggregate_backend->AddBatchStringColumn(
                        sort_batch.Get(), component.offsets.data(),
                        component.bytes.empty() ? nullptr
                                                : component.bytes.data(),
                        NumericCast<int64_t>(component.bytes.size()),
                        component.validity.data(), nullptr);
                native_key.scalar_type = TQEX_SORT_SCALAR_STRING;
            } else if (type.physical_type ==
                       NativeStagePhysicalType::INT64) {
                native_key.slot = plan.aggregate_backend->AddBatchColumn(
                    sort_batch.Get(), component.values.data(),
                    TQEX_BATCH_SCALAR_INT64,
                    component.validity.data());
                native_key.scalar_type = TQEX_SORT_SCALAR_INT64;
            } else if (type.physical_type ==
                       NativeStagePhysicalType::INT32) {
                int32_values.emplace_back(component.values.size());
                for (idx_t row = 0; row < component.values.size(); ++row) {
                    int32_values.back()[row] =
                        NumericCast<int32_t>(component.values[row]);
                }
                native_key.slot = plan.aggregate_backend->AddBatchColumn(
                    sort_batch.Get(), int32_values.back().data(),
                    TQEX_BATCH_SCALAR_INT32,
                    component.validity.data());
                native_key.scalar_type = TQEX_SORT_SCALAR_INT32;
            } else {
                throw InvalidInputException(
                    "native composite mixed order group component type is unsupported");
            }
        } else {
            throw InvalidInputException(
                "native composite mixed order key is not group- or aggregate-backed");
        }
        native_key.descending = key.descending ? 1 : 0;
        native_key.nulls_first = key.nulls_first ? 1 : 0;
        native_keys.push_back(native_key);
    }
    auto positions = plan.aggregate_backend->SortRowIndicesBatch(
        sort_batch.Get(), native_keys, order_spec.limit,
        NumericCast<int64_t>(order_spec.offset));
    vector<int64_t> selected;
    selected.reserve(positions.size());
    for (auto position : positions) {
        if (position < 0 || position >= active) {
            throw InternalException(
                "native composite mixed order returned an invalid position");
        }
        selected.push_back(dense_ids[NumericCast<idx_t>(position)]);
    }
    return selected;
}

void NativeStageChainedExecutor::FinalizeOutput(const NativeGroupEncodeStageSpec &group_spec,
 const NativeGroupUpdateStageSpec &update_spec,
 const NativeFinalOrderStageSpec &order_spec,
 const NativeFinalProjectStageSpec &project_spec,
 const hugeint_t *having_threshold) {
    if (representative_payload &&
        !representative_validation_finalized) {
        plan.aggregate_backend
            ->FinalizeRepresentativePayloadValidation(
                *representative_payload);
        representative_validation_finalized = true;
    }
    const auto active = ActiveGroups();
    const auto limit = order_spec.limit < 0 ? active : order_spec.limit;
    vector<int64_t> selected;
    vector<tqex_grouped_order_key_spec> aggregate_order_keys;
    bool all_aggregate = true;
    optional_idx seen_count_aggregate_index;
    for (idx_t index = 0; index < update_spec.aggregates.size(); ++index) {
        if (update_spec.aggregates[index].kind ==
            NativeStageAggregateKind::COUNT_STAR) {
            seen_count_aggregate_index = index;
            break;
        }
    }
    const auto filter_seen_groups = [&](const vector<int64_t> &candidates) {
        if (!seen_count_aggregate_index.IsValid() ||
            candidates.empty()) {
            return candidates;
        }
        const auto candidate_results =
            plan.aggregate_backend->FinalizeGroupedSelected(
                *grouped_program, candidates);
        if (candidate_results.size() !=
            update_spec.aggregates.size() * candidates.size()) {
            throw InternalException(
                "native seen-group marker result arity differs");
        }
        vector<int64_t> visible;
        visible.reserve(candidates.size());
        const auto result_base =
            seen_count_aggregate_index.GetIndex() * candidates.size();
        for (idx_t row = 0; row < candidates.size(); ++row) {
            const auto &count = candidate_results[result_base + row];
            if (count.spec_index != NumericCast<int32_t>(
                                        seen_count_aggregate_index
                                            .GetIndex()) ||
                count.group_index != candidates[row] || count.is_null ||
                count.value_kind !=
                    TQEX_GROUPED_AGGREGATE_VALUE_KIND_INT64 ||
                count.int64_value < 0) {
                throw InternalException(
                    "native seen-group COUNT marker is invalid");
            }
            if (count.int64_value > 0) {
                visible.push_back(candidates[row]);
            }
        }
        return visible;
    };
    for (const auto &key : order_spec.keys) {
        optional_idx aggregate_index;
        for (idx_t index = 0; index < update_spec.aggregates.size(); ++index) {
            if (update_spec.aggregates[index].output_slot == key.slot) {
                aggregate_index = index;
                break;
            }
        }
        if (!aggregate_index.IsValid()) {
            all_aggregate = false;
            break;
        }
        tqex_grouped_order_key_spec native_key {};
        native_key.aggregate_index =
            NumericCast<int32_t>(aggregate_index.GetIndex());
        native_key.descending = key.descending ? 1 : 0;
        native_key.nulls_first = key.nulls_first ? 1 : 0;
        aggregate_order_keys.push_back(native_key);
    }
    if (all_aggregate) {
        const auto ordered_limit = having_threshold ? active : limit;
        const auto ordered_offset =
            having_threshold ? 0 : NumericCast<int64_t>(order_spec.offset);
        const auto workspace =
            plan.aggregate_backend->EstimateGroupedOrderedTopNWorkspace(
                *grouped_program, aggregate_order_keys, active,
                ordered_limit, ordered_offset);
        RequireLive(0, workspace, "chained grouped ordered Top-N");
        const auto fixed = CheckedNativeStagePayloadAdd(
            CheckedNativeStagePayloadAdd(HashPayload(), GroupPayload()),
            CheckedNativeStagePayloadAdd(GroupedPayload(),
                                         prepared_literals));
        if (seen_count_aggregate_index.IsValid() &&
            !having_threshold) {
            const auto offset = NumericCast<int64_t>(order_spec.offset);
            const auto target = order_spec.limit < 0
                                    ? active
                                    : std::min<int64_t>(
                                          active,
                                          CheckedNativeStagePayloadAdd(
                                              offset,
                                              order_spec.limit));
            int64_t window = std::min<int64_t>(
                active, std::max<int64_t>(target, 1));
            vector<int64_t> visible;
            while (window > 0) {
                const auto window_workspace =
                    plan.aggregate_backend
                        ->EstimateGroupedOrderedTopNWorkspace(
                            *grouped_program, aggregate_order_keys,
                            active, window, 0);
                RequireLive(0, window_workspace,
                            "seen-group ordered Top-N");
                auto candidates =
                    plan.aggregate_backend->SelectGroupedOrderedTopN(
                        *grouped_program, aggregate_order_keys, active,
                        window, 0, live_budget - fixed);
                visible = filter_seen_groups(candidates);
                if (visible.size() >= NumericCast<idx_t>(target) ||
                    window == active) {
                    break;
                }
                window = std::min<int64_t>(
                    active, std::max<int64_t>(window + 1, window * 2));
            }
            const auto begin = std::min<idx_t>(
                NumericCast<idx_t>(order_spec.offset), visible.size());
            const auto available = visible.size() - begin;
            const auto count = order_spec.limit < 0
                                   ? available
                                   : std::min<idx_t>(
                                         NumericCast<idx_t>(
                                             order_spec.limit),
                                         available);
            selected.assign(visible.begin() + begin,
                            visible.begin() + begin + count);
        } else {
            selected = plan.aggregate_backend->SelectGroupedOrderedTopN(
                *grouped_program, aggregate_order_keys, active,
                ordered_limit, ordered_offset,
                live_budget - fixed);
        }
        if (having_threshold) {
            vector<int64_t> dense_ids(NumericCast<idx_t>(active));
            std::iota(dense_ids.begin(), dense_ids.end(), int64_t(0));
            NativeBatchGuard predicate_batch(plan.aggregate_backend,
                                             NumericCast<idx_t>(active));
            const auto dense_slot = plan.aggregate_backend->AddBatchColumn(
                predicate_batch.Get(), dense_ids.data(),
                TQEX_BATCH_SCALAR_INT64, nullptr);
            const auto predicate_slot =
                plan.aggregate_backend
                    ->GatherGroupedSumGreaterThanFromBatch(
                        *grouped_program,
                        NumericCast<int32_t>(
                            order_spec.having_sum_aggregate_index),
                        having_threshold->lower,
                        having_threshold->upper,
                        predicate_batch.Get(), dense_slot);
            plan.aggregate_backend->IntersectBatchSelectionBool(
                predicate_batch.Get(), predicate_slot);
            const auto surviving =
                plan.aggregate_backend->ExportBatchSelection(
                    predicate_batch.Get());
            std::unordered_set<int64_t> surviving_set(
                surviving.begin(), surviving.end());
            vector<int64_t> filtered;
            filtered.reserve(surviving.size());
            for (auto group_id : selected) {
                if (surviving_set.find(group_id) !=
                    surviving_set.end()) {
                    filtered.push_back(group_id);
                }
            }
            const auto begin = std::min<idx_t>(
                NumericCast<idx_t>(order_spec.offset), filtered.size());
            const auto available = filtered.size() - begin;
            const auto count = order_spec.limit < 0
                                   ? available
                                   : std::min<idx_t>(
                                         NumericCast<idx_t>(
                                             order_spec.limit),
                                         available);
            selected.assign(filtered.begin() + begin,
                            filtered.begin() + begin + count);
        }
    } else if (composite_group &&
               order_spec.limit < 0 && order_spec.offset == 0) {
        const bool has_aggregate_key = std::find_if(
            order_spec.keys.begin(), order_spec.keys.end(),
            [&](const NativeStageOrderKeySpec &key) {
                return std::find_if(
                    update_spec.aggregates.begin(),
                    update_spec.aggregates.end(),
                    [&](const NativeStageAggregateSpec &aggregate) {
                        return aggregate.output_slot == key.slot;
                    }) != update_spec.aggregates.end();
            }) != order_spec.keys.end();
        selected = has_aggregate_key
                       ? SelectCompositeMixedOrder(
                             group_spec, update_spec, order_spec, active)
                       : SelectCompositeGroupComponentOrder(
                             group_spec, order_spec, active);
    } else if (single_group && order_spec.keys.size() == 1 &&
               order_spec.keys[0].slot == group_spec.key_slots[0]) {
        selected = plan.aggregate_backend->SelectGroupKeyTopN(
            *single_group, order_spec.keys[0].descending,
            order_spec.keys[0].nulls_first, limit,
            NumericCast<int64_t>(order_spec.offset));
    } else if (single_group &&
               RequireNativeStageSlotType(plan,
                                          group_spec.key_slots[0])
                       .physical_type ==
                   NativeStagePhysicalType::STRING &&
               std::find_if(
                   order_spec.keys.begin(), order_spec.keys.end(),
                   [&](const NativeStageOrderKeySpec &key) {
                       return key.slot == group_spec.key_slots[0];
                   }) != order_spec.keys.end()) {
        selected = SelectSingleStringGroupMixedOrder(
            group_spec, update_spec, order_spec, active);
    } else {
        throw InvalidInputException(
            "native chained FINAL_ORDER requires aggregate-backed keys; planner may add hidden MIN/MAX for group-key tie breaks");
    }
    if (selected.size() > graph.Budget().max_final_rows ||
        (!materialized_output &&
         selected.size() > STANDARD_VECTOR_SIZE)) {
        throw InternalException(
            "native chained selected output exceeds its physical bound");
    }
    auto results = plan.aggregate_backend->FinalizeGroupedSelected(
        *grouped_program, selected);
    if (results.size() != update_spec.aggregates.size() * selected.size()) {
        throw InternalException(
            "native chained aggregate result arity differs");
    }

    vector<NativeDenseCompositeComponent> composite_values;
    vector<NativeDenseCompositeComponent> representative_values;
    NativeDenseStringKeys string_values;
    vector<int64_t> numeric_values;
    int64_t null_group_id = -1;
    NativeSelectedVarcharByteBudget varchar_budget(
        NumericCast<int64_t>(graph.Budget().max_string_bytes));
    if (composite_group) {
        for (idx_t component = 0; component < group_spec.key_slots.size();
             ++component) {
            composite_values.push_back(
                ExportSelectedDenseCompositeComponentPaged(
                    *plan.aggregate_backend, *composite_group,
                    NumericCast<int32_t>(component), selected,
                    varchar_budget));
        }
    } else {
        const auto &type = RequireNativeStageSlotType(
            plan, group_spec.key_slots[0]);
        null_group_id = plan.aggregate_backend->NullGroupId(*single_group);
        if (type.physical_type == NativeStagePhysicalType::STRING) {
            string_values = ExportSelectedDenseStringKeys(
                *plan.aggregate_backend, *single_group, selected,
                NumericCast<idx_t>(active), null_group_id,
                varchar_budget);
        } else {
            numeric_values = ExportSelectedDenseNumericKeys(
                *plan.aggregate_backend, *single_group, selected,
                NumericCast<idx_t>(active));
        }
    }
    if (representative_payload) {
        const auto representative_current = RepresentativePayload();
        const auto all_group_current = GroupPayload();
        if (all_group_current < representative_current) {
            throw InternalException(
                "representative payload exceeds total group payload at final export");
        }
        auto external = CheckedNativeStagePayloadAdd(
            HashPayload(), all_group_current - representative_current);
        external = CheckedNativeStagePayloadAdd(external,
                                                GroupedPayload());
        external = CheckedNativeStagePayloadAdd(external,
                                                prepared_literals);
        if (source_state) {
            external = CheckedNativeStagePayloadAdd(
                external,
                NumericCast<int64_t>(
                    source_state->StageCachePayloadBytes()));
        }
        if (external >= live_budget) {
            RequireNativeStageLivePayload(
                CheckedNativeStagePayloadAdd(external, 1), live_budget,
                "representative selected export admission");
        }
        representative_values = plan.aggregate_backend
                                    ->ExportSelectedRepresentativePayloadComponents(
                                        *representative_payload, selected,
                                        varchar_budget,
                                        live_budget - external);
        if (representative_values.size() !=
            group_spec.representative_payload_slots.size()) {
            throw InternalException(
                "representative selected export component count differs");
        }
        for (const auto &component : representative_values) {
            if (component.dense_ids != selected) {
                throw InternalException(
                    "representative payload selected export order differs");
            }
        }
    }

    if (project_spec.input_slots.size() != plan.types.size() ||
        (!materialized_output &&
         plan.types.size() != chunk.ColumnCount())) {
        throw InternalException(
            "native chained final projection arity differs");
    }
    if (materialized_output) {
        materialized_output->assign(plan.types.size(), {});
        for (auto &column : *materialized_output) {
            column.reserve(selected.size());
        }
    } else {
        chunk.SetCardinality(selected.size());
    }
    const auto emit = [&](idx_t output, idx_t row, Value value) {
        if (materialized_output) {
            (*materialized_output)[output].push_back(std::move(value));
        } else {
            chunk.SetValue(output, row, std::move(value));
        }
    };
    for (idx_t output = 0; output < project_spec.input_slots.size(); ++output) {
        const auto slot = project_spec.input_slots[output];
        const NativeFinalProjectRatioSpec *ratio = nullptr;
        for (const auto &candidate : project_spec.ratios) {
            if (candidate.output_index == output) {
                ratio = &candidate;
                break;
            }
        }
        optional_idx key_index;
        optional_idx representative_index;
        optional_idx aggregate_index;
        optional_idx denominator_aggregate_index;
        for (idx_t index = 0; index < group_spec.key_slots.size(); ++index) {
            if (group_spec.key_slots[index] == slot) {
                key_index = index;
                break;
            }
        }
        for (idx_t index = 0;
             index < group_spec.representative_payload_slots.size();
             ++index) {
            if (group_spec.representative_payload_slots[index] == slot) {
                representative_index = index;
                break;
            }
        }
        for (idx_t index = 0; index < update_spec.aggregates.size(); ++index) {
            if (update_spec.aggregates[index].output_slot == slot) {
                aggregate_index = index;
            }
            if (ratio &&
                update_spec.aggregates[index].output_slot ==
                    ratio->denominator_slot) {
                denominator_aggregate_index = index;
            }
        }
        for (idx_t row = 0; row < selected.size(); ++row) {
            if (ratio) {
                if (!aggregate_index.IsValid() ||
                    !denominator_aggregate_index.IsValid()) {
                    throw InternalException(
                        "native chained ratio aggregate inputs are unavailable");
                }
                const auto &numerator = results[
                    aggregate_index.GetIndex() * selected.size() + row];
                const auto &denominator = results[
                    denominator_aggregate_index.GetIndex() *
                        selected.size() +
                    row];
                emit(
                    output, row,
                    NativeStageGroupedRatioValue(plan.types[output],
                                                 numerator,
                                                 denominator));
            } else if (key_index.IsValid()) {
                if (composite_group) {
                    NativeGroupedKeySpec key;
                    key.logical_type = plan.types[output];
                    key.encoder_scalar_type =
                        composite_key_scalars[key_index.GetIndex()];
                    emit(
                        output, row,
                        GroupedCompositeKeyValue(
                            key, composite_values[key_index.GetIndex()],
                            row, selected.size()));
                } else if (RequireNativeStageSlotType(plan, slot)
                               .physical_type ==
                           NativeStagePhysicalType::STRING) {
                    emit(
                        output, row,
                        selected[row] == null_group_id
                            ? Value(plan.types[output])
                            : GroupedStringKeyValue(
                                  string_values, row, selected.size()));
                } else {
                    emit(
                        output, row,
                        selected[row] == null_group_id
                            ? Value(plan.types[output])
                            : GroupedKeyValue(plan.types[output],
                                              numeric_values[row]));
                }
            } else if (representative_index.IsValid()) {
                NativeGroupedKeySpec key;
                key.logical_type = plan.types[output];
                key.encoder_scalar_type =
                    representative_payload_scalars[
                        representative_index.GetIndex()];
                emit(
                    output, row,
                    GroupedCompositeKeyValue(
                        key,
                        representative_values[
                            representative_index.GetIndex()],
                        row, selected.size()));
            } else if (aggregate_index.IsValid()) {
                const auto &result =
                    results[aggregate_index.GetIndex() * selected.size() +
                            row];
                if (result.spec_index !=
                        NumericCast<int32_t>(aggregate_index.GetIndex()) ||
                    result.group_index != selected[row]) {
                    throw InternalException(
                        "native chained aggregate result identity differs");
                }
                emit(output, row, NativeStageGroupedResultValue(
                                      plan.types[output], result));
            } else {
                throw InternalException(
                    "native chained final projection input is unavailable");
            }
        }
    }
}

} // namespace exec_detail
} // namespace tqex
} // namespace duckdb
