// SPDX-License-Identifier: Apache-2.0
// Single-hash stage graph executor and chained executor streaming/hash/payload methods.
#include "runtime/exec_internal.hpp"

namespace duckdb {
namespace tqex {
namespace exec_detail {

SourceResultType ExecuteNativeStageGraphSingleHash(ExecutionContext &context,
                                                   DataChunk &chunk,
                                                   const NativePlan &plan) {
    if (!plan.stage_graph || !plan.aggregate_backend) {
        throw InternalException(
            "native stage execution requires a prepared graph and backend");
    }
    const auto validation = ValidateNativeStageGraph(*plan.stage_graph);
    if (!validation.valid) {
        throw InternalException("native stage graph failed physical validation: %s",
                                validation.error);
    }
    const auto &graph = *plan.stage_graph;
    const auto &project_node =
        RequireSingleNativeStageKind(plan, NativeStageKind::FINAL_PROJECT);
    if (graph.Sink() != project_node.id) {
        throw InternalException(
            "native stage final project is not the declared sink");
    }
    const auto &order_node = RequireNativeStageDataDependency(
        plan, project_node, NativeStageKind::FINAL_ORDER);
    const auto &update_node = RequireNativeStageDataDependency(
        plan, order_node, NativeStageKind::GROUP_UPDATE);
    const auto &group_node = RequireNativeStageDataDependency(
        plan, update_node, NativeStageKind::GROUP_ENCODE);
    const auto &group_input_node =
        RequireNativeStageDataDependency(plan, group_node);
    const NativeStageNode *post_evaluate_node = nullptr;
    const NativeStageNode *probe_node = nullptr;
    if (group_input_node.kind == NativeStageKind::EVALUATE) {
        post_evaluate_node = &group_input_node;
        probe_node = &RequireNativeStageDataDependency(
            plan, group_input_node, NativeStageKind::HASH_PROBE);
    } else if (group_input_node.kind == NativeStageKind::HASH_PROBE) {
        probe_node = &group_input_node;
    } else {
        throw InternalException(
            "native stage grouping input must be HASH_PROBE or EVALUATE");
    }
    const auto &build_node =
        RequireSingleNativeStageKind(plan, NativeStageKind::HASH_BUILD);
    const auto build_pipeline =
        ResolveNativeStageInputPipeline(plan, build_node);
    const auto probe_pipeline =
        ResolveNativeStageInputPipeline(plan, *probe_node);
    const auto &build_scan_node = *build_pipeline.scan;
    const auto &probe_scan_node = *probe_pipeline.scan;
    const auto *build_evaluate_node = build_pipeline.evaluate;
    const auto *probe_evaluate_node = probe_pipeline.evaluate;
    if (build_scan_node.id == probe_scan_node.id ||
        (build_evaluate_node && post_evaluate_node &&
         build_evaluate_node->id == post_evaluate_node->id) ||
        (probe_evaluate_node && post_evaluate_node &&
         probe_evaluate_node->id == post_evaluate_node->id)) {
        throw InternalException(
            "native stage build and probe pipelines are not distinct");
    }

    if (build_scan_node.spec_index >= graph.Scans().size() ||
        probe_scan_node.spec_index >= graph.Scans().size() ||
        build_node.spec_index >= graph.HashBuilds().size() ||
        probe_node->spec_index >= graph.HashProbes().size() ||
        group_node.spec_index >= graph.GroupEncodes().size() ||
        update_node.spec_index >= graph.GroupUpdates().size() ||
        order_node.spec_index >= graph.FinalOrders().size() ||
        project_node.spec_index >= graph.FinalProjects().size()) {
        throw InternalException(
            "native stage kind-specific spec index is out of range");
    }
    const auto &build_scan_spec = graph.Scans()[build_scan_node.spec_index];
    const auto &probe_scan_spec = graph.Scans()[probe_scan_node.spec_index];
    const auto &hash_build_spec = graph.HashBuilds()[build_node.spec_index];
    const auto &hash_probe_spec = graph.HashProbes()[probe_node->spec_index];
    const auto &group_spec = graph.GroupEncodes()[group_node.spec_index];
    const auto &update_spec = graph.GroupUpdates()[update_node.spec_index];
    const auto &order_spec = graph.FinalOrders()[order_node.spec_index];
    const auto &project_spec = graph.FinalProjects()[project_node.spec_index];
    if (graph.Budget().max_final_rows > STANDARD_VECTOR_SIZE) {
        throw InvalidInputException(
            "native stage one-shot final output budget exceeds the %llu-row chunk contract",
            NumericCast<unsigned long long>(STANDARD_VECTOR_SIZE));
    }
    if (hash_probe_spec.state_id != hash_build_spec.state_id ||
        group_spec.state_id != update_spec.group_state_id ||
        order_node.state_dependencies.size() != 2 ||
        order_node.state_dependencies[0] != update_spec.group_state_id ||
        order_node.state_dependencies[1] != update_spec.state_id) {
        throw InternalException(
            "native stage persistent state dependencies are inconsistent");
    }

    const auto &build_scan_runtime =
        RequireNativeStageScanRuntime(plan, build_scan_node.id);
    const auto &probe_scan_runtime =
        RequireNativeStageScanRuntime(plan, probe_scan_node.id);
    if (build_scan_runtime.output_slots != build_scan_spec.output_slots ||
        probe_scan_runtime.output_slots != probe_scan_spec.output_slots ||
        build_scan_spec.morsel_rows > NATIVE_STAGE_SCAN_MORSEL_ROWS ||
        probe_scan_spec.morsel_rows > NATIVE_STAGE_SCAN_MORSEL_ROWS ||
        build_scan_spec.string_bytes > NATIVE_STRING_MORSEL_BYTES ||
        probe_scan_spec.string_bytes > NATIVE_STRING_MORSEL_BYTES) {
        throw InternalException(
            "native stage scan runtime differs from its bounded graph spec");
    }
    const auto native_join_kind =
        NativeStageHashJoinKind(hash_build_spec.join_kind);
    const bool joined_row_output =
        hash_probe_spec.output_mode ==
        NativeHashProbeOutputMode::JOINED_ROWS;
    const bool matched_build_output =
        hash_probe_spec.output_mode ==
        NativeHashProbeOutputMode::MATCHED_BUILD_ROWS;
    const bool joined_shape =
        native_join_kind == TQEX_HASH_JOIN_KIND_INNER &&
        joined_row_output && hash_build_spec.probe_is_left &&
        hash_probe_spec.probe_payload_slots.size() == 1 &&
        hash_probe_spec.build_payload_slots.size() == 1 &&
        hash_probe_spec.output_slots.size() == 2 && post_evaluate_node;
    const bool matched_build_shape =
        native_join_kind == TQEX_HASH_JOIN_KIND_SEMI &&
        matched_build_output && !hash_build_spec.probe_is_left &&
        hash_probe_spec.probe_payload_slots.empty() &&
        hash_probe_spec.build_payload_slots.size() == 1 &&
        hash_probe_spec.output_slots.size() == 1 && !post_evaluate_node;
    if (hash_build_spec.key_slots.empty() ||
        hash_build_spec.key_slots.size() > 8 ||
        hash_build_spec.payload_slots.size() != 1 ||
        hash_probe_spec.key_slots.size() !=
            hash_build_spec.key_slots.size() ||
        hash_probe_spec.build_payload_slots !=
            hash_build_spec.payload_slots ||
        (!joined_shape && !matched_build_shape) ||
        RequireNativeStageSlotType(plan, hash_build_spec.payload_slots[0])
                .physical_type != NativeStagePhysicalType::STRING ||
        (joined_shape &&
         RequireNativeStageSlotType(plan,
                                    hash_probe_spec.probe_payload_slots[0])
                 .physical_type != NativeStagePhysicalType::STRING) ||
        RequireNativeStageSlotType(plan, hash_probe_spec.output_slots.back())
                .physical_type != NativeStagePhysicalType::STRING) {
        throw InternalException(
            "native bounded stage hash output shape is unsupported");
    }

    const auto live_payload_budget =
        NumericCast<int64_t>(graph.Budget().max_live_resident_bytes);
    const auto max_morsel_rows =
        NumericCast<int64_t>(graph.Budget().max_morsel_rows);
    const auto grouped_shape =
        NativeStageGroupedShape(plan, group_spec, update_spec);
    const auto grouped_state_payload_upper =
        NativeStageGroupedOwnedPayloadUpper(
            grouped_shape, NumericCast<int64_t>(group_spec.max_groups));
    const auto grouped_update_workspace_upper =
        NativeStageGroupedUpdateWorkspaceUpper(
            grouped_shape, max_morsel_rows,
            NumericCast<int64_t>(group_spec.max_groups));
    const auto prepared_literal_payload_upper =
        NativeStagePreparedLiteralPayloadUpper(plan);
    const auto hash_output_payload_cap = CheckedNativeStagePayloadAdd(
        CheckedNativeStagePayloadMultiply(
            NumericCast<int64_t>(graph.Budget().max_string_bytes),
            joined_shape ? 2 : 1),
        CheckedNativeStagePayloadAdd(
            CheckedNativeStagePayloadMultiply(
                max_morsel_rows, joined_shape ? 32 : 10),
            joined_shape ? 0 : 8));
    const auto evaluate_appended_upper = [&](const NativeStageNode *node,
                                             int64_t row_count) {
        return node ? NativeStageEvaluateAppendedPayloadBytes(
                          plan,
                          RequireNativeStageEvaluateRuntime(plan, node->id),
                          node->outputs, row_count)
                    : int64_t(0);
    };
    const auto evaluate_workspace_upper = [&](const NativeStageNode *node,
                                              int64_t row_count) {
        return node ? NativeStageEvaluateWorkspaceUpper(
                          RequireNativeStageEvaluateRuntime(plan, node->id),
                          row_count)
                    : int64_t(0);
    };
    const auto build_batch_upper = CheckedNativeStagePayloadAdd(
        CheckedNativeStagePayloadAdd(
            NativeStageScanPayloadUpper(
                plan, build_scan_spec.output_slots,
                NumericCast<int64_t>(build_scan_spec.morsel_rows),
                NumericCast<int64_t>(build_scan_spec.string_bytes)),
            evaluate_appended_upper(
                build_evaluate_node,
                NumericCast<int64_t>(build_scan_spec.morsel_rows))),
        evaluate_workspace_upper(
            build_evaluate_node,
            NumericCast<int64_t>(build_scan_spec.morsel_rows)));
    auto probe_phase_upper = NativeStageScanPayloadUpper(
        plan, probe_scan_spec.output_slots,
        NumericCast<int64_t>(probe_scan_spec.morsel_rows),
        NumericCast<int64_t>(probe_scan_spec.string_bytes));
    probe_phase_upper = CheckedNativeStagePayloadAdd(
        probe_phase_upper,
        evaluate_appended_upper(probe_evaluate_node, max_morsel_rows));
    probe_phase_upper = CheckedNativeStagePayloadAdd(
        probe_phase_upper,
        evaluate_workspace_upper(probe_evaluate_node, max_morsel_rows));
    probe_phase_upper = CheckedNativeStagePayloadAdd(
        probe_phase_upper, hash_output_payload_cap);
    probe_phase_upper = CheckedNativeStagePayloadAdd(
        probe_phase_upper,
        evaluate_appended_upper(post_evaluate_node, max_morsel_rows));
    probe_phase_upper = CheckedNativeStagePayloadAdd(
        probe_phase_upper,
        evaluate_workspace_upper(post_evaluate_node, max_morsel_rows));
    probe_phase_upper = CheckedNativeStagePayloadAdd(
        probe_phase_upper, NativeStageAppendedPayloadBytes(
                               plan, group_node.outputs,
                               max_morsel_rows));
    probe_phase_upper = CheckedNativeStagePayloadAdd(
        probe_phase_upper, grouped_update_workspace_upper);
    auto build_non_hash_upper = CheckedNativeStagePayloadAdd(
        build_batch_upper, prepared_literal_payload_upper);
    if (build_non_hash_upper >= live_payload_budget) {
        RequireNativeStageLivePayload(
            CheckedNativeStagePayloadAdd(build_non_hash_upper, 1),
            live_payload_budget, "build admission");
    }
    const auto hash_payload_budget =
        live_payload_budget - build_non_hash_upper;

    vector<int32_t> join_key_scalar_types;
    join_key_scalar_types.reserve(hash_build_spec.key_slots.size());
    for (auto slot : hash_build_spec.key_slots) {
        join_key_scalar_types.push_back(
            NativeStageHashKeyScalar(RequireNativeStageSlotType(plan, slot)));
    }
    shared_ptr<NativePersistentHashJoinProgram> join_program;
    if (joined_shape) {
        join_program =
            plan.aggregate_backend->CreatePersistentHashJoinBounded(
                join_key_scalar_types, native_join_kind,
                hash_build_spec.probe_is_left, false,
                NumericCast<int64_t>(hash_build_spec.initial_capacity),
                NumericCast<int64_t>(hash_build_spec.max_build_rows),
                hash_payload_budget);
    } else {
        join_program = plan.aggregate_backend
                           ->CreatePersistentHashJoinBuildOutputBounded(
                               join_key_scalar_types, native_join_kind,
                               hash_build_spec.probe_is_left,
                               NumericCast<int64_t>(
                                   hash_build_spec.initial_capacity),
                               NumericCast<int64_t>(
                                   hash_build_spec.max_build_rows),
                               hash_payload_budget);
    }

    auto &build_scan = *build_scan_runtime.scan;
    auto build_runtime = CreateNativeScanRuntimeState(context, build_scan);
    NativeJoinMorsel build_morsel(
        build_scan, build_scan_runtime.output_sources,
        NumericCast<idx_t>(build_scan_spec.morsel_rows),
        NumericCast<idx_t>(build_scan_spec.string_bytes));
    uint64_t scanned_build_rows = 0;
    bool build_schema_initialized = false;
    const auto process_build_morsel = [&](NativeJoinMorsel &morsel) {
        if (morsel.Empty()) {
            return;
        }
        const auto batch_payload = CheckedNativeStagePayloadAdd(
            CheckedNativeStagePayloadAdd(
                morsel.ResidentPayloadBytes(),
                evaluate_appended_upper(
                    build_evaluate_node,
                    NumericCast<int64_t>(morsel.RowCount()))),
            evaluate_workspace_upper(
                build_evaluate_node,
                NumericCast<int64_t>(morsel.RowCount())));
        const auto current_hash_payload =
            plan.aggregate_backend->PersistentHashJoinCurrentPayloadBytes(
                *join_program);
        RequireNativeStageLivePayload(
            CheckedNativeStagePayloadAdd(
                CheckedNativeStagePayloadAdd(current_hash_payload,
                                             batch_payload),
                prepared_literal_payload_upper),
            live_payload_budget, "build batch");
        NativeBatchGuard build_batch(plan.aggregate_backend, morsel.RowCount());
        const auto scan_slots =
            morsel.PopulateBatch(build_batch.Get(), plan.aggregate_backend);
        NativeStageResidentSlots stage_slots(graph);
        AssignNativeStageScanSlots(build_scan_runtime, scan_slots, stage_slots);
        if (build_evaluate_node) {
            ExecuteNativeEvaluateStage(plan, *build_evaluate_node,
                                       build_batch.Get(), stage_slots);
        }
        plan.aggregate_backend->BuildUpdatePersistentHashJoin(
            *join_program, build_batch.Get(),
            stage_slots.RequireAll(hash_build_spec.key_slots,
                                   "hash build key"),
            stage_slots.RequireAll(hash_build_spec.payload_slots,
                                   "hash build payload"));
        const auto peak_hash_payload =
            plan.aggregate_backend->PersistentHashJoinPeakPayloadBytes(
                *join_program);
        RequireNativeStageLivePayload(
            CheckedNativeStagePayloadAdd(
                CheckedNativeStagePayloadAdd(peak_hash_payload,
                                             batch_payload),
                prepared_literal_payload_upper),
            live_payload_budget, "build update");
        build_schema_initialized = true;
        morsel.Reset();
    };
    DataChunk build_chunk;
    build_chunk.Initialize(context.client, build_scan.output_types);
    while (true) {
        build_chunk.Reset();
        TableFunctionInput function_input(
            build_scan.bind_data.get(), build_runtime.local_state.get(),
            build_runtime.global_state.get());
        build_scan.function.function(context.client, function_input,
                                     build_chunk);
        if (build_chunk.size() == 0) {
            break;
        }
        const auto incoming = NumericCast<uint64_t>(build_chunk.size());
        if (scanned_build_rows >
            std::numeric_limits<uint64_t>::max() - incoming) {
            throw OutOfRangeException(
                "native stage build scan row counter overflow");
        }
        AppendNativeStageChunkBounded(build_morsel, build_chunk,
                                      process_build_morsel);
        scanned_build_rows += incoming;
    }
    process_build_morsel(build_morsel);
    if (!build_schema_initialized) {
        chunk.SetCardinality(0);
        return SourceResultType::FINISHED;
    }
    plan.aggregate_backend->FinalizePersistentHashJoinBuild(*join_program);
    const auto build_rows =
        plan.aggregate_backend->PersistentHashJoinBuildRowCount(*join_program);
    const auto build_capacity =
        plan.aggregate_backend->PersistentHashJoinAllocatedBuildCapacity(
            *join_program);
    const auto index_runs =
        plan.aggregate_backend->PersistentHashJoinIndexRunCount(*join_program);
    if (build_rows < 0 ||
        NumericCast<uint64_t>(build_rows) > scanned_build_rows ||
        NumericCast<uint64_t>(build_rows) > hash_build_spec.max_build_rows ||
        build_capacity < build_rows ||
        NumericCast<uint64_t>(build_capacity) > hash_build_spec.max_build_rows ||
        (build_rows > 0 && index_runs <= 0)) {
        throw InternalException(
            "native stage persistent build counters violate the graph budget");
    }
    if (build_rows == 0) {
        chunk.SetCardinality(0);
        return SourceResultType::FINISHED;
    }

    if (group_spec.key_slots.size() != 1 ||
        update_spec.aggregates.empty()) {
        throw InternalException(
            "native first-slice grouping requires one key and aggregates");
    }
    const auto hash_current_after_build =
        plan.aggregate_backend->PersistentHashJoinCurrentPayloadBytes(
            *join_program);
    auto group_non_internal_upper = CheckedNativeStagePayloadAdd(
        hash_current_after_build, probe_phase_upper);
    group_non_internal_upper = CheckedNativeStagePayloadAdd(
        group_non_internal_upper, grouped_state_payload_upper);
    group_non_internal_upper = CheckedNativeStagePayloadAdd(
        group_non_internal_upper, prepared_literal_payload_upper);
    if (group_non_internal_upper >= live_payload_budget) {
        RequireNativeStageLivePayload(
            CheckedNativeStagePayloadAdd(group_non_internal_upper, 1),
            live_payload_budget, "bounded group-key admission");
    }
    const auto group_internal_cap =
        live_payload_budget - group_non_internal_upper;
    const auto &stage_group_type =
        RequireNativeStageSlotType(plan, group_spec.key_slots[0]);
    if (NativeStageGroupKeyScalar(stage_group_type) !=
        TQEX_GROUP_KEY_SCALAR_STRING) {
        throw InternalException(
            "native bounded stage group key must be VARCHAR");
    }
    auto group_program = plan.aggregate_backend->CreateGroupKeyBounded(
        TQEX_GROUP_KEY_SCALAR_STRING,
        NumericCast<int64_t>(group_spec.max_groups),
        NumericCast<int64_t>(graph.Budget().max_string_bytes),
        group_internal_cap);
    vector<tqex_grouped_aggregate_spec> aggregate_specs;
    aggregate_specs.reserve(update_spec.aggregates.size());
    for (auto &aggregate : update_spec.aggregates) {
        tqex_grouped_aggregate_spec spec {};
        spec.kind = NativeStageGroupedKind(aggregate.kind);
        if (aggregate.kind == NativeStageAggregateKind::COUNT_STAR) {
            spec.scalar_type = TQEX_GROUPED_AGGREGATE_SCALAR_INT64;
            spec.input_index = -1;
        } else {
            spec.scalar_type = NativeStageGroupedScalar(
                RequireNativeStageSlotType(plan, aggregate.input_slot));
            spec.input_index = NumericCast<int32_t>(aggregate.input_slot);
        }
        aggregate_specs.push_back(spec);
    }
    auto grouped_program = plan.aggregate_backend->CreateGroupedBounded(
        aggregate_specs,
        std::min<int64_t>(1024, NumericCast<int64_t>(group_spec.max_groups)),
        NumericCast<int64_t>(group_spec.max_groups),
        TQEX_GROUPED_AGGREGATE_SCALAR_INT64);

    const auto reserve_and_update_grouped = [&](
        tqex_batch_state *batch, NativeStageResidentSlots &resident_slots,
        int32_t group_id_slot, int64_t active_groups, int64_t row_count,
        int64_t live_with_grouped_state, int64_t group_key_peak_delta) {
        if (live_with_grouped_state < grouped_state_payload_upper) {
            throw InternalException(
                "native stage grouped live ledger is below its owned-state reservation");
        }
        auto live_without_grouped_state =
            live_with_grouped_state - grouped_state_payload_upper;
        live_without_grouped_state = CheckedNativeStagePayloadAdd(
            live_without_grouped_state, group_key_peak_delta);

        const auto old_capacity =
            plan.aggregate_backend->AllocatedGroupedAggregateCapacity(
                *grouped_program);
        const auto next_capacity = NativeStageNextGroupedCapacity(
            old_capacity, active_groups,
            NumericCast<int64_t>(group_spec.max_groups));
        const auto reserve_payload = NativeStageGroupedReservePayloadUpper(
            grouped_shape, old_capacity, next_capacity);
        RequireNativeStageLivePayload(
            CheckedNativeStagePayloadAdd(live_without_grouped_state,
                                         reserve_payload),
            live_payload_budget, "grouped reserve overlap");
        plan.aggregate_backend->ReserveGroupedAggregate(
            *grouped_program, active_groups);
        const auto actual_capacity =
            plan.aggregate_backend->AllocatedGroupedAggregateCapacity(
                *grouped_program);
        if (actual_capacity != next_capacity) {
            throw InternalException(
                "native stage grouped reserve capacity differs from its preflight");
        }

        auto update_payload = NativeStageGroupedOwnedPayloadUpper(
            grouped_shape, actual_capacity);
        update_payload = CheckedNativeStagePayloadAdd(
            update_payload, NativeStageGroupedUpdateWorkspaceUpper(
                                grouped_shape, row_count, actual_capacity));
        RequireNativeStageLivePayload(
            CheckedNativeStagePayloadAdd(live_without_grouped_state,
                                         update_payload),
            live_payload_budget, "grouped update workspace");

        vector<tqex_grouped_aggregate_batch_input> grouped_inputs;
        unordered_set<int32_t> incompatible_inputs;
        for (auto &aggregate : update_spec.aggregates) {
            const auto input_index =
                aggregate.kind == NativeStageAggregateKind::COUNT_STAR
                    ? -1
                    : NumericCast<int32_t>(aggregate.input_slot);
            RecordGroupedUpdateInput(
                grouped_inputs, incompatible_inputs, input_index,
                input_index < 0
                    ? -1
                    : resident_slots.Require(aggregate.input_slot,
                                             "grouped aggregate input"),
                NativeStageGroupedKind(aggregate.kind));
        }
        ApplyGroupedUpdateInputs(
            *plan.aggregate_backend, *grouped_program, batch, group_id_slot,
            grouped_inputs, incompatible_inputs,
            plan.grouped_update_many_policy);
    };

    uint64_t scanned_probe_rows = 0;
    uint64_t joined_output_rows = 0;
    const auto process_probe_morsel = [&](NativeJoinMorsel &morsel) {
        if (morsel.Empty()) {
            return;
        }
        auto probe_batch_payload = CheckedNativeStagePayloadAdd(
            morsel.ResidentPayloadBytes(),
            evaluate_appended_upper(
                probe_evaluate_node,
                NumericCast<int64_t>(morsel.RowCount())));
        const auto probe_evaluate_workspace = evaluate_workspace_upper(
            probe_evaluate_node,
            NumericCast<int64_t>(morsel.RowCount()));
        const auto group_current_before_probe =
            plan.aggregate_backend->GroupKeyCurrentPayloadBytes(
                *group_program);
        auto live_before_probe = CheckedNativeStagePayloadAdd(
            plan.aggregate_backend->PersistentHashJoinCurrentPayloadBytes(
                *join_program),
            group_current_before_probe);
        live_before_probe = CheckedNativeStagePayloadAdd(
            live_before_probe, grouped_state_payload_upper);
        live_before_probe = CheckedNativeStagePayloadAdd(
            live_before_probe, probe_batch_payload);
        live_before_probe = CheckedNativeStagePayloadAdd(
            live_before_probe, probe_evaluate_workspace);
        live_before_probe = CheckedNativeStagePayloadAdd(
            live_before_probe, prepared_literal_payload_upper);
        RequireNativeStageLivePayload(live_before_probe,
                                      live_payload_budget,
                                      "probe batch");
        NativeBatchGuard probe_batch(plan.aggregate_backend, morsel.RowCount());
        const auto scan_slots =
            morsel.PopulateBatch(probe_batch.Get(), plan.aggregate_backend);
        NativeStageResidentSlots probe_slots(graph);
        AssignNativeStageScanSlots(probe_scan_runtime, scan_slots,
                                   probe_slots);
        if (probe_evaluate_node) {
            ExecuteNativeEvaluateStage(plan, *probe_evaluate_node,
                                       probe_batch.Get(), probe_slots);
        }
        const auto post_evaluate_payload_upper = CheckedNativeStagePayloadAdd(
            evaluate_appended_upper(post_evaluate_node, max_morsel_rows),
            evaluate_workspace_upper(post_evaluate_node, max_morsel_rows));
        const auto group_id_payload_upper =
            NativeStageAppendedPayloadBytes(
                plan, group_node.outputs, max_morsel_rows);
        auto probe_reserved = CheckedNativeStagePayloadAdd(
            group_current_before_probe, grouped_state_payload_upper);
        probe_reserved = CheckedNativeStagePayloadAdd(
            probe_reserved, post_evaluate_payload_upper);
        probe_reserved = CheckedNativeStagePayloadAdd(
            probe_reserved, group_id_payload_upper);
        probe_reserved = CheckedNativeStagePayloadAdd(
            probe_reserved, prepared_literal_payload_upper);
        if (probe_reserved >= live_payload_budget) {
            RequireNativeStageLivePayload(
                CheckedNativeStagePayloadAdd(probe_reserved, 1),
                live_payload_budget, "hash probe admission");
        }
        const auto probe_live_budget =
            live_payload_budget - probe_reserved;
        if (matched_build_shape) {
            plan.aggregate_backend->AccumulatePersistentHashJoinBuildMatches(
                *join_program, probe_batch.Get(),
                probe_slots.RequireAll(hash_probe_spec.key_slots,
                                       "hash probe key"),
                max_morsel_rows, probe_live_budget);
            auto peak_live = CheckedNativeStagePayloadAdd(
                plan.aggregate_backend->PersistentHashJoinPeakPayloadBytes(
                    *join_program),
                group_current_before_probe);
            peak_live = CheckedNativeStagePayloadAdd(
                peak_live, grouped_state_payload_upper);
            peak_live = CheckedNativeStagePayloadAdd(
                peak_live, prepared_literal_payload_upper);
            RequireNativeStageLivePayload(
                peak_live, live_payload_budget,
                "build-output hash probe accumulation");
            morsel.Reset();
            return;
        }
        auto probe_result = plan.aggregate_backend
                                ->ProbePersistentHashJoinBatchProjectBounded(
                *join_program, probe_batch.Get(),
                probe_slots.RequireAll(hash_probe_spec.key_slots,
                                       "hash probe key"),
                probe_slots.RequireAll(hash_probe_spec.probe_payload_slots,
                                       "hash probe payload"),
                max_morsel_rows, hash_output_payload_cap,
                probe_live_budget);
        NativeBatchOwnership joined_batch;
        joined_batch.backend = plan.aggregate_backend;
        joined_batch.batch = probe_result.batch;
        if (!joined_batch.batch || probe_result.counters.output_count < 0 ||
            NumericCast<uint64_t>(probe_result.counters.output_count) >
                graph.Budget().max_morsel_rows) {
            throw InternalException(
                "native stage hash probe result violates the morsel budget");
        }
        const auto output_rows =
            NumericCast<uint64_t>(probe_result.counters.output_count);
        if (joined_output_rows >
            std::numeric_limits<uint64_t>::max() - output_rows) {
            throw OutOfRangeException(
                "native stage joined row counter overflow");
        }
        joined_output_rows += output_rows;
        if (output_rows == 0) {
            morsel.Reset();
            return;
        }
        auto post_probe_live = CheckedNativeStagePayloadAdd(
            plan.aggregate_backend->PersistentHashJoinCurrentPayloadBytes(
                *join_program),
            group_current_before_probe);
        post_probe_live = CheckedNativeStagePayloadAdd(
            post_probe_live, grouped_state_payload_upper);
        post_probe_live = CheckedNativeStagePayloadAdd(
            post_probe_live, probe_batch_payload);
        post_probe_live = CheckedNativeStagePayloadAdd(
            post_probe_live, prepared_literal_payload_upper);
        post_probe_live = CheckedNativeStagePayloadAdd(
            post_probe_live, hash_output_payload_cap);
        post_probe_live = CheckedNativeStagePayloadAdd(
            post_probe_live,
            evaluate_appended_upper(
                post_evaluate_node, NumericCast<int64_t>(output_rows)));
        post_probe_live = CheckedNativeStagePayloadAdd(
            post_probe_live,
            evaluate_workspace_upper(
                post_evaluate_node, NumericCast<int64_t>(output_rows)));
        post_probe_live = CheckedNativeStagePayloadAdd(
            post_probe_live,
            NativeStageAppendedPayloadBytes(
                plan, group_node.outputs,
                NumericCast<int64_t>(output_rows)));
        RequireNativeStageLivePayload(post_probe_live,
                                      live_payload_budget,
                                      "probe evaluate/group update");
        NativeStageResidentSlots joined_slots(graph);
        for (idx_t index = 0; index < hash_probe_spec.output_slots.size();
             ++index) {
            joined_slots.Assign(hash_probe_spec.output_slots[index],
                                NumericCast<int32_t>(index),
                                "hash probe output");
        }
        ExecuteNativeEvaluateStage(plan, *post_evaluate_node,
                                   joined_batch.batch, joined_slots);
        const auto group_id_slot = plan.aggregate_backend->EncodeGroupKeyBatch(
            *group_program, joined_batch.batch,
            joined_slots.Require(group_spec.key_slots[0], "group key"));
        const auto group_peak_after_encode =
            plan.aggregate_backend->GroupKeyPeakPayloadBytes(*group_program);
        if (group_peak_after_encode < group_current_before_probe) {
            throw InternalException(
                "native bounded group-key peak is below current payload");
        }
        const auto group_peak_delta =
            group_peak_after_encode - group_current_before_probe;
        joined_slots.Assign(group_spec.group_id_slot, group_id_slot,
                            "group id");
        const auto active_groups =
            plan.aggregate_backend->ActiveGroupCount(*group_program);
        if (active_groups < 0 ||
            NumericCast<uint64_t>(active_groups) > group_spec.max_groups) {
            throw InternalException(
                "native stage active group count exceeds its bound");
        }
        reserve_and_update_grouped(
            joined_batch.batch, joined_slots, group_id_slot, active_groups,
            NumericCast<int64_t>(output_rows), post_probe_live,
            group_peak_delta);
        morsel.Reset();
    };

    auto &probe_scan = *probe_scan_runtime.scan;
    auto probe_runtime = CreateNativeScanRuntimeState(context, probe_scan);
    NativeJoinMorsel probe_morsel(
        probe_scan, probe_scan_runtime.output_sources,
        NumericCast<idx_t>(probe_scan_spec.morsel_rows),
        NumericCast<idx_t>(probe_scan_spec.string_bytes));
    DataChunk probe_chunk;
    probe_chunk.Initialize(context.client, probe_scan.output_types);
    while (true) {
        probe_chunk.Reset();
        TableFunctionInput function_input(
            probe_scan.bind_data.get(), probe_runtime.local_state.get(),
            probe_runtime.global_state.get());
        probe_scan.function.function(context.client, function_input,
                                     probe_chunk);
        if (probe_chunk.size() == 0) {
            break;
        }
        const auto incoming = NumericCast<uint64_t>(probe_chunk.size());
        if (scanned_probe_rows >
            std::numeric_limits<uint64_t>::max() - incoming) {
            throw OutOfRangeException(
                "native stage probe row counter overflow");
        }
        AppendNativeStageChunkBounded(probe_morsel, probe_chunk,
                                      process_probe_morsel);
        scanned_probe_rows += incoming;
    }
    process_probe_morsel(probe_morsel);

    if (matched_build_shape) {
        const auto match_result =
            plan.aggregate_backend->FinalizePersistentHashJoinBuildMatches(
                *join_program);
        if (match_result.output_count < 0 ||
            NumericCast<uint64_t>(match_result.output_count) >
                hash_build_spec.max_build_rows) {
            throw InternalException(
                "native stage matched-build total violates the build bound");
        }
        auto match_finalize_live = CheckedNativeStagePayloadAdd(
            plan.aggregate_backend->PersistentHashJoinPeakPayloadBytes(
                *join_program),
            plan.aggregate_backend->GroupKeyCurrentPayloadBytes(
                *group_program));
        match_finalize_live = CheckedNativeStagePayloadAdd(
            match_finalize_live, grouped_state_payload_upper);
        match_finalize_live = CheckedNativeStagePayloadAdd(
            match_finalize_live, prepared_literal_payload_upper);
        RequireNativeStageLivePayload(
            match_finalize_live, live_payload_budget,
            "matched-build finalize");
        if (match_result.output_count == 0) {
            chunk.SetCardinality(0);
            return SourceResultType::FINISHED;
        }

        int64_t window_offset = 0;
        while (window_offset < match_result.output_count) {
            const auto group_current_before_window =
                plan.aggregate_backend->GroupKeyCurrentPayloadBytes(
                    *group_program);
            auto external_live = CheckedNativeStagePayloadAdd(
                group_current_before_window, grouped_state_payload_upper);
            external_live = CheckedNativeStagePayloadAdd(
                external_live, prepared_literal_payload_upper);
            if (external_live >= live_payload_budget) {
                RequireNativeStageLivePayload(
                    CheckedNativeStagePayloadAdd(external_live, 1),
                    live_payload_budget, "matched-build window admission");
            }
            auto window = plan.aggregate_backend
                              ->ProjectPersistentHashJoinMatchedBuildWindow(
                                  *join_program, window_offset,
                                  max_morsel_rows, hash_output_payload_cap,
                                  live_payload_budget - external_live);
            NativeBatchOwnership matched_batch;
            matched_batch.backend = plan.aggregate_backend;
            matched_batch.batch = window.batch;
            if (!matched_batch.batch ||
                window.matched_build_total != match_result.output_count ||
                window.window_row_count <= 0 ||
                window.next_window_offset <= window_offset ||
                window.next_window_offset > window.matched_build_total) {
                throw InternalException(
                    "native stage matched-build window made invalid progress");
            }
            auto window_peak_live = CheckedNativeStagePayloadAdd(
                plan.aggregate_backend->PersistentHashJoinPeakPayloadBytes(
                    *join_program),
                external_live);
            RequireNativeStageLivePayload(
                window_peak_live, live_payload_budget,
                "matched-build window peak");

            auto post_window_live = CheckedNativeStagePayloadAdd(
                plan.aggregate_backend->PersistentHashJoinCurrentPayloadBytes(
                    *join_program),
                external_live);
            post_window_live = CheckedNativeStagePayloadAdd(
                post_window_live, hash_output_payload_cap);
            post_window_live = CheckedNativeStagePayloadAdd(
                post_window_live,
                NativeStageAppendedPayloadBytes(
                    plan, group_node.outputs, window.window_row_count));
            RequireNativeStageLivePayload(
                post_window_live, live_payload_budget,
                "matched-build group update");

            NativeStageResidentSlots matched_slots(graph);
            for (idx_t index = 0;
                 index < hash_probe_spec.output_slots.size(); ++index) {
                matched_slots.Assign(hash_probe_spec.output_slots[index],
                                     NumericCast<int32_t>(index),
                                     "matched-build output");
            }
            const auto group_id_slot =
                plan.aggregate_backend->EncodeGroupKeyBatch(
                    *group_program, matched_batch.batch,
                    matched_slots.Require(group_spec.key_slots[0],
                                          "group key"));
            const auto group_peak_after_encode =
                plan.aggregate_backend->GroupKeyPeakPayloadBytes(
                    *group_program);
            if (group_peak_after_encode < group_current_before_window) {
                throw InternalException(
                    "native bounded group-key peak is below current payload");
            }
            const auto group_peak_delta =
                group_peak_after_encode - group_current_before_window;
            matched_slots.Assign(group_spec.group_id_slot, group_id_slot,
                                 "group id");
            const auto active_groups =
                plan.aggregate_backend->ActiveGroupCount(*group_program);
            if (active_groups < 0 ||
                NumericCast<uint64_t>(active_groups) >
                    group_spec.max_groups) {
                throw InternalException(
                    "native stage active group count exceeds its bound");
            }
            reserve_and_update_grouped(
                matched_batch.batch, matched_slots, group_id_slot,
                active_groups, window.window_row_count, post_window_live,
                group_peak_delta);
            window_offset = window.next_window_offset;
        }
    }

    const auto active_group_count =
        plan.aggregate_backend->ActiveGroupCount(*group_program);
    if (active_group_count < 0 ||
        NumericCast<uint64_t>(active_group_count) > group_spec.max_groups) {
        throw InternalException(
            "native stage finalized group count violates its bound");
    }
    if (active_group_count == 0) {
        chunk.SetCardinality(0);
        return SourceResultType::FINISHED;
    }
    if (order_spec.keys.size() != 1 ||
        order_spec.keys[0].slot != group_spec.key_slots[0]) {
        throw InternalException(
            "native first-slice final order must use the group key");
    }
    const auto order_limit =
        order_spec.limit < 0 ? active_group_count : order_spec.limit;
    auto final_live = CheckedNativeStagePayloadAdd(
        plan.aggregate_backend->PersistentHashJoinCurrentPayloadBytes(
            *join_program),
        plan.aggregate_backend->GroupKeyCurrentPayloadBytes(*group_program));
    final_live = CheckedNativeStagePayloadAdd(
        final_live, grouped_state_payload_upper);
    final_live = CheckedNativeStagePayloadAdd(
        final_live, prepared_literal_payload_upper);
    RequireNativeStageLivePayload(final_live, live_payload_budget,
                                  "final order");
    auto selected_group_ids = plan.aggregate_backend->SelectGroupKeyTopN(
        *group_program, order_spec.keys[0].descending,
        order_spec.keys[0].nulls_first, order_limit,
        NumericCast<int64_t>(order_spec.offset));
    auto final_peak_live = CheckedNativeStagePayloadAdd(
        plan.aggregate_backend->PersistentHashJoinCurrentPayloadBytes(
            *join_program),
        plan.aggregate_backend->GroupKeyPeakPayloadBytes(*group_program));
    final_peak_live = CheckedNativeStagePayloadAdd(
        final_peak_live, grouped_state_payload_upper);
    final_peak_live = CheckedNativeStagePayloadAdd(
        final_peak_live, prepared_literal_payload_upper);
    RequireNativeStageLivePayload(final_peak_live, live_payload_budget,
                                  "final order peak");
    if (selected_group_ids.size() > graph.Budget().max_final_rows ||
        selected_group_ids.size() > STANDARD_VECTOR_SIZE) {
        throw InternalException(
            "native stage selected output exceeds its first-slice chunk bound");
    }
    auto aggregate_results = plan.aggregate_backend->FinalizeGroupedSelected(
        *grouped_program, selected_group_ids);
    const auto aggregate_count = update_spec.aggregates.size();
    const auto selected_count = selected_group_ids.size();
    if (aggregate_results.size() != aggregate_count * selected_count) {
        throw InternalException(
            "native stage selected aggregate result arity differs");
    }
    for (idx_t aggregate = 0; aggregate < aggregate_count; ++aggregate) {
        for (idx_t row = 0; row < selected_count; ++row) {
            const auto &result =
                aggregate_results[aggregate * selected_count + row];
            if (result.spec_index != NumericCast<int32_t>(aggregate) ||
                result.group_index != selected_group_ids[row]) {
                throw InternalException(
                    "native stage selected aggregate identity differs");
            }
        }
    }

    const auto &group_type =
        RequireNativeStageSlotType(plan, group_spec.key_slots[0]);
    NativeDenseStringKeys selected_string_keys;
    vector<int64_t> selected_numeric_keys;
    const auto null_group_id =
        plan.aggregate_backend->NullGroupId(*group_program);
    if (group_type.physical_type == NativeStagePhysicalType::STRING) {
        NativeSelectedVarcharByteBudget varchar_budget(
            NumericCast<int64_t>(graph.Budget().max_string_bytes));
        selected_string_keys = ExportSelectedDenseStringKeys(
            *plan.aggregate_backend, *group_program, selected_group_ids,
            NumericCast<idx_t>(active_group_count), null_group_id,
            varchar_budget);
    } else {
        selected_numeric_keys = ExportSelectedDenseNumericKeys(
            *plan.aggregate_backend, *group_program, selected_group_ids,
            NumericCast<idx_t>(active_group_count));
    }

    if (project_spec.input_slots.size() != chunk.ColumnCount() ||
        project_spec.output_slots.size() != chunk.ColumnCount() ||
        plan.types.size() != chunk.ColumnCount()) {
        throw InternalException(
            "native stage final projection arity differs from output");
    }
    chunk.SetCardinality(selected_count);
    for (idx_t output = 0; output < project_spec.input_slots.size(); ++output) {
        const auto input_slot = project_spec.input_slots[output];
        optional_idx aggregate_index;
        for (idx_t index = 0; index < update_spec.aggregates.size(); ++index) {
            if (update_spec.aggregates[index].output_slot == input_slot) {
                aggregate_index = index;
                break;
            }
        }
        for (idx_t row = 0; row < selected_count; ++row) {
            if (input_slot == group_spec.key_slots[0]) {
                if (group_type.physical_type ==
                    NativeStagePhysicalType::STRING) {
                    chunk.SetValue(
                        output, row,
                        selected_group_ids[row] == null_group_id
                            ? Value(plan.types[output])
                            : GroupedStringKeyValue(selected_string_keys, row,
                                                    selected_count));
                } else {
                    chunk.SetValue(output, row,
                                   GroupedKeyValue(plan.types[output],
                                                   selected_numeric_keys[row]));
                }
            } else if (aggregate_index.IsValid()) {
                chunk.SetValue(
                    output, row,
                    NativeStageGroupedResultValue(
                        plan.types[output],
                        aggregate_results[aggregate_index.GetIndex() *
                                              selected_count +
                                          row]));
            } else {
                throw InternalException(
                    "native stage final projection input is not a key or aggregate");
            }
        }
    }
    return SourceResultType::FINISHED;
}

const NativeStageNode &NativeStageChainedExecutor::Node(NativeStageId id) const {
    for (const auto &node : graph.Nodes()) {
        if (node.id == id) {
            return node;
        }
    }
    throw InternalException("native chained stage node is unavailable");
}

int64_t NativeStageChainedExecutor::HashPayload(bool peak,
 NativeStateId peak_state) const {
    int64_t payload = 0;
    for (const auto &entry : hashes) {
        if (!entry.second.program) {
            continue;
        }
        const auto current =
            peak && entry.first == peak_state
                ? plan.aggregate_backend->PersistentHashJoinPeakPayloadBytes(
                      *entry.second.program)
                : plan.aggregate_backend->PersistentHashJoinCurrentPayloadBytes(
                      *entry.second.program);
        payload = CheckedNativeStagePayloadAdd(payload, current);
    }
    return payload;
}

int64_t NativeStageChainedExecutor::RepresentativePayload(bool peak) const {
    if (!representative_payload) {
        return 0;
    }
    return peak
               ? plan.aggregate_backend
                     ->RepresentativePayloadPeakLivePayloadBytes(
                         *representative_payload)
               : plan.aggregate_backend
                     ->RepresentativePayloadCurrentLivePayloadBytes(
                         *representative_payload);
}

int64_t NativeStageChainedExecutor::GroupPayload(bool peak) const {
    int64_t payload = 0;
    if (single_group) {
        payload = CheckedNativeStagePayloadAdd(
            payload,
            peak ? plan.aggregate_backend->GroupKeyPeakPayloadBytes(
                       *single_group)
                 : plan.aggregate_backend->GroupKeyCurrentPayloadBytes(
                       *single_group));
    } else if (composite_group) {
        payload = CheckedNativeStagePayloadAdd(
            payload,
            peak ? plan.aggregate_backend->CompositeGroupKeyPeakPayloadBytes(
                       *composite_group)
                 : plan.aggregate_backend->CompositeGroupKeyCurrentPayloadBytes(
                       *composite_group));
    }
    for (const auto &entry : lookup_states) {
        const bool use_lookup_peak = peak && entry.second.building;
        if (entry.second.group) {
            payload = CheckedNativeStagePayloadAdd(
                payload,
                use_lookup_peak
                    ? plan.aggregate_backend->GroupKeyPeakPayloadBytes(
                          *entry.second.group)
                    : plan.aggregate_backend->GroupKeyCurrentPayloadBytes(
                          *entry.second.group));
        } else if (entry.second.composite_group) {
            payload = CheckedNativeStagePayloadAdd(
                payload,
                use_lookup_peak
                    ? plan.aggregate_backend
                          ->CompositeGroupKeyPeakPayloadBytes(
                              *entry.second.composite_group)
                    : plan.aggregate_backend
                          ->CompositeGroupKeyCurrentPayloadBytes(
                              *entry.second.composite_group));
        }
    }
    payload = CheckedNativeStagePayloadAdd(
        payload, RepresentativePayload(peak));
    return payload;
}

int64_t NativeStageChainedExecutor::LookupGroupedPayload() const {
    int64_t payload = 0;
    for (const auto &entry : lookup_states) {
        if (!entry.second.aggregates) {
            continue;
        }
        payload = CheckedNativeStagePayloadAdd(
            payload, NativeStageGroupedOwnedPayloadUpper(
                         entry.second.shape,
                         plan.aggregate_backend
                             ->AllocatedGroupedAggregateCapacity(
                                 *entry.second.aggregates)));
    }
    return payload;
}

int64_t NativeStageChainedExecutor::GroupedPayload() const {
    int64_t payload = LookupGroupedPayload();
    if (grouped_program) {
        payload = CheckedNativeStagePayloadAdd(
            payload, NativeStageGroupedOwnedPayloadUpper(
                         grouped_shape,
                         plan.aggregate_backend->AllocatedGroupedAggregateCapacity(
                             *grouped_program)));
    }
    payload = CheckedNativeStagePayloadAdd(
        payload, grouped_distinct_payload_upper);
    return payload;
}

void NativeStageChainedExecutor::RequireLive(int64_t live_batches, int64_t workspace,
 const char *operation, bool group_peak,
 NativeStateId hash_peak_state) const {
    const auto hash_p = HashPayload(hash_peak_state != NATIVE_STAGE_INVALID_ID,
                                    hash_peak_state);
    const auto group_p = GroupPayload(group_peak);
    const auto grouped_p = GroupedPayload();
    auto scache_p =
        source_state
            ? NumericCast<int64_t>(source_state->StageCachePayloadBytes())
            : 0;
    auto requested = CheckedNativeStagePayloadAdd(hash_p, group_p);
    requested = CheckedNativeStagePayloadAdd(requested, grouped_p);
    requested = CheckedNativeStagePayloadAdd(requested, prepared_literals);
    requested = CheckedNativeStagePayloadAdd(requested, scache_p);
    requested = CheckedNativeStagePayloadAdd(requested, live_batches);
    requested = CheckedNativeStagePayloadAdd(requested, workspace);
    // An optional in-progress stage scan cache must never OOM-kill the active query.
    if (requested > live_budget && scache_p > 0 && source_state &&
        source_state->stage_cache_build) {
        source_state->stage_cache_disabled = true;
        if (source_state->stage_cache_entry) {
            source_state->stage_cache_entry->Clear();
        }
        requested -= scache_p;
        scache_p = 0;
    }
    if (requested > live_budget) {
        const string detail =
            string(operation) + " [hash=" + std::to_string(hash_p) +
            " group=" + std::to_string(group_p) +
            " grouped=" + std::to_string(grouped_p) +
            " lit=" + std::to_string(prepared_literals) +
            " scache=" + std::to_string(scache_p) +
            " batches=" + std::to_string(live_batches) +
            " ws=" + std::to_string(workspace) + "]";
        RequireNativeStageLivePayload(requested, live_budget, detail.c_str());
    }
}

int64_t NativeStageChainedExecutor::ProjectedBatchPayloadUpper(
 const std::vector<NativeSlotId> &slots, int64_t row_count) const {
    int64_t string_count = 0;
    for (auto slot : slots) {
        if (RequireNativeStageSlotType(plan, slot).physical_type ==
            NativeStagePhysicalType::STRING) {
            string_count++;
        }
    }
    auto bytes = NativeStageScanPayloadUpper(
        plan, slots, row_count,
        NumericCast<int64_t>(graph.Budget().max_string_bytes));
    if (string_count > 1) {
        bytes = CheckedNativeStagePayloadAdd(
            bytes, CheckedNativeStagePayloadMultiply(
                       string_count - 1,
                       NumericCast<int64_t>(
                           graph.Budget().max_string_bytes)));
    }
    return bytes;
}

void NativeStageChainedExecutor::EnsureGlobalState(NativeStateId state_id) {
    auto found = globals.find(state_id);
    if (found == globals.end()) {
        throw InternalException(
            "native chained scalar broadcast references an unknown global state");
    }
    auto &runtime = found->second;
    if (runtime.finalized) {
        return;
    }
    if (runtime.building) {
        throw InternalException(
            "native chained global aggregate schedule contains a cycle");
    }
    runtime.building = true;
    tqex_aggregate_state *aggregate = nullptr;
    try {
        const auto &spec = *runtime.spec;
        if (spec.kind != NativeStageAggregateKind::AVG ||
            !(spec.final_divisor > 0.0)) {
            throw InternalException(
                "native chained scalar global state requires AVG with a positive divisor");
        }
        const auto &input_type =
            RequireNativeStageSlotType(plan, spec.input_slot);
        const auto &output_type =
            RequireNativeStageSlotType(plan, spec.output_slot);
        if (input_type.physical_type != NativeStagePhysicalType::INT64 ||
            output_type.physical_type != NativeStagePhysicalType::FLOAT64 ||
            !output_type.nullable) {
            throw InternalException(
                "native chained scalar global state requires INT64 input and nullable FLOAT64 output");
        }
        tqex_aggregate_spec native_spec {};
        native_spec.kind = TQEX_AGGREGATE_KIND_AVG;
        native_spec.scalar_type = TQEX_AGGREGATE_SCALAR_INT64;
        native_spec.input_index = NumericCast<int32_t>(spec.input_slot);
        aggregate = plan.aggregate_backend->Create({native_spec});
        const auto &input = RequireNativeStageDataDependency(
            plan, *runtime.node);
        StreamNode(input, [&](tqex_batch_state *batch,
                              NativeStageResidentSlots &slots,
                              int64_t, int64_t, int64_t) {
            plan.aggregate_backend->UpdateFromBatch(
                aggregate, native_spec.input_index, batch,
                slots.Require(spec.input_slot,
                              "global AVG input"));
        });
        const auto results =
            plan.aggregate_backend->Finalize(aggregate, 1);
        plan.aggregate_backend->Destroy(aggregate);
        aggregate = nullptr;
        if (results.size() != 1) {
            throw InternalException(
                "native chained global AVG result shape is invalid");
        }
        runtime.value.scalar_type = TQEX_BATCH_SCALAR_FLOAT64;
        runtime.value.is_null = results[0].is_null ? 1 : 0;
        runtime.value.int64_value = 0;
        runtime.value.double_value = 0.0;
        if (!results[0].is_null) {
            if (results[0].value_kind !=
                TQEX_AGGREGATE_VALUE_KIND_FLOAT64) {
                throw InternalException(
                    "native chained global AVG result is not FLOAT64");
            }
            runtime.value.double_value =
                results[0].double_value / spec.final_divisor;
        }
        runtime.finalized = true;
        runtime.building = false;
    } catch (...) {
        if (aggregate) {
            plan.aggregate_backend->Destroy(aggregate);
        }
        runtime.building = false;
        throw;
    }
}

void NativeStageChainedExecutor::StreamNode(const NativeStageNode &node,
 const BatchConsumer &consumer) {
    if (empty_result) {
        return;
    }
    switch (node.kind) {
    case NativeStageKind::SCAN:
        StreamScan(node, consumer);
        return;
    case NativeStageKind::EVALUATE: {
        const auto &input = RequireNativeStageDataDependency(plan, node);
        StreamNode(input, [&](tqex_batch_state *batch,
                              NativeStageResidentSlots &slots,
                              int64_t row_count,
                              int64_t current_batch,
                              int64_t live_batches) {
            const auto &runtime =
                RequireNativeStageEvaluateRuntime(plan, node.id);
            const auto appended =
                NativeStageEvaluateAppendedPayloadBytes(
                    plan, runtime, node.outputs, row_count);
            const auto workspace = NativeStageEvaluateWorkspaceUpper(
                runtime, row_count);
            RequireLive(CheckedNativeStagePayloadAdd(live_batches, appended),
                        workspace, "chained evaluate");
            ExecuteNativeEvaluateStage(plan, node, batch, slots);
            consumer(batch, slots, row_count,
                     CheckedNativeStagePayloadAdd(current_batch,
                                                  appended),
                     CheckedNativeStagePayloadAdd(live_batches, appended));
        });
        return;
    }
    case NativeStageKind::HASH_PROBE:
        StreamProbe(node, consumer);
        return;
    case NativeStageKind::GROUP_ENCODE: {
        const auto &spec = graph.GroupEncodes()[node.spec_index];
        const NativeGroupUpdateStageSpec *update_spec = nullptr;
        for (const auto &candidate : graph.GroupUpdates()) {
            if (candidate.group_state_id == spec.state_id) {
                if (update_spec) {
                    throw InternalException(
                        "native streaming group state has multiple update consumers");
                }
                update_spec = &candidate;
            }
        }
        if (!update_spec) {
            throw InternalException(
                "native streaming group state has no update consumer");
        }
        const auto &input = RequireNativeStageDataDependency(plan, node);
        StreamNode(input, [&](tqex_batch_state *batch,
                              NativeStageResidentSlots &slots,
                              int64_t row_count,
                              int64_t current_batch,
                              int64_t live_batches) {
            if (!single_group && !composite_group && !grouped_program) {
                InitializeGroups(spec, *update_spec, input);
            }
            UpdateGroups(spec, *update_spec, batch, slots, row_count,
                         live_batches, true, false);
            const auto appended = NativeStageAppendedPayloadBytes(
                plan, node.outputs, row_count);
            consumer(batch, slots, row_count,
                     CheckedNativeStagePayloadAdd(current_batch,
                                                  appended),
                     CheckedNativeStagePayloadAdd(live_batches,
                                                  appended));
        });
        return;
    }
    case NativeStageKind::GROUP_LOOKUP: {
        const auto &spec = graph.GroupLookups()[node.spec_index];
        auto &lookup_runtime = EnsureLookupGroupState(spec);
        const auto &input = RequireNativeStageDataDependency(plan, node);
        StreamNode(input, [&](tqex_batch_state *batch,
                              NativeStageResidentSlots &slots,
                              int64_t row_count,
                              int64_t current_batch,
                              int64_t live_batches) {
            const auto appended = NativeStageAppendedPayloadBytes(
                plan, node.outputs, row_count);
            RequireLive(
                CheckedNativeStagePayloadAdd(live_batches, appended), 0,
                "chained group lookup");
            const auto group_id_slot =
                spec.composite_key_slots.empty()
                    ? plan.aggregate_backend->LookupGroupKeyBatch(
                          *lookup_runtime.group, batch,
                          slots.Require(spec.key_slot,
                                        "group lookup key"))
                    : plan.aggregate_backend->LookupCompositeGroupKeyBatch(
                          *lookup_runtime.composite_group, batch,
                          slots.RequireAll(spec.composite_key_slots,
                                           "composite group lookup keys"));
            slots.Assign(spec.group_id_slot, group_id_slot,
                         "group lookup dense id");
            for (idx_t index = 0;
                 index < spec.aggregate_indices.size(); ++index) {
                const auto output_slot =
                    plan.aggregate_backend->GatherGroupedFromBatch(
                        *lookup_runtime.aggregates,
                        NumericCast<int32_t>(
                            spec.aggregate_indices[index]),
                        batch, group_id_slot);
                slots.Assign(spec.aggregate_output_slots[index],
                             output_slot,
                             "group lookup aggregate result");
            }
            for (const auto &predicate : spec.sum_predicates) {
                const auto output_slot =
                    plan.aggregate_backend
                        ->GatherGroupedSumGreaterThanFromBatch(
                            *lookup_runtime.aggregates,
                            NumericCast<int32_t>(
                                predicate.aggregate_index),
                            predicate.constant_lower,
                            predicate.constant_upper, batch,
                            group_id_slot);
                slots.Assign(predicate.output_slot, output_slot,
                             "group lookup SUM predicate");
                if (spec.intersect_selection) {
                    plan.aggregate_backend->IntersectBatchSelectionBool(
                        batch, output_slot);
                }
            }
            for (const auto &predicate : spec.sum_max_predicates) {
                EnsureLookupSumMax(lookup_runtime,
                                   predicate.aggregate_index);
                const auto output_slot =
                    plan.aggregate_backend
                        ->GatherGroupedSumGreaterThanFromBatch(
                            *lookup_runtime.aggregates,
                            NumericCast<int32_t>(
                                predicate.aggregate_index),
                            lookup_runtime.sum_max_threshold_lower,
                            lookup_runtime.sum_max_threshold_upper, batch,
                            group_id_slot);
                slots.Assign(predicate.output_slot, output_slot,
                             "group lookup SUM MAX tie predicate");
                if (spec.intersect_selection) {
                    plan.aggregate_backend->IntersectBatchSelectionBool(
                        batch, output_slot);
                }
            }
            for (const auto &predicate : spec.scaled_sum_predicates) {
                const auto output_slot =
                    plan.aggregate_backend
                        ->GatherGroupedProbeScaledGreaterThanSumFromBatch(
                            *lookup_runtime.aggregates,
                            NumericCast<int32_t>(
                                predicate.aggregate_index),
                            predicate.probe_multiplier,
                            predicate.sum_multiplier, batch,
                            group_id_slot,
                            slots.Require(predicate.probe_slot,
                                          "scaled SUM probe"));
                slots.Assign(predicate.output_slot, output_slot,
                             "group lookup scaled SUM predicate");
                if (spec.intersect_selection) {
                    plan.aggregate_backend->IntersectBatchSelectionBool(
                        batch, output_slot);
                }
            }
            consumer(batch, slots, row_count,
                     CheckedNativeStagePayloadAdd(current_batch,
                                                  appended),
                     CheckedNativeStagePayloadAdd(live_batches,
                                                  appended));
        });
        return;
    }
    case NativeStageKind::SCALAR_BROADCAST: {
        const auto &spec = graph.ScalarBroadcasts()[node.spec_index];
        EnsureGlobalState(spec.state_id);
        const auto &input = RequireNativeStageDataDependency(plan, node);
        StreamNode(input, [&](tqex_batch_state *batch,
                              NativeStageResidentSlots &slots,
                              int64_t row_count,
                              int64_t current_batch,
                              int64_t live_batches) {
            const auto appended = NativeStageAppendedPayloadBytes(
                plan, node.outputs, row_count);
            RequireLive(
                CheckedNativeStagePayloadAdd(live_batches, appended), 0,
                "chained scalar broadcast");
            const auto slot = plan.aggregate_backend->AppendBatchScalar(
                batch, globals.at(spec.state_id).value);
            slots.Assign(spec.output_slot, slot,
                         "scalar broadcast output");
            consumer(batch, slots, row_count,
                     CheckedNativeStagePayloadAdd(current_batch,
                                                  appended),
                     CheckedNativeStagePayloadAdd(live_batches,
                                                  appended));
        });
        return;
    }
    default:
        throw InternalException(
            "native chained streaming path reached a blocking stage");
    }
}

void NativeStageChainedExecutor::StreamScan(const NativeStageNode &node,
 const BatchConsumer &consumer) {
    const auto &spec = graph.Scans()[node.spec_index];
    const auto &runtime = RequireNativeStageScanRuntime(plan, node.id);
    if (runtime.output_slots != spec.output_slots ||
        spec.morsel_rows > NATIVE_STAGE_SCAN_MORSEL_ROWS ||
        spec.string_bytes > NATIVE_STRING_MORSEL_BYTES) {
        throw InternalException(
            "native chained scan runtime differs from its graph bounds");
    }
    if (source_state) {
        const auto *cached = source_state->CachedStageScan(node.id);
        if (cached) {
            for (const auto &morsel : *cached) {
                if (empty_result) {
                    break;
                }
                plan.aggregate_backend->TruncateBatchColumns(
                    morsel.batch, morsel.raw_column_count);
                NativeStageResidentSlots slots(graph);
                AssignNativeStageScanSlots(runtime, morsel.resident_slots,
                                           slots);
                try {
                    consumer(morsel.batch, slots,
                             morsel.row_count,
                             NumericCast<int64_t>(morsel.byte_size),
                             NumericCast<int64_t>(morsel.byte_size));
                    plan.aggregate_backend->TruncateBatchColumns(
                        morsel.batch, morsel.raw_column_count);
                } catch (...) {
                    plan.aggregate_backend->TruncateBatchColumns(
                        morsel.batch, morsel.raw_column_count);
                    throw;
                }
            }
            return;
        }
    }
    auto &scan = *runtime.scan;
    auto scan_state = CreateNativeScanRuntimeState(context, scan);
    NativeJoinMorsel morsel(
        scan, runtime.output_sources,
        NumericCast<idx_t>(spec.morsel_rows),
        NumericCast<idx_t>(spec.string_bytes));
    const auto flush = [&](NativeJoinMorsel &current) {
        if (current.Empty()) {
            return;
        }
        const auto payload = current.ResidentPayloadBytes();
        RequireLive(payload, 0, "chained scan batch");
        NativeBatchGuard batch(plan.aggregate_backend, current.RowCount());
        const auto resident =
            current.PopulateBatch(batch.Get(), plan.aggregate_backend);
        NativeStageResidentSlots slots(graph);
        AssignNativeStageScanSlots(runtime, resident, slots);
        consumer(batch.Get(), slots,
                 NumericCast<int64_t>(current.RowCount()), payload,
                 payload);
        if (source_state && source_state->stage_cache_build &&
            !source_state->stage_cache_disabled) {
            const int64_t cache_cap =
                std::max<int64_t>(live_budget / 4, 64LL * 1024LL * 1024LL);
            const int64_t next_cache_bytes = CheckedNativeStagePayloadAdd(
                NumericCast<int64_t>(source_state->StageCachePayloadBytes()),
                payload);
            if (next_cache_bytes > cache_cap) {
                source_state->stage_cache_disabled = true;
                if (source_state->stage_cache_entry) {
                    source_state->stage_cache_entry->Clear();
                }
            } else {
                plan.aggregate_backend->TruncateBatchColumns(
                    batch.Get(), NumericCast<int32_t>(resident.size()));
                if (source_state->AdoptStageScanMorsel(
                        node.id, batch.Get(), resident, payload,
                        NumericCast<int32_t>(resident.size()),
                        NumericCast<int64_t>(current.RowCount()))) {
                    (void)batch.Release();
                }
            }
        }
        current.Reset();
    };
    DataChunk scan_chunk;
    scan_chunk.Initialize(context.client, scan.output_types);
    bool reached_eof = false;
    while (!empty_result) {
        scan_chunk.Reset();
        TableFunctionInput input(scan.bind_data.get(),
                                 scan_state.local_state.get(),
                                 scan_state.global_state.get());
        scan.function.function(context.client, input, scan_chunk);
        if (scan_chunk.size() == 0) {
            reached_eof = true;
            break;
        }
        AppendNativeStageChunkBounded(morsel, scan_chunk, flush);
    }
    flush(morsel);
    if (source_state && reached_eof) {
        source_state->CompleteStageScan(node.id);
    }
}

void NativeStageChainedExecutor::EnsureHashState(NativeStateId state_id) {
    auto found = hashes.find(state_id);
    if (found == hashes.end()) {
        throw InternalException(
            "native chained probe references an unknown hash state");
    }
    auto &runtime = found->second;
    if (runtime.finalized || empty_result) {
        return;
    }
    if (runtime.building) {
        throw InternalException(
            "native chained hash build schedule contains a cycle");
    }
    runtime.building = true;
    const auto &spec = *runtime.spec;
    if ((spec.join_kind != NativeStageJoinKind::INNER &&
         spec.join_kind != NativeStageJoinKind::LEFT &&
         spec.join_kind != NativeStageJoinKind::SEMI &&
         spec.join_kind != NativeStageJoinKind::ANTI) ||
        !spec.probe_is_left) {
        throw InternalException(
            "native chained executor admits probe-left INNER/LEFT/ANTI output states only");
    }
    const auto &input = RequireNativeStageDataDependency(plan, *runtime.node);
    std::unordered_set<NativeStateId> input_hash_states;
    CollectInputHashStates(input.id, input_hash_states);
    for (auto input_state : input_hash_states) {
        EnsureHashState(input_state);
        if (empty_result) {
            runtime.building = false;
            return;
        }
    }
    vector<int32_t> key_scalars;
    for (auto slot : spec.key_slots) {
        key_scalars.push_back(NativeStageHashKeyScalar(
            RequireNativeStageSlotType(plan, slot)));
    }
    const auto other_payload = HashPayload();
    auto fixed_external = CheckedNativeStagePayloadAdd(
        other_payload, GroupPayload());
    fixed_external = CheckedNativeStagePayloadAdd(fixed_external,
                                                  GroupedPayload());
    fixed_external = CheckedNativeStagePayloadAdd(fixed_external,
                                                  prepared_literals);
    const auto input_live_upper = PipelineLivePayloadUpper(input);
    const auto input_current_upper =
        PipelineCurrentBatchPayloadUpper(input);
    if (input_current_upper > input_live_upper) {
        throw InternalException(
            "native chained build input ledger is inconsistent");
    }
    fixed_external = CheckedNativeStagePayloadAdd(
        fixed_external, input_live_upper - input_current_upper);
    if (fixed_external >= live_budget) {
        RequireLive(1, 0, "chained hash state admission");
    }
    const auto native_join_kind = NativeStageHashJoinKind(spec.join_kind);
    runtime.program =
        plan.aggregate_backend->CreatePersistentHashJoinBounded(
            key_scalars, native_join_kind, true, false,
            NumericCast<int64_t>(spec.initial_capacity),
            NumericCast<int64_t>(spec.max_build_rows),
            live_budget - fixed_external);
    bool saw_batch = false;
    uint64_t input_rows = 0;
    StreamNode(input, [&](tqex_batch_state *batch,
                          NativeStageResidentSlots &slots,
                          int64_t row_count, int64_t,
                          int64_t live_batches) {
        saw_batch = true;
        input_rows += NumericCast<uint64_t>(row_count);
        RequireLive(live_batches, 0, "chained hash build batch");
        plan.aggregate_backend->BuildUpdatePersistentHashJoin(
            *runtime.program, batch,
            slots.RequireAll(spec.key_slots, "chained hash build key"),
            slots.RequireAll(spec.payload_slots,
                             "chained hash build payload"));
        RequireLive(live_batches, 0, "chained hash build peak", false,
                    state_id);
    });
    if (!saw_batch) {
        if (spec.join_kind == NativeStageJoinKind::INNER ||
            spec.join_kind == NativeStageJoinKind::SEMI) {
            empty_result = true;
            runtime.building = false;
            return;
        }
        NativeBatchGuard empty_batch(plan.aggregate_backend, 0);
        vector<int32_t> empty_key_slots;
        vector<int32_t> empty_payload_slots;
        const int64_t empty_offset = 0;
        const auto add_empty = [&](NativeSlotId slot) {
            const auto &type = RequireNativeStageSlotType(plan, slot);
            if (type.physical_type == NativeStagePhysicalType::STRING) {
                return plan.aggregate_backend->AddBatchStringColumn(
                    empty_batch.Get(), &empty_offset, nullptr, 0, nullptr,
                    nullptr);
            }
            return plan.aggregate_backend->AddBatchColumn(
                empty_batch.Get(), nullptr, NativeStageBatchScalar(type),
                nullptr);
        };
        for (auto slot : spec.key_slots) {
            empty_key_slots.push_back(add_empty(slot));
        }
        for (auto slot : spec.payload_slots) {
            empty_payload_slots.push_back(add_empty(slot));
        }
        plan.aggregate_backend->BuildUpdatePersistentHashJoin(
            *runtime.program, empty_batch.Get(), empty_key_slots,
            empty_payload_slots);
    }
    plan.aggregate_backend->FinalizePersistentHashJoinBuild(
        *runtime.program);
    const auto build_rows =
        plan.aggregate_backend->PersistentHashJoinBuildRowCount(
            *runtime.program);
    const auto capacity =
        plan.aggregate_backend->PersistentHashJoinAllocatedBuildCapacity(
            *runtime.program);
    if (build_rows < 0 || capacity < build_rows ||
        NumericCast<uint64_t>(build_rows) > input_rows ||
        NumericCast<uint64_t>(capacity) > spec.max_build_rows) {
        throw InternalException(
            "native chained hash build counters violate graph bounds");
    }
    runtime.finalized = true;
    runtime.building = false;
    ReleaseInputHashStates(input.id, state_id);
    if (build_rows == 0 &&
        (spec.join_kind == NativeStageJoinKind::INNER ||
         spec.join_kind == NativeStageJoinKind::SEMI)) {
        empty_result = true;
    }
}

void NativeStageChainedExecutor::StreamProbe(const NativeStageNode &node,
 const BatchConsumer &consumer) {
    const auto &spec = graph.HashProbes()[node.spec_index];
    EnsureHashState(spec.state_id);
    if (empty_result) {
        return;
    }
    auto &runtime = hashes.at(spec.state_id);
    if (spec.output_mode != NativeHashProbeOutputMode::JOINED_ROWS ||
        !runtime.finalized) {
        throw InternalException(
            "native chained probe is not a finalized INNER/LEFT/ANTI joined-row state");
    }
    const auto &input = RequireNativeStageDataDependency(plan, node);
    StreamNode(input, [&](tqex_batch_state *batch,
                          NativeStageResidentSlots &slots,
                          int64_t, int64_t current_batch,
                          int64_t live_batches) {
        const auto other_hash = HashPayload() -
            plan.aggregate_backend->PersistentHashJoinCurrentPayloadBytes(
                *runtime.program);
        auto external = CheckedNativeStagePayloadAdd(
            CheckedNativeStagePayloadAdd(other_hash, prepared_literals),
            GroupPayload());
        external = CheckedNativeStagePayloadAdd(external,
                                                GroupedPayload());
        external = CheckedNativeStagePayloadAdd(external, live_batches);
        if (external >= live_budget) {
            RequireLive(live_batches, 1, "chained hash probe admission");
        }
        const auto available = live_budget - external;
        if (current_batch < 0 || current_batch > live_batches) {
            throw InternalException(
                "native chained probe batch ledger is inconsistent");
        }
        const auto ancestor_batches = live_batches - current_batch;
        const auto fixed_state_payload = CheckedNativeStagePayloadAdd(
            CheckedNativeStagePayloadAdd(other_hash, prepared_literals),
            CheckedNativeStagePayloadAdd(GroupPayload(), GroupedPayload()));
        if (fixed_state_payload > live_budget - ancestor_batches) {
            RequireLive(live_batches, 1,
                        "chained hash probe ancestor admission");
        }
        auto result = plan.aggregate_backend
                          ->ProbePersistentHashJoinBatchProjectBounded(
                              *runtime.program, batch,
                              slots.RequireAll(spec.key_slots,
                                               "chained probe key"),
                              slots.RequireAll(
                                  spec.probe_payload_slots,
                                  "chained probe payload"),
                              max_morsel_rows, available,
                              live_budget - fixed_state_payload -
                                  ancestor_batches);
        NativeBatchOwnership output;
        output.backend = plan.aggregate_backend;
        output.batch = result.batch;
        const auto output_rows = result.counters.output_count;
        if (!output.batch || output_rows < 0 ||
            output_rows > max_morsel_rows) {
            throw InternalException(
                "native chained probe returned an invalid bounded batch");
        }
        if (output_rows == 0) {
            return;
        }
        NativeStageResidentSlots output_slots(graph);
        for (idx_t index = 0; index < spec.output_slots.size(); ++index) {
            output_slots.Assign(spec.output_slots[index],
                                NumericCast<int32_t>(index),
                                "chained probe output");
        }
        const auto output_payload = std::min(
            available, ProjectedBatchPayloadUpper(
                           spec.output_slots, output_rows));
        RequireLive(CheckedNativeStagePayloadAdd(live_batches,
                                                 output_payload),
                    0, "chained probe output");
        consumer(output.batch, output_slots, output_rows,
                 output_payload,
                 CheckedNativeStagePayloadAdd(live_batches,
                                              output_payload));
    });
}

void NativeStageChainedExecutor::CollectInputHashStates(NativeStageId stage_id,
 std::unordered_set<NativeStateId> &states) const {
    const auto &node = Node(stage_id);
    if (node.kind == NativeStageKind::HASH_PROBE) {
        states.insert(graph.HashProbes()[node.spec_index].state_id);
    }
    if (!node.data_dependencies.empty()) {
        CollectInputHashStates(node.data_dependencies[0], states);
    }
}

void NativeStageChainedExecutor::ReleaseInputHashStates(
 NativeStageId stage_id,
 NativeStateId preserve) {
    std::unordered_set<NativeStateId> consumed;
    CollectInputHashStates(stage_id, consumed);
    for (auto state : consumed) {
        if (state != preserve) {
            auto found = hashes.find(state);
            if (found != hashes.end()) {
                found->second.program.reset();
            }
        }
    }
}

int64_t NativeStageChainedExecutor::PipelineLivePayloadUpper(const NativeStageNode &node) const {
    switch (node.kind) {
    case NativeStageKind::SCAN: {
        const auto &spec = graph.Scans()[node.spec_index];
        return NativeStageScanPayloadUpper(
            plan, spec.output_slots, NumericCast<int64_t>(spec.morsel_rows),
            NumericCast<int64_t>(spec.string_bytes));
    }
    case NativeStageKind::EVALUATE: {
        const auto &input = RequireNativeStageDataDependency(plan, node);
        const auto &runtime =
            RequireNativeStageEvaluateRuntime(plan, node.id);
        return CheckedNativeStagePayloadAdd(
            PipelineLivePayloadUpper(input),
            NativeStageEvaluateAppendedPayloadBytes(
                plan, runtime, node.outputs, max_morsel_rows));
    }
    case NativeStageKind::HASH_PROBE: {
        const auto &input = RequireNativeStageDataDependency(plan, node);
        const auto &spec = graph.HashProbes()[node.spec_index];
        return CheckedNativeStagePayloadAdd(
            PipelineLivePayloadUpper(input),
            ProjectedBatchPayloadUpper(spec.output_slots,
                                       max_morsel_rows));
    }
    case NativeStageKind::GROUP_ENCODE: {
        const auto &input = RequireNativeStageDataDependency(plan, node);
        return CheckedNativeStagePayloadAdd(
            PipelineLivePayloadUpper(input),
            NativeStageAppendedPayloadBytes(plan, node.outputs,
                                            max_morsel_rows));
    }
    case NativeStageKind::GROUP_LOOKUP: {
        const auto &input = RequireNativeStageDataDependency(plan, node);
        return CheckedNativeStagePayloadAdd(
            PipelineLivePayloadUpper(input),
            NativeStageAppendedPayloadBytes(plan, node.outputs,
                                            max_morsel_rows));
    }
    case NativeStageKind::SCALAR_BROADCAST: {
        const auto &input = RequireNativeStageDataDependency(plan, node);
        return CheckedNativeStagePayloadAdd(
            PipelineLivePayloadUpper(input),
            NativeStageAppendedPayloadBytes(plan, node.outputs,
                                            max_morsel_rows));
    }
    default:
        throw InternalException(
            "native chained group input is not a streaming pipeline");
    }
}

int64_t NativeStageChainedExecutor::PipelineCurrentBatchPayloadUpper(
 const NativeStageNode &node) const {
    switch (node.kind) {
    case NativeStageKind::SCAN: {
        const auto &spec = graph.Scans()[node.spec_index];
        return NativeStageScanPayloadUpper(
            plan, spec.output_slots, NumericCast<int64_t>(spec.morsel_rows),
            NumericCast<int64_t>(spec.string_bytes));
    }
    case NativeStageKind::EVALUATE: {
        const auto &input = RequireNativeStageDataDependency(plan, node);
        const auto &runtime =
            RequireNativeStageEvaluateRuntime(plan, node.id);
        return CheckedNativeStagePayloadAdd(
            PipelineCurrentBatchPayloadUpper(input),
            NativeStageEvaluateAppendedPayloadBytes(
                plan, runtime, node.outputs, max_morsel_rows));
    }
    case NativeStageKind::HASH_PROBE: {
        const auto &spec = graph.HashProbes()[node.spec_index];
        return ProjectedBatchPayloadUpper(spec.output_slots,
                                          max_morsel_rows);
    }
    case NativeStageKind::GROUP_ENCODE: {
        const auto &input = RequireNativeStageDataDependency(plan, node);
        return CheckedNativeStagePayloadAdd(
            PipelineCurrentBatchPayloadUpper(input),
            NativeStageAppendedPayloadBytes(plan, node.outputs,
                                            max_morsel_rows));
    }
    case NativeStageKind::GROUP_LOOKUP: {
        const auto &input = RequireNativeStageDataDependency(plan, node);
        return CheckedNativeStagePayloadAdd(
            PipelineCurrentBatchPayloadUpper(input),
            NativeStageAppendedPayloadBytes(plan, node.outputs,
                                            max_morsel_rows));
    }
    case NativeStageKind::SCALAR_BROADCAST: {
        const auto &input = RequireNativeStageDataDependency(plan, node);
        return CheckedNativeStagePayloadAdd(
            PipelineCurrentBatchPayloadUpper(input),
            NativeStageAppendedPayloadBytes(plan, node.outputs,
                                            max_morsel_rows));
    }
    default:
        throw InternalException(
            "native chained current-batch input is not streamable");
    }
}

} // namespace exec_detail
} // namespace tqex
} // namespace duckdb
